from torch.utils.data import DataLoader
import torch
import math as _math
import time
import numpy as np
import warnings
from scipy.spatial.distance import cdist
import traceback
warnings.filterwarnings("ignore")

from .models import DiT_FM
from .dataloader import NucleotideDatasetPredictionCGFM


def rebuild_martini(pred_, com_pos, mask, resname_key, segname_key, output_path="", device="cpu"):
    count = 1
    mask_real = (np.array(mask) * 7) + 6
    coords_list = []
    with open(output_path, "w") as f:
        for pred in pred_:
            com_pos_tensor = (com_pos).unsqueeze(1)
            translation = pred + com_pos_tensor.to(device)
            cg_coords = translation.reshape(-1, 3)
            resname_key_list = [str(item) for item in resname_key for _ in range(7)]
            segname_key_list = [str(item) for item in segname_key for _ in range(7)]
            types_list = ["BB1", "BB2", "BB3", "SC1", "SC2", "SC3", "SC4"] * translation.shape[0]
            resids_list = [item + 1 for item in range(translation.shape[0]) for _ in range(7)]

            mask_tensor = torch.ones(cg_coords.size(0), dtype=torch.bool)
            mask_tensor[mask_real] = False
            cg_coords_ = cg_coords[mask_tensor]
            resname_key_ = [x for i, x in enumerate(resname_key_list) if i not in mask_real]
            segname_key_ = [x for i, x in enumerate(segname_key_list) if i not in mask_real]
            types_ = [x for i, x in enumerate(types_list) if i not in mask_real]
            resids_ = [x for i, x in enumerate(resids_list) if i not in mask_real]

            f.write(f"MODEL        {count}\n")
            for i in range(len(resname_key_)):
                line = "ATOM  {serial:5d} {name:^4s} {resName:>3s} {chainID:1s}{resSeq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{bFactor:6.2f}           {element:>2s}".format(
                    serial=i + 1,
                    name=types_[i],
                    resName=resname_key_[i],
                    chainID=segname_key_[i],
                    resSeq=resids_[i],
                    x=cg_coords_[i, 0],
                    y=cg_coords_[i, 1],
                    z=cg_coords_[i, 2],
                    occupancy=1.00,
                    bFactor=0.00,
                    element="A",
                )
                f.write(line + "\n")
            f.write(f"TER\nENDMDL\n")
            count += 1
            coords_list.append(cg_coords_.numpy())

    return {
        "index": range(1, len(resname_key_) + 1),
        "name": types_,
        "resname": resname_key_,
        "resids": resids_,
        "coords": coords_list,
        "segids": segname_key_,
    }


def dm(coord_key):
    pos = np.array(coord_key)
    dist_matrix = cdist(pos, pos, metric="euclidean")
    return torch.from_numpy(dist_matrix).to(torch.float32)


def compute_overlap_score(tensor, mask=None, threshold=3.0, block_diag_mask=None):
    """
    Args:
        tensor: (B, L, 7, 3)
        mask:   (M,) 1D int tensor of bead indices (flattened) to exclude
        threshold: clash distance threshold in Angstroms
        block_diag_mask: precomputed (L*7, L*7) bool mask for intra-residue pairs
    Returns:
        clash: (B,) number of clashing bead pairs per batch item
        (left_index, right_index): each (N_clashes, 3) with [batch, residue, bead] indices
    """
    B, L, E, d = tensor.shape
    x_flatten = tensor.view(B, L * E, d)
    dist_matrix = torch.cdist(x_flatten, x_flatten, p=2)

    # vectorized residue-type mask
    if mask is not None and len(mask) > 0:
        dist_matrix[:, mask, :] = 999
        dist_matrix[:, :, mask] = 999

    # vectorized intra-residue block mask
    if block_diag_mask is None:
        block_diag_mask = torch.block_diag(
            *[torch.ones(E, E, dtype=torch.bool, device=tensor.device)] * L
        )
    dist_matrix[:, block_diag_mask] = 999

    upper_tri = torch.triu(dist_matrix, diagonal=1)
    clash_mask = (upper_tri > 0) & (upper_tri <= threshold)
    clash = clash_mask.sum(dim=(1, 2))

    clash_index = torch.nonzero(clash_mask)
    residue_index = torch.div(clash_index[:, 1:], E, rounding_mode='trunc')
    bead_index = clash_index[:, 1:] - residue_index * E
    left_index  = torch.stack([clash_index[:, 0], residue_index[:, 0], bead_index[:, 0]], dim=1)
    right_index = torch.stack([clash_index[:, 0], residue_index[:, 1], bead_index[:, 1]], dim=1)
    return clash, (left_index, right_index)

# MARTINI 3 nucleotide bead sigma values (Å): BB1, BB2, BB3, SC1, SC2, SC3, SC4
_BEAD_SIGMA = torch.tensor([4.7, 4.1, 4.1, 3.5, 3.5, 3.5, 3.5])
_PURINES = {'A', 'G', 'DA', 'DG'}


def martini_nucleotide_energy(x, resnames, lj_valid_pairs=None):
    """
    Approximate MARTINI 3 bonded + non-bonded energy for nucleotide structures.

    Non-bonded term uses harmonic soft repulsion (not LJ 12-6) to avoid
    gradient explosion: V = 0.5 * k_rep * max(0, sigma_ij - r)^2

    Args:
        x:              (B, L, 7, 3) in Å, requires_grad must be True for guidance
        resnames:       list[str] of length L, each in {A,G,C,U,DA,DG,DC,DT}
        lj_valid_pairs: (L*7, L*7) precomputed bool mask for valid non-bonded pairs
                        (upper-triangle, intra-residue and 1-2 bonds excluded,
                         pyrimidine dummy SC4 beads excluded)
    Returns:
        energy: (B,) total energy per batch item
    """
    B, L, E, _ = x.shape
    device = x.device
    is_purine = torch.tensor(
        [r in _PURINES for r in resnames], dtype=torch.float32, device=device
    )  # (L,)

    energy = x.new_zeros(B)

    def _bond(pi, pj, r0, k):
        r = torch.linalg.vector_norm(pi - pj, dim=-1)   # (B, N)
        return (0.5 * k * (r - r0).pow(2)).sum(-1)       # (B,)

    def _angle(pi, pj, pk, t0, k):
        v1 = pi - pj
        v2 = pk - pj
        cos_t = (v1 * v2).sum(-1) / (v1.norm(dim=-1) * v2.norm(dim=-1) + 1e-8)
        cos_t = cos_t.clamp(-1 + 1e-6, 1 - 1e-6)
        return (0.5 * k * (torch.acos(cos_t) - t0).pow(2)).sum(-1)

    # --- intra-residue bonds (all residues) ---
    energy += _bond(x[:, :, 0], x[:, :, 1], 3.06, 30.0)   # BB1-BB2
    energy += _bond(x[:, :, 1], x[:, :, 2], 2.57, 40.0)   # BB2-BB3
    energy += _bond(x[:, :, 3], x[:, :, 4], 2.35, 35.0)   # SC1-SC2
    energy += _bond(x[:, :, 4], x[:, :, 5], 2.50, 35.0)   # SC2-SC3

    # BB3-SC1: r0 depends on purine vs pyrimidine
    r0_bb3_sc1 = torch.where(
        is_purine.bool(), x.new_full((L,), 3.05), x.new_full((L,), 3.12)
    )  # (L,)
    d = torch.linalg.vector_norm(x[:, :, 2] - x[:, :, 3], dim=-1)  # (B, L)
    energy += (0.5 * 38.0 * (d - r0_bb3_sc1).pow(2)).sum(-1)

    # Purine ring bonds: SC3-SC4 and SC4-SC1 (ring closure)
    d56 = torch.linalg.vector_norm(x[:, :, 5] - x[:, :, 6], dim=-1)  # (B, L)
    d63 = torch.linalg.vector_norm(x[:, :, 6] - x[:, :, 3], dim=-1)  # (B, L)
    energy += (0.5 * 35.0 * (d56 - 2.40).pow(2) * is_purine).sum(-1)
    energy += (0.5 * 30.0 * (d63 - 2.87).pow(2) * is_purine).sum(-1)

    # --- inter-residue backbone bond: BB3(i)-BB1(i+1) ---
    if L > 1:
        energy += _bond(x[:, :-1, 2], x[:, 1:, 0], 3.90, 20.0)

    # --- angle terms ---
    t117 = _math.radians(117)
    t108 = _math.radians(108)
    t105 = _math.radians(105)
    energy += _angle(x[:, :, 0], x[:, :, 1], x[:, :, 2], t117, 10.0)   # BB1-BB2-BB3
    energy += _angle(x[:, :, 1], x[:, :, 2], x[:, :, 3], t108, 10.0)   # BB2-BB3-SC1
    if L > 1:
        # BB3(i)-BB1(i+1)-BB2(i+1)
        energy += _angle(x[:, :-1, 2], x[:, 1:, 0], x[:, 1:, 1], t105, 10.0)

    # --- non-bonded harmonic soft repulsion ---
    # V = 0.5 * k_rep * max(0, sigma_ij - r)^2
    # Zero gradient when r >= sigma_ij; bounded, smooth gradient for r < sigma_ij.
    k_rep = 10.0
    sigma_flat = _BEAD_SIGMA.to(device).unsqueeze(0).expand(L, -1).reshape(L * 7)  # (L*7,)
    sigma_ij   = (sigma_flat.unsqueeze(0) + sigma_flat.unsqueeze(1)) / 2            # (L*7, L*7)

    x_flat  = x.reshape(B, L * 7, 3)
    dist    = torch.cdist(x_flat, x_flat)                                            # (B, L*7, L*7)
    overlap = (sigma_ij.unsqueeze(0) - dist).clamp(min=0.0)                         # (B, L*7, L*7)
    nb_energy = 0.5 * k_rep * overlap.pow(2)

    if lj_valid_pairs is None:
        blk  = torch.block_diag(*[torch.ones(7, 7, dtype=torch.bool, device=device)] * L)
        excl = blk.clone()
        for _i in range(L - 1):
            excl[_i * 7 + 2, (_i + 1) * 7 + 0] = True
            excl[(_i + 1) * 7 + 0, _i * 7 + 2] = True
        upper = torch.triu(torch.ones(L * 7, L * 7, dtype=torch.bool, device=device), diagonal=1)
        lj_valid_pairs = upper & ~excl

    energy += (nb_energy * lj_valid_pairs.unsqueeze(0)).sum(dim=(1, 2))
    return energy


class cg2martini:
    def __init__(
        self,
        model_path: str,
        mapping_style: str = "com",
        NA_type: str = "RNA",
        device: str = "cuda",
    ):
        if mapping_style == "pc4pn":
            model = DiT_FM(coord_dim=30)
        else:
            model = DiT_FM()
        model.to(device)
        ckpt = torch.load(model_path, map_location=device)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict)
        model.eval()
        self.model = model
        self.device = device
        self.mapping_style = mapping_style
        self.NA_type = NA_type

    def inference(self, filename: str, output: str, n_steps=100, batch=1, temperature: float = 0.003):
        start_time = time.time()
        time_steps = torch.linspace(0, 1.0, n_steps + 1).to(self.device)
        j = NucleotideDatasetPredictionCGFM(filename, self.mapping_style, self.NA_type)
        data = j.__getitem__()
        mask_list = data["mask_list"]
        mask_list_valid = torch.where(mask_list == 1)[0]
        com_pos_valid = data["ref_pos"].to(self.device)
        com_pos_valid_norm = com_pos_valid - torch.mean(com_pos_valid, dim=0)
        if self.mapping_style == "pc4pn":
            com_pos_valid_3p = data["ref_pos_3p"].to(self.device)
            com_pos_valid_3p_norm = com_pos_valid_3p - torch.mean(com_pos_valid, dim=0)
        resname_valid = data["ref_res"]
        segname_valid = data["ref_seg"]
        node_scale_valid = data["node_scale"].to(self.device)
        node_vector_valid = data["node_vector"].to(self.device)
        condition_feature = torch.cat([node_scale_valid, node_vector_valid.reshape(-1, 15)], dim=1).unsqueeze(0).repeat(batch, 1, 1)
        dm_feature = dm(com_pos_valid.cpu()).repeat(batch, 1, 1).to(self.device)

        x = (torch.randn_like(torch.zeros(batch, com_pos_valid.shape[0], 7, 3))).to(self.device) * temperature
        x += com_pos_valid_norm.unsqueeze(1).unsqueeze(0)

        # precompute static masks (same for every diffusion step)
        _E = 7
        L = com_pos_valid.shape[0]
        block_diag_mask = torch.block_diag(
            *[torch.ones(_E, _E, dtype=torch.bool, device=self.device)] * L
        )
        # LJ exclusion mask: intra-residue blocks + 1-2 inter-residue backbone bonds
        lj_excl = block_diag_mask.clone()
        for _i in range(L - 1):
            lj_excl[_i * _E + 2, (_i + 1) * _E + 0] = True
            lj_excl[(_i + 1) * _E + 0, _i * _E + 2] = True
        lj_upper = torch.triu(
            torch.ones(L * _E, L * _E, dtype=torch.bool, device=self.device), diagonal=1
        )
        lj_valid_pairs = lj_upper & ~lj_excl
        # Exclude pyrimidine dummy SC4 beads (zero-padded, bead index 6)
        dummy_flat = (mask_list_valid * _E + (_E - 1)).to(self.device) if len(mask_list_valid) > 0 \
            else torch.zeros(0, dtype=torch.long, device=self.device)
        if len(dummy_flat) > 0:
            lj_valid_pairs[dummy_flat, :] = False
            lj_valid_pairs[:, dummy_flat] = False
        ENERGY_LR = 0.005

        with torch.no_grad():
            for i in range(n_steps):
                if self.mapping_style == "pc4pn":
                    x = self.model.step(
                        torch.cat([com_pos_valid_3p_norm.unsqueeze(0).repeat(batch, 1, 1, 1), x], dim=2),
                        time_steps[i],
                        time_steps[i + 1],
                        condition_feature,
                        dccm=dm_feature,
                    )
                else:
                    x = self.model.step(
                        torch.cat([com_pos_valid_norm.unsqueeze(1).unsqueeze(0).repeat(batch, 1, 1, 1), x], dim=2),
                        time_steps[i],
                        time_steps[i + 1],
                        condition_feature,
                        dccm=dm_feature,
                    )
                
                # Phase 1: overlap/clash guidance (t = 0.6 → 1.0)
                if i >= 0.6 * n_steps:
                    _, clash_info = compute_overlap_score(
                        x, dummy_flat, block_diag_mask=block_diag_mask
                    )
                    if clash_info[0].shape[0] > 0:
                        clash_vector = (
                            x[clash_info[0][:, 0], clash_info[0][:, 1], clash_info[0][:, 2]]
                          - x[clash_info[1][:, 0], clash_info[1][:, 1], clash_info[1][:, 2]]
                        )
                        clash_distance = torch.linalg.vector_norm(clash_vector, dim=1, keepdim=True)
                        clash_vector_unit = clash_vector / (clash_distance + 1e-8)
                        guidance_scale = 1.0 - 0.7 * (i - 0.6 * n_steps) / (0.4 * n_steps)
                        clash_repulsive = guidance_scale * -(clash_distance - 3.0) * clash_vector_unit
                        x[clash_info[0][:, 0], clash_info[0][:, 1], clash_info[0][:, 2]] += clash_repulsive
                        x[clash_info[1][:, 0], clash_info[1][:, 1], clash_info[1][:, 2]] -= clash_repulsive

                # Phase 2: aa2martini energy-based guidance (disabled)
                # elif i >= 0.9 * n_steps:
                #     guidance_scale = 1.0 - 0.7 * (i - 0.9 * n_steps) / (0.1 * n_steps)
                #     with torch.enable_grad():
                #         x_leaf = x.detach().requires_grad_(True)
                #         energy_val = martini_nucleotide_energy(
                #             x_leaf, resname_valid, lj_valid_pairs=lj_valid_pairs
                #         )
                #         energy_val.sum().backward()
                #     step = guidance_scale * ENERGY_LR * x_leaf.grad       # (B, L, 7, 3)
                #     step_norm = step.norm(dim=-1, keepdim=True)            # (B, L, 7, 1)
                #     step = step * (0.3 / step_norm.clamp(min=0.3))
                #     x = x - step

        x -= com_pos_valid_norm.unsqueeze(1).unsqueeze(0)
        martini_pos = rebuild_martini(x.cpu(), com_pos_valid, mask_list_valid, resname_valid, segname_valid, output_path=output)
        return martini_pos, {"inference": round(time.time() - start_time, 3)}
