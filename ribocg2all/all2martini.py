from torch.utils.data import DataLoader
import torch
import time
import numpy as np
import warnings
from scipy.spatial.distance import cdist
import traceback
warnings.filterwarnings("ignore")

from .models import DiT_FM
from .dataloader import NucleotideDatasetPredictionCGFM
from .mapping import fix_duplicate_resids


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

    @staticmethod
    def _detect_na_type(filename: str) -> str:
        """Return 'DNA' if any 2-char D-prefix residue (DA/DC/DG/DT) is found, else 'RNA'."""
        try:
            with open(filename) as f:
                for line in f:
                    if line.startswith(("ATOM  ", "HETATM")):
                        rn = line[17:20].strip()
                        if len(rn) == 2 and rn[0] == "D" and rn[1].isalpha():
                            return "DNA"
        except Exception:
            pass
        return "RNA"

    def inference(self, filename: str, output: str, n_steps=100, batch=1, temperature: float = 0.003):
        start_time = time.time()
        filename = fix_duplicate_resids(filename)
        # Auto-detect DNA vs RNA per file so that DA/DC/DG are not silently
        # converted to A/C/G when the model was initialized with NA_type="RNA".
        na_type = self._detect_na_type(filename) if self.NA_type == "RNA" else self.NA_type
        print(f"[all2martini] file={filename}  detected na_type={na_type}")
        time_steps = torch.linspace(0, 1.0, n_steps + 1).to(self.device)
        j = NucleotideDatasetPredictionCGFM(filename, self.mapping_style, na_type)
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

        x -= com_pos_valid_norm.unsqueeze(1).unsqueeze(0)
        martini_pos = rebuild_martini(x.cpu(), com_pos_valid, mask_list_valid, resname_valid, segname_valid, output_path=output)
        return martini_pos, {"inference": round(time.time() - start_time, 3)}

    def inference_with_mrc_guidance(
        self,
        filename: str,
        output: str,
        mrc_path: str,
        n_steps: int = 100,
        batch: int = 1,
        temperature: float = 0.003,
        guidance_steps: int = 20,
        guidance_scale: float = 0.05,
    ):
        """Like ``inference()``, but injects cryo-EM density guidance into the
        last ``guidance_steps`` steps of the flow-matching sampler.

        At each guided step, after the model's own Euler step, bead positions
        are nudged toward higher-density voxels in the MRC map:

            x <- x - guidance_scale * unit(grad_x density_loss(x))

        Because the flow-matching model keeps refining ``x`` for the
        remaining steps, its own learned dynamics can reconcile the nudge
        into a locally coherent structure — unlike a fully decoupled
        post-hoc refinement (see ``cg_mrc_refine.refine_martini_with_mrc``),
        which patches the *already-finished* bead positions from outside the
        generative process.

        The coordinate frame used inside the loop (``x``) differs from the
        absolute frame (shared with the MRC map) by a single additive
        constant, ``mean(ref_pos)``, which is invariant across steps — so no
        special handling is needed to evaluate density at intermediate
        (not-yet-final) samples.
        """
        from .cg_mrc_refine import _load_mrc, _trilinear_interpolation, _BEAD_WEIGHTS

        start_time = time.time()
        filename = fix_duplicate_resids(filename)
        na_type = self._detect_na_type(filename) if self.NA_type == "RNA" else self.NA_type
        print(f"[all2martini] file={filename}  detected na_type={na_type}")
        time_steps = torch.linspace(0, 1.0, n_steps + 1).to(self.device)
        j = NucleotideDatasetPredictionCGFM(filename, self.mapping_style, na_type)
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

        # ── Precompute bead validity mask + per-bead-type density weights ────
        # Mirrors rebuild_martini()'s masking: residues in mask_list_valid have
        # their 7th (SC4) slot marked invalid (padding, not a real bead).
        n_res = com_pos_valid.shape[0]
        mask_real = torch.as_tensor((mask_list_valid.cpu().numpy() * 7) + 6, dtype=torch.long, device=self.device)
        bead_valid = torch.ones(n_res * 7, dtype=torch.bool, device=self.device)
        bead_valid[mask_real] = False
        bead_types_cycle = ["BB1", "BB2", "BB3", "SC1", "SC2", "SC3", "SC4"] * n_res
        bead_weights_full = torch.tensor(
            [_BEAD_WEIGHTS.get(t, 1.0) for t in bead_types_cycle],
            dtype=torch.float32, device=self.device,
        )
        bead_weights_valid = bead_weights_full[bead_valid]

        # ── Load MRC density once ─────────────────────────────────────────────
        rho, origin, apix, xyz_size = _load_mrc(mrc_path, device=self.device)
        rho_max = rho.max()
        mean_com = torch.mean(com_pos_valid, dim=0)

        guidance_start = max(n_steps - guidance_steps, 0)
        n_guided = 0
        loss_first = loss_last = float("nan")

        for i in range(n_steps):
            with torch.no_grad():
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

            if i >= guidance_start:
                x_g = x.detach().clone().requires_grad_(True)
                # abs_pos = x_g + mean_com: the normalized loop frame and the
                # absolute (MRC) frame differ by this single constant offset.
                abs_pos = x_g.reshape(batch, -1, 3) + mean_com
                loss = torch.zeros((), device=self.device)
                for b in range(batch):
                    beads_b = abs_pos[b][bead_valid]
                    xyz_voxel = (beads_b - origin) / apix
                    rho_at_beads = _trilinear_interpolation(xyz_voxel, rho, xyz_size)
                    loss = loss + (bead_weights_valid * (1.0 - (rho_at_beads / rho_max).clamp(max=1.0))).sum()

                grad = torch.autograd.grad(loss, x_g)[0]
                grad_flat = grad.reshape(batch, -1, 3)
                grad_unit = grad_flat / grad_flat.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                step = (guidance_scale * grad_unit).reshape_as(x_g)
                x = (x_g - step).detach()

                loss_last = loss.item()
                if n_guided == 0:
                    loss_first = loss_last
                n_guided += 1

        if n_guided:
            print(
                f"  [mrc guidance] injected density gradient into last {n_guided}/{n_steps} steps  "
                f"guidance_scale={guidance_scale}  density_loss: {loss_first:.3f} -> {loss_last:.3f}"
            )

        x -= com_pos_valid_norm.unsqueeze(1).unsqueeze(0)
        martini_pos = rebuild_martini(x.cpu(), com_pos_valid, mask_list_valid, resname_valid, segname_valid, output_path=output)
        return martini_pos, {"inference": round(time.time() - start_time, 3)}
