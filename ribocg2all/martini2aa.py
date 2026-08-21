import os
import sys
import contextlib
import ctypes
import torch
from .dataloader import (
    NucleotideDatasetPredictionCG_file,
    NucleotideDatasetPredictionCG_aug,
)
from .mapping import fix_duplicate_resids
from .models import DiT_FM, convert_legacy_attn_state_dict
from psfgen import PsfGen
import time
import traceback
import MDAnalysis as mda
from scipy.spatial.distance import cdist
from collections import Counter
import numpy as np
from .dataloader import cg_format_training
from Bio import PDB


_RNA_CHARMM_MAP = {"ADE": "  A", "GUA": "  G", "CYT": "  C", "URA": "  U"}
_DNA_CHARMM_MAP = {"ADE": " DA", "GUA": " DG", "CYT": " DC", "THY": " DT"}
# Applied to DNA segments: DNA base names plus URA→U (an RNA uridine that
# somehow lands in a DNA segment is still renamed to its own RNA name).
_DNA_CHARMM_MAP_FULL = {**_DNA_CHARMM_MAP, "URA": "  U"}


def _rename_charmm_resnames(pdb_path: str, dna_segids: "set[str]") -> None:
    """Rename CHARMM topology resnames in a PDB to standard PDB resnames.

    psfgen writes ADE/GUA/CYT/URA/THY (topology names); this converts them
    to A/G/C/U (RNA) or DA/DG/DC/DT (DNA) in the resName field (cols 17-20).

    The DNA-vs-RNA decision is made **per segment** (via ``dna_segids``, the
    set of SEGIDs — cols 73-76 — that were built as DNA) rather than once for
    the whole file.  This keeps a DNA+RNA hybrid correct: RNA residues in an
    RNA segment stay A/G/C/U instead of being globally relabelled DA/DG/DC.
    """
    lines = []
    try:
        with open(pdb_path) as f:
            raw = f.readlines()
        from collections import Counter
        rn_counts = Counter(
            line[17:20] for line in raw if line.startswith(("ATOM  ", "HETATM"))
        )
        print(f"[martini2aa rename] dna_segids={sorted(dna_segids)}  resnames_in_file={dict(rn_counts)}")
        for line in raw:
            if line.startswith(("ATOM  ", "HETATM")):
                segid = line[72:76].strip() if len(line) > 72 else ""
                name_map = _DNA_CHARMM_MAP_FULL if segid in dna_segids else _RNA_CHARMM_MAP
                rn = line[17:20]
                if rn in name_map:
                    line = line[:17] + name_map[rn] + line[20:]
            lines.append(line)
        with open(pdb_path, "w") as f:
            f.writelines(lines)
    except Exception:
        import traceback as _tb
        print("[martini2aa rename] EXCEPTION:", _tb.format_exc())


@contextlib.contextmanager
def _silence_fd():
    """Redirect C-level stdout/stderr to /dev/null (suppresses C extension prints)."""
    sys.stdout.flush()
    sys.stderr.flush()
    devnull = os.open(os.devnull, os.O_WRONLY)
    old_stdout = os.dup(1)
    old_stderr = os.dup(2)
    try:
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        yield
    finally:
        # Flush all C stdio buffers while fd still points to /dev/null
        # This prevents buffered output from appearing after fd is restored
        try:
            ctypes.CDLL(None).fflush(None)
        except Exception:
            pass
        os.dup2(old_stdout, 1)
        os.dup2(old_stderr, 2)
        os.close(old_stdout)
        os.close(old_stderr)
        os.close(devnull)


def _na_type_from_resnames(resnames) -> str:
    """Infer 'DNA' or 'RNA' from a collection of residue names.

    Standard PDB naming convention:
      DNA residues carry a 'D' prefix  → DA, DT, DC, DG
      RNA residues use single letters  → A, U, C, G

    Any 'D'-prefixed nucleotide name is sufficient to classify as DNA.
    """
    if any(name.startswith("D") and len(name) == 2 for name in resnames):
        return "DNA"
    return "RNA"


def _detect_na_type(u: "mda.Universe") -> str:
    """Infer 'DNA' or 'RNA' from residue names in an MDAnalysis Universe."""
    return _na_type_from_resnames(set(u.residues.resnames))


def filling_atom(pdb_file, mode=None):
    """Fill in missing atoms using psfgen.

    Parameters
    ----------
    pdb_file:
        Path to the input PDB file (backbone-only output from the model).
    mode:
        ``"RNA"``, ``"DNA"``, or *None*.  When *None* the nucleic-acid type is
        detected automatically **per segment** from its residue names, so a
        DNA+RNA hybrid keeps each strand's correct chemistry.  When ``"RNA"``
        or ``"DNA"`` is given it is forced on every segment.
    """
    gen = None
    u = None
    tmp_files = []
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))

        u = mda.Universe(pdb_file)
        file_name = pdb_file.split(".pdb")[0]

        # Decide DNA/RNA per segment (auto) or force it from an explicit mode.
        seg_is_dna = {}
        for seg in u.segments:
            if mode is None:
                seg_is_dna[seg.segid] = (
                    _na_type_from_resnames(set(seg.residues.resnames)) == "DNA"
                )
            else:
                seg_is_dna[seg.segid] = (mode == "DNA")

        # Prepare per-segment tmp PDB files (MDAnalysis writes before psfgen)
        for seg in u.segments:
            segid = seg.segid
            tmp_pdb = f"{file_name}_{segid}_tmp.pdb"
            sel = u.select_atoms(f"segid {segid}")
            with mda.Writer(tmp_pdb) as W:
                W.write(sel)
            tmp_files.append(tmp_pdb)

        # Run psfgen entirely with C-level stdout/stderr silenced
        with _silence_fd():
            gen = PsfGen(output="/dev/null")
            gen.read_topology(os.path.join(script_dir, "top_all36_na.rtf"))

            gen.alias_residue(top_resname="ADE", pdb_resname="A")
            gen.alias_residue(top_resname="GUA", pdb_resname="G")
            gen.alias_residue(top_resname="CYT", pdb_resname="C")
            gen.alias_residue(top_resname="URA", pdb_resname="U")
            gen.alias_residue(top_resname="ADE", pdb_resname="DA")
            gen.alias_residue(top_resname="GUA", pdb_resname="DG")
            gen.alias_residue(top_resname="CYT", pdb_resname="DC")
            gen.alias_residue(top_resname="THY", pdb_resname="DT")

            for segid, tmp_pdb in zip(
                [seg.segid for seg in u.segments], tmp_files
            ):
                gen.add_segment(segid=segid, pdbfile=tmp_pdb)
                if seg_is_dna[segid]:
                    # Deoxyribose patches: DEO5 on the 5'-terminal residue,
                    # DEOX on all internal residues (DEOX also switches P→P2 for
                    # the CHARMM 2011 DNA zeta update — DEO5 does not).  Residue
                    # order follows the segment PDB, so the first is the 5' end.
                    resids = [str(res.resid)
                              for res in u.select_atoms(f"segid {segid}").residues]
                    if resids:
                        gen.patch(patchname="DEO5", targets=[(segid, resids[0])])
                        for resid in resids[1:]:
                            gen.patch(patchname="DEOX", targets=[(segid, resid)])
                gen.read_coords(segid=segid, filename=tmp_pdb)

            gen.regenerate_angles()
            gen.regenerate_dihedrals()
            gen.guess_coords()
            gen.write_pdb(filename=file_name + ".pdb")

        # psfgen writes CHARMM topology residue names (ADE/GUA/CYT/URA/THY).
        # Rename them back to standard PDB names so downstream tools see the
        # correct residue names (DA/DG/DC/DT for DNA, A/G/C/U for RNA).
        dna_segids = {s for s, isd in seg_is_dna.items() if isd}
        _rename_charmm_resnames(file_name + ".pdb", dna_segids)

    except Exception:
        print(traceback.format_exc())
        if os.path.exists(pdb_file):
            os.remove(pdb_file)

    finally:
        if u is not None:
            u.trajectory.close()
        if gen is not None:
            del gen
        for tmp in tmp_files:
            if os.path.exists(tmp):
                os.remove(tmp)


def dm(coord_key):
    pos = np.array(coord_key)
    dist_matrix = cdist(pos, pos, metric="euclidean")
    return torch.from_numpy(dist_matrix).to(torch.float32)


def move_without_pad(coords):
    mask = (coords != 0).any(dim=-1, keepdim=True)
    coords_sum = (coords * mask).sum(dim=(1, 2), keepdim=True)
    count = mask.sum(dim=(1, 2), keepdim=True).float()
    centroid = coords_sum / count
    coords_centered = coords - centroid
    coords_centered = coords_centered * mask
    return coords_centered, centroid


def filter_res_seg(nums, labels, labels2, group_key=None):
    # group_key, if provided, is used to detect residue boundaries (e.g. resindices
    # which are always unique per physical residue). nums still provides the actual
    # values (resids) that appear in the output PDB.
    _key = group_key if group_key is not None else nums
    seen = []
    unique_nums = []
    prev_item = object()  # sentinel
    for i, k in enumerate(_key):
        if k != prev_item:
            seen.append(i)
            unique_nums.append(nums[i])
            prev_item = k
    unique_labels = [labels[i] for i in seen]
    unique_labels2 = [labels2[i] for i in seen]
    return unique_nums, unique_labels, unique_labels2


def move_toward(p1, p2, target_dist=1.6):
    direction = p2 - p1
    dist = direction.norm(dim=-1, keepdim=True)
    unit = direction / dist
    return p2 - unit * target_dist


def rebuild_aa(pred_, types_list, resid_key, resname_key, segname_key, mask_real, mode, output_path="", device="cpu", add_hydro=False):
    chain_trans = torch.linalg.norm(pred_[:, :-1, 1, :] - pred_[:, 1:, 1, :], dim=2, keepdim=True)
    mask_o3 = (chain_trans < 8).squeeze().nonzero(as_tuple=True)[0]
    mask_o31 = mask_o3 + 1
    pred_[:, mask_o3, 9, :] = pred_[:, mask_o31, 0, :]
    pred_ = pred_[:, :, 1:, :]

    name_list = []
    resid_list = []
    resname_list = []
    segname_list = []

    for res_item in range(len(types_list)):
        name_list += types_list[res_item]
        resname_list += [resname_key[res_item]] * len(types_list[res_item])
        segname_list += [segname_key[res_item]] * len(types_list[res_item])
        resid_list += [resid_key[res_item]] * len(types_list[res_item])

    with open(output_path, "w") as f:
        cg_coords = pred_[mask_real].reshape(-1, 3)
        f.write(f"MODEL        {0}\n")
        for i in range(cg_coords.shape[0]):
            seg = segname_list[i] if segname_list[i] else "A"
            # PDB format requires chain ID to be exactly 1 character (col 22).
            # Python's {:1s} does NOT truncate — it only sets a minimum width.
            # Multi-char segids (e.g. "R000") shift the coordinate columns and
            # make MDAnalysis fail to parse coordinates.  We truncate to the
            # first character here and preserve the full segid in the PDB
            # segment-ID field (columns 73-76) so filling_atom can recover it.
            chain_char = seg[0]
            seg_field  = seg[:4]
            line = (
                "ATOM  {serial:5d} {name:^4s} {resName:>3s} "
                "{chainID:1s}{resSeq:4d}    "
                "{x:8.3f}{y:8.3f}{z:8.3f}"
                "{occupancy:6.2f}{bFactor:6.2f}      "
                "{segID:<4s}  {element:>2s}"
            ).format(
                serial=i + 1,
                name=name_list[i],
                resName=resname_list[i],
                chainID=chain_char,
                resSeq=resid_list[i],
                x=float(cg_coords[i, 0]),
                y=float(cg_coords[i, 1]),
                z=float(cg_coords[i, 2]),
                occupancy=1.00,
                bFactor=0.00,
                segID=seg_field,
                element=" A",
            )
            f.write(line + "\n")
        f.write(f"TER\nENDMDL\n")

    if add_hydro:
        # mode="auto" → let filling_atom detect DNA/RNA from residue names
        filling_atom(output_path, mode=None if mode == "auto" else mode)


class martini2aa:
    def __init__(self, model_path: str, size: int = 22, device: str = "cpu", NA_type: str = "auto"):
        model = DiT_FM(feats_dim=38, d_model=1024, n_layers=18, d_threshold=8, nhead=16, coord_dim=87, output_dim=69, mode="martini2aa")
        model.to(device)
        ckpt = torch.load(model_path, map_location=device)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        state_dict = convert_legacy_attn_state_dict(state_dict)
        model.load_state_dict(state_dict)
        self.model = model
        self.device = device
        self.NA_type = NA_type

    def _prepare_inputs(self, cg_model, data):
        batch_graph = data["graph"].unsqueeze(0)
        mask_list = data["mask"].unsqueeze(0)
        seq_embed = data["embed"].unsqueeze(0)
        res_list = data["res_list"]
        resid_, seg_, resn_ = filter_res_seg(
            cg_model["martini"]["resids"],
            cg_model["martini"]["segids"],
            cg_model["martini"]["resname"],
            group_key=cg_model["martini"].get("resindices"),
        )

        martini_pos, _ = cg_format_training([cg_model], mode="martini")
        martini_pos = martini_pos.unsqueeze(0)[:, :, :-1, :]
        _, shift_fragment = move_without_pad(martini_pos)
        martini_pos -= shift_fragment
        martini_pos = martini_pos.to(self.device)

        bb1_bb2_v = martini_pos[:, :, 0, :] - martini_pos[:, :, 1, :]
        crosschain = torch.where(
            torch.linalg.norm(martini_pos[0, 1:, 0, :] - martini_pos[0, :-1, 2, :], dim=1) > 5
        )[0]
        bb3_bb1_v = torch.cat(
            [
                torch.tensor([0, 0, 0], device=self.device).repeat(1, 1, 1),
                martini_pos[:, 1:, 0, :] - martini_pos[:, :-1, 2, :],
            ],
            dim=1,
        )
        bb3_bb1_v[:, crosschain + 1, :] = torch.tensor([0, 0, 0], dtype=torch.float32, device=self.device).repeat(1, 1, 1)

        condition_feature = torch.cat([seq_embed.to(self.device), batch_graph.to(self.device), bb1_bb2_v, bb3_bb1_v], dim=2)
        dm_feature = dm((torch.mean(martini_pos[:, :, :3], dim=2)[0].cpu().numpy())).to(self.device)

        return martini_pos, shift_fragment, condition_feature, dm_feature, res_list, resid_, seg_, resn_, mask_list

    def _run_diffusion(self, martini_pos, condition_feature, dm_feature, n_steps=100):
        # martini_pos: (B, N_res, 4, 3)  —  B=1 for single chain, B>1 for batched chains
        B = martini_pos.shape[0]
        x = torch.randn_like(torch.zeros((B, martini_pos.shape[1], 23, 3)), device=self.device) * 0.003
        time_steps = torch.linspace(0, 1.0, n_steps + 1).to(self.device)

        x[:, :, [0, 1, 2, 3, 4], :] += martini_pos[:, :, 0, :].unsqueeze(2)
        x[:, :, [5, 6, 7], :] += martini_pos[:, :, 1, :].unsqueeze(2)
        x[:, :, [8, 9, 10, 11], :] += martini_pos[:, :, 2, :].unsqueeze(2)
        x[:, :, 12:, :] += martini_pos[:, :, 3, :].unsqueeze(2)

        with torch.no_grad():
            for i in range(n_steps):
                x = torch.cat([martini_pos, x], dim=2)
                x = self.model.step(x, time_steps[i], time_steps[i + 1], condition_feature, dccm=dm_feature)
        return x

    def inference_from_file(self, filename: str, output: str, n_steps: int = 100):
        filename = fix_duplicate_resids(filename)
        j = NucleotideDatasetPredictionCG_file(filename)
        data = j.__getitem__(0)
        cg_model = data["cg_data"]

        martini_pos, shift_fragment, condition_feature, dm_feature, res_list, resid_, seg_, resn_, mask_list = self._prepare_inputs(cg_model, data)
        x = self._run_diffusion(martini_pos, condition_feature, dm_feature, n_steps)

        x = x.cpu() + shift_fragment
        rebuild_aa(x, res_list, resid_, resn_, seg_, mask_list.to(bool), self.NA_type, output_path=output, add_hydro=True)

    def inference_from_martini(self, martini_input: dict, output: str, n_steps: int = 100):
        stage1_time = time.time()
        j = NucleotideDatasetPredictionCG_aug(martini_input)
        data = j.__getitem__(0)
        cg_model = data["cg_data"]

        martini_pos, shift_fragment, condition_feature, dm_feature, res_list, resid_, seg_, resn_, mask_list = self._prepare_inputs(cg_model, data)
        x = self._run_diffusion(martini_pos, condition_feature, dm_feature, n_steps)

        x = x.cpu() + shift_fragment
        rebuild_aa(x, res_list, resid_, resn_, seg_, mask_list.to(bool), self.NA_type, output_path=output, add_hydro=True)

        return {"inference": round(time.time() - stage1_time, 3)}

    def inference_from_martini_batch(
        self,
        martini_inputs: list[dict],
        outputs: list[str],
        n_steps: int = 100,
    ) -> dict:
        """Process multiple chains of the **same length** in one batched forward pass.

        All chains must have the same number of residues.  Each chain is
        prepared independently (correct per-chain geometry / embeddings), then
        stacked along the batch dimension so the model runs a single forward
        pass for all of them at once.

        Parameters
        ----------
        martini_inputs:
            List of martini_info dicts (one per chain), as returned by
            ``cg2martini.inference``.
        outputs:
            Output PDB paths, one per chain (same order as *martini_inputs*).
        """
        t0 = time.time()

        # ── Prepare each chain individually ──────────────────────────────────
        prepared = []
        for mi in martini_inputs:
            j    = NucleotideDatasetPredictionCG_aug(mi)
            data = j.__getitem__(0)
            prepared.append(self._prepare_inputs(data["cg_data"], data))

        # Unpack: (martini_pos, shift, condition, dm, res_list, resid, seg, resn, mask)
        martini_pos_b   = torch.cat([p[0] for p in prepared], dim=0)       # (N, N_res, 4, 3)
        condition_b     = torch.cat([p[2] for p in prepared], dim=0)       # (N, N_res, feat)
        dm_b            = torch.stack([p[3] for p in prepared], dim=0)     # (N, N_res, N_res)

        # ── Single batched forward pass ───────────────────────────────────────
        x = self._run_diffusion(martini_pos_b, condition_b, dm_b, n_steps)  # (N, N_res, 23, 3)

        # ── Write one output PDB per chain ────────────────────────────────────
        for i, output in enumerate(outputs):
            xi = x[i : i + 1].cpu() + prepared[i][1]   # shift_fragment
            rebuild_aa(
                xi,
                prepared[i][4],   # res_list
                prepared[i][5],   # resid_
                prepared[i][7],   # resn_
                prepared[i][6],   # seg_
                prepared[i][8].to(bool),  # mask_list
                self.NA_type,
                output_path=output,
                add_hydro=True,
            )

        return {"inference": round(time.time() - t0, 3)}
