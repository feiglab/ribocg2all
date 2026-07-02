from __future__ import annotations

from .all2martini import cg2martini
from .martini2aa import martini2aa
from cg2all import run_convert as cg2all_run_convert
from cg2all.script.convert_cg2all import _CG_MODEL_ALIASES as _CG2ALL_MODEL_ALIASES
from .weights_manager import get_weights_dir, ensure_weights
import argparse
import time
import traceback
import torch
import os
import shutil
import tempfile
from pathlib import Path
from .dataloader import get_absolute_file_paths_listdir
import numpy as np
import MDAnalysis as mda

# CHARMM parameter files bundled with the package
_PKG_DIR = Path(__file__).parent
_PARAM_FILES = [
    str(_PKG_DIR / "par_all36_na.prm"),
    str(_PKG_DIR / "par_all36_prot.prm"),
]


# Residue names recognised as nucleic acids
_NA_RESNAMES = {
    "DG", "DC", "DT", "DA",
    "A", "U", "C", "G",
    "GUA", "ADE", "CYT", "URA", "THY",
}


def _detect_segments(pdb_path: str) -> tuple[list[str], list[str]]:
    """Return (protein_segids, na_segids) for a CG PDB file.

    Segments are classified by their residue names.  A segment whose resnames
    are *all* NA names is an NA segment; a segment whose resnames are *all*
    non-NA names is a protein segment.  Mixed segments are added to *both*
    lists — the caller must use resname-aware selection when writing them.
    """
    u = mda.Universe(pdb_path)
    try:
        protein_segs, na_segs = [], []
        for seg in u.segments:
            resnames = set(seg.residues.resnames)
            na_part   = resnames & _NA_RESNAMES
            prot_part = resnames - _NA_RESNAMES
            if na_part:
                na_segs.append(seg.segid)
            if prot_part:
                protein_segs.append(seg.segid)
        return protein_segs, na_segs
    finally:
        u.trajectory.close()


def _fmt_coord(v: float) -> str:
    """Format a coordinate into the PDB 8-char field (%.3f convention).

    Standard PDB uses %8.3f for x/y/z, which overflows for |v| >= 10000.
    When the value is too wide we reduce decimal places until it fits so the
    column alignment is preserved and MDAnalysis / MDtraj can still parse it.
    """
    for dec in (3, 2, 1, 0):
        s = f"{v:.{dec}f}"
        if len(s) <= 8:
            return s.rjust(8)
    return f"{v:8g}"


def _write_atoms_pdb(atoms, out_path: str) -> None:
    """Write an MDAnalysis AtomGroup to PDB using strict column-aligned format.

    MDAnalysis's built-in PDB writer can produce atom-name fields that are
    only 3 characters wide (instead of the PDB-standard 4) when the element
    symbol is unknown.  That shifts every subsequent field left by one column,
    causing MDtraj (used by cg2all) to raise "Misaligned residue name".

    This writer always produces the canonical 80-column ATOM record so both
    MDAnalysis and MDtraj can round-trip the file without issue.
    """
    with open(out_path, "w") as f:
        for i, atom in enumerate(atoms):
            # Prefer the original chain-ID letter (PDB col 22, atom.chainID in
            # MDAnalysis >= 2.x) over atom.segid, which can be the 4-char legacy
            # SEGID field (cols 73-76) and would collapse multiple chains into
            # the same letter, breaking per-chain disorder mode processing.
            chain = (getattr(atom, "chainID", "") or "").strip()
            if not chain:
                chain = (atom.segid or "A")[0]
            chain = chain[0]  # guard: always single character
            x, y, z = atom.position
            f.write(
                "ATOM  {serial:5d} {name:<4s} {resname:>3s} {chain:1s}{resid:4d}    "
                "{x}{y}{z}  1.00  0.00\n".format(
                    serial=i + 1,
                    name=atom.name,
                    resname=atom.resname,
                    chain=chain,
                    resid=int(atom.resid),
                    x=_fmt_coord(float(x)),
                    y=_fmt_coord(float(y)),
                    z=_fmt_coord(float(z)),
                )
            )
        f.write("END\n")


def _write_segments(pdb_path: str, segids: list[str], out_path: str,
                    na_only: bool = False, prot_only: bool = False) -> None:
    """Write selected segments to a new PDB file.

    Parameters
    ----------
    na_only:
        When True, restrict selection to residues whose names are in
        ``_NA_RESNAMES``.  Use this when writing the NA file for mixed segments.
    prot_only:
        When True, restrict selection to residues whose names are *not* in
        ``_NA_RESNAMES``.  Use this when writing the protein file for mixed
        segments so that RNA residues are excluded.
    """
    u = mda.Universe(pdb_path)
    try:
        seg_str = "segid " + " ".join(segids)
        if na_only:
            resname_str = " ".join(_NA_RESNAMES)
            sel_str = f"({seg_str}) and (resname {resname_str})"
        elif prot_only:
            resname_str = " ".join(_NA_RESNAMES)
            sel_str = f"({seg_str}) and not (resname {resname_str})"
        else:
            sel_str = seg_str
        sel = u.select_atoms(sel_str)
        _write_atoms_pdb(sel, out_path)
    finally:
        u.trajectory.close()


def _apply_input_resnames(output_pdb: str, ref_pdb: str) -> None:
    """Overwrite resnames in output_pdb using the original input PDB as ground truth.

    Builds a (chain, resid) → resname map from ref_pdb (the original all-atom
    input), then replaces the resname field (cols 18-20, [17:20]) in every
    ATOM/HETATM line of output_pdb where the key matches.  Coordinates and all
    other fields are left untouched.
    """
    ref_map: dict[tuple[str, str], str] = {}
    try:
        with open(ref_pdb) as f:
            for line in f:
                if line.startswith(("ATOM  ", "HETATM")):
                    chain = line[21]
                    resid = line[22:26].strip()
                    resname_raw = line[17:20]
                    key = (chain, resid)
                    if key not in ref_map:
                        ref_map[key] = resname_raw
    except Exception:
        return

    if not ref_map:
        return

    lines = []
    changed = 0
    try:
        with open(output_pdb) as f:
            for line in f:
                if line.startswith(("ATOM  ", "HETATM")):
                    chain = line[21]
                    resid = line[22:26].strip()
                    key = (chain, resid)
                    if key in ref_map and line[17:20] != ref_map[key]:
                        line = line[:17] + ref_map[key] + line[20:]
                        changed += 1
                lines.append(line)
        with open(output_pdb, "w") as f:
            f.writelines(lines)
        if changed:
            print(f"  [resname fix] applied {changed} resname corrections from input reference")
    except Exception:
        pass


def merge_pdb(pdb_files: list[str], output_path: str) -> None:
    """Merge multiple all-atom PDB files into one, renumbering atom serials.

    Uses direct PDB text concatenation rather than MDAnalysis read+write to
    preserve the chain letter (col 22) and SEGID (cols 73-76) exactly as
    written by psfgen.  Only ATOM/HETATM and TER records are kept; MODEL,
    REMARK, END are dropped and a single END is appended at the end.
    """
    serial = 1
    with open(output_path, "w") as fout:
        for pdb_file in pdb_files:
            with open(pdb_file) as fin:
                for line in fin:
                    if line.startswith(("ATOM  ", "HETATM")):
                        # PDB serial field is 5 chars (max 99999). Wrap modulo
                        # 100000 so the field never overflows to 6+ chars, which
                        # would shift every subsequent column and break float
                        # parsing of the coordinate fields.
                        fout.write(f"ATOM  {serial % 100000:5d}{line[11:]}")
                        serial += 1
                    elif line.startswith("TER"):
                        fout.write(line)
    with open(output_path, "a") as fout:
        fout.write("END\n")


# Valid CG styles understood by the ribocg2all NA pipeline
_VALID_NA_MODES = ("martini", "com", "c4p", "pc4pn", "p", "c3p")

# cg2all single-bead models whose input PDB must have every bead named "CA"
_SINGLE_BEAD_CA_MODELS = {"CalphaBasedModel", "ResidueBasedModel"}

# Canonical cg2all model names shown in the help text (aliases like "CA", "ca" also accepted)
_PROT_MODE_CANONICAL = (
    "CalphaBasedModel", "ResidueBasedModel",
    "Martini", "Martini3", "PRIMO",
    "BackboneModel", "MainchainModel",
    "CalphaCMModel", "CalphaSCModel", "SidechainModel",
)


def _add_common_na_args(parser: argparse.ArgumentParser) -> None:
    """Add NA/protein/minimisation flags shared by both CLI modes."""
    parser.add_argument("--mode_na", type=str, default="com",
                        help=f"CG style for nucleic acids (default: com). "
                             f"Choices: {', '.join(_VALID_NA_MODES)}")
    parser.add_argument("--mode_prot", type=str, default="ResidueBasedModel",
                        help=(
                            "Coarse-grained representation to use (optional, default=ResidueBasedModel). "
                            "CalphaBasedModel: CA-trace (atom names should be 'CA'). "
                            "ResidueBasedModel: Residue center-of-mass (atom names should be 'CA'). "
                            "SidechainModel: Sidechain center-of-mass (atom names should be 'SC'). "
                            "CalphaCMModel: CA-trace + Residue center-of-mass (atom names should be 'CA' and 'CM'). "
                            "CalphaSCModel: CA-trace + Sidechain center-of-mass (atom names should be 'CA' and 'SC'). "
                            "BackboneModel: Model only with backbone atoms (N, CA, C). "
                            "MainchainModel: Model only with mainchain atoms (N, CA, C, O). "
                            "Martini: Martini model. "
                            "Martini3: Martini3 model. "
                            "PRIMO: PRIMO model. "
                            "Short aliases such as CA, RES, BB, MC are also accepted."
                        ))
    parser.add_argument("--weights", type=str, default=None,
                        help="Weights directory (default: ~/.ribocg2all/weights or $RIBOCG2ALL_WEIGHTS)")
    parser.add_argument("--mode_disorder", action="store_true", default=False,
                        help="Disorder mode for nucleic acids (default: False). "
                             "When enabled, each chain is processed independently instead of being "
                             "concatenated into a single sequence.")
    parser.add_argument("--minimize", action="store_true", dest="minimize",
                        default=False,
                        help="Run CHARMM energy minimisation after backmapping (default: disabled). "
                             "Steps: 500 (disorder) / 100 (complex) / 100 (simple protein or NA).")


def get_parameter():
    import sys

    # ── Sub-command: ribocg2all mrc <input> <mrc> <output> [opts] ────────────
    if len(sys.argv) > 1 and sys.argv[1] == "mrc":
        parser = argparse.ArgumentParser(
            prog="ribocg2all mrc",
            description=(
                "CryoEM density-guided backmapping. "
                "Refines Martini bead positions with gradient descent on the MRC map "
                "before all-atom reconstruction."
            ),
        )
        parser.add_argument("input",  help="Input CG PDB file")
        parser.add_argument("mrc",    help="CryoEM density map (.mrc), or a directory of .mrc files "
                                             "when input is a directory — paired with each PDB by "
                                             "matching filename stem (e.g. 3JCA.pdb <-> 3JCA.mrc)")
        parser.add_argument("output", help="Output directory")
        _add_common_na_args(parser)
        parser.add_argument("--n_steps",    type=int,   default=200,
                            help="[post-hoc mode] MRC gradient-descent steps (default: 200)")
        parser.add_argument("--lr",         type=float, default=0.01,
                            help="[post-hoc mode] Adam learning rate in Å/step (default: 0.01)")
        parser.add_argument("--lambda_reg", type=float, default=0.5,
                            help="[post-hoc mode] Regularisation weight keeping beads near initial "
                                 "positions (default: 0.5)")
        parser.add_argument("--in_loop_guidance", action="store_true", default=False,
                            help="Inject density guidance into the last --guidance_steps of "
                                 "all2martini's flow-matching sampler, instead of refining bead "
                                 "positions after generation finishes (post-hoc, default). "
                                 "Ignored when --mode_na martini.")
        parser.add_argument("--guidance_steps", type=int, default=20,
                            help="[in-loop mode] Number of final flow-matching steps to guide "
                                 "(default: 20)")
        parser.add_argument("--guidance_scale", type=float, default=0.05,
                            help="[in-loop mode] Å moved per guided step, along the density "
                                 "gradient's unit direction (default: 0.05)")
        args = parser.parse_args(sys.argv[2:])
        return {
            "input":         args.input,
            "output":        args.output,
            "mode_na":       args.mode_na,
            "mode_prot":     args.mode_prot,
            "weights":       args.weights,
            "mode_disorder": args.mode_disorder,
            "minimize":      args.minimize,
            "mrc":           args.mrc,
            "mrc_n_steps":   args.n_steps,
            "mrc_lr":        args.lr,
            "mrc_lambda_reg": args.lambda_reg,
            "mrc_in_loop":       args.in_loop_guidance,
            "mrc_guidance_steps": args.guidance_steps,
            "mrc_guidance_scale": args.guidance_scale,
        }

    # ── Default mode: ribocg2all --input ... --output_path ... ───────────────
    parser = argparse.ArgumentParser(
        description=(
            "Back-mapping from Coarse-Grained to All-Atom (Nucleic acid / Protein / Complex). "
            "For cryo-EM density-guided backmapping use: ribocg2all mrc --help"
        )
    )
    parser.add_argument("--input",       type=str, required=True,  help="Input CG PDB file or directory")
    parser.add_argument("--output_path", type=str, required=True,  help="Output directory path")
    _add_common_na_args(parser)

    args = parser.parse_args()
    return {
        "input":         args.input,
        "output":        args.output_path,
        "mode_na":       args.mode_na,
        "mode_prot":     args.mode_prot,
        "weights":       args.weights,
        "mode_disorder": args.mode_disorder,
        "minimize":      args.minimize,
        "mrc":           None,
        "mrc_n_steps":   200,
        "mrc_lr":        0.01,
        "mrc_lambda_reg": 0.5,
        "mrc_in_loop":       False,
        "mrc_guidance_steps": 20,
        "mrc_guidance_scale": 0.05,
    }


def run_backmapping(
    input: str,
    output: str,
    mode_na: str = "com",
    mode_prot: str = "ResidueBasedModel",
    weights: str | None = None,
    mode_disorder: bool = False,
    minimize: bool = False,
    mrc: str | None = None,
    mrc_n_steps: int = 200,
    mrc_lr: float = 0.01,
    mrc_lambda_reg: float = 0.5,
    mrc_in_loop: bool = False,
    mrc_guidance_steps: int = 20,
    mrc_guidance_scale: float = 0.05,
) -> None:
    """Back-map a coarse-grained PDB (or directory of PDBs) to all-atom.

    Parameters
    ----------
    input:
        Path to a single CG ``.pdb`` file, or a directory containing ``.pdb``
        files.  RNA/DNA and protein segments are detected automatically.
    output:
        Output directory.  Created if it does not exist.
    mode_na:
        CG representation used for nucleic acids.
        Choices: ``martini``, ``com``, ``c4p``, ``pc4pn``, ``p``, ``c3p``.
        Default: ``com``.
    mode_prot:
        cg2all model type for protein back-mapping.  Accepts canonical names
        (``CalphaBasedModel``, ``ResidueBasedModel``, ``Martini``, …) and
        short aliases (``CA``, ``RES``, ``BB``, ``MC``, …).
        Default: ``ResidueBasedModel``.
    weights:
        Path to the weights directory.  Falls back to
        ``~/.ribocg2all/weights`` or the ``$RIBOCG2ALL_WEIGHTS`` env var.
    mode_disorder:
        When *True*, each NA chain is processed independently instead of being
        concatenated into one long sequence.  Default: *False*.
    minimize:
        When *True*, run CHARMM energy minimisation (PSF mode) on the merged
        all-atom output using the bundled ``par_all36_na.prm`` /
        ``par_all36_prot.prm`` parameter files.  Default: *False*.
    mrc:
        Optional path to a cryo-EM density map (``.mrc``), or a directory of
        ``.mrc`` files (paired with each input PDB by matching filename stem)
        when ``input`` is also a directory.  When provided, Martini bead
        positions are guided toward the density.  Has no effect when
        ``mode_na == "martini"``.
    mrc_n_steps, mrc_lr, mrc_lambda_reg:
        Post-hoc mode (default, ``mrc_in_loop=False``): Adam gradient-descent
        hyperparameters applied to the *finished* Martini bead positions
        after all2martini generation completes.
    mrc_in_loop:
        When *True*, inject density guidance into the last
        ``mrc_guidance_steps`` steps of all2martini's own flow-matching
        sampler instead of refining the finished bead positions afterward.
    mrc_guidance_steps, mrc_guidance_scale:
        In-loop mode (``mrc_in_loop=True``) hyperparameters: number of final
        flow-matching steps to guide, and the per-step nudge size in Å along
        the density gradient's unit direction.

    Examples
    --------
    >>> from ribocg2all.backmapping import run_backmapping
    >>> run_backmapping("input.pdb", "output/")
    >>> run_backmapping("input.pdb", "output/", mode_na="com", mode_prot="CA")
    >>> run_backmapping("input.pdb", "output/", mode_disorder=True)
    >>> run_backmapping("input.pdb", "output/", minimize=True)
    >>> run_backmapping("input.pdb", "output/", mrc="density.mrc")
    """
    input_name  = input
    output_name = output

    weights_dir = get_weights_dir(weights)

    if mode_na not in _VALID_NA_MODES:
        raise ValueError(f"Unsupported --mode_na '{mode_na}'. Use: {', '.join(_VALID_NA_MODES)}")
    if mode_prot not in _CG2ALL_MODEL_ALIASES:
        raise ValueError(
            f"Unsupported --mode_prot '{mode_prot}'. "
            f"Canonical names: {', '.join(_PROT_MODE_CANONICAL)}. "
            f"Run 'ribocg2all --help' for all accepted aliases."
        )

    # Auto-download NA weights before loading models
    ensure_weights(mode_na, weights_dir)

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    print("=" * 30)
    print(f"NA mode:    {mode_na}")
    print(f"Prot mode:  {mode_prot}")
    print(f"Device:     {device}")
    print(f"Weights:    {weights_dir}")
    if mrc is not None:
        if mrc_in_loop:
            print(f"MRC map:    {mrc}  (in-loop guidance: guidance_steps={mrc_guidance_steps}, "
                  f"guidance_scale={mrc_guidance_scale})")
        else:
            print(f"MRC map:    {mrc}  (post-hoc: n_steps={mrc_n_steps}, lr={mrc_lr}, lambda_reg={mrc_lambda_reg})")
    print("=" * 30)

    if ".pdb" in input_name:
        input_name_path = [input_name]
    else:
        input_name_path = get_absolute_file_paths_listdir(input_name)
        input_name_path = [i for i in input_name_path if ".pdb" in i]

    # ── Batch MRC mode: mrc points to a directory → pair each PDB with the
    # MRC file that shares its filename stem (e.g. 3JCA.pdb <-> 3JCA.mrc). ──
    mrc_dir_map: dict[str, str] | None = None
    if mrc is not None and os.path.isdir(mrc):
        mrc_dir_map = {}
        for fn in os.listdir(mrc):
            if fn.lower().endswith(".mrc"):
                mrc_dir_map[Path(fn).stem] = os.path.join(mrc, fn)
        print(f"MRC batch mode: {len(mrc_dir_map)} density map(s) found in {mrc}")

    if output_name[-1] != "/":
        output_name += "/"
    os.makedirs(output_name, exist_ok=True)

    start_time = time.time()

    # ── Load NA model (NA type auto-detected per file at inference time) ──────
    model_martini2aa = martini2aa(
        str(weights_dir / "best_martini.pth"),
        device=device,
        NA_type="auto",
    )

    if mode_na != "martini":
        model_all2martini = cg2martini(
            str(weights_dir / f"best_{mode_na}.pth"),
            mapping_style=mode_na,
            device=device,
        )
    else:
        model_all2martini = None

    # ── Process each file ─────────────────────────────────────────────────────
    for input_path in input_name_path:
        try:
            base         = Path(input_path).name
            stem         = base.replace(".pdb", "")
            output_cg    = output_name + stem + "_cg.pdb"
            output_final = output_name + base

            # Auto-detect whether the file contains protein, NA, or both
            protein_segs, na_segs = _detect_segments(input_path)

            if mrc_dir_map is not None:
                mrc_for_file = mrc_dir_map.get(stem)
                if mrc_for_file is None:
                    print(f"  Warning: no matching .mrc for '{stem}' in {mrc} — skipping MRC refinement for this file.")
            else:
                mrc_for_file = mrc

            _mrc_kw = dict(
                mrc_path=mrc_for_file, mrc_n_steps=mrc_n_steps,
                mrc_lr=mrc_lr, mrc_lambda_reg=mrc_lambda_reg,
                mrc_in_loop=mrc_in_loop,
                mrc_guidance_steps=mrc_guidance_steps,
                mrc_guidance_scale=mrc_guidance_scale,
            )

            if protein_segs:
                _run_complex(
                    input_path, output_final,
                    mode_na, mode_prot,
                    model_martini2aa, model_all2martini,
                    device,
                    weights_dir=weights_dir,
                    mode_disorder=mode_disorder,
                    **_mrc_kw,
                )
            else:
                if mode_disorder:
                    _run_na_disorder(
                        input_path, output_final,
                        mode_na, model_martini2aa, model_all2martini,
                        device=device,
                        **_mrc_kw,
                    )
                else:
                    _run_na_only(
                        input_path, output_final, output_cg,
                        mode_na, model_martini2aa, model_all2martini,
                        device=device,
                        **_mrc_kw,
                    )

            # ── Post-processing: energy minimisation ─────────────────────────
            if minimize and os.path.exists(output_final):
                is_complex = bool(protein_segs and na_segs)
                _run_minimize(output_final, mode_disorder=mode_disorder, is_complex=is_complex)

            # ── Fix resnames: use original input as ground truth ──────────────
            if os.path.exists(output_final):
                _apply_input_resnames(output_final, input_path)

        except Exception:
            print(traceback.format_exc())

    print("=" * 30)
    print(f"Total cost: {round(time.time() - start_time, 3)}s")
    print("=" * 30)


def _run_na_only(input_path, output_path, output_cg, mode_na, model_martini2aa, model_all2martini,
                 mrc_path=None, mrc_n_steps=200, mrc_lr=0.01, mrc_lambda_reg=0.5, device="cpu",
                 mrc_in_loop=False, mrc_guidance_steps=20, mrc_guidance_scale=0.05):
    """Run ribocg2all pipeline on a pure RNA/DNA input."""
    if mode_na != "martini":
        if mrc_path is not None and mrc_in_loop:
            martini_info, _ = model_all2martini.inference_with_mrc_guidance(
                input_path, output_cg, mrc_path,
                guidance_steps=mrc_guidance_steps, guidance_scale=mrc_guidance_scale,
            )
        else:
            martini_info, _ = model_all2martini.inference(input_path, output_cg, batch=1)
            if mrc_path is not None:
                from .cg_mrc_refine import refine_martini_with_mrc
                martini_info = refine_martini_with_mrc(
                    martini_info, mrc_path,
                    n_steps=mrc_n_steps, lr=mrc_lr, lambda_reg=mrc_lambda_reg,
                    device=device,
                )
        model_martini2aa.inference_from_martini(martini_info, output_path)
    else:
        model_martini2aa.inference_from_file(input_path, output_path)


def _run_na_disorder(input_path, output_path, mode_na, model_martini2aa, model_all2martini,
                     mrc_path=None, mrc_n_steps=200, mrc_lr=0.01, mrc_lambda_reg=0.5, device="cpu",
                     mrc_in_loop=False, mrc_guidance_steps=20, mrc_guidance_scale=0.05):
    """Disorder mode: process each NA chain independently, one at a time."""
    parts: list[str] = []
    # PDB chain ID is 1 char; cycle A-Z for >26 chains.
    # Lowercase letters and digits are excluded because psfgen only accepts
    # uppercase-letter segment IDs.  Each per-chain file is single-chain so
    # reusing a letter across different temp files is harmless.
    _CHAIN_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    def _detect_chains(path: str) -> tuple[list[list], str]:
        """Detect per-chain NA atom lists from a PDB file.

        Priority:
          1. SEGID (cols 73-76) — if multiple unique values exist
          2. col-22 chain letter — if multiple unique values exist
          3. TER records between NA atom blocks
          4. Resid restart (resid[n+1] < resid[n] − 5, i.e. numbering resets)
        The method that yields the most groups wins.
        """
        by_segid: dict[str, list] = {}
        by_col22: dict[str, list] = {}
        ter_groups: list[list] = []
        cur: list = []
        prev_resid: int | None = None

        with open(path) as fh:
            for raw in fh:
                if raw.startswith("TER"):
                    if cur:
                        ter_groups.append(cur)
                        cur = []
                        prev_resid = None
                    continue
                if not raw.startswith(("ATOM  ", "HETATM")) or len(raw) < 54:
                    continue
                if raw[17:20].strip() not in _NA_RESNAMES:
                    continue
                col22 = raw[21].strip() or "A"
                segid = raw[72:76].strip() if len(raw) > 72 else ""
                try:
                    aname = raw[12:16].strip()
                    resid = int(raw[22:26])
                    x, y, z = float(raw[30:38]), float(raw[38:46]), float(raw[46:54])
                except ValueError:
                    continue
                rec = (aname, raw[17:20].strip(), resid, x, y, z)
                by_segid.setdefault(segid or col22, []).append(rec)
                by_col22.setdefault(col22, []).append(rec)
                # Resid restart → implicit chain break (no TER in file)
                if prev_resid is not None and resid < prev_resid - 5:
                    if cur:
                        ter_groups.append(cur)
                        cur = []
                cur.append(rec)
                prev_resid = resid

        if cur:
            ter_groups.append(cur)

        print(f"  [diag] col-22 unique values : {sorted(by_col22.keys())}")
        print(f"  [diag] SEGID unique values  : {sorted(by_segid.keys())}")
        print(f"  [diag] TER/resid groups     : {len(ter_groups)}")

        # Pick whichever method gives the most chains
        best: tuple[list[list], str] = max(
            (list(by_segid.values()), "SEGID (cols 73-76)"),
            (list(by_col22.values()), "col-22 chain letter"),
            (ter_groups,              "TER/resid-restart"),
            key=lambda t: len(t[0]),
        )
        return best

    with tempfile.TemporaryDirectory() as tmpdir:
        # ── Step 1: detect chains ─────────────────────────────────────────────
        chain_groups, method = _detect_chains(input_path)
        n_chains = len(chain_groups)
        print(f"  Disorder mode: {n_chains} chain(s) via {method}")

        # ── Step 2 & 3: write per-chain PDB and run model ─────────────────────
        # Use integer index for filenames; cycle _CHAIN_CHARS for the 1-char
        # chain ID written inside each single-chain PDB (>26 chains are fine).
        for i, atoms in enumerate(chain_groups):
            letter = _CHAIN_CHARS[i % len(_CHAIN_CHARS)]
            c_in  = os.path.join(tmpdir, f"{i}_in.pdb")
            c_out = os.path.join(tmpdir, f"{i}_out.pdb")
            c_cg  = os.path.join(tmpdir, f"{i}_cg.pdb")

            with open(c_in, "w") as fout:
                for serial, (aname, resname, resid, x, y, z) in enumerate(atoms, 1):
                    fout.write(
                        "ATOM  {s:5d} {n:<4s} {r:>3s} {c:1s}{rid:4d}    "
                        "{x}{y}{z}  1.00  0.00\n".format(
                            s=serial, n=aname, r=resname, c=letter, rid=resid,
                            x=_fmt_coord(x), y=_fmt_coord(y), z=_fmt_coord(z),
                        )
                    )
                fout.write("END\n")
            print(f"    Chain {i} (letter={letter}): {len(atoms)} atoms")

            if mode_na != "martini":
                if mrc_path is not None and mrc_in_loop:
                    martini_info, _ = model_all2martini.inference_with_mrc_guidance(
                        c_in, c_cg, mrc_path,
                        guidance_steps=mrc_guidance_steps, guidance_scale=mrc_guidance_scale,
                    )
                else:
                    martini_info, _ = model_all2martini.inference(c_in, c_cg, batch=1)
                    if mrc_path is not None:
                        from .cg_mrc_refine import refine_martini_with_mrc
                        martini_info = refine_martini_with_mrc(
                            martini_info, mrc_path,
                            n_steps=mrc_n_steps, lr=mrc_lr, lambda_reg=mrc_lambda_reg,
                            device=device,
                        )
                model_martini2aa.inference_from_martini(martini_info, c_out)
            else:
                model_martini2aa.inference_from_file(c_in, c_out)

            if os.path.exists(c_out):
                parts.append(c_out)
                print(f"    Chain {i}: output OK")
            else:
                print(f"    Chain {i}: WARNING — no output produced")

        # ── Step 4: merge all per-chain outputs ───────────────────────────────
        if not parts:
            print("  Warning: disorder mode produced no output.")
        elif len(parts) == 1:
            shutil.copy(parts[0], output_path)
        else:
            merge_pdb(parts, output_path)
            print(f"  Merged {len(parts)} chains → {output_path}")


def _run_complex(input_path, output_path, mode_na, mode_prot, model_martini2aa, model_all2martini, device,
                 weights_dir=None, mode_disorder=False,
                 mrc_path=None, mrc_n_steps=200, mrc_lr=0.01, mrc_lambda_reg=0.5,
                 mrc_in_loop=False, mrc_guidance_steps=20, mrc_guidance_scale=0.05):
    """Run ribocg2all (NA) + cg2all (protein) and merge outputs."""
    # Classify atoms by residue name using a numpy boolean mask.
    # Avoid select_atoms("resname X Y Z …") because MDAnalysis selection
    # parsing can silently mis-handle long lists or single-character names
    # (e.g. "A", "G", "C", "U") in some versions.
    _u = mda.Universe(input_path)
    _rn_array = _u.atoms.resnames          # numpy array of resname strings
    _na_mask  = np.array([rn in _NA_RESNAMES for rn in _rn_array])
    _na_atoms   = _u.atoms[_na_mask]
    _prot_atoms = _u.atoms[~_na_mask]
    has_na   = len(_na_atoms)   > 0
    has_prot = len(_prot_atoms) > 0

    _all_rnames = sorted(set(_rn_array.tolist()))
    print(f"  All resnames in file   : {_all_rnames}")
    print(f"  Detected NA atoms      : {len(_na_atoms)}")
    print(f"  Detected protein atoms : {len(_prot_atoms)}")

    prot_result = None
    na_result   = None

    with tempfile.TemporaryDirectory() as tmpdir:
        # Write split PDB files while the universe is still open (positions in memory)
        na_input   = os.path.join(tmpdir, "na_input.pdb")
        prot_input = os.path.join(tmpdir, "prot_input.pdb")
        if has_na:
            _write_atoms_pdb(_na_atoms, na_input)
        if has_prot:
            _write_atoms_pdb(_prot_atoms, prot_input)
        _u.trajectory.close()

        # ── Nucleic-acid part (ribocg2all) ───────────────────────────────────
        if has_na:
            na_output = os.path.join(tmpdir, "na_output.pdb")
            na_cg     = os.path.join(tmpdir, "na_cg.pdb")
            try:
                _mrc_kw = dict(
                    mrc_path=mrc_path, mrc_n_steps=mrc_n_steps,
                    mrc_lr=mrc_lr, mrc_lambda_reg=mrc_lambda_reg, device=device,
                    mrc_in_loop=mrc_in_loop,
                    mrc_guidance_steps=mrc_guidance_steps,
                    mrc_guidance_scale=mrc_guidance_scale,
                )
                if mode_disorder:
                    # Pass the original CG PDB (which has SEGID R000/R001/... in
                    # cols 73-76) so _run_na_disorder can split chains by SEGID.
                    # na_input was written by _write_atoms_pdb which strips SEGID,
                    # causing all chains to collapse to col-22 = 'X'.
                    _run_na_disorder(input_path, na_output, mode_na, model_martini2aa, model_all2martini,
                                     **_mrc_kw)
                else:
                    _run_na_only(na_input, na_output, na_cg, mode_na, model_martini2aa, model_all2martini,
                                 **_mrc_kw)
                if os.path.exists(na_output):
                    na_result = na_output
                else:
                    print("  Warning: NA backmapping produced no output.")
            except Exception:
                print("  [ribocg2all] NA processing error:")
                print(traceback.format_exc())

        # ── Protein part (cg2all) ─────────────────────────────────────────────
        if has_prot:
            prot_ready  = os.path.join(tmpdir, "prot_ready.pdb")
            prot_output = os.path.join(tmpdir, "prot_output.pdb")
            # prot_input was already written above (before trajectory.close())
            # Rename CG beads to the name cg2all expects (CA for single-bead models)
            _rename_protein_beads(prot_input, prot_ready, mode_prot)
            # cg2all uses DGL which requires a CUDA build for GPU inference.
            # CPU-only DGL (default) always runs on CPU regardless of --device.
            cg2all_device = "cpu" if (device == "mps" or device.startswith("cuda")) else device
            # Resolve canonical model type name for checkpoint filename
            canonical_prot = _CG2ALL_MODEL_ALIASES.get(mode_prot, mode_prot)
            cg2all_ckpt_fn = None
            if weights_dir is not None:
                cg2all_ckpt_fn = str(weights_dir / "cg2all" / f"{canonical_prot}.ckpt")
            try:
                cg2all_run_convert(
                    in_pdb_fn=prot_ready,
                    out_fn=prot_output,
                    cg_model=mode_prot,
                    device=cg2all_device,
                    ckpt_fn=cg2all_ckpt_fn,
                )
                if os.path.exists(prot_output):
                    prot_result = prot_output
                else:
                    print("  Warning: protein backmapping produced no output.")
            except Exception:
                print("  [cg2all] Protein processing error:")
                print(traceback.format_exc())

        # ── Merge: protein first, then NA ────────────────────────────────────
        parts = [p for p in [prot_result, na_result] if p is not None]

        if len(parts) == 0:
            print("  Warning: no output produced.")
        elif len(parts) == 1:
            shutil.copy(parts[0], output_path)
        else:
            merge_pdb(parts, output_path)
            print(f"  Merged {len(parts)} parts → {output_path}")


def _rename_protein_beads(input_pdb: str, output_pdb: str, mode_prot: str) -> None:
    """Rename CG bead atoms in a protein PDB so cg2all can read them.

    ``mode_prot`` is a cg2all model alias (e.g. ``"CalphaBasedModel"``,
    ``"CA"``, ``"Martini"``).  The canonical model type is resolved via
    ``_CG2ALL_MODEL_ALIASES`` so that short aliases work too.

    * ``CalphaBasedModel`` / ``ResidueBasedModel`` — single-bead models that
      require the bead to be named ``CA``.  Rename every atom accordingly.
    * All other models (Martini, BackboneModel, …) — multi-bead; keep the
      existing atom names unchanged.
    """
    canonical = _CG2ALL_MODEL_ALIASES.get(mode_prot, mode_prot)
    if canonical not in _SINGLE_BEAD_CA_MODELS:
        shutil.copy(input_pdb, output_pdb)
        return

    u = mda.Universe(input_pdb)
    try:
        for atom in u.atoms:
            atom.name = "CA"
        _write_atoms_pdb(u.atoms, output_pdb)
    finally:
        u.trajectory.close()


# Position restraints applied during post-backmapping minimisation:
#   - Protein backbone  : N, CA, C, O  (protein-only, explicit)
#   - NA sugar pucker   : ribose/deoxyribose ring atoms C1', C2', C3', C4', O4'
#   - NA phosphate      : P
_DEFAULT_CONSTRAIN = (
    "(protein and name N CA C O) or (nucleic and name C1' C2' C3' C4' O4' P)"
)

# First side-chain atom (orientation anchor), restrained more weakly than the
# backbone so the attachment point is held while the rest of the side chain
# relaxes:
#   - protein         : CB
#   - NA purine (A/G) : N9   (glycosidic N)
#   - NA pyrimidine   : N1   (glycosidic N)
_DEFAULT_CONSTRAIN_SC = (
    "(protein and name CB) or "
    "(resname ADE GUA A G DA DG and name N9) or "
    "(resname CYT URA THY C U T DC DT and name N1)"
)


def _run_minimize(pdb_path: str, mode_disorder: bool = False, is_complex: bool = False) -> None:
    """Build PSF + energy-minimise *pdb_path* in-place (PSF mode, protein+NA).

    Steps:  500 when mode_disorder=True (many short chains),
            100 otherwise (complex or simple single-chain).

    Constrained atoms (harmonic restraints, k = 1000 kcal/mol/Å²):
      - Protein backbone  (N, CA, C, O)
      - NA sugar pucker   (C1', C2', C3', C4', O4')
      - NA phosphate      (P)

    First side-chain atom (weaker anchor, k = 100 kcal/mol/Å²):
      - Protein           (CB)
      - NA glycosidic N   (N9 purine / N1 pyrimidine)

    Writes ``<stem>.psf`` alongside the output PDB.  Failures are warnings
    and never abort the backmapping pipeline.
    """
    if mode_disorder:
        max_iterations = 1000
        report_freq    = 100
    else:
        max_iterations = 100
        report_freq    = 20
    from .minimize import run_minimization, _generate_psf

    param_files = [p for p in _PARAM_FILES if os.path.exists(p)]
    if not param_files:
        print("  Warning: no CHARMM parameter files found — skipping minimisation.")
        return

    psf_path = str(Path(pdb_path).with_suffix(".psf"))

    # ── Step 1: build PSF + psfgen-sorted PDB ────────────────────────────────
    print("  Building PSF...")
    sorted_tmp = pdb_path + ".psftmp"
    try:
        _generate_psf(pdb_path, psf_path, pdb_out=sorted_tmp)
        os.replace(sorted_tmp, pdb_path)
        print(f"  PSF saved  → {psf_path}")
    except Exception:
        print("  Warning: PSF generation failed — skipping minimisation.")
        print(traceback.format_exc())
        if os.path.exists(sorted_tmp):
            os.remove(sorted_tmp)
        return

    # ── Step 2: energy minimisation ──────────────────────────────────────────
    schedule = "disorder" if mode_disorder else ("complex" if is_complex else "simple")
    print(f"  Minimising (schedule={schedule}, max_iter={max_iterations}, constrain: backbone + sugar pucker"
          + ("" if mode_disorder else " + side-chain anchor") + ")...")
    try:
        run_minimization(
            input_pdb=pdb_path,
            output_pdb=pdb_path,
            psf_file=psf_path,
            param_files=param_files,
            constrain_selection=_DEFAULT_CONSTRAIN,
            force_constant=100.0 if mode_disorder else 1000.0,
            extra_constrain_selection=None if mode_disorder else _DEFAULT_CONSTRAIN_SC,
            extra_force_constant=100.0,
            max_iterations=max_iterations,
            tolerance=10.0,
            report_freq=report_freq,
        )
    except Exception:
        print("  Warning: minimisation failed, keeping unminimised structure.")
        print(traceback.format_exc())


def main():
    args = get_parameter()
    run_backmapping(
        input=args["input"],
        output=args["output"],
        mode_na=args["mode_na"],
        mode_prot=args["mode_prot"],
        weights=args["weights"],
        mode_disorder=args["mode_disorder"],
        minimize=args["minimize"],
        mrc=args["mrc"],
        mrc_n_steps=args["mrc_n_steps"],
        mrc_lr=args["mrc_lr"],
        mrc_lambda_reg=args["mrc_lambda_reg"],
        mrc_in_loop=args["mrc_in_loop"],
        mrc_guidance_steps=args["mrc_guidance_steps"],
        mrc_guidance_scale=args["mrc_guidance_scale"],
    )


if __name__ == "__main__":
    main()
