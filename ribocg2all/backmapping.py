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
import tempfile
from pathlib import Path
from .dataloader import get_absolute_file_paths_listdir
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
    """Return (protein_segids, na_segids) for a CG PDB file."""
    u = mda.Universe(pdb_path)
    try:
        protein_segs, na_segs = [], []
        for seg in u.segments:
            resnames = set(seg.residues.resnames)
            if resnames.issubset(_NA_RESNAMES):
                na_segs.append(seg.segid)
            elif resnames:
                protein_segs.append(seg.segid)
        return protein_segs, na_segs
    finally:
        u.trajectory.close()


def _write_segments(pdb_path: str, segids: list[str], out_path: str) -> None:
    """Write selected segments to a new PDB file."""
    u = mda.Universe(pdb_path)
    try:
        sel_str = "segid " + " ".join(segids)
        sel = u.select_atoms(sel_str)
        with mda.Writer(out_path) as w:
            w.write(sel)
    finally:
        u.trajectory.close()


def merge_pdb(pdb_files: list[str], output_path: str) -> None:
    """Merge multiple all-atom PDB files into one, renumbering atoms."""
    universes = [mda.Universe(p) for p in pdb_files]
    try:
        merged = mda.Merge(*[u.atoms for u in universes])
        with mda.Writer(output_path) as w:
            w.write(merged.atoms)
    finally:
        for u in universes:
            u.trajectory.close()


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


def get_parameter():
    parser = argparse.ArgumentParser(
        description="Back-mapping from Coarse-Grained to All-Atom (Nucleic acid / Protein / Complex)"
    )
    parser.add_argument("--input",       type=str, required=True,  help="Input CG PDB file or directory")
    parser.add_argument("--output_path", type=str, required=True,  help="Output directory path")
    parser.add_argument("--mode_na",     type=str, default="com",
                        help=f"CG style for nucleic acids (default: com). "
                             f"Choices: {', '.join(_VALID_NA_MODES)}")
    parser.add_argument("--mode_prot",   type=str, default="ResidueBasedModel",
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
    parser.add_argument("--weights",     type=str, default=None,
                        help="Weights directory (default: ~/.ribocg2all/weights or $RIBOCG2ALL_WEIGHTS)")
    parser.add_argument("--mode_disorder", action="store_true", default=False,
                        help="Disorder mode for nucleic acids (default: False). "
                             "When enabled, each chain is processed independently instead of being "
                             "concatenated into a single sequence. "
                             "Same-length chains are batched in one forward pass; "
                             "chains of different lengths are processed one at a time.")
    parser.add_argument("--minimize", action="store_true", dest="minimize",
                        default=False,
                        help="Run CHARMM energy minimisation after backmapping (default: disabled). "
                             "Steps: 500 (disorder) / 100 (complex) / 100 (simple protein or NA).")

    args = parser.parse_args()
    return {
        "input":         args.input,
        "output":        args.output_path,
        "mode_na":       args.mode_na,
        "mode_prot":     args.mode_prot,
        "weights":       args.weights,
        "mode_disorder": args.mode_disorder,
        "minimize":      args.minimize,
    }


def run_backmapping(
    input: str,
    output: str,
    mode_na: str = "com",
    mode_prot: str = "ResidueBasedModel",
    weights: str | None = None,
    mode_disorder: bool = False,
    minimize: bool = False,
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
        concatenated into one long sequence.  Same-length chains are batched in
        a single forward pass; chains of different lengths are processed one at
        a time.  Default: *False*.
    minimize:
        When *True* (default), run CHARMM energy minimisation (PSF mode,
        500 L-BFGS steps) on the merged all-atom output using the bundled
        ``par_all36_na.prm`` / ``par_all36_prot.prm`` parameter files.
        Pass *False* or ``--no-minimize`` to skip.

    Examples
    --------
    >>> from ribocg2all.backmapping import run_backmapping
    >>> run_backmapping("input.pdb", "output/")
    >>> run_backmapping("input.pdb", "output/", mode_na="com", mode_prot="CA")
    >>> run_backmapping("input.pdb", "output/", mode_disorder=True)
    >>> run_backmapping("input.pdb", "output/", minimize=False)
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
    print("=" * 30)

    if ".pdb" in input_name:
        input_name_path = [input_name]
    else:
        input_name_path = get_absolute_file_paths_listdir(input_name)
        input_name_path = [i for i in input_name_path if ".pdb" in i]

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

            if protein_segs:
                _run_complex(
                    input_path, output_final,
                    mode_na, mode_prot,
                    model_martini2aa, model_all2martini,
                    device,
                    weights_dir=weights_dir,
                    mode_disorder=mode_disorder,
                )
            else:
                if mode_disorder:
                    _run_na_disorder(
                        input_path, output_final,
                        mode_na, model_martini2aa, model_all2martini,
                    )
                else:
                    _run_na_only(
                        input_path, output_final, output_cg,
                        mode_na, model_martini2aa, model_all2martini,
                    )

            # ── Post-processing: energy minimisation ─────────────────────────
            if minimize and os.path.exists(output_final):
                is_complex = bool(protein_segs and na_segs)
                _run_minimize(output_final, mode_disorder=mode_disorder, is_complex=is_complex)

        except Exception:
            print(traceback.format_exc())

    print("=" * 30)
    print(f"Total cost: {round(time.time() - start_time, 3)}s")
    print("=" * 30)


def _run_na_only(input_path, output_path, output_cg, mode_na, model_martini2aa, model_all2martini):
    """Run ribocg2all pipeline on a pure RNA/DNA input."""
    if mode_na != "martini":
        martini_info, _ = model_all2martini.inference(input_path, output_cg, batch=1)
        model_martini2aa.inference_from_martini(martini_info, output_path)
    else:
        model_martini2aa.inference_from_file(input_path, output_path)


def _run_na_disorder(input_path, output_path, mode_na, model_martini2aa, model_all2martini):
    """Disorder mode: process each NA chain independently.

    * Chains of the **same length** are batched into one forward pass.
    * Chains of **different lengths** are processed one at a time (batch=1).

    The per-chain outputs are merged into a single PDB at *output_path*.
    """
    from collections import defaultdict
    import shutil

    u = mda.Universe(input_path)
    try:
        all_segids = [seg.segid for seg in u.segments]
        length_groups: dict[int, list[str]] = defaultdict(list)
        for seg in u.segments:
            length_groups[len(seg.residues)].append(seg.segid)
    finally:
        u.trajectory.close()

    unique_lengths = sorted(length_groups)
    all_same = len(unique_lengths) == 1
    print(f"  Disorder mode: {len(all_segids)} chains | "
          + (f"all length={unique_lengths[0]} → batched"
             if all_same
             else f"{len(unique_lengths)} distinct lengths {unique_lengths} → per-chain"))

    parts: list[str] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        for chain_len, segids in sorted(length_groups.items()):

            # ── Stage 1: CG → Martini (always per-chain) ─────────────────────
            chain_martini_infos: list[dict] = []
            chain_inputs:  list[str] = []
            chain_outputs: list[str] = []

            for segid in segids:
                c_in  = os.path.join(tmpdir, f"{segid}_in.pdb")
                c_out = os.path.join(tmpdir, f"{segid}_out.pdb")
                c_cg  = os.path.join(tmpdir, f"{segid}_cg.pdb")
                _write_segments(input_path, [segid], c_in)
                chain_inputs.append(c_in)
                chain_outputs.append(c_out)

                if mode_na != "martini":
                    martini_info, _ = model_all2martini.inference(c_in, c_cg, batch=1)
                    chain_martini_infos.append(martini_info)

            # ── Stage 2: Martini → AA ─────────────────────────────────────────
            if mode_na != "martini":
                if len(segids) > 1:
                    # Same-length chains → single batched forward pass
                    model_martini2aa.inference_from_martini_batch(chain_martini_infos, chain_outputs)
                else:
                    model_martini2aa.inference_from_martini(chain_martini_infos[0], chain_outputs[0])
            else:
                # Martini input: no stage-1 model; process file directly one at a time
                for c_in, c_out in zip(chain_inputs, chain_outputs):
                    model_martini2aa.inference_from_file(c_in, c_out)

            for c_out in chain_outputs:
                if os.path.exists(c_out):
                    parts.append(c_out)

        # ── Merge all per-chain outputs ───────────────────────────────────────
        if not parts:
            print("  Warning: disorder mode produced no output.")
        elif len(parts) == 1:
            shutil.copy(parts[0], output_path)
        else:
            merge_pdb(parts, output_path)
            print(f"  Merged {len(parts)} chains → {output_path}")


def _run_complex(input_path, output_path, mode_na, mode_prot, model_martini2aa, model_all2martini, device, weights_dir=None, mode_disorder=False):
    """Run ribocg2all (NA) + cg2all (protein) and merge outputs."""
    protein_segs, na_segs = _detect_segments(input_path)

    print(f"  Detected protein segments : {protein_segs or '(none)'}")
    print(f"  Detected NA segments      : {na_segs or '(none)'}")

    prot_result = None
    na_result   = None

    with tempfile.TemporaryDirectory() as tmpdir:
        # ── Nucleic-acid part (ribocg2all) ───────────────────────────────────
        if na_segs:
            na_input  = os.path.join(tmpdir, "na_input.pdb")
            na_output = os.path.join(tmpdir, "na_output.pdb")
            na_cg     = os.path.join(tmpdir, "na_cg.pdb")
            _write_segments(input_path, na_segs, na_input)
            try:
                if mode_disorder:
                    _run_na_disorder(na_input, na_output, mode_na, model_martini2aa, model_all2martini)
                else:
                    _run_na_only(na_input, na_output, na_cg, mode_na, model_martini2aa, model_all2martini)
                if os.path.exists(na_output):
                    na_result = na_output
                else:
                    print("  Warning: NA backmapping produced no output.")
            except Exception:
                print("  [ribocg2all] NA processing error:")
                print(traceback.format_exc())

        # ── Protein part (cg2all) ─────────────────────────────────────────────
        if protein_segs:
            prot_input  = os.path.join(tmpdir, "prot_input.pdb")
            prot_ready  = os.path.join(tmpdir, "prot_ready.pdb")
            prot_output = os.path.join(tmpdir, "prot_output.pdb")
            _write_segments(input_path, protein_segs, prot_input)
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

        # ── Merge ────────────────────────────────────────────────────────────
        if len(parts) == 0:
            print("  Warning: no output produced.")
        elif len(parts) == 1:
            import shutil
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
    import shutil

    canonical = _CG2ALL_MODEL_ALIASES.get(mode_prot, mode_prot)
    if canonical not in _SINGLE_BEAD_CA_MODELS:
        shutil.copy(input_pdb, output_pdb)
        return

    u = mda.Universe(input_pdb)
    try:
        for atom in u.atoms:
            atom.name = "CA"
        with mda.Writer(output_pdb) as w:
            w.write(u.atoms)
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
        max_iterations = 500
        report_freq    = 100
    elif is_complex:
        max_iterations = 100
        report_freq    = 20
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
        os.replace(sorted_tmp, pdb_path)   # atomic replace
        print(f"  PSF saved  → {psf_path}")
    except Exception:
        print("  Warning: PSF generation failed — skipping minimisation.")
        print(traceback.format_exc())
        if os.path.exists(sorted_tmp):
            os.remove(sorted_tmp)
        return

    # ── Step 2: energy minimisation ──────────────────────────────────────────
    schedule = "disorder" if mode_disorder else ("complex" if is_complex else "simple")
    print(f"  Minimising (schedule={schedule}, max_iter={max_iterations}, constrain: backbone + sugar pucker + side-chain anchor)...")
    try:
        run_minimization(
            input_pdb=pdb_path,
            output_pdb=pdb_path,
            psf_file=psf_path,
            param_files=param_files,
            constrain_selection=_DEFAULT_CONSTRAIN,
            force_constant=1000.0,
            extra_constrain_selection=_DEFAULT_CONSTRAIN_SC,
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
    )


if __name__ == "__main__":
    main()
