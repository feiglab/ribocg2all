#!/usr/bin/env python
"""Energy minimization using OpenMM + CHARMM36 PSF force field.

Always operates in PSF mode:
  - CHARMM parameter files (par_all36_na.prm, par_all36_prot.prm, …) are
    required.  They are bundled with the package and resolved automatically
    when called from the backmapping pipeline.
  - A PSF is built automatically from the input PDB via psfgen unless a
    pre-built PSF is supplied with --psf.
"""

import argparse
import contextlib
import ctypes
import os
import sys
import tempfile
from pathlib import Path

import openmm
from openmm import app, unit
import MDAnalysis as mda

# Bundled CHARMM topology files
_PKG_DIR = Path(__file__).parent
_TOP_NA_RTF   = str(_PKG_DIR / "top_all36_na.rtf")
_TOP_PROT_RTF = str(_PKG_DIR / "top_all36_prot.rtf")

# Residue names that identify a segment as nucleic acid
_NA_RESNAMES_ALL = frozenset({
    "ADE", "GUA", "CYT", "URA", "THY",   # CHARMM internal
    "A",   "G",   "C",   "U",            # PDB RNA
    "DA",  "DG",  "DC",  "DT",           # PDB DNA
})

_RNA_CHARMM_MAP = {"ADE": "  A", "GUA": "  G", "CYT": "  C", "URA": "  U"}
# Includes both the raw CHARMM topology names (ADE/GUA/CYT/THY) AND their
# already-bare PDB-RNA-style forms ("  A"/"  G"/"  C").  OpenMM's own
# app.PDBFile.writeFile() resolves ambiguous CHARMM residue names (ADE/GUA/CYT
# — valid in both RNA and DNA topology) to their RNA-style short form on its
# own, before this rename ever runs; only the unambiguous "THY" (DNA-only)
# survives OpenMM's writer unchanged.  Without these extra keys, a DNA
# segment's G/A/C residues silently stay in RNA-style bare form after
# minimisation even though is_dna is correctly detected.
_DNA_CHARMM_MAP = {
    "ADE": " DA", "GUA": " DG", "CYT": " DC", "THY": " DT",
    "  A": " DA", "  G": " DG", "  C": " DC",
}


def _rename_charmm_resnames_in_pdb(pdb_path: str, ref_pdb: str = "") -> None:
    """Rename CHARMM topology resnames (ADE/GUA/CYT/URA/THY) to standard PDB names.

    THY only appears in DNA topology, so its presence in the output file is
    the definitive indicator.  ref_pdb is checked first (standard DA/DC/DG/DT
    names); if that fails, the output file itself is scanned for THY.
    """
    is_dna = False
    # Primary: check ref_pdb for standard DNA names
    if ref_pdb and ref_pdb != pdb_path:
        try:
            with open(ref_pdb) as f:
                for line in f:
                    if line.startswith(("ATOM  ", "HETATM")):
                        rn = line[17:20].strip()
                        if rn in ("DA", "DG", "DC", "DT"):
                            is_dna = True
                            break
        except Exception:
            pass

    # Scan output for definitive DNA markers (CHARMM "THY" or standard PDB "DT"/"DA"/…)
    # Use strip() so " DT" and "DT " both match.  THY only exists in DNA topology.
    if not is_dna:
        try:
            with open(pdb_path) as f:
                for line in f:
                    if line.startswith(("ATOM  ", "HETATM")):
                        rn = line[17:20].strip()
                        if rn in ("THY", "DT", "DA", "DG", "DC"):
                            is_dna = True
                            break
        except Exception:
            pass

    from collections import Counter as _Counter
    # DNA/RNA hybrid: DNA residues use DNA map; URA (RNA uridine) → "  U"
    name_map = {**_DNA_CHARMM_MAP, "URA": "  U"} if is_dna else _RNA_CHARMM_MAP
    lines = []
    try:
        with open(pdb_path) as f:
            raw = f.readlines()
        rn_counts = _Counter(
            line[17:20] for line in raw if line.startswith(("ATOM  ", "HETATM"))
        )
        print(f"[minimize rename] pdb={pdb_path}  ref={ref_pdb}  is_dna={is_dna}  resnames_in_file={dict(rn_counts)}")
        for line in raw:
            if line.startswith(("ATOM  ", "HETATM")):
                rn = line[17:20]
                if rn in name_map:
                    line = line[:17] + name_map[rn] + line[20:]
            lines.append(line)
        with open(pdb_path, "w") as f:
            f.writelines(lines)
    except Exception:
        import traceback as _tb; print("[minimize rename] EXCEPTION:", _tb.format_exc())


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _silence_fd():
    """Redirect C-level stdout/stderr to /dev/null (suppresses psfgen prints)."""
    sys.stdout.flush()
    sys.stderr.flush()
    devnull = os.open(os.devnull, os.O_WRONLY)
    old_out = os.dup(1)
    old_err = os.dup(2)
    try:
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        yield
    finally:
        try:
            ctypes.CDLL(None).fflush(None)
        except Exception:
            pass
        os.dup2(old_out, 1)
        os.dup2(old_err, 2)
        os.close(old_out)
        os.close(old_err)
        os.close(devnull)


def _generate_psf(input_pdb: str, psf_out: str, pdb_out: str | None = None) -> None:
    """Build a CHARMM PSF (and optionally a coordinate-sorted PDB) via psfgen.

    Handles protein, RNA, DNA, and mixed complexes.  Segment type is detected
    from residue names — any segment whose residues are all in
    ``_NA_RESNAMES_ALL`` is treated as nucleic acid; everything else is protein.

    Parameters
    ----------
    input_pdb:
        Input all-atom PDB (CHARMM or PDB-standard residue names).
    psf_out:
        Path for the output CHARMM PSF file.
    pdb_out:
        Optional path for a coordinate-sorted PDB written by psfgen.
        Atom order in ``pdb_out`` is guaranteed to match ``psf_out``.

    Raises
    ------
    FileNotFoundError
        If the structure contains protein residues but ``top_all36_prot.rtf``
        is not present in the package directory.
    """
    from psfgen import PsfGen

    # ── Per-segment temp PDBs + topology metadata ─────────────────────────────
    # (segment_id, tmp_pdb_path, "na"|"prot", dna_resid_list)
    seg_info: list[tuple[str, str, str, list[str]]] = []
    file_stem = os.path.splitext(input_pdb)[0]
    has_protein = False

    def _unique_segid(orig: str, used: set) -> str:
        """Return a psfgen-safe segment ID (≤4 chars, uppercase) not in `used`."""
        candidate = (orig[:4] if orig else "S").upper()
        if candidate not in used:
            return candidate
        base = candidate[0]
        n = 1
        while True:
            candidate = f"{base}{n:03d}"
            if candidate not in used:
                return candidate
            n += 1

    u = mda.Universe(input_pdb)
    try:
        used_segids: set[str] = set()
        for seg in u.segments:
            segid = _unique_segid(seg.segid, used_segids)
            used_segids.add(segid)
            resnames = set(seg.residues.resnames)
            is_na = bool(resnames) and resnames.issubset(_NA_RESNAMES_ALL)

            # Write tmp PDB directly from seg.atoms so that:
            #  (a) only this segment's atoms are written (select_atoms("segid X")
            #      grabs ALL segments sharing the same name when cycling A-Z for
            #      >26 disorder chains produces duplicates);
            #  (b) columns are strictly aligned (mda.Writer can produce 3-char
            #      atom-name fields that shift coordinate columns by 1);
            #  (c) SEGID (cols 73-76) equals our unique `segid` so psfgen
            #      read_coords can match atoms even when chain letter (col 22)
            #      cycles and repeats across chains.
            tmp_pdb = f"{file_stem}_{segid}_psftmp.pdb"
            chain_ch = segid[0].upper()
            with open(tmp_pdb, "w") as fout:
                for i, atom in enumerate(seg.atoms):
                    x, y, z = atom.position
                    fout.write(
                        f"ATOM  {i+1:5d} {atom.name:<4s} {atom.resname:>3s} "
                        f"{chain_ch:1s}{int(atom.resid):4d}    "
                        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00      {segid:<4s}\n"
                    )
                fout.write("END\n")

            if is_na:
                is_dna = bool(resnames & {"THY", "DA", "DG", "DC", "DT"})
                dna_resids = [str(r.resid) for r in seg.residues] if is_dna else []
                seg_info.append((segid, tmp_pdb, "na", dna_resids))
            else:
                has_protein = True
                seg_info.append((segid, tmp_pdb, "prot", []))
    finally:
        u.trajectory.close()

    if has_protein and not os.path.exists(_TOP_PROT_RTF):
        raise FileNotFoundError(
            f"Protein topology file not found: {_TOP_PROT_RTF}\n"
            "Copy top_all36_prot.rtf from your CHARMM36 distribution into "
            f"{_PKG_DIR} and re-run."
        )

    # ── psfgen: build topology, load coords, write PSF (+ sorted PDB) ─────────
    try:
        with _silence_fd():
            gen = PsfGen(output="/dev/null")
            gen.read_topology(_TOP_NA_RTF)
            if has_protein:
                gen.read_topology(_TOP_PROT_RTF)

            # Aliases — PDB-standard NA names → CHARMM topology names
            gen.alias_residue(top_resname="ADE", pdb_resname="A")
            gen.alias_residue(top_resname="GUA", pdb_resname="G")
            gen.alias_residue(top_resname="CYT", pdb_resname="C")
            gen.alias_residue(top_resname="URA", pdb_resname="U")
            gen.alias_residue(top_resname="ADE", pdb_resname="DA")
            gen.alias_residue(top_resname="GUA", pdb_resname="DG")
            gen.alias_residue(top_resname="CYT", pdb_resname="DC")
            gen.alias_residue(top_resname="THY", pdb_resname="DT")
            # HIS → HSD (CHARMM36 neutral histidine default)
            gen.alias_residue(top_resname="HSD", pdb_resname="HIS")

            for segid, tmp_pdb, seg_type, dna_resids in seg_info:
                gen.add_segment(segid=segid, pdbfile=tmp_pdb)
                if seg_type == "na" and dna_resids:
                    # DEO5 on the 5'-terminal residue, DEOX on internal residues
                    # (DEOX additionally switches P→P2 for the CHARMM 2011 DNA
                    # zeta update; DEO5 does not).  dna_resids follows segment
                    # order, so the first entry is the 5' end.
                    gen.patch(patchname="DEO5", targets=[(segid, dna_resids[0])])
                    for resid in dna_resids[1:]:
                        gen.patch(patchname="DEOX", targets=[(segid, resid)])
                gen.read_coords(segid=segid, filename=tmp_pdb)

            gen.regenerate_angles()
            gen.regenerate_dihedrals()
            gen.guess_coords()
            gen.write_psf(filename=psf_out)
            if pdb_out is not None:
                gen.write_pdb(filename=pdb_out)
            del gen

    finally:
        for _, tmp, _, _ in seg_info:
            if os.path.exists(tmp):
                os.remove(tmp)


# ---------------------------------------------------------------------------
# OpenMM utilities
# ---------------------------------------------------------------------------

def _get_platform() -> "openmm.Platform":
    """Return the OpenMM CPU platform."""
    return openmm.Platform.getPlatformByName("CPU")


def _parse_selection(pdb_path: str, selection: str) -> list[int]:
    """Return 0-based atom indices from an MDAnalysis selection string."""
    u = mda.Universe(pdb_path)
    try:
        sel = u.select_atoms(selection)
        if len(sel) == 0:
            raise ValueError(
                f"Selection '{selection}' matched 0 atoms in {pdb_path}."
            )
        return list(sel.indices)
    finally:
        u.trajectory.close()


def _add_position_restraints(
    system: openmm.System,
    positions,
    atom_indices: list[int],
    k_kJ_nm2: float,
    param_name: str = "k",
) -> None:
    """Attach harmonic position restraints E = ½k·Δr² to listed atoms.

    ``param_name`` names the global force constant.  Use a distinct name for
    each restraint group so that multiple ``CustomExternalForce``s can coexist
    in one system without colliding on a shared global parameter.
    """
    force = openmm.CustomExternalForce(
        f"0.5*{param_name}*((x-x0)^2+(y-y0)^2+(z-z0)^2)"
    )
    force.addGlobalParameter(param_name, k_kJ_nm2)
    force.addPerParticleParameter("x0")
    force.addPerParticleParameter("y0")
    force.addPerParticleParameter("z0")
    for idx in atom_indices:
        pos = positions[idx]
        force.addParticle(idx, [pos.x, pos.y, pos.z])
    system.addForce(force)


def _report_energy(context: openmm.Context, label: str) -> None:
    state = context.getState(getEnergy=True)
    e = state.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
    print(f"  {label}: {e:>15.3f} kcal/mol")


def _minimize_with_progress(
    simulation: "app.Simulation",
    max_iterations: int,
    tolerance: float,
    report_freq: int = 0,
) -> None:
    """Run energy minimisation, reporting energy every *report_freq* steps.

    Parameters
    ----------
    simulation:
        An already-set-up ``app.Simulation`` object.
    max_iterations:
        Total L-BFGS iterations cap.  ``0`` runs until convergence (no chunking).
    tolerance:
        Convergence tolerance in kJ/mol/nm.
    report_freq:
        Print energy every this many iterations.  ``0`` (default) disables
        per-step reporting and calls ``minimizeEnergy`` once.
    """
    tol = tolerance * unit.kilojoule_per_mole / unit.nanometer

    if report_freq <= 0 or max_iterations <= 0:
        iter_label = str(max_iterations) if max_iterations else "∞"
        print(f"  Minimising    (max_iter={iter_label}, tol={tolerance} kJ/mol/nm)...")
        simulation.minimizeEnergy(tolerance=tol, maxIterations=max_iterations)
        return

    width = len(str(max_iterations))
    print(
        f"  Minimising    (max_iter={max_iterations}, tol={tolerance} kJ/mol/nm, "
        f"report every {report_freq} steps)"
    )
    completed = 0
    while completed < max_iterations:
        chunk = min(report_freq, max_iterations - completed)
        simulation.minimizeEnergy(tolerance=tol, maxIterations=chunk)
        completed += chunk
        e = (
            simulation.context.getState(getEnergy=True)
            .getPotentialEnergy()
            .value_in_unit(unit.kilocalories_per_mole)
        )
        print(f"  Step {completed:{width}d}/{max_iterations}:  {e:>15.3f} kcal/mol")


# ---------------------------------------------------------------------------
# PSF mode (the only mode)
# ---------------------------------------------------------------------------

def _run_psf_minimization(
    input_pdb: str,
    output_pdb: str,
    psf_file: str,
    param_files: list[str],
    constrain_selection: str | None,
    k_kJ_nm2: float,
    max_iterations: int,
    tolerance: float,
    report_freq: int = 0,
    extra_selection: str | None = None,
    extra_k_kJ_nm2: float = 0.0,
) -> None:
    from openmm.app import CharmmPsfFile, CharmmParameterSet

    print("[ PSF mode ]  CharmmPsfFile + CharmmParameterSet")
    print(f"  PSF        : {psf_file}")
    print(f"  Parameters : {param_files}")

    psf = CharmmPsfFile(psf_file)
    params = CharmmParameterSet(*param_files)

    pdb = app.PDBFile(input_pdb)
    positions = pdb.positions

    # CutoffNonPeriodic is O(N) vs NoCutoff's O(N²) — critical for large systems.
    # 1.2 nm is the standard CHARMM cutoff; correct for non-periodic structures.
    _CUTOFF = 1.2 * unit.nanometer
    print(f"  Nonbonded     : CutoffNonPeriodic ({_CUTOFF})")
    print("  Building system from PSF + CHARMM parameters...")
    system = psf.createSystem(
        params,
        nonbondedMethod=app.CutoffNonPeriodic,
        nonbondedCutoff=_CUTOFF,
        constraints=None,
    )

    if constrain_selection:
        indices = _parse_selection(input_pdb, constrain_selection)
        print(f"  Constrained   : {len(indices)} atoms  ('{constrain_selection}')")
        print(f"  Force constant: {k_kJ_nm2 / 418.4:.1f} kcal/mol/Å²"
              f"  =  {k_kJ_nm2:.0f} kJ/mol/nm²")
        _add_position_restraints(system, positions, indices, k_kJ_nm2)

    if extra_selection:
        extra_indices = _parse_selection(input_pdb, extra_selection)
        print(f"  Side-chain restraint: {len(extra_indices)} atoms  ('{extra_selection}')")
        print(f"  SC force constant   : {extra_k_kJ_nm2 / 418.4:.1f} kcal/mol/Å²"
              f"  =  {extra_k_kJ_nm2:.0f} kJ/mol/nm²")
        _add_position_restraints(
            system, positions, extra_indices, extra_k_kJ_nm2, param_name="k_sc"
        )

    integrator = openmm.LangevinMiddleIntegrator(
        300 * unit.kelvin, 1 / unit.picosecond, 0.002 * unit.picoseconds
    )
    platform = _get_platform()
    simulation = app.Simulation(psf.topology, system, integrator, platform)
    simulation.context.setPositions(positions)

    _report_energy(simulation.context, "Initial energy")
    _minimize_with_progress(simulation, max_iterations, tolerance, report_freq)

    state = simulation.context.getState(getEnergy=True, getPositions=True)
    _report_energy(simulation.context, "Final energy  ")

    Path(output_pdb).parent.mkdir(parents=True, exist_ok=True)
    with open(output_pdb, "w") as f:
        app.PDBFile.writeFile(psf.topology, state.getPositions(), f)
    # app.PDBFile.writeFile uses CHARMM topology names (ADE/GUA/CYT/THY/URA).
    # Rename them back to standard PDB names (A/G/C/U for RNA, DA/DG/DC/DT for DNA).
    _rename_charmm_resnames_in_pdb(output_pdb, input_pdb)
    print(f"  Saved → {output_pdb}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_minimization(
    input_pdb: str,
    output_pdb: str,
    param_files: list[str],
    psf_file: str | None = None,
    constrain_selection: str | None = None,
    force_constant: float = 10.0,
    max_iterations: int = 0,
    tolerance: float = 10.0,
    report_freq: int = 0,
    extra_constrain_selection: str | None = None,
    extra_force_constant: float = 100.0,
) -> None:
    """Minimise the energy of a structure using OpenMM + CHARMM36 PSF mode.

    Parameters
    ----------
    input_pdb:
        Path to the input all-atom PDB file.
    output_pdb:
        Path for the minimised output PDB.
    param_files:
        CHARMM parameter files (.prm / .str), e.g.
        ``["par_all36_na.prm", "par_all36_prot.prm"]``.
    psf_file:
        Pre-built CHARMM PSF file.  When *None* (default), the PSF is
        auto-generated from *input_pdb* via psfgen.
    constrain_selection:
        MDAnalysis selection string for atoms to hold fixed with harmonic
        position restraints.  Pass *None* (default) to let all atoms move.
    force_constant:
        Restraint spring constant in kcal/mol/Å².  Default 10.0.
        Converted internally to kJ/mol/nm² (× 418.4).
    extra_constrain_selection:
        Optional second MDAnalysis selection restrained as an independent
        harmonic position-restraint group (e.g. the first side-chain atom).
        Pass *None* (default) to skip the second group.
    extra_force_constant:
        Spring constant in kcal/mol/Å² for ``extra_constrain_selection``.
        Default 100.0.
    max_iterations:
        Maximum L-BFGS iterations.  ``0`` runs until convergence (default).
    tolerance:
        Convergence criterion in kJ/mol/nm (default 10.0).
    report_freq:
        Print current energy every this many iterations.  ``0`` disables
        per-step reporting.  Typical: ``100`` for long runs, ``5`` for short.
    """
    k_kJ_nm2 = force_constant * 418.4   # kcal/mol/Å² → kJ/mol/nm²
    extra_k_kJ_nm2 = extra_force_constant * 418.4

    if psf_file is None:
        print("  Auto-generating PSF via psfgen...")
        tmp = tempfile.NamedTemporaryFile(suffix=".psf", delete=False)
        tmp.close()
        try:
            _generate_psf(input_pdb, tmp.name)
            _run_psf_minimization(
                input_pdb=input_pdb,
                output_pdb=output_pdb,
                psf_file=tmp.name,
                param_files=list(param_files),
                constrain_selection=constrain_selection,
                k_kJ_nm2=k_kJ_nm2,
                max_iterations=max_iterations,
                tolerance=tolerance,
                report_freq=report_freq,
                extra_selection=extra_constrain_selection,
                extra_k_kJ_nm2=extra_k_kJ_nm2,
            )
        finally:
            if os.path.exists(tmp.name):
                os.unlink(tmp.name)
    else:
        _run_psf_minimization(
            input_pdb=input_pdb,
            output_pdb=output_pdb,
            psf_file=psf_file,
            param_files=list(param_files),
            constrain_selection=constrain_selection,
            k_kJ_nm2=k_kJ_nm2,
            max_iterations=max_iterations,
            tolerance=tolerance,
            report_freq=report_freq,
            extra_selection=extra_constrain_selection,
            extra_k_kJ_nm2=extra_k_kJ_nm2,
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        prog="minimize-charmm",
        description="Energy minimisation with OpenMM + CHARMM36 PSF force field",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--------
  # PSF auto-generated from the input PDB via psfgen:
  minimize-charmm -i structure.pdb -o min.pdb \\
      --param par_all36_na.prm par_all36_prot.prm

  # Constrain protein backbone and NA sugar pucker:
  minimize-charmm -i structure.pdb -o min.pdb \\
      --param par_all36_na.prm par_all36_prot.prm \\
      --constrain "(protein and name N CA C O) or (nucleic and name C1' C2' C3' C4' O4')"

  # Use a pre-built PSF:
  minimize-charmm -i structure.pdb -o min.pdb \\
      --psf structure.psf --param par_all36_na.prm par_all36_prot.prm


""",
    )
    parser.add_argument(
        "-i", "--input", required=True, metavar="PDB",
        help="Input all-atom PDB file",
    )
    parser.add_argument(
        "-o", "--output", required=True, metavar="PDB",
        help="Output minimised PDB file",
    )
    parser.add_argument(
        "--param", type=str, nargs="+", required=True, metavar="PRM",
        help="CHARMM parameter files (.prm / .str), e.g. par_all36_na.prm par_all36_prot.prm",
    )
    parser.add_argument(
        "--psf", type=str, default=None, metavar="PSF",
        help="Pre-built CHARMM PSF file (default: auto-generated from input PDB via psfgen)",
    )
    parser.add_argument(
        "--constrain", type=str, default=None, metavar="SELECTION",
        help=(
            "MDAnalysis selection for atoms to hold fixed with harmonic restraints. "
            "Example: \"(protein and name N CA C O) or (nucleic and name C1' C2' C3' C4' O4')\""
        ),
    )
    parser.add_argument(
        "--force-constant", type=float, default=10.0, metavar="FLOAT",
        help="Restraint force constant in kcal/mol/Å² (default: 10.0)",
    )
    parser.add_argument(
        "--constrain-sc", type=str, default=None, metavar="SELECTION",
        help=(
            "Optional second MDAnalysis selection restrained as an independent "
            "harmonic group (e.g. the first side-chain atom: "
            "\"(protein and name CB) or (resname ADE GUA and name N9) or (resname CYT URA THY and name N1)\")"
        ),
    )
    parser.add_argument(
        "--force-constant-sc", type=float, default=100.0, metavar="FLOAT",
        help="Force constant in kcal/mol/Å² for --constrain-sc (default: 100.0)",
    )
    parser.add_argument(
        "--max-iter", type=int, default=0, metavar="INT",
        help="Max minimisation iterations; 0 = run until convergence (default: 0)",
    )
    parser.add_argument(
        "--tolerance", type=float, default=10.0, metavar="FLOAT",
        help="Convergence tolerance in kJ/mol/nm (default: 10.0)",
    )
    parser.add_argument(
        "--report-freq", type=int, default=0, metavar="INT",
        help="Print energy every N steps; 0 = disabled (default: 0)",
    )

    args = parser.parse_args()

    run_minimization(
        input_pdb=args.input,
        output_pdb=args.output,
        param_files=args.param,
        psf_file=args.psf,
        constrain_selection=args.constrain,
        force_constant=args.force_constant,
        max_iterations=args.max_iter,
        tolerance=args.tolerance,
        report_freq=args.report_freq,
        extra_constrain_selection=args.constrain_sc,
        extra_force_constant=args.force_constant_sc,
    )


if __name__ == "__main__":
    main()
