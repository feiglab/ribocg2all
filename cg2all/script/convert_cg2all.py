#!/usr/bin/env python
from __future__ import annotations

import os
import sys
import json
import time
import pathlib
import argparse

import numpy as np
import tqdm

import torch
from torch.utils.data import DataLoader

os.environ["OPENMM_PLUGIN_DIR"] = "/dev/null"
import mdtraj

from cg2all.lib.graph import batch_graphs, unbatch_graphs
from cg2all.lib.libconfig import MODEL_HOME
from cg2all.lib.libdata import (
    PredictionData,
    create_trajectory_from_batch,
    create_topology_from_data,
    standardize_atom_name,
)
from cg2all.lib.residue_constants import read_coarse_grained_topology
import cg2all.lib.libcg
from cg2all.lib.libpdb import write_SSBOND
from cg2all.lib.libter import patch_termini
import cg2all.lib.libmodel

import warnings

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Model-type normalisation helper
# ---------------------------------------------------------------------------

def _collate_graphs(xs):
    return batch_graphs(xs)


_CG_MODEL_ALIASES: dict[str, str] = {
    "CalphaBasedModel": "CalphaBasedModel", "CA": "CalphaBasedModel", "ca": "CalphaBasedModel",
    "ResidueBasedModel": "ResidueBasedModel", "RES": "ResidueBasedModel", "res": "ResidueBasedModel",
    "Martini": "Martini", "martini": "Martini", "Martini2": "Martini", "martini2": "Martini",
    "Martini3": "Martini3", "martini3": "Martini3",
    "PRIMO": "PRIMO", "primo": "PRIMO",
    "BB": "BackboneModel", "bb": "BackboneModel", "backbone": "BackboneModel",
    "Backbone": "BackboneModel", "BackboneModel": "BackboneModel",
    "MC": "MainchainModel", "mc": "MainchainModel", "mainchain": "MainchainModel",
    "Mainchain": "MainchainModel", "MainchainModel": "MainchainModel",
    "CACM": "CalphaCMModel", "cacm": "CalphaCMModel", "CalphaCM": "CalphaCMModel",
    "CalphaCMModel": "CalphaCMModel",
    "CASC": "CalphaSCModel", "casc": "CalphaSCModel", "CalphaSC": "CalphaSCModel",
    "CalphaSCModel": "CalphaSCModel",
    "SC": "SidechainModel", "sc": "SidechainModel", "sidechain": "SidechainModel",
    "SidechainModel": "SidechainModel",
}

_CG_CLASS_MAP: dict[str, object] = {
    "CalphaBasedModel": cg2all.lib.libcg.CalphaBasedModel,
    "ResidueBasedModel": cg2all.lib.libcg.ResidueBasedModel,
    "Martini": cg2all.lib.libcg.Martini,
    "Martini3": cg2all.lib.libcg.Martini3,
    "PRIMO": cg2all.lib.libcg.PRIMO,
    "CalphaCMModel": cg2all.lib.libcg.CalphaCMModel,
    "CalphaSCModel": cg2all.lib.libcg.CalphaSCModel,
    "SidechainModel": cg2all.lib.libcg.SidechainModel,
    "BackboneModel": cg2all.lib.libcg.BackboneModel,
    "MainchainModel": cg2all.lib.libcg.MainchainModel,
}


def run_convert(
    in_pdb_fn: str,
    out_fn: str,
    cg_model: str = "CalphaBasedModel",
    in_dcd_fn: str | None = None,
    fix_atom: bool = False,
    is_all: bool = False,
    ckpt_fn: str | None = None,
    device: str | None = None,
    n_proc: int = 1,
    batch_size: int = 1,
    chain_break_cutoff: float = 10.0,
    standard_names: bool = False,
    outpdb_fn: str | None = None,
    time_json: str | None = None,
) -> dict[str, float]:
    """Convert a coarse-grained structure to all-atom.

    Parameters
    ----------
    in_pdb_fn:
        Input CG PDB file path.
    out_fn:
        Output file path (.pdb or .dcd).
    cg_model:
        CG model type string (e.g. ``"CalphaBasedModel"``, ``"Martini"``).
        Accepts all short-name aliases (``"CA"``, ``"ca"``, ``"martini"``…).
    in_dcd_fn:
        Optional DCD trajectory input; enables trajectory mode.
    fix_atom:
        Use the FIX-variant checkpoint.
    is_all:
        Whether input already contains all heavy atoms (for PRIMO/Martini).
    ckpt_fn:
        Explicit checkpoint path; overrides auto-lookup from ``cg_model``.
    device:
        PyTorch device string (``"cuda"``, ``"cpu"``); auto-detected if *None*.
    n_proc:
        Number of DataLoader worker processes.
    batch_size:
        Batch size for the DGL DataLoader.
    chain_break_cutoff:
        Distance threshold (Å) for detecting chain breaks.
    standard_names:
        Standardise atom names in the output trajectory.
    outpdb_fn:
        Extra PDB output for the last frame when running trajectory mode.
    time_json:
        Path to write a JSON file with per-step timing.

    Returns
    -------
    dict[str, float]
        Timing information keyed by step name.
    """
    timing: dict[str, float] = {}

    # ── device ──────────────────────────────────────────────────────────────
    if device is None:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        _device = torch.device(device)

    # ── normalise cg_model alias ─────────────────────────────────────────────
    model_type = _CG_MODEL_ALIASES.get(cg_model, cg_model)
    if model_type not in _CG_CLASS_MAP:
        raise ValueError(
            f"Unknown CG model '{cg_model}'. "
            f"Valid choices: {sorted(set(_CG_MODEL_ALIASES.values()))}"
        )

    # ── load checkpoint ──────────────────────────────────────────────────────
    timing["loading_ckpt"] = time.time()
    _ckpt_fn = pathlib.Path(ckpt_fn) if ckpt_fn is not None else None
    if _ckpt_fn is None:
        _ckpt_fn = MODEL_HOME / (f"{model_type}-FIX.ckpt" if fix_atom else f"{model_type}.ckpt")
    if not _ckpt_fn.exists():
        cg2all.lib.libmodel.download_ckpt_file(model_type, _ckpt_fn, fix_atom=fix_atom)

    ckpt = torch.load(_ckpt_fn, map_location=_device)
    config = ckpt["hyper_parameters"]
    timing["loading_ckpt"] = time.time() - timing["loading_ckpt"]

    # ── configure model ──────────────────────────────────────────────────────
    timing["model_configuration"] = time.time()
    cg_cls = _CG_CLASS_MAP[config["cg_model"]]

    topology_map = None
    if is_all and config["cg_model"] in ["PRIMO", "Martini", "Martini3"]:
        topology_map = read_coarse_grained_topology(config["cg_model"].lower())

    config = cg2all.lib.libmodel.set_model_config(config, cg_cls, flattened=False)
    model = cg2all.lib.libmodel.Model(config, cg_cls, compute_loss=False)

    state_dict = ckpt["state_dict"]
    for key in list(state_dict):
        state_dict[".".join(key.split(".")[1:])] = state_dict.pop(key)
    model.load_state_dict(state_dict)
    model = model.to(_device)
    model.set_constant_tensors(_device)
    model.eval()
    timing["model_configuration"] = time.time() - timing["model_configuration"]

    # ── load input data ──────────────────────────────────────────────────────
    timing["loading_input"] = time.time()
    input_s = PredictionData(
        in_pdb_fn,
        cg_cls,
        topology_map=topology_map,
        dcd_fn=in_dcd_fn,
        radius=config.globals.radius,
        chain_break_cutoff=0.1 * chain_break_cutoff,
        is_all=is_all,
        fix_atom=config.globals.fix_atom,
        batch_size=batch_size,
    )

    if in_dcd_fn is not None:
        n_frame0 = input_s.n_frame0
        unitcell_lengths = input_s.cg.unitcell_lengths
        unitcell_angles = input_s.cg.unitcell_angles

    if len(input_s) > 1 and (n_proc > 1 or batch_size > 1):
        loader = DataLoader(
            input_s, batch_size=batch_size, num_workers=n_proc, shuffle=False, collate_fn=_collate_graphs
        )
    else:
        loader = DataLoader(
            input_s, batch_size=1, num_workers=0, shuffle=False, collate_fn=_collate_graphs
        )
    timing["loading_input"] = time.time() - timing["loading_input"]

    # ── inference ────────────────────────────────────────────────────────────
    if in_dcd_fn is None:
        t0 = time.time()
        batch = next(iter(loader)).to(_device)
        timing["loading_input"] += time.time() - t0

        t0 = time.time()
        with torch.no_grad():
            R = model.forward(batch)[0]["R"]
        timing["forward_pass"] = time.time() - t0

        timing["writing_output"] = time.time()
        traj_s, ssbond_s = create_trajectory_from_batch(batch, R)
        output = patch_termini(traj_s[0])
        if standard_names:
            standardize_atom_name(output)
        output.save(out_fn)
        if len(ssbond_s[0]) > 0:
            write_SSBOND(out_fn, output.top, ssbond_s[0])
        timing["writing_output"] = time.time() - timing["writing_output"]

    else:
        timing["forward_pass"] = 0.0
        xyz = []
        t0 = time.time()
        for batch in tqdm.tqdm(loader, total=len(loader)):
            batch = batch.to(_device)
            timing["loading_input"] += time.time() - t0

            t0 = time.time()
            with torch.no_grad():
                R = model.forward(batch)[0]["R"].cpu().detach().numpy()
                mask = batch.node["output_atom_mask"].cpu().detach().numpy()
                xyz.append(R[mask > 0.0])
            timing["forward_pass"] += time.time() - t0
            t0 = time.time()

        timing["writing_output"] = time.time()
        if batch_size > 1:
            batch = unbatch_graphs(batch)[0]
            xyz = np.concatenate(xyz, axis=0)
            xyz = xyz.reshape((n_frame0, -1, 3))
        else:
            xyz = np.array(xyz)
        top, atom_index = create_topology_from_data(batch)
        xyz = xyz[:, atom_index]
        traj = mdtraj.Trajectory(
            xyz=xyz,
            topology=top,
            unitcell_lengths=unitcell_lengths,
            unitcell_angles=unitcell_angles,
        )
        output = patch_termini(traj)
        if standard_names:
            standardize_atom_name(output)
        output.save(out_fn)

        if outpdb_fn is not None:
            output[-1].save(outpdb_fn)

        timing["writing_output"] = time.time() - timing["writing_output"]

    timing["total"] = sum(timing.values())

    if time_json is not None:
        with open(time_json, "wt") as fout:
            fout.write(json.dumps(timing, indent=2))

    return timing


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    arg = argparse.ArgumentParser(prog="convert_cg2all")
    arg.add_argument("-p", "--pdb", dest="in_pdb_fn", required=True)
    arg.add_argument("-d", "--dcd", dest="in_dcd_fn", default=None)
    arg.add_argument("-o", "--out", "--output", dest="out_fn", required=True)
    arg.add_argument("-opdb", dest="outpdb_fn", default=None)
    arg.add_argument(
        "--cg",
        dest="cg_model",
        default="CalphaBasedModel",
        choices=list(_CG_MODEL_ALIASES.keys()),
    )
    arg.add_argument("--chain-break-cutoff", dest="chain_break_cutoff", default=10.0, type=float)
    arg.add_argument("-a", "--all", "--is_all", dest="is_all", default=False, action="store_true")
    arg.add_argument("--fix", "--fix_atom", dest="fix_atom", default=False, action="store_true")
    arg.add_argument("--standard-name", dest="standard_names", default=False, action="store_true")
    arg.add_argument("--ckpt", dest="ckpt_fn", default=None)
    arg.add_argument("--time", dest="time_json", default=None)
    arg.add_argument("--device", dest="device", default=None)
    arg.add_argument("--batch", dest="batch_size", default=1, type=int)
    arg.add_argument(
        "--proc", dest="n_proc", default=int(os.getenv("OMP_NUM_THREADS", 1)), type=int
    )
    arg = arg.parse_args()

    timing = run_convert(
        in_pdb_fn=arg.in_pdb_fn,
        out_fn=arg.out_fn,
        cg_model=arg.cg_model,
        in_dcd_fn=arg.in_dcd_fn,
        fix_atom=arg.fix_atom,
        is_all=arg.is_all,
        ckpt_fn=arg.ckpt_fn,
        device=arg.device,
        n_proc=arg.n_proc,
        batch_size=arg.batch_size,
        chain_break_cutoff=arg.chain_break_cutoff,
        standard_names=arg.standard_names,
        outpdb_fn=arg.outpdb_fn,
        time_json=arg.time_json,
    )
    print(timing)


if __name__ == "__main__":
    main()
