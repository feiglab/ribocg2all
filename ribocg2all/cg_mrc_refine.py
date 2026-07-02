"""Cryo-EM density-guided refinement of Martini CG bead positions.

After all2martini generates initial bead positions, this module refines them
by gradient descent so each bead moves toward high-density voxels in the MRC map.

A regularisation term keeps beads close to their initial positions so that the
all2martini prior is not violated.

Example usage (called from backmapping._run_na_only):
    martini_info = refine_martini_with_mrc(martini_info, mrc_path, device=device)
"""
from __future__ import annotations

import numpy as np
import torch

# Per-bead-type weights for the density loss.
# BB1 = phosphate (P), the heaviest and most visible atom in NA density maps.
# SC beads = base ring atoms, moderately visible.
_BEAD_WEIGHTS: dict[str, float] = {
    "BB1": 5.0,
    "BB2": 1.0,
    "BB3": 1.5,
    "SC1": 2.0,
    "SC2": 2.0,
    "SC3": 1.5,
    "SC4": 1.5,
}


def _trilinear_interpolation(
    r: torch.Tensor,
    rho: torch.Tensor,
    xyz_size: torch.Tensor,
) -> torch.Tensor:
    """Differentiable trilinear interpolation in a 3-D voxel grid.

    Parameters
    ----------
    r : (N, 3) float tensor
        Query points in voxel coordinates (may be non-integer).
    rho : (D, H, W) float tensor
        Density map.
    xyz_size : (3,) tensor
        Grid dimensions [D, H, W] as float (for clamp math).

    Returns
    -------
    (N,) tensor of interpolated density values.
    """
    lb = torch.clamp(torch.floor(r), torch.zeros(3, device=r.device), xyz_size - 2)
    rd = r - lb
    lb = lb.long()
    ub = lb + 1

    c000 = (1 - rd[:, 0]) * (1 - rd[:, 1]) * (1 - rd[:, 2])
    c001 = (1 - rd[:, 0]) * (1 - rd[:, 1]) * rd[:, 2]
    c010 = (1 - rd[:, 0]) * rd[:, 1] * (1 - rd[:, 2])
    c011 = (1 - rd[:, 0]) * rd[:, 1] * rd[:, 2]
    c100 = rd[:, 0] * (1 - rd[:, 1]) * (1 - rd[:, 2])
    c101 = rd[:, 0] * (1 - rd[:, 1]) * rd[:, 2]
    c110 = rd[:, 0] * rd[:, 1] * (1 - rd[:, 2])
    c111 = rd[:, 0] * rd[:, 1] * rd[:, 2]

    return (
        c000 * rho[lb[:, 0], lb[:, 1], lb[:, 2]]
        + c001 * rho[lb[:, 0], lb[:, 1], ub[:, 2]]
        + c010 * rho[lb[:, 0], ub[:, 1], lb[:, 2]]
        + c011 * rho[lb[:, 0], ub[:, 1], ub[:, 2]]
        + c100 * rho[ub[:, 0], lb[:, 1], lb[:, 2]]
        + c101 * rho[ub[:, 0], lb[:, 1], ub[:, 2]]
        + c110 * rho[ub[:, 0], ub[:, 1], lb[:, 2]]
        + c111 * rho[ub[:, 0], ub[:, 1], ub[:, 2]]
    )


def _load_mrc(mrc_path: str, device: str = "cpu"):
    """Read an MRC file and return tensors ready for trilinear interpolation.

    Returns
    -------
    rho : (D, H, W) tensor
    origin : (3,) tensor — map origin in Å (X, Y, Z)
    apix : (3,) tensor — voxel size in Å/voxel (X, Y, Z)
    xyz_size : (3,) float tensor — grid dimensions [D, H, W]
    """
    import mrcfile

    with mrcfile.open(mrc_path, mode="r") as mrc:
        raw = mrc.data.copy().astype(np.float32)
        apix = np.array(
            [float(mrc.voxel_size.x), float(mrc.voxel_size.y), float(mrc.voxel_size.z)],
            dtype=np.float32,
        )
        origin = np.array(
            [float(mrc.header.origin.x), float(mrc.header.origin.y), float(mrc.header.origin.z)],
            dtype=np.float32,
        )
        # Some MRC files store origin in nxstart/nystart/nzstart instead of header.origin
        if np.all(origin == 0.0):
            origin = (
                np.array(
                    [int(mrc.header.nxstart), int(mrc.header.nystart), int(mrc.header.nzstart)],
                    dtype=np.float32,
                )
                * apix
            )
        xyz_size = np.array(
            [int(mrc.header.mx), int(mrc.header.my), int(mrc.header.mz)], dtype=np.int32
        )
        # Reorder axes from MRC storage order (maps/mapr/mapc) to XYZ
        axis_order = (
            3 - int(mrc.header.maps),
            3 - int(mrc.header.mapr),
            3 - int(mrc.header.mapc),
        )
        raw = np.moveaxis(raw, (0, 1, 2), axis_order)

    rho = torch.swapaxes(torch.tensor(raw, device=device), 0, -1)
    return (
        rho,
        torch.tensor(origin, dtype=torch.float32, device=device),
        torch.tensor(apix, dtype=torch.float32, device=device),
        torch.tensor(xyz_size, dtype=torch.float32, device=device),
    )


def refine_martini_with_mrc(
    martini_info: dict,
    mrc_path: str,
    n_steps: int = 50,
    lr: float = 0.005,
    lambda_reg: float = 10.0,
    device: str = "cpu",
) -> dict:
    """Refine Martini CG bead positions to better fit a cryo-EM density map.

    Runs gradient descent on the bead positions so that each bead moves toward
    higher-density voxels in the MRC map.  A regularisation penalty
    ``lambda_reg * ||beads - beads_init||²`` prevents beads from straying far
    from the positions predicted by all2martini, preserving the structural prior.

    Parameters
    ----------
    martini_info : dict
        Output from ``cg2martini.inference()`` (keys: coords, name, resname,
        resids, segids, index).  ``coords`` is a list of (N_beads, 3) numpy
        arrays in Å — one element per batch sample.  Only the first element
        (batch=1 mode) is refined.
    mrc_path : str
        Path to the cryo-EM density map (.mrc).
    n_steps : int
        Gradient-descent steps.  Default 50.
    lr : float
        Adam learning rate in Å / step.  Default 0.005.
    lambda_reg : float
        Regularisation weight (higher = beads stay closer to initial positions).
        Default 10.0.
    device : str
        Torch device (``"cpu"``, ``"cuda"``, ``"mps"``).

    Returns
    -------
    dict
        Shallow copy of ``martini_info`` with ``coords[0]`` replaced by the
        refined positions.
    """
    rho, origin, apix, xyz_size = _load_mrc(mrc_path, device=device)
    rho_max = rho.max()

    coords_np = martini_info["coords"][0]       # (N_beads, 3) numpy in Å
    bead_names: list[str] = list(martini_info["name"])

    weights = torch.tensor(
        [_BEAD_WEIGHTS.get(n, 1.0) for n in bead_names],
        dtype=torch.float32,
        device=device,
    )

    beads_init = torch.tensor(coords_np, dtype=torch.float32, device=device)
    beads = beads_init.clone().requires_grad_(True)

    optimizer = torch.optim.Adam([beads], lr=lr)

    print(
        f"  [mrc refine] {len(bead_names)} beads  {n_steps} steps  "
        f"lr={lr}  lambda_reg={lambda_reg}"
    )

    loss_density_start: float | None = None
    loss_density_val: float = float("nan")

    for step in range(n_steps):
        optimizer.zero_grad()

        # Convert Å → voxel coordinates for trilinear interpolation
        xyz_voxel = (beads - origin) / apix

        rho_at_beads = _trilinear_interpolation(xyz_voxel, rho, xyz_size)

        # Push beads toward high-density voxels (loss is low when ρ is high)
        loss_density = (weights * (1.0 - (rho_at_beads / rho_max).clamp(max=1.0))).sum()

        # Regularisation: keep beads near initial positions (respect all2martini prior)
        loss_reg = lambda_reg * ((beads - beads_init) ** 2).sum()

        (loss_density + loss_reg).backward()
        optimizer.step()

        loss_density_val = loss_density.item()
        if step == 0:
            loss_density_start = loss_density_val

    max_disp = (beads.detach() - beads_init).norm(dim=-1).max().item()
    print(
        f"  [mrc refine] done  density_loss: {loss_density_start:.3f} → {loss_density_val:.3f}  "
        f"max_displacement: {max_disp:.3f} Å"
    )

    corrected = beads.detach().cpu().numpy()
    refined = dict(martini_info)
    refined["coords"] = [corrected] + list(martini_info["coords"][1:])
    return refined
