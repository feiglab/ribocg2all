import argparse
import contextlib
import os
import signal
import sys
import time
import math
import warnings
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split, ConcatDataset
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
from tqdm import tqdm
warnings.filterwarnings("ignore")

from ribocg2all.models import DiT_FM
from ribocg2all.dataloader import NucleotideDataset_tensor, CachedNucleotideDataset_tensor
from ribocg2all.build_rigid_structure import assign_phosphate_chirality


# ---------------------------------------------------------------------------
# Mode configuration
# ---------------------------------------------------------------------------

@dataclass
class ModeConfig:
    mode: str
    x_0_E: int               # atoms per residue in x_0 (7 for com/pc4pn/spn3, 23 for martini)
    num_epochs_default: int
    model_kwargs: dict
    cond_feat_dim: int        # condition_feature last-dim (for crop gather)
    uses_coords_3p: bool
    uses_node_vector: bool
    uses_coords_7p: bool


def _aug_cfg(mode):
    """Config for all trainer_fm_aug.py modes (com, c3p, c4p, p)."""
    return ModeConfig(
        mode=mode,
        x_0_E=7,
        num_epochs_default=5,
        model_kwargs={},
        cond_feat_dim=39,
        uses_coords_3p=False,
        uses_node_vector=True,
        uses_coords_7p=False,
    )

MODE_CONFIGS = {
    "com":  _aug_cfg("com"),
    "c3p":  _aug_cfg("c3p"),
    "c4p":  _aug_cfg("c4p"),
    "p":    _aug_cfg("p"),
    "pc4pn": ModeConfig(
        mode="pc4pn",
        x_0_E=7,
        num_epochs_default=2,
        model_kwargs={"coord_dim": 30},
        cond_feat_dim=39,
        uses_coords_3p=True,
        uses_node_vector=True,
        uses_coords_7p=False,
    ),
    "spn3": ModeConfig(
        mode="spn3",
        x_0_E=7,
        num_epochs_default=2,
        model_kwargs={"coord_dim": 30},
        cond_feat_dim=39,
        uses_coords_3p=True,
        uses_node_vector=True,
        uses_coords_7p=False,
    ),
    "martini": ModeConfig(
        mode="martini",
        x_0_E=23,
        num_epochs_default=5,
        model_kwargs={
            "feats_dim": 38, "d_model": 1024, "n_layers": 18,
            "nhead": 16, "d_threshold": 8, "coord_dim": 87,
            "output_dim": 69, "mode": "martini2aa",
        },
        cond_feat_dim=38,
        uses_coords_3p=False,
        uses_node_vector=False,
        uses_coords_7p=True,
    ),
}


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def dm_gpu(coords: torch.Tensor) -> torch.Tensor:
    """Pairwise Euclidean distance matrix via torch.cdist (stays on device)."""
    c = coords.unsqueeze(0)  # (1, L, 3)
    return torch.cdist(c, c, compute_mode="use_mm_for_euclid_dist_if_necessary").squeeze(0)


def sample_floats_torch(n_samples, device="cpu"):
    mu, sigma, p_ln = 0.8, 1.7, 0.95
    n_ln = int(n_samples * p_ln)
    n_u = n_samples - n_ln
    ln_samples = torch.sigmoid(torch.normal(mean=mu, std=sigma, size=(n_ln,), device=device))
    uniform_samples = torch.rand(n_u, device=device)
    samples = torch.cat([ln_samples, uniform_samples])
    return samples[torch.randperm(samples.size(0), device=device)]


def _uniform_sample(n_samples, device="cpu"):
    return torch.rand(n_samples, device=device)


def random_rotation_matrices_torch(b, device=None, dtype=torch.float32):
    if device is None:
        device = torch.device("cpu")
    u1 = torch.rand(b, device=device, dtype=dtype)
    u2 = torch.rand(b, device=device, dtype=dtype)
    u3 = torch.rand(b, device=device, dtype=dtype)
    w = torch.sqrt(u1) * torch.cos(2 * torch.pi * u3)
    x = torch.sqrt(1 - u1) * torch.sin(2 * torch.pi * u2)
    y = torch.sqrt(1 - u1) * torch.cos(2 * torch.pi * u2)
    z = torch.sqrt(u1) * torch.sin(2 * torch.pi * u3)
    ww, xx, yy, zz = w*w, x*x, y*y, z*z
    wx, wy, wz = w*x, w*y, w*z
    xy, xz, yz = x*y, x*z, y*z
    R = torch.empty((b, 3, 3), device=device, dtype=dtype)
    R[:, 0, 0] = 1 - 2*(yy + zz);  R[:, 0, 1] = 2*(xy - wz);   R[:, 0, 2] = 2*(xz + wy)
    R[:, 1, 0] = 2*(xy + wz);       R[:, 1, 1] = 1 - 2*(xx+zz); R[:, 1, 2] = 2*(yz - wx)
    R[:, 2, 0] = 2*(xz - wy);       R[:, 2, 1] = 2*(yz + wx);   R[:, 2, 2] = 1 - 2*(xx+yy)
    return R


def get_contiguous_indices(L, Lt, batch_size):
    max_start = L - Lt
    if max_start < 0:
        raise ValueError(f"Lt={Lt} > L={L}")
    start_indices = torch.randint(0, max_start + 1, (batch_size, 1))
    return start_indices + torch.arange(Lt)


def create_relative_matrix(L, window=32):
    indices = torch.arange(L)
    return torch.clamp(indices[None, :] - indices[:, None], min=-window, max=window)


def move_without_pad(coords):
    """Center coords ignoring zero-padded atoms. Returns (centered_coords, centroid)."""
    mask = (coords != 0).any(dim=-1, keepdim=True)
    centroid = (coords * mask).sum(dim=(1, 2), keepdim=True) / mask.sum(dim=(1, 2), keepdim=True).float()
    return (coords - centroid) * mask, centroid


def mse_loss(pred, true, mask_list):
    """
    MSE loss with masking.
    martini: mask_list has same shape as pred — use boolean indexing (no in-place).
    com/pc4pn/spn3: mask_list is (B, L, 1) — zero out last atom via multiplication.
    """
    if mask_list.shape == pred.shape:
        return F.mse_loss(pred[mask_list.bool()], true[mask_list.bool()])
    else:
        indices = torch.where(mask_list[0, :, 0] == 1)[0]
        atom_mask = torch.ones_like(pred)  # fresh tensor, requires_grad=False
        atom_mask[:, indices, -1, :] = 0.0
        return F.mse_loss(pred * atom_mask, true * atom_mask)


def compute_lddt(
    pred_coords: torch.Tensor,
    true_coords: torch.Tensor,
    residue_mask: torch.Tensor,
    threshold: float = 12.0,
    cutoffs: list = [0.5, 1, 2, 4],
    eps: float = 1e-8,
    chunk_size: int = 256,
) -> torch.Tensor:
    B, L, E, _ = pred_coords.shape
    device = pred_coords.device
    residue_mask = residue_mask.reshape(B, L).float()
    atom_mask = torch.ones(B, L, E, device=device)
    atom_mask[:, :, -1] = 1.0 - residue_mask
    pred_flat = pred_coords.reshape(B, L * E, 3)
    true_flat = true_coords.reshape(B, L * E, 3)
    N = L * E
    num_accum = torch.zeros(B, L, E, device=device)
    den_accum = torch.zeros(B, L, E, device=device)
    atom_mask_flat = atom_mask.reshape(B, N)
    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        pd = torch.cdist(pred_flat[:, start:end, :], pred_flat)
        td = torch.cdist(true_flat[:, start:end, :], true_flat)
        mask_i = atom_mask_flat[:, start:end].unsqueeze(2)
        mask_j = atom_mask_flat.unsqueeze(1)
        pair_mask = mask_i * mask_j
        idx = torch.arange(start, end, device=device)
        self_m = torch.ones(B, end - start, N, device=device)
        self_m[:, torch.arange(end - start), idx] = 0.0
        include = (td < threshold).float() * pair_mask * self_m
        dist_err = torch.abs(pd - td)
        scores = []
        for c in cutoffs:
            s = (include * (dist_err < c * 0.5)).float().sum(dim=2)
            d = include.sum(dim=2)
            scores.append(s / (d + eps))
        chunk_lddt = torch.stack(scores, 0).mean(0)
        chunk_den = include.sum(dim=2)
        num_accum.reshape(B, N)[:, start:end] += chunk_lddt * chunk_den.clamp(min=eps)
        den_accum.reshape(B, N)[:, start:end] += chunk_den.clamp(min=eps)
    atom_lddt = num_accum / (den_accum + eps)
    valid_atoms = atom_mask.sum(dim=-1).clamp(min=eps)
    return (atom_lddt * atom_mask).sum(dim=-1) / valid_atoms


def calculate_bead_loss(x_t, x_1, bead, t, device="cpu"):
    t_loss = t[:, 0].T
    gap_bb1 = F.mse_loss(torch.mean(x_t[:, :, [0, 1, 2, 3, 4], :], dim=2), bead[:, :, 0, :])
    gap_bb2 = F.mse_loss(torch.mean(x_t[:, :, [5, 6, 7], :], dim=2), bead[:, :, 1, :])
    gap_bb3 = F.mse_loss(torch.mean(x_t[:, :, [8, 10, 11], :], dim=2), bead[:, :, 2, :])
    def bond(a, b):
        return F.mse_loss(
            torch.linalg.norm(x_t[:, :, a, :] - x_t[:, :, b, :], dim=2),
            torch.linalg.norm(x_1[:, :, a, :] - x_1[:, :, b, :], dim=2),
            reduction="none",
        ).mean(dim=1) * t_loss
    bond1  = bond(0, 1);  bond2  = bond(1, 2);  bond3  = bond(1, 3)
    bond4  = bond(1, 4);  bond5  = bond(4, 5);  bond6  = bond(5, 6)
    bond7  = bond(6, 7);  bond8  = bond(6, 8);  bond9  = bond(7, 11)
    bond10 = bond(11, 10); bond11 = bond(8, 10)
    connect_mask = torch.where(torch.linalg.norm(bead[0, :-1, 2, :] - bead[0, 1:, 0, :], dim=1) < 5)[0]
    bond12 = F.mse_loss(
        torch.linalg.norm(x_t[:, connect_mask, 8, :] - x_t[:, connect_mask + 1, 0, :], dim=2),
        torch.linalg.norm(x_1[:, connect_mask, 8, :] - x_1[:, connect_mask + 1, 0, :], dim=2),
        reduction="none",
    ).mean(dim=1) * t_loss
    sugar = torch.cat([bond6, bond7, bond8, bond9, bond10, bond11], dim=1)
    p_grp = torch.cat([bond1, bond2, bond3, bond4, bond5, bond12], dim=1)
    return (gap_bb1 + gap_bb2 + gap_bb3) / 3 + sugar.mean() + p_grp.mean()


def calculate_bond_loss(pred, x_1, t):
    """Kept for reference; not currently called in the training loop."""
    t_loss = t[:, 0].T
    def bond(a, b):
        return F.mse_loss(
            torch.linalg.norm(pred[:, :, a, :] - pred[:, :, b, :], dim=2),
            torch.linalg.norm(x_1[:, :, a, :] - x_1[:, :, b, :], dim=2),
            reduction="none",
        ).mean(dim=1) * t_loss
    connect_mask = torch.where(torch.linalg.norm(x_1[0, :-1, 2, :] - x_1[0, 1:, 0, :], dim=1) < 5)[0]
    bond3 = F.mse_loss(
        torch.linalg.norm(pred[:, connect_mask, 2, :] - pred[:, connect_mask + 1, 0, :], dim=2),
        torch.linalg.norm(x_1[:, connect_mask, 2, :] - x_1[:, connect_mask + 1, 0, :], dim=2),
        reduction="none",
    ).mean(dim=1) * t_loss
    return (bond(0, 1).mean() + bond(1, 2).mean() + bond3.mean() +
            bond(2, 3).mean() + bond(3, 4).mean() + bond(4, 5).mean()) / 6


# ---------------------------------------------------------------------------
# Collate function factory
# ---------------------------------------------------------------------------

def make_collate_fn(mode: str):
    def collate_fn(batch):
        out = {
            "node_scale": batch[0]["node_scale"].unsqueeze(0),
            "martini_structure": batch[0]["martini_structure"].unsqueeze(0),
            "mask_list": batch[0]["mask_list"].unsqueeze(0),
        }
        if mode in ("com", "pc4pn", "c3p", "c4p", "p", "spn3"):
            out["node_vector"] = batch[0]["node_vector"].unsqueeze(0)
            out["coords"] = batch[0]["coords"].unsqueeze(0)
        if mode in ("pc4pn", "spn3"):
            out["coords_3p"] = batch[0]["coords_3p"].unsqueeze(0)
        if mode == "martini":
            out["output_a"] = torch.cat([item["output_a"] for item in batch], dim=0).unsqueeze(0)
            out["bb_feature"] = torch.cat([item["bb_feature"] for item in batch], dim=0).unsqueeze(0)
        return out
    return collate_fn


# ---------------------------------------------------------------------------
# Signal handler / checkpoint helpers
# ---------------------------------------------------------------------------

_checkpoint_state: dict = {}


def _save_checkpoint(path, model):
    torch.save(model.state_dict(), path + ".pth")


def _make_signal_handler(state_ref: dict):
    def handler(sig, frame):
        print(f"\nSignal {sig} received. Saving emergency checkpoint...")
        s = state_ref
        path = os.path.join(s["save_dir"], f"emergency_{s['mode']}_epoch{s['epoch']}")
        _save_checkpoint(path, s["model"])
        print(f"Saved to {path}. Exiting.")
        sys.exit(0)
    return handler


# ---------------------------------------------------------------------------
# Training / validation
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, cfg: ModeConfig, args, device: str, scaler=None):
    model.train()
    total_loss = 0.0
    total_mse  = 0.0
    total_aux  = 0.0
    BR = args.batch_repeat
    accum = getattr(args, 'grad_accum', 1)
    _device_type = str(device).split(":")[0]
    optimizer.zero_grad()

    for step, batch in enumerate(tqdm(loader, desc="  train")):
        # ---- feature extraction ----
        if cfg.mode in ("com", "pc4pn", "c3p", "c4p", "p", "spn3"):
            node_scale   = batch["node_scale"].repeat(BR, 1, 1).to(device)
            node_vector_ = batch["node_vector"].to(device)
            x_1_         = batch["martini_structure"].to(device)
            mask_list    = batch["mask_list"].to(device).repeat(BR, 1, 1)
            if cfg.mode in ("pc4pn", "spn3"):
                coords_3p_ = batch["coords_3p"].to(device)
        else:  # martini
            node_scale  = batch["node_scale"][:, :, 0:10].repeat(BR, 1, 1).to(device)
            coords_7p_  = batch["martini_structure"][:, :, :-1, :].to(device)
            x_1_        = batch["output_a"].to(device)
            atom_mask   = (x_1_ != 0).any(dim=-1).unsqueeze(-1)
            mask_list   = atom_mask.expand_as(x_1_).float().repeat(BR, 1, 1, 1)
            bb_feature  = batch["bb_feature"].repeat(BR, 1, 1).to(device)

        # ---- rotation ----
        R = random_rotation_matrices_torch(BR, device=device)

        if cfg.mode in ("com", "pc4pn", "c3p", "c4p", "p", "spn3"):
            x_1_list, nv_list, pos_list = [], [], []
            coords_3p_list = [] if cfg.mode in ("pc4pn", "spn3") else None
            for i in range(BR):
                x_1_list.append(torch.einsum("nld,dj->nlj", x_1_[0], R[i]))
                nv_list.append(torch.einsum("nld,dj->nlj", node_vector_[0], R[i]))
                center = torch.mean(batch["coords"].squeeze(0), dim=0).to(device)
                pos_list.append((batch["coords"].squeeze(0).to(device) - center) @ R[i])
                if cfg.mode in ("pc4pn", "spn3"):
                    coords_3p_list.append((coords_3p_.squeeze(0) - center) @ R[i])
            x_1             = torch.stack(x_1_list)
            node_vector     = torch.stack(nv_list).reshape(BR, x_1.shape[1], -1)
            position_feature = torch.stack(pos_list).unsqueeze(2)
            if cfg.mode in ("pc4pn", "spn3"):
                coords_3p = torch.stack(coords_3p_list)
            condition_feature = torch.cat([node_scale, node_vector], dim=2)
            dm_feature = dm_gpu(batch["coords"].squeeze(0).to(device))

        else:  # martini
            x_1_list, c7p_list = [], []
            for i in range(BR):
                com_move, com_dist = move_without_pad(x_1_)
                x_1_list.append((com_move @ R[i]).squeeze(0))
                c7p_list.append(((coords_7p_ - com_dist) @ R[i]).squeeze(0))
            x_1       = torch.stack(x_1_list)
            coords_7p = torch.stack(c7p_list)
            bb1_bb2_v = coords_7p[:, :, 0, :] - coords_7p[:, :, 1, :]
            crosschain = torch.where(
                torch.linalg.norm(coords_7p[0, 1:, 0, :] - coords_7p[0, :-1, 2, :], dim=1) > 5)[0]
            bb3_bb1_v = torch.cat([
                torch.zeros(BR, 1, 3, device=device),
                coords_7p[:, 1:, 0, :] - coords_7p[:, :-1, 2, :],
            ], dim=1)
            bb3_bb1_v[:, crosschain + 1, :] = 0.0
            condition_feature = torch.cat([node_scale, bb_feature, bb1_bb2_v, bb3_bb1_v], dim=2)
            dm_feature = dm_gpu(torch.mean(coords_7p[:, :, :3, :], dim=2)[0])

        L = x_1.shape[1]

        # ---- x_0, t, x_t ----
        x_0 = torch.randn(BR, L, cfg.x_0_E, 3, device=device)
        if cfg.mode == "martini":
            x_0[:, :, [0, 1, 2, 3, 4], :] += coords_7p[:, :, 0, :].unsqueeze(2)
            x_0[:, :, [5, 6, 7], :]         += coords_7p[:, :, 1, :].unsqueeze(2)
            x_0[:, :, [8, 9, 10, 11], :]    += coords_7p[:, :, 2, :].unsqueeze(2)
            x_0[:, :, 12:, :]               += coords_7p[:, :, 3, :].unsqueeze(2)

        t   = sample_floats_torch(BR, device).unsqueeze(1).expand(-1, L).unsqueeze(2)
        x_t = (1 - t).unsqueeze(-1) * x_0 + t.unsqueeze(-1) * x_1
        dx_t = x_1 - x_0

        # ---- contiguous crop ----
        if L > args.max_len:
            Lt  = args.max_len
            crop_index   = get_contiguous_indices(L, Lt, BR)
            tidx         = crop_index.unsqueeze(-1).unsqueeze(-1).to(device)

            if cfg.mode in ("com", "pc4pn", "c3p", "c4p", "p", "spn3"):
                position_feature  = torch.gather(position_feature, 1, tidx.expand(-1, -1, 1, 3))
                if cfg.mode in ("pc4pn", "spn3"):
                    coords_3p = torch.gather(coords_3p, 1, tidx.expand(-1, -1, 3, 3))
            else:
                coords_7p = torch.gather(coords_7p, 1, tidx.expand(-1, -1, 6, 3))

            x_t          = torch.gather(x_t,   1, tidx.expand(-1, -1, cfg.x_0_E, 3))
            x_1          = torch.gather(x_1,   1, tidx.expand(-1, -1, cfg.x_0_E, 3))
            dx_t         = torch.gather(dx_t,  1, tidx.expand(-1, -1, cfg.x_0_E, 3))
            t            = torch.gather(t,     1, tidx.squeeze(-1).expand(-1, -1, 1))
            condition_feature = torch.gather(condition_feature, 1,
                                             tidx.squeeze(-1).expand(-1, -1, cfg.cond_feat_dim))
            if cfg.mode in ("com", "pc4pn", "c3p", "c4p", "p", "spn3"):
                mask_list = torch.gather(mask_list, 1, tidx.squeeze(-1).expand(-1, -1, 1))
            else:
                mask_list = torch.gather(mask_list, 1, tidx.expand(-1, -1, cfg.x_0_E, 3))

            rows = tidx.unsqueeze(-1).squeeze(-1).squeeze(-1)
            cols = tidx.unsqueeze(1).squeeze(-1).squeeze(-1)
            dm_feature = dm_feature[rows, cols]
        else:
            dm_feature = dm_feature.repeat(BR, 1, 1)

        # ---- forward pass + loss ----
        # Only build an autocast context when AMP is on: torch 2.3 rejects
        # device_type='mps' even with enabled=False.
        amp_ctx = (torch.autocast(device_type=_device_type, dtype=torch.float16)
                   if scaler is not None else contextlib.nullcontext())
        with amp_ctx:
            if cfg.mode in ["com", "c3p", "c4p", "p"]:
                mean_pos = torch.mean(position_feature, dim=1, keepdim=True)
                model_in = torch.cat([position_feature, x_t + position_feature], dim=2) - mean_pos
                pred = model(model_in, t, condition_feature, dm_feature)

            elif cfg.mode in ("pc4pn", "spn3"):
                mean_pos = torch.mean(position_feature, dim=1, keepdim=True)
                model_in = torch.cat([coords_3p, x_t + position_feature], dim=2) - mean_pos
                pred = model(model_in, t, condition_feature, dm_feature)

            else:  # martini
                _, shift = move_without_pad(coords_7p)
                model_in = torch.cat([coords_7p, x_t], dim=2) - shift
                pred = model(model_in, t, condition_feature, dm_feature)

            final_pos = x_t + (1 - t.unsqueeze(-1)) * pred

            if cfg.mode == "martini":
                mse_val  = mse_loss(pred, dx_t, mask_list)
                aux_val  = calculate_bead_loss(final_pos, x_1, coords_7p[:, :, [0, 1, 2], :], t, device)
                loss = mse_val + aux_val
            else:
                mse_val = mse_loss(pred, dx_t, mask_list)
                aux_val = (1 - compute_lddt(final_pos, x_1, mask_list)).mean()
                loss = mse_val + aux_val

        total_loss += loss.item()
        total_mse  += mse_val.item()
        total_aux  += aux_val.item()

        scaled_loss = loss / accum
        if scaler is not None:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        if (step + 1) % accum == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
            clip_norm = getattr(args, 'clip_grad_norm', 1.0)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()

    if len(loader) % accum != 0:
        if scaler is not None:
            scaler.unscale_(optimizer)
        clip_norm = getattr(args, 'clip_grad_norm', 1.0)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad()

    n = len(loader)
    return {"total": total_loss / n, "mse": total_mse / n, "aux": total_aux / n}


def validate(model, loader, cfg: ModeConfig, args, device: str):
    """Generation-quality validation.

    Instead of evaluating the training loss at a single random t, this performs
    true ODE sampling: start from pure noise x_0 at t=0, Euler-integrate the
    learned velocity field v(x, t) over N steps up to t=1, then compare the
    generated structure x1_pred against the ground-truth x_1. The ground truth
    is used ONLY in the final metric, never to build the model input.

    Returns (avg_val_loss, avg_val_acc):
      - com modes: val_loss = MSE(x1_pred, x_1), val_acc = mean lDDT (higher=better).
      - martini:   val_loss = MSE(x1_pred, x_1) + bead_loss, val_acc = 0.0.
    """
    model.eval()
    total_loss = 0.0
    total_acc  = 0.0
    N  = getattr(args, "val_steps", 100)
    dt = 1.0 / N

    with torch.no_grad():
        for batch in tqdm(loader, desc="  valid", leave=False):
            if cfg.mode in ("com", "pc4pn", "c3p", "c4p", "p", "spn3"):
                node_scale_v  = batch["node_scale"].to(device)
                node_vector_v = batch["node_vector"].to(device)
                x_1           = batch["martini_structure"].to(device)
                mask_list_v   = batch["mask_list"].to(device)
                if cfg.mode in ("pc4pn", "spn3"):
                    coords_3p_v = batch["coords_3p"].squeeze(0).to(device)
                    coords_3p_v = coords_3p_v - torch.mean(batch["coords"].squeeze(0), dim=0).to(device)
                center_v         = torch.mean(batch["coords"].squeeze(0), dim=0)
                position_feat_v  = (batch["coords"].squeeze(0) - center_v).to(device)
                condition_feat_v = torch.cat(
                    [node_scale_v, node_vector_v.reshape(1, x_1.shape[1], 15)], dim=2)
                dm_feat_v = dm_gpu(batch["coords"].squeeze(0).to(device))

                L  = x_1.shape[1]
                pf = position_feat_v.unsqueeze(1).unsqueeze(0).to(device)

                # ---- Euler integration t=0 -> t=1 (no x_1 used here) ----
                x = torch.randn(1, L, cfg.x_0_E, 3, device=device)
                for step in range(N):
                    t_n = torch.full((1, L, 1), step * dt, device=device)
                    if cfg.mode in ["com", "c3p", "c4p", "p"]:
                        model_in = torch.cat([pf, x + pf], dim=2)
                    else:  # pc4pn / spn3
                        model_in = torch.cat([coords_3p_v.unsqueeze(0).to(device), x + pf], dim=2)
                    pred = model(model_in, t_n, condition_feat_v, dm_feat_v.unsqueeze(0))
                    x = x + pred * dt
                x1_pred = x

                loss_struct = mse_loss(x1_pred, x_1, mask_list_v)
                lddt        = compute_lddt(x1_pred, x_1, mask_list_v).mean()
                total_loss += loss_struct.item()
                total_acc  += lddt.item()

            else:  # martini
                node_scale_v  = batch["node_scale"][:, :, 0:10].to(device)
                coords_7p_v   = batch["martini_structure"][:, :, :-1, :].to(device)
                x_1           = batch["output_a"].to(device)
                x_1, shift    = move_without_pad(x_1)
                coords_7p_v   -= shift
                atom_mask     = (x_1 != 0).any(dim=-1).unsqueeze(-1)
                mask_list_v   = atom_mask.expand_as(x_1).float()
                bb_feature_v  = batch["bb_feature"].to(device)
                bb1_bb2_v     = coords_7p_v[:, :, 0, :] - coords_7p_v[:, :, 1, :]
                crosschain    = torch.where(
                    torch.linalg.norm(coords_7p_v[0, 1:, 0, :] - coords_7p_v[0, :-1, 2, :], dim=1) > 5)[0]
                bb3_bb1_v = torch.cat([
                    torch.zeros(1, 1, 3, device=device),
                    coords_7p_v[:, 1:, 0, :] - coords_7p_v[:, :-1, 2, :],
                ], dim=1)
                bb3_bb1_v[:, crosschain + 1, :] = 0.0
                condition_feat_v = torch.cat([node_scale_v, bb_feature_v, bb1_bb2_v, bb3_bb1_v], dim=2)
                dm_feat_v = dm_gpu(torch.mean(coords_7p_v[:, :, :3, :], dim=2)[0])

                L = x_1.shape[1]
                _, shift2 = move_without_pad(coords_7p_v)

                # ---- Euler integration t=0 -> t=1 (no x_1 used here) ----
                x = torch.randn(1, L, cfg.x_0_E, 3, device=device)
                x[:, :, [0, 1, 2, 3, 4], :] += coords_7p_v[:, :, 0, :].unsqueeze(2)
                x[:, :, [5, 6, 7], :]         += coords_7p_v[:, :, 1, :].unsqueeze(2)
                x[:, :, [8, 9, 10, 11], :]    += coords_7p_v[:, :, 2, :].unsqueeze(2)
                x[:, :, 12:, :]               += coords_7p_v[:, :, 3, :].unsqueeze(2)
                for step in range(N):
                    t_n = torch.full((1, L, 1), step * dt, device=device)
                    model_in = torch.cat([coords_7p_v, x], dim=2) - shift2
                    pred = model(model_in, t_n, condition_feat_v, dm_feat_v.unsqueeze(0))
                    x = x + pred * dt
                x1_pred = x

                t1 = torch.ones(1, L, 1, device=device)
                bead_loss  = calculate_bead_loss(x1_pred, x_1, coords_7p_v[:, :, [0, 1, 2], :], t1, device)
                loss_v     = mse_loss(x1_pred, x_1, mask_list_v) + bead_loss
                total_loss += loss_v.item()

    n = len(loader)
    return total_loss / n, total_acc / n


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Unified RNA/DNA flow-matching trainer")
    p.add_argument("--mode", choices=["com", "c3p", "c4p", "p", "pc4pn", "spn3", "martini"], required=True,
                   help="Training mode")
    p.add_argument("--epochs",       type=int,   default=None,
                   help="Override default epoch count for mode")
    p.add_argument("--lr",           type=float, default=1e-4)
    p.add_argument("--batch-repeat", type=int,   default=4,
                   help="Number of random rotations per sample per step")
    p.add_argument("--max-len",      type=int,   default=1024,
                   help="Sequence length threshold for contiguous cropping")
    p.add_argument("--num-workers",  type=int,   default=0,
                   help="DataLoader worker processes (0=single process, safe for cached datasets)")
    p.add_argument("--device",       type=str,   default="cuda")
    p.add_argument("--save-dir",     type=str,   default="./fm_weights")
    p.add_argument("--resume",       type=str,   default=None,
                   help="Path to checkpoint .pth to resume training from")
    p.add_argument("--data-root",    type=str,   default=".",
                   help="Root directory containing rna_train/ and dna_train/")
    p.add_argument("--time-sampling", choices=["lognormal", "uniform"], default="lognormal",
                   help="Time-step sampling distribution (default: lognormal mixture)")
    p.add_argument("--val-steps",     type=int,   default=100,
                   help="Euler integration steps for validation sampling t=0->t=1 (default: 100)")
    p.add_argument("--grad-accum",    type=int,   default=1,
                   help="Gradient accumulation steps before optimizer update (default: 1, use 4 for effective batch of 4)")
    p.add_argument("--amp",           action="store_true",
                   help="Enable automatic mixed precision (fp16) training")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    global sample_floats_torch
    args = parse_args()
    if args.time_sampling == "uniform":
        sample_floats_torch = _uniform_sample
        print("Time sampling: uniform U(0,1)")
    else:
        print("Time sampling: log-normal mixture (default)")
    cfg  = MODE_CONFIGS[args.mode]
    cases = args.mode
    device = args.device
    num_epochs = args.epochs if args.epochs is not None else cfg.num_epochs_default

    # ---- data ----
    root = args.data_root

    def load(sub, name):
        return CachedNucleotideDataset_tensor(
            os.path.join(root, sub, name), mode=cases)

    ds_rna_sw   = load("rna_train", f"rna_train_{cases}_dataset_pdb_final_sw.pt")
    ds_rna_s    = load("rna_train", f"rna_train_{cases}_dataset_pdb_final_s.pt")
    ds_rna_swm  = load("rna_train", f"rna_train_{cases}_dataset_pdb_final_swm.pt")
    ds_rna_dis  = load("rna_train", f"rna_train_{cases}_dataset_distill_final.pt")
    ds_dna_sw   = load("dna_train", f"dna_train_{cases}_dataset_pdb_final_sw.pt")
    ds_dna_s    = load("dna_train", f"dna_train_{cases}_dataset_pdb_final_s.pt")
    ds_dna_swm  = load("dna_train", f"dna_train_{cases}_dataset_pdb_final_swm.pt")

    print("Origin data distribution")
    for name, ds in [("rna sw", ds_rna_sw), ("rna s", ds_rna_s), ("rna swm", ds_rna_swm),
                     ("rna dis", ds_rna_dis),
                     ("dna sw", ds_dna_sw),  ("dna s", ds_dna_s), ("dna swm", ds_dna_swm)]:
        print(f"  {name}: {len(ds)}")

    torch.manual_seed(22)
    tr_rna_sw,  va_rna_sw  = random_split(ds_rna_sw,  [0.9, 0.1])
    tr_rna_s,   va_rna_s   = random_split(ds_rna_s,   [0.9, 0.1])
    tr_rna_swm, va_rna_swm = random_split(ds_rna_swm, [0.9, 0.1])
    tr_rna_dis, va_rna_dis = random_split(ds_rna_dis, [0.9, 0.1])
    tr_dna_sw,  va_dna_sw  = random_split(ds_dna_sw,  [0.9, 0.1])
    tr_dna_s,   va_dna_s   = random_split(ds_dna_s,   [0.9, 0.1])
    tr_dna_swm, va_dna_swm = random_split(ds_dna_swm, [0.9, 0.1])

    train_parts = [
        ("rna sw",  tr_rna_sw,  1),
        ("rna s",   tr_rna_s,   5),
        ("rna swm", tr_rna_swm, 1),
        ("rna dis", tr_rna_dis, 1),
        ("dna sw",  tr_dna_sw,  13),
        ("dna s",   tr_dna_s,   169),
        ("dna swm", tr_dna_swm, 1),
    ]
    train_dataset = ConcatDataset([d for _, d, n in train_parts for _ in range(n)])
    val_dataset = ConcatDataset([va_rna_sw, va_rna_s, va_rna_swm, va_rna_dis,
                                 va_dna_sw, va_dna_s, va_dna_swm])

    print("\nFinal train distribution")
    total = len(train_dataset)
    for name, d, n in train_parts:
        cnt = len(d) * n
        pct = 100.0 * cnt / total if total else 0.0
        print(f"  {name}: {len(d)} x{n} = {cnt} ({pct:.1f}%)")

    print(f"\nFinal train={len(train_dataset)}, valid={len(val_dataset)}, mode={cases}")
    print("=" * 40)

    collate = make_collate_fn(cases)
    pin = (device == "cuda") and (args.num_workers > 0)
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True,
                              collate_fn=collate, num_workers=args.num_workers,
                              pin_memory=pin)
    valid_loader = DataLoader(val_dataset, batch_size=1, shuffle=False,
                              collate_fn=collate, num_workers=args.num_workers,
                              pin_memory=pin)

    # ---- model ----
    os.makedirs(args.save_dir, exist_ok=True)
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Device: {torch.cuda.get_device_name(0)}")

    model     = DiT_FM(**cfg.model_kwargs).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-5)
    if args.amp and not str(device).startswith("cuda"):
        raise SystemExit("--amp requires a CUDA device (got --device %s)" % device)
    scaler    = torch.cuda.amp.GradScaler() if args.amp else None

    start_epoch   = 0
    val_loss_best = float("inf")

    # ---- resume ----
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location=device))
        print(f"Loaded weights from {args.resume}")

    # ---- signal handlers ----
    signal.signal(signal.SIGINT,  _make_signal_handler(_checkpoint_state))
    signal.signal(signal.SIGTERM, _make_signal_handler(_checkpoint_state))

    # ---- training loop ----
    print("Training start ...")
    for epoch in range(start_epoch, num_epochs):
        _checkpoint_state.update({
            "epoch": epoch, "model": model,
            "save_dir": args.save_dir, "mode": args.mode,
        })

        t0 = time.time()
        loss_info = train_one_epoch(model, train_loader, optimizer, cfg, args, device, scaler=scaler)
        val_loss, val_acc = validate(model, valid_loader, cfg, args, device)
        elapsed = time.time() - t0

        train_loss = loss_info["total"]
        print(f"epoch: {epoch}  train_loss: {train_loss:.6f}  "
              f"mse={loss_info['mse']:.6f}  aux={loss_info['aux']:.6f}  "
              f"valid_loss: {val_loss:.6f}  valid_acc: {val_acc:.6f}  "
              f"time: {elapsed:.1f}s")

        if val_loss < val_loss_best:
            val_loss_best = val_loss
            _save_checkpoint(os.path.join(args.save_dir, f"best_{cases}"), model)

        _save_checkpoint(os.path.join(args.save_dir, f"last_{cases}"), model)

        scheduler.step()

    print("Training complete.")


if __name__ == "__main__":
    main()
