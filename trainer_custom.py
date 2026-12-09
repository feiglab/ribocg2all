"""
Custom CG-mapping flow-matching trainer.

Unlike trainer.py (which trains on the fixed rna_train/dna_train corpus with a
fixed CG scheme per --mode), this trainer:
  - Takes a plain directory of all-atom PDB files as training data (--pdb-dir).
  - Builds the CG condition with custom_mapping() (ribocg2all/mapping.py),
    which selects one bead per residue by a user-supplied MDAnalysis atom
    name (--atom-name), e.g. "C4'", "P", "C1'", "N9".
  - Splits that single dataset 0.9/0.1 train/valid and trains on it directly
    — no multi-source ConcatDataset ratio weighting (trainer.py's train_parts
    repeat-count scheme), since there is only one data source here.

The custom CG scheme is shape-identical to the "com"/"c3p"/"c4p"/"p" training
group (one bead per residue, x_0_E=7, no coords_3p), so this reuses trainer.py's
train_one_epoch/validate/make_collate_fn unchanged by tagging ModeConfig.mode
as "com" for their internal branching; --tag controls checkpoint filenames
instead.
"""

import argparse
import os
import signal
import time
import warnings

import torch
from torch.utils.data import DataLoader, random_split
from torch.optim.lr_scheduler import CosineAnnealingLR

warnings.filterwarnings("ignore")

from ribocg2all.models import DiT_FM
from ribocg2all.dataloader import NucleotideDataset_tensor

import trainer as _trainer_mod
from trainer import (
    ModeConfig,
    make_collate_fn,
    train_one_epoch,
    validate,
    _save_checkpoint,
    _make_signal_handler,
    _checkpoint_state,
    _uniform_sample,
)


def _custom_cfg(num_epochs_default: int) -> ModeConfig:
    return ModeConfig(
        mode="com",
        x_0_E=7,
        num_epochs_default=num_epochs_default,
        model_kwargs={},
        cond_feat_dim=39,
        uses_coords_3p=False,
        uses_node_vector=True,
        uses_coords_7p=False,
    )


def parse_args():
    p = argparse.ArgumentParser(description="Custom CG-mapping flow-matching trainer")
    p.add_argument("--pdb-dir",   type=str, required=True,
                   help="Directory of all-atom PDB files to train on")
    p.add_argument("--atom-name", type=str, required=True,
                   help="Atom name (MDAnalysis 'name' selection) picked per residue "
                        "as the CG bead position, e.g. \"C4'\", \"P\", \"C1'\"")
    p.add_argument("--na-type",   choices=["RNA", "DNA"], default="RNA")
    p.add_argument("--tag",       type=str, default="custom",
                   help="Label used for checkpoint filenames (best_<tag>.pth / last_<tag>.pth)")
    p.add_argument("--epochs",       type=int,   default=5)
    p.add_argument("--lr",           type=float, default=1e-4)
    p.add_argument("--batch-repeat", type=int,   default=4,
                   help="Number of random rotations per sample per step")
    p.add_argument("--max-len",      type=int,   default=1024,
                   help="Sequence length threshold for contiguous cropping")
    p.add_argument("--num-workers",  type=int,   default=0)
    p.add_argument("--device",       type=str,   default="cuda")
    p.add_argument("--save-dir",     type=str,   default="./fm_weights_custom")
    p.add_argument("--resume",       type=str,   default=None,
                   help="Path to checkpoint .pth to resume training from")
    p.add_argument("--time-sampling", choices=["lognormal", "uniform"], default="lognormal")
    p.add_argument("--val-steps",     type=int,   default=100)
    p.add_argument("--grad-accum",    type=int,   default=1)
    p.add_argument("--amp",           action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.time_sampling == "uniform":
        _trainer_mod.sample_floats_torch = _uniform_sample
        print("Time sampling: uniform U(0,1)")
    else:
        print("Time sampling: log-normal mixture (default)")

    cfg = _custom_cfg(args.epochs)
    device = args.device
    num_epochs = args.epochs

    # ---- data: single custom-mapped dataset, split 90/10, no source weighting ----
    dataset = NucleotideDataset_tensor(
        path=args.pdb_dir,
        mode="custom",
        NA_type=args.na_type,
        custom_atom_name=args.atom_name,
    )
    print(f"Custom dataset: {len(dataset)} samples "
          f"(atom={args.atom_name!r}, NA_type={args.na_type})")

    torch.manual_seed(22)
    train_dataset, val_dataset = random_split(dataset, [0.9, 0.1])
    print(f"Train={len(train_dataset)}, valid={len(val_dataset)}")
    print("=" * 40)

    collate = make_collate_fn(cfg.mode)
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

    val_loss_best = float("inf")

    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location=device))
        print(f"Loaded weights from {args.resume}")

    signal.signal(signal.SIGINT,  _make_signal_handler(_checkpoint_state))
    signal.signal(signal.SIGTERM, _make_signal_handler(_checkpoint_state))

    print("Training start ...")
    for epoch in range(num_epochs):
        _checkpoint_state.update({
            "epoch": epoch, "model": model,
            "save_dir": args.save_dir, "mode": args.tag,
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
            _save_checkpoint(os.path.join(args.save_dir, f"best_{args.tag}"), model)

        _save_checkpoint(os.path.join(args.save_dir, f"last_{args.tag}"), model)

        scheduler.step()

    print("Training complete.")


if __name__ == "__main__":
    main()
