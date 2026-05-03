#!/usr/bin/env python
"""Two-stage training script for DeePAW v1.1 spin-charge density model.

Stage 1 — trains SpinMPNN + MLP head + KAN head (atomic MPNN frozen):
    Loss = L1(ρ↑_pred, ρ↑_true) + L1(ρ↓_pred, ρ↓_true)
           + conservation_lambda * |Σρ - N_e|

Stage 2 — freezes SpinMPNN + density heads, trains GAT formation energy head:
    Loss = L1(E_form_pred, E_form_true)

Usage:
    python scripts/train_deepaw_v2.py \\
        --data-root /path/to/materials_data \\
        --checkpoint /path/to/deepaw_f_nonlocal_escn_best.pth \\
        --stage 1 \\
        --epochs 50 \\
        --batch-size 4 \\
        --lr 1e-3 \\
        --output-dir artifacts/runs/deepaw_v2

    # After stage 1 completes:
    python scripts/train_deepaw_v2.py \\
        --data-root /path/to/materials_data \\
        --checkpoint /path/to/deepaw_f_nonlocal_escn_best.pth \\
        --stage 2 \\
        --stage1-checkpoint artifacts/runs/deepaw_v2/stage1/best.pt \\
        --epochs 30 \\
        --output-dir artifacts/runs/deepaw_v2

    # Test with dummy data (no real data needed):
    python scripts/train_deepaw_v2.py \\
        --dummy \\
        --stage 1 \\
        --epochs 3 \\
        --batch-size 2 \\
        --output-dir /tmp/deepaw_v2_test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from mp_data_pipeline.ml.density_dataset import (
    SpinDensityBatch,
    SpinDensityDataset,
    collate_spin_density_batch,
)
from mp_data_pipeline.models.spin_density_mpnn import SpinChannelConfig
from mp_data_pipeline.models.deepaw_v2_model import DeePAWv2Model


# ---------------------------------------------------------------------------
# Stub atomic extractor (used when real DeePAW checkpoint not available)
# ---------------------------------------------------------------------------

class StubAtomicExtractor(nn.Module):
    """Minimal stub for the atomic MPNN — returns random features.

    Used for architecture tests and Stage 2 training when no DeePAW
    checkpoint is available.
    """

    def __init__(self, atom_dim: int = 3200, n_layers: int = 6):
        super().__init__()
        self.atom_dim = atom_dim
        self.n_layers = n_layers
        # Fake atom_blocks list (used by DeePAWv2Model to infer n_layers)
        self.atom_blocks = nn.ModuleList([nn.Identity() for _ in range(n_layers)])

    def extract_all_layer_features(self, z, pos, edge_index):
        n_atoms = z.shape[0]
        device = z.device
        return [
            torch.randn(n_atoms, self.atom_dim, device=device) * 0.1
            for _ in range(self.n_layers)
        ]

    def parameters(self, recurse=True):
        return iter([])


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

def density_loss(pred_up, pred_dn, target_up, target_dn, conservation_loss):
    """Stage 1 density loss."""
    l1_up = nn.functional.l1_loss(pred_up, target_up)
    l1_dn = nn.functional.l1_loss(pred_dn, target_dn)
    return l1_up + l1_dn + conservation_loss


def energy_loss(pred_energy, target_energy):
    """Stage 2 formation energy loss."""
    return nn.functional.l1_loss(pred_energy, target_energy)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_epoch(model, loader, optimizer, stage, device):
    model.train()
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        outputs = model(batch)

        if stage == 1:
            if batch.rho_up_target is None:
                raise ValueError("Stage 1 requires rho_up/dn targets in batch")
            loss = density_loss(
                outputs["rho_up"], outputs["rho_dn"],
                batch.rho_up_target, batch.rho_dn_target,
                outputs["conservation_loss"],
            )
        else:
            loss = energy_loss(outputs["formation_energy"], batch.formation_energy)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def eval_epoch(model, loader, stage, device):
    model.eval()
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        batch = batch.to(device)
        outputs = model(batch)

        if stage == 1 and batch.rho_up_target is not None:
            loss = density_loss(
                outputs["rho_up"], outputs["rho_dn"],
                batch.rho_up_target, batch.rho_dn_target,
                outputs["conservation_loss"],
            )
        else:
            loss = energy_loss(outputs["formation_energy"], batch.formation_energy)

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Train DeePAW v1.1 spin-density model")
    p.add_argument("--data-root", type=str, default=None,
                   help="Root dir with per-material CHGCAR + metadata.json")
    p.add_argument("--checkpoint", type=str, default=None,
                   help="DeePAW eSCN pretrained checkpoint (.pth)")
    p.add_argument("--stage", type=int, choices=[1, 2], default=1,
                   help="Training stage (1=density, 2=formation energy)")
    p.add_argument("--stage1-checkpoint", type=str, default=None,
                   help="Stage 1 model checkpoint to load before Stage 2")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--n-probe-pts", type=int, default=200,
                   help="Probe points to sample per structure")
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--n-layers", type=int, default=4,
                   help="Spin MPNN message passing layers")
    p.add_argument("--output-dir", type=str, default="artifacts/runs/deepaw_v2")
    p.add_argument("--dummy", action="store_true",
                   help="Use synthetic dummy data (no real data needed)")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num-workers", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)

    output_dir = Path(args.output_dir) / f"stage{args.stage}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[DeePAW v2] Stage {args.stage} | device={device} | epochs={args.epochs}")

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    if args.dummy:
        print("[DeePAW v2] Using synthetic dummy data")
        all_samples = SpinDensityDataset.make_dummy(
            n_samples=16, n_atoms=8, n_grid_pts=args.n_probe_pts
        )
        n_train = max(1, int(len(all_samples) * 0.8))
        train_samples = all_samples[:n_train]
        val_samples = all_samples[n_train:]

        train_loader = DataLoader(
            train_samples, batch_size=args.batch_size, shuffle=True,
            collate_fn=collate_spin_density_batch,
        )
        val_loader = DataLoader(
            val_samples, batch_size=args.batch_size, shuffle=False,
            collate_fn=collate_spin_density_batch,
        )
    else:
        if args.data_root is None:
            raise ValueError("--data-root required when not using --dummy")
        dataset = SpinDensityDataset(
            data_root=args.data_root,
            n_probe_pts=args.n_probe_pts,
        )
        n_train = int(len(dataset) * 0.8)
        train_ds, val_ds = torch.utils.data.random_split(
            dataset, [n_train, len(dataset) - n_train]
        )
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True,
            collate_fn=collate_spin_density_batch, num_workers=args.num_workers,
        )
        val_loader = DataLoader(
            val_ds, batch_size=args.batch_size, shuffle=False,
            collate_fn=collate_spin_density_batch, num_workers=args.num_workers,
        )

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    if args.checkpoint:
        from mp_data_pipeline.models.deepaw_extractor import DeePAWAtomFeatureExtractor
        atomic_extractor = DeePAWAtomFeatureExtractor(
            checkpoint_path=args.checkpoint,
            device=str(device),
            freeze=True,
        )
        atom_dim = atomic_extractor.output_dim
        n_atom_layers = len(atomic_extractor.atom_blocks)
        print(f"[DeePAW v2] Loaded atomic extractor: atom_dim={atom_dim}, "
              f"n_layers={n_atom_layers}")
    else:
        print("[DeePAW v2] No checkpoint — using stub atomic extractor")
        atomic_extractor = StubAtomicExtractor(atom_dim=3200, n_layers=6)
        atom_dim = 3200
        n_atom_layers = 6

    spin_config = SpinChannelConfig(
        hidden_dim=args.hidden_dim,
        num_layers=args.n_layers,
        atom_dim=atom_dim,
    )

    model = DeePAWv2Model.build(
        atomic_extractor=atomic_extractor,
        atom_dim=atom_dim,
        n_atom_layers=n_atom_layers,
        spin_config=spin_config,
        freeze_atomic=True,
    ).to(device)

    # Load stage1 checkpoint if doing stage2
    if args.stage == 2 and args.stage1_checkpoint:
        ckpt = torch.load(args.stage1_checkpoint, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        print(f"[DeePAW v2] Loaded Stage 1 checkpoint: {args.stage1_checkpoint}")

    # Stage 2: freeze density heads, train only GAT head
    if args.stage == 2:
        for p in model.spin_mpnn.parameters():
            p.requires_grad = False
        for p in model.mlp_head.parameters():
            p.requires_grad = False
        for p in model.kan_head.parameters():
            p.requires_grad = False

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in trainable)
    print(f"[DeePAW v2] Trainable parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    best_val_loss = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, args.stage, device)
        val_loss = eval_epoch(model, val_loader, args.stage, device)
        scheduler.step()

        elapsed = time.time() - t0
        history.append({"epoch": epoch, "train": train_loss, "val": val_loss})

        print(f"Epoch {epoch:4d}/{args.epochs} | "
              f"train={train_loss:.6f} | val={val_loss:.6f} | {elapsed:.1f}s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {"epoch": epoch, "val_loss": val_loss,
                 "model_state": model.state_dict(),
                 "optimizer_state": optimizer.state_dict()},
                output_dir / "best.pt",
            )

    # Save final checkpoint
    torch.save(
        {"epoch": args.epochs, "val_loss": val_loss,
         "model_state": model.state_dict()},
        output_dir / "final.pt",
    )

    # Save training history
    with open(output_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n[DeePAW v2] Stage {args.stage} complete.")
    print(f"  Best val loss: {best_val_loss:.6f}")
    print(f"  Checkpoint:    {output_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
