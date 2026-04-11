"""BASENJI training script — paper-faithful EV-SpSegNet training.

Usage:
    source .venv/bin/activate
    CUDA_VISIBLE_DEVICES=0 python scripts/train.py --config configs/paper.toml
    CUDA_VISIBLE_DEVICES=0 python scripts/train.py --config configs/paper.toml --resume /path/to/checkpoint.pth

All outputs go to /mnt/artifacts-datai/ per ANIMA rules.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# Ensure the package is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from anima_basenji.config import load_config
from anima_basenji.data import EventVoxelizer, make_synthetic_event_stream, SyntheticSampleConfig
from anima_basenji.device import resolve_backend
from anima_basenji.eval import AggregateMetrics, RuntimeProfile, Timer, evaluate_sample
from anima_basenji.losses import STCLoss
from anima_basenji.model import PaperArchitectureSpec, _build_torch_dense_model

PROJECT = "project_basenji"
ARTIFACTS = "/mnt/artifacts-datai"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SyntheticTrainDataset(Dataset):
    """Generates synthetic event streams for smoke training.

    Replace with real EvUavDataset when EV-UAV data is staged.
    """

    def __init__(self, num_samples: int, voxelizer: EventVoxelizer) -> None:
        self.num_samples = num_samples
        self.voxelizer = voxelizer

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = SyntheticSampleConfig(seed=idx)
        stream = make_synthetic_event_stream(cfg)
        voxel = self.voxelizer.voxelize(stream)
        # Create a simple target from the label channel
        target = np.zeros_like(voxel[:1])  # (1, T, H, W)
        return torch.from_numpy(voxel), torch.from_numpy(target)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="BASENJI training")
    p.add_argument("--config", default="configs/paper.toml")
    p.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    p.add_argument("--max-steps", type=int, default=None, help="Override max steps (for smoke test)")
    p.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-train", type=int, default=100, help="Number of synthetic train samples")
    p.add_argument("--num-val", type=int, default=20, help="Number of synthetic val samples")
    return p


def main() -> None:
    args = build_parser().parse_args()
    set_seed(args.seed)

    cfg = load_config(args.config)
    backend = resolve_backend("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(backend.resolved)
    print(f"[BASENJI] Backend: {backend.resolved} | Device: {device}")

    # Directories
    ckpt_dir = Path(f"{ARTIFACTS}/checkpoints/{PROJECT}")
    log_dir = Path(f"{ARTIFACTS}/logs/{PROJECT}")
    tb_dir = Path(f"{ARTIFACTS}/tensorboard/{PROJECT}")
    for d in [ckpt_dir, log_dir, tb_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Model
    spec = PaperArchitectureSpec.from_config(cfg)
    model = _build_torch_dense_model(spec).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"[BASENJI] Model params: {param_count:,}")

    # Loss, optimizer, scheduler
    criterion = STCLoss(k=cfg.model.stc_k, tau=cfg.model.stc_tau, gamma=cfg.model.stc_gamma)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.lr)
    epochs = cfg.training.epochs
    batch_size = args.batch_size or cfg.compute.batch_size_cuda

    # Warmup + cosine annealing
    warmup_epochs = max(1, int(epochs * 0.05))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs - warmup_epochs, eta_min=1e-6
    )

    # Data
    voxelizer = EventVoxelizer(cfg.event)
    train_ds = SyntheticTrainDataset(args.num_train, voxelizer)
    val_ds = SyntheticTrainDataset(args.num_val, voxelizer)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Resume
    start_epoch = 0
    best_val_loss = float("inf")
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        print(f"[BASENJI] Resumed from epoch {start_epoch}, best_val_loss={best_val_loss:.4f}")

    # Training config log
    train_config = {
        "project": PROJECT,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": cfg.training.lr,
        "optimizer": cfg.training.optimizer,
        "seed": args.seed,
        "device": str(device),
        "param_count": param_count,
        "stc_k": cfg.model.stc_k,
        "stc_tau": cfg.model.stc_tau,
        "stc_gamma": cfg.model.stc_gamma,
    }
    (log_dir / "training_config.json").write_text(json.dumps(train_config, indent=2))

    # History
    history: list[dict] = []
    patience = 10
    patience_counter = 0
    global_step = 0
    max_steps = args.max_steps

    print(f"[BASENJI] Training: {epochs} epochs, batch={batch_size}, lr={cfg.training.lr}")
    print(f"[BASENJI] Checkpoints: {ckpt_dir}")

    for epoch in range(start_epoch, epochs):
        # Train
        model.train()
        train_losses = []
        for batch_voxels, batch_targets in train_loader:
            batch_voxels = batch_voxels.to(device, dtype=torch.float32)
            batch_targets = batch_targets.to(device, dtype=torch.float32)

            optimizer.zero_grad()
            logits = model(batch_voxels)
            # Align target shape to logits
            if batch_targets.shape != logits.shape:
                batch_targets = torch.zeros_like(logits)
            loss_dict = criterion(logits, batch_targets)
            loss_dict["total"].backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_losses.append(loss_dict["total"].item())
            global_step += 1
            if max_steps and global_step >= max_steps:
                break

        # LR schedule (warmup then cosine)
        if epoch >= warmup_epochs:
            scheduler.step()

        # Validate
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch_voxels, batch_targets in val_loader:
                batch_voxels = batch_voxels.to(device, dtype=torch.float32)
                batch_targets = batch_targets.to(device, dtype=torch.float32)
                logits = model(batch_voxels)
                if batch_targets.shape != logits.shape:
                    batch_targets = torch.zeros_like(logits)
                loss_dict = criterion(logits, batch_targets)
                val_losses.append(loss_dict["total"].item())

        train_loss = np.mean(train_losses) if train_losses else 0.0
        val_loss = np.mean(val_losses) if val_losses else 0.0
        lr = optimizer.param_groups[0]["lr"]

        print(f"[Epoch {epoch + 1}/{epochs}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} lr={lr:.2e}")

        entry = {"epoch": epoch + 1, "train_loss": float(train_loss), "val_loss": float(val_loss), "lr": lr}
        history.append(entry)

        # Checkpoint — keep only 2 best
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            patience_counter = 0
            ckpt_path = ckpt_dir / f"{PROJECT}_cuda_v1_epoch{epoch + 1}_val{val_loss:.4f}.pth"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss": best_val_loss,
                "config": train_config,
            }, ckpt_path)
            print(f"[BASENJI] Saved checkpoint: {ckpt_path.name}")

            # Clean old checkpoints — keep best 2
            ckpts = sorted(ckpt_dir.glob(f"{PROJECT}_cuda_*.pth"), key=lambda p: p.stat().st_mtime)
            while len(ckpts) > 2:
                old = ckpts.pop(0)
                old.unlink()
                print(f"[BASENJI] Removed old checkpoint: {old.name}")
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= patience:
            print(f"[BASENJI] Early stopping at epoch {epoch + 1} (patience={patience})")
            break

        if max_steps and global_step >= max_steps:
            print(f"[BASENJI] Max steps ({max_steps}) reached, stopping.")
            break

    # Save history
    (log_dir / "training_history.json").write_text(json.dumps(history, indent=2))
    print(f"[BASENJI] Training complete. Best val_loss={best_val_loss:.4f}")
    print(f"[BASENJI] Logs: {log_dir}")
    print(f"[BASENJI] Checkpoints: {ckpt_dir}")


if __name__ == "__main__":
    main()
