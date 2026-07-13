"""Train TinySegNet on the synthetic walkability dataset.

Usage:
    python -m spvsim.datagen --out data/synth
    python -m spvsim.train --data data/synth --out models/tinyseg_synth.pt
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from spvsim.models import N_CLASSES, TinySegNet, depth_to_input, save_checkpoint

CLASS_NAMES = ("unknown", "floor", "obstacle", "hazard")
# unknown is ignored by the loss; hazard is rare -> upweighted.
CLASS_WEIGHTS = (0.0, 1.0, 1.0, 4.0)


class SynthSegDataset(Dataset):
    def __init__(self, npz_path: str | Path, augment: bool = False, seed: int = 0):
        data = np.load(npz_path)
        self.depth = data["depth"]  # (N, H, W) float16
        self.labels = data["labels"]  # (N, H, W) uint8
        self.augment = augment
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.depth.shape[0]

    def __getitem__(self, i: int):
        depth = self.depth[i].astype(np.float32)
        labels = self.labels[i].copy()
        if self.augment:
            rng = self._rng
            if rng.random() < 0.5:
                depth = depth[:, ::-1].copy()
                labels = labels[:, ::-1].copy()
            depth *= float(rng.uniform(0.97, 1.03))  # scale/calibration jitter
            for _ in range(int(rng.integers(0, 3))):  # extra sensor dropouts
                h, w = depth.shape
                rh, rw = int(rng.integers(3, 18)), int(rng.integers(3, 24))
                y, x = int(rng.integers(0, h - rh)), int(rng.integers(0, w - rw))
                depth[y : y + rh, x : x + rw] = 0.0
        return torch.from_numpy(depth_to_input(depth)), torch.from_numpy(
            labels.astype(np.int64)
        )


@torch.no_grad()
def evaluate_iou(model: TinySegNet, loader: DataLoader) -> dict[str, float]:
    """Per-class IoU (classes 1..3) + mIoU, ignoring unknown GT pixels."""
    model.eval()
    inter = np.zeros(N_CLASSES, np.int64)
    union = np.zeros(N_CLASSES, np.int64)
    for x, y in loader:
        logits = model(x)
        logits = F.interpolate(logits, size=y.shape[-2:], mode="bilinear", align_corners=False)
        pred = logits.argmax(1)
        keep = y != 0
        for c in range(1, N_CLASSES):
            p = (pred == c) & keep
            g = y == c
            inter[c] += (p & g).sum().item()
            union[c] += (p | g).sum().item()
    out = {}
    ious = []
    for c in range(1, N_CLASSES):
        iou = inter[c] / union[c] if union[c] else float("nan")
        out[f"iou_{CLASS_NAMES[c]}"] = iou
        if union[c]:
            ious.append(iou)
    out["miou"] = float(np.mean(ious)) if ious else float("nan")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/synth")
    p.add_argument("--train-npz", default=None, help="override: explicit train npz path")
    p.add_argument("--val-npz", default=None, help="override: explicit val npz path")
    p.add_argument("--init", default=None, help="checkpoint to fine-tune from")
    p.add_argument("--out", default="models/tinyseg_synth.pt")
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_dir = Path(args.data)
    train_path = Path(args.train_npz) if args.train_npz else data_dir / "synth_train.npz"
    val_path = Path(args.val_npz) if args.val_npz else data_dir / "synth_val.npz"
    train_ds = SynthSegDataset(train_path, augment=True, seed=args.seed)
    val_ds = SynthSegDataset(val_path, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch)

    if args.init:
        from spvsim.models import load_checkpoint

        model, init_ckpt = load_checkpoint(args.init)
        print(f"fine-tuning from {args.init} (val mIoU {init_ckpt.get('val_metrics', {}).get('miou', float('nan')):.3f})")
    else:
        model = TinySegNet()
    n_params = sum(t.numel() for t in model.parameters())
    print(f"TinySegNet: {n_params:,} parameters")
    print(f"train {len(train_ds)} frames, val {len(val_ds)} frames")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * max(1, len(train_loader)), eta_min=args.lr * 0.05
    )
    weights = torch.tensor(CLASS_WEIGHTS)

    best_miou = -1.0
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        losses = []
        for x, y in train_loader:
            logits = model(x)
            logits = F.interpolate(logits, size=y.shape[-2:], mode="bilinear", align_corners=False)
            loss = F.cross_entropy(logits, y, weight=weights, ignore_index=0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())

        metrics = evaluate_iou(model, val_loader)
        marker = ""
        if metrics["miou"] > best_miou:
            best_miou = metrics["miou"]
            save_checkpoint(
                out_path, model, val_metrics=metrics, epoch=epoch,
                train_size=list(train_ds.depth.shape[1:]),
            )
            marker = "  * saved"
        print(
            f"epoch {epoch:2d}/{args.epochs}  loss {np.mean(losses):.4f}  "
            f"mIoU {metrics['miou']:.3f}  "
            f"(floor {metrics['iou_floor']:.3f} obst {metrics['iou_obstacle']:.3f} "
            f"hazard {metrics['iou_hazard']:.3f})  "
            f"{time.perf_counter() - t0:.0f}s{marker}",
            flush=True,
        )

    print(f"best val mIoU {best_miou:.3f} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
