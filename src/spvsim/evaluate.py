"""Phase 3 comparison: rule-based baseline vs. learned model on synthetic val.

Both detectors get identical Frames (depth + Kinect-like intrinsics) and are
scored against ground-truth labels: per-class IoU, mIoU, and per-frame
latency. Writes a small markdown report.

Usage:
    python -m spvsim.evaluate --data data/synth/synth_val.npz \
        --weights models/tinyseg_synth.pt --report reports/phase3_synth_eval.md
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from spvsim.core import Frame, Intrinsics
from spvsim.walkable import RuleBasedWalkableDetector

CLASS_NAMES = ("unknown", "floor", "obstacle", "hazard")
N_CLASSES = 4


def _score(detector_factory, depths, gts, reset_each_frame: bool = True):
    inter = np.zeros(N_CLASSES, np.int64)
    union = np.zeros(N_CLASSES, np.int64)
    times = []
    det = detector_factory()
    h, w = depths.shape[1:]
    intr = Intrinsics.kinect_like(w, h)
    for i in range(depths.shape[0]):
        if reset_each_frame:
            det = detector_factory()  # frames are independent scenes
        frame = Frame(
            rgb=np.zeros((h, w, 3), np.uint8),
            depth=depths[i].astype(np.float32),
            intrinsics=intr,
            index=i,
            timestamp=0.0,
        )
        t0 = time.perf_counter()
        res = det.detect(frame)
        times.append((time.perf_counter() - t0) * 1e3)
        keep = gts[i] != 0
        for c in range(1, N_CLASSES):
            p = (res.labels == c) & keep
            g = gts[i] == c
            inter[c] += int((p & g).sum())
            union[c] += int((p | g).sum())

    row = {}
    ious = []
    for c in range(1, N_CLASSES):
        iou = inter[c] / union[c] if union[c] else float("nan")
        row[CLASS_NAMES[c]] = iou
        if union[c]:
            ious.append(iou)
    row["miou"] = float(np.mean(ious))
    row["ms"] = float(np.mean(times))
    return row


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/synth/synth_val.npz")
    p.add_argument("--weights", default="models/tinyseg_synth.pt")
    p.add_argument("--report", default="reports/phase3_synth_eval.md")
    p.add_argument("--limit", type=int, default=0, help="0 = all frames")
    args = p.parse_args(argv)

    data = np.load(args.data)
    depths, gts = data["depth"], data["labels"]
    if args.limit:
        depths, gts = depths[: args.limit], gts[: args.limit]

    rows = {}
    rows["rule-based"] = _score(RuleBasedWalkableDetector, depths, gts)

    try:
        from spvsim.learned import LearnedWalkableDetector

        det = LearnedWalkableDetector(args.weights)
        rows["learned (TinySegNet)"] = _score(lambda: det, depths, gts, reset_each_frame=False)
    except (ImportError, FileNotFoundError) as e:
        print(f"skipping learned detector: {e}")

    header = f"| detector | {' | '.join(CLASS_NAMES[1:])} | mIoU | ms/frame |"
    sep = "|" + "---|" * 6
    lines = [
        "# Phase 3: walkable-space detection on synthetic validation set",
        "",
        f"{depths.shape[0]} frames at {depths.shape[2]}x{depths.shape[1]}, "
        "IoU vs. geometric ground truth (unknown pixels ignored).",
        "",
        header,
        sep,
    ]
    for name, r in rows.items():
        lines.append(
            f"| {name} | {r['floor']:.3f} | {r['obstacle']:.3f} | "
            f"{r['hazard']:.3f} | {r['miou']:.3f} | {r['ms']:.1f} |"
        )
    report = "\n".join(lines) + "\n"
    print("\n" + report)
    out = Path(args.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(f"report written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
