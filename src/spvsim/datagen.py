"""Generate synthetic (depth, GT-labels) training data for Phase 3.

Each scene is a freshly randomized corridor (geometry, camera rig, obstacle
count, optional pit); frames are sampled along the walk. Output: one
compressed npz per split with depth (N, H, W) float16 and labels (N, H, W)
uint8.

Usage:
    python -m spvsim.datagen --out data/synth --scenes 300 --val-scenes 30
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from spvsim.synthetic import SyntheticCorridor


def _random_source(rng: np.random.Generator, width: int, height: int, seed: int):
    return SyntheticCorridor(
        width=width,
        height=height,
        seed=seed,
        walk_speed=float(rng.uniform(0.5, 1.1)),
        cam_height=float(rng.uniform(1.2, 1.65)),
        pitch_deg=float(rng.uniform(5.0, 18.0)),
        n_boxes=int(rng.integers(2, 9)),
        with_pit=bool(rng.random() < 0.35),
        half_width=float(rng.uniform(1.0, 2.0)),
        with_labels=True,
    )


def generate_split(
    n_scenes: int,
    frames_per_scene: int,
    width: int,
    height: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    depths = np.empty((n_scenes * frames_per_scene, height, width), np.float16)
    labels = np.empty((n_scenes * frames_per_scene, height, width), np.uint8)
    i = 0
    for s in range(n_scenes):
        src = _random_source(rng, width, height, seed=seed * 100_003 + s)
        src.skip(int(rng.integers(0, 30)))  # random start position
        for _ in range(frames_per_scene):
            frame = next(src)
            depths[i] = frame.depth.astype(np.float16)
            labels[i] = frame.labels
            i += 1
            src.skip(int(rng.integers(8, 18)))  # ~0.3-0.6 m between samples
    return depths, labels


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="data/synth")
    p.add_argument("--scenes", type=int, default=300)
    p.add_argument("--val-scenes", type=int, default=30)
    p.add_argument("--frames", type=int, default=8, help="frames per scene")
    p.add_argument("--width", type=int, default=160)
    p.add_argument("--height", type=int, default=120)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split, n, seed in (
        ("train", args.scenes, args.seed),
        ("val", args.val_scenes, args.seed + 7919),  # disjoint scene seeds
    ):
        t0 = time.perf_counter()
        depths, labels = generate_split(n, args.frames, args.width, args.height, seed)
        path = out / f"synth_{split}.npz"
        np.savez_compressed(path, depth=depths, labels=labels)
        counts = np.bincount(labels.ravel(), minlength=4) / labels.size
        print(
            f"{split}: {depths.shape[0]} frames -> {path} "
            f"({time.perf_counter() - t0:.1f}s)  "
            f"class frac unknown/floor/obst/hazard = "
            f"{counts[0]:.3f}/{counts[1]:.3f}/{counts[2]:.3f}/{counts[3]:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
