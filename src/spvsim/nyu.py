"""NYU Depth V2 (labeled subset) frame source.

Reads the official `nyu_depth_v2_labeled.mat` (MATLAB v7.3 = HDF5, ~2.8 GB,
https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) via h5py and replays
the 1449 RGB-D frames as a video feed.

Note: MATLAB stores arrays column-major, hence the transposes below. Depths
are the in-painted "depths" field, in meters. Verify visually against the
dataset when it is first plugged in.
"""

from __future__ import annotations

from __future__ import annotations

from pathlib import Path

import numpy as np

from spvsim.core import Frame, Intrinsics


class NYUDepthV2Source:
    def __init__(self, mat_path: str | Path, fps: float = 10.0, loop: bool = True):
        try:
            import h5py
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "h5py is required for the NYU source: pip install .[nyu]"
            ) from e
        self.path = Path(mat_path)
        if not self.path.exists():
            raise FileNotFoundError(
                f"NYU Depth V2 file not found: {self.path}\n"
                "Download nyu_depth_v2_labeled.mat from "
                "https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html"
            )
        self._f = h5py.File(self.path, "r")
        self._images = self._f["images"]  # (N, 3, W, H) column-major quirk
        self._depths = self._f["depths"]  # (N, W, H)
        self.n_frames = self._images.shape[0]
        self.fps = fps
        self.loop = loop
        self.intrinsics = Intrinsics.kinect_like(640, 480)
        self._index = 0

    def reset(self, seed: int | None = None) -> None:
        self._index = 0

    def __iter__(self):
        return self

    def __next__(self) -> Frame:
        if self._index >= self.n_frames:
            if not self.loop:
                raise StopIteration
            self._index = 0
        i = self._index
        rgb = np.transpose(self._images[i], (2, 1, 0))  # -> (H, W, 3) RGB
        rgb = np.ascontiguousarray(rgb[..., ::-1])  # -> BGR for OpenCV
        depth = np.transpose(self._depths[i], (1, 0)).astype(np.float32)
        frame = Frame(
            rgb=rgb,
            depth=depth,
            intrinsics=self.intrinsics,
            index=i,
            timestamp=i / self.fps,
        )
        self._index += 1
        return frame


# --------------------------------------------------------------- npz export

# NYU semantic classes considered walkable support surfaces.
WALKABLE_NAMES = {"floor", "floor mat", "rug", "carpet"}


def export_walkability_npz(
    mat_path: str | Path,
    out_dir: str | Path,
    width: int = 160,
    height: int = 120,
    val_fraction: float = 0.1,
    crop: int = 8,
    depth_field: str = "rawDepths",
    seed: int = 0,
) -> None:
    """Convert the labeled NYU .mat into train/val npz in datagen's format.

    Labels: NYU floor-like classes -> FLOOR(1); other labeled pixels with
    valid depth -> OBSTACLE(2); unlabeled or invalid depth -> UNKNOWN(0).
    (NYU has no drop-off hazards; the hazard class only comes from synthetic
    data.) `rawDepths` keeps real Kinect holes, matching the noisy synthetic
    training distribution; use depth_field="depths" for the in-painted maps.
    """
    import cv2
    import h5py

    mat_path = Path(mat_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(mat_path, "r") as f:
        names = [
            "".join(chr(c) for c in f[ref][:].ravel())
            for ref in f["names"][0]
        ]
        walkable_ids = {
            i + 1 for i, n in enumerate(names) if n.strip().lower() in WALKABLE_NAMES
        }
        n = f[depth_field].shape[0]
        depths = np.empty((n, height, width), np.float16)
        labels = np.empty((n, height, width), np.uint8)
        for i in range(n):
            d = np.transpose(f[depth_field][i], (1, 0)).astype(np.float32)
            sem = np.transpose(f["labels"][i], (1, 0)).astype(np.int32)
            if crop:
                d = d[crop:-crop, crop:-crop]
                sem = sem[crop:-crop, crop:-crop]
            d = cv2.resize(d, (width, height), interpolation=cv2.INTER_NEAREST)
            sem = cv2.resize(sem, (width, height), interpolation=cv2.INTER_NEAREST)
            lab = np.full(sem.shape, 2, np.uint8)  # labeled stuff -> obstacle
            lab[np.isin(sem, list(walkable_ids))] = 1
            lab[sem == 0] = 0  # unlabeled -> ignore
            lab[d <= 0] = np.where(lab[d <= 0] == 1, 1, 0)  # keep floor GT in holes
            depths[i] = d.astype(np.float16)
            labels[i] = lab

    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_val = max(1, int(n * val_fraction))
    splits = {"val": idx[:n_val], "train": idx[n_val:]}
    for split, ids in splits.items():
        path = out_dir / f"nyu_{split}.npz"
        np.savez_compressed(path, depth=depths[ids], labels=labels[ids])
        print(f"{split}: {len(ids)} frames -> {path}")


def _main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Export NYU Depth V2 to walkability npz")
    p.add_argument("--mat", default="data/nyu_depth_v2_labeled.mat")
    p.add_argument("--out", default="data/nyu")
    p.add_argument("--width", type=int, default=160)
    p.add_argument("--height", type=int, default=120)
    p.add_argument("--depth-field", choices=["rawDepths", "depths"], default="rawDepths")
    args = p.parse_args(argv)
    export_walkability_npz(
        args.mat, args.out, args.width, args.height, depth_field=args.depth_field
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
