"""Shared data types for the pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Intrinsics:
    """Pinhole camera intrinsics."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @classmethod
    def kinect_like(cls, width: int, height: int) -> "Intrinsics":
        """Kinect v1 / NYU Depth V2 intrinsics scaled to the requested size.

        Using these for the synthetic source too means the whole pipeline
        transfers to NYU Depth V2 frames without recalibration.
        """
        s = width / 640.0
        return cls(
            fx=525.0 * s,
            fy=525.0 * s,
            cx=(width - 1) / 2.0,
            cy=(height - 1) / 2.0,
            width=width,
            height=height,
        )


@dataclass
class Frame:
    """One RGB-D frame.

    depth is z-depth (distance along the optical axis) in meters, float32,
    with 0 marking invalid/missing measurements (sensor convention).
    """

    rgb: np.ndarray  # (H, W, 3) uint8, BGR
    depth: np.ndarray  # (H, W) float32, meters, 0 = invalid
    intrinsics: Intrinsics
    index: int
    timestamp: float
    # Ground-truth walkability labels (LABEL_* in walkable.py), only available
    # from sources that know the scene geometry (synthetic, with_labels=True).
    labels: np.ndarray | None = None  # (H, W) uint8
