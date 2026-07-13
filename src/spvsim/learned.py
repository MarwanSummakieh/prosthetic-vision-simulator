"""Learned walkable-space detector: TinySegNet drop-in for the rule baseline.

Implements the same detect(Frame) -> WalkableResult interface as
RuleBasedWalkableDetector, so encoders and the viewer are agnostic to which
detector produced the labels (that is the Phase 3 comparison).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from spvsim.core import Frame
from spvsim.walkable import WalkableResult


class LearnedWalkableDetector:
    def __init__(self, weights: str | Path = "models/tinyseg_synth.pt"):
        try:
            import torch  # noqa: F401
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "torch is required for the learned detector: pip install -e .[train]"
            ) from e
        from spvsim.models import load_checkpoint

        weights = Path(weights)
        if not weights.exists():
            raise FileNotFoundError(
                f"model weights not found: {weights} "
                "(train them with python -m spvsim.train)"
            )
        self.model, self.meta = load_checkpoint(weights)
        th, tw = self.meta.get("train_size", (120, 160))
        self.input_size = (int(tw), int(th))  # cv2 uses (w, h)

    def detect(self, frame: Frame) -> WalkableResult:
        depth = frame.depth
        h, w = depth.shape
        small = cv2.resize(depth, self.input_size, interpolation=cv2.INTER_NEAREST)
        labels_small = self.model.predict_labels(small)
        labels = cv2.resize(labels_small, (w, h), interpolation=cv2.INTER_NEAREST)
        return WalkableResult(
            labels=labels,
            heights=np.full((h, w), np.nan, np.float32),  # not estimated
            plane=None,  # no explicit plane model
            camera_height=None,
        )
