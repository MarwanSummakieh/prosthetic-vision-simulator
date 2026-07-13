"""Scene -> phosphene-grid encoders: the two experimental conditions.

RawDepthEncoder      baseline: subsample depth, brightness = nearness.
SimplifiedEncoder    proposed: walkable space suppressed, obstacles lit by
                     proximity, hazards pulsing, plus a directional guidance
                     cue on the bottom row (deepest walkable corridor).

Both output a (Gh, Gw) activation map in [0, 1] to feed the renderer, so the
renderer (the simulated implant) is identical across conditions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from spvsim.walkable import (
    LABEL_FLOOR,
    LABEL_HAZARD,
    LABEL_OBSTACLE,
    WalkableResult,
)


@dataclass
class EncoderOutput:
    activations: np.ndarray  # (Gh, Gw) float32 in [0, 1]
    debug: dict = field(default_factory=dict)


def _cell_resize(img: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    gh, gw = grid
    return cv2.resize(img.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)


class RawDepthEncoder:
    """Straight depth-to-brightness subsampling (control condition)."""

    def __init__(self, grid: tuple[int, int] = (20, 20), near: float = 0.5, far: float = 5.0):
        self.grid = grid
        self.near = near
        self.far = far

    def encode(self, depth: np.ndarray, walkable: WalkableResult | None, t: float) -> EncoderOutput:
        d = np.where(depth > 0, depth, self.far)  # holes render dark (far)
        cells = _cell_resize(d, self.grid)
        act = np.clip((self.far - cells) / (self.far - self.near), 0.0, 1.0)
        return EncoderOutput(activations=act.astype(np.float32))


class SimplifiedEncoder:
    """Walkable-space simplification (proposed condition)."""

    def __init__(
        self,
        grid: tuple[int, int] = (20, 20),
        near: float = 0.7,
        far: float = 4.5,
        obstacle_min_frac: float = 0.15,
        hazard_min_frac: float = 0.08,
        guidance: bool = True,
        hazard_pulse_hz: float = 1.6,
    ):
        self.grid = grid
        self.near = near
        self.far = far
        self.obstacle_min_frac = obstacle_min_frac
        self.hazard_min_frac = hazard_min_frac
        self.guidance = guidance
        self.hazard_pulse_hz = hazard_pulse_hz

    def encode(self, depth: np.ndarray, walkable: WalkableResult | None, t: float) -> EncoderOutput:
        gh, gw = self.grid
        act = np.zeros((gh, gw), np.float32)
        # Note: labels may come from any detector (rule-based or learned); a
        # failed detection yields all-unknown labels and therefore zeros here.
        if walkable is None:
            return EncoderOutput(activations=act)

        labels = walkable.labels
        eps = 1e-6

        obst = (labels == LABEL_OBSTACLE).astype(np.float32)
        obst_frac = _cell_resize(obst, self.grid)
        obst_z_num = _cell_resize(depth * obst, self.grid)
        obst_z = obst_z_num / np.maximum(obst_frac, eps)

        # Obstacles: brightness ramps with proximity, silent beyond `far`.
        prox = np.clip((self.far - obst_z) / (self.far - self.near), 0.0, 1.0)
        obst_act = np.where(obst_z < self.far, 0.25 + 0.75 * prox, 0.0)
        act = np.where(obst_frac > self.obstacle_min_frac, obst_act, act)

        # Hazards (drop-offs): maximum-salience pulsing signal.
        haz_frac = _cell_resize((labels == LABEL_HAZARD).astype(np.float32), self.grid)
        pulse = 0.65 + 0.35 * np.sin(2 * np.pi * self.hazard_pulse_hz * t)
        act = np.where(haz_frac > self.hazard_min_frac, np.float32(pulse), act)

        # Directional guidance: mark the grid column whose walkable floor
        # extends deepest, on the bottom row (nearest to the walker).
        best_col = None
        if self.guidance:
            floor = (labels == LABEL_FLOOR).astype(np.float32)
            floor_frac = _cell_resize(floor, self.grid)
            floor_z = _cell_resize(depth * floor, self.grid) / np.maximum(floor_frac, eps)
            col_extent = np.where(floor_frac > 0.35, floor_z, 0.0).max(axis=0)
            col_extent = np.convolve(col_extent, [0.25, 0.5, 0.25], mode="same")
            best = int(np.argmax(col_extent))
            if col_extent[best] > 1.0 and haz_frac[:, best].max() <= self.hazard_min_frac:
                act[-1, best] = max(act[-1, best], 0.55)
                best_col = best

        return EncoderOutput(
            activations=np.clip(act, 0.0, 1.0),
            debug={"guidance_col": best_col},
        )
