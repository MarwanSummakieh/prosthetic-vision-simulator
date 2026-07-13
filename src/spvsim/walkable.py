"""Rule-based walkable-space detection (thesis Phase 3 baseline).

Fits the floor plane with RANSAC on back-projected depth points, then
classifies every pixel by its height above that plane:

    FLOOR     |height| <= floor_tol         (walkable support surface)
    OBSTACLE  floor_tol < height <= max_h   (things a walker can hit)
    HAZARD    height < -drop & near         (drop-offs: stairs, pits)
    UNKNOWN   invalid depth or overhead structure (ceiling)

The plane is temporally smoothed (EMA) for stability while walking.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from spvsim.core import Frame

LABEL_UNKNOWN = 0
LABEL_FLOOR = 1
LABEL_OBSTACLE = 2
LABEL_HAZARD = 3


@dataclass
class WalkableResult:
    labels: np.ndarray  # (H, W) uint8, LABEL_* values
    heights: np.ndarray  # (H, W) float32, meters above floor plane, nan = invalid
    # Floor plane (unit n, d): n.p = d, oriented so height(p) = d - n.p is
    # positive above the floor; n therefore points floor-ward (camera y down).
    plane: tuple[np.ndarray, float] | None
    camera_height: float | None  # = d, meters (sanity signal / test hook)


class RuleBasedWalkableDetector:
    def __init__(
        self,
        floor_tol: float = 0.08,
        max_obstacle_height: float = 2.0,
        hazard_drop: float = 0.15,
        hazard_max_range: float = 4.5,
        ransac_iters: int = 60,
        ransac_tol: float = 0.035,
        max_candidates: int = 3000,
        ema: float = 0.35,
        seed: int = 0,
    ) -> None:
        self.floor_tol = floor_tol
        self.max_obstacle_height = max_obstacle_height
        self.hazard_drop = hazard_drop
        self.hazard_max_range = hazard_max_range
        self.ransac_iters = ransac_iters
        self.ransac_tol = ransac_tol
        self.max_candidates = max_candidates
        self.ema = ema
        self._rng = np.random.default_rng(seed)
        self._plane: tuple[np.ndarray, float] | None = None

    # ------------------------------------------------------------------ plane

    def _backproject(self, frame: Frame) -> np.ndarray:
        intr = frame.intrinsics
        z = frame.depth
        u = np.arange(intr.width, dtype=np.float32)[None, :]
        v = np.arange(intr.height, dtype=np.float32)[:, None]
        x = (u - intr.cx) / intr.fx * z
        y = (v - intr.cy) / intr.fy * z
        return np.stack([x, y, z], axis=-1)  # camera coords, y down

    def _fit_plane(self, points: np.ndarray, valid: np.ndarray) -> tuple | None:
        H = points.shape[0]
        # Floor candidates: valid points in the lower part of the image.
        cand_mask = valid.copy()
        cand_mask[: int(H * 0.55)] = False
        cand = points[cand_mask]
        if cand.shape[0] < 100:
            return None
        if cand.shape[0] > self.max_candidates:
            idx = self._rng.choice(cand.shape[0], self.max_candidates, replace=False)
            cand = cand[idx]

        m = cand.shape[0]
        tri = self._rng.integers(0, m, size=(self.ransac_iters, 3))
        p1, p2, p3 = cand[tri[:, 0]], cand[tri[:, 1]], cand[tri[:, 2]]
        n = np.cross(p2 - p1, p3 - p1)
        norms = np.linalg.norm(n, axis=1)
        ok = norms > 1e-6
        if not np.any(ok):
            return None
        n = n[ok] / norms[ok, None]
        d = np.einsum("ij,ij->i", n, p1[ok])
        # Orient each hypothesis so the camera (origin) is on the positive
        # side: height(p) = d - n.p, camera height = d > 0. With that
        # orientation n points floor-ward, i.e. +y in camera coords (y down).
        flip = d < 0
        n[flip] *= -1.0
        d[flip] *= -1.0
        gated = n[:, 1] > 0.7
        if not np.any(gated):
            return None
        n, d = n[gated], d[gated]

        dist = np.abs(d[:, None] - n @ cand.T)  # (hyp, m)
        inlier_counts = (dist < self.ransac_tol).sum(axis=1)
        best = int(np.argmax(inlier_counts))
        if inlier_counts[best] < m * 0.2:
            return None

        # Least-squares refinement on the inliers of the best hypothesis.
        inl = cand[dist[best] < self.ransac_tol]
        centroid = inl.mean(axis=0)
        _, _, vt = np.linalg.svd(inl - centroid, full_matrices=False)
        n_ref = vt[-1]
        d_ref = float(n_ref @ centroid)
        if d_ref < 0:
            n_ref, d_ref = -n_ref, -d_ref
        if n_ref[1] < 0.7:  # refinement drifted off the floor: keep RANSAC plane
            n_ref, d_ref = n[best], float(d[best])
        return n_ref.astype(np.float32), d_ref

    def _smooth_plane(self, plane: tuple | None) -> tuple | None:
        if plane is None:
            return self._plane  # reuse last known plane on a failed fit
        if self._plane is None:
            self._plane = plane
            return plane
        n_prev, d_prev = self._plane
        n_new, d_new = plane
        if float(n_new @ n_prev) < 0:
            n_new, d_new = -n_new, -d_new
        a = self.ema
        n = a * n_new + (1 - a) * n_prev
        n /= np.linalg.norm(n)
        d = a * d_new + (1 - a) * d_prev
        self._plane = (n.astype(np.float32), float(d))
        return self._plane

    # ----------------------------------------------------------------- detect

    def detect(self, frame: Frame) -> WalkableResult:
        valid = frame.depth > 0.05
        points = self._backproject(frame)
        plane = self._smooth_plane(self._fit_plane(points, valid))

        H, W = frame.depth.shape
        if plane is None:
            return WalkableResult(
                labels=np.zeros((H, W), np.uint8),
                heights=np.full((H, W), np.nan, np.float32),
                plane=None,
                camera_height=None,
            )

        n, d = plane
        heights = d - np.einsum("hwc,c->hw", points, n)
        heights = np.where(valid, heights, np.nan).astype(np.float32)

        near = frame.depth < self.hazard_max_range
        with np.errstate(invalid="ignore"):
            labels = np.select(
                [
                    ~valid,
                    (heights < -self.hazard_drop) & near,
                    np.abs(heights) <= self.floor_tol,
                    heights <= self.max_obstacle_height,
                ],
                [LABEL_UNKNOWN, LABEL_HAZARD, LABEL_FLOOR, LABEL_OBSTACLE],
                default=LABEL_UNKNOWN,  # overhead structure, far drop noise
            ).astype(np.uint8)
        labels = cv2.medianBlur(labels, 5)  # despeckle

        return WalkableResult(
            labels=labels, heights=heights, plane=plane, camera_height=d
        )
