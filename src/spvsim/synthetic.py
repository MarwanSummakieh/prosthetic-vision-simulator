"""Procedural indoor corridor rendered by analytic ray casting.

Gives the pipeline a deterministic, dependency-free RGB-D source with a known
floor plane and known obstacle layout, so every stage can be exercised (and
unit-tested) before a real sensor or dataset is plugged in. The virtual camera
walks forward through a corridor with box obstacles, with Kinect-like
intrinsics, depth noise, and dropout holes.

World frame: x right, y up, z forward, floor at y = 0.
Camera frame: x right, y down, z forward (OpenCV convention); the stored
depth is z-depth along the optical axis, 0 = invalid.

Performance notes: everything is 2D-contiguous elementwise math. All
surfaces are axis-aligned, so instead of tracking hit-normal vectors, only
the hit axis (0/1/2) is tracked and lambert shading becomes a lookup into
the precomputed |ray_dir| component images. Ray-direction-derived quantities
(inverse components, abs normalized components) are precomputed once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from spvsim.core import Frame, Intrinsics

_PALETTE = np.array(
    [
        (0, 0, 0),  # 0: no hit (void)
        (118, 126, 134),  # 1: floor
        (168, 166, 158),  # 2: left wall
        (168, 166, 158),  # 3: right wall
        (128, 126, 118),  # 4: back wall
        (188, 188, 188),  # 5: ceiling
        (96, 104, 112),  # 6: pit floor
        # box colors cycle from index 7
        (60, 70, 200),
        (80, 150, 230),
        (90, 170, 90),
        (200, 140, 70),
        (150, 90, 170),
        (70, 190, 210),
    ],
    dtype=np.float32,
)
_FIRST_BOX_MAT = 7
_N_NOISE_BANKS = 4

# Material id -> ground-truth walkability label (see spvsim.walkable LABEL_*):
# void/ceiling -> 0 unknown, floor -> 1, walls/back/boxes -> 2 obstacle,
# pit surfaces -> 3 hazard.
_MAT_TO_LABEL = np.array([0, 1, 2, 2, 2, 0, 3] + [2] * (len(_PALETTE) - 7), np.uint8)


@dataclass
class _Box:
    lo: np.ndarray  # (3,) world-space min corner
    hi: np.ndarray  # (3,) world-space max corner


class SyntheticCorridor:
    """Endless walk through a procedurally generated corridor with obstacles."""

    def __init__(
        self,
        width: int = 480,
        height: int = 360,
        seed: int = 0,
        fps: float = 30.0,
        walk_speed: float = 0.8,
        cam_height: float = 1.4,
        pitch_deg: float = 12.0,
        n_boxes: int = 5,
        with_pit: bool = False,
        max_range: float = 8.0,
        noise: bool = True,
        half_width: float = 1.5,
        with_labels: bool = False,
    ) -> None:
        self.intrinsics = Intrinsics.kinect_like(width, height)
        self.seed = seed
        self.fps = fps
        self.walk_speed = walk_speed
        self.cam_height = cam_height
        self.pitch = np.deg2rad(pitch_deg)
        self.n_boxes = n_boxes
        self.with_pit = with_pit
        self.max_range = max_range
        self.noise = noise
        self.with_labels = with_labels

        self.half_width = half_width
        self.length = 14.0
        self.ceil_height = 2.6

        self._index = 0
        self._epoch = 0
        self._z = 0.4

        dirs = self._ray_directions()
        self._D = [np.ascontiguousarray(dirs[..., k]) for k in range(3)]
        with np.errstate(divide="ignore"):
            self._invD = [
                np.where(np.abs(d) < 1e-9, np.float32(1e12), 1.0 / d).astype(np.float32)
                for d in self._D
            ]
        self._axis_ok = [np.abs(d) > 1e-9 for d in self._D]
        d_norm = dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)
        self._abs_dn = [np.ascontiguousarray(np.abs(d_norm[..., k])) for k in range(3)]

        self._make_noise_banks()
        self._regenerate()

    # ------------------------------------------------------------------ scene

    @property
    def true_camera_height(self) -> float:
        return self.cam_height

    @property
    def true_pitch_deg(self) -> float:
        return float(np.rad2deg(self.pitch))

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = seed
        self._epoch += 1
        self._z = 0.4
        self._regenerate()

    def _make_noise_banks(self) -> None:
        """Pre-generate sensor noise fields; per-frame RNG is too slow."""
        H, W = self.intrinsics.height, self.intrinsics.width
        rng = np.random.default_rng(self.seed + 77)
        self._rgb_noise = [
            rng.normal(0.0, 4.0, (H, W, 3)).astype(np.float32)
            for _ in range(_N_NOISE_BANKS)
        ]
        self._depth_gain = [
            (1.0 + rng.normal(0.0, 0.004, (H, W))).astype(np.float32)
            for _ in range(_N_NOISE_BANKS)
        ]
        self._hole_masks = [rng.random((H, W)) < 0.004 for _ in range(_N_NOISE_BANKS)]

    def _regenerate(self) -> None:
        rng = np.random.default_rng(self.seed + 1000 * self._epoch)
        self.boxes: list[_Box] = []
        for i in range(self.n_boxes):
            w = rng.uniform(0.3, 0.9)
            h = rng.uniform(0.4, 1.7)
            d = rng.uniform(0.3, 0.9)
            # Alternate sides so a weaving walkable path always exists.
            side = 1 if i % 2 == 0 else -1
            cx = side * rng.uniform(0.25, self.half_width - 0.45)
            cz = rng.uniform(2.5, self.length - 3.0)
            lo = np.array([cx - w / 2, 0.0, cz - d / 2], dtype=np.float32)
            hi = np.array([cx + w / 2, h, cz + d / 2], dtype=np.float32)
            self.boxes.append(_Box(lo, hi))
        # Optional drop-off hazard: a pit crossing part of the corridor.
        if self.with_pit:
            pz = rng.uniform(3.0, 5.5)
            self.pit = (-0.7, 0.7, pz, pz + 1.2)  # x0, x1, z0, z1
            self.pit_depth = 0.55
        else:
            self.pit = None

    def _ray_directions(self) -> np.ndarray:
        """World-space ray directions (H, W, 3), unit camera-z component.

        Because the camera-frame z component is 1 by construction, the ray
        parameter t at a hit point equals the z-depth to store.
        """
        intr = self.intrinsics
        u = np.arange(intr.width, dtype=np.float32)
        v = np.arange(intr.height, dtype=np.float32)
        a = (u[None, :] - intr.cx) / intr.fx  # x right
        b = (v[:, None] - intr.cy) / intr.fy  # y down in image
        a = np.broadcast_to(a, (intr.height, intr.width))
        b = np.broadcast_to(b, (intr.height, intr.width))
        c, s = np.cos(self.pitch), np.sin(self.pitch)
        # Pre-pitch world dir is (a, -b, 1); pitch tilts it downward about x.
        dx = a
        dy = -b * c - s
        dz = -b * s + c
        return np.stack([dx, dy, dz], axis=-1).astype(np.float32)

    # ---------------------------------------------------------------- render

    def __iter__(self):
        return self

    def __next__(self) -> Frame:
        frame = self._render()
        self._advance()
        return frame

    def _advance(self) -> None:
        self._index += 1
        self._z += self.walk_speed / self.fps
        if self._z > self.length - 3.5:
            self._epoch += 1
            self._z = 0.4
            self._regenerate()

    def skip(self, n: int) -> None:
        """Advance the walk n frames without rendering (fast dataset sampling)."""
        for _ in range(n):
            self._advance()

    def _plane_hit(self, origin, axis, value, lo0=None, hi0=None, lo1=None, hi1=None):
        """Intersect an axis-aligned plane, bounded on the other two axes."""
        t = (value - origin[axis]) * self._invD[axis]
        valid = self._axis_ok[axis] & (t > 1e-4)
        others = [ax for ax in range(3) if ax != axis]
        for (lo, hi), ax in zip([(lo0, hi0), (lo1, hi1)], others):
            if lo is not None:
                p = origin[ax] + t * self._D[ax]
                valid &= (p >= lo) & (p <= hi)
        return t, valid

    def _render(self) -> Frame:
        intr = self.intrinsics
        H, W = intr.height, intr.width
        t_now = self._index / self.fps
        sway = 0.08 * np.sin(2 * np.pi * t_now / 4.5)
        origin = np.array([sway, self.cam_height, self._z], dtype=np.float32)
        hw, L, CH = self.half_width, self.length, self.ceil_height

        best_t = np.full((H, W), np.inf, np.float32)
        best_mat = np.zeros((H, W), np.int16)
        best_axis = np.zeros((H, W), np.uint8)  # normal axis of the hit surface

        def consider(t, valid, mat, axis):
            nonlocal best_t, best_mat, best_axis
            m = valid & (t < best_t)
            best_t = np.where(m, t, best_t)
            best_mat = np.where(m, np.int16(mat), best_mat)
            best_axis = np.where(m, np.uint8(axis), best_axis)

        # Floor (excluding the pit opening if present).
        t, valid = self._plane_hit(origin, 1, 0.0, -hw, hw, 0.0, L)
        if self.pit is not None:
            x0, x1, z0, z1 = self.pit
            px = origin[0] + t * self._D[0]
            pz = origin[2] + t * self._D[2]
            in_pit = (px >= x0) & (px <= x1) & (pz >= z0) & (pz <= z1)
            consider(t, valid & ~in_pit, 1, 1)
            tp, validp = self._plane_hit(origin, 1, -self.pit_depth, x0, x1, z0, z1)
            consider(tp, validp, 6, 1)
            # Pit interior walls (far + sides), visible through the opening.
            pd = self.pit_depth
            tp, validp = self._plane_hit(origin, 2, z1, x0, x1, -pd, 0.0)
            consider(tp, validp, 6, 2)
            tp, validp = self._plane_hit(origin, 0, x0, -pd, 0.0, z0, z1)
            consider(tp, validp, 6, 0)
            tp, validp = self._plane_hit(origin, 0, x1, -pd, 0.0, z0, z1)
            consider(tp, validp, 6, 0)
        else:
            consider(t, valid, 1, 1)

        # Walls, back wall, ceiling.
        t, valid = self._plane_hit(origin, 0, -hw, 0.0, CH, 0.0, L)
        consider(t, valid, 2, 0)
        t, valid = self._plane_hit(origin, 0, hw, 0.0, CH, 0.0, L)
        consider(t, valid, 3, 0)
        t, valid = self._plane_hit(origin, 2, L, -hw, hw, 0.0, CH)
        consider(t, valid, 4, 2)
        t, valid = self._plane_hit(origin, 1, CH, -hw, hw, 0.0, L)
        consider(t, valid, 5, 1)

        # Boxes via the slab method, one 2D pass per axis (rays start outside).
        for bi, box in enumerate(self.boxes):
            if box.hi[2] < origin[2] - 0.05:  # behind the camera
                continue
            tn = np.full((H, W), -np.inf, np.float32)
            tf = np.full((H, W), np.inf, np.float32)
            ax_n = np.zeros((H, W), np.uint8)
            for ax in range(3):
                t1 = (box.lo[ax] - origin[ax]) * self._invD[ax]
                t2 = (box.hi[ax] - origin[ax]) * self._invD[ax]
                a_min = np.minimum(t1, t2)
                a_max = np.maximum(t1, t2)
                entered = a_min > tn
                tn = np.where(entered, a_min, tn)
                ax_n = np.where(entered, np.uint8(ax), ax_n)
                tf = np.minimum(tf, a_max)
            m = (tn <= tf) & (tn > 1e-4) & (tn < best_t)
            mat = _FIRST_BOX_MAT + (bi % (len(_PALETTE) - _FIRST_BOX_MAT))
            best_t = np.where(m, tn, best_t)
            best_mat = np.where(m, np.int16(mat), best_mat)
            best_axis = np.where(m, ax_n, best_axis)

        # --- RGB shading: headlight lambert + distance fog + floor checker.
        # Axis-aligned normals: lambert = |ray_dir_hat . e_axis| via lookup.
        lambert = np.where(
            best_axis == 0,
            self._abs_dn[0],
            np.where(best_axis == 1, self._abs_dn[1], self._abs_dn[2]),
        )
        shade = 0.35 + 0.65 * lambert
        color = _PALETTE[np.clip(best_mat, 0, len(_PALETTE) - 1)] * shade[..., None]
        floor_mask = best_mat == 1
        if floor_mask.any():
            tf_ = best_t[floor_mask]
            px = origin[0] + tf_ * self._D[0][floor_mask]
            pz = origin[2] + tf_ * self._D[2][floor_mask]
            checker = ((np.floor(px / 0.6) + np.floor(pz / 0.6)) % 2) * 0.08 + 0.96
            color[floor_mask] *= checker[:, None]
        fog = np.exp(-0.055 * np.minimum(best_t, np.float32(60.0)))
        color *= fog[..., None]
        if self.noise:
            color += self._rgb_noise[self._index % _N_NOISE_BANKS]
        rgb = np.clip(color, 0, 255).astype(np.uint8)

        # --- Depth: range limit (inf -> 0 too), sensor noise, dropout holes.
        depth = np.where(best_t <= self.max_range, best_t, np.float32(0.0))
        if self.noise:
            bank = self._index % _N_NOISE_BANKS
            depth *= self._depth_gain[bank]
            depth[self._hole_masks[bank]] = 0.0
            depth[depth < 0] = 0.0

        labels = None
        if self.with_labels:
            labels = _MAT_TO_LABEL[np.clip(best_mat, 0, len(_MAT_TO_LABEL) - 1)]
            # Beyond sensor range the input carries no signal: don't supervise.
            labels = np.where(best_t <= self.max_range, labels, np.uint8(0))

        return Frame(
            rgb=rgb,
            depth=depth,
            intrinsics=intr,
            index=self._index,
            timestamp=t_now,
            labels=labels,
        )
