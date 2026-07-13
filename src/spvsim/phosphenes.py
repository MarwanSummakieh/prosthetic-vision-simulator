"""Simulated prosthetic vision renderer.

Renders a low-resolution activation grid as a field of Gaussian phosphenes
with the standard SPV imperfections: irregular electrode placement (spatial
jitter), per-phosphene size variation, dead electrodes (dropout), a limited
number of brightness levels, and temporal persistence (afterglow).

Both experimental conditions must share one renderer configuration (same
seed), so differences between percepts come from the encoding only.
"""

from __future__ import annotations

import numpy as np


class PhospheneRenderer:
    def __init__(
        self,
        grid: tuple[int, int] = (20, 20),
        out_size: int = 480,
        sigma_rel: float = 0.33,
        jitter_rel: float = 0.16,
        size_jitter: float = 0.25,
        dropout: float = 0.10,
        levels: int = 6,
        persistence: float = 0.6,
        seed: int = 0,
    ) -> None:
        self.grid = grid
        self.out_size = int(out_size)
        self.levels = max(2, int(levels))
        self.persistence = float(persistence)
        gh, gw = grid
        rng = np.random.default_rng(seed)

        spacing = self.out_size / max(gh, gw)
        ys = (np.arange(gh) + 0.5) * spacing
        xs = (np.arange(gw) + 0.5) * spacing
        gy, gx = np.meshgrid(ys, xs, indexing="ij")
        jitter = jitter_rel * spacing
        self.pos_y = np.clip(gy + rng.normal(0, jitter, gy.shape), 0, self.out_size - 1)
        self.pos_x = np.clip(gx + rng.normal(0, jitter, gx.shape), 0, self.out_size - 1)
        self.sigma = sigma_rel * spacing * (1.0 + size_jitter * rng.uniform(-1, 1, gy.shape))
        self.alive = rng.random(gy.shape) >= dropout

        # Precompute one Gaussian stamp per phosphene (sizes vary).
        self._stamps: list[list[tuple]] = []
        for r in range(gh):
            row = []
            for c in range(gw):
                s = float(self.sigma[r, c])
                rad = max(2, int(np.ceil(3.0 * s)))
                ax = np.arange(-rad, rad + 1, dtype=np.float32)
                yy, xx = np.meshgrid(ax, ax, indexing="ij")
                cy = float(self.pos_y[r, c])
                cx = float(self.pos_x[r, c])
                fy, fx = cy - round(cy), cx - round(cx)  # subpixel offset
                stamp = np.exp(-(((yy - fy) ** 2) + ((xx - fx) ** 2)) / (2 * s * s))
                row.append((int(round(cy)), int(round(cx)), rad, stamp.astype(np.float32)))
            self._stamps.append(row)

        self._prev = np.zeros((self.out_size, self.out_size), np.float32)

    def reset(self) -> None:
        self._prev[:] = 0.0

    def render(self, activations: np.ndarray) -> np.ndarray:
        """activations: (Gh, Gw) in [0, 1] -> (S, S) uint8 percept."""
        gh, gw = self.grid
        a = np.clip(np.asarray(activations, np.float32), 0.0, 1.0)
        # Limited stimulation dynamic range: quantize to discrete levels.
        a = np.round(a * (self.levels - 1)) / (self.levels - 1)

        canvas = np.zeros((self.out_size, self.out_size), np.float32)
        S = self.out_size
        for r in range(gh):
            for c in range(gw):
                v = float(a[r, c])
                if v <= 0.0 or not self.alive[r, c]:
                    continue
                cy, cx, rad, stamp = self._stamps[r][c]
                y0, y1 = cy - rad, cy + rad + 1
                x0, x1 = cx - rad, cx + rad + 1
                sy0, sx0 = max(0, -y0), max(0, -x0)
                sy1 = stamp.shape[0] - max(0, y1 - S)
                sx1 = stamp.shape[1] - max(0, x1 - S)
                if sy1 <= sy0 or sx1 <= sx0:
                    continue
                canvas[max(0, y0):min(S, y1), max(0, x0):min(S, x1)] += (
                    v * stamp[sy0:sy1, sx0:sx1]
                )

        # Temporal persistence (phosphene afterglow), then tone-map.
        self._prev = np.maximum(canvas, self._prev * self.persistence)
        out = np.clip(self._prev, 0.0, 1.0) ** 0.85
        return (out * 255.0).astype(np.uint8)
