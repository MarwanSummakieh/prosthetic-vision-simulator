"""Per-stage latency instrumentation (thesis Phase 2 deliverable)."""

from __future__ import annotations

import csv
from collections import defaultdict, deque
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter


class StageTimer:
    def __init__(self, window: int = 120) -> None:
        self._samples: dict[str, deque] = defaultdict(lambda: deque(maxlen=window))
        self.last: dict[str, float] = {}
        self._order: list[str] = []

    @contextmanager
    def track(self, name: str):
        if name not in self._order:
            self._order.append(name)
        t0 = perf_counter()
        try:
            yield
        finally:
            dt = (perf_counter() - t0) * 1e3
            self._samples[name].append(dt)
            self.last[name] = dt

    def stats(self) -> dict[str, tuple[float, float]]:
        """name -> (mean_ms, p95_ms) over the sliding window."""
        out = {}
        for name in self._order:
            s = sorted(self._samples[name])
            if not s:
                continue
            mean = sum(s) / len(s)
            p95 = s[min(len(s) - 1, int(0.95 * (len(s) - 1)))]
            out[name] = (mean, p95)
        return out

    def total_last_ms(self) -> float:
        return sum(self.last.values())

    def table(self) -> str:
        lines = [f"{'stage':<14}{'mean ms':>9}{'p95 ms':>9}"]
        total_mean = 0.0
        for name, (mean, p95) in self.stats().items():
            lines.append(f"{name:<14}{mean:>9.2f}{p95:>9.2f}")
            total_mean += mean
        lines.append(f"{'TOTAL':<14}{total_mean:>9.2f}{'':>9}")
        return "\n".join(lines)


class CsvLatencyLog:
    """Wide-format per-frame stage timing log for offline analysis."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._file = None
        self._writer = None
        self._fields: list[str] | None = None

    def write(self, frame_index: int, last: dict[str, float]) -> None:
        if self._writer is None:
            self._fields = ["frame", *last.keys(), "total"]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = open(self.path, "w", newline="")
            self._writer = csv.DictWriter(
                self._file, fieldnames=self._fields, extrasaction="ignore"
            )
            self._writer.writeheader()
        row = {"frame": frame_index, "total": round(sum(last.values()), 3)}
        row.update({k: round(v, 3) for k, v in last.items()})
        self._writer.writerow(row)

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
