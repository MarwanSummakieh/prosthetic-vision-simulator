"""spvsim entry point: live viewer / headless runner for the SPV pipeline.

Debug view (default):
    [ RGB ] [ depth ] [ walkable labels ]
    [ raw percept ] [ simplified percept ] [ latency panel ]

Percept view: full-window simulated percept only (what a study participant
would see). Toggle with 'v', switch condition with 'm'.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from spvsim.core import Frame
from spvsim.encoders import RawDepthEncoder, SimplifiedEncoder
from spvsim.latency import CsvLatencyLog, StageTimer
from spvsim.phosphenes import PhospheneRenderer
from spvsim.synthetic import SyntheticCorridor
from spvsim.walkable import (
    LABEL_FLOOR,
    LABEL_HAZARD,
    LABEL_OBSTACLE,
    RuleBasedWalkableDetector,
    WalkableResult,
)

WINDOW = "spvsim"
_LABEL_COLORS = {  # BGR
    LABEL_FLOOR: (70, 180, 70),
    LABEL_OBSTACLE: (60, 60, 230),
    LABEL_HAZARD: (0, 215, 235),
}


# --------------------------------------------------------------------- tiles


def _fit(img: np.ndarray, tw: int, th: int) -> np.ndarray:
    """Letterbox-resize img into a (th, tw) tile."""
    h, w = img.shape[:2]
    s = min(tw / w, th / h)
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    if resized.ndim == 2:
        resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
    tile = np.zeros((th, tw, 3), np.uint8)
    y0, x0 = (th - nh) // 2, (tw - nw) // 2
    tile[y0 : y0 + nh, x0 : x0 + nw] = resized
    return tile


def _caption(tile: np.ndarray, text: str) -> np.ndarray:
    bar_h = 22
    out = tile.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], bar_h), (28, 28, 28), -1)
    cv2.putText(
        out, text, (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 210, 210), 1, cv2.LINE_AA
    )
    return out


def _depth_vis(depth: np.ndarray, near: float = 0.4, far: float = 6.0) -> np.ndarray:
    valid = depth > 0
    norm = np.clip((far - depth) / (far - near), 0.0, 1.0)
    img = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[~valid] = 0
    return img


def _labels_vis(rgb: np.ndarray, walkable: WalkableResult) -> np.ndarray:
    overlay = (rgb * 0.5).astype(np.uint8)
    for label, color in _LABEL_COLORS.items():
        mask = walkable.labels == label
        overlay[mask] = (
            0.45 * overlay[mask] + 0.55 * np.array(color, np.float32)
        ).astype(np.uint8)
    return overlay


def _info_panel(
    size: tuple[int, int],
    timer: StageTimer,
    fps: float,
    frame: Frame,
    args: argparse.Namespace,
) -> np.ndarray:
    w, h = size
    panel = np.zeros((h, w, 3), np.uint8)

    def put(line: str, y: int, color=(205, 205, 205)):
        cv2.putText(
            panel, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA
        )

    y = 22
    put(f"SPV SIMULATOR  frame {frame.index}   {fps:5.1f} FPS (wall)", y, (255, 255, 255))
    y += 24
    for line in timer.table().splitlines():
        put(line, y)
        y += 17
    y += 8
    put(
        f"grid {args.grid[0]}x{args.grid[1]}  levels {args.levels}  "
        f"dropout {args.dropout:.0%}  persistence {args.persistence}",
        y,
        (160, 200, 255),
    )
    y += 20
    put("labels: floor=green  obstacle=red  hazard=yellow", y, (140, 180, 140))
    y += 20
    put("[q] quit  [space] pause  [s] screenshot", y, (150, 150, 150))
    y += 17
    put("[v] percept view  [m] raw/simplified  [r] new scene", y, (150, 150, 150))
    return panel


def _compose_debug(
    frame: Frame,
    walkable: WalkableResult,
    raw_img: np.ndarray,
    simp_img: np.ndarray,
    timer: StageTimer,
    fps: float,
    args: argparse.Namespace,
) -> np.ndarray:
    tw, th = 400, 300
    top = np.hstack(
        [
            _caption(_fit(frame.rgb, tw, th), "RGB (scene camera)"),
            _caption(_fit(_depth_vis(frame.depth), tw, th), "DEPTH (turbo, black=invalid)"),
            _caption(
                _fit(_labels_vis(frame.rgb, walkable), tw, th),
                f"WALKABLE-SPACE LABELS ({args.detector})",
            ),
        ]
    )
    pw = 300
    bottom = np.hstack(
        [
            _caption(_fit(raw_img, pw, pw), "PERCEPT: RAW DEPTH"),
            _caption(_fit(simp_img, pw, pw), "PERCEPT: SIMPLIFIED"),
            _info_panel((3 * tw - 2 * pw, pw), timer, fps, frame, args),
        ]
    )
    return np.vstack([top, bottom])


# ----------------------------------------------------------------------- CLI


def _parse_size(s: str) -> tuple[int, int]:
    w, h = s.lower().split("x")
    return int(w), int(h)


def _parse_grid(s: str) -> tuple[int, int]:
    """'20' -> (20, 20); '24x16' (cols x rows) -> (16, 24) as (rows, cols)."""
    if "x" in s.lower():
        c, r = s.lower().split("x")
        return int(r), int(c)
    n = int(s)
    return n, n


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="spvsim", description="Simulated prosthetic vision pipeline"
    )
    p.add_argument("--source", choices=["synthetic", "nyu"], default="synthetic")
    p.add_argument("--nyu-path", default="data/nyu_depth_v2_labeled.mat")
    p.add_argument("--detector", choices=["rule", "learned"], default="rule")
    p.add_argument("--weights", default="models/tinyseg_synth.pt",
                   help="TinySegNet checkpoint for --detector learned")
    p.add_argument("--size", type=_parse_size, default=(480, 360), metavar="WxH")
    p.add_argument("--grid", type=_parse_grid, default=(20, 20), metavar="N|CxR",
                   help="phosphene grid (default 20 -> 20x20)")
    p.add_argument("--frames", type=int, default=0, help="0 = run until quit")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pit", action="store_true", help="add a drop-off hazard to the scene")
    p.add_argument("--headless", action="store_true", help="no window; for CI/benchmarks")
    p.add_argument("--save-every", type=int, default=0, metavar="N",
                   help="save the composed view every N frames")
    p.add_argument("--out", default="captures", help="directory for screenshots")
    p.add_argument("--log-csv", default=None, metavar="PATH",
                   help="write per-frame stage latencies to CSV")
    p.add_argument("--levels", type=int, default=6, help="phosphene brightness levels")
    p.add_argument("--dropout", type=float, default=0.10, help="dead-electrode fraction")
    p.add_argument("--persistence", type=float, default=0.6, help="phosphene afterglow 0..1")
    p.add_argument("--view", choices=["debug", "percept"], default="debug")
    return p


def _make_source(args: argparse.Namespace):
    if args.source == "nyu":
        from spvsim.nyu import NYUDepthV2Source

        return NYUDepthV2Source(args.nyu_path)
    w, h = args.size
    return SyntheticCorridor(width=w, height=h, seed=args.seed, with_pit=args.pit)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.headless and args.frames <= 0:
        args.frames = 120

    try:
        source = _make_source(args)
        if args.detector == "learned":
            from spvsim.learned import LearnedWalkableDetector

            detector = LearnedWalkableDetector(args.weights)
        else:
            detector = RuleBasedWalkableDetector(seed=args.seed)
    except (FileNotFoundError, ImportError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    enc_raw = RawDepthEncoder(grid=args.grid)
    enc_simp = SimplifiedEncoder(grid=args.grid)
    renderer_kwargs = dict(
        grid=args.grid,
        levels=args.levels,
        dropout=args.dropout,
        persistence=args.persistence,
        seed=args.seed,  # same seed: identical simulated implant in both conditions
    )
    render_raw = PhospheneRenderer(**renderer_kwargs)
    render_simp = PhospheneRenderer(**renderer_kwargs)

    timer = StageTimer()
    csv_log = CsvLatencyLog(args.log_csv) if args.log_csv else None
    out_dir = Path(args.out)
    frame_times: deque[float] = deque(maxlen=60)
    percept_condition = "simplified"
    view = args.view
    n_done = 0
    seed_bump = 0
    rc = 0

    try:
        while args.frames <= 0 or n_done < args.frames:
            t_frame = time.perf_counter()
            with timer.track("source"):
                frame = next(source)
            with timer.track("walkable"):
                walkable = detector.detect(frame)
            with timer.track("enc_raw"):
                out_raw = enc_raw.encode(frame.depth, walkable, frame.timestamp)
            with timer.track("enc_simp"):
                out_simp = enc_simp.encode(frame.depth, walkable, frame.timestamp)
            with timer.track("render_raw"):
                img_raw = render_raw.render(out_raw.activations)
            with timer.track("render_simp"):
                img_simp = render_simp.render(out_simp.activations)

            frame_times.append(time.perf_counter() - t_frame)
            fps = len(frame_times) / max(sum(frame_times), 1e-6)
            if csv_log:  # pipeline stages only; compose is display overhead
                csv_log.write(
                    frame.index,
                    {k: v for k, v in timer.last.items() if k != "compose"},
                )

            saving = args.save_every > 0 and n_done % args.save_every == 0
            if not args.headless or saving:
                with timer.track("compose"):
                    if view == "percept":
                        big = img_simp if percept_condition == "simplified" else img_raw
                        shown = _caption(
                            _fit(big, 640, 640), f"PERCEPT: {percept_condition.upper()}"
                        )
                    else:
                        shown = _compose_debug(
                            frame, walkable, img_raw, img_simp, timer, fps, args
                        )
                if saving:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(out_dir / f"spvsim_f{frame.index:04d}.png"), shown)

            if not args.headless:
                cv2.imshow(WINDOW, shown)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord(" "):
                    while True:
                        key2 = cv2.waitKey(50) & 0xFF
                        if key2 in (ord(" "), ord("q"), 27):
                            break
                    if key2 in (ord("q"), 27):
                        break
                elif key == ord("s"):
                    out_dir.mkdir(parents=True, exist_ok=True)
                    path = out_dir / f"spvsim_f{frame.index:04d}.png"
                    cv2.imwrite(str(path), shown)
                    print(f"saved {path}")
                elif key == ord("v"):
                    view = "percept" if view == "debug" else "debug"
                elif key == ord("m"):
                    percept_condition = (
                        "raw" if percept_condition == "simplified" else "simplified"
                    )
                elif key == ord("r"):
                    seed_bump += 1
                    source.reset(args.seed + seed_bump)
                    render_raw.reset()
                    render_simp.reset()

            n_done += 1
    finally:
        if csv_log:
            csv_log.close()
        if not args.headless:
            cv2.destroyAllWindows()

    print(f"\nprocessed {n_done} frames")
    print(timer.table())
    return rc


if __name__ == "__main__":
    sys.exit(main())
