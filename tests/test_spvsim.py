import numpy as np
import pytest

from spvsim import (
    PhospheneRenderer,
    RawDepthEncoder,
    RuleBasedWalkableDetector,
    SimplifiedEncoder,
    SyntheticCorridor,
)
from spvsim.walkable import LABEL_FLOOR, LABEL_OBSTACLE


@pytest.fixture(scope="module")
def frames():
    src = SyntheticCorridor(width=320, height=240, seed=3)
    return [next(src) for _ in range(4)]


def test_synthetic_frames_are_valid(frames):
    f = frames[0]
    assert f.rgb.shape == (240, 320, 3) and f.rgb.dtype == np.uint8
    assert f.depth.shape == (240, 320) and f.depth.dtype == np.float32
    assert np.all(np.isfinite(f.depth)) and np.all(f.depth >= 0)
    assert (f.depth > 0).mean() > 0.7  # mostly valid measurements
    assert f.rgb.std() > 5  # actually rendered something


def test_camera_advances(frames):
    diff = np.abs(frames[0].depth - frames[3].depth)
    assert diff.mean() > 0.001


def test_floor_plane_recovered(frames):
    det = RuleBasedWalkableDetector(seed=1)
    for f in frames[:3]:
        res = det.detect(f)
    assert res.plane is not None
    n, d = res.plane
    assert abs(res.camera_height - 1.4) < 0.12  # true camera height 1.4 m
    assert n[1] > 0.85  # d>0 orientation: normal points floor-ward (cam y down)


def test_labels_reasonable(frames):
    det = RuleBasedWalkableDetector(seed=1)
    for f in frames[:3]:
        res = det.detect(f)
    h = res.labels.shape[0]
    bottom = res.labels[int(h * 0.88):]
    valid_bottom = bottom[bottom != 0]
    assert valid_bottom.size > 0
    assert (valid_bottom == LABEL_FLOOR).mean() > 0.5  # ground ahead is floor
    assert (res.labels == LABEL_OBSTACLE).mean() > 0.005  # boxes were found


def test_encoders_shapes_and_sparsity(frames):
    det = RuleBasedWalkableDetector(seed=1)
    for f in frames[:3]:
        res = det.detect(f)
    grid = (16, 16)
    raw = RawDepthEncoder(grid=grid).encode(f.depth, res, f.timestamp)
    simp = SimplifiedEncoder(grid=grid).encode(f.depth, res, f.timestamp)
    for out in (raw, simp):
        assert out.activations.shape == grid
        assert out.activations.min() >= 0.0 and out.activations.max() <= 1.0
    # The whole point of simplification: fewer active phosphenes.
    assert (simp.activations > 0.05).mean() < (raw.activations > 0.05).mean()


def test_renderer_basics():
    r = PhospheneRenderer(grid=(8, 8), out_size=160, dropout=0.0, persistence=0.0, seed=0)
    zero = r.render(np.zeros((8, 8)))
    assert zero.shape == (160, 160) and zero.max() == 0

    act = np.zeros((8, 8))
    act[3, 4] = 1.0
    img = r.render(act)
    assert img.max() > 100
    ys, xs = np.nonzero(img > 50)
    assert abs(ys.mean() - r.pos_y[3, 4]) < 12
    assert abs(xs.mean() - r.pos_x[3, 4]) < 12

    dead = PhospheneRenderer(grid=(8, 8), out_size=160, dropout=1.0, persistence=0.0, seed=0)
    assert dead.render(np.ones((8, 8))).max() == 0


def test_synthetic_gt_labels():
    src = SyntheticCorridor(width=160, height=120, seed=5, with_pit=True, with_labels=True)
    f = next(src)
    assert f.labels is not None and f.labels.shape == f.depth.shape
    assert f.labels.dtype == np.uint8 and f.labels.max() <= 3
    assert (f.labels == LABEL_FLOOR).mean() > 0.10  # floor visible
    assert (f.labels == LABEL_OBSTACLE).mean() > 0.05  # walls/boxes visible


def test_datagen_split():
    from spvsim.datagen import generate_split

    depths, labels = generate_split(
        n_scenes=2, frames_per_scene=3, width=80, height=60, seed=1
    )
    assert depths.shape == (6, 60, 80) and depths.dtype == np.float16
    assert labels.shape == (6, 60, 80) and labels.dtype == np.uint8
    assert np.isfinite(depths.astype(np.float32)).all()


def test_tinysegnet_forward():
    torch = pytest.importorskip("torch")
    from spvsim.models import TinySegNet, depth_to_input

    model = TinySegNet()
    n_params = sum(t.numel() for t in model.parameters())
    assert n_params < 120_000  # embedded budget

    x = torch.zeros(2, 2, 120, 160)
    logits = model(x)
    assert logits.shape == (2, 4, 30, 40)

    depth = np.zeros((60, 80), np.float32)
    depth[30:, :] = 2.0
    inp = depth_to_input(depth)
    assert inp.shape == (2, 60, 80)
    assert inp[0].max() <= 1.0 and inp[1].max() == 1.0
    assert inp[0][:30].max() == 0.0  # invalid -> 0 disparity


def test_headless_end_to_end(tmp_path):
    from spvsim.app import main

    rc = main(
        [
            "--headless",
            "--frames", "6",
            "--size", "256x192",
            "--save-every", "3",
            "--out", str(tmp_path),
            "--log-csv", str(tmp_path / "latency.csv"),
        ]
    )
    assert rc == 0
    assert len(list(tmp_path.glob("*.png"))) >= 2
    csv_text = (tmp_path / "latency.csv").read_text().strip().splitlines()
    assert len(csv_text) >= 7  # header + 6 frames
    assert csv_text[0].startswith("frame,")
