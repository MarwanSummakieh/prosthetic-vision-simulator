# Simulated Prosthetic Vision (`spvsim`)

A real-time simulator that turns depth video into phosphene patterns, to test
whether highlighting walkable space helps people navigate with a visual prosthesis.

Playground for the master's thesis *Real-Time Depth-Based Walkable-Space
Encoding for Simulated Prosthetic Vision in Indoor Navigation*
(see [the proposal](Masters_Thesis_Proposal_Prosthetic_Vision.md)).

The project has two tracks:

1. **Simulation track (this package, `spvsim`)** — PC-based Python pipeline:
   RGB-D source → walkable-space detection → scene encoding → phosphene
   rendering → latency metrics. This is the platform for the human study.
2. **Embedded track (later)** — a distilled detector on microcontroller-class
   hardware, proving the low-power claim.

## Pipeline

```
RGB-D source ──> depth ──> walkable-space ──> encoder ──> phosphene renderer
(synthetic /              detection           raw vs.     (jitter, dropout,
 NYU Depth V2)            (RANSAC floor +     simplified   levels, afterglow)
                           height rules)      conditions)
```

The two encoders are the experimental conditions of the thesis:

- **Raw** — depth subsampled straight to phosphene brightness (nearness = bright).
- **Simplified** — walkable floor is suppressed, obstacles light up by
  proximity, drop-off hazards pulse, and a guidance dot on the bottom row
  marks the deepest walkable direction.

Both conditions share one simulated implant (same electrode layout, dropout,
brightness quantization), so percept differences come from the encoding only.

## Tech stack

Python 3.10+, NumPy, OpenCV (viewer and rendering), optional PyTorch for the
learned detector, optional h5py for NYU Depth V2, pytest.

## Quickstart

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .[dev]

spvsim                 # live viewer, synthetic corridor scene
spvsim --pit           # add a drop-off hazard
spvsim --grid 32       # denser phosphene grid (default 20x20)
spvsim --headless --frames 120 --save-every 30   # no window, save snapshots
pytest                 # test suite
```

### Viewer controls

| Key | Action |
| --- | ------ |
| `q` / `Esc` | quit |
| `space` | pause |
| `v` | toggle debug view / full-screen percept view |
| `m` | percept view: switch raw ↔ simplified |
| `s` | save screenshot to `captures/` |
| `r` | regenerate the synthetic scene |

## Phase 3: learned walkable-space model

TinySegNet (~70K params, depthwise-separable U-Net) takes 2-channel input
(inverse depth + validity) and predicts the 4 walkability labels at 1/4
resolution. It trains on procedurally generated corridors with pixel-perfect
geometric ground truth — depth-only input keeps the synthetic-to-real domain
gap small.

```powershell
pip install -e .[train]                        # installs torch (CPU is fine)
python -m spvsim.datagen --out data/synth      # ~2600 randomized frames, <1 min
python -m spvsim.train --data data/synth --out models/tinyseg_synth.pt
python -m spvsim.evaluate                      # IoU + latency vs rule baseline
spvsim --detector learned                      # run the viewer on the model
```

A trained checkpoint is committed at `models/tinyseg_synth.pt`, so
`spvsim --detector learned` works without retraining (it still needs the
`train` extra for PyTorch). Results on 240 synthetic validation frames are in
[reports/phase3_synth_eval.md](reports/phase3_synth_eval.md): mIoU 0.952 for
TinySegNet against 0.632 for the rule-based detector, at 11.3 ms vs 2.1 ms per
frame. The report notes that part of that gap comes from the model being trained
on the same label protocol, and that NYU real-data evaluation is the fairer test.

### NYU Depth V2

Download `nyu_depth_v2_labeled.mat` (~2.8 GB) from the
[NYU Depth V2 page](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)
into `data/`, then:

```powershell
pip install -e .[nyu]
spvsim --source nyu --nyu-path data/nyu_depth_v2_labeled.mat
```

## Layout

```
src/spvsim/
  core.py        Frame / Intrinsics types
  synthetic.py   ray-cast corridor RGB-D source (deterministic, no downloads)
  nyu.py         NYU Depth V2 loader
  walkable.py    RANSAC floor fit + height-based labels (rule-based baseline)
  learned.py     TinySegNet drop-in detector (same interface as rule-based)
  models.py      TinySegNet architecture + checkpoint helpers (torch)
  datagen.py     randomized synthetic dataset generator (depth + GT labels)
  train.py       training loop (weighted CE, val mIoU checkpointing)
  evaluate.py    rule-based vs learned comparison report
  encoders.py    raw + simplified activation encoders
  phosphenes.py  Gaussian phosphene renderer (SPV imperfections)
  latency.py     per-stage timers + CSV logging
  app.py         CLI, viewer, headless runner
tests/           unit + end-to-end tests
models/          trained TinySegNet checkpoint
reports/         Phase 3 evaluation results
```

## Design notes

- Phosphene counts of real implants are tiny (Argus II: 60 electrodes;
  PRIMA: 378), so the default 20×20 grid is already optimistic — the encoder
  only ever needs a low-resolution result, which is what justifies aggressive
  subsampling in the perception stage.
- The synthetic source uses Kinect-like intrinsics (NYU Depth V2's sensor),
  so the pipeline transfers to the dataset unchanged.
- Latency is logged per stage (`--log-csv`) because the real-time budget is a
  research question, not just an implementation detail.

## Status (proposal phases)

Work in progress for a master's thesis. Progress against the phases in the proposal:

- [x] Phase 2 — prototype: sources, raw + simplified renderers, latency logging
- [ ] Phase 2 — live RGB-D sensor source (RealSense/OAK-D) once hardware is chosen
- [x] Phase 3 — TinySegNet trained on synthetic corridors, compared to rule baseline
- [ ] Phase 3 — NYU Depth V2 fine-tune / real-data validation
- [ ] Phase 4 — human-study harness (tasks, logging, questionnaires)
