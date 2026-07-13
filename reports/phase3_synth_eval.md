# Phase 3: walkable-space detection on synthetic validation set

240 frames at 160x120, IoU vs. geometric ground truth (unknown pixels ignored).

| detector | floor | obstacle | hazard | mIoU | ms/frame |
|---|---|---|---|---|---|
| rule-based | 0.844 | 0.690 | 0.361 | 0.632 | 2.1 |
| learned (TinySegNet) | 0.974 | 0.990 | 0.893 | 0.952 | 11.3 |

Note: the learned model is trained on the exact GT label protocol, so some of its advantage over the rule baseline is definitional alignment (e.g. ceiling/overhead handling), not pure capability. The NYU real-data evaluation is the fairer test.
Trained checkpoint: models/tinyseg_synth.pt (best val mIoU 0.952, 24 epochs, ~70K params).
