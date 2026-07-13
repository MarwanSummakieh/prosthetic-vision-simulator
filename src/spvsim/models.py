"""TinySegNet: a depthwise-separable encoder-decoder for walkability labels.

Designed for the embedded track from day one: ~70K parameters, 2-channel
input (inverse depth + validity mask), 4-class logits at 1/4 resolution
(the phosphene grid is 20x20 - full-resolution output is wasted work).

Requires torch (install with `pip install -e .[train]`).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_CLASSES = 4  # unknown/ignore, floor, obstacle, hazard
DEFAULT_WIDTHS = (24, 40, 64, 96)


def depth_to_input(depth: np.ndarray) -> np.ndarray:
    """(H, W) metric depth, 0=invalid -> (2, H, W) float32 net input.

    Channel 0: normalized inverse depth (near = large), 0 where invalid.
    Channel 1: validity mask. Inverse depth is used because near structure
    matters most for navigation and it is bounded for d -> inf.
    """
    valid = depth > 0
    disp = np.zeros_like(depth, np.float32)
    disp[valid] = 1.0 / np.maximum(depth[valid], 0.25)
    disp *= 0.25  # 1/(0.25 m) -> 1.0
    return np.stack([disp, valid.astype(np.float32)])


class DSConv(nn.Module):
    """Depthwise 3x3 + pointwise 1x1, both BN+ReLU (MobileNet-style)."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(c_in, c_in, 3, stride, 1, groups=c_in, bias=False)
        self.bn1 = nn.BatchNorm2d(c_in)
        self.pw = nn.Conv2d(c_in, c_out, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)

    def forward(self, x):
        x = F.relu(self.bn1(self.dw(x)), inplace=True)
        return F.relu(self.bn2(self.pw(x)), inplace=True)


class TinySegNet(nn.Module):
    def __init__(
        self,
        in_ch: int = 2,
        n_classes: int = N_CLASSES,
        widths: tuple[int, int, int, int] = DEFAULT_WIDTHS,
    ):
        super().__init__()
        w0, w1, w2, w3 = widths
        self.widths = tuple(widths)
        self.stem = nn.Sequential(  # /2
            nn.Conv2d(in_ch, w0, 3, 2, 1, bias=False),
            nn.BatchNorm2d(w0),
            nn.ReLU(inplace=True),
        )
        self.enc1 = nn.Sequential(DSConv(w0, w1, 2), DSConv(w1, w1))  # /4
        self.enc2 = nn.Sequential(DSConv(w1, w2, 2), DSConv(w2, w2))  # /8
        self.enc3 = nn.Sequential(DSConv(w2, w3, 2), DSConv(w3, w3), DSConv(w3, w3))  # /16
        self.dec2 = nn.Sequential(DSConv(w3 + w2, w2), DSConv(w2, w2))  # /8
        self.dec1 = DSConv(w2 + w1, w1)  # /4
        self.head = nn.Conv2d(w1, n_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 2, H, W) -> logits (B, n_classes, H/4, W/4)."""
        s = self.stem(x)
        e1 = self.enc1(s)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        d2 = self.dec2(torch.cat([F.interpolate(e3, size=e2.shape[-2:], mode="nearest"), e2], 1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="nearest"), e1], 1))
        return self.head(d1)

    @torch.no_grad()
    def predict_labels(self, depth: np.ndarray) -> np.ndarray:
        """(H, W) depth -> (H, W) uint8 labels at input resolution."""
        x = torch.from_numpy(depth_to_input(depth))[None]
        logits = self.forward(x)
        logits = F.interpolate(logits, size=depth.shape, mode="bilinear", align_corners=False)
        return logits.argmax(1)[0].to(torch.uint8).numpy()


def _plain(v):
    """Numpy scalars -> Python primitives so weights_only loading stays safe."""
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    return v


def save_checkpoint(path, model: TinySegNet, **meta) -> None:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "widths": model.widths,
            "in_ch": model.stem[0].in_channels,
            "n_classes": model.head.out_channels,
            "input_format": "disp2ch_v1",
            **_plain(meta),
        },
        path,
    )


def load_checkpoint(path, map_location="cpu") -> tuple[TinySegNet, dict]:
    # Older checkpoints stored numpy scalar metrics; these reconstruction
    # functions are benign, so allowlist them for the safe loader.
    safe = [np._core.multiarray.scalar, np.dtype, np.dtypes.Float64DType]
    with torch.serialization.safe_globals(safe):
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
    model = TinySegNet(
        in_ch=ckpt["in_ch"], n_classes=ckpt["n_classes"], widths=tuple(ckpt["widths"])
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
