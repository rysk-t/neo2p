"""neoSoma CNN 1.0 Max and its standard two-pixel centre grid. Imported only for this detector."""

from collections import OrderedDict
import hashlib
import io
import pickle
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from ._residual import DISPLAY_NAME


DILATIONS = (1, 1, 1, 2, 1, 2, 1, 1)
VIEWS = 8
PAD = 64
WINDOW = 30
PATCH = WINDOW // 2
PEAK = 5
CENTER_CUT = 0.40


def _conv(inputs, outputs, kernel=3, stride=1, dilation=1, activate=True):
    layers = [nn.Conv2d(inputs, outputs, kernel, stride, (kernel - 1) * dilation // 2,
                        dilation=dilation, bias=False), nn.BatchNorm2d(outputs)]
    if activate:
        layers.append(nn.SiLU())
    return nn.Sequential(*layers)


class _Residual(nn.Module):
    def __init__(self, channels, dilation=1):
        super().__init__()
        self.body = nn.Sequential(_conv(channels, channels, dilation=dilation),
                                  _conv(channels, channels, activate=False))

    def forward(self, x):
        return F.silu(self.body(x) + x)


class Model(nn.Module):
    """Names and persistent position buffers are part of the single-model state dict."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(OrderedDict(
            stem=_conv(32, 64, kernel=4, stride=2),
            blocks=nn.Sequential(*(_Residual(64, d) for d in DILATIONS)),
        ))
        self.maps = nn.Sequential(_conv(64, 48), nn.Conv2d(48, 5, 1))
        self.compress = _conv(64, 24, kernel=1)
        self.mask = nn.Sequential(_conv(32, 32), _Residual(32), _Residual(32),
                                  nn.Conv2d(32, 4, 1), nn.PixelShuffle(2))
        axis = torch.arange(PATCH) - PATCH // 2
        off = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), -1)
        y, x = (off.float() / 3.5).unbind(-1)
        r = (x * x + y * y).sqrt()
        self.register_buffer("off", off)
        self.register_buffer("pos", torch.stack((x, y, r, x * x, y * y, x * y,
                                                  torch.exp(-r * r), torch.ones_like(r)))[None])

    def forward(self, views):
        features = self.encoder(views)
        # The other four map channels are the auxiliary foreground head used during training.
        return self.maps(features).float()[:, 0], self.compress(features)

    def masks(self, encoded, locations):
        views, channels, h, w = encoded.shape
        count = locations.shape[1]
        y, x = (locations[:, :, None, :] + self.off.reshape(1, 1, -1, 2)).unbind(-1)
        index = torch.arange(views, device=encoded.device)[:, None, None]
        patch = encoded.permute(0, 2, 3, 1)[index, y.clamp(0, h - 1), x.clamp(0, w - 1)]
        patch = patch.reshape(views * count, PATCH, PATCH, channels).permute(0, 3, 1, 2)
        pos = self.pos.to(patch.dtype).expand(len(patch), -1, -1, -1)
        features = torch.cat((patch, pos), 1).contiguous(memory_format=torch.channels_last)
        return self.mask(features).float().reshape(views, count, WINDOW, WINDOW)


def load_model(path):
    # Hash the same bytes we load, even if the external file is replaced during detection.
    data = Path(path).read_bytes()
    try:
        state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        if not isinstance(state, dict):
            raise ValueError("expected a single state dict")
        with torch.random.fork_rng(devices=[]):
            model = Model().float()
        # Check the exact set as well. BatchNorm can otherwise fill missing counters
        # from an older checkpoint even in strict mode.
        expected = model.state_dict()
        if state.keys() != expected.keys():
            raise ValueError("expected the complete 32-input, 64-channel residual CNN state dict")
        if any(not isinstance(state[key], torch.Tensor) or state[key].dtype != value.dtype
               or state[key].shape != value.shape for key, value in expected.items()):
            raise ValueError("incompatible tensor shape or dtype")
        # Offsets and position planes encode the fixed patch geometry.
        if not torch.equal(state["off"], model.off):
            raise ValueError("incompatible patch offsets")
        if not torch.allclose(state["pos"], model.pos):
            raise ValueError("incompatible positional features")
        model.load_state_dict(state, strict=True)
        if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
            raise ValueError("non-finite weights")
    except (RuntimeError, TypeError, ValueError, EOFError, IndexError, pickle.UnpicklingError) as exc:
        raise ValueError(f"{DISPLAY_NAME}: invalid weights ({exc})") from exc
    return model.eval().to(memory_format=torch.channels_last), hashlib.sha256(data).hexdigest()


def _view(x, v, inverse=False):
    if v & 4 and not inverse:
        x = x.transpose(-2, -1)
    if v & 1:
        x = x.flip(-1)
    if v & 2:
        x = x.flip(-2)
    if v & 4 and inverse:
        x = x.transpose(-2, -1)
    return x


def _locations(yx, size, v):
    y, x = yx.unbind(-1)
    if v & 4:
        y, x = x, y
    return torch.stack((size - 1 - y if v & 2 else y, size - 1 - x if v & 1 else x), -1)


def _smooth(x):
    x = F.pad(x, (1, 1, 1, 1), mode="replicate")
    x = x[..., 1:-1, :] * 0.75 + (x[..., 2:, :] + x[..., :-2, :]) * 0.125
    return x[..., 1:-1] * 0.75 + (x[..., 2:] + x[..., :-2]) * 0.125


def _peaks(center):
    maxima = F.max_pool2d(center[None], PEAK, 1, PEAK // 2)[0]
    return torch.nonzero((center >= CENTER_CUT) & (center == maxima))


@torch.inference_mode()
def predict(model, features):
    """Return the probabilities and grid before clipping, area filtering and suppression."""
    h, w = features.shape[-2:]
    side = (max(h, w) + 1) // 2 * 2
    device = model.off.device
    smoothed = _smooth(torch.as_tensor(features, device=device)[None])
    image = F.pad(smoothed, (PAD, side - w + PAD, PAD, side - h + PAD), mode="replicate")
    views = range(VIEWS)
    batch = torch.cat([_view(image, v) for v in views]).contiguous(memory_format=torch.channels_last)
    delta = PAD // 2
    crop = (slice(delta, delta + (h + 1) // 2), slice(delta, delta + (w + 1) // 2))
    with torch.autocast(device.type, dtype=torch.bfloat16):
        heat, encoded = model(batch)
        prob = torch.stack([_view(heat[v].sigmoid(), v, inverse=True) for v in views])
        center = prob.mean(0)[crop].contiguous()
        grid = _peaks(center)
        patches = []
        for group in grid.split(128):
            if not len(group):
                continue
            q = torch.stack([_locations(group + delta, encoded.shape[-1], v) for v in views])
            p = model.masks(encoded, q).sigmoid()
            patches.append(torch.stack([_view(p[v], v, inverse=True) for v in views]).mean(0))
    regions = torch.cat(patches) if patches else center.new_empty((0, WINDOW, WINDOW))
    if not (torch.isfinite(center).all() and torch.isfinite(regions).all()):
        raise ValueError(f"{DISPLAY_NAME}: non-finite probabilities")
    return dict(smoothed=smoothed[0].cpu().numpy(), centers_by_view=prob[(slice(None),) + crop].cpu().numpy(),
                center_mean=center.cpu().numpy(), grid_yx=grid.cpu().numpy(), regions=regions.cpu().numpy())
