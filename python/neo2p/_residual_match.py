"""Matching the diameter for the torch backend of neoSoma CNN 1.0 Max (cnn_match_diameter=True).

The one-second bins are resampled so that the given diameter becomes 12 px, before the 32 planes, and the probabilities
of each candidate are read back at the native pixel centres. The same rules and arithmetic as src/cnn/residual_match.cpp.
Unlike the native backend, the resampled movie is held as a whole, up to MAX_BYTES.
"""

import math

import numpy as np
import torch

from ._residual import DISPLAY_NAME, MASK_CUT, MIN_AREA, NMS, _overlaps


REFERENCE = 12.0  # px, the reference diameter: the product default, not a measured size of the training cells
LOW, HIGH = 0.5, 3.0
BYPASS = 0.05  # |factor - 1| below it: the native image, as with the option off
MIN_SIDE = 96
MAX_BYTES = 2 << 30  # of the resampled bins. The planes need about three times as much again.
CHUNK = 32  # bins resampled at a time


def plan(diameter, native, bins):
    """The factor and the grid, as cnn_match in detect.json. Raises before anything is allocated."""
    if isinstance(diameter, bool) or not isinstance(diameter, (int, float, np.integer, np.floating)) or not 0 < diameter <= 200:
        raise ValueError(f"{DISPLAY_NAME}: cnn_match_diameter needs a diameter in px, above 0 and at most 200")
    # The native detector takes sqrt(dy * dx).
    diameter = math.sqrt(float(diameter) * float(diameter))
    requested = REFERENCE / diameter if diameter else math.inf
    if not math.isfinite(requested):
        raise ValueError(f"{DISPLAY_NAME}: the diameter gives no finite factor to match")
    bypass = abs(requested - 1) < BYPASS
    factor = 1.0 if bypass else min(max(requested, LOW), HIGH)
    grid = tuple(int(math.floor(n * factor + 0.5)) for n in native)
    fy, fx = grid[0] / native[0], grid[1] / native[1]
    if not bypass:
        text = f"{DISPLAY_NAME}: {native[0]} x {native[1]} px, resampled to match a diameter of {diameter:g} px, "
        if min(grid) < MIN_SIDE:
            raise ValueError(f"{text}becomes {grid[0]} x {grid[1]} px, less than the {MIN_SIDE} x {MIN_SIDE} px needed. "
                             "Turn cnn_match_diameter off, or use a larger area")
        size = 4 * bins * grid[0] * grid[1]
        if size > MAX_BYTES:
            raise ValueError(f"{text}takes {size / 2**30:.2f} GiB for {bins} bins. The torch backend holds the resampled bins "
                             f"as a whole, up to {MAX_BYTES / 2**30:g} GiB. Use cnn_backend='native', which does not")
    return dict(diameter_px=diameter, reference_px=REFERENCE, factor_requested=requested, factor=factor, limits=[LOW, HIGH],
                clamped=not bypass and factor != requested, bypass=bypass, bypass_tolerance=BYPASS, native=list(native),
                grid=list(grid),
                resampling="none" if bypass else "one-second bins before the 32 planes, antialiased bilinear",
                mask="none" if bypass else "bilinear at native pixel centres, zero outside the region",
                min_area_native=MIN_AREA if bypass else max(4, math.floor(MIN_AREA / (fy * fx) + 0.5)))


def _taps(size, out):
    """Half-pixel centres, a triangle widened by the reduction, edge pixels repeated. Weights sum to one."""
    ratio = size / out
    stretch = max(1.0, ratio)
    centre = (np.arange(out) + 0.5) * ratio - 0.5
    first = np.floor(centre - stretch).astype(np.int64) + 1
    index = first[:, None] + np.arange(math.ceil(2 * stretch) + 1)
    weight = np.clip(1 - np.abs((index - centre[:, None]) / stretch), 0, None)
    # In order: the sum of np.sum depends on its blocks.
    total = np.cumsum(weight, 1)[:, -1:]
    return index.clip(0, size - 1), (weight / total).astype(np.float32)


def resample(bins, grid, device="cpu"):
    """Every bin on the grid, float32: along x first, the taps added in order."""
    _, h, w = bins.shape
    iy, wy = (torch.as_tensor(a, device=device) for a in _taps(h, grid[0]))
    ix, wx = (torch.as_tensor(a, device=device) for a in _taps(w, grid[1]))
    out = np.empty((len(bins), *grid), np.float32)
    for i in range(0, len(bins), CHUNK):
        part = torch.tensor(bins[i:i + CHUNK], device=device)
        across = part.new_zeros((*part.shape[:2], grid[1]))
        for k in range(ix.shape[1]):
            across += part[..., ix[:, k]] * wx[:, k]
        down = part.new_zeros((len(part), *grid))
        for k in range(iy.shape[1]):
            down += across[:, iy[:, k]] * wy[:, k, None]
        out[i:i + CHUNK] = down.cpu().numpy()
    return out


def _axis(size, factor, origin, window):
    """Native pixels whose centre is within one grid pixel of the region: index, first of the two samples plus one, fraction."""
    pixel = np.arange(size)
    at = (pixel + 0.5) * factor - 0.5 - origin
    below = np.floor(at)
    keep = (below >= -1) & (below < window)
    return pixel[keep], below[keep].astype(np.int64) + 1, (at - below)[keep]


def decode(stages, native, crop):
    """_decode for candidates on another grid: threshold, minimum area, centres and suppression in native pixels."""
    grid = stages["smoothed"].shape[-2:]
    factor = [g / n for g, n in zip(grid, native)]
    least = max(4, math.floor(MIN_AREA / (factor[0] * factor[1]) + 0.5))
    window = stages["regions"].shape[-1]
    offset = window // 2 - 1
    peaks = stages["grid_yx"]
    scores = stages["center_mean"][tuple(peaks.T)]
    counts = np.zeros(native, np.int32)
    cells, kept = [], []
    before = 0
    for i in np.argsort(-scores, kind="stable"):
        py, px = (int(v) for v in peaks[i])
        rows, ty, vy = _axis(native[0], factor[0], 2 * py - offset, window)
        cols, tx, vx = _axis(native[1], factor[1], 2 * px - offset, window)
        region = np.pad(stages["regions"][i].astype(np.float64), 1)
        vy = vy[:, None]
        z = ((1 - vy) * ((1 - vx) * region[np.ix_(ty, tx)] + vx * region[np.ix_(ty, tx + 1)])
             + vy * ((1 - vx) * region[np.ix_(ty + 1, tx)] + vx * region[np.ix_(ty + 1, tx + 1)]))
        a, b = np.nonzero(z >= MASK_CUT)
        if len(a) < least:
            continue
        before += 1
        y, x = rows[a], cols[b]
        pixels = set((y * native[1] + x).tolist())
        box = (y[0], y[-1], x.min(), x.max())
        if any(box[0] <= o[1] and o[0] <= box[1] and box[2] <= o[3] and o[2] <= box[3] and _overlaps(pixels, other, NMS)
               for o, other in kept):
            continue
        kept.append((box, pixels))
        counts[y, x] += 1
        # In the outer half of the first pixel, below zero, when the factor is above two.
        center = np.array([(2 * py + 1) / factor[0] - 0.5, (2 * px + 1) / factor[1] - 0.5])
        nearest = np.argmin((y - center[0]) ** 2 + (x - center[1]) ** 2)
        lam = z[a, b].astype(np.float32)
        cells.append(dict(ypix=y + crop[0], xpix=x + crop[1], lam=lam / lam.sum(),
                          med=[int(y[nearest]) + crop[0], int(x[nearest]) + crop[1]],
                          npix=len(y), npix_soma=len(y), soma_crop=np.ones(len(y), bool),
                          residual_center=(center + crop).tolist(), residual_score=float(scores[i])))
    for cell in cells:
        cell["overlap"] = counts[cell["ypix"] - crop[0], cell["xpix"] - crop[1]] > 1
    return np.array(cells, dtype=object), before
