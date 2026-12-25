"""The 16 projection and 16 local activity planes of neoSoma CNN 1.0 Max from one-second bins."""

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from ._residual import DISPLAY_NAME


CHANNELS = (
    "mean", "mean_local_6", "mean_local_12", "sd", "sd_local", "pnr", "skew",
    "corr_r1", "corr_r3", "corr_r6", "corr_r3_anisotropy", "corr_r6_anisotropy",
    "ref_similarity", "ref_min_similarity", "ref_vector_rms", "ref_direction_difference",
    "mean_local_sd", "mean_sharp", "log_peak", "log_min", "temporal_lag",
    "outer_slope", "outer_corr", "spatial_sd", "local_peak_5", "local_peak_11",
    "local_sd_5", "local_sd_11", "neighbor_corr_5", "neighbor_corr_11",
    "event_projection_5", "event_projection_11",
)


def _scale(value):
    lo, median, hi = np.quantile(value, (0.02, 0.5, 0.98))
    scaled = (value.astype(np.float64) - median) / max(0.001, (hi - lo) * 0.5)
    return scaled.clip(-4, 4).astype(np.float32)


def _residuals(bins, device):
    count, h, w = bins.shape
    res = torch.empty((count - 8, h, w), device=device, dtype=torch.float32)
    for i in range(4, count - 4, 32):
        j = min(i + 32, count - 4)
        before = torch.tensor(bins[i - 4:j - 4], device=device)
        after = torch.tensor(bins[i + 4:j + 4], device=device)
        chunk = torch.tensor(bins[i:j], device=device) - (before + after) * 0.5
        res[i - 4:j - 4] = chunk - chunk.mean((1, 2), keepdim=True)
    res -= res.mean(0)
    sd = res.square().mean(0).sqrt()
    floor = float(sd.median()) * 0.1 + 1e-4
    # Estimate noise separately so that rare transients do not normalize themselves away.
    noise = torch.zeros_like(sd)
    for i in range(1, len(res), 32):
        j = min(len(res), i + 32)
        noise += (res[i:j] - res[i - 1:j - 1]).square().sum(0)
    noise = (noise / (2 * (len(res) - 1))).sqrt().clamp_min(floor)
    pnr = (res.amax(0) / noise).clamp(0, 20)
    res /= sd.clamp_min(floor)
    res.clamp_(-5, 5)
    res -= res.mean(0)
    energy = res.square().mean(0).sqrt().clamp_min(1e-4)
    return res, sd, pnr, energy


def _shift(x, axis, distance):
    n = x.shape[axis]
    return x.index_select(axis, (torch.arange(n, device=x.device) + distance).clamp(0, n - 1))


def _correlations(res, energy):
    skew = torch.zeros_like(energy)
    corr = energy.new_zeros((3, 2, *energy.shape))
    for part in res.split(24):
        z = part / energy
        skew += z.pow(3).sum(0)
        for i, radius in enumerate((1, 3, 6)):
            for j, axis in enumerate((-1, -2)):
                # Each directed edge contributes to both endpoints, with replicated borders.
                edge = (z * _shift(z, axis, radius)).sum(0)
                corr[i, j] += (edge + _shift(edge, axis, -radius)) * 0.5
    corr /= len(res)
    return (skew / len(res), *corr.mean(1), (corr[1, 0] - corr[1, 1]).abs(), (corr[2, 0] - corr[2, 1]).abs())


_ANCHORS = [(y, x) for y in (-25, -12, 0, 12, 25) for x in (-25, -12, 0, 12, 25)
            if max(abs(y), abs(x)) == 25]


def _reference_maps(res, energy):
    """Compare each pixel's vector of correlations to distant anchors with its four neighbours."""
    count, h, w = res.shape
    traces = (res / (energy * np.sqrt(count))).permute(1, 2, 0).to(
        dtype=torch.float16, memory_format=torch.contiguous_format)
    tiles = []
    for phase in (0, 16):
        for top in range(-phase, h, 32):
            for left in range(-phase, w, 32):
                y, x = top + 16, left + 16
                anchors = [(y + dy, x + dx) for dy, dx in _ANCHORS if 0 <= y + dy < h and 0 <= x + dx < w]
                if len(anchors) >= 3:
                    tiles.append((top, left, anchors))

    output = energy.new_zeros((4, h, w))
    weight = torch.zeros_like(energy)
    device = res.device
    offset = torch.arange(-1, 33, device=device)  # one pixel of context around a 32 x 32 tile
    for start in range(0, len(tiles), 24):
        batch = tiles[start:start + 24]
        y = (torch.tensor([row for row, _, _ in batch], device=device)[:, None] + offset).clamp(0, h - 1)
        x = (torch.tensor([col for _, col, _ in batch], device=device)[:, None] + offset).clamp(0, w - 1)
        padded = [a + [a[0]] * (len(_ANCHORS) - len(a)) for _, _, a in batch]
        index = torch.tensor(padded, device=device)
        num = torch.tensor([len(a) for _, _, a in batch], device=device)[:, None, None]
        valid = torch.arange(len(_ANCHORS), device=device) < num[..., None]
        pixels = traces[y[:, :, None], x[:, None, :]].flatten(1, 2)
        refs = traces[index[..., 0], index[..., 1]]
        corr = torch.bmm(pixels, refs.transpose(1, 2)).float().reshape(-1, 34, 34, len(_ANCHORS))
        centered = (corr - (corr * valid).sum(-1, keepdim=True) / num[..., None]) * valid
        unit = centered / centered.square().sum(-1, keepdim=True).sqrt().clamp_min(0.02)
        mid = (slice(None), slice(1, -1), slice(1, -1))
        similarities, gaps = [], []
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            near = (slice(None), slice(1 + dy, 33 + dy), slice(1 + dx, 33 + dx))
            similarities.append((unit[mid] * unit[near]).sum(-1))
            gaps.append(((centered[mid] - centered[near]).square().sum(-1) / num).sqrt())
        s = torch.stack(similarities)
        maps = torch.stack((s.mean(0), s.amin(0), torch.stack(gaps).mean(0),
                            ((s[0] + s[1] - s[2] - s[3]) * 0.5).abs()), 1)
        for k, (top, left, _) in enumerate(batch):
            y0, y1 = max(top, 0), min(top + 32, h)
            x0, x1 = max(left, 0), min(left + 32, w)
            output[:, y0:y1, x0:x1] += maps[k, :, y0 - top:y1 - top, x0 - left:x1 - left]
            weight[y0:y1, x0:x1] += 1
    if (weight == 0).any():
        raise ValueError(f"{DISPLAY_NAME}: reference grid leaves uncovered pixels")
    return output / weight


def _brightness(bins):
    # Use the same origin for the two brightness paths. The signed movie
    # itself stays in the measured units for residuals and detrending.
    mean = bins.mean(0, dtype=np.float64).astype(np.float32)
    darkest = float(mean.min())
    offset = -darkest if darkest <= -1 else 0.0
    if offset:
        mean += offset
    return mean, offset


def _projections(bins, device, brightness):
    mean = np.log1p(brightness)
    res, sd, pnr, energy = _residuals(bins, device)
    smooth = ndimage.gaussian_filter(mean, 1.5)
    log_sd = np.log1p(sd.cpu().numpy())
    return (mean, smooth - ndimage.gaussian_filter(mean, 6), smooth - ndimage.gaussian_filter(mean, 12),
            log_sd, ndimage.gaussian_filter(log_sd, 1.5) - ndimage.gaussian_filter(log_sd, 6),
            pnr.cpu().numpy(), *torch.stack(_correlations(res, energy)).cpu().numpy(),
            *_reference_maps(res, energy).cpu().numpy())


def _scan_rows(x):
    """Float32 parallel prefix sums as in the PyTorch CUDA row scan.

    CPU cumsum can use wider accumulators. In the contrast planes a tiny change in
    E[x²] - E[x]² is magnified by the small local standard deviation.
    """
    width = x.shape[-1]
    rows = x.numel() // width
    # A 512-thread block is split along both axes, with two pixels per thread.
    order = min(9, max(4, (9 + (width - 1).bit_length() - (rows - 1).bit_length()) // 2))
    size = 2 << order
    values = F.pad(x, (0, -width % size))
    for i in range(0, width, size):
        if i:
            values[..., i] += values[..., i - 1]
        block = values[..., i:i + size]
        for level in range(order + 1):
            step = 1 << level
            pairs = block.unflatten(-1, (-1, 2 * step))
            pairs[..., step:] += pairs[..., step - 1:step]
    return values[..., :width]


def _prefix(x, axis):
    # On CUDA use the native scan for the image and time axes. The CPU path
    # keeps its float32 accumulation order for compatibility with earlier runs.
    if x.is_cuda:
        return x.cumsum(axis)
    if axis == -1:
        return _scan_rows(x)
    return torch.from_numpy(np.cumsum(x.numpy(), axis=axis, dtype=np.float32))


def _box(x, size):
    """Float32 separable means over the part of the window inside the image."""
    r = size // 2
    h, w = x.shape[-2:]
    y, xcoord = torch.arange(h, device=x.device), torch.arange(w, device=x.device)
    top, bottom = (y - r).clamp_min(0), (y + r + 1).clamp_max(h)
    left, right = (xcoord - r).clamp_min(0), (xcoord + r + 1).clamp_max(w)
    prefix = F.pad(_prefix(x, -1), (1, 0))
    rows = (prefix.index_select(-1, right) - prefix.index_select(-1, left)) / (right - left)
    prefix = F.pad(_prefix(rows, -2), (0, 0, 1, 0))
    return (prefix.index_select(-2, bottom) - prefix.index_select(-2, top)) / (bottom - top)[:, None]


def _neighbourhoods(movie):
    # Exclude the central 17 x 17 square from the background, and the pixel itself from local activity.
    for v in movie.split(32):
        outer = (_box(v, 31) * 961 - _box(v, 17) * 289) / 672
        d = v - outer
        yield v, outer, d, [(_box(d, n) * (n * n) - d) / (n * n - 1) for n in (5, 11)]


def _root(x):
    return x.clamp_min(1e-10).sqrt().clamp_min(x.median().sqrt() * 0.07 + 1e-6)


def _activity(bins, device="cpu", origin=None):
    t, h, w = bins.shape
    y = torch.tensor(np.asarray(bins), device=device, dtype=torch.float32)
    mean = y.mean(0)
    projection, offset = _brightness(bins) if origin is None else origin
    light = mean + offset if offset else mean
    # The float32 mean can round to -1 even for a valid projection mean.
    light = torch.where(light <= -1, torch.as_tensor(projection, device=device), light)
    log = torch.log1p(light)
    center = _box(log, 21)
    scale = (_box(log.square(), 21) - center.square()).clamp_min(0.0004).sqrt()
    maps = [(log - center) / scale, (log - _box(log, 5)) / scale,
            torch.log1p(y.amax(0) - mean), torch.log1p((mean - y.amin(0)).clamp_min(0))]
    # Remove changes over the whole image and the centered 13-bin trend.
    y -= mean
    y -= y.mean((-2, -1), keepdim=True)
    trend = F.pad(_prefix(y, 0), (0, 0, 0, 0, 1, 0))
    time = torch.arange(t, device=device)
    start, stop = (time - 6).clamp_min(0), (time + 7).clamp_max(t)
    # Indexing both ends of every interval at once would allocate two more full movies.
    for i in range(0, t, 32):
        chunk = slice(i, i + 32)
        lo, hi = start[chunk], stop[chunk]
        y[chunk] -= (trend[hi] - trend[lo]) / (hi - lo)[:, None, None]
    del trend
    sd = y.square().mean(0).clamp_min(1e-4).sqrt()
    sd.clamp_min_(sd.median() * 0.1 + 1e-4)
    maps.append((y[1:] * y[:-1]).mean(0) / sd.square())
    brightness = light.clamp_min(light.median() * 0.1 + 1.0)
    y /= brightness
    sd /= brightness
    agg = y.new_zeros((7, h, w))
    for v, outer, d, neighbours in _neighbourhoods(y):
        agg[0] += outer.square().sum(0)
        agg[1] += (outer * v).sum(0)
        agg[2] += d.square().sum(0)
        for j, a in enumerate(neighbours):
            agg[3 + j] += a.square().sum(0)
            agg[5 + j] += (a * d).sum(0)
    agg /= t
    bg, local, a5, a11 = map(_root, (agg[0], agg[2], agg[3], agg[4]))
    peaks = y.new_full((2, h, w), -100)
    num = torch.zeros_like(peaks)
    den = torch.zeros_like(peaks)
    for _, _, d, neighbours in _neighbourhoods(y):
        for j, (a, scale) in enumerate(zip(neighbours, (a5, a11))):
            peaks[j] = torch.maximum(peaks[j], a.amax(0))
            trigger = (a / scale - 1.5).clamp(0, 6)
            num[j] += (trigger * d / local).sum(0)
            den[j] += trigger.square().sum(0)
    maps.extend((agg[1] / bg.square(), agg[1] / (sd * bg), local.log(),
                 (peaks[0] / a5).clamp(0, 20), (peaks[1] / a11).clamp(0, 20),
                 a5.log(), a11.log(), agg[5] / (local * a5), agg[6] / (local * a11),
                 num[0] / (den[0] + 1).sqrt(), num[1] / (den[1] + 1).sqrt()))
    return torch.stack(maps).cpu().numpy()


def features(bins, device="cpu", *, return_offset=False):
    origin = _brightness(bins)
    planes = (*_projections(bins, device, origin[0]), *_activity(bins, device, origin))
    if len(planes) != len(CHANNELS) or not all(np.isfinite(a).all() for a in planes):
        raise ValueError(f"{DISPLAY_NAME}: invalid feature maps")
    scaled = np.stack([_scale(a) for a in planes])
    return (scaled, origin[1]) if return_offset else scaled
