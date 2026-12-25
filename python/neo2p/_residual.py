"""neoSoma CNN 1.0 Max detection on one-second bins. No weights or optional imports at package startup."""

import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .results import _io, stat_to_json


DISPLAY_NAME = "neoSoma CNN 1.0 Max"
MASK_CUT = 0.50
MIN_AREA = 14
NMS = 0.42


def _pair(value, name):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) or i < 0 for i in value)):
        raise ValueError(f"{DISPLAY_NAME}: {name} needs two nonnegative integers")
    return tuple(map(int, value))


def _input(binned, image, crop):
    if isinstance(binned, (str, os.PathLike)):
        bins = np.load(_io(binned), mmap_mode="r", allow_pickle=False)
        if isinstance(bins, np.lib.npyio.NpzFile):
            bins.close()
            raise ValueError(f"{DISPLAY_NAME}: expected a single .npy movie")
    else:
        bins = np.asarray(binned)
    if bins.ndim != 3 or bins.shape[0] < 32 or min(bins.shape[1:]) < 96 or bins.dtype != np.float32:
        raise ValueError(f"{DISPLAY_NAME}: expected float32 one-second bins of shape (time, height, width), "
                         "at least (32, 96, 96)")
    _, h, w = bins.shape
    y0, x0 = (0, 0) if crop is None else _pair(crop, "crop")
    shape = (y0 + h, x0 + w) if image is None else _pair(image, "image")
    if y0 + h > shape[0] or x0 + w > shape[1]:
        raise ValueError(f"{DISPLAY_NAME}: crop lies outside image")
    if any(not np.isfinite(frame).all() for frame in bins):
        raise ValueError(f"{DISPLAY_NAME}: non-finite bins")
    return np.ascontiguousarray(bins), shape, (y0, x0)


def _overlaps(pixels, other, threshold):
    both = len(pixels & other)
    return both > threshold * (len(pixels) + len(other) - both)


def _decode(stages, crop):
    """Greedy mask IoU suppression in score order, keeping row/column order on ties."""
    h, w = stages["smoothed"].shape[-2:]
    window = stages["regions"].shape[-1]
    offset = window // 2 - 1
    grid = stages["grid_yx"]
    scores = stages["center_mean"][tuple(grid.T)]
    counts = np.zeros((h, w), np.int32)
    cells = []
    buckets = {}
    before = 0
    for i in np.argsort(-scores, kind="stable"):
        origin = 2 * grid[i]
        region = stages["regions"][i]
        py, px = np.nonzero(region >= MASK_CUT)
        y, x = py + origin[0] - offset, px + origin[1] - offset
        valid = (y >= 0) & (y < h) & (x >= 0) & (x < w)
        y, x = y[valid], x[valid]
        if len(y) < MIN_AREA:
            continue
        before += 1
        # Only centres less than a mask window apart can share pixels.
        by, bx = origin // window
        pixels = set((y * w + x).tolist())
        if any(_overlaps(pixels, other, NMS)
               for row in range(by - 1, by + 2) for col in range(bx - 1, bx + 2)
               for other in buckets.get((row, col), ())):
            continue
        buckets.setdefault((by, bx), []).append(pixels)
        counts[y, x] += 1
        center = origin + 0.5
        nearest = np.argmin((y - center[0]) ** 2 + (x - center[1]) ** 2)
        lam = region[py[valid], px[valid]]
        # med is an actual mask pixel. Keep the network's half-pixel centre separately.
        # cnn_score is reserved for the neoSoma CNN 1.0 Light trace classifier.
        cells.append(dict(ypix=y + crop[0], xpix=x + crop[1], lam=lam / lam.sum(),
                          med=[int(y[nearest]) + crop[0], int(x[nearest]) + crop[1]],
                          npix=len(y), npix_soma=len(y), soma_crop=np.ones(len(y), bool),
                          residual_center=(center + crop).tolist(), residual_score=float(scores[i])))
    for cell in cells:
        cell["overlap"] = counts[cell["ypix"] - crop[0], cell["xpix"] - crop[1]] > 1
    return np.array(cells, dtype=object), before


def _packed(stat, shape, peaks, before):
    """Portable, pickle-free representation of the returned, full-image masks for comparison."""
    pixels = [cell["ypix"] * shape[1] + cell["xpix"] for cell in stat]
    dtype = np.int32 if shape[0] * shape[1] <= 2**31 else np.int64
    return dict(shape=np.asarray(shape, dtype=np.int64), peaks=peaks, before_nms=before,
                centers=np.asarray([r["residual_center"] for r in stat], dtype=np.float32).reshape(-1, 2),
                scores=np.asarray([r["residual_score"] for r in stat], dtype=np.float32),
                offsets=np.cumsum([0, *map(len, pixels)], dtype=np.int64),
                pixels=np.concatenate(pixels).astype(dtype, copy=False) if pixels else np.empty(0, dtype=dtype))


def _check_outputs(out, binned, weights, diagnostics):
    """Check all generated filenames before replacing any of the previous results."""
    files = ["stat.json", "stat.npy", "detect.json", "run.txt"]
    if diagnostics:
        files.extend(("features.npy", "stages.npz", "standard.npz"))
    inputs = [Path(_io(weights))]
    if isinstance(binned, (str, os.PathLike)):
        inputs.append(Path(_io(binned)))
    for name in files:
        dest = Path(_io(Path(out) / name))
        if dest.is_symlink() or (dest.exists() and not dest.is_file()):
            raise ValueError(f"{DISPLAY_NAME}: output must be an ordinary file: {name}")
        if dest.exists() and any(p.exists() and dest.samefile(p) for p in inputs):
            raise ValueError(f"{DISPLAY_NAME}: output would overwrite an input: {name}")


def _save(out, stat, metadata, log, diagnostics):
    folder = Path(_io(out))
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder, prefix=".neo2p-") as tmp:
        tmp = Path(tmp)
        (tmp / "stat.json").write_text(stat_to_json(stat) + "\n", encoding="utf-8")
        np.save(tmp / "stat.npy", stat)
        (tmp / "detect.json").write_text(json.dumps(metadata, allow_nan=False) + "\n", encoding="utf-8")
        (tmp / "run.txt").write_text(log + "\n", encoding="utf-8")
        if diagnostics is not None:
            features, stages = diagnostics
            np.save(tmp / "features.npy", features, allow_pickle=False)
            np.savez_compressed(tmp / "stages.npz", **stages)
            packed = _packed(stat, (metadata["Ly"], metadata["Lx"]), metadata["cnn_peak_count"],
                             metadata["before_nms"])
            np.savez_compressed(tmp / "standard.npz", **packed)
        for path in tmp.iterdir():
            path.replace(folder / path.name)


def detect(binned, out, *, detector, cnn_weights=None, image=None, crop=None, cnn_device=None,
           threads=None, verbose=False, cnn_diagnostics=False, cnn_match_diameter=False, **unsupported):
    name = f"{DISPLAY_NAME} ({detector})"
    if not isinstance(cnn_match_diameter, bool):
        raise TypeError("cnn_match_diameter must be a bool")
    # Without matching the diameter would change nothing here, and is refused as before.
    diameter = unsupported.pop("diameter", 12) if cnn_match_diameter else None
    if not cnn_weights:
        raise ValueError(f"{name} requires cnn_weights pointing to an external state dict")
    if cnn_device not in (None, "cpu", "cuda"):
        raise ValueError(f"{name} needs cnn_device='cpu' or 'cuda'")
    device = cnn_device or "cpu"
    if unsupported:
        raise KeyError(f"{name} does not support {', '.join(unsupported)}")
    if not isinstance(cnn_diagnostics, bool):
        raise TypeError("cnn_diagnostics must be a bool")
    if cnn_diagnostics and out is None:
        raise ValueError("cnn_diagnostics requires out")
    if threads is not None and (not isinstance(threads, int) or isinstance(threads, bool) or threads < 0):
        raise ValueError("threads must be a nonnegative integer")
    if out is not None:
        _check_outputs(out, binned, cnn_weights, cnn_diagnostics)
    bins, shape, crop = _input(binned, image, crop)
    native = bins.shape[1:]
    try:
        import scipy
        import torch
    except ImportError as exc:
        raise ImportError(f"{name} requires PyTorch and SciPy (install neo2p[residual-cnn])") from exc
    if tuple(map(int, torch.__version__.split(".")[:2])) < (2, 6):
        raise ImportError(f"{name} requires PyTorch 2.6 or later")
    if device == "cuda":
        if torch.version.cuda is None or not torch.cuda.is_available():
            raise RuntimeError(f"{name}: cnn_device='cuda' requires CUDA-enabled PyTorch and an available GPU")
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError(f"{name}: the selected CUDA device needs native bfloat16 support")
    from . import _residual_cnn as cnn
    from ._residual_features import CHANNELS, features
    from . import _residual_match as matching

    match = matching.plan(diameter, native, len(bins)) if cnn_match_diameter else None
    matched = match is not None and not match["bypass"]
    original = torch.get_num_threads()
    try:
        if threads:
            torch.set_num_threads(threads)
        # Keep feature reductions out of the caller's autocast context. The network
        # sets its own precision, without changing global matmul or cuDNN policies.
        with torch.inference_mode(), torch.autocast(device, enabled=False):
            with torch.device("cpu"):
                model, digest = cnn.load_model(_io(cnn_weights))
            model.to(device)
            planes, brightness_offset = features(matching.resample(bins, match["grid"], device) if matched else bins,
                                                 device=device, return_offset=True)
            stages = cnn.predict(model, planes)
    except (MemoryError, RuntimeError) as exc:
        # torch.OutOfMemoryError (CUDA) is a RuntimeError, as is a failed allocation on the CPU.
        if not matched or not (isinstance(exc, (MemoryError, torch.OutOfMemoryError)) or "DefaultCPUAllocator" in str(exc)):
            raise
        raise MemoryError(f"{name}: not enough memory for {len(bins)} bins resampled to {match['grid'][0]} x "
                          f"{match['grid'][1]} px. cnn_backend='native' does not hold the resampled bins") from exc
    finally:
        if threads:
            torch.set_num_threads(original)
    stat, before = matching.decode(stages, native, crop) if matched else _decode(stages, crop)
    peaks = len(stages["grid_yx"])
    log = (f"{DISPLAY_NAME}, {device.upper()} ({detector}), {len(bins)} bins, {peaks} peaks, "
           f"{before} before suppression, {len(stat)} ROIs")
    if matched:
        log += (f", input matched to the diameter x{match['factor']:.4g}{' (limited)' if match['clamped'] else ''}, "
                f"{match['grid'][0]} x {match['grid'][1]} px")
    elif match:
        log += ", diameter matching bypassed (|factor - 1| < 0.05)"
    if brightness_offset:
        log += f", brightness offset +{brightness_offset}"
    if out is not None:
        _, h, w = bins.shape
        metadata = dict(detector=detector, cnn_model="residual-64x8-v1", cnn_weights_sha256=digest,
                        cnn_device=device, cnn_backend=f"torch-{device}-bfloat16", threads=threads or original,
                        versions=dict(torch=torch.__version__, scipy=scipy.__version__, numpy=np.__version__),
                        cnn_input="one-second-projections-activity-v1", channels=CHANNELS, nbinned=len(bins),
                        Ly=shape[0], Lx=shape[1], crop=[crop[0], crop[0] + h, crop[1], crop[1] + w],
                        grid="standard", stride=2, views=cnn.VIEWS, smoothing=[0.125, 0.75, 0.125],
                        padding="replicate", pad=cnn.PAD, peak=cnn.PEAK, threshold=cnn.CENTER_CUT,
                        window=cnn.WINDOW, mask_cut=MASK_CUT, min_area=MIN_AREA, nms=NMS,
                        lam="normalized_region_probability",
                        cnn_peak_count=peaks, before_nms=before, found=len(stat), cnn_diagnostics=cnn_diagnostics)
        if brightness_offset:
            metadata["cnn_brightness_offset"] = brightness_offset
        if match:
            # stride, window, peak and min_area are on the grid, the masks and centres on the native image.
            metadata.update(cnn_match_diameter=True, cnn_match=match)
        if device == "cuda":
            metadata["cuda"] = dict(index=torch.cuda.current_device(), name=torch.cuda.get_device_name(),
                                    capability=torch.cuda.get_device_capability(), runtime=torch.version.cuda,
                                    cudnn=torch.backends.cudnn.version(), benchmark=torch.backends.cudnn.benchmark,
                                    matmul_precision=torch.get_float32_matmul_precision())
        _save(out, stat, metadata, log, (planes, stages) if cnn_diagnostics else None)
    if verbose:
        print(log)
    return stat
