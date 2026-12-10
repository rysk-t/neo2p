# neo2p: offline processing of two-photon calcium imaging recordings.
# Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

"""Compare two NeoSoma builds on a noiseless movie observed by an analog PMT.

The fixture directory contains truth.npy (nonnegative time, row, column),
roi_masks.npy (ROI, row, column) and valid.npy (one flag per frame).
With --waveforms, calcium.npy supplies latent calcium (ROI, frame).
Detected masks are applied to an independent PMT draw of the same scene.
Requires NumPy, SciPy and tifffile. Outputs go to a new directory.
"""

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.signal import lfilter

from compare_neosoma import masks, score


def soma_baseline_shift(fixture, masks, subtract):
    """Reconstruct the static footprint used by the heterogeneous-v1 scene generator."""
    settings = json.loads((fixture / "settings.json").read_text())
    if settings.get("schema") != "neo2p-detection-heterogeneous-v1" or settings.get("condition") != "heterogeneous":
        raise ValueError("--scene requires the original heterogeneous-v1 fixture")
    height, width = masks.shape[1:]
    y, x = np.mgrid[:height, :width]
    y, x = y / height, x / width
    hole = np.exp(-((x - .80)**2 / .035 + (y - .24)**2 / .065))
    light = np.clip((.55 + .65*y + .30*np.sin(2*np.pi*x)) * (1 - .95*hole), .055, 1.5)
    if not np.array_equal(light.astype(np.float32), np.load(fixture / "illumination.npy")):
        raise ValueError("Illumination does not match the heterogeneous-v1 generator")
    delta = np.zeros((height, width))
    if len(settings["cells"]) != len(masks):
        raise ValueError("Cell count does not match the ROI masks")
    for mask, cell in zip(masks, settings["cells"]):
        ys, xs = np.nonzero(mask)
        if not len(ys) or np.any(delta[mask]) or not np.array_equal(np.flatnonzero(mask), np.sort(cell["pixels"])):
            raise ValueError("Expected the disjoint, nonempty heterogeneous-v1 ROI masks")
        r2 = (ys - ys.mean())**2 + (xs - xs.mean())**2
        delta[mask] = subtract * ((.65 + .35*np.exp(-r2/8)) * (.50 + .50*light[mask]))
    return delta


def bin_truth(fixture, bin_size, scene="original"):
    truth = np.load(fixture / "truth.npy", mmap_mode="r")
    valid = np.load(fixture / "valid.npy").astype(bool)
    rois = np.load(fixture / "roi_masks.npy").astype(bool)
    if truth.ndim != 3 or valid.shape != (len(truth),) or rois.ndim != 3 or rois.shape[1:] != truth.shape[1:]:
        raise ValueError("Incompatible truth, ROI or frame-validity dimensions")
    shift = None if scene == "original" else soma_baseline_shift(fixture, rois, {"activity-only": 12, "dark-soma": 18}[scene])
    bins = len(truth) // bin_size
    if bins < 2:
        raise ValueError("At least two complete bins are required")
    sums = np.empty((bins, *truth.shape[1:]), np.float64)
    counts = valid[:bins * bin_size].reshape(bins, bin_size).sum(axis=1)
    for t in range(bins):
        window = slice(t * bin_size, (t + 1) * bin_size)
        frames = truth[window][valid[window]]
        if not np.isfinite(frames).all() or np.any(frames < 0):
            raise ValueError("Valid noiseless intensities must be finite and nonnegative")
        if shift is not None:
            frames = np.maximum(frames - shift, .05).astype(np.float32)
        sums[t] = frames.sum(axis=0, dtype=np.float64)
    background = ~rois.any(axis=0)
    if not background.any() or not counts.any():
        raise ValueError("Light calibration needs background pixels and valid frames")
    normalizer = float(np.median(sums.sum(axis=0)[background]) / counts.sum())
    if normalizer <= 0:
        raise ValueError("Median background fluorescence must be positive")
    return sums, counts, rois, normalizer


def pulse_charge(mean_count, excess, count_rng, gain_rng):
    electrons = count_rng.poisson(mean_count)
    if excess == 1:
        return electrons.astype(np.float64)
    # A single electron has mean charge 1 and variance F-1. Gamma charges
    # add at fixed scale, including exactly zero charge for zero electrons.
    return gain_rng.gamma(electrons / (excess - 1), excess - 1)


def scan_charge(charge, guard_charge, memory, scan_mode, initial_charge=None):
    """Filter each physical scan line, then restore the image coordinates."""
    warm = guard_charge.shape[1]
    line = np.concatenate((guard_charge, charge), axis=1)
    if scan_mode == "bidirectional":
        line[1::2, warm:] = charge[1::2, ::-1]
    elif scan_mode != "unidirectional":
        raise ValueError("Unknown scan mode")
    # y[j] = (1 - memory) * charge[j] + memory * y[j - 1].
    state = np.zeros((len(line), 1)) if initial_charge is None else memory * initial_charge[:, None]
    filtered, _ = lfilter([1 - memory], [1, -memory], line, axis=1, zi=state)
    image = filtered[:, warm:]
    if scan_mode == "bidirectional":
        image[1::2] = image[1::2, ::-1].copy()
    return image


def simulate(sums, counts, scale, excess, dark, read_sd, memory, seed, scan_mode="bidirectional"):
    # Separate streams keep counts and electronic noise paired across F and
    # bandwidth settings. Line warm-up samples never change interior counts.
    count_rng, gain_rng, read_rng, guard_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)
    ]
    result = np.full(sums.shape, np.nan, dtype=np.float32)
    for t, n in enumerate(counts):
        if n == 0:
            continue
        rate = sums[t] * scale + n * dark
        charge = pulse_charge(rate, excess, count_rng, gain_rng)
        if memory > 0:
            # Warm up each line with independent samples at its entry intensity.
            edge_rate = rate[:, 0].copy()
            if scan_mode == "bidirectional":
                edge_rate[1::2] = rate[1::2, -1]
            settling = math.ceil(math.log(1e-8) / math.log(memory))
            # At very long time constants, bound the simulated margin and
            # initialize its preceding state at the steady edge mean.
            warm = min(settling, max(rate.shape[1], 4096))
            guard = pulse_charge(np.broadcast_to(edge_rate[:, None], (len(rate), warm)), excess, guard_rng, guard_rng)
            charge = scan_charge(charge, guard, memory, scan_mode, edge_rate if warm < settling else None)
        # With this linear readout, filtering the sum of independent charges
        # gives the same distribution as filtering each frame before binning.
        # Independent analog samples add before averaging. Charge is in
        # mean single-photoelectron units, so a fixed ADC gain cancels.
        result[t] = charge / n + read_rng.normal(0, read_sd / np.sqrt(n), size=rate.shape)
    return result


def bin_calcium(fixture, bin_size, n_rois):
    calcium = np.load(fixture / "calcium.npy", mmap_mode="r")
    valid = np.load(fixture / "valid.npy").astype(bool)
    if calcium.shape != (n_rois, len(valid)):
        raise ValueError("Expected calcium.npy with one row per reference ROI and one column per frame")
    bins = len(valid) // bin_size
    values = np.full((n_rois, bins), np.nan)
    for t in range(bins):
        window = slice(t * bin_size, (t + 1) * bin_size)
        if valid[window].any():
            samples = calcium[:, window][:, valid[window]]
            if not np.isfinite(samples).all():
                raise ValueError("Calcium must be finite on valid frames")
            values[:, t] = samples.mean(axis=1, dtype=np.float64)
    return values


def correlation(source, trace):
    keep = np.isfinite(source) & np.isfinite(trace)
    if keep.sum() < 3:
        return None
    x, y = source[keep], trace[keep].astype(np.float64)
    x, y = x - x.mean(), y - y.mean()
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.clip(x @ y / norm, -1, 1)) if norm else None


def score_waveforms(exe, detection, movie, calcium, pairs, threads, binned_hz):
    if not pairs:
        return []
    output = detection / "waveforms"
    subprocess.run([str(exe), "--extract", str(detection / "stat.json"), str(movie), str(output),
                    "--threads", str(threads), "--fs", str(binned_hz)], check=True)
    fluorescence = np.load(output / "F.npy")
    neuropil = np.load(output / "Fneu.npy")
    if fluorescence.shape != neuropil.shape or fluorescence.shape[1] != calcium.shape[1]:
        raise ValueError("Incompatible extracted and reference trace shapes")
    corrected = fluorescence - 0.7 * neuropil
    return [dict(reference=i, prediction=j, r_f=correlation(calcium[i], fluorescence[j]),
                 r_corrected=correlation(calcium[i], corrected[j])) for i, j in pairs]


def summarize(rows, label):
    metrics = [r[label]["IoU0.5"] for r in rows]
    result = {k: float(np.mean([m[k] for m in metrics])) for k in metrics[0]}
    result["f1_range"] = [min(m["f1"] for m in metrics), max(m["f1"] for m in metrics)]
    if "waveforms" in rows[0][label]:
        records = [m for row in rows for m in row[label]["waveforms"]]
        summary = {"mask_matches": len(records)}
        for key in ("r_f", "r_corrected"):
            r = [m[key] for m in records if m[key] is not None]
            summary[key] = dict(scored=len(r), median=float(np.median(r)) if r else None,
                                mean_cells_ge_0p5=sum(v >= 0.5 for v in r) / len(rows))
        result["waveforms"] = summary
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixture", type=Path)
    p.add_argument("--scene", choices=["original", "activity-only", "dark-soma"], default="original",
                   help="derive another resting soma contrast from the original heterogeneous-v1 fixture")
    p.add_argument("--before", type=Path, required=True)
    p.add_argument("--after", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--light", type=float, nargs="+", default=[1, 0.3, 0.1, 0.03, 0.01])
    p.add_argument("--seeds", type=int, nargs="+", default=[8301, 8302, 8303, 8304, 8305])
    p.add_argument("--excess", type=float, default=1.2, help="single-electron second moment / squared mean")
    p.add_argument("--read-sd", type=float, default=0.2, help="electronic noise SD in equivalent photoelectrons per dwell")
    p.add_argument("--dark", type=float, default=1e-4, help="mean dark photoelectron equivalents per dwell")
    amplifier = p.add_mutually_exclusive_group()
    amplifier.add_argument("--line-memory", type=float, default=0,
                           help="fraction of the preceding filtered charge retained per X pixel (default: 0)")
    amplifier.add_argument("--amp-tau-px", type=float, help="amplifier time constant in pixel dwell times (0 disables)")
    p.add_argument("--scan-mode", choices=["bidirectional", "unidirectional"], default="bidirectional",
                   help="fast scan along X; odd rows run right to left in bidirectional mode")
    p.add_argument("--bin", type=int, default=30)
    p.add_argument("--diameter", type=float, default=8)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--after-dark-cores", action="store_true", help="enable --soma-dark-cores in the after build")
    p.add_argument("--waveforms", action="store_true", help="score native extracted traces against calcium.npy")
    p.add_argument("--raw-hz", type=float, default=30, help="acquisition rate before binning for --waveforms")
    args = p.parse_args()
    if args.amp_tau_px is not None:
        if not math.isfinite(args.amp_tau_px) or args.amp_tau_px < 0:
            p.error("--amp-tau-px must be finite and nonnegative")
        args.line_memory = math.exp(-1 / args.amp_tau_px) if args.amp_tau_px > 0 else 0
    numeric = [*args.light, args.excess, args.read_sd, args.dark, args.line_memory, args.diameter, args.raw_hz]
    if (not np.isfinite(numeric).all() or min(args.light) <= 0 or args.excess < 1 or args.read_sd < 0 or
            args.dark < 0 or not 0 <= args.line_memory < 1 or min(args.bin, args.threads, args.diameter, args.raw_hz) <= 0):
        p.error("Invalid simulation or detector parameters")
    if args.amp_tau_px is None:
        args.amp_tau_px = -1 / math.log(args.line_memory) if args.line_memory > 0 else 0.0
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0 or len(set(args.light)) != len(args.light):
        p.error("Use distinct nonnegative seeds and distinct light levels")
    executables = {"before": args.before.resolve(), "after": args.after.resolve()}
    hashes = {k: hashlib.sha256(path.read_bytes()).hexdigest() for k, path in executables.items()}
    sums, counts, rois, norm = bin_truth(args.fixture, args.bin, args.scene)
    h, w = sums.shape[1:]
    reference = masks((np.argwhere(r) for r in rois), h, w)
    calcium = bin_calcium(args.fixture, args.bin, len(rois)) if args.waveforms else None
    options = ["--detector", "neosoma", "--diameter", str(args.diameter), "--soma-threshold", "3.5",
               "--soma-tau-bins", "1", "--threads", str(args.threads)]
    build_options = {"before": options, "after": options + (["--soma-dark-cores"] if args.after_dark_cores else [])}
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(parameters={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  binary_sha256=hashes, numpy_version=np.__version__, options=options, build_options=build_options,
                  shape=list(sums.shape),
                  labels=len(rois), valid_frames_per_bin=counts.tolist(), median_background=norm, levels=[])
    with TemporaryDirectory(dir=args.out) as temp:
        movie = Path(temp) / "binned.npy"
        wave_movie = Path(temp) / "wave-test.npy"
        for light in args.light:
            runs = []
            for seed in args.seeds:
                noisy = simulate(sums, counts, light / norm, args.excess, args.dark, args.read_sd,
                                 args.line_memory, seed, args.scan_mode)
                np.save(movie, noisy)
                if args.waveforms:
                    # A separate seed namespace resamples only PMT noise; biology and neuropil are shared.
                    independent = simulate(sums, counts, light / norm, args.excess, args.dark, args.read_sd,
                                           args.line_memory, [seed, 0x504D54, 1], args.scan_mode)
                    np.save(wave_movie, independent)
                row = dict(seed=seed)
                for label, exe in executables.items():
                    dest = args.out / f"pe-{light:g}" / str(seed) / label
                    subprocess.run([str(exe), "--detect", str(movie), str(dest), *build_options[label]], check=True)
                    pred = json.loads((dest / "stat.json").read_text(encoding="utf-8"))
                    row[label] = score(reference, pred, h, w, include_pairs=args.waveforms)
                    if args.waveforms:
                        pairs = row[label]["IoU0.5"].pop("pairs")
                        row[label]["waveforms"] = score_waveforms(exe, dest, wave_movie, calcium, pairs,
                                                                args.threads, args.raw_hz / args.bin)
                runs.append(row)
            level = dict(background_pe=light, before=summarize(runs, "before"), after=summarize(runs, "after"), runs=runs)
            report["levels"].append(level)
            print(light, "mean F1", level["before"]["f1"], "->", level["after"]["f1"], flush=True)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
