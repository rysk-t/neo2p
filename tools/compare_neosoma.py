# neo2p: offline processing of two-photon calcium imaging recordings.
# Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

"""Compare two CPU NeoSoma builds on downloaded Neurofinder training archives.

    python tools/compare_neosoma.py --before OLD/neo2p --after NEW/neo2p --out RESULTS neurofinder.00.00.zip

Requires NumPy, SciPy and tifffile. The output directory must be new. Each
archive is read one frame at a time, averaging non-overlapping groups of
round(rate-hz) frames. Both executables receive the same float32 binned movie.
The report includes one-to-one mask matches and matches by unweighted centroid.
"""

import argparse
import io
import json
import re
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import tifffile
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist


def prepare(archive_path, dest):
    with ZipFile(archive_path) as archive:
        names = archive.namelist()
        infos = [s for s in names if re.fullmatch(r"(?:[^/]+/)*neurofinder\.\d+\.\d+/info\.json", s)]
        if len(infos) != 1:
            raise ValueError(f"Expected one Neurofinder dataset in {archive_path}")
        prefix = infos[0].rsplit("/", 1)[0]
        meta = json.loads(archive.read(infos[0]))
        labels = json.loads(archive.read(f"{prefix}/regions/regions.json"))
        pattern = re.compile(re.escape(prefix) + r"/images/[^/]+\.tiff?$", re.IGNORECASE)
        images = sorted(name for name in names if pattern.fullmatch(name))
        rate = float(meta["rate-hz"])
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError(f"Invalid frame rate in {archive_path}")
        step = max(1, round(rate))
        bins = len(images) // step
        if bins < 2:
            raise ValueError(f"Fewer than two complete time bins in {archive_path}")
        folder = dest / prefix.rsplit("/", 1)[-1]
        folder.mkdir()
        movie = folder / "binned.npy"
        for t, name in enumerate(images[:bins * step]):
            frame = tifffile.imread(io.BytesIO(archive.read(name)))
            if t == 0:
                if frame.ndim != 2:
                    raise ValueError(f"Expected a single grayscale frame in {name}")
                height, width = frame.shape
                accumulator = np.zeros((height, width), dtype=np.float32)
                output = np.lib.format.open_memmap(movie, mode="w+", dtype="<f4", shape=(bins, height, width))
            if frame.shape != (height, width):
                raise ValueError(f"Inconsistent frame dimensions in {name}")
            accumulator += frame
            if (t + 1) % step == 0:
                output[t // step] = accumulator / step
                accumulator.fill(0)
        output.flush()
        del output
    return folder, movie, labels, dict(height=height, width=width, frames=len(images), rate_hz=rate,
                                       bin_size=step, bins=bins, omitted_tail=len(images) % step)


def masks(coordinates, height, width):
    """Sparse binary ROI by pixel matrix, together with unweighted centroids."""
    pixels, offsets, centers = [], [0], []
    for points in coordinates:
        pts = np.asarray(points)
        if pts.ndim != 2 or pts.shape[1] != 2 or not len(pts) or not np.issubdtype(pts.dtype, np.integer):
            raise ValueError("Expected nonempty integer (row, column) pixel coordinates")
        flat = np.unique(np.ravel_multi_index(pts.T, (height, width)))
        centers.append([np.mean(flat // width), np.mean(flat % width)])
        pixels.extend(flat)
        offsets.append(len(pixels))
    matrix = csr_matrix((np.ones(len(pixels), np.int32), pixels, offsets), shape=(len(centers), height * width))
    return matrix, np.asarray(centers).reshape(-1, 2)


def match(valid, quality, include_pairs=False):
    n_ref, n_det = valid.shape
    # One additional eligible pair outweighs the total possible difference
    # in quality across the assignment. Ineligible pairs may be left unmatched.
    reward = valid * (min(valid.shape) + 1.0 + quality)
    i, j = linear_sum_assignment(reward, maximize=True)
    tp = int(valid[i, j].sum())
    empty = int(n_ref == 0 and n_det == 0)
    result = dict(tp=tp, fp=n_det - tp, fn=n_ref - tp, precision=tp / n_det if n_det else empty,
                  recall=tp / n_ref if n_ref else empty, f1=2 * tp / (n_ref + n_det) if n_ref + n_det else 1.0)
    if include_pairs:
        result["pairs"] = np.column_stack((i, j))[valid[i, j]].tolist()
    return result


def score(reference, predictions, height, width, include_pairs=False):
    ref, ref_centers = reference
    det, det_centers = masks((np.column_stack((r["ypix"], r["xpix"])) for r in predictions), height, width)
    intersection = (ref @ det.T).toarray()
    union = ref.getnnz(axis=1)[:, None] + det.getnnz(axis=1) - intersection
    iou = intersection / union
    distance = cdist(ref_centers, det_centers)
    return {"labels": ref.shape[0], "predictions": det.shape[0], "IoU0.5": match(iou >= 0.5, iou, include_pairs),
            "IoU0.3": match(iou >= 0.3, iou), "center5px": match(distance <= 5, 1 / (1 + distance))}


def split_trace_qc(movie, reference, predictions, pairs, radius, occupied):
    """Compare disjoint pixels of matched masks on the same recording, using disjoint local backgrounds."""
    bins = np.load(movie, mmap_mode="r")
    frames, height, width = bins.shape
    flat = bins.reshape(frames, -1)
    ref, centers = reference
    def select(pixels, parity):
        return (pixels // width + pixels % width) % 2 == parity

    def trace(pixels, weights):
        values = flat[:, pixels]
        finite = np.isfinite(values)
        num = np.where(finite, values, 0) @ weights
        den = finite @ weights
        return np.divide(num, den, out=np.full(frames, np.nan), where=den > 0)

    def residual_reduction(roi, background, target):
        # Fit on one contiguous half and predict the other in both directions.
        valid = np.isfinite(roi) & np.isfinite(background) & np.isfinite(target)
        first_half = np.arange(frames) < frames // 2
        design = np.column_stack((np.ones(frames), background, roi))
        errors = np.zeros(2)
        for half in (first_half, ~first_half):
            train, test = valid & half, valid & ~half
            if min(train.sum(), test.sum()) < 4:
                return None
            for j, cols in enumerate((2, 3)):
                weights = np.linalg.lstsq(design[train, :cols], target[train], rcond=None)[0]
                diff = target[test] - design[test, :cols] @ weights
                errors[j] += diff @ diff
        return float(1 - errors[1] / errors[0]) if errors[0] > 0 else None

    rows = []
    for source, detected in pairs:
        roi = predictions[detected]
        p = np.asarray(roi["ypix"]) * width + np.asarray(roi["xpix"])
        keep = select(p, 0)
        q = ref.indices[ref.indptr[source]:ref.indptr[source + 1]]
        q = q[select(q, 1)]
        y, x = centers[source]
        extent = int(np.ceil(2.5 * radius))
        yy, xx = np.mgrid[max(0, int(y) - extent):min(height, int(y) + extent + 2),
                          max(0, int(x) - extent):min(width, int(x) + extent + 2)]
        dist = np.hypot(yy - y, xx - x)
        annulus = (yy * width + xx)[(dist >= 1.25 * radius) & (dist <= 2.5 * radius)]
        annulus = annulus[~occupied[annulus]]
        even, odd = annulus[select(annulus, 0)], annulus[select(annulus, 1)]
        if min(keep.sum(), len(q)) < 3 or min(len(even), len(odd)) < 8:
            continue
        detected_trace = trace(p[keep], np.asarray(roi["lam"])[keep])
        reference_trace = trace(q, np.ones(len(q)))
        background = trace(even, np.ones(len(even)))
        a = detected_trace - 0.7 * background
        b = reference_trace - 0.7 * trace(odd, np.ones(len(odd)))
        valid = np.isfinite(a) & np.isfinite(b)
        if valid.sum() >= 3 and np.std(a[valid]) > 0 and np.std(b[valid]) > 0:
            rows.append(dict(reference=source, prediction=detected, r=float(np.corrcoef(a[valid], b[valid])[0, 1]),
                             residual_reduction=residual_reduction(detected_trace, background, reference_trace)))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("archives", nargs="+", type=Path, help="training ZIPs with regions/regions.json")
    p.add_argument("--before", required=True, type=Path)
    p.add_argument("--after", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path, help="new output directory")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--after-dark-cores", action="store_true", help="include dark anatomical cores in the after run")
    p.add_argument("--split-traces", action="store_true", help="compare matched ROI traces using disjoint checkerboard pixels")
    args = p.parse_args()
    if args.threads < 1:
        p.error("--threads must be positive")
    for source in [args.before, args.after, *args.archives]:
        if not source.is_file():
            p.error(f"Missing input file: {source}")
    args.out.mkdir(parents=True, exist_ok=False)
    options = ["--detector", "neosoma", "--diameter", "12", "--soma-threshold", "3.5",
               "--soma-tau-bins", "1", "--threads", str(args.threads)]
    after_options = options + (["--soma-dark-cores"] if args.after_dark_cores else [])
    summary = dict(before=str(args.before.resolve()), after=str(args.after.resolve()), options=options,
                   after_options=after_options, datasets={})
    for archive_path in args.archives:
        folder, movie, labels, info = prepare(archive_path, args.out)
        reference = masks((r["coordinates"] for r in labels), info["height"], info["width"])
        result = dict(archive=str(archive_path.resolve()), **info)
        trace_inputs = {}
        for label, exe, flags in [("before", args.before, options), ("after", args.after, after_options)]:
            out = folder / label
            subprocess.run([str(exe.resolve()), "--detect", str(movie), str(out), *flags], check=True)
            predictions = json.loads((out / "stat.json").read_text(encoding="utf-8"))
            result[label] = score(reference, predictions, info["height"], info["width"], include_pairs=args.split_traces)
            if args.split_traces:
                trace_inputs[label] = predictions, result[label]["IoU0.5"].pop("pairs")
            print(folder.name, label, json.dumps(result[label]), flush=True)
        if trace_inputs:
            occupied = np.asarray(reference[0].getnnz(axis=0) > 0).ravel()
            for predictions, _ in trace_inputs.values():
                for roi in predictions:
                    occupied[np.asarray(roi["ypix"]) * info["width"] + np.asarray(roi["xpix"])] = True
            for label, (predictions, pairs) in trace_inputs.items():
                result[label]["split_traces"] = split_trace_qc(movie, reference, predictions, pairs, 6, occupied)
        summary["datasets"][folder.name] = result
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
