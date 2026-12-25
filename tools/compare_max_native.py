"""Compare a native Max --detect --cnn-diagnostics run with a standard-grid kit.

Only the C++ output is used to build the optional NPZs. No pickle input,
model, inference libraries, thresholding, reordering or tolerances.
"""
import argparse
import json
from pathlib import Path

import numpy as np


STAGES = ("smoothed", "centers_by_view", "center_mean", "grid_yx", "regions")


def read_native(folder):
    metadata = json.loads((folder / "detect.json").read_text(encoding="utf-8"))
    stat = json.loads((folder / "stat.json").read_text(encoding="utf-8"))
    if (metadata["detector"] != "neosoma-residual-cnn" or metadata["grid"] != "standard"
            or not metadata["cnn_diagnostics"] or metadata["found"] != len(stat)):
        raise ValueError("expected an intact Max --detect --cnn-diagnostics output")
    features = np.load(folder / "features.npy", allow_pickle=False)
    stages = {k: np.load(folder / f"{k}.npy", allow_pickle=False) for k in STAGES}
    y, x = metadata["Ly"], metadata["Lx"]
    indices = []
    for r in stat:
        yy, xx = np.asarray(r["ypix"]), np.asarray(r["xpix"])
        if (yy.shape != xx.shape or len(yy) != r["npix"] or np.any((yy < 0) | (yy >= y))
                or np.any((xx < 0) | (xx >= x))):
            raise ValueError("invalid native mask coordinates")
        indices.append(yy * x + xx)
    standard = dict(shape=np.array([y, x], np.int64), peaks=np.int64(metadata["cnn_peak_count"]),
                    before_nms=np.int64(metadata["before_nms"]),
                    centers=np.asarray([r["residual_center"] for r in stat], np.float32).reshape(-1, 2),
                    scores=np.array([r["residual_score"] for r in stat], np.float32),
                    offsets=np.cumsum([0, *map(len, indices)], dtype=np.int64),
                    pixels=np.concatenate(indices).astype(np.int32) if indices else np.empty(0, np.int32))
    return features, stages, standard


def compare(name, expected, actual):
    if actual.shape != expected.shape:
        print(f"{name} shapes {expected.shape} vs {actual.shape}")
        return False
    if not np.all(np.isfinite(actual)):
        raise ValueError(f"{name} contains a nonfinite value")
    delta = np.abs(expected.astype(np.float64) - actual)
    count = np.count_nonzero(delta)
    where = tuple(map(int, np.unravel_index(np.argmax(delta), delta.shape))) if count else ()
    print(f"{name} {actual.shape} different={count} max={np.max(delta, initial=0):.10g} at={where}")
    return not count and expected.dtype == actual.dtype


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--pack", action="store_true", help="create stages.npz and standard.npz for check.py")
    args = parser.parse_args()
    features, stages, standard = read_native(args.output)
    if args.pack:
        for key, data in (("stages", stages), ("standard", standard)):
            with (args.output / f"{key}.npz").open("xb") as stream:
                np.savez_compressed(stream, **data)
    expected = np.load(args.reference / "features.npy", allow_pickle=False)
    exact = compare("features", expected, features)
    if len(features) != 32 or features.shape != expected.shape:
        raise ValueError("expected 32 feature planes of the same shape")
    for i, (a, b) in enumerate(zip(expected, features)):
        exact &= compare(f"channel {i:2d}", a, b)
    for name, data in (("stages", stages), ("standard", standard)):
        with np.load(args.reference / f"{name}.npz", allow_pickle=False) as ref:
            if set(data) != set(ref.files):
                raise ValueError(f"incorrect {name} arrays")
            for key, values in data.items():
                exact &= compare(key, ref[key], values)
            if name == "standard" and ref["scores"].shape == data["scores"].shape:
                print("Score differences in saved order", data["scores"] - ref["scores"])
    return 0 if exact else 2


if __name__ == "__main__":
    raise SystemExit(main())
