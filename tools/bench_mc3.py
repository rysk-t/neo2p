"""Motion correction of neo2p, suite2p (GPU) and CaImAn on the same movie: time and accuracy (docs/benchmark.md).

    python tools/bench_mc3.py --tool neo2p|suite2p|caiman MOVIE WORK --fs FS [--neo2p EXE] [--caiman-procs N ...]

neo2p and suite2p: run in the suite2p 1.1.0 environment through tools/compare_mc_suite2p.py's own functions.
CaImAn: run in its own environment; caiman.motion_correction.MotionCorrect with OpenCV shifts and a multiprocessing
cluster, piecewise rigid with its patches set to the same grid as neo2p's and suite2p's blocks (128 px, ceil(1.5 L / 128)
per axis). Each run writes WORK/result.json: the times, the grid, and frame corr / residual px as compare_mc_suite2p.py
measures them (crop 30 px).
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_mc_suite2p as cmp  # noqa: E402


class FOrderMovie:
    """CaImAn's corrected movie (a memmap of (Ly*Lx, T) in Fortran order: each frame contiguous) as (T, Ly, Lx)."""

    def __init__(self, path, Ly, Lx, T):  # (as mmap_dims gives them)
        self.mm = np.memmap(path, dtype=np.float32, mode="r", shape=(Ly * Lx, T), order="F")
        self.shape = (T, Ly, Lx)
        self.Ly, self.Lx = Ly, Lx

    def __getitem__(self, k):
        if isinstance(k, slice):
            a, b, _ = k.indices(self.shape[0])
            return np.stack([self[i] for i in range(a, b)]) if b > a else np.zeros((0, self.Ly, self.Lx), np.float32)
        return np.asarray(self.mm[:, int(k)]).reshape(self.Ly, self.Lx, order="F")


class Series:
    """Several (T, Ly, Lx) parts as one movie, by frame or slice of frames (as compare_mc_suite2p.TiffSeries)."""

    def __init__(self, parts):
        self.parts = parts
        self.starts = np.cumsum([0] + [m.shape[0] for m in parts])
        self.shape = (int(self.starts[-1]),) + tuple(parts[0].shape[1:])

    def __getitem__(self, k):
        if isinstance(k, slice):
            a, b, _ = k.indices(self.shape[0])
            return np.stack([self[i] for i in range(a, b)]) if b > a else np.zeros((0,) + self.shape[1:], np.float32)
        k = int(k)
        j = int(np.searchsorted(self.starts, k, side="right")) - 1
        return self.parts[j][k - self.starts[j]]


def mmap_dims(path):
    """CaImAn's file name: ..._d1_<Ly>_d2_<Lx>_d3_1_order_F_frames_<T>.mmap -> (path, Ly, Lx, T)"""
    p = os.path.basename(path).split("_")
    return path, int(p[p.index("d1") + 1]), int(p[p.index("d2") + 1]), int(p[p.index("frames") + 1].split(".")[0])


def grid(L, B=128):
    return 1 if L == B else max(2, int(np.ceil(1.5 * L / B)))


def run_caiman(movie, work, a):
    import caiman as cm
    from caiman.motion_correction import MotionCorrect

    files = cmp.tiffs_in(movie)
    t0 = time.perf_counter()
    _, dview, n_proc = cm.cluster.setup_cluster(backend="multiprocessing", n_processes=a.caiman_procs, ignore_preexisting=True)
    t_cluster = time.perf_counter() - t0
    try:
        mc = MotionCorrect(files, dview=dview, max_shifts=(a.max_shift, a.max_shift), strides=(a.stride, a.stride),
                           overlaps=(a.overlap, a.overlap), max_deviation_rigid=a.max_dev, pw_rigid=True,
                           shifts_opencv=True, border_nan="copy", splits_rig=a.splits, splits_els=a.splits,
                           num_frames_split=a.frames_split)
        t1 = time.perf_counter()
        mc.motion_correct(save_movie=True)
        sec = time.perf_counter() - t1
    finally:
        cm.stop_server(dview=dview)
    out = mc.mmap_file if isinstance(mc.mmap_file, list) else [mc.mmap_file]
    res = {"seconds": sec, "cluster_seconds": t_cluster, "processes": n_proc, "mmap": out,
           "settings": {"max_shifts": a.max_shift, "strides": a.stride, "overlaps": a.overlap, "max_deviation_rigid": a.max_dev,
                        "splits": a.splits, "num_frames_split": a.frames_split, "shifts_opencv": True, "pw_rigid": True,
                        "use_cuda": False}}
    xs = np.asarray(mc.x_shifts_els)
    res["patches"] = list(xs.shape)
    return res, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", required=True, choices=("neo2p", "suite2p", "caiman"))
    ap.add_argument("movie")
    ap.add_argument("work")
    ap.add_argument("--fs", type=float, required=True)
    ap.add_argument("--neo2p")
    ap.add_argument("--caiman-procs", type=int, default=None)
    ap.add_argument("--max-shift", type=int, default=20)
    ap.add_argument("--max-dev", type=int, default=5)
    ap.add_argument("--stride", type=int, default=84)
    ap.add_argument("--overlap", type=int, default=44)
    ap.add_argument("--splits", type=int, default=56)
    ap.add_argument("--frames-split", type=int, default=80)
    ap.add_argument("--no-measures", action="store_true")
    ap.add_argument("--passes", type=int, default=1, help="neo2p's --mc-passes")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    crop = 30
    if a.tool == "neo2p":
        if a.passes > 1:  # compare_mc_suite2p.run_neo2p has no option for it: its command gets --mc-passes
            run = cmp.subprocess.run
            cmp.subprocess.run = lambda cmd, **kw: run(list(cmd) + ["--mc-passes", str(a.passes)], **kw)
        r = cmp.run_neo2p(a.neo2p, a.movie, os.path.join(a.work, "neo2p"), True, "neo2p", a.fs, 0)
        movie = np.memmap(r["bin"], dtype=np.int16, mode="r", shape=(r["nframes"], r["Ly"], r["Lx"]))
        res = {"seconds": r["seconds"], "run_txt_last": r.get("run_txt_last"), "T": r["nframes"],
               "grid": [grid(r["Ly"]), grid(r["Lx"])]}
        with open(os.path.join(a.work, "neo2p", "plane0", "ops.json"), encoding="utf-8") as f:
            ops = json.load(f)
        res["motion_file"] = ops.get("motion_file")
        res["passes"] = a.passes
        res["command"] = r.get("command", "") + ("" if a.passes == 1 else " --mc-passes %d" % a.passes)
    elif a.tool == "suite2p":
        r = cmp.run_suite2p(a.movie, os.path.join(a.work, "suite2p_run"), True, a.fs, "cuda")
        movie = np.memmap(r["bin"], dtype=np.int16, mode="r", shape=(r["nframes"], r["Ly"], r["Lx"]))
        ops = np.load(os.path.join(a.work, "suite2p_run", "suite2p", "plane0", "ops.npy"), allow_pickle=True).item()
        from suite2p.registration import nonrigid  # its block grid, as its registration makes it (not kept in ops)

        bs = tuple(ops["registration"]["block_size"])
        nb = nonrigid.make_blocks(r["Ly"], r["Lx"], block_size=bs)[2]
        res = {"seconds": r["seconds"], "timing": ops.get("plane_times"), "T": r["nframes"], "grid": [int(v) for v in nb],
               "block_size": list(bs)}
    else:
        res, out = run_caiman(a.movie, a.work, a)
        parts = [FOrderMovie(*mmap_dims(f)) for f in out]  # one per file (CaImAn corrects the files in turn)
        movie = Series(parts)
        res["T"] = movie.shape[0]
    if not a.no_measures:
        t0 = time.perf_counter()
        res.update(cmp.measures(movie, crop))
        res["measure_seconds"] = time.perf_counter() - t0
    with open(os.path.join(a.work, "result.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=str)
    print(json.dumps(res, default=str))


if __name__ == "__main__":
    sys.exit(main())
