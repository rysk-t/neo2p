# neo2p: offline processing of two-photon calcium imaging recordings.
# Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

"""Motion correction of neo2p and of suite2p on the same movie: time and accuracy .

    python tools/compare_mc_suite2p.py --synthetic WORK [--frames 2000] [--size 512] [--neo2p PATH/neo2p]
    python tools/compare_mc_suite2p.py MOVIE.tif WORK --fs 30 [--neo2p PATH/neo2p]

The movie is a TIFF of one plane and one channel, or a folder of such TIFFs (a recording split into files, read in name
order), which both programs read (a .dat recording: `neo2p --export REC MOVIE.tif` first). Run where suite2p is installed (its own Python environment; numpy and tifffile come with it).

What is run (each into WORK/<name>):
    neo2p            neo2p --run MOVIE WORK/neo2p --no-cells --data-bin --mc rigid|nonrigid      (neo2p's method)
    neo2p_s2p        the same with --mc-method suite2p                                            (neo2p's port of suite2p's)
    suite2p          suite2p's registration alone (no detection), unless --skip-suite2p
or, for a suite2p result made elsewhere: --suite2p-result DIR (its plane0 folder: ops.npy and data.bin) [--suite2p-seconds S].

What is compared, from each registered data.bin (and the movie as it is):
    seconds          wall-clock time of the whole command (neo2p: also its own "motion" and "the pass" times from run.txt;
                     suite2p: its ops' timing when there). suite2p's includes writing the binary from the TIFF.
    (crispness, the mean image's gradient norm, is no longer measured: it did not tell the
                     corrections apart)
    frame corr       the mean correlation of the frames (up to 2000, evenly spread) with the mean image: larger = better
    residual px      what is left: means of 20 frames phase-correlated with the mean image, the RMS of their shifts
    truth px         --synthetic only: the RMS difference between the rigid shifts measured and the shifts put in
                     (after the mean difference is taken off: each program's reference sits somewhere else). suite2p's
                     rigid shifts are whole pixels (its nonrigid block shifts are sub-pixel), so its value is about
                     0.4 px from the rounding alone
    vs suite2p px    the RMS difference between neo2p's rigid shifts and suite2p's (the same way)

The table is printed and written to WORK/compare.json. Run against suite2p 0.14.2 (macOS, 2026-11-28); the suite2p
call is 0.x's `run_s2p(ops=, db=)` or 1.x's `run_s2p(db=, settings=)` (run against 1.1.0 too); if your version differs,
run suite2p yourself and pass --suite2p-result.
"""

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np


def tiffs_in(movie):
    """The TIFFs of the movie: itself, or a folder's, in name order."""
    if os.path.isdir(movie):
        return sorted(os.path.join(movie, f) for f in os.listdir(movie) if f.lower().endswith((".tif", ".tiff")))
    return [movie]


class TiffPages:
    """A TIFF whose pages are not one block in the file (tifffile.memmap refuses it: a ScanImage TIFF with a header a
    page, a camera program's): its pages read one at a time."""

    def __init__(self, file):
        import tifffile

        # every IFD: tifffile's ScanImage shortcut (virtual frames) drops a non-BigTIFF ScanImage file's last page when
        # nothing follows it (PatchWarp's ScanImage 4 files, 500 pages read as 499)
        self.pages = tifffile.TiffFile(file, is_scanimage=False).pages
        self.shape = (len(self.pages),) + tuple(self.pages[0].shape)
        self.dtype = self.pages[0].dtype
        self.ndim = 3

    def __getitem__(self, k):
        return self.pages[int(k)].asarray()


def tiff_frames(file):
    """The file's frames, (T, Ly, Lx): a memmap when the file allows it, else read page by page."""
    import tifffile

    with tifffile.TiffFile(file, is_scanimage=False) as t:  # (see TiffPages)
        n = len(t.pages)
    try:
        m = tifffile.memmap(file, mode="r", is_scanimage=False)
    except ValueError:
        return TiffPages(file)
    m = m if m.ndim == 3 else m[None]
    if m.shape[0] != n:  # a memmap of fewer frames than the file's pages: read them all one by one instead
        return TiffPages(file)
    return m


class TiffSeries:
    """Several TIFFs as one (T, Ly, Lx) movie: indexing by a frame or a slice of frames, as measures() does."""

    def __init__(self, files):
        self.parts = [tiff_frames(f) for f in files]
        self.starts = np.cumsum([0] + [m.shape[0] for m in self.parts])
        self.shape = (int(self.starts[-1]),) + self.parts[0].shape[1:]
        self.dtype = self.parts[0].dtype

    def __getitem__(self, k):
        if isinstance(k, slice):
            a, b, _ = k.indices(self.shape[0])
            return np.concatenate([self[i][None] for i in range(a, b)]) if b > a else np.zeros((0,) + self.shape[1:], self.dtype)
        k = int(k)
        j = int(np.searchsorted(self.starts, k, side="right")) - 1
        return self.parts[j][k - self.starts[j]]


# ------------------------------------------------------------------ the synthetic movie
def synthetic(work, T, N, seed=0):
    """Blobs that blink, on a background, moved by a known drift and jitter (whole pixels and parts), with noise."""
    import tifffile

    rng = np.random.default_rng(seed)
    pad = 32
    M = N + 2 * pad
    yy, xx = np.mgrid[0:M, 0:M].astype(np.float32)
    n = max(30, (N * N) // 1500)
    cx, cy = rng.uniform(8, M - 8, n), rng.uniform(8, M - 8, n)
    r = rng.uniform(3.0, 5.5, n)
    amp = rng.uniform(150, 600, n)
    blobs = np.stack([np.exp(-((xx - cx[i]) ** 2 + (yy - cy[i]) ** 2) / (2 * r[i] ** 2)).astype(np.float32) for i in range(n)])
    base = 300 + 80 * np.sin(xx / 37.0) * np.cos(yy / 53.0)
    static = np.tensordot(amp * 0.4, blobs, axes=1)
    # the shifts: a slow drift, a jitter and a few jumps (px; x = columns, y = rows)
    t = np.arange(T)
    dx = 6 * np.sin(2 * np.pi * t / 900.0) + np.cumsum(rng.normal(0, 0.15, T)) * 0.3 + rng.normal(0, 0.6, T)
    dy = 4 * np.cos(2 * np.pi * t / 700.0) + rng.normal(0, 0.6, T)
    for k in rng.integers(0, T, 6):
        dx[k : k + 15] += rng.uniform(-8, 8)
        dy[k : k + 15] += rng.uniform(-8, 8)
    dx, dy = np.clip(dx, -25, 25), np.clip(dy, -25, 25)
    act = np.zeros((T, n), np.float32)
    for i in range(n):
        ev = rng.random(T) < 0.01
        k = np.exp(-np.arange(60) / 15.0)
        act[:, i] = np.convolve(ev.astype(np.float32), k)[:T]
    fy = np.fft.fftfreq(M)[:, None]
    fx = np.fft.fftfreq(M)[None, :]
    path = os.path.join(work, "synthetic.tif")
    with tifffile.TiffWriter(path, bigtiff=True) as tw:
        for f in range(T):
            img = base + static + np.tensordot(amp * act[f], blobs, axes=1)
            # moved by (dx, dy): the scene's content appears dx px to the right, dy px down
            F = np.fft.fft2(img) * np.exp(-2j * np.pi * (fx * dx[f] + fy * dy[f]))
            img = np.fft.ifft2(F).real[pad : pad + N, pad : pad + N]
            img = rng.poisson(np.maximum(img, 0) * 0.5) * 2.0 + rng.normal(0, 12, (N, N))
            tw.write(np.clip(img, 0, 32767).astype(np.uint16), contiguous=True)  # unsigned: neo2p does not read signed TIFFs
    np.save(os.path.join(work, "synthetic_truth.npy"), np.stack([dx, dy], 1))
    return path, np.stack([dx, dy], 1)


# ------------------------------------------------------------------ the runs
def run_neo2p(exe, movie, out, nonrigid, method, fs, threads):
    cmd = [exe, "--run", movie, out, "--fs", str(fs), "--no-cells", "--data-bin", "--mc", "nonrigid" if nonrigid else "rigid"]
    if method == "suite2p":
        cmd += ["--mc-method", "suite2p"]
    if threads:
        cmd += ["--threads", str(threads)]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True)
    sec = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError("neo2p failed (%d): %s\n%s" % (p.returncode, " ".join(cmd), p.stdout + p.stderr))
    res = {"seconds": sec, "command": " ".join(cmd)}
    try:
        with open(os.path.join(out, "run.txt"), encoding="utf-8") as f:
            res["run_txt_last"] = f.read().strip().splitlines()[-1]
    except OSError:
        pass
    with open(os.path.join(out, "plane0", "ops.json"), encoding="utf-8") as f:
        ops = json.load(f)
    res.update(bin=os.path.join(out, "plane0", "data.bin"), Ly=int(ops["Ly"]), Lx=int(ops["Lx"]), nframes=int(ops["nframes"]))
    res["shifts"] = read_neo2p_shifts(out, ops)
    return res


def read_neo2p_shifts(out, ops):
    """The shifts that produced this plane's movie, not an older root alias."""
    if "motion_file" in ops:
        mf = ops["motion_file"]
        if not mf:
            raise ValueError("neo2p result has no motion correction")
        mf = os.path.join(out, mf)
    else:  # old results, before ops recorded their motion file
        files = [x for x in os.listdir(out) if x.endswith("_motion.json")]
        if len(files) != 1:
            raise ValueError("Cannot identify one legacy motion file in " + str(out))
        mf = os.path.join(out, files[0])
    if mf.endswith(".f32"):
        mf = os.path.splitext(mf)[0] + ".json"
    with open(mf, encoding="utf-8") as f:
        table = json.load(f)
    path, channel = int(ops.get("path", 0)), int(ops.get("channel", 0))
    planes = [p for p in table["planes"] if p["plane"] == path and
              (p.get("lane", -1) < 0 or channel in p.get("channels", []))]
    n = int(ops["nframes"])
    if (table["t"] != n or table["z"] != 1 or len(planes) != 1 or
            len(planes[0]["frames"]) != n):
        raise ValueError("Motion table does not match the result's path/channel/frame count: " + mf)
    return np.array([[e[0], e[1]] if e else [np.nan, np.nan] for e in planes[0]["frames"]], np.float64)


def run_suite2p(movie, out, nonrigid, fs, device=None):
    """suite2p's registration alone. 0.x: run_s2p(ops=, db=); 1.x: run_s2p(db=, settings=), with torch: device is its
    torch_device (None: its own default, "cuda", which falls back to the CPU where there is no CUDA)."""
    import suite2p

    t0 = None
    if hasattr(suite2p, "default_settings"):  # 1.x
        settings = suite2p.default_settings()
        settings["fs"] = fs
        settings["run"].update(do_registration=1, do_regmetrics=False, do_detection=False, do_deconvolution=False)
        settings["registration"].update(nonrigid=bool(nonrigid), reg_tif=False)
        settings["io"].update(delete_bin=False, move_bin=False)
        if device:
            settings["torch_device"] = device
        db = suite2p.default_db()
        if os.path.isdir(movie):  # a folder: its TIFFs, in name order
            db.update(data_path=[os.path.abspath(movie)])
        else:
            db.update(data_path=[os.path.dirname(os.path.abspath(movie))], file_list=[os.path.basename(movie)])
        db.update(save_path0=out, fast_disk=out, nplanes=1, nchannels=1, keep_movie_raw=False)
        t0 = time.perf_counter()
        suite2p.run_s2p(db=db, settings=settings)
    else:
        ops = suite2p.default_ops()
        ops.update(nplanes=1, nchannels=1, fs=fs, do_registration=1, nonrigid=bool(nonrigid), roidetect=False,
                   spikedetect=False, neuropil_extract=False, keep_movie_raw=False, delete_bin=False, reg_tif=False,
                   do_regmetrics=False)  # (its own PC metrics after the registration: ~1/3 of the time, nothing neo2p does)
        db = {"data_path": [os.path.abspath(movie)]} if os.path.isdir(movie) else \
             {"data_path": [os.path.dirname(os.path.abspath(movie))], "tiff_list": [os.path.basename(movie)]}
        db.update(save_path0=out, fast_disk=out)
        t0 = time.perf_counter()
        suite2p.run_s2p(ops=ops, db=db)
    sec = time.perf_counter() - t0
    res = suite2p_result(os.path.join(out, "suite2p", "plane0"))
    res["seconds"] = sec
    return res


def suite2p_result(plane):
    ops = np.load(os.path.join(plane, "ops.npy"), allow_pickle=True).item()
    res = {"bin": os.path.join(plane, "data.bin"), "Ly": int(ops["Ly"]), "Lx": int(ops["Lx"]), "nframes": int(ops["nframes"])}
    if "xoff" in ops and "yoff" in ops:
        res["shifts"] = np.stack([np.asarray(ops["xoff"], np.float64), np.asarray(ops["yoff"], np.float64)], 1)
    if "timing" in ops:
        res["timing"] = {k: float(v) for k, v in dict(ops["timing"]).items() if np.isscalar(v)}
    return res


# ------------------------------------------------------------------ the measures
def taper(shape):
    """A Hann window over the image: without it the image's own edges, the same in every image, give a peak at 0."""
    return np.outer(np.hanning(shape[0]), np.hanning(shape[1])).astype(np.float32)


def phase_shift(a, ref_conj_fft, win):
    """The shift (dx, dy) of image a against the reference, by phase correlation, to parts of a pixel (parabola)."""
    F = np.fft.fft2((a - a.mean()) * win) * ref_conj_fft
    F /= np.abs(F) + 1e-6
    fy, fx = np.fft.fftfreq(a.shape[0])[:, None], np.fft.fftfreq(a.shape[1])[None, :]
    F *= np.exp(-(fx * fx + fy * fy) / (2 * 0.12**2))  # the noise above the cells' frequencies left out
    c = np.fft.ifft2(F).real
    H, W = c.shape
    y, x = np.unravel_index(np.argmax(c), c.shape)

    def sub(m, z, p):
        d = m - 2 * z + p
        return 0.0 if d == 0 else 0.5 * (m - p) / d

    sx = sub(c[y, (x - 1) % W], c[y, x], c[y, (x + 1) % W])
    sy = sub(c[(y - 1) % H, x], c[y, x], c[(y + 1) % H, x])
    x, y = (x - W if x > W // 2 else x), (y - H if y > H // 2 else y)
    return x + sx, y + sy


def measures(movie, crop=0, scale=1.0):
    """movie: (T, Ly, Lx) array-like (a memmap). scale: the factor back to the movie's values (crispness only)."""
    T = movie.shape[0]
    sl = (slice(crop, movie.shape[1] - crop), slice(crop, movie.shape[2] - crop)) if crop else (slice(None), slice(None))
    mean = np.zeros(movie[0][sl].shape, np.float64)
    for s in range(0, T, 500):
        mean += movie[s : s + 500].astype(np.float32)[(slice(None),) + sl].sum(0)
    mean /= T
    # (no crispness, the mean image's gradient norm was found not to tell the corrections apart)
    out = {}
    m0 = mean - mean.mean()
    idx = np.unique(np.linspace(0, T - 1, min(T, 2000)).astype(int))
    cs = []
    for i in idx:
        f = movie[i][sl].astype(np.float32)
        f = f - f.mean()
        cs.append(float((f * m0).sum() / (np.sqrt((f * f).sum() * (m0 * m0).sum()) + 1e-12)))
    out["frame_corr"] = float(np.mean(cs))
    win = taper(m0.shape)
    refc = np.conj(np.fft.fft2(m0 * win))
    sh = []
    for s in range(0, T - 19, 20):
        sh.append(phase_shift(movie[s : s + 20].astype(np.float32)[(slice(None),) + sl].mean(0), refc, win))
    sh = np.array(sh)
    out["residual_px"] = float(np.sqrt((sh**2).sum(1).mean())) if len(sh) else float("nan")
    return out


def shift_rms(a, b):
    """The RMS distance between two (T, 2) shift series, whatever each program's sign and order of x, y (the best of the
    eight), their mean difference taken off. Returns (rms, what was matched)."""
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    best = (np.inf, "")
    for swap in (False, True):
        for sx in (1, -1):
            for sy in (1, -1):
                c = (b[:, ::-1] if swap else b) * np.array([sx, sy])
                d = (a - c)[ok]
                d = d - d.mean(0)
                r = float(np.sqrt((d**2).sum(1).mean()))
                if r < best[0]:
                    best = (r, "%s%s x, %s y" % ("swapped, " if swap else "", "+" if sx > 0 else "-", "+" if sy > 0 else "-"))
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("movie", nargs="?", help="a TIFF of one plane, one channel (not with --synthetic)")
    ap.add_argument("work", help="the folder for the results")
    ap.add_argument("--synthetic", action="store_true", help="make a movie with known shifts in WORK")
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--fs", type=float, default=30.0)
    ap.add_argument("--neo2p", default="neo2p", help="the neo2p executable")
    ap.add_argument("--rigid", action="store_true", help="rigid alone (default: nonrigid)")
    ap.add_argument("--threads", type=int, default=0, help="neo2p's threads (default: its own choice)")
    ap.add_argument("--skip-suite2p", action="store_true")
    # (neo2p, suite2p GPU and suite2p CPU each run in turn, one at a time)
    ap.add_argument("--skip-neo2p", action="store_true",
                    help="suite2p alone (neo2p, suite2p GPU and suite2p CPU each run in turn, one at a time)")
    ap.add_argument("--suite2p-result", help="a suite2p plane0 folder made elsewhere (ops.npy, data.bin)")
    ap.add_argument("--suite2p-seconds", type=float, help="the time that run took")
    ap.add_argument("--suite2p-device", help="suite2p 1.x: its torch_device (cpu, mps, cuda; default: its own)")
    a = ap.parse_args()
    if a.synthetic and a.movie and not a.work:
        ap.error("--synthetic takes WORK alone")
    os.makedirs(a.work, exist_ok=True)
    truth = None
    if a.synthetic:
        movie, truth = synthetic(a.work, a.frames, a.size)
    else:
        if not a.movie:
            ap.error("MOVIE.tif or --synthetic")
        movie = a.movie
    nonrigid = not a.rigid
    runs = {}
    for name, method in (() if a.skip_neo2p else (("neo2p", "neo2p"), ("neo2p_s2p", "suite2p"))):
        print("running", name, "...", flush=True)
        runs[name] = run_neo2p(a.neo2p, movie, os.path.join(a.work, name), nonrigid, method, a.fs, a.threads)
    if a.suite2p_result:
        runs["suite2p"] = suite2p_result(a.suite2p_result)
        if a.suite2p_seconds:
            runs["suite2p"]["seconds"] = a.suite2p_seconds
    elif not a.skip_suite2p:
        print("running suite2p ...", flush=True)
        runs["suite2p"] = run_suite2p(movie, os.path.join(a.work, "suite2p_run"), nonrigid, a.fs, a.suite2p_device)

    files = tiffs_in(movie)
    raw = TiffSeries(files) if files and files[0].lower().endswith((".tif", ".tiff")) else None
    rows = {}
    crop = 30  # the edges the shifts bring in and out are left out of the measures
    if raw is not None:
        # The movie's own measures are the same every run: kept beside WORK (raw_measures.json, keyed by the files, their
        # sizes and the crop) and taken from there by the next run (42 GB read again for each step)
        cache = os.path.join(os.path.dirname(os.path.abspath(a.work)), "raw_measures.json")
        key = json.dumps({"files": [os.path.abspath(f) for f in files], "bytes": [os.path.getsize(f) for f in files],
                          "crop": crop}, sort_keys=True)
        kept = {}
        try:
            with open(cache, encoding="utf-8") as f:
                kept = json.load(f)
        except (OSError, ValueError):
            pass
        if key in kept:
            rows["raw (not corrected)"] = kept[key]
        else:
            rows["raw (not corrected)"] = measures(raw, crop)
            kept[key] = rows["raw (not corrected)"]
            with open(cache, "w", encoding="utf-8") as f:
                json.dump(kept, f, indent=1)
    for name, r in runs.items():
        mm = np.memmap(r["bin"], dtype=np.int16, mode="r", shape=(r["nframes"], r["Ly"], r["Lx"]))
        # suite2p's uint16 / int32 movie halved (crispness on the movie's scale; see the top)
        halved = name == "suite2p" and raw is not None and raw.dtype in (np.uint16, np.int32)
        m = measures(mm, crop, 2.0 if halved else 1.0)
        m["seconds"] = r.get("seconds")
        if truth is not None and "shifts" in r:
            m["truth_px"], m["truth_match"] = shift_rms(truth, r["shifts"])
        if name != "suite2p" and "suite2p" in runs and "shifts" in r and "shifts" in runs["suite2p"]:
            m["vs_suite2p_px"], _ = shift_rms(runs["suite2p"]["shifts"], r["shifts"])
        for k in ("run_txt_last", "timing", "command"):
            if k in r:
                m[k] = r[k]
        rows[name] = m

    def cell(v, fmt):
        return (fmt % v) if isinstance(v, (int, float)) and v is not None and np.isfinite(v) else "-"

    print("\n%-22s %9s %11s %12s %9s %14s" % ("", "seconds", "frame corr", "residual px", "truth px", "vs suite2p px"))
    for name, m in rows.items():
        print("%-22s %9s %11s %12s %9s %14s" % (name, cell(m.get("seconds"), "%.1f"),
              cell(m["frame_corr"], "%.4f"), cell(m["residual_px"], "%.3f"), cell(m.get("truth_px"), "%.3f"), cell(m.get("vs_suite2p_px"), "%.3f")))
    for name, m in rows.items():
        if "run_txt_last" in m:
            print("%s: %s" % (name, m["run_txt_last"]))
        if "timing" in m:
            print("%s timing: %s" % (name, m["timing"]))
    with open(os.path.join(a.work, "compare.json"), "w", encoding="utf-8") as f:
        json.dump({"movie": movie, "nonrigid": nonrigid, "rows": rows}, f, indent=1)
    print("\nwritten:", os.path.join(a.work, "compare.json"))


if __name__ == "__main__":
    sys.exit(main())
