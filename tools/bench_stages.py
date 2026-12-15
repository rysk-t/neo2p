#!/usr/bin/env python3
# neo2p: offline processing of two-photon calcium imaging recordings.
# Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
# Reproduces the calls of suite2p 1.1 (https://github.com/MouseLand/suite2p), Copyright (C) 2023 Howard Hughes Medical Institute, Authored by Carsen Stringer and Marius Pachitariu; GPL-3.0: pipeline_s2p.py (its extraction and deconvolution steps, in suite2p_extract below).
"""The stages of a run, neo2p and suite2p 1.x on its GPU (docs/benchmark.md, "The stages of a run").

1. The whole run, once each (a reference): `neo2p --run` (the motion measured, no data.bin) and suite2p's whole pipeline
   (its TIFFs converted to its binary, registration, detection, extraction, classification, deconvolution; registration
   metrics off, as neo2p has no such step). The settings are the same for both and given explicitly (SETTINGS below),
   suite2p's limit of ROIs raised to neo2p's 20000. suite2p's data.bin is kept for 3.
2. The ROIs neo2p's classifier took as cells, written for both: cells.json (neo2p's --rois: xpix / ypix) and
   cells_stat.npy (suite2p's stat: neo2p's, lam 1 as neo2p gives a --rois ROI, the overlaps found again).
3. Extraction and deconvolution of those ROIs, ROUNDS times, neo2p then suite2p in each round:
   neo2p `--run --mc file --rois cells.json` (it reads the recording again and corrects it with 1's motion table) and
   suite2p's pipeline steps on 1's data.bin (suite2p_extract), each step's input read once just before it (the file
   cache warm for both). The times are neo2p's ops.json mask_trace_s and
   dcnv_s, suite2p's plane_times extraction and deconvolution.

Every step's results go to WORK/stages.json; a step already there is not run again.

  python tools/bench_stages.py FOLDER WORK --fs 7.65 --neo2p PATH/neo2p.exe --classifier PATH/neo2p_classifier.json

run in the Python environment where suite2p 1.x and torch with CUDA are installed. --classifier is neo2p's json made
from suite2p's own classifier (tools/suite2p_classifier.py); suite2p uses its builtin one.
"""
import argparse, glob, json, os, subprocess, sys, time

import numpy as np

# The settings given to both (neo2p's option, suite2p's setting, the value). neo2p's other defaults are the same as
# suite2p's (spatial_hp_detect 25, max_overlap 0.75, the neuropil 2 px / 350 px / 0.7, the maximin baseline 10 / 60 s);
# they are checked in neo2p's ops.json after the run.
TAU, NBINS, DIAMETER, THRESHOLD, SPATIAL_SCALE, HIGH_PASS, BLOCK, MAX_ROIS = 1.0, 5000, 12, 1.0, 0, 100, 128, 20000


def neo2p_settings(fs, classifier):
    return ["--detector", "suite2p", "--fs", str(fs), "--tau", str(TAU), "--nbins", str(NBINS), "--diameter", str(DIAMETER), "--threshold",
            str(THRESHOLD), "--spatial-scale", str(SPATIAL_SCALE), "--high-pass", str(HIGH_PASS), "--mc-block", str(BLOCK),
            "--classifier", classifier]


def suite2p_settings(fs):
    import suite2p
    s = suite2p.default_settings()
    s.update(fs=fs, tau=TAU, diameter=[float(DIAMETER), float(DIAMETER)], torch_device="cuda")
    s["run"].update(do_registration=1, do_regmetrics=False, do_detection=True, do_deconvolution=True)
    s["io"].update(delete_bin=False, move_bin=False)
    s["registration"].update(nonrigid=True, block_size=(BLOCK, BLOCK), reg_tif=False)
    s["detection"].update(algorithm="sparsery", nbins=NBINS, highpass_time=HIGH_PASS, threshold_scaling=THRESHOLD,
                          max_overlap=0.75)
    sp = s["detection"]["sparsery_settings"]
    assert "max_ROIs" in sp  # (one level up it is ignored)
    sp.update(max_ROIs=MAX_ROIS, spatial_scale=SPATIAL_SCALE, highpass_neuropil=25)
    s["extraction"].update(neuropil_coefficient=0.7, inner_neuropil_radius=2, min_neuropil_pixels=350, snr_threshold=0.)
    s["dcnv_preprocess"].update(baseline="maximin", sig_baseline=10.0, win_baseline=60.0)
    s["classification"].update(classifier_path=None, use_builtin_classifier=True)
    return s


def load(work):
    try:
        with open(os.path.join(work, "stages.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save(work, res):
    p = os.path.join(work, "stages.json")
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    os.replace(p + ".tmp", p)


def log(work, text):
    line = "%s %s" % (time.strftime("%Y-%m-%dT%H:%M:%S"), text)
    print(line, flush=True)
    with open(os.path.join(work, "progress.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def tiffs(folder):
    return sorted(glob.glob(os.path.join(folder, "*.tif")) + glob.glob(os.path.join(folder, "*.tiff")))


def warm(paths):
    """Read the files once (the file cache warm)."""
    t0, n = time.perf_counter(), 0
    for p in paths:
        with open(p, "rb") as f:
            while True:
                b = f.read(64 << 20)
                if not b:
                    break
                n += len(b)
    return {"bytes": n, "seconds": time.perf_counter() - t0}


def neo2p_run(exe, folder, out, args):
    cmd = [exe, "--run", folder, out] + args
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    sec = time.perf_counter() - t0
    with open(out + ".log", "w", encoding="utf-8") as f:
        f.write(p.stdout + p.stderr)
    if p.returncode:
        raise RuntimeError("neo2p exit %d: %s" % (p.returncode, out + ".log"))
    with open(os.path.join(out, "plane0", "ops.json"), encoding="utf-8") as f:
        ops = json.load(f)
    keys = ("read_s", "pass_s", "detect_s", "extract_s", "mask_trace_s", "dcnv_s", "rois", "cells", "spatscale_pix",
            "scale_votes", "detection_limit_reached", "motion_file", "inner_neuropil_radius", "min_neuropil_pixels",
            "neucoeff", "spatial_hp_detect", "max_overlap", "max_rois", "baseline", "sig_baseline", "win_baseline",
            "lam_percentile", "classifier", "nbinned", "bin")
    r = {k: ops.get(k) for k in keys}
    r.update(seconds=sec, command=cmd, motion=ops.get("motion"), detect=ops.get("detect"))
    with open(os.path.join(out, "run.txt"), encoding="utf-8", errors="replace") as f:
        r["run_txt_last"] = [l.rstrip() for l in f if "alternating-row" not in l][-12:]
    return r


def suite2p_whole(folder, out, fs):
    import suite2p
    s = suite2p_settings(fs)
    db = suite2p.default_db()
    db.update(data_path=[os.path.abspath(folder)], save_path0=out, fast_disk=out, nplanes=1, nchannels=1,
              keep_movie_raw=False)
    t0 = time.perf_counter()
    suite2p.run_s2p(db=db, settings=s)
    sec = time.perf_counter() - t0
    plane = os.path.join(out, "suite2p", "plane0")
    ops = np.load(os.path.join(plane, "ops.npy"), allow_pickle=True).item()
    pt = {k: float(v) for k, v in ops["plane_times"].items()}
    iscell = np.load(os.path.join(plane, "iscell.npy"))
    det = np.load(os.path.join(plane, "detect_outputs.npy"), allow_pickle=True).item()
    steps = sum(v for k, v in pt.items() if k != "total_plane_runtime")
    return {"seconds": sec, "plane_times": pt, "binary_s": sec - steps, "rois": int(len(iscell)),
            "cells": int((iscell[:, 0] > 0.5).sum()), "spatscale_pix": int(det.get("spatscale_pix", -1)),
            "plane": plane, "settings": {k: (v if not isinstance(v, (tuple, np.ndarray)) else list(v)) for k, v in
                                         s["detection"]["sparsery_settings"].items()}}


def write_cells(neo_plane, work):
    """neo2p's cells, as neo2p's --rois json and as suite2p's stat."""
    from suite2p.detection import assign_overlaps
    stat = np.load(os.path.join(neo_plane, "stat.npy"), allow_pickle=True)
    iscell = np.load(os.path.join(neo_plane, "iscell.npy"))
    keep = np.flatnonzero(iscell[:, 0] > 0.5)
    with open(os.path.join(neo_plane, "ops.json"), encoding="utf-8") as f:
        ops = json.load(f)
    Ly, Lx = int(ops["Ly"]), int(ops["Lx"])
    rois, s2 = [], []
    for i in keep:
        s = dict(stat[i])
        y, x = np.asarray(s["ypix"], int), np.asarray(s["xpix"], int)
        rois.append({"plane": 0, "xpix": x.tolist(), "ypix": y.tolist()})
        s.update(ypix=y, xpix=x, lam=np.ones(len(y), np.float32), npix=len(y))
        s2.append(s)
    with open(os.path.join(work, "cells.json"), "w", encoding="utf-8") as f:
        json.dump({"rois": rois}, f)
    s2 = assign_overlaps(np.array(s2, dtype=object), Ly, Lx)
    np.save(os.path.join(work, "cells_stat.npy"), s2, allow_pickle=True)
    return {"cells": int(len(keep)), "rois": int(len(stat)), "Ly": Ly, "Lx": Lx}


def suite2p_extract(plane, cells_stat, out, fs):
    """suite2p's extraction, deconvolution and classification of the ROIs given, on the whole run's data.bin: the calls
    and the timers of suite2p/pipeline_s2p.py's pipeline (1.1.0, its EXTRACTION, SPIKE DECONVOLUTION and ROI
    CLASSIFICATION; snr_threshold 0: one extraction). run_plane(stat=...) itself cannot be used: in 1.1.0 it ends in an
    error when the ROIs are given (detect_outputs and redcell not set)."""
    import torch
    from scipy.stats import skew
    from suite2p import extraction, classification
    from suite2p.io import BinaryFile
    s = suite2p_settings(fs)
    ex = s["extraction"]
    db = np.load(os.path.join(plane, "db.npy"), allow_pickle=True).item()
    os.makedirs(out, exist_ok=True)
    stat = np.load(cells_stat, allow_pickle=True)
    device = torch.device(s["torch_device"])
    pt = {}
    t0 = time.perf_counter()
    with BinaryFile(Ly=db["Ly"], Lx=db["Lx"], filename=db["reg_file"], n_frames=db["nframes"]) as f_reg:
        t11 = time.time()
        F, Fneu, _, _ = extraction.extraction_wrapper(stat, f_reg, f_reg_chan2=None, settings=ex, device=device)
        dF = F.copy() - ex["neuropil_coefficient"] * Fneu
        snr = 1 - 0.5 * np.diff(dF, axis=1).var(axis=1) / dF.var(axis=1)
        sk, sd = skew(dF, axis=1), np.std(dF, axis=1)
        for k, st in enumerate(stat):
            st["snr"], st["skew"], st["std"] = snr[k], sk[k], sd[k]
        np.save(os.path.join(out, "stat.npy"), stat)
        pt["extraction"] = time.time() - t11
        t11 = time.time()
        dF = F.copy() - ex["neuropil_coefficient"] * Fneu
        dF = extraction.preprocess(F=dF, fs=s["fs"], batch_size=ex["batch_size"], device=device, **s["dcnv_preprocess"])
        spks = extraction.oasis(F=dF, batch_size=ex["batch_size"], tau=s["tau"], fs=s["fs"])
        pt["deconvolution"] = time.time() - t11
    for name, v in (("F", F), ("Fneu", Fneu), ("spks", spks)):
        np.save(os.path.join(out, name + ".npy"), v)
    t11 = time.time()
    iscell = classification.classify(stat=stat, classfile=classification.builtin_classfile)
    np.save(os.path.join(out, "iscell.npy"), iscell)
    pt["classification"] = time.time() - t11
    return {"seconds": time.perf_counter() - t0, "plane_times": pt, "rois": int(len(stat)),
            "cells": int((iscell[:, 0] > 0.5).sum())}


def child(argv):
    """A suite2p step in its own process (python bench_stages.py --child STEP ARGS... RESULT.json)."""
    step, rest, res_file = argv[0], argv[1:-1], argv[-1]
    if step == "whole":
        r = suite2p_whole(rest[0], rest[1], float(rest[2]))
    elif step == "extract":
        r = suite2p_extract(rest[0], rest[1], rest[2], float(rest[3]))
    elif step == "cells":
        r = write_cells(rest[0], rest[1])
    else:
        raise SystemExit("unknown step " + step)
    with open(res_file, "w", encoding="utf-8") as f:
        json.dump(r, f, indent=1)


def run_child(work, name, args):
    res_file = os.path.join(work, name + ".result.json")
    t0 = time.perf_counter()
    with open(os.path.join(work, name + ".log"), "w", encoding="utf-8") as f:
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--child"] + args + [res_file], stdout=f,
                           stderr=subprocess.STDOUT)
    if p.returncode:
        raise RuntimeError("%s: exit %d (%s)" % (name, p.returncode, os.path.join(work, name + ".log")))
    with open(res_file, encoding="utf-8") as f:
        r = json.load(f)
    r["process_seconds"] = time.perf_counter() - t0
    return r


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        return child(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="the recording's TIFFs")
    ap.add_argument("work", help="the folder for the results")
    ap.add_argument("--fs", type=float, required=True)
    ap.add_argument("--neo2p", required=True, help="the neo2p executable")
    ap.add_argument("--classifier", required=True, help="neo2p's classifier json (from suite2p's classifier.npy)")
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    work = os.path.abspath(a.work)
    os.makedirs(work, exist_ok=True)
    res = load(work)
    res.setdefault("folder", os.path.abspath(a.folder))
    res.setdefault("fs", a.fs)
    neo_args = neo2p_settings(a.fs, a.classifier)
    import suite2p
    res["versions"] = {"neo2p": subprocess.run([a.neo2p, "--version"], capture_output=True, text=True).stdout.strip(),
                       "suite2p": getattr(suite2p, "version", None) or suite2p_settings(a.fs).get("version")}
    log(work, "start: %s" % json.dumps(res["versions"]))

    if "warm" not in res:
        res["warm"] = warm(tiffs(a.folder))
        save(work, res)
        log(work, "warm: %.0f GB in %.1f s" % (res["warm"]["bytes"] / 1e9, res["warm"]["seconds"]))

    if "whole_neo2p" not in res:
        res["whole_neo2p"] = neo2p_run(a.neo2p, a.folder, os.path.join(work, "whole_neo2p"), neo_args)
        save(work, res)
        log(work, "whole neo2p: %.1f s, %s ROIs, %s cells" % (res["whole_neo2p"]["seconds"], res["whole_neo2p"]["rois"],
                                                              res["whole_neo2p"]["cells"]))
    if "whole_suite2p" not in res:
        res["warm_suite2p_whole"] = warm(tiffs(a.folder))  # the TIFFs read again (neo2p's run between)
        res["whole_suite2p"] = run_child(work, "whole_suite2p", ["whole", a.folder, os.path.join(work, "whole_suite2p"),
                                                                 str(a.fs)])
        save(work, res)
        w = res["whole_suite2p"]
        log(work, "whole suite2p: %.1f s, %d ROIs, %d cells, %s" % (w["seconds"], w["rois"], w["cells"], w["plane_times"]))

    if "cells" not in res:
        res["cells"] = run_child(work, "cells", ["cells", os.path.join(work, "whole_neo2p", "plane0"), work])
        save(work, res)
        log(work, "cells: %d of %d ROIs" % (res["cells"]["cells"], res["cells"]["rois"]))

    motion = res["whole_neo2p"]["motion_file"]
    if not os.path.isabs(motion):
        motion = os.path.join(work, "whole_neo2p", motion)
    plane = res["whole_suite2p"]["plane"]
    if "data.bin" not in os.listdir(plane):
        raise SystemExit("suite2p's data.bin is gone: " + plane)
    rounds = res.setdefault("rounds", [])
    for i in range(len(rounds), a.rounds):
        # each tool's input read once just before its step (the file cache warm for both: the TIFFs for neo2p,
        # suite2p's data.bin; after suite2p's times grew by a fifth with data.bin not read before)
        r = {"warm_neo2p": warm(tiffs(a.folder))}
        out = os.path.join(work, "extract_neo2p_%d" % (i + 1))
        r["neo2p"] = neo2p_run(a.neo2p, a.folder, out, neo_args + ["--mc", "file", "--motion-file", motion, "--rois",
                                                                   os.path.join(work, "cells.json")])
        log(work, "round %d neo2p: extraction %.1f s, deconvolution %.2f s (%s ROIs)" % (
            i + 1, r["neo2p"]["mask_trace_s"], r["neo2p"]["dcnv_s"], r["neo2p"]["rois"]))
        r["warm_suite2p"] = warm([os.path.join(plane, "data.bin")])
        r["suite2p"] = run_child(work, "extract_suite2p_%d" % (i + 1), ["extract", plane, os.path.join(work, "cells_stat.npy"),
                                                                      os.path.join(work, "extract_suite2p_%d" % (i + 1)),
                                                                      str(a.fs)])
        pt = r["suite2p"]["plane_times"]
        log(work, "round %d suite2p: extraction %.1f s, deconvolution %.2f s (%d ROIs; warm: TIFFs %.1f s, data.bin %.1f s)" % (
            i + 1, pt.get("extraction", float("nan")), pt.get("deconvolution", float("nan")), r["suite2p"]["rois"],
            r["warm_neo2p"]["seconds"], r["warm_suite2p"]["seconds"]))
        rounds.append(r)
        save(work, res)
    log(work, "done")


if __name__ == "__main__":
    sys.exit(main())
