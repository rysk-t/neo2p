"""neo2p's commands as functions: run (--run), detect (--detect), extract (--extract), deconvolve (--deconvolve)."""
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from ._exe import Neo2pError, has_frames, has_progress, progress_function, run_cli
from .results import Plane, _io, load, stat_from_json, stat_to_json
from .settings import _DECONVOLVE, _DETECT, _EXTRACT, _EXTRACT_RUN, MAX_MODELS, cell_args, run_args


def _is_path(v):
    return isinstance(v, (str, os.PathLike))


def run(path, out, settings=None, *, exe=None, verbose=False, progress=None, extra_args=(), **options):
    """neo2p's pipeline on a recording (`neo2p --run`): motion correction, the summary images, cell detection,
    traces, deconvolution, classification. Returns the results (load(out)).

    path: a recording (TIFF, ND2, DCIMG, the acquisition software's files), a folder of recordings, or a list of
        recordings joined in time into one session.
    out: the results folder (plane<k>/ in it, run.txt).
    settings: default_settings()'s dict, whole or in part; settings can also be given by name and then win:

        res = neo2p.run("rec.tif", "out", preset="jgcamp7f", tau=0.7, detector="suite2p")
        res.planes[0].F

    The default detector is neoSoma ("neosoma"). For the bundled neoSoma CNN 1.0 Light, pass
    detector="neosoma-cnn" and cnn_device="auto", "cpu" or "gpu". Both refine near-circular masks
    before extraction by default. To keep the original masks, set soma_wand=False for neoSoma or
    cnn_wand=False for neoSoma CNN 1.0 Light.
    Both CNN detectors use the original pixels whatever the diameter, which then sets ROI
    statistics only. The reference diameter is 12 px, the product default (a setting, not a measured size of
    the training cells). For cells much smaller or larger than that, cnn_match_diameter=True resamples the
    bins so that diameter (px) becomes 12 px (factor 12 / diameter, limited to 0.5-3, none within 5% of 1);
    masks return to the original pixels and ops["cnn_match"] records the factor. Off by default, and at
    the default diameter of 12 it changes nothing. Not with auto=True.
    neoSoma and neoSoma CNN 1.0 Light search nearby soma diameters by default. Set soma_multiscale=False to
    keep just the primary detection. Rows with soma_diameter_offset_pct (-15 or 15) start with label 0 even
    at high probability.
    For neoSoma CNN 1.0 Light, classifier="builtin:neosoma-cnn" widens the primary shortlist and
    classifies it after extraction. Auto tries OpenCL and falls back to CPU. Each plane records
    the device used in ops["cnn_backend"].
    For neoSoma CNN 1.0 Max, set detector="neosoma-residual-cnn". It uses the built-in weights unless
    cnn_weights is a converted .n2pm file. Set cnn_weights_sha256 to check the digest. CPU is the default.
    max_model="max-1.0n" or "max-1.1ribo-beta" (experimental) chooses another model of this detector than
    the default "max-1.0" (see detect()); ops["max_model"] records it.
    cnn_device="gpu" requires an OpenCL GPU for the encoder. "auto" permits a reported CPU
    fallback. Max needs at least 32 one-second bins and a detection crop of at least
    96 by 96 pixels.
    Cellpose-SAM: detector="cellpose-sam" (alone), "max-cellpose-sam" (neoSoma CNN 1.0 Max's ROIs, then the
    masks of Cellpose-SAM that are not the same cells) or "suite2p-cellpose-sam" (Suite2p's ROIs, then those
    masks). cellpose_image="mean", "enhanced" or "max" is the image it reads (the mean image, the enhanced
    mean image, the maximum projection; default "mean"). The official model file (cpsam_v2, 1.23 GB) is
    downloaded once into the user's folder; cellpose_download="no" forbids that and cellpose_model=FILE names
    a copy on the PC. The download is not asked for: when it starts, it and its terms are printed, whatever
    verbose is (the model is published as BSD-3-Clause, Segment Anything's code is Apache-2.0, and the authors
    of Cellpose state that its models are trained on data licensed under CC-BY-NC: NOTICE.md). CPU only. With "max-cellpose-sam" Max takes its own options as it does alone
    (max_model, cnn_weights, cnn_weights_sha256, cnn_device). docs/cellpose-sam.md.

    exe: the neo2p program (find_exe). verbose: what it prints is shown as it comes. extra_args: options passed on
    as they are, after the settings'. Raises Neo2pError with the program's message when the run fails.

    progress: called as progress(stage, done, total) when a stage begins and, while its count moves, a few times a
        second (total 0: not known); True prints them. An exception it raises stops the run and comes out of
        run().
    Interrupting (Ctrl-C, Jupyter's stop) stops the run as the window's Cancel does and waits for the program to
    end, at most 30 s. What it had written stays: stopped in a folder that held an earlier run's results (written
    in place unless data_bin=True), the folder holds files of both. A program without --progress (v0.9.5 and earlier) takes no `progress` and is ended at once
    instead: the results folder and its temporary files can then be left half made.
    """
    paths = [path] if _is_path(path) else list(path)
    if not paths:
        raise ValueError("no recording given")
    args = ["--run", paths[0], out, *run_args(settings, **options)]
    for more in paths[1:]:
        args += ["--join", more]
    progress = progress_function(progress)
    driven = has_progress(exe)
    if driven:
        args.append("--progress")
    elif progress is not None:
        raise Neo2pError("progress: this neo2p program has no --progress; a newer one is needed")
    before = _signatures(out)
    clock = _settled(out, [stamp for files in before.values() for stamp, _ in files.values()])
    output = run_cli([*args, *extra_args], exe, verbose, _io(Path(out) / "run.txt"), progress, driven)
    res = load(out)
    res.output = output
    # An earlier run's files are left where this run wrote none (other planes, mov.npy, the cells' files after
    # cells=False): they are not this run's results.
    for k, plane in list(res.planes.items()):
        plane._stale = _unchanged(plane.path, before.get(k, {}), clock)
        if plane._stale and not plane.has("ops.json"):
            del res.planes[k]
    return res


def _signatures(out):
    """{plane index: {file name: (time written, size)}} of a results folder's plane folders, {} when there are none."""
    try:
        return {k: _files(p.path) for k, p in load(out).planes.items()}
    except FileNotFoundError:
        return {}


def _files(folder):
    found = {}
    if os.path.isdir(_io(folder)):
        for entry in os.scandir(_io(folder)):
            if entry.is_file():
                found[entry.name] = (entry.stat().st_mtime_ns, entry.stat().st_size)
    return found


def _clock(folder):
    """The time now [ns] by the clock that stamps this folder's files (a file server has its own): from a file made
    there and removed. None when the folder is not there or cannot be written."""
    probe = _io(Path(folder) / f".neo2p-{os.getpid()}.tmp")
    try:
        with open(probe, "wb"):
            pass
        now = os.stat(probe).st_mtime_ns
        os.remove(probe)
        return now
    except OSError:
        return None


def _settled(folder, stamps):
    """Before a program writes into a folder that holds files (their time stamps: `stamps`): waits until the newest is
    3 s old by the folder's clock, at most 3 s. A file written after that never keeps the stamp it had, however coarse
    the stamps are (FAT: 2 s), which is how _unchanged tells an earlier call's files. Returns the clock's time, None
    when there are no files or the folder cannot be written."""
    clock = _clock(folder) if stamps else None
    if clock is not None and max(stamps) > clock - 3e9:
        time.sleep(min(3.0, (max(stamps) - (clock - 3e9)) / 1e9))
    return clock


def _unchanged(folder, before, clock):
    """Of the files there before (_files), those not written since: with the time stamp and the size they had (the
    call waited for the stamps to be told apart, _settled)."""
    if clock is None:
        return set()
    now = _files(folder)
    return {name for name, (written, size) in before.items() if now.get(name) == (written, size)}


def detect(binned, out=None, *, exe=None, verbose=False, extra_args=(), **options):
    """Cell detection alone on a binned movie. Returns the ROIs as Plane.stat has them.

    binned: bins x Ly x Lx, an array or a float32 .npy file. This processes the whole input.
        Use plane.detect() to reuse a run's crop and detector settings.
    out: a folder to keep the files in (stat.json, stat.npy, detect.json, run.txt); not kept when None.
    For neoSoma CNN 1.0 Max, use detector="neosoma-residual-cnn" on finite float32 one-second
    bins, at least 32 x 96 x 96, with each pixel's time average above -1. Both backends use the
    standard eight views and default to CPU. Without cnn_weights the executable detects with its
    built-in weights. To give it a converted .n2pm file in cnn_weights, set cnn_backend="native".
    Optionally pass the SHA-256 of the weights as cnn_weights_sha256.
    max_model chooses the model of this detector: "max-1.0" (default), "max-1.0n" (the same network, weights
    trained with added noise; built-in weights only) or "max-1.1ribo-beta" (experimental: another network, which
    chooses the magnification of its input itself, so cnn_match_diameter does not apply). The last two are
    native only; an executable older than 0.9.7 refuses the option. detect.json has the model in max_model.
    cnn_device="gpu" requires the OpenCL encoder and
    "auto" permits CPU fallback. cnn_backend="torch", the default with cnn_weights, takes a trusted
    state dict there and needs neo2p[residual-cnn]. Only that backend accepts cnn_device="cuda"
    (CUDA-enabled PyTorch and native bfloat16 support required, no fallback). ROIs include
    residual_center (row, column) and residual_score. With out, cnn_diagnostics=True also saves
    input planes and intermediate arrays as .npy (native) or .npy and .npz (torch).
    cnn_match_diameter=True with diameter (px) resamples the bins so that it becomes 12 px, in both
    backends. The saved arrays are then on that grid, the ROIs on the original pixels, and
    detect.json has the factor and the grid in cnn_match. The torch backend holds the resampled
    bins as a whole and refuses more than 2 GiB of them; the native one does not hold them.

    Other native options (neo2p --detect) include detector ("neosoma" for the default neoSoma,
        "neosoma-cnn" for the bundled neoSoma CNN 1.0 Light, "neosoma-residual-cnn" as above, or
        "suite2p", "cellpose-sam", "max-cellpose-sam", "suite2p-cellpose-sam" with cellpose_image,
        cellpose_model and cellpose_download as in run()), diameter, spatial_scale, threshold, max_iterations, cnn_device ("auto", "cpu"
        or "gpu" for either native CNN),
        cnn_wand (bool, default True), cnn_match_diameter (bool, default False, either CNN),
        cnn_extra_candidates (bool, prepare for trace classification),
        soma_multiscale (bool, search +/-15% soma diameter, default True for neoSoma and neoSoma CNN 1.0 Light),
        soma_threshold, soma_tau_bins, soma_polarity, soma_wand (bool, default True), threads,
        image=(Ly, Lx) and crop=(y0, x0) when the movie is a crop of a larger image.
    """
    if options.get("detector") == "neosoma-residual-cnn":
        # The built-in weights are in the executable. The PyTorch comparison always needs its state dict.
        model = options.get("max_model")
        if model is not None and model not in MAX_MODELS:
            raise ValueError(f"max_model must be one of {', '.join(MAX_MODELS)}")
        other = model not in (None, "max-1.0")
        backend = options.pop("cnn_backend", "native" if other or options.get("cnn_weights") is None else "torch")
        if backend == "torch":
            if other:
                raise ValueError(f"max_model={model!r} is native only (cnn_backend='native')")
            options.pop("max_model", None)
            if extra_args or exe is not None:
                raise ValueError("neoSoma CNN 1.0 Max (neosoma-residual-cnn) torch backend takes no exe or extra_args")
            from ._residual import detect as detect_residual
            return detect_residual(binned, out, verbose=verbose, **options)
        if backend != "native":
            raise ValueError("cnn_backend must be 'native' or 'torch'")
        if options.get("cnn_diagnostics") and out is None:
            raise ValueError("cnn_diagnostics requires an output folder")
    else:
        # Max joined with Cellpose-SAM takes Max's weights and model too, in the native program only.
        native = ("cnn_weights", "cnn_weights_sha256", "max_model") if options.get("detector") == "max-cellpose-sam" else ()
        for key in ("cnn_backend", "cnn_weights", "cnn_weights_sha256", "cnn_diagnostics", "max_model"):
            if key in options and key not in native:
                also = " or 'max-cellpose-sam'" if key in ("cnn_weights", "cnn_weights_sha256", "max_model") else ""
                raise KeyError(f"{key} requires detector='neosoma-residual-cnn'{also}")

    with tempfile.TemporaryDirectory(prefix="neo2p-") as tmp:
        if not _is_path(binned):
            a = np.asarray(binned)
            if a.ndim != 3:
                raise ValueError(f"binned: bins x Ly x Lx is needed, not {a.shape}")
            binned = Path(tmp) / "binned.npy"
            if a.flags.c_contiguous and a.dtype == np.dtype("<f4"):
                np.save(binned, a)
            else:
                # Keep just one bin's C-order copy in memory. Ordinary writes also let
                # a full temporary disk raise OSError instead of faulting a writable map.
                with open(binned, "wb") as f:
                    np.lib.format.write_array_header_1_0(f, dict(descr="<f4", fortran_order=False, shape=a.shape))
                    for frame in a:
                        f.write(np.ascontiguousarray(frame, dtype="<f4"))
        folder = Path(out) if out is not None else Path(tmp) / "out"
        run_cli(["--detect", binned, folder, *cell_args(_DETECT, options), *extra_args], exe, verbose,
                log=_io(folder / "run.txt"))
        with open(_io(folder / "stat.json"), encoding="utf-8") as f:
            return stat_from_json(json.load(f))


def _detect_settings(ops):
    """The --detect arguments that reproduce a run's detector (stat_io.cpp, detectJson)."""
    d = ops.get("detect") if isinstance(ops, dict) else None
    if not isinstance(d, dict) or "detect_region" not in ops:
        raise ValueError("detect: this plane has no saved detection (cells=False or given ROIs)")
    # Suite2p is the one detector for which detectJson omits the name.
    method = d.get("detector", "suite2p")
    if method not in ("neosoma", "neosoma-cnn", "neosoma-residual-cnn", "suite2p"):
        raise ValueError(f"detect: --detect cannot repeat the {method} detector")
    if ops.get("denoise"):
        raise ValueError("detect: --detect cannot repeat PCA denoising")
    scale = ops.get("deepcad_scale_selection", {})
    if ops.get("detect_noise_reference") or not isinstance(scale, dict) or scale.get("source") == "raw":
        raise ValueError("detect: missing the separate reference for noise or scale")
    # These settings affect the masks but the standalone command has no switches for them.
    fixed = dict(high_pass=100, spatial_hp_detect=25, connected=False, max_overlap=0.75,
                 npix_norm_min=0, npix_norm_max=100, soma_crop=method == "suite2p")
    if method == "neosoma-cnn":
        # The CNN computes its own spatial and temporal features.
        del fixed["high_pass"], fixed["spatial_hp_detect"]
    elif method == "neosoma-residual-cnn":
        # Max fixes its grid, scale, mask decoder and overlap rule. The ROI
        # limit and the diameter for ROI statistics are still run settings.
        fixed = {}
    for key, value in fixed.items():
        if d[key] != value:
            raise ValueError(f"detect: --detect cannot repeat {key}={d[key]}")
    dy, dx = d["diameter"]
    if dy != dx:
        raise ValueError("detect: --detect needs the same diameter on both axes")
    settings = dict(diameter=dy, max_iterations=d["max_rois"])
    if method in ("neosoma", "neosoma-cnn"):
        # Earlier saved runs used the primary scale only.
        settings["soma_multiscale"] = d.get("soma_multiscale", False)
    if method == "neosoma":
        settings.update(soma_threshold=d["soma_threshold"], soma_tau_bins=d["soma_tau_bins"],
                        soma_polarity=d["soma_polarity"], soma_wand=d.get("soma_wand", False),
                        soma_wand_grow=d.get("soma_wand_grow", False))
    elif method == "neosoma-residual-cnn":
        # An empty path: the built-in weights.
        settings.update(cnn_device=d["cnn_device"], cnn_weights=d["cnn_weights"],
                        cnn_match_diameter=d.get("cnn_match_diameter", False))
        # Written only for another model than Max 1.0, so earlier executables repeat earlier runs.
        if d.get("max_model", "max-1.0") != "max-1.0":
            settings["max_model"] = d["max_model"]
    elif method == "neosoma-cnn":
        settings["cnn_device"] = d["cnn_device"]
        # Runs saved before contour refinement used the original CNN masks.
        settings["cnn_wand"] = d.get("cnn_wand", False)
        # Written only when on; earlier runs used the native image.
        settings["cnn_match_diameter"] = d.get("cnn_match_diameter", False)
        settings["cnn_extra_candidates"] = d.get("cnn_extra_candidates", False)
    else:
        settings.update(threshold=d["threshold_scaling"], spatial_scale=d["spatial_scale"])
    if None in settings.values():
        raise ValueError("detect: incomplete detection settings in ops.json")
    return method, settings


def extract(stat, movie, out=None, *, fs, tau, image=None, classifier=None, valid=None, threads=None, exe=None,
            verbose=False, extra_args=()):
    """Traces, deconvolution and optional labels for given ROIs on a registered movie (`neo2p --extract`).
    Returns a Plane with F, Fneu, spks, stat, and iscell if a classifier or extra diameter candidates are present.
    Keep stat.json to preserve soma_diameter_offset_pct and the candidates' initial label of 0.

    stat: ROIs as detect() or Plane.stat give them (dicts with ypix, xpix, lam), a Plane, or a stat.json / stat.npy.
    movie: frames x Ly x Lx, an array (written to a temporary file: give a file for a large one), a .npy file
        (int16 or float32) or a raw int16 file (suite2p's data.bin; its image=(Ly, Lx) is taken from an ops.json
        beside it when not given).
    out: a folder to keep the files in; when None they are read at once and not kept (Plane.path is None).
    fs, tau: the frame rate [Hz] and the indicator's decay time [s], for the deconvolution.
    classifier: a classifier .json, "builtin:suite2p", "builtin:neosoma", or "builtin:neosoma-cnn".
        The latter two require scores in stat.json from neoSoma and neoSoma CNN 1.0 Light, respectively.
    valid: a vector of frames x 0 / 1 (an array or a .npy), the frames to use.
    """
    with tempfile.TemporaryDirectory(prefix="neo2p-") as tmp:
        tmp = Path(tmp)
        if _is_path(stat) and str(stat).lower().endswith(".npy"):
            stat = np.load(_io(stat), allow_pickle=True)
        if isinstance(stat, Plane):
            stat = stat.stat
        if not _is_path(stat):
            (tmp / "stat.json").write_text(stat_to_json(stat), "utf-8")
            stat = tmp / "stat.json"
        if not _is_path(movie):
            a = np.asarray(movie)
            if a.ndim != 3:
                raise ValueError(f"movie: frames x Ly x Lx is needed, not {a.shape}")
            movie = tmp / "movie.npy"
            np.save(movie, np.ascontiguousarray(a, dtype="<i2" if a.dtype == np.int16 else "<f4"))
        elif image is None and not str(movie).lower().endswith(".npy"):
            beside = _io(Path(movie).parent / "ops.json")
            if os.path.isfile(beside):
                with open(beside, encoding="utf-8") as f:
                    ops = json.load(f)
                image = (int(ops["Ly"]), int(ops["Lx"]))
        if valid is not None and not _is_path(valid):
            np.save(tmp / "valid.npy", np.ascontiguousarray(valid, dtype="|u1"))
            valid = tmp / "valid.npy"
        options = dict(fs=fs, tau=tau, image=image, classifier=classifier, valid=valid, threads=threads)
        return _extracted(stat, movie, out, tmp, [*cell_args(_EXTRACT, options), *extra_args], exe, verbose)


def _extracted(stat, source, out, tmp, args, exe, verbose):
    """`neo2p --extract stat source FOLDER *args` and its Plane: the files kept in out, or read at once."""
    labelled = "--classifier" in [str(a) for a in args]
    folder = Path(out) if out is not None else tmp / "out"
    before = _files(folder)
    clock = _settled(folder, [stamp for stamp, _ in before.values()])
    run_cli(["--extract", stat, source, folder, *args], exe, verbose, log=_io(folder / "run.txt"))
    plane = Plane(folder, 0)
    plane._stale = _unchanged(folder, before, clock)  # an earlier call's iscell.npy is not this one's
    # Fresh iscell.npy is also produced without a classifier for diameter candidates.
    if (not labelled and clock is None and "iscell.npy" in before
            and _files(folder).get("iscell.npy") == before["iscell.npy"]):
        plane._stale.add("iscell.npy")
    if out is None:
        plane.read_all()
        plane.path = None
    return plane


def extract_run(stat, recordings, results, index, out, options, exe, verbose, extra_args):
    """Plane.extract(): `neo2p --extract STAT RECORDING OUT --from results --plane index`."""
    with tempfile.TemporaryDirectory(prefix="neo2p-") as tmp:
        tmp = Path(tmp)
        if _is_path(stat) and str(stat).lower().endswith(".npy"):
            stat = np.load(_io(stat), allow_pickle=True)
        if isinstance(stat, Plane):
            stat = stat.stat
        if not _is_path(stat):
            (tmp / "stat.json").write_text(stat_to_json(stat), "utf-8")
            stat = tmp / "stat.json"
        args = cell_args(_EXTRACT_RUN, dict(from_run=results, plane=index))
        for more in recordings[1:]:
            args += ["--join", more]
        return _extracted(stat, recordings[0], out, tmp, [*args, *cell_args(_EXTRACT, options), *extra_args], exe, verbose)


def deconvolve(F, Fneu, *, fs, tau, neucoeff=None, win_baseline=None, sig_baseline=None, threads=None, exe=None,
               verbose=False):
    """Spikes from traces (`neo2p --deconvolve`), as run() and extract() make spks from theirs: F - neucoeff * Fneu,
    less its maximin baseline, then OASIS. Returns spks, the shape of F (float32).

        spks = neo2p.deconvolve(plane.F, plane.Fneu, fs=30, tau=0.7)     # another tau, without reading the movie again

    F, Fneu: ROIs x frames (or one trace), of the same shape. A frame that is NaN (one that was not there) is put in
        from its neighbours for the computing and is NaN in spks.
    fs: frames / s. tau: the indicator's decay time (s).
    neucoeff: the neuropil coefficient (0.7). win_baseline (60 s), sig_baseline (10 frames): the maximin baseline's
        window and smoothing. threads: 0 or None, one per processor.
    """
    a, b = (np.ascontiguousarray(x, dtype="<f4") for x in (F, Fneu))
    if a.shape != b.shape or a.ndim not in (1, 2):
        raise ValueError(f"F and Fneu: ROIs x frames of the same shape are needed, not {a.shape} and {b.shape}")
    if not has_frames(exe):
        raise Neo2pError("this neo2p program has no --deconvolve; a newer one is needed")
    options = dict(fs=fs, tau=tau, neucoeff=neucoeff, win_baseline=win_baseline, sig_baseline=sig_baseline, threads=threads)
    with tempfile.TemporaryDirectory(prefix="neo2p-") as tmp:
        tmp = Path(tmp)
        np.save(tmp / "F.npy", a.reshape(-1, a.shape[-1]))
        np.save(tmp / "Fneu.npy", b.reshape(-1, b.shape[-1]))
        run_cli(["--deconvolve", tmp / "F.npy", tmp / "Fneu.npy", tmp / "out", *cell_args(_DECONVOLVE, options)], exe, verbose)
        return np.load(tmp / "out" / "spks.npy").reshape(a.shape)
