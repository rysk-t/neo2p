"""Reading a results folder: OUTDIR/plane<k>/ as neo2p --run writes it (suite2p's file names and shapes)."""
import json
import operator
import os
import re
import tempfile
import warnings
from pathlib import Path
from typing import NamedTuple

import numpy as np

# The arrays of a plane folder, each <name>.npy.
_ARRAYS = ("F", "Fneu", "spks", "iscell", "meanImg", "meanImgE", "maxImg", "minImg", "stdImg", "Vcorr", "max_proj")
_PLANE = re.compile(r"plane(\d+)$")
# stat.json's lists that stat.npy has as arrays
_STAT_ARRAYS = {"ypix": "<i8", "xpix": "<i8", "lam": "<f4", "soma_crop": "?", "overlap": "?"}
# A stat.npy / ops.npy this much newer than its .json was changed by another program (suite2p): then it is read.
_NEWER_S = 60


class CorrelationMap(NamedTuple):
    """Plane.correlation_map()'s result.

    maps: float32, planes x Ly x Lx - Pearson's r of every pixel with the ROI's trace; NaN where fewer than 10 of the
        frames used had the pixel, or it did not vary. The planes are the recording's, in its order (not only those
        the run made): maps[plane.index] is the ROI's own plane.
    frames: how many frames it is made of (at most 6000, evenly spread over the run).
    names: the planes' names, one for each of maps.
    source: "recording" (the run's frames read again from its recording) or "data.bin" (the run's own data.bin, when
        the recording is not there or cannot be opened: int16 values, and a pixel that was not observed counts as 0).
    """
    maps: np.ndarray
    frames: int
    names: list
    source: str


def _io(path):
    """The path as the file functions take it: on Windows a long one (the program writes those too) with \\\\?\\."""
    path = os.fspath(path)
    if os.name != "nt" or path.startswith("\\\\?\\"):
        return path
    path = os.path.abspath(path)
    if len(path) < 240:
        return path
    return "\\\\?\\UNC\\" + path[2:] if path.startswith("\\\\") else "\\\\?\\" + path


def stat_from_json(rois):
    """stat.json's list as stat.npy is read: an object array of dicts, the pixel lists as arrays, null as NaN."""
    stat = np.empty(len(rois), dtype=object)
    for i, roi in enumerate(rois):
        d = {}
        for key, value in roi.items():
            if key in _STAT_ARRAYS:
                value = np.asarray(value, dtype=_STAT_ARRAYS[key])
            elif value is None:
                value = float("nan")
            d[key] = value
        stat[i] = d
    return stat


def stat_to_json(stat):
    """A list of ROI dicts (stat.npy's, or just xpix / ypix / lam) as stat.json's text: arrays as lists, NaN as null."""

    def plain(v):
        if isinstance(v, np.ndarray):
            return [plain(x) for x in v.tolist()]
        if isinstance(v, np.generic):
            v = v.item()
        if isinstance(v, float) and not np.isfinite(v):
            return None
        if isinstance(v, (list, tuple)):
            return [plain(x) for x in v]
        return v

    return json.dumps([{str(k): plain(v) for k, v in roi.items()} for roi in stat], allow_nan=False)


def _array(name):
    def get(self):
        return self._load(name)

    get.__doc__ = f"{name}.npy"
    return property(get)


class Plane:
    """One plane<k> folder. Every file is read when first asked for and kept.

    F, Fneu, spks: ROIs x frames; iscell: ROIs x 2 (label, probability); stat: an array of dicts, one per ROI
    (xpix, ypix, lam, ...); ops: the settings and what the run measured; the images: meanImg, meanImgE, maxImg,
    minImg, stdImg (Ly x Lx), Vcorr, max_proj (the detection's crop).

    path is None for results that were not kept (extract() without `out`): what was read is all there is.
    """

    def __init__(self, path, index=None, mmap=False, allow_pickle=True):
        # (whole: the files are read when asked for, which can be after an os.chdir())
        self.path = Path(os.path.abspath(path)) if path is not None else None
        m = _PLANE.search(self.path.name) if self.path is not None else None
        self.index = index if index is not None else int(m[1]) if m else 0
        self._mmap, self._pickle = mmap, allow_pickle
        self._cache = {}
        self._stale = set()  # files left from an earlier run into the same folder: not these results (run, extract)

    def has(self, name):
        """Whether this file (e.g. "iscell.npy") is among the results."""
        return self.path is not None and name not in self._stale and os.path.isfile(_io(self.path / name))

    def _file(self, name):
        if self.path is None:
            raise FileNotFoundError(f"{name}: these results were not kept (give out=... to keep the files)")
        if not self.has(name):
            why = "left from an earlier run, not made by this one" if name in self._stale else "not in this results folder"
            raise FileNotFoundError(f"{self.path / name}: {why}")
        return _io(self.path / name)

    def _load(self, name):
        if name not in self._cache:
            self._cache[name] = np.load(self._file(name + ".npy"), mmap_mode="r" if self._mmap else None)
        return self._cache[name]

    def _json_or_pickle(self, name):
        """<name>.json's content, or None when <name>.npy is to be read (no .json, or the .npy is newer)."""
        if self.has(name + ".json"):
            js, npy = _io(self.path / (name + ".json")), _io(self.path / (name + ".npy"))
            if not self.has(name + ".npy") or os.path.getmtime(npy) - os.path.getmtime(js) < _NEWER_S:
                with open(js, encoding="utf-8") as f:
                    return json.load(f)
        self._file(name + ".npy")  # says so when neither is there
        if not self._pickle:
            raise ValueError(f"{self.path / (name + '.npy')} is a pickle and allow_pickle is False")
        return None

    @property
    def stat(self):
        """The ROIs: an object array of dicts, as suite2p's stat.npy.

        Read from stat.json when present (includes manual, soma_score, cnn_score and soma_diameter_offset_pct
        where applicable), otherwise from stat.npy, a pickle.
        """
        if "stat" not in self._cache:
            rois = self._json_or_pickle("stat")
            self._cache["stat"] = (stat_from_json(rois) if rois is not None else
                                   np.load(self._file("stat.npy"), allow_pickle=True))
        return self._cache["stat"]

    @property
    def ops(self):
        """The settings and what the run measured, a dict.

        Read from ops.json when neo2p wrote one: suite2p's keys without the images ops.npy repeats (meanImg, meanImgE,
        max_proj, Vcorr: this object's attributes). Else from ops.npy, a pickle.
        """
        if "ops" not in self._cache:
            ops = self._json_or_pickle("ops")
            self._cache["ops"] = ops if ops is not None else np.load(self._file("ops.npy"), allow_pickle=True).item()
        return self._cache["ops"]

    @property
    def cells(self):
        """The indices of the ROIs labelled cells (iscell[:, 0])."""
        return np.flatnonzero(self.iscell[:, 0] > 0.5)

    def f_corr(self, neucoeff=None):
        """F - neucoeff * Fneu, the neuropil-corrected trace (not dF/F). neucoeff: the run's when not given (0.7)."""
        if neucoeff is None:
            neucoeff = self.ops.get("neucoeff", 0.7) if self.has("ops.json") or self.has("ops.npy") else 0.7
        return self.F - neucoeff * self.Fneu

    def movie(self):
        """The registered movie (frames x Ly x Lx) mapped from the disk: mov.npy (--movie) or data.bin (--data-bin).
        Without either, frames() reads the same from the recording.

        On Windows a mapped file cannot be written again while the mapping is alive: `del` it before another run
        into the same folder. With both files there, the newer (v0.9.5 and earlier left an earlier run's mov.npy).
        """
        newest = max((f for f in ("mov.npy", "data.bin") if self.has(f)),
                     key=lambda f: os.path.getmtime(_io(self.path / f)), default="data.bin")
        if newest == "mov.npy":
            return np.load(self._file("mov.npy"), mmap_mode="r")
        f = self._file("data.bin")
        Ly, Lx = int(self.ops["Ly"]), int(self.ops["Lx"])
        return np.memmap(f, dtype="<i2", mode="r", shape=(os.path.getsize(f) // (2 * Ly * Lx), Ly, Lx))

    def frames(self, t=None, *, recording=None, out=None, valid=False, progress=None, verbose=False, exe=None):
        """Motion-corrected frames of this plane as int16, n x Ly x Lx, read again from the recording
        (`neo2p --frames --from`) - what movie() gives, without the run having kept a movie.

        The recording is read with what the run kept: its motion table and interpolation, its x binning, its scan
        correction and alignment. Nothing is measured, and nothing is written beside the recording. The values are
        less the AD zero and rounded as mov.npy's are; for a run without filters on the extraction they are
        mov.npy's own. (With such filters, --denoise-scope extract or both, mov.npy is the filtered movie and
        these are not filtered.)

        t: which frames - None for all, a slice going forward, or one frame's number (then Ly x Lx is returned).
        recording: the run's recording when it is no longer where the run read it (a list: a session's, in order);
            another recording than the run's is refused.
        out, valid, progress: as Recording.frames' - a .npy file to keep them in (memory-mapped), which frames are
            there, a function called as progress("Frames", done, total).
        """
        from ._exe import Neo2pError, has_replay
        from .recording import read_frames
        from .settings import _FRAMES, cell_args

        if self.path is None:
            raise FileNotFoundError("frames: these results were not kept (give out=... to keep the files)")
        if not has_replay(exe):
            raise Neo2pError("this neo2p program has no --frames --from; a newer one is needed")
        ops = self.ops
        if recording is None:
            paths = list(ops.get("filelist") or [ops["recording"]])
        else:
            paths = [recording] if isinstance(recording, (str, os.PathLike)) else list(recording)
        args = cell_args(_FRAMES, dict(from_run=self.path.parent, plane=self.index))
        for more in paths[1:]:
            args += ["--join", more]
        shape = (int(ops["nframes"]), int(ops["Ly"]), int(ops["Lx"]))
        return read_frames(paths[0], args, shape, t, out, valid, progress, verbose, exe)

    def detect(self, *, threads=None, exe=None, verbose=False, **options):
        """Detect ROIs again on the bins kept by run(..., keep_binned=True).

        Returns fresh ROI dicts in full-image coordinates. Uses the run's crop and detector
        settings, including neoSoma's decay in bins. The results on disk are left alone.
        Override diameter or max_iterations, or the detector's own options (soma_threshold,
        soma_tau_bins, soma_polarity and soma_wand for neoSoma, cnn_device, cnn_wand, cnn_match_diameter and cnn_extra_candidates
        for neoSoma CNN 1.0 Light, cnn_device, cnn_weights and cnn_match_diameter for native neoSoma CNN 1.0 Max,
        or threshold and spatial_scale for Suite2p). Max checks the saved model hash unless
        you explicitly supply cnn_weights, and repeats the run's model (max_model, written by 0.9.7 and later
        for Max 1.0N and Max 1.1ribo-beta).
        neoSoma and neoSoma CNN 1.0 Light replay the saved contour and soma_multiscale settings.
        Earlier runs use the primary scale only and use unrefined masks if they predate Magic wand.
        Raises ValueError for settings the standalone detector cannot reproduce.
        """
        from ._run import _detect_settings, detect

        try:
            file = self._file("binned.npy")
        except FileNotFoundError as e:
            raise FileNotFoundError(f"{e}. Run with keep_binned=True to keep the detection movie") from e
        # Read the run's metadata with its bins, even when a newer suite2p ops.npy is present.
        with open(self._file("ops.json"), encoding="utf-8") as f:
            ops = json.load(f)
        try:
            method, settings = _detect_settings(ops)
            shape = ops["nbinned"], ops["Ly"], ops["Lx"]
            bounds = ops["crop"]
        except (KeyError, TypeError) as e:
            raise ValueError(f"detect: missing or invalid detection settings in ops.json: {e}") from e
        for key, value in options.items():
            if key not in settings:
                raise KeyError(f"detect: cannot override {key!r} for {method}")
            if value is not None:
                settings[key] = value

        if (not isinstance(bounds, list) or len(bounds) != 4 or not all(type(i) is int for i in bounds)
                or ops["detect_region"] != bounds):
            raise ValueError(f"detect: invalid crop in ops.json: {bounds}")
        bins = np.load(file, mmap_mode="r", allow_pickle=False)
        if (not isinstance(bins, np.ndarray) or bins.shape != shape or bins.dtype != np.dtype("<f4")
                or not bins.flags.c_contiguous):
            raise ValueError(f"detect: binned.npy must be a C-order float32 movie of shape {shape}")
        _, h, w = bins.shape
        y0, y1, x0, x1 = bounds
        if not (0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w):
            raise ValueError(f"detect: crop {bounds} outside binned.npy of shape {shape}")
        if ops.get("detect_area") and ops.get("detect_area_fraction") != (y1 - y0) * (x1 - x0) / (h * w):
            raise ValueError("detect: --detect cannot repeat a nonrectangular detection area")
        crop = bins[:, y0:y1, x0:x1]
        filling = {"suite2p": "Suite2p's", "neosoma-residual-cnn": "neoSoma CNN 1.0 Max's"}.get(method)
        if filling and any(not np.isfinite(frame).all() for frame in crop):
            raise ValueError(f"detect: --detect cannot repeat {filling} filling of non-finite bins")
        if method == "neosoma-residual-cnn":
            settings["cnn_backend"] = "native"
            if options.get("cnn_weights") is None:
                # The executable checks the exact bytes it will use, in a single read.
                digest = ops.get("cnn_weights_sha256")
                if not isinstance(digest, str) or not re.fullmatch("[0-9a-fA-F]{64}", digest):
                    raise ValueError("detect: missing or invalid Max weights SHA-256 in ops.json")
                settings["cnn_weights_sha256"] = digest
                if settings["cnn_weights"] == "":  # the built-in weights
                    del settings["cnn_weights"]
        if method == "neosoma" and settings["soma_wand"] is False:
            settings["soma_wand_grow"] = False
            # Earlier executables already use unrefined masks and do not accept the new switch.
            from ._exe import _usage
            if "--no-soma-wand" not in _usage(exe):
                del settings["soma_wand"]
        if settings.get("soma_multiscale") is False:
            from ._exe import _usage
            if "--no-soma-multiscale" not in _usage(exe):
                del settings["soma_multiscale"]
        return detect(file if crop.shape == bins.shape else crop, image=(h, w), crop=(y0, x0),
                      detector=method, threads=threads, exe=exe, verbose=verbose, **settings)

    def extract(self, stat=None, out=None, *, fs=None, tau=None, classifier=None, recording=None, threads=None,
                exe=None, verbose=False, extra_args=()):
        """Traces, deconvolution and (with a classifier) labels for ROIs over this plane's frames, read again from the
        recording as the run's own extraction read them (`neo2p --extract --from`). Returns a Plane, as
        neo2p.extract() does.

        For the run's own ROIs and settings these are the run's F, Fneu and spks. neo2p.extract() over the run's
        data.bin or mov.npy gives the same F but another Fneu (and so spks) for the ROIs near the frame's edge: those
        files hold a value at the pixels the motion correction brought in from outside the frame, which the run
        leaves out of the mean.

        stat: the ROIs, as neo2p.extract()'s; None for this plane's own.
        out: a folder to keep the files in; when None they are read at once and not kept.
        fs, tau: None for the run's own (ops). The other extraction settings are the program's defaults, as a run's
            are (--extract takes no others).
        recording: as frames'. A run with a raw extraction or filters on the signal is refused.
        """
        from ._exe import Neo2pError, has_extract_run
        from ._run import extract_run

        if self.path is None:
            raise FileNotFoundError("extract: these results were not kept (give out=... to keep the files)")
        if not has_extract_run(exe):
            raise Neo2pError("this neo2p program has no --extract --from; a newer one is needed")
        if out is not None and os.path.isdir(_io(out)) and os.path.samefile(_io(out), _io(self.path)):
            raise ValueError("extract: out is this plane's own folder (the run's files would be written over)")
        ops = self.ops
        if recording is None:
            paths = list(ops.get("filelist") or [ops["recording"]])
        else:
            paths = [recording] if isinstance(recording, (str, os.PathLike)) else list(recording)
        options = dict(fs=ops["fs"] if fs is None else fs, tau=ops["tau"] if tau is None else tau, classifier=classifier,
                       threads=threads)
        return extract_run(self.stat if stat is None else stat, paths, self.path.parent, self.index, out, options, exe,
                           verbose, extra_args)

    def correlation_map(self, roi, *, recording=None, threads=None, progress=None, verbose=False, exe=None):
        """The correlation map of one ROI, as the post-process window's Correlation map makes it
        (`neo2p --corr-map`): this plane's frames read again from the recording as frames() reads them, the ROI's
        weighted mean of each (not the run's F: no neuropil taken off, no filter), and Pearson's r of every pixel
        of every plane of the recording with it. Returns a CorrelationMap (maps, frames, names, source).

            m = plane.correlation_map(12)
            m.maps[plane.index]                  # the ROI's own plane, Ly x Lx

        roi: the ROI's number in this plane (its index in stat).
        recording: as frames'. When not given and the run's recording is no longer where the run read it (or cannot
            be opened), the run's data.bin is read instead, with a warning that says why: source says which. That
            takes a data.bin of the run for every plane from plane0 on (run(data_bin=True) with all the planes).
            With a recording given, that recording is read or the call fails.
        threads: how many read at once (None: the program's choice, which also goes by the free memory - the sums
            are then added in another order, and the last digits can differ between calls; threads=1 gives the
            same map each time).
        progress: a function called as progress(stage, done, total); True prints them.
        """
        from ._exe import Neo2pError, has_corr_map, progress_function, run_cli
        from .settings import _CORR_MAP, cell_args

        if self.path is None:
            raise FileNotFoundError("correlation_map: these results were not kept (give out=... to keep the files)")
        if not has_corr_map(exe):
            raise Neo2pError("this neo2p program has no --corr-map; a newer one is needed")
        stat = self.stat
        number = operator.index(roi)
        if not 0 <= number < len(stat):
            raise IndexError(f"ROI {roi}: this plane has {len(stat)}")
        ops = self.ops
        given = recording is not None
        if given:
            paths = [recording] if isinstance(recording, (str, os.PathLike)) else list(recording)
            if not paths:
                raise ValueError("correlation_map: recording is an empty list")
        else:
            paths = list(ops.get("filelist") or [ops["recording"]])
        progress = progress_function(progress)
        with tempfile.TemporaryDirectory(prefix="neo2p-") as tmp:
            # (the ROI as it was read here: the program would read the folder's stat.json, which another program's
            # stat.npy can be newer than)
            one = Path(tmp) / "stat.json"
            with open(one, "w", encoding="utf-8") as f:
                f.write(stat_to_json(stat[number:number + 1]))
            maps, info = Path(tmp) / "maps.npy", Path(tmp) / "info.json"
            args = cell_args(_CORR_MAP, dict(from_run=self.path.parent, plane=self.index, roi=0, stat=one, info=info,
                                             data_bin=not given, threads=threads))
            for more in paths[1:]:
                args += ["--join", more]
            run_cli(["--corr-map", paths[0], maps, *args, "--progress"], exe, verbose, None, progress, True)
            with open(info, encoding="utf-8") as f:
                about = json.load(f)
            result = CorrelationMap(np.load(maps), int(about["frames"]), list(about["planes"]), str(about["source"]))
        if result.source != "recording":
            why = about.get("why") or "the recording was not read"
            warnings.warn(f"correlation_map: read from the run's data.bin (int16, pixels not observed count as 0): {why}",
                          stacklevel=2)
        return result

    def read_all(self):
        """Reads every array there is, stat and ops now (for a folder about to be removed). Returns self."""
        self._mmap = False
        for name in _ARRAYS:
            if self.has(name + ".npy"):
                self._load(name)
        for name in ("stat", "ops"):
            if self.has(name + ".json") or self.has(name + ".npy"):
                getattr(self, name)
        return self

    def __repr__(self):
        return f"Plane({self.index}, {str(self.path) if self.path is not None else None!r})"


for _name in _ARRAYS:
    setattr(Plane, _name, _array(_name))


class Result:
    """A results folder: `planes`, {plane index: Plane} in index order (planes[0] is plane0/), and the run's report."""

    def __init__(self, path, planes, output=""):
        self.path = Path(os.path.abspath(path))
        self.planes = planes
        self.output = output  # what the program printed, for a run made here

    @property
    def log(self):
        """run.txt: what was done, the timings, the warnings."""
        f = _io(self.path / "run.txt")
        if not os.path.isfile(f):
            return ""
        with open(f, encoding="utf-8", errors="replace") as h:
            return h.read()

    def history(self):
        """The earlier results this folder keeps, the newest first: neo2p.history(self)."""
        from ._history import history

        return history(self)

    def postprocess(self, **settings):
        """These results' traces as the post-process window makes them: neo2p.postprocess(self, **settings)."""
        from .post import postprocess

        return postprocess(self, **settings)

    def __len__(self):
        return len(self.planes)

    def __iter__(self):
        """The planes in index order."""
        return iter(self.planes.values())

    def __repr__(self):
        return f"Result({str(self.path)!r}, planes={list(self.planes)})"


def load(path, mmap=False, allow_pickle=True):
    """Opens a results folder: neo2p's OUTDIR, a suite2p folder, or one plane<k> folder.

    mmap: the arrays are mapped from the disk instead of read (np.load's mmap_mode="r").
    allow_pickle: False refuses to read stat.npy / ops.npy (Python pickles, which can run code: suite2p's own
    folders have nothing else, so only open those you trust). neo2p's folders are read from stat.json / ops.json.
    """
    path = Path(path)
    if not os.path.isdir(_io(path)):
        raise FileNotFoundError(f"{path}: not a folder")

    def planes_in(folder):
        found = []
        for name in os.listdir(_io(folder)):
            m = _PLANE.fullmatch(name)
            if m and os.path.isdir(_io(folder / name)):
                found.append((int(m[1]), folder / name))
        return {k: Plane(d, k, mmap, allow_pickle) for k, d in sorted(found)}

    planes = planes_in(path)
    if not planes and os.path.isdir(_io(path / "suite2p")):  # suite2p's save_path0
        planes = planes_in(path / "suite2p")
    if not planes and (_PLANE.fullmatch(path.name) or any(os.path.isfile(_io(path / f)) for f in ("ops.json", "ops.npy", "F.npy"))):
        one = Plane(path, None, mmap, allow_pickle)
        return Result(path.parent, {one.index: one})
    if not planes:
        raise FileNotFoundError(f"{path}: no plane<k> folders")
    return Result(path, planes)
