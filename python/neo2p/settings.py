"""The settings of a run, and the neo2p program's options made from them.

A setting's name is its command-line option's (README: the --run options), with _ for -: "mc_block" is --mc-block.
None (every setting's value in default_settings()) means "not given": the program then uses its own default, which
can depend on the recording, the preset and the detector. Only settings that are not None are passed on.
"""
import difflib
import os

# ---------------------------------------------------------------- how a value becomes arguments


def _text(v):
    if isinstance(v, bool):
        raise TypeError("a number or text is needed, not True / False")
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):  # a numpy scalar
        v = v.item()
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, (int, str)):
        return str(v)
    if isinstance(v, os.PathLike):
        return os.fspath(v)
    raise TypeError(f"a number, text or a path is needed, not {type(v).__name__}")


def _sequence(v, count=None):
    if isinstance(v, (str, bytes)) or not hasattr(v, "__iter__"):
        v = [v]
    items = [_text(x) for x in v]
    if not items or (count is not None and len(items) != count):
        raise TypeError(f"{count} values are needed" if count else "at least one value is needed")
    return ",".join(items)


class _Option:
    """One setting: its flags (all it can produce, for the check against the program) and its arguments."""

    def __init__(self, *flags):
        self.flags = flags

    def args(self, v):
        raise NotImplementedError


class _Value(_Option):  # --flag VALUE
    def args(self, v):
        return [self.flags[0], _text(v)]


class _List(_Option):  # --flag A,B,...
    def __init__(self, flag, count=None):
        super().__init__(flag)
        self.count = count

    def args(self, v):
        return [self.flags[0], _sequence(v, self.count)]


class _Margins(_List):  # --flag A,B,C,D, or "auto"
    def args(self, v):
        return [self.flags[0], "auto"] if isinstance(v, str) and v == "auto" else super().args(v)


class _Flag(_Option):  # True: --flag; False: nothing (the program's default)
    def args(self, v):
        if not isinstance(v, bool):
            raise TypeError("True or False is needed")
        return [self.flags[0]] if v else []


class _Off(_Option):  # False: --no-flag; True: nothing
    def args(self, v):
        if not isinstance(v, bool):
            raise TypeError("True or False is needed")
        return [] if v else [self.flags[0]]


class _OnOff(_Option):  # True: --flag; False: --no-flag (said in so many words, so that it holds against a preset)
    def args(self, v):
        if not isinstance(v, bool):
            raise TypeError("True or False is needed")
        return [self.flags[0] if v else self.flags[1]]


class _Optional(_Option):  # True: --flag; a value: --flag VALUE; False: --flag `off` (or nothing)
    def __init__(self, flag, off=None):
        super().__init__(flag)
        self.off = off

    def args(self, v):
        if v is True:
            return [self.flags[0]]
        if v is False:
            return [self.flags[0], self.off] if self.off else []
        return [self.flags[0], _text(v)]


class _Polygons(_Option):  # --flag X,Y,X,Y,... once per polygon
    def args(self, v):
        # One polygon - its points [(x, y), ...] or flat [x, y, x, y, ...] - or a list of such polygons.
        polygons = [list(p) if hasattr(p, "__iter__") else p for p in v]
        flat = bool(polygons) and not hasattr(polygons[0], "__iter__")
        points = not flat and all(len(p) == 2 and not hasattr(p[0], "__iter__") for p in polygons)
        if flat or points:
            polygons = [polygons]
        out = []
        for polygon in polygons:
            flat = [c for point in polygon for c in (point if hasattr(point, "__iter__") else [point])]
            out += [self.flags[0], _sequence(flat)]
        return out


class _File(_Option):  # --flag WORD PATH
    def __init__(self, flag, word):
        super().__init__(flag)
        self.word = word

    def args(self, v):
        return [self.flags[0], self.word, _text(v)]


# ---------------------------------------------------------------- the tables

# --run's settings by section ("": the top level), in the order they are passed. --preset comes first: the program
# resets the options before it (commands.cpp, runCheck).
_RUN = {
    "": {
        "preset": _Value("--preset"),
        "tau": _Value("--tau"),
        "fs": _Value("--fs"),
        "diameter": _Value("--diameter"),
        "auto": _Flag("--auto"),
        "threads": _Value("--threads"),
    },
    "io": {
        "planes": _List("--planes"),
        "paths": _List("--paths"),
        "channel": _Value("--channel"),
        "planes_by_frame": _Value("--planes-by-frame"),
        "depth": _Value("--depth"),
        "xbin": _Value("--xbin"),
        "rois": _Value("--rois"),
        "keep_binned": _Flag("--keep-binned"),
        "movie": _Flag("--movie"),
        "data_bin": _Flag("--data-bin"),
    },
    "preprocessing": {
        "preprocess": _Value("--preprocess"),
        "preprocess_file": _File("--preprocess", "file"),
        "scan": _Value("--scan"),
        "scan_file": _Value("--scan-file"),
        "scan_frames": _Value("--scan-frames"),
        "scan_kernel": _Value("--scan-kernel"),
        "first_scan_ordinal": _Value("--first-scan-ordinal"),
        "scan_bidirectional": _Optional("--scan-bidirectional", off="no"),
        "scan_forward": _Value("--scan-forward"),
        "scan_fill": _Value("--scan-fill"),
        "denoise_method": _Value("--denoise-method"),
        "denoise_scope": _Value("--denoise-scope"),
        "xy_gaussian": _List("--xy-gaussian", 2),
        "xy_median": _List("--xy-median", 2),
        "time_gaussian": _Value("--time-gaussian"),
        "time_mean": _Value("--time-mean"),
        "time_median": _Value("--time-median"),
        "noise_diagnostics": _Optional("--noise-diagnostics"),
    },
    "registration": {
        "mc": _Value("--mc"),
        "mc_interpolation": _Value("--mc-interpolation"),
        "mc_block": _Value("--mc-block"),
        "mc_block_um": _Flag("--mc-block-um"),
        "mc_method": _Value("--mc-method"),
        "mc_whiten": _Value("--mc-whiten"),
        "mc_sigma": _Value("--mc-sigma"),
        "mc_ref": _Value("--mc-ref"),
        "mc_passes": _Value("--mc-passes"),
        "mc_channel": _Value("--mc-channel"),
        "mc_max_rigid": _Value("--mc-max-rigid"),
        "mc_max_block": _Value("--mc-max-block"),
        "motion_file": _Value("--motion-file"),
        "align_file": _Value("--align-file"),
        "align_ref": _Value("--align-ref"),
    },
    "detection": {
        "cells": _Off("--no-cells"),
        "detector": _Value("--detector"),
        "cnn_device": _Value("--cnn-device"),
        "cnn_weights": _Value("--cnn-weights"),
        "cnn_weights_sha256": _Value("--cnn-weights-sha256"),
        "max_model": _Value("--max-model"),
        "cnn_wand": _OnOff("--cnn-wand", "--no-cnn-wand"),
        "cnn_match_diameter": _OnOff("--cnn-match-diameter", "--no-cnn-match-diameter"),
        "cellpose_image": _Value("--cellpose-image"),
        "cellpose_model": _Value("--cellpose-model"),
        "cellpose_download": _Value("--cellpose-download"),
        "nbins": _Value("--nbins"),
        "bin": _Value("--bin"),
        "threshold": _Value("--threshold"),
        "spatial_scale": _Value("--spatial-scale"),
        "high_pass": _Value("--high-pass"),
        "denoise": _OnOff("--denoise", "--no-denoise"),
        "margins": _Margins("--margins", 4),
        "detect_area": _Polygons("--detect-area"),
        "max_iterations": _Value("--max-iterations"),
        "connected": _Flag("--connected"),
        "soma_threshold": _Value("--soma-threshold"),
        "soma_polarity": _Value("--soma-polarity"),
        "soma_wand": _OnOff("--soma-wand", "--no-soma-wand"),
        "soma_wand_grow": _Flag("--soma-wand-grow"),
        "soma_multiscale": _OnOff("--soma-multiscale", "--no-soma-multiscale"),
        "lccd_threshold": _Value("--lccd-threshold"),
        "min_size": _Value("--min-size"),
        "optimize": _Flag("--optimize"),
        "optimize_trials": _Value("--optimize-trials"),
        "optimize_bins": _Value("--optimize-bins"),
    },
    "extraction": {
        "extract_raw": _Optional("--extract-raw", off="none"),
    },
    "classification": {
        "classifier": _Value("--classifier"),
    },
}

# --run's options that are not settings, and why (the test compares these and _RUN with commands.cpp).
_RUN_OTHER = {
    "--join": "run()'s list of recordings",
    "--progress": "run()'s progress and its clean stop",
    "--filter-scope": "--denoise-scope's other name",
    "--spatial-gauss": "--xy-gaussian's other name",
    "--spatial-median": "--xy-median's other name",
    "--time-gauss": "--time-gaussian's other name",
    "--soma-dark-cores": "--soma-polarity both",
    "--noise-pairs": "--noise-diagnostics N",
}
_RUN_OTHER_PREFIXES = ("--deepcad-",)  # the laboratory build's DeepCAD training: extra_args

# --detect's and --extract's options (commands.cpp, parseCellArgs).
# The models of the neosoma-residual-cnn detector (max_model, --max-model). The first is the default.
MAX_MODELS = ("max-1.0", "max-1.0n", "max-1.1ribo-beta")

_DETECT = {
    "image": _List("--image", 2),
    "crop": _List("--crop", 2),
    "detector": _Value("--detector"),
    "cnn_device": _Value("--cnn-device"),
    "cnn_weights": _Value("--cnn-weights"),
    "cnn_weights_sha256": _Value("--cnn-weights-sha256"),
    "max_model": _Value("--max-model"),
    "cnn_diagnostics": _Flag("--cnn-diagnostics"),
    "cnn_wand": _OnOff("--cnn-wand", "--no-cnn-wand"),
    "cnn_match_diameter": _OnOff("--cnn-match-diameter", "--no-cnn-match-diameter"),
    "cnn_extra_candidates": _Flag("--cnn-extra-candidates"),
    "cellpose_image": _Value("--cellpose-image"),
    "cellpose_model": _Value("--cellpose-model"),
    "cellpose_download": _Value("--cellpose-download"),
    "diameter": _Value("--diameter"),
    "spatial_scale": _Value("--spatial-scale"),
    "threshold": _Value("--threshold"),
    "max_iterations": _Value("--max-iterations"),
    "soma_threshold": _Value("--soma-threshold"),
    "soma_tau_bins": _Value("--soma-tau-bins"),
    "soma_polarity": _Value("--soma-polarity"),
    "soma_wand": _OnOff("--soma-wand", "--no-soma-wand"),
    "soma_wand_grow": _Flag("--soma-wand-grow"),
    "soma_multiscale": _OnOff("--soma-multiscale", "--no-soma-multiscale"),
    "threads": _Value("--threads"),
}
_EXTRACT = {
    "fs": _Value("--fs"),
    "tau": _Value("--tau"),
    "image": _List("--image", 2),
    "classifier": _Value("--classifier"),
    "valid": _Value("--valid"),
    "threads": _Value("--threads"),
}
# --info's and --frames' options (commands.cpp: readArg, framesCheck) and --deconvolve's (deconvolveCheck).
_READ = {
    "planes_by_frame": _Value("--planes-by-frame"),
    "depth": _Value("--depth"),
}
_FRAMES = {
    "plane": _Value("--plane"),
    "z": _Value("--z"),
    "t": _Value("--t"),
    "valid": _Value("--valid"),
    "from_run": _Value("--from"),
}
# --extract --from's own options (commands.cpp: extractRunCheck); the others are --extract's (_EXTRACT).
_EXTRACT_RUN = {
    "from_run": _Value("--from"),
    "plane": _Value("--plane"),
}
# --corr-map's own options (commands.cpp: corrMapCheck); --join and --depth are --info's (_READ).
_CORR_MAP = {
    "from_run": _Value("--from"),
    "plane": _Value("--plane"),
    "roi": _Value("--roi"),
    "stat": _Value("--stat"),
    "info": _Value("--info"),
    "data_bin": _Flag("--data-bin"),
    "threads": _Value("--threads"),
}
# --cluster-map's options (commands.cpp: clusterMapCheck).
_CLUSTER_MAP = {
    "method": _Value("--method"),
    "clusters": _Value("--clusters"),
}
_READ_OTHER = {
    "--join": "open()'s list of recordings",
    "--progress": "frames()'s progress and its clean stop",
}
_DECONVOLVE = {
    "fs": _Value("--fs"),
    "tau": _Value("--tau"),
    "neucoeff": _Value("--neucoeff"),
    "win_baseline": _Value("--win-baseline"),
    "sig_baseline": _Value("--sig-baseline"),
    "threads": _Value("--threads"),
}
_CELLS_OTHER = {
    "--soma-dark-cores": "--soma-polarity both",
    "--noise-reference": "experimental: extra_args",
    "--noise-floor": "experimental: extra_args",
    "--noise-floor-quantile": "experimental: extra_args",
    "--noise-diagnostics": "experimental: extra_args",
    "--raw-selected-scale": "experimental: extra_args",
}

_SECTION_OF = {key: section for section, keys in _RUN.items() for key in keys}


# ---------------------------------------------------------------- the settings


def default_settings():
    """The settings of a run, each None (not given: the program's own default is used).

    A nested dict as suite2p's default_settings(): the top level (preset, tau, fs, diameter, auto, threads) and the
    sections io, preprocessing, registration, detection, extraction, classification. A setting's name is its
    command-line option's with _ for - (README: the --run options, with their defaults):

        s = neo2p.default_settings()
        s["tau"] = 0.7
        s["detection"]["detector"] = "suite2p"
        s["registration"]["mc"] = "rigid"
    """
    out = {key: None for key in _RUN[""]}
    for section, keys in _RUN.items():
        if section:
            out[section] = {key: None for key in keys}
    return out


def _unknown(key, known, where):
    near = difflib.get_close_matches(str(key), list(known), 1)
    return KeyError(f"unknown setting {key!r}{where}" + (f"; did you mean {near[0]!r}?" if near else ""))


def _values(settings, options):
    """The settings given (not None) as {name: value}: `settings` nested (whole or in part), `options` by name alone."""
    out = {}
    for key, value in (settings or {}).items():
        if key in _RUN and key != "":
            if value is None:
                continue
            if not isinstance(value, dict):
                raise TypeError(f"settings[{key!r}] is a section: a dict is needed")
            for k, v in value.items():
                if k not in _RUN[key]:
                    where = f" (it is in {_SECTION_OF[k]!r})" if _SECTION_OF.get(k) else ""
                    raise _unknown(k, _RUN[key], f" in settings[{key!r}]{where}")
                if v is not None:
                    out[k] = v
        elif key in _RUN[""]:
            if value is not None:
                out[key] = value
        else:
            where = f" at the top level (it is in settings[{_SECTION_OF[key]!r}])" if _SECTION_OF.get(key) else ""
            raise _unknown(key, [*_RUN[""], *[s for s in _RUN if s]], where)
    for key, value in options.items():
        if key not in _SECTION_OF:
            raise _unknown(key, _SECTION_OF, "")
        if value is not None:
            out[key] = value
    return out


def _args(table, values):
    out = []
    for key, option in table.items():
        if key in values:
            try:
                out += option.args(values[key])
            except TypeError as e:
                raise TypeError(f"{key}: {e}") from None
    return out


def run_args(settings=None, **options):
    """--run's options for these settings: `settings` (default_settings()'s shape, whole or in part) and settings
    given by name (they win). Raises KeyError for a name that is not a setting."""
    values = _values(settings, options)
    if "preprocess" in values and "preprocess_file" in values:
        raise ValueError("preprocess and preprocess_file: give one")
    return _args({k: o for section in _RUN.values() for k, o in section.items()}, values)


def cell_args(table, options):
    """The options of a command other than --run, from its table (_DETECT, _EXTRACT, _EXTRACT_RUN, _READ, _FRAMES, _CORR_MAP, _CLUSTER_MAP, _DECONVOLVE)."""
    for key in options:
        if key not in table:
            raise _unknown(key, table, "")
    return _args(table, {k: v for k, v in options.items() if v is not None})


# ---------------------------------------------------------------- from suite2p


def settings_from_suite2p(ops, db=None):
    """neo2p's settings from suite2p's: a 1.x `settings` dict (nested; with its `db`) or a 0.14 `ops` dict (flat).

    Returns (settings, skipped). settings: default_settings() with what has the same meaning in neo2p filled in -
    tau, fs, diameter, the registration's nonrigid / block_size (or none), the detection's threshold_scaling,
    spatial_scale, high-pass, denoise, the limit of ROIs, nbins, a classifier in neo2p's .json - and the detector set
    to "suite2p". skipped: {name: why} for what was set but neo2p does not take over; check it. Everything else in
    suite2p's settings (its file reading, batch sizes, ...) is neo2p's own and left alone.
    """
    s = default_settings()
    skipped = {}
    new = isinstance(ops.get("detection"), dict)  # suite2p 1.x
    reg = ops.get("registration", {}) if new else ops
    det = ops.get("detection", {}) if new else ops
    sparsery = det.get("sparsery_settings", {}) if new else ops
    ext = ops.get("extraction", {}) if new else ops
    cls = ops.get("classification", {}) if new else ops
    run = ops.get("run", {}) if new else ops
    db = db or ({} if new else ops)

    for key in ("tau", "fs"):
        if ops.get(key):
            s[key] = float(ops[key])
    d = ops.get("diameter")
    if d is not None:
        d = [float(x) for x in d] if hasattr(d, "__iter__") else [float(d)]
        if len(set(d)) > 1:
            skipped["diameter"] = f"{d}: neo2p takes one diameter (io's xbin makes the pixels square)"
        elif d and d[0] > 0:
            s["diameter"] = d[0]

    if not run.get("do_registration", 1):
        s["registration"]["mc"] = "none"
    elif "nonrigid" in reg:
        s["registration"]["mc"] = "nonrigid" if reg["nonrigid"] else "rigid"
    block = reg.get("block_size")
    if block is not None:
        block = list(block) if hasattr(block, "__iter__") else [block]
        if len(set(block)) > 1:
            skipped["block_size"] = f"{block}: neo2p's blocks are square (mc_block; mc_block_um for square on the sample)"
        elif block:
            s["registration"]["mc_block"] = int(block[0])
    if reg.get("maxregshift", 0.1) != 0.1:
        skipped["maxregshift"] = "a fraction of the image; neo2p's mc_max_rigid is in pixels"

    algorithm = det.get("algorithm", "sparsery") if new else ("sparsery" if ops.get("sparse_mode", True) else "sourcery")
    if algorithm == "sparsery" and not ops.get("anatomical_only", 0):
        s["detection"]["detector"] = "suite2p"
    else:
        skipped["algorithm"] = f"{algorithm}: neo2p's suite2p detector is sparsery"
    if "threshold_scaling" in det:
        s["detection"]["threshold"] = float(det["threshold_scaling"])
    if "spatial_scale" in sparsery:
        s["detection"]["spatial_scale"] = int(sparsery["spatial_scale"])
    high_pass = det.get("highpass_time" if new else "high_pass")
    if high_pass is not None:
        s["detection"]["high_pass"] = int(high_pass)
    if "denoise" in det:
        s["detection"]["denoise"] = bool(det["denoise"])
    nbins = det.get("nbins" if new else "nbinned")
    if nbins:
        s["detection"]["nbins"] = int(nbins)
    # the limit of ROIs: 1.x's max_ROIs; 0.14's sparsery stops at 250 * max_iterations. (neo2p's max_iterations is
    # that limit, not suite2p's count of iterations.)
    if new and sparsery.get("max_ROIs"):
        s["detection"]["max_iterations"] = int(sparsery["max_ROIs"])
    elif not new and ops.get("max_iterations"):
        s["detection"]["max_iterations"] = min(250 * int(ops["max_iterations"]), 1000000)

    neucoeff = ext.get("neuropil_coefficient" if new else "neucoeff", 0.7)
    if neucoeff != 0.7:
        skipped["neuropil_coefficient" if new else "neucoeff"] = f"{neucoeff}: neo2p's is 0.7"
    classifier = cls.get("classifier_path")
    if classifier:
        if str(classifier).lower().endswith(".json"):
            s["classification"]["classifier"] = str(classifier)
        else:
            skipped["classifier_path"] = "suite2p's .npy: make neo2p's .json from it with tools/suite2p_classifier.py"
    for key in ("nplanes", "nchannels"):
        if int(db.get(key, 1) or 1) > 1:
            skipped[key] = (f"{db[key]}: neo2p takes planes and channels from the recording "
                            "(io's planes_by_frame, planes, channel)")
    return s, skipped
