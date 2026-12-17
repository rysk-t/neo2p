"""A finished run's traces made ready to look at: the table of neo2p's post-process window (`neo2p --post-run`)."""
import csv as _csv
import json
import math
import operator
import os
import tempfile
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ._exe import Neo2pError, has_cluster_map, has_post, run_cli
from .results import Plane, Result, _io
from .settings import _CLUSTER_MAP, cell_args

# postprocess()'s settings: the keys of the program's spec (s2p::post::fromJson in src/s2p_post.cpp), under the same
# names. The program takes no notice of a key it does not know, so only these are passed (test_settings: the two agree).
POST_KEYS = ("plane", "rois", "plane_mean", "signal", "neucoeff", "offset", "dff_floor_noise", "median_frames", "baseline",
             "win_baseline_s", "sig_baseline_frames", "percentile", "percentile_window_s", "smoothing", "smoothing_window_s",
             "smoothing_median_frames", "savgol_order", "scale", "sort", "mix_planes", "clusters")

_INT = ("plane", "roi", "n", "cluster", "dff_floor")


class ClusterMap(NamedTuple):
    """cluster_map()'s result, one value a row of the traces given.

    labels: int32 - the row's cluster, 0 .. clusters - 1; -1 for a row with no finite value (left out). k-means: the
        clusters numbered by size, the largest 0. rastermap: by their place on the line.
    positions: float32 - the cluster's place from 0 to 1 (label / (clusters - 1)), the value the window colours by;
        NaN for a row left out.
    clusters: how many clusters. dims: the principal components the rows were grouped in.
    """
    labels: np.ndarray
    positions: np.ndarray
    clusters: int
    dims: int


def cluster_map(traces, *, method="kmeans", clusters=None, exe=None, verbose=False):
    """The rows of traces grouped by how alike they are, as the post-process window's Cluster map groups the rows it
    shows (`neo2p --cluster-map`). Returns a ClusterMap (labels, positions, clusters, dims).

        post = neo2p.postprocess("out")                      # dF/F, z-scored: what the window shows
        c = neo2p.cluster_map(post.traces)                   # or post.cluster_map()
        image = post.roi_image(c.labels, neo2p.load("out").planes[0])

    Each row is z-scored over at most 1000 time bins and put in its principal components (at most 32); then
    method "kmeans": k-means (the best of 5 starts, a fixed seed);
    method "rastermap": k-means into more clusters, which are then put along one line so that neighbours are alike.
        This follows the idea of Rastermap (Stringer et al.) and is not that algorithm.
    The same traces give the same clusters each time.

    traces: rows x frames (a PostTable's traces, a Plane's F or spks, your own). NaN is ignored.
    clusters: how many, 2 .. rows. None: the window's start - 6 (kmeans) or 30 (rastermap), fewer when there are
        fewer rows with a finite value.

    This is not postprocess()'s own grouping, which is another function of the program:

        postprocess(sort="kmeans")     orders the table's rows; its rows["cluster"]; clusters=None goes by the ROIs
        postprocess(sort="rastermap")  orders the rows; gives no labels
        cluster_map(traces)            leaves the rows as they are; labels and positions; the window's Cluster map

    The two can give different clusters for the same rows.
    """
    a = np.ascontiguousarray(traces, dtype=np.float32)
    if a.ndim != 2 or a.shape[0] < 2 or a.shape[1] < 2:
        raise ValueError(f"cluster_map: rows x frames with 2 or more of each is needed, not {a.shape}")
    if method not in ("kmeans", "rastermap"):
        raise ValueError(f"cluster_map: method {method!r} (kmeans or rastermap)")
    if clusters is not None:
        clusters = operator.index(clusters)
        if not 2 <= clusters <= a.shape[0]:
            raise ValueError(f"cluster_map: clusters={clusters} (2 .. {a.shape[0]}, the rows)")
    if not has_cluster_map(exe):
        raise Neo2pError("this neo2p program has no --cluster-map; a newer one is needed")
    with tempfile.TemporaryDirectory(prefix="neo2p-") as tmp:
        tmp = Path(tmp)
        np.save(tmp / "traces.npy", a)
        run_cli(["--cluster-map", tmp / "traces.npy", tmp / "out.json", *cell_args(_CLUSTER_MAP, dict(method=method, clusters=clusters))],
                exe, verbose)
        with open(tmp / "out.json", encoding="utf-8") as f:
            about = json.load(f)
    labels = np.array(about["labels"], dtype=np.int32)
    positions = np.array([math.nan if x is None else x for x in about["positions"]], dtype=np.float32)
    if labels.shape != (a.shape[0],) or positions.shape != labels.shape:
        raise Neo2pError(f"--cluster-map gave {labels.shape[0]} labels for {a.shape[0]} rows")
    return ClusterMap(labels, positions, int(about["clusters"]), int(about["dims"]))


class PostTable:
    """What postprocess() made.

    traces: rows x frames, float32. A frame that was not there is NaN.
    rows: what each row is, a dict of columns (numpy arrays, one value a row):
        plane (the plane's number), plane_name, roi (the ROI's number in its plane; -1: the plane's mean), cell,
        n (the ROIs in it: 1, or a mean's count), cluster (sort="kmeans"; else -1), dff_floor (its ROIs whose dF/F was
        divided by the noise floor), type (the ROI's, from the curation), coupling (its population coupling; NaN
        where there is none). `pandas.DataFrame(table.rows)` makes a table of them.
    settings: the settings used, every one (the program's settings.json): also fs, frames, the planes, and events_s.
    path: the folder holding traces.npy, rows.csv and settings.json when out= was given, else None.
    results: the results folder the table is of (postprocess() sets it); None for a table put together by hand.
    """

    def __init__(self, traces, rows, settings, path=None, results=None):
        self.traces, self.rows, self.settings, self.path = traces, rows, settings, path
        # (whole: the table is still of that folder after an os.chdir())
        self.results = Path(os.path.abspath(results)) if results is not None else None

    @property
    def fs(self):
        """Frames / s of the traces (the settings' fs)."""
        return float(self.settings["fs"])

    @property
    def time(self):
        """Each frame's time (s): frame / fs, the first 0."""
        return np.arange(self.traces.shape[1]) / self.fs

    def __len__(self):
        return self.traces.shape[0]

    def cluster_map(self, *, method="kmeans", clusters=None, exe=None, verbose=False):
        """cluster_map() of this table's traces: one label and one position a row."""
        return cluster_map(self.traces, method=method, clusters=clusters, exe=exe, verbose=verbose)

    def roi_image(self, values, plane):
        """One value a row of this table, drawn where the rows' ROIs are in a plane: Ly x Lx, float32, NaN where
        there is no ROI drawn. For a cluster map's labels or positions, or any number a row (a response, a
        correlation).

            image = post.roi_image(c.labels, neo2p.load("out").planes[0])

        values: as many as the table has rows, in its order.
        plane: a Plane of the results the table is of (a plane of another folder is refused: its ROIs are others,
            the same numbers or not). Only the table's rows of that plane are drawn, each by its own ROI number -
            so a table that was sorted, or holds some of the ROIs, still colours the right ones.
        Not drawn: a plane's mean (it has no ROI), a row whose value is NaN, and - when the values are whole numbers,
        as labels are - a row whose value is below 0 (left out of the clusters). Where ROIs overlap, a pixel takes
        the value of the ROI that weighs it most (lam).
        """
        if not isinstance(plane, Plane):
            raise TypeError("roi_image: plane is a Plane (neo2p.load(...).planes[k])")
        if self.results is not None and plane.path is not None:
            of = Path(os.path.abspath(plane.path.parent))
            if os.path.normcase(str(of)) != os.path.normcase(str(self.results)):  # (another name of one folder: a link)
                try:
                    same = os.path.samefile(_io(of), _io(self.results))
                except OSError as e:
                    raise ValueError(f"roi_image: whether the plane ({of}) is of the table's results ({self.results}) "
                                     f"cannot be told: {e}") from None
                if not same:
                    raise ValueError(f"roi_image: the plane is of {of}, the table of {self.results}")
        v = np.asarray(values)
        if v.shape != (len(self),):
            raise ValueError(f"roi_image: {len(self)} values are needed, one a row, not {v.shape}")
        whole = np.issubdtype(v.dtype, np.integer)
        if not whole and not np.issubdtype(v.dtype, np.floating):
            raise TypeError(f"roi_image: numbers are needed, not {v.dtype}")
        stat, ops = plane.stat, plane.ops
        image = np.full((int(ops["Ly"]), int(ops["Lx"])), np.nan, np.float32)
        weight = np.zeros(image.shape, np.float32)
        rows = np.flatnonzero((self.rows["plane"] == plane.index) & (self.rows["roi"] >= 0))
        for row in rows:
            value, roi = v[row], int(self.rows["roi"][row])
            if (whole and value < 0) or (not whole and np.isnan(value)):
                continue
            if roi >= len(stat):
                raise ValueError(f"roi_image: the table has ROI {roi} of plane {plane.index}, the plane {len(stat)} ROIs "
                                 "(not the results the table is of?)")
            y, x = np.asarray(stat[roi]["ypix"]), np.asarray(stat[roi]["xpix"])
            lam = np.asarray(stat[roi]["lam"], np.float32)
            over = lam > weight[y, x]
            image[y[over], x[over]] = value
            weight[y[over], x[over]] = lam[over]
        return image

    def __repr__(self):
        s = self.settings
        return f"PostTable({self.traces.shape[0]} rows x {self.traces.shape[1]} frames, {s.get('signal')}, scale {s.get('scale')})"


def _planes(results):
    """The numbers of the planes in a results folder, in the order the program reads them."""
    return [k for k in range(64) if os.path.isfile(_io(results / f"plane{k}" / "ops.json"))]


def _rows(file):
    with open(_io(file), newline="", encoding="utf-8") as f:
        reader = _csv.DictReader(f)
        table = list(reader)
        names = [n for n in (reader.fieldnames or ()) if n != "row"]  # (the header: a table without rows has its columns)
    rows = {}
    for name in names:
        column = [r[name] for r in table]
        if name in _INT:
            rows[name] = np.array([int(v) for v in column], dtype=np.int64)
        elif name == "cell":
            rows[name] = np.array([v == "1" for v in column], dtype=bool)
        elif name == "coupling":
            rows[name] = np.array([float(v) if v else math.nan for v in column], dtype=np.float64)
        else:
            rows[name] = np.array(column, dtype=str)
    return rows


def postprocess(results, *, plane=None, rois=None, plane_mean=None, signal=None, neucoeff=None, offset=None,
                dff_floor_noise=None, median_frames=None, baseline=None, win_baseline_s=None, sig_baseline_frames=None,
                percentile=None, percentile_window_s=None, smoothing=None, smoothing_window_s=None,
                smoothing_median_frames=None, savgol_order=None, scale=None, sort=None, mix_planes=None, clusters=None,
                out=None, csv=False, exe=None, verbose=False):
    """The traces of a finished run as neo2p's post-process window shows and exports them (`neo2p --post-run`):
    each ROI's F / Fneu / spks made into the signal chosen, smoothed, scaled and put in order. Returns a PostTable.

        post = neo2p.postprocess("out", signal="dff", scale="none")
        post.traces                      # rows x frames
        post.rows["plane"], post.rows["roi"], post.rows["cell"]

    The results are only read. A setting left as None is the program's own default, given below in brackets.

    results: the run's folder (the one holding plane0/ ...), or the Result of run() / load().
    plane: one plane's number, as in Result.planes [all the planes].
    rois: "cells", "not_cells" or "all" [cells]. plane_mean: True for each plane's mean of them instead of the ROIs.
    signal: "f", "fneu", "corrected" (F - neucoeff Fneu), "minus_baseline" (that less its baseline F0), "dff"
        (that over F0) or "spikes" [dff].
    neucoeff: the neuropil coefficient [the run's]. offset: what F and Fneu still hold at no light, taken off both [0].
    dff_floor_noise: dF/F's denominator is never less than this many times the ROI's noise [3]; 0: no floor.
    median_frames: a centred median over this many frames before the baseline, against single frames that jump [none].
    baseline: "maximin" (suite2p's), "percentile" or "none" [maximin]. win_baseline_s, sig_baseline_frames: the
        maximin's window (s) and smoothing (frames) [the run's]. percentile [20], percentile_window_s [60; 0: the
        whole trace]: the running percentile's.
    smoothing: "none", "mean" or "savgol" (Savitzky-Golay, savgol_order [3]) over smoothing_window_s [none];
        smoothing_median_frames: a centred median just before it [none].
    scale: "none", "zscore" or "minmax", each trace on its own, last [zscore].
    sort: "default" (plane, ROI number), "corr" (with the plane's mean trace), "rastermap", "kmeans" or "coupling"
        [default]. mix_planes: True to order all the planes' rows together. clusters: how many, for kmeans and
        rastermap [by the number of ROIs].
    out: a folder to keep traces.npy, rows.csv and settings.json in; `traces` is then that file, memory-mapped
        read-only. csv: True for traces.csv there too. Without out nothing is kept.

    The frames are those of the shortest plane in the results, also when one plane is chosen. The table takes 16384
    rows: with more chosen this raises Neo2pError, and one plane at a time is the way.
    """
    given = dict(plane=plane, rois=rois, plane_mean=plane_mean, signal=signal, neucoeff=neucoeff, offset=offset,
                 dff_floor_noise=dff_floor_noise, median_frames=median_frames, baseline=baseline,
                 win_baseline_s=win_baseline_s, sig_baseline_frames=sig_baseline_frames, percentile=percentile,
                 percentile_window_s=percentile_window_s, smoothing=smoothing, smoothing_window_s=smoothing_window_s,
                 smoothing_median_frames=smoothing_median_frames, savgol_order=savgol_order, scale=scale, sort=sort,
                 mix_planes=mix_planes, clusters=clusters)
    root = Path(results.path if isinstance(results, Result) else results)
    there = _planes(root)
    if not there:
        raise FileNotFoundError(f"no results in {root} (the folder holding plane0/ ... is needed)")
    spec = {k: v for k, v in given.items() if v is not None}
    if plane is not None:  # the program counts the planes that are there, in order
        number = operator.index(plane)
        if number not in there:
            raise KeyError(f"plane {number}: the results have {there}")
        spec["plane"] = there.index(number)
    for name in ("plane_mean", "mix_planes"):
        if name in spec:
            spec[name] = bool(spec[name])
    if csv and out is None:
        raise ValueError("csv=True: out=... is needed to keep traces.csv in")
    if csv:
        spec["csv"] = True
    if not has_post(exe):
        raise Neo2pError("this neo2p program has no --post-run; a newer one is needed")
    with tempfile.TemporaryDirectory(prefix="neo2p-") as tmp:
        folder = Path(out) if out is not None else Path(tmp) / "post"
        spec_file = Path(tmp) / "spec.json"
        spec_file.write_text(json.dumps(spec), encoding="utf-8")
        run_cli(["--post-run", root, spec_file, folder], exe, verbose)
        with open(_io(folder / "settings.json"), encoding="utf-8") as f:
            settings = json.load(f)
        if settings.get("rows_truncated"):
            raise Neo2pError(f"more rows were chosen than the table takes ({settings.get('rows')}): the rest would be "
                             "missing. Choose one plane at a time (plane=...)")
        rows = _rows(folder / "rows.csv")
        # in memory unless kept: a file that is mapped cannot be removed (Windows)
        traces = np.load(_io(folder / "traces.npy"), mmap_mode="r") if out is not None else np.load(_io(folder / "traces.npy"))
    return PostTable(traces, rows, settings, Path(out) if out is not None else None, root)
