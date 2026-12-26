"""neo2p from Python: runs the neo2p program and reads its results (suite2p's file formats).

    import neo2p
    res = neo2p.run("recording.tif", "out", tau=0.7)     # neo2p --run
    plane = res.planes[0]
    plane.F, plane.Fneu, plane.spks, plane.iscell, plane.stat, plane.ops, plane.meanImg

    res = neo2p.load("out")                              # results made earlier

    post = neo2p.postprocess("out", signal="dff")        # the traces as the post-process window makes them
    post.traces, post.rows

    rec = neo2p.open("recording.tif")                    # a recording's description and frames, without running
    rec.shape, rec.fs, rec.frames(t=slice(0, 1000))

The neo2p program itself is found on PATH or through the environment variable NEO2P_EXE (find_exe).
"""
from ._exe import Neo2pError, exe_version, find_exe, has_cluster_map, has_corr_map, has_extract_run, has_frames, has_post, has_progress, has_replay
from ._run import deconvolve, detect, extract, run
from ._history import HistoryEntry, history
from .post import ClusterMap, PostTable, cluster_map, postprocess
from .recording import Recording
from .recording import open_recording as open  # neo2p.open; not in __all__: `from neo2p import *` must not hide the built-in
from .results import CorrelationMap, Plane, Result, load
from .settings import default_settings, run_args, settings_from_suite2p

__version__ = "0.9.7.post1"
__all__ = ["ClusterMap", "CorrelationMap", "HistoryEntry", "Neo2pError", "Plane", "PostTable", "Recording", "Result", "cluster_map", "deconvolve", "default_settings", "detect", "exe_version",
           "extract", "find_exe", "has_cluster_map", "has_corr_map", "has_extract_run", "has_frames", "has_post", "has_progress", "has_replay", "history", "load", "postprocess", "run", "run_args",
           "settings_from_suite2p", "__version__"]
