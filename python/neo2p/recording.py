"""A recording opened to read what is in it, without running the pipeline (`neo2p --info`, `neo2p --frames`)."""
import json
import operator
import tempfile
from pathlib import Path

import numpy as np

from ._exe import Neo2pError, has_frames, progress_function, run_cli
from ._run import _is_path
from .results import _io
from .settings import _FRAMES, _READ, cell_args


class Recording:
    """A recording, or several joined in time, as open() gives it.

    T, Z, H, W: frames, Z steps, lines, pixels a line. shape: (T, H, W), what frames() gives of one plane.
    planes: the planes --run makes (dicts: plane, path, channel, delayed, name); frames() takes their index.
    fs: frames / s, None when the recording does not say. um: a pixel's size {"y", "x"}, None when it does not say.
    ad_zero: the value of no light (the first recording's; members has each one's), which frames() leaves in.
    value_shift: the file's values come halved this many times (1 for a DCIMG, else 0).
    members: the recordings in order (dicts: name, file, t0, frames, ad_zero). info: all of `neo2p --info`.
    """

    def __init__(self, paths, options, info, exe=None):
        self.paths, self.info, self._options, self._exe, self._closed = list(paths), info, dict(options), exe, False
        self.T, self.Z, self.H, self.W = (int(info[k]) for k in "TZHW")
        self.shape = (self.T, self.H, self.W)
        self.planes, self.members = info["planes"], info["members"]
        self.fs = info.get("fs")
        self.um = info.get("um") if info.get("scale_known", True) else None
        self.ad_zero = self.members[0]["ad_zero"]
        self.value_shift = int(info.get("value_shift", 0))
        self.note = info.get("note", "")

    def __repr__(self):
        return f"<neo2p.Recording {self.members[0]['name']!r}: {self.T} frames of {self.H} x {self.W}, {len(self.planes)} plane(s)>"

    def __len__(self):
        return self.T

    # Nothing is held open between calls today; `with` and close() are here so that code written now keeps working
    # if a later version keeps the program running.
    def close(self):
        """Ends the reading: frames() then raises. `with neo2p.open(...) as rec:` calls it."""
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _args(self):
        args = cell_args(_READ, self._options)
        for more in self.paths[1:]:
            args += ["--join", more]
        return args

    def frames(self, plane=0, t=None, z=0, *, out=None, valid=False, progress=None, verbose=False):
        """Frames of one plane as int16, n x H x W: the values neo2p reads, not motion-corrected.

        The values are the recording's as they are (ad_zero is not taken off), except that one above 32767 comes as
        32767 and a DCIMG's come halved (value_shift). For motion-corrected frames: a finished run's Plane.frames().

        plane: the index in `planes`. z: the Z step (a Z stack).
        t: which frames - None for all, a slice going forward (slice(0, 1000), slice(None, None, 10)), or one frame's
            number (then H x W is returned).
        out: a .npy file to write them to and keep; the array returned is then that file, memory-mapped read-only
            (for more frames than fit in memory). Without it they are read into memory.
        valid: True to also get which frames are there, `frames, there = rec.frames(..., valid=True)`: a frame the
            acquisition never got (a filled block) is zeros in `frames` and False in `there`.
        progress: as run()'s - a function called as progress("Frames", done, total), or True to print.
        """
        if self._closed:
            raise ValueError("the recording is closed")
        plane, z = operator.index(plane), operator.index(z)
        if not 0 <= plane < len(self.planes):
            raise IndexError(f"plane {plane}: the recording has {len(self.planes)}")
        if not 0 <= z < self.Z:
            raise IndexError(f"z {z}: the recording has {self.Z} Z step(s)")
        args = [*self._args(), *cell_args(_FRAMES, dict(plane=plane, z=z))]
        return read_frames(self.paths[0], args, self.shape, t, out, valid, progress, verbose, self._exe)


def read_frames(path, args, shape, t, out, valid, progress, verbose, exe):
    """`neo2p --frames path FILE *args` for the frames `t` of `shape` (T, H, W): Recording.frames', Plane.frames'."""
    T, H, W = shape
    one = False
    if t is None:
        t = slice(None)
    if isinstance(t, slice):
        start, stop, step = t.indices(T)
        if step < 1:
            raise ValueError("t: a slice going forward is needed")
    else:
        start = operator.index(t)
        start += T if start < 0 else 0
        if not 0 <= start < T:
            raise IndexError(f"frame {t}: there are {T}")
        stop, step, one = start + 1, 1, True
    progress = progress_function(progress)
    n = len(range(start, stop, step))
    if n == 0:  # (the program takes no empty range)
        frames, there = np.zeros((0, H, W), "<i2"), np.zeros(0, bool)
        if out is not None:
            np.save(_io(out), frames)
        return (frames, there) if valid else frames
    with tempfile.TemporaryDirectory(prefix="neo2p-") as tmp:
        file = Path(out) if out is not None else Path(tmp) / "frames.npy"
        which = cell_args(_FRAMES, dict(t=f"{start}:{stop}:{step}", valid=Path(tmp) / "valid.npy" if valid else None))
        run_cli(["--frames", path, file, *args, *which, "--progress"], exe, verbose, None, progress, True)
        # in memory unless kept: a file that is mapped cannot be removed (Windows)
        frames = np.load(_io(file), mmap_mode="r") if out is not None else np.load(_io(file))
        there = np.load(Path(tmp) / "valid.npy").astype(bool) if valid else None
    if one:
        frames, there = frames[0], (bool(there[0]) if valid else None)
    return (frames, there) if valid else frames


def open_recording(path, *, planes_by_frame=None, depth=None, exe=None):
    """Opens a recording to read its description and frames (`neo2p --info`); neo2p.open().

        with neo2p.open("recording.tif") as rec:
            rec.shape, rec.fs, rec.planes
            first = rec.frames(t=slice(0, 1000))        # int16, 1000 x H x W

    path: a recording (TIFF, ND2, DCIMG, the acquisition software's files), a folder of recordings, or a list of
        recordings joined in time - as run() takes it. One recording by itself may also be a Z stack or one image.
    planes_by_frame: the planes its frames cycle through (run()'s planes_by_frame). depth: for a folder, how many
        folders down its recordings are looked for. exe: the neo2p program (find_exe).
    """
    paths = [path] if _is_path(path) else list(path)
    if not paths:
        raise ValueError("no recording given")
    if not has_frames(exe):
        raise Neo2pError("this neo2p program has no --info / --frames; a newer one is needed")
    options = dict(planes_by_frame=planes_by_frame, depth=depth)
    with tempfile.TemporaryDirectory(prefix="neo2p-") as tmp:
        file = Path(tmp) / "info.json"  # a file: what the program prints has its warnings in it too
        args = ["--info", paths[0], file, *cell_args(_READ, options)]
        for more in paths[1:]:
            args += ["--join", more]
        run_cli(args, exe)
        with open(file, encoding="utf-8") as f:
            info = json.load(f)
    return Recording(paths, options, info, exe)
