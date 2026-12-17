"""The earlier results a results folder keeps: OUTDIR/detection_history/, one entry for each run that detected."""
import datetime
import json
import os
import re
import warnings
from pathlib import Path

from .results import Result, _io, load

_SUFFIX = re.compile(r"-(\d+)$")


class HistoryEntry:
    """One entry of a results folder's history: what a run found, kept when the run ended (history()).

    path: the entry's folder. entry: its run.json, all of it.
    created: when it was kept (UTC). mode: "run", "auto-optimize", or "before-restore" (the results as they were
        before the window put an earlier entry back). program: "neo2p" (the command line) or "neo2p-view" (the window).
    settings: the settings of that run, as the window keeps them. build: the program's version and commit.
    planes: each plane's record (plane, detector, rois, cells, ops ...). rois, cells: their totals.
    complete: False for an entry with its settings only, or one that was not written to the end: load() refuses it.
    """

    def __init__(self, path, entry):
        self.path, self.entry = Path(os.path.abspath(path)), entry

    @property
    def created(self):
        """When the entry was kept (a datetime in UTC), or None when the entry does not say."""
        if "created_unix" in self.entry:
            return datetime.datetime.fromtimestamp(int(self.entry["created_unix"]), datetime.timezone.utc)
        text = self.entry.get("created_at_utc")
        try:
            return datetime.datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc)
        except (TypeError, ValueError):  # (not there, or not a time)
            return None

    @property
    def mode(self):
        """"run", "auto-optimize" or "before-restore"."""
        return self.entry.get("mode", "run")

    @property
    def program(self):
        """"neo2p" (the command line) or "neo2p-view" (the window)."""
        return self.entry.get("program")

    @property
    def settings(self):
        """The settings of that run, as the window keeps them (a dict)."""
        return self.entry.get("settings")

    @property
    def build(self):
        """The program's version and commit."""
        return self.entry.get("build")

    @property
    def planes(self):
        """Each plane's record: a list of dicts (plane, detector, rois, cells, ops ...)."""
        return self.entry.get("planes", [])

    @property
    def rois(self):
        """How many ROIs, all planes together."""
        return sum(int(p.get("rois", 0)) for p in self.planes)

    @property
    def cells(self):
        """How many ROIs labelled cells, all planes together."""
        return sum(int(p.get("cells", 0)) for p in self.planes)

    @property
    def detectors(self):
        """The detectors the planes were made with, sorted."""
        return sorted({p.get("detector", "suite2p") for p in self.planes})

    @property
    def complete(self):
        """Whether the entry holds its result files to the end: load() refuses one that does not."""
        return bool(self.entry.get("results_complete", False))

    def load(self, mmap=False):
        """The results of this entry as a Result, read from the entry's own files: nothing is copied or put back,
        and the results folder is left as it is. An entry holds no movie (Plane.movie() and frames() are the
        current results')."""
        if not self.complete:
            raise ValueError(f"{self.path.name}: this entry holds no whole results (its settings only, or it was not written to the end)")
        files = self.entry.get("result_files")
        if not isinstance(files, dict):  # (the window's Restore refuses it too)
            raise ValueError(f"{self.path.name}: this entry has no list of its files")
        for name, size in files.items():
            file = _io(self.path / name)
            if not os.path.isfile(file) or os.path.getsize(file) != int(size):
                raise FileNotFoundError(f"{self.path.name}: {name} is not there as the entry recorded it")
        return load(self.path, mmap=mmap, allow_pickle=False)  # (an entry of neo2p's has stat.json / ops.json)

    def __repr__(self):
        when = self.created.strftime("%Y-%m-%d %H:%M:%S UTC") if self.created else self.path.name
        note = "" if self.complete else ", settings only"
        return f"HistoryEntry({when}, {self.mode}, {'/'.join(self.detectors)}, {self.rois} ROIs / {self.cells} cells{note})"


def history(results):
    """The entries of a results folder's history, the newest first (the window's Detection history).

        for h in neo2p.history("out"):
            print(h.created, h.cells, h.settings["tau"])
        earlier = neo2p.history("out")[1].load()       # what the run before the last found
        earlier.planes[0].F

    results: the run's folder, or the Result of run() / load(). An empty list when it has no history.

    The program keeps an entry at the end of every run that detected (a copy of the result files, not the
    movies), so running into one folder again and again takes room: OUTDIR/detection_history/ can be cleared by
    hand, or from the window. Entries are only read here; putting one back is the window's.
    """
    root = Path(results.path if isinstance(results, Result) else results) / "detection_history"
    if not os.path.isdir(_io(root)):
        return []
    entries = []
    for name in os.listdir(_io(root)):
        file = _io(root / name / "run.json")
        if not os.path.isfile(file):
            continue
        try:
            with open(file, encoding="utf-8") as f:
                entry = json.load(f)
            if not isinstance(entry, dict) or not isinstance(entry.get("planes"), list):
                raise ValueError("not an entry's run.json")
        except (OSError, ValueError) as e:
            warnings.warn(f"neo2p.history: {root / name} is left out: {e}", stacklevel=2)
            continue
        entries.append(HistoryEntry(root / name, entry))

    def order(h):  # as the window lists them: by the time, then by the number after it (entries of one second)
        m = _SUFFIX.search(h.path.name)
        when = h.entry.get("created_at_utc")
        return (when if isinstance(when, str) else "", int(m[1]) if m else 0)

    return sorted(entries, key=order, reverse=True)
