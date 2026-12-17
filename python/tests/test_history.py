"""history(): the entries of OUTDIR/detection_history/. The listing on made-up folders; the reading against the
neo2p program when NEO2P_EXE is set."""
import datetime
import hashlib
import json
import os
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import neo2p  # noqa: E402
import synthetic  # noqa: E402

try:
    EXE = neo2p.find_exe()
except neo2p.Neo2pError:
    EXE = None
FS = 30


def entry(root, name, when, **more):
    folder = root / "detection_history" / name
    folder.mkdir(parents=True)
    j = {"schema_version": 1, "created_at_utc": when, "mode": "run", "program": "neo2p", "results_complete": True,
         "planes": [{"plane": 0, "detector": "neosoma", "rois": 5, "cells": 3}], "result_files": {}}
    j.update(more)
    (folder / "run.json").write_text(json.dumps(j), encoding="utf-8")
    return folder


class ListingTests(unittest.TestCase):
    def test_no_history(self):
        with tempfile.TemporaryDirectory(prefix="neo2p-py-test-") as tmp:
            self.assertEqual(neo2p.history(tmp), [])

    def test_the_newest_first(self):
        with tempfile.TemporaryDirectory(prefix="neo2p-py-test-") as tmp:
            root = Path(tmp)
            entry(root, "20261201T000000Z", "2026-12-01T00:00:00Z")
            entry(root, "20261203T000000Z", "2026-12-03T00:00:00Z")
            entry(root, "20261202T101010Z", "2026-12-02T10:10:10Z")
            entry(root, "20261202T101010Z-2", "2026-12-02T10:10:10Z")   # three of one second: -10 after -2
            entry(root, "20261202T101010Z-10", "2026-12-02T10:10:10Z")
            (root / "detection_history" / "notes").mkdir()                # not an entry: no run.json
            names = [h.path.name for h in neo2p.history(root)]
            self.assertEqual(names, ["20261203T000000Z", "20261202T101010Z-10", "20261202T101010Z-2", "20261202T101010Z",
                                     "20261201T000000Z"])

    def test_an_entry_keeps_its_folder_after_chdir(self):  # (a relative folder was taken from the current one again)
        with tempfile.TemporaryDirectory(prefix="neo2p-py-test-") as tmp:
            root = Path(tmp).resolve()
            entry(root / "out", "20261201T000000Z", "2026-12-01T00:00:00Z")
            (root / "elsewhere").mkdir()
            here = os.getcwd()
            os.chdir(root)
            try:
                h, = neo2p.history("out")
                os.chdir("elsewhere")
                self.assertEqual(h.path, root / "out" / "detection_history" / "20261201T000000Z")
                self.assertTrue((h.path / "run.json").exists())
            finally:
                os.chdir(here)

    def test_what_an_entry_says(self):
        with tempfile.TemporaryDirectory(prefix="neo2p-py-test-") as tmp:
            root = Path(tmp)
            entry(root, "20261202T101010Z", "2026-12-02T10:10:10Z", created_unix=1796206210, mode="auto-optimize",
                  settings={"tau": 0.7}, build={"version": "v0.9.5"},
                  planes=[{"plane": 0, "detector": "neosoma", "rois": 5, "cells": 3}, {"plane": 1, "detector": "suite2p", "rois": 7, "cells": 4}])
            h, = neo2p.history(root)
            self.assertEqual(h.created, datetime.datetime.fromtimestamp(1796206210, datetime.timezone.utc))
            self.assertEqual((h.mode, h.program, h.rois, h.cells, h.detectors), ("auto-optimize", "neo2p", 12, 7, ["neosoma", "suite2p"]))
            self.assertEqual((h.settings, h.build), ({"tau": 0.7}, {"version": "v0.9.5"}))
            self.assertTrue(h.complete)
            self.assertIn("12 ROIs / 7 cells", repr(h))

    def test_the_time_without_created_unix(self):
        with tempfile.TemporaryDirectory(prefix="neo2p-py-test-") as tmp:
            entry(Path(tmp), "20261202T101010Z", "2026-12-02T10:10:10Z")
            h, = neo2p.history(tmp)
            self.assertEqual(h.created, datetime.datetime(2026, 12, 2, 10, 10, 10, tzinfo=datetime.timezone.utc))

    def test_entries_that_cannot_be_loaded(self):
        with tempfile.TemporaryDirectory(prefix="neo2p-py-test-") as tmp:
            root = Path(tmp)
            entry(root, "20261201T000000Z", "2026-12-01T00:00:00Z", results_complete=False)
            gone = entry(root, "20261202T000000Z", "2026-12-02T00:00:00Z", result_files={"plane0/F.npy": 128})
            short = entry(root, "20261203T000000Z", "2026-12-03T00:00:00Z", result_files={"plane0/F.npy": 128})
            (short / "plane0").mkdir()
            (short / "plane0" / "F.npy").write_bytes(b"x" * 100)
            by_name = {h.path.name: h for h in neo2p.history(root)}
            self.assertFalse(by_name["20261201T000000Z"].complete)
            self.assertIn("settings only", repr(by_name["20261201T000000Z"]))
            with self.assertRaises(ValueError):
                by_name["20261201T000000Z"].load()
            with self.assertRaises(FileNotFoundError):
                by_name[gone.name].load()
            with self.assertRaises(FileNotFoundError):
                by_name[short.name].load()

    def test_entries_with_odd_values(self):  # a time that is not text, a whole entry without its list of files
        with tempfile.TemporaryDirectory(prefix="neo2p-py-test-") as tmp:
            root = Path(tmp)
            entry(root, "20261201T000000Z", "2026-12-01T00:00:00Z")
            entry(root, "20261202T000000Z", None)
            entry(root, "20261203T000000Z", 20261203)
            unlisted = entry(root, "20261204T000000Z", "2026-12-04T00:00:00Z", result_files=None)
            listed = neo2p.history(root)
            self.assertEqual(listed[0].path.name, "20261204T000000Z")
            self.assertEqual(len(listed), 4)
            self.assertEqual([h.created is None for h in listed if h.path.name in ("20261202T000000Z", "20261203T000000Z")], [True, True])
            repr(listed)
            with self.assertRaisesRegex(ValueError, "no list of its files"):
                {h.path.name: h for h in listed}[unlisted.name].load()

    def test_a_broken_entry_is_left_out_with_a_warning(self):
        with tempfile.TemporaryDirectory(prefix="neo2p-py-test-") as tmp:
            root = Path(tmp)
            entry(root, "20261201T000000Z", "2026-12-01T00:00:00Z")
            bad = root / "detection_history" / "20261202T000000Z"
            bad.mkdir()
            (bad / "run.json").write_text("{ not json", encoding="utf-8")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                names = [h.path.name for h in neo2p.history(root)]
            self.assertEqual(names, ["20261201T000000Z"])
            self.assertEqual(len(caught), 1)
            self.assertIn("left out", str(caught[0].message))


def digests(folder):
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(folder).rglob("*")) if p.is_file()}


@unittest.skipUnless(EXE, "set NEO2P_EXE to the neo2p program")
class RunTests(unittest.TestCase):
    """Two runs into one folder: the entry of the first holds what the first found."""

    def test_two_runs(self):
        with tempfile.TemporaryDirectory(prefix="neo2p-py-test-") as tmp:
            tmp = Path(tmp)
            synthetic.write_tiff(tmp / "rec.tif", synthetic.movie())
            first = neo2p.run(tmp / "rec.tif", tmp / "out", fs=FS, tau=1.0)
            if not first.history():
                self.skipTest("this neo2p program keeps no detection history")
            F1, spks1 = (np.array(a) for a in (first.planes[0].F, first.planes[0].spks))
            self.assertEqual(len(first.history()), 1)
            del first
            second = neo2p.run(tmp / "rec.tif", tmp / "out", fs=FS, tau=0.3)
            spks2 = np.array(second.planes[0].spks)
            self.assertFalse(np.array_equal(spks1, spks2))  # (another tau: other spikes)
            entries = neo2p.history(tmp / "out")
            self.assertEqual(len(entries), 2)
            new, old = entries
            self.assertGreaterEqual(new.created, old.created)
            self.assertTrue(new.complete and old.complete)
            self.assertEqual((old.mode, old.program, old.rois), ("run", "neo2p", len(F1)))
            self.assertEqual((old.settings["tau"], new.settings["tau"]), (1.0, 0.3))
            before = digests(tmp / "out")
            earlier = old.load().planes[0]
            self.assertEqual(np.array(earlier.F).tobytes(), F1.tobytes())
            self.assertEqual(np.array(earlier.spks).tobytes(), spks1.tobytes())
            self.assertEqual(len(earlier.stat), len(F1))
            self.assertEqual(np.array(new.load().planes[0].spks).tobytes(), spks2.tobytes())
            self.assertEqual(digests(tmp / "out"), before)  # reading changed nothing
            del second, earlier


if __name__ == "__main__":
    unittest.main()
