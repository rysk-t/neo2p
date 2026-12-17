"""postprocess() against the neo2p program, on a small synthetic recording.

Needs a program that has --post-run (after v0.9.5): set NEO2P_EXE to it; skipped otherwise.
"""
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import neo2p  # noqa: E402
import synthetic  # noqa: E402

try:
    EXE = neo2p.find_exe()
except neo2p.Neo2pError:
    EXE = None
NEW = bool(EXE) and neo2p.has_post()
FS = 30


def digests(folder):
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(folder).rglob("*")) if p.is_file()}


@unittest.skipUnless(NEW, "set NEO2P_EXE to a neo2p program with --post-run")
class PostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="neo2p-py-test-")
        cls.root = Path(cls.tmp.name)
        cls.tif = cls.root / "rec.tif"
        synthetic.write_tiff(cls.tif, synthetic.movie())
        cls.out = cls.root / "out"
        cls.res = neo2p.run(cls.tif, cls.out, fs=FS)
        cls.plane = cls.res.planes[0]
        cls.F, cls.Fneu, cls.spks = (np.array(a) for a in (cls.plane.F, cls.plane.Fneu, cls.plane.spks))
        cls.cell = np.array(cls.plane.iscell)[:, 0] > 0.5
        cls.before = digests(cls.out)

    @classmethod
    def tearDownClass(cls):
        del cls.res, cls.plane
        cls.tmp.cleanup()

    def raw(self, **settings):
        return neo2p.postprocess(self.out, rois="all", scale="none", **settings)

    def test_the_plain_signals_are_the_runs_traces(self):
        self.assertGreater(len(self.F), 3)
        for signal, want in (("f", self.F), ("fneu", self.Fneu), ("spikes", self.spks)):
            post = self.raw(signal=signal)
            self.assertEqual((post.traces.dtype, post.traces.shape), (np.dtype("<f4"), want.shape), signal)
            self.assertTrue(np.array_equal(post.traces, want), signal)
            self.assertTrue(np.array_equal(post.rows["roi"], np.arange(len(want))), signal)
        neucoeff = float(self.plane.ops["neucoeff"])
        self.assertTrue(np.allclose(self.raw(signal="corrected").traces, self.F - neucoeff * self.Fneu, rtol=1e-5, atol=1e-3))
        self.assertTrue(np.allclose(self.raw(signal="corrected", neucoeff=0.5).traces, self.F - 0.5 * self.Fneu, rtol=1e-5, atol=1e-3))

    def test_defaults(self):
        post = neo2p.postprocess(self.out)  # the cells' dF/F, each z-scored
        s = post.settings
        self.assertEqual((s["signal"], s["baseline"], s["scale"], s["rois"], s["sort"]), ("dff", "maximin", "zscore", "cells", "default"))
        self.assertEqual(len(post), int(self.cell.sum()))
        self.assertTrue(np.array_equal(post.rows["roi"], np.flatnonzero(self.cell)))
        self.assertTrue(post.rows["cell"].all())
        self.assertTrue(np.allclose(post.traces.mean(axis=1), 0, atol=1e-3))
        self.assertTrue(np.allclose(post.traces.std(axis=1), 1, atol=1e-2))
        self.assertEqual(post.fs, FS)
        self.assertEqual(len(post.time), post.traces.shape[1])
        self.assertAlmostEqual(post.time[1], 1 / FS)
        self.assertIsNone(post.path)
        self.assertIn("rows", repr(post))

    def test_rows(self):
        rows = self.raw(signal="f").rows
        self.assertEqual(set(rows), {"plane", "plane_name", "roi", "cell", "n", "cluster", "dff_floor", "type", "coupling"})
        n = len(self.F)
        for name, column in rows.items():
            self.assertEqual(column.shape, (n,), name)
        self.assertTrue(np.array_equal(rows["cell"], self.cell))
        self.assertTrue((rows["plane"] == 0).all() and (rows["n"] == 1).all() and (rows["cluster"] == -1).all())
        self.assertEqual(rows["coupling"].dtype, np.float64)
        self.assertTrue(np.isfinite(rows["coupling"]).all())
        self.assertEqual(rows["plane_name"].dtype.kind, "U")

    def test_choices(self):
        not_cells = neo2p.postprocess(self.out, rois="not_cells", scale="none", signal="f")
        self.assertEqual(len(not_cells), int((~self.cell).sum()))
        mean = neo2p.postprocess(self.out, rois="all", plane_mean=True, scale="none", signal="f")
        self.assertEqual((len(mean), int(mean.rows["roi"][0]), int(mean.rows["n"][0])), (1, -1, len(self.F)))
        self.assertTrue(np.isnan(mean.rows["coupling"][0]))
        self.assertTrue(np.allclose(mean.traces[0], self.F.mean(axis=0), rtol=1e-4))
        clustered = self.raw(signal="f", sort="kmeans", clusters=2)
        self.assertEqual(set(clustered.rows["cluster"].tolist()), {0, 1})
        self.assertEqual(sorted(clustered.rows["roi"].tolist()), list(range(len(self.F))))
        self.assertTrue(np.array_equal(clustered.traces, self.F[clustered.rows["roi"]]))  # each row is its ROI's
        by_coupling = self.raw(signal="f", sort="coupling").rows["coupling"]
        self.assertTrue((np.diff(by_coupling) <= 0).all())
        smooth = self.raw(signal="f", smoothing="mean", smoothing_window_s=1.0).traces
        self.assertLess(np.abs(np.diff(smooth, axis=1)).mean(), np.abs(np.diff(self.F, axis=1)).mean())
        self.assertEqual(self.raw(signal="f", plane=0).traces.shape, self.F.shape)
        self.assertEqual(self.res.postprocess(rois="all", scale="none", signal="f").traces.tobytes(), self.F.tobytes())

    def test_kept(self):
        out = self.root / "kept"
        post = neo2p.postprocess(self.out, rois="all", scale="none", signal="f", out=out, csv=True)
        self.assertEqual(post.path, out)
        self.assertIsInstance(post.traces, np.memmap)
        self.assertTrue(np.array_equal(post.traces, self.F))
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["rows.csv", "settings.json", "traces.csv", "traces.npy"])
        del post

    def test_mistakes(self):
        with self.assertRaises(TypeError):
            neo2p.postprocess(self.out, signl="dff")
        with self.assertRaisesRegex(neo2p.Neo2pError, "unknown signal"):
            neo2p.postprocess(self.out, signal="df/f")
        with self.assertRaises(KeyError):
            neo2p.postprocess(self.out, plane=3)
        with self.assertRaises(FileNotFoundError):
            neo2p.postprocess(self.root)  # the folder of the recording, not of results
        with self.assertRaises(ValueError):
            neo2p.postprocess(self.out, csv=True)
        with self.assertRaises(neo2p.Neo2pError):
            neo2p.postprocess(self.out, percentile=150)

    def test_more_rows_than_the_table_takes(self):  # 16384: an error, not a table with rows left out
        import json
        import shutil

        big = self.root / "big" / "plane0"
        big.mkdir(parents=True)
        n = len(self.F)
        times = 16385 // n + 1
        for name in ("F.npy", "Fneu.npy", "spks.npy", "iscell.npy"):
            np.save(big / name, np.tile(np.load(self.out / "plane0" / name), (times, 1)))
        stat = json.loads((self.out / "plane0" / "stat.json").read_text("utf-8"))
        self.assertIsInstance(stat, list)
        (big / "stat.json").write_text(json.dumps(stat * times), encoding="utf-8")
        shutil.copy(self.out / "plane0" / "ops.json", big / "ops.json")
        with self.assertRaisesRegex(neo2p.Neo2pError, "more rows"):
            neo2p.postprocess(big.parent, rois="all", signal="f", scale="none")
        mean = neo2p.postprocess(big.parent, rois="all", signal="f", scale="none", plane_mean=True)  # one row: fine
        self.assertEqual(int(mean.rows["n"][0]), n * times)

    def test_zz_the_results_were_only_read(self):  # (after the others)
        self.assertEqual(digests(self.out), self.before)


@unittest.skipUnless(NEW, "set NEO2P_EXE to a neo2p program with --post-run")
class PlaneNumberTests(unittest.TestCase):
    """`plane` is the plane's number, also where the results do not start at plane0."""

    def test_planes_by_number(self):
        with tempfile.TemporaryDirectory(prefix="neo2p-py-test-") as tmp:
            tmp = Path(tmp)
            synthetic.write_tiff(tmp / "rec.tif", synthetic.movie())
            res = neo2p.run(tmp / "rec.tif", tmp / "out", fs=FS, planes_by_frame=2)
            self.assertEqual(sorted(res.planes), [0, 1])
            (tmp / "out" / "plane0").rename(tmp / "out" / "plane5")  # the results of planes 1 and 5
            F = {k: np.load(tmp / "out" / f"plane{k}" / "F.npy") for k in (1, 5)}
            del res
            for k in (1, 5):
                post = neo2p.postprocess(tmp / "out", plane=k, rois="all", scale="none", signal="f")
                self.assertTrue((post.rows["plane"] == k).all(), k)
                self.assertTrue(np.array_equal(post.traces, F[k][:, :post.traces.shape[1]]), k)
            both = neo2p.postprocess(tmp / "out", rois="all", scale="none", signal="f")
            self.assertEqual(sorted(set(both.rows["plane"].tolist())), [1, 5])
            with self.assertRaises(KeyError):
                neo2p.postprocess(tmp / "out", plane=0)


class RowsFileTests(unittest.TestCase):
    def test_a_table_without_rows_has_its_columns(self):
        from neo2p import post

        with tempfile.TemporaryDirectory(prefix="neo2p-py-test-") as tmp:
            file = Path(tmp) / "rows.csv"
            file.write_text("row,plane,roi,cell,coupling,plane_name\n", encoding="utf-8")
            rows = post._rows(file)
            self.assertEqual(list(rows), ["plane", "roi", "cell", "coupling", "plane_name"])
            self.assertEqual({len(v) for v in rows.values()}, {0})
            self.assertEqual((rows["roi"].dtype, rows["cell"].dtype, rows["coupling"].dtype), (np.int64, bool, np.float64))


@unittest.skipIf(EXE is None or NEW, "a neo2p program without --post-run")
class OlderProgramTests(unittest.TestCase):
    def test_a_newer_program_is_asked_for(self):
        with tempfile.TemporaryDirectory(prefix="neo2p-py-test-") as tmp:
            (Path(tmp) / "plane0").mkdir()
            (Path(tmp) / "plane0" / "ops.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(neo2p.Neo2pError, "newer one"):
                neo2p.postprocess(tmp)


if __name__ == "__main__":
    unittest.main()
