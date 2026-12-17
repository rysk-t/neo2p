"""cluster_map() and PostTable.roi_image() against the neo2p program.

Needs a program that has --cluster-map: set NEO2P_EXE to it; skipped otherwise.
"""
import json
import os
import subprocess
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
NEW = bool(EXE) and neo2p.has_cluster_map()
FS = 30


def groups(sizes=(12, 8, 5), frames=600, seed=0):
    """Rows of len(sizes) kinds, each kind following a signal of its own: the traces and each row's kind."""
    rng = np.random.default_rng(seed)
    t = np.arange(frames)
    shapes = [np.sin(t / 9.0), np.sign(np.sin(t / 31.0)), (t % 50 < 6).astype(float) * 3]
    kind = np.repeat(np.arange(len(sizes)), sizes)
    rng.shuffle(kind)
    traces = np.stack([rng.uniform(1, 3) * shapes[k] + rng.normal(0, 0.2, frames) for k in kind]).astype(np.float32)
    return traces, kind


@unittest.skipUnless(NEW, "set NEO2P_EXE to a neo2p program with --cluster-map")
class ClusterMapTests(unittest.TestCase):

    def test_kinds_are_found(self):
        traces, kind = groups()
        c = neo2p.cluster_map(traces, clusters=3)
        self.assertIsInstance(c, neo2p.ClusterMap)
        self.assertEqual((c.labels.dtype, c.labels.shape), (np.dtype("int32"), (len(kind),)))
        self.assertEqual((c.positions.dtype, c.positions.shape), (np.dtype("float32"), (len(kind),)))
        self.assertEqual(c.clusters, 3)
        self.assertGreaterEqual(c.dims, 2)
        for k in range(3):  # each kind one cluster, and no two the same
            self.assertEqual(len(set(c.labels[kind == k])), 1)
        self.assertEqual(len(set(c.labels)), 3)
        # numbered by size, the largest 0: the kinds were made 12, 8 and 5 rows
        self.assertEqual([int(c.labels[kind == k][0]) for k in range(3)], [0, 1, 2])
        self.assertTrue(np.array_equal(c.positions, c.labels / 2.0))

    def test_the_same_each_time(self):
        traces, _ = groups()
        for method in ("kmeans", "rastermap"):
            a, b = (neo2p.cluster_map(traces, method=method, clusters=5) for _ in range(2))
            self.assertEqual(a.labels.tobytes(), b.labels.tobytes(), method)
            self.assertEqual(a.positions.tobytes(), b.positions.tobytes(), method)
            self.assertEqual(a[2:], b[2:])

    def test_rastermap(self):
        traces, kind = groups(sizes=(20, 15, 12))
        c = neo2p.cluster_map(traces, method="rastermap", clusters=9)
        self.assertEqual(c.clusters, 9)
        self.assertEqual(sorted(set(c.labels)), list(range(9)))
        self.assertTrue(np.allclose(c.positions, c.labels / 8.0))
        for label in range(9):  # a cluster holds one kind
            self.assertEqual(len(set(kind[c.labels == label])), 1)
        # along the line each kind's clusters are together: the kinds change twice
        along = [int(kind[c.labels == label][0]) for label in range(9)]
        self.assertEqual(sum(a != b for a, b in zip(along, along[1:])), 2)

    def test_how_many_when_not_said(self):
        traces, _ = groups(sizes=(20, 15, 12))
        self.assertEqual(neo2p.cluster_map(traces).clusters, 6)
        self.assertEqual(neo2p.cluster_map(traces, method="rastermap").clusters, 30)
        self.assertEqual(neo2p.cluster_map(traces[:4]).clusters, 4)  # fewer rows than the window's start
        some = traces[:8].copy()
        some[3:] = np.nan  # ... of the rows that have a value
        c = neo2p.cluster_map(some)
        self.assertEqual(c.clusters, 3)
        self.assertEqual(sorted(c.labels[:3]), [0, 1, 2])

    def test_a_row_with_no_value_is_left_out(self):
        traces, kind = groups()
        traces[4] = np.nan
        traces[7, :100] = np.nan  # (some of a row missing: the row is still used)
        c = neo2p.cluster_map(traces, clusters=3)
        self.assertEqual(int(c.labels[4]), -1)
        self.assertTrue(np.isnan(c.positions[4]))
        self.assertTrue((np.delete(c.labels, 4) >= 0).all())
        self.assertEqual(int(c.labels[7]), int(c.labels[kind == kind[7]][-1]))

    def test_other_kinds_of_arrays(self):
        traces, _ = groups()
        want = neo2p.cluster_map(traces, clusters=3).labels
        for other in (traces.astype(np.float64), np.asfortranarray(traces), traces.tolist()):
            self.assertEqual(neo2p.cluster_map(other, clusters=3).labels.tobytes(), want.tobytes())

    def test_what_is_refused(self):
        traces, _ = groups()
        for bad in (1, len(traces) + 1, 0):
            with self.assertRaises(ValueError):
                neo2p.cluster_map(traces, clusters=bad)
        with self.assertRaises(ValueError):
            neo2p.cluster_map(traces, method="pca")
        with self.assertRaises(ValueError):
            neo2p.cluster_map(traces[0])
        with self.assertRaises(ValueError):
            neo2p.cluster_map(traces[:1])
        for rows in (0, 1):  # (said as it is: not "clusters must be 2 .. the number of rows")
            with self.assertRaisesRegex(neo2p.Neo2pError, "have a finite value"):
                neo2p.cluster_map(np.where(np.arange(len(traces))[:, None] < rows, traces, np.nan))
        with self.assertRaises(neo2p.Neo2pError):  # more clusters than rows with a value
            neo2p.cluster_map(np.where(np.arange(len(traces))[:, None] < 3, traces, np.nan), clusters=5)

    def test_the_command_by_itself(self):
        traces, _ = groups()
        want = neo2p.cluster_map(traces, method="rastermap", clusters=7)
        with tempfile.TemporaryDirectory(prefix="neo2p-py-test-") as tmp:
            tmp = Path(tmp)
            np.save(tmp / "t.npy", traces)
            out = tmp / "sub" / "out.json"
            base = [str(EXE), "--cluster-map", str(tmp / "t.npy")]
            subprocess.run([*base, str(out), "--method", "rastermap", "--clusters", "7"], check=True, capture_output=True)
            self.assertEqual([p.name for p in out.parent.iterdir()], ["out.json"])  # one file, nothing beside it
            first = json.loads(out.read_text("utf-8"))
            self.assertEqual(first["labels"], want.labels.tolist())
            self.assertEqual((first["method"], first["clusters"], first["rows"], first["frames"], first["left_out"]),
                             ("rastermap", 7, len(traces), traces.shape[1], 0))
            for bad in (["--clusters", "1"], ["--method", "pca"], ["--clusters", "999"], ["--nope"]):
                done = subprocess.run([*base, str(tmp / "bad.json"), *bad], capture_output=True)
                self.assertNotEqual(done.returncode, 0, bad)
                self.assertFalse((tmp / "bad.json").exists(), bad)
            # the traces named as the output: refused, and the traces are as they were
            done = subprocess.run([*base, str(tmp / "t.npy")], capture_output=True)
            self.assertNotEqual(done.returncode, 0)
            self.assertEqual(np.load(tmp / "t.npy").tobytes(), traces.tobytes())
            # a file that cannot be replaced (Windows: open in another program): it stays whole, nothing is left beside it
            before = out.read_bytes()
            with open(out, "rb"):
                done = subprocess.run([*base, str(out), "--clusters", "3"], capture_output=True)
            if done.returncode != 0:
                self.assertEqual(out.read_bytes(), before)
            self.assertEqual([p.name for p in out.parent.iterdir()], ["out.json"])
            # the file named is replaced by a call that succeeds, as --frames' OUT is
            subprocess.run([*base, str(out), "--clusters", "3"], check=True, capture_output=True)
            self.assertEqual(json.loads(out.read_text("utf-8"))["clusters"], 3)
            # a row left out: -1 and null
            some = traces.copy()
            some[2] = np.nan
            np.save(tmp / "n.npy", some)
            subprocess.run([str(EXE), "--cluster-map", str(tmp / "n.npy"), str(out)], check=True, capture_output=True)
            got = json.loads(out.read_text("utf-8"))
            self.assertEqual((got["labels"][2], got["positions"][2], got["left_out"]), (-1, None, 1))
            np.save(tmp / "d.npy", traces.astype(np.float64))
            done = subprocess.run([str(EXE), "--cluster-map", str(tmp / "d.npy"), str(tmp / "bad.json")], capture_output=True)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn(b"float32", done.stderr + done.stdout)


@unittest.skipUnless(NEW and neo2p.has_post(), "set NEO2P_EXE to a neo2p program with --cluster-map and --post-run")
class OfATableTests(unittest.TestCase):
    """A post-process table's rows grouped, and a value a row drawn where the ROIs are."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="neo2p-py-test-")
        cls.root = Path(cls.tmp.name)
        tif = cls.root / "rec.tif"
        synthetic.write_tiff(tif, synthetic.movie())
        cls.res = neo2p.run(tif, cls.root / "out", fs=FS)
        cls.plane = cls.res.planes[0]
        cls.post = neo2p.postprocess(cls.res, rois="all")

    @classmethod
    def tearDownClass(cls):
        del cls.res, cls.plane, cls.post
        cls.tmp.cleanup()

    def test_the_tables_rows(self):
        c = self.post.cluster_map(clusters=3)
        self.assertEqual(c.labels.shape, (len(self.post),))
        self.assertEqual(c.labels.tobytes(), neo2p.cluster_map(self.post.traces, clusters=3).labels.tobytes())
        self.assertEqual(sorted(set(c.labels)), [0, 1, 2])

    def test_each_roi_takes_its_rows_value(self):
        post, stat = self.post, self.plane.stat
        self.assertEqual(len(post), len(stat))
        number = post.rows["roi"].astype(np.float32) + 100  # a value that says which ROI it is of
        image = post.roi_image(number, self.plane)
        self.assertEqual((image.dtype, image.shape), (np.dtype("float32"), (self.plane.ops["Ly"], self.plane.ops["Lx"])))
        covered = np.zeros(image.shape, bool)
        for i, roi in enumerate(stat):
            covered[roi["ypix"], roi["xpix"]] = True
            mine = image[roi["ypix"], roi["xpix"]] == i + 100
            self.assertGreater(mine.mean(), 0.5, i)  # (the rest: pixels another ROI weighs more)
            top = int(np.argmax(roi["lam"]))
            self.assertEqual(image[roi["ypix"][top], roi["xpix"][top]], i + 100)
        self.assertTrue(np.array_equal(np.isfinite(image), covered))

    def test_a_table_in_another_order(self):  # the rows' own ROI numbers are gone by, not their place in the table
        sorted_post = neo2p.postprocess(self.res, rois="all", sort="corr")
        self.assertFalse(np.array_equal(sorted_post.rows["roi"], self.post.rows["roi"]))
        a = self.post.roi_image(self.post.rows["roi"].astype(np.float32), self.plane)
        b = sorted_post.roi_image(sorted_post.rows["roi"].astype(np.float32), self.plane)
        self.assertTrue(np.array_equal(a, b, equal_nan=True))

    def test_some_of_the_rois(self):
        post = self.post  # (every other row of the table: the synthetic recording's ROIs are all cells)
        some = neo2p.PostTable(post.traces[::2], {k: v[::2] for k, v in post.rows.items()}, post.settings)
        self.assertLess(len(some), len(self.plane.stat))
        image = some.roi_image(np.ones(len(some)), self.plane)
        drawn = np.zeros(image.shape, bool)
        for roi in some.rows["roi"]:
            drawn[self.plane.stat[roi]["ypix"], self.plane.stat[roi]["xpix"]] = True
        self.assertTrue(np.array_equal(np.isfinite(image), drawn))

    def test_what_is_not_drawn(self):
        post = self.post
        labels = np.zeros(len(post), np.int32)
        labels[0] = -1  # left out of the clusters
        image = post.roi_image(labels, self.plane)
        first = self.plane.stat[int(post.rows["roi"][0])]
        top = int(np.argmax(first["lam"]))
        self.assertTrue(np.isnan(image[first["ypix"][top], first["xpix"][top]]))
        self.assertEqual(np.nanmax(image), 0)
        values = np.full(len(post), -1.0)  # (numbers that are not whole: below 0 is a value like another)
        values[0] = np.nan
        image = post.roi_image(values, self.plane)
        self.assertTrue(np.isnan(image[first["ypix"][top], first["xpix"][top]]))
        self.assertEqual(np.nanmin(image), -1)
        means = neo2p.postprocess(self.res, plane_mean=True)  # a plane's mean has no ROI
        self.assertTrue(np.isnan(means.roi_image(np.ones(len(means)), self.plane)).all())

    def test_what_is_refused(self):
        with self.assertRaises(ValueError):
            self.post.roi_image(np.zeros(len(self.post) + 1), self.plane)
        with self.assertRaises(TypeError):
            self.post.roi_image(np.zeros(len(self.post)), 0)
        with self.assertRaises(TypeError):
            self.post.roi_image(["a"] * len(self.post), self.plane)

    def test_a_plane_of_other_results_is_refused(self):  # the same recording run again: as many ROIs, numbered alike
        other = neo2p.run(self.root / "rec.tif", self.root / "again", fs=FS).planes[0]
        self.assertEqual(len(other.stat), len(self.plane.stat))
        with self.assertRaisesRegex(ValueError, "the plane is of"):
            self.post.roi_image(np.ones(len(self.post)), other)
        self.assertEqual(self.post.results, self.root / "out")
        here = os.getcwd()  # a table made by a relative path is of that folder wherever the program goes afterwards
        try:
            os.chdir(self.root)
            relative = neo2p.postprocess("out", rois="all")
            opened = neo2p.load("out")  # (and a plane opened by a relative path, its files not read yet)
            os.chdir(self.root / "out")
            self.assertTrue(relative.results.is_absolute())
            self.assertTrue(np.isfinite(relative.roi_image(np.ones(len(relative)), self.plane)).any())
            self.assertEqual((opened.path, opened.planes[0].path), (self.root / "out", self.root / "out" / "plane0"))
            image = relative.roi_image(np.ones(len(relative)), opened.planes[0])
            self.assertTrue(np.array_equal(np.isfinite(image), np.isfinite(self.post.roi_image(np.ones(len(self.post)), self.plane))))
            del opened
        finally:
            os.chdir(here)
        again = neo2p.postprocess(self.root / "again", rois="all")
        self.assertTrue(np.isfinite(again.roi_image(np.ones(len(again)), other)).any())
        earlier = neo2p.history(self.root / "out")[0].load().planes[0]  # (the history's copy of this very run: another folder)
        with self.assertRaises(ValueError):
            self.post.roi_image(np.ones(len(self.post)), earlier)


if __name__ == "__main__":
    unittest.main()
