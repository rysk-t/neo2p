"""Plane.correlation_map() against the neo2p program, on a small synthetic recording.

Needs a program that has --corr-map: set NEO2P_EXE to it; skipped otherwise.
"""
import subprocess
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


def by_hand(frames, roi):
    """Pearson's r of every pixel with the ROI's weighted mean, from frames (n x Ly x Lx) - what the program computes
    from the same frames before they are rounded."""
    x = frames.astype(np.float64)
    lam = np.asarray(roi["lam"], np.float64)
    seed = (x[:, roi["ypix"], roi["xpix"]] * lam).sum(1) / lam.sum()
    x = x - x.mean(0)
    seed = seed - seed.mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.tensordot(seed, x, axes=1) / np.sqrt((seed ** 2).sum() * (x ** 2).sum(0))


@unittest.skipUnless(bool(EXE) and neo2p.has_corr_map(), "set NEO2P_EXE to a neo2p program with --corr-map")
class CorrelationMapTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="neo2p-py-test-")
        cls.root = Path(cls.tmp.name)
        cls.data = cls.root / "data"  # the recording in a folder of its own: nothing else is to appear there
        cls.data.mkdir()
        cls.tif = cls.data / "rec.tif"
        synthetic.write_tiff(cls.tif, synthetic.movie())
        cls.plane = neo2p.run(cls.tif, cls.root / "out", fs=FS).planes[0]
        cls.roi = int(np.argmax([len(s["ypix"]) for s in cls.plane.stat]))  # a large one: well inside a cell
        cls.map = cls.plane.correlation_map(cls.roi, threads=1)

    @classmethod
    def tearDownClass(cls):
        del cls.plane
        cls.tmp.cleanup()

    def test_what_comes_back(self):
        m, ops = self.map, self.plane.ops
        self.assertIsInstance(m, neo2p.CorrelationMap)
        self.assertEqual((m.maps.dtype, m.maps.shape), (np.dtype("float32"), (1, ops["Ly"], ops["Lx"])))
        self.assertEqual((m.frames, len(m.names), m.source), (ops["nframes"], 1, "recording"))
        r = m.maps[np.isfinite(m.maps)]
        self.assertGreater(r.size, 0.9 * m.maps.size)
        self.assertTrue((np.abs(r) <= 1 + 1e-6).all())
        self.assertEqual(sorted(p.name for p in self.data.iterdir()), ["rec.tif"])  # nothing written beside it

    def test_the_rois_own_pixels_go_with_it(self):
        stat, r = self.plane.stat, self.map.maps[0]
        own = np.nanmean(r[stat[self.roi]["ypix"], stat[self.roi]["xpix"]])
        self.assertGreater(own, 0.5)
        yy, xx = np.mgrid[0:r.shape[0], 0:r.shape[1]]
        med = stat[self.roi]["med"]
        far = np.hypot(yy - med[0], xx - med[1]) > 40
        self.assertLess(np.nanmedian(np.abs(r[far])), 0.2)

    def test_as_worked_out_by_hand(self):  # from the same frames, rounded to int16: all but the last digits
        frames = self.plane.frames()
        want = by_hand(frames, self.plane.stat[self.roi])
        got = self.map.maps[0]
        inside = np.zeros(got.shape, bool)
        inside[8:-8, 8:-8] = True  # (the edge: pixels the correction brought in are left out by the program, 0 in frames)
        both = inside & np.isfinite(got) & np.isfinite(want)
        self.assertGreater(both.mean(), 0.7)
        self.assertLess(np.abs(got[both] - want[both]).max(), 0.01)

    def test_the_same_each_time_with_one_thread(self):
        again = self.plane.correlation_map(self.roi, threads=1)
        self.assertEqual(again.maps.tobytes(), self.map.maps.tobytes())
        self.assertEqual(again[1:], self.map[1:])
        more = self.plane.correlation_map(self.roi)  # (the program's choice of threads: the same but for the last digits)
        self.assertLess(np.nanmax(np.abs(more.maps - self.map.maps)), 1e-4)

    def test_another_roi_another_map(self):
        other = (self.roi + 1) % len(self.plane.stat)
        m = self.plane.correlation_map(other, threads=1)
        self.assertFalse(np.array_equal(m.maps, self.map.maps, equal_nan=True))
        stat = self.plane.stat
        self.assertGreater(np.nanmean(m.maps[0][stat[other]["ypix"], stat[other]["xpix"]]), 0.3)

    def test_progress(self):
        seen = []
        self.plane.correlation_map(self.roi, progress=lambda *a: seen.append(a))
        stages = [s for s, _, _ in seen]
        self.assertIn("Correlation map: reading frames", stages)
        done = [d for s, d, t in seen if s == "Correlation map: reading frames"]
        self.assertEqual(done, sorted(done))

    def test_a_roi_that_is_not_there(self):
        with self.assertRaises(IndexError):
            self.plane.correlation_map(len(self.plane.stat))
        with self.assertRaises(TypeError):  # (not rounded to a ROI that was not meant)
            self.plane.correlation_map(1.7)
        with self.assertRaises(ValueError):
            self.plane.correlation_map(0, recording=[])
        self.assertEqual(self.plane.correlation_map(np.int64(self.roi), threads=1).maps.tobytes(), self.map.maps.tobytes())
        out = self.root / "none.npy"
        done = subprocess.run([str(EXE), "--corr-map", str(self.tif), str(out), "--from", str(self.root / "out"), "--roi", "9999"],
                              capture_output=True)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn(b"--roi 9999", done.stderr + done.stdout)
        self.assertFalse(out.exists())
        done = subprocess.run([str(EXE), "--corr-map", str(self.tif), str(out), "--from", str(self.root / "out"), "--roi", "0",
                               "--plane", "3"], capture_output=True)
        self.assertNotEqual(done.returncode, 0)
        self.assertFalse(out.exists())

    def test_the_command_by_itself(self):  # the run's own stat.json, and the two files as a pair
        out, info = self.root / "cli.npy", self.root / "cli.json"
        base = [str(EXE), "--corr-map", str(self.tif), str(out), "--from", str(self.root / "out"), "--roi", str(self.roi), "--threads", "1"]
        subprocess.run([*base, "--info", str(info)], check=True, capture_output=True)
        self.assertEqual(np.load(out).tobytes(), self.map.maps.tobytes())
        self.assertIn('"source": "recording"', info.read_text("utf-8"))
        done = subprocess.run([*base, "--info", str(out)], capture_output=True)  # one file named for both
        self.assertNotEqual(done.returncode, 0)
        self.assertIn(b"the same file", done.stderr + done.stdout)
        self.assertEqual(np.load(out).tobytes(), self.map.maps.tobytes())
        before = info.read_bytes()
        with open(info, "rb"):  # (Windows: open in another program, it cannot be replaced)
            done = subprocess.run([*base[:3], str(out), *base[4:-2], "--roi", "0", "--info", str(info)], capture_output=True)
        if done.returncode != 0:  # the earlier pair stays a pair
            self.assertEqual(np.load(out).tobytes(), self.map.maps.tobytes())
            self.assertEqual(info.read_bytes(), before)
        self.assertEqual(sorted(f.name for f in self.root.iterdir() if f.name.startswith("cli.")), ["cli.json", "cli.npy"])

    def test_another_recording_is_refused(self):
        other = self.root / "other.tif"
        synthetic.write_tiff(other, synthetic.movie()[:100])
        with self.assertRaises(neo2p.Neo2pError):
            self.plane.correlation_map(self.roi, recording=other)
        with self.assertRaisesRegex(neo2p.Neo2pError, "not found"):
            self.plane.correlation_map(self.roi, recording=self.root / "gone.tif")

    def test_the_planes_are_the_recordings(self):
        res = neo2p.run(self.tif, self.root / "split", fs=FS, planes_by_frame=2)
        self.assertEqual(sorted(res.planes), [0, 1])
        plane = res.planes[1]
        self.assertGreater(len(plane.stat), 0)
        m = plane.correlation_map(0, threads=1)
        self.assertEqual((m.maps.shape[0], len(m.names), m.frames), (2, 2, plane.ops["nframes"]))
        own = m.maps[1][plane.stat[0]["ypix"], plane.stat[0]["xpix"]]
        self.assertGreater(np.nanmean(own), 0.3)


@unittest.skipUnless(bool(EXE) and neo2p.has_corr_map(), "set NEO2P_EXE to a neo2p program with --corr-map")
class WithoutTheRecordingTests(unittest.TestCase):
    """The recording gone: the run's data.bin when it kept one, said so; else nothing."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="neo2p-py-test-")
        self.root = Path(self.tmp.name)
        (self.root / "data").mkdir()
        self.tif = self.root / "data" / "rec.tif"
        synthetic.write_tiff(self.tif, synthetic.movie())

    def tearDown(self):
        self.tmp.cleanup()

    def test_data_bin(self):
        plane = neo2p.run(self.tif, self.root / "out", fs=FS, data_bin=True).planes[0]
        roi = int(np.argmax([len(s["ypix"]) for s in plane.stat]))
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # the recording is there: it is read, and nothing is said
            first = plane.correlation_map(roi, threads=1)
        self.assertEqual(first.source, "recording")
        self.tif.rename(self.root / "data" / "moved.tif")
        with self.assertWarnsRegex(UserWarning, "data.bin.*not found: .*rec.tif"):
            m = plane.correlation_map(roi, threads=1)
        self.assertEqual((m.source, m.maps.shape, m.frames), ("data.bin", first.maps.shape, first.frames))
        inside = np.zeros(m.maps.shape[1:], bool)
        inside[8:-8, 8:-8] = True
        both = inside & np.isfinite(m.maps[0]) & np.isfinite(first.maps[0])
        self.assertLess(np.abs(m.maps[0][both] - first.maps[0][both]).max(), 0.01)  # (rounded to int16: the last digits)
        with self.assertRaisesRegex(neo2p.Neo2pError, "not found"):  # a recording named is read, or nothing is
            plane.correlation_map(roi, recording=self.tif)
        self.tif.write_bytes(b"not a recording")  # there, and cannot be opened: the warning says that, not "not found"
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            again = plane.correlation_map(roi, threads=1)
        self.assertEqual(again.maps.tobytes(), m.maps.tobytes())
        self.assertEqual(len(said), 1)
        self.assertNotIn("not found", str(said[0].message))
        self.assertIn("data.bin", str(said[0].message))

    def test_no_data_bin(self):
        plane = neo2p.run(self.tif, self.root / "out", fs=FS).planes[0]
        self.tif.rename(self.root / "data" / "moved.tif")
        with self.assertRaisesRegex(neo2p.Neo2pError, "not found"):
            plane.correlation_map(0)


if __name__ == "__main__":
    unittest.main()
