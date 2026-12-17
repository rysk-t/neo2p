"""open(), Recording.frames() and deconvolve() against the neo2p program, on a small synthetic recording.

Needs a program that has --info (after v0.9.5): set NEO2P_EXE to it; skipped otherwise.
"""
import os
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
NEW = bool(EXE) and neo2p.has_frames()
FS = 30


@unittest.skipUnless(NEW, "set NEO2P_EXE to a neo2p program with --info")
class ReadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="neo2p-py-test-")
        cls.root = Path(cls.tmp.name)
        cls.movie = synthetic.movie()
        cls.tif = cls.root / "rec.tif"
        synthetic.write_tiff(cls.tif, cls.movie)
        cls.rec = neo2p.open(cls.tif)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_description(self):
        rec = self.rec
        self.assertEqual((rec.T, rec.Z, rec.H, rec.W), (*self.movie.shape[:1], 1, *self.movie.shape[1:]))
        self.assertEqual(rec.shape, self.movie.shape)
        self.assertEqual(len(rec), self.movie.shape[0])
        self.assertEqual([(p["plane"], p["path"], p["channel"]) for p in rec.planes], [(0, 0, 0)])
        self.assertIsNone(rec.fs)  # a plain TIFF does not say
        self.assertIsNone(rec.um)
        self.assertEqual(rec.value_shift, 0)
        self.assertEqual(rec.members[0]["frames"], rec.T)
        self.assertEqual(Path(rec.members[0]["file"]), self.tif)
        self.assertIn("frames of", repr(rec))

    def test_frames_are_the_files(self):
        a = self.rec.frames()
        self.assertEqual((a.dtype, a.shape), (np.dtype("<i2"), self.movie.shape))
        self.assertTrue(np.array_equal(a, self.movie))
        self.assertTrue(a.flags.writeable)  # in memory, the caller's own

    def test_which_frames(self):
        for t in (slice(0, 10), slice(5, 300, 7), slice(-3, None), slice(390, 5000), slice(None, None, 100)):
            self.assertTrue(np.array_equal(self.rec.frames(t=t), self.movie[t]), t)
        for t in (0, 17, -1, np.int64(3)):
            one = self.rec.frames(t=t)
            self.assertEqual(one.shape, self.movie.shape[1:])
            self.assertTrue(np.array_equal(one, self.movie[t]), t)
        empty = self.rec.frames(t=slice(10, 10))
        self.assertEqual((empty.shape, empty.dtype), ((0, *self.movie.shape[1:]), np.dtype("<i2")))

    def test_mistakes(self):
        with self.assertRaises(IndexError):
            self.rec.frames(t=len(self.rec))
        with self.assertRaises(IndexError):
            self.rec.frames(plane=1)
        with self.assertRaises(IndexError):
            self.rec.frames(z=1)
        with self.assertRaisesRegex(ValueError, "going forward"):
            self.rec.frames(t=slice(None, None, -1))
        with self.assertRaises(TypeError):
            self.rec.frames(t=1.5)
        with self.assertRaisesRegex(TypeError, "progress"):  # (also for a range of no frame)
            self.rec.frames(t=slice(0, 0), progress="yes")
        with self.assertRaisesRegex(neo2p.Neo2pError, "not found"):
            neo2p.open(self.root / "none.tif")
        with self.assertRaises(ValueError):
            neo2p.open([])

    def test_valid(self):
        frames, there = self.rec.frames(t=slice(0, 20), valid=True)
        self.assertEqual((there.dtype, there.shape), (np.dtype(bool), (20,)))
        self.assertTrue(there.all())
        one, there = self.rec.frames(t=3, valid=True)
        self.assertIs(there, True)
        empty, there = self.rec.frames(t=slice(0, 0), valid=True)
        self.assertEqual(there.shape, (0,))

    def test_valid_is_a_file_of_its_own(self):
        import subprocess

        out = self.root / "one.npy"
        out.write_bytes(b"kept")
        done = subprocess.run([str(EXE), "--frames", str(self.tif), str(out), "--valid", str(out)], capture_output=True)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn(b"same file", done.stderr + done.stdout)
        self.assertEqual(out.read_bytes(), b"kept")
        self.assertEqual([f.name for f in self.root.iterdir() if f.name.startswith("one.npy.")], [])
        if os.name == "nt":  # two names of one file that is not there yet
            done = subprocess.run([str(EXE), "--frames", str(self.tif), str(self.root / "Case.npy"), "--valid",
                                   str(self.root / "case.npy")], capture_output=True)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn(b"same file", done.stderr + done.stdout)
            self.assertEqual([f.name for f in self.root.iterdir() if f.name.lower().startswith("case.npy")], [])

    @unittest.skipUnless(os.name == "nt", "a file open in another program cannot be replaced: Windows")
    def test_the_frames_and_their_flags_are_a_pair(self):
        import subprocess

        out, valid = self.root / "pair.npy", self.root / "pair-valid.npy"
        first = [str(EXE), "--frames", str(self.tif), str(out), "--valid", str(valid)]
        subprocess.run([*first, "--t", "0:4"], check=True, capture_output=True)
        frames, flags = out.read_bytes(), valid.read_bytes()
        with open(valid, "rb"):  # (open elsewhere: the new flags cannot be put in its place)
            done = subprocess.run([*first, "--t", "0:9"], capture_output=True)
        self.assertNotEqual(done.returncode, 0)
        self.assertEqual((out.read_bytes(), valid.read_bytes()), (frames, flags))  # the earlier pair, whole
        self.assertEqual(sorted(f.name for f in self.root.iterdir() if f.name.startswith("pair")), ["pair-valid.npy", "pair.npy"])
        subprocess.run([*first, "--t", "0:9"], check=True, capture_output=True)
        self.assertEqual((np.load(out).shape[0], np.load(valid).shape[0]), (9, 9))
        alone = self.root / "pair-alone.npy"  # no frames before: none after either
        with open(valid, "rb"):
            done = subprocess.run([str(EXE), "--frames", str(self.tif), str(alone), "--valid", str(valid), "--t", "0:4"],
                                  capture_output=True)
        self.assertNotEqual(done.returncode, 0)
        self.assertEqual(np.load(valid).shape[0], 9)
        self.assertEqual([f.name for f in self.root.iterdir() if f.name.startswith("pair-alone")], [])

    def test_commands_at_a_time_into_one_file(self):  # the file is there, whole, one command's, and nothing else
        import subprocess

        folder = self.root / "at-a-time"
        folder.mkdir()
        out = folder / "o.npy"
        for attempt in range(30):
            subprocess.run([str(EXE), "--frames", str(self.tif), str(out), "--t", "0:10"], check=True, capture_output=True)
            running = [subprocess.Popen([str(EXE), "--frames", str(self.tif), str(out), "--t", f"0:{11 + k}", "--valid",
                                         str(folder / f"v{k}.npy")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                       for k in range(6)]
            codes = [p.wait() for p in running]
            self.assertEqual(codes, [0] * 6, attempt)  # (one at a time puts its files in place: none is in another's way)
            self.assertTrue(out.is_file(), (attempt, codes))
            frames = np.load(out).shape[0]
            self.assertIn(frames, range(11, 17), (attempt, codes))
            self.assertEqual(np.load(folder / f"v{frames - 11}.npy").shape[0], frames)
            self.assertEqual([f.name for f in folder.iterdir() if f.suffix != ".npy"], [], (attempt, codes))

    def test_kept_file(self):
        out = self.root / "kept.npy"
        out.write_bytes(b"an earlier file")
        a = self.rec.frames(t=slice(0, 50), out=out)
        self.assertIsInstance(a, np.memmap)
        self.assertFalse(a.flags.writeable)
        self.assertTrue(np.array_equal(a, self.movie[:50]))
        del a
        self.assertTrue(np.array_equal(np.load(out), self.movie[:50]))
        self.assertEqual(sorted(p.name for p in self.root.glob("kept*")), ["kept.npy"])  # nothing half written beside it

    def test_progress(self):
        seen = []
        self.rec.frames(progress=lambda *a: seen.append(a))
        self.assertEqual(seen[0], ("Frames", 0, self.rec.T))
        self.assertTrue(all(stage == "Frames" and total == self.rec.T for stage, done, total in seen))

    def test_a_stopped_read_leaves_the_earlier_file(self):
        class Stop(Exception):
            pass

        def stop(stage, done, total):
            raise Stop

        out = self.root / "stopped.npy"
        np.save(out, np.arange(3))
        # (long enough that the stop is there before the last frame is read: with the 400 frames alone the read was
        # over first about once in a hundred runs, and the file replaced)
        with neo2p.open([self.tif] * 40) as rec:
            with self.assertRaises(Stop):
                rec.frames(out=out, progress=stop)
        self.assertTrue(np.array_equal(np.load(out), np.arange(3)))
        self.assertEqual([f.name for f in self.root.iterdir() if f.name.startswith("stopped.npy.")], [])

    def test_what_an_ended_command_left_is_removed(self):  # after a day, by the next command for the file
        out, valid = self.root / "left.npy", self.root / "left-valid.npy"
        old, new = self.root / "left.npy.0123abcd.new", self.root / "left.npy.89abcdef.new"
        flags, other, aside = self.root / "left-valid.npy.0123abcd.new", self.root / "left.npy.notes.new", self.root / "left.npy.0123abcd.old"
        for f in (old, new, flags, other, aside):
            f.write_bytes(b"x")
        import subprocess
        import time

        long_ago = time.time() - 3 * 86400
        for f in (old, flags, other, aside):
            os.utime(f, (long_ago, long_ago))
        subprocess.run([str(EXE), "--frames", str(self.tif), str(out), "--valid", str(valid), "--t", "0:4"], check=True,
                       capture_output=True)
        self.assertEqual(np.load(out).shape[0], 4)
        self.assertEqual((old.exists(), flags.exists()), (False, False))
        self.assertEqual((new.exists(), other.exists(), aside.exists()), (True, True, True))

    def test_joined(self):
        with neo2p.open([self.tif, self.tif]) as rec:
            self.assertEqual(rec.T, 2 * self.rec.T)
            self.assertEqual([m["t0"] for m in rec.members], [0, self.rec.T])
            T = self.rec.T
            both = np.concatenate([self.movie, self.movie])
            self.assertTrue(np.array_equal(rec.frames(t=slice(T - 5, T + 5)), both[T - 5:T + 5]))
        with self.assertRaisesRegex(ValueError, "closed"):
            rec.frames(t=0)

    def test_one_image(self):  # not a time series: run() refuses it, open() reads it
        tif = self.root / "one.tif"
        synthetic.write_tiff(tif, self.movie[:1])
        with neo2p.open(tif) as rec:
            self.assertEqual((rec.T, rec.Z), (1, 1))
            self.assertTrue(np.array_equal(rec.frames(), self.movie[:1]))
        with self.assertRaisesRegex(neo2p.Neo2pError, "time series only"):
            neo2p.run(tif, self.root / "one-out", fs=FS)

    def test_deconvolve_gives_what_run_gives(self):
        plane = neo2p.run(self.tif, self.root / "out", fs=FS).planes[0]
        spks = neo2p.deconvolve(plane.F, plane.Fneu, fs=FS, tau=plane.ops["tau"])
        self.assertEqual((spks.dtype, spks.shape), (np.dtype("<f4"), plane.F.shape))
        self.assertEqual(spks.tobytes(), np.asarray(plane.spks).tobytes())
        one = neo2p.deconvolve(plane.F[2].astype(float), plane.Fneu[2].astype(float), fs=FS, tau=plane.ops["tau"])
        self.assertEqual(one.shape, plane.F.shape[1:])
        self.assertEqual(one.tobytes(), np.asarray(plane.spks)[2].tobytes())
        other = neo2p.deconvolve(plane.F, plane.Fneu, fs=FS, tau=0.3, neucoeff=0.5)
        self.assertFalse(np.array_equal(other, spks))

    def test_deconvolve_keeps_frames_that_were_not_there(self):
        rng = np.random.default_rng(0)
        F = rng.normal(100, 5, (3, 300)).astype("f4")
        Fneu = rng.normal(50, 2, (3, 300)).astype("f4")
        F[:, 40:43] = np.nan
        Fneu[:, 40:43] = np.nan
        spks = neo2p.deconvolve(F, Fneu, fs=FS, tau=1.0)
        self.assertTrue(np.isnan(spks[:, 40:43]).all())
        self.assertTrue(np.isfinite(np.delete(spks, np.s_[40:43], axis=1)).all())

    def test_deconvolve_mistakes(self):
        F = np.zeros((2, 50), "f4")
        with self.assertRaisesRegex(ValueError, "same shape"):
            neo2p.deconvolve(F, F[:, :40], fs=FS, tau=1)
        with self.assertRaisesRegex(neo2p.Neo2pError, "--tau"):
            neo2p.deconvolve(F, F, fs=FS, tau=0)
        with self.assertRaisesRegex(neo2p.Neo2pError, "sig-baseline"):
            neo2p.deconvolve(F, F, fs=FS, tau=1, sig_baseline=0)


@unittest.skipUnless(bool(EXE) and neo2p.has_replay(), "set NEO2P_EXE to a neo2p program with --frames --from")
class ReplayTests(unittest.TestCase):
    """Plane.frames(): a finished run's frames read again from its recording are its mov.npy."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="neo2p-py-test-")
        cls.root = Path(cls.tmp.name)
        cls.data = cls.root / "data"  # the recording in a folder of its own: nothing else is to appear there
        cls.data.mkdir()
        cls.tif = cls.data / "rec.tif"
        synthetic.write_tiff(cls.tif, synthetic.movie())
        cls.plane = neo2p.run(cls.tif, cls.root / "out", fs=FS, movie=True).planes[0]
        cls.mov = np.array(cls.plane.movie())

    @classmethod
    def tearDownClass(cls):
        del cls.plane
        cls.tmp.cleanup()

    def test_frames_are_the_movie(self):
        a = self.plane.frames()
        self.assertEqual((a.dtype, a.shape), (self.mov.dtype, self.mov.shape))
        self.assertEqual(a.tobytes(), self.mov.tobytes())
        with neo2p.open(self.tif) as rec:  # (and not the recording's own: the synthetic movie moves)
            self.assertFalse(np.array_equal(a, rec.frames()))
        self.assertEqual(sorted(p.name for p in self.data.iterdir()), ["rec.tif"])  # nothing written beside it

    def test_which_frames(self):
        for t in (slice(0, 10), slice(5, 300, 7), slice(-3, None), slice(390, 5000)):
            self.assertTrue(np.array_equal(self.plane.frames(t=t), self.mov[t]), t)
        self.assertTrue(np.array_equal(self.plane.frames(t=-1), self.mov[-1]))
        frames, there = self.plane.frames(t=slice(0, 5), valid=True)
        self.assertTrue(there.all())
        kept = self.plane.frames(t=slice(0, 20), out=self.root / "kept.npy")
        self.assertIsInstance(kept, np.memmap)
        self.assertTrue(np.array_equal(kept, self.mov[:20]))
        del kept
        with self.assertRaises(IndexError):
            self.plane.frames(t=len(self.mov))

    def test_runs_with_other_settings(self):
        for name, options in (("rigid", dict(mc="rigid")), ("none", dict(mc="none")), ("xbin", dict(xbin=2)),
                              ("bicubic", dict(mc_interpolation="bicubic"))):
            plane = neo2p.run(self.tif, self.root / name, fs=FS, movie=True, cells=False, **options).planes[0]
            self.assertEqual(plane.frames().tobytes(), np.array(plane.movie()).tobytes(), name)

    def test_a_run_that_kept_no_movie(self):
        plane = neo2p.run(self.tif, self.root / "no-movie", fs=FS, cells=False).planes[0]
        self.assertFalse(plane.has("mov.npy") or plane.has("data.bin"))
        self.assertEqual(plane.frames().tobytes(), self.mov.tobytes())

    def test_a_session(self):
        plane = neo2p.run([self.tif, self.tif], self.root / "joined", fs=FS, movie=True, cells=False).planes[0]
        T = len(self.mov)
        self.assertEqual(plane.frames(t=slice(T - 5, T + 5)).tobytes(), np.array(plane.movie()[T - 5:T + 5]).tobytes())

    def test_planes_by_frame(self):  # the split is the run's: nothing beside the recording says it
        res = neo2p.run(self.tif, self.root / "split", fs=FS, movie=True, cells=False, planes_by_frame=2)
        self.assertEqual(sorted(res.planes), [0, 1])
        for p in res.planes.values():
            a = p.frames()
            self.assertEqual(a.shape[0], synthetic.movie().shape[0] // 2)
            self.assertEqual(a.tobytes(), np.array(p.movie()).tobytes())
        self.assertEqual(sorted(p.name for p in self.data.iterdir()), ["rec.tif"])
        self.assertEqual(self.plane.frames(t=slice(0, 5)).tobytes(), self.mov[:5].tobytes())  # (and the run not split)

    def test_the_runs_split_whatever_is_chosen_since(self):  # the window keeps a recording's Planes by frame beside it
        data = self.root / "chosen"
        data.mkdir()
        tif = data / "rec.tif"
        synthetic.write_tiff(tif, synthetic.movie())
        split = neo2p.run(tif, self.root / "chosen-split", fs=FS, movie=True, cells=False, planes_by_frame=2)
        whole = neo2p.run(tif, self.root / "chosen-whole", fs=FS, movie=True, cells=False)
        (data / "_cached").mkdir()
        choice = data / "_cached" / "rec_planes_by_frame.json"
        for planes in (1, 2, 3):
            choice.write_text('{"planes": %d}' % planes, encoding="utf-8")
            with neo2p.open(tif) as rec:  # (the choice is read: the recording by itself is split so)
                self.assertEqual(len(rec.planes), planes)
            for res in (split, whole):
                for p in res.planes.values():
                    self.assertEqual(p.frames().tobytes(), np.array(p.movie()).tobytes(), (planes, len(res.planes)))

    def test_another_recording_is_refused(self):
        other = self.root / "other.tif"
        synthetic.write_tiff(other, synthetic.movie()[:100])
        with self.assertRaises(neo2p.Neo2pError):
            self.plane.frames(recording=other)
        with self.assertRaisesRegex(neo2p.Neo2pError, "not found"):
            self.plane.frames(recording=self.root / "gone.tif")

    def test_the_recording_moved(self):
        before, after = self.root / "before", self.root / "after"
        before.mkdir()
        synthetic.write_tiff(before / "rec.tif", synthetic.movie())
        plane = neo2p.run(before / "rec.tif", self.root / "moved-out", fs=FS, cells=False).planes[0]
        before.rename(after)
        with self.assertRaisesRegex(neo2p.Neo2pError, "not found"):  # where the run read it
            plane.frames(t=0)
        self.assertEqual(plane.frames(t=slice(0, 30), recording=after / "rec.tif").tobytes(), self.mov[:30].tobytes())

    def test_a_copy_beside_the_original_is_refused(self):  # the program's rule: the run's own file is still there
        copy = self.root / "copy"
        copy.mkdir()
        (copy / "rec.tif").write_bytes(self.tif.read_bytes())
        with self.assertRaisesRegex(neo2p.Neo2pError, "different file"):
            self.plane.frames(t=0, recording=copy / "rec.tif")

    def test_results_that_were_not_kept(self):
        plane = neo2p.extract(self.plane.stat, self.mov, fs=FS, tau=1.0)
        with self.assertRaises(FileNotFoundError):
            plane.frames()


@unittest.skipUnless(bool(EXE) and neo2p.has_extract_run(), "set NEO2P_EXE to a neo2p program with --extract --from")
class ExtractRunTests(unittest.TestCase):
    """Plane.extract(): the traces over a finished run's frames, read again from its recording, are the run's own."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="neo2p-py-test-")
        cls.root = Path(cls.tmp.name)
        cls.data = cls.root / "data"
        cls.data.mkdir()
        cls.tif = cls.data / "rec.tif"
        synthetic.write_tiff(cls.tif, synthetic.movie())
        cls.plane = neo2p.run(cls.tif, cls.root / "out", fs=FS, movie=True, data_bin=True).planes[0]

    @classmethod
    def tearDownClass(cls):
        del cls.plane
        cls.tmp.cleanup()

    def same(self, a, b, names=("F", "Fneu", "spks")):
        return [n for n in names if np.asarray(getattr(a, n)).tobytes() != np.asarray(getattr(b, n)).tobytes()]

    def test_the_runs_own_traces(self):
        again = self.plane.extract()
        self.assertEqual(self.same(again, self.plane), [])
        self.assertEqual(len(again.stat), len(self.plane.stat))
        self.assertIsNone(again.path)
        self.assertEqual(sorted(p.name for p in self.data.iterdir()), ["rec.tif"])  # nothing written beside it

    def test_a_movie_file_gives_another_neuropil_at_the_edge(self):  # what extract() over the run's frames is for
        for movie in ("mov.npy", "data.bin"):
            over = neo2p.extract(self.plane.stat, self.plane.path / movie, fs=FS, tau=self.plane.ops["tau"])
            self.assertEqual(self.same(over, self.plane, ("F",)), [], movie)
            differ = np.abs(over.Fneu - self.plane.Fneu).max(axis=1) > 0
            self.assertTrue(0 < differ.sum() < len(differ), movie)
            edge = np.array([min(min(s["med"]), self.plane.ops["Ly"] - s["med"][0], self.plane.ops["Lx"] - s["med"][1])
                             for s in self.plane.stat])
            self.assertLess(edge[differ].max(), edge[~differ].min(), movie)  # (the ROIs nearest the edge)

    def test_runs_with_other_settings(self):
        for name, options in (("rigid", dict(mc="rigid")), ("none", dict(mc="none")), ("xbin", dict(xbin=2))):
            plane = neo2p.run(self.tif, self.root / name, fs=FS, **options).planes[0]
            self.assertEqual(self.same(plane.extract(), plane), [], name)

    def test_a_session(self):
        plane = neo2p.run([self.tif, self.tif], self.root / "joined", fs=FS).planes[0]
        self.assertEqual(self.same(plane.extract(), plane), [])

    def test_kept_with_another_tau_and_a_classifier(self):
        kept = self.plane.extract(out=self.root / "kept", tau=0.4, classifier="builtin:suite2p")
        self.assertEqual(self.same(kept, self.plane), ["spks"])
        self.assertEqual(kept.path, self.root / "kept")
        self.assertEqual(kept.iscell.shape, (len(self.plane.stat), 2))
        self.assertTrue(kept.has("F.npy") and kept.has("run.txt"))

    def test_other_rois(self):  # a ROI's own trace does not depend on the others (its neuropil does)
        some = self.plane.extract(self.plane.stat[:4])
        self.assertEqual(some.F.tobytes(), np.asarray(self.plane.F[:4]).tobytes())

    def test_planes_by_frame(self):
        res = neo2p.run(self.tif, self.root / "split", fs=FS, planes_by_frame=2)
        seen = 0
        for plane in res.planes.values():
            if plane.has("F.npy") and len(plane.F):
                self.assertEqual(self.same(plane.extract(), plane), [])
                seen += 1
        self.assertGreater(seen, 0)

    def test_not_into_the_runs_own_folder(self):
        import subprocess

        with self.assertRaisesRegex(ValueError, "own folder"):
            self.plane.extract(out=self.plane.path)
        said = (self.plane.path / "run.txt").read_bytes() if (self.plane.path / "run.txt").is_file() else None
        traces = (self.plane.path / "F.npy").read_bytes()
        done = subprocess.run([str(EXE), "--extract", str(self.plane.path / "stat.json"), str(self.root / "gone.tif"),
                               str(self.plane.path), "--from", str(self.plane.path.parent)], capture_output=True)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn(b"own plane folder", done.stderr + done.stdout)
        self.assertEqual((self.plane.path / "F.npy").read_bytes(), traces)
        self.assertEqual((self.plane.path / "run.txt").read_bytes() if (self.plane.path / "run.txt").is_file() else None, said)

    def test_what_is_refused(self):
        with self.assertRaisesRegex(neo2p.Neo2pError, "not found"):
            self.plane.extract(recording=self.root / "gone.tif")
        filtered = neo2p.run(self.tif, self.root / "filtered", fs=FS, time_gaussian=1, denoise_scope="extract").planes[0]
        with self.assertRaisesRegex(neo2p.Neo2pError, "filters on the signal"):
            filtered.extract()
        with self.assertRaises(FileNotFoundError):  # results that were not kept
            self.plane.extract().extract()


@unittest.skipIf(EXE is None or NEW, "a neo2p program without --info")
class OlderProgramTests(unittest.TestCase):
    def test_a_newer_program_is_asked_for(self):
        with self.assertRaisesRegex(neo2p.Neo2pError, "newer one"):
            neo2p.open("rec.tif")
        with self.assertRaisesRegex(neo2p.Neo2pError, "newer one"):
            neo2p.deconvolve(np.zeros((1, 9)), np.zeros((1, 9)), fs=FS, tau=1)

    def test_a_runs_frames_too(self):
        with tempfile.TemporaryDirectory(prefix="neo2p-py-test-") as tmp:
            tif = Path(tmp) / "rec.tif"
            synthetic.write_tiff(tif, synthetic.movie())
            plane = neo2p.run(tif, Path(tmp) / "out", fs=FS, cells=False).planes[0]
            with self.assertRaisesRegex(neo2p.Neo2pError, "newer one"):
                plane.frames()


if __name__ == "__main__":
    unittest.main()
