"""Reading results folders, and finding the program (no neo2p program needed)."""
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import neo2p  # noqa: E402
from neo2p.results import _io, stat_from_json, stat_to_json  # noqa: E402


def make_plane(folder, rois=3, frames=5, files="json npy"):
    """A plane folder; files: which of stat / ops' .json and .npy are written."""
    folder = Path(folder)
    os.makedirs(_io(folder))
    for name in ("F", "Fneu", "spks"):
        np.save(_io(folder / (name + ".npy")), np.arange(rois * frames, dtype="<f4").reshape(rois, frames))
    np.save(_io(folder / "iscell.npy"), np.array([[1, 0.9], [0, 0.1], [1, 0.7]][:rois], dtype="<f8"))
    np.save(_io(folder / "meanImg.npy"), np.zeros((4, 6), "<f4"))
    ops = {"Ly": 4, "Lx": 6, "nframes": frames, "neucoeff": 0.5}
    if "npy" in files:
        stat = np.empty(rois, dtype=object)
        for i in range(rois):
            stat[i] = {"xpix": np.array([i]), "ypix": np.array([i]), "lam": np.array([1.0], "<f4"), "source": "npy"}
        np.save(_io(folder / "stat.npy"), stat)
        np.save(_io(folder / "ops.npy"), dict(ops, source="npy"))
    if "json" in files:
        rois_json = [{"xpix": [i], "ypix": [i], "lam": [1.0], "overlap": [False], "snr": None, "soma_score": 0.5,
                      "med": [i, i], "source": "json"} for i in range(rois)]
        with open(_io(folder / "stat.json"), "w", encoding="utf-8") as f:
            json.dump(rois_json, f)
        with open(_io(folder / "ops.json"), "w", encoding="utf-8") as f:
            json.dump(dict(ops, source="json"), f)


class LoadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="neo2p-py-test-")
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_planes_by_index(self):
        for k in (10, 2):
            make_plane(self.root / f"plane{k}")
        (self.root / "run.txt").write_text("done\n", "utf-8")
        res = neo2p.load(self.root)
        self.assertEqual(list(res.planes), [2, 10])
        self.assertEqual([p.index for p in res], [2, 10])
        self.assertEqual(res.planes[10].path.name, "plane10")
        self.assertEqual(res.log, "done\n")
        self.assertEqual(len(res), 2)

    def test_plane_files(self):
        make_plane(self.root / "plane0")
        p = neo2p.load(self.root).planes[0]
        self.assertEqual(p.F.shape, (3, 5))
        self.assertIs(p.F, p.F)
        self.assertEqual(p.cells.tolist(), [0, 2])
        np.testing.assert_allclose(p.f_corr(), p.F * 0.5)
        np.testing.assert_allclose(p.f_corr(1.0), 0)
        with self.assertRaisesRegex(FileNotFoundError, "maxImg.npy"):
            p.maxImg

    def test_json_is_read_first_and_as_stat_npy_is(self):
        make_plane(self.root / "plane0")
        p = neo2p.load(self.root, allow_pickle=False).planes[0]
        self.assertEqual(p.ops["source"], "json")
        roi = p.stat[2]
        self.assertEqual(p.stat.dtype, object)
        self.assertEqual((roi["source"], roi["soma_score"], roi["med"]), ("json", 0.5, [2, 2]))
        self.assertEqual((roi["xpix"].dtype, roi["lam"].dtype, roi["overlap"].dtype), (np.int64, np.float32, np.bool_))
        self.assertTrue(np.isnan(roi["snr"]))

    def test_a_newer_npy_is_read(self):  # another program (suite2p) changed stat.npy after neo2p wrote both
        make_plane(self.root / "plane0")
        later = os.path.getmtime(self.root / "plane0" / "stat.json") + 3600
        os.utime(self.root / "plane0" / "stat.npy", (later, later))
        p = neo2p.load(self.root).planes[0]
        self.assertEqual(p.stat[0]["source"], "npy")
        self.assertEqual(p.ops["source"], "json")
        with self.assertRaisesRegex(ValueError, "allow_pickle"):
            neo2p.load(self.root, allow_pickle=False).planes[0].stat

    def test_one_kind_of_file_alone(self):
        make_plane(self.root / "a" / "plane0", files="npy")  # suite2p's own folder
        p = neo2p.load(self.root / "a").planes[0]
        self.assertEqual((p.stat[0]["source"], p.ops["source"]), ("npy", "npy"))
        with self.assertRaisesRegex(ValueError, "allow_pickle"):
            neo2p.load(self.root / "a", allow_pickle=False).planes[0].ops
        make_plane(self.root / "b" / "plane0", files="json")  # --no-cells / --rois: no ops.npy
        p = neo2p.load(self.root / "b", mmap=True).planes[0]
        self.assertEqual(p.ops["nframes"], 5)
        self.assertIsInstance(p.F, np.memmap)
        del p  # the mapping closed before the folder is removed
        make_plane(self.root / "c" / "plane0", files="")
        with self.assertRaisesRegex(FileNotFoundError, "stat.npy"):
            neo2p.load(self.root / "c" / "plane0").planes[0].stat

    def test_stat_round_trip(self):
        stat = [{"ypix": np.array([1, 2]), "xpix": np.array([3, 4]), "lam": np.array([0.5, 0.5], "<f4"), "snr": np.float32("nan"),
                 "npix": np.int64(2), "overlap": np.array([False, True]), "med": [1, 3]}]
        text = stat_to_json(stat)
        self.assertNotIn("NaN", text)
        back = stat_from_json(json.loads(text))[0]
        self.assertEqual(back["ypix"].tolist(), [1, 2])
        self.assertEqual(back["overlap"].tolist(), [False, True])
        self.assertTrue(np.isnan(back["snr"]))
        self.assertEqual((back["npix"], back["med"]), (2, [1, 3]))

    def test_movie(self):
        make_plane(self.root / "plane0")
        p = neo2p.load(self.root).planes[0]
        with self.assertRaisesRegex(FileNotFoundError, "data.bin"):
            p.movie()
        frames = np.arange(2 * 4 * 6, dtype="<i2").reshape(2, 4, 6)
        frames.tofile(self.root / "plane0" / "data.bin")
        mov = p.movie()
        np.testing.assert_array_equal(mov, frames)
        del mov
        np.save(self.root / "plane0" / "mov.npy", frames[:1])
        mov = p.movie()
        np.testing.assert_array_equal(mov, frames[:1])  # the .npy's header is not read as pixels
        del mov
        later = os.path.getmtime(self.root / "plane0" / "mov.npy") + 60
        os.utime(self.root / "plane0" / "data.bin", (later, later))  # of the two, the one written last
        mov = p.movie()
        self.assertEqual(mov.shape, (2, 4, 6))
        del mov

    def test_read_all_then_gone(self):
        make_plane(self.root / "plane0")
        p = neo2p.load(self.root).planes[0].read_all()
        shutil.rmtree(self.root / "plane0")
        p.path = None
        self.assertEqual(p.F.shape, (3, 5))
        self.assertEqual(len(p.stat), 3)
        self.assertEqual(p.ops["Lx"], 6)
        with self.assertRaisesRegex(FileNotFoundError, "not kept"):
            p.maxImg

    def test_a_plane_folder_and_a_suite2p_folder(self):
        make_plane(self.root / "suite2p" / "plane3")
        self.assertEqual(list(neo2p.load(self.root).planes), [3])
        one = neo2p.load(self.root / "suite2p" / "plane3")
        self.assertEqual(list(one.planes), [3])
        self.assertEqual(one.path, self.root / "suite2p")
        with self.assertRaises(FileNotFoundError):
            neo2p.load(self.root / "nothing")
        (self.root / "empty").mkdir()
        with self.assertRaisesRegex(FileNotFoundError, "no plane"):
            neo2p.load(self.root / "empty")

    @unittest.skipUnless(os.name == "nt", "Windows: paths longer than MAX_PATH")
    def test_long_path(self):
        deep = self.root / ("a" * 90) / ("b" * 90) / ("c" * 90)
        self.assertGreater(len(str(deep)), 260)
        try:
            make_plane(deep / "plane0")
            (p,) = neo2p.load(deep)
            self.assertEqual(p.F.shape, (3, 5))
            self.assertEqual(p.stat[0]["source"], "json")
        finally:
            shutil.rmtree("\\\\?\\" + str(self.root / ("a" * 90)), ignore_errors=True)


class VersionCheckTests(unittest.TestCase):
    def test_a_program_without_version_warns_and_goes_on(self):
        from unittest import mock
        from neo2p import _exe

        old = Path("an-old-neo2p")
        with mock.patch.object(_exe, "exe_version", side_effect=neo2p.Neo2pError("--version failed", 2)):
            with self.assertWarnsRegex(UserWarning, "without --version"):
                _exe._check_version(old)
            _exe._check_version(old)  # once
        with mock.patch.object(_exe, "exe_version", return_value="neo2p v0.1.0-dirty (abc) (own build)"):
            with self.assertWarnsRegex(UserWarning, "v0.1"):
                _exe._check_version(Path("another"))
        with mock.patch.object(_exe, "exe_version", return_value=f"neo2p v{neo2p.__version__}-dirty (abc)"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                _exe._check_version(Path("this-version"))


class PrintTests(unittest.TestCase):
    def test_what_the_console_cannot_show_is_replaced(self):
        import io
        from unittest import mock
        from neo2p import _exe

        raw = io.BytesIO()
        with mock.patch.object(sys, "stdout", io.TextIOWrapper(raw, encoding="cp932", newline="\n")):
            _exe.print_progress("Detection: Path 0 \u00b7 Ch0", 1, 2)
            _exe.print_progress("Auto size", 0, 0)
            sys.stdout.flush()
            sys.stdout.detach()
        self.assertEqual(raw.getvalue(), b"Detection: Path 0 ? Ch0 1 / 2\nAuto size\n")


class FindExeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="neo2p-py-test-")
        self.name = "neo2p.exe" if os.name == "nt" else "neo2p"
        self.exe = Path(self.tmp.name) / self.name
        self.exe.write_bytes(b"")
        self.env = os.environ.pop("NEO2P_EXE", None)

    def tearDown(self):
        os.environ.pop("NEO2P_EXE", None)
        if self.env is not None:
            os.environ["NEO2P_EXE"] = self.env
        self.tmp.cleanup()

    def test_order(self):
        self.assertEqual(neo2p.find_exe(self.exe), self.exe)
        self.assertEqual(neo2p.find_exe(self.tmp.name), self.exe)  # its folder
        other = Path(self.tmp.name) / "other" / self.name
        other.parent.mkdir()
        other.write_bytes(b"")
        os.environ["NEO2P_EXE"] = str(other)
        self.assertEqual(neo2p.find_exe(), other)
        self.assertEqual(neo2p.find_exe(self.exe), self.exe)
        os.environ["NEO2P_EXE"] = str(other.parent / "missing")
        with self.assertRaisesRegex(neo2p.Neo2pError, "NEO2P_EXE"):
            neo2p.find_exe()


if __name__ == "__main__":
    unittest.main()
