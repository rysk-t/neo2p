"""Defensive Windows regression for generated output directories.

Only disposable test-owned directories are used. The test never invokes an
unpatched executable or uses a real prior result as the link target.
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import json


@unittest.skipUnless(os.name == "nt" and os.environ.get("NEO2P_SHOT_EXE"),
                     "Windows: set NEO2P_SHOT_EXE to the built neo2p.exe")
class RunOutputPathTests(unittest.TestCase):
    @staticmethod
    def native(p):
        return Path("\\\\?\\" + str(p))

    @unittest.skipUnless(os.environ.get("NEO2P_VIEW_EXE"), "Set NEO2P_VIEW_EXE to the built neo2p-view.exe")
    def test_curate_locked_iscell_reports_error_and_preserves_plane(self):
        import ctypes
        from ctypes import wintypes
        import numpy as np

        with tempfile.TemporaryDirectory(prefix="neo2p-roi-edit-test-") as tmp:
            root = Path(tmp).resolve()
            plane = root / "results" / "plane0"
            plane.mkdir(parents=True)
            (plane / "ops.json").write_text(json.dumps({"Lx": 8, "Ly": 8, "nframes": 4, "fs": 30, "rois": 2, "cells": 2}))
            (plane / "stat.json").write_text(json.dumps([{"xpix": [1], "ypix": [1], "lam": [1.]}, {"xpix": [4], "ypix": [4], "lam": [1.]}]))
            for name in ("F.npy", "Fneu.npy", "spks.npy"):
                np.save(plane / name, np.arange(8, dtype="<f4").reshape(2, 4))
            np.save(plane / "iscell.npy", np.ones((2, 2), dtype="<f8"))
            spec = root / "remove.json"
            spec.write_text(json.dumps([{"op": "remove", "plane": 0, "rois": [0]}]))
            report = root / "report.json"
            before = {p.relative_to(plane): p.read_bytes() for p in plane.rglob("*") if p.is_file()}
            k = ctypes.WinDLL("kernel32", use_last_error=True)
            k.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                      wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
            k.CreateFileW.restype = wintypes.HANDLE
            k.CloseHandle.argtypes = [wintypes.HANDLE]
            k.CloseHandle.restype = wintypes.BOOL
            handle = k.CreateFileW(str(plane / "iscell.npy"), 0x80000000, 3, None, 3, 0x80, None)
            self.assertNotEqual(handle, ctypes.c_void_p(-1).value)
            args = [os.environ["NEO2P_VIEW_EXE"], "--curate", str(plane.parent), str(spec), str(report)]
            try:
                cp = subprocess.run(args, capture_output=True, timeout=30)
                self.assertEqual(cp.returncode, 1, cp.stderr)
                result = json.loads(report.read_text(encoding="utf-8"))
                self.assertFalse(result["ok"])
                self.assertIn("iscell.npy", result["error"])
                self.assertEqual(before, {p.relative_to(plane): p.read_bytes() for p in plane.rglob("*") if p.is_file()})
            finally:
                k.CloseHandle(handle)
            cp = subprocess.run(args, capture_output=True, timeout=30)
            self.assertEqual(cp.returncode, 0, cp.stderr)
            self.assertEqual(np.load(plane / "iscell.npy").shape, (1, 2))

    def test_generated_junctions_are_rejected(self):
        from PIL import Image
        exe = Path(os.environ["NEO2P_SHOT_EXE"]).resolve()
        with tempfile.TemporaryDirectory(prefix="neo2p-path-test-") as tmp:
            base = Path(tmp).resolve()
            native_base = self.native(base)
            target = base / "test-owned-target"
            target.mkdir()
            marker = target / "user-file.txt"
            marker.write_bytes(b"unchanged")
            movie = base / "fixture.tif"
            frames = [Image.new("I;16", (32, 32), 9000 + t * 20) for t in range(12)]
            frames[0].save(movie, save_all=True, append_images=frames[1:])
            try:
                for long_path in (False, True):
                    for index, entry in enumerate(("plane0", "plane0.before-run",
                                                  "_run_artifacts", "detection_history",
                                                  "plane0/nested", "noise", "noise/old")):
                        with self.subTest(long_path=long_path, entry=entry):
                            out = base / ("long" if long_path else "short") / str(index)
                            if long_path:
                                while len(str(out)) < 286:
                                    out /= "a" * 24
                            dest = self.native(out / entry)
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            # Create the junction at a short, test-owned path;
                            # rename the link itself into the requested output.
                            link = base / "staging-junction"
                            cp = subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J",
                                                 str(link), str(target)], capture_output=True)
                            self.assertEqual(cp.returncode, 0, cp.stderr)
                            os.rename(self.native(link), dest)
                            args = [str(exe), "--run", str(movie), str(out),
                                    "--fs", "30", "--planes-by-frame", "1", "--mc", "none",
                                    "--no-cells", "--threads", "2"]
                            if entry.startswith("noise"):
                                args += ["--noise-diagnostics", "2"]
                            if entry == "detection_history":
                                args.remove("--no-cells")
                                args += ["--bin", "1"]  # enough bins for the 12-frame fixture
                            cp = subprocess.run(args, capture_output=True, timeout=30)
                            log = (self.native(out) / "run.txt").read_text(encoding="utf-8")
                            self.assertIn("Linked run output", log)
                            if entry == "detection_history":
                                self.assertEqual(cp.returncode, 0)
                                self.assertIn("Warning: could not save detection history", log)
                                self.assertTrue((self.native(out) / "plane0" / "stat.npy").is_file())
                            else:
                                self.assertNotEqual(cp.returncode, 0)
                                self.assertIn(b"Linked run output", cp.stderr)
                            self.assertEqual(marker.read_bytes(), b"unchanged")
                            self.assertEqual([p.name for p in target.iterdir()], ["user-file.txt"])
                            self.assertTrue(dest.is_dir())
                            os.rmdir(dest)  # unlink only the fixture junction
                # An explicitly selected output root may itself be a link.
                chosen = base / "explicit-root"
                cp = subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J",
                                     str(chosen), str(target)], capture_output=True)
                self.assertEqual(cp.returncode, 0, cp.stderr)
                try:
                    cp = subprocess.run([str(exe), "--run", str(movie), str(chosen),
                                         "--fs", "30", "--planes-by-frame", "1", "--mc", "none",
                                         "--no-cells", "--threads", "2"], capture_output=True, timeout=30)
                    self.assertEqual(cp.returncode, 0, (target / "run.txt").read_bytes())
                    self.assertTrue((target / "plane0" / "ops.json").is_file())
                    self.assertEqual(marker.read_bytes(), b"unchanged")
                finally:
                    os.rmdir(chosen)
            finally:
                # Use the extended path for the test-owned tree only.
                # Python 3.8+ rmtree does not recurse into junctions.
                self.assertEqual(Path(tmp).resolve(), base)
                for name in ("short", "long"):
                    tree = native_base / name
                    if tree.exists():
                        shutil.rmtree(tree)


if __name__ == "__main__":
    unittest.main()
