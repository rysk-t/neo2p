"""tools/build_wheel.py: the parts on made-up zips, and - with the `build` package, pip, the network and NEO2P_EXE
set - a whole wheel made from that program, put into a folder as pip does, and run from there.

    python tools/test_build_wheel.py
"""
import base64
import csv
import hashlib
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_wheel as bw  # noqa: E402

REPO = bw.REPO
VERSION = bw.package_version()


def dist_zip(file, program, exe=b"program", mode=0o755, leave_out=()):
    top = Path(file).stem
    with zipfile.ZipFile(file, "w") as z:
        for name, data, m in ((program, exe, mode), ("LICENSE", b"the license", 0o644), ("NOTICE.md", b"the notice", 0o644),
                              ("README.md", b"read me", 0o644)):
            if name in leave_out:
                continue
            info = zipfile.ZipInfo(f"{top}/{name}")
            info.create_system = 3
            info.external_attr = (0o100000 | m) << 16
            z.writestr(info, data)
    return Path(file)


def record_is_right(wheel):
    with zipfile.ZipFile(wheel) as z:
        record = next(n for n in z.namelist() if n.endswith(".dist-info/RECORD"))
        rows = list(csv.reader(io.StringIO(z.read(record).decode("utf-8"))))
        listed = {r[0] for r in rows}
        for name, digest, size in rows:
            if name == record:
                continue
            data = z.read(name)
            want = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            if digest != want or int(size) != len(data):
                return False
        return listed == set(z.namelist())


class ZipTests(unittest.TestCase):
    def test_the_platform_is_the_zips(self):
        with tempfile.TemporaryDirectory() as tmp:
            win = dist_zip(Path(tmp) / f"neo2p-v{VERSION}-windows-x64.zip", "neo2p.exe", b"MZ")
            mac = dist_zip(Path(tmp) / f"neo2p-v{VERSION}-macos.zip", "neo2p", b"\xca\xfe")
            self.assertEqual(bw.from_zip(win), ("neo2p.exe", b"MZ", b"the license", b"the notice", "win_amd64"))
            self.assertEqual(bw.from_zip(mac), ("neo2p", b"\xca\xfe", b"the license", b"the notice", "macosx_14_0_universal2"))

    def test_what_is_not_a_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for name, kw in (("no-license", dict(program="neo2p.exe", leave_out=("LICENSE",))),
                             ("no-program", dict(program="other.exe")),
                             ("not-executable", dict(program="neo2p", mode=0o644))):
                with self.assertRaises(SystemExit, msg=name):
                    bw.from_zip(dist_zip(tmp / f"{name}.zip", **kw))

    def test_the_version_and_the_internal_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            with self.assertRaisesRegex(SystemExit, "version"):
                bw.build_wheel(dist_zip(tmp / "neo2p-v0.0.1-windows-x64.zip", "neo2p.exe"), tmp / "out")
            with self.assertRaisesRegex(SystemExit, "version"):  # (0.9.50 is not 0.9.5)
                bw.build_wheel(dist_zip(tmp / f"neo2p-v{VERSION}0-windows-x64.zip", "neo2p.exe"), tmp / "out")
            with self.assertRaisesRegex(SystemExit, "MKL"):
                bw.build_wheel(dist_zip(tmp / f"neo2p-v{VERSION}-windows-x64-mkl.zip", "neo2p.exe"), tmp / "out")
            says = f"neo2p v{VERSION}".encode()
            name = f"neo2p-v{VERSION}-windows-x64.zip"
            for exe, why in ((b"neo2p v0.0.1 (abc)", "not of version"), (says + b"0 (abc)", "not of version"),
                             (says + b" (abc) Intel(R) oneAPI Math Kernel Library", "Intel MKL"), (says + b"-dirty (abc)", "changed files")):
                (tmp / name).unlink(missing_ok=True)
                with self.assertRaisesRegex(SystemExit, why):
                    bw.build_wheel(dist_zip(tmp / name, "neo2p.exe", exe), tmp / "out")
            self.assertFalse((tmp / "out").exists())  # (nothing was made)


class StageTests(unittest.TestCase):
    def test_the_staged_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "stage"
            folder.mkdir()
            bw.stage(folder, VERSION, "neo2p.exe", b"MZ", b"the license", b"the notice")
            self.assertEqual((folder / "neo2p" / "bin" / "neo2p.exe").read_bytes(), b"MZ")
            for name in ("LICENSE", "NOTICE.md"):
                self.assertTrue((folder / name).is_file() and (folder / "neo2p" / "bin" / name).is_file(), name)
            text = (folder / "pyproject.toml").read_bytes().decode("utf-8")
            self.assertIn('license-files = ["LICENSE", "NOTICE.md"]\n', text)
            self.assertIn(f"/tree/v{VERSION}", text)
            self.assertNotIn("\r", text)
            self.assertTrue((folder / "neo2p" / "__init__.py").is_file())


class RetagTests(unittest.TestCase):
    def pure(self, folder):
        info = f"neo2p-{VERSION}.dist-info"
        file = folder / f"neo2p-{VERSION}-py3-none-any.whl"
        with zipfile.ZipFile(file, "w") as z:
            z.writestr("neo2p/__init__.py", "x = 1\n")
            z.writestr("neo2p/bin/neo2p", b"\xca\xfe program")
            z.writestr("neo2p/bin/LICENSE", b"the license")
            z.writestr(f"{info}/METADATA", "Name: neo2p\n")
            z.writestr(f"{info}/WHEEL", "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
            z.writestr(f"{info}/RECORD", "stale\n")
        return file

    def test_a_platform_wheel(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            wheel = bw.retag(self.pure(tmp), tmp, "macosx_14_0_universal2", "neo2p")
            self.assertEqual(wheel.name, f"neo2p-{VERSION}-py3-none-macosx_14_0_universal2.whl")
            with zipfile.ZipFile(wheel) as z:
                text = z.read(f"neo2p-{VERSION}.dist-info/WHEEL").decode()
                self.assertIn("Root-Is-Purelib: false", text)
                self.assertIn("Tag: py3-none-macosx_14_0_universal2", text)
                self.assertNotIn("py3-none-any", text)
                modes = {i.filename: (i.external_attr >> 16) & 0o777 for i in z.infolist()}
                self.assertEqual(modes["neo2p/bin/neo2p"], 0o755)
                self.assertEqual({m for n, m in modes.items() if n != "neo2p/bin/neo2p"}, {0o644})
                self.assertEqual(z.read("neo2p/bin/neo2p"), b"\xca\xfe program")
                self.assertEqual(z.namelist()[-1], f"neo2p-{VERSION}.dist-info/RECORD")
            self.assertTrue(record_is_right(wheel))


EXE = os.environ.get("NEO2P_EXE")
READY = bool(EXE) and all(importlib.util.find_spec(m) for m in ("build", "pip", "numpy"))


@unittest.skipUnless(READY, "set NEO2P_EXE, with the build, pip and numpy packages (and the network)")
class WholeTests(unittest.TestCase):
    def test_a_wheel_that_runs(self):
        program = "neo2p.exe" if os.name == "nt" else "neo2p"
        exe = Path(EXE).read_bytes()
        with tempfile.TemporaryDirectory(prefix="neo2p-wheel-test-") as tmp:
            tmp = Path(tmp)
            name = f"neo2p-v{VERSION}-{'windows-x64' if os.name == 'nt' else 'macos'}.zip"
            source = dist_zip(tmp / name, program, exe)
            wheel = bw.build_wheel(source, tmp / "dist", internal=True)  # (a developer's own build may be an MKL one)
            self.assertTrue(record_is_right(wheel))
            with zipfile.ZipFile(wheel) as z:
                names = set(z.namelist())
                info = f"neo2p-{VERSION}.dist-info"
                for want in (f"neo2p/bin/{program}", "neo2p/bin/LICENSE", "neo2p/bin/NOTICE.md", "neo2p/__init__.py",
                             f"{info}/licenses/LICENSE", f"{info}/licenses/NOTICE.md"):
                    self.assertIn(want, names)
                self.assertFalse([n for n in names if "__pycache__" in n or n.startswith("tests")])
                self.assertEqual(z.read(f"neo2p/bin/{program}"), exe)
                meta = z.read(f"{info}/METADATA").decode("utf-8")
                for line in ("License-Expression: GPL-3.0-only", "License-File: LICENSE", "License-File: NOTICE.md",
                             f"Version: {VERSION}", "Requires-Dist: numpy", f"/tree/v{VERSION}"):
                    self.assertIn(line, meta)
            site = tmp / "site"
            subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--no-index", "--target", str(site), str(wheel)],
                           check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            env = {k: v for k, v in os.environ.items() if k != "NEO2P_EXE"}
            env["PYTHONPATH"] = str(site)
            env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep) if not (Path(p) / program).is_file())
            code = ("import sys, neo2p, numpy as np\n"
                    f"sys.path.insert(0, {str(REPO / 'python' / 'tests')!r}); import synthetic\n"
                    "print(neo2p.__file__); print(neo2p.find_exe())\n"
                    "synthetic.write_tiff('rec.tif', synthetic.movie())\n"
                    "res = neo2p.run('rec.tif', 'out', fs=30)\n"
                    "print('rois', len(res.planes[0].F))\n")
            work = tmp / "work"
            work.mkdir()
            done = subprocess.run([sys.executable, "-c", code], cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            out = done.stdout.decode("utf-8", "replace")
            self.assertEqual(done.returncode, 0, out)
            package, found, rois = out.strip().splitlines()[-3:]
            self.assertEqual(Path(package).resolve(), (site / "neo2p" / "__init__.py").resolve())
            self.assertEqual(Path(found).resolve(), (site / "neo2p" / "bin" / program).resolve())
            self.assertGreater(int(rois.split()[1]), 3)


if __name__ == "__main__":
    unittest.main()
