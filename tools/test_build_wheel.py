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
import re
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_wheel as bw  # noqa: E402

REPO = bw.REPO
VERSION = bw.package_version()  # the package's, and the wheel's
PROGRAM = bw.program_version(VERSION)  # the programs', and the zip's: VERSION without .postN


APP = "neo2p-view.app/Contents/"


def view_files(program, view=None):
    """A download's window program as from_zip gives it: neo2p-view.exe, or the files of neo2p-view.app."""
    view = b"window " + (b"MZ" if program.endswith(".exe") else b"\xca\xfe") if view is None else view
    if program.endswith(".exe"):
        return {"neo2p-view.exe": (view, True)}
    return {APP + "MacOS/neo2p-view": (view, True), APP + "Info.plist": (b"<plist/>", False),
            APP + "_CodeSignature/CodeResources": (b"sealed", False)}


def dist_zip(file, program, exe=b"program", mode=0o755, leave_out=(), view=None, view_mode=0o755, link=None):
    top = Path(file).stem
    with zipfile.ZipFile(file, "w") as z:
        files = [(program, exe, 0o100000 | mode), ("LICENSE", b"the license", 0o100644), ("NOTICE.md", b"the notice", 0o100644),
                 ("README.md", b"read me", 0o100644)]
        files += [(name, data, 0o100000 | (view_mode if executable else 0o644)) for name, (data, executable) in view_files(program, view).items()]
        if link:
            files.append((link, b"MacOS/neo2p-view", 0o120755))
        for name, data, m in files:
            if name in leave_out:
                continue
            info = zipfile.ZipInfo(f"{top}/{name}")
            info.create_system = 3
            info.external_attr = m << 16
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
            win = dist_zip(Path(tmp) / f"neo2p-v{PROGRAM}-windows-x64.zip", "neo2p.exe", b"MZ")
            mac = dist_zip(Path(tmp) / f"neo2p-v{PROGRAM}-macos.zip", "neo2p", b"\xca\xfe")
            self.assertEqual(bw.from_zip(win), ("neo2p.exe", b"MZ", b"the license", b"the notice", "win_amd64", view_files("neo2p.exe")))
            self.assertEqual(bw.from_zip(mac), ("neo2p", b"\xca\xfe", b"the license", b"the notice", "macosx_14_0_universal2", view_files("neo2p")))

    def test_what_is_not_a_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for name, kw in (("no-license", dict(program="neo2p.exe", leave_out=("LICENSE",))),
                             ("no-program", dict(program="other.exe")),
                             ("not-executable", dict(program="neo2p", mode=0o644)),
                             ("no-window", dict(program="neo2p.exe", leave_out=("neo2p-view.exe",))),
                             ("no-app-program", dict(program="neo2p", leave_out=(APP + "MacOS/neo2p-view",))),
                             ("window-not-executable", dict(program="neo2p", view_mode=0o644)),
                             ("a-link-in-the-app", dict(program="neo2p", link=APP + "Frameworks/Current"))):
                with self.assertRaises(SystemExit, msg=name):
                    bw.from_zip(dist_zip(tmp / f"{name}.zip", **kw))

    def test_the_version_and_the_internal_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            with self.assertRaisesRegex(SystemExit, "version"):
                bw.build_wheel(dist_zip(tmp / "neo2p-v0.0.1-windows-x64.zip", "neo2p.exe"), tmp / "out")
            with self.assertRaisesRegex(SystemExit, "version"):  # (0.9.50 is not 0.9.5)
                bw.build_wheel(dist_zip(tmp / f"neo2p-v{PROGRAM}0-windows-x64.zip", "neo2p.exe"), tmp / "out")
            with self.assertRaisesRegex(SystemExit, "MKL"):
                bw.build_wheel(dist_zip(tmp / f"neo2p-v{PROGRAM}-windows-x64-mkl.zip", "neo2p.exe"), tmp / "out")
            says = f"neo2p v{PROGRAM}".encode()
            name = f"neo2p-v{PROGRAM}-windows-x64.zip"
            for exe, why in ((b"neo2p v0.0.1 (abc)", "not of version"), (says + b"0 (abc)", "not of version"),
                             (says + b" (abc) Intel(R) oneAPI Math Kernel Library", "Intel MKL"), (says + b"-dirty (abc)", "changed files")):
                for kw, which in ((dict(exe=exe, view=says), "the program"), (dict(exe=says, view=exe), "the window program")):
                    (tmp / name).unlink(missing_ok=True)
                    with self.assertRaisesRegex(SystemExit, which + ".*" + why):
                        bw.build_wheel(dist_zip(tmp / name, "neo2p.exe", **kw), tmp / "out")
            self.assertFalse((tmp / "out").exists())  # (nothing was made)


class StageTests(unittest.TestCase):
    def test_the_staged_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "stage"
            folder.mkdir()
            bw.stage(folder, VERSION, "neo2p", b"\xca\xfe", b"the license", b"the notice", view_files("neo2p"))
            self.assertEqual((folder / "neo2p" / "bin" / "neo2p").read_bytes(), b"\xca\xfe")
            inside = {p.relative_to(folder / "neo2p" / "bin").as_posix(): p.read_bytes() for p in (folder / "neo2p" / "bin").rglob("*") if p.is_file()}
            self.assertEqual({n: d for n, d in inside.items() if n.startswith("neo2p-view.app/")},  # (and nothing else in the app)
                             {n: d for n, (d, _) in view_files("neo2p").items()})
            for name in ("LICENSE", "NOTICE.md"):
                self.assertTrue((folder / name).is_file() and (folder / "neo2p" / "bin" / name).is_file(), name)
            text = (folder / "pyproject.toml").read_bytes().decode("utf-8")
            self.assertIn('license-files = ["LICENSE", "NOTICE.md"]\n', text)
            self.assertIn(f"/tree/v{PROGRAM}", text)
            self.assertIn('[project.scripts]\nneo2p-view = "neo2p._view:main"\n', text)
            self.assertIn('neo2p = ["bin/**"]\n', text)
            self.assertNotIn("[project.scripts]", (REPO / "python" / "pyproject.toml").read_text("utf-8"))  # (only a wheel with the program has the command)
            self.assertNotIn("\r", text)
            self.assertTrue((folder / "neo2p" / "__init__.py").is_file())
            page = (folder / "README.md").read_text("utf-8")  # (PyPI's page: no link is left that only the repository resolves)
            links = re.findall(r"\]\(([^)\s]+)\)", page)
            self.assertGreater(len(links), 8)
            self.assertEqual([x for x in links if not x.startswith(("https://", "http://", "#"))], [])
            for want in ("python/README.ja.md", "python/docs/tutorial.md", "README.md#command-line-neo2p", "docs/neosoma-max.md"):
                self.assertIn(f"](https://github.com/rysk-t/neo2p/blob/main/{want})", page)

    def test_a_post_release_is_of_the_programs_version(self):
        self.assertEqual(bw.program_version("0.9.7.post1"), "0.9.7")
        self.assertEqual(bw.program_version("0.9.7"), "0.9.7")
        self.assertEqual(bw.program_version("0.10.0.post12"), "0.10.0")
        self.assertEqual(bw.absolute_links("[a](docs/x.md#y) [b](../README.md) [c](https://e.org/z) [d](#here)"),
                         "[a](https://github.com/rysk-t/neo2p/blob/main/python/docs/x.md#y) "
                         "[b](https://github.com/rysk-t/neo2p/blob/main/README.md) [c](https://e.org/z) [d](#here)")


class RetagTests(unittest.TestCase):
    def pure(self, folder):
        info = f"neo2p-{VERSION}.dist-info"
        file = folder / f"neo2p-{VERSION}-py3-none-any.whl"
        with zipfile.ZipFile(file, "w") as z:
            z.writestr("neo2p/__init__.py", "x = 1\n")
            z.writestr("neo2p/bin/neo2p", b"\xca\xfe program")
            z.writestr("neo2p/bin/" + APP + "MacOS/neo2p-view", b"\xca\xfe window")
            z.writestr("neo2p/bin/" + APP + "Info.plist", b"<plist/>")
            z.writestr("neo2p/bin/LICENSE", b"the license")
            z.writestr(f"{info}/METADATA", "Name: neo2p\n")
            z.writestr(f"{info}/WHEEL", "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
            z.writestr(f"{info}/RECORD", "stale\n")
        return file

    def test_a_platform_wheel(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            wheel = bw.retag(self.pure(tmp), tmp, "macosx_14_0_universal2", ["neo2p", APP + "MacOS/neo2p-view"])
            self.assertEqual(wheel.name, f"neo2p-{VERSION}-py3-none-macosx_14_0_universal2.whl")
            with zipfile.ZipFile(wheel) as z:
                text = z.read(f"neo2p-{VERSION}.dist-info/WHEEL").decode()
                self.assertIn("Root-Is-Purelib: false", text)
                self.assertIn("Tag: py3-none-macosx_14_0_universal2", text)
                self.assertNotIn("py3-none-any", text)
                modes = {i.filename: (i.external_attr >> 16) & 0o777 for i in z.infolist()}
                programs = {"neo2p/bin/neo2p", "neo2p/bin/" + APP + "MacOS/neo2p-view"}
                self.assertEqual({modes[n] for n in programs}, {0o755})
                self.assertEqual({m for n, m in modes.items() if n not in programs}, {0o644})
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
            name = f"neo2p-v{PROGRAM}-{'windows-x64' if os.name == 'nt' else 'macos'}.zip"
            source = dist_zip(tmp / name, program, exe)
            wheel = bw.build_wheel(source, tmp / "dist", internal=True)  # (a developer's own build may be an MKL one)
            self.assertTrue(record_is_right(wheel))
            with zipfile.ZipFile(wheel) as z:
                names = set(z.namelist())
                info = f"neo2p-{VERSION}.dist-info"
                for want in (f"neo2p/bin/{program}", "neo2p/bin/LICENSE", "neo2p/bin/NOTICE.md", "neo2p/__init__.py", "neo2p/_view.py",
                             f"{info}/licenses/LICENSE", f"{info}/licenses/NOTICE.md", *("neo2p/bin/" + n for n in view_files(program))):
                    self.assertIn(want, names)
                for name, (data, _) in view_files(program).items():
                    self.assertEqual(z.read("neo2p/bin/" + name), data)
                self.assertIn("neo2p-view = neo2p._view:main", z.read(f"{info}/entry_points.txt").decode("utf-8"))
                self.assertFalse([n for n in names if "__pycache__" in n or n.startswith("tests")])
                self.assertEqual(z.read(f"neo2p/bin/{program}"), exe)
                meta = z.read(f"{info}/METADATA").decode("utf-8")
                for line in ("License-Expression: GPL-3.0-only", "License-File: LICENSE", "License-File: NOTICE.md",
                             f"Version: {VERSION}", "Requires-Dist: numpy", f"/tree/v{PROGRAM}"):
                    self.assertIn(line, meta)
            site = tmp / "site"
            subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--no-index", "--target", str(site), str(wheel)],
                           check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            env = {k: v for k, v in os.environ.items() if k != "NEO2P_EXE"}
            env["PYTHONPATH"] = str(site)
            env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep) if not (Path(p) / program).is_file())
            code = ("import sys, neo2p, numpy as np\n"
                    f"sys.path.insert(0, {str(REPO / 'python' / 'tests')!r}); import synthetic\n"
                    "from neo2p import _view\n"
                    "print(neo2p.__file__); print(_view.view_path()); print(neo2p.find_exe())\n"
                    "synthetic.write_tiff('rec.tif', synthetic.movie())\n"
                    "res = neo2p.run('rec.tif', 'out', fs=30)\n"
                    "print('rois', len(res.planes[0].F))\n")
            work = tmp / "work"
            work.mkdir()
            done = subprocess.run([sys.executable, "-c", code], cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            out = done.stdout.decode("utf-8", "replace")
            self.assertEqual(done.returncode, 0, out)
            package, window, found, rois = out.strip().splitlines()[-4:]
            self.assertEqual(Path(window).resolve(), (site / "neo2p" / "bin" / next(n for n, (_, x) in view_files(program).items() if x)).resolve())
            self.assertEqual(Path(package).resolve(), (site / "neo2p" / "__init__.py").resolve())
            self.assertEqual(Path(found).resolve(), (site / "neo2p" / "bin" / program).resolve())
            self.assertGreater(int(rois.split()[1]), 3)


if __name__ == "__main__":
    unittest.main()
