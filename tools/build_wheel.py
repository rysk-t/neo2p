"""A wheel of the Python package with the neo2p program inside, made from a download's zip.

    python tools/build_wheel.py dist/neo2p-v0.9.6-windows-x64.zip [--out DIR]

The zip is the one tools/package_windows.bat or tools/package_macos.sh makes. Its command-line program (neo2p.exe,
or neo2p), LICENSE and NOTICE.md go into the package's bin folder, where find_exe() looks, byte for byte: a macOS
program keeps its signature and its executable bit. neo2p-view is left out.

The wheel is for one platform and any Python 3 (the package itself is pure Python): py3-none-win_amd64 from a
Windows zip, py3-none-macosx_14_0_universal2 from a macOS one. It can be made on any system; the program is not run.
What is checked, in the zip's name and in the program's own bytes: it is of the package's version
(python/pyproject.toml), of a commit and not of changed files ("-dirty"), and not a build with Intel MKL, which may not
be given out (NOTICE.md). --internal takes those too, for trying a wheel out.

Needs Python 3.9 or later with the `build` package, and the network for the build's own environment (setuptools).
"""
import argparse
import base64
import csv
import hashlib
import io
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MACOS = "macosx_14_0_universal2"  # CMakeLists.txt's CMAKE_OSX_DEPLOYMENT_TARGET, and both architectures
WINDOWS = "win_amd64"


def package_version():
    text = (REPO / "python" / "pyproject.toml").read_text("utf-8")
    return re.search(r'^version = "([^"]+)"', text, re.M)[1]


def from_zip(file):
    """The program's name in the wheel, its bytes, LICENSE, NOTICE.md and the platform tag."""
    with zipfile.ZipFile(file) as z:
        names = {Path(n).name: n for n in z.namelist() if n.count("/") == 1 and not n.endswith("/")}
        program = "neo2p.exe" if "neo2p.exe" in names else "neo2p" if "neo2p" in names else None
        missing = [n for n in ("LICENSE", "NOTICE.md") if n not in names]
        if program is None or missing:
            raise SystemExit(f"{file}: not a neo2p download (no {', '.join(missing) or 'neo2p program'} in its folder)")
        info = z.getinfo(names[program])
        if program == "neo2p" and not (info.external_attr >> 16) & 0o111:
            raise SystemExit(f"{file}: the program in it is not executable")
        return program, z.read(info), z.read(names["LICENSE"]), z.read(names["NOTICE.md"]), WINDOWS if program == "neo2p.exe" else MACOS


def stage(folder, version, program, exe, license_text, notice):
    """A copy of python/ with the program and the license files in it, and a pyproject.toml that takes them in."""
    source = REPO / "python"
    shutil.copytree(source / "neo2p", folder / "neo2p", ignore=shutil.ignore_patterns("__pycache__", "bin"))
    shutil.copy(source / "README.md", folder / "README.md")
    bin_folder = folder / "neo2p" / "bin"
    bin_folder.mkdir()
    (bin_folder / program).write_bytes(exe)
    for name, data in (("LICENSE", license_text), ("NOTICE.md", notice)):
        (folder / name).write_bytes(data)       # the wheel's .dist-info/licenses
        (bin_folder / name).write_bytes(data)   # and beside the program, as in the download
    text = (source / "pyproject.toml").read_text("utf-8")
    for old, new in (('license = "GPL-3.0-only"\n', 'license = "GPL-3.0-only"\nlicense-files = ["LICENSE", "NOTICE.md"]\n'),
                     ('[project.urls]\n', f'[project.urls]\nSource = "https://github.com/rysk-t/neo2p/tree/v{version}"\n')):
        if text.count(old) != 1:
            raise SystemExit(f"python/pyproject.toml: {old.strip()!r} is expected once")
        text = text.replace(old, new)
    with open(folder / "pyproject.toml", "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def digest(data):
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def retag(pure, out, platform, program):
    """The any-platform wheel `pure` written again as one of `platform`: its WHEEL says so, the program is executable,
    RECORD is made again. Returns the new file."""
    target = out / pure.name.replace("-py3-none-any.whl", f"-py3-none-{platform}.whl")
    if target.name == pure.name:
        raise SystemExit(f"{pure.name}: a py3-none-any wheel was expected")
    with zipfile.ZipFile(pure) as src:
        entries = [(i, src.read(i)) for i in src.infolist()]
    record = next(i.filename for i, _ in entries if i.filename.endswith(".dist-info/RECORD"))
    rows = []
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as dst:
        for info, data in entries:
            name = info.filename
            if name == record:
                continue
            if name.endswith(".dist-info/WHEEL"):
                text = data.decode("utf-8")
                if "Root-Is-Purelib: true" not in text or "Tag: py3-none-any" not in text:
                    raise SystemExit(f"{pure.name}: its WHEEL is not as expected")
                data = text.replace("Root-Is-Purelib: true", "Root-Is-Purelib: false").replace(
                    "Tag: py3-none-any", f"Tag: py3-none-{platform}").encode("utf-8")
            entry = zipfile.ZipInfo(name, date_time=info.date_time)
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.create_system = 3  # (Unix: the mode below is read)
            entry.external_attr = (0o100755 if name == f"neo2p/bin/{program}" else 0o100644) << 16
            dst.writestr(entry, data)
            rows.append((name, digest(data), len(data)))
        text = io.StringIO()
        csv.writer(text, lineterminator="\n").writerows(rows + [(record, "", "")])
        entry = zipfile.ZipInfo(record, date_time=entries[0][0].date_time)
        entry.compress_type = zipfile.ZIP_DEFLATED
        entry.create_system = 3
        entry.external_attr = 0o100644 << 16
        dst.writestr(entry, text.getvalue().encode("utf-8"))
    return target


def build_wheel(dist_zip, out, internal=False):
    dist_zip, out = Path(dist_zip), Path(out)
    version = package_version()
    if not re.search(rf"(?<![0-9.])v?{re.escape(version)}(?![0-9.])", dist_zip.stem):
        raise SystemExit(f"{dist_zip.name}: not the package's version {version} (python/pyproject.toml)")
    if "mkl" in dist_zip.stem.lower() and not internal:
        raise SystemExit(f"{dist_zip.name}: the MKL build is for use inside the project only (NOTICE.md)")
    program, exe, license_text, notice, platform = from_zip(dist_zip)
    if not internal:  # (the version the program prints is in it as text)
        if not re.search(rb"(?<![0-9.])v" + re.escape(version.encode()) + rb"(?![0-9.])", exe):
            raise SystemExit(f"{dist_zip.name}: the program in it is not of version {version}")
        if b"Math Kernel Library" in exe:
            raise SystemExit(f"{dist_zip.name}: the program in it is built with Intel MKL, for use inside the project only (NOTICE.md)")
        if f"v{version}-dirty".encode() in exe:
            raise SystemExit(f"{dist_zip.name}: the program in it was built from changed files (its version says -dirty)")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="neo2p-wheel-") as tmp:
        tmp = Path(tmp)
        stage(tmp / "src", version, program, exe, license_text, notice)
        done = subprocess.run([sys.executable, "-m", "build", "--wheel", "--outdir", str(tmp / "pure"), str(tmp / "src")],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if done.returncode:
            sys.stderr.write(done.stdout.decode("utf-8", "replace"))
            raise SystemExit("the wheel could not be built (python -m build)")
        pure, = (tmp / "pure").glob("*.whl")
        wheel = retag(pure, out, platform, program)
    with zipfile.ZipFile(wheel) as z:  # what was promised: the program as the zip has it
        inside = z.read(f"neo2p/bin/{program}")
    if inside != exe:
        raise SystemExit(f"{wheel.name}: the program in it is not the zip's")
    print(f"{wheel}\n  {program}: {len(exe)} bytes, sha256 {hashlib.sha256(exe).hexdigest()} (as in {dist_zip.name})")
    return wheel


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("zip", type=Path, help="dist/neo2p-<VERSION>-windows-x64.zip or -macos.zip")
    parser.add_argument("--out", type=Path, default=REPO / "dist", help="where the wheel goes (dist)")
    parser.add_argument("--internal", action="store_true", help="take an MKL build or one of changed files too (not to be given out)")
    args = parser.parse_args()
    build_wheel(args.zip, args.out, args.internal)
