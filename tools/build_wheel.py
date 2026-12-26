"""A wheel of the Python package with the neo2p program inside, made from a download's zip.

    python tools/build_wheel.py dist/neo2p-v0.9.7-windows-x64.zip [--out DIR]

The zip is the one tools/package_windows.bat or tools/package_macos.sh makes. Its command-line program (neo2p.exe,
or neo2p), its window program (neo2p-view.exe, or the whole of neo2p-view.app), LICENSE and NOTICE.md go into the
package's bin folder, where find_exe() looks, byte for byte: a macOS program keeps its signature and its executable
bit, and nothing is added inside the app (its signature seals what is in it). The wheel also gets the command
`neo2p-view` (python/neo2p/_view.py), which starts the window program with the arguments it was given.

The wheel is for one platform and any Python 3 (the package itself is pure Python): py3-none-win_amd64 from a
Windows zip, py3-none-macosx_14_0_universal2 from a macOS one. It can be made on any system; the program is not run.
The package's version (python/pyproject.toml) is the programs' own, or that with .postN: a wheel made again from a
release's zip for a change in the package alone (0.9.7.post1 from neo2p-v0.9.7-*.zip). The wheel's description is
python/README.md with its links into the repository made whole addresses, which PyPI's page needs.

What is checked, in the zip's name and in the two programs' own bytes: they are of the package's version without
.postN, of a commit and not of changed files ("-dirty"), and not a build with Intel MKL, which may not
be given out (NOTICE.md). --internal takes those too, for trying a wheel out.

Needs Python 3.9 or later with the `build` package, and the network for the build's own environment (setuptools).
"""
import argparse
import base64
import csv
import hashlib
import io
import posixpath
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MACOS = "macosx_14_0_universal2"  # CMakeLists.txt's CMAKE_OSX_DEPLOYMENT_TARGET, and both architectures
WINDOWS = "win_amd64"
VIEW_EXE = "neo2p-view.exe"
VIEW_APP = "neo2p-view.app"
VIEW_APP_PROGRAM = VIEW_APP + "/Contents/MacOS/neo2p-view"


def package_version():
    text = (REPO / "python" / "pyproject.toml").read_text("utf-8")
    return re.search(r'^version = "([^"]+)"', text, re.M)[1]


def program_version(version):
    """The version of the programs a package of `version` carries: the same, without .postN."""
    return re.sub(r"\.post\d+$", "", version)


PAGES = "https://github.com/rysk-t/neo2p/blob/main/"


def absolute_links(text, folder="python"):
    """A page of `folder` with its links to other files of the repository as whole addresses (the main branch's)."""
    def whole(m):
        target, _, anchor = m[2].partition("#")
        path = posixpath.normpath(posixpath.join(folder, target))
        if path.startswith(".."):
            raise SystemExit(f"python/README.md: the link {m[2]} leaves the repository")
        return f"{m[1]}({PAGES}{path}{'#' + anchor if anchor else ''})"
    return re.sub(r"(\[[^\]\n]*\])\((?![a-z][a-z0-9+.-]*:|#)([^)\s]+)\)", whole, text)


def from_zip(file):
    """The program's name in the wheel, its bytes, LICENSE, NOTICE.md, the platform tag, and the window program:
    {its files' paths in the bin folder: (bytes, executable)} - neo2p-view.exe, or every file of neo2p-view.app."""
    with zipfile.ZipFile(file) as z:
        names = {Path(n).name: n for n in z.namelist() if n.count("/") == 1 and not n.endswith("/")}
        program = "neo2p.exe" if "neo2p.exe" in names else "neo2p" if "neo2p" in names else None
        missing = [n for n in ("LICENSE", "NOTICE.md") if n not in names]
        if program is None or missing:
            raise SystemExit(f"{file}: not a neo2p download (no {', '.join(missing) or 'neo2p program'} in its folder)")
        info = z.getinfo(names[program])
        if program == "neo2p" and not (info.external_attr >> 16) & 0o111:
            raise SystemExit(f"{file}: the program in it is not executable")
        view = {}
        if program == "neo2p.exe":
            if VIEW_EXE in names:
                view[VIEW_EXE] = (z.read(names[VIEW_EXE]), True)
        else:
            top = names[program].split("/")[0]
            for entry in z.infolist():
                if not entry.filename.startswith(f"{top}/{VIEW_APP}/") or entry.is_dir():
                    continue
                mode = entry.external_attr >> 16
                if mode and not stat.S_ISREG(mode):  # (a wheel holds plain files only; a link written as one would break the signature)
                    raise SystemExit(f"{file}: {entry.filename} is not a plain file (a symbolic link?)")
                view[entry.filename[len(top) + 1:]] = (z.read(entry), bool(mode & 0o111))
        main = VIEW_EXE if program == "neo2p.exe" else VIEW_APP_PROGRAM
        if main not in view:
            raise SystemExit(f"{file}: not a neo2p download (no {main} in its folder)")
        if not view[main][1]:
            raise SystemExit(f"{file}: the window program in it is not executable")
        return program, z.read(info), z.read(names["LICENSE"]), z.read(names["NOTICE.md"]), WINDOWS if program == "neo2p.exe" else MACOS, view


def stage(folder, version, program, exe, license_text, notice, view):
    """A copy of python/ with the two programs and the license files in it, and a pyproject.toml that takes them in
    and makes the command neo2p-view."""
    source = REPO / "python"
    shutil.copytree(source / "neo2p", folder / "neo2p", ignore=shutil.ignore_patterns("__pycache__", "bin"))
    with open(folder / "README.md", "w", encoding="utf-8", newline="\n") as f:
        f.write(absolute_links((source / "README.md").read_text("utf-8")))
    bin_folder = folder / "neo2p" / "bin"
    bin_folder.mkdir()
    (bin_folder / program).write_bytes(exe)
    for name, data in (("LICENSE", license_text), ("NOTICE.md", notice)):
        (folder / name).write_bytes(data)       # the wheel's .dist-info/licenses
        (bin_folder / name).write_bytes(data)   # and beside the program, as in the download
    for name, (data, _) in view.items():
        (bin_folder / name).parent.mkdir(parents=True, exist_ok=True)
        (bin_folder / name).write_bytes(data)
    text = (source / "pyproject.toml").read_text("utf-8")
    for old, new in (('license = "GPL-3.0-only"\n', 'license = "GPL-3.0-only"\nlicense-files = ["LICENSE", "NOTICE.md"]\n'),
                     ('[project.urls]\n', '[project.scripts]\nneo2p-view = "neo2p._view:main"\n\n'
                                          f'[project.urls]\nSource = "https://github.com/rysk-t/neo2p/tree/v{program_version(version)}"\n'),
                     ('neo2p = ["bin/*"]\n', 'neo2p = ["bin/**"]\n')):
        if text.count(old) != 1:
            raise SystemExit(f"python/pyproject.toml: {old.strip()!r} is expected once")
        text = text.replace(old, new)
    with open(folder / "pyproject.toml", "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def digest(data):
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def retag(pure, out, platform, executables):
    """The any-platform wheel `pure` written again as one of `platform`: its WHEEL says so, the files of the bin folder
    named in `executables` are executable, RECORD is made again. Returns the new file."""
    executables = {f"neo2p/bin/{name}" for name in executables}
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
            entry.external_attr = (0o100755 if name in executables else 0o100644) << 16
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
    package = package_version()
    version = program_version(package)
    if not re.search(rf"(?<![0-9.])v?{re.escape(version)}(?![0-9.])", dist_zip.stem):
        raise SystemExit(f"{dist_zip.name}: not the package's version {package} (python/pyproject.toml)")
    if "mkl" in dist_zip.stem.lower() and not internal:
        raise SystemExit(f"{dist_zip.name}: the MKL build is for use inside the project only (NOTICE.md)")
    program, exe, license_text, notice, platform, view = from_zip(dist_zip)
    view_program = VIEW_EXE if program == "neo2p.exe" else VIEW_APP_PROGRAM
    if not internal:  # (the version a program shows is in it as text)
        for what, data in (("program", exe), ("window program", view[view_program][0])):
            if not re.search(rb"(?<![0-9.])v" + re.escape(version.encode()) + rb"(?![0-9.])", data):
                raise SystemExit(f"{dist_zip.name}: the {what} in it is not of version {version}")
            if b"Math Kernel Library" in data:
                raise SystemExit(f"{dist_zip.name}: the {what} in it is built with Intel MKL, for use inside the project only (NOTICE.md)")
            if f"v{version}-dirty".encode() in data:
                raise SystemExit(f"{dist_zip.name}: the {what} in it was built from changed files (its version says -dirty)")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="neo2p-wheel-") as tmp:
        tmp = Path(tmp)
        stage(tmp / "src", package, program, exe, license_text, notice, view)
        done = subprocess.run([sys.executable, "-m", "build", "--wheel", "--outdir", str(tmp / "pure"), str(tmp / "src")],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if done.returncode:
            sys.stderr.write(done.stdout.decode("utf-8", "replace"))
            raise SystemExit("the wheel could not be built (python -m build)")
        pure, = (tmp / "pure").glob("*.whl")
        wheel = retag(pure, out, platform, [program, *(name for name, (_, executable) in view.items() if executable)])
    with zipfile.ZipFile(wheel) as z:  # what was promised: the programs as the zip has them, and the app with nothing else in it
        inside = {name[len("neo2p/bin/"):]: z.read(name) for name in z.namelist() if name.startswith("neo2p/bin/")}
        scripts = z.read(next(n for n in z.namelist() if n.endswith(".dist-info/entry_points.txt"))).decode("utf-8")
    want = {program: exe, "LICENSE": license_text, "NOTICE.md": notice, **{name: data for name, (data, _) in view.items()}}
    if inside != want:
        wrong = sorted(n for n in set(inside) | set(want) if inside.get(n) != want.get(n))
        raise SystemExit(f"{wheel.name}: its bin folder is not as the zip's files ({', '.join(wrong)})")
    if "neo2p-view = neo2p._view:main" not in scripts:
        raise SystemExit(f"{wheel.name}: it has no neo2p-view command")
    print(f"{wheel}\n  {wheel.stat().st_size} bytes")
    for name, data in ((program, exe), (view_program, view[view_program][0])):
        print(f"  {name}: {len(data)} bytes, sha256 {hashlib.sha256(data).hexdigest()} (as in {dist_zip.name})")
    return wheel


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("zip", type=Path, help="dist/neo2p-<VERSION>-windows-x64.zip or -macos.zip")
    parser.add_argument("--out", type=Path, default=REPO / "dist", help="where the wheel goes (dist)")
    parser.add_argument("--internal", action="store_true", help="take an MKL build or one of changed files too (not to be given out)")
    args = parser.parse_args()
    build_wheel(args.zip, args.out, args.internal)
