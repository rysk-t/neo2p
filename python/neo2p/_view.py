"""The `neo2p-view` command of a wheel with the programs inside: starts the window program the wheel carries.

    neo2p-view                      # the window
    neo2p-view recording.tif        # with a recording; every argument goes to the program as it is

Only such a wheel has the command (tools/build_wheel.py puts it in with the program); the package installed from the
repository's folder has neither.
"""
import os
import subprocess
import sys
from pathlib import Path


def view_path():
    """The window program in the package's own bin folder, or None when the package has none.

    Its real path, not one through a link (an environment under /tmp on macOS): started through one, the macOS
    program prints "sandbox_extension_issue_file_to_process failed" (and runs)."""
    folder = Path(__file__).resolve().parent / "bin"
    path = folder / "neo2p-view.exe" if os.name == "nt" else folder / "neo2p-view.app" / "Contents" / "MacOS" / "neo2p-view"
    return path if path.is_file() else None


def main(argv=None):
    """Runs the window program with the command line's arguments; its exit code is the command's."""
    args = sys.argv[1:] if argv is None else list(argv)
    path = view_path()
    if path is None:
        sys.stderr.write("neo2p-view: this installation of the neo2p package has no window program inside. "
                         "Download neo2p-view from https://github.com/rysk-t/neo2p/releases\n")
        return 1
    if os.name == "nt":
        return subprocess.call([os.fspath(path), *args])
    os.execv(path, [os.fspath(path), *args])  # (the program takes this process's place: its output and exit code are the command's)


if __name__ == "__main__":
    sys.exit(main())
