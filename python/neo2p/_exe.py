"""The neo2p command-line program: where it is, its version, and running it."""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import warnings
from pathlib import Path

_NAME = "neo2p.exe" if os.name == "nt" else "neo2p"
_checked = set()  # the programs whose version was compared with the package's already
_usages = {}  # program: its usage text
_PROGRESS = "@neo2p-progress "  # a progress line's start (commands.cpp, ProgressLines)
_CANCEL_WAIT = 30  # s: how long a program asked to stop is waited for before it is ended


class Neo2pError(RuntimeError):
    """neo2p could not be run, or ended with an error.

    returncode: the program's exit code (None when it was not run); output: what it printed; log: the end of its
    run.txt, when there is one.
    """

    def __init__(self, message, returncode=None, output="", log=""):
        super().__init__(message)
        self.returncode, self.output, self.log = returncode, output, log


def find_exe(exe=None):
    """The neo2p program's path.

    Looked for in this order: `exe`, the environment variable NEO2P_EXE, the package's own bin folder, PATH.
    """
    for given, what in ((exe, "exe"), (os.environ.get("NEO2P_EXE"), "NEO2P_EXE")):
        if given:
            p = Path(given)
            if p.is_dir():
                p = p / _NAME
            if not p.is_file():
                raise Neo2pError(f"{what}: no neo2p program at {p}")
            return p
    bundled = Path(__file__).parent / "bin" / _NAME
    if bundled.is_file():
        return bundled
    found = shutil.which("neo2p")
    if found:
        return Path(found)
    raise Neo2pError(
        "The neo2p program was not found. Download it from https://github.com/rysk-t/neo2p/releases (or build it), "
        "then put its folder on PATH, set the environment variable NEO2P_EXE to its path, or pass exe=...")


def _popen(args, stdin=subprocess.DEVNULL, **kw):
    if os.name == "nt":  # no console window when Python has none (Jupyter, pythonw)
        kw.setdefault("creationflags", subprocess.CREATE_NO_WINDOW)
    try:
        return subprocess.Popen([os.fspath(a) for a in args], stdin=stdin, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, **kw)
    except OSError as e:
        raise Neo2pError(f"{args[0]} could not be started: {e}{_quarantine(args[0])}") from e


def _quarantine(path):
    """macOS: what to do when a downloaded program is not let run."""
    if sys.platform != "darwin":
        return ""
    return ("\nIf macOS blocked the downloaded program, allow it once with: "
            f"xattr -dr com.apple.quarantine '{Path(path).parent}'")


def exe_version(exe=None):
    """What `neo2p --version` prints, such as "neo2p v0.9.5 (2ab3246)"."""
    path = find_exe(exe)
    with _popen([path, "--version"]) as p:
        out = p.communicate()[0].decode("utf-8", "replace").strip()
    if p.returncode != 0:
        raise Neo2pError(f"{path} --version failed ({p.returncode}): {out}", p.returncode, out)
    return out


def _check_version(path):
    """Warns once when the program's major.minor version is not the package's."""
    if path in _checked:
        return
    _checked.add(path)
    from . import __version__

    try:
        m = re.search(r"\bv(\d+)\.(\d+)", exe_version(path))
        found = m[0] if m else "of an unknown version"
    except Neo2pError as e:
        if "AVX2" in e.output:  # it does not run on this processor at all: the command itself says so, next
            return
        m, found = None, "without --version (an old one)"  # a program from before it had --version
    if not m or [int(m[1]), int(m[2])] != [int(x) for x in __version__.split(".")[:2]]:
        warnings.warn(f"neo2p program {found} at {path} and the Python package {__version__} are different versions; "
                      "options may not match", stacklevel=3)


# Shown whatever `verbose` is: the download of Cellpose-SAM's model (1.23 GB) and the terms it comes under, which the
# program tells when a download starts (src/cellpose/store.cpp: obtain, downloadTerms). Nothing is asked.
_ALWAYS = ("Cellpose-SAM: downloading the model ", "Cellpose-SAM: the model is published as ")


def _shown(line, verbose):
    return verbose or line.startswith(_ALWAYS)


def _write(text):
    """Printed, with what the console's encoding does not have replaced (a Japanese Windows console: the planes' ·)."""
    try:
        sys.stdout.write(text)
    except UnicodeEncodeError:
        encoding = sys.stdout.encoding or "ascii"
        sys.stdout.write(text.encode(encoding, "replace").decode(encoding))
    sys.stdout.flush()


def print_progress(stage, done, total):
    """run()'s progress=True: a line per call, "Motion correction 469 / 3000"."""
    _write(f"{stage} {done} / {total}\n" if total else f"{stage}\n")


def progress_function(progress):
    """What a `progress` argument asks for: True the printing one, False or None none, else the function given."""
    if progress is True:
        return print_progress
    if progress is None or progress is False:
        return None
    if not callable(progress):
        raise TypeError(f"progress: a function, True or False is needed, not {type(progress).__name__}")
    return progress


def _usage(exe):
    path = find_exe(exe)
    if path not in _usages:
        with _popen([path]) as p:  # no command: it prints its usage
            _usages[path] = p.communicate()[0].decode("utf-8", "replace")
    return _usages[path]


def has_progress(exe=None):
    """Whether this neo2p program has --run's --progress: progress lines, and stopping cleanly when asked."""
    return "--progress" in _usage(exe)


def has_frames(exe=None):
    """Whether this neo2p program has --info, --frames and --deconvolve: open() and deconvolve()."""
    return "--info PATH" in _usage(exe)  # (not "--frames": --scan-estimate has an option of that name)


def has_post(exe=None):
    """Whether this neo2p program has --post-run: postprocess()."""
    return "--post-run RESULTS" in _usage(exe)


def has_replay(exe=None):
    """Whether this neo2p program has --frames --from: Plane.frames()."""
    return "--from OUTDIR" in _usage(exe)


def has_cluster_map(exe=None):
    """Whether this neo2p program has --cluster-map: cluster_map()."""
    return "--cluster-map TRACES" in _usage(exe)


def has_corr_map(exe=None):
    """Whether this neo2p program has --corr-map: Plane.correlation_map()."""
    return "--corr-map PATH" in _usage(exe)


def has_extract_run(exe=None):
    """Whether this neo2p program has --extract --from: Plane.extract()."""
    return "--extract STAT.json PATH OUTDIR --from" in _usage(exe)


def _stop(p):
    """Asks a program run with --progress to stop - the line "cancel" on its input - and waits for it, at most
    _CANCEL_WAIT s; what it still prints is dropped. Interrupting again gives up the wait."""
    timer = threading.Timer(_CANCEL_WAIT, p.kill)
    timer.start()
    try:
        p.stdin.write(b"cancel\n")
        p.stdin.flush()
        for _ in p.stdout:
            pass
        p.wait()
    except BaseException:  # interrupted again, or its input is closed: the caller ends it
        pass
    finally:
        timer.cancel()


def run_cli(args, exe=None, verbose=False, log=None, progress=None, driven=False):
    """Runs neo2p with `args` and returns what it printed.

    verbose: its output is also printed as it comes (the download of Cellpose-SAM's model and its terms are printed
    either way). log: the run.txt the command writes, quoted in the error.
    driven: `args` has --progress; its progress lines go to progress(stage, done, total) and are not output.
    Raises Neo2pError when the exit code is not 0. Interrupting (Ctrl-C, Jupyter's stop), or an exception from
    `progress`, stops the program: cleanly when driven, at once otherwise.
    """
    path = find_exe(exe)
    _check_version(path)
    lines = []
    p = _popen([path, *args], stdin=subprocess.PIPE if driven else subprocess.DEVNULL)
    try:
        for raw in p.stdout:
            line = raw.decode("utf-8", "replace")
            at = line.find(_PROGRESS) if driven else -1
            if at >= 0:  # a progress line (after the start of a warning, should the two have met)
                line, mark = line[:at], line[at + len(_PROGRESS):]
                if progress is not None:
                    try:
                        now = json.loads(mark)
                        now = str(now["stage"]), int(now["done"]), int(now["total"])
                    except (ValueError, KeyError, TypeError):
                        now = None  # not a whole line
                    if now is not None:
                        progress(*now)  # what it raises stops the run (below) and comes out
                if not line:
                    continue
            lines.append(line)
            if _shown(line, verbose):
                _write(line)
        p.wait()
    except BaseException:
        if driven:
            _stop(p)
        p.kill()
        p.wait()
        raise
    finally:
        p.stdout.close()
        if p.stdin is not None:
            try:
                p.stdin.close()
            except OSError:
                pass
    output = "".join(lines)
    if p.returncode != 0:
        tail = ""
        if log is not None and Path(log).is_file():
            tail = "\n".join(Path(log).read_text("utf-8", "replace").strip().splitlines()[-5:])
        reason = output.strip() or tail or "no message"
        if p.returncode < 0:  # ended by a signal (macOS: -9 for a quarantined download)
            reason += _quarantine(path)
        raise Neo2pError(f"neo2p failed (exit code {p.returncode}): {reason}", p.returncode, output, tail)
    return output
