"""Writes python/docs/api.md, the Python package's reference, from the package's docstrings.

    python tools/python_api_reference.py            # writes python/docs/api.md
    python tools/python_api_reference.py --check    # exit code 1 when the file is not what would be written

The page is every public name's signature and docstring, as help() shows them, so it cannot say anything else than the
code does; python/tests/test_docs.py fails when the file is not the one this writes. Python 3.9 or later, with numpy
(the package imports it).
"""
import argparse
import inspect
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGE = ROOT / "python" / "docs" / "api.md"

# The page's parts, in order: a heading and the names under it. Every public name is in one of them (checked).
PARTS = [
    ("Running", ["run", "default_settings", "run_args", "settings_from_suite2p"]),
    ("Results", ["load", "Result", "Plane", "CorrelationMap", "history", "HistoryEntry"]),
    ("Reading a recording", ["open", "Recording"]),
    ("Single stages", ["detect", "extract", "deconvolve"]),
    ("Post-processing", ["postprocess", "PostTable", "cluster_map", "ClusterMap"]),
    ("The program", ["find_exe", "exe_version", "has_progress", "has_frames", "has_replay", "has_extract_run",
                     "has_post", "has_corr_map", "has_cluster_map", "Neo2pError"]),
]


def signature(obj, method=False):
    """The parameters as written in the code, without annotations (the same text on every Python)."""
    try:
        params = list(inspect.signature(obj).parameters.values())
    except (TypeError, ValueError):
        return ""
    if method:
        params = params[1:]
    out, star = [], False
    for p in params:
        text = p.name if p.default is p.empty else f"{p.name}={p.default!r}"
        if p.kind is p.VAR_POSITIONAL:
            text, star = "*" + p.name, True
        elif p.kind is p.VAR_KEYWORD:
            text = "**" + p.name
        elif p.kind is p.KEYWORD_ONLY and not star:
            out.append("*")
            star = True
        out.append(text)
    return "(" + ", ".join(out) + ")"


def members(cls):
    """A class's public methods and properties, by name: (name, signature or "", docstring)."""
    out = []
    for name, value in sorted(vars(cls).items()):
        if name.startswith("_"):
            continue
        if isinstance(value, property):
            out.append((name, "", inspect.getdoc(value) or ""))
        elif inspect.isfunction(value):
            out.append((name, signature(value, method=True), inspect.getdoc(value) or ""))
    return out


def summary(doc):
    """A docstring's first sentence on one line, for a table's cell."""
    first = " ".join(doc.split("\n\n")[0].split())
    if ". " in first:
        first = first.split(". ")[0] + "."
    return first.replace("|", "\\|").replace("<", "&lt;").replace(">", "&gt;")


def block(doc):
    return ["```text", *doc.splitlines(), "```", ""] if doc else []


def public_names(neo2p):
    return sorted(set(neo2p.__all__) - {"__version__"} | {"open"})


def build(neo2p):
    listed = [n for _, names in PARTS for n in names]
    if sorted(listed) != public_names(neo2p):
        raise SystemExit("tools/python_api_reference.py: PARTS and the package's public names differ: "
                         + ", ".join(sorted(set(listed) ^ set(public_names(neo2p)))))
    out = ["# neo2p Python API reference", "",
           "[日本語の一覧](api.ja.md) · [Package README](../README.md) · [Tutorial](tutorial.md) · [Settings](settings.md)", "",
           "Every public name of the `neo2p` package with its signature and docstring, as `help(neo2p.run)` shows them.",
           "This page is written by `tools/python_api_reference.py` from the code: change the docstring, not this file.", ""]
    for title, names in PARTS:
        out += [f"## {title}", "", "| Name | What it is |", "|---|---|"]
        out += [f"| [`neo2p.{n}`](#neo2p{n.lower()}) | {summary(inspect.getdoc(getattr(neo2p, n)) or '')} |" for n in names]
        out.append("")
    for title, names in PARTS:
        for n in names:
            obj = getattr(neo2p, n)
            if inspect.isclass(obj):
                init = "" if issubclass(obj, BaseException) else signature(obj)
                out += [f"### neo2p.{n}", "", f"`class neo2p.{n}{init}`", "", *block(inspect.getdoc(obj) or "")]
                for name, sig, doc in members(obj):
                    out += [f"#### {n}.{name}", "", f"`{n}.{name}{sig}`" + ("" if sig else " (property)"), "", *block(doc)]
            else:
                out += [f"### neo2p.{n}", "", f"`neo2p.{n}{signature(obj)}`", "", *block(inspect.getdoc(obj) or "")]
    return "\n".join(out).rstrip("\n") + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="write nothing; exit code 1 when the page is out of date")
    args = ap.parse_args(argv)
    sys.path.insert(0, str(ROOT / "python"))
    import neo2p

    text = build(neo2p)
    if args.check:
        now = PAGE.read_text("utf-8").replace("\r\n", "\n") if PAGE.exists() else ""
        if now != text:
            print(f"{PAGE} is not what tools/python_api_reference.py writes: run it", file=sys.stderr)
            return 1
        return 0
    PAGE.write_bytes(text.encode("utf-8"))
    print(PAGE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
