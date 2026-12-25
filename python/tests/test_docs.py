"""The package's pages (README, docs/) against the package: they cannot name what is not there, or leave out what is.

The tutorial's own run needs the program (NEO2P_EXE) and is skipped without it; the rest needs nothing.
"""
import importlib.util
import inspect
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

PYTHON = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PYTHON))
import neo2p  # noqa: E402
from neo2p import settings as S  # noqa: E402

DOCS = PYTHON / "docs"
PAGES = [PYTHON / "README.md", PYTHON / "README.ja.md", *sorted(DOCS.glob("*.md"))]
TOOL = PYTHON.parent / "tools" / "python_api_reference.py"

try:
    EXE = neo2p.find_exe()
except neo2p.Neo2pError:
    EXE = None


def text(page):
    return page.read_text("utf-8").replace("\r\n", "\n")


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def blocks(page, language):
    return re.findall(r"^```" + language + r"\n(.*?)^```", text(page), re.S | re.M)


def tables(page):
    """{key: [(name, the row's other cells), ...]}: key is a section of the settings ("" the top level), or a
    function's name for the tables under `neo2p.<function>()`."""
    out, key = {}, None
    for line in text(page).splitlines():
        heading = re.match(r"## (.*)", line)
        function = re.match(r"`neo2p\.(\w+)\(\)`", line)
        row = re.match(r"\| `(\w+)` \|(.*)\|$", line)
        if heading:
            name = re.fullmatch(r"`(\w+)`", heading[1])
            key = name[1] if name else "" if heading[1] in ("Top level", "最上位") else None
        elif function:
            key = function[1]
        elif row and key is not None:
            out.setdefault(key, []).append((row[1], row[2]))
    return out


class SettingsPageTests(unittest.TestCase):
    def test_every_setting_is_on_the_page_and_nothing_else(self):
        for page in (DOCS / "settings.md", DOCS / "settings.ja.md"):
            found = tables(page)
            for section, options in S._RUN.items():
                with self.subTest(page=page.name, section=section):
                    self.assertEqual([name for name, _ in found.get(section, [])], list(options))
                    for (name, cells), option in zip(found[section], options.values()):
                        flags = [option.flags[0] + " " + option.word] if isinstance(option, S._File) else option.flags
                        for flag in flags:
                            self.assertIn(f"`{flag}`", cells, f"{name}: its option")
            for function, options in (("detect", S._DETECT), ("extract", S._EXTRACT), ("deconvolve", S._DECONVOLVE)):
                with self.subTest(page=page.name, function=function):
                    self.assertEqual([name for name, _ in found.get(function, [])], list(options))
            self.assertEqual(set(found), set(S._RUN) | {"detect", "extract", "deconvolve"})

    def test_both_languages_name_the_same_options_and_values(self):
        """What is in backticks in the option and the value column (a run's settings), or in the one column before
        the meaning (the other functions'). The words around them, the meaning and the default are not compared."""
        en, ja = tables(DOCS / "settings.md"), tables(DOCS / "settings.ja.md")
        for key in en:
            columns = 2 if key in S._RUN else 1
            for (name, a), (_, b) in zip(en[key], ja[key]):
                with self.subTest(setting=name):
                    self.assertEqual(*([re.findall(r"`[^`]+`", cell) for cell in row.split("|")[:columns]] for row in (a, b)))


class ApiPageTests(unittest.TestCase):
    def members(self):
        for name in sorted(set(neo2p.__all__) - {"__version__"} | {"open"}):
            obj = getattr(neo2p, name)
            yield f"neo2p.{name}"
            if inspect.isclass(obj):
                for member, value in vars(obj).items():
                    if not member.startswith("_") and (isinstance(value, property) or inspect.isfunction(value)):
                        yield f"{name}.{member}"

    @unittest.skipUnless(TOOL.exists(), "tools/python_api_reference.py (the repository's)")
    def test_the_page_is_what_the_tool_writes(self):
        self.assertEqual(text(DOCS / "api.md"), module(TOOL, "python_api_reference").build(neo2p),
                         "run tools/python_api_reference.py")

    def test_every_public_name_has_a_docstring(self):
        for name in self.members():
            owner, _, member = name.partition(".")
            obj = getattr(neo2p if owner == "neo2p" else getattr(neo2p, owner), member)
            with self.subTest(name=name):
                self.assertTrue(inspect.getdoc(obj), "no docstring")

    def test_the_japanese_list_has_every_name_and_no_other(self):
        named = set(re.findall(r"`((?:neo2p|[A-Z]\w+)\.\w+)`", text(DOCS / "api.ja.md")))
        self.assertEqual(named, set(self.members()))


class PageTests(unittest.TestCase):
    def test_cnn_names_and_selectors(self):
        models = {"neoSoma CNN 1.0 Light": "neosoma-cnn", "neoSoma CNN 1.0 Max": "neosoma-residual-cnn"}
        for suffix in (".md", ".ja.md"):
            readme = text(PYTHON / ("README" + suffix))
            for name, selector in models.items():
                with self.subTest(language=suffix, name=name):
                    section = readme.partition("## " + name + "\n")[2].partition("\n## ")[0]
                    self.assertIn(f'detector="{selector}"', section)
                    for page in ("api", "settings"):
                        reference = text(DOCS / (page + suffix))
                        self.assertIn(name, reference)
                        self.assertIn(f'"{selector}"', reference)

    def test_the_python_examples_are_python(self):
        for page in PAGES:
            for n, code in enumerate(blocks(page, "python")):
                with self.subTest(page=page.name, block=n):
                    compile(code, f"{page.name} block {n}", "exec")

    def test_the_examples_name_what_the_package_has(self):
        for page in PAGES:
            for code in blocks(page, "python"):
                for name in set(re.findall(r"\bneo2p\.([A-Za-z_]\w*)", code)):
                    with self.subTest(page=page.name, name=name):
                        self.assertTrue(hasattr(neo2p, name), f"neo2p.{name} is not there")

    def test_the_settings_in_the_examples_are_settings(self):  # neo2p.run(..., name=value): a setting, or run()'s own
        own = set(inspect.signature(neo2p.run).parameters)
        for page in PAGES:
            for code in blocks(page, "python"):
                for call in re.findall(r"neo2p\.run\(([^#\n]*)\)", code):
                    for name in re.findall(r"(?<![\w.\"'])([a-z_]\w*)=", call):
                        with self.subTest(page=page.name, name=name):
                            self.assertTrue(name in own or name in S._SECTION_OF, f"run(..., {name}=) is not a setting")

    def test_the_links_lead_somewhere(self):
        for page in PAGES:
            for target in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", text(page)):
                if re.match(r"[a-z]+:", target):
                    continue
                with self.subTest(page=page.name, target=target):
                    self.assertTrue((page.parent / target).exists(), "no such file")


@unittest.skipUnless(EXE and neo2p.has_cluster_map() and neo2p.has_corr_map(), "set NEO2P_EXE to a neo2p program with --cluster-map")
class TutorialTests(unittest.TestCase):
    def test_the_tutorial_runs(self):
        tutorial = module(PYTHON / "examples" / "tutorial.py", "tutorial")
        with tempfile.TemporaryDirectory(prefix="neo2p-py-test-") as tmp:
            found = tutorial.main(["--synthetic", os.path.join(tmp, "work"), "--quiet"])
            plane, post = found["plane"], found["post"]
            self.assertGreater(len(plane.cells), 0)
            self.assertEqual(post.traces.shape, (len(plane.cells), plane.F.shape[1]))
            self.assertEqual(found["first"].shape, found["corrected"].shape)
            self.assertEqual(found["corr"].maps[plane.index].shape, plane.meanImg.shape)
            self.assertEqual(found["painted"].shape, plane.meanImg.shape)
            self.assertEqual(len(found["clusters"].labels), len(post.traces))
            self.assertLess(len(found["stricter"]), len(plane.stat))
            self.assertEqual(len(found["result"].history()), 1)
            del found, plane, post


if __name__ == "__main__":
    unittest.main()
