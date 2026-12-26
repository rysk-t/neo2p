"""The settings and the options made from them (no neo2p program needed)."""
import re
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import neo2p  # noqa: E402
from neo2p import settings as S  # noqa: E402

COMMANDS = Path(__file__).resolve().parents[2] / "src" / "commands.cpp"


class RunArgsTests(unittest.TestCase):
    def test_defaults_give_no_options(self):
        s = neo2p.default_settings()
        self.assertEqual(neo2p.run_args(s), [])
        self.assertIsNone(s["tau"])
        self.assertIsNone(s["detection"]["detector"])
        self.assertEqual(set(s) - set(S._RUN[""]), {"io", "preprocessing", "registration", "detection", "extraction", "classification"})

    def test_names_are_unique(self):  # a setting given by name alone must mean one thing
        names = [k for keys in S._RUN.values() for k in keys]
        self.assertEqual(len(names), len(set(names)))
        self.assertFalse(set(names) & set(S._RUN))

    def test_preset_comes_first_and_false_is_said(self):
        s = {"tau": 0.7, "detection": {"denoise": False, "cells": False}, "preset": "rcamp3"}
        self.assertEqual(neo2p.run_args(s), ["--preset", "rcamp3", "--tau", "0.7", "--no-cells", "--no-denoise"])
        self.assertEqual(neo2p.run_args(denoise=True, cells=True, keep_binned=False), ["--denoise"])

    def test_soma_contour_switches(self):
        self.assertEqual(neo2p.run_args(soma_wand=False), ["--no-soma-wand"])
        self.assertEqual(neo2p.run_args(soma_wand=True), ["--soma-wand"])
        self.assertEqual(neo2p.run_args(soma_multiscale=False), ["--no-soma-multiscale"])
        self.assertEqual(neo2p.run_args({"detection": {"soma_multiscale": True}}), ["--soma-multiscale"])
        self.assertEqual(neo2p.run_args({"detection": {"soma_wand": False}}), ["--no-soma-wand"])

    def test_cnn_contour_switches(self):
        detector = ["--detector", "neosoma-cnn"]
        self.assertEqual(neo2p.run_args(detector="neosoma-cnn"), detector)
        self.assertEqual(neo2p.run_args(detector="neosoma-cnn", cnn_wand=False), detector + ["--no-cnn-wand"])
        self.assertEqual(neo2p.run_args(detector="neosoma-cnn", cnn_wand=True), detector + ["--cnn-wand"])

    def test_cnn_match_diameter_switch(self):
        given = ["--diameter", "8", "--detector", "neosoma-cnn"]
        self.assertEqual(neo2p.run_args(detector="neosoma-cnn", diameter=8), given)  # off: as before
        self.assertEqual(neo2p.run_args(detector="neosoma-cnn", diameter=8, cnn_match_diameter=True),
                         given + ["--cnn-match-diameter"])
        self.assertEqual(neo2p.run_args({"detection": {"cnn_match_diameter": False}}), ["--no-cnn-match-diameter"])
        self.assertEqual(S.cell_args(S._DETECT, dict(detector="neosoma-residual-cnn", cnn_match_diameter=True)),
                         ["--detector", "neosoma-residual-cnn", "--cnn-match-diameter"])
        self.assertEqual(S.cell_args(S._DETECT, dict(detector="neosoma-cnn", cnn_match_diameter=True, diameter=8)),
                         ["--detector", "neosoma-cnn", "--cnn-match-diameter", "--diameter", "8"])

    def test_names_win_over_settings(self):
        self.assertEqual(neo2p.run_args({"tau": 1.0, "registration": {"mc": "rigid"}}, tau=2, mc=None),
                         ["--tau", "2", "--mc", "rigid"])

    def test_values(self):
        self.assertEqual(neo2p.run_args(planes=[0, 2], margins=(1, 2, 3, 4), xy_gaussian=[1.5, 2]),
                         ["--planes", "0,2", "--xy-gaussian", "1.5,2", "--margins", "1,2,3,4"])
        self.assertEqual(neo2p.run_args(margins="auto"), ["--margins", "auto"])  # from the motion correction
        self.assertEqual(neo2p.run_args(planes=3, fs=np.float32(30), threads=np.int64(4), classifier=Path("c.json")),
                         ["--fs", "30.0", "--threads", "4", "--planes", "3", "--classifier", "c.json"])
        self.assertEqual(neo2p.run_args(detect_area=[[(0, 0), (1, 0), (1, 1)], [0.5, 0.5, 1, 0.5, 1, 1]]),
                         ["--detect-area", "0,0,1,0,1,1", "--detect-area", "0.5,0.5,1,0.5,1,1"])
        one = ["--detect-area", "0,0,1,0,1,1"]  # one polygon: flat, its points, an N x 2 array
        self.assertEqual(neo2p.run_args(detect_area=[0, 0, 1, 0, 1, 1]), one)
        self.assertEqual(neo2p.run_args(detect_area=[(0, 0), (1, 0), (1, 1)]), one)
        self.assertEqual(neo2p.run_args(detect_area=np.array([[0, 0], [1, 0], [1, 1]])), one)
        self.assertEqual(neo2p.run_args(detect_area=[[0, 0, 1, 0, 1, 1], [0, 0, 1, 0, 1, 1]]), one + one)

    def test_options_with_an_optional_value(self):
        self.assertEqual(neo2p.run_args(extract_raw=True), ["--extract-raw"])
        self.assertEqual(neo2p.run_args(extract_raw="nearest"), ["--extract-raw", "nearest"])
        self.assertEqual(neo2p.run_args(extract_raw=False), ["--extract-raw", "none"])
        self.assertEqual(neo2p.run_args(scan_bidirectional=True, noise_diagnostics=32),
                         ["--scan-bidirectional", "--noise-diagnostics", "32"])
        self.assertEqual(neo2p.run_args(scan_bidirectional=False, noise_diagnostics=False), ["--scan-bidirectional", "no"])
        self.assertEqual(neo2p.run_args(preprocess="recommended"), ["--preprocess", "recommended"])
        self.assertEqual(neo2p.run_args(preprocess_file="p.json"), ["--preprocess", "file", "p.json"])

    def test_mistakes(self):
        with self.assertRaisesRegex(KeyError, "did you mean 'tau'"):
            neo2p.run_args(tua=1)
        with self.assertRaisesRegex(KeyError, "it is in settings\\['detection'\\]"):
            neo2p.run_args({"detector": "suite2p"})
        with self.assertRaisesRegex(KeyError, "in settings\\['detection'\\].*'registration'"):
            neo2p.run_args({"detection": {"mc": "rigid"}})
        with self.assertRaisesRegex(TypeError, "a dict is needed"):
            neo2p.run_args({"detection": "suite2p"})
        with self.assertRaisesRegex(TypeError, "tau: "):
            neo2p.run_args(tau=True)
        with self.assertRaisesRegex(TypeError, "movie: True or False"):
            neo2p.run_args(movie=1)
        with self.assertRaisesRegex(TypeError, "margins: 4 values"):
            neo2p.run_args(margins=[1, 2])
        with self.assertRaises(ValueError):
            neo2p.run_args(preprocess="none", preprocess_file="p.json")

    def test_cell_args(self):
        self.assertEqual(S.cell_args(S._DETECT, dict(image=(8, 9), detector="suite2p", diameter=None)),
                         ["--image", "8,9", "--detector", "suite2p"])
        with self.assertRaisesRegex(KeyError, "high_pass"):
            S.cell_args(S._DETECT, dict(high_pass=50))


class DownloadNoticeTests(unittest.TestCase):
    """The download of Cellpose-SAM's model and its terms are printed whatever verbose is; nothing else is."""

    NOTICE = ("Cellpose-SAM: downloading the model cpsam_v2 (1233.6 MB) from https://huggingface.co/x to C:\\models\n",
              "Cellpose-SAM: the model is published as BSD-3-Clause; the code of Segment Anything, which Cellpose-SAM "
              "is built on, is Apache-2.0; the authors of Cellpose state that all Cellpose models are trained on data "
              "licensed under CC-BY-NC. See NOTICE.md before a commercial use.\n")

    def test_shown_when_quiet(self):
        from neo2p import _exe
        for line in self.NOTICE:
            self.assertTrue(_exe._shown(line, False), line)
        for line in ("Cellpose-SAM: reading the model C:\\models\\cpsam_v2\n", "  120 / 1233 MB\n", "plane 0: 15 ROIs\n", "\n"):
            self.assertFalse(_exe._shown(line, False), line)
            self.assertTrue(_exe._shown(line, True), line)

    @unittest.skipUnless((COMMANDS.parent / "cellpose" / "store.cpp").is_file(), "outside the repository: no src/cellpose")
    def test_the_program_writes_these_lines(self):
        from neo2p import _exe
        store = (COMMANDS.parent / "cellpose" / "store.cpp").read_text("utf-8")
        name = re.search(r'char name\[\] = "([^"]+)"', (COMMANDS.parent / "cellpose" / "model.h").read_text("utf-8"))[1]
        written = [name + m for m in re.findall(r'std::string\(name\) \+ "(: [^"]+)"', store)]
        for start in _exe._ALWAYS:
            self.assertTrue(any(w.startswith(start) for w in written), start)
        terms = store[store.index("std::string downloadTerms()"):store.index("bool obtain(")]
        said = "".join(re.findall(r'"([^"]*)"', terms))
        for part in ("BSD-3-Clause", "Segment Anything", "Apache-2.0", "CC-BY-NC", "NOTICE.md"):
            self.assertIn(part, said)


@unittest.skipUnless(COMMANDS.is_file(), "outside the repository: no src/commands.cpp")
class ProgramOptionsTests(unittest.TestCase):
    """Every option the program parses is a setting or is listed as not one, and the other way round."""

    @staticmethod
    def parsed(start, end):
        text = COMMANDS.read_text("utf-8")
        a = text.index(start)
        return set(re.findall(r'L"(--[a-z0-9-]+)"', text[a:text.index(end, a)]))

    @staticmethod
    def flags(*tables):
        return {f for table in tables for option in table.values() for f in option.flags}

    def test_run(self):
        parsed = self.parsed("\nint runCheck(", "\nCellArgs parseCellArgs(")
        prefixes = {f for f in parsed if f.endswith("-")}
        self.assertEqual(prefixes, set(S._RUN_OTHER_PREFIXES))
        parsed = {f for f in parsed if not f.startswith(tuple(prefixes))}
        known = self.flags(*S._RUN.values()) | set(S._RUN_OTHER)
        self.assertEqual(parsed - known, set(), "options of --run that python/neo2p/settings.py does not know")
        self.assertEqual(known - parsed, set(), "settings whose option --run no longer has")

    def test_detect_and_extract(self):
        parsed = self.parsed("\nCellArgs parseCellArgs(", "\nstruct MappedMovie")
        known = self.flags(S._DETECT, S._EXTRACT) | set(S._CELLS_OTHER)
        self.assertEqual(parsed - known, set(), "options of --detect / --extract that settings.py does not know")
        self.assertEqual(known - parsed, set(), "options --detect / --extract no longer have")


    def test_info_frames_and_deconvolve(self):
        read = self.parsed("\nstruct ReadArgs {", "\nint infoCheck(")
        frames = self.parsed("\nint framesCheck(", "\nint extractRunCheck(")
        known = self.flags(S._READ, S._FRAMES) | set(S._READ_OTHER)
        self.assertEqual((read | frames) - known, set(), "options of --info / --frames that settings.py does not know")
        self.assertEqual(known - (read | frames), set(), "options --info / --frames no longer have")
        self.assertEqual(self.parsed("\nint deconvolveCheck(", "\nint corrMapCheck("), self.flags(S._DECONVOLVE))
        self.assertEqual(self.parsed("\nint clusterMapCheck(", "\nbool runCommand("), self.flags(S._CLUSTER_MAP))
        corr = self.parsed("\nint corrMapCheck(", "\nint clusterMapCheck(")
        self.assertEqual(corr, self.flags(S._CORR_MAP) | {"--progress"}, "--corr-map's options and settings._CORR_MAP")
        self.assertEqual(self.parsed("\nint extractRunCheck(", "\nint deconvolveCheck("), self.flags(S._EXTRACT_RUN))


POST = COMMANDS.parent / "s2p_post.cpp"


@unittest.skipUnless(POST.is_file(), "outside the repository: no src/s2p_post.cpp")
class PostKeysTests(unittest.TestCase):
    """postprocess()'s settings are the keys the program's spec takes (it takes no notice of one it does not know)."""

    def test_keys(self):
        import inspect

        from neo2p import post

        text = POST.read_text("utf-8")
        body = text[text.index("\nbool fromJson("):text.index("\nnlohmann::json toJson(")]
        read = set(re.findall(r'pick\(j, "(\w+)"', body)) | set(re.findall(r'j\.value\("(\w+)"', body))
        self.assertGreater(len(read), 15)
        self.assertEqual(read - set(post.POST_KEYS), set(), "keys of the spec that post.py does not know")
        self.assertEqual(set(post.POST_KEYS) - read, set(), "keys the spec no longer has")
        own = {"results", "out", "csv", "exe", "verbose"}
        self.assertEqual(set(inspect.signature(post.postprocess).parameters) - own, set(post.POST_KEYS))


@unittest.skipUnless((COMMANDS.parents[1] / "CMakeLists.txt").is_file(), "outside the repository: no CMakeLists.txt")
class VersionTests(unittest.TestCase):
    def test_the_package_has_the_programs_version(self):  # a release changes CMakeLists.txt's: these two with it
        # (or the program's with .postN: the package alone released again, with the same programs)
        cmake = (COMMANDS.parents[1] / "CMakeLists.txt").read_text("utf-8")
        version = re.search(r"project\(neo2p VERSION ([0-9.]+)", cmake)[1]
        self.assertEqual(re.sub(r"\.post\d+$", "", neo2p.__version__), version, "python/neo2p/__init__.py")
        self.assertIn(f'\nversion = "{neo2p.__version__}"\n', (COMMANDS.parents[1] / "python" / "pyproject.toml").read_text("utf-8"))


class FromSuite2pTests(unittest.TestCase):
    def test_new(self):  # suite2p 1.x
        settings = {
            "tau": 0.7, "fs": 30.0, "diameter": [12.0, 12.0], "run": {"do_registration": True},
            "registration": {"nonrigid": False, "block_size": (128, 128), "maxregshift": 0.2, "smooth_sigma": 1.15},
            "detection": {"algorithm": "sparsery", "denoise": True, "nbins": 4000, "highpass_time": 50, "threshold_scaling": 0.5,
                          "sparsery_settings": {"max_ROIs": 3000, "spatial_scale": 2},
                          "sourcery_settings": {"max_iterations": 20}},
            "classification": {"classifier_path": "my.npy"}, "extraction": {"neuropil_coefficient": 0.8},
        }
        s, skipped = neo2p.settings_from_suite2p(settings, db={"nplanes": 2, "nchannels": 1})
        self.assertEqual(neo2p.run_args(s), [
            "--tau", "0.7", "--fs", "30.0", "--diameter", "12.0", "--mc", "rigid", "--mc-block", "128", "--detector", "suite2p",
            "--nbins", "4000", "--threshold", "0.5", "--spatial-scale", "2", "--high-pass", "50", "--denoise",
            "--max-iterations", "3000"])
        self.assertEqual(set(skipped), {"maxregshift", "classifier_path", "neuropil_coefficient", "nplanes"})

    def test_old(self):  # suite2p 0.14's ops: its max_iterations is a count of iterations, not neo2p's limit of ROIs
        ops = {"tau": 1.0, "fs": 10.0, "diameter": 0, "do_registration": 0, "nonrigid": True, "block_size": [128, 64],
               "sparse_mode": True, "threshold_scaling": 1.0, "spatial_scale": 0, "high_pass": 100, "denoise": 0,
               "max_iterations": 20, "nbinned": 5000, "neucoeff": 0.7, "classifier_path": "c.json", "nplanes": 1}
        s, skipped = neo2p.settings_from_suite2p(ops)
        self.assertEqual(neo2p.run_args(s), [
            "--tau", "1.0", "--fs", "10.0", "--mc", "none", "--detector", "suite2p", "--nbins", "5000", "--threshold", "1.0",
            "--spatial-scale", "0", "--high-pass", "100", "--no-denoise", "--max-iterations", "5000", "--classifier", "c.json"])
        self.assertEqual(set(skipped), {"block_size"})

    def test_another_detector(self):
        s, skipped = neo2p.settings_from_suite2p({"sparse_mode": False, "diameter": [10, 14]})
        self.assertIsNone(s["detection"]["detector"])
        self.assertEqual(set(skipped), {"algorithm", "diameter"})


if __name__ == "__main__":
    unittest.main()
