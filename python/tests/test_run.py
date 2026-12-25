"""The functions against the neo2p program itself, on a small synthetic recording.

Needs the program: set NEO2P_EXE to it (or have it on PATH); skipped otherwise.
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import neo2p  # noqa: E402
import synthetic  # noqa: E402

try:
    EXE = neo2p.find_exe()
except neo2p.Neo2pError:
    EXE = None

FS = 30


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


@unittest.skipUnless(EXE, "set NEO2P_EXE to the neo2p program")
class ProgramTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="neo2p-py-test-")
        cls.root = Path(cls.tmp.name)
        cls.tif = cls.root / "rec.tif"
        synthetic.write_tiff(cls.tif, synthetic.movie())
        cls.res = neo2p.run(cls.tif, cls.root / "out", fs=FS, keep_binned=True, data_bin=True)

    @classmethod
    def tearDownClass(cls):
        del cls.res
        cls.tmp.cleanup()

    def test_version(self):
        self.assertRegex(neo2p.exe_version(), r"^neo2p v\d+\.\d+")

    def test_run_gives_what_the_command_line_gives(self):
        # the same options through the function and typed: the same bytes (issue 18)
        a = neo2p.run(self.tif, self.root / "a", {"fs": FS, "registration": {"mc": "rigid"}}, detector="suite2p", threads=2)
        subprocess.run([str(EXE), "--run", str(self.tif), str(self.root / "b"), "--fs", str(FS), "--mc", "rigid",
                        "--detector", "suite2p", "--threads", "2"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.assertGreater(len(a.planes[0].stat), 0)
        for name in ("F.npy", "Fneu.npy", "spks.npy", "iscell.npy", "stat.npy", "stat.json", "meanImg.npy", "max_proj.npy"):
            self.assertEqual(digest(self.root / "a" / "plane0" / name), digest(self.root / "b" / "plane0" / name), name)
        self.assertEqual(a.planes[0].ops.get("detector", "suite2p"), "suite2p")  # ops names only the other detectors

    def test_results(self):
        p = self.res.planes[0]
        n = len(p.stat)
        self.assertGreaterEqual(n, 8)  # 14 cells were put in
        frames = synthetic.movie().shape[0]
        for a in (p.F, p.Fneu, p.spks):
            self.assertEqual((a.shape, a.dtype), ((n, frames), np.float32))
        self.assertEqual(p.iscell.shape, (n, 2))
        self.assertEqual(p.meanImg.shape, (128, 128))
        self.assertEqual((p.ops["nframes"], p.ops["fs"]), (frames, FS))
        self.assertEqual(p.movie().shape, (frames, 128, 128))
        self.assertIn("frames read", self.res.log)

    def test_stat_json_reads_as_stat_npy(self):
        p = self.res.planes[0]
        pickled = np.load(p.path / "stat.npy", allow_pickle=True)
        self.assertEqual(len(p.stat), len(pickled))
        for mine, theirs in zip(p.stat, pickled):
            self.assertLessEqual(set(theirs), set(mine))
            for key, value in theirs.items():
                if isinstance(value, np.ndarray):
                    self.assertEqual(mine[key].dtype, value.dtype, key)
                    np.testing.assert_array_equal(mine[key], value, key)
                else:
                    np.testing.assert_allclose(mine[key], value, rtol=1e-6, equal_nan=True, err_msg=key)
        self.assertEqual({k: v for k, v in p.ops.items()},
                         json.loads((p.path / "ops.json").read_text("utf-8")))

    def assert_same_masks(self, actual, expected):
        self.assertGreater(len(expected), 0)
        self.assertEqual(len(actual), len(expected))
        for a, b in zip(actual, expected):
            for key in ("ypix", "xpix", "lam"):
                np.testing.assert_array_equal(a[key], b[key], err_msg=key)

    def test_detect_then_extract(self):
        p = self.res.planes[0]
        stat = neo2p.detect(p.path / "binned.npy")
        bins = np.load(p.path / "binned.npy")
        self.assert_same_masks(neo2p.detect(bins, threads=2), stat)
        self.assert_same_masks(neo2p.detect(np.asfortranarray(bins, dtype=np.float64), threads=2), stat)
        self.assertIn("soma_score", stat[0])
        mov = p.movie()
        plane = neo2p.extract(stat, mov, fs=FS, tau=1.0, classifier="builtin:neosoma")
        self.assertIsNone(plane.path)
        self.assertEqual(plane.F.shape, (len(stat), mov.shape[0]))
        self.assertEqual(plane.iscell.shape, (len(stat), 2))
        self.assertEqual(len(plane.stat), len(stat))
        del mov

    def test_plane_detect_repeats_crop_and_decay(self):
        out = self.root / "repeat"
        p = neo2p.run(self.tif, out, fs=29.965, tau=0.7, bin=7, keep_binned=True, margins=(5, 8, 9, 6),
                       diameter=10, soma_threshold=3.7, soma_polarity="bright", max_iterations=8, threads=2).planes[0]
        self.assertNotEqual(p.ops["soma_tau_bins"], 1)
        self.assertGreater(p.ops["crop"][0], 0)
        before = {f: digest(p.path / f) for f in ("stat.json", "ops.json", "binned.npy")}
        plane = neo2p.load(out, allow_pickle=False, mmap=True).planes[0]
        stat = plane.detect(threads=2)
        self.assert_same_masks(stat, p.stat)
        if neo2p.has_extract_run():
            traces = plane.extract(stat, threads=2)
            for key in ("F", "Fneu", "spks"):
                np.testing.assert_array_equal(getattr(traces, key), getattr(p, key), err_msg=key)
        self.assertEqual(len(plane.detect(max_iterations=3)), 3)
        with self.assertRaisesRegex(KeyError, "crop"):
            plane.detect(crop=(0, 0))
        self.assertEqual(before, {f: digest(p.path / f) for f in before})

    def test_soma_wand_default_and_replay(self):
        out = self.root / "soma-wand"
        res = neo2p.run(self.tif, out, fs=10, mc="none", keep_binned=True, threads=2)
        p = res.planes[0]
        self.assertTrue(p.ops["detect"]["soma_wand"])
        self.assertTrue(p.ops["soma_wand"])
        self.assertNotIn("cnn_wand", p.ops["detect"])
        self.assertGreaterEqual(p.ops["soma_wand_changed"], 0)
        hist, = res.history()
        self.assertTrue(hist.settings["detection"]["somaWand"])
        self.assert_same_masks(p.detect(threads=2), p.stat)
        self.assert_same_masks(p.detect(soma_wand=True, threads=2), p.stat)
        unrefined = p.detect(soma_wand=False, threads=2)
        self.assertEqual(len(unrefined), len(p.stat))
        for a, b in zip(unrefined, p.stat):
            np.testing.assert_array_equal(a["med"], b["med"])
            np.testing.assert_array_equal(np.sort(a["lam"]), np.sort(b["lam"]))
        # Only older runs are missing the saved choice. Replay their original masks.
        path = p.path / "ops.json"
        legacy = json.loads(path.read_text("utf-8"))
        del legacy["detect"]["soma_wand"], legacy["soma_wand"], legacy["soma_wand_changed"]
        path.write_text(json.dumps(legacy), encoding="utf-8")
        self.assert_same_masks(p.detect(threads=2), unrefined)
        self.assert_same_masks(p.detect(soma_wand=True, threads=2), p.stat)
        off = neo2p.run(self.tif, self.root / "soma-off", fs=10, mc="none", keep_binned=True,
                        detector="neosoma", soma_wand=False, threads=2)
        plane = off.planes[0]
        self.assertFalse(plane.ops["detect"]["soma_wand"])
        self.assertFalse(plane.ops["soma_wand"])
        self.assertEqual(plane.ops["soma_wand_changed"], 0)
        hist, = off.history()
        self.assertFalse(hist.settings["detection"]["somaWand"])
        self.assert_same_masks(plane.stat, unrefined)
        self.assert_same_masks(plane.detect(threads=2), unrefined)

    def test_soma_multiscale(self):
        from neo2p._run import _detect_settings
        f = self.res.planes[0].path / "binned.npy"
        for detector in ("neosoma", "neosoma-cnn"):
            opts = dict(detector=detector, threads=2)
            if detector == "neosoma-cnn":
                opts["cnn_device"] = "cpu"
            dest = self.root / ("scales-" + detector)
            rows = neo2p.detect(f, dest, **opts)
            info = json.loads((dest / "detect.json").read_text("utf-8"))
            self.assertTrue(info["soma_multiscale"])
            offsets = [r.get("soma_diameter_offset_pct", 0) for r in rows]
            self.assertEqual(info["soma_scale_candidates"],
                             {"smaller": offsets.count(-15), "larger": offsets.count(15)})
            off = neo2p.detect(f, soma_multiscale=False, **opts)
            self.assertEqual(len(off), offsets.count(0))
            self.assert_same_masks(rows[:len(off)], off)
            self.assert_same_masks(rows, neo2p.detect(f, soma_multiscale=True, **opts))
            result = neo2p.run(self.tif, self.root / ("single-" + detector), fs=10, mc="none",
                               keep_binned=True, soma_multiscale=False, **opts)
            p = result.planes[0]
            self.assertFalse(p.ops["soma_multiscale"])
            self.assertFalse(p.ops["detect"]["soma_multiscale"])
            self.assertNotIn("soma_scale_candidates", p.ops)
            hist, = result.history()
            self.assertFalse(hist.settings["detection"]["somaMultiScale"])
            self.assert_same_masks(p.detect(threads=2), p.stat)
            path = p.path / "ops.json"
            legacy = json.loads(path.read_text("utf-8"))
            del legacy["detect"]["soma_multiscale"], legacy["soma_multiscale"]
            self.assertFalse(_detect_settings(legacy)[1]["soma_multiscale"])
            path.write_text(json.dumps(legacy), encoding="utf-8")
            self.assert_same_masks(p.detect(threads=2), p.stat)
        for flag in (True, False):
            with self.assertRaisesRegex(neo2p.Neo2pError, "requires --detector"):
                neo2p.detect(f, detector="suite2p", soma_multiscale=flag)
        for opts in ({"detector": "suite2p"}, {"cells": False}):
            with self.assertRaisesRegex(neo2p.Neo2pError, "requires --detector"):
                neo2p.run(self.tif, self.root / "invalid-scale", fs=10, soma_multiscale=True, **opts)

    def test_review_candidates_in_extract(self):
        p = self.res.planes[0]
        source = p.path / "data.bin"
        first = [dict(r) for r in p.stat[:3]]
        self.assertEqual(len(first), 3)
        first[2].update(soma_diameter_offset_pct=-15, soma_score=.99)

        def extract(rows, classifier=None):
            return neo2p.extract(rows, source, fs=FS, tau=1., classifier=classifier, threads=2)

        for classifier in (None, "builtin:neosoma"):
            base = extract(first[:2], classifier)
            extra = extract(first, classifier)
            self.assertEqual(extra.stat[2]["soma_diameter_offset_pct"], -15)
            np.testing.assert_array_equal(extra.F[:2], base.F)
            np.testing.assert_array_equal(extra.Fneu[:2], base.Fneu)
            np.testing.assert_array_equal(extra.spks[:2], base.spks)
            np.testing.assert_allclose(extra.iscell[2], [0., .99])
            if classifier:
                np.testing.assert_array_equal(extra.iscell[:2], base.iscell)
            else:
                self.assertFalse(base.has("iscell.npy"))
                self.assertTrue(np.isnan(extra.iscell[:2, 1]).all())
                self.assertEqual(list(extra.iscell[:2, 0]), [1., 1.])
        first[2]["soma_diameter_offset_pct"] = 99
        with self.assertRaisesRegex(neo2p.Neo2pError, "soma_diameter_offset_pct"):
            extract(first)

    def test_soma_wand_options(self):
        f = self.res.planes[0].path / "binned.npy"
        for mode in (True, False):
            dest = self.root / ("soma-detect-" + str(mode))
            neo2p.detect(f, dest, soma_wand=mode, threads=2)
            info = json.loads((dest / "detect.json").read_text("utf-8"))
            self.assertIs(info["soma_wand"], mode)
            self.assertNotIn("cnn_wand", info)
            if not mode:
                self.assertEqual(info["soma_wand_changed"], 0)
            for detector in ("suite2p", "neosoma-cnn"):
                with self.subTest(detector=detector, mode=mode), self.assertRaisesRegex(neo2p.Neo2pError, "requires --detector"):
                    neo2p.detect(f, detector=detector, soma_wand=mode)
        for opts in ({"detector": "neosoma-cnn"}, {"detector": "suite2p"}, {"cells": False}):
            with self.subTest(options=opts), self.assertRaisesRegex(neo2p.Neo2pError, "requires --detector"):
                neo2p.run(self.tif, self.root / "wrong-soma-wand", fs=10, soma_wand=False, **opts)

    def test_native_usage_identifies_both_cnn_detectors(self):
        usage = subprocess.run([EXE], capture_output=True, encoding="utf-8").stderr
        self.assertIn("neoSoma CNN 1.0 Light (--detector neosoma-cnn)", usage)
        self.assertIn("--cnn-device auto|cpu|gpu", usage)
        self.assertIn("neoSoma CNN 1.0 Max --detector neosoma-residual-cnn [--cnn-weights FILE.n2pm]", usage)
        self.assertIn("--cnn-diagnostics", usage)

    def test_cnn_detection_replay_and_traces(self):
        out = self.root / "cnn-cpu"
        res = neo2p.run(self.tif, out, fs=10, mc="none", tau=.7, margins=(3, 4, 5, 6), keep_binned=True,
                        detector="neosoma-cnn", cnn_device="cpu", cnn_wand=False, threads=2)
        p = res.planes[0]
        self.assertEqual((p.ops["bin"], p.ops["nbinned"]), (10, 40))
        self.assertEqual(p.ops["detect"]["detector"], "neosoma-cnn")
        self.assertEqual(p.ops["detect"]["cnn_device"], "cpu")
        self.assertFalse(p.ops["detect"]["cnn_wand"])
        self.assertFalse(p.ops["cnn_wand"])
        self.assertFalse(p.ops["detect"]["cnn_extra_candidates"])
        self.assertNotIn("cnn_classifier_model", p.ops)
        self.assertEqual(p.ops["cnn_wand_changed"], 0)
        self.assertEqual(p.ops["cnn_backend"], "CPU")
        self.assertNotIn("cnn_fallback", p.ops)
        self.assertIn("neoSoma CNN 1.0 Light, CPU", res.log)
        self.assertEqual(len(p.ops["cnn_counts"]), 8)
        self.assertFalse(p.ops["cnn_peak_limit_reached"])
        self.assertGreaterEqual(p.ops["cnn_peak_count"], p.ops["found"])
        self.assertIn(f'{p.ops["cnn_peak_count"]} candidate peaks', res.log)
        self.assertFalse(p.ops["classifier"])
        self.assertTrue((p.iscell[:, 0] == 1).all())
        self.assertTrue(np.isnan(p.iscell[:, 1]).all())
        self.assertGreater(len(p.stat), 3)
        scores = [s["cnn_score"] for s in p.stat]
        self.assertTrue(all(0 <= v <= 1 for v in scores))
        self.assertEqual(scores, sorted(scores, reverse=True))
        for s in p.stat:
            self.assertNotIn("soma_score", s)
            self.assertAlmostEqual(float(s["lam"].sum()), 1., places=5)
            self.assertTrue(((s["ypix"] >= 3) & (s["ypix"] < 124)).all())
            self.assertTrue(((s["xpix"] >= 5) & (s["xpix"] < 122)).all())
        hist, = res.history()
        self.assertEqual(hist.detectors, ["neosoma-cnn"])
        self.assertEqual(hist.settings["detection"]["cnnDevice"], "cpu")
        self.assertFalse(hist.settings["detection"]["cnnWand"])
        self.assertEqual(hist.planes[0]["ops"]["cnn_model"], p.ops["cnn_model"])
        stat = p.detect(threads=2)
        self.assert_same_masks(stat, p.stat)
        self.assert_same_masks(p.detect(cnn_device="cpu", max_iterations=2), p.stat[:2])
        with self.assertRaisesRegex(KeyError, "soma_threshold"):
            p.detect(soma_threshold=5)
        traces = p.extract(stat, threads=2)
        for key in ("F", "Fneu", "spks"):
            np.testing.assert_array_equal(getattr(traces, key), getattr(p, key), err_msg=key)

    def test_cnn_wand_default_and_replay(self):
        out = self.root / "cnn-wand"
        res = neo2p.run(self.tif, out, fs=10, mc="none", keep_binned=True, detector="neosoma-cnn",
                        cnn_device="cpu", threads=2)
        p = res.planes[0]
        self.assertTrue(p.ops["detect"]["cnn_wand"])
        self.assertTrue(p.ops["cnn_wand"])
        self.assertFalse(p.ops["detect"]["cnn_extra_candidates"])
        self.assertFalse(p.ops["classifier"])
        self.assertGreaterEqual(p.ops["cnn_wand_changed"], 0)
        hist, = res.history()
        self.assertTrue(hist.settings["detection"]["cnnWand"])
        self.assert_same_masks(p.detect(threads=2), p.stat)
        self.assert_same_masks(p.detect(cnn_wand=True, threads=2), p.stat)
        raw = p.detect(cnn_wand=False, threads=2)
        self.assertEqual(len(raw), len(p.stat))
        for a, b in zip(raw, p.stat):
            self.assertEqual(len(a["xpix"]), len(b["xpix"]))
            np.testing.assert_array_equal(a["med"], b["med"])
        # Recreate a pre-refinement run in this test's temporary directory.
        path = p.path / "ops.json"
        legacy = json.loads(path.read_text("utf-8"))
        del legacy["detect"]["cnn_wand"], legacy["cnn_wand"], legacy["cnn_wand_changed"]
        path.write_text(json.dumps(legacy), encoding="utf-8")
        self.assert_same_masks(p.detect(threads=2), raw)
        self.assert_same_masks(p.detect(cnn_wand=True, threads=2), p.stat)

    def test_cnn_match_diameter_replay(self):
        out = self.root / "cnn-match"
        res = neo2p.run(self.tif, out, fs=10, mc="none", keep_binned=True, detector="neosoma-cnn", cnn_device="cpu",
                        diameter=8, cnn_match_diameter=True, threads=2)
        p = res.planes[0]
        self.assertTrue(p.ops["detect"]["cnn_match_diameter"])
        self.assertTrue(p.ops["cnn_match_diameter"])
        m = p.ops["cnn_match"]
        self.assertEqual((m["diameter_px"], m["factor_requested"], m["factor"], m["clamped"], m["bypass"]),
                         (8, 1.5, 1.5, False, False))
        self.assertEqual(m["grid"], [int(n * 1.5 + 0.5) for n in m["native"]])
        self.assertEqual([s["factor"] for s in m["supplemental"]], [1.5 * 1.18, 1.5 * 0.87])
        self.assertIn("input matched to the diameter x1.5", res.log)
        hist, = res.history()
        self.assertTrue(hist.settings["detection"]["cnnMatchDiameter"])
        self.assert_same_masks(p.detect(threads=2), p.stat)
        self.assertGreater(len(p.detect(cnn_match_diameter=False, threads=2)), 0)
        # Within 5% of the factor 1 (11.43 to 12.63 px) the option leaves the native result.
        self.assert_same_masks(p.detect(diameter=12.5, cnn_match_diameter=True, threads=2),
                               p.detect(diameter=12.5, threads=2))
        with self.assertRaisesRegex(neo2p.Neo2pError, "not estimated by --auto"):
            neo2p.run(self.tif, self.root / "cnn-match-auto", fs=10, mc="none", detector="neosoma-cnn", auto=True,
                      cnn_match_diameter=True, threads=2)
        with self.assertRaisesRegex(neo2p.Neo2pError, "requires --detector neosoma-cnn"):
            neo2p.run(self.tif, self.root / "cnn-match-neosoma", fs=10, mc="none", diameter=8, cnn_match_diameter=True,
                      threads=2)

    def test_cnn_trace_classifier(self):
        name = "builtin:neosoma-cnn"
        result = neo2p.run(self.tif, self.root / "cnn-review", fs=10, mc="none", tau=.7, keep_binned=True,
                           data_bin=True, detector="neosoma-cnn", cnn_device="cpu", cnn_wand=True,
                           classifier=name, threads=2)
        p = result.planes[0]
        self.assertEqual(p.ops["classifier"], name)
        self.assertTrue(p.ops["cnn_classifier_model"].startswith("cnn-cell-"))
        self.assertEqual(p.ops["cnn_classifier_cut"], .3)
        self.assertTrue(p.ops["detect"]["cnn_extra_candidates"])
        self.assertTrue(p.ops["cnn_wand"])
        history, = result.history()
        self.assertEqual(history.settings["classifier"], name)
        self.assertEqual(history.planes[0]["ops"]["cnn_classifier_model"], p.ops["cnn_classifier_model"])
        self.assertEqual(p.iscell.shape, (len(p.stat), 2))
        self.assertTrue(np.isfinite(p.iscell).all())
        self.assertTrue(((p.iscell[:, 1] >= 0) & (p.iscell[:, 1] <= 1)).all())
        np.testing.assert_array_equal(p.iscell[:, 0], p.iscell[:, 1] >= .3)
        self.assertFalse(np.array_equal(p.iscell[:, 1], [s["cnn_score"] for s in p.stat]))
        shortlisted = p.detect(cnn_extra_candidates=False, threads=2)
        stat = p.detect(threads=2)
        self.assertGreater(len(stat), len(shortlisted))
        self.assert_same_masks(stat, p.stat)
        movie = p.movie()
        replay = neo2p.extract(stat, movie, fs=10, tau=.7, classifier=name, threads=2)
        np.testing.assert_allclose(replay.iscell, p.iscell, rtol=0, atol=1e-7)
        if neo2p.has_extract_run():
            np.testing.assert_allclose(p.extract(stat, classifier=name, threads=2).iscell, p.iscell, rtol=0, atol=1e-7)
        del stat[0]["cnn_score"]
        with self.assertRaisesRegex(neo2p.Neo2pError, "cnn_score"):
            neo2p.extract(stat, movie, fs=10, tau=.7, classifier=name, threads=2)
        del movie
        given = self.root / "hand-drawn.json"
        given.write_text(json.dumps({"rois": [{"x": 50, "y": 50}]}), encoding="utf-8")
        for options in ({"detector": "neosoma"}, {"detector": "neosoma-cnn", "rois": given},
                        {"detector": "neosoma-cnn", "cells": False}):
            with self.subTest(options=options), self.assertRaisesRegex(neo2p.Neo2pError, "requires --detector neosoma-cnn"):
                neo2p.run(self.tif, self.root / "wrong-classifier", fs=10, classifier=name, **options)

    def test_cnn_auto_uses_gpu_or_reports_cpu_fallback(self):
        bins = self.res.planes[0].path / "binned.npy"
        out = self.root / "cnn-auto"
        auto = neo2p.detect(bins, out, detector="neosoma-cnn", threads=2)
        info = json.loads((out / "detect.json").read_text("utf-8"))
        self.assertEqual(info["cnn_device"], "auto")
        self.assertEqual(info["detector"], "neosoma-cnn")
        self.assertTrue(info["cnn_wand"])
        self.assertFalse(info["cnn_extra_candidates"])
        off = self.root / "cnn-original"
        neo2p.detect(bins, off, detector="neosoma-cnn", cnn_wand=False, threads=2)
        original = json.loads((off / "detect.json").read_text("utf-8"))
        self.assertFalse(original["cnn_wand"])
        self.assertEqual(original["cnn_wand_changed"], 0)
        if info["cnn_backend"] == "CPU":
            self.assertTrue(info["cnn_fallback"])
            device = "cpu"
            with self.assertRaisesRegex(neo2p.Neo2pError, "GPU requested"):
                neo2p.detect(bins, detector="neosoma-cnn", cnn_device="gpu")
        else:
            self.assertIn("OpenCL GPU", info["cnn_backend"])
            self.assertNotIn("cnn_fallback", info)
            device = "gpu"
        self.assert_same_masks(neo2p.detect(bins, detector="neosoma-cnn", cnn_device=device, threads=2), auto)
        for opts, reason in [({"cnn_device": "cpu"}, "requires --detector"),
                             ({"cnn_wand": True}, "requires --detector"),
                             ({"cnn_wand": False}, "requires --detector"),
                             ({"cnn_extra_candidates": True}, "requires --detector"),
                             ({"cnn_device": "other", "detector": "neosoma-cnn"}, "bad option"),
                             ({"detector": "neosoma-cnn", "soma_threshold": 2}, "does not apply")]:
            with self.subTest(options=opts), self.assertRaisesRegex(neo2p.Neo2pError, reason):
                neo2p.detect(bins, **opts)
        with self.assertRaisesRegex(neo2p.Neo2pError, "two time bins"):
            neo2p.detect(np.zeros((1, 32, 32), dtype=np.float32), detector="neosoma-cnn")
        with self.assertRaisesRegex(neo2p.Neo2pError, "Auto-optimize"):
            neo2p.run(self.tif, self.root / "no-cnn-search", fs=10, detector="neosoma-cnn", optimize=True)
        for opts in ({"detector": "neosoma"}, {"detector": "neosoma-cnn", "cells": False}):
            with self.subTest(options=opts), self.assertRaisesRegex(neo2p.Neo2pError, "requires --detector"):
                neo2p.run(self.tif, self.root / "wrong-wand", fs=10, cnn_wand=False, **opts)

    def test_plane_detect_suite2p_full_frame(self):
        p = neo2p.run(self.tif, self.root / "repeat-suite2p", fs=FS, mc="none", keep_binned=True,
                       detector="suite2p", spatial_scale=2, threshold=1.1, threads=2).planes[0]
        self.assertNotIn("detector", p.ops["detect"])
        self.assert_same_masks(p.detect(threads=2), p.stat)
        bins = np.load(p.path / "binned.npy", mmap_mode="r+")
        bins[0, 0, 0] = np.nan
        del bins
        with self.assertRaisesRegex(ValueError, "non-finite"):
            p.detect()

    def test_plane_detect_rejects_incompatible_results(self):
        folder = self.root / "incompatible"
        folder.mkdir()
        p = neo2p.Plane(folder)
        with self.assertRaisesRegex(FileNotFoundError, "keep_binned=True"):
            p.detect()
        ops = self.res.planes[0].ops
        np.save(folder / "binned.npy", np.zeros((ops["nbinned"], ops["Ly"], ops["Lx"]), "<f4"))
        for reason, change in [
            ("no saved detection", dict(detect=None)),
            ("soma_tau_bins", dict(detect={k: v for k, v in ops["detect"].items() if k != "soma_tau_bins"})),
            ("high_pass", dict(detect=dict(ops["detect"], high_pass=30))),
            ("denois", dict(denoise=True)),
            ("nonrectangular", dict(detect_area=[[]], detect_area_fraction=0.01)),
            ("shape", dict(nbinned=ops["nbinned"] + 1)),
            ("crop", dict(crop=[-1, 128, 0, 128], detect_region=[-1, 128, 0, 128])),
        ]:
            with self.subTest(reason=reason):
                (folder / "ops.json").write_text(json.dumps(dict(ops, **change)), "utf-8")
                with self.assertRaisesRegex(ValueError, reason):
                    p.detect()

    def test_extract_from_files(self):
        p = self.res.planes[0]
        kept = neo2p.extract(p, p.path / "data.bin", self.root / "kept", fs=FS, tau=1.0)  # image from ops.json beside it
        self.assertEqual(kept.path, self.root / "kept")
        np.testing.assert_array_equal(kept.F, p.F)
        reviewed = np.array([bool(r.get("soma_diameter_offset_pct")) for r in p.stat])
        self.assertEqual(kept.has("iscell.npy"), bool(reviewed.any()))
        if reviewed.any():
            np.testing.assert_array_equal(kept.iscell[:, 0], ~reviewed)
            self.assertTrue(np.isnan(kept.iscell[~reviewed, 1]).all())
            self.assertTrue(np.isfinite(kept.iscell[reviewed, 1]).all())
        else:
            with self.assertRaisesRegex(FileNotFoundError, "iscell.npy"):
                kept.iscell
        again = neo2p.extract(p.path / "stat.json", np.asarray(p.movie()), fs=FS, tau=1.0)
        np.testing.assert_array_equal(again.F, p.F)

    def test_joined_recordings(self):
        res = neo2p.run([self.tif, self.tif], self.root / "joined", fs=FS, cells=False)
        self.assertEqual(res.planes[0].ops["nframes"], 2 * synthetic.movie().shape[0])
        self.assertFalse(res.planes[0].has("F.npy"))

    def test_an_earlier_runs_files_are_not_results(self):
        out = self.root / "again"
        first = neo2p.run(self.tif, out, fs=FS, movie=True)
        self.assertEqual(first.planes[0].movie().shape[0], synthetic.movie().shape[0])
        (out / "plane7").mkdir()  # a plane this recording does not have, from some other run
        for folder in (out / "plane0", out / "plane7"):
            (folder / "ops.json").write_bytes((out / "plane0" / "ops.json").read_bytes())
            for f in folder.iterdir():
                os.utime(f, (f.stat().st_atime - 3600, f.stat().st_mtime - 3600))
        del first
        res = neo2p.run(self.tif, out, fs=FS, cells=False, data_bin=True)
        self.assertEqual(list(res.planes), [0])
        p = res.planes[0]
        self.assertTrue((p.path / "F.npy").is_file())  # the program leaves them
        self.assertFalse(p.has("F.npy"))
        with self.assertRaisesRegex(FileNotFoundError, "earlier run"):
            p.F
        self.assertTrue(p.has("data.bin"))
        self.assertFalse(p.has("mov.npy"))  # the first run's: movie() maps this run's data.bin
        self.assertEqual(p.movie().shape, (synthetic.movie().shape[0], 128, 128))
        self.assertEqual(p.meanImg.shape, (128, 128))
        self.assertEqual(list(neo2p.load(out).planes), [0, 7])  # load() shows the folder as it is

    def test_extract_again_into_a_folder(self):
        p = self.res.planes[0]
        out = self.root / "twice"
        neo2p.extract(p, p.path / "data.bin", out, fs=FS, tau=1.0, classifier="builtin:suite2p")
        for f in out.iterdir():
            os.utime(f, (f.stat().st_atime - 3600, f.stat().st_mtime - 3600))
        again = neo2p.extract(p.stat[:3], p.path / "data.bin", out, fs=FS, tau=1.0)
        self.assertEqual(again.F.shape[0], 3)
        self.assertFalse(again.has("iscell.npy"))  # the first call's labels are not this one's

    def test_again_at_once_into_a_folder(self):  # (no hour between the two calls)
        p = self.res.planes[0]
        out = self.root / "at-once"
        neo2p.extract(p, p.path / "data.bin", out, fs=FS, tau=1.0, classifier="builtin:suite2p")
        again = neo2p.extract(p.stat[:3], p.path / "data.bin", out, fs=FS, tau=1.0)
        self.assertFalse(again.has("iscell.npy"))
        self.assertEqual(again.F.shape[0], 3)
        out = self.root / "run-at-once"
        neo2p.run(self.tif, out, fs=FS, movie=True)
        res = neo2p.run(self.tif, out, fs=FS, cells=False)
        self.assertFalse(res.planes[0].has("F.npy"))
        self.assertTrue(res.planes[0].has("meanImg.npy"))

    @unittest.skipUnless(EXE and neo2p.has_progress(), "a neo2p program with --progress")
    def test_progress(self):
        seen = []
        res = neo2p.run(self.tif, self.root / "progress", fs=FS, progress=lambda *a: seen.append(a))
        stages = [stage for stage, done, total in seen]
        self.assertIn("Motion correction", stages)
        self.assertIn("Reading (binning)", stages)
        self.assertTrue(any(s.startswith("Detection and traces") for s in stages))
        self.assertIn(("Reading (binning)", 0, synthetic.movie().shape[0]), seen)
        self.assertTrue(all(isinstance(d, int) and isinstance(t, int) for _, d, t in seen))
        self.assertNotIn("@neo2p-progress", res.output)

    @unittest.skipUnless(EXE and neo2p.has_progress(), "a neo2p program with --progress")
    def test_an_exception_from_progress_stops_the_run_cleanly(self):
        class Stop(ValueError):  # a ValueError: not to be taken for a progress line that could not be read
            pass

        def stop(stage, done, total):
            raise Stop(stage)

        out = self.root / "stopped"
        with self.assertRaises(Stop):
            neo2p.run(self.tif, out, fs=FS, progress=stop)
        self.assertTrue((out / "run.txt").read_text("utf-8").rstrip().endswith("Canceled"))
        self.assertFalse((out / "plane0").exists())  # stopped as the window's Cancel stops: nothing half made

    def test_progress_false_is_no_progress(self):  # (it was called, and raised TypeError, until v0.9.6)
        res = neo2p.run(self.tif, self.root / "quiet", fs=FS, cells=False, progress=False)
        self.assertTrue(res.planes[0].has("meanImg.npy"))
        with self.assertRaisesRegex(TypeError, "progress"):
            neo2p.run(self.tif, self.root / "quiet", fs=FS, cells=False, progress="yes")

    @unittest.skipIf(EXE is None or neo2p.has_progress(), "a neo2p program without --progress")
    def test_progress_needs_a_newer_program(self):
        with self.assertRaisesRegex(neo2p.Neo2pError, "no --progress"):
            neo2p.run(self.tif, self.root / "old", fs=FS, progress=print)

    def test_a_processor_the_program_does_not_run_on(self):  # not "an old program without --version"
        import os
        import warnings

        from neo2p import _exe

        os.environ["NEO2P_TEST_NO_AVX2"] = "1"  # (the Windows build's own switch for trying this out)
        try:
            try:
                neo2p.exe_version()
            except neo2p.Neo2pError:
                pass
            else:
                self.skipTest("this build has no AVX2 check")
            _exe._checked.discard(EXE)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                with self.assertRaisesRegex(neo2p.Neo2pError, "AVX2"):
                    neo2p.run(self.tif, self.root / "no-avx2", fs=FS)
        finally:
            del os.environ["NEO2P_TEST_NO_AVX2"]
            _exe._checked.discard(EXE)

    def test_errors_carry_the_programs_message(self):
        with self.assertRaisesRegex(neo2p.Neo2pError, "not found") as c:
            neo2p.run(self.root / "nothing.tif", self.root / "e1")
        self.assertEqual(c.exception.returncode, 1)
        with self.assertRaisesRegex(neo2p.Neo2pError, "bad option --detector nope"):  # --detect says it in run.txt alone
            neo2p.detect(np.zeros((3, 16, 16), "<f4"), detector="nope")
        with self.assertRaisesRegex(neo2p.Neo2pError, "bad option --frobnicate"):
            neo2p.run(self.tif, self.root / "e2", extra_args=["--frobnicate", "1"])


if __name__ == "__main__":
    unittest.main()
