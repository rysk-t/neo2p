"""C++ Max integration tests. Only NumPy, the executable and temporary generated data are required."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import neo2p  # noqa: E402
import synthetic  # noqa: E402

try:
    EXE = neo2p.find_exe()
except neo2p.Neo2pError:
    EXE = None

MAX = "neosoma-residual-cnn"
CONVERTER = Path(__file__).resolve().parents[2] / "tools" / "convert_max_weights.py"


def _state():
    """Pass the mean plane to the centre head. All mask logits are exactly zero."""
    axis = np.arange(-7, 8, dtype="<i8")
    off = np.stack(np.meshgrid(axis, axis, indexing="ij"), -1)
    y, x = off.astype("<f4").transpose(2, 0, 1) / 3.5
    r = np.sqrt(x * x + y * y)
    pos = np.stack((x, y, r, x * x, y * y, x * y, np.exp(-r * r), np.ones_like(r)))
    state = dict(off=off, pos=pos[None])

    def layer(key, inputs, outputs, size=3, norm=True):
        w = np.zeros((outputs, inputs, size, size), "<f4")
        if norm:
            state[key + ".0.weight"] = w
            for name in ("weight", "bias", "running_mean", "running_var"):
                state[key + ".1." + name] = np.full(outputs, name in ("weight", "running_var"), "<f4")
            state[key + ".1.num_batches_tracked"] = np.array(0, "<i8")
        else:
            state[key + ".weight"] = w
            state[key + ".bias"] = np.zeros(outputs, "<f4")
        return w

    layer("encoder.stem", 32, 64, 4)[0, 0, 1:3, 1:3] = 1
    for i in range(16):
        layer(f"encoder.blocks.{i // 2}.body.{i % 2}", 64, 64)
    layer("maps.0", 64, 48)[0, 0, 1, 1] = 1
    layer("maps.1", 48, 5, 1, False)[0, 0] = 1
    state["maps.1.bias"][0] = -2
    layer("compress", 64, 24, 1)
    layer("mask.0", 32, 32)
    for i in range(4):
        layer(f"mask.{1 + i // 2}.body.{i % 2}", 32, 32)
    layer("mask.3", 32, 4, 1, False)
    return state


def _pack(state, source=hashlib.sha256(b"generated").digest()):
    data = bytearray(struct.pack("<8sII32s", b"N2PMAX\0\0", 1, len(state), source))
    for key, value in state.items():
        kind = 1 if value.dtype == np.dtype("<f4") else 2
        data.extend(struct.pack("<64s6I", key.encode(), kind, value.ndim, *value.shape, *([0] * (4 - value.ndim))))
        data.extend(value.tobytes())
    return bytes(data) + hashlib.sha256(data).digest()


@unittest.skipUnless(EXE, "set NEO2P_EXE for the native Max tests")
class NativeMaxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(prefix="neo2p-max-")
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.weights = cls.root / "重み test.n2pm"
        cls.blob = _pack(_state())
        cls.weights.write_bytes(cls.blob)
        cls.bins = np.full((32, 97, 101), 300, np.float32)
        cls.bins[:, 30:32, 52:54] = 900
        cls.tif = cls.root / "test.tif"
        movie = np.repeat(cls.bins, 2, axis=0)
        movie[::2] -= 3
        movie[1::2] += 3
        synthetic.write_tiff(cls.tif, movie)

    def detect(self, data=None, out=None, **opts):
        args = dict(detector=MAX, cnn_backend="native", cnn_weights=self.weights, threads=2)
        return neo2p.detect(self.bins if data is None else data, out, exe=EXE, **(args | opts))

    def test_native_diagnostics_odd_crop_and_order(self):
        out = self.root / "standalone"
        with mock.patch.dict(sys.modules, torch=None, scipy=None, **{"neo2p._residual_cnn": None}):
            cells = self.detect(out=out, image=(110, 130), crop=(3, 7), cnn_diagnostics=True,
                                cnn_weights_sha256=hashlib.sha256(self.blob).hexdigest().upper())
        self.assertEqual(len(cells), 1)
        roi = cells[0]
        self.assertEqual(roi["residual_center"], [33.5, 59.5])
        self.assertGreater(roi["residual_score"], .9)
        self.assertNotIn("cnn_score", roi)
        np.testing.assert_array_equal(roi["ypix"], np.repeat(np.arange(19, 49), 30))
        np.testing.assert_array_equal(roi["xpix"], np.tile(np.arange(45, 75), 30))
        np.testing.assert_allclose(roi["lam"], np.full(900, 1 / 900))
        info = json.loads((out / "detect.json").read_text("utf-8"))
        self.assertEqual(info["cnn_backend"], "CPU")
        self.assertEqual(info["cnn_device"], "cpu")
        self.assertEqual(info["cnn_weights_sha256"], hashlib.sha256(self.blob).hexdigest())
        self.assertEqual(info["grid"], "standard")
        self.assertEqual(info["views"], 8)
        for name, shape in dict(features=(32, 97, 101), smoothed=(32, 97, 101), centers_by_view=(8, 49, 51),
                                center_mean=(49, 51), grid_yx=(1, 2), regions=(1, 30, 30)).items():
            a = np.load(out / f"{name}.npy", allow_pickle=False)
            self.assertEqual(a.shape, shape)
            self.assertTrue(np.isfinite(a).all())
        self.assertEqual(np.load(out / "center_mean.npy")[15, 26], roi["residual_score"])
        np.testing.assert_array_equal(np.load(out / "grid_yx.npy"), [[15, 26]])
        np.testing.assert_array_equal(np.load(out / "regions.npy"), .5)

    def test_dark_offset_and_replay_keep_measured_units(self):
        bins = self.bins - 1024
        path = self.root / "signed.tif"
        synthetic.write_tiff(path, np.repeat(self.bins, 2, axis=0), ad_zero=1024)
        result = neo2p.run(path, self.root / "signed-run", fs=2, mc="none", threads=2, exe=EXE,
                           detector=MAX, cnn_weights=self.weights, keep_binned=True)
        p = result.planes[0]
        self.assertEqual(p.ops["cnn_brightness_offset"], 724)
        self.assertIn("brightness offset +724", result.log)
        np.testing.assert_array_equal(np.load(p.path / "binned.npy"), bins)
        self.assertEqual(len(p.stat), 1)
        self.assertTrue((p.F < 0).all() and (p.Fneu < 0).all())
        np.testing.assert_array_equal(p.detect(exe=EXE, threads=2)[0]["ypix"], p.stat[0]["ypix"])
        out = self.root / "signed-detect"
        cells = self.detect(bins, out, cnn_diagnostics=True)
        self.assertEqual(cells[0]["residual_center"], [30.5, 52.5])
        self.assertEqual(json.loads((out / "detect.json").read_text("utf-8"))["cnn_brightness_offset"], 724)
        self.assertTrue(np.isfinite(np.load(out / "features.npy")).all())
        self.assertEqual(len(self.detect(np.full_like(self.bins, -1))), 0)

    def test_matched_diameter(self):
        plain = self.detect()
        out = self.root / "matched"
        cells = self.detect(out=out, diameter=8, cnn_match_diameter=True, cnn_diagnostics=True, image=(115, 128), crop=(3, 7))
        self.assertGreater(len(cells), 0)
        for cell in cells:
            self.assertTrue(((cell["ypix"] >= 3) & (cell["ypix"] < 100) & (cell["xpix"] >= 7) & (cell["xpix"] < 108)).all())
            np.testing.assert_allclose(cell["residual_center"], [33.5, 59.5], atol=1.5)
            self.assertLess(cell["npix"], 900)
        info = json.loads((out / "detect.json").read_text("utf-8"))
        self.assertTrue(info["cnn_match_diameter"])
        self.assertEqual([info["cnn_match"][k] for k in ("factor", "native", "grid", "bypass", "clamped", "min_area_native")],
                         [1.5, [97, 101], [146, 152], False, False, 6])
        self.assertEqual((info["Ly"], info["Lx"], info["crop"], info["min_area"]), (115, 128, [3, 100, 7, 108], 14))
        shapes = {k: np.load(out / f"{k}.npy").shape for k in ("features", "smoothed", "centers_by_view", "center_mean")}
        self.assertEqual(shapes, dict(features=(32, 146, 152), smoothed=(32, 146, 152), centers_by_view=(8, 73, 76),
                                      center_mean=(73, 76)))
        self.assertIn("input matched to the diameter x1.5, 146 x 152 px", (out / "run.txt").read_text("utf-8"))
        # A factor of three has centres before the first pixel's, and they are read again.
        corner = np.full((32, 97, 101), 300, np.float32)
        corner[:, 0, 0] = 9000
        cells = self.detect(corner, diameter=4, cnn_match_diameter=True)
        self.assertTrue(all(-0.5 <= v < 101 for c in cells for v in c["residual_center"]))
        # At the reference diameter, and within 5% of it, the same masks as without.
        for d in (12, 11.5):
            same = self.detect(out=out, diameter=d, cnn_match_diameter=True)
            for key in ("ypix", "xpix", "lam", "residual_center", "residual_score"):
                np.testing.assert_array_equal(same[0][key], plain[0][key])
            self.assertTrue(json.loads((out / "detect.json").read_text("utf-8"))["cnn_match"]["bypass"])
        # Refused before any detection, with no ROI left behind.
        failed = self.root / "matched-small"
        with self.assertRaisesRegex(neo2p.Neo2pError, "less than the 96 x 96 px needed"):
            self.detect(out=failed, diameter=20, cnn_match_diameter=True)
        self.assertEqual(sorted(p.name for p in failed.iterdir()), ["run.txt"])

    def test_matched_run_and_replay(self):
        res = neo2p.run(self.tif, self.root / "matched-run", fs=2, tau=0.7, mc="none", scan="none", detector=MAX, exe=EXE,
                        cnn_weights=self.weights, diameter=8, cnn_match_diameter=True, keep_binned=True, threads=2)
        plane = res.planes[0]
        self.assertGreater(len(plane.stat), 0)
        self.assertEqual(plane.ops["cnn_match"]["factor"], 1.5)
        self.assertTrue(plane.ops["cnn_match_diameter"] and plane.ops["detect"]["cnn_match_diameter"])
        again = plane.detect(exe=EXE)
        self.assertEqual(len(again), len(plane.stat))
        for a, b in zip(again, plane.stat):
            for key in ("ypix", "xpix", "residual_center", "residual_score"):
                np.testing.assert_array_equal(a[key], b[key])
        without = plane.detect(exe=EXE, cnn_match_diameter=False)
        self.assertEqual(without[0]["npix"], 900)
        with self.assertRaisesRegex(neo2p.Neo2pError, "not estimated by --auto"):
            neo2p.run(self.tif, self.root / "matched-auto", detector=MAX, exe=EXE, cnn_weights=self.weights,
                      cnn_match_diameter=True, auto=True)

    def moving(self, name, top=None, day=0):
        """Two spots on a texture, 40 s at 2 frames/s. top(second): px the upper part has moved down by; day: the whole
        image to the left."""
        rng = np.random.default_rng(3)
        scene = rng.uniform(290, 310, (200, 220))
        for y, x in ((90, 60), (120, 100)):
            scene[20 + y:22 + y, 20 + x:22 + x] = 900
        yy = np.arange(144)
        movie = np.empty((80, 144, 152), np.uint16)
        for t in range(80):
            d = top(t // 2) if top else 0
            rows = yy - np.rint(d * np.clip((60 - yy) / 20, 0, 1)).astype(int)
            movie[t] = np.clip(scene[20 + rows, 20 + day:172 + day] + rng.normal(0, 2, (144, 152)), 0, 4000)
        path = self.root / f"{name}.tif"
        synthetic.write_tiff(path, movie)
        return path

    def test_blocks_and_another_day_beyond_the_margins(self):
        # Pixels that the correction brings in from outside have no value in a one-second bin, or in none.
        opts = dict(fs=2, exe=EXE, keep_binned=True)
        neo2p.run(self.moving("day-one"), self.root / "one", mc="none", cells=False, **opts)
        blocks = self.moving("blocks", lambda s: -6 if 10 <= s < 13 else 0)
        often = self.moving("often", lambda s: 0 if s % 3 else -6)
        other = self.moving("day-two", day=9)
        nonrigid = dict(mc="nonrigid", mc_block=32, margins="auto")
        day = dict(mc="none", align_ref=self.root / "one", margins=(0, 0, 0, 0))
        matched = dict(diameter=9, cnn_match_diameter=True)
        for name, path, how in (("blocks", blocks, nonrigid), ("often", often, nonrigid | matched),
                                ("day", other, day), ("day-matched", other, day | matched)):
            with self.subTest(name=name):
                result = neo2p.run(path, self.root / name, detector=MAX, cnn_weights=self.weights, **how, **opts)
                p = result.planes[0]
                y0, y1, x0, x1 = p.ops["detect_region"]
                self.assertEqual(p.ops["crop"], [y0, y1, x0, x1])
                self.assertEqual(np.load(p.path / "max_proj.npy").shape, (y1 - y0, x1 - x0))
                margins, missing = p.ops["margins"]["px"], p.ops["detect_missing"]
                self.assertEqual([y0 - margins[0], 144 - margins[1] - y1, x0 - margins[2], 152 - margins[3] - x1],
                                 missing["left_out_px"])
                measured = np.isfinite(np.load(p.path / "binned.npy"))
                self.assertGreaterEqual(measured[:, y0:y1, x0:x1].mean(0).min(), .75)
                self.assertEqual(missing["pixels_interpolated"], (~measured[:, y0:y1, x0:x1]).any(0).sum())
                self.assertIn("one-second bins without a value", result.log)
                if name == "blocks":
                    self.assertGreater(missing["pixels_interpolated"], 0)
                    self.assertEqual(missing["left_out_px"], [0, 0, 0, 0])
                    with self.assertRaisesRegex(ValueError, "cannot repeat neoSoma CNN 1.0 Max's filling"):
                        p.detect(exe=EXE)
                else:
                    self.assertGreater(missing["left_out_px"][0 if name == "often" else 2], 3)
                # The spots at their place in the image, no ROI outside the region
                best = sorted(p.stat, key=lambda s: -s["residual_score"])[:2]
                found = sorted((np.mean(s["ypix"]), np.mean(s["xpix"])) for s in best)
                np.testing.assert_allclose(found, [(90.5, 60.5), (120.5, 100.5)], atol=1.5)
                for s in p.stat:
                    self.assertTrue(y0 <= min(s["ypix"]) and max(s["ypix"]) < y1 and x0 <= min(s["xpix"]) and max(s["xpix"]) < x1)
        # The bins given to detect() by hand are not mended.
        bins = np.load(self.root / "blocks" / "plane0" / "binned.npy")
        for opts in ({}, matched):
            with self.assertRaisesRegex(neo2p.Neo2pError, "nonfinite one-second bins"):
                self.detect(bins, **opts)

    def test_too_little_left_keeps_the_earlier_result(self):
        first, other, third = self.moving("near"), self.moving("far", day=20), self.moving("farther", day=21)
        opts = dict(fs=2, exe=EXE, detector=MAX, cnn_weights=self.weights, mc="none")
        neo2p.run(first, self.root / "near", fs=2, exe=EXE, mc="none", cells=False)
        out = self.root / "far"
        earlier = neo2p.run(other, out, align_ref=self.root / "near", margins=(0, 0, 0, 0), keep_binned=True, **opts)
        self.assertGreaterEqual(earlier.planes[0].ops["detect_missing"]["left_out_px"][2], 18)
        before = {p.name: p.read_bytes() for p in (out / "plane0").iterdir() if p.is_file()}
        self.assertIn("binned.npy", before)
        # A third day, by hand 40 px more on the other side: enough of the image's own width, too little of what it has.
        # The bins kept stay with their ops too, also where the new ones were written beside them (no temporary folder).
        nowhere = str(self.root / "no-such-folder")
        for keep in (False, True):
            for env in ({}, dict(TEMP=nowhere, TMP=nowhere, TMPDIR=nowhere)):
                with self.subTest(keep_binned=keep, temporary_folder=not env), mock.patch.dict(os.environ, env):
                    with self.assertRaisesRegex(neo2p.Neo2pError, "(?s)too small.*day alignment.*needs 96 x 96 px"):
                        neo2p.run(third, out, align_ref=self.root / "near", margins=(0, 0, 0, 40), keep_binned=keep, **opts)
                    self.assertEqual({p.name: p.read_bytes() for p in (out / "plane0").iterdir() if p.is_file()}, before)
        self.assertEqual(len(earlier.planes[0].detect(exe=EXE)), len(earlier.planes[0].stat))

    def test_translated_centers_at_tile_boundary(self):
        # The stride-two encoder starts a new tile at pixel 512. Identical
        # spots on either side should match their translated controls.
        a = np.full((32, 97, 557), 300, np.float32)
        a[:, 22:24, 48:50] = a[:, 22:24, 510:512] = 900
        a[:, 70:72, 50:52] = a[:, 70:72, 512:514] = 900
        out = self.root / "wide"
        cells = self.detect(a, out, cnn_diagnostics=True, threads=8)
        self.assertEqual([r["residual_center"] for r in cells],
                         [[22.5, 48.5], [22.5, 510.5], [70.5, 50.5], [70.5, 512.5]])
        for name in ("centers_by_view", "center_mean"):
            v = np.load(out / f"{name}.npy")
            np.testing.assert_array_equal(v[..., 16:34], v[..., 247:265])
        for left, right in zip(cells[::2], cells[1::2]):
            np.testing.assert_array_equal(np.asarray(left["xpix"]) + 462, right["xpix"])
            np.testing.assert_array_equal(left["ypix"], right["ypix"])
            self.assertEqual(left["residual_score"], right["residual_score"])

    def test_empty_and_last_odd_pixel(self):
        out = self.root / "empty"
        blank = np.full_like(self.bins, 300)
        self.assertEqual(len(self.detect(blank, out, cnn_diagnostics=True)), 0)
        self.assertEqual(np.load(out / "grid_yx.npy").shape, (0, 2))
        self.assertEqual(np.load(out / "regions.npy").shape, (0, 30, 30))
        blank[:, -1, -1] = 900
        cells = self.detect(blank)
        self.assertEqual(len(cells), 1)
        self.assertEqual(cells[0]["residual_center"], [96.5, 100.5])
        self.assertEqual(cells[0]["npix"], 15 * 15)
        self.assertEqual((cells[0]["ypix"][-1], cells[0]["xpix"][-1]), (96, 100))

    def test_empty_recording_and_bin_cap(self):
        # The extra second must not widen the bins or contribute a false ROI.
        movie = np.full((67, 97, 101), 300, dtype=np.uint16)
        movie[64:, 30:32, 52:54] = 900
        path = self.root / "blank.tif"
        synthetic.write_tiff(path, movie)
        result = neo2p.run(path, self.root / "capped", fs=2, tau=.25, mc="none", threads=4, exe=EXE,
                           detector=MAX, cnn_weights=self.weights, nbins=32, keep_binned=True)
        p = result.planes[0]
        self.assertEqual((p.ops["bin"], p.ops["nbinned"]), (2, 32))
        np.testing.assert_array_equal(np.load(p.path / "binned.npy"), 300)
        self.assertEqual(len(p.stat), 0)
        self.assertEqual(p.F.shape, (0, len(movie)))
        self.assertEqual(p.iscell.shape, (0, 2))

    @unittest.skipUnless(os.environ.get("NEO2P_TEST_NO_OPENCL") == "1", "set NEO2P_TEST_NO_OPENCL=1 for a CPU-only build")
    def test_required_gpu_and_reported_auto_fallback(self):
        with self.assertRaisesRegex(neo2p.Neo2pError, "GPU requested.*OpenCL disabled"):
            self.detect(cnn_device="gpu")
        out = self.root / "auto"
        self.assertEqual(len(self.detect(out=out, cnn_device="auto")), 1)
        info = json.loads((out / "detect.json").read_text("utf-8"))
        self.assertEqual((info["cnn_device"], info["cnn_backend"]), ("auto", "CPU"))
        self.assertIn("OpenCL disabled", info["cnn_fallback"])

    @unittest.skipUnless(os.environ.get("NEO2P_TEST_OPENCL") == "1", "set NEO2P_TEST_OPENCL=1 for an OpenCL GPU")
    def test_native_opencl_encoder(self):
        out = self.root / "gpu"
        cells = self.detect(out=out, cnn_device="gpu")
        self.assertEqual(len(cells), 1)
        self.assertEqual(cells[0]["residual_center"], [30.5, 52.5])
        self.assertGreater(cells[0]["residual_score"], .9)
        self.assertEqual(cells[0]["npix"], 900)
        info = json.loads((out / "detect.json").read_text("utf-8"))
        self.assertEqual(info["cnn_device"], "gpu")
        self.assertIn("OpenCL GPU", info["cnn_backend"])
        self.assertIn("CPU heads", info["cnn_backend"])
        self.assertNotIn("cnn_fallback", info)
        with self.assertRaisesRegex(neo2p.Neo2pError, "GPU requested.*nonfinite"):
            self.detect(cnn_device="gpu", cnn_weights=self.overflow_weights())

    def test_replay_limit_and_override(self):
        data = self.bins.copy()
        data[:, 62:64, 76:78] = 900
        path = self.root / "two.tif"
        synthetic.write_tiff(path, np.repeat(data, 2, axis=0).astype(np.uint16))
        result = neo2p.run(path, self.root / "limit", fs=2, mc="none", threads=4, exe=EXE, detector=MAX,
                           cnn_weights=self.weights, diameter=14, max_iterations=1, keep_binned=True)
        p = result.planes[0]
        self.assertEqual(len(p.stat), 1)
        self.assertTrue(p.ops["detection_limit_reached"])
        self.assertIn("Increase max_iterations", p.ops["detection_warning"])
        self.assertNotIn("spatial scale", p.ops["detection_warning"])
        replay = p.detect(exe=EXE, threads=4)
        self.assertEqual(len(replay), 1)
        for key in ("ypix", "xpix", "residual_center", "residual_score"):
            np.testing.assert_array_equal(replay[0][key], p.stat[0][key])
        self.assertEqual(len(p.detect(exe=EXE, threads=4, max_iterations=2)), 2)

    def test_run_and_replay_without_optional_dependencies(self):
        out = self.root / "recording"
        path = self.root / "run.n2pm"
        path.write_bytes(self.blob)
        settings = {"detection": {"detector": MAX, "cnn_weights": path, "nbins": 32,
                                  "cnn_weights_sha256": hashlib.sha256(self.blob).hexdigest()}}
        with mock.patch.dict(sys.modules, torch=None, scipy=None):
            result = neo2p.run(self.tif, out, settings, fs=2, tau=2.5, keep_binned=True, mc="none", threads=2, exe=EXE)
            p = neo2p.load(out).planes[0]
            replay = p.detect(threads=1, exe=EXE)
        self.assertIn("neoSoma CNN 1.0 Max", result.log)
        self.assertEqual((p.ops["bin"], p.ops["nbinned"]), (2, 32))
        np.testing.assert_array_equal(np.load(p.path / "binned.npy"), self.bins)
        self.assertFalse(p.ops["classifier"])
        self.assertEqual(p.ops["detect"]["detector"], MAX)
        self.assertEqual(p.ops["detect"]["cnn_weights"], str(path))
        self.assertEqual(p.F.shape, (1, 64))
        self.assertEqual(p.Fneu.shape, p.F.shape)
        self.assertEqual(p.spks.shape, p.F.shape)
        self.assertEqual(len(replay), len(p.stat))
        npy = np.load(p.path / "stat.npy", allow_pickle=True)
        for key in ("ypix", "xpix", "lam", "residual_center", "residual_score"):
            np.testing.assert_array_equal(replay[0][key], p.stat[0][key])
            np.testing.assert_array_equal(npy[0][key], p.stat[0][key])
        run = json.loads(next((out / "detection_history").glob("*/run.json")).read_text("utf-8"))
        self.assertEqual(run["planes"][0]["detector"], MAX)
        self.assertEqual(run["settings"]["detection"]["cnnWeightsSha256"], hashlib.sha256(self.blob).hexdigest())
        path.write_bytes(_pack(_state(), hashlib.sha256(b"other").digest()))
        with self.assertRaisesRegex(neo2p.Neo2pError, "weights changed"):
            neo2p.run(self.tif, self.root / "replaced", settings, fs=2, mc="none", exe=EXE)
        with self.assertRaisesRegex(neo2p.Neo2pError, "weights changed"):
            p.detect(exe=EXE)
        self.assertEqual(len(p.detect(cnn_weights=self.weights, exe=EXE, threads=2)), 1)
        with self.assertRaisesRegex(KeyError, "cnn_backend"):
            p.detect(cnn_backend="torch", exe=EXE)

    def test_builtin_weights(self):
        """Without cnn_weights: the executable's own, the same as res/neosoma_cnn_max.bin given as a file."""
        source = Path(__file__).resolve().parents[2] / "res" / "neosoma_cnn_max.bin"
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        y, x = np.mgrid[:128, :140]
        bins = 200 + np.random.default_rng(1).normal(0, 8, (40, 128, 140)).astype(np.float32)
        for i in range(6):
            cell = np.exp(-((y - 36 - 50 * (i // 3)) ** 2 + (x - 30 - 40 * (i % 3)) ** 2) / 32)
            bins += np.where(np.arange(40) // 4 % 6 == i, 900, 250)[:, None, None].astype(np.float32) * cell.astype(np.float32)
        found = []
        for name, opts in dict(builtin={}, external=dict(cnn_backend="native", cnn_weights=source)).items():
            out = self.root / f"weights-{name}"
            found.append(neo2p.detect(bins, out, detector=MAX, exe=EXE, threads=2, **opts))
            info = json.loads((out / "detect.json").read_text("utf-8"))
            self.assertEqual((info["cnn_weights_builtin"], info["cnn_weights_sha256"]), (name == "builtin", digest))
            self.assertEqual(info["cnn_weights"] == "", name == "builtin")
        self.assertGreaterEqual(len(found[0]), 4)
        self.assertEqual(len(found[0]), len(found[1]))
        for a, b in zip(*found):
            for key in ("ypix", "xpix", "lam", "residual_center", "residual_score"):
                np.testing.assert_array_equal(a[key], b[key])

        plane = neo2p.run(self.tif, self.root / "builtin-run", fs=2, tau=.7, mc="none", exe=EXE, threads=2,
                          detector=MAX, keep_binned=True).planes[0]
        self.assertEqual((plane.ops["cnn_weights"], plane.ops["cnn_weights_builtin"]), ("", True))
        replay = plane.detect(threads=1, exe=EXE)
        self.assertEqual(len(replay), len(plane.stat))
        plane.detect(cnn_weights=self.weights, threads=1, exe=EXE)

    def test_max_models(self):
        """max_model: the built-in Max 1.0N and Max 1.1ribo-beta in detect(), run() and the replay; Max 1.0 as before."""
        res = Path(__file__).resolve().parents[2] / "res"
        digests = {"max-1.0n": hashlib.sha256((res / "neosoma_cnn_max_n.bin").read_bytes()).hexdigest(),
                   "max-1.1ribo-beta": hashlib.sha256((res / "neosoma_cnn_max11_ribo_beta.bin").read_bytes()).hexdigest()}
        self.assertEqual(neo2p.settings.MAX_MODELS, ("max-1.0", *digests))
        y, x = np.mgrid[:128, :140]
        bins = 200 + np.random.default_rng(1).normal(0, 8, (40, 128, 140)).astype(np.float32)
        for i in range(6):
            cell = np.exp(-((y - 36 - 50 * (i // 3)) ** 2 + (x - 30 - 40 * (i % 3)) ** 2) / 32)
            bins += np.where(np.arange(40) // 4 % 6 == i, 900, 250)[:, None, None].astype(np.float32) * cell.astype(np.float32)
        keys = ("ypix", "xpix", "lam", "residual_center", "residual_score")

        def same(a, b):
            self.assertEqual(len(a), len(b))
            for i, j in zip(a, b):
                for key in keys:
                    np.testing.assert_array_equal(i[key], j[key])

        # Max 1.0: the default, named or not, and nothing new in its metadata.
        found = {}
        for name, opts in dict(default={}, named=dict(max_model="max-1.0")).items():
            out = self.root / f"model-{name}"
            found[name] = neo2p.detect(bins, out, detector=MAX, exe=EXE, threads=2, **opts)
            self.assertNotIn("max_model", json.loads((out / "detect.json").read_text("utf-8")))
        same(found["default"], found["named"])
        for model, digest in digests.items():
            out = self.root / f"model-{model}"
            found[model] = neo2p.detect(bins, out, detector=MAX, max_model=model, exe=EXE, threads=2, cnn_diagnostics=True)
            info = json.loads((out / "detect.json").read_text("utf-8"))
            self.assertEqual((info["max_model"], info["cnn_weights_builtin"], info["cnn_weights_sha256"], info["cnn_backend"]),
                             (model, True, digest, "CPU"))
            self.assertGreaterEqual(len(found[model]), 4)
            self.assertIn({"max-1.0n": "Max 1.0N", "max-1.1ribo-beta": "Max 1.1ribo-beta"}[model], (out / "run.txt").read_text("utf-8"))
        info = json.loads((self.root / "model-max-1.1ribo-beta" / "detect.json").read_text("utf-8"))
        self.assertEqual(info["cnn_model"], "dynamic-mask-48x96x160-v1")
        self.assertGreater(info["cnn_scale"], 0)
        self.assertEqual(len(info["channels"]), 26)
        self.assertIn(info["cnn_scale"], [row[0] for row in info["cnn_scan"]] + [info["cnn_scale"]])
        maps = np.load(self.root / "model-max-1.1ribo-beta" / "maps.npy", allow_pickle=False)
        self.assertEqual(maps.shape, (26, *info["cnn_grid"]))
        self.assertTrue(np.isfinite(maps).all())
        self.assertEqual(np.load(self.root / "model-max-1.1ribo-beta" / "center.npy").shape, tuple(info["cnn_grid"]))
        self.assertTrue((self.root / "model-max-1.0n" / "features.npy").is_file())

        with self.assertRaisesRegex(ValueError, "max_model must be"):
            neo2p.detect(bins, detector=MAX, max_model="max-2.0", exe=EXE)
        with self.assertRaisesRegex(ValueError, "native only"):
            neo2p.detect(bins, detector=MAX, max_model="max-1.0n", cnn_backend="torch", cnn_weights=self.weights)
        with self.assertRaisesRegex(KeyError, "max_model"):
            neo2p.detect(bins, detector="neosoma-cnn", max_model="max-1.0n", exe=EXE)
        with self.assertRaisesRegex(neo2p.Neo2pError, "built-in weights"):
            neo2p.detect(bins, detector=MAX, max_model="max-1.0n", cnn_weights=self.weights, exe=EXE)
        with self.assertRaisesRegex(neo2p.Neo2pError, "magnification"):
            neo2p.detect(bins, detector=MAX, max_model="max-1.1ribo-beta", diameter=8, cnn_match_diameter=True, exe=EXE)
        with self.assertRaisesRegex(neo2p.Neo2pError, "not a Max 1.1 file|weights"):
            neo2p.detect(bins, detector=MAX, max_model="max-1.1ribo-beta", cnn_weights=self.weights, exe=EXE)
        with self.assertRaises(neo2p.Neo2pError):
            neo2p.run(self.tif, self.root / "wrong-model", fs=2, mc="none", exe=EXE, detector="neosoma-cnn", max_model="max-1.0n")
        # Joined with Cellpose-SAM the model is Max's as well: the same refusals, and an accepted model goes on to
        # Cellpose-SAM's own model file (not on this PC's path here, and no download). Without Max it is refused.
        joined = "max-cellpose-sam"
        with self.assertRaisesRegex(neo2p.Neo2pError, "built-in weights"):
            neo2p.detect(bins, detector=joined, max_model="max-1.0n", cnn_weights=self.weights, exe=EXE)
        with self.assertRaisesRegex(neo2p.Neo2pError, "magnification"):
            neo2p.detect(bins, detector=joined, max_model="max-1.1ribo-beta", diameter=8, cnn_match_diameter=True, exe=EXE)
        for model in ("max-1.0", "max-1.0n", "max-1.1ribo-beta"):
            with self.assertRaisesRegex(neo2p.Neo2pError, "Cellpose-SAM"):
                neo2p.detect(bins, detector=joined, max_model=model, cellpose_model=self.root / "no-cpsam_v2",
                             cellpose_download="no", exe=EXE, threads=2)
        with self.assertRaisesRegex(KeyError, "max_model"):
            neo2p.detect(bins, detector="suite2p-cellpose-sam", max_model="max-1.0n", exe=EXE)
        with self.assertRaises(neo2p.Neo2pError):
            neo2p.run(self.tif, self.root / "wrong-joined", fs=2, mc="none", exe=EXE, detector="suite2p-cellpose-sam",
                      max_model="max-1.0n", cellpose_download="no")

        path = self.root / "models.tif"
        synthetic.write_tiff(path, np.repeat(np.clip(bins, 0, 65535), 2, axis=0).astype(np.uint16))
        for model, digest in digests.items():
            with self.subTest(model=model):
                out = self.root / f"run-{model}"
                plane = neo2p.run(path, out, fs=2, tau=.7, mc="none", exe=EXE, threads=2, detector=MAX, max_model=model,
                                  keep_binned=True).planes[0]
                self.assertEqual((plane.ops["max_model"], plane.ops["detect"]["max_model"], plane.ops["cnn_weights_sha256"],
                                  plane.ops["cnn_weights_builtin"]), (model, model, digest, True))
                self.assertGreaterEqual(len(plane.stat), 4)
                self.assertEqual(plane.F.shape, (len(plane.stat), 80))
                same(plane.detect(threads=1, exe=EXE), plane.stat)
                run = json.loads(next((out / "detection_history").glob("*/run.json")).read_text("utf-8"))
                self.assertEqual(run["settings"]["detection"]["maxModel"], model)
        plane = neo2p.run(path, self.root / "run-max-1.0", fs=2, tau=.7, mc="none", exe=EXE, threads=2, detector=MAX,
                          keep_binned=True).planes[0]
        self.assertNotIn("max_model", plane.ops)
        self.assertNotIn("max_model", plane.ops["detect"])
        run = json.loads(next((self.root / "run-max-1.0" / "detection_history").glob("*/run.json")).read_text("utf-8"))
        self.assertNotIn("maxModel", run["settings"]["detection"])

    def test_missing_wrong_or_corrupt_weights(self):
        with self.assertRaisesRegex(neo2p.Neo2pError, "cnn-weights"):
            self.detect(cnn_weights="")
        with self.assertRaisesRegex(neo2p.Neo2pError, "cannot open weights"):
            self.detect(cnn_weights=self.root / "absent.n2pm")
        for digest in ("0" * 64, "x" * 64, "0123"):
            with self.subTest(digest=digest), self.assertRaises(neo2p.Neo2pError):
                self.detect(cnn_weights_sha256=digest)
        path = self.root / "bad.n2pm"
        self.assertEqual(len(self.blob), 2838324)
        for why, invalid in (("size", self.blob[:-1]), ("size", self.blob + b"x"),
                             ("signature", b"x" + self.blob[1:]), ("version", self.blob[:8] + b"\2" + self.blob[9:]),
                             ("tensor count", self.blob[:12] + b"\1" + self.blob[13:]),
                             ("SHA-256", self.blob[:-1] + bytes([self.blob[-1] ^ 1]))):
            with self.subTest(error=why):
                path.write_bytes(invalid)
                with self.assertRaisesRegex(neo2p.Neo2pError, why):
                    self.detect(cnn_weights=path)
        # A valid checksum cannot bypass the architecture and value checks.
        wrong_type = bytearray(self.blob[:-32])
        struct.pack_into("<I", wrong_type, 48 + 64, 1)  # off must be int64
        path.write_bytes(wrong_type + hashlib.sha256(wrong_type).digest())
        with self.assertRaisesRegex(neo2p.Neo2pError, "wrong type or shape for off"):
            self.detect(cnn_weights=path)
        for key, value, reason in (
            ("off", 0, "patch offsets"), ("pos", 0., "position planes"),
            ("encoder.stem.1.num_batches_tracked", -1, "batch counter"),
            ("maps.0.1.running_var", -1., "negative variance"),
            ("maps.1.bias", float("nan"), "nonfinite weight"),
            ("encoder.stem.0.weight", float("inf"), "nonfinite weight"),
            ("mask.3.bias", float(np.finfo("f").max), "nonfinite weight"),
            ("mask.3.bias", "wrong_key", "tensor key"), ("maps.0.1.bias", "wrong_shape", "shape"),
        ):
            with self.subTest(tensor=key):
                state = _state()
                if value == "wrong_key":
                    state["unknown"] = state.pop(key)
                elif value == "wrong_shape":
                    state[key] = state[key].reshape(1, -1)
                else:
                    state[key].fill(value)
                path.write_bytes(_pack(state))
                with self.assertRaisesRegex(neo2p.Neo2pError, reason):
                    self.detect(cnn_weights=path)

    def overflow_weights(self):
        state = _state()
        state["encoder.stem.0.weight"][0, 0, 1, 1] = 2.0 ** 126
        path = self.root / "overflow.n2pm"
        path.write_bytes(_pack(state))
        return path

    def test_finite_weights_that_overflow_during_inference(self):
        with self.assertRaisesRegex(neo2p.Neo2pError, "overflow in CNN dot product"):
            self.detect(cnn_weights=self.overflow_weights())

    def test_input_validation_and_detector_separation(self):
        with self.assertRaisesRegex(ValueError, "cnn_backend"):
            self.detect(cnn_backend="other")
        with self.assertRaisesRegex(ValueError, "output folder"):
            self.detect(cnn_diagnostics=True)
        for opts in (dict(cnn_device="cuda"), dict(cnn_wand=False), dict(cnn_extra_candidates=True),
                     dict(soma_multiscale=False), dict(threshold=.8), dict(crop=(-1, 0)), dict(image=(0, 96)),
                     dict(image=(97, 100)), dict(crop=(1.25, 0)), dict(image=(100, 102), crop=(4, 0))):
            with self.subTest(opts=opts), self.assertRaises(neo2p.Neo2pError):
                self.detect(**opts)
        nan = self.bins.copy()
        nan[0, 0, 0] = np.nan
        for bad in (self.bins[:31], self.bins[:, :95], self.bins[:, :, :95], nan, np.full_like(self.bins, np.inf)):
            with self.subTest(shape=bad.shape), self.assertRaises(neo2p.Neo2pError):
                self.detect(bad)
        for opts in (dict(detector="neosoma-cnn"), dict(detector="neosoma"),
                     dict(detector=MAX, bin=3), dict(detector=MAX, nbins=31),
                     dict(detector=MAX, classifier="builtin:neosoma-cnn"), dict(detector=MAX, cells=False)):
            with self.subTest(opts=opts), self.assertRaises(neo2p.Neo2pError):
                neo2p.run(self.tif, self.root / "wrong", fs=2, mc="none", exe=EXE, cnn_weights=self.weights, **opts)

    def test_weight_conflicts_before_option_parsing(self):
        out = self.root / "early-conflict"
        out.mkdir()
        log = out / "run.txt"
        log.write_bytes(self.blob)
        # The invalid native device precedes --cnn-weights on the command line.
        with self.assertRaisesRegex(neo2p.Neo2pError, "overwrite"):
            self.detect(out=out, cnn_device="cuda", cnn_weights=log)
        self.assertEqual(log.read_bytes(), self.blob)
        log.unlink()
        for mode in ("detect", "run"):
            path = out / ("stat.json" if mode == "detect" else "run_index.json")
            path.write_bytes(self.blob)
            opts = dict(cnn_weights=path, extra_args=("--cnn-weights", self.weights))
            with self.subTest(mode=mode), self.assertRaisesRegex(neo2p.Neo2pError, "only once"):
                if mode == "detect":
                    self.detect(out=out, **opts)
                else:
                    neo2p.run(self.tif, out, fs=2, mc="none", exe=EXE, detector=MAX, **opts)
            self.assertEqual(path.read_bytes(), self.blob)

    def test_protect_inputs(self):
        out = self.root / "conflict"
        out.mkdir()
        for file in ("run.txt", "stat.json", "features.npy", "regions.npy"):
            path = out / file
            path.write_bytes(self.blob)
            with self.assertRaisesRegex(neo2p.Neo2pError, "overwrite"):
                self.detect(out=out, cnn_diagnostics=True, cnn_weights=path)
            self.assertEqual(path.read_bytes(), self.blob)
            path.unlink()
        (out / "plane0").mkdir()
        for file in ("run.txt", "run_index.json", "plane0/stat.json", "plane0/model.n2pm"):
            path = out / file
            path.write_bytes(self.blob)
            with self.assertRaisesRegex(neo2p.Neo2pError, "overwrite"):
                neo2p.run(self.tif, out, fs=2, mc="none", exe=EXE, detector=MAX, cnn_weights=path)
            self.assertEqual(path.read_bytes(), self.blob)
            path.unlink()

    @unittest.skipUnless(CONVERTER.is_file() and importlib.util.find_spec("torch"), "requires the conversion tool and PyTorch")
    def test_converter_round_trip_and_no_overwrite(self):
        import torch
        if tuple(map(int, torch.__version__.split(".")[:2])) < (2, 6):
            self.skipTest("requires PyTorch >= 2.6")
        spec = importlib.util.spec_from_file_location("convert_max_weights", CONVERTER)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        checkpoint = self.root / "trusted.pt"
        output = self.root / "converted.n2pm"
        state = _state()
        torch.save({k: torch.from_numpy(v) for k, v in state.items()}, checkpoint)
        module.convert(checkpoint, output)
        self.assertEqual(output.read_bytes(), _pack(state, hashlib.sha256(checkpoint.read_bytes()).digest()))
        self.assertEqual(len(self.detect(cnn_weights=output)), 1)
        with self.assertRaises(FileExistsError):
            module.convert(checkpoint, output)
        torch.save({"unknown": torch.empty(1)}, checkpoint)
        with self.assertRaisesRegex(ValueError, "invalid weights"):
            module.convert(checkpoint, self.root / "invalid.n2pm")
        self.assertFalse((self.root / "invalid.n2pm").exists())
        state["mask.3.bias"].fill(np.finfo("f").max)
        torch.save({k: torch.from_numpy(v) for k, v in state.items()}, checkpoint)
        with self.assertRaisesRegex(ValueError, "bfloat16"):
            module.convert(checkpoint, self.root / "invalid.n2pm")
        self.assertFalse((self.root / "invalid.n2pm").exists())


if __name__ == "__main__":
    unittest.main()
