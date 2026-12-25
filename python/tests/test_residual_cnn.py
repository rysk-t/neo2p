"""The optional residual detector, with generated inputs and state dicts only."""

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import neo2p  # noqa: E402
from neo2p import _residual  # noqa: E402


DETECTOR = "neosoma-residual-cnn"


class DispatchTests(unittest.TestCase):
    def test_native_detectors_do_not_need_the_extra(self):
        def native(args, *unused, **kwargs):
            folder = Path(args[2])
            folder.mkdir()
            (folder / "stat.json").write_text("[]", encoding="utf-8")

        bins = np.zeros((3, 16, 16), dtype=np.float32)
        with mock.patch.dict(sys.modules, {"torch": None, "scipy": None}), \
                mock.patch("neo2p._run.run_cli", side_effect=native) as cli:
            for options, expected in [({}, []), (dict(detector="neosoma"), ["--detector", "neosoma"]),
                                      (dict(detector="neosoma-cnn", cnn_device="cpu"),
                                       ["--detector", "neosoma-cnn", "--cnn-device", "cpu"])]:
                self.assertEqual(len(neo2p.detect(bins, **options)), 0)
                self.assertEqual(cli.call_args.args[0][3:], expected)
            with self.assertRaisesRegex(KeyError, "cnn_weights"):
                neo2p.detect(bins, detector="neosoma-cnn", cnn_weights="ignored.pt")
            with self.assertRaisesRegex(ImportError, "residual-cnn"):
                neo2p.detect(np.zeros((32, 96, 96), np.float32), detector=DETECTOR, cnn_weights="external.pt")
            self.assertEqual(cli.call_count, 3)

    def test_torch_needs_weights_and_ignores_no_options(self):
        bins = np.zeros((32, 96, 96), np.float32)
        with mock.patch("neo2p._run.run_cli") as cli:
            with self.assertRaisesRegex(ValueError, r"neoSoma CNN 1\.0 Max .*cnn_weights"):
                neo2p.detect(bins, detector=DETECTOR, cnn_backend="torch")
            for key in ("threshold", "cnn_wand", "grid", "soma_multiscale"):
                with self.subTest(key=key), self.assertRaisesRegex(KeyError, key):
                    neo2p.detect(bins, detector=DETECTOR, cnn_weights="a.pt", **{key: 1})
            for opts in (dict(extra_args=["--threshold", "1"]), dict(cnn_device="gpu"), dict(cnn_device="auto"),
                         dict(cnn_diagnostics=True), dict(threads=-1)):
                with self.subTest(options=opts), self.assertRaises(ValueError):
                    neo2p.detect(bins, detector=DETECTOR, cnn_weights="a.pt", **opts)
            cli.assert_not_called()

    def test_invalid_inputs(self):
        bins = np.zeros((32, 96, 97), np.float32)
        for movie in (bins[0], bins[:-1], bins[:, :95], bins[:, :, :95], bins.astype(np.float64),
                      np.full_like(bins, np.nan), np.full_like(bins, np.inf)):
            with self.subTest(shape=movie.shape), self.assertRaises(ValueError):
                neo2p.detect(movie, detector=DETECTOR, cnn_weights="a.pt")
        for opts in (dict(image=(96, 97), crop=(1, 0)), dict(crop=(-1, 0)), dict(image=(97,)), dict(crop=(0.1, 0))):
            with self.subTest(options=opts), self.assertRaises(ValueError):
                neo2p.detect(bins, detector=DETECTOR, cnn_weights="a.pt", **opts)
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "object.npy"
            np.save(file, np.array([{}], dtype=object))
            with self.assertRaises(ValueError):
                neo2p.detect(file, detector=DETECTOR, cnn_weights="a.pt")

    def test_output_cannot_replace_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            movie = folder / "features.npy"
            np.save(movie, np.zeros((32, 96, 96), np.float32))
            original = movie.read_bytes()
            with self.assertRaisesRegex(ValueError, "overwrite an input"):
                neo2p.detect(movie, folder, detector=DETECTOR, cnn_weights="weights.pt", cnn_diagnostics=True)
            self.assertEqual(movie.read_bytes(), original)
            (folder / "stat.npy").mkdir()
            with self.assertRaisesRegex(ValueError, "ordinary file"):
                neo2p.detect(movie, folder, detector=DETECTOR, cnn_weights="weights.pt")
            self.assertFalse((folder / "stat.json").exists())


def _stages(shape, yx, scores):
    grid = np.asarray(yx, dtype=np.int64).reshape(-1, 2)
    center = np.zeros(tuple((n + 1) // 2 for n in shape), dtype=np.float32)
    center[tuple(grid.T)] = scores
    return dict(smoothed=np.empty((32, *shape), np.float32), grid_yx=grid,
                center_mean=center, regions=np.zeros((len(grid), 30, 30), np.float32))


class DecodeTests(unittest.TestCase):
    def test_clipping_before_minimum_area_and_full_image_offset(self):
        z = _stages((35, 39), [(0, 0), (17, 19)], [0.6, 0.9])
        z["regions"][0, 13:15, 14:28] = 0.5  # one row outside the image, 14 valid pixels
        z["regions"][1, 14:16, 2:15] = 1    # only the first row is inside, 13 pixels
        z["regions"][1, 14, 1] = np.nextafter(np.float32(0.5), np.float32(0))
        cells, before = _residual._decode(z, (5, 7))
        self.assertEqual((len(cells), before), (1, 1))
        cell = cells[0]
        self.assertEqual(cell["residual_center"], [5.5, 7.5])
        self.assertEqual(cell["med"], [5, 7])
        np.testing.assert_array_equal(cell["ypix"], np.full(14, 5))
        np.testing.assert_array_equal(cell["xpix"], np.arange(7, 21))
        np.testing.assert_allclose(cell["lam"], np.full(14, 1 / 14))

    def test_stable_score_order_strict_iou_and_overlap_flags(self):
        z = _stages((75, 85), [(10, 12), (10, 15), (13, 15), (27, 35)], [0.8, 0.8, 0.7, 0.9])
        first = [(y, x) for y in range(19, 24) for x in range(24, 31)]
        # Areas 35 and 36, intersection 21, union 50. Exactly 0.42 must survive.
        second = first[14:] + [(y, x) for y in range(21, 24) for x in range(31, 36)]
        for i, coords in enumerate((first, second, first)):
            rows, cols = (np.array(coords) - 2 * z["grid_yx"][i] + 14).T
            z["regions"][i, rows, cols] = 0.75
        z["regions"][3, 12:16, 12:16] = 0.6
        stat, before = _residual._decode(z, (0, 0))
        self.assertEqual((before, len(stat)), (4, 3))
        self.assertEqual([r["residual_center"] for r in stat], [[54.5, 70.5], [20.5, 24.5], [20.5, 30.5]])
        self.assertEqual([r["overlap"].sum() for r in stat], [0, 21, 21])
        self.assertEqual(list(zip(stat[1]["ypix"], stat[1]["xpix"])), first)

    def test_matched_masks_on_the_native_image(self):
        try:
            from neo2p import _residual_match as matching
        except ImportError:
            self.skipTest("needs PyTorch")
        ones = np.ones((30, 30), np.float32)

        def decode(native, grid, points, regions, scores, crop=(0, 0)):
            z = _stages(grid, points, scores)
            for i, region in enumerate(regions):
                z["regions"][i] = region
            return matching.decode(z, native, crop)

        def rect(y, x, rows, cols):
            r = np.zeros((30, 30), np.float32)
            r[y:y + rows, x:x + cols] = 1
            return r

        # Three times: centres in the outer halves of the first and last pixels.
        cells, before = decode((101, 99), (303, 297), [(0, 0), (151, 148)], [ones, ones], [0.7, 0.7])
        self.assertEqual((len(cells), before, [c["npix"] for c in cells]), (2, 2, [25, 25]))
        np.testing.assert_allclose(cells[0]["residual_center"], [-1 / 6, -1 / 6])
        self.assertEqual((cells[0]["med"], cells[1]["med"]), ([0, 0], [100, 98]))
        self.assertEqual(cells[1]["residual_center"], [100.5, 98.5])
        # Half size: the same mask from two peaks eight points apart, 288 px.
        cells, before = decode((192, 224), (96, 112), [(16, 7), (16, 15)], [rect(11, 19, 9, 8), rect(11, 3, 9, 8)],
                               [0.81, 0.82], (13, 5))
        self.assertEqual((len(cells), before, cells[0]["npix"]), (1, 2, 288))
        self.assertEqual(cells[0]["residual_center"], [78.5, 66.5])
        # IoU 21 / 50 is kept, 22 / 50 is not.
        for shared in (21, 22):
            second = np.zeros((30, 30), np.float32)
            second[9:14, :10] = (np.arange(50) < shared).reshape(5, 10)
            cells, before = decode((120, 137), (120, 137), [(18, 20), (18, 28)], [rect(9, 16, 5, 10), second], [0.9, 0.85])
            self.assertEqual((len(cells), before), (2 if shared == 21 else 1, 2))
            self.assertEqual(cells[0]["overlap"].sum(), 21 if shared == 21 else 0)
        half = rect(9, 11, 2, 7) / 2
        less = half.copy()
        less[9, 11] = np.nextafter(np.float32(0.5), np.float32(0))
        cells, before = decode((131, 147), (131, 147), [(15, 15), (28, 37)], [half, less], [0.4, 0.4])
        self.assertEqual((len(cells), before, cells[0]["npix"]), (1, 1, 14))

        plan = matching.plan(8, (356, 324), 322)
        self.assertEqual((plan["factor"], plan["grid"], plan["bypass"], plan["clamped"], plan["min_area_native"]),
                         (1.5, [534, 486], False, False, 6))
        self.assertEqual(matching.plan(23, (242, 927), 40)["min_area_native"], 51)  # 51.5 less one rounding
        self.assertEqual(matching.plan(3, (100, 100), 40)["factor"], 3)
        self.assertTrue(matching.plan(3, (100, 100), 40)["clamped"])
        for d in (11.5, 12, 12.5):
            self.assertTrue(matching.plan(d, (97, 101), 32)["bypass"])
        with self.assertRaisesRegex(ValueError, "75 x 100 px, less than the 96 x 96"):
            matching.plan(24, (150, 200), 32)
        with self.assertRaisesRegex(ValueError, "10.99 GiB.*cnn_backend='native'"):
            matching.plan(8, (512, 512), 5000)
        for bad in (0, -8, 201, float("nan"), True, "8", None):
            with self.assertRaises(ValueError):
                matching.plan(bad, (150, 200), 32)

    def test_empty_outputs(self):
        for z in (_stages((15, 21), [], []), _stages((15, 21), [(0, 0)], [0.4])):
            cells, before = _residual._decode(z, (0, 0))
            self.assertEqual((len(cells), before), (0, 0))
            packed = _residual._packed(cells, (15, 21), len(z["grid_yx"]), before)
            self.assertEqual(packed["centers"].shape, (0, 2))
            self.assertEqual(packed["pixels"].shape, (0,))
            np.testing.assert_array_equal(packed["offsets"], [0])

    def test_native_extraction_accepts_masks_but_not_the_bundled_classifier(self):
        try:
            exe = neo2p.find_exe()
        except neo2p.Neo2pError:
            self.skipTest("set NEO2P_EXE for trace extraction")
        z = _stages((96, 96), [(21, 25)], [0.7])
        z["regions"][0, 10:20, 10:20] = 0.9
        cells, _ = _residual._decode(z, (0, 0))
        movie = np.zeros((40, 96, 96), dtype=np.float32)
        movie[:, 38:48, 46:56] = np.arange(40)[:, None, None]
        plane = neo2p.extract(cells, movie, fs=10, tau=1, threads=2, exe=exe)
        np.testing.assert_allclose(plane.F[0], np.arange(40), atol=1e-5)
        self.assertEqual(plane.spks.shape, (1, 40))
        with self.assertRaisesRegex(neo2p.Neo2pError, "cnn_score"):
            neo2p.extract(cells, movie, fs=10, tau=1, threads=2, exe=exe, classifier="builtin:neosoma-cnn")


class NetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
            import scipy  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("install neo2p[residual-cnn] for the CPU network tests")
        if tuple(map(int, torch.__version__.split(".")[:2])) < (2, 6):
            raise unittest.SkipTest("needs PyTorch 2.6 or later")
        from neo2p import _residual_cnn as cnn, _residual_features as features
        cls.torch, cls.cnn, cls.features = torch, cnn, features
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.weights = cls.root / "generated.pt"
        # An identity path through the first mean plane. The 2 x 2 bright spot
        # produces a single peak and zero mask logits give the inclusive 0.5 cut.
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            model = cnn.Model()
            for p in model.parameters():
                p.zero_()
            for layer in model.modules():
                if isinstance(layer, torch.nn.BatchNorm2d):
                    layer.weight.fill_(1)
            model.encoder.stem[0].weight[0, 0, 1:3, 1:3] = 1
            model.maps[0][0].weight[0, 0, 1, 1] = 1
            model.maps[1].weight[0, 0] = 1
            model.maps[1].bias[0] = -2
            torch.save(model.state_dict(), cls.weights)

    def test_fixed_network_and_safe_strict_loading(self):
        torch = self.torch
        state = torch.get_rng_state()
        model, digest = self.cnn.load_model(self.weights)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(digest, hashlib.sha256(self.weights.read_bytes()).hexdigest())
        self.assertFalse(any(module.training for module in model.modules()))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 700873)
        self.assertEqual(model.encoder.stem[0].weight.shape, (64, 32, 4, 4))
        self.assertEqual([b.body[0][0].dilation[0] for b in model.encoder.blocks], [1, 1, 1, 2, 1, 2, 1, 1])
        file = self.root / "invalid.pt"
        missing = model.state_dict()
        del missing["encoder.stem.1.num_batches_tracked"]
        for bad in ({"arbitrary": Path("x")}, {"off": model.off}, dict(model.state_dict(), extra=model.off),
                    missing, dict(model.state_dict(), pos=model.pos.half()),
                    dict(model.state_dict(), off=torch.zeros_like(model.off)),
                    dict(model.state_dict(), **{"maps.1.bias": torch.full((5,), float("nan"))})):
            torch.save(bad, file)
            with self.assertRaisesRegex(ValueError, "invalid weights"):
                self.cnn.load_model(file)
        with self.assertRaises(FileNotFoundError):
            neo2p.detect(np.zeros((32, 96, 96), np.float32), detector=DETECTOR,
                         cnn_weights=self.root / "missing.pt", threads=1)
        self.assertEqual(torch.get_num_threads(), 2)

    def test_smoothing_transform_and_peaks(self):
        torch, cnn = self.torch, self.cnn
        x = torch.arange(15, dtype=torch.float32).reshape(1, 1, 3, 5)
        z = np.pad(x[0, 0].numpy(), 1, mode="edge")
        k = np.array([1, 6, 1]) / 8
        expected = [[k @ z[y:y + 3, col:col + 3] @ k for col in range(5)] for y in range(3)]
        np.testing.assert_array_equal(cnn._smooth(x)[0, 0], expected)
        grid = torch.arange(49).reshape(7, 7)
        points = torch.tensor([[0, 0], [3, 5], [4, 6], [6, 0]])
        for v in range(8):
            transformed = cnn._view(grid, v)
            self.assertTrue(torch.equal(cnn._view(transformed, v, inverse=True), grid))
            y, col = cnn._locations(points, 7, v).T
            self.assertTrue(torch.equal(transformed[y, col], grid[points[:, 0], points[:, 1]]))
        center = torch.zeros(8, 11)
        center[0, 0:2] = 0.4
        center[4, 4] = 0.6
        center[6, 6] = 0.7
        center[7, 10] = 0.399
        self.assertEqual(cnn._peaks(center).tolist(), [[0, 0], [0, 1], [6, 6]])

    def test_signed_brightness(self):
        bins = np.random.default_rng(7).integers(5, 64, (32, 96, 97)).astype(np.float32)
        bins[:, 0, 0] = 0
        ref, offset = self.features.features(bins, return_offset=True)
        self.assertEqual(offset, 0)
        for shift in (1, 128):
            signed = bins - shift
            actual, offset = self.features.features(signed, return_offset=True)
            self.assertEqual(offset, shift)
            np.testing.assert_array_equal(actual, ref)
            np.testing.assert_array_equal(signed, bins - shift)
        valid, offset = self.features.features(bins - 0.5, return_offset=True)
        self.assertEqual(offset, 0)
        self.assertFalse(np.array_equal(valid, ref))
        folder = self.root / "signed"
        movie = np.full((32, 97, 101), -200, np.float32)
        movie[:, 30:32, 52:54] = -100
        cells = neo2p.detect(movie, folder, detector=DETECTOR, cnn_weights=self.weights, threads=1)
        self.assertEqual(cells[0]["residual_center"], [30.5, 52.5])
        self.assertEqual(json.loads((folder / "detect.json").read_text("utf-8"))["cnn_brightness_offset"], 200)

    def test_feature_planes_and_cropped_box_means(self):
        torch, features = self.torch, self.features
        rng = np.random.default_rng(741)
        bins = rng.uniform(10, 45, (33, 97, 101)).astype(np.float32)
        original = bins.copy()
        with torch.inference_mode():
            planes = features.features(bins)
            for size in (5, 11, 17, 21, 31):
                sample = torch.tensor(bins[:2, :, :96])
                box = features._box(sample, size).numpy()
                r = size // 2
                for y, x in ((0, 0), (32, 34), (96, 95)):
                    window = bins[:2, max(0, y - r):y + r + 1, max(0, x - r):min(96, x + r + 1)]
                    np.testing.assert_allclose(box[:, y, x], window.mean((1, 2)), rtol=1e-5)
                np.testing.assert_array_equal(sample, bins[:2, :, :96])
        np.testing.assert_array_equal(bins, original)
        self.assertEqual(planes.shape, (32, 97, 101))
        self.assertEqual(planes.dtype, np.float32)
        self.assertTrue(np.isfinite(planes).all() and (np.abs(planes) <= 4).all())
        self.assertTrue((np.ptp(planes, axis=(1, 2)) > 0).all())
        mean = np.log1p(bins.mean(0, dtype=np.float64).astype(np.float32))
        low, median, high = np.quantile(mean, (0.02, 0.50, 0.98))
        expected = ((mean.astype(np.float64) - median) * 2 / (high - low)).clip(-4, 4)
        np.testing.assert_allclose(planes[0], expected, atol=1e-6)

    def test_projection_vectors_at_an_interior_pixel(self):
        # Direct scalar correlations on a small movie, independent of the tiled half-precision product.
        rng = np.random.default_rng(213)
        z = rng.normal(size=(37, 97, 101)).astype(np.float32)
        z /= np.sqrt((z ** 2).mean(0))
        traces = self.torch.tensor(z)
        energy = self.torch.ones(z.shape[1:])
        y, x = 48, 50
        values = self.features._correlations(traces, energy)
        xy = []
        for r in (1, 3, 6):
            xy.append([np.mean(z[:, y, x] * (z[:, y + dy, x + dx] + z[:, y - dy, x - dx]) / 2)
                       for dy, dx in ((0, r), (r, 0))])
        expected = [(z[:, y, x] ** 3).mean(), *np.mean(xy, axis=1),
                    abs(xy[1][0] - xy[1][1]), abs(xy[2][0] - xy[2][1])]
        np.testing.assert_allclose([m[y, x].item() for m in values], expected, atol=1e-6)

        vectors = []
        for cy, cx in ((48, 48), (64, 64)):  # the two overlapping tiles at this pixel
            offsets = (-25, -12, 0, 12, 25)
            anchors = [(cy + a, cx + b) for a in offsets for b in offsets if abs(a) == 25 or abs(b) == 25]
            points = [(y, x), (y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)]
            corr = np.array([[np.mean(z[:, i, j] * z[:, a, b]) for a, b in anchors] for i, j in points])
            corr -= corr.mean(1, keepdims=True)
            unit = corr / np.linalg.norm(corr, axis=1, keepdims=True)
            sim = unit[1:] @ unit[0]
            gap = np.sqrt(((corr[1:] - corr[0]) ** 2).mean(1))
            vectors.append((sim.mean(), sim.min(), gap.mean(), abs(sim[:2].mean() - sim[2:].mean())))
        maps = self.features._reference_maps(traces, energy).numpy()
        np.testing.assert_allclose(maps[:, y, x], np.mean(vectors, axis=0), atol=0.002)

    def test_low_contrast_prefix_rounding(self):
        # At this aspect ratio the row scan pairs 32 samples and carries the last sum
        # into the next block. A wider cumsum changes the variance of a near-flat image.
        row = np.linspace(6, 6.01, 128, dtype=np.float32)
        image = np.tile(row, (128, 1))
        result = self.features._prefix(self.torch.tensor(image), -1).numpy()
        carry = np.float32(0)
        for start in range(0, len(row), 32):
            block = row[start:start + 32].copy()
            block[0] += carry
            while len(block) > 1:
                block = block[::2] + block[1::2]
            carry = block[0]
            np.testing.assert_array_equal(result[:, start + 31], carry)
        self.assertFalse(np.array_equal(result[0], np.cumsum(row, dtype=np.float64).astype(np.float32)))

        # The time and vertical scans add one element at a time in float32.
        line = self.torch.tensor([2.0 ** 24, 1.0, -(2.0 ** 24)])
        for axis, shape in ((0, (3, 1, 1)), (-2, (1, 3, 1))):
            total = self.features._prefix(line.reshape(shape), axis)
            self.assertEqual(total.flatten().tolist(), [2.0 ** 24, 2.0 ** 24, 0.0])

    def test_center_sigmoid_uses_the_full_maps_layout(self):
        # Casting only the selected plane compacts it. A contiguous sigmoid
        # can round differently from the same function on the original view.
        torch = self.torch
        model, _ = self.cnn.load_model(self.weights)
        views = torch.zeros((1, 32, 34, 38)).contiguous(memory_format=torch.channels_last)
        views[0, 0] = torch.linspace(-2, 2, 34 * 38).reshape(34, 38)
        heads = []
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16), \
                model.maps.register_forward_hook(lambda module, args, output: heads.append(output)):
            center, _ = model(views)
            expected = heads[0].float()[:, 0]
            self.assertEqual(center.stride(), expected.stride())
            self.assertTrue(torch.equal(center.sigmoid(), expected.sigmoid()))

    def test_activity_order_against_direct_neighbourhoods(self):
        from scipy.ndimage import uniform_filter

        bins = np.random.default_rng(310).uniform(10, 45, (35, 96, 98)).astype(np.float32)
        # Broad stripes keep local variance well-conditioned for the double-precision comparison.
        bins *= np.where((np.arange(98) // 6) % 2, 1.8, 0.4).astype(np.float32)
        # Use full windows in the interior. Compute the trend by direct averaging instead of prefix sums.
        values = bins.astype(np.float64)
        mean = values.mean(0)
        y, x = 45, 54
        log = np.log1p(mean)
        window = log[y - 10:y + 11, x - 10:x + 11]
        expected = [(log[y, x] - np.mean(patch)) / np.std(window)
                    for patch in (window, log[y - 2:y + 3, x - 2:x + 3])]
        expected.extend([np.log1p(values[:, y, x].max() - mean[y, x]),
                         np.log1p(mean[y, x] - values[:, y, x].min())])
        v = values - mean
        v -= v.mean((1, 2), keepdims=True)
        v -= np.stack([v[max(0, t - 6):t + 7].mean(0) for t in range(len(v))])
        trace = v[:, y, x]
        expected.append(np.mean(trace[1:] * trace[:-1]) / np.mean(trace ** 2))
        v /= mean
        bg = (uniform_filter(v, (1, 31, 31)) * 961 - uniform_filter(v, (1, 17, 17)) * 289) / 672
        local = v - bg
        d, outer = local[:, y, x], bg[:, y, x]
        near = []
        for r in (2, 5):
            patches = local[:, y - r:y + r + 1, x - r:x + r + 1]
            near.append((patches.sum((1, 2)) - d) / ((2 * r + 1) ** 2 - 1))

        def rms(a):
            return np.sqrt(np.mean(a ** 2))

        cov = np.mean(outer * v[:, y, x])
        expected.extend([cov / rms(outer) ** 2, cov / (rms(outer) * rms(v[:, y, x])), np.log(rms(d))])
        expected.extend(np.max(a) / rms(a) for a in near)
        expected.extend(np.log(rms(a)) for a in near)
        expected.extend(np.mean(a * d) / (rms(a) * rms(d)) for a in near)
        for a in near:
            trigger = (a / rms(a) - 1.5).clip(0, 6)
            expected.append(np.sum(trigger * d / rms(d)) / np.sqrt(1 + np.sum(trigger ** 2)))
        actual = [m[y, x] for m in self.features._activity(bins)]
        np.testing.assert_allclose(actual, expected, atol=2e-4)

    def test_cuda_never_falls_back_to_cpu(self):
        torch = self.torch
        folder = self.root / "unavailable"
        bins = np.zeros((32, 96, 96), np.float32)
        for runtime, available, reason in ((None, False, "CUDA-enabled"), ("12.8", False, "available GPU"),
                                           ("12.8", True, "bfloat16")):
            with self.subTest(runtime=runtime, available=available), \
                    mock.patch.object(torch.version, "cuda", runtime), \
                    mock.patch.object(torch.cuda, "is_available", return_value=available), \
                    mock.patch.object(torch.cuda, "is_bf16_supported", return_value=False), \
                    mock.patch.object(self.cnn, "load_model") as load:
                with self.assertRaisesRegex(RuntimeError, reason):
                    neo2p.detect(bins, folder, detector=DETECTOR, cnn_device="cuda",
                                 cnn_weights=self.weights, threads=1)
                load.assert_not_called()
                self.assertFalse(folder.exists())
                self.assertEqual(torch.get_num_threads(), 2)

    @unittest.skipUnless(os.environ.get("NEO2P_TEST_CUDA") == "1", "set NEO2P_TEST_CUDA=1 to run on a CUDA GPU")
    def test_explicit_cuda_detection_and_precision(self):
        torch = self.torch
        movie = np.full((32, 97, 101), 100, np.float32)
        movie[:, 30:32, 52:54] = 500
        folder = self.root / "cuda"
        axes = set()
        prefix = self.features._prefix
        forward = self.cnn.Model.forward

        def check_scan(x, axis):
            self.assertTrue(x.is_cuda)
            self.assertFalse(torch.is_autocast_enabled("cuda"))
            axes.add(axis)
            return prefix(x, axis)

        def check_network(model, views):
            self.assertTrue(views.is_cuda)
            self.assertEqual(views.device, model.off.device)
            self.assertTrue(torch.is_autocast_enabled("cuda"))
            self.assertEqual(torch.get_autocast_dtype("cuda"), torch.bfloat16)
            return forward(model, views)

        def settings():
            return (torch.cuda.current_device(), torch.get_num_threads(),
                    torch.get_float32_matmul_precision(), torch.backends.cudnn.benchmark)

        original = settings()
        with mock.patch.object(self.features, "_prefix", check_scan), \
                mock.patch.object(self.cnn.Model, "forward", check_network), \
                torch.autocast("cuda", dtype=torch.float16):
            result = neo2p.detect(movie, folder, detector=DETECTOR, cnn_device="cuda",
                                  cnn_weights=self.weights, cnn_diagnostics=True, threads=1)
            self.assertTrue(torch.is_autocast_enabled("cuda"))
            self.assertEqual(torch.get_autocast_dtype("cuda"), torch.float16)
        self.assertEqual(settings(), original)
        self.assertEqual(axes, {-1, -2, 0})
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["residual_center"], [30.5, 52.5])
        self.assertEqual(result[0]["npix"], 900)
        self.assertGreater(result[0]["residual_score"], 0.9)
        info = json.loads((folder / "detect.json").read_text(encoding="utf-8"))
        self.assertIn("neoSoma CNN 1.0 Max, CUDA (neosoma-residual-cnn)", (folder / "run.txt").read_text("utf-8"))
        self.assertEqual(info["cnn_device"], "cuda")
        self.assertEqual(info["cnn_backend"], "torch-cuda-bfloat16")
        self.assertEqual(info["cuda"]["runtime"], torch.version.cuda)
        self.assertEqual(info["cuda"]["index"], original[0])
        self.assertEqual(info["cuda"]["matmul_precision"], original[2])
        with np.load(folder / "stages.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["grid_yx"], [[15, 26]])
            np.testing.assert_array_equal(z["regions"], np.full((1, 30, 30), 0.5))
            self.assertEqual(z["center_mean"][15, 26], result[0]["residual_score"])

    def test_matched_diameter(self):
        movie = np.full((32, 97, 101), 100, np.float32)
        movie[:, 30:32, 52:54] = 500
        folder = self.root / "matched"
        plain = neo2p.detect(movie, detector=DETECTOR, cnn_weights=self.weights, threads=1)
        cells = neo2p.detect(movie, folder, detector=DETECTOR, cnn_weights=self.weights, cnn_diagnostics=True, threads=1,
                             image=(115, 128), crop=(3, 7), diameter=8, cnn_match_diameter=True)
        self.assertGreater(len(cells), 0)
        for cell in cells:
            self.assertTrue(((cell["ypix"] >= 3) & (cell["ypix"] < 100) & (cell["xpix"] >= 7) & (cell["xpix"] < 108)).all())
            self.assertLess(cell["npix"], 900)
            np.testing.assert_allclose(cell["residual_center"], [33.5, 59.5], atol=1.5)
        info = json.loads((folder / "detect.json").read_text("utf-8"))
        self.assertTrue(info["cnn_match_diameter"])
        self.assertEqual([info["cnn_match"][k] for k in ("factor", "native", "grid", "bypass", "min_area_native")],
                         [1.5, [97, 101], [146, 152], False, 6])
        self.assertEqual((info["min_area"], info["Ly"], info["crop"]), (14, 115, [3, 100, 7, 108]))
        self.assertEqual(np.load(folder / "features.npy").shape, (32, 146, 152))
        self.assertIn("matched to the diameter x1.5, 146 x 152 px", (folder / "run.txt").read_text("utf-8"))
        # Within 5% of 12 px, and at the default diameter, the native path itself.
        for d in ({}, dict(diameter=11.5)):
            same = neo2p.detect(movie, folder, detector=DETECTOR, cnn_weights=self.weights, threads=1, cnn_match_diameter=True, **d)
            np.testing.assert_array_equal(same[0]["lam"], plain[0]["lam"])
            np.testing.assert_array_equal(same[0]["ypix"], plain[0]["ypix"])
            self.assertTrue(json.loads((folder / "detect.json").read_text("utf-8"))["cnn_match"]["bypass"])
        # The resampling: constant images stay so, and an even enlargement keeps the mean.
        from neo2p._residual_match import resample
        np.testing.assert_allclose(resample(np.full((2, 97, 101), 7, np.float32), (146, 152)), 7, rtol=3e-7)
        ramp = np.broadcast_to(np.arange(100, dtype=np.float32), (1, 100, 100))
        np.testing.assert_allclose(resample(ramp, (200, 200))[0, 0, 2:-2], np.arange(200)[2:-2] / 2 - 0.25, atol=1e-5)
        np.testing.assert_allclose(resample(ramp, (50, 50))[0, 0, 1:-1], np.arange(50)[1:-1] * 2 + 0.5, atol=1e-5)
        with mock.patch.object(self.cnn, "predict", side_effect=self.torch.OutOfMemoryError("CUDA out of memory")):
            with self.assertRaisesRegex(MemoryError, "cnn_backend='native'"):
                neo2p.detect(movie, detector=DETECTOR, cnn_weights=self.weights, diameter=8, cnn_match_diameter=True)
            with self.assertRaises(self.torch.OutOfMemoryError):
                neo2p.detect(movie, detector=DETECTOR, cnn_weights=self.weights)
        with self.assertRaisesRegex(KeyError, "diameter"):
            neo2p.detect(movie, detector=DETECTOR, cnn_weights=self.weights, diameter=8)
        with self.assertRaises(TypeError):
            neo2p.detect(movie, detector=DETECTOR, cnn_weights=self.weights, cnn_match_diameter=1)

    def test_public_detection_disk_roundtrip_and_diagnostics(self):
        movie = np.full((32, 97, 101), 100, np.float32)
        movie[:, 30:32, 52:54] = 500
        path = self.root / "one-second.npy"
        np.save(path, movie)
        folder = self.root / "detect"
        with mock.patch.object(self.torch.cuda, "is_available", side_effect=AssertionError("unexpected CUDA probe")):
            result = neo2p.detect(path, folder, detector=DETECTOR, cnn_weights=self.weights, cnn_diagnostics=True,
                                  image=(115, 128), crop=(3, 7), threads=1)
        self.assertEqual(self.torch.get_num_threads(), 2)
        self.assertEqual(len(result), 1)
        cell = result[0]
        self.assertEqual(cell["residual_center"], [33.5, 59.5])
        self.assertGreater(cell["residual_score"], 0.9)
        self.assertNotIn("cnn_score", cell)
        self.assertEqual(cell["npix"], 900)
        np.testing.assert_array_equal(cell["ypix"], np.repeat(np.arange(19, 49), 30))
        np.testing.assert_array_equal(cell["xpix"], np.tile(np.arange(45, 75), 30))
        np.testing.assert_allclose(cell["lam"], np.full(900, 1 / 900))
        for saved in (neo2p.Plane(folder, allow_pickle=False).stat, np.load(folder / "stat.npy", allow_pickle=True)):
            self.assertEqual(len(saved), 1)
            for key, value in cell.items():
                np.testing.assert_array_equal(saved[0][key], value)
        text = (folder / "detect.json").read_text(encoding="utf-8")
        self.assertNotIn(self.weights.name, text)
        info = json.loads(text)
        self.assertIn("neoSoma CNN 1.0 Max, CPU (neosoma-residual-cnn)", (folder / "run.txt").read_text("utf-8"))
        self.assertEqual(info["detector"], DETECTOR)
        self.assertEqual(info["cnn_model"], "residual-64x8-v1")
        self.assertEqual(info["cnn_device"], "cpu")
        self.assertEqual(info["cnn_backend"], "torch-cpu-bfloat16")
        self.assertNotIn("cuda", info)
        self.assertEqual(info["cnn_weights_sha256"], hashlib.sha256(self.weights.read_bytes()).hexdigest())
        self.assertEqual(info["crop"], [3, 100, 7, 108])
        self.assertEqual(info["channels"], list(self.features.CHANNELS))
        self.assertEqual([info[k] for k in ("grid", "stride", "views", "pad", "peak", "threshold",
                                            "window", "mask_cut", "min_area", "nms")],
                         ["standard", 2, 8, 64, 5, 0.40, 30, 0.50, 14, 0.42])
        self.assertEqual(np.load(folder / "features.npy", allow_pickle=False).shape, (32, 97, 101))
        with np.load(folder / "stages.npz", allow_pickle=False) as z:
            self.assertEqual(z["centers_by_view"].shape, (8, 49, 51))
            self.assertEqual(z["center_mean"].shape, (49, 51))
            np.testing.assert_array_equal(z["grid_yx"], [[15, 26]])
            np.testing.assert_array_equal(z["regions"], np.full((1, 30, 30), 0.5))
        with np.load(folder / "standard.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["pixels"], cell["ypix"] * 128 + cell["xpix"])
            np.testing.assert_array_equal(z["offsets"], [0, 900])
            np.testing.assert_array_equal(z["centers"], [cell["residual_center"]])
            np.testing.assert_array_equal(z["scores"], [cell["residual_score"]])


if __name__ == "__main__":
    unittest.main()
