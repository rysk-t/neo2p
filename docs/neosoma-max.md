# neoSoma CNN 1.0 Max

[日本語](neosoma-max.ja.md) · [Application](../README.md) · [Python](../python/README.md#neosoma-cnn-10-max) · [Detection accuracy](neosoma-max-detection.md) · [Max 1.0N and Max 1.1ribo-beta](neosoma-max-models.md)

Use detector `neosoma-residual-cnn`. Its weights are built into neo2p, so the viewer, the CLI and Python need no separate file (SHA-256 `f008ae303e60f4d5a27ea59662ab835689bd3f0bdc0b38917f6e6e7362b8497f`). An external `.n2pm` file can replace them. The application still defaults to neoSoma. The built-in neoSoma CNN 1.0 Light retains its own ID `neosoma-cnn` and device default.

[Detection accuracy](neosoma-max-detection.md) reports a test on 14 recordings that were not used for training, with its conditions and limits.

Since v0.9.7 this detector has models to choose from. The default is still Max 1.0, which this page describes. **Max 1.0N**, trained with added noise, and the experimental **Max 1.1ribo-beta** are chosen with `--max-model` (**Model** in the viewer). [Max 1.0N and Max 1.1ribo-beta](neosoma-max-models.md) says how they differ, what has been measured and what has not.

## Run from a recording

Choose **neoSoma CNN 1.0 Max** in **Signal Extraction → Detection** or **Quick config**. Check **CNN device** and the per-plane frame rate, then run. Without an external file the run uses the built-in weights.

**External weights.** To use other weights, choose a trusted `.n2pm` file with **...** under **External weights (.n2pm, optional)**.

- A path you choose, or one restored from a preset or **History → Use these settings**, always takes precedence over the built-in weights. If that file is missing, damaged or has another SHA-256 than the one saved, the run stops. It never continues with the built-in weights instead.
- When you select Max and no path or hash is set, the viewer checks the directory containing its executable, then `%USERPROFILE%\.neo2p` if that directory has no `.n2pm`, as for `neo2p_classifier.json`. On macOS the executable is inside `neo2p-view.app`, so the viewer checks `~/.neo2p` only. In the first folder containing any `.n2pm`, it selects the file only if exactly one is present and passes validation. Otherwise the built-in weights stay selected. The launch directory is never searched, and the CLI and Python do not search at all.
- **Use built-in weights** clears the path and hash.
- Settings restored from a run with the built-in weights keep their hash. If a later version of neo2p has other built-in weights, the run stops until you choose again.
- Keep external weights outside the results folder.

In **Quick config**, **Use this configuration** applies a valid proposal, even with a blank name or after an unsuccessful save. It does not save a preset. To save the proposal only, enter **Preset name** and click **Save as preset...**. Click **Run** separately to start extraction. On the CLI, `--cnn-weights FILE.n2pm` gives an external file.

```sh
neo2p --run movie.tif OUTDIR --fs 30 --detector neosoma-residual-cnn --keep-binned
neo2p --detect OUTDIR/plane0/binned.npy CHECK --detector neosoma-residual-cnn --cnn-device cpu --cnn-diagnostics
```

- The first command runs the recording pipeline, including registration, one-second averaging, native detection and trace extraction. `--keep-binned` retains the input for reuse. Omit `--bin`. Max rounds the frames per second to the nearest integer and requires at least 32 complete bins; with fewer, the run stops before the scan calibration and the motion correction. `--nbins` caps their count without widening bins.
- The second command detects directly on the entire supplied array. With a registration crop, supply the corresponding cropped bins, `--image` and `--crop`, or use Python's `plane.detect()` on the saved run. Bins must be finite little-endian float32 in C order (time, row, column), at least 32 × 96 × 96 after cropping. Each pixel's time average must exceed −1.
- **CPU** is the Max default and skips GPU discovery. **GPU** requires a compatible OpenCL GPU and driver. It runs the stem and eight residual blocks on that device. Feature creation, prediction heads, mask selection and extraction run on CPU. A requested GPU failure is an error. **Auto** alone can retry on CPU, reporting the reason in the log and `cnn_fallback`. Read `cnn_backend` for the actual device.
- No Python, PyTorch, LibTorch, SciPy or separate inference runtime is required on the user's computer. The optional Python wrapper calls the same executable through `run()` and `detect()`. With `cnn_weights`, standalone Max `detect()` needs `cnn_backend="native"` for the executable. For compatibility, without that option it uses the PyTorch comparison and a trusted state dict. Only that comparison accepts `cnn_device="cuda"`.

## Fixed processing and results

Subtracting the acquisition zero can produce negative pixel means. If the smallest temporal mean in the detection crop is at or below −1, Max adds a single offset to the brightness features for that plane to bring the minimum mean to zero. The log and `ops.json` (or `detect.json` for standalone detection) record the correction as `cnn_brightness_offset`. The saved bins, projection images and extracted traces retain their measured values. Means above −1 throughout the crop need no adjustment.

Motion correction and day alignment can bring pixels in from outside the image. A pixel has no value in a one-second bin when every frame of that bin did so. In a second without a frame, no pixel has a value. When you run Max on a recording (`--run`, the GUI or `neo2p.run()`), it handles these missing values inside the margins:

- It detects in the largest rectangle of pixels that have a value in at least 75% of the bins. The pixels beyond it are the image's edge.
- It fills the missing values left in that rectangle by linear interpolation over time, with the nearest value before the first bin and after the last. `binned.npy` keeps them missing.
- `run.txt` says how many pixels were left out and filled. `ops.json` keeps the numbers in `detect_missing` and the rectangle in `detect_region`. A run without missing values has no `detect_missing`, and its detection is unchanged.
- At least 32 bins, and 75% of all bins, must have a value at some pixel. The rectangle must be at least 96 × 96 pixels, before and after resizing. Otherwise the run stops with the reason before it replaces the images, kept bins, ROIs or traces of an earlier run.

Standalone `--detect` neither crops nor fills. It refuses non-finite bins, so `plane.detect()` cannot repeat a run that filled missing values.

The program builds all 32 projections and activity features from bins, performs preprocessing and averages eight orientations on the standard two-pixel grid. The residual network has 64 channels and eight blocks. The centre threshold is 0.4 with a 5 × 5 local peak test. A 30 × 30 mask is clipped to the image and keeps probabilities ≥ 0.5. Masks with fewer than 14 pixels are discarded. In stable descending centre-score order, IoU > 0.42 with an accepted mask suppresses a candidate. Auto-optimize, the Light-specific trace classifier and Light mask refinement do not apply.

`stat.json` and `stat.npy` preserve ROI order, `ypix`, `xpix`, normalized mask probabilities (`lam`), `residual_center` (row, column in full-image coordinates) and `residual_score` (centre probability). A recording run also writes the usual traces. `ops.json` for a run and `detect.json` for separate detection record the model, whether the weights are the built-in ones (`cnn_weights_builtin`), the path of an external file (`cnn_weights`, empty for the built-in ones), file and source SHA-256, feature names, grid, thresholds and device. Match weights, input, crop and execution environment when comparing runs. Rounding can change scores and boundary pixels across platforms.

With standalone `--cnn-diagnostics` the program also saves `features.npy`, `smoothed.npy`, `centers_by_view.npy`, `center_mean.npy`, `grid_yx.npy` and `regions.npy`. These are optional outputs. To compare a fresh diagnostic folder to a compatible reference kit using NumPy, run

```sh
python tools/compare_max_native.py CHECK REFERENCE --pack
python REFERENCE/check.py --compare CHECK
```

The first tool packs only the native outputs into new `stages.npz` and `standard.npz` and checks each array in saved order. It exits 0 on exact agreement and 2 for numerical differences. Omit `--pack` to repeat the comparison without creating files.

## Match the diameter (coarse imaging)

By default Max looks at the image at its own pixel scale. When cells are much smaller than 12 px, as in coarse imaging, or much larger, give their diameter and turn on **Match CNN input to diameter (coarse imaging)** next to it, `--cnn-match-diameter`, or Python's `cnn_match_diameter=True`. The option is off by default. At the default diameter of 12 px it changes nothing. Combining it with `--auto` is an error.

```sh
neo2p --run movie.tif OUTDIR --fs 30 --detector neosoma-residual-cnn --diameter 8 --cnn-match-diameter
```

- The one-second bins are resampled by 12 / sqrt(y × x) of the diameter, limited to 0.5–3, before the 32 planes are made. The interpolation is bilinear, repeats the edge pixels and averages when shrinking. 12 px is the reference diameter, the product default, and not a measured size of the training cells. Within 5% of factor 1 (about 11.43–12.63 px) nothing is resampled and the ROIs are those of the option off.
- Weights, thresholds, smoothing and the eight orientations stay the same. The 30 × 30 probabilities of each candidate are read back at the centres of the original pixels, and only then cut at 0.5. The minimum area of 14 pixels is divided by the area factor, to no less than 4 original pixels. Overlaps are compared in original pixels.
- ROIs, `residual_center`, summary images, saved bins and traces keep the original coordinates. A centre in the outer half of the first row or column is slightly negative, down to −0.5.
- The detection crop must be at least 96 × 96 pixels both before and after resampling.
- `ops.json` or `detect.json` records `cnn_match_diameter` and, under `cnn_match`, the requested and applied factors, whether the factor was limited or bypassed, both grid sizes and the minimum area used.
- Use it only with a diameter you have checked on the image. For cells around 12 px, or with a wrong diameter, it can lower accuracy.

**Memory and time.** The resampled movie is never held as a whole and nothing is written to disk for it. Its rows and frames are computed again from the one-second bins when needed, so a longer recording takes more time. The memory in use has these parts:

- The one-second bins, as without the option: 4 bytes per bin and pixel, so they grow with the recording. For 512 × 512 pixels they take 0.29 GiB for 300 bins and 4.88 GiB for 5,000.
- While the 32 planes are made, in addition to the bins: about 144 bytes per pixel of the resampled image for the planes and maps, and working memory. The working memory that would grow with the number of bins is limited to 512 MiB. This limits that part only, not the whole program.
- During the inference, after the bins are released: the planes, the probabilities and the network, about 0.3 GiB at 768 × 768 and 0.7 GiB at 1536 × 1536. An OpenCL driver takes memory of its own, about 0.45 GiB on the test machine.

Detection of a 512 × 512 pixel movie took the following on a Core i9-10980XE with 12 threads and an RTX 3090 (OpenCL, one run each). The last column is the peak in addition to the bins, driver included:

| Factor | Bins | Time | Bins in memory | Added peak |
|---|---:|---:|---:|---:|
| 1.5 | 300 | 10 s | 0.29 GiB | 0.48 GiB |
| 1.5 | 5,000 | 86 s | 4.88 GiB | 0.59 GiB |
| 3 | 300 | 39 s | 0.29 GiB | 0.86 GiB |
| 3 | 5,000 | 337 s | 4.88 GiB | 0.87 GiB |

The program works out these amounts, without the driver's, before allocating. If they would not fit, the run stops with the amounts and suggests a diameter closer to 12 px or a smaller area. It never continues without matching.

With `--cnn-diagnostics` the saved planes and maps are on the resampled grid. `features.npy` and `smoothed.npy` take 128 bytes per grid pixel each (288 MiB each at 1536 × 1536), `centers_by_view.npy` 8 bytes, and `regions.npy` 3.6 kB per candidate. The planes before smoothing and the regions also stay in memory until they are written. The check before the run includes those planes, and the regions are checked once the candidates are known.

The PyTorch comparison gives the same grid, but holds the resampled bins as a whole. It refuses more than 2 GiB of them, about 910 bins for 512 × 512 pixels at factor 1.5 and 227 at factor 3. Use `cnn_backend="native"` for longer recordings.

## Convert once on a development machine

Only other weights need this step. The built-in ones are `res/neosoma_cnn_max.bin`, a converted file that the build checks and compiles into every configuration.

From the repository root, use an isolated Python environment and **only a trusted state dict** for this exact network. The converter checks keys, tensor types and shapes, geometry and finite values. It refuses to overwrite a file.

```sh
python -m pip install "torch>=2.6" numpy
python tools/convert_max_weights.py trusted.pt model.n2pm
```

Provide the converted file to the executable with `--cnn-weights`. Retain the printed SHA-256 separately and pass `--cnn-weights-sha256 HEX` to check the file you intend to use. GUI history replay and Python's `plane.detect()` automatically check this digest. If the file has changed, reselect it in the GUI or supply `cnn_weights` explicitly in Python to use the new model. The built-in digest detects corruption and does not authenticate the supplier.

The fixed little-endian v1 file is 2,838,324 bytes. Its 48-byte header contains `N2PMAX\0\0`, uint32 version 1, uint32 tensor count 150 and the 32-byte source SHA-256. Each tensor has a 64-byte zero-padded ASCII name, uint32 type (1 float32, 2 int64), uint32 rank, four uint32 dimensions padded with zeroes, then C-order data. The last 32 bytes are SHA-256 of all preceding bytes. The reader checks size before loading, validates the fixed layout and values, and never executes checkpoint code.
