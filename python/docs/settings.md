# The settings of `neo2p.run()`

[日本語](settings.ja.md) · [Package README](../README.md) · [Tutorial](tutorial.md) · [API reference](api.md)

Every setting of a run, by the section `neo2p.default_settings()` has it in. A setting's name is its command-line option's with `_` for `-`, so this page is also a list of the `neo2p --run` options.

```python
import neo2p

res = neo2p.run("recording.tif", "out", tau=0.7, mc="rigid")       # by name
s = neo2p.default_settings()
s["registration"]["mc"] = "rigid"                                   # or in the dict
res = neo2p.run("recording.tif", "out", s, tau=0.7)                 # a name given wins over the dict
print(neo2p.run_args(s, tau=0.7))                                   # the options that call passes
```

- A setting left as `None` is not passed, and the program uses its own default: the value in brackets below. What a run really used is in `plane.ops`.
- `True` for an on/off setting passes the bare option. `False` passes nothing, except where the table says so.
- A list or tuple is passed as `a,b,c`.
- A name that is not on this page raises `KeyError`. Options without a setting go in `extra_args=[...]`.

The tests compare this page with the package and the package with the program (`src/commands.cpp`), so a setting cannot be added or renamed without it.

## Top level

| Setting | Option | Value | Meaning [default] |
|---|---|---|---|
| `preset` | `--preset` | `"rcamp3"`, `"jgcamp7f"` | An indicator's settings, applied before every other setting. `rcamp3`: `tau` 1.5, `xbin` 2, `diameter` 10, `spatial_scale` 1, `threshold` 0.5, `high_pass` 50, `denoise` on, `margins` 20, 4, 16, 16. `jgcamp7f`: `tau` 0.7, `diameter` 10. [none] |
| `tau` | `--tau` | seconds | The decay time for deconvolution and for automatic binning outside the two CNNs. [1] |
| `fs` | `--fs` | Hz | The frame rate. [from the recording (ScanImage TIFFs too); another TIFF needs it] |
| `diameter` | `--diameter` | px, 2 to 200 | The cells' diameter. For neoSoma this is the outer diameter. For either CNN it affects ROI statistics only, unless `cnn_match_diameter` is on. [12] |
| `auto` | `--auto` | `True` | The cells' size is estimated from the mean image, and `diameter`, `spatial_scale` and `min_size` are set from it. [off] |
| `threads` | `--threads` | count | Worker threads. [0: one per logical processor] |

## `io`

| Setting | Option | Value | Meaning [default] |
|---|---|---|---|
| `planes` | `--planes` | list of indices | The planes to process, by index (path × AD channels + channel). [all] |
| `paths` | `--paths` | list of indices | Every plane of these paths. [all] |
| `channel` | `--channel` | index | Only the planes of this AD channel. [all] |
| `planes_by_frame` | `--planes-by-frame` | 1 to 8 | A TIFF or ND2 time series whose frames cycle through N focuses is read as N planes (frame `t * N + k` is plane `k`). [what was set for the recording in the window, else 1] |
| `depth` | `--depth` | 1 to 64 | When `path` is a folder of recordings: how many folders down they are looked for. [1] |
| `xbin` | `--xbin` | 1 to 4 | Every N columns are averaged along x after the motion correction. [1] |
| `rois` | `--rois` | a `rois.json` file | Traces for these ROIs instead of a detection. The file: `{"um": D, "rois": [{"plane": P, "x": X, "y": Y, "um": D}, ...]}` or ROIs with `xpix` / `ypix`. |
| `keep_binned` | `--keep-binned` | `True` | `plane<k>/binned.npy`, the binned movie the detection read, is kept (for `plane.detect()`). [off] |
| `movie` | `--movie` | `True` | `plane<k>/mov.npy`, the motion-corrected movie (int16), is written. [off] |
| `data_bin` | `--data-bin` | `True` | `plane<k>/data.bin`, suite2p's registered binary, is written. [off] |

## `preprocessing`

Optional and off by default: a run without these settings leaves the scan geometry and the pixel values as recorded. See "Optional scan and filter preprocessing" in the [main README](../../README.md).

| Setting | Option | Value | Meaning [default] |
|---|---|---|---|
| `preprocess` | `--preprocess` | `"none"`, `"recommended"` | `recommended`: the scan phase corrected when it is found, and a time Gaussian (sigma 1 frame) for the detection. Not with `denoise` (with `preset="rcamp3"`, which turns it on, add `denoise=False`), `scan`, `denoise_method` or the five filter settings. [none] |
| `preprocess_file` | `--preprocess file` | a settings `.json` | The scan and filter settings saved by the window's Advanced preprocess, for the same recording. Not with the scan and filter settings of this section, `denoise`, `mc` or `motion_file`. |
| `scan` | `--scan` | `"none"`, `"auto"`, `"file"` | The scan correction: estimated from the recording's frames (`auto`), or taken from a saved calibration (`file`). [none] |
| `scan_file` | `--scan-file` | a calibration `.json` | The calibration `scan="file"` reads. [the results folder's `scan_calibration.json`] |
| `scan_frames` | `--scan-frames` | an integer, 12 to 1000000 | How many frames the estimate reads. [400] |
| `scan_kernel` | `--scan-kernel` | `"short"`, `"long"` | The resampling kernel of the phase correction. `long` needs the scan correction on (`scan`, `scan_bidirectional="auto"` or `preprocess="recommended"`). [short] |
| `first_scan_ordinal` | `--first-scan-ordinal` | 0 or more | The scan's number of the recording's first frame (only whether it is even or odd matters). [0] |
| `scan_bidirectional` | `--scan-bidirectional` | `True`, `"auto"`, `False` | For a recording whose files do not say how it was scanned. `True`: taken as bidirectional (needs `scan="auto"` or `"file"`, or `preprocess="recommended"`). `"auto"`: corrected when the image shows it clearly. `False` (passed as `no`): taken as unidirectional. |
| `scan_forward` | `--scan-forward` | `"even"`, `"odd"` | Which lines run forward. Only with `scan_bidirectional` `True` or `"auto"`. [even] |
| `scan_fill` | `--scan-fill` | 0 to 1, or `"auto"` | The fill fraction of a sinusoidal scan in time (0: constant speed); `auto` estimates it. Only with `scan_bidirectional` `True` or `"auto"`. |
| `denoise_method` | `--denoise-method` | `"none"`, `"wiener"`, `"mp-hard"`, `"optimal"`, `"xy-gaussian"`, `"xy-median"`, `"time-gaussian"`, `"time-median"`, `"gat-<method>"` | A filter on the frames, by name. Not together with the five filter settings below or `denoise`. `"deepcad-rt"` is in laboratory builds only. [none] |
| `denoise_scope` | `--denoise-scope` | `"detect"`, `"extract"`, `"both"`, `"none"` | Which stage reads the filtered frames: the detection, the traces, or both. [detect] |
| `xy_gaussian` | `--xy-gaussian` | `(sx, sy)` px, each 0 to 16, one above 0 | A Gaussian along x and y, its sigmas. |
| `xy_median` | `--xy-median` | `(nx, ny)` px, odd, 1 to 31 | A median over a window along x and y. |
| `time_gaussian` | `--time-gaussian` | sigma, frames, above 0 to 21 | A Gaussian along time. |
| `time_mean` | `--time-mean` | frames, odd, 1 to 129 | A running mean along time. |
| `time_median` | `--time-median` | frames, odd, 1 to 129 | A running median along time. |
| `noise_diagnostics` | `--noise-diagnostics` | `True`, or a count | Noise statistics from pairs of neighbouring frames are recorded with the results (`True`: 64 pairs). [off] |

## `registration`

| Setting | Option | Value | Meaning [default] |
|---|---|---|---|
| `mc` | `--mc` | `"none"`, `"rigid"`, `"nonrigid"`, `"file"`, or a motion table's path | The motion correction: measured (`rigid`, `nonrigid`), read from a table (`file`: the one an earlier run into the same output folder used, or else the one kept with the recording; a `.json` or `.f32` path: that one), or none. [nonrigid] |
| `mc_interpolation` | `--mc-interpolation` | `"bilinear"`, `"bicubic"` | How the corrected frames are resampled. Not with `mc="none"`. [the table's when one is read, else bilinear] |
| `mc_block` | `--mc-block` | px, 8 to 1024 | The side of a nonrigid block. [128] |
| `mc_block_um` | `--mc-block-um` | `True` | The blocks are made about square on the sample, from the recording's pixel size. [off] |
| `mc_method` | `--mc-method` | `"neo2p"`, `"suite2p"` | How the shifts are measured. [neo2p] |
| `mc_whiten` | `--mc-whiten` | 0 to 1 | How far the spectra are whitened: 1 is the phase correlation, 0 the plain cross-correlation. [1] |
| `mc_sigma` | `--mc-sigma` | px, 0 to 10 | The Gaussian on the reference's spectrum. [3] |
| `mc_ref` | `--mc-ref` | `"first"`, `"spread"` | The reference image: from the first 50 frames, or from frames spread over the recording. [spread] |
| `mc_passes` | `--mc-passes` | 1 to 8 | The measurement is repeated on what was left. [1] |
| `mc_channel` | `--mc-channel` | index | The channel that is registered. [all summed] |
| `mc_max_rigid` | `--mc-max-rigid` | px, 1 to 250 | How far the rigid shift is searched. Only when neo2p's own method measures the motion: not with `mc_method="suite2p"`, `mc="none"` or a table. [40] |
| `mc_max_block` | `--mc-max-block` | px, 1 to 60 | How far each block's shift is searched beyond the rigid one. Only when neo2p's own method measures the motion, as `mc_max_rigid`. [6] |
| `motion_file` | `--motion-file` | a motion table | The table `mc="file"` reads, instead of the one it would find. Needs `mc="file"`. |
| `align_file` | `--align-file` | an `_align.json` | The frames are aligned to a reference day by this file, after the motion correction. |
| `align_ref` | `--align-ref` | a results folder | The frames are aligned to the mean image of that earlier run. |

## `detection`

| Setting | Option | Value | Meaning [default] |
|---|---|---|---|
| `cells` | `--no-cells` | `False` | `False` stops after the summary images: no detection, traces or labels. [`True`] |
| `detector` | `--detector` | `"neosoma"`, `"neosoma-cnn"`, `"neosoma-residual-cnn"`, `"suite2p"`, `"lccd"`, `"cellpose-sam"`, `"max-cellpose-sam"`, `"suite2p-cellpose-sam"` | `"neosoma"` selects the default neoSoma detector. `"neosoma-cnn"` selects the bundled neoSoma CNN 1.0 Light. `"neosoma-residual-cnn"` selects native neoSoma CNN 1.0 Max. `"cellpose-sam"` selects Cellpose-SAM alone; `"max-cellpose-sam"` keeps neoSoma CNN 1.0 Max's ROIs and adds the masks of Cellpose-SAM that are not the same cells; `"suite2p-cellpose-sam"` does the same after Suite2p ([docs/cellpose-sam.md](../../docs/cellpose-sam.md)). The retired `"hybrid"` (Suite2p's ROIs, then LCCD's that do not overlap) still runs for earlier scripts and is never turned into another detector. [neosoma] |
| `cnn_device` | `--cnn-device` | `"auto"`, `"cpu"`, `"gpu"` | Light defaults to auto and Max to CPU. GPU requires OpenCL. Only auto allows CPU fallback. Max accelerates the encoder on GPU. |
| `cnn_weights` | `--cnn-weights` | path | Max only: a converted `.n2pm` file. [the built-in weights] |
| `cnn_weights_sha256` | `--cnn-weights-sha256` | 64 hex digits | Optional expected SHA-256 of the native Max weights. A mismatch stops the run. |
| `max_model` | `--max-model` | `"max-1.0"`, `"max-1.0n"`, `"max-1.1ribo-beta"` | Max only (alone or with Cellpose-SAM): the model. `max-1.0n` has the same network with weights trained with added noise (built-in weights only). `max-1.1ribo-beta` is experimental and takes no `cnn_match_diameter`. See [the models](../../docs/neosoma-max-models.md). [`"max-1.0"`] |
| `cnn_wand` | `--cnn-wand`, `--no-cnn-wand` | bool | Refine near-circular neoSoma CNN 1.0 Light masks before extraction. [True] |
| `cnn_match_diameter` | `--cnn-match-diameter`, `--no-cnn-match-diameter` | bool | Either CNN: resample the bins so that `diameter` becomes the 12 px reference diameter (the product default), for cells much smaller (coarse imaging) or larger than that. Factor 12 / `diameter`, limited to 0.5 to 3; within 5% of 1 (about 11.43 to 12.63 px) nothing changes. Masks return to the original pixels and `ops["cnn_match"]` records the factor and grids. At the default `diameter` of 12 nothing changes. Not with `auto`. [False] |
| `cellpose_image` | `--cellpose-image` | `"mean"`, `"enhanced"`, `"max"` | With Cellpose-SAM: the image it reads, computed from the detection's bins: the mean image, Suite2p's enhanced mean image, or the maximum projection (`"max"` here is that projection, not the detector neoSoma CNN 1.0 Max). [mean] |
| `cellpose_model` | `--cellpose-model` | path | With Cellpose-SAM: a copy of the official model file `cpsam_v2` on this PC, used after its size and SHA-256 are checked. [the downloaded copy in the user's folder] |
| `cellpose_download` | `--cellpose-download` | `"yes"`, `"no"` | With Cellpose-SAM: whether the model file (1.23 GB) may be downloaded when it is not on the PC. With `"no"` the run stops and says where to put the file. A download is not asked for: it is printed when it starts, with its terms (see NOTICE.md), whatever `verbose` is. [yes] |
| `nbins` | `--nbins` | count | At most this many bins for the detection. [5000] |
| `bin` | `--bin` | frames | Light targets one second (minimum two bins). Max fixes the width to the nearest whole number of frames in one second and needs at least 32 bins. Leave this unset for Max. Other detectors target `tau` × `fs`. `nbins` limits the count. |
| `threshold` | `--threshold` | 0.01 to 100 | suite2p's `threshold_scaling`: higher finds fewer ROIs. [1] |
| `spatial_scale` | `--spatial-scale` | 0 to 4 | suite2p's spatial scale; 0 estimates it. [0] |
| `high_pass` | `--high-pass` | bins | The window of the detection's high-pass along time. [100] |
| `denoise` | `--denoise`, `--no-denoise` | `True`, `False` | suite2p's PCA denoising before the detection (suite2p, and hybrid's suite2p pass). `False` is passed as `--no-denoise`, which turns a preset's off. [off] |
| `margins` | `--margins` | `(top, bottom, left, right)` px, or `"auto"` | Borders left out of the detection. The largest shift of the motion correction is used where it is more. `"auto"`: worked out for each plane from the motion correction, by the rules of suite2p's `compute_crop` (the GUI's default). `ops["margins"]` keeps the px used. neoSoma CNN 1.0 Max also leaves out the pixels at the edge that have a value in fewer than 75% of the one-second bins (`ops["detect_missing"]`). [0, 0, 0, 0] |
| `detect_area` | `--detect-area` | a polygon `[(x, y), ...]`, or a list of polygons | ROIs are looked for inside it only. Corners as fractions (0 to 1) of the image; several polygons: their union. [the whole image] |
| `max_iterations` | `--max-iterations` | count | The limit of ROIs (suite2p 1.x's `max_ROIs`, not a count of iterations). [20000] |
| `connected` | `--connected` | `True` | Each ROI is cut to the part connected to its strongest pixel. [off] |
| `soma_threshold` | `--soma-threshold` | above 0 | neoSoma's candidate threshold: higher keeps the stronger candidates. [3.5] |
| `soma_polarity` | `--soma-polarity` | `"auto"`, `"bright"`, `"dark"`, `"both"` | Which somata neoSoma looks for: bright and active ones, dark ones with a bright ring, or both. `auto`: the bright ones unless dark rings dominate, then only the dark ones (a field with vessels and shadows can lose most of its cells). Only with neoSoma. [both] |
| `soma_wand` | `--soma-wand`, `--no-soma-wand` | bool | Refine near-circular neoSoma masks before scoring and extraction. [True] |
| `soma_wand_grow` | `--soma-wand-grow` | bool | Let neoSoma's Wand add pixels when the images support a wider contour. Requires `soma_wand`. [False] |
| `soma_multiscale` | `--soma-multiscale`, `--no-soma-multiscale` | bool | Search ±15% around the reference diameter for neoSoma and neoSoma CNN 1.0 Light. Extra candidates have `soma_diameter_offset_pct` in `stat.json` and start with label 0 after extraction. [True] |
| `lccd_threshold` | `--lccd-threshold` | above 0 | LCCD's candidate threshold. [3.5] |
| `min_size` | `--min-size` | µm | ROIs smaller across than this are labelled not cells. [0: none] |
| `optimize` | `--optimize` | `True` | Search detection settings on one plane. Unavailable for both CNNs. [off] |
| `optimize_trials` | `--optimize-trials` | count | At most this many trials. [0: all] |
| `optimize_bins` | `--optimize-bins` | 0, or 2 or more | At most this many bins are searched. [1000; 0: all] |

## `extraction`

| Setting | Option | Value | Meaning [default] |
|---|---|---|---|
| `extract_raw` | `--extract-raw` | `True`, `"adjoint"`, `"nearest"`, `"none"`, `False` | F and Fneu are taken from the frames before the motion correction, through the ROIs moved with each frame. `True` is `adjoint`; `False` is passed as `none`. [none] |

## `classification`

| Setting | Option | Value | Meaning [default] |
|---|---|---|---|
| `classifier` | `--classifier` | a classifier `.json`, `"builtin:suite2p"`, `"builtin:neosoma"`, `"builtin:neosoma-cnn"` | The two neoSoma classifiers require scores from their matching detector. The neoSoma CNN 1.0 Light classifier (`builtin:neosoma-cnn`) is off by default. Enabling it adds candidates and uses their traces to score them after extraction. This requires a new detection with `cells=True` and no `rois`. The initial cutoff is 0.30. [neoSoma uses `builtin:neosoma`. Both CNNs default to off. The remaining detectors and `rois` use `neo2p_classifier.json`, `rcamp3_classifier.json` or `s2p_classifier.json` beside the program, then in `~/.neo2p`, then `builtin:suite2p`] |

## The options of the other functions

For **neoSoma CNN 1.0 Max**, set `detector="neosoma-residual-cnn"`. Only standalone `neo2p.detect()` has a `cnn_backend` option. Without `cnn_weights` it defaults to `"native"`, the executable with its built-in weights. With `cnn_weights` it defaults to the existing `"torch"` comparison, so select `"native"` for a `.n2pm` file. Both accept `image`, `crop` and `threads`. See the [one-second input and examples](../README.md#neosoma-cnn-10-max).

`neo2p.detect()` forwards the following options to the native `neo2p --detect` command.

| Option | Value | Meaning [default] |
|---|---|---|
| `image` | `(Ly, Lx)` | The size of the whole image, when the movie is a crop of it. |
| `crop` | `(y0, x0)` | Where the crop begins in the whole image. |
| `detector` | `"neosoma"`, `"neosoma-cnn"`, `"neosoma-residual-cnn"`, `"suite2p"`, `"cellpose-sam"`, `"max-cellpose-sam"`, `"suite2p-cellpose-sam"` | `"neosoma"` selects the default neoSoma detector. `"neosoma-cnn"` selects the bundled neoSoma CNN 1.0 Light. Max is described above; the three with Cellpose-SAM are as a run's. [neosoma] |
| `cnn_device` | `"auto"`, `"cpu"`, `"gpu"`, `"cuda"` | As for a run. The PyTorch comparison supports only CPU (default) or explicit CUDA without fallback. |
| `cnn_weights` | path | For Max, a `.n2pm` file for native execution [the built-in weights] or a trusted PyTorch state dict, which the comparison requires. |
| `cnn_weights_sha256` | 64 hex digits | Optional expected SHA-256 of the native Max weights. |
| `max_model` | `"max-1.0"`, `"max-1.0n"`, `"max-1.1ribo-beta"` | As for a run. The last two are native only. [`"max-1.0"`] |
| `cnn_diagnostics` | bool | With Max and `out`, also save feature planes and intermediate arrays. [False] |
| `cnn_wand` | bool | Apply Magic wand to near-circular neoSoma CNN 1.0 Light masks. [True] |
| `cnn_match_diameter` | bool | As a run's (either CNN, with `diameter`). The PyTorch comparison refuses more than 2 GiB of resampled bins. [False] |
| `cnn_extra_candidates` | bool | Keep about 1.5 times as many candidates for `extract(..., classifier="builtin:neosoma-cnn")`. [False] |
| `cellpose_image` | `"mean"`, `"enhanced"`, `"max"` | With Cellpose-SAM: the image it reads, computed from the detection's bins: the mean image, Suite2p's enhanced mean image, or the maximum projection (`"max"` here is that projection, not the detector neoSoma CNN 1.0 Max). [mean] |
| `cellpose_model` | path | With Cellpose-SAM: a copy of the official model file `cpsam_v2` on this PC, used after its size and SHA-256 are checked. [the downloaded copy in the user's folder] |
| `cellpose_download` | `"yes"`, `"no"` | With Cellpose-SAM: whether the model file (1.23 GB) may be downloaded when it is not on the PC. With `"no"` the run stops and says where to put the file. A download is not asked for: it is printed when it starts, with its terms (see NOTICE.md), whatever `verbose` is. [yes] |
| `diameter` | px | As a run's. [12] |
| `spatial_scale` | 0 to 4 | As a run's. [0] |
| `threshold` | 0.01 to 100 | As a run's. [1] |
| `max_iterations` | count | As a run's. [20000] |
| `soma_threshold` | above 0 | As a run's. [3.5] |
| `soma_tau_bins` | bins | neoSoma: the indicator's decay time in bins (`tau` × `fs` / the bin's length). A run sets it itself. [1] |
| `soma_polarity` | as a run's | As a run's. [both] |
| `soma_wand` | bool | Refine near-circular neoSoma masks before scoring and extraction. [True] |
| `soma_wand_grow` | bool | Let neoSoma's Wand add pixels when the images support a wider contour. Requires `soma_wand`. [False] |
| `soma_multiscale` | bool | Search ±15% around the reference diameter for neoSoma and neoSoma CNN 1.0 Light. Extra candidates have `soma_diameter_offset_pct` in `stat.json` and start with label 0 after extraction. [True] |
| `threads` | count | Worker threads. [all] |

`neo2p.extract()` (`neo2p --extract`):

| Option | Value | Meaning [default] |
|---|---|---|
| `fs` | Hz | The frame rate. Needed. |
| `tau` | seconds | The indicator's decay time. Needed. |
| `image` | `(Ly, Lx)` | The image's size, for a raw int16 movie without an `ops.json` beside it. |
| `classifier` | as a run's | Without it there is no `iscell`. For `builtin:neosoma-cnn` pass ROIs with neoSoma CNN 1.0 Light scores (`cnn_score`) from `detect` or `stat.json`. |
| `valid` | a vector of 0 / 1, one a frame | The frames to use. |
| `threads` | count | Worker threads. [all] |

`neo2p.deconvolve()` (`neo2p --deconvolve`):

| Option | Value | Meaning [default] |
|---|---|---|
| `fs` | Hz | The frame rate. Needed. |
| `tau` | seconds | The indicator's decay time. Needed. |
| `neucoeff` | number | The neuropil coefficient. [0.7] |
| `win_baseline` | seconds | The maximin baseline's window. [60] |
| `sig_baseline` | frames | The maximin baseline's smoothing. [10] |
| `threads` | count | Worker threads. [all] |

The settings of `neo2p.postprocess()` are in its docstring: see the [API reference](api.md).
