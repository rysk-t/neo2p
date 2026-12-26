# neo2p from Python

English | [日本語](README.ja.md)

The `neo2p` package runs the neo2p command-line program from Python (Jupyter, analysis scripts) and reads its results, which are in suite2p's file formats. Its shape follows suite2p's API: `default_settings()`, one call for the whole pipeline, and functions for single stages.

Use Python 3.9 or later with `numpy`. The native functions also need the `neo2p` program: `pip install neo2p` brings it inside the package; the package installed from the repository's folder needs a release download or your own build. They write the same files as the command line with the same options.

More than this page:

- [Tutorial](docs/tutorial.md): one recording from the file to a figure, with a script to run.
- [Settings](docs/settings.md): every setting of `run()`, its values and its default.
- [API reference](docs/api.md): every function and class, with its docstring.

## Install

```
pip install neo2p               # from PyPI (v0.9.7 and later), with the neo2p program inside
uv pip install neo2p            # the same with uv, into the environment `uv venv` made; in a uv project, `uv add neo2p`
pip install ./python            # or from this repository's folder: the package without the program
```

PyPI has two wheels, for Windows (x64) and for macOS 14 or later (Apple silicon and Intel), and no source distribution: on another system (Linux, an older macOS) `pip install neo2p` finds nothing to install. There is no `neo2p` program for Linux; the package from the repository's folder installs there, and `neo2p.load` reads results without the program.

The program is looked for in this order: the `exe=` argument, the environment variable `NEO2P_EXE` (the program or its folder), the package's own `bin` folder (a wheel with the program inside, below), `PATH`. `neo2p.exe_version()` shows which version answers. On macOS, the released program is notarized from v0.9.7; a downloaded program of an earlier release that was never opened is blocked: allow it once with `xattr -dr com.apple.quarantine FOLDER`.

### A wheel with the program inside

```
python tools/build_wheel.py dist/neo2p-v0.9.7-windows-x64.zip      # -> dist/neo2p-0.9.7.post1-py3-none-win_amd64.whl
pip install dist/neo2p-0.9.7.post1-py3-none-win_amd64.whl
```

- `tools/build_wheel.py` makes a wheel from a download's zip (Windows or macOS), with that zip's `neo2p` program, its window program `neo2p-view`, `LICENSE` and `NOTICE.md` inside. After `pip install` of it nothing else has to be set up.
- From 0.9.7.post1 the wheel has the window program and the command `neo2p-view`: in the environment it was installed into, `neo2p-view` opens the window and `neo2p-view recording.tif` opens a recording; every argument goes to the program as it is. The first 0.9.7 wheels have the command-line program only: `pip install -U neo2p` brings 0.9.7.post1, the same v0.9.7 programs with the window program added.
- The wheel is for one platform (`win_amd64`, or `macosx_14_0_universal2`) and any Python from 3.9. It can be made on any system. It needs the `build` package.
- It takes only a zip of the package's own version (for a package X.Y.Z.postN, the zip of X.Y.Z: the package released again with the same programs), and refuses a build with Intel MKL or one made from uncommitted files.
- The Windows and Intel Mac programs need a processor with AVX2. On one without, every call raises `Neo2pError` with the program's message.
- From v0.9.6 the [release page](https://github.com/rysk-t/neo2p/releases) has these two wheels beside the zips. From v0.9.7 the same two files are on [PyPI](https://pypi.org/project/neo2p/): `pip install neo2p` installs one of them.

## Run the pipeline

```python
import neo2p

res = neo2p.run("recording.tif", "out", tau=0.7)        # neo2p --run recording.tif out --tau 0.7
plane = res.planes[0]                                   # plane0/
plane.F, plane.Fneu, plane.spks                         # ROIs x frames, float32
plane.iscell                                            # ROIs x 2: label, probability
plane.stat                                              # array of dicts: ypix, xpix, lam, med, npix, ...
plane.ops                                               # settings and what the run measured
plane.meanImg, plane.meanImgE, plane.maxImg, plane.Vcorr, plane.max_proj
plane.cells                                             # indices of the ROIs labelled cells
plane.f_corr()                                          # F - 0.7 * Fneu (not dF/F)
print(res.log)                                          # run.txt

res = neo2p.load("out")                                 # results made earlier (also a suite2p folder)
```

`path` is a recording, a folder of recordings, or a list of recordings joined in time into one session. `res.planes` is a dict by plane index, so after `planes=[2, 6]` the planes are `res.planes[2]` and `res.planes[6]`.

When `out` was used before, the program leaves the files this run does not write (other planes, the cells' files after `cells=False`; v0.9.5 and earlier also an earlier `mov.npy`). The returned planes do not show those: `plane.has("F.npy")` is false and `plane.F` raises `FileNotFoundError`. `neo2p.load` shows a folder as it is, so use a new folder when the settings change what is written.

A failed run raises `neo2p.Neo2pError` with the program's message.

### Progress and stopping

```python
res = neo2p.run("recording.tif", "out", progress=True)        # prints "Motion correction 469 / 3000", ...

def show(stage, done, total):                                 # or your own function (a progress bar, a log)
    bar.update(stage, done, total)                            # total 0: not known
res = neo2p.run("recording.tif", "out", progress=show)
```

`progress` is called when a stage begins and, while its count moves, about five times a second. Interrupting (Ctrl-C, Jupyter's stop button), or an exception raised in `progress`, stops the run the way the window's Cancel does: `run.txt` ends with `Canceled`, the temporary files are removed, and the exception comes out of `run()` once the program has ended (at most 30 s later; an empty `plane<k>` folder can remain). The files it had written by then stay: when `out` held an earlier run's results, which are written over in place unless `data_bin=True`, the folder then holds files of both runs, so run it again to the end or use a new folder.

This needs a neo2p program with `--progress` (v0.9.6 or later; `neo2p.has_progress()` tells). With an older one `progress` raises `Neo2pError`, and interrupting ends the program at once: the results folder and its temporary files (the binned movie in the system's temporary folder) can then be left half made. `detect` and `extract` are always ended at once.

## Settings

A setting's name is its command-line option's with `_` for `-`: `--mc-block 64` is `mc_block=64`, `--data-bin` is `data_bin=True`. The options and their defaults are in the [main README](../README.md#command-line-neo2p). Give settings by name, or as a dict in the shape of `default_settings()`:

```python
s = neo2p.default_settings()
s["tau"] = 0.7
s["registration"]["mc"] = "rigid"
s["detection"]["detector"] = "suite2p"
res = neo2p.run("recording.tif", "out", s, threads=8)   # a setting given by name wins over the dict
```

- **Every value in `default_settings()` is `None`, meaning "not given".** The program then uses its own default, which can depend on the recording (`fs`), the preset and the detector (the classifier). Only settings that are not `None` are passed on, so `if s["tau"]:` or `s["tau"] * 2` on an untouched setting does not see the default; what a run really used is in `plane.ops`.
- The sections: the top level (`preset`, `tau`, `fs`, `diameter`, `auto`, `threads`), `io`, `preprocessing`, `registration`, `detection`, `extraction`, `classification`. A partial dict is fine (`{"detection": {"threshold": 0.5}}`).
- A name that is not a setting raises `KeyError` (with the nearest name), instead of being ignored.
- `preset` is applied first and the other settings on top of it. `denoise=False` and `cells=False` are passed as `--no-denoise` and `--no-cells`; `False` for the other on/off settings is the program's default.
- `detect_area` takes one polygon or a list of polygons (`[(x, y), ...]`, fractions of the image). `extract_raw=True`, `scan_bidirectional=True` and `noise_diagnostics=True` give the bare option; a value gives the option with that value.
- Options without a setting (the DeepCAD training's, experimental ones) go in `extra_args=["--option", "value"]`.
- `neo2p.run_args(settings, **names)` returns the options a call would pass, for checking.

### From suite2p's settings

```python
settings, skipped = neo2p.settings_from_suite2p(ops)            # suite2p 0.14's ops
settings, skipped = neo2p.settings_from_suite2p(settings, db)   # suite2p 1.x
```

This fills in what has the same meaning in neo2p (`tau`, `fs`, `diameter`, rigid / nonrigid and the block size, `threshold_scaling`, `spatial_scale`, the high-pass, `denoise`, `nbins`, the limit of ROIs, a classifier in neo2p's `.json`) and sets the detector to `suite2p`. `skipped` names what was set but is not taken over, with the reason (`maxregshift`, a `.npy` classifier, a neuropil coefficient other than 0.7, `nplanes`, ...): read it before running. neo2p's `max_iterations` is the limit of ROIs (suite2p 1.x's `max_ROIs`), not suite2p's count of iterations. There is no `run_s2p`: suite2p's `db` describes files in ways neo2p does not use.

## neoSoma CNN 1.0 Light

```python
result = neo2p.run("rec.tif", "cnn-out", fs=30, detector="neosoma-cnn", cnn_device="auto", keep_binned=True)
plane = result.planes[0]
print(plane.ops["cnn_backend"], plane.ops["cnn_model"])
rois_cpu = plane.detect(cnn_device="cpu")
```

The default neoSoma detector (`"neosoma"`) uses no CNN. Select `"neosoma-cnn"` to use neoSoma CNN 1.0 Light, which is embedded in the executable. The default `"auto"` tries an OpenCL GPU and repeats inference on CPU if necessary. `"cpu"` skips GPU discovery and `"gpu"` requires a working GPU. Check `plane.ops.get("cnn_fallback")` for the reason a run fell back to CPU.

The model uses about one second per bin by default and needs at least two bins. It ranks and selects somata within each plane. With the default classifier setting, the primary ROIs start as cells with unknown probability. `min_size` or an explicit compatible classifier can change those labels. `cnn_score` records the relative ranking score. It has fixed thresholds and does not support `optimize=True`.

By default, neoSoma and neoSoma CNN 1.0 Light search ±15% around their reference diameter. The reference is `diameter` for neoSoma and the training scale for neoSoma CNN 1.0 Light. Additional masks are mapped back to the original image. Pass `soma_multiscale=False` to search only at the reference scale. `plane.detect()` replays the saved choice and uses one scale for older runs.

To find the added rows, use `[i for i, r in enumerate(plane.stat) if r.get("soma_diameter_offset_pct")]`. Their offset (-15 or 15) denotes the search setting. After extraction they start with label 0, even if their review score is high. Keep `stat.json` when re-extracting. `stat.npy` lacks this field. The primary rows keep their original masks and neuropil.

By default, neoSoma and neoSoma CNN 1.0 Light refine near-circular masks with Magic wand (smoothness 0.25) before extraction. To keep the original masks, pass `soma_wand=False` for neoSoma or `cnn_wand=False` for neoSoma CNN 1.0 Light. `plane.detect()` follows the saved setting and leaves masks unrefined for runs made before this option was available.

To retain additional primary candidates from neoSoma CNN 1.0 Light and score them after extraction, set `classifier="builtin:neosoma-cnn"`. This classifier is off by default. The classifier combines `cnn_score`, mask shape and fluorescence traces. `plane.iscell[:, 1]` holds its relative score. Candidates below 0.30 remain available with a label of 0. For separate steps use `neo2p.detect(..., detector="neosoma-cnn", cnn_extra_candidates=True)`, then pass those ROIs or their `stat.json` to `neo2p.extract(..., classifier="builtin:neosoma-cnn")`.

## neoSoma CNN 1.0 Max

**Native execution** uses the weights built into the executable for the fixed 32-input, 64-channel, eight-block network. An external `.n2pm` file can replace them. `max_model="max-1.0n"` or `"max-1.1ribo-beta"` (experimental) chooses another built-in model, native only: see [Max 1.0N and Max 1.1ribo-beta](../docs/neosoma-max-models.md) for what has been measured and what has not. See [conversion, GUI and CLI instructions](../docs/neosoma-max.md). Calling the executable from Python requires neither PyTorch nor SciPy.

```python
import neo2p

result = neo2p.run("rec.tif", "max-out", fs=30, detector="neosoma-residual-cnn",
                   keep_binned=True)
again = result.planes[0].detect()
stat = neo2p.detect("seconds.npy", "max-detect", detector="neosoma-residual-cnn",
                    cnn_diagnostics=True)
for roi in stat:
    print(roi["residual_center"], roi["residual_score"])
```

`run()` builds one-second bins from the recording and runs the executable. `plane.detect()` reuses the saved bins and checks the SHA-256 of the weights that the run used. To use other weights, pass a converted file as `cnn_weights="models/external.n2pm"`, to standalone `detect()` together with `cnn_backend="native"`. With `plane.detect()` it overrides the saved path, for example after moving the file. CPU is the default. `cnn_device="gpu"` requires an OpenCL GPU for the encoder. `"auto"` records the reason for a failure and retries on CPU.

**PyTorch comparison** remains the default for standalone Max `detect()` with `cnn_weights` when you omit `cnn_backend`. It always needs `cnn_weights`, also with `cnn_backend="torch"`, because the built-in weights are in the executable. Install the extra with `pip install "./python[residual-cnn]"` and supply only a trusted state dict. CPU is the default. `cnn_device="cuda"` requires CUDA-enabled PyTorch and native bfloat16 support and fails if unavailable.

For cells much smaller than 12 px, as in coarse imaging, or much larger, pass their diameter with `cnn_match_diameter=True`, for example `neo2p.run(..., diameter=8, cnn_match_diameter=True)`. It is off by default and works with `run()`, `plane.detect()` and both backends of `detect()`. `cnn_match` in `ops.json` or `detect.json` records the factor. The PyTorch comparison holds the resampled bins as a whole and refuses more than 2 GiB of them. Use the native backend for longer recordings. See [Match the diameter](../docs/neosoma-max.md#match-the-diameter-coarse-imaging).

```python
stat = neo2p.detect("seconds.npy", "reference-out", detector="neosoma-residual-cnn",
                    cnn_weights="models/external.pt", threads=2)
```

Use a finite float32 array or `.npy` of one-second averages in time, row, column order, at least 32 × 96 × 96. The logarithmic features require a time average above −1 at every pixel. The standard grid uses eight views and a two-pixel stride. Each ROI has its predicted centre in full-image (row, column) coordinates, its centre probability and the usual `ypix`, `xpix`, `lam` for `neo2p.extract()`. The mask probabilities within each ROI are normalized to sum to one in `lam`. Keep the detection's `stat.json` to retain the residual fields. The `builtin:neosoma-cnn` trace classifier requires `cnn_score` from neoSoma CNN 1.0 Light.

`detect.json` records the model, weights SHA-256, crop, grid, thresholds and backend. With `out` and `cnn_diagnostics=True`, native detection saves the features and intermediate arrays as individual `.npy` files. PyTorch writes `features.npy`, `stages.npz` and `standard.npz`. Different arithmetic can move scores and boundary pixels.

## Single stages

```python
stat = neo2p.detect(binned, detector="neosoma", diameter=12)          # neo2p --detect; binned: bins x Ly x Lx
plane = neo2p.extract(stat, movie, fs=30, tau=1.0,                    # neo2p --extract
                      classifier="builtin:neosoma")
plane.F, plane.spks, plane.iscell
```

- `detect` takes an array or a float32 `.npy` (the binned movie `run(..., keep_binned=True)` keeps as `plane<k>/binned.npy`) and returns the ROIs as `plane.stat` has them. Its native options include `detector` (`neosoma`, `neosoma-cnn`, `neosoma-residual-cnn`, `suite2p`, `cellpose-sam`, `max-cellpose-sam` or `suite2p-cellpose-sam`, with `cellpose_image`, `cellpose_model` and `cellpose_download` as in `run`), `cnn_device`, `cnn_wand`, `cnn_match_diameter`, `cnn_extra_candidates`, `diameter`, `spatial_scale`, `threshold`, `max_iterations`, `soma_threshold`, `soma_tau_bins`, `soma_polarity`, `soma_wand`, `threads`, and `image=(Ly, Lx)`, `crop=(y0, x0)` for a movie cropped from a larger image.
- `extract` takes ROIs (from `detect`, a `Plane`, your own dicts with `ypix`, `xpix`, `lam`, or a `stat.json`) and a registered movie: an array, a `.npy` (int16 or float32) or a raw int16 file such as `plane<k>/data.bin` (`plane.movie()` maps it). An array is written to a temporary file first, so give a file for a large movie. Over a run's `data.bin` or `mov.npy` the ROIs near the frame's edge get another `Fneu` than the run's: see `plane.extract` below. `extract` writes `iscell` when a classifier or extra diameter candidates are present.
- An int16 array is written as int16 for `extract`; any other dtype as float32.
- Both keep their files when `out=FOLDER` is given; otherwise `extract` reads them at once (`plane.path` is `None`).

```python
spks = neo2p.deconvolve(plane.F, plane.Fneu, fs=30, tau=0.7)          # neo2p --deconvolve
```

- `deconvolve` makes `spks` from traces the way `run` and `extract` do (F - `neucoeff` × Fneu, less its maximin baseline, then OASIS), so another `tau` or neuropil coefficient can be tried without reading the movie again. With the run's own `fs` and `tau` it gives the run's `spks` exactly. Options: `neucoeff` (0.7), `win_baseline` (60 s), `sig_baseline` (10 frames), `threads`. A NaN frame stays NaN.

### Detecting ROIs again from saved bins

```python
plane = neo2p.run("recording.tif", "out", fs=30, tau=0.7, keep_binned=True).planes[0]
# For an existing run, use plane = neo2p.load("out").planes[0]
stat = plane.detect()                                   # repeat the run's detection
changed = plane.detect(soma_threshold=4.0)              # change just the threshold
traces = plane.extract(changed)                         # traces for the new ROIs
```

`neo2p.detect("out/plane0/binned.npy")` processes the whole movie with default settings. `plane.detect()` uses `binned.npy` and `ops.json` from the same run to repeat its crop for motion and margins, detector and settings, including neoSoma's decay time in bins. It returns ROI coordinates in the full image and leaves `plane.stat` and the files on disk unchanged.

Max uses the settings above and accepts `cnn_match_diameter` with `diameter`. The three other native detectors accept `diameter`, `max_iterations` and `threads`. neoSoma and neoSoma CNN 1.0 Light accept `soma_multiscale`. You can also change `soma_threshold`, `soma_tau_bins`, `soma_polarity` and `soma_wand` for neoSoma, `cnn_device`, `cnn_wand`, `cnn_match_diameter` and `cnn_extra_candidates` for neoSoma CNN 1.0 Light, or `threshold` and `spatial_scale` for Suite2p. Settings that the standalone `--detect` cannot reproduce, such as PCA denoising or a nonrectangular detection area, raise `ValueError`.

## Reading a recording

```python
with neo2p.open("recording.tif") as rec:               # neo2p --info: nothing is processed
    rec.shape, rec.fs, rec.um, rec.planes              # (T, H, W), frames / s, pixel size, the planes --run makes
    mov = rec.frames(t=slice(0, 1000))                 # neo2p --frames: int16, 1000 x H x W
    one = rec.frames(plane=1, t=250)                   # one frame of the second plane: H x W
    mov, there = rec.frames(valid=True)                # there[i] False: frame i never came (zeros in mov)
    big = rec.frames(out="frames.npy")                 # kept as a file and memory-mapped, for more than fits in memory
```

- `open` takes what `run` takes: a recording, a folder of recordings, or a list joined in time. One recording by itself may also be a Z stack (`rec.Z`, `frames(z=...)`) or a single image.
- `frames` gives **the values neo2p reads, not motion-corrected**: the recording's values as they are, except that one above 32767 comes as 32767 and a DCIMG's come halved (`rec.value_shift` is then 1). The value of no light is left in (`rec.ad_zero`). For motion-corrected frames see below.
- `rec.fs` and `rec.um` are `None` when the recording does not say (a plain TIFF).
- `frames(progress=...)` works as `run`'s; interrupting stops the read and leaves an earlier `out` file as it was.
- Each call starts the program and opens the recording again (about 0.03 s for a small TIFF): read a range at a time, not frame by frame in a loop.

### Motion-corrected frames of a finished run

```python
plane = neo2p.load("out").planes[0]
mov = plane.frames(t=slice(0, 1000))                   # neo2p --frames --from out: int16, 1000 x Ly x Lx
```

- `plane.frames` reads the recording again with what the run kept (its motion table and interpolation, its x binning, its scan correction and alignment). Nothing is measured and nothing is written beside the recording, so a part of a long recording comes quickly and the run need not have kept a movie.
- The values are less the AD zero and rounded as `mov.npy`'s are: for a run without filters on the extraction they are exactly `mov.npy`'s (`plane.movie()`). With such filters (`denoise_scope="extract"` or `"both"`), `mov.npy` is the filtered movie and these are not filtered.
- The recording is taken from where the run read it. If it has moved, give `recording=PATH` (a list for a session). Another recording than the run's is refused, and so is a copy while the run's own file is still in its place.
- `t`, `out`, `valid` and `progress` work as `rec.frames`'.

These need neo2p v0.9.6 or later (`neo2p.has_frames()` and `neo2p.has_replay()` tell).

### Traces over a finished run's frames

```python
plane = neo2p.load("out").planes[0]
again = plane.extract()                                # neo2p --extract --from out: the run's own F, Fneu, spks
mine = plane.extract(my_rois, tau=0.7)                 # other ROIs, another tau
```

- `plane.extract` takes ROIs (as `neo2p.extract`; the plane's own when none are given) and reads the frames again from the recording the way the run's extraction read them. For the run's own ROIs and settings it gives the run's `F`, `Fneu` and `spks` exactly. `fs` and `tau` are the run's unless given; the other extraction settings are the program's defaults, as a run's are.
- Use it rather than `neo2p.extract` over `data.bin` or `mov.npy` when the numbers are to agree with the run's. Those files hold a value at the pixels the motion correction brought in from outside the frame, and the run leaves such pixels out of the mean. Over a file, `F` is the same but `Fneu` (and so `spks`) differs for the ROIs whose neuropil reaches the frame's edge.
- `recording` and `out` work as `plane.frames`' and `neo2p.extract`'s. A run with a raw extraction or with filters on the signal is refused.
- It needs a program with `--extract --from` (`neo2p.has_extract_run()` tells).

### A ROI's correlation map

```python
plane = neo2p.load("out").planes[0]
m = plane.correlation_map(12)                          # neo2p --corr-map: ROI 12 of this plane
m.maps[plane.index]                                    # Ly x Lx: every pixel's r with the ROI's trace
m.frames, m.names, m.source
```

- This is the post-process window's `Correlation map`. The frames are read again from the recording as `plane.frames` reads them (at most 6000, evenly spread). The trace is the ROI's weighted mean of each frame: not the run's `F` (no neuropil is taken off). Each pixel's value is Pearson's r with that trace, and NaN where fewer than 10 frames had the pixel.
- `maps` has every plane of the recording, in its order, not only the planes the run made. `maps[plane.index]` is the ROI's own plane.
- When the recording is no longer where the run read it and `recording=` is not given, the run's `data.bin` is read instead. That takes a `data.bin` of the run for every plane from plane 0 on (`data_bin=True`, all the planes). A warning says why and `source` is `"data.bin"`. Those values are rounded to int16 and a pixel that was not observed counts as 0, so the map differs a little near the frame's edge.
- With `threads=1` the map is the same each time. Otherwise the program picks the number of threads (by the free memory too) and the last digits can differ.
- It needs a program with `--corr-map` (`neo2p.has_corr_map()` tells).

## Reading results

`stat` and `ops` are read from `stat.json` / `ops.json` when neo2p wrote them, and converted to what `np.load("stat.npy", allow_pickle=True)` gives (pixel lists as arrays, missing statistics as NaN). `stat.json` also has `soma_score`, `cnn_score` and `manual` when applicable, which `stat.npy` leaves out. `ops` from `ops.json` does not repeat the images `ops.npy` embeds (`meanImg`, `meanImgE`, `max_proj`, `Vcorr`): use the plane's attributes.

A folder suite2p made has only `stat.npy` / `ops.npy`, which are Python pickles and can run code when read: open only folders you trust, or pass `load(path, allow_pickle=False)` to refuse them. The same files are read when they are more than a minute newer than their `.json` (another program changed them).

`load(path, mmap=True)` maps the arrays instead of reading them. On Windows a mapped file (also `plane.movie()`) cannot be overwritten while the mapping is alive: `del` it before running into the same folder again.

## Post-processing: dF/F and the like

```python
post = neo2p.postprocess("out", signal="dff", scale="none")     # neo2p --post-run
post.traces                                  # rows x frames, float32
post.rows["plane"], post.rows["roi"]         # what each row is
post.settings                                # every setting used
```

- `postprocess` makes the table of neo2p's post-process window from a finished run's `F` / `Fneu` / `spks`: the signal chosen, smoothed, scaled and put in order. It is the program's own computation, so the numbers are the window's. The results are only read.
- Left alone, it gives the cells' dF/F with each trace z-scored. Give `scale="none"` for dF/F as it is.

| Setting | Values [default] |
|---|---|
| `signal` | `"f"`, `"fneu"`, `"corrected"` (F − neucoeff·Fneu), `"minus_baseline"`, `"dff"`, `"spikes"` [`dff`] |
| `baseline` | `"maximin"` (suite2p's), `"percentile"`, `"none"` [`maximin`]; `win_baseline_s`, `sig_baseline_frames`, `percentile`, `percentile_window_s` |
| `scale` | `"none"`, `"zscore"`, `"minmax"` [`zscore`] |
| `rois` | `"cells"`, `"not_cells"`, `"all"` [`cells`]; `plane_mean=True` for each plane's mean |
| `plane` | one plane's number [all the planes] |
| `smoothing` | `"none"`, `"mean"`, `"savgol"` over `smoothing_window_s` [`none`]; `median_frames`, `smoothing_median_frames` |
| `sort` | `"default"`, `"corr"`, `"rastermap"`, `"kmeans"`, `"coupling"` [`default`]; `mix_planes`, `clusters` |
| `neucoeff`, `offset`, `dff_floor_noise` | the neuropil coefficient [the run's], what F still holds at no light [0], dF/F's noise floor [3] |

- `post.rows` is a dict of columns (numpy arrays): `plane`, `plane_name`, `roi` (−1 for a plane's mean), `cell`, `n`, `cluster`, `dff_floor`, `type`, `coupling`. `pandas.DataFrame(post.rows)` makes a table of it.
- A frame that was not there is NaN in `post.traces`. The frames are those of the shortest plane in the results.
- `out=FOLDER` keeps `traces.npy`, `rows.csv` and `settings.json` (`csv=True`: `traces.csv` too).
- The table takes 16384 rows. With more ROIs chosen, `postprocess` raises an error rather than leave rows out: choose one plane at a time.

This needs neo2p v0.9.6 or later (`neo2p.has_post()` tells).

### Cluster map

```python
post = neo2p.postprocess("out")                        # the rows the window shows: dF/F, z-scored
c = neo2p.cluster_map(post.traces)                     # neo2p --cluster-map; or post.cluster_map()
c.labels, c.positions, c.clusters                      # one label and one position a row
image = post.roi_image(c.labels, neo2p.load("out").planes[0])   # Ly x Lx, NaN where there is no ROI
```

- `cluster_map` groups the rows of any traces (rows x frames) the way the post-process window's `Cluster map` groups the rows it shows. `method="kmeans"` numbers the clusters by size, the largest 0. `method="rastermap"` makes more clusters and puts them along one line so that neighbours are alike; it follows the idea of Rastermap and is not that algorithm. The same traces give the same clusters each time.
- `clusters=None` is the window's start: 6 for k-means, 30 for rastermap, fewer when there are fewer rows. A row with no finite value gets label -1.
- This is not `postprocess(sort="kmeans")` or `sort="rastermap"`. Those order the table's rows with another function of the program, and the clusters can differ.
- `post.roi_image(values, plane)` draws one value a row where that row's ROI is. It goes by each row's own plane and ROI number, so a sorted table or one holding only the cells colours the right ROIs. Colouring and saving the picture are left to you (`matplotlib.pyplot.imshow(image)`).
- It needs a program with `--cluster-map` (`neo2p.has_cluster_map()` tells).

## Earlier results: the detection history

```python
for h in neo2p.history("out"):                # the newest first
    print(h.created, h.mode, h.cells, h.settings["tau"])
earlier = neo2p.history("out")[1].load()      # what the run before the last found
earlier.planes[0].F
```

- neo2p keeps an entry in `OUTDIR/detection_history/` at the end of every run that detected: a copy of the result files (not the movies) and the run's settings. `history` lists them, and `h.load()` reads one as a `Result`. Nothing is copied or put back; the results folder is left as it is.
- An entry has `created` (UTC), `mode` (`"run"`, `"auto-optimize"`, `"before-restore"`), `program`, `settings`, `build`, `planes`, `rois`, `cells` and `complete`. An entry that is not `complete` holds its settings only and cannot be loaded.
- `h.settings` is in the form the neo2p window keeps settings in, not `run()`'s names.
- Running into one folder again and again adds an entry each time, which takes room. The folder can be cleared by hand or from the window. Putting an earlier entry back is the window's (Detection history).

## Not there yet

Changing the results (cell labels, removing ROIs), putting back an earlier entry of the history, presets, `--export` / `--align` / `--roi`.

## Tests

```
python -m unittest discover -s python/tests            # with NEO2P_EXE set, the tests against the program run too
```

The neoSoma CNN 1.0 Max tests generate their own inputs and weights. Set `NEO2P_EXE` for native tests. Set `NEO2P_TEST_OPENCL=1` to test the native encoder on a compatible GPU, or `NEO2P_TEST_NO_OPENCL=1` to test explicit GPU errors and automatic fallback in a build configured with `NEO2P_ENABLE_OPENCL=OFF`. Installing the `residual-cnn` extra also enables PyTorch tests. Its small CUDA test requires `NEO2P_TEST_CUDA=1` on a compatible GPU.

One test compares the options `python/neo2p/settings.py` knows with those `src/commands.cpp` parses: it fails when an option is added to the program and not here. Another compares the pages in `python/docs/` with the package (every setting and every public name is there, the examples name what exists) and runs `python/examples/tutorial.py`. `docs/api.md` is written by `python tools/python_api_reference.py`.
