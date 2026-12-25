# neo2p Python API reference

[日本語の一覧](api.ja.md) · [Package README](../README.md) · [Tutorial](tutorial.md) · [Settings](settings.md)

Every public name of the `neo2p` package with its signature and docstring, as `help(neo2p.run)` shows them.
This page is written by `tools/python_api_reference.py` from the code: change the docstring, not this file.

## Running

| Name | What it is |
|---|---|
| [`neo2p.run`](#neo2prun) | neo2p's pipeline on a recording (`neo2p --run`): motion correction, the summary images, cell detection, traces, deconvolution, classification. |
| [`neo2p.default_settings`](#neo2pdefault_settings) | The settings of a run, each None (not given: the program's own default is used). |
| [`neo2p.run_args`](#neo2prun_args) | --run's options for these settings: `settings` (default_settings()'s shape, whole or in part) and settings given by name (they win). |
| [`neo2p.settings_from_suite2p`](#neo2psettings_from_suite2p) | neo2p's settings from suite2p's: a 1.x `settings` dict (nested; with its `db`) or a 0.14 `ops` dict (flat). |

## Results

| Name | What it is |
|---|---|
| [`neo2p.load`](#neo2pload) | Opens a results folder: neo2p's OUTDIR, a suite2p folder, or one plane&lt;k&gt; folder. |
| [`neo2p.Result`](#neo2presult) | A results folder: `planes`, {plane index: Plane} in index order (planes[0] is plane0/), and the run's report. |
| [`neo2p.Plane`](#neo2pplane) | One plane&lt;k&gt; folder. |
| [`neo2p.CorrelationMap`](#neo2pcorrelationmap) | Plane.correlation_map()'s result. |
| [`neo2p.history`](#neo2phistory) | The entries of a results folder's history, the newest first (the window's Detection history). |
| [`neo2p.HistoryEntry`](#neo2phistoryentry) | One entry of a results folder's history: what a run found, kept when the run ended (history()). |

## Reading a recording

| Name | What it is |
|---|---|
| [`neo2p.open`](#neo2popen) | Opens a recording to read its description and frames (`neo2p --info`); neo2p.open(). |
| [`neo2p.Recording`](#neo2precording) | A recording, or several joined in time, as open() gives it. |

## Single stages

| Name | What it is |
|---|---|
| [`neo2p.detect`](#neo2pdetect) | Cell detection alone on a binned movie. |
| [`neo2p.extract`](#neo2pextract) | Traces, deconvolution and optional labels for given ROIs on a registered movie (`neo2p --extract`). |
| [`neo2p.deconvolve`](#neo2pdeconvolve) | Spikes from traces (`neo2p --deconvolve`), as run() and extract() make spks from theirs: F - neucoeff * Fneu, less its maximin baseline, then OASIS. |

## Post-processing

| Name | What it is |
|---|---|
| [`neo2p.postprocess`](#neo2ppostprocess) | The traces of a finished run as neo2p's post-process window shows and exports them (`neo2p --post-run`): each ROI's F / Fneu / spks made into the signal chosen, smoothed, scaled and put in order. |
| [`neo2p.PostTable`](#neo2pposttable) | What postprocess() made. |
| [`neo2p.cluster_map`](#neo2pcluster_map) | The rows of traces grouped by how alike they are, as the post-process window's Cluster map groups the rows it shows (`neo2p --cluster-map`). |
| [`neo2p.ClusterMap`](#neo2pclustermap) | cluster_map()'s result, one value a row of the traces given. |

## The program

| Name | What it is |
|---|---|
| [`neo2p.find_exe`](#neo2pfind_exe) | The neo2p program's path. |
| [`neo2p.exe_version`](#neo2pexe_version) | What `neo2p --version` prints, such as "neo2p v0.9.5 (2ab3246)". |
| [`neo2p.has_progress`](#neo2phas_progress) | Whether this neo2p program has --run's --progress: progress lines, and stopping cleanly when asked. |
| [`neo2p.has_frames`](#neo2phas_frames) | Whether this neo2p program has --info, --frames and --deconvolve: open() and deconvolve(). |
| [`neo2p.has_replay`](#neo2phas_replay) | Whether this neo2p program has --frames --from: Plane.frames(). |
| [`neo2p.has_extract_run`](#neo2phas_extract_run) | Whether this neo2p program has --extract --from: Plane.extract(). |
| [`neo2p.has_post`](#neo2phas_post) | Whether this neo2p program has --post-run: postprocess(). |
| [`neo2p.has_corr_map`](#neo2phas_corr_map) | Whether this neo2p program has --corr-map: Plane.correlation_map(). |
| [`neo2p.has_cluster_map`](#neo2phas_cluster_map) | Whether this neo2p program has --cluster-map: cluster_map(). |
| [`neo2p.Neo2pError`](#neo2pneo2perror) | neo2p could not be run, or ended with an error. |

### neo2p.run

`neo2p.run(path, out, settings=None, *, exe=None, verbose=False, progress=None, extra_args=(), **options)`

```text
neo2p's pipeline on a recording (`neo2p --run`): motion correction, the summary images, cell detection,
traces, deconvolution, classification. Returns the results (load(out)).

path: a recording (TIFF, ND2, DCIMG, the acquisition software's files), a folder of recordings, or a list of
    recordings joined in time into one session.
out: the results folder (plane<k>/ in it, run.txt).
settings: default_settings()'s dict, whole or in part; settings can also be given by name and then win:

    res = neo2p.run("rec.tif", "out", preset="jgcamp7f", tau=0.7, detector="suite2p")
    res.planes[0].F

The default detector is neoSoma ("neosoma"). For the bundled neoSoma CNN 1.0 Light, pass
detector="neosoma-cnn" and cnn_device="auto", "cpu" or "gpu". Both refine near-circular masks
before extraction by default. To keep the original masks, set soma_wand=False for neoSoma or
cnn_wand=False for neoSoma CNN 1.0 Light.
Both CNN detectors use the original pixels whatever the diameter, which then sets ROI
statistics only. The reference diameter is 12 px, the product default (a setting, not a measured size of
the training cells). For cells much smaller or larger than that, cnn_match_diameter=True resamples the
bins so that diameter (px) becomes 12 px (factor 12 / diameter, limited to 0.5-3, none within 5% of 1);
masks return to the original pixels and ops["cnn_match"] records the factor. Off by default, and at
the default diameter of 12 it changes nothing. Not with auto=True.
neoSoma and neoSoma CNN 1.0 Light search nearby soma diameters by default. Set soma_multiscale=False to
keep just the primary detection. Rows with soma_diameter_offset_pct (-15 or 15) start with label 0 even
at high probability.
For neoSoma CNN 1.0 Light, classifier="builtin:neosoma-cnn" widens the primary shortlist and
classifies it after extraction. Auto tries OpenCL and falls back to CPU. Each plane records
the device used in ops["cnn_backend"].
For neoSoma CNN 1.0 Max, set detector="neosoma-residual-cnn". It uses the built-in weights unless
cnn_weights is a converted .n2pm file. Set cnn_weights_sha256 to check the digest. CPU is the default.
max_model="max-1.0n" or "max-1.1ribo-beta" (experimental) chooses another model of this detector than
the default "max-1.0" (see detect()); ops["max_model"] records it.
cnn_device="gpu" requires an OpenCL GPU for the encoder. "auto" permits a reported CPU
fallback. Max needs at least 32 one-second bins and a detection crop of at least
96 by 96 pixels.
Cellpose-SAM: detector="cellpose-sam" (alone), "max-cellpose-sam" (neoSoma CNN 1.0 Max's ROIs, then the
masks of Cellpose-SAM that are not the same cells) or "suite2p-cellpose-sam" (Suite2p's ROIs, then those
masks). cellpose_image="mean", "enhanced" or "max" is the image it reads (the mean image, the enhanced
mean image, the maximum projection; default "mean"). The official model file (cpsam_v2, 1.23 GB) is
downloaded once into the user's folder; cellpose_download="no" forbids that and cellpose_model=FILE names
a copy on the PC. The download is not asked for: when it starts, it and its terms are printed, whatever
verbose is (the model is published as BSD-3-Clause, Segment Anything's code is Apache-2.0, and the authors
of Cellpose state that its models are trained on data licensed under CC-BY-NC: NOTICE.md). CPU only. With "max-cellpose-sam" Max takes its own options as it does alone
(max_model, cnn_weights, cnn_weights_sha256, cnn_device). docs/cellpose-sam.md.

exe: the neo2p program (find_exe). verbose: what it prints is shown as it comes. extra_args: options passed on
as they are, after the settings'. Raises Neo2pError with the program's message when the run fails.

progress: called as progress(stage, done, total) when a stage begins and, while its count moves, a few times a
    second (total 0: not known); True prints them. An exception it raises stops the run and comes out of
    run().
Interrupting (Ctrl-C, Jupyter's stop) stops the run as the window's Cancel does and waits for the program to
end, at most 30 s. What it had written stays: stopped in a folder that held an earlier run's results (written
in place unless data_bin=True), the folder holds files of both. A program without --progress (v0.9.5 and earlier) takes no `progress` and is ended at once
instead: the results folder and its temporary files can then be left half made.
```

### neo2p.default_settings

`neo2p.default_settings()`

```text
The settings of a run, each None (not given: the program's own default is used).

A nested dict as suite2p's default_settings(): the top level (preset, tau, fs, diameter, auto, threads) and the
sections io, preprocessing, registration, detection, extraction, classification. A setting's name is its
command-line option's with _ for - (README: the --run options, with their defaults):

    s = neo2p.default_settings()
    s["tau"] = 0.7
    s["detection"]["detector"] = "suite2p"
    s["registration"]["mc"] = "rigid"
```

### neo2p.run_args

`neo2p.run_args(settings=None, **options)`

```text
--run's options for these settings: `settings` (default_settings()'s shape, whole or in part) and settings
given by name (they win). Raises KeyError for a name that is not a setting.
```

### neo2p.settings_from_suite2p

`neo2p.settings_from_suite2p(ops, db=None)`

```text
neo2p's settings from suite2p's: a 1.x `settings` dict (nested; with its `db`) or a 0.14 `ops` dict (flat).

Returns (settings, skipped). settings: default_settings() with what has the same meaning in neo2p filled in -
tau, fs, diameter, the registration's nonrigid / block_size (or none), the detection's threshold_scaling,
spatial_scale, high-pass, denoise, the limit of ROIs, nbins, a classifier in neo2p's .json - and the detector set
to "suite2p". skipped: {name: why} for what was set but neo2p does not take over; check it. Everything else in
suite2p's settings (its file reading, batch sizes, ...) is neo2p's own and left alone.
```

### neo2p.load

`neo2p.load(path, mmap=False, allow_pickle=True)`

```text
Opens a results folder: neo2p's OUTDIR, a suite2p folder, or one plane<k> folder.

mmap: the arrays are mapped from the disk instead of read (np.load's mmap_mode="r").
allow_pickle: False refuses to read stat.npy / ops.npy (Python pickles, which can run code: suite2p's own
folders have nothing else, so only open those you trust). neo2p's folders are read from stat.json / ops.json.
```

### neo2p.Result

`class neo2p.Result(path, planes, output='')`

```text
A results folder: `planes`, {plane index: Plane} in index order (planes[0] is plane0/), and the run's report.
```

#### Result.history

`Result.history()`

```text
The earlier results this folder keeps, the newest first: neo2p.history(self).
```

#### Result.log

`Result.log` (property)

```text
run.txt: what was done, the timings, the warnings.
```

#### Result.postprocess

`Result.postprocess(**settings)`

```text
These results' traces as the post-process window makes them: neo2p.postprocess(self, **settings).
```

### neo2p.Plane

`class neo2p.Plane(path, index=None, mmap=False, allow_pickle=True)`

```text
One plane<k> folder. Every file is read when first asked for and kept.

F, Fneu, spks: ROIs x frames; iscell: ROIs x 2 (label, probability); stat: an array of dicts, one per ROI
(xpix, ypix, lam, ...); ops: the settings and what the run measured; the images: meanImg, meanImgE, maxImg,
minImg, stdImg (Ly x Lx), Vcorr, max_proj (the detection's crop).

path is None for results that were not kept (extract() without `out`): what was read is all there is.
```

#### Plane.F

`Plane.F` (property)

```text
F.npy
```

#### Plane.Fneu

`Plane.Fneu` (property)

```text
Fneu.npy
```

#### Plane.Vcorr

`Plane.Vcorr` (property)

```text
Vcorr.npy
```

#### Plane.cells

`Plane.cells` (property)

```text
The indices of the ROIs labelled cells (iscell[:, 0]).
```

#### Plane.correlation_map

`Plane.correlation_map(roi, *, recording=None, threads=None, progress=None, verbose=False, exe=None)`

```text
The correlation map of one ROI, as the post-process window's Correlation map makes it
(`neo2p --corr-map`): this plane's frames read again from the recording as frames() reads them, the ROI's
weighted mean of each (not the run's F: no neuropil taken off, no filter), and Pearson's r of every pixel
of every plane of the recording with it. Returns a CorrelationMap (maps, frames, names, source).

    m = plane.correlation_map(12)
    m.maps[plane.index]                  # the ROI's own plane, Ly x Lx

roi: the ROI's number in this plane (its index in stat).
recording: as frames'. When not given and the run's recording is no longer where the run read it (or cannot
    be opened), the run's data.bin is read instead, with a warning that says why: source says which. That
    takes a data.bin of the run for every plane from plane0 on (run(data_bin=True) with all the planes).
    With a recording given, that recording is read or the call fails.
threads: how many read at once (None: the program's choice, which also goes by the free memory - the sums
    are then added in another order, and the last digits can differ between calls; threads=1 gives the
    same map each time).
progress: a function called as progress(stage, done, total); True prints them.
```

#### Plane.detect

`Plane.detect(*, threads=None, exe=None, verbose=False, **options)`

```text
Detect ROIs again on the bins kept by run(..., keep_binned=True).

Returns fresh ROI dicts in full-image coordinates. Uses the run's crop and detector
settings, including neoSoma's decay in bins. The results on disk are left alone.
Override diameter or max_iterations, or the detector's own options (soma_threshold,
soma_tau_bins, soma_polarity and soma_wand for neoSoma, cnn_device, cnn_wand, cnn_match_diameter and cnn_extra_candidates
for neoSoma CNN 1.0 Light, cnn_device, cnn_weights and cnn_match_diameter for native neoSoma CNN 1.0 Max,
or threshold and spatial_scale for Suite2p). Max checks the saved model hash unless
you explicitly supply cnn_weights, and repeats the run's model (max_model, written by 0.9.7 and later
for Max 1.0N and Max 1.1ribo-beta).
neoSoma and neoSoma CNN 1.0 Light replay the saved contour and soma_multiscale settings.
Earlier runs use the primary scale only and use unrefined masks if they predate Magic wand.
Raises ValueError for settings the standalone detector cannot reproduce.
```

#### Plane.extract

`Plane.extract(stat=None, out=None, *, fs=None, tau=None, classifier=None, recording=None, threads=None, exe=None, verbose=False, extra_args=())`

```text
Traces, deconvolution and (with a classifier) labels for ROIs over this plane's frames, read again from the
recording as the run's own extraction read them (`neo2p --extract --from`). Returns a Plane, as
neo2p.extract() does.

For the run's own ROIs and settings these are the run's F, Fneu and spks. neo2p.extract() over the run's
data.bin or mov.npy gives the same F but another Fneu (and so spks) for the ROIs near the frame's edge: those
files hold a value at the pixels the motion correction brought in from outside the frame, which the run
leaves out of the mean.

stat: the ROIs, as neo2p.extract()'s; None for this plane's own.
out: a folder to keep the files in; when None they are read at once and not kept.
fs, tau: None for the run's own (ops). The other extraction settings are the program's defaults, as a run's
    are (--extract takes no others).
recording: as frames'. A run with a raw extraction or filters on the signal is refused.
```

#### Plane.f_corr

`Plane.f_corr(neucoeff=None)`

```text
F - neucoeff * Fneu, the neuropil-corrected trace (not dF/F). neucoeff: the run's when not given (0.7).
```

#### Plane.frames

`Plane.frames(t=None, *, recording=None, out=None, valid=False, progress=None, verbose=False, exe=None)`

```text
Motion-corrected frames of this plane as int16, n x Ly x Lx, read again from the recording
(`neo2p --frames --from`) - what movie() gives, without the run having kept a movie.

The recording is read with what the run kept: its motion table and interpolation, its x binning, its scan
correction and alignment. Nothing is measured, and nothing is written beside the recording. The values are
less the AD zero and rounded as mov.npy's are; for a run without filters on the extraction they are
mov.npy's own. (With such filters, --denoise-scope extract or both, mov.npy is the filtered movie and
these are not filtered.)

t: which frames - None for all, a slice going forward, or one frame's number (then Ly x Lx is returned).
recording: the run's recording when it is no longer where the run read it (a list: a session's, in order);
    another recording than the run's is refused.
out, valid, progress: as Recording.frames' - a .npy file to keep them in (memory-mapped), which frames are
    there, a function called as progress("Frames", done, total).
```

#### Plane.has

`Plane.has(name)`

```text
Whether this file (e.g. "iscell.npy") is among the results.
```

#### Plane.iscell

`Plane.iscell` (property)

```text
iscell.npy
```

#### Plane.maxImg

`Plane.maxImg` (property)

```text
maxImg.npy
```

#### Plane.max_proj

`Plane.max_proj` (property)

```text
max_proj.npy
```

#### Plane.meanImg

`Plane.meanImg` (property)

```text
meanImg.npy
```

#### Plane.meanImgE

`Plane.meanImgE` (property)

```text
meanImgE.npy
```

#### Plane.minImg

`Plane.minImg` (property)

```text
minImg.npy
```

#### Plane.movie

`Plane.movie()`

```text
The registered movie (frames x Ly x Lx) mapped from the disk: mov.npy (--movie) or data.bin (--data-bin).
Without either, frames() reads the same from the recording.

On Windows a mapped file cannot be written again while the mapping is alive: `del` it before another run
into the same folder. With both files there, the newer (v0.9.5 and earlier left an earlier run's mov.npy).
```

#### Plane.ops

`Plane.ops` (property)

```text
The settings and what the run measured, a dict.

Read from ops.json when neo2p wrote one: suite2p's keys without the images ops.npy repeats (meanImg, meanImgE,
max_proj, Vcorr: this object's attributes). Else from ops.npy, a pickle.
```

#### Plane.read_all

`Plane.read_all()`

```text
Reads every array there is, stat and ops now (for a folder about to be removed). Returns self.
```

#### Plane.spks

`Plane.spks` (property)

```text
spks.npy
```

#### Plane.stat

`Plane.stat` (property)

```text
The ROIs: an object array of dicts, as suite2p's stat.npy.

Read from stat.json when present (includes manual, soma_score, cnn_score and soma_diameter_offset_pct
where applicable), otherwise from stat.npy, a pickle.
```

#### Plane.stdImg

`Plane.stdImg` (property)

```text
stdImg.npy
```

### neo2p.CorrelationMap

`class neo2p.CorrelationMap(maps, frames, names, source)`

```text
Plane.correlation_map()'s result.

maps: float32, planes x Ly x Lx - Pearson's r of every pixel with the ROI's trace; NaN where fewer than 10 of the
    frames used had the pixel, or it did not vary. The planes are the recording's, in its order (not only those
    the run made): maps[plane.index] is the ROI's own plane.
frames: how many frames it is made of (at most 6000, evenly spread over the run).
names: the planes' names, one for each of maps.
source: "recording" (the run's frames read again from its recording) or "data.bin" (the run's own data.bin, when
    the recording is not there or cannot be opened: int16 values, and a pixel that was not observed counts as 0).
```

### neo2p.history

`neo2p.history(results)`

```text
The entries of a results folder's history, the newest first (the window's Detection history).

    for h in neo2p.history("out"):
        print(h.created, h.cells, h.settings["tau"])
    earlier = neo2p.history("out")[1].load()       # what the run before the last found
    earlier.planes[0].F

results: the run's folder, or the Result of run() / load(). An empty list when it has no history.

The program keeps an entry at the end of every run that detected (a copy of the result files, not the
movies), so running into one folder again and again takes room: OUTDIR/detection_history/ can be cleared by
hand, or from the window. Entries are only read here; putting one back is the window's.
```

### neo2p.HistoryEntry

`class neo2p.HistoryEntry(path, entry)`

```text
One entry of a results folder's history: what a run found, kept when the run ended (history()).

path: the entry's folder. entry: its run.json, all of it.
created: when it was kept (UTC). mode: "run", "auto-optimize", or "before-restore" (the results as they were
    before the window put an earlier entry back). program: "neo2p" (the command line) or "neo2p-view" (the window).
settings: the settings of that run, as the window keeps them. build: the program's version and commit.
planes: each plane's record (plane, detector, rois, cells, ops ...). rois, cells: their totals.
complete: False for an entry with its settings only, or one that was not written to the end: load() refuses it.
```

#### HistoryEntry.build

`HistoryEntry.build` (property)

```text
The program's version and commit.
```

#### HistoryEntry.cells

`HistoryEntry.cells` (property)

```text
How many ROIs labelled cells, all planes together.
```

#### HistoryEntry.complete

`HistoryEntry.complete` (property)

```text
Whether the entry holds its result files to the end: load() refuses one that does not.
```

#### HistoryEntry.created

`HistoryEntry.created` (property)

```text
When the entry was kept (a datetime in UTC), or None when the entry does not say.
```

#### HistoryEntry.detectors

`HistoryEntry.detectors` (property)

```text
The detectors the planes were made with, sorted.
```

#### HistoryEntry.load

`HistoryEntry.load(mmap=False)`

```text
The results of this entry as a Result, read from the entry's own files: nothing is copied or put back,
and the results folder is left as it is. An entry holds no movie (Plane.movie() and frames() are the
current results').
```

#### HistoryEntry.mode

`HistoryEntry.mode` (property)

```text
"run", "auto-optimize" or "before-restore".
```

#### HistoryEntry.planes

`HistoryEntry.planes` (property)

```text
Each plane's record: a list of dicts (plane, detector, rois, cells, ops ...).
```

#### HistoryEntry.program

`HistoryEntry.program` (property)

```text
"neo2p" (the command line) or "neo2p-view" (the window).
```

#### HistoryEntry.rois

`HistoryEntry.rois` (property)

```text
How many ROIs, all planes together.
```

#### HistoryEntry.settings

`HistoryEntry.settings` (property)

```text
The settings of that run, as the window keeps them (a dict).
```

### neo2p.open

`neo2p.open(path, *, planes_by_frame=None, depth=None, exe=None)`

```text
Opens a recording to read its description and frames (`neo2p --info`); neo2p.open().

    with neo2p.open("recording.tif") as rec:
        rec.shape, rec.fs, rec.planes
        first = rec.frames(t=slice(0, 1000))        # int16, 1000 x H x W

path: a recording (TIFF, ND2, DCIMG, the acquisition software's files), a folder of recordings, or a list of
    recordings joined in time - as run() takes it. One recording by itself may also be a Z stack or one image.
planes_by_frame: the planes its frames cycle through (run()'s planes_by_frame). depth: for a folder, how many
    folders down its recordings are looked for. exe: the neo2p program (find_exe).
```

### neo2p.Recording

`class neo2p.Recording(paths, options, info, exe=None)`

```text
A recording, or several joined in time, as open() gives it.

T, Z, H, W: frames, Z steps, lines, pixels a line. shape: (T, H, W), what frames() gives of one plane.
planes: the planes --run makes (dicts: plane, path, channel, delayed, name); frames() takes their index.
fs: frames / s, None when the recording does not say. um: a pixel's size {"y", "x"}, None when it does not say.
ad_zero: the value of no light (the first recording's; members has each one's), which frames() leaves in.
value_shift: the file's values come halved this many times (1 for a DCIMG, else 0).
members: the recordings in order (dicts: name, file, t0, frames, ad_zero). info: all of `neo2p --info`.
```

#### Recording.close

`Recording.close()`

```text
Ends the reading: frames() then raises. `with neo2p.open(...) as rec:` calls it.
```

#### Recording.frames

`Recording.frames(plane=0, t=None, z=0, *, out=None, valid=False, progress=None, verbose=False)`

```text
Frames of one plane as int16, n x H x W: the values neo2p reads, not motion-corrected.

The values are the recording's as they are (ad_zero is not taken off), except that one above 32767 comes as
32767 and a DCIMG's come halved (value_shift). For motion-corrected frames: a finished run's Plane.frames().

plane: the index in `planes`. z: the Z step (a Z stack).
t: which frames - None for all, a slice going forward (slice(0, 1000), slice(None, None, 10)), or one frame's
    number (then H x W is returned).
out: a .npy file to write them to and keep; the array returned is then that file, memory-mapped read-only
    (for more frames than fit in memory). Without it they are read into memory.
valid: True to also get which frames are there, `frames, there = rec.frames(..., valid=True)`: a frame the
    acquisition never got (a filled block) is zeros in `frames` and False in `there`.
progress: as run()'s - a function called as progress("Frames", done, total), or True to print.
```

### neo2p.detect

`neo2p.detect(binned, out=None, *, exe=None, verbose=False, extra_args=(), **options)`

```text
Cell detection alone on a binned movie. Returns the ROIs as Plane.stat has them.

binned: bins x Ly x Lx, an array or a float32 .npy file. This processes the whole input.
    Use plane.detect() to reuse a run's crop and detector settings.
out: a folder to keep the files in (stat.json, stat.npy, detect.json, run.txt); not kept when None.
For neoSoma CNN 1.0 Max, use detector="neosoma-residual-cnn" on finite float32 one-second
bins, at least 32 x 96 x 96, with each pixel's time average above -1. Both backends use the
standard eight views and default to CPU. Without cnn_weights the executable detects with its
built-in weights. To give it a converted .n2pm file in cnn_weights, set cnn_backend="native".
Optionally pass the SHA-256 of the weights as cnn_weights_sha256.
max_model chooses the model of this detector: "max-1.0" (default), "max-1.0n" (the same network, weights
trained with added noise; built-in weights only) or "max-1.1ribo-beta" (experimental: another network, which
chooses the magnification of its input itself, so cnn_match_diameter does not apply). The last two are
native only; an executable older than 0.9.7 refuses the option. detect.json has the model in max_model.
cnn_device="gpu" requires the OpenCL encoder and
"auto" permits CPU fallback. cnn_backend="torch", the default with cnn_weights, takes a trusted
state dict there and needs neo2p[residual-cnn]. Only that backend accepts cnn_device="cuda"
(CUDA-enabled PyTorch and native bfloat16 support required, no fallback). ROIs include
residual_center (row, column) and residual_score. With out, cnn_diagnostics=True also saves
input planes and intermediate arrays as .npy (native) or .npy and .npz (torch).
cnn_match_diameter=True with diameter (px) resamples the bins so that it becomes 12 px, in both
backends. The saved arrays are then on that grid, the ROIs on the original pixels, and
detect.json has the factor and the grid in cnn_match. The torch backend holds the resampled
bins as a whole and refuses more than 2 GiB of them; the native one does not hold them.

Other native options (neo2p --detect) include detector ("neosoma" for the default neoSoma,
    "neosoma-cnn" for the bundled neoSoma CNN 1.0 Light, "neosoma-residual-cnn" as above, or
    "suite2p", "cellpose-sam", "max-cellpose-sam", "suite2p-cellpose-sam" with cellpose_image,
    cellpose_model and cellpose_download as in run()), diameter, spatial_scale, threshold, max_iterations, cnn_device ("auto", "cpu"
    or "gpu" for either native CNN),
    cnn_wand (bool, default True), cnn_match_diameter (bool, default False, either CNN),
    cnn_extra_candidates (bool, prepare for trace classification),
    soma_multiscale (bool, search +/-15% soma diameter, default True for neoSoma and neoSoma CNN 1.0 Light),
    soma_threshold, soma_tau_bins, soma_polarity, soma_wand (bool, default True), threads,
    image=(Ly, Lx) and crop=(y0, x0) when the movie is a crop of a larger image.
```

### neo2p.extract

`neo2p.extract(stat, movie, out=None, *, fs, tau, image=None, classifier=None, valid=None, threads=None, exe=None, verbose=False, extra_args=())`

```text
Traces, deconvolution and optional labels for given ROIs on a registered movie (`neo2p --extract`).
Returns a Plane with F, Fneu, spks, stat, and iscell if a classifier or extra diameter candidates are present.
Keep stat.json to preserve soma_diameter_offset_pct and the candidates' initial label of 0.

stat: ROIs as detect() or Plane.stat give them (dicts with ypix, xpix, lam), a Plane, or a stat.json / stat.npy.
movie: frames x Ly x Lx, an array (written to a temporary file: give a file for a large one), a .npy file
    (int16 or float32) or a raw int16 file (suite2p's data.bin; its image=(Ly, Lx) is taken from an ops.json
    beside it when not given).
out: a folder to keep the files in; when None they are read at once and not kept (Plane.path is None).
fs, tau: the frame rate [Hz] and the indicator's decay time [s], for the deconvolution.
classifier: a classifier .json, "builtin:suite2p", "builtin:neosoma", or "builtin:neosoma-cnn".
    The latter two require scores in stat.json from neoSoma and neoSoma CNN 1.0 Light, respectively.
valid: a vector of frames x 0 / 1 (an array or a .npy), the frames to use.
```

### neo2p.deconvolve

`neo2p.deconvolve(F, Fneu, *, fs, tau, neucoeff=None, win_baseline=None, sig_baseline=None, threads=None, exe=None, verbose=False)`

```text
Spikes from traces (`neo2p --deconvolve`), as run() and extract() make spks from theirs: F - neucoeff * Fneu,
less its maximin baseline, then OASIS. Returns spks, the shape of F (float32).

    spks = neo2p.deconvolve(plane.F, plane.Fneu, fs=30, tau=0.7)     # another tau, without reading the movie again

F, Fneu: ROIs x frames (or one trace), of the same shape. A frame that is NaN (one that was not there) is put in
    from its neighbours for the computing and is NaN in spks.
fs: frames / s. tau: the indicator's decay time (s).
neucoeff: the neuropil coefficient (0.7). win_baseline (60 s), sig_baseline (10 frames): the maximin baseline's
    window and smoothing. threads: 0 or None, one per processor.
```

### neo2p.postprocess

`neo2p.postprocess(results, *, plane=None, rois=None, plane_mean=None, signal=None, neucoeff=None, offset=None, dff_floor_noise=None, median_frames=None, baseline=None, win_baseline_s=None, sig_baseline_frames=None, percentile=None, percentile_window_s=None, smoothing=None, smoothing_window_s=None, smoothing_median_frames=None, savgol_order=None, scale=None, sort=None, mix_planes=None, clusters=None, out=None, csv=False, exe=None, verbose=False)`

```text
The traces of a finished run as neo2p's post-process window shows and exports them (`neo2p --post-run`):
each ROI's F / Fneu / spks made into the signal chosen, smoothed, scaled and put in order. Returns a PostTable.

    post = neo2p.postprocess("out", signal="dff", scale="none")
    post.traces                      # rows x frames
    post.rows["plane"], post.rows["roi"], post.rows["cell"]

The results are only read. A setting left as None is the program's own default, given below in brackets.

results: the run's folder (the one holding plane0/ ...), or the Result of run() / load().
plane: one plane's number, as in Result.planes [all the planes].
rois: "cells", "not_cells" or "all" [cells]. plane_mean: True for each plane's mean of them instead of the ROIs.
signal: "f", "fneu", "corrected" (F - neucoeff Fneu), "minus_baseline" (that less its baseline F0), "dff"
    (that over F0) or "spikes" [dff].
neucoeff: the neuropil coefficient [the run's]. offset: what F and Fneu still hold at no light, taken off both [0].
dff_floor_noise: dF/F's denominator is never less than this many times the ROI's noise [3]; 0: no floor.
median_frames: a centred median over this many frames before the baseline, against single frames that jump [none].
baseline: "maximin" (suite2p's), "percentile" or "none" [maximin]. win_baseline_s, sig_baseline_frames: the
    maximin's window (s) and smoothing (frames) [the run's]. percentile [20], percentile_window_s [60; 0: the
    whole trace]: the running percentile's.
smoothing: "none", "mean" or "savgol" (Savitzky-Golay, savgol_order [3]) over smoothing_window_s [none];
    smoothing_median_frames: a centred median just before it [none].
scale: "none", "zscore" or "minmax", each trace on its own, last [zscore].
sort: "default" (plane, ROI number), "corr" (with the plane's mean trace), "rastermap", "kmeans" or "coupling"
    [default]. mix_planes: True to order all the planes' rows together. clusters: how many, for kmeans and
    rastermap [by the number of ROIs].
out: a folder to keep traces.npy, rows.csv and settings.json in; `traces` is then that file, memory-mapped
    read-only. csv: True for traces.csv there too. Without out nothing is kept.

The frames are those of the shortest plane in the results, also when one plane is chosen. The table takes 16384
rows: with more chosen this raises Neo2pError, and one plane at a time is the way.
```

### neo2p.PostTable

`class neo2p.PostTable(traces, rows, settings, path=None, results=None)`

```text
What postprocess() made.

traces: rows x frames, float32. A frame that was not there is NaN.
rows: what each row is, a dict of columns (numpy arrays, one value a row):
    plane (the plane's number), plane_name, roi (the ROI's number in its plane; -1: the plane's mean), cell,
    n (the ROIs in it: 1, or a mean's count), cluster (sort="kmeans"; else -1), dff_floor (its ROIs whose dF/F was
    divided by the noise floor), type (the ROI's, from the curation), coupling (its population coupling; NaN
    where there is none). `pandas.DataFrame(table.rows)` makes a table of them.
settings: the settings used, every one (the program's settings.json): also fs, frames, the planes, and events_s.
path: the folder holding traces.npy, rows.csv and settings.json when out= was given, else None.
results: the results folder the table is of (postprocess() sets it); None for a table put together by hand.
```

#### PostTable.cluster_map

`PostTable.cluster_map(*, method='kmeans', clusters=None, exe=None, verbose=False)`

```text
cluster_map() of this table's traces: one label and one position a row.
```

#### PostTable.fs

`PostTable.fs` (property)

```text
Frames / s of the traces (the settings' fs).
```

#### PostTable.roi_image

`PostTable.roi_image(values, plane)`

```text
One value a row of this table, drawn where the rows' ROIs are in a plane: Ly x Lx, float32, NaN where
there is no ROI drawn. For a cluster map's labels or positions, or any number a row (a response, a
correlation).

    image = post.roi_image(c.labels, neo2p.load("out").planes[0])

values: as many as the table has rows, in its order.
plane: a Plane of the results the table is of (a plane of another folder is refused: its ROIs are others,
    the same numbers or not). Only the table's rows of that plane are drawn, each by its own ROI number -
    so a table that was sorted, or holds some of the ROIs, still colours the right ones.
Not drawn: a plane's mean (it has no ROI), a row whose value is NaN, and - when the values are whole numbers,
as labels are - a row whose value is below 0 (left out of the clusters). Where ROIs overlap, a pixel takes
the value of the ROI that weighs it most (lam).
```

#### PostTable.time

`PostTable.time` (property)

```text
Each frame's time (s): frame / fs, the first 0.
```

### neo2p.cluster_map

`neo2p.cluster_map(traces, *, method='kmeans', clusters=None, exe=None, verbose=False)`

```text
The rows of traces grouped by how alike they are, as the post-process window's Cluster map groups the rows it
shows (`neo2p --cluster-map`). Returns a ClusterMap (labels, positions, clusters, dims).

    post = neo2p.postprocess("out")                      # dF/F, z-scored: what the window shows
    c = neo2p.cluster_map(post.traces)                   # or post.cluster_map()
    image = post.roi_image(c.labels, neo2p.load("out").planes[0])

Each row is z-scored over at most 1000 time bins and put in its principal components (at most 32); then
method "kmeans": k-means (the best of 5 starts, a fixed seed);
method "rastermap": k-means into more clusters, which are then put along one line so that neighbours are alike.
    This follows the idea of Rastermap (Stringer et al.) and is not that algorithm.
The same traces give the same clusters each time.

traces: rows x frames (a PostTable's traces, a Plane's F or spks, your own). NaN is ignored.
clusters: how many, 2 .. rows. None: the window's start - 6 (kmeans) or 30 (rastermap), fewer when there are
    fewer rows with a finite value.

This is not postprocess()'s own grouping, which is another function of the program:

    postprocess(sort="kmeans")     orders the table's rows; its rows["cluster"]; clusters=None goes by the ROIs
    postprocess(sort="rastermap")  orders the rows; gives no labels
    cluster_map(traces)            leaves the rows as they are; labels and positions; the window's Cluster map

The two can give different clusters for the same rows.
```

### neo2p.ClusterMap

`class neo2p.ClusterMap(labels, positions, clusters, dims)`

```text
cluster_map()'s result, one value a row of the traces given.

labels: int32 - the row's cluster, 0 .. clusters - 1; -1 for a row with no finite value (left out). k-means: the
    clusters numbered by size, the largest 0. rastermap: by their place on the line.
positions: float32 - the cluster's place from 0 to 1 (label / (clusters - 1)), the value the window colours by;
    NaN for a row left out.
clusters: how many clusters. dims: the principal components the rows were grouped in.
```

### neo2p.find_exe

`neo2p.find_exe(exe=None)`

```text
The neo2p program's path.

Looked for in this order: `exe`, the environment variable NEO2P_EXE, the package's own bin folder, PATH.
```

### neo2p.exe_version

`neo2p.exe_version(exe=None)`

```text
What `neo2p --version` prints, such as "neo2p v0.9.5 (2ab3246)".
```

### neo2p.has_progress

`neo2p.has_progress(exe=None)`

```text
Whether this neo2p program has --run's --progress: progress lines, and stopping cleanly when asked.
```

### neo2p.has_frames

`neo2p.has_frames(exe=None)`

```text
Whether this neo2p program has --info, --frames and --deconvolve: open() and deconvolve().
```

### neo2p.has_replay

`neo2p.has_replay(exe=None)`

```text
Whether this neo2p program has --frames --from: Plane.frames().
```

### neo2p.has_extract_run

`neo2p.has_extract_run(exe=None)`

```text
Whether this neo2p program has --extract --from: Plane.extract().
```

### neo2p.has_post

`neo2p.has_post(exe=None)`

```text
Whether this neo2p program has --post-run: postprocess().
```

### neo2p.has_corr_map

`neo2p.has_corr_map(exe=None)`

```text
Whether this neo2p program has --corr-map: Plane.correlation_map().
```

### neo2p.has_cluster_map

`neo2p.has_cluster_map(exe=None)`

```text
Whether this neo2p program has --cluster-map: cluster_map().
```

### neo2p.Neo2pError

`class neo2p.Neo2pError`

```text
neo2p could not be run, or ended with an error.

returncode: the program's exit code (None when it was not run); output: what it printed; log: the end of its
run.txt, when there is one.
```
