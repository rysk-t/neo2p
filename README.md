<h1 align="center"><img src="res/neo2p-banner.png" alt="neo2p" width="400"></h1>

[日本語](README.ja.md)

neo2p is an offline C++ processing tool for two-photon calcium imaging: motion correction, summary images, cell detection, fluorescence trace extraction, spike deconvolution, and cell classification. It ships as a GUI (`neo2p-view`) and a CLI (`neo2p`) and writes results in suite2p format.

Developed in our lab for two-photon microscopy analysis; **not** affiliated with the suite2p authors. Provided as is, without warranty (GPL-3.0, [LICENSE](LICENSE)). Use it at your own risk.

## Features

- **Standalone executables, no installation.** `neo2p-view` (GUI) and `neo2p` (CLI) run directly after unzipping on Windows and macOS 14+. No Python, runtime, administrator rights, or CUDA GPU required.
- **No intermediate files.** Raw recordings are read directly without conversion, and motion-corrected movies are written only if requested. Detection uses a temporary binned movie that is deleted automatically when done, leaving only results and a small motion-shift table on disk.
- **Fast.** On the CPU alone, neo2p corrects the motion of a 512 × 512 × 18,000-frame public recording (9.6 GB) in 12.0 s, where suite2p 1.1.0 takes 82.4 s on an RTX 3090 GPU and 255.4 s on the CPU; for a 2048 × 2048 × 5,000-frame recording (42 GB), 51.7 s against 366.9 s and 1,305.6 s (Windows, Intel Core i9-10980XE, 18 cores; see [docs/benchmark.md](docs/benchmark.md)). Includes Suite2p, LCCD, Hybrid, and NeoSoma detectors, plus `Auto-optimize`.
- **ROI curation.** Label cells, assign custom tags, rank ROIs with `NeoProb` (no classifier file needed), or train a classifier from your labels.
- **Advanced curation GUI.** In the `Multi-D feature view`, plot ROIs via PCA, UMAP, LDA, or any two features, inspect traces side by side, and batch-label box or polygon selections. Alongside suite2p metrics, `MeanImg` and 21 extra structural/temporal features (`Show advanced features`; e.g., `CoreShell`, `AngularSupport`, `TauMatchZ`) support sorting and histogram-range selection. Select ROIs on the image one by one, by rectangle, or by polygon (`Single` / `Rect` / `Polygon`), outline new cells with `Magic wand`, and inspect or restore runs from history. For a result of two or more planes, choose `All planes` in the plane list above the image to tile every plane side by side. The ROI table (with a `Plane` column), the histogram and the `Multi-D feature view` (colored by plane) then hold the ROIs of every plane, and one selection is shared by the table, the plots and the tiles, over several planes if you like. Each edit is saved in the `plane<k>` folder of the ROI's own plane, and the `Apply` buttons for score thresholds name the number of planes they change. Zoom and pan move all tiles together; double-click a tile's heading to show that plane alone.
- **Joined recordings and NAS cache.** Open consecutive recordings as one session (`Open joined`), or cache network-share recordings once onto a local SSD.
- **Export.** Save corrected or filtered movies and projections to ImageJ TIFF (with µm scale) or AVI, and export `Post-process` traces, correlation maps, and figures to PNG, NPY, or CSV.
- **suite2p-compatible outputs.** `F.npy`, `Fneu.npy`, `spks.npy`, `iscell.npy`, `stat.npy`, and `ops.npy` match suite2p names, shapes, and keys, and load directly in the suite2p GUI or existing scripts.
- **Opens suite2p projects.** Drop a `suite2p` folder (or a `plane<k>` folder, or its `stat.npy`) on `neo2p-view`, or run `neo2p-view --extract PATH`, to curate what suite2p itself made (0.14 and 1.x): labels, removing, restoring and adding ROIs, and re-deconvolution are written back into the folder in suite2p's formats, so suite2p opens it again. suite2p's first files are kept in `plane<k>/suite2p_original/`; `ops.npy` is never changed. An added ROI's traces are read from suite2p's registered `data.bin` (without it, labels and removal only). `combined/` and `Fall.mat` are not updated.

<img width="3840" height="2100" alt="image" src="https://github.com/user-attachments/assets/76028b0c-30fb-4e58-a650-dd43ffc0b025" />

<sub>Data from Ikumi Oomoto (Murayama laboratory), "Single-cell calcium imaging dataset of large-scale neuronal activity across wakefulness, sleep, and anesthesia", RIKEN CBS Data Sharing Platform, <https://neurodata.riken.jp/detail/e85c5534-e735-42fc-b6ed-7144331486e9/>, CC BY 4.0; the paper: [doi:10.1016/j.celrep.2025.116902](https://doi.org/10.1016/j.celrep.2025.116902).</sub>

## Download

Download the archive for your OS from [Releases](https://github.com/rysk-t/neo2p/releases) and unzip it.

- **Windows (64-bit)**: `neo2p-<version>-windows-x64.zip`. If SmartScreen warns "Windows protected your PC", click **More info → Run anyway**.
- **macOS (14+, Apple silicon & Intel)**: `neo2p-<version>-macos.zip`. Signed with an Apple Developer ID and notarized by Apple (v0.9.7 and later), so it opens like any downloaded app.

On x86-64, an **AVX2- and FMA-capable CPU** is required (Intel Haswell / 2013+ or AMD Excavator / Ryzen+; some low-end Pentium, Celeron, and Atom CPUs lack these instructions). Apple silicon has no extra CPU requirement.

The Windows binaries are not signed with a publisher certificate, so Windows prompts once on first run. The macOS binaries are signed with an Apple Developer ID and notarized. To compile yourself, see [Build from source](#build-from-source).

## Quick start

The first time only, get past the OS security check (the Windows binaries carry no publisher signature; the macOS ones are signed and notarized):

- **Windows**: before unzipping, right-click the zip → **Properties** → tick **Unblock** → **OK**, then unzip; no prompt appears. If you unzipped first and see "Windows protected your PC", click **More info → Run anyway**.
- **macOS**: open `neo2p-view.app` and click **Open** when macOS asks whether to open an app downloaded from the internet. The command-line `neo2p` is notarized too; macOS checks it online the first time it runs. (Releases before v0.9.7 were not notarized: allow them in **System Settings → Privacy & Security → Open Anyway**, or run `xattr -dr com.apple.quarantine <unzipped folder>` in Terminal.)

1. Launch `neo2p-view.exe` (or `neo2p-view.app`) and open a recording from the start screen (`Open`, `Open folder...`, recent list, or drag and drop).
2. Inspect the data: scrub or `Play` through time, switch `Proj` (mean / SD / max), and adjust `Display` contrast and colours.
3. Click `Pre-processing` → `Compute` to measure motion, or `Load saved` to view shifts already measured in `Signal Extraction`.
4. Open `Signal Extraction`, verify frame rate and decay time (`tau`) — or use **Quick config...** / a preset — and click `Run` (or `Auto-optimize and re-run`).
5. Curate the detected ROIs alongside their traces. Results are saved in suite2p format under `neo2p/plane<k>/` beside the recording.

To reuse the main viewer's shifts without measuring again, choose `Registration` → `Viewer cache` in `Signal Extraction`. The recording order, plane split and scan correction must match, and the table must cover the selected planes. To match a different scan correction, use `Scan phase` → `Load` in the viewer to open the run's `scan_calibration.json`, check `Apply scan correction`, then click `Load saved`. For joined recordings the main viewer supports sharing shifts in raw coordinates only.

`Auto` measures if no suitable table is available. `Measure` always recomputes. During measurement the progress bar and log show reference preparation, then the completed count and percentage.

Workflow helpers in `Signal Extraction`:

- In **Quick config...**, select the recordings to join (**Select all** for all of them). For recordings with several channels, **Each channel as a plane** detects and extracts every channel as its own plane; off, only the first channel (and its delayed copy) is used. It starts on for ScanImage recordings whose saved channels are one input split by time after the laser pulse (temporal multiplexing). Motion correction does not depend on it. Set the diameter on the maximum or mean projection: with **Ellipse**, drag from a cell's center to its edge to draw the circle, or click to place it and adjust the slider; with **Magic wand**, click a cell to find its contour and take the largest circle inside it. You can still adjust the diameter with the slider. Then choose an indicator timescale, frame rate, target structure and detector. Targets include soma, dendrite, axon boutons and 1p. The 1p option adjusts detection only. For soma with either neoSoma CNN, a line under **Match CNN input to diameter (coarse imaging)** suggests trying that option for diameters of 4–8 px and, once it is on, shows the factor. The range is a practical guide from a test on one coarse recording, not a guarantee of accuracy, and the option is never switched on for you. Review the changes and click **Use this configuration** to apply them. You can leave **Preset name** blank. To save the proposal separately, enter a name and click **Save as preset...**. Saving leaves the current settings untouched. Neither action starts extraction. Before `Run` starts, the program checks each recording's scan direction and calibrates the correction. The line under `Run` shows what it is waiting for.
  - For `normal (soma)`, switching to neoSoma selects its classifier. Adjusting the ROI diameter with the same detector preserves the current classifier, including Off. Choose **neoSoma CNN 1.0 Light** for learned soma masks and optional GPU inference.
- **Define area** (between Registration and Detection): `Draw area...` opens the image (the current result's mean/max image, or a 100-frame mean) to draw polygons or rectangles on. ROIs are then looked for only inside them, from the start of the detection; margins given by hand in Detection are shown on the same image. No area: the whole image.
- **Presets (`Save preset...`)**: Store Main / Registration / Detection / Extraction / Deconvolution / Classification settings in `~/.neo2p/presets/<name>.json` (omitting frame rate, output path, and recording-specific files; geometry is saved in µm when pixel size is known). Right-click a custom preset button to overwrite or delete it.
- **Run history**: Every completed run saves its settings and lightweight results (excluding large movies such as `data.bin`, `binned.npy`, `mov.npy`) to `detection_history/<UTC>/`. Pick an entry from the top-left drop-down to inspect read-only, copy settings to **New run** (**Use these settings**), or restore it (**Restore this result**, automatically backing up the current state as `before-restore`).
- **Movie** in Signal Extraction plays the registered, unfiltered frames under the ROI outlines. Click either trace or drag the frame slider to seek. Playback continues at the same speed from the selected frame. A paused movie stays paused. Dragging a trace pans the plot. Use the sliders to set playback speed (1–240 fps) and `Average` (1–16 frames). `Auto` restores the saved frame rate up to 30 fps. Averaging uses the current and preceding frames, skips missing samples, and affects only the display. If the recording is offline, Movie and the correlation map can use an unfiltered `data.bin` with a matching `data.bin.run.json`. Keep these files together. Older results without verifiable motion settings or movie provenance may need the original recording or a new run. An imported Suite2p project reads its own `data.bin` directly.

## Supported data formats

- **TIFF** (16-bit, uncompressed or PackBits): ScanImage, ImageJ hyperstacks (including big-endian and >4 GB single-IFD files), and multi-page TIFFs. ScanImage files with the offset subtracted (signed int16) open directly: their values, below 0 too, are shown with 16384 added (0 V at 16384), and values beyond −16384 to 16383 are clamped. Fast-Z slices become separate paths, whether evenly spaced or set one by one, with flyback frames left out. A file that starts within a volume (a recording split into files) is read from its next whole volume. A recording of several slices is not opened, with the reason given, when the file shows that its frames cannot be assigned to slices (a fast-Z recording with only some frames saved, frames averaged when saved); a file cut short, or with frames missing, says so. A stage Z stack whose frame numbers do not go on, and files whose frame numbers do not tell the slices (none, all the same, or starting again in each file of whole volumes), are read in the pages' order, with a note that the slices could not be checked. Headers written in JSON are read too. Where earlier versions took the wrong number of slices, the new results and cache go to their own folders, `neo2p_slices_<n>/` and `_cached/slices_<n>/`; run such a recording again. Other programs' signed TIFFs are not read.
- **Nikon ND2** (uncompressed).
- **Hamamatsu DCIMG** (single-channel time series; camera counts halved).
- **Raw `.dat` + `Config_*.txt`** (split files, multi-path, multi-channel, and time-multiplexed channels).
- **Interleaved multi-plane time series**: split recordings cycling through N focal planes via `Planes by frame` (GUI) or `--planes-by-frame N` (CLI).

## GUI: `neo2p-view`

Available on Windows (`neo2p-view.exe`) and macOS 14+ (`neo2p-view.app`). Also launchable from a terminal as `neo2p-view [PATH]` (`.dat`, `Config_*.txt`, `.tif`, `.nd2`, `.dcimg`, or folder). From 0.9.7.post1, `pip install neo2p` also installs it, with the command `neo2p-view`.

Since v0.9.7 the tooltips are short; the fuller explanations are in [details behind the tooltips](docs/gui-tooltips.md).

- **Start screen & local cache**: Browse recent recordings with thumbnails, list a folder (`Open folder...`), join consecutive sessions (`Open joined`, or `neo2p-view A B ...`), or copy network recordings to a local SSD cache (`Copy to local cache`, `~/.neo2p/local_cache.json`).
- **Viewing & preprocessing**: Multi-plane side-by-side display, time/Z playback, mean/SD/max projections, editable pixel scale (`µm/px`), display ranges/LUTs, motion correction, cross-day alignment with reference overlay, manual ROIs, tile stitching, 3D Z-stack view, and TIFF/AVI export.
- **`Signal Extraction`**: Suite2p / LCCD / NeoSoma / Cellpose-SAM detectors, `tau` and cell-size estimation from selected ROIs, `Auto-optimize and re-run`, curation (Cell / Not a cell, custom tags, hand-drawn & `Magic wand` ROIs, `NeoProb`, `Make classifier from this run`), and `Multi-D feature view` (PCA, UMAP, LDA, or 2D scatter with box/polygon batch labelling: `G` cell, `B` not a cell, `X` junk).
- **`Post-process`**: Multi-plane traces (ΔF/F, smoothing, Rastermap ordering, recording/event markers), correlation maps, and PNG / NPY / CSV export.

Use the selector at the top left of `Post-process` to switch between `Current result` and saved runs. Opening the window from the same viewer follows the selection in `Signal Extraction` for that recording. You can also open a snapshot directly with `neo2p-view --post <output>/detection_history/<run>`. Settings-only entries have no traces. If you changed processing settings, export them first or cancel the switch to keep them.

Current results export under `<output>/post/`. Saved runs export under `<output>/post/<run>/`, leaving snapshots unchanged. When partial reruns have left several runs in one folder, choose a run to process its planes together. Each group has its own `plane<N>/` export folder.

The GUI runs the same pipeline as `neo2p` and shares `_cached/` (motion, alignment, pixel scale) and `neo2p/` (extraction outputs) beside the recording. Window state is saved automatically in `~/.neo2p`. Click **EN / JP** in the header to switch tooltips and the Post-process run selection controls between English and Japanese.

<details>
<summary>Configuration files (~/.neo2p/) and headless GUI options</summary>

User-wide settings live in `~/.neo2p/` (`%USERPROFILE%\.neo2p\` on Windows). All files and keys are optional.

- **`~/.neo2p/neo2p-view.json`** — GUI theme, tooltip language, and Display colour sets (comments allowed; **EN / JP** updates `"language"` while preserving other keys):

  ```json
  {
    "theme": "slate",
    "language": "en",
    "lut": 0,
    "luts": [
      { "name": "Ch0 magenta / Ch1 green", "channels": ["magenta", "green", "red", "cyan"] }
    ]
  }
  ```

  - `theme`: `"slate"` (default), `"grey_red"`, `"light"`, `"classic"`, or `"night"`.
  - `language`: `"en"` (default) or `"ja"` for hover tooltips.
  - `lut`: 0-based index of the startup colour set.
  - `luts`: custom colour sets; each entry in `channels` accepts `"grey"`, `"green"`, `"magenta"`, `"red"`, `"blue"`, `"cyan"`, `"yellow"`, `"#RRGGBB"`, or a colormap (`"hot"`, `"viridis"`, `"turbo"`, `"jet"`). The four single-colormap presets are appended automatically.

- **`~/.neo2p/local_cache.json`** — local SSD cache for NAS recordings (also configurable via `Local cache folder...` in the GUI):

  ```json
  {
    "dir": "D:/neo2p_cache",
    "max_gb": 200
  }
  ```

  - `dir`: local folder path (empty disables caching; on Windows use `/` or `\\`).
  - `max_gb`: total cache limit in GB (`0` = unlimited); oldest unused copies are evicted automatically.
  - Temporary run files (binned detection movie, filter/Auto-optimize scratch) use `<dir>/_temp` when `dir` is set, otherwise the system TEMP folder, and are deleted after each run without counting toward `max_gb`.

- **`~/.neo2p/neo2p-view_cell_types.json`** — shared custom ROI tags (also editable in `Signal Extraction`):

  ```json
  ["Pyramidal", "Interneuron", "Astrocyte"]
  ```

- **Automatic files in `~/.neo2p/`**: `neo2p_classifier.json` (auto-loaded by `neo2p` and `neo2p-view`), `neo2p-view_state.json`, `neo2p-view_recent.json`, `thumbs/`, and daily logs (`neo2p-view_YYYYMMDD.txt`).
- **Headless GUI modes**: `neo2p-view ... --screenshot OUT.png [SECONDS]` captures the window and exits; `--post-run` and `--curate` run post-process exports and curation without opening a window.

</details>

## Command line: `neo2p`

Run the full pipeline for batch processing or scripting:

```
neo2p --run PATH OUTDIR [options]
```

Each plane (path × channel) is written to `OUTDIR/plane<k>/`.

### neoSoma (beta)

The [Neurofinder benchmark](docs/benchmark.md#cell-detection-under-added-pmt-noise-v095) compares neoSoma in **Both** and **Auto** modes with Suite2p and CaImAn. Across the eight original recordings, Both matched 51 more annotated cells than Auto and returned 210 more unmatched masks. Mean mask F1 was **0.3576** for Both and **0.3612** for Auto. Both modes used the same evaluation classifier trained on five recordings from other sites. The app’s classifier was trained on all 13 recordings.

**Signal Extraction → Detection** and **Quick config** default to **neoSoma (beta)** for new runs. Set **diameter** to the outer soma diameter in pixels. Start with **neoSoma threshold** at `3.5`. Higher thresholds favor stronger candidates. **Soma polarity** is **Both** by default: it searches for bright somata and coherent activity, then adds radial contours of dark somata. The bright search also checks rings in the mean and maximum-minus-mean images for simultaneous signals on opposite sides. **Auto** uses the bright search alone unless dark somata dominate the field, where it switches to radial contour detection alone. In a field with many vessels or shadows, that switch can miss most cells. Choose **Bright** or **Dark** to force one branch. The base detector handles movies with fewer than four bins and cases where either diameter is below 5 px or exceeds half the corresponding crop dimension.

Selecting neoSoma also selects its own classifier. **Use neoSoma classifier (beta)** and **Classification → neoSoma (Neurofinder, beta)** control the same model; turn it off there to use another classifier. It uses the ROI shape, local contrast and binned activity to set the initial Cell label at a score of `0.30` or above. The score measures similarity to Neurofinder annotations. Its scale depends on the training set and imaging conditions. Classification preserves every candidate and its fluorescence weights. A lower cutoff recovers more candidates. Check the results on your own recordings. Switching back to Suite2p or LCCD restores the previous classifier.

- ROIs drawn with an ellipse or **Magic wand** start as Cell regardless of score. The editor saves a center pixel (`med`) inside the mask and the selected built-in classifier's **Prob** in column 2 of `iscell.npy`. For neoSoma, the editor reconstructs local detection bins during trace extraction and saves `soma_score` in `stat.json`. If the original detection conditions cannot be reproduced, for example with detection-only filters or a mask crossing the detection crop, the score stays unavailable. Prob also stays unavailable with an external classifier or no classifier. Existing ROIs keep their stored values.
  - `soma_excluded_frames` in `ops.json` records the frames excluded from detection during joint reads. Manual scoring skips those frames while the trace retains all available samples for its own plane. Older results whose original frame selection is unknown have no manual neoSoma score.
- Add ROIs with **Ellipse** or **Magic wand**. A green outline and a `no traces` row mark each unsaved ROI. Right-click an outline or click `x` in the table to remove it. **Remove all** clears all unsaved outlines across planes.
- Click **Extract N added ROIs** to read the recording once per affected plane and save the same results as individual additions in that order. You can switch planes or use **All planes** before extracting. If you cancel or a save fails, the outlines for unsaved planes stay available for another attempt.
- Until you extract or remove the outlines, **Run**, run history, recording selection and the output folder stay locked. Labels and **Re-deconvolve** apply to saved ROIs. To check traces after each addition, turn on **Extract when added**.
- **Apply neoSoma** changes labels for all scored ROIs in this plane, including manual label edits. It preserves the original Prob column and skips unscored ROIs. Use **Show advanced features** to inspect SomaScore, within-plane review priority (SomaReview) and motion-related activity (MotionR2). NeoProb remains a separate review tool.
- `stat.json` retains `soma_score`, optional `soma_motion_r2` and any `soma_outline_extra` pixels as full-image `[y,x]` pairs. The display shows additional pixels faintly. Fluorescence, neuropil and `stat.npy` use only the weighted `ypix`, `xpix`, `lam` mask.
- The results panel and the run report (`run.txt`) show the polarity used on each plane, as `auto -> dark` when Auto chose it. `ops.json` and `detect.json` record `soma_polarity_used`, the model ID in `soma_score_model` and its initial threshold in `soma_score_default_cut`.
- **Refine contours with Magic wand** is on by default. It fits near-circular masks to the mean and temporal standard deviation of the bins with smoothness 0.25, keeping the center and area while avoiding new overlaps. The refined pixels enter both scoring and fluorescence extraction, so Cell labels and traces can change. Clear the checkbox or pass `--no-soma-wand` to keep the original masks. In `ops.json` and `detect.json`, `soma_wand` records the setting and `soma_wand_changed` counts changes before final filtering. This option leaves manual ROIs alone.
- Enable **Expand undersized ROI masks** or pass `--soma-wand-grow` to let neoSoma's Wand add extraction pixels when the images support a wider outer edge. It keeps the original pixels and rejects growth into other masks or outside the detection area. The option is saved as `soma_wand_grow`.
- `--run` and `--detect` default to neoSoma. Use `--detector suite2p` for the previous detector or `--soma-polarity auto|bright|dark` to change neoSoma’s default polarity (`both`). `--run` with neoSoma uses `--classifier builtin:neosoma` unless another classifier is given; `--extract` takes it with a scored neoSoma `stat.json`. The model is built in and runs on the CPU.

### Review candidates at nearby diameters

**Search +/-15% soma diameter** is on by default for neoSoma and neoSoma CNN 1.0 Light. A new detection runs the primary search first and then looks for smaller and larger cell bodies. This adds two passes. Clear the checkbox or pass `--no-soma-multiscale` for the primary search alone. Existing results stay as they are. Run detection again in a new output folder to get candidates.

- neoSoma uses 0.85 and 1.15 times the selected diameter. neoSoma CNN 1.0 Light uses its training scale as reference, resamples the projected images by 1.18 and 0.87 and maps the masks back to the original pixels. The offset describes the search setting, not the measured size.
- The primary ROIs keep their order, masks, neuropil and initial labels. The two passes share the remaining **max_iterations** budget. Duplicate centers and substantially overlapping masks are discarded. Additional candidates start in **Not a cell**, even at high **Prob**. After extraction, review scores are available even with the classifier off.
- The **Scale** column shows the detection diameter offset (**-15%**, **0%**, or **+15%**). Click the heading to sort by offset. Manually added ROIs show **0%**. Select a candidate in **Not cells** and press **G** to move it to **Cells**. `stat.json` records `soma_diameter_offset_pct` (-15 or 15) on added rows only. `ops.json` and `detect.json` record counts under `soma_scale_candidates` when the search is enabled.

### neoSoma CNN 1.0 Light

Choose **neoSoma CNN 1.0 Light** in **Signal Extraction → Detection** or **Quick config**. For `--run` or `--detect`, use `--detector neosoma-cnn`. The model is built into neo2p. It runs locally on a CPU without a GPU, Python, or a separate model download.

```sh
neo2p --run movie.tif OUTDIR --fs 30 --detector neosoma-cnn --cnn-device auto
```

- Set `--fs` to the frame rate per plane. The detector normally averages about one second per bin, independent of `tau`. It needs at least two bins. `--detect` takes an already binned movie. For a new bin size, rerun from the original recording.
- **CNN device** defaults to **Auto (GPU / CPU)**. It tries an OpenCL GPU for the CNN and retries on the CPU if the GPU is unavailable or inference fails. **CPU** skips GPU discovery. **GPU (OpenCL)** reports an error if it cannot run on the GPU. The log reports the device used. `ops.json` stores the device (`cnn_backend`) and model ID (`cnn_model`).
- The model learned soma centers and outlines from Neurofinder and Allen recordings. The primary pass processes the image at the supplied pixel scale and predicts a 25 × 25 pixel mask per center. Review masks on your recording, especially if soma sizes differ from the training images. The model uses **diameter** only for ROI statistics unless the option below is on. Auto-optimize is unavailable for this detector.
- **Match CNN input to diameter (coarse imaging)** is off by default (`--cnn-match-diameter`, Python `cnn_match_diameter=True`). Use it when cells are much smaller than 12 px, as in coarse imaging, or much larger. Give the cell diameter in px. The detector then resamples the binned movie by 12 / sqrt(y × x) of that diameter, limited to 0.5–3, so that the diameter becomes the 12 px reference diameter. 12 px is the product default, a setting and not a measured size of the training cells. Within 5% of factor 1 (about 11.43–12.63 px) nothing changes. Masks return to the original pixels. `ops.json` and `detect.json` record the requested and applied factors and the grids under `cnn_match`. The ±15% search uses 1.18 and 0.87 times the applied factor and skips a pass whose grid repeats one already searched. Without the option, an explicit diameter such as 10 px changes ROI statistics only, as before. An inaccurate diameter can lower accuracy, so leave the option off for cells around 12 px. At the default diameter of 12 px it changes nothing, so set the diameter you checked on the image. It cannot be combined with `--auto`. neoSoma CNN 1.0 Max has it too (below). The bins are resampled a few at a time and nothing is written to disk. Besides the binned movie, the memory therefore depends on the size of the resampled image and not on the number of bins: about 0.7 GiB for 512 × 512 px at factor 3. The run stops before allocating if that would not fit.
- neoSoma CNN 1.0 Light ranks candidates across the entire plane. The log and `cnn_peak_count` report the number of center peaks before selection. The model estimates how many ROIs to keep. **max_iterations** (`--max-iterations`, default 20,000) limits the selected ROIs before size and overlap filtering. If an older result has `cnn_peak_limit_reached: true`, rerun detection to include peaks beyond the former 2,200 limit.
- **Refine contours with Magic wand** is also on by default for neoSoma CNN 1.0 Light, with smoothness 0.25. Use `--no-cnn-wand` to keep the original masks. The refinement combines CNN pixel scores with the mean and temporal standard deviation of the bins to fit near-circular boundaries. It keeps the area and center, and skips changes that create holes, disconnected masks or new overlaps. This changes the pixels used to extract fluorescence. Check the result against the image. `cnn_wand_changed` counts modified candidates before the common ROI filters.
- The default is **Classifier → Off**. Primary ROIs start as Cell with a blank **Prob**. **CNN score** (`cnn_score` in `stat.json`) ranks candidates within a plane.
- For **normal (soma)**, enable **Use neoSoma CNN 1.0 Light classifier** (`--classifier builtin:neosoma-cnn`) to review roughly 1.5 times as many primary candidates, subject to the ROI limit and overlap filters. After extraction the classifier combines the CNN score, mask shape and fluorescence traces. **Prob** is a relative score for agreement with the annotations. The initial cutoff for primary candidates is 0.30. Lower scores remain in **Not a cell**. A minimum size filter can also change labels. Expanding the primary shortlist can change the masks used to extract cell and neuropil traces.
- **Apply CNN Prob** saves new labels at your chosen cutoff for all scored ROIs on this plane, including edited labels. Hand-drawn ROIs and the scores stay unchanged. You can use Magic wand and the classifier independently.
- For separate steps, use `--detect ... --detector neosoma-cnn --cnn-extra-candidates`, then `--extract` with the resulting `stat.json` and `--classifier builtin:neosoma-cnn`. The classifier needs `cnn_score`.

### neoSoma CNN 1.0 Max

Choose **neoSoma CNN 1.0 Max** in **Signal Extraction → Detection** or **Quick config**. The model is built into neo2p, as Light is, and needs no separate download. The default detector remains neoSoma.

```sh
neo2p --run movie.tif OUTDIR --fs 30 --detector neosoma-residual-cnn --keep-binned
neo2p --detect seconds.npy CHECK --detector neosoma-residual-cnn --cnn-device cpu --cnn-diagnostics
```

To use other weights, choose a converted `.n2pm` file with **...** under **External weights**, or pass `--cnn-weights FILE.n2pm`. A file given this way is always used instead of the built-in weights, and one that cannot be read or verified stops the run. When you select Max, the viewer also picks a single valid `.n2pm` file beside the executable or, if there is none there, in `%USERPROFILE%\.neo2p`, as for `neo2p_classifier.json` (on macOS in `~/.neo2p` only). **Use built-in weights** goes back. The CLI does not search. `ops.json` records which weights were used in `cnn_weights_builtin`, `cnn_weights` and `cnn_weights_sha256`.

Since v0.9.7 **Model** (`--max-model`) chooses among three built-in models. The default, Max 1.0, is unchanged. **Max 1.0N** has the same network with weights trained with added noise, and **Max 1.1ribo-beta** is an experimental model with another network that chooses the magnification of its input itself. The built-in weights of these two have no independent evaluation: see [Max 1.0N and Max 1.1ribo-beta](docs/neosoma-max-models.md) for what has been measured and what has not. The rest of this section describes Max 1.0.

The executable handles binning, all 32 feature planes, eight views of the fixed 64-channel residual network, masks and traces. It needs no Python or separate inference runtime. CPU is the default for Max. `--cnn-device gpu` requires an OpenCL GPU for the encoder. The other steps run on CPU. Only `auto` allows a reported CPU fallback. Check `cnn_backend` and any `cnn_fallback` in `ops.json`.

For cells much smaller than 12 px, as in coarse imaging, or much larger, **Match CNN input to diameter (coarse imaging)** (`--cnn-match-diameter` with `--diameter`) works as for Light and is off by default. It applies to the one-second bins before the 32 planes. ROIs, centres and traces stay in the original pixels. The resampled movie is not kept as a whole or written to disk. The one-second bins take as much memory as before, more for a longer recording, and what the option adds depends mainly on the size of the resampled image. A long recording mostly takes more time. See [Match the diameter](docs/neosoma-max.md#match-the-diameter-coarse-imaging) for memory, time and limits.

Allow at least 32 complete one-second bins and a crop of at least 96 × 96 pixels. With too few bins, neo2p says how many the recording has and how many frames are needed: over **Use this configuration** in Quick config, over `Run`, and from `--run`, which stops before the scan calibration and the motion correction. Join more recordings or choose neoSoma CNN 1.0 Light. Do not lower the frame rate to pass the check: the bins would no longer last one second. For separate detection, supply finite float32 bins in time, row, column order. See [Max weights, input and output](docs/neosoma-max.md) for the one-time developer conversion and [Python](python/README.md#neosoma-cnn-10-max) for native and PyTorch calls.

### Cellpose-SAM

Three detectors use [Cellpose-SAM](https://github.com/MouseLand/cellpose), which finds cell bodies by their shape in one image. Choose them in **Signal Extraction → Detection** or **Quick config**, or with `--detector`:

| In the window | `--detector` | What it returns |
|---|---|---|
| **Cellpose-SAM** | `cellpose-sam` | The masks of Cellpose-SAM. |
| **neoSoma CNN 1.0 Max × Cellpose-SAM** | `max-cellpose-sam` | Every ROI of neoSoma CNN 1.0 Max, then the masks of Cellpose-SAM that are not the same cells. |
| **Suite2p × Cellpose-SAM** | `suite2p-cellpose-sam` | Every ROI of Suite2p, then those masks. |

```sh
neo2p --run movie.tif OUTDIR --fs 30 --detector max-cellpose-sam --cellpose-image mean
neo2p --detect seconds.npy CHECK --detector cellpose-sam --cellpose-image max --cellpose-download no --cellpose-model D:\models\cpsam_v2
```

**Cellpose-SAM input** (`--cellpose-image mean|enhanced|max`) is the image it reads, made from the detection's bins after the motion correction: the mean image, the enhanced mean image, or the maximum projection. "Max projection" there is a kind of image; **neoSoma CNN 1.0 Max** is a detector.

The network runs inside neo2p on the CPU: no Python and no separate inference runtime. Its model file `cpsam_v2` (1.23 GB) is not part of neo2p. The first run with one of these detectors downloads it once from its publisher into `.neo2p/models/cellpose-sam/` in your user folder; only that file is requested and no image is sent. The window asks first. The command line and Python do not ask, so that scripts go on: they print the download and its terms when it starts. A download that stops continues at the next run, and the file is used only when its size and SHA-256 are the official ones. Without the network, copy `cpsam_v2` from another PC and name it under **Model file** or with `--cellpose-model`; `--cellpose-download no` forbids the download. The other detectors download nothing.

The joining rule is fixed: no ROI of the first detector is dropped or changed; a Cellpose-SAM mask is left out when it shares half or more of the smaller mask with one of them (the same cell, which is then recorded as found by both) or lies more than three quarters inside them. The detectors' scores are never compared. `detected_by` in `stat.json` and the selected ROI's line in the window say which detector found each ROI. The masks of Cellpose-SAM stay cells whatever the activity classifier says.

The earlier **Hybrid (Suite2p + LCCD)** detector is retired: it is no longer offered, but settings, presets and scripts that name it still load and run as before, with a notice, and are never turned into another detector. For new work choose Suite2p or LCCD alone, or Suite2p × Cellpose-SAM.

The model is published as BSD-3-Clause. The code of Segment Anything, which Cellpose-SAM is built on, is Apache-2.0. The authors of Cellpose state that all Cellpose models are trained on data licensed under CC-BY-NC: read [NOTICE.md](NOTICE.md) before a commercial use. The window's question and the line printed by the command line and Python say the same whenever a download starts. Accuracy on labelled recordings, the comparison with the official implementation, time and memory: [docs/cellpose-sam.md](docs/cellpose-sam.md).

### Output files (`OUTDIR/`)

| File | Description |
|---|---|
| `plane<k>/F.npy`, `Fneu.npy`, `spks.npy` | Fluorescence traces, neuropil traces, and deconvolved spikes (ROIs × frames) |
| `plane<k>/iscell.npy`, `stat.npy`, `ops.npy` | suite2p-compatible files (`ops` adds neo2p keys); `stat.json` and `ops.json` are JSON copies |
| `plane<k>/meanImg.npy`, `meanImgE.npy`, `maxImg.npy`, `stdImg.npy`, `Vcorr.npy`, `max_proj.npy` | Summary images |
| `_run_artifacts/<run>/motion.json`, `motion.f32` | Frozen full-precision motion table (`.f32` for faster loading), indexed by `run_index.json` and referenced via `run_id` in `ops.json` |
| `run.txt` | Processing log, timings, warnings, and errors |

When reusing a motion table (`--mc file` or GUI `File`), the table must match the recording, scan coordinates, and selected planes (each required lane needs at least one measured shift); otherwise pass an explicit motion file (`--motion-file` / `--mc PATH.json`) or remeasure.

<details>
<summary>Main options and other commands</summary>

Main `--run` options (defaults in brackets):

| Option | Description |
|---|---|
| `--mc none\|rigid\|nonrigid\|file` | Motion correction [nonrigid, 128 px blocks]; `file` reuses an existing motion table |
| `--mc-interpolation bilinear\|bicubic` | Final resampling [saved table setting, or bilinear]; pass `--mc PATH.json` or `--mc PATH.f32` to select a table |
| `--mc-method neo2p\|suite2p` | Shift estimation algorithm [neo2p] |
| `--mc-block-um` | Make nonrigid blocks roughly square in µm using pixel size |
| `--tau S`, `--fs HZ` | Indicator decay time [1 s]; frame rate [from the recording: frame timestamps, or the ScanImage TIFF header] |
| `--preset rcamp3`, `--preset jgcamp7f` | Indicator presets (resets earlier options) |
| `--bin N`, `--nbins N` | Detection bin length [max(T / nbins, tau × fs)], up to [5000] bins. Light targets one second. Max fixes the width to the nearest whole number of frames per second and caps the count only. |
| `--diameter D`, `--spatial-scale N`, `--threshold S` | Detection settings [12 px, estimated, 1]; for NeoSoma, `D` is outer soma diameter |
| `--detector suite2p\|lccd\|neosoma\|neosoma-cnn\|neosoma-residual-cnn\|cellpose-sam\|max-cellpose-sam\|suite2p-cellpose-sam` | Detector [neosoma]. `neosoma` selects the default non-CNN detector neoSoma. `neosoma-cnn` selects the built-in neoSoma CNN 1.0 Light. `neosoma-residual-cnn` selects neoSoma CNN 1.0 Max. The three with Cellpose-SAM: [Cellpose-SAM](#cellpose-sam). The retired `hybrid` (Suite2p's ROIs, then non-overlapping LCCD ROIs) is still accepted, with a notice. |
| `--cellpose-image mean\|enhanced\|max`, `--cellpose-model FILE`, `--cellpose-download yes\|no` | With Cellpose-SAM: the image it reads [mean]; a copy of `cpsam_v2` on this PC; whether the model file may be downloaded [yes]. |
| `--soma-wand`, `--no-soma-wand` | Refine near-circular neoSoma masks before scoring and extraction [on]. |
| `--soma-multiscale`, `--no-soma-multiscale` | Also search ±15% for review candidates with neoSoma and neoSoma CNN 1.0 Light [on]. |
| `--cnn-wand`, `--no-cnn-wand` | Refine near-circular neoSoma CNN 1.0 Light masks before extraction [on]. |
| `--cnn-match-diameter`, `--no-cnn-match-diameter` | neoSoma CNN 1.0 Light and Max: resample the bins so that `--diameter` becomes the 12 px reference diameter, the factor limited to 0.5–3 and unchanged within 5% of 1 [off]. Not with `--auto`. |
| `--cnn-device auto\|cpu\|gpu` | Light defaults to auto, Max to CPU. Auto can fall back to CPU. |
| `--cnn-weights FILE.n2pm` | External weights for neoSoma CNN 1.0 Max, instead of the built-in ones. |
| `--cnn-weights-sha256 HEX` | Optional expected SHA-256 of the Max weights, in 64 hex digits. |
| `--max-model max-1.0\|max-1.0n\|max-1.1ribo-beta` | The model of neoSoma CNN 1.0 Max [max-1.0]. `max-1.0n`: the same network, weights trained with added noise. `max-1.1ribo-beta`: experimental, another network. See [the models](docs/neosoma-max-models.md). |
| `--lccd-threshold Z`, `--soma-threshold Z` | Candidate thresholds for LCCD and neoSoma [3.5] |
| `--soma-polarity auto\|bright\|dark\|both` | neoSoma polarity [both]. The older `--soma-dark-cores` selects `both`. |
| `--optimize`, `--optimize-trials N`, `--optimize-bins N` | Tune detection on one plane before running [off, all trials, up to 1000 bins]. Unavailable for neoSoma CNN 1.0 Light and Max. |
| `--denoise` | suite2p PCA denoising before detection [off] (Suite2p, and the Suite2p pass of Suite2p × Cellpose-SAM and of the retired Hybrid) |
| `--high-pass N` | Temporal high-pass window for detection, in bins [100] |
| `--margins T,B,L,R\|auto` | Excluded border margins, in px; `auto`: from the motion correction, as in suite2p's `compute_crop` (the GUI's default) |
| `--detect-area X,Y,X,Y,...` | Polygon ROIs are looked for in, its corners as fractions (0..1) of the image; repeat for more polygons (their union). The GUI's `Define area` stage draws it |
| `--xbin N` | Average every N columns along x after motion correction |
| `--auto` | Estimate cell size from the mean image and set diameter, spatial scale, `spatial_hp_detect`, and minimum ROI size |
| `--min-size UM` | Mark ROIs smaller than this diameter as non-cells |
| `--classifier FILE\|builtin:suite2p\|builtin:neosoma\|builtin:neosoma-cnn` | Defaults to `builtin:neosoma` for neoSoma and off for both CNNs. Other detectors use `neo2p_classifier.json` beside the executable or in `~/.neo2p`, then the built-in Suite2p classifier. |
| `--rois FILE` | Extract traces for given ROIs instead of running detection |
| `--join PATH2`, `--depth N` | Process multiple recordings as one session. Recordings whose frame rates differ by more than 1 % are joined only with `--fs`, with a warning |
| `--data-bin` | Also write a suite2p `data.bin` registered binary |
| `--movie`, `--keep-binned` | Retain the corrected or binned movie (otherwise temporary in `<cache>/_temp` or system TEMP) |
| `--no-cells` | Stop after summary images |
| `--threads N` | Worker threads [all] |
| `--progress` | For a program that drives neo2p (the Python package uses it): progress as `@neo2p-progress {"stage": ..., "done": N, "total": N}` lines on stderr; the line `cancel` on stdin stops the run cleanly |

Other commands: `--export` (TIFF export), `--align` (cross-day alignment), `--roi` (traces for given ROIs), `--detect` (detection from a binned movie), `--extract` (extraction from given ROIs and a registered movie such as `data.bin`; with `--from RUNDIR`, from a finished run's frames as that run extracted them), `--info` (what a recording is, as JSON), `--frames` (a recording's frames as a `.npy`; with `--from OUTDIR`, a finished run's motion-corrected frames), `--deconvolve` (spikes from `F.npy` / `Fneu.npy`), `--post-run` (a finished run's post-process table, as `neo2p-view --post-run`), `--corr-map` (a ROI's correlation map over a finished run's frames, as the post-process window's), `--cluster-map` (traces' rows grouped, as the post-process window's Cluster map), and `--version`. See `src/commands.h` for all options.

</details>

## Python: `import neo2p`

The `neo2p` package in [python/](python/README.md) runs the command-line program from Python and reads the results (needs `numpy`; the program is found on `PATH` or through `NEO2P_EXE`):

```python
import neo2p
res = neo2p.run("recording.tif", "out", tau=0.7, detector="suite2p")   # neo2p --run ... --tau 0.7 --detector suite2p
plane = res.planes[0]
plane.F, plane.spks, plane.iscell, plane.stat, plane.ops, plane.meanImg
```

Settings are the options above with `_` for `-`; `neo2p.load("out")` opens earlier results, `neo2p.detect` / `neo2p.extract` run single stages, and `neo2p.settings_from_suite2p` converts suite2p settings. Install with `pip install neo2p`, or with uv `uv pip install neo2p` (on PyPI from v0.9.7, for Windows x64 and macOS 14 or later, with the `neo2p` program inside), or `pip install ./python` from a checkout (the package without the program); details in [python/README.md](python/README.md), with a [tutorial](python/docs/tutorial.md), [every setting](python/docs/settings.md) and an [API reference](python/docs/api.md).

## Cell classifier

With `--detector suite2p`, the built-in suite2p classifier is used when no external classifier file is found. To use another suite2p classifier (e.g., `classifier_user.npy`), convert it once with Python (`numpy` only):

```
python tools/suite2p_classifier.py <suite2p>/classifiers/classifier.npy neo2p_classifier.json
```

Place `neo2p_classifier.json` beside `neo2p.exe` or in `~/.neo2p` (on macOS, use `~/.neo2p`, not inside `neo2p-view.app`), or pass `--classifier`. Both `neo2p` and `neo2p-view` load it automatically.

In `Signal Extraction`, you can also train classifiers directly from your labels:

- **`Make classifier from this run`**: writes `neo2p_classifier.json`.
- **`NeoProb`**: scores ROIs from 11 features with no classifier file (or from a classifier trained on your labels); `Apply NeoProb >= threshold` updates cell calls.

## Optional scan and filter preprocessing

Default processing leaves scan geometry unchanged. For recordings without bidirectional metadata, neo2p checks even/odd line shift and logs a warning to the console, `run.txt`, and `ops.json` if a shift is detected; in the GUI you can confirm whether to correct it per recording. In the CLI, `--scan-bidirectional auto` applies automatic correction when confident (respecting metadata), `--preprocess recommended` enables the recommended scan/filter preset, and `--scan-estimate PATH OUTDIR` runs estimation only. **Advanced preprocess** lets you preview scan correction and filters (on-demand or RAM-backed, with configurable memory budget) and save a recording or session settings file for `--preprocess file SETTINGS.json`. Detection and ROI-extraction filtering are toggled independently (default: detection only; CLI `--denoise-scope detect|extract|both|none`, legacy `signal` = `both`).

## Build from source

Requirements: CMake 3.20+ and a C++17 compiler (Windows: MinGW-w64 `g++` via `winget install BrechtSanders.WinLibs.POSIX.UCRT`, or Intel oneAPI `icx` with Visual Studio Build Tools; macOS: Xcode Command Line Tools and `brew install cmake`). The first build fetches `nlohmann/json`, Dear ImGui, ImPlot, and `umappp` with the libraries it uses (Eigen among them) from GitHub and GitLab. Linux is not supported yet.

From a repository clone:

- **Windows**: `build.bat` (auto-selects `icx` or `g++` and outputs `build\neo2p.exe` and `build\neo2p-view.exe`). Flags: `test`, `nomkl` (redistributable build without Intel MKL), `nogui`, `gcc` (forces `g++` into `build-gcc`), `public`.
- **macOS**: `./build.sh` (builds `build/neo2p` and `build/neo2p-view.app` for macOS 14+ using Accelerate vDSP). Flags: `test`, `nogui`, `universal` (`arm64` + `x86_64`), `public`.

Public release builds use `NEO2P_PUBLIC_BUILD=ON` (`build.bat public nomkl test` on Windows, `./build.sh public test` on macOS), which disables the lab-only DeepCAD-RT integration while keeping all other preprocessing methods available.

<details>
<summary>Step-by-step guide on a clean Windows PC</summary>

For 64-bit Windows 10 (1809+) or Windows 11. Everything installs via `winget` without administrator rights (if `winget` is missing, install "App Installer" from the Microsoft Store).

1. Install MinGW-w64 `g++`, CMake, and Ninja (~1 GB) in Terminal or PowerShell:

   ```
   winget install --id BrechtSanders.WinLibs.POSIX.UCRT -e
   ```

   Optionally install git: `winget install --id Git.Git -e`

2. Reopen the terminal so `g++ --version` works.
3. Clone the repository (or use **Code > Download ZIP** on GitHub) and enter the folder:

   ```
   git clone https://github.com/rysk-t/neo2p.git
   cd neo2p
   ```

4. Build and run unit tests (first build requires internet access):

   ```
   .\build.bat test
   ```

   This builds statically linked `build\neo2p.exe` and `build\neo2p-view.exe` that can be copied to another PC as is.

If Windows 11 Smart App Control blocks the bundled CMake, install Kitware's signed CMake (`winget install --id Kitware.CMake -e`, requires admin) and open a new terminal.

</details>

<details>
<summary>Manual CMake options, unit tests, and verification scripts</summary>

Manual CMake build:

- `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release`, then `cmake --build build` (add `-G Ninja -DCMAKE_CXX_COMPILER=icx` for `icx`).
- `-DNEO2P_USE_INTEL_LIBS=OFF`: build without Intel MKL (uses built-in FFT/linear algebra, about as fast: motion measured in 23.3 s instead of 20.6 s and in 6.4 s instead of 9.1 s on the two recordings of [docs/benchmark.md](docs/benchmark.md); `g++` builds never use MKL).
- `-DNEO2P_ENABLE_OPENCL=OFF` builds both neoSoma CNN detectors for CPU only. The default build loads OpenCL at runtime if available.
- `-DNEO2P_REQUIRE_AVX2=OFF` (`build.bat noavx2` / `./build.sh noavx2`): target older x86-64 CPUs without AVX2/FMA (slower).
- `-DNEO2P_MAC_VDSP=OFF` (macOS): use built-in FFT instead of Accelerate vDSP (~4× slower motion correction on Apple M2).
- `-DNEO2P_BUILD_GUI=OFF`: CLI and library only (default outside Windows and macOS).

Unit tests (no recording data needed): the `neo2p_*_test` programs in the build folder, all run by `build.bat test` / `./build.sh test` (each one's output in `test_<name>.log`).

Python verification scripts:

- Motion correction benchmark vs. suite2p: `python tools/compare_mc_suite2p.py --synthetic WORK --neo2p PATH/neo2p` or `... MOVIE.tif WORK --fs 30` (requires suite2p; `--skip-neo2p` / `--skip-suite2p` run one side; results with suite2p 1.1.0 in [docs/benchmark.md](docs/benchmark.md)).
- suite2p round trip check (a suite2p project edited by neo2p, from suite2p's side): `python tools/check_suite2p_roundtrip.py ORIGINAL/suite2p EDITED/suite2p [--gui]` (checked with suite2p 0.14.4 and 1.1.0).
- suite2p GUI compatibility check: `python tools/check_suite2p_gui.py OUTDIR/plane0/stat.npy` (checked with suite2p 0.14.2; pass `--data-bin` to test movie playback).

</details>

## Relationship to suite2p and citations

neo2p is an independent C++ codebase; only functional detection and downstream extraction/classification are ported from suite2p 1.1:

- **Ported from suite2p 1.1 (C++, GPL-3.0)**: sparse detection (`sparsery`), neuropil/trace extraction, OASIS deconvolution, and the cell classifier. On identical registered input, outputs match suite2p 1.1 (identical ROIs, `F` within `4e-7`, identical cell calls); on full runs using neo2p motion correction, 94% of suite2p cells match a neo2p ROI at IoU > 0.5.
- **Independent implementations in neo2p**: raw readers, piecewise-rigid motion correction (related to NoRMCorre/suite2p), built-in FFT/linear algebra, GUI, and optional methods inspired by **LCCD** (`LCCD` block-wise DoG/shape detection), **PatchWarp** (whole-field affine + block cross-day alignment), **Rastermap** (PCA k-means trace ordering), and **Cell Magic Wand** (radial gradient + dynamic-programming contour ROI tool).
- **Ported from Cellpose 4.2.1.1 (C++, BSD-3-Clause) and Segment Anything (Apache-2.0)**: Cellpose-SAM's preprocessing, network and mask reconstruction, run with the official, unconverted model file, which neo2p does not distribute.
- **Libraries**: Dear ImGui, ImPlot, `umappp`, `nlohmann/json`; colormaps from matplotlib, Turbo, and ColorBrewer; optional Intel MKL.

If you use neo2p in your research, please cite this repository (`CITATION.cff`):

- **neo2p**: Takeuchi RF. neo2p: offline processing of two-photon calcium imaging recordings (version 0.9.7). https://github.com/rysk-t/neo2p (2026).

We also recommend citing the methods used in your pipeline:

- **suite2p**: Pachitariu M, Stringer C, Dipoppa M, Schröder S, Rossi LF, Dalgleish H, Carandini M, Harris KD. Suite2p: beyond 10,000 neurons with standard two-photon microscopy. bioRxiv 061507 (2017). https://doi.org/10.1101/061507
- **OASIS**: Friedrich J, Zhou P, Paninski L. Fast online deconvolution of calcium imaging data. PLoS Comput Biol 13(3): e1005423 (2017). https://doi.org/10.1371/journal.pcbi.1005423
- **Cellpose-SAM** (the three detectors with Cellpose-SAM): Pachitariu M, Rariden M, Stringer C. Cellpose-SAM: superhuman generalization for cellular segmentation. bioRxiv 2025.04.28.651001 (2025). https://doi.org/10.1101/2025.04.28.651001
- **LCCD** (`LCCD` detector): Ito T, Ota K, Ueno K, Oisi Y, Matsubara C, Kobayashi K, Ohkura M, Nakai J, Murayama M, Aonishi T. Low computational-cost cell detection method for calcium imaging data. Neurosci Res 179: 39-50 (2022). https://doi.org/10.1016/j.neures.2022.02.008
- **PatchWarp** (cross-day alignment): Hattori R, Komiyama T. PatchWarp: Corrections of non-uniform image distortions in two-photon calcium imaging data by patchwork affine transformations. Cell Rep Methods 2(5): 100205 (2022). https://doi.org/10.1016/j.crmeth.2022.100205
- **Rastermap** (Rastermap ordering): Stringer C, Zhong L, Syeda A, Du F, Kesa M, Pachitariu M. Rastermap: a discovery method for neural population recordings. Nat Neurosci 28(1): 201-212 (2025). https://doi.org/10.1038/s41593-024-01783-4
- **Cell Magic Wand** (Magic wand ROI tool): Walker T. Cell Magic Wand, ImageJ plugin, v1.0 (2014). https://github.com/fitzlab/CellMagicWand
- **UMAP** (`Multi-D feature view`): McInnes L, Healy J, Melville J. UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction. arXiv:1802.03426 (2018). https://doi.org/10.48550/arXiv.1802.03426
- **NoRMCorre** (related): Pnevmatikakis EA, Giovannucci A. NoRMCorre: An online algorithm for piecewise rigid motion correction of calcium imaging data. J Neurosci Methods 291: 83-94 (2017). https://doi.org/10.1016/j.jneumeth.2017.07.031

## License

GPL-3.0 ([LICENSE](LICENSE)), as cell detection, extraction, and classification are ported from GPL-3.0 suite2p. Third-party components and licences are listed in [NOTICE.md](NOTICE.md).
