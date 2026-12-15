# Benchmark

The [cell detection benchmark](#cell-detection-under-added-pmt-noise-v095) compares mask accuracy on eight Neurofinder recordings. The timing benchmarks below use two other recordings.

Unless specified otherwise, we measured processing times on 2026-12-08 and 09 with neo2p v0.9.0 (the Windows download) on one Windows PC. Each time is the median of three runs with the file cache warm and all cores available.

## The recordings

| | Recording | Source |
|---|---|---|
| 1 | The first ten files of `mouse01_sleep` (`mouse01_sleep_01.tiff` to `_10.tiff`) read as one recording: 2048 × 2048, 5000 frames at 7.65 Hz, uint16, 42 GB | "Single-cell calcium imaging dataset of large-scale neuronal activity across wakefulness, sleep, and anesthesia", Ikumi Oomoto (Murayama laboratory), RIKEN CBS Data Sharing Platform, <https://neurodata.riken.jp/detail/e85c5534-e735-42fc-b6ed-7144331486e9/>, CC BY 4.0; the paper: [doi:10.1016/j.celrep.2025.116902](https://doi.org/10.1016/j.celrep.2025.116902) |
| 2 | The first 36 files (`RH824camk2GC6sx18p50MatchingS1r_001_002.tif` to `_037.tif`) read as one recording: 512 × 512, 18000 frames at 29.965 Hz (10 minutes), ScanImage 4's int16, 9.6 GB | "[PatchWarp] Calcium imaging data for within-session registration", Ryoma Hattori, [doi:10.6084/m9.figshare.19212501.v1](https://doi.org/10.6084/m9.figshare.19212501.v1), CC BY 4.0 |

## The machine

| | |
|---|---|
| Machine | Intel Core i9-10980XE (18 cores, 36 threads), 128 GB, NVIDIA GeForce RTX 3090 (24 GB), Windows 11 |
| neo2p | v0.9.0, the Windows download (`neo2p-v0.9.0-windows-x64.zip`: Intel icx 2026.0, without MKL) |
| suite2p 1.1.0 | Python 3.11, numpy 2.4.6, torch 2.14.1 with CUDA 12.6, ScanImageTiffReader; `torch_device` `cuda` and `cpu` |
| Recordings on | an internal SSD |

neo2p runs on the CPU alone. The Windows download is built without Intel MKL (its license does not go with the GPL: [NOTICE.md](../NOTICE.md)); a build with MKL, which you make yourself (`build.bat`, with Intel oneAPI installed), is about as fast. The motion measured (`motion` in `run.txt` of `neo2p --run FOLDER OUTDIR --fs FS --no-cells`, v0.9.0 without and with MKL run in turn, the median of three runs each) took 23.3 s without MKL and 20.6 s with it on recording 1, and 6.4 s and 9.1 s on recording 2; the rest of the pass took the same time.

## Motion correction compared with suite2p

Motion correction alone, nonrigid, by `tools/compare_mc_suite2p.py`, against suite2p 1.1.0's registration (default settings, no detection, without its registration metrics) on its GPU and on the CPU. suite2p was run on the GPU and on the CPU in turn, three rounds (2026-12-08); neo2p, three rounds (2026-12-09).

Each bar is in two parts: the motion correction, and the writing of the corrected movie. suite2p cannot correct without writing: it first converts the TIFFs to its binary (the second part: the command's time less its `registration` time), then corrects the binary in place (the first part, which includes writing the corrected frames back). neo2p writes the corrected movie (`data.bin`) only when asked (`--data-bin`), which an ordinary run does not; that part is drawn dashed and left out of the time at the tip. It is the difference between neo2p's pass with `data.bin` and the same pass of an ordinary run (`neo2p --run FOLDER OUTDIR --fs FS --mc file --motion-file MOTION.json`, the motion table from the comparison run, the default settings otherwise): 38.2 s and 21.7 s on recording 1, 7.2 s and 3.5 s on recording 2. neo2p's first part is the rest of its command: the motion measured, the frames corrected and binned, and the recordings opened.

Frame corr: the frames' mean correlation with the mean image (larger is better); residual px: the motion left, from means of 20 frames phase-correlated with the mean image (smaller is better). They did not change from one round to another, and suite2p's are the same on the GPU and the CPU.

### Recording 1 (2048 × 2048 × 5000 frames)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/benchmark_mc1_dark.svg">
  <img src="images/benchmark_mc1.svg" alt="Motion correction, recording 1: neo2p (CPU only) 51.7 s (plus 16.5 s writing data.bin); suite2p 1.1.0 on the GPU 215.8 s correcting and 151.1 s converting, 366.9 s; on the CPU 1161.7 s and 143.9 s, 1305.6 s">
</picture>

| | motion correction, s | writing the movie, s | whole command, s | frame corr | residual px |
|---|---|---|---|---|---|
| not corrected | - | - | - | 0.928 | 0.588 |
| neo2p (CPU only) | 51.7 | 16.5 (not in an ordinary run) | 68.2 | 0.951 | 0.020 |
| suite2p 1.1.0, GPU (CUDA) | 215.8 | 151.1 | 366.9 | 0.950 | 0.019 |
| suite2p 1.1.0, CPU | 1161.7 | 143.9 | 1305.6 | 0.950 | 0.019 |

From one round to another: neo2p 66.8 to 69.1 s (its motion measured in 23.1 to 24.0 s), suite2p 1.1.0 366.7 to 367.2 s on the GPU and 1281.0 to 1327.1 s on the CPU.

### Recording 2 (512 × 512 × 18000 frames)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/benchmark_mc2_dark.svg">
  <img src="images/benchmark_mc2.svg" alt="Motion correction, recording 2: neo2p (CPU only) 12.0 s (plus 3.7 s writing data.bin); suite2p 1.1.0 on the GPU 51.2 s correcting and 31.2 s converting, 82.4 s; on the CPU 224.2 s and 31.2 s, 255.4 s">
</picture>

| | motion correction, s | writing the movie, s | whole command, s | frame corr | residual px |
|---|---|---|---|---|---|
| not corrected | - | - | - | 0.300 | 0.684 |
| neo2p (CPU only) | 12.0 | 3.7 (not in an ordinary run) | 15.7 | 0.422 | 0.111 |
| suite2p 1.1.0, GPU (CUDA) | 51.2 | 31.2 | 82.4 | 0.426 | 0.098 |
| suite2p 1.1.0, CPU | 224.2 | 31.2 | 255.4 | 0.426 | 0.098 |

From one round to another: neo2p 14.8 to 18.5 s (its motion measured in 6.3 to 6.4 s), suite2p 1.1.0 82.3 to 83.2 s on the GPU and 248.6 to 256.2 s on the CPU. All of them read the 18000 frames: suite2p through ScanImageTiffReader, and `compare_mc_suite2p.py` with tifffile told not to take ScanImage's shortcut (tifffile 2026.3.3 reads these ScanImage 4 files as 499 pages each by its default, its virtual frames leaving each file's last page out).

## Motion correction compared with suite2p and CaImAn (v0.9.4)

Measured on 2026-12-10 with neo2p v0.9.4 (built here as the Windows download is: Intel icx, without MKL), suite2p 1.1.0 on the GPU, and CaImAn 1.13.2's `caiman.motion_correction.MotionCorrect` on the same machine and recordings, by `tools/bench_mc3.py`: motion correction alone, nonrigid, three rounds, each round running the three in turn. Each bar is the median of the rounds, each dot a round, and the line the range from the shortest to the longest.

- **The same blocks.** The three cut the frame into blocks of 128 px, as many on each axis: 24 × 24 on recording 1 and 6 × 6 on recording 2. neo2p and suite2p make that grid by default (ceil(1.5 L / 128) blocks per axis); CaImAn was given patches of 128 px with strides 84 and overlaps 44, which make the same number of patches (576 and 36, as its shifts confirm).
- **The time.** neo2p: its whole command (`neo2p --run FOLDER OUTDIR --fs FS --no-cells --data-bin --mc nonrigid`), the corrected movie written. suite2p: its whole command, as in the section above (the TIFFs converted to its binary, then corrected in place). CaImAn: `motion_correct(save_movie=True)`, its corrected movie written as its memory-mapped file; the start of its cluster (0.1 s) is left out.
- **CaImAn's settings.** Its fastest setting found here: OpenCV for the shifts (`shifts_opencv=True`), a multiprocessing cluster of 14 processes and `splits_rig` / `splits_els` 14 (35 processes, all the threads, took twice as long on 1000 frames of recording 2); `max_shifts` 20, `max_deviation_rigid` 5, `border_nan` `copy`, the rest its defaults. It runs on the CPU (its `use_cuda` is deprecated). Python 3.11, numpy 2.4.6, OpenCV 5.1.0, tifffile 2026.3.3.
- **Recording 2 for CaImAn.** CaImAn reads ScanImage 4's TIFFs through tifffile's ScanImage shortcut, which leaves out each file's last page (499 frames of 500). It read the same files rewritten as plain TIFFs, every page and the same values (`tools/tiff_plain.py`); neo2p and suite2p read the original files.
- **The accuracy.** Frame corr and residual px as in the section above, measured on each tool's corrected movie (30 px border cropped); grey: the movie not corrected. They did not change from one round to another.

### Recording 1 (2048 × 2048 × 5000 frames), the three tools

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/benchmark_mc3_r1_time_dark.svg">
  <img src="images/benchmark_mc3_r1_time.svg" alt="Motion correction, recording 1: neo2p 0.9.4 (CPU only) 72.5 s (70.7 to 73.0); suite2p 1.1.0 on the GPU 375.0 s (372.2 to 377.3); CaImAn 1.13.2 (CPU, 14 processes) 5035.9 s (5030.4 to 5062.0)">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/benchmark_mc3_r1_resid_dark.svg">
  <img src="images/benchmark_mc3_r1_resid.svg" alt="Residual motion, recording 1: not corrected 0.588 px; neo2p 0.020 px; suite2p 0.019 px; CaImAn 0.171 px">
</picture>

| | time, s (median) | rounds, s | frame corr | residual px |
|---|---|---|---|---|
| not corrected | - | - | 0.928 | 0.588 |
| neo2p 0.9.4 (CPU only) | 72.5 | 70.7, 73.0, 72.5 | 0.951 | 0.020 |
| suite2p 1.1.0, GPU (CUDA) | 375.0 | 372.2, 377.3, 375.0 | 0.950 | 0.019 |
| CaImAn 1.13.2 (CPU, 14 processes) | 5035.9 | 5035.9, 5030.4, 5062.0 | 0.934 | 0.171 |

### Recording 2 (512 × 512 × 18000 frames), the three tools

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/benchmark_mc3_r2_time_dark.svg">
  <img src="images/benchmark_mc3_r2_time.svg" alt="Motion correction, recording 2: neo2p 0.9.4 (CPU only) 14.8 s (14.8 to 14.8); suite2p 1.1.0 on the GPU 83.5 s (82.9 to 84.2); CaImAn 1.13.2 (CPU, 14 processes) 679.5 s (672.6 to 711.6)">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/benchmark_mc3_r2_resid_dark.svg">
  <img src="images/benchmark_mc3_r2_resid.svg" alt="Residual motion, recording 2: not corrected 0.684 px; neo2p 0.111 px; suite2p 0.098 px; CaImAn 0.364 px">
</picture>

| | time, s (median) | rounds, s | frame corr | residual px |
|---|---|---|---|---|
| not corrected | - | - | 0.300 | 0.684 |
| neo2p 0.9.4 (CPU only) | 14.8 | 14.8, 14.8, 14.8 | 0.422 | 0.111 |
| suite2p 1.1.0, GPU (CUDA) | 83.5 | 82.9, 83.5, 84.2 | 0.426 | 0.098 |
| CaImAn 1.13.2 (CPU, 14 processes) | 679.5 | 679.5, 711.6, 672.6 | 0.339 | 0.364 |

The frame-correlation charts are `images/benchmark_mc3_r1_corr.svg` and `images/benchmark_mc3_r2_corr.svg`.

## The stages of a run

neo2p and suite2p 1.1.0 on its GPU, recording 1, by `tools/bench_stages.py` (2026-12-09). The settings are the same for both and given explicitly, not left to the defaults:

| setting | value |
|---|---|
| fs | 7.65 Hz |
| tau (the bin size and the spike deconvolution) | 1 s |
| nbins | 5000 |
| diameter | 12 px |
| threshold_scaling | 1 |
| spatial_scale | 0 (estimated) |
| the limit of ROIs (neo2p's `maxRois`, suite2p's `max_ROIs`) | 20000 |
| spatial_hp_detect (suite2p's `highpass_neuropil`) / high_pass | 25 px / 100 |
| max_overlap | 0.75 |
| neuropil (inner radius / minimum pixels / coefficient) | 2 px / 350 / 0.7 |
| baseline | maximin (σ 10, 60 s) |
| motion correction | nonrigid, blocks of 128 px (each tool its own method) |
| classifier | suite2p's builtin `classifier.npy` (neo2p: the same converted to its json) |

neo2p's limit of ROIs, spatial_hp_detect, max_overlap, neuropil and baseline are its defaults (its command line does not set them), checked in its `ops.json`. suite2p's limit is raised from its default of 5000 (`settings["detection"]["sparsery_settings"]["max_ROIs"]`); its registration metrics are off, as neo2p has no such step. The detection is not compared: the ROIs it finds cannot be made the same in both.

### Traces and spike deconvolution of the same ROIs

The 17642 ROIs neo2p's classifier took as cells in its whole run (below) are given to both. neo2p: `--rois` with the whole run's motion table (`--mc file`); it reads the TIFFs again and corrects them. suite2p: its extraction and deconvolution, the calls and timers of its pipeline, on the whole run's `data.bin` (`run_plane(stat=...)` ends in an error in 1.1.0 when the ROIs are given). The times are neo2p's `mask_trace_s` and `dcnv_s` (`ops.json`) and suite2p's `plane_times` `extraction` and `deconvolution`; neo2p then suite2p in each round, three rounds, each step's input (neo2p's TIFFs, suite2p's `data.bin`, 42 GB each) read once just before it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/benchmark_extract1_dark.svg">
  <img src="images/benchmark_extract1.svg" alt="Traces and spike deconvolution of the same 17642 ROIs, recording 1: neo2p (CPU only) traces 29.1 s, spike deconvolution 0.54 s; suite2p 1.1.0 on the GPU traces 254.5 s, spike deconvolution 2.03 s">
</picture>

| | traces, s | spike deconvolution, s |
|---|---|---|
| neo2p (CPU only) | 29.1 (28.8 to 29.2) | 0.54 (0.49 to 0.55) |
| suite2p 1.1.0, GPU (CUDA) | 254.5 (247.9 to 265.6) | 2.03 (1.98 to 2.15) |

They read different inputs: neo2p the TIFFs, suite2p its corrected binary, each the way the tool ordinarily runs. suite2p is given neo2p's pixels with the weight 1 (`lam`), as neo2p's `--rois` does not read the weights; the traces are then a little different from an ordinary run's, not their time. neo2p's spike deconvolution, too short to see at the chart's scale, is drawn 4 px wide.

### The whole run (a reference)

`neo2p --run` (the motion measured, no `data.bin`) and suite2p's whole pipeline (the TIFFs converted to its binary, registration, detection, extraction, classification, deconvolution), the TIFFs read once just before each. Two runs each; the second is shown. In the first, neo2p's pass took 35.1 s (24.7 s in the second, 18.5 to 25.7 s in the rounds above) and its whole run 162.4 s; suite2p's took 1191.7 s. Both found the same ROIs and cells in the two runs. The two tools divide the stages a little differently; the table says what each stage holds.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/benchmark_stages1_dark.svg">
  <img src="images/benchmark_stages1.svg" alt="The whole run, recording 1, the second of two runs each: neo2p (CPU only) 148.5 s: motion correction 49.4 s, detection 58.3 s, traces 30.8 s, deconvolution and classification 3.5 s, the rest 6.7 s; 19813 ROIs, 17642 cells. suite2p 1.1.0 on the GPU 1170.1 s: TIFF to binary 159.7 s, motion correction 225.3 s, detection 527.4 s, traces 255.4 s, deconvolution and classification 2.3 s; 19809 ROIs, 17461 cells">
</picture>

| stage, seconds | neo2p (CPU only) | suite2p 1.1.0, GPU (CUDA) |
|---|---|---|
| the TIFFs converted to a binary | - (none) | 159.7 (the command less its `plane_times` steps: the conversion and about 2 s outside the steps) |
| motion correction | 49.4: the motion measured 24.7, the pass (the frames corrected and binned for the detection) 24.7 | 225.3: registration (the corrected frames written back) |
| detection | 58.3 | 527.4 (the binning included) |
| traces | 30.8 (the recording read again) | 255.4 (from its binary) |
| spike deconvolution, classification | 3.5 (deconvolution 0.5; the results written) | 2.3 (deconvolution 2.2) |
| the rest (the recordings opened, the scan direction checked) | 6.7 | - |
| **whole run** | **148.5** | **1170.1** |
| ROIs found (cells) | 19813 (17642) | 19809 (17461) |

A stage too short to see at the chart's scale (spike deconvolution and classification) is drawn 4 px wide. neo2p's detection reached the limit of 20000 (its warning in `run.txt`), and suite2p found about as many. With a motion table already measured (`--mc file`), neo2p leaves out the motion measured.

## Making these again

- Motion correction: `python tools/compare_mc_suite2p.py FOLDER WORK --fs FS --neo2p PATH/neo2p` in the Python environment where suite2p 1.1.0 is installed, FOLDER holding the recording's TIFFs (FS 7.65 and 29.965): once with `--skip-suite2p` and once each with `--skip-neo2p --suite2p-device cuda` / `cpu`, in turn, three rounds.
- The stages: `python tools/bench_stages.py FOLDER WORK --fs 7.65 --neo2p PATH/neo2p --classifier PATH/neo2p_classifier.json` in the same environment (torch with CUDA), the classifier being suite2p's converted by `tools/suite2p_classifier.py`; every step's times go to `WORK/stages.json`, and a step already there is not run again.
- The charts in `docs/images/` summarize the measurements in the tables above (`python tools/plot_benchmark.py`).
- The three tools: `python tools/bench_mc3.py --tool neo2p|suite2p|caiman FOLDER WORK --fs FS [--neo2p PATH/neo2p] [--caiman-procs 14 --splits 14]`, neo2p and suite2p in suite2p 1.1.0's environment and CaImAn in its own, `CAIMAN_TEMP` set to WORK (CaImAn writes its corrected movie there). Each run writes `WORK/result.json`; `python tools/plot_mc3.py ROOT --raw r1=... --raw r2=...` draws `docs/images/benchmark_mc3_*.svg` from `ROOT/r1` and `ROOT/r2` (one folder per round and tool, `r<round>_<tool>`).

## Cell detection under added PMT noise (v0.9.5)

**Both**, the current neoSoma default, found more annotated cells than **Auto**, the original v0.9.5 default. On the eight original movies, Both matched 961 of 2,658 annotations and returned 1,941 unmatched masks. Auto matched 910 and returned 1,731 unmatched masks. Mean recall rose from 39.7% to 41.5% and mean precision fell from 35.3% to 33.5%.

At 4× added shot noise, mean mask F1 was **0.2986 for Both and 0.2990 for Auto**. Each setting outscored Suite2p and CaImAn on all eight recordings at this level. Recall fell to 24.7% for Both and 23.0% for Auto. The curves show Both alongside the other detectors. The table and mask counts also include Auto.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/benchmark_cells_noise_dark.svg">
  <img src="images/benchmark_cells_noise.svg" alt="Mean mask F1 from the original movies to 4× added shot noise. neoSoma (Both) falls from 0.358 to 0.299, Suite2p from 0.343 to 0.143 and CaImAn from 0.314 to 0.212.">
</picture>

Each cell gives **mean mask F1** followed by the percentage of that setting’s original F1 retained. Retention measures the change in the average score. It does not track individual cells.

| Added noise | neoSoma (Both) | neoSoma (Auto) | Suite2p | CaImAn |
|---|---:|---:|---:|---:|
| 0 (original) | 0.3576 (100.0%) | 0.3612 (100.0%) | 0.3425 (100.0%) | 0.3135 (100.0%) |
| 0.5× | 0.3624 (101.3%) | 0.3675 (101.7%) | 0.3418 (99.8%) | 0.3122 (99.6%) |
| 1× | 0.3552 (99.3%) | 0.3591 (99.4%) | 0.3218 (93.9%) | 0.3152 (100.5%) |
| 1.5× | 0.3475 (97.2%) | 0.3508 (97.1%) | 0.2904 (84.8%) | 0.3147 (100.4%) |
| 2× | 0.3457 (96.7%) | 0.3471 (96.1%) | 0.2587 (75.5%) | 0.3068 (97.9%) |
| 3× | 0.3283 (91.8%) | 0.3308 (91.6%) | 0.2067 (60.4%) | 0.2476 (79.0%) |
| 4× | 0.2986 (83.5%) | 0.2990 (82.8%) | 0.1432 (41.8%) | 0.2120 (67.6%) |

[Download the scores, precision, recall and mask counts (CSV)](benchmark_cells.csv)

**How to read the curves.** Each point averages the F1 scores of eight recordings, giving each recording equal weight. We used the original movie once and averaged three noise draws per recording at each other level. Shading spans the lowest and highest eight-recording means across draws. F1 can rise slightly above its baseline when fewer unmatched detections offset a loss in matches.

<details>
<summary>Ground truth and detections at all seven noise levels</summary>

Each panel uses the same area per mask. The left circle represents all 2,658 annotated cells (GT). The right circle represents the masks selected by the method. Their overlap counts one-to-one matches. Counts are totals over recordings, averaged over draws and rounded. Unmatched detections can include unannotated cells and masks that only partly overlap an annotation.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/benchmark_cells_overlap_dark.svg">
  <img src="images/benchmark_cells_overlap.svg" alt="Missed annotations, matches and unmatched detections for every setting and noise level. At 4×, neoSoma matched 538 masks with Both and 486 with Auto, Suite2p matched 174 and CaImAn 336. Counts for every panel are in the CSV.">
</picture>

</details>

### Recordings and scoring

We used 13 labeled [Neurofinder training recordings](https://github.com/codeneuro/neurofinder#datasets). We selected the original detector settings on the movies from UCL (01), Columbia (03) and Harvard (04). We then reran neoSoma with polarity fixed to Both, keeping the other settings and inputs unchanged. The evaluation set comprised eight Janelia recordings (00.00–00.05 and 02.00–02.01). Each method received the same registered movies in approximately one-second bins and a single diameter per recording, the median equivalent circular diameter of the GT masks.

We matched selected masks to GT masks one to one at pixel intersection over union (IoU) ≥ 0.50, maximizing the number of matches and breaking ties by total IoU. For each recording and draw, F1 equals twice the match count divided by the sum of the selected and annotated mask counts. For neoSoma we scored the full detection contour, including the extra outline pixels that carry no fluorescence weight.

### Detector and classifier settings

Detector settings and selection thresholds stayed fixed across noise levels. We trained the evaluation classifiers for neoSoma and Suite2p on original and simulated movies from the five recordings at the three development sites. **Both and Auto used the same neoSoma classifier, trained on Auto candidates.** The app’s bundled classifier was trained on all 13 recordings and was excluded from this evaluation. CaImAn used its bundled CNN throughout.

Auto selected the bright and activity search on every evaluation movie. Both also searched for dark contours. These recordings therefore do not test fields where Auto would switch to dark contours alone.

| Method | Candidate generation | Selection |
|---|---|---|
| neoSoma (beta), v0.9.5 | Both or Auto polarity, threshold 3.5, decay 1 bin | neoSoma score ≥ 0.30 |
| Suite2p 1.1.0 | sparsery, threshold scaling 0.45, temporal high-pass 100, PCA and soma cropping off | Retrained Suite2p score > 0.70 |
| CaImAn 1.13.2 | Patch CNMF with full-field refit, mask threshold 0.25 | Spatial correlation, component SNR and pretrained CNN with high thresholds 0.90, 4 and 0.50 |

**Noise model.** Level 0 is the original movie. The multiplier specifies the added shot-noise standard deviation at a reference brightness, relative to an estimate from consecutive frames. The simulation models Poisson arrivals, variable photomultiplier (PMT) gain, stray light, amplifier noise and blur along alternating scan lines. It preserves signed pixel values. The multiplier cannot be translated directly into an instrument gain or a measured signal-to-noise ratio.

**Scope.** This is a retrospective CPU comparison of mask accuracy at one evaluation site. The recordings had been inspected during earlier algorithm development. Results may depend on annotation style, preprocessing and noise model. The three draws measure variation from the simulation within the same recordings.

## NeoSoma cell detection on Neurofinder

The original CPU benchmarks below were run in the public neo2p v0.9.0 checkout on 2026-12-10, before the changes were ported onto v0.9.3 for v0.9.4. The v0.9.0 detector and its revised working build processed identical full fields from the Neurofinder training archives. We used 00.00 during development and fixed the detector before evaluating 01.00 and 03.00. Each arrow gives the old and new result. [Original v0.9.0 baseline](https://github.com/rysk-t/neo2p/commit/3111393) · [Recordings, labels and contributing labs](https://github.com/codeneuro/neurofinder#datasets)

| Recording | Labeled cells | Matches at IoU ≥ 0.5 | Unmatched predictions | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| 00.00, development | 330 | 55 → 65 | 375 → 346 | .128 → .158 | .167 → .197 | .145 → .175 |
| 01.00 | 345 | 78 → 115 | 218 → 175 | .264 → .397 | .226 → .333 | .243 → .362 |
| 03.00 | 621 | 11 → 14 | 320 → 289 | .033 → .046 | .018 → .023 | .023 → .030 |

A match requires at least 50% intersection over union of the predicted and reference masks. We maximize the number of one-to-one matches, breaking ties by overlap. At IoU ≥ 0.3 the F1 values were .237 → .286, .596 → .655 and .071 → .071 in the same order. Using a centroid distance of at most 5 px instead, F1 was .261 → .308, .621 → .624 and .074 → .067. On 01.00 the gain is chiefly in mask overlap. On 03.00, 602 of 621 reference masks were darker on average than their local 19 × 19 pixel background; this field remains difficult for NeoSoma.

Both executables used diameter 12 px, threshold 3.5, decay 1 bin and six threads. Consecutive TIFF frames were averaged in groups of 7 at 7 Hz for 00.00 and 8 at 7.5 Hz for 01.00 and 03.00. This gives 432, 281 and 281 bins respectively, omitting the last two frames from each 7.5 Hz recording. On a Ryzen 5 9600X, the median detector time on 00.00 was 0.8 → 1.3 s over five runs per build with alternating run order. This timing covers detection on an already binned movie.

Across six local synthetic conditions (heterogeneous illumination, independent noise, dark, motion-only, scan-warp and alternating), both builds recovered all 957 labeled cell instances at IoU ≥ 0.5. Unmatched predictions fell from 31 to 5. Different conditions reuse some simulated cell layouts. The real recordings above provide a separate measure of generalization.

To reproduce the real-data comparison, download the three training ZIPs, install NumPy, SciPy and tifffile, and use a new output directory. The script writes the binned movies, both sets of ROI outputs and `summary.json`. [Comparison script](../tools/compare_neosoma.py)

```sh
python tools/compare_neosoma.py --before OLD/neo2p --after NEW/neo2p --out RESULTS neurofinder.00.00.zip neurofinder.01.00.zip neurofinder.03.00.zip
```

### Analog PMT simulation

We ran the same two CPU builds on a noiseless synthetic field with 66 labeled cells, spatially varying illumination and time-varying neuropil fluorescence. The field was 256 × 256 at 30 Hz for 40 seconds. We binned 30 consecutive frames, omitting the two invalid frames from their respective bins. All three scenes use the same cells, calcium transients and background. The original has a bright static soma component. Subtracting that component leaves activity alone; subtracting 1.5 times the component gives a dark resting soma with positive calcium transients. All intensities stayed positive.

The light level is the median expected number of detected signal photoelectrons per background pixel per raw frame. We simulated independent Poisson photoelectron and dark counts, then a random charge for each electron with mean 1 and variance 0.2 (gamma distribution). This gives an excess noise factor of 1.2, a representative analog PMT value. The assumed dark rate was 0.0001 electrons per pixel dwell and additive electronic noise was 0.2 electrons RMS per dwell. We used linear readout with no ADC clipping. For independent samples the count and charge distributions sum exactly within a bin. The light levels, dark rate, electronic noise and scan response are simulation settings; the microscope's absolute electron scale is uncalibrated. [Hamamatsu PMT noise model](https://hub.hamamatsu.com/us/en/technical-notes/pmts/head-on-pmt-product-selection.html)

Each entry is old → revised mean F1 for one-to-one mask matches at IoU ≥ 0.5. We paired the noisy movie across builds and used five noise seeds per condition (8301–8305). These repeats measure noise variation in one field. Detector settings were fixed at diameter 8 px, threshold 3.5 and decay 1 bin.

| Background photoelectrons/pixel/frame | Bright resting soma | Activity alone | Dark resting soma |
|---:|---:|---:|---:|
| 1.00 | .947 → .993 | .490 → .605 | .549 → .647 |
| 0.30 | .982 → .994 | .345 → .425 | .412 → .455 |
| 0.10 | .998 → .998 | .162 → .195 | .175 → .223 |
| 0.03 | .126 → .132 | .047 → .058 | .041 → .047 |
| 0.01 | .000 → .006 | .000 → .000 | .000 → .000 |

![NeoSoma F1 across five light levels, with the range across five noise seeds](images/neosoma_pmt.svg)

At 0.3 electrons, the activity-only scene averaged 15.0 → 18.4 matched cells and 5.6 → 2.0 unmatched predictions. Across the five seeds the revised F1 ranged from .366 to .472. Changing only the excess noise factor to 1 (fixed pulse charge) gave F1 .350 → .456. In a separate sensitivity run with variable gain and a first-order scan response retaining half the preceding sample, F1 was .325 → .435, but unmatched predictions rose to 23.6 → 12.4. Here the filter acts on the charge before electronic noise and reverses direction on alternate rows. These two controls use the same interior photoelectron counts and electronic noise draws as the primary run.

To apply the PMT simulation to a supplied fixture, put `truth.npy` (noiseless frame × row × column), `roi_masks.npy` (cell × row × column) and `valid.npy` (frame) in one directory. The script writes masks and per-seed scores to a new output directory. Use `--excess 1` for the fixed-gain control or `--line-memory 0.5` for the scan response. [PMT comparison script](../tools/compare_neosoma_pmt.py)

```sh
python tools/compare_neosoma_pmt.py FIXTURE --before OLD/neo2p --after NEW/neo2p --out PMT_RESULTS
```

The reported scenes use the `neo2p-detection-heterogeneous-v1` fixture. The following commands recreate its 66-cell layout in the development checkout, which includes the heterogeneous-scene generator. From that single fixture, `--scene activity-only` and `--scene dark-soma` use its saved cell footprints and illumination pattern to subtract 12 or 18 times the footprint from each soma pixel. The three runs preserve the same latent activity, cell masks, and frame validity.

```sh
neo2p_denoise_test --export-one MOTION_FIXTURE motion-only 256 1200 6
python tools/denoise_detection_bench.py generate MOTION_FIXTURE HETEROGENEOUS
python tools/compare_neosoma_pmt.py HETEROGENEOUS --scene activity-only --before OLD/neo2p --after NEW/neo2p --out PMT_ACTIVITY
python tools/compare_neosoma_pmt.py HETEROGENEOUS --scene dark-soma --before OLD/neo2p --after NEW/neo2p --out PMT_DARK
```

### Resonant scan direction and PMT amplifier bandwidth

A bandwidth-limited amplifier spreads a brief PMT pulse into subsequent samples along the fast scan axis. This affects the mean image and correlates the shot noise of neighboring pixels. We used the existing first-order scan response with either a unidirectional or a bidirectional raster. In the bidirectional case, the tail points right on even rows and left on odd rows. Each line has its own warm-up at the entry intensity. Electronic noise added after the amplifier remains independent. [Experimental discussion of amplifier bandwidth and pixel dwell](https://doi.org/10.1038/s41598-026-45224-7)

Set `--amp-tau-px` to the amplifier time constant divided by the pixel dwell time. At each sample the previous output has weight `a = exp(-1 / tau_px)`, and the new charge has weight `1 - a`. A time constant of 0 disables the response. At 0.5 and 1 dwell, 13.5% and 36.8% of an impulse, respectively, fall in the subsequent pixels combined. For a single-pole analog amplifier with known −3 dB bandwidth and dwell, use `tau_px = 1 / (2π × bandwidth_Hz × dwell_seconds)`. This discrete model assumes constant dwell and a linear readout. Actual resonant scan speed varies across the line, so the figures below describe a sensitivity test at one dwell time.

We held the v0.9.4 detector fixed across three time constants and paired five noise seeds on the same 66-cell field. Both detection and independent waveform extraction used the same amplifier setting. Matches required mask IoU ≥ 0.5. The last column counts those matches whose extracted waveform also had Pearson r ≥ 0.5 with the known calcium trace. The table shows means across seeds for the dark resting scene with dark-core detection enabled.

| Background photoelectrons/pixel/frame | Time constant (pixel dwells) | Mask F1 | Matched masks | Unmatched predictions | Cells meeting both criteria |
|---:|---:|---:|---:|---:|---:|
| 0.30 | 0 | .913 | 56.0 | 0.6 | 34.2 |
| 0.30 | 0.5 | .917 | 57.4 | 1.8 | 37.0 |
| 0.30 | 1 | .866 | 55.4 | 6.6 | 35.8 |
| 0.10 | 0 | .345 | 16.6 | 13.8 | 9.6 |
| 0.10 | 0.5 | .393 | 20.6 | 18.2 | 10.2 |
| 0.10 | 1 | .430 | 23.8 | 20.8 | 11.0 |

At 0.30 photoelectrons, the change in dark-core F1 between 0 and 0.5 dwell varied in sign across seeds. At 1 dwell F1 fell on all five seeds and each run added four to eight unmatched predictions. The bright resting control matched all 66 cells at all three time constants, but its mean unmatched count rose from 0.8 to 1.8 to 5.2. In the activity-only control, unmatched counts rose from 2.0 to 4.8 to 11.8 (F1 .425, .457, .444). The 0.10 dark scene gained both matches and unmatched predictions.

Run this command for each time constant, using a new output directory each time. Replacing `dark-soma` with `original` or `activity-only` selects a control. `--scan-mode unidirectional` runs every line from left to right.

```sh
python tools/compare_neosoma_pmt.py HETEROGENEOUS --before EXE --after EXE --scene dark-soma --after-dark-cores --waveforms --light 0.3 0.1 --amp-tau-px 0.5 --scan-mode bidirectional --out PMT_TAU_05
```

### Dark soma cores in the mean image

On Neurofinder 03.00 we supplied each of the 621 rounded reference centroids to the existing detector as a diagnostic. With both branches and the usual overlap filtering, 89 ROIs survived and 86 matched at IoU ≥ 0.5. Tested independently, the bright anatomical branch matched just one. Its contrast had the wrong sign at 503 centers and fell below the surrounding texture threshold at another 114. Reversing the sign of the mean for that branch at the same known centers yielded 401 accepted masks and 396 matches. These experiments used annotation coordinates only to isolate the contour problem.

The v0.9.4 candidate’s `--soma-dark-cores` option finds enclosed depressions at the selected soma diameter after the bright and activity branches have run. It divides center-to-surround contrast by local noise, scores the peaks on the same robust Z scale as bright anatomical peaks, and builds a connected contour around each accepted center. Pixels in accepted bright and activity ROIs are excluded when estimating the local background and checking whether the dark core ends in multiple directions.

The table compares the same v0.9.4 executable with dark cores off → on. All fields used diameter 12 px, threshold 3.5, decay 1 bin, approximately one second per bin and six CPU threads. Each mask match requires one-to-one IoU ≥ 0.5. The last column counts independent one-to-one centroid matches. All five fields had already been scored during development by the time the robust Z and exclusion revisions were evaluated. [Neurofinder training data](https://github.com/codeneuro/neurofinder#datasets)

| Recording | Labeled cells | Matched masks | Unmatched predictions | Precision | Recall | F1 | Centers within 5 px |
|---|---:|---:|---:|---:|---:|---:|---:|
| 00.00 | 330 | 65 → 72 | 346 → 399 | .158 → .153 | .197 → .218 | .175 → .180 | 114 → 131 |
| 01.00 | 345 | 115 → 115 | 175 → 211 | .397 → .353 | .333 → .333 | .362 → .343 | 198 → 205 |
| 02.00 | 197 | 134 → 134 | 187 → 274 | .417 → .328 | .680 → .680 | .517 → .443 | 167 → 170 |
| 03.00 | 621 | 14 → 102 | 289 → 290 | .046 → .260 | .023 → .164 | .030 → .201 | 31 → 119 |
| 04.00 | 235 | 78 → 78 | 470 → 499 | .142 → .135 | .332 → .332 | .199 → .192 | 109 → 110 |

![Same 132 × 132 px crop from the Neurofinder 03.00 mean image with reference masks in cyan, default predictions in orange and added dark-core predictions in green](images/neosoma-dark-cores-03.png)

On the full 03.00 field, 88 of the 89 added masks matched. The earlier dark-core implementation added 319 masks here, with 294 additional matches and an overall F1 of .496. At the same threshold, the revised scoring and exclusion rules recover fewer annotated cells on this field. On 01.00, 02.00 and 04.00, enabling dark cores adds unmatched predictions without increasing the matched count. The option defaults to off.

Median detector time on 03.00 was 0.6 s off and 0.7 s on across five runs per mode in alternating order (already binned video, Ryzen 5 9600X, reported to 0.1 s). On the six synthetic conditions listed above, both modes matched all 957 labeled instances, with 5 → 11 unmatched predictions.

**Active-cell annotations on another recording of the same field.** We also scored the motion-corrected N.03.00.test recording against the distributed CaImAn consensus masks. The annotators selected active neurons. Nine high-pass image patches aligned with the 03.00 development field at consistent offsets (correlations .87–.96), indicating the same anatomical field. We used all 180 masks in the distributed file (the paper lists 178) and 321 complete seven-frame bins. At diameter 12 px, mask matches were 11 → 12, unmatched predictions 299 → 389, F1 .045 → .041 and center matches 43 → 56. Unmatched predictions can include cells outside the active-cell annotation target. [N.03.00.test data and projections](https://users.flatironinstitute.org/~neuro/caiman_paper/N.03.00.t.html) · [CaImAn annotation protocol](https://doi.org/10.7554/eLife.38173)

The dataset page lists a radius of 12. With the neoSoma diameter set to 24 px in a separate sensitivity check, 67 masks matched in both modes and F1 was .464 → .459. The distributed masks had a median area of 246 px², equivalent to a circular diameter of 17.7 px. Here the choice of diameter had a larger effect than enabling dark cores.

**Waveform checks on Neurofinder 03.00.** For the 88 added matches we compared the weighted trace from even checkerboard pixels in the prediction with the uniformly weighted trace from odd pixels in the annotation. Each trace used its own parity of a local background annulus (1.25–2.5 soma radii, coefficient 0.7), excluding all reference and predicted pixels from both modes. Median Pearson r was .760, with 85/88 at r ≥ .5. Shared biological activity and background fluctuations can contribute to agreement within this movie. Neurofinder provides spatial annotations only.

We also predicted the odd-pixel reference trace from the even-pixel background, fitting the intercept and slope on one contiguous half of the movie and testing on the other, then swapping halves. Adding the even-pixel ROI trace as a second predictor reduced the combined held-out squared error for all 88 additional matches, by a median 61%. The masks themselves used the full movie. Native extraction also handles overlapping masks, so adding neighbors can change an existing contour’s extraction weights.

**PMT simulation with known waveforms.** The following results use the dark resting scene with 66 cells. Each row averages five paired noise seeds on one layout. The detector and native trace extraction used independent noise realizations of the same underlying activity. The last column counts cells meeting both the spatial criterion (IoU ≥ .5) and the waveform criterion (Pearson r ≥ .5 between extracted F − 0.7 Fneu and the known calcium trace).

| Background photoelectrons per pixel per raw frame | Matched masks, off → on | Unmatched predictions, off → on | Mask F1, off → on | Cells meeting both criteria, off → on |
|---|---:|---:|---:|---:|
| 1.00 | 32.2 → 63.6 | 1.2 → 1.2 | .647 → .972 | 32.2 → 49.8 |
| 0.30 | 19.6 → 56.0 | 0.4 → 0.6 | .455 → .913 | 19.6 → 34.2 |
| 0.10 | 8.4 → 16.6 | 0.6 → 13.8 | .223 → .345 | 8.4 → 9.6 |
| 0.03 | 1.6 → 1.6 | 0.6 → 0.6 | .047 → .047 | 1.6 → 1.6 |
| 0.01 | 0.0 → 0.0 | 0.4 → 0.4 | .000 → .000 | 0.0 → 0.0 |

At 0.30 photoelectrons, the earlier dark-core implementation reached mask F1 .722 and recovered 26.6 cells meeting both criteria. The revised option reached .913 and 34.2. Across the five seeds, 98/98 matched cells with the option off and 171/280 with it on passed the waveform criterion (100% and 61%). Median r among matched cells was .928 and .636, respectively. The revised option matched an average 9.6 of the 11 weakest-amplitude cells, with 1.4 meeting both criteria. Bright-scene mask F1 was the same off and on at all five levels. In the activity-only scene, at 1.00 photoelectron the mean number of unmatched predictions rose from 3.6 to 3.8 (F1 .605 → .604). The other four levels gave the same F1 in both modes.

To reproduce the comparison, point both binary arguments at the same build. The PMT waveform trial also needs `calcium.npy` from the fixture, shaped as cell × raw frame. The real-data script records matched-pair trace correlations in `summary.json`.

```sh
python tools/compare_neosoma.py --before EXE --after EXE --after-dark-cores --split-traces --out REAL_RESULTS neurofinder.03.00.zip
python tools/compare_neosoma_pmt.py HETEROGENEOUS --scene dark-soma --light 0.3 --before EXE --after EXE --after-dark-cores --waveforms --out PMT_WAVES
```
