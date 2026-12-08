# Benchmark

Measured on 2026-12-08 and 09 with neo2p v0.9.0 (the Windows download) on two public recordings and one Windows PC. Each time is the median of three runs (the file cache warm), all cores.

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

Each bar is in two parts: the motion correction, and the writing of the corrected movie. suite2p cannot correct without writing: it first converts the TIFFs to its binary (the second part: the command's time less its `registration` time), then corrects the binary in place (the first part, which includes writing the corrected frames back). neo2p writes the corrected movie (`data.bin`) only when asked (`--data-bin`), which an ordinary run does not; that part is drawn dashed and left out of the time at the tip. It is the difference between neo2p's pass with `data.bin` and the same pass of an ordinary run (the stages, below); neo2p's first part is the rest of its command: the motion measured, the frames corrected and binned, and the recordings opened.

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

## The stages of a run

`neo2p --run` of the same recordings with neo2p's motion table from above (`--mc file`), the default settings otherwise, no `data.bin`. The default settings are not tuned for these recordings, so the detection is a measure of time here, not a checked result.

| stage, seconds | recording 1 | recording 2 |
|---|---|---|
| motion table read | 1.2 | 0.3 |
| the pass: the frames corrected and binned for the detection | 21.7 | 3.5 |
| detection | 49.9 | 3.3 |
| traces (the recording read again) | 30.7 | 7.6 |
| spike deconvolution | 0.5 | 0.3 |
| the rest (the recordings opened, the scan direction checked, the results written) | 9.7 | 2.0 |
| **whole run** | **113.7** (112.7 to 124.4) | **17.0** (16.8 to 17.1) |
| ROIs found (cells) | 19813 (17642) | 3225 (401) |

## Making these again

- Motion correction: `python tools/compare_mc_suite2p.py FOLDER WORK --fs FS --neo2p PATH/neo2p` in the Python environment where suite2p 1.1.0 is installed, FOLDER holding the recording's TIFFs (FS 7.65 and 29.965): once with `--skip-suite2p` and once each with `--skip-neo2p --suite2p-device cuda` / `cpu`, in turn, three rounds.
- The stages: `neo2p --run FOLDER OUTDIR --fs FS --mc file --motion-file MOTION.json`, MOTION.json being the motion table a neo2p comparison run wrote; the times are at the end of `OUTDIR/run.txt`.
- The charts in `docs/images/` summarize the measurements in the tables above (`python tools/plot_benchmark.py`).
