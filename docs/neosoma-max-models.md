# The models of neoSoma CNN Max: Max 1.0N and Max 1.1ribo-beta

[日本語](neosoma-max-models.ja.md) · [Using neoSoma CNN 1.0 Max](neosoma-max.md) · [Detection accuracy of Max 1.0](neosoma-max-detection.md) · [Application](../README.md)

Since v0.9.7 the detector `neosoma-residual-cnn` (**neoSoma CNN 1.0 Max** in the viewer) has three models to choose from. The weights of all three are built into neo2p. CNN stands for convolutional neural network.

| Model | ID | What it is |
|---|---|---|
| Max 1.0 | `max-1.0` | **The default.** The neoSoma CNN 1.0 Max of v0.9.6 and earlier: the same weights and the same detections. |
| Max 1.0N | `max-1.0n` | The network of Max 1.0 with weights trained also on images with added imaging noise. For noisy recordings. |
| Max 1.1ribo-beta | `max-1.1ribo-beta` | **Experimental.** Another network, which chooses the magnification of its input itself. Ribo recordings were also used to train it. |

Ribo means the recordings made with a calcium sensor confined to the cell body (ribo-GCaMP) in the dataset of the Suite2p paper.

**The built-in weights of Max 1.0N and Max 1.1ribo-beta have no independent evaluation.** Both were trained on 40 recordings, which include the 14 recordings of the final test of Max 1.0. Every number below belongs to other weights, made the same way from the 26 development recordings alone (the 26-recording weights). Whether the built-in weights (the 40-recording weights) are better or worse than those has not been measured.

## Choosing a model

- **Viewer**: in **Signal Extraction → Detection** or in **Quick config**, choose **neoSoma CNN 1.0 Max**, then the model in **Model** below it.
- **CLI**: `--detector neosoma-residual-cnn --max-model max-1.0n` (or `max-1.1ribo-beta`), with `--run` and with `--detect`.
- **Python**: `neo2p.run(..., detector="neosoma-residual-cnn", max_model="max-1.0n")`, and the same in `neo2p.detect(...)`. Python detects with the neo2p executable.

```sh
neo2p --run movie.tif OUTDIR --fs 30 --detector neosoma-residual-cnn --max-model max-1.0n
neo2p --detect BINS.npy OUT --detector neosoma-residual-cnn --max-model max-1.1ribo-beta --cnn-device gpu
```

Without `--max-model` the model is Max 1.0. `ops.json` (`detect.json` for a detection alone) records the model in `max_model`. The entry is not written for Max 1.0, so the output of Max 1.0 is that of v0.9.6. Presets and **History → Use these settings** restore the model too.

All three need the same input: 32 or more bins of about one second, a detection area of 96 × 96 pixels or more, and the automatic bin width (no `--bin`). Bins without a value are handled as for Max 1.0 ([Using neoSoma CNN 1.0 Max](neosoma-max.md#fixed-processing-and-results)).

| | Max 1.0 | Max 1.0N | Max 1.1ribo-beta |
|---|---|---|---|
| External weights (`--cnn-weights`) | yes | no (built-in only) | yes (a file converted for Max 1.1 only) |
| Matching the cell diameter (`--cnn-match-diameter`) | yes | yes | no (it chooses its magnification itself) |
| Default device | CPU | CPU | CPU |
| Runs on the GPU (OpenCL) | the encoder | the encoder | the whole network |
| SHA-256 of the built-in weights | `f008ae30…8497f` | `8ac62c93…34bbf` | `921d77cf…2aa7b` |

`cnn_weights_sha256` in `ops.json` and `detect.json` has the whole SHA-256.

## What has been measured, and what has not

F1 is the harmonic mean of precision (the share of detections that match a labelled cell) and recall (the share of labelled cells that were detected). The overlap of two masks is the number of pixels they share divided by the number of pixels in either (intersection over union, IoU).

### Max 1.0N

**Measured (the 26-recording weights)**

On the 14 recordings of the final test of Max 1.0 (10 animals, 4,242 manually labelled cells, no Ribo recording). F1 was computed for each recording with an overlap of 0.50 or more counting as a match, averaged within each site, and the three sites (Allen, Janelia, UCL) were then averaged with equal weight. "2×" and "4×" give the factor on the standard deviation of the shot noise added to the one-second bins; each is the mean of three repeats.

| Weights | No added noise | 2× | 4× |
|---|---:|---:|---:|
| Max 1.0 (product) | 0.7005 | 0.6239 | 0.5490 |
| Max 1.0N, 26-recording weights | 0.6929 | 0.6963 | 0.6426 |

- Without added noise Max 1.0 was higher (by 0.0076); with added noise Max 1.0N was higher.
- These 14 recordings had already been scored in the final test of Max 1.0, and the four Janelia recordings and the one UCL recording are of one animal each. This is not a check on new data.

On the benchmark of Fig. 5 of the Suite2p paper (the whole of Ribo recording 3, four planes, the paper's synthetic condition, F1 counted as in the paper), **Max 1.0 was higher.** Both ran with a diameter of 8 pixels, which enlarges the input 1.5 times (`--cnn-match-diameter`).

| Weights | F1 as the paper counts it |
|---|---:|
| Max 1.0 (product) | 0.761 |
| Max 1.0N, 26-recording weights | 0.739 |

The labels of this recording were not made by people: they are pseudo ground truth made with Cellpose-SAM. One animal, one recording, one random seed. Counting all the pseudo ground truth masks at the stricter overlap of 0.65, Max 1.0N was lower as well (0.372 against 0.459).

**Not measured**

- The accuracy of the built-in weights (the 40-recording weights). The final 14 recordings were used to train them, so a score on those recordings would say nothing about accuracy.
- The effect on recordings that are noisy by themselves. "2×" and "4×" above are the same recordings with noise added by calculation.
- For both the 26-recording and the 40-recording weights: accuracy at new sites and in new animals.

**Checked (the built-in weights)**: that the detection of neo2p agrees with the research implementation (on two development recordings, 247 of 257 and 248 of 256 masks identical in every pixel, the others paired at an overlap of 0.50 or more; scores within 0.0014), and that it runs on the CPU and on the GPU. This checks that the calculation is the same, not the accuracy.

### Max 1.1ribo-beta

**Measured (the 26-recording weights)**

On the benchmark of Fig. 5 of the Suite2p paper (the whole of Ribo recording 3, four planes, the paper's synthetic condition).

| Method | F1 as the paper counts it |
|---|---:|
| Max 1.1ribo-beta, 26-recording weights | 0.855 |
| Suite2p (the paper's settings) | 0.676 |

- **The labels were not made by people: they are pseudo ground truth made with Cellpose-SAM.**
- **The model was trained on Ribo recording 2, of another animal, with pseudo ground truth made the same way.** The labels of the test and of the training come from the same procedure, so this difference does not show that the model is ahead by as much on other recordings or against manual labels.
- One animal, one recording, one random seed.

On the 14 recordings of the final test of Max 1.0 (no Ribo recording, manual labels), **it was below Max 1.0.**

| Weights | F1, mean of the three sites (overlap 0.50 or more, no added noise) |
|---|---:|
| Max 1.0 (product) | 0.7005 |
| Max 1.1ribo-beta, 26-recording weights | 0.6217 |

Max 1.0 was higher on 13 of the 14 recordings.

**Not measured**

- The accuracy of the built-in weights (the 40-recording weights), for the same reason as for Max 1.0N.
- Accuracy on Ribo recordings with manual labels.
- Accuracy at new sites and in new animals.

**Checked (the built-in weights)**: the detection of neo2p against the research implementation (run on a GPU) on six recordings. All six were used for training, so this checks that the calculation is the same, not the accuracy.

- The CPU and the GPU (OpenCL) of neo2p gave the same result, in every pixel and every score, on all four recordings on which they were compared.
- On the four recordings for which neo2p and the research implementation arrived at the same image size for the chosen magnification, the numbers of masks were 268 and 268, 255 and 255, 448 and 450, 901 and 902. Every mask of neo2p was paired with one of the research implementation at an overlap of 0.50 or more, 91 to 95% were identical in every pixel, and the scores were within 0.0064.
- On the other two the chosen magnifications differed slightly (1.158 against 1.173, 0.996 against 1.011), and the numbers of masks were 307 and 300 (294 paired) and 163 and 157 (155 paired). The research implementation differs from itself by about as much when it runs the same recording on its CPU and on its GPU (1.162 against 1.173, 307 and 300, 295 paired).

The magnification follows continuously from the sums of the scores. In a recording where it falls between two magnifications with nearly equal sums, small differences in rounding move it a little, and the pixels of the masks with it. The CPU and the GPU of neo2p give the same result, but between Windows and macOS, or Intel and Apple silicon, the result of such a recording can differ a little. Three of the summary images use a local normalisation, which the research implementation computes with single-precision cumulative sums: where the brightness varies little, its values differ from those of neo2p (which are closer to the calculation in double precision).

### Which one to use

- Normally stay with **Max 1.0**: it scored highest in the test with manual labels.
- **Max 1.0N** is an option to try on noisy recordings in which Max 1.0 misses many cells.
- **Max 1.1ribo-beta** is an experimental option to try on recordings of sensors confined to the cell body, or with cells far from 12 pixels in size. "beta" says that its evaluation is as limited as described above.

## What Max 1.1ribo-beta does

1. **Summary images.** From the one-second bins it makes 26 images: the mean, the maximum, the variation, correlations with nearby pixels, the size of activity and others.
2. **Choosing the magnification.** It tries the image at 0.35, 0.5, 0.71, 1, 1.41, 2, 2.83 and 4 times its size, leaving out the magnifications at which the shorter side would be below 48 pixels or the image above 1.6 million pixels. At each it runs one view and sums the scores of the detections. The magnifications whose sum exceeds 90% of the largest are averaged on a logarithmic scale, weighted by the excess, and that magnification is used.
3. **Detection.** At that magnification it averages eight views (rotations and flips). The network gives the probability of a cell centre and a mask for each centre. Centres with a probability of 0.35 or more are kept. In order of score (the centre probability times the square root of the mask quality), a candidate is dropped when its overlap with an accepted mask exceeds 0.4, or when more than 70% of the smaller of the two is shared.
4. **Output.** The masks are returned to the original pixels. `stat.json` and `stat.npy` have the entries of Max 1.0; `residual_score` is the score above.

The given diameter (`--diameter`) is not used to choose the magnification, only for the ROI statistics (`aspect_ratio` and others). `ops.json` and `detect.json` record the magnification (`cnn_scale`), the size of the image at it (`cnn_grid`), and the number of detections and the sum of scores at each magnification tried (`cnn_scan`). With `--cnn-diagnostics`, a detection alone also saves the 26 summary images (`maps.npy`) and the centre probability (`center.npy`).

**Time.** It tries several magnifications and makes the summary images again for each, which takes longer than Max 1.0. A detection alone on 299 bins of 512 × 512 pixels (`neo2p --detect` from start to exit) took 26 s on the CPU and 18 s with the GPU, on a PC with a Ryzen 5 9600X and a GeForce RTX 4070 SUPER (Max 1.0 on the same recording: 15 s on the CPU, 3.5 s with the GPU). On 771 bins of 487 × 487 pixels it took about 60 s on either. The GPU speeds up the network only: the summary images are made on the CPU, so the difference is small for a recording with many bins. Each value is of one run.

**Memory.** A recording that is enlarged a lot needs several GB for the intermediate results of the network. When there is not enough, the detection stops before it starts and says why.

## Training data

The distribution contains the weights (arrays of numbers) only: no training movie, no label mask, no code or weights of others. [NOTICE.md](../NOTICE.md) has the sources and their licenses.

| | Max 1.0N | Max 1.1ribo-beta |
|---|---|---|
| Recordings with manual labels | 40 recordings of 28 animals (20 of Neurofinder, 20 of the Allen Brain Observatory) | the same 40 |
| Auxiliary labels | none | two planes of Ribo recording 2, with pseudo ground truth made with Cellpose-SAM, not by people |
| Pretraining on movies without labels | 39 animals (26 of the Allen Brain Observatory, 6 of DANDI 000168, 6 of DANDI 000483, 1 of the PatchWarp data) | none |
| Noise | imaging noise added to half of the training crops | noise, blur and coarse pixels added to part of the training images |

The 40 recordings are the 26 that Max 1.0 was trained on and the 14 of the [final test of Max 1.0](neosoma-max-detection.md). The weights of Max 1.0 and the results of that test are unchanged.

## Size of the distribution

The two sets of weights are about 9.0 MB together (2,838,324 bytes for Max 1.0N, 6,128,452 bytes for Max 1.1ribo-beta), and both `neo2p` and `neo2p-view` contain them.
