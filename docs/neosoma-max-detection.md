# Detection accuracy of neoSoma CNN 1.0 Max: final test on 14 recordings

[日本語](neosoma-max-detection.ja.md) · [Using Max](neosoma-max.md) · [Counts by recording (CSV)](neosoma-max-detection.csv)

This page reports one test of neoSoma CNN 1.0 Max ("Max" below) with its default detection settings on 14 two-photon calcium movies that were not used to train it (10 mice, 4,242 reference masks). neoSoma CNN 1.0 Light ("Light"), which is also built into neo2p, was run on the same input. The conditions were fixed before the movies and reference masks were opened. Neither the models nor the settings were changed after the result.

Only cell detection is covered here. Registration (motion correction), trace extraction and spike inference are not part of this test.

## Datasets

| Source and recordings | Recordings | Mice | Masks | Brain region, indicator | Depth (µm) | Image (pixels) | Spatial sampling | Acquisition fps | One-second bins |
|---|---:|---:|---:|---|---|---|---|---:|---:|
| [Allen Brain Observatory](https://brain-map.org/our-research/circuits-behavior/visual-coding) | 9 | 8 | 2,426 | Primary visual cortex (VISp), GCaMP6f | 175, 275 | 487 × 487 cut from 512 × 512 | [about 0.78 µm/pixel](https://pmc.ncbi.nlm.nih.gov/articles/PMC6071196/) | 30 | 769–771 |
| [Neurofinder](https://github.com/codeneuro/neurofinder#datasets) Janelia 00.08–00.11 | 4 | 1 | 1,693 | Primary somatosensory cortex (vS1), GCaMP6s | 199, 227, 270, 306 | 512 × 512 | about 0.87 µm/pixel | 7 | 415–476 |
| [Neurofinder](https://github.com/codeneuro/neurofinder#datasets) UCL 01.01.test | 1 | 1 | 123 | Primary visual cortex (V1), GCaMP6s | 200 | 512 × 512 | 1.25 µm/pixel | 7.5 | 666 |

All recordings are from awake, head-fixed mice. The region, indicator, depth and frame rate come from each recording's `info.json` for Neurofinder and from the [experiment metadata (JSON)](https://allen-brain-observatory.s3.us-west-2.amazonaws.com/visual-coding-2p/ophys_experiments.json) for Allen. The spatial sampling is converted from `pixels-per-micron` in `info.json` (1.15 and 0.8) for Neurofinder, and from a 400 µm field of 512 pixels for Allen.

**Cell types.** In the Allen recordings, Cux2-CreERT2 and Rorb-IRES2-Cre label specific excitatory populations and Emx1-IRES-Cre labels excitatory neurons in general ([Allen's description](https://brain-map.org/our-research/circuits-behavior/visual-coding)). The `info.json` files of Janelia and UCL do not name a cell type. No reference mask carries the type of its cell, and the scoring does not distinguish types.

**Reference masks.** The sources made them in different ways.

- **Allen:** movies from the [public Visual Coding data](https://github.com/AllenInstitute/AllenSDK/wiki/Use-the-Allen-Brain-Observatory-%E2%80%93-Visual-Coding-on-AWS) and masks from [STNeuroNet FinalGT](https://github.com/soltanianzadeh/STNeuroNet/tree/6537096d8b2c05858320703418e2a3e2897be928/Markings/ABO), both covering the same 487 × 487 pixels. The first fifth of the original movie is used, without the last incomplete group of 30 frames.
- **Janelia:** the `regions.json` files published with Neurofinder. Their coordinates were not moved.
- **UCL:** the markings of [STNeuroNet Grader 1](https://github.com/soltanianzadeh/STNeuroNet/wiki/Viewing-Manual-Markings), which are not Neurofinder's own labels. The 504 × 504 markings were put back at the center of the 512 × 512 image. The outer 4 pixels on each side have no markings.

<details>
<summary>Allen experiment IDs, mice and Cre lines</summary>

| Recording | Mouse | Depth (µm) | Cre line | Scored before with Max |
|---|---|---:|---|---|
| ABO-502115959 | 222424 | 175 | Cux2-CreERT2 | |
| ABO-502205092 | 225037 | 175 | Cux2-CreERT2 | yes |
| ABO-502608215 | 225037 | 275 | Cux2-CreERT2 | yes |
| ABO-504637623 | 228378 | 175 | Cux2-CreERT2 | yes |
| ABO-510214538 | 228786 | 275 | Rorb-IRES2-Cre | yes |
| ABO-510514474 | 231584 | 175 | Cux2-CreERT2 | |
| ABO-524691284 | 243293 | 275 | Cux2-CreERT2 | |
| ABO-531006860 | 244898 | 275 | Cux2-CreERT2 | |
| ABO-540684467 | 252174 | 175 | Emx1-IRES-Cre | yes |

A recording ID is the Allen experiment ID with `ABO-` in front. For ABO-504637623 and ABO-531006860 the metadata set `experiment_container.failed` to true. That flag belongs to a group of experiments, and both recordings were kept, as decided when the split was made. The Janelia mouse is an229719 and the UCL mouse is L47.

</details>

## Test conditions

- **Split.** Recordings and mice were assigned before the detector was chosen. Max was trained on 26 other recordings (18 mice) and Light on 17 other recordings (13 mice). None of these recordings or mice is in the test. Max was also pretrained on unlabeled movies of 13 other Allen mice, none of which is in the test.
- **Max.** One set of weights, the release candidate (`max-1.n2pm`, SHA-256 `f008ae30…`), with its default processing: the predictions of eight orientations are averaged and the input is smoothed.
- **Light.** The weights built into the application. Magic wand and the extra search at ±15% were on, as by default. The candidates of the extra search start as **Not a cell** and are not scored.
- **Both.** No cell diameter was given (the default is 12 px), and **Match CNN input to diameter** was off, as by default. No setting depended on the site, and the diameter was not estimated.
- **Runs.** The Windows build (Intel icx) ran `neo2p --detect` once per recording with `--threads 12` and `--cnn-device gpu` (OpenCL). Only these two options differ from the defaults (device: `cpu` for Max, `auto` for Light; number of threads: automatic). By design, Max computes its encoder on the GPU and the prediction of centers and masks on the CPU. In no run did the GPU part fall back to the CPU. Max gave byte-identical output on the CPU and with OpenCL for other inputs, but the two were not compared on these 14 recordings.
- **Input.** One-second averages of the distributed movies. No motion correction or other preprocessing was applied.

**Bin width for UCL.** At 7.5 fps a second is not a whole number of frames. The boundaries are `round(k × 7.5)`, with exact halves rounded to the even number. The bins therefore repeat 8, 7, 7 and 8 frames, 333 bins of each width, and the last five frames are not used. Running the movie itself through `neo2p --run` would use a fixed width of 8 frames for this recording. For Allen and Janelia both ways give the same bins. The protocol fixed beforehand says that bins of 7 and 8 frames alternate. That sentence is wrong. The formula, the code and the bins themselves are as described here.

**Scoring.** IoU is the number of pixels shared by a detection and a reference mask divided by the number of pixels in either. Pairs that reach the IoU limit are matched one to one so that as many pairs as possible are formed. Matched detections are true positives (TP), the remaining detections false positives (FP) and the remaining reference masks false negatives (FN). F1 is `2TP / (labels + detections)`, the harmonic mean of precision and recall. All pixels of a mask are used, over the whole image.

## Results

**The primary measure is the site mean F1.** The F1 of each recording at IoU 0.50 or more is averaged within its site, and the three sites are averaged with equal weight. The pooled F1 is computed from the summed counts of the 14 recordings.

| Measure | IoU limit | Max | Light |
|---|---:|---:|---:|
| **Site mean F1** | 0.50 | **0.7005** | **0.6677** |
| Site mean F1 | 0.65 | 0.5102 | 0.4872 |
| Pooled F1 | 0.50 | 0.7602 | 0.7225 |
| Pooled F1 | 0.65 | 0.6124 | 0.5662 |

At IoU 0.50, Max had the higher F1 in all 14 recordings (by 0.009 to 0.066). At IoU 0.65, Max was higher in 11 recordings and Light in two of Janelia (00.09, 00.10) and in UCL. The difference was not tested statistically.

### Counts (IoU 0.50)

| Detector | Labels | Detections | TP | FP | FN | Precision | Recall | Pooled F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Max | 4,242 | 3,798 | 3,056 | 742 | 1,186 | 0.8046 | 0.7204 | 0.7602 |
| Light | 4,242 | 3,664 | 2,856 | 808 | 1,386 | 0.7795 | 0.6733 | 0.7225 |

### By site

| Site | Detector | TP | FP | FN | Precision | Recall | Mean F1 of the recordings (IoU 0.50) | Same (IoU 0.65) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Allen (9 recordings, 8 mice) | Max | 2,145 | 324 | 281 | 0.8688 | 0.8842 | 0.8765 | 0.8197 |
| Allen (9 recordings, 8 mice) | Light | 1,978 | 295 | 448 | 0.8702 | 0.8153 | 0.8418 | 0.7666 |
| Janelia (4 recordings, 1 mouse) | Max | 811 | 337 | 882 | 0.7064 | 0.4790 | 0.5670 | 0.2765 |
| Janelia (4 recordings, 1 mouse) | Light | 784 | 429 | 909 | 0.6463 | 0.4631 | 0.5367 | 0.2565 |
| UCL (1 recording, 1 mouse) | Max | 100 | 81 | 23 | 0.5525 | 0.8130 | 0.6579 | 0.4342 |
| UCL (1 recording, 1 mouse) | Light | 94 | 84 | 29 | 0.5281 | 0.7642 | 0.6246 | 0.4385 |

Janelia scores lower than the other sites and drops sharply when the IoU limit is raised to 0.65. Both detectors show this. The alignment between the Janelia labels and the images is uncertain (see [Limits](#limits)). This test cannot tell whether detection errors, the position of the labels or the way outlines were drawn is the cause.

### Recordings scored before and the others

| Recordings | Detector | Labels | Detections | TP | FP | FN | Precision | Recall | Pooled F1 (IoU 0.50) | Same (IoU 0.65) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Five scored before with Max (4 mice, Allen) | Max | 1,353 | 1,357 | 1,194 | 163 | 159 | 0.8799 | 0.8825 | 0.8812 | 0.8214 |
| Five scored before with Max (4 mice, Allen) | Light | 1,353 | 1,237 | 1,093 | 144 | 260 | 0.8836 | 0.8078 | 0.8440 | 0.7722 |
| The other nine (6 mice) | Max | 2,889 | 2,441 | 1,862 | 579 | 1,027 | 0.7628 | 0.6445 | 0.6987 | 0.5062 |
| The other nine (6 mice) | Light | 2,889 | 2,427 | 1,763 | 664 | 1,126 | 0.7264 | 0.6102 | 0.6633 | 0.4658 |

The first five recordings had been scored earlier with the same Max weights. The other nine had not been used to train Max, choose its settings or score it. With the Light weights, all 14 had been scored before (see [Limits](#limits)). The values of the nine are lower partly because all Janelia and UCL recordings are among them. The F1 of the four Allen recordings in this group is 0.865 to 0.879, within the range of the five scored before (0.857 to 0.897).

<details>
<summary>By recording and by origin</summary>

| Recording | Labels | Max detections | Max TP | Max F1 | Max F1 (IoU 0.65) | Light detections | Light TP | Light F1 | Light F1 (IoU 0.65) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 00.08 | 460 | 320 | 255 | 0.6538 | 0.3487 | 329 | 245 | 0.6210 | 0.3143 |
| 00.09 | 465 | 334 | 220 | 0.5507 | 0.2278 | 318 | 202 | 0.5160 | 0.2427 |
| 00.10 | 415 | 264 | 184 | 0.5420 | 0.2415 | 292 | 180 | 0.5092 | 0.2489 |
| 00.11 | 353 | 230 | 152 | 0.5214 | 0.2882 | 274 | 157 | 0.5008 | 0.2201 |
| 01.01.test | 123 | 181 | 100 | 0.6579 | 0.4342 | 178 | 94 | 0.6246 | 0.4385 |
| ABO-502115959 | 227 | 246 | 208 | 0.8795 | 0.8203 | 230 | 199 | 0.8709 | 0.8009 |
| ABO-502205092 | 273 | 290 | 252 | 0.8952 | 0.8206 | 255 | 225 | 0.8523 | 0.7841 |
| ABO-502608215 | 322 | 326 | 287 | 0.8858 | 0.8580 | 300 | 267 | 0.8585 | 0.8199 |
| ABO-504637623 | 205 | 212 | 187 | 0.8969 | 0.8393 | 192 | 165 | 0.8312 | 0.7708 |
| ABO-510214538 | 306 | 302 | 265 | 0.8717 | 0.7895 | 281 | 244 | 0.8313 | 0.7155 |
| ABO-510514474 | 209 | 207 | 180 | 0.8654 | 0.8365 | 204 | 170 | 0.8232 | 0.7845 |
| ABO-524691284 | 355 | 357 | 310 | 0.8708 | 0.7837 | 317 | 279 | 0.8304 | 0.7262 |
| ABO-531006860 | 282 | 302 | 253 | 0.8664 | 0.8322 | 285 | 237 | 0.8360 | 0.7302 |
| ABO-540684467 | 247 | 227 | 203 | 0.8565 | 0.7975 | 209 | 192 | 0.8421 | 0.7675 |

The next table gives the pooled F1 at IoU 0.50 by origin. By mouse, only the Allen mouse 225037 has two recordings; their pooled F1 is 0.8902 for Max and 0.8557 for Light. For the other mice, the pooled F1 is the one in the next table for Janelia and UCL, and the one in the table by recording for Allen.

| Origin | Recordings | Mice | Labels | Max | Light |
|---|---:|---:|---:|---:|---:|
| Janelia 00 | 4 | 1 | 1,693 | 0.5709 | 0.5396 |
| UCL 01 | 1 | 1 | 123 | 0.6579 | 0.6246 |
| Allen Cux2-CreERT2, 175 µm | 4 | 4 | 914 | 0.8850 | 0.8457 |
| Allen Cux2-CreERT2, 275 µm | 3 | 3 | 959 | 0.8745 | 0.8415 |
| Allen Rorb-IRES2-Cre, 275 µm | 1 | 1 | 306 | 0.8717 | 0.8313 |
| Allen Emx1-IRES-Cre, 175 µm | 1 | 1 | 247 | 0.8565 | 0.8421 |

</details>

## Limits

- **The data are not entirely new.** The 14 recordings had served for the final evaluation of six other methods. The Light weights had also been scored once on all 14, in v0.9.6-beta.3. The total counts of Allen and of Janelia were the same then and now. Only UCL differs (177 detections, 97 TP then). That earlier test ran another build on the CPU and used fixed bins of 8 frames for UCL.
- **Few mice, unevenly spread over the sites.** Janelia and UCL have one mouse each, and these two mice determine two thirds of the site mean F1. The single UCL recording carries one third. For Light, the F1 of UCL was 0.647 in the earlier test and 0.625 here, which moves the site mean from 0.675 to 0.668. As the counts of the other two sites are the same, the different bins of UCL are the likely cause, but this was not tested.
- **Other mice from all three sites are in the training data.** The test does not show the accuracy at a site or with a microscope that is new to the model.
- **Position of the Janelia labels.** For the eight Janelia recordings used in development, the labels were shifted by one pixel in both directions to fit the images. For the four test recordings the alignment checks did not agree, and it had been decided beforehand to keep the original coordinates. The values are therefore not directly comparable with those from development.
- **Outer 4 pixels of UCL.** They have no markings but are scored. Two detections of Max and three of Light have at least half of their area there, and all of them count as false positives.
- **A detection without a label is not necessarily wrong.** The sites labeled their cells in different ways, and cells may have been left unlabeled.

## Coarse imaging, and why the option is off by default

The test above covers recordings at ordinary resolution, where cells are about as large as in the training data. In coarse imaging, where cells are much smaller than 12 px, both Max and Light miss many cells at their defaults. **Match CNN input to diameter (coarse imaging)** is meant for that case. It resamples the input to the diameter of the cells ([how to use it](neosoma-max.md#match-the-diameter-coarse-imaging)).

The next table comes from comparisons made during development, on other data than the final test. The values are pooled F1 at IoU 0.50 / 0.65.

| Recordings | Setting | Max | Light |
|---|---|---:|---:|
| One coarse recording, four planes, cells of about 8 px | off | 0.419 / 0.331 | 0.167 / 0.144 |
| Same | on, 8 px given | **0.783 / 0.648** | **0.711 / 0.594** |
| Six recordings at ordinary resolution | off | **0.743 / 0.618** | **0.717 / 0.596** |
| Same | on, diameter from the labels of other mice at the same site | 0.677 / 0.546 | 0.638 / 0.488 |
| The three of these six for which the estimator returned a diameter | off | **0.692 / 0.532** | **0.675 / 0.525** |
| Same | on, estimated diameter | 0.392 / 0.233 | 0.326 / 0.209 |

- **The coarse recording** is Ribo recording 2 (`ribo_recording2.zip`) of the [public data of the Suite2p paper](https://janelia.figshare.com/articles/dataset/31460065). The first 5,000 frames of each of its four planes were used, keeping every other pixel in both directions. The pixel spacing thus grows from about 0.99 µm as recorded to about 1.98 µm, coarser than in the recordings of the final test (about 0.78 to 1.25 µm). The frame rate is 15.4916 fps, and no noise was added.
- The F1 of the coarse recording was measured on 333 bins, each the mean of a fixed 15 frames as in `neo2p --run`.
- The labels of the coarse recording are 3,637 pseudo-labels made with Cellpose-SAM on the images at their original resolution. They were not checked by a person.
- For the six recordings at ordinary resolution, Max used validation weights trained without the mouse in question. Light used its built-in weights, and four of the six recordings are in its training data. The table therefore does not compare Max with Light.

**The option is off by default because it lowers the accuracy at ordinary resolution.** At IoU 0.50, the F1 of both detectors fell in all six recordings. It fell further with the estimated diameter, so the estimator is not connected to the option. Left at the default, the results stay as they were. Turn it on only after checking the diameter of the cells on the image, and only if it is far from 12 px. The final test was run with the option off and says nothing about its effect.

## Time and memory

Measured in the 28 runs of the final test on a Core i9-10980XE (12 threads) with a GeForce RTX 3090 (OpenCL) and Windows 11.

| Site | Pixels | Bins | Max time | Max memory | Light time | Light memory |
|---|---|---:|---:|---:|---:|---:|
| Janelia | 512 × 512 | 415–476 | 5.6–6.3 s | 0.88–1.00 GiB | 5.7–5.8 s | 0.91–0.97 GiB |
| UCL | 512 × 512 | 666 | 7.7 s | 1.37 GiB | 6.0 s | 1.15 GiB |
| Allen | 487 × 487 | 769–771 | 6.2–6.9 s | 1.42–1.43 GiB | 5.1–5.6 s | 1.29–1.30 GiB |

- **Time** is from the start of `neo2p --detect` to its exit. It includes reading the bins, detection and saving the result, but not reading the movie, motion correction, averaging to one second or trace extraction. Each recording was run once. The files had been read just before to check them, so the operating system's cache may have made reading faster.
- **Memory** is the largest working set of the process. Memory on the graphics card is not included. The one-second bins are held in memory, so longer recordings need more.
- **Matching the diameter** takes more time and memory. For the four planes of the coarse recording above, enlarged by 1.5, the total of Max went from 9.7 to 23.1 s with OpenCL and from 30.1 to 71.0 s on the CPU. These times were measured on 322 bins cut at one-second boundaries, not on the 333 bins of the F1 table. The [guide](neosoma-max.md#match-the-diameter-coarse-imaging) lists values for other image sizes and lengths.

## Reproducing and checking

The procedure was written down before the data were opened. The reference masks were opened only after all 28 predictions had been fixed, and the scoring was run once. Two separately written implementations counted the matches and agreed on every number.

The movies and reference masks are not in the repository.
