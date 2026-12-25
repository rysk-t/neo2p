# Cellpose-SAM in neo2p

[日本語](cellpose-sam.ja.md) · [README](../README.md#cellpose-sam) · [Licenses and credits](../NOTICE.md)

[Cellpose-SAM](https://github.com/MouseLand/cellpose) (Pachitariu, Rariden and Stringer, 2025) segments cell bodies in one image. neo2p runs it natively: the C++ program normalizes the image, runs the network and reconstructs the masks, with the official model file `cpsam_v2` read as it is published. No Python, no separate inference runtime and no converted model are involved.

This page describes how to use it, the fixed rule that joins its masks to another detector's ROIs, the comparison with the official implementation, and one evaluation on five labelled recordings.

## Three detectors

| In the window (**Signal Extraction → Detection**, **Quick config**) | Command line | Python | What it returns |
|---|---|---|---|
| **Cellpose-SAM** | `--detector cellpose-sam` | `detector="cellpose-sam"` | The masks of Cellpose-SAM. |
| **neoSoma CNN 1.0 Max × Cellpose-SAM** | `--detector max-cellpose-sam` | `detector="max-cellpose-sam"` | Every ROI of neoSoma CNN 1.0 Max (Max below), then the masks of Cellpose-SAM that are not the same cells. |
| **Suite2p × Cellpose-SAM** | `--detector suite2p-cellpose-sam` | `detector="suite2p-cellpose-sam"` | Every ROI of Suite2p, then those masks. |

The default detector is unchanged (neoSoma). The other detectors need no download and no new runtime.

With **neoSoma CNN 1.0 Max × Cellpose-SAM**, Max runs as it does alone, with the same options: **Model** (`--max-model`, `max_model`: Max 1.0, Max 1.0N or the experimental Max 1.1ribo-beta; see [the models](neosoma-max-models.md)), its weights file and its device. The result names the model in `max_model` when it is not Max 1.0. The comparison below was made with Max 1.0 only.

### The image Cellpose-SAM reads

**Cellpose-SAM input** (`--cellpose-image`, `cellpose_image`) chooses among three images, all made from the detection's bins after the motion correction, on the detection area's crop:

| Choice | Image |
|---|---|
| **Mean image** (`mean`, the default) | The mean over the bins. |
| **Enhanced mean image** (`enhanced`) | The mean image after Suite2p's enhancement (as `meanImgE`), at the scale of `diameter`. |
| **Max projection image** (`max`) | The maximum over the bins (maximum projection). |

"Max projection" names an image. **neoSoma CNN 1.0 Max** names a detector. The window says so next to the choice, and the two can be combined freely (for example Max × Cellpose-SAM reading the mean image).

The image is not resized: Cellpose-SAM is run with its official default settings (no diameter, cell probability threshold 0, flow threshold 0.4, 256-pixel tiles with 10% overlap, masks under 15 pixels removed). `diameter` sets ROI statistics only. None of these settings is an option.

### The model file

`cpsam_v2` is 1,233,586,851 bytes and is not part of neo2p's downloads.

- **First use.** The window asks before it downloads; `neo2p --run` and `--detect` download unless `--cellpose-download no` is given, and say so. They do not ask, so that scripts go on; with the download they print its terms in one line (the model is published as BSD-3-Clause, the code of Segment Anything is Apache-2.0, the authors of Cellpose state that the training data is CC-BY-NC, and NOTICE.md has the details). The Python package prints these two lines whatever `verbose` is. The question and the terms come only when a download starts: a local copy (**Model file**, `--cellpose-model`) or a file already downloaded is read without them. The file comes from `https://huggingface.co/mouseland/cellpose-sam` at a fixed revision, into `.neo2p/models/cellpose-sam/` in your user folder (`NEO2P_CELLPOSE_MODEL_DIR` names another folder). Only this file is requested. No image, no result and nothing about your data is sent.
- **Pinned.** The file is used only when its size and its SHA-256 (`0f1cc3f7ecdd8a037a57c6c48d9d8921391be4cbce3fa9f13c3e3a2e1253c667`) are the official ones. A damaged or different file is refused with a message that says what to do.
- **Interrupted or offline.** What has arrived is kept in a `.part` file and the next run continues from there; a run tries up to four times. Without the network, the message gives the address, the size and the SHA-256: download the file on another PC, then put it in the folder above or name it under **Model file** (`--cellpose-model FILE`, `cellpose_model`).
- **Memory and time.** The network runs on the CPU. On the test PC below, one 487 × 487 image takes about 20 s and the process peaks near 2.0 GB (the model itself is 1.2 GB in memory). There is no GPU path yet.

### How the masks are joined

With Max or Suite2p as the first detector, both run on the same plane, the same crop and the same pixel grid, and:

1. Every ROI of the first detector is kept, in its order, with its mask, weights and statistics unchanged.
2. The masks of Cellpose-SAM follow in the order of their labels. One is left out
   - when the pixels it shares with a ROI of the first detector are half or more of the smaller of the two masks: they are the same cell, and that ROI is recorded as found by both;
   - otherwise, when more than three quarters of its pixels lie in ROIs of the first detector.
3. The detectors' scores are never compared, added or rescaled.

Masks whose middle lies outside the detection area are dropped before the joining, as for the other detectors. The two numbers (0.5 and 0.75) were fixed before any labelled recording was scored and are not options.

`detected_by` in `stat.json` and `stat.npy` records who found each ROI: `cellpose-sam`, the first detector's name (`neosoma-residual-cnn`, `suite2p`), or both joined by `+`. The window shows it on the selected ROI's line, and `ops.json` / `detect.json` record the image, the model's SHA-256 and the counts (masks, the same cells, inside, added).

**Cells.** A mask of Cellpose-SAM is a cell body by its shape, so ROIs found by Cellpose-SAM start as **Cell** whatever the activity classifier says (the probability is kept for ROIs found by both and left empty for those found by Cellpose-SAM alone). The ROIs found only by the first detector are labelled as in that detector's own mode: Max's are cells; Suite2p's go through the classifier. **Auto-optimize** is not available with these detectors.

### The retired Hybrid detector

**Hybrid (Suite2p + LCCD)** is no longer offered in the window's lists or in the help. Suite2p and LCCD remain as detectors of their own. Earlier settings, presets, scripts (`--detector hybrid`) and results that name Hybrid still load, and still run as Hybrid: the window shows the choice as *retired* with a note, the command line prints a notice, and nothing is ever turned into one of the new joined detectors, whose ROIs would be different. To move on, choose Suite2p or LCCD alone, or Suite2p × Cellpose-SAM.

## Comparison with the official implementation

The native program and the official implementation were given the same model file (SHA-256 checked) and the same 18 images: the mean, enhanced mean and max projection images neo2p makes from six recordings (the five Allen recordings below, 487 × 487 pixels, and Neurofinder 00.08, 512 × 512). The official side is cellpose 4.2.1.1 with PyTorch 2.14.1, `CellposeModel.eval(image)` with its default settings. The native side is neo2p on the CPU in 32-bit floating point. No label is involved.

| The official implementation run on | Images with the same label image | Masks, neo2p / official | Pairs with IoU ≥ 0.5 | Identical pairs | Unmatched, neo2p / official | Lowest IoU of a pair | Mean IoU | Largest shift of a centre (px) | Largest difference of a flow / of the cell probability |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| the CPU, 32-bit floating point | 18 of 18 | 2,757 / 2,757 | 2,757 | 2,757 | 0 / 0 | 1.000 | 1.0000 | 0.00 | 0.00008 / 0.0001 |
| a GPU, 32-bit floating point | 0 of 18 | 2,757 / 2,757 | 2,757 | 2,644 | 0 / 0 | 0.896 | 0.9996 | 0.63 | 0.021 / 0.034 |
| a GPU, bfloat16 (the official default on a GPU) | 0 of 18 | 2,757 / 2,754 | 2,740 | 1,051 | 17 / 14 | 0.720 | 0.9892 | 1.56 | 0.89 / 1.02 |

- Against the official implementation on the CPU, every mask, every pixel and every count is the same on all 18 images; the network's outputs differ in the fifth decimal place.
- The official implementation's own GPU results differ from its CPU results by the amounts in the other two rows (neo2p's masks being the official CPU's). In 32-bit floating point the counts are equal on every image and 96% of the masks are identical. With bfloat16, a 16-bit format the official code uses by default on a GPU, the count differs by at most 3 masks per image, and 0.6% of the masks have no partner.
- Coordinates: a mask is a set of pixels of the image; no resizing or offset is involved, and identical label images mean identical coordinates.

The tool is [tools/compare_cellpose_native.py](../tools/compare_cellpose_native.py); the numbers of each image are in [cellpose-sam-official-comparison.csv](cellpose-sam-official-comparison.csv).

## Evaluation on five labelled recordings

One run, with the conditions fixed in a protocol that was committed to the development repository before any of these recordings was run through Cellpose-SAM. Nothing was tuned on these recordings: every setting is the product's default and the joining rule is the one above.

- **Recordings.** Five Allen Brain Observatory recordings of mouse primary visual cortex (GCaMP6f, 487 × 487 pixels, about 0.78 µm per pixel, 771 one-second bins each): ABO-502205092, ABO-502608215, ABO-504637623, ABO-510214538, ABO-540684467. They are the five "already scored with Max" recordings of [the Max test](neosoma-max-detection.md), with the same inputs and the same 1,353 expert labels. Because Max's result on them was known before, they are not an untouched test set for Max; for Cellpose-SAM and for the joining rule they had not been used.
- **Models.** neoSoma CNN 1.0 Max with its built-in weights; Suite2p's detection as ported in neo2p with default settings; Cellpose-SAM `cpsam_v2` (cellpose 4.2.1.1's file). None of them was trained here.
- **Scoring.** One-to-one maximum matching of labels and ROIs with mask IoU ≥ 0.50, all pixels of each mask. Precision = matched / ROIs, recall = matched / labels.
- **Other numbers.** These figures cannot be compared with F1 values reported elsewhere under other conditions (other recordings, splits, label sets or matching rules).

Pooled over the five recordings (1,353 labels):

| Method | ROIs | Matched | False positives | Misses | Precision | Recall | F1 | F1 at IoU 0.65 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Max | 1,357 | 1,194 | 163 | 159 | 0.8799 | 0.8825 | 0.8812 | 0.8214 |
| Suite2p, every ROI | 10,752 | 1,169 | 9,583 | 184 | 0.1087 | 0.8640 | 0.1931 | 0.1497 |
| Suite2p, cells¹ | 2,687 | 1,096 | 1,591 | 257 | 0.4079 | 0.8101 | 0.5426 | 0.4451 |
| Cellpose-SAM, mean image | 806 | 639 | 167 | 714 | 0.7928 | 0.4723 | 0.5919 | 0.5299 |
| Cellpose-SAM, enhanced mean image | 766 | 623 | 143 | 730 | 0.8133 | 0.4605 | 0.5880 | 0.5276 |
| Cellpose-SAM, max projection | 900 | 845 | 55 | 508 | 0.9389 | 0.6245 | 0.7501 | 0.6773 |
| Max × Cellpose-SAM, mean image | 1,468 | 1,207 | 261 | 146 | 0.8222 | 0.8921 | 0.8557 | 0.7983 |
| Max × Cellpose-SAM, enhanced mean image | 1,450 | 1,201 | 249 | 152 | 0.8283 | 0.8877 | 0.8569 | 0.7984 |
| Max × Cellpose-SAM, max projection | 1,382 | 1,204 | 178 | 149 | 0.8712 | 0.8899 | 0.8804 | 0.8183 |
| Suite2p × Cellpose-SAM, mean image, every ROI | 10,844 | 1,192 | 9,652 | 161 | 0.1099 | 0.8810 | 0.1955 | 0.1518 |
| Suite2p × Cellpose-SAM, mean image, cells¹ | 2,921 | 1,166 | 1,755 | 187 | 0.3992 | 0.8618 | 0.5456 | 0.4319 |
| Suite2p × Cellpose-SAM, enhanced mean image, every ROI | 10,841 | 1,188 | 9,653 | 165 | 0.1096 | 0.8780 | 0.1948 | 0.1512 |
| Suite2p × Cellpose-SAM, enhanced mean image, cells¹ | 2,905 | 1,155 | 1,750 | 198 | 0.3976 | 0.8537 | 0.5425 | 0.4317 |
| Suite2p × Cellpose-SAM, max projection, every ROI | 10,774 | 1,177 | 9,597 | 176 | 0.1092 | 0.8699 | 0.1941 | 0.1502 |
| Suite2p × Cellpose-SAM, max projection, cells¹ | 2,775 | 1,134 | 1,641 | 219 | 0.4087 | 0.8381 | 0.5494 | 0.4394 |

¹ *Cells* are the ROIs neo2p would call cells: Suite2p's ROIs through the built-in classifier, plus the ROIs found by Cellpose-SAM. The full-rate movies are not on the test PC, so the traces were taken from the one-second bins. A product run classifies full-rate traces, so these rows are an approximation.

What the joining did to the first detector's misses (the first detector's matching is kept and extended, so a label it matched stays matched):

| First detector → joined | Misses before | Recovered | New misses | ROIs added | False positives before | after | added |
|---|---:|---:|---:|---:|---:|---:|---:|
| Max → × Cellpose-SAM, mean image | 159 | 13 | 0 | 111 | 163 | 261 | 98 |
| Max → × Cellpose-SAM, enhanced mean image | 159 | 7 | 0 | 93 | 163 | 249 | 86 |
| Max → × Cellpose-SAM, max projection | 159 | 10 | 0 | 25 | 163 | 178 | 15 |
| Suite2p, every ROI → × Cellpose-SAM, mean image | 184 | 23 | 0 | 92 | 9,583 | 9,652 | 69 |
| Suite2p, every ROI → × Cellpose-SAM, enhanced mean image | 184 | 19 | 0 | 89 | 9,583 | 9,653 | 70 |
| Suite2p, every ROI → × Cellpose-SAM, max projection | 184 | 8 | 0 | 22 | 9,583 | 9,597 | 14 |
| Suite2p, cells¹ → × Cellpose-SAM, mean image | 257 | 70 | 0 | 234 | 1,591 | 1,755 | 164 |
| Suite2p, cells¹ → × Cellpose-SAM, enhanced mean image | 257 | 59 | 0 | 218 | 1,591 | 1,750 | 159 |
| Suite2p, cells¹ → × Cellpose-SAM, max projection | 257 | 38 | 0 | 88 | 1,591 | 1,641 | 50 |

**What was measured**

- Max alone reproduces its published counts on these recordings (matched 1,194, false positives 163, misses 159).
- Of Max's 159 misses, Cellpose-SAM's added masks recover 13 with the mean image, 7 with the enhanced mean image and 10 with the max projection. No new miss appears, by the rule. The added false positives are 98, 86 and 15.
- On these recordings no joined mode has a higher F1 than Max alone (0.8812): 0.8557, 0.8569 and 0.8804. Recall rises from 0.8825 to at most 0.8921; precision falls.
- Cellpose-SAM alone finds fewer of the labelled cells than Max (recall 0.47 on the mean image, 0.62 on the max projection) with few false positives on the max projection (precision 0.94).
- Joined to Suite2p, the masks of Cellpose-SAM recover 23 (mean image) of Suite2p's 184 misses among all ROIs. Among the ROIs called cells, 70 of 257 misses are recovered: 23 by added masks and 47 because a Suite2p ROI that Cellpose-SAM also found stays a cell.

**What was not measured.** Whether the unmatched masks of Cellpose-SAM are cells the labels lack (labels were made from activity as well as shape) was not examined. Recordings from other sites, indicators, magnifications or with many silent cells were not tested; nothing here says how the three images compare there.

<details>
<summary>Per recording, IoU ≥ 0.50: ROIs / matched / false positives / misses / precision / recall / F1</summary>

| Method | ABO-502205092 | ABO-502608215 | ABO-504637623 | ABO-510214538 | ABO-540684467 |
|---|---|---|---|---|---|
| Max | 290 / 252 / 38 / 21 / 0.869 / 0.923 / 0.895 | 326 / 287 / 39 / 35 / 0.880 / 0.891 / 0.886 | 212 / 187 / 25 / 18 / 0.882 / 0.912 / 0.897 | 302 / 265 / 37 / 41 / 0.877 / 0.866 / 0.872 | 227 / 203 / 24 / 44 / 0.894 / 0.822 / 0.857 |
| Suite2p, every ROI | 2016 / 242 / 1774 / 31 / 0.120 / 0.886 / 0.211 | 1027 / 293 / 734 / 29 / 0.285 / 0.910 / 0.434 | 3969 / 184 / 3785 / 21 / 0.046 / 0.898 / 0.088 | 1172 / 263 / 909 / 43 / 0.224 / 0.859 / 0.356 | 2568 / 187 / 2381 / 60 / 0.073 / 0.757 / 0.133 |
| Suite2p, cells¹ | 556 / 232 / 324 / 41 / 0.417 / 0.850 / 0.560 | 445 / 277 / 168 / 45 / 0.622 / 0.860 / 0.722 | 633 / 172 / 461 / 33 / 0.272 / 0.839 / 0.410 | 459 / 252 / 207 / 54 / 0.549 / 0.824 / 0.659 | 594 / 163 / 431 / 84 / 0.274 / 0.660 / 0.388 |
| Cellpose-SAM, mean image | 170 / 135 / 35 / 138 / 0.794 / 0.495 / 0.609 | 196 / 162 / 34 / 160 / 0.827 / 0.503 / 0.625 | 107 / 82 / 25 / 123 / 0.766 / 0.400 / 0.526 | 201 / 150 / 51 / 156 / 0.746 / 0.490 / 0.592 | 132 / 110 / 22 / 137 / 0.833 / 0.445 / 0.580 |
| Cellpose-SAM, enhanced mean image | 166 / 133 / 33 / 140 / 0.801 / 0.487 / 0.606 | 193 / 162 / 31 / 160 / 0.839 / 0.503 / 0.629 | 100 / 76 / 24 / 129 / 0.760 / 0.371 / 0.498 | 189 / 148 / 41 / 158 / 0.783 / 0.484 / 0.598 | 118 / 104 / 14 / 143 / 0.881 / 0.421 / 0.570 |
| Cellpose-SAM, max projection | 183 / 175 / 8 / 98 / 0.956 / 0.641 / 0.768 | 233 / 222 / 11 / 100 / 0.953 / 0.689 / 0.800 | 130 / 116 / 14 / 89 / 0.892 / 0.566 / 0.693 | 206 / 194 / 12 / 112 / 0.942 / 0.634 / 0.758 | 148 / 138 / 10 / 109 / 0.932 / 0.559 / 0.699 |
| Max × Cellpose-SAM, mean image | 312 / 254 / 58 / 19 / 0.814 / 0.930 / 0.868 | 350 / 291 / 59 / 31 / 0.831 / 0.904 / 0.866 | 230 / 188 / 42 / 17 / 0.817 / 0.917 / 0.864 | 334 / 268 / 66 / 38 / 0.802 / 0.876 / 0.838 | 242 / 206 / 36 / 41 / 0.851 / 0.834 / 0.843 |
| Max × Cellpose-SAM, enhanced mean image | 310 / 254 / 56 / 19 / 0.819 / 0.930 / 0.871 | 344 / 289 / 55 / 33 / 0.840 / 0.898 / 0.868 | 228 / 187 / 41 / 18 / 0.820 / 0.912 / 0.864 | 333 / 267 / 66 / 39 / 0.802 / 0.873 / 0.836 | 235 / 204 / 31 / 43 / 0.868 / 0.826 / 0.846 |
| Max × Cellpose-SAM, max projection | 293 / 253 / 40 / 20 / 0.863 / 0.927 / 0.894 | 330 / 290 / 40 / 32 / 0.879 / 0.901 / 0.890 | 217 / 188 / 29 / 17 / 0.866 / 0.917 / 0.891 | 308 / 268 / 40 / 38 / 0.870 / 0.876 / 0.873 | 234 / 205 / 29 / 42 / 0.876 / 0.830 / 0.852 |
| Suite2p × Cellpose-SAM, mean image, every ROI | 2037 / 245 / 1792 / 28 / 0.120 / 0.897 / 0.212 | 1051 / 298 / 753 / 24 / 0.284 / 0.925 / 0.434 | 3972 / 184 / 3788 / 21 / 0.046 / 0.898 / 0.088 | 1209 / 273 / 936 / 33 / 0.226 / 0.892 / 0.360 | 2575 / 192 / 2383 / 55 / 0.075 / 0.777 / 0.136 |
| Suite2p × Cellpose-SAM, mean image, cells¹ | 606 / 244 / 362 / 29 / 0.403 / 0.894 / 0.555 | 494 / 294 / 200 / 28 / 0.595 / 0.913 / 0.721 | 671 / 180 / 491 / 25 / 0.268 / 0.878 / 0.411 | 518 / 270 / 248 / 36 / 0.521 / 0.882 / 0.655 | 632 / 178 / 454 / 69 / 0.282 / 0.721 / 0.405 |
| Suite2p × Cellpose-SAM, enhanced mean image, every ROI | 2034 / 246 / 1788 / 27 / 0.121 / 0.901 / 0.213 | 1050 / 297 / 753 / 25 / 0.283 / 0.922 / 0.433 | 3978 / 184 / 3794 / 21 / 0.046 / 0.898 / 0.088 | 1207 / 271 / 936 / 35 / 0.225 / 0.886 / 0.358 | 2572 / 190 / 2382 / 57 / 0.074 / 0.769 / 0.135 |
| Suite2p × Cellpose-SAM, enhanced mean image, cells¹ | 605 / 242 / 363 / 31 / 0.400 / 0.886 / 0.551 | 487 / 290 / 197 / 32 / 0.595 / 0.901 / 0.717 | 669 / 179 / 490 / 26 / 0.268 / 0.873 / 0.410 | 514 / 268 / 246 / 38 / 0.521 / 0.876 / 0.654 | 630 / 176 / 454 / 71 / 0.279 / 0.713 / 0.401 |
| Suite2p × Cellpose-SAM, max projection, every ROI | 2020 / 244 / 1776 / 29 / 0.121 / 0.894 / 0.213 | 1033 / 294 / 739 / 28 / 0.285 / 0.913 / 0.434 | 3971 / 184 / 3787 / 21 / 0.046 / 0.898 / 0.088 | 1177 / 266 / 911 / 40 / 0.226 / 0.869 / 0.359 | 2573 / 189 / 2384 / 58 / 0.073 / 0.765 / 0.134 |
| Suite2p × Cellpose-SAM, max projection, cells¹ | 572 / 237 / 335 / 36 / 0.414 / 0.868 / 0.561 | 463 / 288 / 175 / 34 / 0.622 / 0.894 / 0.734 | 641 / 175 / 466 / 30 / 0.273 / 0.854 / 0.414 | 478 / 261 / 217 / 45 / 0.546 / 0.853 / 0.666 | 621 / 173 / 448 / 74 / 0.279 / 0.700 / 0.399 |

</details>

The counts of every run and recording, at IoU 0.50 and 0.65, are in [cellpose-sam-allen5.csv](cellpose-sam-allen5.csv). The protocol, the runner and the scorer are kept in the development repository.

## Time, memory and size

Test PC: AMD Ryzen 5 9600X (6 cores, 12 threads), 62 GB of memory, Windows 11; the network on the CPU with 12 threads. One `neo2p --detect` on 771 bins of 487 × 487 pixels, including reading the bins and the model file:

| Method | Time, mean (s) | Time, longest (s) | Peak memory in use (MB) | Peak committed memory (MB) |
|---|---:|---:|---:|---:|
| Max | 14.5 | 17.9 | 1,465 | 1,460 |
| Suite2p | 2.0 | 2.4 | 1,810 | 1,809 |
| Cellpose-SAM | 20.7 | 25.1 | 1,994 | 1,993 |
| Max × Cellpose-SAM | 33.6 | 39.3 | 2,638 | 2,636 |
| Suite2p × Cellpose-SAM | 20.6 | 22.1 | 2,984 | 2,985 |

Cellpose-SAM's own share is about 15 s for the network (nine 256-pixel tiles) and 0.1 s for the masks, plus about 3.5 s to read the model file. The time grows with the image's area (the number of tiles), not with the number of frames.

**Size.** The model file is not in the downloads, so they grow only by the code: on Windows `neo2p.exe` by 363,520 bytes (59,052,544 → 59,416,064) and `neo2p-view.exe` by 381,952 bytes (65,101,824 → 65,483,776), measured on the same PC with the same build settings before and after this change (uncompressed; the packaged ZIP was not built here). A user of Cellpose-SAM additionally keeps the 1.23 GB model file in the user folder.

## Tests

`neo2p_cellpose_test` runs with the other tests (`build.bat test`, `build.sh test`) and needs neither the model file nor the network:

- the network's arithmetic against reference values; a small model file written in the official format, read back and run; files that are not the official model refused;
- the model's store with a simulated connection: offline, interrupted and continued, restarted by the server, a damaged file, a canceled download, a local file;
- the three input images, pixels without data, masks as ROIs, the detection area;
- the joining rule: no candidate at all, only one detector finding anything, the same cell, masks inside other ROIs, masks at the image's edge, the limit of ROIs;
- the three detectors on a synthetic recording, with the projections kept by the pipeline;
- settings and presets: the names and numbers of the detectors, Hybrid read back and kept as Hybrid, who found a ROI saved and read again, the classifier's exemption.

Checked by hand for this change: `neo2p --run` on a public recording (512 × 512, 500 frames) with each of the three detectors gives the same ROIs, order, weights and `detected_by` as `neo2p --detect` on the bins it kept; the window's lists (Quick config, Detection) offer the three detectors and not Hybrid; the selected ROI's line names its detector; the download question appears before anything is requested; the real download continues after an interruption (with the first 28 MB of the file).

## Licences

Read from the sources on 2026-12-25; the full record and the required notices are in [NOTICE.md](../NOTICE.md).

| What | What its source says | In neo2p |
|---|---|---|
| Cellpose's code | BSD-3-Clause, Copyright © 2020 Howard Hughes Medical Institute (`LICENSE`) | Translated to C++ in `src/cellpose/`; notice and licence text in NOTICE.md. |
| Segment Anything's code | Apache-2.0, Meta Platforms, Inc. (`LICENSE`) | The image encoder translated to C++; notice and licence text in NOTICE.md. |
| The model file `cpsam_v2` | The model's page declares `license: bsd-3-clause` | Not distributed with neo2p and not converted: each user downloads it from its publisher, or supplies a copy. |
| The data the model was trained on | Cellpose's README: "All Cellpose models are trained on data that is licensed under CC-BY-NC." | neo2p repeats the statement (README, NOTICE.md, the download question, and the line the command line and Python print when they download) and decides nothing about what it implies. |
| An inference library | — | None is used or shipped: the network is neo2p's own code. |

The two statements about the model, BSD-3-Clause for the file and CC-BY-NC for its training data, are different things and are kept apart here. The sources do not say what the second implies for a use of the model; someone planning a commercial use should read them and ask the authors.
