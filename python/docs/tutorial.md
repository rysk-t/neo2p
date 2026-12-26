# Tutorial: from a recording to a figure

[日本語](tutorial.ja.md) · [Package README](../README.md) · [Settings](settings.md) · [API reference](api.md)

This page goes through [`examples/tutorial.py`](../examples/tutorial.py), which takes one recording through everything the package does: looking at the recording, running the pipeline, reading the results, dF/F, the motion-corrected frames, a correlation map, a cluster map, detection again and the history.

![The mean image with the cells circled, the cells' dF/F, one ROI's correlation map and the cluster map](images/tutorial.png)

The figure is what the script draws for its own made-up recording (400 frames of 128 × 128 with 14 blinking cells).

## Before you start

- `pip install neo2p`, or `uv pip install neo2p` (Windows x64 or macOS 14 or later): the package with the `neo2p` program inside. Or `pip install ./python` from a checkout, with the `neo2p` program, v0.9.6 or later, on `PATH` or named in `NEO2P_EXE` ([README](../README.md#install)).
- The package needs `numpy`; the figure needs `matplotlib`.

```
python python/examples/tutorial.py --synthetic work --figure tutorial.png      # no data needed
python python/examples/tutorial.py recording.tif out --tau 0.7 --figure tutorial.png
```

A recording that does not carry its frame rate (a plain TIFF) also needs `--fs`, e.g. `--fs 30`. With `--synthetic` the script writes its recording to `work/recording/` and the results to `work/results/`. The steps below are the body of the script's `analyse()`.

## 1. Look at the recording

```python
import neo2p

with neo2p.open("recording.tif") as rec:
    print(rec.T, rec.H, rec.W, len(rec.planes), rec.fs)
    first = rec.frames(t=slice(0, 50))          # int16, 50 x H x W, as recorded
```

`open` processes nothing. `rec.planes` lists the planes a run would make, and `rec.fs` is the frame rate, or `None` when the recording does not say. A plain TIFF does not, and a run then needs `fs=`.

## 2. Run the pipeline

```python
res = neo2p.run("recording.tif", "out", tau=0.7, fs=30, keep_binned=True, progress=True)
```

- A setting is the command line's option by name. One that is not given is the program's own default. Every setting is in [Settings](settings.md).
- `progress=True` prints each stage and its count; a function is called as `progress(stage, done, total)`.
- `keep_binned=True` keeps the bins the detection read, for step 8.
- A failed run raises `neo2p.Neo2pError` with the program's message.

For the made-up recording the script prints:

```
Motion correction 0 / 400
Reading (binning) 0 / 400
Detection and traces: Path 0 · Ch0 (1 of 1) 0 / 1
Run summary 1 / 1
```

## 3. Read the results

```python
plane = res.planes[0]                   # plane0/; res.planes is a dict by plane index
plane.F, plane.Fneu, plane.spks         # ROIs x frames
plane.iscell                            # ROIs x 2: label, probability
plane.stat[0]["ypix"]                   # each ROI's pixels and weights
plane.ops["fs"]                         # the settings and what the run measured
plane.meanImg                           # Ly x Lx
plane.cells                             # the indices of the ROIs labelled cells
```

`neo2p.load("out")` opens the same folder later, and also a suite2p folder. Every file is read when it is first asked for.

## 4. dF/F

```python
post = res.postprocess(plane=0, signal="dff", scale="none")
post.traces                             # rows x frames, float32
post.rows["roi"], post.rows["cell"]     # what each row is
post.time                               # seconds
```

`postprocess` makes the traces as the post-process window shows and exports them: the neuropil taken off, a maximin baseline, dF/F. By default the rows are the ROIs labelled cells. `plane.f_corr()` is only F − 0.7 × Fneu.

## 5. Motion-corrected frames

```python
corrected = plane.frames(t=slice(0, 50))        # int16, 50 x Ly x Lx
```

These are read again from the recording with the motion table the run kept. Nothing is measured again, and the run did not have to keep a movie (`movie=True` writes one, which `plane.movie()` maps).

## 6. One ROI's correlation map

```python
import numpy as np

roi = int(post.rows["roi"][np.nanargmax(np.nanstd(post.traces, axis=1))])    # the most active cell
corr = plane.correlation_map(roi)
corr.maps[plane.index]                  # Ly x Lx, Pearson's r of every pixel with the ROI's trace
```

`maps` has one image for every plane of the recording. A pixel that was seen in too few frames is NaN.

## 7. Cluster map

```python
clusters = post.cluster_map(clusters=3)         # one label and one position a row
painted = post.roi_image(clusters.labels, plane)    # Ly x Lx, NaN where there is no ROI
```

`roi_image` draws any one-number-a-row result where the ROIs are: labels, a response, a correlation.

## 8. Detection again, from the bins the run kept

```python
stricter = plane.detect(soma_threshold=5.0)     # the ROIs, as plane.stat has them
traces = plane.extract(stricter)                # F, Fneu, spks for them
```

`plane.detect()` repeats the run's detection on the bins it kept, with the settings you change. It does not read the recording; `plane.extract()` does, with what the run kept. The results on disk stay as they are. For the made-up recording (with the script's `tau` of 1.0), threshold 5.0 finds 7 ROIs where the run's 3.5 found 14.

## 9. The history

```python
for entry in res.history():                     # the newest first
    print(entry.created, entry.rois, entry.cells)
latest = res.history()[0].load()                # an entry's results ([0]: this run, [1]: the one before)
```

The program keeps what every run found in `out/detection_history/`.

## The figure

`figure()` in the script draws the four panels with matplotlib: `plane.meanImg` with `plane.stat[i]["med"]` for each cell, `post.traces` over `post.time`, `corr.maps[plane.index]`, and `painted`. The correlation map uses a blue–gray–red scale with gray at r = 0, and each cluster has its own colour, named in the legend.
