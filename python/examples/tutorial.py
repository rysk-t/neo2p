"""neo2p from Python, from a recording to a figure (docs/tutorial.md goes through it step by step).

    python tutorial.py RECORDING OUT [--fs HZ] [--tau S] [--figure FILE.png]
    python tutorial.py --synthetic OUT [--figure FILE.png]     # a small made-up recording, to try it without data

Needs the neo2p program v0.9.6 or later (NEO2P_EXE, PATH, or a wheel with the program inside) and numpy;
--figure needs matplotlib.
"""
import argparse
import pathlib
import sys

import numpy as np

import neo2p


def synthetic_recording(folder):
    """A 400-frame TIFF of 14 blinking cells, the one the package's tests run on. It does not say its frame rate."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tests"))
    import synthetic

    path = pathlib.Path(folder) / "synthetic.tif"
    path.parent.mkdir(parents=True, exist_ok=True)
    synthetic.write_tiff(path, synthetic.movie())
    return path


def analyse(recording, out, fs=None, tau=1.0, progress=True):
    """Every step of the tutorial. Returns what the figure and the tests look at."""
    # 1. The recording, before anything is processed.
    with neo2p.open(recording) as rec:
        print(f"{recording}: {rec.T} frames of {rec.H} x {rec.W}, {len(rec.planes)} plane(s), fs {rec.fs}")
        first = rec.frames(t=slice(0, 50))                    # int16, 50 x H x W, as recorded
        if rec.fs is None and fs is None:
            raise SystemExit("the recording does not say its frame rate: give --fs")

    # 2. The pipeline. Settings are the command line's options, by name; None (not given) is the program's default.
    res = neo2p.run(recording, out, tau=tau, fs=fs, keep_binned=True, progress=progress)

    # 3. The results: a Plane for each plane<k>/ folder.
    plane = res.planes[min(res.planes)]
    print(f"plane {plane.index}: {len(plane.stat)} ROIs, {len(plane.cells)} labelled cells, F {plane.F.shape}")

    # 4. dF/F as the post-process window makes it. One row for each ROI labelled a cell.
    post = res.postprocess(plane=plane.index, signal="dff", scale="none")
    print(f"dF/F: {post.traces.shape[0]} rows x {post.traces.shape[1]} frames at {post.fs:g} Hz")
    if len(post.traces) < 2:  # (the correlation map needs a cell's trace, the cluster map two rows)
        raise SystemExit(f"{len(post.traces)} ROI(s) labelled a cell: the tutorial's later steps need two or more, and stop here "
                         "(the results are in the output folder).")

    # 5. Motion-corrected frames, read again from the recording with what the run kept.
    corrected = plane.frames(t=slice(0, 50))                  # int16, 50 x Ly x Lx

    # 6. One ROI's correlation map: Pearson's r of every pixel with the ROI's trace.
    roi = int(post.rows["roi"][np.nanargmax(np.nanstd(post.traces, axis=1))])     # the most active cell
    corr = plane.correlation_map(roi)

    # 7. The rows grouped by how alike they are, and each ROI painted with its cluster.
    clusters = post.cluster_map(clusters=min(3, len(post.traces)))
    painted = post.roi_image(clusters.labels, plane)

    # 8. Detection again from the bins the run kept (keep_binned=True), with another threshold.
    stricter = plane.detect(soma_threshold=5.0)
    print(f"soma_threshold 5.0: {len(stricter)} ROIs (the run: {len(plane.stat)})")

    # 9. What this folder's earlier runs found.
    for entry in res.history():
        print(f"history: {entry.created:%Y-%m-%d %H:%M} UTC, {entry.rois} ROIs, {entry.cells} cells")

    return {"plane": plane, "post": post, "first": first, "corrected": corrected, "roi": roi, "corr": corr,
            "clusters": clusters, "painted": painted, "stricter": stricter, "result": res}


# The figure's colours: one hue for the traces, blue - gray - red for a signed value (the gray is r = 0), and a fixed
# order of hues for the clusters (told apart with the common colour-vision deficiencies too; named in the legend).
INK, QUIET = "#191919", "#666666"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SIGNED = ["#1757ac", "#efefef", "#dc3c3d"]


def figure(found, path):
    """The mean image with the cells, their dF/F, one ROI's correlation map, and the cluster map."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap
    from matplotlib.patches import Patch

    plane, post, clusters = found["plane"], found["post"], found["clusters"]
    if clusters.clusters > len(SERIES):
        raise ValueError(f"the figure has colours for {len(SERIES)} clusters")
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": QUIET, "axes.edgecolor": "#c2c2c2",
                         "xtick.color": QUIET, "ytick.color": QUIET, "axes.titlesize": 11, "font.size": 9})
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.4), constrained_layout=True)

    ax = axes[0, 0]
    ax.imshow(plane.meanImg, cmap="gray")
    for i in plane.cells:
        y, x = plane.stat[i]["med"]
        ax.plot(x, y, "o", mfc="none", mec=SERIES[1], ms=11, mew=1.4)
    ax.set_title(f"Mean image, {len(plane.cells)} cells circled")

    ax = axes[0, 1]
    shown = min(8, len(post.traces))
    step = float(np.nanpercentile(post.traces[:shown], 99.5))
    for k in range(shown):
        ax.plot(post.time, post.traces[k] + (shown - 1 - k) * step, lw=1.0, color=SERIES[0])
    ax.set_yticks([(shown - 1 - k) * step for k in range(shown)], [f"ROI {post.rows['roi'][k]}" for k in range(shown)])
    ax.plot([post.time[-1] * 1.02] * 2, [0, 1], color=INK, lw=2, clip_on=False)     # the scale: dF/F of 1
    ax.text(post.time[-1] * 1.035, 0.5, "dF/F 1", va="center", rotation=90, color=QUIET)
    ax.set_xlabel("Time (s)")
    ax.set_title(f"dF/F of the first {shown} cells (postprocess)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(left=False)

    ax = axes[1, 0]
    signed = LinearSegmentedColormap.from_list("signed", SIGNED)
    signed.set_bad("#ffffff")
    im = ax.imshow(found["corr"].maps[plane.index], cmap=signed, vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson's r with the ROI's trace")
    y, x = plane.stat[found["roi"]]["med"]
    ax.plot(x, y, "o", mfc="none", mec=INK, ms=13, mew=1.2)
    ax.set_title(f"Correlation map of ROI {found['roi']} (circled)")

    ax = axes[1, 1]
    ax.imshow(plane.meanImg, cmap="gray", alpha=0.35)
    ax.imshow(found["painted"], cmap=ListedColormap(SERIES[:clusters.clusters]), vmin=-0.5, vmax=clusters.clusters - 0.5,
              interpolation="nearest")
    counts = np.bincount(clusters.labels[clusters.labels >= 0], minlength=clusters.clusters)
    ax.legend(handles=[Patch(color=SERIES[c], label=f"Cluster {c}: {counts[c]} cells") for c in range(clusters.clusters)],
              loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    ax.set_title("Cluster map")

    for ax in (axes[0, 0], axes[1, 0], axes[1, 1]):
        ax.set_xticks([])
        ax.set_yticks([])
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("recording", nargs="?", help="a recording, or a folder of recordings")
    ap.add_argument("out", help="the results folder")
    ap.add_argument("--synthetic", action="store_true", help="make a small recording in OUT and run on that")
    ap.add_argument("--fs", type=float, help="frames / s, when the recording does not say")
    ap.add_argument("--tau", type=float, default=1.0, help="the indicator's decay time (s)")
    ap.add_argument("--figure", help="a .png to draw (needs matplotlib)")
    ap.add_argument("--quiet", action="store_true", help="no progress lines")
    # `tutorial.py --synthetic OUT`: one path, the results folder
    args = ap.parse_args(argv)
    if args.synthetic:
        recording, fs = synthetic_recording(pathlib.Path(args.out) / "recording"), args.fs or 30.0
    elif args.recording is None:
        ap.error("a recording is needed (or --synthetic)")
    else:
        recording, fs = args.recording, args.fs
    found = analyse(recording, pathlib.Path(args.out) / "results" if args.synthetic else args.out, fs, args.tau,
                    progress=not args.quiet)
    if args.figure:
        figure(found, args.figure)
    return found


if __name__ == "__main__":
    main()
