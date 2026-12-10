"""Bars of the three-tool motion-correction benchmark (tools/bench_mc3.py): the median of the rounds as the bar, each round
as a dot, the range (min to max) as an error bar. The style of tools/plot_benchmark.py, SVG light and dark.

    python tools/plot_mc3.py ROOT [--raw r1=MEASURES.json] [--raw r2=...] [--out docs/images]

ROOT holds r1/ and r2/, each with one folder per round and tool (r<round>_<neo2p|suite2p|caiman>/result.json).
--raw: the uncorrected movie's measures ({"...": {"frame_corr": .., "residual_px": ..}}), drawn grey.
Writes OUT/benchmark_mc3_<r1|r2>_<time|corr|resid>[_dark].svg.
"""
import glob
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_benchmark as pb  # noqa: E402

TOOLS = [("neo2p", "neo2p 0.9.4 (CPU only)"), ("suite2p", "suite2p 1.1.0, GPU (CUDA)"), ("caiman", "CaImAn 1.13.2 (CPU, 14 processes)")]
SURFACE = {"light": "#ffffff", "dark": "#0d1117"}  # the dots' ring: the page behind (GitHub's)
RECS = {"r1": "recording 1 (2048 × 2048 × 5000 frames)", "r2": "recording 2 (512 × 512 × 18000 frames)"}


def nice_max(v):
    """The axis maximum and tick step: 1, 2, 2.5, 5 times a power of ten, the largest value under 92 % of it."""
    import math
    e = 10 ** math.floor(math.log10(v))
    for f in (1, 1.5, 2, 2.5, 3, 5, 7.5, 10, 15, 20):
        m = f * e
        if v <= m * 0.92:
            return m, m / 5
    return 20 * e, 4 * e


def chart(rows, mode, title, label, fmt="{:.1f} s", note="bar: median of the rounds; dots: each round; line: min to max"):
    """rows: [(name, [the value of each round], reference)]: a reference row (the uncorrected movie) drawn in grey."""
    c = pb.MODE[mode]
    allv = [v for _, vs, _ in rows for v in vs]
    vmax, step = nice_max(max(allv))
    ticks = [i * step for i in range(int(round(vmax / step)) + 1)]
    plot_w = pb.W - pb.PAD_L - pb.PAD_R - 70  # room at the tip for "median (min-max)"
    x = lambda v: pb.PAD_L + plot_w * v / vmax
    out, y = [], 8
    out.append(f'<text x="{pb.PAD_L}" y="{y + 12}" font-size="13" font-weight="600" fill="{c["ink"]}">{pb.esc(title)}</text>')
    y += 18
    out.append(f'<text x="{pb.PAD_L}" y="{y + 11}" font-size="12" fill="{c["ink2"]}">{pb.esc(note)}</text>')
    y += 24
    top = y
    marks, bands = [], []
    for name, vs, ref in rows:
        marks.append(f'<text x="{pb.PAD_L}" y="{y + 12}" font-size="13" fill="{c["ink"]}">{pb.esc(name)}</text>')
        y += 18
        bands.append((y - 4, y + pb.BAR + 4))
        med = statistics.median(vs)
        marks.append(pb.bar(pb.PAD_L, x(med), y, c["axis"] if ref else c["s1"], True))
        lo, hi, cy = min(vs), max(vs), y + pb.BAR / 2
        if x(hi) - x(lo) >= 1:  # the error bar: the range, with caps
            marks.append(f'<line x1="{x(lo):.1f}" y1="{cy}" x2="{x(hi):.1f}" y2="{cy}" stroke="{c["ink"]}" stroke-width="1.5"/>')
            for v in (lo, hi):
                marks.append(f'<line x1="{x(v):.1f}" y1="{cy - 6}" x2="{x(v):.1f}" y2="{cy + 6}" stroke="{c["ink"]}" stroke-width="1.5"/>')
        for k, v in enumerate(vs if len(vs) > 1 else []):  # the rounds, spread a little up and down so that equal ones stay apart
            dy = (k - (len(vs) - 1) / 2) * 5
            marks.append(f'<circle cx="{x(v):.1f}" cy="{cy + dy:.1f}" r="4" fill="{c["ink"]}" stroke="{SURFACE[mode]}" stroke-width="2"/>')
        tip = (fmt.format(med) + f" ({fmt.format(lo).split()[0]}–{fmt.format(hi).split()[0]})") if len(vs) > 1 and hi > lo else fmt.format(med)
        marks.append(f'<text x="{max(x(hi), x(med)) + 10:.1f}" y="{y + 16.5}" font-size="13" font-weight="600" fill="{c["ink"]}">{pb.esc(tip)}</text>')
        y += pb.BAR + 14
    bottom = y - 8
    grid = [f'<line x1="{x(0):.1f}" y1="{top}" x2="{x(0):.1f}" y2="{bottom}" stroke="{c["axis"]}" stroke-width="1"/>']
    grid += [f'<line x1="{x(v):.1f}" y1="{a}" x2="{x(v):.1f}" y2="{b}" stroke="{c["grid"]}" stroke-width="1"/>' for v in ticks if v for a, b in bands]
    labels = [f'<text x="{x(v):.1f}" y="{bottom + 16}" font-size="12" text-anchor="middle" fill="{c["ink2"]}">{v:g}</text>' for v in ticks]
    h = bottom + 26
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{pb.W}" height="{h}" viewBox="0 0 {pb.W} {h}" role="img" '
            f'aria-label="{pb.esc(label)}" font-family="{pb.FONT}">\n<title>{pb.esc(label)}</title>\n'
            + "\n".join(out + grid + marks + labels) + "\n</svg>\n")


MEASURES = [  # (key, file part, title, value format, note)
    ("seconds", "time", "Motion correction, {rec}, seconds", "{:.1f} s",
     "motion correction and writing the corrected movie; bar: median of the rounds; dots: each round; line: min to max"),
    ("frame_corr", "corr", "Frame correlation with the mean image, {rec} (higher is better)", "{:.3f}",
     "mean over up to 2000 frames, 30 px border cropped; grey: the uncorrected movie"),
    ("residual_px", "resid", "Residual motion, {rec}, pixels (lower is better)", "{:.3f} px",
     "RMS shift of 20-frame means against the mean image, 30 px border cropped; grey: the uncorrected movie"),
]


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--raw", action="append", default=[], help="REC=PATH: the uncorrected movie's measures")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "images"))
    a = ap.parse_args()
    root, outdir = a.root, a.out
    RAW = dict(x.split("=", 1) for x in a.raw)
    os.makedirs(outdir, exist_ok=True)
    table = {}
    for rec, recname in RECS.items():
        res = {}
        for key, name in TOOLS:
            rs = []
            for f in sorted(glob.glob(os.path.join(root, rec, f"r*_{key}", "result.json"))):
                with open(f, encoding="utf-8") as fh:
                    rs.append(json.load(fh))
            if rs:
                res[name] = rs
        if not res:
            continue
        raw = None
        if rec in RAW:
            with open(RAW[rec], encoding="utf-8") as fh:
                raw = next(iter(json.load(fh).values()))
        table[rec] = {}
        for key, part, title, fmt, note in MEASURES:
            rows = [(name, [r[key] for r in rs if key in r], False) for name, rs in res.items()]
            rows = [r for r in rows if r[1]]
            if key != "seconds" and raw and key in raw:
                rows.insert(0, ("uncorrected", [raw[key]], True))
            table[rec][key] = {n: v for n, v, _ in rows}
            ttl = title.format(rec=recname)
            label = ttl + ": " + "; ".join(f"{n}: median {statistics.median(v):.4g}" + (", rounds " + ", ".join(f"{x:.4g}" for x in v) if len(v) > 1 else "") for n, v, _ in rows)
            for mode in ("light", "dark"):
                with open(os.path.join(outdir, f"benchmark_mc3_{rec}_{part}{'' if mode == 'light' else '_dark'}.svg"), "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(chart(rows, mode, ttl, label, fmt, note))
    print(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
