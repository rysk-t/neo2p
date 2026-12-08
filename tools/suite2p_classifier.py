# neo2p: offline processing of two-photon calcium imaging recordings.
# Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
# Reproduces the fit in suite2p 1.1 (https://github.com/MouseLand/suite2p), Copyright (C) 2023 Howard Hughes Medical Institute, Authored by Carsen Stringer and Marius Pachitariu; GPL-3.0: classification/classifier.py (Classifier._fit),
# and scikit-learn's liblinear logistic regression (BSD-3-Clause). Modified: numpy alone (2026).

"""suite2p's cell classifier (its classifier.npy, or a user's classifier_user.npy) as the json neo2p reads (--classifier).

suite2p fits its classifier when it loads the file (classification/classifier.py, Classifier._fit); this does the same fit
with numpy alone (scipy and scikit-learn are not needed): the 100 quantile nodes of each statistic over the training ROIs,
the fraction of cells between nodes smoothed along the nodes (scipy's gaussian_filter, sigma 2, reflect, truncate 4), the
log-odds, and the logistic regression (scikit-learn's liblinear: L2, C 100, the intercept a regularised feature of 1)
solved by Newton's method. suite2p's file is GPL-3.0 data from suite2p, so it is converted on the user's machine rather
than kept in neo2p.

usage: python suite2p_classifier.py CLASSIFIER.npy OUT.json [--keys skew,npix_norm,compact]
"""
import json
import sys

import numpy as np


def gaussian_filter_axis0(p, sigma=2.0, truncate=4.0):
    """scipy.ndimage.gaussian_filter1d(p, sigma, axis=0), mode reflect"""
    lw = int(truncate * sigma + 0.5)
    x = np.arange(-lw, lw + 1)
    w = np.exp(-0.5 * x**2 / sigma**2)
    w /= w.sum()
    n = p.shape[0]
    idx = np.arange(-lw, n + lw)
    while (idx < 0).any() or (idx >= n).any():  # reflect: d c b a | a b c d | d c b a
        idx = np.where(idx < 0, -idx - 1, idx)
        idx = np.where(idx >= n, 2 * n - idx - 1, idx)
    pe = p[idx]
    out = np.zeros_like(p)
    for k in range(2 * lw + 1):
        out += w[k] * pe[k:k + n]
    return out


def logp_of(stats, grid, p):
    logp = np.zeros(stats.shape)
    for n in range(stats.shape[1]):
        x = stats[:, n].copy()
        x[x < grid[0, n]] = grid[0, n]
        x[x > grid[-1, n]] = grid[-1, n]
        x[np.isnan(x)] = grid[0, n]
        ibin = np.digitize(x, grid[:, n], right=True) - 1
        logp[:, n] = np.log(p[ibin, n] + 1e-6) - np.log(1 - p[ibin, n] + 1e-6)
    return logp


def fit_lr(X, y01, C=100.0, iters=100):
    """min 0.5 |w|^2 + C sum log(1 + exp(-y w.x)), x with a 1 appended (liblinear's bias, regularised)"""
    Xb = np.hstack([X, np.ones((X.shape[0], 1))])
    y = np.where(y01 > 0.5, 1.0, -1.0)
    w = np.zeros(Xb.shape[1])
    for _ in range(iters):
        m = y * (Xb @ w)
        s = 1 / (1 + np.exp(m))  # sigma(-m)
        g = w - C * (Xb.T @ (s * y))
        d = s * (1 - s)
        H = np.eye(len(w)) + C * (Xb.T * d) @ Xb
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-12:
            break
    return w[:-1], w[-1]


def main():
    args = sys.argv[1:]
    if len(args) < 2:
        print(__doc__)
        sys.exit(2)
    keys = ["skew", "npix_norm", "compact"]
    if "--keys" in args:
        keys = args[args.index("--keys") + 1].split(",")
    model = np.load(args[0], allow_pickle=True).item()
    mkeys = np.array(model["keys"])
    ikey = np.isin(mkeys, keys)  # suite2p keeps the file's order
    keys = mkeys[ikey].tolist()
    stats = np.array(model["stats"])[:, ikey].astype(np.float64)
    iscell = np.array(model["iscell"]).astype(np.float64).ravel()
    nodes = 100
    ncells, nstats = stats.shape
    ssort = np.sort(stats, axis=0)
    isort = np.argsort(stats, axis=0)
    ix = np.linspace(0, ncells - 1, nodes).astype("int32")
    grid = ssort[ix, :]
    p = np.zeros((nodes - 1, nstats))
    for j in range(nodes - 1):
        for k in range(nstats):
            p[j, k] = np.mean(iscell[isort[ix[j]:ix[j + 1], k]])
    p = gaussian_filter_axis0(p)
    coef, intercept = fit_lr(logp_of(stats, grid, p), iscell)
    json.dump({"source": args[0], "keys": keys, "grid": grid.T.tolist(), "p": p.T.tolist(), "coef": coef.tolist(),
               "intercept": float(intercept), "training_rois": int(ncells)}, open(args[1], "w"))
    print("keys", keys, "coef", coef, "intercept", intercept)


if __name__ == "__main__":
    main()
