# neo2p: offline processing of two-photon calcium imaging recordings.
# Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
"""A suite2p project edited by neo2p, checked from suite2p's side (2026-12-10).

    python tools/check_suite2p_roundtrip.py ORIGINAL_SUITE2P EDITED_SUITE2P [--gui]

ORIGINAL_SUITE2P is a folder suite2p wrote (holding plane0); EDITED_SUITE2P a copy of it that neo2p opened and edited
(the window, or build\\neo2p_suite2p_project_test.exe --real EDITED_SUITE2P). Run in the Python environment of the
suite2p that wrote it (0.14 or 1.x). Checked for plane0: the files load with numpy and agree in their ROI count;
ops.npy is the original, byte for byte; every ROI that is in both keeps each key and value suite2p wrote; a ROI neo2p
added has the keys suite2p's GUI reads; suite2p_original holds the first files. With --gui (pip install "suite2p[gui]"):
suite2p's own main window opens the edited stat.npy without a screen. Exit code 0 if all hold.
"""
import os, sys
import numpy as np

args = [a for a in sys.argv[1:] if not a.startswith("--")]
gui = "--gui" in sys.argv
if len(args) != 2:
    sys.exit(__doc__)
orig, edit = (os.path.join(a, "plane0") for a in args)
problems = []


def check(ok, what):
    print(("ok      " if ok else "PROBLEM ") + what)
    if not ok:
        problems.append(what)


def same(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind == "f")
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    return type(a) is type(b) and a == b


def raw(path):
    with open(path, "rb") as f:
        return f.read()


stat0 = np.load(os.path.join(orig, "stat.npy"), allow_pickle=True)
stat = np.load(os.path.join(edit, "stat.npy"), allow_pickle=True)
ops = np.load(os.path.join(edit, "ops.npy"), allow_pickle=True).item()
F, Fneu, spks = (np.load(os.path.join(edit, n)) for n in ("F.npy", "Fneu.npy", "spks.npy"))
iscell = np.load(os.path.join(edit, "iscell.npy"))
n = len(stat)
print("suite2p", ops.get("suite2p_version", ops.get("version")), "| numpy", np.__version__, "| ROIs", len(stat0), "->", n)
check(stat.dtype == object and stat.ndim == 1 and all(isinstance(s, dict) for s in stat), "stat.npy is an array of dictionaries")
check(F.shape == (n, ops["nframes"]) and Fneu.shape == F.shape and spks.shape == F.shape and F.dtype == np.float32, "F, Fneu, spks: one row a ROI")
check(iscell.shape == (n, 2), "iscell.npy: one row a ROI")
check(raw(os.path.join(edit, "ops.npy")) == raw(os.path.join(orig, "ops.npy")), "ops.npy is suite2p's own, unchanged")

key = lambda s: (np.asarray(s["ypix"]).tobytes(), np.asarray(s["xpix"]).tobytes())
before = {key(s): s for s in stat0}
kept = added = 0
for s in stat:
    s0 = before.get(key(s))
    if s0 is None:
        added += 1
        need = ["ypix", "xpix", "lam", "med", "npix", "radius", "aspect_ratio", "compact", "footprint", "npix_norm", "skew", "std", "overlap", "soma_crop"]
        check(all(k in s for k in need), "an added ROI has the keys suite2p reads (%d px)" % len(s["ypix"]))
        check(s["ypix"].dtype == stat0[0]["ypix"].dtype and s["lam"].dtype == stat0[0]["lam"].dtype and isinstance(s["med"], list),
              "an added ROI's arrays are typed as suite2p's")
        check(all(type(s[k]) is type(stat0[0][k]) for k in s if k in stat0[0]), "an added ROI's values are typed as suite2p's")
    else:
        kept += 1
        if not (list(s.keys()) == list(s0.keys()) and all(same(s[k], s0[k]) for k in s0)):
            check(False, "a kept ROI differs from what suite2p wrote")
check(kept > 0, "%d ROIs kept with every key and value suite2p wrote, %d added" % (kept, added))
keep = os.path.join(edit, "suite2p_original")
for name in ("stat.npy", "iscell.npy", "F.npy", "Fneu.npy", "spks.npy"):
    if os.path.exists(os.path.join(keep, name)):
        check(raw(os.path.join(keep, name)) == raw(os.path.join(orig, name)), "suite2p_original\\%s is suite2p's first %s" % (name, name))
check(os.path.exists(os.path.join(keep, "stat.npy")) == (raw(os.path.join(edit, "stat.npy")) != raw(os.path.join(orig, "stat.npy"))),
      "stat.npy kept exactly when it was replaced")

if gui:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qtpy import QtWidgets
    from suite2p.gui import gui2p
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = gui2p.MainWindow(statfile=os.path.join(edit, "stat.npy"))
    w.resize(1600, 1000); w.show(); app.processEvents()
    check(bool(getattr(w, "loaded", False)) and len(w.stat) == n, "suite2p's main window loads it (%d ROIs, %d cells)" % (len(w.stat), int(w.iscell.sum())))
    for view in range(4):
        try:
            w.ops_plot["view"] = view
            if hasattr(w, "update_plot"): w.update_plot()
        except Exception as e:
            check(False, "suite2p's view %d: %r" % (view, e))
    app.processEvents()
    w.grab().save(os.path.join(edit, "suite2p_gui_roundtrip.png"))

print("ALL OK" if not problems else "%d PROBLEM(S)" % len(problems))
sys.exit(1 if problems else 0)
