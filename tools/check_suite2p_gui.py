# neo2p: offline processing of two-photon calcium imaging recordings.
# Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
"""neo2p's results opened in suite2p's own GUI, without a screen (2026-11-28).

    python tools/check_suite2p_gui.py OUTDIR/plane0/stat.npy [PICTURES_DIR]

Run in the Python environment where suite2p (0.14 or 1.x, with its GUI: pip install "suite2p[gui]") is installed. Qt
draws offscreen (QT_QPA_PLATFORM=offscreen). suite2p's main window opens the plane's stat.npy as File > Load does (with
F, Fneu, spks, iscell and ops beside it), its views are drawn; its registered-binary player (View registered binary)
opens ops.npy's reg_file (neo2p --run ... --data-bin) and steps through frames. Pictures of both are saved in
PICTURES_DIR (default: beside stat.npy). Exit code 0 if both loaded.
"""
import os, sys, numpy as np
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from qtpy import QtWidgets
from suite2p.gui import gui2p, reggui
stat = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(stat))
app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
w = gui2p.MainWindow(statfile=stat)
w.resize(1600, 1000); w.show(); app.processEvents()
ok = bool(getattr(w, "loaded", False))
print("main window loaded:", ok, "| ROIs", len(w.stat), "| cells", int(w.iscell.sum()), "| Ly x Lx", w.ops["Ly"], w.ops["Lx"], "| frames", w.Fcell.shape[1])
for view in range(4):  # ROIs, mean image, enhanced mean, correlation map
    try:
        w.ops_plot["view"] = view
        if hasattr(w, "update_plot"): w.update_plot()
    except Exception as e:
        print("view", view, "failed:", repr(e)); ok = False
app.processEvents()
w.grab().save(os.path.join(out, "suite2p_gui.png"))
bp = reggui.BinaryPlayer(w)
bp.openFile(os.path.join(os.path.dirname(stat), "ops.npy"), True)
app.processEvents()
loaded = getattr(bp, "loaded", None)
print("binary player loaded:", loaded, "| frames", getattr(bp, "nframes", None), "| reg file", getattr(bp, "reg_loc", None))
for _ in range(3): bp.next_frame()
app.processEvents()
bp.grab().save(os.path.join(out, "suite2p_binary.png"))
ok = ok and bool(loaded)
print("ALL OK" if ok else "PROBLEM")
sys.exit(0 if ok else 1)
