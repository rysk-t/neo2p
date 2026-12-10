"""ScanImage 4 TIFFs rewritten as plain TIFFs: every page, the same values (docs/benchmark.md, CaImAn on recording 2).

CaImAn reads these files through tifffile's ScanImage shortcut, which leaves out each file's last page.

    python tools/tiff_plain.py SRC_FOLDER DST_FOLDER
"""
import os
import sys

import numpy as np
import tifffile


def main():
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    for f in sorted(x for x in os.listdir(src) if x.lower().endswith((".tif", ".tiff"))):
        with tifffile.TiffFile(os.path.join(src, f), is_scanimage=False) as t:
            a = np.stack([p.asarray() for p in t.pages])
        tifffile.imwrite(os.path.join(dst, f), a, photometric="minisblack")
        print(f, a.shape, a.dtype, flush=True)


if __name__ == "__main__":
    main()
