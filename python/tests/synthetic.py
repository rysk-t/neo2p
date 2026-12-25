"""A small synthetic recording for the tests: blobs that blink on a background, with a little jitter and noise.

Written as a plain multi-page TIFF (16-bit unsigned, uncompressed, little-endian) with numpy alone, so the tests
need nothing but numpy.
"""
import struct

import numpy as np


def movie(frames=400, size=128, cells=14, seed=0):
    """(frames, size, size) uint16, the same for the same arguments."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy = rng.uniform(12, size - 12, cells), rng.uniform(12, size - 12, cells)
    r = rng.uniform(3.0, 4.5, cells)
    amp = rng.uniform(300, 700, cells)
    blobs = np.stack([np.exp(-((xx - cx[i]) ** 2 + (yy - cy[i]) ** 2) / (2 * r[i] ** 2)) for i in range(cells)]).astype(np.float32)
    base = 300 + 60 * np.sin(xx / 37.0) * np.cos(yy / 53.0) + np.tensordot(amp * 0.3, blobs, axes=1)
    kernel = np.exp(-np.arange(60) / 15.0).astype(np.float32)
    act = np.stack([np.convolve((rng.random(frames) < 0.02).astype(np.float32), kernel)[:frames] for _ in range(cells)], 1)
    dx, dy = np.rint(rng.normal(0, 0.7, frames)).astype(int), np.rint(rng.normal(0, 0.7, frames)).astype(int)
    out = np.empty((frames, size, size), np.uint16)
    for t in range(frames):
        img = base + np.tensordot(amp * act[t], blobs, axes=1)
        img = np.roll(img, (dy[t], dx[t]), (0, 1))
        img = rng.poisson(np.maximum(img, 0) * 0.5) * 2.0 + rng.normal(0, 8, (size, size))
        out[t] = np.clip(img, 0, 32767).astype(np.uint16)
    return out


def write_tiff(path, mov, *, ad_zero=None):
    """mov (T, H, W) uint16 as a classic TIFF, a page per frame."""
    mov = np.ascontiguousarray(mov, dtype="<u2")
    T, H, W = mov.shape
    desc = b"" if ad_zero is None else f"ad_zero={ad_zero}\n\0".encode("ascii")
    tags = 11 if desc else 10
    ifd_size = 2 + tags * 12 + 4 + len(desc) + len(desc) % 2
    page = H * W * 2
    if 8 + T * (ifd_size + page) >= 2**32:
        raise ValueError("too large for a classic TIFF")
    with open(path, "wb") as f:
        f.write(struct.pack("<2sHI", b"II", 42, 8))
        for t in range(T):
            ifd = f.tell()
            data = ifd + ifd_size
            entries = [(256, 4, W), (257, 4, H), (258, 3, 16), (259, 3, 1), (262, 3, 1), (273, 4, data),
                       (277, 3, 1), (278, 4, H), (279, 4, page), (339, 3, 1)]
            if desc:
                entries.insert(5, (270, 2, ifd + 2 + tags * 12 + 4))
            f.write(struct.pack("<H", tags))
            for tag, kind, value in entries:
                f.write(struct.pack("<HHII", tag, kind, len(desc) if kind == 2 else 1, value))
            f.write(struct.pack("<I", data + page if t + 1 < T else 0))
            f.write(desc + b"\0" * (len(desc) % 2))
            f.write(mov[t].tobytes())
