"""neoSoma CNN Max 1.1ribo-beta: the weights as neo2p reads them, converted once from the training output.

    python tools/convert_max11_weights.py WEIGHTS_DIR OUT.n2pm

WEIGHTS_DIR holds weights.npz and spec.json (format neosoma-cnn-1.1-npz-v1). The file and every array are checked
against the SHA-256 values of spec.json before anything is written, and an existing OUT is not overwritten. Needs
numpy only; no checkpoint code is run (allow_pickle is off).

The file, little-endian: "N2PM11\\0\\0", uint32 version 1, uint32 number of tensors (99), the SHA-256 of weights.npz
(32 bytes); for each tensor a 64-byte zero-padded ASCII name, uint32 type (1 float32, 3 bfloat16), uint32 number of
dimensions, four uint32 sizes (zero-padded), the values in C order; then the SHA-256 of all the bytes before it.
The convolutions the network computes in bfloat16 keep their weights in that type (the upper 16 bits of the float32
value rounded to nearest, ties to even), which is the value the inference uses; the others stay float32.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

FORMAT, ARCHITECTURE = "neosoma-cnn-1.1-npz-v1", "dynamic-mask-48x96x160-v1"
WIDTHS = (48, 96, 160)
INPUTS = 26


def layout():
    """(name, shape, bfloat16) of every tensor, in the file's order."""
    a, b, c = WIDTHS
    out = []

    def conv(name, co, ci, k, bias=False, half=True):
        out.append((name + ".weight", (co, ci, k, k), half))
        if bias:
            out.append((name + ".bias", (co,), half))

    def norm(name, ch):
        out.append((name + ".weight", (ch,), False))
        out.append((name + ".bias", (ch,), False))

    def res(name, ch, n):
        for i in range(n):
            conv(f"{name}.{i}.f.0", ch, ch, 3); norm(f"{name}.{i}.f.1", ch)
            conv(f"{name}.{i}.f.3", ch, ch, 3); norm(f"{name}.{i}.f.4", ch)

    conv("stem.0", a, INPUTS, 3); norm("stem.1", a)
    res("e1", a, 2)
    conv("d1.0", b, a, 2); norm("d1.1", b)
    res("e2", b, 3)
    conv("d2.0", c, b, 2); norm("d2.1", c)
    res("e3", c, 4)
    conv("u2", b, c, 1, bias=True)
    res("f2", b, 2)
    conv("u1", a, b, 1, bias=True)
    res("f1", a, 2)
    conv("maps", 2, a, 1, bias=True)
    conv("feat", 16, a, 1, bias=True)
    conv("ctrl.0", 128, a + b, 1, bias=True, half=False)
    conv("ctrl.2", 234, 128, 1, bias=True, half=False)
    return out


def bfloat16(values):
    u = np.ascontiguousarray(values, "<f4").view("<u4")
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")


def convert(folder, target):
    folder = Path(folder)
    spec = json.loads((folder / "spec.json").read_text(encoding="utf-8"))
    if spec.get("format") != FORMAT or spec.get("architecture", {}).get("name") != ARCHITECTURE:
        raise ValueError("not a neoSoma CNN 1.1 weights folder this converter knows")
    raw = (folder / "weights.npz").read_bytes()
    source = hashlib.sha256(raw).digest()
    if source.hex() != spec["weights_npz_sha256"]:
        raise ValueError("weights.npz differs from spec.json")
    with np.load(folder / "weights.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    tensors = layout()
    if sorted(arrays) != sorted(n for n, _, _ in tensors) or sorted(arrays) != sorted(spec["tensors"]):
        raise ValueError("tensor names differ from the architecture")
    body = bytearray(b"N2PM11\0\0")
    body += np.array([1, len(tensors)], "<u4").tobytes() + source
    for name, shape, half in tensors:
        a = arrays[name]
        if a.dtype != np.dtype("<f4") or a.shape != shape:
            raise ValueError(f"wrong type or shape for {name}")
        if hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() != spec["tensors"][name]["sha256"]:
            raise ValueError(f"{name} differs from spec.json")
        if not np.isfinite(a).all():
            raise ValueError(f"nonfinite value in {name}")
        body += name.encode("ascii").ljust(64, b"\0")
        body += np.array([3 if half else 1, len(shape), *shape, *([0] * (4 - len(shape)))], "<u4").tobytes()
        if half:
            h = bfloat16(a)
            if (h & 0x7F80 == 0x7F80).any():
                raise ValueError(f"{name} overflows bfloat16")
            body += h.tobytes()
        else:
            body += np.ascontiguousarray(a, "<f4").tobytes()
    body += hashlib.sha256(body).digest()
    with open(target, "xb") as f:
        f.write(body)
    return hashlib.sha256(body).hexdigest(), len(body), source.hex()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    digest, size, source = convert(sys.argv[1], sys.argv[2])
    print(f"{sys.argv[2]}: {size} bytes, SHA-256 {digest} (weights.npz {source})")
