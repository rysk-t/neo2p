"""Convert a trusted neoSoma CNN 1.0 Max state dict once, outside the product.

Requires NumPy and PyTorch >= 2.6. Never use an untrusted checkpoint. Only the
fixed, little-endian .n2pm file is consumed by neo2p and neo2p-view.
"""
import argparse
import hashlib
from pathlib import Path
import struct
import sys


def convert(source, destination):
    import torch
    if tuple(map(int, torch.__version__.split(".")[:2])) < (2, 6):
        raise RuntimeError("PyTorch >= 2.6 required for conversion")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
    try:
        from neo2p._residual_cnn import load_model
    finally:
        sys.path.pop(0)

    # Reuse the strict loader, including its shape, key, finite and geometry checks.
    with torch.device("cpu"):
        model, digest = load_model(source)
    state = model.state_dict()
    if len(state) != 150:
        raise ValueError("the state dict does not match the native Max v1 architecture")
    data = bytearray(struct.pack("<8sII32s", b"N2PMAX\0\0", 1, len(state), bytes.fromhex(digest)))
    for key, tensor in state.items():
        if key.endswith(("running_var", "num_batches_tracked")) and (tensor < 0).any():
            raise ValueError(f"{key} must be nonnegative")
        if tensor.dtype == torch.float32 and not torch.isfinite(tensor.to(torch.bfloat16)).all():
            raise ValueError(f"{key} exceeds the finite bfloat16 range")
        kind, dtype = {torch.float32: (1, "<f4"), torch.int64: (2, "<i8")}[tensor.dtype]
        name = key.encode("ascii")
        if len(name) >= 64 or tensor.ndim > 4:
            raise ValueError(f"Unsupported tensor {key}")
        shape = (*tensor.shape, *([0] * (4 - tensor.ndim)))
        data.extend(struct.pack("<64s6I", name, kind, tensor.ndim, *shape))
        data.extend(tensor.detach().numpy().astype(dtype, copy=False).tobytes(order="C"))
    data.extend(hashlib.sha256(data).digest())
    if len(data) != 2_838_324:
        raise ValueError("unexpected native Max v1 file size")
    with Path(destination).open("xb") as out:
        out.write(data)
    print(f"Source SHA-256 {digest}")
    print(f"Max v1, {len(state)} tensors, {len(data)} bytes, SHA-256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="trusted .pt state dict")
    parser.add_argument("destination", type=Path, help="new .n2pm file")
    args = parser.parse_args()
    convert(args.source, args.destination)
