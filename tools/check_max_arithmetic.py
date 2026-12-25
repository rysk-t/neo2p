"""Reproduce the binary32 exp2 and reciprocal-square-root quadratics used by Max.

Developer verification only. The input is the full reduced mantissa domain of
each elementary function. No checkpoint, recording or reference kit is used.
For the segment and square construction see SFU-Sim, arXiv:2611.13879.
"""
import argparse
from pathlib import Path

import numpy as np


HEADER = """// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// Q40 coefficients for residual_scalar.cpp. See tools/check_max_arithmetic.py.
"""


def capture():
    """Probe the same elementary functions with CUDA-enabled PyTorch 2.9.1."""
    import torch
    x = torch.arange(1 << 23, dtype=torch.int32, device="cuda")
    return (torch.exp2(x.float() * (2.0 ** -23)).cpu().numpy(),
            torch.rsqrt((x + (127 << 23)).view(torch.float32)).cpu().numpy(),
            torch.rsqrt((x + (128 << 23)).view(torch.float32)).cpu().numpy())


def coefficients(values, name):
    exp2 = name == "exp2Table"
    if values.shape != (1 << 23,) or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError(f"invalid arithmetic samples for {name}")
    # Six segment bits leave a 17-bit offset. The truncated square uses
    # the upper 15 bits of that offset, including a carry from column 14.
    x = np.arange(1 << 17, dtype=np.int64)
    v = x >> 2
    square = sum(((v >> i) & 1) * (v >> (14 - i)) for i in range(15)) >> 1
    basis = np.stack((np.ones(len(x)), x, square), axis=1)
    unit = 1 << (17 if exp2 else 16)  # one output ulp in Q40
    for segment, y in enumerate(values.reshape(64, -1)):
        target = np.rint(y.astype(np.float64) * 2**40).astype(np.int64)
        # Least squares only suggests the slope and curvature. The exact
        # rounding interval at every point then bounds the constant.
        _, b, a = np.linalg.lstsq(basis, target, rcond=None)[0]
        b = 4 * int(round(b / 4)) if exp2 else int(round(b))
        a = 4 * int(round(a / 4))
        shifted = target - b * x - a * square
        if exp2:
            lower, upper = shifted, shifted + unit - 1
        else:
            # Use a lower tie for the measured instruction with these Q40 coefficients.
            # We handle exact powers of four separately in inverseRoot().
            lower, upper = shifted - unit // 2 + 1, shifted + unit // 2
            if segment == 0 and name == "evenRoot":
                if y[0] != 1:
                    raise ValueError("expected an exact reciprocal square root of one")
                lower, upper = lower[1:], upper[1:]
        lo, hi = int(lower.max()), int(upper.min())
        if lo > hi:
            raise ValueError(f"no exact quadratic for segment {segment} ({lo} > {hi})")
        # Prefer the simplest aligned integer if several constants are equivalent.
        c = lo
        for bit in range(1, 41):
            aligned = (lo + (1 << bit) - 1) >> bit << bit
            if aligned > hi:
                break
            c = aligned
        yield c, b, a


def build(arrays):
    text = HEADER
    for name, values in zip(("exp2Table", "evenRoot", "oddRoot"), arrays):
        rows = list(coefficients(values, name))
        text += f"constexpr Quadratic {name}[64] = {{\n"
        for i in range(0, 64, 2):
            text += "    " + " ".join("{%13d, %6d, %4d}," % row for row in rows[i:i + 2]) + "\n"
        text += "};\n"
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", required=True, help="probe the current CUDA device")
    parser.add_argument("--output", type=Path, help="write a new file instead of checking the shipped coefficients")
    args = parser.parse_args()
    text = build(capture())
    if args.output:
        with args.output.open("xb") as out:
            out.write(text.encode("ascii"))
    else:
        path = Path(__file__).resolve().parents[1] / "src" / "cnn" / "residual_coefficients.inc"
        if text != path.read_text(encoding="ascii"):
            raise SystemExit(f"the CUDA arithmetic on this system differs from {path.name}")
        print("All three reduced domains match (3 x 2^23 inputs).")


if __name__ == "__main__":
    main()
