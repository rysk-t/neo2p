// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "cnn/residual_scalar.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace neo2p::cnn::residual {
namespace {

// One ulp at a bfloat16 rounding boundary can affect downstream masks. Model
// the scalar primitives using fixed-point piecewise quadratics (see SFU-Sim,
// arXiv:2611.13879, Table IV). Coefficients depend only on the two elementary
// functions, not the CNN, its weights or its input. Evaluate in Q40.
struct Quadratic {
    int64_t constant;
    int32_t linear, squared;
};

#include "cnn/residual_coefficients.inc"

int64_t evaluate(const Quadratic (&table)[64], uint32_t phase) {
    const auto& p = table[phase >> 17];
    const uint32_t x = phase & 0x1ffff;
    // In the 15-bit square keep partial products i+j >= 14. Column
    // 14 carries into the result but is itself dropped by the last shift.
    const uint32_t v = x >> 2;
    uint32_t square = 0;
    for (unsigned i = 0; i < 15; ++i)
        if (v & (1u << i)) square += v >> (14 - i);
    return p.constant + int64_t(p.linear) * x + int64_t(p.squared) * (square >> 1);
}

float exponential(float x) {
    // Split off a whole power of two. Two fused operations preserve the
    // reduced log2 argument, including the low part of log2(e).
    const float a = std::clamp(std::fma(x, 0x1.77313ap-8f, .5f), 0.f, 1.f);
    const int n = int(double(a) * 252) - 126;
    const float fraction = std::fma(x, 0x1.4ae0cp-26f, std::fma(x, 0x1.715476p0f, float(-n)));
    const uint32_t code = uint32_t(std::abs(fraction) * 0x1p23f);
    const int whole = int(code >> 23);
    const uint32_t phase = (fraction < 0 ? ~code : code) & 0x7fffff;
    const auto mantissa = evaluate(exp2Table, phase) >> 17;
    return std::ldexp(float(mantissa), n + (fraction < 0 ? -1 - whole : whole) - 23);
}

}  // namespace

float inverseRoot(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    const int e = int(bits >> 23) - 127;
    const int odd = e & 1;
    const uint32_t phase = bits & 0x7fffff;
    if (!odd && !phase) return std::ldexp(1.f, -e / 2);  // exact powers of four
    const auto y = evaluate(odd ? oddRoot : evenRoot, phase);
    // Round to nearest, ties toward the lower value. The reduced root lies in [0.5, 1].
    const auto mantissa = (y + 0x7fff) >> 16;
    return std::ldexp(float(mantissa), -24 - (e - odd) / 2);
}

float probability(float z) {
    // Beyond these bounds 1 + exp(-z) rounds to 1 or overflows in float32.
    if (z > 17) return 1;
    if (z < -89) return 0;
    return 1.f / (1.f + exponential(-z));
}

}  // namespace neo2p::cnn::residual
