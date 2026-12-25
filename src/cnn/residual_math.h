// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace neo2p::cnn::residual {

constexpr int fractionalBits = 24;
constexpr int minDotExponent = -100, maxDotExponent = 125;

// On the reference device a dot product of binary16 or bfloat16 inputs
// adds eight products to the running float32 total in one operation. Align
// *before* normalizing products, with 24 fractional bits. Discard low bits
// both on alignment and on return to float32 (Khattak & Mikaitis,
// Accurate Models of NVIDIA Tensor Cores, arXiv:2512.07004).
inline int exponentOf(float v) {
    uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    return int((u >> 23) & 255) - 127;
}

inline float power2(int exponent) {
    const uint32_t bits = uint32_t(exponent + 127) << 23;
    float v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

template<class Right> inline float dot(const float* a, Right right, int count, float acc = 0) {
    for (int start = 0; start < count; start += 8) {
        float product[8]{};
        int e = std::max(minDotExponent, exponentOf(acc));
        for (int j = 0; j < std::min(count - start, 8); ++j) {
            const float x = a[start + j], y = right(start + j);
            product[j] = x * y;
            e = std::max(e, exponentOf(x) + exponentOf(y));
        }
        if (e > maxDotExponent) throw std::runtime_error("overflow in CNN dot product");
        const float scale = power2(fractionalBits - e);
        int fixed = int(acc * scale);
        for (float v : product) fixed += int(v * scale);
        float total = float(fixed);
        if (std::abs(int(total)) > std::abs(fixed)) total = std::nextafter(total, 0.f);
        acc = total * power2(e - fractionalBits);
    }
    return acc;
}

// The batched reference product [B, 34*34, K] x [B, K, 16] consumes the
// partial K tile first. Subsequent groups of eight restart at its end.
// These tile widths are specific to this fixed FP16 layout and the Max
// reference backend (CUDA 12.8, RTX 3090). They can be measured with rows
// containing a cancelling pair followed by a small power of two.
inline int anchorPrefix(int count, int batch) {
    if (count % 8 == 0 || batch == 1) return 0;
    const bool odd = count % 2 != 0;
    if (count < 48 && (odd || batch < 14)) return count % 32;
    if (!odd) return count % (count < 80 ? 64 : 128);
    const bool narrow = count < 192 || (count < 320 ? batch >= 16 : count < 960 && batch >= 5);
    return count % (narrow ? 64 : 128);
}

template<class Right> inline float anchorDot(const float* a, Right right, int count, int prefix) {
    if (!prefix) return dot(a, right, count);
    const float sum = dot(a, right, prefix);
    return dot(a + prefix, [&](int i) { return right(prefix + i); }, count - prefix, sum);
}

#if defined(__AVX2__)
// Eight output channels at a time. Keep exponents in the float exponent
// field (bias 254 for a product), so the scaling factors are exact powers
// of two. The int32 accumulator has room for all nine signed terms.
template<int Out> inline void dot8(const float* a, const float* b, int count, float* out) {
    const auto mask = _mm256_set1_epi32(0x7f800000);
    const auto ex = [&](const __m256 x) { return _mm256_and_si256(_mm256_castps_si256(x), mask); };
    const auto field = [](unsigned n) { return _mm256_set1_epi32(int(n << 23)); };
    constexpr int bias = 127, productBias = 2 * bias;
    const auto minimum = field(productBias + minDotExponent);
    auto peak = minimum;
    __m256 acc = _mm256_setzero_ps();
    for (int start = 0; start < count; start += 8) {
        __m256 products[8];
        auto e = _mm256_max_epu32(minimum, _mm256_add_epi32(ex(acc), field(bias)));
        for (int j = 0; j < 8; ++j) {
            auto x = _mm256_broadcast_ss(a + start + j);
            auto y = _mm256_loadu_ps(b + (start + j) * Out);
            products[j] = _mm256_mul_ps(x, y);
            e = _mm256_max_epu32(e, _mm256_add_epi32(ex(x), ex(y)));
        }
        peak = _mm256_max_epu32(e, peak);
        auto scale = _mm256_castsi256_ps(_mm256_sub_epi32(field(productBias + bias + fractionalBits), e));
        auto term = [&](const __m256 x) { return _mm256_cvttps_epi32(_mm256_mul_ps(x, scale)); };
        auto fixed = term(acc);
        for (auto p : products) fixed = _mm256_add_epi32(fixed, term(p));
        auto rounded = _mm256_cvtepi32_ps(fixed);
        const auto overshoot = _mm256_cmpgt_epi32(_mm256_abs_epi32(_mm256_cvttps_epi32(rounded)),
                                                   _mm256_abs_epi32(fixed));
        auto total = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(rounded), overshoot));
        acc = _mm256_mul_ps(total, _mm256_castsi256_ps(_mm256_sub_epi32(e, field(bias + fractionalBits))));
    }
    const auto allowed = field(productBias + maxDotExponent);
    if (!_mm256_testz_si256(_mm256_subs_epu16(peak, allowed), _mm256_set1_epi32(-1)))
        throw std::runtime_error("overflow in CNN dot product");
    _mm256_storeu_ps(out, acc);
}
#elif defined(__ARM_NEON) && defined(__aarch64__)
// The same steps as the AVX2 version, four output channels per register.
// Truncating conversions (FCVTZS) and separate multiplies only: no fused or
// rounding-to-nearest conversions, so each lane equals the portable dot().
template<int Out> inline void dot4(const float* a, const float* b, int count, float* out) {
    const auto mask = vdupq_n_u32(0x7f800000);
    const auto ex = [&](const float32x4_t x) { return vandq_u32(vreinterpretq_u32_f32(x), mask); };
    const auto field = [](unsigned n) { return vdupq_n_u32(n << 23); };
    constexpr unsigned bias = 127, productBias = 2 * bias;
    const auto minimum = field(productBias + minDotExponent);
    auto peak = minimum;
    float32x4_t acc = vdupq_n_f32(0);
    for (int start = 0; start < count; start += 8) {
        float32x4_t products[8];
        auto e = vmaxq_u32(minimum, vaddq_u32(ex(acc), field(bias)));
        for (int j = 0; j < 8; ++j) {
            const auto x = vdupq_n_f32(a[start + j]);
            const auto y = vld1q_f32(b + (start + j) * Out);
            products[j] = vmulq_f32(x, y);
            e = vmaxq_u32(e, vaddq_u32(ex(x), ex(y)));
        }
        peak = vmaxq_u32(e, peak);
        const auto scale = vreinterpretq_f32_u32(vsubq_u32(field(productBias + bias + fractionalBits), e));
        const auto term = [&](const float32x4_t x) { return vcvtq_s32_f32(vmulq_f32(x, scale)); };
        auto fixed = term(acc);
        for (const auto& p : products) fixed = vaddq_s32(fixed, term(p));
        const auto rounded = vcvtq_f32_s32(fixed);
        // All ones (-1) where rounding to float32 increased the magnitude.
        const auto overshoot = vcgtq_s32(vabsq_s32(vcvtq_s32_f32(rounded)), vabsq_s32(fixed));
        const auto total = vreinterpretq_f32_u32(vaddq_u32(vreinterpretq_u32_f32(rounded), overshoot));
        acc = vmulq_f32(total, vreinterpretq_f32_u32(vsubq_u32(e, field(bias + fractionalBits))));
    }
    if (vmaxvq_u32(vcgtq_u32(peak, field(productBias + maxDotExponent))))
        throw std::runtime_error("overflow in CNN dot product");
    vst1q_f32(out, acc);
}
#endif

template<int In, int Out> void matmul(const float* a, const float* b, float* dst, int rows) {
    static_assert(In % 8 == 0);
    for (int y = 0; y < rows; ++y) {
        const auto* row = a + y * In;
        int x = 0;
#if defined(__AVX2__)
        for (; x + 8 <= Out; x += 8) dot8<Out>(row, b + x, In, dst + y * Out + x);
#elif defined(__ARM_NEON) && defined(__aarch64__)
        for (; x + 4 <= Out; x += 4) dot4<Out>(row, b + x, In, dst + y * Out + x);
#endif
        for (; x < Out; ++x)
            dst[y * Out + x] = dot(row, [&](int j) { return b[j * Out + x]; }, In);
    }
}

}  // namespace neo2p::cnn::residual
