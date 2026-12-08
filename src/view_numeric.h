// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#if !defined(NEO2P_VIEW_DISABLE_SIMD) && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
#include <emmintrin.h>
#define NEO2P_VIEW_NUMERIC_SSE2 1
#elif !defined(NEO2P_VIEW_DISABLE_SIMD) && defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#define NEO2P_VIEW_NUMERIC_NEON 1
#endif

namespace neo2p::core::vproc {

// Match lround's halfway-away-from-zero rule without adding 0.5, which can
// itself round across a boundary. The subtraction is exact in this range.
inline int16_t roundToInt16(double value) {
    if (value >= -32768.0 && value <= 32767.0) {
        int rounded = int(value);  // finite and in range; truncates toward zero
        const double fraction = value - double(rounded);
        if (fraction >= 0.5) ++rounded;
        else if (fraction <= -0.5) --rounded;
        return int16_t(rounded);
    }
    // Preserve the original conversion's handling of out-of-range and
    // exceptional values, including the platform's lround behavior.
    return int16_t(std::clamp<long>(std::lround(value), -32768, 32767));
}

inline void roundToInt16Batch(const double* src, int16_t* dst, int n) {
    int i = 0;
#if defined(NEO2P_VIEW_NUMERIC_SSE2)
    const __m128d lower = _mm_set1_pd(-32768.0), upper = _mm_set1_pd(32767.0);
    const __m128d half = _mm_set1_pd(0.5), minusHalf = _mm_set1_pd(-0.5), one = _mm_set1_pd(1.0);
    for (; i + 4 <= n; i += 4) {
        const __m128d a = _mm_loadu_pd(src + i), b = _mm_loadu_pd(src + i + 2);
        const __m128d validA = _mm_and_pd(_mm_cmpge_pd(a, lower), _mm_cmple_pd(a, upper));
        const __m128d validB = _mm_and_pd(_mm_cmpge_pd(b, lower), _mm_cmple_pd(b, upper));
        if (_mm_movemask_pd(validA) != 3 || _mm_movemask_pd(validB) != 3) {
            for (int j = 0; j < 4; ++j) dst[i + j] = roundToInt16(src[i + j]);
            continue;
        }
        auto roundPair = [&](const __m128d v) {
            const __m128i truncated = _mm_cvttpd_epi32(v);
            const __m128d fraction = _mm_sub_pd(v, _mm_cvtepi32_pd(truncated));
            const __m128i up = _mm_cvttpd_epi32(_mm_and_pd(_mm_cmpge_pd(fraction, half), one));
            const __m128i down = _mm_cvttpd_epi32(_mm_and_pd(_mm_cmple_pd(fraction, minusHalf), one));
            return _mm_sub_epi32(_mm_add_epi32(truncated, up), down);
        };
        const __m128i packed32 = _mm_unpacklo_epi64(roundPair(a), roundPair(b));
        const __m128i packed16 = _mm_packs_epi32(packed32, packed32);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + i), packed16);
    }
#elif defined(NEO2P_VIEW_NUMERIC_NEON)
    // AArch64 fcvtas (vcvtaq_s64_f64): round-to-nearest ties-away-from-zero, independent of FPCR rounding mode.
    const float64x2_t lower = vdupq_n_f64(-32768.0), upper = vdupq_n_f64(32767.0);
    for (; i + 4 <= n; i += 4) {
        const float64x2_t a = vld1q_f64(src + i), b = vld1q_f64(src + i + 2);
        const uint64x2_t okA = vandq_u64(vcgeq_f64(a, lower), vcleq_f64(a, upper));
        const uint64x2_t okB = vandq_u64(vcgeq_f64(b, lower), vcleq_f64(b, upper));
        const uint64x2_t okAll = vandq_u64(okA, okB);
        if ((vgetq_lane_u64(okAll, 0) & vgetq_lane_u64(okAll, 1)) != ~uint64_t(0)) {
            for (int j = 0; j < 4; ++j) dst[i + j] = roundToInt16(src[i + j]);
            continue;
        }
        const int32x2_t ra = vmovn_s64(vcvtaq_s64_f64(a));
        const int32x2_t rb = vmovn_s64(vcvtaq_s64_f64(b));
        vst1_s16(dst + i, vmovn_s32(vcombine_s32(ra, rb)));
    }
#endif
    for (; i < n; ++i) dst[i] = roundToInt16(src[i]);
}

}  // namespace neo2p::core::vproc

#if defined(NEO2P_VIEW_NUMERIC_SSE2)
#undef NEO2P_VIEW_NUMERIC_SSE2
#endif
#if defined(NEO2P_VIEW_NUMERIC_NEON)
#undef NEO2P_VIEW_NUMERIC_NEON
#endif
