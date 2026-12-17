// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#pragma once

#include <algorithm>
#include <cmath>

#if defined(NEO2P_HAVE_MKL) || defined(NEO2P_ACCELERATE)
#include <mkl_cblas.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

namespace neo2p::cnn {
inline float sigmoid(float z) { return 1.f / (1.f + std::exp(-z)); }

// Row-major A[rows,in] * B[in,out]. Accelerate and the sequential MKL build
// share the same interface. Keep a standalone path for builds without BLAS.
template<int In, int Out> inline void multiply(const float* a, const float* b, float* dst, int rows) {
#if defined(NEO2P_HAVE_MKL) || defined(NEO2P_ACCELERATE)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, Out, In, 1.f, a, In, b, Out, 0.f, dst, Out);
#else
    int y = 0;
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    if constexpr (Out % 16 == 0) {
        for (; y + 4 <= rows; y += 4) {
            for (int x = 0; x < Out; x += 16) {
                __m256 left[4]{}, right[4]{};
                for (int k = 0; k < In; ++k) {
                    const auto l = _mm256_loadu_ps(b + k * Out + x);
                    const auto r = _mm256_loadu_ps(b + k * Out + x + 8);
                    for (int j = 0; j < 4; ++j) {
                        const auto v = _mm256_broadcast_ss(a + (y + j) * In + k);
                        left[j] = _mm256_fmadd_ps(v, l, left[j]);
                        right[j] = _mm256_fmadd_ps(v, r, right[j]);
                    }
                }
                for (int j = 0; j < 4; ++j) {
                    _mm256_storeu_ps(dst + (y + j) * Out + x, left[j]);
                    _mm256_storeu_ps(dst + (y + j) * Out + x + 8, right[j]);
                }
            }
        }
    }
#endif
    for (; y < rows; ++y) {
        float* row = dst + y * Out;
        std::fill_n(row, Out, 0.f);
        for (int k = 0; k < In; ++k) {
            const float v = a[y * In + k];
            for (int x = 0; x < Out; ++x) row[x] += v * b[k * Out + x];
        }
    }
#endif
}

}  // namespace neo2p::cnn
