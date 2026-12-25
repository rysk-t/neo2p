// SPDX-License-Identifier: GPL-3.0-only
#include "simd_backend.h"

#ifdef NEO2P_X86_64_SIMD
#include <immintrin.h>
#include <limits>
#include <type_traits>
#include <utility>

#if defined(__GNUC__) || defined(__clang__)
#define AVX2 __attribute__((target("avx2,fma")))
#else
#define AVX2
#endif

namespace neo2p::core {
namespace {
struct Complex8 {
    __m256 r, i;
};

AVX2 inline Complex8 add(Complex8 a, Complex8 b) {
    return {_mm256_add_ps(a.r, b.r), _mm256_add_ps(a.i, b.i)};
}
AVX2 inline Complex8 sub(Complex8 a, Complex8 b) {
    return {_mm256_sub_ps(a.r, b.r), _mm256_sub_ps(a.i, b.i)};
}
AVX2 inline Complex8 mul(Complex8 a, Complex8 w) {
    return {_mm256_fmsub_ps(a.r, w.r, _mm256_mul_ps(a.i, w.i)), _mm256_fmadd_ps(a.r, w.i, _mm256_mul_ps(a.i, w.r))};
}
AVX2 inline Complex8 load(const float* r, const float* i, size_t k) {
    return {_mm256_loadu_ps(r + 8 * k), _mm256_loadu_ps(i + 8 * k)};
}
AVX2 inline void store(float* r, float* i, size_t k, Complex8 z) {
    _mm256_storeu_ps(r + 8 * k, z.r);
    _mm256_storeu_ps(i + 8 * k, z.i);
}

template <bool Twiddled> AVX2 inline void butterfly(float* re, float* im, int k, int q, Complex8 w1, Complex8 w2, __m256 sign, __m256 negSign) {
    auto a = load(re, im, k), b = load(re, im, k + q);
    auto c = load(re, im, k + 2 * q), d = load(re, im, k + 3 * q);
    if constexpr (Twiddled) {
        b = mul(b, w2);
        d = mul(d, w2);
    }
    const auto plus = add(a, b), minus = sub(a, b);
    auto even = add(c, d), odd = sub(c, d);
    if constexpr (Twiddled) even = mul(even, w1);
    store(re, im, k, add(plus, even));
    store(re, im, k + 2 * q, sub(plus, even));
    if constexpr (Twiddled) odd = mul(odd, w1);
    const Complex8 rot{_mm256_xor_ps(odd.i, sign), _mm256_xor_ps(odd.r, negSign)};
    store(re, im, k + q, add(minus, rot));
    store(re, im, k + 3 * q, sub(minus, rot));
}
} // namespace

AVX2 void stripStagesAvx2(float* re, float* im, int n, int, const float* wr, const float* wi, int direction) {
    if (n < 2) return;
    const auto sign = _mm256_castsi256_ps(_mm256_set1_epi32(direction < 0 ? INT32_MIN : 0));
    const auto negSign = _mm256_castsi256_ps(_mm256_set1_epi32(direction > 0 ? INT32_MIN : 0));
    const bool radix2 = (n & 0xaaaaaaaaU) != 0;
    if (radix2) {
        for (int k = 0; k < n; k += 2) {
            const auto a = load(re, im, k), b = load(re, im, k + 1);
            store(re, im, k, add(a, b));
            store(re, im, k + 1, sub(a, b));
        }
    } else {
        const Complex8 unused{_mm256_setzero_ps(), _mm256_setzero_ps()};
        for (int k = 0; k < n; k += 4) butterfly<false>(re, im, k, 1, unused, unused, sign, negSign);
    }
    for (int q = radix2 ? 2 : 4; q <= n / 4; q *= 4) {
        const int stride = n / (4 * q);
        for (int k = 0; k < n; k += 4 * q)
            for (int j = 0; j < q; ++j) {
                const int t = j * stride;
                Complex8 w1{_mm256_set1_ps(wr[t]), _mm256_xor_ps(sign, _mm256_set1_ps(wi[t]))};
                Complex8 w2{_mm256_set1_ps(wr[2 * t]), _mm256_xor_ps(sign, _mm256_set1_ps(wi[2 * t]))};
                butterfly<true>(re, im, k + j, q, w1, w2, sign, negSign);
            }
    }
}

namespace {
AVX2 inline Complex8 deinterleave(const float* p) {
    auto a = _mm256_loadu_ps(p), b = _mm256_loadu_ps(p + 8);
    auto lo = _mm256_permute2f128_ps(a, b, 0x20), hi = _mm256_permute2f128_ps(a, b, 0x31);
    return {_mm256_shuffle_ps(lo, hi, 0x88), _mm256_shuffle_ps(lo, hi, 0xdd)};
}
AVX2 inline void interleave(float* p, __m256 r, __m256 i) {
    auto lo = _mm256_unpacklo_ps(r, i), hi = _mm256_unpackhi_ps(r, i);
    _mm256_storeu_ps(p, _mm256_permute2f128_ps(lo, hi, 0x20));
    _mm256_storeu_ps(p + 8, _mm256_permute2f128_ps(lo, hi, 0x31));
}
AVX2 inline void transpose(__m256 (&v)[8]) {
    __m256 pair[8], quad[8];
    for (int j = 0; j < 8; j += 2) {
        pair[j] = _mm256_unpacklo_ps(v[j], v[j + 1]);
        pair[j + 1] = _mm256_unpackhi_ps(v[j], v[j + 1]);
    }
    for (int j = 0; j < 8; j += 4) {
        quad[j] = _mm256_shuffle_ps(pair[j], pair[j + 2], 0x44);
        quad[j + 1] = _mm256_shuffle_ps(pair[j], pair[j + 2], 0xee);
        quad[j + 2] = _mm256_shuffle_ps(pair[j + 1], pair[j + 3], 0x44);
        quad[j + 3] = _mm256_shuffle_ps(pair[j + 1], pair[j + 3], 0xee);
    }
    for (int j = 0; j < 4; ++j) {
        v[j] = _mm256_permute2f128_ps(quad[j], quad[j + 4], 0x20);
        v[j + 4] = _mm256_permute2f128_ps(quad[j], quad[j + 4], 0x31);
    }
}
} // namespace

AVX2 void cubic8(const int16_t* p, int width, const float* wx, const float* wy, int16_t* dst) {
    __m256 sum = _mm256_setzero_ps();
    for (int y = 0; y < 4; ++y) {
        __m256 row = _mm256_setzero_ps();
        for (int x = 0; x < 4; ++x) {
            const auto s = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + size_t(y) * width + x));
            const auto v = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(s));
            row = _mm256_fmadd_ps(v, _mm256_set1_ps(wx[x]), row);
        }
        sum = _mm256_fmadd_ps(row, _mm256_set1_ps(wy[y]), sum);
    }
    sum = _mm256_max_ps(_mm256_set1_ps(-32768.f), _mm256_min_ps(_mm256_set1_ps(32767.f), sum));
    const auto trunc = _mm256_cvttps_epi32(sum);
    const auto frac = _mm256_sub_ps(sum, _mm256_cvtepi32_ps(trunc));
    const auto pos = _mm256_castps_si256(_mm256_cmp_ps(frac, _mm256_set1_ps(.5f), _CMP_GE_OQ));
    const auto neg = _mm256_castps_si256(_mm256_cmp_ps(frac, _mm256_set1_ps(-.5f), _CMP_LE_OQ));
    const auto iv = _mm256_add_epi32(_mm256_sub_epi32(trunc, pos), neg);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm_packs_epi32(_mm256_castsi256_si128(iv), _mm256_extracti128_si256(iv, 1)));
}

AVX2 void packRows8(const float* data, int n, const int* rev, float* re, float* im) {
    for (int x = 0; x < n; x += 8) {
        __m256 r[8], i[8];
        for (int y = 0; y < 8; ++y) {
            auto v = deinterleave(data + 2 * (size_t(y) * n + x));
            r[y] = v.r;
            i[y] = v.i;
        }
        transpose(r);
        transpose(i);
        for (int j = 0; j < 8; ++j) store(re, im, rev[x + j], {r[j], i[j]});
    }
}
AVX2 void unpackRows8(float* data, int n, const float* scale, const float* re, const float* im) {
    auto factor = _mm256_set1_ps(*scale);
    for (int x = 0; x < n; x += 8) {
        __m256 r[8], i[8];
        for (int j = 0; j < 8; ++j) {
            auto v = load(re, im, x + j);
            r[j] = _mm256_mul_ps(v.r, factor);
            i[j] = _mm256_mul_ps(v.i, factor);
        }
        transpose(r);
        transpose(i);
        for (int y = 0; y < 8; ++y) interleave(data + 2 * (size_t(y) * n + x), r[y], i[y]);
    }
}
AVX2 void packCols8(const float* data, int stride, int n, const int* rev, float* re, float* im) {
    for (int y = 0; y < n; ++y) store(re, im, y, deinterleave(data + size_t(rev[y]) * stride));
}
AVX2 void unpackCols8(float* data, int stride, int n, const float* re, const float* im) {
    for (int y = 0; y < n; ++y) {
        auto v = load(re, im, y);
        interleave(data + size_t(y) * stride, v.r, v.i);
    }
}

namespace {
AVX2 inline __m256 finite(__m256 v) {
    const auto exp = _mm256_set1_epi32(0x7f800000);
    return _mm256_castsi256_ps(_mm256_cmpgt_epi32(exp, _mm256_and_si256(exp, _mm256_castps_si256(v))));
}
AVX2 inline __m256 lerp(__m256 a, __m256 b, __m256 t) {
    const auto one = _mm256_set1_ps(1);
    auto value = _mm256_fmadd_ps(a, _mm256_sub_ps(one, t), _mm256_mul_ps(b, t));
    value = _mm256_blendv_ps(value, a, _mm256_cmp_ps(t, _mm256_setzero_ps(), _CMP_EQ_OQ));
    return _mm256_blendv_ps(value, b, _mm256_cmp_ps(t, one, _CMP_EQ_OQ));
}
AVX2 inline __m256 maskBits(const uint64_t* bits, __m256i row, __m256i x) {
    const auto idx = _mm256_add_epi32(row, _mm256_srli_epi32(x, 5));
    auto word = _mm256_i32gather_epi32(reinterpret_cast<const int*>(bits), idx, 4);
    auto shift = _mm256_and_si256(x, _mm256_set1_epi32(31));
    return _mm256_castsi256_ps(_mm256_sllv_epi32(word, _mm256_sub_epi32(_mm256_set1_epi32(31), shift)));
}

template <class T>
AVX2 unsigned sample8(const float* sx, const float* sy, int w, int h, const T* src, const T* fill, T* dst, const uint64_t* bits, uint64_t* mask,
                      int offset) {
    auto x = _mm256_loadu_ps(sx), y = _mm256_loadu_ps(sy);
    auto valid = _mm256_and_ps(finite(x), finite(y));
    x = _mm256_and_ps(x, valid);
    y = _mm256_and_ps(y, valid);
    const auto zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1);
    valid = _mm256_and_ps(valid, _mm256_and_ps(_mm256_cmp_ps(x, zero, _CMP_GE_OQ), _mm256_cmp_ps(y, zero, _CMP_GE_OQ)));
    valid = _mm256_and_ps(
        valid, _mm256_and_ps(_mm256_cmp_ps(x, _mm256_set1_ps(float(w - 1)), _CMP_LE_OQ), _mm256_cmp_ps(y, _mm256_set1_ps(float(h - 1)), _CMP_LE_OQ)));
    x = _mm256_and_ps(x, valid);
    y = _mm256_and_ps(y, valid);
    const auto ix = _mm256_min_epi32(_mm256_cvttps_epi32(x), _mm256_set1_epi32(w - 2));
    const auto iy = _mm256_min_epi32(_mm256_cvttps_epi32(y), _mm256_set1_epi32(h - 2));
    const auto fx = _mm256_sub_ps(x, _mm256_cvtepi32_ps(ix)), fy = _mm256_sub_ps(y, _mm256_cvtepi32_ps(iy));
    const auto width = _mm256_set1_epi32(w);
    const auto top = _mm256_add_epi32(ix, _mm256_mullo_epi32(iy, width)), bot = _mm256_add_epi32(top, width);
    const auto oneInt = _mm256_set1_epi32(1);
    __m256 a, b, c, d;
    if constexpr (std::is_same_v<T, int16_t>) {
        // Each gather reads the adjacent pair starting at x0, including at the lower right corner.
        const auto p = _mm256_i32gather_epi32(reinterpret_cast<const int*>(src), top, 2);
        const auto q = _mm256_i32gather_epi32(reinterpret_cast<const int*>(src), bot, 2);
        a = _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(p, 16), 16));
        b = _mm256_cvtepi32_ps(_mm256_srai_epi32(p, 16));
        c = _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(q, 16), 16));
        d = _mm256_cvtepi32_ps(_mm256_srai_epi32(q, 16));
    } else {
        a = _mm256_i32gather_ps(src, top, 4);
        b = _mm256_i32gather_ps(src, _mm256_add_epi32(top, oneInt), 4);
        c = _mm256_i32gather_ps(src, bot, 4);
        d = _mm256_i32gather_ps(src, _mm256_add_epi32(bot, oneInt), 4);
    }
    auto upper = lerp(a, b, fx), lower = lerp(c, d, fx);
    auto v = lerp(upper, lower, fy);
    // Re-evaluate both overloads near a half integer so rounding the float result
    // agrees with the int16 result even in a build without scalar contraction.
    const auto sign = _mm256_castsi256_ps(_mm256_set1_epi32(INT32_MIN));
    if constexpr (std::is_same_v<T, int16_t>) v = _mm256_min_ps(_mm256_max_ps(v, _mm256_set1_ps(-32768)), _mm256_set1_ps(32767));
    const auto trunc = _mm256_round_ps(v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    const auto fraction = _mm256_sub_ps(v, trunc);
    const auto absFraction = _mm256_andnot_ps(sign, fraction);
    const auto near = _mm256_and_ps(_mm256_cmp_ps(absFraction, _mm256_set1_ps(.46875f), _CMP_GE_OQ),
                                    _mm256_cmp_ps(absFraction, _mm256_set1_ps(.53125f), _CMP_LE_OQ));
    unsigned redo = _mm256_movemask_ps(_mm256_and_ps(valid, near));
    if constexpr (std::is_same_v<T, int16_t>) {
        auto delta = _mm256_or_ps(one, _mm256_and_ps(sign, fraction));
        auto rounded = _mm256_add_ps(trunc, _mm256_and_ps(delta, _mm256_cmp_ps(absFraction, _mm256_set1_ps(.5f), _CMP_GE_OQ)));
        auto iv = _mm256_cvttps_epi32(_mm256_blendv_ps(_mm256_set1_ps(float(*fill)), rounded, valid));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm_packs_epi32(_mm256_castsi256_si128(iv), _mm256_extracti128_si256(iv, 1)));
    } else {
        auto safe = _mm256_and_ps(_mm256_and_ps(finite(a), finite(b)), _mm256_and_ps(finite(c), finite(d)));
        // At the largest exponent scalar intermediates may overflow even when the
        // fused sum stays finite. Use the reference expression for those samples.
        const auto extreme = _mm256_set1_epi32(0x7f000000);
        const auto mag = _mm256_set1_epi32(0x7fffffff);
        const auto maxBits =
            _mm256_max_epu32(_mm256_max_epu32(_mm256_and_si256(mag, _mm256_castps_si256(a)), _mm256_and_si256(mag, _mm256_castps_si256(b))),
                             _mm256_max_epu32(_mm256_and_si256(mag, _mm256_castps_si256(c)), _mm256_and_si256(mag, _mm256_castps_si256(d))));
        safe = _mm256_and_ps(safe, _mm256_castsi256_ps(_mm256_cmpgt_epi32(extreme, maxBits)));
        safe = _mm256_and_ps(safe, _mm256_and_ps(finite(upper), _mm256_and_ps(finite(lower), finite(v))));
        redo |= _mm256_movemask_ps(_mm256_andnot_ps(safe, valid));
        _mm256_storeu_ps(dst, _mm256_blendv_ps(_mm256_set1_ps(*fill), v, valid));
    }
    if (mask) {
        unsigned invalid = 255 ^ _mm256_movemask_ps(valid);
        if (bits) {
            const auto stride = _mm256_set1_epi32(((w + 63) / 64) * 2);
            const auto r0 = _mm256_mullo_epi32(iy, stride), r1 = _mm256_add_epi32(r0, stride);
            const auto right = _mm256_add_epi32(ix, oneInt);
            const auto l = _mm256_cmp_ps(fx, one, _CMP_NEQ_OQ), r = _mm256_cmp_ps(fx, zero, _CMP_NEQ_OQ);
            const auto u = _mm256_or_ps(_mm256_and_ps(l, maskBits(bits, r0, ix)), _mm256_and_ps(r, maskBits(bits, r0, right)));
            const auto vbad = _mm256_or_ps(_mm256_and_ps(l, maskBits(bits, r1, ix)), _mm256_and_ps(r, maskBits(bits, r1, right)));
            invalid |= _mm256_movemask_ps(
                _mm256_or_ps(_mm256_and_ps(u, _mm256_cmp_ps(fy, one, _CMP_NEQ_OQ)), _mm256_and_ps(vbad, _mm256_cmp_ps(fy, zero, _CMP_NEQ_OQ))));
        }
        *mask |= uint64_t(invalid) << offset;
    }
    return redo;
}
} // namespace

AVX2 unsigned map8(const float* sx, const float* sy, int w, int h, const int16_t* src, const int16_t* fill, int16_t* dst, const uint64_t* bits,
                   uint64_t* mask, int offset) {
    return sample8(sx, sy, w, h, src, fill, dst, bits, mask, offset);
}

AVX2 unsigned map8(const float* sx, const float* sy, int w, int h, const float* src, const float* fill, float* dst, const uint64_t* bits,
                   uint64_t* mask, int offset) {
    return sample8(sx, sy, w, h, src, fill, dst, bits, mask, offset);
}

// Sort eight columns independently. The bitonic network compares rows, so
// every compare/exchange works on eight different pixels at once.
// Returning __m256 by value can make MinGW GCC 16 store with vmovaps into
// a caller-provided slot aligned to only 16 bytes. Write unaligned instead.
static AVX2 void median8(__m256* rows, int n, int size, bool mergeOnly, float* out) {
    for (int span = mergeOnly ? size : 2; span <= size; span *= 2)
        for (int step = span / 2; step; step /= 2)
            for (int base = 0; base < size; base += 2 * step) {
                auto *lo = rows + base, *hi = lo + step;
                if (base & span) std::swap(lo, hi);
                for (int i = 0; i < step; ++i) {
                    const auto a = lo[i], b = hi[i];
                    lo[i] = _mm256_min_ps(a, b);
                    hi[i] = _mm256_max_ps(a, b);
                }
            }
    if (n % 2) {
        _mm256_storeu_ps(out, rows[n / 2]);
        return;
    }
    // Match the scalar quantile's interpolation in double.
    float a[8], b[8];
    _mm256_storeu_ps(a, rows[n / 2 - 1]);
    _mm256_storeu_ps(b, rows[n / 2]);
    for (int j = 0; j < 8; ++j) out[j] = float(a[j] + .5 * (double(b[j]) - a[j]));
}

AVX2 void mad8(const float* diffs, std::size_t stride, int n, float* out) {
    constexpr int capacity = 256;
    if (n < 2 || n > capacity || stride < 8) return;
    __m256 rows[capacity];
    for (int i = 0; i < n; ++i) {
        rows[i] = _mm256_loadu_ps(diffs + i * stride);
        if (_mm256_movemask_ps(finite(rows[i])) != 0xff) return;
    }
    int size = 1;
    while (size < n) size *= 2;
    const auto infinity = _mm256_set1_ps(std::numeric_limits<float>::infinity());
    for (int i = n; i < size; ++i) rows[i] = infinity;
    float med[8];
    median8(rows, n, size, false, med);
    const auto center = _mm256_loadu_ps(med);
    const auto sign = _mm256_castsi256_ps(_mm256_set1_epi32(INT32_MIN));
    for (int i = 0; i < n; ++i) rows[i] = _mm256_andnot_ps(sign, _mm256_sub_ps(rows[i], center));
    // Deviations in sorted order decrease then increase. Only the final bitonic merge is needed.
    median8(rows, n, size, true, out);
}
} // namespace neo2p::core
#endif
