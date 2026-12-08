// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
// The suite2p method (Options::suite2p) follows suite2p 1.1 (https://github.com/MouseLand/suite2p), Copyright (C) 2023 Howard Hughes Medical Institute, Authored by Carsen Stringer and Marius Pachitariu; GPL-3.0: registration/rigid.py,
// nonrigid.py, register.py. Modified: translated to C++ for neo2p (2026).

#include "motion_correct.h"
#include "motion_pooling.h"
#include <type_traits>
#include "finite_bits.h"
#include "per_thread.h"
#include "simd_backend.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <type_traits>

// x86-64 AVX2 rows for applyShifts, compiled with target("avx2,fma") and chosen at run time, also usable
// in a non-AVX2 build (-DNEO2P_REQUIRE_AVX2=OFF).
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__))
#define NEO2P_X86_AVX2_ROWS 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

#if defined(NEO2P_HAVE_MKL) && defined(NEO2P_HAVE_VDSP)
#error "NEO2P_HAVE_MKL and NEO2P_HAVE_VDSP are alternatives (Fft2 would run its complex and real transforms on different libraries)"
#endif
#if defined(__ARM_NEON) && defined(__aarch64__)  // (vcvtaq_s32_f32 and vfmaq_f32 are AArch64's)
#include <arm_neon.h>
#endif

#ifdef NEO2P_HAVE_MKL
#include <mkl_cblas.h>
#include <mkl_dfti.h>
#endif
#ifdef NEO2P_HAVE_VDSP
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif
#include <Accelerate/Accelerate.h>
#endif

namespace neo2p::core::motion {

namespace {

constexpr double kPi = 3.14159265358979323846;

int pow2Floor(int n) {
    int p = 1;
    while (p * 2 <= n) p *= 2;
    return p;
}

#ifdef NEO2P_HAVE_VDSP
// log2(n) when n is a power of two (and at least 1), else -1.
int exactLog2(int n) {
    if (n < 1 || (n & (n - 1)) != 0) return -1;
    int b = 0;
    while ((1 << b) < n) ++b;
    return b;
}

// One split-complex scratch a thread, whatever the size, as the radix-2 fallback's whole-spectrum scratch: a real transform
// takes nx * ny floats (the real parts of the rows' pairs, then the imaginary), a complex one twice that.
float* vdspScratch(size_t floats) {
    NEO2P_THREAD_LOCAL(std::vector<float>, s);
    if (s.size() < floats) s.resize(floats);
    return s.data();
}
#endif

// This thread's FFT of nx x ny (the pool's threads each keep their own).
Fft2& fftFor(int nx, int ny) {
    NEO2P_THREAD_LOCAL(std::vector<std::unique_ptr<Fft2>>, cache);
    for (auto& f : cache)
        if (f->nx() == nx && f->ny() == ny) return *f;
    cache.push_back(std::make_unique<Fft2>());
    cache.back()->init(nx, ny);
    return *cache.back();
}

// A Tukey window: 1 in the middle, a cosine down to 0 over the outer eighth at each end.
std::vector<float> taper(int n) {
    std::vector<float> t(size_t(n), 1.f);
    const int e = std::max(1, n / 8);
    for (int i = 0; i < e && i < n; ++i) {
        const float v = float(0.5 * (1 - std::cos(kPi * (i + 0.5) / e)));
        t[size_t(i)] = v;
        t[size_t(n - 1 - i)] = v;
    }
    return t;
}

// suite2p's edge fade along n pixels (utils.spatial_taper): a sigmoid of slope sig, half-way 2 sig in from
// each end.
std::vector<float> sigmoidTaper(int n, double sig) {
    std::vector<float> t(static_cast<size_t>(n));
    const double mid = (n - 1) / 2.0, m = mid - 2 * sig;
    for (int i = 0; i < n; ++i) t[size_t(i)] = float(1 / (1 + std::exp((std::abs(i - mid) - m) / sig)));
    return t;
}

// What a spectrum's value is divided by (Options::whiten = p): its magnitude to the power p.
// Uses sqrt(re^2 + im^2) instead of std::abs(complex) (hypotf) so the inner loop auto-vectorizes:
// inputs are int16 images so re^2 + im^2 never overflows float, and + 1e-3f dominates any tiny magnitudes.
inline float whitening(float re, float im, float p) {
    if (p == 0.f) return 1.f + 1e-3f;
    const float mag2 = re * re + im * im;
    if (p == 1.f) return std::sqrt(mag2) + 1e-3f;
    if (p == 0.5f) return std::sqrt(std::sqrt(mag2)) + 1e-3f;
    return std::pow(std::sqrt(mag2), p) + 1e-3f;
}

// Options::suite2p's constants (suite2p 1.1 defaults): the edge fade's slope, the blocks' search and the
// kernel interpolation's neighbourhood.
constexpr double kSuite2pTaper = 3.45;
constexpr int kSuite2pMaxBlock = 5, kLpad = 3;

// Where p falls between the centres c: the one at or before it and the weight of the next.
inline float clampCoord(float v, float hi) {
    return finiteBits(v) && v >= 0.f ? (v <= hi ? v : hi) : 0.f;
}

inline void between(const std::vector<float>& c, float p, int& i, float& w) {
    const int n = int(c.size());
    if (n < 2 || p <= c[0]) {
        i = 0, w = 0;
        return;
    }
    if (p >= c[size_t(n - 1)]) {
        i = n - 1, w = 0;
        return;
    }
    i = 0;
    while (i + 1 < n - 1 && c[size_t(i + 1)] <= p) ++i;
    w = (p - c[size_t(i)]) / (c[size_t(i + 1)] - c[size_t(i)]);
}

// applyShifts' rigid / nonrigid AVX2+FMA helpers (x86-64, compiled with target("avx2,fma") and chosen at run time).
#ifdef NEO2P_X86_AVX2_ROWS
__attribute__((target("avx2,fma"))) inline void roundStore8Avx2(__m256 v, int16_t* dst, __m256 sign, __m256 half, __m256 one) {
    const __m256 t = _mm256_round_ps(v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    const __m256 up = _mm256_cmp_ps(_mm256_andnot_ps(sign, _mm256_sub_ps(v, t)), half, _CMP_GE_OQ);
    const __m256 r = _mm256_add_ps(t, _mm256_and_ps(up, _mm256_or_ps(_mm256_and_ps(v, sign), one)));
    const __m256i i = _mm256_cvttps_epi32(r);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm_packs_epi32(_mm256_castsi256_si128(i), _mm256_extracti128_si256(i, 1)));
}

// applyShifts' rigid row from x while x + 8 <= xEnd: 8 pixels a step, the 4 weights with FMA (as the NEON rows), then
// 0.5 away from zero as std::lround (truncate, then +-1 where the fraction is 0.5 or more; _mm256_cvtps_epi32 alone
// would round 0.5 to even). The next x.
__attribute__((target("avx2,fma"))) int rigidRowAvx2(const int16_t* p0, const int16_t* p1, int16_t* dst, int x, int xEnd, int ix0,
                                                      float w00, float w01, float w10, float w11) {
    const __m256 v00 = _mm256_set1_ps(w00), v01 = _mm256_set1_ps(w01), v10 = _mm256_set1_ps(w10), v11 = _mm256_set1_ps(w11);
    const __m256 sign = _mm256_set1_ps(-0.f), half = _mm256_set1_ps(0.5f), one = _mm256_set1_ps(1.f);
#define NEO2P_LOAD8(p) _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))))
    for (; x + 8 <= xEnd; x += 8) {
        const int sx = x + ix0;
        __m256 v = _mm256_mul_ps(NEO2P_LOAD8(p0 + sx), v00);
        v = _mm256_fmadd_ps(NEO2P_LOAD8(p0 + sx + 1), v01, v);
        v = _mm256_fmadd_ps(NEO2P_LOAD8(p1 + sx), v10, v);
        v = _mm256_fmadd_ps(NEO2P_LOAD8(p1 + sx + 1), v11, v);
        roundStore8Avx2(v, dst + x, sign, half, one);
    }
#undef NEO2P_LOAD8
    return x;
}

__attribute__((target("avx2"))) void regImage1Avx2(const int16_t* __restrict p0, float* __restrict dst, size_t n, float zero) {
    const __m256 vZero = _mm256_set1_ps(zero);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i))));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i + 8))));
        _mm256_storeu_ps(dst + i, _mm256_sub_ps(f0, vZero));
        _mm256_storeu_ps(dst + i + 8, _mm256_sub_ps(f1, vZero));
    }
    for (; i < n; ++i) dst[i] = float(p0[i]) - zero;
}

__attribute__((target("avx2"))) void regImage2Avx2(const int16_t* __restrict p0, const int16_t* __restrict p1,
                                                    float* __restrict dst, size_t n, float zero) {
    const __m256 vZero = _mm256_set1_ps(zero);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256i s0 = _mm256_add_epi32(_mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i))),
                                            _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i))));
        const __m256i s1 = _mm256_add_epi32(_mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i + 8))),
                                            _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i + 8))));
        _mm256_storeu_ps(dst + i, _mm256_sub_ps(_mm256_cvtepi32_ps(s0), vZero));
        _mm256_storeu_ps(dst + i + 8, _mm256_sub_ps(_mm256_cvtepi32_ps(s1), vZero));
    }
    for (; i < n; ++i) dst[i] = float(int(p0[i]) + int(p1[i])) - zero;
}
#endif

struct GridSeg {
    int start, end, i0, i1;
};

struct GridAxisLut {
    int extent = 0;
    std::vector<float> c;
    std::vector<int> i0, i1;
    std::vector<float> w;
    std::vector<GridSeg> segs;
    uint64_t use = 0;
};

const GridAxisLut& lookupGridAxis(int extent, const float* c, int bCount, bool buildSegs) {
    struct GridAxisSlots {
        GridAxisLut items[8];
    };
    NEO2P_THREAD_LOCAL(GridAxisSlots, slotsWrap);
    GridAxisLut (&slots)[8] = slotsWrap.items;
    NEO2P_THREAD_LOCAL(uint64_t, tick, 0);
    ++tick;
    int hit = -1, victim = 0;
    for (int s = 0; s < 8; ++s) {
        if (slots[size_t(s)].extent == extent && int(slots[size_t(s)].c.size()) == bCount &&
            (bCount == 0 || std::equal(slots[size_t(s)].c.begin(), slots[size_t(s)].c.end(), c))) {
            hit = s;
            break;
        }
        if (slots[size_t(s)].use < slots[size_t(victim)].use) victim = s;
    }
    if (hit >= 0) {
        GridAxisLut& g = slots[size_t(hit)];
        g.use = tick;
        if (buildSegs && g.segs.empty() && extent > 0) {
            for (int x = 0; x < extent; ++x) {
                if (g.segs.empty() || g.segs.back().i0 != g.i0[size_t(x)] || g.segs.back().i1 != g.i1[size_t(x)])
                    g.segs.push_back({x, x + 1, g.i0[size_t(x)], g.i1[size_t(x)]});
                else
                    g.segs.back().end = x + 1;
            }
        }
        return g;
    }
    GridAxisLut& g = slots[size_t(victim)];
    g.extent = extent;
    g.c.assign(c, c + bCount);
    g.i0.resize(size_t(extent));
    g.i1.resize(size_t(extent));
    g.w.resize(size_t(extent));
    g.segs.clear();
    g.use = tick;
    const int maxIdx = std::max(0, bCount - 1);
    for (int p = 0; p < extent; ++p) {
        between(g.c, float(p), g.i0[size_t(p)], g.w[size_t(p)]);
        g.i1[size_t(p)] = std::min(g.i0[size_t(p)] + 1, maxIdx);
        if (buildSegs) {
            if (g.segs.empty() || g.segs.back().i0 != g.i0[size_t(p)] || g.segs.back().i1 != g.i1[size_t(p)])
                g.segs.push_back({p, p + 1, g.i0[size_t(p)], g.i1[size_t(p)]});
            else
                g.segs.back().end = p + 1;
        }
    }
    return g;
}

void setInvalidBitRange(uint64_t* row, int begin, int end) {
    while (begin < end) {
        const int offset = begin % 64, n = std::min(64 - offset, end - begin);
        row[begin / 64] |= (~uint64_t(0) >> (64 - n)) << offset;
        begin += n;
    }
}

void putInvalidBits(uint64_t* row, int x, unsigned bits, int lanes) {
    const int offset = x % 64;
    row[x / 64] |= uint64_t(bits) << offset;
    if (offset + lanes > 64) row[x / 64 + 1] |= bits >> (64 - offset);
}

bool outsideImage(float x, float y, float xmax, float ymax) {
    return !finiteBits(x) || !finiteBits(y) || x < 0 || y < 0 || x > xmax || y > ymax;
}

#ifdef NEO2P_X86_AVX2_ROWS
// Non-rigid per-row coordinates & bilinear weights for W >= 2, H >= 2.
// x0 <= W - 2 and y0 <= H - 2 so a 2-pixel int32 gather on int16_t pairs never reads past row/image bounds.
__attribute__((target("avx2,fma"))) void nonrigidCoordsAvx2(int y, int W, int H, const GridSeg* segs, int nSeg, const float* wxP, const float* rowDx,
                                                            const float* rowDy, int* x0P, int* y0P, float* w00P, float* w01P, float* w10P,
                                                            float* w11P, float* sx, float* sy, uint64_t* row, bool& hadInvalid) {
    const float wMax = float(W - 1), hMax = float(H - 1);
    const __m256 vZero = _mm256_setzero_ps(), vOne = _mm256_set1_ps(1.f);
    const __m256 vwMax = _mm256_set1_ps(wMax), vhMax = _mm256_set1_ps(hMax);
    const __m256 vy = _mm256_set1_ps(float(y));
    const __m256 vRamp = _mm256_set_ps(7.f, 6.f, 5.f, 4.f, 3.f, 2.f, 1.f, 0.f);
    const __m256i vW2 = _mm256_set1_epi32(W - 2), vH2 = _mm256_set1_epi32(H - 2);
    for (int si = 0; si < nSeg; ++si) {
        const GridSeg& sg = segs[si];
        const float dx0 = rowDx[size_t(sg.i0)], ddx = rowDx[size_t(sg.i1)] - dx0;
        const float dy0 = rowDy[size_t(sg.i0)], ddy = rowDy[size_t(sg.i1)] - dy0;
        const __m256 vdx0 = _mm256_set1_ps(dx0), vddx = _mm256_set1_ps(ddx);
        const __m256 vdy0 = _mm256_set1_ps(dy0), vddy = _mm256_set1_ps(ddy);
        int x = sg.start;
        for (; x + 8 <= sg.end; x += 8) {
            const __m256 va = _mm256_loadu_ps(wxP + x);
            const __m256 vx = _mm256_add_ps(_mm256_set1_ps(float(x)), vRamp);
            const __m256 vsx = _mm256_add_ps(vx, _mm256_fmadd_ps(va, vddx, vdx0));
            if (sx) _mm256_storeu_ps(sx + x, vsx);
            const __m256 vfx = _mm256_min_ps(_mm256_max_ps(vsx, vZero), vwMax);
            const __m256 vsy = _mm256_add_ps(vy, _mm256_fmadd_ps(va, vddy, vdy0));
            if (sy) _mm256_storeu_ps(sy + x, vsy);
            if (row) {
                const __m256 badX = _mm256_or_ps(_mm256_cmp_ps(vsx, vZero, _CMP_NGE_UQ), _mm256_cmp_ps(vsx, vwMax, _CMP_NLE_UQ));
                const __m256 badY = _mm256_or_ps(_mm256_cmp_ps(vsy, vZero, _CMP_NGE_UQ), _mm256_cmp_ps(vsy, vhMax, _CMP_NLE_UQ));
                const unsigned bits = _mm256_movemask_ps(_mm256_or_ps(badX, badY));
                if (bits) {
                    putInvalidBits(row, x, bits, 8);
                    hadInvalid = true;
                }
            }
            const __m256 vfy = _mm256_min_ps(_mm256_max_ps(vsy, vZero), vhMax);
            const __m256i vx0 = _mm256_min_epi32(_mm256_cvttps_epi32(vfx), vW2);
            const __m256i vy0 = _mm256_min_epi32(_mm256_cvttps_epi32(vfy), vH2);
            const __m256 vax = _mm256_sub_ps(vfx, _mm256_cvtepi32_ps(vx0));
            const __m256 vay = _mm256_sub_ps(vfy, _mm256_cvtepi32_ps(vy0));
            const __m256 omx = _mm256_sub_ps(vOne, vax);
            const __m256 omy = _mm256_sub_ps(vOne, vay);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(x0P + x), vx0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y0P + x), vy0);
            _mm256_storeu_ps(w00P + x, _mm256_mul_ps(omx, omy));
            _mm256_storeu_ps(w01P + x, _mm256_mul_ps(vax, omy));
            _mm256_storeu_ps(w10P + x, _mm256_mul_ps(omx, vay));
            _mm256_storeu_ps(w11P + x, _mm256_mul_ps(vax, vay));
        }
        for (; x < sg.end; ++x) {
            const float a = wxP[x];
            const float rawx = float(x) + dx0 + a * ddx;
            if (sx) sx[x] = rawx;
            const float fx = clampCoord(rawx, wMax);
            const float rawy = float(y) + dy0 + a * ddy;
            if (sy) sy[x] = rawy;
            if (row && outsideImage(rawx, rawy, wMax, hMax)) {
                row[x / 64] |= uint64_t(1) << (x % 64);
                hadInvalid = true;
            }
            const float fy = clampCoord(rawy, hMax);
            const int x0 = std::min(int(fx), W - 2), y0 = std::min(int(fy), H - 2);
            const float ax = fx - float(x0), ay = fy - float(y0);
            x0P[x] = x0;
            y0P[x] = y0;
            w00P[x] = (1.f - ax) * (1.f - ay);
            w01P[x] = ax * (1.f - ay);
            w10P[x] = (1.f - ax) * ay;
            w11P[x] = ax * ay;
        }
    }
}

__attribute__((target("avx2,fma"))) void nonrigidChannelRowAvx2(const int16_t* srcBase, int16_t* dst, int W,
                                                                 const int* x0P, const int* y0P, const float* w00P,
                                                                 const float* w01P, const float* w10P, const float* w11P) {
    const __m256 sign = _mm256_set1_ps(-0.f), half = _mm256_set1_ps(0.5f), one = _mm256_set1_ps(1.f);
    const __m256i viRamp = _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    const __m256i allOnes = _mm256_set1_epi32(-1);
    const __m256i vW = _mm256_set1_epi32(W);
#define NEO2P_LOAD8(p) _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))))
    int x = 0;
    for (; x + 8 <= W; x += 8) {
        const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0P + x));
        const __m256i vy0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y0P + x));
        const int rx0 = x0P[x], ry0 = y0P[x];
        const __m256i dy = _mm256_xor_si256(vy0, _mm256_set1_epi32(ry0));
        const __m256i dx = _mm256_xor_si256(vx0, _mm256_add_epi32(_mm256_set1_epi32(rx0), viRamp));
        __m256 v;
        if (_mm256_testz_si256(_mm256_or_si256(dy, dx), allOnes)) {
            const int16_t* p0 = srcBase + size_t(ry0) * W + rx0;
            const int16_t* p1 = p0 + W;
            v = _mm256_mul_ps(NEO2P_LOAD8(p0), _mm256_loadu_ps(w00P + x));
            v = _mm256_fmadd_ps(NEO2P_LOAD8(p0 + 1), _mm256_loadu_ps(w01P + x), v);
            v = _mm256_fmadd_ps(NEO2P_LOAD8(p1), _mm256_loadu_ps(w10P + x), v);
            v = _mm256_fmadd_ps(NEO2P_LOAD8(p1 + 1), _mm256_loadu_ps(w11P + x), v);
        } else {
            const __m256i idx0 = _mm256_add_epi32(_mm256_mullo_epi32(vy0, vW), vx0);
            const __m256i g0 = _mm256_i32gather_epi32(reinterpret_cast<const int*>(srcBase), idx0, 2);
            const __m256i g1 = _mm256_i32gather_epi32(reinterpret_cast<const int*>(srcBase), _mm256_add_epi32(idx0, vW), 2);
            const __m256 s00 = _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(g0, 16), 16));
            const __m256 s01 = _mm256_cvtepi32_ps(_mm256_srai_epi32(g0, 16));
            const __m256 s10 = _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(g1, 16), 16));
            const __m256 s11 = _mm256_cvtepi32_ps(_mm256_srai_epi32(g1, 16));
            v = _mm256_mul_ps(s00, _mm256_loadu_ps(w00P + x));
            v = _mm256_fmadd_ps(s01, _mm256_loadu_ps(w01P + x), v);
            v = _mm256_fmadd_ps(s10, _mm256_loadu_ps(w10P + x), v);
            v = _mm256_fmadd_ps(s11, _mm256_loadu_ps(w11P + x), v);
        }
        roundStore8Avx2(v, dst + x, sign, half, one);
    }
#undef NEO2P_LOAD8
    for (; x < W; ++x) {
        const int16_t* p0 = srcBase + size_t(y0P[x]) * W;
        const int16_t* p1 = p0 + W;
        const int x0 = x0P[x];
        const float v = p0[x0] * w00P[x] + p0[x0 + 1] * w01P[x] + p1[x0] * w10P[x] + p1[x0 + 1] * w11P[x];
        dst[x] = int16_t(roundHalfAway(v));
    }
}
#endif

std::atomic<bool> g_shiftsSimd{true};

}  // namespace

bool applyShiftsSimd() {
#ifdef NEO2P_X86_AVX2_ROWS
    static const bool cpu = cpuHasAvx2Fma();
    return cpu && g_shiftsSimd.load(std::memory_order_relaxed);
#elif defined(__ARM_NEON) && defined(__aarch64__)
    return g_shiftsSimd.load(std::memory_order_relaxed);
#else
    return false;
#endif
}

bool setApplyShiftsSimd(bool on) { return g_shiftsSimd.exchange(on); }

// ------------------------------------------------------------------ thread pool
ThreadPool::ThreadPool(int threads) {
    if (threads <= 0) threads = std::max(1, int(std::thread::hardware_concurrency()));
    // A worker that cannot be started (no thread or memory left): the pool works with those started, run() doing the
    // rest on the calling thread, instead of ending the process with joinable threads left behind.
    try {
        workers_.reserve(size_t(threads - 1));
        for (int i = 0; i < threads - 1; ++i) workers_.emplace_back([this] { work(); });
    } catch (...) {
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        quit_ = true;
    }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
}

void ThreadPool::run(int count, const std::function<void(int)>& fn) {
    if (count <= 0) return;
    failed_ = false;
    if (workers_.empty() || count == 1) {
        try {
            for (int i = 0; i < count; ++i) fn(i);
        } catch (...) {
            failed_ = true;
            throw;
        }
        return;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        fn_ = &fn;
        count_ = count;
        next_ = 0;
        active_ = int(workers_.size());
        ++generation_;
    }
    cv_.notify_all();
    for (int i; (i = next_++) < count;) call(fn, i);
    std::unique_lock<std::mutex> lk(mu_);
    doneCv_.wait(lk, [this] { return active_ == 0; });
    fn_ = nullptr;
    const std::exception_ptr e = error_;
    error_ = nullptr;
    lk.unlock();
    if (e) std::rethrow_exception(e);
}

void ThreadPool::call(const std::function<void(int)>& fn, int i) {
    try {
        fn(i);
    } catch (...) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!error_) error_ = std::current_exception();
        next_ = count_;  // the rest skipped
        failed_ = true;   // and a callback taking several in turn stops
    }
}

void ThreadPool::work() {
    uint64_t seen = 0;
    for (;;) {
        const std::function<void(int)>* fn;
        int count;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return quit_ || generation_ != seen; });
            if (quit_) return;
            seen = generation_;
            fn = fn_;
            count = count_;
        }
        for (int i; (i = next_++) < count;) call(*fn, i);
        std::lock_guard<std::mutex> lk(mu_);
        if (--active_ == 0) doneCv_.notify_all();
    }
}

// ------------------------------------------------------------------ FFT
void Fft2::Axis::init(int len) {
    n = len;
    rev.assign(size_t(n), 0);
    int bits = 0;
    while ((1 << bits) < n) ++bits;
    for (int i = 0; i < n; ++i) {
        int r = 0;
        for (int b = 0; b < bits; ++b) r |= ((i >> b) & 1) << (bits - 1 - b);
        rev[size_t(i)] = r;
    }
    wr.assign(size_t(std::max(1, n / 2)), 1.f);
    wi.assign(size_t(std::max(1, n / 2)), 0.f);
    for (int k = 0; k < n / 2; ++k) wr[size_t(k)] = float(std::cos(2 * kPi * k / n)), wi[size_t(k)] = float(-std::sin(2 * kPi * k / n));
}

namespace {
// The merged radix-4 (plus optional initial radix-2/4) DIT stages over n rows of L lanes (split re / im,
// row r at r * L), the rows already in bit-reversed order; sgn -1 conjugates the twiddles (the inverse).
template <int L>
void stripStages(float* __restrict re, float* __restrict im, int n, int lanes, const float* __restrict twr, const float* __restrict twi, float sgn) {
    if (n < 2) return;
    const int nl = L > 0 ? L : lanes;
    int stages = 0;
    for (int v = n; v > 1; v >>= 1) ++stages;
    int startLen;
    if (stages & 1) {
        for (int i = 0; i < n; i += 2) {
            float* __restrict r0 = re + size_t(i) * nl;
            float* __restrict i0 = im + size_t(i) * nl;
            float* __restrict r1 = re + size_t(i + 1) * nl;
            float* __restrict i1 = im + size_t(i + 1) * nl;
            for (int l = 0; l < nl; ++l) {
                const float x0r = r0[l], x0i = i0[l];
                const float x1r = r1[l], x1i = i1[l];
                r0[l] = x0r + x1r, i0[l] = x0i + x1i;
                r1[l] = x0r - x1r, i1[l] = x0i - x1i;
            }
        }
        startLen = 8;
    } else {
        for (int i = 0; i < n; i += 4) {
            float* __restrict r0 = re + size_t(i) * nl;
            float* __restrict i0 = im + size_t(i) * nl;
            float* __restrict r1 = re + size_t(i + 1) * nl;
            float* __restrict i1 = im + size_t(i + 1) * nl;
            float* __restrict r2 = re + size_t(i + 2) * nl;
            float* __restrict i2 = im + size_t(i + 2) * nl;
            float* __restrict r3 = re + size_t(i + 3) * nl;
            float* __restrict i3 = im + size_t(i + 3) * nl;
            for (int l = 0; l < nl; ++l) {
                const float x0r = r0[l], x0i = i0[l], x1r = r1[l], x1i = i1[l];
                const float x2r = r2[l], x2i = i2[l], x3r = r3[l], x3i = i3[l];
                const float t0r = x0r + x1r, t0i = x0i + x1i;
                const float t1r = x0r - x1r, t1i = x0i - x1i;
                const float t2r = x2r + x3r, t2i = x2i + x3i;
                const float t3r = x2r - x3r, t3i = x2i - x3i;
                const float v3r = sgn * t3i, v3i = -sgn * t3r;
                r0[l] = t0r + t2r, i0[l] = t0i + t2i;
                r2[l] = t0r - t2r, i2[l] = t0i - t2i;
                r1[l] = t1r + v3r, i1[l] = t1i + v3i;
                r3[l] = t1r - v3r, i3[l] = t1i - v3i;
            }
        }
        startLen = 16;
    }
    for (int len = startLen; len <= n; len <<= 2) {
        const int q = len >> 2, s = n / len;
        for (int i = 0; i < n; i += len) {
            for (int j = 0; j < q; ++j) {
                const float w2r = twr[size_t(2 * j) * s], w2i = sgn * twi[size_t(2 * j) * s];
                const float w1r = twr[size_t(j) * s], w1i = sgn * twi[size_t(j) * s];
                const int p0 = i + j, p1 = p0 + q, p2 = p1 + q, p3 = p2 + q;
                float* __restrict r0 = re + size_t(p0) * nl;
                float* __restrict i0 = im + size_t(p0) * nl;
                float* __restrict r1 = re + size_t(p1) * nl;
                float* __restrict i1 = im + size_t(p1) * nl;
                float* __restrict r2 = re + size_t(p2) * nl;
                float* __restrict i2 = im + size_t(p2) * nl;
                float* __restrict r3 = re + size_t(p3) * nl;
                float* __restrict i3 = im + size_t(p3) * nl;
                for (int l = 0; l < nl; ++l) {
                    const float x0r = r0[l], x0i = i0[l], x1r = r1[l], x1i = i1[l];
                    const float x2r = r2[l], x2i = i2[l], x3r = r3[l], x3i = i3[l];
                    const float a1r = x1r * w2r - x1i * w2i, a1i = x1r * w2i + x1i * w2r;
                    const float a3r = x3r * w2r - x3i * w2i, a3i = x3r * w2i + x3i * w2r;
                    const float t0r = x0r + a1r, t0i = x0i + a1i;
                    const float t1r = x0r - a1r, t1i = x0i - a1i;
                    const float t2r = x2r + a3r, t2i = x2i + a3i;
                    const float t3r = x2r - a3r, t3i = x2i - a3i;
                    const float u2r = t2r * w1r - t2i * w1i, u2i = t2r * w1i + t2i * w1r;
                    const float u3r = t3r * w1r - t3i * w1i, u3i = t3r * w1i + t3i * w1r;
                    const float v3r = sgn * u3i, v3i = -sgn * u3r;
                    r0[l] = t0r + u2r, i0[l] = t0i + u2i;
                    r2[l] = t0r - u2r, i2[l] = t0i - u2i;
                    r1[l] = t1r + v3r, i1[l] = t1i + v3i;
                    r3[l] = t1r - v3r, i3[l] = t1i - v3i;
                }
            }
        }
    }
}

template <int L>
void bitReverseRowsInPlace(float* re, float* im, const int* rev, int n, int lanes) {
    const int nl = L > 0 ? L : lanes;
    for (int r = 0; r < n; ++r) {
        const int rv = rev[r];
        if (r >= rv) continue;
        float* __restrict ar = re + size_t(r) * nl;
        float* __restrict ai = im + size_t(r) * nl;
        float* __restrict br = re + size_t(rv) * nl;
        float* __restrict bi = im + size_t(rv) * nl;
        for (int l = 0; l < nl; ++l) {
            std::swap(ar[l], br[l]);
            std::swap(ai[l], bi[l]);
        }
    }
}
}  // namespace

// What init() made (MKL's descriptors, vDSP's setup), freed and cleared: the destructor's, and init()'s before it makes them
// again (a second init() on one instance left the first's setup, or sent a size vDSP does not take to it,
// and MKL's real plans, tried once, stayed those of the first size).
void Fft2::release() {
#ifdef NEO2P_HAVE_MKL
    for (void** d : {&mkl_, &mklRf_, &mklRb_, &mklInF_, &mklInB_})
        if (*d) {
            DFTI_DESCRIPTOR_HANDLE h = static_cast<DFTI_DESCRIPTOR_HANDLE>(*d);
            DftiFreeDescriptor(&h);
            *d = nullptr;
        }
#endif
#ifdef NEO2P_HAVE_VDSP
    if (vdsp_) vDSP_destroy_fftsetup(static_cast<FFTSetup>(vdsp_));
    vdsp_ = nullptr;
    log2x_ = log2y_ = 0;
#endif
    realTried_ = inPlaceTried_ = false;
}

Fft2::~Fft2() {
    release();
}

bool Fft2::usesMkl() {
#ifdef NEO2P_HAVE_MKL
    return true;
#else
    return false;
#endif
}

bool Fft2::usesVdsp() {
#ifdef NEO2P_HAVE_VDSP
    return true;
#else
    return false;
#endif
}

bool Fft2::init(int nx, int ny, bool ownOnly, Backend backend) {
    release();
    if (ownOnly) realTried_ = true;  // no real plans either: forwardReal / inverseReal through our own complex transform
    nx_ = nx, ny_ = ny;
#ifdef NEO2P_HAVE_VDSP
    // vDSP's 1-D batched transforms (vDSP_fftm_zrip / vDSP_fftm_zip + vDSP_mtrans): powers of two, 8 or more
    // on each side. One setup (the twiddles up to the longer side) a transform; others fall through to the radix-2 below.
    log2x_ = exactLog2(nx), log2y_ = exactLog2(ny);
    if (!ownOnly && log2x_ >= 3 && log2y_ >= 3) {
        if (FFTSetup s = vDSP_create_fftsetup(vDSP_Length(std::max(log2x_, log2y_)), kFFTRadix2)) {
            vdsp_ = s;
            return true;
        }
    }
#endif
#ifdef NEO2P_HAVE_MKL
    DFTI_DESCRIPTOR_HANDLE h = nullptr;
    MKL_LONG len[2] = {ny, nx};
    if (!ownOnly && DftiCreateDescriptor(&h, DFTI_SINGLE, DFTI_COMPLEX, 2, len) == DFTI_NO_ERROR &&
        DftiSetValue(h, DFTI_BACKWARD_SCALE, 1.0f / float(nx * ny)) == DFTI_NO_ERROR && DftiCommitDescriptor(h) == DFTI_NO_ERROR) {
        mkl_ = h;
        return true;
    }
    if (h) DftiFreeDescriptor(&h);
#endif
    stages8_ = [](float* re, float* im, int n, int lanes, const float* wr, const float* wi, int sign) {
        stripStages<8>(re, im, n, lanes, wr, wi, float(sign));
    };
#ifdef NEO2P_X86_64_SIMD
    // Restrict automatic selection to the measured full-plane sizes. Tests may
    // exercise the same stages and tiles on short strips and rectangular planes.
#ifdef NEO2P_BASELINE_FFT
    const bool measured = false;
#else
    const bool measured = nx == ny && nx >= 64 && nx <= 2048;
#endif
    tiles_ = cpuHasAvx2Fma() && (backend == Backend::Avx2 || (backend == Backend::Auto && measured));
    if (tiles_) stages8_ = stripStagesAvx2;
#else
    (void)backend;
#endif
    ax_.init(nx);
    axHalf_.init(std::max(1, nx / 2));
    ay_.init(ny);
    re_.assign(size_t(std::max(nx, ny)) * kLanes, 0.f);
    im_.assign(re_.size(), 0.f);
    return true;
}

// Columns first (strips of kLanes columns: the y transform), then rows (strips of kLanes rows, transposed into
// the strip: the x transform). The strip (n x kLanes x 2 floats, 32 KiB at n = 512) stays in the cache through
// its log2 n stages.
void Fft2::plain(cf* data, bool inverse) {
    float* d = reinterpret_cast<float*>(data);
    const float sgn = inverse ? -1.f : 1.f;
    const float scale = inverse ? 1.0f / float(nx_ * ny_) : 1.f;
    float* re = re_.data();
    float* im = im_.data();
    auto stages = [&](const Axis& a, int lanes) {
        if (lanes == kLanes)
            stages8_(re, im, a.n, lanes, a.wr.data(), a.wi.data(), sgn);
        else
            stripStages<0>(re, im, a.n, lanes, a.wr.data(), a.wi.data(), sgn);
    };
    for (int x0 = 0; x0 < nx_; x0 += kLanes) {  // y
        const int L = std::min(kLanes, nx_ - x0);
#ifdef NEO2P_X86_64_SIMD
        if (tiles_ && L == 8)
            packCols8(d + 2 * x0, 2 * nx_, ny_, ay_.rev.data(), re, im);
        else
#endif
            for (int r = 0; r < ny_; ++r) {
                const float* s = d + 2 * (size_t(ay_.rev[size_t(r)]) * nx_ + x0);
                for (int l = 0; l < L; ++l) re[size_t(r) * L + l] = s[2 * l], im[size_t(r) * L + l] = s[2 * l + 1];
            }
        stages(ay_, L);
#ifdef NEO2P_X86_64_SIMD
        if (tiles_ && L == 8)
            unpackCols8(d + 2 * x0, 2 * nx_, ny_, re, im);
        else
#endif
            for (int y = 0; y < ny_; ++y) {
                float* t = d + 2 * (size_t(y) * nx_ + x0);
                for (int l = 0; l < L; ++l) t[2 * l] = re[size_t(y) * L + l], t[2 * l + 1] = im[size_t(y) * L + l];
            }
    }
    for (int y0 = 0; y0 < ny_; y0 += kLanes) {  // x
        const int L = std::min(kLanes, ny_ - y0);
#ifdef NEO2P_X86_64_SIMD
        if (tiles_ && L == 8 && nx_ >= 8)
            packRows8(d + 2 * size_t(y0) * nx_, nx_, ax_.rev.data(), re, im);
        else
#endif
            for (int l = 0; l < L; ++l) {
                const float* s = d + 2 * size_t(y0 + l) * nx_;
                for (int r = 0; r < nx_; ++r) {
                    const int x = ax_.rev[size_t(r)];
                    re[size_t(r) * L + l] = s[2 * x], im[size_t(r) * L + l] = s[2 * x + 1];
                }
            }
        stages(ax_, L);
#ifdef NEO2P_X86_64_SIMD
        if (tiles_ && L == 8 && nx_ >= 8)
            unpackRows8(d + 2 * size_t(y0) * nx_, nx_, &scale, re, im);
        else
#endif
            for (int l = 0; l < L; ++l) {
                float* t = d + 2 * size_t(y0 + l) * nx_;
                for (int x = 0; x < nx_; ++x) t[2 * x] = re[size_t(x) * L + l] * scale, t[2 * x + 1] = im[size_t(x) * L + l] * scale;
            }
    }
}

void Fft2::forward(cf* data) {
#ifdef NEO2P_HAVE_MKL
    if (mkl_) {
        DftiComputeForward(static_cast<DFTI_DESCRIPTOR_HANDLE>(mkl_), data);
        return;
    }
#endif
#ifdef NEO2P_HAVE_VDSP
    if (vdsp_) {
        vdspComplex(data, false);
        return;
    }
#endif
    plain(data, false);
}

#ifdef NEO2P_HAVE_VDSP
// The complex transform through split complex planes (stride 1): e^(-i ...) forward, e^(+i ...) back, scaled by 1 / (nx ny)
// back as the others. vDSP's own strided form on the interleaved values (stride 2, no copy) was about 15 times slower
// (Apple M2, 512 x 512: 17.6 ms a forward + backward pair against 1.1; the built-in radix-2: 9).
// Batching 1-D FFTs with vDSP_mtrans here, as the real transforms below do, was tried and not kept: alone it
// is up to 25 % faster from 512 x 256 up, but with every core busy, as patchwarp's convolutions run (24 transforms of
// 1024 x 1024 over the pool), it is 1.5 times slower (27 ms a pair a thread against 43): the transposes are more memory
// traffic, and the memory is then what limits. The real transforms gain with every core busy too (1024 x 1024: 21 -> 17 ms,
// 2048 x 2048: 160 -> 93 ms a pair), so they keep it.
void Fft2::vdspComplex(cf* data, bool inverse) {
    const size_t n = size_t(nx_) * ny_;
    float* re = vdspScratch(2 * n);
    DSPSplitComplex sp{re, re + n};
    vDSP_ctoz(reinterpret_cast<const DSPComplex*>(data), 2, &sp, 1, vDSP_Length(n));
    vDSP_fft2d_zip(static_cast<FFTSetup>(vdsp_), &sp, 1, vDSP_Stride(nx_), vDSP_Length(log2x_), vDSP_Length(log2y_),
                   inverse ? kFFTDirection_Inverse : kFFTDirection_Forward);
    if (inverse) {
        const float s = 1.0f / (float(nx_) * float(ny_));  // vDSP's inverse is unscaled
        vDSP_vsmul(re, 1, &s, re, 1, vDSP_Length(2 * n));   // (the two planes follow each other)
    }
    vDSP_ztoc(&sp, 1, reinterpret_cast<DSPComplex*>(data), 2, vDSP_Length(n));
}

void Fft2::vdspInputPlanes(float*& re, float*& im) {
    const size_t plane = size_t(nx_ / 2) * ny_;
    float* buf = vdspScratch(4 * plane);
    re = buf;
    im = buf + plane;
}

// Fused phase correlation on vDSP: rows (vDSP_fftm_zrip) -> transpose (vDSP_mtrans) -> cols
// (vDSP_fftm_zip for x = 1..hx-1 and one vDSP_fft_zip for x = 0 and x = hx together) -> in-place whiten + multiply
// directly on transposed split-complex planes -> inverse cols -> transpose -> inverse rows.
void Fft2::correlateVdspLoaded(const float* refRe, const float* refIm, float p, float* out) {
    const int hx = nx_ / 2;
    const size_t plane = size_t(hx) * ny_;
    float* buf = vdspScratch(4 * plane);
    DSPSplitComplex spa{buf, buf + plane};
    DSPSplitComplex spb{buf + 2 * plane, buf + 3 * plane};
    vDSP_fftm_zrip(static_cast<FFTSetup>(vdsp_), &spa, 1, vDSP_Stride(hx), vDSP_Length(log2x_), vDSP_Length(ny_), kFFTDirection_Forward);
    vDSP_mtrans(spa.realp, 1, spb.realp, 1, vDSP_Length(hx), vDSP_Length(ny_));
    vDSP_mtrans(spa.imagp, 1, spb.imagp, 1, vDSP_Length(hx), vDSP_Length(ny_));
    DSPSplitComplex cols{spb.realp + ny_, spb.imagp + ny_};
    vDSP_fftm_zip(static_cast<FFTSetup>(vdsp_), &cols, 1, vDSP_Stride(ny_), vDSP_Length(log2y_), vDSP_Length(hx - 1), kFFTDirection_Forward);
    vDSP_fft_zip(static_cast<FFTSetup>(vdsp_), &spb, 1, vDSP_Length(log2y_), kFFTDirection_Forward);

    // Columns 1 .. hx - 1 (spb holds 2 * DFT; refRe / refIm already include 1 / (nx ny)).
    float* __restrict re = spb.realp + ny_;
    float* __restrict im = spb.imagp + ny_;
    const float* __restrict rr = refRe + ny_;
    const float* __restrict ri = refIm + ny_;
    const size_t nCols = size_t(hx - 1) * ny_;
    if (p == 1.f) {
        for (size_t i = 0; i < nCols; ++i) {
            const float sr = re[i], si = im[i];
            const float inv = 1.0f / (std::sqrt(sr * sr + si * si) + 2e-3f);  // (2 X)/(|2 X| + 2e-3) == X/(|X| + 1e-3)
            const float ar = sr * inv, ai = si * inv;
            const float br = rr[i], bi = ri[i];
            re[i] = ar * br - ai * bi;
            im[i] = ar * bi + ai * br;
        }
    } else if (p == 0.f) {
        constexpr float inv = 0.5f / (1.0f + 1e-3f);
        for (size_t i = 0; i < nCols; ++i) {
            const float ar = re[i] * inv, ai = im[i] * inv;
            const float br = rr[i], bi = ri[i];
            re[i] = ar * br - ai * bi;
            im[i] = ar * bi + ai * br;
        }
    } else if (p == 0.5f) {
        for (size_t i = 0; i < nCols; ++i) {
            const float inv = 1.0f / (std::sqrt(0.5f * std::sqrt(re[i] * re[i] + im[i] * im[i])) + 1e-3f);
            const float ar = 0.5f * re[i] * inv, ai = 0.5f * im[i] * inv;
            const float br = rr[i], bi = ri[i];
            re[i] = ar * br - ai * bi;
            im[i] = ar * bi + ai * br;
        }
    } else {
        for (size_t i = 0; i < nCols; ++i) {
            const float sr = 0.5f * re[i], si = 0.5f * im[i];
            const float inv = 1.0f / (std::pow(std::sqrt(sr * sr + si * si), p) + 1e-3f);
            const float ar = sr * inv, ai = si * inv;
            const float br = rr[i], bi = ri[i];
            re[i] = ar * br - ai * bi;
            im[i] = ar * bi + ai * br;
        }
    }

    // Columns x = 0 and x = hx packed in spb[0 .. ny_ - 1] as Z[ky] = 2 * (X[ky][0] + i * X[ky][hx]).
    const size_t hxOff = size_t(hx) * ny_;
    auto whitenMul = [&](float xr, float xi, float br, float bi, float& or_, float& oi_) {
        const float inv = 1.0f / whitening(xr, xi, p);
        const float ar = xr * inv, ai = xi * inv;
        or_ = ar * br - ai * bi;
        oi_ = ar * bi + ai * br;
    };
    for (int ky : {0, ny_ / 2}) {
        const float x0 = 0.5f * spb.realp[ky], xh = 0.5f * spb.imagp[ky];
        spb.realp[ky] = x0 / whitening(x0, 0.f, p) * refRe[ky];
        spb.imagp[ky] = xh / whitening(xh, 0.f, p) * refRe[hxOff + ky];
    }
    for (int ky = 1; ky < ny_ / 2; ++ky) {
        const int j = ny_ - ky;
        const float zr1 = spb.realp[ky], zi1 = spb.imagp[ky];
        const float zr2 = spb.realp[j], zi2 = spb.imagp[j];
        float ar, ai, br, bi;
        whitenMul(0.25f * (zr1 + zr2), 0.25f * (zi1 - zi2), refRe[ky], refIm[ky], ar, ai);
        whitenMul(0.25f * (zi1 + zi2), 0.25f * (zr2 - zr1), refRe[hxOff + ky], refIm[hxOff + ky], br, bi);
        spb.realp[ky] = ar - bi;
        spb.imagp[ky] = ai + br;
        spb.realp[j] = ar + bi;
        spb.imagp[j] = -ai + br;
    }

    vDSP_fft_zip(static_cast<FFTSetup>(vdsp_), &spb, 1, vDSP_Length(log2y_), kFFTDirection_Inverse);
    vDSP_fftm_zip(static_cast<FFTSetup>(vdsp_), &cols, 1, vDSP_Stride(ny_), vDSP_Length(log2y_), vDSP_Length(hx - 1), kFFTDirection_Inverse);
    vDSP_mtrans(spb.realp, 1, spa.realp, 1, vDSP_Length(ny_), vDSP_Length(hx));
    vDSP_mtrans(spb.imagp, 1, spa.imagp, 1, vDSP_Length(ny_), vDSP_Length(hx));
    vDSP_fftm_zrip(static_cast<FFTSetup>(vdsp_), &spa, 1, vDSP_Stride(hx), vDSP_Length(log2x_), vDSP_Length(ny_), kFFTDirection_Inverse);
    vDSP_ztoc(&spa, 1, reinterpret_cast<DSPComplex*>(out), 2, vDSP_Length(plane));
}
#endif

bool Fft2::realPlans(bool inPlace) {
    // Made at their first use (callers of the complex transform only, e.g. patchwarp's convolution
    // with a new Fft2 each time, paid for two more plans); tried once.
    bool& tried = inPlace ? inPlaceTried_ : realTried_;
    void*& fwd = inPlace ? mklInF_ : mklRf_;
    if (tried) return fwd != nullptr;
    tried = true;
#ifdef NEO2P_HAVE_MKL
    void*& inv = inPlace ? mklInB_ : mklRb_;
    const int nx = nx_, ny = ny_;
    MKL_LONG len[2] = {ny, nx};
    // CCE half spectra, with independent forward and backward strides.
    {
        MKL_LONG image[3] = {0, inPlace ? 2 * halfWidth() : nx, 1}, half[3] = {0, nx / 2 + 1, 1};
        auto real = [&](bool forward, void*& out) {
            DFTI_DESCRIPTOR_HANDLE d = nullptr;
            if (DftiCreateDescriptor(&d, DFTI_SINGLE, DFTI_REAL, 2, len) == DFTI_NO_ERROR &&
                DftiSetValue(d, DFTI_PLACEMENT, inPlace ? DFTI_INPLACE : DFTI_NOT_INPLACE) == DFTI_NO_ERROR &&
                DftiSetValue(d, DFTI_CONJUGATE_EVEN_STORAGE, DFTI_COMPLEX_COMPLEX) == DFTI_NO_ERROR &&
                DftiSetValue(d, DFTI_INPUT_STRIDES, forward ? image : half) == DFTI_NO_ERROR &&
                DftiSetValue(d, DFTI_OUTPUT_STRIDES, forward ? half : image) == DFTI_NO_ERROR &&
                (forward || DftiSetValue(d, DFTI_BACKWARD_SCALE, 1.0f / float(nx * ny)) == DFTI_NO_ERROR) &&
                DftiCommitDescriptor(d) == DFTI_NO_ERROR) {
                out = d;
                return;
            }
            if (d) DftiFreeDescriptor(&d);
        };
        real(true, fwd);
        real(false, inv);
        if (!fwd || !inv) {  // both or neither (the complex path then)
            for (void** d : {&fwd, &inv})
                if (*d) {
                    DFTI_DESCRIPTOR_HANDLE x = static_cast<DFTI_DESCRIPTOR_HANDLE>(*d);
                    DftiFreeDescriptor(&x);
                    *d = nullptr;
                }
        }
    }
    return fwd != nullptr;
#else
    return false;
#endif
}

#ifdef NEO2P_HAVE_MKL
void Fft2::forwardRealInPlace(cf* buffer) {
    DftiComputeForward(static_cast<DFTI_DESCRIPTOR_HANDLE>(mklInF_), buffer);
}

void Fft2::inverseRealInPlace(cf* buffer) {
    DftiComputeBackward(static_cast<DFTI_DESCRIPTOR_HANDLE>(mklInB_), buffer);
}
#endif

void Fft2::forwardReal(const float* in, cf* half) {
    const int hw = halfWidth();
#ifdef NEO2P_HAVE_MKL
    if (realPlans()) {
        DftiComputeForward(static_cast<DFTI_DESCRIPTOR_HANDLE>(mklRf_), const_cast<float*>(in), half);
        return;
    }
#endif
#ifdef NEO2P_HAVE_VDSP
    if (vdsp_) {
        // Real 2-D forward via 1-D batched row FFTs + transpose + 1-D batched column FFTs:
        // rows (fftm_zrip, 2x scale) -> mtrans -> cols 1..hx-1 (fftm_zip) + col 0 (fft_zip on real x=0 + i*real x=hx).
        const int hx = nx_ / 2;
        const size_t plane = size_t(hx) * ny_;
        float* buf = vdspScratch(4 * plane);
        DSPSplitComplex spa{buf, buf + plane};
        DSPSplitComplex spb{buf + 2 * plane, buf + 3 * plane};
        vDSP_ctoz(reinterpret_cast<const DSPComplex*>(in), 2, &spa, 1, vDSP_Length(plane));
        vDSP_fftm_zrip(static_cast<FFTSetup>(vdsp_), &spa, 1, vDSP_Stride(hx), vDSP_Length(log2x_), vDSP_Length(ny_), kFFTDirection_Forward);
        vDSP_mtrans(spa.realp, 1, spb.realp, 1, vDSP_Length(hx), vDSP_Length(ny_));
        vDSP_mtrans(spa.imagp, 1, spb.imagp, 1, vDSP_Length(hx), vDSP_Length(ny_));
        DSPSplitComplex cols{spb.realp + ny_, spb.imagp + ny_};
        vDSP_fftm_zip(static_cast<FFTSetup>(vdsp_), &cols, 1, vDSP_Stride(ny_), vDSP_Length(log2y_), vDSP_Length(hx - 1), kFFTDirection_Forward);
        vDSP_fft_zip(static_cast<FFTSetup>(vdsp_), &spb, 1, vDSP_Length(log2y_), kFFTDirection_Forward);
        half[0] = cf(0.5f * spb.realp[0], 0.f);
        half[hx] = cf(0.5f * spb.imagp[0], 0.f);
        half[size_t(ny_ / 2) * hw] = cf(0.5f * spb.realp[ny_ / 2], 0.f);
        half[size_t(ny_ / 2) * hw + hx] = cf(0.5f * spb.imagp[ny_ / 2], 0.f);
        for (int ky = 1; ky < ny_ / 2; ++ky) {
            const int j = ny_ - ky;
            const float zr1 = spb.realp[ky], zi1 = spb.imagp[ky];
            const float zr2 = spb.realp[j], zi2 = spb.imagp[j];
            const cf a(0.25f * (zr1 + zr2), 0.25f * (zi1 - zi2));
            const cf b(0.25f * (zi1 + zi2), 0.25f * (zr2 - zr1));
            half[size_t(ky) * hw] = a;
            half[size_t(ky) * hw + hx] = b;
            half[size_t(j) * hw] = std::conj(a);
            half[size_t(j) * hw + hx] = std::conj(b);
        }
        vDSP_mtrans(spb.realp, 1, spa.realp, 1, vDSP_Length(ny_), vDSP_Length(hx));
        vDSP_mtrans(spb.imagp, 1, spa.imagp, 1, vDSP_Length(ny_), vDSP_Length(hx));
        for (int y = 0; y < ny_; ++y) {
            cf* row = half + size_t(y) * hw;
            const float* r = spa.realp + size_t(y) * hx;
            const float* i = spa.imagp + size_t(y) * hx;
            for (int k = 1; k < hx; ++k) row[k] = cf(0.5f * r[k], 0.5f * i[k]);
        }
        return;
    }
#endif
    if (hasOwnReal()) {
        float* re = re_.data();
        float* im = im_.data();
        if (nx_ == 1) {
            for (int r = 0; r < ny_; ++r) re[r] = in[ay_.rev[size_t(r)]], im[r] = 0.f;
            stripStages<1>(re, im, ny_, 1, ay_.wr.data(), ay_.wi.data(), +1.f);
            for (int y = 0; y < ny_; ++y) half[y] = cf(re[y], im[y]);
            return;
        }
        const int hx = nx_ / 2;
        for (int y0 = 0; y0 < ny_; y0 += kLanes) {
            const int L = std::min(kLanes, ny_ - y0);
#ifdef NEO2P_X86_64_SIMD
            if (tiles_ && L == 8 && hx >= 8)
                packRows8(in + size_t(y0) * nx_, hx, axHalf_.rev.data(), re, im);
            else
#endif
                for (int l = 0; l < L; ++l) {
                    const float* s = in + size_t(y0 + l) * nx_;
                    for (int r = 0; r < hx; ++r) {
                        const int m = axHalf_.rev[size_t(r)];
                        re[size_t(r) * L + l] = s[2 * m];
                        im[size_t(r) * L + l] = s[2 * m + 1];
                    }
                }
            if (L == kLanes)
                stages8_(re, im, hx, L, axHalf_.wr.data(), axHalf_.wi.data(), +1.f);
            else stripStages<0>(re, im, hx, L, axHalf_.wr.data(), axHalf_.wi.data(), +1.f);
            for (int l = 0; l < L; ++l) {
                cf* row = half + size_t(y0 + l) * hw;
                row[0] = cf(re[l] + im[l], re[l] - im[l]);
                for (int k = 1; k < hx / 2; ++k) {
                    const int j = hx - k;
                    const float zr1 = re[size_t(k) * L + l], zi1 = im[size_t(k) * L + l];
                    const float zr2 = re[size_t(j) * L + l], zi2 = im[size_t(j) * L + l];
                    const float A = 0.5f * (zr1 + zr2), B = 0.5f * (zi1 - zi2);
                    const float C = 0.5f * (zi1 + zi2), D = 0.5f * (zr2 - zr1);
                    const float wr = ax_.wr[size_t(k)], wi = ax_.wi[size_t(k)];
                    const float tr = C * wr - D * wi, ti = C * wi + D * wr;
                    row[k] = cf(A + tr, B + ti);
                    row[j] = cf(A - tr, -B + ti);
                }
                if ((hx & 1) == 0) {
                    const int kh = hx / 2;
                    row[kh] = cf(re[size_t(kh) * L + l], -im[size_t(kh) * L + l]);
                }
            }
        }
        for (int r = 0; r < ny_; ++r) {
            const cf z = half[size_t(ay_.rev[size_t(r)]) * hw];
            re[r] = z.real(), im[r] = z.imag();
        }
        stripStages<1>(re, im, ny_, 1, ay_.wr.data(), ay_.wi.data(), +1.f);
        half[0] = cf(re[0], 0.f);
        half[hx] = cf(im[0], 0.f);
        if (ny_ >= 2) {
            half[size_t(ny_ / 2) * hw] = cf(re[ny_ / 2], 0.f);
            half[size_t(ny_ / 2) * hw + hx] = cf(im[ny_ / 2], 0.f);
        }
        for (int ky = 1; ky < ny_ / 2; ++ky) {
            const int jy = ny_ - ky;
            const float zr1 = re[ky], zi1 = im[ky], zr2 = re[jy], zi2 = im[jy];
            const cf a(0.5f * (zr1 + zr2), 0.5f * (zi1 - zi2));
            const cf b(0.5f * (zi1 + zi2), 0.5f * (zr2 - zr1));
            half[size_t(ky) * hw] = a;
            half[size_t(ky) * hw + hx] = b;
            half[size_t(jy) * hw] = std::conj(a);
            half[size_t(jy) * hw + hx] = std::conj(b);
        }
        for (int k0 = 1; k0 < hx; k0 += kLanes) {
            const int L = std::min(kLanes, hx - k0);
#ifdef NEO2P_X86_64_SIMD
            if (tiles_ && hw - k0 >= 8)
                packCols8(reinterpret_cast<const float*>(half + k0), 2 * hw, ny_, ay_.rev.data(), re, im);
            else
#endif
                for (int r = 0; r < ny_; ++r) {
                    const cf* s = half + size_t(ay_.rev[size_t(r)]) * hw + k0;
                    // The last full-width load includes the Nyquist column. Its result is discarded.
                    const int loaded = std::min(kLanes, hw - k0);
                    for (int l = 0; l < loaded; ++l) re[size_t(r) * kLanes + l] = s[l].real(), im[size_t(r) * kLanes + l] = s[l].imag();
                    for (int l = loaded; l < kLanes; ++l) re[size_t(r) * kLanes + l] = im[size_t(r) * kLanes + l] = 0.f;
                }
            stages8_(re, im, ny_, L, ay_.wr.data(), ay_.wi.data(), +1.f);
#ifdef NEO2P_X86_64_SIMD
            if (tiles_ && L == 8)
                unpackCols8(reinterpret_cast<float*>(half + k0), 2 * hw, ny_, re, im);
            else
#endif
                for (int ky = 0; ky < ny_; ++ky) {
                    cf* t = half + size_t(ky) * hw + k0;
                    for (int l = 0; l < L; ++l) t[l] = cf(re[size_t(ky) * kLanes + l], im[size_t(ky) * kLanes + l]);
                }
        }
        return;
    }
    // Fallback when a backend exists only for full complex transforms.
    NEO2P_THREAD_LOCAL(std::vector<cf>, full_);
    full_.resize(size_t(nx_) * ny_);
    for (size_t i = 0; i < full_.size(); ++i) full_[i] = cf(in[i], 0.f);
    forward(full_.data());
    for (int y = 0; y < ny_; ++y)
        std::copy(full_.begin() + long(size_t(y) * nx_), full_.begin() + long(size_t(y) * nx_ + hw), half + size_t(y) * hw);
}

void Fft2::inverseReal(const cf* half, float* out) {
    const int hw = halfWidth();
#ifdef NEO2P_HAVE_MKL
    if (realPlans()) {
        DftiComputeBackward(static_cast<DFTI_DESCRIPTOR_HANDLE>(mklRb_), const_cast<cf*>(half), out);
        return;
    }
#endif
#ifdef NEO2P_HAVE_VDSP
    if (vdsp_) {
        // Real 2-D inverse via 1-D batched column FFTs + transpose + 1-D batched row FFTs.
        const int hx = nx_ / 2;
        const size_t plane = size_t(hx) * ny_;
        const float s = 1.0f / (float(nx_) * float(ny_));
        float* buf = vdspScratch(4 * plane);
        DSPSplitComplex spa{buf, buf + plane};
        DSPSplitComplex spb{buf + 2 * plane, buf + 3 * plane};
        for (int y = 0; y < ny_; ++y) {
            const cf* row = half + size_t(y) * hw;
            float* r = spa.realp + size_t(y) * hx;
            float* i = spa.imagp + size_t(y) * hx;
            r[0] = 0.f;
            i[0] = 0.f;
            for (int k = 1; k < hx; ++k) r[k] = s * row[k].real(), i[k] = s * row[k].imag();
        }
        vDSP_mtrans(spa.realp, 1, spb.realp, 1, vDSP_Length(hx), vDSP_Length(ny_));
        vDSP_mtrans(spa.imagp, 1, spb.imagp, 1, vDSP_Length(hx), vDSP_Length(ny_));
        spb.realp[0] = s * half[0].real();
        spb.imagp[0] = s * half[hx].real();
        spb.realp[ny_ / 2] = s * half[size_t(ny_ / 2) * hw].real();
        spb.imagp[ny_ / 2] = s * half[size_t(ny_ / 2) * hw + hx].real();
        for (int ky = 1; ky < ny_ / 2; ++ky) {
            const int j = ny_ - ky;
            const cf a = half[size_t(ky) * hw], b = half[size_t(ky) * hw + hx];
            const float ar = s * a.real(), ai = s * a.imag();
            const float br = s * b.real(), bi = s * b.imag();
            spb.realp[ky] = ar - bi;
            spb.imagp[ky] = ai + br;
            spb.realp[j] = ar + bi;
            spb.imagp[j] = -ai + br;
        }
        vDSP_fft_zip(static_cast<FFTSetup>(vdsp_), &spb, 1, vDSP_Length(log2y_), kFFTDirection_Inverse);
        DSPSplitComplex cols{spb.realp + ny_, spb.imagp + ny_};
        vDSP_fftm_zip(static_cast<FFTSetup>(vdsp_), &cols, 1, vDSP_Stride(ny_), vDSP_Length(log2y_), vDSP_Length(hx - 1), kFFTDirection_Inverse);
        vDSP_mtrans(spb.realp, 1, spa.realp, 1, vDSP_Length(ny_), vDSP_Length(hx));
        vDSP_mtrans(spb.imagp, 1, spa.imagp, 1, vDSP_Length(ny_), vDSP_Length(hx));
        vDSP_fftm_zrip(static_cast<FFTSetup>(vdsp_), &spa, 1, vDSP_Stride(hx), vDSP_Length(log2x_), vDSP_Length(ny_), kFFTDirection_Inverse);
        vDSP_ztoc(&spa, 1, reinterpret_cast<DSPComplex*>(out), 2, vDSP_Length(plane));
        return;
    }
#endif
    if (hasOwnReal()) {
        float* re = re_.data();
        float* im = im_.data();
        if (nx_ == 1) {
            for (int r = 0; r < ny_; ++r) {
                const cf v = half[ay_.rev[size_t(r)]];
                re[r] = v.real(), im[r] = v.imag();
            }
            stripStages<1>(re, im, ny_, 1, ay_.wr.data(), ay_.wi.data(), -1.f);
            const float scale = 1.0f / float(ny_);
            for (int y = 0; y < ny_; ++y) out[y] = re[y] * scale;
            return;
        }
        const int hx = nx_ / 2;
        for (int r = 0; r < ny_; ++r) {
            const int ky = ay_.rev[size_t(r)];
            if (ky == 0 || (ny_ >= 2 && ky == ny_ / 2)) {
                re[r] = half[size_t(ky) * hw].real();
                im[r] = half[size_t(ky) * hw + hx].real();
            } else if (ky < ny_ / 2) {
                const cf a = half[size_t(ky) * hw], b = half[size_t(ky) * hw + hx];
                re[r] = a.real() - b.imag();
                im[r] = a.imag() + b.real();
            } else {
                const int jy = ny_ - ky;
                const cf a = half[size_t(jy) * hw], b = half[size_t(jy) * hw + hx];
                re[r] = a.real() + b.imag();
                im[r] = -a.imag() + b.real();
            }
        }
        stripStages<1>(re, im, ny_, 1, ay_.wr.data(), ay_.wi.data(), -1.f);
        for (int y = 0; y < ny_; ++y) out[size_t(y) * nx_] = re[y], out[size_t(y) * nx_ + 1] = im[y];
        for (int k0 = 1; k0 < hx; k0 += kLanes) {
            const int L = std::min(kLanes, hx - k0);
#ifdef NEO2P_X86_64_SIMD
            if (tiles_ && hw - k0 >= 8)
                packCols8(reinterpret_cast<const float*>(half + k0), 2 * hw, ny_, ay_.rev.data(), re, im);
            else
#endif
                for (int r = 0; r < ny_; ++r) {
                    const cf* s = half + size_t(ay_.rev[size_t(r)]) * hw + k0;
                    // The last full-width load includes the Nyquist column. Its result is discarded.
                    const int loaded = std::min(kLanes, hw - k0);
                    for (int l = 0; l < loaded; ++l) re[size_t(r) * kLanes + l] = s[l].real(), im[size_t(r) * kLanes + l] = s[l].imag();
                    for (int l = loaded; l < kLanes; ++l) re[size_t(r) * kLanes + l] = im[size_t(r) * kLanes + l] = 0.f;
                }
            stages8_(re, im, ny_, L, ay_.wr.data(), ay_.wi.data(), -1.f);
#ifdef NEO2P_X86_64_SIMD
            if (tiles_ && L == 8)
                unpackCols8(out + 2 * k0, nx_, ny_, re, im);
            else
#endif
                for (int y = 0; y < ny_; ++y) {
                    float* t = out + size_t(y) * nx_ + 2 * k0;
                    for (int l = 0; l < L; ++l) t[2 * l] = re[size_t(y) * kLanes + l], t[2 * l + 1] = im[size_t(y) * kLanes + l];
                }
        }
        const float scale = 1.0f / (float(nx_) * float(ny_));
        for (int y0 = 0; y0 < ny_; y0 += kLanes) {
            const int L = std::min(kLanes, ny_ - y0);
            for (int r = 0; r < hx; ++r) {
                const int k = axHalf_.rev[size_t(r)];
                float* __restrict dstRe = re + size_t(r) * L;
                float* __restrict dstIm = im + size_t(r) * L;
                if (k == 0) {
                    for (int l = 0; l < L; ++l) {
                        const float* s = out + size_t(y0 + l) * nx_;
                        dstRe[l] = s[0] + s[1];
                        dstIm[l] = s[0] - s[1];
                    }
                } else {
                    const int j = hx - k;
                    const float wr = ax_.wr[size_t(k)], wi = ax_.wi[size_t(k)];
                    for (int l = 0; l < L; ++l) {
                        const float* s = out + size_t(y0 + l) * nx_;
                        const float xr1 = s[2 * k], xi1 = s[2 * k + 1];
                        const float xr2 = s[2 * j], xi2 = s[2 * j + 1];
                        const float Ar = xr1 + xr2, Ai = xi1 - xi2;
                        const float Dr = xr1 - xr2, Di = xi1 + xi2;
                        dstRe[l] = Ar + (Dr * wi - Di * wr);
                        dstIm[l] = Ai + (Dr * wr + Di * wi);
                    }
                }
            }
            if (L == kLanes)
                stages8_(re, im, hx, L, axHalf_.wr.data(), axHalf_.wi.data(), -1.f);
            else stripStages<0>(re, im, hx, L, axHalf_.wr.data(), axHalf_.wi.data(), -1.f);
#ifdef NEO2P_X86_64_SIMD
            if (tiles_ && L == 8 && hx >= 8)
                unpackRows8(out + size_t(y0) * nx_, hx, &scale, re, im);
            else
#endif
                for (int l = 0; l < L; ++l) {
                    float* __restrict dst = out + size_t(y0 + l) * nx_;
                    for (int m = 0; m < hx; ++m) {
                        dst[2 * m] = re[size_t(m) * L + l] * scale;
                        dst[2 * m + 1] = im[size_t(m) * L + l] * scale;
                    }
                }
        }
        return;
    }
    NEO2P_THREAD_LOCAL(std::vector<cf>, full_);
    full_.resize(size_t(nx_) * ny_);
    for (int y = 0; y < ny_; ++y)
        for (int x = 0; x < nx_; ++x)
            full_[size_t(y) * nx_ + x] = x < hw ? half[size_t(y) * hw + x]
                                                : std::conj(half[size_t((ny_ - y) % ny_) * hw + size_t(nx_ - x)]);
    inverse(full_.data());
    for (size_t i = 0; i < full_.size(); ++i) out[i] = full_[i].real();
}

void Fft2::correlateOwnReal(const float* in, const cf* ref, float p, float* out, int rowRadius) {
    const int hw = halfWidth();
    float* re = re_.data();
    float* im = im_.data();
    if (nx_ == 1) {
        for (int r = 0; r < ny_; ++r) re[r] = in[ay_.rev[size_t(r)]], im[r] = 0.f;
        stripStages<1>(re, im, ny_, 1, ay_.wr.data(), ay_.wi.data(), +1.f);
        for (int ky = 0; ky < ny_; ++ky) {
            const float sr = re[ky], si = im[ky];
            const float inv = 1.0f / whitening(sr, si, p);
            const float ur = sr * inv, ui = si * inv;
            const float br = ref[ky].real(), bi = ref[ky].imag();
            re[ky] = ur * br - ui * bi;
            im[ky] = ur * bi + ui * br;
        }
        bitReverseRowsInPlace<1>(re, im, ay_.rev.data(), ny_, 1);
        stripStages<1>(re, im, ny_, 1, ay_.wr.data(), ay_.wi.data(), -1.f);
        const float scale = 1.0f / float(ny_);
        for (int y = 0; y < ny_; ++y) out[y] = re[y] * scale;
        return;
    }
    const int hx = nx_ / 2;
    // Pass 1: row real FFT -> unpack X_row[y][0..hx] into out (stride nx_ floats = hx complex values per row).
    for (int y0 = 0; y0 < ny_; y0 += kLanes) {
        const int L = std::min(kLanes, ny_ - y0);
#ifdef NEO2P_X86_64_SIMD
        if (tiles_ && L == 8 && hx >= 8)
            packRows8(in + size_t(y0) * nx_, hx, axHalf_.rev.data(), re, im);
        else
#endif
            for (int l = 0; l < L; ++l) {
                const float* s = in + size_t(y0 + l) * nx_;
                for (int r = 0; r < hx; ++r) {
                    const int m = axHalf_.rev[size_t(r)];
                    re[size_t(r) * L + l] = s[2 * m];
                    im[size_t(r) * L + l] = s[2 * m + 1];
                }
            }
        if (L == kLanes)
            stages8_(re, im, hx, L, axHalf_.wr.data(), axHalf_.wi.data(), +1.f);
        else stripStages<0>(re, im, hx, L, axHalf_.wr.data(), axHalf_.wi.data(), +1.f);
        for (int l = 0; l < L; ++l) {
            float* row = out + size_t(y0 + l) * nx_;
            row[0] = re[l] + im[l];
            row[1] = re[l] - im[l];
            for (int k = 1; k < hx / 2; ++k) {
                const int j = hx - k;
                const float zr1 = re[size_t(k) * L + l], zi1 = im[size_t(k) * L + l];
                const float zr2 = re[size_t(j) * L + l], zi2 = im[size_t(j) * L + l];
                const float A = 0.5f * (zr1 + zr2), B = 0.5f * (zi1 - zi2);
                const float C = 0.5f * (zi1 + zi2), D = 0.5f * (zr2 - zr1);
                const float wr = ax_.wr[size_t(k)], wi = ax_.wi[size_t(k)];
                const float tr = C * wr - D * wi, ti = C * wi + D * wr;
                row[2 * k] = A + tr;
                row[2 * k + 1] = B + ti;
                row[2 * j] = A - tr;
                row[2 * j + 1] = -B + ti;
            }
            if ((hx & 1) == 0) {
                const int kh = hx / 2;
                row[2 * kh] = re[size_t(kh) * L + l];
                row[2 * kh + 1] = -im[size_t(kh) * L + l];
            }
        }
    }
    // Pass 2a: packed columns x = 0 and x = hx in L1.
    for (int r = 0; r < ny_; ++r) {
        const float* s = out + size_t(ay_.rev[size_t(r)]) * nx_;
        re[r] = s[0], im[r] = s[1];
    }
    stripStages<1>(re, im, ny_, 1, ay_.wr.data(), ay_.wi.data(), +1.f);
    {
        const float x0 = re[0], xh = im[0];
        re[0] = (x0 / whitening(x0, 0.f, p)) * ref[0].real();
        im[0] = (xh / whitening(xh, 0.f, p)) * ref[hx].real();
    }
    if (ny_ >= 2) {
        const int nh = ny_ / 2;
        const float x0 = re[nh], xh = im[nh];
        re[nh] = (x0 / whitening(x0, 0.f, p)) * ref[size_t(nh) * hw].real();
        im[nh] = (xh / whitening(xh, 0.f, p)) * ref[size_t(nh) * hw + hx].real();
    }
    for (int ky = 1; ky < ny_ / 2; ++ky) {
        const int jy = ny_ - ky;
        const float zr1 = re[ky], zi1 = im[ky], zr2 = re[jy], zi2 = im[jy];
        const float x0r = 0.5f * (zr1 + zr2), x0i = 0.5f * (zi1 - zi2);
        const float xhr = 0.5f * (zi1 + zi2), xhi = 0.5f * (zr2 - zr1);
        const float inv0 = 1.0f / whitening(x0r, x0i, p);
        const float invh = 1.0f / whitening(xhr, xhi, p);
        const cf r0 = ref[size_t(ky) * hw], rh = ref[size_t(ky) * hw + hx];
        const float p0r = (x0r * inv0) * r0.real() - (x0i * inv0) * r0.imag();
        const float p0i = (x0r * inv0) * r0.imag() + (x0i * inv0) * r0.real();
        const float phr = (xhr * invh) * rh.real() - (xhi * invh) * rh.imag();
        const float phi = (xhr * invh) * rh.imag() + (xhi * invh) * rh.real();
        re[ky] = p0r - phi;
        im[ky] = p0i + phr;
        re[jy] = p0r + phi;
        im[jy] = -p0i + phr;
    }
    bitReverseRowsInPlace<1>(re, im, ay_.rev.data(), ny_, 1);
    stripStages<1>(re, im, ny_, 1, ay_.wr.data(), ay_.wi.data(), -1.f);
    for (int y = 0; y < ny_; ++y) out[size_t(y) * nx_] = re[y], out[size_t(y) * nx_ + 1] = im[y];

    // Only wrapped rows within the search window reach the peak finder. Keep
    // whole strips at both ends so their inverse butterflies are unchanged.
    const int radius = rowRadius < 0 ? ny_ : std::min(rowRadius, ny_);
    const int firstEnd = std::min(ny_, (radius / kLanes + 1) * kLanes);
    const int lastStart = (ny_ - radius) / kLanes * kLanes;
    const int omitted = std::max(0, lastStart - firstEnd);

    // Pass 2b: independent columns 1 .. hx - 1: forward col FFT -> whiten + ref mul -> inverse col FFT in L1 strip.
    auto whitenMulCols = [&](int k0, auto lanesTag, int lanes) {
        constexpr int Lconst = decltype(lanesTag)::value;
        const int nl = Lconst > 0 ? Lconst : lanes;
        if (p == 1.f) {
            for (int ky = 0; ky < ny_; ++ky) {
                float* __restrict ar = re + size_t(ky) * nl;
                float* __restrict ai = im + size_t(ky) * nl;
                const cf* __restrict rr = ref + size_t(ky) * hw + k0;
                for (int l = 0; l < nl; ++l) {
                    const float sr = ar[l], si = ai[l];
                    const float inv = 1.0f / (std::sqrt(sr * sr + si * si) + 1e-3f);
                    const float ur = sr * inv, ui = si * inv;
                    const float br = rr[l].real(), bi = rr[l].imag();
                    ar[l] = ur * br - ui * bi;
                    ai[l] = ur * bi + ui * br;
                }
            }
        } else if (p == 0.f) {
            constexpr float inv = 1.0f / (1.0f + 1e-3f);
            for (int ky = 0; ky < ny_; ++ky) {
                float* __restrict ar = re + size_t(ky) * nl;
                float* __restrict ai = im + size_t(ky) * nl;
                const cf* __restrict rr = ref + size_t(ky) * hw + k0;
                for (int l = 0; l < nl; ++l) {
                    const float ur = ar[l] * inv, ui = ai[l] * inv;
                    const float br = rr[l].real(), bi = rr[l].imag();
                    ar[l] = ur * br - ui * bi;
                    ai[l] = ur * bi + ui * br;
                }
            }
        } else if (p == 0.5f) {
            for (int ky = 0; ky < ny_; ++ky) {
                float* __restrict ar = re + size_t(ky) * nl;
                float* __restrict ai = im + size_t(ky) * nl;
                const cf* __restrict rr = ref + size_t(ky) * hw + k0;
                for (int l = 0; l < nl; ++l) {
                    const float sr = ar[l], si = ai[l];
                    const float inv = 1.0f / (std::sqrt(std::sqrt(sr * sr + si * si)) + 1e-3f);
                    const float ur = sr * inv, ui = si * inv;
                    const float br = rr[l].real(), bi = rr[l].imag();
                    ar[l] = ur * br - ui * bi;
                    ai[l] = ur * bi + ui * br;
                }
            }
        } else {
            for (int ky = 0; ky < ny_; ++ky) {
                float* __restrict ar = re + size_t(ky) * nl;
                float* __restrict ai = im + size_t(ky) * nl;
                const cf* __restrict rr = ref + size_t(ky) * hw + k0;
                for (int l = 0; l < nl; ++l) {
                    const float sr = ar[l], si = ai[l];
                    const float inv = 1.0f / (std::pow(std::sqrt(sr * sr + si * si), p) + 1e-3f);
                    const float ur = sr * inv, ui = si * inv;
                    const float br = rr[l].real(), bi = rr[l].imag();
                    ar[l] = ur * br - ui * bi;
                    ai[l] = ur * bi + ui * br;
                }
            }
        }
    };
    for (int k0 = 1; k0 < hx; k0 += kLanes) {
        const int L = std::min(kLanes, hx - k0);
#ifdef NEO2P_X86_64_SIMD
        if (tiles_ && L == 8)
            packCols8(out + 2 * k0, nx_, ny_, ay_.rev.data(), re, im);
        else
#endif
            for (int r = 0; r < ny_; ++r) {
                const float* s = out + size_t(ay_.rev[size_t(r)]) * nx_ + 2 * k0;
                for (int l = 0; l < L; ++l) re[size_t(r) * L + l] = s[2 * l], im[size_t(r) * L + l] = s[2 * l + 1];
            }
        if (L == kLanes) {
            stages8_(re, im, ny_, L, ay_.wr.data(), ay_.wi.data(), +1.f);
            whitenMulCols(k0, std::integral_constant<int, kLanes>{}, L);
            bitReverseRowsInPlace<kLanes>(re, im, ay_.rev.data(), ny_, L);
            stages8_(re, im, ny_, L, ay_.wr.data(), ay_.wi.data(), -1.f);
        } else {
            stripStages<0>(re, im, ny_, L, ay_.wr.data(), ay_.wi.data(), +1.f);
            whitenMulCols(k0, std::integral_constant<int, 0>{}, L);
            bitReverseRowsInPlace<0>(re, im, ay_.rev.data(), ny_, L);
            stripStages<0>(re, im, ny_, L, ay_.wr.data(), ay_.wi.data(), -1.f);
        }
        for (int j = 0; j < ny_ - omitted; ++j) {
            const int y = j < firstEnd ? j : j + omitted;
            float* t = out + size_t(y) * nx_ + 2 * k0;
            for (int l = 0; l < L; ++l) t[2 * l] = re[size_t(y) * L + l], t[2 * l + 1] = im[size_t(y) * L + l];
        }
    }

    // Pass 3: pack X_row_corr[y][0..hx] and run inverse row FFT -> real correlation map in out.
    const float scale = 1.0f / (float(nx_) * float(ny_));
    for (int j0 = 0; j0 < ny_ - omitted; j0 += kLanes) {
        const int y0 = j0 < firstEnd ? j0 : j0 + omitted;
        const int L = std::min(kLanes, ny_ - y0);
        for (int r = 0; r < hx; ++r) {
            const int k = axHalf_.rev[size_t(r)];
            float* __restrict dstRe = re + size_t(r) * L;
            float* __restrict dstIm = im + size_t(r) * L;
            if (k == 0) {
                for (int l = 0; l < L; ++l) {
                    const float* s = out + size_t(y0 + l) * nx_;
                    dstRe[l] = s[0] + s[1];
                    dstIm[l] = s[0] - s[1];
                }
            } else {
                const int j = hx - k;
                const float wr = ax_.wr[size_t(k)], wi = ax_.wi[size_t(k)];
                for (int l = 0; l < L; ++l) {
                    const float* s = out + size_t(y0 + l) * nx_;
                    const float xr1 = s[2 * k], xi1 = s[2 * k + 1];
                    const float xr2 = s[2 * j], xi2 = s[2 * j + 1];
                    const float Ar = xr1 + xr2, Ai = xi1 - xi2;
                    const float Dr = xr1 - xr2, Di = xi1 + xi2;
                    dstRe[l] = Ar + (Dr * wi - Di * wr);
                    dstIm[l] = Ai + (Dr * wr + Di * wi);
                }
            }
        }
        if (L == kLanes)
            stages8_(re, im, hx, L, axHalf_.wr.data(), axHalf_.wi.data(), -1.f);
        else stripStages<0>(re, im, hx, L, axHalf_.wr.data(), axHalf_.wi.data(), -1.f);
#ifdef NEO2P_X86_64_SIMD
        if (tiles_ && L == 8 && hx >= 8)
            unpackRows8(out + size_t(y0) * nx_, hx, &scale, re, im);
        else
#endif
            for (int l = 0; l < L; ++l) {
                float* __restrict dst = out + size_t(y0 + l) * nx_;
                for (int m = 0; m < hx; ++m) {
                    dst[2 * m] = re[size_t(m) * L + l] * scale;
                    dst[2 * m + 1] = im[size_t(m) * L + l] * scale;
                }
            }
    }
}

void Fft2::inverse(cf* data) {
#ifdef NEO2P_HAVE_MKL
    if (mkl_) {
        DftiComputeBackward(static_cast<DFTI_DESCRIPTOR_HANDLE>(mkl_), data);
        return;
    }
#endif
#ifdef NEO2P_HAVE_VDSP
    if (vdsp_) {
        vdspComplex(data, true);
        return;
    }
#endif
    plain(data, true);
}

// ------------------------------------------------------------------ one plane
void PlaneCorrector::reset(const Options& o) {
    opt_ = o;
    W_ = H_ = C_ = 0;
    ready_ = false;
    error_.clear();
    collect_.clear();
    refFrame_.reset();
    blocks_.clear();
}

void PlaneCorrector::regImage(const Frame& f, std::vector<float>& out) const {
    const size_t n = size_t(f.width) * f.height;
    out.resize(n);
    // Avoid per-frame heap allocation and extra zero-fill/subtract passes.
    int useBuf[16];
    int nUse = 0;
    std::vector<int> useExtra;
    auto push = [&](int c) {
        if (nUse < 16) useBuf[nUse++] = c;
        else useExtra.push_back(c);
    };
    for (int c : opt_.channels)
        if (c >= 0 && c < f.channels) push(c);
    if (nUse == 0 && opt_.channel >= 0 && opt_.channel < f.channels) push(opt_.channel);
    if (nUse == 0)
        for (int c = 0; c < f.channels; ++c) push(c);
    const int totalUse = nUse + int(useExtra.size());
    if (totalUse == 0) {
        std::fill(out.begin(), out.end(), 0.f);
        return;
    }
    const float zero = float(opt_.adZero * double(totalUse));
    float* __restrict dst = out.data();
    if (totalUse == 1) {
        const int16_t* __restrict p0 = f.channel(useBuf[0]);
#ifdef NEO2P_X86_AVX2_ROWS
        if (applyShiftsSimd()) {
            regImage1Avx2(p0, dst, n, zero);
            return;
        }
#endif
        for (size_t i = 0; i < n; ++i) dst[i] = float(p0[i]) - zero;
        return;
    }
    if (totalUse == 2) {
        const int16_t* __restrict p0 = f.channel(useBuf[0]);
        const int16_t* __restrict p1 = f.channel(useBuf[1]);
#ifdef NEO2P_X86_AVX2_ROWS
        if (applyShiftsSimd()) {
            regImage2Avx2(p0, p1, dst, n, zero);
            return;
        }
#endif
        for (size_t i = 0; i < n; ++i) dst[i] = float(int(p0[i]) + int(p1[i])) - zero;
        return;
    }
    {
        const int16_t* __restrict p0 = f.channel(useBuf[0]);
        for (size_t i = 0; i < n; ++i) dst[i] = float(p0[i]) - zero;
    }
    for (int k = 1; k < nUse; ++k) {
        const int16_t* __restrict p = f.channel(useBuf[k]);
        for (size_t i = 0; i < n; ++i) dst[i] += float(p[i]);
    }
    for (int c : useExtra) {
        const int16_t* __restrict p = f.channel(c);
        for (size_t i = 0; i < n; ++i) dst[i] += float(p[i]);
    }
}

PlaneCorrector::Spectrum PlaneCorrector::spectrum(const std::vector<float>& ref, int x0, int y0, int w, int h, bool block) const {
    Spectrum s;
    s.x0 = x0, s.y0 = y0, s.w = w, s.h = h;
    const int hw = w / 2 + 1;  // the half spectrum's width (2026-11-26: real transforms)
    std::vector<float> image(size_t(w) * h);
    double mean = 0;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) mean += ref[size_t(y0 + y) * W_ + x0 + x];
    mean /= double(w) * h;
    if (opt_.suite2p) {
        // The frame's fade (applied in correlationMap): the frame's edges, and for a block its own edges too
        // (suite2p: slope twice the reference's smoothing); the reference itself is taken as it is.
        s.tx = sigmoidTaper(w, block ? 2 * opt_.smoothSigma : kSuite2pTaper);
        s.ty = sigmoidTaper(h, block ? 2 * opt_.smoothSigma : kSuite2pTaper);
        if (block) {
            const std::vector<float> gx = sigmoidTaper(W_, kSuite2pTaper), gy = sigmoidTaper(H_, kSuite2pTaper);
            for (int x = 0; x < w; ++x) s.tx[size_t(x)] *= gx[size_t(x0 + x)];
            for (int y = 0; y < h; ++y) s.ty[size_t(y)] *= gy[size_t(y0 + y)];
        }
        s.refMean = float(mean);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) image[size_t(y) * w + x] = ref[size_t(y0 + y) * W_ + x0 + x];
    } else {
        s.tx = taper(w);
        s.ty = taper(h);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                image[size_t(y) * w + x] = float((ref[size_t(y0 + y) * W_ + x0 + x] - mean) * s.tx[size_t(x)] * s.ty[size_t(y)]);
    }
    s.conj.resize(size_t(hw) * h);
    fftFor(w, h).forwardReal(image.data(), s.conj.data());
    const double g = 2 * kPi * kPi * opt_.smoothSigma * opt_.smoothSigma;
#if defined(NEO2P_HAVE_MKL) || defined(NEO2P_HAVE_VDSP)
    // Preserve the backend's registration rounding: factoring the Gaussian changes corrected int16 pixels.
    for (int y = 0; y < h; ++y) {
        const double fy = double(y <= h / 2 ? y : y - h) / h;
        for (int x = 0; x < hw; ++x) {
            const double fx = double(x) / w;  // (x <= w / 2 in the half)
            cf& v = s.conj[size_t(y) * hw + x];
            const float scale = float(std::exp(-g * (fx * fx + fy * fy))) / whitening(v.real(), v.imag(), float(opt_.whiten));
            v = cf(v.real() * scale, -v.imag() * scale);
        }
    }
#else
    std::vector<double> expX(static_cast<size_t>(hw));
    for (int x = 0; x < hw; ++x) {
        const double fx = double(x) / w;
        expX[size_t(x)] = std::exp(-g * fx * fx);
    }
    for (int y = 0; y < h; ++y) {
        const double fy = double(y <= h / 2 ? y : y - h) / h;
        const double ey = std::exp(-g * fy * fy);
        for (int x = 0; x < hw; ++x) {
            cf& v = s.conj[size_t(y) * hw + x];
            const float scale = float(ey * expX[size_t(x)]) / whitening(v.real(), v.imag(), float(opt_.whiten));
            v = cf(v.real() * scale, -v.imag() * scale);
        }
    }
#endif
#ifdef NEO2P_HAVE_VDSP
    if (fftFor(w, h).hasVdsp()) {
        const float invN = 1.0f / (float(w) * float(h));
        s.vdspRe.resize(size_t(hw) * h);
        s.vdspIm.resize(size_t(hw) * h);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < hw; ++x) {
                const cf v = s.conj[size_t(y) * hw + x];
                s.vdspRe[size_t(x) * h + y] = v.real() * invN;
                s.vdspIm[size_t(x) * h + y] = v.imag() * invN;
            }
    }
#endif
    return s;
}

template <class T>
void PlaneCorrector::correlationMapT(const T* imgData, const Spectrum& s, int ox, int oy, int rowRadius, std::vector<float>& map) const {
    const int w = s.w, h = s.h;
    Fft2& fft = fftFor(w, h);
    map.resize(size_t(w) * h);
    const int x0 = s.x0 + ox, y0 = s.y0 + oy;
    const bool insideX = x0 >= 0 && x0 + w <= W_;
    const int leftPad = std::clamp(-x0, 0, w);
    const int rightStart = std::clamp(W_ - x0, leftPad, w);
    const int midLen = rightStart - leftPad;
    const int rightPad = w - rightStart;
    const float* tx = s.tx.data();
    const float* ty = s.ty.data();
#ifdef NEO2P_HAVE_VDSP
    if (fft.hasVdsp() && !s.vdspRe.empty()) {
        // Write tapered even/odd columns directly into vDSP's split-complex scratch planes,
        // skipping the intermediate real buffer and vDSP_ctoz copy.
        const int hx = w / 2;
        float *re = nullptr, *im = nullptr;
        fft.vdspInputPlanes(re, im);
        if (opt_.suite2p) {
            // Single pass (suite2p fades toward s.refMean and does not use block mean).
            const float rm = s.refMean, lo = clipLo_, hi = clipHi_;
            for (int y = 0; y < h; ++y) {
                const T* src = imgData + size_t(std::clamp(y0 + y, 0, H_ - 1)) * W_;
                float* __restrict dstRe = re + size_t(y) * hx;
                float* __restrict dstIm = im + size_t(y) * hx;
                const float tyy = ty[y];
                if (insideX) {
                    const T* row = src + x0;
                    for (int k = 0; k < hx; ++k) {
                        const float v0 = std::clamp(float(row[2 * k]), lo, hi);
                        const float v1 = std::clamp(float(row[2 * k + 1]), lo, hi);
                        const float k0 = tx[2 * k] * tyy, k1 = tx[2 * k + 1] * tyy;
                        dstRe[k] = v0 * k0 + rm * (1.f - k0);
                        dstIm[k] = v1 * k1 + rm * (1.f - k1);
                    }
                } else {
                    for (int k = 0; k < hx; ++k) {
                        const float v0 = std::clamp(float(src[std::clamp(x0 + 2 * k, 0, W_ - 1)]), lo, hi);
                        const float v1 = std::clamp(float(src[std::clamp(x0 + 2 * k + 1, 0, W_ - 1)]), lo, hi);
                        const float k0 = tx[2 * k] * tyy, k1 = tx[2 * k + 1] * tyy;
                        dstRe[k] = v0 * k0 + rm * (1.f - k0);
                        dstIm[k] = v1 * k1 + rm * (1.f - k1);
                    }
                }
            }
        } else {
            // Pass 1: mean directly from img (read-only reduction, no buffer write).
            auto rowSum = [&](const T* src) {
                double r = 0;
                if (midLen > 0) {
                    const T* mid = src + x0 + leftPad;
                    if constexpr (std::is_same_v<T, float>) {
                        float rs = 0.f;
                        vDSP_sve(mid, 1, &rs, vDSP_Length(midLen));
                        r = double(rs);
                    } else {
                        for (int x = 0; x < midLen; ++x) r += float(mid[x]);
                    }
                }
                return r + double(leftPad) * float(src[0]) + double(rightPad) * float(src[W_ - 1]);
            };
            const int topPad = std::clamp(-y0, 0, h);
            const int botStart = std::clamp(H_ - y0, topPad, h);
            const int botPad = h - botStart;
            double sum = 0;
            if (topPad > 0) sum += double(topPad) * rowSum(imgData);
            for (int y = topPad; y < botStart; ++y) sum += rowSum(imgData + size_t(y0 + y) * W_);
            if (botPad > 0) sum += double(botPad) * rowSum(imgData + size_t(H_ - 1) * W_);
            const float mean = float(sum / (double(w) * h));
            // Pass 2: subtract mean + taper directly into split-complex even/odd planes.
            for (int y = 0; y < h; ++y) {
                const T* src = imgData + size_t(std::clamp(y0 + y, 0, H_ - 1)) * W_;
                float* __restrict dstRe = re + size_t(y) * hx;
                float* __restrict dstIm = im + size_t(y) * hx;
                const float tyy = ty[y];
                if (insideX) {
                    const T* row = src + x0;
                    for (int k = 0; k < hx; ++k) {
                        dstRe[k] = (float(row[2 * k]) - mean) * (tx[2 * k] * tyy);
                        dstIm[k] = (float(row[2 * k + 1]) - mean) * (tx[2 * k + 1] * tyy);
                    }
                } else {
                    for (int k = 0; k < hx; ++k) {
                        const float v0 = float(src[std::clamp(x0 + 2 * k, 0, W_ - 1)]);
                        const float v1 = float(src[std::clamp(x0 + 2 * k + 1, 0, W_ - 1)]);
                        dstRe[k] = (v0 - mean) * (tx[2 * k] * tyy);
                        dstIm[k] = (v1 - mean) * (tx[2 * k + 1] * tyy);
                    }
                }
            }
        }
        fft.correlateVdspLoaded(s.vdspRe.data(), s.vdspIm.data(), float(opt_.whiten), map.data());
        return;
    }
#endif
    // Reuse the output as tapered input. Both transforms consume it before writing inverse results.
    NEO2P_THREAD_LOCAL(std::vector<cf>, spec);    // its half spectrum
    float* input = map.data();
    int pitch = w;
#ifdef NEO2P_HAVE_MKL
    // Reference refinement consumes only the wrapped peak window. Keep the
    // spectrum and the padded real image in the same buffer for both FFTs.
    const bool inPlace = std::is_same_v<T, int16_t> && opt_.suite2p && w >= 512 && h >= 512 && fft.prepareRealInPlace();
    if (inPlace) {
        spec.resize(s.conj.size());
        input = reinterpret_cast<float*>(spec.data());
        pitch = 2 * fft.halfWidth();
    }
#endif
    if (opt_.suite2p) {
        const float rm = s.refMean, lo = clipLo_, hi = clipHi_;
        for (int y = 0; y < h; ++y) {
            const T* src = imgData + size_t(std::clamp(y0 + y, 0, H_ - 1)) * W_;
            float* __restrict dst = input + size_t(y) * pitch;
            const float tyy = ty[y];
            if (leftPad > 0) {
                const float v0 = std::clamp(float(src[0]), lo, hi);
                for (int x = 0; x < leftPad; ++x) {
                    const float k = tx[x] * tyy;
                    dst[x] = v0 * k + rm * (1.f - k);
                }
            }
            if (midLen > 0) {
                const T* __restrict row = src + x0 + leftPad;
                const float* __restrict txMid = tx + leftPad;
                float* __restrict dstMid = dst + leftPad;
                for (int x = 0; x < midLen; ++x) {
                    const float v = std::clamp(float(row[x]), lo, hi);
                    const float k = txMid[x] * tyy;
                    dstMid[x] = v * k + rm * (1.f - k);
                }
            }
            if (rightPad > 0) {
                const float vL = std::clamp(float(src[W_ - 1]), lo, hi);
                for (int x = rightStart; x < w; ++x) {
                    const float k = tx[x] * tyy;
                    dst[x] = vL * k + rm * (1.f - k);
                }
            }
        }
    } else {
        auto rowSum = [&](const T* src) {
            double r = 0;
            if (midLen > 0) {
                const T* __restrict mid = src + x0 + leftPad;
                for (int x = 0; x < midLen; ++x) r += float(mid[x]);
            }
            return r + double(leftPad) * float(src[0]) + double(rightPad) * float(src[W_ - 1]);
        };
        const int topPad = std::clamp(-y0, 0, h);
        const int botStart = std::clamp(H_ - y0, topPad, h);
        const int botPad = h - botStart;
        double mean = 0;
        if (topPad > 0) mean += double(topPad) * rowSum(imgData);
        for (int y = topPad; y < botStart; ++y) mean += rowSum(imgData + size_t(y0 + y) * W_);
        if (botPad > 0) mean += double(botPad) * rowSum(imgData + size_t(H_ - 1) * W_);
        const float m = float(mean / (double(w) * h));
        for (int y = 0; y < h; ++y) {
            const T* src = imgData + size_t(std::clamp(y0 + y, 0, H_ - 1)) * W_;
            float* __restrict dst = input + size_t(y) * pitch;
            const float tyy = ty[y];
            if (leftPad > 0) {
                const float vm = (float(src[0]) - m) * tyy;
                for (int x = 0; x < leftPad; ++x) dst[x] = vm * tx[x];
            }
            if (midLen > 0) {
                const T* __restrict row = src + x0 + leftPad;
                const float* __restrict txMid = tx + leftPad;
                float* __restrict dstMid = dst + leftPad;
                for (int x = 0; x < midLen; ++x) dstMid[x] = (float(row[x]) - m) * (txMid[x] * tyy);
            }
            if (rightPad > 0) {
                const float vm = (float(src[W_ - 1]) - m) * tyy;
                for (int x = rightStart; x < w; ++x) dst[x] = vm * tx[x];
            }
        }
    }
    const float p = float(opt_.whiten);
    if (fft.hasOwnReal()) {
        fft.correlateOwnReal(map.data(), s.conj.data(), p, map.data(), rowRadius);
        return;
    }
#ifdef NEO2P_HAVE_MKL
    if (inPlace) fft.forwardRealInPlace(spec.data());
    else
#endif
    {
        spec.resize(s.conj.size());
        fft.forwardReal(input, spec.data());
    }
    cf* sp = spec.data();
    const cf* ref = s.conj.data();
    const size_t nspec = spec.size();
    // Explicit sqrt(re^2 + im^2) and component-wise complex multiply avoid hypotf / __mulsc3 calls and allow SIMD.
    if (p == 1.f) {
        for (size_t i = 0; i < nspec; ++i) {
            const float sr = sp[i].real(), si = sp[i].imag();
            const float inv = 1.0f / (std::sqrt(sr * sr + si * si) + 1e-3f);
            const float ar = sr * inv, ai = si * inv;
            const float br = ref[i].real(), bi = ref[i].imag();
            sp[i] = cf(ar * br - ai * bi, ar * bi + ai * br);
        }
    } else if (p == 0.f) {
        constexpr float inv = 1.0f / (1.0f + 1e-3f);
        for (size_t i = 0; i < nspec; ++i) {
            const float ar = sp[i].real() * inv, ai = sp[i].imag() * inv;
            const float br = ref[i].real(), bi = ref[i].imag();
            sp[i] = cf(ar * br - ai * bi, ar * bi + ai * br);
        }
    } else if (p == 0.5f) {
        for (size_t i = 0; i < nspec; ++i) {
            const float sr = sp[i].real(), si = sp[i].imag();
            const float inv = 1.0f / (std::sqrt(std::sqrt(sr * sr + si * si)) + 1e-3f);
            const float ar = sr * inv, ai = si * inv;
            const float br = ref[i].real(), bi = ref[i].imag();
            sp[i] = cf(ar * br - ai * bi, ar * bi + ai * br);
        }
    } else {
        for (size_t i = 0; i < nspec; ++i) {
            const float sr = sp[i].real(), si = sp[i].imag();
            const float inv = 1.0f / (std::pow(std::sqrt(sr * sr + si * si), p) + 1e-3f);
            const float ar = sr * inv, ai = si * inv;
            const float br = ref[i].real(), bi = ref[i].imag();
            sp[i] = cf(ar * br - ai * bi, ar * bi + ai * br);
        }
    }
#ifdef NEO2P_HAVE_MKL
    if (inPlace) {
        fft.inverseRealInPlace(spec.data());
        const int top = std::min(h, rowRadius + 1), bottom = std::max(top, h - rowRadius);
        for (int y = 0; y < top; ++y) std::copy_n(input + size_t(y) * pitch, w, map.data() + size_t(y) * w);
        for (int y = bottom; y < h; ++y) std::copy_n(input + size_t(y) * pitch, w, map.data() + size_t(y) * w);
        return;
    }
#endif
    fft.inverseReal(spec.data(), map.data());
}

template <class T>
bool PlaneCorrector::correlateT(const T* imgData, const Spectrum& s, int ox, int oy, int maxShift, double t[2],
                                double& peak, double* snrOut, double* ratioOut, int* ip, bool wideRest) const {
    const int w = s.w, h = s.h;
    NEO2P_THREAD_LOCAL(std::vector<float>, buf);
    const int m = std::max(1, std::min(maxShift, std::min(w, h) / 2 - 2));
    const int e = std::max(2, int(std::lround(2 * opt_.smoothSigma)));
    const int n = wideRest ? std::max(m, std::min(std::max(e + 8, Options().maxRigid), std::min(w, h) / 2 - 2)) : m;
    correlationMapT(imgData, s, ox, oy, std::max(n, m + 1), buf);
    const float* bData = buf.data();
    const bool simpleWrap = (w >= 2 * n + 1) && (h >= 2 * n + 1) && (m + 1 < w) && (m + 1 < h);
    auto wrapX = [&](int dx) { return dx < 0 ? dx + w : dx; };
    auto wrapY = [&](int dy) { return dy < 0 ? dy + h : dy; };
    auto atMod = [&](int dx, int dy) { return bData[size_t((dy + h) % h) * w + size_t((dx + w) % w)]; };
    auto atSimple = [&](int dx, int dy) { return bData[size_t(wrapY(dy)) * w + size_t(wrapX(dx))]; };

    int px = 0, py = 0;
    float best = -1e30f;
    if (simpleWrap) {
        for (int dy = -m; dy <= m; ++dy) {
            const float* row = bData + size_t(wrapY(dy)) * w;
            for (int dx = -m; dx < 0; ++dx)
                if (row[w + dx] > best) best = row[w + dx], px = dx, py = dy;
            for (int dx = 0; dx <= m; ++dx)
                if (row[dx] > best) best = row[dx], px = dx, py = dy;
        }
    } else {
        for (int dy = -m; dy <= m; ++dy)
            for (int dx = -m; dx <= m; ++dx)
                if (atMod(dx, dy) > best) best = atMod(dx, dy), px = dx, py = dy;
    }

    if (snrOut) {
        double sum = 0, sum2 = 0;
        long cnt = 0;
        if (simpleWrap) {
            auto addSeg = [&](const float* seg, int len) {
                for (int i = 0; i < len; ++i) {
                    const double v = seg[i];
                    sum += v, sum2 += v * v;
                }
                cnt += len;
            };
            for (int dy = -n; dy <= n; ++dy) {
                const float* row = bData + size_t(wrapY(dy)) * w;
                if (std::abs(dy - py) > e) {
                    addSeg(row + w - n, n);
                    addSeg(row, n + 1);
                } else {
                    const int exLo = px - e, exHi = px + e;
                    if (exLo > -n) addSeg(row + w - n, std::min(0, exLo) + n);
                    if (exHi < -1) {
                        const int a = std::max(-n, exHi + 1);
                        addSeg(row + w + a, -a);
                    }
                    if (exLo > 0) addSeg(row, std::min(n + 1, exLo));
                    if (exHi < n) {
                        const int a = std::max(0, exHi + 1);
                        addSeg(row + a, n - a + 1);
                    }
                }
            }
        } else {
            for (int dy = -n; dy <= n; ++dy)
                for (int dx = -n; dx <= n; ++dx)
                    if (std::abs(dx - px) > e || std::abs(dy - py) > e) {
                        const double v = atMod(dx, dy);
                        sum += v, sum2 += v * v, ++cnt;
                    }
        }
        const double mu = cnt ? sum / cnt : 0, sd = cnt ? std::sqrt(std::max(1e-20, sum2 / cnt - mu * mu)) : 1;
        *snrOut = (best - mu) / sd;
    }
    auto sub = [](double l, double c, double r) {
        const double d = l - 2 * c + r;
        return d < 0 ? std::clamp(0.5 * (l - r) / d, -0.5, 0.5) : 0.0;
    };
    if (simpleWrap) {
        t[0] = px + sub(atSimple(px - 1, py), best, atSimple(px + 1, py));
        t[1] = py + sub(atSimple(px, py - 1), best, atSimple(px, py + 1));
    } else {
        t[0] = px + sub(atMod(px - 1, py), best, atMod(px + 1, py));
        t[1] = py + sub(atMod(px, py - 1), best, atMod(px, py + 1));
    }
    if (ip) ip[0] = px, ip[1] = py;
    peak = best;
    if (ratioOut) {
        double other = -1e30;
        if (simpleWrap) {
            auto maxSeg = [&](const float* seg, int len) {
                for (int i = 0; i < len; ++i) other = std::max(other, double(seg[i]));
            };
            for (int dy = -m; dy <= m; ++dy) {
                const float* row = bData + size_t(wrapY(dy)) * w;
                if (std::abs(dy - py) > 2) {
                    maxSeg(row + w - m, m);
                    maxSeg(row, m + 1);
                } else {
                    const int exLo = px - 2, exHi = px + 2;
                    if (exLo > -m) maxSeg(row + w - m, std::min(0, exLo) + m);
                    if (exHi < -1) {
                        const int a = std::max(-m, exHi + 1);
                        maxSeg(row + w + a, -a);
                    }
                    if (exLo > 0) maxSeg(row, std::min(m + 1, exLo));
                    if (exHi < m) {
                        const int a = std::max(0, exHi + 1);
                        maxSeg(row + a, m - a + 1);
                    }
                }
            }
        } else {
            for (int dy = -m; dy <= m; ++dy)
                for (int dx = -m; dx <= m; ++dx)
                    if (std::abs(dx - px) > 2 || std::abs(dy - py) > 2) other = std::max(other, double(atMod(dx, dy)));
        }
        *ratioOut = other > 1e-9 ? best / other : 99.0;
    }
    return std::abs(px) < m && std::abs(py) < m;
}

bool PlaneCorrector::correlate(const std::vector<float>& img, const Spectrum& s, int ox, int oy, int maxShift, double t[2],
                               double& peak, double& snr, double& ratio, int* ip, bool wideRest) const {
    return correlateT(img.data(), s, ox, oy, maxShift, t, peak, &snr, &ratio, ip, wideRest);
}

double PlaneCorrector::rigidShift(const std::vector<float>& img, double d[2], double& peak, bool forReference) const {
    double snr = 0;
    // suite2p: within 10 % of the frame's smaller side (registration.maxregshift 0.1). The first frames aligned into
    // the reference (buildReference): within +-40 at least (2026-11-09: a smaller range chosen for the
    // measurement turned frames moved within it down there, left them unaligned in the reference, and then they
    // were not corrected; the earlier version aligned them within +-40 always).
    const int maxShift = opt_.suite2p ? int(std::lround(0.1 * std::min(W_, H_)))
                         : forReference ? std::max(opt_.maxRigid, Options().maxRigid)
                                        : opt_.maxRigid;
    correlateT(img.data(), rigid_, 0, 0, maxShift, d, peak, &snr, nullptr, nullptr, !opt_.suite2p);  // suite2p's: as before
    return snr;
}

void PlaneCorrector::prepare(const std::vector<float>& ref0, bool clip) {
    const std::vector<float>* use = &ref0;
    std::vector<float> clipped;
    clipLo_ = -1e30f, clipHi_ = 1e30f;
    if (opt_.suite2p && clip) {
        // suite2p's norm_frames: the reference and every frame clipped to the reference's 1st .. 99th
        // percentiles (numpy's linear interpolation, then cut to whole values as its int16 cast does).
        std::vector<float> v(ref0);
        const size_t nv = v.size();
        auto pctRange = [&](size_t lo, double q) {
            const double at = q * double(nv - 1);
            const size_t i = size_t(at);
            const double f = at - double(i);
            std::nth_element(v.begin() + std::ptrdiff_t(lo), v.begin() + std::ptrdiff_t(i), v.end());
            const float vi = v[i];
            float vn = vi;
            if (i + 1 < nv && f > 0.0) vn = *std::min_element(v.begin() + std::ptrdiff_t(i + 1), v.end());
            return float(std::trunc(vi + f * (vn - vi)));
        };
        const size_t i01 = size_t(0.01 * double(nv - 1));
        clipLo_ = pctRange(0, 0.01);
        clipHi_ = pctRange(i01, 0.99);
        clipped = ref0;
        for (float& x : clipped) x = std::clamp(x, clipLo_, clipHi_);
        use = &clipped;
    }
    const std::vector<float>& ref = *use;
    // The rigid part: the middle (power-of-two sides; at most 512 x 512, suite2p: as large as the frame allows).
    const int cw = pow2Floor(opt_.suite2p ? W_ : std::min(W_, 512)), ch = pow2Floor(opt_.suite2p ? H_ : std::min(H_, 512));
    rigid_ = spectrum(ref, (W_ - cw) / 2, (H_ - ch) / 2, cw, ch);
    blocks_.clear();
    bx_ = by_ = 0;
    if (!opt_.nonrigid) return;
    BlockGrid g = blockGrid(W_, H_, opt_.block, opt_.blockH);
    if (opt_.suite2p) {  // suite2p's block starts are cut down to whole pixels (np.linspace(...).astype(int))
        auto starts = [&](int L, int B, std::vector<int>& pos, std::vector<float>& centre) {
            const int n = int(pos.size());
            for (int i = 0; n > 1 && i < n; ++i) {
                pos[size_t(i)] = int(double(i) * (L - B) / (n - 1));
                centre[size_t(i)] = float(pos[size_t(i)] + B / 2.0 - 0.5);
            }
        };
        starts(W_, g.block, g.px, g.cx);
        starts(H_, g.blockH, g.py, g.cy);
    }
    Bw_ = g.block, Bh_ = g.blockH, cx_ = g.cx, cy_ = g.cy;
    bx_ = int(g.px.size()), by_ = int(g.py.size());
    blocks_.resize(size_t(bx_) * by_);
    pool_->run(bx_ * by_, [&](int i) { blocks_[size_t(i)] = spectrum(ref, g.px[size_t(i % bx_)], g.py[size_t(i / bx_)], Bw_, Bh_, true); });
    if (poolNx_ == bx_ && poolNy_ == by_) return;  // the same grid (a Z stack's steps): the same weights
    poolNx_ = bx_, poolNy_ = by_;
    auto pools=blockPoolingSparse(bx_,by_);
    pool1Off_=std::move(pools[0].offsets);pool1Idx_=std::move(pools[0].indices);pool1Val_=std::move(pools[0].weights);
    pool2Off_=std::move(pools[1].offsets);pool2Idx_=std::move(pools[1].indices);pool2Val_=std::move(pools[1].weights);
}

void blockShape(int block, double umX, double umY, int& bw, int& bh) {
    bw = bh = block;
    if (!(umX > 0) || !(umY > 0)) return;
    const int k = int(std::lround(std::log2(umY / umX)));  // y's pixels 2^k times x's
    int& side = k > 0 ? bh : bw;
    side = std::max(std::min(16, block), block >> std::min(std::abs(k), 16));
}

BlockGrid blockGrid(int W, int H, int block, int blockH) {
    BlockGrid g;
    if (W <= 0 || H <= 0) return g;
    if (blockH > 0) {
        g.block = std::min(pow2Floor(std::max(16, block)), pow2Floor(W));
        g.blockH = std::min(pow2Floor(std::max(16, blockH)), pow2Floor(H));
    } else {
        g.block = g.blockH = std::min({pow2Floor(std::max(16, block)), pow2Floor(W), pow2Floor(H)});
    }
    auto grid = [&](int L, int B, std::vector<int>& pos, std::vector<float>& centre) {
        const int n = L == B ? 1 : std::max(2, int(std::ceil(1.5 * L / B)));
        pos.resize(size_t(n));
        centre.resize(size_t(n));
        for (int i = 0; i < n; ++i) {
            pos[size_t(i)] = n == 1 ? (L - B) / 2 : int(std::lround(double(i) * (L - B) / (n - 1)));
            centre[size_t(i)] = float(pos[size_t(i)] + B / 2.0 - 0.5);
        }
    };
    grid(W, g.block, g.px, g.cx);
    grid(H, g.blockH, g.py, g.cy);
    return g;
}

void PlaneCorrector::buildReference() {
    const size_t n = size_t(W_) * H_;
    std::vector<std::vector<float>> imgs(collect_.size());
    std::vector<float> ref(n, 0.f);
    for (size_t k = 0; k < collect_.size(); ++k) {
        regImage(*collect_[k], imgs[k]);
        for (size_t i = 0; i < n; ++i) ref[i] += imgs[k][i];
    }
    for (float& v : ref) v /= float(collect_.size());
    // Aligned to the mean, rigidly, and averaged again (twice): every channel, so it can be shown.
    const bool nonrigid = opt_.nonrigid;
    opt_.nonrigid = false;
    Frame acc, shifted;
    std::vector<double> sum;
    for (int it = 0; it < 2; ++it) {
        prepare(ref);
        sum.assign(n * size_t(C_), 0.0);
        for (size_t k = 0; k < collect_.size(); ++k) {
            Result r;
            if (rigidShift(imgs[k], r.rigid, r.rigidPeak, true) < opt_.minZRigid) r.rigid[0] = r.rigid[1] = 0;
            apply(*collect_[k], r, shifted);
            for (size_t i = 0; i < n * size_t(C_); ++i) sum[i] += shifted.pixels[i];
        }
        acc.width = W_, acc.height = H_, acc.channels = C_;
        acc.pixels.resize(n * size_t(C_));
        for (size_t i = 0; i < sum.size(); ++i)
            acc.pixels[i] = int16_t(std::clamp(std::lround(sum[i] / double(collect_.size())), -32768L, 32767L));
        regImage(acc, ref);
    }
    opt_.nonrigid = nonrigid;
    prepare(ref);
    auto f = std::make_shared<Frame>(acc);
    const Frame& last = *collect_.back();
    f->index = last.index, f->volume = last.volume, f->volumePlane = last.volumePlane, f->path = last.path, f->beam = last.beam;
    refFrame_ = f;
    collect_.clear();
    ready_ = true;
}

bool PlaneCorrector::buildReferenceNow() {
    if (!ready_ && !collect_.empty()) buildReference();
    return ready_;
}

void PlaneCorrector::setReference(const Frame& ref) {
    W_ = ref.width, H_ = ref.height, C_ = ref.channels;
    collect_.clear();
    std::vector<float> img;
    regImage(ref, img);
    prepare(img);
    refFrame_ = std::make_shared<Frame>(ref);
    ready_ = true;
}

bool PlaneCorrector::process(const FramePtr& f, Frame& out, Result& r) { return run(f, &out, r); }
bool PlaneCorrector::measure(const FramePtr& f, Result& r) { return run(f, nullptr, r); }

bool PlaneCorrector::measureShared(const Frame& f, Result& r, ThreadPool& pool) const {
    r.ok = false;
    r.rigid[0] = r.rigid[1] = 0;
    r.rigidPeak = 0;
    r.rigidZ = 0;
    r.trusted = false;
    r.bx = r.by = r.block = r.blockH = 0;
    r.dx.clear();
    r.dy.clear();
    r.good.clear();
    r.z.clear();
    r.goodBlocks = 0;
    r.maxNonrigid = 0;
    r.ms = 0;
    if (!ready_ || f.width != W_ || f.height != H_ || f.channels != C_) return false;
    const auto t0 = std::chrono::steady_clock::now();
    NEO2P_THREAD_LOCAL(std::vector<float>, img);
    regImage(f, img);
    r.rigidZ = rigidShift(img, r.rigid, r.rigidPeak);
    r.trusted = r.rigidZ >= opt_.minZRigid;
    if (!r.trusted) r.rigid[0] = r.rigid[1] = 0;
    if (r.trusted && opt_.nonrigid && !blocks_.empty()) measureBlocks(img, pool, int(std::lround(r.rigid[0])), int(std::lround(r.rigid[1])), r);
    r.ok = true;
    r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool PlaneCorrector::measureSharedFloat(const std::vector<float>& img, Result& r, ThreadPool& pool) const {
    r = Result{};
    if (!ready_ || img.size() != size_t(W_) * H_) return false;
    r.rigidZ = rigidShift(img, r.rigid, r.rigidPeak);
    r.trusted = r.rigidZ >= opt_.minZRigid;
    if (!r.trusted) r.rigid[0] = r.rigid[1] = 0;
    if (r.trusted && opt_.nonrigid && !blocks_.empty()) measureBlocks(img, pool, int(std::lround(r.rigid[0])), int(std::lround(r.rigid[1])), r);
    r.ok = true;
    return true;
}

bool PlaneCorrector::run(const FramePtr& f, Frame* out, Result& r) {
    r = Result{};
    if (!f) return false;
    if (W_ == 0) W_ = f->width, H_ = f->height, C_ = f->channels;
    if (f->width != W_ || f->height != H_ || f->channels != C_) {
        error_ = "frame size changed";
        return false;
    }
    if (!ready_) {
        collect_.push_back(f);
        if (int(collect_.size()) >= std::max(1, opt_.refFrames)) buildReference();
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    regImage(*f, img_);
    r.rigidZ = rigidShift(img_, r.rigid, r.rigidPeak);
    r.trusted = r.rigidZ >= opt_.minZRigid;
    if (!r.trusted) r.rigid[0] = r.rigid[1] = 0;  // no clear peak: left as it is
    if (r.trusted && opt_.nonrigid && !blocks_.empty()) measureBlocks(img_, *pool_, int(std::lround(r.rigid[0])), int(std::lround(r.rigid[1])), r);
    if (out) apply(*f, r, *out);
    r.ok = true;
    r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

void PlaneCorrector::measureBlocks(const std::vector<float>& img, ThreadPool& pool, int ox, int oy, Result& r) const {
    const int nb = bx_ * by_;
    r.bx = bx_, r.by = by_, r.block = Bw_, r.blockH = Bh_;
    if (r.cx.size() != cx_.size() || !std::equal(r.cx.begin(), r.cx.end(), cx_.begin())) r.cx = cx_;
    if (r.cy.size() != cy_.size() || !std::equal(r.cy.begin(), r.cy.end(), cy_.begin())) r.cy = cy_;
    r.dx.assign(size_t(nb), 0.f);
    r.dy.assign(size_t(nb), 0.f);
    r.good.assign(size_t(nb), 0);
    r.z.assign(size_t(nb), 0.f);
    // Each block's correlations at shifts within +-L (the search +-lcorr and 3 more around it), row-major.
    // (within the half of a block's shorter side)
    const int lcorr = std::max(1, std::min(opt_.suite2p ? kSuite2pMaxBlock : opt_.maxBlock, std::min(Bw_, Bh_) / 2 - (opt_.suite2p ? kLpad : 2)));
    const int L = lcorr + kLpad, side = 2 * L + 1, cells = side * side;
    NEO2P_THREAD_LOCAL(std::vector<float>, cc);
    cc.resize(size_t(nb) * size_t(cells));
    float* ccP = cc.data();
    pool.run(nb, [&](int i) {
        NEO2P_THREAD_LOCAL(std::vector<float>, buf);
        const Spectrum& s = blocks_[size_t(i)];
        correlationMapT(img.data(), s, ox, oy, L, buf);
        float* w = ccP + size_t(i) * size_t(cells);
        const float* b = buf.data();
        if (L < s.w && L < s.h) {
            for (int dy = -L; dy <= L; ++dy) {
                const float* srcRow = b + size_t(dy < 0 ? dy + s.h : dy) * s.w;
                float* dstRow = w + size_t(dy + L) * side;
                std::memcpy(dstRow, srcRow + s.w - L, size_t(L) * sizeof(float));
                std::memcpy(dstRow + L, srcRow, size_t(L + 1) * sizeof(float));
            }
        } else {
            for (int dy = -L; dy <= L; ++dy)
                for (int dx = -L; dx <= L; ++dx)
                    w[(dy + L) * side + dx + L] = b[size_t((dy + s.h) % s.h) * s.w + size_t((dx + s.w) % s.w)];
        }
    });
    // How a block's peak stands out, and where it is (within +-lcorr): suite2p's SNR, or the peak over the
    // highest value more than 2 px from it (looked for within at least +-4 when a range under the default was chosen,
    // 2026-11-09: a search of +-1 or +-2 px left nothing that far, and every block whose peak was not on the edge was
    // trusted; only then, so the default cut by a tiny block stays as in the earlier version); edge: the peak on the
    // search's edge (not trusted).
    const int away = opt_.maxBlock < Options().maxBlock ? std::min(L, std::max(lcorr, 4)) : lcorr;
    auto strength = [&](const float* w, int& px, int& py, bool& edge) {
        edge = false;
        if (opt_.suite2p) return suite2pSnr(w, lcorr, px, py);
        float best = -1e30f;
        px = py = 0;
        for (int dy = -lcorr; dy <= lcorr; ++dy)
            for (int dx = -lcorr; dx <= lcorr; ++dx)
                if (w[(dy + L) * side + dx + L] > best) best = w[(dy + L) * side + dx + L], px = dx, py = dy;
        double other = -1e30;
        for (int dy = -away; dy <= away; ++dy)
            for (int dx = -away; dx <= away; ++dx)
                if (std::abs(dx - px) > 2 || std::abs(dy - py) > 2) other = std::max(other, double(w[(dy + L) * side + dx + L]));
        edge = std::abs(px) >= lcorr || std::abs(py) >= lcorr;
        return other > 1e-9 ? best / other : 99.0;
    };
    pool.run(nb, [&](int n) {
        NEO2P_THREAD_LOCAL(std::vector<float>, pooled);
        const float* w = ccP + size_t(n) * size_t(cells);
        int px = 0, py = 0;
        bool edge = false;
        const double s0 = strength(w, px, py, edge);
        r.z[size_t(n)] = float(s0);
        r.good[size_t(n)] = !edge && s0 >= opt_.minRatioBlock;
        // A weak block: its neighbours' correlations pooled, once, then (still weak) twice (suite2p).
        for (int level = 1; level <= 2 && !r.good[size_t(n)]; ++level) {
            const auto& off = level == 1 ? pool1Off_ : pool2Off_;
            const auto& idx = level == 1 ? pool1Idx_ : pool2Idx_;
            const auto& val = level == 1 ? pool1Val_ : pool2Val_;
            pooled.assign(size_t(cells), 0.f);
            float* __restrict pd = pooled.data();
            for (int e = off[size_t(n)]; e < off[size_t(n) + 1]; ++e) {
                const float wa = val[size_t(e)];
                const float* __restrict c = ccP + size_t(idx[size_t(e)]) * size_t(cells);
                for (int i = 0; i < cells; ++i) pd[i] += wa * c[i];
            }
            w = pd;
            if (strength(w, px, py, edge) >= opt_.minRatioBlock && !edge) break;
        }
        double sx, sy;
        if (opt_.suite2p) {
            float patch[49];
            for (int i = 0; i < 7; ++i)
                for (int j = 0; j < 7; ++j) patch[i * 7 + j] = w[(py + L - 3 + i) * side + px + L - 3 + j];
            kernelPeak(patch, sx, sy);
        } else {
            auto sub = [](double l, double c, double rr) {
                const double d = l - 2 * c + rr;
                return d < 0 ? std::clamp(0.5 * (l - rr) / d, -0.5, 0.5) : 0.0;
            };
            auto at = [&](int dx, int dy) { return double(w[(dy + L) * side + dx + L]); };
            sx = sub(at(px - 1, py), at(px, py), at(px + 1, py));
            sy = sub(at(px, py - 1), at(px, py), at(px, py + 1));
        }
        r.dx[size_t(n)] = float(ox + (px + sx));  // as before (2026-10-25), so a trusted block is unchanged
        r.dy[size_t(n)] = float(oy + (py + sy));
    });
    r.goodBlocks = 0;
    for (int i = 0; i < nb; ++i) {
        r.goodBlocks += r.good[size_t(i)] ? 1 : 0;
        r.maxNonrigid = std::max(r.maxNonrigid, std::hypot(r.dx[size_t(i)] - r.rigid[0], r.dy[size_t(i)] - r.rigid[1]));
    }
}

void PlaneCorrector::registrationImage(const Frame& f, std::vector<int16_t>& out) const {
    std::vector<float> img;
    regImage(f, img);
    out.resize(img.size());
    for (size_t i = 0; i < img.size(); ++i) out[i] = int16_t(std::clamp(std::lround(img[i]), -32768L, 32767L));
}

#if !defined(NEO2P_HAVE_MKL) && !defined(NEO2P_HAVE_VDSP)
// Cache-tiled upper-triangular float SYRK (G = Z * Z^T, Z is n x m row-major) using the same 4x4x8 vectorizable
// accumulation pattern as linalg.cpp's gram() when MKL / Accelerate BLAS is absent.
static void syrkUpperFloat(const float* __restrict Z, int n, size_t m, float* __restrict G) {
    constexpr int T = 4, V = 8, P = 512;
    std::fill(G, G + size_t(n) * size_t(n), 0.f);
    for (size_t p0 = 0; p0 < m; p0 += P) {
        const size_t p1 = std::min(m, p0 + P);
        const size_t pv = p0 + ((p1 - p0) / V) * V;
        for (int i0 = 0; i0 < n; i0 += T) {
            for (int j0 = i0; j0 < n; j0 += T) {
                const int ti = std::min(T, n - i0), tj = std::min(T, n - j0);
                const float* __restrict zi[T];
                const float* __restrict zj[T];
                for (int a = 0; a < T; ++a) {
                    zi[a] = Z + size_t(i0 + std::min(a, ti - 1)) * m;
                    zj[a] = Z + size_t(j0 + std::min(a, tj - 1)) * m;
                }
                float acc[T][T][V] = {};
                for (size_t p = p0; p < pv; p += V)
                    for (int a = 0; a < T; ++a)
                        for (int b = 0; b < T; ++b)
                            for (int l = 0; l < V; ++l) acc[a][b][l] += zi[a][p + l] * zj[b][p + l];
                for (int a = 0; a < ti; ++a)
                    for (int b = 0; b < tj; ++b) {
                        if (j0 + b < i0 + a) continue;
                        float s = 0.f;
                        for (int l = 0; l < V; ++l) s += acc[a][b][l];
                        for (size_t p = pv; p < p1; ++p) s += zi[a][p] * zj[b][p];
                        G[size_t(i0 + a) * size_t(n) + size_t(j0 + b)] += s;
                    }
            }
        }
    }
}
#endif

void PlaneCorrector::buildReferenceSuite2p(const std::vector<std::vector<int16_t>>& imgs, int W, int H, int C) {
    buildReferenceImages(imgs,W,H,C);
}

void PlaneCorrector::buildReferenceFloat(const std::vector<std::vector<float>>& imgs, int W, int H, bool spread) {
    if (spread) { buildReferenceImages(imgs,W,H,1); return; }
    W_=W; H_=H; C_=1; collect_.clear(); refFrame_.reset(); ready_=false;
    if (imgs.empty() || W<=0 || H<=0) return;
    const size_t n=size_t(W)*H;
    std::vector<float> ref(n,0.f), shifted(n);
    for (const auto& v:imgs) for(size_t i=0;i<n;++i) ref[i]+=v[i];
    for (float& v:ref) v/=float(imgs.size());
    const bool nr=opt_.nonrigid; opt_.nonrigid=false;
    for(int it=0;it<2;++it) {
        prepare(ref);
        std::vector<double> sum(n,0.);
        for(const auto& v:imgs) {
            Result r;
            if(rigidShift(v,r.rigid,r.rigidPeak,true)<opt_.minZRigid) r.rigid[0]=r.rigid[1]=0;
            applyShiftsFloat(W,H,v.data(),r,shifted.data());
            for(size_t i=0;i<n;++i)sum[i]+=shifted[i];
        }
        for(size_t i=0;i<n;++i)ref[i]=float(sum[i]/imgs.size());
    }
    opt_.nonrigid=nr; prepare(ref); ready_=true;
}

template<class Pixel>
void PlaneCorrector::buildReferenceImages(const std::vector<std::vector<Pixel>>& imgs, int W, int H, int C) {
    W_ = W, H_ = H, C_ = C;
    collect_.clear();
    refFrame_.reset();
    ready_ = false;
    const int n = int(imgs.size());
    const size_t P = size_t(W) * H;
    if (n == 0 || P == 0) return;
    // 1. suite2p's pick_initial_reference: the Pearson correlations between the frames (their Gram matrix
    // over the mean-subtracted pixels, a strip of pixels at a time), the frame whose 19 best matches agree
    // most, and the mean of the 20 frames most like it (mean-subtracted).
    std::vector<double> mean(size_t(n), 0.0), G(size_t(n) * n, 0.0);
    pool_->run(n, [&](int k) {
        const Pixel* __restrict img = imgs[size_t(k)].data();
        std::conditional_t<std::is_same_v<Pixel,int16_t>, int64_t, double> s = 0;
        for (size_t p = 0; p < P; ++p) s += img[p];
        mean[size_t(k)] = double(s) / double(P);
    });
#if defined(NEO2P_HAVE_VDSP)
    const size_t strip = 8192;
    // (Accelerate's BLAS: its own threads, a strip at a time)
    std::vector<float> Z(size_t(n) * std::min(strip, P)), Gs(size_t(n) * n);
    for (size_t p0 = 0; p0 < P; p0 += strip) {
        const size_t m = std::min(strip, P - p0);
        pool_->run(n, [&](int k) {
            const Pixel* __restrict src = imgs[size_t(k)].data() + p0;
            float* __restrict dst = Z.data() + size_t(k) * m;
            const double mk = mean[size_t(k)];
            for (size_t p = 0; p < m; ++p) dst[p] = float(double(src[p]) - mk);
        });
        cblas_ssyrk(CblasRowMajor, CblasUpper, CblasNoTrans, n, int(m), 1.f, Z.data(), int(m), 0.f, Gs.data(), n);
        for (int a = 0; a < n; ++a)
            for (int b = a; b < n; ++b) G[size_t(a) * n + b] += Gs[size_t(a) * n + b];
    }
#else
    // The strips' products by the workers, a strip each, then added in the strips' order within 128 MiB of scratch.
    {
        constexpr size_t budget = size_t(128) << 20, wide = 8192;
        const size_t workers = std::min<size_t>(pool_->size(), (P - 1) / wide + 1);
        const size_t wideBytes = (std::min(P, wide) + n) * n * sizeof(float);
#ifdef NEO2P_HAVE_MKL
        constexpr size_t narrow = 2048;
#else
        constexpr size_t narrow = 1024;
#endif
        const size_t strip = wideBytes > budget / workers ? narrow : wide;
        const size_t each = (size_t(n) * strip + size_t(n) * n) * sizeof(float);
        const int S = int((P + strip - 1) / strip);
        const int nb = std::max(1, std::min({pool_->size(), S, int(std::max<size_t>(1, budget / each))}));
        std::vector<std::vector<float>> Gb(static_cast<size_t>(nb)), Zb(static_cast<size_t>(nb));
        for (int j = 0; j < nb; ++j) Gb[size_t(j)].resize(size_t(n) * n), Zb[size_t(j)].resize(size_t(n) * std::min(strip, P));
        for (int s0 = 0; s0 < S; s0 += nb) {
            const int cnt = std::min(nb, S - s0);
            pool_->run(cnt, [&](int j) {
                const size_t p0 = size_t(s0 + j) * strip, m = std::min(strip, P - p0);
                float* __restrict Zs = Zb[size_t(j)].data();
                for (int k = 0; k < n; ++k) {
                    const Pixel* __restrict src = imgs[size_t(k)].data() + p0;
                    float* __restrict dst = Zs + size_t(k) * m;
                    const double mk = mean[size_t(k)];
                    for (size_t p = 0; p < m; ++p) dst[p] = float(double(src[p]) - mk);
                }
#ifdef NEO2P_HAVE_MKL
                cblas_ssyrk(CblasRowMajor, CblasUpper, CblasNoTrans, n, int(m), 1.f, Zs, int(m), 0.f, Gb[size_t(j)].data(), n);
#else
                syrkUpperFloat(Zs, n, m, Gb[size_t(j)].data());
#endif
            });
            auto reduceRow = [&](int a) {
                for (int j = 0; j < cnt; ++j)
                    for (int b = a; b < n; ++b) G[size_t(a) * n + b] += Gb[size_t(j)][size_t(a) * n + b];
            };
            if (size_t(cnt) * n * n >= (1u << 20)) pool_->run(n, reduceRow);
            else
                for (int a = 0; a < n; ++a) reduceRow(a);
        }
    }
#endif
    for (int a = 0; a < n; ++a)
        for (int b = 0; b < a; ++b) G[size_t(a) * n + b] = G[size_t(b) * n + a];
    auto corr = [&](int a, int b) {
        return G[size_t(a) * n + b] / std::sqrt(std::max(1e-30, G[size_t(a) * n + a] * G[size_t(b) * n + b]));
    };
    int best = 0;
    double bestCC = -2;
    std::vector<double> row(static_cast<size_t>(n));
    for (int a = 0; a < n; ++a) {
        for (int b = 0; b < n; ++b) row[size_t(b)] = corr(a, b);
        std::sort(row.begin(), row.end(), std::greater<>());
        double s = 0;
        int c = 0;
        for (int i = 1; i < std::min(20, n); ++i) s += row[size_t(i)], ++c;  // 1 .. 19: not itself
        const double v = c ? s / c : row[0];
        if (v > bestCC) bestCC = v, best = a;
    }
    std::vector<int> order(static_cast<size_t>(n));
    for (int k = 0; k < n; ++k) order[size_t(k)] = k;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return corr(best, a) > corr(best, b); });
    const int first = std::min(20, n);
    std::vector<float> ref(P, 0.f);
    pool_->run(H, [&](int y) {
        NEO2P_THREAD_LOCAL(std::vector<double>, accRow);
        accRow.assign(size_t(W), 0.0);
        double* __restrict a = accRow.data();
        const size_t rowOff = size_t(y) * W;
        for (int i = 0; i < first; ++i) {
            const int k = order[size_t(i)];
            const Pixel* __restrict src = imgs[size_t(k)].data() + rowOff;
            const double mk = mean[size_t(k)];
            for (int x = 0; x < W; ++x) a[x] += double(src[x]) - mk;
        }
        float* __restrict dst = ref.data() + rowOff;
        for (int x = 0; x < W; ++x) {
            if constexpr (std::is_same_v<Pixel,int16_t>) dst[x] = float(std::trunc(a[x] / first));
            else dst[x] = float(a[x] / first);
        }
    });
    // 2. suite2p's compute_reference: 8 rounds, each aligning every frame rigidly (whole pixels, adding up)
    // to the reference, then averaging the best-matching n (1 + round) / 16 and moving the mean back by
    // their mean shift (rounded). The frames as they are (no clip), the frame's edges repeated where suite2p
    // rolls them around.
    const bool nonrigid = opt_.nonrigid;
    opt_.nonrigid = false;
    std::vector<int> cx(size_t(n), 0), cy(size_t(n), 0), dxs(static_cast<size_t>(n)), dys(static_cast<size_t>(n));
    std::vector<double> peak(static_cast<size_t>(n));
    const bool useI32 = std::is_same_v<Pixel,int16_t> && n <= 65000;
    std::vector<int32_t> accI32(useI32 ? P : 0);
    std::vector<double> accF64(useI32 ? 0 : P);
    const int maxShift = int(std::lround(0.1 * std::min(W, H)));
    for (int it = 0; it < 8; ++it) {
        prepare(ref, false);
        pool_->run(n, [&](int k) {
            double t[2], snr = 0;
            int ip[2];
            double* snrPtr = opt_.suite2p ? nullptr : &snr;
            correlateT(imgs[size_t(k)].data(), rigid_, cx[size_t(k)], cy[size_t(k)], maxShift, t, peak[size_t(k)], snrPtr, nullptr, ip);
            // The viewer's reference (not Options::suite2p): a frame moves only on a clear peak (minZRigid, as
            // process() trusts it). 2026-10-26: else frames of noise alone were placed at random shifts, and each
            // later matched its own copy there: 31 of 200 trusted, moved up to 50 px.
            if (!opt_.suite2p && snr < opt_.minZRigid) ip[0] = ip[1] = 0;
            dxs[size_t(k)] = ip[0], dys[size_t(k)] = ip[1];
        });
        for (int k = 0; k < n; ++k) cx[size_t(k)] += dxs[size_t(k)], cy[size_t(k)] += dys[size_t(k)];
        const int nmax = std::max(2, int(n * (1.0 + it) / 16));
        std::vector<int> top(static_cast<size_t>(n));
        for (int k = 0; k < n; ++k) top[size_t(k)] = k;
        std::stable_sort(top.begin(), top.end(), [&](int a, int b) { return peak[size_t(a)] > peak[size_t(b)]; });
        top.resize(size_t(std::min(nmax, n)));
        double mx = 0, my = 0;
        for (int k : top) mx += dxs[size_t(k)], my += dys[size_t(k)];
        // A row a worker, its frames added in the same order (the same sums), using exact int32 accumulation and
        // clamp-free horizontal segments for SIMD vectorization.
        if (useI32) {
            pool_->run(H, [&](int y) {
                int32_t* __restrict a = &accI32[size_t(y) * W];
                std::fill(a, a + W, 0);
                for (int k : top) {
                    const Pixel* __restrict src = &imgs[size_t(k)][size_t(std::clamp(y + cy[size_t(k)], 0, H - 1)) * W];
                    const int ox = cx[size_t(k)];
                    const int leftPad = std::clamp(-ox, 0, W);
                    const int midEnd = std::clamp(W - ox, leftPad, W);
                    const int16_t vLeft = src[0], vRight = src[W - 1];
                    for (int x = 0; x < leftPad; ++x) a[x] += vLeft;
                    for (int x = leftPad; x < midEnd; ++x) a[x] += src[x + ox];
                    for (int x = midEnd; x < W; ++x) a[x] += vRight;
                }
            });
        } else {
            pool_->run(H, [&](int y) {
                double* __restrict a = &accF64[size_t(y) * W];
                std::fill(a, a + W, 0.0);
                for (int k : top) {
                    const Pixel* __restrict src = &imgs[size_t(k)][size_t(std::clamp(y + cy[size_t(k)], 0, H - 1)) * W];
                    const int ox = cx[size_t(k)];
                    for (int x = 0; x < W; ++x) a[x] += src[std::clamp(x + ox, 0, W - 1)];
                }
            });
        }
        const int Mx = int(std::lround(mx / double(top.size()))), My = int(std::lround(my / double(top.size())));
        if (useI32) {
            const int32_t nTop = int32_t(top.size());
            const int mxLeft = std::clamp(Mx, 0, W), mxMidEnd = std::clamp(W + Mx, mxLeft, W);
            pool_->run(H, [&](int y) {
                const int sy = std::clamp(y - My, 0, H - 1);
                const int32_t* __restrict a = &accI32[size_t(sy) * W];
                float* __restrict dst = &ref[size_t(y) * W];
                const float vLeft = float(a[0] / nTop), vRight = float(a[W - 1] / nTop);
                for (int x = 0; x < mxLeft; ++x) dst[x] = vLeft;
                for (int x = mxLeft; x < mxMidEnd; ++x) dst[x] = float(a[x - Mx] / nTop);
                for (int x = mxMidEnd; x < W; ++x) dst[x] = vRight;
            });
        } else {
            pool_->run(H, [&](int y) {
                const int sy = std::clamp(y - My, 0, H - 1);
                for (int x = 0; x < W; ++x) {
                    const double v=accF64[size_t(sy)*W+std::clamp(x-Mx,0,W-1)] / double(top.size());
                    if constexpr (std::is_same_v<Pixel,int16_t>) ref[size_t(y)*W+x]=float(std::trunc(v));
                    else ref[size_t(y)*W+x]=float(v);
                }
            });
        }
    }
    opt_.nonrigid = nonrigid;
    prepare(ref, true);
    ready_ = true;
}

std::vector<float> blockPoolingWeights(int nx, int ny) {
    const int nb = nx * ny;
    std::vector<double> R(size_t(nb) * nb);
    for (int a = 0; a < nb; ++a)
        for (int b = 0; b < nb; ++b) {
            const int dx = a % nx - b % nx, dy = a / nx - b / nx;
            R[size_t(a) * nb + b] = std::exp(-double(dx * dx + dy * dy));
        }
    std::vector<float> w(size_t(nb) * nb);
    for (int a = 0; a < nb; ++a) {  // column a divided by its sum (R is symmetric), then w = R^T
        double s = 0;
        for (int b = 0; b < nb; ++b) s += R[size_t(b) * nb + a];
        for (int b = 0; b < nb; ++b) w[size_t(a) * nb + b] = float(R[size_t(b) * nb + a] / s);
    }
    return w;
}

namespace {
// Solve A K = B on the integer and tenth-pixel Gaussian grids. A single row
// of each grid gives the one-dimensional interpolation weights.
std::vector<float> interpolationWeights(int points, int samples, int stride) {
    constexpr int kN = 7, kUp = 61;
    auto kern = [](double ay, double ax, double by, double bx) {
        return std::exp(-((ay - by) * (ay - by) + (ax - bx) * (ax - bx)) / (2 * 0.85 * 0.85));
    };
    std::vector<double> A(size_t(points) * points), B(size_t(points) * samples);
    for (int p = 0; p < points; ++p) {
        for (int q = 0; q < points; ++q) A[size_t(p) * points + q] = kern(p / kN - 3, p % kN - 3, q / kN - 3, q % kN - 3);
        for (int q = 0; q < samples; ++q) B[size_t(p) * samples + q] = kern(p / kN - 3, p % kN - 3, -3 + 0.1 * (q / kUp), -3 + 0.1 * (q % kUp));
    }
    // A X = B by Gaussian elimination with partial pivoting.
    for (int c = 0; c < points; ++c) {
        int piv = c;
        for (int r = c + 1; r < points; ++r)
            if (std::abs(A[size_t(r) * points + c]) > std::abs(A[size_t(piv) * points + c])) piv = r;
        if (piv != c) {
            for (int j = 0; j < points; ++j) std::swap(A[size_t(c) * points + j], A[size_t(piv) * points + j]);
            for (int j = 0; j < samples; ++j) std::swap(B[size_t(c) * samples + j], B[size_t(piv) * samples + j]);
        }
        for (int r = 0; r < points; ++r) {
            if (r == c) continue;
            const double f = A[size_t(r) * points + c] / A[size_t(c) * points + c];
            if (f == 0) continue;
            for (int j = c; j < points; ++j) A[size_t(r) * points + j] -= f * A[size_t(c) * points + j];
            for (int j = 0; j < samples; ++j) B[size_t(r) * samples + j] -= f * B[size_t(c) * samples + j];
        }
    }
    std::vector<float> X(size_t(points) * stride);
    for (int r = 0; r < points; ++r)
        for (int j = 0; j < samples; ++j) X[size_t(r) * stride + j] = float(B[size_t(r) * samples + j] / A[size_t(r) * points + r]);
    return X;
}
}  // namespace

void kernelPeak(const float* patch, double& dx, double& dy) {
    static constexpr int kN = 7, kUp = 61, kP = 49, kQ = kUp * kUp;
    static constexpr int tile = 32, tiles = (kQ + tile - 1) / tile, stride = tiles * tile;
    static const auto weights = interpolationWeights(kN, kUp, kUp);
    static const auto dense = interpolationWeights(kP, kQ, stride);

    // No ridge is added to the Gaussian system, so its 2-D interpolant is
    // separable in exact arithmetic. Use it to reject tiles below the peak.
    // Recheck competing tiles with the original float coefficients and order.
    float rows[kN][kUp]{};
    double magnitude = 0;
    for (int y = 0; y < kN; ++y) {
        for (int x = 0; x < kN; ++x) {
            const float sample = patch[y * kN + x];
            magnitude += std::abs(double(sample));
            for (int j = 0; j < kUp; ++j) rows[y][j] += sample * weights[x * kUp + j];
        }
    }
    float scores[stride]{};
    for (int y = 0; y < kUp; ++y) {
        float* row = scores + y * kUp;
        for (int i = 0; i < kN; ++i)
            for (int x = 0; x < kUp; ++x) row[x] += weights[i * kUp + y] * rows[i][x];
    }
    std::fill(scores + kQ, scores + stride, -std::numeric_limits<float>::infinity());
    float tileMax[tiles];
    for (int i = 0; i < tiles; ++i) {
        float m[tile];
        std::copy_n(scores + i * tile, tile, m);
        for (int n = tile / 2; n > 0; n /= 2)
            for (int j = 0; j < n; ++j) m[j] = std::max(m[j], m[j + n]);
        tileMax[i] = m[0];
    }
    // Bound the score difference using the measured coefficient discrepancy
    // and the rounding of 49 dense and two sets of 7 separable multiply-adds.
    static const double errorPerUnit = [] {
        double maxWeight = 0, maxDifference = 0;
        for (int p = 0; p < kP; ++p)
            for (int q = 0; q < kQ; ++q) {
                const double product = double(weights[(p / kN) * kUp + q / kUp]) * weights[(p % kN) * kUp + q % kUp];
                const double exactWeight = dense[p * stride + q];
                maxWeight = std::max({maxWeight, std::abs(product), std::abs(exactWeight)});
                maxDifference = std::max(maxDifference, std::abs(product - exactWeight));
            }
        return maxDifference + 128 * std::numeric_limits<float>::epsilon() * maxWeight;
    }();
    const double uncertainty = magnitude * errorPerUnit + 256 * std::numeric_limits<float>::min();
    const double cutoff = *std::max_element(tileMax, tileMax + tiles) - 2 * uncertainty;
    const bool bounded = magnitude < std::numeric_limits<float>::max() / 4;
    int bestQ = 0;
    float best = -1e30f;
    for (int q = 0; q < kQ; q += tile) {
        if (bounded && tileMax[q / tile] < cutoff) continue;
        float sums[tile]{};
        for (int p = 0; p < kP; ++p) {
            const float* coeff = dense.data() + size_t(p) * stride + q;
            for (int l = 0; l < tile; ++l) sums[l] += patch[p] * coeff[l];
        }
        for (int l = 0; l < std::min(tile, kQ - q); ++l)
            if (sums[l] > best) best = sums[l], bestQ = q + l;
    }
    dy = (bestQ / kUp - 30) / 10.0;
    dx = (bestQ % kUp - 30) / 10.0;
}

double suite2pSnr(const float* w, int lcorr, int& px, int& py) {
    const int L = lcorr + kLpad, side = 2 * L + 1;
    float best = -1e30f;
    px = py = 0;
    for (int dy = -lcorr; dy <= lcorr; ++dy)
        for (int dx = -lcorr; dx <= lcorr; ++dx)
            if (w[(dy + L) * side + dx + L] > best) best = w[(dy + L) * side + dx + L], px = dx, py = dy;
    // getSNR: rows and columns py + lcorr .. + 5 and px + lcorr .. + 5 of the whole window set to 0
    // (peak - 3 .. peak + 2), then its maximum.
    const int y0 = py + lcorr, x0 = px + lcorr;
    float other = -1e30f;
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x) {
            const bool blank = y >= y0 && y < y0 + 2 * kLpad && x >= x0 && x < x0 + 2 * kLpad;
            other = std::max(other, blank ? 0.f : w[y * side + x]);
        }
    return best / std::max(1e-10, double(other));
}

void PlaneCorrector::apply(const Frame& f, const Result& r, Frame& out) const { applyShifts(*pool_, f, r, out); }

template<class Visit>
static void visitShiftsFloat(int W,int H,const Result& r,const Visit& visit,bool clamp=true,int firstRow=0,int endRow=-1) {
    const bool field=r.bx>0 && r.by>0 && r.dx.size()==size_t(r.bx)*r.by &&
                     r.dy.size()==r.dx.size() && r.cx.size()==size_t(r.bx) && r.cy.size()==size_t(r.by);
    auto shift=[](double v,int n){return std::isfinite(v)?float(std::clamp(v,-double(n),double(n))):0.f;};
    const float rx=shift(r.rigid[0],W), ry=shift(r.rigid[1],H);
    // x interpolation of the displacement grid is independent of y.
    NEO2P_THREAD_LOCAL(std::vector<int>, floatIx);
    NEO2P_THREAD_LOCAL(std::vector<float>, floatWx);
    if(field){
        floatIx.resize(W);floatWx.resize(W);
        for(int x=0;x<W;++x)between(r.cx,float(x),floatIx[x],floatWx[x]);
    }
    if(endRow<0)endRow=H;
    for(int y=firstRow;y<endRow;++y) {
        int iy=0;float wy=0;
        if(field)between(r.cy,float(y),iy,wy);
        for(int x=0;x<W;++x) {
            float dx=rx,dy=ry;
            if(field) {
                const int ix=floatIx[x];const float wx=floatWx[x];
                const int jx=std::min(ix+1,r.bx-1),jy=std::min(iy+1,r.by-1);
                auto val=[&](const std::vector<float>& a){
                    const float p=a[size_t(iy)*r.bx+ix],q=a[size_t(iy)*r.bx+jx],
                                u=a[size_t(jy)*r.bx+ix],v=a[size_t(jy)*r.bx+jx];
                    const float m=p+wx*(q-p),n=u+wx*(v-u);return m+wy*(n-m);
                };
                dx=shift(val(r.dx),W);dy=shift(val(r.dy),H);
            }
            const float fx=float(x)+dx,fy=float(y)+dy;
            if(!clamp){visit(size_t(y)*W+x,fx,fy);continue;}
            visit(size_t(y)*W+x,std::clamp(fx,0.f,float(W-1)),std::clamp(fy,0.f,float(H-1)));
        }
    }
}
void mapShiftsFloat(int W,int H,const Result& r,std::vector<float>& sx,std::vector<float>& sy) {
    sx.resize(size_t(W)*H);sy.resize(sx.size());
    visitShiftsFloat(W,H,r,[&](size_t p,float x,float y){sx[p]=x;sy[p]=y;});
}

void PlaneCorrector::apply(const Frame& f, const Result& r, Frame& out, Interpolation interpolation) const {
    applyShifts(*pool_, f, r, out, interpolation);
}

static float shiftOf(double v, int extent) { return !finiteBits(v) ? 0.f : float(std::clamp(v, -double(extent), double(extent))); }

// Binary search uses the same rounded float addition as sampling, including at the upper endpoint.
static std::pair<int, int> bounds(int extent, float shift) {
    auto first = [&](bool upper) {
        int lo = 0, hi = extent;
        while (lo < hi) {
            const int mid = lo + (hi - lo) / 2;
            const float value = float(mid) + shift;
            if (upper ? value <= float(extent - 1) : value < 0.f)
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo;
    };
    return std::make_pair(first(false), first(true));
}

namespace {
struct CubicAxis {
    int tap[4];
    std::array<float, 4> w;
};

inline std::array<float, 4> cubicWeights(float t) {
    const float u = 1.f - t, tt = t * t;
    return {-0.5f * t * u * u, std::fma(tt, std::fma(1.5f, t, -2.5f), 1.f), std::fma(tt, std::fma(-1.5f, t, 2.f), 0.5f * t),
            -0.5f * tt * u};
}

inline CubicAxis cubicAxis(float raw, int last) {
    const float s = clampCoord(raw, float(last));
    // float(last) may round up for a very wide image. Handle the endpoint before converting to int.
    if (double(s) >= last) return {{std::max(0, last - 1), last, last, last}, {0.f, 1.f, 0.f, 0.f}};
    const int i = int(s);
    const float t = s - float(i);
    return {{std::max(0, i - 1), i, i + 1, i + std::min(2, last - i)}, cubicWeights(t)};
}

inline float cubicRow(const int16_t* p, const CubicAxis& a) {
    float v = a.w[0] * p[a.tap[0]];
    for (int k = 1; k < 4; ++k) v = std::fma(a.w[k], float(p[a.tap[k]]), v);
    return v;
}

inline int16_t cubicSample(const int16_t* plane, int width, const CubicAxis& x, const CubicAxis& y) {
    float v = y.w[0] * cubicRow(plane + size_t(y.tap[0]) * width, x);
    for (int k = 1; k < 4; ++k) v = std::fma(y.w[k], cubicRow(plane + size_t(y.tap[k]) * width, x), v);
    return int16_t(roundHalfAway(std::clamp(v, -32768.f, 32767.f)));
}

inline int16_t cubicInterior(const int16_t* plane, int width, float sx, float sy) {
    const int i = int(sx), j = int(sy);
    const auto wx = cubicWeights(sx - float(i)), wy = cubicWeights(sy - float(j));
    const auto* base = plane + size_t(j - 1) * width + i - 1;
    float sum = 0;
    for (int b = 0; b < 4; ++b) {
        const auto* p = base + size_t(b) * width;
        float row = p[0] * wx[0];
        for (int a = 1; a < 4; ++a) row = std::fma(float(p[a]), wx[a], row);
        sum = std::fma(row, wy[b], sum);
    }
    return int16_t(roundHalfAway(std::clamp(sum, -32768.f, 32767.f)));
}

inline bool cubicInvalid(const Frame& f, int ch, const CubicAxis& x, const CubicAxis& y) {
    for (int b = 0; b < 4; ++b) {
        if (y.w[b] == 0.f) continue;
        for (int a = 0; a < 4; ++a)
            if (x.w[a] != 0.f && f.isInvalid(x.tap[a], y.tap[b], ch)) return true;
    }
    return false;
}
} // namespace

// The same nonzero taps as the value warp. Unlike the downstream mask, the
// teacher guard can also reject cubic taps that repeat an edge sample.
void supportShiftsFloat(int W,int H,const Result& r,uint8_t* support,Interpolation mode,
                        const uint8_t* source,bool strictCubic) {
    struct Context {int W,H;uint8_t* support;Interpolation mode;const uint8_t* source;bool strictCubic;} context{W,H,support,mode,source,strictCubic};
    visitShiftsFloat(W,H,r,[&context](size_t p,float x,float y){
        const auto W=context.W,H=context.H;auto* support=context.support;const auto* source=context.source;
        const auto mode=context.mode;const bool strictCubic=context.strictCubic;
        if(outsideImage(x,y,float(W-1),float(H-1))){support[p]=0;return;}
        if(mode==Interpolation::Bicubic){
            const auto ax=cubicAxis(x,W-1),ay=cubicAxis(y,H-1);
            if(strictCubic&&((x!=int(x)&&(x<1||x>=W-2))||(y!=int(y)&&(y<1||y>=H-2)))){support[p]=0;return;}
            for(int j=0;j<4;++j)for(int k=0;k<4;++k)
                if(source&&ax.w[k]!=0.f&&ay.w[j]!=0.f&&!source[size_t(ay.tap[j])*W+ax.tap[k]]){support[p]=0;return;}
        }else if(source){
            const int x0=int(x),x1=int(std::ceil(x)),y0=int(y),y1=int(std::ceil(y));
            if(!source[size_t(y0)*W+x0]||!source[size_t(y0)*W+x1]||
               !source[size_t(y1)*W+x0]||!source[size_t(y1)*W+x1]){support[p]=0;return;}
        }
        support[p]=1;
    },false);
}
void applyShiftsFloat(int W, int H, const float* src, const Result& r, float* dst, Interpolation interpolation,
                      uint8_t* support,const uint8_t* sourceSupport,ThreadPool* pool) {
    if(W<1||H<1)return;
#if !defined(__FMA__) && !defined(__ARM_FEATURE_FMA) && !defined(_M_ARM64)
    // Keep the original visitor on targets without native FMA. Its scalar
    // contraction/rounding differs from the optimized native-FMA row kernel.
    if(support)supportShiftsFloat(W,H,r,support,interpolation,sourceSupport);
    struct Legacy {int W,H;const float* src;float* dst;} legacy{W,H,src,dst};
    if(interpolation==Interpolation::Bicubic){
        visitShiftsFloat(W,H,r,[&legacy](size_t p,float fx,float fy){
            const auto W=legacy.W,H=legacy.H;const auto* src=legacy.src;
            const auto x=cubicAxis(fx,W-1),y=cubicAxis(fy,H-1);float v=0;
            for(int j=0;j<4;++j){float z=x.w[0]*src[size_t(y.tap[j])*W+x.tap[0]];
                for(int k=1;k<4;++k)z=std::fma(x.w[k],src[size_t(y.tap[j])*W+x.tap[k]],z);
                v=std::fma(y.w[j],z,v);}
            legacy.dst[p]=v;
        },false);
    }else visitShiftsFloat(W,H,r,[&legacy](size_t p,float fx,float fy){
        const auto W=legacy.W,H=legacy.H;const auto* src=legacy.src;
        const int x0=int(fx),y0=int(fy),x1=std::min(x0+1,W-1),y1=std::min(y0+1,H-1);
        const float ax=fx-x0,ay=fy-y0;
        const float a=src[size_t(y0)*W+x0]+ax*(src[size_t(y0)*W+x1]-src[size_t(y0)*W+x0]);
        const float b=src[size_t(y1)*W+x0]+ax*(src[size_t(y1)*W+x1]-src[size_t(y1)*W+x0]);
        legacy.dst[p]=a+ay*(b-a);
    });
    return;
#endif
    struct Axis {int lo,hi;float weight;bool inside;};
    auto linearAxis=[](float raw,int last){
        const float f=std::clamp(raw,0.f,float(last));const int i=int(f);
        return Axis{i,std::min(i+1,last),f-i,raw>=0.f&&raw<=float(last)};
    };
    struct Context {
        int W,H;const float* src;float* dst;uint8_t* support;const uint8_t* source;
        void linear(size_t p,const Axis& x,const Axis& y)const {
            // Pin the original visitor's three interpolation steps: inlining the
            // row kernel otherwise lets icx reassociate the two axes across them.
            const float a=std::fma(x.weight,src[size_t(y.lo)*W+x.hi]-src[size_t(y.lo)*W+x.lo],src[size_t(y.lo)*W+x.lo]);
            const float b=std::fma(x.weight,src[size_t(y.hi)*W+x.hi]-src[size_t(y.hi)*W+x.lo],src[size_t(y.hi)*W+x.lo]);
            dst[p]=std::fma(y.weight,b-a,a);
            if(!support)return;
            bool good=x.inside&&y.inside;
            if(good&&source){
                const int x1=x.weight==0.f?x.lo:x.hi,y1=y.weight==0.f?y.lo:y.hi;
                good=source[size_t(y.lo)*W+x.lo]&&source[size_t(y.lo)*W+x1]&&source[size_t(y1)*W+x.lo]&&source[size_t(y1)*W+x1];
            }
            support[p]=good;
        }
        void cubic(size_t p,const CubicAxis& x,const CubicAxis& y,bool inside)const {
            float v=0;
            for(int j=0;j<4;++j){float z=x.w[0]*src[size_t(y.tap[j])*W+x.tap[0]];
                for(int k=1;k<4;++k)z=std::fma(x.w[k],src[size_t(y.tap[j])*W+x.tap[k]],z);
                v=std::fma(y.w[j],z,v);}
            dst[p]=v;
            if(!support)return;
            bool good=inside;
            if(good&&source)for(int j=0;j<4;++j)for(int k=0;k<4;++k)
                if(x.w[k]!=0.f&&y.w[j]!=0.f&&!source[size_t(y.tap[j])*W+x.tap[k]])good=false;
            support[p]=good;
        }
    } context{W,H,src,dst,support,sourceSupport};
    const bool field=r.bx>0&&r.by>0&&r.dx.size()==size_t(r.bx)*r.by&&r.dy.size()==r.dx.size()&&
        r.cx.size()==size_t(r.bx)&&r.cy.size()==size_t(r.by);
    const bool cubic=interpolation==Interpolation::Bicubic;
    const float dx=shiftOf(r.rigid[0],W),dy=shiftOf(r.rigid[1],H);
    std::vector<Axis> xs;std::vector<CubicAxis> xc;std::vector<uint8_t> insideX;
    if(!field){
        if(cubic){xc.resize(W);insideX.resize(W);for(int x=0;x<W;++x){const float f=float(x)+dx;xc[x]=cubicAxis(f,W-1);insideX[x]=f>=0.f&&f<=float(W-1);}}
        else {xs.resize(W);for(int x=0;x<W;++x)xs[x]=linearAxis(float(x)+dx,W-1);}
    }
    auto rows=[&](int band){
        const int first=band*16,end=std::min(H,first+16);
        if(field){
            // A one-pointer visitor also avoids the old MinGW over-aligned capture bug.
            struct Visit {Context* c;bool cubic;decltype(linearAxis)* axis;};
            Visit state{&context,cubic,&linearAxis};
            visitShiftsFloat(W,H,r,[&state](size_t p,float x,float y){
                auto& c=*state.c;
                if(state.cubic)c.cubic(p,cubicAxis(x,c.W-1),cubicAxis(y,c.H-1),!outsideImage(x,y,float(c.W-1),float(c.H-1)));
                else c.linear(p,(*state.axis)(x,c.W-1),(*state.axis)(y,c.H-1));
            },false,first,end);
        }else for(int y=first;y<end;++y){
            const float fy=float(y)+dy;
            if(cubic){const auto ay=cubicAxis(fy,H-1);const bool iy=fy>=0.f&&fy<=float(H-1);
                for(int x=0;x<W;++x)context.cubic(size_t(y)*W+x,xc[x],ay,insideX[x]&&iy);
            }else {const auto ay=linearAxis(fy,H-1);for(int x=0;x<W;++x)context.linear(size_t(y)*W+x,xs[x],ay);}
        }
    };
    const int bands=(H+15)/16;
    if(pool)pool->run(bands,rows);else for(int band=0;band<bands;++band)rows(band);
}


void applyShiftsChannels(ThreadPool &pool, const Frame &f, const ShiftFieldView &r, const int *srcChannels, const int *dstChannels,
                         int nChannels, Frame &out, uint64_t *dstInvalidBase, size_t dstInvalidRowWords, bool *anyInvalidOut) {
    const int W = f.width, H = f.height;
    if (anyInvalidOut) *anyInvalidOut = false;
    if (W <= 0 || H <= 0 || nChannels <= 0) return;
    const bool field = r.bx > 0 && r.by > 0 && r.dx && r.dy && r.cx && r.cy;
    constexpr int kRows = 16;
    const size_t stride = dstInvalidRowWords ? dstInvalidRowWords : f.invalidRowWords();
    std::vector<uint64_t> scratchMask;
    if (anyInvalidOut && !dstInvalidBase) {
        scratchMask.resize(size_t(out.channels) * H * stride);
        dstInvalidBase = scratchMask.data();
    }
    std::atomic<bool> anyInvalid{false};
    const bool propagate = dstInvalidBase && f.hasInvalid();
    auto maskRow = [&](int ci, int y) { return dstInvalidBase + (size_t(dstChannels[ci]) * H + y) * stride; };
    auto clearChunk = [&](int lo, int hi) {
        for (int ci = 0; ci < (propagate ? nChannels : 1); ++ci)
            std::fill_n(maskRow(ci, lo), size_t(hi - lo) * stride, uint64_t(0));
    };
    auto finishChunk = [&](int lo, int hi, bool hadInvalid) {
        if (!dstInvalidBase) return;
        if (!propagate)
            for (int ci = 1; ci < nChannels; ++ci)
                if (dstChannels[ci] != dstChannels[0])
                    std::copy_n(maskRow(0, lo), size_t(hi - lo) * stride, maskRow(ci, lo));
        if (hadInvalid) anyInvalid.store(true, std::memory_order_relaxed);
    };
    auto mark = [&](int x, int y, float sx, float sy, bool& hadInvalid) {
        const bool outside = outsideImage(sx, sy, float(W - 1), float(H - 1));
        if (!propagate) {
            if (outside) {
                maskRow(0, y)[x / 64] |= uint64_t(1) << (x % 64);
                hadInvalid = true;
            }
            return;
        }
        for (int ci = 0; ci < nChannels; ++ci) {
            if (!outside) {
                const int xx = int(sx), yy = int(sy), c = srcChannels[ci];
                const bool right = sx > xx, down = sy > yy;
                if (f.isValid(xx, yy, c) && !(right && f.isInvalid(xx + 1, yy, c)) && !(down && f.isInvalid(xx, yy + 1, c)) &&
                    !(right && down && f.isInvalid(xx + 1, yy + 1, c)))
                    continue;
            }
            hadInvalid = true;
            maskRow(ci, y)[x / 64] |= uint64_t(1) << (x % 64);
        }
    };
    auto finish = [&] {
        if (anyInvalidOut) *anyInvalidOut = anyInvalid.load(std::memory_order_relaxed);
    };

    if (r.interpolation == Interpolation::Bicubic) {
        const float dx = shiftOf(r.rigid[0], W), dy = shiftOf(r.rigid[1], H);
        const bool finite = finiteBits(r.rigid[0]) && finiteBits(r.rigid[1]);
        // Leave finite integer translations to the shared copy kernel below.
        if (field || !finite || dx != std::floor(dx) || dy != std::floor(dy)) {
            const GridAxisLut* gx = field ? &lookupGridAxis(W, r.cx, r.bx, false) : nullptr;
            const GridAxisLut* gy = field ? &lookupGridAxis(H, r.cy, r.by, false) : nullptr;
            std::vector<CubicAxis> rigidX;
            if (!field) {
                rigidX.reserve(W);
                for (int x = 0; x < W; ++x) rigidX.push_back(cubicAxis(float(x) + dx, W - 1));
            }
            const auto xb = bounds(W, dx), yb = bounds(H, dy);
#if defined(NEO2P_X86_64_SIMD) && !defined(NEO2P_BASELINE_FFT) && !(defined(__GNUC__) && !defined(__clang__))
            std::vector<bool> vectorGroups;
            if (!field && finite && cpuHasAvx2Fma() && g_shiftsSimd.load(std::memory_order_relaxed)) {
                vectorGroups.resize(W);
                for (int x = xb.first; x <= xb.second - 8; ++x) {
                    const auto& axis = rigidX[x];
                    if (axis.tap[1] < 1 || axis.tap[1] > W - 10) continue;
                    bool uniform = true;
                    for (int l = 1; l < 8; ++l) uniform &= rigidX[x + l].tap[1] == axis.tap[1] + l && rigidX[x + l].w == axis.w;
                    if (uniform) {
                        vectorGroups[x] = true;
                        x += 7;
                    }
                }
            }
#endif
            pool.run((H + kRows - 1) / kRows, [&](int chunk) {
                const int lo = chunk * kRows, hi = std::min(H, lo + kRows);
                if (dstInvalidBase) clearChunk(lo, hi);
                bool any = false;
                NEO2P_THREAD_LOCAL(std::vector<float>, rowDx);
                NEO2P_THREAD_LOCAL(std::vector<float>, rowDy);
                if (field) {
                    rowDx.resize(r.bx);
                    rowDy.resize(r.bx);
                }
                for (int y = lo; y < hi; ++y) {
                    if (field) {
                        const size_t top = size_t(gy->i0[y]) * r.bx, bottom = size_t(gy->i1[y]) * r.bx;
                        for (int b = 0; b < r.bx; ++b) {
                            rowDx[b] = r.dx[top + b] + gy->w[y] * (r.dx[bottom + b] - r.dx[top + b]);
                            rowDy[b] = r.dy[top + b] + gy->w[y] * (r.dy[bottom + b] - r.dy[top + b]);
                        }
                    }
                    const auto rigidY = cubicAxis(float(y) + dy, H - 1);
                    for (int x = 0; x < W; ++x) {
                        CubicAxis ax, ay;
                        bool outside;
                        if (field) {
                            const int a = gx->i0[x], b = gx->i1[x];
                            const float wx = gx->w[x];
                            const float sx = float(x) + (rowDx[a] + wx * (rowDx[b] - rowDx[a]));
                            const float sy = float(y) + (rowDy[a] + wx * (rowDy[b] - rowDy[a]));
                            if (!propagate && finiteBits(sx) && finiteBits(sy) && sx >= 1 && sx < W - 2 && sy >= 1 && sy < H - 2) {
                                for (int c = 0; c < nChannels; ++c)
                                    out.channel(dstChannels[c])[size_t(y) * W + x] = cubicInterior(f.channel(srcChannels[c]), W, sx, sy);
                                continue;
                            }
                            ax = cubicAxis(sx, W - 1);
                            ay = cubicAxis(sy, H - 1);
                            outside = outsideImage(sx, sy, float(W - 1), float(H - 1));
                        } else {
                            ax = rigidX[x];
                            ay = rigidY;
                            outside = !finite || x < xb.first || x >= xb.second || y < yb.first || y >= yb.second;
                        }
#if defined(NEO2P_X86_64_SIMD) && !defined(NEO2P_BASELINE_FFT) && !(defined(__GNUC__) && !defined(__clang__))
                        if (!vectorGroups.empty() && vectorGroups[x] && !outside && ay.tap[1] >= 1 && ay.tap[1] < H - 2) {
                            for (int c = 0; c < nChannels; ++c) {
                                cubic8(f.channel(srcChannels[c]) + size_t(ay.tap[0]) * W + ax.tap[0], W, ax.w.data(), ay.w.data(),
                                       out.channel(dstChannels[c]) + size_t(y) * W + x);
                                if (propagate)
                                    for (int l = 0; l < 8; ++l)
                                        if (cubicInvalid(f, srcChannels[c], rigidX[x + l], ay)) {
                                            maskRow(c, y)[(x + l) / 64] |= uint64_t(1) << ((x + l) % 64);
                                            any = true;
                                        }
                            }
                            x += 7;
                            continue;
                        }
#endif
                        for (int c = 0; c < nChannels; ++c) {
                            out.channel(dstChannels[c])[size_t(y) * W + x] = cubicSample(f.channel(srcChannels[c]), W, ax, ay);
                            if (dstInvalidBase && (outside || (propagate && cubicInvalid(f, srcChannels[c], ax, ay)))) {
                                maskRow(propagate ? c : 0, y)[x / 64] |= uint64_t(1) << (x % 64);
                                any = true;
                            }
                        }
                    }
                }
                finishChunk(lo, hi, any);
            });
            finish();
            return;
        }
    }

    // Fast path for rigid shifts: integer exact fast path, constant bilinear weights per row,
    // no clamping in the interior, and AVX2 / NEON 8-pixel FMA + round-half-away-from-zero.
    if (!field) {
        const float dx = shiftOf(r.rigid[0], W), dy = shiftOf(r.rigid[1], H);
        const int ix0 = int(std::floor(dx)), iy0Int = int(std::floor(dy));
        const float ax = dx - float(ix0);
        const bool finite = finiteBits(r.rigid[0]) && finiteBits(r.rigid[1]);
        const auto xb = bounds(W, dx), yb = bounds(H, dy);
        auto rigidMask = [&](int lo, int hi) {
            if (!dstInvalidBase) return;
            clearChunk(lo, hi);
            bool hadInvalid = false;
            for (int y = lo; y < hi; ++y) {
                const bool validY = finite && y >= yb.first && y < yb.second;
                for (int ci = 0; ci < (propagate ? nChannels : 1); ++ci) {
                    uint64_t* row = maskRow(ci, y);
                    if (!validY) setInvalidBitRange(row, 0, W);
                    else {
                        setInvalidBitRange(row, 0, xb.first);
                        setInvalidBitRange(row, xb.second, W);
                    }
                }
                hadInvalid |= !validY || xb.first || xb.second < W;
                if (!propagate || !validY) continue;
                if (!dx && !dy) {
                    for (int ci = 0; ci < nChannels; ++ci) {
                        const auto* src = f.invalidPlane(srcChannels[ci]) + size_t(y) * f.invalidRowWords();
                        std::copy_n(src, f.invalidRowWords(), maskRow(ci, y));
                        hadInvalid |= std::any_of(src, src + f.invalidRowWords(), [](uint64_t word) { return word != 0; });
                    }
                    continue;
                }
                const float sy = float(y) + dy;
                for (int x = xb.first; x < xb.second; ++x) {
                    const int xx = x + ix0, yy = int(sy);
                    if (xx >= 0 && xx < W - 1 && ax != 0) {
                        for (int ci = 0; ci < nChannels; ++ci) {
                            const int c = srcChannels[ci];
                            if (f.isInvalid(xx, yy, c) || f.isInvalid(xx + 1, yy, c) ||
                                (sy > yy && (f.isInvalid(xx, yy + 1, c) || f.isInvalid(xx + 1, yy + 1, c)))) {
                                maskRow(ci, y)[x / 64] |= uint64_t(1) << (x % 64);
                                hadInvalid = true;
                            }
                        }
                    } else mark(x, y, float(x) + dx, sy, hadInvalid);
                }
            }
            finishChunk(lo, hi, hadInvalid);
        };
        if (ax == 0.f && dy == float(iy0Int)) {
            const int xCopy0 = std::clamp(-ix0, 0, W), xCopy1 = std::clamp(W - ix0, xCopy0, W);
            pool.run((H + kRows - 1) / kRows, [&](int chunk) {
                const int yLo = chunk * kRows, yHi = std::min(H, yLo + kRows);
                rigidMask(yLo, yHi);
                for (int ci = 0; ci < nChannels; ++ci) {
                    const int16_t* srcBase = f.channel(srcChannels[ci]);
                    int16_t* dstBase = out.channel(dstChannels[ci]);
                    if (ix0 == 0 && iy0Int == 0) {
                        std::memcpy(dstBase + size_t(yLo) * W, srcBase + size_t(yLo) * W, size_t(yHi - yLo) * W * sizeof(int16_t));
                        continue;
                    }
                    for (int y = yLo; y < yHi; ++y) {
                        const int16_t* p0 = srcBase + size_t(std::clamp(y + iy0Int, 0, H - 1)) * W;
                        int16_t* dst = dstBase + size_t(y) * W;
                        if (xCopy0 > 0) std::fill_n(dst, xCopy0, p0[0]);
                        if (xCopy1 > xCopy0) std::memcpy(dst + xCopy0, p0 + xCopy0 + ix0, size_t(xCopy1 - xCopy0) * sizeof(int16_t));
                        if (xCopy1 < W) std::fill_n(dst + xCopy1, W - xCopy1, p0[W - 1]);
                    }
                }
            });
            finish();
            return;
        }
        const int xStart = std::clamp(-ix0, 0, W);
        const int xEnd = std::clamp(W - 1 - ix0, xStart, W);
        const float wMax = float(W - 1), hMax = float(H - 1);
        [[maybe_unused]] const bool simd = applyShiftsSimd();
        pool.run((H + kRows - 1) / kRows, [&](int chunk) {
            const int yLo = chunk * kRows, yHi = std::min(H, yLo + kRows);
            rigidMask(yLo, yHi);
            for (int ci = 0; ci < nChannels; ++ci) {
                const int16_t* srcBase = f.channel(srcChannels[ci]);
                int16_t* dstBase = out.channel(dstChannels[ci]);
                for (int y = yLo; y < yHi; ++y) {
                    const float fy = std::clamp(float(y) + dy, 0.f, hMax);
                    const int y0 = int(fy), y1 = std::min(y0 + 1, H - 1);
                    const float ay = fy - float(y0);
                    const float w00 = (1.f - ax) * (1.f - ay);
                    const float w01 = ax * (1.f - ay);
                    const float w10 = (1.f - ax) * ay;
                    const float w11 = ax * ay;
                    const int16_t* p0 = srcBase + size_t(y0) * W;
                    const int16_t* p1 = srcBase + size_t(y1) * W;
                    int16_t* dst = dstBase + size_t(y) * W;
                    auto edgePx = [&](int x) {
                        const float fx = std::clamp(float(x) + dx, 0.f, wMax);
                        const int x0 = int(fx), x1 = std::min(x0 + 1, W - 1);
                        const float axp = fx - float(x0);
                        const float e00 = (1.f - axp) * (1.f - ay), e01 = axp * (1.f - ay);
                        const float e10 = (1.f - axp) * ay, e11 = axp * ay;
                        dst[x] = int16_t(roundHalfAway(p0[x0] * e00 + p0[x1] * e01 + p1[x0] * e10 + p1[x1] * e11));
                    };
                    for (int x = 0; x < xStart; ++x) edgePx(x);
                    int x = xStart;
#if defined(__ARM_NEON) && defined(__aarch64__)  // (vcvtaq_s32_f32 and vfmaq_f32 are AArch64's)
                    if (simd) {
                        const float32x4_t vw00 = vdupq_n_f32(w00), vw01 = vdupq_n_f32(w01);
                        const float32x4_t vw10 = vdupq_n_f32(w10), vw11 = vdupq_n_f32(w11);
                        for (; x + 8 <= xEnd; x += 8) {
                            const int sx = x + ix0;
                            const int16x8_t a0 = vld1q_s16(p0 + sx);
                            const int16x8_t a1 = vld1q_s16(p0 + sx + 1);
                            const int16x8_t b0 = vld1q_s16(p1 + sx);
                            const int16x8_t b1 = vld1q_s16(p1 + sx + 1);
                            float32x4_t lo = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a0))), vw00);
                            lo = vfmaq_f32(lo, vcvtq_f32_s32(vmovl_s16(vget_low_s16(a1))), vw01);
                            lo = vfmaq_f32(lo, vcvtq_f32_s32(vmovl_s16(vget_low_s16(b0))), vw10);
                            lo = vfmaq_f32(lo, vcvtq_f32_s32(vmovl_s16(vget_low_s16(b1))), vw11);
                            float32x4_t hi = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(a0))), vw00);
                            hi = vfmaq_f32(hi, vcvtq_f32_s32(vmovl_s16(vget_high_s16(a1))), vw01);
                            hi = vfmaq_f32(hi, vcvtq_f32_s32(vmovl_s16(vget_high_s16(b0))), vw10);
                            hi = vfmaq_f32(hi, vcvtq_f32_s32(vmovl_s16(vget_high_s16(b1))), vw11);
                            const int16x8_t res = vcombine_s16(vmovn_s32(vcvtaq_s32_f32(lo)), vmovn_s32(vcvtaq_s32_f32(hi)));
                            vst1q_s16(dst + x, res);
                        }
                    }
#endif
#ifdef NEO2P_X86_AVX2_ROWS
                    if (simd) x = rigidRowAvx2(p0, p1, dst, x, xEnd, ix0, w00, w01, w10, w11);
#endif
                    for (; x < xEnd; ++x) {
                        const int sx = x + ix0;
                        const float v = p0[sx] * w00 + p0[sx + 1] * w01 + p1[sx] * w10 + p1[sx + 1] * w11;
                        dst[x] = int16_t(roundHalfAway(v));
                    }
                    for (int xe = xEnd; xe < W; ++xe) edgePx(xe);
                }
            }
        });
        finish();
        return;
    }

    // Non-rigid path: cached x/y grid LUTs, per-row y-interpolated block shifts,
    // AVX2 / AArch64 NEON vectorized coordinate & bilinear FMA + round-half-away-from-zero.
    [[maybe_unused]] const bool simd = applyShiftsSimd();
    const bool wantSegs = simd;
    const GridAxisLut& xLut = lookupGridAxis(W, r.cx, r.bx, wantSegs);
    const GridAxisLut& yLut = lookupGridAxis(H, r.cy, r.by, false);
    const int* ixP = xLut.i0.data();
    const int* ix1P = xLut.i1.data();
    const float* wxP = xLut.w.data();
    const int* iyP = yLut.i0.data();
    const int* iy1P = yLut.i1.data();
    const float* wyP = yLut.w.data();
    [[maybe_unused]] const GridSeg* segP = xLut.segs.data();
    [[maybe_unused]] const int nSeg = int(xLut.segs.size());
    const int bx = r.bx;
    const float wMax = float(W - 1), hMax = float(H - 1);
#ifdef NEO2P_X86_AVX2_ROWS
    const bool canAvx2 = simd && W >= 2 && H >= 2 && int64_t(H) * W <= int64_t(std::numeric_limits<int>::max() - W);
#else
    constexpr bool canAvx2 = false;
#endif
    pool.run((H + kRows - 1) / kRows, [&](int chunk) {
        NEO2P_THREAD_LOCAL(std::vector<float>, rowDx);
        NEO2P_THREAD_LOCAL(std::vector<float>, rowDy);
        rowDx.resize(size_t(bx));
        rowDy.resize(size_t(bx));
        NEO2P_THREAD_LOCAL(std::vector<int>, x0v);
        NEO2P_THREAD_LOCAL(std::vector<int>, x1v);
        NEO2P_THREAD_LOCAL(std::vector<int>, y0v);
        NEO2P_THREAD_LOCAL(std::vector<int>, y1v);
        NEO2P_THREAD_LOCAL(std::vector<float>, w00v);
        NEO2P_THREAD_LOCAL(std::vector<float>, w01v);
        NEO2P_THREAD_LOCAL(std::vector<float>, w10v);
        NEO2P_THREAD_LOCAL(std::vector<float>, w11v);
        NEO2P_THREAD_LOCAL(std::vector<float>, rawX);
        NEO2P_THREAD_LOCAL(std::vector<float>, rawY);
        if (propagate) rawX.resize(W), rawY.resize(W);
        if (canAvx2) {
            x0v.resize(size_t(W)), y0v.resize(size_t(W));
            w00v.resize(size_t(W)), w01v.resize(size_t(W)), w10v.resize(size_t(W)), w11v.resize(size_t(W));
        } else if (nChannels > 1
#if defined(__ARM_NEON) && defined(__aarch64__)
                   || simd
#endif
        ) {
            x0v.resize(size_t(W)), x1v.resize(size_t(W)), y0v.resize(size_t(W)), y1v.resize(size_t(W));
            w00v.resize(size_t(W)), w01v.resize(size_t(W)), w10v.resize(size_t(W)), w11v.resize(size_t(W));
        }
        const int yLo = chunk * kRows, yHi = std::min(H, yLo + kRows);
        if (dstInvalidBase) clearChunk(yLo, yHi);
        bool hadInvalid = false;
        for (int y = yLo; y < yHi; ++y) {
            uint64_t* row = dstInvalidBase && !propagate ? maskRow(0, y) : nullptr;
            const int iy = iyP[y], iy1 = iy1P[y];
            const float wy = wyP[y];
            const float* dxTop = r.dx + size_t(iy) * bx;
            const float* dxBot = r.dx + size_t(iy1) * bx;
            const float* dyTop = r.dy + size_t(iy) * bx;
            const float* dyBot = r.dy + size_t(iy1) * bx;
            for (int b = 0; b < bx; ++b) {
                rowDx[size_t(b)] = dxTop[b] + wy * (dxBot[b] - dxTop[b]);
                rowDy[size_t(b)] = dyTop[b] + wy * (dyBot[b] - dyTop[b]);
            }
#ifdef NEO2P_X86_AVX2_ROWS
            if (canAvx2) {
                int* x0P = x0v.data();
                int* y0P = y0v.data();
                float *w00P = w00v.data(), *w01P = w01v.data(), *w10P = w10v.data(), *w11P = w11v.data();
                nonrigidCoordsAvx2(y, W, H, segP, nSeg, wxP, rowDx.data(), rowDy.data(), x0P, y0P, w00P, w01P, w10P, w11P,
                                   propagate ? rawX.data() : nullptr, propagate ? rawY.data() : nullptr, row, hadInvalid);
                if (propagate)
                    for (int x = 0; x < W; ++x) mark(x, y, rawX[x], rawY[x], hadInvalid);
                for (int ci = 0; ci < nChannels; ++ci) {
                    const int16_t* srcBase = f.channel(srcChannels[ci]);
                    int16_t* dst = out.channel(dstChannels[ci]) + size_t(y) * W;
                    nonrigidChannelRowAvx2(srcBase, dst, W, x0P, y0P, w00P, w01P, w10P, w11P);
                }
                continue;
            }
#endif
#if defined(__ARM_NEON) && defined(__aarch64__)
            if (simd) {
                const float32x4_t vZero = vdupq_n_f32(0.f), vOne = vdupq_n_f32(1.f);
                const float32x4_t vwMax = vdupq_n_f32(wMax), vhMax = vdupq_n_f32(hMax);
                const float32x4_t vy = vdupq_n_f32(float(y));
                const float32x4_t vRamp = {0.f, 1.f, 2.f, 3.f};
                const int32x4_t viOne = vdupq_n_s32(1), viWMax = vdupq_n_s32(W - 1), viHMax = vdupq_n_s32(H - 1);
                int* x0P = x0v.data();
                int* x1P = x1v.data();
                int* y0P = y0v.data();
                int* y1P = y1v.data();
                float* w00P = w00v.data();
                float* w01P = w01v.data();
                float* w10P = w10v.data();
                float* w11P = w11v.data();
                for (int si = 0; si < nSeg; ++si) {
                    const GridSeg& sg = segP[si];
                    const float dx0 = rowDx[size_t(sg.i0)], ddx = rowDx[size_t(sg.i1)] - dx0;
                    const float dy0 = rowDy[size_t(sg.i0)], ddy = rowDy[size_t(sg.i1)] - dy0;
                    const float32x4_t vdx0 = vdupq_n_f32(dx0), vddx = vdupq_n_f32(ddx);
                    const float32x4_t vdy0 = vdupq_n_f32(dy0), vddy = vdupq_n_f32(ddy);
                    int x = sg.start;
                    for (; x + 4 <= sg.end; x += 4) {
                        const float32x4_t va = vld1q_f32(wxP + x);
                        const float32x4_t vx = vaddq_f32(vdupq_n_f32(float(x)), vRamp);
                        const float32x4_t vsx = vaddq_f32(vx, vfmaq_f32(vdx0, va, vddx));
                        if (propagate) vst1q_f32(rawX.data() + x, vsx);
                        const float32x4_t vfx = vminnmq_f32(vmaxnmq_f32(vsx, vZero), vwMax);
                        const float32x4_t vsy = vaddq_f32(vy, vfmaq_f32(vdy0, va, vddy));
                        if (propagate) vst1q_f32(rawY.data() + x, vsy);
                        if (row) {
                            const uint32x4_t valid = vandq_u32(vandq_u32(vcgeq_f32(vsx, vZero), vcleq_f32(vsx, vwMax)),
                                                              vandq_u32(vcgeq_f32(vsy, vZero), vcleq_f32(vsy, vhMax)));
                            const uint32x4_t weights = {1, 2, 4, 8};
                            const unsigned bits = vaddvq_u32(vbicq_u32(weights, valid));
                            if (bits) {
                                putInvalidBits(row, x, bits, 4);
                                hadInvalid = true;
                            }
                        }
                        const float32x4_t vfy = vminnmq_f32(vmaxnmq_f32(vsy, vZero), vhMax);
                        const int32x4_t vx0 = vcvtq_s32_f32(vfx);
                        const int32x4_t vy0 = vcvtq_s32_f32(vfy);
                        const float32x4_t vax = vsubq_f32(vfx, vcvtq_f32_s32(vx0));
                        const float32x4_t vay = vsubq_f32(vfy, vcvtq_f32_s32(vy0));
                        const float32x4_t omx = vsubq_f32(vOne, vax);
                        const float32x4_t omy = vsubq_f32(vOne, vay);
                        vst1q_s32(x0P + x, vx0);
                        vst1q_s32(x1P + x, vminq_s32(vaddq_s32(vx0, viOne), viWMax));
                        vst1q_s32(y0P + x, vy0);
                        vst1q_s32(y1P + x, vminq_s32(vaddq_s32(vy0, viOne), viHMax));
                        vst1q_f32(w00P + x, vmulq_f32(omx, omy));
                        vst1q_f32(w01P + x, vmulq_f32(vax, omy));
                        vst1q_f32(w10P + x, vmulq_f32(omx, vay));
                        vst1q_f32(w11P + x, vmulq_f32(vax, vay));
                    }
                    for (; x < sg.end; ++x) {
                        const float a = wxP[x];
                        const float rawx = float(x) + dx0 + a * ddx;
                        if (propagate) rawX[x] = rawx;
                        const float fx = clampCoord(rawx, wMax);
                        const float rawy = float(y) + dy0 + a * ddy;
                        if (propagate) rawY[x] = rawy;
                        if (row) mark(x, y, rawx, rawy, hadInvalid);
                        const float fy = clampCoord(rawy, hMax);
                        const int x0 = int(fx), y0 = int(fy);
                        const float ax = fx - float(x0), ay = fy - float(y0);
                        x0P[x] = x0, x1P[x] = std::min(x0 + 1, W - 1);
                        y0P[x] = y0, y1P[x] = std::min(y0 + 1, H - 1);
                        w00P[x] = (1.f - ax) * (1.f - ay);
                        w01P[x] = ax * (1.f - ay);
                        w10P[x] = (1.f - ax) * ay;
                        w11P[x] = ax * ay;
                    }
                }
                const size_t stride = size_t(W);
                if (propagate)
                    for (int x = 0; x < W; ++x) mark(x, y, rawX[x], rawY[x], hadInvalid);
                for (int ci = 0; ci < nChannels; ++ci) {
                    const int16_t* srcBase = f.channel(srcChannels[ci]);
                    int16_t* dst = out.channel(dstChannels[ci]) + size_t(y) * stride;
                    int x = 0;
                    for (; x + 4 <= W; x += 4) {
                        const int16_t* r00 = srcBase + size_t(y0P[x]) * stride;
                        const int16_t* r10 = srcBase + size_t(y1P[x]) * stride;
                        const int16_t* r01 = srcBase + size_t(y0P[x + 1]) * stride;
                        const int16_t* r11 = srcBase + size_t(y1P[x + 1]) * stride;
                        const int16_t* r02 = srcBase + size_t(y0P[x + 2]) * stride;
                        const int16_t* r12 = srcBase + size_t(y1P[x + 2]) * stride;
                        const int16_t* r03 = srcBase + size_t(y0P[x + 3]) * stride;
                        const int16_t* r13 = srcBase + size_t(y1P[x + 3]) * stride;
                        const int32x4_t q00 = {r00[x0P[x]], r01[x0P[x + 1]], r02[x0P[x + 2]], r03[x0P[x + 3]]};
                        const int32x4_t q01 = {r00[x1P[x]], r01[x1P[x + 1]], r02[x1P[x + 2]], r03[x1P[x + 3]]};
                        const int32x4_t q10 = {r10[x0P[x]], r11[x0P[x + 1]], r12[x0P[x + 2]], r13[x0P[x + 3]]};
                        const int32x4_t q11 = {r10[x1P[x]], r11[x1P[x + 1]], r12[x1P[x + 2]], r13[x1P[x + 3]]};
                        float32x4_t v = vmulq_f32(vcvtq_f32_s32(q00), vld1q_f32(w00P + x));
                        v = vfmaq_f32(v, vcvtq_f32_s32(q01), vld1q_f32(w01P + x));
                        v = vfmaq_f32(v, vcvtq_f32_s32(q10), vld1q_f32(w10P + x));
                        v = vfmaq_f32(v, vcvtq_f32_s32(q11), vld1q_f32(w11P + x));
                        vst1_s16(dst + x, vmovn_s32(vcvtaq_s32_f32(v)));
                    }
                    for (; x < W; ++x) {
                        const int16_t* p0 = srcBase + size_t(y0P[x]) * stride;
                        const int16_t* p1 = srcBase + size_t(y1P[x]) * stride;
                        const float v = p0[x0P[x]] * w00P[x] + p0[x1P[x]] * w01P[x] + p1[x0P[x]] * w10P[x] + p1[x1P[x]] * w11P[x];
                        dst[x] = int16_t(roundHalfAway(v));
                    }
                }
                continue;
            }
#endif
            if (nChannels == 1) {
                const int16_t* srcBase = f.channel(srcChannels[0]);
                int16_t* dst = out.channel(dstChannels[0]) + size_t(y) * W;
                for (int x = 0; x < W; ++x) {
                    const int i0 = ixP[x], i1 = ix1P[x];
                    const float a = wxP[x];
                    const float dx = rowDx[size_t(i0)] + a * (rowDx[size_t(i1)] - rowDx[size_t(i0)]);
                    const float dy = rowDy[size_t(i0)] + a * (rowDy[size_t(i1)] - rowDy[size_t(i0)]);
                    const float sx = float(x) + dx, sy = float(y) + dy;
                    if (dstInvalidBase) mark(x, y, sx, sy, hadInvalid);
                    const float fx = clampCoord(sx, wMax);
                    const float fy = clampCoord(sy, hMax);
                    const int x0 = int(fx), y0 = int(fy), x1 = std::min(x0 + 1, W - 1), y1 = std::min(y0 + 1, H - 1);
                    const float ax = fx - float(x0), ay = fy - float(y0);
                    const float w00 = (1.f - ax) * (1.f - ay), w01 = ax * (1.f - ay);
                    const float w10 = (1.f - ax) * ay, w11 = ax * ay;
                    const int16_t* p0 = srcBase + size_t(y0) * W;
                    const int16_t* p1 = srcBase + size_t(y1) * W;
                    dst[x] = int16_t(roundHalfAway(p0[x0] * w00 + p0[x1] * w01 + p1[x0] * w10 + p1[x1] * w11));
                }
            } else {
                for (int x = 0; x < W; ++x) {
                    const int i0 = ixP[x], i1 = ix1P[x];
                    const float a = wxP[x];
                    const float dx = rowDx[size_t(i0)] + a * (rowDx[size_t(i1)] - rowDx[size_t(i0)]);
                    const float dy = rowDy[size_t(i0)] + a * (rowDy[size_t(i1)] - rowDy[size_t(i0)]);
                    const float sx = float(x) + dx, sy = float(y) + dy;
                    if (dstInvalidBase) mark(x, y, sx, sy, hadInvalid);
                    const float fx = clampCoord(sx, wMax);
                    const float fy = clampCoord(sy, hMax);
                    const int x0 = int(fx), y0 = int(fy);
                    const float ax = fx - float(x0), ay = fy - float(y0);
                    x0v[size_t(x)] = x0, x1v[size_t(x)] = std::min(x0 + 1, W - 1);
                    y0v[size_t(x)] = y0, y1v[size_t(x)] = std::min(y0 + 1, H - 1);
                    w00v[size_t(x)] = (1.f - ax) * (1.f - ay);
                    w01v[size_t(x)] = ax * (1.f - ay);
                    w10v[size_t(x)] = (1.f - ax) * ay;
                    w11v[size_t(x)] = ax * ay;
                }
                for (int ci = 0; ci < nChannels; ++ci) {
                    const int16_t* srcBase = f.channel(srcChannels[ci]);
                    int16_t* dst = out.channel(dstChannels[ci]) + size_t(y) * W;
                    for (int x = 0; x < W; ++x) {
                        const int x0 = x0v[size_t(x)], x1 = x1v[size_t(x)];
                        const int16_t* p0 = srcBase + size_t(y0v[size_t(x)]) * W;
                        const int16_t* p1 = srcBase + size_t(y1v[size_t(x)]) * W;
                        dst[x] = int16_t(roundHalfAway(p0[x0] * w00v[size_t(x)] + p0[x1] * w01v[size_t(x)] +
                                                       p1[x0] * w10v[size_t(x)] + p1[x1] * w11v[size_t(x)]));
                    }
                }
            }
        }
        finishChunk(yLo, yHi, hadInvalid);
    });
    finish();
}

void applyShifts(ThreadPool& pool, const Frame& f, const Result& r, Frame& out) {
    applyShifts(pool, f, r, out, Interpolation::Bilinear);
}

void applyShifts(ThreadPool& pool, const Frame& f, const Result& r, Frame& out, Interpolation interpolation) {
    const int W = f.width, H = f.height, C = f.channels;
    out.width = W, out.height = H, out.channels = C;
    out.pixels.resize(size_t(W) * H * C);
    out.gaps.clear();
    out.index = f.index, out.volume = f.volume, out.volumePlane = f.volumePlane, out.path = f.path, out.beam = f.beam;
    out.planeOffsetUm = f.planeOffsetUm, out.qpcStart = f.qpcStart, out.qpcEnd = f.qpcEnd;
    out.stackStep = f.stackStep, out.stepVolume = f.stepVolume, out.stage = f.stage, out.phaseNs = f.phaseNs;
    if (W <= 0 || H <= 0 || C <= 0) {
        out.invalid.clear();
        return;
    }
    ShiftFieldView v;
    v.interpolation = interpolation;
    v.rigid[0] = r.rigid[0], v.rigid[1] = r.rigid[1];
    if (r.bx > 0 && r.by > 0 && r.cx.size() == size_t(r.bx) && r.cy.size() == size_t(r.by) &&
        r.dx.size() >= size_t(r.bx) * size_t(r.by) && r.dy.size() >= size_t(r.bx) * size_t(r.by)) {
        v.bx = r.bx, v.by = r.by, v.block = r.block, v.blockH = r.blockH > 0 ? r.blockH : r.block;
        v.cx = r.cx.data(), v.cy = r.cy.data(), v.dx = r.dx.data(), v.dy = r.dy.data();
    }
    out.invalid.resize(size_t(C) * H * out.invalidRowWords());
    bool anyInvalid = false;
    if (C <= 64) {
        int chs[64];
        for (int c = 0; c < C; ++c) chs[c] = c;
        applyShiftsChannels(pool, f, v, chs, chs, C, out, out.invalid.data(), out.invalidRowWords(), &anyInvalid);
    } else {
        std::vector<int> chs(static_cast<size_t>(C));
        for (int c = 0; c < C; ++c) chs[size_t(c)] = c;
        applyShiftsChannels(pool, f, v, chs.data(), chs.data(), C, out, out.invalid.data(), out.invalidRowWords(), &anyInvalid);
    }
    if (!anyInvalid) out.invalid.clear();
}

// ------------------------------------------------------------------ test image
std::vector<float> testImage(int W, int H, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(0, 1);
    std::vector<float> img(size_t(W) * H, 0.f);
    // Background: a slow gradient and a faint texture.
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            img[size_t(y) * W + x] = float(200 + 100 * std::sin(x * 0.01) * std::cos(y * 0.013) + 40 * std::sin(x * 0.21 + y * 0.17));
    // Cells: 3 - 7 px Gaussian blobs, one per ~250 px^2.
    const int n = W * H / 250;
    for (int k = 0; k < n; ++k) {
        const double cx = u(rng) * W, cy = u(rng) * H, r = 3 + 4 * u(rng), b = 400 + 1600 * u(rng);
        const int R = int(3 * r);
        for (int y = std::max(0, int(cy) - R); y < std::min(H, int(cy) + R + 1); ++y)
            for (int x = std::max(0, int(cx) - R); x < std::min(W, int(cx) + R + 1); ++x)
                img[size_t(y) * W + x] += float(b * std::exp(-((x - cx) * (x - cx) + (y - cy) * (y - cy)) / (2 * r * r)));
    }
    return img;
}

}  // namespace neo2p::core::motion
