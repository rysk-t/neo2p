// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "display.h"
#include "per_thread.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <string>

#include "colormap_data.h"

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__))
#define NEO2P_DISPLAY_AVX2 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace neo2p::core {

int colormapId(const std::string& name) {
    if (name == "hot") return kCmapHot;
    if (name == "viridis") return kCmapViridis;
    if (name == "turbo") return kCmapTurbo;
    if (name == "jet") return kCmapJet;
    if (name == "RdBu" || name == "rdbu") return kCmapRdBu;
    return kCmapNone;
}

const uint8_t* colormapTable(int id) {
    switch (id) {
    case kCmapHot: return cmapdata::kHot;
    case kCmapViridis: return cmapdata::kViridis;
    case kCmapTurbo: return cmapdata::kTurbo;
    case kCmapJet: return cmapdata::kJet;
    case kCmapRdBu: return cmapdata::kRdBu;
    default: return nullptr;
    }
}

void saturationColour(ChannelView& v) {
    if (v.cmap != kCmapNone) {  // a colour the colormap does not end in
        const bool blue = v.cmap == kCmapHot, red = v.cmap == kCmapViridis;
        v.sr = blue ? 0 : 255, v.sg = blue ? 160 : red ? 0 : 255, v.sb = red ? 0 : 255;
        return;
    }
    if (v.r == v.g && v.g == v.b) {  // grey: red
        v.sr = 255, v.sg = 0, v.sb = 0;
        return;
    }
    const int mx = std::max({v.r, v.g, v.b}), mn = std::min({v.r, v.g, v.b});
    v.sr = uint8_t(mx + mn - v.r), v.sg = uint8_t(mx + mn - v.g), v.sb = uint8_t(mx + mn - v.b);
}

namespace {

// Exact division by 255 for all u in [0, 65025] (clamped above 65025 to 255).
inline uint32_t div255(uint32_t u) {
    u = std::min<uint32_t>(u, 65025u);
    return (u + 1u + ((u + 1u) >> 8)) >> 8;
}

#ifdef NEO2P_DISPLAY_AVX2
__attribute__((target("xsave"))) unsigned long long displayXcr0() { return _xgetbv(0); }

bool cpuHasAvx2Display() {
    static const bool has = []() {
        unsigned r[4] = {0, 0, 0, 0};
#if defined(_MSC_VER)
        __cpuid(reinterpret_cast<int*>(r), 1);
#else
        __cpuid(1, r[0], r[1], r[2], r[3]);
#endif
        const bool osxsave = (r[2] >> 27) & 1u;
        if (!osxsave || (displayXcr0() & 6u) != 6u) return false;
#if defined(_MSC_VER)
        __cpuidex(reinterpret_cast<int*>(r), 7, 0);
#else
        __cpuid_count(7, 0, r[0], r[1], r[2], r[3]);
#endif
        return ((r[1] >> 5) & 1u) != 0;
    }();
    return has;
}

__attribute__((target("avx2"))) void renderTile1ChAvx2(const int16_t* __restrict src, uint32_t* __restrict dst, size_t n,
                                                         int lo, int hi, uint32_t scale, const uint32_t* __restrict rgbaLut,
                                                         bool sat, uint32_t satCol) {
    const __m256i vLo = _mm256_set1_epi32(lo);
    const __m256i vHiMinus1 = _mm256_set1_epi32(hi - 1);
    const __m256i vZero = _mm256_setzero_si256();
    const __m256i vScale = _mm256_set1_epi32(int(scale));
    const __m256i v255 = _mm256_set1_epi32(255);
    const __m256i vSatCol = _mm256_set1_epi32(int(satCol));
    const int* lutPtr = reinterpret_cast<const int*>(rgbaLut);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i s8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m256i vv = _mm256_cvtepi16_epi32(s8);
        const __m256i vDiff = _mm256_max_epi32(_mm256_sub_epi32(vv, vLo), vZero);
        const __m256i pEven = _mm256_srli_epi64(_mm256_mul_epu32(vDiff, vScale), 24);
        const __m256i pOdd = _mm256_srli_epi64(_mm256_mul_epu32(_mm256_srli_epi64(vDiff, 32), vScale), 24);
        const __m256i vIdx = _mm256_min_epi32(_mm256_blend_epi32(pEven, _mm256_slli_epi64(pOdd, 32), 0xAA), v255);
        __m256i pix = _mm256_i32gather_epi32(lutPtr, vIdx, 4);
        if (sat) {
            const __m256i mSat = _mm256_cmpgt_epi32(vv, vHiMinus1);
            pix = _mm256_blendv_epi8(pix, vSatCol, mSat);
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), pix);
    }
    for (; i < n; ++i) {
        const int v = src[i];
        if (sat && v >= hi) {
            dst[i] = satCol;
        } else {
            const int64_t diff = std::max<int64_t>(0, int64_t(v) - lo);
            const uint32_t idx = uint32_t(std::min<int64_t>(255, (diff * int64_t(scale)) >> 24));
            dst[i] = rgbaLut[idx];
        }
    }
}

__attribute__((target("avx2"))) inline __m256i div255Avx2(__m256i u) {
    u = _mm256_min_epi32(u, _mm256_set1_epi32(65025));
    const __m256i u1 = _mm256_add_epi32(u, _mm256_set1_epi32(1));
    return _mm256_srli_epi32(_mm256_add_epi32(u1, _mm256_srli_epi32(u1, 8)), 8);
}

struct RenderChFast {
    const int16_t* src;
    int lo, hi;
    uint32_t scale;
    uint32_t r, g, b;
    bool hasLut;
    bool sat;
    uint32_t satCol;
    const uint32_t* cmapPacked;  // 256 entries: 0x00BBGGRR when hasLut is true
};

__attribute__((target("avx2"))) void renderTileMultiChAvx2(const RenderChFast* chans, int nCh, uint32_t* __restrict dst, size_t n) {
    const __m256i vZero = _mm256_setzero_si256();
    const __m256i v255 = _mm256_set1_epi32(255);
    const __m256i vFF = _mm256_set1_epi32(0xFF);
    const __m256i vAlpha = _mm256_set1_epi32(int(0xFF000000u));
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i accR = vZero, accG = vZero, accB = vZero;
        __m256i satMask = vZero, satCol = vZero;
        for (int c = 0; c < nCh; ++c) {
            const RenderChFast& ch = chans[c];
            const __m256i vv = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ch.src + i)));
            const __m256i vDiff = _mm256_max_epi32(_mm256_sub_epi32(vv, _mm256_set1_epi32(ch.lo)), vZero);
            const __m256i vScale = _mm256_set1_epi32(int(ch.scale));
            const __m256i pEven = _mm256_srli_epi64(_mm256_mul_epu32(vDiff, vScale), 24);
            const __m256i pOdd = _mm256_srli_epi64(_mm256_mul_epu32(_mm256_srli_epi64(vDiff, 32), vScale), 24);
            const __m256i vIdx = _mm256_min_epi32(_mm256_blend_epi32(pEven, _mm256_slli_epi64(pOdd, 32), 0xAA), v255);
            if (ch.hasLut) {
                const __m256i rgb = _mm256_i32gather_epi32(reinterpret_cast<const int*>(ch.cmapPacked), vIdx, 4);
                const __m256i er = _mm256_and_si256(rgb, vFF);
                const __m256i eg = _mm256_and_si256(_mm256_srli_epi32(rgb, 8), vFF);
                const __m256i eb = _mm256_and_si256(_mm256_srli_epi32(rgb, 16), vFF);
                accR = _mm256_add_epi32(accR, _mm256_sub_epi32(_mm256_slli_epi32(er, 8), er));
                accG = _mm256_add_epi32(accG, _mm256_sub_epi32(_mm256_slli_epi32(eg, 8), eg));
                accB = _mm256_add_epi32(accB, _mm256_sub_epi32(_mm256_slli_epi32(eb, 8), eb));
            } else {
                accR = _mm256_add_epi32(accR, _mm256_mullo_epi32(vIdx, _mm256_set1_epi32(int(ch.r))));
                accG = _mm256_add_epi32(accG, _mm256_mullo_epi32(vIdx, _mm256_set1_epi32(int(ch.g))));
                accB = _mm256_add_epi32(accB, _mm256_mullo_epi32(vIdx, _mm256_set1_epi32(int(ch.b))));
            }
            if (ch.sat) {
                const __m256i m = _mm256_cmpgt_epi32(vv, _mm256_set1_epi32(ch.hi - 1));
                satMask = _mm256_or_si256(satMask, m);
                satCol = _mm256_blendv_epi8(satCol, _mm256_set1_epi32(int(ch.satCol)), m);
            }
        }
        const __m256i rr = div255Avx2(accR);
        const __m256i gg = _mm256_slli_epi32(div255Avx2(accG), 8);
        const __m256i bb = _mm256_slli_epi32(div255Avx2(accB), 16);
        __m256i pix = _mm256_or_si256(vAlpha, _mm256_or_si256(rr, _mm256_or_si256(gg, bb)));
        pix = _mm256_blendv_epi8(pix, satCol, satMask);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), pix);
    }
    for (; i < n; ++i) {
        uint32_t rr = 0, gg = 0, bb = 0, sCol = 0;
        bool sHit = false;
        for (int c = 0; c < nCh; ++c) {
            const RenderChFast& ch = chans[c];
            const int v = ch.src[i];
            const int64_t diff = std::max<int64_t>(0, int64_t(v) - ch.lo);
            const uint32_t idx = uint32_t(std::min<int64_t>(255, (diff * int64_t(ch.scale)) >> 24));
            if (ch.hasLut) {
                const uint32_t rgb = ch.cmapPacked[idx];
                rr += (rgb & 0xFFu) * 255u;
                gg += ((rgb >> 8) & 0xFFu) * 255u;
                bb += ((rgb >> 16) & 0xFFu) * 255u;
            } else {
                rr += idx * ch.r;
                gg += idx * ch.g;
                bb += idx * ch.b;
            }
            if (ch.sat && v >= ch.hi) sHit = true, sCol = ch.satCol;
        }
        dst[i] = sHit ? sCol : (0xFF000000u | (div255(bb) << 16) | (div255(gg) << 8) | div255(rr));
    }
}

const uint32_t* colormapPackedTable(int id) {
    auto build = [](const uint8_t* t) {
        std::array<uint32_t, 256> a{};
        for (int i = 0; i < 256; ++i)
            a[size_t(i)] = 0xFF000000u | (uint32_t(t[i * 3 + 2]) << 16) | (uint32_t(t[i * 3 + 1]) << 8) | uint32_t(t[i * 3]);
        return a;
    };
    switch (id) {
    case kCmapHot: { static const auto k = build(cmapdata::kHot); return k.data(); }
    case kCmapViridis: { static const auto k = build(cmapdata::kViridis); return k.data(); }
    case kCmapTurbo: { static const auto k = build(cmapdata::kTurbo); return k.data(); }
    case kCmapJet: { static const auto k = build(cmapdata::kJet); return k.data(); }
    case kCmapRdBu: { static const auto k = build(cmapdata::kRdBu); return k.data(); }
    default: return nullptr;
    }
}
#endif

struct RenderRowScratch {
    std::vector<int64_t> sum;
    std::vector<uint32_t> r, g, b, satCol;
    std::vector<uint8_t> satOn;
};

}  // namespace

void renderTile(const Frame& f, const std::vector<ChannelView>& views, int decim, Tile& out) {
    decim = std::max(1, decim);
    const int W = f.width, H = f.height;
    const int ow = W / decim, oh = H / decim;  // a partial block at the edge is dropped
    out.width = ow;
    out.height = oh;
    out.rgba.resize(size_t(ow) * oh);
    if (ow == 0 || oh == 0) return;

    struct Ch {
        const int16_t* src;
        int lo, hi;
        int64_t base, scale, satTop;  // intensity = clamp((sum - base) * scale >> 24, 0, 255)
        uint32_t r, g, b;
        const uint8_t* lut;           // a colormap's table, or null: the ramp to r, g, b
        uint8_t cmap;
        bool sat;
        uint32_t satCol;
    };
    const int n = decim * decim;
    Ch chStack[16];
    std::vector<Ch> chHeap;
    Ch* chans = chStack;
    int nCh = 0;
    bool anySat = false;
    bool smallRange = true;
    for (int c = 0; c < f.channels && c < int(views.size()); ++c) {
        const ChannelView& v = views[size_t(c)];
        if (!v.on) continue;
        const int64_t span = std::max<int64_t>(1, int64_t(v.hi) - int64_t(v.lo));
        if (v.lo < -1000000 || v.lo > 1000000 || v.hi < -1000000 || v.hi > 1000000) smallRange = false;
        const uint32_t satCol = 0xFF000000u | (uint32_t(v.sb) << 16) | (uint32_t(v.sg) << 8) | v.sr;
        anySat |= v.sat;
        const Ch entry{f.channel(c), v.lo, v.hi, int64_t(v.lo) * n, (int64_t(255) << 24) / (span * n), int64_t(v.hi) * n,
                       v.r, v.g, v.b, colormapTable(v.cmap), v.cmap, v.sat, satCol};
        if (nCh < 16 && chHeap.empty()) {
            chStack[nCh++] = entry;
        } else {
            if (chHeap.empty()) chHeap.assign(chStack, chStack + nCh);
            chHeap.push_back(entry);
            chans = chHeap.data();
            nCh = int(chHeap.size());
        }
    }
    const size_t totalPx = size_t(ow) * size_t(oh);
    uint32_t* __restrict dstAll = out.rgba.data();
    if (nCh == 0) {
        std::fill_n(dstAll, totalPx, 0xFF000000u);
        return;
    }

    if (decim == 1) {
        if (nCh == 1) {
            const Ch& ch = chans[0];
            uint32_t rgbaLut[256];
            if (ch.lut) {
                for (int i = 0; i < 256; ++i)
                    rgbaLut[i] = 0xFF000000u | (uint32_t(ch.lut[i * 3 + 2]) << 16) | (uint32_t(ch.lut[i * 3 + 1]) << 8) | ch.lut[i * 3];
            } else {
                for (uint32_t i = 0; i < 256; ++i)
                    rgbaLut[i] = 0xFF000000u | (div255(i * ch.b) << 16) | (div255(i * ch.g) << 8) | div255(i * ch.r);
            }
#ifdef NEO2P_DISPLAY_AVX2
            if (smallRange && ch.scale >= 0 && ch.scale <= int64_t(0xFFFFFFFFu) && cpuHasAvx2Display()) {
                renderTile1ChAvx2(ch.src, dstAll, totalPx, ch.lo, ch.hi, uint32_t(ch.scale), rgbaLut, ch.sat, ch.satCol);
                return;
            }
#endif
            const int16_t* __restrict src = ch.src;
            for (size_t i = 0; i < totalPx; ++i) {
                const int v = src[i];
                if (ch.sat && v >= ch.hi) {
                    dstAll[i] = ch.satCol;
                } else {
                    const int64_t t = (int64_t(v) - ch.base) * ch.scale >> 24;
                    dstAll[i] = rgbaLut[size_t(std::clamp<int64_t>(t, 0, 255))];
                }
            }
            return;
        }
#ifdef NEO2P_DISPLAY_AVX2
        if (smallRange && nCh <= 16 && cpuHasAvx2Display()) {
            bool okScale = true;
            RenderChFast fast[16];
            for (int c = 0; c < nCh; ++c) {
                const Ch& ch = chans[c];
                if (ch.scale < 0 || ch.scale > int64_t(0xFFFFFFFFu)) { okScale = false; break; }
                const uint32_t* packed = ch.lut ? colormapPackedTable(ch.cmap) : nullptr;
                if (ch.lut && !packed) { okScale = false; break; }
                fast[c] = {ch.src, ch.lo, ch.hi, uint32_t(ch.scale), ch.r, ch.g, ch.b, ch.lut != nullptr, ch.sat, ch.satCol, packed};
            }
            if (okScale) {
                renderTileMultiChAvx2(fast, nCh, dstAll, totalPx);
                return;
            }
        }
#endif
        for (size_t i = 0; i < totalPx; ++i) {
            uint32_t rr = 0, gg = 0, bb = 0, sCol = 0;
            bool sHit = false;
            for (int c = 0; c < nCh; ++c) {
                const Ch& ch = chans[c];
                const int v = ch.src[i];
                const int64_t t = (int64_t(v) - ch.base) * ch.scale >> 24;
                const uint32_t idx = uint32_t(std::clamp<int64_t>(t, 0, 255));
                if (ch.lut) {
                    const uint8_t* e = ch.lut + size_t(idx) * 3;
                    rr += uint32_t(e[0]) * 255u;
                    gg += uint32_t(e[1]) * 255u;
                    bb += uint32_t(e[2]) * 255u;
                } else {
                    rr += idx * ch.r;
                    gg += idx * ch.g;
                    bb += idx * ch.b;
                }
                if (ch.sat && v >= ch.hi) sHit = true, sCol = ch.satCol;
            }
            dstAll[i] = sHit ? sCol : (0xFF000000u | (div255(bb) << 16) | (div255(gg) << 8) | div255(rr));
        }
        return;
    }

    // decim > 1: reuse thread-local row buffers and fuse saturation with the computed block sums.
    const size_t nw = size_t(ow);
    NEO2P_THREAD_LOCAL(RenderRowScratch, scratch);
    scratch.sum.resize(nw);
    scratch.r.resize(nw);
    scratch.g.resize(nw);
    scratch.b.resize(nw);
    if (anySat) {
        scratch.satOn.resize(nw);
        scratch.satCol.resize(nw);
    }
    int64_t* __restrict sum = scratch.sum.data();
    uint32_t* __restrict r = scratch.r.data();
    uint32_t* __restrict g = scratch.g.data();
    uint32_t* __restrict b = scratch.b.data();
    uint8_t* __restrict satOn = anySat ? scratch.satOn.data() : nullptr;
    uint32_t* __restrict satColRow = anySat ? scratch.satCol.data() : nullptr;

    for (int oy = 0; oy < oh; ++oy) {
        std::fill_n(r, nw, 0u);
        std::fill_n(g, nw, 0u);
        std::fill_n(b, nw, 0u);
        if (anySat) std::fill_n(satOn, nw, uint8_t(0));
        for (int c = 0; c < nCh; ++c) {
            const Ch& ch = chans[c];
            const int16_t* s0 = ch.src + size_t(oy) * decim * W;
            std::fill_n(sum, nw, 0);
            for (int dy = 0; dy < decim; ++dy) {
                const int16_t* __restrict s = s0 + size_t(dy) * W;
                for (int ox = 0; ox < ow; ++ox) {
                    int64_t acc = 0;
                    const int x0 = ox * decim;
                    for (int dx = 0; dx < decim; ++dx) acc += s[x0 + dx];
                    sum[ox] += acc;
                }
            }
            if (ch.lut) {
                for (int ox = 0; ox < ow; ++ox) {
                    const int64_t t = (int64_t(sum[ox]) - ch.base) * ch.scale >> 24;
                    const uint8_t* e = ch.lut + size_t(std::clamp<int64_t>(t, 0, 255)) * 3;
                    r[ox] += uint32_t(e[0]) * 255u;
                    g[ox] += uint32_t(e[1]) * 255u;
                    b[ox] += uint32_t(e[2]) * 255u;
                }
            } else {
                for (int ox = 0; ox < ow; ++ox) {
                    const int64_t t = (int64_t(sum[ox]) - ch.base) * ch.scale >> 24;
                    const uint32_t i = uint32_t(std::clamp<int64_t>(t, 0, 255));
                    r[ox] += i * ch.r;
                    g[ox] += i * ch.g;
                    b[ox] += i * ch.b;
                }
            }
            if (ch.sat) {
                for (int ox = 0; ox < ow; ++ox)
                    if (int64_t(sum[ox]) >= ch.satTop) satOn[ox] = 1, satColRow[ox] = ch.satCol;
            }
        }
        uint32_t* __restrict dst = dstAll + size_t(oy) * ow;
        if (anySat) {
            for (int ox = 0; ox < ow; ++ox)
                dst[ox] = satOn[ox] ? satColRow[ox] : (0xFF000000u | (div255(b[ox]) << 16) | (div255(g[ox]) << 8) | div255(r[ox]));
        } else {
            for (int ox = 0; ox < ow; ++ox)
                dst[ox] = 0xFF000000u | (div255(b[ox]) << 16) | (div255(g[ox]) << 8) | div255(r[ox]);
        }
    }
}

void autoWindow(const Frame& f, int c, ChannelView& v, double loPct, double hiPct) {
    if (c < 0 || c >= f.channels) return;
    const size_t N = size_t(f.width) * f.height;
    const size_t step = std::max<size_t>(1, N / 65536);  // ~64 k samples is plenty for percentiles
    std::vector<int16_t> s;
    s.reserve(N / step + 1);
    const int16_t* p = f.channel(c);
    for (size_t i = 0; i < N; i += step) s.push_back(p[i]);
    if (s.empty()) return;
    auto at = [&](double pct) {
        size_t k = size_t(std::clamp(pct, 0.0, 100.0) / 100.0 * double(s.size() - 1));
        std::nth_element(s.begin(), s.begin() + std::ptrdiff_t(k), s.end());
        return int(s[k]);
    };
    v.lo = at(loPct);
    v.hi = std::max(v.lo + 1, at(hiPct));
}

bool lutColour(const std::string& name, uint8_t rgb[3]) {
    if (const uint8_t* t = colormapTable(colormapId(name))) {  // a colormap: its colour at 3/4 (histograms, labels)
        rgb[0] = t[192 * 3], rgb[1] = t[192 * 3 + 1], rgb[2] = t[192 * 3 + 2];
        return true;
    }
    struct Named {
        const char* name;
        uint8_t r, g, b;
    };
    static const Named named[] = {{"grey", 255, 255, 255},  {"gray", 255, 255, 255}, {"white", 255, 255, 255},
                                  {"green", 0, 255, 0},     {"magenta", 255, 0, 255}, {"red", 255, 0, 0},
                                  {"blue", 0, 90, 255},     {"cyan", 0, 255, 255},   {"yellow", 255, 255, 0}};
    for (const Named& n : named)
        if (name == n.name) {
            rgb[0] = n.r, rgb[1] = n.g, rgb[2] = n.b;
            return true;
        }
    if (name.size() == 7 && name[0] == '#') {
        try {
            const unsigned long v = std::stoul(name.substr(1), nullptr, 16);
            rgb[0] = uint8_t(v >> 16), rgb[1] = uint8_t(v >> 8), rgb[2] = uint8_t(v);
            return true;
        } catch (...) {
        }
    }
    return false;
}

}  // namespace neo2p::core

namespace neo2p::core::view {

static inline uint32_t lerp(uint32_t a, uint32_t b, uint32_t t) {  // t in 0..256
    // Two independent 16-bit lanes; 255*256+128 fits, so no carry crosses a lane.
    const uint32_t mask = 0x00FF00FFu, round = 0x00800080u;
    const uint32_t rb = (((a & mask) * (256 - t) + (b & mask) * t + round) >> 8) & mask;
    const uint32_t ga = ((((a >> 8) & mask) * (256 - t) + ((b >> 8) & mask) * t + round) & 0xFF00FF00u);
    return rb | ga;
}

template<int Lines> static void shrinkRow(const uint32_t* src, int w, uint32_t* dst) {
    for (int x = 0; x < w; ++x) {
        uint32_t acc[4] = {};
        for (int y = 0; y < Lines; ++y) {
            const uint32_t v = src[size_t(y) * w + x];
            for (int c = 0; c < 4; ++c) acc[c] += (v >> (8 * c)) & 0xFF;
        }
        uint32_t v = 0;
        for (int c = 0; c < 4; ++c) v |= ((acc[c] + uint32_t(Lines) / 2) / uint32_t(Lines)) << (8 * c);
        dst[x] = v;
    }
}

void prepare(const Frame& f, const Tile& tile, int outH, const Options& o, std::vector<uint32_t>& out) {
    const int W = tile.width, H = tile.height;
    if (W <= 0 || H <= 0 || outH <= 0 || f.width != W || f.height != H) {
        out.assign(size_t(std::max(W, 0)) * size_t(std::max(outH, 0)), 0xFF000000u);
        return;
    }
    out.resize(size_t(W) * size_t(outH)); // every valid output pixel is overwritten
    // x raw: the source rows with the filled pixels painted over.
    const uint32_t* src = tile.rgba.data();
    std::vector<uint32_t> marked;
    if (o.xRaw && !f.gaps.empty()) {
        marked = tile.rgba;
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                if (f.isGap(x, y)) marked[size_t(y) * W + x] = o.gapColour;
        src = marked.data();
    }
    if (outH == H) {
        std::copy_n(src, size_t(W) * H, out.data());
        return;
    }
    const double scale = double(H) / double(outH);
    for (int oy = 0; oy < outH; ++oy) {
        uint32_t* d = &out[size_t(oy) * W];
        if (o.yRaw) {
            const int sy = std::min(H - 1, int((oy + 0.5) * scale));
            std::copy(src + size_t(sy) * W, src + size_t(sy + 1) * W, d);
        } else if (outH >= H) {
            // Linear between the two nearest line centres.
            const double sy = std::clamp((oy + 0.5) * scale - 0.5, 0.0, double(H - 1));
            const int y0 = int(sy), y1 = std::min(H - 1, y0 + 1);
            const uint32_t t = uint32_t(std::lround((sy - y0) * 256));
            const uint32_t* a = src + size_t(y0) * W;
            const uint32_t* b = src + size_t(y1) * W;
            for (int x = 0; x < W; ++x) d[x] = lerp(a[x], b[x], t);
        } else {
            // Shrinking: the mean of the lines under this row.
            const int y0 = int(oy * scale), y1 = std::max(y0 + 1, std::min(H, int((oy + 1) * scale)));
            const int n = y1 - y0;
            // Common screen reductions: the same integer box mean, with a fixed divisor.
            switch (n) {
#define SHRINK(K) case K: shrinkRow<K>(src + size_t(y0) * W, W, d); continue
            SHRINK(1); SHRINK(2); SHRINK(3); SHRINK(4);
            SHRINK(5); SHRINK(6); SHRINK(7); SHRINK(8);
#undef SHRINK
            }
            for (int x = 0; x < W; ++x) {
                uint32_t acc[4] = {};
                for (int y = y0; y < y1; ++y) {
                    const uint32_t v = src[size_t(y) * W + x];
                    for (int c = 0; c < 4; ++c) acc[c] += (v >> (8 * c)) & 0xFF;
                }
                uint32_t v = 0;
                for (int c = 0; c < 4; ++c) v |= ((acc[c] + uint32_t(n) / 2) / uint32_t(n)) << (8 * c);
                d[x] = v;
            }
        }
    }
}

}  // namespace neo2p::core::view
