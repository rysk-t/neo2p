// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// Colorbar tick selection, colormap LUT helpers, and transparent RGBA PNG layout (no ImGui dependency).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace neo2p::colorbar {

inline const uint8_t* grayLut() {
    static const std::vector<uint8_t> lut = [] {
        std::vector<uint8_t> v(256 * 3);
        for (int i = 0; i < 256; ++i) {
            v[size_t(i) * 3] = uint8_t(i);
            v[size_t(i) * 3 + 1] = uint8_t(i);
            v[size_t(i) * 3 + 2] = uint8_t(i);
        }
        return v;
    }();
    return lut.data();
}

inline const uint8_t* grayRevLut() {
    static const std::vector<uint8_t> lut = [] {
        std::vector<uint8_t> v(256 * 3);
        for (int i = 0; i < 256; ++i) {
            const uint8_t g = uint8_t(255 - i);
            v[size_t(i) * 3] = g;
            v[size_t(i) * 3 + 1] = g;
            v[size_t(i) * 3 + 2] = g;
        }
        return v;
    }();
    return lut.data();
}

inline void sampleLut(const uint8_t* lut256, double t, uint8_t& r, uint8_t& g, uint8_t& b) {
    if (!lut256) lut256 = grayLut();
    const double u = std::isfinite(t) ? std::clamp(t, 0.0, 1.0) : 0.0;
    const size_t idx = size_t(std::clamp(int(std::lround(u * 255.0)), 0, 255)) * 3;
    r = lut256[idx];
    g = lut256[idx + 1];
    b = lut256[idx + 2];
}

struct Tick {
    double value = 0;
    std::string label;
};

inline std::string formatTick(double v, double span) {
    if (!std::isfinite(v)) return "";
    if (std::fabs(v) <= 1e-12 * std::max(1.0, span)) v = 0.0;
    if (v == 0.0) v = 0.0;
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.4g", v);
    return buf;
}

inline std::vector<Tick> ticks(double lo, double hi, int maxTicks = 6, bool symmetric = false) {
    if (!std::isfinite(lo) || !std::isfinite(hi)) return {};
    if (hi <= lo) return {{lo, formatTick(lo, 1.0)}};
    maxTicks = std::clamp(maxTicks, 2, 7);
    const double span = hi - lo;
    if (symmetric && lo < 0 && hi > 0 && std::fabs(lo + hi) <= 1e-6 * span) {
        const double m = 0.5 * span;
        std::vector<double> vals;
        if (maxTicks >= 5) vals = {-m, -0.5 * m, 0.0, 0.5 * m, m};
        else if (maxTicks >= 3) vals = {-m, 0.0, m};
        else vals = {-m, m};
        std::vector<Tick> out;
        out.reserve(vals.size());
        for (double v : vals) out.push_back({v, formatTick(v, span)});
        return out;
    }

    const int baseExp = int(std::floor(std::log10(span)));
    int bestCount = 0;
    double bestStep = 0.0, bestFirst = 0.0;
    for (int e = baseExp - 2; e <= baseExp + 1; ++e) {
        const double pow10 = std::pow(10.0, double(e));
        for (double mult : {1.0, 2.0, 5.0}) {
            const double step = mult * pow10;
            if (!(step > 0.0) || !std::isfinite(step)) continue;
            const double first = std::ceil(lo / step - 1e-9) * step;
            const double last = std::floor(hi / step + 1e-9) * step;
            if (last < first - 1e-9 * step) continue;
            const int count = int(std::llround((last - first) / step)) + 1;
            if (count >= 2 && count <= maxTicks) {
                if (count > bestCount || (count == bestCount && step < bestStep)) {
                    bestCount = count;
                    bestStep = step;
                    bestFirst = first;
                }
            }
        }
    }

    std::vector<Tick> out;
    if (bestCount >= 2) {
        out.reserve(size_t(bestCount));
        for (int i = 0; i < bestCount; ++i) {
            double v = bestFirst + double(i) * bestStep;
            if (v < lo && lo - v <= 1e-8 * bestStep) v = lo;
            if (v > hi && v - hi <= 1e-8 * bestStep) v = hi;
            v = std::clamp(v, lo, hi);
            if (std::fabs(v) <= 1e-12 * std::max(1.0, span)) v = 0.0;
            out.push_back({v, formatTick(v, span)});
        }
        return out;
    }

    out.push_back({lo, formatTick(lo, span)});
    out.push_back({hi, formatTick(hi, span)});
    return out;
}

inline uint32_t nextUtf8(const char*& p, const char* end) {
    if (!p || p >= end) return 0;
    const unsigned char c0 = static_cast<unsigned char>(*p++);
    if (c0 < 0x80) return c0;
    if ((c0 & 0xE0) == 0xC0) {
        if (p < end && (static_cast<unsigned char>(*p) & 0xC0) == 0x80) {
            const unsigned char c1 = static_cast<unsigned char>(*p++);
            return (uint32_t(c0 & 0x1F) << 6) | uint32_t(c1 & 0x3F);
        }
        return 0xFFFD;
    }
    if ((c0 & 0xF0) == 0xE0) {
        if (p + 1 < end && (static_cast<unsigned char>(p[0]) & 0xC0) == 0x80 &&
            (static_cast<unsigned char>(p[1]) & 0xC0) == 0x80) {
            const unsigned char c1 = static_cast<unsigned char>(*p++);
            const unsigned char c2 = static_cast<unsigned char>(*p++);
            return (uint32_t(c0 & 0x0F) << 12) | (uint32_t(c1 & 0x3F) << 6) | uint32_t(c2 & 0x3F);
        }
        return 0xFFFD;
    }
    if ((c0 & 0xF8) == 0xF0) {
        if (p + 2 < end && (static_cast<unsigned char>(p[0]) & 0xC0) == 0x80 &&
            (static_cast<unsigned char>(p[1]) & 0xC0) == 0x80 &&
            (static_cast<unsigned char>(p[2]) & 0xC0) == 0x80) {
            const unsigned char c1 = static_cast<unsigned char>(*p++);
            const unsigned char c2 = static_cast<unsigned char>(*p++);
            const unsigned char c3 = static_cast<unsigned char>(*p++);
            return (uint32_t(c0 & 0x07) << 18) | (uint32_t(c1 & 0x3F) << 12) |
                   (uint32_t(c2 & 0x3F) << 6) | uint32_t(c3 & 0x3F);
        }
        return 0xFFFD;
    }
    return 0xFFFD;
}

struct AlphaBitmap {
    int w = 0, h = 0;
    std::vector<uint8_t> alpha;
};

template <class RasterizeFn>
inline bool renderRgba(double lo, double hi, const uint8_t* lut256, const std::string& label, bool whiteText,
                       bool symmetric, float digitMidY, int lineH, RasterizeFn&& rasterizeText,
                       std::vector<uint8_t>& rgba, int& outW, int& outH, int barW = 36, int barH = 512) {
    if (!std::isfinite(lo) || !std::isfinite(hi) || barW <= 4 || barH <= 4 || lineH <= 0) return false;
    if (!lut256) lut256 = grayLut();

    const std::vector<Tick> ts = ticks(lo, hi, symmetric ? 5 : 6, symmetric);
    std::vector<AlphaBitmap> tickBmps;
    tickBmps.reserve(ts.size());
    int maxTickW = 0;
    for (const Tick& t : ts) {
        AlphaBitmap b = rasterizeText(t.label);
        maxTickW = std::max(maxTickW, b.w);
        tickBmps.push_back(std::move(b));
    }

    AlphaBitmap titleBmp;
    if (!label.empty()) titleBmp = rasterizeText(label);
    const bool hasTitle = !label.empty() && titleBmp.w > 0 && titleBmp.h > 0;

    constexpr int pad = 16;
    constexpr int border = 2;
    constexpr int tickLen = 8;
    constexpr int tickThick = 2;
    constexpr int gapText = 8;
    constexpr int gapTitle = 14;
    const int topPad = std::max(pad, int(std::ceil(lineH * 0.65)));
    const int botPad = topPad;

    const int barX = pad;
    int barY = topPad;
    if (hasTitle) {
        outH = std::max(topPad + barH + botPad, titleBmp.w + 2 * pad);
        barY = std::max(topPad, (outH - barH) / 2);
        outW = pad + barW + tickLen + gapText + maxTickW + gapTitle + titleBmp.h + pad;
    } else {
        outH = topPad + barH + botPad;
        outW = pad + barW + tickLen + gapText + maxTickW + pad;
    }

    rgba.assign(size_t(outW) * size_t(outH) * 4, 0);
    const uint8_t ink = whiteText ? 255 : 0;

    const auto setOpaque = [&](int x, int y, uint8_t r, uint8_t g, uint8_t b) {
        if (x < 0 || x >= outW || y < 0 || y >= outH) return;
        uint8_t* dst = &rgba[(size_t(y) * size_t(outW) + size_t(x)) * 4];
        dst[0] = r;
        dst[1] = g;
        dst[2] = b;
        dst[3] = 255;
    };
    const auto blendInk = [&](int x, int y, uint8_t a) {
        if (a == 0 || x < 0 || x >= outW || y < 0 || y >= outH) return;
        uint8_t* dst = &rgba[(size_t(y) * size_t(outW) + size_t(x)) * 4];
        if (dst[3] == 0) {
            dst[0] = ink;
            dst[1] = ink;
            dst[2] = ink;
            dst[3] = a;
        } else {
            const uint32_t inv = 255u - a;
            dst[0] = uint8_t((uint32_t(ink) * a + dst[0] * inv + 127u) / 255u);
            dst[1] = uint8_t((uint32_t(ink) * a + dst[1] * inv + 127u) / 255u);
            dst[2] = uint8_t((uint32_t(ink) * a + dst[2] * inv + 127u) / 255u);
            dst[3] = uint8_t(a + (dst[3] * inv + 127u) / 255u);
        }
    };

    // Border rectangle around the bar
    for (int y = barY; y < barY + barH; ++y) {
        for (int x = barX; x < barX + barW; ++x) {
            if (x < barX + border || x >= barX + barW - border || y < barY + border || y >= barY + barH - border)
                setOpaque(x, y, ink, ink, ink);
        }
    }

    // Smooth vertical colormap gradient inside the border
    const int innerH = barH - 2 * border;
    for (int iy = 0; iy < innerH; ++iy) {
        const double t = innerH > 1 ? 1.0 - double(iy) / double(innerH - 1) : 0.5;
        uint8_t r = 0, g = 0, b = 0;
        sampleLut(lut256, t, r, g, b);
        const int y = barY + border + iy;
        for (int x = barX + border; x < barX + barW - border; ++x) setOpaque(x, y, r, g, b);
    }

    // Ticks and horizontal tick labels
    for (size_t k = 0; k < ts.size(); ++k) {
        const double t = hi > lo ? std::clamp((ts[k].value - lo) / (hi - lo), 0.0, 1.0) : 0.5;
        const int ty = barY + border + int(std::lround((1.0 - t) * double(innerH - 1)));
        const int tickTop = ty - tickThick / 2;
        for (int dy = 0; dy < tickThick; ++dy)
            for (int dx = 0; dx < tickLen; ++dx) setOpaque(barX + barW + dx, tickTop + dy, ink, ink, ink);

        const AlphaBitmap& b = tickBmps[k];
        if (b.w <= 0 || b.h <= 0 || int(b.alpha.size()) < b.w * b.h) continue;
        const int lx = barX + barW + tickLen + gapText;
        const int ly = int(std::lround(double(ty) - double(digitMidY)));
        for (int y = 0; y < b.h; ++y)
            for (int x = 0; x < b.w; ++x) blendInk(lx + x, ly + y, b.alpha[size_t(y) * size_t(b.w) + size_t(x)]);
    }

    // Vertical label (rotated 90 deg CCW on the right)
    if (hasTitle && int(titleBmp.alpha.size()) >= titleBmp.w * titleBmp.h) {
        const int titleX = barX + barW + tickLen + gapText + maxTickW + gapTitle;
        const int titleTopY = barY + (barH - titleBmp.w) / 2;
        for (int y = 0; y < titleBmp.h; ++y)
            for (int x = 0; x < titleBmp.w; ++x)
                blendInk(titleX + y, titleTopY + (titleBmp.w - 1 - x), titleBmp.alpha[size_t(y) * size_t(titleBmp.w) + size_t(x)]);
    }

    return true;
}

}  // namespace neo2p::colorbar
