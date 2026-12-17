// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
#pragma once

#include "soma.h"
#include "motion_correct.h"
#include "finite_bits.h"

#include <algorithm>
#include <cmath>

namespace neo2p::soma {
using core::motion::ThreadPool;
using Stop = const std::atomic<bool>*;
inline bool stopped(Stop cancel) {
    return cancel && cancel->load(std::memory_order_relaxed);
}
constexpr double pi = 3.14159265358979323846;
inline double sq(double x) {
    return x * x;
}
inline double quantile(std::vector<float>& values, double q) {
    if (values.empty()) return 0;
    const double index = (values.size() - 1) * q;
    const size_t i = size_t(index);
    auto it = values.begin() + i;
    std::nth_element(values.begin(), it, values.end());
    if (i + 1 == values.size() || index == i) return *it;
    return *it + (index - i) * (double(*std::min_element(it + 1, values.end())) - *it);
}

// Coordinates in this layer are crop-relative. y/x distances are in units of the
// user-supplied diameter, so non-square pixels produce elliptical footprints.
struct Field {
    int h, w;
    double dy, dx;
    // Empty for a fully observed movie. Never use an unobserved pixel as a peak, mask or outline.
    std::vector<uint8_t> missing{};
    bool observed(size_t p) const { return missing.empty() || !missing[p]; }
    size_t size() const { return size_t(h) * w; }
    size_t id(int y, int x) const { return size_t(y) * w + x; }
    double radius2(double y, double x) const { return sq(y / dy) + sq(x / dx); }
    double area(double fraction = 1) const {
        // GT-derived equivalent diameters often land exactly on an integer area.
        // Force this one intermediate to round before multiplication by pi, including
        // on the fast-math build, or the integer boundary can shift by one pixel.
        const volatile double ellipse = (.5 * dy) * (.5 * dx);
        return (fraction * pi) * ellipse;
    }
    template <class Fn> void box(double cy, double cx, double radius, Fn fn) const {
        for (int y = std::max(0, int(std::ceil(cy - radius * dy))); y <= std::min(h - 1, int(std::floor(cy + radius * dy))); ++y)
            for (int x = std::max(0, int(std::ceil(cx - radius * dx))); x <= std::min(w - 1, int(std::floor(cx + radius * dx)));
                 ++x)
                fn(y, x, id(y, x));
    }
    template <class Fn> void neighbors(size_t p, Fn fn) const {
        if (p >= size_t(w)) fn(p - w);
        if (p + w < size()) fn(p + w);
        if (p % w) fn(p - 1);
        if (p % w + 1 < size_t(w)) fn(p + 1);
    }
};

struct Peak {
    int y, x;
    float scale;
    double score;
};
struct Radial {
    int y, x;
    double strength;
    double cy = 0, cx = 0;
    std::array<double, 32> radii;
};

std::vector<float> gaussian(const std::vector<float>& image, const Field& f, double sy, double sx, ThreadPool& pool, Stop cancel,
                            bool reflect = false);
std::vector<float> anchoredMean(const std::vector<float>& mean);
bool darkField(const std::vector<float>& anchored, const Field& f, const DetectOptions& o, ThreadPool& pool, Stop cancel);
std::vector<Radial> darkCandidates(const std::vector<float>& anchored, const Field& f, const DetectOptions& o, ThreadPool& pool,
                                   Stop cancel);
void addDark(const std::vector<Radial>& cells, const Field& f, const DetectOptions& o, std::vector<RoiStat>& rows, Stop cancel);

std::vector<Peak> ringPeaks(const std::vector<float>& image, const Field& f, const DetectOptions& o, bool hollow, ThreadPool& pool,
                            Stop cancel);
void addRings(const std::vector<float>& movie, const std::vector<float>& amplitude, const Field& f, const DetectOptions& o,
              const std::vector<Peak>& maxPeaks, const std::vector<Peak>& meanPeaks, std::vector<RoiStat>& rows, ThreadPool& pool,
              Stop cancel);

inline std::vector<size_t> pixels(const RoiStat& r, const Field& f) {
    std::vector<size_t> out(r.ypix.size());
    for (size_t i = 0; i < out.size(); ++i)
        out[i] = f.id(r.ypix[i], r.xpix[i]);
    return out;
}
inline std::array<double, 2> centroid(const RoiStat& r) {
    double y = 0, x = 0;
    for (size_t i = 0; i < r.ypix.size(); ++i)
        y += r.ypix[i], x += r.xpix[i];
    return {y / r.ypix.size(), x / r.ypix.size()};
}
inline RoiStat uniform(const Field& f, const std::vector<size_t>& mask) {
    RoiStat r;
    for (auto p : mask)
        r.ypix.push_back(int(p / f.w)), r.xpix.push_back(int(p % f.w));
    r.lam.assign(mask.size(), float(1. / mask.size()));
    const auto c = centroid(r);
    r.med[0] = int(c[0] + .5);
    r.med[1] = int(c[1] + .5);
    return r;
}
void refine(const std::vector<float>& movie, const SomaEvidence& e, const Field& f, const DetectOptions& o,
            const std::vector<SomaDetectionSeed>& seeds, std::vector<RoiStat>& rows, ThreadPool& pool, Stop cancel);
// Crop-relative masks. The change flags also keep display-only growth from undoing a refined edge.
int refineWand(const SomaEvidence& e, const Field& f, const DetectOptions& o, std::vector<RoiStat>& rows,
               std::vector<uint8_t>& changed, ThreadPool& pool, Stop cancel);
void expand(const Field& f, const DetectOptions& o, size_t nativeCount, std::vector<RoiStat>& rows, Stop cancel,
            const std::vector<uint8_t>& refined = {});

} // namespace neo2p::soma
