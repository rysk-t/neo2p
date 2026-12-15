// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
// Pooled transient centers for the neoSoma detector.
// Inputs are binned frames and the noise estimate already computed by neoSoma.
#pragma once
#include "finite_bits.h"
#include "motion_correct.h"
#include "soma.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace neo2p::pooled {
using neo2p::SomaEvidence;
using neo2p::core::finiteBits;
using neo2p::core::motion::ThreadPool;

struct Point {
    int y, x;
    double value;
};

// Mirror for the square boxes, reflect for the final Gaussian (OpenCV and SciPy defaults).
inline int mirror(int k, int n) {
    if (n == 1) return 0;
    const int period = 2 * (n - 1);
    k %= period;
    if (k < 0) k += period;
    return k < n ? k : period - k;
}
inline int reflect(int k, int n) {
    k %= 2 * n;
    if (k < 0) k += 2 * n;
    return k < n ? k : 2 * n - k - 1;
}

inline void smooth(std::vector<double>& data, int h, int w, double sigma) {
    const int r = int(4 * sigma + .5);
    std::vector<double> kernel(2 * r + 1), other(data.size());
    double sum = 0;
    for (int j = -r; j <= r; ++j)
        sum += kernel[j + r] = std::exp(-.5 * j * j / (sigma * sigma));
    for (double& v : kernel)
        v /= sum;
    for (int axis = 0; axis < 2; ++axis) {
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                double s = 0;
                for (int j = -r; j <= r; ++j) {
                    const int yy = axis == 0 ? reflect(y + j, h) : y;
                    const int xx = axis == 1 ? reflect(x + j, w) : x;
                    s += kernel[j + r] * data[size_t(yy) * w + xx];
                }
                other[size_t(y) * w + x] = s;
            }
        data.swap(other);
    }
}

// Split time once per worker. The halo of up to 32 frames initializes each rolling mean.
// Only 2D work buffers are needed, even for long movies.
inline std::vector<double> energy(const std::vector<float>& movie, const SomaEvidence& e, double d, int threads,
                                  const std::atomic<bool>* cancel = nullptr) {
    const int h = e.height, w = e.width, nt = e.bins;
    const size_t pixels = size_t(h) * w;
    const int outer = int(std::floor(.9 * d));
    const int paddedW = w + 2 * outer, paddedH = h + 2 * outer;
    const size_t stride = size_t(paddedW) + 1;
    const int r[2] = {int(std::floor(.3 * d)), int(std::floor(.5 * d))};
    const int L = 2 * outer + 1;
    std::array<double, 2> normalization{};
    for (int k = 0; k < 2; ++k) {
        const int l = 2 * r[k] + 1;
        normalization[k] = l / std::sqrt(1. - double(l * l) / (L * L));
    }
    std::vector<float> noise(pixels);
    for (size_t p = 0; p < pixels; ++p)
        noise[p] = e.meanNoise[p] * std::sqrt(float(std::max(1, e.samples[p])));
    std::vector<int> column(paddedW);
    for (int j = 0; j < paddedW; ++j)
        column[j] = mirror(j - outer, w);
    // One time slice needs roughly 40 bytes per pixel, plus the box halo. Bound scratch
    // memory on large fields even when the caller asks for all logical processors.
    const int memoryLimit = int(std::max<size_t>(1, (256u << 20) / (40 * pixels)));
    const int jobs = std::min({nt, memoryLimit, threads > 0 ? threads : 2, 4});
    const auto stopped = [&] { return cancel && cancel->load(std::memory_order_relaxed); };
    std::vector<std::array<std::vector<double>, 2>> partial(jobs);
    ThreadPool pool(jobs);
    pool.run(jobs, [&](int job) {
        const int first = int(int64_t(nt) * job / jobs), stop = int(int64_t(nt) * (job + 1) / jobs);
        auto& sums = partial[job];
        for (auto& s : sums)
            s.resize(pixels);
        std::vector<double> total(pixels), table(stride * (size_t(paddedH) + 1));
        std::vector<int> count(pixels);
        std::vector<float> z(pixels);
        const auto update = [&](int t, int sign) {
            if (t < 0 || t >= nt || stopped()) return;
            const float* a = movie.data() + size_t(t) * pixels;
            for (size_t p = 0; p < pixels; ++p)
                if (finiteBits(a[p])) {
                    total[p] += sign * double(a[p]);
                    count[p] += sign;
                }
        };
        for (int dt = 2; dt <= 32; ++dt) {
            update(first - dt, 1);
            update(first + dt, 1);
        }
        for (int t = first; t < stop && !stopped(); ++t) {
            const float* frame = movie.data() + size_t(t) * pixels;
            for (size_t p = 0; p < pixels; ++p) {
                // Missing observations contribute their local temporal baseline.
                const float diff = count[p] && finiteBits(frame[p]) ? float(frame[p] - total[p] / count[p]) : 0.f;
                z[p] = noise[p] > 0 ? std::clamp(diff / noise[p], -10.f, 10.f) : 0.f;
            }
            for (int y = 0; y < paddedH; ++y) {
                const float* line = z.data() + size_t(mirror(y - outer, h)) * w;
                double* row = table.data() + size_t(y + 1) * stride;
                const double* prev = row - stride;
                double sum = 0;
                for (int x = 0; x < paddedW; ++x) {
                    sum += line[column[x]];
                    row[x + 1] = prev[x + 1] + sum;
                }
            }
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const size_t p = size_t(y) * w + x;
                    const auto box = [&](int a) {
                        const size_t tl = size_t(y + outer - a) * stride + x + outer - a;
                        const int width = 2 * a + 1;
                        const size_t bl = tl + stride * width;
                        return float(((table[bl + width] - table[bl]) - (table[tl + width] - table[tl])) / (width * width));
                    };
                    const float ring = box(outer);
                    for (int k = 0; k < 2; ++k) {
                        const float delta = float((box(r[k]) - ring) * normalization[k]);
                        const float excess = std::max(0.f, delta - 3.5f);
                        sums[k][p] += excess * excess;
                    }
                }
            }
            update(t - 32, -1);
            update(t - 1, 1);
            update(t + 2, -1);
            update(t + 33, 1);
        }
    });
    if (stopped()) return {};
    std::vector<double> out(pixels);
    for (int k = 0; k < 2; ++k) {
        for (size_t p = 0; p < pixels; ++p) {
            double v = 0;
            for (const auto& a : partial)
                v += a[k][p];
            out[p] = std::max(out[p], std::sqrt(v));
        }
    }
    smooth(out, h, w, std::max(.7, .08 * d));
    return out;
}

// A common threshold selects transient peaks and estimates how much of the field is active.
// The initial 0.30 * area / d^2 proposal count remains unchanged for the reference mode.
struct Budget {
    double minimum = 0;
    size_t maxActivity = 0;
};

inline Budget activityBudget(const std::vector<double>& image, const SomaEvidence& e, double d, double multiplier = 1) {
    const double minimum = .6 * std::sqrt(double(e.bins)) * multiplier;
    size_t valid = 0, active = 0;
    for (size_t p = 0; p < image.size(); ++p) {
        if (e.samples[p] < 4 || !finiteBits(image[p])) continue;
        ++valid;
        if (image[p] >= minimum) ++active;
    }
    if (active == 0) return {minimum, 0};
    const double coverage = double(active) / double(valid);
    const double limit = .30 * double(valid) / (d * d) * std::sqrt(coverage);
    return {minimum, std::max<size_t>(1, size_t(std::round(limit)))};
}

inline std::vector<Point> candidates(const std::vector<double>& image, const SomaEvidence& e, double d, double minimum = 0) {
    const int h = e.height, w = e.width, r = std::max(1, int(.2 * d));
    std::vector<Point> points;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const size_t p = size_t(y) * w + x;
            const double v = image[p];
            if (e.samples[p] < 4 || !(v > 0) || !finiteBits(v) || v < minimum) continue;
            bool peak = true;
            for (int yy = std::max(0, y - r); yy <= std::min(h - 1, y + r) && peak; ++yy)
                for (int xx = std::max(0, x - r); xx <= std::min(w - 1, x + r); ++xx) {
                    const size_t q = size_t(yy) * w + xx;
                    if (e.samples[q] >= 4 && (image[q] > v || (image[q] == v && q < p))) {
                        peak = false;
                        break;
                    }
                }
            if (peak) points.push_back({y, x, v});
        }
    std::stable_sort(points.begin(), points.end(), [](const Point& a, const Point& b) { return a.value > b.value; });
    const size_t cap = std::max<size_t>(1, size_t(std::round(.30 * h * w / (d * d))));
    if (points.size() > cap) points.resize(cap);
    return points;
}
} // namespace neo2p::pooled
