// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "cnn/project.h"
#include "finite_bits.h"
#include "motion_correct.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace neo2p::cnn {
namespace {

using Plane = std::vector<float>;
using Planes = Plane[inputs];

// Divisors at the edge count only pixels in the image. Compute a stripe of a box
// mean without making an expanded copy of the movie or truncating at stripe edges.
void box(const float* a, int h, int w, int r, int first, int end, float* dst, std::vector<double>& col) {
    col.assign(w, 0.);
    auto change = [&](int y, double sign) {
        const auto* row = a + size_t(y) * w;
        for (int x = 0; x < w; ++x) col[x] += row[x] * sign;
    };
    for (int y = std::max(0, first - r); y < std::min(h, first + r); ++y) change(y, 1.);
    for (int y = first; y < end; ++y) {
        if (y + r < h) change(y + r, 1.);
        const int ny = std::min(h, y + r + 1) - std::max(0, y - r);
        double sum = std::accumulate(col.begin(), col.begin() + std::min(w, r), 0.);
        for (int x = 0; x < w; ++x) {
            if (x + r < w) sum += col[x + r];
            const int nx = std::min(w, x + r + 1) - std::max(0, x - r);
            *dst++ = float(sum / (nx * ny));
            if (x >= r) sum -= col[x - r];
        }
        if (y >= r) change(y - r, -1.);
    }
}

void localContrast(const Plane& a, int h, int w, Plane& dst, ThreadPool& pool, Cancel cancel) {
    // Reciprocal approximations at the borders can otherwise invent contrast in a constant field.
    if (std::all_of(a.begin(), a.end(), [&](float x) { return x == a.front(); })) {
        std::fill(dst.begin(), dst.end(), 0.f);
        return;
    }
    // Use the same row-major traversal as the training-time 31x31 averages.
    Plane dev(a.size());
    pool.run(h, [&](int y) {
        if (stopped(cancel)) return;
        for (int x = 0; x < w; ++x) {
            const int x0 = std::max(x - 15, 0), x1 = std::min(x + 16, w);
            const int y0 = std::max(y - 15, 0), y1 = std::min(y + 16, h);
            float sum = 0, square = 0;
            for (int yy = y0; yy < y1; ++yy) {
                const auto* row = a.data() + size_t(yy) * w;
                for (int xx = x0; xx < x1; ++xx) {
                    sum += row[xx];
                    square += row[xx] * row[xx];
                }
            }
            const int i = y * w + x;
            const float n = float((y1 - y0) * (x1 - x0)), avg = sum / n;
            dst[i] = a[i] - avg;
            dev[i] = std::sqrt(std::max(0.f, square / n - avg * avg));
        }
    });
    const float floor = float(.1 * std::accumulate(dev.begin(), dev.end(), 0.) / a.size() + 1e-6);
    for (size_t i = 0; i < a.size(); ++i) dst[i] /= dev[i] + floor;
}

// Keep small consecutive bands of pixels hot while crossing all frames.
constexpr int band = 2048;
void rawMoments(const Plane& movie, int bins, int n, Image& im, Planes& m, ThreadPool& pool, Cancel cancel) {
    pool.run(1 + (n - 1) / band, [&](int j) {
        if (stopped(cancel)) return;
        const int first = j * band, count = std::min(band, n - first);
        double sum[band]{}, sq[band]{};
        int valid[band]{};
        float* maximum = im.maximum.data() + first;
        for (int t = 0; t < bins; ++t) {
            const auto* src = movie.data() + size_t(t) * n + first;
            for (int k = 0; k < count; ++k) {
                if (!core::finiteBits(src[k])) continue;
                ++valid[k];
                sum[k] += src[k];
                sq[k] += double(src[k]) * src[k];
                maximum[k] = std::max(maximum[k], src[k]);
            }
        }
        for (int k = 0; k < count; ++k) {
            const int i = first + k;
            const double a = sum[k] / std::max(valid[k], 1);
            im.mean[i] = a;
            im.deviation[i] = std::sqrt(std::max(0., sq[k] / std::max(valid[k], 1) - a * a));
            if (!valid[k]) maximum[k] = 0.f;
            im.missing[i] = !valid[k];
            m[0][i] = float(a);
            m[3][i] = float(im.deviation[i]);
        }
    });
}

void highPass(Plane& movie, int bins, int h, int w, Planes& m, ThreadPool& pool, Cancel cancel) {
    const int n = h * w;
    // Remove the temporal mean, then the 21x21 spatial background. Missing
    // samples contribute zero residual, i.e. the pixel's own temporal mean.
    const int jobs = std::min({pool.size(), bins, int(std::max<size_t>(1, (128u << 20) / (4ull * n)))});
    pool.run(jobs, [&](int j) {
        Plane background(n);
        std::vector<double> col;
        for (int t = j; t < bins && !stopped(cancel); t += jobs) {
            auto* row = movie.data() + size_t(t) * n;
            for (int i = 0; i < n; ++i) row[i] = core::finiteBits(row[i]) ? row[i] - m[0][i] : 0.f;
            box(row, h, w, 10, 0, h, background.data(), col);
            for (int i = 0; i < n; ++i) row[i] -= background[i];
        }
    });
    pool.run(1 + (n - 1) / band, [&](int j) {
        if (stopped(cancel)) return;
        const int first = j * band, count = std::min(band, n - first);
        double sq[band]{}, cube[band]{}, lag[band]{};
        float* peak = m[6].data() + first;
        std::fill_n(peak, count, -std::numeric_limits<float>::infinity());
        for (int t = 0; t < bins; ++t) {
            const float* src = movie.data() + size_t(t) * n + first;
            for (int k = 0; k < count; ++k) {
                const double v = src[k];
                sq[k] += v * v;
                cube[k] += v * v * v;
                if (t) lag[k] += v * src[k - n];
                peak[k] = std::max(peak[k], src[k]);
            }
        }
        for (int k = 0; k < count; ++k) {
            const int i = first + k;
            const double sd = std::sqrt(std::max(1.e-10, sq[k] / bins));
            m[5][i] = float(sd);
            peak[k] = float(peak[k] / sd);
            m[7][i] = float(cube[k] / (bins * sd * sd * sd));
            m[9][i] = float(lag[k] / ((bins - 1) * sd * sd));
        }
        for (int t = 0; t < bins; ++t) {
            float* dst = movie.data() + size_t(t) * n + first;
            for (int k = 0; k < count; ++k) dst[k] /= m[5][first + k];
        }
    });
}

void spatialMoments(const Plane& movie, int bins, int h, int w, Planes& m, ThreadPool& pool, Cancel cancel) {
    const int rows = std::clamp(16384 / w, 1, 32);
    pool.run(1 + (h - 1) / rows, [&](int j) {
        if (stopped(cancel)) return;
        const int y0 = j * rows, y1 = std::min(y0 + rows, h), n = (y1 - y0) * w;
        const size_t first = size_t(y0) * w;
        std::vector<double> col, adjacent(n), sq(n), cube(n), corr(n), wideSq(n), wideCorr(n);
        Plane avg(n), high(n, std::numeric_limits<float>::lowest()), low(high);
        for (int t = 0; t < bins; ++t) {
            if (stopped(cancel)) return;
            const float* frame = movie.data() + size_t(t) * h * w;
            const float* a = frame + first;
            box(frame, h, w, 1, y0, y1, avg.data(), col);
            for (int i = 0; i < n; ++i) adjacent[i] += (9. * avg[i] - a[i]) * a[i];
            box(frame, h, w, 2, y0, y1, avg.data(), col);
            for (int i = 0; i < n; ++i) {
                const double v = avg[i];
                high[i] = std::max(high[i], avg[i]);
                low[i] = std::max(low[i], -avg[i]);
                sq[i] += v * v;
                cube[i] += v * v * v;
                corr[i] += v * a[i];
            }
            box(frame, h, w, 4, y0, y1, avg.data(), col);
            for (int i = 0; i < n; ++i) {
                wideSq[i] += double(avg[i]) * avg[i];
                wideCorr[i] += double(avg[i]) * a[i];
            }
        }
        for (int i = 0; i < n; ++i) {
            const double sd = std::sqrt(std::max(1.e-10, sq[i] / bins));
            const double wide = std::sqrt(std::max(1.e-10, wideSq[i] / bins));
            m[8][first + i] = float(adjacent[i] / (8. * bins));
            m[10][first + i] = float(sd);
            m[11][first + i] = float(high[i] / sd);
            m[12][first + i] = float(cube[i] / (bins * sd * sd * sd));
            m[13][first + i] = float(low[i] / sd);
            m[14][first + i] = float(corr[i] / (bins * sd));
            m[15][first + i] = float(wideCorr[i] / (bins * wide));
        }
    });
}

bool normalize(Plane& a) {
    if (std::any_of(a.begin(), a.end(), [](float x) { return !core::finiteBits(x); })) return false;
    Plane scratch = a;
    const auto quantile = [&](double p) {
        const double t = p * (a.size() - 1);
        const auto i = size_t(t);
        auto pos = scratch.begin() + i;
        std::nth_element(scratch.begin(), pos, scratch.end());
        const double lo = *pos;
        return t == double(i) ? lo : lo + (t - i) * (*std::min_element(pos + 1, scratch.end()) - lo);
    };
    const double median = quantile(.5), upper = quantile(.9), lower = quantile(.1);
    const double scale = std::max((upper - lower) / 2.563, 1.e-6);
    for (float& x : a) x = float(std::clamp((x - median) / scale, -6., 6.));
    return true;
}

}  // namespace

void binMean(float* sum, size_t pixels, int frames, const int* invalid) {
    // Keep this with the precise projection code. Multiplying by a reciprocal can
    // change local contrast, the score of a near tie, and which mask is selected.
    for (size_t i = 0; i < pixels; ++i) {
        const int used = frames - (invalid ? invalid[i] : 0);
        sum[i] = used > 0 ? sum[i] / float(used) : std::numeric_limits<float>::quiet_NaN();
    }
}

bool project(Plane& movie, int bins, int h, int w, Image& im, ThreadPool& pool, Cancel cancel, std::string& err) {
    if (stopped(cancel)) return err = "Canceled", false;
    if (bins < 2) return err = "neoSoma CNN requires at least two time bins", false;
    if (h < 1 || w < 1 || h > (std::numeric_limits<int>::max() - 64) / w ||
        size_t(h) * w > movie.size() / bins || size_t(h) * w * bins != movie.size())
        return err = "neoSoma CNN: invalid binned movie dimensions", false;
    const int n = h * w;
    im.h = h;
    im.w = w;
    im.mean.resize(n);
    im.deviation.resize(n);
    im.maximum.assign(n, std::numeric_limits<float>::lowest());
    im.missing.resize(n);
    Planes m;
    for (auto& a : m) a.resize(n);
    rawMoments(movie, bins, n, im, m, pool, cancel);
    if (stopped(cancel)) return err = "Canceled", false;
    localContrast(m[0], h, w, m[1], pool, cancel);
    localContrast(m[3], h, w, m[4], pool, cancel);
    if (stopped(cancel)) return err = "Canceled", false;
    std::vector<double> col;
    box(m[0].data(), h, w, 8, 0, h, m[2].data(), col);
    for (int i = 0; i < n; ++i) m[2][i] = m[0][i] - m[2][i];
    highPass(movie, bins, h, w, m, pool, cancel);
    if (stopped(cancel)) return err = "Canceled", false;
    spatialMoments(movie, bins, h, w, m, pool, cancel);
    std::atomic<bool> ok{true};
    pool.run(inputs, [&](int i) {
        if (!stopped(cancel) && !normalize(m[i])) ok = false;
    });
    if (stopped(cancel)) return err = "Canceled", false;
    if (!ok) return err = "neoSoma CNN: nonfinite projection", false;
    im.input.resize(size_t(n) * inputs);
    pool.run(h, [&](int y) {
        for (size_t i = size_t(y) * w; i < size_t(y + 1) * w; ++i)
            for (int k = 0; k < inputs; ++k) im.input[i * inputs + k] = m[k][i];
    });
    return true;
}

}  // namespace neo2p::cnn
