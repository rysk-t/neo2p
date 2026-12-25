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

// Consecutive bins in memory, in time order. The sums of a band of pixels go on from run to run, so that they
// do not depend on how the bins are divided: project() has the whole movie as a single run.
struct Run {
    int count;
    bool first, last;
};
template<class Sums> class Carry {
public:
    explicit Carry(int jobs = 0) : kept_(jobs) {}  // none for a single run
    Sums take(int j) { return kept_.empty() ? Sums{} : std::move(kept_[j]); }
    void keep(int j, Sums& s) { kept_[j] = std::move(s); }
private:
    std::vector<Sums> kept_;
};

// Keep small consecutive bands of pixels hot while crossing all frames.
constexpr int band = 2048;
int bands(int n) { return 1 + (n - 1) / band; }

struct RawSums {
    double sum[band]{}, sq[band]{};
    int valid[band]{};
};
void rawMoments(const float* movie, Run run, int n, Image& im, Planes& m, Carry<RawSums>& carry,
                ThreadPool& pool, Cancel cancel) {
    pool.run(bands(n), [&](int j) {
        if (stopped(cancel)) return;
        const int first = j * band, count = std::min(band, n - first);
        RawSums sums = carry.take(j);
        auto& [sum, sq, valid] = sums;
        float* maximum = im.maximum.data() + first;
        for (int t = 0; t < run.count; ++t) {
            const auto* src = movie + size_t(t) * n + first;
            for (int k = 0; k < count; ++k) {
                if (!core::finiteBits(src[k])) continue;
                ++valid[k];
                sum[k] += src[k];
                sq[k] += double(src[k]) * src[k];
                maximum[k] = std::max(maximum[k], src[k]);
            }
        }
        if (!run.last) return carry.keep(j, sums);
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

// Threads filtering whole frames at once: their background planes stay within 128 MiB.
int frameJobs(int threads, int bins, size_t n) {
    return std::min({threads, bins, int(std::max<size_t>(1, (128u << 20) / (4ull * n)))});
}

// Remove the temporal mean, then the 21x21 spatial background. Missing
// samples contribute zero residual, i.e. the pixel's own temporal mean.
void highPass(float* row, int h, int w, const Plane& mean, Plane& background, std::vector<double>& col) {
    const int n = h * w;
    for (int i = 0; i < n; ++i) row[i] = core::finiteBits(row[i]) ? row[i] - mean[i] : 0.f;
    box(row, h, w, 10, 0, h, background.data(), col);
    for (int i = 0; i < n; ++i) row[i] -= background[i];
}

struct TemporalSums { double sq[band]{}, cube[band]{}, lag[band]{}; };
// Of the high-passed bins. A run after the first has the bin before it in front of `movie`.
void temporalMoments(float* movie, Run run, int bins, int n, Planes& m, Carry<TemporalSums>& carry,
                     ThreadPool& pool, Cancel cancel) {
    pool.run(bands(n), [&](int j) {
        if (stopped(cancel)) return;
        const int first = j * band, count = std::min(band, n - first);
        TemporalSums sums = carry.take(j);
        auto& [sq, cube, lag] = sums;
        float* peak = m[6].data() + first;
        if (run.first) std::fill_n(peak, count, -std::numeric_limits<float>::infinity());
        for (int t = 0; t < run.count; ++t) {
            const float* src = movie + size_t(t) * n + first;
            const bool previous = t || !run.first;
            for (int k = 0; k < count; ++k) {
                const double v = src[k];
                sq[k] += v * v;
                cube[k] += v * v * v;
                if (previous) lag[k] += v * src[k - n];
                peak[k] = std::max(peak[k], src[k]);
            }
        }
        if (!run.last) return carry.keep(j, sums);
        for (int k = 0; k < count; ++k) {
            const int i = first + k;
            const double sd = std::sqrt(std::max(1.e-10, sq[k] / bins));
            m[5][i] = float(sd);
            peak[k] = float(peak[k] / sd);
            m[7][i] = float(cube[k] / (bins * sd * sd * sd));
            m[9][i] = float(lag[k] / ((bins - 1) * sd * sd));
        }
        if (!run.first) return;
        // The whole movie is here: standardize it.
        for (int t = 0; t < bins; ++t) {
            float* dst = movie + size_t(t) * n + first;
            for (int k = 0; k < count; ++k) dst[k] /= m[5][first + k];
        }
    });
}

int stripeRows(int w) { return std::clamp(16384 / w, 1, 32); }
int stripes(int h, int w) { return 1 + (h - 1) / stripeRows(w); }

struct SpatialSums {
    std::vector<double> adjacent, sq, cube, corr, wideSq, wideCorr;
    Plane high, low;
};
// Of the standardized bins.
void spatialMoments(const float* movie, Run run, int bins, int h, int w, Planes& m, Carry<SpatialSums>& carry,
                    ThreadPool& pool, Cancel cancel) {
    const int rows = stripeRows(w);
    pool.run(stripes(h, w), [&](int j) {
        if (stopped(cancel)) return;
        const int y0 = j * rows, y1 = std::min(y0 + rows, h), n = (y1 - y0) * w;
        const size_t first = size_t(y0) * w;
        SpatialSums sums = carry.take(j);
        auto& [adjacent, sq, cube, corr, wideSq, wideCorr, high, low] = sums;
        if (run.first) {
            for (auto* a : {&adjacent, &sq, &cube, &corr, &wideSq, &wideCorr}) a->resize(n);
            for (auto* a : {&high, &low}) a->assign(n, std::numeric_limits<float>::lowest());
        }
        std::vector<double> col;
        Plane avg(n);
        for (int t = 0; t < run.count; ++t) {
            if (stopped(cancel)) return;
            const float* frame = movie + size_t(t) * h * w;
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
        if (!run.last) return carry.keep(j, sums);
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

// The image and the planes that do not depend on time, after the raw moments.
void prepare(int h, int w, Image& im, Planes& m) {
    const int n = h * w;
    im.h = h;
    im.w = w;
    im.mean.resize(n);
    im.deviation.resize(n);
    im.maximum.assign(n, std::numeric_limits<float>::lowest());
    im.missing.resize(n);
    for (auto& a : m) a.resize(n);
}

bool contrast(int h, int w, Planes& m, ThreadPool& pool, Cancel cancel) {
    if (stopped(cancel)) return false;
    localContrast(m[0], h, w, m[1], pool, cancel);
    localContrast(m[3], h, w, m[4], pool, cancel);
    if (stopped(cancel)) return false;
    std::vector<double> col;
    box(m[0].data(), h, w, 8, 0, h, m[2].data(), col);
    for (int i = 0; i < h * w; ++i) m[2][i] = m[0][i] - m[2][i];
    return true;
}

bool finish(Planes& m, Image& im, ThreadPool& pool, Cancel cancel, std::string& err) {
    std::atomic<bool> ok{true};
    pool.run(inputs, [&](int i) {
        if (!stopped(cancel) && !normalize(m[i])) ok = false;
    });
    if (stopped(cancel)) return err = "Canceled", false;
    if (!ok) return err = "neoSoma CNN 1.0 Light: nonfinite projection", false;
    const int w = im.w;
    im.input.resize(size_t(im.h) * w * inputs);
    pool.run(im.h, [&](int y) {
        for (size_t i = size_t(y) * w; i < size_t(y + 1) * w; ++i)
            for (int k = 0; k < inputs; ++k) im.input[i * inputs + k] = m[k][i];
    });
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

bool moments(const Plane& movie, int bins, int h, int w, Image& im, ThreadPool& pool, Cancel cancel, std::string& err) {
    if (stopped(cancel)) return err = "Canceled", false;
    if (bins < 2) return err = "neoSoma CNN 1.0 Light requires at least two time bins", false;
    if (h < 1 || w < 1 || h > (std::numeric_limits<int>::max() - 64) / w || size_t(h) * w * bins != movie.size())
        return err = "neoSoma CNN 1.0 Light: invalid binned movie dimensions", false;
    const int n = h * w;
    im.h = h;
    im.w = w;
    im.mean.resize(n);
    im.deviation.resize(n);
    im.maximum.assign(n, std::numeric_limits<float>::lowest());
    im.missing.resize(n);
    // The same reduction as project(); only the two planes it fills are allocated.
    Planes m;
    m[0].resize(n);
    m[3].resize(n);
    Carry<RawSums> carry;
    rawMoments(movie.data(), {bins, true, true}, n, im, m, carry, pool, cancel);
    if (stopped(cancel)) return err = "Canceled", false;
    return true;
}

bool project(Plane& movie, int bins, int h, int w, Image& im, ThreadPool& pool, Cancel cancel, std::string& err) {
    if (stopped(cancel)) return err = "Canceled", false;
    if (bins < 2) return err = "neoSoma CNN 1.0 Light requires at least two time bins", false;
    if (h < 1 || w < 1 || h > (std::numeric_limits<int>::max() - 64) / w ||
        size_t(h) * w > movie.size() / bins || size_t(h) * w * bins != movie.size())
        return err = "neoSoma CNN 1.0 Light: invalid binned movie dimensions", false;
    const int n = h * w;
    Planes m;
    prepare(h, w, im, m);
    const Run whole{bins, true, true};
    Carry<RawSums> raw;
    rawMoments(movie.data(), whole, n, im, m, raw, pool, cancel);
    if (!contrast(h, w, m, pool, cancel)) return err = "Canceled", false;
    const int jobs = frameJobs(pool.size(), bins, n);
    pool.run(jobs, [&](int j) {
        Plane background(n);
        std::vector<double> col;
        for (int t = j; t < bins && !stopped(cancel); t += jobs)
            highPass(movie.data() + size_t(t) * n, h, w, m[0], background, col);
    });
    Carry<TemporalSums> temporal;
    temporalMoments(movie.data(), whole, bins, n, m, temporal, pool, cancel);
    if (stopped(cancel)) return err = "Canceled", false;
    Carry<SpatialSums> spatial;
    spatialMoments(movie.data(), whole, bins, h, w, m, spatial, pool, cancel);
    return finish(m, im, pool, cancel, err);
}

bool project(const BinReader& read, int bins, int h, int w, int held, Image& im,
             ThreadPool& pool, Cancel cancel, std::string& err) {
    if (stopped(cancel)) return err = "Canceled", false;
    if (bins < 2) return err = "neoSoma CNN 1.0 Light requires at least two time bins", false;
    if (h < 1 || w < 1 || h > (std::numeric_limits<int>::max() - 64) / w || held < 1)
        return err = "neoSoma CNN 1.0 Light: invalid binned movie dimensions", false;
    const int n = h * w;
    held = std::min(held, bins);
    Planes m;
    prepare(h, w, im, m);
    Plane buffer((size_t(held) + 1) * n);  // the bin before the run, then the run
    float* movie = buffer.data() + n;
    std::vector<Plane> background(frameJobs(pool.size(), held, n));
    enum Stage { Raw, HighPassed, Standardized };
    // All bins at one stage, a run at a time.
    const auto pass = [&](Stage stage, const auto& add) {
        // Filled on the threads of the pool, a bin each.
        const int jobs = stage == Raw ? std::min(pool.size(), held) : int(background.size());
        for (int first = 0; first < bins; first += held) {
            if (first && stage == HighPassed) std::copy_n(movie + size_t(held - 1) * n, n, buffer.data());
            const Run run{std::min(held, bins - first), !first, bins - first <= held};
            pool.run(std::min(jobs, run.count), [&](int j) {
                std::vector<double> col;
                for (int t = j; t < run.count && !stopped(cancel) && !pool.failed(); t += jobs) {
                    float* row = movie + size_t(t) * n;
                    read(first + t, row);
                    if (stage == Raw) continue;
                    background[j].resize(n);
                    highPass(row, h, w, m[0], background[j], col);
                    if (stage == Standardized)
                        for (int i = 0; i < n; ++i) row[i] /= m[5][i];
                }
            });
            if (stopped(cancel)) return;
            add(run);
            if (stopped(cancel)) return;
        }
    };
    {
        Carry<RawSums> carry(bands(n));
        pass(Raw, [&](Run run) { rawMoments(movie, run, n, im, m, carry, pool, cancel); });
    }
    if (!contrast(h, w, m, pool, cancel)) return err = "Canceled", false;
    {
        Carry<TemporalSums> carry(bands(n));
        pass(HighPassed, [&](Run run) { temporalMoments(movie, run, bins, n, m, carry, pool, cancel); });
    }
    if (stopped(cancel)) return err = "Canceled", false;
    {
        Carry<SpatialSums> carry(stripes(h, w));
        pass(Standardized, [&](Run run) { spatialMoments(movie, run, bins, h, w, m, carry, pool, cancel); });
    }
    if (stopped(cancel)) return err = "Canceled", false;
    Plane().swap(buffer);
    std::vector<Plane>().swap(background);
    return finish(m, im, pool, cancel, err);
}

std::uint64_t projectionBytes(int h, int w, int held, int threads) {
    const std::uint64_t n = std::uint64_t(h) * std::uint64_t(w);
    // The planes, and the image before its input is made of them.
    const std::uint64_t kept = n * imageBytes;
    // The run with the bin before it, the background planes, and the sums of the last pass.
    const std::uint64_t pass = 4 * n * (std::uint64_t(held) + 1 + frameJobs(threads, held, n)) + n * (6 * 8 + 2 * 4);
    const std::uint64_t normalized = 4 * n * (inputs + std::uint64_t(std::min(threads, inputs)));
    return kept + std::max(pass, normalized);
}

}  // namespace neo2p::cnn
