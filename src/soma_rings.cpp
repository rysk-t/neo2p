// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "soma_internal.h"
#include "soma_reservations.h"
#include "soma_pooled.h"

namespace neo2p::soma {

std::vector<float> gaussian(const std::vector<float>& image, const Field& f, double sy, double sx, ThreadPool& pool, Stop cancel,
                            bool reflect) {
    std::vector<float> a = image, b(a.size());
    const auto edge = reflect ? pooled::reflect : pooled::mirror;
    for (int axis = 0; axis < 2; ++axis) {
        const double sd = axis ? sy : sx;
        const int n = reflect ? int(4 * sd + .5) : int(std::nearbyint(8 * sd + 1)) / 2;
        std::vector<double> kernel;
        double sum = 0;
        for (int j = -n; j <= n; ++j) {
            kernel.push_back(std::exp(-.5 * sq(j / sd)));
            sum += kernel.back();
        }
        for (auto& k : kernel)
            k /= sum;
        pool.run(f.h, [&](int y) {
            if (stopped(cancel)) return;
            std::vector<double> row(f.w);
            for (int j = -n; j <= n; ++j) {
                const int yy = axis ? edge(y + j, f.h) : y, offset = axis ? 0 : j;
                const float* line = a.data() + f.id(yy, 0);
                int x = 0;
                for (; x < -offset; ++x)
                    row[x] += kernel[j + n] * line[edge(x + offset, f.w)];
                for (; x < f.w - std::max(0, offset); ++x)
                    row[x] += kernel[j + n] * line[x + offset];
                for (; x < f.w; ++x)
                    row[x] += kernel[j + n] * line[edge(x + offset, f.w)];
            }
            for (int x = 0; x < f.w; ++x)
                b[f.id(y, x)] = float(row[x]);
        });
        if (stopped(cancel)) return {};
        a.swap(b);
    }
    return a;
}

std::vector<float> anchoredMean(const std::vector<float>& mean) {
    auto work = mean;
    const double lo = quantile(work, .01), mid = quantile(work, .5);
    double range = (mid > lo ? mid : quantile(work, .99)) - lo;
    if (range <= 0) range = double(*std::max_element(work.begin(), work.end())) - *std::min_element(work.begin(), work.end());
    for (size_t p = 0; p < work.size(); ++p)
        work[p] = range > 0 ? float(std::clamp((mean[p] - lo) / range + .5, 0., 1.e30)) : 0;
    return work;
}

namespace {
struct Tap {
    int y, x;
    std::array<double, 3> weight;
};

constexpr std::array<float, 3> ringScales{1.f, .84f, 1.16f}, hollowScales{1.f, .82f, 1.18f};

// Three zero-mean, unit-variance annuli share one circular support and variance map.
std::vector<Tap> templates(const Field& f, bool hollow) {
    std::vector<Tap> taps;
    std::array<double, 3> sum{}, sum2{};
    const double extent = hollow ? .72 : .78;
    for (int y = -int(f.dy * extent); y <= int(f.dy * extent); ++y)
        for (int x = -int(f.dx * extent); x <= int(f.dx * extent); ++x) {
            const double r = std::sqrt(f.radius2(y, x));
            if (r >= extent) continue;
            Tap t{y, x, {}};
            for (int k = 0; k < 3; ++k) {
                const double u = r / (hollow ? hollowScales : ringScales)[k];
                t.weight[k] = hollow ? std::exp(-.5 * sq((u - .36) / .07)) - std::exp(-.5 * sq(u / .15))
                                     : std::exp(-.5 * sq((u - .35) / .102));
                sum[k] += t.weight[k];
                sum2[k] += sq(t.weight[k]);
            }
            taps.push_back(t);
        }
    for (auto& t : taps)
        for (int k = 0; k < 3; ++k)
            t.weight[k] = (t.weight[k] - sum[k] / taps.size()) / std::sqrt(taps.size() * sum2[k] - sq(sum[k]));
    return taps;
}

struct Response {
    std::vector<float> positive, negative, scale;
};

Response correlate(const std::vector<float>& source, const Field& f, bool hollow, bool gate, ThreadPool& pool, Stop cancel) {
    std::vector<float> work(source.size());
    std::transform(source.begin(), source.end(), work.begin(), [](float a) { return std::abs(a); });
    const double ref = std::max(.01, .5 * quantile(work, .5));
    for (size_t i = 0; i < work.size(); ++i)
        work[i] = float(std::asinh(source[i] / ref));
    const double sd = hollow ? .065 : .055;
    auto image = gaussian(work, f, sd * f.dy, sd * f.dx, pool, cancel);
    if (stopped(cancel)) return {};
    work = image;
    const double median = quantile(work, .5);
    double sum = 0, sum2 = 0;
    for (float a : image)
        sum += a, sum2 += sq(a);
    const double scale = std::sqrt(std::max(1.e-6, sum2 / f.size() - sq(sum / f.size())));
    for (auto& v : image)
        v = float((v - median) / scale);
    // Pad both axes once so each tap has a fixed offset. The last group of
    // columns may read past the right halo, but only real pixels are emitted.
    static constexpr int lanes = 16;
    const int py = int(f.dy), px = int(f.dx);
    const size_t stride = size_t(f.w) + 2 * px + lanes - 1;
    std::vector<float> padded((size_t(f.h) + 2 * py) * stride);
    const auto edge = [&](int i, int n) { return hollow ? std::clamp(i, 0, n - 1) : pooled::reflect(i, n); };
    for (int y = -py; y < f.h + py; ++y) {
        const int yy = edge(y, f.h);
        for (int x = -px; x < f.w + px; ++x)
            padded[size_t(y + py) * stride + (x + px)] = image[f.id(yy, edge(x, f.w))];
    }
    struct FilterTap { size_t offset; float u, v, z; };
    std::vector<FilterTap> taps;
    for (const auto& t : templates(f, hollow))
        taps.push_back({size_t(t.y + py) * stride + (t.x + px), float(t.weight[0]), float(t.weight[1]), float(t.weight[2])});

    Response out;
    out.positive.resize(f.size());
    if (gate)
        out.negative.resize(f.size());
    else
        out.scale.resize(f.size());
    std::vector<float> variance(f.size());
    // Keep five short accumulators hot, preserving the order of taps per pixel.
    pool.run(f.h, [&](int y) {
        if (stopped(cancel)) return;
        for (int x = 0; x < f.w; x += lanes) {
            float a[lanes]{}, b[lanes]{}, c[lanes]{}, s[lanes]{}, ss[lanes]{};
            const float* base = padded.data() + size_t(y) * stride + x;
            for (const auto& t : taps) {
                const float* src = base + t.offset;
                for (int j = 0; j < lanes; ++j) {
                    const float p = src[j];
                    a[j] = std::fma(t.u, p, a[j]);
                    b[j] = std::fma(t.v, p, b[j]);
                    c[j] = std::fma(t.z, p, c[j]);
                    s[j] += p;
                    ss[j] = std::fma(p, p, ss[j]);
                }
            }
            for (int j = 0; j < std::min(lanes, f.w - x); ++j) {
                const size_t i = f.id(y, x + j);
                variance[i] = float(std::max(0., double(ss[j]) / taps.size() - sq(double(s[j]) / taps.size())));
                const float best = std::max({a[j], b[j], c[j]});
                out.positive[i] = best;
                if (gate)
                    out.negative[i] = -std::min({a[j], b[j], c[j]});
                else
                    out.scale[i] = (hollow ? hollowScales : ringScales)[best == a[j] ? 0 : best == b[j] ? 1 : 2];
            }
        }
    });
    if (stopped(cancel)) return {};
    work = variance;
    const double floor = .0625 * quantile(work, .5) + 1.e-6;
    for (size_t i = 0; i < f.size(); ++i) {
        const double inv = 1. / std::sqrt(variance[i] + floor);
        out.positive[i] = float(out.positive[i] * inv);
        if (gate) out.negative[i] = float(out.negative[i] * inv);
    }
    return out;
}

std::vector<Peak> localMaxima(const std::vector<float>& map, const std::vector<float>& scales, const Field& f,
                              const DetectOptions& o, double cutoff) {
    std::vector<Peak> peaks;
    for (int y = 1; y < f.h - 1; ++y)
        for (int x = 1; x < f.w - 1; ++x) {
            const size_t p = f.id(y, x);
            if (!f.observed(p) || map[p] < cutoff || y <= .35 * f.dy || x <= .35 * f.dx || y >= f.h - .35 * f.dy ||
                x >= f.w - .35 * f.dx || !inDetectArea(o, y, x, f.h, f.w))
                continue;
            bool top = true;
            for (int j = -1; j <= 1; ++j)
                for (int k = -1; k <= 1; ++k)
                    if (map[f.id(y + j, x + k)] > map[p]) top = false;
            if (top) peaks.push_back({y, x, scales.empty() ? 1.f : scales[p], map[p]});
        }
    return peaks;
}
} // namespace

bool darkField(const std::vector<float>& anchored, const Field& f, const DetectOptions& o, ThreadPool& pool, Stop cancel) {
    auto r = correlate(anchored, f, false, true, pool, cancel);
    if (stopped(cancel)) return false;
    const size_t pos = localMaxima(r.positive, {}, f, o, .60).size();
    const size_t neg = localMaxima(r.negative, {}, f, o, .60).size();
    return neg >= 10 && neg >= 2 * pos;
}

std::vector<Peak> ringPeaks(const std::vector<float>& image, const Field& f, const DetectOptions& o, bool hollow, ThreadPool& pool,
                            Stop cancel) {
    auto r = correlate(image, f, hollow, false, pool, cancel);
    if (stopped(cancel)) return {};
    return localMaxima(r.positive, r.scale, f, o, .40);
}

namespace {
struct RingPixel {
    size_t p;
    int sector; // -1 for the outer background
    int rowSide, colSide;
};
struct Ring {
    std::vector<RingPixel> pixels;
    int n[2]{}, half[2][4]{};
    Ring(const Peak& peak, const Field& f) {
        const double scale = 1 + .65 * (peak.scale - 1.);
        f.box(peak.y, peak.x, .78 * scale, [&](int y, int x, size_t p) {
            const double a = (y - peak.y) / f.dy, b = (x - peak.x) / f.dx;
            const double t = std::hypot(a, b) / scale;
            const bool rim = t >= .23 && t <= .47;
            if (!f.observed(p) || (!rim && !(t >= .58 && t <= .78))) return;
            // The diagonal belongs to the following sector. Avoid rounding a boundary
            // just below an integer in atan2 (especially along the negative diagonal).
            const int sector = rim ? int(std::floor((std::atan2(a, b) + pi) * 4 / pi + 1.e-10)) % 8 : -1;
            const int i = y < peak.y, j = 2 + (x < peak.x), kind = rim ? 0 : 1;
            ++n[kind];
            ++half[kind][i];
            ++half[kind][j];
            pixels.push_back({p, sector, i, j});
        });
        // Same order as the two blocks of the weighted transient dot product.
        std::stable_partition(pixels.begin(), pixels.end(), [](const RingPixel& q) { return q.sector >= 0; });
    }
};

// Re-rank max-minus-mean peaks by angular balance and the simultaneous local excess.
double transient(const Peak& p, const Field& f, const std::vector<float>& movie, const std::vector<float>& amp) {
    const Ring ring(p, f);
    if (!ring.n[1]) return 0;
    std::array<double, 8> sector{};
    int count[8]{};
    double height = 0;
    for (const auto& q : ring.pixels)
        if (q.sector >= 0) {
            sector[q.sector] += amp[q.p];
            ++count[q.sector];
            height += amp[q.p];
        }
    if (!(height > 0)) return 0;
    for (int i = 0; i < 8; ++i) {
        if (!count[i]) return 0;
        sector[i] /= count[i];
    }
    std::sort(sector.begin(), sector.end());
    const double high = .75 * sector[5] + .25 * sector[6];
    const double balance = high > 0 ? (.25 * sector[1] + .75 * sector[2]) / high : 0;
    const float inside = 1.f / ring.n[0], outside = float(-.8 / ring.n[1]);
    double maximum = -std::numeric_limits<double>::infinity(), sum = 0;
    int n = 0;
    for (size_t offset = 0; offset < movie.size(); offset += f.size()) {
        float v = 0;
        for (auto q : ring.pixels)
            v += movie[offset + q.p] * (q.sector >= 0 ? inside : outside);
        if (!core::finiteBits(v)) continue;
        maximum = std::max(maximum, double(v));
        sum += v;
        ++n;
    }
    if (n < 4) return 0;
    const double sync = std::clamp((maximum - sum / n) / std::max(1.e-6, height / ring.n[0]), 0., 1.);
    return p.score + .5 * (balance + sync);
}

// Compare upper/lower and left/right traces after independent local background subtraction.
// Center before forming squared norms so a constant sequence cannot acquire a peak by roundoff.
bool supported(const Peak& p, const Field& f, const std::vector<float>& movie, double cutoff) {
    const Ring ring(p, f);
    for (auto& kind : ring.half)
        for (int n : kind)
            if (!n) return false;
    std::vector<std::array<double, 4>> traces;
    std::array<double, 4> sum{};
    for (size_t offset = 0; offset < movie.size(); offset += f.size()) {
        std::array<double, 4> a{};
        bool complete = true;
        for (auto q : ring.pixels) {
            const float value = movie[offset + q.p];
            if (!core::finiteBits(value)) {
                complete = false;
                break;
            }
            const int kind = q.sector < 0;
            const double v = kind ? -double(value) : double(value);
            a[q.rowSide] += v / ring.half[kind][q.rowSide];
            a[q.colSide] += v / ring.half[kind][q.colSide];
        }
        if (!complete) continue;
        traces.push_back(a);
        for (int j = 0; j < 4; ++j)
            sum[j] += a[j] - traces[0][j];
    }
    if (traces.size() < 4) return false;
    double z = 0;
    for (int j : {0, 2}) {
        double aa = 0, bb = 0, ab = 0, ss = 0, peak = 0;
        for (const auto& a : traces) {
            const double u = a[j] - traces[0][j] - sum[j] / traces.size();
            const double v = a[j + 1] - traces[0][j + 1] - sum[j + 1] / traces.size();
            aa += u * u;
            bb += v * v;
            ab += u * v;
            ss += sq(u + v);
            peak = std::max(peak, u + v);
        }
        if (ss <= 0 || aa <= 0 || bb <= 0 || ab < .10 * std::sqrt(aa * bb)) return false;
        z += .5 * peak * std::sqrt(traces.size() / ss);
    }
    return z >= cutoff;
}
} // namespace

void addRings(const std::vector<float>& movie, const std::vector<float>& amplitude, const Field& f, const DetectOptions& o,
              const std::vector<Peak>& maxPeaks, const std::vector<Peak>& meanPeaks, std::vector<RoiStat>& rows, ThreadPool& pool,
              Stop cancel) {
    if (int(rows.size()) >= o.maxRois) return;
    detail::SomaReservations reserved(f.h, f.w, .5 * f.dy, .5 * f.dx, std::min(.5, o.maxOverlap));
    std::vector<uint8_t> near(f.size());
    const auto block = [&](const RoiStat& r) {
        const auto center = centroid(r);
        const double cy = center[0], cx = center[1];
        f.box(cy, cx, .5, [&](int y, int x, size_t p) {
            if (f.radius2(y - cy, x - cx) < .25) near[p] = 1;
        });
    };
    for (const auto& r : rows) {
        reserved.reservePixels(pixels(r, f), false);
        block(r);
    }

    // Keep *both* reservation passes independent of the final split-ring test. A failed
    // transient still reserves its pixels during mean-image proposal generation.
    struct Candidate {
        Peak peak;
        RoiStat roi;
    };
    std::vector<Candidate> additions;
    for (bool hollow : {false, true}) {
        std::vector<Peak> peaks;
        for (auto p : (hollow ? meanPeaks : maxPeaks))
            if (!near[f.id(p.y, p.x)]) peaks.push_back(p);
        if (!hollow)
            pool.run(int(peaks.size()), [&](int j) {
                if (!stopped(cancel)) peaks[j].score = transient(peaks[j], f, movie, amplitude);
            });
        if (stopped(cancel)) return;
        std::stable_sort(peaks.begin(), peaks.end(), [](auto& a, auto& b) { return a.score > b.score; });
        std::vector<uint8_t> blocked(f.size());
        const size_t start = additions.size();
        for (const auto& p : peaks) {
            if (stopped(cancel)) return;
            if (p.score < (hollow ? .40 : 1.15)) break;
            if (blocked[f.id(p.y, p.x)]) continue;
            const double r = .5 * (1 + .5 * (p.scale - 1.));
            std::vector<size_t> mask;
            f.box(p.y, p.x, r, [&](int y, int x, size_t id) {
                if (f.observed(id) && f.radius2(y - p.y, x - p.x) <= r * r) mask.push_back(id);
            });
            if (!reserved.reservePixels(mask)) continue;
            f.box(p.y, p.x, .6, [&](int y, int x, size_t id) {
                if (f.radius2(y - p.y, x - p.x) < .36) blocked[id] = 1;
            });
            additions.push_back({p, uniform(f, mask)});
        }
        for (size_t j = start; j < additions.size(); ++j)
            block(additions[j].roi);
    }
    std::vector<uint8_t> keep(additions.size());
    pool.run(int(additions.size()), [&](int j) {
        if (!stopped(cancel)) keep[j] = supported(additions[j].peak, f, movie, o.somaThreshold);
    });
    for (size_t j = 0; j < keep.size() && int(rows.size()) < o.maxRois; ++j) {
        auto& r = additions[j].roi;
        if (keep[j] && inDetectArea(o, r.med[0], r.med[1], f.h, f.w)) rows.push_back(std::move(r));
    }
}

} // namespace neo2p::soma
