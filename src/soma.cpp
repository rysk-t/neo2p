// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "finite_bits.h"
#include "soma.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>

#include "motion_correct.h"

namespace neo2p {
namespace {
using core::motion::ThreadPool;
constexpr double pi = 3.14159265358979323846;
constexpr float nan = std::numeric_limits<float>::quiet_NaN();

bool canceled(const std::atomic<bool>* cancel) { return cancel && cancel->load(std::memory_order_relaxed); }

float quantile(std::vector<float>& v, double q) {
    if (v.empty()) return 0;
    const double pos = q * (v.size() - 1);
    const auto lo = v.begin() + size_t(pos);
    std::nth_element(v.begin(), lo, v.end());
    return pos == std::floor(pos) ? *lo : float(*lo + (*std::min_element(lo + 1, v.end()) - double(*lo)) * (pos - std::floor(pos)));
}

// Fast noise in the units of the unfiltered bins. With quantized/very sparse data MAD can be zero;
// fall back to the RMS of the differences rather than giving those pixels infinite gain.
float fastNoise(std::vector<float>& diff) {
    if (diff.empty()) return 0;
    const float center = quantile(diff, 0.5);
    double ss = 0;
    for (float& d : diff) {
        d = std::abs(d - center);
        ss += double(d) * d;
    }
    const double mad = quantile(diff, 0.5);
    return float(mad > 0 ? mad / (0.67448975 * std::sqrt(2.0)) : std::sqrt(ss / (2 * diff.size())));
}

template <class F>
void split(ThreadPool& pool, size_t n, F fn, size_t grain = 4096) {
    const int chunks = int(std::min<size_t>(size_t(pool.size()) * 2, std::max<size_t>(1, (n + grain - 1) / grain)));
    pool.run(chunks, [&](int i) { fn(n * i / chunks, n * (i + 1) / chunks); });
}

// Clipped, separable box mean, O(h*w) independent of the neuropil window. A missing sample's
// detrended signal is zero (its local baseline), never a large negative fluorescence step.
void boxMean(const std::vector<float>& image, int h, int w, int ry, int rx, ThreadPool& pool,
             std::vector<float>& scratch, std::vector<float>& out) {
    rx = std::min(rx, w - 1), ry = std::min(ry, h - 1);
    split(pool, h, [&](size_t first, size_t last) {
        for (size_t y = first; y < last; ++y) {
            const float* src = image.data() + y * w;
            float* dst = scratch.data() + y * w;
            double sum = 0;
            for (int x = 0; x <= rx; ++x) sum += src[x];
            for (int x = 0; x < w; ++x) {
                dst[x] = float(sum / (std::min(w - 1, x + rx) - std::max(0, x - rx) + 1));
                if (x >= rx) sum -= src[x - rx];
                if (x + rx + 1 < w) sum += src[x + rx + 1];
            }
        }
    }, 8);
    split(pool, w, [&](size_t first, size_t last) {
        std::vector<double> sum(last - first);
        for (int y = 0; y <= ry; ++y)
            for (size_t x = first; x < last; ++x) sum[x - first] += scratch[size_t(y) * w + x];
        for (int y = 0; y < h; ++y) {
            const double inv = 1.0 / (std::min(h - 1, y + ry) - std::max(0, y - ry) + 1);
            for (size_t x = first; x < last; ++x) out[size_t(y) * w + x] = float(sum[x - first] * inv);
            if (y >= ry)
                for (size_t x = first; x < last; ++x) sum[x - first] -= scratch[size_t(y - ry) * w + x];
            if (y + ry + 1 < h)
                for (size_t x = first; x < last; ++x) sum[x - first] += scratch[size_t(y + ry + 1) * w + x];
        }
    }, 16);
}

int reflect(int x, int n) {
    x %= 2 * n;
    if (x < 0) x += 2 * n;
    return x < n ? x : 2 * n - x - 1;
}

std::vector<double> kernel(double sigma) {
    const int r = int(std::ceil(3 * sigma));
    std::vector<double> k(size_t(2 * r + 1));
    for (int j = -r; j <= r; ++j) k[size_t(j + r)] = std::exp(-0.5 * j * j / (sigma * sigma));
    const double sum = std::accumulate(k.begin(), k.end(), 0.0);
    for (double& x : k) x /= sum;
    return k;
}

std::vector<float> blur(const std::vector<float>& image, int h, int w, double sy, double sx, ThreadPool& pool,
                        const std::atomic<bool>* cancel) {
    const auto ky = kernel(sy), kx = kernel(sx);
    const int ry = int(ky.size() / 2), rx = int(kx.size() / 2);
    std::vector<float> scratch(image.size()), out(image.size());
    split(pool, h, [&](size_t first, size_t last) {
        std::vector<double> sum(static_cast<size_t>(w));
        std::vector<float> pad(size_t(w) + 2 * rx);
        for (size_t y = first; y < last && !canceled(cancel); ++y) {
            const float* row = image.data() + y * w;
            for (int x = -rx; x < w + rx; ++x) pad[size_t(x + rx)] = row[reflect(x, w)];
            std::fill(sum.begin(), sum.end(), 0.0);
            for (size_t j = 0; j < kx.size(); ++j)
                for (int x = 0; x < w; ++x) sum[size_t(x)] += kx[j] * pad[j + x];
            for (int x = 0; x < w; ++x) scratch[y * w + x] = float(sum[size_t(x)]);
        }
    }, 8);
    split(pool, h, [&](size_t first, size_t last) {
        std::vector<double> sum(static_cast<size_t>(w));
        for (size_t y = first; y < last && !canceled(cancel); ++y) {
            std::fill(sum.begin(), sum.end(), 0.0);
            for (int j = -ry; j <= ry; ++j) {
                const float* row = scratch.data() + size_t(reflect(int(y) + j, h)) * w;
                for (int x = 0; x < w; ++x) sum[size_t(x)] += ky[size_t(j + ry)] * row[x];
            }
            for (int x = 0; x < w; ++x) out[y * w + x] = float(sum[size_t(x)]);
        }
    }, 8);
    return out;
}

std::vector<float> dog(const std::vector<float>& image, const SomaEvidence& e, double inner, double outer, ThreadPool& pool,
                       const std::atomic<bool>* cancel) {
    auto a = blur(image, e.height, e.width, std::max(0.8, inner * e.radiusY), std::max(0.8, inner * e.radiusX), pool, cancel);
    if (canceled(cancel)) return a;
    const auto b = blur(image, e.height, e.width, std::max(1.3, outer * e.radiusY), std::max(1.3, outer * e.radiusX), pool, cancel);
    for (size_t p = 0; p < a.size(); ++p) a[p] -= b[p];
    return a;
}

void robustZ(std::vector<float>& map, const std::vector<int>& samples) {
    std::vector<float> work;
    work.reserve(map.size());
    for (size_t p = 0; p < map.size(); ++p)
        if (samples[p] && core::finiteBits(map[p])) work.push_back(map[p]);
    const float center = quantile(work, 0.5);
    for (float& v : work) v = std::abs(v - center);
    const double scale = std::max(1e-6, 1.4826 * quantile(work, 0.5));
    for (size_t p = 0; p < map.size(); ++p)
        map[p] = samples[p] && core::finiteBits(map[p]) ? float((map[p] - center) / scale) : 0.f;
}

struct Correlation {
    double a = 0, b = 0, aa = 0, bb = 0, ab = 0;
    int n = 0;
    void add(double x, double y) {
        a += x, b += y, aa += x * x, bb += y * y, ab += x * y;
        ++n;
    }
    double r() const {
        if (n < 3) return 0;
        const double va = aa - a * a / n, vb = bb - b * b / n;
        return va > 0 && vb > 0 ? std::clamp((ab - a * b / n) / std::sqrt(va * vb), -1.0, 1.0) : 0;
    }
};

bool noiseAndMean(const std::vector<float>& mov, SomaEvidence& e, std::vector<float>& noise, ThreadPool& pool,
                  const std::atomic<bool>* cancel) {
    const int nb = e.bins;
    const size_t px = size_t(e.height) * e.width;
    e.meanImg.resize(px), e.meanNoise.resize(px), e.samples.resize(px);
    noise.resize(px);
    // Sample adjacent differences evenly across long recordings. Means still use every finite bin.
    const int nd = std::min(nb - 1, 256);
    static constexpr int columns = 256;
    pool.run(int((px + columns - 1) / columns), [&](int chunk) {
        if (canceled(cancel)) return;
        const size_t start = size_t(chunk) * columns, count = std::min<size_t>(columns, px - start);
        std::array<double, columns> sum{}, square{};
        std::array<int, columns> n{};
        for (int t = 0; t < nb && !canceled(cancel); ++t) {
            const float* row = mov.data() + size_t(t) * px + start;
            for (size_t j = 0; j < count; ++j)
                if (core::finiteBits(row[j])) sum[j] += row[j], square[j] += double(row[j]) * row[j], ++n[j];
        }
        std::vector<float> diffs(size_t(nd) * count), work;
        work.reserve(size_t(nd));
        for (int i = 0; i < nd; ++i) {
            const int t = 1 + int(int64_t(i) * (nb - 2) / std::max(1, nd - 1));
            const float* a = mov.data() + size_t(t - 1) * px + start;
            const float* b = a + px;
            for (size_t j = 0; j < count; ++j) diffs[size_t(i) * count + j] =
                core::finiteBits(a[j]) && core::finiteBits(b[j]) ? b[j] - a[j] : nan;
        }
        for (size_t j = 0; j < count && !canceled(cancel); ++j) {
            const size_t p = start + j;
            e.samples[p] = n[j];
            e.meanImg[p] = n[j] ? float(sum[j] / n[j]) : 0.f;
            work.clear();
            for (int i = 0; i < nd; ++i)
                if (core::finiteBits(diffs[size_t(i) * count + j])) work.push_back(diffs[size_t(i) * count + j]);
            // If no adjacent bins survive, the finite samples' variance is a conservative fallback.
            noise[p] = work.size() > 1 ? fastNoise(work) : n[j] > 1 ?
                float(std::sqrt(std::max(0.0, (square[j] - sum[j] * sum[j] / n[j]) / (n[j] - 1)))) : 0.f;
        }
    });
    if (canceled(cancel)) return false;
    std::vector<float> work;
    for (float v : noise)
        if (v > 0 && core::finiteBits(v)) work.push_back(v);
    const float typical = quantile(work, 0.5);
    for (size_t p = 0; p < px; ++p) {
        // Low-count / dead pixels must not dominate the maps through division by a tiny MAD.
        const float floor = std::max({1e-6f, typical * (e.samples[p] < 8 ? 0.75f : 0.15f),
                                      4 * std::numeric_limits<float>::epsilon() * std::abs(e.meanImg[p])});
        noise[p] = core::finiteBits(noise[p]) ? std::max(noise[p], floor) : floor;
        e.meanNoise[p] = noise[p] / std::sqrt(float(std::max(1, e.samples[p])));
    }
    return true;
}

bool activityMaps(const std::vector<float>& mov, const std::vector<float>& noise, int spatialWindow,
                  SomaEvidence& e, ThreadPool& pool, const std::atomic<bool>* cancel) {
    const int h = e.height, w = e.width, nb = e.bins, half = e.halfWindow;
    const size_t px = size_t(h) * w;
    const float g = float(e.decay);
    const int ry = std::max(spatialWindow / 2, int(std::ceil(2 * e.radiusY)));
    const int rx = std::max(spatialWindow / 2, int(std::ceil(2 * e.radiusX)));
    std::vector<double> sum(px);
    std::vector<int> count(px);
    std::vector<float> residual(px), scratch(px), surround(px), state(px), norm(px), matched(px), second(px);
    std::vector<Correlation> corr(px);
    e.pnr.assign(px, 0.f), e.vcorr.resize(px), e.activity.resize(px);
    split(pool, px, [&](size_t first, size_t last) {
        for (int t = std::max(0, nb - 1 - half); t < nb && !canceled(cancel); ++t) {
            const float* row = mov.data() + size_t(t) * px;
            for (size_t p = first; p < last; ++p)
                if (core::finiteBits(row[p])) sum[p] += row[p], ++count[p];
        }
    });
    // Reverse-time exponential correlation with a calcium decay, normalized by the kernel's L2 norm.
    // The norm and state reset across missing bins and adapt to the ends of the movie.
    for (int t = nb - 1; t >= 0 && !canceled(cancel); --t) {
        const float* cur = mov.data() + size_t(t) * px;
        const float* add = t - half - 1 >= 0 ? mov.data() + size_t(t - half - 1) * px : nullptr;
        const float* remove = int64_t(t) + half < nb ? mov.data() + (size_t(t) + half) * px : nullptr;
        split(pool, px, [&](size_t first, size_t last) {
            for (size_t p = first; p < last; ++p) {
                const double limit = 12.0 * noise[p];
                residual[p] = core::finiteBits(cur[p]) && count[p] ?
                    float(std::clamp(cur[p] - sum[p] / count[p], -limit, limit)) : 0.f;
                if (add && core::finiteBits(add[p])) sum[p] += add[p], ++count[p];
                if (remove && core::finiteBits(remove[p])) sum[p] -= remove[p], --count[p];
            }
        });
        // Remove broad neuropil in fluorescence units, then whiten by the ORIGINAL fast noise.
        // Re-estimating the denominator after the matched filter would inflate slow noise.
        boxMean(residual, h, w, ry, rx, pool, scratch, surround);
        split(pool, px, [&](size_t first, size_t last) {
            for (size_t p = first; p < last; ++p) {
                if (!core::finiteBits(cur[p])) {
                    state[p] = norm[p] = matched[p] = 0;
                    continue;
                }
                const float v = std::clamp((residual[p] - surround[p]) / noise[p], -12.f, 12.f);
                state[p] = v + g * state[p], norm[p] = 1 + g * g * norm[p];
                matched[p] = state[p] / std::sqrt(norm[p]);
                if (matched[p] > e.pnr[p]) second[p] = e.pnr[p], e.pnr[p] = matched[p];
                else if (matched[p] > second[p]) second[p] = matched[p];
            }
        });
        // No spatial smoothing of the signal used for the correlation: adjacent pixels must carry
        // independent evidence. Correlating two overlapping smoothed traces would correlate their noise too.
        split(pool, h, [&](size_t first, size_t last) {
            std::vector<double> vertical(static_cast<size_t>(w));
            std::vector<int> valid(static_cast<size_t>(w));
            for (int y = int(first); y < int(last); ++y) {
                std::fill(vertical.begin(), vertical.end(), 0.0);
                std::fill(valid.begin(), valid.end(), 0);
                for (int yy = std::max(0, y - 1); yy <= std::min(h - 1, y + 1); ++yy)
                    for (int x = 0; x < w; ++x) {
                        const size_t p = size_t(yy) * w + x;
                        vertical[size_t(x)] += matched[p];  // zero for missing samples
                        valid[size_t(x)] += core::finiteBits(cur[p]);
                    }
                for (int x = 0; x < w; ++x) {
                    const size_t p = size_t(y) * w + x;
                    if (!core::finiteBits(cur[p])) continue;
                    double neighbors = vertical[size_t(x)] - matched[p];
                    int n = valid[size_t(x)] - 1;
                    if (x > 0) neighbors += vertical[size_t(x - 1)], n += valid[size_t(x - 1)];
                    if (x + 1 < w) neighbors += vertical[size_t(x + 1)], n += valid[size_t(x + 1)];
                    if (n) corr[p].add(matched[p], neighbors / n);
                }
            }
        }, 8);
    }
    if (canceled(cancel)) return false;
    for (size_t p = 0; p < px; ++p) {
        e.vcorr[p] = float(corr[p].r());
        // A two-bin upper tail of the noise-normalized matched response rather than an unfiltered
        // maximum. Positive spatial coherence is necessary for a high activity score.
        e.pnr[p] = 0.5f * (e.pnr[p] + second[p]);
        e.activity[p] = std::max(0.f, e.vcorr[p]) * std::max(0.f, e.pnr[p] - 1.f);
    }
    return true;
}

struct Seed {
    int y, x;
    float score;
};

std::vector<Seed> peaks(const std::vector<float>& map, int h, int w, double threshold, const std::atomic<bool>* cancel) {
    std::vector<Seed> out;
    for (int y = 0; y < h && !canceled(cancel); ++y)
        for (int x = 0; x < w; ++x) {
            const size_t p = size_t(y) * w + x;
            if (!core::finiteBits(map[p]) || map[p] < threshold) continue;
            bool best = true;
            for (int yy = std::max(0, y - 1); yy <= std::min(h - 1, y + 1) && best; ++yy)
                for (int xx = std::max(0, x - 1); xx <= std::min(w - 1, x + 1); ++xx) {
                    const size_t q = size_t(yy) * w + xx;
                    if (map[q] > map[p] || (map[q] == map[p] && q < p)) { best = false; break; }
                }
            if (best) out.push_back({y, x, map[p]});
        }
    std::stable_sort(out.begin(), out.end(), [](const Seed& a, const Seed& b) { return a.score > b.score; });
    return out;
}

// A broad DoG alone can put its maximum BETWEEN two touching somas. Locate centres with
// angular foreground support instead: in each direction find the bright part of the cell
// (possibly a shell around a dark nucleus), then use the weaker half of the directions.
// The directional support separates adjacent rings and discriminates a single bright streak
// from a cell without assuming that the centre pixel itself is bright.
std::vector<float> anatomyResponse(const SomaEvidence& e, ThreadPool& pool, const std::atomic<bool>* cancel) {
    const int h = e.height, w = e.width;
    auto mean = blur(e.meanImg, h, w, std::max(0.6, 0.12 * e.radiusY), std::max(0.6, 0.12 * e.radiusX), pool, cancel);
    if (std::any_of(e.samples.begin(), e.samples.end(), [](int n) { return n == 0; })) {
        std::vector<float> valid(mean.size());
        for (size_t p = 0; p < valid.size(); ++p) valid[p] = e.samples[p] ? 1.f : 0.f;
        const auto support = blur(valid, h, w, std::max(0.6, 0.12 * e.radiusY), std::max(0.6, 0.12 * e.radiusX), pool, cancel);
        for (size_t p = 0; p < mean.size(); ++p) mean[p] = support[p] > 0 ? mean[p] / support[p] : 0;
    }
    const auto noise = blur(e.meanNoise, h, w, std::max(0.8, 0.7 * e.radiusY), std::max(0.8, 0.7 * e.radiusX), pool, cancel);
    struct Offset { int y, x; };
    std::array<std::array<Offset, 5>, 8> offsets;
    for (size_t d = 0; d < offsets.size(); ++d) {
        const double angle = d * pi / 4;
        size_t j = 0;
        for (double radius : {0.45, 0.70, 0.92, 1.35, 1.70})
            offsets[d][j++] = {int(std::lround(std::sin(angle) * radius * e.radiusY)),
                               int(std::lround(std::cos(angle) * radius * e.radiusX))};
    }
    std::vector<float> response(mean.size());
    split(pool, h, [&](size_t first, size_t last) {
        for (int y = int(first); y < int(last) && !canceled(cancel); ++y)
            for (int x = 0; x < w; ++x) {
                const size_t p = size_t(y) * w + x;
                if (!e.samples[p]) continue;
                std::array<float, 8> inner;
                std::array<float, 16> outer;
                size_t ni = 0, no = 0;
                for (const auto& direction : offsets) {
                    float strongest = -std::numeric_limits<float>::infinity();
                    for (size_t j = 0; j < direction.size(); ++j) {
                        const int yy = y + direction[j].y, xx = x + direction[j].x;
                        if (yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
                        const size_t q = size_t(yy) * w + xx;
                        if (!e.samples[q]) continue;
                        if (j < 3) strongest = std::max(strongest, mean[q]);
                        else outer[no++] = mean[q];
                    }
                    if (core::finiteBits(strongest)) inner[ni++] = strongest;
                }
                if (ni < 5 || no < 6) continue;
                const size_t weaker = (ni + 1) / 2;
                std::nth_element(inner.begin(), inner.begin() + weaker, inner.begin() + ni);
                const double foreground = std::accumulate(inner.begin(), inner.begin() + weaker, 0.0) / weaker;
                std::nth_element(outer.begin(), outer.begin() + no / 2, outer.begin() + no);
                response[p] = float((foreground - outer[no / 2]) / std::max(1e-8f, noise[p]));
            }
    }, 8);
    return response;
}

// Global MAD alone can be dominated by a bright neuropil region or the edge of a blood vessel
// elsewhere in the field. Compare anatomical peaks to a local annulus as well without moving them.
void anatomyZ(std::vector<float>& map, const SomaEvidence& e, const std::atomic<bool>* cancel) {
    auto global = map;
    robustZ(global, e.samples);
    const auto seeds = peaks(map, e.height, e.width, -std::numeric_limits<double>::infinity(), cancel);
    std::vector<float> scores(map.size()), work;
    const int stepY = std::max(1, int(e.radiusY / 6)), stepX = std::max(1, int(e.radiusX / 6));
    for (const auto& seed : seeds) {
        if (canceled(cancel)) return;
        const size_t p = size_t(seed.y) * e.width + seed.x;
        if (!e.samples[p] || !(map[p] > 0)) continue;
        work.clear();
        for (int y = std::max(0, seed.y - int(std::ceil(3 * e.radiusY)));
             y <= std::min(e.height - 1, seed.y + int(std::ceil(3 * e.radiusY))); y += stepY)
            for (int x = std::max(0, seed.x - int(std::ceil(3 * e.radiusX)));
                 x <= std::min(e.width - 1, seed.x + int(std::ceil(3 * e.radiusX))); x += stepX) {
                const double dy = (y - seed.y) / e.radiusY, dx = (x - seed.x) / e.radiusX, r2 = dy * dy + dx * dx;
                const size_t q = size_t(y) * e.width + x;
                if (r2 >= 1.6 * 1.6 && r2 <= 9 && e.samples[q]) work.push_back(map[q]);
            }
        double score = global[p];
        if (work.size() >= 8) {
            const float center = quantile(work, 0.5);
            for (float& v : work) v = std::abs(v - center);
            const double scale = std::max(0.05, 1.4826 * quantile(work, 0.5));
            score = std::max(score, (map[p] - center) / scale);
        }
        scores[p] = float(std::max(0.0, score));
    }
    map = std::move(scores);
}

// Keep a cell-sized, connected foreground from the actual evidence around the seed, not the
// centre response of the shape filter. In particular, an anatomical ring must NOT fill its dark nucleus.
bool makeMask(const SomaEvidence& e, const Seed& seed, bool anatomy, bool fourConnected, RoiStat& roi,
              std::vector<size_t>& pixels, std::vector<size_t>& background) {
    const int h = e.height, w = e.width;
    const double ry = e.radiusY, rx = e.radiusX;
    const auto& image = anatomy ? e.meanImg : e.activity;
    const int y0 = std::max(0, seed.y - int(std::ceil(1.1 * ry))), y1 = std::min(h - 1, seed.y + int(std::ceil(1.1 * ry)));
    const int x0 = std::max(0, seed.x - int(std::ceil(1.1 * rx))), x1 = std::min(w - 1, seed.x + int(std::ceil(1.1 * rx)));
    const int ph = y1 - y0 + 1, pw = x1 - x0 + 1;
    const auto distance2 = [&](int y, int x) {
        const double dy = (y - seed.y) / ry, dx = (x - seed.x) / rx;
        return dy * dy + dx * dx;
    };
    std::vector<float> inner, outer, central, weights(size_t(ph) * pw);
    size_t inside = 0;
    for (int y = std::max(0, seed.y - int(std::ceil(1.8 * ry))); y <= std::min(h - 1, seed.y + int(std::ceil(1.8 * ry))); ++y)
        for (int x = std::max(0, seed.x - int(std::ceil(1.8 * rx))); x <= std::min(w - 1, seed.x + int(std::ceil(1.8 * rx))); ++x) {
            const size_t p = size_t(y) * w + x;
            const double d = distance2(y, x);
            if (d <= 1.1 * 1.1) {
                ++inside;
                if (e.samples[p]) {
                    inner.push_back(image[p]);
                    if (d <= 0.35 * 0.35) central.push_back(image[p]);
                }
            } else if (d >= 1.25 * 1.25 && d <= 1.8 * 1.8 && e.samples[p]) {
                outer.push_back(image[p]);
                background.push_back(p);
            }
        }
    if (inside < 6 || inner.size() < inside * 0.7 || outer.size() < 8) return false;
    const float baseline = quantile(outer, 0.5), contrast = quantile(inner, 0.85) - baseline;
    if (!(contrast > 0)) return false;
    // A nucleus can be dim relative to the shell but still brighter than the surrounding
    // neuropil. In that case a purely background-relative cutoff would incorrectly fill it.
    const bool hollow = anatomy && !central.empty() && quantile(central, 0.25) - baseline < 0.5 * contrast;
    std::array<int, 8> available{}, covered{};
    const auto sector = [&](int y, int x) {
        // The octants are centred on the axes and diagonals, so a line through the centre
        // covers two sectors, not four just because it lies on the boundary of two sectors.
        const double angle = std::atan2((y - seed.y) / ry, (x - seed.x) / rx);
        return (int(std::floor(angle * (4 / pi) + 0.5)) + 8) % 8;
    };
    for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x) {
            const double d = distance2(y, x);
            if (d > 1.1 * 1.1) continue;
            if (d >= 0.35 * 0.35) ++available[size_t(sector(y, x))];
            const size_t p = size_t(y) * w + x;
            if (!e.samples[p]) continue;
            // A real anatomical foreground must rise above both the local surround and the
            // uncertainty of its mean. This rejects shape-like peaks in pure shot noise.
            const double relative = hollow ? 0.50 : 0.25;
            const double limit = std::max(relative * contrast, anatomy ? 2.0 * e.meanNoise[p] : 0.0);
            const double v = image[p] - baseline;
            if (v >= limit) weights[size_t(y - y0) * pw + x - x0] = float(std::min(1.5, v / contrast));
        }
    // Largest connected component, including diagonal connections for thin rings unless connected is requested.
    std::vector<uint8_t> visited(weights.size());
    std::vector<size_t> component, largest;
    for (size_t start = 0; start < weights.size(); ++start) {
        if (!(weights[start] > 0) || visited[start]) continue;
        component.assign(1, start);
        visited[start] = 1;
        for (size_t i = 0; i < component.size(); ++i) {
            const int y = int(component[i] / pw), x = int(component[i] % pw);
            for (int yy = std::max(0, y - 1); yy <= std::min(ph - 1, y + 1); ++yy)
                for (int xx = std::max(0, x - 1); xx <= std::min(pw - 1, x + 1); ++xx) {
                    if (fourConnected && yy != y && xx != x) continue;
                    const size_t p = size_t(yy) * pw + xx;
                    if (weights[p] > 0 && !visited[p]) visited[p] = 1, component.push_back(p);
                }
        }
        if (component.size() > largest.size()) largest.swap(component);
    }
    if (largest.size() < std::max<size_t>(6, size_t(std::ceil(0.16 * inside)))) return false;
    double sy = 0, sx = 0, yy = 0, xx = 0, yx = 0, sum = 0, wy = 0, wx = 0;
    std::sort(largest.begin(), largest.end());
    for (size_t i : largest) {
        const int y = int(i / pw) + y0, x = int(i % pw) + x0;
        const double dy = (y - seed.y) / ry, dx = (x - seed.x) / rx;
        if (dy * dy + dx * dx >= 0.35 * 0.35) ++covered[size_t(sector(y, x))];
        sy += dy, sx += dx, yy += dy * dy, xx += dx * dx, yx += dy * dx;
        const float v = weights[i];
        sum += v, wy += v * y, wx += v * x;
        roi.ypix.push_back(y), roi.xpix.push_back(x), roi.lam.push_back(v);
        pixels.push_back(size_t(y) * w + x);
    }
    // A soma may be a disc or an annulus, but should have support around its centre in
    // multiple directions. Do not accept a clipped dendrite or a thin streak as a soma.
    int sectors = 0, supported = 0;
    for (size_t j = 0; j < covered.size(); ++j)
        if (available[j]) ++sectors, supported += covered[j] >= std::max(1, int(std::ceil(0.12 * available[j])));
    const double n = largest.size();
    const double cy = sy / n, cx = sx / n, a = yy / n - cy * cy, b = xx / n - cx * cx, c = yx / n - cy * cx;
    const double disc = std::hypot(a - b, 2 * c);
    if (sectors < 4 || supported < std::max(4, int(std::ceil(0.70 * sectors))) || cy * cy + cx * cx > 0.45 * 0.45 ||
        a + b - disc < 0.25 * (a + b + disc)) return false;
    for (float& v : roi.lam) v = float(v / sum);
    roi.med[0] = int(std::lround(wy / sum)), roi.med[1] = int(std::lround(wx / sum));
    return true;
}

std::vector<float> matchTrace(const std::vector<float>& trace, int half, double g) {
    const int n = int(trace.size());
    std::vector<float> diff, out(trace.size(), nan);
    for (int t = 1; t < n; ++t)
        if (core::finiteBits(trace[t]) && core::finiteBits(trace[t - 1])) diff.push_back(trace[t] - trace[t - 1]);
    const double sigma = fastNoise(diff);
    if (!(sigma > 0)) return out;
    double sum = 0, state = 0, norm = 0;
    int count = 0;
    for (int t = std::max(0, n - 1 - half); t < n; ++t)
        if (core::finiteBits(trace[t])) sum += trace[t], ++count;
    for (int t = n - 1; t >= 0; --t) {
        if (core::finiteBits(trace[t]) && count) {
            const double residual = std::clamp((trace[t] - sum / count) / sigma, -12.0, 12.0);
            state = residual + g * state, norm = 1 + g * g * norm;
            out[t] = float(state / std::sqrt(norm));
        } else state = norm = 0;
        if (t - half - 1 >= 0 && core::finiteBits(trace[t - half - 1])) sum += trace[t - half - 1], ++count;
        if (int64_t(t) + half < n && core::finiteBits(trace[t + half])) sum -= trace[t + half], --count;
    }
    return out;
}

void subsample(std::vector<size_t>& v, size_t n) {
    if (v.size() <= n) return;
    for (size_t j = 0; j < n; ++j) v[j] = v[j * (v.size() - 1) / (n - 1)];
    v.resize(n);
}

// Independent spatial halves, including independent samples of the local surround. This is a
// second check on activity-only seeds: random peaks, a single hot pixel or a common *estimated*
// neuropil trace should not be enough. Anatomy-only candidates are deliberately exempt (quiet cells).
bool coherent(const std::vector<float>& mov, const SomaEvidence& e, const std::vector<size_t>& mask,
              const std::vector<size_t>& background, const std::atomic<bool>* cancel) {
    std::vector<size_t> cell[2], surround[2];
    const size_t px = size_t(e.height) * e.width;
    for (size_t p : mask) cell[(p / e.width + p % e.width) % 2].push_back(p);
    for (size_t p : background) surround[(p / e.width + p % e.width) % 2].push_back(p);
    std::vector<float> trace[2];
    for (int j = 0; j < 2; ++j) {
        if (cell[j].size() < 3 || surround[j].size() < 4) return false;
        subsample(cell[j], 256), subsample(surround[j], 128);
        trace[j].resize(size_t(e.bins), nan);
    }
    for (int t = 0; t < e.bins && !canceled(cancel); ++t) {
        const float* frame = mov.data() + size_t(t) * px;
        const auto mean = [&](const std::vector<size_t>& region) {
            double v = 0;
            size_t n = 0;
            for (size_t p : region)
                if (core::finiteBits(frame[p])) v += frame[p], ++n;
            return n >= (region.size() + 1) / 2 ? float(v / n) : nan;
        };
        for (int j = 0; j < 2; ++j) trace[j][t] = mean(cell[j]) - mean(surround[j]);
    }
    if (canceled(cancel)) return false;
    const auto a = matchTrace(trace[0], e.halfWindow, e.decay), b = matchTrace(trace[1], e.halfWindow, e.decay);
    Correlation corr;
    double positive = 0, negative = 0;
    for (int t = 0; t < e.bins; ++t)
        if (core::finiteBits(a[t]) && core::finiteBits(b[t])) {
            corr.add(a[t], b[t]);
            positive = std::max(positive, double(std::min(a[t], b[t])));
            negative = std::max(negative, double(std::min(-a[t], -b[t])));
        }
    if (corr.n < 4 || positive < 0.85 * negative) return false;
    // Approximate effective sample count for two traces filtered by the same exponential.
    // A rare event may have low full-record correlation, but must stand out in BOTH halves.
    const double effective = std::max(1.0, corr.n * (1 - e.decay * e.decay) / (1 + e.decay * e.decay));
    const double r = corr.r();
    return (positive >= 2.5 && r >= std::max(0.12, 2.5 / std::sqrt(effective))) ||
           (r > 0.02 && positive >= std::max(3.5, std::sqrt(std::log(double(corr.n))) + 1.0));
}

}  // namespace

bool makeSomaEvidence(const std::vector<float>& mov, int nb, int h, int w, const DetectOptions& o,
                      SomaEvidence& out, std::string& err, const std::atomic<bool>* cancel) {
    out = {};
    if (canceled(cancel)) return err = "Canceled", false;
    if (nb < 2 || h < 1 || w < 1 || mov.size() != size_t(nb) * h * w) return err = "NeoSoma: invalid binned movie", false;
    if (!(o.diameter[0] > 0 && o.diameter[0] <= 200 && o.diameter[1] > 0 && o.diameter[1] <= 200) ||
        !(o.somaTauBins >= 0 && core::finiteBits(o.somaTauBins)) || o.highpassTime < 1 || o.highpassNeuropil < 1)
        return err = "NeoSoma: invalid diameter, decay or high-pass window", false;
    SomaEvidence e;
    e.height = h, e.width = w, e.bins = nb;
    e.radiusY = std::max(2.0, o.diameter[0] / 2), e.radiusX = std::max(2.0, o.diameter[1] / 2);
    e.decay = o.somaTauBins > 0 ? std::exp(-1 / o.somaTauBins) : 0;
    // At least several decay times in the baseline window, with a centred running mean
    // (no block boundaries). The matching never changes the movie used for extraction.
    e.halfWindow = std::min(nb - 1, std::max({2, o.highpassTime / 2, int(std::ceil(std::min(double(nb), 4 * o.somaTauBins)))}));
    ThreadPool pool(o.threads);
    std::vector<float> noise;
    if (!noiseAndMean(mov, e, noise, pool, cancel) ||
        !activityMaps(mov, noise, o.highpassNeuropil, e, pool, cancel)) return err = "Canceled", false;
    if (canceled(cancel)) return err = "Canceled", false;
    // Ring/disc centre proposals in the mean image, normalized by the local uncertainty
    // of the mean. Construct masks later from the real foreground, not centre intensity.
    e.meanSeeds = anatomyResponse(e, pool, cancel);
    if (canceled(cancel)) return err = "Canceled", false;
    anatomyZ(e.meanSeeds, e, cancel);
    if (canceled(cancel)) return err = "Canceled", false;
    e.activitySeeds = dog(e.activity, e, 0.45, 1.0, pool, cancel);
    if (canceled(cancel)) return err = "Canceled", false;
    robustZ(e.activitySeeds, e.samples);
    e.activity = blur(e.activity, h, w, 0.8, 0.8, pool, cancel);  // only for forming masks, after measuring correlation
    if (canceled(cancel)) return err = "Canceled", false;
    out = std::move(e);
    return true;
}

bool detectSomaFromEvidence(const std::vector<float>& mov, const SomaEvidence& e, int y0, int x0, int h, int w,
                            const DetectOptions& o, DetectOutput& out, std::string& err, const std::atomic<bool>* cancel) {
    out = {};
    if (canceled(cancel)) return err = "Canceled", false;
    const int ch = e.height, cw = e.width;
    const size_t px = size_t(ch) * cw;
    if (ch < 1 || cw < 1 || h < ch || w < cw || y0 < 0 || x0 < 0 || y0 > h - ch || x0 > w - cw ||
        e.bins < 2 || mov.size() != size_t(e.bins) * px || !(e.radiusY > 0 && e.radiusY <= 100 && e.radiusX > 0 && e.radiusX <= 100) ||
        e.halfWindow < 0 || e.halfWindow >= e.bins || !(e.decay >= 0 && e.decay <= 1) ||
        e.samples.size() != px || e.meanImg.size() != px || e.meanNoise.size() != px || e.vcorr.size() != px ||
        e.pnr.size() != px || e.activity.size() != px || e.meanSeeds.size() != px || e.activitySeeds.size() != px)
        return err = "NeoSoma: invalid crop or evidence", false;
    if (!(o.somaThreshold > 0 && core::finiteBits(o.somaThreshold)) || !(o.maxOverlap >= 0 && core::finiteBits(o.maxOverlap)))
        return err = "NeoSoma: invalid threshold or overlap", false;
    if (o.area && o.area->size() != px) return err = "NeoSoma: the area's mask is not the movie's size", false;
    std::vector<uint8_t> blocked(px);
    // -1: free, -2: already shared, >=0: index of the sole owning ROI. Protect earlier
    // anatomical masks as well as new ones against aggregate overlap from several other masks.
    std::vector<int> owner(px, -1);
    std::vector<size_t> overlaps;
    const double maxOverlap = std::min(0.5, o.maxOverlap);
    // NeoSoma-first: plausible anatomical cells, including quiet ones, cannot be crowded out by
    // many active dendrite pieces. Next add distinct cells supported only by coherent activity.
    for (bool anatomy : {true, false}) {
        if (int(out.stat.size()) >= o.maxRois) break;
        const auto seeds = peaks(anatomy ? e.meanSeeds : e.activitySeeds, ch, cw, o.somaThreshold, cancel);
        for (const Seed& seed : seeds) {
            if (canceled(cancel)) return err = "Canceled", false;
            if (int(out.stat.size()) >= o.maxRois) break;
            if (blocked[size_t(seed.y) * cw + seed.x]) continue;
            if (!inDetectArea(o, seed.y, seed.x, ch, cw)) continue;  // (2026-12-10) the area: no cell seeded outside
            RoiStat roi;
            std::vector<size_t> mask, background;
            if (!makeMask(e, seed, anatomy, o.connected, roi, mask, background)) continue;
            size_t overlap = 0;
            std::vector<int> newlyShared;
            for (size_t p : mask) {
                overlap += owner[p] != -1;
                if (owner[p] >= 0) newlyShared.push_back(owner[p]);
            }
            if (double(overlap) / mask.size() > maxOverlap) continue;
            std::sort(newlyShared.begin(), newlyShared.end());
            bool acceptable = true;
            for (size_t j = 0; j < newlyShared.size();) {
                const size_t r = size_t(newlyShared[j]);
                size_t end = j + 1;
                while (end < newlyShared.size() && newlyShared[end] == newlyShared[j]) ++end;
                if (double(overlaps[r] + end - j) / out.stat[r].xpix.size() > maxOverlap) { acceptable = false; break; }
                j = end;
            }
            if (!acceptable) continue;
            if (!anatomy && !coherent(mov, e, mask, background, cancel)) continue;
            for (int r : newlyShared) ++overlaps[size_t(r)];
            for (size_t p : mask) owner[p] = owner[p] == -1 ? int(out.stat.size()) : -2;
            overlaps.push_back(overlap);
            for (int y = std::max(0, seed.y - int(std::ceil(e.radiusY))); y <= std::min(ch - 1, seed.y + int(std::ceil(e.radiusY))); ++y)
                for (int x = std::max(0, seed.x - int(std::ceil(e.radiusX))); x <= std::min(cw - 1, seed.x + int(std::ceil(e.radiusX))); ++x) {
                    const double dy = (y - seed.y) / e.radiusY, dx = (x - seed.x) / e.radiusX;
                    if (dy * dy + dx * dx <= 0.75 * 0.75) blocked[size_t(y) * cw + x] = 1;
                }
            for (int& y : roi.ypix) y += y0;
            for (int& x : roi.xpix) x += x0;
            roi.med[0] += y0, roi.med[1] += x0;
            out.stat.push_back(std::move(roi));
        }
    }
    if (canceled(cancel)) return err = "Canceled", false;
    out.meanImg = e.meanImg, out.Vcorr = e.vcorr, out.maxProj = e.pnr;
    out.spatscalePix = int(std::lround(e.radiusY + e.radiusX)), out.found = int(out.stat.size());
    out.limitReached = o.maxRois > 0 && out.found >= o.maxRois;
    auto stats = o;
    stats.diameter[0] = 2 * e.radiusY, stats.diameter[1] = 2 * e.radiusX;
    stats.somaCrop = false;  // already a soma mask, possibly a ring; do not crop the shell in the statistics
    stats.maxOverlap = maxOverlap;  // also populate actual overlap flags when the user allows 100%
    roiStats(out.stat, h, w, stats);
    return canceled(cancel) ? (err = "Canceled", false) : true;
}

bool detectSoma(const std::vector<float>& mov, int nb, int ch, int cw, int y0, int x0, int h, int w,
                const DetectOptions& o, DetectOutput& out, std::string& err, const std::atomic<bool>* cancel) {
    out = {};
    SomaEvidence evidence;
    return makeSomaEvidence(mov, nb, ch, cw, o, evidence, err, cancel) &&
           detectSomaFromEvidence(mov, evidence, y0, x0, h, w, o, out, err, cancel);
}

}  // namespace neo2p
