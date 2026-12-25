// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The 32 planes of a movie resampled to match the diameter, without holding that movie. The arithmetic is that of
// residual_features.cpp and residual_activity.cpp. Statistics along time read a few rows of every bin, those over
// the image read 32 bins at a time. Values of the whole image (its spatial mean in each bin, the medians behind the
// floors) are finished before the pass that needs them. Compiled without contraction or reassociation, as those.

#include "cnn/residual_match.h"
#include "cnn/residual_math.h"
#include "cnn/residual_mean.h"
#include "cnn/scale.h"
#include "finite_bits.h"

#include <atomic>
#include <climits>
#include <cstdio>
#include <limits>

namespace neo2p::cnn::residual {

int minNativeSide(const DetectOptions& options) {
    if (!options.cnnMatchDiameter) return minSide;
    const auto match = matchFactor(options.diameter);
    if (!matchUsable(match) || match.bypass) return minSide;
    int side = minSide;
    while (matchSize(side, match.applied) < minSide) ++side;  // (the factor is matchLow at least)
    return side;
}
namespace {

constexpr int lag = 4;         // bins on either side of a residual
constexpr int lineBins = 16;   // bins resampled together and written across the traces: a cache line of each
constexpr int group = 32;      // bins of one box scan and of one sum over time, as in the reference
constexpr int bandRows = 32;
constexpr int trend = 6;       // bins on either side of the 13-bin mean
constexpr int carried = 2 * trend + 1 + trend;  // prefix sums and values per pixel between groups
constexpr int nearRows = 12;   // rows of the short-range products around a row block (six on either side)
constexpr int farRows = 50;    // rows of a 32 x 32 tile with its anchors, less the last one
constexpr int farLeft = 25, farRight = 10;  // columns beside a strip that its tiles read
constexpr int scaleJobs = 8;   // planes normalized at the same time

// fn(i, scratch) for i < count. Each worker keeps one scratch.
template<class Scratch, class F> void each(ThreadPool& pool, int count, Cancel cancel, F fn) {
    std::atomic<int> next{0};
    pool.run(std::min(pool.size(), count), [&](int) {
        Scratch scratch;
        while (!pool.failed()) {
            checkCancel(cancel);
            const int i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= count) break;
            fn(i, scratch);
        }
    });
}

// fn(y, x, scratch) for a block of pixels, a run of columns at a time.
template<class Scratch, class F>
void eachPixel(ThreadPool& pool, int y0, int y1, int x0, int x1, Cancel cancel, F fn) {
    constexpr int run = 64;
    const int cols = x1 - x0, runs = (cols + run - 1) / run;
    each<Scratch>(pool, (y1 - y0) * runs, cancel, [&](int job, Scratch& s) {
        const int y = y0 + job / runs, first = x0 + job % runs * run;
        for (int x = first; x < std::min(x1, first + run); ++x) fn(y, x, s);
    });
}

// Pixel traces of the most recent `rows` rows of a strip of columns.
struct Traces {
    int cols, rows, length;
    Values data;
    Traces(int cols, int rows, int length) : cols(cols), rows(rows), length(length), data(size_t(cols) * rows * length) {}
    float* at(int y, int x) { return data.data() + (size_t(y % rows) * cols + x) * length; }
};

// The native bins, read on the grid.
struct Source {
    const Values& movie;
    int bins;
    size_t n;
    Resampler to;

    const float* bin(int t) const { return movie.data() + size_t(t) * n; }

    void traces(Traces& dst, int y0, int y1, int x0, ThreadPool& pool, Cancel cancel) const {
        const size_t pixels = size_t(y1 - y0) * dst.cols;
        each<Values>(pool, (bins + lineBins - 1) / lineBins, cancel, [&](int job, Values& part) {
            const int first = job * lineBins, len = std::min(lineBins, bins - first);
            part.resize(pixels * lineBins);
            for (int k = 0; k < len; ++k) to.block(bin(first + k), y0, y1, x0, x0 + dst.cols, part.data() + pixels * k);
            const float* src = part.data();
            for (int y = y0; y < y1; ++y)
                for (int x = 0; x < dst.cols; ++x, ++src) {
                    float* a = dst.at(y, x) + first;
                    for (int k = 0; k < len; ++k) a[k] = src[pixels * k];
                }
        });
    }
};

struct Residual {
    const Values& dc;          // spatial mean of each residual frame
    int count;
    means::Temporal average;

    // v[t] - (v[t - 4] + v[t + 4]) / 2, centred over the image and over time.
    void operator()(const float* v, float* a) const {
        for (int t = 0; t < count; ++t) a[t] = v[t + lag] - (v[t] + v[t + 2 * lag]) * .5f - dc[t];
        centre(a);
    }
    void centre(float* a) const {
        const float mean = average([&](int t) { return a[t]; });
        for (int t = 0; t < count; ++t) a[t] -= mean;
    }
    float rms(const float* a) const { return std::sqrt(average([&](int t) { return square(a[t]); })); }
};

void nativeImages(const Values& movie, int bins, int h, int w, DetectOutput& out, ThreadPool& pool, Cancel cancel) {
    const size_t n = size_t(h) * w;
    out.meanImg.resize(n);
    out.maxProj.resize(n);
    pool.run(h, [&](int y) {
        checkCancel(cancel);
        std::vector<double> sum(w);
        float* top = out.maxProj.data() + size_t(y) * w;
        std::copy_n(movie.data() + size_t(y) * w, w, top);
        for (int t = 0; t < bins; ++t) {
            const float* src = movie.data() + size_t(t) * n + size_t(y) * w;
            for (int x = 0; x < w; ++x) {
                // The resampling would leave out a sample that is not finite.
                if (!core::finiteBits(src[x])) throw std::runtime_error("nonfinite one-second bins");
                top[x] = std::max(top[x], src[x]);
                sum[x] += src[x];
            }
        }
        for (int x = 0; x < w; ++x) out.meanImg[size_t(y) * w + x] = float(sum[x] / bins);
    });
}

// Rows read at a time, and output columns of a strip (all when the traces fit).
struct Strips { int rows, width; };

Strips strips(int bins, int gw, size_t work) {
    const auto columns = [&](int rows) { return work / ((nearRows + farRows + 2 * size_t(rows)) * bins * sizeof(float)); };
    for (const int rows : {64, 32})
        if (columns(rows) >= size_t(gw)) return {rows, gw};
    for (const int rows : {32, 16, 8}) {
        const size_t cols = columns(rows);
        const int width = cols > farLeft + farRight ? int((cols - farLeft - farRight) / 32 * 32) : 0;
        if (width >= 4 * rows) return {rows, std::min(width, gw)};
    }
    return {4, 32};
}

// The traces of a strip and what each worker of Source::traces holds for it.
size_t stripBytes(int bins, int gw, int threads, size_t work) {
    const auto s = strips(bins, gw, work);
    const size_t cols = std::min(gw, s.width == gw ? gw : s.width + farLeft + farRight), rows = s.rows;
    return ((nearRows + rows) * (bins - 2 * lag) + (farRows + rows) * bins + rows * lineBins * threads) * cols * sizeof(float);
}

int blockRows(int bins, int gh, int gw, size_t work) {
    // Beyond about 2^15 pixels a larger block only costs memory.
    const size_t pixels = std::min<size_t>(work / (size_t(bins) * sizeof(float)), 1 << 15);
    return std::clamp<int>(int(pixels / gw), 1, gh);
}

int heldFrames(int bins, size_t n, int threads, size_t work) {
    const auto fit = int64_t(work / (n * sizeof(float)));
    return int(std::clamp<int64_t>(fit, 2 * lag + 1, 2 * lag + std::min(bins, 2 * threads)));
}

// Short-range correlations and skewness of one pixel. z(y, x) gives a trace divided by its rms.
template<class At>
void shortRange(At z, int y, int x, int h, int w, int count, Planes& maps) {
    // Both ends of a directed edge use its correlation. At a replicated boundary the backward contribution is
    // the edge of the clamped pixel. (temporalMaps, one pixel at a time.)
    constexpr int radii[] = {1, 3, 6};
    const size_t i = size_t(y) * w + x;
    const float* a = z(y, x);
    const float *ahead[6], *from[6], *to[6];
    for (int k = 0; k < 3; ++k) {
        const int r = radii[k], left = std::max(0, x - r), above = std::max(0, y - r);
        ahead[2 * k] = z(y, std::min(w - 1, x + r));
        from[2 * k] = z(y, left);
        to[2 * k] = z(y, std::min(w - 1, left + r));
        ahead[2 * k + 1] = z(std::min(h - 1, y + r), x);
        from[2 * k + 1] = z(above, x);
        to[2 * k + 1] = z(std::min(h - 1, above + r), x);
    }
    float skew = 0, corr[6]{};
    for (int start = 0; start < count; start += 24) {
        const int len = std::min(24, count - start);
        skew += timeSum(len, [&](int t) { return square(a[start + t]) * a[start + t]; });
        for (int k = 0; k < 6; ++k) {
            const float forward = timeSum(len, [&](int t) { return a[start + t] * ahead[k][start + t]; });
            const float backward = timeSum(len, [&](int t) { return from[k][start + t] * to[k][start + t]; });
            corr[k] += (forward + backward) * .5f;
        }
    }
    const float inverse = 1.f / count;
    maps[6][i] = skew * inverse;
    for (int k = 0; k < 3; ++k) {
        const float p = corr[2 * k] * inverse, q = corr[2 * k + 1] * inverse;
        maps[7 + k][i] = (p + q) * .5f;
        if (k) maps[9 + k][i] = std::abs(p - q);
    }
}

// Planes 5 .. 15. sd: the rms of the residuals, before its floor.
void relations(const Source& source, const Residual& residual, const Values& sd, int h, int w, size_t work,
               Planes& maps, ThreadPool& pool, Cancel cancel) {
    const int bins = source.bins, count = residual.count, n = h * w;
    const float floor = float(lowerMedian(sd) * .1 + 1.e-4);
    int boundary = 0;
    const auto tiles = referenceTiles(h, w, boundary, cancel);
    // The two phases overlap: their sums stay apart until both are complete.
    std::array<std::array<Values, 5>, 2> sums;
    std::array<std::array<float*, 5>, 2> dst;
    for (int p = 0; p < 2; ++p)
        for (int k = 0; k < 5; ++k) sums[p][k].resize(n), dst[p][k] = sums[p][k].data();
    const auto size = strips(bins, w, work);
    for (int left = 0; left < w; left += size.width) {
        const bool last = left + size.width >= w;
        const int right = last ? w : left + size.width;
        const int x0 = std::max(0, left - farLeft), x1 = last ? w : std::min(w, right + farRight);
        // Tiles are taken by their middle column, in the order their last row is read.
        std::vector<int> order;
        for (int i = 0; i < int(tiles.size()); ++i)
            if (tiles[i].left + 16 >= left && (last || tiles[i].left + 16 < right)) order.push_back(i);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return tiles[a].top < tiles[b].top; });
        Traces near(x1 - x0, nearRows + size.rows, count), far(x1 - x0, farRows + size.rows, bins);
        size_t done = 0;
        for (int first = 0; first < h; first += size.rows) {
            const int end = std::min(h, first + size.rows);
            source.traces(far, first, end, x0, pool, cancel);
            eachPixel<Values>(pool, first, end, x0, x1, cancel, [&](int y, int x, Values& a) {
                const size_t i = size_t(y) * w + x;
                float* v = far.at(y, x - x0);
                a.resize(count);
                residual(v, a.data());
                float noise = 0;
                for (int j = 1; j < count; j += 32)
                    noise += timeSum(std::min(32, count - j), [&](int t) { return square(a[t + j] - a[t + j - 1]); });
                noise = std::max(floor, std::sqrt(noise * (1.f / (2.f * (count - 1)))));
                const float peak = std::clamp(*std::max_element(a.begin(), a.end()) / noise, 0.f, 20.f);
                const float deviation = std::max(floor, sd[i]);
                for (float& value : a) value = std::clamp(value / deviation, -5.f, 5.f);
                residual.centre(a.data());
                const float energy = std::max(1.e-4f, residual.rms(a.data()));
                float* z = near.at(y, x - x0);
                const float norm = energy * std::sqrt(float(count));
                for (int t = 0; t < count; ++t) {
                    z[t] = a[t] / energy;
                    v[t] = half(a[t] / norm);
                    if (!core::finiteBits(v[t])) throw std::runtime_error("nonfinite normalized trace");
                }
                // Columns beside the strip belong to another one.
                if (x >= left && x < right) maps[5][i] = peak;
            });
            const auto z = [&](int y, int x) { return near.at(y, x - x0); };
            struct None {};
            eachPixel<None>(pool, std::max(0, first - nearRows / 2), end == h ? h : std::max(0, end - nearRows / 2), left,
                            right, cancel, [&](int y, int x, None&) { shortRange(z, y, x, h, w, count, maps); });
            const size_t from = done;
            while (done < order.size() && (end == h || tiles[order[done]].top + 41 < end)) ++done;
            const TraceAt at = [&](int position) { return far.at(position / w, position % w - x0); };
            pool.run(int(done - from), [&](int k) {
                checkCancel(cancel);
                const int i = order[from + k], batch = std::min(24, int(tiles.size()) - i / 24 * 24);
                referenceTile(at, count, h, w, tiles[i], batch, dst[i >= boundary]);
            });
        }
    }
    for (int i = 0; i < n; ++i) {
        const float weight = sums[0][4][i] + sums[1][4][i];
        if (!weight) throw std::runtime_error("incomplete reference grid");
        for (int k = 0; k < 4; ++k) maps[12 + k][i] = (sums[0][k][i] + sums[1][k][i]) / weight;
    }
}

// A box mean given its rows from the top. delay: rows between a row becoming ready and its use, at least size / 2.
struct Rolling {
    int r, h, w, block, pushed = 0;
    Values rows;  // prefix sums over the most recent rows
    Rolling(int size, int delay, int h, int w) : r(size / 2), h(h), w(w), block(0), rows(size_t(r + delay + 2) * w) {}
    float* prefix(int k) { return rows.data() + size_t(k) % (rows.size() / w) * w; }
    void reset(int frames) {
        block = scanBlock(h, w, frames);
        pushed = 0;
        std::fill_n(prefix(0), w, 0.f);
    }
    void push(const float* row, float* scratch) {
        addRowMeans(row, w, r, block, scratch, prefix(pushed), prefix(pushed + 1));
        ++pushed;
    }
    bool ready(int y) const { return pushed >= std::min(h, y + r + 1); }
    void mean(int y, float* dst) {
        const int a = std::max(0, y - r), b = std::min(h, y + r + 1);
        const float *top = prefix(a), *bottom = prefix(b);
        for (int x = 0; x < w; ++x) dst[x] = (bottom[x] - top[x]) / (b - a);
    }
};

// One frame of the centre-excluded neighbourhoods, row by row: the 31 x 31 less 17 x 17 background, the frame
// without it, and the 5 x 5 and 11 x 11 means of that around each pixel.
struct Neighbourhoods {
    static constexpr int outerRadius = 15, largeRadius = 5, delay = outerRadius + largeRadius;
    int h, w, centre = 0, next = 0;
    Rolling outer, inner, small, large;
    Values frame, background, difference, scratch;

    Neighbourhoods(int h, int w)
        : h(h), w(w), outer(31, outerRadius, h, w), inner(17, outerRadius, h, w), small(5, largeRadius, h, w),
          large(11, largeRadius, h, w), frame(size_t(delay + 1) * w), background(size_t(largeRadius + 1) * w),
          difference(background.size()), scratch(size_t(w) + 1) {}

    void reset(int frames) {
        centre = next = 0;
        for (auto* box : {&outer, &inner, &small, &large}) box->reset(frames);
    }
    // give(y, v, background, v - background, next two rows to fill) once for each row, in order.
    template<class Give> void push(int y, const float* row, Give give) {
        const auto line = [&](Values& v, int k) { return v.data() + size_t(k) % (v.size() / w) * w; };
        std::copy_n(row, w, line(frame, y));
        outer.push(row, scratch.data());
        inner.push(row, scratch.data());
        for (; centre < h && outer.ready(centre); ++centre) {
            float *bg = line(background, centre), *d = line(difference, centre);
            const float* v = line(frame, centre);
            outer.mean(centre, bg);
            inner.mean(centre, d);
            for (int x = 0; x < w; ++x) {
                bg[x] = (bg[x] * 961 - d[x] * 289) * (1.f / 672);
                d[x] = v[x] - bg[x];
            }
            small.push(d, scratch.data());
            large.push(d, scratch.data());
            for (; next < h && large.ready(next); ++next) {
                const float* e = line(difference, next);
                const auto [a, b] = give(next, line(frame, next), line(background, next), e);
                small.mean(next, a);
                large.mean(next, b);
                for (int x = 0; x < w; ++x) {
                    a[x] = (a[x] * 25 - e[x]) * (1.f / 24);
                    b[x] = (b[x] * 121 - e[x]) * (1.f / 120);
                }
            }
        }
    }
};

// Planes 21 .. 31. mean: the float32 temporal mean, dc: the spatial mean of each frame after it, light: the
// brightness that divides, sd: the relative deviation.
void surroundings(const Source& source, const Values& mean, const Values& dc, const Values& light, const Values& sd,
                  int h, int w, Planes& maps, ThreadPool& pool, Cancel cancel) {
    const int bins = source.bins, n = h * w;
    std::array<Values, 7> agg;
    for (auto& v : agg) v.resize(n);
    std::array<Values, 2> denom{Values(n), Values(n)};
    for (int j : {24, 25}) std::fill(maps[j].begin(), maps[j].end(), -100.f);
    Values state(size_t(n) * carried);
    const int loaded = group + trend, given = std::min(h, bandRows + Neighbourhoods::delay);
    Values raw(size_t(loaded) * bandRows * w), current(size_t(group) * bandRows * w);
    std::array<Values, 5> band;  // v, background, v - background, small and large neighbourhoods
    for (auto& v : band) v.resize(size_t(group) * given * w);
    std::vector<Neighbourhoods> frames(std::min(group, bins), Neighbourhoods(h, w));
    // The second pass needs the scales of the first. It computes the same frames and backgrounds again.
    for (int pass = 0; pass < 2; ++pass) {
        for (int t0 = 0; t0 < bins; t0 += group) {
            const int len = std::min(group, bins - t0), t1 = t0 + len, stop = std::min(bins, t1 + trend);
            const int have = t0 ? std::min(bins, t0 + trend) : 0;  // bins read with the previous group
            for (int k = 0; k < len; ++k) frames[k].reset(len);
            int out0 = 0;
            for (int y0 = 0; y0 < h; y0 += bandRows) {
                const int y1 = std::min(h, y0 + bandRows), out1 = y1 == h ? h : std::max(0, y1 - Neighbourhoods::delay);
                pool.run(stop - have, [&](int k) {
                    checkCancel(cancel);
                    source.to.rows(source.bin(have + k), y0, y1, raw.data() + size_t(k) * bandRows * w);
                });
                // Remove the mean of the pixel, that of the frame and the centred 13-bin mean, whose prefix sum
                // runs from the first bin.
                pool.run(y1 - y0, [&](int row) {
                    checkCancel(cancel);
                    float prefix[carried + group + 1], trace[group + trend];
                    for (int x = 0; x < w; ++x) {
                        const size_t i = size_t(y0 + row) * w + x;
                        const auto sum = [&](int t) -> float& { return prefix[t - t0 + trend]; };
                        float* kept = state.data() + i * carried;
                        if (t0) {
                            for (int t = t0 - trend; t <= have; ++t) sum(t) = kept[t - t0 + trend];
                            for (int t = t0; t < have; ++t) trace[t - t0] = kept[2 * trend + 1 + t - t0];
                        } else sum(0) = 0;
                        for (int t = have; t < stop; ++t) {
                            const float v = raw[(size_t(t - have) * bandRows + row) * w + x] - mean[i] - dc[t];
                            trace[t - t0] = v;
                            sum(t + 1) = sum(t) + v;
                        }
                        for (int k = 0; k < len; ++k) {
                            const int a = std::max(0, t0 + k - trend), b = std::min(bins, t0 + k + trend + 1);
                            current[(size_t(k) * bandRows + row) * w + x] = (trace[k] - (sum(b) - sum(a)) / (b - a)) / light[i];
                        }
                        if (t1 < bins) {
                            for (int t = t1 - trend; t <= stop; ++t) kept[t - t1 + trend] = sum(t);
                            for (int t = t1; t < stop; ++t) kept[2 * trend + 1 + t - t1] = trace[t - t0];
                        }
                    }
                });
                const auto place = [&](int k, int y) { return (size_t(k) * given + y - out0) * w; };
                pool.run(len, [&](int k) {
                    checkCancel(cancel);
                    for (int y = y0; y < y1; ++y)
                        frames[k].push(y, current.data() + (size_t(k) * bandRows + y - y0) * w,
                                       [&](int row, const float* v, const float* bg, const float* d) {
                            const size_t at = place(k, row);
                            std::copy_n(v, w, band[0].data() + at);
                            std::copy_n(bg, w, band[1].data() + at);
                            std::copy_n(d, w, band[2].data() + at);
                            return std::pair(band[3].data() + at, band[4].data() + at);
                        });
                });
                pool.run(out1 - out0, [&](int row) {
                    checkCancel(cancel);
                    for (int x = 0; x < w; ++x) {
                        const size_t i = size_t(out0 + row) * w + x;
                        const auto at = [&](int plane, int t) { return band[plane][place(t, out0 + row) + x]; };
                        if (!pass) {
                            agg[0][i] += timeSum(len, [&](int t) { return square(at(1, t)); });
                            agg[1][i] += timeSum(len, [&](int t) { return at(1, t) * at(0, t); });
                            agg[2][i] += timeSum(len, [&](int t) { return square(at(2, t)); });
                        }
                        for (int j = 0; j < 2; ++j) {
                            if (!pass) {
                                agg[3 + j][i] += timeSum(len, [&](int t) { return square(at(3 + j, t)); });
                                agg[5 + j][i] += timeSum(len, [&](int t) { return at(3 + j, t) * at(2, t); });
                                continue;
                            }
                            float trigger[group];
                            for (int t = 0; t < len; ++t) {
                                const float v = at(3 + j, t);
                                maps[24 + j][i] = std::max(maps[24 + j][i], v);
                                trigger[t] = std::clamp(v / agg[3 + j][i] - 1.5f, 0.f, 6.f);
                            }
                            maps[30 + j][i] += timeSum(len, [&](int t) { return trigger[t] * at(2, t) / agg[2][i]; });
                            denom[j][i] += timeSum(len, [&](int t) { return square(trigger[t]); });
                        }
                    }
                });
                out0 = out1;
            }
        }
        if (!pass) {
            for (auto& plane : agg)
                for (float& v : plane) v *= 1.f / bins;
            for (int k : {0, 2, 3, 4}) root(agg[k]);
        }
    }
    activityPlanes(sd, agg, denom, maps);
}

}  // namespace

void matchedFeatures(Values& movie, int bins, int h, int w, int gh, int gw, Values& planes, DetectOutput& out,
                     ThreadPool& pool, Cancel cancel, size_t work) {
    nativeImages(movie, bins, h, w, out, pool, cancel);
    const int n = gh * gw, count = bins - 2 * lag;
    Planes maps;
    for (auto& m : maps) m.resize(n);
    {
        const Source source{movie, bins, size_t(h) * w, Resampler(h, w, gh, gw)};
        DetectOutput grid;  // the images of the grid and their brightness origin, for the planes only
        grid.meanImg.resize(n);
        grid.maxProj.resize(n);
        Values mean(n), sd(n), dcResidual(count), dcFrame(bins);
        const means::Temporal overBins(bins, n), overLag(bins - 1, n);
        const Residual residual{dcResidual, count, means::Temporal(count, n)};
        struct Work { Values a, prefix; };
        const int rows = blockRows(bins, gh, gw, work);
        const auto eachTrace = [&](auto fn) {
            Traces traces(gw, rows, bins);
            for (int y0 = 0; y0 < gh; y0 += rows) {
                const int y1 = std::min(gh, y0 + rows);
                source.traces(traces, y0, y1, 0, pool, cancel);
                eachPixel<Work>(pool, y0, y1, 0, gw, cancel, [&](int y, int x, Work& s) { fn(size_t(y) * gw + x, traces.at(y, x), s); });
            }
        };

        // Each pixel's mean, in double precision for the projections and in float32 for the activity, and extremes.
        eachTrace([&](size_t i, const float* v, Work&) {
            double sum = 0;
            float top = v[0], low = v[0];
            for (int t = 0; t < bins; ++t) {
                if (!core::finiteBits(v[t])) throw std::runtime_error("nonfinite one-second bins");
                top = std::max(top, v[t]);
                sum += v[t];
            }
            grid.meanImg[i] = float(sum / bins);
            grid.maxProj[i] = top;
            mean[i] = overBins([&](int t) { return low = std::min(v[t], low), v[t]; });
            maps[18][i] = activityLog1p(top - mean[i]);
            maps[19][i] = activityLog1p(std::max(0.f, mean[i] - low));
        });
        const float darkest = *std::min_element(grid.meanImg.begin(), grid.meanImg.end());
        grid.cnn.brightnessOffset = darkest <= -1.f ? -darkest : 0.f;

        // The spatial mean of each residual frame and of each frame less the pixels' means.
        {
            const int held = heldFrames(bins, n, pool.size(), work), step = held - 2 * lag;
            Values frames(size_t(held) * n);
            const auto frame = [&](int t) { return frames.data() + size_t(t % held) * n; };
            for (int t0 = 0; t0 < bins; t0 += step) {
                const int t1 = std::min(bins, t0 + step), first = std::max(0, t0 - 2 * lag);
                pool.run(t1 - t0, [&](int k) {
                    checkCancel(cancel);
                    float* f = frame(t0 + k);
                    source.to.image(source.bin(t0 + k), f);
                    dcFrame[t0 + k] = means::spatial(n, bins, t0 + k, [&](int i) { return f[i] - mean[i]; });
                });
                pool.run(std::max(0, t1 - 2 * lag - first), [&](int k) {
                    checkCancel(cancel);
                    const int t = first + k, start = t / 32 * 32;
                    const float *before = frame(t), *middle = frame(t + lag), *after = frame(t + 2 * lag);
                    dcResidual[t] = means::spatial(n, std::min(32, count - start), t - start,
                                                   [&](int i) { return middle[i] - (before[i] + after[i]) * .5f; });
                });
            }
        }

        // The deviation of the residuals, and that of the bins without the 13-bin mean.
        eachTrace([&](size_t i, const float* v, Work& s) {
            s.a.resize(bins);
            s.prefix.resize(size_t(bins) + 1);
            residual(v, s.a.data());
            maps[3][i] = residual.rms(s.a.data());
            for (int t = 0; t < bins; ++t) {
                s.a[t] = v[t] - mean[i] - dcFrame[t];
                s.prefix[t + 1] = s.prefix[t] + s.a[t];
            }
            for (int t = 0; t < bins; ++t) {
                const int a = std::max(0, t - trend), b = std::min(bins, t + trend + 1);
                s.a[t] -= (s.prefix[b] - s.prefix[a]) / (b - a);
            }
            sd[i] = std::sqrt(std::max(1.e-4f, overBins([&](int t) { return square(s.a[t]); })));
            maps[20][i] = overLag([&](int t) { return s.a[t] * s.a[t + 1]; });
        });

        relations(source, residual, maps[3], gh, gw, work, maps, pool, cancel);
        for (int i = 0; i < n; ++i) {
            maps[0][i] = projectionLog(grid.meanImg[i] + grid.cnn.brightnessOffset);
            maps[3][i] = projectionLog(maps[3][i]);
        }
        localBrightness(maps, gh, gw, pool, cancel);

        Values light = mean;
        shiftBrightness(light, grid);
        contrast(light, gh, gw, maps);
        divideBrightness(light, sd, maps);
        surroundings(source, mean, dcFrame, light, sd, gh, gw, maps, pool, cancel);
        out.cnn.brightnessOffset = grid.cnn.brightnessOffset;
    }
    Values{}.swap(movie);
    planes.resize(size_t(n) * channels);
    for (int first = 0; first < channels; first += scaleJobs)
        pool.run(std::min(scaleJobs, channels - first), [&](int k) {
            checkCancel(cancel);
            scale(maps[first + k], planes.data() + size_t(n) * (first + k));
            Values{}.swap(maps[first + k]);
        });
}

MatchMemory matchMemory(int bins, int h, int w, int gh, int gw, int threads, bool diagnostics, size_t work) {
    const auto bytes = [](long double v) { return v < 1.8e19L ? uint64_t(v) : std::numeric_limits<uint64_t>::max(); };
    constexpr long double f = sizeof(float), mib = 1 << 20;
    const long double native = (long double)h * w, n = (long double)gh * gw;
    MatchMemory m;
    m.movie = bytes(f * bins * native);
    // The planes, the images of the grid (mean twice, maximum, deviation) and the native ones, in every pass.
    const long double held = f * (36 * n + 2 * native);
    const long double block = f * (bins + lineBins * (long double)threads) * blockRows(bins, gh, gw, work) * gw;
    const long double frames = f * heldFrames(bins, size_t(n), threads, work) * n;
    const long double tiles = f * 10 * n + stripBytes(bins, gw, threads, work) + threads * f * (16.L * bins + 32 * 34 * 34);
    // Sums over the neighbourhoods, prefix sums between groups, and the rows of 32 bins.
    const long double rows = (group + trend) * bandRows + group * bandRows + 5 * group * (bandRows + Neighbourhoods::delay) +
                             group * (32 + 25 + 9 + 12 + 21 + 2 * 6 + 1);
    const long double around = f * ((9 + carried + 1) * n + rows * gw);
    const long double normalized = f * (2 * channels + scaleJobs) * n + f * 2 * native;
    // A few traces and rows of work of each worker.
    const long double scratch = threads * f * 4.L * (bins + gw);
    m.features = bytes(held + std::max({block, frames, tiles, around}) + scratch + 16 * mib);
    // After the bins are released: the planes with their smoothed copy, or that copy with the 24 encoded and the
    // probability channels of the eight views at a quarter of the pixels, and the tiles of the encoder.
    const long double dense = directions * (n / 4) * f + directions * 24 * 2.L * (gh / 2 + 16.L) * (gw / 2 + 16.L);
    const long double encoder = f * (640.L * 640 * channels + 320.L * 320 * (3 * 64 + 48 + 24 + 5));
    const long double kept = diagnostics ? f * channels * n : 0;
    m.inference = bytes(std::max(normalized, kept + f * channels * n + dense + encoder + f * 4 * native) + 32 * mib);
    return m;
}

std::string matchMemoryError(int bins, int h, int w, int gh, int gw, int threads, uint64_t available, bool diagnostics) {
    const auto m = matchMemory(bins, h, w, gh, gw, threads, diagnostics);
    // The one-second bins are already in memory, and released before the inference.
    const uint64_t after = m.inference > m.movie ? m.inference - m.movie : 0;
    if (std::max(m.features, after) <= available) return {};
    const auto gib = [](uint64_t v) { return double(v) / double(1ull << 30); };
    char text[480];
    std::snprintf(text, sizeof text,
                  "not enough memory to match the diameter (%d x %d px resampled to %d x %d px). Besides the one-second bins "
                  "(%.2f GiB, %d bins) the feature planes need about %.2f GiB; the inference, after the bins are released, "
                  "%.2f GiB. About %.2f GiB is available. Use a diameter closer to 12 px or a smaller area.",
                  h, w, gh, gw, gib(m.movie), bins, gib(m.features), gib(m.inference), gib(available));
    return text;
}

std::string matchRegionsError(size_t candidates, uint64_t available) {
    const uint64_t bytes = uint64_t(candidates) * (window * window * sizeof(float) + 2 * sizeof(int64_t));
    if (bytes <= available) return {};
    char text[240];
    std::snprintf(text, sizeof text,
                  "not enough memory to keep the regions of %zu candidates for --cnn-diagnostics (%.2f GiB, about %.2f GiB is "
                  "available). Run without the diagnostics.",
                  candidates, double(bytes) / double(1ull << 30), double(available) / double(1ull << 30));
    return text;
}

NativeGrid::NativeGrid(int h, int w, int gh, int gw)
    : h(h), w(w), fy(double(gh) / h), fx(double(gw) / w),
      minArea(std::max(4, int(std::floor(residual::minArea / (fy * fx) + .5)))) {}

int NativeGrid::pixel(double centre, int length) {
    return std::clamp(int(std::ceil(centre - .5)), 0, length - 1);
}

NativeRegion nativeRegion(const NativeGrid& grid, int py, int px, const float* region) {
    // Native pixel i is at (i + 0.5) f - 0.5 on the grid, less the region's first row (or column) 2 p - 14.
    struct Axis {
        std::vector<int> pixel, sample;  // sample: the first of the two, plus one
        std::vector<double> fraction;
        Axis(int length, double f, int p) {
            const int origin = 2 * p - (patch - 1);
            for (int i = std::max(0, int((origin - .5) / f - .5) - 2); i < length; ++i) {
                const double at = (i + .5) * f - .5 - origin, below = std::floor(at);
                if (below < -1) continue;
                if (below >= window) break;
                pixel.push_back(i);
                sample.push_back(int(below) + 1);
                fraction.push_back(at - below);
            }
        }
    };
    const Axis rows(grid.h, grid.fy, py), cols(grid.w, grid.fx, px);
    const auto value = [&](int y, int x) {
        return y < 1 || x < 1 || y > window || x > window ? 0. : double(region[(y - 1) * window + x - 1]);
    };
    const double cy = grid.centre(py, grid.fy), cx = grid.centre(px, grid.fx);
    double nearest = std::numeric_limits<double>::infinity();
    NativeRegion out;
    for (size_t j = 0; j < rows.pixel.size(); ++j) {
        const int y = rows.sample[j];
        const double vy = rows.fraction[j];
        for (size_t i = 0; i < cols.pixel.size(); ++i) {
            const int x = cols.sample[i];
            const double vx = cols.fraction[i];
            const double z = (1 - vy) * ((1 - vx) * value(y, x) + vx * value(y, x + 1)) +
                             vy * ((1 - vx) * value(y + 1, x) + vx * value(y + 1, x + 1));
            if (!(z >= maskCut)) continue;
            const double dy = rows.pixel[j] - cy, dx = cols.pixel[i] - cx, distance = dy * dy + dx * dx;
            if (distance < nearest) nearest = distance, out.nearest = out.y.size();
            out.y.push_back(rows.pixel[j]);
            out.x.push_back(cols.pixel[i]);
            out.value.push_back(float(z));
        }
    }
    return out;
}

}  // namespace neo2p::cnn::residual
