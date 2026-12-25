// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "cnn/residual_features.h"
#include "cnn/residual_math.h"
#include "cnn/residual_mean.h"
#include "finite_bits.h"

#include <cstring>
#if defined(_WIN32) && defined(__INTEL_LLVM_COMPILER)
#include <windows.h>
#endif

namespace neo2p::cnn::residual {

float projectionLog(float x) {
#if defined(_WIN32) && defined(__INTEL_LLVM_COMPILER)
    // NumPy on Windows and MinGW use the system CRT's binary32 log1p.
    // icx links its own math library even in strict mode. Select the CRT
    // only for these two projections, leaving the rest of the program alone.
    struct Log {
        using Fn = float (__cdecl *)(float);
        HMODULE library = LoadLibraryExW(L"ucrtbase.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        Fn fn = library ? reinterpret_cast<Fn>(GetProcAddress(library, "log1pf")) : nullptr;
        ~Log() { if (library) FreeLibrary(library); }
    };
    static const Log crt;
    if (crt.fn) return crt.fn(x);
#endif
    return std::log1p(x);
}

static int reflect(int x, int length) {
    // The largest radius is 48 and both axes have at least 96 samples.
    if (x < 0) return -1 - x;
    return x < length ? x : 2 * length - 1 - x;
}

// scipy.ndimage.gaussian_filter: separable, reflect about the outer pixel
// edge, truncate at four sigma and store float32 after each axis.
static Values gaussian(const Values& input, int h, int w, double sigma, ThreadPool& pool, Cancel cancel) {
    const int r = int(4 * sigma + .5);
    std::vector<double> kernel(r + 1);
    double sum = 0;
    for (int i = 0; i <= r; ++i) {
        kernel[i] = std::exp(-.5 * i * i / (sigma * sigma));
        sum += kernel[i] * (i ? 2 : 1);
    }
    for (double& v : kernel) v /= sum;
    Values temp(input.size()), result(input.size());
    for (int axis = 0; axis < 2; ++axis) {
        const auto& src = axis ? temp : input;
        auto& dst = axis ? result : temp;
        pool.run(h, [&](int y) {
            checkCancel(cancel);
            for (int x = 0; x < w; ++x) {
                const int i = y * w + x;
                double v = src[i] * kernel[0];
                for (int d = r; d > 0; --d) {
                    const int a = axis ? y * w + reflect(x - d, w) : reflect(y - d, h) * w + x;
                    const int b = axis ? y * w + reflect(x + d, w) : reflect(y + d, h) * w + x;
                    v += (double(src[a]) + src[b]) * kernel[d];
                }
                dst[i] = float(v);
            }
        });
    }
    return result;
}

namespace {

using Vector = std::array<float, 16>;

float sum16(Vector v) {
    // Adjacent pairs first, then groups of four, eight and sixteen, as
    // in the contiguous last-axis reduction of the anchor vectors.
    for (int step : {1, 2, 4, 8})
        for (int i = 0; i < 16; i += 2 * step) v[i] += v[i + step];
    return v[0];
}

ReferenceTile referenceGrid(int h, int w, int top, int left) {
    ReferenceTile tile{top, left};
    for (int dy : {-25, -12, 0, 12, 25}) {
        for (int dx : {-25, -12, 0, 12, 25}) {
            const int y = top + 16 + dy, x = left + 16 + dx;
            if (std::max(std::abs(dy), std::abs(dx)) != 25 || unsigned(y) >= unsigned(h) || unsigned(x) >= unsigned(w))
                continue;
            tile.positions[tile.used++] = y * w + x;
        }
    }
    return tile;
}

}  // namespace

std::vector<ReferenceTile> referenceTiles(int h, int w, int& boundary, Cancel cancel) {
    std::vector<ReferenceTile> tiles;
    boundary = 0;
    for (int phase : {0, 16}) {
        boundary = int(tiles.size());
        for (int y = -phase; y < h; y += 32) {
            checkCancel(cancel);
            for (int x = -phase; x < w; x += 32) {
                const auto tile = referenceGrid(h, w, y, x);
                if (tile.used >= 3) tiles.push_back(tile);
            }
        }
    }
    return tiles;
}

void referenceTile(const TraceAt& traces, int count, int h, int w, const ReferenceTile& tile, int batch,
                   const std::array<float*, 5>& sums) {
    const auto& [top, left, used, positions] = tile;
    const int prefix = anchorPrefix(count, batch);
    std::vector<Vector> anchors(count);
    for (int k = 0; k < used; ++k) {
        const auto* a = traces(positions[k]);
        for (int t = 0; t < count; ++t) anchors[t][k] = a[t];
    }
    // The one-pixel halo gives all four neighbours the same anchor set.
    std::vector<Vector> centered(34 * 34), unit(34 * 34);
    for (int i = 0; i < 34 * 34; ++i) {
        const int y = std::clamp(top - 1 + i / 34, 0, h - 1);
        const int x = std::clamp(left - 1 + i % 34, 0, w - 1);
        const auto* p = traces(y * w + x);
        Vector corr{};
        for (int k = 0; k < used; ++k)
            corr[k] = half(anchorDot(p, [&](int t) { return anchors[t][k]; }, count, prefix));
        const float mean = sum16(corr) / used;
        Vector sq{};
        for (int k = 0; k < used; ++k) {
            centered[i][k] = corr[k] - mean;
            sq[k] = square(centered[i][k]);
        }
        const float norm = std::max(.02f, std::sqrt(sum16(sq)));
        for (int k = 0; k < used; ++k) unit[i][k] = centered[i][k] / norm;
    }
    for (int y = std::max(0, top); y < std::min(h, top + 32); ++y) {
        for (int x = std::max(0, left); x < std::min(w, left + 32); ++x) {
            const int i = (y - top + 1) * 34 + x - left + 1, p = y * w + x;
            float similarity[4], rms = 0;
            int dir = 0;
            for (const int delta : {-34, 34, -1, 1}) {
                Vector dot, gap;
                for (int k = 0; k < 16; ++k) {
                    dot[k] = unit[i][k] * unit[i + delta][k];
                    gap[k] = square(centered[i][k] - centered[i + delta][k]);
                }
                similarity[dir++] = sum16(dot);
                rms += std::sqrt(sum16(gap) / used);
            }
            const auto& s = similarity;
            sums[0][p] += (s[0] + s[1] + s[2] + s[3]) * .25f;
            sums[1][p] += std::min({s[0], s[1], s[2], s[3]});
            sums[2][p] += rms * .25f;
            sums[3][p] += std::abs(s[0] + s[1] - s[2] - s[3]) * .5f;
            sums[4][p] += 1;
        }
    }
}

namespace {

void referenceMaps(Values& traces, const Values& energy, int count, int h, int w,
                   Planes& maps, ThreadPool& pool, Cancel cancel) {
    const int n = h * w;
    pool.run(h, [&](int y) {
        checkCancel(cancel);
        for (int i = y * w; i < (y + 1) * w; ++i) {
            float* a = traces.data() + size_t(i) * count;
            const float norm = energy[i] * std::sqrt(float(count));
            for (int t = 0; t < count; ++t) {
                a[t] = half(a[t] / norm);
                if (!core::finiteBits(a[t])) throw std::runtime_error("nonfinite normalized trace");
            }
        }
    });
    Values weight(n);
    // The reference batches valid tiles across both phases. Keep the
    // phases separate for host writes, which are disjoint within a phase.
    int boundary = 0;
    const auto tiles = referenceTiles(h, w, boundary, cancel);
    const TraceAt at = [&](int position) { return traces.data() + size_t(position) * count; };
    const std::array<float*, 5> sums{maps[12].data(), maps[13].data(), maps[14].data(), maps[15].data(), weight.data()};
    int start = 0;
    for (int end : {boundary, int(tiles.size())}) {
        pool.run(end - start, [&](int index) {
            checkCancel(cancel);
            const int i = start + index;
            const int batch = std::min(24, int(tiles.size()) - i / 24 * 24);
            referenceTile(at, count, h, w, tiles[i], batch, sums);
        });
        start = end;
    }
    for (int i = 0; i < n; ++i) {
        if (!weight[i]) throw std::runtime_error("incomplete reference grid");
        for (int c = 12; c < 16; ++c) maps[c][i] /= weight[i];
    }
}

void temporalMaps(const Values& traces, const Values& energy, int count, int h, int w,
                  Planes& maps, ThreadPool& pool, Cancel cancel) {
    // Both ends of a directed edge use its correlation. At a replicated
    // boundary the backward contribution is the shifted *edge* value.
    const int n = h * w;
    std::array<Values, 6> corr;
    for (auto& v : corr) v.resize(n);
    Values edges(size_t(n) * 6), z;
    for (int start = 0; start < count; start += 24) {
        const int len = std::min(24, count - start);
        z.resize(size_t(n) * len);
        pool.run(h, [&](int y) {
            checkCancel(cancel);
            for (int i = y * w; i < (y + 1) * w; ++i) {
                auto* dst = z.data() + size_t(i) * len;
                const auto* src = traces.data() + size_t(i) * count + start;
                for (int t = 0; t < len; ++t) dst[t] = src[t] / energy[i];
                maps[6][i] += timeSum(len, [&](int t) { return square(dst[t]) * dst[t]; });
            }
        });
        pool.run(h, [&](int y) {
            checkCancel(cancel);
            for (int x = 0; x < w; ++x) {
                const int i = y * w + x;
                const auto* a = z.data() + size_t(i) * len;
                int k = 0;
                for (int r : {1, 3, 6}) {
                    for (int j : {y * w + std::min(w - 1, x + r), std::min(h - 1, y + r) * w + x}) {
                        const auto* b = z.data() + size_t(j) * len;
                        edges[size_t(i) * 6 + k++] = timeSum(len, [&](int t) { return a[t] * b[t]; });
                    }
                }
            }
        });
        pool.run(h, [&](int y) {
            checkCancel(cancel);
            for (int x = 0; x < w; ++x) {
                const int i = y * w + x;
                int k = 0;
                for (int r : {1, 3, 6}) {
                    for (int j : {y * w + std::max(0, x - r), std::max(0, y - r) * w + x}) {
                        corr[k][i] += (edges[size_t(i) * 6 + k] + edges[size_t(j) * 6 + k]) * .5f;
                        ++k;
                    }
                }
            }
        });
    }
    // The CUDA operator for division by a scalar multiplies by its float
    // reciprocal. Keep tensor-to-tensor divisions (e.g. by energy) separate.
    const float inverse = 1.f / count;
    for (int i = 0; i < n; ++i) {
        maps[6][i] *= inverse;
        for (int k = 0; k < 3; ++k) {
            const float a = corr[2 * k][i] * inverse, b = corr[2 * k + 1][i] * inverse;
            maps[7 + k][i] = (a + b) * .5f;
            if (k) maps[9 + k][i] = std::abs(a - b);
        }
    }
}

void project(const Values& movie, int bins, int h, int w, Planes& maps, DetectOutput& out,
             ThreadPool& pool, Cancel cancel) {
    const int n = h * w, count = bins - 8;
    Values res(size_t(count) * n), energy(n), dc(count);
    out.meanImg.resize(n);
    out.maxProj.resize(n);
    pool.run(count, [&](int t) {
        checkCancel(cancel);
        const auto* src = movie.data() + size_t(t) * n;
        // The reference materializes each batch of differences separately.
        const int start = t / 32 * 32;
        dc[t] = means::spatial(n, std::min(32, count - start), t - start, [&](int i) {
            return src[4ull * n + i] - (src[i] + src[8ull * n + i]) * .5f;
        });
    });
    const means::Temporal average(count, n);
    // Store pixel traces contiguously for the short-range and anchor products.
    pool.run(h, [&](int y) {
        checkCancel(cancel);
        for (int i = y * w; i < (y + 1) * w; ++i) {
            double sum = 0;
            float mx = movie[i];
            auto* a = res.data() + size_t(i) * count;
            for (int t = 0; t < bins; ++t) {
                const auto* src = movie.data() + size_t(t) * n + i;
                if (!core::finiteBits(*src)) throw std::runtime_error("nonfinite one-second bins");
                mx = std::max(mx, *src);
                sum += *src;
                if (t < count) a[t] = src[4ull * n] - (src[0] + src[8ull * n]) * .5f - dc[t];
            }
            out.meanImg[i] = float(sum / bins);
            out.maxProj[i] = mx;
            const float avg = average([&](int t) { return a[t]; });
            for (int t = 0; t < count; ++t) a[t] -= avg;
            maps[3][i] = std::sqrt(average([&](int t) { return square(a[t]); }));
        }
    });
    // Signed recordings can have a dark pedestal outside log1p's domain.
    // Only then move the dimmest temporal mean to zero for brightness
    // features. Keep the measured images and all temporal differences intact.
    const float darkest = *std::min_element(out.meanImg.begin(), out.meanImg.end());
    out.cnn.brightnessOffset = darkest <= -1.f ? -darkest : 0.f;
    const float floor = float(lowerMedian(maps[3]) * .1 + 1.e-4);
    pool.run(h, [&](int y) {
        checkCancel(cancel);
        for (int i = y * w; i < (y + 1) * w; ++i) {
            maps[0][i] = projectionLog(out.meanImg[i] + out.cnn.brightnessOffset);
            auto* a = res.data() + size_t(i) * count;
            float noise = 0;
            for (int j = 1; j < count; j += 32)
                noise += timeSum(std::min(32, count - j), [&](int t) { return square(a[t + j] - a[t + j - 1]); });
            noise = std::max(floor, std::sqrt(noise * (1.f / (2.f * (count - 1)))));
            maps[5][i] = std::clamp(*std::max_element(a, a + count) / noise, 0.f, 20.f);
            const float sd = std::max(floor, maps[3][i]);
            maps[3][i] = projectionLog(maps[3][i]);
            for (int t = 0; t < count; ++t) a[t] = std::clamp(a[t] / sd, -5.f, 5.f);
            const float avg = average([&](int t) { return a[t]; });
            for (int t = 0; t < count; ++t) a[t] -= avg;
            energy[i] = std::max(1.e-4f, std::sqrt(average([&](int t) { return square(a[t]); })));
        }
    });
    temporalMaps(res, energy, count, h, w, maps, pool, cancel);
    referenceMaps(res, energy, count, h, w, maps, pool, cancel);
    localBrightness(maps, h, w, pool, cancel);
}

}  // namespace

void localBrightness(Planes& maps, int h, int w, ThreadPool& pool, Cancel cancel) {
    const int n = h * w;
    for (int src : {0, 3}) {
        const auto fine = gaussian(maps[src], h, w, 1.5, pool, cancel);
        for (int k = 1; k <= (src == 0 ? 2 : 1); ++k) {
            auto& dst = maps[src + k];
            dst = gaussian(maps[src], h, w, k * 6., pool, cancel);
            for (int i = 0; i < n; ++i) dst[i] = fine[i] - dst[i];
        }
    }
}

void scale(const Values& plane, float* dst) {
    if (std::any_of(plane.begin(), plane.end(), [](float v) { return !core::finiteBits(v); }))
        throw std::runtime_error("nonfinite feature plane");
    Values temp = plane;
    auto quantile = [&](double p) {
        const double rank = p * (temp.size() - 1);
        auto i = temp.begin() + size_t(rank);
        std::nth_element(temp.begin(), i, temp.end());
        const double delta = rank - size_t(rank);
        if (!delta) return double(*i);
        const double a = *i, b = *std::min_element(i + 1, temp.end());
        return a + (b - a) * delta;
    };
    const double lo = quantile(.02), mid = quantile(.5), hi = quantile(.98);
    const double divisor = std::max(.001, .5 * (hi - lo));
    for (size_t i = 0; i < plane.size(); ++i) dst[i] = float(std::clamp((plane[i] - mid) / divisor, -4., 4.));
}

void features(Values& movie, int bins, int h, int w, Values& planes,
              DetectOutput& out, ThreadPool& pool, Cancel cancel) {
    Planes maps;
    const size_t n = size_t(h) * w;
    for (auto& m : maps) m.resize(n);
    project(movie, bins, h, w, maps, out, pool, cancel);
    activity(movie, bins, h, w, maps, out, pool, cancel);
    Values{}.swap(movie);
    planes.resize(n * channels);
    pool.run(channels, [&](int c) {
        checkCancel(cancel);
        scale(maps[c], planes.data() + n * c);
    });
}

void smooth(const Values& planes, int h, int w, Values& smoothed, ThreadPool& pool, Cancel cancel) {
    smoothed.resize(planes.size());
    pool.run(channels, [&](int c) {
        checkCancel(cancel);
        auto* dst = smoothed.data() + size_t(c) * h * w;
        const auto* src = planes.data() + size_t(c) * h * w;
        Values row(w);
        for (int y = 0; y < h; ++y) {
            const auto* cur = src + y * w;
            const auto* above = y ? cur - w : cur;
            const auto* below = y + 1 < h ? cur + w : cur;
            for (int x = 0; x < w; ++x)
                row[x] = cur[x] * .75f + (above[x] + below[x]) * .125f;
            for (int x = 0; x < w; ++x)
                *dst++ = row[x] * .75f + (row[std::max(x - 1, 0)] + row[std::min(x + 1, w - 1)]) * .125f;
        }
    });
}

}  // namespace neo2p::cnn::residual
