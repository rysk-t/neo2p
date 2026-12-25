// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "cnn/residual_features.h"
#include "cnn/residual_mean.h"

namespace neo2p::cnn::residual {

static int ceilLog2(size_t n) {
    int p = 0;
    for (--n; n; n >>= 1) ++p;
    return p;
}

// log(2^e * (1 + t)) = e * ln(2) + t + t^2 * P(t). The two binary32
// polynomials use different reduction intervals. Their coefficients and
// rounding points describe the scalar logf/log1pf operations in the CUDA
// 12.8 reference environment, independent of any model or input. A single
// ulp in log brightness is magnified in the moving second moment.
template<bool plusOne>
static float activityLogOf(float x) {
    constexpr float logCoeffs[] = {-.130188569f, .1408461f, -.121486276f, .1398061f,
                                   -.166842356f, .200123f, -.249996692f, .333331823f, -.5f};
    constexpr float log1pCoeffs[] = {-.0453486145f, .105468884f, -.132297039f, .144914463f,
                                     -.166415647f, .199888676f, -.250001967f, .3333351f, -.5f};
    const auto& coefficients = plusOne ? log1pCoeffs : logCoeffs;
    const float value = plusOne ? 1.f + x : x;
    if (!(value > 0.f) || !std::isfinite(value)) throw std::runtime_error("invalid activity logarithm");
    int e;
    const float m = std::frexp(value, &e);
    if (m < (plusOne ? .75f : 2.f / 3)) --e;
    // Retain small x even if computing 1 + x rounded it away.
    const float t = plusOne ? std::ldexp(x, -e) + (std::ldexp(1.f, -e) - 1.f)
                            : std::ldexp(x, -e) - 1.f;
    float p = coefficients[0];
    for (size_t i = 1; i < std::size(coefficients); ++i) p = std::fma(p, t, coefficients[i]);
    return std::fma(float(e), .6931471805599453f, std::fma(t * p, t, t));
}

float activityLog(float x) { return activityLogOf<false>(x); }
float activityLog1p(float x) { return activityLogOf<true>(x); }

// Separable box mean. Reproduce the float32 row scan used for the training
// features. Even a last-bit change in E[x^2] - E[x]^2 can move a peak.
int scanBlock(int h, int w, int frames) {
    return 2 << std::clamp((9 + ceilLog2(w) - ceilLog2(size_t(frames) * h)) / 2, 4, 9);
}

void addRowMeans(const float* src, int w, int r, int block, float* sums, const float* above, float* dst) {
    sums[0] = 0;
    auto* row = sums + 1;
    std::copy_n(src, w, row);
    for (int i = 0; i < w; i += block) {
        if (i) row[i] += row[i - 1];
        const int stop = std::min(i + block, w);
        for (int step = 1; step < block; step *= 2) {
            for (int mid = i + step; mid < stop; mid += 2 * step) {
                const float carry = row[mid - 1];
                for (int j = mid; j < std::min(stop, mid + step); ++j) row[j] += carry;
            }
        }
    }
    for (int x = 0; x < w; ++x) {
        const int a = std::max(0, x - r), b = std::min(w, x + r + 1);
        dst[x] = above[x] + (sums[b] - sums[a]) / (b - a);
    }
}

static void box(const float* src, int h, int w, int size, int frames, float* dst) {
    const int r = size / 2, block = scanBlock(h, w, frames);
    Values sums(size_t(w) + 1), rows(size_t(h + 1) * w);
    for (int y = 0; y < h; ++y)
        addRowMeans(src + y * w, w, r, block, sums.data(), rows.data() + size_t(y) * w, rows.data() + size_t(y + 1) * w);
    for (int y = 0; y < h; ++y) {
        const int a = std::max(0, y - r), b = std::min(h, y + r + 1);
        for (int x = 0; x < w; ++x)
            dst[y * w + x] = (rows[b * w + x] - rows[a * w + x]) / (b - a);
    }
}

void contrast(const Values& mean, int h, int w, Planes& maps) {
    const int n = h * w;
    Values log(n), sq(n), center(n), scale(n), local(n);
    for (int i = 0; i < n; ++i) {
        log[i] = activityLog1p(mean[i]);
        sq[i] = square(log[i]);
    }
    box(log.data(), h, w, 21, 1, center.data());
    box(sq.data(), h, w, 21, 1, scale.data());
    box(log.data(), h, w, 5, 1, local.data());
    for (int i = 0; i < n; ++i) {
        const float s = std::sqrt(std::max(.0004f, scale[i] - square(center[i])));
        maps[16][i] = (log[i] - center[i]) / s;
        maps[17][i] = (log[i] - local[i]) / s;
    }
}

// Use the same brightness origin as the projections for both local contrast
// and background division. At the log boundary the float32 reduction can
// round down to -1 even when the more precise projection mean is in range.
void shiftBrightness(Values& mean, const DetectOutput& projections) {
    const float offset = projections.cnn.brightnessOffset;
    for (size_t i = 0; i < mean.size(); ++i) {
        mean[i] += offset;
        if (mean[i] <= -1.f) mean[i] = projections.meanImg[i] + offset;
    }
}

void divideBrightness(Values& mean, Values& sd, Planes& maps) {
    const float sdFloor = lowerMedian(sd) * .1f + 1.e-4f, meanFloor = lowerMedian(mean) * .1f + 1.f;
    for (size_t i = 0; i < mean.size(); ++i) {
        mean[i] = std::max(meanFloor, mean[i]);
        sd[i] = std::max(sdFloor, sd[i]);
        maps[20][i] /= square(sd[i]);
        sd[i] /= mean[i];
    }
}

static void detrend(Values& movie, int bins, int h, int w, const DetectOutput& projections, Planes& maps, Values& sd,
             ThreadPool& pool, Cancel cancel) {
    const int n = h * w;
    Values mean(n);
    const means::Temporal average(bins, n), lagAverage(bins - 1, n);
    pool.run(h, [&](int y) {
        checkCancel(cancel);
        for (int i = y * w; i < (y + 1) * w; ++i) {
            float low = movie[i];
            mean[i] = average([&](int t) {
                const float v = movie[size_t(t) * n + i];
                low = std::min(v, low);
                return v;
            });
            maps[18][i] = activityLog1p(projections.maxProj[i] - mean[i]);
            maps[19][i] = activityLog1p(std::max(0.f, mean[i] - low));
        }
    });
    pool.run(bins, [&](int t) {
        checkCancel(cancel);
        auto* frame = movie.data() + size_t(t) * n;
        for (int i = 0; i < n; ++i) frame[i] -= mean[i];
        const float dc = means::spatial(n, bins, t, [&](int i) { return frame[i]; });
        for (int i = 0; i < n; ++i) frame[i] -= dc;
    });

    // After centring in the measured units.
    shiftBrightness(mean, projections);
    contrast(mean, h, w, maps);

    // The trend is the centred 13-bin mean, clipped at the two ends.
    // Keeping just one prefix per worker avoids another full movie.
    pool.run(h, [&](int y) {
        checkCancel(cancel);
        Values prefix(size_t(bins) + 1), trace(bins);
        for (int i = y * w; i < (y + 1) * w; ++i) {
            for (int t = 0; t < bins; ++t) {
                trace[t] = movie[size_t(t) * n + i];
                prefix[t + 1] = prefix[t] + trace[t];
            }
            for (int t = 0; t < bins; ++t) {
                const int a = std::max(0, t - 6), b = std::min(bins, t + 7);
                trace[t] -= (prefix[b] - prefix[a]) / (b - a);
                movie[size_t(t) * n + i] = trace[t];
            }
            sd[i] = std::sqrt(std::max(1.e-4f, average([&](int t) { return square(trace[t]); })));
            maps[20][i] = lagAverage([&](int t) { return trace[t] * trace[t + 1]; });
        }
    });
    divideBrightness(mean, sd, maps);
    pool.run(bins, [&](int t) {
        checkCancel(cancel);
        auto* frame = movie.data() + size_t(t) * n;
        for (int i = 0; i < n; ++i) frame[i] /= mean[i];
    });
}

void root(Values& plane) {
    const float floor = std::sqrt(lowerMedian(plane)) * .07f + 1.e-6f;
    for (float& v : plane) v = std::max(floor, std::sqrt(std::max(v, 1.e-10f)));
}

void activityPlanes(const Values& sd, const std::array<Values, 7>& agg, const std::array<Values, 2>& denom, Planes& maps) {
    for (size_t i = 0; i < sd.size(); ++i) {
        const float bg = agg[0][i], local = agg[2][i];
        maps[21][i] = agg[1][i] / square(bg);
        maps[22][i] = agg[1][i] / (sd[i] * bg);
        maps[23][i] = activityLog(local);
        for (int j = 0; j < 2; ++j) {
            const float a = agg[3 + j][i];
            maps[24 + j][i] = std::clamp(maps[24 + j][i] / a, 0.f, 20.f);
            maps[26 + j][i] = activityLog(a);
            maps[28 + j][i] = agg[5 + j][i] / (local * a);
            maps[30 + j][i] /= std::sqrt(denom[j][i] + 1);
        }
    }
}

void activity(Values& movie, int bins, int h, int w, Planes& maps, const DetectOutput& projections,
              ThreadPool& pool, Cancel cancel) {
    const int n = h * w;
    Values sd(n);
    detrend(movie, bins, h, w, projections, maps, sd, pool, cancel);
    std::array<Values, 7> agg;
    for (auto& v : agg) v.resize(n);
    std::array<Values, 2> denom{Values(n), Values(n)};
    for (int j : {24, 25}) std::fill(maps[j].begin(), maps[j].end(), -100.f);

    // Recover each centre-excluded neighbourhood twice. Only the first pass
    // needs the outer annulus. Reuse the movie for its residual in pass two.
    const int batch = int(std::min<size_t>(32, std::max<size_t>(1, (256ull << 20) / (size_t(n) * 6 * sizeof(float)))));
    Values outer(size_t(n) * batch), small(outer.size()), large(outer.size());
    for (int pass = 0; pass < 2; ++pass) {
        for (int start = 0; start < bins; start += 32) {
            const int group = std::min(32, bins - start);
            for (int first = 0; first < group; first += batch) {
                const int len = std::min(group - first, batch);
                auto* frames = movie.data() + size_t(start + first) * n;
                pool.run(len, [&](int t) {
                    checkCancel(cancel);
                    const auto offset = size_t(t) * n;
                    auto* d = frames + offset;
                    auto* bg = outer.data() + offset;
                    auto* a = small.data() + offset;
                    auto* b = large.data() + offset;
                    if (!pass) {
                        box(d, h, w, 31, group, bg);
                        box(d, h, w, 17, group, a);
                        for (int i = 0; i < n; ++i) {
                            bg[i] = (bg[i] * 961 - a[i] * 289) * (1.f / 672);
                            // Keep the original v for the outer/v covariance.
                            a[i] = d[i] - bg[i];
                        }
                        Values residual(a, a + n);
                        box(residual.data(), h, w, 5, group, a);
                        box(residual.data(), h, w, 11, group, b);
                    } else {
                        box(d, h, w, 5, group, a);
                        box(d, h, w, 11, group, b);
                    }
                    for (int i = 0; i < n; ++i) {
                        const float v = pass ? d[i] : d[i] - bg[i];
                        a[i] = (a[i] * 25 - v) * (1.f / 24);
                        b[i] = (b[i] * 121 - v) * (1.f / 120);
                    }
                });
                pool.run(h, [&](int y) {
                    checkCancel(cancel);
                    for (int i = y * w; i < (y + 1) * w; ++i) {
                        auto index = [&](int t) { return size_t(t) * n + i; };
                        if (!pass) {
                            agg[0][i] += timeSum(len, [&](int t) { return square(outer[index(t)]); });
                            agg[1][i] += timeSum(len, [&](int t) { return outer[index(t)] * frames[index(t)]; });
                            for (int t = 0; t < len; ++t) frames[index(t)] -= outer[index(t)];
                            agg[2][i] += timeSum(len, [&](int t) { return square(frames[index(t)]); });
                        }
                        for (int j = 0; j < 2; ++j) {
                            const auto& a = j ? large : small;
                            if (!pass) {
                                agg[3 + j][i] += timeSum(len, [&](int t) { return square(a[index(t)]); });
                                agg[5 + j][i] += timeSum(len, [&](int t) { return a[index(t)] * frames[index(t)]; });
                            } else {
                                float trigger[32];
                                for (int t = 0; t < len; ++t) {
                                    const float v = a[index(t)];
                                    maps[24 + j][i] = std::max(maps[24 + j][i], v);
                                    trigger[t] = std::clamp(v / agg[3 + j][i] - 1.5f, 0.f, 6.f);
                                }
                                maps[30 + j][i] += timeSum(len, [&](int t) { return trigger[t] * frames[index(t)] / agg[2][i]; });
                                denom[j][i] += timeSum(len, [&](int t) { return square(trigger[t]); });
                            }
                        }
                    }
                });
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
}  // namespace neo2p::cnn::residual
