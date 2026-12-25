// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The 26 summary images of neoSoma CNN Max 1.1ribo-beta, after the reference's maps(): the same quantities in the
// same order of steps. The reference computes them in float32 on a GPU, where the order of its sums is not fixed;
// here every sum over time and over a window has one order, whatever the number of threads, and the sums that the
// reference takes as differences of cumulative sums are taken directly.
#include "cnn/max11.h"
#include "cnn/residual_features.h"
#include "finite_bits.h"
#include "motion_correct.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace neo2p::cnn::max11 {
namespace {

using residual::checkCancel;

// One axis of the reference's resize: bilinear with half-pixel centres, a triangle of the source's width when the
// image shrinks (PyTorch's antialias), which both axes take when the height shrinks.
struct Taps {
    std::vector<int> first, count;
    Values weight;  // `width` for each output
    int width = 0;
};
Taps taps(int in, int out, bool antialias) {
    Taps t;
    t.first.resize(out), t.count.resize(out);
    const float scale = float(in) / float(out);
    if (!antialias) {
        t.width = 2;
        t.weight.resize(size_t(out) * 2);
        for (int i = 0; i < out; ++i) {
            float src = scale * (float(i) + .5f) - .5f;
            if (src < 0) src = 0;
            const int a = std::min(int(src), in - 1);
            const float l = src - float(a);
            t.first[i] = a, t.count[i] = a < in - 1 ? 2 : 1;
            t.weight[2 * i] = 1.f - l, t.weight[2 * i + 1] = l;
            if (t.count[i] == 1) t.weight[2 * i] = (1.f - l) + l;
        }
        return t;
    }
    const float support = scale >= 1 ? scale : 1.f, inv = scale >= 1 ? 1.f / scale : 1.f;
    t.width = int(std::ceil(support)) * 2 + 2;
    t.weight.assign(size_t(out) * t.width, 0.f);
    for (int i = 0; i < out; ++i) {
        const float center = scale * (float(i) + .5f);
        const int lo = std::max(int(center - support + .5f), 0);
        const int n = std::min(int(center + support + .5f), in) - lo;
        if (n <= 0 || n > t.width) throw std::runtime_error("invalid resize");
        float total = 0;
        auto* w = t.weight.data() + size_t(i) * t.width;
        for (int j = 0; j < n; ++j) {
            const float x = std::fabs((float(j + lo) - center + .5f) * inv);
            w[j] = x < 1 ? 1.f - x : 0.f;
            total += w[j];
        }
        for (int j = 0; j < n; ++j) w[j] /= total;
        t.first[i] = lo, t.count[i] = n;
    }
    return t;
}

struct Resize {
    int H, W, h, w;
    bool same;
    Taps ty, tx;
    Resize(int H_, int W_, int h_, int w_) : H(H_), W(W_), h(h_), w(w_), same(H_ == h_ && W_ == w_) {
        if (same) return;
        ty = taps(H, h, h < H);
        tx = taps(W, w, h < H);
    }
    // rows [r0, r1) of the resized frame; scratch holds one source row resized along x.
    void rows(const float* src, float* dst, int r0, int r1, Values& scratch) const {
        if (same) {
            std::copy_n(src + size_t(r0) * W, size_t(r1 - r0) * W, dst + size_t(r0) * w);
            return;
        }
        scratch.resize(size_t(ty.width) * w);
        for (int y = r0; y < r1; ++y) {
            const int n = ty.count[y];
            for (int j = 0; j < n; ++j) {
                const float* row = src + size_t(ty.first[y] + j) * W;
                float* line = scratch.data() + size_t(j) * w;
                for (int x = 0; x < w; ++x) {
                    const float* wx = tx.weight.data() + size_t(x) * tx.width;
                    const float* p = row + tx.first[x];
                    float s = 0;
                    for (int i = 0; i < tx.count[x]; ++i) s += wx[i] * p[i];
                    line[x] = s;
                }
            }
            const float* wy = ty.weight.data() + size_t(y) * ty.width;
            float* out = dst + size_t(y) * w;
            for (int x = 0; x < w; ++x) {
                float s = 0;
                for (int j = 0; j < n; ++j) s += wy[j] * scratch[size_t(j) * w + x];
                out[x] = s;
            }
        }
    }
};

// Value at fraction q of the sorted values, between neighbours in proportion (torch.quantile).
float quantile(const Values& sorted, double q) {
    const double pos = q * double(sorted.size() - 1);
    const size_t lo = size_t(pos);
    if (lo + 1 >= sorted.size()) return sorted.back();
    return sorted[lo] + (sorted[lo + 1] - sorted[lo]) * float(pos - double(lo));
}
Values strided(const float* a, size_t n, size_t step) {
    Values s;
    s.reserve(n / step + 1);
    for (size_t i = 0; i < n; i += step) s.push_back(a[i]);
    std::sort(s.begin(), s.end());
    return s;
}
// The lower of the two middle values for an even count (torch.median).
float median(Values v) {
    const auto mid = v.begin() + (v.size() - 1) / 2;
    std::nth_element(v.begin(), mid, v.end());
    return *mid;
}

struct Frame {
    int h, w;
    ThreadPool& pool;
    template<class F> void rows(F&& fn) const {
        const int step = std::max(1, h / (4 * pool.size())), n = (h + step - 1) / step;
        pool.run(n, [&](int i) { fn(i * step, std::min(h, (i + 1) * step)); });
    }
};

// Mean over a k x k window cropped at the border: along x into `mean` (one row), by a running sum.
void boxRow(const float* src, float* mean, int w, int k, std::vector<double>& prefix) {
    const int r0 = k / 2, r1 = k - 1 - k / 2;
    prefix.resize(size_t(w) + 1);
    prefix[0] = 0;
    for (int x = 0; x < w; ++x) prefix[x + 1] = prefix[x] + double(src[x]);
    for (int x = 0; x < w; ++x) {
        const int a = std::max(x - r0, 0), b = std::min(x + r1 + 1, w);
        mean[x] = float((prefix[b] - prefix[a]) / double(b - a));
    }
}
// ... then along y, from the rows of `rowMeans` (h x w), for the row y.
void boxColumn(const float* rowMeans, float* out, int y, int h, int w, int k) {
    const int a = std::max(y - k / 2, 0), b = std::min(y + (k - 1 - k / 2) + 1, h);
    std::fill_n(out, w, 0.f);
    for (int j = a; j < b; ++j) {
        const float* p = rowMeans + size_t(j) * w;
        for (int x = 0; x < w; ++x) out[x] += p[x];
    }
    const float n = float(b - a);
    for (int x = 0; x < w; ++x) out[x] /= n;
}
void box(const Frame& f, const float* src, float* dst, int k, Values& tmp) {
    tmp.resize(size_t(f.h) * f.w);
    f.rows([&](int r0, int r1) {
        std::vector<double> prefix;
        for (int y = r0; y < r1; ++y) boxRow(src + size_t(y) * f.w, tmp.data() + size_t(y) * f.w, f.w, k, prefix);
    });
    f.rows([&](int r0, int r1) {
        for (int y = r0; y < r1; ++y) boxColumn(tmp.data(), dst + size_t(y) * f.w, y, f.h, f.w, k);
    });
}

// (a - mean) / deviation over 25 x 25.
Values localNorm(const Frame& f, const Values& a) {
    const size_t n = a.size();
    Values m(n), s(n), sq(n), tmp;
    for (size_t i = 0; i < n; ++i) sq[i] = a[i] * a[i];
    box(f, a.data(), m.data(), 25, tmp);
    box(f, sq.data(), s.data(), 25, tmp);
    Values out(n);
    for (size_t i = 0; i < n; ++i) {
        const float var = std::max(s[i] - m[i] * m[i], 1.e-6f);
        out[i] = (a[i] - m[i]) / std::max(std::sqrt(var), 1.e-3f);
    }
    return out;
}

void robust(float* a, size_t n) {
    const auto s = strided(a, n, n > 400000 ? n / 400000 + 1 : 1);
    const float lo = quantile(s, .02), mid = quantile(s, .5), hi = quantile(s, .98);
    const float width = std::max((hi - lo) / 2, 1.e-3f);
    for (size_t i = 0; i < n; ++i) a[i] = std::clamp((a[i] - mid) / width, -4.f, 4.f);
}

const float* halfTable() {
    static const Values table = [] {
        Values t(65536);
        for (int i = 0; i < 65536; ++i) t[i] = fromHalf(uint16_t(i));
        return t;
    }();
    return table.data();
}

}  // namespace

uint64_t summaryBytes(int bins, int h, int w, int threads) {
    const uint64_t n = uint64_t(h) * w;
    // The scaled movie as binary16, the cumulative sums of every fifth bin, a frame for each thread, the planes.
    return n * (uint64_t(bins) * 2 + (uint64_t(bins) / 5 + 2) * 4 + uint64_t(threads + 2) * 4 + 64 * 8);
}

void summaries(const float* movie, int T, int H, int W, int h, int w, Values& out, ThreadPool& pool, Cancel cancel) {
    const size_t n = size_t(h) * w, N = size_t(H) * W;
    const Frame f{h, w, pool};
    const Resize resize(H, W, h, w);
    const int wave = pool.size();
    std::vector<Values> frames(wave, Values(n));
    // Bins [t0, t0 + count) resized, one a thread.
    const auto load = [&](int t0, int count) {
        pool.run(count, [&](int i) {
            Values scratch;
            resize.rows(movie + size_t(t0 + i) * N, frames[i].data(), 0, h, scratch);
        });
        checkCancel(cancel);
    };

    std::vector<double> sum(n, 0.);
    for (int t = 0; t < T; t += wave) {
        const int count = std::min(wave, T - t);
        load(t, count);
        for (int i = 0; i < count; ++i)
            f.rows([&](int r0, int r1) {
                for (size_t p = size_t(r0) * w; p < size_t(r1) * w; ++p) sum[p] += double(frames[i][p]);
            });
    }
    Values mean(n), level(n);
    for (size_t p = 0; p < n; ++p) mean[p] = float(sum[p] / T);
    const float low = quantile(strided(mean.data(), n, std::max<size_t>(1, n / 100000)), .01);
    for (size_t p = 0; p < n; ++p) level[p] = std::max(mean[p] - std::min(low, 0.f), 0.f);

    double absolute = 0;
    {
        const int first = std::min(8, T);
        for (int t = 0; t < first; t += wave) {
            const int count = std::min(wave, first - t);
            load(t, count);
            for (int i = 0; i < count; ++i)
                for (size_t p = 0; p < n; ++p) absolute += std::fabs(double(frames[i][p] - mean[p]));
        }
        absolute /= double(first) * double(n);
    }
    const double gainExact = double(float(absolute)) + 1.e-3;  // the reference adds in double, then divides in float32
    const float gain = float(gainExact);

    // The running mean over about a minute, from cumulative sums at every fifth bin.
    constexpr int step = 5, reach = 30 / step;
    const int n5 = T / step + 1;
    Values cs(size_t(n5 + 1) * n, 0.f);
    {
        std::vector<double> run(n, 0.);
        Values part(n, 0.f);
        for (int t = 0; t < T; t += wave) {
            const int count = std::min(wave, T - t);
            load(t, count);
            for (int i = 0; i < count; ++i) {
                const int now = t + i;
                const bool last = (now + 1) % step == 0 || now + 1 == T;
                const int block = now / step;
                f.rows([&](int r0, int r1) {
                    for (size_t p = size_t(r0) * w; p < size_t(r1) * w; ++p) {
                        part[p] += frames[i][p] - mean[p];
                        if (!last) continue;
                        run[p] += double(part[p]);
                        part[p] = 0;
                        cs[size_t(block + 1) * n + p] = float(run[p] / gainExact);
                    }
                });
            }
        }
        // (the reference's last entry repeats the total when the count is a multiple of five)
        for (int i = (T + step - 1) / step; i < n5; ++i) std::copy_n(cs.data() + size_t(i) * n, n, cs.data() + size_t(i + 1) * n);
    }

    // Each bin less that running mean and its own median over the image; kept divided by 8 gain, as binary16.
    std::vector<uint16_t> scaled(size_t(T) * n);
    std::vector<double> noiseSum(n, 0.);
    {
        Values previous(n);
        for (int t = 0; t < T; t += wave) {
            const int count = std::min(wave, T - t);
            load(t, count);
            pool.run(count, [&](int i) {
                const int now = t + i, k = now / step;
                const int u = std::max(k - reach, 0), v = std::min(k + reach + 1, n5);
                const float cnt = float(std::min(v * step, T) - u * step);
                const float* a = cs.data() + size_t(u) * n;
                const float* b = cs.data() + size_t(v) * n;
                auto& x = frames[i];
                for (size_t p = 0; p < n; ++p) x[p] = (x[p] - mean[p]) - (b[p] - a[p]) * gain / cnt;
                const float mid = median(x);
                uint16_t* dst = scaled.data() + size_t(now) * n;
                for (size_t p = 0; p < n; ++p) {
                    x[p] -= mid;
                    dst[p] = toHalf(x[p] / gain / 8);
                }
            });
            checkCancel(cancel);
            for (int i = 0; i < count; ++i) {
                if (t + i > 0) {
                    const float* before = i ? frames[i - 1].data() : previous.data();
                    f.rows([&](int r0, int r1) {
                        for (size_t p = size_t(r0) * w; p < size_t(r1) * w; ++p) {
                            const float d = frames[i][p] - before[p];
                            noiseSum[p] += double(d * d);
                        }
                    });
                }
            }
            previous = frames[count - 1];
        }
    }
    Values{}.swap(cs);
    Values noise(n), tmp;
    {
        Values raw(n);
        for (size_t p = 0; p < n; ++p) raw[p] = float(std::sqrt(noiseSum[p] / double(2 * std::max(1, T - 1)))) / gain / 8;
        const float floor = median(raw) * .1f + 1.e-5f;
        box(f, raw.data(), noise.data(), 3, tmp);
        for (float& v : noise) v = std::max(v, floor);
    }

    // Over time at each pixel: the maximum, the second and third moments, the mean of the largest values.
    const float* half = halfTable();
    const double tenths = double(T) * .01;
    int top = int(std::nearbyint(tenths));  // (to even at a half, as Python's round)
    top = std::min(std::max(3, top), 24);
    top = std::min(top, T);
    Values mx(n), sd(n), third(n), topMean(n);
    f.rows([&](int r0, int r1) {
        std::vector<double> var(w), cube(w);
        Values best(size_t(top) * w);  // ascending for each pixel
        for (int y = r0; y < r1; ++y) {
            std::fill(var.begin(), var.end(), 0.);
            std::fill(cube.begin(), cube.end(), 0.);
            std::fill(best.begin(), best.end(), -std::numeric_limits<float>::infinity());
            float* m = mx.data() + size_t(y) * w;
            std::fill_n(m, w, -1.e9f);
            for (int t = 0; t < T; ++t) {
                const uint16_t* src = scaled.data() + size_t(t) * n + size_t(y) * w;
                for (int x = 0; x < w; ++x) {
                    const float v = half[src[x]];
                    m[x] = std::max(m[x], v);
                    const double d = v;
                    var[x] += d * d;
                    cube[x] += d * d * d;
                    float* b = best.data() + size_t(x) * top;
                    if (v > b[0]) {
                        int j = 0;
                        for (; j + 1 < top && b[j + 1] < v; ++j) b[j] = b[j + 1];
                        b[j] = v;
                    }
                }
            }
            for (int x = 0; x < w; ++x) {
                const size_t p = size_t(y) * w + x;
                sd[p] = std::max(float(std::sqrt(var[x] / T)), 1.e-5f);
                third[p] = float(cube[x] / T);
                double s = 0;
                for (int j = 0; j < top; ++j) s += double(best[size_t(x) * top + j]);
                topMean[p] = float(s / top);
            }
        }
    });
    checkCancel(cancel);
    {
        const float floor = median(sd) * .1f;
        for (float& v : sd) v = std::max(v, floor);
    }

    out.assign(size_t(channels) * n, 0.f);
    const auto plane = [&](int c) { return out.data() + size_t(c) * n; };
    {
        Values lm(n), logMax(n), logTop(n);
        for (size_t p = 0; p < n; ++p) {
            lm[p] = std::log1p(level[p]);
            logMax[p] = std::log(std::max(mx[p], 1.e-3f));
            logTop[p] = std::log(std::max(topMean[p], 1.e-3f));
        }
        Values sharp(n);
        box(f, lm.data(), sharp.data(), 5, tmp);
        const auto a = localNorm(f, lm), b = localNorm(f, logMax), c = localNorm(f, logTop);
        for (size_t p = 0; p < n; ++p) {
            plane(0)[p] = lm[p];
            plane(1)[p] = a[p];
            plane(2)[p] = lm[p] - sharp[p];
            plane(3)[p] = logMax[p];
            plane(4)[p] = b[p];
            plane(5)[p] = std::sqrt(std::clamp(mx[p] / noise[p], 0.f, 60.f));
            plane(6)[p] = std::sqrt(std::clamp(topMean[p] / noise[p], 0.f, 60.f));
            plane(7)[p] = c[p];
            plane(8)[p] = std::log(sd[p] / noise[p]);
            plane(9)[p] = std::sqrt(std::clamp(third[p] / (sd[p] * sd[p] * sd[p]), -2.f, 20.f) + 3.f);
        }
    }

    // Correlations with neighbours and the band-passed events, one bin at a time.
    constexpr int shifts[8][2] = {{0, 1}, {1, 0}, {0, 2}, {2, 0}, {0, 3}, {3, 0}, {0, 5}, {5, 0}};
    constexpr int pairs[4][2] = {{0, 2}, {2, 0}, {1, 1}, {1, -1}};
    constexpr int boxes[8] = {25, 3, 6, 12, 5, 9, 15, 31};  // the first four of x, the others of its clamped copy
    std::vector<std::vector<double>> acc(17, std::vector<double>(n, 0.));  // corr 4, across 4, local 2, lsd 2, sur, ssd, band 3
    Values x(n), v(n), bandNow(3 * n), bandBefore(3 * n);
    std::vector<Values> rowMeans(8, Values(n));
    const auto bandsOf = [&](int t, bool clampedToo) {
        const uint16_t* src = scaled.data() + size_t(t) * n;
        f.rows([&](int r0, int r1) {
            std::vector<double> prefix;
            for (int y = r0; y < r1; ++y) {
                const size_t o = size_t(y) * w;
                for (int i = 0; i < w; ++i) {
                    x[o + i] = half[src[o + i]] / sd[o + i];
                    v[o + i] = std::clamp(x[o + i], -6.f, 12.f);
                }
                for (int k = 0; k < (clampedToo ? 8 : 4); ++k)
                    boxRow((k < 4 ? x : v).data() + o, rowMeans[k].data() + o, w, boxes[k], prefix);
            }
        });
    };
    for (int t = 0; t < T; ++t) {
        checkCancel(cancel);
        bandsOf(t, true);
        f.rows([&](int r0, int r1) {
            Values b[8];
            for (auto& line : b) line.resize(w);
            const auto at = [&](int yy, int xx) { return v[size_t(std::clamp(yy, 0, h - 1)) * w + std::clamp(xx, 0, w - 1)]; };
            for (int y = r0; y < r1; ++y) {
                const size_t o = size_t(y) * w;
                for (int k = 0; k < 8; ++k) boxColumn(rowMeans[k].data(), b[k].data(), y, h, w, boxes[k]);
                for (int i = 0; i < w; ++i) {
                    const size_t p = o + i;
                    const float here = v[p];
                    for (int c = 0; c < 4; ++c) {
                        float s = 0;
                        for (int j = 0; j < 2; ++j) {
                            const int dy = shifts[2 * c + j][0], dx = shifts[2 * c + j][1];
                            const int py = std::max(y - dy, 0), px = std::max(i - dx, 0);
                            s += here * at(y + dy, i + dx) + at(py, px) * at(py + dy, px + dx);
                        }
                        acc[c][p] += double(s);
                        acc[4 + c][p] += double(at(y + pairs[c][0], i + pairs[c][1]) * at(y - pairs[c][0], i - pairs[c][1]));
                    }
                    const float q5 = (b[4][i] * 25 - here) / 24, q9 = (b[5][i] * 81 - here) / 80;
                    const float ring = (b[7][i] * 961 - b[6][i] * 225) / 736;
                    acc[8][p] += double(q5 * here), acc[10][p] += double(q5 * q5);
                    acc[9][p] += double(q9 * here), acc[11][p] += double(q9 * q9);
                    acc[12][p] += double(ring * here), acc[13][p] += double(ring * ring);
                    for (int k = 0; k < 3; ++k) {
                        const float band = b[1 + k][i] - b[0][i];
                        bandNow[size_t(k) * n + p] = band;
                        if (t) {
                            const float d = band - bandBefore[size_t(k) * n + p];
                            acc[14 + k][p] += double(d * d);
                        }
                    }
                }
            }
        });
        bandNow.swap(bandBefore);
    }
    Values bandSd(3 * n);
    for (int k = 0; k < 3; ++k) {
        Values raw(n);
        for (size_t p = 0; p < n; ++p) raw[p] = float(std::sqrt(acc[14 + k][p] / double(2 * std::max(1, T - 1))));
        const float floor = median(raw) * .2f + 1.e-5f;
        for (size_t p = 0; p < n; ++p) bandSd[size_t(k) * n + p] = std::max(raw[p], floor);
    }
    std::vector<std::vector<double>> event(3, std::vector<double>(n, 0.));
    Values peak(3 * n, 0.f);
    for (int t = 0; t < T; ++t) {
        checkCancel(cancel);
        bandsOf(t, false);
        f.rows([&](int r0, int r1) {
            Values b[4];
            for (auto& line : b) line.resize(w);
            for (int y = r0; y < r1; ++y) {
                const size_t o = size_t(y) * w;
                for (int k = 0; k < 4; ++k) boxColumn(rowMeans[k].data(), b[k].data(), y, h, w, boxes[k]);
                for (int i = 0; i < w; ++i)
                    for (int k = 0; k < 3; ++k) {
                        const size_t p = size_t(k) * n + o + i;
                        const float z = (b[1 + k][i] - b[0][i]) / bandSd[p];
                        const float e = std::clamp(z - 3.f, 0.f, 30.f);
                        event[k][o + i] += double(e * e);
                        peak[p] = std::max(peak[p], z);
                    }
            }
        });
    }
    for (size_t p = 0; p < n; ++p) {
        for (int c = 0; c < 4; ++c) {
            plane(10 + c)[p] = float(acc[c][p] / (4. * T));
            plane(14 + c)[p] = float(acc[4 + c][p] / T);
        }
        for (int k = 0; k < 3; ++k) plane(18 + k)[p] = std::log1p(float(event[k][p] / T) * 100);
        plane(21)[p] = std::sqrt(std::clamp(peak[p], 0.f, 60.f));
        plane(22)[p] = std::sqrt(std::clamp(peak[n + p], 0.f, 60.f));
        plane(23)[p] = float(acc[8][p]) / std::sqrt(std::max(float(T) * float(acc[10][p]), 1.e-6f));
        plane(24)[p] = float(acc[9][p]) / std::sqrt(std::max(float(T) * float(acc[11][p]), 1.e-6f));
        plane(25)[p] = float(acc[12][p]) / std::sqrt(std::max(float(T) * float(acc[13][p]), 1.e-6f));
    }
    pool.run(channels, [&](int c) { robust(plane(c), n); });
    for (float value : out)
        if (!core::finiteBits(value)) throw std::runtime_error("nonfinite summary image");
}

}  // namespace neo2p::cnn::max11
