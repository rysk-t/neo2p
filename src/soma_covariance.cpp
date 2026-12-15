// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only.
#include "soma_covariance.h"
#include "finite_bits.h"
#include <algorithm>
#include <cmath>

namespace neo2p::detail {
namespace {
// Summed-area tables give clipped window means over finite samples in constant time.
struct Integral {
    int h, w;
    size_t stride;
    std::vector<double> sum;
    std::vector<int64_t> count;
    Integral(int height, int width)
        : h(height), w(width), stride(size_t(w) + 1), sum((size_t(h) + 1) * stride), count(sum.size()) {}

    void fill(const std::vector<float>& image) {
        for (int y = 0; y < h; ++y) {
            double line = 0;
            int n = 0;
            for (int x = 0; x < w; ++x) {
                const float v = image[size_t(y) * w + x];
                if (core::finiteBits(v)) {
                    line += v;
                    ++n;
                }
                const size_t p = (size_t(y) + 1) * stride + x + 1;
                sum[p] = sum[p - stride] + line;
                count[p] = count[p - stride] + n;
            }
        }
    }
    struct Box {
        float sum;
        int64_t n;
    };
    Box box(int y, int x, int ry, int rx) const {
        const size_t top = size_t(std::max(0, y - ry)) * stride, bottom = size_t(std::min(h, y + ry + 1)) * stride;
        const int left = std::max(0, x - rx), right = std::min(w, x + rx + 1);
        return {float(sum[bottom + right] - sum[bottom + left] - sum[top + right] + sum[top + left]),
                count[bottom + right] - count[bottom + left] - count[top + right] + count[top + left]};
    }
};

void positiveProduct(float a, float b, double& sum, int64_t& count) {
    if (core::finiteBits(a) && core::finiteBits(b)) {
        sum += .5f * (std::max(a, 0.f) * b + a * std::max(b, 0.f));
        ++count;
    }
}
} // namespace

bool somaCovarianceMap(const std::vector<float>& movie, const SomaEvidence& e, const std::vector<float>& noise,
                       std::vector<float>& map, const std::atomic<bool>* cancel) {
    const int h = e.height, w = e.width, tCount = e.bins;
    const size_t pixels = size_t(h) * w;
    const float missing = std::numeric_limits<float>::quiet_NaN();
    const int ny = std::max(2, int(.45 * e.radiusY)), nx = std::max(2, int(.45 * e.radiusX));
    const int innerY = int(std::ceil(.9 * e.radiusY)), innerX = int(std::ceil(.9 * e.radiusX));
    const int outerY = std::max(12, int(std::ceil(2.5 * e.radiusY))), outerX = std::max(12, int(std::ceil(2.5 * e.radiusX)));
    std::vector<double> baseline(pixels), row(pixels), lag(pixels);
    std::vector<int> samples(pixels);
    std::vector<int64_t> rowCount(pixels), lagCount(pixels);
    std::vector<float> z(pixels), boxMean(pixels), previous(pixels, missing), previousBox(pixels, missing);
    Integral table(h, w);
    auto change = [&](int t, int sign) {
        if (t < 0 || t >= tCount) return;
        const float* frame = movie.data() + size_t(t) * pixels;
        for (size_t p = 0; p < pixels; ++p)
            if (core::finiteBits(frame[p])) {
                baseline[p] += sign * double(frame[p]);
                samples[p] += sign;
            }
    };
    // Local temporal baseline uses offsets 2..32 on both sides of t.
    for (int u = 2; u <= 32; ++u) change(u, 1);
    for (int t = 0; t < tCount; ++t) {
        if (cancel && cancel->load(std::memory_order_relaxed)) return false;
        const float* frame = movie.data() + size_t(t) * pixels;
        for (size_t p = 0; p < pixels; ++p)
            z[p] = samples[p] && core::finiteBits(frame[p]) ? float(frame[p] - baseline[p] / samples[p]) : missing;
        table.fill(z);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const auto outer = table.box(y, x, outerY, outerX), inner = table.box(y, x, innerY, innerX);
                const size_t p = size_t(y) * w + x;
                if (outer.n <= inner.n || !core::finiteBits(z[p])) {
                    z[p] = missing;
                    continue;
                }
                const float background = (outer.sum - inner.sum) / float(outer.n - inner.n);
                z[p] = std::clamp((z[p] - background) / noise[p], -10.f, 10.f);
            }
        table.fill(z);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const auto full = table.box(y, x, ny, nx), strip = table.box(y, x, 1, nx);
                const size_t p = size_t(y) * w + x;
                if (full.n > strip.n) {
                    const float otherRows = (full.sum - strip.sum) / float(full.n - strip.n);
                    positiveProduct(z[p], otherRows, row[p], rowCount[p]);
                }
                boxMean[p] = full.n ? full.sum / float(full.n) : missing;
                positiveProduct(z[p], previousBox[p], lag[p], lagCount[p]);
                positiveProduct(previous[p], boxMean[p], lag[p], lagCount[p]);
            }
        previous.swap(z);
        previousBox.swap(boxMean);
        change(t - 32, -1);
        change(t - 1, 1);
        change(t + 2, -1);
        change(t + 33, 1);
    }
    map.resize(pixels);
    const double lagWeight = std::exp(-1.);
    for (size_t p = 0; p < pixels; ++p) {
        const double value =
            row[p] / std::max<int64_t>(1, rowCount[p]) + lagWeight * lag[p] / std::max<int64_t>(1, lagCount[p]);
        map[p] = float(std::copysign(std::sqrt(std::abs(value)), value));
    }
    return true;
}
} // namespace neo2p::detail
