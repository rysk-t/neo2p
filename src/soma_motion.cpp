// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only.
#include "soma_motion.h"
#include "finite_bits.h"
#include "linalg.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace neo2p {
namespace {
constexpr int grid = 6;
using Pair = std::array<double, 2>;
using TileTrace = std::vector<Pair>;
using TileGrid = std::array<TileTrace, grid * grid>;
using DesignRow = std::array<double, 4>;

bool stopped(const std::atomic<bool>* c) {
    return c && c->load(std::memory_order_relaxed);
}

double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return (v[(v.size() - 1) / 2] + v[v.size() / 2]) * .5;
}

Pair gradient(const std::vector<double>& image, int y, int x, int h, int w) {
    const int top = std::max(0, y - 1), bottom = std::min(h - 1, y + 1);
    const int left = std::max(0, x - 1), right = std::min(w - 1, x + 1);
    return {(image[size_t(bottom) * w + x] - image[size_t(top) * w + x]) / (bottom - top),
            (image[size_t(y) * w + right] - image[size_t(y) * w + left]) / (right - left)};
}

// Per-tile translations fitted alongside a gain and offset. Reject an ill-conditioned design.
TileTrace tileMotion(const std::vector<float>& movie, const std::vector<double>& image, int tCount, int h, int w, int iy,
                     int ix, const std::atomic<bool>* cancel) {
    const int y0 = iy * h / grid + 2, y1 = (iy + 1) * h / grid - 2, x0 = ix * w / grid + 2, x1 = (ix + 1) * w / grid - 2;
    if (y0 + 6 >= y1 || x0 + 6 >= x1) return {};
    std::vector<size_t> pixels;
    std::vector<DesignRow> rows;
    double sum = 0;
    for (int y = y0; y < y1; y += 3)
        for (int x = x0; x < x1; x += 3) {
            const size_t p = size_t(y) * w + x;
            const auto g = gradient(image, y, x, h, w);
            if (!core::finiteBits(g[0]) || !core::finiteBits(g[1]) || !core::finiteBits(image[p])) continue;
            pixels.push_back(p);
            rows.push_back({-g[0], -g[1], image[p], 1.});
            sum += image[p];
        }
    if (rows.size() < 9) return {};
    DesignRow scale{};
    for (auto& row : rows) {
        row[2] -= sum / rows.size();
        for (int i = 0; i < 4; ++i) scale[i] += row[i] * row[i];
    }
    for (double& s : scale) {
        s = std::sqrt(s);
        if (s < 1.e-7) return {};
    }
    double gram[16]{}, basis[16], eigen[4];
    for (auto& row : rows) {
        for (int i = 0; i < 4; ++i) row[i] /= scale[i];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) gram[i * 4 + j] += row[i] * row[j];
    }
    if (la::topEigen(gram, 4, 4, basis, eigen, cancel) != 4 || eigen[0] <= 0 || eigen[3] > 10000 * eigen[0]) return {};
    // The first two rows of (X' X)^-1 X' give the signed displacement weights.
    std::vector<Pair> weights(rows.size());
    for (size_t p = 0; p < rows.size(); ++p)
        for (int k = 0; k < 4; ++k) {
            double projection = 0;
            for (int i = 0; i < 4; ++i) projection += rows[p][i] * basis[i * 4 + k];
            for (int i = 0; i < 2; ++i) weights[p][i] += basis[i * 4 + k] * projection / (eigen[k] * scale[i]);
        }
    TileTrace trace(tCount);
    for (int t = 0; t < tCount; ++t) {
        if (stopped(cancel)) return {};
        const auto frame = movie.data() + size_t(t) * image.size();
        for (size_t j = 0; j < pixels.size(); ++j) {
            const double value = frame[pixels[j]] - image[pixels[j]];
            if (!core::finiteBits(value)) {
                trace[t].fill(std::numeric_limits<double>::quiet_NaN());
                break;
            }
            for (int i = 0; i < 2; ++i) trace[t][i] += value * weights[j][i];
        }
    }
    return trace;
}

TileTrace distantMedian(const TileGrid& tiles, int iy, int ix, int bins) {
    std::vector<const TileTrace*> distant;
    for (int y = 0; y < grid; ++y)
        for (int x = 0; x < grid; ++x) {
            const auto& tile = tiles[y * grid + x];
            if (!tile.empty() && (std::abs(y - iy) > 1 || std::abs(x - ix) > 1)) distant.push_back(&tile);
        }
    if (distant.size() < 4) return {};
    TileTrace result(bins);
    std::vector<double> column;
    column.reserve(distant.size());
    for (int t = 0; t < bins; ++t)
        for (int axis = 0; axis < 2; ++axis) {
            column.clear();
            for (const auto* neighbor : distant) {
                const double value = (*neighbor)[t][axis];
                if (core::finiteBits(value)) column.push_back(value);
            }
            result[t][axis] = column.size() >= 4 ? median(column) : std::numeric_limits<double>::quiet_NaN();
        }
    return result;
}

double heldOutR2(const std::vector<double>& observed, const std::vector<double>& predicted) {
    double sse = 0, sst = 0;
    for (int fold = 0; fold < 2; ++fold) {
        size_t count = 0;
        double my = 0, mx = 0;
        auto valid = [&](size_t t) { return core::finiteBits(observed[t]) && core::finiteBits(predicted[t]); };
        auto train = [&](size_t t) { return int((t / 16) % 2) != fold && t % 16 >= 2 && t % 16 < 14 && valid(t); };
        for (size_t t = 0; t < observed.size(); ++t)
            if (train(t)) {
                my += observed[t];
                mx += predicted[t];
                ++count;
            }
        if (count < 4) return std::numeric_limits<double>::quiet_NaN();
        my /= count;
        mx /= count;
        double power = 0, cross = 0;
        for (size_t t = 0; t < observed.size(); ++t)
            if (train(t)) {
                const double dx = predicted[t] - mx;
                cross += dx * (observed[t] - my);
                power += dx * dx;
            }
        const double gain = power > 1.e-12 ? std::clamp(cross / power, 0., 3.) : 0.;
        size_t tested = 0;
        for (size_t t = 0; t < observed.size(); ++t)
            if (int((t / 16) % 2) == fold && valid(t)) {
                ++tested;
                const double dy = observed[t] - my, residual = dy - gain * (predicted[t] - mx);
                sse += residual * residual;
                sst += dy * dy;
            }
        if (!tested) return std::numeric_limits<double>::quiet_NaN();
    }
    return sst > 1.e-12 ? std::clamp(1 - sse / sst, 0., 1.) : 0.;
}

struct Sample {
    size_t pixel;
    double weight;
};

} // namespace

bool scoreSomaMotion(const std::vector<float>& movie, int bins, int h, int w, int y0, int x0, double diameter,
                     const std::vector<RoiStat>& rois, const std::vector<SomaDetectionSeed>& seeds,
                     std::vector<SomaMotionReview>& out, std::string& err, const std::atomic<bool>* cancel) {
    out.clear();
    if (bins < 1 || h < 1 || w < 1 || y0 < 0 || x0 < 0 || size_t(h) * w > movie.size() / size_t(bins) ||
        size_t(h) * w * size_t(bins) != movie.size() || seeds.size() != rois.size() || !(diameter > 0 && diameter <= 200))
        return err = "NeoSoma: invalid motion-review dimensions, diameter or seed list", false;
    if (stopped(cancel)) return err = "Canceled", false;
    std::vector<SomaMotionReview> result(rois.size());
    const bool activity =
        std::any_of(seeds.begin(), seeds.end(), [](const auto& s) { return s.source == SomaSource::Activity; });
    if (!activity || h < 2 || w < 2 || bins < 22) {
        out.swap(result);
        return true;
    }
    const size_t pixels = size_t(h) * w;
    std::vector<double> image(pixels);
    {
        std::vector<int> finiteBins(pixels);
        for (int t = 0; t < bins; ++t) {
            if (stopped(cancel)) return err = "Canceled", false;
            const auto* frame = movie.data() + size_t(t) * pixels;
            for (size_t p = 0; p < pixels; ++p)
                if (core::finiteBits(frame[p])) {
                    image[p] += frame[p];
                    ++finiteBins[p];
                }
        }
        for (size_t p = 0; p < pixels; ++p)
            image[p] = finiteBins[p] ? image[p] / finiteBins[p] : std::numeric_limits<double>::quiet_NaN();
    }
    TileGrid tiles, distant;
    for (int i = 0; i < grid * grid; ++i) {
        if (stopped(cancel)) return err = "Canceled", false;
        tiles[i] = tileMotion(movie, image, bins, h, w, i / grid, i % grid, cancel);
    }
    for (int i = 0; i < grid * grid; ++i) distant[i] = distantMedian(tiles, i / grid, i % grid, bins);
    const double radius = diameter * .5, inner2 = std::pow(1.5 * radius, 2), outer2 = std::pow(2.5 * radius, 2);
    const int pad = int(std::ceil(2.5 * radius));
    for (size_t i = 0; i < rois.size(); ++i) {
        if (stopped(cancel)) return err = "Canceled", false;
        if (seeds[i].source != SomaSource::Activity) continue;
        const int cy = seeds[i].y - y0, cx = seeds[i].x - x0;
        const auto& r = rois[i];
        if (cy < 0 || cy >= h || cx < 0 || cx >= w || r.lam.empty() || r.lam.size() != r.ypix.size() ||
            r.lam.size() != r.xpix.size())
            return err = "NeoSoma: invalid activity ROI for motion review", false;
        const auto& delta = distant[((int64_t(cy + 1) * grid - 1) / h) * grid + (int64_t(cx + 1) * grid - 1) / w];
        if (delta.empty()) continue;
        std::vector<Sample> sample;
        double total = 0;
        for (size_t j = 0; j < r.lam.size(); ++j) {
            const int y = r.ypix[j] - y0, x = r.xpix[j] - x0;
            if (y < 0 || y >= h || x < 0 || x >= w || !core::finiteBits(r.lam[j]) || r.lam[j] < 0)
                return err = "NeoSoma: invalid activity ROI pixel or weight", false;
            sample.push_back({size_t(y) * w + x, r.lam[j]});
            total += r.lam[j];
        }
        if (total <= 0) return err = "NeoSoma: empty activity ROI weights", false;
        for (auto& s : sample) s.weight /= total;
        const size_t footprint = sample.size();
        for (int y = std::max(0, cy - pad); y <= std::min(h - 1, cy + pad); ++y)
            for (int x = std::max(0, cx - pad); x <= std::min(w - 1, cx + pad); ++x) {
                const double d2 = (y - cy) * (y - cy) + (x - cx) * (x - cx);
                if (d2 >= inner2 && d2 <= outer2) sample.push_back({size_t(y) * w + x, 0.});
            }
        if (sample.size() == footprint) continue;
        for (size_t j = footprint; j < sample.size(); ++j) sample[j].weight = -1. / double(sample.size() - footprint);
        Pair g{};
        for (const auto& s : sample) {
            const auto grad = gradient(image, int(s.pixel / w), int(s.pixel % w), h, w);
            for (int axis = 0; axis < 2; ++axis) g[axis] += s.weight * grad[axis];
        }
        if (!core::finiteBits(g[0]) || !core::finiteBits(g[1])) continue;
        std::vector<double> y(bins), x(bins);
        for (int t = 0; t < bins; ++t) {
            const auto frame = movie.data() + size_t(t) * pixels;
            for (const auto& s : sample) y[t] += s.weight * frame[s.pixel];
            x[t] = -g[0] * delta[t][0] - g[1] * delta[t][1];
        }
        result[i].r2 = heldOutR2(y, x);
    }
    if (stopped(cancel)) return err = "Canceled", false;
    out.swap(result);
    return true;
}
} // namespace neo2p
