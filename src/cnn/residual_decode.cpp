// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "cnn/residual_decode.h"
#include "finite_bits.h"

#include <algorithm>
#include <stdexcept>

namespace neo2p::cnn::residual {

std::vector<Peak> maxima(const Values& centers, int rows, int cols) {
    std::vector<Peak> peaks;
    constexpr int r = peakSize / 2;
    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            const float score = centers[y * cols + x];
            if (!core::finiteBits(score)) throw std::runtime_error("nonfinite centre probability");
            if (score < centerCut) continue;
            bool peak = true;
            for (int j = std::max(0, y - r); peak && j <= std::min(rows - 1, y + r); ++j)
                for (int k = std::max(0, x - r); k <= std::min(cols - 1, x + r); ++k)
                    if (centers[j * cols + k] > score) peak = false;
            if (peak) peaks.push_back({y, x, int(peaks.size()), score});
        }
    }
    std::stable_sort(peaks.begin(), peaks.end(), [](const Peak& a, const Peak& b) { return a.score > b.score; });
    return peaks;
}

Selection::Selection(int height, int width, int dy, int dx, const DetectOptions& opt, DetectOutput& result,
                     std::optional<NativeGrid> grid)
    : h(height), w(width), y0(dy), x0(dx), nx((w + window - 1) / window), matched(grid), options(opt), out(result),
      buckets(size_t((h + window - 1) / window) * nx), occupied(size_t(h) * w) {}

void Selection::mark(const RoiStat& roi, uint8_t value) {
    for (size_t i = 0; i < roi.ypix.size(); ++i) occupied[pixel(roi, i)] = value;
}

// Integer cross multiplication preserves the strict boundary: IoU == 0.42 is
// retained. The pixels of roi are marked.
bool Selection::duplicate(const RoiStat& roi, const RoiStat& other) {
    size_t both = 0;
    for (size_t i = 0; i < other.ypix.size(); ++i) both += occupied[pixel(other, i)];
    return 100 * both > nmsPercent * (roi.ypix.size() + other.ypix.size() - both);
}

void Selection::accept(const Peak& peak, const float* region) {
    if (matched) return acceptMatched(peak, region);
    const int cy = 2 * peak.y, cx = 2 * peak.x;
    if (!inDetectArea(options, cy, cx, h, w)) return;
    RoiStat roi;
    int nearest = 2 * window * window + 1;
    float sum = 0;
    for (int k = 0; k < window * window; ++k) {
        if (!core::finiteBits(region[k])) throw std::runtime_error("nonfinite region probability");
        if (region[k] < maskCut) continue;
        const int dy = k / window - (patch - 1), dx = k % window - (patch - 1);
        const int y = cy + dy, x = cx + dx;
        if (unsigned(y) >= unsigned(h) || unsigned(x) >= unsigned(w)) continue;
        const int d = (2 * dy - 1) * (2 * dy - 1) + (2 * dx - 1) * (2 * dx - 1);
        if (d < nearest) {
            nearest = d;
            roi.med[0] = y + y0;
            roi.med[1] = x + x0;
        }
        roi.ypix.push_back(y + y0);
        roi.xpix.push_back(x + x0);
        roi.lam.push_back(region[k]);
        sum += region[k];
    }
    if (roi.ypix.size() < minArea || !inDetectArea(options, roi.med[0] - y0, roi.med[1] - x0, h, w)) return;
    ++out.cnn.beforeNms;
    if (out.limitReached) return;

    // Compare only nearby accepted regions.
    const int by = cy / window, bx = cx / window;
    mark(roi, 1);
    for (int y = std::max(0, by - 1); y <= std::min((h - 1) / window, by + 1); ++y) {
        for (int x = std::max(0, bx - 1); x <= std::min(nx - 1, bx + 1); ++x) {
            for (size_t index : buckets[y * nx + x]) {
                if (duplicate(roi, out.stat[index])) {
                    mark(roi, 0);
                    return;
                }
            }
        }
    }
    mark(roi, 0);
    if (out.stat.size() == size_t(options.maxRois)) {
        out.limitReached = true;
        return;
    }
    for (float& v : roi.lam) v /= sum;
    roi.residualScore = peak.score;
    roi.residualCenter = {cy + y0 + .5, cx + x0 + .5};
    buckets[by * nx + bx].push_back(out.stat.size());
    out.stat.push_back(std::move(roi));
}

void Selection::acceptMatched(const Peak& peak, const float* region) {
    for (int k = 0; k < window * window; ++k)
        if (!core::finiteBits(region[k])) throw std::runtime_error("nonfinite region probability");
    const double cy = matched->centre(peak.y, matched->fy), cx = matched->centre(peak.x, matched->fx);
    if (!inDetectArea(options, NativeGrid::pixel(cy, h), NativeGrid::pixel(cx, w), h, w)) return;
    auto pixels = nativeRegion(*matched, peak.y, peak.x, region);
    if (pixels.y.size() < size_t(matched->minArea)) return;
    RoiStat roi;
    roi.med[0] = pixels.y[pixels.nearest] + y0;
    roi.med[1] = pixels.x[pixels.nearest] + x0;
    if (!inDetectArea(options, roi.med[0] - y0, roi.med[1] - x0, h, w)) return;
    ++out.cnn.beforeNms;
    if (out.limitReached) return;
    roi.ypix = std::move(pixels.y);
    roi.xpix = std::move(pixels.x);
    roi.lam = std::move(pixels.value);
    std::array<int, 4> box{h, -1, w, -1};
    float sum = 0;
    for (size_t i = 0; i < roi.ypix.size(); ++i) {
        int &y = roi.ypix[i], &x = roi.xpix[i];
        box = {std::min(box[0], y), std::max(box[1], y), std::min(box[2], x), std::max(box[3], x)};
        sum += roi.lam[i];
        y += y0;
        x += x0;
    }
    // A mask can be twice the region's size, so the neighbours follow from the masks themselves.
    mark(roi, 1);
    for (size_t k = 0; k < bounds.size(); ++k) {
        const auto& b = bounds[k];
        if (b[0] > box[1] || box[0] > b[1] || b[2] > box[3] || box[2] > b[3]) continue;
        if (duplicate(roi, out.stat[k])) {
            mark(roi, 0);
            return;
        }
    }
    mark(roi, 0);
    if (out.stat.size() == size_t(options.maxRois)) {
        out.limitReached = true;
        return;
    }
    for (float& v : roi.lam) v /= sum;
    roi.residualScore = peak.score;
    roi.residualCenter = {cy + y0, cx + x0};
    bounds.push_back(box);
    out.stat.push_back(std::move(roi));
}

void Selection::finish(int fullH, int fullW) {
    out.found = int(out.stat.size());
    out.spatscalePix = 12;
    if (out.stat.empty()) return;
    // Max has its own area and suppression rules. Use the shared statistics
    // code without re-filtering the masks, then flag overlaps for extraction.
    auto stats = options;
    stats.somaCrop = false;
    stats.maxOverlap = 1;
    stats.npixNormMin = 0;
    stats.npixNormMax = matched ? double(h) * w : window * window;
    roiStats(out.stat, fullH, fullW, stats);
    for (auto& r : out.stat)
        for (size_t i = 0; i < r.ypix.size(); ++i)
            if (occupied[pixel(r, i)] < 2) ++occupied[pixel(r, i)];
    for (auto& r : out.stat)
        for (size_t i = 0; i < r.ypix.size(); ++i) r.overlap[i] = occupied[pixel(r, i)] > 1;
}

}  // namespace neo2p::cnn::residual
