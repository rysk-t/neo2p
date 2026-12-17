// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "soma_scales.h"

#include "extract.h"
#include "finite_bits.h"

#include <algorithm>
#include <cmath>

namespace neo2p::soma {
namespace {

struct Pick {
    size_t pass, index;
    double score;
};

// Index the union in crop coordinates. A pixel may belong to several ROIs.
// Keep the owners separate so that several touching cells do not look like one duplicate.
class Occupancy {
    struct Link { size_t row, next; };
    static constexpr size_t empty = size_t(-1);
    int width_, top_, left_;
    double dy_, dx_;
    std::vector<size_t> head_, intersections_, touched_;
    std::vector<uint8_t> blocked_;
    std::vector<Link> links_;

    size_t pixel(const RoiStat& r, size_t i) const {
        return size_t(r.ypix[i] - top_) * width_ + (r.xpix[i] - left_);
    }

public:
    Occupancy(int h, int w, int y, int x, const DetectOptions& o)
        : width_(w), top_(y), left_(x),
          dy_(o.method == DetectMethod::NeoSoma ? o.diameter[0] / 3 : 4.),
          dx_(o.method == DetectMethod::NeoSoma ? o.diameter[1] / 3 : 4.),
          head_(size_t(h) * w, empty), blocked_(head_.size()) {}

    void insert(const RoiStat& r) {
        const size_t row = intersections_.size();
        intersections_.push_back(0);
        for (size_t i = 0; i < r.ypix.size(); ++i) {
            auto& first = head_[pixel(r, i)];
            links_.push_back({row, first});
            first = links_.size() - 1;
        }
        const int cy = r.med[0] - top_, cx = r.med[1] - left_;
        const int height = int(head_.size() / width_);
        const int ry = int(dy_), rx = int(dx_);
        for (int y = std::max(0, cy - ry); y <= std::min(height - 1, cy + ry); ++y)
            for (int x = std::max(0, cx - rx); x <= std::min(width_ - 1, cx + rx); ++x) {
                const double a = (y - cy) / dy_, b = (x - cx) / dx_;
                if (a * a + b * b <= 1.) blocked_[size_t(y) * width_ + x] = 1;
            }
    }

    bool accept(RoiStat& r, const std::vector<RoiStat>& prior, double maxOverlap) {
        const size_t n = r.ypix.size();
        if (!n || blocked_[size_t(r.med[0] - top_) * width_ + (r.med[1] - left_)]) return false;
        for (size_t j : touched_) intersections_[j] = 0;
        touched_.clear();
        size_t shared = 0;
        r.overlap.assign(n, 0);
        for (size_t i = 0; i < n; ++i) {
            const auto owner = head_[pixel(r, i)];
            if (owner == empty) continue;
            ++shared;
            // A review candidate never takes signal pixels away from an earlier ROI.
            r.overlap[i] = 1;
            for (size_t k = owner; k != empty; k = links_[k].next) {
                const size_t j = links_[k].row;
                if (!intersections_[j]++) touched_.push_back(j);
                const size_t common = intersections_[j], m = prior[j].ypix.size();
                // IoU >= 0.25, or at least half of the smaller mask covered.
                if (5 * common >= m + n || 2 * common >= std::min(n, m)) return false;
            }
        }
        return shared < n && double(shared) / double(n) <= maxOverlap;
    }
};

}  // namespace

bool appendScales(DetectOutput& result, ScalePasses& passes, int ch, int cw, int y0, int x0,
                  const DetectOptions& o, std::string& err, const std::atomic<bool>* cancel) {
    std::vector<Pick> order;
    const bool cnn = o.method == DetectMethod::NeoSomaCnn;
    for (size_t k = 0; k < passes.size(); ++k) {
        for (size_t j = 0; j < passes[k].size(); ++j) {
            const auto& r = passes[k][j];
            // The trace classifier is not available during standalone detection.
            // For CNN, keep the network's normal, per-scale shortlist.
            const double score = cnn ? r.cnnScore : r.somaScore;
            if (core::finiteBits(score) && (cnn || score >= somaScoreThreshold()))
                order.push_back({k, j, score});
        }
    }
    if (cancel && cancel->load()) return err = "Canceled", false;
    if (order.empty()) return true;
    std::stable_sort(order.begin(), order.end(), [](const Pick& a, const Pick& b) { return a.score > b.score; });
    Occupancy occupied(ch, cw, y0, x0, o);
    for (const auto& r : result.stat) occupied.insert(r);
    for (const auto& pick : order) {
        if (cancel && cancel->load()) return err = "Canceled", false;
        auto& r = passes[pick.pass][pick.index];
        if (!occupied.accept(r, result.stat, cnn ? o.maxOverlap : std::min(.5, o.maxOverlap))) continue;
        if (result.found >= o.maxRois) {
            result.limitReached = true;
            break;
        }
        r.somaDiameterOffset = diameterOffsets[pick.pass];
        occupied.insert(r);
        result.stat.push_back(std::move(r));
        ++result.scaleCandidates[pick.pass];
        ++result.found;
    }
    return true;
}

}  // namespace neo2p::soma
