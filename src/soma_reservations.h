// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace neo2p::detail {
// Keep every accepted mask within its overlap limit, including after later insertions.
class SomaReservations {
    int h_, w_;
    double ry_, rx_, limit_;
    std::vector<uint8_t> blocked_;
    std::vector<int> owner_; // -1 free, -2 shared, otherwise the sole owner's index
    std::vector<size_t> area_, shared_;

  public:
    SomaReservations(int h, int w, double ry, double rx, double limit)
        : h_(h), w_(w), ry_(ry), rx_(rx), limit_(limit), blocked_(size_t(h) * w), owner_(size_t(h) * w, -1) {}
    bool blocked(int y, int x) const { return blocked_[size_t(y) * w_ + x] != 0; }
    int owner(size_t pixel) const { return owner_[pixel]; }
    // Supplemental rings and radial masks do their own center suppression. Preserve the
    // cumulative sharing budget even when seeding it with already-accepted base masks.
    bool reservePixels(const std::vector<size_t>& pixels, bool protect = true) {
        if (pixels.empty()) return false;
        size_t overlap = 0;
        std::vector<int> newlyShared;
        for (size_t p : pixels) {
            overlap += owner_[p] != -1;
            if (owner_[p] >= 0) newlyShared.push_back(owner_[p]);
        }
        if (protect && double(overlap) / pixels.size() > limit_) return false;
        std::sort(newlyShared.begin(), newlyShared.end());
        for (size_t j = 0; j < newlyShared.size();) {
            size_t end = j + 1, id = size_t(newlyShared[j]);
            while (end < newlyShared.size() && newlyShared[end] == newlyShared[j]) ++end;
            if (protect && double(shared_[id] + end - j) / area_[id] > limit_) return false;
            j = end;
        }
        for (int id : newlyShared) ++shared_[id];
        for (size_t p : pixels) owner_[p] = owner_[p] == -1 ? int(area_.size()) : -2;
        shared_.push_back(overlap);
        area_.push_back(pixels.size());
        return true;
    }
    bool accept(int cy, int cx, const std::vector<size_t>& pixels) {
        if (blocked(cy, cx) || !reservePixels(pixels)) return false;
        const int dy = int(std::ceil(ry_)), dx = int(std::ceil(rx_));
        for (int y = std::max(0, cy - dy); y <= std::min(h_ - 1, cy + dy); ++y)
            for (int x = std::max(0, cx - dx); x <= std::min(w_ - 1, cx + dx); ++x) {
                const double a = (y - cy) / ry_, b = (x - cx) / rx_;
                if (a * a + b * b <= .75 * .75) blocked_[size_t(y) * w_ + x] = 1;
            }
        return true;
    }
};
} // namespace neo2p::detail
