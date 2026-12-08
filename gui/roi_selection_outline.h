// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace roi_selection_outline {
// The ROI's four-neighbour boundary and its in-image exterior neighbours. Neither
// depends on the display's topmost ROI map: a contained ROI still has an exterior.
template <class Visit> void boundary(const std::vector<int>& xs, const std::vector<int>& ys, int w, int h, Visit visit) {
    if (xs.empty() || xs.size() != ys.size() || w <= 0 || h <= 0) return;
    int x0 = w, y0 = h, x1 = -1, y1 = -1;
    for (size_t k = 0; k < xs.size(); ++k)
        if (xs[k] >= 0 && xs[k] < w && ys[k] >= 0 && ys[k] < h) {
            x0 = std::min(x0, xs[k]), x1 = std::max(x1, xs[k]);
            y0 = std::min(y0, ys[k]), y1 = std::max(y1, ys[k]);
        }
    if (x1 < x0 || y1 < y0) return;
    const size_t stride = size_t(x1 - x0) + 3;
    std::vector<uint8_t> mask(stride * (size_t(y1 - y0) + 3), 0);
    const auto valid = [&](int x, int y) { return x >= x0 && x <= x1 && y >= y0 && y <= y1; };
    const auto at = [&](int x, int y) { return size_t(y - y0 + 1) * stride + size_t(x - x0 + 1); };
    for (size_t k = 0; k < xs.size(); ++k)
        if (valid(xs[k], ys[k])) mask[at(xs[k], ys[k])] = 1;
    for (size_t k = 0; k < xs.size(); ++k) {
        const int x = xs[k], y = ys[k];
        if (!valid(x, y)) continue;
        const size_t p = at(x, y);
        if (mask[p - 1] && mask[p + 1] && mask[p - stride] && mask[p + stride]) continue;
        std::array<size_t, 4> outside{};
        int count = 0;
        constexpr int dx[] = {-1, 1, 0, 0}, dy[] = {0, 0, -1, 1};
        for (int d = 0; d < 4; ++d) {
            const int xx = x + dx[d], yy = y + dy[d];
            if (xx >= 0 && xx < w && yy >= 0 && yy < h && !mask[at(xx, yy)]) outside[size_t(count++)] = size_t(yy) * w + size_t(xx);
        }
        visit(size_t(y) * w + size_t(x), outside, count);
    }
}

// Draw the selection after all class colours. For a non-cell keep the magenta contour
// with the highlight just outside it, including on another ROI; if it reaches the image
// edge and has no in-image exterior, highlight that contour pixel itself.
inline void paint(std::vector<uint32_t>& rgba, const std::vector<int>& xs, const std::vector<int>& ys,
                  int w, int h, uint32_t color, bool exterior) {
    boundary(xs, ys, w, h, [&](size_t p, const std::array<size_t, 4>& outside, int count) {
        if (exterior && count) {
            for (int j = 0; j < count; ++j) rgba[outside[size_t(j)]] = color;
        } else rgba[p] = color;
    });
}
}  // namespace roi_selection_outline
