// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>

namespace scatter_view {
struct Limits { std::array<double, 2> lo, hi; };

// Mouse-to-plot conversion extrapolates outside the plot. Clamp points while
// drawing a selection, not the completed selection when the viewport changes.
inline std::array<double, 2> clampPoint(const Limits& limits, std::array<double, 2> p) {
    for (int a = 0; a < 2; ++a) p[a] = std::clamp(p[a], limits.lo[a], limits.hi[a]);
    return p;
}

inline bool inBox(const std::array<double, 2>& a, const std::array<double, 2>& b, double x, double y) {
    return x >= std::min(a[0], b[0]) && x <= std::max(a[0], b[0]) &&
           y >= std::min(a[1], b[1]) && y <= std::max(a[1], b[1]);
}

// A shared zoom fraction preserves the x/y aspect ratio of the full-view limits.
// Selection remains in plot coordinates and is independent of this viewport.
struct View {
    bool manual = false;
    double fraction = 1;
    std::array<double, 2> center{};
    void reset() { *this = View{}; }
    Limits limits(const Limits& full) const {
        if (!manual) return full;
        Limits r;
        for (int a = 0; a < 2; ++a) {
            const double half = (full.hi[a] - full.lo[a]) * fraction / 2;
            r.lo[a] = center[a] - half;
            r.hi[a] = center[a] + half;
        }
        return r;
    }
    void zoom(const Limits& current, double x, double y, double wheel) {
        const double next = std::clamp(fraction * std::pow(1.2, -wheel), 1e-4, 16.0);
        const std::array<double, 2> anchor{x, y};
        for (int a = 0; a < 2; ++a)
            center[a] = anchor[a] + ((current.lo[a] + current.hi[a]) / 2 - anchor[a]) * (next / fraction);
        fraction = next;
        manual = true;
    }
    void pan(const Limits& current, double dx, double dy) {
        center = {(current.lo[0] + current.hi[0]) / 2 - dx * (current.hi[0] - current.lo[0]),
                  (current.lo[1] + current.hi[1]) / 2 + dy * (current.hi[1] - current.lo[1])};
        manual = true;
    }
};
}  // namespace scatter_view
