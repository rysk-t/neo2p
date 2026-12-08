// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace neo2p::shape {

// One ROI at a time. A cap also bounds the four-corner convex hull workspace.
inline constexpr std::size_t kShapePixelCap = 100000;
inline constexpr std::size_t kShapeBoxPixelCap = 1000000;
struct ShapeMetrics {
    double roughness = std::numeric_limits<double>::quiet_NaN();
    double solidity = std::numeric_limits<double>::quiet_NaN();
    bool valid = false;
};

// xpix/ypix are paired integer pixel coordinates. Missing, malformed or excessive
// data produce unknown metrics; duplicate pixels count only once. Spacing is [y,x].
inline ShapeMetrics shapeMetrics(const std::vector<double>& x, const std::vector<double>& y,
                                 double umY = 1, double umX = 1) {
    ShapeMetrics result;
    if (x.empty() || x.size() != y.size() || x.size() > kShapePixelCap) return result;
    if (!std::isfinite(umY) || !std::isfinite(umX) || umY <= 0 || umX <= 0) umY = umX = 1;
    using Pixel = std::pair<std::int64_t, std::int64_t>;
    std::vector<Pixel> pixels;
    pixels.reserve(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        // A generous bound avoids overflow in neighbour and corner arithmetic.
        if (!std::isfinite(x[i]) || !std::isfinite(y[i]) || x[i] < 0 || y[i] < 0 ||
            x[i] > 100000000 || y[i] > 100000000 || std::floor(x[i]) != x[i] || std::floor(y[i]) != y[i])
            return result;
        pixels.emplace_back(static_cast<std::int64_t>(x[i]), static_cast<std::int64_t>(y[i]));
    }
    std::sort(pixels.begin(), pixels.end());
    pixels.erase(std::unique(pixels.begin(), pixels.end()), pixels.end());
    auto minx = pixels.front().first, maxx = pixels.back().first;
    auto miny = pixels.front().second, maxy = miny;
    for (const auto& p : pixels) { miny = std::min(miny, p.second); maxy = std::max(maxy, p.second); }
    const std::uint64_t width = std::uint64_t(maxx - minx) + 3, height = std::uint64_t(maxy - miny) + 3;
    if (width > kShapeBoxPixelCap || height > kShapeBoxPixelCap || width * height > kShapeBoxPixelCap) return result;
    const std::size_t w = std::size_t(width), h = std::size_t(height);
    // 0 = unvisited empty, 1 = ROI, 2 = exterior. The padded border ensures
    // a single flood seed reaches the entire exterior, excluding enclosed holes.
    std::vector<unsigned char> box(w * h, 0);
    for (const auto& p : pixels) box[(std::size_t(p.second - miny) + 1) * w + std::size_t(p.first - minx) + 1] = 1;
    std::vector<std::size_t> queue;
    queue.reserve(w * h);
    queue.push_back(0); box[0] = 2;
    for (std::size_t head = 0; head < queue.size(); ++head) {
        const auto i = queue[head], bx = i % w, by = i / w;
        auto visit = [&](std::size_t n) { if (!box[n]) { box[n] = 2; queue.push_back(n); } };
        if (bx) visit(i - 1);
        if (bx + 1 < w) visit(i + 1);
        if (by) visit(i - w);
        if (by + 1 < h) visit(i + w);
    }
    double perimeter = 0;
    for (const auto& p : pixels) {
        const auto i = (std::size_t(p.second - miny) + 1) * w + std::size_t(p.first - minx) + 1;
        if (box[i - 1] == 2) perimeter += umY;
        if (box[i + 1] == 2) perimeter += umY;
        if (box[i - w] == 2) perimeter += umX;
        if (box[i + w] == 2) perimeter += umX;
    }
    // Convex hull of pixel corners in integer coordinates; scale only when measuring.
    std::vector<Pixel> corners;
    corners.reserve(pixels.size() * 4);
    for (const auto& p : pixels) {
        corners.emplace_back(p.first, p.second);
        corners.emplace_back(p.first + 1, p.second);
        corners.emplace_back(p.first, p.second + 1);
        corners.emplace_back(p.first + 1, p.second + 1);
    }
    std::sort(corners.begin(), corners.end());
    corners.erase(std::unique(corners.begin(), corners.end()), corners.end());
    auto cross = [](const Pixel& a, const Pixel& b, const Pixel& c) {
        return double(b.first - a.first) * double(c.second - a.second) -
               double(b.second - a.second) * double(c.first - a.first);
    };
    std::vector<Pixel> hull;
    hull.reserve(corners.size() * 2);
    for (const auto& p : corners) {
        while (hull.size() >= 2 && cross(hull[hull.size()-2], hull.back(), p) <= 0) hull.pop_back();
        hull.push_back(p);
    }
    const std::size_t lower = hull.size();
    for (std::size_t i = corners.size() - 1; i-- > 0;) {
        const auto& p = corners[i];
        while (hull.size() > lower && cross(hull[hull.size()-2], hull.back(), p) <= 0) hull.pop_back();
        hull.push_back(p);
    }
    hull.pop_back();
    double hullPerimeter = 0, twiceArea = 0;
    // Translate before cross products to avoid cancellation for large coordinates.
    const auto origin = hull.front();
    for (std::size_t i = 0; i < hull.size(); ++i) {
        const auto& a = hull[i]; const auto& b = hull[(i + 1) % hull.size()];
        hullPerimeter += std::hypot(double(b.first - a.first) * umX, double(b.second - a.second) * umY);
        twiceArea += double(a.first - origin.first) * double(b.second - origin.second) -
                     double(a.second - origin.second) * double(b.first - origin.first);
    }
    const double hullArea = std::abs(twiceArea) * 0.5 * umX * umY;
    if (!(hullPerimeter > 0) || !(hullArea > 0) || !std::isfinite(hullPerimeter) || !std::isfinite(hullArea)) return result;
    result.roughness = perimeter / hullPerimeter;
    result.solidity = double(pixels.size()) * umX * umY / hullArea;
    result.valid = std::isfinite(result.roughness) && std::isfinite(result.solidity);
    return result;
}
}  // namespace neo2p::shape
