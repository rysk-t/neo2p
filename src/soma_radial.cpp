// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "soma_internal.h"
#include "soma_reservations.h"

namespace neo2p::soma {
namespace {
constexpr int rays = 32, steps = 40;

struct RayTable {
    double dy[rays], dx[rays], prior[steps], smooth[9];
    RayTable() {
        for (int j = 0; j < rays; ++j) {
            dy[j] = std::sin(2 * pi * j / rays);
            dx[j] = std::cos(2 * pi * j / rays);
        }
        for (int i = 0; i < steps; ++i) {
            const double r = double(i + 1) / steps;
            prior[i] = r >= .18 && r <= .80 ? std::exp(-.5 * sq((r - .48) / .22)) : 0;
        }
        double sum = 0;
        for (int i = -4; i <= 4; ++i)
            sum += (smooth[4 + i] = std::exp(-.5 * i * i));
        for (auto& v : smooth)
            v /= sum;
    }
};
const RayTable table;

// The reference uses float32 coordinates with bilinear interpolation.
double sample(const std::vector<float>& img, const Field& f, double y, double x) {
    const double a = float(std::clamp(y, 0., double(f.h - 1)));
    const double b = float(std::clamp(x, 0., double(f.w - 1)));
    const int j = int(a), i = int(b), k = std::min(j + 1, f.h - 1), l = std::min(i + 1, f.w - 1);
    return float((1 - (a - j)) * ((1 - (b - i)) * img[f.id(j, i)] + (b - i) * img[f.id(j, l)]) +
                 (a - j) * ((1 - (b - i)) * img[f.id(k, i)] + (b - i) * img[f.id(k, l)]));
}

double edges(const std::vector<float>& smooth, const Field& f, double y, double x, double floor, std::array<double, rays>& radii) {
    double rise[rays]{}, raw[rays]{};
    for (int j = 0; j < rays; ++j) {
        const double dy = table.dy[j] * f.dy / steps, dx = table.dx[j] * f.dx / steps;
        double values[steps];
        for (int i = 0; i < steps; ++i)
            values[i] = sample(smooth, f, y + dy * (i + 1), x + dx * (i + 1));
        int peak = 0;
        for (int i = 1; i < steps - 1; ++i) {
            const double v = .5 * steps * (values[i + 1] - values[i - 1]) / (values[i] + floor) * table.prior[i];
            if (v > rise[j]) {
                rise[j] = v;
                peak = i;
            }
        }
        const double yy = y + dy * (peak + 1), xx = x + dx * (peak + 1);
        if (yy < 0 || xx < 0 || yy > f.h - 1 || xx > f.w - 1) rise[j] = 0;
        raw[j] = rise[j] > 0 ? double(peak + 1) / steps : .48;
    }
    for (int j = 0; j < rays; ++j) {
        radii[j] = .055;
        for (int k = -4; k <= 4; ++k)
            radii[j] += table.smooth[k + 4] * raw[(j + k + rays) % rays];
    }
    std::sort(rise, rise + rays);
    return .5 * (rise[rays / 2] + rise[rays / 2 - 1]);
}
} // namespace

std::vector<Radial> darkCandidates(const std::vector<float>& anchored, const Field& f, const DetectOptions& o, ThreadPool& pool,
                                   Stop cancel) {
    std::vector<Radial> cells;
    const auto mm = std::minmax_element(anchored.begin(), anchored.end());
    if (*mm.first == *mm.second) return cells;
    auto work = anchored;
    const double floor = std::max(.10 * quantile(work, .5), *mm.second * 1.e-6);
    auto a = gaussian(anchored, f, .23 * f.dy, .23 * f.dx, pool, cancel);
    if (stopped(cancel)) return {};
    for (int y = 0; y < f.h; ++y)
        for (int x = 0; x < f.w; ++x) {
            const size_t p = f.id(y, x);
            work[p] = a[f.id(y == 0 ? 1 : y - 1, x)] + a[f.id(y == f.h - 1 ? y - 1 : y + 1, x)] + a[f.id(y, x == 0 ? 1 : x - 1)] +
                      a[f.id(y, x == f.w - 1 ? x - 1 : x + 1)] - 4 * a[p];
        }
    const int ry = std::max(1, int(std::nearbyint(.18 * f.dy))), rx = std::max(1, int(std::nearbyint(.18 * f.dx)));
    for (int y = 0; y < f.h; ++y) {
        if (stopped(cancel)) return {};
        for (int x = 0; x < f.w; ++x) {
            const double v = work[f.id(y, x)];
            if (!(v > 0) || !f.observed(f.id(y, x)) || !inDetectArea(o, y, x, f.h, f.w)) continue;
            bool peak = true;
            for (int j = std::max(0, y - ry); peak && j <= std::min(f.h - 1, y + ry); ++j)
                for (int i = std::max(0, x - rx); i <= std::min(f.w - 1, x + rx); ++i)
                    if (work[f.id(j, i)] > v) {
                        peak = false;
                        break;
                    }
            if (peak) cells.push_back({y, x, 0, {}});
        }
    }
    a = gaussian(anchored, f, .065 * f.dy, .065 * f.dx, pool, cancel);
    if (stopped(cancel)) return {};
    pool.run(int(cells.size()), [&](int j) {
        if (stopped(cancel)) return;
        auto& c = cells[j];
        c.strength = edges(a, f, c.y, c.x, floor, c.radii);
    });
    if (stopped(cancel)) return {};
    std::stable_sort(cells.begin(), cells.end(), [](auto& p, auto& q) { return p.strength > q.strength; });
    // Suppress before thresholding. Earlier, stronger seeds cannot be removed by a weaker one.
    std::vector<uint8_t> blocked(f.size());
    size_t keep = 0;
    for (auto& c : cells) {
        if (stopped(cancel)) return {};
        if (c.strength <= 0 || blocked[f.id(c.y, c.x)]) continue;
        f.box(c.y, c.x, .75, [&](int y, int x, size_t p) {
            if (f.radius2(y - c.y, x - c.x) <= .75 * .75) blocked[p] = 1;
        });
        cells[keep++] = c;
    }
    cells.resize(keep);
    // First harmonic of the radii gives one bounded correction to the center.
    for (auto& c : cells) {
        if (stopped(cancel)) return {};
        double dy = 0, dx = 0;
        for (int j = 0; j < rays; ++j) {
            dy += 2 * c.radii[j] * table.dy[j] / rays;
            dx += 2 * c.radii[j] * table.dx[j] / rays;
        }
        const double scale = std::max(1., std::hypot(dy, dx) / .18);
        c.cy = c.y + f.dy * dy / scale;
        c.cx = c.x + f.dx * dx / scale;
        edges(a, f, c.cy, c.cx, floor, c.radii);
    }
    return cells;
}

void addDark(const std::vector<Radial>& cells, const Field& f, const DetectOptions& o, std::vector<RoiStat>& rows, Stop cancel) {
    detail::SomaReservations reserved(f.h, f.w, .5 * f.dy, .5 * f.dx, std::min(.5, o.maxOverlap));
    std::vector<uint8_t> near(f.size());
    for (const auto& r : rows) {
        reserved.reservePixels(pixels(r, f), false);
        const auto center = centroid(r);
        const double cy = center[0], cx = center[1];
        f.box(cy, cx, .5, [&](int y, int x, size_t p) {
            if (f.radius2(y - cy, x - cx) < .25) near[p] = 1;
        });
    }
    for (const auto& c : cells) {
        if (stopped(cancel) || int(rows.size()) >= o.maxRois || c.strength < 1.05 * (o.somaThreshold / 3.5)) break;
        if (near[f.id(c.y, c.x)]) continue;
        std::vector<size_t> mask;
        f.box(c.cy, c.cx, .86, [&](int y, int x, size_t p) {
            const double a = (y - c.cy) / f.dy, b = (x - c.cx) / f.dx;
            double index = std::atan2(a, b) * (rays / (2 * pi));
            if (index < 0) index += rays;
            const int j = int(index);
            const double part = index - j;
            const double r = c.radii[j % rays] * (1 - part) + c.radii[(j + 1) % rays] * part;
            if (f.observed(p) && a * a + b * b <= r * r) mask.push_back(p);
        });
        if (mask.empty()) continue;
        auto roi = uniform(f, mask);
        if (f.observed(f.id(roi.med[0], roi.med[1])) && inDetectArea(o, roi.med[0], roi.med[1], f.h, f.w) &&
            reserved.reservePixels(mask))
            rows.push_back(std::move(roi));
    }
}

} // namespace neo2p::soma
