// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "cnn/scale.h"
#include "motion_correct.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace neo2p::cnn {
namespace {

double mapCenter(int i, int from, int to) {
    return (i + .5) * to / from - .5;
}

struct Axis {
    int lo, hi, nearest;
    double fraction;

    Axis(int i, int from, int to) {
        const double at = std::clamp(mapCenter(i, from, to), 0., double(to - 1));
        lo = int(at);
        hi = std::min(lo + 1, to - 1);
        nearest = int(std::nearbyint(at));
        fraction = at - lo;
    }
};

double interpolate(double a, double b, double c, double d, double fy, double fx) {
    return (1 - fy) * ((1 - fx) * a + fx * b) + fy * ((1 - fx) * c + fx * d);
}

}  // namespace

bool resample(const Image& src, const DetectOptions& o, double factor, Image& dst,
              DetectOptions& scaled, ThreadPool& pool, Cancel cancel, std::string& err) {
    if (stopped(cancel)) return err = "Canceled", false;
    const double height = std::nearbyint(src.h * factor), width = std::nearbyint(src.w * factor);
    if (height < 1 || width < 1 || height * width > std::numeric_limits<int>::max() - 64)
        return err = "neoSoma CNN 1.0 Light: invalid supplemental image dimensions", false;
    return resample(src, o, int(height), int(width), dst, scaled, pool, cancel, err);
}

bool resample(const Image& src, const DetectOptions& o, int height, int width, Image& dst,
              DetectOptions& scaled, ThreadPool& pool, Cancel cancel, std::string& err) {
    if (stopped(cancel)) return err = "Canceled", false;
    if (height < 1 || width < 1 || double(height) * width > std::numeric_limits<int>::max() - 64)
        return err = "neoSoma CNN 1.0 Light: invalid supplemental image dimensions", false;
    dst.h = height;
    dst.w = width;
    const size_t n = size_t(dst.h) * dst.w;
    dst.input.resize(n * inputs);
    dst.mean.resize(n);
    dst.deviation.resize(n);
    dst.missing.resize(n);
    scaled = o;
    scaled.cnnExtraCandidates = false;  // widen only the primary shortlist
    std::shared_ptr<std::vector<uint8_t>> area;
    if (o.area) scaled.area = area = std::make_shared<std::vector<uint8_t>>(n);
    std::vector<Axis> columns;
    columns.reserve(dst.w);
    for (int x = 0; x < dst.w; ++x) columns.emplace_back(x, dst.w, src.w);
    pool.run(dst.h, [&](int y) {
        if (stopped(cancel)) return;
        const Axis v(y, dst.h, src.h);
        for (int x = 0; x < dst.w; ++x) {
            const auto& u = columns[x];
            const size_t j = size_t(y) * dst.w + x;
            const size_t k = size_t(v.nearest) * src.w + u.nearest;
            dst.missing[j] = src.missing[k];
            if (area) (*area)[j] = (*o.area)[k];
            const size_t a = size_t(v.lo) * src.w + u.lo, b = size_t(v.lo) * src.w + u.hi;
            const size_t c = size_t(v.hi) * src.w + u.lo, d = size_t(v.hi) * src.w + u.hi;
            auto sample = [&](const auto& srcValues) {
                return interpolate(srcValues[a], srcValues[b], srcValues[c], srcValues[d], v.fraction, u.fraction);
            };
            dst.mean[j] = sample(src.mean);
            dst.deviation[j] = sample(src.deviation);
            for (int z = 0; z < inputs; ++z) {
                const float* s = src.input.data() + z;
                dst.input[j * inputs + z] = float(interpolate(s[a * inputs], s[b * inputs], s[c * inputs],
                                                              s[d * inputs], v.fraction, u.fraction));
            }
        }
    });
    if (stopped(cancel)) return err = "Canceled", false;
    return true;
}

Proposal toNative(const Proposal& p, const Image& grid, const Image& native) {
    Proposal out = p;
    out.y = int(std::nearbyint(mapCenter(p.y, grid.h, native.h)));
    out.x = int(std::nearbyint(mapCenter(p.x, grid.w, native.w)));
    const auto value = [&](int y, int x) -> double {
        return unsigned(y) < side && unsigned(x) < side ? p.mask[y * side + x] : 0;
    };
    // Preserve the subpixel offset of the predicted center and zero-pad the
    // support outside the learned mask. Clamping here would extend its border.
    for (int y = 0; y < side; ++y) {
        const double v = mapCenter(out.y + y - radius, native.h, grid.h) - p.y + radius;
        const int a = int(std::floor(v));
        for (int x = 0; x < side; ++x) {
            const double u = mapCenter(out.x + x - radius, native.w, grid.w) - p.x + radius;
            const int b = int(std::floor(u));
            const double z = interpolate(value(a, b), value(a, b + 1), value(a + 1, b), value(a + 1, b + 1),
                                         v - a, u - b);
            out.mask[y * side + x] = uint8_t(std::lround(z));
        }
    }
    return out;
}

std::shared_ptr<const std::vector<std::uint8_t>> resampleArea(const DetectOptions& o, int h, int w, int gh, int gw) {
    if (!o.area) return nullptr;
    auto area = std::make_shared<std::vector<std::uint8_t>>(size_t(gh) * gw);
    std::vector<Axis> columns;
    columns.reserve(gw);
    for (int x = 0; x < gw; ++x) columns.emplace_back(x, gw, w);
    for (int y = 0; y < gh; ++y) {
        const Axis v(y, gh, h);
        for (int x = 0; x < gw; ++x) (*area)[size_t(y) * gw + x] = (*o.area)[size_t(v.nearest) * w + columns[x].nearest];
    }
    return area;
}

void resampleMap(const std::vector<float>& src, int sh, int sw, int h, int w, std::vector<float>& dst) {
    dst.resize(size_t(h) * w);
    std::vector<Axis> columns;
    columns.reserve(w);
    for (int x = 0; x < w; ++x) columns.emplace_back(x, w, sw);
    for (int y = 0; y < h; ++y) {
        const Axis v(y, h, sh);
        for (int x = 0; x < w; ++x) {
            const auto& u = columns[x];
            const auto at = [&](int yy, int xx) { return double(src[size_t(yy) * sw + xx]); };
            dst[size_t(y) * w + x] = float(interpolate(at(v.lo, u.lo), at(v.lo, u.hi), at(v.hi, u.lo), at(v.hi, u.hi),
                                                       v.fraction, u.fraction));
        }
    }
}

}  // namespace neo2p::cnn
