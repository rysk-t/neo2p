// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "soma_features.h"
#include "soma_model.h"
#include "finite_bits.h"

#include <algorithm>
#include <cmath>

namespace neo2p {
namespace {
struct Moments {
    double s = 0, ss = 0;
    int n = 0;
    void add(double x) {
        ++n;
        s += x;
        ss += x * x;
    }
    double mean() const { return n ? s / n : 0; }
    double var() const { return n ? std::max(0., ss / n - mean() * mean()) : 0; }
};

struct Correlation {
    Moments a, b;
    double ab = 0;
    void add(double x, double y) {
        a.add(x);
        b.add(y);
        ab += x * y;
    }
    double value() const {
        const double v = std::sqrt(a.var() * b.var());
        return v > 0 ? std::clamp((ab / a.n - a.mean() * b.mean()) / v, -1., 1.) : 0.;
    }
};

struct Contrast {
    Moments body, outer, center, rim, octant[8];
    void measure(float* out) const {
        const double scale = std::sqrt(outer.var() + .25 * body.var());
        if (scale <= 0 || !outer.n || !body.n) return;
        out[0] = float(std::clamp((body.mean() - outer.mean()) / scale, -6., 6.));
        if (rim.n && center.n) out[1] = float(std::clamp((rim.mean() - center.mean()) / scale, -6., 6.));
        for (const auto& part : octant)
            if (part.n) out[2] += float(std::clamp((part.mean() - outer.mean()) / scale, -1., 1.) / 8);
        out[3] = float(std::sqrt(body.var()) / scale);
    }
};
} // namespace

SomaFeatures somaFeatures(const RoiStat& r, const std::vector<float>& movie, const std::vector<float>& mean,
                          const std::vector<float>& amplitude, int h, int w, int y0, int x0, double dy, double dx,
                          const std::vector<uint8_t>& missing) {
    SomaFeatures f{};
    const size_t pixels = size_t(h) * w, n = r.ypix.size(), total = n + r.somaOutlineExtra.size();
    if (!n || r.xpix.size() != n || !pixels || mean.size() != pixels || amplitude.size() != pixels || movie.size() % pixels ||
        (!missing.empty() && missing.size() != pixels) || !(dy > 0 && dx > 0))
        return f;
    const auto point = [&](size_t j) {
        const auto yx = j < n ? std::array<int, 2>{r.ypix[j], r.xpix[j]} : r.somaOutlineExtra[j - n];
        return std::array<int, 2>{yx[0] - y0, yx[1] - x0};
    };
    int top = h, left = w, bottom = 0, right = 0;
    double cy = 0, cx = 0;
    for (size_t j = 0; j < total; ++j) {
        auto [y, x] = point(j);
        if (y < 0 || y >= h || x < 0 || x >= w) return f;
        cy += y;
        cx += x;
        top = std::min(top, y);
        left = std::min(left, x);
        bottom = std::max(bottom, y);
        right = std::max(right, x);
    }
    cy /= total;
    cx /= total;
    constexpr double pi = 3.141592653589793;
    f[0] = float(std::min(4., 4 * total / (pi * dy * dx)));
    f[1] = float(1. - double(n) / total);
    const int stride = right - left + 3;
    std::vector<uint8_t> shape(size_t(bottom - top + 3) * stride);
    const auto index = [&](int y, int x) { return size_t(y - top + 1) * stride + x - left + 1; };
    Contrast spatial[2];
    double yy = 0, xx = 0, yx = 0;
    struct Sample {
        size_t p;
        bool upper, west;
    };
    std::vector<Sample> mask;
    for (size_t j = 0; j < total; ++j) {
        auto [y, x] = point(j);
        const double a = (y - cy) / dy, b = (x - cx) / dx;
        yy += a * a;
        xx += b * b;
        yx += a * b;
        shape[index(y, x)] = 1;
        const size_t p = size_t(y) * w + x;
        spatial[0].body.add(mean[p]);
        spatial[1].body.add(amplitude[p]);
        if (j < n) mask.push_back({p, y < cy, x < cx});
    }
    int perimeter = 0;
    for (size_t j = 0; j < total; ++j) {
        auto [y, x] = point(j);
        const size_t i = index(y, x);
        perimeter += 4 - shape[i - stride] - shape[i + stride] - shape[i - 1] - shape[i + 1];
    }
    f[2] = perimeter ? float(4 * pi * total / (double(perimeter) * perimeter)) : 0;
    f[3] = yy + xx > 0 ? float(std::hypot(yy - xx, 2 * yx) / (yy + xx)) : 0;
    f[4] = float(std::min(4., 8 * (yy + xx) / total));

    std::vector<size_t> background;
    for (int y = std::max(0, int(cy - dy)); y <= std::min(h - 1, int(cy + dy)); ++y)
        for (int x = std::max(0, int(cx - dx)); x <= std::min(w - 1, int(cx + dx)); ++x) {
            const double a = (y - cy) / dy, b = (x - cx) / dx, r2 = a * a + b * b;
            if (r2 > .90 * .90) continue;
            const size_t p = size_t(y) * w + x;
            if (!missing.empty() && missing[p]) continue;
            if (r2 >= .65 * .65) {
                if (y >= top && y <= bottom && x >= left && x <= right && shape[index(y, x)]) continue;
                background.push_back(p);
                spatial[0].outer.add(mean[p]);
                spatial[1].outer.add(amplitude[p]);
            } else if (r2 < .22 * .22) {
                spatial[0].center.add(mean[p]);
                spatial[1].center.add(amplitude[p]);
            } else if (r2 >= .30 * .30 && r2 <= .49 * .49) {
                const int k = (a > 0) * 4 + (b > 0) * 2 + (std::abs(a) > std::abs(b));
                spatial[0].rim.add(mean[p]);
                spatial[1].rim.add(amplitude[p]);
                spatial[0].octant[k].add(mean[p]);
                spatial[1].octant[k].add(amplitude[p]);
            }
        }
    spatial[0].measure(f.data() + 5);
    spatial[1].measure(f.data() + 9);

    // Uniform averages here make the same features reproducible from the paired mask archive.
    Correlation horizontal, vertical, surround, lag;
    Moments residual;
    std::vector<double> trace;
    for (size_t t = 0; t < movie.size(); t += pixels) {
        const float* frame = movie.data() + t;
        Moments all, up, west, bg;
        for (const auto& s : mask) {
            const float v = frame[s.p];
            if (!core::finiteBits(v)) continue;
            all.add(v);
            if (s.upper) up.add(v);
            if (s.west) west.add(v);
        }
        for (size_t p : background)
            if (core::finiteBits(frame[p])) bg.add(frame[p]);
        if (!all.n || !bg.n) continue;
        const double b = bg.mean(), a = all.mean() - b;
        surround.add(all.mean(), b);
        if (up.n && all.n > up.n) vertical.add(up.mean() - b, (all.s - up.s) / (all.n - up.n) - b);
        if (west.n && all.n > west.n) horizontal.add(west.mean() - b, (all.s - west.s) / (all.n - west.n) - b);
        if (!trace.empty()) lag.add(trace.back(), a);
        residual.add(a);
        trace.push_back(a);
    }
    const double sd = std::sqrt(residual.var());
    if (sd > 0 && trace.size() >= 4) {
        double peak = 0, skew = 0;
        for (double v : trace) {
            const double z = (v - residual.mean()) / sd;
            peak = std::max(peak, z);
            skew += z * z * z;
        }
        f[13] = float(std::min(12., peak));
        f[14] = float(std::clamp(skew / trace.size(), -5., 5.));
        f[15] = float(lag.value());
        f[16] = float(.5 * (horizontal.value() + vertical.value()));
        f[17] = float(surround.value());
        if (surround.b.var() > 0) f[18] = float(std::min(5., sd / std::sqrt(surround.b.var())));
    }
    return f;
}

double somaPrediction(const SomaFeatures& f) {
    // Keep in sync with the classifier feature transform. The expected area,
    // spatial spread and two image contrasts encode a symmetric size / polarity prior.
    static_assert(soma_model::nFeatures == SomaFeatures{}.size() + 6);
    double x[soma_model::nFeatures];
    size_t n = 0;
    for (float v : f)
        x[n++] = core::finiteBits(v) ? double(v) : 0.;
    x[n++] = std::abs(f[0] - 1.f);
    x[n++] = std::abs(f[4] - 1.f);
    for (int j : {5, 7, 9, 11})
        x[n++] = std::abs(f[j]);
    return 1. / (1. + std::exp(-soma_model::logit(x)));
}

double somaScoreThreshold() {
    return soma_model::threshold;
}

} // namespace neo2p
