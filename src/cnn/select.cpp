// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "cnn/select.h"
#include "cnn/fit.h"
#include "cnn/math.h"
#include "finite_bits.h"
#include "motion_correct.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace neo2p::cnn {
namespace {
constexpr int half = 18, patch = 36, area = patch * patch;

int reflect(int k, int n) {
    if (n <= 1) return 0;
    while (k < 0 || k >= n) k = k < 0 ? -k : 2 * (n - 1) - k;
    return k;
}

// Percentiles use linear interpolation between the two neighbouring order statistics.
double quantile(double* values, int n, double q) {
    const double f = q * (n - 1);
    auto position = values + int(f);
    std::nth_element(values, position, values + n);
    const double a = *position;
    if (f == int(f)) return a;
    return a + (f - int(f)) * (*std::min_element(position + 1, values + n) - a);
}

int inside(const Image& im, const Proposal& p, int k) {
    const int y = p.y + k / side - radius, x = p.x + k % side - radius;
    if (unsigned(y) >= unsigned(im.h) || unsigned(x) >= unsigned(im.w)) return -1;
    const int i = y * im.w + x;
    return im.missing[i] ? -1 : i;
}

// Four soft-mask features and five each from time mean and deviation.
// Intensities outside the crop are reflected, mask pixels outside it are absent.
float statistics(const Image& im, const Proposal& p, int maxMask) {
    float mask[area]{};
    double sum = 0, sq = 0, spread = 0;
    for (int k = 0; k < pixels; ++k) {
        if (inside(im, p, k) < 0) continue;
        const int y = k / side - radius, x = k % side - radius;
        const float v = float(p.mask[k]) / maxMask;
        mask[(y + half) * patch + x + half] = v;
        sum += v;
        sq += double(v) * v;
        spread += double(v) * (x * x + y * y);
    }
    float values[14] = {float(sum), 1.f, float(sq / sum), float(spread / sum)};
    int pos = 4;
    for (const auto* source : {im.mean.data(), im.deviation.data()}) {
        double raw[area], work[area];
        int i = 0;
        for (int y = -half; y < half; ++y) {
            const auto* row = source + size_t(reflect(p.y + y, im.h)) * im.w;
            for (int x = -half; x < half; ++x) raw[i++] = row[reflect(p.x + x, im.w)];
        }
        std::copy_n(raw, area, work);
        const double lo = quantile(work, area, .01), hi = quantile(work, area, .99);
        const double scale = std::max(hi - lo, 1.e-6);
        double weighted = 0, ring = 0, square = 0;
        float peak = 0;
        int count = 0;
        for (int k = 0; k < area; ++k) {
            const int y = k / patch - half, x = k % patch - half, d = x * x + y * y;
            const float z = float(std::clamp((raw[k] - lo) / scale, 0., 1.));
            weighted += double(z) * mask[k];
            if (d >= 81 && d < 196) {
                ring += z;
                square += double(z) * z;
                ++count;
            }
            if (d <= 36) peak = std::max(peak, z);
        }
        ring /= count;
        values[pos++] = float(weighted / sum);
        values[pos++] = float(ring);
        values[pos++] = float(std::sqrt(std::max(0., square / count - ring * ring)));
        values[pos++] = float(weighted / sum - ring);
        values[pos++] = peak;
    }
    float logit = float(fit::intercept[0]);
    for (int k = 0; k < 14; ++k)
        logit += ((values[k] - float(fit::mean[k])) / float(fit::scale[k])) * float(fit::coef[k]);
    return sigmoid(logit);
}

double logit(double p) { return std::log(p / (1 - p)); }

}  // namespace

bool select(const Image& im, const Prediction& pred, Selection& result,
            ThreadPool& pool, Cancel cancel, std::string& err, bool extraCandidates) {
    if (stopped(cancel)) return err = "Canceled", false;
    Selection current;
    const auto& peaks = pred.peaks;
    const int n = int(peaks.size());
    if (!n) {
        result = std::move(current);
        return true;
    }
    std::vector<double> odds(n);
    for (int j = 0; j < n; ++j) {
        const double p = peaks[j].center;
        if (!core::finiteBits(p) || p < 0. || p > 1.) return err = "neoSoma CNN 1.0 Light: invalid score", false;
        odds[j] = logit(std::clamp(p, .0001, .9999));
    }
    auto sorted = odds;
    const double top = quantile(sorted.data(), n, .9);
    const double scale = std::max(.25, (top - quantile(sorted.data(), n, .5)) / 2.);
    std::vector<int> maxima(n);
    for (int j = 0; j < n; ++j) {
        const auto& p = peaks[j];
        int sum = 0, square = 0;
        for (int k = 0; k < pixels; ++k) {
            const int v = p.mask[k];
            sum += v;
            square += v * v;
            if (inside(im, p, k) >= 0) maxima[j] = std::max(maxima[j], v);
        }
        if (maxima[j] < maskThreshold) continue;
        // The sharpness covariate is measured on the entire predicted patch,
        // including the part past the image boundary, as in calibration.
        const double sharp = square / (255. * sum);
        const double s = logit(std::clamp(sharp, .001, .999));
        const double relative = odds[j] - top, partial = odds[j] - .5 * top;
        const double scores[] = {
            p.center, p.center * sharp, p.center * std::sqrt(p.foreground / 255.),
            relative / scale, relative, partial, partial + s, 1. / (1. + std::exp(-odds[j] - s)),
        };
        for (int k = 0; k < 8; ++k) current.counts[k] += scores[k] >= fit::cuts[k];
        current.picked.push_back({j, 0.f});
    }
    auto counts = current.counts;
    std::sort(counts.begin(), counts.end());
    const size_t budget = (size_t(counts[3]) + counts[4]) / 2;
    pool.run(int(current.picked.size()), [&](int i) {
        if (stopped(cancel)) return;
        auto& pick = current.picked[i];
        const auto& p = peaks[pick.index];
        pick.score = .75f * p.center + .25f * statistics(im, p, maxima[pick.index]);
    });
    if (stopped(cancel)) return err = "Canceled", false;
    for (const auto& p : current.picked)
        if (!core::finiteBits(p.score)) return err = "neoSoma CNN 1.0 Light: nonfinite rank", false;
    std::stable_sort(current.picked.begin(), current.picked.end(),
                     [](const Pick& a, const Pick& b) { return a.score > b.score; });
    // The trace classifier sees the next half-budget as well. No ROI is
    // removed by its decision: negative candidates remain available for review.
    const size_t candidates = extraCandidates ? budget + (budget + 1) / 2 : budget;
    current.picked.resize(std::min(candidates, current.picked.size()));
    result = std::move(current);
    return true;
}
}  // namespace neo2p::cnn
