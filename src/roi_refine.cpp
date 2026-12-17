// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "cnn/refine.h"
#include "cnn/select.h"
#include "detect.h"
#include "finite_bits.h"
#include "motion_correct.h"
#include "roi_wand.h"
#include "soma_internal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

namespace neo2p {
namespace {
// The two detectors use the same 25 x 25 patch and the same boundary solver.
// A classic mask is converted to a patch locally, without running the CNN.
using cnn::maskThreshold;
using cnn::pixels;
using cnn::Proposal;
using cnn::radius;
using cnn::side;
using cnn::stopped;
using cnn::ThreadPool;
constexpr int rays = 72, middle = pixels / 2;
constexpr double pi = 3.14159265358979323846;
using Mask = std::array<uint8_t, pixels>;

int offsetY(int k) { return k / side - radius; }
int offsetX(int k) { return k % side - radius; }
int distance2(int k) { return offsetY(k) * offsetY(k) + offsetX(k) * offsetX(k); }

// Maximum IoU with a pixel disk at the predicted centre. Accumulate complete
// shells (including equal-distance pixels together) to avoid direction bias.
double roundness(const Mask& mask, int area) {
    constexpr int last = radius * radius;
    int total[last + 1]{}, hits[last + 1]{};
    for (int k = 0; k < pixels; ++k) {
        const int d = distance2(k);
        if (d <= last) ++total[d], hits[d] += mask[k];
    }
    int overlap = 0, size = 0;
    double best = 0;
    for (int d = 0; d <= last; ++d) {
        if (!total[d]) continue;
        overlap += hits[d];
        size += total[d];
        best = std::max(best, double(overlap) / (size + area - overlap));
    }
    return best;
}

bool connected(const Mask& mask, int first, int count) {
    Mask seen{};
    int stack[pixels], n = 1;
    seen[first] = 1;
    stack[0] = first;
    for (int i = 0; i < n; ++i) {
        const int k = stack[i];
        const auto add = [&](int j) {
            if (!seen[j] && mask[j] == mask[first]) stack[n++] = j, seen[j] = 1;
        };
        if (k >= side) add(k - side);
        if (k + side < pixels) add(k + side);
        if (k % side) add(k - 1);
        if (k % side + 1 < side) add(k + 1);
    }
    return n == count;
}

// Normalize each channel using the same central 90% range as the study.
template<class Image, class T>
bool addChannel(const Image& im, const Proposal& p, const std::vector<T>& channel,
                std::array<double, pixels>& guide) {
    std::array<float, pixels> values;
    for (int k = 0; k < pixels; ++k) {
        const size_t at = size_t(p.y + offsetY(k)) * im.w + (p.x + offsetX(k));
        values[k] = float(channel[at]);
        if ((!im.missing.empty() && im.missing[at]) || !core::finiteBits(values[k])) return false;
    }
    auto sorted = values;
    std::sort(sorted.begin(), sorted.end());
    const auto quantile = [&](double q) {
        const double pos = q * (pixels - 1);
        const int i = int(pos);
        return (1. - (pos - i)) * sorted[i] + (pos - i) * sorted[i + 1];
    };
    const double lo = quantile(.05), span = quantile(.95) - lo;
    if (span > 1.e-8)
        for (int k = 0; k < pixels; ++k)
            guide[k] += .325 * std::clamp((values[k] - lo) / span, 0., 1.);
    return true;
}

bool displacements(const std::array<double, pixels>& guide, const Proposal& p, double r, double (&shift)[rays]) {
    std::array<float, pixels> patch;
    for (int k = 0; k < pixels; ++k) patch[k] = float(guide[k] + .35 * p.mask[k] / 255.);

    s2p::MagicWandOptions opts;
    opts.minDiameterUm = .65 * (2 * r);  // umPerPx = 1, so diameters are in native pixels
    opts.maxDiameterUm = std::min(23., 1.35 * (2 * r));
    opts.smoothness = .25;
    opts.numAngles = rays;
    auto w = s2p::magicWand(patch.data(), side, side, radius, radius, opts);
    if (!w.ok || w.contourX.size() != rays || w.contourY.size() != rays) return false;
    double raw[rays];
    for (int j = 0; j < rays; ++j) {
        const double delta = std::hypot(double(w.contourX[j]) - radius, double(w.contourY[j]) - radius) - r;
        // Ignore a putative edge two or more pixels from the expected boundary.
        raw[j] = delta * std::clamp((2. - std::abs(delta)) / .75, 0., 1.);
    }
    // Smooth over adjacent rays, including the seam at zero degrees.
    for (int j = 0; j < rays; ++j) {
        double sum = 0, norm = 0;
        for (int k = -5; k <= 5; ++k) {
            const double weight = std::exp(-.5 * k * k / (1.3 * 1.3));
            sum += weight * raw[(j + rays + k) % rays];
            norm += weight;
        }
        shift[j] = std::clamp(sum / norm, -1., 1.);
    }
    return true;
}

struct Change {
    Mask mask{};
    bool proposed = false;
};

// Look for an outer edge in the image guide alone. A fixed-area prior in
// the contour search would favor the very boundary we are trying to extend.
bool growMask(const std::array<double, pixels>& guide, const Proposal& p, const DetectOptions& o,
              int h, int w, int area, Mask& mask) {
    const double r = std::sqrt(area / pi);
    const double outer = std::min({1.40 * r, r + 1.6, double(radius - 2)});
    if (outer < r + .65) return false;
    std::array<float, pixels> patch;
    std::copy(guide.begin(), guide.end(), patch.begin());
    s2p::MagicWandOptions opts;
    opts.minDiameterUm = 2 * (r + .25);
    opts.maxDiameterUm = 2 * outer;
    opts.smoothness = .25;
    opts.numAngles = rays;
    const auto contour = s2p::magicWand(patch.data(), side, side, radius, radius, opts);
    if (!contour.ok || contour.contourX.size() != rays || contour.contourY.size() != rays ||
        contour.meanRadiusPx < r + .5) return false;

    const auto sample = [&](double x, double y) {
        const int ix = int(x), iy = int(y), k = iy * side + ix;
        const double tx = x - ix, ty = y - iy;
        return (1 - ty) * ((1 - tx) * guide[k] + tx * guide[k + 1]) +
            ty * ((1 - tx) * guide[k + side] + tx * guide[k + side + 1]);
    };
    int supported = 0;
    for (int j = 0; j < rays; ++j) {
        const double x = contour.contourX[j], y = contour.contourY[j];
        const double distance = std::hypot(x - radius, y - radius);
        if (distance < r + .35 || distance > outer + .1) continue;
        const double dx = (x - radius) / distance, dy = (y - radius) / distance;
        if (sample(x - .75 * dx, y - .75 * dy) - sample(x + .75 * dx, y + .75 * dy) >= .10) ++supported;
    }
    if (supported < 2 * rays / 3) return false;

    Mask grown = mask;
    int count = area, retained = 0;
    for (size_t i = 0; i < contour.xpix.size(); ++i) {
        const int x = contour.xpix[i], y = contour.ypix[i], k = y * side + x;
        if (mask[k]) {
            ++retained;
        } else if (!grown[k]) {
            if (!inDetectArea(o, p.y + y - radius, p.x + x - radius, h, w)) return false;
            grown[k] = 1;
            ++count;
        }
    }
    if (10 * retained < 9 * area || count < area + 2 || count > 2 * area ||
        !connected(grown, middle, count) || !connected(grown, 0, pixels - count)) return false;
    mask = grown;
    return true;
}

template<class Image>
bool propose(const Image& im, const Proposal& p, const DetectOptions& o, bool allowGrowth, Mask& mask) {
    if (p.y < radius || p.x < radius || p.y >= im.h - radius || p.x >= im.w - radius) return false;
    int area = 0;
    for (int k = 0; k < pixels; ++k) {
        mask[k] = p.mask[k] >= maskThreshold;
        area += mask[k];
    }
    if (!mask[middle] || mask[0] || area < (allowGrowth ? 16 : 30) || area > 315) return false;
    const double round = roundness(mask, area);
    const double strength = .35 * std::clamp((round - .90) / .08, 0., 1.);
    if (strength == 0 && (!allowGrowth || round < .80)) return false;
    std::array<double, pixels> guide{};
    if (!addChannel(im, p, im.mean, guide) || !addChannel(im, p, im.deviation, guide)) return false;
    const auto range = std::minmax_element(guide.begin(), guide.end());
    if (*range.second - *range.first <= 1.e-8) return false;
    if (allowGrowth && growMask(guide, p, o, im.h, im.w, area, mask)) return true;
    if (area < 30 || strength == 0) return false;
    const double r = std::sqrt(area / pi);
    double shift[rays];
    if (!displacements(guide, p, r, shift)) return false;

    // Only the narrow boundary band can change. Keep its original number of
    // pixels, favoring directions with a supported outward displacement.
    double scores[pixels];
    int order[pixels], n = 0, keep = 0;
    for (int k = 0; k < pixels; ++k) {
        if (std::abs(std::sqrt(double(distance2(k))) - r) >= 1.35) continue;
        double a = std::atan2(double(offsetY(k)), double(offsetX(k))) * rays / (2 * pi);
        if (a < 0) a += rays;
        const int j = int(a);
        const double move = (1 - (a - j)) * shift[j % rays] + (a - j) * shift[(j + 1) % rays];
        scores[k] = p.mask[k] / 255. + strength * move;
        order[n++] = k;
        keep += mask[k];
    }
    std::stable_sort(order, order + n, [&](int a, int b) { return scores[a] > scores[b]; });
    bool changed = false;
    for (int i = 0; i < n; ++i) {
        const int k = order[i];
        if (i < keep && !mask[k]) {
            if (!inDetectArea(o, p.y + offsetY(k), p.x + offsetX(k), im.h, im.w)) return false;
            changed = true;
        }
        mask[k] = i < keep;
    }
    return changed && connected(mask, middle, area) && connected(mask, 0, pixels - area);
}

template<class Image, class Apply>
int refinePatches(const Image& im, const std::vector<Proposal>& selected, const DetectOptions& o,
                  bool allowGrowth, ThreadPool& pool, cnn::Cancel cancel, std::vector<uint8_t> occupied, Apply apply) {
    if (stopped(cancel)) return -1;
    if (selected.empty()) return 0;
    std::vector<Change> changes(selected.size());
    pool.run(int(selected.size()), [&](int i) {
        if (!stopped(cancel)) changes[i].proposed = propose(im, selected[i], o, allowGrowth, changes[i].mask);
    });
    if (stopped(cancel)) return -1;
    // Count the union of old and proposed pixels per ROI. Even a move into a
    // neighbour's vacated pixel is disallowed: that neighbour could be vetoed.
    if (occupied.empty()) occupied.resize(size_t(im.h) * im.w);
    for (size_t i = 0; i < selected.size(); ++i) {
        const auto& p = selected[i];
        for (int k = 0; k < pixels; ++k) {
            if (p.mask[k] < maskThreshold && !(changes[i].proposed && changes[i].mask[k])) continue;
            const int y = p.y + offsetY(k), x = p.x + offsetX(k);
            if (unsigned(y) >= unsigned(im.h) || unsigned(x) >= unsigned(im.w)) continue;
            auto& coverage = occupied[size_t(y) * im.w + x];
            if (coverage < 2) ++coverage;
        }
    }
    int updated = 0;
    const size_t limit = std::min(selected.size(), size_t(o.maxRois));
    for (size_t i = 0; i < limit; ++i) {
        if (!changes[i].proposed) continue;
        const auto& p = selected[i];
        const auto& mask = changes[i].mask;
        bool conflict = false;
        for (int k = 0; k < pixels && !conflict; ++k) {
            if (mask[k] && p.mask[k] < maskThreshold)
                conflict = occupied[size_t(p.y + offsetY(k)) * im.w + (p.x + offsetX(k))] > 1;
        }
        if (!conflict && apply(i, mask)) ++updated;
    }
    return stopped(cancel) ? -1 : updated;
}

struct SomaImage {
    int h, w;
    const std::vector<float>& mean;
    const std::vector<float>& deviation;
    const std::vector<uint8_t>& missing;
};

int local(const Proposal& p, int y, int x) {
    return (y - p.y + radius) * side + (x - p.x + radius);
}

// A binary indicator would lock the boundary: its unit jump exceeds the
// maximum possible Wand displacement score. Give it a soft transition over
// about two pixels. Thresholding must exactly recover the input mask.
bool somaPatch(const RoiStat& r, const soma::Field& f, bool allowGrowth, Proposal& p) {
    const int n = int(r.ypix.size());
    if (n < (allowGrowth ? 16 : 30) || n > 315) return false;
    const auto center = soma::centroid(r);
    p.y = int(center[0] + .5);
    p.x = int(center[1] + .5);
    if (p.y < radius || p.x < radius || p.y >= f.h - radius || p.x >= f.w - radius) return false;
    int inner = 0, outer = pixels;
    for (int j = 0; j < n; ++j) {
        const int y = r.ypix[j], x = r.xpix[j];
        if (std::abs(y - p.y) > radius || std::abs(x - p.x) > radius) return false;
        const int k = local(p, y, x);
        p.mask[k] = 1;
        inner = std::max(inner, distance2(k));
    }
    if (!p.mask[middle] || p.mask[0] || !connected(p.mask, middle, n) || !connected(p.mask, 0, pixels - n))
        return false;
    for (int k = 0; k < pixels; ++k)
        if (!p.mask[k]) outer = std::min(outer, distance2(k));
    const double edge = inner < outer ? .5 * (std::sqrt(double(inner)) + std::sqrt(double(outer))) : std::sqrt(n / pi);
    for (int k = 0; k < pixels; ++k) {
        const double d = edge - std::sqrt(double(distance2(k)));
        const int value = int(std::lround(255 * std::clamp(.30 + .45 * d, 0., 1.)));
        p.mask[k] = uint8_t(p.mask[k] ? std::max(value, int(maskThreshold)) : std::min(value, maskThreshold - 1));
    }
    return true;
}

// Preserve retained weights and transfer weights on a contour substitution.
// A grown rim uses the old mask's mean weight, keeping uniform masks uniform.
bool updateSoma(RoiStat& r, const Proposal& p, const Mask& mask) {
    if (std::abs(r.med[0] - p.y) > radius || std::abs(r.med[1] - p.x) > radius ||
        !mask[local(p, r.med[0], r.med[1])]) return false;
    std::array<float, pixels> weight{};
    std::vector<int> removed;
    for (size_t i = 0; i < r.ypix.size(); ++i) {
        const int k = local(p, r.ypix[i], r.xpix[i]);
        weight[k] = r.lam[i];
        if (!mask[k]) removed.push_back(k);
    }
    const float addedWeight = float(std::accumulate(r.lam.begin(), r.lam.end(), 0.0) / r.lam.size());
    const size_t count = size_t(std::count(mask.begin(), mask.end(), uint8_t{1}));
    r.ypix.resize(count);
    r.xpix.resize(count);
    r.lam.resize(count);
    int i = 0;
    for (int k = 0; k < pixels; ++k) {
        if (!mask[k]) continue;
        if (p.mask[k] < maskThreshold && removed.empty()) {
            weight[k] = addedWeight;
        } else if (p.mask[k] < maskThreshold) {
            const auto dist = [&](int q) {
                const int y = offsetY(q) - offsetY(k), x = offsetX(q) - offsetX(k);
                return y * y + x * x;
            };
            const auto it = std::min_element(removed.begin(), removed.end(), [&](int a, int b) { return dist(a) < dist(b); });
            weight[k] = weight[*it];
            removed.erase(it);
        }
        r.ypix[i] = p.y + offsetY(k);
        r.xpix[i] = p.x + offsetX(k);
        r.lam[i++] = weight[k];
    }
    return true;
}
}  // namespace

namespace cnn {
int refine(const Image& im, std::vector<Proposal>& selected, const DetectOptions& o,
           ThreadPool& pool, Cancel cancel) {
    return refinePatches(im, selected, o, false, pool, cancel, {}, [&](size_t i, const Mask& mask) {
        auto& p = selected[i];
        for (int k = 0; k < pixels; ++k)
            if (bool(mask[k]) != (p.mask[k] >= maskThreshold)) p.mask[k] = mask[k] ? maskThreshold : 0;
        return true;
    });
}
}  // namespace cnn

namespace soma {
int refineWand(const SomaEvidence& e, const Field& f, const DetectOptions& o, std::vector<RoiStat>& rows,
               std::vector<uint8_t>& changed, ThreadPool& pool, Stop cancel) {
    changed.clear();
    if (stopped(cancel)) return -1;
    if (!o.somaWand || rows.empty() || e.deviation.empty()) return 0;
    const SomaImage im{f.h, f.w, e.meanImg, e.deviation, f.missing};
    std::vector<uint8_t> occupied(f.size());
    std::vector<Proposal> patches;
    std::vector<size_t> indices;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (stopped(cancel)) return -1;
        Proposal p;
        if (somaPatch(rows[i], f, o.somaWandGrow, p)) {
            patches.push_back(p);
            indices.push_back(i);
        } else {
            // A large, hollow or truncated neighbour still owns its pixels.
            for (size_t j = 0; j < rows[i].ypix.size(); ++j)
                occupied[f.id(rows[i].ypix[j], rows[i].xpix[j])] = 1;
        }
    }
    changed.resize(rows.size());
    return refinePatches(im, patches, o, o.somaWandGrow, pool, cancel, std::move(occupied), [&](size_t i, const Mask& mask) {
        if (!updateSoma(rows[indices[i]], patches[i], mask)) return false;
        changed[indices[i]] = 1;
        return true;
    });
}
}  // namespace soma
}  // namespace neo2p
