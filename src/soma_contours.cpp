// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "soma_internal.h"

#include <numeric>

namespace neo2p::soma {
namespace {
// Return pixel correlations for the current mask followed by its one-pixel border.
// Only sample the local ROI, its annulus and the border, at most 128 time points.
std::vector<float> correlations(const std::vector<float>& movie, const Field& f, const RoiStat& roi,
                                const std::vector<size_t>& core, const std::vector<size_t>& border,
                                const std::vector<size_t>& ring) {
    const int bins = int(movie.size() / f.size()), step = (bins + 127) / 128, n = (bins + step - 1) / step;
    std::vector<double> bg(n), signal(n), weight(n);
    std::vector<int> count(n);
    std::vector<float> values(n);
    auto samples = [&](size_t p) {
        double s = 0;
        int k = 0;
        for (int t = 0; t < n; ++t) {
            values[t] = movie[size_t(t * step) * f.size() + p];
            if (core::finiteBits(values[t])) s += values[t], ++k;
        }
        const float mean = k ? float(s / k) : 0;
        for (float& v : values)
            v -= mean;
        return k;
    };
    for (size_t p : ring) {
        samples(p);
        for (int t = 0; t < n; ++t)
            if (core::finiteBits(values[t])) bg[t] += values[t], ++count[t];
    }
    for (size_t j = 0; j < core.size(); ++j) {
        samples(core[j]);
        for (int t = 0; t < n; ++t)
            if (core::finiteBits(values[t])) {
                signal[t] += double(values[t]) * roi.lam[j];
                weight[t] += roi.lam[j];
            }
    }
    for (int t = 0; t < n; ++t) {
        if (count[t]) bg[t] /= count[t];
        signal[t] -= bg[t] * weight[t];
    }
    const double center = std::accumulate(signal.begin(), signal.end(), 0.) / n;
    double ss = 0;
    for (double& a : signal) {
        a -= center;
        ss += a * a;
    }
    std::vector<float> result(core.size() + border.size());
    if (ss <= 1.e-16) return result;
    for (size_t j = 0; j < result.size(); ++j) {
        if (samples(j < core.size() ? core[j] : border[j - core.size()]) < 4) continue;
        double ab = 0, bb = 0;
        for (int t = 0; t < n; ++t)
            if (core::finiteBits(values[t])) {
                const double b = values[t] - bg[t];
                ab += signal[t] * b;
                bb += b * b;
            }
        if (bb > 0) result[j] = float(ab / std::sqrt(ss * bb));
    }
    return result;
}

// A four-connected flood from the box boundary leaves any closed lumen in the envelope.
struct Envelope {
    int y0, x0, h, w;
    std::vector<uint8_t> state;
    size_t local(int y, int x) const { return size_t(y - y0) * w + (x - x0); }
    Envelope(const RoiStat& r, const Field& f, int cy, int cx) {
        const int ry = int(std::ceil(f.dy)) + 2, rx = int(std::ceil(f.dx)) + 2;
        const auto yy = std::minmax_element(r.ypix.begin(), r.ypix.end()), xx = std::minmax_element(r.xpix.begin(), r.xpix.end());
        y0 = std::max(0, std::min(*yy.first, cy - ry));
        x0 = std::max(0, std::min(*xx.first, cx - rx));
        h = std::min(f.h, std::max(*yy.second, cy + ry) + 1) - y0;
        w = std::min(f.w, std::max(*xx.second, cx + rx) + 1) - x0;
        state.resize(size_t(h) * w);
        for (size_t j = 0; j < r.ypix.size(); ++j)
            state[local(r.ypix[j], r.xpix[j])] = 1;
    }
    size_t fill() {
        std::vector<size_t> queue;
        const auto push = [&](size_t i) {
            if (!state[i]) {
                state[i] = 2;
                queue.push_back(i);
            }
        };
        for (int y = 0; y < h; ++y) {
            push(size_t(y) * w);
            push(size_t(y + 1) * w - 1);
        }
        for (int x = 0; x < w; ++x) {
            push(x);
            push(size_t(h - 1) * w + x);
        }
        const Field box{h, w, 1, 1};
        for (size_t i = 0; i < queue.size(); ++i)
            box.neighbors(queue[i], push);
        return state.size() - queue.size();
    }
};
} // namespace

void refine(const std::vector<float>& movie, const SomaEvidence& e, const Field& f, const DetectOptions& o,
            const std::vector<SomaDetectionSeed>& seeds, std::vector<RoiStat>& rows, ThreadPool& pool, Stop cancel) {
    if (rows.empty()) return;
    std::vector<uint8_t> occupied(f.size());
    for (const auto& r : rows)
        for (auto p : pixels(r, f))
            occupied[p] = 1;
    auto used = occupied;
    auto smooth = gaussian(e.meanImg, f, .8, .8, pool, cancel, true);
    if (stopped(cancel)) return;
    if (std::find(e.samples.begin(), e.samples.end(), 0) != e.samples.end()) {
        std::vector<float> valid(f.size());
        for (size_t p = 0; p < f.size(); ++p)
            valid[p] = e.samples[p] > 0;
        const auto weight = gaussian(valid, f, .8, .8, pool, cancel, true);
        if (stopped(cancel)) return;
        for (size_t p = 0; p < f.size(); ++p)
            smooth[p] = weight[p] > .5f ? smooth[p] / weight[p] : std::numeric_limits<float>::quiet_NaN();
    }
    for (size_t i = 0; i < rows.size(); ++i) {
        if (stopped(cancel)) return;
        auto& roi = rows[i];
        if (roi.ypix.size() >= f.area() || seeds[i].source == SomaSource::Dark) continue;
        const int cy = seeds[i].y, cx = seeds[i].x;
        Envelope box(roi, f, cy, cx);
        if (box.fill() >= f.area()) continue;
        const bool hollow = box.state[box.local(cy, cx)] != 1;
        const auto core = pixels(roi, f);
        std::vector<size_t> border, ring;
        for (size_t p : core)
            f.neighbors(p, [&](size_t q) {
                const int y = int(q / f.w), x = int(q % f.w);
                const double d = f.radius2(y - cy, x - cx);
                if (d > sq(.65) || used[q] || !e.samples[q] || (hollow && d < sq(.225))) return;
                auto& state = box.state[box.local(y, x)];
                if (state == 2) {
                    state = 3;
                    border.push_back(q);
                }
            });
        if (border.empty()) continue;
        f.box(cy, cx, 1., [&](int y, int x, size_t p) {
            const double d = f.radius2(y - cy, x - cx);
            if (d >= sq(.625) && d <= 1 && !occupied[p] && e.samples[p]) ring.push_back(p);
        });
        if (ring.size() < 8) continue;
        std::vector<float> inside, level;
        double threshold = .25;
        if (seeds[i].source == SomaSource::Bright) {
            std::vector<float> temp;
            for (auto p : ring)
                temp.push_back(e.meanImg[p]);
            const double background = quantile(temp, .5);
            temp.clear();
            for (auto p : core)
                if (e.samples[p]) temp.push_back(e.meanImg[p]);
            if (temp.empty()) continue;
            const double contrast = quantile(temp, .70) - background;
            if (contrast <= 0) continue;
            for (auto p : core)
                if (core::finiteBits(smooth[p])) inside.push_back(float((smooth[p] - background) / contrast));
            for (auto p : border)
                level.push_back((e.meanImg[p] - background) >= .125 * contrast && core::finiteBits(smooth[p])
                                    ? float((smooth[p] - background) / contrast)
                                    : 0.f);
        } else {
            auto corr = correlations(movie, f, roi, core, border, ring);
            inside.assign(corr.begin(), corr.begin() + core.size());
            level.assign(corr.begin() + core.size(), corr.end());
            threshold = std::max(.20, .45 * quantile(inside, .5));
        }
        auto weights = roi.lam;
        const double median = quantile(weights, .5);
        const double factor = median / std::max(.01, inside.empty() ? 1. : quantile(inside, .5));
        std::vector<std::pair<size_t, float>> items;
        for (size_t j = 0; j < border.size(); ++j)
            if (level[j] >= threshold) items.emplace_back(border[j], float(std::clamp(level[j] * factor, .05 * median, median)));
        if (items.empty()) continue;
        for (size_t j = 0; j < core.size(); ++j)
            items.emplace_back(core[j], roi.lam[j]);
        std::sort(items.begin(), items.end());
        double sum = 0, y = 0, x = 0;
        for (auto& entry : items)
            sum += entry.second;
        if (!(sum > 0)) continue;
        for (auto& [p, v] : items) {
            v = float(v / sum);
            y += double(v) * (p / f.w);
            x += double(v) * (p % f.w);
        }
        if (!inDetectArea(o, int(y + .5), int(x + .5), f.h, f.w)) continue;
        roi.med[0] = int(y + .5);
        roi.med[1] = int(x + .5);
        roi.ypix.clear();
        roi.xpix.clear();
        roi.lam.clear();
        for (const auto& [p, v] : items) {
            used[p] = 1;
            roi.ypix.push_back(int(p / f.w));
            roi.xpix.push_back(int(p % f.w));
            roi.lam.push_back(v);
        }
    }
}

// A second pass gives undersized native ROIs an outline for display and geometric
// matching only. This growth is never added to the fluorescence or neuropil masks.
void expand(const Field& f, const DetectOptions& o, size_t nativeCount, std::vector<RoiStat>& rows, Stop cancel,
            const std::vector<uint8_t>& refined) {
    std::vector<uint8_t> used(f.size());
    for (const auto& r : rows)
        for (auto p : pixels(r, f))
            used[p] = 1;
    for (size_t i = 0; i < nativeCount; ++i) {
        if (stopped(cancel)) return;
        auto& r = rows[i];
        if ((!refined.empty() && refined[i]) || r.ypix.size() >= f.area(.8)) continue;
        const auto center = centroid(r);
        const double cy = center[0], cx = center[1];
        auto queue = pixels(r, f);
        for (size_t j = 0; j < queue.size(); ++j)
            f.neighbors(queue[j], [&](size_t p) {
                if (used[p] || !f.observed(p)) return;
                const int y = int(p / f.w), x = int(p % f.w);
                if (f.radius2(y - cy, x - cx) > .25 || !inDetectArea(o, y, x, f.h, f.w)) return;
                used[p] = 1;
                queue.push_back(p);
                r.somaOutlineExtra.push_back({y, x});
            });
        std::sort(r.somaOutlineExtra.begin(), r.somaOutlineExtra.end());
    }
}

} // namespace neo2p::soma
