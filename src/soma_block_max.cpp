// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only.
#include "soma_projection.h"
#include "soma_reservations.h"
#include "finite_bits.h"
#include <cmath>

namespace neo2p {
namespace {
using Fit = SomaProjectionCandidate;

std::vector<size_t> pixelIndices(const RoiStat& r, int w) {
    std::vector<size_t> pixels;
    pixels.reserve(r.ypix.size());
    for (size_t i = 0; i < r.ypix.size(); ++i) pixels.push_back(size_t(r.ypix[i]) * w + r.xpix[i]);
    return pixels;
}

// Fill holes by visiting exterior pixels from a one-pixel border with four-connectivity.
struct Silhouette {
    int y0, x0, h, w, cy, cx;
    std::vector<uint8_t> mask;
    explicit Silhouette(const RoiStat& r) : cy(r.med[0]), cx(r.med[1]) {
        const auto ys = std::minmax_element(r.ypix.begin(), r.ypix.end());
        const auto xs = std::minmax_element(r.xpix.begin(), r.xpix.end());
        y0 = *ys.first - 1;
        x0 = *xs.first - 1;
        h = *ys.second - y0 + 2;
        w = *xs.second - x0 + 2;
        mask.assign(size_t(h) * w, 1);
        for (size_t i = 0; i < r.ypix.size(); ++i) mask[size_t(r.ypix[i] - y0) * w + (r.xpix[i] - x0)] = 2;
        std::vector<size_t> queue{0};
        mask[0] = 0;
        auto visit = [&](size_t p) {
            if (mask[p] == 1) {
                mask[p] = 0;
                queue.push_back(p);
            }
        };
        for (size_t i = 0; i < queue.size(); ++i) {
            const size_t p = queue[i];
            if (p >= size_t(w)) visit(p - w);
            if (p + size_t(w) < mask.size()) visit(p + w);
            if (p % w) visit(p - 1);
            if (p % w != size_t(w - 1)) visit(p + 1);
        }
    }
    bool contains(int y, int x) const {
        y -= y0;
        x -= x0;
        return y >= 0 && y < h && x >= 0 && x < w && mask[size_t(y) * w + x] != 0;
    }
    bool encloses(const Fit& f, double ry, double rx) const {
        if (contains(f.y, f.x) || contains(f.roi.med[0], f.roi.med[1])) return true;
        const double dy = (cy - f.roi.med[0]) / ry, dx = (cx - f.roi.med[1]) / rx;
        if (dy * dy + dx * dx >= 1.) return false;
        size_t inside = 0;
        for (size_t i = 0; i < f.roi.ypix.size(); ++i) inside += contains(f.roi.ypix[i], f.roi.xpix[i]);
        return 2 * inside >= f.roi.ypix.size();
    }
};

size_t votes(const std::vector<Fit>& fits, const Fit& target, double dy, double dx) {
    size_t n = 0;
    for (const auto& f : fits) {
        const double y = (f.y - target.y) / dy, x = (f.x - target.x) / dx, d2 = y * y + x * x;
        n += (d2 > .25 && d2 <= 64.);
    }
    return n;
}

double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return (v[(v.size() - 1) / 2] + v[v.size() / 2]) * .5;
}

bool darkerThanRing(const std::vector<double>& mean, const std::vector<uint8_t>& ordinary, const std::vector<size_t>& mask,
                    const Fit& f, const SomaEvidence& e, std::vector<uint8_t>& marked) {
    std::vector<double> inside, outside;
    for (size_t p : mask) {
        marked[p] = 1;
        if (core::finiteBits(mean[p])) inside.push_back(mean[p]);
    }
    const int py = int(std::ceil(2 * e.radiusY)), px = int(std::ceil(2 * e.radiusX));
    for (int y = std::max(0, f.y - py); y <= std::min(e.height - 1, f.y + py); ++y)
        for (int x = std::max(0, f.x - px); x <= std::min(e.width - 1, f.x + px); ++x) {
            const double dy = (f.y - y) / e.radiusY, dx = (f.x - x) / e.radiusX, d2 = dy * dy + dx * dx;
            const size_t p = size_t(y) * e.width + x;
            if (d2 >= 1.25 * 1.25 && d2 <= 4 && !ordinary[p] && !marked[p] && core::finiteBits(mean[p]))
                outside.push_back(mean[p]);
        }
    for (size_t p : mask) marked[p] = 0;
    return !inside.empty() && !outside.empty() && median(inside) < median(outside);
}
} // namespace

bool findBlockMaxDarkSomas(const std::vector<float>& movie, const std::vector<float>& projection, const SomaEvidence& e,
                           const DetectOptions& o, const std::vector<RoiStat>& ordinaryRois,
                           const std::vector<SomaDetectionSeed>& seeds, std::vector<Fit>& dark, std::string& err,
                           const std::atomic<bool>* cancel) {
    dark.clear();
    const int h = e.height, w = e.width;
    const size_t pixels = size_t(h) * w;
    if (h < 1 || w < 1 || e.bins < 2 || pixels > movie.size() / size_t(e.bins) || movie.size() != pixels * e.bins ||
        e.samples.size() != pixels || projection.size() != pixels || ordinaryRois.size() != seeds.size() ||
        !(e.radiusY >= 2 && e.radiusY <= 100 && e.radiusX >= 2 && e.radiusX <= 100) ||
        !(o.diameter[0] > 0 && o.diameter[0] <= 200 && o.diameter[1] > 0 && o.diameter[1] <= 200) ||
        !(o.maxOverlap >= 0 && core::finiteBits(o.maxOverlap)))
        return err = "NeoSoma: invalid block-max projection, evidence or catalogs", false;
    auto canceled = [&] { return cancel && cancel->load(std::memory_order_relaxed); };
    if (canceled()) return err = "Canceled", false;
    const double limit = std::min(.5, o.maxOverlap);
    detail::SomaReservations reserved(h, w, e.radiusY, e.radiusX, limit);
    std::vector<Silhouette> bright;
    std::vector<uint8_t> ordinary(pixels), marked(pixels);
    for (size_t i = 0; i < seeds.size(); ++i) {
        const auto& r = ordinaryRois[i];
        const auto& s = seeds[i];
        if ((s.source != SomaSource::Bright && s.source != SomaSource::Activity) || s.y < 0 || s.y >= h || s.x < 0 ||
            s.x >= w || r.ypix.empty() || r.ypix.size() != r.xpix.size() || r.med[0] < 0 || r.med[0] >= h || r.med[1] < 0 ||
            r.med[1] >= w)
            return err = "NeoSoma: invalid bright/activity ROI", false;
        for (size_t j = 0; j < r.ypix.size(); ++j)
            if (r.ypix[j] < 0 || r.ypix[j] >= h || r.xpix[j] < 0 || r.xpix[j] >= w)
                return err = "NeoSoma: ROI outside block-max grid", false;
        const auto mask = pixelIndices(r, w);
        if (!reserved.accept(s.y, s.x, mask)) return err = "NeoSoma: incompatible bright/activity reservations", false;
        for (size_t p : mask) ordinary[p] = 1;
        if (s.source == SomaSource::Bright) bright.emplace_back(r);
    }
    std::vector<Fit> positive, negative;
    for (bool invert : {false, true}) {
        if (canceled()) return err = "Canceled", false;
        std::vector<Fit> fits;
        if (!fitSomaProjection(projection, e, o, invert, fits, err, cancel)) return false;
        detail::SomaReservations bySign(h, w, e.radiusY, e.radiusX, limit);
        auto& selected = invert ? negative : positive;
        for (auto& f : fits)
            if (bySign.accept(f.y, f.x, pixelIndices(f.roi, w))) selected.push_back(std::move(f));
    }
    // Use the full precision temporal mean for the strict comparison at tied intensities.
    std::vector<double> mean(pixels);
    for (int t = 0; t < e.bins; ++t) {
        if (canceled()) return err = "Canceled", false;
        const auto* frame = movie.data() + size_t(t) * pixels;
        for (size_t p = 0; p < pixels; ++p)
            if (core::finiteBits(frame[p])) mean[p] += frame[p];
    }
    for (size_t p = 0; p < pixels; ++p)
        mean[p] = e.samples[p] ? mean[p] / e.samples[p] : std::numeric_limits<double>::quiet_NaN();
    std::vector<Fit> accepted;
    // Keep centers intact for votes while moving accepted masks.
    for (auto& f : negative) {
        if (canceled()) return err = "Canceled", false;
        if (o.maxRois <= 0 || seeds.size() + accepted.size() >= size_t(o.maxRois)) break;
        if (reserved.blocked(f.y, f.x)) continue;
        const auto pos = votes(positive, f, o.diameter[0], o.diameter[1]),
                   neg = votes(negative, f, o.diameter[0], o.diameter[1]);
        if (neg < pos || (neg == pos && negative.size() <= positive.size())) continue;
        auto mask = pixelIndices(f.roi, w);
        if (!darkerThanRing(mean, ordinary, mask, f, e, marked)) continue;
        if (std::any_of(bright.begin(), bright.end(),
                        [&](const auto& b) { return b.encloses(f, o.diameter[0] / 2, o.diameter[1] / 2); }))
            continue;
        if (reserved.accept(f.y, f.x, mask)) accepted.push_back({f.y, f.x, f.score, std::move(f.roi)});
    }
    dark.swap(accepted);
    return true;
}
} // namespace neo2p
