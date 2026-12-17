// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "soma_search.h"
#include "soma_internal.h"
#include "soma_pooled.h"
#include "soma_features.h"
#include "soma_motion.h"

namespace neo2p {
struct SomaSearch::Maps {
    DetectOptions options;
    SomaEvidence base;
    soma::Field field{};
    SomaPolarity mode = SomaPolarity::Bright;
    bool extended = false;
    std::vector<float> amplitude;
    std::vector<double> energy;
    std::vector<soma::Peak> maxPeaks, meanPeaks;
    std::vector<soma::Radial> radial;
};

bool SomaSearch::prepare(const std::vector<float>& movie, int nb, int ch, int cw, const DetectOptions& o, std::string& err,
                         const std::atomic<bool>* cancel) {
    maps_.reset();
    if (soma::stopped(cancel)) return err = "Canceled", false;
    if (o.area && o.area->size() != size_t(ch) * cw) return err = "neoSoma: invalid area", false;
    if (o.somaPolarity < SomaPolarity::Auto || o.somaPolarity > SomaPolarity::Both) return err = "neoSoma: invalid polarity", false;
    auto maps = std::make_shared<Maps>();
    maps->options = o;
    auto& e = maps->base;
    auto& f = maps->field;
    f = {ch, cw, o.diameter[0], o.diameter[1]};
    const double d = std::sqrt(f.dy * f.dx);
    maps->mode = o.somaPolarity == SomaPolarity::Auto ? SomaPolarity::Bright : o.somaPolarity;
    // Very short time series and unresolved targets can still use the original soma fits.
    maps->extended = nb >= 4 && f.dy >= 5 && f.dx >= 5 && f.dy <= .5 * ch && f.dx <= .5 * cw && !o.somaCovarianceSeeds;
    if (!makeSomaEvidence(movie, nb, ch, cw, o, maps->extended ? SomaPolarity::Bright : maps->mode, e, err, cancel)) return false;
    // The base projection encodes missing pixels with zero. Do not let the
    // supplementary filters interpret gaps in coverage as negative contrast.
    std::vector<float> filled;
    if (std::find(e.samples.begin(), e.samples.end(), 0) != e.samples.end()) {
        std::vector<float> valid;
        f.missing.resize(f.size());
        for (size_t p = 0; p < f.size(); ++p) {
            f.missing[p] = !e.samples[p];
            if (!f.missing[p]) valid.push_back(e.meanImg[p]);
        }
        const float background = float(soma::quantile(valid, .5));
        filled = e.meanImg;
        for (size_t p = 0; p < f.size(); ++p)
            if (f.missing[p]) filled[p] = background;
    }
    const auto& projection = filled.empty() ? e.meanImg : filled;
    auto& amplitude = maps->amplitude;
    amplitude.resize(f.size());
    soma::ThreadPool pool(o.threads);
    pool.run(ch, [&](int y) {
        const auto start = f.id(y, 0);
        for (size_t t = 0; t < movie.size() && !soma::stopped(cancel); t += f.size()) {
            for (size_t p = start; p < start + cw; ++p) {
                const float v = movie[t + p] - e.meanImg[p];
                if (core::finiteBits(v)) amplitude[p] = std::max(amplitude[p], v);
            }
        }
    });
    if (soma::stopped(cancel)) return err = "Canceled", false;
    if (maps->extended) {
        if (o.somaPolarity != SomaPolarity::Bright) {
            const auto anchored = soma::anchoredMean(projection);
            if (o.somaPolarity == SomaPolarity::Auto && soma::darkField(anchored, f, o, pool, cancel))
                maps->mode = SomaPolarity::Dark;
            if (soma::stopped(cancel)) return err = "Canceled", false;
            if (maps->mode != SomaPolarity::Bright) maps->radial = soma::darkCandidates(anchored, f, o, pool, cancel);
        }
        if (soma::stopped(cancel)) return err = "Canceled", false;
        if (maps->mode != SomaPolarity::Dark) {
            maps->energy = pooled::energy(movie, e, d, o.threads, cancel);
            if (soma::stopped(cancel)) return err = "Canceled", false;
            maps->maxPeaks = soma::ringPeaks(amplitude, f, o, false, pool, cancel);
            if (soma::stopped(cancel)) return err = "Canceled", false;
            maps->meanPeaks = soma::ringPeaks(projection, f, o, true, pool, cancel);
        }
    }
    if (soma::stopped(cancel)) return err = "Canceled", false;
    maps_ = std::move(maps);
    return true;
}

bool SomaSearch::detect(const std::vector<float>& movie, int y0, int x0, int h, int w, double threshold, DetectOutput& out,
                        std::string& err, const std::atomic<bool>* cancel, Output output) const {
    out = {};
    if (soma::stopped(cancel)) return err = "Canceled", false;
    if (!maps_) return err = "neoSoma: missing evidence", false;
    const auto& m = *maps_;
    auto o = m.options;
    o.somaThreshold = threshold;
    const auto& f = m.field;
    const auto& e = m.base;
    if (h < f.h || w < f.w || y0 < 0 || x0 < 0 || y0 > h - f.h || x0 > w - f.w || movie.size() != f.size() * e.bins ||
        (o.area && o.area->size() != f.size()))
        return err = "neoSoma: invalid movie or crop", false;
    if (!(o.somaThreshold > 0 && core::finiteBits(o.somaThreshold) && o.maxOverlap >= 0 && core::finiteBits(o.maxOverlap)))
        return err = "neoSoma: invalid threshold or overlap", false;
    DetectOutput pending;
    auto& rows = pending.stat;
    soma::ThreadPool pool(o.threads);
    std::vector<SomaDetectionSeed> seeds;
    size_t nativeCount = 0;
    if (!m.extended) {
        if (!detectSomaFromEvidence(movie, e, 0, 0, f.h, f.w, o, m.mode, pending, err, cancel)) return false;
    } else {
        if (m.mode != SomaPolarity::Dark) {
            const double d = std::sqrt(f.dy * f.dx);
            const auto budget = pooled::activityBudget(m.energy, e, d, o.somaThreshold / 3.5);
            SomaActivityPlan plan;
            plan.limit = budget.maxActivity;
            for (const auto& p : pooled::candidates(m.energy, e, d, budget.minimum))
                plan.points.push_back({p.y, p.x, float(p.value)});
            if (!detectSomaFromEvidence(movie, e, 0, 0, f.h, f.w, o, SomaPolarity::Bright, pending, err, cancel, &seeds, &plan))
                return false;
            if (seeds.size() != rows.size()) return err = "neoSoma: inconsistent seed count", false;
            nativeCount = rows.size();
            soma::refine(movie, e, f, o, seeds, rows, pool, cancel);
            if (soma::stopped(cancel)) return err = "Canceled", false;
            soma::addRings(movie, m.amplitude, f, o, m.maxPeaks, m.meanPeaks, rows, pool, cancel);
            if (soma::stopped(cancel)) return err = "Canceled", false;
            if (output == Output::Full)
                for (size_t j = nativeCount; j < rows.size(); ++j)
                    seeds.push_back({rows[j].med[0], rows[j].med[1], 0, SomaSource::Activity});
        } else {
            pending.meanImg = e.meanImg;
            pending.Vcorr = e.vcorr;
            pending.maxProj = e.pnr;
            pending.spatscalePix = int(std::lround(e.radiusY + e.radiusX));
        }
        if (soma::stopped(cancel)) return err = "Canceled", false;
        if (m.mode != SomaPolarity::Bright) soma::addDark(m.radial, f, o, rows, cancel);
        if (soma::stopped(cancel)) return err = "Canceled", false;
    }
    // Fit the final batch in crop coordinates. Every neighbour, including dark
    // cells and the supplemental rings, participates in the overlap check.
    std::vector<uint8_t> refined;
    pending.somaRefined = soma::refineWand(e, f, o, rows, refined, pool, cancel);
    if (pending.somaRefined < 0) return err = "Canceled", false;
    if (m.extended) {
        // Review only the final weighted masks, never threshold trials.
        if (output == Output::Full && !seeds.empty()) {
            seeds.resize(rows.size(), {0, 0, 0, SomaSource::Dark});
            std::vector<SomaMotionReview> scores;
            if (!scoreSomaMotion(movie, e.bins, f.h, f.w, 0, 0, std::sqrt(f.dy * f.dx), rows, seeds, scores, err, cancel))
                return false;
            for (size_t j = 0; j < rows.size(); ++j)
                rows[j].somaMotionR2 = scores[j].r2;
        }
        soma::expand(f, o, nativeCount, rows, cancel, refined);
        if (soma::stopped(cancel)) return err = "Canceled", false;
        pending.found = int(rows.size());
        pending.limitReached = pending.limitReached || (o.maxRois > 0 && pending.found >= o.maxRois);
    }
    if (m.extended || pending.somaRefined) {
        auto stats = o;
        if (!m.extended) {
            // The base detector already filtered these masks by size.
            stats.diameter[0] = 2 * e.radiusY;
            stats.diameter[1] = 2 * e.radiusX;
            stats.npixNormMin = 0;
            stats.npixNormMax = std::numeric_limits<double>::max();
        }
        stats.somaCrop = false;
        stats.maxOverlap = std::min(.5, o.maxOverlap);
        roiStats(rows, f.h, f.w, stats);
    }
    if (soma::stopped(cancel)) return err = "Canceled", false;
    pending.somaPolarityUsed = m.mode;
    pool.run(int(rows.size()), [&](int j) {
        if (soma::stopped(cancel)) return;
        auto& r = rows[j];
        if (output != Output::Masks) {
            const auto features = somaFeatures(r, movie, e.meanImg, m.amplitude, f.h, f.w, 0, 0, f.dy, f.dx, f.missing);
            r.somaScore = somaPrediction(features);
        }
        for (auto& y : r.ypix)
            y += y0;
        for (auto& x : r.xpix)
            x += x0;
        for (auto& p : r.somaOutlineExtra)
            p[0] += y0, p[1] += x0;
        r.med[0] += y0;
        r.med[1] += x0;
    });
    if (soma::stopped(cancel)) return err = "Canceled", false;
    out = std::move(pending);
    return true;
}

} // namespace neo2p
