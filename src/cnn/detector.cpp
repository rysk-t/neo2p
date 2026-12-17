// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "cnn/detector.h"
#include "cnn/gpu.h"
#include "cnn/select.h"
#include "cnn/refine.h"
#include "cnn/scale.h"
#include "soma_scales.h"
#include "finite_bits.h"
#include "motion_correct.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace neo2p::cnn {
namespace {

bool infer(const Image& image, const DetectOptions& o, ThreadPool& pool, Cancel cancel,
           Prediction& result, CnnRun& run, std::string& err) {
    if (o.cnnDevice != CnnDevice::Cpu) {
        std::string reason;
        auto device = gpu(reason);
        if (device && predict(image, o, *device, result, pool, cancel, reason)) {
            run.backend = device->name();
            return true;
        }
        if (stopped(cancel)) return err = "Canceled", false;
        if (o.cnnDevice == CnnDevice::Gpu)
            return err = "neoSoma CNN GPU requested: " + reason + ". Use auto or cpu to allow CPU inference.", false;
        // predict() only publishes completed output. Reuse the input maps and retry the entire field.
        run.fallback = reason;
    }
    auto device = cpu();
    run.backend = device->name();
    return predict(image, o, *device, result, pool, cancel, err);
}

}  // namespace

bool makeRoi(const Image& im, const Proposal& p, float score, const DetectOptions& o,
             int y0, int x0, RoiStat& roi) {
    int best = pixels, total = 0;
    for (int k = 0; k < pixels; ++k) {
        const int value = p.mask[k];
        if (value < maskThreshold) continue;
        const int dy = k / side - radius, dx = k % side - radius;
        const int y = p.y + dy, x = p.x + dx;
        if (unsigned(y) >= unsigned(im.h) || unsigned(x) >= unsigned(im.w) || im.missing[y * im.w + x])
            continue;
        const int distance = dy * dy + dx * dx;
        // As for other detectors, keep med on the mask, close to the predicted centre.
        if (distance < best && inDetectArea(o, y, x, im.h, im.w)) {
            best = distance;
            roi.med[0] = y0 + y;
            roi.med[1] = x0 + x;
        }
        roi.ypix.push_back(y0 + y);
        roi.xpix.push_back(x0 + x);
        roi.lam.push_back(float(value));
        total += value;
    }
    if (best == pixels) return false;
    for (auto& v : roi.lam) v /= float(total);
    roi.cnnScore = score;
    return true;
}

static bool detectGrid(const Image& im, const Image& grid, const DetectOptions& o, const DetectOptions& scaled,
                       int y0, int x0, int h, int w, ThreadPool& pool, DetectOutput& pending,
                       std::string& err, Cancel cancel) {
    Prediction prediction;
    if (!infer(grid, scaled, pool, cancel, prediction, pending.cnn, err)) return false;
    Selection choice;
    if (!select(grid, prediction, choice, pool, cancel, err, scaled.cnnExtraCandidates)) return false;
    pending.cnn.peaks = int(prediction.peaks.size());
    pending.cnn.counts = choice.counts;
    const bool primary = &grid == &im;
    if (primary) pending.Vcorr = std::move(prediction.heat);
    std::vector<Proposal> selected;
    if (o.cnnWand) selected.reserve(choice.picked.size());
    for (const auto& pick : choice.picked) {
        if (stopped(cancel)) return err = "Canceled", false;
        const auto& raw = prediction.peaks[pick.index];
        const auto peak = primary ? raw : toNative(raw, grid, im);
        if (!primary && (im.missing[peak.y * im.w + peak.x] || !inDetectArea(o, peak.y, peak.x, im.h, im.w))) continue;
        RoiStat roi;
        if (!makeRoi(im, peak, pick.score, o, y0, x0, roi)) continue;
        // Neighbours beyond the output limit still constrain boundary moves.
        if (o.cnnWand) selected.push_back(peak);
        // Supplemental peaks count against the shared limit only after deduplication.
        if (primary && int(pending.stat.size()) == o.maxRois) {
            pending.limitReached = true;
            if (o.cnnWand) continue;
            break;
        }
        pending.stat.push_back(std::move(roi));
    }
    if (o.cnnWand) {
        pending.cnn.refined = refine(im, selected, o, pool, cancel);
        if (pending.cnn.refined < 0) return err = "Canceled", false;
        if (pending.cnn.refined) {
            for (size_t i = 0; i < pending.stat.size(); ++i) {
                RoiStat roi;
                if (!makeRoi(im, selected[i], float(pending.stat[i].cnnScore), o, y0, x0, roi))
                    return err = "neoSoma CNN: invalid refined mask", false;
                pending.stat[i] = std::move(roi);
            }
        }
    }
    pending.found = int(pending.stat.size());
    // Keep the learned masks. The common size and overlap controls still apply.
    auto stats = o;
    stats.somaCrop = false;
    if (!pending.stat.empty()) roiStats(pending.stat, h, w, stats);
    if (stopped(cancel)) return err = "Canceled", false;
    return true;
}

bool detect(std::vector<float>& movie, int bins, int ch, int cw, int y0, int x0, int h, int w,
            const DetectOptions& o, DetectOutput& out, std::string& err, Cancel cancel) {
    if (stopped(cancel)) return err = "Canceled", false;
    if (ch <= 0 || cw <= 0 || h < ch || w < cw || y0 < 0 || x0 < 0 || y0 > h - ch || x0 > w - cw ||
        (o.area && o.area->size() != size_t(ch) * cw))
        return err = "neoSoma CNN: invalid image, crop or detection area", false;
    if (o.maxRois <= 0 || !core::finiteBits(o.diameter[0]) || !core::finiteBits(o.diameter[1]) ||
        o.diameter[0] <= 0 || o.diameter[1] <= 0 || o.diameter[0] > 200 || o.diameter[1] > 200)
        return err = "neoSoma CNN: invalid ROI limit or diameter", false;
    try {
        ThreadPool pool(o.threads);
        Image im;
        if (!project(movie, bins, ch, cw, im, pool, cancel, err)) return false;
        DetectOutput pending;
        if (!detectGrid(im, im, o, o, y0, x0, h, w, pool, pending, err, cancel)) return false;
        pending.spatscalePix = 12;
        if (o.somaMultiScale && !pending.limitReached) {
            soma::ScalePasses passes;
            // Looking for smaller somata requires a larger projected image, and vice versa.
            constexpr double factors[] = {1.18, .87};
            for (size_t k = 0; k < passes.size(); ++k) {
                Image grid;
                DetectOptions scaled;
                if (!resample(im, o, factors[k], grid, scaled, pool, cancel, err)) return false;
                if (!pending.cnn.fallback.empty()) scaled.cnnDevice = CnnDevice::Cpu;
                DetectOutput side;
                if (!detectGrid(im, grid, o, scaled, y0, x0, h, w, pool, side, err, cancel)) return false;
                pending.cnn.scaleBackends[k] = std::move(side.cnn.backend);
                if (!side.cnn.fallback.empty()) pending.cnn.fallback = std::move(side.cnn.fallback);
                passes[k] = std::move(side.stat);
            }
            if (!soma::appendScales(pending, passes, ch, cw, y0, x0, o, err, cancel)) return false;
        }
        pending.meanImg.assign(im.mean.begin(), im.mean.end());
        pending.maxProj = std::move(im.maximum);
        if (stopped(cancel)) return err = "Canceled", false;
        out = std::move(pending);
        return true;
    } catch (const std::exception& e) {
        return err = std::string("neoSoma CNN: ") + e.what(), false;
    }
}

}  // namespace neo2p::cnn
