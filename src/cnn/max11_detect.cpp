// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// neoSoma CNN Max 1.1ribo-beta: the magnification scan and the detection, after the reference's detect().
#include "cnn/max11.h"
#include "cnn/residual.h"
#include "cnn/residual_features.h"
#include "cnn/residual_match.h"
#include "finite_bits.h"
#include "motion_correct.h"
#include "s2p_shared.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace neo2p::cnn::max11 {
namespace {

using residual::checkCancel;

// Bytes of one pass besides the summary images' own: the padded network's layers on the host, and the binary16 maps
// kept for each orientation.
uint64_t passBytes(int h, int w, int nviews) {
    const uint64_t n = uint64_t((h + 3) / 4 * 4 + 2 * pad) * uint64_t((w + 3) / 4 * 4 + 2 * pad);
    return n * (uint64_t(channels) * 8 + 48 * 4 * 6 + 96 * 6 + 160 + uint64_t(nviews) * (4 + 2 * (16 + 48 + 24)));
}

std::string megabytes(uint64_t bytes) { return std::to_string((bytes + (1u << 20) - 1) >> 20) + " MiB"; }

struct Runner {
    const Model& model;
    const DetectOptions& options;
    ThreadPool& pool;
    Cancel cancel;
    std::unique_ptr<Network> net;
    std::string fallback;

    // Auto: the GPU when it works, else the CPU for the whole detection (the caller starts again).
    void select(bool forceCpu) {
        net.reset();
        if (!forceCpu && options.cnnDevice != CnnDevice::Cpu) {
            std::string reason;
            net = opencl(model, reason);
            if (!net) {
                if (options.cnnDevice == CnnDevice::Gpu) throw std::runtime_error("GPU requested: " + reason);
                fallback = reason;
            }
        }
        if (!net) net = cpu(model);
    }
};

void run(Runner& r, const Values& movie, int bins, int h, int w, int y0, int x0, int fullH, int fullW, DetectOutput& out) {
    const auto& options = r.options;
    auto& pool = r.pool;
    const size_t n = size_t(h) * w;
    out.cnn.model = CnnModel::Max11RiboBeta;
    out.cnn.backend = r.net->label();
    out.cnn.fallback = r.fallback;
    out.meanImg.resize(n);
    out.maxProj.resize(n);
    pool.run(h, [&](int y) {
        for (int x = 0; x < w; ++x) {
            const size_t p = size_t(y) * w + x;
            double sum = 0;
            float top = -std::numeric_limits<float>::infinity();
            for (int t = 0; t < bins; ++t) {
                const float v = movie[size_t(t) * n + p];
                sum += double(v);
                top = std::max(top, v);
            }
            out.meanImg[p] = float(sum / bins);
            out.maxProj[p] = top;
        }
    });

    // Every magnification that fits, with one orientation: the summed score of what it finds.
    std::vector<double> scales, sums;
    uint64_t need = 0;
    for (double s : magnifications) {
        if (double(std::min(h, w)) * s < minGridSide || double(h) * w * s * s > maxGridPixels) continue;
        const auto g = workingGrid(h, w, s);
        need = std::max(need, summaryBytes(bins, g[0], g[1], pool.size()) + passBytes(g[0], g[1], views));
        scales.push_back(s);
    }
    if (scales.empty()) throw std::runtime_error("the image fits no magnification (48 px to 1.6 megapixels after scaling)");
    // Refuse before allocating. (binningMemoryBudget is a quarter of the available memory.)
    if (const uint64_t available = 4 * binningMemoryBudget(); need > available)
        throw std::runtime_error("needs about " + megabytes(need) + " of memory besides the bins (" + megabytes(available) +
                                 " available). Use fewer bins (--nbins) or a smaller area.");
    Values maps;
    Pass pass;
    const auto scoreOf = [](const Pass& p) {
        Values score(p.heat.size());
        for (size_t k = 0; k < score.size(); ++k) score[k] = p.heat[k] * std::sqrt(std::max(p.quality[k], 1.e-3f));
        return score;
    };
    for (double s : scales) {
        checkCancel(r.cancel);
        const auto g = workingGrid(h, w, s);
        summaries(movie.data(), bins, h, w, g[0], g[1], maps, pool, r.cancel);
        max11::pass(*r.net, r.model, maps, g[0], g[1], h, w, 1, scanCut, pass, pool, r.cancel);
        const auto score = scoreOf(pass);
        std::vector<int> all(score.size());
        for (size_t k = 0; k < all.size(); ++k) all[k] = int(k);
        const auto kept = suppress(pass, score, all, h, w);
        float sum = 0;
        for (int k : kept) sum += score[k];
        sums.push_back(std::round(double(sum) * 10) / 10);
        out.cnn.scan.push_back({s, double(kept.size()), sums.back()});
    }
    const double scale = magnification(scales, sums);
    out.cnn.scale = scale;
    out.spatscalePix = int(referenceDiameter);
    out.Vcorr.assign(n, 0.f);
    if (!(scale > 0)) return;  // nothing at any magnification

    const auto g = workingGrid(h, w, scale);
    out.cnn.grid = g;
    summaries(movie.data(), bins, h, w, g[0], g[1], maps, pool, r.cancel);
    max11::pass(*r.net, r.model, maps, g[0], g[1], h, w, views, floorCut, pass, pool, r.cancel);
    if (options.cnnDiagnostics) {
        out.cnn.max11Diagnostics = std::make_shared<Diagnostics>();
        out.cnn.max11Diagnostics->maps = std::move(maps);
        out.cnn.max11Diagnostics->grid = g;
        out.cnn.max11Diagnostics->center = pass.core;
    } else Values{}.swap(maps);
    out.cnn.peaks = int(pass.heat.size());
    // The centre probability at each pixel of the image, for the result viewer.
    for (int y = 0; y < h; ++y) {
        const int gy = std::min(int((2ll * y + 1) * g[0] / (2ll * h)), g[0] - 1);
        for (int x = 0; x < w; ++x)
            out.Vcorr[size_t(y) * w + x] = pass.core[size_t(gy) * g[1] + std::min(int((2ll * x + 1) * g[1] / (2ll * w)), g[1] - 1)];
    }

    const auto score = scoreOf(pass);
    std::vector<int> candidates;
    for (size_t k = 0; k < score.size(); ++k)
        if (pass.heat[k] >= centerCut) candidates.push_back(int(k));
    const auto kept = suppress(pass, score, candidates, h, w);
    out.cnn.beforeNms = int(candidates.size());
    const double fy = double(h) / g[0], fx = double(w) / g[1];
    std::vector<uint8_t> occupied(n, 0);
    for (int k : kept) {
        const double cy = (pass.centre[k][0] + .5) * fy - .5, cx = (pass.centre[k][1] + .5) * fx - .5;
        const int py = std::clamp(int(std::floor(cy + .5)), 0, h - 1), px = std::clamp(int(std::floor(cx + .5)), 0, w - 1);
        if (!inDetectArea(options, py, px, h, w)) continue;
        RoiStat roi;
        double nearest = std::numeric_limits<double>::infinity();
        float sum = 0;
        for (size_t i = 0; i < pass.pixels[k].size(); ++i) {
            const int y = pass.pixels[k][i] / w, x = pass.pixels[k][i] % w;
            const double d = (y - cy) * (y - cy) + (x - cx) * (x - cx);
            if (d < nearest) nearest = d, roi.med[0] = y + y0, roi.med[1] = x + x0;
            roi.ypix.push_back(y + y0);
            roi.xpix.push_back(x + x0);
            roi.lam.push_back(pass.prob[k][i]);
            sum += pass.prob[k][i];
        }
        if (!inDetectArea(options, roi.med[0] - y0, roi.med[1] - x0, h, w)) continue;
        if (out.stat.size() == size_t(options.maxRois)) {
            out.limitReached = true;
            break;
        }
        for (float& v : roi.lam) v /= sum;
        roi.residualScore = score[k];
        roi.residualCenter = {cy + y0, cx + x0};
        out.stat.push_back(std::move(roi));
    }
    out.found = int(out.stat.size());
    if (out.stat.empty()) return;
    // As Max 1.0: the shared statistics without filtering the masks again, then the overlaps for the extraction.
    auto stats = options;
    stats.somaCrop = false;
    stats.maxOverlap = 1;
    stats.npixNormMin = 0;
    stats.npixNormMax = double(h) * w;
    roiStats(out.stat, fullH, fullW, stats);
    const auto pixel = [&](const RoiStat& s, size_t i) { return size_t(s.ypix[i] - y0) * w + s.xpix[i] - x0; };
    for (auto& s : out.stat)
        for (size_t i = 0; i < s.ypix.size(); ++i)
            if (occupied[pixel(s, i)] < 2) ++occupied[pixel(s, i)];
    for (auto& s : out.stat)
        for (size_t i = 0; i < s.ypix.size(); ++i) s.overlap[i] = occupied[pixel(s, i)] > 1;
}

}  // namespace

bool detect(Values& movie, int bins, int h, int w, int y0, int x0, int fullH, int fullW,
            const DetectOptions& options, DetectOutput& out, std::string& err, Cancel cancel) {
    try {
        checkCancel(cancel);
        if (bins < 32 || h < residual::minSide || w < residual::minSide)
            throw std::runtime_error("requires at least 32 one-second bins and a crop of at least 96 x 96 pixels");
        if (fullH < h || fullW < w || y0 < 0 || x0 < 0 || y0 > fullH - h || x0 > fullW - w ||
            int64_t(fullH) * fullW > std::numeric_limits<int>::max() ||
            size_t(h) * w * bins != movie.size() || (options.area && options.area->size() != size_t(h) * w))
            throw std::runtime_error("invalid image, crop or detection area");
        if (options.maxRois <= 0 || options.threads < 0) throw std::runtime_error("invalid ROI limit or thread count");
        if (options.cnnMatchDiameter)
            throw std::runtime_error("chooses its own magnification: turn Match CNN input to diameter off");
        for (float v : movie)
            if (!core::finiteBits(v)) throw std::runtime_error("nonfinite value in the bins");
        auto opt = options;
        if (!opt.max11Model && !residual::prepare(opt, err)) return false;
        ThreadPool pool(options.threads);
        Runner runner{*opt.max11Model, opt, pool, cancel, nullptr, {}};
        DetectOutput result;
        runner.select(false);
        try {
            run(runner, movie, bins, h, w, y0, x0, fullH, fullW, result);
        } catch (const std::runtime_error& e) {
            // Auto: a GPU that fails part-way gives the whole detection to the CPU.
            if (opt.cnnDevice != CnnDevice::Auto || runner.net->label() == "CPU" || stopped(cancel)) throw;
            runner.fallback = e.what();
            runner.select(true);
            result = DetectOutput{};
            run(runner, movie, bins, h, w, y0, x0, fullH, fullW, result);
        }
        result.cnn.sourceSha256 = opt.max11Model->sourceSha256;
        result.cnn.weightsSha256 = opt.max11Model->fileSha256;
        result.cnn.builtinWeights = opt.cnnWeights.empty();
        checkCancel(cancel);
        out = std::move(result);
        return true;
    } catch (const std::bad_alloc&) {
        err = std::string(name) + ": out of memory";
        return false;
    } catch (const std::exception& e) {
        err = stopped(cancel) ? "Canceled" : std::string(name) + ": " + e.what();
        return false;
    }
}

}  // namespace neo2p::cnn::max11
