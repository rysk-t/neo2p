// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "lccd.h"
#include "s2p_math.h"
#include "detect_prepared.h"
#include "s2p_opt.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <future>
#include <numeric>
#include <random>
#include <stdexcept>

namespace {
using namespace neo2p;
namespace fs = std::filesystem;

constexpr int h = 84, w = 84, nb = 96;
constexpr int centers[][2] = {{18, 19}, {19, 64}, {62, 21}};

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void filterEdges() {
    std::mt19937 rng(26371);
    for (size_t n : {0, 1, 7, 8, 9, 127, 128, 129, 130, 257, 1031}) {
        std::vector<float> values(n), squares(n);
        for (size_t i = 0; i < n; ++i) {
            values[i] = float(int(rng() % 793) - 400) / 13.f;
            squares[i] = values[i] * values[i];
        }
        require(neo2p::s2p::sumSquares(values) == neo2p::s2p::pairwiseSum(squares.data(), n),
                "Squared leaves preserve the first rounded square and the pairwise tree");
    }
    for (int height : {1, 9})
        for (int width : {1, 13})
            for (int win : {1, 2, 4, 11, 20}) {
                const size_t count = size_t(height) * width;
                std::vector<float> input(count), expected(count), output(count), vertical(count);
                std::vector<double> values(count), line(std::max(width, height)), filtered(line.size());
                for (size_t i = 0; i < count; ++i) values[i] = input[i] = float(int(i % 9) - 4) / 3.0f;
                for (int x = 0; x < width; ++x) {
                    for (int y = 0; y < height; ++y) line[y] = input[size_t(y) * width + x];
                    neo2p::s2p::uniformLine(line.data(), height, win, filtered.data());
                    for (int y = 0; y < height; ++y) vertical[size_t(y) * width + x] = float(filtered[y]);
                }
                for (int y = 0; y < height; ++y) {
                    std::copy_n(vertical.data() + size_t(y) * width, width, line.data());
                    neo2p::s2p::uniformLine(line.data(), width, win, filtered.data());
                    std::copy_n(filtered.begin(), width, expected.begin() + size_t(y) * width);
                }
                neo2p::s2p::uniformFilter2d(input.data(), output.data(), height, width, win);
                require(output == expected, "Fused filter and two-pass reference differ");
                auto maxima = neo2p::s2p::maximumFilter2d(values, height, width, win);
                for (int y = 0; y < height; ++y)
                    for (int x = 0; x < width; ++x) {
                        double best = -1e30;
                        for (int dy = -win/2; dy < win-win/2; ++dy)
                            for (int dx = -win/2; dx < win-win/2; ++dx)
                                if (y+dy >= 0 && y+dy < height && x+dx >= 0 && x+dx < width)
                                    best = std::max(best, values[size_t(y+dy) * width + x+dx]);
                        require(maxima[size_t(y)*width+x] == best, "Maximum differs at truncated window");
                    }
            }
}

std::vector<float> movie() {
    std::mt19937 noise(1567);
    std::vector<float> bins(size_t(nb) * h * w);
    for (int t = 0; t < nb; ++t)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                float value = 100.f + float(noise() % 2048) / 512.f;
                for (int i = 0; i < 3; ++i) {
                    if (i == 2 ? (t != 56 && t != 57) : (t % 6 != i + 1 && t % 6 != i + 2)) continue;
                    const int dy = y - centers[i][0], dx = x - centers[i][1], r2 = dy * dy + dx * dx;
                    if (r2 <= 36) value += float(42 * std::exp(-r2 / 18.0));
                }
                if (t % 6 == 4 && x >= 38 && x <= 74 && y >= 65 && y <= 67) value += 24;
                bins[(size_t(t) * h + y) * w + x] = value;
            }
    return bins;
}

void silentAndMissing() {
    constexpr int h = 19, w = 17, nb = 8;
    std::vector<float> movie(size_t(nb) * h * w, 3.f);
    DetectOptions o;
    o.threads = 2;
    DetectOutput out;
    std::string err;
    auto silent = movie;
    require(detect(silent, nb, h, w, 0, 0, h, w, o, out, err), "Prepare an odd flat movie");
    require(out.scaleVotes[0] == 50 && out.spatscalePix == 6 && out.Vmax.empty() && out.stat.empty(),
            "Flat peaks vote for the first scale and leave no active bins");
    movie[1] = std::numeric_limits<float>::quiet_NaN();
    movie[h*w+1] = std::numeric_limits<float>::infinity();
    require(!detect(movie, nb, h, w, 0, 0, h, w, o, out, err) && out.stat.empty(), "Reject non-finite sparse input");
    LccdBlocks blocks;
    require(makeLccdBlocks(movie, nb, h, w, 2, blocks, err) && blocks.meanImg[1] == 3.f,
            "Only finite samples contribute to the LCCD mean");
    require(detectLccdFromBlocks(blocks, 0, 0, h, w, o, out, err) && out.stat.empty(), "Zero MAD with no local response");
    LccdBlocks spot;
    spot.height = spot.width = 65;
    spot.maps.assign(1, std::vector<float>(65*65));
    for (int y = 29; y <= 35; ++y)
        for (int x = 29; x <= 35; ++x) spot.maps[0][size_t(y)*65+x] = 1.f;
    require(detectLccdFromBlocks(spot, 0, 0, 65, 65, o, out, err) &&
            out.stat.size() == 1 && out.stat[0].med[0] == 32 && out.stat[0].med[1] == 32,
            "A localized response survives the zero-MAD background");
    std::atomic<bool> cancel{true};
    out.found = 99;
    require(!detectWithMethod(movie, nb, h, w, 0, 0, h, w, o, out, err, &cancel) && out.found == 0,
            "Cancellation clears the previous output");
}

void residualThresholds() {
    constexpr int h = 19, w = 17, bins = 4;
    const size_t pixels = size_t(h) * w, peak = 5*w+5, other = 14*w+12;
    std::vector<float> baseline(bins*pixels, 0.f);
    DetectOptions o;
    o.threads = 2;
    o.spatialScale = 1;
    o.somaCrop = false;
    o.maxOverlap = 1;
    std::string err;
    neo2p::core::motion::ThreadPool pool(2);
    PreparedDetection prepared;
    require(prepareDetection(baseline, bins, h, w, o, prepared, pool, err), "Prepare controlled residual maps");
    std::fill(prepared.sd.begin(), prepared.sd.end(), 1.f);
    auto extract = [&](float value, bool connected, int count, bool active,
                       std::array<std::vector<float>, 5>& residual) {
        residual = prepared.movu;
        residual[0][peak] = value;
        residual[0][other] = value;
        auto movie = baseline;
        if (active)
            for (int t = 0; t < bins; ++t) {
                float* frame = movie.data() + size_t(t)*pixels;
                frame[peak] = 15.f;
                frame[peak+w+1] = 12.f;
                frame[other] = 21.f;
            }
        auto out = prepared.images;
        o.maxRois = count;
        o.connected = connected;
        require(extractPrepared(movie, residual, prepared, bins, h, w, 0, 0, h, w, o, out, pool),
                "Extract from independent residual copy");
        return out;
    };
    std::array<std::vector<float>, 5> residual;
    for (float value : {std::nextafter(5.f, 0.f), 5.f})
        require(extract(value, false, 2, true, residual).found == 0, "Energy requires a strict threshold crossing");
    const float above = std::nextafter(5.f, 6.f);
    require(extract(above, false, 1, false, residual).Vmax.empty(), "Discard a peak when no bin is active");
    const auto first = extract(above, false, 1, true, residual);
    require(first.found == 1 && first.Vmax[0] == above && first.stat[0].lam.size() == 2 &&
            first.stat[0].med[0] == 5 && first.stat[0].med[1] == 5, "Select the first tied row and column");
    double nextEnergy = 0;
    size_t nextPixel = 0;
    for (size_t p = 0; p < pixels; ++p) {
        double sum = 0;
        for (int t = 0; t < bins; ++t) {
            const float v = residual[0][size_t(t)*pixels+p];
            if (v > 5.f) sum += double(v)*v;
        }
        if (sum > nextEnergy) nextEnergy = sum, nextPixel = p;
    }
    const auto both = extract(above, false, 2, true, residual);
    require(both.found == 2 && both.ihop[1] == 0 && both.Vmax[1] == float(std::sqrt(nextEnergy)) &&
            nextPixel == other, "Next incremental peak agrees with full residual energy recomputation");
    const auto connected = extract(above, true, 1, true, residual);
    require(connected.stat.size() == 1 && connected.stat[0].ypix == std::vector<int>{5} &&
            connected.stat[0].xpix == std::vector<int>{5}, "Retain only the maximum-weight four-connected component");
}

void splitBoundary() {
    constexpr int h = 17, w = 17, bins = 16;
    constexpr size_t pixels = h*w, peak = 8*w+8;
    DetectOptions o;
    o.maxRois = 1;
    o.somaCrop = false;
    o.maxOverlap = 1;
    o.spatialScale = 1;
    o.thresholdScaling = .1;
    std::string err;
    neo2p::core::motion::ThreadPool pool(1);
    PreparedDetection prepared;
    std::vector<float> blank(bins*pixels);
    require(prepareDetection(blank, bins, h, w, o, prepared, pool, err), "Prepare alternating active pixels");
    bool below = false, equal = false, above = false;
    // Vary one pixel's amplitude by one float ULP to cover the computed split statistic.
    for (float f = .35639f; f < .35640f && !(below && equal && above); f = std::nextafter(f, 1.f)) {
        auto movie = blank;
        auto scales = prepared.movu;
        scales[0][peak] = 10.f;
        for (int t = 0; t < bins; ++t) {
            movie[size_t(t)*pixels+peak] = t % 2 ? 0.f : 100.f;
            movie[size_t(t)*pixels+peak+1] = t % 2 ? 100.f*f : 0.f;
        }
        auto out = prepared.images;
        require(extractPrepared(movie, scales, prepared, bins, h, w, 0, 0, h, w, o, out, pool) &&
                out.Vsplit.size() == 1 && out.stat.size() == 1, "Measure the split statistic");
        const float ratio = out.Vsplit[0];
        require(out.stat[0].lam.size() == (ratio > 1.25f ? 1u : 2u), "Split only above 1.25");
        below |= ratio == std::nextafter(1.25f, 0.f);
        equal |= ratio == 1.25f;
        above |= ratio == std::nextafter(1.25f, 2.f);
    }
    require(below && equal && above, "Exercise both adjacent float values and the exact split boundary");
}

void detection(const std::vector<float>& bins) {
    constexpr int y0 = 7, x0 = 11, fullH = h + 17, fullW = w + 24;
    DetectOptions opts;
    opts.method = DetectMethod::Lccd;
    opts.threads = 2;
    std::string err;
    DetectOutput out;
    if (!detectLccd(bins, nb, h, w, y0, x0, fullH, fullW, opts, out, err)) throw std::runtime_error(err);
    std::printf("  LCCD found %d candidates, kept %zu\n", out.found, out.stat.size());
    for (const auto& roi : out.stat)
        std::printf("  centre (%d, %d), %d pixels\n", roi.med[0] - y0, roi.med[1] - x0, roi.npix);
    require(out.stat.size() == 3 && out.spatscalePix == 12, "Detect three somas and reject the streak");
    for (const auto& center : centers)
        require(std::count_if(out.stat.begin(), out.stat.end(), [&](const RoiStat& r) {
                    return std::abs(r.med[0] - y0 - center[0]) <= 2 && std::abs(r.med[1] - x0 - center[1]) <= 2;
                }) == 1, "Each soma has one full-image mask, including the one-block soma");
    for (const auto* pixels : {&out.Vcorr, &out.meanImg, &out.maxProj})
        require(pixels->size() == size_t(h) * w && std::all_of(pixels->begin(), pixels->end(), [](float v) { return std::isfinite(v); }),
                "Finite cropped images");
    require(out.Vcorr[size_t(centers[0][0]) * w + centers[0][1]] > 0.5f, "Synchronous soma has local correlation");
    for (const auto& r : out.stat) {
        require(r.npix == int(r.xpix.size()) && r.overlap.size() == r.xpix.size() && r.somaCrop.size() == r.xpix.size(),
                "Suite2p pixel fields are aligned");
        require(std::isfinite(r.compact) && r.npixNorm > 0 && std::isfinite(r.npixNorm), "Finite Suite2p statistics");
        require(std::abs(std::accumulate(r.lam.begin(), r.lam.end(), 0.0) - 1.0) < 1e-5, "Normalized weights");
    }
}

RoiStat rectangle(int left, int right) {
    RoiStat roi;
    for (int y = 9; y < 12; ++y)
        for (int x = left; x <= right; ++x) {
            roi.ypix.push_back(y);
            roi.xpix.push_back(x);
        }
    roi.lam.assign(roi.xpix.size(), 1.f / roi.xpix.size());
    roi.med[0] = 10;
    roi.med[1] = (left + right) / 2;
    return roi;
}

void merge() {
    DetectOptions opts;
    opts.method = DetectMethod::Hybrid;
    opts.lccdRadius = 4.5;
    opts.somaCrop = false;
    opts.maxOverlap = 1;
    opts.maxRois = 2;
    DetectOutput suite, lccd;
    suite.stat = {rectangle(9, 15)};
    suite.Vcorr = {0.75f};
    suite.spatscalePix = 6;
    suite.found = 1;
    lccd.stat = {rectangle(9, 15), rectangle(12, 39), rectangle(15, 23), rectangle(35, 41)};
    lccd.Vcorr = {0.11f};
    roiStats(suite.stat, h, w, opts);
    roiStats(lccd.stat, h, w, opts);
    const auto original = suite.stat[0];
    mergeHybridDetections(suite, lccd, h, w, opts);
    require(suite.stat.size() == 2 && suite.found == 2 && suite.stat[1].med[1] == 19 && suite.limitReached,
            "Suppress by centre or overlap and enforce the cap");
    require(suite.Vcorr[0] == 0.75f && suite.spatscalePix == 6 &&
            suite.stat[0].xpix == original.xpix && suite.stat[0].lam == original.lam && suite.stat[0].somaCrop == original.somaCrop,
            "Preserve Suite2p images, scale and masks");
    for (const auto& r : suite.stat) {
        for (size_t i = 0; i < r.xpix.size(); ++i) require(bool(r.overlap[i]) == (r.xpix[i] == 15), "Update overlap on both masks");
        require(std::abs(r.npixNorm - r.npixSoma / 24.f) < 1e-6f, "Normalize by the merged median");
    }
    DetectOutput empty;
    empty.limitReached=true;  // Suite2p hit cap, then roiStats removed its masks
    lccd.stat.resize(2);
    mergeHybridDetections(empty, lccd, h, w, opts);
    require(empty.Vcorr == lccd.Vcorr && empty.stat.size() == 2 && empty.limitReached, "Fall back to LCCD when Suite2p is empty");
}

void mergeFilters() {
    DetectOptions opts;
    opts.method = DetectMethod::Hybrid;
    opts.lccdRadius = 4.5;
    opts.somaCrop = false;
    opts.maxOverlap = 1;
    DetectOutput suite, lccd;
    auto& existing = suite.stat;
    existing = {rectangle(9, 15), rectangle(22, 28)};
    lccd.stat = {rectangle(14, 23), rectangle(35, 35), rectangle(40, 53), rectangle(58, 64)};
    roiStats(existing, h, w, opts);
    roiStats(lccd.stat, h, w, opts);
    opts.maxOverlap = 0.30;
    opts.npixNormMin = 0.8;
    opts.npixNormMax = 1.25;
    mergeHybridDetections(suite, lccd, h, w, opts);
    require(existing.size() == 3 && existing[2].xpix.front() == 58,
            "Reject sizes outside the Suite2p range and overlaps across multiple masks");

    suite = {};
    existing = {rectangle(9, 15)};
    lccd.stat = {rectangle(22, 28), rectangle(14, 23)};
    opts.maxOverlap = 1;
    opts.npixNormMin = 0;
    opts.npixNormMax = 100;
    roiStats(existing, h, w, opts);
    roiStats(lccd.stat, h, w, opts);
    opts.maxOverlap = 0.30;
    mergeHybridDetections(suite, lccd, h, w, opts);
    require(existing.size() == 2 && existing[1].xpix.front() == 22, "New masks immediately count toward aggregate overlap");
}

void indexedDuplicates() {
    DetectOptions o;
    o.somaCrop = false;
    o.maxOverlap = 1;
    DetectOutput suite, extra;
    suite.stat = {rectangle(20, 20), rectangle(120, 130)};
    auto disjoint = rectangle(18, 22);
    for (size_t i = disjoint.xpix.size(); i-- > 0;)
        if (disjoint.xpix[i] == 20) {
            disjoint.xpix.erase(disjoint.xpix.begin()+i);
            disjoint.ypix.erase(disjoint.ypix.begin()+i);
            disjoint.lam.erase(disjoint.lam.begin()+i);
        }
    extra.stat = {disjoint, rectangle(70, 130), rectangle(150, 153)};
    roiStats(suite.stat, 32, 170, o);
    roiStats(extra.stat, 32, 170, o);
    mergeHybridDetections(suite, extra, 32, 170, o);
    require(suite.stat.size() == 3 && suite.stat.back().xpix.front() == 150,
            "Union of centroid and intersecting-box cells rejects both kinds of duplicate");
}

void checkHybridScores(const std::vector<float>& bins, const ::s2p::OptimizeOptions& base, const ::s2p::OptimizeResult& result,
                       const std::atomic<bool>& cancel) {
    auto opts = base.detect;
    auto movie = bins;
    opts.threads = base.threads;
    opts.spatialScale = result.spatialScale;
    opts.thresholdScaling = result.thresholdScaling;
    if (result.denoise) ::s2p::pcaDenoise(movie, nb, h, w, base.denoiseBlock, base.threads);
    DetectOutput suite;
    LccdBlocks blocks;
    std::string err;
    if (!detect(movie, nb, h, w, 0, 0, h, w, opts, suite, err) ||
        !makeLccdBlocks(bins, nb, h, w, base.threads, blocks, err)) throw std::runtime_error(err);
    require(!suite.stat.empty(), "Hybrid fixture has Suite2p masks");
    const auto& winner = result.trials[size_t(result.lccdBestIndex)];
    double estimate = std::max(1.0, result.trials[size_t(result.bestIndex)].tpHat);
    for (const auto& trial : result.trials)
        if (trial.lccdRadius > 0) estimate = std::max(estimate, trial.tpHat);
    bool differsFromLccd = false;
    for (const auto& trial : result.trials) {
        if (trial.lccdRadius <= 0) continue;
        opts.lccdRadius = trial.lccdRadius;
        opts.lccdThreshold = trial.lccdThreshold;
        DetectOutput lccd;
        if (!detectLccdFromBlocks(blocks, 0, 0, h, w, opts, lccd, err)) throw std::runtime_error(err);
        auto merged = suite;
        ::s2p::OptimizeTrial scored;
        const auto lccdCount = lccd.stat.size();
        mergeHybridDetections(merged, std::move(lccd), h, w, opts);
        differsFromLccd |= lccdCount != merged.stat.size();
        ::s2p::scoreBinnedDetection(bins, nb, h, w, merged, 1, 1, base, nullptr, scored, cancel);
        require(trial.rois == scored.rois && trial.goodRois == scored.goodRois && trial.spatscalePix == scored.spatscalePix &&
                std::abs(trial.tpHat - scored.tpHat) < 1e-8, "Each Hybrid trial scores the merged masks from the original bins");
        require(std::abs(trial.score - 2 * trial.tpHat / (trial.rois + estimate)) < 1e-12 && winner.score >= trial.score,
                "Hybrid contenders use one G estimate including the Suite2p winner");
    }
    require(differsFromLccd, "Fixture distinguishes merged masks from LCCD masks");
}

void optimize(const std::vector<float>& bins) {
    ::s2p::OptimizeOptions base;
    base.threads = 2;
    base.detect.maxRois = 80;
    base.detect.diameter[0] = 10;
    base.detect.diameter[1] = 14;
    std::atomic<bool> cancel{false};
    std::string err;
    for (const auto method : {DetectMethod::Lccd, DetectMethod::Hybrid}) {
        base.detect.method = method;
        ::s2p::OptimizeResult out;
        if (!::s2p::optimizeDetectBinned(bins, nb, h, w, 1, 1, base, out, err, cancel)) throw std::runtime_error(err);
        require(out.applied && out.lccdBestIndex >= 0 && out.lccdRadius > 0 && out.lccdThreshold > 0,
                "Report the LCCD winner");
        const int lccdTrials = int(std::count_if(out.trials.begin(), out.trials.end(), [](const auto& t) { return t.lccdRadius > 0; }));
        require(lccdTrials >= 13 && lccdTrials <= 15 && out.trials[size_t(out.lccdBestIndex)].rois >= 2,
                "Search both rounds and find somas");
        auto opts = base.detect;
        bool denoise = true;
        ::s2p::applyOptimizeResult(out, opts, denoise);
        require(opts.lccdRadius == out.lccdRadius && opts.lccdThreshold == out.lccdThreshold &&
                opts.diameter[0] == base.detect.diameter[0] && opts.diameter[1] == base.detect.diameter[1],
                "Apply the LCCD winner while preserving both diameters");
        const auto report = ::s2p::optimizeReport(out);
        if (method == DetectMethod::Hybrid) {
            require(out.bestIndex != out.lccdBestIndex && report.find("Suite2p: Tested") != std::string::npos &&
                    report.find("Hybrid radius") != std::string::npos, "Report the Suite2p and merged Hybrid trials");
            checkHybridScores(bins, base, out, cancel);
        } else {
            require(report.find("LCCD radius") != std::string::npos && denoise && !out.denoise,
                    "LCCD preserves the stored Suite2p denoise preference");
        }
        cancel = true;
        require(!::s2p::optimizeDetectBinned(bins, nb, h, w, 1, 1, base, out, err, cancel) && err == "Canceled" &&
                out.trials.empty(), "Pre-cancellation exits before trials");
        cancel = false;
    }
    ::s2p::Progress progress;
    ::s2p::OptimizeResult interrupted;
    auto search = std::async(std::launch::async, [&] {
        return ::s2p::optimizeDetectBinned(bins, nb, h, w, 1, 1, base, interrupted, err, cancel, &progress);
    });
    bool reachedHybrid = false;
    while (search.wait_for(std::chrono::milliseconds(1)) != std::future_status::ready) {
        if (progress.stage().find("Auto-optimize Hybrid") == 0) {
            reachedHybrid = true;
            cancel = true;
            break;
        }
    }
    require(!search.get() && reachedHybrid && err == "Canceled" && !interrupted.applied && interrupted.trials.empty(),
            "Cancel during the combined search without applying partial settings");
}

void detectorCaps(const std::vector<float>& bins) {
    DetectOptions opts;opts.threads=2;opts.maxRois=1;
    for(auto method:{DetectMethod::Suite2p,DetectMethod::Lccd,DetectMethod::Hybrid}){
        opts.method=method;opts.thresholdScaling=method==DetectMethod::Hybrid?100:1;
        std::vector<float> work=bins;DetectOutput d;std::string err;
        require(detectWithMethod(work,nb,h,w,0,0,h,w,opts,d,err)&&d.found>=1&&d.limitReached,
            "Detection cap propagated for each detector (Hybrid LCCD-only case)");
    }
}
void explicitSuite2p(const std::vector<float>& bins) {
    auto old = bins, current = bins;
    DetectOptions opts;
    require(opts.method == DetectMethod::NeoSoma && opts.lccdThreshold == 3.5 && opts.lccdRadius == 0, "Detector defaults");
    opts.method = DetectMethod::Suite2p;
    opts.threads = 2;
    std::string err;
    DetectOutput a, b;
    if (!detect(old, nb, h, w, 0, 0, h, w, opts, a, err) ||
        !detectWithMethod(current, nb, h, w, 0, 0, h, w, opts, b, err)) throw std::runtime_error(err);
    require(old == current && !a.stat.empty() && a.stat.size() == b.stat.size() && a.found == b.found &&
            a.Vmax == b.Vmax && a.Vsplit == b.Vsplit && a.ihop == b.ihop && a.meanImg == b.meanImg &&
            a.maxProj == b.maxProj && a.Vcorr == b.Vcorr && a.spatscalePix == b.spatscalePix, "Exact legacy detector output");
    for (size_t i = 0; i < a.stat.size(); ++i) {
        const auto& r = a.stat[i];
        const auto& s = b.stat[i];
        require(r.xpix == s.xpix && r.ypix == s.ypix && r.lam == s.lam && r.overlap == s.overlap &&
                r.npixNorm == s.npixNorm && r.compact == s.compact && r.somaCrop == s.somaCrop, "Exact legacy ROI fields");
    }
}

void denoiseMetadata(const std::vector<float>& bins, const fs::path& dir) {
    ::s2p::Source source;
    source.W = w;
    source.H = h;
    source.T = nb;
    source.fs = 1;
    source.planes.resize(1);
    source.files = {"recording.nd2"};
    source.framesPerFile = {nb};
    source.frame = [&](int t, const std::vector<int>& which, const std::vector<float*>& buffers) {
        if (t < 0 || t >= nb || which.size() != 1 || which[0] != 0 || buffers.size() != 1) return false;
        std::copy_n(bins.data() + size_t(t) * h * w, h * w, buffers[0]);
        return true;
    };
    ::s2p::RunOptions opts;
    opts.denoise = true;
    opts.detect.method = DetectMethod::Lccd;
    opts.detect.lccdRadius = 6.5;
    opts.threads = 2;
    const auto current = dir / "plane0";
    fs::create_directories(current / "junk");
    for (const char* name : {"data.bin", "binned.npy", "ops.json", "junk/stat.json"})
        std::ofstream(current / name) << name;
    opts.requireSafeOutput = true;
    std::vector<::s2p::PlaneResult> planes;
    std::string report, err;
    std::atomic<bool> cancel{false};
    if (!::s2p::run(source, opts, dir, planes, report, err, cancel)) throw std::runtime_error(err);
    auto readJson = [](const fs::path& p) {
        std::ifstream f(p);
        return nlohmann::json::parse(f);
    };
    const auto ops = readJson(current / "ops.json");
    require(!ops.contains("filelist") && !ops.contains("frames_per_file"), "Single-recording ops omits filelist");
    require(ops.at("denoise") == false && ops.at("detect").at("lccd_radius") == 6.5 &&
            ops.at("detect").at("diameter") == nlohmann::json::array({12, 12}), "LCCD records effective noise and radius settings");
    require(!fs::exists(current / "data.bin") && !fs::exists(current / "binned.npy"), "Disabled movie outputs stay absent from the new plane");
    require(fs::exists(current / "junk/stat.json"), "The new plane retains the earlier curation's junk");
    opts.detect.lccdRadius = 4.25;
    if (!::s2p::run(source, opts, dir, planes, report, err, cancel)) throw std::runtime_error(err);
    const auto latestOps = readJson(current / "ops.json");
    std::vector<double> radii;
    for (const auto& run : fs::directory_iterator(dir / "detection_history")) {
        const auto history = readJson(run.path() / "run.json");
        const auto& plane = history.at("planes").at(0);
        const auto& saved = plane.at("ops");
        const double radius = saved.at("detect").at("lccd_radius");
        radii.push_back(radius);
        require(history.at("schema_version") == 1 && history.at("mode") == "run" &&
                history.at("recordings") == source.files && history.at("frames_per_recording") == source.framesPerFile &&
                plane.at("detector") == "lccd" && plane.at("plane") == 0 &&
                saved == (radius == 6.5 ? ops : latestOps), "History records the inputs and exact completed plane settings");
    }
    std::sort(radii.begin(), radii.end());
    require(radii == std::vector<double>{4.25, 6.5}, "A second run keeps both settings snapshots");
}

void splineGridMatchesWeights() {
    auto referenceSplineGrid = [](const std::vector<double>& z, const std::vector<double>& ky, const std::vector<double>& kx,
                                  const std::vector<double>& ty, const std::vector<double>& tx) {
        const size_t ny = ky.size(), nx = kx.size(), NY = ty.size(), NX = tx.size();
        const std::vector<double> Wx = neo2p::s2p::splineWeights(kx, tx), Wy = neo2p::s2p::splineWeights(ky, ty);
        std::vector<double> mid(ny * NX, 0.0), out(NY * NX, 0.0);
        for (size_t r = 0; r < ny; ++r)
            for (size_t j = 0; j < NX; ++j) {
                double s = 0.0;
                for (size_t k = 0; k < nx; ++k) s += Wx[j * nx + k] * z[r * nx + k];
                mid[r * NX + j] = s;
            }
        for (size_t i = 0; i < NY; ++i)
            for (size_t r = 0; r < ny; ++r)
                for (size_t j = 0; j < NX; ++j) out[i * NX + j] += Wy[i * ny + r] * mid[r * NX + j];
        return out;
    };
    auto maxDiff = [](const std::vector<double>& a, const std::vector<double>& b) {
        require(a.size() == b.size(), "splineGrid output size matches reference");
        double m = 0.0;
        for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
        return m;
    };

    std::mt19937 rng(73191U);
    std::uniform_real_distribution<double> uval(-25.0, 25.0);

    // 1. Small sizes 1..6 (Lagrange n < 4 and minimal tridiagonal n >= 4), uniform/non-uniform, clamped, identity axes.
    for (size_t ny = 1; ny <= 6; ++ny) {
        for (size_t nx = 1; nx <= 6; ++nx) {
            std::vector<double> kyU(ny), kxU(nx), kyN(ny), kxN(nx);
            std::iota(kyU.begin(), kyU.end(), 0.0);
            std::iota(kxU.begin(), kxU.end(), 0.0);
            kyN[0] = -1.5;
            for (size_t i = 1; i < ny; ++i) kyN[i] = kyN[i - 1] + 0.35 + 0.45 * ((i * 5) % 4);
            kxN[0] = 1.25;
            for (size_t i = 1; i < nx; ++i) kxN[i] = kxN[i - 1] + 0.25 + 0.4 * ((i * 3) % 5);
            std::vector<double> z(ny * nx);
            for (double& v : z) v = uval(rng);
            std::vector<double> tyOut(13), txOut(15);
            for (size_t i = 0; i < tyOut.size(); ++i) tyOut[i] = -3.0 + 0.65 * double(i);
            for (size_t i = 0; i < txOut.size(); ++i) txOut[i] = -2.0 + 0.75 * double(i);

            require(maxDiff(neo2p::s2p::splineGrid(z, kyU, kxU, tyOut, txOut), referenceSplineGrid(z, kyU, kxU, tyOut, txOut)) < 1e-11,
                    "splineGrid matches splineWeights on uniform small grids");
            require(maxDiff(neo2p::s2p::splineGrid(z, kyN, kxN, tyOut, txOut), referenceSplineGrid(z, kyN, kxN, tyOut, txOut)) < 1e-11,
                    "splineGrid matches splineWeights on non-uniform small grids");
            require(maxDiff(neo2p::s2p::splineGrid(z, kyN, kxN, kyN, kxN), referenceSplineGrid(z, kyN, kxN, kyN, kxN)) < 1e-11,
                    "splineGrid identity bypass matches reference");
            require(maxDiff(neo2p::s2p::splineGrid(z, kyN, kxN, kyN, txOut), referenceSplineGrid(z, kyN, kxN, kyN, txOut)) < 1e-11,
                    "splineGrid y-identity bypass matches reference");
            require(maxDiff(neo2p::s2p::splineGrid(z, kyN, kxN, tyOut, kxN), referenceSplineGrid(z, kyN, kxN, tyOut, kxN)) < 1e-11,
                    "splineGrid x-identity bypass matches reference");
        }
    }

    // 2. Odd / non-square halveAxis-style non-uniform knots (17x25 -> 33x49, 33x49 -> 65x97).
    auto halveAxis = [](const std::vector<double>& axis) {
        std::vector<double> next((axis.size() + 1) / 2);
        for (size_t i = 0; i < axis.size() / 2; ++i) next[i] = (axis[2 * i] + axis[2 * i + 1]) * 0.5;
        if (axis.size() % 2) next.back() = axis.back();
        return next;
    };
    for (std::pair<size_t, size_t> dims : {std::pair<size_t, size_t>{33, 49}, std::pair<size_t, size_t>{65, 97}}) {
        std::vector<double> ty(dims.first), tx(dims.second);
        std::iota(ty.begin(), ty.end(), 0.0);
        std::iota(tx.begin(), tx.end(), 0.0);
        const std::vector<double> ky = halveAxis(ty), kx = halveAxis(tx);
        std::vector<double> z(ky.size() * kx.size());
        for (double& v : z) v = uval(rng);
        require(maxDiff(neo2p::s2p::splineGrid(z, ky, kx, ty, tx), referenceSplineGrid(z, ky, kx, ty, tx)) < 1e-11,
                "splineGrid matches splineWeights on odd halveAxis grids");
    }

    // 3. Exact cubic polynomial reproduction on a non-uniform grid.
    {
        auto fy = [](double y) { return ((0.3 * y - 1.2) * y + 2.5) * y - 1.0; };
        auto fx = [](double x) { return ((-0.2 * x + 0.7) * x - 0.4) * x + 3.0; };
        const size_t ny = 15, nx = 19;
        std::vector<double> ky(ny), kx(nx);
        ky[0] = -1.0;
        for (size_t i = 1; i < ny; ++i) ky[i] = ky[i - 1] + 0.25 + 0.2 * ((i * 5) % 4);
        kx[0] = 0.5;
        for (size_t i = 1; i < nx; ++i) kx[i] = kx[i - 1] + 0.2 + 0.15 * ((i * 3) % 5);
        std::vector<double> z(ny * nx);
        for (size_t y = 0; y < ny; ++y)
            for (size_t x = 0; x < nx; ++x) z[y * nx + x] = fy(ky[y]) * fx(kx[x]);
        std::vector<double> ty(41), tx(53);
        for (size_t i = 0; i < ty.size(); ++i)
            ty[i] = ky.front() + (ky.back() - ky.front()) * double(i) / (ty.size() - 1);
        for (size_t i = 0; i < tx.size(); ++i)
            tx[i] = kx.front() + (kx.back() - kx.front()) * double(i) / (tx.size() - 1);
        const auto got = neo2p::s2p::splineGrid(z, ky, kx, ty, tx);
        double err = 0.0;
        for (size_t y = 0; y < ty.size(); ++y)
            for (size_t x = 0; x < tx.size(); ++x) err = std::max(err, std::fabs(got[y * tx.size() + x] - fy(ty[y]) * fx(tx[x])));
        require(err < 1e-11, "splineGrid reproduces tensor-product cubics on non-uniform grids");
    }
}

}  // namespace

int main() {
    try {
        filterEdges();
        splineGridMatchesWeights();
        silentAndMissing();
        residualThresholds();
        splitBoundary();
        const auto bins = movie();
        detection(bins);
        merge();
        mergeFilters();
        indexedDuplicates();
        optimize(bins);
        explicitSuite2p(bins);
        detectorCaps(bins);
        const auto root = fs::temp_directory_path() /
            ("neo2p-lccd-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        require(fs::create_directory(root), "Create a private test folder");
        struct Cleanup {
            fs::path dir;
            ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); }
        } cleanup{root};
        denoiseMetadata(bins, root / "lccd");
        std::puts("  PASS  LCCD, Hybrid, optimization, Suite2p compatibility and detection history");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "  FAIL  %s\n", e.what());
        return 1;
    }
}
