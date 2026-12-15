// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "s2p_opt.h"
#include "s2p_score_cache.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <random>
#include <stdexcept>

namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void backgroundChanges() {
    constexpr int h = 13, w = 13, bins = 19;
    const int center = 6 * w + 6;
    std::vector<float> movie(size_t(bins) * h * w);
    for (int t = 0; t < bins; ++t)
        for (int p = 0; p < h*w; ++p)
            movie[size_t(t)*h*w+p] = float((p*47 + t*t*(p+3)) % 89);
    s2p::OptimizeOptions base;
    s2p::detail::ScoreCache cache;
    cache.limit = 1u << 20;
    neo2p::core::motion::ThreadPool pool(2);
    std::atomic<bool> cancel{false};
    for (int unused : {7, 8, 64, 65, 65, 8, 7}) {
        s2p::DetectOutput det;
        det.stat.resize(2);
        auto& target = det.stat[0];
        target.ypix = {6}, target.xpix = {6}, target.lam = {1};
        auto& rest = det.stat[1];
        int count = 0;
        for (int y = 1; y <= 11; ++y)
            for (int x = 1; x <= 11; ++x) {
                if (y*w+x == center || count++ < unused) continue;
                rest.ypix.push_back(y), rest.xpix.push_back(x), rest.lam.push_back(1.f);
            }
        for (auto& r : det.stat) r.npix = int(r.lam.size()), r.npixNorm = 1;
        det.Vcorr.assign(h*w, .125f);
        det.Vcorr[center] = float(unused);
        s2p::DetectOutput direct = det;
        s2p::OptimizeTrial expected, actual;
        s2p::scoreBinnedDetection(movie, bins, h, w, direct, 1, 1, base, nullptr, expected, cancel);
        s2p::detail::scoreCandidate(movie, bins, h, w, det, 1, 1, base, nullptr, actual, cancel, &cache, pool);
        auto* trace = cache.lookup(target, bins);
        require(trace && trace->background.size() == size_t(std::min(unused, 64)), "Exact selected background key");
        require(actual.tpHat == expected.tpHat && actual.goodRois == expected.goodRois &&
                det.stat[0].vcorrRing == direct.stat[0].vcorrRing, "Cached scores follow occupancy and Vcorr changes");
    }
}

void rankingTies() {
    s2p::OptimizeOptions opts;
    opts.detect.method = neo2p::DetectMethod::Suite2p;
    opts.threads = 1;
    opts.detect.maxRois = 2;
    std::atomic<bool> cancel{false};
    s2p::OptimizeResult out;
    std::string err;
    std::vector<float> flat(8*19*17, 100.f);
    require(s2p::optimizeDetectBinned(flat, 8, 19, 17, 1, 1, opts, out, err, cancel), "Search a flat odd crop");
    require(out.bestIndex == 0 && out.trials.front().isBaseline &&
            std::all_of(out.trials.begin(), out.trials.end(), [](const auto& t) { return t.tpHat == 0 && t.score == 0; }),
            "Coarse and refined ties retain the baseline");
    opts.maxBins = 1;
    require(s2p::optimizeDetectBinned(flat, 8, 19, 17, 1, 1, opts, out, err, cancel) &&
            out.summary.find("on bins 3 .. 4 of 8") != std::string::npos,
            "One-bin search limit clamps to two bins");
}

void searchQuality() {
    constexpr int h = 64, w = 64, nb = 128;
    std::mt19937 gen(1742);
    // A fixed transform of the engine output keeps the fixture the same on every standard library.
    std::vector<float> binned(size_t(nb) * h * w);
    for (int t = 0; t < nb; ++t)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                float value = float(gen() % 1001) / 500.f - 1.f;
                const int centers[][2] = {{15, 15}, {44, 20}, {30, 45}};
                for (int k = 0; k < 3; ++k) {
                    const int dx = x - centers[k][0], dy = y - centers[k][1], r2 = dx * dx + dy * dy;
                    const int phase = (t + k * 9) % 40;
                    if (r2 <= 25 && phase < 16) value += float(20.0 * std::exp(-r2 / 10.0) * std::exp(-phase / 4.0));
                }
                binned[(size_t(t) * h + y) * w + x] = value;
            }
    s2p::OptimizeOptions base;
    base.detect.method = neo2p::DetectMethod::Suite2p;
    base.detect.thresholdScaling = .02;
    base.detect.maxRois = 300;
    base.detect.highpassTime = 30;
    base.threads = 2;
    std::atomic<bool> cancel{false};
    s2p::OptimizeResult result;
    std::string err;
    if (!s2p::optimizeDetectBinned(binned, nb, h, w, 1, 1, base, result, err, cancel)) throw std::runtime_error(err);
    require(result.applied && result.bestIndex >= 0 && result.trials.size() >= 9 && result.trials.size() <= 12, "Run both search rounds");
    const auto& baseline = result.trials.front();
    const auto& best = result.trials[size_t(result.bestIndex)];
    std::printf("  baseline %d ROIs, score %.4f; winner %d ROIs, score %.4f\n", baseline.rois, baseline.score, best.rois, best.score);
    require(baseline.isBaseline && best.rois >= 2 && best.rois < baseline.rois && best.score > baseline.score,
            "Prefer finding the cell signals over the baseline's mass detections");
    const double estimate = std::max(1.0, std::max_element(result.trials.begin(), result.trials.end(),
        [](const auto& a, const auto& b) { return a.tpHat < b.tpHat; })->tpHat);
    for (const auto& trial : result.trials)
        require(std::abs(trial.score - 2.0 * trial.tpHat / (trial.rois + estimate)) < 1e-12, "Rank against one final G estimate");

    const auto dn = std::find_if(result.trials.begin(), result.trials.end(), [](const auto& t) { return t.denoise && t.rois > 0; });
    require(dn != result.trials.end(), "At least one denoised detection has ROIs");
    auto filtered = binned;
    s2p::pcaDenoise(filtered, nb, h, w, base.denoiseBlock, base.threads);
    auto detectMovie = filtered;
    s2p::DetectOptions opts = base.detect;
    opts.spatialScale = dn->spatialScale, opts.thresholdScaling = dn->thresholdScaling, opts.threads = base.threads;
    s2p::DetectOutput det;
    if (!neo2p::detect(detectMovie, nb, h, w, 0, 0, h, w, opts, det, err)) throw std::runtime_error(err);
    s2p::OptimizeTrial fromOriginal, fromFiltered;
    auto sameMasks = det;
    s2p::scoreBinnedDetection(binned, nb, h, w, det, 1, 1, base, nullptr, fromOriginal, cancel);
    s2p::scoreBinnedDetection(filtered, nb, h, w, sameMasks, 1, 1, base, nullptr, fromFiltered, cancel);
    require(fromOriginal.rois == dn->rois && std::abs(fromOriginal.tpHat - dn->tpHat) < 1e-8,
            "The optimized denoised candidate is scored from the original bins");
    require(std::abs(fromOriginal.tpHat - fromFiltered.tpHat) > 1e-6, "Scoring the denoised trace would give a different result");

    // Interrupt construction after the first row and retry the same diameter.
    auto radiusOptions = base.detect;
    radiusOptions.diameter[0] = radiusOptions.diameter[1] = 9;
    bool interrupted = false;
    try {
        neo2p::roiStats(det.stat, h, w, radiusOptions, 1);
    } catch (const std::bad_alloc&) { interrupted = true; }
    require(interrupted, "Interrupt radius table allocation");
    auto retry = det.stat;
    neo2p::roiStats(retry, h, w, radiusOptions);
    auto reference = det.stat;
    neo2p::roiStats(reference, h, w, base.detect);
    reference = det.stat;
    neo2p::roiStats(reference, h, w, radiusOptions);
    require(!reference.empty() && reference.size() == retry.size(), "Radius table retry ROI count");
    for (size_t i = 0; i < retry.size(); ++i)
        require(reference[i].mrs0 == retry[i].mrs0 && reference[i].compact == retry[i].compact,
                "Complete sorted radius table after allocation failure");
    auto serial = base;
    serial.cacheBytes = 0;
    serial.threads = 1;
    s2p::OptimizeResult uncached;
    if (!s2p::optimizeDetectBinned(binned, nb, h, w, 1, 1, serial, uncached, err, cancel)) throw std::runtime_error(err);
    require(result.preparedMovies == 2 && uncached.preparedMovies == int(uncached.trials.size()),
            "Prepare once per movie generation or recompute within a zero-byte cache");
    require(result.threadBudget <= 2 && uncached.threadBudget == 1, "Honor the search thread budget");
    require(uncached.bestIndex == result.bestIndex && uncached.trials.size() == result.trials.size(), "Identical sequential winner");
    for (size_t i = 0; i < result.trials.size(); ++i) {
        const auto& a = result.trials[i];
        const auto& b = uncached.trials[i];
        require(a.rois == b.rois && a.tpHat == b.tpHat && a.score == b.score && a.goodRois == b.goodRois,
                "Exact scores with and without cached raw and PCA preparations");
    }
    base.failCachedPcaForTest = true;
    s2p::OptimizeResult retried;
    require(s2p::optimizeDetectBinned(binned, nb, h, w, 1, 1, base, retried, err, cancel),
            "Retry after cached PCA worker allocation failure");
    require(retried.bestIndex == result.bestIndex && retried.trials.size() == result.trials.size()
            && retried.preparedMovies == int(retried.trials.size()), "Retry used uncached preparations");
    for (size_t i = 0; i < retried.trials.size(); ++i)
        require(retried.trials[i].rois == result.trials[i].rois && retried.trials[i].score == result.trials[i].score,
                "Retry preserves candidate results");
    cancel = true;
    require(!s2p::optimizeDetectBinned(binned, nb, h, w, 1, 1, base, result, err, cancel) && err == "Canceled" && result.trials.empty(),
            "Pre-cancellation stops before scoring");
    std::puts("  PASS  quality ranking, shared F1, fair denoise scoring, cancellation");
}

void largeTile() {
    s2p::Source source;
    source.H = source.W = 700;
    source.T = 4, source.fs = 1;
    source.planes.resize(1);
    std::vector<float> bins(size_t(source.T) * source.H * source.W);
    std::vector<std::atomic<int>> reads(size_t(source.T));
    for (auto& count : reads) count = 0;
    source.frame = [&](int t, const std::vector<int>& planes, const std::vector<float*>& frames) {
        if (planes != std::vector<int>{0} || frames.size() != 1) return false;
        ++reads[size_t(t)];
        float* frame = frames[0];
        std::fill_n(frame, size_t(source.H) * source.W, 0.f);
        for (int y = 626; y < 658; ++y)
            for (int x = 631; x < 663; ++x) {
                frame[size_t(y) * source.W + x] = t >= 2 ? std::numeric_limits<float>::quiet_NaN() : float(10 * t);
                frame[size_t(y - 626) * source.W + x - 631] = float(8 * (t % 2));
            }
        std::copy_n(frame, size_t(source.H) * source.W, bins.data() + size_t(t) * source.H * source.W);
        return true;
    };
    s2p::RunOptions options;
    options.detect.method = neo2p::DetectMethod::Suite2p;
    options.binSize = 1;
    options.detect.maxRois = 12;
    options.threads = 2;
    s2p::OptimizeResult result;
    std::string err;
    std::atomic<bool> cancel{false};
    if (!s2p::optimizeDetect(source, 0, options, result, err, cancel)) throw std::runtime_error(err);
    require(result.cropY0 == 188 && result.cropY1 == 700 && result.cropX0 == 188 && result.cropX1 == 700,
            "Select the most active 512 x 512 tile in the large crop");
    s2p::OptimizeOptions base;
    base.detect = options.detect;
    base.threads = options.threads;
    s2p::OptimizeResult cli;
    if (!s2p::optimizeDetectBinned(bins, source.T, source.H, source.W, 1, 1, base, cli, err, cancel)) throw std::runtime_error(err);
    require(cli.cropY0 == result.cropY0 && cli.cropX0 == result.cropX0, "Both entry points prefer observed variance 25 over 16");
    for (const auto& count : reads) require(count == 1, "Each source frame is read once across the search");
    std::puts("  PASS  large-field tile selection and exactly one input pass");
}

void safeOutput() {
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / fs::u8path("neo2p-optimize-output-test-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    require(fs::create_directory(root), "Create a private output fixture");
    struct Cleanup {
        fs::path root;
        ~Cleanup() {
            std::error_code ec;
            fs::remove_all(root, ec);
        }
    } cleanup{root};
    for (const char* name : {"plane0", "plane1", "plane1.before-run"}) {
        fs::create_directory(root / name);
        std::ofstream(root / name / "marker") << name;
    }
    s2p::Source source;
    source.W = source.H = 16, source.T = 8, source.fs = 1;
    source.planes.resize(2);
    source.frame = [](int, const std::vector<int>&, const std::vector<float*>&) {
        throw std::runtime_error("The blocked run must stop before reading frames");
        return false;
    };
    s2p::RunOptions options;
    options.requireSafeOutput = true;
    std::vector<s2p::PlaneResult> out;
    std::string report, err;
    std::atomic<bool> cancel{false};
    require(!s2p::run(source, options, root, out, report, err, cancel) && err.find("Cannot safely set aside") != std::string::npos,
            "An existing before-run folder blocks an optimized re-run");
    for (const char* name : {"plane0", "plane1", "plane1.before-run"}) {
        std::string marker;
        std::ifstream(root / name / "marker") >> marker;
        require(marker == name, "Existing outputs and recovery folder are kept");
    }
    require(!fs::exists(root / "plane0.before-run"), "The earlier plane rename was rolled back");
    require(!fs::exists(root / "detection_history"), "An unsuccessful run adds no detection history");
    std::puts("  PASS  blocked re-run rolls back plane folder staging");
}

void tauPopulation() {
    s2p::PlaneData p;
    p.T = 1200;
    p.fs = 30.0;
    p.stat.resize(3);
    p.ops = nlohmann::json::object();
    p.iscell = {1, 1, 1, 1, 1, 1};
    p.F.assign(size_t(3) * size_t(p.T), 100.f);
    for (int i = 0; i < 3; ++i)
        for (int t = 0; t < p.T; ++t) p.F[size_t(i) * size_t(p.T) + size_t(t)] = 100.f + ((t & 1) ? 0.5f : -0.5f);
    auto addDecay = [&](int cell, int t0, double tauSec) {
        for (int t = t0; t < p.T; ++t)
            p.F[size_t(cell) * size_t(p.T) + size_t(t)] += float(10.0 * std::exp(-double(t - t0) / (tauSec * p.fs)));
    };
    for (int t0 : {60, 270, 480, 690, 900}) addDecay(0, t0, 0.5);
    addDecay(1, 120, 1.5);
    addDecay(2, 120, 2.0);
    s2p::TauEstimate te;
    require(s2p::estimateTau(p, te) && te.perCell && te.used == 7 && te.usedCells == 3 && te.cells == 3 &&
            te.tau > 1.2 && te.tau < 1.8 && te.q25 < 0.8 && te.q75 > 1.7,
            "Three-cell tau estimate aligns quartiles and count with cell medians");
    const std::vector<int> two{0, 1};
    require(s2p::estimateTau(p, te, &two) && !te.perCell && te.used == 6 && te.usedCells == 2 && te.cells == 2 &&
            te.tau < 0.8 && te.q25 < 0.8 && te.q75 < 0.8,
            "Two-cell tau estimate pools transients for quartiles and count");
    std::puts("  PASS  tau quartile population alignment");
}

}  // namespace

int main() {
    try {
        backgroundChanges();
        rankingTies();
        searchQuality();
        largeTile();
        safeOutput();
        tauPopulation();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "  FAIL  %s\n", e.what());
        return 1;
    }
    return 0;
}
