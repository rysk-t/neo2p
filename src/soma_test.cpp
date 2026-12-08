// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "finite_bits.h"
#include "lccd.h"
#include "soma.h"
#include "s2p_opt.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <future>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace {
using namespace neo2p;
namespace fs = std::filesystem;

constexpr int h = 104, w = 100, nb = 240;
constexpr int centers[][2] = {{24, 22}, {74, 25}, {73, 76}};
constexpr float nan = std::numeric_limits<float>::quiet_NaN();

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

bool isnanBits(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(v));
    return (bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0;
}

// Gaussian-like unit noise with a fixed transform of the engine output (not library-dependent normal_distribution).
float normal(std::mt19937& gen) {
    double sum = 0;
    for (int i = 0; i < 6; ++i) sum += double(gen() % 65536) / 65536;
    return float((sum - 3) * std::sqrt(2.0));
}

std::vector<float> fixture(bool cells = true) {
    std::mt19937 gen(39157);
    std::vector<double> wave[2];
    for (int cell = 0; cell < 2; ++cell) {
        wave[cell].resize(nb);
        for (int t = 0; t < nb; ++t)
            for (int onset = 8 + 9 * cell; onset <= t; onset += 23 + 2 * cell)
                wave[cell][t] += std::exp(-(t - onset) / 3.0);
        const double mean = std::accumulate(wave[cell].begin(), wave[cell].end(), 0.0) / nb;
        for (double& v : wave[cell]) v -= mean;  // no anatomical contrast on these two cells
    }
    std::vector<float> bins(size_t(nb) * h * w);
    for (int t = 0; t < nb; ++t)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                // Different brightness / shot-noise levels, broad background, slow drift,
                // an active dendrite-like streak and occasional isolated hot samples.
                const double baseline = 100 + 0.04 * y + 0.02 * x + 250 / (1 + std::exp((54 - x) / 4.0));
                const double sigma = 0.3 * std::sqrt(baseline);
                double v = baseline + sigma * normal(gen) + 6 * std::cos(t / 65.0);
                if (y >= 33 && y <= 35 && x >= 6 && x <= 94)
                    v += 7 + 35 * wave[0][t];
                if (gen() % 40000 == 0) v += 60;
                if (cells) {
                    const int dy = y - centers[0][0], dx = x - centers[0][1], r2 = dy * dy + dx * dx;
                    if (r2 <= 49) v += r2 >= 9 ? 22 : 7;  // dim nucleus, still brighter than the surround
                    for (int j = 1; j < 3; ++j) {
                        const int sy = y - centers[j][0], sx = x - centers[j][1], d2 = sy * sy + sx * sx;
                        if (d2 <= 49) v += 1.55 * sigma * std::exp(-d2 / 65.0) * wave[j - 1][t];
                    }
                }
                bins[(size_t(t) * h + y) * w + x] = float(v);
            }
    // A missing bin must not turn into a positive or negative transient.
    std::fill_n(bins.data() + size_t(118) * h * w, h * w, nan);
    return bins;
}

DetectOptions options() {
    DetectOptions o;
    o.method = DetectMethod::NeoSoma;
    o.diameter[0] = o.diameter[1] = 14;
    o.highpassTime = 60;
    o.somaTauBins = 3;
    o.threads = 2;
    return o;
}

const RoiStat* near(const DetectOutput& out, int y, int x, int distance = 3) {
    const RoiStat* found = nullptr;
    for (const auto& r : out.stat) {
        if (std::abs(r.med[0] - y) > distance || std::abs(r.med[1] - x) > distance) continue;
        require(!found, "One, not several, masks per cell");
        found = &r;
    }
    return found;
}

void printMasks(const DetectOutput& out) {
    for (const auto& r : out.stat)
        std::printf("    (%d, %d), %zu pixels\n", r.med[0], r.med[1], r.xpix.size());
}

void checkRing(const RoiStat& r, int y0, int x0) {
    double insideWeight = 0, total = 0;
    int ringPixels = 0;
    for (size_t j = 0; j < r.lam.size(); ++j) {
        const int dy = r.ypix[j] - y0, dx = r.xpix[j] - x0, r2 = dy * dy + dx * dx;
        require(r2 >= 9, "Do not use the dark nucleus for signal extraction");
        total += r.lam[j];
        if (r2 <= 49) ++ringPixels, insideWeight += r.lam[j];
    }
    require(ringPixels >= 95 && insideWeight > 0.90 && std::abs(total - 1) < 1e-5,
            "Extract from the bright shell, not just the DoG centre");
}

void detection(const std::vector<float>& bins, SomaEvidence& evidence) {
    auto o = options();
    std::string err;
    if (!makeSomaEvidence(bins, nb, h, w, o, evidence, err)) throw std::runtime_error(err);
    constexpr int y0 = 5, x0 = 7;
    DetectOutput out;
    if (!detectSomaFromEvidence(bins, evidence, y0, x0, h + 13, w + 15, o, out, err)) throw std::runtime_error(err);
    std::printf("  mixed shot-noise / drift / streak: %zu somatic masks\n", out.stat.size());
    printMasks(out);
    for (const auto& center : centers) {
        const size_t p = size_t(center[0]) * w + center[1];
        float anatomyZ = 0;
        for (int y = center[0] - 3; y <= center[0] + 3; ++y)
            for (int x = center[1] - 3; x <= center[1] + 3; ++x) anatomyZ = std::max(anatomyZ, evidence.meanSeeds[size_t(y) * w + x]);
        std::printf("    expected (%d, %d): anatomy Z %.2f, activity Z %.2f, local r %.2f\n", center[0], center[1],
                    anatomyZ, evidence.activitySeeds[p], evidence.vcorr[p]);
        require(near(out, center[0] + y0, center[1] + x0), "Recover quiet and weakly active somas");
    }
    const auto* ring = near(out, centers[0][0] + y0, centers[0][1] + x0);
    checkRing(*ring, centers[0][0] + y0, centers[0][1] + x0);
    require(out.stat.size() == 3, "Suppress the streak, bright background and isolated hot samples");
    require(out.spatscalePix == 14, "Detected scale reflects the expected soma diameter");
    for (const auto* map : {&out.meanImg, &out.Vcorr, &out.maxProj})
        require(map->size() == size_t(h) * w && std::all_of(map->begin(), map->end(), [](float v) { return core::finiteBits(v); }),
                "Finite cropped summary images despite a missing bin");
    for (const auto& r : out.stat) {
        require(r.npix == int(r.xpix.size()) && r.npixSoma == r.npix && r.somaCrop.size() == r.lam.size() &&
                r.overlap.size() == r.lam.size() && core::finiteBits(r.compact) && core::finiteBits(r.npixNorm), "Aligned Suite2p stat fields");
        require(std::abs(std::accumulate(r.lam.begin(), r.lam.end(), 0.0) - 1) < 1e-5, "L1-normalized foreground weights");
        for (size_t j = 0; j < r.lam.size(); ++j)
            require(r.ypix[j] >= y0 && r.ypix[j] < y0 + h && r.xpix[j] >= x0 && r.xpix[j] < x0 + w, "Full-image crop offset");
    }
    // The active cells must be detected independently of any anatomy (turn off just the mean-image proposals).
    SomaEvidence activity = evidence;
    std::fill(activity.meanSeeds.begin(), activity.meanSeeds.end(), 0.f);
    if (!detectSomaFromEvidence(bins, activity, 0, 0, h, w, o, out, err)) throw std::runtime_error(err);
    require(out.stat.size() == 2 && near(out, centers[1][0], centers[1][1]) && near(out, centers[2][0], centers[2][1]),
            "Recover both activity-only cells, including the dimmer and brighter noise backgrounds");
    o.maxRois = 1;
    if (!detectSomaFromEvidence(bins, evidence, 0, 0, h, w, o, out, err)) throw std::runtime_error(err);
    require(out.stat.size() == 1 && near(out, centers[0][0], centers[0][1]), "Quiet anatomical soma has priority at the ROI cap");

    // Results are independent of scheduling, and the detector doesn't denoise the shared movie in place.
    o.threads = 1;
    o.maxRois = 20000;
    SomaEvidence serial;
    if (!makeSomaEvidence(bins, nb, h, w, o, serial, err)) throw std::runtime_error(err);
    require(evidence.vcorr == serial.vcorr && evidence.pnr == serial.pnr && evidence.meanSeeds == serial.meanSeeds &&
            evidence.activitySeeds == serial.activitySeeds, "Thread-count-independent seed maps");
    auto original = bins;
    if (!detectWithMethod(original, nb, h, w, 0, 0, h, w, o, out, err)) throw std::runtime_error(err);
    require(std::memcmp(original.data(), bins.data(), bins.size() * sizeof(float)) == 0 && out.stat.size() == 3,
            "Dispatch the NeoSoma detector without modifying its raw bins (including NaNs)");
    std::puts("  PASS  morphology, low-SNR coherence, noise rejection and determinism");
}

void noCells() {
    auto o = options();
    const auto bins = fixture(false);
    DetectOutput out;
    std::string err;
    if (!detectSoma(bins, nb, h, w, 0, 0, h, w, o, out, err)) throw std::runtime_error(err);
    std::printf("  shot noise and artifacts only: %zu masks\n", out.stat.size());
    printMasks(out);
    require(out.stat.empty(), "No candidate from heterogeneous noise, drift, streak or hot pixel alone");
    // Constant and fully missing bins must be finite and produce no artificial seeds through zero noise.
    for (float value : {100.f, nan}) {
        std::vector<float> small(5 * 16 * 16, value);
        std::fill_n(small.data() + 2 * 16 * 16, 16 * 16, nan);
        if (!detectSoma(small, 5, 16, 16, 0, 0, 16, 16, o, out, err)) throw std::runtime_error(err);
        require(out.stat.empty() && std::all_of(out.Vcorr.begin(), out.Vcorr.end(), [](float v) { return core::finiteBits(v); }),
                "Finite, empty detection on constant or missing data");
    }
    std::atomic<bool> cancel{true};
    require(!detectSoma(bins, nb, h, w, 0, 0, h, w, o, out, err, &cancel) && err == "Canceled",
            "Cancel before any detector work");
}

void anisotropicRings() {
    constexpr int H = 48, W = 64, N = 48;
    constexpr int cy = 22, cx[] = {17, 36};
    std::vector<float> bins(size_t(N) * H * W);
    std::mt19937 gen(217);
    for (int t = 0; t < N; ++t)
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                float value = 100 + 2 * normal(gen);
                for (int center : cx) {
                    const double d = std::pow((y - cy) / 5.0, 2) + std::pow((x - center) / 9.0, 2);
                    if (d <= 1) value += d >= 0.2 ? 20 : -5;
                }
                bins[(size_t(t) * H + y) * W + x] = value;
            }
    auto o = options();
    o.diameter[0] = 10, o.diameter[1] = 18;
    DetectOutput out;
    std::string err;
    SomaEvidence e;
    if (!makeSomaEvidence(bins, N, H, W, o, e, err) || !detectSomaFromEvidence(bins, e, 0, 0, H, W, o, out, err)) throw std::runtime_error(err);
    std::printf("  anisotropic rings: %zu masks\n", out.stat.size());
    printMasks(out);
    require(out.stat.size() == 2 && near(out, cy, cx[0]) && near(out, cy, cx[1]), "Separate adjacent rings with anisotropic pixel size");
    for (int center : cx) {
        const auto* roi = near(out, cy, center);
        for (size_t i = 0; i < roi->xpix.size(); ++i)
            require(std::pow((roi->ypix[i] - cy) / 5.0, 2) + std::pow((roi->xpix[i] - center) / 9.0, 2) >= 0.2,
                    "Elliptical ring retains its dark nucleus");
    }
    std::puts("  PASS  adjacent anisotropic rings");
}

void singleBurst() {
    constexpr int H = 64, W = 64, N = 200;
    constexpr int cy = 31, cx = 33, onset = 78;
    std::vector<float> bins(size_t(N) * H * W);
    std::mt19937 gen(742);
    double mean = 0;
    for (int t = onset; t < N; ++t) mean += std::exp(-(t - onset) / 3.0) / N;
    for (int t = 0; t < N; ++t)
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                double v = 100 + 3 * normal(gen);
                const int d2 = (y - cy) * (y - cy) + (x - cx) * (x - cx);
                if (d2 <= 49) v += 10 * std::exp(-d2 / 65.0) * ((t >= onset ? std::exp(-(t - onset) / 3.0) : 0) - mean);
                bins[(size_t(t) * H + y) * W + x] = float(v);
            }
    auto o = options();
    SomaEvidence e;
    DetectOutput out;
    std::string err;
    if (!makeSomaEvidence(bins, N, H, W, o, e, err)) throw std::runtime_error(err);
    std::fill(e.meanSeeds.begin(), e.meanSeeds.end(), 0);
    if (!detectSomaFromEvidence(bins, e, 0, 0, H, W, o, out, err)) throw std::runtime_error(err);
    require(out.stat.size() == 1 && near(out, cy, cx), "A single coherent calcium transient is sufficient");
    std::puts("  PASS  single-burst activity without anatomy");
}

void optimization(const std::vector<float>& bins, const SomaEvidence& evidence) {
    ::s2p::OptimizeOptions base;
    base.detect = options();
    base.threads = 2;
    base.denoise = true;  // stored Suite2p preference, never applied to NeoSoma
    base.maxTrials = 3;
    base.maxBins = nb;
    base.detect.lccdThreshold = 4.5;
    base.detect.thresholdScaling = 0.5;
    std::atomic<bool> cancel{false};
    ::s2p::OptimizeResult result;
    std::string err;
    if (!::s2p::optimizeDetectBinned(bins, nb, h, w, 1, 1, base, result, err, cancel)) throw std::runtime_error(err);
    require(result.applied && result.bestIndex >= 0 && result.lccdBestIndex < 0 && result.trials.size() == 3 &&
            result.trials.front().somaThreshold == base.detect.somaThreshold && result.trials.front().isBaseline, "Search NeoSoma, respecting the trial limit");
    for (const auto& trial : result.trials) {
        auto opts = base.detect;
        opts.somaThreshold = trial.somaThreshold;
        DetectOutput det;
        if (!detectSomaFromEvidence(bins, evidence, 0, 0, h, w, opts, det, err)) throw std::runtime_error(err);
        ::s2p::OptimizeTrial scored;
        ::s2p::scoreBinnedDetection(bins, nb, h, w, det, 1, 1, base, nullptr, scored, cancel);
        require(!trial.denoise && trial.rois == scored.rois && std::abs(trial.tpHat - scored.tpHat) < 1e-8,
                "All NeoSoma trials score the same masks on the original bins");
        require(result.trials[size_t(result.bestIndex)].score >= trial.score, "Optimize against the common final score");
    }
    auto opts = base.detect;
    bool denoise = base.denoise;
    ::s2p::applyOptimizeResult(result, opts, denoise);
    require(opts.somaThreshold == result.somaThreshold && denoise && opts.thresholdScaling == 0.5 && opts.lccdThreshold == 4.5 &&
            opts.diameter[0] == 14 && opts.diameter[1] == 14 &&
            ::s2p::optimizeReport(result).find("NeoSoma z") != std::string::npos, "Apply only the NeoSoma threshold and report the detector");
    ::s2p::Progress progress;
    ::s2p::OptimizeResult interrupted;
    auto search = std::async(std::launch::async, [&] {
        return ::s2p::optimizeDetectBinned(bins, nb, h, w, 1, 1, base, interrupted, err, cancel, &progress);
    });
    bool reached = false;
    while (search.wait_for(std::chrono::milliseconds(1)) != std::future_status::ready)
        if (progress.stage().find("Auto-optimize NeoSoma") == 0) { reached = true; cancel = true; break; }
    require(!search.get() && reached && err == "Canceled" && !interrupted.applied, "Cancel the NeoSoma search without applying partial settings");
    std::puts("  PASS  NeoSoma Auto-optimize and cancellation");
}

void extraction(const std::vector<float>& bins) {
    ::s2p::Source source;
    source.W = w, source.H = h, source.T = nb, source.fs = 4;
    source.planes.resize(1);
    source.frame = [&](int t, const std::vector<int>& which, const std::vector<float*>& frames) {
        if (t < 0 || t >= nb || t == 118 || which != std::vector<int>{0} || frames.size() != 1) return false;
        std::copy_n(bins.data() + size_t(t) * h * w, h * w, frames[0]);
        return true;
    };
    ::s2p::RunOptions o;
    o.detect = options();
    o.detect.somaTauBins = 1;  // the run must derive the actual 3 bins from tau and fs
    o.threads = 2, o.denoise = true, o.tau = .75, o.binSize = 1, o.optimizePlane = 0, o.optimizeTrials = 1;
    ::s2p::OptimizeResult optimized;
    o.optimized = &optimized;
    const auto root = fs::temp_directory_path() /
        ("neo2p-soma-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    require(fs::create_directory(root), "Create private test output");
    struct Cleanup {
        fs::path root;
        ~Cleanup() { std::error_code ec; fs::remove_all(root, ec); }
    } cleanup{root};
    std::vector<::s2p::PlaneResult> results;
    std::atomic<bool> cancel{false};
    std::string report, err;
    if (!::s2p::run(source, o, root, results, report, err, cancel)) throw std::runtime_error(err);
    ::s2p::PlaneData plane;
    if (!::s2p::loadPlane(root / "plane0", plane, err)) throw std::runtime_error(err);
    const auto& ops = plane.ops.at("detect");
    require(optimized.applied && results.size() == 1 && plane.stat.size() == 3 && ops.at("detector") == "neosoma" &&
            ops.at("soma_tau_bins") == 3 && ops.at("soma_threshold") == optimized.somaThreshold &&
            !ops.contains("lccd_threshold") && ops.at("soma_crop") == false && plane.ops.at("denoise") == false,
            "Window runner uses and records the actual NeoSoma options");
    int historyRuns = 0;
    for (const auto& run : fs::directory_iterator(root / "detection_history")) {
        std::ifstream historyFile(run.path() / "run.json");
        const auto history = nlohmann::json::parse(historyFile);
        require(history.at("schema_version") == 1 && history.at("mode") == "auto-optimize" &&
                history.at("planes").at(0).at("detector") == "neosoma" && history.at("planes").at(0).at("ops") == plane.ops,
                "Auto-optimize history records the effective options and derived tau");
        ++historyRuns;
    }
    require(historyRuns == 1, "An optimized run adds one history entry");
    Masks masks;
    createMasks(plane.stat, h, w, o.extract, masks);
    for (size_t r = 0; r < plane.stat.size(); ++r)
        for (int t = 0; t < nb; ++t) {
            if (t == 118) {
                require(isnanBits(plane.F[r * nb + t]), "Missing input remains missing in F");
                continue;
            }
            double expected = 0;
            for (size_t j = 0; j < masks.cell[r].size(); ++j)
                expected += double(masks.lam[r][j]) * bins[size_t(t) * h * w + masks.cell[r][j]];
            require(std::abs(plane.F[r * nb + t] - expected) < 2e-4, "F is extracted from raw data, not the detector's matched responses");
        }
    std::puts("  PASS  full signal extraction, effective options and raw fluorescence");
}

void largeTile() {
    ::s2p::Source source;
    source.H = source.W = 656, source.T = 32, source.fs = 1;
    source.planes.resize(1);
    std::vector<std::atomic<int>> reads(size_t(source.T));
    for (auto& n : reads) n = 0;
    source.frame = [&](int t, const std::vector<int>& which, const std::vector<float*>& frames) {
        if (t < 0 || t >= source.T || which != std::vector<int>{0} || frames.size() != 1) return false;
        ++reads[size_t(t)];
        std::mt19937 gen(15497 + t);
        for (int y = 0; y < source.H; ++y)
            for (int x = 0; x < source.W; ++x) {
                // High-variance shot noise in the top-left should not outweigh coherent local
                // activity in the bottom-right. Small alternating islands avoid a global drift.
                const float sigma = y < 144 && x < 144 ? 30.f : 1.f;
                float v = 100 + sigma * normal(gen);
                if (y >= 532 && x >= 532) {
                    const int dy = (y - 532) % 16 - 8, dx = (x - 532) % 16 - 8;
                    if (dy * dy + dx * dx <= 49) v += float(8 * std::exp(-(t % 12) / 4.0));
                }
                frames[0][size_t(y) * source.W + x] = v;
            }
        return true;
    };
    ::s2p::RunOptions o;
    o.detect = options();
    o.threads = 2, o.binSize = 1, o.tau = 4, o.optimizeTrials = 1, o.optimizeBins = 24;
    ::s2p::OptimizeResult out;
    std::string err;
    std::atomic<bool> cancel{false};
    if (!::s2p::optimizeDetect(source, 0, o, out, err, cancel)) throw std::runtime_error(err);
    require(out.applied && out.cropY0 == 144 && out.cropX0 == 144 && out.cropY1 == 656 && out.cropX1 == 656,
            "Select coherent activity rather than the brightest noise tile");
    require(out.summary.find("on bins 4 .. 27 of 32") != std::string::npos, "Limit the searched bins to the requested contiguous range");
    for (const auto& n : reads) require(n == 1, "Read each source frame once");
    std::puts("  PASS  noise-aware large-field Auto-optimize tile and one input pass");
}

}  // namespace

int main() {
    try {
        const auto bins = fixture();
        SomaEvidence evidence;
        detection(bins, evidence);
        noCells();
        anisotropicRings();
        singleBurst();
        optimization(bins, evidence);
        extraction(bins);
        largeTile();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "  FAIL  %s\n", e.what());
        return 1;
    }
}
