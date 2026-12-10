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

void quietDarkCore() {
    constexpr int H = 80, W = 96, N = 32, cy = 22, cx = 26;
    std::vector<float> bins(size_t(N) * H * W);
    std::mt19937 gen(12);
    int area = 0;
    for (int t = 0; t < N; ++t)
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                const double dy = (y - cy) / 5., dx = (x - cx) / 8.;
                const bool core = dy * dy + dx * dx <= 1;
                if (!t && core) ++area;
                const bool band = std::abs(y - 56) <= 3;
                const float value = 110.f + 0.3f * y + 0.5f * x + 2.f * normal(gen) - (core || band ? 32.f : 0.f);
                bins[(size_t(t) * H + y) * W + x] = y >= 15 && y < 26 && x >= 60 && x < 74 ? nan : value;
            }
    auto o = options();
    o.diameter[0] = 10, o.diameter[1] = 16;
    DetectOutput original, out;
    std::string err;
    if (!detectSoma(bins, N, H, W, 0, 0, H, W, o, original, err)) throw std::runtime_error(err);
    require(!near(original, cy, cx), "Quiet dark core absent with the default polarity");
    constexpr int rowOffset = 2, colOffset = 4;
    o.somaDarkCores = true;
    SomaEvidence evidence;
    if (!makeSomaEvidence(bins, N, H, W, o, evidence, err)) throw std::runtime_error(err);
    const auto detectInArea = [&] {
        return detectSomaFromEvidence(bins, evidence, rowOffset, colOffset, H + rowOffset, W + colOffset, o, out, err);
    };
    if (!detectInArea()) throw std::runtime_error(err);
    const auto* cell = near(out, cy + rowOffset, cx + colOffset);
    require(cell && out.stat.size() == original.stat.size() + 1, "Add one quiet dark core despite an extended band and missing data");
    int intersection = 0;
    for (size_t i = 0; i < cell->xpix.size(); ++i) {
        const double dy = (cell->ypix[i] - rowOffset - cy) / 5., dx = (cell->xpix[i] - colOffset - cx) / 8.;
        intersection += dy * dy + dx * dx <= 1;
    }
    require(intersection >= 0.8 * (area + cell->npix - intersection), "Recover the elliptical dark core contour");
    auto allowed = std::make_shared<std::vector<uint8_t>>(H * W, 0);
    o.area = allowed;
    for (int y = cy - 2; y <= cy + 2; ++y)
        for (int x = cx - 2; x <= cx + 2; ++x) (*allowed)[y * W + x] = 1;
    if (!detectInArea()) throw std::runtime_error(err);
    require(out.stat.size() == 1 && near(out, cy + rowOffset, cx + colOffset),
            "A dark core can be seeded inside a defined area on a cropped movie");
    for (auto& pixel : *allowed) pixel = !pixel;
    if (!detectInArea()) throw std::runtime_error(err);
    require(!near(out, cy + rowOffset, cx + colOffset), "Exclude dark cores centered outside the defined area");
    allowed->pop_back();
    require(!detectInArea() && err.find("mask") != std::string::npos, "Reject a mismatched detection area");
    // The seed is inside the polygon, but the fitted mask recenters one pixel outside it.
    o.area.reset();
    for (auto* map : {&evidence.meanSeeds, &evidence.activitySeeds, &evidence.darkSeeds})
        std::fill(map->begin(), map->end(), 0.f);
    constexpr int seedX = cx + 1;
    evidence.darkSeeds[cy * W + seedX] = 10;
    if (!detectInArea()) throw std::runtime_error(err);
    require(out.stat.size() == 1 && out.stat[0].med[1] == cx + colOffset, "The dark mask recenters away from the seed");
    allowed->assign(H * W, 0);
    (*allowed)[cy * W + seedX] = 1;
    o.area = allowed;
    if (!detectInArea()) throw std::runtime_error(err);
    require(out.stat.empty(), "The final ROI center must also lie inside the detection area");
    std::puts("  PASS  quiet dark soma, extended dark band and missing patch");
}

void darkSeedScale() {
    constexpr int side = 48, center = side / 2;
    auto o = options();
    o.somaDarkCores = true;
    o.diameter[0] = o.diameter[1] = 10;
    const auto score = [&](int frames) {
        std::vector<float> bins(size_t(frames) * side * side);
        for (int y = 0; y < side; ++y)
            for (int x = 0; x < side; ++x) {
                const int dy = y - center, dx = x - center;
                const double texture = 3 * std::sin(0.37 * x) + 4 * std::cos(0.27 * y) + 2 * std::cos(0.35 * (x + y));
                const float mean = 100.f + std::round(float(texture)) - (dy * dy + dx * dx <= 16 ? 24.f : 0.f);
                const bool missing = dx >= 5 && dx <= 10 && std::abs(dy) <= 5;
                for (int t = 0; t < frames; ++t)
                    bins[(size_t(t) * side + y) * side + x] = missing ? nan : mean + (t % 2 ? 1.f : -1.f);
            }
        SomaEvidence e;
        std::string err;
        if (!makeSomaEvidence(bins, frames, side, side, o, e, err)) throw std::runtime_error(err);
        float peak = 0;
        for (int y = center - 2; y <= center + 2; ++y)
            for (int x = center - 2; x <= center + 2; ++x) peak = std::max(peak, e.darkSeeds[y * side + x]);
        return peak;
    };
    const float shortScore = score(16), longScore = score(64);
    std::printf("  repeated dark core: spatial Z %.2f and %.2f\n", shortScore, longScore);
    require(shortScore > o.somaThreshold && std::abs(shortScore - longScore) < 0.01f * shortScore,
            "Dark seed spatial Z stays on the same scale when identical observations are repeated");
}

void darkBackgroundExclusion() {
    constexpr int side = 64, center = side / 2, frames = 16;
    constexpr int offsets[][2] = {{0, 14}, {12, 7}, {12, -7}, {0, -14}, {-12, -7}, {-12, 7}};
    auto o = options();
    o.somaDarkCores = true;
    o.diameter[0] = o.diameter[1] = 16;
    std::vector<float> bins(size_t(frames) * side * side);
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x) {
            bool bright = false;
            for (const auto& offset : offsets) {
                const int dy = y - center - offset[0], dx = x - center - offset[1];
                if (dy * dy + dx * dx <= 64) bright = true;
            }
            for (int t = 0; t < frames; ++t)
                bins[(size_t(t) * side + y) * side + x] = (bright ? 140.f : 100.f) + (t % 2 ? 1.f : -1.f);
        }
    SomaEvidence e;
    DetectOutput out;
    std::string err;
    if (!makeSomaEvidence(bins, frames, side, side, o, e, err)) throw std::runtime_error(err);
    for (auto* map : {&e.meanSeeds, &e.activitySeeds, &e.darkSeeds}) std::fill(map->begin(), map->end(), 0.f);
    e.darkSeeds[center * side + center] = 10;
    const auto detect = [&] {
        if (!detectSomaFromEvidence(bins, e, 0, 0, side, side, o, out, err)) throw std::runtime_error(err);
    };
    detect();
    require(near(out, center, center), "Bright neighbors alone provide an apparent dark enclosure");
    for (const auto& offset : offsets) e.meanSeeds[(center + offset[0]) * side + center + offset[1]] = 10;
    detect();
    for (const auto& offset : offsets)
        require(near(out, center + offset[0], center + offset[1]), "Recover each bright cell surrounding the gap");
    require(!near(out, center, center), "Accepted bright neighbors cannot supply the dark candidate's background");
}

void slopingBackground() {
    constexpr int H = 80, W = 96, N = 48;
    constexpr int cells[][2] = {{20, 22}, {23, 67}, {52, 30}, {57, 69}};
    auto o = options();
    std::mt19937 gen(1502);
    std::vector<float> bins(size_t(N) * H * W);
    for (int t = 0; t < N; ++t)
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                float value = 100 + 1.7f * x + 0.8f * y + 3 * normal(gen);
                for (const auto& c : cells) {
                    const int dy = y - c[0], dx = x - c[1], d2 = dy * dy + dx * dx;
                    if (d2 <= 49 && d2 >= 9) value += 9;
                }
                bins[(size_t(t) * H + y) * W + x] = value;
            }
    DetectOutput out;
    std::string err;
    if (!detectSoma(bins, N, H, W, 0, 0, H, W, o, out, err)) throw std::runtime_error(err);
    int recovered = 0;
    for (const auto& c : cells) {
        const auto* r = near(out, c[0], c[1]);
        if (!r) continue;
        int hit = 0;
        for (size_t i = 0; i < r->ypix.size(); ++i) {
            const int dy = r->ypix[i] - c[0], dx = r->xpix[i] - c[1], d2 = dy * dy + dx * dx;
            hit += d2 >= 9 && d2 <= 49;
        }
        // A radius-7 disc has 149 pixels, including 25 nuclear pixels.
        recovered += double(hit) / (124 + r->ypix.size() - hit) >= 0.75;
    }
    std::printf("  sloping background: %d/4 rings with IoU >= 0.75, %zu masks\n", recovered, out.stat.size());
    require(recovered == 4, "Retain both flanks of a dim ring on sloping neuropil");
}

void slopingBackgroundOffset() {
    constexpr int side = 43, center = side / 2, frames = 128;
    constexpr float dc = 1 << 26;
    auto o = options();
    std::vector<float> movie(frames * side * side);
    for (bool keepOffset : {false, true}) {
        for (int y = 0; y < side; ++y)
            for (int x = 0; x < side; ++x) {
                const int dy = y - center, dx = x - center, r2 = dy * dy + dx * dx;
                // Quantize once at the high DC level so both inputs have identical spatial contrasts.
                const float observed = float(double(dc) + (7.0 / 16) * (dy + dx) + (r2 >= 9 && r2 <= 49 ? 12 : 0));
                movie[y * side + x] = keepOffset ? observed : observed - dc;
            }
        for (int t = 1; t < frames; ++t)
            std::copy_n(movie.begin(), side * side, movie.begin() + t * side * side);
        SomaEvidence e;
        DetectOutput out;
        std::string err;
        if (!makeSomaEvidence(movie, frames, side, side, o, e, err)) throw std::runtime_error(err);
        // Hold the seed fixed to exercise just the contour's guarded slope fit.
        std::fill(e.meanSeeds.begin(), e.meanSeeds.end(), 0.f);
        e.meanSeeds[center * side + center] = float(o.somaThreshold + 1);
        if (!detectSomaFromEvidence(movie, e, 0, 0, side, side, o, out, err)) throw std::runtime_error(err);
        require(out.stat.size() == 1, "Recover the fixed ring on both DC backgrounds");
        const auto& roi = out.stat.front();
        require(roi.xpix.size() == 124, "A DC offset must preserve the fitted ring area");
        for (size_t i = 0; i < roi.xpix.size(); ++i) {
            const int dy = roi.ypix[i] - center, dx = roi.xpix[i] - center, r2 = dy * dy + dx * dx;
            require(r2 >= 9 && r2 <= 49, "A DC offset must preserve the fitted ring pixels");
        }
    }
    std::puts("  PASS  planar background fit with a large DC offset");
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
    // Neither weak proposal can pass the configured threshold on its own.
    // Together they nominate the centre, where the original bins still have
    // to support an activity mask and a coherent transient.
    std::fill(e.activitySeeds.begin(), e.activitySeeds.end(), 0.f);
    const size_t p = size_t(cy) * W + cx;
    e.activitySeeds[p] = 2;
    if (!detectSomaFromEvidence(bins, e, 0, 0, H, W, o, out, err)) throw std::runtime_error(err);
    require(out.stat.empty(), "An isolated sub-threshold activity peak is insufficient");
    e.meanSeeds[p] = 2;
    if (!detectSomaFromEvidence(bins, e, 0, 0, H, W, o, out, err)) throw std::runtime_error(err);
    require(out.stat.size() == 1 && near(out, cy, cx), "Two weak, co-located proposals recover the active soma");
    std::puts("  PASS  single-burst activity without anatomy");
}

void changingPixelCoverage() {
    constexpr int side = 48, center = 24, bins = 150;
    auto o = options();
    for (bool active : {false, true}) {
        std::mt19937 gen(1000);
        std::vector<float> movie(size_t(bins) * side * side);
        for (int t = 0; t < bins; ++t)
            for (int y = 0; y < side; ++y)
                for (int x = 0; x < side; ++x) {
                    const int dy = y - center, dx = x - center;
                    const bool inCell = dx * dx + dy * dy <= 49;
                    float v = 150 + 3 * dx + 2 * normal(gen);
                    if (active && inCell && t >= 30) v += float(2.0 * std::exp(-((t - 30) % 49) / 3.0));
                    if (inCell && t >= 60 && t < 66 && (active ? dx > 0 : dx < 0)) v = nan;
                    movie[(size_t(t) * side + y) * side + x] = v;
                }
        SomaEvidence e;
        DetectOutput out;
        std::string err;
        if (!makeSomaEvidence(movie, bins, side, side, o, e, err)) throw std::runtime_error(err);
        if (active) {
            if (!detectSomaFromEvidence(movie, e, 0, 0, side, side, o, out, err)) throw std::runtime_error(err);
            require(near(out, center, center), "Recover activity when brighter pixels disappear");
            continue;
        }
        // Force the quiet candidate through to the split-trace check, even if
        // seeding already rejects it.
        std::fill(e.meanSeeds.begin(), e.meanSeeds.end(), 0.f);
        std::fill(e.activitySeeds.begin(), e.activitySeeds.end(), 0.f);
        e.activitySeeds[size_t(center) * side + center] = 10;
        for (int y = 0; y < side; ++y)
            for (int x = 0; x < side; ++x) {
                const int dy = y - center, dx = x - center;
                e.activity[size_t(y) * side + x] = dx * dx + dy * dy <= 49 ? 1.f : 0.f;
            }
        if (!detectSomaFromEvidence(movie, e, 0, 0, side, side, o, out, err)) throw std::runtime_error(err);
        require(out.stat.empty(), "A change in the sampled pixels' brightness must not validate a quiet activity candidate");
    }
    std::puts("  PASS  split-trace validation with changing pixel coverage");
}

void localizeTransient() {
    constexpr int side = 40, center = 20, bins = 160;
    std::mt19937 gen(351);
    std::vector<float> movie(size_t(bins) * side * side);
    for (int t = 0; t < bins; ++t)
        for (int y = 0; y < side; ++y)
            for (int x = 0; x < side; ++x) {
                const int dy = y - center, dx = x - center;
                const double signal = dy * dy + dx * dx <= 16 ? 12 * std::exp(-(t % 23) / 3.0) : 0;
                movie[(size_t(t) * side + y) * side + x] = float(100 + 2 * normal(gen) + signal);
            }
    auto o = options();
    SomaEvidence e;
    DetectOutput out;
    std::string err;
    if (!makeSomaEvidence(movie, bins, side, side, o, e, err)) throw std::runtime_error(err);
    // A deliberately broad spatial proposal includes an inactive margin.
    std::fill(e.meanSeeds.begin(), e.meanSeeds.end(), 0.f);
    std::fill(e.activitySeeds.begin(), e.activitySeeds.end(), 0.f);
    e.activitySeeds[size_t(center) * side + center] = 10;
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x) {
            const int dy = y - center, dx = x - center;
            e.activity[size_t(y) * side + x] = dy * dy + dx * dx <= 49 ? 1.f : 0.f;
        }
    if (!detectSomaFromEvidence(movie, e, 0, 0, side, side, o, out, err)) throw std::runtime_error(err);
    require(out.stat.size() == 1, "Recover the coherent core of the activity proposal");
    const auto& roi = out.stat.front();
    int hit = 0;
    for (size_t i = 0; i < roi.ypix.size(); ++i) {
        const int dy = roi.ypix[i] - center, dx = roi.xpix[i] - center;
        hit += dy * dy + dx * dx <= 16;
    }
    require(double(hit) / (49 + roi.xpix.size() - hit) >= 0.65, "Localize the transient within the broad proposal");
    std::puts("  PASS  transient localization within a broad activity proposal");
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
        quietDarkCore();
        darkSeedScale();
        darkBackgroundExclusion();
        slopingBackground();
        slopingBackgroundOffset();
        singleBurst();
        changingPixelCoverage();
        localizeTransient();
        optimization(bins, evidence);
        extraction(bins);
        largeTile();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "  FAIL  %s\n", e.what());
        return 1;
    }
}
