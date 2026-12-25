// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "finite_bits.h"
#include "simd_backend.h"
#include "lccd.h"
#include "soma.h"
#include "soma_internal.h"
#include "soma_search.h"
#include "soma_features.h"
#include "soma_motion.h"
#include "soma_projection.h"
#include "s2p_opt.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <future>
#include <iterator>
#include <limits>
#include <map>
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

void noiseMads() {
#ifdef NEO2P_X86_64_SIMD
    if (!core::cpuHasAvx2Fma()) return;
    // Odd/even lengths, non-power-of-two padding, ties, constant columns and a non-unit row pitch.
    constexpr int stride = 11;
    std::mt19937 rng(501);
    std::vector<float> data(256 * stride);
    for (int i = 0; i < 256; ++i) {
        float* row = data.data() + i * stride;
        row[0] = 1.f;
        row[1] = float(i);
        for (int j = 2; j < 7; ++j) row[j] = float(int(rng() % (j * j)) - 9);
        row[7] = normal(rng);
    }
    const auto median = [](std::vector<float>& v) {
        std::sort(v.begin(), v.end());
        return float(.5 * (double(v[(v.size() - 1) / 2]) + v[v.size() / 2]));
    };
    float out[8]{};
    for (int n = 2; n <= 256; ++n) {
        core::mad8(data.data(), stride, n, out);
        for (int j = 0; j < 8; ++j) {
            std::vector<float> col;
            for (int i = 0; i < n; ++i) col.push_back(data[i * stride + j]);
            const float center = median(col);
            for (auto& v : col) v = std::abs(v - center);
            require(out[j] == median(col), "Batched MAD agrees with a full scalar sort");
        }
    }
    for (float missing : {nan, std::numeric_limits<float>::infinity()}) {
        data[255 * stride + 7] = missing;
        std::fill_n(out, 8, -1.f);
        core::mad8(data.data(), stride, 256, out);
        for (float v : out) require(v == -1.f, "Missing differences use the scalar noise estimate");
    }
    std::puts("  PASS  batched noise MAD for all supported sample counts");
#endif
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

void blockMaxDetection() {
    constexpr int side = 96, frames = 8;
    auto o = options();
    o.diameter[0] = o.diameter[1] = 12;
    const int coords[][2] = {{22, 22}, {22, 68}, {68, 22}, {68, 68}};
    std::vector<float> movie(size_t(frames) * side * side), projection(side * side);
    std::mt19937 rng(87);
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x) {
            float value = 100.f + .2f * normal(rng);
            for (const auto& center : coords) {
                const int dy = y - center[0], dx = x - center[1];
                if (dy * dy + dx * dx <= 25) value -= 25;
            }
            const size_t p = size_t(y) * side + x;
            projection[p] = value;
            for (int t = 0; t < frames; ++t) movie[size_t(t) * side * side + p] = value;
        }
    SomaEvidence e;
    std::string err;
    if (!makeSomaEvidence(movie, frames, side, side, o, e, err)) throw std::runtime_error(err);
    std::vector<SomaProjectionCandidate> dark;
    if (!findBlockMaxDarkSomas(movie, projection, e, o, {}, {}, dark, err)) throw std::runtime_error(err);
    require(std::all_of(std::begin(coords), std::end(coords),
                        [&](const auto& center) {
                            return std::any_of(dark.begin(), dark.end(), [&](const auto& f) {
                                return std::abs(f.y - center[0]) <= 2 && std::abs(f.x - center[1]) <= 2;
                            });
                        }),
            "Recover enclosed dark cells with aligned block maximum");
    auto first = dark.front();
    if (!findBlockMaxDarkSomas(movie, projection, e, o, {first.roi}, {{first.y, first.x, first.score, SomaSource::Activity}},
                               dark, err))
        throw std::runtime_error(err);
    require(std::none_of(dark.begin(), dark.end(), [&](const auto& f) { return f.y == first.y && f.x == first.x; }),
            "An existing activity mask reserves its dark center");
    require(!findBlockMaxDarkSomas(movie, {}, e, o, {}, {}, dark, err) && dark.empty(), "Reject misaligned projection");
}

void covarianceAndReview(const std::vector<float>& movie, const SomaEvidence& baseline) {
    auto o = options();
    o.somaCovarianceSeeds = true;
    SomaEvidence alternative;
    std::string err;
    if (!makeSomaEvidence(movie, nb, h, w, o, alternative, err)) throw std::runtime_error(err);
    require(alternative.meanSeeds == baseline.meanSeeds && alternative.activity == baseline.activity,
            "Covariance changes only activity center selection");
    require(alternative.activitySeeds != baseline.activitySeeds &&
                std::all_of(alternative.activitySeeds.begin(), alternative.activitySeeds.end(),
                            [](float v) { return core::finiteBits(v); }),
            "Finite covariance seeds despite a missing bin");

    constexpr int tCount = 64, side = 96;
    const size_t px = size_t(side) * side;
    std::vector<float> image(px), shifted(tCount * px);
    std::mt19937 rng(47);
    for (float& v : image) v = 100.f + normal(rng);
    for (int t = 0; t < tCount; ++t)
        for (int y = 0; y < side; ++y)
            for (int x = 0; x < side; ++x) {
                const size_t p = size_t(y) * side + x;
                const int a = std::max(0, x - 1), b = std::min(side - 1, x + 1);
                const float gradient = (image[size_t(y) * side + b] - image[size_t(y) * side + a]) / (b - a);
                shifted[size_t(t) * px + p] = float(image[p] - .25 * std::sin(2 * 3.141592653589793 * t / 16) * gradient);
            }
    constexpr int originY = 5, originX = 9;
    RoiStat roi;
    roi.ypix = {originY + 42};
    roi.xpix = {originX + 39};
    roi.lam = {1};
    const std::vector<SomaDetectionSeed> seeds = {{originY + 42, originX + 39, 0, SomaSource::Activity},
                                                  {originY + 42, originX + 39, 0, SomaSource::Bright}};
    std::vector<SomaMotionReview> out;
    if (!scoreSomaMotion(shifted, tCount, side, side, originY, originX, 12, {roi, roi}, seeds, out, err))
        throw std::runtime_error(err);
    require(out.size() == 2 && out[0].r2 > .99 && out[0].flagged() && !core::finiteBits(out[1].r2) && !out[1].flagged(),
            "Identify signed motion on activity ROI only");
    std::fill_n(shifted.begin() + 8 * px, px, nan);
    if (!scoreSomaMotion(shifted, tCount, side, side, originY, originX, 12, {roi, roi}, seeds, out, err))
        throw std::runtime_error(err);
    require(out[0].r2 > .99, "Estimate motion from the remaining finite frames");
    std::atomic<bool> cancel{true};
    require(!scoreSomaMotion(shifted, tCount, side, side, 0, 0, 12, {roi, roi}, seeds, out, err, &cancel) && out.empty(),
            "Cancellation publishes no partial review");
    std::puts("  PASS  optional covariance seeds, motion evidence and unchanged geometry");
}

void detection(const std::vector<float>& bins, SomaEvidence& evidence) {
    auto o = options();
    std::string err;
    if (!makeSomaEvidence(bins, nb, h, w, o, evidence, err)) throw std::runtime_error(err);
    constexpr int y0 = 5, x0 = 7;
    DetectOutput out;
    std::vector<SomaDetectionSeed> seeds;
    if (!detectSomaFromEvidence(bins, evidence, y0, x0, h + 13, w + 15, o, SomaPolarity::Bright, out, err, nullptr, &seeds))
        throw std::runtime_error(err);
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
    require(seeds.size() == out.stat.size() && seeds.front().source == SomaSource::Bright, "Report the anatomical seed first");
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
    // Keep only masks the size of the last ROI, so the seed report must also skip a rejected mask.
    auto limited = o;
    limited.npixNormMin = limited.npixNormMax = out.stat.back().npixNorm;
    DetectOutput filtered;
    std::vector<SomaDetectionSeed> filteredSeeds;
    if (!detectSomaFromEvidence(bins, evidence, y0, x0, h + 13, w + 15, limited, SomaPolarity::Bright, filtered, err,
                                nullptr, &filteredSeeds)) throw std::runtime_error(err);
    require(!filtered.stat.empty() && filtered.stat.size() < out.stat.size() && filteredSeeds.size() == filtered.stat.size() &&
            filteredSeeds.back().y == seeds.back().y && filteredSeeds.back().x == seeds.back().x &&
            filteredSeeds.back().source == seeds.back().source && filteredSeeds.back().score == seeds.back().score,
            "Seed coordinates, source and score follow the ROI through the statistics size filter");
    // The active cells must be detected independently of any anatomy (turn off just the mean-image proposals).
    SomaEvidence activity = evidence;
    std::fill(activity.meanSeeds.begin(), activity.meanSeeds.end(), 0.f);
    if (!detectSomaFromEvidence(bins, activity, 0, 0, h, w, o, SomaPolarity::Bright, out, err, nullptr, &seeds))
        throw std::runtime_error(err);
    require(out.stat.size() == 2 && near(out, centers[1][0], centers[1][1]) && near(out, centers[2][0], centers[2][1]),
            "Recover both activity-only cells, including the dimmer and brighter noise backgrounds");
    require(seeds.size() == 2 && seeds[0].source == SomaSource::Activity && seeds[1].source == SomaSource::Activity,
            "Identify independently validated activity seeds");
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
    constexpr int brightY = 36, brightX = 68, rowOffset = 2, colOffset = 4;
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
                const int by = y - brightY, bx = x - brightX;
                const bool bright = 64 * by * by + 25 * bx * bx <= 1600;
                const float value = 110.f + 0.3f * y + 0.5f * x + 2.f * normal(gen) +
                                    (bright ? 32.f : 0.f) - (core || band ? 32.f : 0.f);
                bins[(size_t(t) * H + y) * W + x] = y >= 15 && y < 26 && x >= 60 && x < 74 ? nan : value;
            }
    auto o = options();
    o.diameter[0] = 10, o.diameter[1] = 16;
    DetectOutput original, out;
    std::string err;
    require(DetectOptions{}.somaPolarity == SomaPolarity::Both, "Default adds dark contours after bright and active cells");
    o.somaPolarity = SomaPolarity::Auto;
    if (!detectSoma(bins, N, H, W, rowOffset, colOffset, H + rowOffset, W + colOffset, o, original, err))
        throw std::runtime_error(err);
    require(near(original, brightY + rowOffset, brightX + colOffset) && !near(original, cy + rowOffset, cx + colOffset),
            "Bright mode accepts the bright cell and skips the quiet dark core");
    SomaPolarity polarity = SomaPolarity::Both;
    SomaEvidence evidence;
    if (!makeSomaEvidence(bins, N, H, W, o, polarity, evidence, err)) throw std::runtime_error(err);
    std::vector<SomaDetectionSeed> seeds;
    const auto detectInArea = [&] {
        return detectSomaFromEvidence(bins, evidence, rowOffset, colOffset, H + rowOffset, W + colOffset, o, polarity, out, err,
                                      nullptr, &seeds);
    };
    if (!detectInArea()) throw std::runtime_error(err);
    const auto* cell = near(out, cy + rowOffset, cx + colOffset);
    require(cell && out.stat.size() == original.stat.size() + 1, "Add one quiet dark core despite an extended band and missing data");
    const auto sameMask = [](const RoiStat& a, const RoiStat& b) {
        return a.ypix == b.ypix && a.xpix == b.xpix && a.lam == b.lam;
    };
    require(std::equal(original.stat.begin(), original.stat.end(), out.stat.begin(), sameMask),
            "Both preserves the ordered bright masks and their weights");
    DetectOutput legacyBoth;
    o.somaPolarity = SomaPolarity::Both;
    if (!detectSoma(bins, N, H, W, rowOffset, colOffset, H + rowOffset, W + colOffset, o, legacyBoth, err))
        throw std::runtime_error(err);
    require(std::equal(legacyBoth.stat.begin(), legacyBoth.stat.end(), out.stat.begin(), out.stat.end(), sameMask),
            "The existing dark-core flag returns the same ordered masks and weights as Both");
    int intersection = 0;
    for (size_t i = 0; i < cell->xpix.size(); ++i) {
        const double dy = (cell->ypix[i] - rowOffset - cy) / 5., dx = (cell->xpix[i] - colOffset - cx) / 8.;
        intersection += dy * dy + dx * dx <= 1;
    }
    require(intersection >= 0.8 * (area + cell->npix - intersection), "Recover the elliptical dark core contour");
    polarity = SomaPolarity::Bright;
    if (!detectInArea()) throw std::runtime_error(err);
    require(std::equal(original.stat.begin(), original.stat.end(), out.stat.begin(), out.stat.end(), sameMask),
            "Explicit Bright agrees with the default even when the legacy dark-core flag is set");
    polarity = SomaPolarity::Both;
    o.maxRois = 1;
    if (!detectInArea()) throw std::runtime_error(err);
    require(out.stat.size() == 1 && out.limitReached && sameMask(out.stat.front(), original.stat.front()),
            "Both spends the shared ROI budget on bright candidates first");
    polarity = SomaPolarity::Dark;
    if (!detectInArea()) throw std::runtime_error(err);
    require(out.stat.size() == 1 && out.limitReached && near(out, cy + rowOffset, cx + colOffset),
            "Dark alone spends the same budget on the dark soma");
    o.maxRois = 20000;
    SomaEvidence darkEvidence;
    DetectOutput darkOnly;
    if (!makeSomaEvidence(bins, N, H, W, o, polarity, darkEvidence, err) ||
        !detectSomaFromEvidence(bins, darkEvidence, rowOffset, colOffset, H + rowOffset, W + colOffset, o, polarity, darkOnly, err))
        throw std::runtime_error(err);
    if (!detectInArea()) throw std::runtime_error(err);
    require(darkOnly.stat.size() == 1 && out.stat.size() == 1 && sameMask(darkOnly.stat.front(), out.stat.front()) &&
            darkOnly.Vcorr == original.Vcorr && darkOnly.maxProj == original.maxProj,
            "Dark-only evidence reproduces the cached dark pass and retains the activity diagnostics");
    polarity = SomaPolarity::Both;
    require(!detectSomaFromEvidence(bins, darkEvidence, 0, 0, H, W, o, polarity, out, err),
            "Reject a cache missing the requested bright maps");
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
    require(out.stat.size() == 1 && out.stat[0].med[1] == cx + colOffset && seeds.size() == 1 &&
            seeds[0].x == seedX + colOffset && seeds[0].y == cy + rowOffset && seeds[0].score == 10 &&
            seeds[0].source == SomaSource::Dark, "Report the dark seed in full-image coordinates after the mask recenters");
    allowed->assign(H * W, 0);
    (*allowed)[cy * W + seedX] = 1;
    o.area = allowed;
    if (!detectInArea()) throw std::runtime_error(err);
    require(out.stat.empty() && seeds.empty(), "The final ROI center must also lie inside the detection area");
    std::puts("  PASS  quiet dark soma, extended dark band and missing patch");
}

void darkSeedScale() {
    constexpr int side = 48, center = side / 2;
    auto o = options();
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
        if (!makeSomaEvidence(bins, frames, side, side, o, SomaPolarity::Dark, e, err)) throw std::runtime_error(err);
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
    auto polarity = SomaPolarity::Both;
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
    if (!makeSomaEvidence(bins, frames, side, side, o, polarity, e, err)) throw std::runtime_error(err);
    for (auto* map : {&e.meanSeeds, &e.activitySeeds, &e.darkSeeds}) std::fill(map->begin(), map->end(), 0.f);
    e.darkSeeds[center * side + center] = 10;
    const auto detect = [&] {
        if (!detectSomaFromEvidence(bins, e, 0, 0, side, side, o, polarity, out, err)) throw std::runtime_error(err);
    };
    detect();
    require(near(out, center, center), "Bright neighbors alone provide an apparent dark enclosure");
    for (const auto& offset : offsets) e.meanSeeds[(center + offset[0]) * side + center + offset[1]] = 10;
    detect();
    for (const auto& offset : offsets)
        require(near(out, center + offset[0], center + offset[1]), "Recover each bright cell surrounding the gap");
    require(!near(out, center, center), "Accepted bright neighbors cannot supply the dark candidate's background");
    polarity = SomaPolarity::Dark;
    detect();
    require(out.stat.size() == 1 && near(out, center, center), "Dark alone does not reserve space for bright neighbors");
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
    // An external plan supplies ordered candidates, not prevalidated masks.
    SomaActivityPlan plan;
    std::vector<SomaDetectionSeed> accepted;
    const auto apply = [&] {
        return detectSomaFromEvidence(bins, e, 2, 3, H + 4, W + 6, o, SomaPolarity::Bright, out, err,
                                      nullptr, &accepted, &plan);
    };
    require(apply() && out.stat.empty(), "Empty plans suppress the default activity peaks");
    plan.points = {{cy, cx, 1.25f}};
    require(apply() && out.stat.empty(), "Zero budget suppresses even a valid activity mask");
    plan.limit = 1;
    require(apply() && out.stat.size() == 1 && accepted.size() == 1 && accepted[0].source == SomaSource::Activity &&
                accepted[0].y == cy + 2 && accepted[0].x == cx + 3 && accepted[0].score == 1.25f,
            "Activity proposals preserve their score and use crop coordinates");
    plan.points[0].y = H;
    require(!apply() && accepted.empty() && out.stat.empty(), "Reject an activity seed outside the crop");
    plan.points[0] = {cy, cx, std::numeric_limits<float>::quiet_NaN()};
    require(!apply(), "Reject non-finite activity scores");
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

void combinedSearch(const std::vector<float>& bins) {
    std::string err;
    auto o = options();
    o.somaPolarity = SomaPolarity::Auto;
    auto input = bins;
    DetectOutput base, shifted;
    if (!detectWithMethod(input, nb, h, w, 0, 0, h, w, o, base, err)) throw std::runtime_error(err);
    require(base.somaPolarityUsed == SomaPolarity::Bright && base.stat.size() == 3, "Auto uses the bright branch in a mixed field");
    SomaSearch cached;
    require(cached.prepare(bins, nb, h, w, o, err), "Cache evidence for threshold trials");
    for (auto kind : {SomaSearch::Output::Masks, SomaSearch::Output::Scored}) {
        DetectOutput trial;
        if (!cached.detect(bins, 0, 0, h, w, o.somaThreshold, trial, err, nullptr, kind)) throw std::runtime_error(err);
        require(trial.stat.size() == base.stat.size(), "Cached threshold trials preserve the ROI count");
        for (size_t j = 0; j < trial.stat.size(); ++j) {
            const auto& r = trial.stat[j];
            const auto& ref = base.stat[j];
            require(r.ypix == ref.ypix && r.xpix == ref.xpix && r.lam == ref.lam && r.somaOutlineExtra == ref.somaOutlineExtra,
                    "Cached threshold trials preserve both contours");
            require(!core::finiteBits(r.somaMotionR2) &&
                    (kind == SomaSearch::Output::Masks ? !core::finiteBits(r.somaScore) : r.somaScore == ref.somaScore),
                    "Only compute the classifier features needed for the optimization objective");
        }
    }
    o.threads = 1;
    o.somaPolarity = SomaPolarity::Bright;
    if (!detectWithMethod(input, nb, h, w, 5, 7, h + 10, w + 12, o, shifted, err)) throw std::runtime_error(err);
    require(shifted.stat.size() == base.stat.size(), "Bright mode and full-image crop preserve candidates");
    for (size_t j = 0; j < base.stat.size(); ++j) {
        const auto& a = base.stat[j];
        const auto& b = shifted.stat[j];
        require(a.ypix.size() == b.ypix.size() && a.lam == b.lam && a.somaOutlineExtra.size() == b.somaOutlineExtra.size() &&
                a.somaScore == b.somaScore && a.somaScore > 0 && a.somaScore < 1, "Scores invariant to crop and thread count");
        for (size_t k = 0; k < a.ypix.size(); ++k)
            require(a.ypix[k] + 5 == b.ypix[k] && a.xpix[k] + 7 == b.xpix[k], "Extraction coordinates in full frame");
        for (size_t k = 0; k < a.somaOutlineExtra.size(); ++k)
            require(a.somaOutlineExtra[k][0] + 5 == b.somaOutlineExtra[k][0] &&
                    a.somaOutlineExtra[k][1] + 7 == b.somaOutlineExtra[k][1], "Outline coordinates in full frame");
    }
    o.maxRois = 1;
    require(detectWithMethod(input, nb, h, w, 0, 0, h, w, o, shifted, err) &&
            shifted.stat.size() == 1 && shifted.limitReached, "Supplemental passes respect the ROI limit");
    o.maxRois = 20000;
    o.area = std::make_shared<std::vector<uint8_t>>(size_t(h)*w);
    require(detectWithMethod(input, nb, h, w, 0, 0, h, w, o, shifted, err) && shifted.stat.empty(),
            "No pooled or annular candidates outside the detection area");
    o.area.reset();
    const std::atomic<bool> stop{true};
    require(!detectWithMethod(input, nb, h, w, 0, 0, h, w, o, shifted, err, &stop) &&
            shifted.stat.empty() && err == "Canceled", "Canceled search publishes no partial results");
    o.somaPolarity = SomaPolarity::Both;
    o.diameter[0] = o.diameter[1] = 4;
    std::vector<float> tiny(3 * 12 * 12, 42.f);
    require(detectWithMethod(tiny, 3, 12, 12, 0, 0, 12, 12, o, shifted, err) && shifted.stat.empty(),
            "Short constant input takes the base path without false detections");
    std::puts("  PASS  combined detector, crop, area, limit, cancellation and short-input fallback");
}

void darkScreen() {
    constexpr int side = 112, frames = 8;
    std::vector<float> movie(frames * side * side);
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x) {
            const double d = std::hypot(y % 28 - 14, x % 28 - 14) / 12.;
            const float mean = float(80 - 52 * std::exp(-.5 * std::pow((d - .35)/.10, 2)) - (d < .4 ? 16 : 0));
            for (int t = 0; t < frames; ++t) movie[(t * side + y) * side + x] = mean;
        }
    std::string err;
    auto o = options();
    o.diameter[0] = o.diameter[1] = 12;
    DetectOutput out;
    for (auto polarity : {SomaPolarity::Auto, SomaPolarity::Dark, SomaPolarity::Both}) {
        o.somaPolarity = polarity;
        if (!detectWithMethod(movie, frames, side, side, 3, 5, side+3, side+5, o, out, err)) throw std::runtime_error(err);
        require(out.somaPolarityUsed == (polarity == SomaPolarity::Auto ? SomaPolarity::Dark : polarity),
                "The negative ring gate selects the dark branch for a field of dark somata");
        require(!out.stat.empty(), "Dark and both modes recover masks");
        if (polarity == SomaPolarity::Both) continue;
        for (int y = 14; y < side; y += 28)
            for (int x = 14; x < side; x += 28) {
                const auto* r = near(out, y+3, x+5);
                require(r && r->somaOutlineExtra.empty() && r->lam.size() == r->xpix.size() && core::finiteBits(r->somaScore),
                        "Independent radial detection with uniform extraction and a score");
            }
    }
    o.somaPolarity = SomaPolarity::Dark;
    o.maxRois = 2;
    require(detectWithMethod(movie, frames, side, side, 0, 0, side, side, o, out, err) && out.stat.size() == 2 &&
            out.limitReached, "Dark branch honors maxRois");
    o.maxRois = 500;
    const float missing = std::numeric_limits<float>::quiet_NaN();
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x)
            for (int t = 0; t < frames; ++t)
                movie[(t * side + y) * side + x] = std::hypot(y % 28 - 14, x % 28 - 14) <= 5 ? missing : 80.f;
    require(detectWithMethod(movie, frames, side, side, 0, 0, side, side, o, out, err) && out.stat.empty(),
            "Entirely missing disks cannot create dark cells");
    std::puts("  PASS  automatic dark branch, explicit polarity overrides and missing coverage");
}

void wandContours() {
    soma::Field f{52, 56, 16, 16};
    SomaEvidence e;
    e.meanImg.resize(f.size());
    e.deviation.resize(f.size());
    constexpr int cy = 25, cx = 26;
    std::vector<size_t> disk;
    for (int y = 0; y < f.h; ++y)
        for (int x = 0; x < f.w; ++x) {
            const double dy = y - cy, dx = x - cx;
            if (dy * dy + dx * dx <= 36) disk.push_back(f.id(y, x));
            const double rho = std::hypot(dy / 5.4, (dx - 1.) / 6.2);
            const float signal = float(1. / (1. + std::exp((rho - 1.) * 14)));
            e.meanImg[f.id(y, x)] = 12 + 37 * signal;
            e.deviation[f.id(y, x)] = 3 * signal;
        }
    auto original = soma::uniform(f, disk);
    DetectOptions o;
    require(o.somaWand, "neoSoma contour refinement defaults on");
    soma::ThreadPool pool(2);
    std::vector<RoiStat> rows{original};
    std::vector<uint8_t> changed;
    auto run = [&] { return soma::refineWand(e, f, o, rows, changed, pool, nullptr); };
    require(run() == 1 && changed == std::vector<uint8_t>{1}, "Adjust a disk to a shifted soma");
    auto after = soma::pixels(rows.front(), f);
    require(after.size() == disk.size() && std::is_sorted(after.begin(), after.end()) && after != disk &&
            rows[0].med[0] == cy && rows[0].med[1] == cx && rows[0].lam == original.lam,
            "Wand keeps area, center, pixel order and uniform weights");
    require(soma::centroid(rows[0])[1] > cx, "The refined edge follows image evidence");
    soma::expand(f, o, 1, rows, nullptr, changed);
    require(rows[0].somaOutlineExtra.empty(), "Display growth does not fill a refined boundary");
    std::vector<size_t> added;
    std::set_difference(after.begin(), after.end(), disk.begin(), disk.end(), std::back_inserter(added));
    require(!added.empty(), "New boundary pixels");
    // A small neighbour ineligible for refinement still blocks a move.
    rows = {original, soma::uniform(f, {added.front()})};
    require(run() == 0 && soma::pixels(rows.front(), f) == disk, "Protect neighbouring masks");
    rows = {original};
    auto area = std::make_shared<std::vector<uint8_t>>(f.size(), 1);
    (*area)[added.front()] = 0;
    o.area = area;
    require(run() == 0 && soma::pixels(rows.front(), f) == disk, "Respect the detection area");
    o.area.reset();
    f.missing.assign(f.size(), 0);
    f.missing[added.front()] = 1;
    require(run() == 0 && soma::pixels(rows.front(), f) == disk, "Leave incomplete patches unchanged");
    f.missing.clear();
    o.somaWand = false;
    require(run() == 0 && changed.empty() && soma::pixels(rows.front(), f) == disk, "Disabled contour refinement");
    o.somaWand = true;
    for (size_t i = 0; i < disk.size(); ++i) rows[0].lam[i] = float(i + 1) / float(disk.size() * (disk.size() + 1) / 2);
    const auto weights = rows[0].lam;
    require(run() == 1 && soma::pixels(rows[0], f) == after, "Weight-independent mask refinement");
    for (size_t i = 0; i < after.size(); ++i) {
        const auto it = std::lower_bound(disk.begin(), disk.end(), after[i]);
        if (it != disk.end() && *it == after[i])
            require(rows[0].lam[i] == weights[size_t(it - disk.begin())], "Retained pixels keep their weights");
    }
    std::sort(rows[0].lam.begin(), rows[0].lam.end());
    require(rows[0].lam == weights, "Conserve all extraction weights");
    rows = {original};
    std::atomic<bool> cancel{true};
    require(soma::refineWand(e, f, o, rows, changed, pool, &cancel) == -1, "Stop requested during refinement");
    e.meanImg.assign(f.size(), 12);
    e.deviation.assign(f.size(), 0);
    require(run() == 0 && soma::pixels(rows[0], f) == disk, "No change without image evidence");

    std::vector<size_t> smallDisk;
    for (int y = 0; y < f.h; ++y)
        for (int x = 0; x < f.w; ++x) {
            const double r = std::hypot(y - cy, x - cx);
            if (r <= 3.) smallDisk.push_back(f.id(y, x));
            const float signal = float(1. / (1. + std::exp((r - 4.12) * 8)));
            e.meanImg[f.id(y, x)] = 12 + 37 * signal;
            e.deviation[f.id(y, x)] = 3 * signal;
        }
    const auto small = soma::uniform(f, smallDisk);
    rows = {small};
    require(run() == 0, "Small masks stay fixed without growth enabled");
    o.somaWandGrow = true;
    require(run() == 1, "A clear outer edge expands an undersized extraction mask");
    const auto grown = soma::pixels(rows[0], f);
    require(grown.size() > smallDisk.size() && grown.size() <= 2 * smallDisk.size() &&
            std::includes(grown.begin(), grown.end(), smallDisk.begin(), smallDisk.end()) &&
            rows[0].med[0] == small.med[0] && rows[0].med[1] == small.med[1] &&
            rows[0].lam == std::vector<float>(grown.size(), small.lam[0]),
            "Growth retains the original pixels, center and uniform extraction weights");
    added.clear();
    std::set_difference(grown.begin(), grown.end(), smallDisk.begin(), smallDisk.end(), std::back_inserter(added));
    rows = {small, soma::uniform(f, {added.front()})};
    require(run() == 0 && soma::pixels(rows[0], f) == smallDisk, "Growth cannot take a neighbour's pixels");
    rows = {small};
    area = std::make_shared<std::vector<uint8_t>>(f.size(), 1);
    (*area)[added.front()] = 0;
    o.area = area;
    require(run() == 0 && soma::pixels(rows[0], f) == smallDisk, "Growth respects the detection area");
    o.area.reset();
    rows = {soma::uniform(f, grown)};
    run();
    require(rows[0].xpix.size() == grown.size(), "An already fitted mask does not keep growing");
    rows = {small};
    e.meanImg.assign(f.size(), 12);
    e.deviation.assign(f.size(), 0);
    require(run() == 0 && soma::pixels(rows[0], f) == smallDisk, "Growth needs an image-supported outer edge");
    std::puts("  PASS  neoSoma Magic wand refinement, weights and conflict checks");
}

void geometricGrowth() {
    const soma::Field field{20, 20, 10, 10};
    std::vector<RoiStat> rows;
    rows.push_back(soma::uniform(field,{field.id(9,9)}));
    std::vector<size_t> fence;
    for (int y = 0; y < 20; ++y) fence.push_back(field.id(y,10));
    rows.push_back(soma::uniform(field,fence));
    auto o = options();
    for (auto& row : rows) row.overlap.assign(row.xpix.size(), 0);
    soma::expand(field,o,1,rows,nullptr);
    require(rows[0].somaOutlineExtra.size() > 15 && rows[1].somaOutlineExtra.empty(), "Only native small ROIs grow");
    for (auto q : rows[0].somaOutlineExtra) {
        require(q[1] < 10, "Geometric growth cannot cross a reserved footprint");
        const int dy = q[0] - 9, dx = q[1] - 9;
        require(dy * dy + dx * dx <= 25, "Geometric growth is limited to one radius");
    }
    Masks a, b;
    ExtractOptions ext;
    createMasks(rows,20,20,ext,a);
    rows[0].somaOutlineExtra.clear();
    createMasks(rows,20,20,ext,b);
    require(a.lam == b.lam && a.cell == b.cell && a.neuropil == b.neuropil, "Extra display pixels never enter extraction");
    std::puts("  PASS  geometric growth cannot affect weighted signals or neuropil");
}

void optimization(const std::vector<float>& bins) {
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
        auto input = bins;
        if (!detectWithMethod(input, nb, h, w, 0, 0, h, w, opts, det, err)) throw std::runtime_error(err);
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

// The fixture has a gap at 118. On the second plane that frame is present and has a bright transient.
void secondFrame(const std::vector<float>& frames, int t, float* out) {
    std::copy_n(frames.data() + size_t(t == 118 ? 117 : t) * h * w, h * w, out);
    if (t == 118) out[11 * w + 11] = 100000.f;
}

// Compare the manual ROI's local, threaded accumulation with a serial reference over the entire detection crop.
void manualScore(::s2p::PlaneData& plane, const std::vector<float>& frames) {
    constexpr int bin = 7, count = nb / bin - 1, y0 = 5, x0 = 8, ch = h - 2 * y0, cw = w - 2 * x0;
    constexpr int px = ch * cw;
    plane.ops["bin"] = bin;
    plane.ops["nbinned"] = count;
    plane.ops["crop"] = {y0, y0 + ch, x0, x0 + cw};
    plane.ops["detect"]["diameter"] = {12., 10.};
    // Frame 118 is present in this plane but was excluded by a joint read. Also simulate a missing bin.
    require(plane.ops.at("soma_excluded_frames") == nlohmann::json::array({118}), "Save joint frame selection");
    for (int t = 2 * bin; t < 3 * bin; ++t) plane.ops["soma_excluded_frames"].push_back(t);
    RoiStat r;
    r.ypix = {9, 9, 10, 11, 11}, r.xpix = {10, 11, 10, 10, 11};
    r.lam.assign(r.ypix.size(), 1);
    ::s2p::Source src;
    src.W = w, src.H = h, src.T = nb, src.fs = plane.fs, src.planes.resize(1);
    std::atomic<int> reads{0};
    src.frame = [&](int t, const auto&, const auto& out) {
        ++reads;
        if (t / bin == 2) return false;
        secondFrame(frames, t, out[0]);
        out[0][13 * w + 17] = nan;  // missing background pixel
        if (t != 118 && t % 3 == 1) out[0][9 * w + 10] = nan;
        return true;
    };
    std::vector<float> movie(count * px, nan), frame(h * w), mean(px), amplitude(px);
    std::vector<uint8_t> missing(px);
    for (int b = 0; b < count; ++b) {
        std::vector<float> sums(px);
        std::vector<int> n(px);
        for (int t = b * bin; t < (b + 1) * bin; ++t) {
            if (t == 118 || !src.frame(t, {0}, {frame.data()})) continue;
            for (int i = 0; i < px; ++i) {
                const float v = frame[(y0 + i / cw) * w + x0 + i % cw];
                if (core::finiteBits(v)) sums[i] += v, ++n[i];
            }
        }
        for (int i = 0; i < px; ++i) if (n[i]) movie[b * px + i] = sums[i] / float(n[i]);
    }
    for (int i = 0; i < px; ++i) {
        double sum = 0;
        int n = 0;
        float peak = std::numeric_limits<float>::lowest();
        for (int b = 0; b < count; ++b) {
            const float v = movie[b * px + i];
            if (core::finiteBits(v)) sum += v, ++n, peak = std::max(peak, v);
        }
        if (n) mean[i] = float(sum / n), amplitude[i] = peak - mean[i];
        else missing[i] = 1;
    }
    const double reference = somaPrediction(somaFeatures(r, movie, mean, amplitude, ch, cw, y0, x0, 12, 10, missing));
    const auto previous = plane.iscell;
    const auto dir = plane.dir;
    std::string err;
    std::atomic<bool> cancel{false};
    reads = 0;
    if (!::s2p::addRoi(plane, r, src, 0, err, cancel)) throw std::runtime_error(err);
    require(reads == nb, "Manual scoring shares the trace pass");
    ::s2p::PlaneData saved;
    if (!::s2p::loadPlane(dir, saved, err)) throw std::runtime_error(err);
    const auto& added = saved.stat.back();
    require(saved.F[saved.F.size() - nb + 118] > 10000, "A frame excluded from scoring still contributes to this plane's trace");
    require(added.manual && added.med[0] == 10 && added.med[1] == 10 && added.ypix == r.ypix && added.xpix == r.xpix &&
            added.lam == r.lam && added.npix == int(r.xpix.size()), "Preserve manual mask, set the center and save statistics");
    require(reference < somaScoreThreshold() && added.somaScore == reference && saved.iscell.back() == reference &&
            saved.iscell[previous.size()] == 1 && std::equal(previous.begin(), previous.end(), saved.iscell.begin()),
            "Manual score matches full bins without relabeling a low-score ROI or the existing cells");
    plane.ops["classifier"] = kBuiltinClassifier;
    if (!::s2p::addRoi(plane, r, src, 0, err, cancel)) throw std::runtime_error(err);
    Classifier cls;
    require(cls.load(kBuiltinClassifier, err, false) && cls.run({plane.stat.back()})[1] == plane.iscell.back() &&
            plane.stat.back().somaScore == reference, "Prob follows the selected Suite2p classifier, SomaScore remains separate");
    plane.ops["classifier"] = kSomaClassifier;
    plane.ops["preprocessing"]["filters"]["use_for_detection"] = true;
    if (!::s2p::addRoi(plane, r, src, 0, err, cancel)) throw std::runtime_error(err);
    require(!core::finiteBits(plane.iscell.back()) && !core::finiteBits(plane.stat.back().somaScore) &&
            plane.iscell[plane.iscell.size() - 2] == 1, "Never substitute unfiltered pixels for filtered detection bins");
    plane.ops["preprocessing"]["filters"]["use_for_detection"] = false;
    plane.ops["classifier"] = "";
    if (!::s2p::addRoi(plane, r, src, 0, err, cancel)) throw std::runtime_error(err);
    require(!core::finiteBits(plane.iscell.back()) && plane.stat.back().somaScore == reference,
            "No classifier keeps Prob unavailable even on a scored neoSoma run");
    plane.ops["classifier"] = kSomaClassifier;
    const auto skipped = plane.ops["soma_excluded_frames"];
    plane.ops["soma_excluded_frames"] = {118};
    if (!::s2p::addRoi(plane, r, src, 0, err, cancel)) throw std::runtime_error(err);
    require(!core::finiteBits(plane.iscell.back()), "A newly unreadable frame invalidates the score");
    plane.ops.erase("soma_excluded_frames");
    plane.ops["frames_read"] = nb - 1;
    if (!::s2p::addRoi(plane, r, src, 0, err, cancel)) throw std::runtime_error(err);
    require(!core::finiteBits(plane.iscell.back()), "A frame count alone cannot identify missing frames in an older run");
    plane.ops["soma_excluded_frames"] = skipped;
    r.xpix[0] = x0 - 1;
    if (!::s2p::addRoi(plane, r, src, 0, err, cancel)) throw std::runtime_error(err);
    require(!core::finiteBits(plane.iscell.back()) && !core::finiteBits(plane.stat.back().somaScore),
            "A drawing crossing the detection crop is still saved without an invalid score");
    r.xpix[0] = 10;
    plane.ops["detect"]["diameter"] = {220., 220.};
    plane.ops["detect"]["detector"] = "suite2p";
    plane.ops.erase("soma_score_model");
    plane.ops["classifier"] = kBuiltinClassifier;
    if (!::s2p::addRoi(plane, r, src, 0, err, cancel)) throw std::runtime_error(err);
    require(core::finiteBits(plane.iscell.back()) && !core::finiteBits(plane.stat.back().somaScore),
            "Suite2p manual additions allow diameters larger than neoSoma's limit");
    std::puts("  PASS  manual ROI center, scores, missing frames, one pass, label preservation and reload");
}

// Several ROIs added at once (addRois) are the ones added one by one (addRoi), byte for byte in every file: each one's
// neuropil leaves out the ROIs before it and not those after it. The recording is read once.
void addedTogether(const ::s2p::PlaneData& seed, const std::vector<float>& frames) {
    ::s2p::PlaneData base = seed;
    constexpr int bin = 7, count = nb / bin - 1;
    base.ops["bin"] = bin, base.ops["nbinned"] = count, base.ops["crop"] = {5, h - 5, 8, w - 8};
    base.ops["detect"]["diameter"] = {12., 10.};
    for (int t = 2 * bin; t < 3 * bin; ++t) base.ops["soma_excluded_frames"].push_back(t);  // (as src.frame below)
    const auto disk = [&](int y0, int x0, int r) {
        RoiStat s;
        for (int y = y0 - r; y <= y0 + r; ++y)
            for (int x = x0 - r; x <= x0 + r; ++x)
                if ((y - y0) * (y - y0) + (x - x0) * (x - x0) <= r * r) s.ypix.push_back(y), s.xpix.push_back(x), s.lam.push_back(1.f + float((x + y) % 3));
        return s;
    };
    // The second in the first's surround, the third over both, the fourth outside the detection crop (it has no score,
    // among others that have), the last on a detected cell.
    const std::vector<RoiStat> rois = {disk(48, 48, 4), disk(48, 60, 4), disk(51, 54, 5), disk(4, 50, 3), disk(centers[0][0], centers[0][1], 4)};
    ::s2p::Source src;
    src.W = w, src.H = h, src.T = nb, src.fs = base.fs, src.planes.resize(1);
    std::atomic<int> reads{0}, stopAt{-1};
    std::atomic<bool> cancel{false};
    src.frame = [&](int t, const auto&, const auto& out) {
        if (++reads == stopAt) cancel = true;
        if (t / bin == 2) return false;
        secondFrame(frames, t, out[0]);
        out[0][48 * w + 57] = nan;
        return true;
    };
    std::string err;
    const auto fresh = [&](const char* name, const std::string& classifier) {
        const auto dir = seed.dir.parent_path() / (std::string("added-") + name);
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::copy(seed.dir, dir, fs::copy_options::recursive);
        ::s2p::PlaneData p = base;
        p.dir = dir, p.ops["classifier"] = classifier;
        return p;
    };
    const auto files = [](const fs::path& dir) {
        std::map<std::string, std::string> all;
        for (const auto& e : fs::directory_iterator(dir)) {
            if (!e.is_regular_file()) continue;
            std::ifstream in(e.path(), std::ios::binary);
            all[e.path().filename().u8string()] = {std::istreambuf_iterator<char>(in), {}};
        }
        return all;
    };
    for (const std::string classifier : {std::string(kSomaClassifier), std::string(kBuiltinClassifier), std::string()}) {
        auto single = fresh("single", classifier), together = fresh("together", classifier), spilled = fresh("spilled", classifier);
        reads = 0;
        for (const auto& r : rois)
            if (!::s2p::addRoi(single, r, src, 0, err, cancel)) throw std::runtime_error(err);
        require(reads == nb * int(rois.size()), "One pass for each ROI added by itself");
        reads = 0;
        ::s2p::Progress progress;
        if (!::s2p::addRois(together, rois, src, 0, err, cancel, &progress)) throw std::runtime_error(err);
        require(reads == nb && progress.stage() == "Traces (added ROI)" && progress.done == nb, "One pass for all the ROIs added together");
        ::s2p::RoiEditTestHooks small;
        small.somaBinBytes = 256 * 1024;  // several bins at a time, not enough for the movie
        reads = 0;
        if (!::s2p::addRois(spilled, rois, src, 0, err, cancel, nullptr, &small)) throw std::runtime_error(err);
        require(reads == nb, "One pass even with temporary neoSoma bins");
        const auto expected = files(single.dir);
        require(expected.count("F.npy") && expected.count("stat.npy") && expected.count("iscell.npy"), "The added ROIs' files");
        require(files(together.dir) == expected && files(spilled.dir) == expected, "ROIs added together give the files of the ROIs added one by one");
        const size_t n = seed.stat.size();
        require(together.stat.size() == n + rois.size() && !core::finiteBits(together.stat[n + 3].somaScore) &&
                core::finiteBits(together.stat[n].somaScore) && core::finiteBits(together.stat[n + 4].somaScore), "Scores among ROIs without one");
        ::s2p::PlaneData saved;
        if (!::s2p::loadPlane(together.dir, saved, err)) throw std::runtime_error(err);
        require(saved.stat.size() == n + rois.size() && saved.F.size() == saved.stat.size() * size_t(nb) && saved.iscell.size() == saved.stat.size() * 2,
                "As many rows as ROIs in every file");
        // (the order does matter here: the same ROI has another neuropil when it comes first)
        auto alone = fresh("alone", classifier);
        if (!::s2p::addRoi(alone, rois[1], src, 0, err, cancel)) throw std::runtime_error(err);
        require(!std::equal(alone.Fneu.end() - nb, alone.Fneu.end(), together.Fneu.begin() + std::ptrdiff_t((n + 1) * nb),
                            [](float a, float b) { return std::memcmp(&a, &b, sizeof a) == 0; }), "The fixture's ROIs are in one another's surround");
    }
    // Canceled while it reads: nothing written, the plane as it was
    auto stopped = fresh("stopped", kSomaClassifier);
    const auto before = files(stopped.dir);
    // Reject the whole batch before reading if a later drawing is invalid.
    auto invalid = rois;
    invalid.back().xpix.back() = w;
    reads = 0;
    require(!::s2p::addRois(stopped, invalid, src, 0, err, cancel) && reads == 0 && files(stopped.dir) == before,
            "An invalid last ROI must not leave the earlier ones on disk");
    auto changed = src;
    ++changed.W;
    require(!::s2p::addRois(stopped, rois, changed, 0, err, cancel) && reads == 0 && files(stopped.dir) == before,
            "A changed recording must not be read into the original plane's frame buffer");
    auto missing = src;
    missing.frame = [](int, const auto&, const auto&) { return false; };
    require(!::s2p::addRois(stopped, rois, missing, 0, err, cancel) && files(stopped.dir) == before,
            "A recording that cannot be read must not leave empty traces on disk");
    reads = 0, stopAt = nb / 2;
    require(!::s2p::addRois(stopped, rois, src, 0, err, cancel) && err == "Canceled" && stopped.stat.size() == seed.stat.size() &&
            stopped.F.size() == seed.F.size() && files(stopped.dir) == before, "Canceled: no ROI added");
    ::s2p::RoiEditTestHooks small;
    small.somaBinBytes = 1;
    reads = 0, cancel = false;
    require(!::s2p::addRois(stopped, rois, src, 0, err, cancel, nullptr, &small) && err == "Canceled" &&
            stopped.stat.size() == seed.stat.size() && files(stopped.dir) == before, "Canceled with temporary bins: no ROI added");
    std::puts("  PASS  ROIs added together: one pass even with temporary bins, the files of the ROIs added one by one, canceled whole");
}

void extraction(const std::vector<float>& bins) {
    ::s2p::Source source;
    source.W = w, source.H = h, source.T = nb, source.fs = 4;
    source.planes.resize(2);
    source.frame = [&](int t, const std::vector<int>& which, const std::vector<float*>& frames) {
        if (t < 0 || t >= nb || which.size() != frames.size()) return false;
        if (t == 118 && std::find(which.begin(), which.end(), 0) != which.end()) return false;
        for (float* f : frames) secondFrame(bins, t, f);
        return true;
    };
    ::s2p::RunOptions o;
    o.detect = options();
    o.classifier = kSomaClassifier;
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
    require(optimized.applied && results.size() == 2 && plane.stat.size() == 3 && ops.at("detector") == "neosoma" &&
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
    require(plane.ops.at("classifier") == kSomaClassifier && ops.at("soma_polarity") == "both" &&
            ops.at("soma_wand") == true && plane.ops.at("soma_wand") == true && plane.ops.at("soma_wand_changed") >= 0 &&
            plane.ops.at("soma_polarity_used") == "both" && plane.ops.at("soma_score_default_cut") == somaScoreThreshold() &&
            plane.ops.at("soma_score_model").get<std::string>().find("neurofinder-") == 0,
            "Classifier, score model, cutoff and the default polarity are recorded");
    Classifier cls;
    require(cls.load(kSomaClassifier, err, false) && cls.usesSoma && cls.run(plane.stat) == plane.iscell,
            "Initial labels and detection scores survive saving and loading");
    require(cls.load(kBuiltinClassifier, err, false) && !cls.usesSoma && !cls.keys.empty(),
            "The same classifier object switches back to Suite2p");
    for (size_t i = 0; i < plane.stat.size(); ++i) {
        const double score = plane.stat[i].somaScore;
        require(core::finiteBits(score) && score == plane.iscell[2*i+1] &&
                plane.iscell[2*i] == (score >= somaScoreThreshold()), "Classifier uses the detected score");
    }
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
    ::s2p::PlaneData second;
    if (!::s2p::loadPlane(root / "plane1", second, err)) throw std::runtime_error(err);
    require(second.stat.size() == plane.stat.size() && core::finiteBits(second.F[118]), "Only plane 0 lacks frame 118");
    addedTogether(second, bins);
    manualScore(second, bins);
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
        noiseMads();
        const auto bins = fixture();
        SomaEvidence evidence;
        detection(bins, evidence);
        covarianceAndReview(bins,evidence);
        blockMaxDetection();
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
        combinedSearch(bins);
        darkScreen();
        geometricGrowth();
        wandContours();
        optimization(bins);
        extraction(bins);
        largeTile();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "  FAIL  %s\n", e.what());
        return 1;
    }
}
