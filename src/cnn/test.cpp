// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "cnn/select.h"
#include "cnn/refine.h"
#include "cnn/gpu.h"
#include "cnn/fit.h"
#include "cnn/cell_fit.h"
#include "cnn/classifier.h"
#include "cnn/scale.h"
#include "cnn/detector.h"
#include "cnn/max11.h"
#include "cnn/residual_decode.h"
#include "cnn/residual_match.h"
#include "cnn/residual_math.h"
#include "cnn/residual_mean.h"
#include "cnn/residual_model.h"
#include "cnn/residual_scalar.h"
#include "soma_scales.h"
#include "s2p_select.h"
#include "detect.h"
#include "finite_bits.h"
#include "motion_correct.h"
#include "npy.h"
#include "lccd.h"
#include "s2p_shared.h"
#include "s2p_run.h"
#include "signal_settings.h"
#include "quick_config.h"
#include "run_path.h"
#include "stat_io.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>
#include <stdexcept>
#include <thread>

namespace {
using namespace neo2p;
using namespace neo2p::cnn;
namespace fs = std::filesystem;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void projections() {
    float sums[] = {36.f, 18.f, 0.f, 15.f};
    const int invalid[] = {0, 1, 7, 2};
    binMean(sums, 4, 7, invalid);
    require(sums[0] == 5.142857074737549f && sums[1] == 3.f && !core::finiteBits(sums[2]) && sums[3] == 3.f,
            "binned mean rounding or validity");
    sums[0] = 36.f;
    binMean(sums, 1, 7, nullptr);
    require(sums[0] == 5.142857074737549f, "fully observed binned mean");
    constexpr int h = 37, w = 45, bins = 23;
    std::vector<float> movie(bins * h * w);
    for (int t = 0; t < bins; ++t)
        for (int i = 0; i < h * w; ++i)
            movie[t * h * w + i] = i % 101 + t * (1.f + (i % 7) * .5f);
    movie[w] = std::numeric_limits<float>::quiet_NaN();
    for (int t = 0; t < bins; ++t) movie[t * h * w + 8] = movie[w];
    ThreadPool serial(1), parallel(3);
    Image a, b;
    std::string err;
    auto copy = movie;
    std::atomic<bool> stop{true};
    require(!project(movie, bins, h, w, a, serial, &stop, err) && err == "Canceled", "cancellation");
    require(!project(movie, 1, h, w, a, serial, nullptr, err), "one bin");
    require(!project(movie, bins, h, w + 1, a, serial, nullptr, err), "bad dimensions");
    require(project(movie, bins, h, w, a, serial, nullptr, err), "serial projection");
    require(project(copy, bins, h, w, b, parallel, nullptr, err), "parallel projection");
    require(a.input == b.input && a.input.size() == h * w * inputs, "unstable input");
    require(a.missing[8] && !a.missing[w] && a.maximum[8] == 0.f, "missing pixels");
    require(a.mean[0] == 11 && a.maximum[0] == 22 && std::abs(a.deviation[0] - std::sqrt(44.)) < 1.e-9,
            "raw moments");
    for (const auto x : a.input) require(core::finiteBits(x) && std::abs(x) <= 6.f, "normalization");
    for (float level : {0.f, 42.f, 1024.25f, -57.1f}) {
        std::fill(movie.begin(), movie.end(), level);
        require(project(movie, bins, h, w, a, parallel, nullptr, err), "constant movie");
        for (const auto x : a.input) require(x == 0, "constant projection");
    }
    require(core::finiteBits(model().net[2].outline.b[pixels - 1]), "unreadable model");
}

constexpr int height = 53, columns = 89, frames = 37;
std::vector<float> synthetic() {
    std::vector<float> movie(frames * height * columns);
    const int cells[][3] = {{3, 41, 3}, {28, 10, 4}, {21, 58, 5}, {35, 60, 4}, {40, 78, 5}};
    std::uint32_t seed = 96054;
    for (int t = 0; t < frames; ++t) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < columns; ++x) {
                seed = seed * 1664525u + 1013904223u;
                double v = 155 + .2 * x - .1 * y + 14 * (double(seed >> 8) / 16777216. - .5);
                for (const auto& cell : cells) {
                    const double dy = y - cell[0], dx = x - cell[1], r = cell[2];
                    const double z = std::max(0., std::sin(.5 * t + cell[0]));
                    v += (31 + 65 * std::pow(z, 6)) * std::exp(-(dx * dx + dy * dy) / (2 * r * r));
                }
                movie[(t * height + y) * columns + x] = float(v);
            }
        }
    }
    return movie;
}

void network() {
    ThreadPool pool(3);
    auto movie = synthetic();
    Image image;
    std::string err;
    auto engine = cpu();
    DetectOptions options;
    require(project(movie, frames, height, columns, image, pool, nullptr, err), "synthetic input");
    Prediction full, split;
    require(predict(image, options, *engine, full, pool, nullptr, err), "single tile");
    require(predict(image, options, *engine, split, pool, nullptr, err, 56), "tile boundary");
    require(full.peaks.size() >= 5 && full.peaks.size() == split.peaks.size(), "peak count");
    for (size_t i = 0; i < full.heat.size(); ++i)
        require(std::abs(full.heat[i] - split.heat[i]) < .00002f, "centre probability at tile boundary");
    for (size_t i = 0; i < full.peaks.size(); ++i) {
        const auto& a = full.peaks[i];
        const auto b = std::find_if(split.peaks.begin(), split.peaks.end(), [&](const auto& p) {
            return p.y == a.y && p.x == a.x;
        });
        require(b != split.peaks.end(), "missing peak at tile boundary");
        for (int j = 0; j < pixels; ++j)
            require(std::abs(int(a.mask[j]) - int(b->mask[j])) <= 1, "outline at tile boundary");
    }
    Selection choices;
    require(select(image, full, choices, pool, nullptr, err), "ranking");
    require(choices.picked.size() == 5, "synthetic count");
    auto counts = choices.counts;
    std::sort(counts.begin(), counts.end());
    require((counts[3] + counts[4]) / 2 == int(choices.picked.size()), "median budget");
    for (size_t i = 1; i < choices.picked.size(); ++i)
        require(choices.picked[i - 1].score >= choices.picked[i].score, "rank order");
    Selection expanded;
    require(select(image, full, expanded, pool, nullptr, err, true) && expanded.picked.size() == 8 &&
            expanded.counts == choices.counts, "review budget");
    for (size_t i = 0; i < choices.picked.size(); ++i)
        require(choices.picked[i].index == expanded.picked[i].index && choices.picked[i].score == expanded.picked[i].score,
                "preserve review ranking");
    Prediction empty;
    empty.peaks.push_back({0, 0, .98f, 255, {}});
    empty.peaks[0].mask[0] = 255;  // no predicted foreground in the image
    require(select(image, empty, choices, pool, nullptr, err) && choices.picked.empty(), "empty border mask");
    empty.peaks.clear();
    require(select(image, empty, choices, pool, nullptr, err) && choices.picked.empty(), "no peaks");
    std::atomic<bool> halted{true};
    require(!predict(image, options, *engine, split, pool, &halted, err) && err == "Canceled", "stop inference");
    require(split.peaks.size() == full.peaks.size(), "partial inference on cancellation");
    std::printf("synthetic image: %zu centres, best (%d, %d) %.6f\n", full.peaks.size(), full.peaks[0].y,
                full.peaks[0].x, full.peaks[0].center);
}

// Drive the real tile, outline and ranking code without running thousands of
// synthetic cells through the convolutions. Channel 0 supplies the centre logit.
void denseField() {
    struct Grid : Backend {
        const std::string& name() const override {
            static const std::string id = "grid";
            return id;
        }
        bool forward(const float* input, int h, int w, const cnn::Member& net, int, float* output,
                     ThreadPool&, Cancel, std::string&) override {
            int c = 0;
            for (int j = 1; j < width; ++j)
                if (std::abs(net.maps.w[j][0]) > std::abs(net.maps.w[c][0])) c = j;
            for (int i = 0; i < h * w; ++i)
                output[i * width + c] = (input[i * inputs] - net.maps.b[0]) / net.maps.w[c][0];
            return true;
        }
    } grid;
    // Each tile alone exceeds the old 2,200-peak ceiling. All peaks tie,
    // so a global row-major order must be restored across all five tiles.
    constexpr int tile = 192, h = tile, w = 5 * tile, count = (h / 4) * (w / 4);
    Image im;
    im.h = h;
    im.w = w;
    im.mean.resize(h * w);
    im.deviation.resize(h * w);
    im.missing.resize(h * w);
    im.input.resize(h * w * inputs);
    for (int i = 0; i < h * w; ++i)
        im.input[i * inputs] = (i / w % 4 == 2 && i % 4 == 2) ? 8.f : -8.f;
    ThreadPool pool(3);
    std::string err;
    Prediction pred;
    DetectOptions o;
    o.maxRois = 100;  // only applies after ranking
    require(predict(im, o, grid, pred, pool, nullptr, err, tile), "dense field prediction");
    require(pred.peaks.size() == count, "dense field lost peaks before ranking");
    for (int i = 0; i < count; ++i) {
        auto& p = pred.peaks[i];
        require(p.y == 4 * (i / (w / 4)) + 2 && p.x == 4 * (i % (w / 4)) + 2, "dense peak order");
        // The mock latent is not a trained outline. Supply one valid pixel per peak.
        p.mask.fill(0);
        p.mask[pixels / 2] = p.foreground = 255;
    }
    Selection selection;
    require(select(im, pred, selection, pool, nullptr, err) && selection.picked.size() == count,
            "dense field lost ROIs during ranking");
}

void refinement() {
    ThreadPool pool(3);
    DetectOptions options;
    Image im;
    im.h = im.w = 41;
    im.mean.resize(im.h * im.w);
    im.deviation.resize(im.mean.size());
    im.missing.assign(im.mean.size(), 0);
    Proposal disk;
    disk.y = disk.x = 20;
    const auto ellipse = [&](int shift, double rx, double ry) {
        for (int k = 0; k < pixels; ++k) {
            const int y = k / side - radius, x = k % side - radius;
            const int pos = (disk.y + y) * im.w + disk.x + x;
            im.mean[pos] = (x - shift) * (x - shift) / (rx * rx) + y * y / (ry * ry) <= 1 ? 50 : 5;
            im.deviation[pos] = im.mean[pos] * .3;
        }
    };
    ellipse(1, 6, 4);
    for (int k = 0; k < pixels; ++k) {
        const int y = k / side - radius, x = k % side - radius;
        disk.mask[k] = uint8_t(std::clamp(77. + 35. * (5.3 - std::hypot(y, x)), 0., 255.));
    }
    const auto area = [](const Proposal& p) {
        return std::count_if(p.mask.begin(), p.mask.end(), [](int v) { return v >= maskThreshold; });
    };
    std::vector<Proposal> test{disk};
    require(refine(im, test, options, pool, nullptr) == 1, "wand signal");
    const auto& fitted = test.front();
    require(area(disk) == area(fitted) && disk.mask != fitted.mask && fitted.mask[pixels / 2] >= maskThreshold,
            "preserve area and centre");
    int added = 0;
    while (added < pixels && (disk.mask[added] >= maskThreshold || fitted.mask[added] < maskThreshold)) ++added;
    require(added < pixels, "new boundary pixel");
    Proposal neighbour;
    neighbour.y = disk.y + added / side - radius;
    neighbour.x = disk.x + added % side - radius;
    neighbour.mask[pixels / 2] = 255;
    for (bool reverse : {false, true}) {
        test = {disk, neighbour};
        if (reverse) std::reverse(test.begin(), test.end());
        require(refine(im, test, options, pool, nullptr) == 0 && test[reverse ? 1 : 0].mask == disk.mask,
                "never move into a neighbour");
    }
    options.maxRois = 1;
    test = {disk, neighbour};
    require(refine(im, test, options, pool, nullptr) == 0 && test.front().mask == disk.mask,
            "respect neighbours beyond the output limit");
    Proposal distant = neighbour;
    distant.x = distant.y = 0;
    test = {distant, disk};
    require(refine(im, test, options, pool, nullptr) == 0 && test.back().mask == disk.mask,
            "do not count or change masks beyond the limit");
    options.maxRois = DetectOptions{}.maxRois;
    test = {disk, disk};
    require(refine(im, test, options, pool, nullptr) == 0, "simultaneous claims on the same pixel");
    test = {disk};
    auto region = std::make_shared<std::vector<uint8_t>>(im.mean.size(), 1);
    const int pos = neighbour.y * im.w + neighbour.x;
    (*region)[pos] = 0;
    options.area = region;
    require(refine(im, test, options, pool, nullptr) == 0, "avoid extending beyond the detection area");
    options.area.reset();
    im.missing[pos] = 1;
    require(refine(im, test, options, pool, nullptr) == 0, "missing data");
    im.missing[pos] = 0;
    test[0].x = radius - 1;
    require(refine(im, test, options, pool, nullptr) == 0, "truncated patch");
    // For a broader signal displaced to the right, the 0.25 wand should
    // extend beyond the original five-pixel radius on that side only.
    ellipse(2, 8, 6);
    test = {disk};
    require(refine(im, test, options, pool, nullptr) == 1 && area(test.front()) == area(disk) &&
            test.front().mask[pixels / 2 + 6] >= maskThreshold && test.front().mask[pixels / 2 - 6] < maskThreshold,
            "follow the displaced signal at the horizontal boundary");
    test = {disk};
    std::fill(im.mean.begin(), im.mean.end(), 3.);
    std::fill(im.deviation.begin(), im.deviation.end(), 0.);
    require(refine(im, test, options, pool, nullptr) == 0 && test[0].mask == disk.mask, "flat image");
    const std::atomic<bool> stop{true};
    require(refine(im, test, options, pool, &stop) < 0, "cancel refinement");
}

void scaleCoordinates() {
    Image src, grid;
    src.h = 3;
    src.w = 5;
    for (int i = 0; i < 15; ++i) {
        src.mean.push_back(3 * i);
        src.deviation.push_back(6 * i);
        src.missing.push_back(i == 0);
        for (int c = 0; c < inputs; ++c) src.input.push_back(float(3 * i + c));
    }
    DetectOptions o, scaled;
    o.cnnExtraCandidates = true;
    auto area = std::make_shared<std::vector<uint8_t>>(15);
    (*area)[7] = 1;
    o.area = area;
    std::string err;
    ThreadPool pool(2);
    std::atomic<bool> cancel{true};
    require(!resample(src, o, 3., grid, scaled, pool, &cancel, err) && err == "Canceled", "cancel resampling");
    require(resample(src, o, 3., grid, scaled, pool, nullptr, err), "resample projection");
    require(grid.h == 9 && grid.w == 15 && !scaled.cnnExtraCandidates && o.cnnExtraCandidates,
            "independent supplemental grid");
    const int k = 4 * grid.w + 7;
    require(grid.mean[k] == 21 && grid.deviation[k] == 42 && grid.input[(k + 1) * inputs + 3] == 25 &&
            grid.input.front() == 0 && grid.mean.back() == 42, "interpolation or channel order");
    require(grid.missing[0] && !grid.missing[k] && (*scaled.area)[k] && !(*scaled.area)[k + 2] &&
            std::count(scaled.area->begin(), scaled.area->end(), uint8_t(1)) == 9, "nearest masks");
    Proposal p;
    p.y = 4;
    p.x = 7;
    p.mask.fill(255);
    p.mask[radius * side + radius + 3] = 194;
    const auto q = toNative(p, grid, src);
    require(q.y == 1 && q.x == 2 && q.mask[radius * side + radius + 1] == 194 &&
            !q.mask.front() && !q.mask.back(), "native mask position or zero padding");
    const auto back = toNative(q, src, grid);
    require(back.y == p.y && back.x == p.x && back.mask[radius * side + radius + 3] == 194,
            "reverse mapping");
}

void scaleCandidates() {
    const auto row = [](int x, int n, int cx, double score) {
        RoiStat r;
        r.med[0] = 12;
        r.med[1] = cx;
        r.somaScore = r.cnnScore = score;
        for (int i = 0; i < n; ++i) {
            r.ypix.push_back(12);
            r.xpix.push_back(x + i);
            r.overlap.push_back(0);
        }
        return r;
    };
    DetectOptions o;
    o.maxOverlap = .5;
    const auto merge = [&](const std::atomic<bool>* stop = nullptr) {
        DetectOutput d;
        d.stat.push_back(row(20, 10, 24, .2));
        d.found = 1;
        soma::ScalePasses passes;
        passes[0] = {row(28, 2, 28, .99),    // center distance = 4
                     row(26, 10, 30, .98),   // IoU = .25
                     row(28, 4, 31, .97),    // half of smaller mask
                     row(28, 10, 32, .80), row(48, 10, 52, .75),
                     row(64, 5, 66, .29)};
        passes[1] = {row(48, 10, 52, .9), row(28, 10, 32, .80)};
        std::string err;
        require(soma::appendScales(d, passes, 20, 64, 5, 10, o, err, stop) == !stop, "scale merge");
        if (stop) require(err == "Canceled", "scale cancellation");
        return d;
    };
    auto d = merge();
    require(d.stat.size() == 3 && d.found == 3 && !d.limitReached && d.scaleCandidates[0] == 1 &&
            d.scaleCandidates[1] == 1 && !d.stat[0].somaDiameterOffset && d.stat[1].somaDiameterOffset == 15 &&
            d.stat[2].somaDiameterOffset == -15 && d.stat[1].cnnScore == .9, "scale order or deduplication");
    require(std::count(d.stat[0].overlap.begin(), d.stat[0].overlap.end(), 1) == 0 &&
            d.stat[2].overlap[0] && d.stat[2].overlap[1] && !d.stat[2].overlap[2], "primary pixels lost");
    const std::vector<double> labels{1., .5, 0., .9, 1., .8};
    require(::s2p::curation::inRange(d.stat, labels, ::s2p::curation::Scale, -15., -15., 0) == std::vector<int>({2}) &&
            ::s2p::curation::inRange(d.stat, labels, ::s2p::curation::Scale, 15., 15., 1) == std::vector<int>({1}),
            "scale offsets remain available in the ordinary Cell label groups");
    o.maxOverlap = .19;
    require(merge().stat.size() == 2, "aggregate overlap");
    o.maxOverlap = .5;
    o.maxRois = 2;
    d = merge();
    require(d.limitReached && d.stat.size() == 2 && d.stat.back().somaDiameterOffset == 15, "shared ROI budget");
    o.maxRois = 100;
    o.method = DetectMethod::NeoSomaCnn;
    require(merge().stat.size() == 4, "CNN score is distinct from soma classification");
    std::atomic<bool> stop{true};
    require(merge(&stop).stat.size() == 1, "canceled scale merge");
}

// Matching the diameter (DetectOptions::cnnMatchDiameter). The expected values come from references outside
// this program: exact integer oracles for the interpolation and the mask restoration, and the Python reference
// resampler of the diameter study.

// 64-bit FNV-1a of int32 indices, little-endian.
std::uint64_t fnv(const std::vector<int>& values) {
    std::uint64_t h = 0xCBF29CE484222325ull;
    for (const int v : values)
        for (int b = 0; b < 4; ++b) h = (h ^ ((std::uint32_t(v) >> (8 * b)) & 0xFFu)) * 0x100000001B3ull;
    return h;
}

// Exact integer weights of the parent's interpolation oracle (coordination grid_probe.py): output i of m takes
// source pixel j with max(0, 2 max(n, m) - |(2i + 1) n - (2j + 1) m|), pixels beyond an edge folded onto it.
std::vector<std::vector<std::pair<int, long long>>> integerTaps(int n, int m) {
    const long long r = 2LL * std::max(n, m);
    std::vector<std::vector<std::pair<int, long long>>> taps(m);
    std::vector<long long> w(n);
    for (int i = 0; i < m; ++i) {
        std::fill(w.begin(), w.end(), 0);
        for (int j = -n; j < 2 * n; ++j) {
            const long long d = r - std::llabs((2LL * i + 1) * n - (2LL * j + 1) * m);
            if (d > 0) w[std::clamp(j, 0, n - 1)] += d;
        }
        for (int j = 0; j < n; ++j)
            if (w[j]) taps[i].push_back({j, w[j]});
    }
    return taps;
}

// One frame by those weights: the exact integer sum over the product of the weight sums, as float.
std::vector<float> integerResample(const std::vector<int>& a, int h, int w, int t, int u) {
    const auto ty = integerTaps(h, t), tx = integerTaps(w, u);
    std::vector<long long> across(size_t(h) * u), sx(u, 0), sy(t, 0);
    for (int x = 0; x < u; ++x)
        for (const auto& [k, v] : tx[x]) sx[x] += v;
    for (int y = 0; y < t; ++y)
        for (const auto& [j, v] : ty[y]) sy[y] += v;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < u; ++x) {
            long long sum = 0;
            for (const auto& [k, v] : tx[x]) sum += a[size_t(y) * w + k] * v;
            across[size_t(y) * u + x] = sum;
        }
    std::vector<float> out(size_t(t) * u);
    for (int y = 0; y < t; ++y)
        for (int x = 0; x < u; ++x) {
            long long sum = 0;
            for (const auto& [j, v] : ty[y]) sum += v * across[size_t(j) * u + x];
            out[size_t(y) * u + x] = float(double(sum) / double(sy[y] * sx[x]));
        }
    return out;
}

// grid_probe.py make(h, w): constant, ramp, checkerboard, a hash and five isolated values.
std::vector<int> probeFrames(int h, int w) {
    std::vector<int> v(size_t(5) * h * w, 0);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const size_t k = size_t(y) * w + x, n = size_t(h) * w;
            v[k] = 601;
            v[n + k] = 3 * y + x;
            v[2 * n + k] = (y % 2) ^ (x % 2);
            v[3 * n + k] = (613 * y + 421 * x + 71) % 4096;
        }
    for (const auto& [y, x] : {std::pair{0, 0}, {0, w - 1}, {h - 1, w - 1}, {h - 1, 0}, {h / 2, w / 2}})
        v[size_t(4) * h * w + size_t(y) * w + x] = 4000;
    return v;
}

// Every bin interpolated, all in memory at once: what the bounded path has to reproduce.
std::vector<float> resampled(const std::vector<float>& movie, int bins, int h, int w, int gh, int gw) {
    const Resampler to(h, w, gh, gw);
    std::vector<float> out(size_t(bins) * gh * gw);
    for (int t = 0; t < bins; ++t) to.image(movie.data() + size_t(t) * h * w, out.data() + size_t(t) * gh * gw);
    return out;
}

void matchArithmetic() {
    const auto factor = [](double dy, double dx) {
        const double d[2] = {dy, dx};
        return matchFactor(d);
    };
    auto m = factor(12, 12);
    require(matchUsable(m) && m.bypass && m.applied == 1 && m.requested == 1 && !m.clamped, "native diameter");
    // The 5% band is on the factor 12 / d: from 12 / 1.05 = 11.43 px to 12 / 0.95 = 12.63 px.
    for (const double d : {11.5, 11.43, 12.6, 12.63})
        require(factor(d, d).bypass && factor(d, d).applied == 1, "inside the bypass band");
    for (const double d : {11.4, 11.42, 12.64, 12.7})
        require(!factor(d, d).bypass && factor(d, d).applied == 12 / d, "outside the bypass band");
    m = factor(6, 24);
    require(m.diameter == 12 && m.bypass, "geometric mean of an anisotropic diameter");
    m = factor(8, 9);
    require(m.diameter == std::sqrt(72.) && m.applied == 12 / std::sqrt(72.) && !m.clamped, "anisotropic factor");
    m = factor(2, 2);
    require(m.requested == 6 && m.applied == 3 && m.clamped, "upper limit");
    m = factor(30, 30);
    require(m.requested == .4 && m.applied == .5 && m.clamped, "lower limit");
    require(factor(4, 4).applied == 3 && !factor(4, 4).clamped && factor(24, 24).applied == .5 &&
            !factor(24, 24).clamped, "limits themselves are not clamped");
    m = factor(1e-200, 1e-200);
    require(!matchUsable(m) && m.diameter == 0, "a diameter whose product underflows has no finite factor");
    m = factor(1e-100, 1e-100);
    require(matchUsable(m) && m.applied == 3 && m.clamped, "tiny but representable diameter");
    require(matchSize(53, 1.5) == 80 && matchSize(89, 1.5) == 134 && matchSize(111, 1.5) == 167 &&
            matchSize(193, .5) == 97 && matchSize(3, .5) == 2 && matchSize(1, .4) == 0 &&
            matchSize(matchMaxSide, 1.5) == 0, "matched sizes round half up");
    // The bins held, with the one before them, stay within 256 MiB, in whole rounds of the threads.
    require(matchBins(12, 5000, 1536, 1536) == 24 && matchBins(12, 5000, 534, 486) == 48 &&
            matchBins(12, 20, 534, 486) == 20 && matchBins(36, 5000, 1536, 1536) == 27 && matchBins(1, 5000, 80, 134) == 4 &&
            matchBins(0, 1, 1, 1) == 1, "bins held at a time");
    // Two bins at the least: up to 5792 x 5792 px they are within 256 MiB, beyond it only they are held.
    for (const int side : {5000, 5792, 5793, 6000, 40000})
        for (const int bins : {2, 300, 5000}) {
            const auto held = matchBins(12, bins, side, side);
            require(held == 1 && (uint64_t(8) * side * side <= matchBuffer) == (side <= 5792), "two bins at the least");
        }
    // 5000 bins of 512 x 512 px at factor 3 would take 43.9 GiB. Only the native bins grow with their number.
    const auto brief = matchMemory(600, 512, 512, 3, 12), lasting = matchMemory(5000, 512, 512, 3, 12);
    require(lasting.movie == uint64_t(4) * 5000 * 512 * 512 && lasting.projection == brief.projection &&
            lasting.inference == brief.inference, "memory apart from the native bins does not depend on their number");
    require(lasting.projection > matchBuffer && lasting.projection < (uint64_t(1) << 30) &&
            lasting.inference > (uint64_t(1) << 29) && lasting.inference < (uint64_t(3) << 29), "memory estimate");
    // The supplemental grids are those of the run, from the native size: 1.18 times the rounded base grid can be a
    // pixel less. At the upper limit the larger pass is on the base grid, and is skipped.
    const auto inference = [](int h, int w, double factor, double side) {
        const auto pixels = [&](double f) { return uint64_t(matchSize(h, f)) * matchSize(w, f); };
        const double large = std::max(side, factor);
        return 25 * uint64_t(h) * w + imageBytes * (pixels(factor) + pixels(side)) +
               predictBytes(matchSize(h, large), matchSize(w, large));
    };
    for (const auto& [h, w] : {std::pair{356, 324}, {357, 325}, {355, 324}, {111, 137}, {53, 89}, {512, 512}}) {
        require(matchMemory(322, h, w, 1.5, 12).inference == inference(h, w, 1.5, 1.5 * 1.18), "enlarged supplemental grid");
        require(matchMemory(322, h, w, 3, 12).inference == inference(h, w, 3, 3 * .87), "supplemental grid below the limit");
        require(matchMemory(322, h, w, .5, 12).inference == inference(h, w, .5, .5 * 1.18), "shrunk supplemental grid");
    }
    require(matchMemoryError(5000, 512, 512, 3, 12, uint64_t(1) << 30).empty(), "memory that fits");
    const auto error = matchMemoryError(5000, 512, 512, 3, 12, uint64_t(1) << 28);
    require(error.find("(512 x 512 px at factor 3)") != std::string::npos &&
            error.find("the binned movie (4.88 GiB, 5000 bins)") != std::string::npos &&
            error.find("About 0.25 GiB is available") != std::string::npos, "memory error states the amounts");
    // A short movie frees less than the inference takes.
    require(!matchMemoryError(2, 512, 512, 3, 12, lasting.projection).empty(), "inference after a short movie");
    require(matchMemory(1 << 30, 1 << 20, 1 << 20, 1, 1).movie == ~uint64_t(0) &&
            !matchMemoryError(1 << 30, 1 << 20, 1 << 20, 1, 1, uint64_t(1) << 40).empty(), "bytes beyond 64 bits");
}

void matchResampling() {
    // diameter.py resample (bilinear, CPU) of bins 10 + 3t + 0.7y - 0.45x + 0.05yx, 2 x 7 x 5.
    constexpr int bins = 2, h = 7, w = 5;
    std::vector<float> source(bins * h * w);
    for (int t = 0; t < bins; ++t)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) source[(t * h + y) * w + x] = float(10 + 3 * t + .7 * y - .45 * x + .05 * y * x);
    const float shrunk[] = {10.160676956176758f, 9.466666221618652f, 8.772656440734863f, 11.326250076293945f,
                            10.763999938964844f, 10.201749801635742f, 12.648750305175781f, 12.236000061035156f,
                            11.823250770568848f, 13.814323425292969f, 13.533333778381348f, 13.252344131469727f,
                            13.160677909851074f, 12.466667175292969f, 11.772656440734863f, 14.326250076293945f,
                            13.76400089263916f, 13.201749801635742f, 15.648750305175781f, 15.236001014709473f,
                            14.823250770568848f, 16.81432342529297f, 16.533334732055664f, 16.252344131469727f};
    const float enlarged[] = {
        10.0f, 9.803125381469727f, 9.521875381469727f, 9.240625381469727f, 8.959375381469727f, 8.678125381469727f, 8.39687442779541f, 8.199999809265137f,
        10.318181991577148f, 10.131250381469727f, 9.864204406738281f, 9.597159385681152f, 9.330114364624023f, 9.063068389892578f, 8.796022415161133f, 8.609090805053711f,
        10.763635635375977f, 10.590624809265137f, 10.343465805053711f, 10.096306800842285f, 9.84914779663086f, 9.601988792419434f, 9.354829788208008f, 9.181818962097168f,
        11.209090232849121f, 11.050000190734863f, 10.82272720336914f, 10.595455169677734f, 10.368182182312012f, 10.140909194946289f, 9.913637161254883f, 9.754546165466309f,
        11.654544830322266f, 11.509374618530273f, 11.30198860168457f, 11.094602584838867f, 10.887216567993164f, 10.679828643798828f, 10.472444534301758f, 10.327272415161133f,
        12.100000381469727f, 11.96875f, 11.78125f, 11.59375f, 11.40625f, 11.21875f, 11.03125f, 10.899999618530273f,
        12.545455932617188f, 12.428125381469727f, 12.26051139831543f, 12.092897415161133f, 11.925284385681152f, 11.757670402526855f, 11.590057373046875f, 11.47272777557373f,
        12.990909576416016f, 12.887500762939453f, 12.739773750305176f, 12.592046737670898f, 12.444318771362305f, 12.296591758728027f, 12.148863792419434f, 12.045455932617188f,
        13.43636417388916f, 13.34687614440918f, 13.219034194946289f, 13.091194152832031f, 12.96335220336914f, 12.835512161254883f, 12.707670211791992f, 12.618181228637695f,
        13.881818771362305f, 13.80625057220459f, 13.698295593261719f, 13.590341567993164f, 13.482386589050293f, 13.374431610107422f, 13.266477584838867f, 13.190909385681152f,
        14.19999885559082f, 14.134374618530273f, 14.040624618530273f, 13.946874618530273f, 13.853124618530273f, 13.759374618530273f, 13.665624618530273f, 13.600000381469727f,
        13.0f, 12.803125381469727f, 12.521875381469727f, 12.240625381469727f, 11.959375381469727f, 11.678125381469727f, 11.39687442779541f, 11.19999885559082f,
        13.318181991577148f, 13.131250381469727f, 12.864204406738281f, 12.597159385681152f, 12.330114364624023f, 12.063068389892578f, 11.796022415161133f, 11.609090805053711f,
        13.763635635375977f, 13.590625762939453f, 13.343465805053711f, 13.096306800842285f, 12.84914779663086f, 12.601988792419434f, 12.354829788208008f, 12.181818962097168f,
        14.209091186523438f, 14.049999237060547f, 13.822728157043457f, 13.595455169677734f, 13.368182182312012f, 13.140909194946289f, 12.913637161254883f, 12.754546165466309f,
        14.654545783996582f, 14.509374618530273f, 14.30198860168457f, 14.094602584838867f, 13.887216567993164f, 13.679828643798828f, 13.472443580627441f, 13.327272415161133f,
        15.100000381469727f, 14.96875f, 14.78125f, 14.59375f, 14.40625f, 14.21875f, 14.03125f, 13.899999618530273f,
        15.545455932617188f, 15.42812442779541f, 15.26051139831543f, 15.092897415161133f, 14.925283432006836f, 14.757669448852539f, 14.590056419372559f, 14.47272777557373f,
        15.990910530090332f, 15.887499809265137f, 15.73977279663086f, 15.592046737670898f, 15.444318771362305f, 15.296591758728027f, 15.148863792419434f, 15.045455932617188f,
        16.436363220214844f, 16.346874237060547f, 16.219032287597656f, 16.09119415283203f, 15.963353157043457f, 15.835512161254883f, 15.707672119140625f, 15.618181228637695f,
        16.881818771362305f, 16.806249618530273f, 16.69829559326172f, 16.590341567993164f, 16.48238754272461f, 16.374431610107422f, 16.2664794921875f, 16.19091033935547f,
        17.200000762939453f, 17.134374618530273f, 17.040624618530273f, 16.946874618530273f, 16.853124618530273f, 16.759374618530273f, 16.665626525878906f, 16.600000381469727f};
    auto movie = resampled(source, bins, h, w, 4, 3);
    require(std::equal(movie.begin(), movie.end(), std::begin(shrunk), std::end(shrunk)), "Python reference, shrink");
    movie = resampled(source, bins, h, w, 11, 8);
    require(std::equal(movie.begin(), movie.end(), std::begin(enlarged), std::end(enlarged)), "Python reference, enlarge");
    require(resampled(source, bins, h, w, h, w) == source, "same size");
    // A non-finite sample is left out: x = 0 has only column 0 under it at twice the size, x = 1 only column 1.
    movie.assign(4 * 4, 0.f);
    for (int y = 0; y < 4; ++y) {
        movie[y * 4] = std::numeric_limits<float>::quiet_NaN();
        for (int x = 1; x < 4; ++x) movie[y * 4 + x] = float(7 * y + x);
    }
    const auto columns0 = movie;
    movie = resampled(movie, 1, 4, 4, 4, 8);
    for (int y = 0; y < 4; ++y)
        require(!core::finiteBits(movie[y * 8]) && movie[y * 8 + 1] == columns0[y * 4 + 1] &&
                core::finiteBits(movie[y * 8 + 2]), "missing samples left out of the weights");
    // The parent's exact integer oracle over odd, even and non-square sizes for every diameter it lists.
    // Samples of coordination grid_oracle.json check this copy of the oracle exactly.
    struct Sample { int h, w, d, y, x; float v[5]; };
    const Sample samples[] = {
        {111, 137, 24, 28, 34, {601.f, 235.98638916015625f, .4999958574771881f, 1584.219970703125f, 505.2453308105469f}},
        {111, 137, 24, 55, 68, {601.f, 463.5346374511719f, .46875f, 1299.277099609375f, 1016.5106811523438f}},
        {111, 137, 8, 83, 103, {601.f, 233.33251953125f, .667475700378418f, 1113.99267578125f, 2669.90283203125f}},
        {195, 210, 15, 1, 1, {601.f, 5.666666507720947f, .4861111044883728f, 1535.8333740234375f, 0.f}},
        {195, 210, 15, 78, 84, {601.f, 397.9038391113281f, .5320512652397156f, 1759.3525390625f, 1153.84619140625f}},
        {195, 210, 10, 117, 126, {601.f, 397.1666564941406f, .4305555522441864f, 1557.3333740234375f, 2138.888916015625f}},
        {193, 207, 6, 1, 1, {601.f, 1.f, .375f, 329.5f, 2250.f}}};
    double worst = 0;
    for (const auto& [sh, sw] : {std::pair{193, 207}, {195, 210}, {111, 137}}) {
        const auto frames = probeFrames(sh, sw);
        for (const int d : {24, 15, 12, 10, 8, 6, 4}) {
            const int t = matchSize(sh, 12. / d), u = matchSize(sw, 12. / d);
            require(t == (2 * sh * 12 + d) / (2 * d) && u == (2 * sw * 12 + d) / (2 * d), "oracle grid");
            movie = resampled({frames.begin(), frames.end()}, 5, sh, sw, t, u);
            for (int f = 0; f < 5; ++f) {
                const std::vector<int> frame(frames.begin() + size_t(f) * sh * sw, frames.begin() + size_t(f + 1) * sh * sw);
                const auto exact = integerResample(frame, sh, sw, t, u);
                for (const auto& s : samples)
                    if (s.h == sh && s.w == sw && s.d == d)
                        require(exact[size_t(s.y) * u + s.x] == s.v[f], "copy of the integer oracle");
                for (size_t k = 0; k < exact.size(); ++k)
                    worst = std::max(worst, double(std::abs(movie[size_t(f) * t * u + k] - exact[k])));
                if (d == 12)
                    require(std::equal(exact.begin(), exact.end(), frame.begin()) &&
                            std::equal(exact.begin(), exact.end(), movie.begin() + size_t(f) * t * u), "unit factor");
            }
        }
    }
    // Float rounding only: a few units in the last place of the largest value (4096).
    std::printf("diameter matching: largest difference from the integer oracle %.3g\n", worst);
    require(worst <= 16 * 4096. / (1 << 23), "agreement with the integer oracle");
}

// Equal bit for bit, which operator== is not for a missing value.
template<class T> bool sameBytes(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(T));
}

// The projection of bins interpolated a few at a time against that of the whole interpolated movie.
void matchProjection() {
    auto movie = synthetic();
    auto holes = movie;
    const float gap = std::numeric_limits<float>::quiet_NaN();
    for (size_t i = 0; i < holes.size(); i += 97) holes[i] = i % 2 ? gap : -std::numeric_limits<float>::infinity();
    for (int t = 0; t < frames; ++t) {
        auto* bin = holes.data() + size_t(t) * height * columns;
        for (int y = 0; y < height; ++y) bin[y * columns + 30] = bin[y * columns + 31] = gap;  // no data at any time
        if (t != 20) std::fill_n(bin, columns, gap);                                           // an edge in one bin only
        if (t < 5) std::fill_n(bin + (height - 1) * columns, columns, gap);                    // the other from bin 5
    }
    ThreadPool serial(1), pool(3), many(8);
    std::string err;
    struct Case { int gh, gw, bins; };
    // Factors .5, just outside the 5% band on both sides, 1.5 (two or three bins too), an anisotropic one and 3.
    const Case cases[] = {{27, 45, frames}, {50, 84, frames}, {56, 94, frames}, {80, 134, frames}, {80, 134, 2},
                          {80, 134, 3}, {75, 126, frames}, {159, 267, frames}, {1, 1, frames}, {3, 700, 9}};
    for (const auto& c : cases) {
        for (const auto* source : {&movie, &holes}) {
            const Resampler to(height, columns, c.gh, c.gw);
            // Any division of an image into rows gives the same samples.
            std::vector<float> all(size_t(c.gh) * c.gw), parts(all.size());
            to.image(source->data(), all.data());
            for (const int step : {1, 7, 32}) {
                for (int y = 0; y < c.gh; y += step)
                    to.rows(source->data(), y, std::min(y + step, c.gh), parts.data() + size_t(y) * c.gw);
                require(sameBytes(all, parts), "rows of an interpolated image");
            }
            auto whole = resampled(*source, c.bins, height, columns, c.gh, c.gw);
            Image a;
            require(project(whole, c.bins, c.gh, c.gw, a, pool, nullptr, err), "projection of the whole movie");
            for (const int held : {1, 2, 5, 36, 37, 50}) {
                for (auto* threads : {&serial, &pool, &many}) {
                    std::vector<std::atomic<int>> reads(c.bins);
                    Image b;
                    require(project([&](int t, float* dst) {
                                        ++reads[t];
                                        to.image(source->data() + size_t(t) * height * columns, dst);
                                    }, c.bins, c.gh, c.gw, held, b, *threads, nullptr, err), "bounded projection");
                    require(a.h == b.h && a.w == b.w && sameBytes(a.input, b.input) && sameBytes(a.mean, b.mean) &&
                            sameBytes(a.deviation, b.deviation) && sameBytes(a.maximum, b.maximum) &&
                            a.missing == b.missing, "bounded projection equals the whole one");
                    for (const auto& n : reads) require(n == 3, "three passes over the bins");
                }
            }
        }
    }
    // Cancellation and failure in each pass.
    const Resampler to(height, columns, 80, 134);
    const auto kept = movie;
    for (const int stop : {0, 1, frames, frames + 1, 2 * frames, 2 * frames + 1, 3 * frames}) {
        for (const bool fail : {false, true}) {
            if (fail && !stop) continue;
            std::atomic<bool> canceled{!stop};
            std::atomic<int> reads{0};
            Image b;
            const auto read = [&](int t, float* dst) {
                if (++reads == stop) {
                    if (fail) throw std::bad_alloc();
                    canceled = true;
                }
                to.image(movie.data() + size_t(t) * height * columns, dst);
            };
            bool thrown = false, done = false;
            try {
                done = project(read, frames, 80, 134, 5, b, pool, &canceled, err);
            } catch (const std::bad_alloc&) {
                thrown = true;
            }
            require(!done && thrown == fail && (fail || err == "Canceled") && reads <= stop + 5 && movie == kept,
                    "a stopped projection reads no further than its run");
        }
    }
    const auto none = [](int, float*) {};
    Image b;
    require(!project(none, 1, 80, 134, 5, b, pool, nullptr, err) && !project(none, frames, 0, 134, 5, b, pool, nullptr, err) &&
            !project(none, frames, 80, 134, 0, b, pool, nullptr, err) &&
            !project(none, frames, 1 << 20, 1 << 20, 1, b, pool, nullptr, err), "invalid bounded projection");
}

// The parent's exact tent oracle for the masks (coordination patch_probe.py render), Light cases.
void matchMasks() {
    const char* hex =
        "54501781d8062529bc2dcbda1473140017434b3b39ff7237e1e1e98a022b375e48a8042821ca840098eaa89830e16d3144e42242cd24a9fda72bb08b6c8674c9d9f25faeab470c1fe1c6d2331f26cc3997cd9117b2be4ec40797250714e9b5ea48c6fe4b530f945a27c5eb260e1c24c95c44c86cd9648f25ff8cdeb003b9ae8a80ae19749ee4cb989257a3b722f136cabccd126cdd715447a2abecc3c3e2e36991efda4afd2d46601768438b42f74d232e8b7a49920c0bad961c66e4541caf8e3430308b781995814cd4f94af18a5ca0dc1d54ab7b3cf29ade558529d25cba129e139b389fe1bc4c88a0867b302a4167995ff8db70c03530c10ea744199e84b8041ad15267ff97acb1f64c9b78b457c42b3228b6b24f23041028c7038eaaf018302e84ecdcbb773e92bfb88646189f8ae8bc395d98acd613ad03ed1000b263edd0a0c395d7689007ffd56851f28acea1952d15959eed2ac333fe2c7980928c95e4464806c145a062a8f44cd2235539dc6c2f519f5145994b3cca51b413ec7f2f6fa262b3dfa8258dcb28ccd8cd19aa1fe2024a3f57c338156d02f36230ff03f0c8a87f046ba471793e762f92a20e27395bdb2ad8323f71b3d6067dc07cb2b0e4a736e2049229a515a81d4f07bfd02a69df6eb8793cdb8454ba884ec9a693c5e5728b1b2ce1acf62ddc62dad860245646e0c39ea694d6f7141921558ebd036e9d8c87b7fcf05ead3460425889f47d17ac3c63be0272c7b73ed657f4d3db6227d60684117055d73bb644f594f12141a3ed9909d55f7a4f916dbfe3f9514da07529b19eddfade8badf15a64535b8fba49a4f3c31491bce19be8f5389fccbc74627ff71c1215c24e55c5c10ac100a8171c7e69";
    std::array<std::uint8_t, pixels> field{}, ellipse{};
    for (int k = 0; k < pixels; ++k) field[k] = std::uint8_t(std::stoi(std::string(hex + 2 * k, 2), nullptr, 16));
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x) {
            const double yy = y - (side - 1) * .5, xx = x - (side - 1) * .5;
            const bool inside = (yy / 8.25) * (yy / 8.25) + (xx / 7.5) * (xx / 7.5) <= 1;
            ellipse[y * side + x] = inside && !(yy >= 1 && xx >= 0 && xx < 2) ? 255 : 0;
        }
    struct Case { const char* name; int h, w, gh, gw, y, x; bool field; size_t n; std::uint64_t digest; int cy, cx; };
    const Case cases[] = {{"half", 128, 160, 64, 80, 32, 40, false, 717, 6770436065469886468ULL, 64, 80},
                          {"odd-pair", 101, 133, 83, 109, 40, 46, true, 755, 3797494488593739465ULL, 49, 56},
                          {"near-edge", 51, 76, 77, 114, 0, 2, false, 24, 17676740352125898457ULL, 0, 1},
                          {"upscale", 51, 76, 153, 228, 84, 80, false, 21, 13245920352384436819ULL, 28, 26},
                          {"one", 111, 101, 111, 101, 42, 32, true, 429, 3422647324658442983ULL, 42, 32}};
    for (const auto& c : cases) {
        Proposal p;
        p.y = c.y;
        p.x = c.x;
        p.mask = c.field ? field : ellipse;
        const auto m = warp(p, c.gh, c.gw, c.h, c.w);
        if (m.index.size() != c.n || fnv(m.index) != c.digest || m.y != c.cy || m.x != c.cx) {
            std::fprintf(stderr, "%s: %zu pixels, digest %llu, centre %d,%d\n", c.name, m.index.size(),
                         (unsigned long long)fnv(m.index), m.y, m.x);
            throw std::runtime_error("mask restoration differs from the tent oracle");
        }
        require(std::is_sorted(m.index.begin(), m.index.end()) &&
                std::adjacent_find(m.index.begin(), m.index.end()) == m.index.end() &&
                std::all_of(m.value.begin(), m.value.end(), [](std::uint8_t v) { return v >= maskThreshold; }),
                "mask pixels once each, row-major, at the threshold or above");
        if (c.gh == c.h && c.gw == c.w)
            for (size_t k = 0; k < m.index.size(); ++k) {
                const int y = m.index[k] / c.w - c.y + radius, x = m.index[k] % c.w - c.x + radius;
                require(unsigned(y) < unsigned(side) && unsigned(x) < unsigned(side) && m.value[k] == p.mask[y * side + x],
                        "unit factor keeps the bytes");
            }
    }
}

// Light end to end on the synthetic movie, with the crop of detector().
void matchDetector() {
    DetectOptions o;
    o.method = DetectMethod::NeoSomaCnn;
    o.threads = 3;
    o.cnnDevice = CnnDevice::Cpu;
    DetectOutput d;
    std::string err;
    constexpr int top = 17, left = 21;
    auto run = [&](std::vector<float> movie, int h = height, int w = columns, const std::atomic<bool>* cancel = nullptr) {
        return detectWithMethod(movie, frames, h, w, top, left, h + 19, w + 28, o, d, err, cancel);
    };
    const auto same = [](const DetectOutput& a, const DetectOutput& b) {
        if (a.stat.size() != b.stat.size() || a.found != b.found || a.limitReached != b.limitReached ||
            a.Vcorr != b.Vcorr || a.meanImg != b.meanImg || a.maxProj != b.maxProj || a.cnn.peaks != b.cnn.peaks ||
            a.cnn.refined != b.cnn.refined || a.cnn.counts != b.cnn.counts)
            return false;
        for (size_t i = 0; i < a.stat.size(); ++i) {
            const auto &s = a.stat[i], &t = b.stat[i];
            if (s.med[0] != t.med[0] || s.med[1] != t.med[1] || s.ypix != t.ypix || s.xpix != t.xpix || s.lam != t.lam ||
                s.cnnScore != t.cnnScore || s.somaDiameterOffset != t.somaDiameterOffset)
                return false;
        }
        return true;
    };
    // Masks within the crop, each pixel once, weights summing to one, the centre on the mask.
    const auto valid = [&](const DetectOutput& r, int h, int w) {
        for (const auto& s : r.stat) {
            std::vector<int> index;
            double sum = 0;
            bool centre = false;
            for (int i = 0; i < s.npix; ++i) {
                if (unsigned(s.ypix[i] - top) >= unsigned(h) || unsigned(s.xpix[i] - left) >= unsigned(w) || !(s.lam[i] > 0))
                    return false;
                index.push_back((s.ypix[i] - top) * w + s.xpix[i] - left);
                centre |= s.ypix[i] == s.med[0] && s.xpix[i] == s.med[1];
                sum += s.lam[i];
            }
            std::sort(index.begin(), index.end());
            if (s.npix != int(s.lam.size()) || !s.npix || !centre || std::abs(sum - 1) > 1e-6 ||
                std::adjacent_find(index.begin(), index.end()) != index.end())
                return false;
        }
        for (size_t i = 0; i < r.stat.size(); ++i)
            for (size_t j = 0; j < i; ++j)
                if (r.stat[i].med[0] == r.stat[j].med[0] && r.stat[i].med[1] == r.stat[j].med[1]) return false;
        return r.Vcorr.size() == size_t(h) * w && r.meanImg.size() == r.Vcorr.size() && r.maxProj.size() == r.Vcorr.size();
    };
    const auto sample = synthetic();
    const auto at = [&](double dy, double dx, bool matched, const std::vector<float>& movie = {}, int h = height,
                        int w = columns) {
        o.diameter[0] = dy;
        o.diameter[1] = dx;
        o.cnnMatchDiameter = matched;
        if (!run(movie.empty() ? sample : movie, h, w)) throw std::runtime_error("matched detection: " + err);
        return d;
    };
    // Within 5% of the factor 1 the option changes nothing but the record of it.
    for (const auto& [dy, dx] : {std::pair{12., 12.}, {11.5, 11.5}, {12.6, 12.6}, {6., 24.}}) {
        const auto off = at(dy, dx, false), on = at(dy, dx, true);
        require(!off.cnn.matched && on.cnn.matched && on.cnn.match.bypass && on.cnn.match.applied == 1 &&
                on.cnn.match.grid == (std::array<int, 2>{height, columns}) && on.cnn.match.native == on.cnn.match.grid,
                "bypass record");
        require(same(off, on), "bypass equals the native path");
    }
    const auto off8 = at(8, 8, false);
    const auto started = std::chrono::steady_clock::now();
    const auto on8 = at(8, 8, true);
    const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    const auto& m = on8.cnn.match;
    require(on8.cnn.matched && !m.bypass && m.applied == 1.5 && m.native == (std::array<int, 2>{53, 89}) &&
            m.grid == (std::array<int, 2>{80, 134}), "enlarged grid");
    require(m.passFactors[0] == 1.5 * 1.18 && m.passGrids[0] == (std::array<int, 2>{94, 158}) &&
            m.passFactors[1] == 1.5 * .87 && m.passGrids[1] == (std::array<int, 2>{69, 116}) &&
            m.passSkipped[0].empty() && m.passSkipped[1].empty() && on8.cnn.scaleBackends[0] == "CPU" &&
            on8.cnn.scaleBackends[1] == "CPU", "supplemental grids");
    require(valid(on8, height, columns) && !on8.stat.empty(), "enlarged masks");
    require(on8.meanImg == off8.meanImg && on8.maxProj == off8.maxProj, "native mean and maximum images");
    require(on8.stat.size() == off8.stat.size(), "the five cells at 8 px");
    // Shrinking: 0.5 x; the second supplemental pass (0.87) would be below the limit and on the base grid.
    const auto on24 = at(24, 24, true);
    require(on24.cnn.match.grid == (std::array<int, 2>{27, 45}) && !on24.cnn.match.clamped &&
            on24.cnn.match.passGrids[0] == (std::array<int, 2>{31, 53}) && on24.cnn.match.passSkipped[0].empty() &&
            on24.cnn.match.passSkipped[1] == "same grid as the base pass" && on24.cnn.scaleBackends[1].empty() &&
            valid(on24, height, columns), "shrunk grid");
    const auto on30 = at(30, 30, true);
    require(on30.cnn.match.applied == .5 && on30.cnn.match.clamped && same(on30, on24), "lower limit");
    const auto on2 = at(2, 2, true);
    require(on2.cnn.match.applied == 3 && on2.cnn.match.clamped && on2.cnn.match.grid == (std::array<int, 2>{159, 267}) &&
            on2.cnn.match.passSkipped[0] == "same grid as the base pass" &&
            on2.cnn.match.passGrids[1] == (std::array<int, 2>{138, 232}) && on2.cnn.match.passSkipped[1].empty() &&
            valid(on2, height, columns), "upper limit");
    const auto on89 = at(8, 9, true);
    require(on89.cnn.match.grid == (std::array<int, 2>{75, 126}) && valid(on89, height, columns), "anisotropic diameter");
    // Positions in native pixels: the same movie at twice the size, matched from 24 px, finds the cells of the
    // native movie at 12 px at twice their coordinates.
    std::vector<float> twice(size_t(frames) * 4 * height * columns);
    for (int t = 0; t < frames; ++t)
        for (int y = 0; y < 2 * height; ++y)
            for (int x = 0; x < 2 * columns; ++x)
                twice[(size_t(t) * 2 * height + y) * 2 * columns + x] = sample[(size_t(t) * height + y / 2) * columns + x / 2];
    const auto native = at(12, 12, false), doubled = at(24, 24, true, twice, 2 * height, 2 * columns);
    require(doubled.cnn.match.grid == (std::array<int, 2>{height, columns}) && valid(doubled, 2 * height, 2 * columns),
            "doubled movie");
    require(doubled.stat.size() == native.stat.size(), "doubled movie count");
    for (const auto& s : native.stat) {
        int best = 1 << 30, npix = 0;
        for (const auto& r : doubled.stat) {
            const int dy = r.med[0] - top - 2 * (s.med[0] - top), dx = r.med[1] - left - 2 * (s.med[1] - left);
            if (dy * dy + dx * dx < best) best = dy * dy + dx * dx, npix = r.npix;
        }
        require(best <= 2 && npix >= 3.5 * s.npix && npix <= 4.5 * s.npix, "doubled centre and area");
    }
    // The ROI limit keeps the first ROIs of the full run and skips the supplemental passes.
    const auto all = on8;
    for (int limit = 1; limit < all.found; ++limit) {
        o.maxRois = limit;
        const auto r = at(8, 8, true);
        require(r.limitReached && int(r.stat.size()) == limit && r.cnn.refined <= limit &&
                r.cnn.match.passSkipped[0] == "ROI limit reached" && r.cnn.match.passSkipped[1] == "ROI limit reached",
                "matched ROI limit");
        for (int i = 0; i < limit; ++i)
            require(r.stat[i].med[0] == all.stat[i].med[0] && r.stat[i].med[1] == all.stat[i].med[1] && r.stat[i].ypix == all.stat[i].ypix &&
                    r.stat[i].lam == all.stat[i].lam && r.stat[i].cnnScore == all.stat[i].cnnScore, "matched ROI limit rank");
    }
    o.maxRois = 17;
    // The detection area: centres inside it, judged on the native image.
    auto area = std::make_shared<std::vector<uint8_t>>(height * columns, 0);
    for (int y = 0; y < height; ++y) std::fill_n(area->begin() + y * columns, 35, 1);
    o.area = area;
    const auto inArea = at(8, 8, true);
    require(inArea.stat.size() < on8.stat.size() && valid(inArea, height, columns), "matched area count");
    for (const auto& s : inArea.stat)
        require(inDetectArea(o, s.med[0] - top, s.med[1] - left, height, columns), "matched centre outside area");
    o.area.reset();
    // Missing pixels: no mask pixel on a column without data.
    auto holes = sample;
    for (int t = 0; t < frames; ++t)
        for (int y = 0; y < height; ++y) holes[(size_t(t) * height + y) * columns + 10] = std::numeric_limits<float>::quiet_NaN();
    const auto missing = at(8, 8, true, holes);
    for (const auto& s : missing.stat)
        for (const int x : s.xpix) require(x != left + 10, "mask pixel without data");
    // Cancellation at any point: the full result or none. cnn::detect publishes only a completed result, and
    // detectWithMethod clears the output first.
    o.diameter[0] = o.diameter[1] = 8;
    std::atomic<bool> canceled{true};
    d = on8;
    require(!run(sample, height, columns, &canceled) && err == "Canceled" && d.stat.empty() && !d.cnn.matched,
            "matched cancellation");
    int stops = 0;
    for (const double part : {0., .02, .05, .1, .2, .3, .45, .6, .75, .9, 3.}) {
        canceled = false;
        auto movie = sample;
        DetectOutput kept = on24;
        std::thread stop([&] {
            std::this_thread::sleep_for(std::chrono::duration<double>(part * took));
            canceled = true;
        });
        const bool done = neo2p::cnn::detect(movie, frames, height, columns, top, left, height + 19, columns + 28, o, kept, err, &canceled);
        stop.join();
        require(done ? same(kept, on8) : err == "Canceled" && same(kept, on24), "no partial result on cancellation");
        stops += !done;
    }
    std::printf("diameter matching: %d of 11 runs canceled (a run takes %.2f s)\n", stops, took);
    require(stops > 0, "cancellation during the run");
    o.diameter[0] = o.diameter[1] = 1e-200;
    require(!run(sample) && err.find("no finite factor") != std::string::npos && d.stat.empty(), "underflowing diameter");
    o.diameter[0] = o.diameter[1] = 8;
    o.method = DetectMethod::NeoSoma;
    require(!run(sample) && err.find("Light and Max only") != std::string::npos && d.stat.empty(), "neoSoma refuses the option");
}

void matchSettings() {
    DetectOptions off, on;
    off.method = on.method = DetectMethod::NeoSomaCnn;
    on.cnnMatchDiameter = true;
    require(!DetectOptions{}.cnnMatchDiameter && detectionSettings(off).at("cnnMatchDiameter") == false &&
            !detectionSettings(DetectOptions{}).contains("cnnMatchDiameter"), "option saved for the CNN detectors only");
    DetectOptions back;
    readDetectionSettings(detectionSettings(on), back);
    require(back.cnnMatchDiameter && back.method == DetectMethod::NeoSomaCnn, "option round trip");
    auto earlier = detectionSettings(on);
    earlier.erase("cnnMatchDiameter");
    readDetectionSettings(earlier, back);
    require(!back.cnnMatchDiameter, "earlier settings: off");
    auto maxOn = on, maxOff = off;
    maxOn.method = maxOff.method = DetectMethod::NeoSomaResidualCnn;
    require(detectionSettings(maxOn).at("cnnMatchDiameter") == true && !detectionSettings(maxOff).contains("cnnMatchDiameter") &&
            detectJson(maxOn).at("cnn_match_diameter") == true && !detectJson(maxOff).contains("cnn_match_diameter"),
            "Max settings hold the option only when on");
    back = DetectOptions{};
    readDetectionSettings(detectionSettings(maxOn), back);
    require(back.cnnMatchDiameter && back.method == DetectMethod::NeoSomaResidualCnn, "Max option round trip");
    readDetectionSettings(detectionSettings(maxOff), back);
    require(!back.cnnMatchDiameter, "Max settings without the option: off");
    for (const auto method : {DetectMethod::Hybrid, DetectMethod::NeoSoma}) {
        auto other = detectionSettings(on);
        other["method"] = int(method);
        bool rejected = false;
        try {
            readDetectionSettings(other, back);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        require(rejected, "another detector refuses the option");
    }
    require(!detectJson(off).contains("cnn_match_diameter") && detectJson(on).at("cnn_match_diameter") == true,
            "run settings");
    const nlohmann::json base{{"detection", detectionSettings(on)}};
    using quick::Target;
    require(quick::settings(base, 12, false, 1, 1, .7, 5, Target::Normal, DetectMethod::NeoSomaCnn)
                    .at("detection").at("cnnMatchDiameter") == true &&
            quick::settings(base, 12, false, 1, 1, .7, 5, Target::Normal, DetectMethod::NeoSomaResidualCnn)
                    .at("detection").at("cnnMatchDiameter") == true &&
            !quick::settings(nlohmann::json{{"detection", detectionSettings(off)}}, 12, false, 1, 1, .7, 5, Target::Normal,
                             DetectMethod::NeoSomaResidualCnn).at("detection").contains("cnnMatchDiameter") &&
            !quick::settings(base, 12, false, 1, 1, .7, 5, Target::Normal, DetectMethod::NeoSoma)
                 .at("detection").contains("cnnMatchDiameter") &&
            quick::settings(nlohmann::json{{"detection", detectionSettings(DetectOptions{})}}, 12, false, 1, 1, .7, 5,
                            Target::Normal, DetectMethod::NeoSomaCnn).at("detection").at("cnnMatchDiameter") == false,
            "quick config");
    DetectOutput r;
    r.cnn.backend = "CPU";
    r.cnn.matched = true;
    const double eight[2] = {8, 8};
    r.cnn.match = matchFactor(eight);
    r.cnn.match.native = {53, 89};
    r.cnn.match.grid = {80, 134};
    r.cnn.match.passFactors = {1.77, 1.305};
    r.cnn.match.passGrids = {{{94, 158}, {69, 116}}};
    r.cnn.match.passSkipped[1] = "same grid as the base pass";
    r.cnn.scaleBackends[0] = "CPU";
    nlohmann::json meta;
    addCnnMetadata(meta, on, r);
    const auto& c = meta.at("cnn_match");
    require(meta.at("cnn_match_diameter") == true && c.at("diameter_px") == 8. && c.at("factor") == 1.5 &&
            c.at("factor_requested") == 1.5 && c.at("clamped") == false && c.at("bypass") == false &&
            c.at("grid") == nlohmann::json({80, 134}) && c.at("native") == nlohmann::json({53, 89}) &&
            c.at("supplemental").size() == 2 && c.at("supplemental")[0].at("grid") == nlohmann::json({94, 158}) &&
            c.at("supplemental")[1].at("skipped") == "same grid as the base pass" &&
            meta.at("cnn_scale_backends") == nlohmann::json({"CPU", ""}), "metadata");
    require(cnnReport(r.cnn).find("input matched to the diameter x1.5, 80 x 134 px") != std::string::npos, "report");
    DetectOutput m;
    m.cnn.backend = "CPU";
    m.cnn.matched = true;
    m.cnn.match = matchFactor(eight);
    m.cnn.match.native = {101, 133};
    m.cnn.match.grid = {152, 200};
    nlohmann::json maxMeta;
    addCnnMetadata(maxMeta, maxOn, m);
    const auto& mc = maxMeta.at("cnn_match");
    require(maxMeta.at("cnn_match_diameter") == true && mc.at("factor") == 1.5 && mc.at("grid") == nlohmann::json({152, 200}) &&
            mc.at("native") == nlohmann::json({101, 133}) && mc.at("min_area_native") == 6 && !mc.contains("supplemental") &&
            maxMeta.at("min_area") == residual::minArea, "Max metadata");
    const double twelve[2] = {11.5, 11.5};
    m.cnn.match = matchFactor(twelve);
    m.cnn.match.native = m.cnn.match.grid = {101, 133};
    addCnnMetadata(maxMeta, maxOn, m);
    require(maxMeta.at("cnn_match").at("bypass") == true && maxMeta.at("cnn_match").at("resampling") == "none" &&
            maxMeta.at("cnn_match").at("min_area_native") == residual::minArea, "Max bypass metadata");
    nlohmann::json maxPlain;
    addCnnMetadata(maxPlain, maxOff, DetectOutput{});
    require(!maxPlain.contains("cnn_match") && !maxPlain.contains("cnn_match_diameter"), "Max without the option");
    nlohmann::json plain;
    addCnnMetadata(plain, off, DetectOutput{});
    require(!plain.contains("cnn_match") && !plain.contains("cnn_match_diameter") && !plain.contains("cnn_scale_backends") &&
            cnnReport(DetectOutput{}.cnn).find("diameter") == std::string::npos, "no record without the option");
}

void classification() {
    std::vector<RoiStat> rois(4);
    std::vector<float> f, bg;
    std::vector<double> labels;
    std::string err;
    // All features except CNN evidence are constant. Independently evaluated with the Python model.
    const double scores[] = {.05, .5, .95};
    const double expected[] = {.0792398477896668, .5855421076488744, .958665856616467};
    for (size_t i = 0; i < rois.size(); ++i) {
        auto& r = rois[i];
        if (i == 3) r.manual = true;
        else r.cnnScore = scores[i];
        r.lam = {0.25f, 0.75f};
        r.overlap = {0, 1};
        r.snr = r.skew = r.std = r.npixNorm = 1;
        r.aspectRatio = r.compact = 1;
        f.insert(f.end(), {1, 4, 6});
        bg.insert(bg.end(), {3, 5, 4});
    }
    require(classifyCells(rois, f, bg, 3, labels, err) && labels.size() == 8, "classify cells");
    for (size_t i = 0; i < 3; ++i)
        require(std::abs(labels[2 * i + 1] - expected[i]) < 1e-9 && labels[2 * i] == double(expected[i] >= cell_fit::threshold),
                "CNN classifier parity");
    require(labels[6] == 1 && !core::finiteBits(labels[7]), "manual ROI excluded from fit");
    const auto original = labels;
    rois.back().manual = false;
    rois.back().cnnScore = .87;
    rois.back().somaDiameterOffset = -15;
    rois.back().snr = 100.f;
    require(classifyCells(rois, f, bg, 3, labels, err) && std::equal(original.begin(), original.begin() + 6, labels.begin()) &&
            core::finiteBits(labels[7]), "review scores changed the primary population");
    require(!classifyCells(rois, f, bg, 2, labels, err), "invalid dimensions");
    rois.resize(1);
    f.assign(3, 0);
    bg.assign(3, 0);
    f[0] = std::numeric_limits<float>::quiet_NaN();
    rois[0].std = 0;
    require(classifyCells(rois, f, bg, 3, labels, err) && core::finiteBits(labels[1]), "single flat ROI");
    for (const double bad : {-0.1, 1.1, std::numeric_limits<double>::quiet_NaN()}) {
        rois[0].cnnScore = bad;
        require(!classifyCells(rois, f, bg, 3, labels, err) && err.find("cnn_score") != std::string::npos,
                "missing CNN score");
    }
}

void settings() {
    using Method = DetectMethod;
    require(switchedClassifier(Method::NeoSomaCnn, Method::Suite2p, kCnnClassifier, "prior") == "prior" &&
            switchedClassifier(Method::NeoSomaCnn, Method::NeoSoma, kCnnClassifier, "prior") == kSomaClassifier &&
            switchedClassifier(Method::NeoSomaCnn, Method::NeoSomaCnn, kCnnClassifier, "prior") == kCnnClassifier &&
            compatibleClassifier(Method::Suite2p, kCnnClassifier, kSomaClassifier).empty() &&
            compatibleClassifier(Method::NeoSomaCnn, kSomaClassifier, "prior").empty(), "classifier selection");
    DetectOptions options;
    require(options.cnnWand, "CNN contour refinement defaults on");
    require(options.somaMultiScale && detectJson(options).at("soma_multiscale") == true,
            "standard neoSoma multiscale default");
    options.method = DetectMethod::NeoSomaCnn;
    require(detectionBinSize(options.method, 240, 5000, .7, 30, 0) == 30, "CNN bin duration");
    require(detectionBinSize(options.method, 240, 5000, .7, 30, 4) == 4, "manual bin");
    require(detectionBinSize(options.method, 11, 5000, .7, 30, 0) == 5, "short movie");
    require(detectionBinSize(options.method, 240, 4, .7, 30, 0) == 60, "bin budget");
    require(detectionBinSize(DetectMethod::NeoSoma, 240, 5000, .7, 30, 0) == 21, "legacy bin");
    for (const auto mode : {CnnDevice::Auto, CnnDevice::Cpu, CnnDevice::Gpu}) {
        options.cnnDevice = mode;
        DetectOptions restored;
        readDetectionSettings(detectionSettings(options), restored);
        require(restored.method == options.method && restored.cnnDevice == mode && restored.cnnWand, "settings round trip");
        const auto settings = detectJson(restored);
        require(settings.at("cnn_device") == cnnDeviceName(mode) && settings.at("cnn_wand") == true &&
                settings.at("detector") == "neosoma-cnn" &&
                settings.at("soma_crop") == false && settings.at("connected") == false, "run settings");
    }
    options.cnnWand = false;
    options.somaMultiScale = false;
    auto disabled = detectionSettings(options);
    require(disabled.at("cnnWand") == false, "save disabled contour refinement");
    DetectOptions restored;
    readDetectionSettings(disabled, restored);
    require(!restored.cnnWand && detectJson(restored).at("cnn_wand") == false, "restore disabled refinement");
    require(!restored.somaMultiScale && detectJson(restored).at("soma_multiscale") == false, "single scale setting");
    disabled.erase("somaMultiScale");
    disabled.erase("cnnWand");
    readDetectionSettings(disabled, restored);
    require(restored.cnnWand, "missing CNN contour setting uses default");
    require(restored.somaMultiScale, "missing multiscale preference uses default");
    const auto legacy = detectionSettings(DetectOptions{});
    require(!legacy.contains("cnnDevice") && !legacy.contains("cnnWand"), "legacy settings");
    readDetectionSettings(legacy, options);
    require(options.method == DetectMethod::NeoSoma && options.cnnDevice == CnnDevice::Auto && options.cnnWand,
            "reset device and contour option");
    for (auto key : {"cnnDevice", "method"}) {
        auto invalid = legacy;
        if (std::string(key) == "cnnDevice") invalid[key] = "other";
        else invalid[key] = int(lastDetectMethod) + 1;  // (6 .. 8 are the detectors with Cellpose-SAM)
        bool rejected = false;
        try {
            readDetectionSettings(invalid, options);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        require(rejected, "invalid settings");
    }
}

void maxSettings() {
    using Method = DetectMethod;
    constexpr auto max = Method::NeoSomaResidualCnn;
    require(int(Method::NeoSoma) == 3 && int(Method::NeoSomaCnn) == 4 && int(max) == 5, "saved detector IDs");
    require(switchedClassifier(Method::NeoSoma, max, kSomaClassifier, "prior").empty() &&
            switchedClassifier(max, Method::NeoSoma, "", "prior") == kSomaClassifier &&
            switchedClassifier(max, Method::Suite2p, "", "prior") == "prior" &&
            compatibleClassifier(max, kCnnClassifier, "prior").empty(), "Max classifier selection");
    std::string err;
    require(detectionBinSize(max, 1234, 32, 2.5, 10.1, 0) == 10 &&
            binCount(1234, 32, 10) == 32 && validateCnnBins(max, 1234, 32, 2.5, 10.1, 0, err) &&
            validateCnnBins(max, 1234, 32, 2.5, 10.1, 10, err) && !validateCnnBins(max, 1234, 32, 2.5, 10.1, 1, err) &&
            !validateCnnBins(max, 319, 5000, 2.5, 10.1, 0, err) && validateCnnBins(max, 320, 5000, 2.5, 10.1, 0, err), "Max one-second bins");
    require(!validateCnnBins(max, 250, 5000, .7, 15.4916, 0, err) &&
            err == "neoSoma CNN 1.0 Max needs 32 one-second bins; this recording has 16 (250 frames at 15.4916 Hz, 15 frames/bin). "
                   "Join more recordings (480 frames or more in total), or choose neoSoma CNN 1.0 Light.", "Max: too few bins, the message");
    require(maxBinsProblem(250, 5000, 15.4916, true) ==
            u8"neoSoma CNN 1.0 Max には約 1 秒のビンが 32 個必要です。この記録は 16 個です (250 フレーム、15.4916 Hz、1 ビン 15 フレーム)。"
            u8"続きの記録をつないで合計 480 フレーム以上にするか、neoSoma CNN 1.0 Light を選んでください。", "Max: too few bins, in Japanese");
    require(!maxBinsProblem(479, 5000, 15.4916).empty() && maxBinsProblem(480, 5000, 15.4916).empty() &&
            maxBinsProblem(500, 5000, 15.4916).empty() && maxBinsProblem(500, 32, 15.4916).empty(), "Max: the least number of frames");
    // Too few because of nbinned alone: joining would not help. Both: both are said.
    const std::string limit = maxBinsProblem(500, 20, 15.4916), both = maxBinsProblem(250, 20, 15.4916);
    require(limit.find("(nbinned, --nbins) is 20. Set it to 32 or more") != std::string::npos && limit.find("Join") == std::string::npos &&
            both.find("this recording has 16") != std::string::npos && both.find("480 frames") != std::string::npos &&
            both.find("to 32 or more (now 20)") != std::string::npos, "Max: the limit on the bins");
    require(maxBinsProblem(10, 5000, 15.4916).find("has 0 (10 frames at 15.4916 Hz, 15 frames/bin). Join more recordings (480 ") != std::string::npos &&
            maxBinsProblem(31, 5000, .3).find("(31 frames at 0.3 Hz, 1 frames/bin). Join more recordings (32 ") != std::string::npos,
            "Max: shorter than a bin, and under one frame a second");
    require(maxBinsProblem(0, 5000, 15.4916).empty() && maxBinsProblem(250, 5000, 0).empty(), "Max: frames or rate unknown");
    require(!validateCnnBins(Method::NeoSomaCnn, 250, 1, .7, 15.4916, 0, err) && validateCnnBins(Method::NeoSomaCnn, 250, 5000, .7, 15.4916, 0, err) &&
            validateCnnBins(Method::Suite2p, 2, 1, .7, 15.4916, 0, err), "bins of the other detectors");
    DetectOptions options, restored;
    options.method = max;
    options.cnnWeights = u8"test folder/重み.n2pm";
    options.cnnWeightsSha256 = std::string(64, 'a');
    for (auto device : {CnnDevice::Cpu, CnnDevice::Gpu, CnnDevice::Auto}) {
        options.cnnDevice = device;
        auto j = detectionSettings(options);
        readDetectionSettings(j, restored);
        require(restored.method == max && restored.cnnDevice == device && restored.cnnWeights == options.cnnWeights &&
                restored.cnnWeightsSha256 == options.cnnWeightsSha256,
                "Max settings round trip");
        const auto saved = detectJson(restored);
        require(saved.at("detector") == "neosoma-residual-cnn" && saved.at("cnn_weights") == options.cnnWeights &&
                !saved.contains("cnn_wand") && !saved.contains("soma_multiscale"), "Max saved detector settings");
        j.erase("cnnDevice");
        readDetectionSettings(j, restored);
        require(restored.cnnDevice == CnnDevice::Cpu, "Max device default");
    }
    readDetectionSettings(detectionSettings(DetectOptions{}), restored);
    require(restored.cnnWeights.empty() && restored.cnnWeightsSha256.empty() && restored.method == Method::NeoSoma,
            "legacy run clears Max weights");
    nlohmann::json source{{"classifier", kSomaClassifier}, {"detection", detectionSettings(restored)}, {"binSize", 4}};
    auto proposed = quick::settings(source, 12, false, 1, 1, .7, 5, quick::Target::Normal, max);
    require(proposed.at("binSize") == 0 && proposed.at("classifier") == "" &&
            proposed.at("detection").at("cnnDevice") == "cpu" && proposed.at("detection").at("cnnWeights") == "",
            "Max quick config");
    proposed["detection"]["cnnWeights"] = options.cnnWeights;
    proposed["detection"]["cnnWeightsSha256"] = options.cnnWeightsSha256;
    auto kept = quick::settings(proposed, 12, false, 1, 1, .7, 5, quick::Target::Normal, max);
    require(kept.at("detection").at("cnnWeights") == options.cnnWeights, "Max quick config retains path");
    auto light = quick::settings(kept, 12, false, 1, 1, .7, 5, quick::Target::Normal, Method::NeoSomaCnn);
    require(!light.at("detection").contains("cnnWeights") && !light.at("detection").contains("cnnWeightsSha256") &&
            light.at("detection").at("cnnDevice") == "auto",
            "Max weights and CPU default do not leak to Light");
}

void maxArithmetic() {
    for (int i = -63; i <= 63; ++i)
        require(residual::inverseRoot(std::ldexp(1.f, i * 2)) == std::ldexp(1.f, -i),
                "Max inverse root of a power of four");
    // Exercise both exponent parities and every polynomial interval. Independently
    // compare to the mathematical functions, including the saturated tails.
    for (int i = 0; i < 8192; ++i) {
        const float v = std::ldexp(1.f + float(i % 4096) / 4096, (i / 4096) - 8);
        const float inv = residual::inverseRoot(v);
        require(std::abs(double(inv) * std::sqrt(double(v)) - 1.) < 2.e-7, "Max inverse root accuracy");
        const float z = float(i - 4096) / 64;
        const double expected = 1. / (1. + std::exp(-double(z)));
        require(std::abs(residual::probability(z) - expected) < 5.e-7 * expected, "Max probability accuracy");
    }
    require(residual::probability(0) == .5f && residual::probability(-100) == 0 &&
            residual::probability(100) == 1, "Max probability range");
    // The vector and portable paths must agree on mixed signs, cancellation,
    // sub-unit magnitudes and a tail of channels outside the SIMD width.
    constexpr int in = 9 * 64, out = 19, rows = 11;
    std::vector<float> left(in * rows), weights(in * out), product(rows * out);
    uint32_t state = 1;
    auto next = [&]() {
        state = state * 1664525u + 1013904223u;
        return std::ldexp(float(int(state >> 24) - 128), int((state >> 8) % 24) - 19);
    };
    const auto compare = [&]() {
        residual::matmul<in, out>(left.data(), weights.data(), product.data(), rows);
        for (int i = 0; i < rows; ++i) for (int j = 0; j < out; ++j) {
            const auto right = [&](int k) { return weights[k * out + j]; };
            const float expected = residual::dot(left.data() + i * in, right, in);
            require(std::memcmp(&product[i * out + j], &expected, sizeof(float)) == 0, "Max SIMD dot product");
        }
    };
    for (float& a : left) a = next();
    for (float& b : weights) b = next();
    compare();
    // Full 24-bit mantissas round the products and the int32 totals (beyond
    // 2^24 in magnitude). Zeros and subnormals meet the minimum exponent.
    auto full = [&]() {
        state = state * 1664525u + 1013904223u;
        const uint32_t kind = state >> 28;
        state = state * 1664525u + 1013904223u;
        if (kind == 0) return 0.f;
        if (kind == 1) return std::ldexp(float(int(state >> 9) - (1 << 22)), -149);
        const float m = float(int(state >> 8) - (1 << 23)) / float(1 << 23);
        return std::ldexp(m, int(kind) - 8);
    };
    for (float& a : left) a = full();
    for (float& b : weights) b = full();
    compare();
    // An unbounded product is an error on every path, whichever lane holds it.
    for (int j : {0, out - 1}) {
        auto saved = weights[5 * out + j];
        weights[5 * out + j] = std::ldexp(1.f, 120);
        left[5] = std::ldexp(1.f, 10);
        bool threw = false;
        try {
            residual::matmul<in, out>(left.data(), weights.data(), product.data(), rows);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        require(threw, "Max SIMD dot product overflow");
        weights[5 * out + j] = saved;
    }
}

void maxMeans() {
    // Synthetic signed binary fractions. The expected values are float32
    // means of contiguous repeated traces or frames on the Max reference
    // backend. Generate one trace/frame even at the 2 GiB indexing boundary.
    auto sample = [](int i) {
        uint32_t a = uint32_t(i) * 1664525u + 1013904223u;
        a = (a ^ (a >> 16)) * 0x45d9f3bu;
        return std::ldexp(float(int(a >> 16) - 32768), int(a % 20) - 19);
    };
    struct Trace { int length, pixels; float expected; };
    const Trace traces[] = {
        {63, 9216, -0x1.2a0d98p+8f}, {64, 9216, -0x1.270ad2p+8f}, {65, 9216, -0x1.228136p+8f},
        {127, 9506, -0x1.145cp+9f}, {128, 9506, -0x1.1442p+9f}, {129, 9506, -0x1.12216p+9f},
        {255, 9409, -0x1.6dc96ep+9f}, {256, 9409, -0x1.6c5b9ep+9f}, {257, 9409, -0x1.6ae306p+9f},
        {1020, 9216, 0x1.855e58p+6f}, {1021, 9216, 0x1.84fca8p+6f}, {1337, 126741, 0x1.010dcp+6f},
        {2048, 262144, 0x1.40f15cp+7f}, {2049, 262144, 0x1.40c942p+7f}, {2053, 262143, 0x1.3ffadcp+7f}
    };
    for (const auto& t : traces)
        require(residual::means::Temporal(t.length, t.pixels)(sample) == t.expected, "Max time mean");

    // Single/multiple blocks, four possible alignments, a short final
    // batch and the reference grid limit.
    struct Frame { int pixels, frames, index; float expected; };
    const Frame frames[] = {
        {130560, 32, 0, -0x1.50635ap+2f}, {130813, 32, 0, -0x1.5c10fp+2f},
        {130813, 32, 1, -0x1.5c10e4p+2f}, {130813, 32, 2, -0x1.5c10eep+2f},
        {130813, 32, 3, -0x1.5c10eap+2f}, {130813, 3, 2, -0x1.5c10e8p+2f},
        {262143, 246, 0, 0x1.071aaep+3f}, {262143, 247, 0, 0x1.071aaap+3f}
    };
    for (const auto& f : frames)
        require(residual::means::spatial(f.pixels, f.frames, f.index, sample) == f.expected, "Max spatial mean");
}

void maxAnchorProducts() {
    // Probe the actual grouping without any model or recording. The two
    // large terms cancel. A small third term survives only when it starts
    // a group, after the accumulator has returned to zero.
    struct Probe { int count, batch, boundary; bool survives; };
    const Probe probes[] = {
        {47, 24, 15, true}, {49, 24, 17, false}, {44, 13, 12, true}, {44, 14, 12, false},
        {78, 24, 14, true}, {82, 24, 18, false}, {193, 15, 9, false}, {193, 16, 9, true},
        {321, 4, 9, false}, {321, 5, 9, true}, {959, 8, 63, true}, {961, 8, 9, false},
        {512, 24, 16, true}, {512, 24, 17, false}
    };
    for (const auto& p : probes) {
        std::array<float, 1024> trace{};
        trace[p.boundary - 2] = 4096;
        trace[p.boundary - 1] = -4096;
        trace[p.boundary] = 0x1p-13f;
        const int prefix = residual::anchorPrefix(p.count, p.batch);
        const float v = residual::anchorDot(trace.data(), [](int) { return 1.f; }, p.count, prefix);
        require(v == (p.survives ? 0x1p-13f : 0.f), "Max reference correlation grouping");
    }
}

void maxSignedBrightness() {
    // Use exactly representable traces so a change of origin alone cannot
    // change a temporal difference. One dark pixel sets the crop's baseline.
    constexpr int h = 96, w = 97, n = h * w, bins = 32;
    ThreadPool pool(3);
    auto extract = [&](float shift, DetectOutput& out) {
        residual::Values movie(n * bins), planes;
        for (int t = 0; t < bins; ++t) {
            for (int i = 0; i < n; ++i)
                movie[t * n + i] = (i ? float(5 + i % 41 + (i * t + t * t) % 19) : 0.f) - shift;
        }
        residual::features(movie, bins, h, w, planes, out, pool, nullptr);
        require(planes.size() == size_t(n) * residual::channels &&
                std::all_of(planes.begin(), planes.end(), [](float x) { return core::finiteBits(x); }),
                "Max finite signed features");
        require(out.meanImg[0] == -shift && out.maxProj[0] == -shift, "Max preserves raw projections");
        return planes;
    };
    DetectOutput base;
    auto reference = extract(0.f, base);
    require(base.cnn.brightnessOffset == 0.f, "Max preserves nonnegative input");
    for (float shift : {1.f, 128.f}) {
        DetectOutput result;
        require(extract(shift, result) == reference && result.cnn.brightnessOffset == shift,
                "Max signed crop preserves all 32 feature planes");
        for (int i = 0; i < n; ++i)
            require(result.meanImg[i] == base.meanImg[i] - shift && result.maxProj[i] == base.maxProj[i] - shift,
                    "Max keeps raw mean and peak images");
    }
    DetectOutput valid;
    require(extract(.5f, valid) != reference && valid.cnn.brightnessOffset == 0.f,
            "Max preserves valid means between -1 and 0");
}

void maxDecode() {
    using residual::Values;
    constexpr int side = residual::window;
    DetectOptions o;
    o.method = DetectMethod::NeoSomaResidualCnn;
    Values scores(38 * 43), region(side * side);
    require(residual::maxima(scores, 38, 43).empty(), "Max empty heatmap");
    scores[0] = std::nextafter(.4f, 0.f);
    scores[17 * 43 + 19] = .4f;
    const auto edge = residual::maxima(scores, 38, 43);
    require(edge.size() == 1 && edge[0].y == 17, "Max threshold inclusive");
    DetectOutput clipped;
    residual::Selection borders(35, 39, 5, 7, o, clipped);
    std::fill_n(region.begin() + 14 * side + 2, 13, 1.f);
    std::fill_n(region.begin() + 15 * side + 2, 13, 1.f);
    region[14 * side + 1] = std::nextafter(.5f, 0.f);
    borders.accept(edge[0], region.data());
    require(clipped.stat.empty(), "Max area after clipping odd bottom right");
    std::fill(region.begin(), region.end(), 0.f);
    for (int y : {13, 14}) std::fill_n(region.begin() + y * side + 14, 14, .5f);
    borders.accept({0, 0, 1, .6f}, region.data());
    borders.finish(45, 53);
    require(clipped.found == 1 && clipped.cnn.beforeNms == 1, "Max minimum area inclusive");
    const auto& s = clipped.stat[0];
    require(s.ypix.size() == 14 && s.residualCenter[0] == 5.5 && s.residualCenter[1] == 7.5 &&
            s.med[0] == 5 && s.med[1] == 7 && !core::finiteBits(s.cnnScore), "Max full image coordinates");
    for (int i = 0; i < 14; ++i)
        require(s.ypix[i] == 5 && s.xpix[i] == 7 + i && std::abs(s.lam[i] - 1.f / 14) < 1.e-7f,
                "Max saved pixel order and normalized weights");
    std::fill(scores.begin(), scores.end(), 0.f);
    scores[10 * 43 + 12] = scores[10 * 43 + 15] = .8f;
    scores[13 * 43 + 15] = .7f;
    scores[27 * 43 + 35] = .9f;
    scores[12 * 43 + 12] = .6f;  // suppressed by a larger value two rows away
    const auto peaks = residual::maxima(scores, 38, 43);
    require(peaks.size() == 4 && peaks[0].index == 3 && peaks[1].index == 0 && peaks[2].index == 1, "Max stable ties");
    DetectOutput result;
    residual::Selection selection(75, 85, 0, 0, o, result);
    for (const auto& p : peaks) {
        std::fill(region.begin(), region.end(), 0.f);
        // The two tied masks share 21 of 50 union pixels. The third duplicates the first.
        if (p.index == 3) std::fill_n(region.begin() + side * 14, 16, .6f);
        else for (int y = p.index == 1 ? 21 : 19; y < 24; ++y)
            for (int x = 24; x < (p.index == 1 ? 36 : 31); ++x)
                region[(y - 2 * p.y + 14) * side + x - 2 * p.x + 14] = .75f;
        selection.accept(p, region.data());
    }
    selection.finish(75, 85);
    require(result.cnn.beforeNms == 4 && result.found == 3 && result.stat[1].xpix.size() == 35 &&
            result.stat[2].xpix.size() == 36, "Max strict IoU boundary");
    for (int i : {1, 2}) {
        const auto& roi = result.stat[i];
        require(std::count(roi.overlap.begin(), roi.overlap.end(), 1) == 21, "Max overlap flags");
    }
}

// Max masks and centres on the native image: sizes, ties and edges worked out apart from this code (exact rational
// arithmetic for the pixel lists).
void maxMatchDecode() {
    using residual::Values;
    constexpr int side = residual::window;
    struct Candidate { residual::Peak peak; Values region; };
    const auto rect = [](int y, int x, int rows, int cols, float v = 1.f) {
        Values r(side * side);
        for (int j = y; j < y + rows; ++j) std::fill_n(r.begin() + j * side + x, cols, v);
        return r;
    };
    struct Shape { int h, w, gh, gw, top = 0, left = 0, fullH = 0, fullW = 0; };
    const auto decode = [&](const Shape& s, const std::vector<Candidate>& items, int limit = 1000,
                            std::shared_ptr<const std::vector<uint8_t>> area = {}) {
        DetectOptions o;
        o.method = DetectMethod::NeoSomaResidualCnn;
        o.maxRois = limit;
        o.area = area;
        DetectOutput out;
        const int H = s.fullH ? s.fullH : s.h, W = s.fullW ? s.fullW : s.w;
        residual::Selection selection(s.h, s.w, s.top, s.left, o, out, residual::NativeGrid(s.h, s.w, s.gh, s.gw));
        for (const auto& c : items) selection.accept(c.peak, c.region.data());
        selection.finish(H, W);
        for (const auto& r : out.stat) {
            double sum = 0;
            bool centre = false;
            for (size_t i = 0; i < r.ypix.size(); ++i) {
                require(r.ypix[i] >= s.top && r.ypix[i] < s.top + s.h && r.xpix[i] >= s.left && r.xpix[i] < s.left + s.w &&
                        r.lam[i] > 0, "matched Max pixel inside the crop");
                centre |= r.ypix[i] == r.med[0] && r.xpix[i] == r.med[1];
                sum += r.lam[i];
            }
            require(centre && std::abs(sum - 1) < 1e-6 && r.npix == int(r.ypix.size()), "matched Max centre and weights");
        }
        return out;
    };
    const auto at = [](const RoiStat& r, double y, double x) { return r.residualCenter[0] == y && r.residualCenter[1] == x; };
    const auto last = [](const RoiStat& r, int W) { return r.ypix.back() * W + r.xpix.back(); };

    // Half size: the same mask from two peaks eight points apart. At 16 px per point the masks reach further than
    // the 30 px that bound them without matching.
    const Shape half{192, 224, 96, 112, 13, 5, 220, 253};
    auto r = decode(half, {{{16, 7, 0, .81f}, rect(11, 19, 9, 8)}, {{16, 15, 1, .81f}, rect(11, 3, 9, 8)}});
    require(r.cnn.beforeNms == 2 && r.found == 1 && r.stat[0].ypix.size() == 288 && at(r.stat[0], 78.5, 34.5), "half size duplicate");
    const auto kept = r.stat[0];
    r = decode(half, {{{16, 15, 0, .82f}, rect(11, 3, 9, 8)}, {{16, 7, 1, .81f}, rect(11, 19, 9, 8)}});
    require(r.found == 1 && r.stat[0].ypix == kept.ypix && r.stat[0].xpix == kept.xpix && at(r.stat[0], 78.5, 66.5),
            "half size duplicate, the other first");
    // IoU of 21 / 50 is kept, 22 / 50 is not.
    for (const int shared : {21, 22}) {
        Values second(side * side);
        for (int k = 0; k < shared; ++k) second[(9 + k / 10) * side + k % 10] = 1.f;
        r = decode({120, 137, 120, 137}, {{{18, 20, 0, .9f}, rect(9, 16, 5, 10)}, {{18, 28, 1, .85f}, second}});
        require(r.cnn.beforeNms == 2 && r.found == (shared == 21 ? 2 : 1) && r.stat[0].ypix.size() == 50 &&
                std::count(r.stat[0].overlap.begin(), r.stat[0].overlap.end(), 1) == (shared == 21 ? 21 : 0),
                "matched Max strict IoU boundary");
    }
    // The last peak of an odd grid is in the outer half of the last pixel.
    const Values ones(side * side, 1.f);
    r = decode({151, 179, 227, 269, 5, 7, 169, 205}, {{{0, 0, 0, .4f}, ones}, {{113, 134, 1, .4f}, ones}});
    require(r.found == 2 && at(r.stat[1], 155.5, 185.5) && last(r.stat[1], 205) == 155 * 205 + 185, "last peak of an odd grid");
    // Exactly 0.50 counts, and so does exactly the minimum area.
    auto exact = rect(9, 11, 2, 7, .5f), less = exact;
    less[9 * side + 11] = std::nextafter(.5f, 0.f);
    r = decode({131, 147, 131, 147}, {{{15, 15, 0, .4f}, exact}, {{28, 37, 1, .4f}, less}});
    require(r.cnn.beforeNms == 1 && r.found == 1 && r.stat[0].ypix.size() == 14, "matched Max area and threshold inclusive");
    // Three times: the first centre is above and left of the first pixel's own. The masks keep a valid pixel.
    const Shape triple{101, 99, 303, 297};
    const std::vector<Candidate> corners{{{0, 0, 0, .7f}, ones}, {{151, 148, 1, .7f}, ones}};
    r = decode(triple, corners);
    require(r.found == 2 && r.stat[0].ypix.size() == 25 && r.stat[1].ypix.size() == 25 && at(r.stat[1], 100.5, 98.5) &&
            r.stat[0].residualCenter[0] == 1 / 3. - .5 && r.stat[0].residualCenter[1] == 1 / 3. - .5 &&
            r.stat[0].med[0] == 0 && r.stat[0].med[1] == 0 && r.stat[1].med[0] == 100 && r.stat[1].med[1] == 98 &&
            r.stat[0].ypix[0] == 0 && r.stat[0].xpix[0] == 0 && last(r.stat[1], 99) == 9998, "corner peaks at three times");
    // They are saved and read again, in stat.json as in the area of detection.
    const auto saved = r.stat;
    const auto file = fs::temp_directory_path() / ("neo2p-max-match-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".json");
    std::string err;
    std::vector<RoiStat> back;
    const bool written = writeStatJson(file, saved, err) && readStatJson(file, back, err);
    nlohmann::json values;
    std::ifstream(file) >> values;
    const auto readsBack = [&](const nlohmann::json& centre) {
        auto changed = values;
        changed[0]["residual_center"] = centre;
        std::ofstream(file, std::ios::trunc) << changed.dump();
        std::vector<RoiStat> v;
        return readStatJson(file, v, err);
    };
    const bool bounds = readsBack({-.5, -.5}) && !readsBack({std::nextafter(-.5, -1.), 0.}) && !readsBack({0., nullptr}) &&
                        !readsBack({0.}) && !readsBack({0., 0., 0.});
    std::error_code ec;
    fs::remove(file, ec);
    require(written && back.size() == 2 && back[0].residualCenter == saved[0].residualCenter && back[0].ypix == saved[0].ypix &&
            back[0].med[0] == 0 && back[1].residualCenter == saved[1].residualCenter, "a centre before the first pixel's is read again");
    require(bounds, "a centre outside the image is refused");
    auto area = std::make_shared<std::vector<uint8_t>>(101 * 99, 0);
    (*area)[0] = 1;
    r = decode(triple, corners, 1000, area);
    require(r.found == 1 && r.stat[0].med[0] == 0 && r.cnn.beforeNms == 1, "matched Max detection area");
    r = decode(triple, corners, 1);
    require(r.found == 1 && r.limitReached && r.cnn.beforeNms == 2, "matched Max ROI limit");
    Values bad = ones;
    bad[7] = std::numeric_limits<float>::quiet_NaN();
    bool refused = false;
    try {
        decode(triple, {{{0, 0, 0, .7f}, bad}});
    } catch (const std::runtime_error&) {
        refused = true;
    }
    require(refused, "nonfinite matched region");
    // 14 / (126 / 242 * 484 / 927) is 51.5 on paper and just below it in the reference's double precision.
    using residual::NativeGrid;
    require(NativeGrid(242, 927, 126, 484).minArea == 51 && NativeGrid(101, 99, 303, 297).minArea == 4 &&
            NativeGrid(192, 224, 96, 112).minArea == 56 && NativeGrid(120, 137, 120, 137).minArea == residual::minArea,
            "matched Max minimum area");
    require(NativeGrid::pixel(-.4, 9) == 0 && NativeGrid::pixel(2.5, 9) == 2 && NativeGrid::pixel(2.75, 9) == 3 &&
            NativeGrid::pixel(8.5, 9) == 8 && NativeGrid::pixel(9.2, 9) == 8, "pixel nearest to a centre");
}

// The 32 planes without the resampled movie against features() of that movie, bit for bit.
void maxMatchFeatures() {
    using residual::Values;
    ThreadPool pool(4), one(1);
    const auto synthetic = [](int bins, int h, int w, float shift) {
        Values movie(size_t(bins) * h * w);
        for (int t = 0; t < bins; ++t)
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    const unsigned k = unsigned(t * 7919 + y * 104729 + x * 1299709) * 2654435761u;
                    const int cy = y % 14 - 7, cx = x % 13 - 6, cell = y / 14 * 31 + x / 13;
                    movie[(size_t(t) * h + y) * w + x] = 40.f + shift + .11f * float(y) + float(k >> 22) * .013f +
                        (cy * cy + cx * cx < 20 ? 30.f + 25.f * float((t * 5 + cell * 3) % 17 < 3) : 0.f);
                }
        return movie;
    };
    struct Case { int bins, h, w, gh, gw; size_t work; float shift = 0; };
    const Case cases[] = {
        {41, 101, 97, 152, 146, size_t(512) << 20},   // everything in one block
        {41, 101, 97, 152, 146, size_t(3) << 20},     // strips and small groups of frames
        {33, 97, 131, 291, 393, size_t(8) << 20, -90.f},  // three times, dark, the last group of one bin
        {72, 203, 192, 101, 96, size_t(2) << 20},     // half size, exact residual blocks
        {64, 129, 100, 124, 96, size_t(1) << 20},     // the smallest strips
        {39, 96, 143, 97, 145, size_t(6) << 20},
    };
    for (const auto& c : cases) {
        const auto movie = synthetic(c.bins, c.h, c.w, c.shift);
        const Resampler to(c.h, c.w, c.gh, c.gw);
        Values whole(size_t(c.bins) * c.gh * c.gw), expected;
        for (int t = 0; t < c.bins; ++t) to.image(movie.data() + size_t(t) * c.h * c.w, whole.data() + size_t(t) * c.gh * c.gw);
        DetectOutput a, native;
        residual::features(whole, c.bins, c.gh, c.gw, expected, a, pool, nullptr);
        auto same = movie;
        Values unused;
        residual::features(same, c.bins, c.h, c.w, unused, native, pool, nullptr);
        for (auto* workers : {&pool, &one}) {
            if (workers == &one && c.gh > 200) continue;
            auto copy = movie;
            Values planes;
            DetectOutput b;
            residual::matchedFeatures(copy, c.bins, c.h, c.w, c.gh, c.gw, planes, b, *workers, nullptr, c.work);
            if (planes.size() != expected.size() || std::memcmp(planes.data(), expected.data(), planes.size() * sizeof(float))) {
                for (int k = 0; k < residual::channels && planes.size() == expected.size(); ++k) {
                    size_t n = size_t(c.gh) * c.gw, differ = 0;
                    for (size_t i = 0; i < n; ++i) differ += planes[k * n + i] != expected[k * n + i];
                    if (differ) std::fprintf(stderr, "%d x %d -> %d x %d, plane %d: %zu pixels differ\n", c.h, c.w, c.gh, c.gw, k, differ);
                }
                throw std::runtime_error("matched Max planes differ from those of the resampled movie");
            }
            require(copy.empty() && b.cnn.brightnessOffset == a.cnn.brightnessOffset && b.meanImg == native.meanImg &&
                    b.maxProj == native.maxProj, "matched Max native images");
        }
    }
    // A bin that is not finite is refused, though the resampling itself would leave the sample out.
    auto bad = synthetic(32, 96, 96, 0);
    bad[11 * 96 * 96 + 4000] = std::numeric_limits<float>::infinity();
    Values planes;
    DetectOutput out;
    std::string why;
    try {
        residual::matchedFeatures(bad, 32, 96, 96, 144, 144, planes, out, pool, nullptr);
    } catch (const std::runtime_error& e) {
        why = e.what();
    }
    require(why == "nonfinite one-second bins" && planes.empty(), "nonfinite matched bins");
}

// What a matched Max run refuses before it reads the weights, and that nothing is left of it.
void maxMatchErrors() {
    DetectOptions o;
    o.method = DetectMethod::NeoSomaResidualCnn;
    o.cnnMatchDiameter = true;
    o.threads = 2;
    const auto refused = [&](int h, int w, double diameter, const char* text, const std::atomic<bool>* cancel = nullptr) {
        o.diameter[0] = o.diameter[1] = diameter;
        std::vector<float> movie(size_t(32) * h * w, 1.f);
        DetectOutput out;
        out.found = 7;
        std::string err;
        const bool done = residual::detect(movie, 32, h, w, 0, 0, h, w, o, out, err, cancel);
        if (done || err.find(text) == std::string::npos || out.found != 7 || !out.stat.empty() || !out.meanImg.empty()) {
            std::fprintf(stderr, "expected \"%s\", got \"%s\"\n", text, err.c_str());
            throw std::runtime_error("matched Max refusal");
        }
    };
    refused(150, 200, 24, "becomes 75 x 100 px, less than the 96 x 96 px needed");
    refused(95, 200, 4, "a crop of at least 96 x 96 pixels");
    o.cnnWeights = "no such file.n2pm";
    refused(150, 200, 8, "cannot open weights");  // the factor is fine, the weights are missing
    std::atomic<bool> canceled{true};
    refused(150, 200, 8, "Canceled", &canceled);
    // 512 x 512 px and 5000 bins at three times: the resampled bins would take 44 GiB.
    const auto small = residual::matchMemory(5000, 512, 512, 768, 768, 12);
    const auto large = residual::matchMemory(5000, 512, 512, 1536, 1536, 12);
    const auto short_ = residual::matchMemory(300, 512, 512, 1536, 1536, 12);
    require(small.movie == 4ull * 5000 * 512 * 512 && large.features < (3ull << 29) && large.features > (1ull << 29) &&
            small.features < large.features && large.features - short_.features < (uint64_t(1) << 29), "matched Max memory");
    // Wide and short: the largest blocks are the strips of 64 rows, with 16 bins of one in each worker (108 MiB for
    // twelve). The planes, images, sums and traces are all there at the same time.
    const uint64_t n = 256 * 2304, strip = ((12 + 64) * 252 + (50 + 64) * 260) * 2304ull * 4, parts = 12 * 16 * 64 * 2304ull * 4;
    require(residual::matchMemory(260, 128, 1152, 256, 2304, 12).features >= 46 * n * 4 + 2 * 128 * 1152 * 4 + strip + parts &&
            parts == uint64_t(108) << 20, "matched Max memory of wide strips");
    const auto kept = residual::matchMemory(300, 512, 512, 1536, 1536, 12, true);
    require(kept.features == short_.features && kept.inference >= short_.inference &&
            kept.inference >= 2 * 32ull * 1536 * 1536 * 4 && residual::matchRegionsError(1000, 3616000).empty() &&
            residual::matchRegionsError(1000, 3615999).find("1000 candidates") != std::string::npos, "Max diagnostics memory");
    require(residual::matchMemoryError(5000, 512, 512, 1536, 1536, 12, large.features).empty() &&
            residual::matchMemoryError(5000, 512, 512, 1536, 1536, 12, large.features - 1).find("not enough memory") == 0 &&
            !residual::matchMemoryError(32, 40000, 40000, 40000 * 3, 10000, 12, uint64_t(16) << 30).empty(), "matched Max memory error");
}

// The models of the Max detector (DetectOptions::cnnModel): ids, built-in weights, saved settings, and the arithmetic
// and detection of Max 1.1ribo-beta.
void maxModels() {
    constexpr auto max = DetectMethod::NeoSomaResidualCnn;
    auto model = CnnModel::Max11RiboBeta;
    for (const auto m : cnnModels) require(parseCnnModel(cnnModelId(m), model) && model == m, "Max model id round trip");
    require(!parseCnnModel("max-2.0", model) && DetectOptions{}.cnnModel == CnnModel::Max10 &&
            std::string(cnnModelId(CnnModel::Max10)) == "max-1.0" && std::string(cnnModelId(CnnModel::Max10N)) == "max-1.0n" &&
            std::string(cnnModelId(CnnModel::Max11RiboBeta)) == "max-1.1ribo-beta", "Max model ids and default");

    const auto digest = [](const std::vector<unsigned char>& bytes) { return residual::sha256Hex(bytes.data(), bytes.size()); };
    require(digest(residual::builtinWeights()) == residual::weightsSha256 &&
            digest(residual::builtinWeights(CnnModel::Max10N)) == residual::weightsSha256N &&
            digest(max11::builtinWeights()) == max11::weightsSha256 &&
            std::string(residual::weightsSha256) == "f008ae303e60f4d5a27ea59662ab835689bd3f0bdc0b38917f6e6e7362b8497f",
            "built-in weights of the three models");
    std::string err;
    DetectOptions base;
    base.method = max;
    base.cnnDevice = CnnDevice::Cpu;
    auto noise = base;
    noise.cnnModel = CnnModel::Max10N;
    require(residual::prepare(noise, err) && noise.cnnWeightsSha256 == residual::weightsSha256N && noise.residualModel &&
            !noise.max11Model && noise.cnnWeights.empty(), "Max 1.0N built-in weights");
    auto beta = base;
    beta.cnnModel = CnnModel::Max11RiboBeta;
    require(residual::prepare(beta, err) && beta.cnnWeightsSha256 == max11::weightsSha256 && beta.max11Model &&
            !beta.residualModel, "Max 1.1ribo-beta built-in weights");
    // A hash saved with one model never passes with another.
    auto other = base;
    other.cnnWeightsSha256 = residual::weightsSha256N;
    require(!residual::prepare(other, err) && err.find("SHA-256 mismatch") != std::string::npos &&
            err.rfind("neoSoma CNN 1.0 Max: ", 0) == 0, "Max 1.0 refuses the hash of Max 1.0N");
    other = noise;
    other.cnnModel = CnnModel::Max11RiboBeta;
    require(!residual::prepare(other, err) && err.find("SHA-256 mismatch") != std::string::npos &&
            err.rfind("neoSoma CNN Max 1.1ribo-beta: ", 0) == 0, "Max 1.1ribo-beta refuses the hash of Max 1.0N");
    other = beta;
    other.cnnMatchDiameter = true;
    require(!residual::prepare(other, err) && err.find("diameter matching") != std::string::npos, "Max 1.1ribo-beta: no diameter matching");

    const auto dir = fs::temp_directory_path() /
        ("neo2p-max-models-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Remove {
        fs::path path;
        ~Remove() { std::error_code ec; fs::remove_all(path, ec); }
    } remove{dir};
    require(fs::create_directory(dir), "Max models test directory");
    const auto write = [&](const char* name, const std::vector<unsigned char>& bytes) {
        std::ofstream out(dir / name, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
        require(bool(out), "Max models test file");
        return (dir / name).u8string();
    };
    const auto file10 = write("max10.n2pm", residual::builtinWeights());
    auto file11Bytes = max11::builtinWeights();
    const auto file11 = write("max11.n2pm", file11Bytes);
    require(max11::isWeightsFile(file11Bytes.data(), file11Bytes.size()) &&
            !max11::isWeightsFile(residual::builtinWeights().data(), 16), "Max 1.1 file signature");
    other = noise;
    other.cnnWeights = file10;
    other.cnnWeightsSha256.clear();
    require(!residual::prepare(other, err) && err.find("built-in weights") != std::string::npos, "Max 1.0N takes no file");
    other = beta;
    other.cnnWeights = file11;
    other.cnnWeightsSha256.clear();
    require(residual::prepare(other, err) && other.cnnWeightsSha256 == max11::weightsSha256 && other.max11Model, "Max 1.1 external file");
    other.cnnWeights = file10;
    other.cnnWeightsSha256.clear();
    require(!residual::prepare(other, err), "Max 1.1 refuses a Max 1.0 file");
    other = base;
    other.cnnWeights = file11;
    require(!residual::prepare(other, err), "Max 1.0 refuses a Max 1.1 file");
    file11Bytes[file11Bytes.size() / 2] ^= 1;
    other = beta;
    other.cnnWeights = write("damaged.n2pm", file11Bytes);
    other.cnnWeightsSha256.clear();
    require(!residual::prepare(other, err) && err.find("SHA-256") != std::string::npos, "Max 1.1 damaged file");

    // Saved settings: the model is written only when it is not Max 1.0.
    DetectOptions restored;
    require(!detectionSettings(base).contains("maxModel"), "Max 1.0 settings as before");
    for (const auto* o : {&noise, &beta}) {
        const auto saved = detectionSettings(*o);
        require(saved.at("maxModel") == cnnModelId(o->cnnModel), "Max model saved");
        readDetectionSettings(saved, restored);
        require(restored.cnnModel == o->cnnModel && !restored.residualModel && !restored.max11Model &&
                restored.cnnWeightsSha256 == o->cnnWeightsSha256, "Max model restored");
    }
    readDetectionSettings(detectionSettings(base), restored);
    require(restored.cnnModel == CnnModel::Max10, "Max 1.0 restored after another model");
    auto bad = detectionSettings(noise);
    bad["maxModel"] = "max-9";
    bool refused = false;
    try { readDetectionSettings(bad, restored); } catch (const std::exception&) { refused = true; }
    require(refused, "unknown Max model in settings");
    nlohmann::json quick = {{"detection", detectionSettings(noise)}};
    require(quick.at("detection").contains("maxModel"), "Max model in a preset");

    // Arithmetic that the CPU and the OpenCL kernels share.
    require(max11::bf16(1.f) == 1.f && max11::bf16(1.00390625f) == 1.f && max11::bf16(1.01171875f) == 1.015625f &&
            max11::bf16(-3.1415927f) == -3.140625f, "bfloat16 rounding");
    for (uint32_t h = 0; h < 65536; ++h) {
        const float v = max11::fromHalf(uint16_t(h));
        if (v != v) continue;
        require(max11::toHalf(v) == h, "binary16 round trip");
    }
    require(max11::toHalf(1.f) == 0x3c00 && max11::toHalf(-2.f) == 0xc000 && max11::toHalf(65520.f) == 0x7c00 &&
            max11::fromHalf(0x0001) == 5.9604644775390625e-8f && max11::toHalf(1.00048828125f) == 0x3c00 &&
            max11::toHalf(1.00146484375f) == 0x3c02, "binary16 values");
    for (int i = 0; i <= 8700; ++i) {
        const float t = float(i) * .01f, exact = float(std::exp(-double(t)));
        require(std::abs(max11::expNeg(t) - exact) <= 4.e-7f * exact, "exp(-t)");
        const float z = t - 43.f, s = float(1. / (1. + std::exp(-double(z))));
        require(std::abs(max11::sigmoid(z) - s) <= 6.e-7f * s, "sigmoid");
    }
    require(max11::sigmoid(0.f) == .5f && max11::silu(0.f) == 0.f && max11::sigmoid(200.f) == 1.f && max11::sigmoid(-200.f) >= 0.f &&
            max11::sigmoid(-200.f) < 1.e-37f, "sigmoid ends");
    const auto tap = max11::upTap(0, 5), tap1 = max11::upTap(1, 5), tap2 = max11::upTap(2, 5), last = max11::upTap(9, 5);
    require(tap.first == 0 && tap.wa == 1.f && tap1.first == 0 && tap1.second == 1 && tap1.wa == .75f &&
            tap2.first == 0 && tap2.second == 1 && tap2.wa == .25f && last.first == 4 && last.second == 4, "upsampling taps");
    require(max11::magnification({.5, 1., 2.}, {0., 0., 0.}) == 0 && max11::magnification({.5, 1., 2.}, {0., 10., 0.}) == 1. &&
            std::abs(max11::magnification({.5, 1., 2.}, {8., 10., 10.}) - std::sqrt(2.)) < 1.e-12 &&
            std::abs(max11::magnification({.5, 1., 2.}, {9.5, 10., 9.5}) - 1.) < 1.e-12, "magnification from a scan");
    require(max11::workingGrid(512, 512, .5) == std::array<int, 2>{256, 256} &&
            max11::workingGrid(100, 30, .35) == std::array<int, 2>{35, 24}, "working grid");

    // Detection: 40 bins of 96 x 104 with seven flickering somata. The same result with any number of threads, and on the
    // GPU when there is one.
    constexpr int bins = 40, h = 96, w = 104, top = 5, left = 9;
    const int cells[][2] = {{20, 22}, {24, 70}, {48, 44}, {50, 88}, {72, 20}, {76, 62}, {40, 12}};
    std::vector<float> movie(size_t(bins) * h * w);
    std::uint32_t seed = 4711;
    for (int t = 0; t < bins; ++t)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                seed = seed * 1664525u + 1013904223u;
                double v = 120 + .1 * x + 10 * (double(seed >> 8) / 16777216. - .5);
                for (int c = 0; c < 7; ++c) {
                    const double dy = y - cells[c][0], dx = x - cells[c][1], r2 = dx * dx + dy * dy;
                    const double z = std::max(0., std::sin(.7 * t + 1.3 * c));
                    v += (25 + 90 * std::pow(z, 4)) * (std::exp(-r2 / 50.) - .6 * std::exp(-r2 / 12.));
                }
                movie[(size_t(t) * h + y) * w + x] = float(v);
            }
    const auto run = [&](DetectOptions o, DetectOutput& d, const std::atomic<bool>* cancel = nullptr) {
        auto copy = movie;
        return detectWithMethod(copy, bins, h, w, top, left, h + 11, w + 20, o, d, err, cancel);
    };
    DetectOutput one, three, gpu;
    auto options = beta;
    options.threads = 1;
    std::atomic<bool> canceled{true};
    require(!run(options, one, &canceled) && err == "Canceled", "Max 1.1 cancellation");
    require(run(options, one), "Max 1.1 detection");
    require(one.cnn.model == CnnModel::Max11RiboBeta && one.cnn.backend == "CPU" && one.cnn.builtinWeights &&
            one.cnn.weightsSha256 == max11::weightsSha256 && one.cnn.scale > 0 && !one.cnn.scan.empty() &&
            one.cnn.grid[0] >= 48 && one.meanImg.size() == size_t(h) * w && one.Vcorr.size() == size_t(h) * w, "Max 1.1 metadata");
    require(one.stat.size() >= 5 && one.stat.size() <= 9, "Max 1.1 finds the somata");
    double previous = 1.;
    int planted = 0;
    for (const auto& s : one.stat) {
        require(s.residualScore > 0 && s.residualScore <= previous && s.npix >= max11::minPixels && s.npix == int(s.lam.size()), "Max 1.1 score order");
        previous = s.residualScore;
        double sum = 0;
        for (int i = 0; i < s.npix; ++i) {
            require(unsigned(s.ypix[i] - top) < unsigned(h) && unsigned(s.xpix[i] - left) < unsigned(w) && s.lam[i] > 0, "Max 1.1 pixel in the crop");
            sum += s.lam[i];
        }
        require(std::abs(sum - 1.) < 1.e-5, "Max 1.1 weights");
        for (const auto& c : cells)
            planted += std::abs(s.residualCenter[0] - top - c[0]) <= 3 && std::abs(s.residualCenter[1] - left - c[1]) <= 3;
    }
    require(planted >= 5, "Max 1.1 centres on the somata");
    const auto same = [](const DetectOutput& a, const DetectOutput& b) {
        if (a.stat.size() != b.stat.size() || a.cnn.scale != b.cnn.scale || a.cnn.scan != b.cnn.scan || a.Vcorr != b.Vcorr) return false;
        for (size_t i = 0; i < a.stat.size(); ++i)
            if (a.stat[i].ypix != b.stat[i].ypix || a.stat[i].xpix != b.stat[i].xpix || a.stat[i].lam != b.stat[i].lam ||
                a.stat[i].residualScore != b.stat[i].residualScore) return false;
        return true;
    };
    options.threads = 3;
    require(run(options, three) && same(one, three), "Max 1.1: the same with any number of threads");
    options.cnnDevice = CnnDevice::Gpu;
    if (run(options, gpu)) {
        require(gpu.cnn.backend.rfind("OpenCL GPU", 0) == 0 && same(one, gpu), "Max 1.1: the GPU gives the values of the CPU");
        std::printf("Max 1.1ribo-beta: %s equals the CPU\n", gpu.cnn.backend.c_str());
    } else {
        require(err.find("GPU requested") != std::string::npos, "Max 1.1: a requested GPU does not fall back");
        std::printf("Max 1.1ribo-beta: no OpenCL GPU (%s)\n", err.c_str());
    }
    options.cnnDevice = CnnDevice::Auto;
    require(run(options, gpu) && same(one, gpu), "Max 1.1: Auto gives the same result");
    options.maxRois = 2;
    options.cnnDevice = CnnDevice::Cpu;
    require(run(options, three) && three.stat.size() == 2 && three.limitReached &&
            three.stat[0].ypix == one.stat[0].ypix && three.stat[1].residualScore == one.stat[1].residualScore, "Max 1.1 ROI limit");
    // Max 1.0N on the same bins: the network of Max 1.0, other values.
    DetectOutput plain, noisy;
    auto maxOptions = base;
    maxOptions.threads = 3;
    require(run(maxOptions, plain) && plain.cnn.weightsSha256 == residual::weightsSha256 && plain.cnn.model == CnnModel::Max10, "Max 1.0 detection");
    maxOptions.cnnModel = CnnModel::Max10N;
    require(run(maxOptions, noisy) && noisy.cnn.weightsSha256 == residual::weightsSha256N && noisy.cnn.model == CnnModel::Max10N &&
            noisy.cnn.builtinWeights, "Max 1.0N detection");
    nlohmann::json metadata = nlohmann::json::object();
    addCnnMetadata(metadata, base, plain);
    require(!metadata.contains("max_model") && metadata.at("cnn_model") == residual::modelId, "Max 1.0 metadata as before");
    metadata = nlohmann::json::object();
    addCnnMetadata(metadata, maxOptions, noisy);
    require(metadata.at("max_model") == "max-1.0n" && metadata.at("cnn_weights_sha256") == residual::weightsSha256N, "Max 1.0N metadata");
    metadata = nlohmann::json::object();
    addCnnMetadata(metadata, beta, one);
    require(metadata.at("max_model") == "max-1.1ribo-beta" && metadata.at("cnn_model") == max11::modelId &&
            metadata.at("cnn_scale") == one.cnn.scale && metadata.at("channels").size() == 26, "Max 1.1 metadata");
    require(cnnReport(one.cnn).rfind("neoSoma CNN Max 1.1ribo-beta, CPU, magnification x", 0) == 0 &&
            cnnReport(noisy.cnn).rfind("neoSoma CNN Max 1.0N, ", 0) == 0 && cnnReport(plain.cnn).rfind("neoSoma CNN 1.0 Max, ", 0) == 0,
            "Max model in the report");
}

void detector() {
    DetectOptions o;
    require(o.method == DetectMethod::NeoSoma && o.cnnDevice == CnnDevice::Auto, "defaults");
    o.method = DetectMethod::NeoSomaCnn;
    require(std::string(detectMethodName(o.method)) == "neosoma-cnn", "detector name");
    for (const auto mode : {CnnDevice::Cpu, CnnDevice::Auto, CnnDevice::Gpu})
        require(parseCnnDevice(cnnDeviceName(mode), o.cnnDevice) && o.cnnDevice == mode, "device round trip");
    require(!parseCnnDevice("other", o.cnnDevice), "unknown device");
    o.threads = 3;
    o.cnnDevice = CnnDevice::Cpu;
    DetectOutput d;
    std::string err;
    constexpr int top = 17, left = 21;
    auto run = [&](std::vector<float> movie, const std::atomic<bool>* cancel = nullptr) {
        return detectWithMethod(movie, frames, height, columns, top, left, height + 19, columns + 28, o, d, err, cancel);
    };
    const auto sample = synthetic();
    std::atomic<bool> canceled{true};
    require(!run(sample, &canceled) && err == "Canceled", "detector cancellation");
    o.area = std::make_shared<const std::vector<uint8_t>>(1, 1);
    require(!run(sample) && d.stat.empty(), "bad area");
    o.area.reset();
    require(!run({0.f}), "short input");
    require(run(std::vector<float>(sample.size(), 123.f)) && d.cnn.peaks == 0 && d.stat.empty(), "constant image");
    require(run(sample) && d.stat.size() == 5 && d.found == 5 && !d.limitReached, "detector count");
    require(d.cnn.backend == "CPU" && d.cnn.fallback.empty() && d.cnn.peaks >= d.found, "CPU metadata");
    require(d.meanImg.size() == height * columns && d.maxProj.size() == d.meanImg.size() &&
            d.Vcorr.size() == d.meanImg.size(), "cropped maps");
    double previous = 1.;
    for (const auto& s : d.stat) {
        require(s.cnnScore >= 0 && s.cnnScore <= previous && !core::finiteBits(s.somaScore), "rank score");
        previous = s.cnnScore;
        require(s.npix == int(s.lam.size()) && s.npixSoma == s.npix && s.npix > 0, "outline");
        double sum = 0;
        bool center = false;
        for (int i = 0; i < s.npix; ++i) {
            require(s.lam[i] > 0 && unsigned(s.ypix[i] - top) < height && unsigned(s.xpix[i] - left) < columns,
                    "pixel outside crop");
            center |= s.ypix[i] == s.med[0] && s.xpix[i] == s.med[1];
            sum += s.lam[i];
        }
        require(center && std::abs(sum - 1.) < 1.e-6, "centre or weight");
    }
    const auto all = d.stat;
    for (int limit = 1; limit < int(all.size()); ++limit) {
        o.maxRois = limit;
        require(run(sample) && d.limitReached && int(d.stat.size()) == limit, "ROI limit");
        require(d.cnn.refined <= limit, "limit refinement count");
        for (int i = 0; i < limit; ++i) {
            const auto& a = all[i];
            const auto& b = d.stat[i];
            require(a.med[0] == b.med[0] && a.med[1] == b.med[1] && a.cnnScore == b.cnnScore, "ROI limit rank");
            require(a.ypix == b.ypix && a.xpix == b.xpix && a.lam == b.lam, "ROI limit mask and weights");
        }
    }
    o.maxRois = 17;
    auto area = std::make_shared<std::vector<uint8_t>>(height * columns, 0);
    for (int y = 0; y < height; ++y) std::fill_n(area->begin() + y * columns, 35, 1);
    o.area = area;
    require(run(sample) && !d.stat.empty() && d.stat.size() < 5, "area count");
    for (const auto& s : d.stat)
        require(inDetectArea(o, s.med[0] - top, s.med[1] - left, height, columns), "centre outside area");
}

// The viewer can also receive frames from an already registered Source.
// Run that path, save the result and reopen it through the curation API.
void viewer() {
    const auto data = synthetic();
    ::s2p::Source source;
    source.W = columns;
    source.H = height;
    source.T = 2 * frames;
    source.fs = 2;
    source.planes.push_back({"synthetic"});
    source.frame = [&](int t, const std::vector<int>&, const std::vector<float*>& buffers) {
        // Two identical frames make one exact bin, independently of tau.
        std::copy_n(data.data() + (t / 2) * height * columns, height * columns, buffers.at(0));
        return true;
    };
    ::s2p::RunOptions options;
    options.threads = options.detect.threads = 3;
    options.detect.method = DetectMethod::NeoSomaCnn;
    options.detect.cnnDevice = CnnDevice::Cpu;
    options.tau = 2.5;
    std::string report, err;
    std::vector<::s2p::PlaneResult> result;
    const std::atomic<bool> stop{false};
    const auto id = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = fs::temp_directory_path() / ("neo2p_cnn_test_" + std::to_string(id));
    require(fs::create_directory(dir), "temporary directory");
    struct Cleanup {
        const fs::path& path;
        ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); }
    } cleanup{dir};
    options.binSize = source.T;
    require(!::s2p::run(source, options, dir, result, report, err, stop) &&
            err.find("at least two time bins") != std::string::npos, "viewer one bin");
    options.binSize = 0;
    if (!::s2p::run(source, options, dir, result, report, err, stop)) throw std::runtime_error(err);
    require(result.size() == 1 && result[0].rois == 5 && result[0].cells == 5, "viewer detection");
    ::s2p::PlaneData saved;
    if (!::s2p::loadPlane(result[0].dir, saved, err)) throw std::runtime_error(err);
    const auto& ops = saved.ops;
    require(ops.at("bin") == 2 && ops.at("nbinned") == frames && ops.at("detector") == "neosoma-cnn" &&
            ops.at("cnn_model") == fit::id && ops.at("cnn_device") == "cpu" && ops.at("cnn_backend") == "CPU" &&
            ops.at("cnn_wand") == true && ops.at("cnn_wand_changed") >= 0 &&
            ops.at("cnn_counts").size() == 8 && !ops.contains("cnn_fallback"), "viewer metadata");
    require(saved.stat.size() == 5 && saved.iscell.size() == 10 && saved.F.size() == 5 * source.T &&
            saved.Fneu.size() == saved.F.size() && saved.spks.size() == saved.F.size(), "viewer traces");
    auto bins = data;
    DetectOutput d;
    if (!detectWithMethod(bins, frames, height, columns, 0, 0, height, columns, options.detect, d, err))
        throw std::runtime_error(err);
    require(saved.stat.size() == d.stat.size(), "standalone count");
    for (size_t i = 0; i < saved.stat.size(); ++i) {
        const auto& a = saved.stat[i];
        const auto& b = d.stat[i];
        require(a.xpix == b.xpix && a.ypix == b.ypix && a.lam == b.lam && a.cnnScore == b.cnnScore &&
                a.med[0] == b.med[0] && a.med[1] == b.med[1], "viewer ROI round trip");
        require(saved.iscell[2 * i] == 1 && !core::finiteBits(saved.iscell[2 * i + 1]), "viewer classifier");
    }
    require(!::s2p::applyCnnClassifier(saved, .3, err), "reject non-CNN probabilities");
    options.classifier = kCnnClassifier;
    if (!::s2p::run(source, options, dir / "review", result, report, err, stop)) throw std::runtime_error(err);
    ::s2p::PlaneData review;
    if (!::s2p::loadPlane(result.at(0).dir, review, err)) throw std::runtime_error(err);
    require(review.stat.size() == 8 && review.iscell.size() == 16 && review.ops.at("cnn_extra_candidates") == true &&
            review.ops.at("detect").at("cnn_extra_candidates") == true && review.ops.at("classifier") == kCnnClassifier &&
            review.ops.at("cnn_classifier_cut") == cell_fit::threshold && review.ops.at("cnn_classifier_model") == cell_fit::id,
            "review metadata");
    const auto original = review.iscell;
    require(!::s2p::applyCnnClassifier(review, -1., err), "invalid classifier threshold");
    require(::s2p::applyCnnClassifier(review, 0., err), "apply CNN threshold");
    ::s2p::PlaneData reopened;
    if (!::s2p::loadPlane(result.at(0).dir, reopened, err)) throw std::runtime_error(err);
    for (size_t i = 0; i < review.stat.size(); ++i) {
        const double prob = original[2 * i + 1];
        require(core::finiteBits(prob) && original[2 * i] == double(prob >= cell_fit::threshold), "viewer CNN threshold");
        require(reopened.iscell[2 * i] == 1 && reopened.iscell[2 * i + 1] == prob, "preserve CNN score");
    }
    require(::s2p::applyCnnClassifier(reopened, cell_fit::threshold, err) && reopened.iscell == original,
            "restore CNN threshold");
    // A hand-drawn ROI must stay untouched even if a file has a spurious finite Prob.
    reopened.stat[0].manual = true;
    reopened.iscell[0] = 0;
    require(::s2p::applyCnnClassifier(reopened, 0., err) && reopened.iscell[0] == 0, "keep manual label");
    options.classifier.clear();
    // An inherited Suite2p high_pass setting must not reserve its noise buffers for CNN.
    BinningTestHooks budget;
    budget.availableBytes = 1024 * 1024;
    options.binningTestHooks = &budget;
    options.detect.highpassTime = 5;
    auto& filters = options.preprocessing.filters;
    filters.xy = preprocess::FilterKind::Median;
    filters.x = filters.y = 3;
    for (const auto scope : {preprocess::FilterScope::Signal, preprocess::FilterScope::Detect}) {
        filters.scope = scope;
        const auto name = scope == preprocess::FilterScope::Signal ? "filtered" : "detect";
        if (!::s2p::run(source, options, dir / name, result, report, err, stop)) throw std::runtime_error(err);
        require(result.size() == 1 && result[0].rois > 0 && budget.slots == 1, "filtered viewer");
    }
}

// Optional end-to-end check of the registered-source GUI path with an
// external model. Two identical frames at 2 Hz reconstruct each input bin.
void maxAdjacentWeights(const fs::path& weights, const fs::path& root) {
    using residual::WeightSearch;
    using residual::selectAdjacentWeights;
    const auto dir = fs::absolute(root / "viewer");
    require(fs::create_directory(dir), "Max test viewer directory");
    std::string path, digest;
    require(selectAdjacentWeights(".", path, digest) == WeightSearch::Invalid &&
            selectAdjacentWeights({}, path, digest) == WeightSearch::Invalid, "Max never searches the working directory");
    require(selectAdjacentWeights(dir, path, digest) == WeightSearch::Missing, "Max missing adjacent model");
    const auto file = dir / fs::u8path(u8"外部 Max.N2PM");
    require(fs::copy_file(weights, file), "Max copy for viewer selection");
    require(selectAdjacentWeights(dir, path, digest) == WeightSearch::Selected &&
            path == normalizedLogicalPath(file).u8string() && digest.size() == 64, "Max single checked file");
    DetectOptions run;
    run.method = DetectMethod::NeoSomaResidualCnn;
    run.cnnWeights = path;
    run.cnnWeightsSha256 = digest;
    std::string err;
    require(residual::prepare(run, err), "Max selected file passes run verification");
    const auto selected = digest;
    path.clear();
    require(selectAdjacentWeights(dir, path, digest) == WeightSearch::Unchanged && path.empty() &&
            digest == selected, "Max saved hash takes precedence");
    path = "manual.n2pm";
    digest.clear();
    require(selectAdjacentWeights(dir, path, digest) == WeightSearch::Unchanged && path == "manual.n2pm" &&
            digest.empty(), "Max manual path takes precedence");
    path.clear();
    const auto bad = dir / "bad.n2pm";
    std::ofstream(bad, std::ios::binary) << "invalid";
    require(selectAdjacentWeights(dir, path, digest) == WeightSearch::Multiple && path.empty() && digest.empty(),
            "Max ambiguous adjacent models");
    fs::remove(file);
    require(selectAdjacentWeights(dir, path, digest) == WeightSearch::Invalid && path.empty() && digest.empty(),
            "Max rejects corrupt adjacent model");
    fs::remove(bad);
    // The viewer's folders: the executable's, then ~/.neo2p (macOS: ~/.neo2p alone).
    using residual::selectWeights;
    const auto home = fs::absolute(root / "home");
    require(fs::create_directory(home), "Max test home directory");
    const std::vector<fs::path> folders{dir, home};
    require(selectWeights(folders, path, digest) == WeightSearch::Missing &&
            selectWeights({root / "absent", fs::path(".")}, path, digest) == WeightSearch::Missing,
            "Max skips missing and relative folders");
    const auto user = home / "user.n2pm";
    require(fs::copy_file(weights, user), "Max copy for the user folder");
    require(selectWeights(folders, path, digest) == WeightSearch::Selected &&
            path == normalizedLogicalPath(user).u8string() && digest == selected, "Max model in the user folder");
    require(selectWeights(folders, path, digest) == WeightSearch::Unchanged, "Max selection kept");
    path.clear();
    digest.clear();
    require(fs::copy_file(weights, file), "Max copy beside the executable");
    require(selectWeights(folders, path, digest) == WeightSearch::Selected &&
            path == normalizedLogicalPath(file).u8string(), "Max executable folder first");
    path.clear();
    digest.clear();
    std::ofstream(bad, std::ios::binary) << "invalid";
    require(selectWeights(folders, path, digest) == WeightSearch::Multiple && path.empty() && digest.empty(),
            "Max ambiguity beside the executable is not overridden");
    fs::remove(file);
    fs::remove(bad);
    std::ofstream(home / "bad.n2pm", std::ios::binary) << "invalid";
    require(selectWeights(folders, path, digest) == WeightSearch::Multiple && path.empty() && digest.empty(),
            "Max ambiguous user folder");
    fs::remove(home / "bad.n2pm");
    fs::remove(user);
    fs::remove(home);
    fs::remove(dir);
}

// Without a file the built-in weights are used, as when no .n2pm is beside the viewer nor in ~/.neo2p. The same
// weights given as an external file detect the same ROIs. The results say which of the two a run used.
void maxBuiltinWeights() {
    const auto dir = fs::temp_directory_path() /
        ("neo2p-max-builtin-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Remove {
        fs::path path;
        ~Remove() { std::error_code ec; fs::remove_all(path, ec); }
    } remove{dir};
    require(fs::create_directory(dir), "Max test directory");
    std::string path, digest, err;
    require(residual::selectWeights({dir / "none", dir}, path, digest) == residual::WeightSearch::Missing &&
            path.empty() && digest.empty(), "Max no external file");
    DetectOptions builtin;
    builtin.method = DetectMethod::NeoSomaResidualCnn;
    builtin.cnnDevice = CnnDevice::Cpu;
    auto pinned = builtin;
    require(residual::prepare(pinned, err) && pinned.cnnWeights.empty() &&
            pinned.cnnWeightsSha256 == residual::weightsSha256, "Max built-in weights");
    require(residual::prepare(pinned, err), "Max built-in weights with their saved hash");
    pinned.cnnWeightsSha256 = std::string(64, '0');
    require(!residual::prepare(pinned, err) && err.find("SHA-256 mismatch") != std::string::npos,
            "Max built-in weights do not replace the saved ones");
    const auto file = dir / "external.n2pm";
    {
        const auto bytes = residual::builtinWeights();
        std::ofstream out(file, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
        require(bool(out), "Max external copy");
    }
    auto external = builtin;
    external.cnnWeights = (dir / "absent.n2pm").u8string();
    require(!residual::prepare(external, err) && err.find("cannot open weights") != std::string::npos,
            "Max missing external file is an error");
    external.cnnWeights = file.u8string();

    // A preset leaves out a file kept with the recording, but not which weights it was.
    ::s2p::RunOptions settings;
    settings.detect = external;
    settings.detect.cnnWeightsSha256 = std::string(64, 'a');
    const auto portable = portableSignalSettings(signalSettings(settings, 0, 1), false, 1, 1, {dir});
    require(portable.at("detection").at("cnnWeights") == "" &&
            portable.at("detection").at("cnnWeightsSha256") == settings.detect.cnnWeightsSha256, "Max portable preset");

    // Round cells that are active at different times.
    ::s2p::Source source;
    source.W = 140;
    source.H = 128;
    source.T = 80;
    source.fs = 2;
    source.planes.push_back({"Max built-in"});
    source.frame = [&](int t, const std::vector<int>&, const std::vector<float*>& buffers) {
        for (int y = 0; y < source.H; ++y)
            for (int x = 0; x < source.W; ++x) {
                float v = 200 + float((x * 31 + y * 17 + t * 53 + x * y % 23) % 29);
                for (int i = 0; i < 6; ++i) {
                    const float dy = float(y - 36 - 50 * (i / 3)), dx = float(x - 30 - 40 * (i % 3));
                    v += (t / 8 % 6 == i ? 900.f : 250.f) * std::exp(-(dx * dx + dy * dy) / 32);
                }
                buffers.at(0)[size_t(y) * source.W + x] = v;
            }
        return true;
    };
    std::vector<RoiStat> found[2];
    for (const bool own : {true, false}) {
        ::s2p::RunOptions options;
        options.threads = options.detect.threads = 4;
        options.detect = own ? builtin : external;
        options.tau = .7;
        std::string report;
        std::vector<::s2p::PlaneResult> result;
        const std::atomic<bool> stop{false};
        const auto folder = dir / (own ? "builtin" : "external");
        require(fs::create_directory(folder), "Max output directory");
        if (!::s2p::run(source, options, folder, result, report, err, stop)) throw std::runtime_error(err);
        ::s2p::PlaneData saved;
        require(result.size() == 1, "Max built-in plane");
        if (!::s2p::loadPlane(result[0].dir, saved, err)) throw std::runtime_error(err);
        require(saved.ops.at("cnn_weights_builtin") == own &&
                saved.ops.at("cnn_weights") == (own ? std::string() : normalizedLogicalPath(file).u8string()) &&
                saved.ops.at("cnn_weights_sha256") == residual::weightsSha256, "Max weights in the results");
        found[own] = saved.stat;
    }
    require(found[0].size() >= 4 && found[0].size() == found[1].size(), "Max ROIs of both weights");
    for (size_t i = 0; i < found[0].size(); ++i)
        require(found[0][i].xpix == found[1][i].xpix && found[0][i].ypix == found[1][i].ypix &&
                found[0][i].lam == found[1][i].lam && found[0][i].residualScore == found[1][i].residualScore,
                "Max ROIs of the built-in and the external weights");
}

void maxViewer(const fs::path& weights, const fs::path& path, const fs::path& dest) {
    std::vector<int64_t> shape;
    std::vector<float> movie;
    require(readNpyAs(path, "<f4", shape, movie) && shape.size() == 3, "expected float32 movie");
    require(fs::create_directory(dest), "use a new output directory");
    maxAdjacentWeights(weights, dest);
    for (const bool matched : {false, true}) {
        ::s2p::Source source;
        source.T = 2 * int(shape[0]);
        source.H = int(shape[1]);
        source.W = int(shape[2]);
        source.fs = 2;
        source.planes.push_back({"Max test"});
        source.frame = [&](int t, const std::vector<int>&, const std::vector<float*>& buffers) {
            const size_t n = size_t(source.H) * source.W;
            std::copy_n(movie.data() + (t / 2) * n, n, buffers.at(0));
            return true;
        };
        ::s2p::RunOptions options;
        options.threads = options.detect.threads = 4;
        options.detect.method = DetectMethod::NeoSomaResidualCnn;
        options.detect.cnnDevice = CnnDevice::Cpu;
        options.detect.cnnWeights = weights.u8string();
        options.detect.cnnMatchDiameter = matched;
        options.detect.diameter[0] = options.detect.diameter[1] = matched ? 5 : 12;
        options.tau = .7;
        std::string report, err;
        std::vector<::s2p::PlaneResult> result;
        const std::atomic<bool> stop{false};
        const auto folder = dest / (matched ? "matched" : "plain");
        require(fs::create_directory(folder), "use a new output directory");
        if (!::s2p::run(source, options, folder, result, report, err, stop)) throw std::runtime_error(err);
        require(result.size() == 1, "Max registered plane");
        ::s2p::PlaneData saved;
        if (!::s2p::loadPlane(result[0].dir, saved, err)) throw std::runtime_error(err);
        const auto& ops = saved.ops;
        require(ops.at("bin") == 2 && ops.at("nbinned") == shape[0] && ops.at("detector") == "neosoma-residual-cnn" &&
                ops.at("cnn_model") == residual::modelId && ops.at("cnn_backend") == "CPU" &&
                ops.at("cnn_weights") == normalizedLogicalPath(weights).u8string() && !ops.contains("cnn_wand") &&
                ops.contains("cnn_match") == matched, "Max registered metadata");
        DetectOutput d;
        auto bins = movie;  // released by the detection
        if (!detectWithMethod(bins, int(shape[0]), source.H, source.W, 0, 0, source.H, source.W, options.detect, d, err))
            throw std::runtime_error(err);
        require(saved.stat.size() == d.stat.size() && saved.F.size() == d.stat.size() * source.T &&
                saved.Fneu.size() == saved.F.size() && saved.spks.size() == saved.F.size(), "Max registered traces");
        for (size_t i = 0; i < saved.stat.size(); ++i) {
            const auto& a = saved.stat[i];
            const auto& b = d.stat[i];
            require(a.xpix == b.xpix && a.ypix == b.ypix && a.lam == b.lam && a.residualScore == b.residualScore &&
                    a.residualCenter == b.residualCenter && !core::finiteBits(a.cnnScore), "Max registered ROI round trip");
        }
        std::printf("Max registered source and standalone agree on %zu ROIs, %d frames%s\n", d.stat.size(), source.T,
                    matched ? ", diameter matched" : "");
    }
}

// Optional parity checks use external, binned movies. No annotations or recordings are bundled.
void inspect(const fs::path& path, const fs::path& dest, const char* gpuName) {
    std::vector<int64_t> shape;
    std::vector<float> movie;
    require(readNpyAs(path, "<f4", shape, movie) && shape.size() == 3, "expected float32 movie");
    fs::create_directories(dest);
    ThreadPool pool;
    Image image;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    if (!project(movie, int(shape[0]), int(shape[1]), int(shape[2]), image, pool, nullptr, err))
        throw std::runtime_error(err);
    const auto t1 = std::chrono::steady_clock::now();
    std::printf("projection %.3f s\n", std::chrono::duration<double>(t1 - t0).count());
    require(writeNpy(dest / "input.npy", "<f4", {image.h, image.w, inputs}, image.input), "save projection");
    auto engine = gpuName ? gpu(err, gpuName) : cpu();
    if (!engine) throw std::runtime_error(err);
    Prediction pred;
    DetectOptions options;
    if (!predict(image, options, *engine, pred, pool, nullptr, err)) throw std::runtime_error(err);
    const auto t2 = std::chrono::steady_clock::now();
    std::printf("%s %.3f s, %zu peaks\n", engine->name().c_str(), std::chrono::duration<double>(t2 - t1).count(),
                pred.peaks.size());
    std::vector<float> peaks;
    std::vector<unsigned char> masks;
    for (const auto& p : pred.peaks) {
        peaks.insert(peaks.end(), {float(p.y), float(p.x), p.center, float(p.foreground)});
        masks.insert(masks.end(), p.mask.begin(), p.mask.end());
    }
    const auto n = int64_t(pred.peaks.size());
    require(writeNpy(dest / "peaks.npy", "<f4", {n, 4}, peaks), "save peaks");
    require(writeNpy(dest / "masks.npy", "|u1", {n, side, side}, masks), "save masks");
    Selection selection;
    if (!select(image, pred, selection, pool, nullptr, err)) throw std::runtime_error(err);
    std::vector<float> choices;
    for (auto p : selection.picked) choices.insert(choices.end(), {float(p.index), p.score});
    std::vector<int> counts(selection.counts.begin(), selection.counts.end());
    require(writeNpy(dest / "selected.npy", "<f4", {int64_t(selection.picked.size()), 2}, choices), "save ranks");
    require(writeNpy(dest / "counts.npy", "<i4", {8}, counts), "save counts");
    std::printf("%zu selected\n", selection.picked.size());
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 5 && std::string(argv[1]) == "--max-weights")
            maxViewer(fs::u8path(argv[2]), fs::u8path(argv[3]), fs::u8path(argv[4]));
        else if (argc == 3 || ((argc == 4 || argc == 5) && std::string(argv[3]) == "--gpu"))
            inspect(fs::u8path(argv[1]), fs::u8path(argv[2]), argc == 5 ? argv[4] : argc == 4 ? "" : nullptr);
        else if (argc == 1) {
            projections();
            network();
            denseField();
            refinement();
            scaleCoordinates();
            scaleCandidates();
            classification();
            settings();
            maxSettings();
            maxArithmetic();
            maxMeans();
            maxAnchorProducts();
            maxSignedBrightness();
            maxDecode();
            maxMatchDecode();
            maxMatchFeatures();
            maxMatchErrors();
            maxBuiltinWeights();
            maxModels();
            detector();
            matchArithmetic();
            matchResampling();
            matchProjection();
            matchMasks();
            matchSettings();
            matchDetector();
            viewer();
        }
        else throw std::runtime_error("expected no arguments or [--max-weights FILE.n2pm] BINS.npy NEW_DIR");
        std::puts("neoSoma CNN tests passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
