// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "cnn/select.h"
#include "cnn/refine.h"
#include "cnn/gpu.h"
#include "cnn/fit.h"
#include "cnn/cell_fit.h"
#include "cnn/classifier.h"
#include "cnn/scale.h"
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
#include "stat_io.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <stdexcept>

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
        else invalid[key] = 5;
        bool rejected = false;
        try {
            readDetectionSettings(invalid, options);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        require(rejected, "invalid settings");
    }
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
        if (argc == 3 || ((argc == 4 || argc == 5) && std::string(argv[3]) == "--gpu"))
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
            detector();
            viewer();
        }
        else throw std::runtime_error("expected no arguments or a binned movie and output directory");
        std::puts("neoSoma CNN tests passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
