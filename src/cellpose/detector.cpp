// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "cellpose/detector.h"
#include "motion_correct.h"
#include "s2p_shared.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace neo2p::cellpose {
namespace {

double seconds(std::chrono::steady_clock::time_point since) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
}

// NaN (no sample) as the smallest finite value: dark, as a place without signal. All NaN: zeros.
std::vector<float> filled(const std::vector<float>& image) {
    float lowest = std::numeric_limits<float>::infinity();
    for (float v : image)
        if (std::isfinite(v)) lowest = std::min(lowest, v);
    if (!std::isfinite(lowest)) return std::vector<float>(image.size(), 0.f);
    std::vector<float> out(image);
    for (float& v : out)
        if (!std::isfinite(v)) v = lowest;
    return out;
}

size_t pixelOf(const RoiStat& roi, size_t i, int fullW) { return size_t(roi.ypix[i]) * size_t(fullW) + size_t(roi.xpix[i]); }

}  // namespace

Projections projections(const std::vector<float>& movie, int bins, int h, int w, ThreadPool& pool) {
    Projections out;
    out.h = h, out.w = w;
    const size_t area = size_t(h) * size_t(w);
    out.mean.assign(area, std::numeric_limits<float>::quiet_NaN());
    out.maximum.assign(area, std::numeric_limits<float>::quiet_NaN());
    if (bins < 1 || movie.size() != area * size_t(bins)) return out;
    const int parts = std::max(1, std::min(h, pool.size()));
    pool.run(parts, [&](int part) {
        const int from = int(int64_t(h) * part / parts), to = int(int64_t(h) * (part + 1) / parts);
        const size_t count = size_t(to - from) * size_t(w), start = size_t(from) * size_t(w);
        std::vector<double> sum(count, 0.);
        std::vector<int> samples(count, 0);
        std::vector<float> highest(count, -std::numeric_limits<float>::infinity());
        for (int b = 0; b < bins; ++b) {
            const float* frame = movie.data() + size_t(b) * area + start;
            for (size_t i = 0; i < count; ++i) {
                const float v = frame[i];
                if (!std::isfinite(v)) continue;
                sum[i] += v, ++samples[i];
                if (v > highest[i]) highest[i] = v;
            }
        }
        for (size_t i = 0; i < count; ++i)
            if (samples[i]) out.mean[start + i] = float(sum[i] / samples[i]), out.maximum[start + i] = highest[i];
    });
    return out;
}

std::shared_ptr<const Projections> keep(const std::vector<float>& movie, int bins, int h, int w, int threads) {
    ThreadPool pool(threads);
    return std::make_shared<const Projections>(projections(movie, bins, h, w, pool));
}

std::vector<float> inputImage(const Projections& p, const DetectOptions& options, ThreadPool& pool) {
    if (options.cellposeImage == CellposeImage::Max) return filled(p.maximum);
    std::vector<float> mean = filled(p.mean);
    if (options.cellposeImage == CellposeImage::Mean) return mean;
    const int scale = std::max(1, int(std::lround(options.diameter[1])));
    const double aspect = options.diameter[1] > 0 ? options.diameter[0] / options.diameter[1] : 1.;
    return enhancedMean(mean, p.h, p.w, scale, aspect, pool);
}

std::vector<RoiStat> rois(const std::vector<int>& labels, int count, int h, int w, int y0, int x0) {
    std::vector<RoiStat> stat(size_t(std::max(0, count)));
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const int label = labels[size_t(y) * size_t(w) + size_t(x)];
            if (label < 1 || label > count) continue;
            stat[size_t(label - 1)].ypix.push_back(y + y0), stat[size_t(label - 1)].xpix.push_back(x + x0);
        }
    std::vector<RoiStat> out;
    for (auto& roi : stat) {
        const size_t n = roi.ypix.size();
        if (!n) continue;  // (a label without pixels: none after fillAndFilter)
        double cy = 0, cx = 0;
        for (size_t i = 0; i < n; ++i) cy += roi.ypix[i], cx += roi.xpix[i];
        cy /= double(n), cx /= double(n);
        double nearest = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < n; ++i) {
            const double dy = roi.ypix[i] - cy, dx = roi.xpix[i] - cx, d = dy * dy + dx * dx;
            if (d < nearest) nearest = d, roi.med[0] = roi.ypix[i], roi.med[1] = roi.xpix[i];
        }
        roi.lam.assign(n, 1.f / float(n));
        roi.detectedBy = detectorName;
        out.push_back(std::move(roi));
    }
    return out;
}

bool prepare(DetectOptions& options, bool download, std::string& err, const Progress& progress, Cancel cancel,
             const std::function<void(const std::string&)>& note) {
    if (options.cellposeLoaded) return true;
    std::shared_ptr<const Model> model;
    if (!obtain(options.cellposeModel, download, model, err, progress, cancel, note)) return false;
    options.cellposeLoaded = std::move(model);
    return true;
}

bool find(const std::vector<float>& movie, int bins, int h, int w, int y0, int x0, int fullH, int fullW,
          const DetectOptions& options, Candidates& found, std::string& err, Cancel cancel) {
    try {
        found = {};
        if (stopped(cancel)) return err = "Canceled", false;
        if (bins < 1 || h < 1 || w < 1 || fullH < h || fullW < w || y0 < 0 || x0 < 0 || y0 > fullH - h || x0 > fullW - w ||
            size_t(h) * size_t(w) * size_t(bins) != movie.size() || (options.area && options.area->size() != size_t(h) * size_t(w)))
            return err = std::string(name) + ": invalid image, crop or detection area", false;
        DetectOptions pinned = options;
        if (!prepare(pinned, false, err, {}, cancel)) return false;
        const Model& model = *pinned.cellposeLoaded;
        ThreadPool pool(options.threads);
        if (options.cellposeProjections) {
            if (options.cellposeProjections->h != h || options.cellposeProjections->w != w ||
                options.cellposeProjections->mean.size() != size_t(h) * size_t(w) ||
                options.cellposeProjections->maximum.size() != size_t(h) * size_t(w))
                return err = std::string(name) + ": the projections given are not of this crop", false;
            found.projections = *options.cellposeProjections;
        } else {
            found.projections = projections(movie, bins, h, w, pool);
        }
        if (stopped(cancel)) return err = "Canceled", false;
        std::vector<float> image = inputImage(found.projections, options, pool);
        normalize(image);
        std::unique_ptr<Engine> engine;
        std::string noGraphics;
        if (options.cnnDevice == CnnDevice::Gpu) engine = graphics(model, noGraphics);
        if (!engine) engine = processor(pool);
        found.run.backend = engine->label();
        found.run.modelSha256 = model.sha256;
        auto start = std::chrono::steady_clock::now();
        Fields f;
        if (!fields(model, *engine, image, h, w, f, pool, cancel, err)) return err == "Canceled" ? false : (err = std::string(name) + ": " + err, false);
        found.run.networkSeconds = seconds(start);
        start = std::chrono::steady_clock::now();
        std::vector<int> labels;
        int count = 0;
        if (!masks(f, labels, count, err, cancel)) return err == "Canceled" ? false : (err = std::string(name) + ": " + err, false);
        found.run.maskSeconds = seconds(start);
        found.run.masks = count;
        admit(rois(labels, count, h, w, y0, x0), h, w, y0, x0, fullH, fullW, options, found);
        found.probability.resize(f.probability.size());
        for (size_t i = 0; i < f.probability.size(); ++i) found.probability[i] = 1.f / (1.f + std::exp(-f.probability[i]));
        if (stopped(cancel)) return err = "Canceled", false;
        return true;
    } catch (const std::bad_alloc&) {
        return err = std::string(name) + ": out of memory", false;
    } catch (const std::exception& e) {
        return err = stopped(cancel) ? "Canceled" : std::string(name) + ": " + e.what(), false;
    }
}

void admit(std::vector<RoiStat> all, int h, int w, int y0, int x0, int fullH, int fullW, const DetectOptions& options,
           Candidates& found) {
    for (auto& roi : all) {
        if (!inDetectArea(options, roi.med[0] - y0, roi.med[1] - x0, h, w)) {
            ++found.run.outside;
            continue;
        }
        found.stat.push_back(std::move(roi));
    }
    // The masks are Cellpose-SAM's as they are: neo2p's statistics without its soma crop and its filters.
    DetectOptions stats = options;
    stats.somaCrop = false, stats.maxOverlap = 1, stats.npixNormMin = 0, stats.npixNormMax = std::numeric_limits<double>::max();
    roiStats(found.stat, fullH, fullW, stats);
}

void alone(Candidates found, const DetectOptions& options, DetectOutput& out) {
    out = {};
    out.cellpose = found.run;
    out.limitReached = options.maxRois > 0 && int(found.stat.size()) > options.maxRois;
    if (out.limitReached) found.stat.resize(size_t(options.maxRois));
    out.cellpose.added = int(found.stat.size());
    out.stat = std::move(found.stat);
    out.found = int(out.stat.size());
    out.meanImg = filled(found.projections.mean), out.maxProj = filled(found.projections.maximum);
    out.Vcorr = std::move(found.probability);
    out.spatscalePix = std::max(1, int(std::lround(options.diameter[1])));
}

void join(DetectOutput& first, Candidates found, const char* firstName, int fullH, int fullW, const DetectOptions& options) {
    CellposeRun run = found.run;
    run.first = int(first.stat.size());
    // The ROIs of the first detector at each pixel (they may overlap one another).
    const size_t area = size_t(fullH) * size_t(fullW);
    std::vector<int> begin(area + 1, 0);
    for (auto& roi : first.stat) {
        roi.detectedBy = firstName;
        for (size_t i = 0; i < roi.ypix.size(); ++i) ++begin[pixelOf(roi, i, fullW) + 1];
    }
    for (size_t p = 0; p < area; ++p) begin[p + 1] += begin[p];
    std::vector<int> owners(static_cast<size_t>(begin[area])), next(begin.begin(), begin.end() - 1);
    for (size_t r = 0; r < first.stat.size(); ++r)
        for (size_t i = 0; i < first.stat[r].ypix.size(); ++i) owners[size_t(next[pixelOf(first.stat[r], i, fullW)]++)] = int(r);
    std::vector<int> shared(first.stat.size(), 0), touched;
    std::vector<uint8_t> occupied(area, 0);
    for (size_t p = 0; p < area; ++p) occupied[p] = begin[p + 1] > begin[p];
    const size_t firstCount = first.stat.size();
    bool limited = first.limitReached;
    for (auto& roi : found.stat) {
        const size_t n = roi.ypix.size();
        size_t inFirst = 0;
        touched.clear();
        for (size_t i = 0; i < n; ++i) {
            const size_t p = pixelOf(roi, i, fullW);
            inFirst += begin[p + 1] > begin[p];
            for (int k = begin[p]; k < begin[p + 1]; ++k)
                if (!shared[size_t(owners[size_t(k)])]++) touched.push_back(owners[size_t(k)]);
        }
        // The first detector's ROI that shares the largest part of the smaller mask (the earliest of equals).
        std::sort(touched.begin(), touched.end());
        int same = -1;
        double largest = 0;
        for (int r : touched) {
            const double share = double(shared[size_t(r)]) / double(std::min(n, first.stat[size_t(r)].ypix.size()));
            if (share > largest) largest = share, same = r;
            shared[size_t(r)] = 0;
        }
        if (same >= 0 && largest >= duplicateShare) {
            ++run.duplicates;
            RoiStat& both = first.stat[size_t(same)];
            if (both.detectedBy == firstName) both.detectedBy += std::string("+") + detectorName;
            continue;
        }
        if (double(inFirst) > coveredShare * double(n)) {
            ++run.covered;
            continue;
        }
        if (options.maxRois > 0 && int(first.stat.size()) >= options.maxRois) {
            limited = true;
            break;
        }
        ++run.added;
        first.stat.push_back(std::move(roi));
    }
    first.limitReached = limited;
    first.found += run.added;
    if (first.stat.size() != firstCount) {
        // Which pixels are in more than one ROI, for the extraction: counted again over all of them.
        std::vector<uint8_t> times(area, 0);
        for (const auto& roi : first.stat)
            for (size_t i = 0; i < roi.ypix.size(); ++i) {
                uint8_t& t = times[pixelOf(roi, i, fullW)];
                if (t < 2) ++t;
            }
        for (auto& roi : first.stat) {
            roi.overlap.resize(roi.ypix.size());
            for (size_t i = 0; i < roi.ypix.size(); ++i) roi.overlap[i] = times[pixelOf(roi, i, fullW)] > 1;
        }
    }
    first.cellpose = run;
}

}  // namespace neo2p::cellpose
