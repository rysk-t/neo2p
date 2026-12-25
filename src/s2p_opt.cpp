// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "finite_bits.h"
#include "local_cache.h"  // localcache::tempDir: the run's temporary files
#include "s2p_opt.h"
#include "run_path.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <limits>
#include <numeric>
#include "s2p_score_cache.h"
#include "shape.h"

#include "lccd.h"
#include "detect_prepared.h"
#include "motion_correct.h"
#include "s2p_shared.h"
#include "soma_search.h"
#include "text.h"

namespace neo2p {
bool pcaDenoise(std::vector<float>& mov, int nb, int h, int w, int block, int threads, bool ownOnly,
                core::motion::ThreadPool* borrowed, size_t workspaceBytes, bool failWorker,
                const std::atomic<bool>* cancel = nullptr);
}

namespace s2p {
namespace {
namespace fs = std::filesystem;
using neo2p::core::vproc::detail::fmt;
using neo2p::core::motion::ThreadPool;
using Clock = std::chrono::steady_clock;
constexpr double nan = std::numeric_limits<double>::quiet_NaN();

double elapsed(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

struct Crop {
    int y = 0, x = 0, h = 0, w = 0;
};

bool tiled(int h, int w) { return size_t(h) * w > 640u * 640u; }

// Per-pixel temporal variance averaged within each candidate tile (legacy detectors).
// For NeoSoma, measure a spatially local residual's lag-one excess at sparsely sampled pixels:
// a very bright but noisy area should not win merely because its shot noise has high variance.
class Activity {
public:
    explicit Activity(size_t pixels, int h, int w, const DetectOptions& options) {
        if (pixels && options.method == neo2p::DetectMethod::NeoSoma) {
            h_ = h, w_ = w;
            dy_ = neo2p::core::finiteBits(options.diameter[0]) ? int(std::clamp(options.diameter[0], 2.0, 200.0)) : 12;
            dx_ = neo2p::core::finiteBits(options.diameter[1]) ? int(std::clamp(options.diameter[1], 2.0, 200.0)) : 12;
            gridW_ = (w + stride_ - 1) / stride_;
            pixels = size_t((h + stride_ - 1) / stride_) * gridW_;
            previous_.assign(pixels, std::numeric_limits<float>::quiet_NaN());
            diffSquare_.resize(pixels), pairs_.resize(pixels);
        }
        sum_.resize(pixels), square_.resize(pixels), count_.resize(pixels);
    }
    void add(const float* frame) {
        if (gridW_) {
            for (int y = 0; y < h_; y += stride_)
                for (int x = 0; x < w_; x += stride_) {
                    const size_t i = size_t(y / stride_) * gridW_ + x / stride_;
                    double v = frame[size_t(y) * w_ + x], surround = 0;
                    int n = 0;
                    const auto sample = [&](int yy, int xx) {
                        if (yy < 0 || yy >= h_ || xx < 0 || xx >= w_) return;
                        const float value = frame[size_t(yy) * w_ + xx];
                        if (neo2p::core::finiteBits(value)) surround += value, ++n;
                    };
                    sample(y - dy_, x), sample(y + dy_, x), sample(y, x - dx_), sample(y, x + dx_);
                    if (!neo2p::core::finiteBits(v) || !n) {
                        previous_[i] = std::numeric_limits<float>::quiet_NaN();
                        continue;
                    }
                    v -= surround / n;
                    sum_[i] += v, square_[i] += v * v, ++count_[i];
                    if (neo2p::core::finiteBits(previous_[i])) {
                        const double d = v - previous_[i];
                        diffSquare_[i] += d * d, ++pairs_[i];
                    }
                    previous_[i] = float(v);
                }
            return;
        }
        add(frame, 0, sum_.size());
    }
    void add(const float* frame, size_t first, size_t last) {
        for (size_t i = first; i < last; ++i) {
            const double v = frame[i];
            if (!neo2p::core::finiteBits(v)) continue;
            sum_[i] += v;
            square_[i] += v * v;
            ++count_[i];
        }
    }
    Crop tile(int h, int w) const {
        Crop best{0, 0, std::min(h, 512), std::min(w, 512)};
        const int dy = h - best.h, dx = w - best.w;
        double most = -1;
        for (int y0 : {dy / 2, 0, dy})
            for (int x0 : {dx / 2, 0, dx}) {
                double variance = 0;
                if (gridW_) {
                    int sampled = 0;
                    for (int y = (y0 + stride_ - 1) / stride_ * stride_; y < y0 + best.h; y += stride_)
                        for (int x = (x0 + stride_ - 1) / stride_ * stride_; x < x0 + best.w; x += stride_) {
                            ++sampled;
                            const size_t i = size_t(y / stride_) * gridW_ + x / stride_;
                            if (count_[i] < 4 || pairs_[i] < 3) continue;
                            const double mean = sum_[i] / count_[i], v = square_[i] / count_[i] - mean * mean;
                            if (v > 0) variance += std::clamp(1 - 0.5 * diffSquare_[i] / (pairs_[i] * v), 0.0, 1.0);
                        }
                    variance /= std::max(1, sampled);
                    if (variance > most) most = variance, best.y = y0, best.x = x0;
                    continue;
                }
                for (int y = y0; y < y0 + best.h; ++y)
                    for (int x = x0; x < x0 + best.w; ++x) {
                        const size_t i = size_t(y) * w + x;
                        if (count_[i] < 2) continue;
                        const double mean = sum_[i] / count_[i];
                        variance += std::max(0.0, square_[i] / count_[i] - mean * mean);
                    }
                if (variance > most) most = variance, best.y = y0, best.x = x0;
            }
        return best;
    }

private:
    std::vector<double> sum_, square_;
    std::vector<int> count_;
    static constexpr int stride_ = 4;
    int h_ = 0, w_ = 0, gridW_ = 0, dy_ = 0, dx_ = 0;
    std::vector<float> previous_;
    std::vector<double> diffSquare_;
    std::vector<int> pairs_;
};

void recordCrop(OptimizeResult& out, int y0, int x0, const Crop& tile) {
    out.cropY0 = y0 + tile.y, out.cropY1 = out.cropY0 + tile.h;
    out.cropX0 = x0 + tile.x, out.cropX1 = out.cropX0 + tile.w;
}

class BinSpool {
public:
    ~BinSpool() {
        file.close();
        if (dir_.empty()) return;
        std::error_code ec;
        neo2p::removeRunTree(dir_,ec);
    }
    bool open() {
        std::error_code ec;
        const auto base = neo2p::core::localcache::tempDir(ec);  // the local cache's _temp, else TEMP 
        if (ec) return false;
        dir_=neo2p::createRunScratch(base,"neo2p-optimize-",48,ec);
        if(dir_.empty())return false;
        file.open(neo2p::ioPath(dir_ / "bins.f32"), std::ios::binary | std::ios::in | std::ios::out | std::ios::trunc);
        return bool(file);
    }
    std::fstream file;

private:
    fs::path dir_;
};

double quantile(std::vector<double>& values, double fraction) {
    if (values.empty()) return nan;
    const double index = fraction * double(values.size() - 1);
    const size_t low = size_t(index), high = size_t(std::ceil(index));
    std::nth_element(values.begin(), values.begin() + low, values.end());
    const double a = values[low];
    if (high == low) return a;
    const double b = *std::min_element(values.begin() + high, values.end());
    return a + (b - a) * (index - low);
}

double variance(const std::vector<double>& values) {
    if (values.empty()) return 0;
    const double mean = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
    double sum = 0;
    for (double v : values) sum += (v - mean) * (v - mean);
    return sum / values.size();
}

double logistic(double z) { return 1.0 / (1.0 + std::exp(-std::clamp(z, -20.0, 20.0))); }

double gate(double x, double slope, double center, double missing) {
    return neo2p::core::finiteBits(x) ? logistic(slope * (x - center)) : missing;
}

double physicalQuality(const RoiStat& roi, double peak, double excess) {
    const double size = logistic(roi.npix - 7.0) * logistic(6.0 * (roi.npixNorm - 0.35)) * logistic(4.0 - roi.npixNorm);
    const double solidity = gate(roi.solidity, 8.0, 0.65, 0.7);
    const double compact = gate(roi.compact, -4.0, 1.35, 0.7);
    const double corr = gate(roi.vcorrRing, 25.0, 0.01, 0.7);
    const double structure = std::cbrt(std::max(1e-6, size) * std::max(1e-6, 0.5 * (solidity + compact)) * std::max(1e-6, corr));
    const double activity = 0.5 * (gate(peak, 0.8, 4.0, 0.5) + gate(excess, 0.7, 3.5, 0.5));
    const double shape = 0.5 * (gate(roi.skew, 2.0, 0.5, 0.5) + gate(roi.snr, 4.0, 0.25, 0.5));
    const double function = std::sqrt(std::max(1e-6, activity) * std::max(1e-6, shape));
    return function * structure * (0.5 + 0.5 * logistic(4.0 * (0.5 - roi.overlapFrac)));
}

using detail::RoiTrace;
using detail::ScoreCache;
using detail::scoreCandidate;

double roiQuality(const std::vector<float>& movie, int nb, int h, int w, const std::vector<float>& vcorr,
                  const std::vector<uint8_t>& occupied, RoiStat& roi, double neucoeff, RoiTrace* entry, double umY, double umX) {
    std::unique_lock<std::mutex> guard;
    if (entry) guard = std::unique_lock<std::mutex>(entry->mutex);
    const bool reuse = entry && !entry->f.empty();
    if (reuse && entry->umX == umX && entry->umY == umY) {
        roi.roughness = entry->roughness;
        roi.solidity = entry->solidity;
    } else {
        const std::vector<double> x(roi.xpix.begin(), roi.xpix.end()), y(roi.ypix.begin(), roi.ypix.end());
        const auto shape = neo2p::shape::shapeMetrics(x, y, umY, umX);
        roi.roughness = shape.valid ? shape.roughness : nan;
        roi.solidity = shape.valid ? shape.solidity : nan;
        if (entry) {
            entry->umX = umX;
            entry->umY = umY;
            entry->roughness = roi.roughness;
            entry->solidity = roi.solidity;
        }
    }
    const size_t pixels = size_t(h) * w;
    int x0 = w, x1 = -1, y0 = h, y1 = -1;
    std::vector<size_t> mask, background;
    std::vector<double> weights;
    for (size_t j = 0; j < roi.xpix.size() && j < roi.ypix.size() && j < roi.lam.size(); ++j) {
        const int x = roi.xpix[j], y = roi.ypix[j];
        if (x < 0 || x >= w || y < 0 || y >= h) continue;
        x0 = std::min(x0, x), x1 = std::max(x1, x), y0 = std::min(y0, y), y1 = std::max(y1, y);
        mask.push_back(size_t(y) * w + x);
        weights.push_back(roi.lam[j]);
    }
    if (mask.empty()) return 0;
    for (int y = std::max(0, y0 - 5); y <= std::min(h - 1, y1 + 5); ++y)
        for (int x = std::max(0, x0 - 5); x <= std::min(w - 1, x1 + 5); ++x) {
            const size_t p = size_t(y) * w + x;
            if (!occupied[p]) background.push_back(p);
        }
    if (background.size() > 64) {
        for (size_t j = 0; j < 64; ++j) background[j] = background[j * (background.size() - 1) / 63];
        background.resize(64);
    }
    double peak = nan, excess = nan;
    if (reuse && entry->neucoeff == neucoeff && entry->background == background) {
        peak = entry->peak;
        excess = entry->excess;
        roi.skew = entry->skew;
        roi.snr = entry->snr;
    } else {
        std::vector<double> f(nb, nan), neuropil(nb, nan), sampleF, sampleN, df, diff;
        sampleF.reserve(nb), sampleN.reserve(nb), df.reserve(nb), diff.reserve(nb);
        for (int t = 0; t < nb; ++t) {
            const float* frame = movie.data() + size_t(t) * pixels;
            if (reuse) {
                f[t] = entry->f[t];
                if (neo2p::core::finiteBits(f[t])) sampleF.push_back(f[t]);
            } else {
                double value = 0, weight = 0;
                for (size_t j = 0; j < mask.size(); ++j) {
                    if (!neo2p::core::finiteBits(frame[mask[j]])) continue;
                    value += weights[j] * frame[mask[j]];
                    weight += weights[j];
                }
                if (weight > 0) f[t] = value / weight, sampleF.push_back(f[t]);
            }
            if (background.size() >= 8) {
                size_t count = 0;
                double sum = 0;
                for (size_t p : background)
                    if (neo2p::core::finiteBits(frame[p])) sum += frame[p], ++count;
                if (count) neuropil[t] = sum / count;
            }
        }
        if (background.size() < 8) std::fill(neuropil.begin(), neuropil.end(), quantile(sampleF, 0.5));
        if (entry && !reuse) entry->f = f;
        double previous = nan;
        for (int t = 0; t < nb; ++t) {
            const double current = f[t] - neucoeff * neuropil[t];
            if (neo2p::core::finiteBits(neuropil[t])) sampleN.push_back(neuropil[t]);
            if (neo2p::core::finiteBits(current)) {
                df.push_back(current);
                if (neo2p::core::finiteBits(previous)) diff.push_back(current - previous);
            }
            previous = current;
        }
        roi.skew = roi.snr = std::numeric_limits<float>::quiet_NaN();
        if (df.size() >= 8) {
            const double v = variance(df), dv = variance(diff);
            if (v > 0) {
                const double mean = std::accumulate(df.begin(), df.end(), 0.0) / df.size();
                double cubes = 0;
                for (double x : df) {
                    const double z = (x - mean) / std::sqrt(v);
                    cubes += z * z * z;
                }
                roi.skew = float(cubes / df.size());
                if (!diff.empty()) roi.snr = float(std::max(0.0, 1.0 - 0.5 * dv / v));
            }
            const double center = quantile(diff, 0.5);
            for (double& x : diff) x = std::abs(x - center);
            const double noise = quantile(diff, 0.5) / (0.6745 * std::sqrt(2.0));
            if (noise > 0) {
                peak = (quantile(df, 0.99) - quantile(df, 0.5)) / noise;
                excess = (quantile(sampleF, 0.99) - quantile(sampleN, 0.5)) / noise;
            }
        }
        if (entry) {
            entry->neucoeff = neucoeff;
            entry->background = background;
            entry->peak = peak;
            entry->excess = excess;
            entry->skew = roi.skew;
            entry->snr = roi.snr;
        }
    }
    if (guard.owns_lock()) guard.unlock();
    roi.vcorrRing = nan;
    if (vcorr.size() == pixels) {
        const int left = std::max(0, x0 - 3), right = std::min(w - 1, x1 + 3);
        const int top = std::max(0, y0 - 3), bottom = std::min(h - 1, y1 + 3), width = right - left + 1;
        std::vector<uint8_t> inside(size_t(bottom - top + 1) * width);
        for (size_t p : mask) inside[(p / w - top) * width + p % w - left] = 1;
        double sums[2] = {};
        size_t counts[2] = {};
        for (int y = top; y <= bottom; ++y)
            for (int x = left; x <= right; ++x) {
                const float v = vcorr[size_t(y) * w + x];
                if (!neo2p::core::finiteBits(v)) continue;
                const uint8_t i = inside[size_t(y - top) * width + x - left];
                sums[i] += v;
                ++counts[i];
            }
        if (counts[0] && counts[1]) roi.vcorrRing = sums[1] / counts[1] - sums[0] / counts[0];
    }
    roi.overlapFrac = roi.overlap.empty() ? 0.0 : double(std::count_if(roi.overlap.begin(), roi.overlap.end(), [](uint8_t x) { return x != 0; })) / roi.overlap.size();
    return physicalQuality(roi, peak, excess);
}

int rankTrials(std::vector<OptimizeTrial>& trials, OptimizeTrial* reference = nullptr) {
    double estimate = reference ? std::max(1.0, reference->tpHat) : 1.0;
    for (const auto& trial : trials) estimate = std::max(estimate, trial.tpHat);
    if (reference)
        reference->score = reference->rois ? 2.0 * reference->tpHat / (reference->rois + estimate) : 0;
    int best = 0;
    for (int i = 0; i < int(trials.size()); ++i) {
        auto& trial = trials[size_t(i)];
        trial.score = trial.rois ? 2.0 * trial.tpHat / (trial.rois + estimate) : 0;
        const auto& current = trials[size_t(best)];
        if (trial.score > current.score ||
            (trial.score == current.score && (trial.isBaseline != current.isBaseline ? trial.isBaseline : trial.tpHat > current.tpHat))) best = i;
    }
    return best;
}

bool search(const std::vector<float>& binned, int nb, int h, int w, double umY, double umX, const OptimizeOptions& base,
            OptimizeResult& out, std::string& err, const std::atomic<bool>& cancel, Progress* progress, Clock::time_point start,
            DetectOutput* winnerOutput, ThreadPool& pool) {
    if (cancel) return err = "Canceled", false;
    struct Candidate {
        bool denoise;
        int scale;
        double threshold;
        bool baseline = false;
    };
    std::vector<Candidate> candidates;
    auto add = [&](Candidate candidate, double closeness) {
        for (const Candidate& previous : candidates)
            if (previous.denoise == candidate.denoise && previous.scale == candidate.scale &&
                std::abs(previous.threshold - candidate.threshold) < closeness) return;
        candidates.push_back(candidate);
    };
    add({base.denoise, base.detect.spatialScale, base.detect.thresholdScaling, true}, 0.03);
    for (double th : {0.70, 1.00, 1.40}) add({false, 0, th}, 0.03);
    for (int scale : {1, 2, 3}) add({false, scale, 1.0}, 0.03);
    for (double th : {0.85, 1.25, 1.65}) add({true, 0, th}, 0.03);
    const int coarse = int(candidates.size());

    ScoreCache scores;
    scores.limit = std::min<size_t>(base.cacheBytes / 16, 64u << 20);
    neo2p::Classifier classifier;
    std::string ignored;
    const bool withClassifier = !base.classifier.empty() && classifier.load(base.classifier, ignored, false);
    std::vector<float> denoised;
    struct MovieState {
        std::vector<float> movie;
        neo2p::PreparedDetection prepared;
    };
    MovieState states[2];
    // Two prepared inputs plus one destructive extraction copy and image scratch.
    bool share = (binned.size() * sizeof(float) * 9.0 + double(h) * w * 160 < base.cacheBytes - scores.limit);
    auto evaluate = [&](Candidate candidate, DetectOutput& det) {
        auto opts = base.detect;
        opts.threads = base.threads;
        opts.spatialScale = candidate.scale;
        opts.thresholdScaling = candidate.threshold;
        opts.maxRois = std::min(opts.maxRois, 8000);
        opts.vmultBins = base.vmultBins;
        const auto& input = candidate.denoise ? denoised : binned;
        if (share) {
            try {
                auto& state = states[candidate.denoise];
                if (state.movie.empty()) {
                    ++out.preparedMovies;
                    state.movie = input;
                    auto autoScale = opts;
                    autoScale.spatialScale = 0;
                    if (!neo2p::prepareDetection(state.movie, nb, h, w, autoScale, state.prepared, pool, err, nullptr, false, &cancel)) return false;
                }
                auto movie = state.movie;
                auto scales = state.prepared.movu;
                det = state.prepared.images;
                return neo2p::extractPrepared(movie, scales, state.prepared, nb, h, w, 0, 0, h, w, opts, det, pool, &err, &cancel);
            } catch (const std::bad_alloc&) {
                for (auto& state : states) state = {};
                share = false;
            }
        }
        auto movie = input;
        neo2p::PreparedDetection prepared;
        ++out.preparedMovies;
        if (!neo2p::prepareDetection(movie, nb, h, w, opts, prepared, pool, err, nullptr, false, &cancel)) return false;
        det = std::move(prepared.images);
        return neo2p::extractPrepared(movie, prepared.movu, prepared, nb, h, w, 0, 0, h, w, opts, det, pool, &err, &cancel);
    };
    const auto limit = [&](int n) { return base.maxTrials > 0 ? std::min(n, base.maxTrials) : n; };
    for (int index = 0; index < limit(int(candidates.size())); ++index) {
        if (cancel) return err = "Canceled", false;
        const Candidate candidate = candidates[size_t(index)];
        const auto trialStart = Clock::now();
        if (progress) {
            const int total = limit(index < coarse ? coarse + 2 : int(candidates.size()));
            progress->set(fmt("Auto-optimize (%d/%d)", index + 1, total), total);
            progress->done = index;
        }
        if (candidate.denoise && denoised.empty()) {
            if (progress) progress->set(fmt("Auto-optimize (%d/%d): PCA denoise", index + 1, limit(index < coarse ? coarse + 2 : int(candidates.size()))), 0);
            denoised = binned;
            size_t retained = scores.bytes;
            for (const auto& state : states) {
                size_t floats = state.movie.capacity() + state.prepared.sd.capacity();
                for (const auto& level : state.prepared.movu) floats += level.capacity();
                const auto& images = state.prepared.images;
                floats += images.meanImg.capacity() + images.maxProj.capacity() + images.Vcorr.capacity();
                retained += floats * sizeof(float);
            }
            const size_t budget = neo2p::pcaWorkspaceBudget();
            if (!neo2p::pcaDenoise(denoised, nb, h, w, base.denoiseBlock, pool.size(), false, &pool,
                                   budget - std::min(retained, budget), base.failCachedPcaForTest && !states[0].movie.empty(), &cancel))
                return err = cancel ? "Canceled" : "Auto-optimize: PCA denoise failed", false;
            if (cancel) return err = "Canceled", false;
            if (progress) progress->set(fmt("Auto-optimize (%d/%d)", index + 1, limit(index < coarse ? coarse + 2 : int(candidates.size()))), 0);
        }
        DetectOutput det;
        if (!evaluate(candidate, det)) return false;
        if (cancel) return err = "Canceled", false;
        OptimizeTrial trial;
        trial.denoise = candidate.denoise, trial.spatialScale = candidate.scale, trial.thresholdScaling = candidate.threshold;
        trial.isBaseline = candidate.baseline;
        scoreCandidate(binned, nb, h, w, det, umY, umX, base, withClassifier ? &classifier : nullptr, trial, cancel, &scores, pool);
        if (cancel) return err = "Canceled", false;
        trial.seconds = elapsed(trialStart);
        out.trials.push_back(trial);
        if (progress) progress->done = index + 1;
        if (index + 1 == coarse) {
            const auto best = out.trials[size_t(rankTrials(out.trials))];
            for (double factor : {0.80, 1.25})
                add({best.denoise, best.spatialScale, std::clamp(best.thresholdScaling * factor, 0.35, 2.50)}, 0.05);
        }
    }
    out.bestIndex = rankTrials(out.trials);
    if (winnerOutput && !evaluate(candidates[size_t(out.bestIndex)], *winnerOutput)) return false;
    const auto& best = out.trials[size_t(out.bestIndex)];
    const auto& initial = out.trials.front();
    out.applied = true, out.denoise = best.denoise, out.spatialScale = best.spatialScale, out.thresholdScaling = best.thresholdScaling;
    out.totalSeconds = elapsed(start);
    out.summary = fmt("Tested %zu configs in %.2fs: denoise %s -> %s, scale %d -> %d, th %.2f -> %.2f, score %.3f -> %.3f",
                      out.trials.size(), out.totalSeconds, initial.denoise ? "on" : "off", best.denoise ? "on" : "off",
                      initial.spatialScale, best.spatialScale, initial.thresholdScaling, best.thresholdScaling, initial.score, best.score);
    return true;
}

bool searchLccd(const std::vector<float>& binned, int nb, int h, int w, double umY, double umX, const OptimizeOptions& base,
                OptimizeResult& out, std::string& err, const std::atomic<bool>& cancel, Progress* progress, Clock::time_point start,
                ThreadPool& pool, const DetectOutput* suiteBest = nullptr, double suiteTpHat = 0) {
    const char* method = suiteBest ? "Hybrid" : "LCCD";
    OptimizeTrial suiteReference;
    if (suiteBest) {
        suiteReference.rois = int(suiteBest->stat.size());
        suiteReference.tpHat = suiteTpHat;
    }
    auto* reference = suiteBest ? &suiteReference : nullptr;
    if (progress) progress->set(fmt("Auto-optimize %s: Building activity maps", method), 0);
    neo2p::LccdBlocks blocks;
    if (!neo2p::makeLccdBlocks(binned, nb, h, w, pool, blocks, err, &cancel)) return false;
    struct Candidate { double radius, threshold; bool baseline; };
    std::vector<Candidate> candidates;
    auto add = [&](double radius, double threshold, bool baseline, double closeness) {
        for (const auto& prior : candidates)
            if (std::abs(prior.radius - radius) < 1e-6 && std::abs(prior.threshold - threshold) <= closeness) return;
        candidates.push_back({radius, threshold, baseline});
    };
    add(neo2p::lccdRadiusPx(base.detect), base.detect.lccdThreshold, true, 0);
    for (double radius : {4.5, 6.5, 9.5, 13.0})
        for (double threshold : {2.8, 3.5, 4.3}) add(radius, threshold, false, 1e-6);
    const int coarse = int(candidates.size());

    ScoreCache scores;
    scores.limit = std::min<size_t>(base.cacheBytes / 16, 64u << 20);
    neo2p::Classifier classifier;
    std::string ignored;
    const bool withClassifier = !base.classifier.empty() && classifier.load(base.classifier, ignored, false);
    neo2p::LccdRadiusMaps radiusMaps;
    const auto limit = [&](int n) { return base.maxTrials > 0 ? std::min(n, base.maxTrials) : n; };
    for (int index = 0; index < limit(int(candidates.size())); ++index) {
        if (cancel) return err = "Canceled", false;
        const auto trialStart = Clock::now();
        const auto candidate = candidates[size_t(index)];
        if (progress) {
            const int total = limit(index < coarse ? coarse + 2 : int(candidates.size()));
            progress->set(fmt("Auto-optimize %s (%d/%d)", method, index + 1, total), total);
            progress->done = index;
        }
        DetectOptions opts = base.detect;
        opts.threads = base.threads;
        opts.lccdRadius = candidate.radius;
        opts.lccdThreshold = candidate.threshold;
        opts.lccdMeanImage = suiteBest != nullptr;  // (Hybrid's LCCD: the mean image too, as detectWithMethod)
        opts.maxRois = std::min(opts.maxRois, 8000);
        DetectOutput det;
        if (!neo2p::detectLccdFromBlocks(blocks, 0, 0, h, w, opts, det, err, &cancel, base.cacheBytes >= (128u << 20) ? &radiusMaps : nullptr, &pool)) return false;
        if (suiteBest) {
            auto merged = *suiteBest;
            neo2p::mergeHybridDetections(merged, std::move(det), h, w, opts);
            det = std::move(merged);
        }
        OptimizeTrial trial;
        trial.lccdRadius = candidate.radius;
        trial.lccdThreshold = candidate.threshold;
        trial.isBaseline = candidate.baseline;
        scoreCandidate(binned, nb, h, w, det, umY, umX, base, withClassifier ? &classifier : nullptr, trial, cancel, &scores, pool);
        if (cancel) return err = "Canceled", false;
        trial.seconds = elapsed(trialStart);
        out.trials.push_back(trial);
        if (progress) progress->done = index + 1;
        if (index + 1 == coarse) {
            const auto best = out.trials[size_t(rankTrials(out.trials, reference))];
            for (double offset : {-0.4, 0.4}) add(best.lccdRadius, std::clamp(best.lccdThreshold + offset, 2.0, 5.5), false, 0.15);
        }
    }
    out.bestIndex = out.lccdBestIndex = rankTrials(out.trials, reference);
    const auto& best = out.trials[size_t(out.bestIndex)];
    const auto& initial = out.trials.front();
    out.applied = true;
    out.spatialScale = base.detect.spatialScale;
    out.thresholdScaling = base.detect.thresholdScaling;
    out.lccdRadius = best.lccdRadius;
    out.lccdThreshold = best.lccdThreshold;
    out.totalSeconds = elapsed(start);
    out.summary = fmt("%s tested %zu configs in %.2fs: radius %.2f -> %.2f px, threshold %.2f -> %.2f, score %.3f -> %.3f",
                      method, out.trials.size(), out.totalSeconds, initial.lccdRadius, best.lccdRadius, initial.lccdThreshold,
                      best.lccdThreshold, initial.score, best.score);
    if (reference) out.summary += fmt("\nSuite2p reference under Hybrid scoring: %d ROIs, score %.3f", reference->rois, reference->score);
    return true;
}

bool searchSoma(const std::vector<float>& binned, int nb, int h, int w, double umY, double umX, const OptimizeOptions& base,
                OptimizeResult& out, std::string& err, const std::atomic<bool>& cancel, Progress* progress, Clock::time_point start,
                ThreadPool& pool) {
    if (progress) progress->set("Auto-optimize NeoSoma: Building anatomy and activity maps", 0);
    auto opts = base.detect;
    opts.threads = base.threads;
    opts.maxRois = std::min(opts.maxRois, 8000);
    neo2p::SomaSearch search;
    if (!search.prepare(binned, nb, h, w, opts, err, &cancel)) return false;
    // Unlike the Suite2p scale, the NeoSoma diameter describes the *outer* cell body (including a
    // possibly dark nucleus). Keep that user/mean-image estimate; tune sensitivity at this size.
    std::vector<double> candidates;
    auto add = [&](double threshold, double closeness) {
        for (double prior : candidates)
            if (std::abs(prior - threshold) <= closeness) return;
        candidates.push_back(threshold);
    };
    add(opts.somaThreshold, 0);
    for (double threshold : {2.8, 3.5, 4.3, 5.0}) add(threshold, 0.05);
    const int coarse = int(candidates.size());
    const auto limit = [&](int n) { return base.maxTrials > 0 ? std::min(n, base.maxTrials) : n; };
    ScoreCache scores;
    scores.limit = std::min<size_t>(base.cacheBytes / 16, 64u << 20);
    neo2p::Classifier classifier;
    std::string ignored;
    const bool withClassifier = !base.classifier.empty() && classifier.load(base.classifier, ignored, false);
    for (int index = 0; index < limit(int(candidates.size())); ++index) {
        if (cancel) return err = "Canceled", false;
        const auto trialStart = Clock::now();
        if (progress) {
            const int total = limit(index < coarse ? coarse + 2 : int(candidates.size()));
            progress->set(fmt("Auto-optimize NeoSoma (%d/%d)", index + 1, total), total);
            progress->done = index;
        }
        opts.somaThreshold = candidates[size_t(index)];
        DetectOutput det;
        using Output = neo2p::SomaSearch::Output;
        const auto output = withClassifier && classifier.usesSoma ? Output::Scored : Output::Masks;
        if (!search.detect(binned, 0, 0, h, w, opts.somaThreshold, det, err, &cancel, output)) return false;
        OptimizeTrial trial;
        trial.somaThreshold = opts.somaThreshold;
        trial.isBaseline = index == 0;
        scoreCandidate(binned, nb, h, w, det, umY, umX, base, withClassifier ? &classifier : nullptr, trial, cancel, &scores, pool);
        if (cancel) return err = "Canceled", false;
        trial.seconds = elapsed(trialStart);
        out.trials.push_back(trial);
        if (progress) progress->done = index + 1;
        if (index + 1 == coarse) {
            const double best = out.trials[size_t(rankTrials(out.trials))].somaThreshold;
            for (double offset : {-0.4, 0.4}) add(std::clamp(best + offset, 2.0, 6.0), 0.15);
        }
    }
    out.bestIndex = rankTrials(out.trials);
    const auto& best = out.trials[size_t(out.bestIndex)];
    out.applied = true;
    out.somaThreshold = best.somaThreshold;
    out.totalSeconds = elapsed(start);
    out.summary = fmt("NeoSoma tested %zu configs in %.2fs at diameter %.1f x %.1f px: threshold %.2f -> %.2f, score %.3f -> %.3f",
                      out.trials.size(), out.totalSeconds, opts.diameter[0], opts.diameter[1], out.trials.front().somaThreshold,
                      best.somaThreshold, out.trials.front().score, best.score);
    return true;
}

bool runSearch(const std::vector<float>& binned, int nb, int h, int w, double umY, double umX, const OptimizeOptions& base,
               OptimizeResult& out, std::string& err, const std::atomic<bool>& cancel, Progress* progress, Clock::time_point start) {
    ThreadPool pool(base.threads);
    out.threadBudget = pool.size();
    if (base.detect.method == neo2p::DetectMethod::NeoSoma)
        return searchSoma(binned, nb, h, w, umY, umX, base, out, err, cancel, progress, start, pool);
    if (base.detect.method == neo2p::DetectMethod::Lccd)
        return searchLccd(binned, nb, h, w, umY, umX, base, out, err, cancel, progress, start, pool);
    DetectOutput suiteBest;
    if (!search(binned, nb, h, w, umY, umX, base, out, err, cancel, progress, start,
                base.detect.method == neo2p::DetectMethod::Hybrid ? &suiteBest : nullptr, pool)) return false;
    if (base.detect.method != neo2p::DetectMethod::Hybrid) return true;
    out.applied = false;
    if (cancel) return err = "Canceled", false;
    const auto hybridStart = Clock::now();
    const auto& winner = out.trials[size_t(out.bestIndex)];
    OptimizeResult lccd;
    if (!searchLccd(binned, nb, h, w, umY, umX, base, lccd, err, cancel, progress, hybridStart, pool, &suiteBest, winner.tpHat)) return false;
    out.applied = true;
    out.lccdBestIndex = int(out.trials.size()) + lccd.bestIndex;
    out.lccdRadius = lccd.lccdRadius;
    out.lccdThreshold = lccd.lccdThreshold;
    out.trials.insert(out.trials.end(), lccd.trials.begin(), lccd.trials.end());
    out.totalSeconds = elapsed(start);
    out.summary = "Suite2p: " + out.summary + "\n" + lccd.summary;
    return true;
}
bool searchMethod(const std::vector<float>& binned, int nb, int h, int w, double umY, double umX, const OptimizeOptions& base,
                  OptimizeResult& out, std::string& err, const std::atomic<bool>& cancel, Progress* progress, Clock::time_point start) {
    OptimizeResult pending;
    auto options = base;
    for (;;) {
        pending = {};
        pending.cropY0 = out.cropY0;
        pending.cropY1 = out.cropY1;
        pending.cropX0 = out.cropX0;
        pending.cropX1 = out.cropX1;
        try {
            if (!runSearch(binned, nb, h, w, umY, umX, options, pending, err, cancel, progress, start)) return false;
            if (cancel) return err = "Canceled", false;
            out = std::move(pending);
            return true;
        } catch (const std::bad_alloc&) {
            if (!options.cacheBytes) return err = "Auto-optimize: insufficient memory", false;
            options.cacheBytes = 0;
        }
    }
}

}  // namespace

void detail::scoreCandidate(const std::vector<float>& binned, int nb, int h, int w, DetectOutput& det,
                          double umY, double umX, const OptimizeOptions& base, const neo2p::Classifier* classifier,
                          OptimizeTrial& trial, const std::atomic<bool>& cancel, ScoreCache* cache, ThreadPool& pool) {
    trial.spatscalePix = det.spatscalePix, trial.rois = int(det.stat.size()), trial.goodRois = 0, trial.tpHat = 0;
    if (det.stat.empty() || cancel) return;
    std::vector<RoiTrace*> entries(det.stat.size());
    if (cache && cache->limit)
        for (size_t i = 0; i < det.stat.size(); ++i) entries[i] = cache->lookup(det.stat[i], nb);
    std::vector<uint8_t> occupied(size_t(h) * w);
    for (const RoiStat& roi : det.stat)
        for (size_t i = 0; i < roi.xpix.size() && i < roi.ypix.size(); ++i) {
            const int x = roi.xpix[i], y = roi.ypix[i];
            if (x >= 0 && x < w && y >= 0 && y < h) occupied[size_t(y) * w + x] = 1;
        }
    std::vector<double> quality(det.stat.size());
    pool.run(trial.rois, [&](int i) {
        if (!cancel) quality[size_t(i)] = roiQuality(binned, nb, h, w, det.Vcorr, occupied, det.stat[size_t(i)], base.neuropilCoefficient, entries[i], umY, umX);
    });
    if (cancel) return;
    const std::vector<double> prob = classifier ? classifier->run(det.stat) : std::vector<double>{};
    for (size_t i = 0; i < quality.size(); ++i) {
        const double q = classifier && neo2p::core::finiteBits(prob[2 * i + 1]) ? std::sqrt(quality[i] * prob[2 * i + 1]) : quality[i];
        trial.tpHat += q;
        trial.goodRois += q >= 0.5;
    }
}

void scoreBinnedDetection(const std::vector<float>& binned, int nb, int h, int w, DetectOutput& det,
                          double umY, double umX, const OptimizeOptions& base, const neo2p::Classifier* classifier,
                          OptimizeTrial& trial, const std::atomic<bool>& cancel) {
    ThreadPool pool(det.stat.empty() ? 1 : base.threads);
    scoreCandidate(binned, nb, h, w, det, umY, umX, base, classifier, trial, cancel, nullptr, pool);
}

bool optimizeDetectBinned(const std::vector<float>& input, int nb, int h, int w, double umY, double umX,
                          const OptimizeOptions& base, OptimizeResult& out, std::string& err,
                          const std::atomic<bool>& cancel, Progress* progress) {
    out = {};
    if (cancel) return err = "Canceled", false;
    if (neo2p::usesCnn(base.detect.method)) return err = neo2p::cnnOptimizeError(base.detect.method), false;
    if (h < 16 || w < 16 || nb < 2 || input.size() != size_t(nb) * h * w)
        return err = "Auto-optimize: invalid binned movie", false;
    if (base.maxBins > 0 && base.vmultBins == 0) {
        const int keep = std::max(2, base.maxBins);
        if (nb > keep) {
            // A contiguous run of maxBins bins from the middle (their neighbours as in the run: the high-pass and the noise
            // between bins as the run's), the thresholds of the whole run's nb 
            OptimizeOptions part = base;
            part.vmultBins = nb;
            const size_t px = size_t(h) * w, b0 = size_t(nb - keep) / 2;
            const std::vector<float> run(input.begin() + std::ptrdiff_t(b0 * px),
                                         input.begin() + std::ptrdiff_t((b0 + size_t(keep)) * px));
            if (!optimizeDetectBinned(run, keep, h, w, umY, umX, part, out, err, cancel, progress)) return false;
            out.summary += fmt(" (on bins %zu .. %zu of %d)", b0, b0 + size_t(keep) - 1, nb);
            return true;
        }
    }
    const auto start = Clock::now();
    if (!tiled(h, w)) {
        recordCrop(out, 0, 0, {0, 0, h, w});
        if (base.detect.method == neo2p::DetectMethod::NeoSoma ||
            std::none_of(input.begin(), input.end(), [](float v) { return !neo2p::core::finiteBits(v); }))
            return searchMethod(input, nb, h, w, umY, umX, base, out, err, cancel, progress, start);
        auto binned = input;
        neo2p::fillNonFiniteBins(binned, nb, h, w);
        return searchMethod(binned, nb, h, w, umY, umX, base, out, err, cancel, progress, start);
    }
    const size_t px = size_t(h) * w;
    Crop crop;
    {
        Activity activity(px, h, w, base.detect);
        if (base.detect.method == neo2p::DetectMethod::NeoSoma) {
            if (progress) progress->set("Auto-optimize: Selecting a tile", nb);
            for (int b = 0; b < nb && !cancel; ++b) {
                activity.add(input.data() + size_t(b) * px);
                if (progress) ++progress->done;
            }
        } else {
            // Each stripe keeps its temporal sums in cache and visits every bin in the original order.
            constexpr size_t stripe = 1024;
            const int stripes = int((px + stripe - 1) / stripe);
            if (progress) progress->set("Auto-optimize: Selecting a tile", stripes);
            ThreadPool pool(base.threads);
            pool.run(stripes, [&](int i) {
                const size_t first = size_t(i) * stripe, last = std::min(px, first + stripe);
                for (int b = 0; b < nb && !cancel; ++b)
                    activity.add(input.data() + size_t(b) * px, first, last);
                if (progress) ++progress->done;
            });
        }
        if (cancel) return err = "Canceled", false;
        crop = activity.tile(h, w);
    }
    recordCrop(out, 0, 0, crop);
    std::vector<float> tile(size_t(nb) * crop.h * crop.w);
    for (int b = 0; b < nb && !cancel; ++b)
        for (int y = 0; y < crop.h; ++y)
            std::copy_n(input.data() + size_t(b) * px + size_t(y + crop.y) * w + crop.x, crop.w,
                        tile.data() + (size_t(b) * crop.h + y) * crop.w);
    if (base.detect.method != neo2p::DetectMethod::NeoSoma) neo2p::fillNonFiniteBins(tile, nb, crop.h, crop.w);
    return searchMethod(tile, nb, crop.h, crop.w, umY, umX, base, out, err, cancel, progress, start);
}

bool optimizeDetect(const Source& src, int planeIndex, const RunOptions& base, OptimizeResult& out, std::string& err,
                    const std::atomic<bool>& cancel, Progress* progress) {
    out = {};
    if (cancel) return err = "Canceled", false;
    if (neo2p::usesCnn(base.detect.method)) return err = neo2p::cnnOptimizeError(base.detect.method), false;
    if ((!src.frame && !src.frameEx) || src.W < 16 || src.H < 16 || planeIndex < 0 || planeIndex >= int(src.planes.size()))
        return err = "Auto-optimize: invalid source plane", false;
    const double fps = base.fs > 0 ? base.fs : src.fs;
    if (!(fps > 0) || src.T < 2) return err = "Auto-optimize: a time series with a frame rate is required", false;
    const PlaneSpec& spec = src.planes[size_t(planeIndex)];
    const auto margins = neo2p::detectMargins(spec, base.marginAuto, base.margin, src.W, src.H, src.xbin);
    // (with an area: searched in its bounding box, without its mask; the run that follows detects inside the area)
    neo2p::DetectRegion region;
    if (!neo2p::detectRegion(src.H, src.W, 0, 0, margins.data(), base.detectArea, region, err)) return err = "Auto-optimize: " + err, false;
    const int y0 = region.y0, y1 = region.y1, x0 = region.x0, x1 = region.x1;
    const int h = y1 - y0, w = x1 - x0;
    const int bin = neo2p::suite2pBinSize(src.T, base.nbinned, base.tau, fps, base.binSize);
    const int nb = neo2p::binCount(src.T, base.nbinned, bin);
    if (h < 16 || w < 16 || nb < 2) return err = "Auto-optimize: detection needs a 16 x 16 crop and at least two bins", false;
    const auto start = Clock::now();
    const size_t px = size_t(h) * w;
    const bool large = tiled(h, w);
    std::vector<float> binned;
    Crop crop{0, 0, h, w};
    {
        BinSpool spool;
        Activity activity(large ? px : 0, h, w, base.detect);
        if (large && !spool.open()) return err = "Auto-optimize: cannot create a temporary bin file", false;
        if (!large) binned.resize(size_t(nb) * px);
        if (progress) progress->set("Auto-optimize: Binning the selected plane", nb * bin);
        ThreadPool pool(base.threads);
        const size_t framePixels = size_t(src.H) * src.W;
        const size_t perWorker = (framePixels + px) * sizeof(float);
        const int workers = std::min({nb, std::max(1, pool.size()), int(std::max<size_t>(1, (128u << 20) / perWorker))});
        std::vector<std::vector<float>> frames(static_cast<size_t>(workers), std::vector<float>(framePixels));
        std::vector<std::vector<float>> bins(static_cast<size_t>(workers), std::vector<float>(px));
        const std::vector<int> planes{planeIndex};
        for (int b = 0; b < nb && !cancel; b += workers) {
            const int count = std::min(nb - b, workers);
            pool.run(count, [&](int slot) {
                auto& sum = bins[size_t(slot)];
                auto& frame = frames[size_t(slot)];
                const std::vector<float*> outputs{frame.data()};
                std::vector<int> counts(px);
                std::fill(sum.begin(), sum.end(), 0.f);
                for (int t = (b + slot) * bin; t < (b + slot + 1) * bin && !cancel; ++t) {
                    if (src.read(t, planes, outputs, {}, true)) {
                        for (int y = 0; y < h; ++y)
                            for (int x = 0; x < w; ++x)
                                {
                                    const float v = frame[size_t(y + y0) * src.W + x + x0];
                                    if (neo2p::core::finiteBits(v)) sum[size_t(y) * w + x] += v, ++counts[size_t(y) * w + x];
                                }
                    }
                    if (progress) ++progress->done;
                }
                for (size_t i = 0; i < px; ++i) sum[i] = counts[i] ? sum[i] / float(counts[i]) : std::numeric_limits<float>::quiet_NaN();
            });
            if (cancel) return err = "Canceled", false;
            for (int slot = 0; slot < count; ++slot) {
                const auto& values = bins[size_t(slot)];
                if (!large) std::copy(values.begin(), values.end(), binned.data() + size_t(b + slot) * px);
                else {
                    const int searched = base.detect.method == neo2p::DetectMethod::NeoSoma && base.optimizeBins > 0 ?
                        std::min(nb, std::max(2, base.optimizeBins)) : nb;
                    const int first = (nb - searched) / 2;
                    if (b + slot >= first && b + slot < first + searched) activity.add(values.data());
                    if (!spool.file.write(reinterpret_cast<const char*>(values.data()), px * sizeof(float)))
                        return err = "Auto-optimize: cannot write temporary bins", false;
                }
            }
        }
        if (cancel) return err = "Canceled", false;
        if (large) {
            crop = activity.tile(h, w);
            if (progress) progress->set("Auto-optimize: Reading the selected tile", nb);
            binned.resize(size_t(nb) * crop.h * crop.w);
            std::vector<float> rows(size_t(crop.h) * w);
            spool.file.flush();
            for (int b = 0; b < nb && !cancel; ++b) {
                spool.file.seekg(std::streamoff(size_t(b) * px + size_t(crop.y) * w) * sizeof(float));
                if (!spool.file.read(reinterpret_cast<char*>(rows.data()), rows.size() * sizeof(float)))
                    return err = "Auto-optimize: cannot read temporary bins", false;
                for (int y = 0; y < crop.h; ++y)
                    std::copy_n(rows.data() + size_t(y) * w + crop.x, crop.w, binned.data() + (size_t(b) * crop.h + y) * crop.w);
                if (progress) ++progress->done;
            }
        }
    }
    recordCrop(out, y0, x0, crop);
    OptimizeOptions opts{base.detect, base.denoise, base.denoiseBlock, base.threads, base.extract.neuropilCoefficient, base.classifier,
                         base.optimizeTrials, base.optimizeBins};
    if (opts.detect.method == neo2p::DetectMethod::NeoSoma) {
        opts.detect.somaTauBins = base.tau * fps / bin;
        if (!optimizeDetectBinned(binned, nb, crop.h, crop.w, src.umPerPxY, src.umPerPxX, opts, out, err, cancel, progress)) return false;
        out.cropY0 += y0 + crop.y, out.cropY1 += y0 + crop.y;
        out.cropX0 += x0 + crop.x, out.cropX1 += x0 + crop.x;
        return true;
    }
    neo2p::fillNonFiniteBins(binned, nb, crop.h, crop.w);
    return searchMethod(binned, nb, crop.h, crop.w, src.umPerPxY, src.umPerPxX, opts, out, err, cancel, progress, start);
}

std::string optimizeReport(const OptimizeResult& result) {
    std::string report = fmt("Auto-optimize crop y[%d,%d), x[%d,%d)\n", result.cropY0, result.cropY1, result.cropX0, result.cropX1);
    if (!result.trials.empty() && result.trials.front().somaThreshold > 0) {
        report += "NeoSoma z        ROIs  good   tpHat    score   time\n";
        for (const auto& trial : result.trials)
            report += fmt("%7.3f %9d %5d %8.2f %8.4f %6.2fs%s\n", trial.somaThreshold, trial.rois, trial.goodRois,
                          trial.tpHat, trial.score, trial.seconds, trial.isBaseline ? "  baseline" : "");
        return report + result.summary + "\n";
    }
    if (result.lccdBestIndex < 0 || result.bestIndex != result.lccdBestIndex)
        report += "denoise  scale  th     ROIs  good   tpHat    score   time\n";
    for (const auto& trial : result.trials) {
        if (trial.lccdRadius > 0) break;
        report += fmt("%-7s %5d %6.3f %5d %5d %8.2f %8.4f %6.2fs%s\n", trial.denoise ? "on" : "off",
                      trial.spatialScale, trial.thresholdScaling, trial.rois, trial.goodRois, trial.tpHat, trial.score,
                      trial.seconds, trial.isBaseline ? "  baseline" : "");
    }
    if (result.lccdBestIndex >= 0) {
        report += result.bestIndex == result.lccdBestIndex ? "LCCD radius  z        ROIs  good   tpHat    score   time\n" :
                                                            "Hybrid radius  z      ROIs  good   tpHat    score   time\n";
        for (const auto& trial : result.trials) {
            if (trial.lccdRadius <= 0) continue;
            report += fmt("%11.2f %6.3f %5d %5d %8.2f %8.4f %6.2fs%s\n", trial.lccdRadius, trial.lccdThreshold,
                          trial.rois, trial.goodRois, trial.tpHat, trial.score, trial.seconds, trial.isBaseline ? "  baseline" : "");
        }
    }
    return report + result.summary + "\n";
}

void applyOptimizeResult(const OptimizeResult& result, DetectOptions& detect, bool& denoise) {
    if (detect.method == neo2p::DetectMethod::NeoSoma) {
        if (result.applied && result.somaThreshold > 0) detect.somaThreshold = result.somaThreshold;
        return;  // keep the stored Suite2p/LCCD preferences (and the chosen diameter)
    }
    if (detect.method != neo2p::DetectMethod::Lccd) {
        denoise = result.denoise;
        detect.spatialScale = result.spatialScale;
        detect.thresholdScaling = result.thresholdScaling;
    }
    if (result.lccdBestIndex < 0) return;
    detect.lccdThreshold = result.lccdThreshold;
    detect.lccdRadius = result.lccdRadius;
}

}  // namespace s2p
