// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
#pragma once

#include "s2p_run.h"

namespace s2p {

struct OptimizeTrial {
    bool denoise = false;
    int spatialScale = 0;
    double thresholdScaling = 1.0;
    int spatscalePix = 0, rois = 0, goodRois = 0;
    double tpHat = 0, score = 0, seconds = 0;
    bool isBaseline = false;
    double lccdRadius = 0, lccdThreshold = 3.5;
    double somaThreshold = 0;  // nonzero for NeoSoma trials
};

struct OptimizeResult {
    bool applied = false, denoise = false;
    int spatialScale = 0, bestIndex = -1;
    double thresholdScaling = 1.0;
    int preparedMovies = 0, threadBudget = 0;
    int cropY0 = 0, cropY1 = 0, cropX0 = 0, cropX1 = 0;
    double totalSeconds = 0;
    std::vector<OptimizeTrial> trials;
    std::string summary;
    int lccdBestIndex = -1;
    double lccdRadius = 0, lccdThreshold = 3.5;
    double somaThreshold = 0;
};

struct OptimizeOptions {
    DetectOptions detect;
    bool denoise = false;
    int denoiseBlock = 64, threads = 0;
    double neuropilCoefficient = 0.7;
    std::string classifier;
    // At most this many trials of each detector's search, the current settings first (0: all, 12 to 14 for suite2p's,
    // 15 for LCCD's, 7 for NeoSoma's); at most this many bins searched, a contiguous run of them from the middle (0: all), with the
    // thresholds of the whole run (vmultBins). The PCA denoise grows as the bins cubed (a run of
    // 4300 bins took tens of minutes and 20 GB).
    int maxTrials = 0, maxBins = 1000;
    int vmultBins = 0;  // (set by the search: the bins of the whole run)
    bool failCachedPcaForTest = false;
    size_t cacheBytes = 1024u << 20; // zero forces sequential recomputation
};

bool optimizeDetect(const Source& src, int planeIndex, const RunOptions& base, OptimizeResult& out, std::string& err,
                    const std::atomic<bool>& cancel, Progress* progress = nullptr);
// Uses a crop-sized movie in frame-major order. Result coordinates are relative to this crop.
bool optimizeDetectBinned(const std::vector<float>& binned, int nb, int h, int w, double umY, double umX,
                          const OptimizeOptions& base, OptimizeResult& out, std::string& err,
                          const std::atomic<bool>& cancel, Progress* progress = nullptr);
// Scores a candidate's masks in the original bins, independently of the movie that detected them.
void scoreBinnedDetection(const std::vector<float>& binned, int nb, int h, int w, DetectOutput& detection,
                          double umY, double umX, const OptimizeOptions& base, const neo2p::Classifier* classifier,
                          OptimizeTrial& trial, const std::atomic<bool>& cancel);
std::string optimizeReport(const OptimizeResult& result);
void applyOptimizeResult(const OptimizeResult& result, DetectOptions& detect, bool& denoise);

}  // namespace s2p
