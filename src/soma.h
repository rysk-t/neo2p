// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
#pragma once

#include "detect.h"

namespace neo2p {

// The base detector takes an explicit polarity. Automatic selection and the complete
// production search, including supplemental rings, live in soma_search.h.
enum class SomaSource { Bright, Activity, Dark };

struct SomaDetectionSeed {
    int y, x;  // full-image coordinates of the seed, before fitting the mask
    float score;
    SomaSource source;
};

// Optional proposals for the explicit detector only. Points are already thresholded and
// ordered, in crop coordinates. The limit counts accepted activity masks before roiStats.
struct SomaActivityPlan {
    struct Point {
        int y, x;
        float score;
    };
    std::vector<Point> points;
    size_t limit = 0;
};
// Threshold-independent evidence for the neoSoma detector. All maps have cropped image dimensions.
// There is no second copy of the movie: the matched filter and the correlation statistics work a bin at a time.
// Auto-optimize can reuse these maps when trying different thresholds at the same diameter.
struct SomaEvidence {
    int height = 0, width = 0, bins = 0, halfWindow = 0;
    double radiusY = 0, radiusX = 0, decay = 0;
    std::vector<int> samples;
    std::vector<float> deviation;  // temporal standard deviation of finite bins, only for Magic wand
    // meanSeeds is nonzero only at anatomical local maxima; activitySeeds is a dense robust-Z map.
    // Bright and Dark prepare their respective seed maps. Both prepares all three and can serve any polarity.
    std::vector<float> meanImg, meanNoise, vcorr, pnr, activity, meanSeeds, activitySeeds, darkSeeds;
};

bool makeSomaEvidence(const std::vector<float>& mov, int nb, int h, int w, const DetectOptions& options,
                      SomaEvidence& evidence, std::string& err, const std::atomic<bool>* cancel = nullptr);
// Uses the original bins for independent split-mask trace validation; does not change them.
bool detectSomaFromEvidence(const std::vector<float>& mov, const SomaEvidence& evidence, int y0, int x0, int h, int w,
                            const DetectOptions& options, DetectOutput& out, std::string& err,
                            const std::atomic<bool>* cancel = nullptr);
bool detectSoma(const std::vector<float>& mov, int nb, int ch, int cw, int y0, int x0, int h, int w,
                const DetectOptions& options, DetectOutput& out, std::string& err, const std::atomic<bool>* cancel = nullptr);

// Explicit polarity for the base detector and controlled comparisons.
bool makeSomaEvidence(const std::vector<float>& mov, int nb, int h, int w, const DetectOptions& options, SomaPolarity polarity,
                      SomaEvidence& evidence, std::string& err, const std::atomic<bool>* cancel = nullptr);
// When requested, acceptedSeeds has one entry per final ROI in out.stat order.
bool detectSomaFromEvidence(const std::vector<float>& mov, const SomaEvidence& evidence, int y0, int x0, int h, int w,
                            const DetectOptions& options, SomaPolarity polarity, DetectOutput& out, std::string& err,
                            const std::atomic<bool>* cancel = nullptr, std::vector<SomaDetectionSeed>* acceptedSeeds = nullptr,
                            const SomaActivityPlan* activityPlan = nullptr);
bool detectSoma(const std::vector<float>& mov, int nb, int ch, int cw, int y0, int x0, int h, int w,
                const DetectOptions& options, SomaPolarity polarity, DetectOutput& out, std::string& err,
                const std::atomic<bool>* cancel = nullptr);

}  // namespace neo2p
