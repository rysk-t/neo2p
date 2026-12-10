// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
#pragma once

#include "detect.h"

namespace neo2p {

// Threshold-independent evidence for the NeoSoma (low SNR) detector. All maps have cropped image dimensions.
// There is no second copy of the movie: the matched filter and the correlation statistics work a bin at a time.
// Auto-optimize can reuse these maps when trying different thresholds at the same diameter.
struct SomaEvidence {
    int height = 0, width = 0, bins = 0, halfWindow = 0;
    double radiusY = 0, radiusX = 0, decay = 0;
    std::vector<int> samples;
    // meanSeeds is nonzero only at anatomical local maxima; activitySeeds is a dense robust-Z map.
    // darkSeeds is prepared only when somaDarkCores is enabled, for the same diameter and polarity setting.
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

}  // namespace neo2p
