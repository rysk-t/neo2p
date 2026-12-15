// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
#pragma once

#include "soma.h"

namespace neo2p {

struct SomaProjectionCandidate {
    int y, x;
    float score;
    RoiStat roi;
};

// Fit bright anatomy on a signed, spatially aligned projection. Return local fits in
// descending seed-score order, before overlap suppression. No temporal validation.
bool fitSomaProjection(const std::vector<float>& image, const SomaEvidence& reference,
                       const DetectOptions& options, bool invert,
                       std::vector<SomaProjectionCandidate>& candidates, std::string& err);
bool fitSomaProjection(const std::vector<float>& image, const SomaEvidence& reference,
                       const DetectOptions& options, bool invert,
                       std::vector<SomaProjectionCandidate>& candidates, std::string& err,
                       const std::atomic<bool>* cancel);

// Appendable dark footprints from an aligned mean of raw-frame block maxima. Pass the
// bright/activity detector's accepted masks and seeds on the same local image grid.
// Returned order is shared by dark-only and combined catalogs.
bool findBlockMaxDarkSomas(const std::vector<float>& movie, const std::vector<float>& projection,
                           const SomaEvidence& evidence, const DetectOptions& options,
                           const std::vector<RoiStat>& brightActivity, const std::vector<SomaDetectionSeed>& seeds,
                           std::vector<SomaProjectionCandidate>& dark, std::string& err,
                           const std::atomic<bool>* cancel = nullptr);
}  // namespace neo2p
