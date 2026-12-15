// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only.
#pragma once
#include "soma.h"

namespace neo2p {
struct SomaMotionReview {
    double r2 = std::numeric_limits<double>::quiet_NaN();
    bool flagged() const { return r2 >= 0.25; }
};

// Binned movie in local coordinates, detections in full-image coordinates. Returns one entry
// per ROI. A non-activity ROI or unavailable measurement has NaN r2. The score describes
// motion-correlated fluorescence and is independent of ROI acceptance and iscell labels.
bool scoreSomaMotion(const std::vector<float>& movie, int bins, int height, int width, int y0, int x0, double diameter,
                     const std::vector<RoiStat>& rois, const std::vector<SomaDetectionSeed>& seeds,
                     std::vector<SomaMotionReview>& out, std::string& err, const std::atomic<bool>* cancel = nullptr);
} // namespace neo2p
