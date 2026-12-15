// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
#pragma once

#include "detect.h"

namespace neo2p {

// Features are measured on detection bins. They do not depend on trace extraction settings,
// a neuropil coefficient, a fitted model, labels, the acquisition site or the ROI's index.
inline constexpr const char* somaFeatureNames[] = {"area",         "growth",     "roundness",   "elongation",  "spread",
                                                   "meanContrast", "meanRim",    "meanSupport", "meanTexture", "maxContrast",
                                                   "maxRim",       "maxSupport", "maxTexture",  "peak",        "skew",
                                                   "persistence",  "coherence",  "surround",    "excess"};
using SomaFeatures = std::array<float, sizeof(somaFeatureNames) / sizeof(*somaFeatureNames)>;

// Movie and projections (mean, maximum minus mean) are crop-relative. Masks are full-image.
SomaFeatures somaFeatures(const RoiStat& roi, const std::vector<float>& movie, const std::vector<float>& mean,
                          const std::vector<float>& amplitude, int h, int w, int y0, int x0, double dy, double dx,
                          const std::vector<uint8_t>& missing = {});
double somaPrediction(const SomaFeatures& f);

} // namespace neo2p
