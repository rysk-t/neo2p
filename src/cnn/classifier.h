// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#pragma once
#include "detect.h"

namespace neo2p::cnn {

// Takes the same per-plane traces used to compute the skew and noise statistics.
// The score is a learned estimate of GT agreement, not a biological cell probability.
bool validCandidates(const std::vector<RoiStat>& stat, std::string& err);
bool classifyCells(const std::vector<RoiStat>& stat, const std::vector<float>& f, const std::vector<float>& neuropil,
                   int frames, std::vector<double>& iscell, std::string& err);

}  // namespace neo2p::cnn
