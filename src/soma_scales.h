// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#pragma once

#include "detect.h"

namespace neo2p::soma {

inline constexpr std::array<int, 2> diameterOffsets{-15, 15};
using ScalePasses = std::array<std::vector<RoiStat>, diameterOffsets.size()>;

// Inputs have already passed each detector's mask, size and overlap filters.
// Keep the primary rows in their original order. New rows start as review candidates.
bool appendScales(DetectOutput& result, ScalePasses& passes, int ch, int cw, int y0, int x0,
                  const DetectOptions& options, std::string& err, const std::atomic<bool>* cancel);

}  // namespace neo2p::soma
