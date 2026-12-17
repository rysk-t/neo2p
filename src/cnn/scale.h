// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#pragma once

#include "cnn/network.h"
#include "detect.h"

namespace neo2p::cnn {

// Resample the projected channels, not the full time series. The input to
// candidate ranking uses the same grid as the network.
bool resample(const Image& src, const DetectOptions& options, double factor, Image& dst,
              DetectOptions& scaled, ThreadPool& pool, Cancel cancel, std::string& err);

// Map a peak and its byte probabilities back before thresholding or refining.
Proposal toNative(const Proposal& p, const Image& grid, const Image& native);

}  // namespace neo2p::cnn
