// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#pragma once
#include "detect.h"

namespace neo2p::cnn {

struct Image;
struct Proposal;

bool makeRoi(const Image& im, const Proposal& p, float score, const DetectOptions& o,
             int y0, int x0, RoiStat& roi);

bool detect(std::vector<float>& movie, int bins, int ch, int cw, int y0, int x0, int h, int w,
            const DetectOptions& options, DetectOutput& out, std::string& err, const std::atomic<bool>* cancel);

}  // namespace neo2p::cnn
