// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
#pragma once

#include "detect.h"
#include "motion_correct.h"
#include <array>

namespace neo2p {
struct PreparedDetection {
    std::array<std::vector<float>, 5> movu, gx, gy;
    std::array<int, 5> rows{}, cols{};
    std::vector<float> sd;
    DetectOutput images;
};

bool prepareDetection(std::vector<float>& movie, int nb, int h, int w, const DetectOptions& options,
                      PreparedDetection& prepared, core::motion::ThreadPool& pool, std::string& err, const std::vector<float>* rawNoise=nullptr, bool scaleOnly=false, const std::atomic<bool>* cancel=nullptr);
bool extractPrepared(std::vector<float>& movie, std::array<std::vector<float>, 5>& scales,
                     const PreparedDetection& prepared, int nb, int ch, int cw, int y0, int x0,
                     int h, int w, const DetectOptions& options, DetectOutput& out, core::motion::ThreadPool& pool, std::string* err = nullptr, const std::atomic<bool>* cancel=nullptr);
}  // namespace neo2p
