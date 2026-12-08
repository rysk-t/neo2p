// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
#pragma once

#include <atomic>

#include "detect.h"

namespace neo2p {
namespace core::motion { class ThreadPool; }

struct LccdBlocks {
    int height = 0, width = 0;
    std::vector<std::vector<float>> maps;
    std::vector<float> meanImg, maxProj, vcorr;
};

const char* detectMethodName(DetectMethod method);
double lccdRadiusPx(const DetectOptions& options);
bool makeLccdBlocks(const std::vector<float>& mov, int nb, int h, int w, int threads, LccdBlocks& blocks,
                    std::string& err, const std::atomic<bool>* cancel = nullptr);
bool makeLccdBlocks(const std::vector<float>& mov, int nb, int h, int w, core::motion::ThreadPool& pool,
                    LccdBlocks& blocks, std::string& err, const std::atomic<bool>* cancel);
// Scratch owned by one search over a single immutable LccdBlocks.
struct LccdRadiusMaps {
    const LccdBlocks* blocks = nullptr;
    double radius = 0;
    std::vector<std::vector<float>> maps;
    std::vector<float> meanMap;
    bool hasMeanMap = false;
};
bool detectLccdFromBlocks(const LccdBlocks& blocks, int y0, int x0, int h, int w, const DetectOptions& options,
                          DetectOutput& out, std::string& err, const std::atomic<bool>* cancel = nullptr);
bool detectLccdFromBlocks(const LccdBlocks& blocks, int y0, int x0, int h, int w, const DetectOptions& options,
                          DetectOutput& out, std::string& err, const std::atomic<bool>* cancel,
                          LccdRadiusMaps* cache, core::motion::ThreadPool* borrowed);
bool detectLccd(const std::vector<float>& mov, int nb, int ch, int cw, int y0, int x0, int h, int w,
                const DetectOptions& options, DetectOutput& out, std::string& err, const std::atomic<bool>* cancel = nullptr);

void mergeHybridDetections(DetectOutput& suite, DetectOutput lccd, int h, int w, const DetectOptions& options);
bool detectWithMethod(std::vector<float>& mov, int nb, int ch, int cw, int y0, int x0, int h, int w,
                      const DetectOptions& options, DetectOutput& out, std::string& err, const std::atomic<bool>* cancel = nullptr,
                      const LccdBlocks* originalBlocks = nullptr, const std::vector<float>* rawNoise = nullptr);

}  // namespace neo2p
