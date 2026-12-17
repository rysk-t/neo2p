// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#pragma once
#include "cnn/model.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace neo2p::core::motion { class ThreadPool; }

namespace neo2p::cnn {

using core::motion::ThreadPool;
using Cancel = const std::atomic<bool>*;
inline bool stopped(Cancel cancel) { return cancel && cancel->load(std::memory_order_relaxed); }

struct Image {
    int h = 0, w = 0;
    std::vector<float> input;  // normalized, channels last
    std::vector<double> mean, deviation;  // unnormalized values used for scoring
    std::vector<float> maximum;
    std::vector<std::uint8_t> missing;
};

// Match the float32 division used for training, including the final rounding at each pixel.
void binMean(float* sum, size_t pixels, int frames, const int* invalid);

// Reuses the binned movie for high-pass and variance-normalized values.
bool project(std::vector<float>& movie, int bins, int h, int w, Image& image,
             ThreadPool& pool, Cancel cancel, std::string& err);

}  // namespace neo2p::cnn
