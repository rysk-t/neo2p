// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#pragma once
#include "cnn/model.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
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
inline constexpr int imageBytes = 4 * inputs + 2 * 8 + 4 + 1;  // for each pixel of an Image

// Match the float32 division used for training, including the final rounding at each pixel.
void binMean(float* sum, size_t pixels, int frames, const int* invalid);

// Reuses the binned movie for high-pass and variance-normalized values.
bool project(std::vector<float>& movie, int bins, int h, int w, Image& image,
             ThreadPool& pool, Cancel cancel, std::string& err);

// The same planes, bit for bit, of a movie that is never in memory as a whole: read(t, dst) writes bin t (h x w).
// It is called three times for each bin, from several threads. At most `held` consecutive bins are kept at a time,
// so the memory does not grow with the number of bins.
using BinReader = std::function<void(int t, float* dst)>;
bool project(const BinReader& read, int bins, int h, int w, int held, Image& image,
             ThreadPool& pool, Cancel cancel, std::string& err);
// Bytes the latter allocates at its peak, the image included.
std::uint64_t projectionBytes(int h, int w, int held, int threads);

// Only mean, deviation, maximum and missing, computed exactly as project() does. The movie is not changed.
bool moments(const std::vector<float>& movie, int bins, int h, int w, Image& image,
             ThreadPool& pool, Cancel cancel, std::string& err);

}  // namespace neo2p::cnn
