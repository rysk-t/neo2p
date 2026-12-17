// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#pragma once
#include "detect.h"
#include "finite_bits.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>

namespace neo2p::cnn {

// Shared by the training replay and the native classifier. Only inputs available
// when re-extracting from stat.json and the movie may enter this vector.
using CellFeatures = std::array<double, 15>;

inline CellFeatures cellFeatures(const RoiStat& roi, const float* f, const float* neuropil, int frames) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const int n = int(roi.lam.size());
    double sum = 0, square = 0, high = 0;
    for (const float w : roi.lam) {
        sum += w;
        square += double(w) * w;
        high = std::max(high, double(w));
    }
    // Welford moments on common frames. Do not turn dropped frames into a shared signal.
    double a = 0, b = 0, aa = 0, bb = 0, ab = 0;
    int pairs = 0;
    for (int t = 0; t < frames; ++t) {
        if (!core::finiteBits(f[t]) || !core::finiteBits(neuropil[t])) continue;
        ++pairs;
        const double da = f[t] - a, db = neuropil[t] - b;
        a += da / pairs;
        b += db / pairs;
        aa += da * (f[t] - a);
        bb += db * (neuropil[t] - b);
        ab += da * (neuropil[t] - b);
    }
    const double level = std::abs(a) + std::abs(b);
    return {{
        roi.cnnScore,
        std::log(double(std::max(1, n))),
        roi.compact,
        roi.aspectRatio,
        square > 0 ? sum * sum / (square * n) : nan,
        n ? double(std::count(roi.overlap.begin(), roi.overlap.end(), uint8_t(1))) / n : nan,
        roi.snr,
        roi.skew,
        level > 0 ? roi.std / level : nan,
        level > 0 ? (a - b) / level : nan,
        aa > 0 && bb > 0 ? ab / std::sqrt(aa * bb) : nan,
        aa > 0 && bb > 0 ? .5 * std::log(aa / bb) : nan,
        sum > 0 ? high * n / sum : nan,
        roi.std > 0 ? std::log(double(roi.std)) : nan,
        roi.npixNorm,
    }};
}

}  // namespace neo2p::cnn
