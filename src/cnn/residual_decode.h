// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#pragma once
#include "cnn/residual.h"
#include "cnn/residual_match.h"

#include <optional>

namespace neo2p::cnn::residual {

struct Peak {
    int y, x, index;  // half-resolution grid and original row-major order
    float score;
};

std::vector<Peak> maxima(const Values& centers, int rows, int cols);

// Consume candidates in descending score order. The window's origin is
// 2 * grid - 14, including when the last grid point covers an odd edge.
// With `matched` the candidates are on another grid: masks, centres, the area
// and suppression rules are then those of the native h x w image.
class Selection {
    int h, w, y0, x0, nx;
    std::optional<NativeGrid> matched;
    const DetectOptions& options;
    DetectOutput& out;
    std::vector<std::vector<size_t>> buckets;
    std::vector<std::array<int, 4>> bounds;  // matched: first and last row, first and last column of each mask
    std::vector<uint8_t> occupied;

    void acceptMatched(const Peak& peak, const float* region);
    bool duplicate(const RoiStat& roi, const RoiStat& other);
    void mark(const RoiStat& roi, uint8_t value);
    size_t pixel(const RoiStat& r, size_t i) const { return size_t(r.ypix[i] - y0) * w + r.xpix[i] - x0; }

public:
    Selection(int h, int w, int y0, int x0, const DetectOptions& options, DetectOutput& out,
              std::optional<NativeGrid> matched = {});
    void accept(const Peak& peak, const float* region);
    void finish(int fullH, int fullW);
};

}  // namespace neo2p::cnn::residual
