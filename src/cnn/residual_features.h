// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#pragma once
#include "cnn/residual.h"
#include "motion_correct.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <stdexcept>

namespace neo2p::cnn::residual {

using Planes = std::array<Values, channels>;

inline void checkCancel(Cancel cancel) {
    if (stopped(cancel)) throw std::runtime_error("Canceled");
}

inline float square(float x) { return x * x; }

// Torch median takes the lower of two middle values. The final percentile
// normalization, in contrast, linearly interpolates between neighbours.
inline float lowerMedian(Values scratch) {
    auto mid = scratch.begin() + (scratch.size() - 1) / 2;
    std::nth_element(scratch.begin(), mid, scratch.end());
    return *mid;
}

// Four independent float accumulators for time-axis reductions. Keep this
// order independent of how many host workers are processing the field.
template<class F> float timeSum(int count, F value) {
    float s[4]{};
    int i = 0;
    for (; i + 3 < count; i += 4)
        for (int j = 0; j < 4; ++j) s[j] += value(i + j);
    for (int j = 0; i < count; ++i, ++j) s[j] += value(i);
    return s[0] + s[1] + s[2] + s[3];
}

// Binary16 round trip for the normalized traces and anchor correlations
// (bounded by one apart from roundoff). No half arithmetic is required.
inline float half(float value) {
    if (std::abs(value) < 0x1p-14f) return std::nearbyint(value * 0x1p24f) * 0x1p-24f;
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    bits = (bits + 0xfffu + ((bits >> 13) & 1u)) & 0xffffe000u;
    std::memcpy(&value, &bits, sizeof(bits));
    return value;
}

void activity(Values& movie, int bins, int h, int w, Planes& maps, const DetectOutput& projections,
              ThreadPool& pool, Cancel cancel);

// The steps below are shared with matchedFeatures (residual_match.cpp), which reads the same values in pieces.
float projectionLog(float x);
// Planes 1, 2 and 4 from the finished planes 0 and 3.
void localBrightness(Planes& maps, int h, int w, ThreadPool& pool, Cancel cancel);
// The percentile normalization of one plane. dst can be the plane itself.
void scale(const Values& plane, float* dst);

struct ReferenceTile {
    int top, left, used = 0;
    std::array<int, 16> positions{};
};
// The tiles with at least three anchors: those of the first phase, then from `boundary` the shifted ones. The
// place in this list decides a tile's batch, whatever the order they are computed in.
std::vector<ReferenceTile> referenceTiles(int h, int w, int& boundary, Cancel cancel);
// The normalized trace of a pixel (y * w + x) in binary16 precision, `count` values.
using TraceAt = std::function<const float*(int)>;
// Add one tile to planes 12 .. 15 and the number of tiles at each pixel.
void referenceTile(const TraceAt& traces, int count, int h, int w, const ReferenceTile& tile, int batch,
                   const std::array<float*, 5>& sums);

float activityLog(float x);
float activityLog1p(float x);
// The number of values one scan of a frames x h x w batch adds as a block.
int scanBlock(int h, int w, int frames);
// dst = above + the means of the box 2 r + 1 wide along the row src. sums: w + 1 values of work.
void addRowMeans(const float* src, int w, int r, int block, float* sums, const float* above, float* dst);
// Planes 16 and 17 from the brightness.
void contrast(const Values& mean, int h, int w, Planes& maps);
void root(Values& plane);
// The float32 temporal mean moved to the projections' brightness origin.
void shiftBrightness(Values& mean, const DetectOutput& projections);
// The floors of the brightness and the deviation, then plane 20 and the deviation relative to the brightness.
void divideBrightness(Values& mean, Values& sd, Planes& maps);
// Planes 21 .. 31 from the sums over the neighbourhoods. Planes 24, 25 hold the maxima and 30, 31 the numerators.
void activityPlanes(const Values& sd, const std::array<Values, 7>& agg, const std::array<Values, 2>& denom, Planes& maps);

}  // namespace neo2p::cnn::residual
