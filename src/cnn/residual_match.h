// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#pragma once
#include "cnn/residual_features.h"

#include <string>

namespace neo2p::cnn::residual {

// Matching the diameter (DetectOptions::cnnMatchDiameter) for neoSoma CNN 1.0 Max. The one-second bins are
// resampled to a gh x gw grid before the 32 planes (matchFactor, matchSize and Resampler of cnn/scale.h), and each
// candidate's 30 x 30 probabilities are read back at the native pixel centres before the mask threshold.

inline constexpr int minSide = 96;  // px, either side of the native image and of the grid
inline constexpr int minBins = 32;  // one-second bins
// The smallest side [px] of the native image that detect() takes with these options: minSide, or more when matching
// the diameter makes the grid smaller than the image.
int minNativeSide(const DetectOptions& options);

// Traces in memory at a time. The number of bins changes how the grid is divided to stay below it, not the
// planes: at least 70 rows of 67 columns are held (about 90 MiB for 5000 bins).
inline constexpr size_t matchWork = size_t(512) << 20;

// The 32 planes, bit for bit those of features() on a movie resampled as a whole. The resampled movie is never in
// memory or in a file: its rows and bins are computed again from the native bins, six times in all. out gets the
// mean and maximum images of the native bins and the brightness origin of the grid. The native bins are released.
void matchedFeatures(Values& movie, int bins, int h, int w, int gh, int gw, Values& planes, DetectOutput& out,
                     ThreadPool& pool, Cancel cancel, size_t work = matchWork);

// Host bytes of a matched run, worked out from the sizes alone: the native bins it is given, what the planes add to
// them, and what the inference holds after they are released (the OpenCL driver's own not included). diagnostics
// (DetectOptions::cnnDiagnostics) keeps the planes before smoothing through the inference as well.
struct MatchMemory { uint64_t movie = 0, features = 0, inference = 0; };
MatchMemory matchMemory(int bins, int h, int w, int gh, int gw, int threads, bool diagnostics = false,
                        size_t work = matchWork);
// The error for a run that would not fit in `available` bytes besides the native bins, before allocating. Empty
// when it fits. The diagnostics' regions are known only with the candidates: 3.6 kB each, checked then.
std::string matchMemoryError(int bins, int h, int w, int gh, int gw, int threads, uint64_t available,
                             bool diagnostics = false);
std::string matchRegionsError(size_t candidates, uint64_t available);

// From the grid to the native image, in double precision and in the order of the Python reference.
struct NativeGrid {
    NativeGrid(int h, int w, int gh, int gw);
    int h, w;
    double fy, fx;  // gh / h, gw / w: the factors after rounding the sizes
    int minArea;    // max(4, floor(14 / (fy * fx) + 0.5)) native px
    // The centre of a stride-two grid point (2 p + 0.5 on the grid), and the pixel nearest to it (the lower of two).
    // It lies in the outer half of the first pixel when f > 2: (2 p + 1) / f - 0.5 >= -0.5.
    double centre(int p, double f) const { return (2 * p + 1) / f - .5; }
    static int pixel(double centre, int length);
};
// The native pixels where a candidate's probability is at least 0.50, in row-major order: bilinear, half-pixel
// centres, zero outside the 30 x 30 region. nearest: the index of the pixel closest to the candidate's centre,
// the first of equal ones.
struct NativeRegion { std::vector<int> y, x; std::vector<float> value; size_t nearest = 0; };
NativeRegion nativeRegion(const NativeGrid& grid, int py, int px, const float* region);

}  // namespace neo2p::cnn::residual
