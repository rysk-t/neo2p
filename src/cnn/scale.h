// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#pragma once

#include "cnn/network.h"
#include "detect.h"

#include <memory>

namespace neo2p::cnn {

// Resample the projected channels, not the full time series. The input to
// candidate ranking uses the same grid as the network.
bool resample(const Image& src, const DetectOptions& options, double factor, Image& dst,
              DetectOptions& scaled, ThreadPool& pool, Cancel cancel, std::string& err);
// The same with the output size given.
bool resample(const Image& src, const DetectOptions& options, int h, int w, Image& dst,
              DetectOptions& scaled, ThreadPool& pool, Cancel cancel, std::string& err);

// Map a peak and its byte probabilities back before thresholding or refining.
Proposal toNative(const Proposal& p, const Image& grid, const Image& native);

// Matching the diameter (DetectOptions::cnnMatchDiameter, src/cnn/match.cpp). The factor, its limits and the
// Resampler serve both CNN detectors, the rest neoSoma CNN 1.0 Light (Max: cnn/residual_match.h). The factor is
// 12 / sqrt(dy * dx): the 12 px reference diameter (the product default, not a measured size of the training
// cells) over the given diameter. When the factor is within 5% of 1 (|factor - 1| < 0.05, a tolerance on the
// factor, not on the diameter) the native image is used, as without the option.
inline constexpr double matchReference = 12;           // px
inline constexpr double matchLow = .5, matchHigh = 3;  // limits of the factor (clamped, reported)
inline constexpr double matchBypass = .05;
inline constexpr double matchPasses[] = {1.18, .87};   // of the applied factor, Light's supplemental passes
inline constexpr int matchMaxSide = 1 << 20;           // px, either side of a matched image
CnnMatch matchFactor(const double diameter[2]);
// False when sqrt(dy * dx) or the factor is not finite and positive (e.g. 1e-200 px underflows to 0).
bool matchUsable(const CnnMatch& match);
// floor(n * factor + 0.5), the size on one axis; 0 when it is not in 1 .. matchMaxSide.
int matchSize(int n, double factor);
// The resampled bins in memory at a time, of a gh x gw grid. With the one before them they take 256 MiB at the
// most, but never less than two bins: on a grid beyond about 5800 x 5800 px those two alone are more. Also at
// most four bins for each thread. So the memory has a limit that the number of bins of the movie does not change.
// The planes, sums and background images of the projection come on top (projectionBytes).
inline constexpr uint64_t matchBuffer = uint64_t(256) << 20;
int matchBins(int threads, int bins, int gh, int gw);
// Host bytes of a matched run: the native bins it is given; what the projection adds to them; what the inference
// holds after they are released, with the larger supplemental pass and the tiles (the OpenCL driver's own not
// included). Then the error for a run that would not fit in `available` bytes besides the native bins (empty
// when it fits), before allocating.
struct MatchMemory { uint64_t movie = 0, projection = 0, inference = 0; };
MatchMemory matchMemory(int bins, int h, int w, double factor, int threads);
std::string matchMemoryError(int bins, int h, int w, double factor, int threads, uint64_t available);

// Bilinear interpolation of h x w images at gh x gw: separable with half-pixel centres, edge replication and,
// when shrinking, the triangle widened by h / gh (antialiasing), along x first. A non-finite sample is left
// out and the other weights renormalised; with none, NaN. One image at a time, or any block of it, with a
// few rows of working memory. Threads can share one; the values do not depend on how the image is divided.
class Resampler {
public:
    Resampler(int h, int w, int gh, int gw);
    // Output rows first .. end - 1 and columns left .. right - 1 of the image src (h x w), into dst.
    void block(const float* src, int first, int end, int left, int right, float* dst) const;
    void rows(const float* src, int first, int end, float* dst) const { block(src, first, end, 0, gw, dst); }
    void image(const float* src, float* dst) const { rows(src, 0, gh, dst); }
    const int h, w, gh, gw;

private:
    struct Taps {
        Taps(int in, int out);
        int count = 0;
        std::vector<int> index;
        std::vector<float> weight;
    };
    const Taps ty, tx;
};

// A map of the grid (Vcorr) at the native size, bilinear with clamped edges.
void resampleMap(const std::vector<float>& src, int sh, int sw, int h, int w, std::vector<float>& dst);
// The detection area at another size (nearest), or null.
std::shared_ptr<const std::vector<std::uint8_t>> resampleArea(const DetectOptions& options, int h, int w, int gh, int gw);

// A proposal of a gh x gw grid on the native h x w image. Its byte probabilities are resampled by exact
// integer bilinear tents over the whole native image, with no fixed native window, so a mask larger than
// 25 x 25 native pixels keeps its outline. Bytes are rounded half up; only those >= maskThreshold are kept.
struct NativeMask {
    int y = 0, x = 0;  // the centre, rounded to the nearest native pixel
    std::vector<int> index;  // y * w + x, row-major
    std::vector<std::uint8_t> value;
};
NativeMask warp(const Proposal& p, int gh, int gw, int h, int w);

}  // namespace neo2p::cnn
