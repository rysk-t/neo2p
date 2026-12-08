// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// One day's recording aligned to another day's, for the same cells (our own method in place of
// the PatchWarp port). From the two days' summary images (the mean and the max over time, ...; the same size):
//
//   1. rotation and shift of the whole field: this day's images rotated about the centre by each angle of a search
//      (coarse, then fine), each phase-correlated with the reference's (the types' correlation surfaces summed); the
//      angle and shift of the highest peak.
//   2. an affine transform (6 parameters: also scale, x and y apart, and shear): this day's images resampled with
//      the transform so far, blocks of them (half overlapping) phase-correlated with the reference's, and the
//      transform fitted to the blocks' positions by least squares, blocks far from the fit left out; again until
//      the fit no longer moves.
//   3. optionally (Options::blocks) what the affine transform leaves: the blocks' shifts measured again (three
//      passes, each of what the one before left), those with a clear peak kept (the others filled from their
//      neighbours), interpolated linearly between the blocks' centres (carried on beyond the outermost) and added to
//      the transform. Kept only if the images correlate better with it than without.
//
// Checked against the PatchWarp port before that was removed (2026-11-16).
//
// The result is one sampling position in this day's frame for every pixel of the reference's (Map), applied
// bilinearly.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace neo2p::core::dayalign {

struct Options {
    double maxAngle = 15;     // the rotation searched, +- degrees
    double angleStep = 1;     // the coarse search's step (the fine one: a tenth of it)
    int block = 128;          // the blocks' side (a power of two; halved for small images), their step half of it
    int rounds = 10;          // affine fits at most (until a fit moves no corner by 0.02 px)
    bool blocks = true;       // step 3
    int blockPasses = 3;      // its measurements, each of what the one before left
    double blockGain = 1e-4;  // step 3 kept when the correlation rises by more than this
    double smoothSigma = 3;   // Gaussian on the correlation surface (px)
    // The spectra divided by their magnitude to this power (1: the phase correlation, 0: the plain cross-correlation).
    // 0.5 with smoothSigma 3: the smallest errors on neo2p_day_align_test's images (1 with 1.5: four times larger,
    // the noise above the cells' frequencies weighted like the cells).
    double whiten = 0.5;
};

struct Result {
    int H = 0, W = 0, types = 0;
    // The reference's pixel (x = column, y = row, 0-based) into this day's: x' = a0 x + a1 y + a2, y' = a3 x + a4 y + a5.
    std::array<double, 6> affine = {1, 0, 0, 0, 1, 0};
    double rigidDeg = 0;  // step 1's angle
    // Step 3: gx x gy blocks (row-major), their centres bx / by (reference pixels) and what they add to the affine
    // position (this day's pixels); ok: measured (else filled from the neighbours). used: added to the map.
    int block = 0, gx = 0, gy = 0;
    std::vector<float> bx, by, dx, dy;
    std::vector<uint8_t> ok;
    bool used = false;
    int fitted = 0;  // blocks in the last affine fit
    // The first type's correlation with the reference's, over the pixels with a sample: as it is, after step 1,
    // after step 2 and after step 3 (NaN when not done).
    double corr[4] = {0, 0, 0, 0};
    double seconds = 0;
    double rotationDeg() const;                  // of the affine transform
    std::array<double, 2> scale() const;         // along x and y
    std::array<double, 2> centreShift() const;   // this day's position of the reference's centre less the centre (px)
};

// ref, mov: the reference's and this day's summary images (H x W each), the same types in the same order.
bool align(const std::vector<std::vector<double>>& ref, const std::vector<std::vector<double>>& mov, int H, int W, const Options& o,
           Result& r, std::string& err);

// Where each reference pixel samples this day's frame (NaN: outside it).
struct Map {
    int H = 0, W = 0;
    std::vector<float> sx, sy;
};
// Select the scalar reference for backend comparisons.
void setMapSimd(bool enabled);
Map makeMap(const Result& r);
// src (W x H, this day's frame) into out (the reference's pixels), bilinear; a pixel with no sample: fill.
void applyMap(const Map& m, const int16_t* src, int16_t fill, int16_t* out);
void applyMap(const Map& m, const int16_t* src, int16_t fill, int16_t* out, const uint64_t* srcInvalid, uint64_t* dstInvalid);
// Apply the same interpolation to output rows [y0, y1).
void applyMapRows(const Map& m, const int16_t* src, int16_t fill, int16_t* out, int y0, int y1, const uint64_t* srcInvalid = nullptr,
                  uint64_t* dstInvalid = nullptr);
void applyMap(const Map& m, const float* src, float fill, float* out);
void applyMap(const Map& m, const float* src, float fill, float* out, const uint64_t* srcInvalid, uint64_t* dstInvalid);

}  // namespace neo2p::core::dayalign
