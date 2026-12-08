// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The cells' size from an image (for the earlier viewer's extraction; 2026-11-01 also
// the acquisition software's ROI size: a button there that estimates the ROI size). No window, no MKL.
#pragma once

#include <vector>

namespace neo2p {

// The cells' diameter from an image (a mean image): bright blobs found as the peaks of differences of Gaussians
// (sigma 1 .. 12 µm by 10 %, the pixels' own µm along x and y), each at the scale where it is strongest; the median of the
// strongest 200's scales; a blob's diameter 2 sqrt(2) sqrt(1.6) sigma (the DoG's own scale). False if no blob stands out.
struct SizeEstimate {
    double diameterUm = 0;
    int blobs = 0;
    double q25Um = 0, q75Um = 0;  // the spread of the blobs' diameters
};
bool estimateDiameter(const std::vector<float>& img, int W, int H, double umPerPxX, double umPerPxY, SizeEstimate& out);
// The smallest diameter estimateDiameter gives (sigma 1 um) [um].
constexpr double kSmallestDiameterUm = 3.578;  // 2 sqrt(2) sqrt(1.6)
// An estimate to go by: not stuck at the smallest sizes (2026-11-01: the dim delayed planes of a short recording, one of
// 114 frames, gave 3.6 - 4.3 um from noise where their direct planes and a long mean gave ~10).
inline bool sizeTrusted(const SizeEstimate& e) { return e.diameterUm >= 1.3 * kSmallestDiameterUm; }
// The median of several planes' estimates, the untrusted left out; 0 if none is trusted.
double medianTrusted(const std::vector<SizeEstimate>& per);
// Auto (a way to set the extraction's settings such as the scale automatically, the image-processing one): from the cells' diameter
// [um] (estimateDiameter on a mean image) and the run's pixels: diameter y, x [px]; spatial_scale, suite2p's 1-4 (a cell of
// 6 / 12 / 24 / 48 px: 3 x 2^scale), the nearest to the diameter's px on a log scale (the pixels' mean); and min_size [um],
// half the diameter.
struct AutoSettings {
    double diameterUm = 0;
    double diameterPx[2] = {0, 0};  // y, x
    int spatialScale = 1;
    double minDiameterUm = 0;
    // spatial_hp_detect [px] (set with the cell's size): twice the diameter, as suite2p's 25 px is to its
    // 12 px cells; the background broader than this taken off before the detection, the cell itself kept
    int spatialHpDetect = 25;
};
AutoSettings autoSettings(double diameterUm, double umPerPxY, double umPerPxX);

}  // namespace neo2p
