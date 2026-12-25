// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
//
// Polar-coordinate dynamic-programming "Cell Magic Wand" contour finder.
// Inspired by ImageJ/Fiji's Cell Magic Wand tool (Theo Walker, Fitzpatrick Lab, MIT License;
// see NOTICE.md). Independent implementation; no third-party code is copied.
#pragma once

#include <string>
#include <vector>

namespace s2p {

struct MagicWandOptions {
    double minDiameterUm = 5.0;   // minimum cell diameter [um] (or px when umPerPx == 1)
    double maxDiameterUm = 20.0;  // maximum cell diameter [um] (or px when umPerPx == 1)
    double smoothness = 0.5;      // [0, 1]: 0 = follows fine irregularities, 1 = circular
    bool darkNucleus = false;     // false: bright soma; true: bright cytoplasmic ring around dark nucleus
    double umPerPxX = 1.0;        // physical pixel size along X (> 0)
    double umPerPxY = 1.0;        // physical pixel size along Y (> 0)
    int numAngles = 72;           // angular rays around 360 deg
};

struct MagicWandResult {
    bool ok = false;
    std::string error;
    double seedX = 0, seedY = 0;           // seed in pixel-center coordinates
    std::vector<float> contourX, contourY; // closed contour vertices in pixel-center coordinates
    std::vector<int> xpix, ypix;           // interior pixels in [0, W) x [0, H)
    std::vector<float> lam;                // uniform weights (1.0f)
    double meanRadiusPx = 0;               // mean radial distance of contour in pixels
    double equivDiameterUm = 0;            // 2 * sqrt(area_um2 / pi)
};

// Find a cell contour around (seedX, seedY) in a row-major W x H float image.
// Coordinates are pixel-center based (integer pixel (x, y) is centered at (x, y)).
MagicWandResult magicWand(const float* img, int W, int H, double seedX, double seedY, const MagicWandOptions& opt = {});

inline MagicWandResult magicWand(const std::vector<float>& img, int W, int H, double seedX, double seedY,
                                 const MagicWandOptions& opt = {}) {
    if (W <= 0 || H <= 0 || img.size() < size_t(W) * size_t(H)) {
        MagicWandResult r;
        r.error = "Image is empty or dimensions do not match";
        return r;
    }
    return magicWand(img.data(), W, H, seedX, seedY, opt);
}

// The maximum inscribed circle of a closed contour (vertices in pixel-center coordinates, as magicWand gives them): a circle
// in um, so an ellipse in px where the pixel is not square. The contour's inside has no holes. diameterUm 0: no such circle.
struct InscribedCircle {
    double x = 0, y = 0;    // its center, pixel-center coordinates
    double diameterUm = 0;  // [um] (or px when umPerPx == 1)
};
InscribedCircle maxInscribedCircle(const std::vector<float>& contourX, const std::vector<float>& contourY, double umPerPxX,
                                   double umPerPxY);

}  // namespace s2p
