// neo2p: unit tests for the polar-coordinate Cell Magic Wand contour finder (src/roi_wand.*).
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
#include "roi_wand.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

int gFailures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++gFailures;
    }
}

// Smooth anti-aliased edge transition for synthetic phantoms (width ~ 1 px).
double smoothStep(double dist) {
    return 1.0 / (1.0 + std::exp(dist * 2.5));
}

void testBrightDisk() {
    const int W = 96, H = 96;
    const double cx = 48.0, cy = 48.0;
    for (double trueR : {5.0, 8.0, 12.0}) {
        std::vector<float> img(size_t(W) * size_t(H), 10.f);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const double r = std::hypot(x - cx, y - cy);
                img[size_t(y) * size_t(W) + size_t(x)] = float(10.0 + 100.0 * smoothStep(r - trueR));
            }
        }
        s2p::MagicWandOptions opt;
        opt.minDiameterUm = trueR;        // 0.5x true diameter
        opt.maxDiameterUm = trueR * 4.0;  // 2.0x true diameter
        opt.smoothness = 0.5;
        const auto res = s2p::magicWand(img, W, H, cx, cy, opt);
        check(res.ok, "bright disk ok");
        const double err = std::abs(res.meanRadiusPx - trueR);
        std::printf("  bright disk R=%.1f -> meanRadiusPx=%.2f (err=%.2f, npix=%zu)\n", trueR, res.meanRadiusPx, err, res.xpix.size());
        check(err <= 1.0, "bright disk radius within +/- 1 px");
        const double eqR = res.equivDiameterUm * 0.5;
        check(std::abs(eqR - trueR) <= 1.0, "bright disk equiv radius within +/- 1 px");
    }
}

void testEllipse() {
    const int W = 96, H = 96;
    const double cx = 48.0, cy = 48.0;
    const double rx = 12.0, ry = 6.0;
    std::vector<float> img(size_t(W) * size_t(H), 5.f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const double u = (x - cx) / rx, v = (y - cy) / ry;
            const double d = (std::hypot(u, v) - 1.0) * std::min(rx, ry);
            img[size_t(y) * size_t(W) + size_t(x)] = float(5.0 + 80.0 * smoothStep(d));
        }
    }
    s2p::MagicWandOptions opt;
    opt.minDiameterUm = 6.0;
    opt.maxDiameterUm = 32.0;
    opt.smoothness = 0.45;
    const auto res = s2p::magicWand(img, W, H, cx, cy, opt);
    check(res.ok, "ellipse ok");
    double minX = 1e9, maxX = -1e9, minY = 1e9, maxY = -1e9;
    for (size_t i = 0; i < res.contourX.size(); ++i) {
        minX = std::min(minX, double(res.contourX[i]));
        maxX = std::max(maxX, double(res.contourX[i]));
        minY = std::min(minY, double(res.contourY[i]));
        maxY = std::max(maxY, double(res.contourY[i]));
    }
    const double estRx = 0.5 * (maxX - minX);
    const double estRy = 0.5 * (maxY - minY);
    std::printf("  ellipse rx=%.1f, ry=%.1f -> estRx=%.2f, estRy=%.2f (npix=%zu)\n", rx, ry, estRx, estRy, res.xpix.size());
    check(std::abs(estRx - rx) <= 1.2, "ellipse semi-major axis accurate");
    check(std::abs(estRy - ry) <= 1.2, "ellipse semi-minor axis accurate");
    check(estRx / estRy > 1.5, "ellipse preserves elongation");
}

void testDarkNucleusRing() {
    const int W = 96, H = 96;
    const double cx = 48.0, cy = 48.0;
    const double rIn = 4.0, rOut = 9.5;
    std::vector<float> img(size_t(W) * size_t(H), 10.f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const double r = std::hypot(x - cx, y - cy);
            const double outer = smoothStep(r - rOut);
            const double inner = smoothStep(r - rIn);
            // Bright cytoplasm ring between rIn and rOut; dark nucleus inside rIn.
            img[size_t(y) * size_t(W) + size_t(x)] = float(10.0 + 120.0 * std::max(0.0, outer - inner));
        }
    }
    s2p::MagicWandOptions opt;
    opt.minDiameterUm = 6.0;
    opt.maxDiameterUm = 28.0;
    opt.smoothness = 0.5;
    opt.darkNucleus = true;

    // Center click inside dark nucleus
    const auto res = s2p::magicWand(img, W, H, cx, cy, opt);
    check(res.ok, "dark-nucleus ring ok");
    const double err = std::abs(res.meanRadiusPx - rOut);
    std::printf("  dark-nucleus ring rIn=%.1f, rOut=%.1f -> meanRadiusPx=%.2f (err=%.2f)\n", rIn, rOut, res.meanRadiusPx, err);
    check(err <= 1.0, "dark-nucleus ring outer radius within +/- 1 px");

    // Slightly off-center click inside dark nucleus
    const auto resOff = s2p::magicWand(img, W, H, cx + 1.5, cy - 1.0, opt);
    check(resOff.ok, "dark-nucleus ring off-center ok");
    const double eqR = resOff.equivDiameterUm * 0.5;
    std::printf("  dark-nucleus ring off-center -> equivR=%.2f (true %.1f)\n", eqR, rOut);
    check(std::abs(eqR - rOut) <= 1.2, "dark-nucleus ring off-center equiv radius accurate");
}

void testNeighborNoLeak() {
    const int W = 96, H = 96;
    const double cx1 = 40.0, cy1 = 48.0, r1 = 6.5;
    const double cx2 = 56.0, cy2 = 48.0, r2 = 6.5;  // 3 px gap between cells
    std::vector<float> img(size_t(W) * size_t(H), 10.f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const double v1 = smoothStep(std::hypot(x - cx1, y - cy1) - r1);
            const double v2 = smoothStep(std::hypot(x - cx2, y - cy2) - r2);
            img[size_t(y) * size_t(W) + size_t(x)] = float(10.0 + 100.0 * std::max(v1, v2));
        }
    }
    s2p::MagicWandOptions opt;
    opt.minDiameterUm = 6.0;
    opt.maxDiameterUm = 36.0;  // large enough to reach the neighbor if leakage occurs
    opt.smoothness = 0.5;
    const auto res = s2p::magicWand(img, W, H, cx1, cy1, opt);
    check(res.ok, "neighbor test ok");
    double maxX = -1e9;
    for (float x : res.contourX) maxX = std::max(maxX, double(x));
    std::printf("  neighbor test r1=%.1f (edge at %.1f, neighbor starts at %.1f) -> meanR=%.2f, maxX=%.2f\n",
                r1, cx1 + r1, cx2 - r2, res.meanRadiusPx, maxX);
    check(std::abs(res.meanRadiusPx - r1) <= 1.0, "neighbor test radius within +/- 1 px");
    check(maxX < cx2 - r2 + 1.0, "contour does not leak into neighboring cell");
}

void testNoisyDisk() {
    const int W = 96, H = 96;
    const double cx = 48.0, cy = 48.0, trueR = 8.0;
    std::mt19937 rng(20261208);
    std::normal_distribution<double> noise(0.0, 25.0);  // SNR = 100 / 25 = 4
    std::vector<float> img(size_t(W) * size_t(H), 0.f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const double r = std::hypot(x - cx, y - cy);
            img[size_t(y) * size_t(W) + size_t(x)] = float(50.0 + 100.0 * smoothStep(r - trueR) + noise(rng));
        }
    }
    s2p::MagicWandOptions opt;
    opt.minDiameterUm = 8.0;
    opt.maxDiameterUm = 32.0;
    opt.smoothness = 0.6;
    const auto res = s2p::magicWand(img, W, H, cx, cy, opt);
    check(res.ok, "noisy disk ok");
    double maxDev = 0.0;
    for (size_t i = 0; i < res.contourX.size(); ++i) {
        const double r = std::hypot(res.contourX[i] - cx, res.contourY[i] - cy);
        maxDev = std::max(maxDev, std::abs(r - trueR));
    }
    std::printf("  noisy disk (SNR=4) R=%.1f -> meanR=%.2f, maxRadialDev=%.2f\n", trueR, res.meanRadiusPx, maxDev);
    check(std::abs(res.meanRadiusPx - trueR) <= 1.0, "noisy disk mean radius within +/- 1 px");
    check(maxDev <= 2.5, "noisy disk max radial deviation bounded");
}

void testAnisotropicAndEdgeCases() {
    // Anisotropic pixels: physical circle of radius 10 um with ux=2 um/px, uy=1 um/px -> rx=5 px, ry=10 px.
    const int W = 64, H = 64;
    const double cx = 32.0, cy = 32.0, ux = 2.0, uy = 1.0, trueRUm = 10.0;
    std::vector<float> img(size_t(W) * size_t(H), 0.f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const double rUm = std::hypot((x - cx) * ux, (y - cy) * uy);
            img[size_t(y) * size_t(W) + size_t(x)] = float(100.0 * smoothStep((rUm - trueRUm) / uy));
        }
    }
    s2p::MagicWandOptions opt;
    opt.minDiameterUm = 10.0;
    opt.maxDiameterUm = 40.0;
    opt.smoothness = 1.0;  // physical circle
    opt.umPerPxX = ux;
    opt.umPerPxY = uy;
    const auto res = s2p::magicWand(img, W, H, cx, cy, opt);
    check(res.ok, "anisotropic ok");
    std::printf("  anisotropic D_um=%.1f -> equivDiameterUm=%.2f\n", 2.0 * trueRUm, res.equivDiameterUm);
    check(std::abs(res.equivDiameterUm - 2.0 * trueRUm) <= 2.0, "anisotropic physical diameter accurate");

    // NaN crop border (like Vcorr.npy)
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            if (x < 8 || x >= W - 8 || y < 8 || y >= H - 8) img[size_t(y) * size_t(W) + size_t(x)] = nan;
    const auto resNan = s2p::magicWand(img, W, H, cx, cy, opt);
    check(resNan.ok, "NaN border handled");
    const auto resBadSeed = s2p::magicWand(img, W, H, 2.0, 2.0, opt);
    check(!resBadSeed.ok, "seed on NaN rejected cleanly");
    const auto resOob = s2p::magicWand(img, W, H, -5.0, 10.0, opt);
    check(!resOob.ok, "out-of-bounds seed rejected cleanly");
}

void testMaxInscribedCircle() {
    const auto near = [](double a, double b, double tol) { return std::abs(a - b) <= tol; };
    // A rectangle of 10 x 4 px: its short side, on the long middle line
    const auto rect = s2p::maxInscribedCircle({2, 12, 12, 2}, {3, 3, 7, 7}, 1, 1);
    check(near(rect.diameterUm, 4, .05) && near(rect.y, 5, .05) && rect.x > 3.9 && rect.x < 10.1, "inscribed: rectangle");
    // The same in um: 10 x 0.5 um against 4 x 2 um, so the 5 um side is now the shorter
    const auto aniso = s2p::maxInscribedCircle({2, 12, 12, 2}, {3, 3, 7, 7}, 0.5, 2);
    check(near(aniso.diameterUm, 5, .05) && near(aniso.x, 7, .1), "inscribed: measured in um, not px");
    // A right triangle 3-4-5: the incircle's diameter 2, its center (1, 1)
    const auto tri = s2p::maxInscribedCircle({0, 4, 0}, {0, 0, 3}, 1, 1);
    check(near(tri.diameterUm, 2, .02) && near(tri.x, 1, .05) && near(tri.y, 1, .05), "inscribed: triangle");
    // An L: the center of the bounding box is outside it; and a disc with a thin spike keeps the disc's size
    const auto ell = s2p::maxInscribedCircle({0, 12, 12, 3, 3, 0}, {0, 0, 3, 3, 12, 12}, 1, 1);
    check(near(ell.diameterUm, 2 * 6 / (2 + std::sqrt(2.0)), .05) && ell.x < 3 && ell.y < 3, "inscribed: concave contour");
    std::vector<float> x, y;
    for (int t = 0; t < 72; ++t) {
        const double th = 2 * 3.14159265358979 * t / 72, r = t == 0 ? 15 : 6;
        x.push_back(float(30 + r * std::cos(th) / 0.8)), y.push_back(float(20 + r * std::sin(th) / 1.2));
    }
    const auto spike = s2p::maxInscribedCircle(x, y, 0.8, 1.2);
    check(near(spike.diameterUm, 12, .2) && near(spike.x, 30, .3) && near(spike.y, 20, .3), "inscribed: a spike does not enlarge it");
    // Nothing to fit in
    check(s2p::maxInscribedCircle({1, 2}, {1, 2}, 1, 1).diameterUm == 0, "inscribed: fewer than three vertices");
    check(s2p::maxInscribedCircle({1, 2, 3}, {1, 2, 3}, 1, 1).diameterUm == 0, "inscribed: no area");
    check(s2p::maxInscribedCircle({1, 1, 1}, {2, 2, 2}, 1, 1).diameterUm == 0, "inscribed: a point");
    check(s2p::maxInscribedCircle({0, 4, 0}, {0, 0, 3}, 0, 1).diameterUm == 0, "inscribed: no pixel size");
    check(s2p::maxInscribedCircle({0, 4, std::numeric_limits<float>::quiet_NaN()}, {0, 0, 3}, 1, 1).diameterUm == 0, "inscribed: NaN");
}

}  // namespace

int main() {
    std::printf("neo2p_roi_wand_test\n");
    testBrightDisk();
    testEllipse();
    testDarkNucleusRing();
    testNeighborNoLeak();
    testNoisyDisk();
    testAnisotropicAndEdgeCases();
    testMaxInscribedCircle();
    if (gFailures) {
        std::fprintf(stderr, "FAILED (%d checks)\n", gFailures);
        return 1;
    }
    std::printf("ALL PASSED\n");
    return 0;
}
