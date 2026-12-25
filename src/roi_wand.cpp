// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
//
// Polar-coordinate dynamic-programming "Cell Magic Wand" contour finder.
// Inspired by ImageJ/Fiji's Cell Magic Wand tool (Theo Walker, Fitzpatrick Lab, MIT License;
// see NOTICE.md). Independent implementation; no third-party code is copied.
#include "roi_wand.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>

namespace s2p {
namespace {

constexpr double kPi = 3.14159265358979323846;

// Bilinear sample in pixel-center coordinates. Returns false if outside bounds or non-finite.
bool sampleBilinear(const float* img, int W, int H, double x, double y, double& out) {
    if (!(std::isfinite(x) && std::isfinite(y))) return false;
    if (x < 0.0 || y < 0.0 || x > double(W - 1) || y > double(H - 1)) return false;
    const int x0 = int(std::floor(x));
    const int y0 = int(std::floor(y));
    const int x1 = std::min(x0 + 1, W - 1);
    const int y1 = std::min(y0 + 1, H - 1);
    const double fx = x - x0;
    const double fy = y - y0;
    const float v00 = img[size_t(y0) * size_t(W) + size_t(x0)];
    const float v10 = img[size_t(y0) * size_t(W) + size_t(x1)];
    const float v01 = img[size_t(y1) * size_t(W) + size_t(x0)];
    const float v11 = img[size_t(y1) * size_t(W) + size_t(x1)];
    if (!(std::isfinite(v00) && std::isfinite(v10) && std::isfinite(v01) && std::isfinite(v11))) return false;
    const double top = v00 * (1.0 - fx) + v10 * fx;
    const double bot = v01 * (1.0 - fx) + v11 * fx;
    out = top * (1.0 - fy) + bot * fy;
    return true;
}

double quantileOf(std::vector<double> vals, double q) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const double pos = std::clamp(q, 0.0, 1.0) * double(vals.size() - 1);
    const size_t i = size_t(pos);
    const size_t j = std::min(i + 1, vals.size() - 1);
    const double f = pos - double(i);
    return vals[i] * (1.0 - f) + vals[j] * f;
}

bool pointInPolygon(double x, double y, const std::vector<float>& px, const std::vector<float>& py) {
    const size_t n = px.size();
    bool inside = false;
    for (size_t a = 0, b = n - 1; a < n; b = a++) {
        const double ax = px[a], ay = py[a];
        const double bx = px[b], by = py[b];
        if ((ay > y) != (by > y)) {
            const double xInt = (bx - ax) * (y - ay) / (by - ay) + ax;
            if (x < xInt) inside = !inside;
        }
    }
    return inside;
}

}  // namespace

MagicWandResult magicWand(const float* img, int W, int H, double seedX, double seedY, const MagicWandOptions& opt) {
    MagicWandResult res;
    res.seedX = seedX;
    res.seedY = seedY;
    if (!img || W <= 0 || H <= 0) {
        res.error = "Invalid image";
        return res;
    }
    if (!(std::isfinite(seedX) && std::isfinite(seedY)) ||
        seedX < -0.5 || seedY < -0.5 || seedX > double(W) - 0.5 || seedY > double(H) - 0.5) {
        res.error = "Seed point is outside the image";
        return res;
    }
    seedX = std::clamp(seedX, 0.0, double(W - 1));
    seedY = std::clamp(seedY, 0.0, double(H - 1));
    res.seedX = seedX;
    res.seedY = seedY;

    const double ux = (opt.umPerPxX > 0.0 && std::isfinite(opt.umPerPxX)) ? opt.umPerPxX : 1.0;
    const double uy = (opt.umPerPxY > 0.0 && std::isfinite(opt.umPerPxY)) ? opt.umPerPxY : 1.0;
    const double minUmPx = std::min(ux, uy);
    const double drUm = 0.5 * minUmPx;

    const double minDia = (opt.minDiameterUm > 0.0 && std::isfinite(opt.minDiameterUm)) ? opt.minDiameterUm : 5.0 * minUmPx;
    const double maxDia = (opt.maxDiameterUm > 0.0 && std::isfinite(opt.maxDiameterUm)) ? opt.maxDiameterUm : 20.0 * minUmPx;
    const double rMinUm = std::max(minUmPx, 0.5 * std::min(minDia, maxDia));
    const double rMaxUm = std::max(rMinUm + drUm, 0.5 * std::max(minDia, maxDia));

    const int nTheta = std::clamp(opt.numAngles, 16, 180);
    const int kMin = std::max(1, int(std::round(rMinUm / drUm)));
    const int kMax = std::max(kMin, int(std::round(rMaxUm / drUm)));
    const int pad = 4;
    const int M = kMax + 1 + pad;
    const int nR = kMax - kMin + 1;

    std::vector<double> cosT(size_t(nTheta), 0.0), sinT(size_t(nTheta), 0.0);
    for (int t = 0; t < nTheta; ++t) {
        const double th = (2.0 * kPi * double(t)) / double(nTheta);
        cosT[size_t(t)] = std::cos(th);
        sinT[size_t(t)] = std::sin(th);
    }

    // 1. Sample local patch into polar coordinates (t, k).
    std::vector<double> raw(size_t(nTheta) * size_t(M), 0.0);
    std::vector<uint8_t> valid(size_t(nTheta) * size_t(M), 0);
    std::vector<double> validVals;
    validVals.reserve(size_t(nTheta) * size_t(M));

    double centerVal = 0.0;
    if (!sampleBilinear(img, W, H, seedX, seedY, centerVal)) {
        res.error = "Seed point is on an invalid (NaN) pixel";
        return res;
    }

    for (int t = 0; t < nTheta; ++t) {
        double lastGood = centerVal;
        for (int k = 0; k < M; ++k) {
            const double rUm = double(k) * drUm;
            const double x = seedX + (rUm / ux) * cosT[size_t(t)];
            const double y = seedY + (rUm / uy) * sinT[size_t(t)];
            double v = 0.0;
            const size_t idx = size_t(t) * size_t(M) + size_t(k);
            if (sampleBilinear(img, W, H, x, y, v)) {
                raw[idx] = v;
                valid[idx] = 1;
                lastGood = v;
                if (k <= kMax + 2) validVals.push_back(v);
            } else {
                raw[idx] = lastGood;
                valid[idx] = 0;
            }
        }
    }

    // 2. Robust intensity normalization so edge scores and smoothness weights are scale-invariant.
    const double lo = quantileOf(validVals, 0.05);
    const double hi = quantileOf(validVals, 0.95);
    const double span = hi - lo;

    std::vector<int> bestIdx(size_t(nTheta), nR / 2);

    if (span > 1e-12) {
        std::vector<double> norm(size_t(nTheta) * size_t(M), 0.0);
        for (size_t i = 0; i < raw.size(); ++i) norm[i] = (raw[i] - lo) / span;

        // 3. Separable zero-phase smoothing: 5-tap Gaussian along r (sigma = 1 radial step = 0.5 px),
        //    then 3-tap circular [0.25, 0.5, 0.25] along theta to suppress pixel noise without edge bias.
        constexpr double kRad[5] = {0.06136, 0.24477, 0.38774, 0.24477, 0.06136};
        std::vector<double> tmp(size_t(nTheta) * size_t(M), 0.0);
        for (int t = 0; t < nTheta; ++t) {
            const size_t base = size_t(t) * size_t(M);
            for (int k = 0; k < M; ++k) {
                double acc = 0.0;
                for (int d = -2; d <= 2; ++d) {
                    const int kk = std::clamp(k + d, 0, M - 1);
                    acc += kRad[d + 2] * norm[base + size_t(kk)];
                }
                tmp[base + size_t(k)] = acc;
            }
        }
        std::vector<double> S(size_t(nTheta) * size_t(M), 0.0);
        for (int t = 0; t < nTheta; ++t) {
            const int tm = (t + nTheta - 1) % nTheta;
            const int tp = (t + 1) % nTheta;
            const size_t b0 = size_t(tm) * size_t(M);
            const size_t b1 = size_t(t) * size_t(M);
            const size_t b2 = size_t(tp) * size_t(M);
            for (int k = 0; k < M; ++k) {
                S[b1 + size_t(k)] = 0.25 * tmp[b0 + size_t(k)] + 0.5 * tmp[b1 + size_t(k)] + 0.25 * tmp[b2 + size_t(k)];
            }
        }

        // Reference intensities for ring peak detection.
        double sCenter = 0.0;
        for (int t = 0; t < nTheta; ++t) sCenter += S[size_t(t) * size_t(M)];
        sCenter /= double(nTheta);

        std::vector<double> searchVals;
        searchVals.reserve(size_t(nTheta) * size_t(nR));
        for (int t = 0; t < nTheta; ++t) {
            const size_t base = size_t(t) * size_t(M);
            for (int k = kMin; k <= kMax; ++k) {
                if (valid[base + size_t(k)]) searchVals.push_back(S[base + size_t(k)]);
            }
        }
        const double sHigh = searchVals.empty() ? 1.0 : quantileOf(searchVals, 0.90);

        // 4. Compute per-angle, per-radius boundary score.
        std::vector<double> score(size_t(nTheta) * size_t(nR), 0.0);
        for (int t = 0; t < nTheta; ++t) {
            const size_t base = size_t(t) * size_t(M);

            // For dark-nucleus ring cells, locate the first bright cytoplasmic ring peak along this ray.
            int kPeak = 0;
            if (opt.darkNucleus) {
                const double ringThresh = sCenter + 0.35 * std::max(0.15, sHigh - sCenter);
                int firstPeak = -1;
                int globalPeak = 1;
                double globalMax = -1e30;
                for (int k = 1; k < kMax; ++k) {
                    const double v = S[base + size_t(k)];
                    if (v > globalMax) globalMax = v, globalPeak = k;
                    if (firstPeak < 0 && v >= ringThresh && v >= S[base + size_t(k - 1)] && v >= S[base + size_t(k + 1)]) {
                        firstPeak = k;
                    }
                }
                kPeak = (firstPeak >= 0) ? firstPeak : globalPeak;
            }

            // Track the darkest intensity seen between the bright cell interior and radius k.
            // Crossing a dark valley and climbing back into a neighboring bright cell incurs a strong barrier penalty.
            double runMin = S[base + size_t(kPeak)];
            for (int k = kPeak + 1; k < kMin; ++k) {
                runMin = std::min(runMin, S[base + size_t(k)]);
            }

            for (int i = 0; i < nR; ++i) {
                const int k = kMin + i;
                const double sIn1 = S[base + size_t(k - 1)];
                const double sIn2 = S[base + size_t(std::max(0, k - 2))];
                const double sOut1 = S[base + size_t(k + 1)];
                const double sOut2 = S[base + size_t(std::min(M - 1, k + 2))];

                // Outward bright-to-dark edge response (peaks right at a step edge with zero bias).
                const double grad = sIn1 - sOut1;
                const double contrast = 0.5 * (sIn1 + sIn2) - 0.5 * (sOut1 + sOut2);
                double sc = 0.70 * grad + 0.30 * contrast;

                if (opt.darkNucleus && k <= kPeak) {
                    // Reject radii inside the dark nucleus or on the rising inner edge of the ring.
                    sc -= 1.5;
                } else {
                    if (k > kPeak) {
                        const double valleyRise = std::max(0.0, (sIn1 - runMin) - 0.15);
                        if (valleyRise > 0.0) sc -= 2.5 * valleyRise;
                        runMin = std::min(runMin, S[base + size_t(k)]);
                    }
                }

                // Strongly discourage stepping outside the valid image / crop.
                if (!valid[base + size_t(k)]) sc -= 2.0;

                score[size_t(t) * size_t(nR) + size_t(i)] = sc;
            }
        }

        // 5. Circular dynamic programming across angles with smoothness constraint.
        const double smooth = std::clamp(opt.smoothness, 0.0, 1.0);
        if (smooth >= 0.999 || nR == 1) {
            // Perfect circle in physical coordinates (matching ImageJ Cell Magic Wand roughness == 0).
            int bestR = 0;
            double bestSum = -1e300;
            for (int i = 0; i < nR; ++i) {
                double sum = 0.0;
                for (int t = 0; t < nTheta; ++t) sum += score[size_t(t) * size_t(nR) + size_t(i)];
                if (sum > bestSum) bestSum = sum, bestR = i;
            }
            bestIdx.assign(size_t(nTheta), bestR);
        } else {
            const int maxStep = std::max(1, int(std::round(1.0 + (1.0 - smooth) * 5.0)));
            const double wSmooth = 0.005 + 0.35 * smooth * smooth;

            auto runPinned = [&](int startState, std::vector<int>& outPath) -> double {
                const double kNegInf = -1e300;
                std::vector<double> dp(size_t(nR), kNegInf), nextDp(size_t(nR), kNegInf);
                std::vector<int> parent(size_t(nTheta) * size_t(nR), 0);
                dp[size_t(startState)] = score[size_t(startState)];

                for (int t = 1; t < nTheta; ++t) {
                    std::fill(nextDp.begin(), nextDp.end(), kNegInf);
                    const size_t scBase = size_t(t) * size_t(nR);
                    const size_t pBase = size_t(t) * size_t(nR);
                    for (int r = 0; r < nR; ++r) {
                        const int pLo = std::max(0, r - maxStep);
                        const int pHi = std::min(nR - 1, r + maxStep);
                        double bestVal = kNegInf;
                        int bestPrev = pLo;
                        for (int pr = pLo; pr <= pHi; ++pr) {
                            if (dp[size_t(pr)] <= kNegInf * 0.5) continue;
                            const double diff = double(r - pr);
                            const double val = dp[size_t(pr)] - wSmooth * diff * diff;
                            if (val > bestVal) bestVal = val, bestPrev = pr;
                        }
                        if (bestVal > kNegInf * 0.5) {
                            nextDp[size_t(r)] = bestVal + score[scBase + size_t(r)];
                            parent[pBase + size_t(r)] = bestPrev;
                        }
                    }
                    dp.swap(nextDp);
                }

                // Close the loop back to startState.
                const int eLo = std::max(0, startState - maxStep);
                const int eHi = std::min(nR - 1, startState + maxStep);
                double bestTotal = kNegInf;
                int bestEnd = startState;
                for (int r = eLo; r <= eHi; ++r) {
                    if (dp[size_t(r)] <= kNegInf * 0.5) continue;
                    const double diff = double(startState - r);
                    const double val = dp[size_t(r)] - wSmooth * diff * diff;
                    if (val > bestTotal) bestTotal = val, bestEnd = r;
                }
                if (bestTotal <= kNegInf * 0.5) return kNegInf;

                outPath.resize(size_t(nTheta));
                int cur = bestEnd;
                for (int t = nTheta - 1; t >= 1; --t) {
                    outPath[size_t(t)] = cur;
                    cur = parent[size_t(t) * size_t(nR) + size_t(cur)];
                }
                outPath[0] = startState;
                return bestTotal;
            };

            // Determine candidate starting states: exact over all states when nR <= 64,
            // otherwise narrow around a 2-lap wrap-around estimate plus coarse global samples.
            std::vector<int> starts;
            if (nR <= 64) {
                starts.resize(size_t(nR));
                for (int i = 0; i < nR; ++i) starts[size_t(i)] = i;
            } else {
                // Fast 2-lap DP to locate the optimal seam state.
                std::vector<double> dp(size_t(nR), 0.0), nextDp(size_t(nR), 0.0);
                std::vector<int> parent(size_t(2 * nTheta) * size_t(nR), 0);
                for (int i = 0; i < nR; ++i) dp[size_t(i)] = score[size_t(i)];
                for (int step = 1; step < 2 * nTheta; ++step) {
                    const int t = step % nTheta;
                    const size_t scBase = size_t(t) * size_t(nR);
                    const size_t pBase = size_t(step) * size_t(nR);
                    for (int r = 0; r < nR; ++r) {
                        const int pLo = std::max(0, r - maxStep);
                        const int pHi = std::min(nR - 1, r + maxStep);
                        double bestVal = -1e300;
                        int bestPrev = pLo;
                        for (int pr = pLo; pr <= pHi; ++pr) {
                            const double diff = double(r - pr);
                            const double val = dp[size_t(pr)] - wSmooth * diff * diff;
                            if (val > bestVal) bestVal = val, bestPrev = pr;
                        }
                        nextDp[size_t(r)] = bestVal + score[scBase + size_t(r)];
                        parent[pBase + size_t(r)] = bestPrev;
                    }
                    dp.swap(nextDp);
                }
                int cur = int(std::max_element(dp.begin(), dp.end()) - dp.begin());
                for (int step = 2 * nTheta - 1; step > nTheta; --step) {
                    cur = parent[size_t(step) * size_t(nR) + size_t(cur)];
                }
                const int s0 = cur;
                std::vector<uint8_t> seen(size_t(nR), 0);
                for (int i = std::max(0, s0 - 16); i <= std::min(nR - 1, s0 + 16); ++i) seen[size_t(i)] = 1;
                for (int i = 0; i < nR; i += 4) seen[size_t(i)] = 1;
                for (int i = 0; i < nR; ++i) if (seen[size_t(i)]) starts.push_back(i);
            }

            double bestTotal = -1e300;
            std::vector<int> path;
            for (int s : starts) {
                const double total = runPinned(s, path);
                if (total > bestTotal) {
                    bestTotal = total;
                    bestIdx = path;
                }
            }
        }
    }

    // 6. Convert polar contour to Cartesian pixel-center coordinates.
    res.contourX.resize(size_t(nTheta));
    res.contourY.resize(size_t(nTheta));
    double minX = double(W - 1), maxX = 0.0, minY = double(H - 1), maxY = 0.0;
    double sumRadPx = 0.0;
    for (int t = 0; t < nTheta; ++t) {
        const double rUm = double(kMin + bestIdx[size_t(t)]) * drUm;
        const double dx = (rUm / ux) * cosT[size_t(t)];
        const double dy = (rUm / uy) * sinT[size_t(t)];
        const double x = std::clamp(seedX + dx, 0.0, double(W - 1));
        const double y = std::clamp(seedY + dy, 0.0, double(H - 1));
        res.contourX[size_t(t)] = float(x);
        res.contourY[size_t(t)] = float(y);
        minX = std::min(minX, x);
        maxX = std::max(maxX, x);
        minY = std::min(minY, y);
        maxY = std::max(maxY, y);
        sumRadPx += std::hypot(x - seedX, y - seedY);
    }
    res.meanRadiusPx = sumRadPx / double(nTheta);

    // 7. Rasterize interior pixels (pixel centers inside closed polygon).
    const int x0 = std::clamp(int(std::floor(minX)), 0, W - 1);
    const int x1 = std::clamp(int(std::ceil(maxX)), 0, W - 1);
    const int y0 = std::clamp(int(std::floor(minY)), 0, H - 1);
    const int y1 = std::clamp(int(std::ceil(maxY)), 0, H - 1);
    for (int yy = y0; yy <= y1; ++yy) {
        for (int xx = x0; xx <= x1; ++xx) {
            if (pointInPolygon(double(xx), double(yy), res.contourX, res.contourY)) {
                res.xpix.push_back(xx);
                res.ypix.push_back(yy);
                res.lam.push_back(1.0f);
            }
        }
    }
    if (res.xpix.empty()) {
        res.xpix.push_back(std::clamp(int(std::round(seedX)), 0, W - 1));
        res.ypix.push_back(std::clamp(int(std::round(seedY)), 0, H - 1));
        res.lam.push_back(1.0f);
    }
    res.equivDiameterUm = 2.0 * std::sqrt(double(res.xpix.size()) * ux * uy / kPi);
    res.ok = true;
    return res;
}

InscribedCircle maxInscribedCircle(const std::vector<float>& contourX, const std::vector<float>& contourY, double ux, double uy) {
    InscribedCircle out;
    const size_t n = contourX.size();
    if (n < 3 || contourY.size() != n || !(ux > 0) || !(uy > 0) || !std::isfinite(ux) || !std::isfinite(uy)) return out;
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite(contourX[i]) || !std::isfinite(contourY[i])) return out;
    // The distance [um] from (x, y) [px] to the contour, negative outside it.
    const auto clearance = [&](double x, double y) {
        double best = std::numeric_limits<double>::infinity();
        for (size_t a = 0, b = n - 1; a < n; b = a++) {
            const double ax = (contourX[a] - x) * ux, ay = (contourY[a] - y) * uy;
            const double dx = (contourX[b] - x) * ux - ax, dy = (contourY[b] - y) * uy - ay;
            const double len2 = dx * dx + dy * dy;
            const double t = len2 > 0 ? std::clamp(-(ax * dx + ay * dy) / len2, 0.0, 1.0) : 0.0;
            best = std::min(best, std::hypot(ax + t * dx, ay + t * dy));
        }
        return pointInPolygon(x, y, contourX, contourY) ? best : -best;
    };
    // Branch and bound over the bounding box: inside a cell the clearance is at most its center's plus the half diagonal.
    struct Cell {
        double x, y, hx, hy, bound;  // center and half sides [px]
        bool operator<(const Cell& o) const { return bound < o.bound; }
    };
    const auto [x0, x1] = std::minmax_element(contourX.begin(), contourX.end());
    const auto [y0, y1] = std::minmax_element(contourY.begin(), contourY.end());
    const double tolerance = 1e-3 * std::max((*x1 - *x0) * ux, (*y1 - *y0) * uy);
    double best = 0;
    std::priority_queue<Cell> cells;
    const auto visit = [&](double x, double y, double hx, double hy) {
        const double c = clearance(x, y);
        if (c > best) best = c, out.x = x, out.y = y;
        const double bound = c + std::hypot(hx * ux, hy * uy);
        if (bound > best + tolerance) cells.push({x, y, hx, hy, bound});
    };
    visit(0.5 * (double(*x0) + *x1), 0.5 * (double(*y0) + *y1), 0.5 * (double(*x1) - *x0), 0.5 * (double(*y1) - *y0));
    while (!cells.empty() && cells.top().bound > best + tolerance) {
        const Cell c = cells.top();
        cells.pop();
        for (const double sx : {-0.5, 0.5})
            for (const double sy : {-0.5, 0.5}) visit(c.x + sx * c.hx, c.y + sy * c.hy, 0.5 * c.hx, 0.5 * c.hy);
    }
    out.diameterUm = 2 * best;
    return out;
}

}  // namespace s2p
