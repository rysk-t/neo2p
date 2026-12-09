// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
// Ported from suite2p 1.1 (https://github.com/MouseLand/suite2p), Copyright (C) 2023 Howard Hughes Medical Institute, Authored by Carsen Stringer and Marius Pachitariu; GPL-3.0: detection/detect.py, sparsedetect.py, stats.py, utils.py.
// Modified: translated to C++ for neo2p (2026).

#include "detect_prepared.h"
#include "finite_bits.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>

#include "motion_correct.h"
#include "per_thread.h"
#include "s2p_math.h"

namespace neo2p {

using neo2p::core::motion::ThreadPool;
using namespace s2p;

namespace {

// ------------------------------------------------------------------ sparsedetect.py's helpers

// downsample(mov, taper_edge): each frame's 2 x 2 means (an odd last row / column halved when taper_edge).
// Parallelized across frames with direct 2x2 fusion (no full-movie intermediate buffer).
std::vector<float> downsample(const std::vector<float>& mov, int n, int Ly, int Lx, bool taper, int& Ly2, int& Lx2,
                              ThreadPool* pool = nullptr, float scaleOut = 1.f) {
    Ly2 = (Ly + 1) / 2, Lx2 = (Lx + 1) / 2;
    std::vector<float> out(static_cast<size_t>(n) * Ly2 * Lx2);
    auto doFrame = [&](int t) {
        const float* a = &mov[size_t(t) * Ly * Lx];
        float* c = &out[size_t(t) * Ly2 * Lx2];
        const int halfY = Ly / 2, halfX = Lx / 2;
        for (int y = 0; y < halfY; ++y) {
            const float* r0 = a + size_t(2 * y) * Lx;
            const float* r1 = a + size_t(2 * y + 1) * Lx;
            float* dst = c + size_t(y) * Lx2;
            for (int x = 0; x < halfX; ++x) {
                const float b0 = (r0[2 * x] + r1[2 * x]) * 0.5f;
                const float b1 = (r0[2 * x + 1] + r1[2 * x + 1]) * 0.5f;
                dst[x] = ((b0 + b1) * 0.5f) * scaleOut;
            }
            if (Lx % 2) {
                const float bLast = (r0[Lx - 1] + r1[Lx - 1]) * 0.5f;
                dst[Lx2 - 1] = (taper ? bLast * 0.5f : bLast) * scaleOut;
            }
        }
        if (Ly % 2) {
            const float* rLast = a + size_t(Ly - 1) * Lx;
            float* dst = c + size_t(Ly2 - 1) * Lx2;
            for (int x = 0; x < halfX; ++x) {
                const float b0 = taper ? rLast[2 * x] * 0.5f : rLast[2 * x];
                const float b1 = taper ? rLast[2 * x + 1] * 0.5f : rLast[2 * x + 1];
                dst[x] = ((b0 + b1) * 0.5f) * scaleOut;
            }
            if (Lx % 2) {
                const float bLast = taper ? rLast[Lx - 1] * 0.5f : rLast[Lx - 1];
                dst[Lx2 - 1] = (taper ? bLast * 0.5f : bLast) * scaleOut;
            }
        }
    };
    if (pool && n > 1) pool->run(n, doFrame);
    else for (int t = 0; t < n; ++t) doFrame(t);
    return out;
}

// add_square: an ls x ls square around (yi, xi), y slow and x fast, inside the image, its weights 1 / norm.
void addSquare(int yi, int xi, int lx, int Ly, int Lx, std::vector<int>& yp, std::vector<int>& xp, std::vector<float>& lam) {
    const int lhf = (lx - 1) / 2;
    yp.clear(), xp.clear();
    for (int r = 0; r < lx; ++r)
        for (int c = 0; c < lx; ++c) {
            const int y = yi - lhf + r, x = xi - lhf + c;
            if (y >= 0 && y < Ly && x >= 0 && x < Lx) yp.push_back(y), xp.push_back(x);
        }
    const float nrm = std::sqrt(float(yp.size()));  // np.linalg.norm of ones (float32)
    lam.assign(yp.size(), 1.f / nrm);
}

// extendROI (niter 1): the pixels and their 4 neighbours, unique, sorted by (y, x), inside the image.
void extendRoi(std::vector<int>& yp, std::vector<int>& xp, int Ly, int Lx) {
    if (yp.empty()) return;
    int yMin = yp[0], yMax = yp[0], xMin = xp[0], xMax = xp[0];
    for (size_t i = 1; i < yp.size(); ++i) {
        if (yp[i] < yMin) yMin = yp[i];
        if (yp[i] > yMax) yMax = yp[i];
        if (xp[i] < xMin) xMin = xp[i];
        if (xp[i] > xMax) xMax = xp[i];
    }
    const int yLo = std::max(0, yMin - 1), yHi = std::min(Ly - 1, yMax + 1);
    const int xLo = std::max(0, xMin - 1), xHi = std::min(Lx - 1, xMax + 1);
    const size_t bh = size_t(yHi - yLo + 1), bw = size_t(xHi - xLo + 1);
    const size_t area = bh * bw;
    if (area <= std::max<size_t>(4096, yp.size() * 16)) {
        NEO2P_THREAD_LOCAL(std::vector<uint8_t>, grid);
        grid.assign(area, 0);
        for (size_t i = 0; i < yp.size(); ++i) {
            const int y = yp[i], x = xp[i];
            if (y >= 0 && y < Ly && x >= 0 && x < Lx) grid[size_t(y - yLo) * bw + size_t(x - xLo)] = 1;
            if (y >= 0 && y < Ly && x + 1 >= 0 && x + 1 < Lx) grid[size_t(y - yLo) * bw + size_t(x + 1 - xLo)] = 1;
            if (y >= 0 && y < Ly && x - 1 >= 0 && x - 1 < Lx) grid[size_t(y - yLo) * bw + size_t(x - 1 - xLo)] = 1;
            if (y - 1 >= 0 && y - 1 < Ly && x >= 0 && x < Lx) grid[size_t(y - 1 - yLo) * bw + size_t(x - xLo)] = 1;
            if (y + 1 >= 0 && y + 1 < Ly && x >= 0 && x < Lx) grid[size_t(y + 1 - yLo) * bw + size_t(x - xLo)] = 1;
        }
        yp.clear(), xp.clear();
        for (size_t ry = 0; ry < bh; ++ry) {
            const uint8_t* row = grid.data() + ry * bw;
            const int y = yLo + int(ry);
            for (size_t rx = 0; rx < bw; ++rx)
                if (row[rx]) yp.push_back(y), xp.push_back(xLo + int(rx));
        }
        return;
    }
    std::vector<std::pair<int, int>> v;
    v.reserve(yp.size() * 5);
    for (size_t i = 0; i < yp.size(); ++i) {
        const int y = yp[i], x = xp[i];
        const std::pair<int, int> c[5] = {{y, x}, {y, x + 1}, {y, x - 1}, {y - 1, x}, {y + 1, x}};
        for (const auto& q : c)
            if (q.first >= 0 && q.first < Ly && q.second >= 0 && q.second < Lx) v.push_back(q);
    }
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    yp.resize(v.size()), xp.resize(v.size());
    for (size_t i = 0; i < v.size(); ++i) yp[i] = v[i].first, xp[i] = v[i].second;
}

// get_connected (suite2p's sourcery; the "connected" setting): grown from the pixel of the largest lam
// through 4-neighbours with lam > 1e-10 until it grows no more; only those pixels kept, sorted by (y, x).
void keepConnected(RoiStat& s, int Ly, int Lx) {
    if (s.ypix.empty()) return;
    const auto by = std::minmax_element(s.ypix.begin(), s.ypix.end());
    const auto bx = std::minmax_element(s.xpix.begin(), s.xpix.end());
    const int top = *by.first, left = *bx.first, width = *bx.second - left + 1;
    const size_t area = size_t(*by.second - top + 1) * width;
    if (area <= std::max<size_t>(4096, s.ypix.size() * 16)) {
        std::vector<float> weights(area);
        std::vector<uint8_t> visited(area);
        auto offset = [&](size_t i) { return size_t(s.ypix[i] - top) * width + s.xpix[i] - left; };
        for (size_t i = 0; i < s.lam.size(); ++i) weights[offset(i)] = s.lam[i];
        const size_t best = size_t(std::max_element(s.lam.begin(), s.lam.end()) - s.lam.begin());
        const size_t seed = offset(best);
        if (weights[seed] > 1e-10f) {
            std::vector<size_t> queue{seed};
            visited[seed] = 1;
            auto push = [&](size_t q) {
                if (!visited[q] && weights[q] > 1e-10f) {
                    visited[q] = 1;
                    queue.push_back(q);
                }
            };
            for (size_t i = 0; i < queue.size(); ++i) {
                const size_t q = queue[i];
                if (q >= size_t(width)) push(q - width);
                if (q + width < area) push(q + width);
                if (q % width) push(q - 1);
                if (q % width + 1 < size_t(width)) push(q + 1);
            }
            s.ypix.clear(), s.xpix.clear(), s.lam.clear();
            for (size_t q = 0; q < area; ++q)
                if (visited[q]) {
                    s.ypix.push_back(top + int(q / width));
                    s.xpix.push_back(left + int(q % width));
                    s.lam.push_back(weights[q]);
                }
            return;
        }
    }
    std::map<std::pair<int, int>, float> mask;
    for (size_t i = 0; i < s.ypix.size(); ++i) mask[{s.ypix[i], s.xpix[i]}] = s.lam[i];
    const size_t i0 = size_t(std::max_element(s.lam.begin(), s.lam.end()) - s.lam.begin());
    std::vector<int> yp = {s.ypix[i0]}, xp = {s.xpix[i0]};
    for (size_t nsel = 1;;) {
        extendRoi(yp, xp, Ly, Lx);
        size_t k = 0;
        for (size_t i = 0; i < yp.size(); ++i) {
            const auto it = mask.find({yp[i], xp[i]});
            if (it != mask.end() && it->second > 1e-10f) yp[k] = yp[i], xp[k] = xp[i], ++k;
        }
        yp.resize(k), xp.resize(k);
        if (k <= nsel) break;
        nsel = k;
    }
    s.lam.resize(yp.size());
    for (size_t i = 0; i < yp.size(); ++i) s.lam[i] = mask[{yp[i], xp[i]}];
    s.ypix = std::move(yp), s.xpix = std::move(xp);
}

// extend_mask: the pixels and their 8 neighbours, unique, sorted by (y, x), each getting lam / 3 from every pixel
// it neighbours (added in numpy's order), inside the image. f32: lam is float32 (lam / 3 in float32).
void extendMask(std::vector<int>& yp, std::vector<int>& xp, std::vector<double>& lam, int Ly, int Lx, bool f32) {
    const size_t nel = yp.size();
    if (nel == 0) return;
    for (double& weight : lam) weight = f32 ? double(float(weight) / 3.f) : weight / 3;
    static const int dy[9] = {0, 0, 0, -1, -1, -1, 1, 1, 1}, dx[9] = {0, 1, -1, 0, 1, -1, 0, 1, -1};
    int yMin = yp[0], yMax = yp[0], xMin = xp[0], xMax = xp[0];
    for (size_t i = 1; i < nel; ++i) {
        if (yp[i] < yMin) yMin = yp[i];
        if (yp[i] > yMax) yMax = yp[i];
        if (xp[i] < xMin) xMin = xp[i];
        if (xp[i] > xMax) xMax = xp[i];
    }
    const int yLo = std::max(0, yMin - 1), yHi = std::min(Ly - 1, yMax + 1);
    const int xLo = std::max(0, xMin - 1), xHi = std::min(Lx - 1, xMax + 1);
    if (yLo <= yHi && xLo <= xHi) {
        const size_t bh = size_t(yHi - yLo + 1), bw = size_t(xHi - xLo + 1);
        const size_t area = bh * bw;
        if (area <= std::max<size_t>(4096, nel * 16)) {
            NEO2P_THREAD_LOCAL(std::vector<double>, acc);
            NEO2P_THREAD_LOCAL(std::vector<uint8_t>, hit);
            acc.assign(area, 0.0);
            hit.assign(area, 0);
            for (int k = 0; k < 9; ++k) {
                const int ddy = dy[k], ddx = dx[k];
                for (size_t i = 0; i < nel; ++i) {
                    const int yy = yp[i] + ddy, xx = xp[i] + ddx;
                    if (yy >= 0 && yy < Ly && xx >= 0 && xx < Lx) {
                        const size_t idx = size_t(yy - yLo) * bw + size_t(xx - xLo);
                        hit[idx] = 1;
                        acc[idx] += lam[i];
                    }
                }
            }
            yp.clear(), xp.clear();
            std::vector<double> l2;
            l2.reserve(nel * 2);
            for (size_t ry = 0; ry < bh; ++ry) {
                const uint8_t* hr = hit.data() + ry * bw;
                const double* ar = acc.data() + ry * bw;
                const int y = yLo + int(ry);
                for (size_t rx = 0; rx < bw; ++rx)
                    if (hr[rx]) yp.push_back(y), xp.push_back(xLo + int(rx)), l2.push_back(ar[rx]);
            }
            lam = std::move(l2);
            return;
        }
    }
    std::vector<std::pair<int, int>> all(nel * 9);
    for (int k = 0; k < 9; ++k)
        for (size_t i = 0; i < nel; ++i) all[size_t(k) * nel + i] = {yp[i] + dy[k], xp[i] + dx[k]};
    std::vector<std::pair<int, int>> u = all;
    std::sort(u.begin(), u.end());
    u.erase(std::unique(u.begin(), u.end()), u.end());
    std::vector<double> L(u.size(), 0.0);
    for (size_t j = 0; j < all.size(); ++j) {
        const size_t k = size_t(std::lower_bound(u.begin(), u.end(), all[j]) - u.begin());
        L[k] += lam[j % nel];
    }
    yp.clear(), xp.clear();
    std::vector<double> l2;
    for (size_t k = 0; k < u.size(); ++k)
        if (u[k].first >= 0 && u[k].first < Ly && u[k].second >= 0 && u[k].second < Lx)
            yp.push_back(u[k].first), xp.push_back(u[k].second), l2.push_back(L[k]);
    lam = std::move(l2);
}

// mov[:, idx] (nb x n, row-major) into caller-provided buffer
void gatherInto(const std::vector<float>& mov, int nb, size_t stride, const std::vector<size_t>& idx, std::vector<float>& m) {
    const size_t n = idx.size();
    m.resize(static_cast<size_t>(nb) * n);
    const size_t* id = idx.data();
    for (int t = 0; t < nb; ++t) {
        const float* src = mov.data() + size_t(t) * stride;
        float* dst = m.data() + size_t(t) * n;
        for (size_t i = 0; i < n; ++i) dst[i] = src[id[i]];
    }
}

// Direct mov[:, idx] @ v without allocating an intermediate (nb x n) gather matrix; 4-row unrolled, bit-exact.
void matvecGather(const std::vector<float>& mov, int nb, size_t stride, const std::vector<size_t>& idx, const std::vector<float>& v,
                  std::vector<float>& o) {
    const size_t n = idx.size();
    o.resize(static_cast<size_t>(nb));
    const size_t* id = idx.data();
    const float* vp = v.data();
    int t = 0;
    for (; t + 4 <= nb; t += 4) {
        const float* r0 = mov.data() + size_t(t) * stride;
        const float* r1 = r0 + stride;
        const float* r2 = r1 + stride;
        const float* r3 = r2 + stride;
        double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (size_t i = 0; i < n; ++i) {
            const size_t k = id[i];
            const double w = double(vp[i]);
            s0 += double(r0[k]) * w;
            s1 += double(r1[k]) * w;
            s2 += double(r2[k]) * w;
            s3 += double(r3[k]) * w;
        }
        o[size_t(t)] = float(s0);
        o[size_t(t + 1)] = float(s1);
        o[size_t(t + 2)] = float(s2);
        o[size_t(t + 3)] = float(s3);
    }
    for (; t < nb; ++t) {
        const float* r = mov.data() + size_t(t) * stride;
        double s = 0;
        for (size_t i = 0; i < n; ++i) s += double(r[id[i]]) * double(vp[i]);
        o[size_t(t)] = float(s);
    }
}

// m (nr x n) @ v, summed in double (4-row unrolled, exact left-to-right order per row)
void matvecInto(const std::vector<float>& m, int nr, const std::vector<float>& v, std::vector<float>& o) {
    const size_t n = v.size();
    o.resize(static_cast<size_t>(nr));
    const float* vp = v.data();
    int t = 0;
    for (; t + 4 <= nr; t += 4) {
        const float* r0 = m.data() + size_t(t) * n;
        const float* r1 = r0 + n;
        const float* r2 = r1 + n;
        const float* r3 = r2 + n;
        double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (size_t i = 0; i < n; ++i) {
            const double w = double(vp[i]);
            s0 += double(r0[i]) * w;
            s1 += double(r1[i]) * w;
            s2 += double(r2[i]) * w;
            s3 += double(r3[i]) * w;
        }
        o[size_t(t)] = float(s0);
        o[size_t(t + 1)] = float(s1);
        o[size_t(t + 2)] = float(s2);
        o[size_t(t + 3)] = float(s3);
    }
    for (; t < nr; ++t) {
        const float* r = m.data() + size_t(t) * n;
        double s = 0;
        for (size_t i = 0; i < n; ++i) s += double(r[i]) * double(vp[i]);
        o[size_t(t)] = float(s);
    }
}

struct PixelRun { size_t first, length, offset; };

void pixelRuns(const std::vector<size_t>& offsets, std::vector<PixelRun>& runs) {
    runs.clear();
    for (size_t i = 0; i < offsets.size();) {
        size_t end = i + 1;
        while (end < offsets.size() && offsets[end] == offsets[end - 1] + 1) ++end;
        runs.push_back({i, end - i, offsets[i]});
        i = end;
    }
}

// iter_extend
void iterExtend(std::vector<int>& yp, std::vector<int>& xp, std::vector<float>& lam, const std::vector<float>& mov, int nb, int Lyc,
                int Lxc, const std::vector<int>& active) {
    (void)nb;
    const size_t stride = size_t(Lyc) * size_t(Lxc);
    NEO2P_THREAD_LOCAL(std::vector<size_t>, off);
    NEO2P_THREAD_LOCAL(std::vector<float>, l);
    std::vector<int> y2, x2, y3, x3;
    std::vector<float> l3;
    std::vector<PixelRun> runs;
    size_t npix = 0;
    while (npix < 10000) {
        npix = yp.size();
        y2 = yp, x2 = xp;
        extendRoi(y2, x2, Lyc, Lxc);
        // lam = mov[active][:, pixels].mean(axis=0): rows added in turn (float32)
        const size_t n2 = y2.size();
        off.resize(n2);
        for (size_t i = 0; i < n2; ++i) off[i] = size_t(y2[i]) * size_t(Lxc) + size_t(x2[i]);
        l.assign(n2, 0.f);
        float* lp = l.data();
        pixelRuns(off, runs);
        for (int t : active) {
            const float* row = mov.data() + size_t(t) * stride;
            for (const auto& run : runs)
                for (size_t j = 0; j < run.length; ++j) lp[run.first + j] += row[run.offset + j];
        }
        const float invN = float(active.size());
        for (size_t i = 0; i < n2; ++i) lp[i] = lp[i] / invN;
        yp = y2, xp = x2, lam = l;
        if (active.empty()) break;  // numpy: the mean of nothing is NaN, nothing passes, the loop stops
        const float mx = *std::max_element(l.begin(), l.end());
        const float th = std::max(0.f, mx / 5.f);
        y3.clear(), x3.clear(), l3.clear();
        y3.reserve(n2), x3.reserve(n2), l3.reserve(n2);
        for (size_t i = 0; i < n2; ++i)
            if (l[i] > th) y3.push_back(y2[i]), x3.push_back(x2[i]), l3.push_back(l[i]);
        if (y3.empty()) break;
        yp.swap(y3), xp.swap(x3), lam.swap(l3);
        if (long(yp.size()) - long(npix) <= 0) break;
        npix = yp.size();
    }
    const float nrm = std::sqrt(sumSquares(lam));
    for (float& v : lam) v = v / nrm;
}

// two_comps: whether the ROI is two cells (the variance explained by two halves over one); the better half.
float twoComps(const std::vector<float>& mpix0, int nb, const std::vector<float>& lam, float Th2, std::vector<float>& muOut,
               std::vector<float>& xprojOut, std::vector<uint8_t>& goodOut) {
    const size_t n = lam.size();
    NEO2P_THREAD_LOCAL(std::vector<float>, mpix);
    NEO2P_THREAD_LOCAL(std::vector<float>, xproj);
    NEO2P_THREAD_LOCAL(std::vector<float>, row);
    NEO2P_THREAD_LOCAL(std::vector<float>, p);
    NEO2P_THREAD_LOCAL(std::vector<float>, m);
    NEO2P_THREAD_LOCAL(std::vector<uint8_t>, gf0);
    mpix = mpix0;
    matvecInto(mpix, nb, lam, xproj);
    gf0.resize(static_cast<size_t>(nb));
    for (int t = 0; t < nb; ++t) {
        gf0[size_t(t)] = xproj[size_t(t)] > Th2;
        if (gf0[size_t(t)]) {
            float* dst = mpix.data() + size_t(t) * n;
            const float xt = xproj[size_t(t)];
            for (size_t i = 0; i < n; ++i) dst[i] -= xt * lam[i];
        }
    }
    const float ss0 = sumSquares(mpix0);
    const float vexp0 = ss0 - sumSquares(mpix);
    int kmax = 0;
    float best = -std::numeric_limits<float>::infinity();
    row.resize(n);
    for (int t = 0; t < nb; ++t) {
        const float* src = mpix.data() + size_t(t) * n;
        for (size_t i = 0; i < n; ++i) {
            const float v = src[i];
            row[i] = v * float(v > 0);
        }
        const float s = pairwiseSum(row.data(), n);
        if (s > best) best = s, kmax = t;
    }
    std::vector<float> mu[2] = {std::vector<float>(n), std::vector<float>(n)};
    {
        const float* km = mpix.data() + size_t(kmax) * n;
        for (size_t i = 0; i < n; ++i) {
            const float v = km[i];
            mu[0][i] = lam[i] * float(v < 0), mu[1][i] = lam[i] * float(v > 0);
        }
    }
    mpix = mpix0;
    std::vector<uint8_t> good[2];
    std::vector<float> xp[2];  // xproj[k]: the projections on the good frames, in frame order
    for (int k = 0; k < 2; ++k) {
        const float nrm = std::sqrt(sumSquares(mu[k])) + 1e-6f;
        for (float& v : mu[k]) v /= nrm;
        matvecInto(mpix, nb, mu[k], p);
        for (int t = 0; t < nb; ++t)
            if (gf0[size_t(t)]) {
                float* dst = mpix.data() + size_t(t) * n;
                const float pt = p[size_t(t)];
                for (size_t i = 0; i < n; ++i) dst[i] -= pt * mu[k][i];
            }
        good[k] = gf0;
        xp[k].reserve(size_t(nb));
        for (int t = 0; t < nb; ++t)
            if (gf0[size_t(t)]) xp[k].push_back(p[size_t(t)]);
    }
    bool flag[2] = {false, false};
    double V[2] = {0, 0};
    for (int it = 0; it < 3; ++it)
        for (int k = 0; k < 2; ++k) {
            if (flag[k]) continue;
            {
                size_t j = 0;
                for (int t = 0; t < nb; ++t)
                    if (good[k][size_t(t)]) {
                        float* dst = mpix.data() + size_t(t) * n;
                        const float xj = xp[k][j++];
                        for (size_t i = 0; i < n; ++i) dst[i] += xj * mu[k][i];
                    }
            }
            matvecInto(mpix, nb, mu[k], p);
            int ng = 0;
            for (int t = 0; t < nb; ++t) good[k][size_t(t)] = p[size_t(t)] > Th2, ng += good[k][size_t(t)];
            V[k] = sumSquares(p);
            if (!ng) {
                flag[k] = true, V[k] = -1;
                continue;
            }
            xp[k].clear();
            for (int t = 0; t < nb; ++t)
                if (good[k][size_t(t)]) xp[k].push_back(p[size_t(t)]);
            // mu = mean over the good frames of mpix * xproj (rows added in turn), negatives to 0, normalised
            m.assign(n, 0.f);
            {
                size_t j = 0;
                for (int t = 0; t < nb; ++t)
                    if (good[k][size_t(t)]) {
                        const float* src = mpix.data() + size_t(t) * n;
                        const float xj = xp[k][j++];
                        for (size_t i = 0; i < n; ++i) m[i] += src[i] * xj;
                    }
            }
            for (float& v : m) v = std::max(0.f, v / float(ng));  // (mu[mu < 0] = 0)
            const float nrm = 1e-6f + std::sqrt(sumSquares(m));
            for (float& v : m) v /= nrm;
            mu[k] = m;
            size_t j = 0;
            for (int t = 0; t < nb; ++t)
                if (good[k][size_t(t)]) {
                    float* dst = mpix.data() + size_t(t) * n;
                    const float xj = xp[k][j++];
                    for (size_t i = 0; i < n; ++i) dst[i] -= xj * mu[k][i];
                }
        }
    const int k = V[1] > V[0] ? 1 : 0;
    const float vexp = ss0 - sumSquares(mpix);
    muOut = std::move(mu[k]), xprojOut = std::move(xp[k]), goodOut = std::move(good[k]);
    return vexp / vexp0;
}

}  // namespace

// ------------------------------------------------------------------ roi_stats (stats.py)

void roiStats(std::vector<RoiStat>& stat, int Ly, int Lx, const DetectOptions& o, int failRadiusRowForTest) {
    const double d0[2] = {o.diameter[0], o.diameter[1]};
    struct Disk { double y = 0, x = 0; std::vector<double> radii; };
    NEO2P_THREAD_LOCAL(Disk, saved);
    if (saved.radii.empty() || saved.y != d0[0] || saved.x != d0[1]) {
        Disk next{d0[0], d0[1], {}};
        auto& disk = next.radii;
        int row = 0;
        for (double a = -d0[0] * 3; a <= d0[0] * 3 + 1e-9; a += 1) {
            if (row++ == failRadiusRowForTest) throw std::bad_alloc();
            for (double b = -d0[1] * 3; b <= d0[1] * 3 + 1e-9; b += 1) disk.push_back(std::sqrt((a / d0[0]) * (a / d0[0]) + (b / d0[1]) * (b / d0[1])));
        }
        std::sort(disk.begin(), disk.end());
        saved = std::move(next);
    }
    const auto& disk = saved.radii;
    for (RoiStat& s : stat) {
        s.npix = int(s.ypix.size());
        std::vector<int> yp = s.ypix, xp = s.xpix;
        std::vector<float> lam = s.lam;
        s.somaCrop.assign(yp.size(), 1);
        if (o.somaCrop && yp.size() > 10) {  // soma_crop
            std::vector<double> dists(yp.size());
            double dmax = 0;
            for (size_t i = 0; i < yp.size(); ++i) {
                const double a = yp[i] - s.med[0], b = xp[i] - s.med[1];
                dists[i] = std::sqrt(a * a + b * b), dmax = std::max(dmax, dists[i]);
            }
            std::vector<double> radii;
            for (double r = 0; r < dmax; r += 1) radii.push_back(r);
            std::vector<double> area(radii.size());
            std::vector<float> sel;
            for (size_t k = 0; k < radii.size(); ++k) {
                sel.clear();
                for (size_t i = 0; i < yp.size(); ++i)
                    if (dists[i] < radii[k]) sel.push_back(lam[i]);
                area[k] = pairwiseSum(sel.data(), sel.size());
            }
            double radius = radii.back();
            if (radii.size() > 1) {
                std::vector<double> darea(radii.size() - 1);
                for (size_t k = 0; k + 1 < radii.size(); ++k) darea[k] = area[k + 1] - area[k];
                const double th = *std::max_element(darea.begin(), darea.end()) / 3;
                for (size_t ida = 0; ida < darea.size(); ++ida)
                    if (darea[ida] > th) {
                        for (size_t k = ida; k < darea.size(); ++k)
                            if (darea[k] < th) {
                                radius = radii[k];
                                break;
                            }
                        break;
                    }
            }
            size_t kept = 0;
            for (size_t i = 0; i < yp.size(); ++i) s.somaCrop[i] = dists[i] < radius, kept += s.somaCrop[i];
            if (!kept) std::fill(s.somaCrop.begin(), s.somaCrop.end(), uint8_t(1));
        }
        {
            std::vector<int> y2, x2;
            std::vector<float> l2;
            for (size_t i = 0; i < yp.size(); ++i)
                if (s.somaCrop[i]) y2.push_back(yp[i]), x2.push_back(xp[i]), l2.push_back(lam[i]);
            yp = y2, xp = x2, lam = l2;
        }
        s.npixSoma = int(yp.size());
        const double my = median(yp), mx = median(xp);
        std::vector<double> dists(yp.size());
        for (size_t i = 0; i < yp.size(); ++i) {
            const double a = (yp[i] - my) / d0[0], b = (xp[i] - mx) / d0[1];
            dists[i] = std::sqrt(a * a + b * b);
        }
        s.mrs = meanPairwise(dists);
        const size_t count = std::min(disk.size(), yp.size());
        s.mrs0 = count ? pairwiseSum(disk.data(), count) / double(count) : std::nan("");
        s.compact = std::max(1.0, s.mrs / (1e-10 + s.mrs0));
        // fitMVGaus (thres 2) on the cropped pixels
        {
            std::vector<double> y, x;
            std::vector<float> l;
            for (size_t i = 0; i < yp.size(); ++i)
                if (lam[i] > 0) y.push_back(yp[i] / d0[0]), x.push_back(xp[i] / d0[1]), l.push_back(lam[i]);
            const float ls = pairwiseSum(l.data(), l.size());
            for (float& v : l) v /= ls;
            std::vector<double> wy(y.size()), wx(x.size());
            for (size_t i = 0; i < y.size(); ++i) wy[i] = double(l[i]) * y[i], wx[i] = double(l[i]) * x[i];
            const double muy = pairwiseSum(wy.data(), wy.size()), mux = pairwiseSum(wx.data(), wx.size());
            double cyy = 0, cxx = 0, cxy = 0;
            for (size_t i = 0; i < y.size(); ++i) {
                const double sq = double(std::sqrt(l[i]));
                const double a = (y[i] - muy) * sq, b = (x[i] - mux) * sq;
                cyy += a * a, cxx += b * b, cxy += a * b;
            }
            const double tr = cyy + cxx, det = cyy * cxx - cxy * cxy, disc = std::sqrt(std::max(0.0, tr * tr / 4 - det));
            const double e0 = tr / 2 + disc, e1 = tr / 2 - disc;
            const double r0 = 2 * std::sqrt(std::max(0.0, e0)), r1 = 2 * std::sqrt(std::max(0.0, e1));
            s.radius = r0 * (d0[0] + d0[1]) / 2;
            s.aspectRatio = 2 * r0 / (.01 + r0 + r1);
        }
    }
    if (stat.empty()) return;
    // the sizes against the median of the first 100
    const size_t count = std::min<size_t>(100, stat.size());
    std::vector<float> ns(count), n0(count);
    for (size_t i = 0; i < count; ++i) {
        ns[i] = float(stat[i].npixSoma);
        n0[i] = float(stat[i].npix);
    }
    const float m1 = medianF(std::move(ns)), m2 = medianF(std::move(n0));
    std::vector<RoiStat> kept;
    for (size_t k = 0; k < stat.size(); ++k) {
        const float a = float(stat[k].npixSoma) / (m1 + 1e-10f), b = float(stat[k].npix) / (m2 + 1e-10f);
        if (o.npixNormMin <= a && a <= o.npixNormMax) {
            stat[k].npixNorm = a, stat[k].npixNormNoCrop = b;
            kept.push_back(std::move(stat[k]));
        }
    }
    stat = std::move(kept);
    if (o.maxOverlap < 1.0) {
        std::vector<int> ov(static_cast<size_t>(Ly) * Lx, 0);
        for (const RoiStat& s : stat)
            for (size_t i = 0; i < s.ypix.size(); ++i) ++ov[size_t(s.ypix[i]) * Lx + s.xpix[i]];
        std::vector<uint8_t> keep(stat.size(), 0);
        for (size_t r = stat.size(); r-- > 0;) {
            const RoiStat& s = stat[r];
            size_t n = 0;
            for (size_t i = 0; i < s.ypix.size(); ++i) n += ov[size_t(s.ypix[i]) * Lx + s.xpix[i]] > 1;
            keep[r] = double(n) / double(s.ypix.size()) <= o.maxOverlap;
            if (!keep[r])
                for (size_t i = 0; i < s.ypix.size(); ++i) --ov[size_t(s.ypix[i]) * Lx + s.xpix[i]];
        }
        std::vector<RoiStat> k2;
        for (size_t r = 0; r < stat.size(); ++r)
            if (keep[r]) k2.push_back(std::move(stat[r]));
        stat = std::move(k2);
        for (RoiStat& s : stat) {
            s.overlap.resize(s.ypix.size());
            for (size_t i = 0; i < s.ypix.size(); ++i) s.overlap[i] = ov[size_t(s.ypix[i]) * Lx + s.xpix[i]] > 1;
        }
    } else {
        for (RoiStat& s : stat) s.overlap.assign(s.ypix.size(), 0);
    }
}

// ------------------------------------------------------------------ detection_wrapper + sparsery

// suite2p's temporal high-pass for highpass_time below 10 (detection/utils.py hp_gaussian_filter; for
// one-photon recordings): each pixel's bins less themselves smoothed by scipy's gaussian_filter1d (sigma = w bins, the
// kernel to 4 sigma + 0.5, mode reflect: d c b a | a b c d | d c b a), its sums in double, the result a float as
// suite2p's float32. Pixels [p0, p1) of the time-major movie.
static void gaussianHighpass(float* mov, int nb, size_t px, size_t p0, size_t p1, int w) {
    const double sigma = w;
    const int radius = int(4.0 * sigma + 0.5);
    std::vector<double> k(size_t(2 * radius + 1));
    double sum = 0;
    for (int x = -radius; x <= radius; ++x) sum += k[size_t(x + radius)] = std::exp(-0.5 / (sigma * sigma) * double(x) * x);
    for (double& v : k) v /= sum;
    const auto reflect = [nb](int i) {
        const int period = 2 * nb;
        int j = i % period;
        if (j < 0) j += period;
        return j < nb ? j : period - 1 - j;
    };
    constexpr size_t kBlock = 64;  // pixels at a time: their bins gathered, smoothed along time, written back
    std::vector<float> series(size_t(nb) * kBlock);
    std::vector<double> smooth(kBlock);
    for (size_t b0 = p0; b0 < p1; b0 += kBlock) {
        const size_t n = std::min(kBlock, p1 - b0);
        for (int t = 0; t < nb; ++t) std::copy_n(mov + size_t(t) * px + b0, n, series.data() + size_t(t) * kBlock);
        for (int t = 0; t < nb; ++t) {
            std::fill(smooth.begin(), smooth.begin() + long(n), 0.0);
            for (int x = -radius; x <= radius; ++x) {
                const double kx = k[size_t(x + radius)];
                const float* s = series.data() + size_t(reflect(t + x)) * kBlock;
                for (size_t i = 0; i < n; ++i) smooth[i] += kx * s[i];
            }
            float* dst = mov + size_t(t) * px + b0;
            for (size_t i = 0; i < n; ++i) dst[i] -= float(smooth[i]);
        }
    }
}

static bool highpassNoise(std::vector<float>& mov, int nb, int Lyc, int Lxc, const DetectOptions& o,
                          ThreadPool& pool, std::vector<float>& sd, std::string& err,
                          std::vector<float>* meanImg, std::vector<float>* maxProj) {
    const size_t px = size_t(Lyc) * Lxc;
    if (nb < 2 || Lyc<1 || Lxc<1 || mov.size() != size_t(nb) * px) return err = "detection: the binned movie is too short or not the size given", false;
    {  // (2026-12-10: looked through on the pool's threads; one thread took 0.24 s for a movie of 3 GB)
        std::atomic<bool> bad{false};
        const int parts = int(std::clamp<size_t>(mov.size() >> 16, 1, size_t(pool.size()) * 4));
        const size_t part = (mov.size() + size_t(parts) - 1) / size_t(parts);
        pool.run(parts, [&](int i) {
            const size_t a = std::min(mov.size(), size_t(i) * part), b = std::min(mov.size(), a + part);
            if (!bad.load(std::memory_order_relaxed) &&
                std::any_of(mov.begin() + a, mov.begin() + b, [](float v) { return !core::finiteBits(v); }))
                bad.store(true, std::memory_order_relaxed);
        });
        if (bad) return err = "detection: non-finite binned movie", false;
    }
    // meanImg, the temporal high-pass (each run of highpass_time bins less its mean; below 10 bins the Gaussian
    // above), max_proj, sdmov:
    // parallelized over pixel strips while preserving exact frame summation order per pixel.
    const int strips = std::min<int>(pool.size() * 4, std::max(1, int(px / 4096)));
    const size_t stripLen = (px + size_t(strips) - 1) / size_t(strips);
    const int w = o.highpassTime;
    if (w < 1) return err = "detection: highpass_time must be at least 1", false;
    if (meanImg) meanImg->assign(px, 0.f);
    if (maxProj) maxProj->assign(px, -std::numeric_limits<float>::infinity());
    sd.assign(px, 0.f);
    pool.run(strips, [&](int s) {
        const size_t p0 = std::min(px, size_t(s) * stripLen), p1 = std::min(px, p0 + stripLen);
        const size_t len = p1 - p0;
        if (len == 0) return;
        if (meanImg) {
            float* mImg = meanImg->data() + p0;
            for (int t = 0; t < nb; ++t) {
                const float* src = mov.data() + size_t(t) * px + p0;
                for (size_t i = 0; i < len; ++i) mImg[i] += src[i];
            }
            for (size_t i = 0; i < len; ++i) mImg[i] /= float(nb);
        }
        std::vector<float> m(len);
        if (w < 10) gaussianHighpass(mov.data(), nb, px, p0, p1, w);  // (as suite2p: the Gaussian below 10 bins)
        else for (int i0 = 0; i0 < nb; i0 += w) {
            const int n = std::min(w, nb - i0);
            std::fill(m.begin(), m.end(), 0.f);
            for (int t = i0; t < i0 + n; ++t) {
                const float* src = mov.data() + size_t(t) * px + p0;
                for (size_t i = 0; i < len; ++i) m[i] += src[i];
            }
            for (float& v : m) v /= float(n);
            for (int t = i0; t < i0 + n; ++t) {
                float* dst = mov.data() + size_t(t) * px + p0;
                for (size_t i = 0; i < len; ++i) dst[i] -= m[i];
            }
        }
        if (maxProj) {
            float* mxP = maxProj->data() + p0;
            for (int t = 0; t < nb; ++t) {
                const float* src = mov.data() + size_t(t) * px + p0;
                for (size_t i = 0; i < len; ++i) mxP[i] = std::max(mxP[i], src[i]);
            }
        }
        float* sdP = sd.data() + p0;
        std::vector<float> acc(len);
        for (int b0 = 0; b0 < nb; b0 += 1000) {
            const int b1 = std::min(nb, b0 + 1000);
            std::fill(acc.begin(), acc.end(), 0.f);
            for (int t = b0; t + 1 < b1; ++t) {
                const float* a0 = mov.data() + size_t(t) * px + p0;
                const float* a1 = mov.data() + size_t(t + 1) * px + p0;
                for (size_t i = 0; i < len; ++i) {
                    const float d = a1[i] - a0[i];
                    acc[i] += d * d;
                }
            }
            for (size_t i = 0; i < len; ++i) sdP[i] += acc[i];
        }
        for (size_t i = 0; i < len; ++i) sdP[i] = std::max(1e-10f, std::sqrt(sdP[i] / float(nb)));
    });
    return true;
}

bool detectionNoiseMap(std::vector<float>& mov, int nb, int Lyc, int Lxc, const DetectOptions& o,
                       std::vector<float>& sd, std::string& err) {
    ThreadPool pool(o.threads);
    return highpassNoise(mov, nb, Lyc, Lxc, o, pool, sd, err, nullptr, nullptr);
}

BinnedDetectionNoise::BinnedDetectionNoise(int nb, size_t pixels, int highpassTime)
    : nb_(nb), highpass_(highpassTime), pixels_(pixels), square_(pixels, 0.) {
    if (highpass_ >= 10) {
        previous_.resize(pixels), first_.resize(pixels), blockSum_.resize(pixels), lastCentered_.resize(pixels);
        return;
    }
    if (highpass_ < 1) return;
    const double sigma = highpass_;  // as gaussianHighpass
    radius_ = int(4.0 * sigma + 0.5);
    kernel_.resize(size_t(2 * radius_ + 1));
    double sum = 0;
    for (int x = -radius_; x <= radius_; ++x) sum += kernel_[size_t(x + radius_)] = std::exp(-0.5 / (sigma * sigma) * double(x) * x);
    for (double& v : kernel_) v /= sum;
    ring_.resize(size_t(2 * radius_ + 1) * pixels);
    previous_.resize(pixels);
    smooth_.resize(pixels);
}

// The Gaussian: bin t high-passed as soon as bins up to t + radius (or the last) are in the ring of the last 2 radius + 1
// bins (reflect at both ends stays inside it), then its difference from bin t - 1's, the 1000-bin chunks as sparsery.
void BinnedDetectionNoise::emitGaussian(int t) {
    const int R = 2 * radius_ + 1;
    const auto reflect = [this](int i) {
        const int period = 2 * nb_;
        int j = i % period;
        if (j < 0) j += period;
        return j < nb_ ? j : period - 1 - j;
    };
    std::fill(smooth_.begin(), smooth_.end(), 0.0);
    for (int x = -radius_; x <= radius_; ++x) {
        const double kx = kernel_[size_t(x + radius_)];
        const float* s = ring_.data() + size_t(reflect(t + x) % R) * pixels_;
        for (size_t p = 0; p < pixels_; ++p) smooth_[p] += kx * s[p];
    }
    const float* bin = ring_.data() + size_t(t % R) * pixels_;
    for (size_t p = 0; p < pixels_; ++p) {
        const float hp = bin[p] - float(smooth_[p]);
        if (t % 1000) {
            const double d = double(hp) - previous_[p];
            square_[p] += d * d;
        }
        previous_[p] = hp;
    }
}

bool BinnedDetectionNoise::add(const float* bin) {
    if (!bin || highpass_ < 1 || count_ >= nb_ || !pixels_) return false;
    if (highpass_ < 10) {
        std::copy_n(bin, pixels_, ring_.data() + size_t(count_ % (2 * radius_ + 1)) * pixels_);
        ++count_;
        while (emitted_ < nb_ && count_ - 1 >= std::min(nb_ - 1, emitted_ + radius_)) emitGaussian(emitted_++);
        return true;
    }
    const int i = count_, blockStart = i / highpass_ * highpass_;
    if (i == blockStart) {
        std::copy_n(bin, pixels_, first_.data());
        std::copy_n(bin, pixels_, blockSum_.data());
    } else {
        for (size_t p = 0; p < pixels_; ++p) {
            blockSum_[p] += bin[p];
            if (i % 1000) {
                const double d = double(bin[p]) - previous_[p];
                square_[p] += d*d;
            }
        }
    }
    if (++count_ == nb_ || count_ % highpass_ == 0) {
        const float n = float(count_ - blockStart);
        for (size_t p = 0; p < pixels_; ++p) {
            const float m = blockSum_[p] / n;
            if (blockStart && blockStart % 1000) {
                const double d = double(first_[p] - m) - lastCentered_[p];
                square_[p] += d*d;
            }
            lastCentered_[p] = bin[p] - m;
        }
    }
    std::copy_n(bin, pixels_, previous_.data());
    return true;
}

bool BinnedDetectionNoise::finish(std::vector<float>& sd) const {
    if (count_ != nb_ || nb_ < 2) return false;
    if (highpass_ < 10 && emitted_ != nb_) return false;
    sd.resize(pixels_);
    for (size_t p = 0; p < pixels_; ++p)
        sd[p] = core::finiteBits(square_[p]) ? std::max(1e-10f, float(std::sqrt(square_[p] / nb_))) : 0.f;
    return true;
}

bool prepareDetection(std::vector<float>& mov, int nb, int Lyc, int Lxc, const DetectOptions& o, PreparedDetection& prepared, ThreadPool& pool, std::string& err, const std::vector<float>* rawNoise,bool scaleOnly,const std::atomic<bool>* cancel) {
    prepared={};auto& out=prepared.images;
    const auto canceled = [&] { return cancel && cancel->load(); };
    if (canceled()) return err = "Canceled", false;
    const size_t px = size_t(Lyc) * Lxc;
    auto& sd=prepared.sd;
    if (!highpassNoise(mov, nb, Lyc, Lxc, o, pool, sd, err, scaleOnly?nullptr:&out.meanImg, scaleOnly?nullptr:&out.maxProj)) return false;
    if (canceled()) return err = "Canceled", false;
    if (!rawNoise && (o.rawNoiseFloorRatio > 0 || o.rawNoiseFloorQuantile >= 0))
        return err = "detection: noise floor needs a pre-denoise reference", false;
    if (o.retainNoiseMaps) out.noiseSelf = sd;
    if (rawNoise) {
        if (rawNoise->size() != px || !std::isfinite(o.rawNoiseFloorRatio) || o.rawNoiseFloorRatio < 0 || o.rawNoiseFloorRatio > 1 ||
            !std::isfinite(o.rawNoiseFloorQuantile) || o.rawNoiseFloorQuantile > 1 || o.rawNoiseFloorQuantile < -1 ||
            (o.rawNoiseFloorQuantile >= 0 && o.rawNoiseFloorRatio > 0))
            return err = "detection: invalid raw noise reference or floor ratio/quantile (0..1)", false;
        std::vector<float> ratios;
        if (o.rawNoiseFloorQuantile >= 0) ratios.reserve(px);
        for (size_t p = 0; p < px; ++p) {
            const float raw = (*rawNoise)[p];
            if (!std::isfinite(raw) || raw <= 0) return err = "detection: raw noise reference must be finite and positive", false;
            if (o.rawNoiseFloorQuantile >= 0 && std::isfinite(sd[p])) ratios.push_back(std::min(1.f, sd[p] / raw));
        }
        double floor = o.rawNoiseFloorRatio;
        if (o.rawNoiseFloorQuantile >= 0) {
            if (ratios.empty()) return err = "detection: no finite noise ratios", false;
            const double q = o.rawNoiseFloorQuantile * (ratios.size()-1);
            const size_t lo = size_t(q), hi = std::min(lo+1, ratios.size()-1);
            std::nth_element(ratios.begin(), ratios.begin()+lo, ratios.end());
            const double a = ratios[lo];
            if (hi != lo) std::nth_element(ratios.begin()+lo+1, ratios.begin()+hi, ratios.end());
            floor = std::clamp(a+(q-lo)*(ratios[hi]-a), kDenoiseNoiseFloorMin, 1.0);
        }
        out.noiseFloorRatioUsed = floor;
        for (size_t p = 0; p < px; ++p) {
            const float raw = (*rawNoise)[p];
            sd[p] = floor > 0 ? std::max(sd[p], float(floor * raw)) : raw;
        }
    }
    if (o.retainNoiseMaps) out.noiseUsed = sd;

    // sparsery: mov / sdmov, neuropil (a highpass_neuropil box mean, edges by the box's part inside) taken off
    {
        const std::vector<double> c1 = uniformFilter2dOnes(Lyc, Lxc, o.highpassNeuropil);
        pool.run(nb, [&](int t) {
            NEO2P_THREAD_LOCAL(std::vector<float>, lo);
            float* f = &mov[size_t(t) * px];
            for (size_t p = 0; p < px; ++p) f[p] = f[p] / sd[p];
            lo.resize(px);
            uniformFilter2d(f, lo.data(), Lyc, Lxc, o.highpassNeuropil);
            for (size_t p = 0; p < px; ++p) f[p] = float(double(f[p]) - double(lo[p]) / c1[p]);
        });
    }
    // The area: outside it the movie is 0 from here on, so that no scale has a candidate there and no
    // ROI grows there (a pixel of no signal has no weight). After the noise and the neuropil are taken off, which read
    // the pixels round the area's edge as they are.
    if (o.area) {
        if (o.area->size() != px) return err = "detection: the area's mask is not the movie's size", false;
        const uint8_t* in = o.area->data();
        pool.run(nb, [&](int t) {
            float* f = &mov[size_t(t) * px];
            for (size_t p = 0; p < px; ++p) if (!in[p]) f[p] = 0.f;
        });
    }
    if (canceled()) return err = "Canceled", false;
    // 5 scales: 3 x 3 box sums (x 3) of the movie halved j times; the pixel grid's coordinates halved alongside
    auto& movu = prepared.movu;
    auto& gx = prepared.gx;
    auto& gy = prepared.gy;
    auto& Lyp = prepared.rows;
    auto& Lxp = prepared.cols;
    gx[0].resize(Lxc);
    gy[0].resize(Lyc);
    std::iota(gx[0].begin(), gx[0].end(), 0);
    std::iota(gy[0].begin(), gy[0].end(), 0);
    auto halveAxis = [](const std::vector<float>& axis) {
        std::vector<float> next((axis.size() + 1) / 2);
        for (size_t i = 0; i < axis.size() / 2; ++i)
            next[i] = (axis[2 * i] + axis[2 * i + 1]) * 0.5f;
        if (axis.size() % 2) next.back() = axis.back();
        return next;
    };
    {
        std::vector<float> dmov;  // the movie halved j times (j = 0: mov itself, not copied)
        int dLy = Lyc, dLx = Lxc;
        for (int j = 0; j < 5; ++j) {
            if (canceled()) return err = "Canceled", false;
            const std::vector<float>& src = j ? dmov : mov;
            const size_t dpx = size_t(dLy) * dLx;
            std::vector<float> mu(src.size());
            pool.run(nb, [&](int t) {
                float* f = &mu[size_t(t) * dpx];
                uniformFilter2d(&src[size_t(t) * dpx], f, dLy, dLx, 3);
                for (size_t p = 0; p < dpx; ++p) f[p] = 3.f * f[p];
            });
            Lyp[j] = dLy, Lxp[j] = dLx;
            movu[j] = std::move(mu);
            if (j == 4) break;
            int nLy = 0, nLx = 0;
            std::vector<float> next = downsample(src, nb, dLy, dLx, true, nLy, nLx, &pool, 2.f);
            dmov = std::move(next);
            dLy = nLy, dLx = nLx;
            gx[j + 1] = halveAxis(gx[j]);
            gy[j + 1] = halveAxis(gy[j]);
        }
    }
    if (canceled()) return err = "Canceled", false;
    // I: each scale's max over the bins, interpolated (RectBivariateSpline, s = 0) back onto the full grid
    std::vector<std::vector<double>> I(5);
    pool.run(5, [&](int j) {
        const size_t dpx = size_t(Lyp[j]) * Lxp[j];
        std::vector<double> mx(dpx, -std::numeric_limits<double>::infinity());
        for (int t = 0; t < nb; ++t) {
            const float* src = &movu[size_t(j)][size_t(t) * dpx];
            for (size_t p = 0; p < dpx; ++p) mx[p] = std::max(mx[p], double(src[p]));
        }
        if (j == 0) {  // j == 0 is already on the full Lyc x Lxc pixel grid
            I[0] = std::move(mx);
            return;
        }
        std::vector<double> ky(static_cast<size_t>(Lyp[j])), kx(static_cast<size_t>(Lxp[j])), ty(static_cast<size_t>(Lyc)), tx(static_cast<size_t>(Lxc));
        for (int y = 0; y < Lyp[j]; ++y) ky[size_t(y)] = gy[size_t(j)][size_t(y)];
        for (int x = 0; x < Lxp[j]; ++x) kx[size_t(x)] = gx[size_t(j)][size_t(x)];
        for (int y = 0; y < Lyc; ++y) ty[size_t(y)] = y;
        for (int x = 0; x < Lxc; ++x) tx[size_t(x)] = x;
        I[size_t(j)] = splineGrid(mx, ky, kx, ty, tx);
    });
    if (canceled()) return err = "Canceled", false;
    // suite2p includes a sixth, zero-filled scale in I.
    if(!scaleOnly){
        out.Vcorr.assign(px, 0.f);
        for (size_t p = 0; p < px; ++p)
            for (int j = 0; j < 5; ++j) out.Vcorr[p] = std::max(out.Vcorr[p], float(I[size_t(j)][p]));
    }
    // the spatial scale: the scale most of the 50 strongest peaks of max(I) are at (mode; ties to the smaller)
    int scale = o.spatialScale;
    if (scale > 0) {
        scale = std::max(1, std::min(4, scale));
    } else {
        std::vector<double> I0(px);
        std::vector<int> imap(px);
        for (size_t p = 0; p < px; ++p) {
            int b = 0;
            for (int j = 1; j < 5; ++j)
                if (I[size_t(j)][p] > I[size_t(b)][p]) b = j;
            imap[p] = b, I0[p] = I[size_t(b)][p];
        }
        const std::vector<double> mf = maximumFilter2d(I0, Lyc, Lxc, 11);
        std::vector<size_t> peaks;
        peaks.reserve(50);
        const auto stronger = [&](size_t a, size_t b) {
            return I0[a] == I0[b] ? a < b : I0[a] > I0[b];
        };
        for (size_t p = 0; p < px; ++p) {
            if (!(std::fabs(I0[p] - mf[p]) < 1e-4)) continue;
            if (peaks.size() == 50) {
                if (!stronger(p, peaks.front())) continue;
                std::pop_heap(peaks.begin(), peaks.end(), stronger);
                peaks.pop_back();
            }
            peaks.push_back(p);
            std::push_heap(peaks.begin(), peaks.end(), stronger);
        }
        int cnt[5] = {};
        for (size_t p : peaks) ++cnt[imap[p]];
        int m = 0;
        for (int j = 1; j < 5; ++j)
            if (cnt[j] > cnt[m]) m = j;
        scale = m;
        out.scaleEstimated = scale > 0;
        for (int j = 0; j < 5; ++j) out.scaleVotes[j] = cnt[j];
        if (scale <= 0) scale = 1;
    }
    out.spatscalePix = 3 * (1 << scale);
    return true;
}

bool extractPrepared(std::vector<float>& mov, std::array<std::vector<float>, 5>& movu,
                     const PreparedDetection& prepared, int nb, int Lyc, int Lxc, int y0, int x0,
                     int Ly, int Lx, const DetectOptions& o, DetectOutput& out, ThreadPool& pool, std::string* err, const std::atomic<bool>* cancel) {
    const auto canceled=[&]{return cancel&&cancel->load();};
    if (canceled()) { if (err) *err = "Canceled"; return false; }
    const auto& sd = prepared.sd;
    const auto& gy = prepared.gy;
    const auto& gx = prepared.gx;
    const auto& Lyp = prepared.rows;
    const auto& Lxp = prepared.cols;
    const size_t px = size_t(Lyc) * Lxc;
    int scale = 1;
    if (o.spatialScale > 0) {
        scale = std::clamp(o.spatialScale, 1, 4);
        out.scaleEstimated = false;
        std::fill_n(out.scaleVotes, 5, 0);
    } else {
        while ((3 << scale) < out.spatscalePix) ++scale;
    }
    out.spatscalePix = 3 << scale;
    const float Th2 = float(o.thresholdScaling * 5 * std::max(1, scale));
    const double vmult = std::max(1.0, (o.vmultBins > 0 ? o.vmultBins : nb) / 1200.0);
    if (canceled()) { if (err) *err = "Canceled"; return false; }
    out.activityThreshold = Th2;
    out.energyThreshold = vmult * Th2;
    // the energy maps (keep double squared sums so ROI subtraction updates only active frames in O(|active| * n))
    std::vector<std::vector<float>> V1(5);
    std::vector<std::vector<double>> V1sq(5);
    std::vector<std::vector<float>> rowMax(5);
    std::vector<std::vector<int>> rowArg(5);
    for (int j = 0; j < 5; ++j) {
        const int width = Lxp[j], height = Lyp[j];
        const size_t dpx = size_t(height) * width;
        V1[j].resize(dpx);
        V1sq[j].assign(dpx, 0.0);
        rowMax[j].resize(height);
        rowArg[j].resize(height);
        pool.run(height, [&](int y) {
            const size_t start = size_t(y) * width;
            for (int x = 0; x < width; x += 2048) {
                const size_t begin = start + x, end = start + std::min(width, x + 2048);
                for (int t = 0; t < nb; ++t) {
                    const float* frame = movu[j].data() + size_t(t) * dpx;
                    for (size_t p = begin; p < end; ++p) {
                        const float v = frame[p];
                        if (v > Th2) V1sq[j][p] += double(v) * double(v);
                    }
                }
                for (size_t p = begin; p < end; ++p) V1[j][p] = float(std::sqrt(V1sq[j][p]));
            }
            const float* row = V1[j].data() + start;
            const float* best = std::max_element(row, row + width);
            rowMax[j][y] = *best;
            rowArg[j][y] = int(best - row);
        });
    }
    std::vector<size_t> idBuf;
    std::vector<float> mpixBuf;
    static const int lxs[5] = {3, 6, 12, 24, 48};
    for (int tj = 0; tj < o.maxRois; ++tj) {
        if ((tj & 63) == 0 && canceled()) { if (err) *err = "Canceled"; return false; }
        int imap = 0;
        float vmax = -std::numeric_limits<float>::infinity();
        size_t imax = 0;
        for (int j = 0; j < 5; ++j) {
            const auto& rm = rowMax[size_t(j)];
            float jBest = rm[0];
            int jY = 0;
            for (int y = 1; y < Lyp[j]; ++y)
                if (rm[size_t(y)] > jBest) jBest = rm[size_t(y)], jY = y;
            if (jBest > vmax) {
                vmax = jBest;
                imap = j;
                imax = size_t(jY) * size_t(Lxp[j]) + size_t(rowArg[size_t(j)][size_t(jY)]);
            }
        }
        const float fy = gy[imap][imax / Lxp[imap]], fx = gx[imap][imax % Lxp[imap]];
        int med[2] = {int(fy), int(fx)};
        if (vmax < vmult * Th2) break;
        out.Vmax.push_back(vmax);
        out.ihop.push_back(imap);
        const int yi = int(fy), xi = int(fx);
        std::vector<int> yp, xp;
        std::vector<float> lam;
        addSquare(yi, xi, lxs[imap], Lyc, Lxc, yp, xp, lam);
        auto fillIdx = [&](const std::vector<int>& a, const std::vector<int>& b) {
            idBuf.resize(a.size());
            for (size_t i = 0; i < a.size(); ++i) idBuf[i] = size_t(a[i]) * Lxc + size_t(b[i]);
        };
        std::vector<float> tproj(static_cast<size_t>(nb));
        {
            fillIdx(yp, xp);
            std::vector<float> row(idBuf.size());
            for (int t = 0; t < nb; ++t) {
                const float* src = mov.data() + size_t(t) * px;
                for (size_t i = 0; i < idBuf.size(); ++i) row[i] = src[idBuf[i]] * lam[0];
                tproj[size_t(t)] = pairwiseSum(row.data(), row.size());
            }
        }
        const float threshold = Th2;
        std::vector<int> active;
        for (int t = 0; t < nb; ++t)
            if (tproj[size_t(t)] > threshold) active.push_back(t);
        for (int j = 0; j < 3; ++j) {
            iterExtend(yp, xp, lam, mov, nb, Lyc, Lxc, active);
            if (active.empty()) break;  // (NaN weights: nothing active after)
            fillIdx(yp, xp);
            matvecGather(mov, nb, px, idBuf, lam, tproj);
            active.clear();
            for (int t = 0; t < nb; ++t)
                if (tproj[size_t(t)] > threshold) active.push_back(t);
            if (active.empty()) break;
        }
        if (active.empty()) {
            out.Vmax.pop_back(), out.ihop.pop_back();
            break;
        }
        std::vector<float> mu, xpj;
        std::vector<uint8_t> good;
        fillIdx(yp, xp);
        gatherInto(mov, nb, px, idBuf, mpixBuf);
        const float vs = twoComps(mpixBuf, nb, lam, threshold, mu, xpj, good);
        out.Vsplit.push_back(vs);
        if (vs > 1.25f) {
            lam = mu;
            active.clear();
            size_t j = 0;
            for (int t = 0; t < nb; ++t)
                if (good[size_t(t)]) tproj[size_t(t)] = xpj[j++], active.push_back(t);
            const float lm = *std::max_element(lam.begin(), lam.end()) / 5.f;
            std::vector<int> y2, x2;
            std::vector<float> l2;
            for (size_t i = 0; i < lam.size(); ++i)
                if (lam[i] > lm) y2.push_back(yp[i]), x2.push_back(xp[i]), l2.push_back(lam[i]);
            yp = y2, xp = x2, lam = l2;
            const double ym = median(yp), xm = median(xp);
            size_t im = 0;
            double bd = std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < yp.size(); ++i) {
                const double d = (xp[i] - xm) * (xp[i] - xm) + (yp[i] - ym) * (yp[i] - ym);
                if (d < bd) bd = d, im = i;
            }
            med[0] = yp[im], med[1] = xp[im];
        }
        // its activity off the movie
        fillIdx(yp, xp);
        for (int t : active) {
            float* dst = mov.data() + size_t(t) * px;
            const float tp = tproj[size_t(t)];
            for (size_t i = 0; i < idBuf.size(); ++i) dst[idBuf[i]] -= tp * lam[i];
        }
        // and off every scale's movie and energy map (multiscale_mask)
        std::vector<std::vector<int>> ys(5), xs(5);
        std::vector<std::vector<double>> lms(5);
        ys[0] = yp, xs[0] = xp, lms[0].assign(lam.begin(), lam.end());
        for (int j = 1; j < 5; ++j) {
            std::vector<long> lin(ys[size_t(j - 1)].size());
            for (size_t i = 0; i < lin.size(); ++i) lin[i] = long(xs[size_t(j - 1)][i] / 2) + long(ys[size_t(j - 1)][i] / 2) * Lxp[j];
            std::vector<long> u = lin;
            std::sort(u.begin(), u.end());
            u.erase(std::unique(u.begin(), u.end()), u.end());
            std::vector<double> L(u.size(), 0.0);
            for (size_t i = 0; i < lin.size(); ++i) {
                // lms[0] is float32 (its halves exact); the others float64
                L[size_t(std::lower_bound(u.begin(), u.end(), lin[i]) - u.begin())] += lms[size_t(j - 1)][i] / 2;
            }
            lms[size_t(j)] = L;
            ys[size_t(j)].resize(u.size()), xs[size_t(j)].resize(u.size());
            for (size_t i = 0; i < u.size(); ++i) ys[size_t(j)][i] = int(u[i] / Lxp[j]), xs[size_t(j)][i] = int(u[i] % Lxp[j]);
        }
        for (int j = 0; j < 5; ++j) extendMask(ys[size_t(j)], xs[size_t(j)], lms[size_t(j)], Lyp[j], Lxp[j], j == 0);
        for (int j = 0; j < 5; ++j) {
            const size_t dpx = size_t(Lyp[j]) * Lxp[j];
            std::vector<float>& mu5 = movu[size_t(j)];
            const size_t n = ys[size_t(j)].size();
            std::vector<size_t> q(n);
            for (size_t i = 0; i < n; ++i) q[i] = size_t(xs[size_t(j)][i]) + size_t(Lxp[j]) * size_t(ys[size_t(j)][i]);
            double* vsq = V1sq[size_t(j)].data();
            float* v1 = V1[size_t(j)].data();
            const double* lmj = lms[size_t(j)].data();
            std::vector<PixelRun> runs;
            pixelRuns(q, runs);
            for (int t : active) {
                const double tp = double(tproj[size_t(t)]);
                float* row = mu5.data() + size_t(t) * dpx;
                for (const auto& run : runs) {
                    for (size_t k = 0; k < run.length; ++k) {
                        const size_t qi = run.offset + k;
                        const float oldA = row[qi];
                        const float newA = float(double(oldA) - tp * lmj[run.first + k]);
                        row[qi] = newA;
                        if (oldA > threshold) vsq[qi] -= double(oldA) * double(oldA);
                        if (newA > threshold) vsq[qi] += double(newA) * double(newA);
                    }
                }
            }
            for (size_t first = 0; first < n;) {
                const int y = ys[j][first];
                size_t end = first;
                const int oldX = rowArg[j][y];
                const float oldMax = rowMax[j][y];
                while (end < n && ys[j][end] == y) {
                    const size_t p = q[end++];
                    if (vsq[p] < 0) vsq[p] = 0;
                    v1[p] = float(std::sqrt(vsq[p]));
                }
                const float* row = v1 + size_t(y) * Lxp[j];
                if (row[oldX] < oldMax) {
                    const float* best = std::max_element(row, row + Lxp[j]);
                    rowArg[j][y] = int(best - row);
                    rowMax[j][y] = *best;
                } else {
                    int best = oldX;
                    for (size_t i = first; i < end; ++i) {
                        const int x = xs[j][i];
                        if (row[x] > row[best] || (row[x] == row[best] && x < best)) best = x;
                    }
                    rowArg[j][y] = best;
                    rowMax[j][y] = row[best];
                }
                first = end;
            }
        }
        RoiStat s;
        s.ypix = yp, s.xpix = xp;
        s.lam.resize(lam.size());
        for (size_t i = 0; i < lam.size(); ++i) s.lam[i] = lam[i] * sd[size_t(yp[i]) * Lxc + xp[i]];
        s.med[0] = med[0], s.med[1] = med[1];
        s.footprint = imap;
        out.stat.push_back(std::move(s));
    }
    out.found = int(out.stat.size());
    out.limitReached=o.maxRois>0&&out.found>=o.maxRois;
    if (out.limitReached)  // what the cap cut off: the candidate the next turn of the loop would have taken
        for (const auto& rows : rowMax)
            for (float v : rows) out.nextScore = std::max(out.nextScore, double(v));
    for (RoiStat& s : out.stat) {  // to the full image
        for (int& y : s.ypix) y += y0;
        for (int& x : s.xpix) x += x0;
        s.med[0] += y0, s.med[1] += x0;
    }
    if (o.connected)
        for (RoiStat& s : out.stat) keepConnected(s, Ly, Lx);
    roiStats(out.stat, Ly, Lx, o);
    return true;
}

bool detect(std::vector<float>& mov,int nb,int Lyc,int Lxc,int y0,int x0,int Ly,int Lx,const DetectOptions& o,
            DetectOutput& out,std::string& err,const std::atomic<bool>* cancel,const std::vector<float>* rawNoise){
    out={}; if (cancel && cancel->load()) return err = "Canceled", false;
    ThreadPool pool(o.threads);PreparedDetection prepared;
    if(!prepareDetection(mov,nb,Lyc,Lxc,o,prepared,pool,err,rawNoise,false,cancel))return false;
    DetectOutput pending=std::move(prepared.images);
    if(!extractPrepared(mov,prepared.movu,prepared,nb,Lyc,Lxc,y0,x0,Ly,Lx,o,pending,pool,&err,cancel))return false;
    out=std::move(pending);return true;
}
bool estimateDetectionScale(std::vector<float>& mov,int nb,int Lyc,int Lxc,const DetectOptions& o,
                            DetectionScale& scale,std::string& err){
    DetectOptions raw=o;raw.spatialScale=0;raw.rawNoiseFloorRatio=0;raw.rawNoiseFloorQuantile=-1;raw.retainNoiseMaps=false;
    PreparedDetection prepared;ThreadPool pool(raw.threads);
    if(!prepareDetection(mov,nb,Lyc,Lxc,raw,prepared,pool,err,nullptr,true,nullptr))return false;
    const auto& d=prepared.images;
    scale.index=1;
    while(scale.index<4&&(3<<scale.index)<d.spatscalePix)++scale.index;
    scale.estimated=d.scaleEstimated;
    std::copy_n(d.scaleVotes,5,scale.votes);
    return true;
}
void useDetectionScale(DetectOutput& out,const DetectionScale& scale){
    out.scaleEstimated=scale.estimated;
    std::copy_n(scale.votes,5,out.scaleVotes);
}

bool detectRegion(int Ly, int Lx, int ycut, int xcut, const int margin[4], const DetectArea& area, DetectRegion& region, std::string& err) {
    region = {};
    const char* small = "the detection's region is too small (margins or area: 16 px across at least)";
    if (Ly < 16 || Lx < 16) return err = small, false;
    int y0 = std::max({0, ycut, margin[0]}), y1 = Ly - std::max({0, ycut, margin[1]});
    int x0 = std::max({0, xcut, margin[2]}), x1 = Lx - std::max({0, xcut, margin[3]});
    if (y1 - y0 < 16 || x1 - x0 < 16) return err = small, false;
    if (area.empty()) {
        region.y0 = y0, region.y1 = y1, region.x0 = x0, region.x1 = x1;
        region.fraction = double(y1 - y0) * (x1 - x0) / (double(Ly) * Lx);
        return true;
    }
    // Each polygon filled by rows: at the row's middle, its edges' crossings in order, the pixels whose middle is
    // between an odd one and the next (even-odd); then the union.
    const int h = y1 - y0, w = x1 - x0;
    std::vector<uint8_t> in(size_t(h) * w);
    std::vector<double> xs;
    for (const auto& polygon : area.polygons) {
        if (polygon.size() < 3) return err = "the detection area: a polygon needs 3 vertices at least", false;
        for (const auto& v : polygon)
            if (!std::isfinite(v[0]) || !std::isfinite(v[1]) || std::fabs(v[0]) > 1e3 || std::fabs(v[1]) > 1e3)
                return err = "the detection area: a vertex is not a number", false;
        for (int y = y0; y < y1; ++y) {
            const double yc = y + 0.5;
            xs.clear();
            for (size_t i = 0; i < polygon.size(); ++i) {
                const auto& a = polygon[i];
                const auto& b = polygon[(i + 1) % polygon.size()];
                const double ay = a[1] * Ly, by = b[1] * Ly;
                if ((ay <= yc) == (by <= yc)) continue;
                xs.push_back(a[0] * Lx + (yc - ay) * (b[0] * Lx - a[0] * Lx) / (by - ay));
            }
            std::sort(xs.begin(), xs.end());
            for (size_t i = 0; i + 1 < xs.size(); i += 2) {
                const int xa = int(std::clamp(std::ceil(xs[i] - 0.5), double(x0), double(x1)));
                const int xb = int(std::clamp(std::ceil(xs[i + 1] - 0.5), double(x0), double(x1)));
                if (xb > xa) std::fill_n(in.begin() + (size_t(y - y0) * w + size_t(xa - x0)), size_t(xb - xa), uint8_t(1));
            }
        }
    }
    int by0 = h, by1 = 0, bx0 = w, bx1 = 0;
    size_t count = 0;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            if (in[size_t(y) * w + x]) ++count, by0 = std::min(by0, y), by1 = std::max(by1, y + 1), bx0 = std::min(bx0, x), bx1 = std::max(bx1, x + 1);
    if (!count) return err = "the detection area has no pixel inside the image (less the motion's edges and the margins)", false;
    // a box under 16 px (the detection's least) widened inside the margins' rectangle; the mask keeps the area
    const auto widen = [](int& a, int& b, int limit) {
        if (b - a >= 16) return;
        a = std::max(0, std::min(a - (16 - (b - a)) / 2, limit - 16));
        b = a + 16;
    };
    widen(by0, by1, h), widen(bx0, bx1, w);
    const int bh = by1 - by0, bw = bx1 - bx0;
    region.y0 = y0 + by0, region.y1 = y0 + by1, region.x0 = x0 + bx0, region.x1 = x0 + bx1;
    region.fraction = double(count) / (double(Ly) * Lx);
    if (count != size_t(bh) * bw) {  // (a rectangle on the pixel grid: the crop alone)
        auto mask = std::make_shared<std::vector<uint8_t>>(size_t(bh) * bw);
        for (int y = 0; y < bh; ++y) std::copy_n(in.begin() + (size_t(y + by0) * w + size_t(bx0)), size_t(bw), mask->begin() + size_t(y) * bw);
        region.mask = std::move(mask);
    }
    return true;
}

bool parseDetectPolygon(const std::string& list, std::vector<std::array<double, 2>>& polygon) {
    polygon.clear();
    std::vector<double> v;
    const char* s = list.c_str();
    while (*s) {
        char* end = nullptr;
        const double d = std::strtod(s, &end);
        if (end == s || !std::isfinite(d) || d < 0 || d > 1) return false;
        v.push_back(d);
        s = end;
        if (*s == ',') { if (!*++s) return false; }
        else if (*s) return false;
    }
    if (v.size() < 6 || v.size() % 2) return false;
    for (size_t i = 0; i < v.size(); i += 2) polygon.push_back({v[i], v[i + 1]});
    return true;
}

}  // namespace neo2p
