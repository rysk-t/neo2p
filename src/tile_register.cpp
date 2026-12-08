// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "tile_register.h"

#include <algorithm>
#include <cmath>

namespace neo2p::core::tiles {

std::vector<float> highpass(const float* img, int W, int H) {
    std::vector<double> sat(size_t(W + 1) * (H + 1), 0.0);  // summed-area table
    for (int y = 0; y < H; ++y) {
        double row = 0;
        for (int x = 0; x < W; ++x) {
            row += img[size_t(y) * W + x];
            sat[size_t(y + 1) * (W + 1) + x + 1] = sat[size_t(y) * (W + 1) + x + 1] + row;
        }
    }
    auto mean = [&](int x, int y, int r) {
        const int x0 = std::max(0, x - r), x1 = std::min(W, x + r + 1), y0 = std::max(0, y - r), y1 = std::min(H, y + r + 1);
        const double s = sat[size_t(y1) * (W + 1) + x1] - sat[size_t(y0) * (W + 1) + x1] - sat[size_t(y1) * (W + 1) + x0] +
                         sat[size_t(y0) * (W + 1) + x0];
        return s / double((x1 - x0) * (y1 - y0));
    };
    std::vector<float> out(size_t(W) * H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) out[size_t(y) * W + x] = float(mean(x, y, 1) - mean(x, y, 12));
    return out;
}

double nccAt(const std::vector<float>& a, const std::vector<float>& b, int W, int H, int dx, int dy, int stride, const int skip[2]) {
    const int sa0 = skip ? skip[0] : 0, sb0 = skip ? skip[1] : 0;
    const int x0 = std::max(sa0, dx + sb0), x1 = std::min(W, W + dx), y0 = std::max(0, dy), y1 = std::min(H, H + dy);
    if (x1 - x0 < 64 || y1 - y0 < 64) return -2;
    double sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
    long n = 0;
    for (int y = y0; y < y1; y += stride) {
        const float* pa = &a[size_t(y) * W];
        const float* pb = &b[size_t(y - dy) * W - dx];
        for (int x = x0; x < x1; x += stride) {
            const double u = pa[x], v = pb[x];
            sa += u, sb += v, saa += u * u, sbb += v * v, sab += u * v;
            ++n;
        }
    }
    const double cov = sab - sa * sb / n, va = saa - sa * sa / n, vb = sbb - sb * sb / n;
    return va > 0 && vb > 0 ? cov / std::sqrt(va * vb) : -2;
}

void match(const std::vector<float>& a, const std::vector<float>& b, int W, int H, int px, int py, int search, Pair& p,
           const int skip[2]) {
    double v = -2;
    int bx = px, by = py;
    for (int dy = py - search; dy <= py + search; dy += 4)  // coarse: every 4 px, every 4th pixel
        for (int dx = px - search; dx <= px + search; dx += 4) {
            const double w = nccAt(a, b, W, H, dx, dy, 4, skip);
            if (w > v) v = w, bx = dx, by = dy;
        }
    const int cx = bx, cy = by;
    for (int dy = cy - 4; dy <= cy + 4; ++dy)  // fine: every px, every 2nd pixel
        for (int dx = cx - 4; dx <= cx + 4; ++dx) {
            const double w = nccAt(a, b, W, H, dx, dy, 2, skip);
            if (w > v) v = w, bx = dx, by = dy;
        }
    p.ncc = v, p.dx = bx, p.dy = by;
    p.offX = bx - px, p.offY = by - py;
}

void solve(int n, std::vector<Pair>& pairs, double minNcc, double maxResid, std::vector<int>& group,
           std::vector<std::array<double, 2>>& pos) {
    for (Pair& q : pairs) q.used = q.ncc >= minNcc, q.dropped = false, q.resid = 0;
    pos.assign(size_t(n), {0, 0});
    for (int round = 0; round < 8; ++round) {
        // Groups of tiles joined by the pairs that matched, each placed from its first tile: along a
        // tree of pairs to start, then by least squares over all of them (Gauss-Seidel).
        group.assign(size_t(n), -1);
        for (int s0 = 0; s0 < n; ++s0) {
            if (group[size_t(s0)] >= 0) continue;
            group[size_t(s0)] = s0;
            pos[size_t(s0)] = {0, 0};
            std::vector<int> todo{s0};
            while (!todo.empty()) {
                const int i = todo.back();
                todo.pop_back();
                for (const Pair& q : pairs) {
                    if (!q.used) continue;
                    int j, dx, dy;
                    if (q.a == i) j = q.b, dx = q.dx, dy = q.dy;
                    else if (q.b == i) j = q.a, dx = -q.dx, dy = -q.dy;
                    else continue;
                    if (group[size_t(j)] >= 0) continue;
                    group[size_t(j)] = s0;
                    pos[size_t(j)] = {pos[size_t(i)][0] + dx, pos[size_t(i)][1] + dy};
                    todo.push_back(j);
                }
            }
        }
        for (int it = 0; it < 5000; ++it) {
            double moved = 0;
            for (int i = 0; i < n; ++i) {
                if (group[size_t(i)] == i) continue;
                double sx = 0, sy = 0, sw = 0;
                for (const Pair& q : pairs) {
                    if (!q.used) continue;
                    const double w = std::max(0.05, q.ncc);
                    if (q.a == i) sx += w * (pos[size_t(q.b)][0] - q.dx), sy += w * (pos[size_t(q.b)][1] - q.dy), sw += w;
                    else if (q.b == i) sx += w * (pos[size_t(q.a)][0] + q.dx), sy += w * (pos[size_t(q.a)][1] + q.dy), sw += w;
                }
                if (sw <= 0) continue;
                const double nx = sx / sw, ny = sy / sw;
                moved = std::max(moved, std::max(std::abs(nx - pos[size_t(i)][0]), std::abs(ny - pos[size_t(i)][1])));
                pos[size_t(i)] = {nx, ny};
            }
            if (moved < 0.005) break;
        }
        // The pair furthest off: dropped (a wrong match) and solved again, if too far.
        Pair* worst = nullptr;
        for (Pair& q : pairs) {
            if (!q.used) continue;
            q.resid = std::hypot(pos[size_t(q.b)][0] - pos[size_t(q.a)][0] - q.dx, pos[size_t(q.b)][1] - pos[size_t(q.a)][1] - q.dy);
            if (!worst || q.resid > worst->resid) worst = &q;
        }
        if (!worst || worst->resid <= maxResid) break;
        worst->used = false;
        worst->dropped = true;
    }
}

}  // namespace neo2p::core::tiles
