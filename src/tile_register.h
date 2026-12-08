// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The tiles of a mosaic put together by their overlaps (the viewer, the acquisition software's XYZ-tiling view).
//
//   match    each neighbouring pair: where B's origin sits on A's grid, searched around where the
//            stage puts it (normalised cross-correlation of the high-passed images, coarse every 4 px
//            then every pixel).
//   solve    the tiles placed by least squares over the pairs that matched (weighted by the match);
//            a pair far off the solution is a wrong match: dropped, and solved again. Tiles joined by
//            no pair form groups of their own, each kept where the stage put its first tile.
//   feather  overlaps blended by each tile's distance to its own edge, so a tile's edge (where the
//            resonant's samples thin out) gives way to the other tile's middle.
//
// The images to match are best the mean over a stack's steps: a single step can show nothing at a
// tile's depth (a tilted sample: on 2026-10-22 the shallowest step of 5 rows of 14 tiles had no tissue
// in 3 rows, and 28 of 121 seams could not be matched there).
#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace neo2p::core::tiles {

// The image's structures: a 3 x 3 mean minus a 25 x 25 mean (summed-area tables). W x H.
std::vector<float> highpass(const float* img, int W, int H);

// NCC of a and b (W x H each) over their overlap, b's origin at (dx, dy) on a's grid, every
// `stride`-th pixel; columns of a and b before skip[0] / skip[1] left out (no samples). -2 if the
// overlap is smaller than 64 x 64.
double nccAt(const std::vector<float>& a, const std::vector<float>& b, int W, int H, int dx, int dy, int stride,
             const int skip[2] = nullptr);

struct Pair {
    int a = 0, b = 0;
    double ncc = -2;
    int dx = 0, dy = 0;      // measured: b's origin on a's grid
    int offX = 0, offY = 0;  // minus where the stage put it
    bool used = false;
    double resid = 0;        // px off the least-squares placement (used pairs)
    bool dropped = false;    // matched, but too far off the others
};

// b's origin on a's grid near (px, py), within +-search px. Fills ncc, dx, dy, offX, offY.
void match(const std::vector<float>& a, const std::vector<float>& b, int W, int H, int px, int py, int search, Pair& p,
           const int skip[2] = nullptr);

// The pairs with ncc >= minNcc used; each tile's group (its first tile) and place in it (px). A used
// pair more than maxResid px off the solution is dropped and it is solved again (at most 8 times).
void solve(int n, std::vector<Pair>& pairs, double minNcc, double maxResid, std::vector<int>& group,
           std::vector<std::array<double, 2>>& pos);

// The blending weight of a tile's pixel (x, y): 1 + its distance to the nearest edge of the tile's
// sampled area [x0, x1) x [0, H), at most `ramp`.
inline float feather(int x, int y, int x0, int x1, int H, int ramp) {
    int d = x - x0;
    if (x1 - 1 - x < d) d = x1 - 1 - x;
    if (y < d) d = y;
    if (H - 1 - y < d) d = H - 1 - y;
    if (d < 0) return 0.f;
    return float(1 + (d < ramp ? d : ramp));
}

}  // namespace neo2p::core::tiles
