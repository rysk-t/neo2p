// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
//
// plane_grid.h: the planes the post-process map windows draw for their plane choice, the grid of All planes and the
// tiled picture Save writes. No window, no data.
#include "plane_grid.h"

#include <cstdio>
#include <stdexcept>

namespace {
void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

// Every choice a window can hold, before or after its combo, gives planes that are there (the v0.9.6 crash: All
// planes chosen gave plane -1).
void choices() {
    using planegrid::shown;
    for (int n = 0; n <= 12; ++n)
        for (int choice = -3; choice <= n + 2; ++choice) {
            const planegrid::Shown s = shown(n, choice);
            if (n == 0) {
                check(s.last < s.first, "no planes: none drawn");
                continue;
            }
            check(s.first >= 0 && s.last <= n - 1 && s.first <= s.last, "the planes drawn are there");
            check(s.all == (n > 1 && choice < 0), "All planes only for -1 (or less) and 2 planes or more");
            check(!s.all || (s.first == 0 && s.last == n - 1), "All planes: every plane");
            check(s.all || s.first == s.last, "one plane: that one");
            check(planegrid::clampChoice(n, choice) >= -1 && planegrid::clampChoice(n, choice) <= n - 1, "the choice kept in range");
        }
    // All planes chosen (the combo's "All planes": -1)
    const planegrid::Shown all = shown(8, -1);
    check(all.all && all.first == 0 && all.last == 7, "All planes of 8");
    // one plane: All planes is not offered, plane 0 is drawn
    const planegrid::Shown one = shown(1, -1);
    check(!one.all && one.first == 0 && one.last == 0, "one plane: that plane");
    const planegrid::Shown third = shown(8, 2);
    check(!third.all && third.first == 2 && third.last == 2, "a plane chosen: that plane");
    check(shown(3, 7).first == 2, "a plane past the last: the last");
}

// The seed's ring: among All planes' tiles only on the seed's plane (it was on every tile); a plane shown alone has it
// where the seed would be.
void seedRings() {
    for (int seed = 0; seed < 8; ++seed)
        for (int plane = 0; plane < 8; ++plane) {
            check(planegrid::seedMarked(plane, seed, true) == (plane == seed), "All planes: the ring on the seed's tile only");
            check(planegrid::seedMarked(plane, seed, false), "one plane: the ring, where the seed is or would be");
        }
    int marked = 0;
    for (int plane = 0; plane < 8; ++plane) marked += planegrid::seedMarked(plane, 2, true);
    check(marked == 1, "All planes of 8: one tile marked");
}

void grids() {
    // the columns that make the tiles largest: 4 square planes in a square space, 2 x 2
    planegrid::Grid g = planegrid::layout(4, 400, 400, 1.0, 0, 0, 0);
    check(g.cols == 2 && g.rows == 2 && g.w > 199 && g.w < 201 && g.h > 199 && g.h < 201, "4 planes in a square: 2 x 2");
    // a wide space: one row
    g = planegrid::layout(3, 900, 300, 1.0, 0, 0, 0);
    check(g.cols == 3 && g.rows == 1, "3 planes in a wide space: a row");
    // a tall space: one column
    g = planegrid::layout(3, 300, 900, 1.0, 0, 0, 0);
    check(g.cols == 1 && g.rows == 3, "3 planes in a tall space: a column");
    // labels and gaps take their room; tiles keep their aspect
    g = planegrid::layout(2, 400, 220, 0.5, 8, 4, 20);
    check(g.h <= 220 - 20 + 0.01f && g.h / g.w > 0.49f && g.h / g.w < 0.51f, "the aspect kept, under the label");
    // no space at all: still 16 px tall, not less
    g = planegrid::layout(5, 0, 0, 1.0, 8, 4, 20);
    check(g.h >= 16.f && g.cols >= 1 && g.rows * g.cols >= 5, "no space: the smallest tiles");
    g = planegrid::layout(0, 400, 400, 1.0, 0, 0, 0);
    check(g.cols == 1 && g.rows == 1, "no planes");
    g = planegrid::layout(2, 400, 400, 0.0, 0, 0, 0);
    check(g.cols >= 1 && g.w >= 16.f, "no aspect: square");
}

void tiles() {
    const auto px = [](uint8_t r, uint8_t g, uint8_t b) { return uint32_t(r) | uint32_t(g) << 8 | uint32_t(b) << 16 | 0xFF000000u; };
    const std::vector<uint32_t> a(2 * 2, px(10, 20, 30)), b(2 * 2, px(40, 50, 60)), small(1, px(70, 80, 90)), wrong(3, px(1, 2, 3));
    int W = 0, H = 0;
    // 3 planes of 2 x 2 in 2 columns, 1 px apart: 5 x 5, the 4th cell black
    std::vector<uint8_t> rgb = planegrid::tiledRgb({{&a, 2, 2}, {&b, 2, 2}, {&a, 2, 2}}, 2, 1, W, H);
    check(W == 5 && H == 5 && rgb.size() == 5 * 5 * 3, "2 columns of 2 x 2, 1 px apart");
    const auto at = [&](int x, int y, int c) { return rgb[(size_t(y) * size_t(W) + size_t(x)) * 3 + size_t(c)]; };
    check(at(0, 0, 0) == 10 && at(0, 0, 1) == 20 && at(0, 0, 2) == 30, "the first plane top left, R G B");
    check(at(3, 0, 0) == 40 && at(4, 1, 2) == 60, "the second to its right");
    check(at(2, 0, 0) == 0 && at(0, 2, 0) == 0, "the gaps black");
    check(at(1, 4, 0) == 10 && at(3, 3, 0) == 0 && at(4, 4, 0) == 0, "the third below the first, the empty cell black");
    // planes of other sizes: cells of the largest, the smaller one at its cell's top left; a picture of the wrong size black
    rgb = planegrid::tiledRgb({{&a, 2, 2}, {&small, 1, 1}, {&wrong, 2, 2}}, 3, 0, W, H);
    check(W == 6 && H == 2, "cells of the largest plane");
    check(at(2, 0, 0) == 70 && at(3, 0, 0) == 0 && at(2, 1, 0) == 0, "the smaller plane top left in its cell");
    check(at(4, 0, 0) == 0 && at(5, 1, 0) == 0, "a picture of the wrong size left black");
    // columns past the planes: one row of them
    rgb = planegrid::tiledRgb({{&a, 2, 2}, {&b, 2, 2}}, 9, 2, W, H);
    check(W == 6 && H == 2, "no more columns than planes");
    rgb = planegrid::tiledRgb({}, 2, 2, W, H);
    check(rgb.empty() && W == 0 && H == 0, "no planes: nothing");
}
}  // namespace

int main() {
    try {
        choices();
        seedRings();
        grids();
        tiles();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAILED: %s\n", e.what());
        return 1;
    }
    std::printf("plane_grid: ok\n");
    return 0;
}
