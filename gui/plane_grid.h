// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
//
// The planes of the post-process window's map windows (s2p_post_gui.cpp: the Correlation map, the Population coupling
// map and the Cluster map): which planes a window draws for its plane choice (-1: All planes), the grid All planes are
// tiled in on the screen, and the tiled picture Save writes. No window here: neo2p_plane_grid_test checks it.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace planegrid {

// A window's plane choice (-1 All planes, 0 .. n - 1 one plane) kept within the n planes there are: All planes only
// when there are 2 or more.
inline int clampChoice(int n, int choice) {
    if (n <= 1) return 0;
    return std::clamp(choice, -1, n - 1);
}

// The planes drawn for a choice: first .. last (all of them for All planes; none, last < first, when n is 0).
// Made from the choice as it is after the window's plane combo in this frame, never from a flag kept from before
// the combo: v0.9.6 kept "All planes" from before it and took the plane from after it, so All planes chosen gave
// first = last = -1 and the correlation map's window read before its arrays (neo2p-view crashed).
struct Shown {
    bool all = false;
    int first = 0, last = -1;
};
inline Shown shown(int n, int choice) {
    Shown s;
    if (n <= 0) return s;
    const int c = clampChoice(n, choice);
    s.all = c < 0;
    s.first = s.all ? 0 : c;
    s.last = s.all ? n - 1 : c;
    return s;
}

// Whether the correlation map's seed ROI is marked (its ring) on the picture of plane `plane`, the seed's being
// seedPlane: always on the seed's own plane; on another plane shown alone, where the seed would be (2026-11-30); among
// All planes' tiles only on the seed's own (the ring on every tile read as a ROI in every plane).
inline bool seedMarked(int plane, int seedPlane, bool allPlanes) {
    return plane == seedPlane || !allPlanes;
}

// n tiles in a grid on the screen, availW x availH: the number of columns that makes the tiles largest, each tile
// `aspect` (height / width) under a label labelH tall, gapX and gapY between them; at least 16 x 16.
struct Grid {
    int cols = 1, rows = 1;
    float w = 16.f, h = 16.f;  // a tile's picture
};
inline Grid layout(int n, float availW, float availH, double aspect, float gapX, float gapY, float labelH) {
    Grid g;
    if (n <= 0) return g;
    if (!(aspect > 0)) aspect = 1;
    g.cols = n;
    for (int k = 1; k <= n; ++k) {
        const int rows = (n + k - 1) / k;
        float cw = std::max(16.f, (availW - gapX * float(k - 1)) / float(k));
        float ch = float(cw * aspect);
        const float maxH = (availH - gapY * float(rows - 1)) / float(rows) - labelH;
        if (maxH <= 16.f) ch = 16.f, cw = float(ch / aspect);
        else if (ch > maxH) ch = maxH, cw = float(ch / aspect);
        if (cw * ch > g.w * g.h * 1.0001f) g.w = cw, g.h = ch, g.cols = k;
    }
    g.rows = (n + g.cols - 1) / g.cols;
    return g;
}

// The planes' pictures (RGBA as ImGui's IM_COL32 packs it: R in the low byte) tiled in `cols` columns, `pad` pixels
// apart, as RGB for a PNG. Each cell is the largest plane's width x height; a smaller plane sits at its cell's top left
// and the rest is black. A picture whose size does not match its w x h is left black.
struct Tile {
    const std::vector<uint32_t>* rgba = nullptr;
    int w = 0, h = 0;
};
inline std::vector<uint8_t> tiledRgb(const std::vector<Tile>& tiles, int cols, int pad, int& outW, int& outH) {
    outW = outH = 0;
    const int n = int(tiles.size());
    if (n <= 0) return {};
    cols = std::clamp(cols, 1, n);
    pad = std::max(0, pad);
    int cw = 0, ch = 0;
    for (const Tile& t : tiles) cw = std::max(cw, t.w), ch = std::max(ch, t.h);
    if (cw <= 0 || ch <= 0) return {};
    const int rows = (n + cols - 1) / cols;
    outW = cols * cw + (cols - 1) * pad, outH = rows * ch + (rows - 1) * pad;
    std::vector<uint8_t> rgb(size_t(outW) * size_t(outH) * 3, 0);
    for (int k = 0; k < n; ++k) {
        const Tile& t = tiles[size_t(k)];
        if (!t.rgba || t.w <= 0 || t.h <= 0 || t.rgba->size() != size_t(t.w) * size_t(t.h)) continue;
        const int gx = (k % cols) * (cw + pad), gy = (k / cols) * (ch + pad);
        for (int y = 0; y < t.h; ++y)
            for (int x = 0; x < t.w; ++x) {
                const uint32_t q = (*t.rgba)[size_t(y) * size_t(t.w) + size_t(x)];
                const size_t dst = (size_t(gy + y) * size_t(outW) + size_t(gx + x)) * 3;
                rgb[dst] = uint8_t(q & 0xFF), rgb[dst + 1] = uint8_t((q >> 8) & 0xFF), rgb[dst + 2] = uint8_t((q >> 16) & 0xFF);
            }
    }
    return rgb;
}

}  // namespace planegrid
