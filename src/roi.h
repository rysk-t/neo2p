// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// A ROI as the acquisition software and the viewer draw and measure it: an ellipse (the same µm across and down,
// so an ellipse in pixels when the pixels are not square) on one plane (path), in that plane's image
// pixels; its mean per channel is its trace. The acquisition software: one size set for all; the viewer: each its
// own (the size set is for the ones put after).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace neo2p::core {

struct Roi {
    int id = 0, plane = 0;
    // Its lane: -1 every channel; 0 the direct channels, 1 the delayed ones (time-multiplex:
    // the delay line's beam focuses at another depth, so a ROI on the direct image is not one on its image).
    int lane = -1;
    // Its channel (the viewer, a ROI is on one plane's one channel): the tile's it was put on,
    // -1 a tile of several (merged: the channels of its lane).
    int ch = -1;
    float x = 0, y = 0;   // the centre, image pixels
    float um = 0;         // its diameter, µm (the viewer); 0 the size set for all (the acquisition software)
    uint32_t colour = 0;  // ImU32 (roiColour)
};

// The ROIs' half axes in pixels: each one's own diameter, else the size set, over the pixel size.
struct RoiScale {
    float um = 10;            // the size set: for the ROIs without their own, and the ROIs put
    double pxX = 1, pxY = 1;  // µm per pixel across / down
    bool own = false;         // the ROIs put keep `um` as their own (the viewer)
    double rx(const Roi& r) const { return (r.um > 0 ? r.um : um) / 2 / std::max(1e-9, pxX); }
    double ry(const Roi& r) const { return (r.um > 0 ? r.um : um) / 2 / std::max(1e-9, pxY); }
};

// A tile's lane: what it shows of the time-multiplex. kNoLanes: no delayed channel; 0 / 1: the direct /
// delayed channels alone; kBothLanes: both (merged). shown: the tile's channel, -1 merged (the channels on).
constexpr int kNoLanes = -1, kBothLanes = 2;
inline int tileLane(int shown, const std::vector<bool>& delayed, const std::vector<bool>& on) {
    if (std::find(delayed.begin(), delayed.end(), true) == delayed.end()) return kNoLanes;
    if (shown >= 0) return shown < int(delayed.size()) && delayed[size_t(shown)] ? 1 : 0;
    bool direct = false, del = false;
    for (size_t c = 0; c < delayed.size() && c < on.size(); ++c)
        if (on[c]) (delayed[c] ? del : direct) = true;
    return direct && del ? kBothLanes : del ? 1 : 0;
}
// ch: the tile's channel, -1 a tile of several; a ROI of one channel is on that channel's tiles and the merged ones.
inline bool roiOnTile(const Roi& r, int plane, int lane, int ch = -1) {
    return r.plane == plane && (r.lane < 0 || lane == kNoLanes || lane == kBothLanes || r.lane == lane) && (r.ch < 0 || ch < 0 || r.ch == ch);
}

// A right-click at image pixel (x, y) on tile `at` of `tiles` (every one shown): removes the ROI under the
// mouse there, else adds one on that tile's plane, lane (a tile of both: the direct one) and channel. With
// `every` (Ctrl) on every tile, the ones added sharing a colour (a tile of both: every
// channel), or removes the ROIs at that place on every tile. nextId: the next ROI's id.
struct RoiTile {
    int plane = 0, lane = kNoLanes;
    int ch = -1;  // the channel shown, -1 several (the viewer)
};
struct RoiChange {
    std::vector<Roi> added, removed;
};
// ROI id's colour (1, 2, ...): eight that read on the images, again from the ninth (ImU32: A B G R).
inline uint32_t roiColour(int id) {
    static const uint32_t rgb[] = {0xFFD23C, 0x50C8FF, 0xFF785A, 0x8CFF78, 0xE682FF, 0xFFFFFF, 0xFFA0C8, 0x78A0FF};
    const uint32_t c = rgb[size_t(std::max(0, id - 1)) % (sizeof(rgb) / sizeof(rgb[0]))];
    return 0xFF000000u | ((c & 0xFF) << 16) | (c & 0xFF00) | ((c >> 16) & 0xFF);
}
inline RoiChange roiClick(std::vector<Roi>& rois, int& nextId, const std::vector<RoiTile>& tiles, RoiTile at, float x, float y, const RoiScale& s,
                          bool every) {
    RoiChange ch;
    const auto under = [&](const Roi& r, RoiTile t) {
        const double u = (x - r.x) / s.rx(r), v = (y - r.y) / s.ry(r);
        return roiOnTile(r, t.plane, t.lane, t.ch) && u * u + v * v <= 1;
    };
    const std::vector<RoiTile> where = every ? tiles : std::vector<RoiTile>{at};
    if (std::any_of(rois.begin(), rois.end(), [&](const Roi& r) { return under(r, at); })) {
        for (size_t k = rois.size(); k-- > 0;) {
            if (!std::any_of(where.begin(), where.end(), [&](RoiTile t) { return under(rois[k], t); })) continue;
            ch.removed.push_back(rois[k]);
            rois.erase(rois.begin() + long(k));
            if (!every) break;
        }
        return ch;
    }
    for (const RoiTile t : where) {
        if (std::any_of(rois.begin(), rois.end(), [&](const Roi& r) { return under(r, t); })) continue;  // one there (made just now)
        Roi r;
        r.id = nextId++;
        r.plane = t.plane, r.x = x, r.y = y, r.ch = t.ch, r.um = s.own ? s.um : 0;
        r.lane = t.lane == kNoLanes ? -1 : t.lane == kBothLanes ? (every ? -1 : 0) : t.lane;
        r.colour = ch.added.empty() ? roiColour(r.id) : ch.added[0].colour;
        rois.push_back(r);
        ch.added.push_back(r);
    }
    return ch;
}
// The size set for all, rx / ry pixels (the acquisition software).
inline RoiChange roiClick(std::vector<Roi>& rois, int& nextId, const std::vector<RoiTile>& tiles, RoiTile at, float x, float y, double rx,
                          double ry, bool every) {
    RoiScale s;
    s.um = 2, s.pxX = 1 / std::max(1e-9, rx), s.pxY = 1 / std::max(1e-9, ry);
    return roiClick(rois, nextId, tiles, at, x, y, s, every);
}

// The ROI under image pixel (x, y) on tile `at` (the last put, drawn on top, first): its index, -1 none
// (the viewer's left-click picks it and drags it).
inline int roiAt(const std::vector<Roi>& rois, RoiTile at, float x, float y, const RoiScale& s) {
    for (size_t k = rois.size(); k-- > 0;) {
        const Roi& r = rois[k];
        const double u = (x - r.x) / s.rx(r), v = (y - r.y) / s.ry(r);
        if (roiOnTile(r, at.plane, at.lane, at.ch) && u * u + v * v <= 1) return int(k);
    }
    return -1;
}

// The channel ROI r's trace is drawn in when channel c is chosen: c, or for a ROI on the other lane, the
// channel of c's detector on r's lane, paired by name ("Ch0" and "Ch0 delayed"); c without one.
inline bool delayedName(const std::string& n) { return n.size() > 8 && n.compare(n.size() - 8, 8, " delayed") == 0; }
inline int roiChannel(const Roi& r, int c, const std::vector<std::string>& names, const std::vector<bool>& delayed) {
    if (r.lane < 0 || c < 0 || c >= int(names.size()) || c >= int(delayed.size()) || delayed[size_t(c)] == (r.lane == 1)) return c;
    const std::string& n = names[size_t(c)];
    const std::string base = delayedName(n) ? n.substr(0, n.size() - 8) : n, want = r.lane == 1 ? base + " delayed" : base;
    for (size_t k = 0; k < names.size(); ++k)
        if (names[k] == want) return int(k);
    return c;
}

// Its pixels (y * W + x) for half axes rx, ry pixels in a W x H image.
inline std::vector<uint32_t> roiMask(const Roi& r, double rx, double ry, int W, int H) {
    std::vector<uint32_t> idx;
    rx = std::max(0.5, rx), ry = std::max(0.5, ry);
    for (int y = std::max(0, int(std::floor(r.y - ry))); y <= std::min(H - 1, int(std::ceil(r.y + ry))); ++y)
        for (int x = std::max(0, int(std::floor(r.x - rx))); x <= std::min(W - 1, int(std::ceil(r.x + rx))); ++x) {
            const double u = (x - r.x) / rx, v = (y - r.y) / ry;
            if (u * u + v * v <= 1) idx.push_back(uint32_t(y) * uint32_t(W) + uint32_t(x));
        }
    return idx;
}

// ROI r's neuropil (the viewer, ): the ring from gapUm to gapUm + widthUm outside its edge (its
// ellipse grown by those µm), less the pixels within gapUm of the other ROIs of `all` on its plane whose lane can
// be its own (cells there). Empty for widthUm <= 0.
inline std::vector<uint32_t> neuropilMask(const Roi& r, const std::vector<Roi>& all, const RoiScale& s, float gapUm, float widthUm, int W, int H) {
    std::vector<uint32_t> idx;
    if (widthUm <= 0) return idx;
    const double gx = gapUm / std::max(1e-9, s.pxX), gy = gapUm / std::max(1e-9, s.pxY);
    const double ix = s.rx(r) + gx, iy = s.ry(r) + gy, ox = ix + widthUm / std::max(1e-9, s.pxX), oy = iy + widthUm / std::max(1e-9, s.pxY);
    std::vector<const Roi*> nearby;
    for (const Roi& o : all) {
        if (o.id == r.id || o.plane != r.plane || (o.lane >= 0 && r.lane >= 0 && o.lane != r.lane)) continue;
        if (std::abs(o.x - r.x) > ox + s.rx(o) + gx || std::abs(o.y - r.y) > oy + s.ry(o) + gy) continue;
        nearby.push_back(&o);
    }
    const auto inside = [](double x, double y, double cx, double cy, double ax, double ay) {
        const double u = (x - cx) / std::max(0.5, ax), v = (y - cy) / std::max(0.5, ay);
        return u * u + v * v <= 1;
    };
    for (int y = std::max(0, int(std::floor(r.y - oy))); y <= std::min(H - 1, int(std::ceil(r.y + oy))); ++y)
        for (int x = std::max(0, int(std::floor(r.x - ox))); x <= std::min(W - 1, int(std::ceil(r.x + ox))); ++x) {
            if (!inside(x, y, r.x, r.y, ox, oy) || inside(x, y, r.x, r.y, ix, iy)) continue;
            if (std::any_of(nearby.begin(), nearby.end(), [&](const Roi* o) { return inside(x, y, o->x, o->y, s.rx(*o) + gx, s.ry(*o) + gy); })) continue;
            idx.push_back(uint32_t(y) * uint32_t(W) + uint32_t(x));
        }
    return idx;
}

}  // namespace neo2p::core
