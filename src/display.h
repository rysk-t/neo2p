// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// A frame made into the picture shown (neo2p-view's images, the movie export): int16 -> RGBA8 with a window (lo .. hi)
// and a colour or a colormap per channel, the channels shown added (one channel = a grey / coloured tile, two = a
// green / magenta merge), with box decimation; then the rows resampled to the height on screen. From the acquisition
// software's display code (the rendering half of its live view; none of its acquisition).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "frame.h"

namespace neo2p::core {

// Colormaps for a channel instead of the ramp to one colour: matplotlib's hot, viridis, turbo and jet, ColorBrewer's
// RdBu, 256 entries each (colormap_data.h).
enum Colormap : uint8_t { kCmapNone = 0, kCmapHot, kCmapViridis, kCmapTurbo, kCmapJet, kCmapRdBu };  // RdBu: blue low, red high
int colormapId(const std::string& name);  // kCmapNone if `name` is not a colormap
const uint8_t* colormapTable(int id);      // 256 x RGB; null for kCmapNone

struct ChannelView {
    bool on = true;
    int lo = 0, hi = 4000;              // raw int16 values mapped to black .. full colour
    uint8_t r = 255, g = 255, b = 255;  // colour at full scale (with a colormap: the colour for its
                                        // name, e.g. in the histogram)
    uint8_t cmap = kCmapNone;           // a Colormap: lo .. hi through its table instead (channels
                                        // merged: their colours added, as for plain colours)
    // Saturation shown: pixels at or above hi painted in (sr, sg, sb) instead (saturationColour).
    bool sat = false;
    uint8_t sr = 255, sg = 0, sb = 0;
};

// The colour that shows a channel's saturated pixels: red for grey, else the opposite hue at the
// same lightness (magenta -> green, green -> magenta, red -> cyan, ...); for a colormap, one its
// table does not end in (hot: blue, viridis: red, turbo and jet: white). Sets v.sr / sg / sb.
void saturationColour(ChannelView& v);

struct Tile {
    int width = 0, height = 0;
    std::vector<uint32_t> rgba;  // R8G8B8A8 little-endian (0xAABBGGRR), row-major
};

// Renders `f` into `out` (resized as needed), averaging decim x decim source pixels per output
// pixel (decim >= 1). views[c] applies to channel c; channels beyond views.size() are off.
void renderTile(const Frame& f, const std::vector<ChannelView>& views, int decim, Tile& out);

// Contrast from the frame: lo / hi at the given percentiles of a subsample of channel c. The
// defaults suit sparse labelling (lo above the background noise floor).
void autoWindow(const Frame& f, int c, ChannelView& v, double loPct = 20, double hiPct = 99.9);

// A colour by name for a channel (the LUTs of the window: grey, green, magenta, red, blue, cyan, yellow, #RRGGBB; a
// colormap's name gives the colour that stands for it); false if `name` is none of them.
bool lutColour(const std::string& name, uint8_t rgb[3]);

}  // namespace neo2p::core

// The picture for the screen, with interpolation chosen per axis.
//   x  interpolated: the frame as recorded (pixels with no sample of their own are filled linearly from their
//      neighbours), drawn with linear filtering. raw: the filled ones are painted in gapColour, and the pixels are drawn
//      as blocks (point sampling).
//   y  interpolated: rows resampled linearly to the height on screen (averaged when shrinking). raw: each line repeated
//      as a band (nearest), no blending.
// The image keeps its pixel width (x is scaled by the GPU, linear or point); prepare() only makes the rows.
namespace neo2p::core::view {

struct Options {
    bool xRaw = false, yRaw = false;
    uint32_t gapColour = 0xFF502010;  // R8G8B8A8 little-endian (0xAABBGGRR): dark blue
};

// tile: renderTile() of `f` (same size). out: tile.width x outH, R8G8B8A8.
void prepare(const Frame& f, const Tile& tile, int outH, const Options& o, std::vector<uint32_t>& out);

}  // namespace neo2p::core::view
