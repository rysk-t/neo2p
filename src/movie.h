// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The movie of every path (neo2p-view): the frames as shown, tile by tile, written as a Motion-JPEG
// AVI, RGB or 16-bit frames.
#pragma once

#include <atomic>
#include <string>
#include <memory>
#include <vector>

#include "display.h"
#include "recording_process.h"

namespace neo2p::core::vproc {

// Each t (or Z step) of the paths chosen, side by side in a grid (a gap between them when asked; time-multiplex: each
// path's direct and delayed images apart): an AVI (Motion-JPEG) or an RGB TIFF in the display's colours, or a 16-bit
// TIFF of the raw values (ImageJ's channels = the AD channels; time-multiplex: the PMTs).
// Each frame motion-corrected and aligned as the Export block says, then the mean of it and the average - 1 before it.
struct MovieOptions {
    enum Format { kAvi, kTiffRgb, kTiff16 };
    std::vector<int> planes;
    std::shared_ptr<const MotionTable> motion;
    std::shared_ptr<const AlignTable> align;
    std::shared_ptr<const ViewScan> scan;
    int format = kAvi;
    int aspect = 0;  // Export's Interp: 1 x, 2 y (squareSize); the rendered ones are square anyway (y unless x)
    bool gap = false;
    int average = 1;
    double fps = 10;  // AVI
    int quality = 90;
    // The display's (kAvi, kTiffRgb): each channel's view (its range moved by shift[plane][channel]), a plane's tiles
    // (-1: the channels merged; else that one alone), the interpolation, the rows on screen for the H rows (outH:
    // square pixels).
    std::vector<ChannelView> views;
    std::vector<int> shown = {-1};
    std::vector<std::vector<int>> shift;
    // The display's Per plane: ranges[plane][channel] = (lo, hi) in place of views' (then moved by shift); empty: views'
    std::vector<std::vector<std::pair<int, int>>> ranges;
    // The display's Subtract min > Per pixel (kAvi, kTiffRgb): each frame less it before its motion
    // correction, as the display; shift then none.
    std::shared_ptr<const PixelMin> pixelMin;
    view::Options vopt;
    int outH = 0;
};

constexpr int kMovieGap = 8;  // px

// progress: the frames written. A cancelled file is removed.
bool writeMovie(const Recording& r, bool alongT, int fixed, const MovieOptions& o, const std::filesystem::path& path, const std::atomic<bool>& cancel,
                std::atomic<int>& progress, std::string& err);

}  // namespace neo2p::core::vproc
