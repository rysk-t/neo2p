// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// Hamamatsu DCIMG files (HCImage / DCAM's recordings of an ORCA camera) read for the viewer (
// the viewer to read DCIMG too). Written from the lab's own files (ORCA-Fusion C14440-20UP, 576 x 576
// at binning 4, 2020 .. 2026, all of the one layout below): there is no description of the format from Hamamatsu, and
// the DCIMG-API (dcimgapi.dll) has no header here.
//
//   file      "DCIMG\0\0\0", uint32 version (0x02000000) at 8; at 0x20 uint32 sessions, uint32 frames, uint32 the
//             header's bytes (where the first session starts); at 0x30 the file's size (uint64), again at 0x40.
//   session   at s: uint64 its bytes; at s + 0x3c uint32 frames, uint32 pixel type (2: 16-bit), uint32 ?, uint32 width,
//             uint32 height, uint32 a row's bytes, uint32 a frame's pixel bytes; at s + 0x60 uint64 where the frames
//             start (from s); at s + 0x74 uint32 a frame's bytes with its footer, at s + 0x7c uint32 the footer's bytes.
//   frame     its pixels, then its footer: uint32 the frame's count (from 0), uint32 time [s] (Unix), uint32 [us],
//             then the frame's first 4 pixels: in the pixels themselves those 4 are 0, 65535, 0, 65535 (the camera's
//             mark; the DCIMG-API puts the footer's back, as fix() does).
//   after     per-frame records and a text per frame (HCImage's: [ CAPTURE DEVICE ] Camera Name, Binning, ...;
//             [ CAPTURE SETTINGS ] Exposure1, ...), read only for the description (text()).
//
// Not read: the older layout (version 7), more than one session (the first is), pixels other than 16-bit, rows padded,
// anything between a frame's pixels and its footer (a frame's bytes not pixels + footer).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace dcimg {

struct Info {
    uint32_t version = 0;
    int sessions = 0;
    int W = 0, H = 0;
    int frames = 0;          // the frames in the file (as many as fit, at most those the session declares)
    int declared = 0;        // those the session declares
    uint64_t first = 0;      // frame 0's pixels (bytes into the file)
    uint64_t stride = 0;     // from one frame's pixels to the next's
    uint64_t imageBytes = 0; // a frame's pixels (W * H * 2)
    uint64_t footerBytes = 0;
    // Where the camera's 4 marked pixels are in a frame (pixels from its first; -1: none found in the first 8 frames).
    int64_t markAt = -1;
};

// The file's layout from its bytes (mapped). False with `err` on another layout or sizes out of range.
bool parse(const uint8_t* data, uint64_t size, Info& info, std::string& err);

// Frame k's footer (k < info.frames): its count, its time [s] since 1970.
uint32_t frameCount(const uint8_t* data, const Info& info, int k);
double frameSeconds(const uint8_t* data, const Info& info, int k);

// The camera's 4 marked pixels put back from the frame's footer: mark the 8 bytes at a frame's Info::markAt (in the
// mapped file, or a copy), footer its footer's bytes. Only where they are the mark (0, 65535, 0, 65535). True if they were.
bool fix(uint8_t* mark, const uint8_t* footer);

// Frame k's footer and its mark (0: none) in the file (bytes from its start).
inline uint64_t footerAt(const Info& in, int k) { return in.first + uint64_t(k) * in.stride + in.imageBytes; }
inline uint64_t markAt(const Info& in, int k) { return in.markAt < 0 ? 0 : in.first + uint64_t(k) * in.stride + uint64_t(in.markAt) * 2; }

// HCImage's text of the first frame after the frames ("Camera Name = ...", one entry a line), "" if none: looked for
// in the first `limit` bytes after the frames.
std::string text(const uint8_t* data, uint64_t size, const Info& info, uint64_t limit = uint64_t(64) << 20);

// A value of that text ("Camera Name", "Binning", "Exposure1"): what follows "name = " up to the line's end, trimmed.
std::string value(const std::string& text, const std::string& name);

// For tests: a file of this layout (one session), pixel (k, y, x) = px(k, y, x) and the mark in the first 4 pixels,
// each frame's time t0 + k * dt [s], and a text after the frames.
std::vector<uint8_t> writeFile(int W, int H, int frames, uint16_t (*px)(int k, int y, int x), uint32_t t0, double dt,
                               const std::string& text);

}  // namespace dcimg
