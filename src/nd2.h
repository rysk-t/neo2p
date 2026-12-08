// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
// The ND2 layout as the nd2 Python package reads it (https://github.com/tlambert03/nd2, BSD-3-Clause,
// Copyright (c) 2021 Talley Lambert); no code copied.

// Nikon NIS-Elements ND2 files (version 3: chunks with a chunk map at the end) read for the viewer (
// the viewer to read ND2 too). Written from the layout as the BSD-3 `nd2` Python package (tlambert03)
// reads it, checked against that package on the lab's A1plus recordings (resonant and galvano, 1 and 2 channels, time
// series and Z stacks).
//
//   file      chunks: header {uint32 magic 0x0ABECEDA, uint32 name bytes, uint64 data bytes}, the name ("...!"),
//             the data. The first is "ND2 FILE SIGNATURE CHUNK NAME01!" (its data: "Ver3.0" ...).
//   end       the last 40 bytes: "ND2 CHUNK MAP SIGNATURE 0000001!" + uint64 offset of the chunk map's chunk, whose
//             data is entries {name ending in '!', uint64 offset, uint64 size} up to that signature again.
//   frames    "ImageDataSeq|<k>!": a double (the frame's time [ms]) then the pixels: rows of uiWidthBytes, each pixel
//             its uiComp components one after another (uiBpcInMemory bits each).
//   metadata  "...LV!" chunks: a tree of typed values (decodeLv).
//
// Not read: compressed frames (eCompression 0 lossless / 1 lossy) and compressed metadata, files of the older
// JPEG 2000 kind, multipoint (XY positions) and other loops than time and Z, NE time loop phases with different loops,
// counts or Z steps, counts or sizes out of range; float pixels.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace nd2 {

struct Info {
    int major = 0, minor = 0;          // the format's version
    int W = 0, H = 0, comp = 0;        // pixels, components (channels) per pixel
    int widthBytes = 0;                // a row's bytes
    int bitsInMemory = 16, bitsSignificant = 16;
    int sequenceCount = 0;             // frames the file declares (uiSequenceCount); frameOffset.size() those found
    int compression = 2;               // eCompression: 0 lossless, 1 lossy, 2 none
    double umPerPx = 0;                // dCalibration (0: not calibrated)
    double aspect = 1;                 // dAspect: y / x pixel size
    std::string objective;             // sObjective
    std::vector<std::string> channels; // the components' names (sDescription)
    // Explicit NIS-Elements scan settings, if consistent in the picture's sample settings.
    // Used only for experimental scan calibration, not the ND2 layout.
    std::string scanner, scanDirection, lineAverage;
    // The experiment's loops, outermost first: 'T' (time, NE time), 'Z', 'P' (XY positions), '?' (other) and counts
    // (from the loop; 0 for an NE time loop: not known, from the frames).
    std::string loops;
    std::vector<int> loopCounts;
    double zStepUm = 0;
    std::vector<uint64_t> frameOffset;  // each frame's pixels in the file (after its time)
    std::vector<double> frameMs;        // each frame's time [ms]
    // parse(quick): the frames' places are from the chunk map and their times from the file's own table, their headers
    // not read (but for a few). Whoever reads a frame checks its header first: frameChunkAt(k) is the chunk, its name
    // frameNameBytes long and its data at least frameDataBytes.
    bool unverified = false;
    uint32_t frameNameBytes = 0;
    uint64_t frameDataBytes = 0;
};

// A frame's chunk header just before its pixels (an unverified frame, Info::unverified): the magic, the name's length
// and "ImageDataSeq|", data of at least dataBytes within the file. pixels: the frame's pixels (Info::frameOffset).
bool frameHeaderOk(const uint8_t* data, uint64_t size, uint64_t pixels, uint32_t nameBytes, uint64_t dataBytes);
// The same check on the header's bytes read from the file (h: the 16 + nameBytes + 8 bytes just before the pixels;
// read with the frame instead of through a mapping). size: the file's.
bool frameHeaderOkAt(const uint8_t* h, uint64_t size, uint64_t pixels, uint32_t nameBytes, uint64_t dataBytes);

// The tree of a "...LV!" chunk (CLx Lite variant): names as stored (with their type prefix, e.g. "uiWidth"), a level
// as an object, values with the empty name gathered into an array under "". Byte arrays as their size. False with
// `err` on a malformed tree or a compressed one.
bool decodeLv(const uint8_t* p, size_t n, nlohmann::json& out, std::string& err);

// The file's layout from its bytes (mapped): chunk map, attributes, calibration, channels, loops and frames.
// quick (opening a 4.5 GB file on a NAS read 9000 headers spread over it, 20 to 37 s): when the file
// has its frames' times in one table (CustomData|AcqTimesCache!) and the chunk map gives every frame's size, the frames
// are taken from those (Info::unverified) after 16 of them spread over the file are read and found to agree (header,
// size, time); else as without it.
bool parse(const uint8_t* data, uint64_t size, Info& info, std::string& err, bool quick = false);

// For tests: an LV tree's bytes (a level "name" with these values; ints as uint32, doubles, strings, nested objects as
// levels, arrays of objects as levels named "") and a whole file from them.
std::vector<uint8_t> encodeLv(const std::string& name, const nlohmann::json& value);
struct Chunk {
    std::string name;
    std::vector<uint8_t> data;
};
std::vector<uint8_t> writeFile(const std::vector<Chunk>& chunks);

}  // namespace nd2
