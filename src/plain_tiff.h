// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// Plain TIFF of uint16 (or int16) pages laid out as an ImageJ hyperstack (channels fastest, then slices, then
// frames), for Z stacks and tiles: ImageJ / Fiji open it with its channels, Z
// steps and um scale, and tifffile, Bio-Formats and most viewers read it page by page. Classic
// TIFF; BigTIFF only when the file would pass 4 GB (ImageJ then needs Bio-Formats).
//
// Layout, as ImageJ writes its own stacks: the header, the first IFD with the description, then the
// pixels of every page back to back in hyperstack order, then the other IFDs. ImageJ reads only the
// first IFD and the description ("images=N"), so the pixels must be contiguous and in that order.
// Pages may arrive in another order (a stack that keeps every volume of a step: step by step, the
// volumes inside); each goes straight to its place.
#pragma once

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>

namespace neo2p::core {

class PlainTiffWriter {
public:
    struct Layout {
        int width = 0, height = 0;
        int channels = 1, slices = 1, frames = 1;  // pages = channels x slices x frames
        double umPerPxX = 1, umPerPxY = 1;         // pixel size
        double sliceUm = 0;                        // between slices (ImageJ spacing), 0 = not given
        std::string software;                      // the Software tag of the first IFD, empty = none
        bool signedValues = false;                 // int16 pages (e.g. the AD zero taken off), else uint16
        bool rgb = false;                          // 8-bit RGB pages (3 bytes a pixel; the viewer's movie, 2026-10-29)
        double adZero = -1;                        // the value 0 V is at (ad_zero= in the description), < 0 = not said
    };

    ~PlainTiffWriter();
    bool open(const std::filesystem::path& path, const Layout& l, std::string& err);
    // Page (c, z, t) is c + channels * (z + slices * t).
    uint64_t pageIndex(int c, int z, int t) const {
        return uint64_t(c) + uint64_t(l_.channels) * (uint64_t(z) + uint64_t(l_.slices) * uint64_t(t));
    }
    // width x height values (rgb: width x height x 3 bytes, R G B).
    bool writePage(uint64_t index, const uint16_t* pixels, std::string& err);
    bool writePage(uint64_t index, const uint8_t* rgb, std::string& err);
    uint64_t pageOffset(uint64_t index) const { return dataStart_ + index * pageBytes_; }
    // `slicesDone`: the slices that came (a stack stopped early). With one frame the file ends after
    // them; with several, the slices that never came stay as zeros. A file with no page is removed.
    bool close(int slicesDone, std::string& err);
    bool isOpen() const { return f_ != nullptr; }
    const Layout& layout() const { return l_; }
    bool big() const { return big_; }

private:
    std::filesystem::path path_;
    FILE* f_ = nullptr;
    Layout l_;
    bool big_ = false;
    uint64_t pageBytes_ = 0, pages_ = 0, written_ = 0, headerBytes_ = 0, dataStart_ = 0;
};

// One image as a classic 16-bit greyscale TIFF (uncompressed, one strip) that ImageJ / Fiji, tifffile
// and most viewers open (the acquisition software's Snap): the AD values as uint16 (below 0: 0), the pixel size in
// um (ImageJ's unit=micron with the X / Y resolution), the display range (ImageJ min / max) and the
// Software tag (the program and its build; empty = none).
bool writeImageJTiff16(const std::filesystem::path& path, const int16_t* values, int width, int height, double umX,
                       double umY, int lo, int hi, const std::string& software, std::string& err);

}  // namespace neo2p::core
