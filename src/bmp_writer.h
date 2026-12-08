// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// Minimal 32-bit BMP writer for preview snapshots (demo / bench); no image library needed.
#pragma once

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <vector>

namespace neo2p::core {

// rgba: 0xAABBGGRR per pixel, row-major, top row first (as preview_hub's Tile).
inline bool writeBmp(const std::filesystem::path& path, int w, int h, const std::vector<uint32_t>& rgba) {
    if (w <= 0 || h <= 0 || rgba.size() < size_t(w) * h) return false;
    FILE* f = _wfopen(path.wstring().c_str(), L"wb");
    if (!f) return false;
    const uint32_t imageBytes = uint32_t(w) * h * 4, fileBytes = 54 + imageBytes;
    uint8_t hdr[54] = {'B', 'M'};
    auto put32 = [&](int at, uint32_t v) {
        for (int i = 0; i < 4; ++i) hdr[at + i] = uint8_t(v >> (8 * i));
    };
    put32(2, fileBytes);
    put32(10, 54);
    put32(14, 40);
    put32(18, uint32_t(w));
    put32(22, uint32_t(-h));  // negative height: top-down rows
    hdr[26] = 1;              // planes
    hdr[28] = 32;             // bits per pixel
    put32(34, imageBytes);
    bool ok = std::fwrite(hdr, 1, sizeof(hdr), f) == sizeof(hdr);
    std::vector<uint8_t> row(size_t(w) * 4);
    for (int y = 0; y < h && ok; ++y) {
        for (int x = 0; x < w; ++x) {
            uint32_t p = rgba[size_t(y) * w + x];
            row[size_t(x) * 4 + 0] = uint8_t(p >> 16);  // B
            row[size_t(x) * 4 + 1] = uint8_t(p >> 8);   // G
            row[size_t(x) * 4 + 2] = uint8_t(p);        // R
            row[size_t(x) * 4 + 3] = 255;
        }
        ok = std::fwrite(row.data(), 1, row.size(), f) == row.size();
    }
    return (std::fclose(f) == 0) && ok;
}

// Pastes `tile` (tw x th) into `canvas` (cw wide) at (x0, y0).
inline void blit(std::vector<uint32_t>& canvas, int cw, const std::vector<uint32_t>& tile, int tw, int th, int x0, int y0) {
    for (int y = 0; y < th; ++y)
        for (int x = 0; x < tw; ++x) canvas[size_t(y0 + y) * cw + (x0 + x)] = tile[size_t(y) * tw + x];
}

}  // namespace neo2p::core
