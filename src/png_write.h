// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// A PNG of 8-bit grey, 24-bit RGB, or 32-bit RGBA pixels, written without a library (the cached projections as
// pictures to paste into slides). The pixels are stored, not compressed (deflate's stored blocks): a 512 x 512 grey
// image is 260 KB. Every reader takes it; the same code on Windows, Windows 7 and macOS.
#pragma once

#include "export_file.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <vector>

namespace neo2p::core {

// px: H rows of W pixels, `channels` bytes each (1 grey, 3 R G B, 4 R G B A). False when it could not be written.
inline bool writePng(const std::filesystem::path& file, const uint8_t* px, int W, int H, int channels) {
    if (!px || W <= 0 || H <= 0 || (channels != 1 && channels != 3 && channels != 4)) return false;
    static const std::vector<uint32_t> table = [] {
        std::vector<uint32_t> t(256);
        for (uint32_t n = 0; n < 256; ++n) {
            uint32_t c = n;
            for (int k = 0; k < 8; ++k) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[n] = c;
        }
        return t;
    }();
    std::vector<uint8_t> out = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    const auto be32 = [](std::vector<uint8_t>& v, uint32_t x) {
        v.push_back(uint8_t(x >> 24)), v.push_back(uint8_t(x >> 16)), v.push_back(uint8_t(x >> 8)), v.push_back(uint8_t(x));
    };
    const auto chunk = [&](const char* type, const std::vector<uint8_t>& data) {
        be32(out, uint32_t(data.size()));
        const size_t at = out.size();
        out.insert(out.end(), type, type + 4);
        out.insert(out.end(), data.begin(), data.end());
        uint32_t c = 0xFFFFFFFFu;
        for (size_t i = at; i < out.size(); ++i) c = table[(c ^ out[i]) & 0xFF] ^ (c >> 8);
        be32(out, c ^ 0xFFFFFFFFu);
    };
    std::vector<uint8_t> head;
    be32(head, uint32_t(W)), be32(head, uint32_t(H));
    const uint8_t colorType = channels == 1 ? 0 : channels == 3 ? 2 : 6;
    head.push_back(8), head.push_back(colorType), head.push_back(0), head.push_back(0), head.push_back(0);
    chunk("IHDR", head);
    // The rows, each after its filter byte (0: none), as a zlib stream of stored blocks.
    const size_t row = size_t(W) * size_t(channels);
    std::vector<uint8_t> raw;
    raw.reserve((row + 1) * size_t(H));
    for (int y = 0; y < H; ++y) {
        raw.push_back(0);
        raw.insert(raw.end(), px + size_t(y) * row, px + size_t(y + 1) * row);
    }
    std::vector<uint8_t> z = {0x78, 0x01};
    uint32_t a = 1, b = 0;  // Adler-32
    for (size_t i = 0; i < raw.size();) {
        const size_t n = std::min<size_t>(65535, raw.size() - i);
        z.push_back(i + n == raw.size() ? 1 : 0);
        z.push_back(uint8_t(n)), z.push_back(uint8_t(n >> 8)), z.push_back(uint8_t(~n)), z.push_back(uint8_t(~n >> 8));
        z.insert(z.end(), raw.begin() + long(i), raw.begin() + long(i + n));
        for (size_t k = i; k < i + n; ++k) a = (a + raw[k]) % 65521u, b = (b + a) % 65521u;
        i += n;
    }
    be32(z, (b << 16) | a);
    chunk("IDAT", z);
    chunk("IEND", {});
    // Written beside and renamed: a picture is whole or not there.
    std::string err;
    if(!neo2p::checkRunFile(file,err))return false;
    vproc::ExportFile tmp;if(!tmp.create(file,err))return false;
    {
        std::ofstream o(tmp.path, std::ios::binary);
        o.write(reinterpret_cast<const char*>(out.data()), std::streamsize(out.size()));
        o.close();if(!o)return false;
    }
    return tmp.publish(file,err);
}

}  // namespace neo2p::core
