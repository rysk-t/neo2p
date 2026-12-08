// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// dcimg's definitions (dcimg.h).
#include "dcimg.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <functional>

namespace dcimg {

namespace {

constexpr uint32_t kVersion = 0x02000000u;
constexpr uint16_t kMark[4] = {0, 65535, 0, 65535};
constexpr uint64_t kFooterMin = 12 + 8;  // count, s, us, the 4 pixels

uint32_t u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

uint64_t u64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

void put32(std::vector<uint8_t>& b, size_t at, uint32_t v) { std::memcpy(b.data() + at, &v, 4); }
void put64(std::vector<uint8_t>& b, size_t at, uint64_t v) { std::memcpy(b.data() + at, &v, 8); }

std::string fmt(const char* f, unsigned long long a, unsigned long long b = 0) {
    char s[160];
    std::snprintf(s, sizeof s, f, a, b);
    return s;
}

}  // namespace

bool parse(const uint8_t* data, uint64_t size, Info& in, std::string& err) {
    in = Info{};
    if (size < 0x50 || std::memcmp(data, "DCIMG\0\0\0", 8) != 0) return err = "not a DCIMG file", false;
    in.version = u32(data + 8);
    if (in.version != kVersion) return err = fmt("DCIMG version 0x%llx not read (only 0x02000000)", in.version), false;
    in.sessions = int(u32(data + 0x20));
    const uint64_t s = u32(data + 0x28);
    if (in.sessions < 1 || s < 0x50 || s + 0x80 > size) return err = "DCIMG: no session", false;
    const uint8_t* h = data + s;
    in.declared = int(std::min<uint32_t>(u32(h + 0x3c), 0x7fffffffu));
    const uint32_t type = u32(h + 0x40), W = u32(h + 0x48), H = u32(h + 0x4c), row = u32(h + 0x50), image = u32(h + 0x54);
    if (type != 2) return err = fmt("DCIMG: pixel type %llu not read (only 16-bit)", type), false;
    if (W < 1 || H < 1 || W > 65536 || H > 65536) return err = fmt("DCIMG: size %llu x %llu out of range", W, H), false;
    if (row != W * 2 || uint64_t(image) != uint64_t(row) * H)
        return err = fmt("DCIMG: rows of %llu bytes, frames of %llu bytes not read (only unpadded 16-bit)", row, image), false;
    in.W = int(W), in.H = int(H), in.imageBytes = image;
    in.stride = u32(h + 0x74);
    in.footerBytes = u32(h + 0x7c);
    in.first = s + u64(h + 0x60);
    // The footer right after the pixels (footerAt): a layout with anything between them is refused
    if (in.stride != in.imageBytes + in.footerBytes || in.footerBytes < kFooterMin || in.stride % 2 || in.first % 2 || in.first < s + 0x80)
        return err = fmt("DCIMG: frames of %llu bytes with %llu-byte footers not read", in.stride, in.footerBytes), false;
    if (in.first > size || size - in.first < in.imageBytes + kFooterMin) return err = "DCIMG: no frame in the file", false;
    const uint64_t fit = (size - in.first - in.imageBytes - kFooterMin) / in.stride + 1;
    in.frames = int(std::min<uint64_t>(fit, uint64_t(in.declared)));
    if (in.frames < 1) return err = "DCIMG: no frame", false;
    // The mark's place: at a row's start, as the camera puts it; in the first of the first 8 frames that
    // has one (frame 0 alone missed a file whose first frame had none), and in another of them too when there is another
    // (pixels that happen to be 0, 65535, 0, 65535 are not taken for it).
    const int look = std::min(in.frames, 8);
    const auto markIn = [&](int k, uint64_t i) {
        const auto* px = reinterpret_cast<const uint16_t*>(data + in.first + uint64_t(k) * in.stride);
        return W >= 4 && px[i] == kMark[0] && px[i + 1] == kMark[1] && px[i + 2] == kMark[2] && px[i + 3] == kMark[3];
    };
    for (int k = 0; k < look && in.markAt < 0; ++k)
        for (uint64_t y = 0; y < H && in.markAt < 0; ++y) {
            const uint64_t i = y * W;
            if (!markIn(k, i)) continue;
            bool again = look == 1;
            for (int k2 = 0; k2 < look && !again; ++k2) again = k2 != k && markIn(k2, i);
            if (again) in.markAt = int64_t(i);
        }
    return true;
}

uint32_t frameCount(const uint8_t* data, const Info& in, int k) { return u32(data + footerAt(in, k)); }

double frameSeconds(const uint8_t* data, const Info& in, int k) {
    const uint8_t* f = data + footerAt(in, k);
    return double(u32(f + 4)) + double(u32(f + 8)) * 1e-6;
}

bool fix(uint8_t* mark, const uint8_t* footer) {
    if (std::memcmp(mark, kMark, 8) != 0) return false;
    std::memcpy(mark, footer + 12, 8);
    return true;
}

std::string text(const uint8_t* data, uint64_t size, const Info& in, uint64_t limit) {
    const uint64_t from = in.first + uint64_t(in.frames) * in.stride;
    if (from >= size) return "";
    const auto* b = reinterpret_cast<const char*>(data + from);
    const auto* e = b + std::min(size - from, limit);
    static const std::string key = "[ CAPTURE DEVICE ]";
    const char* at = std::search(b, e, std::boyer_moore_horspool_searcher(key.begin(), key.end()));
    if (at == e) return "";
    // Up to the next frame's text (it begins "Created by"), a NUL or 4 KB.
    const char* end = at;
    while (end < e && end - at < 4096 && *end && std::strncmp(end, "Created by", std::min<size_t>(10, size_t(e - end))) != 0) ++end;
    return std::string(at, end);
}

std::string value(const std::string& t, const std::string& name) {
    size_t at = 0;
    while ((at = t.find(name, at)) != std::string::npos) {
        size_t p = at + name.size();
        while (p < t.size() && t[p] == ' ') ++p;
        if (p < t.size() && t[p] == '=' && (at == 0 || t[at - 1] == ' ' || t[at - 1] == '\n')) {
            ++p;
            size_t q = t.find_first_of("\r\n", p);
            if (q == std::string::npos) q = t.size();
            std::string v = t.substr(p, q - p);
            v.erase(0, v.find_first_not_of(' '));
            v.erase(v.find_last_not_of(' ') + 1);
            return v;
        }
        at = p;
    }
    return "";
}

std::vector<uint8_t> writeFile(int W, int H, int frames, uint16_t (*px)(int, int, int), uint32_t t0, double dt, const std::string& txt) {
    const uint64_t s = 0x200, dataOff = 0x1400, image = uint64_t(W) * H * 2, footer = 0x200, stride = image + footer;
    const uint64_t first = s + dataOff, end = first + uint64_t(frames) * stride, size = end + 0x200 + txt.size();
    std::vector<uint8_t> b(size, 0);
    std::memcpy(b.data(), "DCIMG\0\0\0", 8);
    put32(b, 8, kVersion);
    put32(b, 0x20, 1), put32(b, 0x24, uint32_t(frames)), put32(b, 0x28, uint32_t(s));
    put64(b, 0x30, size), put64(b, 0x40, size);
    put64(b, s, size - s);
    put32(b, s + 0x3c, uint32_t(frames)), put32(b, s + 0x40, 2), put32(b, s + 0x44, 1);
    put32(b, s + 0x48, uint32_t(W)), put32(b, s + 0x4c, uint32_t(H)), put32(b, s + 0x50, uint32_t(W * 2)), put32(b, s + 0x54, uint32_t(image));
    put64(b, s + 0x60, dataOff);
    put32(b, s + 0x70, 1), put32(b, s + 0x74, uint32_t(stride)), put32(b, s + 0x7c, uint32_t(footer));
    for (int k = 0; k < frames; ++k) {
        const uint64_t f = first + uint64_t(k) * stride;
        auto* p = reinterpret_cast<uint16_t*>(b.data() + f);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) p[size_t(y) * W + x] = px(k, y, x);
        const double t = t0 + k * dt;
        put32(b, f + image, uint32_t(k));
        put32(b, f + image + 4, uint32_t(t));
        put32(b, f + image + 8, uint32_t((t - uint32_t(t)) * 1e6 + 0.5));
        std::memcpy(b.data() + f + image + 12, p, 8);
        std::memcpy(p, kMark, 8);
    }
    std::memcpy(b.data() + end + 0x200, txt.data(), txt.size());
    return b;
}

}  // namespace dcimg
