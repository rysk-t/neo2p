// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "plain_tiff.h"
#include "run_path.h"
#include <memory>

#include <io.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <vector>

namespace neo2p::core {

namespace {

constexpr size_t kDescriptionBytes = 512;  // NUL-padded, so that the first IFD keeps its size

void putLe(std::vector<uint8_t>& out, uint64_t v, size_t n) {
    for (size_t i = 0; i < n; ++i) out.push_back(uint8_t(v >> (8 * i)));
}

// ImageJ's description of the hyperstack (ij.io.TiffEncoder / FileSaver).
std::string description(const PlainTiffWriter::Layout& l) {
    const uint64_t n = uint64_t(l.channels) * uint64_t(l.slices) * uint64_t(l.frames);
    std::string d = "ImageJ=1.54f\nimages=" + std::to_string(n) + "\n";
    if (l.channels > 1) d += "channels=" + std::to_string(l.channels) + "\n";
    if (l.slices > 1) d += "slices=" + std::to_string(l.slices) + "\n";
    if (l.frames > 1) d += "frames=" + std::to_string(l.frames) + "\n";
    if ((l.channels > 1) + (l.slices > 1) + (l.frames > 1) > 1) d += "hyperstack=true\n";
    if (l.channels > 1) d += "mode=composite\n";
    d += "unit=micron\n";
    if (l.sliceUm > 0) {
        char b[48];
        std::snprintf(b, sizeof(b), "spacing=%.6g\n", l.sliceUm);
        d += b;
    }
    if (l.adZero >= 0) {  // read back by neo2p (a TIFF without session.json is otherwise taken as 0 V at 0)
        char b[48];
        std::snprintf(b, sizeof(b), "ad_zero=%.6g\n", l.adZero);
        d += b;
    }
    d += "loop=false\n";
    d.resize(kDescriptionBytes, '\0');
    return d;
}

// One IFD for file position `at`, followed by the values that do not fit in its entries.
std::vector<uint8_t> ifdBlock(bool big, uint64_t at, const PlainTiffWriter::Layout& l, uint64_t stripOffset,
                              const std::string* desc, uint64_t next) {
    struct Entry {
        uint16_t tag, type;
        uint64_t count;
        std::vector<uint8_t> value;  // little-endian
    };
    std::vector<Entry> es;
    auto num = [&](uint16_t tag, uint16_t type, uint64_t v, size_t bytes) {
        std::vector<uint8_t> b;
        putLe(b, v, bytes);
        es.push_back({tag, type, 1, b});
    };
    auto rational = [&](uint16_t tag, double perUm) {  // pixels per um
        const uint32_t den = 1000000;
        std::vector<uint8_t> b;
        putLe(b, uint32_t(std::llround(perUm * den)), 4);
        putLe(b, den, 4);
        es.push_back({tag, 5, 1, b});
    };
    const uint32_t W = uint32_t(l.width), H = uint32_t(l.height);
    num(256, 4, W, 4);  // ImageWidth
    num(257, 4, H, 4);  // ImageLength
    if (l.rgb) es.push_back({258, 3, 3, {8, 0, 8, 0, 8, 0}});  // BitsPerSample: 8, 8, 8
    else num(258, 3, 16, 2);
    num(259, 3, 1, 2);            // Compression: none
    num(262, 3, l.rgb ? 2 : 1, 2);  // Photometric: RGB, or black is zero
    if (desc) es.push_back({270, 2, desc->size(), std::vector<uint8_t>(desc->begin(), desc->end())});  // ImageDescription
    if (big) num(273, 16, stripOffset, 8);  // StripOffsets (LONG8)
    else num(273, 4, stripOffset, 4);
    num(277, 3, l.rgb ? 3 : 1, 2);  // SamplesPerPixel
    num(278, 4, H, 4);              // RowsPerStrip
    num(279, 4, uint64_t(W) * H * (l.rgb ? 3 : 2), 4);  // StripByteCounts
    rational(282, 1.0 / std::max(1e-6, l.umPerPxX));  // XResolution
    rational(283, 1.0 / std::max(1e-6, l.umPerPxY));  // YResolution
    if (l.rgb) num(284, 3, 1, 2);  // PlanarConfiguration: R G B together (the tags in order)
    num(296, 3, 1, 2);  // ResolutionUnit: none (the unit is in the description)
    if (desc && !l.software.empty()) {  // Software: the first IFD only, as the description
        std::vector<uint8_t> v(l.software.begin(), l.software.end());
        v.push_back(0);
        es.push_back({305, 2, v.size(), v});
    }
    if (!l.rgb) num(339, 3, l.signedValues ? 2 : 1, 2);  // SampleFormat: unsigned / signed

    const size_t entryBytes = big ? 20 : 12, countBytes = big ? 8 : 2, fit = big ? 8 : 4;
    const uint64_t ifdBytes = countBytes + es.size() * entryBytes + fit;
    std::vector<uint8_t> out, ext;
    putLe(out, es.size(), countBytes);
    for (const Entry& e : es) {
        putLe(out, e.tag, 2);
        putLe(out, e.type, 2);
        putLe(out, e.count, fit);
        if (e.value.size() <= fit) {
            out.insert(out.end(), e.value.begin(), e.value.end());
            out.resize(out.size() + fit - e.value.size(), 0);
        } else {
            putLe(out, at + ifdBytes + ext.size(), fit);
            ext.insert(ext.end(), e.value.begin(), e.value.end());
            if (ext.size() % 2) ext.push_back(0);
        }
    }
    putLe(out, next, fit);
    out.insert(out.end(), ext.begin(), ext.end());
    return out;
}

bool writeAt(FILE* f, uint64_t at, const void* data, size_t n) {
    return _fseeki64(f, int64_t(at), SEEK_SET) == 0 && std::fwrite(data, 1, n, f) == n;
}

}  // namespace

PlainTiffWriter::~PlainTiffWriter() {
    std::string err;
    close(l_.slices, err);
}

bool PlainTiffWriter::open(const std::filesystem::path& path, const Layout& l, std::string& err) {
    if (f_) return err = "TIFF already open", false;
    if (l.width <= 0 || l.height <= 0 || l.channels <= 0 || l.slices <= 0 || l.frames <= 0)
        return err = "TIFF: empty layout", false;
    l_ = l;
    if(!neo2p::checkRunFile(path,err))return false;
    path_ = neo2p::ioPath(path);
    pageBytes_ = uint64_t(l.width) * uint64_t(l.height) * (l.rgb ? 3 : 2);
    pages_ = uint64_t(l.channels) * uint64_t(l.slices) * uint64_t(l.frames);
    written_ = 0;
    // Classic unless the pixels and the IFDs would pass 4 GB.
    big_ = 4096 + pages_ * (pageBytes_ + 256) >= (uint64_t(1) << 32);
    headerBytes_ = big_ ? 16 : 8;
    const std::string desc = description(l_);
    const uint64_t ifd0Bytes = ifdBlock(big_, headerBytes_, l_, 0, &desc, 0).size();
    dataStart_ = (headerBytes_ + ifd0Bytes + 15) / 16 * 16;
    f_ = _wfopen(path_.wstring().c_str(), L"wb+");
    if (!f_) return err = "cannot create " + path.u8string(), false;
    std::vector<uint8_t> head = {'I', 'I'};
    if (big_) {
        putLe(head, 43, 2), putLe(head, 8, 2), putLe(head, 0, 2), putLe(head, headerBytes_, 8);
    } else {
        putLe(head, 42, 2), putLe(head, headerBytes_, 4);
    }
    const std::vector<uint8_t> ifd0 = ifdBlock(big_, headerBytes_, l_, dataStart_, &desc, 0);
    if (!writeAt(f_, 0, head.data(), head.size()) || !writeAt(f_, headerBytes_, ifd0.data(), ifd0.size())) {
        std::fclose(f_);
        f_ = nullptr;
        return err = "cannot write " + path.u8string(), false;
    }
    return true;
}

bool PlainTiffWriter::writePage(uint64_t index, const uint8_t* rgb, std::string& err) {
    return writePage(index, reinterpret_cast<const uint16_t*>(rgb), err);  // the bytes as they are (pageBytes_)
}

bool PlainTiffWriter::writePage(uint64_t index, const uint16_t* pixels, std::string& err) {
    if (!f_) return err = "TIFF not open", false;
    if (index >= pages_) return err = "TIFF page out of the layout", false;
    if (!writeAt(f_, pageOffset(index), pixels, size_t(pageBytes_))) return err = "write failed: " + path_.u8string(), false;
    ++written_;
    return true;
}

bool PlainTiffWriter::close(int slicesDone, std::string& err) try {
    if (!f_) return true;
    std::unique_ptr<FILE, decltype(&std::fclose)> file(f_, &std::fclose);
    f_ = nullptr;
    Layout fin = l_;
    if (l_.frames == 1) fin.slices = std::max(0, std::min(slicesDone, l_.slices));
    const uint64_t n = uint64_t(fin.channels) * uint64_t(fin.slices) * uint64_t(fin.frames);
    if (n == 0 || written_ == 0) {
        file.reset();
        std::error_code ec;
        neo2p::removeRunEntry(path_, ec);
        return true;
    }
    // IFDs 2 .. n after the pixels (the gaps of pages that never came read as zeros), then the first
    // again with the final description and the link to the second.
    bool ok = true;
    const uint64_t ifdAt = dataStart_ + n * pageBytes_;
    const uint64_t blockBytes = ifdBlock(big_, ifdAt, fin, 0, nullptr, 0).size();
    std::vector<uint8_t> all;
    for (uint64_t k = 1; k < n; ++k) {
        const uint64_t at = ifdAt + (k - 1) * blockBytes;
        const std::vector<uint8_t> b = ifdBlock(big_, at, fin, pageOffset(k), nullptr, k + 1 < n ? at + blockBytes : 0);
        all.insert(all.end(), b.begin(), b.end());
        if (all.size() >= (8u << 20) || k + 1 == n) {
            ok = ok && writeAt(file.get(), at + blockBytes - all.size(), all.data(), all.size());
            all.clear();
        }
    }
    const std::string desc = description(fin);
    const std::vector<uint8_t> ifd0 = ifdBlock(big_, headerBytes_, fin, dataStart_, &desc, n > 1 ? ifdAt : 0);
    ok = ok && writeAt(file.get(), headerBytes_, ifd0.data(), ifd0.size());
    ok = ok && std::fflush(file.get()) == 0;
    // A stack stopped early (one frame): nothing past its last IFD.
    ok = ok && _chsize_s(_fileno(file.get()), int64_t(ifdAt + (n - 1) * blockBytes)) == 0;
    ok = std::fclose(file.release()) == 0 && ok;
    if (!ok) err = "cannot finish " + path_.u8string();
    return ok;
} catch (const std::bad_alloc&) {
    err = "Out of memory";
    return false;
}

bool writeImageJTiff16(const std::filesystem::path& path, const int16_t* values, int width, int height, double umX,
                       double umY, int lo, int hi, const std::string& software, std::string& err) {
    const uint32_t W = uint32_t(width), H = uint32_t(height);
    char d[128];
    std::snprintf(d, sizeof(d), "ImageJ=1.54f\nimages=1\nunit=micron\nmin=%d\nmax=%d\n", lo, hi);
    std::string desc = d;
    desc.push_back('\0');
    std::string sw = software;
    sw.push_back('\0');
    const bool hasSw = !software.empty();
    const uint16_t nTags = hasSw ? 15 : 14;
    const uint32_t ifd = 8, descOff = ifd + 2 + nTags * 12 + 4;
    const uint32_t swOff = descOff + uint32_t((desc.size() + 1) & ~size_t(1));
    const uint32_t xresOff = swOff + (hasSw ? uint32_t((sw.size() + 1) & ~size_t(1)) : 0), yresOff = xresOff + 8,
                   dataOff = yresOff + 8;
    std::vector<uint8_t> b;
    auto u16 = [&](uint32_t v) { b.push_back(uint8_t(v & 0xFF)), b.push_back(uint8_t((v >> 8) & 0xFF)); };
    auto u32 = [&](uint32_t v) {
        for (int i = 0; i < 4; ++i) b.push_back(uint8_t((v >> (8 * i)) & 0xFF));
    };
    auto tag = [&](uint16_t id, uint16_t type, uint32_t count, uint32_t value) {  // type 2 ASCII, 3 SHORT, 4 LONG, 5 RATIONAL
        u16(id), u16(type), u32(count);
        if (type == 3) u16(value), u16(0);
        else u32(value);
    };
    b.push_back('I'), b.push_back('I'), u16(42), u32(ifd);
    u16(nTags);
    tag(256, 4, 1, W);                     // ImageWidth
    tag(257, 4, 1, H);                     // ImageLength
    tag(258, 3, 1, 16);                    // BitsPerSample
    tag(259, 3, 1, 1);                     // Compression: none
    tag(262, 3, 1, 1);                     // Photometric: black is zero
    tag(270, 2, uint32_t(desc.size()), descOff);  // ImageDescription (ImageJ)
    tag(273, 4, 1, dataOff);               // StripOffsets
    tag(277, 3, 1, 1);                     // SamplesPerPixel
    tag(278, 4, 1, H);                     // RowsPerStrip
    tag(279, 4, 1, W * H * 2);             // StripByteCounts
    tag(282, 5, 1, xresOff);               // XResolution (pixels per um)
    tag(283, 5, 1, yresOff);               // YResolution
    tag(296, 3, 1, 1);                     // ResolutionUnit: none (the unit is in the description)
    if (hasSw) tag(305, 2, uint32_t(sw.size()), swOff);  // Software
    tag(339, 3, 1, 1);                     // SampleFormat: unsigned
    u32(0);                                // no next IFD
    b.insert(b.end(), desc.begin(), desc.end());
    if (b.size() % 2) b.push_back(0);
    if (hasSw) {
        b.insert(b.end(), sw.begin(), sw.end());
        if (b.size() % 2) b.push_back(0);
    }
    const uint32_t den = 1000000;
    u32(uint32_t(std::lround(den / std::max(1e-3, umX)))), u32(den);
    u32(uint32_t(std::lround(den / std::max(1e-3, umY)))), u32(den);
    if (b.size() != dataOff) return err = "TIFF header size", false;
    std::vector<uint16_t> px(size_t(W) * H);
    for (size_t i = 0; i < px.size(); ++i) px[i] = uint16_t(std::max<int16_t>(0, values[i]));
    std::ofstream o(path, std::ios::binary);
    o.write(reinterpret_cast<const char*>(b.data()), std::streamsize(b.size()));
    o.write(reinterpret_cast<const char*>(px.data()), std::streamsize(px.size() * 2));
    if (!o) return err = "cannot write " + path.u8string(), false;
    return true;
}

}  // namespace neo2p::core
