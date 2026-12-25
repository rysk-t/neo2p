// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "finite_bits.h"
#include "recording.h"
#include "run_path.h"
#include "export_file.h"
#include "scan_correct.h"
#include "view_process.h"
#include <chrono>

#include <algorithm>
#ifndef _WIN32
#include <unistd.h>  // pread (readAt)
#endif
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <new>
#include <optional>
#include <regex>
#include <sstream>

#include "nd2.h"
#include "session.h"  // openEntry: a session's recordings (Entry::joined)
#include "roi.h"
#include "storage_kind.h"
#include "local_cache.h"
#include "text.h"

namespace neo2p::core::vproc {

namespace fs = std::filesystem;
using namespace detail;

bool parseConfig(const fs::path& file, ConfigInfo& c, std::string& err) {
    std::ifstream in(file, std::ios::binary);
    if (!in) return err = "Cannot read: " + u8(file), false;
    std::vector<std::string> lines;
    for (std::string l; std::getline(in, l);) {
        if (!l.empty() && l.back() == '\r') l.pop_back();
        lines.push_back(l);
    }
    for (size_t i = 0; i < lines.size(); ++i) {
        const std::string& l = lines[i];
        auto after = [&](char sep) { return l.substr(l.find(sep) + 1); };
        if (startsWith(l, "SignalChNum=")) c.signalCh = std::atoi(after('=').c_str());
        else if (startsWith(l, "AxisNum=")) c.axisNum = std::atoi(after('=').c_str());
        else if (startsWith(l, "RepeatNum=")) c.repeat = std::atoi(after('=').c_str());
        else if (startsWith(l, "Average number per image:")) c.average = std::atoi(after(':').c_str());
        else if (startsWith(l, "AD value for 0 volt:")) c.adZero = std::atof(after(':').c_str());
        else if (startsWith(l, "Axis, Size")) {
            for (int k = 0; k < c.axisNum && i + 1 < lines.size(); ++k) {
                int a = 0, n = 0;
                double r = 0, s = 0;
                if (std::sscanf(lines[i + 1].c_str(), "%d, %d, %lf, %lf", &a, &n, &r, &s) != 4) break;
                ++i;
                if (a >= 1 && a <= 3) c.size[a] = n, c.range[a] = r, c.step[a] = s;
            }
        } else if (startsWith(l, "FileDataOrderNum=") && i + 1 < lines.size()) {
            std::stringstream ss(lines[++i]);
            for (std::string v; std::getline(ss, v, ',');)
                if (v.find_first_not_of(" \t") != std::string::npos) c.order.push_back(std::atoi(v.c_str()));
        } else if (startsWith(l, "CH, MinV")) {
            int ch = 0;
            double a = 0, b = 0, d = 0;
            while (i + 1 < lines.size() && std::sscanf(lines[i + 1].c_str(), "%d, %lf, %lf, %lf", &ch, &a, &b, &d) == 4)
                ++i, ++c.adChannels, c.chIndex.push_back(ch);
        } else if (startsWith(l, "Record end:")) {
            int h = 0, m = 0;
            double s = 0;
            if (std::sscanf(l.c_str(), "Record end: %d h %d m %lf s", &h, &m, &s) == 3) c.recordS = h * 3600.0 + m * 60.0 + s;
        } else if (startsWith(l, "Objective lens:")) {
            c.objective = after(':');
        } else if (startsWith(l, "Motor stage condition") && i + 3 < lines.size()) {
            c.hasStage = std::sscanf(lines[i + 1].c_str(), "x: %lf", &c.stage[0]) == 1 &&
                         std::sscanf(lines[i + 2].c_str(), "y: %lf", &c.stage[1]) == 1 &&
                         std::sscanf(lines[i + 3].c_str(), "z: %lf", &c.stage[2]) == 1;
        }
    }
    if (c.signalCh < 1 || c.size[1] < 1 || c.size[2] < 1 || c.repeat < 1) return err = "Unknown Config layout: " + u8(file), false;
    if (c.order.size() < 3 || c.order[0] != kX || c.order[1] != kY)
        return err = "FileDataOrderNum must start with x, y (unsupported order): " + u8(file), false;
    return true;
}

// A TIFF's ScanImage metadata, SI.*: the Software tag's, else the description's; empty: none (ScanImage 4's are
// scanimage.SI4.*, not these). Not a text in JSON that has "SI." somewhere: ScanImage's own in JSON is made into these lines
// on reading (scanImageJson).
static std::string scanImageText(const TiffInfo& t) {
    for (const std::string* s : {&t.software, &t.description}) {
        const size_t a = s->find_first_not_of(" \t\r\n");
        if (a != std::string::npos && (*s)[a] != '{' && s->find("SI.") != std::string::npos) return *s;
    }
    return "";
}

// ScanImage's metadata in JSON as the lines it otherwise writes: "SI.hChannels.channelSave = [1 2]", rows after ";",
// text in ' ', an array of objects as name__1, name__2.
static void scanImageLines(const nlohmann::json& j, const std::string& name, std::string& out) {
    const auto value = [](const nlohmann::json& v) {
        if (v.is_null()) return std::string("[]");
        if (!v.is_string()) return v.dump();
        std::string s = v.get<std::string>();
        std::replace_if(s.begin(), s.end(), [](char c) { return c == '\r' || c == '\n'; }, ' ');
        return "'" + s + "'";
    };
    if (j.is_object()) {
        for (const auto& [key, v] : j.items()) scanImageLines(v, name + "." + key, out);
        return;
    }
    if (!j.is_array()) return void(out += name + " = " + value(j) + "\n");
    if (std::any_of(j.begin(), j.end(), [](const nlohmann::json& v) { return v.is_object(); })) {
        for (size_t k = 0; k < j.size(); ++k) scanImageLines(j[k], name + "__" + std::to_string(k + 1), out);
        return;
    }
    std::string list;
    for (size_t k = 0; k < j.size(); ++k) {
        if (k) list += j[k].is_array() ? ";" : " ";
        if (!j[k].is_array()) list += value(j[k]);
        else
            for (size_t i = 0; i < j[k].size(); ++i) list += (i ? " " : "") + value(j[k][i]);
    }
    out += name + " = [" + list + "]\n";
}
// A Software tag in JSON (a setting of ScanImage's; its documentation, "ScanImage BigTiff Specification"): made into SI.*
// lines. Left as it is when it is not ScanImage's. False: ScanImage's, but not to be read.
static bool scanImageJson(std::string& software, std::string& err) {
    const size_t a = software.find_first_not_of(" \t\r\n");
    if (a == std::string::npos || software[a] != '{') return true;
    nlohmann::json j;
    try {
        j = nlohmann::json::parse(software);
    } catch (const std::exception& e) {
        if (software.find("\"SI\"") == std::string::npos && software.find("\"hChannels\"") == std::string::npos) return true;
        return err = std::string("Cannot read this ScanImage TIFF's header, written in JSON (the Software tag): ") + e.what(), false;
    }
    const nlohmann::json* root = j.contains("SI") && j["SI"].is_object() ? &j["SI"] : j.contains("hChannels") && j["hChannels"].is_object() ? &j : nullptr;
    if (!root) return true;
    std::string lines;
    scanImageLines(*root, "SI", lines);
    if (tiffValue(lines, "SI.hChannels.channelSave").empty())
        return err = "Cannot read this ScanImage TIFF's header, written in JSON (the Software tag): it does not say which channels were saved (hChannels.channelSave)", false;
    software = std::move(lines);
    return true;
}

// The fields of a ScanImage frame at the start of its ImageDescription (name = value a line, or JSON's "name": value).
static TiffInfo::PageStamp pageStamp(const uint8_t* b, uint64_t n, uint64_t at, uint64_t length) {
    TiffInfo::PageStamp s;
    if (at >= n) return s;
    const std::string text(reinterpret_cast<const char*>(b + at), size_t(std::min<uint64_t>({length, n - at, 2048})));
    const auto field = [&](const char* name) {
        const size_t size = std::strlen(name);
        for (size_t p = 0; (p = text.find(name, p)) != std::string::npos; p += size) {
            if (p && !std::strchr("\r\n\"", text[p - 1])) continue;
            size_t q = p + size;
            while (q < text.size() && std::strchr(" \"", text[q])) ++q;
            if (q >= text.size() || (text[q] != '=' && text[q] != ':')) continue;
            char* end = nullptr;
            const double v = std::strtod(text.c_str() + q + 1, &end);
            return end != text.c_str() + q + 1 && v >= 0 && v < 1e15 ? v : -1.0;
        }
        return -1.0;
    };
    s.frame = field("frameNumbers"), s.inAcquisition = field("frameNumberAcquisition");
    s.acquisition = field("acquisitionNumbers"), s.seconds = field("frameTimestamps_sec");
    return s;
}

bool readTiff(const uint8_t* b, uint64_t n, TiffInfo& t, std::string& err, bool previewFloat) {
    // II: little-endian; MM: big-endian (ImageJ's own TIFFs; 2026-11-28), its numbers read with their bytes the other way.
    const bool be = n >= 2 && b[0] == 'M' && b[1] == 'M';
    auto u16 = [&](uint64_t o) -> uint64_t {
        return o + 2 <= n ? (be ? uint64_t(b[o]) << 8 | uint64_t(b[o + 1]) : uint64_t(b[o]) | uint64_t(b[o + 1]) << 8) : 0;
    };
    auto u32 = [&](uint64_t o) -> uint64_t { return o + 4 <= n ? (be ? u16(o) << 16 | u16(o + 2) : u16(o) | u16(o + 2) << 16) : 0; };
    auto u64 = [&](uint64_t o) -> uint64_t { return o + 8 <= n ? (be ? u32(o) << 32 | u32(o + 4) : u32(o) | u32(o + 4) << 32) : 0; };
    if (n < 16 || !((b[0] == 'I' && b[1] == 'I') || be)) return err = "Not a TIFF file", false;
    t.bigEndian = be;
    const bool big = u16(2) == 43;
    if (!big && u16(2) != 42) return err = "Not a TIFF file", false;
    const uint64_t entry = big ? 20 : 12, head = big ? 8 : 2, fit = big ? 8 : 4;
    auto typeBytes = [](uint64_t type) -> uint64_t {
        switch (type) {
        case 1: case 2: case 6: case 7: return 1;
        case 3: case 8: return 2;
        case 4: case 9: case 11: return 4;
        case 5: case 10: case 12: case 16: case 17: case 18: return 8;
        }
        return 0;
    };
    uint64_t ifd = big ? u64(8) : u32(4), pageBytes = 0;
    bool scanImage = false;  // the frames' own fields kept too (t.stamps)
    while (ifd && ifd + head <= n && t.pages.size() < 8000000) {
        const uint64_t count = big ? u64(ifd) : u16(ifd);
        if (ifd + head + count * entry + fit > n) {
            if (!t.pages.empty()) t.ended = fmt("The file is cut short: %zu pages are whole, the next is not. ", t.pages.size());
            break;
        }
        uint64_t W = 0, H = 0, bits = 0, comp = 1, spp = 1, sfmt = 1, predictor = 1, rowsPerStrip = 0;
        std::vector<uint64_t> offs, lens;
        uint64_t descAt = 0, descLen = 0;
        const bool first = t.pages.empty();
        for (uint64_t k = 0; k < count; ++k) {
            const uint64_t e = ifd + head + k * entry;
            const uint64_t tag = u16(e), type = u16(e + 2), cnt = big ? u64(e + 4) : u32(e + 4);
            const uint64_t field = e + (big ? 12 : 8);
            const uint64_t at = typeBytes(type) * cnt <= fit ? field : (big ? u64(field) : u32(field));
            auto value = [&](uint64_t i) -> uint64_t {
                switch (type) {
                case 3: return u16(at + 2 * i);
                case 4: return u32(at + 4 * i);
                case 16: return u64(at + 8 * i);
                }
                return 0;
            };
            auto text = [&] {
                std::string v;
                if (at < n) v.assign(reinterpret_cast<const char*>(b + at), size_t(std::min<uint64_t>(cnt, n - at)));
                while (!v.empty() && v.back() == '\0') v.pop_back();
                return v;
            };
            switch (tag) {
            case 256: W = value(0); break;
            case 257: H = value(0); break;
            case 258: bits = value(0); break;
            case 259: comp = value(0); break;
            case 277: spp = value(0); break;
            case 339: sfmt = value(0); break;
            case 317: predictor = value(0); break;
            case 278: rowsPerStrip = value(0); break;
            case 273: for (uint64_t i = 0; i < cnt && i < 100000; ++i) offs.push_back(value(i)); break;
            case 279: for (uint64_t i = 0; i < cnt && i < 100000; ++i) lens.push_back(value(i)); break;
            case 270: descAt = at, descLen = cnt; if (first) t.description = text(); break;
            case 305: if (first) t.software = text(); break;
            case 282: if (first && u32(at + 4)) t.res[0] = double(u32(at)) / double(u32(at + 4)); break;
            case 283: if (first && u32(at + 4)) t.res[1] = double(u32(at)) / double(u32(at + 4)); break;
            case 296: if (first) t.resUnit = int(value(0)); break;
            }
        }
        if (first && !scanImageJson(t.software, err)) return false;
        if (first) scanImage = !scanImageText(t).empty();
        const uint64_t next = big ? u64(ifd + head + count * entry) : u32(ifd + head + count * entry);
        // PackBits (32773) as well as none (1), not for an external preview TIFF (read page by page from the file)
        const bool packBits = comp == 32773 && !previewFloat;
        if (first) {
            if (!((bits == 16 && sfmt != 3) || (previewFloat && bits == 32 && sfmt == 3)) || !(comp == 1 || packBits) || spp != 1)
                return err = fmt("Only uncompressed or PackBits 16-bit integer, 1-sample TIFFs can be read (this one: %llu bit, compression %llu, %llu samples)",
                                 (unsigned long long)bits, (unsigned long long)comp, (unsigned long long)spp),
                       false;
            if (packBits && predictor != 1) return err = fmt("PackBits TIFF with a predictor (%llu): not read", (unsigned long long)predictor), false;
            if (!W || !H) return err = "TIFF has no image dimensions", false;
            t.W = int(W), t.H = int(H), t.sampleFormat = int(sfmt);
            t.bits = int(bits);
            t.compression = int(comp);
            pageBytes = W * H * (bits/8);
        } else if (W != uint64_t(t.W) || H != uint64_t(t.H)) {
            t.ended = fmt("Page %zu is of another size (%llu x %llu px, not %d x %d): the stack ends before it. ", t.pages.size() + 1,
                          (unsigned long long)W, (unsigned long long)H, t.W, t.H);
            break;  // another image (a thumbnail): the stack ends here
        } else if (!previewFloat) {
            // A page of the same size stored otherwise (compressed differently, other bits, samples or a predictor; a
            // page that omits BitsPerSample is 1 bit, as TIFF 6.0 says, unless its uncompressed bytes are a 16-bit
            // page's): the stack ends before it, said in the note
            uint64_t bytes = 0;
            for (uint64_t len : lens) bytes += len;
            const uint64_t b = bits ? bits : (comp == 1 && bytes == pageBytes ? uint64_t(t.bits) : 1);
            if (comp != uint64_t(t.compression) || b != uint64_t(t.bits) || spp != 1 || predictor != 1 ||
                sfmt != uint64_t(t.sampleFormat)) {
                t.cut = fmt("TIFF page %zu stored otherwise than the first (compression %llu, %llu bits): the stack ends before it. ",
                            t.pages.size() + 1, (unsigned long long)comp, (unsigned long long)b);
                t.stopped = true;
                break;
            }
        }
        if (t.compression == 32773) {  // its strips anywhere in the file, each decoded on reading
            const uint64_t rps = rowsPerStrip && rowsPerStrip < uint64_t(t.H) ? rowsPerStrip : uint64_t(t.H);
            bool inside = !offs.empty() && offs.size() == lens.size() && offs.size() == (uint64_t(t.H) + rps - 1) / rps;
            std::vector<std::pair<uint64_t, uint64_t>> s;
            for (size_t i = 0; inside && i < offs.size(); ++i) {
                inside = offs[i] < n && lens[i] <= n - offs[i];
                s.emplace_back(offs[i], lens[i]);
            }
            if (!inside) return err = fmt("PackBits TIFF page %zu: strips outside the file or not one a %llu rows", t.pages.size() + 1,
                                          (unsigned long long)rps), false;
            t.pages.push_back(offs[0]);
            t.rowsPerStrip.push_back(int(rps));
            t.strips.push_back(std::move(s));
            t.ifds.push_back(ifd);
            if (scanImage) t.stamps.push_back(pageStamp(b, n, descAt, descLen));
            ifd = next;
            continue;
        }
        bool together = !offs.empty() && offs.size() == lens.size();
        for (size_t i = 0; together && i + 1 < offs.size(); ++i) together = offs[i + 1] == offs[i] + lens[i];
        if (previewFloat) {
            uint64_t bytes = 0;
            for (uint64_t len : lens) bytes += len;
            if (bits != uint64_t(t.bits) || sfmt != uint64_t(t.sampleFormat) || comp != 1 || spp != 1 || bytes != pageBytes)
                return err = "External TIFF pages must have matching size and uncompressed sample format", false;
        }
        if (!together || offs[0] + pageBytes > n) {
            if (first) return err = "TIFF pixel data is not contiguous (unsupported layout)", false;
            t.stopped = true;
            t.ended = !together ? fmt("Page %zu's pixels are not in one piece: the stack ends before it. ", t.pages.size() + 1)
                                : fmt("The file is cut short: %zu pages are whole, the next is not. ", t.pages.size());
            break;
        }
        t.oddPages = t.oddPages || offs[0] % 2;  // (read through a copy: Recording::openTiff)
        t.pages.push_back(offs[0]);
        t.ifds.push_back(ifd);
        if (scanImage) t.stamps.push_back(pageStamp(b, n, descAt, descLen));
        ifd = next;
    }
    if (t.pages.empty()) return err = "No pages in the TIFF", false;
    if (ifd && ifd + head > n) t.ended = fmt("The file is cut short: %zu pages are whole, the next is not. ", t.pages.size());
    if (t.compression == 32773) {  // a page is known by its first strip: two pages sharing one are not read
        std::vector<uint64_t> first = t.pages;
        std::sort(first.begin(), first.end());
        if (std::adjacent_find(first.begin(), first.end()) != first.end())
            return err = "PackBits TIFF pages sharing their first strip: not read", false;
    }
    return true;
}

size_t unpackBits(const uint8_t* src, size_t n, uint8_t* dst, size_t room) {
    // Each run starts with a byte h: 0 .. 127 the next h + 1 bytes as they are, -127 .. -1 the next byte 1 - h times,
    // -128 nothing (the TIFF 6.0 specification, section 9).
    size_t i = 0, o = 0;
    while (i < n && o < room) {
        const int h = int(int8_t(src[i++]));
        if (h >= 0) {
            const size_t c = std::min({size_t(h) + 1, n - i, room - o});
            if (dst) std::memcpy(dst + o, src + i, c);
            i += size_t(h) + 1, o += c;
        } else if (h != -128) {
            if (i >= n) break;
            const size_t c = std::min(size_t(1 - h), room - o);
            if (dst) std::memset(dst + o, src[i], c);
            ++i;
            o += c;
        }
    }
    return o;
}

std::string tiffValue(const std::string& text, const std::string& key) {
    for (size_t p = 0; (p = text.find(key, p)) != std::string::npos; p += key.size()) {
        if (p && text[p - 1] != '\n') continue;
        size_t q = p + key.size();
        while (q < text.size() && text[q] == ' ') ++q;
        if (q >= text.size() || text[q] != '=') continue;
        for (++q; q < text.size() && text[q] == ' ';) ++q;
        const size_t e = text.find_first_of("\r\n", q);
        return text.substr(q, e == std::string::npos ? std::string::npos : e - q);
    }
    return "";
}

namespace {

int intOf(const std::string& v, int def) { return v.empty() ? def : std::atoi(v.c_str()); }

// The channels a ScanImage TIFF saves (its SI.* metadata), numbered from 1.
std::vector<int> savedChannels(const std::string& si) {
    std::vector<int> saved;
    std::string list = tiffValue(si, "SI.hChannels.channelSave");
    for (char& ch : list)
        if (ch == '[' || ch == ']' || ch == ';' || ch == ',') ch = ' ';
    std::stringstream ss(list);
    for (int v; ss >> v;) saved.push_back(v);
    return saved;
}

// A true or false of a ScanImage header, which may be written 1 or 0 too (its JSON's; laserGate = 0 in a line of ScanImage
// 2021's). Nothing: neither, or not there.
std::optional<bool> flagOf(const std::string& v) {
    if (v == "true" || v == "1") return true;
    if (v == "false" || v == "0") return false;
    return std::nullopt;
}
// Those of a list ("[true false]", "[1;0]"); one that is neither counts as false.
std::vector<bool> flagsOf(std::string list) {
    for (char& ch : list)
        if (ch == '[' || ch == ']' || ch == ';' || ch == ',') ch = ' ';
    std::vector<bool> flags;
    std::stringstream ss(list);
    for (std::string v; ss >> v;) flags.push_back(flagOf(v).value_or(false));
    return flags;
}

// Which channels a ScanImage TIFF has its offset subtracted from (SI.hChannels.channelSubtractOffset: a true or false per
// channel, from channel 1; the channels saved are fewer).
struct OffsetSubtracted {
    bool any = false;    // from a channel, saved or not
    bool saved = false;  // from a channel saved
    bool all = false;    // from each channel saved (no channelSave: from each channel)
};
OffsetSubtracted offsetSubtracted(const std::string& si) {
    const std::vector<bool> flag = flagsOf(tiffValue(si, "SI.hChannels.channelSubtractOffset"));
    std::vector<int> channels = savedChannels(si);
    if (channels.empty())
        for (size_t i = 0; i < flag.size(); ++i) channels.push_back(int(i) + 1);
    OffsetSubtracted o;
    o.any = std::find(flag.begin(), flag.end(), true) != flag.end();
    o.all = !channels.empty();
    for (int c : channels) {
        const bool on = c >= 1 && size_t(c) <= flag.size() && flag[size_t(c) - 1];
        o.saved = o.saved || on, o.all = o.all && on;
    }
    return o;
}

// The numbers of a ScanImage list ("[560 590]", "[560;590]", "560") and its rows (one unless ";"); false: not numbers,
// or rows of different lengths.
bool numberList(const std::string& text, std::vector<double>& values, size_t& rows) {
    values.clear(), rows = 0;
    size_t a = text.find_first_not_of(" \t"), b = text.find_last_not_of(" \t");
    if (a == std::string::npos) return false;
    if (text[a] == '[') {
        if (text[b] != ']' || b <= a) return false;
        ++a, --b;
    }
    std::stringstream lines(text.substr(a, b + 1 - a));
    size_t columns = 0;
    for (std::string line; std::getline(lines, line, ';'); ++rows) {
        std::replace(line.begin(), line.end(), ',', ' ');
        std::stringstream ss(line);
        size_t n = 0;
        for (std::string v; ss >> v; ++n) {
            char* end = nullptr;
            const double x = std::strtod(v.c_str(), &end);
            if (*end || !std::isfinite(x)) return false;
            values.push_back(x);
        }
        if (!n || (rows && n != columns)) return false;
        columns = n;
    }
    return rows > 0;
}

// A ScanImage count: a whole number from 1; 0: not given, or not one.
int countOf(const std::string& si, const char* key) {
    std::vector<double> v;
    size_t rows = 0;
    if (!numberList(tiffValue(si, key), v, rows) || v.size() != 1 || v[0] < 1 || v[0] > 1e6 || v[0] != std::floor(v[0])) return 0;
    return int(v[0]);
}

// Whether the channels a ScanImage TIFF saves (two or more) are one input split by time after the laser pulse
// (SI.hScan2D.virtualChannelSettings__<channel number>): the same source, laserGate on, no two laserFilterWindows with a
// sample in common (their ends counted in). Two PMTs have a source each.
bool timeGated(const std::string& si) {
    const std::vector<int> saved = savedChannels(si);
    if (saved.size() < 2) return false;
    std::string source;
    std::vector<std::array<double, 2>> windows;
    for (int channel : saved) {
        const std::string key = fmt("SI.hScan2D.virtualChannelSettings__%d.", channel);
        const std::string from = tiffValue(si, key + "source"), gate = tiffValue(si, key + "laserGate");
        std::vector<double> w;
        size_t rows = 0;
        if (from.empty() || from == "''" || (!source.empty() && from != source) || !flagOf(gate).value_or(false)) return false;
        if (!numberList(tiffValue(si, key + "laserFilterWindow"), w, rows) || w.size() != 2 || w[1] <= w[0]) return false;
        source = from;
        windows.push_back({w[0], w[1]});
    }
    std::sort(windows.begin(), windows.end());
    for (size_t i = 1; i < windows.size(); ++i)
        if (windows[i][0] <= windows[i - 1][1]) return false;
    return true;
}

// How a ScanImage TIFF's frames (each its channels' pages) follow one another: the frames of a slice, the slices, then a
// fast-Z volume's flyback frames, which are saved too (ScanImage's documentation, "Opening ScanImage Tiffs in ImageJ and
// Fiji": actualNumSlices z positions per volume, numFramesPerVolumeWithFlyback images per channel in each).
struct SliceOrder {
    int slices = 1;      // z positions per volume
    int frames = 1;      // at each, one after another
    int volume = 1;      // frames per volume, flyback's too (fast Z)
    bool changed = false;  // from numSlices slices and a fast-Z frame at each, all that was read before 2026-12-22
    double step = 0;     // between the slices [um]; 0: not evenly spaced
    std::string note;
};
// numSlices is the number set for evenly spaced slices: it stays as it was when the positions are given one by one
// (stackDefinition = 'arbitrary'; seen in a recording: 15 there, 2 positions recorded). So the slices are
// actualNumSlices, or the positions in zs; numSlices only where neither says (ScanImage before them) and the positions
// were not given one by one. arbitraryZs is not looked at: it stays after an evenly spaced stack, and its columns are
// the actuators.
bool sliceOrder(const std::string& si, bool fastZ, SliceOrder& o, std::string& err) {
    o = {};
    const std::string definition = tiffValue(si, "SI.hStackManager.stackDefinition");
    const bool arbitrary = definition.find("arbitrary") != std::string::npos;
    const int set = std::max(1, intOf(tiffValue(si, "SI.hStackManager.numSlices"), 1));
    const int actual = countOf(si, "SI.hStackManager.actualNumSlices");
    std::vector<double> zs;
    size_t rows = 0;
    const bool listed = numberList(tiffValue(si, "SI.hStackManager.zs"), zs, rows);
    const size_t at = !listed ? 0 : rows > 1 ? rows : zs.size();  // positions: a row each, or all in one row
    const auto said = [&] {
        return "actualNumSlices = " + tiffValue(si, "SI.hStackManager.actualNumSlices").substr(0, 32) + ", zs = " +
               tiffValue(si, "SI.hStackManager.zs").substr(0, 64) + ", numSlices = " + tiffValue(si, "SI.hStackManager.numSlices").substr(0, 32);
    };
    const bool agree = !actual || !at || size_t(actual) == at;
    if (arbitrary) {
        if (!agree || (!actual && !at) || at > 1000000)
            return err = "Cannot read a ScanImage TIFF whose slices are not known (stackDefinition = " + definition.substr(0, 32) + ", " + said() + ")", false;
        o.slices = actual ? actual : int(at);
        if (o.slices != set) o.note += fmt("ScanImage's Z positions given one by one: %d slices (numSlices = %d not used). ", o.slices, set);
    } else {
        o.slices = actual && agree ? actual : set;
        if (!agree || o.slices != set) o.note += fmt("%d slices (%s). ", o.slices, said().c_str());
    }
    // The spacing: numSlices's own, or the positions' where they are evenly spaced
    o.step = std::atof(tiffValue(si, "SI.hStackManager.stackZStepSize").c_str());
    if (arbitrary) {
        o.step = 0;
        if (at > 1) {
            const size_t columns = zs.size() / rows, stride = rows > 1 ? columns : 1;
            const double d = zs[stride] - zs[0];
            bool even = d != 0;
            for (size_t k = 1; k < at; ++k) even = even && std::fabs(zs[k * stride] - zs[(k - 1) * stride] - d) <= 1e-3 * std::fabs(d);
            if (even) o.step = std::fabs(d);
        }
    }
    o.changed = o.slices != set;
    const int perSlice = std::max(1, intOf(tiffValue(si, "SI.hStackManager.framesPerSlice"), 1));
    if (!fastZ) return o.frames = perSlice, true;
    if (o.slices == 1) return true;
    // A fast-Z volume. framesPerSlice counts only where the volume's own count has it (a time series leaves its frames
    // there). Without these counts (ScanImage before them): one frame per slice, no flyback.
    o.volume = o.slices;
    const int volume = countOf(si, "SI.hStackManager.numFramesPerVolume"), whole = countOf(si, "SI.hStackManager.numFramesPerVolumeWithFlyback");
    if (!volume && !whole) return true;
    const bool several = volume && volume == int64_t(o.slices) * perSlice;
    if ((!several && volume != o.slices && (volume || perSlice > 1)) || (whole && whole < std::max(volume, o.slices))) {
        const std::string counts = fmt("%d slices, framesPerSlice = %d, numFramesPerVolume = %d, numFramesPerVolumeWithFlyback = %d", o.slices, perSlice, volume, whole);
        if (arbitrary) return err = "Cannot read a ScanImage TIFF whose volumes are not known (" + counts + ")", false;
        return o.note += "The volume's frame counts do not agree (" + counts + "): read as one frame per slice. ", true;
    }
    if (several) o.frames = perSlice, o.volume = volume;
    o.volume = std::max(o.volume, whole);
    o.changed = o.changed || o.volume != o.slices;
    return true;
}

// How far a ScanImage frame's number goes on from one saved frame to the next when every frame is there: 1, or
// logAverageFactor where the numbers are the scanned frames' and not the averaged ones'.
int frameStep(const std::string& si, const std::vector<TiffInfo::PageStamp>& frames) {
    const int averaged = countOf(si, "SI.hScan2D.logAverageFactor");
    if (averaged <= 1) return 1;
    size_t steps = 0, all = 0;
    for (size_t k = 1; k < frames.size(); ++k)
        if (frames[k].frame >= 0 && frames[k - 1].frame >= 0) ++all, steps += frames[k].frame == frames[k - 1].frame + averaged;
    return steps * 2 > all ? averaged : 1;
}
// A ScanImage frame's own number: frameNumbers count from 1 through the files of one acquisition; a later acquisition starts
// a volume of its own, so frameNumberAcquisition there. -1: no number (a later acquisition's frameNumbers alone do not say
// where it started).
double numberInAcquisition(const TiffInfo::PageStamp& s) { return s.acquisition > 1 ? s.inAcquisition : s.frame; }
// How a recording's frames are numbered: how far from one to the next (frameStep), and the first number of each count: 1,
// as ScanImage's, or 0 where a frame has that number.
struct Numbering {
    int step = 1;
    double frame = 1, inAcquisition = 1;
    Numbering(int step, const std::vector<TiffInfo::PageStamp>& frames) : step(step) {
        for (const TiffInfo::PageStamp& s : frames) {
            if (s.frame == 0) frame = 0;
            if (s.inAcquisition == 0) inAcquisition = 0;
        }
    }
    // How many frames of its acquisition were before it (-1: no number), and which of its volume it is by that, from 0
    int64_t before(const TiffInfo::PageStamp& s) const {
        const double number = numberInAcquisition(s);
        return number < 0 ? -1 : int64_t(number - (s.acquisition > 1 ? inAcquisition : frame)) / step;
    }
    int place(const TiffInfo::PageStamp& s, int volume) const {
        const int64_t n = before(s);
        return n < 0 ? -1 : int(n % volume);
    }
};

// The frames a ScanImage acquisition numbered that are not in the file, said ("": every number is there).
std::string missingFrames(const std::vector<TiffInfo::PageStamp>& frames, int step) {
    double missing = 0, from = 0, to = 0;
    size_t places = 0;
    const double every = frames.size() > 2 ? (frames[1].frame - frames[0].frame) / step : 0;
    bool regular = every > 1 && frames[0].frame >= 0;
    for (size_t k = 1; regular && k < frames.size(); ++k) regular = (frames[k].frame - frames[k - 1].frame) / step == every;
    if (regular) return fmt("Only one of every %.0f frames is in the file by their numbers (frameNumbers). ", every);
    for (size_t k = 1, last = 0; k < frames.size(); ++k) {  // last: the numbered frame before (those between have none)
        const TiffInfo::PageStamp &a = frames[last], &b = frames[k];
        if (b.frame < 0) continue;
        const double apart = double(k - last);
        last = k;
        if (a.frame < 0 || a.acquisition != b.acquisition || b.frame <= a.frame + step * apart) continue;
        if (!places++) from = a.frame, to = b.frame;
        missing += std::ceil((b.frame - a.frame) / step) - apart;
    }
    if (!places) return "";
    return fmt("%.0f frames are missing by their numbers (frameNumbers), in %zu place(s), first between %.0f and %.0f: the frames after are earlier in time than they were. ",
               missing, places, from, to);
}

// The steps per second of a ScanImage time series: frames[lead], frames[lead + volume], ... start its volumes (volume 1:
// its frames), `each` steps in each. The header's rate only where it holds as it is: a step a volume, no frames averaged
// into one when saved, no frame number left out, and the frames' own times (where given) within 1 %. Else the usual
// interval between those times, when 9 of 10 are within 5 % of it; else none (0). None too where the frames are of several
// acquisitions and no two of one acquisition can be timed (a frame or a volume per trigger): the time from one trigger to
// the next is not in the header (a review, 2026-12-23).
// stated, timed: the header's rate where it holds but for the times, and the times' own, each 0 if none.
double scanImageRate(const std::string& si, const std::vector<TiffInfo::PageStamp>& frames, size_t lead, int volume, int each, std::string& from,
                     double& stated, double& timed) {
    stated = timed = 0;
    const char* key = volume > 1 ? "SI.hRoiManager.scanVolumeRate" : "SI.hRoiManager.scanFrameRate";
    const double header = std::atof(tiffValue(si, key).c_str());
    bool whole = each == 1 && std::atof(tiffValue(si, "SI.hScan2D.logAverageFactor").c_str()) <= 1;
    for (size_t k = 1; k < frames.size(); ++k)
        if (frames[k].frame >= 0 && frames[k - 1].frame >= 0 && frames[k].acquisition == frames[k - 1].acquisition)
            whole = whole && frames[k].frame == frames[k - 1].frame + 1;
    std::vector<double> steps;
    for (size_t k = lead; k + size_t(volume) < frames.size(); k += size_t(volume)) {
        const TiffInfo::PageStamp &a = frames[k], &b = frames[k + size_t(volume)];
        if (a.seconds >= 0 && b.seconds >= 0 && a.acquisition == b.acquisition) steps.push_back(b.seconds - a.seconds);
    }
    bool uneven = false;
    if (!steps.empty()) {
        std::vector<double> s = steps;
        std::nth_element(s.begin(), s.begin() + std::ptrdiff_t(s.size() / 2), s.end());
        const double usual = s[s.size() / 2];
        const auto steady = std::count_if(steps.begin(), steps.end(), [&](double v) { return std::fabs(v - usual) <= .05 * usual; });
        if (usual > 0 && size_t(steady) * 10 >= steps.size() * 9) timed = each / usual;
        else uneven = usual > 0;
    }
    if (timed <= 0) {
        double first = -1;  // the first acquisition's number
        for (size_t k = lead; k < frames.size(); ++k) {
            if (frames[k].acquisition < 0) continue;
            if (first < 0) first = frames[k].acquisition;
            else if (frames[k].acquisition != first) return 0;
        }
    }
    if (whole && !uneven && header > 0 && header < 1e6) stated = header;
    if (stated > 0 && (timed <= 0 || std::fabs(timed - header) <= .01 * header))
        return from = std::string("ScanImage ") + key, header;
    if (timed > 0) return from = "ScanImage frameTimestamps_sec", timed;
    return 0;
}

// A Snap's TIFFs: <time>_<prefix>[_path<n>]_ch<n>[-delayed].tif.
const std::regex& snapNameRe() {
    static const std::regex re("^(.*?)(_path([0-9]+))?_ch([0-9]+)(-delayed)?$");
    return re;
}
// A Snap's channels from the names alone, when snap.json does not give them (lost or not readable).
// Names from 2026-10-23 count from 0 (ch0, ch0-delayed), older ones from 1 (ch1,
// ch2): a Snap with a ch0 or a -delayed name is a new one. Its detector number (from 1, as snap.json's)
// is then the place in Ch0, Ch0 delayed, Ch1, Ch1 delayed with delayed names (time-multiplex), else the
// PMT's number + 1; its colour place as the acquisition software's (the PMTs, then their delayed copies).
struct SnapNames {
    bool fromZero = false, delayed = false;
    void see(int no, bool del) { fromZero = fromZero || no == 0 || del, delayed = delayed || del; }
    int detector(int no, bool del) const { return !fromZero ? no : delayed ? 2 * no + (del ? 1 : 0) + 1 : no + 1; }
    std::string label(int no, bool del) const { return fmt("Ch%d%s", fromZero ? no : no - 1, del ? " delayed" : ""); }
    int colourPlace(int no, bool del) const { return fromZero ? (del ? 2 + no : no) : no - 1; }
};

}  // namespace

Recording::~Recording() {
    if (footers_) {  // its footers' thread stopped, not waited for (its own view; a footer's read may be slow)
        footers_->stop = true;
        if (footers_->th.joinable()) footers_->th.detach();
    }
    for (Part& p : parts) {
        if (p.data) UnmapViewOfFile(p.data);
        if (p.map) CloseHandle(p.map);
        if (p.file != INVALID_HANDLE_VALUE) CloseHandle(p.file);
    }
    for (Mapped& m : mapped_) {
        if (m.cow) UnmapViewOfFile(m.cow);
        if (m.data) UnmapViewOfFile(m.data);
        if (m.map) CloseHandle(m.map);
        if (m.file != INVALID_HANDLE_VALUE) CloseHandle(m.file);
    }
}

Recording::Unpack::~Unpack() {
    if (data) UnmapViewOfFile(data);
    if (map) CloseHandle(map);
    if (file != INVALID_HANDLE_VALUE) CloseHandle(file);  // deleted on close
}

bool Recording::open(const std::vector<fs::path>& configs, const fs::path& sessionFile, std::string& err) {
    rigColours = true;
    for (size_t k = 0; k < configs.size(); ++k) {
        ConfigInfo c;
        if (!parseConfig(configs[k], c, err)) return false;
        if (k == 0) {
            cfg = c;
            joinCode = std::find(c.order.begin(), c.order.end(), int(kZ)) != c.order.end() ? kZ : kT;
        } else if (c.size[1] != cfg.size[1] || c.size[2] != cfg.size[2] || c.signalCh != cfg.signalCh || c.order != cfg.order) {
            return err = "Split geometry mismatch: " + u8(configs[k]), false;
        }
        parts.emplace_back();
        Part& p = parts.back();
        p.config = configs[k];
        std::string name = configs[k].filename().u8string();
        name = name.substr(7, name.size() - 7 - 4);  // Config_<name>.txt
        p.dat = configs[k].parent_path() / fs::u8path(name + ".dat");
        uint64_t s = 1;
        for (int code : c.order) p.stride[code] = s, s *= uint64_t(std::max(1, c.sizeOf(code)));
        p.count = c.sizeOf(joinCode);
        if (!map(p, err)) return false;
        // A file shorter than its Config (a recording cut short): only whole units of the
        // outermost axis, if the parts follow one another along it.
        if (p.values < s) {
            const int outer = c.order.back();
            const uint64_t unit = s / uint64_t(std::max(1, c.sizeOf(outer)));
            const int have = int(p.values / unit);
            note += fmt("%s: shorter than Config (%d / %d). ", p.dat.filename().u8string().c_str(), have, c.sizeOf(outer));
            if (outer == joinCode) p.count = have;
        }
    }
    W = cfg.size[1], H = cfg.size[2], C = cfg.signalCh;
    int total = 0;
    for (const Part& p : parts) total += p.count;
    if (joinCode == kZ) Z = total, T = std::max(1, cfg.repeat);
    else T = total, Z = cfg.axisNum >= 3 ? std::max(1, cfg.size[3]) : 1;
    adCh = cfg.adChannels > 0 && C % cfg.adChannels == 0 ? cfg.adChannels : C;
    if (int(cfg.chIndex.size()) == adCh)
        for (int i : cfg.chIndex) chNo.push_back(i + 1);
    readSession(sessionFile, false);
    planes = C / adCh;
    defaultChannelNumbers();
    readFilled(sessionFile);
    return true;
}

bool Recording::openTiff(const std::vector<fs::path>& paths, const std::vector<std::array<int, 2>>& roles,
                         const fs::path& sessionFile, std::string& err, OpenProgress* prog) {
    tiff = true;
    joinCode = kT;
    std::vector<TiffInfo> info;
    if (prog && paths.size() > 1) prog->total = int(paths.size());
    for (const fs::path& path : paths) {
        if (prog) prog->done = int(info.size());
        Mapped m;
        m.path = path;
        const bool ok = mapFile(m, err);
        mapped_.push_back(m);
        if (!ok) return false;
        TiffInfo t;
        if (!readTiff(m.data, m.size, t, err)) return err = u8(path.filename()) + ": " + err, false;
        if (!t.cut.empty()) note += u8(path.filename()) + ": " + t.cut;
        if (!info.empty() && (t.W != info[0].W || t.H != info[0].H)) return err = "TIFF size mismatch: " + u8(path.filename()), false;
        if (!info.empty() && t.bigEndian != info[0].bigEndian) return err = "TIFF byte order mismatch (II and MM): " + u8(path.filename()), false;
        if (!info.empty() && t.compression != info[0].compression)
            return err = "TIFF compression mismatch (uncompressed and PackBits): " + u8(path.filename()), false;
        mapped_.back().pages = t.pages, mapped_.back().ifds = t.ifds;
        info.push_back(std::move(t));
    }
    const TiffInfo& t0 = info[0];
    W = t0.W, H = t0.H;
    const std::string& desc = t0.description;
    const std::string si = scanImageText(t0);
    // ScanImage 4's TIFFs (scanimage.SI4.* in the description; a public recording: int16, values below
    // 0 V too): its pages as time, one channel; read signed, as the values are (below).
    const bool si4 = si.empty() && t0.description.find("scanimage.SI4.") != std::string::npos;
    if (si4)
        for (const TiffInfo& t : info) scanImage4Descriptions.push_back(t.description);
    const bool imagej = startsWith(desc, "ImageJ=");
    // Signed pages are read as AD values from the acquisition software's ScanImage TIFFs (int16 with 0 V at the AD zero),
    // and as signed values (0 V at 0) from ScanImage's own with the offset subtracted (below) and ScanImage 4's; others, as
    // the TIFF written with Subtract offset, not.
    if (t0.sampleFormat == 2 && si.empty() && !si4)
        return err = "Cannot read a signed TIFF (e.g. written with Subtract offset: 0 V = 0)", false;
    std::vector<const uint16_t*> all;  // every page of every file, in order
    for (size_t f = 0; f < info.size(); ++f)
        for (uint64_t off : info[f].pages) all.push_back(reinterpret_cast<const uint16_t*>(mapped_[f].data + off));
    // The pixel size: from the resolution and its unit; ImageJ's unit none means its unit=.
    const std::string unit = tiffValue(desc, "unit");
    const bool micron = unit == "micron" || unit == "um" || unit == "\xC2\xB5m";
    auto um = [&](double r) {
        if (r <= 0) return 0.0;
        if (t0.resUnit == 3) return 1e4 / r;
        if (t0.resUnit == 2) return 25400 / r;
        return micron ? 1 / r : 0.0;
    };
    std::string kind;
    double rate = 0;  // a ScanImage time series's (headerRate)
    std::string rateFrom;
    double stated = 0, timed = 0;  // (statedRate, timedRate)
    bool subtracted = false;  // a ScanImage TIFF (SI.*) whose int16 values are less the offset: 0 V at 0
    Z = 1, T = 1, planes = 1;
    channelFiles_ = !roles.empty();
    if (!roles.empty()) {  // a Snap: one page (or a time series) per path and channel
        kind = "Snap (a file per path and channel)";
        std::vector<int> pats, chs;
        for (const auto& r : roles) pats.push_back(r[0]), chs.push_back(r[1]);
        std::sort(pats.begin(), pats.end()), pats.erase(std::unique(pats.begin(), pats.end()), pats.end());
        std::sort(chs.begin(), chs.end()), chs.erase(std::unique(chs.begin(), chs.end()), chs.end());
        planes = int(pats.size()), adCh = int(chs.size()), C = planes * adCh;
        T = INT32_MAX;
        for (const TiffInfo& t : info) T = std::min(T, int(t.pages.size()));
        pagePtr.assign(size_t(T) * size_t(C), nullptr);
        for (size_t f = 0; f < info.size(); ++f) {
            const int sp = int(std::find(pats.begin(), pats.end(), roles[f][0]) - pats.begin());
            const int c = int(std::find(chs.begin(), chs.end(), roles[f][1]) - chs.begin());
            for (int t = 0; t < T; ++t)
                pagePtr[size_t(t) * C + size_t(sp * adCh + c)] = reinterpret_cast<const uint16_t*>(mapped_[f].data + info[f].pages[size_t(t)]);
        }
        chNo = chs;
        if (planes > 1)
            for (int pat : pats) planeNames.push_back(pat >= 0 ? fmt("Path %d", pat) : "");
    } else if (imagej) {  // channels, then slices, then frames: as pagePtr's order
        kind = "ImageJ hyperstack";
        adCh = C = std::max(1, intOf(tiffValue(desc, "channels"), 1));
        Z = std::max(1, intOf(tiffValue(desc, "slices"), 1));
        T = std::max(1, intOf(tiffValue(desc, "frames"), 1));
        const uint64_t images = uint64_t(std::max(1, intOf(tiffValue(desc, "images"), 1)));
        // ImageJ's own large stacks have one IFD: the pixels follow one another.
        // (not when the stack ended before a page stored otherwise: its one page is not the single IFD)
        if (info.size() == 1 && t0.pages.size() == 1 && images > 1 && t0.compression == 1 && !t0.stopped) {
            if (W <= 0 || H <= 0) return err = "Invalid ImageJ stack dimensions", false;
            const uint64_t pb = uint64_t(W) * uint64_t(H) * 2;
            Mapped& m = mapped_[0];
            const uint64_t first = t0.pages[0];
            if (first > m.size || pb > m.size - first) return err = "Invalid ImageJ stack page", false;
            const uint64_t count = std::min(images, (m.size - first) / pb);
            for (uint64_t k = 1; k < count; ++k) {
                const uint64_t off = first + k * pb;
                all.push_back(reinterpret_cast<const uint16_t*>(m.data + off));
                // readFilled() also needs the addresses of the readable pages.
                // Only the first page has a real IFD; m.ifds stays unchanged.
                m.pages.push_back(off);
            }
        }
        if (uint64_t(C) * Z * T != images) Z = 1, T = int(images / uint64_t(C));  // not a hyperstack: pages as time
        pagePtr.assign(size_t(T) * Z * C, nullptr);
        for (size_t k = 0; k < all.size() && k < pagePtr.size(); ++k) pagePtr[k] = all[k];
        if (all.size() < pagePtr.size()) note += fmt("Only %zu / %zu pages. ", all.size(), pagePtr.size());
        cfg.step[3] = std::atof(tiffValue(desc, "spacing").c_str());
    } else if (!si.empty()) {  // ScanImage: channel fastest, then slice (frames per slice), then volume
        kind = "ScanImage";
        const std::vector<int> saved = savedChannels(si);
        // The offset subtracted (a public recording of ScanImage 2019b, 2026-12-22: int16, 0 V at 0, below it too): read
        // signed, as ScanImage 4's, only when every file says so of every channel it saves and its pages are signed.
        const OffsetSubtracted offset = offsetSubtracted(si);
        subtracted = offset.any;
        if (subtracted) {
            std::error_code ec;
            if (!offset.all)
                return err = "Cannot read a ScanImage TIFF with the offset not subtracted from every channel saved (channelSave = " +
                             tiffValue(si, "SI.hChannels.channelSave") + ", channelSubtractOffset = " +
                             tiffValue(si, "SI.hChannels.channelSubtractOffset") + ")",
                       false;
            if (t0.sampleFormat != 2)
                return err = "Cannot read a ScanImage TIFF with the offset subtracted whose pages are not signed", false;
            // (the acquisition software's own, by its session.json: the 0 of its missing blocks would be taken as 0 V)
            if (assumeRig || (!sessionFile.empty() && fs::exists(sessionFile, ec)))
                return err = "Cannot read the acquisition software's TIFF with the offset subtracted (signed)", false;
        }
        for (size_t f = 1; f < info.size(); ++f) {  // the parts of one recording: their values taken off the same 0 V
            const std::string part = scanImageText(info[f]);
            const OffsetSubtracted o = offsetSubtracted(part);
            if (subtracted ? !o.all || info[f].sampleFormat != 2 || savedChannels(part) != saved : o.saved)
                return err = "ScanImage TIFFs with the offset subtracted (signed) and not, or of other channels: not read as one recording: " +
                             u8(paths[0].filename()) + ", " + u8(paths[f].filename()),
                       false;
        }
        adCh = std::max(1, int(saved.size()));
        chNo = saved;
        const bool fastZ = flagOf(tiffValue(si, "SI.hFastZ.enable")).value_or(false);
        SliceOrder order;
        if (!sliceOrder(si, fastZ, order, err)) return false;
        note += order.note;
        const int S = order.slices, F = order.frames;
        std::vector<TiffInfo::PageStamp> frames;  // each frame's fields: its first channel's page
        {
            size_t k = 0;
            for (const TiffInfo& t : info)
                for (size_t i = 0; i < t.pages.size(); ++i, ++k)
                    if (k % size_t(adCh) == 0) frames.push_back(i < t.stamps.size() ? t.stamps[i] : TiffInfo::PageStamp());
        }
        // Where in a volume the first frame is (a recording split into files is cut at any frame, and its later files are
        // opened each on its own): the slices follow from it. Not looked at in the acquisition software's TIFFs, which
        // start at a volume and have no such numbers.
        const int volume = fastZ ? order.volume : S * F;  // frames
        int start = 0;
        std::error_code sessionError;
        const bool ownSoftware = assumeRig || (!sessionFile.empty() && fs::exists(sessionFile, sessionError));
        const int step = frameStep(si, frames);
        // Numbers that do not fit refuse a file only where how ScanImage counts was seen in real recordings: fast Z and time
        // series . A stage Z stack whose numbers do not fit (they may start again at each slice) and
        // frames without numbers are read in the pages' order, as before the numbers were looked at, and it is said.
        // Averaged stacks not: those were read at wrong slices.
        const int averaged = countOf(si, "SI.hScan2D.logAverageFactor");
        const bool stageStack = S > 1 && !fastZ && averaged <= 1;
        std::string unfit;  // how a stage Z stack's numbers do not fit
        if (!ownSoftware) {
            {  // (one channel, or those before what is not a number, as it was read before; said, 2026-12-23)
                std::vector<double> listed;
                size_t rows = 0;
                const std::string save = tiffValue(si, "SI.hChannels.channelSave");
                if (!numberList(save, listed, rows))
                    note += "The channels saved are not in the header (SI.hChannels.channelSave" + (save.empty() ? std::string() : " = " + save.substr(0, 32)) +
                            fmt("): read as %d channel%s; with more, the pages of the channels are mixed. ", adCh, adCh == 1 ? "" : "s");
            }
            for (size_t f = 0; f < info.size(); ++f)
                if (!info[f].ended.empty()) note += u8(paths[f].filename()) + ": " + info[f].ended;
            // The pages of a frame's channels have one number: a page lost would have the channels swapped after it
            size_t k = 0;
            for (const TiffInfo& t : info)
                for (size_t i = 0; i < t.pages.size(); ++i, ++k)
                    if (i < t.stamps.size() && t.stamps[i].frame >= 0 && frames[k / size_t(adCh)].frame >= 0 && t.stamps[i].frame != frames[k / size_t(adCh)].frame) {
                        if (stageStack) {
                            if (unfit.empty()) unfit = fmt("the channels' pages of frame %zu have %.0f and %.0f", k / size_t(adCh) + 1, frames[k / size_t(adCh)].frame, t.stamps[i].frame);
                            continue;
                        }
                        return err = fmt("Cannot read a ScanImage TIFF whose pages are not %d channels of each frame in turn (page %zu: frameNumbers = %.0f, the frame's first page %.0f)",
                                         adCh, k + 1, t.stamps[i].frame, frames[k / size_t(adCh)].frame),
                               false;
                    }
            note += missingFrames(frames, step);
        }
        // Without the volume's count with its flyback, whether flyback frames were saved is not known
        if (fastZ && S > 1 && !ownSoftware && !countOf(si, "SI.hStackManager.numFramesPerVolumeWithFlyback")) {
            const int flyback = countOf(si, "SI.hFastZ.numDiscardFlybackFrames");
            if (flyback && flagOf(tiffValue(si, "SI.hFastZ.discardFlybackFrames")).value_or(true))
                return err = fmt("Cannot read a ScanImage fast-Z TIFF with flyback frames (numDiscardFlybackFrames = %d) and without its volume's frame count "
                                 "(numFramesPerVolumeWithFlyback): which frames are the slices' is not known", flyback),
                       false;
            note += fmt("Fast Z: the header does not say how many flyback frames a volume has (numFramesPerVolumeWithFlyback): read as none, %d frames a volume. ", volume);
        }
        // Averaged when saved, a slice has fewer frames than framesPerSlice, and how many is not in the header: the slices are
        // known only where the file has all the frames the header counts. One frame a slice: nothing of a slice to average, so
        // the factor is taken as not applied (its frames then are numbered one by one), whatever count of volumes was set.
        if (S > 1 && !ownSoftware && averaged > 1) {
            const int done = countOf(si, "SI.hStackManager.actualNumVolumes"), set = countOf(si, "SI.hStackManager.numVolumes");
            const int64_t counted = int64_t(volume) * std::max(1, done ? done : set);
            const bool notApplied = F == 1 && step == 1;
            if (notApplied && int64_t(frames.size()) != counted)
                note += fmt("logAverageFactor = %d with one frame a slice: taken as not averaged. ", averaged);
            if (F == 1 ? step != 1 : int64_t(frames.size()) != counted)
                return err = fmt("Cannot read a ScanImage TIFF of %d slices whose frames were averaged when saved (logAverageFactor = %d): it has %zu frames, the header counts %lld "
                                 "(%d a volume), so the frames of each slice are not known", S, averaged, frames.size(), (long long)counted, volume),
                       false;
        }
        const bool oneNumber = !stageStack && averaged <= 1 && frames.size() > 1 && frames[0].frame >= 0 &&
                               std::all_of(frames.begin(), frames.end(), [&](const TiffInfo::PageStamp& s) { return s.frame == frames[0].frame && s.acquisition == frames[0].acquisition; });
        if (S > 1 && !ownSoftware && oneNumber)  // (another program's copy of one description to every page: it says nothing)
            note += fmt("Every frame has the same number (frameNumbers = %.0f): read in the pages' order from the first slice; whether the file starts there and has every frame could not be checked. ", frames[0].frame);
        else if (S > 1 && !ownSoftware && !frames.empty() && unfit.empty()) {
            const Numbering numbers(step, frames);
            const auto numbered = [&](size_t k) { return frames[k].frame >= 0 || numbers.before(frames[k]) >= 0; };
            size_t unnumbered = 0, unplaced = 0;  // without a number; with frameNumbers only, in a later acquisition
            size_t placed = frames.size(), last = frames.size();  // the first frame whose place is known; the numbered frame before
            for (size_t k = frames.size(); k-- > 0;) {
                if (numbers.before(frames[k]) >= 0) placed = k;
                else ++(numbered(k) ? unplaced : unnumbered);
                if (numbered(k)) last = k;
            }
            if (unnumbered && averaged > 1)
                return err = fmt("Cannot read a ScanImage TIFF of %d slices averaged when saved without its frames' numbers (frameNumbers): the slice it starts at is not known", S), false;
            if (last == frames.size())
                note += "The frames have no numbers (frameNumbers): read in the pages' order from the first slice; whether the file starts there and has every frame could not be checked. ";
            else {
                if (placed < frames.size()) start = int((size_t(numbers.place(frames[placed], volume)) + size_t(volume) - placed % size_t(volume)) % size_t(volume));
                if (unplaced)  // (what opened before is not refused, nor read otherwise, without evidence)
                    note += fmt("%zu of the %zu frames are of a later acquisition without their numbers in it (frameNumberAcquisition): read in the pages' order%s; whether each is at its slice could not be checked. ",
                                unplaced, frames.size(), placed < frames.size() ? "" : " from the first slice");
                if (unnumbered) note += fmt("%zu of the %zu frames have no number (frameNumbers): their slices are by the pages' order, not checked. ", unnumbered, frames.size());
            }
            // Every frame at its place: with some left out (only some saved, or lost) the later pages are of other slices
            size_t f = 0, end = info[0].pages.size(), restarts = 0;
            for (size_t k = last + 1; k < frames.size(); ++k) {
                bool newFile = false;
                while (k * size_t(adCh) >= end && f + 1 < info.size()) end += info[++f].pages.size(), newFile = true;
                if (!numbered(k)) continue;
                const int place = numbers.place(frames[k], volume), expected = int((size_t(start) + k) % size_t(volume));
                const TiffInfo::PageStamp& before = frames[last];
                const int64_t apart = int64_t(k - last);
                last = k;
                const bool same = frames[k].acquisition == before.acquisition, back = same && frames[k].frame <= before.frame;
                // (place not known: the numbers from the frame before still tell a frame left out)
                if (!back && (place >= 0 ? place == expected : !same || before.frame < 0 || (int64_t(frames[k].frame - before.frame) / step - apart) % volume == 0)) continue;
                // The files numbered each from the first number, every one from a whole volume on: the slices are as they were
                if (back && newFile && !stageStack && averaged <= 1 && !expected && !numbers.before(frames[k]) && !numbers.before(frames[0])) {
                    ++restarts;
                    continue;
                }
                if (stageStack) {
                    const double now = place < 0 ? frames[k].frame : numberInAcquisition(frames[k]), then = place < 0 ? before.frame : numberInAcquisition(before);
                    unfit = fmt(now <= then ? "they start again at frame %zu in the file, %.0f after %.0f" : "frame %zu in the file is %.0f after %.0f", k + 1, now, then);
                    start = 0;
                    break;
                }
                if (newFile)
                    return err = "Cannot read ScanImage TIFFs whose frames do not go on from one file to the next (frameNumbers): " +
                                 u8(paths[f - 1].filename()) + ", " + u8(paths[f].filename()),
                           false;
                return err = fmt("Cannot read a ScanImage TIFF of %d slices with only some of its frames: frame %zu in the file is frameNumbers = %.0f after %.0f, "
                                 "so the frames from there on are not at the slices their order gives", S, k + 1, frames[k].frame, before.frame),
                       false;
            }
            if (restarts)
                note += fmt("The frames' numbers (frameNumbers) start again in %zu of the %zu files, each at a whole volume: read one file after another in the order of their names; whether anything is between them could not be checked. ", restarts, info.size());
        }
        if (!unfit.empty())
            note += "The frames' numbers (frameNumbers) do not go on through the Z stack: " + unfit + ". Read in the pages' order from the first slice; whether each frame is at its slice could not be checked. ";
        size_t cycle = size_t(adCh);  // the pages after which the order repeats
        size_t skip = 0;              // the frames before the first whole volume (fast Z)
        if (fastZ || S == 1) {  // a time series (fast Z: the slices are the planes, side by side)
            planes = fastZ ? S : 1;
            C = planes * adCh;
            if (planes > 1) cycle *= size_t(order.volume);
            if (start) {
                skip = size_t(volume - start);
                if (skip >= frames.size())
                    return err = fmt("Cannot read a ScanImage TIFF without a whole volume (it starts at frame %d of %d in a volume and has %zu frames)", start + 1, volume, frames.size()), false;
                note += fmt("The file starts within a volume (at frame %d of %d): its first %zu frames, up to the next volume, are left out. ", start + 1, volume, skip);
            }
            const size_t before = skip * size_t(adCh), pages = all.size() - before;
            const int volumes = std::max(1, int(pages / cycle));
            const int each = planes > 1 ? F : 1;  // of a plane in a volume
            T = volumes * each;
            pagePtr.assign(size_t(T) * C, nullptr);
            for (size_t k = 0; k < pages && k < size_t(volumes) * cycle; ++k) {
                const size_t v = k / cycle, f = k % cycle / size_t(adCh), p = f / size_t(each);
                if (p < size_t(planes)) pagePtr[((v * size_t(each) + f % size_t(each)) * size_t(planes) + p) * size_t(adCh) + k % size_t(adCh)] = all[before + k];
            }
            if (const int back = planes > 1 ? order.volume - S * F : 0; back > 0)
                note += fmt("Fast Z: the last %d of each volume's %d frames are the flyback, left out. ", back, order.volume);
            rate = scanImageRate(si, frames, skip, planes > 1 ? order.volume : 1, each, rateFrom, stated, timed);
            if (each > 1) note += fmt("Fast Z: %d frames at each slice in turn, so a plane's frames are not evenly spaced in time. ", each);
        } else {  // a stage Z stack: the frames kept per slice as time
            C = adCh, Z = S, T = F;
            pagePtr.assign(size_t(T) * Z * C, nullptr);
            for (size_t k = 0; k < all.size(); ++k) {
                const size_t at = size_t(start) + k / size_t(adCh);
                const int c = int(k % size_t(adCh)), f = int(at % size_t(F)), z = int(at / size_t(F));
                if (z < Z) pagePtr[(size_t(f) * Z + z) * C + c] = all[k];
            }
            if (start) note += fmt("The file starts within the Z stack (at frame %d of %d): the slices before it are empty. ", start + 1, volume);
            const size_t held = size_t(start) + frames.size();  // a page of a last frame cut short counted as one
            if (held > size_t(volume) && !ownSoftware)
                note += fmt("The Z stack was repeated: only the first is read (%d slices of %d frames), the %zu frames after it are left out. ", S, F, held - size_t(volume));
            cfg.step[3] = order.step;
        }
        if ((all.size() - skip * size_t(adCh)) % cycle) note += "Page count not a multiple of ch x planes. ";
        if (order.changed || start) pageOrder = fmt("slices=%d,frames=%d,volume=%d", S, F, fastZ ? order.volume : 0);
        if (start) pageOrder += fmt(",start=%d", start);
    } else if (si4) {  // ScanImage 4: one channel saved (its channelsSave) as time
        kind = "ScanImage 4";
        const std::vector<bool> subtracts = flagsOf(tiffValue(desc, "scanimage.SI4.channelsSubtractOffset"));
        if (std::find(subtracts.begin(), subtracts.end(), true) != subtracts.end())
            return err = "Cannot read a ScanImage TIFF with the offset subtracted (signed)", false;
        const std::string saved = tiffValue(desc, "scanimage.SI4.channelsSave");
        if (!saved.empty() && saved.find_first_of(";,") != std::string::npos)
            return err = "ScanImage 4 TIFF with several channels saved: not read yet (" + saved + ")", false;
        adCh = C = 1;
        T = int(all.size());
        pagePtr = all;
    } else {  // any other: the pages as time, one channel
        kind = "TIFF (pages as time)";
        adCh = C = 1;
        T = int(all.size());
        pagePtr = all;
    }
    // A big-endian TIFF, or one with its pixels at an odd byte (2026-11-28; ImageJ writes both): its pages read through a
    // temporary file, copied (and their bytes swapped when big-endian), as an ND2's channels (before any pixel is looked at
    // below). The pointers into the files made above are only places to copy from.
    bool odd = false;
    for (const TiffInfo& t : info) odd = odd || t.oddPages;
    // ImageJ's signed 16-bit images (ImageJ's own convention, as other readers take it): unsigned values
    // with its calibration cf=0 (a straight line), c0=-32768, c1=1 in the description, the value being the stored one
    // less 32768. Read as that (0 V at 0; below 0 read as 0). Another calibration is not applied (said in the note).
    uint16_t sub = 0;
    if (imagej && !tiffValue(desc, "c0").empty()) {
        const int cf = intOf(tiffValue(desc, "cf"), -1);
        const double c0 = std::atof(tiffValue(desc, "c0").c_str()), c1 = std::atof(tiffValue(desc, "c1").c_str());
        if (cf == 0 && c0 == -32768.0 && c1 == 1.0) {
            sub = 32768;
            cfg.adZero = 0;
            note += "ImageJ signed 16-bit: 32768 taken off each value (below 0 read as 0). ";
        } else {
            note += fmt("ImageJ calibration (cf=%d, c0=%g, c1=%g) not applied: the stored values. ", cf, c0, c1);
        }
    }
    // A signed ScanImage 4 TIFF, or a later ScanImage's with the offset subtracted: the values as they are (below 0 too),
    // 16384 added to each (0 V at 16384), as the AD values neo2p takes are 0 .. 32767; beyond -16384 .. 16383 clamped.
    const bool signed16 = (si4 && t0.sampleFormat == 2) || subtracted;
    if (signed16) {
        cfg.adZero = 16384;
        note += subtracted ? "ScanImage int16 with the offset subtracted: read with 16384 added (0 V at 16384). "
                           : "ScanImage 4 int16: read with 16384 added (0 V at 16384). ";
    }
    // A PackBits TIFF: each page's strips decoded into the temporary file the first time it is handed out.
    const bool packBits = t0.compression == 32773;
    PackedPages packed;
    if (packBits)
        for (size_t f = 0; f < info.size(); ++f)
            for (size_t k = 0; k < info[f].pages.size() && k < info[f].strips.size(); ++k) {
                PackedPage& s = packed[mapped_[f].data + info[f].pages[k]];
                s.stripBytes = uint64_t(info[f].rowsPerStrip[k]) * uint64_t(W) * 2;
                for (const auto& [off, len] : info[f].strips[k]) s.strips.emplace_back(mapped_[f].data + off, len);
            }
    if (t0.bigEndian || odd || sub || signed16 || packBits) {
        if (!copyTiffPages(t0.bigEndian, sub, err, signed16, packBits ? &packed : nullptr)) return false;
        if (packBits) note += "PackBits TIFF: decoded into a temporary file. ";
        else if (t0.bigEndian || odd)
            note += t0.bigEndian ? "Big-endian TIFF: read through a temporary file. " : "TIFF pixels at odd bytes: read through a temporary file. ";
    }
    double umX = um(t0.res[0]), umY = um(t0.res[1]);
    // 72 or 96 pixels per inch: the default of the program that wrote it (a screen's), not a microscope's (
    //a public recording's 96 dpi read as 264.6 µm per pixel): as no pixel size
    const auto screenDpi = [&](double r) { return t0.resUnit == 2 && (std::fabs(r - 72) < 1e-6 || std::fabs(r - 96) < 1e-6); };
    if (umX > 0 && screenDpi(t0.res[0])) {
        umX = umY = 0;
        note += fmt("TIFF resolution %.0f dpi is a screen default, not the pixel size. ", t0.res[0]);
    }
    if (umX <= 0) {
        umX = umY = 1, scaleKnown = false;
        note += "No pixel size in TIFF (displaying as 1 µm). ";
    }
    if (umY <= 0) umY = umX, scaleKnown = false;  // y taken as x
    cfg.size[1] = W, cfg.size[2] = H, cfg.size[3] = Z;
    cfg.step[1] = umX, cfg.step[2] = umY;
    cfg.range[1] = W * umX, cfg.range[2] = H * umY;
    cfg.signalCh = C, cfg.axisNum = Z > 1 ? 3 : 2, cfg.repeat = T;
    // A camera recording program's TIFF (the Software tag below; taken as TIFF it looked saturated): a
    // camera's 16-bit counts up to 65535, 0 at 0 (not the acquisition software's AD values about 8192), halved into the
    // viewer's 0 .. 32767 as a DCIMG's; opened at the 2^n - 1 above frame 0's brightest pixel.
    if (startsWith(t0.software, "asoscan-imager") && !pagePtr.empty() && pagePtr[0]) {
        cfg.adZero = 0;
        valueShift = 1;
        note += "Values are camera counts / 2. ";
        uint16_t top = 0;
        for (size_t i = 0; i < size_t(W) * size_t(H); ++i) top = std::max(top, valueOf(*this, pagePtr[0][i]));
        displayMax = 255;
        while (displayMax < top && displayMax < 32767) displayMax = displayMax * 2 + 1;
    }
    if (roles.empty()) {
        readSession(sessionFile, true);
        readFilled(sessionFile);
        rigColours = !session.is_null();  // the acquisition software's (its session.json)
        if (!si.empty() && session.is_null() && !assumeRig) {
            const double um = std::atof(tiffValue(si, "SI.objectiveResolution").c_str());
            if (um > 0 && std::isfinite(um)) objectiveResolution = um;
            timeGatedChannels = timeGated(si);
            headerRate = rate, headerRateFrom = rateFrom, statedRate = stated, timedRate = timed;
        }
        // Not the acquisition software's TIFF: no session.json, not ScanImage, and its AD zero not set
        // above: the values as stored, 0 V at 0 (another microscope's or a camera's, whose values start at 0, would
        // otherwise come out 8192 below). neo2p's own export says where its values' 0 V is (ad_zero= in the description).
        if (session.is_null() && !assumeRig && si.empty() && !si4 && !sub && !signed16 && !valueShift) {
            // ad_zero= taken only as an AD value (a number, nothing after it but spaces, 0 .. 65535); another said and
            // left out (0)
            const auto zeroOf = [](const std::string& z, bool& bad) {
                bad = false;
                if (z.empty()) return 0.0;
                char* end = nullptr;
                const double v = std::strtod(z.c_str(), &end);
                bool rest = end && end != z.c_str();
                for (const char* q = end; rest && *q; ++q) rest = *q == ' ' || *q == '\t';
                bad = !rest || !std::isfinite(v) || v < 0 || v > 65535;
                return bad ? 0.0 : v;
            };
            const std::string z = tiffValue(desc, "ad_zero");
            bool bad = false, other = false;
            cfg.adZero = zeroOf(z, bad);
            // The files read as one: one 0 V
            for (size_t f = 1; f < info.size(); ++f)
                if (zeroOf(tiffValue(info[f].description, "ad_zero"), other) != cfg.adZero)
                    return err = fmt("AD zero %g in ", zeroOf(tiffValue(info[f].description, "ad_zero"), other)) +
                                 paths[f].filename().u8string() + fmt(", %g in ", cfg.adZero) + paths[0].filename().u8string() +
                                 ": not read as one recording",
                           false;
            note += bad         ? "TIFF's ad_zero=" + z.substr(0, 32) + " not an AD value: AD zero 0, the values as stored. "
                    : z.empty() ? "Not the acquisition software's TIFF (no session.json): AD zero 0, the values as stored. "
                                : fmt("AD zero %g (as the TIFF says). ", cfg.adZero);
        }
    } else {
        rigColours = true;  // a Snap
        readSnapJson(paths[0].parent_path() / "snap.json");
        // Without snap.json's labels: the names' (as recordingsIn numbered them).
        SnapNames sn;
        std::vector<std::smatch> ms(paths.size());
        std::vector<std::string> stems(paths.size());
        for (size_t f = 0; f < paths.size(); ++f) {
            stems[f] = paths[f].stem().u8string();
            if (std::regex_match(stems[f], ms[f], snapNameRe())) sn.see(std::atoi(ms[f][4].str().c_str()), ms[f][5].matched);
        }
        for (size_t f = 0; f < paths.size() && f < roles.size(); ++f) {
            if (ms[f].empty() || chLabel.count(roles[f][1])) continue;
            const int no = std::atoi(ms[f][4].str().c_str());
            const bool del = ms[f][5].matched;
            if (sn.detector(no, del) != roles[f][1]) continue;  // numbered by snap.json after all
            chLabel[roles[f][1]] = sn.label(no, del);
            if (!chPlace.count(roles[f][1])) chPlace[roles[f][1]] = sn.colourPlace(no, del);
        }
    }
    defaultChannelNumbers();
    source = kind + fmt(": %zu file(s), %zu page(s)", info.size(), all.size());
    for (const fs::path& path : paths) source += "\n  " + u8(path.filename());
    return true;
}

bool Recording::openNd2(const fs::path& path, std::string& err) {
    tiff = nd2 = true;
    joinCode = kT;
    Mapped m;
    m.path = path;
    const bool ok = mapFile(m, err);
    mapped_.push_back(m);
    if (!ok) return false;
    nd2::Info in;
    if (!nd2::parse(m.data, m.size, in, err, true)) return err = u8(path.filename()) + ": " + err, false;
    if (in.unverified) {  // only frames read where they are in the file are checked later: the others' headers now
        bool there = in.comp == 1 && in.bitsInMemory == 16 && in.widthBytes == in.W * 2;
        for (uint64_t off : in.frameOffset) there = there && off % 2 == 0;
        if (!there && !nd2::parse(m.data, m.size, in, err)) return err = u8(path.filename()) + ": " + err, false;
    }
    W = in.W, H = in.H, adCh = C = in.comp, planes = 1;
    nd2Scanner = in.scanner, nd2ScanDirection = in.scanDirection, nd2LineAverage = in.lineAverage;
    const int frames = int(in.frameOffset.size());
    const size_t zi = in.loops.find('Z');
    const bool zOuter = zi == 0 && in.loops.size() > 1;  // Z loop outside the time loop
    Z = zi == std::string::npos ? 1 : std::max(1, in.loopCounts[zi]);
    // Z outside time: frame z * stride + t, the stride the time loop's own count (not what the frames give: with frames
    // missing at the end that put frames at the wrong t / z); the complete t's are those the last step reached. Without
    // the count (NE time loop), only a whole file.
    int stride = 0;
    if (zOuter) {
        const size_t ti = in.loops.find('T');
        stride = ti != std::string::npos ? in.loopCounts[ti] : 0;
        if (stride <= 0) {  // NE time loop: its length only from a whole file
            if (frames < in.sequenceCount || frames % Z)
                return err = u8(path.filename()) + ": ND2: Z outside a time loop of unknown length and frames missing", false;
            stride = frames / Z;
        }
        // In 64 bits (Z 65537 x 65536 wrapped round and pointed past the file)
        const int64_t before = int64_t(Z - 1) * int64_t(stride);
        T = int(std::min<int64_t>(stride, std::max<int64_t>(0, int64_t(frames) - before)));
        if (Z > frames || T <= 0) return err = u8(path.filename()) + fmt(": ND2: not one time point with all %d Z steps (%d frames)", Z, frames), false;
    } else {
        Z = std::min(Z, frames);
        T = std::max(1, frames / Z);
    }
    if (in.sequenceCount > frames) note += fmt("Only %d / %d frames. ", frames, in.sequenceCount);
    if (T * Z < frames) note += fmt("Last %d frames do not complete a Z stack and are unused. ", frames - T * Z);
    auto seq = [&](int t, int z) { return zOuter ? int64_t(z) * stride + t : int64_t(t) * Z + z; };
    bool inPlace = in.comp == 1 && in.bitsInMemory == 16 && in.widthBytes == W * 2;
    for (uint64_t off : in.frameOffset) inPlace = inPlace && off % 2 == 0;
    const size_t px = size_t(W) * size_t(H);
    if (!inPlace) {
        if (!makeUnpack(uint64_t(frames) * uint64_t(in.comp) * px * 2, size_t(frames), "the ND2's channels", err)) return false;
        Unpack& u = *unpack_;
        u.src = m.data, u.offset = in.frameOffset, u.comp = in.comp, u.widthBytes = in.widthBytes, u.bytes = in.bitsInMemory / 8;
        u.W = W, u.H = H;
    }
    pagePtr.assign(size_t(T) * Z * C, nullptr);
    for (int t = 0; t < T; ++t)
        for (int z = 0; z < Z; ++z)
            for (int c = 0; c < C; ++c) {
                const int64_t k = seq(t, z);
                if (k < 0 || k >= frames) return err = u8(path.filename()) + ": ND2: the loops point past the frames", false;
                pagePtr[(size_t(t) * Z + z) * C + c] =
                    inPlace ? reinterpret_cast<const uint16_t*>(m.data + in.frameOffset[size_t(k)]) : unpack_->data + (size_t(k) * C + c) * px;
            }
    if (in.unverified && inPlace) {
        nd2Check_ = std::make_unique<Nd2Check>();
        Nd2Check& c = *nd2Check_;
        c.data = m.data, c.size = m.size, c.dataBytes = in.frameDataBytes, c.nameBytes = in.frameNameBytes;
        c.state = std::make_unique<std::atomic<uint8_t>[]>(size_t(frames));
        for (int k = 0; k < frames; ++k) {
            c.state[size_t(k)] = 0;
            c.index[reinterpret_cast<const uint16_t*>(m.data + in.frameOffset[size_t(k)])] = uint32_t(k);
        }
    }
    double umX = in.umPerPx, umY = in.umPerPx * in.aspect;
    if (umX <= 0) {
        umX = umY = 1, scaleKnown = false;
        note += "No pixel size in ND2 (displaying as 1 µm). ";
    }
    cfg.size[1] = W, cfg.size[2] = H, cfg.size[3] = Z;
    cfg.step[1] = umX, cfg.step[2] = umY, cfg.step[3] = in.zStepUm;
    cfg.range[1] = W * umX, cfg.range[2] = H * umY;
    cfg.signalCh = C, cfg.axisNum = Z > 1 ? 3 : 2, cfg.repeat = T;
    cfg.adZero = 0;
    displayMax = (1 << std::clamp(in.bitsSignificant, 1, 16)) - 1;
    if (Z == 1 && T > 1) {
        const double t0 = in.frameMs[size_t(seq(0, 0))];
        for (int t = 0; t < T; ++t) frameSeconds.push_back((in.frameMs[size_t(seq(t, 0))] - t0) / 1000);
    }
    for (int c = 0; c < C; ++c) {
        chNo.push_back(c + 1);
        if (c < int(in.channels.size()) && !in.channels[size_t(c)].empty()) chLabel[c + 1] = in.channels[size_t(c)];
    }
    std::string chans;
    for (int c = 0; c < C; ++c) chans += (c ? ", " : "") + (c < int(in.channels.size()) ? in.channels[size_t(c)] : fmt("%d", c));
    std::string loops;
    for (size_t k = 0; k < in.loops.size(); ++k) loops += fmt("%s%c", k ? " > " : "", in.loops[k]);
    source = fmt("ND2 %d.%d: %d frames (%s), %d ch (%s), %d-bit (%d significant)%s%s", in.major, in.minor, frames,
                 loops.empty() ? "no loop" : loops.c_str(), C, chans.c_str(), in.bitsInMemory, in.bitsSignificant,
                 inPlace ? "" : ", channels put apart into a temporary file as read",
                 in.objective.empty() ? "" : (", " + in.objective).c_str());
    source += "\n  " + u8(path.filename());
    return true;
}

// A DCIMG's n footers through a view of its file: each time from the first frame's into out, the frame-count jumps.
// False if a read failed (Windows: the disk's error as an in-page exception, not the end of the viewer)
// or it was stopped.
static bool readFootersIn(const uint8_t* view, const dcimg::Info& in, int n, double* out, int& jumps, const std::atomic<bool>& stop) {
    const double first = dcimg::frameSeconds(view, in, 0);
    for (int k = 0; k < n; ++k) {
        if (stop) return false;
        out[k] = dcimg::frameSeconds(view, in, k) - first;
        if (k && dcimg::frameCount(view, in, k) != dcimg::frameCount(view, in, k - 1) + 1) ++jumps;
    }
    return true;
}

static bool readFooters(const uint8_t* view, const dcimg::Info& in, int n, double* out, int& jumps, const std::atomic<bool>& stop) {
#if defined(_WIN32) && defined(_MSC_VER)  // (MSVC's and icx's __try; MinGW's GCC has none)
    __try {
        return readFootersIn(view, in, n, out, jumps, stop);
    } __except (GetExceptionCode() == EXCEPTION_IN_PAGE_ERROR ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        return false;
    }
#else
    return readFootersIn(view, in, n, out, jumps, stop);
#endif
}

// The note while a DCIMG's footers are read after opening (taken out when they are in)
static const char* const kFootersPending = "Frame times evenly spread for now (each frame's own being read from the hard disk). ";

bool Recording::takeFrameSeconds() {
    if (!kids_.empty()) {  // a member's times read: the joined ones again
        bool any = false;
        for (const auto& k : kids_) any = k->takeFrameSeconds() || any;
        if (any) joinFrameSeconds();
        return any;
    }
    if (!footers_ || !footers_->done) return false;
    if (footers_->th.joinable()) footers_->th.join();
    const size_t at = note.find(kFootersPending);
    if (at != std::string::npos) note.erase(at, std::strlen(kFootersPending));
    if (footers_->failed) {  // not read: the even times kept, said so
        note += "Frame times evenly spread (the frames' own could not be read). ";
        footers_.reset();
        return true;
    }
    const std::vector<double>& s = footers_->seconds;
    // As splitFrames left them: a time a plane cycle's first frame
    const size_t n = size_t(std::max(1, framesPerCycle));
    frameSeconds.clear();
    for (int t = 0; t < T && size_t(t) * n < s.size(); ++t) frameSeconds.push_back(s[size_t(t) * n]);
    if (footers_->jumps) note += fmt("Frame counts jump %d time(s) (frames dropped?). ", footers_->jumps);
    frameSecondsEven_ = false;
    footers_.reset();
    return true;
}

bool Recording::openDcimg(const fs::path& path, std::string& err) {
    tiff = dcimg = true;
    joinCode = kT;
    Mapped m;
    m.path = path;
    const bool ok = mapFile(m, err);
    mapped_.push_back(m);
    if (!ok) return false;
    dcimg::Info in;
    if (!dcimg::parse(m.data, m.size, in, err)) return err = u8(path.filename()) + ": " + err, false;
    W = in.W, H = in.H, adCh = C = 1, planes = 1, Z = 1, T = in.frames;
    if (in.declared > in.frames) note += fmt("Only %d / %d frames. ", in.frames, in.declared);
    if (in.sessions > 1) note += fmt("Only the first of %d sessions. ", in.sessions);
    pagePtr.resize(size_t(T));
    for (int k = 0; k < T; ++k) pagePtr[size_t(k)] = reinterpret_cast<const uint16_t*>(m.data + in.first + uint64_t(k) * in.stride);
    if (in.markAt >= 0) dcimgMarks_ = std::make_unique<DcimgMarks>(DcimgMarks{m.data, in});
    // Each frame's time and count from its footer (12000 footers over 8 GB from the OS's cache: 1.2 s; 6300 not yet
    // read, on the lab's hard disk: 47 s, a seek each). On a hard disk for the window (footersLater): the first and
    // last frames' now, the rest in a thread, its reads after the window's (takeFrameSeconds).
    if (T > 1 && footersLater && neo2p::core::storageKind(path) == neo2p::core::StorageKind::Hdd) {
        const double t0 = dcimg::frameSeconds(m.data, in, 0), t1 = dcimg::frameSeconds(m.data, in, T - 1);
        for (int k = 0; k < T; ++k) frameSeconds.push_back((t1 - t0) * k / (T - 1));
        note += kFootersPending;
        frameSecondsEven_ = true;
        footers_ = std::make_shared<FooterRead>();
        footers_->data = m.data, footers_->info = in;
        footers_->seconds.resize(size_t(T));  // here, not in the thread (memory short: an error opening, not the end of the viewer)
        // The thread holds the read's state and a view of its own of the recording's mapping (made here: the same file,
        // not opened again by its name), so the recording can go while a footer is read.
        const auto* view = static_cast<const uint8_t*>(MapViewOfFile(m.map, FILE_MAP_READ, 0, 0, 0));
        try {
            footers_->th = std::thread([fr = footers_, view, in, n = T] {
#ifdef _WIN32
                SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN);  // (its reads' priority too)
#endif
                int jumps = 0;
                fr->failed = !view || !readFooters(view, in, n, fr->seconds.data(), jumps, fr->stop);
                if (view) UnmapViewOfFile(view);
                if (fr->stop) return;
                fr->jumps = jumps;
                fr->done = true;
            });
        } catch (...) {  // no thread: its view let go with the recording's open
            if (view) UnmapViewOfFile(view);
            footers_.reset();
            throw;
        }
    } else {
        int jumps = 0;
        const double t0 = dcimg::frameSeconds(m.data, in, 0);
        for (int k = 0; k < T && T > 1; ++k) {
            frameSeconds.push_back(dcimg::frameSeconds(m.data, in, k) - t0);
            if (k && dcimg::frameCount(m.data, in, k) != dcimg::frameCount(m.data, in, k - 1) + 1) ++jumps;
        }
        if (jumps) note += fmt("Frame counts jump %d time(s) (frames dropped?). ", jumps);
    }
    scaleKnown = false;
    note += "No pixel size in DCIMG (displaying as 1 µm). ";
    cfg.size[1] = W, cfg.size[2] = H, cfg.size[3] = 1;
    cfg.step[1] = cfg.step[2] = 1;
    cfg.range[1] = W, cfg.range[2] = H;
    cfg.signalCh = 1, cfg.axisNum = 2, cfg.repeat = T;
    cfg.adZero = 0;
    // The camera's 16-bit counts halved into the viewer's 0 .. 32767 (a cortex recording's counts up
    // to 55000 looked saturated, cut at the int16 top; the bit lost is about 0.1 electron, well under the read noise).
    valueShift = 1;
    note += "Values are camera counts / 2. ";
    // The range it opens with: 0 .. the 2^n - 1 above frame 0's brightest pixel, as halved (the camera's whole range
    // would show a dim recording dark).
    const uint16_t* p0 = planeAt(0, 0, 0);
    uint16_t top = 0;
    size_t at = 0;
    uint16_t mv[4];
    const bool marked = p0 && marks(p0, at, mv);
    for (size_t i = 0; p0 && i < size_t(W) * size_t(H); ++i)
        top = std::max(top, valueOf(*this, marked && i - at < 4 ? mv[i - at] : p0[i]));  // (the mark's 65535 left out)
    displayMax = 255;
    while (displayMax < top && displayMax < 32767) displayMax = displayMax * 2 + 1;
    chNo.push_back(1);
    const std::string t = dcimg::text(m.data, m.size, in);
    const std::string camera = dcimg::value(t, "Camera Name"), bin = dcimg::value(t, "Binning"), exposure = dcimg::value(t, "Exposure1");
    source = fmt("DCIMG: %d frames, %d x %d, 16-bit (shown as counts / 2)", T, W, H);
    if (!camera.empty()) source += ", " + camera;
    if (!bin.empty()) source += ", binning " + bin;
    if (!exposure.empty()) source += ", exposure " + exposure;
    // HCImage's calibration, electrons = (counts - eOffset1) x eCoeff1: eOffset1 the camera's offset (1600 at binning 4,
    // 16 pixels' 100 summed), its dark level.
    const std::string off = dcimg::value(t, "eOffset1");
    char* end = nullptr;
    const double o = off.empty() ? 0.0 : std::strtod(off.c_str(), &end);
    if (!off.empty() && end != off.c_str() && o >= 0 && o < 65536) {
        cameraOffset = o;
        source += fmt(", offset %.0f", o);
    }
    source += "\n  " + u8(path.filename());
    return true;
}

bool Recording::splitFrames(int n, std::string& err) {
    if (!kids_.empty()) return err = "Planes by frame: a session's recordings are split each as it is", false;
    if (n <= 1) return true;
    if (!tiff || Z != 1 || planes != 1 || T < n) return err = fmt("Planes by frame %d: only for a time series of one plane (TIFF, ND2) of %d frames or more", n, n), false;
    const int T2 = T / n, C2 = C * n;
    std::vector<const uint16_t*> v(size_t(T2) * C2);
    for (int t = 0; t < T2; ++t)
        for (int k = 0; k < n; ++k)
            for (int c = 0; c < C; ++c) v[size_t(t) * C2 + size_t(k) * C + c] = pagePtr[(size_t(t) * n + k) * C + c];
    if (T % n) note += fmt("Last %d frames do not complete %d planes and are unused. ", T % n, n);
    if (!frameSeconds.empty()) {
        std::vector<double> s;
        if (footers_ && T2 > 1) {
            // Still evenly spread (a DCIMG's footers being read): between the first and the last kept cycle's starts,
            // that one's footer read now (the last raw frame's is later: the movie's speed would be off)
            const FooterRead& fr = *footers_;
            const double t0 = dcimg::frameSeconds(fr.data, fr.info, 0);
            const double tl = dcimg::frameSeconds(fr.data, fr.info, (T2 - 1) * n) - t0;
            for (int t = 0; t < T2; ++t) s.push_back(tl * t / (T2 - 1));
        } else {
            for (int t = 0; t < T2; ++t) s.push_back(frameSeconds[size_t(t) * n]);
        }
        frameSeconds.swap(s);
    }
    pagePtr.swap(v);
    if (headerRate > 0) headerRate /= n, headerRateFrom += fmt(" / %d", n);
    statedRate /= n, timedRate /= n;
    T = T2, C = C2, planes = n, framesPerCycle = n;
    cfg.signalCh = C, cfg.repeat = T;
    planeNames.clear();
    for (int k = 0; k < n; ++k) planeNames.push_back(fmt("Frames %d, %d, ...", k, k + n));
    return true;
}

bool Recording::makeUnpack(uint64_t bytes, size_t frames, const char* what, std::string& err) {
    static std::atomic<unsigned> serial{0};
    std::string failures;
    const auto tryFolder = [&](const fs::path& folder) {
        std::error_code spaceError;
        const auto room = neo2p::diskSpace(folder, spaceError);
        if (!spaceError && room.available < bytes) {
            failures += fmt("\n%.1f GB free in %s", room.available / 1e9, u8(folder).c_str());
            return false;
        }
        const fs::path tmp = neo2p::ioPath(folder / fmt("neo2p-unpack-%u-%u.tmp", unsigned(GetCurrentProcessId()), serial++));
        auto u = std::make_unique<Unpack>();
        u->file = CreateFileW(tmp.wstring().c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                              FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
        if (u->file != INVALID_HANDLE_VALUE) {
            u->map = CreateFileMappingW(u->file, nullptr, PAGE_READWRITE, DWORD(bytes >> 32), DWORD(bytes & 0xFFFFFFFFu), nullptr);
            if (u->map) u->data = static_cast<uint16_t*>(MapViewOfFile(u->map, FILE_MAP_WRITE, 0, 0, 0));
        }
        if (!u->data) {
            const unsigned code = GetLastError();
            failures += fmt("\nCannot create or map the temporary file in %s (OS error %u)", u8(folder).c_str(), code);
            return false;
        }
        u->ready = std::make_unique<std::atomic<uint8_t>[]>(frames);
        for (size_t k = 0; k < frames; ++k) u->ready[k] = 0;
        unpack_ = std::move(u);
        return true;
    };

    // The local cache's _temp first (the run's working space), then the system's TEMP
    std::error_code ec;
    const fs::path first = localcache::tempDir(ec);
    if (!ec && tryFolder(first)) return true;
    if (ec) failures += fmt("\nCannot find the system temporary folder (OS error %d)", ec.value());
    std::error_code se;
    const fs::path system = fs::temp_directory_path(se);
    if (!se && system != first && tryFolder(system)) return true;
    err = fmt("Temporary storage needs %.1f GB for %s.", bytes / 1e9, what) + failures;
    return false;
}

bool Recording::packedBroken(const uint16_t* page) const {
    const size_t px = size_t(W) * size_t(H);
    if (!page || !unpack_ || !unpack_->packedState || !px) return false;
    const size_t k = size_t(page - unpack_->data) / px;
    if (k >= unpack_->packed.size()) return false;
    std::atomic<uint8_t>& state = unpack_->packedState[k];
    uint8_t s = state.load(std::memory_order_acquire);
    if (!s) {  // each strip's runs walked (the bytes not written) against the bytes its rows need
        const PackedPage& pg = unpack_->packed[k];
        const size_t total = px * 2;
        size_t at = 0;
        bool whole = pg.stripBytes > 0;
        for (const auto& [src, len] : pg.strips) {
            if (!whole || at >= total) break;
            const size_t need = std::min<size_t>(size_t(pg.stripBytes), total - at);
            whole = unpackBits(src, size_t(len), nullptr, need) == need;
            at += size_t(pg.stripBytes);
        }
        s = whole && at >= total ? 1 : 2;
        state.store(s, std::memory_order_release);
    }
    return s == 2;
}

void Recording::decodePacked(size_t k, uint8_t* out) const {
    const size_t total = size_t(W) * size_t(H) * 2;
    std::memset(out, 0, total);
    if (!unpack_ || k >= unpack_->packed.size()) return;
    const PackedPage& pg = unpack_->packed[k];
    size_t at = 0;
    for (const auto& [src, len] : pg.strips) {
        if (at >= total || !pg.stripBytes) break;
        unpackBits(src, size_t(len), out + at, std::min<size_t>(size_t(pg.stripBytes), total - at));
        VirtualUnlock(const_cast<uint8_t*>(src), size_t(len));
        at += size_t(pg.stripBytes);
    }
}

bool Recording::copyTiffPages(bool swap, uint16_t sub, std::string& err, bool signed16, const PackedPages* packed) {
    std::unordered_map<const uint16_t*, size_t> index;  // each page once, in pagePtr's order
    std::vector<const uint8_t*> from;
    for (const uint16_t* p : pagePtr)
        if (p && index.emplace(p, from.size()).second) from.push_back(reinterpret_cast<const uint8_t*>(p));
    if (from.empty()) return true;
    const size_t px = size_t(W) * size_t(H);
    // Pages at even bytes: fixed in place in each file's copy-on-write view (nothing written to disk, the file left as
    // it is); the temporary file only if a view cannot be made (or for pages at odd bytes, or PackBits pages).
    bool even = !packed;
    for (const uint8_t* p : from) even = even && (reinterpret_cast<uintptr_t>(p) % 2 == 0);
    if (even) {
        bool views = true;
        for (Mapped& m : mapped_)
            if (views && !m.cow) views = (m.cow = static_cast<uint8_t*>(MapViewOfFile(m.map, FILE_MAP_COPY, 0, 0, 0))) != nullptr;
        if (views) {
            unpack_ = std::make_unique<Unpack>();
            Unpack& u = *unpack_;
            u.inPlace = true, u.swap = swap, u.sub = sub, u.signed16 = signed16, u.W = W, u.H = H;
            u.ready = std::make_unique<std::atomic<uint8_t>[]>(from.size());
            u.cowPage.resize(from.size());
            for (size_t k = 0; k < from.size(); ++k) {
                u.ready[k] = 0;
                for (const Mapped& m : mapped_)
                    if (from[k] >= m.data && from[k] < m.data + m.size) u.cowPage[k] = reinterpret_cast<uint16_t*>(m.cow + (from[k] - m.data));
                u.index.emplace(reinterpret_cast<const uint16_t*>(from[k]), uint32_t(k));
            }
            return true;
        }
        for (Mapped& m : mapped_)
            if (m.cow) UnmapViewOfFile(m.cow), m.cow = nullptr;
    }
    if (!makeUnpack(uint64_t(from.size()) * px * 2, from.size(), "the TIFF's pages", err)) return false;
    Unpack& u = *unpack_;
    if (packed) {
        u.packed.resize(from.size());
        u.packedState.reset(new std::atomic<uint8_t>[from.size()]());
        for (size_t k = 0; k < from.size(); ++k) {
            const auto it = packed->find(from[k]);
            if (it == packed->end()) return unpack_.reset(), err = "PackBits TIFF: a page without its strips", false;
            u.packed[k] = std::move(it->second);
        }
    }
    u.from = std::move(from), u.swap = swap, u.sub = sub, u.signed16 = signed16, u.comp = 1, u.widthBytes = W * 2, u.bytes = 2, u.W = W, u.H = H;
    for (const uint16_t*& p : pagePtr)
        if (p) p = u.data + index[p] * px;
    return true;
}

void Recording::Unpack::fix(uint16_t* d, size_t px) const {
    if (swap)
        for (size_t i = 0; i < px; ++i) d[i] = uint16_t(d[i] << 8 | d[i] >> 8);
    if (sub)
        for (size_t i = 0; i < px; ++i) d[i] = d[i] > sub ? uint16_t(d[i] - sub) : uint16_t(0);
    if (signed16)
        for (size_t i = 0; i < px; ++i) d[i] = uint16_t(std::clamp(int(int16_t(d[i])) + 16384, 0, 32767));
}

const uint16_t* Recording::inPlaceFor(const uint16_t* p) const {
    Unpack& u = *unpack_;
    const auto it = u.index.find(p);
    if (it == u.index.end()) return p;
    const size_t k = it->second;
    uint16_t* d = u.cowPage[k];
    if (u.ready[k].load(std::memory_order_acquire)) return d;
    std::lock_guard<std::mutex> g(u.lock[k % 16]);
    if (!u.ready[k].load(std::memory_order_relaxed)) {
        u.fix(d, size_t(u.W) * size_t(u.H));
        u.ready[k].store(1, std::memory_order_release);
    }
    return d;
}

void Recording::unpackFor(const uint16_t* p) const {
    Unpack& u = *unpack_;
    const size_t px = size_t(u.W) * size_t(u.H), k = size_t(p - u.data) / (px * size_t(u.comp));
    if (k >= u.frames() || u.ready[k].load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> g(u.lock[k % 16]);
    if (u.ready[k].load(std::memory_order_relaxed)) return;
    const uint8_t* s = u.source(k);
    uint16_t* d = u.data + k * px * size_t(u.comp);
    if (!u.packed.empty()) {  // a PackBits TIFF's page: its strips decoded, each at its own rows
        decodePacked(k, reinterpret_cast<uint8_t*>(d));
        u.fix(d, px);
        u.ready[k].store(1, std::memory_order_release);
        return;
    }
    if (!u.from.empty()) {  // a TIFF's page: copied (from any byte), each value's two bytes the other way round when MM
        std::memcpy(d, s, px * 2);
        u.fix(d, px);
        u.ready[k].store(1, std::memory_order_release);
        VirtualUnlock(const_cast<uint8_t*>(s), px * 2);  // the file's page: not needed again
        return;
    }
    for (int y = 0; y < u.H; ++y) {
        const uint8_t* row = s + size_t(y) * size_t(u.widthBytes);
        for (int c = 0; c < u.comp; ++c) {
            uint16_t* out = d + size_t(c) * px + size_t(y) * size_t(u.W);
            if (u.bytes == 2)
                for (int x = 0; x < u.W; ++x) std::memcpy(out + x, row + (size_t(x) * u.comp + c) * 2, 2);
            else
                for (int x = 0; x < u.W; ++x) out[x] = row[size_t(x) * u.comp + c];
        }
    }
    u.ready[k].store(1, std::memory_order_release);
    VirtualUnlock(const_cast<uint8_t*>(s), size_t(u.widthBytes) * size_t(u.H));  // the interleaved frame: not needed again
}

void Recording::handedOut(const uint16_t* p) const {
    const size_t bytes = size_t(W) * size_t(H) * 2;
    std::lock_guard<std::mutex> g(trimLock_);
    recent_.push_back(p);
    recentBytes_ += bytes;
    while (recentBytes_ > kTrimBytes && !recent_.empty()) {
        VirtualUnlock(const_cast<uint16_t*>(recent_.front()), bytes);
        recent_.pop_front();
        recentBytes_ -= bytes;
    }
}

// The filled blocks: their count from session.json (none: the CSV is not read), their places from <name>_frames.csv
// (a row per block: the file and the block's offset in it; in a TIFF the offset of its first page's IFD or pixels,
// its pages following one another, as many as the file's pages over its rows for ordinary multi-IFD TIFFs).
// For a single-IFD ImageJ stack the page count is expanded: a partial CSV must
// not be mistaken for a complete list of larger blocks.
void Recording::readFilled(const fs::path& sessionFile) {
    filled_.clear(), filledBlocks = -1, filledFound = 0;
    try {
        filledBlocks = int(session.at("result").at("blocks_filled").get<int64_t>());
    } catch (const std::exception&) {
    }
    if (filledBlocks == 0) return;
    const std::string sf = sessionFile.filename().u8string(), tail = "_session.json";
    if (sf.size() <= tail.size() || sf.compare(sf.size() - tail.size(), tail.size(), tail) != 0) return;
    std::ifstream in(sessionFile.parent_path() / fs::u8path(sf.substr(0, sf.size() - tail.size()) + "_frames.csv"), std::ios::binary);
    std::string line;
    if (!in || !std::getline(in, line)) return;
    auto cell = [](const std::string& l, int k) {  // the k-th field (from 0) of a CSV line
        size_t a = 0;
        for (int i = 0; i < k && a != std::string::npos; ++i) a = l.find(',', a), a = a == std::string::npos ? a : a + 1;
        if (a == std::string::npos) return std::string();
        size_t b = l.find_first_of(",\r", a);
        return l.substr(a, b == std::string::npos ? std::string::npos : b - a);
    };
    int iFile = -1, iOffset = -1, iFilled = -1;
    for (int k = 0;; ++k) {
        const std::string h = cell(line, k);
        if (h.empty()) break;
        if (h == "file") iFile = k;
        if (h == "offset_bytes") iOffset = k;
        if (h == "filled") iFilled = k;
    }
    if (iFile < 0 || iOffset < 0 || iFilled < 0) return;
    struct Target {
        int part = -1, tiff = -1;  // parts[part] or mapped_[tiff]
        int rows = 0;
        std::vector<uint64_t> at;  // the filled blocks' offsets
        std::vector<uint64_t> offsets;  // all row offsets for single-IFD, multichannel TIFFs
    };
    const auto contiguousStack = [](const Mapped& m) { return m.ifds.size() == 1 && m.pages.size() > 1; };
    std::map<std::string, Target> targets;
    for (size_t k = 0; k < parts.size(); ++k) targets[u8(parts[k].dat.filename())].part = int(k);
    for (size_t k = 0; k < mapped_.size(); ++k) targets[u8(mapped_[k].path.filename())].tiff = int(k);
    std::string name;
    Target* cur = nullptr;
    int rows = 0;
    while (std::getline(in, line)) {
        if (line.empty() || line == "\r") continue;
        ++rows;
        const std::string f = cell(line, iFile);
        if (f != name || !cur) {
            name = f;
            const auto it = targets.find(f);
            cur = it == targets.end() ? nullptr : &it->second;
        }
        if (!cur) continue;
        ++cur->rows;
        const bool filled = cell(line, iFilled) == "1";
        const bool checkCoverage = C > 1 && cur->tiff >= 0 && contiguousStack(mapped_[size_t(cur->tiff)]);
        if (filled || checkCoverage) {
            const uint64_t off = std::strtoull(cell(line, iOffset).c_str(), nullptr, 10);
            if (filled) cur->at.push_back(off);
            if (checkCoverage) cur->offsets.push_back(off);
        }
    }
    const uint64_t px = uint64_t(W) * uint64_t(H);
    for (const auto& [file, g] : targets) {
        if (g.part >= 0) {  // a block: its AD channels one after another
            const Part& p = parts[size_t(g.part)];
            const uint64_t n = px * uint64_t(adCh);
            for (uint64_t off : g.at) {
                if (off % 2 || off / 2 + n > p.values) continue;
                const uintptr_t a = reinterpret_cast<uintptr_t>(p.data + off / 2);
                filled_.push_back({a, a + n * 2});
                ++filledFound;
            }
        } else if (g.tiff >= 0 && g.rows > 0) {
            const Mapped& m = mapped_[size_t(g.tiff)];
            if (m.pages.empty()) continue;
            const bool contiguous = contiguousStack(m);
            const auto pageIndex = [&](uint64_t off) {
                if (contiguous) {  // expanded pages are in increasing file-address order
                    if (off == m.ifds[0]) return size_t(0);
                    const auto it = std::lower_bound(m.pages.begin(), m.pages.end(), off);
                    return it != m.pages.end() && *it == off ? size_t(it - m.pages.begin()) : m.pages.size();
                }
                size_t k = 0;
                while (k < m.pages.size() && m.pages[k] != off && (k >= m.ifds.size() || m.ifds[k] != off)) ++k;
                return k;
            };
            size_t per = 1;
            if (!contiguous) {  // preserve the existing multi-IFD block layout convention
                if (m.pages.size() % size_t(g.rows)) continue;
                per = m.pages.size() / size_t(g.rows);
            } else if (C > 1) {
                // The only possible block wider than one page in an ImageJ
                // hyperstack is its channels at a given (t,z). Require the
                // rows to cover the entire declared stack at those starts,
                // not merely have a count that happens to divide the pages.
                std::vector<size_t> starts;
                starts.reserve(g.offsets.size());
                for (uint64_t off : g.offsets) starts.push_back(pageIndex(off));
                std::sort(starts.begin(), starts.end());
                const auto covers = [&](size_t width) {
                    if (m.pages.size() % width || starts.size() != m.pages.size() / width) return false;
                    for (size_t k = 0; k < starts.size(); ++k)
                        if (starts[k] != k * width) return false;
                    return true;
                };
                if (m.pages.size() == pagePtr.size() && covers(size_t(C))) per = size_t(C);
                else if (!covers(1))
                    note += fmt("Incomplete or ambiguous single-IFD frames.csv for %s; only addressed pages are marked filled. ", file.c_str());
            }  // a single-channel contiguous stack always has one page per block
            for (uint64_t off : g.at) {
                const size_t k = pageIndex(off);
                if (k + per > m.pages.size()) continue;
                // (a PackBits page: its first strip's byte alone, as the pages are smaller than px * 2 and the next
                // page may begin within that)
                const bool packedPages = unpack_ && !unpack_->packed.empty();
                for (size_t j = k; j < k + per; ++j) {
                    const uintptr_t a = reinterpret_cast<uintptr_t>(m.data + m.pages[j]);
                    filled_.push_back({a, a + (packedPages ? 1 : px * 2)});
                }
                ++filledFound;
            }
        }
    }
    std::sort(filled_.begin(), filled_.end());
    if (filledBlocks < 0 && rows > 0) filledBlocks = filledFound;  // no count in session.json (cut short): the CSV's
    if (filledBlocks > filledFound) note += fmt("%d of %d missing blocks have unknown locations in frames.csv. ", filledBlocks - filledFound, filledBlocks);
}

void Recording::defaultChannelNumbers() {
    if (int(chNo.size()) == adCh) return;
    chNo.clear();
    for (int c = 0; c < adCh; ++c) chNo.push_back(c + 1);
}

void Recording::readSession(const fs::path& sessionFile, bool channelsKnown) {
    std::ifstream sj(sessionFile);
    if (sj) {
        try {
            sj >> session;
            const auto& sc = session.at("scan");
            std::vector<int> saved;
            for (const auto& v : sc.value("channels_saved", nlohmann::json::array())) saved.push_back(v.get<int>());
            const int ch = !saved.empty() ? int(saved.size()) : sc.value("channels", 0);
            if (!channelsKnown && ch > 0 && C % ch == 0) adCh = ch;
            if (!saved.empty() && int(saved.size()) == adCh) chNo = saved;
            if (session.contains("extra") && session["extra"].contains("detectors"))
                for (const auto& d : session["extra"]["detectors"]) {
                    const int n = d.value("channel", -1) + 1;  // from 0 there, the detector number here
                    if (n < 1) continue;
                    if (d.contains("label")) chLabel[n] = d.value("label", std::string());
                    if (d.contains("colour_place")) chPlace[n] = d.value("colour_place", n - 1);
                    if (d.contains("pmt")) chPmt[n] = d.value("pmt", n - 1);
                    if (d.contains("delayed")) chDelayed[n] = d.value("delayed", false);
                }
            std::map<int, std::string> names;
            if (session.contains("extra") && session["extra"].contains("path_switch"))
                for (const auto& p : session["extra"]["path_switch"].value("paths", nlohmann::json::array()))
                    names[p.value("path", -1)] = fmt("Path %d %s", p.value("pattern", -1), p.value("name", "").c_str());
            const int beams = std::max(1, sc.value("beams", 1));
            for (const auto& p : sc.value("planes", nlohmann::json::array())) {
                const int path = p.value("path", 0), beam = p.value("beam", 0);
                const int s = path * beams + beam;  // the signal block
                std::string n = names.count(path) ? names[path] : fmt("Path %d", path);
                if (beams > 1) n += fmt(" beam %d", beam);
                if (s >= int(planeNames.size())) planeNames.resize(size_t(s) + 1);
                planeNames[size_t(s)] = n;
            }
            if (planeNames.size() <= 1 && names.empty()) planeNames.clear();  // one plane, no path named: no label
            // The acquisition software's TIFF with the delayed channels as slices: the channels by their direct
            // channel (its name and colour), the planes "Path 0", "Path 0 delayed", ...
            const nlohmann::json& dt = session.contains("data") ? session["data"].value("tiff", nlohmann::json()) : nlohmann::json();
            if (channelsKnown && dt.is_object() && dt.contains("time_multiplex")) {
                const auto tc = dt["time_multiplex"].value("channels", nlohmann::json::array());
                const auto ts = dt["time_multiplex"].value("slices", nlohmann::json::array());
                if (int(tc.size()) == adCh && int(ts.size()) == planes) {
                    chNo.clear();
                    for (const auto& c : tc) chNo.push_back(c.value("direct", 0));
                    planeNames.clear();
                    for (const auto& s : ts) {
                        const int path = s.value("path", 0);
                        planeNames.push_back((names.count(path) ? names[path] : fmt("Path %d", path)) + (s.value("delayed", false) ? " delayed" : ""));
                    }
                    lanesAsPlanes = true;
                }
            }
            readSampling(sc);
        } catch (const std::exception&) {
            planeNames.clear();  // not ours, or not readable: no names
        }
    }
}

void Recording::readSnapJson(const fs::path& file) {
    std::ifstream in(file);
    if (!in) return;
    try {
        nlohmann::json j;
        in >> j;
        if (j.contains("snap") && j["snap"].contains("sampling")) readSampling(j["snap"]["sampling"]);
        // The channels' names (images[].label by detector number from 1) and colour places (detectors[],
        // channel from 0), as session.json's extra.detectors for a recording.
        if (j.contains("snap") && j["snap"].contains("images"))
            for (const auto& im : j["snap"]["images"])
                if (im.contains("channel") && im.contains("label")) chLabel[im["channel"].get<int>()] = im["label"].get<std::string>();
        if (j.contains("detectors"))
            for (const auto& d : j["detectors"])
                if (d.contains("colour_place")) chPlace[d.value("channel", -1) + 1] = d.value("colour_place", 0);
    } catch (const std::exception&) {
    }
}

void Recording::readSampling(const nlohmann::json& sc) {
    gapMask.clear(), gapsPerFrame = 0;
    if (!sc.is_object() || !sc.contains("samples_per_pixel") || !sc["samples_per_pixel"].is_object()) return;
    const nlohmann::json& sp = sc["samples_per_pixel"];
    std::vector<uint32_t> n[2];
    try {
        if (sp.contains("forward")) n[0] = sp["forward"].get<std::vector<uint32_t>>();
        if (sp.contains("backward")) n[1] = sp["backward"].get<std::vector<uint32_t>>();
    } catch (const std::exception&) {
        return;
    }
    if (int(n[0].size()) != W || (!n[1].empty() && int(n[1].size()) != W) || W <= 0 || H <= 0) return;
    const int L = sc.value("lines_per_frame", 0);
    const bool both = !n[1].empty(), parity = both && L > 0 && L % 2 == 0;
    gapMask.assign((size_t(W) * H + 63) / 64, 0);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const bool gap = !both ? n[0][size_t(x)] == 0
                             : parity ? n[y & 1][size_t(x)] == 0
                                      : n[0][size_t(x)] == 0 && n[1][size_t(x)] == 0;
            if (!gap) continue;
            const size_t i = size_t(y) * W + x;
            gapMask[i >> 6] |= uint64_t(1) << (i & 63);
            ++gapsPerFrame;
        }
}

bool Recording::nd2Checked(const uint16_t* p) const {
    const Nd2Check& c = *nd2Check_;
    const auto it = c.index.find(p);
    if (it == c.index.end()) return true;
    std::atomic<uint8_t>& s = c.state[it->second];
    uint8_t v = s.load(std::memory_order_relaxed);
    if (!v) {
        const uint64_t pixels = uint64_t(reinterpret_cast<const uint8_t*>(p) - c.data);
        v = nd2::frameHeaderOk(c.data, c.size, pixels, c.nameBytes, c.dataBytes) ? 1 : 2;
        s.store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

bool Recording::marks(const uint16_t* p, size_t& at, uint16_t v[4]) const {
    for (const auto& k : kids_)
        if (k->marks(p, at, v)) return true;
    if (!dcimgMarks_ || !p) return false;
    const DcimgMarks& f = *dcimgMarks_;
    const auto* a = reinterpret_cast<const uint8_t*>(p);
    if (a < f.data || uint64_t(a - f.data) < f.info.first) return false;  // not in the file (a copy)
    const uint64_t off = uint64_t(a - f.data) - f.info.first;
    if (off % f.info.stride || off / f.info.stride >= uint64_t(f.info.frames)) return false;
    const int k = int(off / f.info.stride);
    uint8_t m[8];
    std::memcpy(m, f.data + dcimg::markAt(f.info, k), 8);
    if (!dcimg::fix(m, f.data + dcimg::footerAt(f.info, k))) return false;  // no mark in this frame
    at = size_t(f.info.markAt);
    std::memcpy(v, m, 8);
    return true;
}

void Recording::dcimgFixRead(uint64_t at, size_t bytes, uint8_t* dst) const {
    const DcimgMarks& f = *dcimgMarks_;
    const dcimg::Info& in = f.info;
    const uint64_t end = at + bytes;
    for (uint64_t k = at > in.first ? (at - in.first) / in.stride : 0; k < uint64_t(in.frames); ++k) {
        const uint64_t mark = dcimg::markAt(in, int(k));
        if (mark >= end) break;
        if (mark + 8 <= at) continue;
        // The mark as the file has it (the read-only mapping): only a frame that has one, and the bytes of it that are in
        // dst (a read that cuts through it too)
        uint8_t m[8];
        std::memcpy(m, f.data + mark, 8);
        if (!dcimg::fix(m, f.data + dcimg::footerAt(in, int(k)))) continue;
        for (uint64_t b = 0; b < 8; ++b)
            if (mark + b >= at && mark + b < end) dst[mark + b - at] = m[b];
    }
}

bool Recording::readRun(const void* p, size_t bytes, std::vector<uint8_t>& dst) const {
    for (const auto& k : kids_)  // (a run in one member's file: read there; across two: not, the mapping then)
        if (k->readRun(p, bytes, dst)) return true;
    if (!kids_.empty()) return false;
    if (unpack_ || !p || !bytes) return false;
    try {
        dst.resize(bytes);
    } catch (const std::bad_alloc&) {
        dst = std::vector<uint8_t>();
        return false;
    }
    if (readAt(p, bytes, dst.data())) return true;
    dst = std::vector<uint8_t>();  // (not left there unused: on the Mac every time)
    return false;
}

void Recording::release(OwnFile& own) {
#ifdef _WIN32
    if (own.handle) CloseHandle(static_cast<HANDLE>(own.handle));
#endif
    // The handle only: buf kept (readPlane passes buf as readAt's dst, and readAt switching files called this,
    // freeing the buffer being read into).
    own.base = nullptr, own.handle = nullptr;
}

bool Recording::readAt(const void* p, size_t bytes, uint8_t* dst, OwnFile* own) const {
    for (const auto& k : kids_)  // the member whose file it is in (one that is not: false at once)
        if (k->readAt(p, bytes, dst, own)) return true;
    if (!kids_.empty()) return false;
    // (a TIFF's pages fixed in place: read as they are in the file, readPlane fixes them)
    if ((unpack_ && !unpack_->inPlace) || !p || !bytes || !dst) return false;
    const auto* a = static_cast<const uint8_t*>(p);
    HANDLE file = INVALID_HANDLE_VALUE;
    uint64_t at = 0;
    const uint8_t* foundBase = nullptr;
    const auto in = [&](HANDLE h, const void* base, uint64_t size) {
        const auto* b = static_cast<const uint8_t*>(base);
        if (!b || a < b || uint64_t(a - b) + bytes > size) return false;
        file = h, at = uint64_t(a - b), foundBase = b;
        return true;
    };
    // the caller's own handle on the file at base (another file than its last: that one closed)
    const auto ownHandle = [&](const fs::path& path, const void* base) {
#ifndef _WIN32
        (void)path, (void)base;  // (macOS: pread on the recording's descriptor, which keeps no position)
        return;
#endif
        if (!own) return;
        if (own->base != base) {
            release(*own);
            // From the mapped file's own handle (by its path, a file replaced there since was read with the
            // first one's offsets); not reopened: the recording's handle, as without it.
            (void)path;
#ifdef _WIN32
            const HANDLE h = file == INVALID_HANDLE_VALUE ? INVALID_HANDLE_VALUE
                                                          : ReOpenFile(file, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, 0);
            if (h != INVALID_HANDLE_VALUE) own->base = base, own->handle = h;
#endif
        }
        if (own->handle) file = static_cast<HANDLE>(own->handle);  // (not opened: the recording's, as without it)
    };
    bool found = false;
    for (const Part& q : parts)  // (a .dat's too since readPlane: threads reading its frames at once)
        if (!found && (found = in(q.file, q.data, q.values * 2))) ownHandle(q.dat, q.data);
    for (const Mapped& m : mapped_)
        if (!found && (found = in(m.file, m.data, m.size))) ownHandle(m.path, m.data);
    if (!found || file == INVALID_HANDLE_VALUE) return false;
    uint8_t* d = dst;
    const uint64_t at0 = at;
    const size_t bytes0 = bytes;
#ifndef _WIN32
    // macOS (2026-11-28: a 9 GB ScanImage 4 recording, its pages fixed in place in a copy-on-write view, took 7 to 10 s
    // longer to measure the motion than the same values unfixed; read here and fixed in the buffer instead)
    const int fd = CompatFileDescriptor(file);
    if (fd < 0) return false;
    while (bytes) {
        const ssize_t got = ::pread(fd, d, std::min<size_t>(bytes, size_t(1) << 30), off_t(at));
        if (got <= 0) return false;
        d += got, at += uint64_t(got), bytes -= size_t(got);
    }
#else
    while (bytes) {
        OVERLAPPED o{};
        o.Offset = DWORD(at & 0xffffffffu), o.OffsetHigh = DWORD(at >> 32);
        const DWORD want = DWORD(std::min<size_t>(bytes, size_t(1) << 30));
        DWORD got = 0;
        if (!ReadFile(file, d, want, &got, &o) || !got) return false;
        d += got, at += got, bytes -= got;
    }
#endif
    if (dcimgMarks_ && foundBase == dcimgMarks_->data) dcimgFixRead(at0, bytes0, dst);  // the file's marks put back (marks())
    return true;
}

size_t Recording::planeVerificationHeaderBytes() const {
    size_t bytes = nd2Check_ ? 24 + size_t(nd2Check_->nameBytes) : 0;
    for (const auto& k : kids_) bytes = std::max(bytes, k->planeVerificationHeaderBytes());
    return bytes;
}

int Recording::readPlane(int t, int z, int c, uint16_t* dst, OwnFile& own) const {
    if (!kids_.empty()) {
        const Recording* k = memberAt(t);
        return k ? k->readPlane(t, z, c, dst, own) : -1;
    }
    if ((unpack_ && !unpack_->inPlace) || !dst) return 0;
    const uint16_t* p=pageAddress(t,z,c); // defer ND2 header verification to the actual read
    if (!p) return -1;
    const size_t bytes = size_t(W) * size_t(H) * 2;
    if (nd2Check_) {
        const Nd2Check& n = *nd2Check_;
        const auto it = n.index.find(p);
        std::atomic<uint8_t>* s = it == n.index.end() ? nullptr : &n.state[it->second];
        const uint8_t v = s ? s->load(std::memory_order_relaxed) : 1;
        if (v == 2) return -1;
        if (v == 0) {  // its header (just before the pixels) read with it, checked as nd2Checked checks it
            const uint64_t head = 16 + uint64_t(n.nameBytes) + 8, pixels = uint64_t(reinterpret_cast<const uint8_t*>(p) - n.data);
            if (pixels < head) return s->store(2, std::memory_order_relaxed), -1;
            try {
                own.buf.resize(size_t(head) + bytes);
            } catch (const std::bad_alloc&) {
                return 0;
            }
            if (!readAt(n.data + (pixels - head), size_t(head) + bytes, own.buf.data(), &own)) return 0;
            const bool ok = nd2::frameHeaderOkAt(own.buf.data(), n.size, pixels, n.nameBytes, n.dataBytes);
            s->store(ok ? 1 : 2, std::memory_order_relaxed);
            if (!ok) return -1;
            std::memcpy(dst, own.buf.data() + head, bytes);
            return 1;
        }
    }
    if (!readAt(p, bytes, reinterpret_cast<uint8_t*>(dst), &own)) return 0;
    if (unpack_) unpack_->fix(dst, size_t(W) * size_t(H));  // (inPlace: a TIFF's page read as it is in the file)
    return 1;
}

bool Recording::join(std::vector<std::shared_ptr<Recording>> members, const std::string& stem, std::string& err) {
    if (members.empty() || !members[0]) return err = "no recording to join", false;
    const Recording& a = *members[0];
    std::string zeros;  // the members' AD zeros where they differ (a .dat's own): shown with the first's, said so
    for (size_t i = 1; i < members.size(); ++i) {
        if (!members[i]) return err = fmt("recording %zu: not opened", i + 1), false;
        const Recording& b = *members[i];
        if (b.cfg.adZero != a.cfg.adZero) zeros += fmt(" %zu: %.0f", i + 1, b.cfg.adZero);
        // TIFFs whose 0 V differ (one the acquisition software's, one another's, 2026-12-10): the first's would shift the
        // other's values by the difference in its traces and exports
        if (a.tiff && b.cfg.adZero != a.cfg.adZero)
            return err = fmt("recording %zu: AD zero %g, not as the first's (%g): not joined", i + 1, b.cfg.adZero, a.cfg.adZero), false;
        if (b.W != a.W || b.H != a.H || b.C != a.C || b.Z != a.Z || b.adCh != a.adCh || b.planes != a.planes)
            return err = fmt("recording %zu: %d x %d px, %d planes x %d ch, not as the first's (%d x %d, %d x %d)", i + 1, b.W, b.H, b.planes,
                             b.adCh, a.W, a.H, a.planes, a.adCh),
                   false;
        if (b.valueShift != a.valueShift || b.rigColours != a.rigColours || b.framesPerCycle != a.framesPerCycle || b.tiff != a.tiff)
            return err = fmt("recording %zu: not of the first's kind (file type, values, planes by frame)", i + 1), false;
    }
    // The first's axes, channels and scale (planeFrame, the window's controls); its own files none (its members')
    cfg = a.cfg, W = a.W, H = a.H, C = a.C, Z = a.Z, joinCode = kT, adCh = a.adCh, planes = a.planes;
    planeNames = a.planeNames, session = a.session, chNo = a.chNo, chLabel = a.chLabel, chPlace = a.chPlace, chPmt = a.chPmt;
    chDelayed = a.chDelayed, lanesAsPlanes = a.lanesAsPlanes, tiff = a.tiff, scaleKnown = a.scaleKnown, scaleGiven = a.scaleGiven;
    pageOrder = a.pageOrder, objectiveResolution = a.objectiveResolution, timeGatedChannels = a.timeGatedChannels;
    headerRate = a.headerRate, headerRateFrom = a.headerRateFrom, statedRate = a.statedRate, timedRate = a.timedRate;
    fileStep[0] = a.fileStep[0], fileStep[1] = a.fileStep[1], nd2 = a.nd2, dcimg = a.dcimg, displayMax = a.displayMax;
    valueShift = a.valueShift, rigColours = a.rigColours, cameraOffset = a.cameraOffset, framesPerCycle = a.framesPerCycle;
    gapMask = a.gapMask, gapsPerFrame = a.gapsPerFrame;
    kids_ = std::move(members);
    kidT0_.clear();
    T = 0;
    double recordS = 0;
    filledBlocks = 0, filledFound = 0;
    note.clear(), source.clear();
    for (const auto& k : kids_) {
        kidT0_.push_back(T);
        T += k->T;
        recordS = recordS >= 0 && k->cfg.recordS >= 0 ? recordS + k->cfg.recordS : -1;
        filledBlocks = filledBlocks >= 0 && k->filledBlocks >= 0 ? filledBlocks + k->filledBlocks : -1;
        filledFound += k->filledFound;
        if (!k->note.empty()) note += k->firstFile().filename().u8string() + ": " + k->note;
        if (!k->source.empty()) source += (source.empty() ? "" : "\n") + k->source;
    }
    cfg.recordS = recordS;
    sessionName = stem + "_session";
    joinFrameSeconds();
    note = fmt("%zu recordings joined (%d frames). ", kids_.size(), T) + note;
    // (Signal Extraction takes each one's own AD zero; here the display, projections and ROI traces take the first's)
    if (!zeros.empty()) note += fmt("AD zero differs (1: %.0f;%s): shown with the first's. ", a.cfg.adZero, zeros.c_str());
    return true;
}

// Each member's times one after another, a member's first at the last one's end plus its own frame interval (the
// times are from each one's start: going on from 0 again would not be in order).
void Recording::joinFrameSeconds() {
    frameSeconds.clear();
    double at = 0;
    for (const auto& k : kids_) {
        const std::vector<double>& s = k->frameSeconds;
        if (s.size() != size_t(k->T)) return frameSeconds.clear();  // a member without its frames' times: none
        const double dt = s.size() > 1 ? (s.back() - s.front()) / double(s.size() - 1) : 0;
        const double shift = frameSeconds.empty() ? -s.front() : at + dt - s.front();
        for (double v : s) frameSeconds.push_back(v + shift);
        at = frameSeconds.back();
    }
}

bool Recording::readScanPlane(int t, int z, int c, float* dst, std::vector<uint16_t>& scratch, OwnFile& own, ScanReadTiming* timing,
                             const scan::ScanCorrection* shortPhase,int64_t ordinal) const {
    if (!kids_.empty()) {
        const Recording* k = memberAt(t);
        return k && k->readScanPlane(t,z,c,dst,scratch,own,timing,shortPhase,ordinal);
    }
    // A PackBits page whose strips do not give the whole page: not read
    if (tiff && unpack_ && unpack_->packedState && packedBroken(pageAddress(t,z,c))) return false;
    using Clock=std::chrono::steady_clock;
    const auto start=Clock::now();
    auto conversionStart=start;
    auto readDone=[&]{if(timing){conversionStart=Clock::now();timing->read+=std::chrono::duration<double>(conversionStart-start).count();}};
    auto converted=[&]{if(timing)timing->convert+=std::chrono::duration<double>(Clock::now()-conversionStart).count();};
    auto fused=[&](const uint16_t* p,bool signedRaw,int shift,double offset){
        shortPhase->frameRaw(ordinal,p,dst,signedRaw,shift,offset);
        if(timing)timing->fused+=std::chrono::duration<double>(Clock::now()-conversionStart).count();
    };
    if (!dst || t < 0 || t >= T || z < 0 || z >= Z || c < 0 || c >= C) return false;
    const size_t px = size_t(W)*H;
    scratch.resize(px);
    if (tiff && unpack_ && (unpack_->signed16 || unpack_->sub)) {
        // The normal reader maps true SI4 int16 into the viewer's 0..32767 range,
        // and clips ImageJ values below its offset. The scan experiment instead
        // reads the original bytes (also for odd-offset TIFFs) so neither is clipped.
        const uint16_t* p = pageAddress(t,z,c);
        if (!p) return false;
        if (!unpack_->packed.empty())  // PackBits: the page decoded again, its values not yet clipped
            decodePacked(size_t(p-unpack_->data)/px,reinterpret_cast<uint8_t*>(scratch.data()));
        else {
            const uint8_t* src = unpack_->inPlace ? reinterpret_cast<const uint8_t*>(p) :
                                 unpack_->from[size_t(p-unpack_->data)/px];
            if (!readAt(src,px*2,reinterpret_cast<uint8_t*>(scratch.data()),&own))
                std::memcpy(scratch.data(),src,px*2);
        }
        if (unpack_->swap)
            for (auto& v : scratch) v = uint16_t(v << 8 | v >> 8);
        readDone();
        if(shortPhase){fused(scratch.data(),unpack_->signed16,0,unpack_->signed16?0.:double(unpack_->sub)+cfg.adZero);return true;}
        if (unpack_->signed16)
            for (size_t i = 0; i < px; ++i) dst[i] = float(int(scratch[i])-(scratch[i]&0x8000?65536:0));
        else
            for (size_t i = 0; i < px; ++i) dst[i] = float(double(scratch[i])-unpack_->sub-cfg.adZero);
        converted(); return true;
    }
    const int got = readPlane(t,z,c,scratch.data(),own);
    if (got < 0) return false;
    const uint16_t* p = got == 1 ? scratch.data() : plane(t,z,c);
    if (!p) return false;
    readDone();
    size_t at=0;uint16_t v[4];const bool marked=!got&&marks(p,at,v);
    if(shortPhase&&!marked){fused(p,false,valueShift,cfg.adZero);return true;}
    for (size_t i = 0; i < px; ++i) dst[i] = float(valueOf(*this,p[i])-cfg.adZero);
    if(marked)for (int k = 0; k < 4 && at+k < px; ++k) dst[at+k] = float(valueOf(*this,v[k])-cfg.adZero);
    converted();
    if(shortPhase){const auto start=Clock::now();shortPhase->frame(ordinal,dst,dst);if(timing)timing->fused+=std::chrono::duration<double>(Clock::now()-start).count();}
    return true;
}

std::string Recording::planeName(int s) const {
    if (s < int(planeNames.size()) && !planeNames[size_t(s)].empty()) return planeNames[size_t(s)];
    return planes > 1 ? fmt("Path %d", s) : "";
}

bool Recording::mapFile(Mapped& m, std::string& err) {
    // (read from its copy in the local cache when there is one: local_cache.h; m.path stays the file's own)
    m.file = CreateFileW(neo2p::core::localcache::readFrom(m.path).wstring().c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                         OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (m.file == INVALID_HANDLE_VALUE) return err = "Cannot open: " + u8(m.path), false;
    LARGE_INTEGER size{};
    GetFileSizeEx(m.file, &size);
    m.size = uint64_t(size.QuadPart);
    if (!m.size) return err = "Empty file: " + u8(m.path), false;
    m.map = CreateFileMappingW(m.file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (m.map) m.data = static_cast<const uint8_t*>(MapViewOfFile(m.map, FILE_MAP_READ, 0, 0, 0));
    if (!m.data) return err = "Cannot read (cannot map into memory): " + u8(m.path), false;
    return true;
}

bool Recording::map(Part& p, std::string& err) {
    p.file = CreateFileW(neo2p::core::localcache::readFrom(p.dat).wstring().c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                         OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (p.file == INVALID_HANDLE_VALUE) return err = "Cannot open: " + u8(p.dat), false;
    LARGE_INTEGER size{};
    GetFileSizeEx(p.file, &size);
    p.values = uint64_t(size.QuadPart) / 2;
    if (!p.values) return true;  // empty: nothing to map
    p.map = CreateFileMappingW(p.file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (p.map) p.data = static_cast<const uint16_t*>(MapViewOfFile(p.map, FILE_MAP_READ, 0, 0, 0));
    if (!p.data) return err = "Cannot read (cannot map into memory): " + u8(p.dat), false;
    return true;
}

bool isNd2(const fs::path& p) {
    std::string ext = p.extension().u8string();
    for (char& ch : ext) ch = char(std::tolower((unsigned char)ch));
    return ext == ".nd2";
}

bool isDcimg(const fs::path& p) {
    std::string ext = p.extension().u8string();
    for (char& ch : ext) ch = char(std::tolower((unsigned char)ch));
    return ext == ".dcimg";
}

std::vector<Entry> recordingsIn(const fs::path& dir, const std::string& prefix) {
    std::vector<Entry> out;
    std::error_code ec;
    std::vector<std::string> names;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        const std::string f = e.path().filename().u8string();
        if (!e.is_regular_file(ec) || f.size() < 12 || f.compare(0, 7, "Config_") != 0 || f.compare(f.size() - 4, 4, ".txt") != 0) continue;
        const std::string name = f.substr(7, f.size() - 11);
        if (fs::exists(dir / fs::u8path(name + ".dat"), ec)) names.push_back(name);
    }
    std::sort(names.begin(), names.end());
    std::map<std::string, std::map<int, std::string>> series;  // base -> part -> name
    static const std::regex partRe("^(.*)_([0-9]+)$");
    for (const std::string& n : names) {
        std::smatch m;
        if (std::regex_match(n, m, partRe)) series[m[1].str()][std::atoi(m[2].str().c_str())] = n;
    }
    std::vector<bool> used(names.size(), false);
    for (const auto& [base, ps] : series) {
        if (ps.begin()->first != 0 || ps.rbegin()->first != int(ps.size()) - 1) continue;  // not 0 .. n-1
        Entry e;
        e.folder = dir;
        e.name = base;
        for (const auto& [k, n] : ps) {
            e.configs.push_back(dir / fs::u8path("Config_" + n + ".txt"));
            used[size_t(std::find(names.begin(), names.end(), n) - names.begin())] = true;
        }
        e.label = prefix + base + (ps.size() > 1 ? fmt(" (%zu parts)", ps.size()) : "");
        out.push_back(e);
    }
    for (size_t i = 0; i < names.size(); ++i)
        if (!used[i]) {
            Entry e;
            e.folder = dir;
            e.name = names[i];
            e.configs.push_back(dir / fs::u8path("Config_" + names[i] + ".txt"));
            e.label = prefix + names[i];
            out.push_back(e);
        }
    // TIFFs without a .dat of the same name (the acquisition software's TIFF-only recordings, Snaps, others).
    std::vector<std::string> tifs;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        std::string ext = e.path().extension().u8string();
        for (char& ch : ext) ch = char(std::tolower((unsigned char)ch));
        if (!e.is_regular_file(ec) || (ext != ".tif" && ext != ".tiff")) continue;
        if (!fs::exists(dir / fs::u8path(e.path().stem().u8string() + ".dat"), ec)) tifs.push_back(e.path().filename().u8string());
    }
    std::sort(tifs.begin(), tifs.end());
    // A Snap's TIFFs (snapNameRe). The channel from snap.json beside them (images[].channel, the detector
    // number from 1) when it lists the file: from 2026-10-23 the names count from 0 (ch0, ch0-delayed) and
    // older ones from 1; else from the names (SnapNames).
    const std::regex& snapRe = snapNameRe();
    std::map<std::string, int> snapChannel;
    {
        std::ifstream sj(dir / "snap.json");
        try {
            nlohmann::json j;
            if (sj && (sj >> j, true) && j.contains("snap") && j["snap"].contains("images"))
                for (const auto& im : j["snap"]["images"])
                    if (im.contains("file") && im.contains("channel")) snapChannel[im["file"].get<std::string>()] = im["channel"].get<int>();
        } catch (const std::exception&) {
            snapChannel.clear();  // not readable: the names' numbers
        }
    }
    std::map<std::string, Entry> snaps;
    std::map<std::string, SnapNames> snapNames;  // by Snap
    for (const std::string& f : tifs) {
        const std::string stem = fs::u8path(f).stem().u8string();
        std::smatch m;
        if (std::regex_match(stem, m, snapRe)) snapNames[m[1].str()].see(std::atoi(m[4].str().c_str()), m[5].matched);
    }
    std::map<std::string, std::map<int, std::string>> tparts;
    for (const std::string& f : tifs) {
        const std::string stem = fs::u8path(f).stem().u8string();
        std::smatch m;
        if (std::regex_match(stem, m, snapRe)) {
            Entry& g = snaps[m[1].str()];
            g.tiffs.push_back(dir / fs::u8path(f));
            const auto known = snapChannel.find(f);
            g.roles.push_back({m[3].matched ? std::atoi(m[3].str().c_str()) : -1,
                               known != snapChannel.end() ? known->second
                                                          : snapNames[m[1].str()].detector(std::atoi(m[4].str().c_str()), m[5].matched)});
        } else if (std::regex_match(stem, m, partRe)) {
            tparts[m[1].str()][std::atoi(m[2].str().c_str())] = f;
        } else {
            tparts[stem][-1] = f;  // by itself
        }
    }
    for (auto& [base, g] : snaps) {
        g.folder = dir;
        g.name = base;
        g.label = prefix + base + fmt(" (Snap TIFF %zu)", g.tiffs.size());
        out.push_back(g);
    }
    for (const auto& [base, ps] : tparts) {
        const bool series = ps.begin()->first == 0 && ps.rbegin()->first == int(ps.size()) - 1;
        for (const auto& [k, f] : ps) {
            if (series && k > 0) continue;
            Entry e;
            e.folder = dir;
            e.name = series ? base : fs::u8path(f).stem().u8string();
            if (series)
                for (const auto& [k2, f2] : ps) e.tiffs.push_back(dir / fs::u8path(f2));
            else
                e.tiffs.push_back(dir / fs::u8path(f));
            e.label = prefix + e.name + (e.tiffs.size() > 1 ? fmt(" (TIFF %zu parts)", e.tiffs.size()) : std::string(" (TIFF)"));
            out.push_back(e);
        }
    }
    // Nikon ND2s (nd2.h, 2026-11-02) and Hamamatsu DCIMGs (dcimg.h, 2026-11-19): each by itself, its file in tiffs.
    for (const auto& f : fs::directory_iterator(dir, ec)) {
        if (!f.is_regular_file(ec) || !isCameraFile(f.path())) continue;
        Entry e;
        e.folder = dir;
        e.name = f.path().stem().u8string();
        e.tiffs.push_back(f.path());
        e.label = prefix + e.name + (isNd2(f.path()) ? " (ND2)" : " (DCIMG)");
        out.push_back(e);
    }
    std::sort(out.begin(), out.end(), [](const Entry& a, const Entry& b) { return a.label < b.label; });
    // XYZ-tiling's tiles (<base>_rNNcMM from the acquisition software): an entry putting them together, first.
    static const std::regex tileRe("^(.*)_r([0-9]+)c([0-9]+)$");
    std::map<std::string, Entry> groups;
    for (const Entry& e : out) {
        std::smatch m;
        if (!std::regex_match(e.name, m, tileRe)) continue;
        Entry& g = groups[m[1].str()];
        g.tiles.push_back(e);
        g.row.push_back(std::atoi(m[2].str().c_str()));
        g.col.push_back(std::atoi(m[3].str().c_str()));
    }
    std::vector<Entry> all;
    for (auto& [base, g] : groups) {
        if (g.tiles.size() < 2) continue;
        g.mosaic = true;
        g.folder = dir;
        g.name = base;
        g.configs = g.tiles[0].configs;
        g.label = prefix + base + fmt(" (%d x %d tiles stitched)", *std::max_element(g.row.begin(), g.row.end()),
                                      *std::max_element(g.col.begin(), g.col.end()));
        all.push_back(std::move(g));
    }
    all.insert(all.end(), out.begin(), out.end());
    return all;
}

fs::path sessionFileOf(const Entry& e) { return e.folder / fs::u8path(e.name + "_session.json"); }

TiffOwner tiffOwner(const std::vector<fs::path>& files) {
    TiffOwner o;
    if (files.empty()) return o;
    std::error_code ec;
    const std::vector<Entry> entries = recordingsIn(files[0].parent_path(), "");
    // The file itself (its name as the file system has it, a letter's case another), not its spelling
    const auto same = [&](const fs::path& a, const fs::path& b) { return a.filename() == b.filename() || fs::equivalent(a, b, ec); };
    for (const Entry& e : entries) {
        if (e.mosaic) continue;
        std::vector<int> at;
        for (const fs::path& f : files) {
            int k = -1;
            for (size_t i = 0; i < e.tiffs.size() && k < 0; ++i)
                if (same(e.tiffs[i], f)) k = int(i);
            if (k < 0) break;
            at.push_back(k);
        }
        if (at.size() != files.size()) continue;
        if (!e.roles.empty())
            for (int k : at) o.roles.push_back(e.roles[size_t(k)]);
        const fs::path s = sessionFileOf(e);
        if (files.size() == e.tiffs.size()) o.session = s;
        else o.rig = fs::exists(s, ec);
        return o;
    }
    if (files.size() == 1) {  // not listed: its own
        o.session = files[0].parent_path() / (files[0].stem().wstring() + L"_session.json");
        return o;
    }
    // Files of several recordings: each one's session.json; all with or all without (else not one recording)
    std::string with, without;
    for (const fs::path& f : files) {
        fs::path s = f.parent_path() / (f.stem().wstring() + L"_session.json");
        for (const Entry& e : entries)
            for (const fs::path& t : e.tiffs)
                if (!e.mosaic && same(t, f)) s = sessionFileOf(e);
        std::string& list = fs::exists(s, ec) ? with : without;
        list += (list.empty() ? "" : ", ") + f.filename().u8string();
    }
    o.rig = !with.empty();
    if (!with.empty() && !without.empty())
        o.mixed = "the acquisition software's (" + with + ") and others (" + without + "): not read as one recording";
    return o;
}

fs::path cacheBase(const Recording& r) {
    const fs::path first = r.firstFile();
    return first.empty() ? fs::path() : first.parent_path() / "_cached";
}

std::string pageOrderFolder(const Recording& r) {  // pageOrder: "slices=<n>,..."
    int n = 0;
    return std::sscanf(r.pageOrder.c_str(), "slices=%d", &n) == 1 ? fmt("slices_%d", n) : std::string();
}

fs::path cacheDir(const Recording& r) {
    fs::path b = cacheBase(r);
    if (const std::string order = pageOrderFolder(r); !b.empty() && !order.empty()) b /= order;
    return b.empty() || r.framesPerCycle <= 1 ? b : b / fmt("planes_by_frame_%d", r.framesPerCycle);
}

fs::path cachedOrBeside(const Recording& r, const std::string& file) {
    const fs::path d = cacheDir(r);
    if (d.empty()) return {};
    std::error_code ec;
    const fs::path beside = r.firstFile().parent_path() / fs::u8path(file);
    if (r.framesPerCycle <= 1 && r.pageOrder.empty() && !fs::exists(neo2p::ioPath(d / fs::u8path(file)), ec) && fs::exists(neo2p::ioPath(beside), ec)) return beside;
    return d / fs::u8path(file);
}

fs::path motionCacheFile(const Recording& r,const std::string& base,const std::string& scanId,bool forWrite) {
    const auto d=cacheDir(r);
    if(d.empty())return {};
    const auto legacy=cachedOrBeside(r,base+"_motion.json");
    auto exists=[](const fs::path& p) {
        std::error_code ec;auto binary=p;binary.replace_extension(".f32");
        return fs::exists(neo2p::ioPath(p),ec)||fs::exists(neo2p::ioPath(binary),ec);
    };
    auto fingerprintOf=[](const fs::path& p) {
        MotionTable m;std::string err;
        return m.load(p,err)?m.scanFingerprint:std::string();
    };
    if(!scanId.empty()){
        const auto name=base+"_scan-"+scanId+"_motion.json";
        const auto named=cachedOrBeside(r,name);
        if(forWrite)return d/fs::u8path(name);
        if(exists(named))return named;
        // Older viewers wrote scan tables to the raw name. Read that old
        // file only if its coordinate system is exactly the requested one.
        return exists(legacy)&&fingerprintOf(legacy)==scanId?legacy:named;
    }
    const auto alternate=cachedOrBeside(r,base+"_raw_motion.json");
    if(exists(alternate))return forWrite?d/fs::u8path(base+"_raw_motion.json"):alternate;
    if(forWrite&&exists(legacy)&&!fingerprintOf(legacy).empty())
        return d/fs::u8path(base+"_raw_motion.json");
    return forWrite?d/fs::u8path(base+"_motion.json"):legacy;
}

fs::path planesByFrameFile(const Recording& r, const Entry& e) {
    const fs::path d = cacheBase(r);
    return d.empty() ? fs::path() : d / fs::u8path(e.name + "_planes_by_frame.json");
}

fs::path pixelSizeFile(const Recording& r, const Entry& e) {
    const fs::path d = cacheBase(r);
    return d.empty() ? fs::path() : d / fs::u8path(e.name + "_pixel_size.json");
}

bool savePixelSize(const Recording& r, const Entry& e, double umX, double umY) {
    const fs::path f = pixelSizeFile(r, e);
    if (f.empty()) return false;
    std::error_code ec;
    std::string err;
    if(!neo2p::checkCacheDirectory(f.parent_path(),err)||!neo2p::checkRunFile(f,err))return false;
    if (umX <= 0) return neo2p::removeRunEntry(f, ec), !ec;
    if(!neo2p::ensureCacheDirectory(f.parent_path(),err))return false;
    ExportFile tmp;if(!tmp.create(f,err))return false;
    std::ofstream o(tmp.path, std::ios::binary);
    o << nlohmann::json{{"um_per_px", {umX, umY > 0 ? umY : umX}}, {"what", "the pixel size given by hand in neo2p-view (µm per pixel, x and y)"}}.dump(1) << "\n";
    o.close();return bool(o)&&tmp.publish(f,err);
}

int planesByFrame(const Recording& r, const Entry& e) {
    std::ifstream in(neo2p::ioPath(planesByFrameFile(r, e)));
    try {
        nlohmann::json j;
        if (in && (in >> j, true)) return std::clamp(j.value("planes", 1), 1, 8);
    } catch (const std::exception&) {
    }
    return 1;
}

bool openEntry(Recording& r, const Entry& e, std::string& err, int planesByFrameOverride, OpenProgress* prog) {
    if (!e.joined.empty()) {  // a session: its recordings opened as Signal Extraction opens them, then joined
        std::vector<neo2p::Member> ms;
        if (!neo2p::openSession(e.joined, planesByFrameOverride, ms, err, r.footersLater)) return false;
        std::vector<std::shared_ptr<Recording>> rs;
        for (const neo2p::Member& m : ms) rs.push_back(m.r);
        return r.join(std::move(rs), neo2p::sessionStem(ms), err);
    }
    const bool ok = e.tiffs.size() == 1 && isNd2(e.tiffs[0])     ? r.openNd2(e.tiffs[0], err)
                    : e.tiffs.size() == 1 && isDcimg(e.tiffs[0]) ? r.openDcimg(e.tiffs[0], err)
                    : e.tiffs.empty()                            ? r.open(e.configs, sessionFileOf(e), err)
                                                                 : r.openTiff(e.tiffs, e.roles, sessionFileOf(e), err, prog);
    if (!ok) return false;
    const bool given = planesByFrameOverride > 1;  // asked for explicitly: an error if it cannot be done
    const int n = given ? std::min(planesByFrameOverride, 8) : planesByFrameOverride == 1 || !r.tiff ? 1 : planesByFrame(r, e);
    std::string e2;
    if (n > 1 && !r.splitFrames(n, e2)) {
        if (given) return err = e2, false;
        r.note += e2 + ". ";
    }
    // The pixel size: the file's kept, the one given by hand put in its place
    r.fileStep[0] = r.scaleKnown ? r.cfg.step[1] : 0, r.fileStep[1] = r.scaleKnown ? r.cfg.step[2] : 0;
    r.scaleGiven = false;
    try {
        const fs::path f = pixelSizeFile(r, e);
        std::ifstream in(neo2p::ioPath(f));
        nlohmann::json j;
        if (!f.empty() && in && (in >> j, true) && j.contains("um_per_px") && j["um_per_px"].is_array() && j["um_per_px"].size() == 2) {
            const double x = j["um_per_px"][0].get<double>(), y = j["um_per_px"][1].get<double>();
            if (x > 0 && y > 0 && std::isfinite(x) && std::isfinite(y)) {
                r.cfg.step[1] = x, r.cfg.step[2] = y;
                r.cfg.range[1] = r.W * x, r.cfg.range[2] = r.H * y;
                r.scaleKnown = r.scaleGiven = true;
            }
        }
    } catch (const std::exception&) {  // a broken file: the file's size
    }
    return true;
}

bool openRecording(const fs::path& given, std::vector<Entry>& list, int& pick, std::string& err, OpenProgress* prog) {
    std::error_code ec;
    const fs::path path = fs::absolute(given, ec);  // a bare file name has no folder to list
    fs::path dir = path;
    std::string want, wantFile;
    if (!fs::is_directory(path, ec)) {
        dir = path.parent_path();
        std::string f = path.filename().u8string();
        if (startsWith(f, "Config_") && f.size() > 11) want = f.substr(7, f.size() - 11);
        else if (path.extension() == ".dat") want = path.stem().u8string();
        else wantFile = f;  // a TIFF
    }
    list = recordingsIn(dir, "");
    if (list.empty()) {  // a folder of recordings: those in its folders, newest (name) first
        std::vector<fs::path> subs;
        for (const auto& e : fs::directory_iterator(dir, ec)) {
            // not the results' and caches' folders (as session.cpp / s2p_view.cpp: _cached, post, neo2p..., suite2p..., .*)
            const std::string n = e.path().filename().u8string();
            if (n == "_cached" || n == "post" || startsWith(n, "neo2p") || startsWith(n, "suite2p") || startsWith(n, ".")) continue;
            if (e.is_directory(ec)) subs.push_back(e.path());
        }
        std::sort(subs.begin(), subs.end(), std::greater<>());
        if (prog) prog->total = int(subs.size());
        for (const fs::path& sub : subs) {
            if (prog) prog->done = int(&sub - subs.data());
            auto more = recordingsIn(sub, sub.filename().u8string() + " / ");
            list.insert(list.end(), more.begin(), more.end());
        }
    }
    if (list.empty()) return err = "No recording (Config_*.txt and .dat, TIFF, ND2 or DCIMG) found: " + u8(path), false;
    pick = 0;
    for (size_t i = 0; i < list.size(); ++i) {
        if (list[i].mosaic) continue;
        for (const fs::path& c : list[i].configs)
            if (!want.empty() && c.filename().u8string() == "Config_" + want + ".txt") pick = int(i);
        for (const fs::path& t : list[i].tiffs)
            if (!wantFile.empty() && t.filename().u8string() == wantFile) pick = int(i);
    }
    return true;
}

// The times of T repeats; frameTimes below picks the repeats of a recording split by Planes by frame.
static std::vector<double> frameTimesOf(const Recording& r, int T, const fs::path& timestampCsv) {
    std::vector<double> t(size_t(T), -1);
    std::ifstream in(timestampCsv);
    std::string line;
    if (in && std::getline(in, line)) {  // FrameNo, RepeatNo, AverageNo, StartTime[sec], ...
        struct Row {
            int frame, repeat;
            double start;
        };
        std::vector<Row> rows;
        bool frames = false;
        while (std::getline(in, line)) {
            int frame = 0, repeat = 0, average = 0;
            double start = 0;
            if (std::sscanf(line.c_str(), "%d, %d, %d, %lf", &frame, &repeat, &average, &start) == 4)
                rows.push_back({frame, repeat, start}), frames = frames || frame > 0;
        }
        std::vector<int> block(t.size(), INT_MAX);  // the block (RepeatNo) each t's time came from
        for (const Row& w : rows) {
            const int k = frames ? w.frame : w.repeat, b = frames ? w.repeat : 0;
            if (k >= 0 && k < T && b < block[size_t(k)]) t[size_t(k)] = w.start, block[size_t(k)] = b;
        }
        if (std::none_of(t.begin(), t.end(), [](double v) { return v < 0; })) return t;
    }
    if (r.cfg.recordS > 0 && T > 1) {
        for (int k = 0; k < T; ++k) t[size_t(k)] = r.cfg.recordS * k / T;
        return t;
    }
    return {};
}

std::vector<double> frameTimes(const Recording& r, const fs::path& timestampCsv) {
    if (r.frameSeconds.size() == size_t(r.T)) return r.frameSeconds;  // the file's own (ND2; already split)
    const int n = std::max(1, r.framesPerCycle);
    std::vector<double> all = frameTimesOf(r, r.T * n, timestampCsv);
    if (n == 1 || all.size() != size_t(r.T) * n) return all;
    std::vector<double> t(size_t(r.T));
    for (int k = 0; k < r.T; ++k) t[size_t(k)] = all[size_t(k) * n];
    return t;
}

bool planeFrame(const Recording& r, int t, int z, int s, const std::vector<float>* proj, Frame& f, PlaneReader* rd) {
    const int ch = std::min(r.adCh, kMaxChannels);
    f.width = r.W, f.height = r.H, f.channels = ch;
    const size_t px = size_t(r.W) * r.H;
    f.pixels.resize(px * size_t(ch));
    f.invalid.clear();
    f.gaps = r.gapMask;  // the same pixels in every frame and projection
    bool any = false;
    for (int c = 0; c < ch; ++c) {
        int16_t* d = f.channel(c);
        const int sig = s * r.adCh + c;
        if (proj && proj->size() == px * size_t(r.C)) {
            const float* a = proj->data() + size_t(sig) * px;
            for (size_t i = 0; i < px; ++i) {
                if (finiteBits(a[i]))
                    d[i] = int16_t(std::clamp(a[i] + 0.5f, -32768.f, 32767.f));
                else {
                    if (!f.hasInvalid()) f.initInvalid();
                    f.markInvalid(i, c);
                    d[i] = 0;
                }
            }
            any = true;
            continue;
        }
        const uint16_t* p = nullptr;
        int got = 0;  // readPlane's (the mapping when 0)
        if (rd && r.canReadPlanes()) {
            rd->buf.resize(px);
            got = r.readPlane(t, z, sig, rd->buf.data(), rd->own[r.channelFiles() ? size_t(c) % rd->own.size() : 0]);
            if (got > 0) p = rd->buf.data();  // (a DCIMG's marks already put back: marks() below finds none in a copy)
        }
        if (got == 0) p = r.plane(t, z, sig);
        if (!p) {
            std::fill(d, d + px, int16_t(0));
            if (!f.hasInvalid()) f.initInvalid();
            for (size_t i = 0; i < px; ++i) f.markInvalid(i, c);
            continue;
        }
        any = true;
        // The shift in a local, and none (all but a DCIMG) the loop as before (2026-11-21: --tracer on a 4.5 GB
        // ND2, whose roiTraces take every frame through here, 6 % slower with valueOf's shift read in the loop)
        const int shift = r.valueShift;
        if (shift == 0)
            for (size_t i = 0; i < px; ++i) d[i] = int16_t(std::min<uint16_t>(p[i], 32767));
        else
            for (size_t i = 0; i < px; ++i) d[i] = int16_t(std::min<uint16_t>(uint16_t(p[i] >> shift), 32767));
        size_t mat = 0;
        uint16_t mv[4];
        if (r.marks(p, mat, mv))  // a DCIMG's camera mark: the values it stands for
            for (size_t k = 0; k < 4 && mat + k < px; ++k) d[mat + k] = int16_t(std::min<uint16_t>(valueOf(r, mv[k]), 32767));
    }
    return any && ((proj && proj->size() == px * size_t(r.C)) || !r.missing(t, z, s));
}

std::unique_ptr<PlaneReader> PlaneReaders::take() {
    std::lock_guard<std::mutex> g(mu_);
    if (free_.empty()) return std::make_unique<PlaneReader>();
    const std::thread::id me = std::this_thread::get_id();
    size_t k = free_.size() - 1;
    for (size_t i = 0; i < free_.size(); ++i)
        if (free_[i]->last == me) k = i;
    std::unique_ptr<PlaneReader> rd = std::move(free_[k]);
    free_.erase(free_.begin() + std::ptrdiff_t(k));
    return rd;
}

void PlaneReaders::give(std::unique_ptr<PlaneReader> rd) {
    rd->last = std::this_thread::get_id();
    std::lock_guard<std::mutex> g(mu_);
    free_.push_back(std::move(rd));
}

bool PlaneReaders::planeFrame(const Recording& r, int t, int z, int s, Frame& f) {
    std::unique_ptr<PlaneReader> rd = take();
    bool ok = false;
    try {
        ok = vproc::planeFrame(r, t, z, s, nullptr, f, rd.get());
    } catch (...) {
        give(std::move(rd));
        throw;
    }
    give(std::move(rd));
    return ok;
}

bool channelDelayed(const Recording& r, int c) {
    const int n = c < int(r.chNo.size()) ? r.chNo[size_t(c)] : c + 1;
    const auto d = r.chDelayed.find(n);
    if (d != r.chDelayed.end()) return d->second;
    const auto l = r.chLabel.find(n);
    return l != r.chLabel.end() && delayedName(l->second);
}

}  // namespace neo2p::core::vproc
