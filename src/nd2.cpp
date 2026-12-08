// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
// The ND2 layout as the nd2 Python package reads it (https://github.com/tlambert03/nd2, BSD-3-Clause,
// Copyright (c) 2021 Talley Lambert); no code copied.

// ND2 files (nd2.h).
#include "nd2.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>

namespace nd2 {
namespace {

constexpr uint32_t kChunkMagic = 0x0ABECEDA;
constexpr uint32_t kJp2Magic = 0x0C000000;
const char kFileSignature[] = "ND2 FILE SIGNATURE CHUNK NAME01!";
const char kChunkMapSignature[] = "ND2 CHUNK MAP SIGNATURE 0000001!";
const char kFileMapSignature[] = "ND2 FILEMAP SIGNATURE NAME 0001!";

enum Type : uint8_t { kBool = 1, kInt32, kUInt32, kInt64, kUInt64, kDouble, kVoidPtr, kString, kByteArray, kDeprecated, kLevel, kCompress = 76 };

template <class T>
T rd(const uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

void utf8(uint32_t c, std::string& s) {
    if (c < 0x80) s += char(c);
    else if (c < 0x800) s += char(0xC0 | (c >> 6)), s += char(0x80 | (c & 0x3F));
    else if (c < 0x10000) s += char(0xE0 | (c >> 12)), s += char(0x80 | ((c >> 6) & 0x3F)), s += char(0x80 | (c & 0x3F));
    else s += char(0xF0 | (c >> 18)), s += char(0x80 | ((c >> 12) & 0x3F)), s += char(0x80 | ((c >> 6) & 0x3F)), s += char(0x80 | (c & 0x3F));
}
// UTF-16 units to UTF-8, up to a NUL.
std::string fromUtf16(const uint8_t* p, size_t units) {
    std::string s;
    for (size_t i = 0; i < units; ++i) {
        uint32_t c = rd<uint16_t>(p + 2 * i);
        if (c == 0) break;
        if (c >= 0xD800 && c < 0xDC00 && i + 1 < units) {
            const uint32_t d = rd<uint16_t>(p + 2 * (i + 1));
            if (d >= 0xDC00 && d < 0xE000) c = 0x10000 + ((c - 0xD800) << 10) + (d - 0xDC00), ++i;
        }
        utf8(c, s);
    }
    return s;
}

// `count` elements (or as many as fit when count < 0) from p[0, n) into out.
bool decodeElems(const uint8_t* p, size_t n, long long count, nlohmann::json& out, std::string& err, int depth) {
    if (depth > 64) return err = "ND2 metadata nested too deep", false;
    if (!out.is_object()) out = nlohmann::json::object();
    size_t pos = 0;
    for (long long k = 0; count < 0 || k < count; ++k) {
        if (pos + 2 > n) {
            if (count < 0 && (pos == n || p[pos] == 0)) break;  // the end (a zero byte of padding at most)
            return err = "ND2 metadata cut short", false;  // (a review: one byte of an element was taken as the end)
        }
        const size_t start = pos;
        const uint8_t type = p[pos], nameUnits = p[pos + 1];
        pos += 2;
        if (type == kCompress) return err = "ND2 metadata compressed (not read)", false;
        if (type == 0 || type == kDeprecated || type > kLevel) return err = "ND2 metadata of an unknown type " + std::to_string(type), false;
        if (pos + size_t(nameUnits) * 2 > n) return err = "ND2 metadata cut short", false;
        const std::string name = fromUtf16(p + pos, nameUnits);
        pos += size_t(nameUnits) * 2;
        nlohmann::json v;
        auto need = [&](size_t b) { return pos + b <= n; };
        switch (type) {
        case kBool:
            if (!need(1)) return err = "ND2 metadata cut short", false;
            v = p[pos] != 0, pos += 1;
            break;
        case kInt32:
            if (!need(4)) return err = "ND2 metadata cut short", false;
            v = rd<int32_t>(p + pos), pos += 4;
            break;
        case kUInt32:
            if (!need(4)) return err = "ND2 metadata cut short", false;
            v = rd<uint32_t>(p + pos), pos += 4;
            break;
        case kInt64:
            if (!need(8)) return err = "ND2 metadata cut short", false;
            v = rd<int64_t>(p + pos), pos += 8;
            break;
        case kUInt64:
        case kVoidPtr:
            if (!need(8)) return err = "ND2 metadata cut short", false;
            v = rd<uint64_t>(p + pos), pos += 8;
            break;
        case kDouble:
            if (!need(8)) return err = "ND2 metadata cut short", false;
            v = rd<double>(p + pos), pos += 8;
            break;
        case kString: {
            const size_t a = pos;
            while (pos + 2 <= n && rd<uint16_t>(p + pos) != 0) pos += 2;
            v = fromUtf16(p + a, (pos - a) / 2);
            pos = std::min(n, pos + 2);
            break;
        }
        case kByteArray: {
            if (!need(8)) return err = "ND2 metadata cut short", false;
            const uint64_t size = rd<uint64_t>(p + pos);
            pos += 8;
            if (size > n - pos) return err = "ND2 metadata cut short", false;
            v = size;  // only how many bytes
            pos += size_t(size);
            break;
        }
        case kLevel: {
            if (!need(12)) return err = "ND2 metadata cut short", false;
            const uint32_t items = rd<uint32_t>(p + pos);
            const uint64_t length = rd<uint64_t>(p + pos + 4);
            pos += 12;
            const uint64_t used = pos - start;
            if (length < used || length - used > n - pos) return err = "ND2 metadata level cut short", false;
            const size_t body = size_t(length - used);
            v = nlohmann::json::object();
            if (!decodeElems(p + pos, body, items, v, err, depth + 1)) return false;
            pos += body;
            pos = std::min(n, pos + size_t(items) * 8);  // the items' offsets
            break;
        }
        }
        if (name.empty()) {
            nlohmann::json& a = out[""];
            if (!a.is_array()) a = nlohmann::json::array();
            a.push_back(std::move(v));
        } else {
            out[name] = std::move(v);
        }
    }
    return true;
}

struct Chunks {
    const uint8_t* data = nullptr;
    uint64_t size = 0;
    std::map<std::string, uint64_t> at;  // name -> its header's offset
    std::map<std::string, uint64_t> len;  // name -> its data's bytes as the chunk map has them (0: not there)
    // A chunk's data at `off`: false when it is not a chunk or runs past the end.
    bool read(uint64_t off, const uint8_t*& p, uint64_t& n, std::string* name = nullptr) const {
        if (off > size || size - off < 16 || rd<uint32_t>(data + off) != kChunkMagic) return false;
        const uint32_t nameBytes = rd<uint32_t>(data + off + 4);
        const uint64_t len = rd<uint64_t>(data + off + 8);
        if (size - off - 16 < nameBytes || size - off - 16 - nameBytes < len) return false;
        if (name) *name = std::string(reinterpret_cast<const char*>(data + off + 16), nameBytes);
        p = data + off + 16 + nameBytes, n = len;
        return true;
    }
    bool lv(const std::string& name, nlohmann::json& out, std::string& err) const {
        const auto it = at.find(name);
        const uint8_t* p = nullptr;
        uint64_t n = 0;
        if (it == at.end() || !read(it->second, p, n)) return false;
        return decodeElems(p, size_t(n), -1, out, err, 0);
    }
};

const nlohmann::json* child(const nlohmann::json& j, const char* key) {
    if (!j.is_object()) return nullptr;
    const auto it = j.find(key);
    return it == j.end() ? nullptr : &*it;
}
// The tree's one top-level level (e.g. SLxImageAttributes), whatever its name.
const nlohmann::json& top(const nlohmann::json& j) {
    static const nlohmann::json empty = nlohmann::json::object();
    if (j.is_object() && j.size() == 1 && j.begin()->is_object()) return *j.begin();
    return j.is_object() ? j : empty;
}
double num(const nlohmann::json& j, const char* key, double def = 0) {
    const nlohmann::json* v = child(j, key);
    return v && v->is_number() ? v->get<double>() : def;
}
std::string str(const nlohmann::json& j, const char* key) {
    const nlohmann::json* v = child(j, key);
    return v && v->is_string() ? v->get<std::string>() : std::string();
}
std::string scanSetting(const std::string& text, const std::string& key) {
    const size_t p = text.find("{" + key + "}:");
    if (p == std::string::npos) return {};
    const size_t a = text.find_first_not_of(" \t",p+key.size()+3);
    if (a == std::string::npos) return {};
    const size_t end = text.find_first_of("\r\n",a);
    std::string value = text.substr(a,end==std::string::npos?std::string::npos:end-a);
    while (!value.empty() && (value.back()==' ' || value.back()=='\t')) value.pop_back();
    return value;
}

// The experiment level in j: j itself when it has eType, else the first one among its members (named "" in an array,
// "i0000000000", "SLxExperiment", ...), a few levels down.
const nlohmann::json* experimentIn(const nlohmann::json& j, int depth = 0) {
    if (depth > 4) return nullptr;
    if (j.is_object() && j.contains("eType")) return &j;
    if (j.is_object() || j.is_array())
        for (const auto& v : j)
            if (const nlohmann::json* e = experimentIn(v, depth + 1)) return e;
    return nullptr;
}

// The experiment under the first ppNextLevelEx found in j (the phases of pSubLoops: an array named "" or members
// "i0000000000", ...), a few levels down.
const nlohmann::json* nextLevelIn(const nlohmann::json& j, int depth = 0) {
    if (depth > 4 || !(j.is_object() || j.is_array())) return nullptr;
    if (j.is_object())
        if (const nlohmann::json* n = child(j, "ppNextLevelEx"))
            if (const nlohmann::json* e = experimentIn(*n)) return e;
    for (const auto& v : j)
        if (const nlohmann::json* e = nextLevelIn(v, depth + 1)) return e;
    return nullptr;
}

// Each level of the experiment, outermost first. An NE time loop's phases may hold a loop of their own (uLoopPars.pSubLoops;
// a review): the first phase's is taken as the next level, as ppNextLevelEx.
void loopsOf(const nlohmann::json& e, Info& info, int depth) {
    if (depth > 8 || !e.is_object() || !e.contains("eType")) return;
    const int type = int(num(e, "eType"));
    const nlohmann::json* lp = child(e, "uLoopPars");
    const nlohmann::json pars = lp ? *lp : nlohmann::json::object();
    char c = '?';
    const double n = num(pars, "uiCount");
    int count = n >= 0 && n <= (1 << 30) ? int(n) : -1;  // out of range: refused
    if (count < 0) {
        info.loops += '!';
        return;
    }
    switch (type) {
    case 1: c = 'T'; break;            // time loop
    case 8: c = 'T', count = 0; break;  // NE time loop: phases' counts are not reliable, from the frames
    case 2: c = 'P'; break;            // XY positions
    case 4:
        c = 'Z';
        info.zStepUm = std::fabs(num(pars, "dZStep"));
        break;
    }
    info.loops += c;
    info.loopCounts.push_back(count);
    const nlohmann::json* inner = nullptr;
    if (const nlohmann::json* next = child(e, "ppNextLevelEx")) inner = experimentIn(*next);
    if (!inner && type == 8)
        if (const nlohmann::json* sub = child(pars, "pSubLoops")) {
            // Every phase's loops (a review: only the first phase's was looked at): read as one T x Z
            // only when all phases have the same; else refused ('M').
            std::vector<const nlohmann::json*> phases;
            for (const auto& v : *sub) {
                if (v.is_array())
                    for (const auto& x : v) phases.push_back(&x);
                else if (v.is_object())
                    phases.push_back(&v);
            }
            bool first = true, same = true;
            std::string loops0;
            std::vector<int> counts0;
            double step0 = 0;  // and the same Z step (one Z axis for all t)
            for (const nlohmann::json* ph : phases) {
                const nlohmann::json* n = ph->is_object() ? child(*ph, "ppNextLevelEx") : nullptr;
                const nlohmann::json* x = n ? experimentIn(*n) : nullptr;
                Info sub1;
                if (x) loopsOf(*x, sub1, depth + 1);
                if (first) loops0 = sub1.loops, counts0 = sub1.loopCounts, step0 = sub1.zStepUm, inner = x, first = false;
                else same = same && sub1.loops == loops0 && sub1.loopCounts == counts0 && std::fabs(sub1.zStepUm - step0) <= 1e-9 * std::max(1.0, step0);
            }
            if (!same) {
                info.loops += 'M';
                return;
            }
        }
    if (inner) loopsOf(*inner, info, depth + 1);
}

void put(std::vector<uint8_t>& b, const void* p, size_t n) { b.insert(b.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n); }
template <class T>
void put(std::vector<uint8_t>& b, T v) { put(b, &v, sizeof v); }
void putName(std::vector<uint8_t>& b, uint8_t type, const std::string& name) {
    b.push_back(type);
    b.push_back(uint8_t(name.size() + 1));
    for (char ch : name) put<uint16_t>(b, uint16_t(uint8_t(ch)));
    put<uint16_t>(b, 0);
}
// One element (an array of objects: one level per item, each named `name`).
void encodeElem(std::vector<uint8_t>& b, const std::string& name, const nlohmann::json& v, int& count) {
    if (v.is_array()) {
        for (const auto& x : v) encodeElem(b, name, x, count);
        return;
    }
    ++count;
    if (v.is_object()) {
        const size_t start = b.size();
        putName(b, kLevel, name);
        const size_t head = b.size();
        put<uint32_t>(b, 0), put<uint64_t>(b, 0);
        int items = 0;
        for (const auto& [k, x] : v.items()) encodeElem(b, k, x, items);
        const uint64_t length = b.size() - start;
        std::memcpy(b.data() + head, &items, 4);
        std::memcpy(b.data() + head + 4, &length, 8);
        for (int i = 0; i < items; ++i) put<uint64_t>(b, 0);
    } else if (v.is_boolean()) {
        putName(b, kBool, name), b.push_back(v.get<bool>() ? 1 : 0);
    } else if (v.is_number_float()) {
        putName(b, kDouble, name), put<double>(b, v.get<double>());
    } else if (v.is_number_unsigned() || (v.is_number_integer() && v.get<int64_t>() >= 0)) {
        putName(b, kUInt32, name), put<uint32_t>(b, uint32_t(v.get<uint64_t>()));
    } else if (v.is_number_integer()) {
        putName(b, kInt32, name), put<int32_t>(b, int32_t(v.get<int64_t>()));
    } else {
        putName(b, kString, name);
        for (char ch : v.get<std::string>()) put<uint16_t>(b, uint16_t(uint8_t(ch)));
        put<uint16_t>(b, 0);
    }
}

}  // namespace

bool decodeLv(const uint8_t* p, size_t n, nlohmann::json& out, std::string& err) {
    out = nlohmann::json::object();
    return decodeElems(p, n, -1, out, err, 0);
}

bool frameHeaderOk(const uint8_t* data, uint64_t size, uint64_t pixels, uint32_t nameBytes, uint64_t dataBytes) {
    const uint64_t head = 16 + uint64_t(nameBytes) + 8;  // the header, the name, the frame's time
    if (pixels < head || pixels > size) return false;
    return frameHeaderOkAt(data + (pixels - head), size, pixels, nameBytes, dataBytes);
}

bool frameHeaderOkAt(const uint8_t* h, uint64_t size, uint64_t pixels, uint32_t nameBytes, uint64_t dataBytes) {
    const uint64_t head = 16 + uint64_t(nameBytes) + 8;
    if (pixels < head || pixels > size || nameBytes < 13) return false;
    if (rd<uint32_t>(h) != kChunkMagic || rd<uint32_t>(h + 4) != nameBytes) return false;
    const uint64_t n = rd<uint64_t>(h + 8);
    return n >= dataBytes && size - (pixels - 8) >= n && std::memcmp(h + 16, "ImageDataSeq|", 13) == 0;
}

// parse(quick)'s frames. False: not this way (the table or a size missing, or a frame read that does not agree).
// Tried with each of the file's two tables of the frames' times: the frames' own times (what parse without quick reads)
// are AcqTimesCache's in some files and AcqTimes2Cache's in others (2026-11-30: a NIS-Elements A1 resonant file of 2023,
// 5424 frames of 2.7 GB on a NAS, had them in AcqTimes2Cache; with the first table alone it was not opened this way
// and every header was read, 18 s).
static bool quickFramesWith(const Chunks& ch, Info& info, const char* table) {
    const auto tc = ch.at.find(table);
    const uint8_t* times = nullptr;
    uint64_t tn = 0;
    if (tc == ch.at.end() || !ch.read(tc->second, times, tn) || tn / 8 < uint64_t(info.sequenceCount)) return false;
    const uint64_t need = 8 + uint64_t(info.widthBytes) * uint64_t(info.H);
    std::vector<uint64_t> at;  // the frames' chunks
    for (int k = 0; k < info.sequenceCount; ++k) {
        const std::string name = "ImageDataSeq|" + std::to_string(k) + "!";
        const auto it = ch.at.find(name);
        const auto ln = ch.len.find(name);
        if (it == ch.at.end() || ln == ch.len.end() || ln->second < need) return false;  // (cut short, or no sizes: the headers decide)
        at.push_back(it->second);
    }
    if (at.empty()) return false;
    const uint8_t* p = nullptr;
    uint64_t n = 0;
    if (!ch.read(at[0], p, n)) return false;
    const uint64_t nameBytes = uint64_t(p - (ch.data + at[0])) - 16;
    const size_t F = at.size(), samples = std::min<size_t>(F, 16);
    for (size_t j = 0; j < samples; ++j) {  // the first, the last and those between
        const size_t k = samples > 1 ? j * (F - 1) / (samples - 1) : 0;
        if (!ch.read(at[k], p, n) || uint64_t(p - (ch.data + at[k])) - 16 != nameBytes) return false;
        if (n != ch.len.at("ImageDataSeq|" + std::to_string(k) + "!") || std::memcmp(p, times + 8 * k, 8) != 0) return false;
    }
    const uint64_t head = 16 + nameBytes;
    for (size_t k = 0; k < F; ++k) {
        if (at[k] > ch.size || ch.size - at[k] < head + need) return false;
        info.frameOffset.push_back(at[k] + head + 8);
        info.frameMs.push_back(rd<double>(times + 8 * k));
    }
    info.unverified = true, info.frameNameBytes = uint32_t(nameBytes), info.frameDataBytes = need;
    return true;
}
static bool quickFrames(const Chunks& ch, Info& info) {
    for (const char* table : {"CustomData|AcqTimesCache!", "CustomData|AcqTimes2Cache!"}) {
        info.frameOffset.clear(), info.frameMs.clear();
        if (quickFramesWith(ch, info, table)) return true;
    }
    info.frameOffset.clear(), info.frameMs.clear();
    return false;
}

bool parse(const uint8_t* data, uint64_t size, Info& info, std::string& err, bool quick) {
    info = Info{};
    if (size < 112) return err = "ND2: too short", false;
    const uint32_t magic = rd<uint32_t>(data);
    if (magic == kJp2Magic) return err = "ND2: the older JPEG 2000 kind (not read)", false;
    if (magic != kChunkMagic || std::memcmp(data + 16, kFileSignature, 32) != 0) return err = "Not an ND2 file", false;
    info.major = data[48 + 3] - '0', info.minor = data[48 + 5] - '0';
    Chunks ch;
    ch.data = data, ch.size = size;
    if (std::memcmp(data + size - 40, kChunkMapSignature, 32) != 0) return err = "ND2: no chunk map at the end (file not closed?)", false;
    const uint64_t mapAt = rd<uint64_t>(data + size - 8);
    const uint8_t* m = nullptr;
    uint64_t mn = 0;
    std::string mname;
    if (!ch.read(mapAt, m, mn, &mname) || mname.compare(0, 32, kFileMapSignature) != 0) return err = "ND2: chunk map not readable", false;
    for (uint64_t pos = 0; pos < mn;) {
        const void* bang = std::memchr(m + pos, '!', size_t(mn - pos));
        if (!bang) break;
        const uint64_t end = uint64_t(static_cast<const uint8_t*>(bang) - m) + 1;
        const std::string name(reinterpret_cast<const char*>(m + pos), size_t(end - pos));
        if (name == kChunkMapSignature) break;
        if (end + 16 > mn) return err = "ND2: chunk map cut short", false;
        ch.at[name] = rd<uint64_t>(m + end);
        ch.len[name] = rd<uint64_t>(m + end + 8);
        pos = end + 16;
    }
    nlohmann::json attrJ;
    if (!ch.lv("ImageAttributesLV!", attrJ, err)) {
        if (err.empty()) err = ch.at.count("ImageAttributes!") ? "ND2: metadata of the older XML kind (not read)" : "ND2: no image attributes";
        return false;
    }
    const nlohmann::json& a = top(attrJ);
    // Sizes checked in range before they become ints (a review: a corrupt width overflowed the row check).
    auto sized = [&](const char* key, double def, double max, int& out) {
        const double v = num(a, key, def);
        if (!(v >= 0 && v <= max)) return false;
        out = int(v);
        return true;
    };
    if (!sized("uiWidth", 0, 65536, info.W) || !sized("uiHeight", 0, 65536, info.H) || !sized("uiComp", 1, 64, info.comp) ||
        !sized("uiWidthBytes", 0, 1 << 24, info.widthBytes) || !sized("uiBpcInMemory", 16, 64, info.bitsInMemory) ||
        !sized("uiBpcSignificant", 16, 64, info.bitsSignificant) || !sized("uiSequenceCount", 0, 1 << 30, info.sequenceCount))
        return err = "ND2: image size out of range", false;
    info.compression = int(num(a, "eCompression", 2));
    const int pixelType = int(num(a, "ePixelType", 1));
    if (info.W <= 0 || info.H <= 0 || info.comp <= 0 || info.sequenceCount <= 0) return err = "ND2: no image size", false;
    if (info.compression != 2) return err = "ND2: compressed frames (not read)", false;
    if (pixelType != 1 || (info.bitsInMemory != 8 && info.bitsInMemory != 16)) return err = "ND2: pixels not 8 or 16-bit unsigned (not read)", false;
    if (uint64_t(info.widthBytes) < uint64_t(info.W) * uint64_t(info.comp) * uint64_t(info.bitsInMemory / 8)) return err = "ND2: rows shorter than their pixels", false;
    if (int(num(a, "uiTileWidth", info.W)) != info.W && num(a, "uiTileWidth", 0) > 0) return err = "ND2: tiled frames (not read)", false;
    nlohmann::json calJ;
    std::string e2;
    if (ch.lv("ImageCalibrationLV|0!", calJ, e2)) {
        const nlohmann::json& c = top(calJ);
        if (child(c, "bValid") && c["bValid"].is_boolean() && c["bValid"].get<bool>()) info.umPerPx = num(c, "dCalibration");
        info.aspect = num(c, "dAspect", 1) > 0 ? num(c, "dAspect", 1) : 1;
        info.objective = str(c, "sObjective");
    }
    nlohmann::json seqJ;
    e2.clear();
    if (ch.lv("ImageMetadataSeqLV|0!", seqJ, e2)) {
        const nlohmann::json& s = top(seqJ);
        if (info.umPerPx <= 0) info.umPerPx = num(s, "dCalibration");
        const nlohmann::json* pp = child(s, "sPicturePlanes");
        const nlohmann::json* pn = pp ? child(*pp, "sPlaneNew") : nullptr;
        if (!pn && pp) pn = child(*pp, "sPlane");
        for (int c = 0; pn && c < info.comp; ++c) {
            const nlohmann::json* pl = child(*pn, ("a" + std::to_string(c)).c_str());
            info.channels.push_back(pl ? str(*pl, "sDescription") : std::string());
        }
        info.scanner.clear(), info.scanDirection.clear(), info.lineAverage.clear();
        const auto* samples = pp ? child(*pp,"sSampleSetting") : nullptr;
        if (samples && samples->is_object()) {
            bool first = true;
            for (const auto& item : *samples) {
                if (!item.is_object()) continue;
                const std::string text = str(item,"sSpecSettings");
                const auto scanner = scanSetting(text,"Scanner Selection"), direction = scanSetting(text,"Scan Direction"),
                           average = scanSetting(text,"Line Average Mode");
                if (first) info.scanner=scanner, info.scanDirection=direction, info.lineAverage=average, first=false;
                else if (info.scanner!=scanner || info.scanDirection!=direction || info.lineAverage!=average) {
                    info.scanner.clear(), info.scanDirection.clear(), info.lineAverage.clear();
                    break;
                }
            }
        }
    }
    nlohmann::json expJ;
    e2.clear();
    if (ch.at.count("ImageMetadataLV!")) {  // there but not readable: its loops not known, not opened
        if (!ch.lv("ImageMetadataLV!", expJ, e2)) return err = "ND2: the experiment's loops not readable (" + (e2.empty() ? std::string("bad chunk") : e2) + ")", false;
        const nlohmann::json* e = experimentIn(expJ);
        if (!e) return err = "ND2: the experiment's loops not readable (no loop in it)", false;
        loopsOf(*e, info, 0);
    }
    if (info.loops.find_first_not_of("TZ") != std::string::npos)
        return err = info.loops.find('P') != std::string::npos   ? "ND2: multipoint (XY positions) not read"
                     : info.loops.find('M') != std::string::npos ? "ND2: NE time loop phases with different loops (not read)"
                     : info.loops.find('!') != std::string::npos ? "ND2: a loop's count out of range"
                                                                 : "ND2: a loop other than time and Z (not read)",
               false;
    if (quick && quickFrames(ch, info)) return true;
    info.frameOffset.clear(), info.frameMs.clear();
    for (int k = 0; k < info.sequenceCount; ++k) {
        const auto it = ch.at.find("ImageDataSeq|" + std::to_string(k) + "!");
        const uint8_t* p = nullptr;
        uint64_t n = 0;
        if (it == ch.at.end() || !ch.read(it->second, p, n)) break;  // a recording cut short: the frames there are
        if (n < 8 + uint64_t(info.widthBytes) * uint64_t(info.H)) return err = "ND2: frame " + std::to_string(k) + " shorter than its pixels", false;
        info.frameMs.push_back(rd<double>(p));
        info.frameOffset.push_back(uint64_t(p - data) + 8);
    }
    if (info.frameOffset.empty()) return err = "ND2: no frames", false;
    return true;
}

std::vector<uint8_t> encodeLv(const std::string& name, const nlohmann::json& value) {
    std::vector<uint8_t> b;
    int count = 0;
    encodeElem(b, name, value, count);
    return b;
}

std::vector<uint8_t> writeFile(const std::vector<Chunk>& chunks) {
    std::vector<uint8_t> f;
    std::vector<std::pair<std::string, uint64_t>> map;
    auto chunk = [&](const std::string& name, const std::vector<uint8_t>& data, bool align) {
        uint32_t nameBytes = uint32_t(name.size());
        if (align) {  // as NIS writes frames: the chunk on 4 KB, its pixels (after the time) on the next 4 KB
            while (f.size() % 4096) f.push_back(0);
            nameBytes = 4096 - 16 - 8;
        }
        const uint64_t at = f.size();
        put<uint32_t>(f, kChunkMagic), put<uint32_t>(f, nameBytes), put<uint64_t>(f, data.size());
        put(f, name.data(), name.size());
        f.resize(f.size() + (nameBytes - name.size()), 0);
        put(f, data.data(), data.size());
        return at;
    };
    std::vector<uint8_t> sig(64, 0);
    std::memcpy(sig.data(), "Ver3.0", 6);
    chunk(kFileSignature, sig, false);
    for (const Chunk& c : chunks) map.push_back({c.name, chunk(c.name, c.data, c.name.compare(0, 13, "ImageDataSeq|") == 0)});
    std::vector<uint8_t> md;
    for (size_t k = 0; k < map.size(); ++k)
        put(md, map[k].first.data(), map[k].first.size()), put<uint64_t>(md, map[k].second), put<uint64_t>(md, chunks[k].data.size());
    put(md, kChunkMapSignature, 32), put<uint64_t>(md, 0);
    const uint64_t mapAt = chunk(kFileMapSignature, md, false);
    put(f, kChunkMapSignature, 32), put<uint64_t>(f, mapAt);
    return f;
}

}  // namespace nd2
