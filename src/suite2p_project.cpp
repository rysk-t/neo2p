// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "suite2p_project.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <unordered_map>

#include "npy.h"
#include "pickle_tree.h"
#include "run_path.h"
#include "stat_io.h"

namespace neo2p::suite2p {

namespace fs = std::filesystem;
using nlohmann::json;
namespace pk = neo2p::pickle;

namespace {

const double kNaN = std::numeric_limits<double>::quiet_NaN();

bool there(const fs::path& p) {
    std::error_code ec;
    return fs::exists(ioPath(p, 48), ec) && !ec;
}
bool readJson(const fs::path& file, json& j) {
    try {
        std::ifstream in(ioPath(file, 48), std::ios::binary);
        if (!in) return false;
        j = json::parse(in);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}
// A file's size and time: what tells that suite2p (or anything else) wrote it again.
json fingerprint(const fs::path& file) {
    std::error_code ec;
    const auto p = ioPath(file, 48);
    const auto size = fs::file_size(p, ec);
    if (ec) return json::object();
    const auto time = fs::last_write_time(p, ec);
    if (ec) return json::object();
    return {{"size", size}, {"mtime", int64_t(time.time_since_epoch().count())}};
}
bool writeText(const fs::path& file, const std::string& text, std::string& err) {
    const fs::path tmp = fs::path(file).concat(L".tmp");
    {
        std::ofstream out(ioPath(tmp, 48), std::ios::binary | std::ios::trunc);
        out << text;
        out.close();
        if (!out) return err = "Cannot write: " + file.u8string(), false;
    }
    std::error_code ec;
    renameRunEntry(tmp, file, ec, true);
    if (ec) return err = "Cannot write: " + file.u8string() + ": " + ec.message(), false;
    return true;
}

// ops.npy: a 0-d object array holding one dict. stat.npy: a 1-d object array of dicts.
bool readDict(const fs::path& file, pk::Ref& root, pk::Ref& dict, std::string& err) {
    std::vector<int64_t> shape;
    if (!pk::readObjectNpy(file, shape, root, err)) return false;
    pk::Array a;
    if (!pk::asArray(*root, a) || !a.objects || a.objects->size() != 1 || !(*a.objects)[0] || (*a.objects)[0]->kind != pk::Value::Dict)
        return err = "Not a dictionary: " + file.u8string(), false;
    dict = (*a.objects)[0];
    return true;
}
bool readEntries(const fs::path& file, pk::Ref& root, std::vector<pk::Ref>*& entries, std::string& err) {
    std::vector<int64_t> shape;
    if (!pk::readObjectNpy(file, shape, root, err)) return false;
    pk::Array a;
    if (!pk::asArray(*root, a) || !a.objects || a.shape.size() != 1) return err = "Not an array of ROI dictionaries: " + file.u8string(), false;
    for (const pk::Ref& e : *a.objects)
        if (!e || e->kind != pk::Value::Dict) return err = "Not an array of ROI dictionaries: " + file.u8string(), false;
    entries = &root->state->items[4]->items;
    return true;
}

bool ints(const pk::Ref& v, std::vector<int>& out) {
    std::vector<double> d;
    if (!v || !pk::asNumbers(*v, d)) return false;
    out.resize(d.size());
    for (size_t k = 0; k < d.size(); ++k) out[k] = int(d[k]);
    return true;
}
double number(const pk::Value& dict, const char* key, double def) {
    const pk::Ref v = pk::get(dict, key);
    double d;
    return v && pk::asNumber(*v, d) ? d : def;
}
std::string text(const pk::Value& dict, const char* key) {
    const pk::Ref v = pk::get(dict, key);
    std::string s;
    return v && pk::asString(*v, s) ? s : std::string();
}

// A ROI from suite2p's dictionary, as readStatJson takes one from stat.json. roughness and solidity are neo2p's own
// (shapeStats, when the plane is read).
bool roiOf(const pk::Value& d, RoiStat& s, std::string& err) {
    std::vector<double> lam, med;
    const pk::Ref l = pk::get(d, "lam");
    if (!ints(pk::get(d, "ypix"), s.ypix) || !ints(pk::get(d, "xpix"), s.xpix) || !l || !pk::asNumbers(*l, lam)) return err = "stat: no ypix / xpix / lam", false;
    if (s.ypix.size() != s.xpix.size() || lam.size() != s.ypix.size()) return err = "stat: ypix / xpix / lam differ in length", false;
    s.lam.assign(lam.begin(), lam.end());
    const pk::Ref m = pk::get(d, "med");
    if (m && pk::asNumbers(*m, med) && med.size() >= 2) s.med[0] = int(med[0]), s.med[1] = int(med[1]);
    s.footprint = number(d, "footprint", 0.0);
    s.npix = int(number(d, "npix", double(s.ypix.size())));
    s.npixSoma = int(number(d, "npix_soma", s.npix));
    s.mrs = number(d, "mrs", 0.0), s.mrs0 = number(d, "mrs0", 0.0), s.compact = number(d, "compact", 0.0);
    s.radius = number(d, "radius", 0.0), s.aspectRatio = number(d, "aspect_ratio", 0.0);
    s.npixNorm = float(number(d, "npix_norm", 0.0)), s.npixNormNoCrop = float(number(d, "npix_norm_no_crop", 0.0));
    s.snr = float(number(d, "snr", 0.0)), s.skew = float(number(d, "skew", 0.0)), s.std = float(number(d, "std", 0.0));
    std::vector<int> flags;
    if (ints(pk::get(d, "soma_crop"), flags) && flags.size() == s.ypix.size()) s.somaCrop.assign(flags.begin(), flags.end());
    else s.somaCrop.assign(s.ypix.size(), 1);
    if (ints(pk::get(d, "overlap"), flags) && flags.size() == s.ypix.size()) s.overlap.assign(flags.begin(), flags.end());
    else s.overlap.assign(s.ypix.size(), 0);
    for (uint8_t& f : s.somaCrop) f = f != 0;
    for (uint8_t& f : s.overlap) f = f != 0;
    return true;
}

// What of suite2p's ops is kept in ops.json for reading (numbers, strings, short lists, groups of them).
json plain(const pk::Value& v, int depth = 0) {
    switch (v.kind) {
    case pk::Value::None: return nullptr;
    case pk::Value::Bool: return v.b;
    case pk::Value::Int: return v.i;
    case pk::Value::Float: return std::isfinite(v.f) ? json(v.f) : json(nullptr);
    case pk::Value::Str: return v.s;
    case pk::Value::List: case pk::Value::Tuple: {
        if (v.items.size() > 64 || depth > 4) return json::value_t::discarded;
        json a = json::array();
        for (const pk::Ref& q : v.items) {
            json e = q ? plain(*q, depth + 1) : json(nullptr);
            if (e.is_discarded()) return json::value_t::discarded;
            a.push_back(std::move(e));
        }
        return a;
    }
    case pk::Value::Dict: {
        if (depth > 4) return json::value_t::discarded;
        json o = json::object();
        for (size_t k = 0; k + 1 < v.items.size(); k += 2) {
            if (!v.items[k] || v.items[k]->kind != pk::Value::Str || !v.items[k + 1]) continue;
            json e = plain(*v.items[k + 1], depth + 1);
            if (!e.is_discarded()) o[v.items[k]->s] = std::move(e);
        }
        return o;
    }
    default: {
        double d;
        if (pk::asNumber(v, d)) return std::isfinite(d) ? json(d) : json(nullptr);
        std::vector<double> many;
        if (pk::asNumbers(v, many) && many.size() <= 16) {
            json a = json::array();
            for (double x : many) a.push_back(std::isfinite(x) ? json(x) : json(nullptr));
            return a;
        }
        return json::value_t::discarded;
    }
    }
}

// An image of suite2p's ops as H x W floats: the whole frame, or the registered part (yrange x xrange) put at its
// place, NaN around it. Empty: not there or of another size.
std::vector<float> image(const pk::Value& ops, const char* key, int H, int W, const std::vector<double>& yr, const std::vector<double>& xr) {
    const pk::Ref v = pk::get(ops, key);
    pk::Array a;
    std::vector<double> d;
    if (!v || !pk::asArray(*v, a) || a.shape.size() != 2 || !pk::toDoubles(a, d)) return {};
    const int h = int(a.shape[0]), w = int(a.shape[1]);
    if (h == H && w == W) return std::vector<float>(d.begin(), d.end());
    if (yr.size() != 2 || xr.size() != 2) return {};
    const int y0 = int(yr[0]), x0 = int(xr[0]);
    if (y0 < 0 || x0 < 0 || h != int(yr[1]) - y0 || w != int(xr[1]) - x0 || y0 + h > H || x0 + w > W) return {};
    std::vector<float> full(size_t(H) * W, std::numeric_limits<float>::quiet_NaN());
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) full[size_t(y + y0) * W + size_t(x + x0)] = float(d[size_t(y) * w + x]);
    return full;
}

// A ROI's pixels as what tells it from the others.
struct PixelKey {
    std::vector<int> y, x;
    bool operator==(const PixelKey& o) const { return y == o.y && x == o.x; }
    uint64_t hash() const {
        uint64_t h = 1469598103934665603ull;
        for (const auto* v : {&y, &x})
            for (int q : *v) h = (h ^ uint64_t(uint32_t(q))) * 1099511628211ull;
        return h;
    }
};

std::string rawScalar(const std::string& code, double v) {
    if (code == "f4") return pk::bytesOf(float(v));
    if (code == "f8") return pk::bytesOf(v);
    if (code == "i4") return pk::bytesOf(int32_t(v));
    if (code == "i8") return pk::bytesOf(int64_t(v));
    if (code == "i2") return pk::bytesOf(int16_t(v));
    if (code == "u1" || code == "b1") return pk::bytesOf(uint8_t(v));
    return {};
}
// A number as the file's own entries hold that key: a numpy scalar of the same type, or a Python number.
pk::Ref numberLike(const pk::Numpy& np, const pk::Value* like, const char* key, double v, const char* fallback) {
    const pk::Ref was = like ? pk::get(*like, key) : nullptr;
    if (was && was->kind == pk::Value::Float) return pk::makeFloat(v);
    if (was && was->kind == pk::Value::Int) return pk::makeInt(int64_t(v));
    std::string code = fallback;
    if (was && was->kind == pk::Value::Reduce && was->items.size() == 2 && was->items[1] && was->items[1]->kind == pk::Value::Tuple &&
        was->items[1]->items.size() == 2 && was->items[1]->items[0] && was->items[1]->items[0]->kind == pk::Value::Reduce &&
        was->items[1]->items[0]->items.size() == 2 && was->items[1]->items[0]->items[1] && !was->items[1]->items[0]->items[1]->items.empty() &&
        was->items[1]->items[0]->items[1]->items[0] && was->items[1]->items[0]->items[1]->items[0]->kind == pk::Value::Str) {
        const std::string c = was->items[1]->items[0]->items[1]->items[0]->s;
        if (!rawScalar(c, 0).empty()) code = c;
    }
    if (code == "float") return pk::makeFloat(v);
    if (code == "int") return pk::makeInt(int64_t(v));
    return np.scalar(code, rawScalar(code, v));
}
// A ROI of neo2p's (added by hand) as an entry of suite2p's stat.npy: the keys suite2p's detection and ROI statistics
// write, typed as the file's other entries (`like`: one of them, nullptr none).
pk::Ref entryOf(const pk::Numpy& np, const RoiStat& s, const pk::Value* like) {
    pk::Ref d = pk::make(pk::Value::Dict);
    const int64_t n = int64_t(s.ypix.size());
    const std::vector<int64_t> y(s.ypix.begin(), s.ypix.end()), x(s.xpix.begin(), s.xpix.end());
    pk::set(*d, "ypix", np.array("i8", {n}, pk::bytesOf(y)));
    pk::set(*d, "xpix", np.array("i8", {n}, pk::bytesOf(x)));
    pk::set(*d, "lam", np.array("f4", {n}, pk::bytesOf(s.lam)));
    pk::set(*d, "med", pk::makeList({pk::makeInt(s.med[0]), pk::makeInt(s.med[1])}));
    pk::set(*d, "footprint", numberLike(np, like, "footprint", s.footprint, "f8"));
    pk::set(*d, "mrs", numberLike(np, like, "mrs", s.mrs, "f8"));
    pk::set(*d, "mrs0", numberLike(np, like, "mrs0", s.mrs0, "f8"));
    pk::set(*d, "compact", numberLike(np, like, "compact", s.compact, "f8"));
    if (like && pk::get(*like, "solidity") && std::isfinite(s.solidity)) pk::set(*d, "solidity", numberLike(np, like, "solidity", s.solidity, "f8"));
    pk::set(*d, "npix", numberLike(np, like, "npix", s.npix, "int"));
    pk::set(*d, "npix_soma", numberLike(np, like, "npix_soma", s.npixSoma, "i8"));
    pk::set(*d, "soma_crop", np.array("b1", {n}, pk::bytesOf(s.somaCrop)));
    pk::set(*d, "overlap", np.array("b1", {n}, pk::bytesOf(s.overlap)));
    pk::set(*d, "radius", numberLike(np, like, "radius", s.radius, "f8"));
    pk::set(*d, "aspect_ratio", numberLike(np, like, "aspect_ratio", s.aspectRatio, "f8"));
    pk::set(*d, "npix_norm_no_crop", numberLike(np, like, "npix_norm_no_crop", s.npixNormNoCrop, "f8"));
    pk::set(*d, "npix_norm", numberLike(np, like, "npix_norm", s.npixNorm, "f8"));
    pk::set(*d, "skew", numberLike(np, like, "skew", s.skew, "f4"));
    pk::set(*d, "std", numberLike(np, like, "std", s.std, "f4"));
    if (!like || pk::get(*like, "snr")) pk::set(*d, "snr", numberLike(np, like, "snr", s.snr, "f4"));
    if (like)  // (a plane of several: suite2p's combined view reads each ROI's plane)
        if (const pk::Ref plane = pk::get(*like, "iplane")) pk::set(*d, "iplane", plane);
    return d;
}

// Where a ROI's entry comes from: one of the files read (0 the plane's stat.npy, 1 the junk's) and its row there.
struct Origin {
    int file = -1, row = -1;
};
struct Sources {
    pk::Ref roots[2];
    std::vector<pk::Ref>* entries[2] = {nullptr, nullptr};
    std::vector<PixelKey> keys[2];
    std::vector<char> used[2];
    std::unordered_multimap<uint64_t, Origin> byHash;

    void index(int file) {
        if (!entries[file]) return;
        keys[file].resize(entries[file]->size()), used[file].assign(entries[file]->size(), 0);
        for (size_t r = 0; r < entries[file]->size(); ++r) {
            PixelKey& k = keys[file][r];
            if (!ints(pk::get(*(*entries[file])[r], "ypix"), k.y) || !ints(pk::get(*(*entries[file])[r], "xpix"), k.x)) continue;
            byHash.emplace(k.hash(), Origin{file, int(r)});
        }
    }
    // The entry with these pixels not taken yet, from `prefer` if it has one.
    Origin take(const RoiStat& s, int prefer) {
        const PixelKey k{s.ypix, s.xpix};
        Origin best;
        const auto range = byHash.equal_range(k.hash());
        for (auto it = range.first; it != range.second; ++it) {
            const Origin o = it->second;
            if (used[o.file][size_t(o.row)] || !(keys[o.file][size_t(o.row)] == k)) continue;
            if (best.file < 0 || (o.file == prefer && best.file != prefer) || (o.file == best.file && o.row < best.row)) best = o;
        }
        if (best.file >= 0) used[best.file][size_t(best.row)] = 1;
        return best;
    }
};

bool writeEntries(const fs::path& file, const pk::Numpy& np, std::vector<pk::Ref> entries, std::string& err) {
    const int64_t n = int64_t(entries.size());
    return pk::writeObjectNpy(file, {n}, np.objects(std::move(entries)), err);
}

// One of the second channel's tables (rows of `width` values a ROI) put in the new ROI order.
template <class T>
bool remapTable(const fs::path& dir, const fs::path& stage, const std::string& name, const char* descr, T fill, size_t oldRows, size_t oldJunkRows,
                const std::vector<Origin>& plane, const std::vector<Origin>* junk, std::vector<std::string>& planeFiles,
                std::vector<std::string>& junkFiles, std::string& err) {
    if (!there(dir / name)) return true;
    std::vector<int64_t> shape, junkShape;
    std::vector<T> table, junkTable;
    if (!readNpyAs(dir / name, descr, shape, table) || shape.size() != 2 || size_t(shape[0]) != oldRows)
        return err = name + " does not match stat.npy (one row a ROI expected): " + dir.u8string(), false;
    const size_t width = size_t(shape[1]);
    const bool hasJunk = there(dir / "junk" / name) && readNpyAs(dir / "junk" / name, descr, junkShape, junkTable) && junkShape.size() == 2 &&
                         size_t(junkShape[0]) == oldJunkRows && size_t(junkShape[1]) == width;
    const auto rows = [&](const std::vector<Origin>& order) {
        std::vector<T> out(order.size() * width, fill);
        for (size_t r = 0; r < order.size(); ++r) {
            const Origin o = order[r];
            const std::vector<T>* from = o.file == 0 ? &table : o.file == 1 && hasJunk ? &junkTable : nullptr;
            if (from) std::copy_n(from->begin() + std::ptrdiff_t(size_t(o.row) * width), width, out.begin() + std::ptrdiff_t(r * width));
        }
        return out;
    };
    if (!writeNpy(stage / name, descr, {int64_t(plane.size()), int64_t(width)}, rows(plane))) return err = "Cannot stage " + name, false;
    planeFiles.push_back(name);
    if (junk && !junk->empty()) {
        if (!writeNpy(stage / "junk" / name, descr, {int64_t(junk->size()), int64_t(width)}, rows(*junk))) return err = "Cannot stage junk " + name, false;
        junkFiles.push_back(name);
    }
    return true;
}

bool planeOfSuite2p(const fs::path& plane) {
    if (!there(plane / "ops.npy") || !there(plane / "stat.npy")) return false;
    if (!there(plane / "ops.json")) return true;
    json ops;
    return readJson(plane / "ops.json", ops) && imported(ops);
}
bool planeName(const fs::path& p) {
    const std::string n = p.filename().u8string();
    if (n.size() < 6 || n.rfind("plane", 0) != 0) return false;
    for (size_t k = 5; k < n.size(); ++k)
        if (n[k] < '0' || n[k] > '9') return false;
    return true;
}
bool hasPlanes(const fs::path& root) {
    for (int k = 0; k < 64; ++k)
        if (planeOfSuite2p(root / fs::u8path("plane" + std::to_string(k)))) return true;
    return false;
}

}  // namespace

const std::vector<std::string>& rowTables() {
    static const std::vector<std::string> names = {"redcell.npy", "F_chan2.npy", "Fneu_chan2.npy"};
    return names;
}

bool findProject(const fs::path& given, fs::path& root, fs::path* plane) {
    std::error_code ec;
    fs::path p = given;
    if (plane) plane->clear();
    if (p.empty()) return false;
    if (!fs::is_directory(ioPath(p, 48), ec)) p = p.parent_path();
    if (p.empty()) return false;
    if (p.filename().empty()) p = p.parent_path();  // (given with a separator at its end)
    if (planeName(p) && planeOfSuite2p(p)) {
        if (plane) *plane = p;
        return root = p.parent_path(), true;
    }
    if (hasPlanes(p)) return root = p, true;
    return false;
}

bool refreshPlane(const fs::path& plane, std::string& report, std::string& err) {
    try {
        if (!there(plane / "ops.npy") || !there(plane / "stat.npy")) return true;
        json old;
        const bool hadOps = there(plane / "ops.json");
        if (hadOps && (!readJson(plane / "ops.json", old) || !imported(old))) return true;  // (neo2p's own, or not readable: left as it is)
        const json opsPrint = fingerprint(plane / "ops.npy"), statPrint = fingerprint(plane / "stat.npy");
        if (hadOps && old.at(kMark).value("ops_npy", json()) == opsPrint && old.at(kMark).value("stat_npy", json()) == statPrint &&
            there(plane / "stat.json"))
            return true;

        pk::Ref opsRoot, opsDict, statRoot;
        std::vector<pk::Ref>* entries = nullptr;
        if (!readDict(plane / "ops.npy", opsRoot, opsDict, err) || !readEntries(plane / "stat.npy", statRoot, entries, err)) return false;
        const pk::Value& o = *opsDict;
        const int W = int(number(o, "Lx", 0)), H = int(number(o, "Ly", 0));
        int T = int(number(o, "nframes", 0));
        if (W <= 0 || H <= 0) return err = "suite2p's ops.npy has no Lx / Ly: " + plane.u8string(), false;
        {  // the traces' own length where ops has none (and what loadPlane will hold them to)
            std::FILE* f = _wfopen(npyIoPath(plane / "F.npy", false).wstring().c_str(), L"rb");
            std::string descr;
            std::vector<int64_t> shape;
            const bool ok = f && readNpyHeader(f, descr, shape);
            if (f) std::fclose(f);
            if (!ok || shape.size() != 2) return err = "suite2p's F.npy is not there or not readable: " + plane.u8string(), false;
            if (size_t(shape[0]) != entries->size()) return err = "suite2p's F.npy does not match its stat.npy: " + plane.u8string(), false;
            T = int(shape[1]);
        }

        std::vector<RoiStat> stat(entries->size());
        for (size_t r = 0; r < entries->size(); ++r)
            if (!roiOf(*(*entries)[r], stat[r], err)) return err += " (ROI " + std::to_string(r) + " of " + (plane / "stat.npy").u8string() + ")", false;
        for (const RoiStat& s : stat)
            for (size_t k = 0; k < s.ypix.size(); ++k)
                if (s.ypix[k] < 0 || s.ypix[k] >= H || s.xpix[k] < 0 || s.xpix[k] >= W) return err = "A ROI of suite2p's stat.npy is outside the image: " + plane.u8string(), false;
        {  // what neo2p alone holds of a ROI (added by hand, its type), kept where the pixels are the same
            std::vector<RoiStat> before;
            std::string ignored;
            if (hadOps && readStatJson(plane / "stat.json", before, ignored)) {
                std::unordered_multimap<uint64_t, size_t> byHash;
                for (size_t r = 0; r < before.size(); ++r) byHash.emplace(PixelKey{before[r].ypix, before[r].xpix}.hash(), r);
                for (RoiStat& s : stat) {
                    const auto range = byHash.equal_range(PixelKey{s.ypix, s.xpix}.hash());
                    for (auto it = range.first; it != range.second; ++it)
                        if (before[it->second].ypix == s.ypix && before[it->second].xpix == s.xpix) {
                            s.manual = before[it->second].manual, s.type = before[it->second].type;
                            break;
                        }
                }
            }
        }

        std::vector<double> yr, xr;
        if (const pk::Ref v = pk::get(o, "yrange")) pk::asNumbers(*v, yr);
        if (const pk::Ref v = pk::get(o, "xrange")) pk::asNumbers(*v, xr);
        for (auto [key, file] : {std::pair<const char*, const wchar_t*>{"meanImg", L"meanImg.npy"}, {"meanImgE", L"meanImgE.npy"},
                                 {"Vcorr", L"Vcorr.npy"}, {"max_proj", L"max_proj.npy"}}) {
            const std::vector<float> img = image(o, key, H, W, yr, xr);
            std::error_code ec;
            if (img.empty()) fs::remove(ioPath(plane / file, 48), ec);  // (one of an earlier reading is not this ops')
            else if (!writeNpy(plane / file, "<f4", {int64_t(H), int64_t(W)}, img)) return err = "Cannot write: " + (plane / file).u8string(), false;
        }
        if (!writeStatJson(plane / L"stat.json", stat, err)) return false;

        json ops = hadOps ? old : json::object();
        const pk::Value* extraction = nullptr;
        const pk::Value* baseline = nullptr;
        if (const pk::Ref g = pk::get(o, "extraction"); g && g->kind == pk::Value::Dict) extraction = g.get();   // (suite2p 1.x: in groups)
        if (const pk::Ref g = pk::get(o, "dcnv_preprocess"); g && g->kind == pk::Value::Dict) baseline = g.get();
        const double fsHz = number(o, "fs", 0), tau = number(o, "tau", 1.0);
        ops["name"] = plane.filename().u8string();
        ops["Lx"] = W, ops["Ly"] = H, ops["nframes"] = T, ops["fs"] = fsHz;
        ops["rois"] = stat.size();
        if (!ops.contains("tau")) ops["tau"] = tau;  // (kept when deconvolved again here with another)
        if (!ops.contains("extract")) {
            json e = json::object();
            e["neucoeff"] = extraction ? number(*extraction, "neuropil_coefficient", 0.7) : number(o, "neucoeff", 0.7);
            const pk::Value& x = extraction ? *extraction : o;
            const pk::Value& b = baseline ? *baseline : o;
            for (const char* key : {"inner_neuropil_radius", "min_neuropil_pixels", "lam_percentile"})
                if (pk::get(x, key)) e[key] = number(x, key, 0);
            if (pk::get(x, "allow_overlap")) e["allow_overlap"] = number(x, "allow_overlap", 0) != 0;
            for (const char* key : {"win_baseline", "sig_baseline"})
                if (pk::get(b, key)) e[key] = number(b, key, 0);
            e["tau"] = ops["tau"], e["fs"] = fsHz;
            ops["extract"] = e;
        }
        {
            std::vector<double> diameter;
            const pk::Ref v = pk::get(o, "diameter");
            if (v && pk::asNumbers(*v, diameter) && diameter.size() == 2 && diameter[0] > 0 && diameter[1] > 0)
                ops["detect"] = {{"diameter", {diameter[0], diameter[1]}}};
            else if (double d; v && pk::asNumber(*v, d) && d > 0) ops["detect"] = {{"diameter", {d, d}}};
        }
        std::string version = text(o, "suite2p_version");
        if (version.empty()) version = text(o, "version");
        ops["suite2p_ops"] = plain(o);
        ops[kMark] = {{"version", version}, {"ops_npy", opsPrint}, {"stat_npy", statPrint},
                      {"note", "suite2p's plane folder read by neo2p: ops.json, stat.json and the image .npy files beside suite2p's are neo2p's"}};
        if (!writeText(plane / "ops.json", ops.dump(1) + "\n", err)) return false;
        report += "suite2p" + (version.empty() ? std::string() : " " + version) + ": " + plane.filename().u8string() + " read (" +
                  std::to_string(stat.size()) + " ROIs, " + std::to_string(T) + " frames)\n";
        return true;
    } catch (const std::exception& e) {
        return err = "Reading suite2p's " + plane.u8string() + ": " + e.what(), false;
    }
}

bool refresh(const fs::path& root, std::string& report, std::string& err) {
    for (int k = 0; k < 64; ++k) {
        const fs::path plane = root / fs::u8path("plane" + std::to_string(k));
        if (planeOfSuite2p(plane) && !refreshPlane(plane, report, err)) return false;
    }
    return true;
}

bool stageEdit(const fs::path& dir, const fs::path& stage, const std::vector<RoiStat>& stat, const std::vector<RoiStat>* junk, json& ops,
               std::vector<std::string>& planeFiles, std::vector<std::string>& junkFiles, std::string& err) {
    try {
        Sources src;
        if (!readEntries(dir / "stat.npy", src.roots[0], src.entries[0], err)) return false;
        std::string ignored;
        if (there(dir / "junk" / "stat.npy") && !readEntries(dir / "junk" / "stat.npy", src.roots[1], src.entries[1], ignored)) src.entries[1] = nullptr;
        src.index(0), src.index(1);
        pk::Numpy np;
        np.learn(*src.roots[0]);
        const pk::Value* like = src.entries[0]->empty() ? nullptr : (*src.entries[0])[0].get();
        const auto order = [&](const std::vector<RoiStat>& rois, int prefer, std::vector<Origin>& origins, std::vector<pk::Ref>& out) {
            origins.resize(rois.size()), out.resize(rois.size());
            for (size_t r = 0; r < rois.size(); ++r) {
                origins[r] = src.take(rois[r], prefer);
                out[r] = origins[r].file >= 0 ? (*src.entries[origins[r].file])[size_t(origins[r].row)] : entryOf(np, rois[r], like);
            }
        };
        std::vector<Origin> planeFrom, junkFrom;
        std::vector<pk::Ref> planeEntries, junkEntries;
        order(stat, 0, planeFrom, planeEntries);
        if (junk) order(*junk, 1, junkFrom, junkEntries);
        const size_t oldRows = src.entries[0]->size(), oldJunkRows = src.entries[1] ? src.entries[1]->size() : 0;
        if (!writeEntries(stage / "stat.npy", np, std::move(planeEntries), err)) return false;
        if (junk && !junk->empty() && !writeEntries(stage / "junk" / "stat.npy", np, std::move(junkEntries), err)) return false;
        const std::vector<Origin>* junkOrder = junk ? &junkFrom : nullptr;
        if (!remapTable<double>(dir, stage, "redcell.npy", "<f8", 0.0, oldRows, oldJunkRows, planeFrom, junkOrder, planeFiles, junkFiles, err) ||
            !remapTable<float>(dir, stage, "F_chan2.npy", "<f4", std::numeric_limits<float>::quiet_NaN(), oldRows, oldJunkRows, planeFrom, junkOrder,
                               planeFiles, junkFiles, err) ||
            !remapTable<float>(dir, stage, "Fneu_chan2.npy", "<f4", std::numeric_limits<float>::quiet_NaN(), oldRows, oldJunkRows, planeFrom, junkOrder,
                               planeFiles, junkFiles, err))
            return false;
        ops[kMark]["stat_npy"] = fingerprint(stage / "stat.npy");
        return true;
    } catch (const std::exception& e) {
        return err = std::string("Cannot stage suite2p's stat.npy: ") + e.what(), false;
    }
}

bool keepOriginals(const fs::path& dir, const std::vector<std::string>& names, std::string& err) {
    std::error_code ec;
    const fs::path keep = dir / kOriginals;
    for (const std::string& name : names) {
        if (!there(dir / name) || there(keep / name)) continue;
        fs::create_directories(ioPath(keep, 48), ec);
        if (ec) return err = "Cannot make " + keep.u8string() + ": " + ec.message(), false;
        const fs::path tmp = keep / (name + ".tmp");
        fs::copy_file(ioPath(dir / name, 48), ioPath(tmp, 48), fs::copy_options::overwrite_existing, ec);
        if (ec) return err = "Cannot keep suite2p's " + name + ": " + ec.message(), false;
        renameRunEntry(tmp, keep / name, ec, true);
        if (ec) return err = "Cannot keep suite2p's " + name + ": " + ec.message(), false;
    }
    return true;
}

}  // namespace neo2p::suite2p
