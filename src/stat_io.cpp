// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "stat_io.h"
#include "finite_bits.h"
#include "soma_model.h"
#include "shape.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>

#include <nlohmann/json.hpp>

#include "npy.h"
#include "run_path.h"

namespace neo2p {

namespace fs = std::filesystem;
using nlohmann::json;

void addSomaMetadata(json& metadata, SomaPolarity used, const std::vector<uint8_t>& frameRead) {
    metadata["soma_polarity_used"] = somaPolarityName(used);
    metadata["soma_score_model"] = soma_model::identifier;
    metadata["soma_score_default_cut"] = soma_model::threshold;
    // A joint read may fail because a different plane is missing. An empty array explicitly
    // means every frame in the bins was used. Standalone detection has no frame history.
    if (!frameRead.empty()) {
        const size_t total = metadata.at("bin").get<size_t>() * metadata.at("nbinned").get<size_t>();
        auto& skipped = metadata["soma_excluded_frames"] = json::array();
        for (size_t t = 0; t < total; ++t) if (!frameRead.at(t)) skipped.push_back(t);
    }
}

namespace {

// A pickle (protocol 3) built by hand: only what stat.npy needs.
struct Pickle {
    std::string b;
    void op(char c) { b += c; }
    void u32(uint32_t v) { b.append(reinterpret_cast<const char*>(&v), 4); }
    void global(const char* mod, const char* name) { b += 'c', b += mod, b += '\n', b += name, b += '\n'; }
    void str(const std::string& s) { op('X'), u32(uint32_t(s.size())), b += s; }
    void bytes(const void* p, size_t n) { op('B'), u32(uint32_t(n)), b.append(static_cast<const char*>(p), n); }
    void integer(int64_t v) {
        if (v >= INT32_MIN && v <= INT32_MAX) {
            op('J');
            const int32_t w = int32_t(v);
            b.append(reinterpret_cast<const char*>(&w), 4);
        } else {
            op('\x8a'), b += char(8);
            b.append(reinterpret_cast<const char*>(&v), 8);
        }
    }
    void real(double v) {
        op('G');
        uint64_t u;
        std::memcpy(&u, &v, 8);
        for (int k = 7; k >= 0; --k) b += char((u >> (8 * k)) & 0xFF);  // big-endian
    }
    void boolean(bool v) { op(v ? '\x88' : '\x89'); }
    void jsonValue(const json& v) {
        if (v.is_null()) op('N');
        else if (v.is_boolean()) boolean(v.get<bool>());
        else if (v.is_number_integer()) integer(v.get<int64_t>());
        else if (v.is_number()) real(v.get<double>());
        else if (v.is_string()) str(v.get<std::string>());
        else if (v.is_array()) { op(']'); if (!v.empty()) { op('('); for (const auto& x : v) jsonValue(x); op('e'); } }
        else if (v.is_object()) { op('}'); if (!v.empty()) { op('('); for (auto it = v.begin(); it != v.end(); ++it) { str(it.key()); jsonValue(it.value()); } op('u'); } }
    }
    // numpy.array(numpy.frombuffer(data, descr)): a writable copy
    void array(const void* p, size_t n, const char* descr) {
        global("numpy", "array");
        op('(');
        global("numpy", "frombuffer");
        op('('), bytes(p, n), str(descr), op('t'), op('R');
        op('t'), op('R');
    }
};

template <class T>
std::vector<int64_t> wide(const std::vector<T>& v) {
    return std::vector<int64_t>(v.begin(), v.end());
}

}  // namespace

bool writeOpsNpy(const fs::path& dir, const json& ops, std::string& err, const fs::path& stagedFile) {
    Pickle p;
    p.op('\x80'), p.b += char(3);
    p.global("numpy", "array"), p.op('('), p.op('}'), p.op('(');
    for (auto it = ops.begin(); it != ops.end(); ++it) {
        p.str(it.key());
        if (it.key() == "date_proc" && it.value().is_number_integer()) {
            // datetime.fromtimestamp(...).astimezone(), as suite2p's run_s2p records.
            p.global("builtins", "getattr"), p.op('(');
            p.global("builtins", "getattr"), p.op('('), p.global("datetime", "datetime"), p.str("fromtimestamp"), p.op('t'), p.op('R');
            p.op('('), p.integer(it.value().get<int64_t>()), p.op('t'), p.op('R');
            p.str("astimezone"), p.op('t'), p.op('R'), p.op(')'), p.op('R');
        } else p.jsonValue(it.value());
    }
    for (const char* key : {"meanImg", "meanImgE", "Vcorr", "max_proj"}) {
        std::vector<int64_t> shape;
        std::vector<float> data;
        if (!readNpyAs(dir / fs::u8path(std::string(key) + ".npy"), "<f4", shape, data) || shape.size() != 2)
            return err = std::string("Missing image for ops.npy: ") + key, false;
        p.str(key);
        p.global("builtins", "getattr"), p.op('('), p.array(data.data(), data.size() * sizeof(float), "<f4"), p.str("reshape"), p.op('t'), p.op('R');
        p.op('('), p.integer(shape[0]), p.integer(shape[1]), p.op('t'), p.op('R');
    }
    p.op('u'), p.str("O"), p.op('t'), p.op('R'), p.op('.');
    NpyWriter w;
    if (!w.open(stagedFile.empty()?dir/L"ops.npy":stagedFile, "|O", {}) || !w.write(p.b.data(), p.b.size()) || !w.close())
        return err = "Cannot write ops.npy: " + dir.u8string(), false;
    return true;
}

void shapeStats(std::vector<RoiStat>& stat, double umY, double umX, bool all) {
    std::vector<double> x, y;
    for (RoiStat& s : stat) {
        if (!all && std::isfinite(s.roughness) && std::isfinite(s.solidity)) continue;
        x.assign(s.xpix.begin(), s.xpix.end()), y.assign(s.ypix.begin(), s.ypix.end());
        const shape::ShapeMetrics m = shape::shapeMetrics(x, y, umY, umX);
        s.roughness = m.valid ? m.roughness : std::numeric_limits<double>::quiet_NaN();
        s.solidity = m.valid ? m.solidity : std::numeric_limits<double>::quiet_NaN();
    }
}

bool writeStatNpy(const fs::path& file, const std::vector<RoiStat>& stat, std::string& err) {
    Pickle p;
    p.op('\x80'), p.b += char(3);
    p.global("numpy", "array");
    p.op('(');
    p.op(']');
    if (!stat.empty()) p.op('(');
    for (const RoiStat& s : stat) {
        p.op('}'), p.op('(');
        const std::vector<int64_t> y = wide(s.ypix), x = wide(s.xpix);
        p.str("ypix"), p.array(y.data(), y.size() * 8, "<i8");
        p.str("xpix"), p.array(x.data(), x.size() * 8, "<i8");
        p.str("lam"), p.array(s.lam.data(), s.lam.size() * 4, "<f4");
        p.str("med"), p.op(']'), p.op('('), p.integer(s.med[0]), p.integer(s.med[1]), p.op('e');
        p.str("footprint"), p.real(s.footprint);
        p.str("npix"), p.integer(s.npix);
        p.str("soma_crop"), p.array(s.somaCrop.data(), s.somaCrop.size(), "|b1");
        p.str("npix_soma"), p.integer(s.npixSoma);
        p.str("mrs"), p.real(s.mrs);
        p.str("mrs0"), p.real(s.mrs0);
        p.str("compact"), p.real(s.compact);
        p.str("radius"), p.real(s.radius);
        p.str("aspect_ratio"), p.real(s.aspectRatio);
        p.str("npix_norm"), p.real(s.npixNorm);
        p.str("npix_norm_no_crop"), p.real(s.npixNormNoCrop);
        p.str("overlap"), p.array(s.overlap.data(), s.overlap.size(), "|b1");
        p.str("snr"), p.real(s.snr);
        p.str("skew"), p.real(s.skew);
        p.str("std"), p.real(s.std);
        p.str("roughness"), p.real(s.roughness);
        p.str("solidity"), p.real(s.solidity);
        p.op('u');
    }
    if (!stat.empty()) p.op('e');
    p.str("O");
    p.op('t'), p.op('R');
    p.op('.');
    NpyWriter w;
    if (!w.open(file, "|O", {int64_t(stat.size())}) || !w.write(p.b.data(), p.b.size()) || !w.close())
        return err = "Cannot write: " + file.u8string(), false;
    return true;
}

bool writeStatJson(const fs::path& file, const std::vector<RoiStat>& stat, std::string& err) {
    json a = json::array();
    for (const RoiStat& s : stat) {
        json soma = json::array(), ov = json::array();
        for (uint8_t v : s.somaCrop) soma.push_back(bool(v));
        for (uint8_t v : s.overlap) ov.push_back(bool(v));
        a.push_back({{"ypix", s.ypix},
                     {"xpix", s.xpix},
                     {"lam", s.lam},
                     {"med", {s.med[0], s.med[1]}},
                     {"footprint", s.footprint},
                     {"npix", s.npix},
                     {"soma_crop", soma},
                     {"npix_soma", s.npixSoma},
                     {"mrs", s.mrs},
                     {"mrs0", s.mrs0},
                     {"compact", s.compact},
                     {"radius", s.radius},
                     {"aspect_ratio", s.aspectRatio},
                     {"npix_norm", s.npixNorm},
                     {"npix_norm_no_crop", s.npixNormNoCrop},
                     {"overlap", ov},
                     {"snr", s.snr},
                     {"skew", s.skew},
                     {"std", s.std},
                     {"roughness", s.roughness},
                     {"solidity", s.solidity},
                     {"manual", s.manual}});
        if (!s.type.empty()) a.back()["type"] = s.type;  // 
        if (!s.somaOutlineExtra.empty()) a.back()["soma_outline_extra"] = s.somaOutlineExtra;
        if (core::finiteBits(s.somaScore) && s.somaScore >= 0 && s.somaScore <= 1) a.back()["soma_score"] = s.somaScore;
        if (core::finiteBits(s.somaMotionR2) && s.somaMotionR2 >= 0 && s.somaMotionR2 <= 1)
            a.back()["soma_motion_r2"] = s.somaMotionR2;
    }
    if(!checkRunFile(file,err))return false;
    std::ofstream o(ioPath(file), std::ios::binary | std::ios::trunc);
    o << a.dump() << "\n";
    o.close();  // its last bytes written and closed before it is said done (a review: saveTypes renames it over the old one)
    if (!o) return err = "Cannot write: " + file.u8string(), false;
    return true;
}

bool readStatJson(const fs::path& file, std::vector<RoiStat>& stat, std::string& err) {
    std::ifstream in(ioPath(file), std::ios::binary);
    if (!in) return err = "Cannot read: " + file.u8string(), false;
    try {
        const json a = json::parse(in);
        stat.clear();
        for (const json& q : a) {
            RoiStat s;
            s.ypix = q.at("ypix").get<std::vector<int>>(), s.xpix = q.at("xpix").get<std::vector<int>>();
            s.lam = q.at("lam").get<std::vector<float>>();
            if (s.ypix.size() != s.xpix.size() || s.lam.size() != s.ypix.size()) return err = "stat: ypix / xpix / lam differ in length", false;
            if (q.contains("med")) s.med[0] = int(q["med"][0].get<double>()), s.med[1] = int(q["med"][1].get<double>());
            // A number, or NaN where it is null (2026-11-01: a NaN statistic written as null made the plane unreadable).
            const auto num = [&](const char* key, double def) {
                if (!q.contains(key)) return def;
                return q[key].is_number() ? q[key].get<double>() : std::numeric_limits<double>::quiet_NaN();
            };
            s.footprint = num("footprint", 0.0);
            s.npix = q.value("npix", int(s.ypix.size()));
            s.npixSoma = q.value("npix_soma", s.npix);
            s.mrs = num("mrs", 0.0), s.mrs0 = num("mrs0", 0.0), s.compact = num("compact", 0.0);
            s.radius = num("radius", 0.0), s.aspectRatio = num("aspect_ratio", 0.0);
            s.npixNorm = float(num("npix_norm", 0.0)), s.npixNormNoCrop = float(num("npix_norm_no_crop", 0.0));
            s.snr = float(num("snr", 0.0)), s.skew = float(num("skew", 0.0)), s.std = float(num("std", 0.0));
            s.manual = q.value("manual", false);
            if (q.contains("soma_outline_extra")) q.at("soma_outline_extra").get_to(s.somaOutlineExtra);
            s.somaScore = num("soma_score", std::numeric_limits<double>::quiet_NaN());
            s.somaMotionR2 = num("soma_motion_r2", std::numeric_limits<double>::quiet_NaN());
            if (q.contains("type") && q["type"].is_string()) s.type = q["type"].get<std::string>();
            for (auto [key, v] : {std::pair<const char*, double*>{"roughness", &s.roughness}, {"solidity", &s.solidity}})
                if (q.contains(key) && q[key].is_number()) *v = q[key].get<double>();  // null (NaN) or missing: not computed
            if (q.contains("soma_crop"))
                for (const json& v : q["soma_crop"]) s.somaCrop.push_back(uint8_t(v.get<bool>()));
            if (q.contains("overlap"))
                for (const json& v : q["overlap"]) s.overlap.push_back(uint8_t(v.get<bool>()));
            if (s.overlap.size() != s.ypix.size()) s.overlap.assign(s.ypix.size(), 0);
            if (s.somaCrop.size() != s.ypix.size()) s.somaCrop.assign(s.ypix.size(), 1);
            stat.push_back(std::move(s));
        }
        return true;
    } catch (const std::exception& e) {
        return err = "Cannot read: " + file.u8string() + ": " + e.what(), false;
    }
}

}  // namespace neo2p
