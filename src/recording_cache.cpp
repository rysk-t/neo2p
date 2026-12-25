// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// recording_cache's definitions (recording_cache.h).
#include "finite_bits.h"
#include "recording_cache.h"

#include <algorithm>
#include <cstring>
#include <fstream>

#include "png_write.h"
#include "export_file.h"
#include "text.h"

namespace neo2p::core::vproc {

namespace fs = std::filesystem;
using namespace detail;

std::string fileStamp(const fs::path& f) {
    std::error_code ec;
    const auto path=neo2p::ioPath(f);
    const uintmax_t n = fs::file_size(path, ec);
    if (ec) return "";
    const auto t = fs::last_write_time(path, ec);
    return fmt("%llu@%lld", (unsigned long long)n, (long long)t.time_since_epoch().count());
}

std::string recordingStamp(const Recording& r) {
    std::string s;
    for (const fs::path& f : r.dataFiles()) s += (s.empty() ? "" : ";") + f.filename().u8string() + ":" + fileStamp(f);
    if (r.joined()) {  // a session's: each member's folder and frames too (two days' scan.dat apart)
        for (size_t i = 0; i < r.members().size(); ++i)
            s += fmt(";%s:%d", r.members()[i]->firstFile().parent_path().filename().u8string().c_str(), r.members()[i]->T);
        for (size_t i = 0; i < r.members().size(); ++i)  // (a later file of a recording may start within a volume)
            if (r.members()[i]->pageOrder != r.pageOrder) s += fmt(";%zu:", i + 1) + r.members()[i]->pageOrder;
    }
    if (r.valueShift) s += fmt(";values>>%d", r.valueShift);  // a DCIMG's halved values (2026-11-19): not what was made before
    // An AD zero other than 8192 (another microscope's TIFF read as stored, 2026-12-10): its traces and images not the ones
    // made with 8192 taken off before
    if (r.cfg.adZero != 8192) s += fmt(";ad_zero=%g", r.cfg.adZero);
    // A ScanImage TIFF's pages taken otherwise than before 2026-12-22 (Recording::pageOrder)
    if (!r.pageOrder.empty()) s += ";" + r.pageOrder;
    return s;
}

bool saveCache(const fs::path& f, const nlohmann::json& head, const void* data, size_t bytes) {
    std::string err;
    if(!neo2p::ensureCacheDirectory(f.parent_path(),err)||!neo2p::checkRunFile(f,err))return false;
    ExportFile tmp;if(!tmp.create(f,err))return false;
    {
        std::ofstream o(tmp.path, std::ios::binary);
        o << head.dump() << '\n';
        if (bytes) o.write(static_cast<const char*>(data), std::streamsize(bytes));
        o.close();if(!o)return false;
    }
    return tmp.publish(f,err);
}

bool loadCache(const fs::path& f, const nlohmann::json& want, nlohmann::json& head, std::vector<char>& data) {
    std::ifstream in(neo2p::ioPath(f), std::ios::binary);
    std::string line;
    if (!in || !std::getline(in, line)) return false;
    try {
        head = nlohmann::json::parse(line);
    } catch (const std::exception&) {
        return false;
    }
    if (!head.is_object()) return false;
    if (want.contains("interpolation") && !head.contains("interpolation")) head["interpolation"] = "bilinear";
    for (const auto& [k, v] : want.items())
        if (!head.contains(k) || head[k] != v) return false;
    data.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return true;
}

bool savePlanesByFrame(const Recording& r, const Entry& e, int n) {
    const fs::path f = planesByFrameFile(r, e);
    if (f.empty()) return false;
    std::string err;if(!neo2p::ensureCacheDirectory(f.parent_path(),err)||!neo2p::checkRunFile(f,err))return false;
    ExportFile tmp;if(!tmp.create(f,err))return false;
    std::ofstream o(tmp.path, std::ios::binary);
    o << nlohmann::json{{"planes", n}, {"what", "the frames cycle through this many focuses: frame t * planes + k is plane k"}}.dump(1) << "\n";
    o.close();return bool(o)&&tmp.publish(f,err);
}


std::vector<std::vector<int>> recordingMin(const Recording& r, const std::atomic<bool>* cancel, std::atomic<int>* progress) {
    std::vector<std::vector<int>> m(size_t(r.planes), std::vector<int>(size_t(r.adCh), 65535));
    const size_t px = size_t(r.W) * r.H;
    for (int t = 0; t < r.T && !(cancel && *cancel); ++t)
        for (int z = 0; z < r.Z && !(cancel && *cancel); ++z) {
            for (int c = 0; c < r.C && c < r.planes * r.adCh; ++c) {
                if (r.signalFilled(t, z, c)) continue;
                const uint16_t* p = r.plane(t, z, c);
                if (!p) continue;
                uint16_t lo = 65535;
                size_t mat = 0;
                uint16_t mv[4];
                const bool marked = r.marks(p, mat, mv);  // a DCIMG's camera mark: its 0s left out, the values it stands for in
                for (size_t i = 0; i < px; ++i) lo = std::min(lo, p[i] ? valueOf(r, p[i]) : uint16_t(65535));
                for (int k = 0; marked && k < 4; ++k) lo = std::min(lo, mv[k] ? valueOf(r, mv[k]) : uint16_t(65535));
                int& v = m[size_t(c / r.adCh)][size_t(c % r.adCh)];
                v = std::min(v, int(lo));
            }
            if (progress) *progress = t * r.Z + z + 1;
        }
    for (auto& v : m)
        for (int& x : v)
            if (x >= 65535) x = 0;
    return m;
}

std::vector<std::vector<int>> cachedMin(const Recording& r, const std::atomic<bool>* cancel, std::atomic<int>* progress, bool* fromCache) {
    const fs::path d = cacheDir(r), f = d.empty() ? fs::path() : d / fs::u8path(r.cacheName() + "_min.json");
    const nlohmann::json want = {{"what", "min"}, {"stamp", recordingStamp(r)}, {"observation_version", kObservationVersion}};
    nlohmann::json head;
    std::vector<char> data;
    if (fromCache) *fromCache = false;
    if (!f.empty() && loadCache(f, want, head, data) && head.contains("min") && head["min"].is_array()) {
        if (fromCache) *fromCache = true;
        return head["min"].get<std::vector<std::vector<int>>>();
    }
    std::vector<std::vector<int>> m = recordingMin(r, cancel, progress);
    if (cancel && *cancel) return m;
    nlohmann::json h = want;
    h["min"] = m;
    if (!f.empty()) saveCache(f, h, nullptr, 0);
    return m;
}

PixelMin cachedPixelMin(const Recording& r, const std::atomic<bool>* cancel, std::atomic<int>* progress, bool* fromCache) {
    const fs::path d = cacheDir(r), f = d.empty() ? fs::path() : d / fs::u8path(r.cacheName() + "_pxmin.u16");
    const size_t px = size_t(r.W) * r.H;
    const int S = std::min(r.C, r.planes * r.adCh);
    // "2": zeros counted in another software's recordings, at most 32767, a DCIMG's camera mark put back
    // "zero": how 0 was taken (a review: a session.json added or removed changes it for a TIFF, the stamp not)
    const nlohmann::json want = {{"what", "pixel min 2"}, {"stamp", recordingStamp(r)}, {"W", r.W}, {"H", r.H}, {"signals", S},
                                 {"zero", r.rigColours ? "no data" : "a value"}, {"observation_version", kObservationVersion}};
    nlohmann::json head;
    std::vector<char> data;
    if (fromCache) *fromCache = false;
    if (!f.empty() && loadCache(f, want, head, data) && data.size() == size_t(S) * px * 2) {
        PixelMin m(size_t(S), std::vector<uint16_t>(px, uint16_t(0)));
        for (int c = 0; c < S; ++c) std::memcpy(m[size_t(c)].data(), data.data() + size_t(c) * px * 2, px * 2);
        if (fromCache) *fromCache = true;
        return m;
    }
    PixelMin m = recordingPixelMin(r, cancel, progress);
    if (m.empty() || (cancel && *cancel)) return m;
    std::vector<uint16_t> all;
    all.reserve(size_t(S) * px);
    for (const auto& v : m) all.insert(all.end(), v.begin(), v.end());
    if (!f.empty()) saveCache(f, want, all.data(), all.size() * 2);
    return m;
}


// A kept projection as pictures beside its .f32 (to paste into slides): each signal (plane x channel)
// an 8-bit grey PNG between its 1st and 99.9th percentiles, <file>[_p<plane>][_ch<c>].png, and each plane of two or more
// channels a 24-bit one too (<file>[_p<plane>]_rgb.png: magenta, green, red, cyan in the channels' order, the window's
// default colours). Made when the first is not there (a projection kept before this, too).
static void projectionPngs(const fs::path& f32, const Recording& r, const std::vector<float>& v) {
    std::string err;if(!neo2p::checkCacheDirectory(f32.parent_path(),err))return;
    const size_t px = size_t(r.W) * r.H;
    const int ad = std::max(1, r.adCh), planes = std::max(1, r.planes);
    if (px == 0 || v.size() != px * size_t(planes) * size_t(ad)) return;
    fs::path base = f32;
    base.replace_extension();
    const auto name = [&](int s, const std::string& tail) {
        fs::path p = base;
        p += fs::u8path((planes > 1 ? fmt("_p%d", s) : std::string()) + tail + ".png");
        return p;
    };
    std::error_code ec;
    if (neo2p::runPathExists(name(planes - 1, ad > 1 ? "_rgb" : ""), ec)) return;  // the last one written: all are there
    static const uint8_t colour[4][3] = {{255, 0, 255}, {0, 255, 0}, {255, 0, 0}, {0, 255, 255}};
    std::vector<uint8_t> grey(px), rgb;
    std::vector<float> sorted;
    for (int s = 0; s < planes; ++s) {
        if (ad > 1) rgb.assign(px * 3, 0);
        for (int c = 0; c < ad; ++c) {
            const float* a = v.data() + (size_t(s) * size_t(ad) + size_t(c)) * px;
            sorted.clear();
            std::copy_if(a, a + px, std::back_inserter(sorted), [](float x) { return finiteBits(x); });
            if (sorted.empty()) sorted.push_back(0);
            std::sort(sorted.begin(), sorted.end());
            const float lo = sorted[sorted.size() / 100], hi = std::max(lo + 1e-6f, sorted[size_t(double(sorted.size() - 1) * 0.999)]);
            for (size_t i = 0; i < px; ++i) grey[i] = !finiteBits(a[i]) ? 0 : uint8_t(std::clamp((a[i] - lo) / (hi - lo), 0.f, 1.f) * 255.f + 0.5f);
            writePng(name(s, ad > 1 ? fmt("_ch%d", c) : std::string()), grey.data(), r.W, r.H, 1);
            if (ad > 1 && c < 4)
                for (size_t i = 0; i < px; ++i)
                    for (int k = 0; k < 3; ++k) rgb[3 * i + size_t(k)] = uint8_t(std::min(255, rgb[3 * i + size_t(k)] + grey[i] * colour[c][k] / 255));
        }
        if (ad > 1) writePng(name(s, "_rgb"), rgb.data(), r.W, r.H, 3);
    }
}

std::vector<std::vector<float>> cachedProjections(const Recording& r, bool overT, int at, const std::vector<int>& modes,
                                                  const MotionTable* m, const std::string& motionStamp,
                                                  const std::atomic<bool>* cancel, std::atomic<int>* progress, int* fromCache, int maxFrames,const ViewScan* scan) {
    std::vector<std::vector<float>> out(modes.size());
    const int total = overT ? r.T : r.Z, frames = projFrames(r, overT, maxFrames);
    const bool some = frames < total;  // not every frame: its own file and its count in the header
    const fs::path d = cacheDir(r);
    const bool keep = !d.empty() && (!m || !motionStamp.empty());
    const size_t values = size_t(r.W) * r.H * size_t(r.C);
    const std::string stamp = keep ? recordingStamp(r) : "";
    const auto file = [&](int mode) {
        return d / fs::u8path(r.cacheName() + (scan ? "_scan_"+scan->id() : "") + fmt("_proj_%s_over%s_at%d%s_obs%d%s.f32", projName(mode), overT ? "T" : "Z", at, m ? "_mc2" : "", kObservationVersion,
                                                                    some ? fmt("_n%d", frames).c_str() : ""));
    };
    const auto want = [&](int mode) {  // median: Max's (kMaxMedian; those made before 2026-10-29 had none, so are made again)
        nlohmann::json j{{"what", "projection"}, {"mode", projName(mode)}, {"stamp", stamp}, {"over", overT ? "T" : "Z"},
                         {"at", at},           {"motion", m ? motionStamp : "-"}, {"values", values},
                         {"median", mode == 2 ? maxMedian(frames, overT) : 1}};
        if (m) j["interpolation"] = interpolationName(m->opt.interpolation);
        j["observation_version"] = kObservationVersion;
        if (some) j["frames"] = frames;
        if (scan) j["scan_fingerprint"] = scan->id();
        return j;
    };
    bool need[3] = {false, false, false};  // mean, std, max
    if (fromCache) *fromCache = 0;
    for (size_t k = 0; k < modes.size(); ++k) {
        nlohmann::json head;
        std::vector<char> data;
        if (keep && loadCache(file(modes[k]), want(modes[k]), head, data) && data.size() == values * sizeof(float)) {
            out[k].assign(reinterpret_cast<const float*>(data.data()), reinterpret_cast<const float*>(data.data()) + values);
            if (fromCache) ++*fromCache;
            projectionPngs(file(modes[k]), r, out[k]);
        } else {
            need[modes[k] == 1 ? 0 : modes[k] == 3 ? 1 : 2] = true;
        }
    }
    if (!need[0] && !need[1] && !need[2]) return out;
    Projections p = projectAll(r, overT, overT ? 0 : at, overT ? at : 0, need, m, cancel, progress, maxFrames,scan);
    if (cancel && *cancel) return out;
    for (size_t k = 0; k < modes.size(); ++k) {
        if (!out[k].empty()) continue;
        out[k] = p.of(modes[k]);
        p.encodeMissing(out[k]);
        if (keep && saveCache(file(modes[k]), want(modes[k]), out[k].data(), out[k].size() * sizeof(float))) projectionPngs(file(modes[k]), r, out[k]);
    }
    return out;
}


}  // namespace neo2p::core::vproc
