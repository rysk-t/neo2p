// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "session.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <functional>
#include <system_error>

#include <nlohmann/json.hpp>

#include "pipeline.h"
#include "recording_process.h"
#include "text.h"

namespace neo2p {

namespace fs = std::filesystem;
using namespace neo2p::core;
using namespace neo2p::core::vproc;
using detail::fmt;
using detail::u8;
using nlohmann::json;

namespace {

// The file that names a recording among the others of its folder (openRecording picks it): its Config, its first TIFF,
// its ND2 or its DCIMG.
fs::path memberFile(const Entry& e) {
    if (!e.configs.empty()) return e.configs[0];
    if (!e.tiffs.empty()) return e.tiffs[0];
    return e.folder;
}

// Recording folders (one Config) in dir.
int configsIn(const fs::path& dir) {
    int n = 0;
    for (const Entry& o : recordingsIn(dir, "")) n += !o.configs.empty() && !o.mosaic;
    return n;
}

// A recording's name in a session: its folder's for a recording folder (the acquisition software's are named alike,
// "scan" and so on, in dated folders), else its own.
std::string sessionName(const Entry& e) { return !e.configs.empty() && configsIn(e.folder) == 1 ? e.folder.filename().u8string() : e.name; }

// Folders a search for recordings does not go into: the view's caches and the extraction's outputs.
bool skipFolder(const std::string& n) {  // (results: neo2p..., suite2pf... before 2026-11-30, suite2p...)
    return n == "_cached" || n == "post" || n.rfind("suite2p", 0) == 0 || n.rfind("neo2p", 0) == 0 || n.rfind(".", 0) == 0;
}

// dir's recordings at `depth` folders down from where the search began (0: there): a recording folder (one Config)
// counts as one item at its own depth, a file (TIFF, ND2, DCIMG) one deeper than its folder.
void findIn(const fs::path& dir, int depth, int maxLevel, std::vector<Found>& out) {
    std::error_code ec;
    const std::vector<Entry> here = recordingsIn(dir, "");
    int configs = 0;
    for (const Entry& e : here) configs += !e.configs.empty() && !e.mosaic;
    for (const Entry& e : here) {
        if (e.mosaic) continue;
        const int level = !e.configs.empty() && configs == 1 ? depth : depth + 1;
        if (level < 1 || level > maxLevel) continue;
        Found f;
        f.path = memberFile(e), f.name = sessionName(e), f.level = level;
        out.push_back(f);
    }
    if (depth + 1 > maxLevel) return;
    for (const auto& d : fs::directory_iterator(dir, ec))
        if (d.is_directory(ec) && !skipFolder(d.path().filename().u8string())) findIn(d.path(), depth + 1, maxLevel, out);
}

}  // namespace

std::vector<Found> findRecordings(const fs::path& folder, int maxLevel) {
    std::vector<Found> out;
    findIn(folder, 0, std::max(1, maxLevel), out);
    std::sort(out.begin(), out.end(), [](const Found& a, const Found& b) { return a.path < b.path; });
    return out;
}

bool isRecording(const fs::path& path) {
    std::error_code ec;
    return !fs::is_directory(path, ec) || configsIn(path) == 1;
}

double frameRate(const Recording& r, const std::string& name, std::string& from) {
    const std::vector<double> times = frameTimes(r, r.firstFile().parent_path() / fs::u8path(name + "_Timestamp.csv"));
    if (times.size() == size_t(r.T) && r.T > 1 && times.back() > times.front()) return from = "the frame times", (r.T - 1) / (times.back() - times.front());
    std::function<double(const json&)> find = [&](const json& j) -> double {
        if (j.is_object()) {
            auto it = j.find("volume_rate_hz");
            if (it != j.end() && it->is_number()) return it->get<double>();
            for (const auto& kv : j.items())
                if (double v = find(kv.value()); v > 0) return v;
        } else if (j.is_array()) {
            for (const json& e : j)
                if (double v = find(e); v > 0) return v;
        }
        return 0;
    };
    const double v = find(r.session);
    if (v > 0) return from = "session.json volume_rate_hz", v;
    if (r.headerRate > 0) return from = r.headerRateFrom, r.headerRate;
    return from = "unknown", 0.0;
}

bool sameFrameRate(const Recording& a, double& ra, std::string& fa, const Recording& b, double& rb, std::string& fb) {
    if (!(ra > 0) || !(rb > 0)) return true;
    if (fa != fb && (fa.rfind("ScanImage", 0) == 0 || fb.rfind("ScanImage", 0) == 0)) {
        if (a.timedRate > 0 && b.timedRate > 0) ra = a.timedRate, rb = b.timedRate, fa = fb = "ScanImage frameTimestamps_sec";
        else if (a.statedRate > 0 && b.statedRate > 0) ra = a.statedRate, rb = b.statedRate, fa = fb = "ScanImage header";
    }
    return std::fabs(rb - ra) <= 0.01 * ra;
}

// One recording opened: with the Planes by frame given (n >= 1), or its own choice (0: its <name>_planes_by_frame.json).
// timeSeries: one Z step and 2 frames or more, as a session's recordings are; else a Z stack or one image too.
static bool openMember(const fs::path& p, int n, const std::string& who, bool footersLater, bool timeSeries, Member& m, std::string& err) {
    std::error_code ec;
    if (!fs::exists(p, ec)) return err = "not found: " + u8(p), false;  // (openRecording would take another of its folder)
    std::vector<Entry> list;
    int pick = 0;
    if (!openRecording(p, list, pick, err)) return err = who + err, false;
    m.e = list[size_t(pick)];
    if (m.e.mosaic) return err = who + (timeSeries ? "a tiling: time series only" : "a tiling: not one recording"), false;
    m.r = std::make_shared<Recording>();
    m.r->footersLater = footersLater;
    if (!openEntry(*m.r, m.e, err, n)) return err = who + err, false;
    if (timeSeries && (m.r->T < 2 || m.r->Z != 1)) return err = who + fmt("time series only (one Z step, 2 frames or more; this has %d Z steps, %d frames)", m.r->Z, m.r->T), false;
    m.name = sessionName(m.e), m.file = memberFile(m.e);
    return true;
}

bool openOne(const fs::path& path, int planesByFrame, Member& out, std::string& err) {
    out = Member();
    return openMember(path, planesByFrame, std::string(), false, false, out, err);
}

bool openSession(const std::vector<fs::path>& paths, int planesByFrame, std::vector<Member>& out, std::string& err, bool footersLater, bool fsGiven) {
    out.clear();
    if (paths.empty()) return err = "no recording", false;
    auto open = [&](const fs::path& p, int n, Member& m) {
        return openMember(p, n, paths.size() > 1 ? u8(p) + ": " : std::string(), footersLater, true, m, err);
    };
    std::vector<Member> opened;
    int split = 1;  // the first Planes by frame choice among them
    for (const fs::path& p : paths) {
        Member m;
        if (!open(p, planesByFrame, m)) return false;
        if (split <= 1) split = m.r->framesPerCycle;
        opened.push_back(std::move(m));
    }
    int t0 = 0;
    for (size_t i = 0; i < opened.size(); ++i) {
        Member& m = opened[i];
        // Planes by frame is chosen per recording in the window (kept in its _cached): a recording without a
        // choice of its own is split as the first of the session that has one (2026-11-13: a folder of ND2 files
        // of one experiment, the choice made for some only, could not be joined). Nothing is written for it. A recording
        // whose choice is written down as 1 (chosen and taken back in the window) has chosen: it is not split for the
        // others; the check below says the two differ. (--planes-by-frame N: every recording was opened with it.)
        std::error_code ec2;
        const bool chose = planesByFrame > 0 || m.r->framesPerCycle > 1 || fs::exists(planesByFrameFile(*m.r, m.e), ec2);
        if (split > 1 && !chose) {
            Member again;
            if (!open(paths[i], split, again)) return err = m.name + ": " + err, false;
            m = std::move(again);
        }
        m.t0 = t0;
        t0 += m.r->T;
        if (!out.empty()) {
            const Recording& a = *out[0].r;
            const Recording& b = *m.r;
            const std::string vs = m.name + " (against " + out[0].name + ")";
            if (a.framesPerCycle != b.framesPerCycle)
                return err = vs + fmt(": Planes by frame differs (%d vs %d; --planes-by-frame N splits every recording alike)", b.framesPerCycle, a.framesPerCycle), false;
            if (a.W != b.W || a.H != b.H) return err = vs + fmt(": another size (%d x %d, %d x %d)", b.W, b.H, a.W, a.H), false;
            std::vector<std::string> na, nb;
            for (const PlaneSpec& s : planeSpecs(a)) na.push_back(s.name);
            for (const PlaneSpec& s : planeSpecs(b)) nb.push_back(s.name);
            if (na != nb) return err = vs + ": other paths or channels", false;
            if (motionLanes(a) != motionLanes(b)) return err = vs + ": other time-multiplex lanes", false;
            std::string fa, fb;
            double ra = frameRate(a, out[0].e.name, fa), rb = frameRate(b, m.e.name, fb);
            if (!sameFrameRate(a, ra, fa, b, rb, fb)) {
                m.rateNote = vs + (fa == fb ? fmt(": another frame rate (%.3f, %.3f frames/s)", rb, ra)
                                            : fmt(": another frame rate, not from the same place (%.3f frames/s from %s, %.3f from %s)", rb, fb.c_str(), ra, fa.c_str()));
                if (!fsGiven) return err = m.rateNote + "; --run joins them with one given by --fs HZ", false;
            }
        }
        out.push_back(std::move(m));
    }
    return true;
}

std::string sessionStem(const std::vector<Member>& m) {
    uint64_t h = 1469598103934665603ull;  // FNV-1a, 64 bits
    auto add = [&h](const std::string& s) {
        for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
        h = (h ^ 0xff) * 1099511628211ull;  // a separator
    };
    for (const Member& x : m) {
        std::error_code ec;
        const fs::path f = fs::weakly_canonical(x.file, ec);
        std::string p = u8(ec ? x.file : f);
#ifdef _WIN32
        for (char& c : p) c = char(std::tolower((unsigned char)c));  // Windows paths: case does not matter
#endif
        add(p), add(std::to_string(x.r->T));
    }
    return m.front().name + fmt("+%zu_%08x", m.size() - 1, unsigned(h ^ (h >> 32)));
}

}  // namespace neo2p
