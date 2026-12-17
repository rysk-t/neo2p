// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "recording_read.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <functional>
#include <chrono>
#include <random>
#include <system_error>

#include "export_file.h"
#include "frame.h"
#include "npy.h"
#include "pipeline.h"
#include "plane_specs.h"
#include "roi_cluster.h"
#include "run_path.h"
#include "s2p_post.h"
#include "s2p_run.h"
#include "s2p_view.h"
#include "text.h"

namespace neo2p {

namespace fs = std::filesystem;
using nlohmann::json;
using namespace neo2p::core::vproc;
using namespace neo2p::core::vproc::detail;

bool openToRead(const std::vector<fs::path>& paths, int planesByFrame, std::vector<Member>& out, std::string& err) {
    out.clear();
    if (paths.size() != 1) return openSession(paths, planesByFrame, out, err);
    Member m;
    if (!openOne(paths[0], planesByFrame, m, err)) return false;
    out.push_back(std::move(m));
    return true;
}

static int framesOf(const std::vector<Member>& session) {
    int T = 0;
    for (const Member& m : session) T += m.r->T;
    return T;
}

json recordingInfo(const std::vector<Member>& session) {
    const Recording& r = *session[0].r;
    json planes = json::array();
    const std::vector<PlaneSpec> specs = planeSpecs(r);
    for (size_t k = 0; k < specs.size(); ++k)
        planes.push_back({{"plane", int(k)}, {"path", specs[k].path}, {"channel", specs[k].channel},
                          {"delayed", specs[k].delayed}, {"name", specs[k].name}});
    json members = json::array();
    int filled = 0;
    for (const Member& m : session) {
        members.push_back({{"name", m.name}, {"file", u8(m.file)}, {"t0", m.t0}, {"frames", m.r->T}, {"ad_zero", m.r->cfg.adZero}});
        filled = filled < 0 || m.r->filledBlocks < 0 ? -1 : filled + m.r->filledBlocks;
    }
    std::string from;
    const double rate = frameRate(r, session[0].name, from);
    json info = {{"T", framesOf(session)}, {"Z", r.Z}, {"H", r.H}, {"W", r.W}, {"dtype", "<i2"},
                 {"planes", planes}, {"members", members},
                 {"fs", rate > 0 ? json(rate) : json()}, {"fs_from", from},
                 {"um", {{"y", r.cfg.step[2] > 0 ? json(r.cfg.step[2]) : json()}, {"x", r.cfg.step[1] > 0 ? json(r.cfg.step[1]) : json()}}},
                 {"scale_known", r.scaleKnown},
                 {"value_shift", r.valueShift},
                 {"filled_blocks", filled < 0 ? json() : json(filled)},
                 {"planes_by_frame", r.framesPerCycle},
                 {"note", r.note}};
    return info;
}

int frameCount(const FrameSlice& s, int T) {
    const int stop = s.stop < 0 ? T : s.stop;
    if (s.step < 1 || s.start < 0 || s.start >= stop || stop > T) return 0;
    return (stop - s.start + s.step - 1) / s.step;
}

namespace {

// Two names of one file (a link, another spelling), whether it is there yet or not.
bool sameFile(const fs::path& a, const fs::path& b) {
    std::error_code same;
    return fs::weakly_canonical(ioPath(a), same) == fs::weakly_canonical(ioPath(b), same) || fs::equivalent(ioPath(a), ioPath(b), same);
}

// part -> out and, with validOut, validPart -> validOut: both files or neither (--frames' frames and their flags,
// --corr-map's maps and what is known of them). tag: the temporary files' ending (.<8 hex>.new). False + why: OUT and
// VALID are as they were before (or why says where the earlier OUT is), and part / validPart are the caller's to remove.
bool placePair(const fs::path& part, const fs::path& out, const fs::path& validPart, const fs::path& validOut, const std::string& tag,
               const std::atomic<bool>& cancel, std::string& why) {
    // The files put in place, one command at a time for an OUT (the lock of the exports, across processes: reviews
    // 2026-12-16 - with two commands given one OUT at a time, the steps below undid each other's).
    std::error_code ec;
    ExportLock lock;
    if (!lock.acquire(out, why)) return false;
    // (asked to stop while the last frames were read or the lock was waited for: the earlier files stay as they are)
    if (cancel) return why = "Canceled", false;
    // What a command that was ended left beside these files a day or more ago (OUT.<8 hex>.new; a command still
    // writing has its file open, which is not removed). The frames set aside (.old) are someone's only copy: left.
    for (const fs::path* of : {&out, &validOut}) {
        if (of->empty()) continue;
        std::error_code e;
        const fs::path dir = of->parent_path().empty() ? fs::path(L".") : of->parent_path();
        const std::string leaf = u8(of->filename()) + ".";
        std::vector<fs::path> stale;
        for (fs::directory_iterator it(ioPath(dir), e), end; !e && it != end; it.increment(e)) {
            const std::string name = u8(it->path().filename());
            if (name.size() != leaf.size() + 12 || name.compare(0, leaf.size(), leaf) != 0 || name.compare(name.size() - 4, 4, ".new") != 0) continue;
            if (name.find_first_not_of("0123456789abcdef", leaf.size()) != name.size() - 4) continue;
            std::error_code t;
            const auto written = fs::last_write_time(it->path(), t);
            if (!t && fs::file_time_type::clock::now() - written > std::chrono::hours(24)) stale.push_back(dir / it->path().filename());
        }
        for (const fs::path& p : stale)
            if (p != part && p != validPart) removeRunEntry(p, e);
    }
    // Both files or neither: earlier frames are set aside until the flags are in place, and put back when they cannot
    // be (VALID.npy open in another program), so that the earlier pair stays a pair.
    fs::path kept;
    if (!validOut.empty() && fs::exists(ioPath(out), ec)) {
        kept = out;
        kept += fs::u8path(tag.substr(0, tag.size() - 3) + "old");
        renameRunEntry(out, kept, ec, true);
        if (ec) return why = "Cannot put in place: " + u8(out) + " (" + ec.message() + "; in use?)", false;
    }
    // OUT as it was before this command. placed: OUT holds this command's frames (the flags could not be placed): the
    // earlier take their place in one step, or with none earlier the frames go. The frames set aside are never removed
    // here: where they cannot be put back, the error names the file they are in.
    const auto back = [&](bool placed, const std::string& reason) {
        std::error_code e;
        why = reason;
        if (!kept.empty()) {
            renameRunEntry(kept, out, e, placed);
            if (e) why += "; the earlier frames are in " + u8(kept);
        } else if (placed) {
            removeRunEntry(out, e);
            if (e) why += "; the new frames are left in " + u8(out) + " (no flags of theirs)";
        }
        return false;
    };
    renameRunEntry(part, out, ec, true);
    if (ec) return back(false, "Cannot put in place: " + u8(out) + " (" + ec.message() + "; in use?)");
    if (!validOut.empty()) {
        renameRunEntry(validPart, validOut, ec, true);
        if (ec) return back(true, "Cannot put in place: " + u8(validOut) + " (" + ec.message() + "; in use?)");
    }
    if (!kept.empty()) removeRunEntry(kept, ec);
    return true;
}

// n frames of H x W written to `out` as int16 through get(i, dst): false when frame i is not there (zeros written).
// Beside its place as <out>.new, put there when all of it is written; validOut (not empty): which frames were there.
bool writeFramesFile(int n, int H, int W, const std::function<bool(int, int16_t*)>& get, const fs::path& out,
                     const fs::path& validOut, int& missing, std::string& err, const std::atomic<bool>& cancel,
                     std::atomic<int>* done) {
    const size_t px = size_t(W) * H;
    std::string safe;
    if (!checkRunFile(out, safe) || (!validOut.empty() && !checkRunFile(validOut, safe))) return err = safe, false;
    std::error_code ec;
    const fs::path folder = out.parent_path().empty() ? fs::path(L".") : out.parent_path();
    const auto space = diskSpace(folder, ec);
    const uintmax_t need = uintmax_t(n) * px * 2 + 4096;
    if (!ec && space.available < need)
        return err = fmt("not enough room for the frames in %s (%.1f GB needed, %.1f GB free)", u8(folder).c_str(), need / 1e9, space.available / 1e9), false;

    // (one file named for both would be the frames alone, the flags written over)
    if (!validOut.empty() && sameFile(out, validOut)) return err = "--valid: the same file as the frames' (" + u8(out) + ")", false;
    // (its own name: two commands given one OUT at a time would write one file between them)
    const std::string tag = fmt(".%08x.new", unsigned(std::random_device{}()));
    fs::path part = out, validPart = validOut;
    part += fs::u8path(tag);
    if (!validOut.empty()) validPart += fs::u8path(tag);
    NpyWriter w;
    const auto fail = [&](const std::string& why) {
        w.close();
        std::error_code e;
        removeRunEntry(part, e);
        if (!validPart.empty()) removeRunEntry(validPart, e);
        err = why;
        return false;
    };
    if (!w.open(part, "<i2", {n, H, W})) return fail("Cannot write: " + u8(part));
    if (!validOut.empty()) {  // (two names of one file that is not there yet: a.npy and A.npy where case does not matter)
        std::error_code same;
        if (fs::equivalent(ioPath(part), ioPath(validPart), same)) return fail("--valid: the same file as the frames' (" + u8(out) + ")");
    }
    std::vector<int16_t> frame(px);
    std::vector<uint8_t> valid(size_t(n), 0);
    missing = 0;
    for (int i = 0; i < n; ++i) {
        if (cancel) return fail("Canceled");
        const bool there = get(i, frame.data());
        if (!there) std::fill(frame.begin(), frame.end(), int16_t(0));
        valid[size_t(i)] = there ? 1 : 0;
        missing += there ? 0 : 1;
        if (!w.write(frame.data(), px * 2)) return fail("Cannot write: " + u8(part) + " (disk full?)");
        if (done) *done = i + 1;
    }
    if (!w.close()) return fail("Cannot write: " + u8(part) + " (disk full?)");
    // (the flags in a file of their own until the frames are in place: an earlier VALID.npy is not left with new flags
    // beside the earlier frames)
    if (!validOut.empty() && !writeNpy(validPart, "|u1", {n}, valid)) return fail("Cannot write: " + u8(validPart));
    std::string why;
    if (!placePair(part, out, validPart, validOut, tag, cancel, why)) return fail(why);
    return true;
}

bool readOps(const fs::path& results, int plane, json& ops, std::string& err) {
    const fs::path file = results / fs::u8path(fmt("plane%d", plane)) / L"ops.json";
    std::ifstream in(ioPath(file));
    ops = in ? json::parse(in, nullptr, false) : json(json::value_t::discarded);
    if (!ops.is_object()) return err = "no results of plane " + std::to_string(plane) + " there (" + u8(file) + ")", false;
    return true;
}

}  // namespace

bool writeFrames(const std::vector<Member>& session, const FrameSlice& s, const fs::path& out, const fs::path& validOut,
                 std::string& report, std::string& err, const std::atomic<bool>& cancel, std::atomic<int>* done) {
    const Recording& first = *session[0].r;
    const std::vector<PlaneSpec> specs = planeSpecs(first);
    const int T = framesOf(session), W = first.W, H = first.H;
    if (s.plane < 0 || s.plane >= int(specs.size())) return err = fmt("no plane %d (the recording has %d)", s.plane, int(specs.size())), false;
    if (s.z < 0 || s.z >= first.Z) return err = fmt("no Z step %d (the recording has %d)", s.z, first.Z), false;
    const int n = frameCount(s, T);
    if (n <= 0) return err = fmt("frames %d:%d:%d are not in the recording's 0:%d", s.start, s.stop < 0 ? T : s.stop, s.step, T), false;
    const PlaneSpec& ps = specs[size_t(s.plane)];
    const size_t px = size_t(W) * H;
    PlaneReaders readers;
    core::Frame f;
    const auto get = [&](int i, int16_t* dst) {
        const int t = s.start + i * s.step;
        size_t k = 0;  // the recording frame t is in
        while (k + 1 < session.size() && t >= session[k + 1].t0) ++k;
        const Member& m = session[k];
        if (!readers.planeFrame(*m.r, t - m.t0, s.z, ps.path, f) || f.width != W || f.height != H || ps.channel >= f.channels) return false;
        std::memcpy(dst, f.pixels.data() + size_t(ps.channel) * px, px * 2);
        return true;
    };
    int missing = 0;
    if (!writeFramesFile(n, H, W, get, out, validOut, missing, err, cancel, done)) return false;
    report = fmt("%d frames of %d x %d (plane %d: %s; Z step %d; frames %d:%d:%d of %d), %d not there (zeros)\n", n, H, W,
                 s.plane, ps.name.c_str(), s.z, s.start, s.stop < 0 ? T : s.stop, s.step, T, missing);
    return true;
}

bool openResultSignal(const std::vector<fs::path>& recordings, const fs::path& results, int plane, ResultSignal& out,
                      std::string& report, std::string& err, const std::atomic<bool>& cancel) {
    json ops;
    if (!readOps(results, plane, ops, err)) return false;
    if (ops.contains("raw_extraction") || preprocess::signalFiltered(ops.value("preprocessing", json::object())))
        return err = "the run's traces are not of its registered frames (a raw extraction, or filters on the signal): they cannot be "
                     "taken again from the recording",
               false;
    for (const fs::path& p : recordings) {  // (opening would take another recording of the same folder)
        std::error_code ec;
        if (!fs::exists(ioPath(p), ec)) return err = "not found: " + u8(p), false;
    }
    auto src = std::make_shared<::s2p::Source>();
    std::string how;
    if (!s2pview::prepareCorrelationSource(recordings, results, ops, plane, *src, how, err, cancel, nullptr, false, s2pview::ResultView::Movie))
        return false;
    out.T = src->T, out.H = src->H, out.W = src->W;
    out.frame = [src, plane](int t, float* buf) { return src->read(t, {plane}, {buf}, {}, true); };
    report += how;
    return true;
}

int resultFrames(const fs::path& results, int plane) {
    json ops;
    std::string err;
    return readOps(results, plane, ops, err) && ops.value("nframes", json()).is_number_integer() ? ops["nframes"].get<int>() : 0;
}

bool writeResultFrames(const std::vector<fs::path>& recordings, const fs::path& results, const FrameSlice& s, const fs::path& out,
                       const fs::path& validOut, std::string& report, std::string& err, const std::atomic<bool>& cancel,
                       std::atomic<int>* done) {
    json ops;
    if (!readOps(results, s.plane, ops, err)) return false;
    for (const fs::path& p : recordings) {  // (opening would take another recording of the same folder)
        std::error_code ec;
        if (!fs::exists(ioPath(p), ec)) return err = "not found: " + u8(p), false;
    }
    ::s2p::Source src;
    std::string how;
    if (!s2pview::prepareCorrelationSource(recordings, results, ops, s.plane, src, how, err, cancel, nullptr, false, s2pview::ResultView::Movie))
        return false;
    const int T = src.T, W = src.W, H = src.H;
    const int n = frameCount(s, T);
    if (n <= 0) return err = fmt("frames %d:%d:%d are not in the run's 0:%d", s.start, s.stop < 0 ? T : s.stop, s.step, T), false;
    const size_t px = size_t(W) * H;
    std::vector<float> signal(px);
    const auto get = [&](int i, int16_t* dst) {
        if (!src.frame(s.start + i * s.step, {s.plane}, {signal.data()})) return false;
        // as mov.npy rounds (pipeline.cpp; data.bin rounds halves to even instead)
        for (size_t j = 0; j < px; ++j)
            dst[j] = std::isfinite(signal[j]) ? int16_t(std::clamp<long>(std::lround(signal[j]), -32768, 32767)) : int16_t(0);
        return true;
    };
    int missing = 0;
    if (!writeFramesFile(n, H, W, get, out, validOut, missing, err, cancel, done)) return false;
    report = fmt("%d frames of %d x %d (plane %d of the run in %s; frames %d:%d:%d of %d), %d not there (zeros)\n", n, H, W, s.plane,
                 u8(results).c_str(), s.start, s.stop < 0 ? T : s.stop, s.step, T, missing) + how;
    return true;
}

bool writeCorrelationMap(const std::vector<fs::path>& recordings, const fs::path& results, int plane, const RoiStat& roi,
                         bool allowDataBin, int threads, const fs::path& out, const fs::path& infoOut, std::string& report,
                         std::string& err, const std::atomic<bool>& cancel, ::s2p::Progress* progress) {
    static_assert(::s2p::post::kCorrelationPlanes == kMaxPlanes * kMaxChannels, "the window's limit of planes");
    json ops;
    if (!readOps(results, plane, ops, err)) return false;
    std::string safe;
    if (!checkRunFile(out, safe) || (!infoOut.empty() && !checkRunFile(infoOut, safe))) return err = safe, false;
    if (!infoOut.empty() && sameFile(out, infoOut)) return err = "--info: the same file as the map's (" + u8(out) + ")", false;
    // (a recording that is not there: opening would take another recording of the same folder. With data.bin allowed
    // none is given then, which is what sends prepareCorrelationSource to it)
    std::vector<fs::path> paths = recordings;
    std::string gone;
    for (const fs::path& p : recordings) {
        std::error_code ec;
        if (!fs::exists(ioPath(p), ec)) gone = "not found: " + u8(p);
    }
    if (!gone.empty() && !allowDataBin) return err = gone, false;
    if (!gone.empty()) paths.clear();
    ::s2p::Source src;
    std::string how;
    if (!s2pview::prepareCorrelationSource(paths, results, ops, plane, src, how, err, cancel, progress, allowDataBin, s2pview::ResultView::Correlation))
        return err = gone.empty() ? err : gone + "; " + err, false;
    const int P = std::min(int(src.planes.size()), ::s2p::post::kCorrelationPlanes);
    if (plane >= P) return err = fmt("plane %d is not among the %d read (%s)", plane, P, src.resultBinary ? "the run's data.bin" : "the recording's"), false;
    std::vector<std::vector<float>> maps;
    int frames = 0;
    if (!::s2p::post::correlationMap(src, roi, plane, maps, frames, err, cancel, progress, ::s2p::post::kCorrelationPlanes, threads)) return false;
    const int H = src.H, W = src.W;
    const std::string tag = fmt(".%08x.new", unsigned(std::random_device{}()));
    fs::path part = out, infoPart = infoOut;
    part += fs::u8path(tag);
    if (!infoOut.empty()) infoPart += fs::u8path(tag);
    NpyWriter w;
    const auto fail = [&](const std::string& why) {
        w.close();
        std::error_code e;
        removeRunEntry(part, e);
        if (!infoPart.empty()) removeRunEntry(infoPart, e);
        err = why;
        return false;
    };
    if (!w.open(part, "<f4", {int64_t(maps.size()), H, W})) return fail("Cannot write: " + u8(part));
    if (!infoOut.empty()) {  // (two names of one file that is not there yet: a.npy and A.npy where case does not matter)
        std::error_code same;
        if (fs::equivalent(ioPath(part), ioPath(infoPart), same)) return fail("--info: the same file as the map's (" + u8(out) + ")");
    }
    for (const std::vector<float>& m : maps)
        if (!w.write(m.data(), m.size() * sizeof(float))) return fail("Cannot write: " + u8(part) + " (disk full?)");
    if (!w.close()) return fail("Cannot write: " + u8(part) + " (disk full?)");
    const char* source = src.resultBinary ? "data.bin" : "recording";
    // (why the recording was not read: the file that is gone, or what opening it said - prepareCorrelationSource's
    // "(recording not replayed: ...)")
    std::string why;
    if (src.resultBinary) {
        why = gone;
        const std::string mark = "(recording not replayed: ";
        const size_t at = how.find(mark);
        if (why.empty() && at != std::string::npos) why = how.substr(at + mark.size(), how.find(")\n", at) - at - mark.size());
        if (!gone.empty()) how = "(recording not read: " + gone + ")\n" + how;
    }
    if (!infoOut.empty()) {
        json names = json::array();
        for (size_t k = 0; k < maps.size(); ++k) names.push_back(src.planes[k].name);
        const json info = {{"frames", frames}, {"plane", plane}, {"H", H}, {"W", W}, {"planes", names}, {"source", source}, {"why", why}};
        std::ofstream f(ioPath(infoPart), std::ios::binary);
        f << info.dump(1, ' ', false, json::error_handler_t::replace) << "\n";
        f.close();
        if (!f) return fail("Cannot write: " + u8(infoPart));
    }
    std::string notPlaced;
    if (!placePair(part, out, infoPart, infoOut, tag, cancel, notPlaced)) return fail(notPlaced);
    report = fmt("correlation map: %zu planes of %d x %d from %d frames (a ROI of plane %d of the run in %s; from the %s)\n", maps.size(), H, W,
                 frames, plane, u8(results).c_str(), src.resultBinary ? "run's data.bin" : "recording") + how;
    return true;
}

bool clusterMapFile(const fs::path& traces, const fs::path& out, const std::string& method, int clusters, std::string& report,
                    std::string& err) {
    const bool line = method == "rastermap";
    if (!line && method != "kmeans") return err = "--method: kmeans or rastermap", false;
    std::vector<int64_t> shape;
    std::vector<float> v;
    if (!readNpyAs(traces, "<f4", shape, v)) return err = "not a float32 .npy: " + u8(traces), false;
    if (shape.size() != 2 || shape[0] > 1000000 || shape[1] > std::numeric_limits<int>::max()) return err = "the traces: rows x frames", false;
    const int R = int(shape[0]), T = int(shape[1]);
    int usable = 0;  // (the rows the clustering takes: one finite value or more)
    for (int r = 0; r < R; ++r) {
        const float* row = v.data() + size_t(r) * T;
        usable += std::any_of(row, row + T, [](float x) { return std::isfinite(x); });
    }
    if (clusters < 0) return err = "--clusters: 2 .. the number of rows", false;
    if (usable < 2) return err = fmt("Cluster map: %d of the %d rows have a finite value (2 or more are needed)", usable, R), false;
    const int K = clusters > 0 ? clusters : std::min(line ? cluster::kDefaultLineClusters : cluster::kDefaultClusters, usable);
    cluster::Result res;
    if (!(line ? cluster::rastermapStyle(v, R, T, K, res, err) : cluster::kmeans(v, R, T, K, res, err))) return false;
    // One file, written beside its place and put there in one step: an earlier file of that name is whole until then,
    // and a failure leaves it as it was.
    std::string safe;
    if (!checkRunFile(out, safe)) return err = safe, false;
    // (one command at a time for an OUT, from the first look at it on: commands given one OUT at a time do not find
    // it open in each other - reviews 2026-12-16)
    ExportLock lock;
    if (!lock.acquire(out, err)) return false;
    if (sameFile(out, traces)) return err = "the traces are in the output's place: " + u8(out), false;  // (they would be written over)
    std::error_code ec;
    if (!out.parent_path().empty()) fs::create_directories(ioPath(out.parent_path(), 48), ec);
    if (ec) return err = "Cannot write: " + u8(out), false;
    fs::path part = out;
    part += fs::u8path(fmt(".%08x.new", unsigned(std::random_device{}())));
    const auto fail = [&](const std::string& why) {
        std::error_code e;
        removeRunEntry(part, e);
        err = why;
        return false;
    };
    json positions = json::array();
    for (float x : res.position) positions.push_back(std::isfinite(x) ? json(double(x)) : json(nullptr));
    const json info = {{"method", method}, {"clusters", res.clusters}, {"dims", res.dims}, {"rows", R},
                       {"frames", T}, {"left_out", R - usable}, {"labels", res.label}, {"positions", positions}};
    {
        std::ofstream f(ioPath(part), std::ios::binary);
        f << info.dump() << "\n";
        f.close();
        if (!f) return fail("Cannot write: " + u8(part));
    }
    renameRunEntry(part, out, ec, true);
    if (ec) return fail("Cannot put in place: " + u8(out) + " (" + ec.message() + "; in use?)");
    report = fmt("cluster map (%s): %d rows of %d frames into %d clusters, %d principal components; %d rows left out (no finite value)\n",
                 line ? "Rastermap-style" : "k-means", R, T, res.clusters, res.dims, R - usable);
    return true;
}

bool deconvolveFiles(const fs::path& fFile, const fs::path& neuFile, const fs::path& outDir, const ExtractOptions& o,
                     std::string& report, std::string& err) {
    if (!(o.fs > 0) || !std::isfinite(o.fs)) return err = "--fs: the frame rate (Hz) is needed", false;
    if (!(o.tau > 0) || !std::isfinite(o.tau)) return err = "--tau: the indicator's decay time (s) is needed", false;
    if (!std::isfinite(o.neuropilCoefficient)) return err = "--neucoeff: not a number", false;
    if (!(o.winBaseline > 0) || !std::isfinite(o.winBaseline) || !(o.sigBaseline > 0) || !std::isfinite(o.sigBaseline))
        return err = "--win-baseline and --sig-baseline: more than 0", false;
    std::vector<int64_t> sf, sn;
    std::vector<float> F, Fneu;
    if (!readNpyAs(fFile, "<f4", sf, F)) return err = "not a float32 .npy: " + u8(fFile), false;
    if (!readNpyAs(neuFile, "<f4", sn, Fneu)) return err = "not a float32 .npy: " + u8(neuFile), false;
    if (sf.size() != 2 || sf != sn) return err = "F and Fneu: both ROIs x frames, of the same shape", false;
    const int n = int(sf[0]), T = int(sf[1]);
    if (T < 1) return err = "F: no frames", false;
    std::vector<RoiStat> stat(static_cast<size_t>(n));  // deconvolveTraces takes the ROIs' number from it (and puts snr, skew, std there)
    std::vector<float> spks = n > 0 ? deconvolveTraces(F, Fneu, T, o, stat) : std::vector<float>();
    std::string safe;
    if (!checkRunFile(outDir / L"spks.npy", safe)) return err = safe, false;
    std::error_code ec;
    fs::create_directories(ioPath(outDir, 48), ec);
    if (ec || !writeNpy(outDir / L"spks.npy", "<f4", {n, T}, spks)) return err = "Cannot write: " + u8(outDir / L"spks.npy"), false;
    report = fmt("%d traces of %d frames, fs %.3f, tau %.3f, neuropil coefficient %.3f, baseline maximin (%.1f s, %.1f)\n", n, T,
                 o.fs, o.tau, o.neuropilCoefficient, o.winBaseline, o.sigBaseline);
    return true;
}

}  // namespace neo2p
