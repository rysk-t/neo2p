// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The signal extraction's recording (s2p_view.h): opened as the view opens it, every path's every AD
// channel a plane, the frames motion-corrected as the view corrects them.
#include "finite_bits.h"
#include "s2p_view.h"
#include "per_thread.h"
#include "recording_cache.h"
#include "recording_process.h"
#include "run_artifacts.h"
#include "run_path.h"
#include "preprocess.h"
#include "preprocess_preview.h"
#include "result_recording.h"
#include "suite2p_project.h"

#include <windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include <nlohmann/json.hpp>


using namespace neo2p::core;
using namespace neo2p::core::vproc;
namespace fs = std::filesystem;

namespace s2pview {
bool MovieFrameReader::read(int t, int average, std::vector<float>& out, const std::atomic<bool>& cancel) {
    if (cancel || t < 0 || t >= source_.T || source_.W <= 0 || source_.H <= 0) return false;
    const size_t px = size_t(source_.W) * source_.H;
    out.resize(px);
    average = std::clamp(average, 1, maxAverage);
    if (average == 1) {
        frames_.clear();
        return source_.read(t, {plane_}, {out.data()}, {}, true);
    }
    // Do not blend the tail of a previous recording into the next one.
    int begin = 0;
    for (int n : source_.framesPerFile) {
        if (n <= 0 || n > t - begin) break;
        begin += n;
    }
    begin = std::max(begin, t - average + 1);
    if (frames_.size() != size_t(average)) {
        frames_.clear();
        sum_.assign(px, 0);
        count_.assign(px, 0);
        frames_.resize(size_t(average));
    }
    for (auto& slot : frames_) {
        if (slot.t < 0 || (slot.t >= begin && slot.t <= t)) continue;
        for (size_t i = 0; i < slot.pixels.size(); ++i) if (finiteBits(slot.pixels[i])) {
            sum_[i] -= slot.pixels[i];
            if (!--count_[i]) sum_[i] = 0;
        }
        slot.t = -1;
    }
    bool present = false;
    for (int k = begin; k <= t; ++k) {
        if (cancel) return false;
        auto& slot = frames_[size_t(k % average)];
        if (slot.t != k) {
            slot.pixels.resize(px);
            if ((source_.acquired && !source_.acquired(k,plane_)) ||
                !source_.read(k, {plane_}, {slot.pixels.data()}, {}, true)) slot.pixels.clear();
            for (size_t i = 0; i < slot.pixels.size(); ++i) if (finiteBits(slot.pixels[i])) {
                sum_[i] += slot.pixels[i];
                ++count_[i];
            }
            slot.t = k;
        }
        present |= !slot.pixels.empty();
    }
    if (!present) return false;
    for (size_t i = 0; i < px; ++i)
        out[i] = count_[i] ? float(sum_[i] / count_[i]) : std::numeric_limits<float>::quiet_NaN();
    return true;
}

bool resultInterpolation(const nlohmann::json& ops, motion::Interpolation& mode, std::string& err) {
    return neo2p::resultMotionInterpolation(ops,mode,err);
}

namespace {

std::string fmt(const char* f, ...) {
    char b[1024];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(b, sizeof(b), f, ap);
    va_end(ap);
    return b;
}

std::string u8(const fs::path& p) { return p.u8string(); }

bool openForS2p(const fs::path& path, Recording& r, Entry& e, std::string& err, int planesByFrame = 0) {
    std::vector<Entry> list;
    int pick = 0;
    if (!openRecording(path, list, pick, err)) return false;
    e = list[size_t(pick)];
    if (e.mosaic) return err = "Cannot use on mosaic/tiling recordings", false;
    if (!openEntry(r, e, err, planesByFrame)) return false;
    if (r.T < 2 || r.Z != 1) return err = "Only time-lapse recordings (Z = 1, >= 2 frames) are supported", false;
    return true;
}

double s2pRate(const Recording& r, const Entry& e, std::string& from) {
    const std::vector<double> t = frameTimes(r, r.firstFile().parent_path() / fs::u8path(e.name + "_Timestamp.csv"));
    if (t.size() == size_t(r.T) && r.T > 1 && t.back() > t.front()) return from = "the frame times", double(r.T - 1) / (t.back() - t.front());
    if (r.headerRate > 0) return from = r.headerRateFrom, r.headerRate;
    return from = "unknown", 0.0;
}

// The file that names a recording among the others of its folder (openRecording picks it): its Config, its first TIFF
// its ND2 or its DCIMG.
fs::path memberFile(const Entry& e) {
    if (!e.configs.empty()) return e.configs[0];
    if (!e.tiffs.empty()) return e.tiffs[0];
    return e.folder;
}

// A recording's name in a session: its folder's for a recording folder (the acquisition software's are named alike,
// "scan" and so on, in dated folders), else its own.
std::string sessionName(const Entry& e) {
    int configs = 0;
    for (const Entry& o : recordingsIn(e.folder, "")) configs += !o.configs.empty() && !o.mosaic;
    return !e.configs.empty() && configs == 1 ? e.folder.filename().u8string() : e.name;
}

// Folders a search for recordings does not go into: the view's caches and the extraction's outputs.
bool skipFolder(const std::string& n) {  // (results: neo2p..., suite2pf... before 2026-11-30, suite2p...)
    return n == "_cached" || n == "post" || n.rfind("suite2p", 0) == 0 || n.rfind("neo2p", 0) == 0 || n.rfind(".", 0) == 0;
}

// dir's recordings at `depth` folders down from where the search began (0: there): a recording folder (one with a
// Config_*.txt) counts as one item at its own depth, a file (TIFF, ND2, DCIMG) one deeper than its folder.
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

// A shortened name may collide with an unrelated result. When no matching
// old result was found, do not point Run at an occupied short directory.
static std::string freeShortOutputName(const fs::path& folder,const std::string& full){
    for(int attempt=0;attempt<100;++attempt){
        const auto key=attempt==0?full:full+std::string(36,'_')+std::to_string(attempt);
        const auto name=neo2p::boundedName(key,36);
        std::error_code ec;
        if(!fs::exists(neo2p::ioPath(folder/fs::u8path(name)),ec)&&!ec)return name;
    }
    throw std::runtime_error("Cannot choose an unused output folder; choose an explicit output folder");
}
static std::string shortSingleOutputName(const Recording& r,const fs::path& folder,const std::string& full){
    // Recognize an earlier shortened result from its actual recording rather
    // than trusting a 32-bit name digest. Also recognize collision variants.
    for(int attempt=0;attempt<100;++attempt){
        const auto key=attempt==0?full:full+std::string(36,'_')+std::to_string(attempt);
        const auto name=neo2p::boundedName(key,36);
        const auto root=neo2p::ioPath(folder/fs::u8path(name),48);
        std::error_code ec;
        if(!fs::exists(root,ec)&&!ec)return name;
        for(int k=0;k<64;++k){
            std::ifstream f(root/("plane"+std::to_string(k))/"ops.json");
            if(!f)continue;
            const auto j=nlohmann::json::parse(f,nullptr,false);
            if(j.is_object()&&j.contains("recording")&&j["recording"].is_string()&&
               fs::equivalent(neo2p::ioPath(fs::u8path(j["recording"].get<std::string>())),neo2p::ioPath(r.firstFile()),ec)&&!ec)
                return name;
        }
    }
    throw std::runtime_error("Cannot choose an unused output folder; choose an explicit output folder");
}

// What the window needs of an opened recording (as it is split).
static void infoOf(const Recording& r, const Entry& e, Info& info) {
    info = Info{};
    info.name = e.name, info.label = e.label, info.folder = r.firstFile().parent_path();
    const std::string order = pageOrderFolder(r);
    if (r.nd2 || r.dcimg || !order.empty() || r.framesPerCycle > 1)
        info.outName = "neo2p" + (r.nd2 || r.dcimg ? "_" + e.name : std::string()) + (order.empty() ? "" : "_" + order) + (r.framesPerCycle > 1 ? fmt("_planes_by_frame_%d", r.framesPerCycle) : "");
    if(info.outName.size()>36){
        std::error_code ec;
        if(!fs::is_directory(neo2p::ioPath(info.folder/fs::u8path(info.outName)),ec)){
            const auto prior="suite2pf"+info.outName.substr(5);
            if(fs::is_directory(neo2p::ioPath(info.folder/fs::u8path(prior)),ec))info.outName=prior;
            else info.outName=shortSingleOutputName(r,info.folder,info.outName);
        }
    }
    info.W = r.W, info.H = r.H, info.T = r.T, info.Z = r.Z;
    info.planesByFrame = std::max(1, r.framesPerCycle);
    info.splittable = r.tiff && r.Z == 1 && (r.planes == 1 || r.framesPerCycle > 1);
    info.fs = s2pRate(r, e, info.fsFrom);
    info.planes = neo2p::planeSpecs(r);
    info.umPerPxX = r.cfg.step[1] > 0 ? r.cfg.step[1] : 1, info.umPerPxY = r.cfg.step[2] > 0 ? r.cfg.step[2] : 1;
    info.scaleKnown = r.scaleKnown && r.cfg.step[1] > 0 && r.cfg.step[2] > 0;
    info.scaleGiven = info.scaleKnown && r.scaleGiven, info.objectiveResolution = r.objectiveResolution;
    info.timeGatedChannels = r.timeGatedChannels;
    info.pageOrders = {r.pageOrder};
    vproc::MotionTable m;
    std::string e2;
    const fs::path mf = motionCacheFile(r,e.name);
    info.motionFile = !mf.empty() && m.load(mf, e2) && neo2p::matchesMotionCache(m,r.T,r,neo2p::motionRecordingFingerprint(r),{},e2);
}

std::vector<char> channelPlanes(const Info& info, bool everyChannel) {
    std::vector<char> on(info.planes.size(), 1);
    if (everyChannel) return on;
    for (size_t k = 0; k < info.planes.size(); ++k) {  // the first channel and its own delayed copy (by name: "Ch0", "Ch0 delayed")
        const auto label = [](const std::string& n) { const size_t d = n.rfind(" \xC2\xB7 "); return d == std::string::npos ? n : n.substr(d + 4); };
        std::string first;
        for (const s2p::PlaneSpec& p : info.planes)
            if (p.channel == 0) first = label(p.name);
        const std::string l = label(info.planes[k].name);
        on[k] = info.planes[k].channel == 0 || l == first + " delayed";
    }
    return on;
}

bool setPlanesByFrame(const std::vector<fs::path>& paths, int n, std::string& err) {
    n = std::clamp(n, 1, 8);
    // Every one looked at before any is written (a review: one that cannot be split left those before it changed).
    std::vector<std::pair<fs::path, std::string>> files;  // each one's Planes by frame file, and its name
    for (const fs::path& p : paths) {
        Recording r;
        Entry e;
        if (!openForS2p(p, r, e, err)) return err = u8(p) + ": " + err, false;
        const int frames = r.T * std::max(1, r.framesPerCycle);
        if (!(r.tiff && r.Z == 1 && (r.planes == 1 || r.framesPerCycle > 1)) || frames < 2 * n)
            return err = e.name + fmt(": cannot apply Planes by frame %d (only single-plane time series with >= %d frames)", n, 2 * n), false;
        if (planesByFrameFile(r, e).empty()) return err = e.name + ": no location to save Planes by frame", false;
        files.push_back({p, e.name});
    }
    for (const auto& [p, name] : files) {
        Recording r;
        Entry e;
        if (!openForS2p(p, r, e, err)) return err = u8(p) + ": " + err, false;
        if (!savePlanesByFrame(r, e, n)) return err = "Cannot write: " + u8(planesByFrameFile(r, e)), false;
    }
    return true;
}

bool inspect(const fs::path& path, Info& info, std::string& err) {
    Recording r;
    Entry e;
    if (!openForS2p(path, r, e, err)) return false;
    try{infoOf(r,e,info);return true;}catch(const std::exception& ex){return err=ex.what(),false;}
}

namespace {

// A session's recording: opened, its frames from session frame t0 on.
struct Member {
    std::shared_ptr<Recording> r;
    Entry e;
    std::string name;  // sessionName
    int t0 = 0;
    std::string rateNote;  // its frame rate is not the first's (neo2p::Member::rateNote)
    double rates[2] = {0, 0};  // then the first's and its own, as compared
    std::string ratesFrom[2];  // where those come from, if not from the same place
};
// The member that session frame t is in.
size_t memberAt(const std::vector<Member>& m, int t) {
    size_t k = 0;
    while (k + 1 < m.size() && t >= m[k + 1].t0) ++k;
    return k;
}

// The motion correction and the Source over the members' frames joined in time (one member: the recording as before).
// The correction is measured over every member's frames against one reference, as suite2p registers a folder; loaded
// from loadFrom (none: empty) and kept in saveTo (one member: <name>_motion.json in _cached, as the view keeps it).
bool prepareMembers(const std::vector<Member>& members, const fs::path& loadFrom, const fs::path& saveTo, const Motion& mc, s2p::Source& src,
                    std::string& report, std::string& err, const std::atomic<bool>& cancel, s2p::Progress* progress, int xbin,
                    bool* motionFileError = nullptr) {
    if (motionFileError) *motionFileError = false;
    if (progress) progress->set("Opening the recording", 0);  // (said while it is read: slow from a file server)
    const std::shared_ptr<Recording> r = members[0].r;
    const Entry& e = members[0].e;
    const int T = members.back().t0 + members.back().r->T;
    const auto recordingId=neo2p::motionRecordingFingerprint(members);
    // The frames read with ReadFile, a reader lent each frame (2026-11-22: the motion, the bins and the traces
    // read every frame, from several threads: a 4.8 GB ND2 on a NAS, 120 -> 99 s in all with the bins in TEMP), the readers
    // kept with the recordings by whoever reads (the measuring below, then the Source).
    const auto readers = std::make_shared<PlaneReaders>();
    auto get = [members, readers](int t, int z, int s, Frame& f) {
        const Member& m = members[memberAt(members, t)];
        return readers->planeFrame(*m.r, t - m.t0, z, s, f);
    };
    std::shared_ptr<vproc::MotionTable> mt;
    const fs::path& mf = loadFrom;
    std::vector<int> need = mc.paths;  // the paths whose correction is needed
    if (need.empty())
        for (int s = 0; s < std::min(r->planes, kMaxPlanes); ++s) need.push_back(s);
    std::shared_ptr<const vproc::MotionTable> have;  // the file, when it is this recording's (this session's)
    std::string why;                           // why not (the file named)
    bool wrongScan=false;
    if (mc.mode != Motion::kNone) {
        std::shared_ptr<const vproc::MotionTable> m=mc.mode==Motion::kFile?mc.resolvedTable:nullptr;
        if(!m&&!mf.empty()){
            auto loaded=std::make_shared<vproc::MotionTable>();
            if(loaded->load(mf,why))m=std::move(loaded);
        }
        if (mf.empty()) why = "missing";
        else if (!m) why = why.empty() ? "cannot read: " + u8(mf) : why;
        else if (m->T != T || m->Z != r->Z) why = fmt("does not match this recording (%d frames, %d planes vs %d, %d): ", m->T, m->Z, T, r->Z) + u8(mf);
        else if (!m->scanFingerprint.empty()) {
            wrongScan=true;
            why = "scan-coordinate motion table cannot be used on raw frames: " + u8(mf);
            if (mc.mode == Motion::kMeasure || mc.mode == Motion::kAuto)
                report += why + "; measuring in raw coordinates instead\n";
        } else if ((mc.mode==Motion::kFile && !mc.file.empty()) || neo2p::matchesMotionCache(*m,T,*r,recordingId,{},why)) have = m;
        else report+="Motion cache ignored: "+why+"\n";
    }
    const bool requireSaved = mc.mode == Motion::kFile || mc.mode == Motion::kCache;
    if (requireSaved && !have) {
        if (motionFileError) *motionFileError = true;
        return err = "Motion file unusable: " + why, false;
    }
    std::vector<int> measure;  // the paths measured now
    if (mc.mode == Motion::kMeasure) {
        measure = need;
    } else if (mc.mode == Motion::kAuto || requireSaved) {
        const auto specs=neo2p::planeSpecs(*r);
        for (int s : need) {
            bool covered=have && have->plane(s);
            if (covered && mc.mode!=Motion::kFile) {
                for (int k=0;k<int(specs.size());++k) {
                    const auto& p=specs[size_t(k)];
                    if (p.path!=s || (!mc.selectedPlanes.empty() &&
                        std::find(mc.selectedPlanes.begin(),mc.selectedPlanes.end(),k)==mc.selectedPlanes.end())) continue;
                    if (!have->validateChannel(s,p.channel,r->W,r->H,why)) {covered=false;break;}
                }
            }
            if (!covered) measure.push_back(s);
        }
        if (requireSaved && !measure.empty()) {
            if (motionFileError) *motionFileError = true;
            if(mc.mode==Motion::kCache&&!why.empty())return err="Viewer cache unusable: "+why,false;
            return err = fmt("Path %d missing from motion file: ", measure[0]) + u8(mf), false;
        }
    }
    if (mc.mode != Motion::kNone) {
        mt = std::make_shared<vproc::MotionTable>();
        if (have) *mt = *have;
        mt->alongZ = false, mt->T = T, mt->Z = r->Z;
        if (!have) mt->opt.adZero = r->cfg.adZero;
        if (have && measure.size() < need.size())
            report += "motion correction: " + u8(mf.filename()) + fmt(" (%s%s)", have->opt.nonrigid ? "nonrigid" : "rigid",
                                                                       have->planes.size() > size_t(r->planes) ? ", lanes apart" : "") + "\n";
    }
    if (!measure.empty()) {  // measured as the view measures it (lanes apart), put in the file (its other paths kept)
        vproc::MotionOptions o = mt->opt;
        o.nonrigid = mc.nonrigid, o.adZero = r->cfg.adZero, o.passes = 1;
        o.setBlock(mc.block, mc.blockUm && r->scaleKnown, r->cfg.step[1], r->cfg.step[2]);
        if(mc.interpolation)o.interpolation=*mc.interpolation;
        mt->opt = o;
        const std::vector<std::vector<int>> lanes = motionLanes(*r);
        motion::ThreadPool pool(0);
        const int64_t total = int64_t(measure.size()) * T * r->Z;
        if (progress) progress->set("Motion correction", total <= std::numeric_limits<int>::max() ? int(total) : 0, 0, report.size());
        std::atomic<int> done{0};
        std::vector<int> measured;  // (those not measured said above, not in the line below)
        for (int s : measure) {
            if (cancel) break;
            std::vector<vproc::PlaneMotion> pm;
            std::string e2;
            auto frameOf = [&get, s](int t, int z, Frame& f) { return get(t, z, s, f); };
            std::atomic<int>& counter = progress ? progress->done : done;
            if (!vproc::measureLanes(s, T, r->Z, false, o, lanes, frameOf, pool, pm, cancel, counter, e2)) {
                if (!cancel) report += fmt("path %d: motion not measured (%s): its frames used as recorded\n", s, e2.c_str());  // (a skip said)
                continue;
            }
            mt->planes.erase(std::remove_if(mt->planes.begin(), mt->planes.end(), [s](const vproc::PlaneMotion& p) { return p.plane == s; }), mt->planes.end());
            for (vproc::PlaneMotion& p : pm) mt->planes.push_back(std::move(p));
            measured.push_back(s);
        }
        if (cancel) return err = "Canceled", false;
        if(wrongScan)for(int s:need){
            // Never report success with unregistered frames just because a
            // replacement raw table could not be measured.
            const int nlanes=std::max(1,int(lanes.size()));
            for(int l=0;l<nlanes;++l){
                bool usable=false;
                for(const auto& p:mt->planes)if(p.plane==s&&(nlanes==1||p.lane==l))
                    usable|=std::any_of(p.frames.begin(),p.frames.end(),[](const auto& sh){return sh.ok;});
                if(!usable)return err=fmt("Scan-coordinate table was refused and raw motion could not be measured for path %d lane %d; choose Registration=None explicitly or measure again",s,l),false;
            }
        }
        std::string e2;
        const bool saved = neo2p::ensureCacheDirectory(saveTo.parent_path(),e2)&&mt->save(saveTo,e2,true,recordingId);
        std::string which;
        for (int s : measured) which += fmt("%s%d", which.empty() ? "" : ",", s);
        if (which.empty()) which = "none";
        report += fmt("motion correction measured for path %s (%s%s, block %s px%s), %s\n", which.c_str(), mc.nonrigid ? "nonrigid" : "rigid",
                      lanes.size() > 1 ? ", lanes apart" : "", o.blockPx().c_str(), members.size() > 1 ? ", one reference for every recording" : "",
                      saved ? ("kept in " + u8(saveTo)).c_str() : ("not kept: " + e2).c_str());
    }
    if (!mt) report += "motion correction: none (skipped: Registration None, the frames used as recorded)\n";  // 
    const std::string used = !mt ? "" : !measure.empty() ? u8(saveTo) : u8(mf);  // the file the frames are corrected by
    src = s2p::Source{};
    src.recording = u8(r->firstFile());
    src.recordingFingerprint=recordingId;
    src.recordingIndex=nlohmann::json::array();
    for(const auto& m:members){
        nlohmann::json paths=nlohmann::json::array();for(const auto& f:m.r->dataFiles())paths.push_back(fs::absolute(f).u8string());
        src.recordingIndex.push_back({{"name",m.name},{"path",fs::absolute(memberFile(m.e)).u8string()},{"frames",m.r->T},{"data_files",paths},
                                     {"identity",neo2p::preprocess::recordingIdentity(*m.r)}});
    }
    src.motionFile = used;
    if (mt) {
        if (mc.interpolation&&mt->opt.interpolation!=*mc.interpolation){report+="motion interpolation explicitly overridden: "+std::string(interpolationName(mt->opt.interpolation))+" -> "+interpolationName(*mc.interpolation)+"\n";mt->opt.interpolation=*mc.interpolation;}
        src.interpolation = mt->opt.interpolation;
    }
    src.motionTable=mt;
    if (mt)  // (not through a ?: with an empty vector: that copies the table)
        for (const vproc::PlaneMotion& p : mt->planes)
            if (std::find(src.motionPaths.begin(), src.motionPaths.end(), p.plane) == src.motionPaths.end()) src.motionPaths.push_back(p.plane);
    const bool decimate = xbin < 0;  // -n: every n-th column taken (thinned), not averaged (for comparing with the earlier settings' data)
    xbin = std::clamp(std::abs(xbin), 1, 4);
    src.W = r->W / xbin, src.H = r->H, src.T = T, src.xbin = xbin;
    src.decimateX = decimate;
    src.umPerPxX = (r->cfg.step[1] > 0 ? r->cfg.step[1] : 1) * xbin, src.umPerPxY = r->cfg.step[2] > 0 ? r->cfg.step[2] : 1;
    src.fs = s2pRate(*r, e, src.fsFrom);
    src.planes = neo2p::planeSpecs(*r);
    for (const Member& m : members) {
        src.files.push_back(u8(memberFile(m.e)));
        src.framesPerFile.push_back(m.r->T);
    }
    const std::vector<std::vector<int>> lanes = motionLanes(*r);
    if (mt) neo2p::planeCrops(src.planes, *mt, lanes, r->W, r->H, xbin);  // the detection's crop
    const std::vector<s2p::PlaneSpec> planes = src.planes;
    src.acquired=[members,planes](int t,int k){
        if(t<0||t>=members.back().t0+members.back().r->T||k<0||size_t(k)>=planes.size())return false;
        const auto& m=members[memberAt(members,t)];const auto& p=planes[size_t(k)];
        return m.r->laneAcquired(t-m.t0,0,p.path,p.channel);
    };
    const int W = r->W, H = r->H, Wo = src.W;
    src.frameEx = [members, readers, mt, planes, W, H, Wo, xbin, decimate](int t, const std::vector<int>& which, const std::vector<float*>& bufs,
               const std::vector<std::vector<uint64_t>*>& invalid, bool maskInvalidToNaN) {
        const Member& m = members[memberAt(members, t)];
        const float zero = float(m.r->cfg.adZero);  // each recording's own
        NEO2P_THREAD_LOCAL(motion::ThreadPool, one, 1);
        NEO2P_THREAD_LOCAL(std::vector<int>, paths);
        NEO2P_THREAD_LOCAL(Frame, f);
        NEO2P_THREAD_LOCAL(Frame, g);
        paths.clear();
        for (int k : which)
            if (std::find(paths.begin(), paths.end(), planes[size_t(k)].path) == paths.end()) paths.push_back(planes[size_t(k)].path);
        const bool useReaders = m.r->canReadPlanes();
        for (int s : paths) {
            const bool got = useReaders ? readers->planeFrame(*m.r, t - m.t0, 0, s, f)
                                        : vproc::planeFrame(*m.r, t - m.t0, 0, s, nullptr, f, nullptr);
            if (!got) return false;
            uint64_t mask = 0;
            for (int k : which) {
                const s2p::PlaneSpec& p = planes[size_t(k)];
                if (p.path == s) {
                    if (p.channel >= 64) { mask = ~uint64_t(0); break; }
                    mask |= uint64_t(1) << p.channel;
                }
            }
            const Frame& use = mt && mt->applyMask(s, t, 0, f, g, mask, one) ? g : f;
            for (size_t j = 0; j < which.size(); ++j) {
                const s2p::PlaneSpec& p = planes[size_t(which[j])];
                if (p.path != s) continue;
                if (p.channel >= use.channels) return false;
                neo2p::extractChannelToFloat(use.channel(p.channel), bufs[j], W, H, Wo, xbin, decimate, zero,
                                      use.invalidPlane(p.channel), use.invalidRowWords(), nullptr, maskInvalidToNaN,
                                      invalid.empty() ? nullptr : invalid[j]);
            }
        }
        return true;
    };
    src.frame = [read = src.frameEx](int t, const auto& which, const auto& bufs) { return read(t, which, bufs, {}, false); };
    return true;
}

// The recordings opened are kept (ticking one recording of 20 opened them all again on the window's
// thread, and so did every Run and Preview): one file's (an ND2, a DCIMG, a TIFF) as opened with its own Planes by frame choice
// (split 0) and as split for a session (split n), for as long as the file and its Planes by frame file are what they
// were (size, time). Only an ND2 or a DCIMG (one file, written once when the acquisition ends; a review: a .dat recording
// is a Config and its .dat files, a TIFF series several files, and one file's size and time do not say that the rest
// are what they were) and only one read where it is in the file (an ND2 of several channels has a temporary
// file as large as the recording); the others are opened each time, as before. The recordings are only read after
// this (Member::r), by whichever threads have them. keepOnlyMembers lets go those of other sessions.
struct Kept {
    std::shared_ptr<Recording> r;
    Entry e;
    std::string name;
    uintmax_t size = 0;
    fs::file_time_type time{}, choiceTime{};
    fs::path choice;  // its Planes by frame file
    bool choiceThere = false;
};
std::mutex g_keptLock;
std::map<std::pair<std::wstring, int>, Kept> g_kept;

// path as opened (split 0: with its own choice; n > 1: without one of its own, split into n), from those kept or opened now.
// given: the recording opened with `split` (>= 1) whatever its own choice says (a result's run, replayed).
bool memberOf(const fs::path& path, int split, Member& m, std::string& err, bool given = false) {
    std::error_code ec;
    const bool file = fs::is_regular_file(path, ec) && isCameraFile(path);
    const uintmax_t size = file ? fs::file_size(path, ec) : 0;
    const fs::file_time_type time = file ? fs::last_write_time(path, ec) : fs::file_time_type{};
    const std::pair<std::wstring, int> key{path.wstring(), given ? -split : split};
    if (file) {
        std::lock_guard<std::mutex> g(g_keptLock);
        const auto it = g_kept.find(key);
        if (it != g_kept.end()) {
            const Kept& k = it->second;
            std::error_code e2;
            const bool there = fs::exists(k.choice, e2);
            if (k.size == size && k.time == time && there == k.choiceThere && (!there || fs::last_write_time(k.choice, e2) == k.choiceTime)) {
                m.r = k.r, m.e = k.e, m.name = k.name;
                return true;
            }
            g_kept.erase(it);
        }
    }
    m.r = std::make_shared<Recording>();
    if (!openForS2p(path, *m.r, m.e, err, given ? split : 0)) return false;
    m.name = sessionName(m.e);
    if (split > 1 && !given) {
        if (m.r->framesPerCycle > 1) return err = m.name + ": Planes by frame changed mid-way", false;  // (chosen since it was looked at)
        std::string e2;
        if (!m.r->splitFrames(split, e2)) return err = m.name + ": " + e2, false;
    }
    if (file && !m.r->hasTemporaryFile()) {
        Kept k;
        k.r = m.r, k.e = m.e, k.name = m.name, k.size = size, k.time = time;
        k.choice = planesByFrameFile(*m.r, m.e);
        k.choiceThere = fs::exists(k.choice, ec);
        if (k.choiceThere) k.choiceTime = fs::last_write_time(k.choice, ec);
        std::lock_guard<std::mutex> g(g_keptLock);
        if (g_kept.size() > 128) g_kept.clear();  // (those in use live on with their users)
        g_kept[key] = std::move(k);
    }
    return true;
}

void keepOnlyKept(const std::vector<fs::path>& paths) {
    std::set<std::wstring> keep;
    for (const fs::path& p : paths) keep.insert(p.wstring());
    std::lock_guard<std::mutex> g(g_keptLock);
    for (auto it = g_kept.begin(); it != g_kept.end();) it = keep.count(it->first.first) ? std::next(it) : g_kept.erase(it);
}

// The members opened, each checked against the first (a session joins only what can be one movie). Another frame rate is
// not refused here: rateNote says it, and Run needs fs given by hand (inspectSession), as --run needs --fs.
// runSplit >= 1: the Planes by frame of the run whose result is replayed (1: not split), for every recording whatever
// its own choice says now; 0: each recording's own choice.
bool openMembers(const std::vector<fs::path>& paths, std::vector<Member>& out, std::string& err, int runSplit = 0) {
    out.clear();
    if (paths.empty()) return err = "No recordings", false;
    std::vector<Member> opened;
    int split = 1;  // the first Planes by frame choice among them
    for (const fs::path& p : paths) {
        Member m;
        if (!memberOf(p, std::max(0, runSplit), m, err, runSplit >= 1)) return err = (paths.size() > 1 ? u8(p) + ": " : std::string()) + err, false;
        if (split <= 1) split = m.r->framesPerCycle;
        opened.push_back(std::move(m));
    }
    int t0 = 0;
    for (size_t i = 0; i < opened.size(); ++i) {
        Member& m = opened[i];
        // Planes by frame is chosen per recording in the window (kept in its _cached): a recording without a choice of
        // its own is split as the first of the session that has one (a folder of ND2 files of one
        // experiment, the choice made for some only, could not be joined). Nothing is written for it. (Its own
        // Recording: the one kept without the split is others' too.)
        // A recording whose choice is written down as 1 (chosen and taken back in the window) has chosen: it is not
        // split for the others; the check below says the two differ.
        std::error_code ec2;
        const bool chose = runSplit >= 1 || m.r->framesPerCycle > 1 || fs::exists(planesByFrameFile(*m.r, m.e), ec2);
        if (split > 1 && !chose && !memberOf(paths[i], split, m, err)) return false;
        m.t0 = t0;
        t0 += m.r->T;
        if (!out.empty()) {
            const Recording& a = *out[0].r;
            const Recording& b = *m.r;
            const std::string who = m.name + " (compared with " + out[0].name + ")";
            if (a.framesPerCycle != b.framesPerCycle)
                return err = who + fmt(": Planes by frame differs (%d vs %d; open recording in neo2p-view to match)", b.framesPerCycle, a.framesPerCycle), false;
            if (a.W != b.W || a.H != b.H) return err = who + fmt(": size differs (%d x %d vs %d x %d)", b.W, b.H, a.W, a.H), false;
            std::vector<std::string> na, nb;
            for (const s2p::PlaneSpec& s : neo2p::planeSpecs(a)) na.push_back(s.name);
            for (const s2p::PlaneSpec& s : neo2p::planeSpecs(b)) nb.push_back(s.name);
            if (na != nb) return err = who + ": path or channel differs", false;
            if (motionLanes(a) != motionLanes(b)) return err = who + ": time-multiplex grouping differs", false;
            std::string fa, fb;
            double ra = s2pRate(a, out[0].e, fa), rb = s2pRate(b, m.e, fb);
            if (!neo2p::sameFrameRate(a, ra, fa, b, rb, fb)) {
                m.rates[0] = ra, m.rates[1] = rb;
                if (fa != fb) m.ratesFrom[0] = fa, m.ratesFrom[1] = fb;
                m.rateNote = who + (fa == fb ? fmt(": frame rate differs (%.3f vs %.3f frames/s)", rb, ra)
                                             : fmt(": frame rate differs, not from the same place (%.3f frames/s from %s vs %.3f from %s)", rb, fb.c_str(), ra, fa.c_str()));
            }
        }
        out.push_back(std::move(m));
    }
    return true;
}

// A session's name: its first recording, how many more, and a digest of every recording's file and frames in order
// (a review: another session with the same ends, count and length must not share its correction or
// its output). FNV-1a, 64 bits; 8 hex digits shown. Short (<first>-<last> made the results' paths long); the
// recordings themselves are in the result's ops.json (filelist).
std::string sessionStem(const std::vector<Member>& m) {
    uint64_t h = 1469598103934665603ull;
    auto add = [&h](const std::string& s) {
        for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
        h = (h ^ 0xff) * 1099511628211ull;  // a separator
    };
    for (const Member& x : m) {
        std::error_code ec;
        const fs::path f = fs::weakly_canonical(memberFile(x.e), ec);
        std::string p = u8(ec ? memberFile(x.e) : f);
#ifdef _WIN32
        for (char& c : p) c = char(std::tolower((unsigned char)c));  // Windows paths: case does not matter
#endif  // (elsewhere B and b may be two recordings, which the short name no longer tells apart)
        add(p), add(std::to_string(x.r->T));
    }
    return m.front().name + fmt("+%zu_%08x", m.size() - 1, unsigned(h ^ (h >> 32)));
}

// The same recording file: one file on disk (any case, any spelling).
bool sameRecording(const fs::path& a, const fs::path& b) {
    std::error_code ec;
    return fs::equivalent(a, b, ec);
}

// dir's session results: its neo2p_..._<8 hex digits> folders (suite2pf_..., the name before) whose ops.json lists the recordings
// joined (the earlier names, <first>-<last>_<n>_<digest>, too), with those recordings, the newest first.
std::vector<std::pair<fs::path, std::vector<fs::path>>> sessionResultsIn(const fs::path& dir) {
    std::vector<std::tuple<fs::file_time_type, fs::path, std::vector<fs::path>>> found;
    std::error_code ec;
    for (const auto& d : fs::directory_iterator(dir, ec)) {
        const std::string n = d.path().filename().u8string();
        // neo2p_...; suite2pf_... the name before 2026-11-30
        const size_t pre = n.rfind("neo2p_", 0) == 0 ? 6 : n.rfind("suite2pf_", 0) == 0 ? 9 : 0;
        if (!d.is_directory(ec) || pre == 0 || n.size() < pre + 10 || n[n.size() - 9] != '_' ||
            !std::all_of(n.end() - 8, n.end(), [](char c) { return std::isxdigit((unsigned char)c) != 0; }))
            continue;
        std::vector<fs::path> files = sessionFiles(d.path());
        if (files.empty()) continue;
        fs::file_time_type t{};
        for (int k = 0; k < 64; ++k) {
            const fs::path ops = d.path() / fs::u8path("plane" + std::to_string(k)) / "ops.json";
            if (fs::exists(neo2p::ioPath(ops), ec)) t = std::max(t, fs::last_write_time(neo2p::ioPath(ops), ec));
        }
        found.emplace_back(t, d.path(), std::move(files));
    }
    std::sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });
    std::vector<std::pair<fs::path, std::vector<fs::path>>> out;
    for (auto& f : found) out.emplace_back(std::move(std::get<1>(f)), std::move(std::get<2>(f)));
    return out;
}

}  // namespace

bool prepare(const fs::path& path, const Motion& mc, s2p::Source& src, std::string& report, std::string& err, const std::atomic<bool>& cancel,
             s2p::Progress* progress, int xbin, bool* motionFileError, int runSplit) {
    if (motionFileError) *motionFileError = false;
    if (progress) progress->set("Opening the recording", 0);  // (said while it is read: slow from a file server)
    std::vector<Member> members;
    if (!openMembers({path}, members, err, runSplit)) return false;
    const Member& m = members[0];
    const fs::path from = mc.mode == Motion::kFile && !mc.file.empty() ? mc.file : motionCacheFile(*m.r,m.e.name);
    return prepareMembers(members, from, motionCacheFile(*m.r,m.e.name,{},true), mc, src, report, err, cancel, progress, xbin,
                          motionFileError);
}

bool prepareSession(const std::vector<fs::path>& paths, const Motion& mc, s2p::Source& src, std::string& report, std::string& err,
                    const std::atomic<bool>& cancel, s2p::Progress* progress, int xbin, bool* motionFileError, int runSplit) {
    if (motionFileError) *motionFileError = false;
    if (progress) progress->set("Opening the recording", 0);  // (said while it is read: slow from a file server)
    // A failure on the way (memory for the frames, which the motion pass's workers now pass on: review 2026-11-26) as
    // this job's error, not the end of the viewer.
    try {
        if (paths.size() == 1) return prepare(paths[0], mc, src, report, err, cancel, progress, xbin, motionFileError, runSplit);
        std::vector<Member> members;
        if (!openMembers(paths, members, err, runSplit)) return false;
        // The session's correction in the first recording's _cached (each recording's own _motion.json is not touched)
        const auto stem=sessionStem(members)+"_session";
        const fs::path file = motionCacheFile(*members[0].r,stem);
        report += fmt("session: %zu recordings, %d frames (", members.size(), members.back().t0 + members.back().r->T);
        for (size_t k = 0; k < members.size(); ++k) report += fmt("%s%s %d", k ? ", " : "", members[k].name.c_str(), members[k].r->T);
        report += ")\n";
        for (const Member& m : members)
            if (!m.rateNote.empty()) report += "warning: " + m.rateNote + "\n";
        std::error_code ec;
        const fs::path from = mc.mode == Motion::kFile && !mc.file.empty() ? mc.file : fs::exists(neo2p::ioPath(file), ec) ? file : fs::path();
        return prepareMembers(members, from, motionCacheFile(*members[0].r,stem,{},true), mc, src, report, err, cancel, progress, xbin, motionFileError);
    } catch (const std::exception& e) {
        err = std::string("Preparing the recording failed: ") + e.what();
        return false;
    }
}

static bool replayResultSource(const std::vector<fs::path>& paths,const fs::path& results,
    const nlohmann::json& ops,int seedPlane,s2p::Source& src,std::string& report,std::string& err,
    const std::atomic<bool>& cancel,s2p::Progress* progress,bool& unavailable);
bool prepareCorrelationSource(const std::vector<fs::path>& paths,const fs::path& results,
    const nlohmann::json& ops,int seedPlane,s2p::Source& src,std::string& report,std::string& err,
    const std::atomic<bool>& cancel,s2p::Progress* progress,bool preferBinary,ResultView view) {
    namespace prep=neo2p::preprocess;
    using json=nlohmann::json;
    try {
        src={};err.clear();
        const int W=ops.at("Lx"),H=ops.at("Ly"),T=ops.at("nframes"),xb=ops.value("xbin",1);
        if(W<=0||H<=0||T<=0||seedPlane<0)return err="Invalid result dimensions or plane",false;
        const auto unfiltered=[](const json& j){
            const auto f=j.value("preprocessing",json::object()).value("filters",json::object());
            if(f.contains("saved_movie"))return f.at("saved_movie")=="registered";
            const auto scope=f.value("scope",std::string());
            const auto set=[&](const char* k){return f.contains(k)&&f.at(k)!="none"&&f.at(k)!="";};
            const bool active=set("xy")||set("time")||set("llr")||f.value("deepcad",json::object()).value("enabled",false);
            return !active||(scope!="signal"&&scope!="both"&&scope!="extract");
        };
        // A restore replaces ops but leaves data.bin behind. History entries can subsequently be deleted.
        // Verify the identity published with each binary, independently of the history list.
        const auto binary=[&](std::string& why)->bool{
            if(!preferBinary||!unfiltered(ops))return why="no unfiltered data.bin",false;
            const auto id=ops.value("run_id",std::string());
            const bool selected = view == ResultView::Movie;
            if (seedPlane >= kMaxPlanes*kMaxChannels) return why="invalid movie plane",false;
            // A paused Movie must not hold a Windows file handle that blocks a re-run.
            std::vector<fs::path> bins(selected ? size_t(seedPlane) : 0);
            for(int k=selected?seedPlane:0;k<(selected?seedPlane+1:kMaxPlanes*kMaxChannels);++k){
                const auto dir=results/("plane"+std::to_string(k)),b=dir/"data.bin";
                std::error_code ec;if(!fs::exists(neo2p::ioPath(b),ec))break;
                std::ifstream in(neo2p::ioPath(dir/"ops.json"));json other;
                if(!in||!(in>>other)||other.value("Lx",0)!=W||other.value("Ly",0)!=H||other.value("nframes",0)!=T||!unfiltered(other)||
                    other.value("run_id",std::string())!=id||fs::file_size(neo2p::ioPath(b),ec)!=uintmax_t(W)*H*T*2||ec||
                    !neo2p::matchesRunMovie(b,id,k))return why="cannot verify data.bin for this Run and plane",false;
                std::ifstream movie(neo2p::ioPath(b),std::ios::binary);
                if(!movie)return why="data.bin could not be opened",false;
                bins.push_back(b);
            }
            if(seedPlane>=int(bins.size()))return why=selected?"no data.bin for the selected plane":"no data.bin of this Run for every plane from plane0",false;
            src={};
            src.W=W;src.H=H;src.T=T;src.fs=ops.value("fs",0.);src.planes.resize(bins.size());src.resultBinary=true;
            if(ops.contains("frames_per_file")&&ops.at("frames_per_file").is_array()){
                int remaining=T;
                for(const auto& n:ops.at("frames_per_file")){
                    if(!n.is_number_integer()||n<=0||n>remaining){remaining=-1;break;}
                    src.framesPerFile.push_back(n.get<int>());remaining-=n.get<int>();
                }
                if(remaining!=0)src.framesPerFile.clear();
            }
            for(size_t k=0;k<bins.size();++k)src.planes[k].name="plane"+std::to_string(k);
            src.frame=[bins=std::move(bins),id,W,H,T](int t,const std::vector<int>& which,const std::vector<float*>& out){
                if(t<0||t>=T||which.size()!=out.size())return false;
                const size_t px=size_t(W)*H;std::vector<int16_t> raw(px);
                for(size_t i=0;i<which.size();++i){
                    const int k=which[i];
                    if(k<0||size_t(k)>=bins.size()||bins[size_t(k)].empty())return false;
                    const auto& b=bins[size_t(k)];
                    // Check around the open, then read from this handle only. Even an identically sized
                    // replacement with a different Run ID must never supply pixels for the old result.
                    if(!neo2p::matchesRunMovie(b,id,k))return false;
                    std::ifstream f(neo2p::ioPath(b),std::ios::binary);
                    if(!f||!neo2p::matchesRunMovie(b,id,k))return false;
                    f.seekg(std::streamoff(t)*std::streamoff(px)*2);
                    if(!f.read(reinterpret_cast<char*>(raw.data()),std::streamsize(px)*2))return false;
                    for(size_t j=0;j<px;++j)out[i][j]=float(raw[j]);
                }return true;
            };
            report+="Correlation source: result data.bin (unfiltered; pixels not observed read as 0)\n";return true;
        };
        // data.bin only when the recording cannot be opened at all; any mismatch (another recording, fingerprint,
        // geometry, artifacts) stops here.
        std::string replayErr;bool unavailable=false;
        if(replayResultSource(paths,results,ops,seedPlane,src,report,replayErr,cancel,progress,unavailable)){
            const double savedRate=ops.value("fs",0.);
            if(savedRate>0)src.fs=savedRate;
            return true;
        }
        if(cancel||!unavailable)return err=replayErr,false;
        std::string why;
        if(binary(why)){report+="(recording not replayed: "+replayErr+")\n";return true;}
        return err=replayErr+(preferBinary?" (data.bin: "+why+")":std::string()),false;
    }catch(const std::exception& e){return err=std::string("Preparing result movie: ")+e.what(),false;}
}

bool prepareResultSource(const std::vector<fs::path>& paths,const fs::path& results,
    const nlohmann::json& ops,int seedPlane,s2p::Source& src,std::string& report,std::string& err,
    const std::atomic<bool>& cancel,s2p::Progress* progress) {
    bool unavailable=false;
    if(!replayResultSource(paths,results,ops,seedPlane,src,report,err,cancel,progress,unavailable))return false;
    src.replayedRun=ops.value("run_id",std::string());
    if(src.replayedRun.empty())return src={},err="The result has no run_id: Run again to add ROIs",false;
    return true;
}

// The result's recording, replayed with the Run's scan -> motion -> xbin -> alignment (no filters).
static bool replayResultSource(const std::vector<fs::path>& paths,const fs::path& results,
    const nlohmann::json& ops,int seedPlane,s2p::Source& src,std::string& report,std::string& err,
    const std::atomic<bool>& cancel,s2p::Progress* progress,bool& unavailable) {
    namespace prep=neo2p::preprocess;
    using json=nlohmann::json;
    unavailable=false;
    try {
        src={};err.clear();
        const int W=ops.at("Lx"),H=ops.at("Ly"),T=ops.at("nframes"),xb=ops.value("xbin",1);
        if(progress)progress->set("Opening the result's recordings",0);
        if(paths.empty())return unavailable=true,err="No recording to replay",false;
        auto members=std::make_shared<std::vector<neo2p::Member>>();
        // openMembers uses the same joined-recording layout as prepareSession;
        // it does not publish caches or measure new motion.
        // (split as the run was: --planes-by-frame of the command line leaves no choice beside the recording, and a
        // choice there can be changed after the run)
        const int runSplit=neo2p::resultPlanesByFrame(results,ops);
        std::vector<Member> opened;if(!openMembers(paths,opened,err,runSplit))return unavailable=true,false;
        for(const auto& m:opened)members->push_back({m.r,m.e,m.name,memberFile(m.e),m.t0});
        if(!neo2p::resultRecordingMatches(*members,results,ops,err))return false;
        const auto& r=*members->front().r;const auto specs=neo2p::planeSpecs(r);
        if(xb==0||std::abs(xb)>4||r.W/std::abs(xb)!=W||r.H!=H||members->back().t0+members->back().r->T!=T||size_t(seedPlane)>=specs.size())
            return err="Recording geometry or frame count differs from result",false;
        const auto& seed=specs[size_t(seedPlane)];std::vector<int> counts;for(const auto& m:*members)counts.push_back(m.r->T);
        if((ops.contains("path")&&ops.at("path")!=seed.path)||(ops.contains("channel")&&ops.at("channel")!=seed.channel)||
            (ops.contains("delayed")&&ops.at("delayed")!=seed.delayed)||(ops.contains("frames_per_file")&&ops.at("frames_per_file")!=counts))
            return err="Recording plane layout or session frame counts differ from result",false;
        const auto p=ops.value("preprocessing",json::object());
        const auto expected=p.value("scan_fingerprint",std::string());
        fs::path scanFile,motionFile,alignFile;
        for(auto item:{std::pair<const char*,fs::path*>{"scan_calibration_file",&scanFile},{"motion_file",&motionFile},{"alignment_file",&alignFile}})
            if(!neo2p::resolveResultArtifact(ops,results,item.first,*item.second))return err="Invalid result artifact reference: "+std::string(item.first),false;
        if(alignFile.empty()&&(!p.value("align_file",std::string()).empty()||!p.value("align_reference",std::string()).empty()))
            return err="Result has alignment settings but no saved alignment artifact",false;
        motion::Interpolation interpolation;if(!resultInterpolation(ops,interpolation,err))return false;
        if(expected.empty()&&p.value("scan",std::string("none"))=="none"&&alignFile.empty()){
            // Opening a result must not measure motion or update the recording's cache.
            if(!ops.contains("motion_file") && motionFile.empty())
                return err="This older result has no saved motion information. Run extraction again to replay it.",false;
            Motion mc{motionFile.empty()?Motion::kNone:Motion::kFile,true,128,{seed.path},motionFile,false,interpolation};
            if(!prepareSession(paths,mc,src,report,err,cancel,progress,xb,nullptr,runSplit))return false;
            report+="Correlation source: legacy corrected movie (no filters)\n";return true;
        }
        if(xb<1)return err="Scan/alignment result requires positive xbin",false;
        prep::Options options;options.scanFrames=p.value("scan_frames_per_member",400);
        options.scanKernel=p.value("scan_kernel",std::string("short"))=="long"?neo2p::scan::PhaseKernel::Long:neo2p::scan::PhaseKernel::Short;
        options.scanEvidence=p.value("scan_direction",json());
        if(options.scanEvidence.is_array())for(const auto& evidence:options.scanEvidence)
            options.memberScanEnabled.push_back(evidence.value("correction_enabled",true));
        if(!expected.empty()||p.value("scan",std::string("none"))!="none"){
            if(scanFile.empty())return err="Scan-corrected result has no saved scan calibration",false;
            std::ifstream in(neo2p::ioPath(scanFile));json calibration;if(!in||!(in>>calibration))return err="Cannot read result scan calibration",false;
            options.scan=prep::ScanMode::File;options.scanFile=scanFile;
            // Frozen, resolved per-member geometry from Run. Chain validates
            // recording identity, dwell geometry and calibration coefficients.
            for(const auto& m:calibration.at("members")){
                neo2p::scan::GeometryOverride g;
                const auto manual=m.at("metadata").value("manual_scan_geometry",json::object());
                if(!manual.empty()){
                    g.bidirectional=manual.value("bidirectional",false);g.explicitUnidirectional=!g.bidirectional;
                    g.forwardParity=manual.value("forward_parity",-1);g.fillTime=manual.value("fill_time",-1.);
                }
                options.memberScan.push_back(g);
                // As the Run read it: metadata's first_scan_ordinal, null meaning -1 (not geometry's max(0, -1)).
                const auto& meta=m.at("metadata");
                const int ordinal=meta.contains("first_scan_ordinal")&&meta.at("first_scan_ordinal").is_number_integer()?
                    meta.at("first_scan_ordinal").get<int>():meta.contains("first_scan_ordinal")?-1:m.at("geometry").value("first_ordinal",0);
                if(options.firstOrdinal>=0&&options.firstOrdinal!=ordinal)return err="Result scan ordinals differ between members",false;
                options.firstOrdinal=ordinal;
            }
        }
        auto chain=std::make_shared<prep::Chain>(*members,xb);
        if(!chain->calibrate(options,{},report,err,cancel))return false;
        if(chain->id()!=expected)return err="Result scan fingerprint differs from replayed calibration",false;
        std::shared_ptr<MotionTable> mt;
        if(!motionFile.empty()){
            neo2p::MotionSelection selected;
            if(!neo2p::PreviousResults(results).motion(*members,{seedPlane},chain->id(),motionFile,selected,err,interpolation))return false;
            mt=selected.table;mt->opt.interpolation=interpolation;mt->alongZ=false;chain->motion(mt.get());
        }
        std::shared_ptr<AlignTable> alignment;
        if(!alignFile.empty()){
            alignment=std::make_shared<AlignTable>();if(!alignment->load(alignFile,err))return false;
            if(alignment->scanFingerprint!=chain->id())return err="Alignment scan fingerprint differs from result",false;
            const auto* a=alignment->plane(seed.path);
            if(!a||a->map.W!=W||a->map.H!=H)return err="Alignment plane or dimensions differ from result",false;
            chain->align(alignment.get());
        }
        src.W=W;src.H=H;src.T=T;src.xbin=xb;src.fs=ops.value("fs",0.);src.planes=specs;src.framesPerFile=counts;
        src.rawMembers=members;src.motionTable=mt;src.interpolation=interpolation;
        src.frameEx=[members,chain,mt,alignment,specs,W,H,T](int t,const std::vector<int>& which,const std::vector<float*>& out,
            const std::vector<std::vector<uint64_t>*>& masks,bool mask){
            if(t<0||t>=T||which.size()!=out.size()||(!masks.empty()&&masks.size()!=out.size()))return false;
            for(size_t i=0;i<which.size();++i){
                if(which[i]<0||size_t(which[i])>=specs.size())return false;
                std::vector<uint64_t> local;auto* invalid=masks.empty()?(mask?&local:nullptr):masks[i];
                if(mask&&!invalid)invalid=&local;
                const auto& s=specs[size_t(which[i])];
                if(!chain->read(t,{s.path,s.channel},prep::Stage::Align,out[i],invalid))return false;
                if(mask&&invalid&&!invalid->empty())for(int y=0;y<H;++y)for(int x=0;x<W;++x)
                    if((*invalid)[size_t(y)*((W+63)/64)+x/64]&(uint64_t(1)<<(x%64)))out[i][size_t(y)*W+x]=std::numeric_limits<float>::quiet_NaN();
            }return true;
        };
        src.frame=[read=src.frameEx](int t,const auto& which,const auto& out){return read(t,which,out,{},false);};
        report+="Correlation source: Run scan -> motion -> xbin -> alignment (filters disabled)\n";return true;
    }catch(const std::exception& e){return err=std::string("Preparing result movie: ")+e.what(),false;}
}

std::vector<Found> findRecordings(const fs::path& folder, int maxLevel) {
    std::vector<Found> out;
    findIn(folder, 0, std::max(1, maxLevel), out);
    std::sort(out.begin(), out.end(), [](const Found& a, const Found& b) { return a.path < b.path; });
    return out;
}

bool isRecording(const fs::path& path) {
    std::error_code ec;
    if (!fs::is_directory(path, ec)) return true;
    int configs = 0;
    for (const Entry& e : recordingsIn(path, "")) configs += !e.configs.empty() && !e.mosaic;
    return configs == 1;
}

bool memberPath(const fs::path& path, fs::path& member, fs::path& container, std::string& err) {
    std::vector<Entry> list;
    int pick = 0;
    if (!openRecording(path, list, pick, err)) return false;
    const Entry& e = list[size_t(pick)];
    member = memberFile(e);
    int configs = 0;
    for (const Entry& o : recordingsIn(e.folder, "")) configs += !o.configs.empty() && !o.mosaic;
    container = !e.configs.empty() && configs == 1 ? e.folder.parent_path() : e.folder;
    return true;
}

void keepOnlyMembers(const std::vector<fs::path>& paths) { keepOnlyKept(paths); }

bool inspectSession(const std::vector<fs::path>& paths, Info& info, std::string& err) {
    if (paths.size() == 1) return inspect(paths[0], info, err);
    std::vector<Member> members;
    if (!openMembers(paths, members, err)) return false;
    // The first member as the session has it (split by Planes by frame as the session is, openMembers).
    try{infoOf(*members[0].r,members[0].e,info);}catch(const std::exception& ex){return err=ex.what(),false;}
    for (const Member& m : members)
        if (!m.rateNote.empty()) {  // no one rate: as a recording without one
            info.fs = 0, info.fsFrom = "unknown", info.ratesDiffer = m.rateNote;
            info.rateNames[0] = members[0].name, info.rateNames[1] = m.name;
            info.rates[0] = m.rates[0], info.rates[1] = m.rates[1];
            info.ratesFrom[0] = m.ratesFrom[0], info.ratesFrom[1] = m.ratesFrom[1];
            break;
        }
    const std::string a = members.front().name, b = members.back().name;
    info.name = a + "-" + b;
    info.label = fmt("%zu recordings: %s - %s", members.size(), a.c_str(), b.c_str());
    fs::path member;
    if (!memberPath(paths[0], member, info.folder, err)) return false;
    // Every recording in its name (another selection, another folder); a result already made of exactly these
    // recordings in this order is opened where it is (one named the earlier way too).
    std::vector<fs::path> files;
    for (const Member& m : members) files.push_back(memberFile(m.e));
    info.T = members.back().t0 + members.back().r->T;
    info.framesPerFile.clear();
    info.pageOrders.clear();
    for (const Member& m : members) info.framesPerFile.push_back(m.r->T), info.pageOrders.push_back(m.r->pageOrder);
    // (with each recording's frames as the session has them: the same recordings split another way by Planes by frame
    // are another result)
    const fs::path made = sessionResultOf(info.folder, files, info.framesPerFile, info.pageOrders);
    try{info.outName=made.empty()?freeShortOutputName(info.folder,"neo2p_"+sessionStem(members)):made.filename().u8string();}
    catch(const std::exception& ex){return err=ex.what(),false;}
    std::error_code ec;
    vproc::MotionTable motion;
    std::string why;
    const auto file=motionCacheFile(*members[0].r,sessionStem(members)+"_session");
    info.motionFile = motion.load(file,why)&&neo2p::matchesMotionCache(motion,info.T,*members[0].r,neo2p::motionRecordingFingerprint(members),{},why);
    return true;
}

std::vector<fs::path> sessionFiles(const fs::path& results) {
    std::error_code ec;
    for (int k = 0; k < 64; ++k) {
        const fs::path ops = results / fs::u8path("plane" + std::to_string(k)) / "ops.json";
        if (!fs::exists(neo2p::ioPath(ops), ec)) continue;
        std::ifstream in(neo2p::ioPath(ops), std::ios::binary);
        const nlohmann::json j = nlohmann::json::parse(in, nullptr, false);
        std::vector<fs::path> out;
        if (j.is_object() && j.contains("filelist") && j["filelist"].is_array())
            for (const auto& f : j["filelist"])
                if (f.is_string()) out.push_back(fs::u8path(f.get<std::string>()));
        return out;
    }
    return {};
}

std::vector<fs::path> sessionResultsWith(const fs::path& dir, const fs::path& member) {
    std::vector<fs::path> out;
    for (const auto& [results, files] : sessionResultsIn(dir))
        if (std::any_of(files.begin(), files.end(), [&](const fs::path& f) { return sameRecording(f, member); })) out.push_back(results);
    return out;
}

// A session result's frames_per_file (ops.json of its first plane); empty when it has none.
static std::vector<int> resultFrames(const fs::path& results) {
    std::error_code ec;
    for (int k = 0; k < 64; ++k) {
        const fs::path ops = results / fs::u8path("plane" + std::to_string(k)) / "ops.json";
        if (!fs::exists(neo2p::ioPath(ops), ec)) continue;
        std::ifstream in(neo2p::ioPath(ops), std::ios::binary);
        const nlohmann::json j = nlohmann::json::parse(in, nullptr, false);
        std::vector<int> v;
        if (j.is_object() && j.contains("frames_per_file") && j["frames_per_file"].is_array())
            for (const auto& n : j["frames_per_file"])
                if (n.is_number_integer()) v.push_back(n.get<int>());
        return v;
    }
    return {};
}

bool samePageOrders(const fs::path& results, const nlohmann::json& ops, const std::vector<std::string>& orders) {
    if (std::all_of(orders.begin(), orders.end(), [](const std::string& s) { return s.empty(); }) || neo2p::suite2p::imported(ops)) return true;
    const auto kept = neo2p::resultPageOrders(results, ops);
    for (size_t i = 0; i < orders.size(); ++i)
        if ((i < kept.size() ? kept[i] : std::string()) != orders[i]) return false;
    return true;
}

static bool resultHasPageOrders(const fs::path& results, const std::vector<std::string>& orders) {  // (by its first plane)
    std::error_code ec;
    for (int k = 0; k < 64; ++k) {
        const fs::path ops = results / fs::u8path("plane" + std::to_string(k)) / "ops.json";
        if (!fs::exists(neo2p::ioPath(ops), ec)) continue;
        std::ifstream in(neo2p::ioPath(ops), std::ios::binary);
        const nlohmann::json j = nlohmann::json::parse(in, nullptr, false);
        return !j.is_object() || samePageOrders(results, j, orders);
    }
    return true;
}

fs::path sessionResultOf(const fs::path& dir, const std::vector<fs::path>& members, const std::vector<int>& frames, const std::vector<std::string>& orders) {
    for (const auto& [results, files] : sessionResultsIn(dir))
        if (files.size() == members.size() && std::equal(files.begin(), files.end(), members.begin(), sameRecording) &&
            (frames.empty() || resultFrames(results) == frames) && resultHasPageOrders(results, orders))
            return results;
    return {};
}

bool sessionAxis(const fs::path& results, double fs, SessionAxis& out) {
    std::error_code ec;
    nlohmann::json j;
    for (int k = 0; k < 64 && !j.is_object(); ++k) {
        const fs::path ops = results / fs::u8path("plane" + std::to_string(k)) / "ops.json";
        if (!fs::exists(neo2p::ioPath(ops), ec)) continue;
        std::ifstream in(neo2p::ioPath(ops), std::ios::binary);
        j = nlohmann::json::parse(in, nullptr, false);
    }
    return sessionAxisForOps(j, fs, out);
}

bool sessionAxisForOps(const nlohmann::json& j, double fs, SessionAxis& out) {
    out = SessionAxis{};
    if (!j.is_object() || !j.contains("filelist") || !j.contains("frames_per_file") || !j["filelist"].is_array() ||
        !j["frames_per_file"].is_array() || j["filelist"].size() != j["frames_per_file"].size() || j["filelist"].empty())
        return false;
    int t0 = 0;
    for (size_t k = 0; k < j["filelist"].size(); ++k) {
        const auto& f = j["filelist"][k];
        const auto& n = j["frames_per_file"][k];
        if (!f.is_string() || !n.is_number_integer()) return out = SessionAxis{}, false;
        out.files.push_back(f.get<std::string>());
        out.frames.push_back(n.get<int>());
        const double start = fs > 0 ? double(t0) / fs : 0;
        out.startS.push_back(start);
        t0 += n.get<int>();
    }
    return true;
}

}  // namespace s2pview
