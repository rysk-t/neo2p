// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "view_process.h"
#include "run_path.h"
#include "export_file.h"
#include "view_numeric.h"
#include "text.h"
#include "per_thread.h"

#include <algorithm>
#include <atomic>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <memory>

#if !defined(NEO2P_VIEW_DISABLE_SIMD) && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
#include <emmintrin.h>
#define NEO2P_VIEW_SSE2 1
#elif !defined(NEO2P_VIEW_DISABLE_SIMD) && defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#define NEO2P_VIEW_NEON 1
#endif

#include <nlohmann/json.hpp>

namespace neo2p::core::vproc {

using nlohmann::json;

const PlaneMotion* MotionTable::plane(int s, int lane) const {
    const PlaneMotion* first = nullptr;
    for (const PlaneMotion& p : planes)
        if (p.plane == s) {
            if (lane < 0 || p.lane == lane) return &p;
            if (!first) first = &p;
        }
    return first;
}

bool MotionTable::hasMeasuredShift(int path,int channel) const {
    return std::any_of(planes.begin(),planes.end(),[&](const PlaneMotion& p){
        return p.plane==path&&p.coversChannel(channel)&&p.width>0&&p.height>0&&
            p.frames.size()==size_t(T)*size_t(Z)&&p.hasMeasuredShift();
    });
}

std::string noMeasuredMotionWarning(int path,int channel){
    return "WARNING: no measured motion shifts for path "+std::to_string(path)+
        (channel<0?std::string():" channel "+std::to_string(channel))+
        " (all frames unmeasured); motion correction not applied. Re-measure with a suitable reference or explicitly turn motion correction off.";
}

void PlaneMotion::prepareInterpolation(int T,int Z,bool alongZ) {
    previous_.clear();next_.clear();indexT_=indexZ_=0;
    if(T<1||Z<1||frames.size()<size_t(T)*Z)return;
    previous_.resize(size_t(T)*Z);next_.resize(previous_.size());
    const int lines=alongZ?T:Z,n=alongZ?Z:T;
    for(int l=0;l<lines;++l){
        auto at=[&](int i){return alongZ?size_t(l)*Z+i:size_t(i)*Z+l;};
        int last=-1;
        for(int i=0;i<n;++i){previous_[at(i)]=last;if(frames[at(i)].ok)last=i;}
        last=n;
        for(int i=n-1;i>=0;--i){next_[at(i)]=last;if(frames[at(i)].ok)last=i;}
    }
    indexT_=T;indexZ_=Z;indexAlongZ_=alongZ;
}
void PlaneMotion::neighbours(int t,int z,int T,int Z,bool alongZ,int& a,int& b) const {
    const size_t at=size_t(t)*Z+z;
    if(indexT_==T&&indexZ_==Z&&indexAlongZ_==alongZ&&previous_.size()==frames.size()){
        a=previous_[at];b=next_[at];return;
    }
    const int i=alongZ?z:t,n=alongZ?Z:T;
    auto ok=[&](int j){return frames[alongZ?size_t(t)*Z+j:size_t(j)*Z+z].ok;};
    a=i-1;b=i+1;
    while(a>=0&&!ok(a))--a;
    while(b<n&&!ok(b))++b;
}
bool PlaneMotion::shiftAvailable(int t,int z,int T,int Z,bool alongZ) const {
    if(t<0||z<0||t>=T||z>=Z||frames.size()<size_t(T)*Z)return false;
    if(frames[size_t(t)*Z+z].ok)return true;
    int a,b;neighbours(t,z,T,Z,alongZ,a,b);return a>=0||b<(alongZ?Z:T);
}
bool PlaneMotion::shiftAt(int t, int z, int T, int Z, bool alongZ, Shift& out, bool* interpolated) const {
    if (interpolated) *interpolated = false;
    if (t < 0 || z < 0 || t >= T || z >= Z || frames.size() < size_t(T) * size_t(Z)) return false;
    const auto at = [&](int i) -> const Shift& {  // i along the line (time, or Z when alongZ)
        return alongZ ? frames[size_t(t) * size_t(Z) + size_t(i)] : frames[size_t(i) * size_t(Z) + size_t(z)];
    };
    const int i0 = alongZ ? z : t, n = alongZ ? Z : T;
    const Shift& self = at(i0);
    if (self.ok) return out = self, true;
    int a,b;neighbours(t,z,T,Z,alongZ,a,b);
    if (a < 0 && b >= n) return false;
    if (a < 0 || b >= n) {  // one side only
        out = at(a < 0 ? b : a);
    } else {
        const Shift &sa = at(a), &sb = at(b);
        const float w = float(i0 - a) / float(b - a);
        out = Shift{};
        out.ok = true;
        for (int k = 0; k < 2; ++k) out.rigid[k] = sa.rigid[k] + w * (sb.rigid[k] - sa.rigid[k]);
        if (!sa.dx.empty() && sa.dx.size() == sb.dx.size() && sa.dy.size() == sb.dy.size()) {
            out.dx.resize(sa.dx.size()), out.dy.resize(sa.dy.size());
            for (size_t i = 0; i < sa.dx.size(); ++i)
                out.dx[i] = sa.dx[i] + w * (sb.dx[i] - sa.dx[i]), out.dy[i] = sa.dy[i] + w * (sb.dy[i] - sa.dy[i]);
        } else if (!sa.dx.empty() || !sb.dx.empty()) {  // (one of them rigid only: the blocks of the other, moved by the rigid step)
            const Shift& sw = sa.dx.empty() ? sb : sa;
            out.dx = sw.dx, out.dy = sw.dy;
            for (size_t i = 0; i < out.dx.size(); ++i) out.dx[i] += out.rigid[0] - sw.rigid[0], out.dy[i] += out.rigid[1] - sw.rigid[1];
        }
    }
    out.good.clear();
    if (interpolated) *interpolated = true;
    return true;
}

// p's shift of frame (t, z) as applyShifts takes it (a frame not measured: its neighbours' put in); false when it has none.
static bool shiftOf(const PlaneMotion& p, int t, int z, int T, int Z, bool alongZ, motion::Result& r,bool* measured=nullptr) {
    PlaneMotion::Shift sh;
    bool interpolated=false;
    if (!p.shiftAt(t, z, T, Z, alongZ, sh,&interpolated)) return false;
    if(measured)*measured=!interpolated;
    r = motion::Result{};
    r.rigid[0] = sh.rigid[0], r.rigid[1] = sh.rigid[1];
    if (p.bx > 0 && !sh.dx.empty()) {
        r.bx = p.bx, r.by = p.by, r.block = p.block, r.blockH = p.blockH > 0 ? p.blockH : p.block;
        r.cx = p.cx, r.cy = p.cy, r.dx = sh.dx, r.dy = sh.dy;
    }
    return true;
}

// p's shift view of frame (t, z) for applyShiftsChannels (zero-copy when self.ok; uses scratch only when interpolated).
static bool shiftViewOf(const PlaneMotion& p, int t, int z, int T, int Z, bool alongZ, PlaneMotion::Shift& scratch,
                        motion::ShiftFieldView& v) {
    if (t < 0 || z < 0 || t >= T || z >= Z || p.frames.size() < size_t(T) * size_t(Z)) return false;
    const PlaneMotion::Shift& self = p.frames[size_t(t) * size_t(Z) + size_t(z)];
    const PlaneMotion::Shift* use = &self;
    if (!self.ok) {
        if (!p.shiftAt(t, z, T, Z, alongZ, scratch)) return false;
        use = &scratch;
    }
    v.rigid[0] = use->rigid[0], v.rigid[1] = use->rigid[1];
    if (p.bx > 0 && p.by > 0 && p.cx.size() == size_t(p.bx) && p.cy.size() == size_t(p.by) &&
        use->dx.size() >= size_t(p.bx) * size_t(p.by) && use->dy.size() >= size_t(p.bx) * size_t(p.by)) {
        v.bx = p.bx, v.by = p.by, v.block = p.block, v.blockH = p.blockH > 0 ? p.blockH : p.block;
        v.cx = p.cx.data(), v.cy = p.cy.data(), v.dx = use->dx.data(), v.dy = use->dy.data();
    } else {
        v.bx = v.by = v.block = v.blockH = 0;
        v.cx = v.cy = v.dx = v.dy = nullptr;
    }
    return true;
}

// CLI file replay requires a matching entry for every requested channel. Interactive
// applyMask can still use the compatible lanes of a partially matching table.
bool MotionTable::validateGeometry(int t,int z,std::string& err)const{
    if(T!=t||Z!=z||T<1||Z<1)return err="motion frame geometry differs",false;
    // With both axes present either interpolation axis is meaningful, but a
    // time series / single Z stack must use its nondegenerate axis.
    if((Z==1&&alongZ)||(T==1&&Z>1&&!alongZ))
        return err="motion interpolation axis differs from recording",false;
    return true;
}

bool MotionTable::validateChannel(int path, int channel, int width, int height, std::string& err, bool requireMeasured) const {
    int found = 0;
    for (const auto& p : planes) {
        if (p.plane != path || (!p.channels.empty() &&
            std::find(p.channels.begin(), p.channels.end(), channel) == p.channels.end())) continue;
        if (p.width != width || p.height != height || p.frames.size()!=size_t(T)*Z || (p.lane>=0 && p.channels.empty())) {
            err = detail::fmt("--mc file: path %d channel %d lane %d: expected %dx%d, table %dx%d",
                      path, channel, p.lane, width, height, p.width, p.height);
            return false;
        }
        if (T < 1 || Z < 1 || p.frames.size() != size_t(T) * size_t(Z))
            return err = "motion frame geometry differs", false;
        if(requireMeasured){
            if(!p.hasMeasuredShift())return err=detail::fmt("no measured motion shifts (all frames unmeasured) for path %d channel %d",path,channel),false;
            // shiftAt interpolates only along one line; measurements on
            // other lines cannot support an entirely unmeasured line.
            const int lines=alongZ?T:Z,n=alongZ?Z:T;
            for(int l=0;l<lines;++l){
                bool measured=false;
                for(int i=0;i<n&&!measured;++i)measured=p.frames[alongZ?size_t(l)*Z+i:size_t(i)*Z+l].ok;
                if(!measured)return err=detail::fmt("no measured motion shifts for path %d channel %d on %s line %d",path,channel,alongZ?"time":"Z",l),false;
            }
        }
        ++found;
    }
    if (found!=1) err=detail::fmt("motion table does not uniquely cover path %d channel %d",path,channel);
    return found==1;
}

static void prepareWarpOutput(const Frame& f, Frame& out) {
    out.width = f.width, out.height = f.height, out.channels = f.channels;
    out.pixels.resize(size_t(f.width) * f.height * f.channels);
    out.gaps.clear();
    out.index = f.index, out.volume = f.volume, out.volumePlane = f.volumePlane, out.path = f.path, out.beam = f.beam;
    out.planeOffsetUm = f.planeOffsetUm, out.qpcStart = f.qpcStart, out.qpcEnd = f.qpcEnd;
    out.stackStep = f.stackStep, out.stepVolume = f.stepVolume, out.stage = f.stage, out.phaseNs = f.phaseNs;
}

bool MotionTable::applyMask(int s, int t, int z, const Frame& f, Frame& out, uint64_t channelMask, motion::ThreadPool& pool) const {
    if(!scanFingerprint.empty())return false;
    if (t < 0 || z < 0 || t >= T || z >= Z || f.width <= 0 || f.height <= 0 || f.channels <= 0) return false;
    const PlaneMotion* mineStack[16];
    std::vector<const PlaneMotion*> mineHeap;
    const PlaneMotion** mine = mineStack;
    int nMine = 0;
    for (const PlaneMotion& p : planes) {
        if (p.plane != s || f.width != p.width || f.height != p.height) continue;
        if (nMine < 16 && mineHeap.empty()) {
            mineStack[nMine++] = &p;
        } else {
            if (mineHeap.empty()) mineHeap.assign(mineStack, mineStack + nMine);
            mineHeap.push_back(&p);
            mine = mineHeap.data();
            nMine = int(mineHeap.size());
        }
    }
    if (nMine == 0) return false;
    auto hasShift = [&](const PlaneMotion& p) {
        return p.shiftAvailable(t,z,T,Z,alongZ);
    };
    bool any = false;
    for (int i = 0; i < nMine; ++i)
        if (hasShift(*mine[i])) {
            any = true;
            break;
        }
    if (!any) return false;

    const int C = f.channels;
    const size_t px = size_t(f.width) * size_t(f.height);
    prepareWarpOutput(f, out);

    const size_t planeWords = size_t(f.height) * out.invalidRowWords();
    out.invalid.resize(size_t(C) * planeWords);
    bool anyInvalid = false;
    auto chWanted = [channelMask](int c) { return c >= 64 ? (channelMask == ~uint64_t(0)) : ((channelMask >> c) & 1ULL) != 0; };
    uint8_t movedStack[64] = {};
    std::vector<uint8_t> movedHeap;
    uint8_t* moved = movedStack;
    if (C > 64) {
        movedHeap.assign(size_t(C), 0);
        moved = movedHeap.data();
    }
    int chsStack[64];
    std::vector<int> chsHeap;
    NEO2P_THREAD_LOCAL(PlaneMotion::Shift, scratchSh);
    motion::ShiftFieldView v;
    v.interpolation = opt.interpolation;
    for (int i = 0; i < nMine; ++i) {
        const PlaneMotion* p = mine[i];
        if (!shiftViewOf(*p, t, z, T, Z, alongZ, scratchSh, v)) continue;
        int* chs = chsStack;
        int nCh = 0;
        auto pushCh = [&](int c) {
            if (nCh < 64 && chsHeap.empty()) {
                chsStack[nCh++] = c;
            } else {
                if (chsHeap.empty()) chsHeap.assign(chsStack, chsStack + nCh);
                chsHeap.push_back(c);
                chs = chsHeap.data();
                nCh = int(chsHeap.size());
            }
        };
        chsHeap.clear();
        if (p->channels.empty()) {
            for (int c = 0; c < C; ++c)
                if (chWanted(c)) pushCh(c);
        } else {
            for (int c : p->channels)
                if (c >= 0 && c < C && chWanted(c)) pushCh(c);
        }
        if (nCh == 0) continue;
        bool laneInvalid = false;
        motion::applyShiftsChannels(pool, f, v, chs, chs, nCh, out, out.invalid.data(), out.invalidRowWords(), &laneInvalid);
        anyInvalid |= laneInvalid;
        for (int k = 0; k < nCh; ++k) moved[chs[k]] = 1;
    }
    for (int c = 0; c < C; ++c) {
        if (moved[c]) continue;
        if (chWanted(c)) {
            std::memcpy(out.channel(c), f.channel(c), px * sizeof(int16_t));
            if (f.hasInvalid()) {
                std::copy_n(f.invalidPlane(c), planeWords, out.invalidPlane(c));
                anyInvalid = true;
                continue;
            }
        }
        std::fill_n(out.invalidPlane(c), planeWords, uint64_t(0));
    }
    if (!anyInvalid) out.invalid.clear();
    else if (nMine > 1 || f.hasInvalid()) out.compactInvalid();
    return true;
}

bool MotionTable::applyFloat(int s,int channel,int t,int z,int W,int H,const float* f,float* out,
                             uint8_t* support,const uint8_t* sourceSupport,motion::ThreadPool* pool) const {
    motion::Result r;
    if(!shiftForLane(s,channel,t,z,W,H,r))return false;
    motion::applyShiftsFloat(W,H,f,r,out,opt.interpolation,support,sourceSupport,pool);return true;
}
bool MotionTable::shiftForLane(int s,int channel,int t,int z,int W,int H,motion::Result& r,bool* measured) const {
    if(measured)*measured=false;
    for(const auto& p:planes) {
        if(p.plane!=s || p.width!=W || p.height!=H ||
           (!p.channels.empty() && std::find(p.channels.begin(),p.channels.end(),channel)==p.channels.end()))continue;
        if(shiftOf(p,t,z,T,Z,alongZ,r,measured))return true;
    }
    return false;
}

bool MotionTable::apply(int s, int t, int z, const Frame& f, Frame& out, motion::ThreadPool& pool) const {
    return applyMask(s, t, z, f, out, ~uint64_t(0), pool);
}

const PlaneAlign* AlignTable::plane(int s) const {
    for (const PlaneAlign& p : planes)
        if (p.plane == s) return &p;
    return nullptr;
}

bool AlignTable::apply(int s, const Frame& f, Frame& out, motion::ThreadPool& pool) const {
    if(!scanFingerprint.empty())return false;
    const PlaneAlign* p = plane(s);
    if (!p || p->map.W != f.width || p->map.H != f.height) return false;
    if (&f == &out) {
        Frame aligned;
        apply(s, f, aligned, pool);
        out = std::move(aligned);
        return true;
    }
    prepareWarpOutput(f, out);
    out.invalid.resize(size_t(f.channels) * f.height * out.invalidRowWords());
    constexpr int bandHeight = 16;
    const int bands = f.height / bandHeight + (f.height % bandHeight != 0);
    pool.run(f.channels * bands, [&](int job) {
        const int c = job / bands, y = (job % bands) * bandHeight;
        dayalign::applyMapRows(p->map, f.channel(c), 0, out.channel(c), y, y + std::min(bandHeight, f.height - y), f.invalidPlane(c),
                               out.invalidPlane(c));
    });
    out.compactInvalid();
    return true;
}

// Written as neo2p's (2026-11-28); the earlier name is still read (files written before, and by the earlier viewer).
static constexpr const char* kAlignFormat = "neo2p align 1";
static constexpr const char* kAlignFormatEarlier = "read2px align 1";

bool AlignTable::save(const std::filesystem::path& given, std::string& err) const {
    const auto file=neo2p::ioPath(given);
    if(!neo2p::checkRunFile(file,err)||(!file.parent_path().empty()&&!neo2p::checkCacheDirectory(file.parent_path(),err,false)))return false;
    json j = {{"format", kAlignFormat}, {"reference", reference}, {"types", types}, {"planes", json::array()}};
    if(!scanFingerprint.empty())j["scan_fingerprint"]=scanFingerprint;
    if(!referenceFingerprint.empty())j["reference_scan_fingerprint"]=referenceFingerprint;
    for (const PlaneAlign& p : planes) {
        const dayalign::Result& r = p.r;
        json corr = json::array();
        for (double v : r.corr) corr.push_back(std::isnan(v) ? json() : json(v));  // not done: null
        j["planes"].push_back({{"plane", p.plane}, {"size", {r.W, r.H}}, {"affine", r.affine}, {"rigid_deg", r.rigidDeg},
                               {"block", r.block}, {"grid", {r.gx, r.gy}}, {"bx", r.bx}, {"by", r.by}, {"dx", r.dx}, {"dy", r.dy},
                               {"ok", r.ok}, {"blocks_used", r.used}, {"fitted", r.fitted}, {"corr", corr}});
    }
    ExportFile tmp;if(!tmp.create(file,err))return false;
    std::ofstream out(tmp.path, std::ios::binary | std::ios::trunc);
    out << j.dump() << "\n";
    out.close();if (!out) return err = "cannot write: " + file.u8string(), false;
    return tmp.publish(file,err);
}

bool AlignTable::load(const std::filesystem::path& given, std::string& err) {
    const auto file=neo2p::ioPath(given);
    std::ifstream in(file, std::ios::binary);
    if (!in) return err = "cannot read: " + file.u8string(), false;
    try {
        const json j = json::parse(in);
        const std::string format = j.value("format", std::string());
        if (format == "asoscan-view align 1")
            return err = "made with PatchWarp's warps (before 2026-11-16): align again: " + file.u8string(), false;
        if (format != kAlignFormat && format != kAlignFormatEarlier) return err = "not in this format: " + file.u8string(), false;
        AlignTable t;
        t.scanFingerprint=j.value("scan_fingerprint",std::string());
        t.referenceFingerprint=j.value("reference_scan_fingerprint",std::string());
        t.reference = j.value("reference", std::string());
        t.types = j.value("types", std::vector<std::string>());
        for (const json& q : j.at("planes")) {
            PlaneAlign p;
            dayalign::Result& r = p.r;
            p.plane = q.at("plane").get<int>();
            r.W = q.at("size").at(0).get<int>(), r.H = q.at("size").at(1).get<int>();
            r.types = int(t.types.size());
            r.affine = q.at("affine").get<std::array<double, 6>>();
            r.rigidDeg = q.value("rigid_deg", 0.0);
            r.block = q.at("block").get<int>();
            r.gx = q.at("grid").at(0).get<int>(), r.gy = q.at("grid").at(1).get<int>();
            r.bx = q.at("bx").get<std::vector<float>>(), r.by = q.at("by").get<std::vector<float>>();
            r.dx = q.at("dx").get<std::vector<float>>(), r.dy = q.at("dy").get<std::vector<float>>();
            r.ok = q.at("ok").get<std::vector<uint8_t>>();
            r.used = q.at("blocks_used").get<bool>();
            r.fitted = q.value("fitted", 0);
            for (size_t k = 0; k < 4 && q.contains("corr") && k < q["corr"].size(); ++k)
                r.corr[k] = q["corr"][k].is_number() ? q["corr"][k].get<double>() : std::nan("");
            const size_t nb = size_t(std::max(0, r.gx)) * size_t(std::max(0, r.gy));
            if (r.W <= 0 || r.H <= 0 || r.gx < 0 || r.gy < 0 || r.bx.size() != nb || r.by.size() != nb || r.dx.size() != nb ||
                r.dy.size() != nb || r.ok.size() != nb || (r.used && !nb))
                return err = "the number of blocks does not match: " + file.u8string(), false;
            p.map = dayalign::makeMap(r);
            t.planes.push_back(std::move(p));
        }
        *this = std::move(t);
        return true;
    } catch (const std::exception& e) {
        return err = std::string("cannot read: ") + e.what(), false;
    }
}

// Shifts to 0.01 px: the file stays small and reads back as written.
// (the divisor read from memory: the build's fast math otherwise multiplies by 0.01, which gives 0.47000000000000003 for
// 47 / 100 and so a longer number in the file. The float read back is the same either way.)
static volatile double g_hundred = 100;
static double hundredths(double v) { return double(std::lround(v * 100)) / g_hundred; }
static json list(const std::vector<float>& v) {
    json a = json::array();
    for (float x : v) a.push_back(hundredths(x));
    return a;
}
static std::vector<float> floats(const json& a) {
    std::vector<float> v;
    for (const json& x : a) v.push_back(x.get<float>());
    return v;
}
// Written as neo2p's (2026-11-28); the earlier name is still read (files written before, and by the earlier viewer, which
// does not read this one).
static constexpr const char* kFormat = "neo2p motion 1";
static constexpr const char* kFormatEarlier = "asoscan-view motion 1";

// The frames' shifts also beside <name>_motion.json in <name>_motion.f32 (2026-11-14; the same layout as the earlier
// viewer writes, so that each reads the other's): one line of JSON (the .json less its frames, plus kF32, the .json's size
// and textHash), then for each plane, of F = T x Z frames and B = bx x by blocks: ok (u8 x F), rigid (f32 x 2F), dx kept
// (u8 x F), good kept (u8 x F), dx (f32 x FB), dy (f32 x FB), good (u8 x FB), little-endian, no gaps; what a frame lacks
// is 0. The values are the .json's (legacy 0.01 px or exact floats) as the .json reads back (float): either file gives the same table. Read when
// the .json beside it is the one it was written with (its size and hash; not its time: a copy may change that) or there
// is no .json. A long recording's table: 9120 frames x 8 lanes read in 1.7 s from the .json, 0.08 s from the .f32.
// The head is named as neo2p's (2026-11-28); the two earlier names (the same layout) are still read.
static constexpr const char* kF32 = "neo2p motion f32 1";
static constexpr const char* kF32Earlier = "read2px motion f32 1";
static constexpr const char* kF32First = "twop motion f32 1";

// A 64-bit hash of a file's bytes, to tell a .json written again (not against tampering); neo2p's, the same bits.
static uint64_t textHash(const std::string& s) {
    uint64_t h = 0x243F6A8885A308D3ull ^ s.size();
    size_t i = 0;
    for (; i + 8 <= s.size(); i += 8) {
        uint64_t w;
        std::memcpy(&w, s.data() + i, 8);
        h = (h ^ w) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 29;
    }
    for (; i < s.size(); ++i) h = (h ^ uint8_t(s[i])) * 0x100000001B3ull;
    return h ^ (h >> 32);
}

static std::filesystem::path f32Of(const std::filesystem::path& file) {
    std::filesystem::path f = file;
    return f.replace_extension(".f32");
}

// The table's settings and planes without their frames (the .json's, and the .f32's head).
static json headOf(const MotionTable& m, bool forcePrecision,const std::string& recordingId) {
    const bool exact=forcePrecision||m.fullPrecision||!m.scanFingerprint.empty();
    const MotionOptions& opt = m.opt;
    json j = {{"format", kFormat}, {"interpolation", interpolationName(opt.interpolation)}, {"along_z", m.alongZ}, {"nonrigid", opt.nonrigid}, {"block", opt.block},
              {"ref_frames", opt.refFrames}, {"channel", opt.channel}, {"ad_zero", opt.adZero}, {"t", m.T}, {"z", m.Z},
              {"method", opt.suite2p ? "suite2p" : "neo2p"}, {"reference", m.spreadReference() ? "spread" : "first"},
              {"whiten", opt.whiten}, {"sigma", opt.smoothSigma}, {"passes", opt.passes}, {"max_rigid", opt.maxRigid},
              {"max_block", opt.maxBlock}, {"planes", json::array()}};
    if(!m.scanFingerprint.empty())j["scan_fingerprint"]=m.scanFingerprint;
    const auto& source=recordingId.empty()?m.recordingFingerprint:recordingId;
    if(!source.empty())j["recording_fingerprint"]=source;
    if(m.fullPrecision||forcePrecision)j["full_precision"]=true;
    // (only when asked for, so a file measured with square blocks is the one written before 2026-11-11)
    if (opt.blockH > 0) j["block_h"] = opt.blockH;
    if (opt.blockUm) j["block_um"] = true;
    for (const PlaneMotion& p : m.planes) {
        json pj = {{"plane", p.plane}, {"lane", p.lane}, {"channels", p.channels}, {"width", p.width}, {"height", p.height},
                   {"bx", p.bx}, {"by", p.by}, {"block", p.block},
                   {"cx", exact?json(p.cx):list(p.cx)}, {"cy", exact?json(p.cy):list(p.cy)}};
        if (p.blockH > 0 && p.blockH != p.block) pj["block_h"] = p.blockH;
        j["planes"].push_back(std::move(pj));
    }
    return j;
}

static void put(std::string& b, const void* p, size_t n) { b.append(static_cast<const char*>(p), n); }

bool MotionTable::save(const std::filesystem::path& given, std::string& err, bool forcePrecision,const std::string& recordingId) const {
    const auto file=neo2p::ioPath(given,4);
    const auto f32=neo2p::ioPath(f32Of(file),64);
    if(!neo2p::checkRunFile(file,err)||!neo2p::checkRunFile(f32,err)||(!file.parent_path().empty()&&!neo2p::checkCacheDirectory(file.parent_path(),err,false)))return false;
    // Legacy files keep the historical hundredth-pixel encoding. The opt-in
    // float chain also uses the in-memory shifts for extraction, so retain all
    // float bits in its JSON and binary cache for exact replay.
    const bool exact=forcePrecision||fullPrecision||!scanFingerprint.empty();
    json j = headOf(*this, forcePrecision,recordingId);
    const auto value=[&](float v){return exact?double(v):hundredths(v);};
    for (size_t k = 0; k < planes.size(); ++k) {
        const PlaneMotion& p = planes[k];
        json fr = json::array();
        for (const PlaneMotion::Shift& s : p.frames) {
            if (!s.ok) {
                fr.push_back(nullptr);
                continue;
            }
            json e = {value(s.rigid[0]), value(s.rigid[1])};
            if (!s.dx.empty()) {
                if(!exact) e.push_back(list(s.dx)),e.push_back(list(s.dy));
                else e.push_back(s.dx),e.push_back(s.dy);
            }
            if (!s.dx.empty() && s.good.size() == s.dx.size()) e.push_back(s.good);  // 1 measured alone, 0 pooled (before 2026-10-25 evening: the median)
            fr.push_back(std::move(e));
        }
        j["planes"][k]["frames"] = std::move(fr);
    }
    const std::string text = j.dump() + "\n";
    {
        ExportFile tmp;if(!tmp.create(file,err))return false;
        std::ofstream out(tmp.path, std::ios::binary | std::ios::trunc);
        out << text;
        out.close();if (!out) return err = "Cannot write: " + file.u8string(), false;
        if(!tmp.publish(file,err))return false;
    }
    // The .f32 (written to a temporary, then renamed: a reader never sees half of it). Not written: the .json alone is
    // read, as before; a .f32 left from before no longer goes with the .json, so it is not read either.
    json h = headOf(*this, forcePrecision,recordingId);
    h["f32"] = kF32, h["json_bytes"] = text.size(), h["json_hash"] = textHash(text);
    std::string b = h.dump() + "\n";
    for (const PlaneMotion& p : planes) {
        const size_t F = p.frames.size(), B = size_t(p.bx) * size_t(p.by);
        std::vector<uint8_t> ok(F, 0), hasD(F, 0), hasG(F, 0), good(F * B, 0);
        std::vector<float> rigid(2 * F, 0.f), dx(F * B, 0.f), dy(F * B, 0.f);
        for (size_t t = 0; t < F; ++t) {
            const PlaneMotion::Shift& s = p.frames[t];
            if (!s.ok) continue;
            ok[t] = 1;
            rigid[2 * t] = float(value(s.rigid[0])), rigid[2 * t + 1] = float(value(s.rigid[1]));
            if (!s.dx.empty() && s.dx.size() == B && s.dy.size() == B) {
                hasD[t] = 1;
                for (size_t i = 0; i < B; ++i) dx[t * B + i] = float(value(s.dx[i])), dy[t * B + i] = float(value(s.dy[i]));
                if (s.good.size() == B) hasG[t] = 1, std::copy(s.good.begin(), s.good.end(), good.begin() + std::ptrdiff_t(t * B));
            }
        }
        put(b, ok.data(), F), put(b, rigid.data(), 8 * F), put(b, hasD.data(), F), put(b, hasG.data(), F);
        put(b, dx.data(), 4 * F * B), put(b, dy.data(), 4 * F * B), put(b, good.data(), F * B);
    }
    ExportFile tmp;
    std::string cacheError;
    bool written = false;
    if(tmp.create(f32,cacheError)){
        std::ofstream out(tmp.path, std::ios::binary | std::ios::trunc);
        out.write(b.data(), std::streamsize(b.size()));
        out.close();written=bool(out)&&tmp.publish(f32,cacheError);
    }
    if (!written) {  // (the .json is there and right: only the faster copy is missing)
        std::fprintf(stderr, "Cannot write motion cache %s: %s\n", f32.u8string().c_str(), cacheError.empty()?"write failed":cacheError.c_str());
    }
    return true;
}

// The .f32 when it is there and goes with the .json beside it, or when the .f32 itself is asked for (a
// .json deleted by hand drops its .f32 too). An unsupported resampling mode in a matching header is a hard error.
static bool loadF32(const std::filesystem::path& file, MotionTable& out, std::string& err, bool& unsupportedMode) {
    unsupportedMode = false;
    const auto f32=neo2p::ioPath(file.extension()==".f32"?file:f32Of(file));
    const auto js=neo2p::ioPath(file.extension()==".f32"?std::filesystem::path(file).replace_extension(".json"):file);
    std::error_code ec;
    if (!neo2p::runPathExists(f32, ec)) return false;
    std::ifstream in(f32, std::ios::binary);
    std::string line;
    if (!in || !std::getline(in, line)) return false;
    json h;
    try {
        h = json::parse(line);
        if (!h.is_object() || (h.value("format", std::string()) != kFormat && h.value("format", std::string()) != kFormatEarlier)) return false;
        const std::string name = h.value("f32", std::string());
        if (name != kF32 && name != kF32Earlier && name != kF32First) return false;
        const bool asked = file.extension() == ".f32";
        const bool hasJs = neo2p::runPathExists(js, ec) && !ec;
        if (!asked && !hasJs) return false;
        if (hasJs) {  // the .json written again since (measured again): the .json
            const uint64_t bytes = h.value("json_bytes", uint64_t(0));
            if (std::filesystem::file_size(js, ec) != bytes || ec || bytes > (uint64_t(1) << 34)) return false;
            std::ifstream jin(js, std::ios::binary);
            std::string text(size_t(bytes), ' ');
            if (!jin.read(text.data(), std::streamsize(text.size())) || textHash(text) != h.value("json_hash", uint64_t(0)))
                return false;
        }
    } catch (const std::exception& e) {
        err = std::string("Cannot read: ") + e.what();
        return false;
    }
    try {
        MotionTable m;
        m.scanFingerprint=h.value("scan_fingerprint",std::string());
        m.recordingFingerprint=h.value("recording_fingerprint",std::string());
        m.fullPrecision=h.value("full_precision",false);
        m.alongZ = h.at("along_z").get<bool>();
        if (h.contains("interpolation") && h["interpolation"] != "bilinear" && h["interpolation"] != "bicubic") {
            unsupportedMode = true;
            return err = "Unknown motion interpolation in " + f32.u8string(), false;
        }
        m.opt.interpolation = motion::parseInterpolation(h.value("interpolation", std::string("bilinear")));
        m.opt.nonrigid = h.at("nonrigid").get<bool>();
        m.opt.block = h.value("block", 128);
        m.opt.blockH = h.value("block_h", 0), m.opt.blockUm = h.value("block_um", false);
        if (m.opt.blockH < 0 || m.opt.blockH > 65536) return err = "Invalid block_h: " + f32.u8string(), false;
        m.opt.refFrames = h.at("ref_frames").get<int>();
        m.opt.channel = h.at("channel").get<int>();
        m.opt.adZero = h.at("ad_zero").get<double>();
        m.opt.suite2p = h.value("method", std::string("neo2p")) == "suite2p";
        m.opt.spreadRef = h.value("reference", std::string("first")) == "spread";
        m.opt.whiten = h.value("whiten", 1.0), m.opt.smoothSigma = h.value("sigma", 1.15);
        m.opt.passes = h.value("passes", 1);
        m.opt.maxRigid = h.value("max_rigid", 40), m.opt.maxBlock = h.value("max_block", 6);
        m.T = h.at("t").get<int>(), m.Z = h.at("z").get<int>();
        if (m.T < 0 || m.Z < 0) return err = "Invalid size: " + f32.u8string(), false;
        const size_t F = size_t(m.T) * size_t(m.Z);
        const std::streamoff at = in.tellg();
        in.seekg(0, std::ios::end);
        const std::streamoff end = in.tellg();
        if (at < 0 || end < at) return err = "Size mismatch: " + f32.u8string(), false;
        const size_t body = size_t(end - at);
        if (m.T && F / size_t(m.T) != size_t(m.Z)) return err = "Invalid size: " + f32.u8string(), false;
        std::vector<PlaneMotion> planes;
        size_t need = 0;
        for (const json& pj : h.at("planes")) {
            PlaneMotion p;
            p.plane = pj.at("plane").get<int>(), p.width = pj.at("width").get<int>(), p.height = pj.at("height").get<int>();
            p.lane = pj.value("lane", -1), p.channels = pj.value("channels", std::vector<int>());
            p.bx = pj.at("bx").get<int>(), p.by = pj.at("by").get<int>(), p.block = pj.at("block").get<int>();
            p.blockH = pj.value("block_h", 0);
            p.cx = floats(pj.at("cx")), p.cy = floats(pj.at("cy"));
            if (p.bx < 0 || p.by < 0 || p.bx > 4096 || p.by > 4096) return err = "Invalid block count: " + f32.u8string(), false;
            const size_t per = 11 + 9 * size_t(p.bx) * size_t(p.by);  // bytes per frame; no overflow: checked against the file
            if (F && (per > body / F || need > body - per * F)) return err = "Size mismatch: " + f32.u8string(), false;
            need += F * per;
            planes.push_back(std::move(p));
        }
        if (body != need) return err = "Size mismatch: " + f32.u8string(), false;
        in.seekg(at);
        std::string b(need, '\0');
        if (need && !in.read(b.data(), std::streamsize(need))) return err = "Cannot read: " + f32.u8string(), false;
        const char* q = b.data();
        const auto take = [&](void* dst, size_t n) {
            if (n) std::memcpy(dst, q, n);
            q += n;
        };
        for (PlaneMotion& p : planes) {
            const size_t B = size_t(p.bx) * size_t(p.by);
            std::vector<uint8_t> ok(F), hasD(F), hasG(F), good(F * B);
            std::vector<float> rigid(2 * F), dx(F * B), dy(F * B);
            take(ok.data(), F), take(rigid.data(), 8 * F), take(hasD.data(), F), take(hasG.data(), F);
            take(dx.data(), 4 * F * B), take(dy.data(), 4 * F * B), take(good.data(), F * B);
            p.frames.resize(F);
            for (size_t t = 0; t < F; ++t) {
                PlaneMotion::Shift& s = p.frames[t];
                if (!(s.ok = ok[t] != 0)) continue;
                s.rigid[0] = rigid[2 * t], s.rigid[1] = rigid[2 * t + 1];
                if (hasD[t] && B) {
                    s.dx.assign(dx.begin() + std::ptrdiff_t(t * B), dx.begin() + std::ptrdiff_t((t + 1) * B));
                    s.dy.assign(dy.begin() + std::ptrdiff_t(t * B), dy.begin() + std::ptrdiff_t((t + 1) * B));
                    if (hasG[t]) s.good.assign(good.begin() + std::ptrdiff_t(t * B), good.begin() + std::ptrdiff_t((t + 1) * B));
                }
            }
        }
        m.planes = std::move(planes);
        for(auto& p:m.planes)p.prepareInterpolation(m.T,m.Z,m.alongZ);
        out = std::move(m);
        return true;
    } catch (const std::exception& e) {
        return err = std::string("Cannot read: ") + e.what(), false;
    }
}

bool MotionTable::load(const std::filesystem::path& given, std::string& err) {
    const auto file=neo2p::ioPath(given);
    bool unsupportedMode;
    if (loadF32(file, *this, err, unsupportedMode)) return true;
    if (file.extension() == ".f32" || unsupportedMode) {
        if (err.empty()) err = "Cannot read (does not match accompanying .json): " + file.u8string();
        return false;
    }
    err.clear();  // falling back to the .json: discard any diagnostic from the auxiliary .f32
    std::ifstream in(file, std::ios::binary);
    if (!in) return err = "Cannot read: " + file.u8string(), false;
    try {
        const json j = json::parse(in);
        const std::string format = j.value("format", std::string());
        if (format != kFormat && format != kFormatEarlier) return err = "Invalid format: " + file.u8string(), false;
        MotionTable m;
        m.scanFingerprint=j.value("scan_fingerprint",std::string());
        m.recordingFingerprint=j.value("recording_fingerprint",std::string());
        m.fullPrecision=j.value("full_precision",false);
        m.alongZ = j.at("along_z").get<bool>();
        m.opt.interpolation = motion::parseInterpolation(j.value("interpolation", std::string("bilinear")));
        m.opt.nonrigid = j.at("nonrigid").get<bool>();
        m.opt.block = j.value("block", 128);  // the block asked for; files before 2026-10-25 were all measured with 128
        m.opt.blockH = j.value("block_h", 0), m.opt.blockUm = j.value("block_um", false);  // none before 2026-11-11: square
        if (m.opt.blockH < 0 || m.opt.blockH > 65536) return err = "Invalid block_h: " + file.u8string(), false;
        m.opt.refFrames = j.at("ref_frames").get<int>();
        m.opt.channel = j.at("channel").get<int>();
        m.opt.adZero = j.at("ad_zero").get<double>();
        m.opt.suite2p = j.value("method", std::string("neo2p")) == "suite2p";  // no "method" before 2026-10-25
        // none of these before 2026-10-26 (then: the first frames, 1, 1.15)
        m.opt.spreadRef = j.value("reference", std::string("first")) == "spread";
        m.opt.whiten = j.value("whiten", 1.0), m.opt.smoothSigma = j.value("sigma", 1.15);
        m.opt.passes = j.value("passes", 1);  // none before 2026-10-30: one
        m.opt.maxRigid = j.value("max_rigid", 40), m.opt.maxBlock = j.value("max_block", 6);  // none before 2026-11-09: these
        m.T = j.at("t").get<int>(), m.Z = j.at("z").get<int>();
        for (const json& pj : j.at("planes")) {
            PlaneMotion p;
            p.plane = pj.at("plane").get<int>(), p.width = pj.at("width").get<int>(), p.height = pj.at("height").get<int>();
            p.lane = pj.value("lane", -1), p.channels = pj.value("channels", std::vector<int>());  // none before 2026-10-30: the whole plane
            p.bx = pj.at("bx").get<int>(), p.by = pj.at("by").get<int>(), p.block = pj.at("block").get<int>();
            p.blockH = pj.value("block_h", 0);
            p.cx = floats(pj.at("cx")), p.cy = floats(pj.at("cy"));
            for (const json& e : pj.at("frames")) {
                PlaneMotion::Shift s;
                if (!e.is_null()) {
                    s.ok = true;
                    s.rigid[0] = e.at(0).get<float>(), s.rigid[1] = e.at(1).get<float>();
                    if (e.size() >= 4) s.dx = floats(e.at(2)), s.dy = floats(e.at(3));
                    if (e.size() >= 5) s.good = e.at(4).get<std::vector<uint8_t>>();
                    if (!s.dx.empty() && (s.dx.size() != size_t(p.bx) * size_t(p.by) || s.dy.size() != s.dx.size() ||
                                          (!s.good.empty() && s.good.size() != s.dx.size())))
                        return err = "Block count mismatch: " + file.u8string(), false;
                }
                p.frames.push_back(std::move(s));
            }
            if (p.frames.size() != size_t(m.T) * size_t(m.Z)) return err = "Frame count mismatch: " + file.u8string(), false;
            p.prepareInterpolation(m.T,m.Z,m.alongZ);
            m.planes.push_back(std::move(p));
        }
        *this = std::move(m);
        return true;
    } catch (const std::exception& e) {
        return err = std::string("Cannot read: ") + e.what(), false;
    }
}

bool measure(int plane, int T, int Z, bool alongZ, const MotionOptions& o, const FrameGetter& get,
             motion::ThreadPool& pool, PlaneMotion& out, const std::atomic<bool>& cancel, std::atomic<int>& done,
             std::string& err) {
    std::vector<PlaneMotion> v;
    const bool ok = measureLanes(plane, T, Z, alongZ, o, {{}}, get, pool, v, cancel, done, err);
    out = v.empty() ? PlaneMotion{} : std::move(v[0]);
    return ok;
}

// Frames a thread takes at a time in a pass over every frame (2026-11-22): runs of them, so that a thread's
// reads follow one another in the file and are read ahead (one frame each, the threads' reads were spread over the file).
constexpr int kFrameRun = 16;

bool measureLanes(int plane, int T, int Z, bool alongZ, const MotionOptions& o, const std::vector<std::vector<int>>& lanesIn,
                  const FrameGetter& get, motion::ThreadPool& pool, std::vector<PlaneMotion>& outs, const std::atomic<bool>& cancel,
                  std::atomic<int>& done, std::string& err) {
    const std::vector<std::vector<int>> lanes = lanesIn.empty() ? std::vector<std::vector<int>>{{}} : lanesIn;
    const int L = int(lanes.size());
    outs.assign(size_t(L), PlaneMotion{});
    motion::Options mo;
    mo.nonrigid = o.nonrigid;
    mo.block = o.block, mo.blockH = o.blockH;
    mo.channel = o.channel;
    mo.adZero = o.adZero;
    mo.suite2p = o.suite2p && !alongZ;  // suite2p registers a time series against one reference only
    mo.whiten = o.whiten, mo.smoothSigma = o.smoothSigma;
    mo.maxRigid = o.maxRigid, mo.maxBlock = o.maxBlock;
    std::vector<motion::Options> mos(static_cast<size_t>(L), mo);
    std::vector<std::unique_ptr<motion::PlaneCorrector>> pcs;
    for (int l = 0; l < L; ++l) {
        PlaneMotion& out = outs[size_t(l)];
        out.plane = plane;
        out.lane = lanes[size_t(l)].empty() ? -1 : l;
        out.channels = lanes[size_t(l)];
        out.frames.assign(size_t(T) * size_t(Z), PlaneMotion::Shift{});
        mos[size_t(l)].channels = lanes[size_t(l)];
        pcs.push_back(std::make_unique<motion::PlaneCorrector>(pool));
    }
    auto frame = [&](int t, int z) -> FramePtr {
        auto f = std::make_shared<Frame>();
        if (!get(t, z, *f) || f->width <= 0 || f->height <= 0) return nullptr;
        return f;
    };
    auto setSize = [&](PlaneMotion& out, const Frame& f) {
        if (!out.width) out.width = f.width, out.height = f.height;
    };
    // A trusted result kept in out (the frame shown as it is otherwise); the block grid is the plane's.
    auto keep = [&](PlaneMotion& out, const motion::Result& r, int t, int z) {
        if (!r.ok || !r.trusted) return false;
        PlaneMotion::Shift& s = out.frames[size_t(t) * size_t(Z) + size_t(z)];
        s.ok = true;
        s.rigid[0] = float(r.rigid[0]), s.rigid[1] = float(r.rigid[1]);
        if (r.bx > 0 && !r.dx.empty()) {
            if (!out.bx) out.bx = r.bx, out.by = r.by, out.block = r.block, out.blockH = r.blockH, out.cx = r.cx, out.cy = r.cy;
            s.dx = r.dx, s.dy = r.dy, s.good = r.good;
        }
        return true;
    };
    if (alongZ) {  // each lane, each step against the step before it as corrected (the first stays)
        for (int l = 0; l < L && !cancel; ++l) {
            PlaneMotion& out = outs[size_t(l)];
            motion::PlaneCorrector& pc = *pcs[size_t(l)];
            Frame corrected;
            motion::Result r;
            for (int t = 0; t < T && !cancel; ++t) {
                Frame prev;
                motion::Result last;  // the last step's shift: carried over a step with no clear match,
                bool haveLast = false;  // so the steps after it stay in the same frame of reference
                for (int z = 0; z < Z && !cancel; ++z, done += l == 0 ? 1 : 0) {
                    FramePtr f = frame(t, z);
                    if (!f) continue;
                    setSize(out, *f);
                    bool moved = false;
                    if (prev.width == f->width && prev.height == f->height) {
                        pc.reset(mos[size_t(l)]);
                        pc.setReference(prev);
                        // r: the raw step against the corrected step before, i.e. the step's whole shift; a
                        // change from the step before's beyond maxStepChangePx is taken for a false match.
                        const double lx = haveLast ? last.rigid[0] : 0, ly = haveLast ? last.rigid[1] : 0;
                        const bool got = pc.process(f, corrected, r) && r.ok && r.trusted &&
                                         std::hypot(r.rigid[0] - lx, r.rigid[1] - ly) <= o.maxStepChangePx;
                        moved = got && keep(out, r, t, z);
                        if (moved) last = r, haveLast = true;
                    }
                    if (!moved && haveLast) {
                        r = last;
                        keep(out, r, t, z);
                        motion::applyShifts(pool, *f, r, corrected);
                        moved = true;
                    }
                    prev = moved ? corrected : *f;
                }
            }
        }
    } else {  // each z: a reference from frames spread over the recording (or its first frames' mean), then every frame against it
        const int passes = std::max(1, o.passes);
        for (motion::Options& m : mos) m.refFrames = std::max(1, std::min(o.refFrames, T));
        for (PlaneMotion& out : outs) out.passes.assign(size_t(passes), PlaneMotion::Pass{});
        std::mutex gridMu;
        const int nw = pool.size();
        for (int z = 0; z < Z && !cancel; ++z)
            for (int pass = 0; pass < passes && !cancel; ++pass) {
                // Lane l's frame t as its passes before corrected it (the first pass: as recorded).
                auto laneFrame = [&](const FramePtr& f, int l, int t, motion::ThreadPool& p) -> FramePtr {
                    const PlaneMotion& out = outs[size_t(l)];
                    const PlaneMotion::Shift& sh = out.frames[size_t(t) * size_t(Z) + size_t(z)];
                    if (!f || pass == 0 || !sh.ok) return f;
                    motion::Result was;
                    was.rigid[0] = sh.rigid[0], was.rigid[1] = sh.rigid[1];
                    if (out.bx > 0 && !sh.dx.empty()) was.bx = out.bx, was.by = out.by, was.block = out.block, was.blockH = out.blockH, was.cx = out.cx, was.cy = out.cy, was.dx = sh.dx, was.dy = sh.dy;
                    auto g = std::make_shared<Frame>();
                    motion::applyShifts(p, *f, was, *g);
                    return g;
                };
                auto warpLaneFrame = [&](const Frame& src, int l, int t, motion::ThreadPool& p,
                                         PlaneMotion::Shift& scratch, Frame& dst) -> const Frame& {
                    const PlaneMotion& out = outs[size_t(l)];
                    const PlaneMotion::Shift& sh = out.frames[size_t(t) * size_t(Z) + size_t(z)];
                    if (pass == 0 || !sh.ok) return src;
                    motion::ShiftFieldView v;
                    if (!shiftViewOf(out, t, z, T, Z, false, scratch, v)) return src;
                    const int C = src.channels;
                    const size_t px = size_t(src.width) * size_t(src.height);
                    dst.width = src.width, dst.height = src.height, dst.channels = C;
                    dst.pixels.resize(px * size_t(C));
                    dst.gaps.clear();
                    dst.initInvalid();
                    dst.index = src.index, dst.volume = src.volume, dst.volumePlane = src.volumePlane, dst.path = src.path, dst.beam = src.beam;
                    dst.planeOffsetUm = src.planeOffsetUm, dst.qpcStart = src.qpcStart, dst.qpcEnd = src.qpcEnd;
                    dst.stackStep = src.stackStep, dst.stepVolume = src.stepVolume, dst.stage = src.stage, dst.phaseNs = src.phaseNs;
                    int chsStack[64];
                    std::vector<int> chsHeap;
                    int* chs = chsStack;
                    int nCh = 0;
                    auto pushCh = [&](int c) {
                        if (nCh < 64 && chsHeap.empty()) {
                            chsStack[nCh++] = c;
                        } else {
                            if (chsHeap.empty()) chsHeap.assign(chsStack, chsStack + nCh);
                            chsHeap.push_back(c);
                            chs = chsHeap.data();
                            nCh = int(chsHeap.size());
                        }
                    };
                    const motion::Options& mo = mos[size_t(l)];
                    for (int c : mo.channels)
                        if (c >= 0 && c < C) pushCh(c);
                    if (nCh == 0 && mo.channel >= 0 && mo.channel < C) pushCh(mo.channel);
                    if (nCh == 0)
                        for (int c = 0; c < C; ++c) pushCh(c);
                    if (nCh > 0) motion::applyShiftsChannels(p, src, v, chs, chs, nCh, dst, dst.invalid.data(), dst.invalidRowWords());
                    dst.compactInvalid();
                    return dst;
                };
                for (int l = 0; l < L; ++l) pcs[size_t(l)]->reset(mos[size_t(l)]);
                const auto r0 = std::chrono::steady_clock::now();
                if (spreadReference(o, T, false)) {
                    // suite2p's frames for the reference: min(400, T) of them, evenly spread (nimg_init); each read once for every lane
                    const int n = std::min(400, T);
                    // Read and made ready by the workers (2026-11-26: 0.7 s on one thread for 400 frames of 576 x 576),
                    // then kept in their order, as before.
                    std::vector<std::vector<std::vector<int16_t>>> got(static_cast<size_t>(L), std::vector<std::vector<int16_t>>(static_cast<size_t>(n)));
                    std::vector<std::array<int, 3>> dims(static_cast<size_t>(n), std::array<int, 3>{0, 0, 0});  // W, H, C; W 0: not read
                    std::atomic<int> nextK{0};
                    pool.run(nw, [&](int) {
                        motion::ThreadPool one(1);
                        Frame raw, warped;
                        PlaneMotion::Shift scratchSh;
                        for (int k; !cancel && !pool.failed() && (k = nextK++) < n;) {
                            const int t = int(int64_t(k) * T / n);
                            if (!get(t, z, raw) || raw.width <= 0 || raw.height <= 0) continue;
                            for (int l = 0; l < L; ++l) pcs[size_t(l)]->registrationImage(warpLaneFrame(raw, l, t, one, scratchSh, warped), got[size_t(l)][size_t(k)]);
                            dims[size_t(k)] = {raw.width, raw.height, raw.channels};
                        }
                    });
                    // Canceled while they were read: no reference from those read (a worker's each, not one), out at once
                    if (cancel) continue;
                    std::vector<std::vector<std::vector<int16_t>>> imgs(static_cast<size_t>(L));
                    int W = 0, H = 0, C = 0;
                    for (int k = 0; k < n; ++k)
                        if (dims[size_t(k)][0] > 0) {
                            for (int l = 0; l < L; ++l) imgs[size_t(l)].push_back(std::move(got[size_t(l)][size_t(k)]));
                            W = dims[size_t(k)][0], H = dims[size_t(k)][1], C = dims[size_t(k)][2];
                        }
                    for (int l = 0; l < L; ++l)
                        if (!imgs[size_t(l)].empty()) pcs[size_t(l)]->buildReferenceSuite2p(imgs[size_t(l)], W, H, C);
                } else {
                    motion::Result r;
                    for (int t = 0; t < mos[0].refFrames && !cancel; ++t)
                        if (FramePtr f = frame(t, z))
                            for (int l = 0; l < L; ++l) pcs[size_t(l)]->measure(laneFrame(f, l, t, pool), r);
                }
                std::vector<char> ready(static_cast<size_t>(L), 0);
                bool any = false;
                for (int l = 0; l < L; ++l) {
                    motion::PlaneCorrector& pc = *pcs[size_t(l)];
                    ready[size_t(l)] = pc.hasReference() || pc.buildReferenceNow();
                    if (!ready[size_t(l)]) continue;
                    any = true;
                    PlaneMotion& out = outs[size_t(l)];
                    if (!out.width) out.width = pc.width(), out.height = pc.height();
                    out.refSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - r0).count();
                }
                if (!any) {
                    done += T;
                    continue;
                }
                // The shifts only (2026-10-28): no corrected frame. A frame per thread (faster; each
                // frame against the same reference, so the same as one after another), each with its own pool of one,
                // every lane measured from that one read. A pass after the first adds what it finds left to the shift
                // kept (a block's: to its field, the rigid shift where there was none); a frame it cannot trust keeps
                // the shift it had.
                std::atomic<int> next{0};
                const size_t NS = size_t(L) * size_t(nw);
                std::vector<double> sumR(NS, 0.0), sumB(NS, 0.0);
                std::vector<int> nR(NS, 0);
                pool.run(nw, [&](int w) {
                    motion::ThreadPool one(1);
                    motion::Result m;
                    Frame raw, warped;
                    PlaneMotion::Shift scratchSh;
                    // kFrameRun frames in a row a thread (its reads follow one another in the file)
                    // (shorter for a short recording, each worker some)
                    const int run = std::clamp(T / std::max(1, 4 * nw), 1, kFrameRun);
                    for (int t0; !cancel && !pool.failed() && (t0 = next.fetch_add(run)) < T;)
                    for (int t = t0; t < std::min(T, t0 + run) && !cancel && !pool.failed(); ++t, ++done) {
                        if (!get(t, z, raw) || raw.width <= 0 || raw.height <= 0) continue;
                        for (int l = 0; l < L; ++l) {
                            if (!ready[size_t(l)]) continue;
                            PlaneMotion& out = outs[size_t(l)];
                            if (!pcs[size_t(l)]->measureShared(warpLaneFrame(raw, l, t, one, scratchSh, warped), m, one) || !m.trusted) continue;
                            if (m.bx > 0 && !m.dx.empty()) {
                                std::lock_guard<std::mutex> lk(gridMu);
                                if (!out.bx) out.bx = m.bx, out.by = m.by, out.block = m.block, out.blockH = m.blockH, out.cx = m.cx, out.cy = m.cy;
                            }
                            const size_t si = size_t(l) * size_t(nw) + size_t(w);
                            sumR[si] += std::hypot(m.rigid[0], m.rigid[1]), ++nR[si];
                            for (size_t i = 0; i < m.dx.size(); ++i) sumB[si] += std::hypot(m.dx[i] - m.rigid[0], m.dy[i] - m.rigid[1]) / double(m.dx.size());
                            PlaneMotion::Shift& s = out.frames[size_t(t) * size_t(Z) + size_t(z)];
                            if (pass == 0 || !s.ok) {
                                s.ok = true;
                                s.rigid[0] = float(m.rigid[0]), s.rigid[1] = float(m.rigid[1]);
                                s.dx = m.dx, s.dy = m.dy, s.good = m.good;
                                continue;
                            }
                            if (!m.dx.empty() && s.dx.empty())  // the field so far: the rigid shift everywhere
                                s.dx.assign(m.dx.size(), s.rigid[0]), s.dy.assign(m.dy.size(), s.rigid[1]), s.good.assign(m.dx.size(), 1);
                            for (size_t i = 0; i < s.dx.size(); ++i) {
                                s.dx[i] += i < m.dx.size() ? m.dx[i] : float(m.rigid[0]);
                                s.dy[i] += i < m.dy.size() ? m.dy[i] : float(m.rigid[1]);
                                if (i < s.good.size()) s.good[i] = s.good[i] && i < m.good.size() && m.good[i];
                            }
                            s.rigid[0] += float(m.rigid[0]), s.rigid[1] += float(m.rigid[1]);
                        }
                    }
                });
                for (int l = 0; l < L; ++l) {
                    PlaneMotion::Pass& ps = outs[size_t(l)].passes[size_t(pass)];
                    for (int w = 0; w < nw; ++w) {
                        const size_t si = size_t(l) * size_t(nw) + size_t(w);
                        ps.rigidPx += sumR[si], ps.blockPx += sumB[si], ps.frames += nR[si];
                    }
                }
            }
        for (PlaneMotion& out : outs)
            for (PlaneMotion::Pass& ps : out.passes)  // the sums over every z into means
                if (ps.frames) ps.rigidPx /= ps.frames, ps.blockPx /= ps.frames;
    }
    if (cancel) return err = "Canceled", false;
    for (const PlaneMotion& out : outs)
        if (!out.width) return err = "No frames", false;
    for(auto& out:outs)out.prepareInterpolation(T,Z,alongZ);
    return true;
}

// The stack's frames all the size of the first; false if empty or not.
static bool sameSize(const std::vector<Frame>& st) {
    if (st.empty() || st[0].width <= 0) return false;
    for (const Frame& f : st)
        if (f.width != st[0].width || f.height != st[0].height || f.channels != st[0].channels) return false;
    return true;
}
// The support of a rectangular kernel is separable, including the median's support.
static void expandInvalid(std::vector<Frame>& st, int axis, int radius, motion::ThreadPool& pool) {
    if (!radius || std::none_of(st.begin(), st.end(), [](const Frame& f) { return f.hasInvalid(); })) return;
    const int W = st[0].width, H = st[0].height, C = st[0].channels, Z = int(st.size());
    std::vector<std::vector<uint64_t>> next(st.size());
    const size_t rw = st[0].invalidRowWords();
    for (auto& mask : next) mask.assign(size_t(C) * H * rw, 0);
    pool.run(Z * C * H, [&](int job) {
        const int y = job % H, c = job / H % C, z = job / H / C;
        auto* row = next[z].data() + (size_t(c) * H + y) * rw;
        for (int x = 0; x < W; ++x) {
            const int coord = axis == 0 ? x : axis == 1 ? y : z;
            const int extent = axis == 0 ? W : axis == 1 ? H : Z;
            for (int k = std::max(0, coord - radius); k <= std::min(extent - 1, coord + radius); ++k) {
                if (st[axis == 2 ? k : z].isInvalid(axis == 0 ? k : x, axis == 1 ? k : y, c)) {
                    row[x / 64] |= uint64_t(1) << (x % 64);
                    break;
                }
            }
        }
    });
    for (int z = 0; z < Z; ++z) {
        st[z].invalid.swap(next[z]);
        st[z].compactInvalid();
    }
}

void median3d(std::vector<Frame>& st, const int size[3], motion::ThreadPool& pool, const std::atomic<bool>& cancel) {
    if (cancel || !sameSize(st)) return;
    const int W = st[0].width, H = st[0].height, C = st[0].channels, Z = int(st.size());
    int r[3];
    for (int a = 0; a < 3; ++a) r[a] = (std::max(1, size[a]) | 1) / 2;  // rounded up to odd
    // A singleton axis repeats every sample an odd number of times, which
    // leaves the median unchanged.
    if (W == 1) r[0] = 0;
    if (H == 1) r[1] = 0;
    if (Z == 1) r[2] = 0;
    if (H <= 0 || C <= 0 || (!r[0] && !r[1] && !r[2])) return;
    for (int axis = 0; axis < 3; ++axis) expandInvalid(st, axis, r[axis], pool);
    const size_t count = size_t(2 * r[0] + 1) * size_t(2 * r[1] + 1) * size_t(2 * r[2] + 1);
    constexpr int tileRows = 8;
    const int tiles = (H + tileRows - 1) / tileRows;
    // Only this channel's current and preceding source planes can have been
    // overwritten. Future planes are still original in st. Reuse the ring
    // between channels and finish all rows before advancing to the next z.
    const int ringSize = std::min(Z, r[2] + 1);
    std::vector<std::vector<int16_t>> ring;
    ring.reserve(size_t(ringSize));
    for (int i = 0; i < ringSize && !cancel; ++i) ring.emplace_back(size_t(W) * size_t(H));
    if (cancel) return;
    // Indexed slots belong to jobs, not worker threads. Each slot survives
    // successive planes but is used by only one job in any pool invocation.
    struct HistogramSlot {
        std::vector<uint16_t> small;
        std::vector<size_t> wide;
    };
    const bool useHistogram = count > 27 && (W >= 16 || count > 4095);
    const int jobs = useHistogram ? std::min(tiles, pool.size()) : tiles;
    std::vector<HistogramSlot> histograms(useHistogram ? size_t(jobs) : 0);
    for (int c = 0; c < C && !cancel; ++c) for (int z = 0; z < Z && !cancel; ++z) {
        std::copy_n(st[size_t(z)].channel(c), size_t(W) * size_t(H), ring[size_t(z % ringSize)].data());
        auto plane = [&](int sourceZ) -> const int16_t* {
            return sourceZ <= z ? ring[size_t(sourceZ % ringSize)].data() : st[size_t(sourceZ)].channel(c);
        };
        pool.run(jobs, [&](int job) {
            if (cancel) return;
            auto processTile = [&](int tile) {
                const int yEnd = std::min(H, (tile + 1) * tileRows);
                int16_t* dst = st[size_t(z)].channel(c);
#if defined(NEO2P_VIEW_SSE2)
                if (r[0] == 1 && r[1] == 1 && r[2] == 1 && W >= 10) {
                    // Eight independent 27-sample windows, sorted by a fixed
                    // 32-input bitonic network. Five maximum int16 values pad
                    // the network; even when real samples equal that maximum,
                    // adding them cannot change element 13 of the 27 samples.
                    for (int y = tile * tileRows; y < yEnd && !cancel; ++y) {
                        const int16_t* rows[9];
                        int q = 0;
                        for (int k = -1; k <= 1; ++k) {
                            const int16_t* p = plane(std::clamp(z + k, 0, Z - 1));
                            for (int j = -1; j <= 1; ++j)
                                rows[q++] = p + size_t(std::clamp(y + j, 0, H - 1)) * W;
                        }
                        auto scalar = [&](int x) {
                            int16_t values[27];
                            int n = 0;
                            for (const int16_t* row : rows)
                                for (int i = -1; i <= 1; ++i) values[n++] = row[std::clamp(x + i, 0, W - 1)];
                            std::nth_element(values, values + 13, values + 27);
                            dst[size_t(y) * W + x] = values[13];
                        };
                        scalar(0);
                        int x = 1;
                        for (; x <= W - 9; x += 8) {
                            __m128i values[32];
                            int n = 0;
                            for (const int16_t* row : rows)
                                for (int i = -1; i <= 1; ++i)
                                    values[n++] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + x + i));
                            for (; n < 32; ++n) values[n] = _mm_set1_epi16(32767);
                            for (int width = 2; width <= 32; width *= 2)
                                for (int step = width / 2; step; step /= 2)
                                    for (int a = 0; a < 32; ++a) {
                                        const int b = a ^ step;
                                        if (b <= a) continue;
                                        const __m128i lo = _mm_min_epi16(values[a], values[b]);
                                        const __m128i hi = _mm_max_epi16(values[a], values[b]);
                                        if ((a & width) == 0) values[a] = lo, values[b] = hi;
                                        else values[a] = hi, values[b] = lo;
                                    }
                            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + size_t(y) * W + x), values[13]);
                        }
                        for (; x < W; ++x) scalar(x);
                    }
                    return;
                }
#elif defined(NEO2P_VIEW_NEON)
                if (r[0] == 1 && r[1] == 1 && r[2] == 1 && W >= 10) {
                    // Eight independent 27-sample windows sorted by a 32-input bitonic network on ARM64 NEON,
                    // matching the SSE2 path bit-for-bit.
                    for (int y = tile * tileRows; y < yEnd && !cancel; ++y) {
                        const int16_t* rows[9];
                        int q = 0;
                        for (int k = -1; k <= 1; ++k) {
                            const int16_t* p = plane(std::clamp(z + k, 0, Z - 1));
                            for (int j = -1; j <= 1; ++j)
                                rows[q++] = p + size_t(std::clamp(y + j, 0, H - 1)) * W;
                        }
                        auto scalar = [&](int x) {
                            int16_t values[27];
                            int n = 0;
                            for (const int16_t* row : rows)
                                for (int i = -1; i <= 1; ++i) values[n++] = row[std::clamp(x + i, 0, W - 1)];
                            std::nth_element(values, values + 13, values + 27);
                            dst[size_t(y) * W + x] = values[13];
                        };
                        scalar(0);
                        int x = 1;
                        const int16x8_t pad = vdupq_n_s16(32767);
                        for (; x <= W - 9; x += 8) {
                            int16x8_t values[32];
                            int n = 0;
                            for (const int16_t* row : rows)
                                for (int i = -1; i <= 1; ++i)
                                    values[n++] = vld1q_s16(row + x + i);
                            for (; n < 32; ++n) values[n] = pad;
                            for (int width = 2; width <= 32; width *= 2)
                                for (int step = width / 2; step; step /= 2)
                                    for (int a = 0; a < 32; ++a) {
                                        const int b = a ^ step;
                                        if (b <= a) continue;
                                        const int16x8_t lo = vminq_s16(values[a], values[b]);
                                        const int16x8_t hi = vmaxq_s16(values[a], values[b]);
                                        if ((a & width) == 0) values[a] = lo, values[b] = hi;
                                        else values[a] = hi, values[b] = lo;
                                    }
                            vst1q_s16(dst + size_t(y) * W + x, values[13]);
                        }
                        for (; x < W; ++x) scalar(x);
                    }
                    return;
                }
#endif
                // For narrow rows, selection avoids clearing a large histogram for
                // every row. Keep its buffer bounded for larger neighborhoods.
                if (useHistogram) {
                    auto processHistogram = [&](auto& hist) {
                        if (hist.empty()) hist.resize(65536 + 256);
                        auto* coarse = hist.data() + 65536;
                        // The signed offset gives the histogram the same ordering as int16_t.
                        auto update = [&](int16_t value, bool add) {
                            const unsigned v = unsigned(int(value) + 32768);
                            if (add) { ++hist[v]; ++coarse[v >> 8]; }
                            else { --hist[v]; --coarse[v >> 8]; }
                        };
                        for (int y = tile * tileRows; y < yEnd && !cancel; ++y) {
                            std::fill(hist.begin(), hist.end(), 0);
                            for (int k = -r[2]; k <= r[2]; ++k) {
                                const int16_t* p = plane(std::clamp(z + k, 0, Z - 1));
                                for (int j = -r[1]; j <= r[1]; ++j) {
                                    const int16_t* row = p + size_t(std::clamp(y + j, 0, H - 1)) * W;
                                    for (int i = -r[0]; i <= r[0]; ++i) update(row[std::clamp(i, 0, W - 1)], true);
                                }
                            }
                            for (int x = 0; x < W; ++x) {
                                size_t rank = count / 2;
                                unsigned hi = 0;
                                while (rank >= coarse[hi]) rank -= coarse[hi++];
                                unsigned v = hi << 8;
                                while (rank >= hist[v]) rank -= hist[v++];
                                dst[size_t(y) * W + x] = int16_t(int(v) - 32768);
                                if (x + 1 == W) continue;
                                const int left = std::max(0, x - r[0]);
                                const int right = std::min(W - 1, x + r[0] + 1);
                                for (int k = -r[2]; k <= r[2]; ++k) {
                                    const int16_t* p = plane(std::clamp(z + k, 0, Z - 1));
                                    for (int j = -r[1]; j <= r[1]; ++j) {
                                        const int16_t* row = p + size_t(std::clamp(y + j, 0, H - 1)) * W;
                                        update(row[left], false); update(row[right], true);
                                    }
                                }
                            }
                        }
                    };
                    HistogramSlot& slot = histograms[size_t(job)];
                    if (count <= 65535) processHistogram(slot.small);
                    else processHistogram(slot.wide);
                    return;
                }
                std::vector<int16_t> buf;
                buf.reserve(count);
                for (int y = tile * tileRows; y < yEnd && !cancel; ++y)
                    for (int x = 0; x < W; ++x) {
                        buf.clear();
                        for (int k = -r[2]; k <= r[2]; ++k) {
                            const int16_t* p = plane(std::clamp(z + k, 0, Z - 1));
                            for (int j = -r[1]; j <= r[1]; ++j) {
                                const int16_t* row = p + size_t(std::clamp(y + j, 0, H - 1)) * W;
                                for (int i = -r[0]; i <= r[0]; ++i) buf.push_back(row[std::clamp(x + i, 0, W - 1)]);
                            }
                        }
                        auto mid = buf.begin() + long(buf.size() / 2);
                        std::nth_element(buf.begin(), mid, buf.end());
                        dst[size_t(y) * W + x] = *mid;
                    }
            };
            for (int tile = job; tile < tiles && !cancel; tile += jobs) processTile(tile);
        });
    }
}

void gauss3d(std::vector<Frame>& st, const float sigma[3], motion::ThreadPool& pool, const std::atomic<bool>& cancel) {
    if (cancel || !sameSize(st)) return;
    const int W = st[0].width, H = st[0].height, C = st[0].channels, Z = int(st.size());
    auto kernel = [](float s) {
        std::vector<double> k;
        if (!(s > 0)) return k;
        const int r = std::max(1, int(std::ceil(3 * s)));
        double sum = 0;
        for (int i = -r; i <= r; ++i) k.push_back(std::exp(-0.5 * i * i / (double(s) * s))), sum += k.back();
        for (double& v : k) v /= sum;
        return k;
    };
    const std::vector<double> kx = kernel(sigma[0]), ky = kernel(sigma[1]), kz = kernel(sigma[2]);
    const std::vector<double>* kernels[] = {&kx, &ky, &kz};
    for (int axis = 0; axis < 3; ++axis) {
        const auto& k = *kernels[axis];
        int radius = int(k.size() / 2);
        while (radius && k[k.size() / 2 + radius] == 0) --radius;
        expandInvalid(st, axis, radius, pool);
    }
    static constexpr int tile = 32;  // (static: MSVC does not take a captured constexpr local as an array bound)
    const int rowTiles = (H + 7) / 8, colTiles = (W + tile - 1) / tile;
    if (!kx.empty())
        pool.run(Z * C * rowTiles, [&](int job) {
            if (cancel) return;
            const int t = job % rowTiles, z = (job / rowTiles) % Z, c = job / rowTiles / Z;
            int16_t* p = st[size_t(z)].channel(c);
            const int r = int(kx.size() / 2);
            std::vector<int16_t> in(size_t(W) + size_t(r) * 2);
            for (int y = t * 8; y < std::min(H, (t + 1) * 8) && !cancel; ++y) {
                int16_t* row = p + size_t(y) * W;
                std::fill_n(in.data(), r, row[0]);
                std::copy_n(row, W, in.data() + r);
                std::fill_n(in.data() + size_t(r) + W, r, row[W - 1]);
                for (int x0 = 0; x0 < W; x0 += tile) {
                    const int n = std::min(tile, W - x0);
                    double sum[tile] = {};
                    for (int j = 0; j < int(kx.size()); ++j)
                        for (int x = 0; x < n; ++x)
                            sum[x] += kx[size_t(j)] * in[size_t(x0) + size_t(x) + size_t(j)];
                    roundToInt16Batch(sum, row + x0, n);
                }
            }
        });
    if (!ky.empty() && !cancel)
        pool.run(Z * C * colTiles, [&](int job) {
            if (cancel) return;
            const int t = job % colTiles, z = (job / colTiles) % Z, c = job / colTiles / Z;
            const int x0 = t * tile, n = std::min(tile, W - x0), r = int(ky.size() / 2);
            int16_t* p = st[size_t(z)].channel(c);
            const int ringSize = std::min(H, r + 1);
            if (ringSize <= 0) return;
            std::vector<int16_t> in(size_t(ringSize) * n);
            for (int y = 0; y < H && !cancel; ++y) {
                std::copy_n(p + size_t(y) * W + x0, n, in.data() + size_t(y % ringSize) * n);
                if (cancel) break;
                double sum[tile] = {};
                for (int j = -r; j <= r; ++j) {
                    const int sourceY = std::clamp(y + j, 0, H - 1);
                    const int16_t* row = sourceY <= y ? in.data() + size_t(sourceY % ringSize) * n
                                                       : p + size_t(sourceY) * W + x0;
                    for (int x = 0; x < n; ++x) sum[x] += ky[size_t(j + r)] * row[x];
                }
                roundToInt16Batch(sum, p + size_t(y) * W + x0, n);
            }
        });
    if (!kz.empty() && Z > 1 && !cancel)
        pool.run(rowTiles * C * colTiles, [&](int job) {
            if (cancel) return;
            const int t = job % colTiles, yt = (job / colTiles) % rowTiles, c = job / colTiles / rowTiles;
            const int x0 = t * tile, n = std::min(tile, W - x0), r = int(kz.size() / 2);
            const int ringSize = std::min(Z, r + 1);
            std::vector<int16_t> in(size_t(ringSize) * n);
            for (int y = yt * 8; y < std::min(H, (yt + 1) * 8) && !cancel; ++y) {
                const size_t offset = size_t(y) * W + x0;
                for (int z = 0; z < Z && !cancel; ++z) {
                    std::copy_n(st[size_t(z)].channel(c) + offset, n, in.data() + size_t(z % ringSize) * n);
                    if (cancel) break;
                    double sum[tile] = {};
                    for (int j = -r; j <= r; ++j) {
                        const int sourceZ = std::clamp(z + j, 0, Z - 1);
                        const int16_t* row = sourceZ <= z ? in.data() + size_t(sourceZ % ringSize) * n
                                                           : st[size_t(sourceZ)].channel(c) + offset;
                        for (int x = 0; x < n; ++x) sum[x] += kz[size_t(j + r)] * row[x];
                    }
                    int16_t* dst = st[size_t(z)].channel(c) + offset;
                    roundToInt16Batch(sum, dst, n);
                }
            }
        });
}

void project(const std::vector<Frame>& st, int mode, Frame& out) {
    if (!sameSize(st)) return;
    const size_t n = st[0].pixels.size();
    out = st[0];
    if (std::any_of(st.begin(), st.end(), [](const Frame& f) { return f.hasInvalid(); })) {
        out.initInvalid();
        const size_t px = size_t(out.width) * out.height;
        for (int c = 0; c < out.channels; ++c)
            for (size_t i = 0; i < px; ++i) {
                double sum = 0, sq = 0;
                int count = 0, mx = INT16_MIN;
                for (const Frame& f : st)
                    if (f.isValidIdx(i, c)) {
                        const int v = f.channel(c)[i];
                        sum += v;
                        sq += double(v) * v;
                        mx = std::max(mx, v);
                        ++count;
                    }
                double value = 0;
                if (!count)
                    out.markInvalid(i, c);
                else if (mode == 2)
                    value = mx;
                else if (mode != 3)
                    value = sum / count;
                else if (count > 1)
                    value = std::sqrt(std::max(0., (sq - sum * sum / count) / (count - 1)));
                out.channel(c)[i] = roundToInt16(value);
            }
        out.compactInvalid();
        return;
    }
    if (mode == 3) {  // the standard deviation (n - 1; 2026-10-29)
        const double k = double(st.size());
        std::vector<double> s(n, 0.0), q(n, 0.0);
        for (const Frame& f : st)
            for (size_t i = 0; i < n; ++i) s[i] += f.pixels[i], q[i] += double(f.pixels[i]) * f.pixels[i];
        for (size_t i = 0; i < n; ++i) out.pixels[i] = roundToInt16(k > 1 ? std::sqrt(std::max(0.0, (q[i] - s[i] * s[i] / k) / (k - 1))) : 0.0);
        return;
    }
    if (mode == 2) {
        for (size_t z = 1; z < st.size(); ++z)
            for (size_t i = 0; i < n; ++i) out.pixels[i] = std::max(out.pixels[i], st[z].pixels[i]);
    } else {
        constexpr size_t tile = 1024;
        for (size_t base = 0; base < n; base += tile) {
            const size_t len = std::min(tile, n - base);
            double mean[tile];
            if (st.size() <= 65536) {
                int32_t acc[tile] = {};
                for (const Frame& f : st)
                    for (size_t i = 0; i < len; ++i) acc[i] += f.pixels[base + i];
                for (size_t i = 0; i < len; ++i) mean[i] = double(acc[i]) / double(st.size());
            } else {
                double acc[tile] = {};
                for (const Frame& f : st)
                    for (size_t i = 0; i < len; ++i) acc[i] += f.pixels[base + i];
                for (size_t i = 0; i < len; ++i) mean[i] = acc[i] / double(st.size());
            }
            roundToInt16Batch(mean, out.pixels.data() + base, int(len));
        }
    }
}

}  // namespace neo2p::core::vproc
