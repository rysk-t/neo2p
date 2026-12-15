// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The viewer's processing of what it shows:
//
//   motion correction  measured from a recording's frames, per plane (path): a time series frame by
//                      frame against a reference (from frames spread over it; before 2026-10-26 the
//                      mean of its first frames), a Z stack step by step
//                      against the step before it as corrected. Rigid or nonrigid (motion_correct.h).
//                      Kept as the parameters that reproduce it (the rigid shift and the blocks'
//                      shifts per frame), in <name>_motion.json beside the recording; applied when shown.
//   3D filters         on a Z stack (x, y in pixels, z in steps): a median over sx x sy x sz voxels and
//                      a Gaussian with sigmas (sx, sy, sz).
#pragma once

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include "day_align.h"
#include "frame.h"
#include "motion_correct.h"

namespace neo2p::core::vproc {

struct MotionOptions {
    bool nonrigid = true;
    int block = 128;     // nonrigid: the blocks' side (px; motion::Options::block, 32 / 64 / 128 / 256 offered)
    // The blocks' side along y when it is not block (motion::Options::blockH; 0: square), and whether the two were
    // made from the recording's pixel size (setBlock: about square on the sample). The window and
    // --mc-block-um set them; `block` stays the side along x, which is all an older viewer reads.
    int blockH = 0;
    bool blockUm = false;
    // block and blockH from the side chosen and the pixel size (um; byUm false or a size <= 0: square).
    void setBlock(int side, bool byUm, double umX, double umY) {
        int bw = side, bh = side;
        if (byUm) motion::blockShape(side, umX, umY, bw, bh);
        block = bw, blockH = bh == bw ? 0 : bh, blockUm = blockH > 0;  // (square after all: not marked)
    }
    int side() const { return std::max(block, blockH); }  // the side chosen (the longer one)
    std::string blockPx() const { return blockH > 0 ? std::to_string(block) + " x " + std::to_string(blockH) : std::to_string(block); }
    int refFrames = 50;  // a time series without spreadRef: the first frames averaged into the reference
    int channel = -1;    // the channel registered (0-based); -1 = all of them summed
    double adZero = 8192;
    // Along Z: a step whose rigid shift is more than this (px) from the step before it is taken for a
    // false match (neighbouring steps hardly move sideways) and gets the step before's shift.
    double maxStepChangePx = 4;
    // A time series measured as suite2p 1.1 does it (motion::Options::suite2p, its reference from min(400, T)
    // frames spread over the recording; for comparing). Z stacks as above.
    bool suite2p = false;
    // The correlation's whitening and smoothing (motion::Options::whiten, smoothSigma; --mc-whiten /
    // --mc-sigma, for comparing, 2026-10-26). smoothSigma 3 since 2026-10-26 (1.15 before; motion::Options).
    double whiten = 1, smoothSigma = 3;
    // A time series longer than refFrames: the reference from frames spread over the recording, as suite2p
    // picks and refines it (motion::PlaneCorrector::buildReferenceSuite2p over min(400, T) of them), not the
    // first refFrames (the first frames' mean drifts away from the rest of a long recording;
    // --mc-ref first for the old one). Not on a shorter one: the first refFrames are all of it, and suite2p's
    // last round averages only the better half (3 frames: 2, and the third left uncorrected). Always for suite2p.
    bool spreadRef = true;
    // A time series measured this many times (motion seemed to be left): each pass after the first
    // makes its reference from the frames as corrected so far and adds what is left of each frame's shift. Not along Z.
    int passes = 1;
    // How far the shifts are searched (px; motion::Options::maxRigid / maxBlock; changeable): the rigid
    // shift within +-maxRigid, each block within +-maxBlock of it. A frame moved further is not measured right: mostly
    // left uncorrected (no clear peak), sometimes moved by the shift on the search's edge. The measurement
    // caps them (the rigid window's half less 2: 254 on 512 px; a block's half less 2).
    // Not for suite2p's measurement of a time series (its own: 10 % of the smaller side, +-5).
    int maxRigid = 40, maxBlock = 6;
    motion::Interpolation interpolation = motion::Interpolation::Bilinear;
    static constexpr int kMaxRigidLimit = 250, kMaxBlockLimit = 60;  // the most the window and --mc-max-* accept
};
// Whether a time series of T frames gets the spread reference (MotionOptions::spreadRef).
inline bool spreadReference(const MotionOptions& o, int T, bool alongZ) {
    return !alongZ && (o.suite2p || (o.spreadRef && T > o.refFrames));
}
// Interpolation is chosen when applying the shifts, not when measuring them.
inline bool sameMotionMeasurement(const MotionOptions& a, const MotionOptions& b, int T) {
    return a.nonrigid == b.nonrigid && a.refFrames == b.refFrames && a.channel == b.channel &&
           a.adZero == b.adZero && a.suite2p == b.suite2p && a.whiten == b.whiten &&
           a.smoothSigma == b.smoothSigma && a.passes == b.passes && a.maxRigid == b.maxRigid &&
           a.maxBlock == b.maxBlock && spreadReference(a, T, false) == spreadReference(b, T, false) &&
           (!b.nonrigid || (a.block == b.block && a.blockH == b.blockH));
}

// One plane's shifts, frame by frame ([t * Z + z]). A frame with ok false was not measured, or had no clear correlation
// peak (motion::Options::minZRigid: a frame without light, or one blurred mid-motion); it is corrected by its neighbours'
// shifts put in (shiftAt, 2026-11-28), shown as it is only when its line has no measured frame.
struct PlaneMotion {
    int plane = 0, width = 0, height = 0;
    // Its lane (time-multiplex's delayed image moves apart from the direct one, 2 px at the median on a
    // 2026-10-29 recording; it is another plane): -1 the whole plane; else 0 direct / 1 delayed, measured on `channels`
    // (summed) and applied to them alone.
    int lane = -1;
    std::vector<int> channels;
    int bx = 0, by = 0, block = 0;  // the blocks (nonrigid): bx x by, block px (along x), centres cx / cy
    int blockH = 0;                 // a block's side along y (0 in a file from before 2026-11-11: block)
    std::vector<float> cx, cy;
    struct Shift {
        bool ok = false;
        float rigid[2] = {0, 0};   // px
        std::vector<float> dx, dy;  // by x bx, row-major (nonrigid)
        std::vector<uint8_t> good;  // each block measured alone (else pooled with its neighbours; before 2026-10-25 evening: the median); empty: not kept
    };
    std::vector<Shift> frames;
    // Build after measuring/loading, before sharing. Rebuild after changing frames' ok flags.
    void prepareInterpolation(int T, int Z, bool alongZ);
    bool shiftAvailable(int t, int z, int T, int Z, bool alongZ) const;
private:
    int indexT_ = 0, indexZ_ = 0;
    bool indexAlongZ_ = false;
    std::vector<int> previous_, next_;
    void neighbours(int t,int z,int T,int Z,bool alongZ,int& a,int& b) const;
public:
    // Time-series interpolation can fill gaps only when this lane has
    // at least one trusted measured shift.
    bool hasMeasuredShift() const {
        return std::any_of(frames.begin(),frames.end(),[](const Shift& s){return s.ok;});
    }
    bool coversChannel(int channel) const {
        return channels.empty()||std::find(channels.begin(),channels.end(),channel)!=channels.end();
    }
    double refSeconds = 0;  // building the reference(s) took (a time series; not saved)
    // Each pass's shifts measured (a time series; not saved): the frames' mean rigid shift and their blocks' mean
    // shift beyond it (px), the frames trusted. After the first: what was left.
    struct Pass {
        double rigidPx = 0, blockPx = 0;
        int frames = 0;
    };
    std::vector<Pass> passes;

    // Frame (t, z)'s shift (frames: T x Z), measured, or for a frame not measured (ok false) the shifts of the nearest
    // measured frames before and after it along time (along Z when alongZ: a stack's steps) put in linearly, rigid and
    // block by block (frames left uncorrected mid-motion; one side only: that side's). False when its
    // line has no measured frame. interpolated: whether it was put in.
    bool shiftAt(int t, int z, int T, int Z, bool alongZ, Shift& out, bool* interpolated = nullptr) const;
};

struct MotionTable {
    std::string scanFingerprint;  // empty: legacy raw coordinates
    // Optional identity of the recording/session to which this table was
    // applied. Old caches omit it; unreferenced root aliases need evidence.
    std::string recordingFingerprint;
    bool fullPrecision=false; // exact encoding (also used by run provenance)
    bool alongZ = false;  // false: frames over time against a reference; true: steps against the one before
    MotionOptions opt;
    int T = 1, Z = 1;
    std::vector<PlaneMotion> planes;

    // Plane s's (lane: that lane's, else its first).
    const PlaneMotion* plane(int s, int lane = -1) const;
    // Whether a selected time-series channel has any measured shift to
    // apply (including interpolation at other times). Diagnostics only.
    bool hasMeasuredShift(int path,int channel) const;
    bool validateGeometry(int t,int z,std::string& err)const;
    bool validateChannel(int path, int channel, int width, int height, std::string& err, bool requireMeasured=true) const;
    bool spreadReference() const { return vproc::spreadReference(opt, T, alongZ); }
    // f corrected into out (each lane's channels by that lane's shifts); false (out untouched) when the frame has no shift.
    bool apply(int s, int t, int z, const Frame& f, Frame& out, motion::ThreadPool& pool) const;
    bool applyMask(int s, int t, int z, const Frame& f, Frame& out, uint64_t channelMask, motion::ThreadPool& pool) const;
    bool applyFloat(int s,int channel,int t,int z,int W,int H,const float* f,float* out,
                    uint8_t* support=nullptr,const uint8_t* sourceSupport=nullptr,motion::ThreadPool* pool=nullptr) const;
    bool shiftForLane(int s,int channel,int t,int z,int W,int H,motion::Result& r,bool* measured=nullptr) const;
    // forcePrecision preserves the applied float shifts in result provenance
    // without changing the historical encoding of recording caches.
    // recordingId, if known, stamps the recording actually processed.
    bool save(const std::filesystem::path& file, std::string& err, bool forcePrecision=false,
              const std::string& recordingId={}) const;
    bool load(const std::filesystem::path& file, std::string& err);
};

// Shared warning for a time series in which motion cannot be applied.
// channel < 0 describes the entire path.
std::string noMeasuredMotionWarning(int path,int channel);

// A frame of the recording (one plane): false if it is not in the files.
using FrameGetter = std::function<bool(int t, int z, Frame& f)>;

// The measurement's options for o (alongZ: a Z stack's steps; T: a time series' frames, for refFrames).
motion::Options motionOptions(const MotionOptions& o, bool alongZ, int T);

// pc (reset with motionOptions(o, false, T)) given the reference of a time series' frames at Z step z, as measure()
// makes it: from frames spread over the recording (spreadReference) or its first refFrames. False if none (no frame
// came, or cancelled).
bool timeReference(motion::PlaneCorrector& pc, const MotionOptions& o, int T, int z,
                   const std::function<FramePtr(int t, int z)>& frame, const std::atomic<bool>& cancel);

// One plane measured (MotionTable::alongZ chooses how). done counts the frames measured; false + err
// when cancelled or no frame came.
bool measure(int plane, int T, int Z, bool alongZ, const MotionOptions& o, const FrameGetter& get,
             motion::ThreadPool& pool, PlaneMotion& out, const std::atomic<bool>& cancel, std::atomic<int>& done,
             std::string& err);
// The same for each of its lanes (each a list of the channels it has; one empty: the whole plane), every frame read
// once for all of them: out[k] the lane k's (lane k, those channels), or the whole plane's for an empty one.
bool measureLanes(int plane, int T, int Z, bool alongZ, const MotionOptions& o, const std::vector<std::vector<int>>& lanes,
                  const FrameGetter& get, motion::ThreadPool& pool, std::vector<PlaneMotion>& out, const std::atomic<bool>& cancel,
                  std::atomic<int>& done, std::string& err);

// Alignment to another day's recording (the same cells across days; dayalign::align since 2026-11-16,
// PatchWarp's port before): per plane, the reference day's summary images (the mean and the max over time, its channels
// summed, motion-corrected when its <name>_motion.json is there; a single image: that image alone) and this day's (the
// same, with this day's motion correction) aligned. Kept in <name>_align.json beside the recording (the reference's
// path only as a label: the transform is all that is needed; format kAlignFormat, not the earlier viewer's format
// of PatchWarp's warps), applied after the motion correction when shown or exported: each frame resampled
// into the reference day's pixels (no sample: 0). The same pixel count as the reference, per plane.
struct PlaneAlign {
    int plane = 0;
    dayalign::Result r;
    dayalign::Map map;  // made from r (makeMap)
};
struct AlignTable {
    std::string scanFingerprint;  // coordinates of the moving day
    std::string referenceFingerprint;
    std::string reference;          // the reference recording as chosen (UTF-8 path)
    std::vector<std::string> types;  // the summary images used ("mean", "max")
    std::vector<PlaneAlign> planes;
    const PlaneAlign* plane(int s) const;
    // f (this day's plane s) into out in the reference day's pixels; false (out untouched) when s is not aligned.
    bool apply(int s, const Frame& f, Frame& out, motion::ThreadPool& pool) const;
    bool save(const std::filesystem::path& file, std::string& err) const;
    bool load(const std::filesystem::path& file, std::string& err);
};

// 3D filters on a stack (index = z), every channel, edges repeated. Median: sizes rounded up to odd,
// 1 = not along that axis. Gaussian: sigmas, 0 = not along that axis (kernel +-3 sigma).
void median3d(std::vector<Frame>& stack, const int size[3], motion::ThreadPool& pool, const std::atomic<bool>& cancel);
void gauss3d(std::vector<Frame>& stack, const float sigma[3], motion::ThreadPool& pool, const std::atomic<bool>& cancel);

// The mean (mode 1), the maximum (2) or the standard deviation (3, n - 1) of a stack, each channel.
void project(const std::vector<Frame>& stack, int mode, Frame& out);

}  // namespace neo2p::core::vproc
