// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// Processing over a whole recording (recording.h), as the viewer does it and the neo2p tool: the motion
// correction and 3D filters applied to its frames (view_process.h), projections, the summary images and the
// alignment to another day, the ROIs' traces, and the Export to TIFF (exportTiff).
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "frame.h"
#include "mosaic.h"
#include "recording.h"
#include "roi.h"
#include "view_process.h"
#include "view_scan.h"

namespace neo2p::core::vproc {

// What the viewer applies to the frames it shows (; view_process.h): the motion
// correction (its table, when on; not on the tiles' canvas) and, on Z stacks, the 3D filters.
struct ViewProc {
    std::shared_ptr<const MotionTable> motion;
    bool median = false, gauss = false;
    int size[3] = {3, 3, 3};
    float sigma[3] = {1, 1, 1};
    std::shared_ptr<const ViewScan> scan;
    bool filters() const { return median || gauss; }
    std::string key() const;  // for the caches
};

// Plane s's steps at time t with p applied (each frame corrected, then the filters across Z), up to
// the first step not in the files; onFrame(z) after each is read. Empty when cancelled.
std::vector<Frame> processedStack(const Recording& rec, const Mosaic* mosaic, int t, int s, const ViewProc& p,
                                  motion::ThreadPool& pool, const std::atomic<bool>& cancel,
                                  const std::function<void(int)>& onFrame = nullptr);

// Projections (modes: 1 the mean, 2 the maximum, 3 the standard deviation, n - 1), over time (at z) or
// over Z (at t), every signal channel, [signal][y][x] each, those asked (want: mean, std, max; the others left empty) in
// one pass over the frames in the files (filled blocks left out), each frame motion-corrected first by m when given (by
// its plane's shifts). Sums in double, less the AD zero. Stops early when *cancel is set; *progress counts the frames
// done. Max over time is taken of each pixel's median of kMaxMedian frames in a row (the maximum of single frames is
// mostly shot noise); fewer when there are fewer (odd), none over Z.
constexpr int kMaxMedian = 5;
int maxMedian(int frames, bool overT);
struct Projections {
    std::vector<float> mean, std, max;
    std::vector<uint8_t> invalid; // [signal][pixel], empty when all pixels have observations
    // Float-only transports (projection cache and TIFF staging) encode missing samples as NaN.
    void encodeMissing(std::vector<float>& v) const {
        for (size_t i = 0; i < invalid.size(); ++i)
            if (invalid[i]) v[i] = std::numeric_limits<float>::quiet_NaN();
    }
    std::vector<float> takeForDisplay(int mode) {
        auto v = std::move(of(mode));
        encodeMissing(v);
        return v;
    }
    std::vector<float>& of(int mode) { return mode == 1 ? mean : mode == 3 ? std : max; }
};
const char* projName(int mode);  // "mean", "std", "max"
// maxFrames: over time, at most this many frames, spread evenly over the recording (frame k of n is recording frame
// k * T / n); 0 or T and more: every frame. Max's median is then of frames in a row among those taken.
Projections projectAll(const Recording& r, bool overT, int t, int z, const bool want[3], const MotionTable* m,
                       const std::atomic<bool>* cancel, std::atomic<int>* progress, int maxFrames = 0, const ViewScan* scan = nullptr);
// Per-call controls and observations for the projection regression tests and benchmark.
struct ProjectionTestOptions {
    int batchLimit = 0; // 1 forces the sequential reference, >=2 also enables small images
    int failDecodeAt = -1, failReduceSetupAt = -1, stopAt = -1;
    int batchSize = 0, threads = 0, resumedAt = -1;
    size_t slotBytes = 0;
    std::array<size_t, 3> scratchCapacity{}; // element capacities (pixels, invalid words, gap words)
    bool trackProgress = false;
    std::vector<int> committed;
};
// A null table tests the raw reader; batchLimit=1 forces its serial fallback.
Projections projectAllForTest(const Recording& r, bool overT, int t, int z, const bool want[3], const MotionTable* m,
                              const std::atomic<bool>* cancel, std::atomic<int>* progress, int maxFrames, ProjectionTestOptions& options,const ViewScan* scan=nullptr);
Projections projectAllForTest(const Recording& r, bool overT, int t, int z, const bool want[3], const MotionTable& m,
                              const std::atomic<bool>* cancel, std::atomic<int>* progress, int maxFrames, ProjectionTestOptions& options);
// How many frames a projection takes (projectAll's maxFrames): all over Z.
inline int projFrames(const Recording& r, bool overT, int maxFrames) {
    return !overT ? r.Z : maxFrames > 0 ? std::min(r.T, maxFrames) : r.T;
}

// project() with each frame motion-corrected first (by its plane's shifts): [signal][y][x].
std::vector<float> projectCorrected(const Recording& r, bool overT, int t, int z, int mode, const MotionTable& m,
                                    const std::atomic<bool>* cancel, std::atomic<int>* progress);

// Each pixel's least value over every t and Z of r (Subtract pixel min, for the TIFF export): [signal (plane x AD
// channel)][y * W + x], as neo2p takes the values (valueOf, at most 32767 as planeFrame's); filled blocks left out,
// and 0 in the rig's recordings (no data; a value in another software's: DCIMG, ND2, TIFF); 0 where a pixel never had a
// value. Empty when cancelled. progress: t * Z + z done.
using PixelMin = std::vector<std::vector<uint16_t>>;
PixelMin recordingPixelMin(const Recording& r, const std::atomic<bool>* cancel, std::atomic<int>* progress);

// f (plane s of r, as planeFrame gives it) less each pixel's least value: F - Fmin (keepZero: the AD zero put back,
// so that 0 V stays where it was); false (f as it was) when m is not of these frames' size.
bool subtractPixelMin(const Recording& r, const PixelMin& m, int s, Frame& f, bool keepZero);

// Recording r's summary images for the alignment to another day (AlignTable): per plane, the mean over time of
// its frames and, with `max`, the maximum of their 50-frame means (a max projection of the movie
// downsampled by 50: the max of single frames is mostly noise; 2026-10-26), motion-corrected by m when given, the AD
// channels summed less the AD zero: [plane][type] -> H x W. One pass; progress: the frames read.
std::vector<std::vector<std::vector<double>>> summaryImages(const Recording& r, const MotionTable* m, bool max,
                                                            const std::atomic<bool>* cancel, std::atomic<int>* progress, const ViewScan* scan = nullptr);

// The recording `rec` (with its motion correction m) aligned to the reference day's recording or image `refPath`
// (its own <name>_motion.json used when there): every plane both have at the same size (else named in `note`).
// Time series and single images only. mine / theirs: the summary images used (for the overlay); imagesOnly: the means
// alone, nothing aligned (the overlay of a table read from its file).
bool alignToReference(const Recording& rec, const MotionTable* m, const std::filesystem::path& refPath, AlignTable& out,
                      std::vector<std::vector<std::vector<double>>>& mine, std::vector<std::vector<std::vector<double>>>& theirs,
                      std::string& note, std::string& err, const std::atomic<bool>* cancel, std::atomic<int>* progress,
                      bool imagesOnly = false, const ViewScan* scan = nullptr, const AlignTable* expected = nullptr);

// A ROI's trace (as the acquisition software): its mean per channel minus the AD zero, one per
// frame (or step); NaN where the frame is not there or the ROI has no pixel.
struct RoiTrace {
    std::vector<float> v[kMaxChannels], np[kMaxChannels];  // np: its neuropil ring's (the window's RoiTracer; empty from roiTraces);
};
using RoiMasks = std::vector<std::pair<Roi, std::vector<uint32_t>>>;  // each ROI and its pixels (roiMask)
struct RoiTraceItem {
    int id = 0, plane = 0;
    std::string key;  // trace cache key for the ROI and neuropil masks
    std::vector<uint32_t> idx, np;
    int plane2 = -1;  // denominator plane for a ratio, -1 for an intensity trace
    double ratioZero = 0;  // AD zero plus the configured ratio offset
};
void roiTraces(const Recording& r, bool alongT, int fixed, const std::vector<RoiTraceItem>& items, const MotionTable* m, const AlignTable* al,
               const std::atomic<bool>& cancel, std::atomic<int>* progress, std::map<int, RoiTrace>& out);

// The ROIs' traces over recording r: along time at Z step `fixed`, or along Z at time `fixed`
// (alongT false); each frame motion-corrected first with m when given (as shown motion-corrected), then aligned to
// the reference day with al when given (shown aligned to the reference). progress: frames (steps) done; stops early on cancel.
void roiTraces(const Recording& r, bool alongT, int fixed, const RoiMasks& masks, const MotionTable* m, const AlignTable* al,
               const std::atomic<bool>& cancel, std::atomic<int>* progress, std::map<int, RoiTrace>& out);

// A plane's pages in the TIFF (exportTiff), lane by lane: time-multiplex (session.json's detectors), the
// direct channels then the delayed ones, each by PMT, when every PMT has both; else one lane of every
// AD channel.
std::vector<std::vector<int>> exportLanes(const Recording& r, int C);

// The motion correction's lanes (measureLanes; the delayed image moves apart from the direct one): time-multiplex, the
// direct channels and the delayed ones (exportLanes); else one of the whole plane.
std::vector<std::vector<int>> motionLanes(const Recording& r);

// The size for square pixels (Export's Interp x / y): aspect 1 (x interpolated) the width with x's pixels as large as y's, 2
// (y) the height with y's as large as x's; 0 as it is. ux, uy: the pixel size along x and y, then.
void squareSize(int aspect, int W, int H, double umX, double umY, int& w, int& h, double& ux, double& uy);
// f's channels at w x h (one axis at a time; the gap mask dropped: the pixels moved).
Frame resampleFrame(const Frame& f, int w, int h);

// The projections of several export files (ExportOptions::projBatch) made together: one pass gives every mode of the
// batch, kept in memory until each file has taken its own.
struct ProjectionShare {
    std::mutex lock;
    struct Held {
        Projections p;
        int left = 0;  // the modes not taken yet
    };
    std::map<std::string, Held> held;
};

// What the Export to TIFF writes: chosen in the Export block alone (or --export's
// options), never taken from what is shown.
struct ExportOptions {
    std::vector<int> planes;      // the paths written
    ViewProc proc;                // the motion correction (not on the tiles' canvas), the 3D filters (Z stacks)
    // Aligned to the reference day (AlignTable; time series, after the motion correction, before a projection's
    // write: on the projection)
    std::shared_ptr<const AlignTable> align;
    int projMode = 0;             // 0 none, 1 mean, 2 max, 3 std (n - 1; written as it is, without the AD zero taken off)
    bool projOverZ = false;       // over Z at every t, else over time at every Z
    // The projections written with this one (Mean / Std / Max each to its own file): made together in one pass (the files
    // share projShare, made by the caller).
    std::vector<int> projBatch;
    std::shared_ptr<ProjectionShare> projShare;
    int aspect = 0;               // square pixels: 1 x interpolated, 2 y; 0 as recorded (squareSize; Export's Interp x / y)
    bool subtractOffset = false;  // int16 with the AD zero taken off
    // Subtract pixel min: each pixel's least value over the recording (recordingPixelMin) taken off every page (F - Fmin,
    // uint16, below 0 as 0; the AD zero with it, so subtractOffset does not go with it; not on a Std nor on tilings).
    // Null: off.
    std::shared_ptr<const PixelMin> pixelMin;
    // What was applied, for the note's tooltip and --export's OUT.txt.
    std::string describe(const Recording& r) const;
    // The default file name's ending.
    std::wstring suffix(const Recording& r) const;
};

// exportTiff's progress: the pages written; for projections, the frames read (in those done, in the one
// being made).
struct ExportProgress {
    std::atomic<int> pages{0}, read{0}, reading{0};
    int missing = 0;  // at the end: the frames written as zeros (filled blocks), listed in <file>_missing.csv
};

// As an ImageJ hyperstack (the Export to TIFF and --export): uint16, the raw AD values
// (subtractOffset: int16 with the AD zero taken off, 0 V = 0, as the acquisition software's tiff_subtract_offset;
// 2026-10-25), the um scale. Channels = the paths x every AD channel; every t and Z, or a projection (mean
// / max) over time at every Z or over Z at every t (2026-10-25; before, the one at the t or Z shown).
// Time-multiplex (2026-10-25, as the acquisition software's TIFF): channels = the PMTs, slices = each path direct then
// delayed. The tiles' canvas when `mosaic` is given (at its size). The motion correction (2026-10-23)
// moves each frame before a projection; the 3D filters go on each time's steps, then the projection over
// Z (none over time). A cancelled file is removed.
bool exportTiff(const Recording& rec, const Mosaic* mosaic, const ExportOptions& o, const std::filesystem::path& path,
                const std::atomic<bool>& cancel, ExportProgress& prog, std::string& err);

// exportTiff's work, as ExportProgress counts it (pages + frames read).
int exportWork(const Recording& rec, const Mosaic* mosaic, const ExportOptions& o);

}  // namespace neo2p::core::vproc
