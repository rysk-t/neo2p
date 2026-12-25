// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
// Parts ported from suite2p 1.1 (https://github.com/MouseLand/suite2p), Copyright (C) 2023 Howard Hughes Medical Institute, Authored by Carsen Stringer and Marius Pachitariu; GPL-3.0: suite2p's bin size,
// enhanced mean image and registered binary (as pipeline.cpp). Modified: translated to C++ for neo2p (2026).

// The viewer's signal extraction (suite2p's run_s2p in the viewer, its own window): a recording's
// planes, each through suite2p 1.1's steps as neo2p ported them (s2p_detect / s2p_extract / s2p_cells):
//
//   one read          every plane's motion-corrected signal (the caller's Source) binned as suite2p bins it
//                     (max(1, T / nbinned, round(tau * fs)) frames a bin, at most nbinned bins), its mean and the
//                     binned movie's maximum (meanImg, maxImg); the bins streamed to a file (kept: plane<k>/binned.npy)
//   detection         sparsery on the binned movie cropped by the largest rigid shift either way (as suite2p)
//   extraction        masks, F / Fneu from the Source again, dF statistics, maximin baseline, OASIS, the classifier
//                     (its json beside the exe or given; none: every ROI a cell)
//   files             <outDir>/plane<k>/: F.npy, Fneu.npy, spks.npy, iscell.npy, stat.npy, stat.json, meanImg.npy,
//                     maxImg.npy, ops.json (the plane's name, path, channel, the settings, the times); with writeBin,
//                     data.bin (suite2p's registered binary, ops' reg_file)
//
// A plane is one path's one AD channel (time-multiplex: the delayed channel its own plane; /30).
#pragma once
#include "interpolation.h"
#include "deepcad_progress.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <optional>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "s2p_names.h"
#include "s2p_shared.h"
#include "plane_specs.h"

namespace s2p {

using PlaneSpec = neo2p::PlaneSpec;

// The recording as the run reads it.
struct Source {
    int W = 0, H = 0, T = 0;
    double fs = 0;                 // frames (volumes) per second
    std::string fsFrom;            // where fs came from
    double umPerPxX = 1, umPerPxY = 1;  // the frames' pixels (after any binning along x)
    int xbin = 1;                       // x binned by this (square pixels)
    bool decimateX = false;             // every xbin-th column taken, instead of averaging
    std::vector<PlaneSpec> planes;
    std::string recording; // original first data file (for implicit File provenance matching)
    std::string recordingFingerprint;
    nlohmann::json recordingIndex; // full member names, paths and frame counts for run_index.json
    // A session of several recordings joined in time (as suite2p reads a folder): each one's file and
    // frames, in order (ops.json's filelist and frames_per_file for sessions).
    std::vector<std::string> files;
    std::vector<int> framesPerFile;
    // The motion correction's file the frames are corrected by (ops.json's motion_file; empty: not corrected), so that a
    // ROI added later reads the frames the same way.
    std::string motionFile;
    std::shared_ptr<const neo2p::core::vproc::MotionTable> motionTable; // exact table held by frame source
    neo2p::core::motion::Interpolation interpolation = neo2p::core::motion::Interpolation::Bilinear;
    // The paths that correction holds (a frame of another path is read as it is), so that a Source kept is used for a ROI
    // of another path only when its correction is there.
    std::vector<int> motionPaths;
    std::function<bool(int,int)> acquired; // optional lane-level acquisition predicate for Step 8
    // Frame t's signal of the planes `which` (indices into planes) into bufs (W x H floats each: the plane's channel,
    // motion-corrected, less the AD zero); false if the frame is not there. Called from several threads at once.
    std::function<bool(int t, const std::vector<int>& which, const std::vector<float*>& bufs)> frame;
    // An opt-in raw source, before any registration or integer packing. The
    // shared --run backend can prepare its scan/motion/alignment/filter chain.
    // Existing viewer callers leave this empty and keep their old frame getter.
    std::shared_ptr<const std::vector<neo2p::Member>> rawMembers;
    // The frames are the result's own data.bin's (s2pview::prepareCorrelationSource, when the recording cannot be
    // opened), not the recording's read again: int16, and a pixel that was not observed reads as 0.
    bool resultBinary = false;
    // The run_id of the result whose Run chain (scan -> motion -> xbin -> alignment, no filters) this Source replays
    // (s2pview::prepareResultSource); empty otherwise. addRoi takes a scan-corrected or aligned result's ROI only from it.
    std::string replayedRun;
    std::function<bool(int, const std::vector<int>&, const std::vector<float*>&, const std::vector<std::vector<uint64_t>*>&, bool)> frameEx;
    bool read(int t, const std::vector<int>& which, const std::vector<float*>& bufs,
              const std::vector<std::vector<uint64_t>*>& invalid, bool mask) const;

};

struct OptimizeResult;  // (s2p_opt.h)

struct RunOptions {
    const neo2p::BinningTestHooks* binningTestHooks=nullptr;
    neo2p::preprocess::Options preprocessing;
    enum class RawMotion {None,Measure,File,Auto,Cache};
    nlohmann::json historySettings; // front-end controls, persisted only in detection_history
    RawMotion rawMotion=RawMotion::Measure;
    neo2p::core::vproc::MotionOptions rawMotionOptions;
    std::optional<neo2p::core::motion::Interpolation> rawInterpolation;
    std::vector<int> planes;  // indices into Source::planes; empty: all
    double tau = 1;           // s (the bin and OASIS)
    double fs = 0;            // 0: Source::fs
    int nbinned = 5000;       // at most this many bins
    int binSize = 0;          // 0: suite2p's
    bool keepBinned = false;  // plane<k>/binned.npy kept
    // plane<k>/data.bin ("an option to write the bin, for compatibility with suite2p"): every frame as the run read
    // it (motion-corrected, less the AD zero, x binned), rounded to int16, frame after frame (Ly x Lx, C order): suite2p's
    // registered binary, its path ops' reg_file, so that suite2p's GUI shows the movie and makes traces of ROIs drawn in
    // it (with the settings those read: 0.14's batch_size / prctile_baseline, 1.x's extraction / dcnv_preprocess). A frame
    // not there is 0. Put in place with its plane's ops; without the option, a data.bin from an earlier run is removed
    // then (it would not match).
    bool writeBin = false;
    // The detection (the RCaMP3 settings): suite2p's denoise (PCA by blocks of denoiseBlock px) and
    // the margins left out at the top, bottom, left and right (suite2p's yrange / xrange; with the motion crop, the larger);
    // marginAuto: taken from this run's motion correction instead, plane by plane (s2p_shared.h: motionMargins).
    bool denoise = false;
    int denoiseBlock = 64;
    int margin[4] = {0, 0, 0, 0};
    bool marginAuto = false;
    // The area ROIs are looked for in (the window's Define area; detect.h: DetectArea), inside the motion crop and the
    // margins; none: all of that.
    neo2p::DetectArea detectArea;
    DetectOptions detect;
    ExtractOptions extract;
    std::string classifier;   // tools/suite2p_classifier.py's json; "": no classifier (every ROI a cell)
    // Auto-optimize inside the run (; it read the recording once more before): optimizePlane >= 0 (one of
    // planes): its bins searched once they are made, the best settings used for every plane and put in *optimized
    // (not null then). optimizeTrials, optimizeBins: OptimizeOptions' maxTrials, maxBins.
    int optimizePlane = -1, optimizeTrials = 0, optimizeBins = 1000;
    OptimizeResult* optimized = nullptr;
    // ROIs whose cell body is smaller across than this [um] made not cells after the run (markSmall; 0: none; 
    // "many tiny ROIs come out"). The classifier's labels kept in iscell_classifier.npy.
    double minDiameterUm = 0;
    int threads = 0;
    bool requireSafeOutput = false;  // abort if a previous plane cannot be set aside
};

struct PlaneResult {
    int plane = 0;  // into Source::planes
    std::filesystem::path dir;
    int rois = 0, cells = 0;
    double readSeconds = 0, detectSeconds = 0, extractSeconds = 0;
    std::string motionFile; // frozen provenance, keeps the run's cached Source reusable for added ROIs
};

// Progress: stage (what is being done, for the window) and done / total of it.
// Each new stage is kept with its start (seconds since clearStages()) and, when the caller gives it, the run report's
// length then (reportAt), so the window can show what each stage took and the report's lines it wrote
// (the log's summary, each stage with its results and its time).
struct Progress {
    struct StageStart { std::string stage; double start = 0; size_t reportAt = std::string::npos; };
    std::atomic<int> done{0}, total{0};
    TraceProgress traces;  // within a stage that reads the traces, whose own count is not the frames'; set() ends it
    void set(const std::string& s, int n, int initial = 0, size_t reportAt = std::string::npos) {
        std::lock_guard<std::mutex> lk(mu_);
        if (stages_.empty() || stages_.back().stage != s) {
            if (stages_.size() >= 256) stages_.erase(stages_.begin());  // bounded when no one clears it
            stages_.push_back({s, seconds(), reportAt});
        }
        stage_ = s, done = initial, total = n, traces.step = TraceProgress::None;
    }
    std::string stage() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stage_;
    }
    // step Frames: done / total are the frames read; a later step: total, all of them
    struct Snapshot { std::string stage; int done, total; TraceProgress::Step step = TraceProgress::None; };
    Snapshot snapshot() const {
        std::lock_guard<std::mutex> lk(mu_);
        const auto step = traces.step.load();
        if (step == TraceProgress::None) return {stage_, done.load(), total.load(), step};
        const int T = traces.total;
        return {stage_, step == TraceProgress::Frames ? std::min(traces.frames.load(), T) : T, T, step};
    }
    void clearStages() {
        std::lock_guard<std::mutex> lk(mu_);
        stages_.clear(), t0_ = std::chrono::steady_clock::now();
    }
    std::vector<StageStart> stages() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stages_;
    }
    double elapsed() const {
        std::lock_guard<std::mutex> lk(mu_);
        return seconds();
    }
    void clearDeepCad() {std::lock_guard<std::mutex> lk(mu_);deepStatus_={};deepWarning_.clear();}
    void recordDeepCad(const std::string& s){
        std::lock_guard<std::mutex> lk(mu_);
        if(s.rfind("WARNING: temporal noise",0)==0)deepWarning_=s;
        else deepStatus_.accept(s);
    }
    std::pair<neo2p::preprocess::DeepCadProgressState,std::string> deepCad()const{
        std::lock_guard<std::mutex> lk(mu_);return {deepStatus_,deepWarning_};
    }

private:
    double seconds() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count(); }
    mutable std::mutex mu_;
    std::string stage_,deepWarning_;
    neo2p::preprocess::DeepCadProgressState deepStatus_;
    std::vector<StageStart> stages_;
    std::chrono::steady_clock::time_point t0_ = std::chrono::steady_clock::now();
};

// The RCaMP3 preset (tuned with suite2p 0.14.6), for 512 x 512 recordings whose x is sampled twice as
// finely as y: x binned by 2 (square 1.39 µm pixels), tau 1.5, spatial_scale 1 (6 px), threshold_scaling 0.5 (tau and threshold from a curated recording, 2026-11-11; the earlier settings had 1.0 and 0.25), denoise, high_pass 50,
// margins 20 / 4 / 16 / 16 px (yrange 20-508, xrange 16-240), diameter 10 px, suite2p's defaults otherwise.
void rcamp3Preset(RunOptions& o, int& xbin);
// jGCaMP7f: suite2p's defaults (no denoise, no margins, threshold_scaling
// 1, spatial_scale estimated, high_pass 100) with x as recorded, tau 0.7 (suite2p's value for the fast GCaMPs; the 1 AP
// half decay is 0.27 s in culture, Dana 2019) and the same cell size as the RCaMP3 preset (diameter 10 px of 1.39 um).
void jgcamp7fPreset(RunOptions& o, int& xbin);
// suite2p's pca_denoise on a binned movie (nb x Ly x Lx, in place; blocks of block px), as the run does before detecting.
// threads: the blocks computed at once (0: one per logical processor, fewer when their buffers would pass 1 GiB);
// added up in the blocks' order, so the result does not depend on it.
// False when canceled (cancel set) or a buffer could not be had; mov then not usable.
bool pcaDenoise(std::vector<float>& mov, int nb, int Ly, int Lx, int block, int threads = 0, const std::atomic<bool>* cancel = nullptr);

bool run(const Source& src, const RunOptions& o, const std::filesystem::path& outDir, std::vector<PlaneResult>& out,
         std::string& report, std::string& err, const std::atomic<bool>& cancel, Progress* progress = nullptr);

// One plane's results as the curation window shows them (and writes back).
// The ROIs taken out (removeRois; "what is deleted from the not cells can still be shown, as junk"):
// plane<k>\junk\ as the plane's own files (stat.npy / stat.json, F / Fneu / spks.npy, iscell.npy: their labels when taken
// out) and junk.json (each one's removal time, unix s), oldest first; not read by suite2p or the post-process.
struct Junk {
    std::vector<RoiStat> stat;
    std::vector<float> F, Fneu, spks;  // n x T
    std::vector<double> iscell;        // n x 2
    std::vector<int64_t> removedAt;    // unix s
};
struct PlaneData {
    std::filesystem::path dir;
    std::string name;
    int W = 0, H = 0, T = 0;
    double fs = 0;
    std::vector<RoiStat> stat;
    std::vector<float> F, Fneu, spks;    // n x T
    std::vector<double> iscell;          // n x 2
    std::vector<float> meanImg, maxImg, stdImg;  // H x W (stdImg: all 0 for a result made before 2026-10-30)
    std::vector<float> minImg;  // H x W, the binned movie's minimum (Max - Min for one-photon recordings); empty before 2026-12-09
    bool meanImgMissing = false;  // Distinguish the display fallback from an actual zero-valued image.
    std::vector<float> meanImgE;                 // H x W, suite2p's enhanced mean image (all 0 when the run wrote none)
    std::vector<float> vcorr, maxProj;            // H x W, NaN outside the saved crop; empty when unavailable
    nlohmann::json ops;
    Junk junk;  // loaded with the plane when there is some
    bool loadedFromDisk = false;  // a loaded plane must still have its ops.json when edited
};
bool loadPlane(const std::filesystem::path& dir, PlaneData& p, std::string& err);
struct SaveIscellTestHooks {
    bool failWrite = false;
    bool failClose = false;
    bool failReplace = false;
};
// iscell.npy (and iscell_classifier.npy the first time: the classifier's, kept) written atomically.
bool saveIscell(PlaneData& p, std::string& err);
bool saveIscellForTest(PlaneData& p, std::string& err, const SaveIscellTestHooks& hooks);
bool setCellLabel(PlaneData& p, int roi, bool cell, std::string& err, const SaveIscellTestHooks* hooks = nullptr);
bool setCellLabels(PlaneData& p, const std::vector<int>& rois, bool cell, int& changed, std::string& err,
                   const SaveIscellTestHooks* hooks = nullptr);
bool applyMinSizeLabels(PlaneData& p, double minDiameterUm, double umX, double umY, int& changed, std::string& err,
                        const SaveIscellTestHooks* hooks = nullptr);
// The ROIs' types (RoiStat::type) written: stat.json only (stat.npy, read by suite2p, keeps its keys).
bool saveTypes(PlaneData& p, std::string& err);
bool setCellTypes(PlaneData& p, const std::vector<int>& rois, const std::string& type, std::string& err);
// Every file of the ROIs written again (after ROIs were added or removed by hand).
bool saveAll(PlaneData& p, std::string& err);
struct RoiEditTestHooks {
    int failPublishAfter = -1;  // Fail after moving N new entries into place to test rollback.
    size_t somaBinBytes = 0;    // Override the neoSoma binning memory budget in addRois (0 uses the normal budget).
};
// A ROI added by hand (as the viewer's add ROI): its statistics among the others (roi_stats, none
// dropped), its masks among every ROI's, its traces from the recording (Source plane `plane`), dF, OASIS; a cell
// with stat.json's "manual". The original built-in classifier supplies Prob when reproducible (else NaN).
// The initial Cell label is independent of that score. Every file is written together.
bool addRoi(PlaneData& p, RoiStat roi, const Source& src, int plane, std::string& err, const std::atomic<bool>& cancel,
            Progress* progress = nullptr, const RoiEditTestHooks* hooks = nullptr);
// Add manual ROIs to one plane in order. Match successive addRoi calls with a single pass over the recording and
// one transaction. On failure the plane and its files are unchanged.
bool addRois(PlaneData& p, std::vector<RoiStat> rois, const Source& src, int plane, std::string& err, const std::atomic<bool>& cancel,
             Progress* progress = nullptr, const RoiEditTestHooks* hooks = nullptr);
// Check whether this result supports manual ROIs before asking the user to queue any.
bool canAddRois(const PlaneData& p, std::string& err);
// Junk ROIs `which` (indices into p.junk) put back at the end of the ROIs, every file written (both).
bool restoreJunk(PlaneData& p, std::vector<int> which, std::string& err, const RoiEditTestHooks* hooks = nullptr);
// The frames of a suite2p project's plane (suite2p_project.h; p read from it) for a ROI added: suite2p's registered
// movie, data.bin in the plane folder (int16, Ly x Lx a frame), so the ROI's traces are of the frames suite2p's own
// are. `plane` is the index addRoi is given. False: no data.bin there, or not of this plane's size.
// Snapshot only the data.bin metadata for asynchronous opening. PlaneData can contain GB of traces.
struct ProjectMovie {
    explicit ProjectMovie(const PlaneData& p);
    std::filesystem::path dir;
    int W, H, T;
    double fs;
    bool imported;
};
bool projectSource(const ProjectMovie& p, int plane, Source& src, std::string& err);
inline bool projectSource(const PlaneData& p, int plane, Source& src, std::string& err) {
    return projectSource(ProjectMovie(p), plane, src, err);
}
// ROI i taken out of every file.
bool removeRoi(PlaneData& p, int i, std::string& err);
// These ROIs taken out (any, detected or added by hand), every file written once; the run's files kept in
// plane<k>\detected\ the first time anything is taken out; they go to the junk (Junk).
bool removeRois(PlaneData& p, std::vector<int> which, std::string& err, const RoiEditTestHooks* hooks = nullptr);

// Estimates (tau and the cell size estimated):
//
// The cells' diameter from an image: estimateDiameter (cell_size.h).
// A ROI's size across [um] and the small ROIs made not cells: s2p_shared.h's (shared with neo2p --run, 2026-11-28).
using neo2p::roiDiameterUm;
using neo2p::markSmall;
// The cells' size as found (stat): the median of the cells' (iscell) equivalent diameters, 2 sqrt(area / pi), in µm.
double cellDiameterUm(const PlaneData& p, double umPerPxX, double umPerPxY, int& cells);
// Every ROI's measures from the traces and the images (RoiStat::peakZ .. overlapFrac, measured), from what the plane
// holds (nothing read again); on all threads.
void roiMeasures(PlaneData& p, const neo2p::Classifier* richClassifier = nullptr, bool advanced = false);
struct RoiMeasureResult {
    std::vector<RoiStat> stat;
    int baseComputed = 0, advancedComputed = 0, imageComputed = 0;
};
// Read-only input can be borrowed by a worker: cancel and join before mutating or destroying it.
// Only unmeasured ROIs are evaluated; the result is published by the caller after completion.
RoiMeasureResult calculateRoiMeasures(const PlaneData& p, bool advanced, const neo2p::Classifier* richClassifier = nullptr,
                                     const std::atomic<bool>* cancel = nullptr, bool onlyUnmeasured = true);
// Within-plane review priority in input order. Supply all measured ROIs in one plane.
std::vector<double> neoProbReviewScores(const std::vector<RoiStat>& stat);
const std::vector<std::string>& neoProbClassifierKeys();
void computeNeoProb(PlaneData& p, const neo2p::Classifier* richClassifier = nullptr);
// Applies the threshold to finite scores and writes only the editable cell labels.
bool applyNeoProb(PlaneData& p, double threshold, std::string& err);
bool applySomaScore(PlaneData& p, double threshold, std::string& err);
bool applyCnnClassifier(PlaneData& p, double threshold, std::string& err);
// tau from the cells' traces as estimate_tau.py measures it: each cell's F as dF/F against
// its 20th percentile, the noise SD from the frame-to-frame differences (MAD / 0.6745 / sqrt 2); events: a peak over 6 SD,
// the largest within 2 s, flat before it (the mean 15 .. 8 frames before under 2 SD), not rising again before it falls to
// 1 / e; its decay time read from the trace smoothed over about 0.3 s: the time from 60 % of the
// smoothed peak down to 60 % / e (interpolated). By amplitude: 6-10, 10-20, 20-40, 40+ SD; the estimate the median of
// the 6-20 SD ones (the larger ones are mostly bursts). False if fewer than 5 of those.
struct TauEstimate {
    double tau = 0, q25 = 0, q75 = 0;
    int events = 0, cells = 0, used = 0, usedCells = 0;
    bool perCell = false;  // true: tau/q25/q75 over usedCells per-cell medians; false: over used pooled transients
    int classN[4] = {0, 0, 0, 0};
    double classTau[4] = {0, 0, 0, 0};
};
// rois: these ROIs alone, cells or not (the window's selection); null: every cell.
bool estimateTau(const PlaneData& p, TauEstimate& out, const std::vector<int>* rois = nullptr);
// spks again with this tau (dF less its baseline, OASIS), spks.npy and ops.json's tau written.
bool redeconvolve(PlaneData& p, double tau, std::string& err, const RoiEditTestHooks* hooks = nullptr);
// Remember each plane separately when opening a result. An empty ID denotes a legacy plane,
// nullopt means the plane could not be verified. No trace arrays are kept for other planes.
struct PlaneRunRef {
    std::filesystem::path dir;
    std::optional<std::string> id;
};
PlaneRunRef planeRunRef(const std::filesystem::path& dir);
bool redeconvolvePlanes(const std::vector<PlaneRunRef>& planes, double tau, int& completed, std::string& err);

}  // namespace s2p
