// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// neo2p's pipeline (stage 2, ; brought up to the earlier viewer's signal extraction, --s2p, 2026-11-03): a
// time series' planes read once, frame by frame, and from that one pass per plane:
//
//   motion correction  measured before the pass as the window measures it (view_process.h: measureLanes, a path at a
//                      time, the time-multiplex lanes apart; the same shifts, <name>_motion.json), applied frame by
//                      frame in the pass (or the recording's own _motion.json: --mc file)
//   meanImg / stdImg   the mean over time of the signal (motion-corrected), its standard deviation (n - 1)
//   binned movie       the signal averaged over bins of frames for the cell detection (stage 3), the bin as suite2p
//                      1.1's: max(1, T / nbins, round(tau * fs)) frames, T / bin bins (at most nbins) one after
//                      another (suite2p bins within 500-frame batches and drops each batch's rest; not here)
//   maxImg             the maximum over the binned movie (suite2p's max_proj high-passes the binned movie first:
//                      stage 3)
//   F                  the given ROIs' traces: the mean of their pixels' signal per frame
//   movie (optional)   the corrected signal, int16 (as suite2p's data.bin, with the .npy header)
//
// A session (--join / --depth, as the earlier viewer's --s2p; session.h): recordings joined in time, read one after
// another as one movie; one motion correction over all their frames against one reference; each recording's own AD zero.
//
// A plane is one path's one AD channel, k = path * (AD channels) + channel; the time-multiplex delayed channel is its own
// plane (as the window's signal extraction has it; the files are plane<k>/). The signal: that channel's pixels, motion-
// corrected, x binned by `xbin` (the mean of each xbin columns, after the correction), less the AD zero. The recording is
// read in time order and every path of a frame is done before the next frame: each part of the files is read once (paths
// are interleaved in them). Frames not there (the acquisition's filled blocks) are left out of every image and bin and
// are NaN in F / Fneu / spks.
#pragma once

#include <atomic>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "detect.h"
#include "extract.h"
#include "cells.h"
#include "recording.h"
#include "session.h"
#include "s2p_shared.h"
#include "view_process.h"
#include "preprocess.h"
#include "plane_specs.h"

namespace s2p { struct OptimizeResult; }

namespace neo2p {
class RunArtifacts;

// A ROI given to trace: an ellipse (the centre x, y in the run's pixels - x after the binning - and um across, as
// the window's) or its pixels (xpix / ypix, as suite2p's stat). Its plane: the plane's index (`plane`), or `path` and
// `channel` (rois.json "path" / "channel"; channel 0 if not given).
struct RoiInput {
    int plane = -1, path = -1, channel = 0;
    float x = 0, y = 0, um = 0;
    std::vector<int> xpix, ypix;
};

// rois.json: {"um": D, "rois": [{"plane": P, "x": X, "y": Y, "um": D} | {"path": S, "channel": C, "xpix": [...], "ypix": [...]}, ...]}
// ("um" of a ROI over the file's, 10 if neither).
bool loadRois(const std::filesystem::path& file, std::vector<RoiInput>& out, std::string& err);

struct RunOptions {
    const neo2p::BinningTestHooks* binningTestHooks=nullptr;
    preprocess::Options preprocessing;
    preprocess::DeepCadProgress deepCadProgress; // runtime GUI status; not persisted
    // Runtime progress: name, total (0 if unknown), initial count. Motion counts frame visits
    // across paths and passes. Binning counts time points, detection counts planes.
    std::function<void(const std::string&, int, int)> stage;
    TraceProgress* traces=nullptr; // the frames read within "Detection and traces" (GUI); --progress prints the stages alone
    std::vector<int> planes;  // the planes (indices of planeSpecs; --planes); empty: see paths
    std::vector<int> paths;   // every plane of these paths (--paths); empty: all
    int channel = -1;         // only the planes of this AD channel (--channel); -1 all
    // The motion correction: measured (the default), taken from the recording's <name>_motion.json (file), or none.
    // kAuto: the table File would take (the current result's, with this run's scan fingerprint) when
    // it was measured with the same settings as Measure would use now; otherwise measured.
    // kCache: explicitly use the matching viewer cache without falling back to measurement or previous ops.
    enum Motion { kNone, kMeasure, kFile, kAuto, kCache };
    int motion = kMeasure;
    // its options (mc.channel >= 0: that channel registered, the lanes not apart; mc.blockUm, --mc-block-um: the nonrigid
    // blocks of mc.block px made about square on the sample from the recording's pixel size, MotionOptions::setBlock,
    // an error when the recording does not give its pixel size)
    neo2p::core::vproc::MotionOptions mc;
    // An explicit override takes precedence over the setting stored with a loaded table.
    std::optional<core::motion::Interpolation> interpolation;
    std::filesystem::path mcFile;
    int xbin = 1;             // x binned by this after the motion correction (1 .. 4; 2 gives square pixels)
    double tau = 1, fs = 0;   // the bin: suite2p's tau (s) and the frame rate (Hz; 0: from the recording)
    int nbins = 5000, binSize = 0;  // binSize 0: suite2p's
    // plane<k>/binned.npy kept; else only made for the detection, in a folder of the local temporary directory (read back
    // once and removed: OUTDIR is often on a NAS) or in plane<k>/ when there is no room there. An earlier run's is replaced
    // (removed) with its plane's ops.json only: a run that stops before leaves the two as they are
    bool keepBinned = false;
    bool movie = false;       // mov.npy written (the corrected signal, int16)
    // plane<k>/data.bin (--data-bin; the earlier viewer's --bin): every frame as the run read it (motion-corrected,
    // less the AD zero, x binned), rounded to the nearest int16 (halves to even), frame after frame (Ly x Lx,
    // C order): suite2p's registered binary, its path ops' reg_file, so that suite2p's GUI shows the movie and makes traces
    // of ROIs drawn in it (with what those read: 0.14's batch_size / prctile_baseline, 1.x's extraction /
    // dcnv_preprocess). A frame not there is 0. Written as data.bin.new and put in place with its plane's ops; without
    // the option an earlier run's data.bin is removed (it would not match).
    bool dataBin = false;
    std::vector<RoiInput> rois;  // given: traced instead of detecting (stage 3)
    bool cells = true;           // stage 3: detection (or the ROIs given), traces, OASIS, the classifier
    // The detection: suite2p's settings (diameter, threshold_scaling, ...), its denoise (PCA by blocks of denoiseBlock px)
    // and the margins left out at the top, bottom, left and right (suite2p's yrange / xrange; with the motion crop, the
    // larger); marginAuto: taken from this run's motion correction instead, plane by plane (s2p_shared.h: motionMargins).
    DetectOptions detect;
    bool denoise = false;
    int denoiseBlock = 64;
    int margin[4] = {0, 0, 0, 0};
    bool marginAuto = false;
    // The area ROIs are looked for in (--detect-area; detect.h: DetectArea), inside the motion crop and the margins; none:
    // all of that. The same for every plane.
    DetectArea detectArea;
    ExtractOptions extract;      // suite2p's extraction settings (fs and tau from above)
    std::string classifier;      // tools/suite2p_classifier.py's json; "": no classifier (every ROI a cell)
    // ROIs whose cell body is smaller across than this [um] made not cells after the run (markSmall; 0: none); the
    // classifier's labels kept in iscell_classifier.npy.
    double minDiameterUm = 0;
    // Auto: the cells' size from the mean of 200 frames spread over the recording of every plane run (the median of the
    // trusted estimates), then diameter, spatial_scale and min_size from it (cell_size.h: autoSettings).
    bool autoSettings = false;
    bool optimize = false;     // search the selected plane's detection bins before detecting
    int optimizePlane = -1;  // -1: first plane (CLI)
    ::s2p::OptimizeResult* optimized = nullptr; // optional GUI result
    int optimizeTrials = 0, optimizeBins = 1000;  // at most this many trials (0: all), bins searched (0: all): s2p_opt.h
    int threads = 0;          // 0: one per logical processor
};

// The RCaMP3 preset, for 512 x 512 recordings whose x is sampled twice as finely as y: x binned by 2 (square 1.39 um
// pixels), tau 1.5, spatial_scale 1 (6 px), threshold_scaling 0.5 (tau and threshold from a curated run, 2026-11-11;
// 1.0 and 0.25 before), denoise, high_pass 50, margins 20 / 4 / 16 / 16 px, diameter 10 px, suite2p's defaults otherwise.
// Resets what the options above say about them.
void rcamp3Preset(RunOptions& o);
// jGCaMP7f (2026-11-13): suite2p's defaults (no denoise, no
// margins, threshold_scaling 1, spatial_scale estimated, high_pass 100) with x as recorded, tau 0.7 (suite2p's value for
// the fast GCaMPs) and the same cell size as the RCaMP3 preset (diameter 10 px).
void jgcamp7fPreset(RunOptions& o);
// The classifier used when none is given: the first there in dir (the folder of the exe) of neo2p_classifier.json,
// rcamp3_classifier.json (one a user fitted for the RCaMP3 preset, if there is one), s2p_classifier.json, then the same in ~/.neo2p (2026-11-28: a macOS app's folder is inside its
// bundle, where a file put changes the signed bundle); kBuiltinClassifier (extract.h: suite2p's default, built in) when
// none is (; empty before). ~/.neo2p is not made here.
std::filesystem::path defaultClassifier(const std::filesystem::path& dir);
// The folders defaultClassifier looks in: dir, then ~/.neo2p (%USERPROFILE%\.neo2p) when the home is known.
std::vector<std::filesystem::path> classifierFolders(const std::filesystem::path& dir);
// suite2p's pca_denoise on a binned movie (nb x Ly x Lx, in place; blocks of block px). BLAS / LAPACK from MKL or
// Accelerate when built with them, else (or ownOnly: the tests) our own (linalg.h). The blocks on threads (0: all the
// CPU's, bounded by the workspace budget), the result the same whatever their number.
// cancel (may be null): looked at between the waves of blocks; set, it returns false (mov then not usable).
bool pcaDenoise(std::vector<float>& mov, int nb, int Ly, int Lx, int block, int threads = 0, bool ownOnly = false,
                const std::atomic<bool>* cancel = nullptr);
// roiDiameterUm, markSmall, the presets' settings, suite2p's bin size: s2p_shared.h (included above; shared with the
// window's extraction).

// One plane's results (also in the files).
struct PlaneOutput {
    int plane = 0, path = 0, channel = 0;
    std::string name;
    int corrected = 0;        // frames moved (a frame with no clear match by its neighbours' shifts put in: PlaneMotion::shiftAt)
    int interpolated = 0;     // of them, those put in
    int bins = 0;
    int rois = 0, cells = 0;
    double referenceSeconds = 0;  // its path's motion measurement
};

// A recording, or a session of several (openSession), processed into outDir: plane<k>/ (meanImg.npy, maxImg.npy,
// stdImg.npy, F.npy, Fneu.npy, spks.npy, iscell.npy, stat.npy / .json, meanImgE.npy, ops.json, mov.npy, binned.npy,
// data.bin), the motion measured (<name>_motion.json, the window reads it beside the recording; a session's
// <stem>_session_motion.json) and run.txt-ready `report`. Time series only (one Z step, no tiling). progress: frames read
// in the pass (of T, every recording's). False + err if nothing could be done (before the pass: the options, the disk
// space for the files).
bool runPipeline(const std::vector<Member>& session, const RunOptions& o, const std::filesystem::path& outDir,
                 std::vector<PlaneOutput>& out, std::string& report, std::string& err, const std::atomic<bool>& cancel,
                 std::atomic<int>* progress = nullptr, RunArtifacts* transaction = nullptr,
                 nlohmann::json* pendingHistory = nullptr);

}  // namespace neo2p
