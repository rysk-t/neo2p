// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// What a program driving neo2p (the Python package) reads of a recording without running the pipeline: its description
// (--info), its frames as a .npy (--frames), and the spikes of traces it has (--deconvolve). The functions here take
// what they need as arguments and touch neither stdin nor stdout, so that a command or a process kept running can call
// them alike.
#pragma once

#include <atomic>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "extract.h"
#include "session.h"

namespace s2p {
struct Progress;
}

namespace neo2p {

// The recordings of `paths` opened to be read: one by itself (openOne: a Z stack or one image too), several as a
// session (openSession: time series joined in time). False + err.
bool openToRead(const std::vector<std::filesystem::path>& paths, int planesByFrame, std::vector<Member>& out, std::string& err);

// --info: what the recording (or session) is.
//   T, Z, H, W        frames (a session's: of all its recordings), Z steps, lines, pixels a line
//   dtype             "<i2": --frames' values (below)
//   planes            [{plane, path, channel, delayed, name}]: --run's planes (planeSpecs), `plane` their index
//   members           [{name, file, t0, frames, ad_zero}]: the recordings in order, t0 the first frame of each
//   fs, fs_from       frames / s and where from (frameRate); fs null when the recording does not say
//   um                {y, x}: a pixel's size, null when not given (scale_known false: a stand-in, not measured)
//   value_shift       the file's values come >> this (Recording::valueShift: 1 for a DCIMG)
//   filled_blocks     blocks the acquisition filled with zeros, null when not known
//   planes_by_frame   the planes the frames cycle through (1: not split)
//   note              the reader's remark ("" none)
nlohmann::json recordingInfo(const std::vector<Member>& session);

// --frames: frames start, start + step, ... below stop (stop < 0: to the end) of one plane (recordingInfo's index) at
// Z step z, written to `out` as int16, n x H x W: the values neo2p reads (planeFrame: the AD values as they are - the AD
// zero not taken off - above 32767 as 32767, >> value_shift), not motion-corrected. A frame that is not there (a filled
// block) is zeros; validOut (not empty): a uint8 vector of n, 1 where the frame is there.
struct FrameSlice {
    int plane = 0, z = 0;
    int start = 0, stop = -1, step = 1;
};
// How many frames the slice is of T: 0 when it is not inside 0 .. T.
int frameCount(const FrameSlice& s, int T);
// Written beside its place as <out>.new and put there when all of it is written (an earlier file stays when this fails
// or is cancelled). report: a line saying what was written. done (may be null): frames written so far. False + err
// ("Canceled" when cancel was set).
bool writeFrames(const std::vector<Member>& session, const FrameSlice& s, const std::filesystem::path& out,
                 const std::filesystem::path& validOut, std::string& report, std::string& err,
                 const std::atomic<bool>& cancel, std::atomic<int>* done = nullptr);

// --frames --from: the frames a finished run read of plane s.plane (results/plane<k>/, z not used), read again from its
// recording with what that run kept - its scan correction, its motion table and interpolation, its x binning, its
// alignment; no filters (s2pview::prepareCorrelationSource, never data.bin) - as int16, n x Ly x Lx, rounded as mov.npy
// is: for a run without extract-scope filters, mov.npy's frames. Nothing is measured and nothing is written beside the
// recording. recordings: the run's, in its order. False + err when they are not the ones the run read.
bool writeResultFrames(const std::vector<std::filesystem::path>& recordings, const std::filesystem::path& results,
                       const FrameSlice& s, const std::filesystem::path& out, const std::filesystem::path& validOut,
                       std::string& report, std::string& err, const std::atomic<bool>& cancel, std::atomic<int>* done = nullptr);
// The frames of that run's plane (ops.json's nframes); 0 when there are no such results.
int resultFrames(const std::filesystem::path& results, int plane);

// --corr-map: the correlation map of one ROI of a finished run, as the post-process window's Correlation map makes it
// (s2pview::prepareCorrelationSource, s2p::post::correlationMap, its limit of planes): the run's frames read again
// from its recording with what the run kept (no filters), at most 6000 of them, evenly spread; the ROI's weighted mean
// of each, and Pearson's r of every pixel of every plane with it. out: float32, planes x Ly x Lx, NaN where fewer
// than 10 frames had the pixel or it did not vary. The planes are the recording's (not only those the run made),
// plane `plane` among them (its number, plane<k>'s k), which roi is a ROI of.
//   allowDataBin: when one of the recordings is not there, or they cannot be opened at all, the run's own unfiltered
//     data.bin is read instead, as the window does (it takes a data.bin of this run for every plane from plane0 on;
//     then the planes are those, the values int16, and a pixel that was not observed counts as 0). Recordings that
//     open and are not the run's are an error either way. false: the recording or nothing.
//   infoOut (not empty): {"frames": those used, "plane", "H", "W", "planes": [their names], "source": "recording" |
//     "data.bin", "why": why the recording was not read ("" when it was)}, put in place with out as --frames puts
//     its flags (both files or neither).
// False + err.
bool writeCorrelationMap(const std::vector<std::filesystem::path>& recordings, const std::filesystem::path& results, int plane,
                         const RoiStat& roi, bool allowDataBin, int threads, const std::filesystem::path& out,
                         const std::filesystem::path& infoOut, std::string& report, std::string& err,
                         const std::atomic<bool>& cancel, ::s2p::Progress* progress = nullptr);

// A finished run's frames as its own trace extraction read them: plane `plane` of the run in results/, read again from
// its recording as writeResultFrames reads them, in float, and with the pixels the corrections brought in from outside
// the frame not a number - the extraction leaves those out of a ROI's and its neuropil's mean, while mov.npy and
// data.bin hold a value there (so that traces taken from those files differ for the ROIs near the frame's edge).
// False + err for a run whose traces were not of such frames: a raw extraction, filters on the signal.
struct ResultSignal {
    int T = 0, H = 0, W = 0;
    std::function<bool(int t, float* buf)> frame;  // false: the frame is not there. Called from several threads at once.
};
bool openResultSignal(const std::vector<std::filesystem::path>& recordings, const std::filesystem::path& results, int plane,
                      ResultSignal& out, std::string& report, std::string& err, const std::atomic<bool>& cancel);

// --cluster-map: the rows of traces (float32, rows x frames; NaN ignored) grouped as the post-process window's Cluster
// map groups the rows it shows (neo2p::cluster::kmeans / rastermapStyle; the same input, the same clusters).
//   method: "kmeans" | "rastermap". clusters: 2 .. rows; 0: the window's start (6, or 30 for rastermap), at most the
//     rows that have a finite value.
//   out: one JSON file - {"method", "clusters", "dims" (principal components used), "rows", "frames", "left_out",
//     "labels": [a row's cluster, 0 .. clusters - 1 (k-means: the largest 0; rastermap: by the place on the line);
//     -1: the row has no finite value], "positions": [the cluster's place, 0 .. 1 (label / (clusters - 1)); null for
//     a row left out]}. It is written beside its place and put there in one step, replacing a file of that name as
//     --frames' OUT does; traces itself is refused as out.
// False + err.
bool clusterMapFile(const std::filesystem::path& traces, const std::filesystem::path& out, const std::string& method,
                    int clusters, std::string& report, std::string& err);

// --deconvolve: F.npy and Fneu.npy (float32, n x T, the same shape; NaN: a frame that was not there) to
// outDir/spks.npy, as --run and --extract make it from their traces (deconvolveTraces: dF = F - c Fneu, less the
// maximin baseline, OASIS; o's neuropilCoefficient, winBaseline, sigBaseline, tau, fs, threads). False + err.
bool deconvolveFiles(const std::filesystem::path& F, const std::filesystem::path& Fneu, const std::filesystem::path& outDir,
                     const ExtractOptions& o, std::string& report, std::string& err);

}  // namespace neo2p
