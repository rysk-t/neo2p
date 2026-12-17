// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The post-process window's traces ("a window with baseline filter, averaging and the like, the ROI traces of all
// planes / each plane stacked to see at a glance, and exported", s2p_post_gui.cpp): every ROI's trace from the extraction's F / Fneu / spks, made into
// the signal chosen, smoothed, and scaled for the view.
//
//   signal    F, Fneu, F - c Fneu (c: neucoeff), F - F0 or ΔF/F = (F - F0) / F0 on F - c Fneu, or the spikes
//   baseline  F0: suite2p's maximin (Gaussian sigma [frames], then the minimum and the maximum over a window [s]: the
//             extraction's own, s2p::baselineMaximin), a running percentile (window [s]; 0 = the whole trace), or none
//             (F0 = 0, and ΔF/F is then F - c Fneu)
//   smooth    a centred median (frames; none by default), then a centred moving mean or Savitzky-Golay (polynomial order)
//             over a window [s] (0 = none), after the signal
//   scale     none, z-score, or each trace to 0 .. 1 (min - max), last
#pragma once

#include <string>
#include <utility>
#include <limits>
#include <vector>

#include <nlohmann/json.hpp>

#include "s2p_run.h"

namespace s2p::post {

// Shared by Post-process and headless verification; source supplies corrected,
// unfiltered frames. Uses the GUI's weighted ROI / per-pixel Pearson statistic.
// The planes the post-process window asks for at most (kMaxPlanes * kMaxChannels: every plane a recording can have).
inline constexpr int kCorrelationPlanes = 64;
bool correlationMap(const Source& src,const RoiStat& roi,int seedPlane,
    std::vector<std::vector<float>>& maps,int& frames,std::string& err,
    const std::atomic<bool>& cancel,Progress* progress=nullptr,int planeLimit=1024,int threads=0);

enum Signal { kF, kFneu, kCorrected, kMinusBaseline, kDff, kSpikes };
enum Baseline { kMaximin, kPercentile, kNoBaseline };
enum Scale { kNoScale, kZScore, kMinMax };

struct Options {
    int signal = kDff, baseline = kMaximin, scale = kZScore;
    double fs = 30;            // [frames/s]
    double neucoeff = 0.7;
    // What F and Fneu still hold at no light, taken off both first (results made from System's data
    // carry its AD offset, about 8000; neo2p's extraction has taken its own off: ops.json ad_zero_subtracted). It
    // matters for dF/F, whose denominator is the baseline of F itself (process), and may be negative (a pedestal put
    // under F and Fneu).
    double offset = 0;
    // dF/F's denominator is never less than this many times the ROI's own noise (the SD of F's frame-to-frame
    // differences / sqrt 2). 3 (on one recording: a cell's F baseline is 4 - 11 x its noise
    // there, so only a ROI with almost no light meets the floor, and its dF/F stays of the other cells' size; 1 x
    // made it 7 x theirs, 5 x touched 12 dim cells of 200). 0: no floor.
    double dffFloor = 3;
    // A centred median over this many frames on the signal (F, Fneu or F - c Fneu) before its baseline, against single
    // frames that jump ("a median filter (against outliers)"). Made odd; <= 1: none. Not on Spikes.
    int medianFrames = 0;
    double winS = 60, sigFrames = 10;  // maximin
    double percentile = 20, pctWinS = 60;  // [%], [s] (0: the whole trace)
    double smoothS = 0;        // [s] the window
    // A centred median over this many frames just before the smoothing, after the baseline ("a median
    // filter in front of the smoothing"). Made odd; <= 1: none. Not on Spikes (it would take the events away).
    int smoothMedianFrames = 0;
    int smoothMethod = 0;      // 0 the moving mean, 1 Savitzky-Golay 
    int sgOrder = 3;           // Savitzky-Golay's polynomial order
    int threads = 0;
};

// n traces of T frames (each n x T, row-major; Fneu / spks may be empty when the signal does not use them).
// floored (when given): for each trace, 1 where dF/F's denominator was the noise floor at some frame (Options::dffFloor).
std::vector<float> process(const std::vector<float>& F, const std::vector<float>& Fneu, const std::vector<float>& spks, int n,
                           int T, const Options& o, std::vector<uint8_t>* floored = nullptr);
// One trace's running percentile [%] over a centred window of win frames (win <= 0 or >= T: the whole trace), evaluated
// every max(1, win / 10) frames and interpolated between.
std::vector<float> runningPercentile(const float* x, int T, int win, double pct);
// A centred moving mean over w frames (w <= 1: unchanged), edges over what is there.
void smooth(float* x, int T, int w);
// A centred median over w frames (made odd; w <= 1: unchanged); within w / 2 of an end, over the w frames at that end;
// a trace shorter than w, over all of it.
void median(float* x, int T, int w);
// The window median uses for w frames (odd), or 0 when it leaves the trace as it is.
int medianWindow(int T, int w);
// Savitzky-Golay: each point the value at it of the least-squares polynomial of `order` over a centred window of w frames
// (made odd, at least order + 2); the first and last w / 2 points from the polynomial fitted to the first / last w
// frames (scipy.signal.savgol_filter's mode "interp"). w <= order + 1 or T < w: unchanged.
void savitzkyGolay(float* x, int T, int w, int order);
// The window savitzkyGolay uses for w frames (odd), or 0 when it leaves the trace as it is.
int savitzkyGolayWindow(int T, int w, int order);
void scale(float* x, int T, int mode);

// A rastermap-like order of n traces ("a rastermap sort"; the idea of rastermap, Stringer
// et al. 2024, not its package): each trace z-scored (time binned to at most 1000 bins), its first PCs (randomized,
// at most 32), k-means of the traces' unit PC vectors into the clusters asked for (else min(100, n / 5), at least 2) (k-means++, seeded: the same order
// each time), the clusters put in a line so that neighbours are alike (the best greedy chain from any start, then
// 2-opt on 1 - cosine), and each trace placed within its cluster by how much more it resembles the next cluster than
// the previous one. Returns the traces' indices in that order (identity for fewer than 4).
// clusters: how many (0: autoClusters(n)), at most n.
std::vector<int> rastermapOrder(const float* x, int n, int T, int clusters = 0, unsigned seed = 1);
// The same clusters, the largest first, each trace by its likeness (cosine of its PC vector) to its cluster's centre.
// labels (when given): each trace's cluster (empty for fewer than 4 traces).
std::vector<int> kmeansOrder(const float* x, int n, int T, int clusters = 0, unsigned seed = 1, std::vector<int>* labels = nullptr);
// The number of clusters when not given: n / 5, from 2 to 100.
int autoClusters(int n);
// Pearson's correlation of two traces; -2 when either is flat (so it sorts last). The window's Corr order: each ROI's
// with its plane's population response (the mean trace of the plane's ROIs shown).
double pearson(const float* a, const float* b, int T);
// A joined session's recording's stimuli (start, end [s] on its own axis, its first frame 0) onto the session's axis, added
// to out: each cut to the recording's own [0, span) and moved by start, so a stimulus running over a joint shows on this
// recording only; one wholly outside, or ending at 0 / starting at span, left out. An
// instant one (start == end) inside is kept.
void placeEvents(const std::vector<std::pair<double, double>>& local, double start, double span, std::vector<std::pair<double, double>>& out);

// Which rows and in what order (the window's ROIs and Sort; neo2p-view --post-run's spec).
struct Selection {
    int plane = -1;        // an index into the planes given; -1: all of them
    int which = 0;         // 0 cells, 1 not cells, 2 all
    bool average = false;  // each plane's mean of its ROIs instead of the ROIs
    int sort = 0;          // 0 default (plane, ROI number), 1 corr with the plane's population response, 2 rastermap, 3 k-means,
                           // 4 population coupling (TableRow::coupling), the highest first
    bool mix = false;      // order all the planes' rows together (sort != 0)
    int clusters = 0;      // k-means / rastermap clusters (0: auto)
    int maxRows = 16384;
};
struct TableRow {
    int plane = 0, roi = -1, n = 1;  // plane: an index into the planes given; roi -1: the plane's mean of n ROIs
    bool cell = true;
    int cluster = -1;                // k-means: its cluster (numbered within its set), else -1
    int floored = 0;                 // how many of its ROIs had dF/F divided by the noise floor (a ROI: 0 or 1)
    // Population coupling: Pearson's r of the ROI's trace with the mean trace of every other ROI
    // chosen (all the planes chosen, the ROI itself left out), of the signal as it is before the scale (dF/F, spikes, ...).
    // NaN: a plane's mean, or fewer than 3 ROIs.
    float coupling = std::numeric_limits<float>::quiet_NaN();
};
struct Table {
    int T = 0;
    std::vector<TableRow> rows;
    std::vector<float> values;                // rows x T, the signal (scaled as asked)
    std::vector<std::pair<int, int>> groups;  // each set's first row and plane (-1: the planes mixed)
    int maxSet = 0;                           // the most rows ordered together
    bool truncated = false;                   // rows were left out at Selection::maxRows
};
// The table of the planes' traces (planes: loaded results; o.fs is used; T the shortest plane's frames). The signal is
// made before the plane means and the order, the scale last.
Table buildTable(const std::vector<const PlaneData*>& planes, const Options& o, const Selection& s);

// The settings as JSON (neo2p-view --post-run's spec, the export's settings.json) and back: "signal" (f, fneu,
// corrected, minus_baseline, dff, spikes), "neucoeff", "offset", "dff_floor_noise", "median_frames", "baseline" (maximin, percentile, none), "win_baseline_s",
// "sig_baseline_frames", "percentile", "percentile_window_s", "smoothing" (none, mean, savgol), "smoothing_window_s",
// "savgol_order", "scale" (none, zscore, minmax), "plane" (an index, or -1), "rois" (cells, not_cells, all),
// "plane_mean", "sort" (default, corr, rastermap, kmeans), "mix_planes", "clusters". Missing keys keep what o / s
// hold; an unknown value is an error.
bool fromJson(const nlohmann::json& j, Options& o, Selection& s, std::string& err);
nlohmann::json toJson(const Options& o, const Selection& s);

}  // namespace s2p::post
