// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// What neo2p --run (pipeline.cpp) and the window's extraction (s2p_run.cpp) share (2026-11-28; until then each had its own
// copy): suite2p's enhanced mean image and its 2-D median, a ROI's size and the small ones made not cells, the presets'
// settings, suite2p's bin size. Names that neither file's own (RunOptions, PlaneSpec, ...) clash with, so both include it.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <nlohmann/json_fwd.hpp>

#include "detect.h"
#include "extract.h"
#include "plane_specs.h"
#include "preprocess.h"

namespace neo2p::core::motion {
class ThreadPool;
}
namespace neo2p::core::vproc {
struct MotionOptions;
struct MotionTable;
struct PlaneMotion;
}

namespace neo2p {

// Record a completed detection run. A history write failure is reported alongside the intact results.
void saveDetectionHistory(const std::filesystem::path& output, nlohmann::json entry, std::string& report);

// scipy.signal.medfilt2d: a ky x kx median (zero padding outside), H x W row-major.
std::vector<float> median2d(const std::vector<float>& in, int H, int W, int ky, int kx, neo2p::core::motion::ThreadPool& pool);
// suite2p's enhanced mean image (meanImgE) of mean (H x W), the cells' scale in px, aspect: a pixel's y over x.
std::vector<float> enhancedMean(const std::vector<float>& mean, int H, int W, int scale, double aspect, neo2p::core::motion::ThreadPool& pool);

// A ROI's cell body as a disc of its area (npixSoma, else every pixel) in um: its diameter.
double roiDiameterUm(const RoiStat& s, double umPerPxX, double umPerPxY);
// The ROIs smaller than minDiameterUm (roiDiameterUm) made not cells in iscell (n x 2: label, probability; the probability
// kept); 0 or less: none. Returns how many changed.
int markSmall(const std::vector<RoiStat>& stat, std::vector<double>& iscell, double minDiameterUm, double umPerPxX, double umPerPxY);

// A preset's settings (both RunOptions take them: pipeline.h's rcamp3Preset / jgcamp7fPreset, s2p_run.h's).
struct PresetSettings {
    int xbin = 1;
    double tau = 1;
    int nbins = 5000;
    DetectOptions detect;
    bool denoise = false;
    int denoiseBlock = 64;
    int margin[4] = {0, 0, 0, 0};  // (neo2p --run's; the window takes them from the motion correction)
    ExtractOptions extract;
};
// The RCaMP3 preset (; tau 1.5 and threshold_scaling 0.5 from a curated
// run, 2026-11-11): x binned by 2, denoise, high_pass 50, margins 20 / 4 / 16 / 16, diameter 10 px, spatial_scale 1.
PresetSettings rcamp3Settings();
// jGCaMP7f (2026-11-13): suite2p's defaults with x as recorded, tau 0.7, diameter 10 px.
PresetSettings jgcamp7fSettings();
// The pixel the presets' px counts are for [um]: the window turns their diameter into the same um in the recording's own
// pixels, where it gives their size.
inline constexpr double kPresetUm = 1.39;
// Whether that would go by a pixel size nobody may have measured (diameter 127 px on a 256 x 256 px
// recording). Both must hold:
//   - ScanImage worked the size out from objectiveResolution = 15 um per degree (Recording::objectiveResolution), the
//     number found in files whose cells are far smaller in px than it says. An objective can have it, so alone it is no sign;
//   - the preset's cell (10 px of 1.39 um) would be over 8 % of the image's width or height. A small field alone is no
//     sign either.
// Never for a pixel size given by hand.
bool doubtfulPixelSize(int W, int H, double umX, double umY, bool known, bool given, double objectiveResolution);

// Whether the margins (top, bottom, left, right [px]) and the area leave the detector the region it needs: 96 x 96 px for
// neoSoma CNN 1.0 Max, 16 x 16 for the others. Looked at before the recording is read (margins given by hand, the area)
// and again once the motion is known (detectMargins). err: what the margins take and what is needed.
bool checkDetectRegion(int Ly, int Lx, const int margin[4], const DetectArea& area, DetectMethod method, std::string& err);

// suite2p's bin size (int(max(1, nframes // nbins, round(tau * fs)))), or given when > 0; at most T.
int suite2pBinSize(int T, int nbins, double tau, double fs, int given);
// Max fixes the width at the nearest whole number of frames per second.
// Light also respects explicit widths and may enlarge them to meet the bin budget.
int detectionBinSize(DetectMethod method, int T, int nbins, double tau, double fs, int given);
// Why neoSoma CNN 1.0 Max cannot run on T frames at fs: the bins it needs, those there are, and what to do about it.
// "" when there are enough, or while T or fs is unknown.
std::string maxBinsProblem(int T, int nbins, double fs, bool japanese = false);
// Whether the CNN detectors have the bins they need (detectionBinSize, binCount): nothing but the settings and the number of
// frames, so it is asked before anything is measured. given: the frames per bin asked for (0: automatic).
bool validateCnnBins(DetectMethod method, int T, int nbins, double tau, double fs, int given, std::string& err);
// A line for the user when the frame rate given is more than 5 % off the one a ScanImage TIFF gives (from: frameRate's); ""
// otherwise. The one given is what is used.
std::string frameRateNote(double given, double recorded, const std::string& from);
inline const char* cnnOptimizeError(DetectMethod method) {
    return usesCellpose(method) ? "Auto-optimize does not search a detection with Cellpose-SAM. Run without Auto-optimize." :
        usesMax(method) ?
        "neoSoma CNN 1.0 Max has fixed detection settings. Run without Auto-optimize." :
        "neoSoma CNN 1.0 Light has fixed detection settings. Run without Auto-optimize.";
}
// The bins of that size there are room for, at most nbins (at least 1).
int binCount(int T, int nbins, int bin);

// Both run front ends use the same option validation and preprocessing classes.
bool validatePreprocessing(const preprocess::Options& p,bool denoise,std::string& err);
// Converts floats to int16 rounded half-to-even, clamped to [-32768, 32767], with non-finite values mapped to 0.
void floatToInt16RoundEven(const float* src, int16_t* dst, size_t n);

// Extracts an int16 channel image to float (subtracting zero and binning or decimating along x).
void extractChannelToFloat(const int16_t* q, float* b, int W, int H, int Wo, int xbin, bool decimate, float zero,
                           const uint64_t* invalidPlane = nullptr, size_t invalidRowWords = 0, uint8_t* validOut = nullptr, bool maskInvalidToNaN = false,
                           std::vector<uint64_t>* packedInvalid = nullptr);
void accumulateRows(int width, int y0, int y1, const float* values, const std::vector<uint64_t>& bits,
                    double* sum, double* sq, float* bin, int* invalid, int* binInvalid);
void fillNonFiniteBins(std::vector<float>& mov, int nb, int Ly, int Lx);

// neoSoma CNN 1.0 Max reads finite bins only. A pixel has no value in a one-second bin when every frame of it brought
// the pixel in from outside the image (the blocks of a nonrigid correction move further than the rigid shifts the
// margins come from; so does the day alignment), and no pixel has one in a second without a frame. The other detectors
// have their own ways with these (fillNonFiniteBins; neoSoma and Light leave them out). For Max:
//   1. MissingBins counts them while the bins are written;
//   2. maxDetectRegion narrows the region to pixels with a value in 75 % of the bins or more: the rest is the image's
//      edge, where a filled trace would be mostly made up. Refused when too little is left;
//   3. interpolateMissingBins fills what is left, along time.
// 75 %: on synthetic movies (160 x 160 px, 120 bins) with the edge missing in 25 % of the bins, the 32 planes there
// differ by 0.17 to 0.22 on average from the complete movie's, against 0.11 for the same field with 1.22 times the
// noise; with half of the bins missing by 0.36 to 0.43. Where the brightness drifts, the mean of the other bins
// (fillNonFiniteBins) is further off than the line between them.
struct MissingBins {
    int bins = 0, empty = 0;     // added so far; those with no value at any pixel
    std::vector<int> pixels;     // at each pixel, the bins without a value besides the empty ones (no such bin: empty())
    void add(const float* bin, size_t px);
};
struct MaxRegionUse {
    bool missing = false;             // a bin without a value in the region given: what follows is then said (ops, report)
    std::array<int, 4> leftOut{};     // px taken off it at the top, bottom, left and right
    size_t interpolated = 0;          // the pixels left with a bin to fill in
    int empty = 0;                    // the bins with no value at any pixel
};
// region (detectRegion's, in the Ly x Lx image): its largest rectangle of such pixels, each side long enough for Max
// (with the diameter matched as well), and the area's mask cut to it. Untouched when no bin is missing in it. false
// (err): the region, or what is left of it, is too small, or too few bins have a value.
bool maxDetectRegion(const MissingBins& bins, int Ly, int Lx, const DetectOptions& o, DetectRegion& region, MaxRegionUse& use, std::string& err);
// Each pixel's bins without a value: on the line between the bins before and after them, the nearest one's value at the
// ends. A pixel with none at all stays as it is.
void interpolateMissingBins(std::vector<float>& mov, int nb, int Ly, int Lx);
// As ops.json keeps it ("detect_missing") and as a line of the report.
nlohmann::json maxRegionJson(const MaxRegionUse& use);
std::string maxRegionLine(const std::string& plane, const MaxRegionUse& use);
// A parallelism target, never a reason to reject the mandatory one-slot working set.
// availableOverride and the hooks are deterministic regression-test inputs.
struct BinningTestHooks {
    uint64_t availableBytes=UINT64_MAX; bool failAllocation=false;
    uint64_t tempBytes=UINT64_MAX;  // the room taken as free in the temporary folder, for the detection's bins
    mutable uint64_t slotBytes=0; mutable int slots=0,ringSize=0;
};
uint64_t binningMemoryBudget(uint64_t availableOverride=UINT64_MAX);
// PCA shares the Mac's available-memory estimate with binning. Auto-optimize
// also charges its retained detector buffers against this workspace target.
inline size_t pcaWorkspaceBudget() {
#ifdef NEO2P_ACCELERATE
    return size_t(binningMemoryBudget());
#else
    return size_t(1) << 30;
#endif
}
uint64_t linuxAvailableMemory(uint64_t fallback,const std::filesystem::path& proc="/proc",
                              const std::filesystem::path& cgroup="/sys/fs/cgroup");
uint64_t binningSlotBytes(size_t planes,size_t pixels,size_t bytesPerPixel,size_t maskWords,
                         size_t planeOverhead=0,size_t slotOverhead=0);
int boundedBinningSlots(int requested,int count,uint64_t slotBytes,uint64_t budget,int halo=0);
int motionCrop(int current, float rigid, const std::vector<float>& blocks, int bin, int limit);
// suite2p 1.1.0's compute_crop on a plane's rigid shifts (the margins from the motion correction, as
// suite2p's). A frame is bad when it had no clear peak, when it is over 100 times the mean distance from the running
// median (101 frames) of the shifts, or when it moved over 95 % of the range searched. The margin of an axis is its
// largest shift among the other frames, rounded up; half of the frames bad or more: among all of them.
// Two differences: suite2p divides that distance by each frame's correlation over its running median, which a motion
// table does not keep (here 1; a frame of weak correlation is one with no clear peak); and its limit is 10 % of each
// side, here the range this table was searched in (the same 10 % for suite2p's own method). The blocks' shifts are not
// in it, as in suite2p: pixels they bring in from outside are left out frame by frame (the samples' masks).
MotionMargins motionMargins(const core::vproc::PlaneMotion& m, const core::vproc::MotionOptions& o, int W, int H);
// Every plane's ycut / xcut (run px) and motion, from its lane of the table.
void planeCrops(std::vector<PlaneSpec>& planes, const core::vproc::MotionTable& table, const std::vector<std::vector<int>>& lanes, int W, int H, int xbin);
// The px left out of plane p's detection at the top, bottom, left and right, in run px (W x H of them, x binned by xbin):
// fromMotion: p.motion; else the margins given, and the motion's largest shift where that is more (at most a quarter).
std::array<int, 4> detectMargins(const PlaneSpec& p, bool fromMotion, const int given[4], int W, int H, int xbin);
// As ops.json keeps them ("margins": the mode, the px used, and what they come from), and as a line of the report.
nlohmann::json marginsJson(const PlaneSpec& p, bool fromMotion, const int given[4], const std::array<int, 4>& used);
std::string marginsLine(const PlaneSpec& p, bool fromMotion, const std::array<int, 4>& used);

}  // namespace neo2p
