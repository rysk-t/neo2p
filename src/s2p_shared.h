// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// What neo2p --run (pipeline.cpp) and the window's extraction (s2p_run.cpp) share (2026-11-28; until then each had its own
// copy): suite2p's enhanced mean image and its 2-D median, a ROI's size and the small ones made not cells, the presets'
// settings, suite2p's bin size. Names that neither file's own (RunOptions, PlaneSpec, ...) clash with, so both include it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <nlohmann/json_fwd.hpp>

#include "detect.h"
#include "extract.h"
#include "preprocess.h"

namespace neo2p::core::motion {
class ThreadPool;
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
    int margin[4] = {0, 0, 0, 0};
    ExtractOptions extract;
};
// The RCaMP3 preset (; tau 1.5 and threshold_scaling 0.5 from a curated
// run, 2026-11-11): x binned by 2, denoise, high_pass 50, margins 20 / 4 / 16 / 16, diameter 10 px, spatial_scale 1.
PresetSettings rcamp3Settings();
// jGCaMP7f (2026-11-13): suite2p's defaults with x as recorded, tau 0.7, diameter 10 px.
PresetSettings jgcamp7fSettings();

// suite2p's bin size (int(max(1, nframes // nbins, round(tau * fs)))), or given when > 0; at most T.
int suite2pBinSize(int T, int nbins, double tau, double fs, int given);
// The CNN was trained with one-second bins. Respect explicit bins and the run's bin budget.
int detectionBinSize(DetectMethod method, int T, int nbins, double tau, double fs, int given);
inline constexpr char cnnOptimizeError[] = "neoSoma CNN has fixed detection settings. Run without Auto-optimize.";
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
// A parallelism target, never a reason to reject the mandatory one-slot working set.
// availableOverride and the hooks are deterministic regression-test inputs.
struct BinningTestHooks {
    uint64_t availableBytes=UINT64_MAX; bool failAllocation=false;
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

}  // namespace neo2p
