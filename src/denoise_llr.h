// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
// Experimental Step 8 only; independent of the production pipeline.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace neo2p::denoise {

enum class Method { None, Wiener, MpHard, Optimal };
// Independent experimental alternatives; the default and external score are
// deliberately the original pooled PSD, regardless of which estimator is scored.
enum class Whitening { Global, MotionAnalytic, MotionGrouped, Parity, PatchAnalytic, PatchGrouped };
using ShiftYX = std::array<float,2>;
struct Options {
    Method method = Method::MpHard;  // experimental, not a production default
    int patch = 16, stride = 0;      // 0: half the patch side
    int chunk = 1000, overlap = 200;
    int noisePairs = 192, threads = 0;
    bool ownOnly = false;            // double-precision reference linear algebra and own FFT
    Whitening whitening = Whitening::Global;
    std::vector<ShiftYX> motion;     // T applied shifts in pixels, y/x (global representative)
    // Optional actual nonrigid field at patch center (t,y,x). Thread-safe, read only.
    std::function<ShiftYX(int,float,float)> motionAt;
    int motionBins=5, minGroupPairs=6;
    const std::atomic<bool>* cancel=nullptr; // optional cooperative cancellation (preview)
};

// Lag-one, uncentred correlations (differences / residuals should have zero mean).
// xEven and xOdd distinguish correlations hidden by a stationary 2-D PSD.
struct NoiseStats {
    double variance = 0, x = 0, y = 0, xEven = 0, xOdd = 0, diagonalPlus = 0, diagonalMinus = 0, time = 0;
    uint64_t samples = 0;
};
struct Diagnostics {
    int fftWidth = 0, fftHeight = 0, pairs = 0, patches = 0, rankMin = 0, rankMax = 0, validFrames = 0;
    double rankMean = 0, localNoiseVariance = 0, sure = 0; // per centred, whitened patch entry; hard SURE is a proxy
    double inputMean = 0, outputMean = 0;
    uint64_t zeroMadPixels = 0;
    double scaledVarianceP10 = 0, scaledVarianceP50 = 0, scaledVarianceP90 = 0, scaledVarianceP99 = 0;
    NoiseStats differences, whitenedDifferences, residual, whitenedResidual;
    NoiseStats adaptiveDifferences; // pair-wise model-specific whiteness; ordinary scores remain pooled
    int adaptivePatches=0;
    uint64_t groupedPairs=0, supportedGroups=0, groupedFrames=0, fallbackFrames=0;
    std::vector<float> sigma, psd, wienerGain; // H*W, padded H*(W/2+1); physical noise std, unit-noise PSD, gain
};

// Frame-major float input/output, without clipping; both callbacks run serially.
// read must support random access (noise-statistics prepass); write receives every frame in order.
// valid is empty (all valid) or T bytes; invalid frames never enter statistics or fitting, are copied verbatim.
// Non-power-of-two dimensions use reflected padding in the FFT and patch fitting, then crop the output.
// If fewer than one adjacent valid pair exists, the only defensible result is a copy (pairs == 0).
using Read = std::function<bool(int, float*)>;
using Write = std::function<bool(int, const float*)>;
bool run(int T, int H, int W, const Read& read, const Write& write, const std::vector<uint8_t>& valid,
         const Options& options, Diagnostics& diag, std::string& error);
// Score an existing result against the original input, using exactly the same empirical
// input noise model and residual sampling as run(). No denoising is performed. Rank/SURE
// cannot be recovered from arbitrary output. observe is optional, receives valid frames only.
using Observe = std::function<void(int, const float*, const float*)>;
bool compare(int T, int H, int W, const Read& input, const Read& result, const std::vector<uint8_t>& valid,
             const Options& options, Diagnostics& diag, uint64_t& changedInvalid, const Observe& observe,
             std::string& error);
const char* name(Method method);
const char* name(Whitening whitening);

} // namespace neo2p::denoise
