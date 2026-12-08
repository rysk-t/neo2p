// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE).
#pragma once
#include "extract.h"
#include "motion_correct.h"
#include "day_align.h"
#include <atomic>

namespace neo2p {

// The signal before motion interpolation, with its measured inverse warp.
// Variance is optional: fill it only when non-null (independent input samples).
using RawTraceFrame=std::function<bool(int t,float* raw,float* variance,core::motion::Result& shift)>;
struct RawTraceDiagnostics {
    // n x T; effective weight mass and sum of squares after duplicate indices
    // have been merged. The optional variance predicts w^T diag(var) w.
    std::vector<float> cellMass,neuMass,cellSq,neuSq,cellVariance,neuVariance;
};
// Transpose the geometric transform onto the masks, rather than the movie.
// Raw grid W x H -> motion -> xbin -> optional day alignment -> ROI grid.
// Motion clamps at edges (same as float registration); day alignment outside
// its field contributes zero, just as the registered movie with zero fill.
// No additional renormalization: original mask weights are conserved except
// for the zero-filled day-alignment samples. Missing frames stay NaN.
bool extractRawTraces(const Masks& masks,int T,int W,int H,int xbin,
    const core::dayalign::Map* align,RawExtractMode mode,const RawTraceFrame& read,
    int threads,const std::atomic<bool>& cancel,std::vector<float>& F,std::vector<float>& Fneu,
    RawTraceDiagnostics& diagnostics,bool predictVariance,std::string& err);

} // namespace neo2p
