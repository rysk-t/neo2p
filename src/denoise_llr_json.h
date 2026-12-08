// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
#pragma once
#include "denoise_llr.h"
#include <nlohmann/json.hpp>

namespace neo2p::denoise {
inline nlohmann::json statsJson(const NoiseStats& s) {
    return {{"variance",s.variance},{"lag_x",s.x},{"lag_y",s.y},{"lag_x_even",s.xEven},{"lag_x_odd",s.xOdd},
            {"lag_diagonal_plus",s.diagonalPlus},{"lag_diagonal_minus",s.diagonalMinus},{"lag_time",s.time},{"samples",s.samples}};
}
inline nlohmann::json diagnosticsJson(const Diagnostics& d,const Options& o) {
    using J=nlohmann::json;
    return {{"method",name(o.method)},{"patch",o.patch},{"stride",o.stride?o.stride:o.patch/2},
            {"chunk",o.chunk},{"overlap",o.overlap},{"fft_shape",{d.fftHeight,d.fftWidth}},{"valid_frames",d.validFrames},
            {"noise_pairs",d.pairs},{"patches",d.patches},{"rank_mean",d.patches?J(d.rankMean):J()},
            {"noise_scale","max(Gaussian MAD, sqrt(median of local blocks of squared differences)); RMS fallback for zero block median"},
            {"zero_mad_pixels",d.zeroMadPixels},{"scaled_difference_variance_quantiles",{{"p10",d.scaledVarianceP10},{"p50",d.scaledVarianceP50},{"p90",d.scaledVarianceP90},{"p99",d.scaledVarianceP99}}},
            {"rank_min",d.patches?J(d.rankMin):J()},{"rank_max",d.patches?J(d.rankMax):J()},
            {"local_noise_variance",d.patches?J(d.localNoiseVariance):J()}, {"sure_per_entry",d.patches?J(d.sure):J()},
            {"sure_note","spectral local-divergence patch risk; hard cut is discontinuous, whitening and overlap are estimated; not an unbiased global risk"},
            {"input_mean",d.inputMean},{"output_mean",d.outputMean},{"differences",statsJson(d.differences)},
            {"whitened_differences",statsJson(d.whitenedDifferences)},{"residual",statsJson(d.residual)},
            {"whitened_residual",statsJson(d.whitenedResidual)}};
}
} // namespace neo2p::denoise
