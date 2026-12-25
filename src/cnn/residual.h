// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#pragma once
#include "cnn/project.h"
#include "detect.h"

#include <array>
#include <filesystem>
#include <memory>
#include <vector>

namespace neo2p::cnn::residual {

inline constexpr char name[] = "neoSoma CNN 1.0 Max";
inline constexpr char modelId[] = "residual-64x8-v1";
// Of the built-in weights, res/neosoma_cnn_max.bin (checked when they are embedded).
inline constexpr char weightsSha256[] = "f008ae303e60f4d5a27ea59662ab835689bd3f0bdc0b38917f6e6e7362b8497f";
// Max 1.0N: this network with weights trained with added noise (res/neosoma_cnn_max_n.bin). Chosen by
// DetectOptions::cnnModel; Max 1.1ribo-beta, the third choice, is another network (cnn/max11.h).
inline constexpr char nameN[] = "neoSoma CNN Max 1.0N";
inline constexpr char weightsSha256N[] = "8ac62c93ae8c3c7d0ae75e1905de203a952ebdc1166ad753b5ecd9e329334bbf";
inline constexpr int channels = 32, pad = 64, stride = 2, directions = 8;
inline constexpr int patch = 15, window = 2 * patch, minArea = 14, peakSize = 5;
inline constexpr int nmsPercent = 42;
inline constexpr float centerCut = .40f, maskCut = .50f;
inline constexpr const char* channelNames[channels] = {
    "mean", "mean_local_6", "mean_local_12", "sd", "sd_local", "pnr", "skew",
    "corr_r1", "corr_r3", "corr_r6", "corr_r3_anisotropy", "corr_r6_anisotropy",
    "ref_similarity", "ref_min_similarity", "ref_vector_rms", "ref_direction_difference",
    "mean_local_sd", "mean_sharp", "log_peak", "log_min", "temporal_lag",
    "outer_slope", "outer_corr", "spatial_sd", "local_peak_5", "local_peak_11",
    "local_sd_5", "local_sd_11", "neighbor_corr_5", "neighbor_corr_11",
    "event_projection_5", "event_projection_11"
};

using Values = std::vector<float>;
struct Model;

// Only --detect --cnn-diagnostics retains these arrays. All images here are
// crop-relative, channel first and in the original orientation.
struct Diagnostics {
    Values features, smoothed, centersByView, centerMean, regions;
    std::vector<int64_t> grid;
};

// Pin the checked model for every plane of one run, before reading the video.
// No model is opened when displaying saved results or loading a preset. An empty path is
// the built-in model. A path that cannot be used is an error, never replaced by it.
bool prepare(DetectOptions& options, std::string& err);

// The viewer calls this only on an explicit Max selection. Never substitute
// a different file for a path or hash restored from a run or preset. When no file is
// selected the path stays empty, which is the built-in model.
enum class WeightSearch { Unchanged, Selected, Missing, Multiple, Invalid };
WeightSearch selectAdjacentWeights(const std::filesystem::path& exeDirectory,
                                   std::string& path, std::string& sha256);
// The first of these folders that does not report Missing decides; folders
// that do not exist are skipped. A later folder never overrides an earlier
// folder's ambiguous or invalid model.
WeightSearch selectWeights(const std::vector<std::filesystem::path>& folders,
                           std::string& path, std::string& sha256);

// A GUI run moves previous planes aside even before it starts reading its source.
bool safeForRun(const DetectOptions& options, const std::filesystem::path& output,
                const std::vector<int>& planes, std::string& err);

bool detect(Values& movie, int bins, int h, int w, int y0, int x0, int fullH, int fullW,
            const DetectOptions& options, DetectOutput& out, std::string& err, Cancel cancel);

}  // namespace neo2p::cnn::residual
