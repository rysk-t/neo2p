// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The ROIs' stat written as suite2p's stat.npy (a numpy object array of dicts, pickled; np.load(allow_pickle=True)
// gives what suite2p's GUI and scripts read) and as stat.json (the same fields, for anything else), and read back.
#pragma once

#include <filesystem>
#include <cstdint>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

#include "detect.h"

namespace neo2p {

// Detector settings are repeated at the top level and in ops.detect for replay.
nlohmann::json detectJson(const DetectOptions& options);
void addCnnMetadata(nlohmann::json& metadata, const DetectOptions& options, const DetectOutput& result);
std::string cnnReport(const CnnRun& run);
// Cellpose-SAM's part of a run (alone, or joined to Max's or Suite2p's ROIs): what ran and what the joining did.
void addCellposeMetadata(nlohmann::json& metadata, const DetectOptions& options, const DetectOutput& result);
std::string cellposeReport(const DetectOptions& options, const CellposeRun& run);

// Record the model even when another classifier supplies the initial Cell labels.
void addSomaMetadata(nlohmann::json& metadata, const DetectOptions& options, const DetectOutput& result,
                     const std::vector<uint8_t>& frameRead = {});

// Every ROI's roughness and solidity (RoiStat) from its pixels, the pixels umY x umX µm (1 x 1: unknown); only those
// not computed yet unless all.
void shapeStats(std::vector<RoiStat>& stat, double umY, double umX, bool all = false);

bool writeOpsNpy(const std::filesystem::path& dir, const nlohmann::json& ops, std::string& err,
                 const std::filesystem::path& stagedFile = {});
bool writeStatNpy(const std::filesystem::path& file, const std::vector<RoiStat>& stat, std::string& err);
bool writeStatJson(const std::filesystem::path& file, const std::vector<RoiStat>& stat, std::string& err);
// stat.json (ours, or suite2p's stat converted: ypix, xpix, lam, med and whatever else is there).
bool readStatJson(const std::filesystem::path& file, std::vector<RoiStat>& stat, std::string& err);

}  // namespace neo2p
