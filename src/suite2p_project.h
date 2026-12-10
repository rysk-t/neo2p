// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
//
// A suite2p project opened as a neo2p result (opened, edited and given back, so that suite2p opens it
// again; by the same means as one of neo2p's own runs). suite2p's plane folder (ops.npy, stat.npy, F.npy, Fneu.npy,
// spks.npy, iscell.npy; suite2p 0.14 and 1.x) is read where it is: neo2p's own files are put beside suite2p's (ops.json,
// stat.json, meanImg.npy, meanImgE.npy, Vcorr.npy, max_proj.npy), ops.json marked "suite2p_import". The plane is then
// read and edited as any result (s2p::loadPlane and the edits of s2p_run.h), with these differences while it is marked:
//   - ops.npy is suite2p's and never written;
//   - stat.npy is written with suite2p's own entries: a ROI that stays keeps its dictionary as suite2p wrote it (every
//     key, neuropil_mask and those of later versions too), a ROI added gets one of neo2p's statistics;
//   - redcell.npy, F_chan2.npy and Fneu_chan2.npy (one row a ROI) follow the ROIs taken out and put back; a ROI added
//     has no second-channel values there (redcell 0, traces NaN);
//   - before a file of suite2p's is first replaced, it is copied to suite2p_original\ in the plane folder.
// suite2p changing stat.npy or ops.npy afterwards (its size or time differs from what ops.json holds) is read again the
// next time the folder opens; a ROI's "manual" mark and type are kept where its pixels are the same.
#pragma once
#include <filesystem>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "detect.h"

namespace neo2p::suite2p {

inline constexpr const char* kMark = "suite2p_import";
inline constexpr const char* kOriginals = "suite2p_original";

// ops.json of a plane read from suite2p's files.
inline bool imported(const nlohmann::json& ops) { return ops.is_object() && ops.contains(kMark) && ops.at(kMark).is_object(); }

// The suite2p folder (the one holding plane0, plane1, ...) that `given` is, is in, or is a file of (stat.npy, ops.npy
// ... of a plane folder): a plane there has suite2p's ops.npy and stat.npy and no ops.json of neo2p's own. False: none.
// `plane`: the plane folder `given` names (itself, or the one its file is in), empty where it names the whole project:
// the plane to show, and the one an edit is then made in (2026-12-10: plane1\stat.npy opened plane0).
bool findProject(const std::filesystem::path& given, std::filesystem::path& root, std::filesystem::path* plane = nullptr);

// neo2p's files made, or made again where suite2p's changed, for every plane<k> of root that is suite2p's. Planes of
// neo2p's own and folders without suite2p's files are left alone. report: what was read ("" when nothing was written).
bool refresh(const std::filesystem::path& root, std::string& report, std::string& err);
bool refreshPlane(const std::filesystem::path& plane, std::string& report, std::string& err);

// An edit of a marked plane staged (s2p_run.cpp's saveRoiEdit): stage\stat.npy (and stage\junk\stat.npy when junk is
// given and not empty) with suite2p's entries kept, the second channel's tables for the new ROI order, and ops' mark
// updated for the stat.npy staged. planeFiles / junkFiles: the tables staged besides stat.npy (names in dir and in
// dir\junk).
bool stageEdit(const std::filesystem::path& dir, const std::filesystem::path& stage, const std::vector<RoiStat>& stat,
               const std::vector<RoiStat>* junk, nlohmann::json& ops, std::vector<std::string>& planeFiles, std::vector<std::string>& junkFiles,
               std::string& err);
// The second channel's tables, one row a ROI.
const std::vector<std::string>& rowTables();
// suite2p's files about to be replaced, copied once to dir\suite2p_original (those not yet there).
bool keepOriginals(const std::filesystem::path& dir, const std::vector<std::string>& names, std::string& err);

}  // namespace neo2p::suite2p
