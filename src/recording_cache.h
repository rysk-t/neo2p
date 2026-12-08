// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// What the window keeps of a recording in <its folder>\_cached (recording.h's cacheDir), so that opening it again does
// not compute it again: the recording's least values, each pixel's, its projections. Each file starts with a line of
// JSON saying what it was made of (the recording's files by size and time, the motion correction's file, ...) and is
// used only while that still holds. The same files as the earlier viewer's (the two read each other's).
#pragma once

#include <atomic>
#include <filesystem>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "recording.h"
#include "recording_process.h"

namespace neo2p::core::vproc {

// Observation identity for cached statistics and traces. Version 5 also
// avoids expanding partial single-IFD frames.csv rows into unrelated pages.
constexpr int kObservationVersion = 5;

// A file by its size and time of writing ("" when it is not there): what a cache was made from.
std::string fileStamp(const std::filesystem::path& f);
// The recording's data files by name, size and time.
std::string recordingStamp(const Recording& r);

// A cache file: `head` as one line of JSON, then `bytes` of data. Written under a temporary name first.
bool saveCache(const std::filesystem::path& f, const nlohmann::json& head, const void* data, size_t bytes);
// Read when its first line has every key of `want` with the same value; head: that line, data: the rest.
bool loadCache(const std::filesystem::path& f, const nlohmann::json& want, nlohmann::json& head, std::vector<char>& data);

// Planes by frame as chosen in the window, kept for the next time (recording.h's planesByFrameFile; 1 = none).
bool savePlanesByFrame(const Recording& r, const Entry& e, int n);

// Each plane's and channel's least value over every t and Z ([plane][channel], as valueOf gives it; zeros, which are no
// data, and filled blocks left out; 0 where there is none): the display's Subtract min. progress: t * Z + z done.
std::vector<std::vector<int>> recordingMin(const Recording& r, const std::atomic<bool>* cancel, std::atomic<int>* progress);
// recordingMin kept as _cached\<name>_min.json. fromCache: read from it.
std::vector<std::vector<int>> cachedMin(const Recording& r, const std::atomic<bool>* cancel, std::atomic<int>* progress,
                                        bool* fromCache = nullptr);
// recordingPixelMin (recording_process.h) kept as _cached\<name>_pxmin.u16.
PixelMin cachedPixelMin(const Recording& r, const std::atomic<bool>* cancel, std::atomic<int>* progress, bool* fromCache = nullptr);

// projectAll's projections `modes` (1 mean, 2 max, 3 std) over time (at Z step `at`) or over Z (at time `at`), each
// [signal][y][x], kept as _cached\<name>_proj_<mode>_over<T|Z>_at<n>[_mc2]_obs5[_n<frames>].f32 (with pictures of them beside,
// .png) and read from there when they are of the same recording and motion correction (motionStamp: its file's
// fileStamp; "" = not saved, then nothing is kept). fromCache: how many were read. maxFrames: as projectAll's.
std::vector<std::vector<float>> cachedProjections(const Recording& r, bool overT, int at, const std::vector<int>& modes,
                                                  const MotionTable* m, const std::string& motionStamp,
                                                  const std::atomic<bool>* cancel, std::atomic<int>* progress, int* fromCache = nullptr,
                                                  int maxFrames = 0, const ViewScan* scan = nullptr);

}  // namespace neo2p::core::vproc
