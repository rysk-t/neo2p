// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include <filesystem>
#include <string>
#include <vector>
#include <optional>
#include <functional>
#include <nlohmann/json.hpp>

namespace neo2p {
struct DetectionHistory {
    std::filesystem::path dir;
    nlohmann::json entry;
    uintmax_t bytes=0;
    bool results=false;
    std::string label;
};
// Test-only I/O fault injection; normal callers use diskSpace and real copies.
struct HistoryTestHooks {
    std::optional<uintmax_t> available;
    std::function<void(size_t)> beforeCopy;
};
std::vector<std::string> runResultFiles(const std::filesystem::path& plane,bool classifierWritten=true);
std::string restoreMovieWarning(const std::filesystem::path& output,const nlohmann::json& entry);
// Known result files only; current-result backups additionally retain curation.
bool historyMovie(const std::filesystem::path& file);
bool snapshotDetection(const std::filesystem::path& output,nlohmann::json entry,
                       std::filesystem::path& saved,std::string& err,const HistoryTestHooks* hooks=nullptr);
std::vector<DetectionHistory> detectionHistory(const std::filesystem::path& output,std::string& err);
// Check a selected snapshot without restoring or changing any results.
bool verifyDetectionHistory(const std::filesystem::path& output,const std::filesystem::path& entry,std::string& err);
bool deleteDetectionHistory(const std::filesystem::path& output,const std::filesystem::path& entry,std::string& err);
// Refuses incomplete snapshots. Saves all current results before replacing anything;
// rollback restores the current files if installation fails. Movies are never touched.
bool restoreDetectionHistory(const std::filesystem::path& output,const std::filesystem::path& entry,
                             std::string& report,std::string& err,const HistoryTestHooks* hooks=nullptr);
// Presets use a caller-supplied directory so tests never touch the user's presets.
bool saveSignalPreset(const std::filesystem::path& directory,const std::string& name,
                      const nlohmann::json& settings,bool overwrite,std::string& err);
bool readSignalPreset(const std::filesystem::path& file,nlohmann::json& settings,std::string& err);
bool deleteSignalPreset(const std::filesystem::path& directory,const std::string& name,std::string& err);
}
