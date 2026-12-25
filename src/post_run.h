// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include "s2p_view.h"

namespace s2pview {

// A snapshot and the current (possibly curated) copy can have the same run_id.
// A partial rerun can also leave several different run_ids in one directory.
struct PostRun {
    std::filesystem::path output, results;  // run_index.json and movies; this selection's plane folders
    std::string id, label;                  // empty ID for legacy / imported data
    std::vector<int> planes;                // actual plane numbers; empty for settings-only entries
    bool split = false;
    std::vector<std::filesystem::file_time_type> signalTimes;  // current results can be replaced, even without IDs

    bool history() const { return results != output; }
    bool same(const PostRun& other) const {
        return results == other.results && id == other.id && planes == other.planes && signalTimes == other.signalTimes;
    }
    bool matches(const nlohmann::json& settings) const;
    bool load(std::vector<LoadedPlane>& out, std::string& err) const;
    bool check(std::string& err) const;
    bool canSave(std::string& err) const;
    std::filesystem::path postDirectory() const;
};

// A run.json or a plane inside a snapshot also explicitly names that result.
std::filesystem::path postResultPath(const std::filesystem::path& given, std::optional<int>& plane);
std::filesystem::path postOutput(const std::filesystem::path& results);
bool samePostPath(const std::filesystem::path& a, const std::filesystem::path& b);
bool savedPostRun(const nlohmann::json& spec, const std::filesystem::path& results);
std::vector<PostRun> postRuns(const std::filesystem::path& output, std::string& note);

}  // namespace s2pview
