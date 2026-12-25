// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only
#include "post_run.h"
#include "detection_history.h"
#include "run_path.h"
#include <algorithm>
#include <map>

namespace fs = std::filesystem;
namespace s2pview {

bool samePostPath(const fs::path& a, const fs::path& b) {
#ifdef _WIN32
    return CompareStringOrdinal(a.c_str(), -1, b.c_str(), -1, TRUE) == CSTR_EQUAL;
#else
    return a == b;
#endif
}

fs::path postOutput(const fs::path& results) {
    const auto parent = results.parent_path();
    return samePostPath(parent.filename(), "detection_history") ? parent.parent_path() : results;
}

fs::path postResultPath(const fs::path& given, std::optional<int>& plane) {
    plane.reset();
    auto path = neo2p::normalizedLogicalPath(given);
    if (path.filename().empty() && path.has_relative_path()) path = path.parent_path();
    const auto parent = path.parent_path();
    if (samePostPath(path.filename(), "run.json") && postOutput(parent) != parent) return parent;
    const auto dir = samePostPath(path.filename(), "ops.json") || postOutput(parent.parent_path()) != parent.parent_path()
                         ? parent : path;
    const auto name = dir.filename();
    for (int k = 0; k < 64; ++k) {
        if (!samePostPath(name, "plane" + std::to_string(k))) continue;
        std::error_code ec;
        if (postOutput(dir.parent_path()) != dir.parent_path() || neo2p::runPathExists(dir / "ops.json", ec)) {
            plane = k;
            return dir.parent_path();
        }
        break;
    }
    return path;
}

// A settings file used as a template for another result is still just a spec.
// Replaying it on the original folder must keep its run and plane indices.
bool savedPostRun(const nlohmann::json& spec, const fs::path& results) {
    return spec.contains("run_id") && spec.contains("results") && spec["results"].is_string() &&
           spec.contains("format") && spec["format"] == "neo2p post-process 2" &&
           samePostPath(fs::u8path(spec["results"].get<std::string>()), neo2p::normalizedLogicalPath(results));
}

bool PostRun::matches(const nlohmann::json& settings) const {
    if (!settings.contains("run_id") || settings["run_id"] != id || !settings.contains("planes")) return false;
    const auto& list = settings["planes"];
    if (!list.is_array() || list.size() != planes.size()) return false;
    for (size_t i = 0; i < planes.size(); ++i)
        if (!list[i].contains("plane") || list[i]["plane"] != planes[i]) return false;
    return true;
}

static fs::path planeDir(const fs::path& results, int k) {
    return neo2p::ioPath(results / ("plane" + std::to_string(k)), 64);
}

std::vector<PostRun> postRuns(const fs::path& output, std::string& note) {
    std::vector<PostRun> runs;
    note.clear();
    const auto collect = [&](const fs::path& dir, const std::string& label, const std::map<int, std::string>& ids) {
        const auto first = runs.size();
        for (const auto& [k, id] : ids) {
            auto it = std::find_if(runs.begin() + first, runs.end(), [&](const PostRun& r) { return r.id == id; });
            if (it == runs.end()) {
                runs.push_back({output, dir, id, label, {}, false, {}});
                it = runs.end() - 1;
            }
            it->planes.push_back(k);
            if (!it->history()) {
                std::error_code ec;
                it->signalTimes.push_back(fs::last_write_time(planeDir(dir, k) / "F.npy", ec));
            }
        }
        if (runs.size() > first + 1)
            for (size_t i = first; i < runs.size(); ++i) runs[i].split = true;
    };
    std::map<int, std::string> current;
    for (int k = 0; k < 64; ++k) {
        const auto dir = planeDir(output, k);
        std::error_code ec;
        if (!neo2p::runPathExists(dir / "ops.json", ec) && !ec) continue;
        const auto ref = s2p::planeRunRef(dir);
        if (ref.id) current.emplace(k, *ref.id);
        else note += "Cannot identify " + dir.u8string() + "\n";
    }
    collect(output, {}, current);
    std::string why;
    for (const auto& h : neo2p::detectionHistory(output, why)) {
        const auto dir = neo2p::logicalPath(h.dir);
        if (!h.results) {
            runs.push_back({output, dir, {}, h.label, {}, false, {}});
            continue;
        }
        try {
            std::map<int, std::string> ids;
            for (const auto& p : h.entry.at("planes")) {
                const int k = p.at("plane");
                if (k < 0 || k >= 64 || ids.count(k)) throw std::runtime_error("Invalid history plane");
                if (p.contains("ops") && p["ops"].contains("run_id")) ids[k] = p["ops"].at("run_id").get<std::string>();
                else ids[k] = s2p::planeRunRef(planeDir(dir, k)).id.value_or("");  // earlier metadata
            }
            collect(dir, h.label, ids);
        } catch (const std::exception& e) {
            note += dir.u8string() + ": " + e.what() + "\n";
        }
    }
    note += why;
    return runs;
}

bool PostRun::check(std::string& err) const {
    err.clear();
    if (planes.empty()) return err = "No results in " + results.u8string(), false;
    if (history() && !neo2p::verifyDetectionHistory(output, results, err)) return false;
    for (size_t i = 0; i < planes.size(); ++i) {
        const auto dir = planeDir(results, planes[i]);
        if (!neo2p::checkRunDirectory(dir, err)) return false;
        std::error_code ec;
        if (s2p::planeRunRef(dir).id != id || (!history() &&
            (i >= signalTimes.size() || fs::last_write_time(dir / "F.npy", ec) != signalTimes[i] || ec)))
            return err = "Run changed or missing. Refresh and reopen: " + dir.u8string(), false;
    }
    return true;
}

bool PostRun::canSave(std::string& err) const {
    if (!check(err) || !neo2p::checkRunDirectory(output / "post", err)) return false;
    if (history() && !neo2p::checkRunDirectory(output / "post" / results.filename(), err)) return false;
    if (!history()) {
        for (int k : planes) {
            const auto dir = planeDir(results, k);
            for (const auto* file : {"stat.json", "Fneu.npy", "spks.npy"}) {
                std::error_code ec;
                if (!neo2p::runPathExists(dir / file, ec)) return err = "Missing result: " + (dir / file).u8string(), false;
            }
        }
    }
    return !split || neo2p::checkRunDirectory(postDirectory(), err);
}

bool PostRun::load(std::vector<LoadedPlane>& out, std::string& err) const {
    // Stage all planes before replacing the view. Never fall back to the current
    // result if a selected history was removed or only partially copied.
    if (!check(err)) return false;
    std::vector<LoadedPlane> next;
    try {
        for (int k : planes) {
            LoadedPlane p;
            p.dir = planeDir(results, k);
            p.number = k;
            if (!s2p::loadPlane(p.dir, p.d, err)) return false;
            if (p.d.ops.value("run_id", std::string()) != id || p.d.T <= 0 || p.d.W <= 0 || p.d.H <= 0)
                return err = "Invalid or changed result: " + p.dir.u8string(), false;
            next.push_back(std::move(p));
        }
    } catch (const std::exception& e) {
        return err = e.what(), false;
    }
    out = std::move(next);
    return true;
}

fs::path PostRun::postDirectory() const {
    // History is read-only. Use only enumerated directory names and plane
    // numbers in output paths, never a string from ops or run.json.
    auto dir = output / "post";
    if (history()) dir /= results.filename();
    if (split && !planes.empty()) dir /= "plane" + std::to_string(planes.front());
    return neo2p::ioPath(dir, 96);
}

}  // namespace s2pview
