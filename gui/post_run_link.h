// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include "error_log.h"
#include "export_file.h"
#include <fstream>
#include <optional>
#include <vector>
#include <windows.h>
#ifndef _WIN32
#include <signal.h>
#endif
#include <nlohmann/json.hpp>

namespace neo2p::core::gui {

// The viewer launches extraction and Post-process in separate processes. Only
// the viewer which launched this extraction has its PID. Never write selection
// state into a recording, an archived run or the user's saved preferences.
class PostRunLink {
    std::filesystem::path file_;

    static std::filesystem::path file(unsigned long pid) {
        return errorlog::directory() / ("extraction-" + std::to_string(pid) + ".json");
    }
    static bool running(unsigned long pid) {
#ifdef _WIN32
        HANDLE process = OpenProcess(SYNCHRONIZE, FALSE, pid);
        if (!process) return false;
        const bool alive = WaitForSingleObject(process, 0) == WAIT_TIMEOUT;
        CloseHandle(process);
        return alive;
#else
        return kill(pid, 0) == 0;
#endif
    }
    static nlohmann::json files(const std::vector<std::filesystem::path>& session) {
        auto paths = nlohmann::json::array();
        for (const auto& p : session) paths.push_back(normalizedLogicalPath(p).u8string());
        return paths;
    }

public:
    ~PostRunLink() { clear(); }
    void clear() {
        if (file_.empty()) return;
        std::error_code ec;
        removeRunEntry(file_, ec);
        file_.clear();
    }
    void show(const std::vector<std::filesystem::path>& session, const std::filesystem::path& results,
              const std::string& id) {
        const auto dest = file(GetCurrentProcessId());
        vproc::ExportFile tmp;
        std::string err;
        if (tmp.create(dest, err)) {
            std::ofstream out(tmp.path, std::ios::binary);
            out << nlohmann::json{{"files", files(session)}, {"results", normalizedLogicalPath(results).u8string()}, {"run_id", id}}.dump();
            out.close();
            if (out && tmp.publish(dest, err)) {
                file_ = dest;
                return;
            }
        }
        clear();
    }
    static bool read(unsigned long pid, const std::vector<std::filesystem::path>& session,
                     std::filesystem::path& results, std::optional<std::string>& id) {
        if (!pid || !running(pid)) return false;
        std::ifstream in(file(pid), std::ios::binary);
        if (!in) return false;
        const auto j = nlohmann::json::parse(in, nullptr, false);
        if (!j.is_object() || j.value("files", nlohmann::json()) != files(session) ||
            !j.contains("results") || !j["results"].is_string() || !j.contains("run_id") || !j["run_id"].is_string()) return false;
        results = std::filesystem::u8path(j["results"].get<std::string>());
        id = j["run_id"].get<std::string>();
        return true;
    }
};

}  // namespace neo2p::core::gui
