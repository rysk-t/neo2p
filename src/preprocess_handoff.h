#pragma once
// Advanced preprocess -> Signal extraction: with "Use this setting for Signal extraction" on, the
// Advanced preprocess window saves its run settings and names the file in <first recording's folder>\_cached\
// advanced_preprocess_for_extraction_<session>.json, with the recordings it is for. A Signal extraction window open on the same
// recordings loads that file by itself (it looks once a second), as if it were given with Load settings...; turning the
// option off removes the file, and the window then drops the settings it loaded from it.
#include "run_path.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

#include <nlohmann/json.hpp>

namespace neo2p::preprocess {

inline nlohmann::json handoffSession(const std::vector<std::filesystem::path>& session) {
    nlohmann::json s = nlohmann::json::array();
    for (const auto& p : session) s.push_back(neo2p::normalizedLogicalPath(p).u8string());
    return s;
}

// The file for a session: in _cached beside its first recording (inside it when the recording is a folder), one per
// session (its recordings in order, FNV-1a of their paths), so that recordings of one folder do not share one.
inline std::filesystem::path handoffFile(const std::vector<std::filesystem::path>& session) {
    namespace fs = std::filesystem;
    if (session.empty()) return {};
    const fs::path& first = session.front();
    std::error_code ec;
    const fs::path dir = fs::is_directory(neo2p::ioPath(first), ec) ? first : first.parent_path();
    uint64_t h = 1469598103934665603ull;
    for (const unsigned char c : handoffSession(session).dump()) h = (h ^ c) * 1099511628211ull;
    char name[64];
    std::snprintf(name, sizeof(name), "advanced_preprocess_for_extraction_%016llx.json", (unsigned long long)h);
    return dir / "_cached" / name;
}

inline bool writeHandoff(const std::vector<std::filesystem::path>& session, const std::filesystem::path& settings, std::string& err) {
    namespace fs = std::filesystem;
    if (session.empty()) return err = "No recording", false;
    const fs::path file = handoffFile(session);
    std::error_code ec;
    fs::create_directories(neo2p::ioPath(file.parent_path()), ec);
    const nlohmann::json j = {{"format", "neo2p advanced preprocess for signal extraction 1"},
                              {"session", handoffSession(session)},
                              {"settings", neo2p::normalizedLogicalPath(settings).u8string()}};
    const fs::path tmp = file.string() + ".tmp";
    {
        std::ofstream f(neo2p::ioPath(tmp));
        f << j.dump(2) << '\n';
        if (!f) return err = "Cannot write " + file.u8string(), false;
    }
    fs::rename(neo2p::ioPath(tmp), neo2p::ioPath(file), ec);
    if (ec) return fs::remove(neo2p::ioPath(tmp), ec), err = "Cannot write " + file.u8string(), false;
    return true;
}

// The settings file handed to these recordings; empty when there is none (no file, or another session's); nothing when
// the file is there but could not be read just now (being replaced, or held by another program): to be looked at again.
inline std::optional<std::string> readHandoff(const std::vector<std::filesystem::path>& session) {
    if (session.empty()) return std::string();
    const std::filesystem::path file = neo2p::ioPath(handoffFile(session));
    std::error_code ec;
    if (!std::filesystem::exists(file, ec)) return ec ? std::nullopt : std::optional<std::string>(std::string());
    try {
        std::ifstream f(file);
        if (!f) return std::nullopt;
        nlohmann::json j;
        f >> j;
        if (j.value("format", std::string()) != "neo2p advanced preprocess for signal extraction 1" || j.at("session") != handoffSession(session))
            return std::string();
        return j.at("settings").get<std::string>();
    } catch (...) {
        return std::nullopt;
    }
}

// The file removed when it still names `settings` (another window's own handing over is left).
inline void removeHandoff(const std::vector<std::filesystem::path>& session, const std::string& settings) {
    if (session.empty() || settings.empty()) return;
    const auto h = readHandoff(session);
    std::error_code ec;
    if (h && *h == settings) std::filesystem::remove(neo2p::ioPath(handoffFile(session)), ec);
}

}  // namespace neo2p::preprocess
