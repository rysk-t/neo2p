// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "error_log.h"

#include <cstdlib>
#include <ctime>
#include <fstream>
#include <mutex>

namespace errorlog {

namespace {
std::mutex mtx;
std::vector<Error> errors;  // not taken yet
}  // namespace

std::filesystem::path directory() {
    const wchar_t* home = _wgetenv(L"USERPROFILE");
    std::filesystem::path dir = home ? std::filesystem::path(home) : std::filesystem::current_path();
    dir /= ".neo2p";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    return dir;
}

void write(const std::string& source, const std::string& message) {
    std::time_t t = std::time(nullptr);
    std::tm tm = *std::localtime(&t);
    char day[16], stamp[32], hms[16];
    std::strftime(day, sizeof(day), "%Y%m%d", &tm);
    std::strftime(stamp, sizeof(stamp), "%Y-%m-%d %H:%M:%S", &tm);
    std::strftime(hms, sizeof(hms), "%H:%M:%S", &tm);

    std::lock_guard<std::mutex> lk(mtx);
    std::ofstream f(directory() / (source + "_" + day + ".txt"), std::ios::app);
    if (f) f << stamp << "  " << message << "\n";
    if (message.rfind("ERROR ", 0) == 0) {
        if (errors.size() >= 100) errors.erase(errors.begin());
        errors.push_back({hms, source, message.substr(6)});
    }
}

std::vector<Error> takeErrors() {
    std::lock_guard<std::mutex> lk(mtx);
    std::vector<Error> out;
    out.swap(errors);
    return out;
}

}  // namespace errorlog
