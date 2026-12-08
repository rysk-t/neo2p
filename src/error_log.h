// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// Appends log and error lines to %USERPROFILE%\.neo2p\<name>_YYYYMMDD.txt (neo2p-view writes there; its settings
// and lists are kept there too).
#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace errorlog {

std::filesystem::path directory();  // %USERPROFILE%\.neo2p (created on demand)
// Thread-safe. `source` names the program (e.g. "neo2p-view"), used as the file name prefix.
void write(const std::string& source, const std::string& message);

// The lines written with "ERROR " in front, from any thread of this process, kept until taken (a GUI
// shows them: the acquisition software's error dialog, 2026-10-28). The oldest are dropped past 100.
struct Error {
    std::string time;     // HH:MM:SS
    std::string source;   // as given to write() ("neo2p-view", ...)
    std::string message;  // without "ERROR "
};
std::vector<Error> takeErrors();

}  // namespace errorlog
