// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// A window's job on a thread of its own (a projection, the export, the extraction's run, ...), started so that an
// exception on the way ends the job and not the program (2026-11-27). An exception that leaves a thread's function
// calls std::terminate: the program is gone at once, which Windows reports as a crash and macOS as "quit
// unexpectedly" (the earlier viewer's jobs were started bare; running out of memory on a large recording, or a file that
// cannot be written, was enough). Here it is caught, written to the log, and handed to `failed`, which marks the job
// done with that error, as the job's own end would.
#pragma once

#include <exception>
#include <string>
#include <thread>
#include <utility>

#include "error_log.h"

namespace neo2p::core::gui {

// what: the job's name for the log. failed(message): on the job's thread, in place of the rest of fn.
template <class Failed, class Fn>
std::thread jobThread(const char* what, Failed failed, Fn fn) {
    return std::thread([what, failed = std::move(failed), fn = std::move(fn)]() mutable {
        std::string why;
        try {
            fn();
            return;
        } catch (const std::exception& e) {
            why = e.what();
        } catch (...) {
            why = "unknown error";
        }
        try {
            const std::string msg = std::string(what) + " failed: " + why;
            errorlog::write("neo2p-view", "ERROR " + msg);
            failed(msg);
        } catch (...) {  // nothing more can be said
        }
    });
}

}  // namespace neo2p::core::gui
