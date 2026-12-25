// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
#pragma once

#include "run_path.h"
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <filesystem>
#include <string>
#include <cstdint>
#include <functional>
#include <mutex>
#include <system_error>
#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace neo2p::core::vproc {
// Serialize cooperating writers through rollback, including across processes.
class ExportLock {
public:
    ExportLock() = default;
    ExportLock(const ExportLock&) = delete;
    ~ExportLock() {
#ifdef _WIN32
        if (owned) ReleaseMutex(handle);
        if (handle) CloseHandle(handle);
#else
        if (fd >= 0) close(fd);
#endif
    }
    bool acquire(const std::filesystem::path& dest, std::string& err) {
        namespace fs = std::filesystem;
        std::error_code ec;
        const auto absolute = neo2p::absolutePath(neo2p::logicalPath(dest), ec);
        if (ec) return err = ec.message(), false;
        auto parent = fs::weakly_canonical(absolute.parent_path(), ec);
#ifdef _WIN32
        if(ec&&absolute.native().size()>=248){parent=absolute.parent_path();ec.clear();}
#endif
        if (ec) return err = ec.message(), false;
        auto key = (parent / absolute.filename()).native();
#ifdef _WIN32
        if (!CharLowerBuffW(key.data(), static_cast<DWORD>(key.size())))
            return err = "Cannot normalize export destination", false;
#endif
        uint64_t hash = 14695981039346656037ULL;
        for (auto c : key) hash = (hash ^ static_cast<uint64_t>(c)) * 1099511628211ULL;
        const auto name = "neo2p_export_" + std::to_string(hash);
#ifdef _WIN32
        const auto wide = L"Local\\" + std::wstring(name.begin(), name.end());
        handle = CreateMutexW(nullptr, FALSE, wide.c_str());
        if (handle) {
            const DWORD result = WaitForSingleObject(handle, INFINITE);
            owned = result == WAIT_OBJECT_0 || result == WAIT_ABANDONED;
        }
        if (owned) return true;
#else
        auto temp = fs::temp_directory_path(ec);
        if (ec) temp = "/tmp";
#ifdef __APPLE__
        // TMPDIR names no folder: the user's own temporary folder, which TMPDIR names unless changed, so that the lock
        // is still the one other runs take.
        char own[PATH_MAX];
        if (const size_t n = ec ? confstr(_CS_DARWIN_USER_TEMP_DIR, own, sizeof own) : 0; n > 0 && n <= sizeof own) temp = own;
#endif
        // Keep the inode so all waiters (including future openers) use one lock.
        fd = open((temp / name).c_str(), O_CREAT | O_RDWR | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd >= 0) {
            do { if (flock(fd, LOCK_EX) == 0) return true; } while (errno == EINTR);
        }
#endif
        return err = "Cannot lock export destination " + dest.u8string(), false;
    }
private:
#ifdef _WIN32
    HANDLE handle = nullptr;
    bool owned = false;
#else
    int fd = -1;
#endif
};

struct ExportFile {
    std::filesystem::path path;
    ExportFile() = default;
    ExportFile(const ExportFile&) = delete;
    ~ExportFile() {
        if (!path.empty()) {
            std::error_code ec;
            neo2p::removeRunEntry(path, ec);
        }
    }
    bool create(const std::filesystem::path& dest, std::string& err) {
        static std::atomic<unsigned long long> sequence{0};
        for (;;) {
            // A valid destination may already use nearly all 255 characters
            // of a filesystem component. Reserve a short independent leaf in
            // the same directory (and volume), not a suffix of that leaf.
            auto candidate = dest.parent_path() / std::filesystem::u8path(".neo2p.part." +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "." + std::to_string(sequence++));
            if(candidate.filename()==dest.filename())continue;
            candidate=neo2p::ioPath(candidate);
#ifdef _WIN32
            FILE* handle = _wfopen(candidate.c_str(), L"wbx");
#else
            FILE* handle = std::fopen(candidate.c_str(), "wbx");
#endif
            if (handle) {
                path.swap(candidate);
                if (!std::fclose(handle)) return true;
            } else if (errno == EEXIST) continue;
            err = "Cannot create temporary output for " + dest.u8string();
            return false;
        }
    }
    bool publish(const std::filesystem::path& dest, std::string& err) {
        std::error_code ec;
        neo2p::renameRunEntry(path,dest,ec,true);
        if (ec) return err = "Cannot publish " + dest.u8string() + ": " + ec.message(), false;
        path.clear();
        return true;
    }
};
inline bool publishExport(ExportFile& output, const std::filesystem::path& path,
                          ExportFile& csv, const std::filesystem::path& list,
                          const std::atomic<bool>& cancel, std::string& err,
                          const std::function<void()>& beforePublish = {}) {
    namespace fs = std::filesystem;
    const bool hasList = !csv.path.empty();
    ExportFile previous;
    static std::mutex publishMutex;
    std::lock_guard<std::mutex> guard(publishMutex);
    std::error_code ec;
    ExportLock lock;
    if (!lock.acquire(list, err)) return false;
    const bool hadList = neo2p::runPathExists(list, ec);
    if (ec) return err = ec.message(), false;
    if (hadList) {
        if (!fs::is_regular_file(neo2p::ioPath(list), ec)) return err = "Invalid missing list destination", false;
        if (!previous.create(list, err)) return false;
        fs::copy_file(neo2p::ioPath(list), previous.path, fs::copy_options::overwrite_existing, ec);
        if (ec) return err = ec.message(), false;
    }
    if (beforePublish) beforePublish();
    if (cancel) return err = "Canceled", false;
    if (hasList) {
        if (!csv.publish(list, err)) return false;
    } else if (hadList && !neo2p::removeRunEntry(list, ec)) return err = "Cannot remove old missing list", false;
    if (!output.publish(path, err)) {
        if (hadList) {
            std::string restore;
            if (!previous.publish(list, restore)) {
                err += "; " + restore + " (backup: " + previous.path.u8string() + ")";
                previous.path.clear();
            }
        } else if (hasList) neo2p::removeRunEntry(list, ec);
        return false;
    }
    return true;
}
}  // namespace neo2p::core::vproc
