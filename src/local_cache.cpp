// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "local_cache.h"
#include "run_path.h"
#include "export_file.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <mutex>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

#include <nlohmann/json.hpp>

#include "error_log.h"

namespace neo2p::core::localcache {

namespace fs = std::filesystem;

namespace {
std::mutex gMu;
bool gRead = false;
fs::path gDir;
uint64_t gMax = 0;

// NEO2P_LOCAL_CACHE_SETTINGS (build.bat's tests): another settings file, so that the tests neither read the user's
// cache nor put their temporary files in it
fs::path settingFile() {
#ifdef _WIN32
    if (const wchar_t* e = _wgetenv(L"NEO2P_LOCAL_CACHE_SETTINGS"); e && *e) return fs::path(e);
#else
    if (const char* e = std::getenv("NEO2P_LOCAL_CACHE_SETTINGS"); e && *e) return fs::u8path(e);
#endif
    return errorlog::directory() / "local_cache.json";
}

nlohmann::json settingsFrom(const fs::path& path) {
    std::ifstream in(neo2p::ioPath(path), std::ios::binary);
    nlohmann::json j = in ? nlohmann::json::parse(in, nullptr, false) : nlohmann::json();
    return j.is_object() ? j : nlohmann::json::object();
}

uint64_t limitFrom(const nlohmann::json& j) {
    const auto it = j.find("max_gb");
    if (it == j.end() || !it->is_number()) return 0;
    const double bytes = it->get<double>() * 1e9;
    if (!(bytes > 0)) return 0;
    const uint64_t max = std::numeric_limits<uint64_t>::max();
    return bytes >= double(max) ? max : uint64_t(bytes);
}

void readSetting() {  // (gMu held)
    if (gRead) return;
    gRead = true, gDir.clear(), gMax = 0;
    try {
        const nlohmann::json j = settingsFrom(settingFile());
        if (j.contains("dir") && j["dir"].is_string()) gDir = fs::u8path(j["dir"].get<std::string>());
        gMax = limitFrom(j);
    } catch (...) {
        gDir.clear(), gMax = 0;
    }
}

// A file's time of last writing as a number (the clock's ticks), 0 when it cannot be had
int64_t writeTime(const fs::path& f) {
    std::error_code ec;
    const auto t = fs::last_write_time(neo2p::ioPath(f), ec);
    return ec ? 0 : int64_t(t.time_since_epoch().count());
}

fs::path sidecar(const fs::path& copy) { return fs::path(copy).concat(".neo2p.json"); }

fs::path placeFor(const fs::path& d, const fs::path& file) {
    if (d.empty() || file.empty()) return {};
    std::error_code ec;
    const fs::path full = neo2p::absolutePath(neo2p::logicalPath(file), ec);
    std::string s = (ec ? file : full).u8string();
#ifndef _WIN32
    s=(ec?file:full).lexically_normal().u8string();
#endif
#ifdef _WIN32
    for (char& c : s) c = c == '/' ? '\\' : char(std::tolower(static_cast<unsigned char>(c)));
#endif
    uint64_t h = 1469598103934665603ull;  // FNV-1a
    for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
    char hex[17];
    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(h));
    return d / hex / file.filename();
}
}  // namespace

fs::path dir() {
    std::lock_guard<std::mutex> lk(gMu);
    readSetting();
    return gDir;
}

fs::path tempDir(std::error_code& ec) {
    ec.clear();
    const fs::path d = dir();
    if (!d.empty()) {
        const fs::path t = d / kTempFolder;
        std::error_code e;
        fs::create_directories(neo2p::ioPath(t, 80), e);
        if (!e && fs::is_directory(neo2p::ioPath(t), e) && !e) return t;
    }
    return fs::temp_directory_path(ec);
}

bool setDir(const fs::path& d, std::string& err) {
    std::error_code ec;
    if (!d.empty()) {
        fs::create_directories(neo2p::ioPath(d,80), ec);
        if (ec || !fs::is_directory(neo2p::ioPath(d), ec)) return err = "Cannot make the folder: " + d.u8string(), false;
    }
    std::lock_guard<std::mutex> lk(gMu);
    const fs::path path = settingFile();
    nlohmann::json j = settingsFrom(path);
    j["dir"] = d.u8string();
    if(!neo2p::checkRunFile(path,err))return false;
    neo2p::core::vproc::ExportFile tmp;if(!tmp.create(path,err))return false;
    std::ofstream out(tmp.path, std::ios::binary | std::ios::trunc);
    out << j.dump(1) << '\n';
    out.close();
    if (!out) return err = "Cannot write: " + path.u8string(), false;
    if(!tmp.publish(path,err))return false;
    gRead = true, gDir = d, gMax = limitFrom(j);
    return true;
}

fs::path placeFor(const fs::path& file) {
    return placeFor(dir(), file);
}

fs::path copyOf(const fs::path& file) {
    const fs::path at = neo2p::ioPath(placeFor(file),48);
    if (at.empty()) return {};
    std::string err;
    if(!neo2p::checkRunDirectory(at.parent_path(),err)||!neo2p::checkRunFile(at,err)||!neo2p::checkRunFile(sidecar(at),err))return {};
    std::error_code ec;
    if (!fs::is_regular_file(at, ec) || ec) return {};
    // Still that file's: the bytes and the time the copy was made from are the file's now (a file that cannot be asked,
    // as with the server away, is not read from its copy: what it is now is not known)
    const uintmax_t bytes = fs::file_size(neo2p::ioPath(file), ec);
    if (ec || fs::file_size(at, ec) != bytes || ec) return {};
    try {
        std::ifstream in(sidecar(at), std::ios::binary);
        const nlohmann::json j = in ? nlohmann::json::parse(in, nullptr, false) : nlohmann::json();
        if (!j.is_object() || j.value("bytes", uint64_t(0)) != uint64_t(bytes)) return {};
        const int64_t time = writeTime(file);
        if (!time || j.value("time", int64_t(0)) != time) return {};
    } catch (...) {
        return {};
    }
    return at;
}

fs::path readFrom(const fs::path& file) {
    const fs::path c = copyOf(file);
    if (c.empty()) return file;
    std::error_code ec;  // (used now: the last to be removed for room)
    fs::last_write_time(neo2p::ioPath(sidecar(c)), fs::file_time_type::clock::now(), ec);
    return c;
}

uint64_t maxBytes() {
    std::lock_guard<std::mutex> lk(gMu);
    readSetting();
    return gMax;
}

namespace {
// A cache root can be shared by multiple viewer processes. The OS releases the lock on exit.
class CacheWriter {
public:
#ifdef _WIN32
    explicit CacheWriter(const fs::path& path)
        : handle_(CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr)) {}
    ~CacheWriter() { if (*this) CloseHandle(handle_); }
    explicit operator bool() const { return handle_ != INVALID_HANDLE_VALUE; }
#else
    explicit CacheWriter(const fs::path& path) : fd_(::open(path.c_str(), O_CREAT | O_WRONLY | O_CLOEXEC, 0600)) {
        if (fd_ >= 0 && ::flock(fd_, LOCK_EX | LOCK_NB) != 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }
    ~CacheWriter() { if (*this) ::close(fd_); }
    explicit operator bool() const { return fd_ >= 0; }
#endif
    CacheWriter(const CacheWriter&) = delete;
    CacheWriter& operator=(const CacheWriter&) = delete;

private:
#ifdef _WIN32
    HANDLE handle_;
#else
    int fd_;
#endif
};

struct Kept {
    fs::path copy;
    uint64_t bytes = 0;
    fs::file_time_type used;
};
// Only published copies count against the quota. Free space is checked separately and includes any leftover .part files.
std::vector<Kept> kept(const fs::path& d, uint64_t& total, const fs::path& replacing = {}) {
    std::vector<Kept> out;
    total = 0;
    std::error_code ec;
    std::vector<fs::path> folders;std::string err;
    if(!neo2p::runChildren(d,folders,err,true))return out;
    for(const auto& folder:folders){
        const auto name=folder.u8string();if(name.size()!=16||name.find_first_not_of("0123456789abcdef")!=std::string::npos)continue;
        const auto parent=neo2p::ioPath(d/folder,48);neo2p::RunEntry kind;
        if(!neo2p::inspectRunEntry(parent,kind,err)||kind!=neo2p::RunEntry::Directory)continue;
        std::vector<fs::path> files;if(!neo2p::runChildren(parent,files,err,false,true))continue;
        for(const auto& leaf:files){
        std::error_code entryError;
        const auto p=neo2p::ioPath(parent/leaf);
        if(!neo2p::inspectRunEntry(p,kind,err)||kind!=neo2p::RunEntry::File)continue;
        if (neo2p::logicalPath(p) == neo2p::logicalPath(replacing) ||
            (p.parent_path() == replacing.parent_path() && fs::equivalent(p, replacing, entryError))) continue;
        const fs::path side = sidecar(p);
        if(!neo2p::inspectRunEntry(side,kind,err)||kind!=neo2p::RunEntry::File)continue;
        const auto used = fs::last_write_time(neo2p::ioPath(side), entryError);
        if (entryError) continue;
        const uint64_t b = uint64_t(fs::file_size(p,entryError));
        if (entryError) continue;
        total += b;
        out.push_back({p, b, used});
        }
    }
    return out;
}
}  // namespace

uint64_t usedBytes() {
    const fs::path d = dir();
    uint64_t total = 0;
    if (!d.empty()) kept(d, total);
    return total;
}

bool copyIn(const fs::path& file, std::atomic<int64_t>& bytesDone, const std::atomic<bool>& cancel, std::string& err) {
    fs::path d;
    uint64_t limit;
    {
        std::lock_guard<std::mutex> lk(gMu);
        readSetting();
        d = gDir;
        limit = gMax;
    }
    const fs::path at = neo2p::ioPath(placeFor(d, file),64);
    if (at.empty()) return err = "No local cache folder is set", false;
    std::error_code ec;
    const uintmax_t bytes = fs::file_size(neo2p::ioPath(file), ec);
    if (ec) return err = "Cannot read: " + file.u8string(), false;
    const int64_t time = writeTime(file);
    if (!time) return err = "Cannot read modification time: " + file.u8string(), false;
    if (cancel) return err = "Canceled", false;
    if (limit && bytes > limit)
        return err = file.filename().u8string() + " is larger than the local cache's limit (max_gb in " + settingFile().u8string() + ")", false;
    fs::create_directories(neo2p::ioPath(d,64), ec);
    if (ec) return err = "Cannot make the folder: " + d.u8string(), false;
    const auto lockPath=neo2p::ioPath(d/".neo2p-cache.lock");
    if(!neo2p::checkRunFile(lockPath,err)||!neo2p::checkRunDirectory(at.parent_path(),err)||!neo2p::checkRunFile(at,err)||!neo2p::checkRunFile(sidecar(at),err))return false;
    const CacheWriter writer(lockPath);
    if (!writer) return err = "Cannot lock the local cache folder (another copy may be running): " + d.u8string(), false;
    // The limit: the copies used longest ago removed until this one fits (one that cannot be removed, open: left)
    if (limit) {
        const uint64_t roomForOthers = limit - uint64_t(bytes);
        uint64_t total = 0;
        std::vector<Kept> ks = kept(d, total, at);
        std::sort(ks.begin(), ks.end(), [](const Kept& a, const Kept& b) { return a.used < b.used; });
        for (const Kept& k : ks) {
            if (total <= roomForOthers) break;
            std::error_code e1, e2;
            std::string reason;
            if(!neo2p::checkRunDirectory(k.copy.parent_path(),reason)||!neo2p::checkRunFile(k.copy,reason)||!neo2p::checkRunFile(sidecar(k.copy),reason))continue;
            if (neo2p::removeRunEntry(k.copy, e1) && !e1) {
                neo2p::removeRunEntry(sidecar(k.copy), e2);
                neo2p::removeRunEntry(k.copy.parent_path(), e2);  // (only when empty)
                total -= std::min(total, k.bytes);
                errorlog::write("neo2p", "local cache: removed for room: " + k.copy.u8string());
            }
        }
        if (total > roomForOthers)
            return err = "The local cache is full (the copies that could be removed are in use); " + file.filename().u8string() + " not copied", false;
    }
    fs::create_directories(neo2p::ioPath(at.parent_path(),64), ec);
    if (ec) return err = "Cannot make the folder: " + at.parent_path().u8string(), false;
    const fs::space_info room = neo2p::diskSpace(at.parent_path(), ec);
    const uintmax_t reserve = uintmax_t(1) << 30;
    if (!ec && (room.available < reserve || room.available - reserve < bytes))  // the old copy still takes up space
        return err = "Not enough room in the local cache folder for " + file.filename().u8string(), false;
    neo2p::core::vproc::ExportFile part;if(!part.create(at,err))return false;
    {
        std::ifstream in(neo2p::ioPath(file), std::ios::binary);
        if (!in) return err = "Cannot read: " + file.u8string(), false;
        std::ofstream out(part.path, std::ios::binary | std::ios::trunc);
        if (!out) return err = "Cannot write: " + part.path.u8string(), false;
        std::vector<char> buf(size_t(8) << 20);
        uintmax_t left = bytes;
        while (left && !cancel) {
            const std::streamsize want = std::streamsize(std::min<uintmax_t>(left, buf.size()));
            in.read(buf.data(), want);
            const std::streamsize got = in.gcount();
            if (got <= 0) break;
            out.write(buf.data(), got);
            if (!out) break;
            left -= uintmax_t(got), bytesDone += int64_t(got);
        }
        out.close();
        if (cancel || left || !out) {
            return err = cancel ? "Canceled" : left ? "Cannot read all of: " + file.u8string() : "Cannot write: " + part.path.u8string(), false;
        }
    }
    if (writeTime(file) != time || fs::file_size(neo2p::ioPath(file), ec) != bytes || ec) {
        return err = "Source changed while being copied: " + file.u8string(), false;
    }
    if(!part.publish(at,err))return false;
    nlohmann::json j;
    j["source"] = file.u8string(), j["bytes"] = uint64_t(bytes), j["time"] = time;
    neo2p::core::vproc::ExportFile sideTmp;if(!sideTmp.create(sidecar(at),err))return false;
    std::ofstream side(sideTmp.path, std::ios::binary | std::ios::trunc);
    side << j.dump(1) << '\n';
    side.close();
    if (!side) return err = "Cannot write: " + sidecar(at).u8string(), false;
    return sideTmp.publish(sidecar(at),err);
}

}  // namespace neo2p::core::localcache
