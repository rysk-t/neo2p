// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "local_cache.h"
#include "error_log.h"
#include "export_file.h"
#include "run_path.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <future>
#include <iterator>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace fs = std::filesystem;
namespace lc = neo2p::core::localcache;
using nlohmann::json;

namespace {
fs::path settingsDir;

struct TempFolder {
    fs::path path;
    TempFolder() {
        const fs::path parent = fs::temp_directory_path();
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        for (int i = 0; i < 100; ++i) {
            path = parent / ("neo2p-local-cache-test-" + std::to_string(stamp) + "-" + std::to_string(i));
            if (fs::create_directory(path)) return;
        }
        throw std::runtime_error("Cannot create test folder");
    }
    ~TempFolder() {
        std::error_code ec;
        neo2p::removeRunTree(path, ec);
    }
};

void require(bool ok, const char* name) {
    if (!ok) throw std::runtime_error(name);
    std::printf("  PASS  %s\n", name);
}

void writeFile(const fs::path& path, const std::string& data) {
    std::ofstream out(path, std::ios::binary);
    out << data;
    out.close();
    if (!out) throw std::runtime_error("Cannot write " + path.u8string());
}

std::string contents(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

fs::path metadata(fs::path copy) { return copy.concat(".neo2p.json"); }

void copy(const fs::path& file, const std::string& data) {
    std::atomic<int64_t> done{0};
    const std::atomic<bool> cancel{false};
    std::string err;
    if (!lc::copyIn(file, done, cancel, err)) throw std::runtime_error(err);
    if (done != int64_t(data.size()) || contents(lc::copyOf(file)) != data)
        throw std::runtime_error("Copy bytes differ: " + file.u8string());
}
}  // namespace

// Supply an isolated settings directory and leave the user's settings and logs alone.
namespace errorlog {
fs::path directory() { return settingsDir; }
void write(const std::string&, const std::string&) {}
}  // namespace errorlog

int main() {
    // (this test's own settings file, in settingsDir, not build.bat's NEO2P_LOCAL_CACHE_SETTINGS)
#ifdef _WIN32
    _wputenv_s(L"NEO2P_LOCAL_CACHE_SETTINGS", L"");
#else
    unsetenv("NEO2P_LOCAL_CACHE_SETTINGS");
#endif
    try {
        const TempFolder temp;
        settingsDir = temp.path;
        const fs::path settings = settingsDir / "local_cache.json";
        const fs::path cache = temp.path / "cache";
        const fs::path a = temp.path / "a.dat", b = temp.path / "b.dat", c = temp.path / "c.dat";
        const fs::path d = temp.path / "d.part";
        writeFile(settings, R"({"dir":"previous","max_gb":0.000001,"other":true})");
        std::string err;
        if (!lc::setDir(cache, err)) throw std::runtime_error(err);
        const json saved = json::parse(contents(settings));
        require(lc::dir() == cache && lc::maxBytes() == 1000 && saved["max_gb"] == 0.000001 && saved["other"] == true,
                "setDir first preserves the configured limit and other settings");

        const std::string aOld(600, 'a'), bData(200, 'b'), cData(300, 'c'), dData(40, 'd');
        writeFile(a, aOld);
        writeFile(b, bData);
        writeFile(c, cData);
        writeFile(d, dData);
        require(lc::readFrom(a) == a && lc::copyOf(a).empty(), "readFrom falls back to the source");
        copy(a, aOld);
        const fs::path aCopy = lc::placeFor(a);
        require(lc::copyOf(a) == aCopy && lc::readFrom(a) == aCopy && lc::usedBytes() == aOld.size(),
                "copyIn publishes the data, copyOf finds it, and readFrom uses it");
        // A run's temporary files in the cache folder's _temp: not copies, never removed for room
        std::error_code tempError;
        const fs::path runTemp = lc::tempDir(tempError);
        require(!tempError && runTemp == cache / lc::kTempFolder && fs::is_directory(runTemp), "tempDir is the cache folder's _temp");
        const fs::path scratch = runTemp / "neo2p-binned-test" / "plane0_binned.npy";
        fs::create_directories(scratch.parent_path());
        writeFile(scratch, std::string(900, 't'));
        require(lc::usedBytes() == aOld.size(), "temporary files are not counted as copies");

        copy(b, bData);
        const auto now = fs::file_time_type::clock::now();
        fs::last_write_time(metadata(aCopy), now - std::chrono::hours(2));
        fs::last_write_time(metadata(lc::placeFor(b)), now - std::chrono::hours(1));
        require(lc::readFrom(a) == aCopy, "readFrom marks an older copy as recently used");
        copy(c, cData);
        require(lc::copyOf(a) == aCopy && lc::copyOf(b).empty() && !fs::exists(lc::placeFor(b)) && !lc::copyOf(c).empty(),
                "LRU eviction keeps the copy used most recently");

        const auto originalStamp = fs::last_write_time(a);
        writeFile(a, std::string(aOld.size(), 'x'));
        fs::last_write_time(a, originalStamp - std::chrono::hours(1));
        require(lc::copyOf(a).empty() && lc::readFrom(a) == a, "same-size source changes invalidate the copy by timestamp");
        const std::string aNew(650, 'y');
        writeFile(a, aNew);
        fs::last_write_time(a, originalStamp);
        require(lc::copyOf(a).empty(), "size changes invalidate the copy even with the original timestamp");
        copy(a, aNew);
        require(lc::copyOf(a) == aCopy && !lc::copyOf(c).empty() && lc::usedBytes() == 950,
                "replacing a stale copy counts its space once and leaves other valid copies");

        fs::path orphan = lc::placeFor(b);
        fs::create_directories(orphan.parent_path());
        orphan.concat(".part");
        writeFile(orphan, std::string(2000, '?'));
        copy(d, dData);
        require(lc::usedBytes() == 990 && !lc::copyOf(a).empty() && !lc::copyOf(c).empty() &&
                    !lc::copyOf(d).empty() && fs::exists(orphan),
                "an orphan .part does not consume quota, while a published .part recording does");
        require(fs::exists(scratch) && contents(scratch).size() == 900, "removing copies for room leaves the temporary files");
        require(lc::setDir({}, err) && lc::tempDir(tempError) == fs::temp_directory_path() && !tempError,
                "no cache folder: the system's TEMP");
        require(lc::setDir(cache, err), "cache folder set again");
#ifdef _WIN32
        auto deep=temp.path/"long-cache";
        while(neo2p::absolutePath(deep).wstring().size()<286)deep/=std::string(24,'c');
        require(lc::setDir(deep,err),"long local cache root");
        copy(a,aNew);copy(b,bData);
        require(lc::usedBytes()==850&&contents(lc::copyOf(a))==aNew,"long local cache read, write and quota enumeration");
        copy(c,cData); // requires eviction of a published copy
        require(lc::usedBytes()<=1000&&!lc::copyOf(c).empty(),"long local cache eviction uses only the selected cache tree");
#endif
#ifndef _WIN32
        require(lc::placeFor(temp.path / "Sample" / "a.dat") != lc::placeFor(temp.path / "sample" / "a.dat"),
                "POSIX cache keys preserve path case");
        require(lc::placeFor(temp.path / "a\\b" / "a.dat") != lc::placeFor(temp.path / "a" / "b" / "a.dat"),
                "POSIX cache keys preserve literal backslashes");
        {   // The lock of a result while TMPDIR names no folder
            using neo2p::core::vproc::ExportLock;
#ifdef __APPLE__
            char own[PATH_MAX];
            require(confstr(_CS_DARWIN_USER_TEMP_DIR, own, sizeof own) > 0 && !setenv("TMPDIR", own, 1), "the user's temporary folder");
#else
            unsetenv("TMPDIR");
#endif
            const fs::path result = temp.path / "result";
            std::future<bool> other;
            {
                ExportLock first;
                require(first.acquire(result, err), "result lock");
                setenv("TMPDIR", (temp.path / "no-such-folder").c_str(), 1);
                other = std::async(std::launch::async, [&] { ExportLock second; std::string e; return second.acquire(result, e); });
                require(other.wait_for(std::chrono::milliseconds(200)) == std::future_status::timeout,
                        "a run whose TMPDIR names no folder waits for the same lock");
            }
            require(other.get(), "... and takes it afterwards");
        }
#endif
    } catch (const std::exception& e) {
        std::fprintf(stderr, "  FAIL  %s\n", e.what());
        return 1;
    }
    return 0;
}
