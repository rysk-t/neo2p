// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The Windows CRT names the shared sources use, provided for macOS (force-included by mac/CMakeLists.txt, so every
// source sees them). Each is the POSIX / C++ call with the same meaning; the Windows-only OS calls
// (files, mappings, processes, dialogs) are not here: those files have #ifdef _WIN32 and a POSIX branch.
#pragma once
#include "per_thread.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <ctime>
#include <cwchar>
#include <string>
#include <strings.h>
#include <sys/types.h>

// wchar_t (UTF-32 on macOS) to UTF-8, for the paths the viewer passes to the C library.
inline std::string utf8FromWide(const wchar_t* w) {
    std::string out;
    if (!w) return out;
    for (; *w; ++w) {
        std::uint32_t c = static_cast<std::uint32_t>(*w);
        if (c < 0x80) out += char(c);
        else if (c < 0x800) { out += char(0xC0 | (c >> 6)); out += char(0x80 | (c & 0x3F)); }
        else if (c < 0x10000) { out += char(0xE0 | (c >> 12)); out += char(0x80 | ((c >> 6) & 0x3F)); out += char(0x80 | (c & 0x3F)); }
        else { out += char(0xF0 | (c >> 18)); out += char(0x80 | ((c >> 12) & 0x3F)); out += char(0x80 | ((c >> 6) & 0x3F)); out += char(0x80 | (c & 0x3F)); }
    }
    return out;
}

// UTF-8 to wide (wchar_t is UTF-32 here): the decoder for every path and text the Mac side converts.
inline std::wstring wideFromUtf8(const char* s) {
    std::wstring out;
    if (!s) return out;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p;) {
        std::uint32_t c = *p++;
        if (c >= 0xC0) {
            const int extra = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : 1;
            c &= (0x3F >> extra);
            for (int i = 0; i < extra && *p; ++i) c = (c << 6) | (*p++ & 0x3F);
        }
        out += wchar_t(c);
    }
    return out;
}

inline std::FILE* _wfopen(const wchar_t* path, const wchar_t* mode) {
    return std::fopen(utf8FromWide(path).c_str(), utf8FromWide(mode).c_str());
}
inline int _fseeki64(std::FILE* f, std::int64_t off, int whence) { return fseeko(f, off_t(off), whence); }
inline std::int64_t _ftelli64(std::FILE* f) { return std::int64_t(ftello(f)); }
// Windows: localtime_s(struct tm*, const time_t*) returns 0 on success.
inline int localtime_s(std::tm* out, const std::time_t* t) { return localtime_r(t, out) ? 0 : 1; }
inline int _stricmp(const char* a, const char* b) { return strcasecmp(a, b); }
inline int _strnicmp(const char* a, const char* b, std::size_t n) { return strncasecmp(a, b, n); }
inline int _wtoi(const wchar_t* s) { return int(std::wcstol(s, nullptr, 10)); }
inline double _wtof(const wchar_t* s) { return std::wcstod(s, nullptr); }
inline int _wcsicmp(const wchar_t* a, const wchar_t* b) {
    for (;; ++a, ++b) {
        wchar_t x = *a, y = *b;
        if (x >= L'A' && x <= L'Z') x += 32;
        if (y >= L'A' && y <= L'Z') y += 32;
        if (x != y) return x < y ? -1 : 1;
        if (!x) return 0;
    }
}
// Windows: _wgetenv returns a pointer owned by the CRT (valid until the next call); a thread-local copy here.
inline const wchar_t* _wgetenv(const wchar_t* name) {
    NEO2P_THREAD_LOCAL(std::wstring, buf);
    std::string key = utf8FromWide(name);
    // USERPROFILE is the home folder on Windows (src/error_log.cpp: ~/.neo2p, the recent list): HOME here.
    if (key == "USERPROFILE" && !std::getenv("USERPROFILE")) key = "HOME";
    const char* v = std::getenv(key.c_str());
    if (!v) return nullptr;
    buf = wideFromUtf8(v);
    return buf.c_str();
}
