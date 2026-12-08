// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The Win32 file-mapping calls of mac/compat/windows.h, over POSIX (open, ftruncate, dup, mmap, munmap).
// A file handle is a FileObj (its descriptor, and its path for FILE_FLAG_DELETE_ON_CLOSE). A mapping is a MapObj
// with its own descriptor (dup), so closing the file handle does not end it, as on Windows; a view lives until
// UnmapViewOfFile, whatever happens to the handles. A view's length is kept so UnmapViewOfFile(view) can munmap it.
#include "windows.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <spawn.h>
#include <mach-o/dyld.h>
#include <sys/types.h>
#include <sys/wait.h>

#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

extern char** environ;

namespace {
// The children started by CreateProcessW: reaped once they have ended (WNOHANG), at the next start and at CloseHandle.
std::vector<pid_t> g_children;
void reapChildren() {
    for (auto it = g_children.begin(); it != g_children.end();)
        it = waitpid(*it, nullptr, WNOHANG) != 0 ? g_children.erase(it) : it + 1;  // 0: still running
}
}  // namespace

namespace {

enum Kind { kFile = 1, kMap = 2, kProc = 3 };
struct Obj {
    int kind;  // first member of both objects: a handle's kind is known from the pointer
};
struct FileObj : Obj {
    int fd = -1;
    std::string path;
    bool deleteOnClose = false;
};
struct ProcObj : Obj {
    pid_t pid = 0;  // PROCESS_INFORMATION's process and thread handles are both one of these
};
struct MapObj : Obj {
    int fd = -1;  // a dup of the file's descriptor
    std::uint64_t size = 0;
    bool writable = false;
};

// The views mapped (address -> length). Never destroyed: static caches in other files
// (s2p_view.cpp's g_kept) unmap their recordings' views while the program exits, after a static mutex here would be gone;
// locking it then aborted the program (SIGABRT, macOS's "quit unexpectedly" on closing the window).
struct ViewRegistry {
    std::mutex mu;
    std::map<const void*, std::size_t> views;
};
ViewRegistry& viewRegistry() {
    static auto* reg = new ViewRegistry();
    return *reg;
}
DWORD g_lastError = 0;

std::string utf8(LPCWSTR w) {
    std::string out;
    for (; w && *w; ++w) {
        std::uint32_t c = std::uint32_t(*w);
        if (c < 0x80) out += char(c);
        else if (c < 0x800) { out += char(0xC0 | (c >> 6)); out += char(0x80 | (c & 0x3F)); }
        else if (c < 0x10000) { out += char(0xE0 | (c >> 12)); out += char(0x80 | ((c >> 6) & 0x3F)); out += char(0x80 | (c & 0x3F)); }
        else { out += char(0xF0 | (c >> 18)); out += char(0x80 | ((c >> 12) & 0x3F)); out += char(0x80 | ((c >> 6) & 0x3F)); out += char(0x80 | (c & 0x3F)); }
    }
    return out;
}

}  // namespace

DWORD GetLastError() { return g_lastError; }

BOOL CloseHandle(HANDLE h) {
    if (!h || h == INVALID_HANDLE_VALUE) return FALSE;
    Obj* o = static_cast<Obj*>(h);
    if (o->kind == kFile) {
        auto* f = static_cast<FileObj*>(o);
        if (f->fd >= 0) ::close(f->fd);
        if (f->deleteOnClose) ::unlink(f->path.c_str());
        delete f;
    } else if (o->kind == kMap) {
        auto* m = static_cast<MapObj*>(o);
        if (m->fd >= 0) ::close(m->fd);
        delete m;
    } else if (o->kind == kProc) {
        delete static_cast<ProcObj*>(o);  // the process runs on (as on Windows, its handle is only closed)
        reapChildren();
    } else {
        return FALSE;
    }
    return TRUE;
}

HANDLE CreateFileW(LPCWSTR name, DWORD access, DWORD share, LPSECURITY_ATTRIBUTES sa, DWORD disposition, DWORD flags,
                   HANDLE tmpl) {
    (void)share; (void)sa; (void)tmpl;  // POSIX lets the files be shared; the viewer relies on that
    const bool rd = access & GENERIC_READ, wr = access & GENERIC_WRITE;
    int oflags = (rd && wr) ? O_RDWR : wr ? O_WRONLY : O_RDONLY;
    switch (disposition) {
        case CREATE_NEW: oflags |= O_CREAT | O_EXCL; break;
        case CREATE_ALWAYS: oflags |= O_CREAT | O_TRUNC; break;
        case OPEN_ALWAYS: oflags |= O_CREAT; break;
        case TRUNCATE_EXISTING: oflags |= O_TRUNC; break;
        default: break;  // OPEN_EXISTING
    }
    const std::string path = utf8(name);
    const int fd = ::open(path.c_str(), oflags | O_CLOEXEC, 0644);
    if (fd < 0) {
        g_lastError = DWORD(errno);
        return INVALID_HANDLE_VALUE;
    }
    auto* f = new FileObj();
    f->kind = kFile;
    f->fd = fd;
    f->path = path;
    f->deleteOnClose = (flags & FILE_FLAG_DELETE_ON_CLOSE) != 0;
    return f;
}

HANDLE CreateFileMappingW(HANDLE file, LPSECURITY_ATTRIBUTES sa, DWORD protect, DWORD sizeHigh, DWORD sizeLow, LPCWSTR name) {
    (void)sa; (void)name;
    auto* f = static_cast<FileObj*>(file);
    if (!f || f == INVALID_HANDLE_VALUE || f->kind != kFile) {
        g_lastError = ERROR_INVALID_HANDLE;
        return nullptr;
    }
    struct stat st {};
    if (::fstat(f->fd, &st) != 0) {
        g_lastError = DWORD(errno);
        return nullptr;
    }
    std::uint64_t size = (std::uint64_t(sizeHigh) << 32) | sizeLow;
    const bool writable = protect == PAGE_READWRITE;
    if (size == 0) size = std::uint64_t(st.st_size);  // 0: the whole file, as Windows maps it
    if (size == 0) {
        g_lastError = 1006;  // ERROR_FILE_INVALID: a zero-length file cannot be mapped
        return nullptr;
    }
    if (writable && std::uint64_t(st.st_size) < size && ::ftruncate(f->fd, off_t(size)) != 0) {  // the file grows to it
        g_lastError = DWORD(errno);
        return nullptr;
    }
    const int d = ::dup(f->fd);
    if (d < 0) {
        g_lastError = DWORD(errno);
        return nullptr;
    }
    auto* m = new MapObj();
    m->kind = kMap;
    m->fd = d;
    m->size = size;
    m->writable = writable;
    return m;
}

int CompatFileDescriptor(HANDLE h) {
    auto* f = static_cast<FileObj*>(h);
    return f && h != INVALID_HANDLE_VALUE && f->kind == kFile ? f->fd : -1;
}

LPVOID MapViewOfFile(HANDLE map, DWORD access, DWORD offsetHigh, DWORD offsetLow, std::size_t bytes) {
    auto* m = static_cast<MapObj*>(map);
    if (!m || m->kind != kMap) {
        g_lastError = ERROR_INVALID_HANDLE;
        return nullptr;
    }
    const bool wantWrite = access & FILE_MAP_WRITE;
    if (wantWrite && !m->writable) {
        g_lastError = ERROR_ACCESS_DENIED;
        return nullptr;
    }
    const std::uint64_t offset = (std::uint64_t(offsetHigh) << 32) | offsetLow;
    if (offset > m->size) {
        g_lastError = ERROR_INVALID_HANDLE;
        return nullptr;
    }
    const std::size_t length = bytes ? bytes : std::size_t(m->size - offset);
    if (length == 0) return nullptr;
    const bool copy = access & FILE_MAP_COPY;  // copy-on-write: written pages are the process's own, the file untouched
    const int prot = PROT_READ | (wantWrite || copy ? PROT_WRITE : 0);
    void* p = ::mmap(nullptr, length, prot, copy ? MAP_PRIVATE : MAP_SHARED, m->fd, off_t(offset));
    if (p == MAP_FAILED) {
        g_lastError = DWORD(errno);
        return nullptr;
    }
    auto& reg = viewRegistry();
    std::lock_guard<std::mutex> lk(reg.mu);
    reg.views[p] = length;
    return p;
}

BOOL UnmapViewOfFile(LPCVOID view) {
    auto& reg = viewRegistry();
    std::lock_guard<std::mutex> lk(reg.mu);
    auto it = reg.views.find(view);
    if (it == reg.views.end()) return FALSE;
    const BOOL ok = ::munmap(const_cast<void*>(view), it->second) == 0;
    reg.views.erase(it);
    return ok;
}

// ---------------------------------------------------------------- the rest of the Win32 calls the viewer makes

int CompareStringOrdinal(LPCWSTR a, int na, LPCWSTR b, int nb, BOOL ignoreCase) {
    // Ordinal: code point by code point; the case folded for ASCII only (as Windows's, for file names here).
    const int n = std::min(na, nb);
    for (int i = 0; i < n; ++i) {
        wchar_t x = a[i], y = b[i];
        if (ignoreCase) {
            if (x >= L'A' && x <= L'Z') x = wchar_t(x + 32);
            if (y >= L'A' && y <= L'Z') y = wchar_t(y + 32);
        }
        if (x != y) return x < y ? CSTR_LESS_THAN : CSTR_GREATER_THAN;
    }
    return na == nb ? CSTR_EQUAL : na < nb ? CSTR_LESS_THAN : CSTR_GREATER_THAN;
}

BOOL GetFileSizeEx(HANDLE file, LARGE_INTEGER* size) {
    auto* f = static_cast<FileObj*>(file);
    if (!f || f == INVALID_HANDLE_VALUE || f->kind != kFile) {
        g_lastError = ERROR_INVALID_HANDLE;
        return FALSE;
    }
    struct stat st {};
    if (::fstat(f->fd, &st) != 0) {
        g_lastError = DWORD(errno);
        return FALSE;
    }
    size->QuadPart = LONGLONG(st.st_size);
    return TRUE;
}

BOOL DeleteFileW(LPCWSTR path) {
    return ::unlink(utf8(path).c_str()) == 0 ? TRUE : FALSE;
}

BOOL MoveFileExW(LPCWSTR from, LPCWSTR to, DWORD flags) {
    const std::string a = utf8(from), b = utf8(to);
    if (!(flags & MOVEFILE_REPLACE_EXISTING)) {
        struct stat st {};
        if (::stat(b.c_str(), &st) == 0) {
            g_lastError = 80;  // ERROR_FILE_EXISTS
            return FALSE;
        }
    }
    if (::rename(a.c_str(), b.c_str()) != 0) {  // rename(2) replaces the target, atomically on one volume
        g_lastError = DWORD(errno);
        return FALSE;
    }
    return TRUE;
}

UINT GetTempFileNameW(LPCWSTR dir, LPCWSTR prefix, UINT unique, LPWSTR out) {
    const std::string d = utf8(dir), pre = utf8(prefix);
    for (unsigned attempt = 0; attempt < 100; ++attempt) {
        const unsigned n = unique ? unique : (unsigned(std::rand()) & 0xFFFF);
        char name[32];
        std::snprintf(name, sizeof(name), "%04X.tmp", n);
        const std::string path = d + "/" + pre + name;
        const std::wstring w = wideFromUtf8(path.c_str());
        if (w.size() + 1 > MAX_PATH) {  // the caller's buffer is MAX_PATH wide: fail before anything is made (as Windows)
            g_lastError = 111;          // ERROR_BUFFER_OVERFLOW
            return 0;
        }
        const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
        if (fd < 0) {
            if (errno == EEXIST && !unique) continue;
            g_lastError = DWORD(errno);
            return 0;
        }
        ::close(fd);
        std::wmemcpy(out, w.c_str(), w.size() + 1);
        return n;
    }
    return 0;
}

DWORD CharLowerBuffW(LPWSTR buf, DWORD size) {
    for (DWORD i = 0; i < size; ++i)
        if (buf[i] >= L'A' && buf[i] <= L'Z') buf[i] = wchar_t(buf[i] + 32);
    return size;
}

DWORD GetCurrentProcessId() { return DWORD(::getpid()); }

DWORD GetTempPathW(DWORD size, LPWSTR buf) {
    const char* t = std::getenv("TMPDIR");
    std::string dir = t && *t ? t : "/tmp";
    if (dir.back() != '/') dir += '/';
    const std::wstring w = wideFromUtf8(dir.c_str());
    if (DWORD(w.size()) + 1 > size) return DWORD(w.size()) + 1;
    std::wmemcpy(buf, w.c_str(), w.size() + 1);
    return DWORD(w.size());
}

BOOL VirtualUnlock(LPVOID addr, std::size_t bytes) { return ::munlock(addr, bytes) == 0 ? TRUE : FALSE; }

DWORD GetModuleFileNameW(HMODULE, LPWSTR buf, DWORD size) {
    uint32_t n = 0;
    _NSGetExecutablePath(nullptr, &n);
    std::string path(n, '\0');
    if (_NSGetExecutablePath(path.data(), &n) != 0) return 0;
    const std::string real = path.c_str();
    const std::wstring w = wideFromUtf8(real.c_str());
    if (DWORD(w.size()) + 1 > size) {
        g_lastError = 122;  // ERROR_INSUFFICIENT_BUFFER
        return size;
    }
    std::wmemcpy(buf, w.c_str(), w.size() + 1);
    return DWORD(w.size());
}

void LocalFree(void* mem) { std::free(mem); }
void CoTaskMemFree(void* mem) { std::free(mem); }

BOOL CreateProcessW(LPCWSTR app, LPWSTR cmd, LPSECURITY_ATTRIBUTES, LPSECURITY_ATTRIBUTES, BOOL, DWORD, LPVOID, LPCWSTR dir,
                    STARTUPINFOW*, PROCESS_INFORMATION* pi) {
    (void)app;
    // The command line: arguments separated by spaces, a quoted one (with spaces) in double quotes.
    std::vector<std::string> args;
    const std::string line = utf8(cmd);
    std::string cur;
    bool inQuote = false, have = false;
    for (char c : line) {
        if (c == '"') inQuote = !inQuote, have = true;
        else if (c == ' ' && !inQuote) {
            if (have) args.push_back(cur), cur.clear(), have = false;
        } else cur += c, have = true;
    }
    if (have) args.push_back(cur);
    if (args.empty()) {
        g_lastError = ERROR_INVALID_HANDLE;
        return FALSE;
    }
    std::vector<char*> argv;
    for (auto& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    if (dir) {
        // The working directory is not changed here: the viewer's child takes absolute paths.
    }
    pid_t pid = 0;
    reapChildren();
    const int rc = posix_spawn(&pid, argv[0], &fa, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&fa);
    if (rc == 0) g_children.push_back(pid);
    if (rc != 0) {
        g_lastError = DWORD(rc);
        return FALSE;
    }
    auto* p = new ProcObj();
    p->kind = kProc;
    p->pid = pid;
    auto* t = new ProcObj();
    t->kind = kProc;
    t->pid = pid;
    pi->hProcess = p;
    pi->hThread = t;
    pi->dwProcessId = DWORD(pid);
    pi->dwThreadId = 0;
    return TRUE;
}

BOOL WriteFile(HANDLE file, const void* buf, DWORD bytes, DWORD* done, void*) {
    auto* f = static_cast<FileObj*>(file);
    if (!f || file == INVALID_HANDLE_VALUE || f->kind != kFile) {
        g_lastError = ERROR_INVALID_HANDLE;
        return FALSE;
    }
    const ssize_t n = ::write(f->fd, buf, bytes);  // a short write is the caller's to see (done < bytes)
    if (done) *done = n < 0 ? 0 : DWORD(n);
    if (n < 0) {
        g_lastError = DWORD(errno);
        return FALSE;
    }
    return TRUE;
}

BOOL SetFilePointerEx(HANDLE file, LARGE_INTEGER distance, LARGE_INTEGER* newPos, DWORD method) {
    auto* f = static_cast<FileObj*>(file);
    if (!f || file == INVALID_HANDLE_VALUE || f->kind != kFile) {
        g_lastError = ERROR_INVALID_HANDLE;
        return FALSE;
    }
    const int whence = method == FILE_BEGIN ? SEEK_SET : method == 1 ? SEEK_CUR : SEEK_END;
    const off_t pos = ::lseek(f->fd, off_t(distance.QuadPart), whence);
    if (pos < 0) {
        g_lastError = DWORD(errno);
        return FALSE;
    }
    if (newPos) newPos->QuadPart = LONGLONG(pos);
    return TRUE;
}

BOOL SetFileInformationByHandle(HANDLE file, FILE_INFO_BY_HANDLE_CLASS cls, void* info, DWORD) {
    auto* f = static_cast<FileObj*>(file);
    if (!f || file == INVALID_HANDLE_VALUE || f->kind != kFile || cls != FileEndOfFileInfo) {
        g_lastError = ERROR_INVALID_HANDLE;
        return FALSE;
    }
    const auto* eof = static_cast<const FILE_END_OF_FILE_INFO*>(info);
    if (::ftruncate(f->fd, off_t(eof->EndOfFile.QuadPart)) != 0) {  // the length (the end of the file)
        g_lastError = DWORD(errno);
        return FALSE;
    }
    return TRUE;
}

DWORD FormatMessageA(DWORD, const void*, DWORD id, DWORD, LPSTR buf, DWORD size, void*) {
    if (!buf || size == 0) return 0;
    if (strerror_r(int(id), buf, size) != 0) std::snprintf(buf, size, "error %u", unsigned(id));
    return DWORD(std::strlen(buf));
}

HANDLE GetCurrentThread() { return reinterpret_cast<HANDLE>(static_cast<intptr_t>(-2)); }  // the pseudo handle

BOOL SetThreadPriority(HANDLE, int) { return TRUE; }

BOOL GetThreadTimes(HANDLE, FILETIME*, FILETIME*, FILETIME*, FILETIME* user) {
    // This thread's CPU time, in 100 ns units (the user part; the kernel part is not split out).
    struct timespec ts {};
    if (::clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0) return FALSE;
    const uint64_t t = uint64_t(ts.tv_sec) * 10000000u + uint64_t(ts.tv_nsec) / 100u;
    if (user) user->dwLowDateTime = DWORD(t & 0xFFFFFFFFu), user->dwHighDateTime = DWORD(t >> 32);
    return TRUE;
}

BOOL QueryPerformanceCounter(LARGE_INTEGER* v) {
    struct timespec ts {};
    ::clock_gettime(CLOCK_MONOTONIC, &ts);
    v->QuadPart = LONGLONG(ts.tv_sec) * 1000000000LL + LONGLONG(ts.tv_nsec);
    return TRUE;
}

BOOL QueryPerformanceFrequency(LARGE_INTEGER* v) {
    v->QuadPart = 1000000000LL;  // the counter is in nanoseconds
    return TRUE;
}
