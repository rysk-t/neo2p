// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The Win32 names the shared sources use on macOS: the types and constants, and the file-mapping calls
// (CreateFileW, CreateFileMappingW, MapViewOfFile, UnmapViewOfFile, CloseHandle) written over open(2), ftruncate(2)
// and mmap(2) in win_file_compat.cpp. Each of them behaves as the Windows call does for the viewer's use (read or
// read-write mappings; a mapping outlives its handle, as there; FILE_FLAG_DELETE_ON_CLOSE). Anything else the
// Windows-only code calls is not here, so it fails to compile instead of doing nothing.
#pragma once
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cwchar>
#include <ctime>

#define WINAPI
#define SW_SHOWNORMAL 1
#define CALLBACK
#define MAX_PATH 260

#ifndef __OBJC__
typedef int BOOL;  // (Objective-C files: Foundation's BOOL)
#endif
typedef uint8_t BYTE;
typedef uint16_t WORD;
typedef uint32_t DWORD;
typedef int32_t LONG;
typedef uint32_t ULONG;
typedef uint32_t UINT;
typedef int64_t LONGLONG;
typedef uint64_t ULONGLONG;
typedef int32_t HRESULT;
typedef void* HANDLE;
typedef void* HMODULE;
typedef void* HINSTANCE;
typedef void* HWND;
typedef void* LPVOID;
typedef const void* LPCVOID;
typedef void* PVOID;
typedef void* LPSECURITY_ATTRIBUTES;
typedef wchar_t WCHAR;
typedef WCHAR* LPWSTR;
typedef WCHAR* PWSTR;
typedef const WCHAR* LPCWSTR;
typedef char* LPSTR;
typedef const char* LPCSTR;

#define TRUE 1
#define FALSE 0
#define INVALID_HANDLE_VALUE (reinterpret_cast<HANDLE>(static_cast<intptr_t>(-1)))

#define GENERIC_READ 0x80000000u
#define GENERIC_WRITE 0x40000000u
#define FILE_SHARE_READ 0x00000001u
#define FILE_SHARE_WRITE 0x00000002u
#define FILE_SHARE_DELETE 0x00000004u
#define CREATE_NEW 1u
#define CREATE_ALWAYS 2u
#define OPEN_EXISTING 3u
#define OPEN_ALWAYS 4u
#define TRUNCATE_EXISTING 5u
#define FILE_ATTRIBUTE_NORMAL 0x80u
#define FILE_FLAG_DELETE_ON_CLOSE 0x04000000u
#define FILE_FLAG_SEQUENTIAL_SCAN 0x08000000u
#define FILE_FLAG_NO_BUFFERING 0x20000000u
#define FILE_FLAG_WRITE_THROUGH 0x80000000u
#define PAGE_READONLY 0x02u
#define PAGE_READWRITE 0x04u
#define FILE_MAP_COPY 0x0001u
#define FILE_MAP_WRITE 0x0002u
#define FILE_MAP_READ 0x0004u
#define ERROR_FILE_NOT_FOUND 2u
#define ERROR_ACCESS_DENIED 5u
#define ERROR_INVALID_HANDLE 6u

typedef intptr_t LPARAM;

struct FILETIME {
    DWORD dwLowDateTime;
    DWORD dwHighDateTime;
};

// Win32's error code is errno here.
DWORD GetLastError();
BOOL CloseHandle(HANDLE h);
BOOL DeleteFileW(LPCWSTR path);  // unlink
HANDLE CreateFileW(LPCWSTR name, DWORD access, DWORD share, LPSECURITY_ATTRIBUTES sa, DWORD disposition, DWORD flags,
                   HANDLE tmpl);
HANDLE CreateFileMappingW(HANDLE file, LPSECURITY_ATTRIBUTES sa, DWORD protect, DWORD sizeHigh, DWORD sizeLow, LPCWSTR name);
LPVOID MapViewOfFile(HANDLE map, DWORD access, DWORD offsetHigh, DWORD offsetLow, std::size_t bytes);
BOOL UnmapViewOfFile(LPCVOID view);
// A file handle's descriptor (pread for Recording::readAt), -1 if not a file.
int CompatFileDescriptor(HANDLE h);
void LocalFree(void* mem);                      // the argv of main() (main.cpp): free()
DWORD GetCurrentProcessId();
DWORD GetModuleFileNameW(HMODULE module, LPWSTR buf, DWORD size);  // this program's path (the .app's binary)
DWORD GetTempPathW(DWORD size, LPWSTR buf);      // the temporary folder, with a trailing separator
BOOL VirtualUnlock(LPVOID addr, std::size_t bytes);  // munlock

union LARGE_INTEGER {
    struct { DWORD LowPart; LONG HighPart; } u;
    LONGLONG QuadPart;
};
union ULARGE_INTEGER {
    struct { DWORD LowPart; DWORD HighPart; } u;
    ULONGLONG QuadPart;
};

// --- the common dialogs and the shell (commdlg.h, shlobj.h, shellapi.h): the fields the viewer sets. Implemented in
// win_dialogs.mm (NSOpenPanel / NSSavePanel / NSWorkspace) with the filter's extensions taken from the first pattern.
#define OFN_READONLY 0x00000001
#define OFN_OVERWRITEPROMPT 0x00000002
#define OFN_NOCHANGEDIR 0x00000008
#define OFN_PATHMUSTEXIST 0x00000800
#define OFN_FILEMUSTEXIST 0x00001000
#define BIF_RETURNONLYFSDIRS 0x00000001
#define BIF_NEWDIALOGSTYLE 0x00000040
#define FILE_ATTRIBUTE_TEMPORARY 0x00000100
#define MOVEFILE_REPLACE_EXISTING 0x00000001
#define MOVEFILE_WRITE_THROUGH 0x00000008
#define CSTR_LESS_THAN 1
#define CSTR_EQUAL 2
#define CSTR_GREATER_THAN 3
typedef void* PIDLIST_ABSOLUTE;

struct OPENFILENAMEW {
    DWORD lStructSize;
    HWND hwndOwner;
    HINSTANCE hInstance;
    LPCWSTR lpstrFilter;
    LPWSTR lpstrCustomFilter;
    DWORD nMaxCustFilter;
    DWORD nFilterIndex;
    LPWSTR lpstrFile;
    DWORD nMaxFile;
    LPWSTR lpstrFileTitle;
    DWORD nMaxFileTitle;
    LPCWSTR lpstrInitialDir;
    LPCWSTR lpstrTitle;
    DWORD Flags;
    WORD nFileOffset;
    WORD nFileExtension;
    LPCWSTR lpstrDefExt;
    LPARAM lCustData;
    void* lpfnHook;
    LPCWSTR lpTemplateName;
    void* pvReserved;
    DWORD dwReserved;
    DWORD FlagsEx;
};
BOOL GetOpenFileNameW(OPENFILENAMEW* ofn);
BOOL GetSaveFileNameW(OPENFILENAMEW* ofn);

struct BROWSEINFOW {
    HWND hwndOwner;
    PIDLIST_ABSOLUTE pidlRoot;
    LPWSTR pszDisplayName;
    LPCWSTR lpszTitle;
    UINT ulFlags;
    void* lpfn;
    LPARAM lParam;
    int iImage;
};
PIDLIST_ABSOLUTE SHBrowseForFolderW(BROWSEINFOW* bi);     // a folder's path, as a handle for SHGetPathFromIDListW
BOOL SHGetPathFromIDListW(PIDLIST_ABSOLUTE pidl, LPWSTR path);
HINSTANCE ShellExecuteW(HWND hwnd, LPCWSTR verb, LPCWSTR file, LPCWSTR params, LPCWSTR dir, int show);
void CoTaskMemFree(void* mem);

struct STARTUPINFOW {
    DWORD cb;
    LPWSTR lpReserved;
    LPWSTR lpDesktop;
    LPWSTR lpTitle;
    DWORD dwX, dwY, dwXSize, dwYSize, dwXCountChars, dwYCountChars, dwFillAttribute, dwFlags;
    WORD wShowWindow, cbReserved2;
    BYTE* lpReserved2;
    HANDLE hStdInput, hStdOutput, hStdError;
};
struct PROCESS_INFORMATION {
    HANDLE hProcess;
    HANDLE hThread;
    DWORD dwProcessId;
    DWORD dwThreadId;
};
// The command line as on Windows (quoted arguments); the process runs on, its handles are closed with CloseHandle.
BOOL CreateProcessW(LPCWSTR app, LPWSTR cmd, LPSECURITY_ATTRIBUTES pa, LPSECURITY_ATTRIBUTES ta, BOOL inherit, DWORD flags,
                    LPVOID env, LPCWSTR dir, STARTUPINFOW* si, PROCESS_INFORMATION* pi);

// Other calls of the Windows-only code (win_file_compat.cpp).
// A unique name in dir (prefix + hex), the file created empty (as Windows does); its path in out.
UINT GetTempFileNameW(LPCWSTR dir, LPCWSTR prefix, UINT unique, LPWSTR out);
DWORD CharLowerBuffW(LPWSTR buf, DWORD size);  // ASCII letters (the identity of a history: paths)
int CompareStringOrdinal(LPCWSTR a, int na, LPCWSTR b, int nb, BOOL ignoreCase);
BOOL GetFileSizeEx(HANDLE file, LARGE_INTEGER* size);
BOOL MoveFileExW(LPCWSTR from, LPCWSTR to, DWORD flags);
DWORD GetCurrentProcessId();
DWORD GetTempPathW(DWORD size, LPWSTR buf);
inline void SecureZeroMemory(void* p, std::size_t n) {
    volatile unsigned char* q = static_cast<volatile unsigned char*>(p);
    while (n--) *q++ = 0;
}

// --- raw files and threads (lib/recording/raw_file.cpp, lib/acquisition/ztrack.cpp): the calls on a file handle of
// CreateFileW, and this thread's CPU time (GetThreadTimes: the user part, the kernel part is 0 here).
#define FILE_BEGIN 0
#define FORMAT_MESSAGE_FROM_SYSTEM 0x00001000
#define FORMAT_MESSAGE_IGNORE_INSERTS 0x00000200
#define THREAD_PRIORITY_BELOW_NORMAL (-1)
enum FILE_INFO_BY_HANDLE_CLASS { FileEndOfFileInfo = 6 };
struct FILE_END_OF_FILE_INFO {
    LARGE_INTEGER EndOfFile;
};
BOOL WriteFile(HANDLE file, const void* buf, DWORD bytes, DWORD* done, void* overlapped);
BOOL SetFilePointerEx(HANDLE file, LARGE_INTEGER distance, LARGE_INTEGER* newPos, DWORD method);
BOOL SetFileInformationByHandle(HANDLE file, FILE_INFO_BY_HANDLE_CLASS cls, void* info, DWORD size);
DWORD FormatMessageA(DWORD flags, const void* source, DWORD id, DWORD lang, LPSTR buf, DWORD size, void* args);
HANDLE GetCurrentThread();
BOOL SetThreadPriority(HANDLE thread, int priority);  // not changed here: the thread keeps its priority
BOOL GetThreadTimes(HANDLE thread, FILETIME* created, FILETIME* exited, FILETIME* kernel, FILETIME* user);

// The performance counter (lib/platform/qpc_clock.cpp): nanoseconds here.
BOOL QueryPerformanceCounter(LARGE_INTEGER* v);
BOOL QueryPerformanceFrequency(LARGE_INTEGER* v);
