// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "storage_kind.h"

#include <map>
#include <mutex>
#include <string>

#ifdef _WIN32
#include <windows.h>
#include <winioctl.h>
#elif defined(__APPLE__)
#include <sys/mount.h>
#endif

namespace neo2p::core {

namespace fs = std::filesystem;

const char* storageKindName(StorageKind k) {
    switch (k) {
    case StorageKind::Ssd: return "SSD";
    case StorageKind::Hdd: return "HDD";
    case StorageKind::Network: return "network";
    default: return "unknown";
    }
}

#ifdef _WIN32
namespace {

// The volume (its root, e.g. "E:\" or "\\server\share\") and what it is on.
StorageKind query(const std::wstring& root) {
    if (GetDriveTypeW(root.c_str()) == DRIVE_REMOTE) return StorageKind::Network;
    // The volume's device: \\?\Volume{...} (a mounted folder too), without its trailing backslash.
    wchar_t vol[MAX_PATH] = {};
    std::wstring dev;
    if (GetVolumeNameForVolumeMountPointW(root.c_str(), vol, MAX_PATH)) {
        dev = vol;
        if (!dev.empty() && dev.back() == L'\\') dev.pop_back();
    } else if (root.size() >= 2 && root[1] == L':') {
        dev = std::wstring(L"\\\\.\\") + root.substr(0, 2);
    } else {
        return StorageKind::Unknown;
    }
    const HANDLE h = CreateFileW(dev.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE) return StorageKind::Unknown;
    STORAGE_PROPERTY_QUERY q = {};
    q.PropertyId = StorageDeviceSeekPenaltyProperty;
    q.QueryType = PropertyStandardQuery;
    DEVICE_SEEK_PENALTY_DESCRIPTOR d = {};
    DWORD got = 0;
    const BOOL ok = DeviceIoControl(h, IOCTL_STORAGE_QUERY_PROPERTY, &q, sizeof(q), &d, sizeof(d), &got, nullptr);
    CloseHandle(h);
    // A volume over several disks, a USB bridge that does not answer, ...: not known.
    if (!ok || got < sizeof(d)) return StorageKind::Unknown;
    return d.IncursSeekPenalty ? StorageKind::Hdd : StorageKind::Ssd;
}

}  // namespace

StorageKind storageKind(const fs::path& file) {
    wchar_t root[MAX_PATH] = {};
    std::error_code ec;
    const fs::path p = fs::absolute(file, ec);
    if (!GetVolumePathNameW((ec ? file : p).wstring().c_str(), root, MAX_PATH)) return StorageKind::Unknown;
    if (GetDriveTypeW(root) == DRIVE_REMOTE) return StorageKind::Network;
    // Kept by the volume's own name (\\?\Volume{GUID}\: another disk given the same letter later is asked again);
    // one without it asked each time.
    wchar_t vol[MAX_PATH] = {};
    if (!GetVolumeNameForVolumeMountPointW(root, vol, MAX_PATH)) return query(root);
    static std::mutex mu;
    static std::map<std::wstring, StorageKind> seen;
    std::lock_guard<std::mutex> g(mu);
    const auto it = seen.find(vol);
    if (it != seen.end()) return it->second;
    return seen[vol] = query(root);
}
#elif defined(__APPLE__)
StorageKind storageKind(const fs::path& file) {
    struct statfs volume {};
    if (::statfs(file.c_str(), &volume) == 0 && !(volume.f_flags & MNT_LOCAL)) return StorageKind::Network;
    return StorageKind::Unknown;
}
#else
StorageKind storageKind(const fs::path&) { return StorageKind::Unknown; }
#endif

}  // namespace neo2p::core
