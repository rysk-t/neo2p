// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// What a file is stored on (2026-11-26): an SSD, an HDD (the disk reports a seek penalty), a network share, or not
// known; for reads that are slow on an HDD only (a DCIMG's footers, one seek each: read after it is open). Windows:
// IOCTL_STORAGE_QUERY_PROPERTY's StorageDeviceSeekPenaltyProperty on the file's volume (no rights needed), GetDriveType
// for a network share. On macOS, statfs identifies non-local volumes. On Windows a volume's answer is kept by its GUID.
#pragma once

#include <filesystem>

namespace neo2p::core {

enum class StorageKind { Unknown, Ssd, Hdd, Network };

StorageKind storageKind(const std::filesystem::path& file);
const char* storageKindName(StorageKind k);  // "SSD", "HDD", "network", "unknown"

}  // namespace neo2p::core
