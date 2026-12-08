// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// A local cache of recordings' files (a recording on a file server is read at the network's speed, about
// 25 s for every pass over 2.7 GB at 1 Gbps): a copy of a file in a folder on this PC, read in place of the file when it
// is still that file's (the same size and time of last writing). Only the reading goes there: a recording's name, its
// _cached and its results stay with the file itself. The folder is one setting for every recording, kept as
// %USERPROFILE%\.neo2p\local_cache.json ({"dir": "...", "max_gb": 200}); no dir: no cache.
//
// max_gb (2026-11-30): the copies kept at most this many GB together (0 or none: no limit). Before a file is copied in,
// the copies used longest ago (their .neo2p.json's time of last writing, touched each time a copy is read) are removed
// until it fits; a copy that cannot be removed (open, as one being read) is left. A file larger than the limit by itself
// is not copied. The limit counts completed copies' data, and free space is checked separately before writing.
//
//   <dir>\<16 hex digits of the file's full path>\<the file's name>            the copy
//   <dir>\<...>\<the file's name>.neo2p.json                                     what it is a copy of (path, bytes, time)
//   <dir>\_temp\neo2p-...\                                                      a run's temporary files (tempDir)
//
// Nothing else is removed by itself (a run removes its own temporary folder when it ends).
#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <string>

namespace neo2p::core::localcache {

// The folder (empty: none set). setDir: "" for none; the folder made if it is not there; the file's other settings
// kept. False (err): cannot be made or the setting cannot be written.
std::filesystem::path dir();
// Where a run's temporary files go (the detection bins, the filters' and Auto-optimize's scratch, unpacked frames):
// <dir>\_temp when a local cache folder is set (made if not there; the same local working space as the
// cache), else the system's TEMP. Not counted in max_gb and never removed for room (only <16 hex digits> folders are).
// ec: only TEMP's error, when no cache folder is usable.
inline constexpr const char* kTempFolder = "_temp";
std::filesystem::path tempDir(std::error_code& ec);
bool setDir(const std::filesystem::path& d, std::string& err);
// The limit in bytes (0: none), and the bytes the copies take now
uint64_t maxBytes();
uint64_t usedBytes();

// Where the copy of `file` is kept (empty: no folder set).
std::filesystem::path placeFor(const std::filesystem::path& file);
// The copy of `file`, when there is one and it is still that file's; else empty.
std::filesystem::path copyOf(const std::filesystem::path& file);
// What to read `file` from: its copy when there is one, else the file itself.
std::filesystem::path readFrom(const std::filesystem::path& file);

// `file` copied into the folder (to a .part beside its place, renamed when whole). bytesDone: added to as it goes.
// False (err): no folder, not enough room, a read or write that failed, or cancel.
bool copyIn(const std::filesystem::path& file, std::atomic<int64_t>& bytesDone, const std::atomic<bool>& cancel, std::string& err);

}  // namespace neo2p::core::localcache
