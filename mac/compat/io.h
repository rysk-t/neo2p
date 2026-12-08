// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// macOS has no <io.h>. plain_tiff.cpp uses the Windows CRT's _fileno / _chsize_s (its truncate); the POSIX calls here.
#pragma once
#include <cstdio>
#include <cstdint>
#include <unistd.h>

inline int _fileno(std::FILE* f) { return fileno(f); }
// Windows: _chsize_s(fd, size) sets the file's length (returns 0 on success).
inline int _chsize_s(int fd, std::int64_t size) { return ftruncate(fd, off_t(size)) == 0 ? 0 : errno; }
