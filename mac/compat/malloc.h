// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// macOS has no <malloc.h>. The Windows CRT's aligned allocation (frame.h, raw_file.cpp) is provided here, so the
// shared sources compile unchanged. Found first on the include path (mac/compat is first, see mac/CMakeLists.txt).
#pragma once
#include <cstdlib>
#include <cerrno>

inline void* _aligned_malloc(std::size_t size, std::size_t alignment) {
    if (alignment < sizeof(void*)) alignment = sizeof(void*);
    void* p = nullptr;
    if (posix_memalign(&p, alignment, size ? size : 1) != 0) return nullptr;  // Windows returns NULL too
    return p;
}
inline void _aligned_free(void* p) { std::free(p); }
