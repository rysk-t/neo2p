// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
#pragma once

#include <cstdint>
#include <cstring>
#include <limits>

namespace neo2p::core {
inline bool finiteBits(float v) {
    static_assert(sizeof(v) == sizeof(uint32_t) && std::numeric_limits<float>::is_iec559);
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(v));
    return (bits & 0x7f800000u) != 0x7f800000u;
}
inline bool finiteBits(double v) {
    static_assert(sizeof(v) == sizeof(uint64_t) && std::numeric_limits<double>::is_iec559);
    uint64_t bits;
    std::memcpy(&bits, &v, sizeof(v));
    return (bits & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}
}
