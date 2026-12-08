// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
#pragma once

#include "frame.h"
#include "finite_bits.h"

namespace neo2p::core::vproc {
// A missing baseline selects the baseline estimation pass. Same-path F0 uses only positive F.
inline bool ratioSample(const Frame& a, const Frame& b, size_t i, int c, double zero, bool same, const float* baseline, double& value) {
    if (!a.isValidIdx(i, c)) return false;
    const double signal = a.channel(c)[i] - zero;
    if (same) {
        if (baseline) {
            if (!finiteBits(baseline[i]) || baseline[i] <= 0) return false;
            value = signal / baseline[i];
        } else {
            if (signal <= 0) return false;
            value = signal;
        }
    } else {
        if (!b.isValidIdx(i, c)) return false;
        const double den = b.channel(c)[i] - zero;
        if (den <= 0) return false;
        value = signal / den;
    }
    return true;
}
}
