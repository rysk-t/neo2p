// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#pragma once
#include "cnn/network.h"

namespace neo2p::cnn {

constexpr std::uint8_t maskThreshold = 77;  // ceil(255 * 0.30)

struct Pick { int index; float score; };
struct Selection {
    std::array<int, 8> counts{};
    std::vector<Pick> picked;  // descending rank, stable ties in centre order
};

bool select(const Image& image, const Prediction& pred, Selection& result,
            ThreadPool& pool, Cancel cancel, std::string& err, bool extraCandidates = false);

}  // namespace neo2p::cnn
