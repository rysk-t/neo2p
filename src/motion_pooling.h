// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE).
#pragma once
#include <array>
#include <vector>
namespace neo2p::core::motion {
struct BlockPoolWeights {
    std::vector<int> offsets,indices;
    std::vector<float> weights;
};
// The original normalized Gaussian pool and its radius-four composition.
// Sorted by source block, retaining weights >= 1e-6 after composition.
std::array<BlockPoolWeights,2> blockPoolingSparse(int nx,int ny);
}
