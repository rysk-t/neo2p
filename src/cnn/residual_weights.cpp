// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "cnn/residual_model.h"

#include <cstdint>
#include <cstring>

namespace neo2p::cnn::residual {
namespace {
// res/neosoma_cnn_max.bin, a .n2pm file. Built once into the library, as the Light model (model.cpp).
constexpr std::uint32_t packed[] = {
#include "neo2p_max_weights.inc"
};
// res/neosoma_cnn_max_n.bin, Max 1.0N: the same network and file format with other values.
constexpr std::uint32_t packedN[] = {
#include "neo2p_max_n_weights.inc"
};
}  // namespace

std::vector<unsigned char> builtinWeights(CnnModel model) {
    const bool n = model == CnnModel::Max10N;
    std::vector<unsigned char> bytes(n ? sizeof(packedN) : sizeof(packed));
    std::memcpy(bytes.data(), n ? static_cast<const void*>(packedN) : packed, bytes.size());
    return bytes;
}

}  // namespace neo2p::cnn::residual
