// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "cnn/model.h"

#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>

namespace neo2p::cnn {
namespace {
// Build once into the library so the CLI, GUI and Python packages use the same weights.
// Native words preserve the IEEE bits, with no aliasing between integer and float pointers.
constexpr std::uint32_t packed[] = {
#include "neo2p_cnn_weights.inc"
};
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(std::is_trivially_copyable_v<Model> && sizeof(Model) == sizeof(packed));
}  // namespace

const Model& model() {
    static const auto result = [] {
        auto value = std::make_unique<Model>();
        std::memcpy(value.get(), packed, sizeof(Model));
        return value;
    }();
    return *result;
}

}  // namespace neo2p::cnn
