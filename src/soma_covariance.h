// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only.
#pragma once
#include "soma.h"

namespace neo2p::detail {
// Uses native per-pixel difference noise. Output has one value per cropped pixel.
bool somaCovarianceMap(const std::vector<float>& movie, const SomaEvidence& evidence, const std::vector<float>& noise,
                       std::vector<float>& map, const std::atomic<bool>* cancel);
} // namespace neo2p::detail
