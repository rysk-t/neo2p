// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <stdexcept>
#include <string>

namespace neo2p::core::motion {
enum class Interpolation { Bilinear, Bicubic };

inline const char* interpolationName(Interpolation mode) {
    return mode == Interpolation::Bicubic ? "bicubic" : "bilinear";
}
inline Interpolation parseInterpolation(const std::string& name) {
    if (name == "bilinear") return Interpolation::Bilinear;
    if (name == "bicubic") return Interpolation::Bicubic;
    throw std::invalid_argument("unknown motion interpolation: " + name);
}
}  // namespace neo2p::core::motion
