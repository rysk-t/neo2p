// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#pragma once
#include "cnn/residual.h"

#include <cstring>

namespace neo2p::cnn::residual {

// Round-to-nearest-even at the bfloat16 tensor boundaries of the reference.
// Keeping values in float storage also works on CPUs and OpenCL 1.2 devices
// without native bfloat16 instructions.
inline float bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u) return x;
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    std::memcpy(&x, &u, sizeof(u));
    return x;
}

struct Layer {
    Values weights;  // groups of 32 input channels, then kernel y, x, in, out
    Values scale, bias, mean, invStd;  // uncombined to preserve normalization rounding
};

struct Model {
    std::string sourceSha256, fileSha256;
    Layer stem;
    std::array<Layer, 16> blocks;
    Layer maps, heat, compress;
    std::array<Layer, 5> mask;
    Layer shuffle;
    Values position;
};

inline constexpr int dilation[8] = {1, 1, 1, 2, 1, 2, 1, 1};

// The stem and eight encoder blocks are shared between the centre and mask
// heads. Backends work on one view at a time, in channels-last storage.
class Encoder {
public:
    virtual ~Encoder() = default;
    virtual const std::string& label() const = 0;
    virtual void encode(const Values& image, int h, int w, Values& encoded,
                        ThreadPool& pool, Cancel cancel) = 0;
};

// The bytes of a built-in .n2pm file: Max 1.0, or Max 1.0N (the same network, other weights).
std::vector<unsigned char> builtinWeights(CnnModel model = CnnModel::Max10);
// SHA-256 by the system's library, for every CNN weights file.
std::array<unsigned char, 32> sha256Raw(const unsigned char* data, size_t size);
std::string sha256Hex(const unsigned char* data, size_t size);

std::unique_ptr<Encoder> opencl(const Model& model, std::string& reason);

void features(Values& movie, int bins, int h, int w, Values& planes,
              DetectOutput& out, ThreadPool& pool, Cancel cancel);
void smooth(const Values& planes, int h, int w, Values& smoothed, ThreadPool& pool, Cancel cancel);

// smoothed: gh x gw. The masks are on the h x w image at y0, x0 of the full one: the same grid, or with
// `matched` the native image that the grid was resampled from.
void predict(const Model& model, const Values& smoothed, int gh, int gw, int h, int w, bool matched, int y0, int x0,
             int fullH, int fullW, const DetectOptions& options, DetectOutput& out, ThreadPool& pool, Cancel cancel);

}  // namespace neo2p::cnn::residual
