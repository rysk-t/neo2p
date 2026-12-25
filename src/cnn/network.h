// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#pragma once
#include "cnn/project.h"

#include <array>
#include <memory>

namespace neo2p { struct DetectOptions; }

namespace neo2p::cnn {

struct Proposal {
    int y = 0, x = 0;  // coordinates within the detection crop
    float center = 0;
    std::uint8_t foreground = 0;
    std::array<std::uint8_t, pixels> mask{};
};

struct Prediction {
    std::vector<float> heat;
    std::vector<Proposal> peaks;
};

// Only the spatial convolutions need a device-specific implementation. Each
// pass returns the latent image in the original orientation, channels last.
class Backend {
public:
    virtual ~Backend() = default;
    virtual const std::string& name() const = 0;
    virtual bool forward(const float* input, int h, int w, const Member& net, int view, float* output,
                         ThreadPool& pool, Cancel cancel, std::string& err) = 0;
};

std::unique_ptr<Backend> cpu();

bool predict(const Image& image, const DetectOptions& options, Backend& backend, Prediction& result,
             ThreadPool& pool, Cancel cancel, std::string& err, int tileSize = 288);

// Host bytes predict() holds for an h x w image, besides the image. Bounded by the tile, except the centre map.
std::uint64_t predictBytes(int h, int w, int tileSize = 288);

// Inverse-warp a square kernel instead of rotating the image and each latent
// tensor. Forward image transform is left/right reflection, then CCW turns.
inline int viewIndex(int index, int size, int g) {
    int y = index / size, x = index % size;
    if (g >= 4) x = size - 1 - x;
    for (int j = 0; j < g % 4; ++j) {
        const int nextY = size - 1 - x;
        x = y;
        y = nextY;
    }
    return y * size + x;
}

}  // namespace neo2p::cnn
