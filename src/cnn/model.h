// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#pragma once

namespace neo2p::cnn {

constexpr int inputs = 16, width = 48, keys = 12;
constexpr int radius = 12, side = 2 * radius + 1, pixels = side * side;
constexpr int members = 3, views = 8;
constexpr int dilation[] = {1, 2, 3, 2, 1};
constexpr int reach = 15;  // input layer, then (dilated, unit) in each of the five residual blocks

// All tensors are contiguous FP32. The 3x3 weights use [y,x,in,out] order.
// During export, the running BatchNorm transform is folded into each convolution.
template<int In> struct Conv {
    float w[9][In][width];
    float b[width];
};
template<int In, int Out> struct Dense {
    float w[In][Out];
    float b[Out];
};

struct Member {
    Conv<inputs> first;
    struct Block { Conv<width> inner, outer; } blocks[5];
    Dense<width, 2> maps;                 // centre and foreground
    float key[width][keys];
    Dense<width, keys> query;
    Dense<width, 128> hidden;
    Dense<128, pixels> outline;
};

struct Model { Member net[members]; };
const Model& model();

}  // namespace neo2p::cnn
