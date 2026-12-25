// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
#pragma once

#include "cellpose/model.h"

namespace neo2p::core::motion { class ThreadPool; }

namespace neo2p::cellpose {

using core::motion::ThreadPool;

// C[m][n] = A[m][k] B[k][n] in float32, row-major with the given row strides. transposedB: B is given as [n][k].
// One thread; the callers split the rows or the heads over the pool.
void multiply(int m, int n, int k, const float* a, int lda, const float* b, int ldb, bool transposedB, float* c, int ldc);

// Where the linear layers (nine tenths of the arithmetic) run. Everything else is on the processor.
class Engine {
public:
    virtual ~Engine() = default;
    virtual const std::string& label() const = 0;
    // y[rows][layer.out] = x[rows][layer.in] W + b. False with err when the device fails (the caller falls back).
    virtual bool linear(const Linear& layer, const float* x, int rows, float* y, std::string& err) = 0;
};
std::unique_ptr<Engine> processor(ThreadPool& pool);
// An OpenCL GPU holding the model's large weights. Null with the reason when there is none that can.
std::unique_ptr<Engine> graphics(const Model& model, std::string& reason);

// One 256 x 256 tile (one channel, normalized as cellpose does) through the network: out is 3 planes of 256 x 256
// (flow Y, flow X, cell probability), as CPSAM.forward returns them for a one-channel input.
bool forward(const Model& model, Engine& engine, const float* tileIn, float* out, ThreadPool& pool, Cancel cancel,
             std::string& err);

// exp and GELU as the network uses them, for the tests: float32, exp within 1e-7 of the exact value (relative), GELU
// within 4e-7 (relative) or 2e-7, which is what float32 gives the reference too.
void exponential(float* values, size_t count);
void gelu(float* values, size_t count);

}  // namespace neo2p::cellpose
