// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "cnn/network.h"
#include "cnn/math.h"
#include "motion_correct.h"

#include <algorithm>
#include <cstring>

namespace neo2p::cnn {
namespace {

template<int In>
void layer(const float* src, float* dst, const float* skip, int h, int w, const Conv<In>& kernel, int d, int g,
           ThreadPool& pool, Cancel cancel) {
    // The patch and result for 128 pixels fit in the private cache of a worker.
    constexpr int chunk = 128;
    const int n = h * w, count = (n + chunk - 1) / chunk;
    std::atomic<int> next{0};
    int offset[9];
    for (int i = 0; i < 9; ++i) offset[i] = viewIndex(i, 3, g) * In;
    pool.run(std::min(count, pool.size()), [&](int) {
        std::vector<float> patches(chunk * 9 * In);
        while (!stopped(cancel) && !pool.failed()) {
            const int block = next.fetch_add(1, std::memory_order_relaxed);
            if (block >= count) break;
            const int start = block * chunk, len = std::min(n - start, chunk);
            int y = start / w, x = start % w;
            for (int i = 0; i < len; ++i) {
                float* patch = patches.data() + i * 9 * In;
                for (int k = 0; k < 9; ++k) {
                    const int yy = y + (k / 3 - 1) * d;
                    const int xx = x + (k % 3 - 1) * d;
                    if (unsigned(yy) < unsigned(h) && unsigned(xx) < unsigned(w))
                        std::memcpy(patch + offset[k], src + (yy * w + xx) * In, In * sizeof(float));
                    else
                        std::fill_n(patch + offset[k], In, 0.f);
                }
                if (++x == w) x = 0, ++y;
            }
            float* out = dst + start * width;
            multiply<9 * In, width>(patches.data(), &kernel.w[0][0][0], out, len);
            for (int i = 0; i < len; ++i) {
                for (int c = 0; c < width; ++c) {
                    const float v = out[i * width + c] + kernel.b[c] +
                                    (skip ? skip[(start + i) * width + c] : 0.f);
                    out[i * width + c] = v * sigmoid(v);
                }
            }
        }
    });
}

class Cpu final : public Backend {
    const std::string label = "CPU";
    std::vector<float> a, b, c;

public:
    const std::string& name() const override { return label; }
    bool forward(const float* input, int h, int w, const Member& net, int view, float* output,
                 ThreadPool& pool, Cancel cancel, std::string& err) override {
        const auto size = size_t(h) * w * width;
        a.resize(size);
        b.resize(size);
        c.resize(size);
        layer(input, a.data(), nullptr, h, w, net.first, 1, view, pool, cancel);
        for (int i = 0; i < 5; ++i) {
            if (stopped(cancel)) return err = "Canceled", false;
            const auto& block = net.blocks[i];
            layer(a.data(), b.data(), nullptr, h, w, block.inner, dilation[i], view, pool, cancel);
            layer(b.data(), i == 4 ? output : c.data(), a.data(), h, w, block.outer, 1, view, pool, cancel);
            a.swap(c);
        }
        if (stopped(cancel)) return err = "Canceled", false;
        return true;
    }
};
}  // namespace

std::unique_ptr<Backend> cpu() { return std::make_unique<Cpu>(); }
}  // namespace neo2p::cnn
