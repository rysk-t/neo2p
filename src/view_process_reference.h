// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// Frozen scalar viewer filter oracle from 06c2cb251e580ac1a18f5f675cb7d4dfa0a02304.
// Keep independent of the optimized implementation; used only by view_process_test.cpp.
#pragma once
#include <algorithm>
#include <cmath>
#include "view_process.h"
namespace neo2p::core::view_reference {
// The stack's frames all the size of the first; false if empty or not.
static bool sameSize(const std::vector<Frame>& st) {
    if (st.empty() || st[0].width <= 0) return false;
    for (const Frame& f : st)
        if (f.width != st[0].width || f.height != st[0].height || f.channels != st[0].channels) return false;
    return true;
}
static int16_t toValue(double v) { return int16_t(std::clamp<long>(std::lround(v), -32768, 32767)); }

void median3d(std::vector<Frame>& st, const int size[3], motion::ThreadPool& pool, const std::atomic<bool>& cancel) {
    if (!sameSize(st)) return;
    const int W = st[0].width, H = st[0].height, C = st[0].channels, Z = int(st.size());
    int r[3];
    for (int a = 0; a < 3; ++a) r[a] = (std::max(1, size[a]) | 1) / 2;  // rounded up to odd
    if (!r[0] && !r[1] && !r[2]) return;
    const std::vector<Frame> src = st;
    pool.run(Z * C, [&](int job) {
        const int z = job % Z, c = job / Z;
        std::vector<int16_t> buf;
        buf.reserve(size_t(2 * r[0] + 1) * (2 * r[1] + 1) * (2 * r[2] + 1));
        int16_t* dst = st[size_t(z)].channel(c);
        for (int y = 0; y < H && !cancel; ++y)
            for (int x = 0; x < W; ++x) {
                buf.clear();
                for (int k = -r[2]; k <= r[2]; ++k) {
                    const int16_t* p = src[size_t(std::clamp(z + k, 0, Z - 1))].channel(c);
                    for (int j = -r[1]; j <= r[1]; ++j) {
                        const int16_t* row = p + size_t(std::clamp(y + j, 0, H - 1)) * W;
                        for (int i = -r[0]; i <= r[0]; ++i) buf.push_back(row[std::clamp(x + i, 0, W - 1)]);
                    }
                }
                auto mid = buf.begin() + long(buf.size() / 2);
                std::nth_element(buf.begin(), mid, buf.end());
                dst[size_t(y) * W + x] = *mid;
            }
    });
}

void gauss3d(std::vector<Frame>& st, const float sigma[3], motion::ThreadPool& pool, const std::atomic<bool>& cancel) {
    if (!sameSize(st)) return;
    const int W = st[0].width, H = st[0].height, C = st[0].channels, Z = int(st.size());
    auto kernel = [](float s) {
        std::vector<double> k;
        if (!(s > 0)) return k;
        const int r = std::max(1, int(std::ceil(3 * s)));
        double sum = 0;
        for (int i = -r; i <= r; ++i) k.push_back(std::exp(-0.5 * i * i / (double(s) * s))), sum += k.back();
        for (double& v : k) v /= sum;
        return k;
    };
    // One line (n values, `stride` apart from p) convolved with k in place, its ends repeated.
    auto line = [](int16_t* p, int n, size_t stride, const std::vector<double>& k, std::vector<double>& in) {
        const int r = int(k.size() / 2);
        in.resize(size_t(n));
        for (int i = 0; i < n; ++i) in[size_t(i)] = p[size_t(i) * stride];
        for (int i = 0; i < n; ++i) {
            double v = 0;
            for (int j = -r; j <= r; ++j) v += k[size_t(j + r)] * in[size_t(std::clamp(i + j, 0, n - 1))];
            p[size_t(i) * stride] = toValue(v);
        }
    };
    const std::vector<double> kx = kernel(sigma[0]), ky = kernel(sigma[1]), kz = kernel(sigma[2]);
    if (!kx.empty())
        pool.run(Z * C, [&](int job) {
            std::vector<double> in;
            int16_t* p = st[size_t(job % Z)].channel(job / Z);
            for (int y = 0; y < H && !cancel; ++y) line(p + size_t(y) * W, W, 1, kx, in);
        });
    if (!ky.empty() && !cancel)
        pool.run(Z * C, [&](int job) {
            std::vector<double> in;
            int16_t* p = st[size_t(job % Z)].channel(job / Z);
            for (int x = 0; x < W && !cancel; ++x) line(p + x, H, size_t(W), ky, in);
        });
    if (!kz.empty() && Z > 1 && !cancel)
        pool.run(H * C, [&](int job) {
            const int y = job % H, c = job / H;
            std::vector<double> in(static_cast<size_t>(Z));
            const int r = int(kz.size() / 2);
            for (int x = 0; x < W && !cancel; ++x) {
                const size_t i = size_t(y) * W + x;
                for (int z = 0; z < Z; ++z) in[size_t(z)] = st[size_t(z)].channel(c)[i];
                for (int z = 0; z < Z; ++z) {
                    double v = 0;
                    for (int j = -r; j <= r; ++j) v += kz[size_t(j + r)] * in[size_t(std::clamp(z + j, 0, Z - 1))];
                    st[size_t(z)].channel(c)[i] = toValue(v);
                }
            }
        });
}

void project(const std::vector<Frame>& st, int mode, Frame& out) {
    if (!sameSize(st)) return;
    const size_t n = st[0].pixels.size();
    out = st[0];
    std::vector<double> acc(n, mode == 2 ? -1e30 : 0.0);
    for (const Frame& f : st)
        for (size_t i = 0; i < n; ++i) acc[i] = mode == 2 ? std::max(acc[i], double(f.pixels[i])) : acc[i] + f.pixels[i];
    for (size_t i = 0; i < n; ++i) out.pixels[i] = toValue(mode == 2 ? acc[i] : acc[i] / double(st.size()));
}

}  // namespace neo2p::core::view_reference