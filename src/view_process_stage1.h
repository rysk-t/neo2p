// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// Frozen first-pass implementation from 54d2835b30926b1a6e06a3123bdda8c172dae50e.
// Test/benchmark only. Do not modify when optimizing the production kernels.
#pragma once
#include <algorithm>
#include <cmath>
#include "view_process.h"
namespace neo2p::core::view_stage1 {
// The stack's frames all the size of the first; false if empty or not.
static bool sameSize(const std::vector<Frame>& st) {
    if (st.empty() || st[0].width <= 0) return false;
    for (const Frame& f : st)
        if (f.width != st[0].width || f.height != st[0].height || f.channels != st[0].channels) return false;
    return true;
}
static int16_t toValue(double v) { return int16_t(std::clamp<long>(std::lround(v), -32768, 32767)); }

void median3d(std::vector<Frame>& st, const int size[3], motion::ThreadPool& pool, const std::atomic<bool>& cancel) {
    if (cancel || !sameSize(st)) return;
    const int W = st[0].width, H = st[0].height, C = st[0].channels, Z = int(st.size());
    int r[3];
    for (int a = 0; a < 3; ++a) r[a] = (std::max(1, size[a]) | 1) / 2;  // rounded up to odd
    // A singleton axis repeats every sample an odd number of times, which
    // leaves the median unchanged.
    if (W == 1) r[0] = 0;
    if (H == 1) r[1] = 0;
    if (Z == 1) r[2] = 0;
    if (H <= 0 || C <= 0 || (!r[0] && !r[1] && !r[2])) return;
    const size_t count = size_t(2 * r[0] + 1) * size_t(2 * r[1] + 1) * size_t(2 * r[2] + 1);
    constexpr int tileRows = 8;
    const int tiles = (H + tileRows - 1) / tileRows;
    // Only this channel's current and preceding source planes can have been
    // overwritten. Future planes are still original in st. Reuse the ring
    // between channels and finish all rows before advancing to the next z.
    const int ringSize = std::min(Z, r[2] + 1);
    std::vector<std::vector<int16_t>> ring;
    ring.reserve(size_t(ringSize));
    for (int i = 0; i < ringSize && !cancel; ++i) ring.emplace_back(size_t(W) * size_t(H));
    if (cancel) return;
    for (int c = 0; c < C && !cancel; ++c) for (int z = 0; z < Z && !cancel; ++z) {
        std::copy_n(st[size_t(z)].channel(c), size_t(W) * size_t(H), ring[size_t(z % ringSize)].data());
        auto plane = [&](int sourceZ) -> const int16_t* {
            return sourceZ <= z ? ring[size_t(sourceZ % ringSize)].data() : st[size_t(sourceZ)].channel(c);
        };
        pool.run(tiles, [&](int tile) {
            if (cancel) return;
            const int yEnd = std::min(H, (tile + 1) * tileRows);
            int16_t* dst = st[size_t(z)].channel(c);
            // For narrow rows, selection avoids clearing a large histogram for
            // every row. Keep its buffer bounded for larger neighborhoods.
            if (count > 27 && (W >= 16 || count > 4095)) {
                // The signed offset gives the histogram the same ordering as int16_t.
                std::vector<size_t> hist(65536, 0);
                size_t coarse[256] = {};
                auto update = [&](int16_t value, bool add) {
                    const unsigned v = unsigned(int(value) + 32768);
                    if (add) { ++hist[v]; ++coarse[v >> 8]; }
                    else { --hist[v]; --coarse[v >> 8]; }
                };
                for (int y = tile * tileRows; y < yEnd && !cancel; ++y) {
                    std::fill(hist.begin(), hist.end(), size_t(0));
                    std::fill(coarse, coarse + 256, size_t(0));
                    for (int k = -r[2]; k <= r[2]; ++k) {
                        const int16_t* p = plane(std::clamp(z + k, 0, Z - 1));
                        for (int j = -r[1]; j <= r[1]; ++j) {
                            const int16_t* row = p + size_t(std::clamp(y + j, 0, H - 1)) * W;
                            for (int i = -r[0]; i <= r[0]; ++i) update(row[std::clamp(i, 0, W - 1)], true);
                        }
                    }
                    for (int x = 0; x < W; ++x) {
                        size_t rank = count / 2;
                        unsigned hi = 0;
                        while (rank >= coarse[hi]) rank -= coarse[hi++];
                        unsigned v = hi << 8;
                        while (rank >= hist[v]) rank -= hist[v++];
                        dst[size_t(y) * W + x] = int16_t(int(v) - 32768);
                        if (x + 1 == W) continue;
                        const int left = std::max(0, x - r[0]);
                        const int right = std::min(W - 1, x + r[0] + 1);
                        for (int k = -r[2]; k <= r[2]; ++k) {
                            const int16_t* p = plane(std::clamp(z + k, 0, Z - 1));
                            for (int j = -r[1]; j <= r[1]; ++j) {
                                const int16_t* row = p + size_t(std::clamp(y + j, 0, H - 1)) * W;
                                update(row[left], false); update(row[right], true);
                            }
                        }
                    }
                }
                return;
            }
            std::vector<int16_t> buf;
            buf.reserve(count);
            for (int y = tile * tileRows; y < yEnd && !cancel; ++y)
                for (int x = 0; x < W; ++x) {
                    buf.clear();
                    for (int k = -r[2]; k <= r[2]; ++k) {
                        const int16_t* p = plane(std::clamp(z + k, 0, Z - 1));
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
}

void gauss3d(std::vector<Frame>& st, const float sigma[3], motion::ThreadPool& pool, const std::atomic<bool>& cancel) {
    if (cancel || !sameSize(st)) return;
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
    const std::vector<double> kx = kernel(sigma[0]), ky = kernel(sigma[1]), kz = kernel(sigma[2]);
    static constexpr int tile = 32;
    const int rowTiles = (H + 7) / 8, colTiles = (W + tile - 1) / tile;
    if (!kx.empty())
        pool.run(Z * C * rowTiles, [&](int job) {
            if (cancel) return;
            const int t = job % rowTiles, z = (job / rowTiles) % Z, c = job / rowTiles / Z;
            int16_t* p = st[size_t(z)].channel(c);
            const int r = int(kx.size() / 2);
            std::vector<int16_t> in(size_t(W) + size_t(r) * 2);
            for (int y = t * 8; y < std::min(H, (t + 1) * 8) && !cancel; ++y) {
                int16_t* row = p + size_t(y) * W;
                std::fill_n(in.data(), r, row[0]);
                std::copy_n(row, W, in.data() + r);
                std::fill_n(in.data() + size_t(r) + W, r, row[W - 1]);
                for (int x0 = 0; x0 < W; x0 += tile) {
                    const int n = std::min(tile, W - x0);
                    double sum[tile] = {};
                    for (int j = 0; j < int(kx.size()); ++j)
                        for (int x = 0; x < n; ++x)
                            sum[x] += kx[size_t(j)] * in[size_t(x0) + size_t(x) + size_t(j)];
                    for (int x = 0; x < n; ++x) row[x0 + x] = toValue(sum[x]);
                }
            }
        });
    if (!ky.empty() && !cancel)
        pool.run(Z * C * colTiles, [&](int job) {
            if (cancel) return;
            const int t = job % colTiles, z = (job / colTiles) % Z, c = job / colTiles / Z;
            const int x0 = t * tile, n = std::min(tile, W - x0), r = int(ky.size() / 2);
            int16_t* p = st[size_t(z)].channel(c);
            const int ringSize = std::min(H, r + 1);
            if (ringSize <= 0) return;
            std::vector<int16_t> in(size_t(ringSize) * n);
            for (int y = 0; y < H && !cancel; ++y) {
                std::copy_n(p + size_t(y) * W + x0, n, in.data() + size_t(y % ringSize) * n);
                if (cancel) break;
                double sum[tile] = {};
                for (int j = -r; j <= r; ++j) {
                    const int sourceY = std::clamp(y + j, 0, H - 1);
                    const int16_t* row = sourceY <= y ? in.data() + size_t(sourceY % ringSize) * n
                                                       : p + size_t(sourceY) * W + x0;
                    for (int x = 0; x < n; ++x) sum[x] += ky[size_t(j + r)] * row[x];
                }
                for (int x = 0; x < n; ++x) p[size_t(y) * W + x0 + x] = toValue(sum[x]);
            }
        });
    if (!kz.empty() && Z > 1 && !cancel)
        pool.run(rowTiles * C * colTiles, [&](int job) {
            if (cancel) return;
            const int t = job % colTiles, yt = (job / colTiles) % rowTiles, c = job / colTiles / rowTiles;
            const int x0 = t * tile, n = std::min(tile, W - x0), r = int(kz.size() / 2);
            const int ringSize = std::min(Z, r + 1);
            std::vector<int16_t> in(size_t(ringSize) * n);
            for (int y = yt * 8; y < std::min(H, (yt + 1) * 8) && !cancel; ++y) {
                const size_t offset = size_t(y) * W + x0;
                for (int z = 0; z < Z && !cancel; ++z) {
                    std::copy_n(st[size_t(z)].channel(c) + offset, n, in.data() + size_t(z % ringSize) * n);
                    if (cancel) break;
                    double sum[tile] = {};
                    for (int j = -r; j <= r; ++j) {
                        const int sourceZ = std::clamp(z + j, 0, Z - 1);
                        const int16_t* row = sourceZ <= z ? in.data() + size_t(sourceZ % ringSize) * n
                                                           : st[size_t(sourceZ)].channel(c) + offset;
                        for (int x = 0; x < n; ++x) sum[x] += kz[size_t(j + r)] * row[x];
                    }
                    int16_t* dst = st[size_t(z)].channel(c) + offset;
                    for (int x = 0; x < n; ++x) dst[x] = toValue(sum[x]);
                }
            }
        });
}

void project(const std::vector<Frame>& st, int mode, Frame& out) {
    if (!sameSize(st)) return;
    const size_t n = st[0].pixels.size();
    out = st[0];
    if (mode == 2) {
        for (size_t z = 1; z < st.size(); ++z)
            for (size_t i = 0; i < n; ++i) out.pixels[i] = std::max(out.pixels[i], st[z].pixels[i]);
    } else {
        constexpr size_t tile = 1024;
        for (size_t base = 0; base < n; base += tile) {
            const size_t len = std::min(tile, n - base);
            if (st.size() <= 65536) {
                int32_t acc[tile] = {};
                for (const Frame& f : st)
                    for (size_t i = 0; i < len; ++i) acc[i] += f.pixels[base + i];
                for (size_t i = 0; i < len; ++i) out.pixels[base + i] = toValue(double(acc[i]) / double(st.size()));
            } else {
                double acc[tile] = {};
                for (const Frame& f : st)
                    for (size_t i = 0; i < len; ++i) acc[i] += f.pixels[base + i];
                for (size_t i = 0; i < len; ++i) out.pixels[base + i] = toValue(acc[i] / double(st.size()));
            }
        }
    }
}

}  // namespace neo2p::core::view_stage1