// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace neo2p::cnn::residual::means {

// Arithmetic of contiguous float32 [time, height, width] means in the Max
// reference environment (ATen 2.9.1, native/cuda/Reduce.cuh, RTX 3090).
// The grouping fixes the rounding on both host backends; it never queries a
// GPU. Even a single ulp can change the local second moment used for contrast.
constexpr int threads = 512;
constexpr int residentBlocks = 82 * 1536 / threads; // reference SM count and resident threads per SM
constexpr int64_t maxElements = int64_t(1) << 29;  // signed 32-bit byte offsets for float32

inline int ceilDiv(int n, int d) { return 1 + (n - 1) / d; }

inline int blockCount(int values, int outputs, int capacity) {
    if (values < 256 || outputs > capacity) return 1;
    return std::max(ceilDiv(values, 256), std::min(ceilDiv(capacity, outputs), ceilDiv(values, 16)));
}

// MeanOps scales the sum by outputs / inputs. Rounding each operand to
// binary32 before the division matters once the input count exceeds 2^24.
inline float factor(int outputs, int length) {
    return float(outputs) / float(int64_t(outputs) * length);
}

// Combine rows by halving the distance, then columns by doubling it.
inline float fold(float* v, int n, int width) {
    for (int half = n / 2; half >= width; half /= 2)
        for (int i = 0; i < half; ++i) v[i] += v[i + half];
    for (int step = 1; step < width; step *= 2)
        for (int i = 0; i < width; i += 2 * step) v[i] += v[i + step];
    return v[0];
}

// Reduce a strided time axis. Consecutive output pixels are processed in
// vectors of 1, 2 or 4, leaving 16, 8 or 4 independent rows for long traces.
// For shorter traces a single row handles all samples. Plan once per image.
class Temporal {
    struct Part { int start, end, rows, blocks; };
    std::vector<Part> parts;
    float scale;

    void split(int start, int length, int pixels) {
        if (length > 1 && int64_t(length) * pixels > maxElements) {
            split(start, length / 2, pixels);
            split(start + length / 2, length - length / 2, pixels);
            return;
        }
        const int vector = pixels % 2 ? 1 : (pixels % 4 ? 2 : 4);
        const int rows = 16 / vector;
        if (length < rows * 16) {
            parts.push_back({start, start + length, 1, 1});
        } else {
            const int blocks = blockCount(ceilDiv(length, rows), ceilDiv(pixels, 32 * vector), residentBlocks * vector);
            parts.push_back({start, start + length, rows, blocks});
        }
    }

public:
    Temporal(int length, int pixels) : scale(factor(pixels, length)) { split(0, length, pixels); }

    template<class F> float operator()(F value) const {
        float sum = 0;
        for (const auto& p : parts) {
            float merged[16]{};
            for (int b = 0; b < p.blocks; ++b) {
                float s[4][16]{};
                int column = 0;
                for (int64_t i = int64_t(p.start) + b * p.rows; i < p.end; i += p.rows * p.blocks) {
                    const int len = int(std::min<int64_t>(p.rows, p.end - i));
                    for (int j = 0; j < len; ++j) s[column][j] += value(int(i) + j);
                    column = (column + 1) % 4;
                }
                for (int j = 0; j < p.rows; ++j)
                    s[0][j] = s[0][j] + s[1][j] + s[2][j] + s[3][j];
                merged[b % p.rows] += fold(s[0], p.rows, 1);
            }
            sum += fold(merged, p.rows, 1);
        }
        return sum * scale;
    }
};

// Spatial reduction of a batch of complete frames (Max crops are at least
// 96 x 96). Each thread accumulates four adjacent values. The partial vector
// at either end is added by the first row, using the original frame alignment.
template<class F> float spatial(int pixels, int frames, int frame, F value) {
    const float scale = factor(frames, pixels);
    const int shift = int((int64_t(frame) * pixels) % 4);
    const int lead = (4 - shift) % 4;
    const int end = pixels - (pixels - lead) % 4;
    while (frames > 1 && int64_t(frames) * pixels > maxElements) {
        const int half = frames / 2;
        if (frame < half) frames = half;
        else {
            frame -= half;
            frames -= half;
        }
    }
    const int blocks = blockCount(ceilDiv(pixels, threads), frames, residentBlocks);
    float merged[threads]{};
    for (int b = 0; b < blocks; ++b) {
        float s[threads][4]{};
        if (!b) for (int i = 0; i < lead; ++i) s[shift + i][0] = value(i);
        for (int64_t first = lead + 4LL * threads * b; first < end; first += 4LL * threads * blocks) {
            const int n = int(std::min<int64_t>(threads, (end - first) / 4));
            for (int j = 0; j < n; ++j)
                for (int k = 0; k < 4; ++k) s[j][k] += value(int(first) + 4 * j + k);
        }
        if (!b) for (int i = end; i < pixels; ++i) s[i - end][0] += value(i);
        float row[threads];
        for (int j = 0; j < threads; ++j) row[j] = s[j][0] + s[j][1] + s[j][2] + s[j][3];
        merged[b % threads] += fold(row, threads, 32);
    }
    return fold(merged, threads, 32) * scale;
}

}  // namespace neo2p::cnn::residual::means
