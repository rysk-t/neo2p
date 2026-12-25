// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
//
// The network of Cellpose-SAM (cellpose 4.2.1, vit.py: CPSAM.forward; BSD-3-Clause) with the image encoder of Segment
// Anything (segment_anything/modeling/image_encoder.py; Apache-2.0), written again in C++ for neo2p: no code of either
// is copied, the arithmetic follows theirs step for step in float32.

#include "cellpose/network.h"
#include "motion_correct.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>

#if defined(NEO2P_ACCELERATE)
#include <mkl_cblas.h>
#elif defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#define NEO2P_CELLPOSE_AVX2 1
#endif

namespace neo2p::cellpose {
namespace {

#if !defined(NEO2P_ACCELERATE)
// A blocked product in the manner of Goto and van de Geijn: B packed in strips of `across` columns, A in strips of
// `down` rows, and a kernel that holds a down x across block of C in registers.
constexpr int down = 6, across = 16, depthBlock = 256, rowBlock = 96, columnBlock = 2048;

inline void kernel(int k, const float* a, const float* b, float* c, int ldc, int rows, int columns) {
#if defined(NEO2P_CELLPOSE_AVX2)
    __m256 left[down], right[down];
    for (int r = 0; r < down; ++r) left[r] = right[r] = _mm256_setzero_ps();
    for (int p = 0; p < k; ++p) {
        const __m256 b0 = _mm256_loadu_ps(b + p * across), b1 = _mm256_loadu_ps(b + p * across + 8);
        for (int r = 0; r < down; ++r) {
            const __m256 v = _mm256_broadcast_ss(a + p * down + r);
            left[r] = _mm256_fmadd_ps(v, b0, left[r]);
            right[r] = _mm256_fmadd_ps(v, b1, right[r]);
        }
    }
    if (rows == down && columns == across) {
        for (int r = 0; r < down; ++r) {
            float* row = c + size_t(r) * ldc;
            _mm256_storeu_ps(row, _mm256_add_ps(_mm256_loadu_ps(row), left[r]));
            _mm256_storeu_ps(row + 8, _mm256_add_ps(_mm256_loadu_ps(row + 8), right[r]));
        }
        return;
    }
    float block[down][across];
    for (int r = 0; r < down; ++r) _mm256_storeu_ps(block[r], left[r]), _mm256_storeu_ps(block[r] + 8, right[r]);
#else
    float block[down][across] = {};
    for (int p = 0; p < k; ++p)
        for (int r = 0; r < down; ++r) {
            const float v = a[p * down + r];
            for (int j = 0; j < across; ++j) block[r][j] += v * b[p * across + j];
        }
#endif
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < columns; ++j) c[size_t(r) * ldc + j] += block[r][j];
}
#endif

struct Scratch {
    std::vector<float> a, b;
};

}  // namespace

void multiply(int m, int n, int k, const float* a, int lda, const float* b, int ldb, bool transposedB, float* c, int ldc) {
    if (m <= 0 || n <= 0) return;
#if defined(NEO2P_ACCELERATE)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, transposedB ? CblasTrans : CblasNoTrans, m, n, k, 1.f, a, lda, b, ldb, 0.f, c, ldc);
#else
    for (int i = 0; i < m; ++i) std::fill_n(c + size_t(i) * ldc, n, 0.f);
    thread_local Scratch scratch;
    scratch.b.resize(size_t(depthBlock) * (columnBlock + across));
    scratch.a.resize(size_t(depthBlock) * (rowBlock + down));
    for (int jc = 0; jc < n; jc += columnBlock) {
        const int nc = std::min(columnBlock, n - jc);
        for (int pc = 0; pc < k; pc += depthBlock) {
            const int kc = std::min(depthBlock, k - pc);
            float* packedB = scratch.b.data();
            for (int j = 0; j < nc; j += across) {
                const int columns = std::min(across, nc - j);
                float* strip = packedB + size_t(j / across) * kc * across;
                for (int p = 0; p < kc; ++p) {
                    float* dst = strip + size_t(p) * across;
                    if (transposedB)
                        for (int x = 0; x < columns; ++x) dst[x] = b[size_t(jc + j + x) * ldb + pc + p];
                    else
                        std::memcpy(dst, b + size_t(pc + p) * ldb + jc + j, size_t(columns) * sizeof(float));
                    for (int x = columns; x < across; ++x) dst[x] = 0;
                }
            }
            for (int ic = 0; ic < m; ic += rowBlock) {
                const int mc = std::min(rowBlock, m - ic);
                float* packedA = scratch.a.data();
                for (int i = 0; i < mc; i += down) {
                    const int rows = std::min(down, mc - i);
                    float* strip = packedA + size_t(i / down) * kc * down;
                    for (int r = 0; r < down; ++r) {
                        if (r < rows) {
                            const float* src = a + size_t(ic + i + r) * lda + pc;
                            for (int p = 0; p < kc; ++p) strip[size_t(p) * down + r] = src[p];
                        } else {
                            for (int p = 0; p < kc; ++p) strip[size_t(p) * down + r] = 0;
                        }
                    }
                }
                for (int j = 0; j < nc; j += across)
                    for (int i = 0; i < mc; i += down)
                        kernel(kc, packedA + size_t(i / down) * kc * down, packedB + size_t(j / across) * kc * across,
                               c + size_t(ic + i) * ldc + jc + j, ldc, std::min(down, mc - i), std::min(across, nc - j));
            }
        }
    }
#endif
}

namespace {

// Cephes' expf: the argument reduced by ln 2 in two parts, a degree-5 polynomial, the power of two by its bits. Written
// without branches so that the loops over it are vectorized.
inline float exponentialOf(float x) {
    x = std::min(88.3762626647949f, std::max(-87.3365478515625f, x));
    const float steps = std::floor(x * 1.44269504088896341f + .5f);
    x -= steps * .693359375f;
    x -= steps * -2.12194440e-4f;
    float p = 1.9875691500e-4f;
    p = p * x + 1.3981999507e-3f;
    p = p * x + 8.3334519073e-3f;
    p = p * x + 4.1665795894e-2f;
    p = p * x + 1.6666665459e-1f;
    p = p * x + 5.0000001201e-1f;
    const float y = p * x * x + x + 1.f;
    const std::uint32_t bits = std::uint32_t(std::int32_t(steps) + 127) << 23;
    float scale;
    std::memcpy(&scale, &bits, sizeof scale);
    return y * scale;
}

// 0.5 x (1 + erf(x / sqrt 2)), by the complementary error function's Chebyshev fit (Numerical Recipes' erfcc,
// fractional error under 1.2e-7 everywhere), so the negative tail keeps its relative accuracy.
inline float geluOf(float x) {
    const float z = std::fabs(x) * .70710678118654752f;
    const float t = 1.f / (1.f + .5f * z);
    float p = .17087277f;
    p = p * t - .82215223f;
    p = p * t + 1.48851587f;
    p = p * t - 1.13520398f;
    p = p * t + .27886807f;
    p = p * t - .18628806f;
    p = p * t + .09678418f;
    p = p * t + .37409196f;
    p = p * t + 1.00002368f;
    const float complement = t * exponentialOf(-z * z - 1.26551223f + t * p);  // erfc(z), z >= 0
    return .5f * x * (x < 0 ? complement : 2.f - complement);
}

// Over the last dimension, as torch.nn.LayerNorm(eps=1e-6) and segment_anything's LayerNorm2d.
void normalize(const float* x, float* y, int rows, int n, const std::vector<float>& weight, const std::vector<float>& bias) {
    for (int r = 0; r < rows; ++r) {
        const float* in = x + size_t(r) * n;
        float* out = y + size_t(r) * n;
        double sum = 0;
        for (int i = 0; i < n; ++i) sum += in[i];
        const float mean = float(sum / n);
        double square = 0;
        for (int i = 0; i < n; ++i) {
            const float d = in[i] - mean;
            square += double(d) * d;
        }
        const float inverse = 1.f / std::sqrt(float(square / n) + 1e-6f);
        for (int i = 0; i < n; ++i) out[i] = (in[i] - mean) * inverse * weight[size_t(i)] + bias[size_t(i)];
    }
}

class Processor final : public Engine {
    ThreadPool& pool;
    const std::string text = "CPU";

public:
    explicit Processor(ThreadPool& p) : pool(p) {}
    const std::string& label() const override { return text; }
    bool linear(const Linear& layer, const float* x, int rows, float* y, std::string&) override {
        // Each worker multiplies a run of rows; the packing of the weights is repeated for each and costs little.
        const int parts = std::max(1, std::min(pool.size(), rows / 6));
        pool.run(parts, [&](int part) {
            const int first = int(std::int64_t(rows) * part / parts), last = int(std::int64_t(rows) * (part + 1) / parts);
            multiply(last - first, layer.out, layer.in, x + size_t(first) * layer.in, layer.in, layer.weight.data(),
                     layer.out, false, y + size_t(first) * layer.out, layer.out);
            if (!layer.bias.empty())
                for (int r = first; r < last; ++r) {
                    float* row = y + size_t(r) * layer.out;
                    for (int i = 0; i < layer.out; ++i) row[i] += layer.bias[size_t(i)];
                }
        });
        return true;
    }
};

// Attention of one block (segment_anything's Attention with use_rel_pos, global over the 32 x 32 tokens).
void attention(const Model& m, const Block& block, const float* qkv, float* out, ThreadPool& pool, Cancel cancel) {
    const int width = m.width, heads = m.heads, headWidth = width / heads;
    const float scale = 1.f / std::sqrt(float(headWidth));
    pool.run(heads, [&](int head) {
        if (stopped(cancel)) return;
        thread_local std::vector<float> scores, scaled, across;
        scores.resize(size_t(tokens) * tokens);
        scaled.resize(size_t(tokens) * headWidth);
        across.resize(size_t(2) * grid);
        const float* q = qkv + size_t(head) * headWidth;
        const float* k = q + width;
        const float* v = k + width;
        for (int t = 0; t < tokens; ++t)
            for (int c = 0; c < headWidth; ++c) scaled[size_t(t) * headWidth + c] = q[size_t(t) * 3 * width + c] * scale;
        multiply(tokens, tokens, headWidth, scaled.data(), headWidth, k, 3 * width, true, scores.data(), tokens);
        for (int t = 0; t < tokens; ++t) {
            // add_decomposed_rel_pos: the query (not scaled) against the tables of its row and of its column.
            const float* query = q + size_t(t) * 3 * width;
            const int y = t / grid, x = t % grid;
            for (int other = 0; other < grid; ++other) {
                const float* tableH = block.relativeH.data() + size_t(y - other + grid - 1) * headWidth;
                const float* tableW = block.relativeW.data() + size_t(x - other + grid - 1) * headWidth;
                float h = 0, w = 0;
                for (int c = 0; c < headWidth; ++c) h += query[c] * tableH[c], w += query[c] * tableW[c];
                across[size_t(other)] = h, across[size_t(grid + other)] = w;
            }
            float* row = scores.data() + size_t(t) * tokens;
            float highest = -INFINITY;
            for (int ky = 0; ky < grid; ++ky) {
                const float h = across[size_t(ky)];
                float* part = row + ky * grid;
                for (int kx = 0; kx < grid; ++kx) part[kx] += h + across[size_t(grid + kx)];
                for (int kx = 0; kx < grid; ++kx) highest = std::max(highest, part[kx]);
            }
            for (int i = 0; i < tokens; ++i) row[i] = exponentialOf(row[i] - highest);
            float sum = 0;
            for (int i = 0; i < tokens; ++i) sum += row[i];
            const float inverse = 1.f / sum;
            for (int i = 0; i < tokens; ++i) row[i] *= inverse;
        }
        multiply(tokens, headWidth, tokens, scores.data(), tokens, v, 3 * width, false, out + size_t(head) * headWidth, width);
    });
}

}  // namespace

void exponential(float* values, size_t count) {
    for (size_t i = 0; i < count; ++i) values[i] = exponentialOf(values[i]);
}

void gelu(float* values, size_t count) {
    for (size_t i = 0; i < count; ++i) values[i] = geluOf(values[i]);
}

std::unique_ptr<Engine> processor(ThreadPool& pool) { return std::make_unique<Processor>(pool); }

bool forward(const Model& m, Engine& engine, const float* tileIn, float* out, ThreadPool& pool, Cancel cancel,
             std::string& err) {
    const int width = m.width, neck = m.neck;
    std::vector<float> x(size_t(tokens) * width), y(size_t(tokens) * width), normed(size_t(tokens) * width);
    std::vector<float> wide(size_t(tokens) * 4 * width);
    {
        std::vector<float> patches(size_t(tokens) * patch * patch);
        for (int t = 0; t < tokens; ++t)
            for (int ky = 0; ky < patch; ++ky)
                std::memcpy(patches.data() + (size_t(t) * patch + ky) * patch,
                            tileIn + size_t(t / grid * patch + ky) * tile + size_t(t % grid) * patch, patch * sizeof(float));
        if (!engine.linear(m.embed, patches.data(), tokens, x.data(), err)) return false;
        for (size_t i = 0; i < x.size(); ++i) x[i] += m.position[i];
    }
    const auto rows = [&](const std::function<void(int first, int last)>& fn) {
        const int parts = std::min(pool.size(), tokens / 16);
        pool.run(parts, [&](int part) { fn(tokens * part / parts, tokens * (part + 1) / parts); });
    };
    for (const Block& block : m.blocks) {
        if (stopped(cancel)) return err = "Canceled", false;
        rows([&](int first, int last) {
            normalize(x.data() + size_t(first) * width, normed.data() + size_t(first) * width, last - first, width,
                      block.norm1Weight, block.norm1Bias);
        });
        if (!engine.linear(block.qkv, normed.data(), tokens, wide.data(), err)) return false;
        attention(m, block, wide.data(), normed.data(), pool, cancel);
        if (stopped(cancel)) return err = "Canceled", false;
        if (!engine.linear(block.proj, normed.data(), tokens, y.data(), err)) return false;
        rows([&](int first, int last) {
            for (size_t i = size_t(first) * width; i < size_t(last) * width; ++i) x[i] += y[i];
            normalize(x.data() + size_t(first) * width, normed.data() + size_t(first) * width, last - first, width,
                      block.norm2Weight, block.norm2Bias);
        });
        if (!engine.linear(block.lin1, normed.data(), tokens, wide.data(), err)) return false;
        rows([&](int first, int last) { gelu(wide.data() + size_t(first) * 4 * width, size_t(last - first) * 4 * width); });
        if (!engine.linear(block.lin2, wide.data(), tokens, y.data(), err)) return false;
        for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
    }
    if (stopped(cancel)) return err = "Canceled", false;
    // The neck: 1 x 1 convolution, LayerNorm2d, 3 x 3 convolution (zero padding), LayerNorm2d; then the readout.
    std::vector<float> a(size_t(tokens) * neck), b(size_t(tokens) * neck), around(size_t(tokens) * 9 * neck);
    if (!engine.linear(m.neck1, x.data(), tokens, a.data(), err)) return false;
    normalize(a.data(), b.data(), tokens, neck, m.neckNorm1Weight, m.neckNorm1Bias);
    for (int t = 0; t < tokens; ++t)
        for (int k = 0; k < 9; ++k) {
            const int yy = t / grid + k / 3 - 1, xx = t % grid + k % 3 - 1;
            float* dst = around.data() + (size_t(t) * 9 + k) * neck;
            if (unsigned(yy) < unsigned(grid) && unsigned(xx) < unsigned(grid))
                std::memcpy(dst, b.data() + size_t(yy * grid + xx) * neck, size_t(neck) * sizeof(float));
            else
                std::fill_n(dst, neck, 0.f);
        }
    if (!engine.linear(m.neck2, around.data(), tokens, a.data(), err)) return false;
    normalize(a.data(), b.data(), tokens, neck, m.neckNorm2Weight, m.neckNorm2Bias);
    std::vector<float> read(size_t(tokens) * readout);
    if (!engine.linear(m.out, b.data(), tokens, read.data(), err)) return false;
    // conv_transpose2d with W2 (the identity): channel c * 64 + i * 8 + j of a token is pixel (i, j) of its patch.
    for (int t = 0; t < tokens; ++t)
        for (int c = 0; c < outputs; ++c)
            for (int i = 0; i < patch; ++i)
                std::memcpy(out + (size_t(c) * tile + size_t(t / grid) * patch + i) * tile + size_t(t % grid) * patch,
                            read.data() + size_t(t) * readout + (size_t(c) * patch + i) * patch, patch * sizeof(float));
    return true;
}

}  // namespace neo2p::cellpose
