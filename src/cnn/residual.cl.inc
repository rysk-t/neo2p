// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// Like Light, one group computes 64 pixels from slabs of 16 channels.
// Emulate bfloat16 tensor boundaries with integer round-to-nearest-even.
R"cl(
float bf16(float x) {
    uint u = as_uint(x);
    if ((u & 0x7f800000U) == 0x7f800000U) return x;
    return as_float((u + 0x7fffU + ((u >> 16) & 1U)) & 0xffff0000U);
}

__kernel void conv(__global const float *src, __global float *dst,
                   __global const float *skip, __global const float *params,
                   int offset, int stem, int dilation, int residual, int h, int w) {
    __local float inputTile[64][16];
    __local float kernelTile[16][64];
    const int c = get_local_id(0), i = get_local_id(1);
    const int y = get_group_id(1), x = get_group_id(0) * 64 + i;
    const int channels = stem ? 32 : 64, size = stem ? 4 : 3, stride = stem ? 2 : 1;
    __global const float *weights = params + offset;
    float4 sums[4] = {0, 0, 0, 0};
    for (int group = 0; group < channels; group += 32) for (int k = 0; k < size * size; ++k) {
        const int yy = y * stride + (k / size - 1) * dilation;
        const int px = x * stride + (k % size - 1) * dilation;
        for (int j = 0; j < 32; j += 16) {
            for (int r = 0; r < 4; ++r) {
                const int xx = px + r * 16 * stride;
                inputTile[i + r * 16][c] = ((uint)yy < (uint)(h * stride) && (uint)xx < (uint)(w * stride))
                    ? src[(yy * w * stride + xx) * channels + group + j + c] : 0.f;
                kernelTile[i][c + 16 * r] = weights[(group * size * size + k * 32 + j + i) * 64 + c + 16 * r];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            // Same aligned eight-product accumulation as residual_math.h.
            // Each uint exponent here has the sum of two float biases.
            for (int z = 0; z < 16; z += 8) {
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint mask = 0x7f800000U;
                    const uint bias = 127U, productBias = 2U * bias, fraction = 24U;
                    uint4 e = max((as_uint4(sums[b]) & mask) + (bias << 23), (productBias - 100U) << 23);
                    float4 products[8];
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const float4 a = (float4)(inputTile[i][z + q], inputTile[i + 16][z + q],
                                                  inputTile[i + 32][z + q], inputTile[i + 48][z + q]);
                        const float weight = kernelTile[z + q][c + 16 * b];
                        products[q] = a * weight;
                        const uint4 exponent = as_uint4(a) & mask;
                        // Preserve a nonfinite activation even under a zero weight.
                        e = max(e, select(exponent + (as_uint(weight) & mask), (uint4)0xff000000U, exponent == mask));
                    }
                    // Do not convert unbounded products to fixed point. Propagate
                    // the failure to the readback check, keeping barriers uniform.
                    if (any(e > ((productBias + 125U) << 23))) {
                        sums[b] = (float4)(NAN);
                        continue;
                    }
                    const float4 norm = as_float4(((productBias + bias + fraction) << 23) - e);
                    int4 fixed = convert_int4_rtz(sums[b] * norm);
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) fixed += convert_int4_rtz(products[q] * norm);
                    sums[b] = convert_float4_rtz(fixed) * as_float4(e - ((bias + fraction) << 23));
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    __global const float *scale = weights + size * size * channels * 64;
    for (int r = 0; r < 4; ++r) {
        if (x + r * 16 >= w) continue;
        for (int b = 0; b < 4; ++b) {
            const int ch = c + 16 * b, index = (y * w + x + r * 16) * 64 + ch;
            float centered = (bf16(sums[b][r]) - scale[128 + ch]) * scale[ch];
            float z = bf16(fma(centered, scale[192 + ch], scale[64 + ch]));
            if (residual) z = bf16(z + skip[index]);
            dst[index] = bf16(z / (1.f + exp(-z)));
        }
    }
}
)cl"
