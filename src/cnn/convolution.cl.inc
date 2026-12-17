// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// One workgroup computes 64 neighbouring pixels, each with 48 outputs.
// Use the same weight order as the CPU. Load each 16-channel slab of the
// image and the weights once per group, keeping the dot products in registers.
R"cl(
__kernel void conv(__global const float *src, __global float *dst,
                   __global const float *skip, __global const float *params,
                   int offset, int inChannels, int dilation, int residual,
                   int h, int w, int view) {
    __local float inputTile[64][16];
    __local float kernelTile[16][48];
    const int c = get_local_id(0), i = get_local_id(1);
    const int y = get_group_id(1), x = get_group_id(0) * 64 + i;
    __global const float *weights = params + offset;
    float4 a = 0, b = 0, d = 0;
    for (int k = 0; k < 9; ++k) {
        int dy = k / 3 - 1, dx = k % 3 - 1;
        for (int turn = 0; turn < (view & 3); ++turn) {
            int old = dy;
            dy = dx;
            dx = -old;
        }
        if (view >= 4) dx = -dx;
        const int py = y + dy * dilation;
        const int px = x + dx * dilation;
        for (int j = 0; j < inChannels; j += 16) {
            for (int r = 0; r < 4; ++r) {
                const int xx = px + r * 16;
                inputTile[i + r * 16][c] = ((uint)py < (uint)h && (uint)xx < (uint)w)
                    ? src[(py * w + xx) * inChannels + j + c] : 0.f;
            }
            const int idx = ((k * inChannels + j + i) * 48) + c;
            kernelTile[i][c]      = weights[idx];
            kernelTile[i][c + 16] = weights[idx + 16];
            kernelTile[i][c + 32] = weights[idx + 32];
            barrier(CLK_LOCAL_MEM_FENCE);
            #pragma unroll
            for (int v = 0; v < 16; ++v) {
                float4 t = (float4)(inputTile[i][v], inputTile[i + 16][v],
                                    inputTile[i + 32][v], inputTile[i + 48][v]);
                a = fma(t, (float4)(kernelTile[v][c]), a);
                b = fma(t, (float4)(kernelTile[v][c + 16]), b);
                d = fma(t, (float4)(kernelTile[v][c + 32]), d);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    __global const float *bias = weights + 9 * inChannels * 48;
    for (int r = 0; r < 4; ++r) {
        if (x + r * 16 >= w) continue;
        const int dest = (y * w + x + r * 16) * 48 + c;
        float rows[3] = {a[r], b[r], d[r]};
        for (int j = 0; j < 3; ++j) {
            const int index = dest + 16 * j;
            float value = rows[j] + bias[c + 16 * j];
            if (residual) value += skip[index];
            dst[index] = value * (1.f / (1.f + exp(-value)));
        }
    }
}
)cl"
