// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// neoSoma CNN Max 1.1ribo-beta on a GPU. Every kernel does the operations of its CPU counterpart
// (max11_network.cpp, max11.h) in the same order, each rounded alone or fused where the CPU code fuses it,
// so the two backends give the same values. Images are row, column, channel.
R"cl(
#pragma OPENCL FP_CONTRACT OFF

float bf16(float x) {
    uint u = as_uint(x);
    if ((u & 0x7f800000U) == 0x7f800000U) return x;
    return as_float((u + 0x7fffU + ((u >> 16) & 1U)) & 0xffff0000U);
}
float8 bf16v(float8 x) {
    const uint8 u = as_uint8(x);
    const uint8 r = (u + 0x7fffU + ((u >> 16) & 1U)) & 0xffff0000U;
    return as_float8(select(r, u, (u & 0x7f800000U) == 0x7f800000U));
}

float expNeg(float t) {
    const float x = -t;
    const int k = (int)fma(x, 0x1.715476p+0f, -.5f);
    const float fk = (float)k;
    float r = fma(fk, -0x1.62e4p-1f, x);
    r = fma(fk, -0x1.7f7d1cp-20f, r);
    float p = 0x1.a01a02p-13f;
    p = fma(p, r, 0x1.6c16c2p-10f);
    p = fma(p, r, 0x1.111112p-7f);
    p = fma(p, r, 0x1.555556p-5f);
    p = fma(p, r, 0x1.555556p-3f);
    p = fma(p, r, .5f);
    p = fma(p, r, 1.f);
    p = fma(p, r, 1.f);
    return p * as_float((uint)(k + 127) << 23);
}
float silu(float z) {
    const float t = fabs(z);
    const float e = expNeg(t < 87.f ? t : 87.f), d = 1.f + e;
    float r = fma(d, -0x1.e1e1e2p-2f, 0x1.69696ap+0f);
    r = fma(r, fma(-d, r, 1.f), r);
    r = fma(r, fma(-d, r, 1.f), r);
    r = fma(r, fma(-d, r, 1.f), r);
    return z * (z >= 0 ? r : e * r);
}

// One item: eight outputs of one pixel. k = 3: a 3 x 3 window of the given dilation, zero outside.
// k = 2: 2 x 2 at stride two. k = 1: the pixel. h, w: of the input.
__kernel void conv(__global const float *src, __global float *dst, __global const float *params,
                   int offset, int bias, int in, int out8, int k, int dilation, int h, int w) {
    const int x = get_global_id(0), y = get_global_id(1), o = get_global_id(2) * 8;
    const int stride = k == 2 ? 2 : 1, ow = w / stride, centre = k == 3 ? 1 : 0;
    float8 acc = 0.f;
    for (int t = 0; t < k * k; ++t) {
        const int yy = y * stride + (t / k - centre) * dilation;
        const int xx = x * stride + (t % k - centre) * dilation;
        if ((uint)yy >= (uint)h || (uint)xx >= (uint)w) continue;
        __global const float *p = src + ((size_t)yy * w + xx) * in;
        __global const float *q = params + offset + (size_t)t * in * out8 + o;
        for (int c = 0; c < in; ++c) acc = fma((float8)(bf16(p[c])), vload8(0, q + (size_t)c * out8), acc);
    }
    if (bias >= 0) acc = acc + vload8(0, params + bias + o);
    vstore8(bf16v(acc), 0, dst + ((size_t)y * ow + x) * out8 + o);
}

// One item: a row's sums of x and x * x for one of the eight groups.
__kernel void sums(__global const float *x, __global float *partial, int w, int channels) {
    const int g = get_global_id(0), y = get_global_id(1), per = channels / 8;
    __global const float *p = x + (size_t)y * w * channels + g * per;
    float s = 0.f, q = 0.f;
    for (int i = 0; i < w; ++i, p += channels)
        for (int c = 0; c < per; ++c) {
            s += p[c];
            q = fma(p[c], p[c], q);
        }
    partial[y * 16 + 2 * g] = s;
    partial[y * 16 + 2 * g + 1] = q;
}

// z = x * scale + shift, then SiLU. With add: dst = SiLU(dst + z).
__kernel void act(__global const float *x, __global float *dst, __global const float *factors, int channels, int add) {
    const size_t k = get_global_id(0);
    const int c = (int)(k % (size_t)channels);
    float z = fma(x[k], factors[2 * c], factors[2 * c + 1]);
    if (add) z = dst[k] + z;
    dst[k] = silu(z);
}

void tap(int o, int n, int *first, int *second, float *wa, float *wb) {
    const int i = o / 2;
    if (o % 2) *first = i, *second = min(i + 1, n - 1), *wa = .75f, *wb = .25f;
    else if (!i) *first = 0, *second = min(1, n - 1), *wa = 1.f, *wb = 0.f;
    else *first = i - 1, *second = i, *wa = .25f, *wb = .75f;
}

// dst (h x w) += the low image (h / 2 x w / 2) at twice its size.
__kernel void up(__global const float *low, __global float *dst, int h, int w, int channels) {
    const int x = get_global_id(0), y = get_global_id(1), lw = w / 2;
    int y0, y1, x0, x1;
    float ya, yb, xa, xb;
    tap(y, h / 2, &y0, &y1, &ya, &yb);
    tap(x, lw, &x0, &x1, &xa, &xb);
    __global const float *a = low + ((size_t)y0 * lw + x0) * channels;
    __global const float *b = low + ((size_t)y0 * lw + x1) * channels;
    __global const float *c = low + ((size_t)y1 * lw + x0) * channels;
    __global const float *d = low + ((size_t)y1 * lw + x1) * channels;
    __global float *out = dst + ((size_t)y * w + x) * channels;
    for (int k = 0; k < channels; ++k) {
        const float top = fma(xa, a[k], xb * b[k]), bottom = fma(xa, c[k], xb * d[k]);
        out[k] = out[k] + bf16(fma(ya, top, yb * bottom));
    }
}
)cl"
