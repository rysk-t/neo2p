// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// neoSoma CNN Max 1.1ribo-beta: the network on the CPU, the masks of each centre, and the detection.
// The reference runs the convolutions in bfloat16 and the normalisations in float32. Here a convolution takes its
// input and weights rounded to bfloat16, adds the products in float32 in one order (taps, then input channels, each
// product fused with the sum) and rounds the result; the OpenCL kernels (max11.cl.inc) do the same operations in the
// same order, so the two give the same values.
#include "cnn/max11.h"
#include "cnn/residual_features.h"
#include "finite_bits.h"
#include "motion_correct.h"
#include "s2p_shared.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#elif defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace neo2p::cnn::max11 {
namespace {

using residual::checkCancel;

template<class F> void rows(ThreadPool& pool, int h, F&& fn) {
    const int step = std::max(1, h / (4 * pool.size())), n = (h + step - 1) / step;
    pool.run(n, [&](int i) { fn(i * step, std::min(h, (i + 1) * step)); });
}

// acc[0 .. n) += x * w[0 .. n), each fused; n is a multiple of eight.
inline void accumulate(float* acc, const float* in, const float* w, int channels, int out8, int o0, int n) {
#if defined(__AVX2__) && defined(__FMA__)
    __m256 r[6];
    const int regs = n / 8;
    for (int i = 0; i < regs; ++i) r[i] = _mm256_loadu_ps(acc + 8 * i);
    for (int c = 0; c < channels; ++c) {
        const __m256 x = _mm256_broadcast_ss(in + c);
        const float* wc = w + size_t(c) * out8 + o0;
        for (int i = 0; i < regs; ++i) r[i] = _mm256_fmadd_ps(x, _mm256_loadu_ps(wc + 8 * i), r[i]);
    }
    for (int i = 0; i < regs; ++i) _mm256_storeu_ps(acc + 8 * i, r[i]);
#elif defined(__ARM_NEON) && defined(__aarch64__)
    float32x4_t r[12];
    const int regs = n / 4;
    for (int i = 0; i < regs; ++i) r[i] = vld1q_f32(acc + 4 * i);
    for (int c = 0; c < channels; ++c) {
        const float32x4_t x = vdupq_n_f32(in[c]);
        const float* wc = w + size_t(c) * out8 + o0;
        for (int i = 0; i < regs; ++i) r[i] = vfmaq_f32(r[i], x, vld1q_f32(wc + 4 * i));
    }
    for (int i = 0; i < regs; ++i) vst1q_f32(acc + 4 * i, r[i]);
#else
    for (int c = 0; c < channels; ++c) {
        const float x = in[c];
        const float* wc = w + size_t(c) * out8 + o0;
        for (int i = 0; i < n; ++i) acc[i] = std::fma(x, wc[i], acc[i]);
    }
#endif
}

// src: h x w x in (any float32 values, rounded here). dst: (h / stride) x (w / stride) x out8, bfloat16 values.
// k = 3: a 3 x 3 window of the given dilation, zero outside. k = 2: 2 x 2 at stride two. k = 1: the pixel.
void convolve(const Values& src, int h, int w, const Conv& c, int dilation, Values& dst, Values& rounded,
              ThreadPool& pool, Cancel cancel) {
    const int stride = c.k == 2 ? 2 : 1, oh = h / stride, ow = w / stride;
    rounded.resize(src.size());
    rows(pool, h, [&](int r0, int r1) {
        for (size_t i = size_t(r0) * w * c.in; i < size_t(r1) * w * c.in; ++i) rounded[i] = bf16(src[i]);
    });
    dst.resize(size_t(oh) * ow * c.out8);
    rows(pool, oh, [&](int r0, int r1) {
        float acc[48];
        for (int y = r0; y < r1; ++y) {
            checkCancel(cancel);
            for (int x = 0; x < ow; ++x) {
                float* out = dst.data() + (size_t(y) * ow + x) * c.out8;
                for (int o0 = 0; o0 < c.out8; o0 += 48) {
                    const int n = std::min(48, c.out8 - o0);
                    std::fill_n(acc, n, 0.f);
                    for (int t = 0; t < c.k * c.k; ++t) {
                        const int yy = y * stride + (t / c.k - (c.k == 3)) * dilation;
                        const int xx = x * stride + (t % c.k - (c.k == 3)) * dilation;
                        if (unsigned(yy) >= unsigned(h) || unsigned(xx) >= unsigned(w)) continue;
                        accumulate(acc, rounded.data() + (size_t(yy) * w + xx) * c.in,
                                   c.w.data() + size_t(t) * c.in * c.out8, c.in, c.out8, o0, n);
                    }
                    for (int i = 0; i < n; ++i) out[o0 + i] = bf16(c.bias.empty() ? acc[i] : acc[i] + c.bias[o0 + i]);
                }
            }
        }
    });
}

// GroupNorm of eight groups as y = x * scale + shift for each channel. Sums along each row in float32 (x, then the
// group's channels), the rows added in double.
void groupNorm(const Values& x, int h, int w, const Norm& norm, Values& factors, ThreadPool& pool) {
    const int channels = int(norm.scale.size()), per = channels / 8;
    Values partial(size_t(h) * 16);
    rows(pool, h, [&](int r0, int r1) {
        for (int y = r0; y < r1; ++y)
            for (int g = 0; g < 8; ++g) {
                float s = 0, q = 0;
                const float* p = x.data() + size_t(y) * w * channels + g * per;
                for (int i = 0; i < w; ++i, p += channels)
                    for (int c = 0; c < per; ++c) {
                        s += p[c];
                        q = std::fma(p[c], p[c], q);
                    }
                partial[size_t(y) * 16 + 2 * g] = s;
                partial[size_t(y) * 16 + 2 * g + 1] = q;
            }
    });
    groupFactors(partial.data(), h, w, norm, factors);
}

// z = x * scale + shift (+ skip), then SiLU.
void activate(const Values& x, const Values& factors, const Values* skip, Values& dst, int h, int w, int channels, ThreadPool& pool) {
    dst.resize(x.size());
    rows(pool, h, [&](int r0, int r1) {
        for (size_t i = size_t(r0) * w; i < size_t(r1) * w; ++i)
            for (int c = 0; c < channels; ++c) {
                const size_t k = i * channels + c;
                float z = std::fma(x[k], factors[2 * c], factors[2 * c + 1]);
                if (skip) z = (*skip)[k] + z;
                dst[k] = silu(z);
            }
    });
}

// dst = base + the low image (h / 2 x w / 2, bfloat16 values) at twice its size, bilinear with half-pixel centres.
void upsampleAdd(const Values& base, const Values& low, Values& dst, int h, int w, int channels, ThreadPool& pool) {
    const int lh = h / 2, lw = w / 2;
    dst.resize(base.size());
    rows(pool, h, [&](int r0, int r1) {
        for (int y = r0; y < r1; ++y) {
            const Tap ty = upTap(y, lh);
            for (int x = 0; x < w; ++x) {
                const Tap tx = upTap(x, lw);
                const float* a = low.data() + (size_t(ty.first) * lw + tx.first) * channels;
                const float* b = low.data() + (size_t(ty.first) * lw + tx.second) * channels;
                const float* c = low.data() + (size_t(ty.second) * lw + tx.first) * channels;
                const float* d = low.data() + (size_t(ty.second) * lw + tx.second) * channels;
                const size_t o = (size_t(y) * w + x) * channels;
                for (int k = 0; k < channels; ++k) {
                    const float top = std::fma(tx.wa, a[k], tx.wb * b[k]), bottom = std::fma(tx.wa, c[k], tx.wb * d[k]);
                    dst[o + k] = base[o + k] + bf16(std::fma(ty.wa, top, ty.wb * bottom));
                }
            }
        }
    });
}

class Cpu final : public Network {
    const Model& model;
    const std::string backend = "CPU";
    Values rounded, t1, t2, t3, factors;

    void normalise(Values& x, const Norm& n, const Values* skip, Values& dst, int h, int w, ThreadPool& pool) {
        groupNorm(x, h, w, n, factors, pool);
        activate(x, factors, skip, dst, h, w, int(n.scale.size()), pool);
    }
    // x becomes the blocks' output.
    void blocks(Values& x, const std::vector<Block>& list, int h, int w, ThreadPool& pool, Cancel cancel) {
        for (const auto& b : list) {
            convolve(x, h, w, b.first, b.dilation, t1, rounded, pool, cancel);
            normalise(t1, b.firstNorm, nullptr, t2, h, w, pool);
            convolve(t2, h, w, b.second, 1, t1, rounded, pool, cancel);
            normalise(t1, b.secondNorm, &x, t3, h, w, pool);
            x.swap(t3);
        }
    }

public:
    explicit Cpu(const Model& m) : model(m) {}
    const std::string& label() const override { return backend; }
    void forward(const Values& input, int h, int w, Maps& out, ThreadPool& pool, Cancel cancel) override {
        Values a, b, c, up;
        convolve(input, h, w, model.stem, 1, t1, rounded, pool, cancel);
        normalise(t1, model.stemNorm, nullptr, a, h, w, pool);
        blocks(a, model.e1, h, w, pool, cancel);
        convolve(a, h, w, model.down1, 1, t1, rounded, pool, cancel);
        normalise(t1, model.down1Norm, nullptr, b, h / 2, w / 2, pool);
        blocks(b, model.e2, h / 2, w / 2, pool, cancel);
        convolve(b, h / 2, w / 2, model.down2, 1, t1, rounded, pool, cancel);
        normalise(t1, model.down2Norm, nullptr, c, h / 4, w / 4, pool);
        blocks(c, model.e3, h / 4, w / 4, pool, cancel);
        convolve(c, h / 4, w / 4, model.up2, 1, up, rounded, pool, cancel);
        upsampleAdd(b, up, t3, h / 2, w / 2, 96, pool);
        b.swap(t3);
        blocks(b, model.f2, h / 2, w / 2, pool, cancel);
        convolve(b, h / 2, w / 2, model.up1, 1, up, rounded, pool, cancel);
        upsampleAdd(a, up, t3, h, w, 48, pool);
        a.swap(t3);
        blocks(a, model.f1, h, w, pool, cancel);
        Values heat, feat;
        convolve(a, h, w, model.maps, 1, heat, rounded, pool, cancel);
        convolve(a, h, w, model.feat, 1, feat, rounded, pool, cancel);
        finish(heat, feat, a, b, h, w, out, pool);
    }
};

// The eight orientations: transpose, then flip rows, then flip columns.
constexpr bool orientations[views][3] = {{false, false, false}, {true, true, true}, {false, true, true}, {true, false, false},
                                         {false, true, false}, {false, false, true}, {true, true, false}, {true, false, true}};
struct View {
    bool t, fy, fx;
    int h, w;  // of the padded image
    int oh() const { return t ? w : h; }
    int ow() const { return t ? h : w; }
    // The oriented image's (i, j) of the padded image's (y, x).
    std::array<int, 2> to(int y, int x) const {
        int i = t ? x : y, j = t ? y : x;
        if (fy) i = oh() - 1 - i;
        if (fx) j = ow() - 1 - j;
        return {i, j};
    }
};

// The masks (window x window probabilities) and qualities of the centres, averaged over the orientations.
void instances(const Model& model, const std::vector<Maps>& maps, const std::vector<View>& view,
               const std::vector<std::array<int, 2>>& centre, Values& masks, Values& quality, ThreadPool& pool, Cancel cancel) {
    constexpr int area = window * window;
    const int count = int(centre.size()), n = int(view.size());
    masks.assign(size_t(count) * area, 0.f);
    quality.assign(count, 0.f);
    const float root18 = float(std::sqrt(18.)), root8 = float(std::sqrt(8.));
    pool.run(count, [&](int k) {
        checkCancel(cancel);
        float* total = masks.data() + size_t(k) * area;
        Values local(area);
        for (int v = 0; v < n; ++v) {
            const auto& o = view[v];
            const auto& m = maps[v];
            const int oh = o.oh(), ow = o.ow(), bh = oh / 2, bw = ow / 2;
            const auto q = o.to(centre[k][0], centre[k][1]);
            float in[144], hidden[128], p[234];
            const uint16_t* a = m.a.data() + (size_t(q[0]) * ow + q[1]) * 48;
            const uint16_t* b = m.b.data() + (size_t(std::min(q[0] / 2, bh - 1)) * bw + std::min(q[1] / 2, bw - 1)) * 96;
            for (int c = 0; c < 48; ++c) in[c] = fromHalf(a[c]);
            for (int c = 0; c < 96; ++c) in[48 + c] = fromHalf(b[c]);
            std::copy_n(model.control0Bias.data(), 128, hidden);
            for (int c = 0; c < 144; ++c)
                for (int j = 0; j < 128; ++j) hidden[j] = std::fma(in[c], model.control0[size_t(c) * 128 + j], hidden[j]);
            for (float& z : hidden) z = silu(z);
            std::copy_n(model.control1Bias.data(), 234, p);
            for (int c = 0; c < 128; ++c)
                for (int j = 0; j < 234; ++j) p[j] = std::fma(hidden[c], model.control1[size_t(c) * 234 + j], p[j]);
            quality[k] += sigmoid(p[0]) / float(n);
            // The centre's own filter: 18 -> 8 -> 8 -> 1, the weights divided by the root of the inputs.
            float w1[18 * 8], w2[8 * 8], w3[8];
            const float* par = p + 1;
            for (int i = 0; i < 144; ++i) w1[i] = par[i] / root18;
            const float* b1 = par + 144;
            for (int i = 0; i < 64; ++i) w2[i] = par[152 + i] / root8;
            const float* b2 = par + 216;
            for (int i = 0; i < 8; ++i) w3[i] = par[224 + i] / root8;
            const float b3 = par[232];
            for (int i = 0; i < window; ++i) {
                const int oy = i - (window / 2 - 1), yy = q[0] + oy;
                for (int j = 0; j < window; ++j) {
                    const int ox = j - (window / 2 - 1), xx = q[1] + ox;
                    if (unsigned(yy) >= unsigned(oh) || unsigned(xx) >= unsigned(ow)) {
                        local[i * window + j] = 0;
                        continue;
                    }
                    const uint16_t* f = m.feat.data() + (size_t(yy) * ow + xx) * 16;
                    float x[18], h1[8], h2[8];
                    for (int c = 0; c < 16; ++c) x[c] = fromHalf(f[c]);
                    x[16] = float(oy) / float(referenceDiameter), x[17] = float(ox) / float(referenceDiameter);
                    for (int c = 0; c < 8; ++c) h1[c] = b1[c];
                    for (int s = 0; s < 18; ++s)
                        for (int c = 0; c < 8; ++c) h1[c] = std::fma(x[s], w1[s * 8 + c], h1[c]);
                    for (int c = 0; c < 8; ++c) h1[c] = silu(h1[c]), h2[c] = b2[c];
                    for (int s = 0; s < 8; ++s)
                        for (int c = 0; c < 8; ++c) h2[c] = std::fma(h1[s], w2[s * 8 + c], h2[c]);
                    float z = b3;
                    for (int s = 0; s < 8; ++s) z = std::fma(silu(h2[s]), w3[s], z);
                    local[i * window + j] = sigmoid(z);
                }
            }
            // Back to the image's orientation. The window is -19 .. 20, so a flipped axis has no partner for its last.
            for (int i = 0; i < window; ++i)
                for (int j = 0; j < window; ++j) {
                    const int i1 = o.t ? j : i, j1 = o.t ? i : j;
                    if ((o.fy && i1 == window - 1) || (o.fx && j1 == window - 1)) continue;
                    total[i * window + j] += local[(o.fy ? window - 2 - i1 : i1) * window + (o.fx ? window - 2 - j1 : j1)] / float(n);
                }
        }
    });
}

// The mask of one centre on the H x W image: its probabilities read at the image's pixel centres, 0.5 and above kept.
void native(const float* mask, const std::array<int, 2>& centre, int gh, int gw, int H, int W, std::vector<int>& pixels, Values& prob) {
    const float fy = float(H) / float(gh), fx = float(W) / float(gw);
    const float cy = (float(centre[0]) + .5f) * fy - .5f, cx = (float(centre[1]) + .5f) * fx - .5f;
    const int reach = int(std::ceil(double(window / 2) * double(std::max(fy, fx)))) + 1;
    const int by = int(std::nearbyint(cy)), bx = int(std::nearbyint(cx));
    // The reference reads the window through normalised coordinates; the same steps in float32.
    const auto position = [](int pixel, float f, int at) {
        const float g = (float(pixel) + .5f) / f - .5f - float(at) + float(window / 2) - 1.f;
        const float u = (g + .5f) * 2.f / float(window) - 1.f;
        return ((u + 1.f) * float(window) - 1.f) / 2.f;
    };
    const auto value = [&](int i, int j) { return unsigned(i) < unsigned(window) && unsigned(j) < unsigned(window) ? mask[i * window + j] : 0.f; };
    std::vector<float> xs(2 * reach + 1);
    for (int b = -reach; b <= reach; ++b) xs[b + reach] = position(bx + b, fx, centre[1]);
    for (int a = -reach; a <= reach; ++a) {
        const int yy = by + a;
        if (unsigned(yy) >= unsigned(H)) continue;
        const float iy = position(yy, fy, centre[0]);
        const float y0 = std::floor(iy);
        for (int b = -reach; b <= reach; ++b) {
            const int xx = bx + b;
            if (unsigned(xx) >= unsigned(W)) continue;
            const float ix = xs[b + reach], x0 = std::floor(ix);
            const int i = int(y0), j = int(x0);
            const float nw = (x0 + 1.f - ix) * (y0 + 1.f - iy), ne = (ix - x0) * (y0 + 1.f - iy);
            const float sw = (x0 + 1.f - ix) * (iy - y0), se = (ix - x0) * (iy - y0);
            float m = value(i, j) * nw;
            m += value(i, j + 1) * ne;
            m += value(i + 1, j) * sw;
            m += value(i + 1, j + 1) * se;
            if (m >= maskCut) pixels.push_back(yy * W + xx), prob.push_back(m);
        }
    }
}

}  // namespace

Tap upTap(int o, int n) {
    const int i = o / 2;
    if (o % 2) return {i, std::min(i + 1, n - 1), .75f, .25f};
    if (!i) return {0, std::min(1, n - 1), 1.f, 0.f};
    return {i - 1, i, .25f, .75f};
}

void groupFactors(const float* partial, int h, int w, const Norm& norm, Values& factors) {
    const int channels = int(norm.scale.size()), per = channels / 8;
    factors.resize(size_t(channels) * 2);
    const double count = double(h) * w * per;
    for (int g = 0; g < 8; ++g) {
        double s = 0, q = 0;
        for (int y = 0; y < h; ++y) s += double(partial[size_t(y) * 16 + 2 * g]), q += double(partial[size_t(y) * 16 + 2 * g + 1]);
        const double mean = s / count, var = std::max(q / count - mean * mean, 0.);
        const double inv = 1. / std::sqrt(var + 1.e-5);
        for (int c = g * per; c < (g + 1) * per; ++c) {
            factors[2 * c] = float(double(norm.scale[c]) * inv);
            factors[2 * c + 1] = float(double(norm.bias[c]) - mean * double(norm.scale[c]) * inv);
            if (!core::finiteBits(factors[2 * c]) || !core::finiteBits(factors[2 * c + 1]))
                throw std::runtime_error("nonfinite normalisation");
        }
    }
}

void finish(const Values& heat, const Values& feat, const Values& a, const Values& b, int h, int w, Maps& out, ThreadPool& pool) {
    const size_t n = size_t(h) * w;
    out.heat.resize(n);
    out.feat.resize(n * 16);
    out.a.resize(n * 48);
    out.b.resize(n / 4 * 96);
    std::atomic<bool> bad{false};
    rows(pool, h, [&](int r0, int r1) {
        bool finite = true;
        for (size_t i = size_t(r0) * w; i < size_t(r1) * w; ++i) {
            out.heat[i] = heat[i * 8];
            finite = finite && core::finiteBits(out.heat[i]);
            for (int c = 0; c < 16; ++c) out.feat[i * 16 + c] = toHalf(feat[i * 16 + c]);
            for (int c = 0; c < 48; ++c) {
                finite = finite && core::finiteBits(a[i * 48 + c]);
                out.a[i * 48 + c] = toHalf(a[i * 48 + c]);
            }
        }
        if (!finite) bad = true;
    });
    for (size_t i = 0; i < out.b.size(); ++i) out.b[i] = toHalf(b[i]);
    if (bad) throw std::runtime_error("nonfinite activation");
}

std::unique_ptr<Network> cpu(const Model& model) { return std::make_unique<Cpu>(model); }

std::array<int, 2> workingGrid(int H, int W, double scale) {
    return {std::max(24, int(std::nearbyint(double(H) * scale))), std::max(24, int(std::nearbyint(double(W) * scale)))};
}

void pass(Network& net, const Model& model, const Values& maps, int h, int w, int H, int W, int nviews, float cut,
          Pass& out, ThreadPool& pool, Cancel cancel) {
    const int ph = (h + 3) / 4 * 4 + 2 * pad, pw = (w + 3) / 4 * 4 + 2 * pad;
    const size_t n = size_t(h) * w;
    std::vector<View> view;
    std::vector<Maps> kept(nviews);
    Values prob(size_t(ph) * pw, 0.f), input;
    for (int v = 0; v < nviews; ++v) {
        checkCancel(cancel);
        const View o{orientations[v][0], orientations[v][1], orientations[v][2], ph, pw};
        view.push_back(o);
        const int oh = o.oh(), ow = o.ow();
        input.resize(size_t(oh) * ow * channels);
        int source[channels];
        for (int c = 0; c < channels; ++c) source[c] = c;
        if (o.t) std::swap(source[14], source[15]);
        if (o.fy != o.fx) std::swap(source[16], source[17]);
        rows(pool, ph, [&](int r0, int r1) {
            for (int y = r0; y < r1; ++y) {
                const int sy = std::clamp(y - pad, 0, h - 1);
                for (int x = 0; x < pw; ++x) {
                    const int sx = std::clamp(x - pad, 0, w - 1);
                    const auto q = o.to(y, x);
                    float* dst = input.data() + (size_t(q[0]) * ow + q[1]) * channels;
                    for (int c = 0; c < channels; ++c) dst[c] = maps[size_t(source[c]) * n + size_t(sy) * w + sx];
                }
            }
        });
        net.forward(input, oh, ow, kept[v], pool, cancel);
        const auto& heat = kept[v].heat;
        rows(pool, ph, [&](int r0, int r1) {
            for (int y = r0; y < r1; ++y)
                for (int x = 0; x < pw; ++x) {
                    const auto q = o.to(y, x);
                    prob[size_t(y) * pw + x] += sigmoid(heat[size_t(q[0]) * ow + q[1]]);
                }
        });
    }
    out = Pass{};
    out.core.resize(n);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) out.core[size_t(y) * w + x] = prob[size_t(y + pad) * pw + x + pad] / float(nviews);
    constexpr int r = peakSize / 2;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const float s = out.core[size_t(y) * w + x];
            if (!(s >= cut)) continue;
            bool top = true;
            for (int j = std::max(0, y - r); top && j <= std::min(h - 1, y + r); ++j)
                for (int k = std::max(0, x - r); k <= std::min(w - 1, x + r); ++k)
                    if (out.core[size_t(j) * w + k] > s) top = false;
            if (!top) continue;
            out.centre.push_back({y, x});
            out.heat.push_back(s);
        }
    const int count = int(out.centre.size());
    std::vector<std::array<int, 2>> padded(count);
    for (int k = 0; k < count; ++k) padded[k] = {out.centre[k][0] + pad, out.centre[k][1] + pad};
    Values masks;
    instances(model, kept, view, padded, masks, out.quality, pool, cancel);
    std::vector<Maps>{}.swap(kept);
    out.soft.resize(count);
    out.pixels.resize(count);
    out.prob.resize(count);
    pool.run(count, [&](int k) {
        const float* m = masks.data() + size_t(k) * window * window;
        int area = 0;
        for (int i = 0; i < window * window; ++i) area += m[i] > maskCut;
        out.soft[k] = area;
        native(m, out.centre[k], h, w, H, W, out.pixels[k], out.prob[k]);
    });
}

std::vector<int> suppress(const Pass& p, const Values& score, const std::vector<int>& candidates, int H, int W) {
    std::vector<int> order;
    for (int k : candidates)
        if (int(p.pixels[k].size()) >= minPixels && p.soft[k] >= minArea) order.push_back(k);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[a] > score[b]; });
    // The masks that hold each pixel, among those kept so far.
    std::vector<int> owner(size_t(H) * W, -1), next;  // a chain of (mask, next) through `next`
    std::vector<int> chainMask, kept;
    std::map<int, int> shared;
    for (int k : order) {
        shared.clear();
        for (int pixel : p.pixels[k])
            for (int at = owner[pixel]; at >= 0; at = next[at]) ++shared[chainMask[at]];
        bool duplicate = false;
        const double mine = double(p.pixels[k].size());
        for (const auto& [other, both] : shared) {
            const double theirs = double(p.pixels[other].size()), v = both;
            if (v > overlapCut * (mine + theirs - v) || v > containCut * std::min(mine, theirs)) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) continue;
        for (int pixel : p.pixels[k]) {
            chainMask.push_back(k);
            next.push_back(owner[pixel]);
            owner[pixel] = int(chainMask.size()) - 1;
        }
        kept.push_back(k);
    }
    return kept;
}

double magnification(const std::vector<double>& scales, const std::vector<double>& sums) {
    double top = 0;
    for (double s : sums) top = std::max(top, s);
    if (!(top > 0)) return 0;
    double weight = 0, total = 0;
    for (size_t i = 0; i < scales.size(); ++i) {
        const double w = std::max(0., sums[i] - share * top);
        weight += w, total += w * std::log(scales[i]);
    }
    return std::exp(total / weight);
}

}  // namespace neo2p::cnn::max11
