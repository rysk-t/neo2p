// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "cnn/network.h"
#include "cnn/math.h"
#include "detect.h"
#include "finite_bits.h"
#include "motion_correct.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace neo2p::cnn {
namespace {
constexpr int passes = views * members;
constexpr int halo = reach + radius;  // enough for the keys at the edge of a 25x25 outline

struct Tile {
    int y0, y1, x0, x1;  // non-overlapping core
    int top, left, h, w;
    Tile(int y, int endY, int x, int endX, const Image& im) :
        y0(y), y1(endY), x0(x), x1(endX),
        top(std::max(0, y - halo)), left(std::max(0, x - halo)),
        h(std::min(im.h, endY + halo) - top), w(std::min(im.w, endX + halo) - left) {}
    int index(int y, int x) const { return (y - top) * w + x - left; }
};

std::uint8_t toByte(float v) {
    if (!core::finiteBits(v)) throw std::runtime_error("neoSoma CNN 1.0 Light: nonfinite mask probability");
    return std::uint8_t(std::nearbyint(std::clamp(v * 255.f, 0.f, 255.f)));
}

bool stronger(const Proposal& a, const Proposal& b) {
    if (a.center != b.center) return a.center > b.center;
    if (a.y != b.y) return a.y < b.y;
    return a.x < b.x;
}

// A pixel must tie the maximum of its 7x7 neighbourhood, including the part in
// adjacent tiles. Only centres from the core can create a proposal.
bool localMaximum(const std::vector<float>& maps, int y, int x, int h, int w, float value) {
    for (int a = std::max(0, y - 3); a <= std::min(h - 1, y + 3); ++a)
        for (int b = std::max(0, x - 3); b <= std::min(w - 1, x + 3); ++b)
            if (maps[2 * (a * w + b)] > value) return false;
    return true;
}

void collect(const Tile& t, const Image& im, const DetectOptions& options,
             const std::vector<float>& maps, Prediction& out, std::vector<Proposal>& peaks) {
    for (int y = t.y0; y < t.y1; ++y) {
        for (int x = t.x0; x < t.x1; ++x) {
            const auto p = size_t(y) * im.w + x;
            const int k = 2 * t.index(y, x);
            const float v = maps[k];
            if (!core::finiteBits(v)) throw std::runtime_error("neoSoma CNN 1.0 Light: nonfinite centre probability");
            out.heat[p] = v;
            if (v < .01f || im.missing[p] || !inDetectArea(options, y, x, im.h, im.w) ||
                !localMaximum(maps, y - t.top, x - t.left, t.h, t.w, v))
                continue;
            peaks.push_back({y, x, v, toByte(maps[k + 1]), {}});
        }
    }
}

template<int In, int Out>
void affine(const float* src, const Dense<In, Out>& layer, float* dst, int n, bool activate) {
    multiply<In, Out>(src, &layer.w[0][0], dst, n);
    for (int i = 0; i < n; ++i) {
        for (int c = 0; c < Out; ++c) {
            const float v = dst[i * Out + c] + layer.b[c];
            dst[i * Out + c] = activate ? v * sigmoid(v) : v;
        }
    }
}

using Buffer = std::vector<float>;
using Latents = std::array<Buffer, passes>;

void outlines(const Tile& t, const Latents& features, std::vector<Proposal>& peaks,
              ThreadPool& pool, Cancel cancel) {
    constexpr int batch = 32;
    pool.run((int(peaks.size()) + batch - 1) / batch, [&](int step) {
        if (stopped(cancel)) return;
        const int start = step * batch, n = std::min(batch, int(peaks.size()) - start);
        Buffer center(n * width), hidden(n * 128), prior(n * pixels), average(n * pixels);
        for (int g = 0; g < views; ++g) {
            int index[pixels];
            for (int k = 0; k < pixels; ++k) index[k] = viewIndex(k, side, g);
            for (int m = 0; m < members; ++m) {
                if (stopped(cancel)) return;
                const auto& net = model().net[m];
                const auto* z = features[g * members + m].data();
                for (int i = 0; i < n; ++i) {
                    const auto& p = peaks[start + i];
                    std::copy_n(z + t.index(p.y, p.x) * width, width, center.data() + i * width);
                }
                affine(center.data(), net.hidden, hidden.data(), n, true);
                affine(hidden.data(), net.outline, prior.data(), n, false);
                for (int i = 0; i < n; ++i) {
                    const auto& p = peaks[start + i];
                    const int cy = p.y - t.top, cx = p.x - t.left;
                    float query[keys], factor[width]{};
                    std::copy_n(net.query.b, keys, query);
                    for (int c = 0; c < width; ++c)
                        for (int j = 0; j < keys; ++j)
                            query[j] += center[i * width + c] * net.query.w[c][j];
                    // q dot (K z) = (K^T q) dot z. Move the projection outside the pixel loop.
                    for (int c = 0; c < width; ++c) {
                        for (int j = 0; j < keys; ++j) factor[c] += query[j] * net.key[c][j];
                        factor[c] /= std::sqrt(float(keys));
                    }
                    for (int k = 0; k < pixels; ++k) {
                        const int y = cy - radius + k / side, x = cx - radius + k % side;
                        float v = 0;
                        if (unsigned(y) < unsigned(t.h) && unsigned(x) < unsigned(t.w)) {
                            const auto* local = z + (y * t.w + x) * width;
                            for (int c = 0; c < width; ++c) v += local[c] * factor[c];
                        }
                        average[i * pixels + k] += sigmoid(v + prior[i * pixels + index[k]]);
                    }
                }
            }
        }
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < pixels; ++k)
                peaks[start + i].mask[k] = toByte(average[i * pixels + k] / passes);
    });
}

bool forwardTile(const Tile& t, const Image& im, const DetectOptions& options, Backend& backend,
                 Prediction& out, ThreadPool& pool, Cancel cancel, std::string& err) {
    const int n = t.w * t.h;
    Buffer input(n * inputs), maps(n * 2);
    for (int y = 0; y < t.h; ++y) {
        const auto first = (size_t(y + t.top) * im.w + t.left) * inputs;
        std::copy_n(im.input.data() + first, t.w * inputs, input.data() + y * t.w * inputs);
    }
    Latents latent;
    for (int pass = 0; pass < passes; ++pass) {
        if (stopped(cancel)) return err = "Canceled", false;
        const auto& member = model().net[pass % members];
        auto& z = latent[pass];
        z.resize(n * width);
        if (!backend.forward(input.data(), t.h, t.w, member, pass / members, z.data(), pool, cancel, err))
            return false;
        pool.run(t.h, [&](int y) {
            for (int i = y * t.w; i < (y + 1) * t.w; ++i) {
                float a = member.maps.b[0], b = member.maps.b[1];
                for (int c = 0; c < width; ++c) {
                    a += member.maps.w[c][0] * z[i * width + c];
                    b += member.maps.w[c][1] * z[i * width + c];
                }
                maps[i * 2] += sigmoid(a);
                maps[i * 2 + 1] += sigmoid(b);
            }
        });
    }
    for (auto& value : maps) value /= passes;
    std::vector<Proposal> peaks;
    collect(t, im, options, maps, out, peaks);
    // Keep the original batch order for outline inference.
    std::sort(peaks.begin(), peaks.end(), stronger);
    outlines(t, latent, peaks, pool, cancel);
    if (stopped(cancel)) return err = "Canceled", false;
    out.peaks.insert(out.peaks.end(), peaks.begin(), peaks.end());
    return true;
}

}  // namespace

std::uint64_t predictBytes(int h, int w, int tileSize) {
    const auto extent = [&](int n) { return std::uint64_t(std::min(n, tileSize + 2 * halo)); };
    // Input, two maps and the latent images of every pass, and three latent images of work in the CPU backend.
    const std::uint64_t perPixel = 4 * (inputs + 2 + std::uint64_t(passes + 3) * width);
    return 4 * std::uint64_t(h) * std::uint64_t(w) + extent(h) * extent(w) * perPixel;
}

bool predict(const Image& im, const DetectOptions& options, Backend& backend, Prediction& result,
             ThreadPool& pool, Cancel cancel, std::string& err, int tileSize) {
    if (stopped(cancel)) return err = "Canceled", false;
    if (tileSize < 1 || tileSize > 512 || im.h < 1 || im.w < 1 ||
        im.input.size() != size_t(im.h) * im.w * inputs || im.missing.size() != size_t(im.h) * im.w)
        return err = "neoSoma CNN 1.0 Light: invalid input", false;
    Prediction out;
    out.heat.resize(size_t(im.h) * im.w);
    if (std::none_of(im.input.begin(), im.input.end(), [](float x) { return x != 0.f; })) {
        result = std::move(out);
        return true;
    }
    // Bound the memory occupied by 24 latent images independently of the field size.
    const int ny = 1 + (im.h - 1) / tileSize, nx = 1 + (im.w - 1) / tileSize;
    try {
        for (int j = 0; j < ny; ++j) {
            for (int k = 0; k < nx; ++k) {
                const Tile tile(int(int64_t(j) * im.h / ny), int(int64_t(j + 1) * im.h / ny),
                                int(int64_t(k) * im.w / nx), int(int64_t(k + 1) * im.w / nx), im);
                if (!forwardTile(tile, im, options, backend, out, pool, cancel, err)) return false;
            }
        }
    } catch (const std::exception& e) {
        return err = e.what(), false;
    }
    if (stopped(cancel)) return err = "Canceled", false;
    // The count rules use percentiles over the whole field. Keep every peak
    // until ranking, even when maxRois is small, and restore the global tie order.
    if (ny > 1 || nx > 1) std::sort(out.peaks.begin(), out.peaks.end(), stronger);
    result = std::move(out);
    return true;
}
}  // namespace neo2p::cnn
