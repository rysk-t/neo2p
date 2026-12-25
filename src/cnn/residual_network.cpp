// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "cnn/residual_model.h"
#include "cnn/max11.h"
#include "cnn/residual_features.h"
#include "cnn/residual_decode.h"
#include "cnn/residual_math.h"
#include "cnn/residual_match.h"
#include "cnn/residual_scalar.h"
#include "cnn/scale.h"
#include "finite_bits.h"
#include "s2p_shared.h"

#include <algorithm>
#include <atomic>
#include <limits>

namespace neo2p::cnn::residual {
namespace {

constexpr int margin = patch / 2;
constexpr int latent = 24;
constexpr int tileSize = 256;  // non-overlapping core on the stride-two grid

// Apply transpose, horizontal reflection, vertical reflection in this order.
// A rectangular tile is equivalent to the corresponding part of the padded
// square since every sample retains its full receptive field.
int location(int y, int x, int h, int w, int v) {
    if (v & 4) {
        std::swap(y, x);
        std::swap(h, w);
    }
    if (v & 1) x = w - 1 - x;
    if (v & 2) y = h - 1 - y;
    return y * w + x;
}

template<int In, int Out, int K = 3>
void convolve(const Values& src, Values& dst, int h, int w, const Layer& kernel,
              int d, const Values* skip, ThreadPool* pool, Cancel cancel) {
    constexpr int step = K == 4 ? 2 : 1;
    constexpr int depth = K * K * In;
    constexpr int chunk = 64;
    const int n = h * w, blocks = (n + chunk - 1) / chunk;
    dst.resize(size_t(n) * Out);
    std::atomic<int> next{0};
    auto worker = [&](int) {
        Values scratch(K == 1 ? 0 : chunk * depth);
        while (!pool || !pool->failed()) {
            checkCancel(cancel);
            const int block = next.fetch_add(1, std::memory_order_relaxed);
            if (block >= blocks) break;
            const int start = block * chunk, count = std::min(n - start, chunk);
            const float* a = src.data() + size_t(start) * In;
            if constexpr (K != 1) {
                for (int i = 0; i < count; ++i) {
                    const int y = ((start + i) / w) * step, x = ((start + i) % w) * step;
                    for (int k = 0; k < K * K; ++k) {
                        const int yy = y + (k / K - 1) * d, xx = x + (k % K - 1) * d;
                        static_assert(In % 32 == 0);
                        for (int group = 0; group < In; group += 32) {
                            auto* p = scratch.data() + i * depth + group * K * K + k * 32;
                            if (unsigned(yy) < unsigned(h * step) && unsigned(xx) < unsigned(w * step))
                                std::copy_n(src.data() + (yy * w * step + xx) * In + group, 32, p);
                            else std::fill_n(p, 32, 0.f);
                        }
                    }
                }
                a = scratch.data();
            }
            auto* dest = dst.data() + size_t(start) * Out;
            matmul<depth, Out>(a, kernel.weights.data(), dest, count);
            for (int i = 0; i < count; ++i) {
                for (int c = 0; c < Out; ++c) {
                    auto& value = dest[i * Out + c];
                    if (kernel.scale.empty()) {
                        value = bf16(bf16(value) + kernel.bias[c]);
                    } else {
                        const float centered = (bf16(value) - kernel.mean[c]) * kernel.scale[c];
                        float z = bf16(std::fma(centered, kernel.invStd[c], kernel.bias[c]));
                        if (skip) z = bf16(z + (*skip)[(start + i) * Out + c]);
                        if (!core::finiteBits(z)) throw std::runtime_error("nonfinite normalized activation");
                        value = bf16(z / (1.f + std::exp(-z)));
                    }
                }
            }
        }
    };
    if (pool) pool->run(std::min(pool->size(), blocks), worker);
    else worker(0);
}

class Cpu final : public Encoder {
    const Model& model;
    const std::string backend = "CPU";
    Values a, b;
public:
    explicit Cpu(const Model& m) : model(m) {}
    const std::string& label() const override { return backend; }
    void encode(const Values& image, int h, int w, Values& encoded, ThreadPool& pool, Cancel cancel) override {
        convolve<32, 64, 4>(image, encoded, h, w, model.stem, 1, nullptr, &pool, cancel);
        for (int i = 0; i < 8; ++i) {
            convolve<64, 64>(encoded, a, h, w, model.blocks[2 * i], dilation[i], nullptr, &pool, cancel);
            convolve<64, 64>(a, b, h, w, model.blocks[2 * i + 1], 1, &encoded, &pool, cancel);
            encoded.swap(b);
        }
    }
};

// Keep only the 24 compressed bfloat16 channels at each grid point, including
// the seven-point context needed by the mask head at the outermost centres.
struct Dense {
    int rows, cols;
    Values prob;
    std::vector<uint16_t> compressed;
    Dense(int h, int w) : rows((h + 1) / 2), cols((w + 1) / 2), prob(size_t(rows) * cols * directions),
        compressed(size_t(rows + 2 * margin) * (cols + 2 * margin) * latent * directions) {}

    size_t offset(int v, int y, int x) const {
        return ((size_t(v) * (rows + 2 * margin) + (y + margin)) * (cols + 2 * margin) + (x + margin)) * latent;
    }
};

void encodeTile(Encoder& encoder, const Model& model, const Values& smoothed, int h, int w,
                int top, int left, Dense& dense, ThreadPool& pool, Cancel cancel) {
    constexpr int halo = pad / stride;
    const int ny = std::min(tileSize, dense.rows - top), nx = std::min(tileSize, dense.cols - left);
    const int height = ny + 2 * halo, width = nx + 2 * halo;
    const int mh = height - 2 * (halo - margin), mw = width - 2 * (halo - margin);
    Values image(size_t(2 * height) * (2 * width) * channels), encoded, crop(size_t(mh) * mw * 64);
    Values maps, logits, compressed;
    for (int v = 0; v < directions; ++v) {
        checkCancel(cancel);
        pool.run(2 * height, [&](int y) {
            const int yy = std::clamp(2 * top - pad + y, 0, h - 1);
            for (int x = 0; x < 2 * width; ++x) {
                const int xx = std::clamp(2 * left - pad + x, 0, w - 1);
                auto* dst = image.data() + location(y, x, 2 * height, 2 * width, v) * channels;
                for (int c = 0; c < channels; ++c)
                    dst[c] = bf16(smoothed[(size_t(c) * h + yy) * w + xx]);
            }
        });
        encoder.encode(image, (v & 4) ? width : height, (v & 4) ? height : width, encoded, pool, cancel);
        for (int y = 0; y < mh; ++y) {
            for (int x = 0; x < mw; ++x) {
                const int a = location(y + halo - margin, x + halo - margin, height, width, v);
                const int b = location(y, x, mh, mw, v);
                std::copy_n(encoded.data() + a * 64, 64, crop.data() + b * 64);
            }
        }
        const int rows = (v & 4) ? mw : mh, cols = (v & 4) ? mh : mw;
        convolve<64, 48>(crop, maps, rows, cols, model.maps, 1, nullptr, &pool, cancel);
        convolve<48, 5, 1>(maps, logits, rows, cols, model.heat, 1, nullptr, &pool, cancel);
        convolve<64, latent, 1>(crop, compressed, rows, cols, model.compress, 1, nullptr, &pool, cancel);
        for (int y = -margin; y < ny + margin; ++y) {
            for (int x = -margin; x < nx + margin; ++x) {
                const int i = location(y + margin, x + margin, mh, mw, v);
                const size_t pos = dense.offset(v, top + y, left + x);
                for (int c = 0; c < latent; ++c) {
                    const float a = compressed[i * latent + c];
                    if (!core::finiteBits(a)) throw std::runtime_error("nonfinite encoded feature");
                    uint32_t bits;
                    std::memcpy(&bits, &a, sizeof(bits));
                    dense.compressed[pos + c] = uint16_t(bits >> 16);
                }
                if (unsigned(y) < unsigned(ny) && unsigned(x) < unsigned(nx)) {
                    const float z = logits[5 * i];
                    if (!core::finiteBits(z)) throw std::runtime_error("nonfinite centre logit");
                    dense.prob[(size_t(v) * dense.rows + top + y) * dense.cols + left + x] = probability(z);
                }
            }
        }
    }
}

void encode(const Model& model, const Values& smoothed, int h, int w, CnnDevice device, Dense& dense,
            CnnRun& run, ThreadPool& pool, Cancel cancel) {
    auto forward = [&](Encoder& encoder) {
        for (int y = 0; y < dense.rows; y += tileSize)
            for (int x = 0; x < dense.cols; x += tileSize)
                encodeTile(encoder, model, smoothed, h, w, y, x, dense, pool, cancel);
        run.backend = encoder.label();
    };
    if (device != CnnDevice::Cpu) {
        std::string reason;
        try {
            if (auto gpu = opencl(model, reason)) {
                forward(*gpu);
                return;
            }
        } catch (const std::runtime_error& e) {
            reason = e.what();
        }
        checkCancel(cancel);
        if (device == CnnDevice::Gpu) throw std::runtime_error("GPU requested: " + reason);
        run.fallback = reason;
    }
    Cpu cpu(model);
    forward(cpu);  // recompute the entire field after a failed auto attempt
}

void mask(const Peak& peak, const Model& model, const Dense& dense, float* region, Cancel cancel) {
    constexpr int area = window * window;
    Values input(patch * patch * 32), features, inner, outer, logits;
    std::array<float, 4 * area> sums{};
    for (int v = 0; v < directions; ++v) {
        checkCancel(cancel);
        for (int y = 0; y < patch; ++y) {
            for (int x = 0; x < patch; ++x) {
                const size_t src = dense.offset(v, peak.y + y - margin, peak.x + x - margin);
                const int i = location(y, x, patch, patch, v);
                auto* dst = input.data() + i * 32;
                for (int c = 0; c < latent; ++c) {
                    const uint32_t bits = uint32_t(dense.compressed[src + c]) << 16;
                    std::memcpy(dst + c, &bits, sizeof(bits));
                }
                std::copy_n(model.position.data() + 8 * i, 8, dst + latent);
            }
        }
        convolve<32, 32>(input, features, patch, patch, model.mask[0], 1, nullptr, nullptr, cancel);
        for (int k : {1, 3}) {
            convolve<32, 32>(features, inner, patch, patch, model.mask[k], 1, nullptr, nullptr, cancel);
            convolve<32, 32>(inner, outer, patch, patch, model.mask[k + 1], 1, &features, nullptr, cancel);
            features.swap(outer);
        }
        convolve<32, 4, 1>(features, logits, patch, patch, model.shuffle, 1, nullptr, nullptr, cancel);
        for (int i = 0; i < area; ++i) {
            const int k = location(i / window, i % window, window, window, v);
            const int y = k / window, x = k % window;
            const float z = logits[(y / 2 * patch + x / 2) * 4 + 2 * (y % 2) + x % 2];
            if (!core::finiteBits(z)) throw std::runtime_error("nonfinite mask logit");
            sums[(v % 4) * area + i] += probability(z);
        }
    }
    for (int i = 0; i < area; ++i)
        region[i] = (sums[i] + sums[area + i] + sums[2 * area + i] + sums[3 * area + i]) / directions;
}

}  // namespace

void predict(const Model& model, const Values& smoothed, int gh, int gw, int h, int w, bool matched, int y0, int x0,
             int fullH, int fullW, const DetectOptions& options, DetectOutput& out, ThreadPool& pool, Cancel cancel) {
    Dense dense(gh, gw);
    encode(model, smoothed, gh, gw, options.cnnDevice, dense, out.cnn, pool, cancel);
    const int n = dense.rows * dense.cols;
    Values centers(n);
    for (int i = 0; i < n; ++i)
        centers[i] = timeSum(directions, [&](int v) { return dense.prob[size_t(v) * n + i]; }) / directions;
    auto peaks = maxima(centers, dense.rows, dense.cols);
    out.cnn.peaks = int(peaks.size());
    // A crop-sized score image for the existing result viewer: the grid point whose 2 x 2 px hold the pixel's centre.
    const auto points = [&](int length, int grid) {
        std::vector<int> v(length);
        for (int i = 0; i < length; ++i) v[i] = matched ? int((2ll * i + 1) * grid / (4ll * length)) : i / 2;
        return v;
    };
    const auto rows = points(h, gh), cols = points(w, gw);
    out.Vcorr.resize(size_t(h) * w);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) out.Vcorr[size_t(y) * w + x] = centers[size_t(rows[y]) * dense.cols + cols[x]];
    auto* diagnostics = out.cnn.diagnostics.get();
    constexpr int area = window * window;
    if (diagnostics) {
        if (matched) {
            const auto memory = matchRegionsError(peaks.size(), 4 * binningMemoryBudget());
            if (!memory.empty()) throw std::runtime_error(memory);
        }
        diagnostics->centersByView = std::move(dense.prob);
        diagnostics->centerMean = std::move(centers);
        diagnostics->grid.resize(peaks.size() * 2);
        diagnostics->regions.resize(peaks.size() * area);
    }
    Selection selection(h, w, y0, x0, options, out, matched ? std::optional(NativeGrid(h, w, gh, gw)) : std::nullopt);
    constexpr int batch = 128;
    Values regions(batch * area);
    for (int start = 0; start < int(peaks.size()); start += batch) {
        const int len = std::min(batch, int(peaks.size()) - start);
        pool.run(len, [&](int j) {
            mask(peaks[start + j], model, dense, regions.data() + j * area, cancel);
        });
        for (int j = 0; j < len; ++j) {
            const auto& p = peaks[start + j];
            const auto* region = regions.data() + j * area;
            if (diagnostics) {
                const auto k = size_t(p.index);
                diagnostics->grid[2 * k] = p.y;
                diagnostics->grid[2 * k + 1] = p.x;
                std::copy_n(region, area, diagnostics->regions.data() + k * area);
            }
            selection.accept(p, region);
        }
    }
    selection.finish(fullH, fullW);
}

bool detect(Values& movie, int bins, int h, int w, int y0, int x0, int fullH, int fullW,
            const DetectOptions& options, DetectOutput& out, std::string& err, Cancel cancel) {
    if (options.cnnModel == CnnModel::Max11RiboBeta)
        return max11::detect(movie, bins, h, w, y0, x0, fullH, fullW, options, out, err, cancel);
    const char* label = cnnModelName(options.cnnModel);
    try {
        checkCancel(cancel);
        if (bins < 32 || h < minSide || w < minSide)
            throw std::runtime_error("requires at least 32 one-second bins and a crop of at least 96 x 96 pixels");
        if (fullH < h || fullW < w || y0 < 0 || x0 < 0 || y0 > fullH - h || x0 > fullW - w ||
            int64_t(fullH) * fullW > std::numeric_limits<int>::max() ||
            size_t(h) * w * bins != movie.size() || (options.area && options.area->size() != size_t(h) * w))
            throw std::runtime_error("invalid image, crop or detection area");
        if (options.maxRois <= 0 || options.threads < 0 || !core::finiteBits(options.diameter[0]) ||
            !core::finiteBits(options.diameter[1]) || options.diameter[0] <= 0 || options.diameter[1] <= 0 ||
            options.diameter[0] > 200 || options.diameter[1] > 200)
            throw std::runtime_error("invalid ROI limit, thread count or diameter");
        ThreadPool pool(options.threads);
        CnnMatch match;
        int gh = h, gw = w;
        if (options.cnnMatchDiameter) {
            match = matchFactor(options.diameter);
            if (!matchUsable(match)) throw std::runtime_error("the diameter gives no finite factor to match");
            match.native = {h, w};
            if (!match.bypass) {
                gh = matchSize(h, match.applied);
                gw = matchSize(w, match.applied);
                const auto text = [&] {
                    return std::to_string(h) + " x " + std::to_string(w) + " px, resampled to match a diameter of " +
                           std::to_string(match.diameter) + " px, ";
                };
                if (!gh || !gw || int64_t(gh) * gw > std::numeric_limits<int>::max())
                    throw std::runtime_error(text() + "is too large");
                if (gh < minSide || gw < minSide)
                    throw std::runtime_error(text() + "becomes " + std::to_string(gh) + " x " + std::to_string(gw) +
                                             " px, less than the 96 x 96 px needed. Turn diameter matching off, or use a larger area.");
                // Refuse before allocating. (binningMemoryBudget is a quarter of the available memory.)
                const auto memory = matchMemoryError(bins, h, w, gh, gw, pool.size(), 4 * binningMemoryBudget(),
                                                     options.cnnDiagnostics);
                if (!memory.empty()) throw std::runtime_error(memory);
            }
            match.grid = {gh, gw};
        }
        const bool matched = options.cnnMatchDiameter && !match.bypass;
        auto opt = options;
        if (!opt.residualModel && !prepare(opt, err)) return false;
        DetectOutput result;
        result.cnn.model = options.cnnModel;
        result.cnn.matched = options.cnnMatchDiameter;
        result.cnn.match = match;
        result.cnn.sourceSha256 = opt.residualModel->sourceSha256;
        result.cnn.weightsSha256 = opt.residualModel->fileSha256;
        result.cnn.builtinWeights = opt.cnnWeights.empty();
        Values planes, smoothed;
        if (matched) matchedFeatures(movie, bins, h, w, gh, gw, planes, result, pool, cancel);
        else features(movie, bins, h, w, planes, result, pool, cancel);
        smooth(planes, gh, gw, smoothed, pool, cancel);
        if (opt.cnnDiagnostics) {
            result.cnn.diagnostics = std::make_shared<Diagnostics>();
            result.cnn.diagnostics->features = std::move(planes);
        } else Values{}.swap(planes);
        predict(*opt.residualModel, smoothed, gh, gw, h, w, matched, y0, x0, fullH, fullW, opt, result, pool, cancel);
        if (opt.cnnDiagnostics) result.cnn.diagnostics->smoothed = std::move(smoothed);
        checkCancel(cancel);
        out = std::move(result);
        return true;
    } catch (const std::bad_alloc&) {
        err = std::string(label) + ": out of memory";
        return false;
    } catch (const std::exception& e) {
        err = stopped(cancel) ? "Canceled" : std::string(label) + ": " + e.what();
        return false;
    }
}

}  // namespace neo2p::cnn::residual
