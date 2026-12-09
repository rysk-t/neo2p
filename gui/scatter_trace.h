// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
#pragma once

#include "extract.h"
#include "finite_bits.h"
#include "motion_correct.h"
#include "s2p_post.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <iterator>
#include <limits>
#include <set>
#include <vector>
#include <nlohmann/json.hpp>

// Shared by the extraction window's bottom plots and its Multi-D ROI-trace view. Display only:
// none of these operations writes back to a plane's traces.
namespace scatter_trace {
enum Signal { Corrected, F, Fneu, Spks, Pair, ScaledFneu };  // Pair uses F and ScaledFneu
enum Baseline { Unchanged, Subtract, Dff, SubtractPercentile, DffPercentile };  // (the last two: a running percentile F0, )
inline bool isPercentile(int baselineMode) { return baselineMode == SubtractPercentile || baselineMode == DffPercentile; }
inline bool isDff(int baselineMode) { return baselineMode == Dff || baselineMode == DffPercentile; }
// The running percentile F0 (; s2p::post::runningPercentile, as the post-process window): pct [%] over a
// centred window of windowFrames (0: the whole trace).
struct Extra { double pct = 20, windowFrames = 0; };
enum Filter { None, Mean, Median, Gaussian };
inline constexpr double kMaxFilterFrames = 1000;  // bound the filter window and its FFT workspace

// Missing metadata is the legacy single recording. Present but invalid metadata must not
// silently mix recordings: the GUI leaves time processing unavailable in that case.
inline std::vector<int> memberLengths(const nlohmann::json& ops, int n) {
    if (n <= 0) return {};
    const auto a = ops.find("frames_per_file");
    if (a == ops.end()) return {n};
    if (!a->is_array() || a->empty()) return {};
    int remaining = n;
    std::vector<int> lengths;
    for (const auto& v : *a) {
        if (!v.is_number_integer()) return {};
        if (v.is_number_unsigned()) {
            const auto k = v.get<uint64_t>();
            if (k == 0 || k > uint64_t(remaining)) return {};
            lengths.push_back(int(k));
        } else {
            const auto k = v.get<int64_t>();
            if (k <= 0 || k > remaining) return {};
            lengths.push_back(int(k));
        }
        remaining -= lengths.back();
    }
    return remaining == 0 ? lengths : std::vector<int>{};
}

inline bool cancelled(const std::atomic<bool>* cancel) { return cancel && cancel->load(std::memory_order_relaxed); }

// Overlap-save convolution. Pack signal and finite-value mask into the real and imaginary
// parts of the same transform, so both are filtered by exactly the same symmetric kernel.
// Only the middle of each block is copied out (no circular wrap across its ends).
inline bool gaussianFft(const std::vector<float>& x, std::vector<float>& out, double width, int r,
                        const std::atomic<bool>* cancel) {
    using neo2p::core::finiteBits;
    using neo2p::core::motion::Fft2;
    int len = 256;
    while (len <= 4 * r) len *= 2;
    const int step = len - 2 * r, n = int(x.size());
    Fft2 fft;
    if (!fft.init(len, 1)) return false;
    std::vector<Fft2::cf> kernel(size_t(len), Fft2::cf(0)), buf(size_t(len), Fft2::cf(0));
    kernel[0] = 1.f;
    for (int k = 1; k <= r; ++k) {
        const double z = k / width;
        kernel[size_t(k)] = kernel[size_t(len - k)] = float(std::exp(-0.5 * z * z));
    }
    fft.forward(kernel.data());
    for (int first = 0; first < n;) {
        if (cancelled(cancel)) return false;
        const int count = std::min(step, n - first);
        // Scale within the block to avoid overflowing a float FFT for unusually large intensities.
        float scale = 1.f, low = std::numeric_limits<float>::max(), high = -low;
        for (int j = 0; j < count + 2 * r; ++j) {
            const int64_t t = int64_t(first) - r + j;
            if (t >= 0 && t < n && finiteBits(x[size_t(t)])) {
                const float v = x[size_t(t)];
                scale = std::max(scale, std::fabs(v));
                low = std::min(low, v), high = std::max(high, v);
            }
        }
        std::fill(buf.begin(), buf.end(), Fft2::cf(0));
        for (int j = 0; j < count + 2 * r; ++j) {
            const int64_t t = int64_t(first) - r + j;
            if (t >= 0 && t < n && finiteBits(x[size_t(t)])) buf[size_t(j)] = Fft2::cf(x[size_t(t)] / scale, 1.f);
        }
        fft.forward(buf.data());
        for (int j = 0; j < len; ++j) buf[size_t(j)] *= kernel[size_t(j)];
        fft.inverse(buf.data());
        for (int j = 0; j < count; ++j) {
            if (!finiteBits(x[size_t(first + j)])) continue;  // missing centres stay missing
            const auto v = buf[size_t(r + j)];
            // With a finite centre its own weight is 1, so the denominator is >= 1.
            if (!finiteBits(v.real()) || !finiteBits(v.imag()) || v.imag() < 0.5f) return false;
            out[size_t(first + j)] = float(std::clamp(double(v.real()) / v.imag() * scale, double(low), double(high)));
        }
        first += count;
    }
    return true;
}

inline std::vector<float> filtered(std::vector<float> x, int n, int filter, double widthFrames, const std::atomic<bool>* cancel);

inline std::vector<float> makeMember(const float* f, const float* neu, const float* spks, int n, int signal,
                                     float c, const neo2p::ExtractOptions& baseline, int baselineMode, int filter, double widthFrames,
                                     const std::atomic<bool>* cancel, const Extra& pct = {}) {
    using neo2p::core::finiteBits;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    if (n <= 0) return {};
    std::vector<float> x(static_cast<size_t>(n));
    for (int t = 0; t < n; ++t) {
        if ((t & 1023) == 0 && cancelled(cancel)) return {};
        const float v = signal == F ? f[t] : signal == Fneu ? neu[t] : signal == ScaledFneu ? c * neu[t] :
                        signal == Spks ? spks[t] : f[t] - c * neu[t];
        x[size_t(t)] = finiteBits(v) ? v : nan;
    }
    if (baselineMode != Unchanged && signal != Spks) {  // spks are already the extracted events
        // Interpolate absent samples only for baseline estimation, as extraction does; keep gaps in the plot.
        const auto missing = neo2p::fillMissing(x.data(), 1, n);
        auto residual = x;
        if (isPercentile(baselineMode)) {
            const double w = finiteBits(pct.windowFrames) ? std::clamp(pct.windowFrames, 0.0, double(n)) : 0.0;
            const auto f0 = s2p::post::runningPercentile(x.data(), n, int(std::lround(w)), finiteBits(pct.pct) ? pct.pct : 20);
            if (cancelled(cancel)) return {};
            for (int t = 0; t < n; ++t) {
                const size_t i = size_t(t);
                const float r = x[i] - f0[i], ratio = f0[i] > 0 ? r / f0[i] : nan;
                x[i] = baselineMode == DffPercentile ? (finiteBits(ratio) ? ratio : nan) : r;  // dF/F undefined for nonpositive F0
            }
            neo2p::restoreMissing(x.data(), 1, n, missing);
        } else {
        neo2p::ExtractOptions o = baseline;
        o.threads = 1;
        if (!finiteBits(o.fs) || o.fs <= 0) o.fs = 1;  // when unknown, count the window in frames
        if (!finiteBits(o.winBaseline) || o.winBaseline < 0) o.winBaseline = 60;
        if (!finiteBits(o.sigBaseline) || o.sigBaseline < 0) o.sigBaseline = 10;
        // The extraction Gaussian's integer squared offsets must not overflow (invalid hand-edited ops).
        if (o.sigBaseline > 15446) return std::vector<float>(size_t(n), nan);
        // A larger maximin window is equivalent with the extraction's repeated-edge padding.
        o.winBaseline = std::min(o.winBaseline, (2.0 * n - 1) / o.fs);
        // baselineMaximin's Gaussian divides by sigma squared (zero means effectively no Gaussian).
        o.sigBaseline = std::max(1e-6, o.sigBaseline);
        neo2p::baselineMaximin(residual, 1, n, o);
        if (cancelled(cancel)) return {};
        if (baselineMode == Dff) {
            for (int t = 0; t < n; ++t) {
                const size_t i = size_t(t);
                const float f0 = x[i] - residual[i];
                const float ratio = f0 > 0 ? residual[i] / f0 : nan;
                x[i] = finiteBits(ratio) ? ratio : nan;  // undefined for nonpositive baseline
            }
        } else x.swap(residual);
        neo2p::restoreMissing(x.data(), 1, n, missing);
        }
    }
    return filtered(std::move(x), n, filter, widthFrames, cancel);
}

// The centred filter over widthFrames (Mean / Median: the window, Gaussian: sigma) of x (n frames, gaps NaN).
inline std::vector<float> filtered(std::vector<float> x, int n, int filter, double widthFrames, const std::atomic<bool>* cancel) {
    using neo2p::core::finiteBits;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    if (filter == None || !finiteBits(widthFrames) || widthFrames <= 0 || n == 1) return x;
    const double width = std::min(widthFrames, kMaxFilterFrames);
    const int radius = filter == Gaussian ? int(std::ceil(3 * width)) : int(width / 2);
    const int r = std::min(n - 1, radius);
    if (r == 0) return x;
    std::vector<float> y(static_cast<size_t>(n), nan);
    // Centred windows truncated at the ends; renormalize over finite samples but never fill a missing centre.
    if (filter == Mean) {
        double sum = 0;
        int count = 0;
        const auto add = [&](int i, int sign) {
            if (finiteBits(x[size_t(i)])) sum += sign * double(x[size_t(i)]), count += sign;
        };
        for (int i = 0; i <= r; ++i) add(i, 1);
        for (int t = 0; t < n; ++t) {
            if ((t & 1023) == 0 && cancelled(cancel)) return {};
            if (finiteBits(x[size_t(t)]) && count) y[size_t(t)] = float(sum / count);
            if (t >= r) add(t - r, -1);
            if (r < n - 1 - t) add(t + r + 1, 1);
        }
    } else if (filter == Median) {
        // Sliding median, O(log(window)) per sample, even at 1000-frame windows. Keep the lower
        // half one element larger for an odd number of finite samples, and average the two middle
        // values when truncated edges or a gap give an even number of samples.
        std::multiset<float> lower, upper;
        const auto balance = [&] {
            while (lower.size() > upper.size() + 1) {
                const auto i = std::prev(lower.end());
                upper.insert(*i);
                lower.erase(i);
            }
            while (lower.size() < upper.size()) {
                const auto i = upper.begin();
                lower.insert(*i);
                upper.erase(i);
            }
        };
        const auto add = [&](float v) {
            if (!finiteBits(v)) return;
            (lower.empty() || v <= *lower.rbegin() ? lower : upper).insert(v);
            balance();
        };
        const auto remove = [&](float v) {
            if (!finiteBits(v)) return;
            const auto i = lower.find(v);
            if (i != lower.end()) lower.erase(i);
            else if (const auto j = upper.find(v); j != upper.end()) upper.erase(j);
            balance();
        };
        for (int i = 0; i <= r; ++i) add(x[size_t(i)]);
        for (int t = 0; t < n; ++t) {
            if ((t & 1023) == 0 && cancelled(cancel)) return {};
            if (finiteBits(x[size_t(t)]) && !lower.empty())
                y[size_t(t)] = lower.size() == upper.size() ? float((double(*lower.rbegin()) + *upper.begin()) / 2) : *lower.rbegin();
            if (t >= r) remove(x[size_t(t - r)]);
            if (r < n - 1 - t) add(x[size_t(t + r + 1)]);
        }
    } else {
        if (r > 64 && n > 128) {
            if (gaussianFft(x, y, width, r, cancel)) return y;
            if (cancelled(cancel)) return {};
        }
        std::vector<double> w(size_t(r) + 1, 1);
        for (int k = 1; k <= r; ++k) {
            const double z = k / width;
            w[size_t(k)] = std::exp(-0.5 * z * z);
        }
        for (int t = 0; t < n; ++t) {
            if ((t & 255) == 0 && cancelled(cancel)) return {};
            if (!finiteBits(x[size_t(t)])) continue;
            double sum = 0, weights = 0;
            for (int k = -std::min(r, t); k <= std::min(r, n - 1 - t); ++k) {
                const float v = x[size_t(t + k)];
                if (!finiteBits(v)) continue;
                const double weight = w[size_t(std::abs(k))];
                sum += v * weight, weights += weight;
            }
            y[size_t(t)] = float(sum / weights);
        }
    }
    return y;
}

inline std::vector<float> make(const float* f, const float* neu, const float* spks, int n, int signal,
                               float c, const neo2p::ExtractOptions& baseline, int baselineMode, int filter, double widthFrames,
                               const std::vector<int>& members = {}, const std::atomic<bool>* cancel = nullptr,
                               const Extra& pct = {}) {
    if (n <= 0 || cancelled(cancel)) return {};
    if (members.empty()) return makeMember(f, neu, spks, n, signal, c, baseline, baselineMode, filter, widthFrames, cancel, pct);
    int remaining = n;
    for (int len : members) {
        if (len <= 0 || len > remaining) return {};
        remaining -= len;
    }
    if (remaining != 0) return {};
    if (members.size() == 1 || (baselineMode == Unchanged && filter == None))
        return makeMember(f, neu, spks, n, signal, c, baseline, baselineMode, filter, widthFrames, cancel, pct);
    std::vector<float> out;
    out.reserve(size_t(n));
    int offset = 0;
    for (int len : members) {
        const auto at = [offset](const float* p) { return p ? p + offset : nullptr; };
        auto y = makeMember(at(f), at(neu), at(spks), len, signal, c, baseline, baselineMode, filter, widthFrames, cancel, pct);
        if (y.size() != size_t(len)) return {};
        out.insert(out.end(), y.begin(), y.end());
        offset += len;
    }
    return out;
}
}  // namespace scatter_trace
