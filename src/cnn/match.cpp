// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// Matching the diameter (DetectOptions::cnnMatchDiameter): the factor and the resampling for both CNN detectors,
// and the masks of neoSoma CNN 1.0 Light (those of Max: residual_match.cpp). This file is compiled without contraction or reassociation of floating-point operations (CMakeLists.txt): each product and sum of
// the resampling is rounded separately, in the order of the Python reference resampler of the diameter study
// (width first, taps in order, float32 sums from zero).

#include "cnn/scale.h"
#include "cnn/select.h"
#include "finite_bits.h"
#include "motion_correct.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace neo2p::cnn {
namespace {

double mapCenter(int i, int from, int to) {
    return (i + .5) * to / from - .5;
}

// The weighted sum of the taps at(k) from zero, in tap order. A non-finite tap is left out and the remaining
// weights renormalised; with no finite tap the sample is NaN (missing).
template<class At> float tapSum(At at, const float* weight, int count) {
    float sum = 0.f;
    bool finite = true;
    for (int k = 0; k < count; ++k) {
        if (weight[k] == 0.f) continue;
        const float v = at(k);
        if (!core::finiteBits(v)) {
            finite = false;
            break;
        }
        const float term = v * weight[k];
        sum += term;
    }
    if (finite) return sum;
    float part = 0.f, total = 0.f;
    for (int k = 0; k < count; ++k) {
        const float v = at(k);
        if (weight[k] == 0.f || !core::finiteBits(v)) continue;
        const float term = v * weight[k];
        part += term;
        total += weight[k];
    }
    return total > 0.f ? part / total : std::numeric_limits<float>::quiet_NaN();
}

// Weights 2n * max(0, 1 - |z - k|) of patch row (or column) k at native pixel j, z = (j + .5) * g / n - .5,
// for the native pixels where one is not zero (exact integers, as coordination patch_probe.py).
struct Tents {
    int first = 0, count = 0;
    std::vector<long long> w;  // count x side
};

Tents tents(int n, int g, int left) {
    Tents t;
    const long long N = n, G = g, lo = (2LL * left - 1) * N, hi = (2LL * left + 2 * side + 1) * N;
    // Native pixels with lo < (2j + 1) G < hi, within 0 .. n - 1.
    long long j0 = std::max(0LL, (long long)std::floor((double(lo) / G - 1) / 2) - 1);
    while (j0 < N && (2 * j0 + 1) * G <= lo) ++j0;
    long long j1 = std::min(N - 1, (long long)std::ceil((double(hi) / G - 1) / 2) + 1);
    while (j1 >= 0 && (2 * j1 + 1) * G >= hi) --j1;
    if (j1 < j0) return t;
    t.first = int(j0);
    t.count = int(j1 - j0 + 1);
    t.w.resize(size_t(t.count) * side);
    for (int j = 0; j < t.count; ++j)
        for (int k = 0; k < side; ++k)
            t.w[size_t(j) * side + k] =
                std::max(0LL, 2 * N - std::llabs((2 * (j0 + j) + 1) * G - (2LL * (left + k) + 1) * N));
    return t;
}

}  // namespace

CnnMatch matchFactor(const double diameter[2]) {
    CnnMatch m;
    m.diameter = std::sqrt(diameter[0] * diameter[1]);
    m.requested = matchReference / m.diameter;
    m.bypass = std::abs(m.requested - 1) < matchBypass;
    m.applied = m.bypass ? 1. : std::clamp(m.requested, matchLow, matchHigh);
    m.clamped = !m.bypass && m.applied != m.requested;
    return m;
}

bool matchUsable(const CnnMatch& m) {
    return core::finiteBits(m.diameter) && m.diameter > 0 && core::finiteBits(m.requested) && m.requested > 0;
}

int matchSize(int n, double factor) {
    const double size = std::floor(n * factor + .5);
    return size >= 1 && size <= matchMaxSide ? int(size) : 0;
}

int matchBins(int threads, int bins, int gh, int gw) {
    const uint64_t bin = uint64_t(4) * uint64_t(gh) * uint64_t(gw);
    const int jobs = std::max(threads, 1);
    // One more bin is kept from run to run. Whole rounds of the threads, so that none of them waits.
    int64_t held = std::min<int64_t>(int64_t(matchBuffer / std::max<uint64_t>(bin, 1)) - 1, 4LL * jobs);
    if (held > jobs) held -= held % jobs;
    return int(std::clamp<int64_t>(held, 1, std::max(bins, 1)));
}

MatchMemory matchMemory(int bins, int h, int w, double factor, int threads) {
    const auto bytes = [](long double v) { return v < 1.8e19L ? uint64_t(v) : std::numeric_limits<uint64_t>::max(); };
    const auto size = [](int n, double f) {
        const int v = matchSize(n, f);
        return v ? v : matchMaxSide;
    };
    const int gh = size(h, factor), gw = size(w, factor);
    // The base grid stays while a supplemental pass has its own. A pass on the base grid is skipped.
    int sh = 0, sw = 0;
    for (const double pass : matchPasses) {
        const double f = std::clamp(factor * pass, matchLow, matchHigh);
        const int y = size(h, f), x = size(w, f);
        if ((y != gh || x != gw) && double(y) * x > double(sh) * sw) sh = y, sw = x;
    }
    const long double native = (long double)h * w, base = (long double)gh * gw, side = (long double)sh * sw;
    MatchMemory m;
    m.movie = bytes(4.L * bins * native);
    // mean, deviation, maximum and missing of the native image, and its Vcorr with the inference
    m.projection = bytes(21.L * native + projectionBytes(gh, gw, matchBins(threads, bins, gh, gw), threads));
    m.inference = bytes(25.L * native + imageBytes * (base + side) +
                        std::max(predictBytes(gh, gw), predictBytes(std::max(sh, 1), std::max(sw, 1))));
    return m;
}

std::string matchMemoryError(int bins, int h, int w, double factor, int threads, uint64_t available) {
    const auto m = matchMemory(bins, h, w, factor, threads);
    // The binned movie is already in memory, and released before the inference.
    const uint64_t after = m.inference > m.movie ? m.inference - m.movie : 0;
    if (std::max(m.projection, after) <= available) return {};
    const auto gib = [](uint64_t v) { return double(v) / double(1ull << 30); };
    char text[480];
    std::snprintf(text, sizeof text,
                  "neoSoma CNN 1.0 Light: not enough memory to match the diameter (%d x %d px at factor %.3g). Besides the "
                  "binned movie (%.2f GiB, %d bins) the projection needs about %.2f GiB; the inference, after the movie is "
                  "released, %.2f GiB. About %.2f GiB is available. Use a diameter closer to 12 px or a smaller area.",
                  h, w, factor, gib(m.movie), bins, gib(m.projection), gib(m.inference), gib(available));
    return text;
}

// Output i of n_out takes input pixels first .. first + count - 1 (clamped) with a triangle of half-width
// max(1, n_in / n_out) centred on (i + 0.5) * n_in / n_out - 0.5; the weights of each output sum to one.
Resampler::Taps::Taps(int in, int out) {
    const double ratio = double(in) / out, stretch = std::max(1., ratio);
    count = int(std::ceil(2 * stretch)) + 1;
    index.resize(size_t(out) * count);
    weight.resize(size_t(out) * count);
    std::vector<double> w(count);
    for (int i = 0; i < out; ++i) {
        const double centre = (i + .5) * ratio - .5;
        const int first = int(std::floor(centre - stretch)) + 1;
        double total = 0;
        for (int k = 0; k < count; ++k) {
            w[k] = std::max(0., 1. - std::abs((first + k - centre) / stretch));
            total += w[k];
        }
        for (int k = 0; k < count; ++k) {
            index[size_t(i) * count + k] = std::clamp(first + k, 0, in - 1);
            weight[size_t(i) * count + k] = float(w[k] / total);
        }
    }
}

Resampler::Resampler(int h, int w, int gh, int gw) : h(h), w(w), gh(gh), gw(gw), ty(h, gh), tx(w, gw) {}

void Resampler::block(const float* src, int first, int end, int left, int right, float* dst) const {
    // Along x first. Only the source rows under one output row are held: at most ty.count consecutive ones, so
    // the remainder of the row number tells them apart.
    const int cols = right - left;
    std::vector<float> across(size_t(ty.count) * cols);
    std::vector<int> held(ty.count, -1);
    std::vector<const float*> tap(ty.count);
    for (int y = first; y < end; ++y, dst += cols) {
        const int* index = ty.index.data() + size_t(y) * ty.count;
        const float* weight = ty.weight.data() + size_t(y) * ty.count;
        std::fill_n(dst, cols, 0.f);
        for (int k = 0; k < ty.count; ++k) {
            const int r = index[k], slot = r % ty.count;
            float* line = across.data() + size_t(slot) * cols;
            tap[k] = line;
            if (weight[k] == 0.f) continue;
            if (held[slot] != r) {
                const float* row = src + size_t(r) * w;
                for (int x = 0; x < cols; ++x) {
                    const size_t taps = size_t(left + x) * tx.count;
                    const int* column = tx.index.data() + taps;
                    line[x] = tapSum([&](int i) { return row[column[i]]; }, tx.weight.data() + taps, tx.count);
                }
                held[slot] = r;
            }
            for (int x = 0; x < cols; ++x) {
                const float term = line[x] * weight[k];
                dst[x] += term;
            }
        }
        // A finite sum had only finite taps.
        for (int x = 0; x < cols; ++x)
            if (!core::finiteBits(dst[x])) dst[x] = tapSum([&](int k) { return tap[k][x]; }, weight, ty.count);
    }
}

NativeMask warp(const Proposal& p, int gh, int gw, int h, int w) {
    NativeMask out;
    out.y = std::clamp(int(std::nearbyint(mapCenter(p.y, gh, h))), 0, h - 1);
    out.x = std::clamp(int(std::nearbyint(mapCenter(p.x, gw, w))), 0, w - 1);
    const Tents ty = tents(h, gh, p.y - radius), tx = tents(w, gw, p.x - radius);
    if (!ty.count || !tx.count) return out;
    // Columns first: across(k, i) = sum over l of mask(k, l) * tx(i, l). The sums are exact integers.
    std::vector<long long> across(size_t(side) * tx.count);
    for (int k = 0; k < side; ++k)
        for (int i = 0; i < tx.count; ++i) {
            long long sum = 0;
            for (int l = 0; l < side; ++l) sum += (long long)p.mask[k * side + l] * tx.w[size_t(i) * side + l];
            across[size_t(k) * tx.count + i] = sum;
        }
    const long long den = 4LL * h * w;
    for (int j = 0; j < ty.count; ++j)
        for (int i = 0; i < tx.count; ++i) {
            long long sum = 0;
            for (int k = 0; k < side; ++k) sum += ty.w[size_t(j) * side + k] * across[size_t(k) * tx.count + i];
            const long long byte = (sum + den / 2) / den;
            if (byte < maskThreshold) continue;
            out.index.push_back((ty.first + j) * w + tx.first + i);
            out.value.push_back(std::uint8_t(byte));
        }
    return out;
}

}  // namespace neo2p::cnn
