// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
//
// After cellpose 4.2.1 (https://github.com/MouseLand/cellpose, BSD-3-Clause; Copyright (c) 2025 Howard Hughes Medical
// Institute, authored by Carsen Stringer, Michael Rariden and Marius Pachitariu): transforms.py (normalize99,
// get_pad_yx, make_tiles, average_tiles), core.py (run_net), dynamics.py (steps_interp, get_masks_torch,
// masks_to_flows_gpu, flow_error, compute_masks) and utils.py (fill_holes_and_remove_small_masks), written again in
// C++ for neo2p. The order of the float32 operations follows theirs (and torch's grid_sample), so this file is
// compiled without reassociation or contraction (CMakeLists.txt).

#include "cellpose/masks.h"
#include "finite_bits.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numeric>

namespace neo2p::cellpose {
namespace {

// numpy.percentile (method "linear") of float32 values already sorted. For a float32 array numpy keeps the quantile,
// the position and the interpolation (_lerp) in float32.
float percentile(const std::vector<float>& sorted, float percent) {
    const float at = float(sorted.size() - 1) * (percent / 100.f);
    const size_t low = std::min(size_t(std::floor(at)), sorted.size() - 1), high = std::min(low + 1, sorted.size() - 1);
    const float t = at - float(low), a = sorted[low], b = sorted[high], difference = b - a;
    return t >= .5f ? b - difference * (1.f - t) : a + difference * t;
}

// fastremap.renumber: 1, 2, ... by first appearance in reading order; 0 stays. Returns the count.
int renumber(std::vector<int>& labels, int highest) {
    std::vector<int> to(size_t(highest) + 1, 0);
    int next = 0;
    for (int& v : labels)
        if (v) {
            if (!to[size_t(v)]) to[size_t(v)] = ++next;
            v = to[size_t(v)];
        }
    return next;
}

struct Box {
    int y0 = 0, y1 = -1, x0 = 0, x1 = -1;  // inclusive; y1 < y0: no pixel
};

// scipy.ndimage.find_objects.
std::vector<Box> boxes(const std::vector<int>& labels, int h, int w, int count) {
    std::vector<Box> found(size_t(count), Box{h, -1, w, -1});
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            if (const int v = labels[size_t(y) * w + x]) {
                Box& b = found[size_t(v - 1)];
                b.y0 = std::min(b.y0, y), b.y1 = std::max(b.y1, y), b.x0 = std::min(b.x0, x), b.x1 = std::max(b.x1, x);
            }
    return found;
}

// Square maximum over `size` neighbours along each axis, the window cut at the edges (dynamics.max_pool_nd).
template<class T> void maximum(std::vector<T>& values, int h, int w, int size) {
    const int r = size / 2;
    std::vector<T> rows(values.size());
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            T best = values[size_t(y) * w + x];
            for (int yy = std::max(0, y - r); yy <= std::min(h - 1, y + r); ++yy) best = std::max(best, values[size_t(yy) * w + x]);
            rows[size_t(y) * w + x] = best;
        }
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            T best = rows[size_t(y) * w + x];
            for (int xx = std::max(0, x - r); xx <= std::min(w - 1, x + r); ++xx) best = std::max(best, rows[size_t(y) * w + xx]);
            values[size_t(y) * w + x] = best;
        }
}

}  // namespace

void normalize(std::vector<float>& image) {
    if (image.empty()) return;
    float lowest = INFINITY, highest = -INFINITY;
    for (float v : image)
        if (core::finiteBits(v)) lowest = std::min(lowest, v), highest = std::max(highest, v);
    if (!(highest > lowest)) return std::fill(image.begin(), image.end(), 0.f);  // np.ptp == 0: the channel is zero
    for (float& v : image)
        if (!core::finiteBits(v)) v = lowest;
    std::vector<float> sorted = image;
    std::sort(sorted.begin(), sorted.end());
    const float low = percentile(sorted, 1.f), high = percentile(sorted, 99.f);
    const float range = high - low;
    if (!(range > 1e-3f)) return std::fill(image.begin(), image.end(), 0.f);
    for (float& v : image) v = (v - low) / range;
}

void padding(int length, int& before, int& after) {
    constexpr int divisor = 16;
    const int extra = length >= tile ? (length + divisor - 1) / divisor * divisor - length : std::max(0, tile - length - divisor);
    before = divisor / 2 + extra / 2;
    after = divisor / 2 + extra - extra / 2;
}

std::vector<int> tileStarts(int padded) {
    const int count = padded <= tile ? 1 : int(std::ceil((1. + 2 * tileOverlap) * padded / tile));
    std::vector<int> starts(static_cast<size_t>(count), 0);
    if (count > 1) {
        // numpy.linspace(0, padded - tile, count).astype(int)
        const double step = double(padded - tile) / (count - 1);
        for (int i = 0; i < count; ++i) starts[size_t(i)] = int(i * step);
        starts.back() = padded - tile;
    }
    return starts;
}

int tileCount(int h, int w) {
    int a, b;
    padding(h, a, b);
    const size_t rows = tileStarts(h + a + b).size();
    padding(w, a, b);
    return int(rows * tileStarts(w + a + b).size());
}

bool fields(const Model& model, Engine& engine, const std::vector<float>& normalized, int h, int w, Fields& out,
            ThreadPool& pool, Cancel cancel, std::string& err, const std::function<void(int, int)>& progress) {
    if (h < 1 || w < 1 || normalized.size() != size_t(h) * w) return err = std::string(name) + ": invalid image", false;
    int top, bottom, left, right;
    padding(h, top, bottom), padding(w, left, right);
    const int H = h + top + bottom, W = w + left + right;
    std::vector<float> padded(size_t(H) * W, 0.f);
    for (int y = 0; y < h; ++y)
        std::memcpy(padded.data() + size_t(y + top) * W + left, normalized.data() + size_t(y) * w, size_t(w) * sizeof(float));
    const auto ys = tileStarts(H), xs = tileStarts(W);
    // transforms._taper_mask(256, 256): a logistic falling 20 px inside each edge, sigma 7.5.
    std::array<double, tile> taper;
    for (int i = 0; i < tile; ++i) taper[size_t(i)] = 1. / (1. + std::exp((std::fabs(i - (tile - 1) / 2.) - (tile / 2. - 20.)) / 7.5));
    std::vector<float> sum(size_t(outputs) * H * W, 0.f);
    std::vector<double> weight(size_t(H) * W, 0.);
    std::vector<float> in(size_t(tile) * tile), result(size_t(outputs) * tile * tile);
    const int total = int(ys.size() * xs.size());
    int done = 0;
    if (progress) progress(0, total);
    for (int y0 : ys)
        for (int x0 : xs) {
            if (stopped(cancel)) return err = "Canceled", false;
            for (int y = 0; y < tile; ++y)
                std::memcpy(in.data() + size_t(y) * tile, padded.data() + size_t(y0 + y) * W + x0, tile * sizeof(float));
            if (!forward(model, engine, in.data(), result.data(), pool, cancel, err)) return false;
            // average_tiles: a float32 sum of float64 products, as numpy's in-place add of a float64 array does.
            for (int y = 0; y < tile; ++y)
                for (int x = 0; x < tile; ++x) {
                    const double mask = taper[size_t(x)] * taper[size_t(y)];
                    const size_t at = size_t(y0 + y) * W + x0 + x;
                    weight[at] += mask;
                    for (int c = 0; c < outputs; ++c) {
                        float& v = sum[size_t(c) * H * W + at];
                        v = float(double(v) + double(result[(size_t(c) * tile + y) * tile + x]) * mask);
                    }
                }
            if (progress) progress(++done, total);
        }
    out.h = h, out.w = w;
    std::vector<float>* planes[outputs] = {&out.flowY, &out.flowX, &out.probability};
    for (int c = 0; c < outputs; ++c) {
        planes[c]->resize(size_t(h) * w);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const size_t at = size_t(y + top) * W + left + x;
                const float v = float(double(sum[size_t(c) * H * W + at]) / weight[at]);
                if (!core::finiteBits(v)) return err = std::string(name) + ": the network gave a value that is not finite", false;
                (*planes[c])[size_t(y) * w + x] = v;
            }
    }
    return true;
}

void follow(const Fields& f, std::vector<int>& pixels, std::vector<int>& endY, std::vector<int>& endX, Cancel cancel) {
    const int h = f.h, w = f.w;
    pixels.clear();
    for (size_t p = 0; p < f.probability.size(); ++p)
        if (f.probability[p] > probabilityThreshold) pixels.push_back(int(p));
    endY.assign(pixels.size(), 0), endX.assign(pixels.size(), 0);
    if (pixels.empty()) return;
    // steps_interp: the flows (zero outside the cells) over 5, scaled to grid_sample's -1 .. 1.
    const float sideX = float(double(w) - 1.), sideY = float(double(h) - 1.);
    const float scaleX = float(2. / (double(w) - 1.)), scaleY = float(2. / (double(h) - 1.));
    std::vector<float> fieldX(size_t(h) * w, 0.f), fieldY(size_t(h) * w, 0.f);
    for (int p : pixels) {
        fieldY[size_t(p)] = f.flowY[size_t(p)] / 5.f * scaleY;
        fieldX[size_t(p)] = f.flowX[size_t(p)] / 5.f * scaleX;
    }
    const float W = float(w), H = float(h);
    for (size_t k = 0; k < pixels.size(); ++k) {
        if ((k & 4095) == 0 && stopped(cancel)) return;
        float px = float(pixels[k] % w) / sideX, py = float(pixels[k] / w) / sideY;
        px = px * 2.f - 1.f, py = py * 2.f - 1.f;
        for (int step = 0; step < flowSteps; ++step) {
            // torch.nn.functional.grid_sample(bilinear, zeros, align_corners=False)
            const float ix = ((px + 1.f) * W - 1.f) / 2.f, iy = ((py + 1.f) * H - 1.f) / 2.f;
            const float x0f = std::floor(ix), y0f = std::floor(iy);
            const int x0 = int(x0f), y0 = int(y0f), x1 = x0 + 1, y1 = y0 + 1;
            const float nw = (float(x1) - ix) * (float(y1) - iy), ne = (ix - float(x0)) * (float(y1) - iy);
            const float sw = (float(x1) - ix) * (iy - float(y0)), se = (ix - float(x0)) * (iy - float(y0));
            float dx = 0, dy = 0;
            const auto add = [&](int y, int x, float weight) {
                if (unsigned(y) < unsigned(h) && unsigned(x) < unsigned(w)) {
                    const size_t at = size_t(y) * w + x;
                    dx += fieldX[at] * weight, dy += fieldY[at] * weight;
                }
            };
            add(y0, x0, nw), add(y0, x1, ne), add(y1, x0, sw), add(y1, x1, se);
            px = std::min(1.f, std::max(-1.f, px + dx));
            py = std::min(1.f, std::max(-1.f, py + dy));
        }
        px = (px + 1.f) * .5f * sideX, py = (py + 1.f) * .5f * sideY;
        endX[k] = int(px), endY[k] = int(py);
    }
}

void gather(int h, int w, const std::vector<int>& pixels, const std::vector<int>& endY, const std::vector<int>& endX,
            std::vector<int>& labels, int& count) {
    labels.assign(size_t(h) * w, 0);
    count = 0;
    if (pixels.empty()) return;
    constexpr int pad = 20, reach = 5, side = 2 * reach + 1;
    const int H = h + 2 * pad, W = w + 2 * pad;
    std::vector<int> at(pixels.size());
    std::vector<int> histogram(size_t(H) * W, 0);
    for (size_t k = 0; k < pixels.size(); ++k) {
        const int y = std::min(h + pad - 1, std::max(0, endY[k] + pad)), x = std::min(w + pad - 1, std::max(0, endX[k] + pad));
        at[k] = y * W + x;
        ++histogram[size_t(at[k])];
    }
    std::vector<int> highest = histogram;
    maximum(highest, H, W, 5);
    std::vector<int> seeds;
    for (int p = 0; p < H * W; ++p)
        if (histogram[size_t(p)] > 10 && histogram[size_t(p)] >= highest[size_t(p)]) seeds.push_back(p);
    if (seeds.empty()) return;
    std::stable_sort(seeds.begin(), seeds.end(), [&](int a, int b) { return histogram[size_t(a)] < histogram[size_t(b)]; });
    // Each seed grown five times by one pixel inside its 11 x 11 window, over the bins that more than two pixels
    // reached. Where windows overlap the later seed (the larger count) keeps the bin.
    std::vector<int> owner(size_t(H) * W, 0);
    std::vector<float> grown(size_t(side) * side);
    for (size_t s = 0; s < seeds.size(); ++s) {
        const int sy = seeds[s] / W, sx = seeds[s] % W;
        std::fill(grown.begin(), grown.end(), 0.f);
        grown[size_t(reach) * side + reach] = 1;
        for (int round = 0; round < 5; ++round) {
            maximum(grown, side, side, 3);
            for (int dy = 0; dy < side; ++dy)
                for (int dx = 0; dx < side; ++dx) {
                    const int y = sy + dy - reach, x = sx + dx - reach;
                    const bool reached = unsigned(y) < unsigned(H) && unsigned(x) < unsigned(W) && histogram[size_t(y) * W + x] > 2;
                    if (!reached) grown[size_t(dy) * side + dx] = 0;
                }
        }
        for (int dy = 0; dy < side; ++dy)
            for (int dx = 0; dx < side; ++dx)
                if (grown[size_t(dy) * side + dx] != 0) {
                    int& o = owner[size_t(sy + dy - reach) * W + sx + dx - reach];
                    o = std::max(o, int(s) + 1);
                }
    }
    for (size_t k = 0; k < pixels.size(); ++k) labels[size_t(pixels[k])] = owner[size_t(at[k])];
    // Masks over max_size_fraction of the image are removed.
    std::vector<size_t> sizes(seeds.size() + 1, 0);
    for (int v : labels) ++sizes[size_t(v)];
    const double big = double(h) * w * largestFraction;
    for (int& v : labels)
        if (v && double(sizes[size_t(v)]) > big) v = 0;
    count = renumber(labels, int(seeds.size()));
}

std::vector<double> flowErrors(const Fields& f, const std::vector<int>& labels, int count, Cancel cancel) {
    const int h = f.h, w = f.w, W = w + 2;
    std::vector<double> errors(size_t(count), 0.);
    if (!count) return errors;
    // masks_to_flows_gpu: heat put at each mask's centre and spread over its pixels, on the image padded by one.
    std::vector<int> inside;  // padded flat index of each mask pixel, in reading order
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            if (labels[size_t(y) * w + x]) inside.push_back((y + 1) * W + x + 1);
    const auto label = [&](int padded) {
        const int y = padded / W - 1, x = padded % W - 1;
        return unsigned(y) < unsigned(h) && unsigned(x) < unsigned(w) ? labels[size_t(y) * w + x] : 0;
    };
    const int offsets[9] = {0, -W, W, -1, 1, -W - 1, -W + 1, W - 1, W + 1};
    std::vector<std::array<std::uint8_t, 9>> same(inside.size());
    for (size_t k = 0; k < inside.size(); ++k) {
        const int own = label(inside[k]);
        for (int i = 0; i < 9; ++i) same[k][size_t(i)] = label(inside[k] + offsets[i]) == own;
    }
    const auto found = boxes(labels, h, w, count);
    std::vector<int> centres(static_cast<size_t>(count));
    int steps = 0;
    for (int i = 0; i < count; ++i) {
        const Box& b = found[size_t(i)];
        // dynamics.center_of_mass: the rounded mean pixel, else the mask's pixel nearest to it (the first of equals).
        double sumY = 0, sumX = 0;
        size_t n = 0;
        for (int y = b.y0; y <= b.y1; ++y)
            for (int x = b.x0; x <= b.x1; ++x)
                if (labels[size_t(y) * w + x] == i + 1) sumY += y - b.y0, sumX += x - b.x0, ++n;
        int cy = int(std::nearbyint(sumY / double(n))) + b.y0, cx = int(std::nearbyint(sumX / double(n))) + b.x0;
        if (cy > b.y1 || cx > b.x1 || labels[size_t(cy) * w + cx] != i + 1) {
            std::int64_t best = -1;
            int by = cy, bx = cx;
            for (int y = b.y0; y <= b.y1; ++y)
                for (int x = b.x0; x <= b.x1; ++x)
                    if (labels[size_t(y) * w + x] == i + 1) {
                        const std::int64_t d = std::int64_t(x - cx) * (x - cx) + std::int64_t(y - cy) * (y - cy);
                        if (best < 0 || d < best) best = d, by = y, bx = x;
                    }
            cy = by, cx = bx;
        }
        centres[size_t(i)] = (cy + 1) * W + cx + 1;
        steps = std::max(steps, 2 * ((b.y1 - b.y0 + 1) + (b.x1 - b.x0 + 1) + 2));
    }
    std::vector<double> heat(size_t(h + 2) * W, 0.), next(inside.size());
    for (int step = 0; step < steps; ++step) {
        if ((step & 15) == 0 && stopped(cancel)) return errors;
        for (int c : centres) heat[size_t(c)] += 1;
        for (size_t k = 0; k < inside.size(); ++k) {
            double sum = 0;
            for (int i = 0; i < 9; ++i) sum += heat[size_t(inside[k] + offsets[i])] * same[k][size_t(i)];
            next[k] = sum / 9;
        }
        for (size_t k = 0; k < inside.size(); ++k) heat[size_t(inside[k])] = next[k];
    }
    std::vector<size_t> sizes(size_t(count), 0);
    for (int p : inside) {
        const double dy = heat[size_t(p + W)] - heat[size_t(p - W)], dx = heat[size_t(p + 1)] - heat[size_t(p - 1)];
        const double length = 1e-60 + std::sqrt(dy * dy + dx * dx);
        const size_t at = size_t(p / W - 1) * w + size_t(p % W - 1);
        const double ey = dy / length - double(f.flowY[at] / 5.f), ex = dx / length - double(f.flowX[at] / 5.f);
        errors[size_t(labels[at] - 1)] += ey * ey + ex * ex;
        ++sizes[size_t(labels[at] - 1)];
    }
    for (int i = 0; i < count; ++i) errors[size_t(i)] /= double(sizes[size_t(i)]);
    return errors;
}

void fillAndFilter(std::vector<int>& labels, int h, int w, int& count) {
    const auto dropSmall = [&] {
        std::vector<int> sizes(size_t(count) + 1, 0);
        for (int v : labels) ++sizes[size_t(v)];
        for (int& v : labels)
            if (v && sizes[size_t(v)] < minimumSize) v = 0;
        count = renumber(labels, count);
    };
    dropSmall();
    const auto found = boxes(labels, h, w, count);
    std::vector<std::uint8_t> outside;
    std::vector<int> stack;
    for (int i = 0; i < count; ++i) {
        const Box& b = found[size_t(i)];
        if (b.y1 < b.y0) continue;
        // fill_voids.fill on the mask's box: what is not the mask and cannot be reached from the box's border through
        // the four neighbours becomes the mask (and takes those pixels from any other mask there).
        const int bh = b.y1 - b.y0 + 1, bw = b.x1 - b.x0 + 1;
        outside.assign(size_t(bh) * bw, 0);
        stack.clear();
        const auto visit = [&](int y, int x) {
            if (unsigned(y) >= unsigned(bh) || unsigned(x) >= unsigned(bw)) return;
            std::uint8_t& seen = outside[size_t(y) * bw + x];
            if (seen || labels[size_t(y + b.y0) * w + x + b.x0] == i + 1) return;
            seen = 1;
            stack.push_back(y * bw + x);
        };
        for (int x = 0; x < bw; ++x) visit(0, x), visit(bh - 1, x);
        for (int y = 0; y < bh; ++y) visit(y, 0), visit(y, bw - 1);
        while (!stack.empty()) {
            const int p = stack.back();
            stack.pop_back();
            const int y = p / bw, x = p % bw;
            visit(y - 1, x), visit(y + 1, x), visit(y, x - 1), visit(y, x + 1);
        }
        for (int y = 0; y < bh; ++y)
            for (int x = 0; x < bw; ++x)
                if (!outside[size_t(y) * bw + x]) labels[size_t(y + b.y0) * w + x + b.x0] = i + 1;
    }
    dropSmall();
}

bool masks(const Fields& f, std::vector<int>& labels, int& count, std::string& err, Cancel cancel) {
    if (f.h < 1 || f.w < 1 || f.probability.size() != size_t(f.h) * f.w || f.flowY.size() != f.probability.size() ||
        f.flowX.size() != f.probability.size())
        return err = std::string(name) + ": invalid flows", false;
    std::vector<int> pixels, endY, endX;
    follow(f, pixels, endY, endX, cancel);
    if (stopped(cancel)) return err = "Canceled", false;
    gather(f.h, f.w, pixels, endY, endX, labels, count);
    if (count) {
        const auto errors = flowErrors(f, labels, count, cancel);
        if (stopped(cancel)) return err = "Canceled", false;
        for (int& v : labels)
            if (v && errors[size_t(v - 1)] > flowThreshold) v = 0;
        count = renumber(labels, count);
    }
    fillAndFilter(labels, f.h, f.w, count);
    return true;
}

}  // namespace neo2p::cellpose
