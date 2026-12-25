// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
// Block-wise filtering and thresholding after Ito et al., Neuroscience Research 179: 39-50 (2022), https://doi.org/10.1016/j.neures.2022.02.008.

#include "lccd.h"
#include "cnn/detector.h"
#include "cnn/residual.h"
#include "cellpose/detector.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <unordered_map>

#include "motion_correct.h"
#include "finite_bits.h"
#include "soma_search.h"
#include "soma_scales.h"

namespace neo2p {
namespace {
using core::motion::ThreadPool;

bool canceled(const std::atomic<bool>* cancel) { return cancel && cancel->load(std::memory_order_relaxed); }

float percentile(float* begin, float* end, double fraction) {
    if (begin == end) return 0.f;
    const double pos = fraction * (end - begin - 1);
    const auto low = begin + size_t(pos);
    std::nth_element(begin, low, end);
    if (pos == std::floor(pos)) return *low;
    return float(*low + (*std::min_element(low + 1, end) - double(*low)) * (pos - std::floor(pos)));
}

float blockResponse(float* trace, int length) {
    if (length == 1) return trace[0];
    // Through 21 samples the 95th percentile interpolates the two largest.
    if (length > 21) return percentile(trace, trace + length, 0.95);
    float high = std::max(trace[0], trace[1]), low = std::min(trace[0], trace[1]);
    for (int i = 2; i < length; ++i) {
        low = std::max(low, std::min(high, trace[i]));
        high = std::max(high, trace[i]);
    }
    const double position = 0.95 * (length - 1);
    if (position == std::floor(position)) return low;
    return float(low + (high - double(low)) * (position - std::floor(position)));
}

int reflect(int i, int length) {
    const int period = 2 * length;
    i %= period;
    if (i < 0) i += period;
    return i < length ? i : period - i - 1;
}

std::vector<float> gaussianKernel(double sigma) {
    const int r = int(std::ceil(3 * sigma));
    std::vector<float> k(size_t(2 * r + 1));
    double sum = 0;
    for (int j = -r; j <= r; ++j) {
        const double v = std::exp(-0.5 * j * j / (sigma * sigma));
        k[size_t(j + r)] = float(v);
        sum += v;
    }
    for (float& v : k) v = float(v / sum);
    return k;
}

void gaussian(const std::vector<float>& image, int h, int w, const std::vector<float>& kernel,
              std::vector<float>& scratch, std::vector<float>& result, std::vector<float>& pad) {
    const int r = int(kernel.size() / 2);
    pad.resize(size_t(w) + 2 * r);
    const int rows = std::min(h, int(kernel.size()));
    scratch.resize(size_t(rows) * w);
    auto horizontal = [&](int y) {
        const float* src = image.data() + size_t(y) * w;
        float* dst = scratch.data() + size_t(y % rows) * w;
        std::copy_n(src, w, pad.begin() + r);
        for (int x = -r; x < 0; ++x) pad[size_t(x + r)] = src[reflect(x, w)];
        for (int x = w; x < w + r; ++x) pad[size_t(x + r)] = src[reflect(x, w)];
        std::fill_n(dst, w, 0.f);
        for (size_t j = 0; j < kernel.size(); ++j)
            for (int x = 0; x < w; ++x) dst[x] += kernel[j] * pad[j + x];
    };
    int next = 0;
    for (int y = 0; y < h; ++y) {
        while (next < h && next <= y + r) horizontal(next++);
        float* dst = result.data() + size_t(y) * w;
        std::fill_n(dst, w, 0.f);
        for (int j = -r; j <= r; ++j) {
            const float* src = scratch.data() + size_t(reflect(y + j, h) % rows) * w;
            const float weight = kernel[size_t(j + r)];
            for (int x = 0; x < w; ++x) dst[x] += weight * src[x];
        }
    }
}

struct Mask {
    double cy = 0, cx = 0;
    int top = 0, bottom = 0, left = 0, right = 0;
    std::vector<size_t> pixels;
};

Mask maskOf(const RoiStat& roi, int w) {
    Mask m;
    m.top = m.left = std::numeric_limits<int>::max();
    m.bottom = m.right = -1;
    double sum = 0;
    for (size_t k = 0; k < roi.xpix.size(); ++k) {
        const int x = roi.xpix[k], y = roi.ypix[k];
        m.top = std::min(m.top, y), m.bottom = std::max(m.bottom, y);
        m.left = std::min(m.left, x), m.right = std::max(m.right, x);
        m.pixels.push_back(size_t(y) * w + x);
        const double weight = roi.lam[k];
        m.cy += weight * y, m.cx += weight * x, sum += weight;
    }
    if (sum > 0) m.cy /= sum, m.cx /= sum;
    std::sort(m.pixels.begin(), m.pixels.end());
    return m;
}

bool duplicates(const Mask& a, const Mask& b, double distance, double overlap) {
    const double dy = a.cy - b.cy, dx = a.cx - b.cx;
    if (dy * dy + dx * dx <= distance * distance) return true;
    if (a.bottom < b.top || b.bottom < a.top || a.right < b.left || b.right < a.left) return false;
    const double needed = overlap * std::min(a.pixels.size(), b.pixels.size());
    size_t common = 0;
    auto x = a.pixels.begin(), y = b.pixels.begin();
    while (x != a.pixels.end() && y != b.pixels.end()) {
        if (*x < *y) ++x;
        else if (*y < *x) ++y;
        else {
            ++x, ++y;
            if (++common >= needed) return true;
        }
    }
    return false;
}

// Centroids and boxes both enter the index because either criterion can accept a duplicate.
class MaskIndex {
    static constexpr int cell = 32;
    std::unordered_map<uint64_t, std::vector<size_t>> cells;
    std::vector<Mask> masks;
    std::vector<size_t> visited;
    size_t generation = 0;

    template<class Fn>
    static void visit(int top, int bottom, int left, int right, Fn fn) {
        for (int y = std::max(0, top) / cell; y <= bottom / cell; ++y)
            for (int x = std::max(0, left) / cell; x <= right / cell; ++x)
                fn((uint64_t(y) << 32) | uint32_t(x));
    }
public:
    size_t size() const { return masks.size(); }
    void insert(Mask mask) {
        auto add = [&](uint64_t key) {
            auto& ids = cells[key];
            if (ids.empty() || ids.back() != masks.size()) ids.push_back(masks.size());
        };
        visit(mask.top, mask.bottom, mask.left, mask.right, add);
        visit(int(mask.cy), int(mask.cy), int(mask.cx), int(mask.cx), add);
        masks.push_back(std::move(mask));
        visited.push_back(0);
    }
    bool matches(const Mask& m, double distance, double overlap) {
        ++generation;
        bool found = false;
        auto check = [&](uint64_t key) {
            auto it = cells.find(key);
            if (found || it == cells.end()) return;
            for (size_t id : it->second) {
                if (visited[id] == generation) continue;
                visited[id] = generation;
                if (duplicates(m, masks[id], distance, overlap)) { found = true; break; }
            }
        };
        visit(int(m.cy - distance), int(m.cy + distance), int(m.cx - distance), int(m.cx + distance), check);
        if (!found) visit(m.top, m.bottom, m.left, m.right, check);
        return found;
    }
};

struct Blob {
    RoiStat roi;
    float peak = 0;
};

bool normalizeDog(std::vector<float>& dog, std::vector<float>& scratch) {
    scratch = dog;
    const float med = percentile(scratch.data(), scratch.data() + scratch.size(), 0.5);
    for (float& v : scratch) v = std::abs(v - med);
    const double mad = 1.4826 * percentile(scratch.data(), scratch.data() + scratch.size(), 0.5);
    if (!(mad > 0)) {
        // A silent background can have a zero MAD while some pixels still respond.
        if (std::none_of(scratch.begin(), scratch.end(), [](float v) { return v > 0; })) return false;
    }
    const double inv = 1.0 / (mad > 0 ? mad : 1e-6);
    for (float& v : dog) v = float((v - med) * inv);
    return true;
}

void findBlobs(const std::vector<float>& dog, int h, int w, int y0, int x0, double threshold, double radius,
               std::vector<Blob>& blobs, std::vector<uint8_t>& seen, std::vector<size_t>& queue) {
    const double area = 3.14159265358979323846 * radius * radius;
    const int minimum = std::max(9, int(0.18 * area)), maximum = std::max(minimum + 20, int(3.0 * area));
    seen.assign(dog.size(), 0);
    for (size_t start = 0; start < dog.size(); ++start) {
        if (seen[start] || dog[start] < threshold) continue;
        queue.assign(1, start);
        seen[start] = 1;
        const auto push = [&](size_t p) {
            if (!seen[p] && dog[p] >= threshold) {
                seen[p] = 1;
                queue.push_back(p);
            }
        };
        int left = w, right = -1, top = h, bottom = -1;
        float peak = dog[start];
        for (size_t i = 0; i < queue.size(); ++i) {
            const size_t p = queue[i];
            const int x = int(p % w), y = int(p / w);
            left = std::min(left, x), right = std::max(right, x);
            top = std::min(top, y), bottom = std::max(bottom, y);
            peak = std::max(peak, dog[p]);
            if (x > 0) push(p - 1);
            if (x + 1 < w) push(p + 1);
            if (y > 0) push(p - w);
            if (y + 1 < h) push(p + w);
        }
        if (queue.size() < size_t(minimum) || queue.size() > size_t(maximum)) continue;
        const int bw = right - left + 1, bh = bottom - top + 1;
        if (std::max(bw, bh) > 2.4 * std::min(bw, bh) || queue.size() < 0.42 * bw * bh) continue;
        Blob blob;
        blob.peak = peak;
        double sum = 0, cy = 0, cx = 0;
        std::sort(queue.begin(), queue.end());
        for (size_t p : queue) {
            const float lam = std::max(0.01f, float(dog[p] - threshold + 0.5));
            const int y = int(p / w) + y0, x = int(p % w) + x0;
            blob.roi.ypix.push_back(y), blob.roi.xpix.push_back(x), blob.roi.lam.push_back(lam);
            sum += lam, cy += double(lam) * y, cx += double(lam) * x;
        }
        for (float& lam : blob.roi.lam) lam = float(lam / sum);
        blob.roi.med[0] = int(std::lround(cy / sum)), blob.roi.med[1] = int(std::lround(cx / sum));
        blobs.push_back(std::move(blob));
    }
}

std::vector<float> localCorrelation(const std::vector<float>& mov, const std::vector<float>& med, int nb, int h, int w,
                                    ThreadPool& pool, const std::atomic<bool>* cancel) {
    const size_t px = size_t(h) * w;
    std::vector<float> vcorr(px);
    constexpr int rows = 8;
    pool.run((h + rows - 1) / rows, [&](int stripe) {
        if (canceled(cancel)) return;
        const int y0 = stripe * rows, end = std::min(y0 + rows, h);
        struct Sums { double a = 0, b = 0, aa = 0, bb = 0, ab = 0; };
        std::vector<Sums> sums(size_t(end - y0) * w);
        std::vector<float> vertical(static_cast<size_t>(w));
        std::vector<float> delta(size_t(3) * w);
        for (int t = 0; t < nb && !canceled(cancel); ++t) {
            const float* frame = mov.data() + size_t(t) * px;
            int nextRow = std::max(0, y0 - 1);
            for (int y = y0; y < end; ++y) {
                const int top = std::max(0, y - 1), bottom = std::min(h - 1, y + 1);
                for (; nextRow <= bottom; ++nextRow) {
                    const size_t offset = size_t(nextRow) * w;
                    float* dst = delta.data() + size_t(nextRow % 3) * w;
                    for (int x = 0; x < w; ++x)
                        dst[x] = core::finiteBits(frame[offset + x]) ? frame[offset + x] - med[offset + x] : 0.f;
                }
                std::fill(vertical.begin(), vertical.end(), 0.f);
                for (int yy = top; yy <= bottom; ++yy) {
                    const float* row = delta.data() + size_t(yy % 3) * w;
                    for (int x = 0; x < w; ++x) vertical[x] += row[x];
                }
                for (int x = 0; x < w; ++x) {
                    const double a = delta[size_t(y % 3) * w + x];
                    double b = vertical[size_t(x)] - a;
                    if (x > 0) b += vertical[size_t(x - 1)];
                    if (x + 1 < w) b += vertical[size_t(x + 1)];
                    // Each pixel has a fixed neighbor count through time. Scaling the sum to a mean cancels in Pearson r.
                    Sums& s = sums[size_t(y - y0) * w + x];
                    s.a += a, s.b += b, s.aa += a * a, s.bb += b * b, s.ab += a * b;
                }
            }
        }
        for (size_t k = 0; k < sums.size(); ++k) {
            const Sums& s = sums[k];
            const double va = s.aa - s.a * s.a / nb, vb = s.bb - s.b * s.b / nb;
            if (va > 0 && vb > 0) vcorr[size_t(y0) * w + k] = float(std::clamp((s.ab - s.a * s.b / nb) / std::sqrt(va * vb), -1.0, 1.0));
        }
    });
    return vcorr;
}

float medianRoiSize(const std::vector<RoiStat>& stat, int RoiStat::*size) {
    std::array<float, 100> values;
    const size_t count = std::min(values.size(), stat.size());
    for (size_t i = 0; i < count; ++i) values[i] = float(stat[i].*size);
    return percentile(values.data(), values.data() + count, 0.5);
}

void updateMergedStats(std::vector<RoiStat>& stat, int w, const std::vector<int>& occupied) {
    const float somaMed = medianRoiSize(stat, &RoiStat::npixSoma);
    const float fullMed = medianRoiSize(stat, &RoiStat::npix);
    for (RoiStat& roi : stat) {
        roi.npixNorm = roi.npixSoma / (somaMed + 1e-10f), roi.npixNormNoCrop = roi.npix / (fullMed + 1e-10f);
        roi.overlap.resize(roi.xpix.size());
        for (size_t k = 0; k < roi.xpix.size(); ++k) roi.overlap[k] = occupied[size_t(roi.ypix[k]) * w + roi.xpix[k]] > 1;
    }
}
}  // namespace

const char* detectMethodName(DetectMethod method) {
    if (method == DetectMethod::CellposeSam) return cellpose::detectorName;
    if (method == DetectMethod::MaxCellposeSam) return "max-cellpose-sam";
    if (method == DetectMethod::Suite2pCellposeSam) return "suite2p-cellpose-sam";
    if (method == DetectMethod::NeoSomaCnn) return "neosoma-cnn";
    if (method == DetectMethod::NeoSomaResidualCnn) return "neosoma-residual-cnn";
    return method == DetectMethod::NeoSoma ? "neosoma" : method == DetectMethod::Lccd ? "lccd" : method == DetectMethod::Hybrid ? "hybrid" : "suite2p";
}

double lccdRadiusPx(const DetectOptions& o) {
    return std::max(2.0, o.lccdRadius > 0 ? o.lccdRadius : 0.25 * (o.diameter[0] + o.diameter[1]));
}

bool makeLccdBlocks(const std::vector<float>& mov, int nb, int h, int w, int threads, LccdBlocks& out,
                    std::string& err, const std::atomic<bool>* cancel) {
    ThreadPool pool(threads);
    return makeLccdBlocks(mov, nb, h, w, pool, out, err, cancel);
}

bool makeLccdBlocks(const std::vector<float>& mov, int nb, int h, int w, ThreadPool& pool, LccdBlocks& out,
                    std::string& err, const std::atomic<bool>* cancel) {
    out = {};
    if (canceled(cancel)) return err = "Canceled", false;
    if (nb < 1 || h < 1 || w < 1 || mov.size() != size_t(nb) * h * w) return err = "LCCD: invalid binned movie", false;
    const size_t px = size_t(h) * w;
    const int len = nb < 6 ? nb : std::clamp(nb / 15, 6, 30), count = 1 + (nb - 1) / len;
    LccdBlocks blocks;
    blocks.height = h, blocks.width = w;
    blocks.maps.assign(size_t(count), std::vector<float>(px));
    blocks.meanImg.resize(px), blocks.maxProj.resize(px);
    std::vector<float> med(px), noise(px);
    static constexpr int columns = 32;
    constexpr int chunkWidth = 8 * columns;
    pool.run(int((px + chunkWidth - 1) / chunkWidth), [&](int chunk) {
        const size_t start = size_t(chunk) * chunkWidth;
        const size_t endPixel = std::min(px, start + chunkWidth);
        std::vector<float> traces(size_t(columns) * nb), work(static_cast<size_t>(nb)), changes(static_cast<size_t>(nb - 1));
        for (size_t begin = start; begin < endPixel && !canceled(cancel); begin += columns) {
            const size_t width = std::min<size_t>(columns, endPixel - begin);
            double sums[columns]{};
            int finiteCounts[columns]{};
            for (int t = 0; t < nb; ++t) {
                const float* values = mov.data() + size_t(t) * px + begin;
                for (size_t j = 0; j < width; ++j) {
                    const float value = values[j];
                    traces[j * nb + t] = value;
                    if (core::finiteBits(value)) {
                        sums[j] += value;
                        ++finiteCounts[j];
                    }
                }
            }
            for (size_t j = 0; j < width && !canceled(cancel); ++j) {
                const size_t p = begin + j;
                float* trace = traces.data() + j * nb;
                const int finite = finiteCounts[j];
                if (finite == nb) std::copy_n(trace, nb, work.data());
                else std::copy_if(trace, trace + nb, work.data(), [](float v) { return core::finiteBits(v); });
                med[p] = percentile(work.data(), work.data() + finite, 0.5);
                blocks.meanImg[p] = finite ? float(sums[j] / finite) : 0.f;
                if (finite == nb) {
                    for (int t = 0; t < nb; ++t) trace[t] -= med[p];
                } else {
                    for (int t = 0; t < nb; ++t) trace[t] = core::finiteBits(trace[t]) ? trace[t] - med[p] : 0.f;
                }
                if (nb > 1) {
                    for (int t = 1; t < nb; ++t) changes[size_t(t - 1)] = trace[t] - trace[t - 1];
                    const float center = percentile(changes.data(), changes.data() + changes.size(), 0.5);
                    for (float& v : changes) v = std::abs(v - center);
                    noise[p] = float(percentile(changes.data(), changes.data() + changes.size(), 0.5) / (0.6745 * std::sqrt(2.0)));
                }
                for (int b = 0; b < count; ++b) {
                    float* first = trace + b * len;
                    blocks.maps[size_t(b)][p] = blockResponse(first, std::min(len, nb - b * len));
                }
            }
        }
    });
    if (canceled(cancel)) return err = "Canceled", false;
    {
        auto work = noise;
        const float floor = percentile(work.data(), work.data() + px, 0.1) + 1e-6f;
        for (size_t p = 0; p < px; ++p) noise[p] = 1.0f / std::max(noise[p], floor);
    }
    std::fill(blocks.maxProj.begin(), blocks.maxProj.end(), -std::numeric_limits<float>::infinity());
    constexpr size_t stripe = 4096;
    pool.run(int((px + stripe - 1) / stripe), [&](int index) {
        const size_t begin = size_t(index) * stripe, end = std::min(px, begin + stripe);
        for (auto& image : blocks.maps)
            for (size_t p = begin; p < end; ++p) {
                image[p] *= noise[p];
                blocks.maxProj[p] = std::max(blocks.maxProj[p], image[p]);
            }
    });
    blocks.vcorr = localCorrelation(mov, med, nb, h, w, pool, cancel);
    if (canceled(cancel)) return err = "Canceled", false;
    out = std::move(blocks);
    return true;
}

bool detectLccdFromBlocks(const LccdBlocks& blocks, int y0, int x0, int h, int w, const DetectOptions& o,
                          DetectOutput& out, std::string& err, const std::atomic<bool>* cancel) {
    return detectLccdFromBlocks(blocks, y0, x0, h, w, o, out, err, cancel, nullptr, nullptr);
}

bool detectLccdFromBlocks(const LccdBlocks& blocks, int y0, int x0, int h, int w, const DetectOptions& o,
                          DetectOutput& out, std::string& err, const std::atomic<bool>* cancel, LccdRadiusMaps* cache, ThreadPool* borrowed) {
    out = {};
    if (canceled(cancel)) return err = "Canceled", false;
    const int ch = blocks.height, cw = blocks.width;
    const size_t px = size_t(ch) * cw;
    if (ch < 1 || cw < 1 || y0 < 0 || x0 < 0 || ch > h - y0 || cw > w - x0 || blocks.maps.empty())
        return err = "LCCD: invalid crop", false;
    if (o.area && o.area->size() != px) return err = "LCCD: the area's mask is not the movie's size", false;
    if (!(o.lccdThreshold > 0) || !core::finiteBits(o.lccdThreshold) ||
        !(o.diameter[0] > 0 && o.diameter[0] <= 200 && o.diameter[1] > 0 && o.diameter[1] <= 200) ||
        !(o.lccdRadius >= 0 && o.lccdRadius <= 100))
        return err = "LCCD: invalid threshold, diameter or radius", false;
    const double radius = lccdRadiusPx(o);
    if (cache && (cache->radius != radius || cache->blocks != &blocks)) *cache = {};
    const bool hit = cache && !cache->maps.empty();
    const auto innerKernel = hit ? std::vector<float>{} : gaussianKernel(std::max(1.2, 0.30 * radius));
    const auto outerKernel = hit ? std::vector<float>{} : gaussianKernel(std::max(3.6, 0.90 * radius));
    LccdRadiusMaps pending;
    if (cache && !hit && blocks.maps.size() <= (128u << 20) / sizeof(float) / px)
        pending.maps.resize(blocks.maps.size());
    std::vector<std::vector<Blob>> candidates(blocks.maps.size());
    const int threads = o.threads > 0 ? o.threads : std::max(1, int(std::thread::hardware_concurrency()));
    const size_t kernelWidth = std::max(innerKernel.size(), outerKernel.size());
    const size_t ringBytes = std::min(size_t(ch), kernelWidth) * cw * sizeof(float);
    const size_t perWorker = px * (sizeof(size_t) + 1 + (hit ? 0 : 2 * sizeof(float))) + ringBytes +
                             (size_t(cw) + kernelWidth) * sizeof(float);
    const int slots = int(std::min({blocks.maps.size(), size_t(threads), std::max<size_t>(1, (256u << 20) / perWorker)}));
    std::optional<ThreadPool> local;
    if (!borrowed) local.emplace(slots);
    auto& pool = borrowed ? *borrowed : *local;
    pool.run(slots, [&](int worker) {
        std::vector<float> inner, surround, scratch, pad;
        std::vector<uint8_t> seen;
        std::vector<size_t> queue;
        queue.reserve(px);
        for (size_t b = size_t(worker); b < blocks.maps.size() && !canceled(cancel); b += slots) {
            if (!hit) {
                inner.resize(px);
                surround.resize(px);
                gaussian(blocks.maps[b], ch, cw, innerKernel, scratch, inner, pad);
                gaussian(blocks.maps[b], ch, cw, outerKernel, scratch, surround, pad);
                for (size_t p = 0; p < px; ++p) inner[p] -= surround[p];
                if (!normalizeDog(inner, surround)) inner.clear();
                if (!pending.maps.empty()) pending.maps[b] = std::move(inner);
            }
            const auto& dog = hit ? cache->maps[b] : pending.maps.empty() ? inner : pending.maps[b];
            if (!dog.empty()) findBlobs(dog, ch, cw, y0, x0, o.lccdThreshold, radius, candidates[b], seen, queue);
        }
    });
    if (canceled(cancel)) return err = "Canceled", false;
    if (!pending.maps.empty()) {
        pending.blocks = &blocks;
        pending.radius = radius;
        *cache = std::move(pending);
    }
    // The mean image too (Hybrid): a blob filter at the cell's scale (inner sigma 0.7 radius, as a Laplacian of Gaussian
    // finds a disc or a ring of that radius at its centre; a ring of GCaMP round a dark nucleus is one blob), thresholded
    // as the activity maps are (robust z of the filtered image)
    if (o.lccdMeanImage && blocks.meanImg.size() == px) {
        const bool cachedMean = cache && cache->hasMeanMap && cache->blocks == &blocks && cache->radius == radius;
        std::vector<float> meanDogBuffer;
        if (!cachedMean) {
            const auto inA = gaussianKernel(std::max(1.2, 0.70 * radius)), outA = gaussianKernel(std::max(2.0, 1.12 * radius));
            std::vector<float> surround(px), scratch, pad;
            meanDogBuffer.resize(px);
            gaussian(blocks.meanImg, ch, cw, inA, scratch, meanDogBuffer, pad);
            gaussian(blocks.meanImg, ch, cw, outA, scratch, surround, pad);
            for (size_t p = 0; p < px; ++p) meanDogBuffer[p] -= surround[p];
            if (!normalizeDog(meanDogBuffer, surround)) meanDogBuffer.clear();
            if (cache && cache->blocks == &blocks && cache->radius == radius) {
                cache->meanMap = meanDogBuffer;
                cache->hasMeanMap = true;
            }
        }
        const auto& meanDog = cachedMean ? cache->meanMap : meanDogBuffer;
        if (!meanDog.empty()) {
            candidates.emplace_back();
            std::vector<uint8_t> seen;
            std::vector<size_t> queue;
            findBlobs(meanDog, ch, cw, y0, x0, o.lccdThreshold, radius, candidates.back(), seen, queue);
        }
    }
    DetectOutput pendingOutput;
    std::vector<Blob> blobs;
    for (auto& block : candidates)
        for (auto& blob : block) blobs.push_back(std::move(blob));
    std::stable_sort(blobs.begin(), blobs.end(), [](const Blob& a, const Blob& b) { return a.peak > b.peak; });
    MaskIndex accepted;
    const double distance = std::max(4.0, 0.70 * radius);
    for (auto& blob : blobs) {
        if (canceled(cancel)) return err = "Canceled", false;
        // (2026-12-10) the area: a candidate whose middle is outside left out before it counts
        if (!inDetectArea(o, blob.roi.med[0] - y0, blob.roi.med[1] - x0, ch, cw)) continue;
        if (int(accepted.size()) >= o.maxRois) break;
        Mask mask = maskOf(blob.roi, w);
        if (accepted.matches(mask, distance, 0.35)) continue;
        accepted.insert(std::move(mask));
        pendingOutput.stat.push_back(std::move(blob.roi));
    }
    pendingOutput.meanImg = blocks.meanImg, pendingOutput.maxProj = blocks.maxProj, pendingOutput.Vcorr = blocks.vcorr;
    pendingOutput.spatscalePix = int(std::lround(2 * radius)), pendingOutput.found = int(pendingOutput.stat.size());
    pendingOutput.limitReached=o.maxRois>0&&pendingOutput.found>=o.maxRois;
    auto statsOptions = o;
    if (o.lccdRadius > 0) statsOptions.diameter[0] = statsOptions.diameter[1] = 2 * radius;
    roiStats(pendingOutput.stat, h, w, statsOptions);
    if (canceled(cancel)) return err = "Canceled", false;
    out = std::move(pendingOutput);
    return true;
}

bool detectLccd(const std::vector<float>& mov, int nb, int ch, int cw, int y0, int x0, int h, int w,
                const DetectOptions& o, DetectOutput& out, std::string& err, const std::atomic<bool>* cancel) {
    LccdBlocks blocks;
    return makeLccdBlocks(mov, nb, ch, cw, o.threads, blocks, err, cancel) &&
           detectLccdFromBlocks(blocks, y0, x0, h, w, o, out, err, cancel);
}

void mergeHybridDetections(DetectOutput& suite, DetectOutput lccd, int h, int w, const DetectOptions& o) {
    const bool limited=suite.limitReached||lccd.limitReached;
    if (suite.stat.empty()) {
        suite = std::move(lccd);
        suite.limitReached=limited||(o.maxRois>0&&int(suite.stat.size())>=o.maxRois);
        return;
    }
    suite.limitReached=limited||(o.maxRois>0&&int(suite.stat.size())>=o.maxRois);
    if (lccd.stat.empty() || int(suite.stat.size()) >= o.maxRois) return;
    MaskIndex accepted;
    std::vector<int> occupied(size_t(h) * w);
    for (const auto& roi : suite.stat) {
        auto mask = maskOf(roi, w);
        for (size_t p : mask.pixels) ++occupied[p];
        accepted.insert(std::move(mask));
    }
    const size_t initial = suite.stat.size();
    const double somaMed = medianRoiSize(suite.stat, &RoiStat::npixSoma);
    const double distance = std::max(4.5, 0.75 * lccdRadiusPx(o));
    for (auto& roi : lccd.stat) {
        if (int(suite.stat.size()) >= o.maxRois) break;
        const double norm = roi.npixSoma / (somaMed + 1e-10);
        if (norm < o.npixNormMin || norm > o.npixNormMax || roi.xpix.empty()) continue;
        Mask mask = maskOf(roi, w);
        if (accepted.matches(mask, distance, 0.40)) continue;
        const auto overlap = std::count_if(mask.pixels.begin(), mask.pixels.end(), [&](size_t p) { return occupied[p] > 0; });
        if (double(overlap) / mask.pixels.size() > o.maxOverlap) continue;
        for (size_t p : mask.pixels) ++occupied[p];
        accepted.insert(std::move(mask));
        suite.stat.push_back(std::move(roi));
    }
    suite.limitReached|=o.maxRois>0&&int(suite.stat.size())>=o.maxRois;
    if (initial != suite.stat.size()) {
        suite.found += int(suite.stat.size() - initial);
        updateMergedStats(suite.stat, w, occupied);
    }
}

bool detectWithMethod(std::vector<float>& mov, int nb, int ch, int cw, int y0, int x0, int h, int w,
                      const DetectOptions& o, DetectOutput& out, std::string& err, const std::atomic<bool>* cancel,
                      const LccdBlocks* originalBlocks, const std::vector<float>* rawNoise) {
    out = {};
    if (canceled(cancel)) return err = "Canceled", false;
    // Not available for the detectors without a CNN: refuse rather than ignore it.
    if (o.cnnMatchDiameter && !usesCnn(o.method))
        return err = "Matching the CNN input to the diameter (cnnMatchDiameter) applies to neoSoma CNN 1.0 Light and Max only", false;
    if (usesCellpose(o.method)) {
        // Cellpose-SAM first: the other detector changes the movie. Then that detector as it runs alone, and its
        // ROIs with Cellpose-SAM's (cellpose/detector.h has the rule).
        cellpose::Candidates candidates;
        if (!cellpose::find(mov, nb, ch, cw, y0, x0, h, w, o, candidates, err, cancel)) return false;
        if (o.method == DetectMethod::CellposeSam) return cellpose::alone(std::move(candidates), o, out), true;
        DetectOptions first = o;
        first.method = firstDetector(o.method);
        DetectOutput joined;
        if (!detectWithMethod(mov, nb, ch, cw, y0, x0, h, w, first, joined, err, cancel, nullptr, rawNoise)) return false;
        cellpose::join(joined, std::move(candidates), detectMethodName(first.method), h, w, o);
        if (canceled(cancel)) return err = "Canceled", false;
        out = std::move(joined);
        return true;
    }
    DetectOutput pending;
    if (o.method == DetectMethod::Suite2p) {
        if (!detect(mov, nb, ch, cw, y0, x0, h, w, o, pending, err, cancel, rawNoise)) return false;
        if (canceled(cancel)) return err = "Canceled", false;
        out = std::move(pending);
        return true;
    }
    if (o.method == DetectMethod::Lccd) return detectLccd(mov, nb, ch, cw, y0, x0, h, w, o, out, err, cancel);
    if (o.method == DetectMethod::NeoSomaCnn)
        return cnn::detect(mov, nb, ch, cw, y0, x0, h, w, o, out, err, cancel);
    if (o.method == DetectMethod::NeoSomaResidualCnn)
        return cnn::residual::detect(mov, nb, ch, cw, y0, x0, h, w, o, out, err, cancel);
    if (o.method == DetectMethod::NeoSoma) {
        // Release each set of evidence maps before preparing the next diameter.
        const auto run = [&](const DetectOptions& opts, DetectOutput& result) {
            SomaSearch search;
            return search.prepare(mov, nb, ch, cw, opts, err, cancel) &&
                   search.detect(mov, y0, x0, h, w, opts.somaThreshold, result, err, cancel);
        };
        if (!run(o, pending)) return false;
        if (o.somaMultiScale && !pending.limitReached) {
            soma::ScalePasses passes;
            for (size_t k = 0; k < passes.size(); ++k) {
                DetectOptions scaled = o;
                // Charge the shared limit in appendScales after removing duplicates.
                scaled.maxRois = std::numeric_limits<int>::max();
                const double factor = 1. + soma::diameterOffsets[k] / 100.;
                for (auto& d : scaled.diameter) d *= factor;
                if (scaled.diameter[0] > 200 || scaled.diameter[1] > 200) continue;
                DetectOutput side;
                if (!run(scaled, side)) return false;
                passes[k] = std::move(side.stat);
            }
            if (!soma::appendScales(pending, passes, ch, cw, y0, x0, o, err, cancel)) return false;
        }
        if (canceled(cancel)) return err = "Canceled", false;
        out = std::move(pending);
        return true;
    }
    LccdBlocks blocks;
    DetectOptions hybrid = o;
    hybrid.lccdMeanImage = true;  // (the cell bodies seen in the mean image as well)
    if (!originalBlocks) {
        if (!makeLccdBlocks(mov, nb, ch, cw, o.threads, blocks, err, cancel)) return false;
        originalBlocks = &blocks;
    }
    DetectOutput lccd;
    if (!detect(mov, nb, ch, cw, y0, x0, h, w, o, pending, err, cancel, rawNoise) ||
        !detectLccdFromBlocks(*originalBlocks, y0, x0, h, w, hybrid, lccd, err, cancel)) return false;
    if (canceled(cancel)) return err = "Canceled", false;
    mergeHybridDetections(pending, std::move(lccd), h, w, o);
    if (canceled(cancel)) return err = "Canceled", false;
    out = std::move(pending);
    return true;
}

}  // namespace neo2p
