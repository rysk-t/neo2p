// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "cell_size.h"
#include "finite_bits.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <mutex>
#include <new>
#include <thread>

namespace neo2p {

// A Gaussian of sigma (sx, sy px) over img (W x H), edges repeated (separable, +-3 sigma).
// Row-padded horizontal pass and row-major vertical pass avoid inner-loop clamping and strided column loads.
static void gauss2Into(const std::vector<float>& img, int W, int H, double sx, double sy,
                       std::vector<float>& tmp, std::vector<float>& padded, std::vector<float>& out) {
    auto kernel = [](double s) {
        std::vector<float> k;
        const int r = std::max(1, int(std::ceil(3 * s)));
        double sum = 0;
        k.reserve(size_t(2 * r + 1));
        for (int i = -r; i <= r; ++i) k.push_back(float(std::exp(-0.5 * i * i / (s * s)))), sum += k.back();
        for (float& v : k) v = float(v / sum);
        return k;
    };
    const std::vector<float> kx = kernel(sx), ky = kernel(sy);
    const int rx = int(kx.size() / 2), ry = int(ky.size() / 2);
    const size_t px = img.size();
    tmp.resize(px);
    out.resize(px);
    padded.resize(size_t(W) + size_t(2 * rx));
    for (int y = 0; y < H; ++y) {
        const float* src = img.data() + size_t(y) * W;
        std::fill_n(padded.data(), rx, src[0]);
        std::copy_n(src, W, padded.data() + rx);
        std::fill_n(padded.data() + rx + W, rx, src[W - 1]);
        float* dst = tmp.data() + size_t(y) * W;
        std::fill_n(dst, W, 0.f);
        for (int j = 0; j < int(kx.size()); ++j) {
            const float w = kx[size_t(j)];
            const float* p = padded.data() + j;
            for (int x = 0; x < W; ++x) dst[x] += w * p[x];
        }
    }
    for (int y = 0; y < H; ++y) {
        float* dst = out.data() + size_t(y) * W;
        std::fill_n(dst, W, 0.f);
        for (int i = -ry; i <= ry; ++i) {
            const float w = ky[size_t(i + ry)];
            const float* src = tmp.data() + size_t(std::clamp(y + i, 0, H - 1)) * W;
            for (int x = 0; x < W; ++x) dst[x] += w * src[x];
        }
    }
}

bool estimateDiameter(const std::vector<float>& img0, int W, int H, double ux, double uy, SizeEstimate& out) {
    out = SizeEstimate{};
    if (W < 16 || H < 16 || img0.size() != size_t(W) * H) return false;
    std::vector<float> img = img0;
    // Prefix counts let each scale exclude responses whose Gaussian footprint crosses a hole.
    const size_t stride = size_t(W) + 1;
    std::vector<size_t> missing;
    if (std::any_of(img.begin(), img.end(), [](float v) { return !core::finiteBits(v); })) {
        missing.resize(stride * (size_t(H) + 1));
        for (int y = 0; y < H; ++y) {
            size_t row = 0;
            for (int x = 0; x < W; ++x) {
                float& v = img[size_t(y) * W + x];
                if (!core::finiteBits(v)) { ++row; v = 0; }
                missing[(y + 1) * stride + x + 1] = missing[y * stride + x + 1] + row;
            }
        }
    }
    // sigma 1 .. 12 um by 10 %: each scale's difference of Gaussians (sigma and 1.6 sigma; bright blobs positive)
    std::vector<double> sig;
    for (double s = 1; s <= 12; s *= 1.1) sig.push_back(s);
    const size_t px = img.size();
    const size_t nSig = sig.size();
    // Each scale's noise: the spread (MAD) of its differences over the image, the cells being few of its pixels (2026-11-01:
    // with fewer than 200 cells the strongest 200 peaks took noise's, small, and the estimate fell short).
    std::vector<float> noise(nSig, 0.f);
    // Cap worker count by memory budget (~24 B/px per worker: best, at, tmp, g1, g2, dk) and pre-allocate buffers on the
    // caller thread so large images (e.g. 2048x2048) stay within the sequential memory envelope and never terminate on OOM.
    constexpr size_t kMemBudget = size_t(128) << 20;
    const size_t perWorkerBytes = std::max<size_t>(1, px * (5 * sizeof(float) + sizeof(int)));
    const size_t hw = std::max<size_t>(1, std::thread::hardware_concurrency());
    const size_t budgetThreads = std::max<size_t>(1, kMemBudget / perWorkerBytes);
    size_t nThreads = std::min({hw, nSig, budgetThreads});
    struct WorkerBuf {
        std::vector<float> best, tmp, padded, g1, g2, dk;
        std::vector<int> at;
    };
    std::vector<WorkerBuf> bufs;
    const auto allocBufs = [&](size_t count) {
        bufs.clear();
        bufs.resize(count);
        for (size_t i = 0; i < count; ++i) {
            bufs[i].best.assign(px, -1e30f);
            bufs[i].at.assign(px, 0);
            bufs[i].tmp.resize(px);
            bufs[i].g1.resize(px);
            bufs[i].g2.resize(px);
            bufs[i].dk.resize(px);
        }
    };
    if (nThreads > 1) {
        try {
            allocBufs(nThreads);
        } catch (const std::bad_alloc&) {
            nThreads = 1;
            allocBufs(1);
        }
    } else {
        allocBufs(1);
    }
    std::atomic<size_t> nextScale{0};
    std::mutex errMu;
    std::exception_ptr workerErr;
    auto worker = [&](size_t tid) {
        try {
            WorkerBuf& wb = bufs[tid];
            float* b = wb.best.data();
            int* a = wb.at.data();
            for (size_t k; (k = nextScale++) < nSig;) {
                gauss2Into(img, W, H, sig[k] / ux, sig[k] / uy, wb.tmp, wb.padded, wb.g1);
                gauss2Into(img, W, H, 1.6 * sig[k] / ux, 1.6 * sig[k] / uy, wb.tmp, wb.padded, wb.g2);
                const int rx = std::max(1, int(std::ceil(3 * (1.6 * sig[k] / ux))));
                const int ry = std::max(1, int(std::ceil(3 * (1.6 * sig[k] / uy))));
                size_t count = 0;
                for (size_t i = 0; i < px; ++i) {
                    if (!missing.empty()) {
                        const int x = int(i % W), y = int(i / W);
                        const int x0 = std::max(0, x-rx), x1 = std::min(W, x+rx+1);
                        const size_t top = size_t(std::max(0, y-ry)) * stride;
                        const size_t bottom = size_t(std::min(H, y+ry+1)) * stride;
                        if (missing[bottom+x1]-missing[bottom+x0] != missing[top+x1]-missing[top+x0]) continue;
                    }
                    const float d = wb.g1[i] - wb.g2[i];
                    wb.dk[count++] = d;
                    if (d > b[i] || (d == b[i] && int(k) < a[i])) b[i] = d, a[i] = int(k);
                }
                if (!count) continue;
                auto mid = wb.dk.begin() + count / 2, end = wb.dk.begin() + count;
                std::nth_element(wb.dk.begin(), mid, end);
                const float med = *mid;
                for (size_t j = 0; j < count; ++j) wb.dk[j] = std::fabs(wb.dk[j] - med);
                std::nth_element(wb.dk.begin(), mid, end);
                noise[k] = 1.4826f * *mid;
            }
        } catch (...) {
            std::lock_guard<std::mutex> lk(errMu);
            if (!workerErr) workerErr = std::current_exception();
            nextScale.store(nSig);
        }
    };
    struct ThreadGuard {
        std::vector<std::thread> th;
        ~ThreadGuard() {
            for (std::thread& t : th)
                if (t.joinable()) t.join();
        }
    };
    size_t started = 1;
    {
        ThreadGuard guard;
        if (nThreads > 1) {
            try {
                guard.th.reserve(nThreads - 1);
                for (size_t t = 1; t < nThreads; ++t) {
                    guard.th.emplace_back(worker, t);
                    ++started;
                }
            } catch (...) {
                // Fewer workers started (e.g. thread limit); calling thread and started workers finish remaining scales.
            }
        }
        worker(0);
    }
    if (workerErr) std::rethrow_exception(workerErr);
    std::vector<float> best = std::move(bufs[0].best);
    std::vector<int> at = std::move(bufs[0].at);
    for (size_t t = 1; t < started; ++t) {
        const float* b = bufs[t].best.data();
        const int* a = bufs[t].at.data();
        for (size_t i = 0; i < px; ++i)
            if (b[i] > best[i] || (b[i] == best[i] && a[i] < at[i])) best[i] = b[i], at[i] = a[i];
    }
    // The peaks: the largest within its scale's sigma (as a box), away from the edges.
    struct Peak {
        float v;
        int k;
    };
    std::vector<Peak> peaks;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const size_t i = size_t(y) * W + x;
            const float v = best[i];
            if (!(v > 4 * noise[size_t(at[i])])) continue;  // over 4 SD of its scale's noise
            const double s = sig[size_t(at[i])];
            const int rx = std::max(1, int(std::lround(s / ux))), ry = std::max(1, int(std::lround(s / uy)));
            if (x < rx + 2 || y < ry + 2 || x >= W - rx - 2 || y >= H - ry - 2) continue;
            bool top = true;
            for (int dy = -ry; dy <= ry && top; ++dy)
                for (int dx = -rx; dx <= rx && top; ++dx)
                    if ((dx || dy) && best[size_t(y + dy) * W + size_t(x + dx)] > v) top = false;
            if (top) peaks.push_back({v, at[i]});
        }
    if (peaks.size() < 10) return false;
    std::sort(peaks.begin(), peaks.end(), [](const Peak& a, const Peak& b) { return a.v > b.v; });
    if (peaks.size() > 200) peaks.resize(200);
    // Weak peaks left out: under 0.4 of the 20th strongest (2026-11-01: a hard-edged cell's rim gives many small-scale peaks
    // of about a third of its centre's; with few cells they took the median down to a third of the size).
    const float floor = 0.4f * peaks[std::min<size_t>(19, peaks.size() - 1)].v;
    while (!peaks.empty() && peaks.back().v < floor) peaks.pop_back();
    if (peaks.size() < 10) return false;
    std::vector<double> d;
    // A blob's diameter 2 sqrt(2) times its scale; a difference of Gaussians sigma and 1.6 sigma acts as a Laplacian of
    // Gaussian of sqrt(1.6) sigma (2026-11-01: without it, discs and Gaussian blobs came out 0.76 - 0.83 of their size).
    const double kScale = std::sqrt(1.6);
    for (const Peak& q : peaks) d.push_back(2 * std::sqrt(2.0) * kScale * sig[size_t(q.k)]);
    std::sort(d.begin(), d.end());
    out.blobs = int(d.size());
    out.diameterUm = d[d.size() / 2], out.q25Um = d[d.size() / 4], out.q75Um = d[d.size() * 3 / 4];
    return true;
}

AutoSettings autoSettings(double dUm, double uy, double ux) {
    AutoSettings a;
    a.diameterUm = dUm;
    a.diameterPx[0] = std::max(1.0, std::round(dUm / std::max(1e-9, uy)));
    a.diameterPx[1] = std::max(1.0, std::round(dUm / std::max(1e-9, ux)));
    const double px = std::sqrt(a.diameterPx[0] * a.diameterPx[1]);
    a.spatialScale = std::clamp(int(std::lround(std::log2(std::max(1.0, px / 3)))), 1, 4);
    a.minDiameterUm = std::round(dUm * 0.5 * 2) / 2;  // to 0.5 um
    a.spatialHpDetect = std::max(4, int(std::lround(2 * px)));
    return a;
}

double medianTrusted(const std::vector<SizeEstimate>& per) {
    std::vector<double> d;
    for (const SizeEstimate& e : per)
        if (e.blobs > 0 && sizeTrusted(e)) d.push_back(e.diameterUm);
    if (d.empty()) return 0;
    std::sort(d.begin(), d.end());
    return d[d.size() / 2];
}

}  // namespace neo2p
