// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "umap.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>

#include "linalg.h"  // topEigen (the layout's start: the first two principal components)
#include "umappp/umappp.hpp"

namespace neo2p::umap {

namespace {
// The neighbours of the last points searched, kept: what they are of (a key), the list
std::mutex gKept;
uint64_t gKeptKey = 0;
knncolle::NeighborList<int, float> gKeptList;

double since(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
}  // namespace

bool embed2d(const std::vector<double>& data, int n, int d, int threads, int neighbours, double minDist, std::vector<double>& xy, std::string& err,
             std::atomic<int>* progress, double* seconds) {
    if (progress) progress->store(0);
    if (seconds) seconds[0] = seconds[1] = 0;
    xy.clear();
    if (d < 2) return err = "UMAP needs two measures or more", false;
    if (n < 30) return err = "UMAP needs 30 ROIs or more", false;
    if (data.size() < size_t(n) * size_t(d)) return err = "UMAP: the data are short", false;
    try {
        const int nt = threads > 0 ? threads : int(std::max(1u, std::thread::hardware_concurrency()));
        const int k = std::clamp(neighbours, 2, n - 1);
        std::vector<float> f(size_t(n) * size_t(d));
        for (size_t i = 0; i < f.size(); ++i) f[i] = float(data[i]);
        // The neighbours: an exact search (a vantage-point tree, Euclidean; each observation a column of d values, as
        // knncolle takes them), or the list kept when it is of these points and this many neighbours
        uint64_t key = 1469598103934665603ull;  // FNV-1a
        {
            const int32_t head[3] = {int32_t(n), int32_t(d), int32_t(k)};
            const auto mix = [&](const void* p, size_t bytes) {
                const unsigned char* c = static_cast<const unsigned char*>(p);
                for (size_t i = 0; i < bytes; ++i) key = (key ^ c[i]) * 1099511628211ull;
            };
            mix(head, sizeof(head));
            mix(f.data(), f.size() * sizeof(float));
        }
        knncolle::NeighborList<int, float> nb;
        {
            std::lock_guard<std::mutex> lk(gKept);
            if (gKeptKey == key && int(gKeptList.size()) == n) nb = gKeptList;
        }
        if (nb.empty()) {
            const auto t0 = std::chrono::steady_clock::now();
            knncolle::VptreeBuilder<int, float, float> builder(std::make_shared<knncolle::EuclideanDistance<float, float>>());
            const auto index = builder.build_unique(knncolle::SimpleMatrix<int, float>(std::size_t(d), n, f.data()));
            nb = knncolle::find_nearest_neighbors(*index, k, nt);
            if (seconds) seconds[0] = since(t0);
            std::lock_guard<std::mutex> lk(gKept);
            gKeptKey = key, gKeptList = nb;
        }
        const auto t1 = std::chrono::steady_clock::now();
        umappp::Options opt;
        opt.num_threads = nt;
        opt.num_threads_spectral = nt;
        // The layout's epochs on one thread: umappp's parallel layout (the same result) was no faster here. Measured
        // 2026-11-30, 3982 ROIs of 15 measures, 200 epochs, i9-10980XE: 1.59 s on 1 thread, 1.66 / 1.64 / 1.61 s on 4 / 8 /
        // 16, 2.78 s on 36.
        opt.num_threads_optimize = 1;
        opt.min_dist = std::clamp(minDist, 0.0, 0.99);
        std::vector<float> e(size_t(n) * 2, 0.f);
        // The start: the points' first two principal components, the larger of them to 10 either way (as umappp scales
        // its spectral start); then 200 epochs. When they cannot be had: umappp's spectral start and its own count of epochs.
        bool started = false;
        {
            std::vector<double> mean(size_t(d), 0.0), A(size_t(d) * d, 0.0), U(size_t(d) * 2, 0.0), w(2, 0.0);
            for (int i = 0; i < n; ++i)
                for (int a = 0; a < d; ++a) mean[size_t(a)] += data[size_t(i) * d + a];
            for (double& m : mean) m /= n;
            std::vector<double> c(static_cast<size_t>(d));
            for (int i = 0; i < n; ++i) {
                for (int a = 0; a < d; ++a) c[size_t(a)] = data[size_t(i) * d + a] - mean[size_t(a)];
                for (int a = 0; a < d; ++a)
                    for (int b = a; b < d; ++b) A[size_t(a) * d + b] += c[size_t(a)] * c[size_t(b)];
            }
            for (int a = 0; a < d; ++a)
                for (int b = a; b < d; ++b) A[size_t(b) * d + a] = A[size_t(a) * d + b] /= n;
            if (neo2p::la::topEigen(A.data(), d, 2, U.data(), w.data()) == 2 && w[1] > 0 && w[0] > 0) {  // (ascending: column 1 the largest)
                double most = 0;
                for (int i = 0; i < n; ++i) {
                    double p1 = 0, p2 = 0;
                    for (int a = 0; a < d; ++a) {
                        const double v = data[size_t(i) * d + a] - mean[size_t(a)];
                        p1 += U[size_t(a) * 2 + 1] * v, p2 += U[size_t(a) * 2 + 0] * v;
                    }
                    e[size_t(i) * 2] = float(p1), e[size_t(i) * 2 + 1] = float(p2);
                    most = std::max({most, std::fabs(p1), std::fabs(p2)});
                }
                if (most > 0 && std::isfinite(most)) {
                    for (float& v : e) v = float(v * 10.0 / most);
                    started = true;
                }
            }
        }
        if (started) opt.initialize_method = umappp::InitializeMethod::NONE, opt.num_epochs = 200;
        else std::fill(e.begin(), e.end(), 0.f);
        auto status = umappp::initialize(std::move(nb), std::size_t(2), e.data(), opt);
        // The layout's epochs a few at a time, so that the window can show how far it is
        const int total = status.num_epochs(), step = std::max(1, total / 50);
        for (int ep = status.epoch(); ep < total;) {
            ep = std::min(total, ep + step);
            status.run(e.data(), ep);
            if (progress) progress->store(std::clamp(int(1000.0 * ep / std::max(1, total)), 1, 1000));
        }
        if (seconds) seconds[1] = since(t1);
        xy.assign(size_t(n) * 2, 0.0);
        for (size_t i = 0; i < xy.size(); ++i) {
            if (!std::isfinite(e[i])) return err = "UMAP gave no finite layout", xy.clear(), false;
            xy[i] = e[i];
        }
        return true;
    } catch (const std::exception& ex) {
        return err = std::string("UMAP: ") + ex.what(), xy.clear(), false;
    } catch (...) {
        return err = "UMAP failed", xy.clear(), false;
    }
}

}  // namespace neo2p::umap
