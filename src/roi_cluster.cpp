// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "roi_cluster.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>

#ifdef NEO2P_ACCELERATE
#include <mkl_cblas.h>
#include <mkl_lapacke.h>
#else
#include "linalg.h"
#endif

namespace neo2p::cluster {
namespace {

bool stopped(const std::atomic<bool>* c) { return c && c->load(std::memory_order_relaxed); }

// The rows z-scored over at most 1000 time bins, then their first principal components (rows x dims, scaled by the
// singular values). used: the rows with a finite value.
bool embed(const std::vector<float>& values, int R, int T, std::vector<double>& E, int& dims, std::vector<char>& used,
           std::string& err, const std::atomic<bool>* cancel) {
    if (R < 2 || T < 2 || values.size() < size_t(R) * size_t(T)) return err = "Cluster map: needs at least 2 rows and 2 time points", false;
    const int B = std::min(T, 1000);
    std::vector<double> X(size_t(R) * B, 0.0);
    used.assign(size_t(R), 0);
    for (int r = 0; r < R; ++r) {
        const float* v = values.data() + size_t(r) * T;
        double* x = X.data() + size_t(r) * B;
        for (int b = 0; b < B; ++b) {
            const int t0 = int(int64_t(b) * T / B), t1 = int(int64_t(b + 1) * T / B);
            double s = 0;
            int n = 0;
            for (int t = t0; t < t1; ++t)
                if (std::isfinite(v[t])) s += v[t], ++n;
            x[b] = n ? s / n : std::numeric_limits<double>::quiet_NaN();
        }
        double s = 0, q = 0;
        int n = 0;
        for (int b = 0; b < B; ++b)
            if (std::isfinite(x[b])) s += x[b], q += x[b] * x[b], ++n;
        if (!n) {
            std::fill(x, x + B, 0.0);
            continue;
        }
        used[size_t(r)] = 1;
        const double m = s / n, sd = std::sqrt(std::max(0.0, q / n - m * m));
        for (int b = 0; b < B; ++b) x[b] = std::isfinite(x[b]) && sd > 0 ? (x[b] - m) / sd : 0.0;
    }
    if (stopped(cancel)) return err = "Canceled", false;
    // The smaller of rows x rows and bins x bins: its top eigenvectors give the components.
    const bool byRows = R <= B;
    const int n = byRows ? R : B;
    dims = std::max(1, std::min({32, n - 1, std::min(R, B)}));
    std::vector<double> G(size_t(n) * n), U(size_t(n) * dims), w(static_cast<size_t>(n));
#ifdef NEO2P_ACCELERATE
    // X is R x B in both cases. Use X^T X directly for tall inputs, without a second copy of X.
    cblas_dsyrk(CblasRowMajor, CblasUpper, byRows ? CblasNoTrans : CblasTrans, n, byRows ? B : R,
                1.0, X.data(), B, 0.0, G.data(), n);
    if (stopped(cancel)) return err = "Canceled", false;
    lapack_int found = 0;
    std::vector<lapack_int> support(size_t(2) * dims);
    const auto info = LAPACKE_dsyevr(LAPACK_ROW_MAJOR, 'V', 'I', 'U', n, G.data(), n, 0, 0, n - dims + 1, n, 0.0,
                                     &found, w.data(), U.data(), dims, support.data());
    if (stopped(cancel)) return err = "Canceled", false;
    if (info != 0 || found != dims) return err = "Cluster map: eigenvectors failed", false;
#else
    if (byRows) la::gram(X.data(), R, B, G.data());
    else {
        std::vector<double> Xt(size_t(B) * R);
        for (int r = 0; r < R; ++r)
            for (int b = 0; b < B; ++b) Xt[size_t(b) * R + r] = X[size_t(r) * B + b];
        la::gram(Xt.data(), B, R, G.data());
    }
    if (stopped(cancel)) return err = "Canceled", false;
    if (la::topEigen(G.data(), n, dims, U.data(), w.data(), cancel) != dims) return err = stopped(cancel) ? "Canceled" : "Cluster map: eigenvectors failed", false;
#endif
    E.assign(size_t(R) * dims, 0.0);
    if (byRows) {  // E = U sqrt(lambda)
        for (int j = 0; j < dims; ++j) {
            const double s = std::sqrt(std::max(0.0, w[size_t(j)]));
            for (int r = 0; r < R; ++r) E[size_t(r) * dims + j] = U[size_t(r) * dims + j] * s;
        }
    } else {  // E = X V
#ifdef NEO2P_ACCELERATE
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, R, dims, B, 1.0, X.data(), B, U.data(), dims, 0.0, E.data(), dims);
#else
        for (int j = 0; j < dims; ++j)
            for (int r = 0; r < R; ++r) {
                double s = 0;
                for (int b = 0; b < B; ++b) s += X[size_t(r) * B + b] * U[size_t(b) * dims + j];
                E[size_t(r) * dims + j] = s;
            }
#endif
    }
    return true;
}

double dist2(const double* a, const double* b, int d) {
    double s = 0;
    for (int j = 0; j < d; ++j) s += (a[j] - b[j]) * (a[j] - b[j]);
    return s;
}

// k-means on the used rows of E (rows x d): labels, centroids (K x d). The best of `starts` k-means++ starts.
bool lloyd(const std::vector<double>& E, int R, int d, const std::vector<char>& used, int K, std::vector<int>& label,
           std::vector<double>& C, std::string& err, const std::atomic<bool>* cancel) {
    std::vector<int> idx;
    for (int r = 0; r < R; ++r)
        if (used[size_t(r)]) idx.push_back(r);
    const int N = int(idx.size());
    if (N < K) return err = "Cluster map: fewer usable rows than clusters", false;
    std::mt19937 rng(12345);
    double best = std::numeric_limits<double>::infinity();
    std::vector<int> lab(static_cast<size_t>(N)), bestLab;
    std::vector<double> c(size_t(K) * d), bestC, dmin(static_cast<size_t>(N));
    for (int start = 0; start < 5; ++start) {
        // k-means++
        std::uniform_int_distribution<int> first(0, N - 1);
        const int f = first(rng);
        std::copy_n(&E[size_t(idx[size_t(f)]) * d], d, c.begin());
        for (int i = 0; i < N; ++i) dmin[size_t(i)] = dist2(&E[size_t(idx[size_t(i)]) * d], c.data(), d);
        for (int k = 1; k < K; ++k) {
            const double total = std::accumulate(dmin.begin(), dmin.end(), 0.0);
            int pick = 0;
            if (total > 0) {
                double u = std::uniform_real_distribution<double>(0, total)(rng);
                for (pick = 0; pick < N - 1 && (u -= dmin[size_t(pick)]) > 0; ++pick) {}
            } else pick = k % N;
            std::copy_n(&E[size_t(idx[size_t(pick)]) * d], d, c.begin() + size_t(k) * d);
            for (int i = 0; i < N; ++i)
                dmin[size_t(i)] = std::min(dmin[size_t(i)], dist2(&E[size_t(idx[size_t(i)]) * d], &c[size_t(k) * d], d));
        }
        // Lloyd's iterations
        double inertia = 0;
        for (int it = 0; it < 100; ++it) {
            if (stopped(cancel)) return err = "Canceled", false;
            bool changed = it == 0;
            inertia = 0;
            for (int i = 0; i < N; ++i) {
                const double* e = &E[size_t(idx[size_t(i)]) * d];
                int bk = 0;
                double bd = dist2(e, c.data(), d);
                for (int k = 1; k < K; ++k) {
                    const double dd = dist2(e, &c[size_t(k) * d], d);
                    if (dd < bd) bd = dd, bk = k;
                }
                if (lab[size_t(i)] != bk) changed = true;
                lab[size_t(i)] = bk, inertia += bd;
            }
            if (!changed) break;
            std::vector<double> sum(size_t(K) * d, 0.0);
            std::vector<int> cnt(size_t(K), 0);
            for (int i = 0; i < N; ++i) {
                const double* e = &E[size_t(idx[size_t(i)]) * d];
                for (int j = 0; j < d; ++j) sum[size_t(lab[size_t(i)]) * d + j] += e[j];
                ++cnt[size_t(lab[size_t(i)])];
            }
            for (int k = 0; k < K; ++k) {
                if (cnt[size_t(k)]) {
                    for (int j = 0; j < d; ++j) c[size_t(k) * d + j] = sum[size_t(k) * d + j] / cnt[size_t(k)];
                } else {  // an empty cluster takes the row farthest from its centroid
                    int far = 0;
                    double fd = -1;
                    for (int i = 0; i < N; ++i) {
                        const double dd = dist2(&E[size_t(idx[size_t(i)]) * d], &c[size_t(lab[size_t(i)]) * d], d);
                        if (dd > fd) fd = dd, far = i;
                    }
                    std::copy_n(&E[size_t(idx[size_t(far)]) * d], d, c.begin() + size_t(k) * d);
                }
            }
        }
        if (inertia < best) best = inertia, bestLab = lab, bestC = c;
    }
    label.assign(size_t(R), -1);
    for (int i = 0; i < N; ++i) label[size_t(idx[size_t(i)])] = bestLab[size_t(i)];
    C = bestC;
    return true;
}

// The labels renumbered by `rank` (old -> new) and the centroids reordered alike
void renumber(std::vector<int>& label, const std::vector<int>& rank) {
    for (int& l : label)
        if (l >= 0) l = rank[size_t(l)];
}

}  // namespace

bool kmeans(const std::vector<float>& values, int R, int T, int K, Result& out, std::string& err, const std::atomic<bool>* cancel) {
    out = {};
    if (K < 2 || K > R) return err = "Cluster map: clusters must be 2 .. the number of rows", false;
    std::vector<double> E, C;
    std::vector<char> used;
    int d = 0;
    if (!embed(values, R, T, E, d, used, err, cancel) || !lloyd(E, R, d, used, K, out.label, C, err, cancel)) return false;
    std::vector<int> size(size_t(K), 0), order(static_cast<size_t>(K)), rank(static_cast<size_t>(K));
    for (int l : out.label)
        if (l >= 0) ++size[size_t(l)];
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return size[size_t(a)] > size[size_t(b)]; });
    for (int k = 0; k < K; ++k) rank[size_t(order[size_t(k)])] = k;
    renumber(out.label, rank);
    out.clusters = K, out.dims = d;
    out.position.assign(size_t(R), std::numeric_limits<float>::quiet_NaN());
    for (int r = 0; r < R; ++r)
        if (out.label[size_t(r)] >= 0) out.position[size_t(r)] = float(out.label[size_t(r)]) / float(K - 1);
    return true;
}

bool rastermapStyle(const std::vector<float>& values, int R, int T, int K, Result& out, std::string& err, const std::atomic<bool>* cancel) {
    out = {};
    if (K < 2 || K > R) return err = "Cluster map: clusters must be 2 .. the number of rows", false;
    std::vector<double> E, C;
    std::vector<char> used;
    int d = 0;
    if (!embed(values, R, T, E, d, used, err, cancel) || !lloyd(E, R, d, used, K, out.label, C, err, cancel)) return false;
    // the centroids' cosine similarity
    std::vector<double> S(size_t(K) * K, 0.0), norm(size_t(K), 0.0);
    for (int a = 0; a < K; ++a) {
        double s = 0;
        for (int j = 0; j < d; ++j) s += C[size_t(a) * d + j] * C[size_t(a) * d + j];
        norm[size_t(a)] = std::sqrt(s);
    }
    for (int a = 0; a < K; ++a)
        for (int b = 0; b < K; ++b) {
            double s = 0;
            for (int j = 0; j < d; ++j) s += C[size_t(a) * d + j] * C[size_t(b) * d + j];
            S[size_t(a) * K + b] = norm[size_t(a)] > 0 && norm[size_t(b)] > 0 ? s / (norm[size_t(a)] * norm[size_t(b)]) : 0.0;
        }
    const auto cost = [&](int a, int b) { return 1.0 - S[size_t(a) * K + b]; };
    // a greedy chain: the most alike pair, then the closest of the rest added at whichever end it suits
    int a0 = 0, b0 = 1;
    for (int a = 0; a < K; ++a)
        for (int b = a + 1; b < K; ++b)
            if (cost(a, b) < cost(a0, b0)) a0 = a, b0 = b;
    std::vector<int> path{a0, b0};
    std::vector<char> on(size_t(K), 0);
    on[size_t(a0)] = on[size_t(b0)] = 1;
    while (int(path.size()) < K) {
        int best = -1;
        bool front = false;
        double bc = std::numeric_limits<double>::infinity();
        for (int k = 0; k < K; ++k) {
            if (on[size_t(k)]) continue;
            if (cost(k, path.front()) < bc) bc = cost(k, path.front()), best = k, front = true;
            if (cost(path.back(), k) < bc) bc = cost(path.back(), k), best = k, front = false;
        }
        if (front) path.insert(path.begin(), best);
        else path.push_back(best);
        on[size_t(best)] = 1;
    }
    // 2-opt on the open path
    for (bool better = true; better;) {
        better = false;
        if (stopped(cancel)) return err = "Canceled", false;
        for (int i = 0; i + 1 < K; ++i)
            for (int j = i + 1; j < K; ++j) {
                const double before = (i > 0 ? cost(path[size_t(i - 1)], path[size_t(i)]) : 0) + (j + 1 < K ? cost(path[size_t(j)], path[size_t(j + 1)]) : 0);
                const double after = (i > 0 ? cost(path[size_t(i - 1)], path[size_t(j)]) : 0) + (j + 1 < K ? cost(path[size_t(i)], path[size_t(j + 1)]) : 0);
                if (after + 1e-12 < before) std::reverse(path.begin() + i, path.begin() + j + 1), better = true;
            }
    }
    std::vector<int> rank(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) rank[size_t(path[size_t(k)])] = k;
    renumber(out.label, rank);
    out.clusters = K, out.dims = d;
    out.position.assign(size_t(R), std::numeric_limits<float>::quiet_NaN());
    for (int r = 0; r < R; ++r)
        if (out.label[size_t(r)] >= 0) out.position[size_t(r)] = float(out.label[size_t(r)]) / float(K - 1);
    return true;
}

}  // namespace neo2p::cluster
