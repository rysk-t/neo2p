// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// neo2p_linalg_test: the denoise's own linear algebra (linalg.h, 2026-11-14), no data needed.
//  1. topEigen against Jacobi's method (and LAPACK's dsyevr in the MKL and Accelerate builds) on Gram matrices of low rank plus noise,
//     of equal eigenvalues, of rank below nb, and zero: orthonormal vectors, residuals, eigenvalues, the projector U U^T.
//  2. gram against the plain sums.
//  3. pcaDenoise with our own linear algebra against the library's (MKL, Accelerate) on synthetic movies, and the time of each.
//   neo2p_linalg_test [--no-bench]
#include "linalg.h"
#include "s2p_select.h"
#include "pipeline.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#if defined(NEO2P_HAVE_MKL) || defined(NEO2P_ACCELERATE)
#include <mkl_lapacke.h>
#endif

namespace {

int fails = 0;
void check(bool ok, const char* what, double v, double tol) {
    if (!ok) ++fails, std::printf("FAIL %s: %.3e (tolerance %.1e)\n", what, v, tol);
}

// All eigenvalues and vectors (columns of V) of the symmetric A by cyclic Jacobi rotations; ascending.
void jacobi(std::vector<double> A, int n, std::vector<double>& w, std::vector<double>& V) {
    V.assign(size_t(n) * n, 0.0);
    for (int i = 0; i < n; ++i) V[size_t(i) * n + i] = 1;
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0, tot = 0;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) (i == j ? tot : off) += A[size_t(i) * n + j] * A[size_t(i) * n + j];
        if (off <= 1e-30 * (tot + off) || off == 0) break;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q) {
                const double apq = A[size_t(p) * n + q];
                if (apq == 0) continue;
                const double th = (A[size_t(q) * n + q] - A[size_t(p) * n + p]) / (2 * apq);
                const double t = (th >= 0 ? 1 : -1) / (std::fabs(th) + std::sqrt(th * th + 1));
                const double c = 1 / std::sqrt(t * t + 1), s = t * c;
                for (int k = 0; k < n; ++k) {
                    const double akp = A[size_t(k) * n + p], akq = A[size_t(k) * n + q];
                    A[size_t(k) * n + p] = c * akp - s * akq, A[size_t(k) * n + q] = s * akp + c * akq;
                }
                for (int k = 0; k < n; ++k) {
                    const double apk = A[size_t(p) * n + k], aqk = A[size_t(q) * n + k];
                    A[size_t(p) * n + k] = c * apk - s * aqk, A[size_t(q) * n + k] = s * apk + c * aqk;
                }
                for (int k = 0; k < n; ++k) {
                    const double vkp = V[size_t(k) * n + p], vkq = V[size_t(k) * n + q];
                    V[size_t(k) * n + p] = c * vkp - s * vkq, V[size_t(k) * n + q] = s * vkp + c * vkq;
                }
            }
    }
    std::vector<int> idx(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) idx[size_t(i)] = i;
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return A[size_t(a) * n + a] < A[size_t(b) * n + b]; });
    std::vector<double> V2(V.size());
    w.resize(size_t(n));
    for (int c = 0; c < n; ++c) {
        w[size_t(c)] = A[size_t(idx[size_t(c)]) * n + idx[size_t(c)]];
        for (int r = 0; r < n; ++r) V2[size_t(r) * n + c] = V[size_t(r) * n + idx[size_t(c)]];
    }
    V = V2;
}

// max |U U^T - W W^T| (U nb x k, W nb x k with leading dimension ldw, columns c0 ..)
double projDiff(const std::vector<double>& U, int nb, int k, const std::vector<double>& W, int ldw, int c0) {
    double m = 0;
    for (int i = 0; i < nb; ++i)
        for (int j = 0; j < nb; ++j) {
            double a = 0, b = 0;
            for (int c = 0; c < k; ++c) a += U[size_t(i) * k + c] * U[size_t(j) * k + c], b += W[size_t(i) * ldw + c0 + c] * W[size_t(j) * ldw + c0 + c];
            m = std::max(m, std::fabs(a - b));
        }
    return m;
}

void eigenCase(const char* name, std::vector<double> G, int nb, int k) {
    double gmax = 0;
    for (double v : G) gmax = std::max(gmax, std::fabs(v));
    const double scale = std::max(gmax * nb, 1e-300);
    std::vector<double> A = G, U(size_t(nb) * k), w(static_cast<size_t>(k));
    const int found = neo2p::la::topEigen(A.data(), nb, k, U.data(), w.data());
    char what[160];
    std::snprintf(what, sizeof what, "%s: found", name);
    check(found == k, what, found, k);
    bool finite = true;  // (std::max below would pass a NaN over)
    for (double v : U) finite = finite && std::isfinite(v);
    for (double v : w) finite = finite && std::isfinite(v);
    std::snprintf(what, sizeof what, "%s: not finite", name);
    check(finite, what, 0, 0);
    double orth = 0, res = 0;
    for (int a = 0; a < k; ++a)
        for (int b = 0; b < k; ++b) {
            double s = 0;
            for (int i = 0; i < nb; ++i) s += U[size_t(i) * k + a] * U[size_t(i) * k + b];
            orth = std::max(orth, std::fabs(s - (a == b)));
        }
    for (int c = 0; c < k; ++c)
        for (int i = 0; i < nb; ++i) {
            double s = 0;
            for (int j = 0; j < nb; ++j) s += G[size_t(i) * nb + j] * U[size_t(j) * k + c];
            res = std::max(res, std::fabs(s - w[size_t(c)] * U[size_t(i) * k + c]));
        }
    std::vector<double> wr, V;
    jacobi(G, nb, wr, V);
    double ew = 0;
    for (int c = 0; c < k; ++c) ew = std::max(ew, std::fabs(w[size_t(c)] - wr[size_t(nb - k + c)]));
    // The projector is only defined when the k-th largest is apart from the next.
    const double gap = nb > k ? (wr[size_t(nb - k)] - wr[size_t(nb - k - 1)]) / scale : 1;
    const double pj = gap > 1e-8 ? projDiff(U, nb, k, V, nb, nb - k) : 0;
    std::snprintf(what, sizeof what, "%s: U^T U - I", name), check(orth < 1e-10, what, orth, 1e-10);
    std::snprintf(what, sizeof what, "%s: G U - U w", name), check(res / scale < 1e-12, what, res / scale, 1e-12);
    std::snprintf(what, sizeof what, "%s: eigenvalues", name), check(ew / scale < 1e-13, what, ew / scale, 1e-13);
    const double ptol = gap > 1e-8 ? 1e-12 / gap : 0;
    std::snprintf(what, sizeof what, "%s: U U^T vs Jacobi", name), check(pj <= std::max(ptol, 1e-10), what, pj, std::max(ptol, 1e-10));
    double pm = 0;
#if defined(NEO2P_HAVE_MKL) || defined(NEO2P_ACCELERATE)
    {
        std::vector<double> B = G, W(size_t(nb) * k), wl(static_cast<size_t>(nb));
        std::vector<lapack_int> isuppz(size_t(2 * k));
        lapack_int m = 0;
        LAPACKE_dsyevr(LAPACK_ROW_MAJOR, 'V', 'I', 'U', nb, B.data(), nb, 0, 0, nb - k + 1, nb, 0.0, &m, wl.data(), W.data(), k, isuppz.data());
        if (gap > 1e-8) pm = projDiff(U, nb, k, W, k, 0);
        std::snprintf(what, sizeof what, "%s: U U^T vs dsyevr", name), check(pm <= std::max(ptol, 1e-10), what, pm, std::max(ptol, 1e-10));
    }
#endif
    std::printf("  %-34s nb %4d k %2d: |U^T U - I| %.1e, residual %.1e, eigenvalues %.1e, gap %.1e, U U^T vs Jacobi %.1e", name, nb, k,
                orth, res / scale, ew / scale, gap, pj);
#if defined(NEO2P_HAVE_MKL) || defined(NEO2P_ACCELERATE)
    std::printf(", vs dsyevr %.1e", pm);
#endif
    std::printf("\n");
}

std::vector<double> gramOf(const std::vector<double>& X, int nb, int n) {
    std::vector<double> G(size_t(nb) * nb);
    for (int i = 0; i < nb; ++i)
        for (int j = 0; j < nb; ++j) {
            double s = 0;
            for (int p = 0; p < n; ++p) s += X[size_t(i) * n + p] * X[size_t(j) * n + p];
            G[size_t(i) * nb + j] = s;
        }
    return G;
}

// A binned movie: cells (gaussian spots) with random activity over a slow background, plus noise.
std::vector<float> movie(int nb, int Ly, int Lx, std::mt19937& rng) {
    std::normal_distribution<float> nz(0.f, 1.f);
    std::uniform_real_distribution<float> uu(0.f, 1.f);
    std::vector<float> m(size_t(nb) * Ly * Lx);
    const int ncell = Ly * Lx / 300;
    std::vector<float> cy(static_cast<size_t>(ncell)), cx(static_cast<size_t>(ncell));
    for (int c = 0; c < ncell; ++c) cy[size_t(c)] = uu(rng) * Ly, cx[size_t(c)] = uu(rng) * Lx;
    std::vector<float> act(static_cast<size_t>(ncell));
    for (int t = 0; t < nb; ++t) {
        for (float& a : act) a = uu(rng) < 0.1f ? 5 * uu(rng) : 0.f;
        for (int y = 0; y < Ly; ++y)
            for (int x = 0; x < Lx; ++x) m[(size_t(t) * Ly + y) * Lx + x] = 100 + 0.02f * x + 0.5f * nz(rng);
        for (int c = 0; c < ncell; ++c) {
            if (act[size_t(c)] == 0) continue;
            for (int y = std::max(0, int(cy[size_t(c)]) - 5); y < std::min(Ly, int(cy[size_t(c)]) + 6); ++y)
                for (int x = std::max(0, int(cx[size_t(c)]) - 5); x < std::min(Lx, int(cx[size_t(c)]) + 6); ++x) {
                    const float dy = y - cy[size_t(c)], dx = x - cx[size_t(c)];
                    m[(size_t(t) * Ly + y) * Lx + x] += act[size_t(c)] * std::exp(-(dy * dy + dx * dx) / 8);
                }
        }
    }
    return m;
}

}  // namespace

int main(int argc, char** argv) {
    // Rectangular products with a partial tile on both axes, including an empty inner dimension.
    for (bool transpose : {false, true})
        for (int inner : {0, 1, 17}) {
            constexpr int rows = 13, cols = 19;
            std::vector<double> a(rows * inner), b(inner * cols), out(rows * cols, -1);
            for (size_t i = 0; i < a.size(); ++i) a[i] = int(i % 11) - 4;
            for (size_t i = 0; i < b.size(); ++i) b[i] = int(i % 7) - 3;
            neo2p::la::multiply(a.data(), b.data(), out.data(), rows, inner, cols, transpose);
            for (int i = 0; i < rows; ++i)
                for (int j = 0; j < cols; ++j) {
                    double expected = 0;
                    for (int k = 0; k < inner; ++k)
                        expected += a[transpose ? k * rows + i : i * inner + k] * b[k * cols + j];
                    check(out[i * cols + j] == expected, "rectangular multiply", out[i * cols + j] - expected, 0);
                }
        }
    {
        constexpr int n = 4103, nb = 3, k = 2;
        const double u[nb*k] = {1,2,0,-1,3,1};
        std::vector<double> x(nb*n), c(k*n), r(nb*n);
        for (size_t i = 0; i < x.size(); ++i) x[i] = int(i%11)-5;
        neo2p::la::project(u, nb, k, x.data(), n, c.data(), r.data());
        for (int i = 0; i < n; ++i) {
            const double a = x[i] + 3*x[2*n+i], b = 2*x[i] - x[n+i] + x[2*n+i];
            check(c[i] == a && c[n+i] == b && r[i] == a+2*b && r[n+i] == -b && r[2*n+i] == 3*a+b,
                  "project tile tail", i, 0);
        }
        check(neo2p::la::topEigen(nullptr, nb, 0, nullptr, nullptr) == 0, "empty eigenspace", 0, 0);
    }
    {
        std::vector<double> x, y;
        double pct[2]{};
        const std::vector<std::vector<double>> scores{{3,-3,3,-3}, {1,1,-1,-1}};
        check(s2p::curation::scatterPca(scores, x, y, pct) && x.size() == 4 && y.size() == 4 &&
              std::abs(x.front()-3) < 1e-12 && std::abs(y.front()+1) < 1e-12 &&
              std::abs(pct[0]-90) < 1e-12 && std::abs(pct[1]-10) < 1e-12,
              "scatter axes retain order and orientation", 0, 0);
        std::vector<double> diagonal{1,0,0, 0,2,0, 0,0,8};
        eigenCase("one leading vector", diagonal, 3, 1);
    }
    bool bench = true;
    for (int i = 1; i < argc; ++i)
        if (!std::strcmp(argv[i], "--no-bench")) bench = false;
    std::mt19937 rng(20261114);
    std::normal_distribution<double> nz(0, 1);

    std::printf("1. topEigen\n");
    for (int nb : {2, 3, 5, 10, 33, 100, 257}) {
        const int n = 300, rank = 8, k = std::min(32, nb);
        std::vector<double> X(size_t(nb) * n), F(size_t(rank) * n);
        for (double& v : F) v = nz(rng);
        for (int t = 0; t < nb; ++t)
            for (int p = 0; p < n; ++p) {
                double s = 0.1 * nz(rng);
                for (int r = 0; r < rank; ++r) s += (r + 1) * 0.3 * std::sin(0.1 * t * (r + 1) + r) * F[size_t(r) * n + p];
                X[size_t(t) * n + p] = s;
            }
        char name[64];
        std::snprintf(name, sizeof name, "low rank + noise");
        eigenCase(name, gramOf(X, nb, n), nb, k);
    }
    {
        const int nb = 40, k = 32;  // equal eigenvalues: 3 I in the top 32 of a block of 1, 3, 3, ..
        std::vector<double> G(size_t(nb) * nb, 0.0);
        for (int i = 0; i < nb; ++i) G[size_t(i) * nb + i] = i < 4 ? 1 : 3;
        // rotate by a random orthogonal (Householder of a random vector)
        std::vector<double> v(static_cast<size_t>(nb));
        double s = 0;
        for (double& x : v) x = nz(rng), s += x * x;
        std::vector<double> H(size_t(nb) * nb), T(size_t(nb) * nb, 0.0), R(size_t(nb) * nb, 0.0);
        for (int i = 0; i < nb; ++i)
            for (int j = 0; j < nb; ++j) H[size_t(i) * nb + j] = (i == j) - 2 * v[size_t(i)] * v[size_t(j)] / s;
        for (int i = 0; i < nb; ++i)
            for (int j = 0; j < nb; ++j)
                for (int l = 0; l < nb; ++l) T[size_t(i) * nb + j] += H[size_t(i) * nb + l] * G[size_t(l) * nb + j];
        for (int i = 0; i < nb; ++i)
            for (int j = 0; j < nb; ++j)
                for (int l = 0; l < nb; ++l) R[size_t(i) * nb + j] += T[size_t(i) * nb + l] * H[size_t(j) * nb + l];
        eigenCase("36 equal eigenvalues", R, nb, k);
    }
    {
        const int nb = 120, n = 20, k = 32;  // rank 20 < k: zero eigenvalues among the top 32
        std::vector<double> X(size_t(nb) * n);
        for (double& v : X) v = nz(rng);
        eigenCase("rank 20 < k", gramOf(X, nb, n), nb, k);
    }
    eigenCase("zero", std::vector<double>(size_t(50) * 50, 0.0), 50, 32);

    std::printf("2. gram\n");
    for (int nb : {1, 3, 5, 6, 17, 64}) {
        const int n = nb == 3 ? 3 : 1000 + nb;
        std::vector<double> X(size_t(nb) * n), G(size_t(nb) * nb);
        for (double& v : X) v = nz(rng);
        neo2p::la::gram(X.data(), nb, n, G.data());
        const std::vector<double> R = gramOf(X, nb, n);
        double e = 0, m = 0;
        for (size_t i = 0; i < G.size(); ++i) e = std::max(e, std::fabs(G[i] - R[i])), m = std::max(m, std::fabs(R[i]));
        char what[64];
        std::snprintf(what, sizeof what, "gram nb %d", nb);
        check(e / m < 1e-13, what, e / m, 1e-13);
        std::printf("  nb %3d n %4d: %.1e\n", nb, n, e / m);
    }

    std::printf("3. pcaDenoise (blocks of 64 px): 1 thread and all threads (the same to the bit)\n");
    struct Case { int nb, L; };
    std::vector<Case> cases = {{10, 128}, {60, 96}};
    if (bench) cases.push_back({200, 256}), cases.push_back({600, 192});
    for (const Case& c : cases) {
        const std::vector<float> m0 = movie(c.nb, c.L, c.L, rng);
        auto run = [&](std::vector<float>& m, int threads, bool own) {
            m = m0;
            const auto t0 = std::chrono::steady_clock::now();
            check(neo2p::pcaDenoise(m, c.nb, c.L, c.L, 64, threads, own), "pcaDenoise returned false", 0, 0);
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        };
        std::vector<float> own1, ownN;
        const double t1 = run(own1, 1, true), tN = run(ownN, 0, true);
        const bool same = own1 == ownN;
        check(same, "pcaDenoise: 1 thread vs all differ", 0, 0);
        const int nbk = int(std::ceil(1.5 * c.L / 64));
        std::printf("  nb %4d, %d x %d (%d blocks): own %.2f s (%.1f ms per block), all threads %.2f s (%s)", c.nb, c.L, c.L, nbk * nbk, t1,
                    1e3 * t1 / (nbk * nbk), tN, same ? "same" : "DIFFERENT");
#if defined(NEO2P_HAVE_MKL) || defined(NEO2P_ACCELERATE)
        std::vector<float> lib1, libN;
        const double tLib = run(lib1, 1, false), tLibN = run(libN, 0, false);
        check(lib1 == libN, "pcaDenoise (library): 1 thread vs all differ", 0, 0);
        double e = 0, dev = 0;  // against the size of what the denoise took away
        for (size_t i = 0; i < own1.size(); ++i) e = std::max(e, double(std::fabs(own1[i] - lib1[i]))), dev = std::max(dev, double(std::fabs(lib1[i] - m0[i])));
        std::printf(", library %.2f s (own / library %.2f), library all threads %.2f s; max |own - library| %.2e, max |library - input| %.2e",
                    tLib, t1 / tLib, tLibN, e, dev);
        check(e < 1e-3 * dev + 1e-4, "pcaDenoise own vs the library", e, 1e-3 * dev);
#endif
        std::printf("\n");
    }
    // With all components kept, reconstruction is the identity. Exercise a single
    // block (16), repeated starts (17), and waves spanning several stripe wraps (53).
    for (int h : {16, 17, 53}) {
        constexpr int nb = 8, block = 16;
        const int w = h == block ? block : 37;
        const auto input = movie(nb, h, w, rng);
        for (int threads : {1, 3, 8}) {
            auto output = input;
            check(neo2p::pcaDenoise(output, nb, h, w, block, threads), "stripe reconstruction failed", 0, 0);
            double e = 0;
            for (size_t i = 0; i < input.size(); ++i) {
                if (!std::isfinite(output[i])) { e = INFINITY; break; }
                e = std::max(e, std::fabs(double(output[i]) - input[i]));
            }
            check(e < 1e-4, "PCA stripe reconstruction with all components", e, 1e-4);
        }
    }
    {  // a movie constant in time: every block 0 after the mean is taken off; the movie back as it was
        const int nb = 40, L = 96;
        std::vector<float> m(size_t(nb) * L * L);
        for (size_t i = 0; i < m.size(); ++i) m[i] = float(100 + (i % (size_t(L) * L)) % 7);
        std::vector<float> o = m;
        check(neo2p::pcaDenoise(o, nb, L, L, 64, 0, true), "pcaDenoise (constant) returned false", 0, 0);
        double e = 0;
        bool finite = true;
        for (size_t i = 0; i < m.size(); ++i) finite = finite && std::isfinite(o[i]), e = std::max(e, double(std::fabs(o[i] - m[i])));
        check(finite && e < 1e-4, "pcaDenoise of a constant movie", e, 1e-4);
        std::printf("  constant movie (nb %d, %d x %d): %s, max change %.1e\n", nb, L, L, finite ? "finite" : "NOT FINITE", e);
    }
    std::printf(fails ? "%d FAILED\n" : "all passed\n", fails);
    return fails ? 1 : 0;
}
