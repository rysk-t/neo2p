// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "linalg.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <vector>

namespace neo2p::la {

// A 3 x 3 tile leaves room for nine accumulators and six input vectors in AVX2 registers.
// Preserve the four partial sums per pair and the cache-friendly 512-column chunks.
void gram(const double* X, int nb, int n, double* G) {
    constexpr int T = 3, V = 4, P = 512;
    std::fill(G, G + size_t(nb) * nb, 0.0);
    for (int p0 = 0; p0 < n; p0 += P) {
        const int p1 = std::min(n, p0 + P), pv = p0 + (p1 - p0) / V * V;
        for (int i0 = 0; i0 < nb; i0 += T)
            for (int j0 = i0; j0 < nb; j0 += T) {
                const int ti = std::min(T, nb - i0), tj = std::min(T, nb - j0);
                const double* xi[T];
                const double* xj[T];
                for (int a = 0; a < ti; ++a) xi[a] = X + size_t(i0 + a) * n;
                for (int b = 0; b < tj; ++b) xj[b] = X + size_t(j0 + b) * n;
                double acc[T][T][V] = {};
                auto accumulate = [&](int rows, int cols) {
                    for (int p = p0; p < pv; p += V)
                        for (int a = 0; a < rows; ++a)
                            for (int b = 0; b < cols; ++b)
                                for (int l = 0; l < V; ++l) acc[a][b][l] += xi[a][p + l] * xj[b][p + l];
                };
                if (ti == T && tj == T) accumulate(T, T);
                else accumulate(ti, tj);
                for (int a = 0; a < ti; ++a)
                    for (int b = 0; b < tj; ++b) {
                        if (j0 + b < i0 + a) continue;  // the lower triangle copied below
                        double s = 0;
                        for (int l = 0; l < V; ++l) s += acc[a][b][l];
                        for (int p = pv; p < p1; ++p) s += xi[a][p] * xj[b][p];
                        G[size_t(i0 + a) * nb + j0 + b] += s;
                    }
            }
    }
    for (int i = 0; i < nb; ++i)
        for (int j = 0; j < i; ++j) G[size_t(i) * nb + j] = G[size_t(j) * nb + i];
}

namespace {

// (T - lambda I) y = y, T tridiagonal (d, e), by Gaussian elimination with partial pivoting (as LAPACK's dgtsv);
// an exactly zero pivot replaced by tiny.
void tridiagFactor(const std::vector<double>& d, const std::vector<double>& e, double lambda, double tiny,
                  std::vector<double>& multipliers, std::vector<char>& swaps,
                  std::vector<double>& a, std::vector<double>& b, std::vector<double>& f) {
    const int n = int(d.size());
    for (int i = 0; i < n; ++i) a[size_t(i)] = d[size_t(i)] - lambda, b[size_t(i)] = e[size_t(i)], f[size_t(i)] = 0;
    for (int i = 0; i + 1 < n; ++i) {
        const double c = e[size_t(i)];  // the sub-diagonal (row i + 1, column i)
        if (std::fabs(a[size_t(i)]) >= std::fabs(c)) {
            if (a[size_t(i)] == 0) a[size_t(i)] = tiny;
            const double m = c / a[size_t(i)];
            a[size_t(i + 1)] -= m * b[size_t(i)];
            multipliers[i] = m;
            swaps[i] = 0;
        } else {
            const double m = a[size_t(i)] / c, t = a[size_t(i + 1)];
            a[size_t(i)] = c;
            a[size_t(i + 1)] = b[size_t(i)] - m * t;
            if (i + 2 < n) f[size_t(i)] = b[size_t(i + 1)], b[size_t(i + 1)] = -m * b[size_t(i + 1)];
            b[size_t(i)] = t;
            multipliers[i] = m;
            swaps[i] = 1;
        }
    }
    if (a[size_t(n - 1)] == 0) a[size_t(n - 1)] = tiny;
}

void tridiagSolve(int n, const std::vector<double>& a, const std::vector<double>& b,
                  const std::vector<double>& f, const std::vector<double>& multipliers,
                  const std::vector<char>& swaps, double* y) {
    for (int i = 0; i + 1 < n; ++i) {
        if (swaps[i]) std::swap(y[i], y[i + 1]);
        y[i + 1] -= multipliers[i] * y[i];
    }
    y[n - 1] /= a[size_t(n - 1)];
    if (n > 1) y[n - 2] = (y[n - 2] - b[size_t(n - 2)] * y[n - 1]) / a[size_t(n - 2)];
    for (int i = n - 3; i >= 0; --i) y[i] = (y[i] - b[size_t(i)] * y[i + 1] - f[size_t(i)] * y[i + 2]) / a[size_t(i)];
}

}  // namespace

int topEigen(double* A, int n, int k, double* U, double* w, const std::atomic<bool>* cancel) {
    k = std::clamp(k, 0, n);
    if (k == 0) return 0;
    if (n == 1) return U[0] = 1, w[0] = A[0], 1;

    // Householder: A = Q T Q^T, Q = P_0 P_1 .. P_{n-3}; P_j = I - beta_j v_j v_j^T acts on j + 1 .. n - 1, v_j kept in
    // row j of A (from column j + 1, v_j[0] = 1). Golub & Van Loan, algorithms 5.1.1 and 8.3.1, on both triangles.
    const size_t nn = static_cast<size_t>(n);
    std::vector<double> d(nn), e(nn, 0.0), beta(nn, 0.0), p(nn), q(nn);
    for (int j = 0; j + 1 < n; ++j) {
        if (cancel && (j & 15) == 0 && cancel->load()) return 0;
        const int m = n - j - 1;
        double* x = A + size_t(j) * n + j + 1;
        d[size_t(j)] = A[size_t(j) * n + j];
        double sigma = 0;
        for (int i = 1; i < m; ++i) sigma += x[i] * x[i];
        if (sigma == 0) {
            e[size_t(j)] = x[0];
            continue;
        }
        const double x0 = x[0], mu = std::sqrt(x0 * x0 + sigma);
        const double v0 = x0 <= 0 ? x0 - mu : -sigma / (x0 + mu);
        const double bt = 2 * v0 * v0 / (sigma + v0 * v0);
        x[0] = 1;
        for (int i = 1; i < m; ++i) x[i] /= v0;
        beta[size_t(j)] = bt, e[size_t(j)] = mu;
        double* S = A + size_t(j + 1) * n + j + 1;  // the trailing m x m block
        std::fill(p.begin(), p.begin() + m, 0.0);
        for (int r = 0; r < m; ++r) {  // p = beta S v (S symmetric: the rows weighted by v)
            const double vr = bt * x[r];
            const double* __restrict Sr = S + size_t(r) * n;
            double* __restrict dst = p.data();
            for (int i = 0; i < m; ++i) dst[i] += vr * Sr[i];
        }
        double pv = 0;
        for (int i = 0; i < m; ++i) pv += p[size_t(i)] * x[i];
        const double h = bt * pv / 2;
        for (int i = 0; i < m; ++i) q[size_t(i)] = p[size_t(i)] - h * x[i];
        for (int r = 0; r < m; ++r) {  // S -= v q^T + q v^T
            const double vr = x[r], qr = q[size_t(r)];
            double* __restrict Sr = S + size_t(r) * n;
            const double* __restrict weights = q.data();
            for (int i = 0; i < m; ++i) Sr[i] -= vr * weights[i] + qr * x[i];
        }
    }
    d[size_t(n - 1)] = A[size_t(n - 1) * n + n - 1];

    // The eigenvalues n - k .. n - 1 (ascending) by bisection on Sturm counts (as LAPACK's dstebz).
    std::vector<double> e2(nn);
    double lo = d[0], hi = d[0], maxe2 = 0;
    for (int i = 0; i < n; ++i) {
        const double r = (i > 0 ? std::fabs(e[size_t(i - 1)]) : 0) + (i + 1 < n ? std::fabs(e[size_t(i)]) : 0);
        lo = std::min(lo, d[size_t(i)] - r), hi = std::max(hi, d[size_t(i)] + r);
        e2[i] = e[i] * e[i];
        maxe2 = std::max(maxe2, e2[i]);
    }
    const double tn = std::max(std::fabs(lo), std::fabs(hi));
    if (!(tn > 0)) {  // A = 0 (then Q = I): the last k unit vectors (bisection and inverse iteration would divide by 0)
        std::fill(U, U + size_t(n) * k, 0.0);
        for (int c = 0; c < k; ++c) w[c] = 0, U[size_t(n - k + c) * k + c] = 1;
        return k;
    }
    const double pivmin = DBL_MIN * std::max(1.0, maxe2);
    lo -= 2 * DBL_EPSILON * tn + pivmin, hi += 2 * DBL_EPSILON * tn + pivmin;
    auto below = [&](double x) {  // how many eigenvalues < x
        int c = 0;
        double t = d[0] - x;
        if (std::fabs(t) < pivmin) t = -pivmin;
        if (t < 0) ++c;
        for (int i = 1; i < n; ++i) {
            t = d[size_t(i)] - e2[i - 1] / t - x;
            if (std::fabs(t) < pivmin) t = -pivmin;
            if (t < 0) ++c;
        }
        return c;
    };
    // Adjacent eigenvalues visit the same leading intervals. Retain the
    // previous path, bounded by the bisection iteration limit.
    double midpoints[200];
    int counts[200];
    int previousDepth = 0;
    for (int c = 0; c < k; ++c) {
        const int idx = n - k + c;
        double a = lo, b = hi;
        int depth = 0;
        for (; depth < 200 && b - a > 2 * DBL_EPSILON * std::max(std::fabs(a), std::fabs(b)) + pivmin; ++depth) {
            const double mid = 0.5 * (a + b);
            if (depth >= previousDepth || mid != midpoints[depth]) {
                midpoints[depth] = mid;
                counts[depth] = below(mid);
            }
            if (counts[depth] <= idx) a = mid;
            else b = mid;
        }
        previousDepth = depth;
        w[c] = 0.5 * (a + b);
    }

    // The eigenvectors of T by inverse iteration, reorthogonalised against the earlier ones of their cluster (eigenvalues
    // within 1e-3 |T| of the one before, as dstein); close eigenvalues moved apart by 10 eps |lambda| first.
    const double ortol = 1e-3 * tn, tiny = DBL_EPSILON * std::max(tn, DBL_MIN);
    std::vector<double> Z(size_t(k) * nn), sa(nn), sb(nn), sf(nn), multipliers(nn);
    std::vector<char> swaps(nn);
    int first = 0;  // the cluster's first
    double prev = 0;
    unsigned seed = 1;
    for (int c = 0; c < k; ++c) {
        double lam = w[c];
        if (c > 0) {
            if (lam - w[c - 1] > ortol) first = c;
            const double sep = 10 * DBL_EPSILON * std::fabs(lam);
            if (lam - prev < sep) lam = prev + sep;
        }
        prev = lam;
        double* z = Z.data() + size_t(c) * n;
        for (int i = 0; i < n; ++i) {  // a fixed pseudo-random start
            seed = seed * 1664525u + 1013904223u;
            z[i] = double(seed >> 8) / double(1u << 24) - 0.5;
        }
        tridiagFactor(d, e, lam, tiny, multipliers, swaps, sa, sb, sf);
        for (int it = 0; it < 5; ++it) {
            double s = 0;
            for (int i = 0; i < n; ++i) s += z[i] * z[i];
            s = 1 / std::sqrt(s);
            for (int i = 0; i < n; ++i) z[i] *= s;
            tridiagSolve(n, sa, sb, sf, multipliers, swaps, z);
            for (int o = first; o < c; ++o) {
                const double* zo = Z.data() + size_t(o) * n;
                double dt = 0;
                for (int i = 0; i < n; ++i) dt += zo[i] * z[i];
                for (int i = 0; i < n; ++i) z[i] -= dt * zo[i];
            }
        }
        double s = 0;
        for (int i = 0; i < n; ++i) s += z[i] * z[i];
        s = 1 / std::sqrt(s);
        for (int i = 0; i < n; ++i) z[i] *= s;
        // back to A's (a copy: z stays T's, for the next ones of its cluster): P_{n-3} first, P_0 last
        std::copy(z, z + n, q.begin());
        for (int j = n - 2; j >= 0; --j) {
            if (beta[size_t(j)] == 0) continue;
            const double* v = A + size_t(j) * n + j + 1;
            double* zz = q.data() + j + 1;
            const int m = n - j - 1;
            double t = 0;
            for (int i = 0; i < m; ++i) t += v[i] * zz[i];
            t *= beta[size_t(j)];
            for (int i = 0; i < m; ++i) zz[i] -= t * v[i];
        }
        for (int i = 0; i < n; ++i) U[size_t(i) * k + c] = q[size_t(i)];
    }
    return k;
}

// Pack a narrow strip of B once for all row groups. A 6 x 8 output tile
// fits in twelve AVX2 registers. Each dot product still visits k in order.
void multiply(const double* A, const double* B, double* out, int rows, int inner, int cols, bool transposeA) {
    constexpr int H = 6, W = 8;
    const size_t rowStride = transposeA ? 1 : inner, step = transposeA ? rows : 1;
    std::vector<double> panel(size_t(inner) * W);
    for (int x = 0; x < cols; x += W) {
        const int width = std::min(W, cols - x);
        for (int k = 0; k < inner; ++k) {
            const double* src = B + size_t(k) * cols + x;
            double* dst = panel.data() + size_t(k) * W;
            if (width == W) std::copy_n(src, W, dst);
            else std::copy_n(src, width, dst);
        }
        for (int y = 0; y < rows; y += H) {
            const int height = std::min(H, rows - y);
            // Repeat the last input row for a partial tile. Only real outputs are copied.
            size_t offset[H];
            for (int i = 0; i < H; ++i) offset[i] = size_t(y + std::min(i, height - 1)) * rowStride;
            double sum[H][W]{};
            for (int k = 0; k < inner; ++k) {
                const double* line = panel.data() + size_t(k) * W;
                for (int i = 0; i < H; ++i) {
                    const double a = A[offset[i] + size_t(k) * step];
                    for (int j = 0; j < W; ++j) sum[i][j] = std::fma(a, line[j], sum[i][j]);
                }
            }
            for (int i = 0; i < height; ++i) std::copy_n(sum[i], width, out + size_t(y + i) * cols + x);
        }
    }
}

void project(const double* U, int nb, int k, const double* X, int n, double* C, double* R) {
    multiply(U, X, C, k, nb, n, true);
    multiply(U, C, R, nb, k, n, false);
}

}  // namespace neo2p::la
