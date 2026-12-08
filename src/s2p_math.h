// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
// Reproduces numpy's and SciPy's arithmetic (SciPy: BSD-3-Clause, Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy
// Developers; FITPACK by P. Dierckx) for the suite2p port. See NOTICE.md.

// numpy / scipy's arithmetic where the suite2p port (detect.cpp, extract.cpp) needs its results to the last bit or
// close: numpy's pairwise sums, scipy.ndimage's uniform / maximum / percentile filters, FITPACK's interpolating
// spline on a grid (RectBivariateSpline, s = 0), medians.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "per_thread.h"
#include "finite_bits.h"

namespace neo2p::s2p {

// numpy's pairwise_sum (8 accumulators in blocks of 128, halves above), in T.
template <class T>
T pairwise(const T* a, size_t n) {
    if (n < 8) {
        T r = 0;
        for (size_t i = 0; i < n; ++i) r += a[i];
        return r;
    }
    if (n <= 128) {
        T r[8];
        for (int j = 0; j < 8; ++j) r[j] = a[j];
        size_t i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; ++j) r[j] += a[i + size_t(j)];
        T res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += a[i];
        return res;
    }
    size_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise(a, n2) + pairwise(a + n2, n - n2);
}
// np.sum of a contiguous 1-D array: the first element, then the pairwise sum of the rest added to it.
template <class T>
T pairwiseSum(const T* a, size_t n) {
    return n ? a[0] + pairwise(a + 1, n - 1) : T(0);
}
inline float squareLeaves(const float* values, size_t n) {
    if (n <= 128) {
        float squares[128];
        for (size_t i = 0; i < n; ++i) squares[i] = values[i] * values[i];
        return pairwise(squares, n);
    }
    const size_t split = n / 2 / 8 * 8;
    return squareLeaves(values, split) + squareLeaves(values + split, n - split);
}

inline float sumSquares(const std::vector<float>& m) {
    if (m.empty()) return 0;
    // Keep the first square rounded before it is added to the pairwise tree.
    const volatile float first = m.front() * m.front();
    return first + squareLeaves(m.data() + 1, m.size() - 1);
}

inline double meanPairwise(const std::vector<double>& v) { return v.empty() ? std::nan("") : pairwiseSum(v.data(), v.size()) / double(v.size()); }

// The mean over axis 0 of nb rows of px (rows added in turn, float32), as np.mean(mov, axis=0).
inline std::vector<float> meanAxis0(const std::vector<float>& m, int nb, size_t px) {
    std::vector<float> o(px, 0.f);
    for (int t = 0; t < nb; ++t)
        for (size_t p = 0; p < px; ++p) o[p] += m[size_t(t) * px + p];
    for (float& v : o) v = v / float(nb);
    return o;
}

// np.median of integers (float64)
inline double median(std::vector<int> v) {
    if (v.empty()) return std::nan("");
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? double(v[n / 2]) : (double(v[n / 2 - 1]) + double(v[n / 2])) / 2;
}
// np.median of float32 (the two middle values' mean in float32)
inline float medianF(std::vector<float> v) {
    if (v.empty()) return std::nanf("");
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2.f;
}

// scipy.ndimage.uniform_filter1d (mode constant, cval 0, origin 0) of a line of doubles: the running sum's way.
inline void uniformLine(const double* in, int L, int size, double* out) {
    const int s1 = size / 2, s2 = size - s1 - 1;
    auto at = [&](int i) { return i < 0 || i >= L ? 0.0 : in[i]; };
    double tmp = 0;
    for (int i = -s1; i <= s2; ++i) tmp += at(i);
    tmp /= double(size);
    out[0] = tmp;
    for (int i = 1; i < L; ++i) {
        tmp += (at(i + s2) - at(i - 1 - s1)) / double(size);
        out[i] = tmp;
    }
}
// scipy.ndimage.uniform_filter (mode constant) of a float32 image in place: along y, then x, each pass's result float32.
// Row-major vertical running sum avoids strided column copies and per-call heap allocations while matching
// uniformLine's double arithmetic bit-for-bit.
inline void uniformFilter2d(const float* input, float* output, int h, int w, int size) {
    if (size <= 1) {
        std::copy_n(input, size_t(h) * w, output);
        return;
    }
    const int left = size / 2, right = size - left - 1;
    NEO2P_THREAD_LOCAL(std::vector<double>, acc);
    NEO2P_THREAD_LOCAL(std::vector<double>, row);
    NEO2P_THREAD_LOCAL(std::vector<double>, filtered);
    acc.assign(w, 0.0);
    row.resize(w);
    filtered.resize(w);
    for (int y = 0; y <= std::min(right, h - 1); ++y)
        for (int x = 0; x < w; ++x) acc[x] += input[size_t(y) * w + x];
    for (double& v : acc) v /= size;
    for (int y = 0; y < h; ++y) {
        if (y > 0) {
            const float* add = y + right < h ? input + size_t(y + right) * w : nullptr;
            const float* sub = y > left ? input + size_t(y - left - 1) * w : nullptr;
            for (int x = 0; x < w; ++x)
                acc[x] += ((add ? double(add[x]) : 0.0) - (sub ? double(sub[x]) : 0.0)) / size;
        }
        for (int x = 0; x < w; ++x) row[x] = float(acc[x]);
        uniformLine(row.data(), w, size, filtered.data());
        for (int x = 0; x < w; ++x) output[size_t(y) * w + x] = float(filtered[x]);
    }
}

inline void uniformFilter2d(float* f, int h, int w, int size) {
    if (h <= 0 || w <= 0 || size <= 1) return;
    NEO2P_THREAD_LOCAL(std::vector<float>, source);
    source.assign(f, f + size_t(h) * w);
    uniformFilter2d(source.data(), f, h, w, size);
}

inline std::vector<double> uniformFilter2dOnes(int h, int w, int size) {
    std::vector<double> out(size_t(h) * w), ones(h, 1.0), vertical(h), row(w);
    uniformLine(ones.data(), h, size, vertical.data());
    for (int y = 0; y < h; ++y) {
        std::fill(row.begin(), row.end(), vertical[y]);
        uniformLine(row.data(), w, size, out.data() + size_t(y) * w);
    }
    return out;
}

// scipy.ndimage.maximum_filter (size x size, centred; mode reflect, which for a maximum is the window cut at the edges)
inline std::vector<double> maximumFilter2d(const std::vector<double>& f, int Ly, int Lx, int size) {
    const int s1 = size / 2, s2 = size - s1 - 1;
    std::vector<double> a(f.size()), o(f.size());
    if (size >= 7 && std::all_of(f.begin(), f.end(), [](double v) { return core::finiteBits(v); })) {
        // Prefix/suffix maxima in window-sized blocks. An interior window takes its
        // left suffix and right prefix, and a truncated edge needs only one of them.
        constexpr int tileWidth = 64;
        std::vector<double> prefix(std::max(size_t(Lx), size_t(Ly) * std::min(tileWidth, Lx)));
        std::vector<double> suffix(prefix.size());
        for (int x0 = 0; x0 < Lx; x0 += tileWidth) {
            const int w = std::min(tileWidth, Lx - x0);
            for (int block = 0; block < Ly; block += size) {
                const int end = std::min(Ly, block + size);
                for (int y = block; y < end; ++y) {
                    const double* src = f.data() + size_t(y) * Lx + x0;
                    double* dst = prefix.data() + size_t(y) * w;
                    if (y == block) std::copy_n(src, w, dst);
                    else for (int x = 0; x < w; ++x) dst[x] = std::max(dst[x - w], src[x]);
                }
                for (int y = end; y-- > block;) {
                    const double* src = f.data() + size_t(y) * Lx + x0;
                    double* dst = suffix.data() + size_t(y) * w;
                    if (y == end - 1) std::copy_n(src, w, dst);
                    else for (int x = 0; x < w; ++x) dst[x] = std::max(src[x], dst[x + w]);
                }
            }
            for (int y = 0; y < Ly; ++y) {
                const int lo = std::max(0, y - s1), hi = std::min(Ly - 1, y + s2);
                const double* l = suffix.data() + size_t(lo) * w;
                const double* r = prefix.data() + size_t(hi) * w;
                double* dst = a.data() + size_t(y) * Lx + x0;
                if (y < s1) std::copy_n(r, w, dst);
                else if (y + s2 >= Ly && lo / size == hi / size) std::copy_n(l, w, dst);
                else for (int x = 0; x < w; ++x) dst[x] = std::max(l[x], r[x]);
            }
        }
        for (int y = 0; y < Ly; ++y) {
            const double* src = a.data() + size_t(y) * Lx;
            for (int block = 0; block < Lx; block += size) {
                const int end = std::min(Lx, block + size);
                prefix[block] = src[block];
                for (int x = block + 1; x < end; ++x) prefix[x] = std::max(prefix[x - 1], src[x]);
                suffix[end - 1] = src[end - 1];
                for (int x = end - 1; x-- > block;) suffix[x] = std::max(src[x], suffix[x + 1]);
            }
            for (int x = 0; x < Lx; ++x) {
                const int lo = std::max(0, x - s1), hi = std::min(Lx - 1, x + s2);
                o[size_t(y) * Lx + x] = x < s1 ? prefix[hi] :
                    x + s2 >= Lx && lo / size == hi / size ? suffix[lo] : std::max(suffix[lo], prefix[hi]);
            }
        }
        return o;
    }
    for (int y = 0; y < Ly; ++y)
        for (int x = 0; x < Lx; ++x) {
            double m = -std::numeric_limits<double>::infinity();
            for (int k = std::max(0, y - s1); k <= std::min(Ly - 1, y + s2); ++k) m = std::max(m, f[size_t(k) * Lx + x]);
            a[size_t(y) * Lx + x] = m;
        }
    for (int y = 0; y < Ly; ++y)
        for (int x = 0; x < Lx; ++x) {
            double m = -std::numeric_limits<double>::infinity();
            for (int k = std::max(0, x - s1); k <= std::min(Lx - 1, x + s2); ++k) m = std::max(m, a[size_t(y) * Lx + k]);
            o[size_t(y) * Lx + x] = m;
        }
    return o;
}

// The weights of FITPACK's interpolating spline (s = 0, degree min(3, n - 1); cubic: not-a-knot) through knots kn at
// the points tg (clamped to the knots' range, as fpbisp does): W[j][k], value(tg[j]) = sum_k W[j][k] y[k].
inline std::vector<double> splineWeights(const std::vector<double>& kn, const std::vector<double>& tg) {
    const size_t n = kn.size(), m = tg.size();
    std::vector<double> W(m * n, 0.0);
    if (n == 0) return W;
    auto clampT = [&](double t) { return std::min(std::max(t, kn.front()), kn.back()); };
    if (n < 4) {  // the one polynomial of degree n - 1 through the points (Lagrange)
        for (size_t j = 0; j < m; ++j) {
            const double t = clampT(tg[j]);
            for (size_t k = 0; k < n; ++k) {
                double w = 1;
                for (size_t i = 0; i < n; ++i)
                    if (i != k) w *= (t - kn[i]) / (kn[k] - kn[i]);
                W[j * n + k] = w;
            }
        }
        return W;
    }
    // second derivatives M from A M = B y; A: the interior equations and not-a-knot at both ends
    std::vector<double> h(n - 1);
    for (size_t i = 0; i + 1 < n; ++i) h[i] = kn[i + 1] - kn[i];
    std::vector<double> A(n * n, 0.0), B(n * n, 0.0);
    A[0 * n + 0] = h[1], A[0 * n + 1] = -(h[0] + h[1]), A[0 * n + 2] = h[0];
    for (size_t i = 1; i + 1 < n; ++i) {
        A[i * n + i - 1] = h[i - 1], A[i * n + i] = 2 * (h[i - 1] + h[i]), A[i * n + i + 1] = h[i];
        B[i * n + i + 1] = 6 / h[i], B[i * n + i] = -6 / h[i] - 6 / h[i - 1], B[i * n + i - 1] = 6 / h[i - 1];
    }
    A[(n - 1) * n + n - 3] = h[n - 2], A[(n - 1) * n + n - 2] = -(h[n - 3] + h[n - 2]), A[(n - 1) * n + n - 1] = h[n - 3];
    // solve A X = B (Gaussian elimination with partial pivoting): X = d M / d y
    std::vector<size_t> perm(n);
    for (size_t i = 0; i < n; ++i) perm[i] = i;
    for (size_t c = 0; c < n; ++c) {
        size_t p = c;
        for (size_t r = c + 1; r < n; ++r)
            if (std::fabs(A[r * n + c]) > std::fabs(A[p * n + c])) p = r;
        if (p != c)
            for (size_t k = 0; k < n; ++k) std::swap(A[c * n + k], A[p * n + k]), std::swap(B[c * n + k], B[p * n + k]);
        for (size_t r = c + 1; r < n; ++r) {
            const double f = A[r * n + c] / A[c * n + c];
            if (f == 0) continue;
            for (size_t k = c; k < n; ++k) A[r * n + k] -= f * A[c * n + k];
            for (size_t k = 0; k < n; ++k) B[r * n + k] -= f * B[c * n + k];
        }
    }
    std::vector<double> X(n * n);
    for (size_t r = n; r-- > 0;) {
        size_t end = n;
        while (end > r + 1 && A[r * n + end - 1] == 0.0) --end;
        for (size_t k = 0; k < n; ++k) {
            double s = B[r * n + k];
            for (size_t c = r + 1; c < end; ++c) s -= A[r * n + c] * X[c * n + k];
            X[r * n + k] = s / A[r * n + r];
        }
    }
    for (size_t j = 0; j < m; ++j) {
        const double t = clampT(tg[j]);
        size_t i = size_t(std::upper_bound(kn.begin(), kn.end(), t) - kn.begin());
        i = i == 0 ? 0 : std::min(i - 1, n - 2);
        const double hi = h[i], a = kn[i + 1] - t, b = t - kn[i];
        for (size_t k = 0; k < n; ++k) {
            const double Mi = X[i * n + k], Mj = X[(i + 1) * n + k];
            double w = Mi * a * a * a / (6 * hi) + Mj * b * b * b / (6 * hi) - Mi * hi / 6 * a - Mj * hi / 6 * b;
            if (k == i) w += a / hi;
            if (k == i + 1) w += b / hi;
            W[j * n + k] = w;
        }
    }
    return W;
}
namespace detail {

// Precomputed 1-D not-a-knot cubic spline factorization (or identity / Lagrange fallback for n < 4)
// mapping n knots to m target points in O(n + m) time instead of a dense O(n^3) matrix solve.
struct SplineAxisPlan {
    struct EvalPt {
        size_t i = 0;
        double c0 = 0.0, c1 = 0.0, d0 = 0.0, d1 = 0.0;
    };
    size_t n = 0, m = 0, K = 0;
    bool identity = false;
    bool lagrange = false;
    std::vector<double> W;         // (m x n) weights when lagrange (n < 4)
    std::vector<double> sixInvH;   // size n - 1
    std::vector<double> mult;      // size K = n - 2
    std::vector<double> sup;       // size K
    std::vector<double> invPivot;  // size K
    double m0_c1 = 0.0, m0_c2 = 0.0;
    double mn_c1 = 0.0, mn_c2 = 0.0;
    std::vector<EvalPt> eval;      // size m

    SplineAxisPlan(const std::vector<double>& kn, const std::vector<double>& tg)
        : n(kn.size()), m(tg.size()) {
        if (n == 0 || m == 0) return;
        if (n == m && std::equal(kn.begin(), kn.end(), tg.begin())) {
            identity = true;
            return;
        }
        if (n < 4) {
            lagrange = true;
            W = splineWeights(kn, tg);
            return;
        }
        K = n - 2;
        std::vector<double> h(n - 1);
        sixInvH.resize(n - 1);
        for (size_t i = 0; i + 1 < n; ++i) {
            h[i] = kn[i + 1] - kn[i];
            sixInvH[i] = 6.0 / h[i];
        }

        // Eliminating M[0] and M[n-1] via the not-a-knot end equations reduces A M = B y
        // to an (n-2)x(n-2) tridiagonal system that is strictly diagonally dominant for all h_i > 0.
        std::vector<double> sub(K, 0.0), diag(K, 0.0);
        sup.assign(K, 0.0);
        m0_c1 = (h[0] + h[1]) / h[1];
        m0_c2 = -h[0] / h[1];
        mn_c1 = (h[n - 3] + h[n - 2]) / h[n - 3];
        mn_c2 = -h[n - 2] / h[n - 3];

        diag[0] = (h[0] + h[1]) * (h[0] + 2.0 * h[1]) / h[1];
        sup[0] = (h[1] * h[1] - h[0] * h[0]) / h[1];
        for (size_t k = 1; k + 1 < K; ++k) {
            const size_t i = k + 1;
            sub[k] = h[i - 1];
            diag[k] = 2.0 * (h[i - 1] + h[i]);
            sup[k] = h[i];
        }
        sub[K - 1] = (h[n - 3] * h[n - 3] - h[n - 2] * h[n - 2]) / h[n - 3];
        diag[K - 1] = (h[n - 3] + h[n - 2]) * (2.0 * h[n - 3] + h[n - 2]) / h[n - 3];

        mult.assign(K, 0.0);
        invPivot.resize(K);
        invPivot[0] = 1.0 / diag[0];
        for (size_t k = 1; k < K; ++k) {
            mult[k] = sub[k] * invPivot[k - 1];
            invPivot[k] = 1.0 / (diag[k] - mult[k] * sup[k - 1]);
        }

        eval.resize(m);
        for (size_t j = 0; j < m; ++j) {
            const double t = std::min(std::max(tg[j], kn.front()), kn.back());
            size_t i = size_t(std::upper_bound(kn.begin(), kn.end(), t) - kn.begin());
            i = (i == 0) ? 0 : std::min(i - 1, n - 2);
            const double hi = h[i], a = kn[i + 1] - t, b = t - kn[i];
            eval[j] = {i, a / hi, b / hi, a * (a * a - hi * hi) / (6.0 * hi), b * (b * b - hi * hi) / (6.0 * hi)};
        }
    }
};

}  // namespace detail

// RectBivariateSpline(ky, kx, z)(ty, tx): z (ny x nx) interpolated onto ty x tx, one axis after the other.
inline std::vector<double> splineGrid(const std::vector<double>& z, const std::vector<double>& ky, const std::vector<double>& kx,
                                      const std::vector<double>& ty, const std::vector<double>& tx) {
    const size_t ny = ky.size(), nx = kx.size(), NY = ty.size(), NX = tx.size();
    if (ny == 0 || nx == 0 || NY == 0 || NX == 0) return std::vector<double>(NY * NX, 0.0);

    const detail::SplineAxisPlan ax(kx, tx), ay(ky, ty);
    if (ax.identity && ay.identity)
        return z.size() == ny * nx ? z : std::vector<double>(z.begin(), z.begin() + ny * nx);

    // Pass 1: interpolate each row along X.
    std::vector<double> midBuf;
    const double* midPtr = z.data();
    if (!ax.identity) {
        midBuf.resize(ny * NX);
        if (ax.lagrange) {
            for (size_t r = 0; r < ny; ++r) {
                const double* y = &z[r * nx];
                double* dst = &midBuf[r * NX];
                for (size_t j = 0; j < NX; ++j) {
                    double s = 0.0;
                    for (size_t k = 0; k < nx; ++k) s += ax.W[j * nx + k] * y[k];
                    dst[j] = s;
                }
            }
        } else {
            const size_t K = ax.K;
            std::vector<double> rhs(K), M(nx);
            for (size_t r = 0; r < ny; ++r) {
                const double* y = &z[r * nx];
                double* dst = &midBuf[r * NX];
                rhs[0] = ax.sixInvH[1] * (y[2] - y[1]) - ax.sixInvH[0] * (y[1] - y[0]);
                for (size_t k = 1; k < K; ++k) {
                    const size_t i = k + 1;
                    const double ri = ax.sixInvH[i] * (y[i + 1] - y[i]) - ax.sixInvH[i - 1] * (y[i] - y[i - 1]);
                    rhs[k] = ri - ax.mult[k] * rhs[k - 1];
                }
                M[K] = rhs[K - 1] * ax.invPivot[K - 1];
                for (size_t k = K - 1; k-- > 0;)
                    M[k + 1] = (rhs[k] - ax.sup[k] * M[k + 2]) * ax.invPivot[k];
                M[0] = ax.m0_c1 * M[1] + ax.m0_c2 * M[2];
                M[nx - 1] = ax.mn_c1 * M[nx - 2] + ax.mn_c2 * M[nx - 3];
                for (size_t j = 0; j < NX; ++j) {
                    const auto& ep = ax.eval[j];
                    const size_t i = ep.i;
                    dst[j] = ep.c0 * y[i] + ep.c1 * y[i + 1] + ep.d0 * M[i] + ep.d1 * M[i + 1];
                }
            }
        }
        midPtr = midBuf.data();
    }

    if (ay.identity) return midBuf;

    // Pass 2: interpolate columns along Y in contiguous horizontal tiles for cache locality and SIMD.
    std::vector<double> out(NY * NX);
    if (ay.lagrange) {
        std::fill(out.begin(), out.end(), 0.0);
        for (size_t i = 0; i < NY; ++i)
            for (size_t r = 0; r < ny; ++r) {
                const double w = ay.W[i * ny + r];
                if (w == 0.0) continue;
                const double* src = midPtr + r * NX;
                double* dst = &out[i * NX];
                for (size_t j = 0; j < NX; ++j) dst[j] += w * src[j];
            }
        return out;
    }

    constexpr size_t kTile = 32;
    const size_t K = ay.K;
    std::vector<double> rhs(K * kTile), M(ny * kTile);
    for (size_t j0 = 0; j0 < NX; j0 += kTile) {
        const size_t nb = std::min(kTile, NX - j0);
        {
            const double* y0 = midPtr + 0 * NX + j0;
            const double* y1 = midPtr + 1 * NX + j0;
            const double* y2 = midPtr + 2 * NX + j0;
            double* r0 = &rhs[0];
            const double s0 = ay.sixInvH[0], s1 = ay.sixInvH[1];
            for (size_t c = 0; c < nb; ++c) r0[c] = s1 * (y2[c] - y1[c]) - s0 * (y1[c] - y0[c]);
        }
        for (size_t k = 1; k < K; ++k) {
            const size_t i = k + 1;
            const double* ym = midPtr + (i - 1) * NX + j0;
            const double* yc = midPtr + i * NX + j0;
            const double* yp = midPtr + (i + 1) * NX + j0;
            const double* prev = &rhs[(k - 1) * kTile];
            double* cur = &rhs[k * kTile];
            const double sa = ay.sixInvH[i - 1], sb = ay.sixInvH[i], mu = ay.mult[k];
            for (size_t c = 0; c < nb; ++c) cur[c] = (sb * (yp[c] - yc[c]) - sa * (yc[c] - ym[c])) - mu * prev[c];
        }
        {
            const double* rLast = &rhs[(K - 1) * kTile];
            double* mLast = &M[K * kTile];
            const double invP = ay.invPivot[K - 1];
            for (size_t c = 0; c < nb; ++c) mLast[c] = rLast[c] * invP;
        }
        for (size_t k = K - 1; k-- > 0;) {
            const double* rk = &rhs[k * kTile];
            const double* mNext = &M[(k + 2) * kTile];
            double* mCur = &M[(k + 1) * kTile];
            const double u = ay.sup[k], invP = ay.invPivot[k];
            for (size_t c = 0; c < nb; ++c) mCur[c] = (rk[c] - u * mNext[c]) * invP;
        }
        {
            const double* m1 = &M[1 * kTile];
            const double* m2 = &M[2 * kTile];
            double* m0 = &M[0];
            const double c1 = ay.m0_c1, c2 = ay.m0_c2;
            for (size_t c = 0; c < nb; ++c) m0[c] = c1 * m1[c] + c2 * m2[c];

            const double* mn2 = &M[(ny - 2) * kTile];
            const double* mn3 = &M[(ny - 3) * kTile];
            double* mn1 = &M[(ny - 1) * kTile];
            const double d1 = ay.mn_c1, d2 = ay.mn_c2;
            for (size_t c = 0; c < nb; ++c) mn1[c] = d1 * mn2[c] + d2 * mn3[c];
        }
        for (size_t yOut = 0; yOut < NY; ++yOut) {
            const auto& ep = ay.eval[yOut];
            const size_t i = ep.i;
            const double* y0 = midPtr + i * NX + j0;
            const double* y1 = midPtr + (i + 1) * NX + j0;
            const double* m0 = &M[i * kTile];
            const double* m1 = &M[(i + 1) * kTile];
            double* dst = &out[yOut * NX + j0];
            const double c0 = ep.c0, c1 = ep.c1, d0 = ep.d0, d1 = ep.d1;
            for (size_t c = 0; c < nb; ++c) dst[c] = c0 * y0[c] + c1 * y1[c] + d0 * m0[c] + d1 * m1[c];
        }
    }
    return out;
}

}  // namespace neo2p::s2p
