// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The post-process window's traces (s2p_post.h).
#include "s2p_post.h"
#include "finite_bits.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#ifdef _WIN32
// (windows.h's macros break this file's names: only GlobalMemoryStatusEx, as kernel32 declares it)
namespace { struct MemStatus { unsigned long length, load; unsigned long long totalPhys, availPhys, totalPage, availPage, totalVirtual, availVirtual, availExtended; }; }
static_assert(sizeof(MemStatus) == 64, "MemStatus must be MEMORYSTATUSEX");
extern "C" __declspec(dllimport) int __stdcall GlobalMemoryStatusEx(MemStatus*);
#endif

#include "motion_correct.h"
#include "extract.h"
#if defined(NEO2P_HAVE_MKL) || defined(NEO2P_ACCELERATE)
#include <mkl_cblas.h>
#define NEO2P_POST_CBLAS 1
#endif

namespace s2p::post {

bool correlationMap(const Source& src,const RoiStat& st,int planeNo,
    std::vector<std::vector<float>>& maps,int& usedFrames,std::string& err,
    const std::atomic<bool>& cancel,Progress* progress,int planeLimit,int threads) {
    maps.clear();usedFrames=0;err.clear();
    const int W=src.W,H=src.H,T=src.T,P=std::min(int(src.planes.size()),planeLimit);
    if(W<=0||H<=0||T<1||planeNo<0||planeNo>=P)return err="Invalid correlation source",false;
    Progress local;Progress& prog=progress?*progress:local;
    const int stride = std::max(1, (T + 5999) / 6000), nf = (T + stride - 1) / stride;
    const size_t px = size_t(W) * H, all = px * size_t(P);
    double lamSum = 0;
    for (size_t k = 0; k < st.lam.size(); ++k) lamSum += st.lam[k];
    if (!(lamSum > 0) || st.xpix.size() != st.lam.size() || st.ypix.size() != st.lam.size()) {
        err = "The ROI has no pixels";
        return false;
    }
    neo2p::core::motion::ThreadPool pool(threads);
    // Workers as memory allows: each holds 48 bytes per pixel of all planes (sums in double, counts, the frame) and
    // the reader's scratch (about 10 floats per pixel of one plane). The budget: 40% of the free memory (1.2 GB
    // where it cannot be asked), so that several planes do not fall back to a single worker on a large machine.
    double budget = 1.2e9;
#ifdef _WIN32
    {MemStatus ms{};ms.length=sizeof(ms);if(GlobalMemoryStatusEx(&ms))budget=std::max(budget,0.4*double(ms.availPhys));}
#endif
    const double perWorker = double(all) * 48.0 + double(px) * 40.0;
    const int nw = std::clamp(int(budget / perWorker), 1, std::min(nf, std::max(1, pool.size())));
    struct Acc {
        std::vector<double> sx, sxx, sxy;
        std::vector<double> sy, syy;
        std::vector<int> count;
        int frames = 0;
    };
    std::vector<Acc> acc(static_cast<size_t>(nw));
    std::vector<int> which(static_cast<size_t>(P));
    for (int k = 0; k < P; ++k) which[size_t(k)] = k;
    prog.set("Correlation map: reading frames", nf);
    pool.run(nw, [&](int wid) {
        Acc& a = acc[size_t(wid)];
        a.sx.assign(all, 0.0), a.sxx.assign(all, 0.0), a.sxy.assign(all, 0.0);
        a.sy.resize(all), a.syy.resize(all), a.count.resize(all);
        std::vector<float> buf(all);
        std::vector<float*> bufs(static_cast<size_t>(P));
        for (int k = 0; k < P; ++k) bufs[size_t(k)] = buf.data() + size_t(k) * px;
        const float* own = bufs[size_t(planeNo)];
        for (int k = wid; k < nf && !cancel; k += nw) {
            if (src.read(k * stride, which, bufs, {}, true)) {
                double y = 0, weight = 0;
                for (size_t j = 0; j < st.xpix.size(); ++j) {
                    const int x = st.xpix[j], yy = st.ypix[j];
                    if (x < 0 || x >= W || yy < 0 || yy >= H) continue;
                    const float v = own[size_t(yy) * W + x];
                    if (neo2p::core::finiteBits(v)) y += double(st.lam[j]) * v, weight += st.lam[j];
                }
                if (!(weight > 0)) { ++prog.done; continue; }
                y /= weight;
                ++a.frames;
                const float* v = buf.data();
                double* sx = a.sx.data();
                double* sxx = a.sxx.data();
                double* sxy = a.sxy.data();
                for (size_t i = 0; i < all; ++i) {
                    if (!neo2p::core::finiteBits(v[i])) continue;
                    a.sy[i] += y, a.syy[i] += y * y, ++a.count[i];
                    const double x = v[i];
                    sx[i] += x, sxx[i] += x * x, sxy[i] += x * y;
                }
            }
            ++prog.done;
        }
    });
    if (cancel) return err="Canceled",false;
    int frames = 0;
    for (const Acc& a : acc) frames += a.frames;
    if (frames < 10) {
        err = "Too few frames could be read";
        return false;
    }
    maps.assign(size_t(P), std::vector<float>(px, std::numeric_limits<float>::quiet_NaN()));
    for (size_t i = 0; i < all; ++i) {
        double sx = 0, sxx = 0, sxy = 0, sy = 0, syy = 0;
        int n = 0;
        for (const Acc& a : acc) {
            sx += a.sx[i], sxx += a.sxx[i], sxy += a.sxy[i];
            sy += a.sy[i], syy += a.syy[i], n += a.count[i];
        }
        if (n < 10) continue;
        const double vy = syy - sy * sy / n;
        const double vx = sxx - sx * sx / n, cov = sxy - sx * sy / n;
        if (vx > 0 && vy > 0) maps[i / px][i % px] = float(cov / std::sqrt(vx * vy));
    }
    usedFrames=frames;return true;
}


std::vector<float> runningPercentile(const float* x, int T, int win, double pct) {
    std::vector<float> out(size_t(std::max(T, 0)));
    if (T <= 0) return out;
    const double q = std::clamp(pct, 0., 100.) / 100;
    auto at = [&](std::vector<float>& v) {
        const size_t k = size_t(std::nearbyint(q * double(v.size() - 1)));
        std::nth_element(v.begin(), v.begin() + long(k), v.end());
        return v[k];
    };
    std::vector<float> v;
    if (win <= 0 || win >= T) {
        v.assign(x, x + T);
        std::fill(out.begin(), out.end(), at(v));
        return out;
    }
    const int step = std::max(1, win / 10), h = win / 2;
    std::vector<int> ts;
    std::vector<float> vs;
    for (int t = 0;; t += step) {
        t = std::min(t, T - 1);
        const int a = std::max(0, t - h), b = std::min(T, t + h + 1);
        v.assign(x + a, x + b);
        ts.push_back(t), vs.push_back(at(v));
        if (t == T - 1) break;
    }
    for (size_t k = 0; k + 1 < ts.size(); ++k)
        for (int t = ts[k]; t <= ts[k + 1]; ++t) {
            const float u = float(t - ts[k]) / float(std::max(1, ts[k + 1] - ts[k]));
            out[size_t(t)] = vs[k] + (vs[k + 1] - vs[k]) * u;
        }
    if (ts.size() == 1) out[0] = vs[0];
    return out;
}

void smooth(float* x, int T, int w) {
    if (w <= 1 || T <= 1) return;
    std::vector<double> c(size_t(T) + 1, 0);
    for (int t = 0; t < T; ++t) c[size_t(t) + 1] = c[size_t(t)] + x[t];
    const int h = w / 2;
    for (int t = 0; t < T; ++t) {
        const int a = std::max(0, t - h), b = std::min(T, t - h + w);
        x[t] = float((c[size_t(b)] - c[size_t(a)]) / double(b - a));
    }
}

int medianWindow(int T, int w) {
    if (w <= 1 || T <= 1) return 0;
    return w % 2 == 0 ? w + 1 : w;
}

void median(float* x, int T, int w) {
    w = medianWindow(T, w);
    if (w == 0) return;
    const int h = w / 2;
    const std::vector<float> in(x, x + T);
    const float* p = in.data();
    auto ce = [](float& a, float& b) {
        const float lo = std::min(a, b), hi = std::max(a, b);
        a = lo, b = hi;
    };
    if (w == 3 && T >= 3) {
        auto med3 = [&](int a) {
            float v0 = p[a], v1 = p[a + 1], v2 = p[a + 2];
            ce(v0, v1), ce(v1, v2), ce(v0, v1);
            return v1;
        };
        const float mFirst = med3(0), mLast = med3(T - 3);
        x[0] = mFirst;
        for (int t = 1; t < T - 1; ++t) x[t] = med3(t - 1);
        x[T - 1] = mLast;
        return;
    }
    if (w == 5 && T >= 5) {
        auto med5 = [&](int a) {
            float v0 = p[a], v1 = p[a + 1], v2 = p[a + 2], v3 = p[a + 3], v4 = p[a + 4];
            ce(v0, v1), ce(v3, v4), ce(v0, v3), ce(v1, v4), ce(v1, v2), ce(v2, v3), ce(v1, v2);
            return v2;
        };
        const float mFirst = med5(0), mLast = med5(T - 5);
        x[0] = x[1] = mFirst;
        for (int t = 2; t < T - 2; ++t) x[t] = med5(t - 2);
        x[T - 2] = x[T - 1] = mLast;
        return;
    }
    std::vector<float> buf(static_cast<size_t>(w));
    for (int t = 0; t < T; ++t) {
        // w frames around t; near an end the w frames at that end (not fewer: a jump in the first or last frame would
        // be half of two there); a trace shorter than w, all of it
        const int a = std::clamp(t - h, 0, std::max(0, T - w)), b = std::min(T, a + w);
        const int n = b - a;
        std::copy(in.begin() + a, in.begin() + b, buf.begin());
        std::nth_element(buf.begin(), buf.begin() + n / 2, buf.begin() + n);
        float m = buf[size_t(n / 2)];
        if (n % 2 == 0) m = 0.5f * (m + *std::max_element(buf.begin(), buf.begin() + n / 2));  // an even count: the two middle ones
        x[t] = m;
    }
}

int savitzkyGolayWindow(int T, int w, int order) {
    order = std::clamp(order, 0, 10);
    if (w <= order + 1) return 0;
    if (w % 2 == 0) ++w;
    return T < w ? 0 : w;
}

static std::vector<double> savitzkyGolayMatrix(int w, int order) {
    const int h = w / 2, m = order + 1;
    std::vector<double> A(size_t(w) * m);
    for (int i = 0; i < w; ++i) {
        const double u = double(i - h) / h;
        double v = 1;
        for (int j = 0; j < m; ++j) A[size_t(i) * m + j] = v, v *= u;
    }
    for (int pass = 0; pass < 2; ++pass)
        for (int c = 0; c < m; ++c) {
            for (int p = 0; p < c; ++p) {
                double d = 0;
                for (int i = 0; i < w; ++i) d += A[size_t(i) * m + c] * A[size_t(i) * m + p];
                for (int i = 0; i < w; ++i) A[size_t(i) * m + c] -= d * A[size_t(i) * m + p];
            }
            double nn = 0;
            for (int i = 0; i < w; ++i) nn += A[size_t(i) * m + c] * A[size_t(i) * m + c];
            nn = std::sqrt(nn);
            if (nn < 1e-12) return {};
            for (int i = 0; i < w; ++i) A[size_t(i) * m + c] /= nn;
        }
    std::vector<double> P(size_t(w) * w, 0);
    for (int i = 0; i < w; ++i)
        for (int k = 0; k < w; ++k)
            for (int a = 0; a < m; ++a) P[size_t(i) * w + k] += A[size_t(i) * m + a] * A[size_t(k) * m + a];
    return P;
}

static void applySavitzkyGolay(float* x, int T, int w, const std::vector<double>& P, std::vector<float>& in) {
    if (P.empty()) return;
    const int h = w / 2;
    in.assign(x, x + T);
    const float* src = in.data();
    for (int t = 0; t < h; ++t) {
        const double* prow = P.data() + size_t(t) * w;
        double s = 0;
        for (int k = 0; k < w; ++k) s += prow[k] * src[k];
        x[t] = float(s);
    }
    const double* mid = P.data() + size_t(h) * w;
    for (int t = h; t < T - h; ++t) {
        const float* win = src + (t - h);
        double s = 0;
        for (int k = 0; k < w; ++k) s += mid[k] * win[k];
        x[t] = float(s);
    }
    for (int t = T - h; t < T; ++t) {
        const double* prow = P.data() + size_t(t - (T - w)) * w;
        const float* win = src + (T - w);
        double s = 0;
        for (int k = 0; k < w; ++k) s += prow[k] * win[k];
        x[t] = float(s);
    }
}

void savitzkyGolay(float* x, int T, int w, int order) {
    order = std::clamp(order, 0, 10);
    w = savitzkyGolayWindow(T, w, order);
    if (w == 0) return;
    const std::vector<double> P = savitzkyGolayMatrix(w, order);
    std::vector<float> in;
    applySavitzkyGolay(x, T, w, P, in);
}

void scale(float* x, int T, int mode) {
    if (mode == kNoScale || T <= 0) return;
    if (mode == kZScore) {
        double s = 0, s2 = 0;
        for (int t = 0; t < T; ++t) s += x[t];
        const double m = s / T;
        for (int t = 0; t < T; ++t) s2 += (x[t] - m) * (x[t] - m);
        const double sd = std::sqrt(s2 / std::max(1, T - 1));
        for (int t = 0; t < T; ++t) x[t] = sd > 0 ? float((x[t] - m) / sd) : 0.f;
        return;
    }
    const auto [lo, hi] = std::minmax_element(x, x + T);
    const float a = *lo, d = *hi - *lo;
    for (int t = 0; t < T; ++t) x[t] = d > 0 ? (x[t] - a) / d : 0.f;
}

int autoClusters(int n);
static std::vector<int> clusterOrder(const float* x, int n, int T, unsigned seed, bool chain, int clusters, std::vector<int>* labels = nullptr,
                                     int threads = 0) {
    std::vector<int> order(size_t(std::max(n, 0)));
    for (int i = 0; i < n; ++i) order[size_t(i)] = i;
    if (n < 4 || T < 2) return order;
    // z-scored, binned (parallel across traces)
    const int B = std::min(T, 1000);
    std::vector<double> z(size_t(n) * B, 0);
    neo2p::core::motion::ThreadPool pool(threads);
    pool.run(n, [&](int i) {
        double* r = &z[size_t(i) * B];
        const float* xi = x + size_t(i) * T;
        for (int b = 0; b < B; ++b) {
            const int a = int(int64_t(b) * T / B), e = std::max(a + 1, int(int64_t(b + 1) * T / B));
            double s = 0;
            for (int t = a; t < e; ++t) s += std::isfinite(xi[t]) ? xi[t] : 0.f;
            r[b] = s / (e - a);
        }
        double m = 0, v = 0;
        for (int b = 0; b < B; ++b) m += r[b];
        m /= B;
        for (int b = 0; b < B; ++b) v += (r[b] - m) * (r[b] - m);
        const double sd = std::sqrt(v / B);
        for (int b = 0; b < B; ++b) r[b] = sd > 0 ? (r[b] - m) / sd : 0;
    });
    // a small deterministic generator (xorshift) for the random starts
    uint64_t st = 0x9E3779B97F4A7C15ull ^ seed;
    auto rnd = [&]() {
        st ^= st << 13, st ^= st >> 7, st ^= st << 17;
        return double(st >> 11) / double(1ull << 53);
    };
    // randomized PCA: Z (B x k) spans the main right singular vectors; scores = z Z (n x k)
    const int k = std::min({32, n - 1, B - 1});
    std::vector<double> Z(size_t(B) * k), Y(size_t(n) * k);
    for (double& q : Z) q = rnd() - 0.5;
    auto orth = [](std::vector<double>& M, int rows, int cols) {  // modified Gram-Schmidt on the columns
        for (int c = 0; c < cols; ++c) {
            for (int p = 0; p < c; ++p) {
                double d = 0;
                for (int r = 0; r < rows; ++r) d += M[size_t(r) * cols + c] * M[size_t(r) * cols + p];
                for (int r = 0; r < rows; ++r) M[size_t(r) * cols + c] -= d * M[size_t(r) * cols + p];
            }
            double nn = 0;
            for (int r = 0; r < rows; ++r) nn += M[size_t(r) * cols + c] * M[size_t(r) * cols + c];
            nn = std::sqrt(nn);
            for (int r = 0; r < rows; ++r) M[size_t(r) * cols + c] = nn > 0 ? M[size_t(r) * cols + c] / nn : 0;
        }
    };
    auto zTimes = [&](const std::vector<double>& R, std::vector<double>& out) {  // out (n x k) = z (n x B) R (B x k)
#ifdef NEO2P_POST_CBLAS
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, k, B, 1.0, z.data(), B, R.data(), k, 0.0, out.data(), k);
#else
        std::fill(out.begin(), out.end(), 0.0);
        for (int i = 0; i < n; ++i)
            for (int b = 0; b < B; ++b) {
                const double v = z[size_t(i) * B + b];
                if (v == 0) continue;
                for (int c = 0; c < k; ++c) out[size_t(i) * k + c] += v * R[size_t(b) * k + c];
            }
#endif
    };
    orth(Z, B, k);
    for (int it = 0; it < 4; ++it) {
        zTimes(Z, Y);
#ifdef NEO2P_POST_CBLAS
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, B, k, n, 1.0, z.data(), B, Y.data(), k, 0.0, Z.data(), k);
#else
        std::fill(Z.begin(), Z.end(), 0.0);  // Z = z^T Y
        for (int i = 0; i < n; ++i)
            for (int b = 0; b < B; ++b) {
                const double v = z[size_t(i) * B + b];
                if (v == 0) continue;
                for (int c = 0; c < k; ++c) Z[size_t(b) * k + c] += v * Y[size_t(i) * k + c];
            }
#endif
        orth(Z, B, k);
    }
    zTimes(Z, Y);
    for (int i = 0; i < n; ++i) {  // unit vectors: k-means on them is on cosine (correlation-like)
        double nn = 0;
        for (int c = 0; c < k; ++c) nn += Y[size_t(i) * k + c] * Y[size_t(i) * k + c];
        nn = std::sqrt(nn);
        for (int c = 0; c < k; ++c) Y[size_t(i) * k + c] = nn > 0 ? Y[size_t(i) * k + c] / nn : 0;
    }
    auto dot = [&](const double* a, const double* b) {
        double d = 0;
        for (int c = 0; c < k; ++c) d += a[c] * b[c];
        return d;
    };
    // k-means++ and Lloyd
    const int C = std::clamp(clusters > 0 ? clusters : autoClusters(n), 2, std::max(2, n));
    std::vector<double> cen(size_t(C) * k);
    std::vector<double> d2(size_t(n), 1e300);
    int first = int(rnd() * n) % n;
    std::copy_n(&Y[size_t(first) * k], k, &cen[0]);
    for (int c = 1; c < C; ++c) {
        double total = 0;
        for (int i = 0; i < n; ++i) {
            double d = 0;
            for (int q = 0; q < k; ++q) d += (Y[size_t(i) * k + q] - cen[size_t(c - 1) * k + q]) * (Y[size_t(i) * k + q] - cen[size_t(c - 1) * k + q]);
            d2[size_t(i)] = std::min(d2[size_t(i)], d);
            total += d2[size_t(i)];
        }
        double r = rnd() * total;
        int pick = n - 1;
        for (int i = 0; i < n; ++i)
            if ((r -= d2[size_t(i)]) <= 0) { pick = i; break; }
        std::copy_n(&Y[size_t(pick) * k], k, &cen[size_t(c) * k]);
    }
    std::vector<int> label(size_t(n), 0);
#ifdef NEO2P_POST_CBLAS
    std::vector<double> scores(size_t(n) * size_t(C));
#endif
    for (int it = 0; it < 50; ++it) {
        bool changed = false;
#ifdef NEO2P_POST_CBLAS
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, C, k, 1.0, Y.data(), k, cen.data(), k, 0.0, scores.data(), C);
        for (int i = 0; i < n; ++i) {
            const double* row = scores.data() + size_t(i) * C;
            int best = 0;
            double bs = row[0];
            for (int c = 1; c < C; ++c)
                if (row[c] > bs) bs = row[c], best = c;
            if (label[size_t(i)] != best) label[size_t(i)] = best, changed = true;
        }
#else
        for (int i = 0; i < n; ++i) {
            int best = 0;
            double bs = -1e300;
            for (int c = 0; c < C; ++c) {
                const double s = dot(&Y[size_t(i) * k], &cen[size_t(c) * k]);
                if (s > bs) bs = s, best = c;
            }
            if (label[size_t(i)] != best) label[size_t(i)] = best, changed = true;
        }
#endif
        std::vector<double> sum(size_t(C) * k, 0);
        std::vector<int> cnt(size_t(C), 0);
        for (int i = 0; i < n; ++i) {
            ++cnt[size_t(label[size_t(i)])];
            for (int q = 0; q < k; ++q) sum[size_t(label[size_t(i)]) * k + q] += Y[size_t(i) * k + q];
        }
        for (int c = 0; c < C; ++c) {
            if (!cnt[size_t(c)]) {  // empty: the trace least like its centre
                int far = 0;
                double fs = 1e300;
                for (int i = 0; i < n; ++i) {
                    const double s = dot(&Y[size_t(i) * k], &cen[size_t(label[size_t(i)]) * k]);
                    if (s < fs) fs = s, far = i;
                }
                std::copy_n(&Y[size_t(far) * k], k, &sum[size_t(c) * k]);
                label[size_t(far)] = c, changed = true;
            }
            double nn = 0;
            for (int q = 0; q < k; ++q) nn += sum[size_t(c) * k + q] * sum[size_t(c) * k + q];
            nn = std::sqrt(nn);
            for (int q = 0; q < k; ++q) cen[size_t(c) * k + q] = nn > 0 ? sum[size_t(c) * k + q] / nn : 0;
        }
        if (!changed && it) break;
    }
    if (labels) *labels = label;
    if (!chain) {  // k-means: the largest cluster first, each trace by its likeness to its cluster's centre
        std::vector<int> size(size_t(C), 0);
        for (int i = 0; i < n; ++i) ++size[size_t(label[size_t(i)])];
        std::vector<int> rank(static_cast<size_t>(C));
        for (int c = 0; c < C; ++c) rank[size_t(c)] = c;
        std::stable_sort(rank.begin(), rank.end(), [&](int a, int b) { return size[size_t(a)] > size[size_t(b)]; });
        std::vector<int> place(static_cast<size_t>(C));
        for (int r = 0; r < C; ++r) place[size_t(rank[size_t(r)])] = r;
        std::vector<double> like(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) like[size_t(i)] = dot(&Y[size_t(i) * k], &cen[size_t(label[size_t(i)]) * k]);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            const int pa = place[size_t(label[size_t(a)])], pb = place[size_t(label[size_t(b)])];
            return pa != pb ? pa < pb : like[size_t(a)] > like[size_t(b)];
        });
        return order;
    }
    // the clusters in a line: cost 1 - cosine between neighbours, the best greedy chain, then 2-opt
    std::vector<double> S(size_t(C) * C);
    for (int a = 0; a < C; ++a)
        for (int b = 0; b < C; ++b) S[size_t(a) * C + b] = 1 - dot(&cen[size_t(a) * k], &cen[size_t(b) * k]);
    auto cost = [&](const std::vector<int>& p) {
        double s = 0;
        for (size_t i = 1; i < p.size(); ++i) s += S[size_t(p[i - 1]) * C + p[i]];
        return s;
    };
    std::vector<int> path;
    double best = 1e300;
    for (int s0 = 0; s0 < C; ++s0) {
        std::vector<int> p = {s0};
        std::vector<char> used(size_t(C), 0);
        used[size_t(s0)] = 1;
        while (int(p.size()) < C) {
            int nb = -1;
            double nc = 1e300;
            for (int c = 0; c < C; ++c)
                if (!used[size_t(c)] && S[size_t(p.back()) * C + c] < nc) nc = S[size_t(p.back()) * C + c], nb = c;
            used[size_t(nb)] = 1, p.push_back(nb);
        }
        const double cs = cost(p);
        if (cs < best) best = cs, path = p;
    }
    for (bool improved = true; improved;) {
        improved = false;
        for (int i = 0; i + 1 < C; ++i)
            for (int j = i + 1; j < C; ++j) {  // reverse path[i..j]
                double before = 0, after = 0;
                if (i > 0) before += S[size_t(path[size_t(i - 1)]) * C + path[size_t(i)]], after += S[size_t(path[size_t(i - 1)]) * C + path[size_t(j)]];
                if (j + 1 < C) before += S[size_t(path[size_t(j)]) * C + path[size_t(j + 1)]], after += S[size_t(path[size_t(i)]) * C + path[size_t(j + 1)]];
                if (after < before - 1e-12) std::reverse(path.begin() + i, path.begin() + j + 1), improved = true;
            }
    }
    std::vector<int> where(static_cast<size_t>(C));
    for (int p = 0; p < C; ++p) where[size_t(path[size_t(p)])] = p;
    // each trace within its cluster: towards the next cluster or the previous one
    std::vector<double> pos(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const int p = where[size_t(label[size_t(i)])];
        const double* y = &Y[size_t(i) * k];
        const double sp = p > 0 ? dot(y, &cen[size_t(path[size_t(p - 1)]) * k]) : 0, sn = p + 1 < C ? dot(y, &cen[size_t(path[size_t(p + 1)]) * k]) : 0;
        pos[size_t(i)] = p + 0.45 * (sn - sp) / (std::fabs(sn) + std::fabs(sp) + 1e-9);
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return pos[size_t(a)] < pos[size_t(b)]; });
    return order;
}

std::vector<int> rastermapOrder(const float* x, int n, int T, int clusters, unsigned seed) { return clusterOrder(x, n, T, seed, true, clusters); }
std::vector<int> kmeansOrder(const float* x, int n, int T, int clusters, unsigned seed, std::vector<int>* labels) {
    return clusterOrder(x, n, T, seed, false, clusters, labels);
}
int autoClusters(int n) { return std::clamp(n / 5, 2, 100); }

void placeEvents(const std::vector<std::pair<double, double>>& local, double start, double span, std::vector<std::pair<double, double>>& out) {
    for (const auto& [a, b] : local) {
        const double lo = std::max(0.0, a), hi = std::min(span, b);
        if (lo < hi || (a == b && a >= 0 && a < span)) out.emplace_back(lo + start, hi + start);
    }
}

double pearson(const float* a, const float* b, int T) {
    double ma = 0, mb = 0;
    for (int t = 0; t < T; ++t) ma += a[t], mb += b[t];
    ma /= std::max(T, 1), mb /= std::max(T, 1);
    double c = 0, va = 0, vb = 0;
    for (int t = 0; t < T; ++t) c += (a[t] - ma) * (b[t] - mb), va += (a[t] - ma) * (a[t] - ma), vb += (b[t] - mb) * (b[t] - mb);
    return va > 0 && vb > 0 ? c / std::sqrt(va * vb) : -2;
}

std::vector<float> process(const std::vector<float>& F, const std::vector<float>& Fneu, const std::vector<float>& spks, int n,
                           int T, const Options& o, std::vector<uint8_t>* floored) {
    const size_t N = size_t(n) * size_t(T);
    if (floored) floored->assign(size_t(std::max(n, 0)), 0);
    std::vector<float> x(N, 0.f);
    neo2p::core::motion::ThreadPool pool(o.threads);
    if (o.signal == kSpikes) {
        if (spks.size() >= N) std::copy(spks.begin(), spks.begin() + long(N), x.begin());
    } else if (o.signal == kFneu) {
        if (Fneu.size() >= N) {
            const float off = float(o.offset);
            pool.run(n, [&](int k) {
                const float* src = &Fneu[size_t(k) * T];
                float* dst = &x[size_t(k) * T];
                for (int t = 0; t < T; ++t) dst[t] = src[t] - off;
            });
        }
    } else if (F.size() >= N) {
        const bool neu = o.signal != kF && Fneu.size() >= N;
        const float off = float(o.offset);
        const float nc = float(o.neucoeff);
        pool.run(n, [&](int k) {
            const float* fk = &F[size_t(k) * T];
            const float* nk = neu ? &Fneu[size_t(k) * T] : nullptr;
            float* dst = &x[size_t(k) * T];
            if (neu) {
                for (int t = 0; t < T; ++t) dst[t] = (fk[t] - off) - nc * (nk[t] - off);
            } else {
                for (int t = 0; t < T; ++t) dst[t] = fk[t] - off;
            }
        });
    }
    // Frames that are not there (NaN: a block the acquisition software filled with zeros, left out by the extraction;
    // 2026-11-01: one spread NaN over the rest of the trace through the moving mean, over all of it through the scaling):
    // put in by the straight line between their neighbours for the baseline and smoothing, NaN again at the end.
    const std::vector<uint8_t> missing = fillMissing(x.data(), n, T);
    if (o.signal != kSpikes && o.medianFrames > 1)  // single frames that jump, before the baseline sees them
        pool.run(n, [&](int k) { median(&x[size_t(k) * T], T, o.medianFrames); });
    if (F.size() >= N && o.signal != kSpikes && o.signal != kFneu) {
        if ((o.signal == kMinusBaseline || o.signal == kDff) && o.baseline != kNoBaseline) {
            if (o.baseline == kMaximin) {
                ExtractOptions eo;
                eo.fs = o.fs, eo.winBaseline = o.winS, eo.sigBaseline = std::max(0.1, o.sigFrames), eo.threads = o.threads;
                // baselineMaximin subtracts F0 in-place: x now holds x - F0 with zero extra copy.
                baselineMaximin(x, n, T, eo);
                if (o.signal == kDff) {
                    // dF/F: over the baseline of F itself (less the offset), not of F - c Fneu .
                    std::vector<float> raw(N);
                    const float off = float(o.offset);
                    pool.run(n, [&](int k) {
                        const float* fk = &F[size_t(k) * T];
                        float* rk = &raw[size_t(k) * T];
                        for (int t = 0; t < T; ++t) rk[t] = fk[t] - off;
                    });
                    fillMissing(raw.data(), n, T);
                    std::vector<float> noise(size_t(n), 0.f);
                    const int nw = std::min(std::max(1, n), pool.size());
                    pool.run(nw, [&](int wid) {
                        std::vector<float> ad(size_t(std::max(0, T - 1)));
                        for (int k = wid; k < n; k += nw) {
                            const float* r = &raw[size_t(k) * T];
                            if (ad.empty()) continue;
                            for (int t = 0; t + 1 < T; ++t) ad[size_t(t)] = std::fabs(r[t + 1] - r[t]);
                            std::nth_element(ad.begin(), ad.begin() + long(ad.size() / 2), ad.end());
                            noise[size_t(k)] = ad[ad.size() / 2] * 1.4826f / 1.41421356f;
                        }
                    });
                    if (o.medianFrames > 1)
                        pool.run(n, [&](int k) { median(&raw[size_t(k) * T], T, o.medianFrames); });
                    std::vector<float> dRaw(N);
                    pool.run(n, [&](int k) {
                        std::copy_n(&raw[size_t(k) * T], T, &dRaw[size_t(k) * T]);
                    });
                    baselineMaximin(dRaw, n, T, eo);
                    const float floorMult = float(std::max(0.0, o.dffFloor));
                    pool.run(n, [&](int k) {
                        const float least = floorMult * noise[size_t(k)];
                        uint8_t fl = 0;
                        float* xk = &x[size_t(k) * T];
                        const float* rk = &raw[size_t(k) * T];
                        const float* dk = &dRaw[size_t(k) * T];
                        for (int t = 0; t < T; ++t) {
                            const float den = rk[t] - dk[t];
                            const float by = std::max(den, least);
                            if (floored && den < least && least > 1e-6f) fl = 1;
                            xk[t] = by > 1e-6f ? xk[t] / by : 0.f;
                        }
                        if (floored && fl) (*floored)[size_t(k)] = 1;
                    });
                }
            } else {
                const int win = o.pctWinS > 0 ? int(std::nearbyint(o.pctWinS * o.fs)) : 0;
                const auto baselineOf = [&](const std::vector<float>& v) {
                    std::vector<float> f0(N);
                    pool.run(n, [&](int k) {
                        const std::vector<float> b = runningPercentile(&v[size_t(k) * T], T, win, o.percentile);
                        std::copy(b.begin(), b.end(), f0.begin() + long(size_t(k) * T));
                    });
                    return f0;
                };
                const std::vector<float> f0 = baselineOf(x);
                if (o.signal == kMinusBaseline) {
                    pool.run(n, [&](int k) {
                        float* xk = &x[size_t(k) * T];
                        const float* f0k = &f0[size_t(k) * T];
                        for (int t = 0; t < T; ++t) xk[t] -= f0k[t];
                    });
                } else {
                    std::vector<float> raw(N);
                    const float off = float(o.offset);
                    pool.run(n, [&](int k) {
                        const float* fk = &F[size_t(k) * T];
                        float* rk = &raw[size_t(k) * T];
                        for (int t = 0; t < T; ++t) rk[t] = fk[t] - off;
                    });
                    fillMissing(raw.data(), n, T);
                    std::vector<float> noise(size_t(n), 0.f);
                    const int nw = std::min(std::max(1, n), pool.size());
                    pool.run(nw, [&](int wid) {
                        std::vector<float> ad(size_t(std::max(0, T - 1)));
                        for (int k = wid; k < n; k += nw) {
                            const float* r = &raw[size_t(k) * T];
                            if (ad.empty()) continue;
                            for (int t = 0; t + 1 < T; ++t) ad[size_t(t)] = std::fabs(r[t + 1] - r[t]);
                            std::nth_element(ad.begin(), ad.begin() + long(ad.size() / 2), ad.end());
                            noise[size_t(k)] = ad[ad.size() / 2] * 1.4826f / 1.41421356f;
                        }
                    });
                    if (o.medianFrames > 1)
                        pool.run(n, [&](int k) { median(&raw[size_t(k) * T], T, o.medianFrames); });
                    const std::vector<float> den = baselineOf(raw);
                    const float floorMult = float(std::max(0.0, o.dffFloor));
                    pool.run(n, [&](int k) {
                        const float least = floorMult * noise[size_t(k)];
                        uint8_t fl = 0;
                        float* xk = &x[size_t(k) * T];
                        const float* f0k = &f0[size_t(k) * T];
                        const float* denk = &den[size_t(k) * T];
                        for (int t = 0; t < T; ++t) {
                            const float by = std::max(denk[t], least);
                            if (floored && denk[t] < least && least > 1e-6f) fl = 1;
                            xk[t] = by > 1e-6f ? (xk[t] - f0k[t]) / by : 0.f;
                        }
                        if (floored && fl) (*floored)[size_t(k)] = 1;
                    });
                }
            }
        }
    }
    const int w = int(std::nearbyint(o.smoothS * o.fs));
    const int sgOrder = std::clamp(o.sgOrder, 0, 10);
    const int sgW = o.smoothMethod == 1 ? savitzkyGolayWindow(T, w, sgOrder) : 0;
    const std::vector<double> sgP = sgW > 0 ? savitzkyGolayMatrix(sgW, sgOrder) : std::vector<double>{};
    const int nw = std::min(std::max(1, n), pool.size());
    pool.run(nw, [&](int wid) {
        std::vector<float> sgScratch;
        for (int k = wid; k < n; k += nw) {
            float* xk = &x[size_t(k) * T];
            if (o.signal != kSpikes && o.smoothMedianFrames > 1) median(xk, T, o.smoothMedianFrames);  // (the gaps filled: missing)
            if (o.smoothMethod == 1) {
                if (sgW > 0) applySavitzkyGolay(xk, T, sgW, sgP, sgScratch);
            } else {
                smooth(xk, T, w);
            }
            scale(xk, T, o.scale);
        }
    });
    restoreMissing(x.data(), n, T, missing);
    return x;
}

Table buildTable(const std::vector<const PlaneData*>& planes, const Options& oIn, const Selection& s) {
    Table tb;
    int T = 0;
    for (const PlaneData* p : planes) T = T ? std::min(T, p->T) : p->T;
    tb.T = T;
    if (T <= 0) return tb;
    Options o = oIn;
    o.scale = kNoScale;  // after the mean
    auto isCell = [](const PlaneData& p, int i) { return p.iscell.size() > size_t(2 * i) && p.iscell[size_t(2 * i)] > 0.5; };
    // Every chosen ROI's processed trace (pool), and each plane's population response (its mean trace).
    std::vector<TableRow> pool;
    std::vector<float> poolV;
    // The frames that are not there (NaN from process()), filled while the rows are averaged, ordered and scaled, and NaN
    // again at the end (2026-11-28: a row with one NaN came out all 0 from the scaling, e.g. every ROI of a plane whose last
    // frame is missing): poolM / valuesM go with poolV / tb.values, 1 = not there.
    std::vector<uint8_t> poolM, valuesM;
    std::vector<std::vector<float>> pop(planes.size());
    for (int pi = 0; pi < int(planes.size()); ++pi) {
        if (s.plane >= 0 && pi != s.plane) continue;
        const PlaneData& p = *planes[size_t(pi)];
        const int n = int(p.stat.size()), Tp = p.T;
        std::vector<int> idx;
        for (int i = 0; i < n; ++i)
            if (s.which == 2 || (s.which == 0) == isCell(p, i)) idx.push_back(i);
        if (idx.empty()) continue;
        auto take = [&](const std::vector<float>& src) {  // the chosen ROIs' traces, the first T frames
            std::vector<float> v;
            if (src.size() < size_t(n) * size_t(Tp)) return v;
            v.resize(idx.size() * size_t(T));
            for (size_t k = 0; k < idx.size(); ++k) std::copy_n(src.begin() + long(size_t(idx[k]) * Tp), T, v.begin() + long(k * T));
            return v;
        };
        std::vector<uint8_t> floored;
        std::vector<float> x = process(take(p.F), take(p.Fneu), take(p.spks), int(idx.size()), T, o, &floored);
        std::vector<uint8_t> miss = fillMissing(x.data(), int(idx.size()), T);
        if (miss.empty()) miss.assign(x.size(), 0);
        pop[size_t(pi)].assign(size_t(T), 0.f);
        for (size_t k = 0; k < idx.size(); ++k)
            for (int t = 0; t < T; ++t) pop[size_t(pi)][size_t(t)] += x[k * T + size_t(t)] / float(idx.size());
        if (s.average) {
            tb.groups.push_back({int(tb.rows.size()), pi});
            TableRow r;
            r.plane = pi, r.roi = -1, r.n = int(idx.size()), r.cell = s.which != 1;
            r.floored = int(std::count(floored.begin(), floored.end(), uint8_t(1)));
            tb.rows.push_back(r);
            tb.values.insert(tb.values.end(), pop[size_t(pi)].begin(), pop[size_t(pi)].end());
            for (int t = 0; t < T; ++t) {  // the mean's frame is not there when no ROI has it
                bool all = true;
                for (size_t k = 0; k < idx.size() && all; ++k) all = miss[k * T + size_t(t)] != 0;
                valuesM.push_back(all ? 1 : 0);
            }
            continue;
        }
        for (size_t k = 0; k < idx.size(); ++k) {
            TableRow r;
            r.plane = pi, r.roi = idx[k], r.cell = isCell(p, idx[k]), r.floored = k < floored.size() ? floored[k] : 0;
            pool.push_back(r);
        }
        poolV.insert(poolV.end(), x.begin(), x.end());
        poolM.insert(poolM.end(), miss.begin(), miss.end());
    }
    // Population coupling: each ROI's trace against the mean of all the others' (the sum of them all less its own)
    if (!s.average && pool.size() >= 3) {
        const size_t n = pool.size();
        std::vector<double> sum(size_t(T), 0.0);
        for (size_t i = 0; i < n; ++i)
            for (int t = 0; t < T; ++t) sum[size_t(t)] += poolV[i * size_t(T) + size_t(t)];
        std::vector<float> others(static_cast<size_t>(T));
        for (size_t i = 0; i < n; ++i) {
            const float* x = &poolV[i * size_t(T)];
            for (int t = 0; t < T; ++t) others[size_t(t)] = float((sum[size_t(t)] - x[t]) / double(n - 1));
            pool[i].coupling = float(pearson(x, others.data(), T));
        }
    }
    // The order: each set of rows (a plane, or all of them mixed) ordered on its own.
    if (!s.average && !pool.empty()) {
        std::vector<std::vector<int>> sets;
        const bool mixed = s.mix && s.sort != 0;
        for (int i = 0; i < int(pool.size()); ++i) {
            if (sets.empty() || (!mixed && pool[size_t(sets.back().back())].plane != pool[size_t(i)].plane)) sets.emplace_back();
            sets.back().push_back(i);
        }
        for (const std::vector<int>& set : sets) tb.maxSet = std::max(tb.maxSet, int(set.size()));
        for (const std::vector<int>& set : sets) {
            const int m = int(set.size());
            std::vector<float> v(size_t(m) * T);
            for (int q = 0; q < m; ++q) std::copy_n(&poolV[size_t(set[size_t(q)]) * T], T, &v[size_t(q) * T]);
            std::vector<int> order, labels;
            if (s.sort == 1) {  // corr: each ROI against its own plane's population response
                std::vector<double> r(static_cast<size_t>(m));
                for (int q = 0; q < m; ++q) r[size_t(q)] = pearson(&v[size_t(q) * T], pop[size_t(pool[size_t(set[size_t(q)])].plane)].data(), T);
                for (int q = 0; q < m; ++q) order.push_back(q);
                std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return r[size_t(a)] > r[size_t(b)]; });
            } else if (s.sort == 2) {
                order = clusterOrder(v.data(), m, T, 1, true, s.clusters, nullptr, oIn.threads);
            } else if (s.sort == 3) {
                order = clusterOrder(v.data(), m, T, 1, false, s.clusters, &labels, oIn.threads);
            } else if (s.sort == 4) {  // population coupling, the highest first (none: last)
                for (int q = 0; q < m; ++q) order.push_back(q);
                const auto c = [&](int q) {
                    const float x = pool[size_t(set[size_t(q)])].coupling;
                    return std::isfinite(x) ? double(x) : -2.0;
                };
                std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return c(a) > c(b); });
            } else {
                for (int q = 0; q < m; ++q) order.push_back(q);
            }
            bool several = false;  // -1 only when the set really holds more than one plane 
            for (int i : set) several |= pool[size_t(i)].plane != pool[size_t(set[0])].plane;
            tb.groups.push_back({int(tb.rows.size()), several ? -1 : pool[size_t(set[0])].plane});
            for (int q : order) {
                if (int(tb.rows.size()) >= s.maxRows) break;
                TableRow r = pool[size_t(set[size_t(q)])];
                if (!labels.empty()) r.cluster = labels[size_t(q)];
                tb.rows.push_back(r);
                tb.values.insert(tb.values.end(), v.begin() + long(size_t(q) * T), v.begin() + long(size_t(q + 1) * T));
                const size_t at = size_t(set[size_t(q)]) * size_t(T);
                valuesM.insert(valuesM.end(), poolM.begin() + long(at), poolM.begin() + long(at + size_t(T)));
            }
        }
    }
    for (size_t r = 0; r < tb.rows.size(); ++r) scale(&tb.values[r * T], T, oIn.scale);
    if (valuesM.size() == tb.values.size())
        for (size_t i = 0; i < valuesM.size(); ++i)
            if (valuesM[i]) tb.values[i] = std::numeric_limits<float>::quiet_NaN();
    return tb;
}

namespace {
const char* const kSignals[] = {"f", "fneu", "corrected", "minus_baseline", "dff", "spikes"};
const char* const kBaselines[] = {"maximin", "percentile", "none"};
const char* const kScales[] = {"none", "zscore", "minmax"};
const char* const kWhich[] = {"cells", "not_cells", "all"};
const char* const kSorts[] = {"default", "corr", "rastermap", "kmeans", "coupling"};
template <size_t N>
bool pick(const nlohmann::json& j, const char* key, const char* const (&names)[N], int& out, std::string& err) {
    if (!j.contains(key)) return true;
    const std::string v = j[key].is_string() ? j[key].get<std::string>() : std::string();
    for (size_t i = 0; i < N; ++i)
        if (v == names[i]) return out = int(i), true;
    err = std::string("unknown ") + key + ": " + j[key].dump();
    return false;
}
}  // namespace

bool fromJson(const nlohmann::json& j, Options& o, Selection& s, std::string& err) {
    try {
        if (!j.is_object()) return err = "the spec is not a JSON object", false;
        int smoothing = o.smoothS > 0 ? o.smoothMethod + 1 : 0;
        const char* const smoothings[] = {"none", "mean", "savgol"};
        if (!pick(j, "signal", kSignals, o.signal, err) || !pick(j, "baseline", kBaselines, o.baseline, err) ||
            !pick(j, "scale", kScales, o.scale, err) || !pick(j, "rois", kWhich, s.which, err) || !pick(j, "sort", kSorts, s.sort, err) ||
            !pick(j, "smoothing", smoothings, smoothing, err))
            return false;
        o.neucoeff = j.value("neucoeff", o.neucoeff);
        o.medianFrames = j.value("median_frames", o.medianFrames);
        o.offset = j.value("offset", o.offset);
        o.dffFloor = j.value("dff_floor_noise", o.dffFloor);
        o.winS = j.value("win_baseline_s", o.winS), o.sigFrames = j.value("sig_baseline_frames", o.sigFrames);
        o.percentile = j.value("percentile", o.percentile), o.pctWinS = j.value("percentile_window_s", o.pctWinS);
        o.smoothS = j.value("smoothing_window_s", o.smoothS), o.sgOrder = j.value("savgol_order", o.sgOrder);
        o.smoothMedianFrames = j.value("smoothing_median_frames", o.smoothMedianFrames);
        if (smoothing == 0) o.smoothS = 0;
        else o.smoothMethod = smoothing - 1;
        s.plane = j.value("plane", s.plane), s.average = j.value("plane_mean", s.average), s.mix = j.value("mix_planes", s.mix);
        s.clusters = std::max(0, j.value("clusters", s.clusters));
        if (o.winS <= 0 || o.sigFrames <= 0 || o.percentile < 0 || o.percentile > 100 || o.pctWinS < 0 || o.smoothS < 0 || o.sgOrder < 0 ||
            o.medianFrames < 0 || o.medianFrames > 999 || o.smoothMedianFrames < 0 || o.smoothMedianFrames > 999 || !(std::fabs(o.offset) <= 65535) ||
            !(o.dffFloor >= 0 && o.dffFloor <= 1000))
            return err = "a setting out of range", false;
        return true;
    } catch (const std::exception& e) {
        return err = std::string("spec: ") + e.what(), false;
    }
}

nlohmann::json toJson(const Options& o, const Selection& s) {
    return {{"signal", kSignals[o.signal]},
            {"neucoeff", o.neucoeff},
            {"offset", o.offset},
            {"dff_floor_noise", o.dffFloor},
            {"median_frames", o.medianFrames},
            {"baseline", kBaselines[o.baseline]},
            {"win_baseline_s", o.winS},
            {"sig_baseline_frames", o.sigFrames},
            {"percentile", o.percentile},
            {"percentile_window_s", o.pctWinS},
            {"smoothing", o.smoothS > 0 ? (o.smoothMethod == 1 ? "savgol" : "mean") : "none"},
            {"smoothing_window_s", o.smoothS},
            {"smoothing_median_frames", o.smoothMedianFrames},
            {"savgol_order", o.sgOrder},
            {"scale", kScales[o.scale]},
            {"plane", s.plane},
            {"rois", kWhich[s.which]},
            {"plane_mean", s.average},
            {"sort", kSorts[s.sort]},
            {"mix_planes", s.mix},
            {"clusters", s.clusters}};
}

}  // namespace s2p::post
