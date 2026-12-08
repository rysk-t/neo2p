// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "day_align.h"
#include "finite_bits.h"
#include "simd_backend.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <limits>

#include "motion_correct.h"

namespace neo2p::core::dayalign {

namespace {

constexpr double kPi = 3.14159265358979323846;
const float kNaN = std::numeric_limits<float>::quiet_NaN();
using cf = std::complex<float>;
using Affine = std::array<double, 6>;

int pow2(int n) {
    int p = 1;
    while (p < n) p <<= 1;
    return p;
}

// Phase correlation of nx x ny images, several pairs' surfaces summed. The peak at d: a(p) = b(p - d).
struct Corr {
    int nx = 0, ny = 0;
    motion::Fft2 fft;
    std::vector<cf> a, b;
    std::vector<float> acc, lp;
    double whiten = 1;

    bool init(int nx_, int ny_, double sigma) {
        nx = nx_, ny = ny_;
        const size_t n = static_cast<size_t>(nx) * static_cast<size_t>(ny);
        a.resize(n), b.resize(n), acc.assign(n, 0.f), lp.resize(n);
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x) {
                const double fx = double(x <= nx / 2 ? x : x - nx) / nx, fy = double(y <= ny / 2 ? y : y - ny) / ny;
                lp[size_t(y) * nx + x] = float(std::exp(-2 * kPi * kPi * sigma * sigma * (fx * fx + fy * fy)));
            }
        return fft.init(nx, ny);
    }
    void clear() { std::fill(acc.begin(), acc.end(), 0.f); }
    void add(const float* A, const float* B) {
        const size_t n = a.size();
        for (size_t i = 0; i < n; ++i) a[i] = cf(A[i], 0.f), b[i] = cf(B[i], 0.f);
        fft.forward(a.data());
        fft.forward(b.data());
        double mean = 0;
        for (size_t i = 0; i < n; ++i) mean += double(std::abs(a[i])) * double(std::abs(b[i]));
        const float eps = float(1e-3 * mean / double(n)) + 1e-30f;
        const float w = float(whiten);
        for (size_t i = 0; i < n; ++i) a[i] = a[i] * std::conj(b[i]) * (lp[i] / std::pow(std::abs(a[i]) * std::abs(b[i]) + eps, w));
        fft.inverse(a.data());
        for (size_t i = 0; i < n; ++i) acc[i] += a[i].real();
    }
    float at(int dx, int dy) const { return acc[size_t((dy % ny + ny) % ny) * nx + size_t((dx % nx + nx) % nx)]; }
    // The highest value within |dx| <= mx, |dy| <= my, its position to a fraction of a pixel (a parabola through
    // the peak and its two neighbours on each axis).
    float peak(int mx, int my, double& dx, double& dy) const {
        mx = std::min(mx, nx / 2 - 1), my = std::min(my, ny / 2 - 1);
        float best = -1e30f;
        int bx = 0, by = 0;
        for (int y = -my; y <= my; ++y)
            for (int x = -mx; x <= mx; ++x) {
                const float v = at(x, y);
                if (v > best) best = v, bx = x, by = y;
            }
        auto sub = [](float l, float c, float r) {
            const double den = double(l) - 2.0 * c + r;
            return den < 0 ? std::clamp(0.5 * (double(l) - r) / den, -0.5, 0.5) : 0.0;
        };
        dx = bx + sub(at(bx - 1, by), best, at(bx + 1, by));
        dy = by + sub(at(bx, by - 1), best, at(bx, by + 1));
        return best;
    }
};

bool sample(const double* img, int H, int W, double x, double y, double& v) {
    if (!finiteBits(x) || !finiteBits(y) || !(x >= 0 && y >= 0 && x <= W - 1 && y <= H - 1)) return false;
    const int x0 = std::min(int(x), W - 2 < 0 ? 0 : W - 2), y0 = std::min(int(y), H - 2 < 0 ? 0 : H - 2);
    const int x1 = std::min(x0 + 1, W - 1), y1 = std::min(y0 + 1, H - 1);
    const double fx = x - x0, fy = y - y0;
    const double* r0 = img + size_t(y0) * W;
    const double* r1 = img + size_t(y1) * W;
    auto row = [&](const double* r) { return fx == 0 ? r[x0] : fx == 1 ? r[x1] : r[x0] * (1 - fx) + r[x1] * fx; };
    v = fy == 0 ? row(r0) : fy == 1 ? row(r1) : row(r0) * (1 - fy) + row(r1) * fy;
    return finiteBits(v);
}

// img resampled at the map's positions (NaN: no sample).
std::vector<float> warp(const std::vector<double>& img, const Map& m) {
    std::vector<float> out(img.size(), kNaN);
    for (size_t i = 0; i < out.size(); ++i) {
        double v;
        if (sample(img.data(), m.H, m.W, m.sx[i], m.sy[i], v)) out[i] = float(v);
    }
    return out;
}

double correlation(const std::vector<double>& a, const std::vector<float>& b) {
    double sa = 0, sb = 0, ab = 0, aa = 0, bb = 0;
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (neo2p::core::finiteBits(a[i]) && neo2p::core::finiteBits(b[i])) sa += a[i], sb += b[i], ++n;
    if (n < 16) return 0;
    sa /= double(n), sb /= double(n);
    for (size_t i = 0; i < a.size(); ++i)
        if (neo2p::core::finiteBits(a[i]) && neo2p::core::finiteBits(b[i]))
            ab += (a[i] - sa) * (b[i] - sb), aa += (a[i] - sa) * (a[i] - sa), bb += (b[i] - sb) * (b[i] - sb);
    return aa > 0 && bb > 0 ? ab / std::sqrt(aa * bb) : 0;
}

// A cosine ramp over the first and last `edge` of n samples.
float taper(int i, int n, int edge) {
    const int d = std::min(i, n - 1 - i);
    return d >= edge ? 1.f : float(0.5 - 0.5 * std::cos(kPi * (d + 0.5) / edge));
}

Map affineMap(const Affine& a, int H, int W) {
    Map m;
    m.H = H, m.W = W;
    m.sx.resize(size_t(H) * W), m.sy.resize(size_t(H) * W);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const double sx = a[0] * x + a[1] * y + a[2], sy = a[3] * x + a[4] * y + a[5];
            const bool in = finiteBits(sx) && finiteBits(sy) && sx >= 0 && sy >= 0 && sx <= W - 1 && sy <= H - 1;
            m.sx[size_t(y) * W + x] = in ? float(sx) : kNaN, m.sy[size_t(y) * W + x] = in ? float(sy) : kNaN;
        }
    return m;
}

struct Grid {
    int B = 0, gx = 0, gy = 0;
    std::vector<int> x0, y0;
};
Grid makeGrid(int H, int W, int B) {
    Grid g;
    g.B = B;
    const int step = B / 2;
    g.gx = (W - B + step - 1) / step + 1, g.gy = (H - B + step - 1) / step + 1;
    for (int j = 0; j < g.gx; ++j) g.x0.push_back(g.gx > 1 ? int(std::lround(double(j) * (W - B) / (g.gx - 1))) : 0);
    for (int i = 0; i < g.gy; ++i) g.y0.push_back(g.gy > 1 ? int(std::lround(double(i) * (H - B) / (g.gy - 1))) : 0);
    return g;
}

struct BlockShift {
    double dx = 0, dy = 0, peak = 0;
    bool ok = false;
};
// Each block of the warped images against the reference's: a feature at the reference's q is at q + d in the warped.
std::vector<BlockShift> measure(const std::vector<std::vector<double>>& ref, const std::vector<std::vector<float>>& warped, int W,
                                const Grid& g, Corr& c) {
    const int B = g.B, lim = B / 4;
    std::vector<float> hann(static_cast<size_t>(B)), a(size_t(B) * B), b(size_t(B) * B);
    for (int i = 0; i < B; ++i) hann[size_t(i)] = float(0.5 - 0.5 * std::cos(2 * kPi * (i + 0.5) / B));
    std::vector<BlockShift> out(size_t(g.gx) * g.gy);
    for (int i = 0; i < g.gy; ++i)
        for (int j = 0; j < g.gx; ++j) {
            BlockShift& s = out[size_t(i) * g.gx + j];
            c.clear();
            double cover = 1;
            for (size_t t = 0; t < ref.size(); ++t) {
                double ma = 0, mb = 0;
                int n = 0;
                for (int y = 0; y < B; ++y)
                    for (int x = 0; x < B; ++x) {
                        const size_t p = size_t(g.y0[size_t(i)] + y) * W + size_t(g.x0[size_t(j)] + x);
                        if (finiteBits(warped[t][p]) && finiteBits(ref[t][p])) ma += warped[t][p], mb += ref[t][p], ++n;
                    }
                cover = double(n) / (double(B) * B);
                if (n) ma /= n, mb /= n;
                for (int y = 0; y < B; ++y)
                    for (int x = 0; x < B; ++x) {
                        const size_t p = size_t(g.y0[size_t(i)] + y) * W + size_t(g.x0[size_t(j)] + x), q = size_t(y) * B + x;
                        const bool in = finiteBits(warped[t][p]) && finiteBits(ref[t][p]);
                        const float w = hann[size_t(y)] * hann[size_t(x)];
                        a[q] = in ? w * float(warped[t][p] - ma) : 0.f, b[q] = in ? w * float(ref[t][p] - mb) : 0.f;
                    }
                c.add(a.data(), b.data());
            }
            s.peak = c.peak(lim, lim, s.dx, s.dy);
            s.ok = cover >= 0.6 && std::abs(s.dx) < lim - 1 && std::abs(s.dy) < lim - 1 && s.peak > 0;
        }
    return out;
}

// x' and y' as a0 x + a1 y + a2 fitted to the points by least squares; false when they do not span the plane.
bool fitAffine(const std::vector<std::array<double, 4>>& pts, double cx, double cy, Affine& out) {
    double M[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, rx[3] = {0, 0, 0}, ry[3] = {0, 0, 0};
    for (const auto& p : pts) {
        const double v[3] = {p[0] - cx, p[1] - cy, 1};
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) M[i][j] += v[i] * v[j];
            rx[i] += v[i] * p[2], ry[i] += v[i] * p[3];
        }
    }
    const double det = M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) +
                       M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
    const double n = double(pts.size());
    if (pts.size() < 6 || !(det > 1e-6 * M[0][0] * M[1][1] * n) || det <= 0) return false;
    auto solve = [&](const double* r, double* s) {
        for (int k = 0; k < 3; ++k) {
            double A[3][3];
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) A[i][j] = j == k ? r[i] : M[i][j];
            s[k] = (A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
                    A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0])) / det;
        }
    };
    double sx[3], sy[3];
    solve(rx, sx), solve(ry, sy);
    out = {sx[0], sx[1], sx[2] - sx[0] * cx - sx[1] * cy, sy[0], sy[1], sy[2] - sy[0] * cx - sy[1] * cy};
    return true;
}

double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::nth_element(v.begin(), v.begin() + std::ptrdiff_t(v.size() / 2), v.end());
    return v[v.size() / 2];
}

}  // namespace

double Result::rotationDeg() const { return std::atan2(affine[3] - affine[1], affine[0] + affine[4]) * 180 / kPi; }
std::array<double, 2> Result::scale() const { return {std::hypot(affine[0], affine[3]), std::hypot(affine[1], affine[4])}; }
std::array<double, 2> Result::centreShift() const {
    const double cx = (W - 1) / 2.0, cy = (H - 1) / 2.0;
    return {affine[0] * cx + affine[1] * cy + affine[2] - cx, affine[3] * cx + affine[4] * cy + affine[5] - cy};
}

bool align(const std::vector<std::vector<double>>& ref, const std::vector<std::vector<double>>& mov, int H, int W, const Options& o,
           Result& r, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    const size_t px = size_t(H) * size_t(W);
    if (ref.empty() || ref.size() != mov.size() || H < 32 || W < 32) return err = "no images to align", false;
    for (size_t t = 0; t < ref.size(); ++t)
        if (ref[t].size() != px || mov[t].size() != px) return err = "the images' sizes differ", false;
    r = Result{};
    r.H = H, r.W = W, r.types = int(ref.size());
    const double cx = (W - 1) / 2.0, cy = (H - 1) / 2.0;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    auto corrOf = [&](const Affine& a) { return correlation(ref[0], warp(mov[0], affineMap(a, H, W))); };
    r.corr[0] = corrOf(r.affine), r.corr[1] = r.corr[2] = r.corr[3] = nan;

    // 1. rotation and shift
    Affine rigid = r.affine;
    {
        const int nx = pow2(W), ny = pow2(H), ex = std::max(1, W / 10), ey = std::max(1, H / 10);
        Corr c;
        if (!(c.whiten = o.whiten, c.init(nx, ny, o.smoothSigma))) return err = "FFT: cannot start", false;
        const size_t n = size_t(nx) * ny;
        std::vector<float> A(n, 0.f);
        std::vector<float> Bf(n, 0.f);
        std::vector<double> tmp(px);
        std::vector<uint8_t> in(px);
        const size_t minOverlap = std::min<size_t>(16, px / 100 + 1);
        auto score = [&](double deg, double& dx, double& dy) {
            const double cs = std::cos(deg * kPi / 180), sn = std::sin(deg * kPi / 180);
            c.clear();
            bool supported = false;
            for (size_t t = 0; t < mov.size(); ++t) {
                double m = 0, meanRef = 0;
                size_t cnt = 0;
                for (int y = 0; y < H; ++y)
                    for (int x = 0; x < W; ++x) {
                        const size_t p = size_t(y) * W + x;
                        in[p] = finiteBits(ref[t][p]) &&
                                sample(mov[t].data(), H, W, cx + cs * (x - cx) - sn * (y - cy), cy + sn * (x - cx) + cs * (y - cy), tmp[p]);
                        if (in[p]) m += tmp[p], meanRef += ref[t][p], ++cnt;
                    }
                if (cnt < minOverlap) continue;
                supported = true;
                m /= double(cnt), meanRef /= double(cnt);
                for (int y = 0; y < H; ++y)
                    for (int x = 0; x < W; ++x) {
                        const size_t p = size_t(y) * W + x;
                        A[size_t(y) * nx + x] = in[p] ? taper(x, W, ex) * taper(y, H, ey) * float(ref[t][p] - meanRef) : 0.f;
                        Bf[size_t(y) * nx + x] = in[p] ? taper(x, W, ex) * taper(y, H, ey) * float(tmp[p] - m) : 0.f;
                    }
                c.add(A.data(), Bf.data());
            }
            if (!supported) return -std::numeric_limits<double>::infinity();
            const double peak = c.peak(W / 2, H / 2, dx, dy);
            for (size_t t = 0; t < mov.size(); ++t) {
                size_t overlap = 0;
                for (int y = 0; y < H; ++y)
                    for (int x = 0; x < W; ++x) {
                        double v;
                        if (finiteBits(ref[t][size_t(y) * W + x]) &&
                            sample(mov[t].data(), H, W, cx + cs * (x - dx - cx) - sn * (y - dy - cy),
                                   cy + sn * (x - dx - cx) + cs * (y - dy - cy), v) && ++overlap >= minOverlap)
                            return peak;
                    }
            }
            return -std::numeric_limits<double>::infinity();
        };
        double best = -std::numeric_limits<double>::infinity(), bdeg = 0, bdx = 0, bdy = 0;
        auto tryAngle = [&](double deg) {
            double dx, dy;
            const double s = score(deg, dx, dy);
            if (s > best) best = s, bdeg = deg, bdx = dx, bdy = dy;
        };
        const double step = o.angleStep > 0 ? o.angleStep : 1;
        tryAngle(0);
        for (double d = step; d <= o.maxAngle + 1e-9; d += step) tryAngle(d), tryAngle(-d);
        const double mid = bdeg, fine = step / 10;
        for (int k = -9; k <= 9; ++k)
            if (k) tryAngle(mid + k * fine);
        if (!finiteBits(best)) return err = "Insufficient valid pixel overlap for alignment", false;
        // ref(p) = mov(c + R (p - d - c))
        const double cs = std::cos(bdeg * kPi / 180), sn = std::sin(bdeg * kPi / 180);
        rigid = {cs, -sn, cx - (cs * (bdx + cx) - sn * (bdy + cy)), sn, cs, cy - (sn * (bdx + cx) + cs * (bdy + cy))};
        r.rigidDeg = bdeg;
        r.corr[1] = corrOf(rigid);
        if (r.corr[1] < r.corr[0]) rigid = {1, 0, 0, 0, 1, 0}, r.rigidDeg = 0;  // no better than as it is
    }
    r.affine = rigid;

    // 2. affine, 3. the blocks
    int B = std::max(32, pow2(o.block));
    while (B > 32 && std::min(H, W) < 2 * B) B /= 2;
    if (std::min(H, W) >= B) {
        const Grid g = makeGrid(H, W, B);
        Corr c;
        if (!(c.whiten = o.whiten, c.init(B, B, o.smoothSigma))) return err = "FFT: cannot start", false;
        auto warpAll = [&](const Map& m) {
            std::vector<std::vector<float>> w;
            for (const auto& img : mov) w.push_back(warp(img, m));
            return w;
        };
        const double half = (B - 1) / 2.0;
        Affine cur = rigid;
        double curCorr = correlation(ref[0], warp(mov[0], affineMap(cur, H, W)));
        for (int round = 0; round < o.rounds; ++round) {
            const std::vector<BlockShift> s = measure(ref, warpAll(affineMap(cur, H, W)), W, g, c);
            std::vector<std::array<double, 4>> pts;  // the reference's x, y and this day's
            for (int i = 0; i < g.gy; ++i)
                for (int j = 0; j < g.gx; ++j) {
                    const BlockShift& b = s[size_t(i) * g.gx + j];
                    if (!b.ok) continue;
                    const double qx = g.x0[size_t(j)] + half, qy = g.y0[size_t(i)] + half, x = qx + b.dx, y = qy + b.dy;
                    pts.push_back({qx, qy, cur[0] * x + cur[1] * y + cur[2], cur[3] * x + cur[4] * y + cur[5]});
                }
            Affine fit = cur;
            bool got = false;
            for (int trim = 0; trim < 4 && fitAffine(pts, cx, cy, fit); ++trim) {
                got = true;
                std::vector<double> res;
                for (const auto& p : pts) res.push_back(std::hypot(fit[0] * p[0] + fit[1] * p[1] + fit[2] - p[2], fit[3] * p[0] + fit[4] * p[1] + fit[5] - p[3]));
                const double thr = std::max(1.0, 3 * 1.4826 * median(res));
                std::vector<std::array<double, 4>> keep;
                for (size_t k = 0; k < pts.size(); ++k)
                    if (res[k] <= thr) keep.push_back(pts[k]);
                if (keep.size() == pts.size()) break;
                pts.swap(keep);
            }
            const double det = fit[0] * fit[4] - fit[1] * fit[3];
            if (!got || !(det > 0.6 && det < 1.6)) break;
            const double fc = correlation(ref[0], warp(mov[0], affineMap(fit, H, W)));
            if (fc < curCorr - 1e-3) break;  // the fit worse than what there was
            // How far the fit moves the image's corners: under 0.02 px, the last round.
            double moved = 0;
            for (int k = 0; k < 4; ++k) {
                const double x = k & 1 ? W - 1 : 0, y = k & 2 ? H - 1 : 0;
                moved = std::max(moved, std::hypot((fit[0] - cur[0]) * x + (fit[1] - cur[1]) * y + fit[2] - cur[2],
                                                   (fit[3] - cur[3]) * x + (fit[4] - cur[4]) * y + fit[5] - cur[5]));
            }
            cur = fit, curCorr = fc, r.fitted = int(pts.size());
            if (moved < 0.02) break;
        }
        r.affine = cur;
        r.corr[2] = curCorr;

        if (o.blocks) {
            const size_t nb = size_t(g.gx) * g.gy;
            r.block = B, r.gx = g.gx, r.gy = g.gy;
            r.bx.resize(nb), r.by.resize(nb), r.dx.assign(nb, 0.f), r.dy.assign(nb, 0.f), r.ok.assign(nb, 0);
            for (int i = 0; i < g.gy; ++i)
                for (int j = 0; j < g.gx; ++j)
                    r.bx[size_t(i) * g.gx + j] = float(g.x0[size_t(j)] + half), r.by[size_t(i) * g.gx + j] = float(g.y0[size_t(i)] + half);
            bool any = false;
            // Each pass measures what the map so far leaves and adds it (a block's shift comes out a little short).
            for (int pass = 0; pass < o.blockPasses; ++pass) {
                r.used = true;
                const std::vector<BlockShift> s = measure(ref, warpAll(pass ? makeMap(r) : affineMap(cur, H, W)), W, g, c);
                std::vector<double> peaks;
                for (const BlockShift& b : s)
                    if (b.ok) peaks.push_back(b.peak);
                const double floor = 0.5 * median(peaks);
                for (size_t k = 0; k < nb; ++k) {
                    const bool ok = s[k].ok && s[k].peak >= floor;
                    if (pass == 0) r.ok[k] = ok;
                    if (!r.ok[k]) r.dx[k] = r.dy[k] = 0;
                    if (!r.ok[k] || !ok) continue;
                    r.dx[k] += float(cur[0] * s[k].dx + cur[1] * s[k].dy), r.dy[k] += float(cur[3] * s[k].dx + cur[4] * s[k].dy);
                }
                // A block more than 2 px from its neighbours' median: not kept.
                {
                    const std::vector<float> dx0 = r.dx, dy0 = r.dy;
                    const std::vector<uint8_t> ok0 = r.ok;
                    for (int i = 0; i < g.gy; ++i)
                        for (int j = 0; j < g.gx; ++j) {
                            const size_t k = size_t(i) * g.gx + j;
                            if (!ok0[k]) continue;
                            std::vector<double> nx, ny;
                            for (int a = std::max(0, i - 1); a <= std::min(g.gy - 1, i + 1); ++a)
                                for (int b = std::max(0, j - 1); b <= std::min(g.gx - 1, j + 1); ++b)
                                    if (ok0[size_t(a) * g.gx + b]) nx.push_back(dx0[size_t(a) * g.gx + b]), ny.push_back(dy0[size_t(a) * g.gx + b]);
                            if (std::hypot(dx0[k] - median(nx), dy0[k] - median(ny)) > 2) r.ok[k] = 0, r.dx[k] = r.dy[k] = 0;
                        }
                }
                // The others: the mean of the neighbours that have a value, outwards from those measured.
                std::vector<uint8_t> have = r.ok;
                any = std::find(have.begin(), have.end(), uint8_t(1)) != have.end();
                for (bool more = any; more;) {
                    more = false;
                    const std::vector<uint8_t> h0 = have;
                    const std::vector<float> dx0 = r.dx, dy0 = r.dy;
                    for (int i = 0; i < g.gy; ++i)
                        for (int j = 0; j < g.gx; ++j) {
                            const size_t k = size_t(i) * g.gx + j;
                            if (h0[k]) continue;
                            double sx = 0, sy = 0;
                            int n = 0;
                            for (int a = std::max(0, i - 1); a <= std::min(g.gy - 1, i + 1); ++a)
                                for (int b = std::max(0, j - 1); b <= std::min(g.gx - 1, j + 1); ++b)
                                    if (h0[size_t(a) * g.gx + b]) sx += dx0[size_t(a) * g.gx + b], sy += dy0[size_t(a) * g.gx + b], ++n;
                            if (n) r.dx[k] = float(sx / n), r.dy[k] = float(sy / n), have[k] = 1, more = true;
                        }
                }
                if (!any) break;
            }
            r.used = any;
            if (any) {
                r.corr[3] = correlation(ref[0], warp(mov[0], makeMap(r)));
                r.used = r.corr[3] > r.corr[2] + o.blockGain;
            }
        }
    }
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

Map makeMap(const Result& r) {
    const int H = r.H, W = r.W;
    const bool field = r.used && r.gx > 0 && r.gy > 0 && r.dx.size() == size_t(r.gx) * r.gy;
    if (!field) return affineMap(r.affine, H, W);
    // Each pixel's place between the blocks' centres.
    auto place = [](int n, int count, const std::vector<float>& c, int stride, std::vector<int>& i0, std::vector<float>& f) {
        i0.resize(size_t(n)), f.resize(size_t(n));
        for (int p = 0; p < n; ++p) {
            int k = 0;
            while (k + 2 < count && c[size_t(k + 1) * stride] <= float(p)) ++k;
            const float lo = c[size_t(k) * stride], hi = count > 1 ? c[size_t(k + 1) * stride] : lo;
            i0[size_t(p)] = k, f[size_t(p)] = hi > lo ? (float(p) - lo) / (hi - lo) : 0.f;  // beyond the outermost centres: carried on
        }
    };
    std::vector<int> jx, iy;
    std::vector<float> fx, fy;
    place(W, r.gx, r.bx, 1, jx, fx);
    place(H, r.gy, r.by, r.gx, iy, fy);
    Map m;
    m.H = H, m.W = W;
    m.sx.resize(size_t(H) * W), m.sy.resize(size_t(H) * W);
    const Affine& a = r.affine;
    for (int y = 0; y < H; ++y) {
        const int i0 = iy[size_t(y)], i1 = std::min(i0 + 1, r.gy - 1);
        for (int x = 0; x < W; ++x) {
            const int j0 = jx[size_t(x)], j1 = std::min(j0 + 1, r.gx - 1);
            auto at = [&](const std::vector<float>& v) {
                const float top = v[size_t(i0) * r.gx + j0] * (1 - fx[size_t(x)]) + v[size_t(i0) * r.gx + j1] * fx[size_t(x)];
                const float bot = v[size_t(i1) * r.gx + j0] * (1 - fx[size_t(x)]) + v[size_t(i1) * r.gx + j1] * fx[size_t(x)];
                return double(top * (1 - fy[size_t(y)]) + bot * fy[size_t(y)]);
            };
            const double sx = a[0] * x + a[1] * y + a[2] + at(r.dx), sy = a[3] * x + a[4] * y + a[5] + at(r.dy);
            const bool in = finiteBits(sx) && finiteBits(sy) && sx >= 0 && sy >= 0 && sx <= W - 1 && sy <= H - 1;
            m.sx[size_t(y) * W + x] = in ? float(sx) : kNaN, m.sy[size_t(y) * W + x] = in ? float(sy) : kNaN;
        }
    }
    return m;
}

namespace {
std::atomic<bool> mapSimd{true};

template <class T, class Round>
void applyT(const Map& m, const T* src, T fill, T* out, int yBegin, int yEnd, Round round, const uint64_t* srcInvalid = nullptr,
            uint64_t* dstInvalid = nullptr) {
    const int W = m.W, H = m.H;
    if (W <= 0 || H <= 0 || m.sx.empty() || m.sx.size() != m.sy.size() || m.sx.size() != uint64_t(W) * H) return;
    const size_t rw = (size_t(W) + 63) / 64;
    auto pixel = [&](size_t i) {
        const float x = m.sx[i], y = m.sy[i];
        auto mark = [&] {
            if (dstInvalid) dstInvalid[(i / W) * rw + (i % W) / 64] |= uint64_t(1) << (i % W % 64);
        };
        if (!finiteBits(x) || !finiteBits(y) || x < 0 || y < 0 || double(x) > W - 1 || double(y) > H - 1) {
            mark();
            out[i] = fill;
            return;
        }
        const int x0 = std::min(int(x), std::max(0, W - 2)), y0 = std::min(int(y), std::max(0, H - 2));
        const int x1 = std::min(x0 + 1, W - 1), y1 = std::min(y0 + 1, H - 1);
        const float fx = x - float(x0), fy = y - float(y0);
        const T* r0 = src + size_t(y0) * W;
        const T* r1 = src + size_t(y1) * W;
        auto bad = [&](int xx, int yy) { return (srcInvalid[size_t(yy) * rw + xx / 64] >> (xx % 64)) & 1; };
        if (srcInvalid && ((fy != 1 && ((fx != 1 && bad(x0, y0)) || (fx != 0 && bad(x1, y0)))) ||
                           (fy != 0 && ((fx != 1 && bad(x0, y1)) || (fx != 0 && bad(x1, y1))))))
            mark();
        auto row = [&](const T* r) {
            if (fx == 0) return float(r[x0]);
            if (fx == 1) return float(r[x1]);
            return float(r[x0]) * (1 - fx) + float(r[x1]) * fx;
        };
        out[i] = round(fy == 0 ? row(r0) : fy == 1 ? row(r1) : row(r0) * (1 - fy) + row(r1) * fy);
    };
#ifdef NEO2P_X86_64_SIMD
    const bool simd = W >= 8 && H >= 2 && W <= (1 << 24) && H <= (1 << 24) && m.sx.size() <= INT32_MAX && mapSimd.load(std::memory_order_relaxed) &&
                      cpuHasAvx2Fma();
#endif
    for (int y = std::max(0, yBegin); y < std::min(H, yEnd); ++y) {
        const size_t row = size_t(y) * W;
        auto* mask = dstInvalid ? dstInvalid + size_t(y) * rw : nullptr;
        if (mask) std::fill_n(mask, rw, uint64_t(0));
        int x = 0;
#ifdef NEO2P_X86_64_SIMD
        if (simd) {
            for (; x <= W - 8; x += 8) {
                const size_t i = row + x;
                unsigned redo = map8(m.sx.data() + i, m.sy.data() + i, W, H, src, &fill, out + i, srcInvalid, mask ? mask + x / 64 : nullptr, x % 64);
                for (int lane = 0; redo; ++lane, redo >>= 1)
                    if (redo & 1) pixel(i + lane);
            }
        }
#endif
        for (; x < W; ++x) pixel(row + x);
    }
}
}  // namespace

void setMapSimd(bool enabled) {
    mapSimd.store(enabled, std::memory_order_relaxed);
}

static int16_t roundSample(float v) {
    return int16_t(std::lround(std::clamp(v, -32768.f, 32767.f)));
}
void applyMap(const Map& m, const int16_t* src, int16_t fill, int16_t* out, const uint64_t* srcInvalid, uint64_t* dstInvalid) {
    applyT(m, src, fill, out, 0, m.H, roundSample, srcInvalid, dstInvalid);
}
void applyMap(const Map& m, const int16_t* src, int16_t fill, int16_t* out) {
    applyT(m, src, fill, out, 0, m.H, roundSample);
}
void applyMapRows(const Map& m, const int16_t* src, int16_t fill, int16_t* out, int y0, int y1, const uint64_t* srcInvalid, uint64_t* dstInvalid) {
    applyT(m, src, fill, out, y0, y1, roundSample, srcInvalid, dstInvalid);
}
void applyMap(const Map& m, const float* src, float fill, float* out, const uint64_t* srcInvalid, uint64_t* dstInvalid) {
    applyT(m, src, fill, out, 0, m.H, [](float v) { return v; }, srcInvalid, dstInvalid);
}
void applyMap(const Map& m, const float* src, float fill, float* out) {
    applyT(m, src, fill, out, 0, m.H, [](float v) { return v; });
}

}  // namespace neo2p::core::dayalign
