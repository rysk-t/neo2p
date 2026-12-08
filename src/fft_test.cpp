// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// neo2p_fft_test: our own 2-D FFT (motion::Fft2 without MKL, 2026-11-14) against a double-precision reference at
// every power-of-two size from 1 to 1024 on each axis (forward, inverse, round trip), and against MKL in the MKL
// build; then its speed against the radix 2 it replaced (kept below as it was) and MKL. No data needed.
//   neo2p_fft_test [--no-bench]
#include "motion_correct.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using neo2p::core::motion::Fft2;
using cf = std::complex<float>;
using cd = std::complex<double>;

namespace {

constexpr double kPi = 3.14159265358979323846;

// The 2-D transform in double: radix 2 on each row, then each column (forward unscaled, inverse scaled 1 / (nx ny)).
template <class C>
void radix2(C* a, int n, bool inverse) {
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    using R = typename C::value_type;
    for (int len = 2; len <= n; len <<= 1)
        for (int i = 0; i < n; i += len)
            for (int k = 0; k < len / 2; ++k) {
                const double ang = 2 * kPi * k / len * (inverse ? 1 : -1);
                const C w(R(std::cos(ang)), R(std::sin(ang)));
                const C u = a[i + k], v = a[i + k + len / 2] * w;
                a[i + k] = u + v, a[i + k + len / 2] = u - v;
            }
}

template <class C>
void fft2(std::vector<C>& a, int nx, int ny, bool inverse) {
    std::vector<C> col(static_cast<size_t>(ny));
    for (int y = 0; y < ny; ++y) radix2(a.data() + size_t(y) * nx, nx, inverse);
    for (int x = 0; x < nx; ++x) {
        for (int y = 0; y < ny; ++y) col[size_t(y)] = a[size_t(y) * nx + x];
        radix2(col.data(), ny, inverse);
        for (int y = 0; y < ny; ++y) a[size_t(y) * nx + x] = col[size_t(y)];
    }
    if (inverse)
        for (C& v : a) v /= typename C::value_type(nx * ny);
}

// The FFT that motion::Fft2 had without MKL until 2026-11-14 (float, twiddles from a table, the column copied out).
struct OldFft {
    struct Radix2 {
        int n = 0;
        std::vector<int> rev;
        std::vector<cf> tw;
        void init(int len) {
            n = len;
            rev.assign(size_t(n), 0);
            int bits = 0;
            while ((1 << bits) < n) ++bits;
            for (int i = 0; i < n; ++i) {
                int r = 0;
                for (int b = 0; b < bits; ++b) r |= ((i >> b) & 1) << (bits - 1 - b);
                rev[size_t(i)] = r;
            }
            tw.resize(size_t(std::max(1, n / 2)));
            for (int k = 0; k < n / 2; ++k) tw[size_t(k)] = cf(float(std::cos(2 * kPi * k / n)), float(-std::sin(2 * kPi * k / n)));
        }
        void run(cf* a, bool inverse) const {
            for (int i = 0; i < n; ++i)
                if (i < rev[size_t(i)]) std::swap(a[i], a[rev[size_t(i)]]);
            for (int len = 2; len <= n; len *= 2) {
                const int half = len / 2, step = n / len;
                for (int i = 0; i < n; i += len)
                    for (int j = 0; j < half; ++j) {
                        cf w = tw[size_t(j * step)];
                        if (inverse) w = std::conj(w);
                        const cf u = a[i + j], v = a[i + j + half] * w;
                        a[i + j] = u + v;
                        a[i + j + half] = u - v;
                    }
            }
        }
    };
    int nx = 0, ny = 0;
    Radix2 rx, ry;
    std::vector<cf> col;
    void init(int x, int y) { nx = x, ny = y, rx.init(nx), ry.init(ny), col.resize(size_t(ny)); }
    void run(cf* data, bool inverse) {
        for (int y = 0; y < ny; ++y) rx.run(data + size_t(y) * nx, inverse);
        for (int x = 0; x < nx; ++x) {
            for (int y = 0; y < ny; ++y) col[size_t(y)] = data[size_t(y) * nx + x];
            ry.run(col.data(), inverse);
            for (int y = 0; y < ny; ++y) data[size_t(y) * nx + x] = col[size_t(y)];
        }
        if (inverse)
            for (size_t i = 0, n = size_t(nx) * ny; i < n; ++i) data[i] *= 1.0f / float(nx * ny);
    }
};

// max |a - b| / max |b|
double relErr(const std::vector<cf>& a, const std::vector<cd>& b) {
    double e = 0, m = 0;
    for (size_t i = 0; i < a.size(); ++i) e = std::max(e, std::abs(cd(a[i]) - b[i])), m = std::max(m, std::abs(b[i]));
    return m > 0 ? e / m : e;
}

double relErrF(const std::vector<cf>& a, const std::vector<cf>& b) {
    double e = 0, m = 0;
    for (size_t i = 0; i < a.size(); ++i) e = std::max(e, double(std::abs(a[i] - b[i]))), m = std::max(m, double(std::abs(b[i])));
    return m > 0 ? e / m : e;
}

}  // namespace

// Exercise exact zeros, self-conjugate frequencies, normalization and phase on deterministic spectra.
bool realSignals(bool simd) {
    Fft2 fft;
    for (const auto size : {std::pair<int, int>{1, 32}, {32, 1}, {16, 32}, {64, 16}}) {
        const int w = size.first, h = size.second, hw = w / 2 + 1;
        fft.init(w, h, true, simd ? Fft2::Backend::Avx2 : Fft2::Backend::Scalar);
        std::vector<float> in(w * h), out(in.size());
        std::vector<cf> half(hw * h);
        for (int pattern = 0; pattern < 6; ++pattern) {
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    const float wave = float(std::sin(2 * kPi * (double(x) / w + double(y) / h)));
                    const float values[] = {0, 3, ((x + y) & 1) ? 1.f : -1.f, wave, float(x == w / 2 && y == h / 2), 1e-12f * wave};
                    in[y * w + x] = values[pattern];
                }
            std::vector<cd> ref(in.begin(), in.end());
            fft2(ref, w, h, false);
            fft.forwardReal(in.data(), half.data());
            fft.inverseReal(half.data(), out.data());
            double peak = 0, err = 0, amplitude = 0, roundtrip = 0;
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < hw; ++x) {
                    const auto a = cd(half[y * hw + x]), b = ref[y * w + x];
                    if (!std::isfinite(std::abs(a))) return false;
                    peak = std::max(peak, std::abs(b));
                    err = std::max(err, std::abs(a - b));
                    if (x == 0 || x == w / 2) {
                        err = std::max(err, std::abs(a - std::conj(cd(half[((h - y) % h) * hw + x]))));
                        if ((y == 0 || y == h / 2) && a.imag() != 0) return false;
                    }
                }
            }
            for (size_t k = 0; k < in.size(); ++k) {
                if (!std::isfinite(out[k])) return false;
                amplitude = std::max(amplitude, std::abs(double(in[k])));
                roundtrip = std::max(roundtrip, std::abs(double(out[k]) - in[k]));
            }
            if (err > 1e-5 * peak || roundtrip > 1e-5 * amplitude) return false;
            if (pattern == 4) {
                for (auto& v : half) v = std::conj(v);
                for (float p : {0.f, .5f, .7f, 1.f}) {
                    fft.correlateOwnReal(in.data(), half.data(), p, out.data());
                    if (std::max_element(out.begin(), out.end()) != out.begin()) return false;
                }
            }
        }
    }
    return true;
}

static int check(bool simd) {
    std::mt19937 rng(20261114);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    int fails = 0, cases = 0;
    double worstF = 0, worstI = 0, worstR = 0, worstM = 0;
    const double tol = 1e-5;
    ++cases;
    if (!realSignals(simd)) {
        ++fails;
        std::puts("FAIL deterministic real spectra");
    }
    for (int nx = 1; nx <= 1024; nx *= 2)
        for (int ny = 1; ny <= 1024; ny *= 2) {
            const size_t n = size_t(nx) * ny;
            std::vector<cf> in(n);
            for (cf& v : in) v = cf(u(rng), u(rng));
            std::vector<cd> ref(in.begin(), in.end()), refI(in.begin(), in.end());
            fft2(ref, nx, ny, false);
            fft2(refI, nx, ny, true);
            Fft2 own;
            own.init(nx, ny, true, simd ? Fft2::Backend::Avx2 : Fft2::Backend::Scalar);
            std::vector<cf> f = in, i = in;
            own.forward(f.data());
            own.inverse(i.data());
            std::vector<cf> r = f;
            own.inverse(r.data());
            const double ef = relErr(f, ref), ei = relErr(i, refI), er = relErrF(r, in);
            worstF = std::max(worstF, ef), worstI = std::max(worstI, ei), worstR = std::max(worstR, er);
            bool ok = ef < tol && ei < tol && er < tol;
            if (Fft2::usesMkl()) {
                Fft2 mkl;
                mkl.init(nx, ny);
                std::vector<cf> m = in;
                mkl.forward(m.data());
                const double em = relErrF(f, m);
                worstM = std::max(worstM, em);
                ok = ok && em < tol;
            }
            ++cases;
            if (!ok) {
                ++fails;
                std::printf("FAIL %d x %d: forward %.2e, inverse %.2e, round trip %.2e\n", nx, ny, ef, ei, er);
            }

            // Real 2-D transform accuracy vs double reference (and MKL when present).
            const int hw = nx / 2 + 1;
            std::vector<float> rin(n), rout(n);
            std::vector<cd> rref(n);
            for (size_t k = 0; k < n; ++k) rin[k] = in[k].real(), rref[k] = cd(rin[k], 0.0);
            fft2(rref, nx, ny, false);
            std::vector<cf> rhalf(size_t(hw) * ny);
            own.forwardReal(rin.data(), rhalf.data());
            own.inverseReal(rhalf.data(), rout.data());
            double erf = 0, mrf = 0, eri = 0, mri = 0;
            for (int y = 0; y < ny; ++y)
                for (int x = 0; x < hw; ++x) {
                    const cd b = rref[size_t(y) * nx + x];
                    erf = std::max(erf, std::abs(cd(rhalf[size_t(y) * hw + x]) - b));
                    mrf = std::max(mrf, std::abs(b));
                }
            for (size_t k = 0; k < n; ++k) {
                eri = std::max(eri, std::abs(double(rout[k]) - double(rin[k])));
                mri = std::max(mri, std::abs(double(rin[k])));
            }
            const double refErr = mrf > 0 ? erf / mrf : erf;
            const double rrtErr = mri > 0 ? eri / mri : eri;
            worstF = std::max(worstF, refErr), worstR = std::max(worstR, rrtErr);
            bool rOk = refErr < tol && rrtErr < tol;
            if (Fft2::usesMkl()) {
                Fft2 mkl;
                mkl.init(nx, ny);
                std::vector<cf> mhalf(rhalf.size());
                std::vector<float> mout(n);
                mkl.forwardReal(rin.data(), mhalf.data());
                mkl.inverseReal(mhalf.data(), mout.data());
                const double erm = relErrF(rhalf, mhalf);
                worstM = std::max(worstM, erm);
                rOk = rOk && erm < tol;
            }
            ++cases;
            if (!rOk) {
                ++fails;
                std::printf("FAIL real %d x %d: forwardReal %.2e, round trip %.2e\n", nx, ny, refErr, rrtErr);
            }
        }
    // Verify correlateOwnReal against explicit forwardReal -> whiten*ref -> inverseReal.
    {
        struct Sz { int w, h; };
        const Sz szs[] = {{1, 16}, {2, 8}, {8, 1}, {64, 64}, {128, 64}, {128, 128}, {256, 256}};
        const float whitens[] = {0.f, 0.5f, 1.f, 0.7f};
        for (const Sz& sz : szs) {
            const size_t n = size_t(sz.w) * sz.h;
            const int hw = sz.w / 2 + 1;
            std::vector<float> imgA(n), imgB(n), mapFused(n), mapRef(n);
            for (size_t k = 0; k < n; ++k) imgA[k] = u(rng), imgB[k] = u(rng);
            Fft2 own;
            own.init(sz.w, sz.h, true, simd ? Fft2::Backend::Avx2 : Fft2::Backend::Scalar);
            Fft2 reference;
            reference.init(sz.w, sz.h, true, Fft2::Backend::Scalar);
            std::vector<cf> refHalf(size_t(hw) * sz.h), imgHalf(size_t(hw) * sz.h);
            reference.forwardReal(imgB.data(), refHalf.data());
            for (cf& v : refHalf) v = std::conj(v);
            for (float p : whitens) {
                own.correlateOwnReal(imgA.data(), refHalf.data(), p, mapFused.data());
                for (int radius : {0, 7, 8, sz.h / 2}) {
                    auto window = imgA;
                    own.correlateOwnReal(window.data(), refHalf.data(), p, window.data(), radius);
                    bool same = true;
                    for (int y = 0; y < sz.h; ++y)
                        if (std::min(y, sz.h - y) <= radius)
                            same &= std::equal(window.begin() + size_t(y) * sz.w, window.begin() + size_t(y + 1) * sz.w,
                                               mapFused.begin() + size_t(y) * sz.w);
                    ++cases;
                    if (!same) {
                        ++fails;
                        std::printf("FAIL wrapped correlation %d x %d (p=%.2f, radius=%d)\n", sz.w, sz.h, p, radius);
                    }
                }
                reference.forwardReal(imgA.data(), imgHalf.data());
                for (size_t k = 0; k < imgHalf.size(); ++k) {
                    const float sr = imgHalf[k].real(), si = imgHalf[k].imag();
                    const float mag = std::sqrt(sr * sr + si * si);
                    const float den = (p == 0.f ? 1.f : (p == 1.f ? mag : std::pow(mag, p))) + 1e-3f;
                    imgHalf[k] = (imgHalf[k] / den) * refHalf[k];
                }
                reference.inverseReal(imgHalf.data(), mapRef.data());
                double e = 0, m = 0;
                for (size_t k = 0; k < n; ++k) {
                    e = std::max(e, std::abs(double(mapFused[k]) - double(mapRef[k])));
                    m = std::max(m, std::abs(double(mapRef[k])));
                }
                const double rel = m > 0 ? e / m : e;
                ++cases;
                if (!(rel < tol)) {
                    ++fails;
                    std::printf("FAIL correlateOwnReal %d x %d (p=%.2f): rel %.2e\n", sz.w, sz.h, p, rel);
                }
            }
        }
    }
    std::printf("%d / %d checks (complex + real FFT + correlateOwnReal) within %.0e: worst forward %.2e, inverse %.2e, round trip %.2e",
                cases - fails, cases, tol, worstF, worstI, worstR);
    if (Fft2::usesMkl()) std::printf(", against MKL %.2e", worstM);
    std::printf("\n");

    return fails;
}

int main(int argc, char** argv) {
    bool bench = true;
    for (int i = 1; i < argc; ++i)
        if (!std::strcmp(argv[i], "--no-bench")) bench = false;
    const int fails = check(false) + check(true);
    std::mt19937 rng(20261114);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    if (bench) {
        std::printf("forward + inverse, one thread, us per pair:\n");
        for (int s : {64, 128, 256, 512, 1024}) {
            const size_t n = size_t(s) * s;
            std::vector<cf> a(n);
            for (cf& v : a) v = cf(u(rng), 0.f);
            const int reps = std::max(4, int(40000000 / (n * 20)));
            auto time = [&](auto&& fwd, auto&& inv) {
                double best = 1e30;
                for (int k = 0; k < 3; ++k) {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int r = 0; r < reps; ++r) fwd(a.data()), inv(a.data());
                    best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps);
                }
                return best;
            };
            OldFft old;
            old.init(s, s);
            Fft2 own;
            own.init(s, s, true);
            const double tOld = time([&](cf* d) { old.run(d, false); }, [&](cf* d) { old.run(d, true); });
            const double tOwn = time([&](cf* d) { own.forward(d); }, [&](cf* d) { own.inverse(d); });
            std::printf("  %4d x %-4d  before %9.1f   now %9.1f (x%.1f)", s, s, tOld, tOwn, tOld / tOwn);
            if (Fft2::usesMkl()) {
                Fft2 mkl;
                mkl.init(s, s);
                const double tMkl = time([&](cf* d) { mkl.forward(d); }, [&](cf* d) { mkl.inverse(d); });
                std::printf("   MKL %9.1f (now / MKL %.2f)", tMkl, tOwn / tMkl);
            }
            std::printf("\n");
        }
        std::printf("forwardReal + inverseReal, one thread, us per pair:\n");
        for (int s : {64, 128, 256, 512, 1024, 2048}) {
            const size_t n = size_t(s) * s;
            const int hw = s / 2 + 1;
            std::vector<float> rin(n), rout(n);
            std::vector<cf> half(size_t(hw) * s);
            for (float& v : rin) v = u(rng);
            const int reps = std::max(4, int(40000000 / (n * 20)));
            auto timeReal = [&](Fft2& f) {
                double best = 1e30;
                for (int k = 0; k < 3; ++k) {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int r = 0; r < reps; ++r) {
                        f.forwardReal(rin.data(), half.data());
                        f.inverseReal(half.data(), rout.data());
                    }
                    best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps);
                }
                return best;
            };
            Fft2 own;
            own.init(s, s, true);
            const double tOwnR = timeReal(own);
            own.forwardReal(rin.data(), half.data());
            for (cf& z : half) z = std::conj(z);
            own.correlateOwnReal(rin.data(), half.data(), .5f, rout.data());
            const auto start = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) own.correlateOwnReal(rin.data(), half.data(), .5f, rout.data());
            const double fused = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / reps;
            std::printf("  %4d x %-4d  ownReal %9.1f   fused %9.1f", s, s, tOwnR, fused);
            if (Fft2::usesMkl()) {
                Fft2 mkl;
                mkl.init(s, s);
                const double tMklR = timeReal(mkl);
                std::printf("   MKLreal %9.1f (ownReal / MKLreal %.2f)", tMklR, tOwnR / tMklR);
            }
            std::printf("\n");
        }
    }
    return fails ? 1 : 0;
}
