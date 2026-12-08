// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// neo2p_day_align_test: the alignment to another day (day_align.h) on made-up images of cells seen through a known
// transform (rotation, shift, scale, shear and a smooth distortion), with noise: how far the map found is from the
// true one. No data needed.
#include "day_align.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <functional>
#include <random>
#include <vector>

using namespace neo2p::core::dayalign;

namespace {

constexpr double kPi = 3.14159265358979323846;

struct Scene {
    std::vector<std::array<double, 4>> cells;  // x, y, radius, brightness
    Scene(int H, int W, int n, unsigned seed) {
        std::mt19937 g(seed);
        std::uniform_real_distribution<double> u(0, 1);
        for (int i = 0; i < n; ++i) cells.push_back({-40 + u(g) * (W + 80), -40 + u(g) * (H + 80), 3 + 3 * u(g), 0.3 + u(g)});
    }
    // type 0: the cells; type 1: the same, the bright ones brighter (as a max over time)
    double at(double x, double y, int type) const {
        double v = 0;
        for (const auto& c : cells) {
            const double d2 = (x - c[0]) * (x - c[0]) + (y - c[1]) * (y - c[1]), s2 = c[2] * c[2];
            if (d2 < 16 * s2) v += (type ? c[3] * c[3] : c[3]) * std::exp(-d2 / (2 * s2));
        }
        return v;
    }
};

int failures = 0;

// truth: the reference's pixel -> this day's position.
void run(const char* name, int H, int W, const std::function<void(double, double, double&, double&)>& truth, bool blocks, double tol) {
    const Scene sc(H, W, H * W / 450, 7);
    std::mt19937 g(3);
    std::normal_distribution<double> noise(0, 0.05);
    std::vector<std::vector<double>> ref(2, std::vector<double>(size_t(H) * W)), mov = ref;
    for (int t = 0; t < 2; ++t)
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                double sx, sy;
                truth(x, y, sx, sy);
                ref[size_t(t)][size_t(y) * W + x] = sc.at(sx, sy, t) + noise(g);
                mov[size_t(t)][size_t(y) * W + x] = sc.at(x, y, t) * (1 + 0.2 * std::sin(x * 0.01)) + noise(g);  // uneven brightness
            }
    Options o;
    o.blocks = blocks;
    Result r;
    std::string err;
    if (!align(ref, mov, H, W, o, r, err)) {
        std::printf("FAIL %s: %s\n", name, err.c_str());
        ++failures;
        return;
    }
    const Map m = makeMap(r);
    double sum = 0, worst = 0;
    size_t n = 0;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const size_t p = size_t(y) * W + x;
            double sx, sy;
            truth(x, y, sx, sy);
            if (std::isnan(m.sx[p]) || sx < 16 || sy < 16 || sx > W - 17 || sy > H - 17) continue;
            const double e = std::hypot(m.sx[p] - sx, m.sy[p] - sy);
            sum += e, worst = std::max(worst, e), ++n;
        }
    const double mean = n ? sum / double(n) : 1e9;
    const bool ok = mean <= tol && n > size_t(H) * W / 2;
    if (!ok) ++failures;
    std::printf("%s %-34s %dx%d  error mean %.3f max %.3f px (limit %.2f)  rot %.2f deg scale %.4f %.4f  fitted %d  field %s  corr %.3f %.3f %.3f %.3f  %.2f s\n",
                ok ? "ok  " : "FAIL", name, W, H, mean, worst, tol, r.rotationDeg(), r.scale()[0], r.scale()[1], r.fitted, r.used ? "used" : "-",
                r.corr[0], r.corr[1], r.corr[2], r.corr[3], r.seconds);
    // The int16 and float resampling agree.
    std::vector<int16_t> a(size_t(H) * W), b(a.size());
    std::vector<float> af(a.size()), bf(a.size());
    for (size_t i = 0; i < a.size(); ++i) a[i] = int16_t(1000 * mov[0][i]), af[i] = float(a[i]);
    applyMap(m, a.data(), int16_t(0), b.data());
    applyMap(m, af.data(), 0.f, bf.data());
    for (size_t i = 0; i < a.size(); ++i)
        if (std::abs(float(b[i]) - bf[i]) > 0.5001f) {
            std::printf("FAIL %s: int16 and float resampling differ\n", name);
            ++failures;
            break;
        }
}

std::function<void(double, double, double&, double&)> affine(int H, int W, double deg, double sxs, double sys, double shear, double tx, double ty,
                                                              double wob = 0) {
    return [=](double x, double y, double& ox, double& oy) {
        const double cx = (W - 1) / 2.0, cy = (H - 1) / 2.0, c = std::cos(deg * kPi / 180), s = std::sin(deg * kPi / 180);
        const double u = (x - cx) * sxs + shear * (y - cy), v = (y - cy) * sys;
        ox = cx + c * u - s * v + tx + wob * std::sin(2 * kPi * y / H) * std::cos(kPi * x / W);
        oy = cy + s * u + c * v + ty + wob * std::sin(2 * kPi * x / W);
    };
}

}  // namespace

static bool mapSupportChecks() {
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    const int16_t data[] = {7, 8, 9, 10, 11, 12};
    int16_t sampled[6];
    const uint64_t src[] = {2, 0};
    uint64_t dst[] = {~uint64_t(0), ~uint64_t(0)};
    Map m{2, 3, {0, .5f, 2, 0, 1, 1}, {0, 0, 0, 1, nan, inf}};
    applyMap(m, data, -42, sampled, src, dst);
    if (dst[0] != 2 || dst[1] != 6 || sampled[4] != -42 || sampled[5] != -42) return false;
    m.sy[5] = -inf;
    applyMap(m, data, -42, sampled);
    if (sampled[5] != -42) return false;
    const float source[] = {7, nan};
    float output[2];
    applyMap(Map{1, 2, {0, 0}, {0, .5f}}, source, -42.f, output);
    if (output[0] != 7 || output[1] != -42) return false;
    for (int w : {1, 3})
        for (int h : {1, 3}) {
            if (w * h > 3) continue;
            Map tiny{h, w, {}, {}};
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    tiny.sx.push_back(float(x));
                    tiny.sy.push_back(float(y));
                }
            uint64_t mask[3]{};
            applyMap(tiny, data, -42, sampled, nullptr, mask);
            for (int y = 0; y < h; ++y)
                if (mask[y]) return false;
            for (auto& v : (w == 1 ? tiny.sx : tiny.sy)) v += .5f;
            applyMap(tiny, data, -42, sampled, nullptr, mask);
            for (int y = 0; y < h; ++y)
                if (mask[y] != (uint64_t(1) << w) - 1) return false;
        }
    return true;
}

static bool compareMapRows() {
    std::mt19937 rng(319);
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    for (int w : {1, 2, 7, 8, 9, 63, 64, 65, 129})
        for (int h : {1, 2, 15, 16, 17}) {
            const int n = w * h, words = ((w + 63) / 64) * h;
            Map map{h, w, {}, {}};
            std::vector<int16_t> src(n), a(n), b(n);
            std::vector<float> f(n), fa(n), fb(n);
            std::vector<uint64_t> bits(words), ma(words), mb(words);
            for (auto& word : bits) word = (uint64_t(rng()) << 32) | rng();
            for (int k = 0; k < n; ++k) {
                src[k] = int16_t(rng());
                f[k] = k % 17 == 0 ? nan : float(src[k]);
                const float x = float(rng() % w), y = float(rng() % h);
                const float xs[] = {-inf,
                                    inf,
                                    nan,
                                    -.001f,
                                    0,
                                    float(w - 1),
                                    std::nextafter(float(w - 1), inf),
                                    std::nextafter(float(w - 1), 0.f),
                                    std::nextafter(.5f, 0.f),
                                    .5f,
                                    std::nextafter(.5f, 1.f),
                                    x + .374f,
                                    x};
                map.sx.push_back(xs[k % 13]);
                map.sy.push_back(k % 7 == 0 ? float(h - 1) : k % 7 == 1 ? nan : k % 7 == 2 ? y + .72f : y);
            }
            src.front() = -2;
            src.back() = 32767;
            if (w > 1) src[1] = -1;
            if (n > 2) src[n / 2] = -32768;
            for (bool masked : {false, true}) {
                const auto* mask = masked ? bits.data() : nullptr;
                for (bool simd : {false, true}) {
                    setMapSimd(simd);
                    auto& m = simd ? mb : ma;
                    std::fill(m.begin(), m.end(), ~uint64_t(0));
                    for (int parity : {1, 0})
                        for (int y = parity; y < h; y += 2) applyMapRows(map, src.data(), -42, simd ? b.data() : a.data(), y, y + 1, mask, m.data());
                }
                if (a != b || ma != mb) return false;
                setMapSimd(false);
                applyMap(map, f.data(), -42.f, fa.data(), mask, ma.data());
                setMapSimd(true);
                applyMap(map, f.data(), -42.f, fb.data(), mask, mb.data());
                if (ma != mb) return false;
                for (int i = 0; i < n; ++i) {
                    if (std::isnan(fa[i]) != std::isnan(fb[i])) return false;
                    const float x = map.sx[i], y = map.sy[i];
                    if (!std::isfinite(x) || !std::isfinite(y) || x < 0 || y < 0 || x > w - 1 || y > h - 1 ||
                        (x == std::trunc(x) && y == std::trunc(y))) {
                        if (!std::isnan(fa[i]) && std::memcmp(&fa[i], &fb[i], sizeof(float))) return false;
                        continue;
                    }
                    float magnitude = 1;
                    for (int yy = int(y); yy <= std::ceil(y); ++yy)
                        for (int xx = int(x); xx <= std::ceil(x); ++xx) magnitude = std::max(magnitude, std::abs(f[yy * w + xx]));
                    if (std::abs(fa[i] - fb[i]) > 8 * std::numeric_limits<float>::epsilon() * magnitude) return false;
                }
            }
        }
    {
        Map m{2, 8, {0, .5f, std::nextafter(.5f, 0.f), std::nextafter(.5f, 1.f), 2, 3, 4, 7}, std::vector<float>(8, 0)};
        const auto xs = m.sx;
        m.sx.insert(m.sx.end(), xs.begin(), xs.end());
        m.sy.resize(16, 1);
        int16_t src[16] = {0, 1, -32768, 32767, -1, -2};
        int16_t dst[16]{};
        applyMap(m, src, 0, dst);
        if (dst[1] != 1 || dst[2] != 0 || dst[3] != 1 || dst[4] != -32768 || dst[5] != 32767) return false;
        m.sx[0] = 4.5f;
        applyMap(m, src, 0, dst);
        if (dst[0] != -2) return false;
        const float maxValue = std::numeric_limits<float>::max();
        float extreme[16] = {-0.f, nan, maxValue, -maxValue, inf, -inf, 1.f, 3.f};
        float ref[16], actual[16];
        m.sx[0] = 0;
        m.sx[1] = 2.25f;
        m.sx[2] = 4.5f;
        m.sx[3] = std::nextafter(7.f, inf);
        setMapSimd(false);
        applyMap(m, extreme, -0.f, ref);
        setMapSimd(true);
        applyMap(m, extreme, -0.f, actual);
        for (int i = 0; i < 16; ++i) {
            if (std::isnan(ref[i]) && std::isnan(actual[i])) continue;
            if (std::memcmp(actual+i, ref+i, sizeof(float))) return false;
        }
        m.sy.pop_back();
        std::fill_n(dst, 16, int16_t(-99));
        applyMap(m, src, 0, dst);
        if (!std::all_of(dst, dst + 16, [](int16_t v) { return v == -99; })) return false;
    }
#ifdef _WIN32
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    const size_t page = info.dwPageSize;
    auto* region = static_cast<char*>(VirtualAlloc(nullptr, 2 * page, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (!region) return false;
    DWORD old;
    bool ok = VirtualProtect(region + page, page, PAGE_NOACCESS, &old) != 0;
    if (ok) {
        auto* src = reinterpret_cast<int16_t*>(region + page) - 16;
        std::fill_n(src, 16, int16_t(-32768));
        src[15] = 32767;
        Map edge{2, 8, std::vector<float>(16, 7), std::vector<float>(16, 1)};
        int16_t dst[16]{};
        applyMap(edge, src, 0, dst);
        ok = std::all_of(dst, dst + 16, [](int16_t v) { return v == 32767; });
    }
    VirtualFree(region, 0, MEM_RELEASE);
    if (!ok) return false;
#endif
    return true;
}

int main() {
    const std::vector<std::vector<double>> missing(1, std::vector<double>(32 * 32, std::numeric_limits<double>::quiet_NaN()));
    Result result;
    std::string err;
    if (align(missing, missing, 32, 32, {}, result, err) || err.find("overlap") == std::string::npos) {
        std::puts("FAIL alignment without shared observations");
        ++failures;
    }
    if (!compareMapRows() || !mapSupportChecks()) {
        std::puts("FAIL day alignment support");
        ++failures;
    }
    run("identity", 512, 512, affine(512, 512, 0, 1, 1, 0, 0, 0), true, 0.08);
    run("shift", 512, 512, affine(512, 512, 0, 1, 1, 0, 23.4, -11.7), true, 0.08);
    run("rotation 3 deg + shift", 512, 512, affine(512, 512, 3, 1, 1, 0, 12.3, -7.6), true, 0.08);
    run("rotation -11.3 deg + shift", 512, 512, affine(512, 512, -11.3, 1, 1, 0, -30, 18), true, 0.08);
    run("scale 1.03 x 0.98, shear, -6 deg", 512, 512, affine(512, 512, -6, 1.03, 0.98, 0.01, 9, 14), true, 0.08);
    run("the same, 1024 x 512", 512, 1024, affine(512, 1024, -6, 1.03, 0.98, 0.01, 9, 14), true, 0.08);
    run("distortion 2.5 px, no blocks", 512, 512, affine(512, 512, 2, 1.01, 1, 0, 5, -4, 2.5), false, 2.0);
    run("distortion 2.5 px, blocks", 512, 512, affine(512, 512, 2, 1.01, 1, 0, 5, -4, 2.5), true, 0.25);
    run("small image 200 x 160", 160, 200, affine(160, 200, 4, 1.02, 1, 0, -6, 3), true, 0.10);
    std::printf(failures ? "%d FAILED\n" : "all ok\n", failures);
    return failures ? 1 : 0;
}
