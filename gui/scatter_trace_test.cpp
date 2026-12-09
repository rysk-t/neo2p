// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
#include "scatter_trace.h"
#include "scatter_trace_cache.h"
#include "roi_selection_outline.h"
#include "scatter_view.h"
#include "colorbar.h"
#include "colormap_data.h"
#include "png_write.h"
#ifdef near
#undef near
#endif

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <thread>

namespace {
void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
void near(float v, double expected, const char* what) {
    check(neo2p::core::finiteBits(v) && std::abs(v - expected) < 1e-5, what);
}

void membersAndFft() {
    using namespace scatter_trace;
    using nlohmann::json;
    const auto members = memberLengths(json{{"frames_per_file", {3, 3}}}, 6);
    check(members == std::vector<int>({3, 3}) && memberLengths(json::object(), 6) == std::vector<int>({6}), "valid or legacy member lengths");
    for (const json& a : {json::array(), json({0, 6}), json({-1, 7}), json({3, 4}), json({3, 2}), json({3.0, 3}),
                           json({uint64_t(-1), 1}), json("3,3"), json(nullptr)})
        check(memberLengths(json{{"frames_per_file", a}}, 6).empty(), "reject invalid member lengths");
    neo2p::ExtractOptions eo; eo.fs = 1; eo.winBaseline = 5; eo.sigBaseline = 2; eo.threads = 1;
    const float step[] = {10, 10, 10, 100, 100, 100};
    for (int filter : {Mean, Median, Gaussian}) {
        auto v = make(step, nullptr, nullptr, 6, F, 0, eo, Unchanged, filter, 3, members);
        for (int i = 0; i < 6; ++i) near(v[size_t(i)], step[i], "no filter across member step");
    }
    for (int base : {Subtract, Dff}) {
        const auto v = make(step, nullptr, nullptr, 6, F, 0, eo, base, Gaussian, 1, members);
        for (float x : v) near(x, 0, "no baseline across member step");
    }
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float gap[] = {10, nan, nan, nan, 100, 100, 55};
    const std::vector<int> split{3, 3, 1};
    auto v = make(gap, nullptr, nullptr, 7, F, 0, eo, Subtract, Gaussian, 10, split);
    for (int i : {0, 4, 5, 6}) near(v[size_t(i)], 0, "member-local interpolation and single-frame baseline");
    for (int i : {1, 2, 3}) check(!neo2p::core::finiteBits(v[size_t(i)]), "member gaps preserved");
    v = make(gap, nullptr, nullptr, 7, F, 0, eo, Unchanged, Mean, 1000, split);
    near(v[6], 55, "single-frame member filtering");
    check(make(step, nullptr, nullptr, 6, F, 0, eo, Unchanged, Mean, 3, {2, 5}).empty(), "partition length checked at calculation");

    // Width 1000 exercises several overlap-save blocks and the finite-value mask; compare
    // to independent direct convolution at the trace ends, block boundaries, and gaps.
    std::vector<float> longTrace(60000);
    for (size_t i = 0; i < longTrace.size(); ++i) longTrace[i] = i % 7 == 0 ? nan : float(100 + 15 * std::sin(i * .017) + 30 * std::cos(i * .0002));
    const auto fft = make(longTrace.data(), nullptr, nullptr, int(longTrace.size()), F, 0, eo, Unchanged, Gaussian, 1000);
    check(fft.size() == longTrace.size(), "long FFT result size");
    for (int i : {0, 1, 6, 7, 2999, 3000, 10383, 10384, 10385, 20767, 20768, 30000, 59998, 59999}) {
        if (!neo2p::core::finiteBits(longTrace[size_t(i)])) { check(!neo2p::core::finiteBits(fft[size_t(i)]), "FFT missing centre"); continue; }
        double sum = 0, weight = 0;
        for (int j = std::max(0, i - 3000); j <= std::min(59999, i + 3000); ++j)
            if (neo2p::core::finiteBits(longTrace[size_t(j)])) {
                const double z = (j - i) / 1000.0, w = std::exp(-.5 * z * z);
                sum += w * longTrace[size_t(j)], weight += w;
            }
        check(neo2p::core::finiteBits(fft[size_t(i)]) && std::abs(fft[size_t(i)] - sum / weight) < 0.002, "FFT agrees with direct normalized Gaussian");
    }
    std::vector<float> sparse(8000, nan);
    sparse[1] = 20, sparse[7999] = 80;
    auto sparseOut = make(sparse.data(), nullptr, nullptr, int(sparse.size()), F, 0, eo, Unchanged, Gaussian, 1000);
    check(std::abs(sparseOut[1] - 20) < .02 && std::abs(sparseOut[7999] - 80) < .02 && !neo2p::core::finiteBits(sparseOut[4000]), "sparse FFT mask");
    std::atomic<bool> stop{true};
    check(make(longTrace.data(), nullptr, nullptr, int(longTrace.size()), F, 0, eo, Unchanged, Gaussian, 1000, {}, &stop).empty(), "cancelled processing");
}

void displayCacheAndOutline() {
    using namespace scatter_trace;
    DisplayCache cache;
    cache.beginFrame();
    check(!cache.get(4), "new ROI not ready");
    cache.launch(4, [](const std::atomic<bool>& cancel) {
        while (!cancel.load()) std::this_thread::yield();
        return DisplayedTrace{{123}, {}};  // stale result must be rejected even if the job returns one
    });
    cache.invalidate();
    auto waitIdle = [&] {
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!cache.idle() && std::chrono::steady_clock::now() < until) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            cache.beginFrame();
        }
        check(cache.idle(), "background job finishes/cancels");
    };
    waitIdle();
    check(!cache.get(4), "old generation discarded");
    cache.launch(4, [](const std::atomic<bool>&) { return DisplayedTrace{{456}, {}}; });
    waitIdle();
    const auto* a = cache.get(4);
    check(a && a->y[0] == 456 && a == cache.get(4), "both panels share one result for same ROI");
    cache.endFrame(); cache.beginFrame(); cache.endFrame();
    check(!cache.get(4), "undemanded result evicted");

    constexpr uint32_t magenta = 0xffff00ff, white = 0xffffffff, yellow = 0xff00ffff;
    std::vector<int> xs, ys;
    for (int y = 3; y <= 5; ++y) for (int x = 3; x <= 5; ++x) xs.push_back(x), ys.push_back(y);
    std::vector<uint32_t> rgba(81, magenta);  // no free background: another non-cell covers the entire ROI
    roi_selection_outline::paint(rgba, xs, ys, 9, 9, yellow, true);
    check(rgba[2 * 9 + 4] == yellow && rgba[3 * 9 + 4] == magenta, "contained non-cell selection remains yellow");
    roi_selection_outline::paint(rgba, xs, ys, 9, 9, white, true);
    check(rgba[2 * 9 + 4] == white, "active highlight wins overlapping selected ROI");
    rgba.assign(9, magenta); xs.clear(); ys.clear();
    for (int y = 0; y < 3; ++y) for (int x = 0; x < 3; ++x) xs.push_back(x), ys.push_back(y);
    roi_selection_outline::paint(rgba, xs, ys, 3, 3, white, true);
    check(rgba[0] == white && rgba[4] == magenta, "image-edge ROI fallback highlight");

    scatter_view::View view;
    const scatter_view::Limits full{{0, -2}, {10, 3}};
    view.zoom(full, 3, 1, 3);
    auto zoomed = view.limits(full);
    check(std::abs((3 - zoomed.lo[0]) / (zoomed.hi[0] - zoomed.lo[0]) - 0.3) < 1e-12, "cursor-anchored x zoom");
    check(std::abs((1 - zoomed.lo[1]) / (zoomed.hi[1] - zoomed.lo[1]) - 0.6) < 1e-12, "cursor-anchored y zoom");
    check(std::abs((zoomed.hi[0] - zoomed.lo[0]) / (zoomed.hi[1] - zoomed.lo[1]) - 2) < 1e-12, "zoom preserves aspect");
    view.pan(zoomed, .2, .1);
    const auto panned = view.limits(full);
    check(panned.lo[0] < zoomed.lo[0] && panned.lo[1] > zoomed.lo[1], "middle drag pans in display direction");
    view.reset(); check(view.limits(full).lo == full.lo && view.limits(full).hi == full.hi, "reset fits full view");
}

void scatterBoxSelection() {
    using namespace scatter_view;
    const Limits full{{-10, -10}, {10, 10}};
    View view;
    view.zoom(full, 0, 0, 4);
    const Limits zoomed = view.limits(full);
    const auto start = clampPoint(zoomed, {0, 0});
    const std::array<double, 2> outside{8, -8};
    const auto end = clampPoint(zoomed, outside);
    check(end == std::array<double, 2>{zoomed.hi[0], zoomed.lo[1]}, "clip drag at right and bottom axes");
    check(inBox(start, end, 2, -2) && inBox(start, end, end[0], end[1]), "visible ROI and edge selected");
    check(inBox(start, outside, 6, -6) && !inBox(start, end, 6, -6), "regression: extrapolation selected ROI outside magnified plot");
    check(!inBox(start, end, 6, -2) && !inBox(start, end, 2, -6), "exclude ROI beyond either axis independently");
    const auto reverseEnd = clampPoint(zoomed, {-8, 8});
    check(reverseEnd == std::array<double, 2>{zoomed.lo[0], zoomed.hi[1]}, "clip drag at left and top axes");
    check(inBox(start, reverseEnd, -2, 2) && !inBox(start, reverseEnd, -6, 6), "opposite drag direction");
    check(clampPoint(zoomed, {1, -2}) == std::array<double, 2>{1, -2}, "leave in-plot vertex unchanged");
    const auto edge = clampPoint(zoomed, {8, -2});
    check(edge == std::array<double, 2>{zoomed.hi[0], -2}, "clip only the out-of-bounds coordinate");
    // Completed selections stay in plot coordinates even after a pan or reset.
    view.reset();
    check(inBox(start, end, 2, -2) && !inBox(start, end, 6, -6), "reset does not expand completed drag range");
}

void colorbarAndRgbaPng() {
    using namespace neo2p::colorbar;
    const auto nearVal = [](double a, double b) { return std::abs(a - b) <= 1e-9; };

    {
        const auto ts = ticks(0.0, 1.0, 6, false);
        check(ts.size() == 6, "0..1 produces 6 ticks");
        const double exp[] = {0.0, 0.2, 0.4, 0.6, 0.8, 1.0};
        for (size_t i = 0; i < ts.size(); ++i) check(nearVal(ts[i].value, exp[i]), "0..1 tick value");
    }
    {
        const auto ts = ticks(-2.3, 4.7, 6, false);
        check(ts.size() == 4, "-2.3..4.7 produces 4 ticks");
        const double exp[] = {-2.0, 0.0, 2.0, 4.0};
        for (size_t i = 0; i < ts.size(); ++i) check(nearVal(ts[i].value, exp[i]), "-2.3..4.7 tick value");
    }
    {
        const auto ts = ticks(120.0, 4800.0, 6, false);
        check(ts.size() == 4, "120..4800 produces 4 ticks");
        const double exp[] = {1000.0, 2000.0, 3000.0, 4000.0};
        for (size_t i = 0; i < ts.size(); ++i) check(nearVal(ts[i].value, exp[i]), "120..4800 tick value");
    }
    {
        const auto ts = ticks(-0.15, 0.15, 5, true);
        check(ts.size() == 5, "symmetric 5 ticks");
        const double exp[] = {-0.15, -0.075, 0.0, 0.075, 0.15};
        for (size_t i = 0; i < ts.size(); ++i) check(nearVal(ts[i].value, exp[i]), "symmetric 5 tick value");
        check(ts[2].label == "0", "symmetric center label is 0");
    }
    {
        const auto ts = ticks(-0.15, 0.15, 3, true);
        check(ts.size() == 3, "symmetric 3 ticks");
        const double exp[] = {-0.15, 0.0, 0.15};
        for (size_t i = 0; i < ts.size(); ++i) check(nearVal(ts[i].value, exp[i]), "symmetric 3 tick value");
    }
    {
        const auto ts = ticks(5.0, 5.0, 6, false);
        check(ts.size() == 1 && nearVal(ts[0].value, 5.0) && ts[0].label == "5", "degenerate lo == hi");
        for (const auto& t : ticks(-1e-16, 1.0, 6, false)) check(t.label != "-0", "never format -0");
    }

    const auto testRasterize = [](const std::string& s) -> AlphaBitmap {
        AlphaBitmap b;
        b.h = 10;
        b.w = std::max(1, int(s.size()) * 8);
        b.alpha.assign(size_t(b.w) * size_t(b.h), 0);
        for (size_t ci = 0; ci < s.size(); ++ci) {
            if (s[ci] == ' ') continue;
            for (int y = 2; y <= 7; ++y)
                for (int x = 1; x <= 4; ++x) b.alpha[size_t(y) * size_t(b.w) + ci * 8 + size_t(x)] = 200;
        }
        return b;
    };

    const uint8_t* lut = neo2p::core::cmapdata::kTurbo;
    for (bool whiteText : {false, true}) {
        std::vector<uint8_t> rgba;
        int w = 0, h = 0;
        check(renderRgba(-0.15, 0.15, lut, "r", whiteText, true, 5.0f, 10, testRasterize, rgba, w, h, 12, 32),
              "renderRgba succeeds");
        check(w > 40 && h >= 52 && rgba.size() == size_t(w) * size_t(h) * 4, "renderRgba dimensions");
        check(rgba[3] == 0 && rgba[(size_t(h - 1) * size_t(w) + size_t(w - 1)) * 4 + 3] == 0, "corners transparent");

        const int barX = 16;
        const int barY = std::max(16, (h - 32) / 2);
        const uint8_t ink = whiteText ? 255 : 0;
        const size_t bIdx = (size_t(barY) * size_t(w) + size_t(barX)) * 4;
        check(rgba[bIdx] == ink && rgba[bIdx + 1] == ink && rgba[bIdx + 2] == ink && rgba[bIdx + 3] == 255, "bar border color");

        const size_t topIdx = (size_t(barY + 2) * size_t(w) + size_t(barX + 2)) * 4;
        check(rgba[topIdx] == lut[255 * 3] && rgba[topIdx + 1] == lut[255 * 3 + 1] &&
                  rgba[topIdx + 2] == lut[255 * 3 + 2] && rgba[topIdx + 3] == 255,
              "bar top pixel matches lut[255]");

        const size_t botIdx = (size_t(barY + 32 - 3) * size_t(w) + size_t(barX + 2)) * 4;
        check(rgba[botIdx] == lut[0] && rgba[botIdx + 1] == lut[1] && rgba[botIdx + 2] == lut[2] &&
                  rgba[botIdx + 3] == 255,
              "bar bottom pixel matches lut[0]");

        int textPixels = 0;
        for (int y = 0; y < h; ++y) {
            for (int x = barX + 12 + 8 + 8; x < w; ++x) {
                const uint8_t* p = &rgba[(size_t(y) * size_t(w) + size_t(x)) * 4];
                if (p[3] > 0) {
                    check(p[0] == ink && p[1] == ink && p[2] == ink && p[3] == 200, "text pixel ink RGB and alpha");
                    ++textPixels;
                }
            }
        }
        check(textPixels > 0, "rendered text pixels present");

        if (whiteText) {
            namespace fs = std::filesystem;
            const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
            const fs::path dir = fs::temp_directory_path() / ("neo2p_cbar_test_" + std::to_string(stamp));
            std::error_code ec;
            fs::create_directories(dir, ec);
            const fs::path file = dir / "colorbar.png";
            check(neo2p::core::writePng(file, rgba.data(), w, h, 4), "writePng RGBA");
            std::ifstream in(file, std::ios::binary);
            std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            in.close();
            fs::remove_all(dir, ec);
            const auto be32 = [&](size_t off) {
                return (uint32_t(bytes[off]) << 24) | (uint32_t(bytes[off + 1]) << 16) |
                       (uint32_t(bytes[off + 2]) << 8) | uint32_t(bytes[off + 3]);
            };
            check(bytes.size() > 33, "RGBA PNG header size");
            const uint8_t sig[] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
            check(std::equal(std::begin(sig), std::end(sig), bytes.begin()), "PNG signature");
            check(be32(8) == 13 && bytes[12] == 'I' && bytes[13] == 'H' && bytes[14] == 'D' && bytes[15] == 'R', "IHDR chunk");
            check(int(be32(16)) == w && int(be32(20)) == h, "IHDR width and height");
            check(bytes[24] == 8 && bytes[25] == 6, "IHDR 8-bit RGBA color type 6");
        }
    }
}
}

int main() {
    try {
        using namespace scatter_trace;
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const std::vector<float> f{12, 12, 18, 12, 12}, neu{4, 4, 4, 4, 4}, spks{0, 0, 6, 0, 0};
        neo2p::ExtractOptions eo;
        eo.fs = 2, eo.sigBaseline = 0.1, eo.winBaseline = 2.5, eo.threads = 1;
        const auto makeTrace = [&](int signal, int filter = None, double width = 0, float c = 0.5f, int base = Unchanged) {
            return make(f.data(), neu.data(), spks.data(), int(f.size()), signal, c, eo, base, filter, width);
        };
        check(makeTrace(F) == f && makeTrace(Fneu) == neu && makeTrace(Spks) == spks, "raw signal selection");
        check(makeTrace(Corrected) == std::vector<float>({10, 10, 16, 10, 10}), "corrected default");
        check(makeTrace(Corrected, None, 0, 1) == std::vector<float>({8, 8, 14, 8, 8}), "editable c");
        check(makeTrace(ScaledFneu) == std::vector<float>({2, 2, 2, 2, 2}), "comparison c Fneu");
        const auto avg = makeTrace(Spks, Mean, 3);
        check(avg == std::vector<float>({0, 2, 2, 2, 0}), "centred mean");
        check(makeTrace(Spks, Median, 3) == std::vector<float>({0, 0, 0, 0, 0}), "median removes isolated impulse");
        const float medianSamples[] = {0, 2, 10, 6};
        check(make(medianSamples, nullptr, nullptr, 4, F, 0, eo, Unchanged, Median, 3) == std::vector<float>({1, 2, 6, 8}),
              "median averages even-sized edge window");
        const float medDuplicates[] = {4, 1, 4, 4, nan, 2, 1, 2, 9, 9};
        const auto med = make(medDuplicates, nullptr, nullptr, 10, F, 0, eo, Unchanged, Median, 5);
        // Independent sorting reference over a centred clipped window, including duplicates and gaps.
        for (int t = 0; t < 10; ++t) {
            if (!neo2p::core::finiteBits(medDuplicates[t])) { check(!neo2p::core::finiteBits(med[size_t(t)]), "median preserves missing centre"); continue; }
            std::vector<float> sorted;
            for (int j = std::max(0, t - 2); j <= std::min(9, t + 2); ++j)
                if (neo2p::core::finiteBits(medDuplicates[j])) sorted.push_back(medDuplicates[j]);
            std::sort(sorted.begin(), sorted.end());
            near(med[size_t(t)], (double(sorted[(sorted.size() - 1) / 2]) + sorted[sorted.size() / 2]) / 2, "sliding median vs sort");
        }
        const auto gauss = makeTrace(Spks, Gaussian, 1);
        near(gauss[2], 6 / (1 + 2 * std::exp(-0.5) + 2 * std::exp(-2.0)), "Gaussian centre");
        near(gauss[0], 6 * std::exp(-2.0) / (1 + std::exp(-0.5) + std::exp(-2.0) + std::exp(-4.5)), "Gaussian edge");
        near(gauss[4], gauss[0], "Gaussian symmetry");
        const auto dff = makeTrace(Corrected, None, 0, 0.5f, Dff);
        near(dff[2], 0.6, "corrected dF/F");
        near(dff[0], 0, "dF/F baseline");
        near(makeTrace(F, None, 0, 0.5f, Dff)[2], 0.5, "raw F dF/F has its own baseline");
        check(makeTrace(Corrected, None, 0, 0.5f, Subtract) == std::vector<float>({0, 0, 6, 0, 0}), "maximin subtraction");
        check(makeTrace(Corrected, Mean, 3, 0.5f, Subtract) == avg, "baseline before filter");
        check(makeTrace(Fneu, None, 0, 0.5f, Subtract) == std::vector<float>({0, 0, 0, 0, 0}), "Fneu baseline independent");
        check(makeTrace(Spks, None, 0, 0.5f, Subtract) == spks, "spks have no baseline processing");
        {  // the percentile F0 and the median before the filter 
            const auto withExtra = [&](int signal, int base, int filter, double width, Extra x) {
                return make(f.data(), neu.data(), spks.data(), int(f.size()), signal, 0.5f, eo, base, filter, width, {}, nullptr, x);
            };
            check(withExtra(Corrected, SubtractPercentile, None, 0, {20, 0}) == std::vector<float>({0, 0, 6, 0, 0}), "percentile 20 of the whole trace");
            const auto pdff = withExtra(Corrected, DffPercentile, None, 0, {20, 0});
            near(pdff[2], 0.6, "percentile dF/F");
            check(withExtra(Corrected, SubtractPercentile, None, 0, {100, 0}) == std::vector<float>({-6, -6, 0, -6, -6}), "percentile 100: the maximum");
            const float ramp[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
            const auto rp = make(ramp, nullptr, nullptr, 12, F, 0, eo, SubtractPercentile, None, 0, {}, nullptr, Extra{50, 5});
            const auto ref = s2p::post::runningPercentile(ramp, 12, 5, 50);
            bool same = rp.size() == 12;
            for (int i = 0; i < 12 && same; ++i) same = std::abs(rp[size_t(i)] - (ramp[i] - ref[size_t(i)])) < 1e-6f;
            check(same, "running percentile as the post-process window's");
        }
        {  // post-process: the median just before the smoothing , and in the spec
            s2p::post::Options po;po.signal=s2p::post::kF;po.baseline=s2p::post::kNoBaseline;po.scale=s2p::post::kNoScale;po.fs=1;po.threads=1;
            const std::vector<float> jump{1, 1, 9, 1, 1, 1, 2, 3, 4, 5};
            check(s2p::post::process(jump, {}, {}, 1, 10, po) == jump, "post: none by default");
            po.smoothMedianFrames = 3;
            check(s2p::post::process(jump, {}, {}, 1, 10, po) == std::vector<float>({1, 1, 1, 1, 1, 1, 2, 3, 4, 4}), "post: median before the smoothing (the ends over the end frames)");
            po.smoothS = 3;  // then the moving mean over 3
            const auto both = s2p::post::process(jump, {}, {}, 1, 10, po);
            near(both[1], 1, "post: the jump gone before the mean"), near(both[7], 3, "post: the mean after the median");
            s2p::post::Options back;s2p::post::Selection sel;std::string e;
            check(s2p::post::fromJson(s2p::post::toJson(po, sel), back, sel, e) && back.smoothMedianFrames == 3, "post: smoothing_median_frames in the spec");
        }
        eo.sigBaseline = 0.7, eo.winBaseline = 1.5;
        auto corrected = makeTrace(Corrected), residual = corrected;
        neo2p::baselineMaximin(residual, 1, int(f.size()), eo);
        const auto actual = makeTrace(Corrected, None, 0, 0.5f, Dff);
        for (size_t i = 0; i < f.size(); ++i) near(actual[i], residual[i] / (corrected[i] - residual[i]), "matches extraction baseline");
        check(makeTrace(Corrected, None, 0, 0.5f, Subtract) == residual, "subtraction equals extraction baseline");
        const float gap[] = {10, nan, 16, 10, 10};
        const auto missing = make(gap, neu.data(), nullptr, 5, Corrected, 0.5f, eo, Dff, Gaussian, 1);
        check(!neo2p::core::finiteBits(missing[1]) && neo2p::core::finiteBits(missing[0]) && neo2p::core::finiteBits(missing[2]), "missing remains gap");
        const auto missingMean = make(gap, nullptr, nullptr, 5, F, 0, eo, Unchanged, Mean, 3);
        check(!neo2p::core::finiteBits(missingMean[1]) && missingMean[0] == 10 && missingMean[2] == 13, "mean skips missing neighbors");
        const float zero[] = {0, 0, 0};
        for (float v : make(zero, zero, nullptr, 3, Corrected, 0.7f, eo, Dff, None, 0))
            check(!neo2p::core::finiteBits(v), "zero baseline undefined");
        check(f[2] == 18 && neu[2] == 4 && spks[2] == 6, "inputs unchanged");
        membersAndFft();
        displayCacheAndOutline();
        scatterBoxSelection();
        colorbarAndRgbaPng();
        std::puts("shared ROI trace: signal/filters/baseline, member boundaries/gaps, FFT vs direct, cancellation/shared cache, overlap highlight, zoom and clipped selection, colorbar ticks & RGBA PNG: OK");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
