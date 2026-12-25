// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "s2p_run.h"
#include "s2p_view.h"
#include "post_run.h"
#include "detection_history.h"
#include "s2p_select.h"
#include "cells.h"
#include "finite_bits.h"
#include "pipeline.h"
#include "plain_tiff.h"
#include "run_path.h"
#include "test_temp_env.h"

#ifdef NEO2P_TEST_UMAP
#include "umap.h"
#endif

#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <cstring>
#include <iterator>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>
#ifdef _WIN32
#include <windows.h>
#endif

namespace fs = std::filesystem;
namespace cur = s2p::curation;
using nlohmann::json;

namespace {
struct TempFolder {
    fs::path path;
    TempFolder() {
        const fs::path parent = fs::temp_directory_path();
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        for (int i = 0; i < 100; ++i) {
            path = parent / ("neo2p-roi-quality-test-" + std::to_string(stamp) + "-" + std::to_string(i));
            if (fs::create_directory(path)) return;
        }
        throw std::runtime_error("Cannot create test folder");
    }
    ~TempFolder() {
        std::error_code ec;
        neo2p::removeRunTree(path, ec);
    }
};

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

void writeJson(const fs::path& path, const json& data) {
    std::ofstream out(path, std::ios::binary);
    out << data.dump() << '\n';
    out.close();
    require(bool(out), "Cannot write " + path.u8string());
}

void testScaleColumn() {
    std::vector<s2p::RoiStat> stat(5);
    stat[1].somaDiameterOffset = stat[3].somaDiameterOffset = -15;
    stat[2].somaDiameterOffset = stat[4].somaDiameterOffset = 15;
    stat[0].manual = true;
    const std::vector<double> labels = {1, .99, 0, .2, 1, .8, 0, .8, 0, std::numeric_limits<double>::quiet_NaN()};
    auto list = [&](int group) {
        std::vector<int> rows;
        for (int i = 0; i < int(stat.size()); ++i)
            if (cur::inGroup(labels[2 * i] > .5, group)) rows.push_back(i);
        cur::sortRows(rows, stat, labels, cur::Scale, true);
        return rows;
    };
    require(list(0) == std::vector<int>({0, 2}) && list(1) == std::vector<int>({1, 3, 4}) &&
            list(2) == std::vector<int>({1, 3, 0, 2, 4}), "Sort diameter offsets within the ordinary Cell label groups");
    auto all = list(2);
    cur::sortRows(all, stat, labels, cur::Scale, false);
    require(all == std::vector<int>({2, 4, 0, 1, 3}) && cur::value(stat, labels, 0, cur::Scale) == 0.,
            "Descending Scale order keeps ties in ROI order and manual ROIs at zero");
}

void testReviewRanking() {
    std::vector<neo2p::RoiStat> rows(4);
    for (int i = 0; i < 4; ++i) {
        auto& r = rows[i];
        const double v = i < 2 ? 1. : i;
        r.compact = 5 - v;
        r.npix = int(v);
        r.solidity = r.imgCorr = r.vcorrRing = r.maxProjRing = v;
        r.snr = r.skew = float(5 - v);
        r.peakZ = r.spksMaxZ = r.maxFExcessZ = 5 - v;
        r.neoProb = .41;
    }
    // Tied rows occupy mid-percentile 1/4 in structure and 3/4 in function.
    const auto scores = s2p::neoProbReviewScores(rows);
    require(scores == std::vector<double>({.375, .375, .5625, .6875}), "Within-plane review ranks and compactness sign");
    require(rows.front().neoProb == .41, "Review ranking must preserve classifier score");
    rows.resize(1);
    require(s2p::neoProbReviewScores(rows) == std::vector<double>({.5}), "Singleton review is neutral");
    require(s2p::neoProbReviewScores({}).empty(), "Empty review catalog");
}

void testBinning() {
    uint64_t invalid = 0x12;
    const int16_t raw[] = {2, 6, 10, 14, 18, 22};
    for (int bin : {1, 2, 3, 4}) for (bool decimate : {false, true}) {
        float out[6];
        uint8_t valid[6];
        for (bool mask : {false, true}) {
            neo2p::extractChannelToFloat(raw, out, 6, 1, 6 / bin, bin, decimate, 0, &invalid, 1, valid, mask);
            for (int x = 0; x < 6 / bin; ++x) {
                int n = decimate ? 1 : bin, start = x * bin;
                bool supported = !(invalid & (((1u << n) - 1) << start));
                float mean = float(raw[start] + raw[start + n - 1]) / 2;
                require(valid[x] == supported && (mask && !supported ? std::isnan(out[x]) : out[x] == mean), "x-bin support");
            }
        }
    }
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    std::vector<float> bins{nan,nan,-0.f, 2,-inf,1, inf,nan,2, 6,inf,3};
    std::vector<float> expected{4,0,-0.f, 2,0,1, 4,0,2, 6,0,3};
    for (int pass = 0; pass < 2; ++pass) {
        neo2p::fillNonFiniteBins(bins, 4, 1, 3);
        require(!std::memcmp(bins.data(), expected.data(), bins.size() * sizeof(float)), "finite detection bins");
    }
    for (bool empty : {false, true}) {
        std::vector<float> trace{nan,2,inf,6,nan};
        if (empty) std::fill(trace.begin(), trace.end(), nan);
        const auto missing = neo2p::fillMissing(trace.data(), 1, 5);
        require(trace == (empty ? std::vector<float>(5) : std::vector<float>{2,2,4,6,6}), "missing interpolation");
        neo2p::restoreMissing(trace.data(), 1, 5, missing);
        for (int t = 0; t < 5; ++t) require(std::isnan(trace[t]) == (empty || t % 2 == 0), "restore missing timestamps");
    }
}

// The NaN-only path has no byte validity output (as in trace extraction). Test word boundaries, padding,
// sparse and dense masks and an untouched row, with and without a packed output requested.
void testPackedNaNMask() {
    constexpr int H = 4;
    constexpr float zero = 17, guard = -123456;
    for (int W : {1, 63, 64, 65, 128, 129}) {
        const size_t words = (size_t(W) + 63) / 64, px = size_t(W) * H;
        std::vector<int16_t> raw(px);
        std::vector<uint64_t> invalid(size_t(H) * words);
        std::vector<uint8_t> valid(px, 1);
        for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
            const size_t i = size_t(y) * W + x;
            raw[i] = int16_t(int(i % 511) - 255);
            const bool missing = (y == 1 && (x == 0 || x == 63 || x == 64 || x == W - 1)) ||
                                 y == 2 || (y == 3 && x % 7 == 0);
            if (missing) invalid[size_t(y) * words + x / 64] |= uint64_t(1) << (x % 64), valid[i] = 0;
        }
        // Set padding bits as well: they must not touch the next row, or write past the destination.
        if (W % 64) for (int y = 0; y < H; ++y)
            invalid[size_t(y + 1) * words - 1] |= ~((uint64_t(1) << (W % 64)) - 1);
        for (bool packed : {false, true}) {
            std::vector<float> out(px + 2, guard);
            std::vector<uint64_t> copied;
            neo2p::extractChannelToFloat(raw.data(), out.data() + 1, W, H, W, 1, false, zero,
                                         invalid.data(), words, nullptr, true, packed ? &copied : nullptr);
            require(out.front() == guard && out.back() == guard, "packed NaN mask writes only the image");
            if (packed) require(copied == invalid, "packed NaN mask preserves the packed output");
            for (size_t i = 0; i < px; ++i)
                require(valid[i] ? out[i + 1] == float(raw[i]) - zero : std::isnan(out[i + 1]), "packed NaN mask");
        }
    }
}

void testMaskedExtraction(const fs::path& dir) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    neo2p::Masks masks{{{0,1}}, {{2,3}}, {{.25f,.75f}}};
    for (int T : {3, 16, 17}) for (bool fail : {false, true}) for (bool empty : {false, true}) {
        masks.neuropil[0] = empty ? std::vector<uint32_t>{} : std::vector<uint32_t>{2,3};
        auto frame = [&](int t, float* v) {
            v[0] = t % 4 == 2 ? nan : 4;
            v[1] = t % 4 == 1 || t % 4 == 2 ? nan : 12;
            v[2] = t % 4 == 1 || t % 4 == 3 ? nan : 20;
            v[3] = t % 4 == 3 ? nan : 40;
            return !(fail && t == 1);
        };
        std::vector<float> F, N;
        neo2p::extractTraces(masks, T, 4, frame, 1, F, N);
        for (int t = 0; t < T; ++t) {
            require((fail && t == 1) || t % 4 == 2 ? std::isnan(F[t]) : F[t] == (t % 4 == 1 ? 4 : 10), "weighted extraction");
            require((fail && t == 1) || (!empty && t % 4 == 3) ? std::isnan(N[t]) : N[t] == (empty ? 0 : t % 4 == 1 ? 40 : 30), "neuropil extraction");
        }
    }
    for (double coeff : {0., .7}) {
        std::vector<neo2p::RoiStat> stat(1);
        stat[0].xpix = {8}, stat[0].ypix = {8}, stat[0].lam = {1};
        neo2p::ExtractOptions o;
        o.neuropilCoefficient = coeff;
        neo2p::CellsOutput out;
        std::string report, err;
        s2p::Progress progress;
        progress.set("Traces", 5);
        std::atomic<int> reading{0};
        auto frame = [&](int t, float* v) {
            const auto now = progress.snapshot();
            reading += now.stage == "Traces" && now.step == neo2p::TraceProgress::Frames && now.total == 5 && now.done < 5;
            std::fill_n(v, 256, t == 2 ? nan : 10.f);
            v[136] = t == 1 ? nan : 20.f;
            return true;
        };
        require(neo2p::cellsAndSave(stat,16,16,5,frame,o,"",dir,out,report,err,nullptr,{},&progress.traces), err);
        require(reading == 5 && progress.traces.frames == 5, "every frame read is counted for the progress bar");
        const auto last = progress.snapshot();
        require(last.step == neo2p::TraceProgress::Writing && last.done == 5 && last.total == 5, "the bar stays full after the frames");
        progress.set("next stage", 3, 1);
        const auto next = progress.snapshot();
        require(next.step == neo2p::TraceProgress::None && next.done == 1 && next.total == 3, "a new stage has its own count");
        for (int t = 0; t < 5; ++t)
            require(std::isnan(out.F[t]) == (t == 1) && std::isnan(out.Fneu[t]) == (t == 2) &&
                    std::isnan(out.spks[t]) == (t == 1 || (coeff && t == 2)), "spike dependency mask");
    }
}

// The neuropil summed as integers gives the bits of the sums in the list's order: frames of integers, halves and
// quarters (with NaN, Inf and -0), of other values, some of each, and of the largest values taken (and just past them);
// neuropil lists sorted, whole, shuffled, with repeats, empty and at the image's end; frames not there; one frame at a
// time and four, one thread and several.
void testExactNeuropil() {
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    std::mt19937 rng(20261209);
    auto below = [&](uint32_t n) { return uint32_t(rng() % n); };
    for (int px : {1, 7, 8, 9, 64, 1000, 4096}) {
        neo2p::Masks m, sorted;  // sorted: no ROI of more blocks of 8 pixels than the whole image
        for (int k = 0; k < 7; ++k) {
            std::vector<uint32_t> cell, np;
            std::vector<float> lam;
            for (int i = 0, c = 1 + int(below(5)); i < c; ++i) cell.push_back(below(uint32_t(px))), lam.push_back(float(1 + below(100)));
            const float sum = std::accumulate(lam.begin(), lam.end(), 0.f);
            for (float& w : lam) w /= sum;
            if (k == 1) for (int i = 0; i < px; ++i) np.push_back(uint32_t(i));           // whole
            else if (k == 4) np = {uint32_t(px - 1)};                                     // the last pixel
            else if (k == 5) for (int i = std::max(0, px - 11); i < px; ++i) np.push_back(uint32_t(i));
            else if (k != 6) for (int i = 0; i < px; ++i) if (below(2)) np.push_back(uint32_t(i));  // (6: none)
            if (k == 2) std::shuffle(np.begin(), np.end(), rng);
            if (k == 3) for (int i = 0, c = int(np.size()); i < c; i += 3) {
                const uint32_t again = np[size_t(i)];
                np.insert(np.begin() + below(uint32_t(np.size())), again);
            }
            m.cell.push_back(cell), m.lam.push_back(lam), m.neuropil.push_back(np);
            if (k != 2 && k != 3) sorted.cell.push_back(cell), sorted.lam.push_back(lam), sorted.neuropil.push_back(np);
        }
        // the whole image is ceil(px / 8) blocks of 8 pixels: the largest value extractTraces() sums as integers
        const float largest = float(std::min<uint64_t>(uint64_t(1) << 24, uint64_t(0x7fffffff) / uint64_t((px + 7) / 8))) / 4;
        for (int kind = 0; kind < 9; ++kind) for (int T : {3, 17, 40}) {
            std::vector<float> movie(size_t(T) * px);
            for (int t = 0; t < T; ++t) for (int i = 0; i < px; ++i) {
                float& v = movie[size_t(t) * px + i];
                const float whole = float(int(below(65536 * 2)) - 65536);
                const int k = kind == 4 ? t % 4 : kind;
                v = k == 0 ? whole : k == 1 ? whole / 2 : k == 2 ? whole / 4 : k == 3 ? whole / 3 :
                    kind == 5 ? largest : kind == 6 ? -largest : kind == 7 ? (below(2) ? largest : -largest) :
                    below(50) ? largest : std::nextafter(largest, inf);
                if (kind < 5) {
                    const uint32_t r = below(40);
                    if (r < 3) v = nan;
                    else if (r == 3) v = inf;
                    else if (r == 4) v = -inf;
                    else if (r == 5) v = -0.f;
                    if (t % 9 == 7) v = i % 2 ? nan : -0.f;  // a frame of nothing but -0 and NaN
                }
            }
            auto frame = [&](int t, float* buf) {
                std::copy_n(movie.data() + size_t(t) * px, px, buf);
                return t % 11 != 5;
            };
            const neo2p::Masks& masks = kind < 5 ? m : sorted;
            for (int threads : {1, 3}) {
                std::vector<float> F, N, listF, listN;
                neo2p::extractTraces(masks, T, size_t(px), frame, threads, F, N);
                neo2p::extractTraces(masks, T, size_t(px), frame, threads, listF, listN, false);
                require(F.size() == listF.size() && N.size() == listN.size() &&
                        !std::memcmp(F.data(), listF.data(), F.size() * sizeof(float)) &&
                        !std::memcmp(N.data(), listN.data(), N.size() * sizeof(float)),
                        "exact neuropil sums: px " + std::to_string(px) + ", kind " + std::to_string(kind) + ", T " + std::to_string(T));
            }
        }
    }
}

std::vector<float> readFloats(const fs::path& file) {
    std::vector<float> values;
    std::vector<int64_t> shape;
    require(neo2p::readNpyAs(file, "<f4", shape, values), file.u8string());
    return values;
}

void testRedeconvolution(const fs::path& dir) {
    for (int frames : {3, 4}) {
        std::vector<neo2p::RoiStat> stat(1);
        stat[0].xpix = {8}, stat[0].ypix = {8}, stat[0].lam = {1};
        neo2p::ExtractOptions options;
        options.neuropilCoefficient = .7;
        auto frame = [](int t, float* values) {
            std::fill_n(values, 256, t == 1 ? std::numeric_limits<float>::quiet_NaN() : 0.f);
            values[136] = t == 1 ? 100.f : t == 3 ? 50.f : 10.f;
            return true;
        };
        neo2p::CellsOutput initial;
        std::string report, err;
        require(neo2p::cellsAndSave(stat, 16, 16, frames, frame, options, "", dir, initial, report, err), err);
        s2p::PlaneData plane;
        plane.dir = dir;
        plane.ops = {{"extract", {{"neucoeff", .7}}}};
        plane.T = frames;
        plane.stat = stat;
        plane.F = initial.F;
        plane.Fneu = initial.Fneu;
        require(s2p::redeconvolve(plane, options.tau, err), err);
        for (int t = 0; t < frames; ++t) {
            require(plane.F[t] == initial.F[t] && (t == 1 ? std::isnan(plane.Fneu[t]) : plane.Fneu[t] == 0), "original traces restored");
            require(t == 1 ? std::isnan(initial.spks[t]) && std::isnan(plane.spks[t]) : initial.spks[t] == plane.spks[t],
                    "repeat deconvolution matches initial spikes");
        }
    }
}

void checkStats(const fs::path& dir) {
    const auto bins = readFloats(dir / "binned.npy");
    const auto mean = readFloats(dir / "meanImg.npy"), sd = readFloats(dir / "stdImg.npy"), mx = readFloats(dir / "maxImg.npy");
    require(bins.size() == 2048 && bins[24] == 2 && bins[1024 + 24] == 6 && std::isnan(bins[31]), "per-pixel bin counts");
    require(mean[24] == 6 && std::abs(sd[24] - std::sqrt(40./3)) < 1e-6 && mx[24] == 6, "tail contributes only to mean and variance");
    require(mean[31] == 0 && sd[31] == 0 && mx[31] == 0, "finite unsupported images");
    const auto mn = readFloats(dir / "minImg.npy");  // (Max - Min, )
    require(mn.size() == mx.size() && mn[24] == 2 && mn[31] == 0, "minImg: the binned movie's minimum");
}

void testPipelineSupport(const fs::path& dir) {
    using namespace neo2p;
    using namespace neo2p::core;
    std::string report, err;
    std::atomic<bool> cancel{false};
    const int values[] = {2,100,4,8,10};
    const auto input = dir / "signal.tif";
    PlainTiffWriter writer;
    PlainTiffWriter::Layout layout;
    layout.width = 64, layout.height = 32, layout.frames = 5;
    layout.adZero = 8192;  // AD values about 8192, as the acquisition software's (no session.json here)
    require(writer.open(input, layout, err), err);
    for (int t = 0; t < 5; ++t) {
        std::vector<uint16_t> raw(2048, uint16_t(8192 + values[t]));
        for (int x = 0; x < 4; ++x) {
            const int twice[] = {1,-1,3,-3};
            raw[64 + 2 + x * 2] = uint16_t(8192 + twice[x]);
            raw[64 + 3 + x * 2] = 8192;
        }
        require(writer.writePage(t, raw.data(), err), err);
    }
    require(writer.close(1, err), err);
    std::vector<Member> members;
    require(openSession({input}, 1, members, err), err);
    vproc::MotionTable correction;
    correction.T = 5, correction.Z = 1;
    auto& lane = correction.planes.emplace_back();
    const auto grid = motion::blockGrid(64,32,16);
    lane.width = 64, lane.height = 32, lane.bx = int(grid.cx.size()), lane.by = int(grid.cy.size());
    lane.cx = grid.cx, lane.cy = grid.cy, lane.block = grid.block, lane.blockH = grid.blockH;
    lane.frames.resize(5);
    for (int t = 0; t < 5; ++t) {
        auto& sh = lane.frames[t];
        sh.ok = true;
        sh.dx.assign(size_t(lane.bx) * lane.by, t == 1 ? 24.f : 2.f);
        sh.dy.assign(sh.dx.size(), 0);
    }
    require(correction.save(dir / (members[0].name + "_motion.json"), err), err);
    RunOptions opts;
    opts.motion = RunOptions::kFile;
    opts.xbin = 2, opts.fs = 5, opts.binSize = 2, opts.threads = 1;
    opts.keepBinned = opts.movie = opts.dataBin = true;
    auto& roi = opts.rois.emplace_back();
    roi.plane = 0, roi.xpix = {31}, roi.ypix = {0};
    std::vector<PlaneOutput> result;
    require(runPipeline(members,opts,dir / "offline",result,report,err,cancel), err);
    auto plane = dir / "offline" / "plane0";
    checkStats(plane);
    require(std::isnan(readFloats(plane / "F.npy")[0]), "edge ROI missing");
    std::vector<int16_t> movie;
    std::vector<int64_t> shape;
    require(readNpyAs(plane / "mov.npy", "<i2", shape, movie), "read mov.npy");
    std::vector<int16_t> binary(movie.size());
    std::ifstream stream(plane / "data.bin", std::ios::binary);
    require(movie.size() == 5120 && stream.read(reinterpret_cast<char*>(binary.data()),binary.size()*2) && stream.peek() == EOF, "registered movie length");
    require(binary[31] == 2 && movie[31] == 2, "finite replicated edge");
    for (int x = 0; x < 4; ++x) {
        const int even[] = {0,0,2,-2}, away[] = {1,-1,2,-2};
        require(binary[32+x] == even[x] && movie[32+x] == away[x], "movie rounding");
    }
    ::s2p::Source src;
    s2pview::Motion motion;
    motion.mode = s2pview::Motion::kFile;
    require(s2pview::prepare(input, motion, src, report, err, cancel, nullptr, 2), err);
    require(src.planes[0].xcut == 12, "local shifts set the crop");
    ::s2p::RunOptions gui;
    gui.keepBinned = gui.writeBin = true;
    gui.fs = 5, gui.binSize = 2, gui.threads = 1;
    std::vector<::s2p::PlaneResult> planes;
    require(::s2p::run(src,gui,dir / "gui",planes,report,err,cancel), err);
    checkStats(planes.front().dir);
#ifdef _WIN32
    {
        auto deep=dir/"deep-temp-legacy";
        while(neo2p::absolutePath(deep).wstring().size()<217){const auto n=neo2p::absolutePath(deep).wstring().size();deep/=std::string(std::min<size_t>(24,216-n),'g');}
        fs::create_directories(neo2p::ioPath(deep,64));
        auto settings=gui;settings.keepBinned=false;
        for(bool fallback:{false,true}){
            TestTempEnv env(fallback?deep/"missing":deep);report.clear();err.clear();
            const auto out=dir/(fallback?"gui-temp-fallback":"gui-temp-local");
            std::vector<::s2p::PlaneResult> r;
            require(::s2p::run(src,settings,out,r,report,err,cancel),err);
            bool empty=false;
            require((report.find("(local, removed after the detection)")!=std::string::npos)==!fallback&&
                !neo2p::runPathExists(out/"plane0/binned.npy")&&neo2p::runDirectoryEmpty(deep,empty,err)&&empty,
                "Legacy GUI detection bins deep TEMP/fallback cleanup: "+report);
        }
        TestTempEnv env(deep);auto stopped=src;auto read=src.frameEx;
        stopped.frameEx=[&](int t,const auto& which,const auto& bufs,const auto& valid,bool mask){cancel=true;return read(t,which,bufs,valid,mask);};
        std::vector<::s2p::PlaneResult> r;report.clear();err.clear();
        require(!::s2p::run(stopped,settings,dir/"gui-temp-cancel",r,report,err,cancel)&&cancel,"Cancel in detection pass");
        cancel=false;bool empty=false;
        require(neo2p::runDirectoryEmpty(deep,empty,err)&&empty,"Canceled detection left scratch files");
        std::printf("  PASS  Legacy GUI bins deep TEMP, output fallback, Cancel cleanup\n");
    }
#endif
    ::s2p::PlaneData data;
    require(::s2p::loadPlane(planes.front().dir, data, err), err);
    require(data.ops.at("crop") == json::array({0,32,8,24}), "detection crop cap");
    RoiStat edge;
    edge.xpix = {31}, edge.ypix = {0}, edge.lam = {1};
    require(::s2p::addRoi(data, edge, src, 0, err, cancel), err);
    require(std::isnan(data.F.back()), "added ROI respects frame support");
    for (double coeff : {0., .7}) {
        const size_t first = data.F.size() - 5;
        std::fill_n(data.F.data() + first, 5, 2.f);
        std::fill_n(data.Fneu.data() + first, 5, 1.f);
        data.F[first+1] = data.Fneu[first+2] = std::numeric_limits<float>::quiet_NaN();
        data.ops["extract"]["neucoeff"] = coeff;
        require(::s2p::redeconvolve(data, 1., err), err);
        for (int t = 0; t < 5; ++t)
            require(std::isnan(data.spks[first+t]) == (t == 1 || (coeff != 0 && t == 2)), "redeconvolution dependency mask");
    }
    // A missing second plane makes the batched read fail. Its readable sibling must still reach data.bin.
    src.planes.resize(2);
    auto corrected = src.frameEx;
    for(int pass=0;pass<2;++pass){
        auto absent=[pass](int t){return pass?(t==0||t==2||t==4):(t==1||t==4);};
        src.frameEx = [corrected,absent](int t, const auto& which, const auto& bufs, const auto& valid, bool mask) {
            if (which.size() > 1 || (which.front() == 1 && absent(t))) return false;
            return corrected(t, {0}, bufs, valid, mask);
        };
        require(::s2p::run(src,gui,dir / ("partial"+std::to_string(pass)),planes,report,err,cancel), err);
        for(int k=0;k<2;++k){
            std::ifstream bin(planes[k].dir/"data.bin",std::ios::binary);
            std::vector<int16_t> frame(1024);
            for(int t=0;t<5;++t){
                const bool read=bool(bin.read(reinterpret_cast<char*>(frame.data()),frame.size()*sizeof(int16_t)));
                const int want=k&&absent(t)?0:values[t];
                require(read&&frame[0]==want,"per-plane binary fallback");
                if(k&&absent(t))require(std::all_of(frame.begin(),frame.end(),[](int16_t v){return v==0;}),
                    "all pixels of missing binary frame are zero");
            }
            require(bin.peek()==EOF,"per-plane binary fallback exact length");
        }
    }
    std::printf("  PASS  per-plane binary fallback: leading, interior and trailing missing frames zero\n");
}

void testMeasures(const fs::path& dir) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const json ops = {{"Ly", 8}, {"Lx", 8}, {"nframes", 8}, {"crop", {1, 7, 1, 7}}};
    writeJson(dir / "ops.json", ops);
    std::vector<s2p::RoiStat> stat(2);
    stat[0].xpix = {2}, stat[0].ypix = {2}, stat[0].lam = {1};
    stat[1].xpix = {0}, stat[1].ypix = {0}, stat[1].lam = {1};
    std::string err;
    if (!neo2p::writeStatJson(dir / "stat.json", stat, err)) throw std::runtime_error(err);
    const std::vector<float> F = {-5, -3, -5, -2, -4, -1, -4, -2, -10, -10, -10, -10, -10, -10, -10, -10};
    std::vector<float> spikes(16, 0);
    spikes[0] = nan, spikes[3] = 6;
    std::vector<float> vcorr(36, 2), proj(36, 4);
    vcorr[0] = proj[0] = nan;
    vcorr[7] = 5, proj[7] = 10;
    const std::vector<double> iscell = {0, .23, 1, .91};
    require(neo2p::writeNpy(dir / "F.npy", "<f4", {2, 8}, F) &&
            neo2p::writeNpy(dir / "Fneu.npy", "<f4", {2, 8}, std::vector<float>(16, -10)) &&
            neo2p::writeNpy(dir / "spks.npy", "<f4", {2, 8}, spikes) &&
            neo2p::writeNpy(dir / "iscell.npy", "<f8", {2, 2}, iscell) &&
            neo2p::writeNpy(dir / "Vcorr.npy", "<f4", {6, 6}, vcorr) &&
            neo2p::writeNpy(dir / "max_proj.npy", "<f4", {6, 6}, proj), "Cannot write the plane fixture");
    s2p::PlaneData p;
    if (!s2p::loadPlane(dir, p, err)) throw std::runtime_error(err);
    require(p.vcorr.size() == 64 && p.maxProj.size() == 64 && std::isnan(p.vcorr[0]) && p.vcorr[18] == 5 &&
            std::isnan(p.maxProj[63]) && p.maxProj[18] == 10, "Expand crop to image coordinates with NaN padding");
    s2p::roiMeasures(p);
    const double invNoise = 0.6745 * std::sqrt(2.0);
    require(std::abs(p.stat[0].spksMaxZ - 6 * invNoise) < 1e-6 &&
            std::abs(p.stat[0].maxFExcessZ - 9 * invNoise) < 1e-6 && std::isnan(p.stat[0].fRatio),
            "Use the same difference MAD for both trace features despite negative Fneu and a missing spike sample");
    require(p.stat[0].vcorrRing == 3 && p.stat[0].maxProjRing == 2.5 &&
            std::isnan(p.stat[1].vcorrRing) && std::isnan(p.stat[1].maxProjRing) && std::isnan(p.stat[1].spksMaxZ),
            "Image contrasts ignore NaN pixels, and an out-of-crop ROI or flat trace yields missing features");
    p.maxProj.assign(64, -1);
    s2p::roiMeasures(p);
    require(std::isnan(p.stat[0].maxProjRing) && p.iscell == iscell && !fs::exists(dir / "iscell_classifier.npy"),
            "A nonpositive ring is unavailable, and scores alone leave cell labels and their backup alone");
    p.stat[0].neoProb = .5, p.stat[1].neoProb = .49;
    if (!s2p::applyNeoProb(p, .50, err)) throw std::runtime_error(err);
    std::vector<int64_t> shape;
    std::vector<double> saved, backup;
    require(neo2p::readNpyAs(dir / "iscell.npy", "<f8", shape, saved) && shape == std::vector<int64_t>{2, 2} &&
            neo2p::readNpyAs(dir / "iscell_classifier.npy", "<f8", shape, backup) && backup == iscell &&
            saved == std::vector<double>{1, .23, 0, .91}, "Applying the threshold writes only column zero and preserves the original backup");
    p.stat[0].somaScore = .25;
    if (!s2p::applySomaScore(p, .30, err)) throw std::runtime_error(err);
    require(p.iscell == std::vector<double>({0, .23, 0, .91}) &&
            neo2p::readNpyAs(dir / "iscell_classifier.npy", "<f8", shape, backup) && backup == iscell,
            "neoSoma review leaves unscored ROIs, probabilities and the first backup alone");
    require(!s2p::applySomaScore(p, 1.5, err), "Invalid neoSoma thresholds are rejected");
    err.clear();
    fs::remove(dir / "Vcorr.npy");
    require(neo2p::writeNpy(dir / "max_proj.npy", "<f4", {4, 9}, proj), "Write a same-length wrong-shaped detection image");
    if (!s2p::loadPlane(dir, p, err)) throw std::runtime_error(err);
    s2p::roiMeasures(p);
    require(p.vcorr.empty() && p.maxProj.empty() && std::isnan(p.stat[0].vcorrRing) && std::isnan(p.stat[0].maxProjRing) &&
            std::isfinite(p.stat[0].neoProb), "A missing or malformed image leaves trace scoring available");
    std::puts("  PASS  cropped detection images, four measures, and label compatibility");
    const auto root=dir/"diameter-headless",plane=root/"plane0";
    fs::create_directories(plane);
    auto pixelOps=ops;pixelOps["diameter"]={2.,2.};
    writeJson(plane/"ops.json",pixelOps);
    require(neo2p::writeStatJson(plane/"stat.json",stat,err)&&
            neo2p::writeNpy(plane/"F.npy","<f4",{2,8},F)&&
            neo2p::writeNpy(plane/"Fneu.npy","<f4",{2,8},std::vector<float>(16,0))&&
            neo2p::writeNpy(plane/"spks.npy","<f4",{2,8},spikes)&&
            neo2p::writeNpy(plane/"iscell.npy","<f8",{2,2},std::vector<double>{1,.23,1,.91}),"Write headless pixel-only fixture");
    writeJson(root/"select.json",json::array({{{"op","label"},{"plane",0},{"cell",false},
        {"where",{{"column","DiamRatio"},{"min",.5},{"max",.6},{"among","all"}}}}}));
    require(s2pview::curateHeadless(root,root/"select.json",root/"report.json")==0&&
            neo2p::readNpyAs(plane/"iscell.npy","<f8",shape,saved)&&saved==std::vector<double>{0,.23,0,.91},
            "Headless where DiamRatio selects finite pixel ratios without physical calibration");

}

bool unitColumns(const std::vector<std::vector<double>>& scores) {
    for (const auto& v : scores) {
        const double mean = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
        const double square = std::inner_product(v.begin(), v.end(), v.begin(), 0.0) / v.size();
        if (std::abs(mean) > 1e-10 || std::abs(square - 1.0) > 1e-10) return false;
    }
    return true;
}

void testMeanIntensityAndView() {
    s2p::PlaneData p;
    p.W=3;p.H=2;p.meanImg={2,8,std::numeric_limits<float>::quiet_NaN(),-4,0,20};
    p.stat.resize(4);p.iscell={1,.8,1,.7,0,.1,0,.2};
    p.stat[0].xpix={0,1,2,-1};p.stat[0].ypix={0,0,0,0};p.stat[0].lam={.99f,.01f,0,0};
    p.stat[1].xpix={0,2};p.stat[1].ypix={1,1};
    p.stat[2].xpix={2};p.stat[2].ypix={0};
    s2p::roiMeasures(p);
    require(p.stat[0].meanIntensity==5 && p.stat[1].meanIntensity==8 &&
            std::isnan(p.stat[2].meanIntensity) && std::isnan(p.stat[3].meanIntensity),
            "MeanImg uniformly averages finite in-bounds ROI pixels without lam weights");
    require(cur::value(p.stat,p.iscell,0,cur::MeanImg)==5 &&
            cur::inRange(p.stat,p.iscell,cur::MeanImg,4,6,2)==std::vector<int>{0},
            "MeanImg is available through the same axis/range access as existing features");
    const auto matrix=cur::scatterFeatures(p.stat,cur::featureBit(cur::MeanImg));
    require(matrix.size()==1 && matrix[0][0]<matrix[0][1],"MeanImg is an optional Multi-D feature");
    const char* old[]={"#","Cell","Prob","NeoProb","Skew","SNR","Compact","Npix","Std","Aspect","Radius","Roughness",
                       "Solidity","PeakZ","F/Fneu","MaxF","NeuCorr","Asym","ImgCorr","Overlap","SpksZ","MaxFExZ","VcorrRing","MaxPRing"};
    for(int i=0;i<24;++i)require(std::string(cur::columnName(i))==old[i] && cur::columnByName(old[i])==i &&
        cur::columnTableId(i)==i && cur::columnFromTableId(i)==i,"Saved legacy columns and ImGui IDs retain their meaning");
    require(cur::TypeTableId==24 && cur::MeanImg==24 && cur::columnTableId(cur::MeanImg)==25 &&
            cur::columnFromTableId(25)==cur::MeanImg && !(cur::coreFeatures() & cur::featureBit(cur::MeanImg)) &&
            (cur::featureBit(cur::MeanImg) & 0xffffffu)==0 && cur::columnVisible(cur::MeanImg,false),
            "The new feature does not reuse Type's ID, old saved feature bits, or default classifier features");
    require(s2p::neoProbClassifierKeys()==std::vector<std::string>{"skew","compact","npix_norm","snr","solidity","peak_z",
            "spks_max_z","max_f_excess_z","vcorr_ring","max_proj_ring","img_corr"},"Classifier inputs remain unchanged");
    p.meanImgMissing=true;s2p::roiMeasures(p);
    require(std::isnan(p.stat[0].meanIntensity),"Missing meanImg does not report the display fallback as a measurement");
    p.meanImgMissing=false;p.meanImg.assign(6,0);s2p::roiMeasures(p);
    require(p.stat[0].meanIntensity==0,"A real zero-valued mean image is measurable");
    cur::View view;
    view.wheel(4,.5,.5);
    require(std::abs(view.u(.5)-.5)<1e-12 && std::abs(view.v(.5)-.5)<1e-12,"Zoom preserves the image point under the cursor");
    const double diameter=12,imageWidth=96,screenWidth=330;
    const double radius=.5*diameter/imageWidth*screenWidth*view.zoom;
    require(std::abs((view.u(.5+radius/screenWidth)-view.u(.5-radius/screenWidth))*imageWidth-diameter)<1e-12,
            "Quick config's displayed circle retains its image-pixel diameter when zoomed");
    view.pan(.1,-.1);
    require(view.u(.5)<.5 && view.v(.5)>.5,"Drag pans in the viewer direction");
    view.reset();require(view.zoom==1 && view.x==0 && view.y==0,"Reset fits the entire image");
    std::puts("  PASS  MeanImg values, feature/column compatibility, and Quick config zoom geometry");
}

void testScoring(const fs::path& dir) {
    constexpr int n = 220;
    s2p::PlaneData p;
    p.stat.resize(n), p.iscell.resize(n * 2);
    for (int i = 0; i < n; ++i) {
        const double x = (i + 1.0) / n;
        auto& s = p.stat[size_t(i)];
        s.snr = float(x), s.skew = float(2 * x), s.peakZ = 3 * x, s.spksMaxZ = 4 * x, s.maxFExcessZ = 5 * x;
        s.solidity = x, s.compact = 2 - x, s.npix = i + 1, s.npixNorm = float(x);
        s.vcorrRing = 2 * x - 1, s.maxProjRing = 1 + x, s.imgCorr = x;
        s.maxF = 15 * x - 200;
        p.iscell[2 * size_t(i)] = i >= n / 2 ? 1 : 0;
    }
    const auto maxF = cur::featureBit(cur::MaxF);
    p.stat.back().maxF = std::numeric_limits<double>::quiet_NaN();
    const auto base = cur::scatterFeatures(p.stat, maxF);
    for (auto& s : p.stat) s.maxF = s.maxF * 3 - 5000;
    const auto offset = cur::scatterFeatures(p.stat, maxF);
    require(base.size() == 1 && offset.size() == 1 && unitColumns(offset) && offset[0].back() == 0,
            "Preprocessing produces a centered, unit-variance column with mean imputation");
    for (int i = 0; i < n; ++i)
        require(std::abs(base[0][size_t(i)] - offset[0][size_t(i)]) < 1e-10, "Scaled asinh is invariant to baseline and gain");
    const auto core = cur::scatterFeatures(p.stat, cur::coreFeatures());
    require(core.size() == 11 && unitColumns(core), "The default mask selects exactly the 11 standardized core features");
    const auto labels = p.iscell;
    s2p::computeNeoProb(p);
    require(p.stat.front().neoProb < .3 && p.stat.back().neoProb > .7 && p.iscell == labels,
            "NeoScore ranks strong signals and structure while retaining the original labels");
    s2p::PlaneData groups;
    groups.stat.resize(3);
    groups.stat[0].skew = std::numeric_limits<float>::quiet_NaN();
    groups.stat[1].skew = std::numeric_limits<float>::quiet_NaN();
    groups.stat[2].skew = std::numeric_limits<float>::quiet_NaN();
    groups.stat[0].snr = 0, groups.stat[1].snr = 1;
    groups.stat[2].snr = std::numeric_limits<float>::quiet_NaN();
    s2p::computeNeoProb(groups);
    require(groups.stat[0].neoProb < .5 && groups.stat[1].neoProb > .5 && std::isnan(groups.stat[2].neoProb),
            "A single available group supplies the score; fully missing features remain unknown");
    neo2p::Classifier rich;
    std::string err;
    const std::string file = (dir / "neo2p_rich_classifier.json").u8string();
    if (!rich.fit(p.stat, p.iscell, s2p::neoProbClassifierKeys(), err) || !rich.save(file, "fixture", n, err))
        throw std::runtime_error(err);
    neo2p::Classifier loaded;
    if (!loaded.load(file, err)) throw std::runtime_error(err);
    const auto predicted = rich.run(p.stat);
    require(loaded.keys == s2p::neoProbClassifierKeys() && loaded.run(p.stat) == predicted &&
            predicted[2 * 30 + 1] < .3 && predicted[2 * 190 + 1] > .7, "The 11-feature classifier fits and round-trips its predictions");
    s2p::computeNeoProb(p, &loaded);
    for (size_t i = 0; i < p.stat.size(); ++i)
        require(p.stat[i].neoProb == predicted[2 * i + 1], "NeoProb uses the fitted probability when a model is present");
    require(p.iscell == labels, "Model inference leaves legacy labels and Prob intact");
    require(!loaded.load(file, err, false), "The suite2p-compatible Run loader rejects the extended model");
    std::puts("  PASS  feature masks and preprocessing, NeoScore and rich classifier");
}

void testAdvancedMeasures() {
    s2p::PlaneData p;p.W=64;p.H=32;
    p.ops={{"um_per_px",{2.,1.}},{"diameter",{16.,16.}}};p.meanImg.assign(64*32,1);
    p.stat.resize(3);
    for(int i=0;i<2;++i)for(int y=-8;y<=8;++y)for(int x=-8;x<=8;++x)if(x*x+y*y<=64) {
        p.stat[i].xpix.push_back(16+32*i+x);p.stat[i].ypix.push_back(16+y);p.stat[i].lam.push_back(1.f);
        const double r=std::sqrt(double(x*x+y*y));
        p.meanImg[size_t(16+y)*64+16+32*i+x]=r>=3.6&&(i==0||x>0&&std::abs(y)<=x/2)?11.f:1.f;
    }
    for(int y=0;y<p.H;++y)for(int x=0;x<p.W;++x)
        if((x<8||x>24||y<8||y>24)&&(x<40||x>56||y<8||y>24))p.meanImg[size_t(y)*p.W+x]=float((x+y)%3);
    p.maxProj=p.meanImg;
    s2p::roiMeasures(p,nullptr,true);
    require(p.stat[0].coreShell>.8 && p.stat[0].angularSupport==1 && p.stat[1].angularSupport<.5,
            "A donut has high CoreShell and full angular support; a one-sided arc has low support");
    require(std::abs(p.stat[0].meanRingZ-(p.stat[0].meanIntensity-1)/1.4826)<1e-4,
            "MeanRingZ uses 1.4826 MAD noise units");
    require(p.stat[0].lamEffFrac==1 && std::abs(p.stat[0].diamRatio-2*std::sqrt(p.stat[0].xpix.size()/3.14159265358979323846)/16)<1e-12,
            "Uniform lam has full effective area and pixel equal-area diameter matches the configured diameter");
    require(std::isfinite(p.stat[0].imgCorrMean)&&p.stat[0].imgCorrMean==p.stat[0].imgCorrAct,
            "Separate mean/activity correlations agree for identical source images");
    p.meanImgE.assign(p.meanImg.size(),0);p.maxProj.assign(p.meanImg.size(),0);
    for(size_t k=0;k<p.stat[0].xpix.size();++k) {
        const size_t j=size_t(p.stat[0].ypix[k])*p.W+p.stat[0].xpix[k];
        p.meanImgE[j]=p.stat[0].lam[k];p.maxProj[j]=-p.stat[0].lam[k];
    }
    s2p::roiMeasures(p,nullptr,true);
    require(std::abs(p.stat[0].imgCorrMean-1)<1e-12&&std::abs(p.stat[0].imgCorrAct+1)<1e-12,
            "Mean and activity evidence select distinct images and give the expected signed Pearson correlation");
    std::fill(p.stat[0].lam.begin(),p.stat[0].lam.end(),0);p.stat[0].lam[0]=1;
    p.ops.erase("um_per_px");s2p::roiMeasures(p,nullptr,true);
    require(std::abs(p.stat[0].lamEffFrac-1./p.stat[0].xpix.size())<1e-12 && std::isfinite(p.stat[0].diamRatio),
            "Concentrated lam has small effective area; DiamRatio does not need physical pixel sizes");
    auto edge=p;edge.stat.resize(1);edge.stat[0].xpix={0,0,1,1};edge.stat[0].ypix={10,11,10,11};edge.stat[0].lam={1,1,1,1};
    s2p::roiMeasures(edge,nullptr,true);
    require(std::isnan(edge.stat[0].coreShell)&&std::isnan(edge.stat[0].angularSupport),"A circle crossing the image edge is unavailable");
    auto flat=p;flat.meanImg.assign(flat.meanImg.size(),1);s2p::roiMeasures(flat,nullptr,true);
    require(std::isnan(flat.stat[0].meanRingZ)&&std::isnan(flat.stat[0].coreShell),"Zero ring MAD and zero shell denominator remain NaN");
    // Ring median=1 and MAD=1: the positive shell contrast passes epsilon but is below background noise.
    auto weakShell=p;
    for(int y=-8;y<=8;++y)for(int x=-8;x<=8;++x)if(x*x+y*y<=64)
        weakShell.meanImg[size_t(16+y)*64+16+x]=x*x+y*y<=4?21.f:1.25f;
    s2p::roiMeasures(weakShell,nullptr,true);
    require(std::isnan(weakShell.stat[0].coreShell),
            "A bright core with shell contrast below 1.4826 ring MAD has unavailable CoreShell");
    auto strongShell=weakShell;
    for(int y=-8;y<=8;++y)for(int x=-8;x<=8;++x)if(x*x+y*y>4&&x*x+y*y<=64)
        strongShell.meanImg[size_t(16+y)*64+16+x]=3.f;
    s2p::roiMeasures(strongShell,nullptr,true);
    // Core includes 21 samples: 13 at 21 and 8 at 3. Shell=3, background=1.
    require(std::abs(strongShell.stat[0].coreShell-(3.-(13.*21+8.*3)/21)/2)<1e-12,
            "A shell above background noise keeps the original signed core/shell formula");
    // One high pixel per sector must not turn random sparse peaks into complete angular support.
    auto sparse=flat;bool sectorSeen[8]={};
    for(int y=-8;y<=8;++y)for(int x=-8;x<=8;++x)if(x*x+y*y>=16&&x*x+y*y<=60) {
        int k=int(std::floor((std::atan2(double(y),double(x))+3.14159265358979323846)*4/3.14159265358979323846))%8;
        if(!sectorSeen[k])sparse.meanImg[size_t(16+y)*64+16+x]=11,sectorSeen[k]=true;
    }
    s2p::roiMeasures(sparse,nullptr,true);
    require(sparse.stat[0].angularSupport==0,"One bright sample per sector is less than 30 percent support");
    auto crowded=p;
    for(int y=5;y<=27;++y)for(int x=5;x<=27;++x)if((x<8||x>24||y<8||y>24)&&!(x==5&&y==5)) {
        crowded.stat[2].xpix.push_back(x);crowded.stat[2].ypix.push_back(y);crowded.stat[2].lam.push_back(1);
        crowded.meanImg[size_t(y)*64+x]=1000;
    }
    s2p::roiMeasures(crowded,nullptr,true);
    require(std::isnan(crowded.stat[0].meanRingZ),"Excluding neighbors leaves fewer than eight ring pixels, so MeanRingZ is unavailable");
    p.meanImgMissing=true;p.meanImgE.clear();p.maxProj.clear();p.vcorr.clear();s2p::roiMeasures(p,nullptr,true);
    require(std::isnan(p.stat[0].meanRingZ)&&std::isnan(p.stat[0].coreShell)&&std::isnan(p.stat[0].angularSupport)&&
            std::isnan(p.stat[0].imgCorrMean)&&std::isnan(p.stat[0].imgCorrAct),"Missing images leave image evidence unavailable");

    s2p::PlaneData t;t.T=512;t.fs=20;t.ops={{"tau",.5},{"extract",{{"neucoeff",.7}}}};t.stat.resize(5);
    t.F.resize(5*t.T);t.Fneu.resize(5*t.T);t.iscell.assign(10,1);
    for(int j=0;j<t.T;++j) {
        const double neu=10+2*std::sin(.31*j),noise=.04*std::sin(1.731*j)+.03*std::cos(2.413*j);
        const double signal=(j>=100?8*std::exp(-(j-100)/10.):0)+noise;
        t.F[j]=float(signal+.7*neu);t.Fneu[j]=float(neu);
        t.F[2*t.T+j]=float((j==100?8:0)+noise+.7*neu);t.Fneu[2*t.T+j]=float(neu);
        t.F[3*t.T+j]=float(.6*neu+noise);t.Fneu[3*t.T+j]=float(neu);
        t.F[4*t.T+j]=float(signal+(j>=300?6*std::exp(-(j-300)/10.):0)+.7*neu);t.Fneu[4*t.T+j]=float(neu);
    }
    for(int j=0;j<t.T;++j)t.F[t.T+j]=t.F[t.T-1-j],t.Fneu[t.T+j]=t.Fneu[t.T-1-j];
    s2p::roiMeasures(t,nullptr,true);
    require(t.stat[0].timeAsym>0 && t.stat[1].timeAsym<0 && std::abs(t.stat[0].timeAsym+t.stat[1].timeAsym)<1e-8,
            "Exponential transient rises have positive TimeAsym; reversing time flips its sign");
    require(t.stat[0].tauMatchZ>t.stat[2].tauMatchZ && t.stat[0].tauMatchZ>20,
            "The tau matched filter favors a matching exponential over an equal-height isolated spike");
    require(t.stat[2].secondPeakZ<5 && t.stat[4].secondPeakZ>20,
            "A single spike has no high second independent event; two separated transients do");
    require(std::abs(t.stat[3].neuSlope-.6)<.01 && std::isfinite(t.stat[3].neuRegPeakZ),
            "Neuropil regression recovers the mixing coefficient and residual peak noise");
    const auto before=t.stat[0].neoProb;t.stat[0].meanRingZ=1e20;t.stat[0].neuSlope=2;s2p::computeNeoProb(t);
    require(t.stat[0].neoProb==before,"Advanced evidence does not enter NeoProb");
    const double asym=t.stat[0].timeAsym;
    t.fs=0;s2p::roiMeasures(t,nullptr,true);
    require(t.stat[0].timeAsym==asym&&std::isnan(t.stat[0].tauMatchZ)&&std::isnan(t.stat[0].secondPeakZ),
            "TimeAsym survives missing fs while tau-based features become unavailable");
    for(int c=cur::MeanRingZ;c<cur::Scale;++c) {
        require(!cur::columnVisible(c,false)&&cur::columnVisible(c,true)&&cur::columnByName(cur::columnName(c))==c&&
                *cur::columnTip(c,false)&&*cur::columnTip(c,true),"Each new advanced column has stable lookup, visibility and bilingual definitions");
        require(!(cur::coreFeatures()&cur::featureBit(cur::Column(c))),"No advanced feature enters the default mask");
    }
    const auto legacy=cur::groupFeatures(cur::FeatureGroup::Function)|cur::groupFeatures(cur::FeatureGroup::Structure);
    for(int c=cur::MeanImg;c<cur::ColumnCount;++c)require(!(legacy&cur::featureBit(cur::Column(c))),"Group buttons exclude all 13 optional features");
    require(legacy==((cur::FeatureMask(1)<<cur::MeanImg)-1 & (cur::groupFeatures(cur::FeatureGroup::Function,true)|cur::groupFeatures(cur::FeatureGroup::Structure,true))),"Group buttons retain every original feature");
    for(int c=cur::MeanImg;c<cur::ColumnCount;++c)require(std::string(cur::columnTip(c,true)).find("\xE2\x88\x9A")==std::string::npos,"Japanese tips avoid unsupported square root glyph");
    auto pending=t;for(auto& st:pending.stat)st.measured=st.advancedMeasured=st.advancedImageMeasured=false;
    auto base=s2p::calculateRoiMeasures(pending,false);
    require(base.baseComputed==5&&base.advancedComputed==0&&!pending.stat[0].measured&&!base.stat[0].advancedMeasured,"Normal view calculates base measures only and never mutates the input");
    pending.stat=std::move(base.stat);
    auto advanced=s2p::calculateRoiMeasures(pending,true);
    require(advanced.baseComputed==0&&advanced.advancedComputed==5,"Advanced measures are calculated on demand");
    pending.stat=std::move(advanced.stat);const double kept=pending.stat[0].timeAsym;
    auto cached=s2p::calculateRoiMeasures(pending,true);
    require(cached.baseComputed==0&&cached.advancedComputed==0&&cached.imageComputed==0,"Repeated requests reuse cached measures");
    pending.stat.emplace_back();pending.F.resize(6*pending.T);pending.Fneu.resize(6*pending.T);
    for(auto& st:pending.stat)st.advancedImageMeasured=false;
    auto added=s2p::calculateRoiMeasures(pending,true);
    require(added.baseComputed==1&&added.advancedComputed==1&&added.imageComputed==6&&added.stat[0].timeAsym==kept,"Adding one ROI calculates only its trace features and refreshes spatial context");
    std::atomic<bool> cancelled{true};auto stopped=s2p::calculateRoiMeasures(pending,true,nullptr,&cancelled);
    require(!stopped.stat.back().measured&&!pending.stat.back().measured,"Cancellation neither calculates pending ROIs nor changes the source");
    const auto basic = cur::tableColumns(false, true), extra = cur::tableColumns(true, true);
    require(basic == cur::tableColumns(false, false) && basic.back() == cur::MeanImg &&
            basic[2] == cur::Scale && cur::tableColumns(true, false)[2] == cur::Scale &&
            cur::tableColumns(true, false).back() == cur::DiamRatio, "Scale is visible in basic and advanced tables");
    require(extra.size() == cur::ColumnCount && extra[0] == cur::Id && extra[1] == cur::Cell &&
            extra[2] == cur::Scale && extra[3] == cur::SomaScore && extra[4] == cur::SomaReview && extra[5] == cur::SomaMotionR2 &&
            !(cur::advancedFeatures() & cur::featureBit(cur::SomaScore)), "Show model outputs early and never feed scores back into training");
    for (int col : extra)
        require(cur::columnFromTableId(cur::columnTableId(col)) == col && std::count(extra.begin(), extra.end(), col) == 1,
                "Unique, stable column identifiers");
    const auto high=cur::featureBit(cur::DiamRatio),old=cur::FeatureMask(0xffffffu);
    require(sizeof(cur::FeatureMask)==8 && high>(cur::FeatureMask(1)<<32) && !(old&high) &&
            cur::columnFromTableId(cur::columnTableId(cur::DiamRatio))==cur::DiamRatio,
            "64-bit masks retain old bits and high feature/table IDs without truncation");
    std::puts("  PASS  advanced image/temporal evidence, missing calibration, classifier and 64-bit compatibility");
}

void benchmarkAdvancedMeasures(int frames) {
    s2p::PlaneData p;p.W=1000;p.H=500;p.T=frames;p.fs=20;p.ops={{"tau",.5}};
    p.meanImg.assign(size_t(p.W)*p.H,10);p.stat.resize(20000);p.iscell.assign(40000,1);
    p.F.resize(size_t(p.T)*p.stat.size());p.Fneu.resize(p.F.size());
    std::vector<float> f(p.T),neu(p.T);
    for(int j=0;j<p.T;++j) {neu[j]=float(5+std::sin(j*.4));f[j]=float(.7*neu[j]+std::sin(j*1.3)*.1+(j%500>=32?5*std::exp(-(j%500-32)/10.):0));}
    for(int i=0;i<20000;++i) {
        const int x=3+(i%200)*5,y=3+(i/200)*5;
        for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx) {
            p.stat[i].xpix.push_back(x+dx);p.stat[i].ypix.push_back(y+dy);p.stat[i].lam.push_back(1.f/9);
            p.meanImg[size_t(y+dy)*p.W+x+dx]=20+float(i%7);
        }
        std::copy(f.begin(),f.end(),p.F.begin()+size_t(i)*p.T);
        std::copy(neu.begin(),neu.end(),p.Fneu.begin()+size_t(i)*p.T);
    }
    auto measure=[&](const char* name,bool advanced) {
        const auto start=std::chrono::steady_clock::now();std::atomic<bool> done{false};s2p::RoiMeasureResult result;
        std::thread worker([&]{result=s2p::calculateRoiMeasures(p,advanced);done=true;});
        int ticks=0;double gap=0;auto last=start;
        while(!done) {++ticks;std::this_thread::sleep_for(std::chrono::milliseconds(1));auto now=std::chrono::steady_clock::now();gap=std::max(gap,std::chrono::duration<double>(now-last).count());last=now;}
        worker.join();const double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        std::printf("%s: %.3f s, base %d advanced %d image %d, main-thread ticks %d max-gap %.3f s\n",name,seconds,result.baseComputed,result.advancedComputed,result.imageComputed,ticks,gap);std::fflush(stdout);
        p.stat=std::move(result.stat);
    };
    std::printf("20000 ROIs, %d frames, 1000x500, F+Fneu %.3f GB; repeated synthetic traces, 9 pixels/ROI\n",p.T,8.*p.T*p.stat.size()/1e9);std::fflush(stdout);
    measure("base",false);measure("advanced",true);measure("cached",true);
    p.stat.back().measured=false;for(auto& st:p.stat)st.advancedImageMeasured=false;
    measure("one new ROI plus image refresh",true);
    for(auto& st:p.stat)st.advancedMeasured=false;
    std::atomic<bool> cancel{false};
    std::thread worker([&]{s2p::calculateRoiMeasures(p,true,nullptr,&cancel);});
    std::this_thread::sleep_for(std::chrono::milliseconds(10));const auto start=std::chrono::steady_clock::now();cancel=true;worker.join();
    std::printf("cancel join %.3f s\n",std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());

}


void testLegacyClassifier(const fs::path& dir) {
    for (const bool snr : {false, true}) {
        std::vector<std::string> keys{"skew", "compact", "npix_norm"};
        if (snr) keys.push_back("snr");
        std::vector<double> coef(keys.size(), 0);
        coef[0] = 1;
        const fs::path file = dir / "legacy.json";
        writeJson(file, {{"keys", keys}, {"coef", coef}, {"intercept", 0},
                        {"grid", std::vector<std::vector<double>>(keys.size(), {0, 1, 2})},
                        {"p", std::vector<std::vector<double>>(keys.size(), {.25, .75})}});
        neo2p::Classifier legacy;
        std::string err;
        if (!legacy.load(file.u8string(), err, false)) throw std::runtime_error(err);
        std::vector<s2p::RoiStat> stat(3);
        stat[0].skew = -1, stat[1].skew = 1, stat[2].skew = std::numeric_limits<float>::quiet_NaN();
        const double low = (.25 + 1e-6) / (1 + 2e-6), high = (.75 + 1e-6) / (1 + 2e-6);
        const auto labels = legacy.run(stat);
        require(labels[0] == 1 && std::abs(labels[1] - high) < 1e-12 && labels[2] == 0 && std::abs(labels[3] - low) < 1e-12 &&
                labels[4] == 1 && std::abs(labels[5] - high) < 1e-12, "Legacy NumPy bin edges and NaN wrapping");
    }
    std::puts("  PASS  legacy three- and four-feature classifiers");
}

void testMissingClassifierFeature() {
    neo2p::Classifier model;
    model.keys = {"max_proj_ring"};
    model.grid = {{1, 2, 3}};
    model.p = {{.01, .99}};
    model.coef = {5};
    model.intercept = .4;
    std::vector<s2p::RoiStat> stat(220);
    require(std::abs(model.run(stat)[1] - 1.0 / (1.0 + std::exp(-.4))) < 1e-14,
            "A missing extended feature adds exactly zero log-odds");
    std::vector<double> labels(stat.size() * 2);
    for (size_t i = 0; i < stat.size(); ++i) {
        if (i > 0) stat[i].maxProjRing = 2.0 + i;
        labels[2 * i] = i >= 110 ? 1.0 : 0.0;
    }
    neo2p::Classifier fromMissing, fromMedian;
    std::string err;
    if (!fromMissing.fit(stat, labels, model.keys, err)) throw std::runtime_error(err);
    stat[0].maxProjRing = 112.0;  // median of 3 through 221
    if (!fromMedian.fit(stat, labels, model.keys, err)) throw std::runtime_error(err);
    require(fromMissing.grid == fromMedian.grid && fromMissing.coef == fromMedian.coef && fromMissing.intercept == fromMedian.intercept,
            "Extended training imputes the finite median");
    std::puts("  PASS  extended classifier median training and neutral prediction");
}

#ifdef NEO2P_TEST_UMAP
void smoke(const fs::path& dir) {
    s2p::PlaneData p;
    std::string err;
    if (!s2p::loadPlane(dir, p, err)) throw std::runtime_error(err);
    const auto labels = p.iscell;
    s2p::roiMeasures(p);
    size_t count[5] = {};
    for (const auto& s : p.stat) {
        count[0] += std::isfinite(s.spksMaxZ);
        count[1] += std::isfinite(s.maxFExcessZ);
        count[2] += std::isfinite(s.vcorrRing);
        count[3] += std::isfinite(s.maxProjRing);
        count[4] += s.neoProb >= 0 && s.neoProb <= 1;
    }
    for (size_t i = 0; i < labels.size(); ++i)
        require(labels[i] == p.iscell[i] || (std::isnan(labels[i]) && std::isnan(p.iscell[i])), "Smoke must preserve the loaded labels");
    const auto scores = cur::scatterFeatures(p.stat, cur::coreFeatures());
    const int n = int(p.stat.size()), d = int(scores.size());
    std::printf("  %d ROIs / %d frames, finite SpksZ=%zu MaxFExZ=%zu VcorrRing=%zu MaxPRing=%zu NeoProb=%zu, %d features\n",
                n, p.T, count[0], count[1], count[2], count[3], count[4], d);
    require(n >= 30 && d >= 2 && count[4] == size_t(n) && unitColumns(scores), "The real plane must produce normalized features and finite NeoProb");
    require(count[0] > 0 && count[1] > 0 && count[2] > 0, "The real plane must produce spike, fluorescence, and Vcorr measurements");
    std::vector<double> x, y, xy, matrix(size_t(n) * d);
    double variance[2] = {};
    const auto finite = [](const std::vector<double>& v) {
        return std::all_of(v.begin(), v.end(), [](double a) { return std::isfinite(a); });
    };
    require(cur::scatterPca(scores, x, y, variance) && x.size() == size_t(n) && y.size() == size_t(n) && finite(x) && finite(y),
            "PCA must yield one finite point per ROI");
    for (int j = 0; j < d; ++j)
        for (int i = 0; i < n; ++i) matrix[size_t(i) * d + j] = scores[size_t(j)][size_t(i)];
    double seconds[2] = {};
    if (!neo2p::umap::embed2d(matrix, n, d, 0, 30, .03, xy, err, nullptr, seconds)) throw std::runtime_error(err);
    require(xy.size() == size_t(n) * 2 && finite(xy), "UMAP must yield one finite point per ROI");
    std::printf("  PASS  PCA (%.1f%%, %.1f%%) and UMAP (%.2f s) for %s\n", variance[0], variance[1], seconds[0] + seconds[1], dir.u8string().c_str());
}
#endif

std::string readFileBytes(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    require(bool(in), "Cannot open file for reading: " + p.u8string());
    return std::string(std::istreambuf_iterator<char>(in), {});
}

uint64_t fnv1a64(const std::string& bytes) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : bytes) h = (h ^ c) * 1099511628211ULL;
    return h;
}

size_t countPartFiles(const fs::path& dir) {
    std::vector<fs::path> names;std::string err;
    require(neo2p::runChildren(dir,names,err,false,true),err);
    size_t n = 0;
    for (const auto& name : names)
        if (name.u8string().find(".part.") != std::string::npos) ++n;
    return n;
}

void testAtomicIscellSave(const fs::path& baseDir,size_t length=0) {
    auto root=baseDir/fs::u8path("atomic-iscell-"+std::to_string(length));
    while(neo2p::logicalPath(neo2p::absolutePath(root)).wstring().size()<length){
        const auto n=neo2p::logicalPath(neo2p::absolutePath(root)).wstring().size();
        root/=std::string(std::min<size_t>(24,length-n-1),'a');
    }
    root=neo2p::ioPath(root,64);
    fs::create_directories(root);
    const std::vector<double> origIscell = {1.0, 0.85, 1.0, 0.72};
    const std::vector<double> origBackup = {0.0, 0.11, 1.0, 0.99};

    for (bool hasBackup : {true, false}) {
        const fs::path dir = root / (hasBackup ? "with-backup" : "without-backup");
        fs::create_directories(dir);
        writeJson(dir / "ops.json", {{"Ly", 8}, {"Lx", 8}, {"nframes", 4}, {"fs", 10.0}, {"um_per_px", {1.0, 1.0}}});
        std::vector<s2p::RoiStat> stat(2);
        stat[0].xpix = {1}, stat[0].ypix = {1}, stat[0].lam = {1.f};
        stat[1].xpix = {5}, stat[1].ypix = {5}, stat[1].lam = {1.f};
        std::string err;
        require(neo2p::writeStatJson(dir / "stat.json", stat, err), err);
        const std::vector<float> zero(8, 0.f);
        require(neo2p::writeNpy(dir / "F.npy", "<f4", {2, 4}, zero) &&
                neo2p::writeNpy(dir / "Fneu.npy", "<f4", {2, 4}, zero) &&
                neo2p::writeNpy(dir / "spks.npy", "<f4", {2, 4}, zero) &&
                neo2p::writeNpy(dir / "iscell.npy", "<f8", {2, 2}, origIscell),
                "Cannot seed plane fixture for atomic iscell save test");
        if (hasBackup) require(neo2p::writeNpy(dir / "iscell_classifier.npy", "<f8", {2, 2}, origBackup), "Seed backup");

        const fs::path iscellPath = dir / "iscell.npy", backupPath = dir / "iscell_classifier.npy";
        const std::string origBytes = readFileBytes(iscellPath);
        const uint64_t origHash = fnv1a64(origBytes);
        const std::string origBackupBytes = hasBackup ? readFileBytes(backupPath) : std::string();
        const uint64_t origBackupHash = hasBackup ? fnv1a64(origBackupBytes) : 0ULL;

        s2p::PlaneData p;
        require(s2p::loadPlane(dir, p, err), err);
        // Also exercise an unexpanded path at the save API boundary.
        p.dir=neo2p::logicalPath(p.dir);

        auto verifyUntouched = [&]() {
            const std::string curBytes = readFileBytes(iscellPath);
            require(curBytes == origBytes && fnv1a64(curBytes) == origHash, "Failed save modified existing iscell.npy");
            if (hasBackup) {
                const std::string bBytes = readFileBytes(backupPath);
                require(bBytes == origBackupBytes && fnv1a64(bBytes) == origBackupHash,
                        "Failed save modified existing iscell_classifier.npy");
            } else {
                require(!neo2p::runPathExists(backupPath), "Failed save left unexpected iscell_classifier.npy");
            }
            require(countPartFiles(dir) == 0, "Failed save left temporary .part files");
        };

        for (int kind = 0; kind < 3; ++kind) {
            s2p::SaveIscellTestHooks hook;
            if (kind == 0) hook.failWrite = true;
            else if (kind == 1) hook.failClose = true;
            else hook.failReplace = true;

            require(!s2p::setCellLabel(p, 0, false, err, &hook) && p.iscell == origIscell,
                    "setCellLabel must fail and roll back in-memory labels");
            verifyUntouched();

            int changed = 99;
            require(!s2p::setCellLabels(p, {0, 1}, false, changed, err, &hook) && changed == 0 && p.iscell == origIscell,
                    "setCellLabels must fail with changed=0 and restore in-memory labels");
            verifyUntouched();

            changed = 99;
            require(!s2p::applyMinSizeLabels(p, 5.0, 1.0, 1.0, changed, err, &hook) && changed == 0 && p.iscell == origIscell,
                    "applyMinSizeLabels must fail with changed=0 and restore in-memory labels");
            verifyUntouched();
        }

#ifdef _WIN32
        {
            struct LockGuard {
                HANDLE h = INVALID_HANDLE_VALUE;
                void release() {
                    if (h != INVALID_HANDLE_VALUE) CloseHandle(h), h = INVALID_HANDLE_VALUE;
                }
                ~LockGuard() { release(); }
            } lock{CreateFileW(iscellPath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr)};
            require(lock.h != INVALID_HANDLE_VALUE, "Cannot acquire shared read lock on iscell.npy");
            require(!s2p::saveIscell(p, err), "saveIscell must fail when destination iscell.npy is locked");
            int changed = 99;
            require(!s2p::setCellLabels(p, {0, 1}, false, changed, err) && changed == 0 && p.iscell == origIscell,
                    "setCellLabels must fail cleanly and roll back when iscell.npy is locked");
            lock.release();
            verifyUntouched();
        }
#endif

        int changed = 0;
        require(s2p::setCellLabels(p, {0}, false, changed, err) && changed == 1, "Normal setCellLabels save failed: " + err);
        s2p::PlaneData reloaded;
        require(s2p::loadPlane(dir, reloaded, err) && reloaded.iscell == std::vector<double>{0.0, 0.85, 1.0, 0.72},
                "Reloaded labels after setCellLabels do not match");
        if (hasBackup) {
            require(readFileBytes(backupPath) == origBackupBytes, "Pre-existing iscell_classifier.npy must remain unchanged");
        } else {
            require(neo2p::runPathExists(backupPath) && readFileBytes(backupPath) == origBytes,
                    "First label edit must keep original iscell.npy as iscell_classifier.npy");
        }
        reloaded.dir=neo2p::logicalPath(reloaded.dir);
        changed = 0;
        require(s2p::applyMinSizeLabels(reloaded, 5.0, 1.0, 1.0, changed, err) && changed == 1,
                "Normal applyMinSizeLabels save failed: " + err);
        s2p::PlaneData reloaded2;
        require(s2p::loadPlane(dir, reloaded2, err) && reloaded2.iscell == std::vector<double>{0.0, 0.85, 0.0, 0.72},
                "Reloaded labels after applyMinSizeLabels do not match");
        require(readFileBytes(backupPath) == (hasBackup ? origBackupBytes : origBytes),
                "Second label edit must keep iscell_classifier.npy untouched");
        require(countPartFiles(dir) == 0, "Normal save left temporary .part files");
    }
    std::printf("  PASS  atomic iscell.npy save, failure rollback, and classifier backup preservation (root target %zu chars)\n",length);
}

void testAtomicRoiEdit(const fs::path& baseDir,size_t length=0) {
    auto root=baseDir/("roi-edit-"+std::to_string(length));
    while(neo2p::logicalPath(neo2p::absolutePath(root)).wstring().size()<length)root/=std::string(24,'r');
    root=neo2p::ioPath(root,112);fs::create_directories(root);
    const auto snapshot=[](const fs::path& dir){
        std::map<std::string,std::string> bytes;
        const auto visit=[&](auto&& self,const fs::path& p,const fs::path& relative)->void{
            std::vector<fs::path> names;std::string err;
            require(neo2p::runChildren(p,names,err,false,true),err);
            for(const auto& name:names){
                const auto r=relative/name;neo2p::RunEntry k;
                require(neo2p::inspectRunEntry(p/name,k,err),err);
                if(k==neo2p::RunEntry::Directory){bytes[r.generic_u8string()]="<directory>";self(self,p/name,r);}
                else bytes[r.generic_u8string()]=readFileBytes(neo2p::ioPath(p/name));
            }
        };visit(visit,dir,{});return bytes;
    };
    const auto sameVector=[](const auto& a,const auto& b){return a.size()==b.size()&&(a.empty()||std::memcmp(a.data(),b.data(),a.size()*sizeof(a[0]))==0);};
    const auto sameStat=[](const auto& a,const auto& b){
        if(a.size()!=b.size())return false;
        for(size_t i=0;i<a.size();++i)if(a[i].xpix!=b[i].xpix||a[i].ypix!=b[i].ypix||a[i].lam!=b[i].lam||a[i].manual!=b[i].manual)return false;
        return true;
    };
    const auto same=[&](const s2p::PlaneData& a,const s2p::PlaneData& b){
        return a.ops==b.ops&&sameStat(a.stat,b.stat)&&sameVector(a.F,b.F)&&sameVector(a.Fneu,b.Fneu)&&sameVector(a.spks,b.spks)&&sameVector(a.iscell,b.iscell)&&
            sameStat(a.junk.stat,b.junk.stat)&&sameVector(a.junk.F,b.junk.F)&&sameVector(a.junk.Fneu,b.junk.Fneu)&&sameVector(a.junk.spks,b.junk.spks)&&
            sameVector(a.junk.iscell,b.junk.iscell)&&a.junk.removedAt==b.junk.removedAt;
    };
    { // many at once (one pass, not one erase each): the rest and the junk in ROI order, the selection renumbered
        const auto dir=root/"many";fs::create_directory(dir);
        std::string err;
        s2p::PlaneData seed;seed.dir=dir;seed.W=seed.H=16;seed.T=4;seed.fs=10;const int n=7;
        seed.ops={{"Ly",16},{"Lx",16},{"nframes",4},{"fs",10.0},{"rois",n},{"cells",n}};
        seed.stat.resize(n);
        for(int i=0;i<n;++i){auto& s=seed.stat[i];s.xpix={i*2};s.ypix={i};s.lam={1.f};s.npix=1;seed.iscell.push_back(1);seed.iscell.push_back(i/10.);
            for(int t=0;t<4;++t)seed.F.push_back(float(100*i+t)),seed.Fneu.push_back(float(i)),seed.spks.push_back(float(t));}
        require(s2p::saveAll(seed,err),err);
        for(const auto* f:{L"meanImg.npy",L"meanImgE.npy",L"Vcorr.npy",L"max_proj.npy"})
            require(neo2p::writeNpy(dir/f,"<f4",{16,16},std::vector<float>(256,1.f)),"seed image");
        require(neo2p::writeOpsNpy(dir,seed.ops,err),err);
        s2p::PlaneData p;require(s2p::loadPlane(dir,p,err),err);
        require(s2p::removeRois(p,{6,1,4,3,4},err),err);
        const auto rowsOf=[](const std::vector<float>& F,size_t T){std::vector<int> r;for(size_t i=0;i*T<F.size();++i)r.push_back(int(F[i*T]/100));return r;};
        const auto xs=[](const std::vector<s2p::RoiStat>& st){std::vector<int> r;for(auto& s:st)r.push_back(s.xpix.at(0)/2);return r;};
        const std::vector<int> kept{0,2,5},gone{1,3,4,6};
        bool ok=rowsOf(p.F,4)==kept&&xs(p.stat)==kept&&rowsOf(p.junk.F,4)==gone&&xs(p.junk.stat)==gone&&p.iscell.size()==6&&std::abs(p.iscell[3]-.2)<1e-9&&
            p.junk.iscell.size()==8&&std::abs(p.junk.iscell[7]-.6)<1e-9&&p.Fneu.size()==12&&p.Fneu[8]==5.f&&p.junk.removedAt.size()==4;
        require(ok,"removeRois: many at once, the rest and the junk in ROI order");
        require(s2p::restoreJunk(p,{3,0},err),err);
        ok=rowsOf(p.F,4)==std::vector<int>{0,2,5,1,6}&&rowsOf(p.junk.F,4)==std::vector<int>{3,4}&&xs(p.junk.stat)==std::vector<int>{3,4}&&
            p.junk.removedAt.size()==2&&p.junk.iscell.size()==4&&std::abs(p.junk.iscell[1]-.3)<1e-9;
        require(ok,"restoreJunk: several at once, the junk left in order");
        s2p::curation::Selection one,many;one.chosen=many.chosen={0,1,2,3,4,5,6,9};one.active=many.active=5;one.anchor=many.anchor=4;
        for(int i:{6,4,3,1})one.removed(i);
        many.removed(std::vector<int>{1,3,4,6});
        require(one.chosen==many.chosen&&one.active==many.active&&one.anchor==many.anchor&&
            many.chosen==std::set<int>{0,1,2,5}&&many.active==2&&many.anchor==-1,"Selection: removed all at once as one by one");
        std::puts("  PASS  many ROIs to the junk and back in one pass, the selection renumbered");
    }
    for(int operation=0;operation<5;++operation){ // remove, add, restore final, restore one of two, add two together
        const auto dir=root/("op-"+std::to_string(operation));fs::create_directory(dir);
        std::string err;
        s2p::PlaneData seed;seed.dir=dir;seed.W=seed.H=16;seed.T=8;seed.fs=10;
        seed.ops={{"Ly",16},{"Lx",16},{"nframes",8},{"fs",10.0},{"rois",3},{"cells",2}};
        seed.stat.resize(3);seed.iscell={1,.9,0,.1,1,.8};
        for(int i=0;i<3;++i){auto& s=seed.stat[i];s.xpix={2+i*4};s.ypix={3};s.lam={1.f};s.npix=1;}
        for(int i=0;i<24;++i){seed.F.push_back(float(i+10));seed.Fneu.push_back(float(i/8));seed.spks.push_back(float(i%4));}
        require(s2p::saveAll(seed,err),err);
        for(const auto* f:{L"meanImg.npy",L"meanImgE.npy",L"Vcorr.npy",L"max_proj.npy"})
            require(neo2p::writeNpy(dir/f,"<f4",{16,16},std::vector<float>(256,1.f)),"seed image");
        require(neo2p::writeOpsNpy(dir,seed.ops,err),err);
        s2p::PlaneData p;require(s2p::loadPlane(dir,p,err),err);
        s2p::roiMeasures(p,nullptr,true);
        if(operation==2||operation==3){require(s2p::removeRois(p,operation==2?std::vector<int>{0}:std::vector<int>{0,1},err),err);}
        p.dir=neo2p::logicalPath(p.dir); // exercise expansion at the API boundary
        const auto original=p;const auto disk=snapshot(dir);
        s2p::Source src;src.W=src.H=16;src.T=8;src.fs=10;
        src.frame=[](int t,const auto&,const auto& bufs){for(auto* v:bufs)std::fill_n(v,256,10.f+float(t));return true;};
        s2p::RoiStat manual;manual.xpix={8};manual.ypix={10};manual.lam={1};manual.npix=1;
        s2p::RoiStat beside=manual;beside.xpix={9};
        const std::atomic<bool> cancel{false};
        auto edit=[&](const s2p::RoiEditTestHooks* hooks){
            if(operation==0)return s2p::removeRois(p,{0},err,hooks);
            if(operation==1)return s2p::addRoi(p,manual,src,0,err,cancel,nullptr,hooks);
            if(operation==4)return s2p::addRois(p,{manual,beside},src,0,err,cancel,nullptr,hooks);
            return s2p::restoreJunk(p,{0},err,hooks);
        };
        const auto untouched=[&]{
            require(same(p,original),"Failed edit changed loaded ROI or Junk state");
            require(snapshot(dir)==disk,"Failed edit changed files or left a transaction fragment: "+err);
            s2p::PlaneData reload;require(s2p::loadPlane(dir,reload,err)&&same(reload,original),"Failed edit made saved plane unreadable");
        };
#ifdef _WIN32
        {
            // A reader allowing read and write, but not delete/rename, is the
            // sharing condition that broke the old iscell-only publication.
            struct Lock{HANDLE h;~Lock(){if(h!=INVALID_HANDLE_VALUE)CloseHandle(h);}} lock{
                CreateFileW(neo2p::ioPath(dir/"iscell.npy").c_str(),GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr)};
            require(lock.h!=INVALID_HANDLE_VALUE,"lock iscell.npy");
            require(!edit(nullptr)&&err.find("iscell.npy")!=std::string::npos,"ROI edit must reject locked iscell: "+err);
        }
        untouched();
#endif
        for(int fail:{0,3,6,7,operation==0?10:operation==3?14:7}){
            s2p::RoiEditTestHooks hook;hook.failPublishAfter=fail;
            require(!edit(&hook)&&err.find("Cannot publish ROI edit")!=std::string::npos,"Injected publication must fail: "+err);
            untouched();
        }
        require(edit(nullptr),err);
        const auto refreshed=s2p::calculateRoiMeasures(p,true);
        const int added=operation==1?1:operation==4?2:0;
        require(refreshed.baseComputed==added&&refreshed.advancedComputed==added&&
                refreshed.imageComputed==int(p.stat.size()),"Real add/remove/restore preserves cached traces and invalidates spatial context");
        s2p::PlaneData reload;require(s2p::loadPlane(dir,reload,err)&&same(reload,p),"Successful ROI edit not reloadable: "+err);
        const auto after=snapshot(dir);
        for(const auto& kv:after)require(kv.first.find(".roi-edit-")==std::string::npos,"Successful edit left staging folder");
        if(operation==0)require(reload.stat.size()==2&&reload.junk.stat.size()==1&&after.at("detected/iscell.npy")==disk.at("iscell.npy"),"remove counts / original detected backup");
        if(operation==1)require(reload.stat.size()==4&&reload.junk.stat.empty(),"manual add count");
        if(operation==4)require(reload.stat.size()==5&&reload.F.size()==40&&reload.junk.stat.empty(),"manual add count, two together");
        if(operation==2||operation==3)require(reload.stat.size()==original.stat.size()+1&&reload.junk.stat.size()+1==original.junk.stat.size(),"restore counts");
    }
    std::printf("  PASS  ROI edit transaction: remove/add/restore, shared-lock and partial-publication rollback, root target %zu chars\n",length);
}

void testAtomicRedeconvolve(const fs::path& baseDir,size_t length=0) {
    auto root=baseDir/("redeconvolve-"+std::to_string(length));
    while(neo2p::logicalPath(neo2p::absolutePath(root)).wstring().size()<length)root/=std::string(24,'r');
    root=neo2p::ioPath(root,112);fs::create_directories(root);
    const auto snapshot=[](const fs::path& dir){
        std::map<std::string,std::string> result;std::vector<fs::path> names;std::string err;
        require(neo2p::runChildren(dir,names,err,false,true),err);
        for(const auto& name:names)result[name.u8string()]=readFileBytes(neo2p::ioPath(dir/name));
        return result;
    };
    for(bool hasOps:{false,true}){
        const auto dir=root/(hasOps?"with-ops":"without-ops");fs::create_directory(dir);
        std::string err;
        s2p::PlaneData seed;seed.dir=dir;seed.W=seed.H=16;seed.T=12;seed.fs=10;
        seed.ops={{"Ly",16},{"Lx",16},{"nframes",12},{"fs",10.0},{"rois",2},{"cells",2},{"tau",1.0},
                  {"extract",{{"fs",10.0},{"tau",1.0},{"neucoeff",.7}}}};
        seed.stat.resize(2);seed.iscell={1,.9,1,.8};
        for(int i=0;i<2;++i){auto& s=seed.stat[i];s.xpix={2+i*4};s.ypix={3};s.lam={1};s.npix=1;}
        for(int i=0;i<24;++i){seed.F.push_back(float(10+(i%6==2?30:0)));seed.Fneu.push_back(1.f);seed.spks.push_back(float(i%4));}
        require(s2p::saveAll(seed,err),err);
        for(const auto* f:{L"meanImg.npy",L"meanImgE.npy",L"Vcorr.npy",L"max_proj.npy"})
            require(neo2p::writeNpy(dir/f,"<f4",{16,16},std::vector<float>(256,1.f)),"seed image");
        if(hasOps)require(neo2p::writeOpsNpy(dir,seed.ops,err),err);
        s2p::PlaneData p;require(s2p::loadPlane(dir,p,err),err);p.dir=neo2p::logicalPath(p.dir);
        const auto orig=p;const auto disk=snapshot(dir);
        auto untouched=[&]{
            require(p.ops==orig.ops&&p.spks==orig.spks&&p.F==orig.F&&p.Fneu==orig.Fneu&&p.iscell==orig.iscell,"Failed re-deconvolution changed loaded state");
            require(snapshot(dir)==disk,"Failed re-deconvolution changed saved plane or left staging entries");
        };
#ifdef _WIN32
        for(const auto* f:{"ops.json","ops.npy"}){
            if(!hasOps&&std::string(f)=="ops.npy")continue;
            struct Lock{HANDLE h;~Lock(){if(h!=INVALID_HANDLE_VALUE)CloseHandle(h);}} lock{
                CreateFileW(neo2p::ioPath(dir/f).c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr)};
            require(lock.h!=INVALID_HANDLE_VALUE,"lock ops file");
            require(!s2p::redeconvolve(p,2.5,err)&&err.find(f)!=std::string::npos,"Locked ops must fail: "+err);
            untouched();
        }
#endif
        for(int fail=0;fail<(hasOps?3:2);++fail){
            s2p::RoiEditTestHooks hook;hook.failPublishAfter=fail;
            require(!s2p::redeconvolve(p,2.5,err,&hook)&&err.find("Cannot publish ROI edit")!=std::string::npos,"Injected re-deconvolution failure: "+err);
            untouched();
        }
        require(s2p::redeconvolve(p,2.5,err),err);
        s2p::PlaneData reload;require(s2p::loadPlane(dir,reload,err),err);
        require(p.ops==reload.ops&&reload.ops.at("tau")==2.5&&reload.ops.at("extract").at("tau")==2.5&&p.spks==reload.spks&&p.spks!=orig.spks,"New spikes/tau must agree after reload");
        const auto after=snapshot(dir);
        require(after.size()==disk.size(),"Re-deconvolution changed plane entries");
        for(const auto& kv:disk)if(kv.first!="spks.npy"&&kv.first!="ops.json"&&kv.first!="ops.npy")require(after.at(kv.first)==kv.second,"Unrelated file changed: "+kv.first);
        if(hasOps){
            const auto checkFile=root/"expected-ops.npy";
            require(neo2p::writeOpsNpy(dir,reload.ops,err,checkFile),err);
            require(readFileBytes(checkFile)==after.at("ops.npy")&&after.at("ops.npy")!=disk.at("ops.npy"),"Suite2p ops.npy must contain the new tau");
        }
    }
    std::printf("  PASS  Re-deconvolution: ops.json/ops.npy locks, partial-publication rollback, reload (root target %zu chars)\n",length);
}

void testPostRuns(const fs::path& baseDir) {
    const auto root = baseDir / "post-runs";
    std::string err;
    const auto plane = [&](int k, const std::string& id, int cell, float signal) {
        const auto dir = root / ("plane" + std::to_string(k));
        fs::create_directories(dir);
        json ops = {{"Ly", 8}, {"Lx", 8}, {"fs", 4.0}, {"nframes", 8}, {"neucoeff", cell ? 0.25 : 0.5}};
        if (!id.empty()) ops["run_id"] = id;
        if (cell) ops.update({{"filelist", {"a.tif", "b.tif"}}, {"frames_per_file", {4, 4}}});
        writeJson(dir / "ops.json", ops);
        std::vector<s2p::RoiStat> stat(2);
        for (int i = 0; i < 2; ++i) stat[i].xpix = {i + 1}, stat[i].ypix = {1}, stat[i].lam = {1};
        const std::vector<double> labels = {double(!cell), .5, double(cell), .5};
        require(neo2p::writeStatJson(dir / "stat.json", stat, err) &&
                neo2p::writeNpy(dir / "F.npy", "<f4", {2, 8}, std::vector<float>(16, signal)) &&
                neo2p::writeNpy(dir / "Fneu.npy", "<f4", {2, 8}, std::vector<float>(16, 4)) &&
                neo2p::writeNpy(dir / "spks.npy", "<f4", {2, 8}, std::vector<float>(16, 0)) &&
                neo2p::writeNpy(dir / "iscell.npy", "<f8", {2, 2}, labels), "Cannot write Post-process fixture");
        return ops;
    };
    plane(2, "", 0, 20);
    auto runs = s2pview::postRuns(root, err);
    std::vector<s2pview::LoadedPlane> loaded;
    require(err.empty() && runs.size() == 1 && runs.front().id.empty() && runs.front().load(loaded, err) &&
            loaded.front().number == 2 && runs.front().postDirectory() == root / "post", "Legacy result without plane0: " + err);
    const auto trace = root / "plane2" / "F.npy";
    fs::last_write_time(trace, fs::last_write_time(trace) - std::chrono::seconds(10));
    require(!runs.front().canSave(err), "Replaced legacy signal was accepted for export");

    const auto ops = plane(2, "earlier", 1, 100);
    fs::path saved;
    require(neo2p::snapshotDetection(root, {{"planes", json::array({{{"plane", 2}, {"ops", ops}}})}}, saved, err), err);
    plane(2, "current", 0, 500);
    runs = s2pview::postRuns(root, err);
    require(err.empty() && runs.size() == 2 && !runs[0].history() && runs[1].results == saved &&
            s2pview::postOutput(saved) == root && runs[1].postDirectory() == root / "post" / saved.filename(), "History and current roots");
    std::optional<int> requested;
    require(s2pview::postResultPath(saved / "run.json", requested) == saved && !requested &&
            s2pview::postResultPath(saved / "plane2" / "ops.json", requested) == saved && requested == 2, "Explicit archive paths");
    s2pview::SessionAxis axis;
    for (int choice : {0, 1, 0}) {
        const auto& run = runs[choice];
        require(run.load(loaded, err) && loaded.size() == 1, err);
        const auto& d = loaded[0].d;
        s2p::post::Options o;
        o.fs = d.fs, o.signal = s2p::post::kCorrected, o.scale = s2p::post::kNoScale, o.neucoeff = d.ops.at("neucoeff");
        const auto table = s2p::post::buildTable({&d}, o, {});
        require(table.rows.size() == 1 && table.rows[0].roi == choice && table.values == std::vector<float>(8, choice ? 99.f : 498.f),
                "Wrong ROI, signal or neuropil coefficient after run change");
        require(s2pview::sessionAxisForOps(d.ops, d.fs, axis) == bool(choice) && axis.files.size() == size_t(choice * 2),
                "Joined-recording axis carried over from another run");
        fs::path dir;
        require(s2pview::reservePostExport(run.postDirectory(), "same-time", dir, err) &&
                s2pview::writePostTable(dir, table, loaded, d.fs, true, true, err), err);
        require(!neo2p::runPathExists(saved / "post") && readFileBytes(dir / "rows.csv").find("0,2,plane2," + std::to_string(choice)) != std::string::npos,
                "Export wrote inside a snapshot or used another plane");
    }
    fs::remove(saved / "plane2" / "F.npy");
    require(!runs[1].load(loaded, err) && !err.empty() && loaded[0].d.F.front() == 500, "Incomplete history replaced the active run");
    plane(2, "replacement", 1, 100);
    require(!runs[0].check(err), "A stale current result was accepted for export");
    plane(4, "other", 0, 20);
    const auto mixed = s2pview::postRuns(root, err);
    require(mixed.size() >= 2 && mixed[0].split && mixed[1].split && mixed[0].postDirectory() != mixed[1].postDirectory() &&
            mixed[1].load(loaded, err) && loaded.size() == 1 && loaded.front().number == 4, "Partial rerun mixed different run IDs");
    const auto spec = root / "settings.json", replay = root / "replay";
    writeJson(spec, {{"format", "neo2p post-process 2"}, {"results", root.u8string()}, {"run_id", "other"},
                     {"planes", json::array({{{"plane", 4}}})}, {"signal", "f"}, {"scale", "none"}});
    require(s2pview::postHeadless(root, spec, replay, true) == 0 &&
            readFileBytes(replay / "rows.csv").find("0,4,plane4,0") != std::string::npos &&
            json::parse(readFileBytes(replay / "settings.json")).at("rows") == 1, "Replayed a different set of planes");
    plane(4, "replaced", 1, 200);
    require(s2pview::postHeadless(root, spec, root / "stale", true) != 0 &&
            !neo2p::runPathExists(root / "stale" / "traces.npy"), "Replayed stale run metadata");
    std::printf("  PASS  Post-process run selection, traces, session axis, export, legacy, missing and replaced results\n");
}

void testPostExportDirectory(const fs::path& baseDir){
    const auto root=baseDir/"post-export";fs::create_directory(root);
    const std::string stamp="20261203_000000";std::string err;fs::path first,second,third;
    require(s2pview::createPostExportDirectory(root,stamp,first,err),err);
    s2p::post::Table t;t.T=2;t.rows.resize(1);t.values={1.f,2.f};
    std::vector<s2pview::LoadedPlane> planes(1);planes[0].d.name="plane0";
    require(s2pview::writePostTable(first,t,planes,10,true,true,err),err);
    writeJson(first/"settings.json",{{"first",true}});
    require(s2pview::createPostExportDirectory(root,stamp,second,err)&&second.filename()==stamp+"_1",err);
    const auto old=readFileBytes(first/"traces.npy"),oldCsv=readFileBytes(first/"traces.csv"),oldRows=readFileBytes(first/"rows.csv"),oldSettings=readFileBytes(first/"settings.json");
    t.values={3.f,4.f};require(s2pview::writePostTable(second,t,planes,10,true,true,err),err);
    require(old==readFileBytes(first/"traces.npy")&&oldCsv==readFileBytes(first/"traces.csv")&&oldRows==readFileBytes(first/"rows.csv")&&oldSettings==readFileBytes(first/"settings.json")&&old!=readFileBytes(second/"traces.npy"),"Second export overwrote first");
    writeJson(first.parent_path()/(stamp+"_2"),{{"existing",true}});
    require(s2pview::createPostExportDirectory(root,stamp,third,err)&&third.filename()==stamp+"_3",err);
    fs::path a,b;std::string ea,eb;bool oka=false,okb=false;
    std::thread x([&]{oka=s2pview::createPostExportDirectory(root,stamp,a,ea);});
    std::thread y([&]{okb=s2pview::createPostExportDirectory(root,stamp,b,eb);});x.join();y.join();
    require(oka&&okb&&a!=b&&a!=third&&b!=third,ea+eb);
    std::printf("  PASS  Post-process same-second and concurrent directory reservation preserves existing exports\n");
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 2 && std::string(argv[1]) == "--benchmark-advanced") { benchmarkAdvancedMeasures(argc>2?std::stoi(argv[2]):20000); return 0; }
        if (argc > 1) {
            require(argc >= 3 && std::string(argv[1]) == "--smoke", "usage: neo2p_roi_quality_test [--smoke PLANE ...]");
#ifdef NEO2P_TEST_UMAP
            for (int i = 2; i < argc; ++i) smoke(fs::u8path(argv[i]));
#else
            throw std::runtime_error("PCA/UMAP smoke requires a GUI build");
#endif
        } else {
            const TempFolder temp;
            testBinning();
            testReviewRanking();
            testScaleColumn();
            testPackedNaNMask();
            testMaskedExtraction(temp.path / "cells");
            testExactNeuropil();
            testRedeconvolution(temp.path / "cells");
            testPipelineSupport(temp.path);
            testMeasures(temp.path);
            testMeanIntensityAndView();
            testAdvancedMeasures();
            testScoring(temp.path);
            testLegacyClassifier(temp.path);
            testMissingClassifierFeature();
            testAtomicIscellSave(temp.path);
            testAtomicRoiEdit(temp.path);
            testAtomicRedeconvolve(temp.path);
            testPostExportDirectory(temp.path);
            testPostRuns(temp.path);
#ifdef _WIN32
            testAtomicIscellSave(temp.path,230);
            testAtomicIscellSave(temp.path,286);
            testAtomicRoiEdit(temp.path,286);
            testAtomicRedeconvolve(temp.path,286);
#endif
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "  FAIL  %s\n", e.what());
        return 1;
    }
    return 0;
}
