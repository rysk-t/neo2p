// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// movie's definitions (movie.h).
#include "movie.h"
#include "view_average.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "avi_writer.h"
#include "frame_batch.h"
#include "export_file.h"
#include "plain_tiff.h"
#include "text.h"

namespace neo2p::core::vproc {

namespace fs = std::filesystem;
using namespace detail;

namespace {

// Columns for n tiles of tw x th: near 16:9 with few empty cells.
int movieColumns(int n, int tw, int th) {
    int best = n;
    double bestScore = 1e300;
    for (int c = 1; c <= n; ++c) {
        const int rows = 1 + (n - 1) / c;
        const double score = std::fabs(std::log(double(c) * tw / (double(rows) * th) / (16.0 / 9.0))) + 0.5 * (int64_t(rows) * c - n);
        if (score < bestScore) best = c, bestScore = score;
    }
    return best;
}

}  // namespace

// ------------------------------------------------------------------ MovieOptions
bool writeMovie(const Recording& r, bool alongT, int fixed, const MovieOptions& o, const fs::path& path, const std::atomic<bool>& cancel,
                std::atomic<int>& progress, std::string& err) {
    const int N = alongT ? r.T : r.Z, P = int(o.planes.size()), C = std::min(r.adCh, kMaxChannels);
    if (!P || N < 1) return err = "Nothing to write", false;
    const bool raw = o.format == MovieOptions::kTiff16;
    // Each path's tiles (the delay line's image is another plane, not a channel): time-multiplex
    // (exportLanes), its direct image then its delayed one, each with its lane's channels (raw: the PMTs as the file's
    // channels); rendered, a tile per shown entry of the lane (merged: the lane's channels on).
    const std::vector<std::vector<int>> lanes = exportLanes(r, C);
    const int NL = int(lanes[0].size());  // channels per lane: the raw file's
    std::vector<int> cellLane;              // a path's tiles: each one's lane
    std::vector<std::vector<bool>> cellOn;  // rendered: each one's channels on
    for (size_t li = 0; li < lanes.size(); ++li) {
        const auto in = [&](int c) { return std::find(lanes[li].begin(), lanes[li].end(), c) != lanes[li].end(); };
        if (raw) {
            cellLane.push_back(int(li));
            continue;
        }
        for (int s : o.shown) {
            if (s >= 0 && !in(s)) continue;
            std::vector<bool> on(size_t(C), false);
            for (int c = 0; c < C; ++c) on[size_t(c)] = s >= 0 ? c == s : in(c) && (c >= int(o.views.size()) || o.views[size_t(c)].on);
            cellLane.push_back(int(li)), cellOn.push_back(std::move(on));
        }
    }
    if (cellLane.empty()) return err = "No channel shown", false;
    const int perPlane = int(cellLane.size());
    // The tiles: raw with the Interp chosen; rendered square, by x when Interp x, else by the rows on screen (outH).
    int sw = r.W, sh = r.H;
    double ux = 1, uy = 1;
    squareSize(raw || o.aspect == 1 ? o.aspect : 0, r.W, r.H, r.cfg.step[1], r.cfg.step[2], sw, sh, ux, uy);
    const bool byFrame = raw || o.aspect == 1;  // the frames resampled (else prepare() makes the rows)
    if (perPlane <= 0 || P > INT_MAX / perPlane) return err = "Movie grid too large", false;
    const int tw = sw, th = byFrame ? sh : std::max(1, o.outH), n = P * perPlane, g = o.gap ? kMovieGap : 0;
    const int cols = movieColumns(n, tw, th), rows = 1 + (n - 1) / cols;
    const int64_t width = int64_t(cols)*tw + int64_t(cols-1)*g, height = int64_t(rows)*th + int64_t(rows-1)*g;
    if (width <= 0 || height <= 0 || width >= INT_MAX || height >= INT_MAX) return err = "Invalid movie dimensions", false;
    int W = int(width), H = int(height);
    if (o.format == MovieOptions::kAvi) W += W & 1, H += H & 1;  // even, for the JPEG's colour sampling
    ExportFile output;
    if (!output.create(path, err)) return false;
    MjpegAviWriter avi;
    PlainTiffWriter tif;
    if (o.format == MovieOptions::kAvi) {
        if (!avi.open(output.path, W, H, o.fps, o.quality, err)) return false;
    } else {
        PlainTiffWriter::Layout l;
        l.width = W, l.height = H, l.channels = raw ? NL : 1, l.frames = N, l.rgb = !raw;
        if (raw) l.adZero = r.cfg.adZero;  // the AD values as recorded
        l.umPerPxX = byFrame ? ux : (r.cfg.step[1] > 0 ? r.cfg.step[1] : 1);
        l.umPerPxY = raw ? uy : l.umPerPxX;  // the rendered ones square
        if (!tif.open(output.path, l, err)) return false;
    }
    struct MovieSlot : batch::Slot {
        std::vector<Frame> corrected;
        std::vector<uint32_t> canvas, lines;
        std::vector<std::vector<uint16_t>> pages;
        std::vector<uint8_t> encoded;
        Tile tile;
        size_t jpegLimit = UINT32_MAX;
    };
    std::vector<std::deque<std::pair<int, Frame>>> recent(static_cast<size_t>(P));
    std::vector<AvgAcc> averages(o.average > 1 ? size_t(P) : 0);
    motion::ThreadPool pool(0);
    auto* stats = batch::testOptions();
    int advanced = 0;  // averaged planes advanced for the current ordered commit
    auto compose = [&](MovieSlot& slot, int k, std::string& error) {
        auto& canvas = slot.canvas;
        auto& lines = slot.lines;
        auto& tile = slot.tile;
        auto& pages = slot.pages;
        if (!raw) canvas.assign(size_t(W) * H, 0xFF000000u);
        if (raw) pages.resize(NL);
        for (auto& p : pages) p.assign(size_t(W) * H, 0);
        for (int i = 0; i < P; ++i) {
            batch::Timer render(stats ? &stats->render : nullptr);
            const int s = o.planes[size_t(i)];
            Frame averaged;
            auto& current = slot.corrected[i];
            Frame& m = o.average > 1 ? averaged : current;
            if (o.average > 1) {
                auto& history = recent[i];
                const Frame* last = current.channels ? &current : nullptr;
                if (!last && !history.empty() && history.back().first > k - o.average)
                    last = &history.back().second;
                if (!last) continue;
                m = *last;
                auto& average = averages[i];
                if (average.sum.empty()) {
                    AvgAcc initial;
                    initial.reset(m.pixels.size());
                    average = std::move(initial);
                }
                if (current.channels) average.accumulate(current, 1);
                advanced = i + 1;
                batch::allocation(stats, batch::Allocation::average, k);
                average.write(m);
            } else if (!current.channels) continue;
            if (byFrame && (m.width != tw || m.height != th)) m = resampleFrame(m, tw, th);
            batch::allocation(stats, batch::Allocation::render, k);
            for (int j = 0; j < perPlane; ++j) {
                const int cell = i * perPlane + j, x0 = (cell % cols) * (tw + g), y0 = (cell / cols) * (th + g);
                if (raw) {
                    const std::vector<int>& lane = lanes[size_t(cellLane[size_t(j)])];
                    for (int q = 0; q < NL; ++q) {
                        const int c = lane[size_t(q)];
                        if (c >= m.channels) continue;
                        const int16_t* q16 = m.channel(c);
                        for (int y = 0; y < th; ++y)
                            for (int x = 0; x < tw; ++x) pages[size_t(q)][size_t(y0 + y) * W + size_t(x0 + x)] = uint16_t(std::max<int16_t>(0, q16[size_t(y) * tw + x]));
                    }
                    continue;
                }
                std::vector<ChannelView> v = o.views;
                v.resize(size_t(std::max(m.channels, 1)));
                for (int c = 0; c < int(v.size()); ++c) {
                    v[size_t(c)].on = c < C && cellOn[size_t(j)][size_t(c)];
                    if (s < int(o.ranges.size()) && c < int(o.ranges[size_t(s)].size()))
                        v[size_t(c)].lo = o.ranges[size_t(s)][size_t(c)].first, v[size_t(c)].hi = o.ranges[size_t(s)][size_t(c)].second;
                    const int d = s < int(o.shift.size()) && c < int(o.shift[size_t(s)].size()) ? o.shift[size_t(s)][size_t(c)] : 0;
                    v[size_t(c)].lo += d, v[size_t(c)].hi += d;
                }
                renderTile(m, v, 1, tile);
                view::prepare(m, tile, th, o.vopt, lines);
                for (int y = 0; y < th; ++y)
                    std::memcpy(&canvas[size_t(y0 + y) * W + size_t(x0)], &lines[size_t(y) * tile.width], size_t(std::min(tile.width, tw)) * 4);
            }
        }
        if (o.format == MovieOptions::kAvi) {
            batch::allocation(stats, batch::Allocation::jpeg, k);
            batch::Timer encode(stats ? &stats->jpeg : nullptr);
            if (!MjpegAviWriter::encode(canvas.data(), W, H, o.quality, slot.encoded, error, slot.jpegLimit))
                error = "Frame " + std::to_string(k + 1) + ": " + error;
        } else if (!raw) {
            auto& rgb = slot.encoded;
            rgb.resize(canvas.size() * 3);
            for (size_t j = 0; j < canvas.size(); ++j)
                rgb[3*j] = uint8_t(canvas[j]), rgb[3*j+1] = uint8_t(canvas[j] >> 8), rgb[3*j+2] = uint8_t(canvas[j] >> 16);
        }
    };
    struct Result : MovieSlot { std::string error; };
    auto prepare = [&](Result& slot, int k, motion::ThreadPool& inner) {
        const int t = alongT ? k : fixed, z = alongT ? fixed : k;
        slot.corrected.resize(P);
        for (int i = 0; i < P; ++i) {
            const int s = o.planes[i];
            auto& f = slot.corrected[i];
            Frame h;
            {
                batch::Timer read(stats ? &stats->read : nullptr);
                if(o.scan){if(!o.scan->frame(r,t,z,s,f,o.motion.get(),o.align.get(),o.format!=MovieOptions::kTiff16?o.pixelMin.get():nullptr,true,&inner))f.channels=0;continue;}
                if (!planeFrame(r, t, z, s, nullptr, f, slot.reader.get())) { f.channels = 0; continue; }
            }
            batch::Timer processing(stats ? &stats->process : nullptr);
            if (o.pixelMin && !raw) subtractPixelMin(r, *o.pixelMin, s, f, true);
            if (o.motion && o.motion->apply(s, t, z, f, h, inner)) f = std::move(h);
            if (o.align && o.align->apply(s, f, h, inner)) f = std::move(h);
        }
        if (o.average <= 1) compose(slot, k, slot.error);
    };
    auto commit = [&](Result& slot, int k) {
        advanced = 0;
        auto undo = [&] {
            for (int i = 0; i < advanced; ++i)
                if (slot.corrected[i].channels) averages[i].accumulate(slot.corrected[i], -1);
            for (auto& q : recent) if (!q.empty() && q.back().first == k) q.pop_back();
        };
        try {
            if (o.average > 1) compose(slot, k, slot.error);
            if (!slot.error.empty()) { err = slot.error; undo(); return false; }
            // Allocate nodes before touching the file. Their frames become
            // committed history only after every channel has been written.
            if (o.average > 1)
                for (int i = 0; i < P; ++i)
                    if (slot.corrected[i].channels) recent[i].emplace_back(k, Frame{});
            batch::Timer write(stats ? &stats->write : nullptr);
            if (o.format == MovieOptions::kAvi) avi.addEncoded(slot.encoded, err);
            else if (raw) {
                for (int c = 0; c < NL && err.empty(); ++c) tif.writePage(tif.pageIndex(c, 0, k), slot.pages[c].data(), err);
            } else tif.writePage(uint64_t(k), slot.encoded.data(), err);
        } catch (const std::bad_alloc&) {
            undo();
            throw;
        }
        if (!err.empty()) return false;
        if (o.average > 1)
            for (int i = 0; i < P; ++i) {
                auto& q = recent[i];
                if (slot.corrected[i].channels) q.back().second = std::move(slot.corrected[i]);
                while (!q.empty() && q.front().first <= k + 1 - o.average) {
                    averages[i].accumulate(q.front().second, -1);
                    q.pop_front();
                }
            }
        progress = k + 1;
        return true;
    };
    const size_t frame = batch::frameBytes(r.W, r.H, C, r.gapMask.size());
    const size_t bytes = batch::correctionBytes(r, o.motion.get()) + batch::product(size_t(P) + (o.motion || o.align ? 1 : 0) + (o.average > 1 ? 1 : 0), frame)
        + ((byFrame && (tw != r.W || th != r.H)) ? batch::frameBytes(tw, th, C, 0) + batch::product(std::max(tw,th),32) : 0)
        + (raw ? 0 : batch::product(batch::product(tw, byFrame ? th : r.H), 8) + batch::product(tw, 32)
            + batch::product(batch::product(tw, th), 4))
        + batch::product(batch::product(W, H), raw ? 2 * NL : o.format == MovieOptions::kAvi ? 24 : 7);
    auto reserve = [&](Result& slot) {
        size_t extra = batch::reserve(slot.corrected, P);
        slot.corrected.resize(P);
        for (auto& f : slot.corrected) extra += batch::reserveFrame(f, r, C);
        const size_t pixels = size_t(W)*H;
        if (raw) {
            extra += batch::reserve(slot.pages, NL);
            slot.pages.resize(NL);
            for (auto& p : slot.pages) extra += batch::reserve(p, pixels);
        } else {
            extra += batch::reserve(slot.canvas, pixels);
            extra += batch::reserve(slot.lines, size_t(tw)*th);
            extra += batch::reserve(slot.tile.rgba, size_t(tw)*(byFrame ? th : r.H));
            if (o.format == MovieOptions::kAvi) slot.jpegLimit = pixels*8 + 4096;
            extra += batch::reserve(slot.encoded, o.format == MovieOptions::kAvi ? slot.jpegLimit : pixels*3);
        }
        return extra;
    };
    batch::run<Result>(r, N, bytes + 4096, pool, cancel, reserve, prepare, commit, true, true);
    std::string cerr;
    if (o.format == MovieOptions::kAvi) avi.close(cerr);
    else tif.close(1, cerr);
    if (err.empty() && (cancel || (stats && stats->stopped))) err = "Canceled";
    if (err.empty()) err = cerr;
    return err.empty() && output.publish(path, err);
}

}  // namespace neo2p::core::vproc
