// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The window's ROI traces (neo2p-view): each ROI's mean over its pixels frame by frame (and its neuropil ring), worked out on a
// thread (RoiTracer) as the window asks; the baseline helpers; the ROIs and traces kept in _cached\.
#pragma once

#include <atomic>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <nlohmann/json.hpp>
#include <condition_variable>
#include <set>

#include "recording_process.h"

namespace neo2p::core::vproc {

// The time filter of the ROIs' traces: each point the mean of itself and `half` points on
// either side (fewer at the ends), NaNs left out (NaN where all are).
void movingMean(std::vector<float>& v, int half);

// The baseline percentile filter: each point's F0, the pct-th percentile of the values within
// `half` points on either side (NaNs left out), taken every half / 25 points and interpolated between (as suite2p's
// "prctile" baseline, without its smoothing); NaN where none.
std::vector<float> runningPercentile(const std::vector<float>& v, int half, double pct);

// The ratio image's ROIs ("show the ratio of plane 2 to plane 1"): Roi::plane of a ROI put on
// the ratio tile. Its trace is the mean over its pixels of each pixel's ratio, (num - ratioZero) / (den - ratioZero),
// pixels whose den is not above ratioZero left out ("the ratio is the division pixel by pixel"; before,
// the ROI's mean of num over its mean of den). RoiTracer::Item::plane (num), plane2 (den).
constexpr int kRatioPlane = 1000;

// The ROIs' traces on a thread (a ROI put while they are computed no longer starts them all
// again): one pass round the frames (or steps) as roiTraces reads them, each ROI from the frame being read when it
// was added, round to the one before it. ROIs come (add; again with an id: the new one instead) and go (keep) while
// it runs; each one done is taken by take(). Stops when destroyed.
class RoiTracer {
public:
    using Item = RoiTraceItem;
    struct Done {
        int id = 0;
        std::string key;
        RoiTrace trace;
    };
    RoiTracer(const Recording& r, bool alongT, int fixed, std::shared_ptr<const MotionTable> m, std::shared_ptr<const AlignTable> al,
              std::shared_ptr<const ViewScan> scan = {})
        : r_(r), alongT_(alongT), fixed_(fixed), n_(alongT ? r.T : r.Z), m_(std::move(m)), al_(std::move(al)), scan_(std::move(scan)) {
        // (nothing thrown leaves the thread: that would end the program; the traces not done then stay not done)
        th_ = std::thread([this] {
            try {
                run();
            } catch (...) {
            }
        });
    }
    ~RoiTracer();
    int frames() const { return n_; }
    void add(Item it);
    // Drops the ROIs not among `want` (id, key); returns the ids dropped while they were still being computed (one
    // through already comes by take()).
    std::set<int> keep(const std::set<std::pair<int, std::string>>& want) {
        std::lock_guard<std::mutex> lk(mu_);
        std::set<int> dropped;
        for (auto& w : work_)
            if (!w->gone && !want.count({w->item.id, w->item.key})) w->gone = true, dropped.insert(w->item.id);
        return dropped;
    }
    bool has(int id, const std::string& key) const;
    // Its share done (0 .. 1), -1 when not being computed.
    double progress(int id) const;
    bool busy() const {
        std::lock_guard<std::mutex> lk(mu_);
        return std::any_of(work_.begin(), work_.end(), [](const auto& w) { return !w->gone; });
    }
    std::vector<Done> take();

private:
    struct Work {
        Item item;
        int left = 0;  // frames still to read
        RoiTrace tr;
        bool gone = false;
    };
    void run();
    const Recording& r_;
    const bool alongT_;
    const int fixed_, n_;
    const std::shared_ptr<const MotionTable> m_;
    const std::shared_ptr<const AlignTable> al_;
    const std::shared_ptr<const ViewScan> scan_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::vector<std::unique_ptr<Work>> work_;
    std::vector<Done> done_;
    int pos_ = 0;  // the frame read next
    bool stop_ = false;
    std::thread th_;
};

// The ROIs kept for a recording (_cached\<name>_rois.json): the size set, their ids, planes, lanes,
// channels, centres, sizes and colours. loadRoisFile adds those on its planes to `rois` and moves nextId past them; a
// ROI written before its own size was kept (2026-10-29) gets the size the file has.
bool saveRoisFile(const std::filesystem::path& f, const std::vector<Roi>& rois, float um);

bool loadRoisFile(const std::filesystem::path& f, int planes, std::vector<Roi>& rois, float& um, int& nextId);

// The GUI's current ROI measurement cache (not the ROI definitions).
// Both the old filename and old observation versions must miss.
std::filesystem::path roiTraceCacheFile(const Recording& r, const std::string& name);
nlohmann::json roiTraceCacheWant(const Recording& r, const std::string& ctx);

// ROI traces kept (_cached\<name>_traces_obs5.f32; each ROI by its pixels since 2026-10-29): `want` (what, stamp, ctx, version) in the
// head with each one's key, then each one's C channels of N values and, with a neuropil, its neuropil's C x N (float32;
// NaN where none). loadTraces gives them by key when the head matches.
bool saveTraces(const std::filesystem::path& f, const nlohmann::json& want, int C, int N, const std::vector<std::pair<std::string, const RoiTrace*>>& traces);

bool loadTraces(const std::filesystem::path& f, const nlohmann::json& want, int C, int N, std::map<std::string, RoiTrace>& out);

}  // namespace neo2p::core::vproc
