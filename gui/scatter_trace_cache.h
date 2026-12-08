// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <future>
#include <map>
#include <memory>
#include <set>
#include <utility>
#include <vector>

namespace scatter_trace {
struct DisplayedTrace {
    std::vector<float> y, comparison;  // comparison is c Fneu in Pair mode
};

// Both panels request the union of their visible ROIs. The current generation is the
// plane/data and processing settings; ROI IDs are keys inside that generation. One
// in-flight computation, no backlog of copied raw traces, and only demanded results kept.
// Only the GUI thread touches the cache; the job owns its input copies and cancel flag.
class DisplayCache {
public:
    ~DisplayCache() { if (job_) job_->cancel->store(true); }  // future joins before job_ is destroyed
    void beginFrame() {
        demand_.clear();
        if (!job_ || job_->result.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
        const int roi = job_->roi;
        const bool current = job_->generation == generation_ && !job_->cancel->load();
        try {
            auto r = job_->result.get();
            if (current) {
                if (r.y.empty()) failed_.insert(roi);
                else ready_[roi] = std::move(r);
            }
        } catch (...) {
            if (current) failed_.insert(roi);
        }
        job_.reset();
    }
    void endFrame() {
        for (auto i = ready_.begin(); i != ready_.end();)
            if (!demand_.count(i->first)) i = ready_.erase(i); else ++i;
        for (auto i = failed_.begin(); i != failed_.end();)
            if (!demand_.count(*i)) i = failed_.erase(i); else ++i;
        if (job_ && !demand_.count(job_->roi)) job_->cancel->store(true);
    }
    void invalidate() {
        ++generation_;
        ready_.clear();
        failed_.clear();
        if (job_) job_->cancel->store(true);
    }
    const DisplayedTrace* get(int roi) {
        demand_.insert(roi);
        const auto i = ready_.find(roi);
        return i == ready_.end() ? nullptr : &i->second;
    }
    bool failed(int roi) const { return failed_.count(roi) != 0; }
    bool idle() const { return !job_; }
    const DisplayedTrace* put(int roi, DisplayedTrace result) {
        if (result.y.empty()) { failed_.insert(roi); return nullptr; }
        return &(ready_[roi] = std::move(result));
    }
    template <class Work> void launch(int roi, Work work) {
        if (job_ || failed(roi) || ready_.count(roi)) return;
        try {
            auto j = std::make_unique<Job>();
            j->roi = roi, j->generation = generation_;
            j->cancel = std::make_shared<std::atomic<bool>>(false);
            j->result = std::async(std::launch::async, [cancel = j->cancel, work = std::move(work)]() mutable {
                return work(*cancel);
            });
            job_ = std::move(j);
        } catch (...) { failed_.insert(roi); }
    }
private:
    struct Job {
        int roi = -1;
        uint64_t generation = 0;
        std::shared_ptr<std::atomic<bool>> cancel;
        std::future<DisplayedTrace> result;
    };
    std::unique_ptr<Job> job_;
    uint64_t generation_ = 0;
    std::set<int> demand_, failed_;
    std::map<int, DisplayedTrace> ready_;
};
}  // namespace scatter_trace
