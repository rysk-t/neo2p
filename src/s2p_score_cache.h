// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
#pragma once

#include "s2p_opt.h"
#include "motion_correct.h"
#include <mutex>
#include <unordered_map>

namespace s2p::detail {
struct RoiTrace {
    std::mutex mutex;
    std::vector<double> f;
    double peak = 0, excess = 0, neucoeff = 0, umX = 0, umY = 0;
    float snr = 0, skew = 0;
    std::vector<size_t> background;
    double roughness = 0, solidity = 0;
};

// A cache belongs to one search on the same raw movie and physical pixel spacing.
struct ScoreCache {
    std::unordered_map<std::string, RoiTrace> entries;
    size_t bytes = 0, limit = 0;

    RoiTrace* lookup(const RoiStat& roi, int nb) {
        std::string key;
        auto append = [&](const auto& v) {
            const size_t n = v.size();
            key.append(reinterpret_cast<const char*>(&n), sizeof(n));
            if (n) key.append(reinterpret_cast<const char*>(v.data()), n * sizeof(v.front()));
        };
        append(roi.ypix);
        append(roi.xpix);
        append(roi.lam);
        auto it = entries.find(key);
        if (it != entries.end()) return &it->second;
        const size_t cost = key.size() + sizeof(double) * nb + 64 * sizeof(size_t) + sizeof(RoiTrace) + 128;
        if (bytes + cost > limit) return nullptr;
        auto item = entries.try_emplace(std::move(key));
        bytes += cost;
        return &item.first->second;
    }
};

void scoreCandidate(const std::vector<float>& binned, int nb, int h, int w, DetectOutput& det, double umY,
                    double umX, const OptimizeOptions& base, const neo2p::Classifier* classifier,
                    OptimizeTrial& trial, const std::atomic<bool>& cancel, ScoreCache* cache, neo2p::core::motion::ThreadPool& pool);

}  // namespace s2p::detail
