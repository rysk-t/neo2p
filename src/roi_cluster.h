// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// ROIs grouped by their traces for Post-process's Cluster map: each row z-scored (over at most
// 1000 time bins), its principal components (at most 32), then
//   k-means (k-means++ start, Lloyd's iterations, the best of 5 starts; a fixed seed, so the same input gives the
//   same clusters): the clusters numbered by size, the largest 0;
//   Rastermap-style: k-means into many clusters, then those clusters ordered along one line so that neighbours are
//   alike (the cosine of the centroids; a greedy chain, then 2-opt). This follows the idea of Rastermap (Stringer et
//   al., 2024) but is not that algorithm (no upsampled embedding, no sorting within a cluster); the clusters numbered
//   by their place on the line.
#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace neo2p::cluster {

// The clusters the post-process window starts with: k-means, Rastermap-style.
inline constexpr int kDefaultClusters = 6, kDefaultLineClusters = 30;

struct Result {
    std::vector<int> label;       // a row's cluster, 0 .. clusters - 1 (-1: the row was left out: no finite value)
    std::vector<float> position;  // Rastermap-style: the cluster's place on the line, 0 .. 1 (k-means: label / (clusters - 1))
    int clusters = 0;
    int dims = 0;                 // the principal components used
};

// values: rows x T, row-major (non-finite values ignored). clusters: 2 .. rows.
bool kmeans(const std::vector<float>& values, int rows, int T, int clusters, Result& out, std::string& err,
            const std::atomic<bool>* cancel = nullptr);
bool rastermapStyle(const std::vector<float>& values, int rows, int T, int clusters, Result& out, std::string& err,
                    const std::atomic<bool>* cancel = nullptr);

}  // namespace neo2p::cluster
