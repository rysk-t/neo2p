// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// UMAP to two dimensions, for the extraction window's scatter plot: umappp's (NOTICE.md), in float,
// with fixed seeds (the same points give the same picture); the neighbours and min_dist given (the window's defaults: 30
// and 0.03, 2026-11-30: tighter groups with more room between them, easier to take by a range). Made faster the same day:
// the layout started from the points' first two principal components and run for 200 epochs (the spectral start and
// umappp's own count of epochs only when the components cannot be had), on one thread (umappp's parallel
// layout was measured no faster for some thousands of points), and the neighbours of the last points kept, so that another min_dist
// for the same points and neighbours does not search them again.
#pragma once

#include <atomic>
#include <string>
#include <vector>

namespace neo2p::umap {

// data: n observations of d values each (data[i * d + k]); xy: n pairs (xy[i * 2], xy[i * 2 + 1]). threads: 0 all.
// neighbours: UMAP's num_neighbors (fewer: finer local groups; more: the overall shape), taken to 2 .. n - 1; minDist:
// its min_dist (smaller: tighter groups). False (err): fewer than 30 observations, d < 2, or umappp threw.
// progress (may be null): 0 while the neighbours are found and the layout is started, then 1 .. 1000 as its epochs go.
// seconds (may be null; two values): the neighbours' search (0 when they were kept from the call before) and the layout.
bool embed2d(const std::vector<double>& data, int n, int d, int threads, int neighbours, double minDist, std::vector<double>& xy, std::string& err,
             std::atomic<int>* progress = nullptr, double* seconds = nullptr);

}  // namespace neo2p::umap
