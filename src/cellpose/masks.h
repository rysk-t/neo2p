// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
//
// From an image to labelled masks as cellpose 4.2.1 does with its defaults (CellposeModel.eval of one 2-D image of one
// channel: normalize=True, diameter=None, flow_threshold=0.4, cellprob_threshold=0, min_size=15,
// max_size_fraction=0.4, niter=200, augment=False, tile_overlap=0.1, bsize=256). Written again in C++ after its
// transforms.py, core.py, dynamics.py and utils.py (BSD-3-Clause); the settings are those values and are not options.
#pragma once

#include "cellpose/network.h"

#include <functional>

namespace neo2p::cellpose {

inline constexpr double flowThreshold = .4;
inline constexpr float probabilityThreshold = 0.f;
inline constexpr int minimumSize = 15, flowSteps = 200;
inline constexpr double largestFraction = .4, tileOverlap = .1;

// The network's output for an image: flow Y, flow X and cell probability, each h x w.
struct Fields {
    int h = 0, w = 0;
    std::vector<float> flowY, flowX, probability;
};

// normalize_img of one channel: 0 at the 1st percentile and 1 at the 99th (numpy's linear percentile), all zero when
// the image is constant or the two are within 1e-3. Values that are not finite count as the smallest finite one.
void normalize(std::vector<float>& image);

// The tiles' upper-left corners along one side of a padded length, as transforms.make_tiles lays them.
std::vector<int> tileStarts(int padded);
// The padding run_net adds before and after a side (get_pad_yx with div 16, extra 1, min_size 256).
void padding(int length, int& before, int& after);
int tileCount(int h, int w);

// run_net: the normalized image padded, cut into overlapping 256 px tiles, each through the network, the outputs
// averaged with cellpose's taper. progress (may be empty) is told the tiles done and their number.
bool fields(const Model& model, Engine& engine, const std::vector<float>& normalized, int h, int w, Fields& out,
            ThreadPool& pool, Cancel cancel, std::string& err,
            const std::function<void(int done, int total)>& progress = {});

// compute_masks and fill_holes_and_remove_small_masks: labels is h x w, 0 where there is no mask, else 1 .. count in
// the order cellpose numbers them (by first pixel in reading order).
bool masks(const Fields& fields, std::vector<int>& labels, int& count, std::string& err, Cancel cancel = nullptr);

// The steps of masks(), for the tests and the comparison with the official implementation.
// follow_flows: the pixels with probability > 0 (reading order) and where each ends after the 200 Euler steps.
void follow(const Fields& fields, std::vector<int>& pixels, std::vector<int>& endY, std::vector<int>& endX, Cancel cancel = nullptr);
// get_masks_torch.
void gather(int h, int w, const std::vector<int>& pixels, const std::vector<int>& endY, const std::vector<int>& endX,
            std::vector<int>& labels, int& count);
// flow_error: for each label 1 .. count the mean squared difference between the flows a mask of that shape would
// have (masks_to_flows_gpu) and the network's flows / 5.
std::vector<double> flowErrors(const Fields& fields, const std::vector<int>& labels, int count, Cancel cancel = nullptr);
// fill_holes_and_remove_small_masks.
void fillAndFilter(std::vector<int>& labels, int h, int w, int& count);

}  // namespace neo2p::cellpose
