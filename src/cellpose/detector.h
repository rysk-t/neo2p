// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
//
// Cellpose-SAM as a detector of neo2p: one image of the binned movie (its mean, the enhanced mean or its maximum
// projection) through the network, its masks as ROIs, and those ROIs joined to the ROIs of another detector
// (neoSoma CNN 1.0 Max or Suite2p) of the same plane and the same pixels.
//
// Joining (fixed; not a setting, and not fitted to any recording):
//   1. Every ROI of the first detector is kept, in its order, with its own mask.
//   2. The masks of Cellpose-SAM follow in the order of their labels. One is left out
//        a. when it is the same cell as a ROI of the first detector: the pixels they share are half or more of the
//           smaller of the two (duplicateShare). That ROI is marked as found by both;
//        b. else when more than three quarters of its pixels are already in ROIs of the first detector
//           (coveredShare, neo2p's max_overlap): a mask over two cells that are there.
//   3. The detectors' scores are never compared: only the masks decide.
// A mask whose middle is outside the detection area is left out before that, as for every detector.
#pragma once

#include "cellpose/masks.h"
#include "cellpose/store.h"
#include "detect.h"

namespace neo2p::cellpose {

inline constexpr char detectorName[] = "cellpose-sam";  // RoiStat::detectedBy
inline constexpr double duplicateShare = .5, coveredShare = .75;

// The mean and the maximum over the bins of the movie's crop (h x w). A sample that is not finite is left out; a
// pixel without any finite sample is NaN.
struct Projections {
    int h = 0, w = 0;
    std::vector<float> mean, maximum;
};
Projections projections(const std::vector<float>& movie, int bins, int h, int w, ThreadPool& pool);

// For a runner: the projections of the movie as it was read, kept before the movie is filled or denoised for the other
// detector (DetectOptions::cellposeProjections).
std::shared_ptr<const Projections> keep(const std::vector<float>& movie, int bins, int h, int w, int threads);

// The image given to the network for options.cellposeImage, before normalize(). Enhanced: Suite2p's enhanced mean
// (enhancedMean of s2p_shared.h) at the scale of options.diameter. NaN pixels take the smallest finite value.
std::vector<float> inputImage(const Projections& projections, const DetectOptions& options, ThreadPool& pool);

// A label image (1 .. count, 0 none) of the crop at (y0, x0) as ROIs of the full image: every pixel with the same
// weight (their sum 1), the middle the pixel of the mask nearest to its centre of mass.
std::vector<RoiStat> rois(const std::vector<int>& labels, int count, int h, int w, int y0, int x0);

// The model for options: options.cellposeLoaded is set (kept when it is already). download: whether the official
// file may be downloaded when it is not on the PC (store.h's obtain).
bool prepare(DetectOptions& options, bool download, std::string& err, const Progress& progress = {},
             Cancel cancel = nullptr, const std::function<void(const std::string&)>& note = {});

// Cellpose-SAM's ROIs of the movie's crop, before any joining: those with their middle in the detection area, with
// their statistics (roiStats without soma crop and without the overlap and size filters). The movie is not changed.
struct Candidates {
    std::vector<RoiStat> stat;
    Projections projections;
    std::vector<float> probability;  // h x w, 0 .. 1 (the sigmoid of the network's cell probability)
    CellposeRun run;
};
bool find(const std::vector<float>& movie, int bins, int h, int w, int y0, int x0, int fullH, int fullW,
          const DetectOptions& options, Candidates& found, std::string& err, Cancel cancel = nullptr);

// The part of find() after the masks: the ROIs with their middle in the detection area, and their statistics.
void admit(std::vector<RoiStat> all, int h, int w, int y0, int x0, int fullH, int fullW, const DetectOptions& options,
           Candidates& found);

// Cellpose-SAM alone: found as the detection's output.
void alone(Candidates found, const DetectOptions& options, DetectOutput& out);
// The joining above: first is the first detector's output (firstName: its detectMethodName), changed into the result.
void join(DetectOutput& first, Candidates found, const char* firstName, int fullH, int fullW, const DetectOptions& options);

// Whether Cellpose-SAM found this ROI (alone or with the first detector): the activity classifier does not decide
// for it (cells.cpp).
inline bool foundByCellpose(const RoiStat& roi) {
    const std::string& by = roi.detectedBy;
    const size_t n = sizeof detectorName - 1;
    return by.size() >= n && by.compare(by.size() - n, n, detectorName) == 0;
}

}  // namespace neo2p::cellpose
