// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
// Ported from suite2p 1.1 (https://github.com/MouseLand/suite2p), Copyright (C) 2023 Howard Hughes Medical Institute, Authored by Carsen Stringer and Marius Pachitariu; GPL-3.0: extraction/masks.py, extract.py, dcnv.py (OASIS), classification/classifier.py.
// Modified: translated to C++ for neo2p (2026).

// The ROIs' traces (stage 3, ), suite2p 1.1's extraction ported (extraction/masks.py, extract.py,
// dcnv.py, classification/; GPL-3.0):
//
//   masks         each ROI's pixels not shared with another, weighted by lam (summing to 1); its neuropil: the pixels
//                 around it (from 2 px out, a box grown by 5 px until it has min_neuropil_pixels) that belong to no
//                 cell (cell pixels: lam at least the local median of the lam map, over 5 ROI radii)
//   traces        F = the weighted sum of the ROI's pixels, Fneu = the neuropil's mean, per frame
//   statistics    of dF = F - 0.7 Fneu: snr (1 - half the variance of its differences over its variance), skew, std
//   deconvolution dF less its baseline (maximin: Gaussian-smoothed, then the minimum and the maximum over 60 s), then
//                 OASIS (an exponential kernel of tau)
//   classifier    suite2p's: each statistic (skew, compact, npix_norm) binned on the training set's quantiles into a
//                 log-odds, a logistic regression on those (fitted from suite2p's classifier.npy by
//                 tools/suite2p_classifier.py: suite2p's file is not ours to copy)
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "detect.h"

namespace neo2p {

enum class RawExtractMode { None, Nearest, Adjoint };
const char* rawExtractName(RawExtractMode mode);
struct ExtractOptions {
    double neuropilCoefficient = 0.7;
    int innerNeuropilRadius = 2, minNeuropilPixels = 350;
    double lamPercentile = 50;
    bool allowOverlap = false;
    double winBaseline = 60, sigBaseline = 10;  // s, bins (maximin)
    double tau = 1, fs = 30;
    int threads = 0;
    RawExtractMode rawMode=RawExtractMode::None; // --run only; detection still uses the registered images
};

struct Masks {
    std::vector<std::vector<uint32_t>> cell, neuropil;  // pixel indices (y * Lx + x)
    std::vector<std::vector<float>> lam;                // the cell pixels' weights (summing to 1)
};
void createMasks(const std::vector<RoiStat>& stat, int Ly, int Lx, const ExtractOptions& o, Masks& m);

// A frame's signal (Ly x Lx floats) into buf; false if the frame is not there (its F and Fneu are then NaN). Called
// from several threads at once.
using FrameSource = std::function<bool(int t, float* buf)>;
// F and Fneu: n x T. exactSums false: every frame's neuropil summed in the list's order (the same values; for the tests
// to compare). When frameGroup > 1, each group of consecutive frames starting at a multiple of frameGroup
// is read in order by a single worker, so a frame callback can accumulate detection bins without locks.
void extractTraces(const Masks& m, int T, size_t px, const FrameSource& frame, int threads, std::vector<float>& F,
                   std::vector<float>& Fneu, bool exactSums = true, int frameGroup = 1);

// Frames that are not there (NaN: a block the acquisition software filled with zeros, left out by the extraction; 2026-11-01)
// in n traces of T: put in by the straight line between their neighbours (at an end, the nearest there; a trace with none,
// 0) for what is computed from them; the mask of them (1 = put in; empty when there were none). restoreMissing puts NaN back.
std::vector<uint8_t> fillMissing(float* x, int n, int T);
void restoreMissing(float* x, int n, int T, const std::vector<uint8_t>& mask);

// Interpolate traces independently for statistics and spikes, then restore missing samples.
std::vector<float> deconvolveTraces(std::vector<float>& F, std::vector<float>& Fneu, int T, const ExtractOptions& o, std::vector<RoiStat>& stat);

// snr, skew and std of dF = F - c Fneu into stat; dF returned (n x T).
std::vector<float> traceStats(const std::vector<float>& F, const std::vector<float>& Fneu, int T, double c, std::vector<RoiStat>& stat);

// dF less its maximin baseline (in place), then OASIS: the spikes (n x T).
void baselineMaximin(std::vector<float>& dF, int n, int T, const ExtractOptions& o);
std::vector<float> oasis(const std::vector<float>& F, int n, int T, double tau, double fs);

// The classifier built into the programs: suite2p's default (res/suite2p_classifier.json), loaded by
// Classifier::load when given this name instead of a file; defaultClassifier gives it when no file is found.
inline constexpr const char* kBuiltinClassifier = "builtin:suite2p";
inline constexpr const char* kSomaClassifier = "builtin:neosoma";
// This head also needs F and Fneu. cellsAndSave dispatches it after trace extraction.
inline constexpr const char* kCnnClassifier = "builtin:neosoma-cnn";

// The neoSoma score is a ranking score learned with a balanced class prior, not an
// absolute probability that a biological cell exists. The decision threshold is fixed.
double somaScoreThreshold();

// Suite2p classifier JSON or a built-in classifier.
struct Classifier {
    std::vector<std::string> keys;
    std::vector<std::vector<double>> grid, p;  // [key][node]
    std::vector<double> coef;
    double intercept = 0;
    bool usesSoma = false;
    bool load(const std::string& file, std::string& err, bool allowExtended = true);
    // Fitted to these ROIs and their labels (iscell: n x 2, as run() gives; the first of each pair), as suite2p fits its
    // own (classification/classifier.py, Classifier._fit; tools/suite2p_classifier.py): keys' 100 quantile nodes, the
    // fraction of cells between nodes smoothed, a logistic regression on the log-odds. False (err): fewer than 200 ROIs,
    // or fewer than 10 of either label. save: the json load() reads.
    bool fit(const std::vector<RoiStat>& stat, const std::vector<double>& iscell, const std::vector<std::string>& keys, std::string& err);
    bool save(const std::string& file, const std::string& source, int rois, std::string& err) const;
    // iscell (n x 2: is a cell, probability)
    std::vector<double> run(const std::vector<RoiStat>& stat) const;
};

}  // namespace neo2p
