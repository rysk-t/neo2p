// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
// Ported from suite2p 1.1 (https://github.com/MouseLand/suite2p), Copyright (C) 2023 Howard Hughes Medical Institute, Authored by Carsen Stringer and Marius Pachitariu; GPL-3.0: detection/detect.py, sparsedetect.py, stats.py, utils.py.
// Modified: translated to C++ for neo2p (2026).

// Cell detection (stage 3, ): suite2p 1.1's functional detection ported from its Python
// (detection/detect.py, sparsedetect.py, stats.py, utils.py; GPL-3.0), step for step, so that the same binned movie
// gives the same ROIs:
//
//   detection_wrapper  the binned movie (cropped to where every frame has data) high-passed over time (the mean of
//                      each run of highpass_time bins taken off), its std of the frame-to-frame differences
//   sparsery           the movie over that std, the neuropil (a 25 px box mean) taken off, at 5 scales (3 x 3 box
//                      sums of the movie halved 0..4 times); the spatial scale from where the peaks are; then ROI by
//                      ROI: the strongest point of the thresholded energy maps, a square there grown into the pixels
//                      active with it (3 rounds), split in two when one half explains it better, its activity taken
//                      off the movie and the maps
//   roi_stats          each ROI's soma crop, compactness, radius and aspect ratio (a Gaussian fit), its size against
//                      the median of the first 100, and those overlapping others by more than max_overlap dropped
//
// Floating point follows numpy where it is cheap to (float32 arrays, the same order of sums in most places); BLAS
// products are summed in double here, so a value can differ in its last bits.
#pragma once

#include <array>
#include <atomic>
#include <memory>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <string>
#include <limits>
#include <vector>

namespace neo2p {

namespace cnn::residual { struct Model; struct Diagnostics; }
namespace cellpose { struct Model; struct Projections; }
namespace cnn::max11 { struct Model; struct Diagnostics; }

// One ROI, with suite2p's stat fields (stat.npy).
struct RoiStat {
    std::vector<int> ypix, xpix;  // its pixels (full image)
    std::vector<float> lam;       // their weights
    // neoSoma's geometric outline can extend beyond the fluorescence mask. Only ypix/xpix/lam
    // enter stats, neuropil exclusion, extraction and Suite2p's stat.npy. Extras are (y,x).
    std::vector<std::array<int, 2>> somaOutlineExtra;
    double cnnScore = std::numeric_limits<double>::quiet_NaN();   // score for ranking accepted CNN ROIs
    double residualScore = std::numeric_limits<double>::quiet_NaN();  // Max centre probability, never a Light classifier input
    std::array<double, 2> residualCenter{};  // full-image (y, x) of pixel centres, from -0.5; on the half-pixel grid without cnnMatchDiameter
    int somaDiameterOffset = 0;  // percent, -15/+15 for a supplemental ROI, zero for a primary or hand-drawn mask
    double somaScore = std::numeric_limits<double>::quiet_NaN();  // built-in neoSoma, stat.json
    double somaMotionR2 = std::numeric_limits<double>::quiet_NaN();  // review only, stat.json
    double somaReview = std::numeric_limits<double>::quiet_NaN();  // within-plane rank, recomputed on load
    int med[2] = {0, 0};          // its centre pixel (y, x)
    double footprint = 0;         // the scale it was found at (0 .. 4)
    // roi_stats
    int npix = 0, npixSoma = 0;
    std::vector<uint8_t> somaCrop, overlap;
    double mrs = 0, mrs0 = 0, compact = 0, radius = 0, aspectRatio = 0;
    float npixNorm = 0, npixNormNoCrop = 0;
    // after extraction
    float snr = 0, skew = 0, std = 0;
    // The outline (in the ROI table and in stat): roughness = outer boundary perimeter / convex hull
    // perimeter, solidity = area / convex hull area, in µm where the pixels' sizes are known (shape.h). NaN: not
    // computed (shapeStats). suite2p (1.1) reads stat.npy with these keys: its GUI and classifier use their own keys.
    double roughness = std::numeric_limits<double>::quiet_NaN(), solidity = std::numeric_limits<double>::quiet_NaN();
    // From the traces and the images of a result that is read (2026-11-30; s2p::roiMeasures; the window's table and
    // scatter plot; not written to any file), NaN where there is none: peakZ the 99th percentile of F - c Fneu over its
    // median, in units of its fast noise (MAD of the frame-to-frame differences / 0.6745 / sqrt 2); fRatio median F /
    // median Fneu; maxF the 99th percentile of F; neuCorr Pearson's r of F and Fneu; asym (p99 - p50) / (p50 - p1) of
    // F - c Fneu; imgCorr Pearson's r of lam and the image (the enhanced mean, else max, std, mean) over the ROI's box and
    // 3 px around; overlapFrac the share of its pixels that are in other ROIs too. measured: roiMeasures has been over it.
    double peakZ = std::numeric_limits<double>::quiet_NaN(), fRatio = std::numeric_limits<double>::quiet_NaN();
    double maxF = std::numeric_limits<double>::quiet_NaN(), neuCorr = std::numeric_limits<double>::quiet_NaN();
    double asym = std::numeric_limits<double>::quiet_NaN(), imgCorr = std::numeric_limits<double>::quiet_NaN();
    double overlapFrac = std::numeric_limits<double>::quiet_NaN();
    double spksMaxZ = std::numeric_limits<double>::quiet_NaN(), maxFExcessZ = std::numeric_limits<double>::quiet_NaN();
    double vcorrRing = std::numeric_limits<double>::quiet_NaN(), maxProjRing = std::numeric_limits<double>::quiet_NaN();
    double neoProb = std::numeric_limits<double>::quiet_NaN();
    double meanIntensity = std::numeric_limits<double>::quiet_NaN();  // Uniform mean of finite meanImg ROI pixels; display only.
    double meanRingZ = std::numeric_limits<double>::quiet_NaN(), coreShell = std::numeric_limits<double>::quiet_NaN();
    double angularSupport = std::numeric_limits<double>::quiet_NaN(), timeAsym = std::numeric_limits<double>::quiet_NaN();
    double tauMatchZ = std::numeric_limits<double>::quiet_NaN(), secondPeakZ = std::numeric_limits<double>::quiet_NaN();
    double neuRegPeakZ = std::numeric_limits<double>::quiet_NaN(), neuSlope = std::numeric_limits<double>::quiet_NaN();
    double imgCorrMean = std::numeric_limits<double>::quiet_NaN(), imgCorrAct = std::numeric_limits<double>::quiet_NaN();
    double lamEffFrac = std::numeric_limits<double>::quiet_NaN(), diamRatio = std::numeric_limits<double>::quiet_NaN();
    bool measured = false;
    bool advancedMeasured = false;
    bool advancedImageMeasured = false;  // Spatial context can change without changing this ROI's traces.
    bool manual = false;  // added by hand in the window's curation (2026-10-30; stat.json only)
    // Its type (a cell type, chosen from the viewer's list), "" none; stat.json only. It moves with the
    // ROI (removed to junk, restored, the detected\ copy).
    std::string type;
    // The detectors that found it, in a run of two detectors (Max or Suite2p with Cellpose-SAM): the first one's name
    // (detectMethodName), "cellpose-sam", or both joined by '+' when Cellpose-SAM found the first one's ROI too.
    // "" in the other runs and for a ROI added by hand. stat.json and stat.npy ("detected_by").
    std::string detectedBy;
};

// Append only. Presets store the integer values.
// Hybrid (LCCD with Suite2p) is no longer offered for new settings (Issue #94): not in the window's lists nor in the
// command line's help. Its value and its detector stay, so that the settings, presets and scripts of earlier runs are
// read as what they were and still run; it is never turned into another method. hybridRetired is said when it is used.
// CellposeSam: Cellpose-SAM alone; MaxCellposeSam and Suite2pCellposeSam: neoSoma CNN 1.0 Max's or Suite2p's ROIs with
// the masks of Cellpose-SAM that are not among them (cellpose/detector.h).
enum class DetectMethod { Suite2p, Lccd, Hybrid, NeoSoma, NeoSomaCnn, NeoSomaResidualCnn, CellposeSam, MaxCellposeSam,
                          Suite2pCellposeSam };
inline constexpr DetectMethod lastDetectMethod = DetectMethod::Suite2pCellposeSam;
inline constexpr char hybridRetired[] =
    "The Hybrid detector (LCCD with Suite2p) is retired: it still runs for earlier settings, but is no longer offered. "
    "For new work choose Suite2p or LCCD alone, or Suite2p with Cellpose-SAM (--detector suite2p-cellpose-sam).";

inline bool usesCellpose(DetectMethod method) {
    return method == DetectMethod::CellposeSam || method == DetectMethod::MaxCellposeSam ||
           method == DetectMethod::Suite2pCellposeSam;
}
// neoSoma CNN 1.0 Max, alone or with Cellpose-SAM.
inline bool usesMax(DetectMethod method) {
    return method == DetectMethod::NeoSomaResidualCnn || method == DetectMethod::MaxCellposeSam;
}
inline bool usesCnn(DetectMethod method) { return method == DetectMethod::NeoSomaCnn || usesMax(method); }
// The detector that runs first in a run of two (its ROIs are all kept); the method itself otherwise.
inline DetectMethod firstDetector(DetectMethod method) {
    return method == DetectMethod::MaxCellposeSam       ? DetectMethod::NeoSomaResidualCnn
           : method == DetectMethod::Suite2pCellposeSam ? DetectMethod::Suite2p
                                                        : method;
}
inline bool combinesCellpose(DetectMethod method) { return usesCellpose(method) && method != DetectMethod::CellposeSam; }
// The detectors whose masks are cells as they are found (the two CNNs, Cellpose-SAM alone): no classifier unless one
// is asked for.
inline bool choosesCells(DetectMethod method) { return usesCnn(method) || method == DetectMethod::CellposeSam; }
// The detectors with nothing for Auto-optimize to search (or, with Cellpose-SAM, too slow to search).
inline bool fixedDetection(DetectMethod method) { return usesCnn(method) || usesCellpose(method); }

// The image Cellpose-SAM is given, each from the binned movie after the motion correction: its mean, the mean enhanced
// as Suite2p's meanImgE, or its maximum (the maximum projection; not the detector neoSoma CNN 1.0 Max).
enum class CellposeImage { Mean, Enhanced, Max };
inline const char* cellposeImageName(CellposeImage image) {
    switch (image) {
    case CellposeImage::Mean: return "mean";
    case CellposeImage::Enhanced: return "enhanced";
    case CellposeImage::Max: return "max";
    }
    return "unknown";
}
inline bool parseCellposeImage(const std::string& value, CellposeImage& image) {
    for (const auto candidate : {CellposeImage::Mean, CellposeImage::Enhanced, CellposeImage::Max}) {
        if (cellposeImageName(candidate) == value) {
            image = candidate;
            return true;
        }
    }
    return false;
}

// The network and weights of the Max detector (DetectMethod::NeoSomaResidualCnn). Append only: presets store the integers.
// Max10: neoSoma CNN 1.0 Max, the default. Max10N: the same network trained with imaging noise added to half of its
// examples. Max11RiboBeta: another network (cnn/max11.h), experimental; it chooses its own magnification.
enum class CnnModel { Max10, Max10N, Max11RiboBeta };
inline constexpr CnnModel cnnModels[] = {CnnModel::Max10, CnnModel::Max10N, CnnModel::Max11RiboBeta};
inline const char* cnnModelId(CnnModel model) {
    switch (model) {
    case CnnModel::Max10: return "max-1.0";
    case CnnModel::Max10N: return "max-1.0n";
    case CnnModel::Max11RiboBeta: return "max-1.1ribo-beta";
    }
    return "unknown";
}
inline const char* cnnModelName(CnnModel model) {
    switch (model) {
    case CnnModel::Max10: return "neoSoma CNN 1.0 Max";
    case CnnModel::Max10N: return "neoSoma CNN Max 1.0N";
    case CnnModel::Max11RiboBeta: return "neoSoma CNN Max 1.1ribo-beta";
    }
    return "unknown";
}
inline bool parseCnnModel(const std::string& value, CnnModel& model) {
    for (const auto m : cnnModels) {
        if (cnnModelId(m) == value) {
            model = m;
            return true;
        }
    }
    return false;
}

enum class CnnDevice { Auto, Cpu, Gpu };
inline const char* cnnDeviceName(CnnDevice device) {
    switch (device) {
    case CnnDevice::Auto: return "auto";
    case CnnDevice::Cpu: return "cpu";
    case CnnDevice::Gpu: return "gpu";
    }
    return "unknown";
}
inline bool parseCnnDevice(const std::string& value, CnnDevice& device) {
    for (const auto mode : {CnnDevice::Auto, CnnDevice::Cpu, CnnDevice::Gpu}) {
        if (cnnDeviceName(mode) == value) {
            device = mode;
            return true;
        }
    }
    return false;
}

enum class SomaPolarity { Auto, Bright, Dark, Both };

inline const char* somaPolarityName(SomaPolarity mode) {
    switch (mode) {
    case SomaPolarity::Auto: return "auto";
    case SomaPolarity::Bright: return "bright";
    case SomaPolarity::Dark: return "dark";
    case SomaPolarity::Both: return "both";
    }
    return "unknown";
}

// The polarity for the run's report: the one used, and Auto's choice ("auto -> dark").
inline std::string somaPolarityReport(SomaPolarity given, SomaPolarity used) {
    return given == SomaPolarity::Auto ? std::string("auto -> ") + somaPolarityName(used) : std::string(somaPolarityName(used));
}

inline bool parseSomaPolarity(const std::string& name, SomaPolarity& mode) {
    for (const auto value : {SomaPolarity::Auto, SomaPolarity::Bright, SomaPolarity::Dark, SomaPolarity::Both}) {
        if (name == somaPolarityName(value)) {
            mode = value;
            return true;
        }
    }
    return false;
}

inline bool usesSuite2p(DetectMethod method) {
    return method == DetectMethod::Suite2p || method == DetectMethod::Hybrid || method == DetectMethod::Suite2pCellposeSam;
}
inline bool supportsSomaScales(DetectMethod method) {
    return method == DetectMethod::NeoSoma || method == DetectMethod::NeoSomaCnn;
}
inline bool usesLccd(DetectMethod method) {
    return method == DetectMethod::Lccd || method == DetectMethod::Hybrid;
}

struct DetectOptions {
    double diameter[2] = {12, 12};  // px (y, x)
    int highpassTime = 100;         // bins
    double thresholdScaling = 1;
    // With a pre-denoise noise reference, use that map directly (0) or
    // max(self, ratio * reference). No reference preserves legacy sparsery.
    double rawNoiseFloorRatio = 0;
    // >=0 selects a robust quantile of self/raw, clamped to [.25, 1].
    double rawNoiseFloorQuantile = -1;
    bool retainNoiseMaps = false;
    // At most this many ROIs. 20000 for now (; suite2p's max_ROIs is 5000): a wide field of 2048 x 2048
    // stopped at 5000 with cells left.
    int maxRois = 20000;
    int highpassNeuropil = 25;      // px
    int spatialScale = 0;           // 0: estimated, else 1 .. 4
    double maxOverlap = 0.75;
    bool somaCrop = true;
    bool connected = false;  // each ROI cut to its part connected to its largest lam (suite2p applies it only with sparse_mode off)
    double npixNormMin = 0, npixNormMax = 100;
    int threads = 0;
    DetectMethod method = DetectMethod::NeoSoma;
    double lccdThreshold = 3.5;
    double lccdRadius = 0;  // LCCD radius in pixels, or 0 to use diameter
    // LCCD also on the mean image (cell bodies by their shape, active or not): Hybrid's (a field whose
    // dendrites were more active than its somata); set by detectWithMethod and Auto-optimize for Hybrid, not for LCCD.
    bool lccdMeanImage = false;
    // sparsery's threshold multiplier max(1, nb / 1200) taken for this many bins instead of nb, or 0: nb. Auto-optimize's
    // search on a part of the bins gives it the whole run's count, so its thresholds are the run's (2026-12-01).
    int vmultBins = 0;
    // The independent, soma-first detector. Its temporal matched filter uses tau / bin_duration (the runners
    // set this once the bin size and frame rate are known). Neither setting is used by Suite2p, LCCD or Hybrid.
    double somaThreshold = 3.5;  // anatomical Z and relative sensitivity of the other branches
    double somaTauBins = 1;
    // Both by default: bright and active cells, then dark contours. Auto (bright unless dark rings dominate) skips the
    // bright branch when it switches, so a field with vessels and shadows can lose almost every cell (v0.9.5).
    SomaPolarity somaPolarity = SomaPolarity::Both;
    bool somaWand = true;  // refine near-circular neoSoma masks before scoring and extraction
    bool somaWandGrow = false;  // allow an image-supported outward contour to add extraction pixels
    bool somaMultiScale = true;  // search both sides of the nominal soma diameter for review candidates
    // The detection's area inside the movie given (DetectRegion::mask: Lyc x Lxc, 1 inside), or null: all of it. Set by
    // the runners from the run's DetectArea, never saved. sparsery takes its movie as 0 outside from the start (no
    // candidate, no ROI pixel there); for every method detectWithMethod drops a ROI whose middle is outside.
    std::shared_ptr<const std::vector<uint8_t>> area;
    CnnDevice cnnDevice = CnnDevice::Auto;
    std::string cnnWeights;  // external Max .n2pm file, UTF-8; empty: the built-in weights
    std::string cnnWeightsSha256;  // optional expected digest, pinned when loading a model
    std::shared_ptr<const cnn::residual::Model> residualModel;  // pinned per run, never serialized
    CnnModel cnnModel = CnnModel::Max10;  // Max only: which built-in network and weights
    std::shared_ptr<const cnn::max11::Model> max11Model;  // pinned per run for Max11RiboBeta, in place of residualModel
    bool cnnDiagnostics = false;  // --detect only
    bool cnnExtraCandidates = false;  // derived from the classifier in --run; explicit in --detect
    bool cnnWand = true;  // refine near-circular CNN masks before fluorescence extraction
    // neoSoma CNN 1.0 Light and Max: resample the binned movie so that `diameter` becomes the 12 px reference
    // diameter (for coarse imaging). Off: the native image, whatever the diameter (it then sets ROI statistics only).
    bool cnnMatchDiameter = false;
    bool somaCovarianceSeeds = false;  // Activity centers from off-scan-line and lag-one covariance.
    // Cellpose-SAM (alone or with Max or Suite2p).
    CellposeImage cellposeImage = CellposeImage::Mean;
    std::string cellposeModel;  // a local copy of the official cpsam_v2 file, UTF-8; empty: the downloaded one
    std::shared_ptr<const cellpose::Model> cellposeLoaded;  // pinned per run, never serialized
    // The mean and maximum of the binned movie as it was before a runner changed it (PCA denoising), or null: taken
    // from the movie given. Never serialized.
    std::shared_ptr<const cellpose::Projections> cellposeProjections;
    // Whether the model may be downloaded (1.23 GB, once) when it is not on the PC. Never serialized: the command
    // line downloads, neo2p-view asks first.
    bool cellposeDownload = true;
};

// The area ROIs are looked for in (「ROIをとるためのROI」, drawn after the motion correction): polygons,
// their union, each vertex {x, y} as a fraction of the run's image (x / Lx, y / Ly; so the same after x is binned).
// No polygon: the whole image. A pixel is inside when its middle is (even-odd rule).
struct DetectArea {
    std::vector<std::vector<std::array<double, 2>>> polygons;
    bool empty() const { return polygons.empty(); }
};
// The region the detection reads: y0 .. y1, x0 .. x1 of the Ly x Lx image, and the area's mask there (null: all inside).
struct DetectRegion {
    int y0 = 0, y1 = 0, x0 = 0, x1 = 0;
    std::shared_ptr<const std::vector<uint8_t>> mask;
    double fraction = 1;  // of the image's pixels, those looked at
};
// The motion crop (ycut, xcut) and the margins (top, bottom, left, right), the larger at each side; then, with an area,
// its bounding box inside that and its mask. false (err): a polygon of fewer than 3 vertices or not finite, no pixel of
// the area inside, or a region under 16 px across.
bool detectRegion(int Ly, int Lx, int ycut, int xcut, const int margin[4], const DetectArea& area, DetectRegion& region, std::string& err);
// One polygon from a list "x,y,x,y,..." (--detect-area): 3 or more vertices, each number finite and in 0 .. 1.
bool parseDetectPolygon(const std::string& list, std::vector<std::array<double, 2>>& polygon);
// Whether the pixel (y, x) of the region's ch x cw movie is in o.area (true without one). LCCD and NeoSoma leave out a
// candidate whose middle is not (before it counts towards max_iterations); sparsery has no signal there at all.
inline bool inDetectArea(const DetectOptions& o, int y, int x, int ch, int cw) {
    return !o.area || (o.area->size() == size_t(ch) * size_t(cw) && y >= 0 && x >= 0 && y < ch && x < cw && (*o.area)[size_t(y) * size_t(cw) + size_t(x)]);
}

// DetectOptions::cnnMatchDiameter: the factor and grids used. (The supplemental passes are neoSoma CNN 1.0 Light's.)
struct CnnMatch {
    double diameter = 0;  // sqrt(dy * dx), px
    double requested = 1, applied = 1;  // 12 / diameter; then limited to [0.5, 3]
    bool clamped = false, bypass = true;  // bypass: |requested - 1| < 0.05, the native image as with the option off
    std::array<int, 2> native{}, grid{};  // the crop's h, w and the base pass's (the crop's when bypassed)
    std::array<double, 2> passFactors{};  // supplemental passes, as soma_scale_candidates (smaller, larger)
    std::array<std::array<int, 2>, 2> passGrids{};
    std::array<std::string, 2> passSkipped;  // why a supplemental pass did not run, or empty
};

struct CnnRun {
    std::string backend, fallback;
    bool matched = false;  // cnnMatchDiameter was on; match below is then filled
    CnnMatch match;
    std::string weightsSha256, sourceSha256;
    bool builtinWeights = false;  // Max only: the built-in weights, not an external file
    int beforeNms = 0;
    std::shared_ptr<cnn::residual::Diagnostics> diagnostics;
    std::array<std::string, 2> scaleBackends;
    std::array<int, 8> counts{};
    int peaks = 0;
    int refined = 0;  // modified candidates before the shared ROI filters
    float brightnessOffset = 0;  // Max only, applied to brightness features in this crop
    CnnModel model = CnnModel::Max10;  // Max only
    // Max 1.1ribo-beta only: the magnification it chose, the working grid, and for each magnification tried the
    // magnification, the detections and their summed score.
    double scale = 0;
    std::array<int, 2> grid{};
    std::vector<std::array<double, 3>> scan;
    std::shared_ptr<cnn::max11::Diagnostics> max11Diagnostics;
};

// What Cellpose-SAM did in a run.
struct CellposeRun {
    std::string backend;       // what computed the network
    std::string modelSha256;
    int masks = 0;             // those of Cellpose-SAM in the region
    int outside = 0;           // left out: middle outside the detection area
    int duplicates = 0;        // left out: the first detector's ROI is the same cell (so marked on that ROI)
    int covered = 0;           // left out: mostly inside the first detector's ROIs
    int added = 0;             // added to the first detector's ROIs (alone: all of them)
    int first = 0;             // the first detector's ROIs
    double networkSeconds = 0, maskSeconds = 0;
};

struct DetectOutput {
    CnnRun cnn;
    CellposeRun cellpose;
    std::array<int, 2> scaleCandidates{};  // additional ROIs at smaller / larger diameter
    int somaRefined = 0;  // neoSoma masks changed by Magic wand before final ROI filtering
    SomaPolarity somaPolarityUsed = SomaPolarity::Auto;  // resolved by neoSoma
    std::vector<RoiStat> stat;
    std::vector<float> Vmax, Vsplit;  // per ROI found by sparsery (before roi_stats)
    std::vector<int> ihop;
    std::vector<float> meanImg, maxProj, Vcorr;  // cropped images
    int spatscalePix = 0;
    bool scaleEstimated = false;
    int found = 0;  // ROIs sparsery found (roi_stats may drop some)
    bool limitReached = false; // the iteration cap, before roi_stats
    // Sparsery stopped by the cap: the score of the strongest candidate it left, to set beside energyThreshold
    // (the score a candidate has to reach). 0 when the search ended by itself, and for the other methods.
    double nextScore = 0;
    int scaleVotes[5] = {0, 0, 0, 0, 0};  // the 50 strongest peaks by the scale they are strongest at
    float activityThreshold = 0;
    double energyThreshold = 0;
    double noiseFloorRatioUsed = 0;
    std::vector<float> noiseSelf, noiseUsed; // only when requested; units of the binned movie
};
inline std::string detectionLimitWarning(int limit, double nextScore = 0, double threshold = 0){
    std::string left;  // (2026-12-10) how far above the threshold the search was cut: says whether the cap decided the result
    if (nextScore > 0 && threshold > 0) {
        char b[112];
        std::snprintf(b, sizeof b, " The strongest candidate left scored %.1f; the threshold is %.1f.", nextScore, threshold);
        left = b;
    }
    return "WARNING: ROI detection reached max_iterations ("+std::to_string(limit)+"); more ROIs may remain."+left+" Review threshold / spatial scale or increase the limit.";
}

inline std::string detectionLimitWarning(const DetectOptions& options, const DetectOutput& output) {
    if (usesMax(options.method) || options.method == DetectMethod::CellposeSam)
        return "WARNING: ROI detection reached max_iterations (" + std::to_string(options.maxRois) +
               "). Increase max_iterations to retain more masks.";
    return detectionLimitWarning(options.maxRois, output.nextScore, output.energyThreshold);
}

// Opt-in denoised detection: local sdmov must not collapse far below the
// original recording's noise. A 75% raw floor was selected by the
// heterogeneous/real benchmark; no-denoise/PCA have no reference.
inline constexpr double kDenoiseNoiseFloorRatio = .75;
// Alternate diagnostic adaptive floor (CLI), not the production default.
inline constexpr double kDenoiseNoiseFloorQuantile = .9;
inline constexpr double kDenoiseNoiseFloorMin = .25;

// Streaming raw bin reference. Within a temporal high-pass block the mean
// cancels in adjacent-frame differences; at a block boundary use each block's
// own mean. The 1000-bin difference-chunk boundaries match sparsery. O(px)
// memory, no second binned movie or repeated recording reads in detect scope.
// highpass_time below 10 (suite2p's Gaussian high-pass, ): a ring of the last 2 radius + 1 bins (radius
// 4 sigma + 0.5), each bin high-passed once the bins radius after it are in.
class BinnedDetectionNoise {
public:
    BinnedDetectionNoise(int nb, size_t pixels, int highpassTime);
    // The bytes one holds (the Gaussian's ring: (2 radius + 1) x pixels floats, about 41 x for high_pass 5), for a check
    // before they are allocated.
    static uint64_t bytes(size_t pixels, int highpassTime) {
        if (highpassTime >= 10 || highpassTime < 1) return uint64_t(pixels) * 24;
        const uint64_t ring = uint64_t(2 * int(4.0 * highpassTime + 0.5) + 1);
        return uint64_t(pixels) * (ring * 4 + 20);
    }
    bool add(const float* bin);
    bool finish(std::vector<float>& sd) const;
private:
    int nb_, highpass_, count_ = 0;
    size_t pixels_;
    std::vector<float> previous_, first_, blockSum_, lastCentered_;
    std::vector<double> square_;
    int radius_ = 0, emitted_ = 0;  // the Gaussian's
    std::vector<double> kernel_, smooth_;
    std::vector<float> ring_;
    void emitGaussian(int t);
};

// Exact sparsery noise estimator, including blockwise temporal high-pass.
// The temporary binned reference movie is changed, just like detect().
bool detectionNoiseMap(std::vector<float>& mov, int nb, int Lyc, int Lxc, const DetectOptions& o,
                       std::vector<float>& sd, std::string& err);

// Vote on the original registered bins, with ordinary (self-noise)
// sparsery normalization. Stop before ROI detection; mov is consumed.
struct DetectionScale {
    int index=1;
    bool estimated=false;
    int votes[5]={};
};
bool estimateDetectionScale(std::vector<float>& mov,int nb,int Lyc,int Lxc,const DetectOptions& o,
                            DetectionScale& scale,std::string& err);
// Apply a preselected auto scale to the output diagnostics after fixed-scale detection.
void useDetectionScale(DetectOutput& out,const DetectionScale& scale);

// mov: nb x Lyc x Lxc (the binned movie cropped to y0 .. y0 + Lyc, x0 .. x0 + Lxc of the Ly x Lx image), changed.
// cancel (may be null): looked at between the steps and every 64 ROIs; set, it returns false with err "Canceled".
bool detect(std::vector<float>& mov, int nb, int Lyc, int Lxc, int y0, int x0, int Ly, int Lx, const DetectOptions& o,
            DetectOutput& out, std::string& err, const std::atomic<bool>* cancel = nullptr, const std::vector<float>* rawNoise = nullptr);

// roi_stats on stat (Ly x Lx image).
void roiStats(std::vector<RoiStat>& stat, int Ly, int Lx, const DetectOptions& o, int failRadiusRowForTest = -1);

}  // namespace neo2p
