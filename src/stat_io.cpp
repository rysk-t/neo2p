// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "stat_io.h"
#include "extract.h"
#include "cnn/fit.h"
#include "cnn/cell_fit.h"
#include "cnn/max11.h"
#include "cnn/residual.h"
#include "cnn/residual_match.h"
#include "cnn/scale.h"
#include "cellpose/detector.h"
#include "lccd.h"
#include "finite_bits.h"
#include "soma_model.h"
#include "shape.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>

#include <nlohmann/json.hpp>

#include "npy.h"
#include "run_path.h"

namespace neo2p {

namespace fs = std::filesystem;
using nlohmann::json;

json detectJson(const DetectOptions& d) {
    json result = {{"diameter", {d.diameter[0], d.diameter[1]}}, {"high_pass", d.highpassTime},     {"threshold_scaling", d.thresholdScaling},
            {"max_rois", d.maxRois},                      {"spatial_hp_detect", d.highpassNeuropil}, {"spatial_scale", d.spatialScale},
            {"max_overlap", d.maxOverlap},                {"soma_crop", d.somaCrop},             {"connected", d.connected},
            {"npix_norm_min", d.npixNormMin},             {"npix_norm_max", d.npixNormMax}};
    if (usesLccd(d.method)) {
        result["detector"] = detectMethodName(d.method);
        result["lccd_threshold"] = d.lccdThreshold;
        result["lccd_radius"] = lccdRadiusPx(d);
    }
    if (supportsSomaScales(d.method)) result["soma_multiscale"] = d.somaMultiScale;
    if (d.method == DetectMethod::NeoSoma) {
        result["detector"] = detectMethodName(d.method);
        result["soma_threshold"] = d.somaThreshold;
        result["soma_polarity"] = neo2p::somaPolarityName(d.somaPolarity);
        result["soma_dark_cores"] = d.somaPolarity == neo2p::SomaPolarity::Both;
        result["soma_tau_bins"] = d.somaTauBins;
        result["soma_wand"] = d.somaWand;
        result["soma_wand_grow"] = d.somaWand && d.somaWandGrow;
        result["soma_crop"] = false;
    }
    if (d.method == DetectMethod::NeoSomaCnn) {
        result["detector"] = detectMethodName(d.method);
        result["cnn_device"] = cnnDeviceName(d.cnnDevice);
        result["cnn_wand"] = d.cnnWand;
        result["cnn_extra_candidates"] = d.cnnExtraCandidates;
        if (d.cnnMatchDiameter) result["cnn_match_diameter"] = true;
        result["soma_crop"] = result["connected"] = false;
    }
    if (d.method == DetectMethod::CellposeSam) {
        result["soma_crop"] = result["connected"] = false;
        result["max_overlap"] = 1.;
        result["npix_norm_min"] = 0.;
    }
    if (usesCellpose(d.method)) {
        result["detector"] = detectMethodName(d.method);
        result["cellpose_image"] = cellposeImageName(d.cellposeImage);
        result["cellpose_model"] = cellpose::modelName;
        result["cellpose_model_file"] = d.cellposeModel;
    }
    if (usesMax(d.method)) {
        result["detector"] = detectMethodName(d.method);
        result["cnn_device"] = cnnDeviceName(d.cnnDevice);
        result["cnn_weights"] = d.cnnWeights;
        if (d.cnnModel != CnnModel::Max10) result["max_model"] = cnnModelId(d.cnnModel);
        if (d.cnnMatchDiameter) result["cnn_match_diameter"] = true;
        result["soma_crop"] = result["connected"] = false;
        result["max_overlap"] = 1.;
        result["npix_norm_min"] = 0.;
        result["npix_norm_max"] = cnn::residual::window * cnn::residual::window;
    }
    return result;
}

static void addScaleMetadata(json& metadata, const DetectOptions& options, const DetectOutput& result) {
    metadata["soma_multiscale"] = options.somaMultiScale;
    if (options.somaMultiScale)
        metadata["soma_scale_candidates"] = {{"smaller", result.scaleCandidates[0]}, {"larger", result.scaleCandidates[1]}};
}

// DetectOptions::cnnMatchDiameter: what both CNN detectors record.
static json matchMetadata(const CnnMatch& m, const char* resampling) {
    return {{"diameter_px", m.diameter}, {"reference_px", cnn::matchReference},
            {"factor_requested", m.requested}, {"factor", m.applied}, {"limits", {cnn::matchLow, cnn::matchHigh}},
            {"clamped", m.clamped}, {"bypass", m.bypass}, {"bypass_tolerance", cnn::matchBypass},
            {"native", m.native}, {"grid", m.grid}, {"resampling", m.bypass ? "none" : resampling}};
}

void addCnnMetadata(json& metadata, const DetectOptions& options, const DetectOutput& result) {
    const auto& run = result.cnn;
    if (usesMax(options.method) && options.cnnModel == CnnModel::Max11RiboBeta) {
        namespace beta = cnn::max11;
        metadata.update({{"detector", detectMethodName(options.method)}, {"max_model", cnnModelId(options.cnnModel)},
            {"cnn_model", beta::modelId}, {"cnn_device", cnnDeviceName(options.cnnDevice)}, {"cnn_backend", run.backend},
            {"cnn_weights", options.cnnWeights}, {"cnn_weights_builtin", run.builtinWeights},
            {"cnn_weights_sha256", run.weightsSha256}, {"cnn_source_sha256", run.sourceSha256}, {"cnn_weights_version", 1},
            {"cnn_precision", "bfloat16 convolutions, float32 normalisation and accumulation"},
            {"cnn_input", "one-second-summaries-26-v1"}, {"channels", beta::channelNames},
            {"views", beta::views}, {"padding", "replicate"}, {"pad", beta::pad}, {"peak", beta::peakSize},
            {"threshold", beta::centerCut}, {"floor", beta::floorCut}, {"window", beta::window},
            {"mask_cut", beta::maskCut}, {"min_area_grid", beta::minArea}, {"min_area", beta::minPixels},
            {"nms", {{"iou", beta::overlapCut}, {"contained", beta::containCut}}},
            {"score", "centre probability x sqrt(mask quality)"},
            {"cnn_scale", run.scale}, {"cnn_grid", run.grid}, {"cnn_scan", run.scan},
            {"cnn_scan_columns", {"magnification", "detections", "summed_score"}},
            {"cnn_scan_threshold", beta::scanCut}, {"cnn_scan_share", beta::share},
            {"lam", "normalized_region_probability"}, {"cnn_peak_count", run.peaks},
            {"before_nms", run.beforeNms}, {"cnn_diagnostics", options.cnnDiagnostics}});
        if (!run.fallback.empty()) metadata["cnn_fallback"] = run.fallback;
        return;
    }
    if (usesMax(options.method)) {
        namespace maxcnn = cnn::residual;
        // (max_model only for another model than Max 1.0, whose metadata stays as it was before there was a choice)
        if (options.cnnModel != CnnModel::Max10) metadata["max_model"] = cnnModelId(options.cnnModel);
        metadata.update({{"detector", detectMethodName(options.method)}, {"cnn_model", maxcnn::modelId},
            {"cnn_device", cnnDeviceName(options.cnnDevice)}, {"cnn_backend", run.backend},
            {"cnn_weights", options.cnnWeights}, {"cnn_weights_builtin", run.builtinWeights},
            {"cnn_weights_sha256", run.weightsSha256},
            {"cnn_source_sha256", run.sourceSha256}, {"cnn_weights_version", 1},
            {"cnn_precision", "bfloat16 tensors, float32 accumulation"},
            {"cnn_input", "one-second-projections-activity-v1"}, {"channels", maxcnn::channelNames},
            {"grid", "standard"}, {"stride", maxcnn::stride}, {"views", maxcnn::directions},
            {"smoothing", {.125, .75, .125}}, {"padding", "replicate"}, {"pad", maxcnn::pad},
            {"peak", maxcnn::peakSize}, {"threshold", .40}, {"window", maxcnn::window},
            {"mask_cut", maxcnn::maskCut}, {"min_area", maxcnn::minArea}, {"nms", maxcnn::nmsPercent / 100.},
            {"lam", "normalized_region_probability"}, {"cnn_peak_count", run.peaks},
            {"before_nms", run.beforeNms}, {"cnn_diagnostics", options.cnnDiagnostics}});
        if (run.brightnessOffset > 0) metadata["cnn_brightness_offset"] = run.brightnessOffset;
        if (run.matched) {
            const auto& m = run.match;
            json match = matchMetadata(m, "one-second bins before the 32 planes, antialiased bilinear");
            // stride, window, peak and min_area above are on the grid. Masks and centres are on the native image.
            match["mask"] = m.bypass ? "none" : "bilinear at native pixel centres, zero outside the region";
            match["min_area_native"] =
                m.bypass ? maxcnn::minArea : maxcnn::NativeGrid(m.native[0], m.native[1], m.grid[0], m.grid[1]).minArea;
            metadata["cnn_match_diameter"] = true;
            metadata["cnn_match"] = match;
        }
        if (!run.fallback.empty()) metadata["cnn_fallback"] = run.fallback;
        return;
    }
    addScaleMetadata(metadata, options, result);
    // (A matched diameter can skip the first supplemental pass.)
    if (!run.scaleBackends[0].empty() || !run.scaleBackends[1].empty()) metadata["cnn_scale_backends"] = run.scaleBackends;
    if (run.matched) {
        const auto& m = run.match;
        json match = matchMetadata(m, "bins before projection, antialiased bilinear");
        if (!m.bypass && options.somaMultiScale) {
            json passes = json::array();
            for (size_t k = 0; k < m.passFactors.size(); ++k)
                passes.push_back({{"factor", m.passFactors[k]}, {"grid", m.passGrids[k]}, {"skipped", m.passSkipped[k]}});
            match["supplemental"] = passes;
        }
        metadata["cnn_match_diameter"] = true;
        metadata["cnn_match"] = match;
    }
    metadata["detector"] = detectMethodName(options.method);
    metadata["cnn_device"] = cnnDeviceName(options.cnnDevice);
    metadata["cnn_backend"] = run.backend;
    metadata["cnn_wand"] = options.cnnWand;
    metadata["cnn_wand_changed"] = run.refined;
    metadata["cnn_extra_candidates"] = options.cnnExtraCandidates;
    if (result.scaleCandidates[0] + result.scaleCandidates[1] > 0 &&
        metadata.contains("classifier") && metadata.value("classifier", std::string{}).empty())
        metadata["cnn_review_model"] = cnn::cell_fit::id;
    if (metadata.value("classifier", std::string{}) == kCnnClassifier) {
        metadata["cnn_classifier_model"] = cnn::cell_fit::id;
        metadata["cnn_classifier_cut"] = cnn::cell_fit::threshold;
    }
    metadata["cnn_model"] = cnn::fit::id;
    metadata["cnn_peak_count"] = run.peaks;
    metadata["cnn_peak_limit_reached"] = false;  // Legacy field for readers of capped results.
    metadata["cnn_counts"] = run.counts;
    if (!run.fallback.empty()) metadata["cnn_fallback"] = run.fallback;
}

void addCellposeMetadata(json& metadata, const DetectOptions& options, const DetectOutput& result) {
    const auto& run = result.cellpose;
    json j = {{"implementation", "neo2p (C++), after cellpose 4.2.1"}, {"model", cellpose::modelName},
              {"model_revision", cellpose::modelRevision}, {"model_sha256", run.modelSha256},
              {"image", cellposeImageName(options.cellposeImage)}, {"backend", run.backend}, {"precision", "float32"},
              {"diameter", "none (the image is not resized)"}, {"flow_threshold", cellpose::flowThreshold},
              {"cellprob_threshold", cellpose::probabilityThreshold}, {"min_size", cellpose::minimumSize},
              {"niter", cellpose::flowSteps}, {"tile", cellpose::tile}, {"tile_overlap", cellpose::tileOverlap},
              {"masks", run.masks}, {"outside_area", run.outside}, {"added", run.added},
              {"network_s", run.networkSeconds}, {"masks_s", run.maskSeconds}};
    if (combinesCellpose(options.method))
        j.update({{"first_detector", detectMethodName(firstDetector(options.method))}, {"first_rois", run.first},
                  {"duplicates", run.duplicates}, {"covered", run.covered},
                  {"rule", {{"order", "the first detector's ROIs, then Cellpose-SAM's masks by label"},
                            {"duplicate_share_of_smaller_mask", cellpose::duplicateShare},
                            {"covered_share_of_mask", cellpose::coveredShare}, {"scores_compared", false}}}});
    metadata["detector"] = detectMethodName(options.method);
    metadata["cellpose"] = std::move(j);
}

std::string cellposeReport(const DetectOptions& options, const CellposeRun& run) {
    char text[512];
    const char* image = options.cellposeImage == CellposeImage::Max ? "max projection" :
                        options.cellposeImage == CellposeImage::Enhanced ? "enhanced mean" : "mean";
    if (combinesCellpose(options.method))
        std::snprintf(text, sizeof text, "Cellpose-SAM (%s image, %s, %.1f s): %d masks, %d the same cells as the %d ROIs of %s, %d inside them, %d added%s",
                      image, run.backend.c_str(), run.networkSeconds + run.maskSeconds, run.masks, run.duplicates, run.first,
                      usesMax(options.method) ? cnnModelName(options.cnnModel) : "Suite2p", run.covered, run.added,
                      run.outside ? (", " + std::to_string(run.outside) + " outside the area").c_str() : "");
    else
        std::snprintf(text, sizeof text, "Cellpose-SAM (%s image, %s, %.1f s): %d masks%s", image, run.backend.c_str(),
                      run.networkSeconds + run.maskSeconds, run.masks,
                      run.outside ? (", " + std::to_string(run.outside) + " outside the area").c_str() : "");
    return text;
}

std::string cnnReport(const CnnRun& run) {
    std::string text = (run.weightsSha256.empty() ? std::string("neoSoma CNN 1.0 Light") : cnnModelName(run.model)) + ", " + run.backend;
    if (!run.fallback.empty()) text += " (GPU unavailable: " + run.fallback + ")";
    if (run.brightnessOffset > 0) text += ", brightness offset +" + std::to_string(run.brightnessOffset);
    if (run.refined) text += ", Wand refined " + std::to_string(run.refined) + " masks";
    if (run.matched) {
        const auto& m = run.match;
        char factor[64];
        std::snprintf(factor, sizeof factor, "%.4g", m.applied);
        if (m.bypass) text += ", diameter matching bypassed (|factor - 1| < 0.05)";
        else text += std::string(", input matched to the diameter x") + factor + (m.clamped ? " (limited)" : "") + ", " +
                     std::to_string(m.grid[0]) + " x " + std::to_string(m.grid[1]) + " px";
    }
    if (run.model == CnnModel::Max11RiboBeta) {
        char factor[64];
        std::snprintf(factor, sizeof factor, "%.4g", run.scale);
        text += run.scale > 0 ? std::string(", magnification x") + factor + " (chosen by the model), " +
                                std::to_string(run.grid[0]) + " x " + std::to_string(run.grid[1]) + " px"
                              : std::string(", nothing found at any magnification");
    }
    text += ", " + std::to_string(run.peaks) + " candidate peaks";
    if (!run.weightsSha256.empty()) text += ", " + std::to_string(run.beforeNms) + " before suppression, " + (run.builtinWeights ? "built-in" : "external") + " weights SHA-256 " + run.weightsSha256;
    return text;
}

void addSomaMetadata(json& metadata, const DetectOptions& options, const DetectOutput& result,
                     const std::vector<uint8_t>& frameRead) {
    addScaleMetadata(metadata, options, result);
    metadata["soma_polarity_used"] = somaPolarityName(result.somaPolarityUsed);
    metadata["soma_wand"] = options.somaWand;
    metadata["soma_wand_grow"] = options.somaWand && options.somaWandGrow;
    metadata["soma_wand_changed"] = result.somaRefined;
    metadata["soma_score_model"] = soma_model::identifier;
    metadata["soma_score_default_cut"] = soma_model::threshold;
    // A joint read may fail because a different plane is missing. An empty array explicitly
    // means every frame in the bins was used. Standalone detection has no frame history.
    if (!frameRead.empty()) {
        const size_t total = metadata.at("bin").get<size_t>() * metadata.at("nbinned").get<size_t>();
        auto& skipped = metadata["soma_excluded_frames"] = json::array();
        for (size_t t = 0; t < total; ++t) if (!frameRead.at(t)) skipped.push_back(t);
    }
}

namespace {

// A pickle (protocol 3) built by hand: only what stat.npy needs.
struct Pickle {
    std::string b;
    void op(char c) { b += c; }
    void u32(uint32_t v) { b.append(reinterpret_cast<const char*>(&v), 4); }
    void global(const char* mod, const char* name) { b += 'c', b += mod, b += '\n', b += name, b += '\n'; }
    void str(const std::string& s) { op('X'), u32(uint32_t(s.size())), b += s; }
    void bytes(const void* p, size_t n) { op('B'), u32(uint32_t(n)), b.append(static_cast<const char*>(p), n); }
    void integer(int64_t v) {
        if (v >= INT32_MIN && v <= INT32_MAX) {
            op('J');
            const int32_t w = int32_t(v);
            b.append(reinterpret_cast<const char*>(&w), 4);
        } else {
            op('\x8a'), b += char(8);
            b.append(reinterpret_cast<const char*>(&v), 8);
        }
    }
    void real(double v) {
        op('G');
        uint64_t u;
        std::memcpy(&u, &v, 8);
        for (int k = 7; k >= 0; --k) b += char((u >> (8 * k)) & 0xFF);  // big-endian
    }
    void boolean(bool v) { op(v ? '\x88' : '\x89'); }
    void jsonValue(const json& v) {
        if (v.is_null()) op('N');
        else if (v.is_boolean()) boolean(v.get<bool>());
        else if (v.is_number_integer()) integer(v.get<int64_t>());
        else if (v.is_number()) real(v.get<double>());
        else if (v.is_string()) str(v.get<std::string>());
        else if (v.is_array()) { op(']'); if (!v.empty()) { op('('); for (const auto& x : v) jsonValue(x); op('e'); } }
        else if (v.is_object()) { op('}'); if (!v.empty()) { op('('); for (auto it = v.begin(); it != v.end(); ++it) { str(it.key()); jsonValue(it.value()); } op('u'); } }
    }
    // numpy.array(numpy.frombuffer(data, descr)): a writable copy
    void array(const void* p, size_t n, const char* descr) {
        global("numpy", "array");
        op('(');
        global("numpy", "frombuffer");
        op('('), bytes(p, n), str(descr), op('t'), op('R');
        op('t'), op('R');
    }
};

template <class T>
std::vector<int64_t> wide(const std::vector<T>& v) {
    return std::vector<int64_t>(v.begin(), v.end());
}

}  // namespace

bool writeOpsNpy(const fs::path& dir, const json& ops, std::string& err, const fs::path& stagedFile) {
    Pickle p;
    p.op('\x80'), p.b += char(3);
    p.global("numpy", "array"), p.op('('), p.op('}'), p.op('(');
    for (auto it = ops.begin(); it != ops.end(); ++it) {
        p.str(it.key());
        if (it.key() == "date_proc" && it.value().is_number_integer()) {
            // datetime.fromtimestamp(...).astimezone(), as suite2p's run_s2p records.
            p.global("builtins", "getattr"), p.op('(');
            p.global("builtins", "getattr"), p.op('('), p.global("datetime", "datetime"), p.str("fromtimestamp"), p.op('t'), p.op('R');
            p.op('('), p.integer(it.value().get<int64_t>()), p.op('t'), p.op('R');
            p.str("astimezone"), p.op('t'), p.op('R'), p.op(')'), p.op('R');
        } else p.jsonValue(it.value());
    }
    for (const char* key : {"meanImg", "meanImgE", "Vcorr", "max_proj"}) {
        std::vector<int64_t> shape;
        std::vector<float> data;
        if (!readNpyAs(dir / fs::u8path(std::string(key) + ".npy"), "<f4", shape, data) || shape.size() != 2)
            return err = std::string("Missing image for ops.npy: ") + key, false;
        p.str(key);
        p.global("builtins", "getattr"), p.op('('), p.array(data.data(), data.size() * sizeof(float), "<f4"), p.str("reshape"), p.op('t'), p.op('R');
        p.op('('), p.integer(shape[0]), p.integer(shape[1]), p.op('t'), p.op('R');
    }
    p.op('u'), p.str("O"), p.op('t'), p.op('R'), p.op('.');
    NpyWriter w;
    if (!w.open(stagedFile.empty()?dir/L"ops.npy":stagedFile, "|O", {}) || !w.write(p.b.data(), p.b.size()) || !w.close())
        return err = "Cannot write ops.npy: " + dir.u8string(), false;
    return true;
}

void shapeStats(std::vector<RoiStat>& stat, double umY, double umX, bool all) {
    std::vector<double> x, y;
    for (RoiStat& s : stat) {
        if (!all && std::isfinite(s.roughness) && std::isfinite(s.solidity)) continue;
        x.assign(s.xpix.begin(), s.xpix.end()), y.assign(s.ypix.begin(), s.ypix.end());
        const shape::ShapeMetrics m = shape::shapeMetrics(x, y, umY, umX);
        s.roughness = m.valid ? m.roughness : std::numeric_limits<double>::quiet_NaN();
        s.solidity = m.valid ? m.solidity : std::numeric_limits<double>::quiet_NaN();
    }
}

bool writeStatNpy(const fs::path& file, const std::vector<RoiStat>& stat, std::string& err) {
    Pickle p;
    p.op('\x80'), p.b += char(3);
    p.global("numpy", "array");
    p.op('(');
    p.op(']');
    if (!stat.empty()) p.op('(');
    for (const RoiStat& s : stat) {
        p.op('}'), p.op('(');
        const std::vector<int64_t> y = wide(s.ypix), x = wide(s.xpix);
        p.str("ypix"), p.array(y.data(), y.size() * 8, "<i8");
        p.str("xpix"), p.array(x.data(), x.size() * 8, "<i8");
        p.str("lam"), p.array(s.lam.data(), s.lam.size() * 4, "<f4");
        p.str("med"), p.op(']'), p.op('('), p.integer(s.med[0]), p.integer(s.med[1]), p.op('e');
        if (core::finiteBits(s.residualScore)) {
            p.str("residual_center"), p.op(']'), p.op('('), p.real(s.residualCenter[0]), p.real(s.residualCenter[1]), p.op('e');
            p.str("residual_score"), p.real(s.residualScore);
        }
        p.str("footprint"), p.real(s.footprint);
        p.str("npix"), p.integer(s.npix);
        p.str("soma_crop"), p.array(s.somaCrop.data(), s.somaCrop.size(), "|b1");
        p.str("npix_soma"), p.integer(s.npixSoma);
        p.str("mrs"), p.real(s.mrs);
        p.str("mrs0"), p.real(s.mrs0);
        p.str("compact"), p.real(s.compact);
        p.str("radius"), p.real(s.radius);
        p.str("aspect_ratio"), p.real(s.aspectRatio);
        p.str("npix_norm"), p.real(s.npixNorm);
        p.str("npix_norm_no_crop"), p.real(s.npixNormNoCrop);
        p.str("overlap"), p.array(s.overlap.data(), s.overlap.size(), "|b1");
        p.str("snr"), p.real(s.snr);
        p.str("skew"), p.real(s.skew);
        p.str("std"), p.real(s.std);
        p.str("roughness"), p.real(s.roughness);
        p.str("solidity"), p.real(s.solidity);
        if (!s.detectedBy.empty()) p.str("detected_by"), p.str(s.detectedBy);
        p.op('u');
    }
    if (!stat.empty()) p.op('e');
    p.str("O");
    p.op('t'), p.op('R');
    p.op('.');
    NpyWriter w;
    if (!w.open(file, "|O", {int64_t(stat.size())}) || !w.write(p.b.data(), p.b.size()) || !w.close())
        return err = "Cannot write: " + file.u8string(), false;
    return true;
}

bool writeStatJson(const fs::path& file, const std::vector<RoiStat>& stat, std::string& err) {
    json a = json::array();
    for (const RoiStat& s : stat) {
        json soma = json::array(), ov = json::array();
        for (uint8_t v : s.somaCrop) soma.push_back(bool(v));
        for (uint8_t v : s.overlap) ov.push_back(bool(v));
        a.push_back({{"ypix", s.ypix},
                     {"xpix", s.xpix},
                     {"lam", s.lam},
                     {"med", {s.med[0], s.med[1]}},
                     {"footprint", s.footprint},
                     {"npix", s.npix},
                     {"soma_crop", soma},
                     {"npix_soma", s.npixSoma},
                     {"mrs", s.mrs},
                     {"mrs0", s.mrs0},
                     {"compact", s.compact},
                     {"radius", s.radius},
                     {"aspect_ratio", s.aspectRatio},
                     {"npix_norm", s.npixNorm},
                     {"npix_norm_no_crop", s.npixNormNoCrop},
                     {"overlap", ov},
                     {"snr", s.snr},
                     {"skew", s.skew},
                     {"std", s.std},
                     {"roughness", s.roughness},
                     {"solidity", s.solidity},
                     {"manual", s.manual}});
        if (!s.type.empty()) a.back()["type"] = s.type;  // 
        if (s.somaDiameterOffset) a.back()["soma_diameter_offset_pct"] = s.somaDiameterOffset;
        if (!s.detectedBy.empty()) a.back()["detected_by"] = s.detectedBy;
        if (!s.somaOutlineExtra.empty()) a.back()["soma_outline_extra"] = s.somaOutlineExtra;
        if (core::finiteBits(s.cnnScore) && s.cnnScore >= 0 && s.cnnScore <= 1) a.back()["cnn_score"] = s.cnnScore;
        if (core::finiteBits(s.residualScore)) {
            a.back()["residual_center"] = s.residualCenter;
            a.back()["residual_score"] = s.residualScore;
        }
        if (core::finiteBits(s.somaScore) && s.somaScore >= 0 && s.somaScore <= 1) a.back()["soma_score"] = s.somaScore;
        if (core::finiteBits(s.somaMotionR2) && s.somaMotionR2 >= 0 && s.somaMotionR2 <= 1)
            a.back()["soma_motion_r2"] = s.somaMotionR2;
    }
    if(!checkRunFile(file,err))return false;
    std::ofstream o(ioPath(file), std::ios::binary | std::ios::trunc);
    o << a.dump() << "\n";
    o.close();  // its last bytes written and closed before it is said done (a review: saveTypes renames it over the old one)
    if (!o) return err = "Cannot write: " + file.u8string(), false;
    return true;
}

bool readStatJson(const fs::path& file, std::vector<RoiStat>& stat, std::string& err) {
    std::ifstream in(ioPath(file), std::ios::binary);
    if (!in) return err = "Cannot read: " + file.u8string(), false;
    try {
        const json a = json::parse(in);
        stat.clear();
        for (const json& q : a) {
            RoiStat s;
            s.ypix = q.at("ypix").get<std::vector<int>>(), s.xpix = q.at("xpix").get<std::vector<int>>();
            s.lam = q.at("lam").get<std::vector<float>>();
            if (s.ypix.size() != s.xpix.size() || s.lam.size() != s.ypix.size()) return err = "stat: ypix / xpix / lam differ in length", false;
            if (q.contains("med")) s.med[0] = int(q["med"][0].get<double>()), s.med[1] = int(q["med"][1].get<double>());
            // A number, or NaN where it is null (2026-11-01: a NaN statistic written as null made the plane unreadable).
            const auto num = [&](const char* key, double def) {
                if (!q.contains(key)) return def;
                return q[key].is_number() ? q[key].get<double>() : std::numeric_limits<double>::quiet_NaN();
            };
            s.footprint = num("footprint", 0.0);
            s.npix = q.value("npix", int(s.ypix.size()));
            s.npixSoma = q.value("npix_soma", s.npix);
            s.mrs = num("mrs", 0.0), s.mrs0 = num("mrs0", 0.0), s.compact = num("compact", 0.0);
            s.radius = num("radius", 0.0), s.aspectRatio = num("aspect_ratio", 0.0);
            s.npixNorm = float(num("npix_norm", 0.0)), s.npixNormNoCrop = float(num("npix_norm_no_crop", 0.0));
            s.snr = float(num("snr", 0.0)), s.skew = float(num("skew", 0.0)), s.std = float(num("std", 0.0));
            s.manual = q.value("manual", false);
            if (!s.manual && q.contains("soma_diameter_offset_pct")) {
                const auto& pct = q.at("soma_diameter_offset_pct");
                if (pct != 0 && pct != -15 && pct != 15) return err = "stat: invalid soma_diameter_offset_pct", false;
                s.somaDiameterOffset = pct.get<int>();
            }
            if (q.contains("soma_outline_extra")) q.at("soma_outline_extra").get_to(s.somaOutlineExtra);
            s.cnnScore = num("cnn_score", std::numeric_limits<double>::quiet_NaN());
            if (q.contains("residual_score") || q.contains("residual_center")) {
                s.residualScore = q.at("residual_score").get<double>();
                const auto& center = q.at("residual_center");
                if (!center.is_array() || center.size() != 2 || !core::finiteBits(s.residualScore) ||
                    s.residualScore < 0 || s.residualScore > 1)
                    return err = "stat: invalid Max centre or score", false;
                center.get_to(s.residualCenter);
                // (y, x) of the pixels' centres: the image begins at -0.5. A matched diameter has centres below 0.
                for (double v : s.residualCenter)
                    if (!core::finiteBits(v) || v < -.5) return err = "stat: invalid Max centre", false;
            }
            s.somaScore = num("soma_score", std::numeric_limits<double>::quiet_NaN());
            s.somaMotionR2 = num("soma_motion_r2", std::numeric_limits<double>::quiet_NaN());
            if (q.contains("type") && q["type"].is_string()) s.type = q["type"].get<std::string>();
            if (q.contains("detected_by") && q["detected_by"].is_string()) s.detectedBy = q["detected_by"].get<std::string>();
            for (auto [key, v] : {std::pair<const char*, double*>{"roughness", &s.roughness}, {"solidity", &s.solidity}})
                if (q.contains(key) && q[key].is_number()) *v = q[key].get<double>();  // null (NaN) or missing: not computed
            if (q.contains("soma_crop"))
                for (const json& v : q["soma_crop"]) s.somaCrop.push_back(uint8_t(v.get<bool>()));
            if (q.contains("overlap"))
                for (const json& v : q["overlap"]) s.overlap.push_back(uint8_t(v.get<bool>()));
            if (s.overlap.size() != s.ypix.size()) s.overlap.assign(s.ypix.size(), 0);
            if (s.somaCrop.size() != s.ypix.size()) s.somaCrop.assign(s.ypix.size(), 1);
            stat.push_back(std::move(s));
        }
        return true;
    } catch (const std::exception& e) {
        return err = "Cannot read: " + file.u8string() + ": " + e.what(), false;
    }
}

}  // namespace neo2p
