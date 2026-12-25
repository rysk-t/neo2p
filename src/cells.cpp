// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
// Writes the files suite2p 1.1 writes (F.npy, stat.npy, ...); the computations are the suite2p port in detect.* and extract.*.

#include "cells.h"
#include "cnn/classifier.h"
#include "cellpose/detector.h"
#include "cnn/cell_fit.h"
#include "finite_bits.h"

#include <algorithm>
#include <chrono>

#include "npy.h"
#include "run_path.h"
#include "stat_io.h"
#include "text.h"

namespace neo2p {

namespace fs = std::filesystem;
using neo2p::core::vproc::detail::fmt;

bool cellsAndSave(std::vector<RoiStat>& stat, int Ly, int Lx, int T, const FrameSource& frame, const ExtractOptions& o,
                  const std::string& classifier, const fs::path& outDir, CellsOutput& out, std::string& report, std::string& err,
                  const std::atomic<bool>* cancel, const TraceExtractor& alternate, TraceProgress* progress) {
    out = CellsOutput{};
    for(const auto* f:{L"F.npy",L"Fneu.npy",L"spks.npy",L"stat.npy",L"stat.json",L"iscell.npy"})
        if(!checkRunFile(outDir/f,err))return false;
    Classifier cls;
    const bool cnnCells = classifier == kCnnClassifier;
    if (cnnCells) {
        if (!cnn::validCandidates(stat, err)) return false;
    } else if (!classifier.empty() && !cls.load(classifier, err, false)) return false;
    if (cls.usesSoma)
        for (const auto& roi : stat)
            if (!core::finiteBits(roi.somaScore) || roi.somaScore < 0 || roi.somaScore > 1)
                return err = "The neoSoma classifier needs scores from a new neoSoma detection", false;
    const auto at = [&](TraceProgress::Step step) { if (progress) progress->step = step; };
    const FrameSource counted = [&](int t, float* buf) {
        const bool there = frame(t, buf);
        ++progress->frames;
        return there;
    };
    if (progress) progress->readFrames(T);
    const auto t0 = std::chrono::steady_clock::now();
    Masks m;
    createMasks(stat, Ly, Lx, o, m);
    if(alternate){if(!alternate(m,out.F,out.Fneu,err))return false;}
    else extractTraces(m, T, size_t(Ly) * Lx, progress ? counted : frame, o.threads, out.F, out.Fneu);
    if (cancel && cancel->load()) return err = "Canceled", false;
    const auto t1 = std::chrono::steady_clock::now();
    const int n = int(stat.size());
    at(TraceProgress::Deconvolution);
    out.spks = deconvolveTraces(out.F, out.Fneu, T, o, stat);
    const auto t2 = std::chrono::steady_clock::now();
    at(TraceProgress::Classifier);
    if (cnnCells) {
        if (!cnn::classifyCells(stat, out.F, out.Fneu, T, out.iscell, err)) return false;
        report += fmt("neoSoma CNN 1.0 Light classifier %s, cut %.2f\n", cnn::cell_fit::id, cnn::cell_fit::threshold);
    } else if (!classifier.empty()) out.iscell = cls.run(stat);
    // A ROI that Cellpose-SAM found is a cell by its shape: the classifier, which judges by the activity, does not
    // take it away. Its probability stays where it is the classifier's of a ROI of the other detector (found by
    // both), and is unknown for a mask of Cellpose-SAM alone.
    if (!out.iscell.empty()) {
        int kept = 0;
        for (size_t i = 0; i < stat.size(); ++i) {
            if (!cellpose::foundByCellpose(stat[i])) continue;
            kept += !(out.iscell[2 * i] > 0);
            out.iscell[2 * i] = 1.;
            if (stat[i].detectedBy == cellpose::detectorName) out.iscell[2 * i + 1] = std::numeric_limits<double>::quiet_NaN();
        }
        if (kept) report += fmt("Cellpose-SAM: %d ROIs kept as cells against the classifier\n", kept);
    }
    const auto extra = std::count_if(stat.begin(), stat.end(), [](const RoiStat& r) { return r.somaDiameterOffset != 0; });
    if (extra) {
        // A new diameter is a suggestion for review. Give it a priority, but
        // never promote it just because a classifier exceeds its usual cut.
        if (out.iscell.empty()) {
            const double unknown = std::numeric_limits<double>::quiet_NaN();
            out.iscell.assign(2 * stat.size(), unknown);
            std::string unused;
            if (cnn::validCandidates(stat, unused)) {
                if (!cnn::classifyCells(stat, out.F, out.Fneu, T, out.iscell, err)) return false;
                report += fmt("neoSoma CNN 1.0 Light review scores %s for additional diameters only\n", cnn::cell_fit::id);
            } else {
                for (size_t i = 0; i < stat.size(); ++i) out.iscell[2 * i + 1] = stat[i].somaScore;
            }
            for (size_t i = 0; i < stat.size(); ++i) {
                if (stat[i].somaDiameterOffset) continue;
                out.iscell[2 * i] = 1.;
                out.iscell[2 * i + 1] = unknown;
            }
        }
        for (size_t i = 0; i < stat.size(); ++i)
            if (stat[i].somaDiameterOffset) out.iscell[2 * i] = 0.;
        report += fmt("Additional soma diameter candidates: %d (initially Not a cell)\n", int(extra));
    }
    out.extractSeconds = std::chrono::duration<double>(t1 - t0).count(), out.deconvSeconds = std::chrono::duration<double>(t2 - t1).count();
    at(TraceProgress::Writing);
    std::error_code ec;
    fs::create_directories(ioPath(outDir,48), ec);
    if(ec)return err="Cannot create cell output directory: "+outDir.u8string(),false;
    bool ok = writeNpy(outDir / L"F.npy", "<f4", {n, T}, out.F) && writeNpy(outDir / L"Fneu.npy", "<f4", {n, T}, out.Fneu) &&
              writeNpy(outDir / L"spks.npy", "<f4", {n, T}, out.spks) && writeStatNpy(outDir / L"stat.npy", stat, err) &&
              writeStatJson(outDir / L"stat.json", stat, err);
    if (ok && !out.iscell.empty()) ok = writeNpy(outDir / L"iscell.npy", "<f8", {n, 2}, out.iscell);
    if (!ok) return err.empty() ? (err = "Cannot write: " + outDir.u8string(), false) : false;
    int cells = 0;
    for (size_t r = 0; r < out.iscell.size(); r += 2) cells += out.iscell[r] > 0;
    report += fmt("%d ROIs%s, extraction %.1f s, deconvolution %.1f s\n", n, out.iscell.empty() ? " (no classifier)" : fmt(", %d cells", cells).c_str(),
                  out.extractSeconds, out.deconvSeconds);
    return true;
}

}  // namespace neo2p
