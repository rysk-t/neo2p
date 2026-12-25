// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
// Writes the files suite2p 1.1 writes (F.npy, stat.npy, ...); the computations are the suite2p port in detect.* and extract.*.

// Stage 3 from the ROIs on: masks, traces, statistics, baseline, OASIS, the classifier, and the files suite2p writes
// (F.npy, Fneu.npy, spks.npy, iscell.npy, stat.npy; and stat.json). Used by neo2p --run after the detection, and by
// --extract on a movie already registered (suite2p's data.bin or a .npy).
#pragma once

#include <atomic>
#include <filesystem>
#include <string>
#include <vector>

#include "detect.h"
#include "extract.h"

namespace neo2p {

struct CellsOutput {
    std::vector<float> F, Fneu, spks;
    std::vector<double> iscell;  // n x 2 (empty without a classifier or supplemental candidates)
    double extractSeconds = 0, deconvSeconds = 0;
};
// Where cellsAndSave is, for a progress bar: the frames read, counted by the threads that read them, then the name of
// each step after them (short ones: 0.6 s of deconvolution for 1229 ROIs x 61750 frames, 2026-12-23).
struct TraceProgress {
    enum Step { None, Frames, Deconvolution, Classifier, Writing };
    std::atomic<Step> step{None};
    std::atomic<int> frames{0}, total{0};  // step Frames: how many of the recording's
    void readFrames(int T) { frames = 0, total = T, step = Frames; }
};
// Optional trace provider for a raw-coordinate extraction; all downstream
// statistics, baseline, deconvolution and classifier stay on the same path.
using TraceExtractor=std::function<bool(const Masks&,std::vector<float>&,std::vector<float>&,std::string&)>;

// stat (Ly x Lx image; roi_stats done) through to the files in outDir. classifier: tools/suite2p_classifier.py's json
// ("": iscell.npy written only if there are review candidates). report gets a line.
// cancel (may be null): looked at once the traces are read (the frame source should give none when it is set);
// set, it returns false with err "Canceled" before anything is written.
// progress (may be null): its step set as it goes, frame's calls counted; alternate counts its own frames.
bool cellsAndSave(std::vector<RoiStat>& stat, int Ly, int Lx, int T, const FrameSource& frame, const ExtractOptions& o,
                  const std::string& classifier, const std::filesystem::path& outDir, CellsOutput& out, std::string& report,
                  std::string& err, const std::atomic<bool>* cancel = nullptr, const TraceExtractor& alternate = {},
                  TraceProgress* progress = nullptr);

}  // namespace neo2p
