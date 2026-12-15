// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
#pragma once

#include "detect.h"

namespace neo2p {

// Complete neoSoma detector used by both the pipeline and Auto-optimize. One search can
// try multiple thresholds without recomputing projections or transient energy.
class SomaSearch {
public:
    // Threshold trials need scores only when the neoSoma classifier is part of the objective.
    enum class Output { Masks, Scored, Full };
    bool prepare(const std::vector<float>& movie, int nb, int ch, int cw, const DetectOptions& o, std::string& err,
                 const std::atomic<bool>* cancel = nullptr);
    // Pass the same movie used in prepare(). Only the sensitivity can change between trials.
    bool detect(const std::vector<float>& movie, int y0, int x0, int h, int w, double threshold, DetectOutput& out,
                std::string& err, const std::atomic<bool>* cancel = nullptr, Output output = Output::Full) const;

private:
    struct Maps;
    std::shared_ptr<const Maps> maps_;
};

} // namespace neo2p
