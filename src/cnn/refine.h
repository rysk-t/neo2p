// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#pragma once
#include "cnn/network.h"

namespace neo2p::cnn {

// After selection and before conversion to weighted ROIs. Reject conflicts across
// the entire batch, including simultaneous moves into an unoccupied pixel.
// Only the first options.maxRois masks are updated and counted.
// Returns the number of updated masks or -1 on cancellation.
int refine(const Image& image, std::vector<Proposal>& selected, const DetectOptions& options,
           ThreadPool& pool, Cancel cancel);

}  // namespace neo2p::cnn
