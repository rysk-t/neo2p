// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).


#pragma once

namespace neo2p::cnn::residual {

// Binary32 primitives matching the precision of the standard-grid inference.
// inverseRoot is called only for finite positive running_variance + epsilon.
float inverseRoot(float x);
float probability(float logit);

}  // namespace neo2p::cnn::residual
