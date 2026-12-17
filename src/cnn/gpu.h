// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#pragma once
#include "cnn/network.h"

namespace neo2p::cnn {
// Null with a reason when no OpenCL GPU is usable. CPU mode never loads a driver.
std::unique_ptr<Backend> gpu(std::string& reason, const std::string& deviceFilter = {});
}  // namespace neo2p::cnn
