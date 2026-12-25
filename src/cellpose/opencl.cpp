// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "cellpose/network.h"

namespace neo2p::cellpose {
std::unique_ptr<Engine> graphics(const Model&, std::string& reason) {
    reason = "not implemented";
    return {};
}
}  // namespace neo2p::cellpose
