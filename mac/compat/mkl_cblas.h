// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// Intel MKL's CBLAS on macOS: Apple's Accelerate provides the same cblas_* functions and enums (the viewer's
// suite2p port uses cblas_dgemm / cblas_dsyrk / cblas_ssyrk with the same signatures).
#pragma once
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
