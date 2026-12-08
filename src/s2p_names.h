// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The names the window's extraction code (s2p_run, s2p_post, s2p_select, s2p_view; gui/s2p_gui.cpp, s2p_post_gui.cpp)
// is written with. It came from the earlier viewer, where the suite2p port is in namespace s2p; in neo2p the same code is
// in namespace neo2p (detect.h, extract.h, cells.h, stat_io.h, npy.h, cell_size.h, shape.h) with its arithmetic in
// neo2p::s2p (s2p_math.h). So that those files stay as they were there (and there is one copy of the port), s2p::
// here means neo2p's: s2p::RoiStat is neo2p::RoiStat, s2p::math is neo2p::s2p. What these files add (s2p::Source,
// s2p::RunOptions, s2p::run, s2p::post, s2p::curation) is in namespace s2p itself, apart from pipeline.h's neo2p::RunOptions
// and neo2p::runPipeline, which the console tool uses.
#pragma once

#include "cell_size.h"
#include "cells.h"
#include "detect.h"
#include "extract.h"
#include "npy.h"
#include "s2p_math.h"
#include "shape.h"
#include "stat_io.h"

namespace s2p {
using namespace neo2p;
namespace math = neo2p::s2p;
}  // namespace s2p
