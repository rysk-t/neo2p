// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// Where a GUI's window opens: the primary display's work area's full height (the
// display less the taskbar; before: 90 % of the display, too short on the rig), or the height given
// (at most that); centred vertically; the width as given, at most the work area's. The primary
// display, not the SLM or the DMD that the rig PC also drives as displays.
#pragma once

#include <windows.h>

#include <algorithm>

namespace neo2p::ui {

inline RECT defaultWindowRect(int width, int height = 0) {
    MONITORINFO mi{};
    mi.cbSize = sizeof(mi);
    GetMonitorInfoW(MonitorFromPoint(POINT{0, 0}, MONITOR_DEFAULTTOPRIMARY), &mi);
    const RECT& work = mi.rcWork;
    const int workW = work.right - work.left, workH = work.bottom - work.top;
    const int h = height > 0 ? std::min(workH, height) : workH;
    const int w = std::min(workW, width);
    const int x = work.left + std::min(80, std::max(0, workW - w));
    const int y = work.top + (workH - h) / 2;
    return RECT{x, y, x + w, y + h};
}

}  // namespace neo2p::ui
