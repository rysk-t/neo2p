// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The themes the settings file can name (ui_theme.h). Apart from ui_theme.h so that its reader (gui_settings.cpp),
// which does not use ImGui, can check the name.
#pragma once

namespace neo2p::ui {

inline constexpr const char* kThemes[] = {"grey_red", "light", "classic", "slate", "night"};

}  // namespace neo2p::ui
