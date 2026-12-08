// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The hover tooltips' language (the owner, 2026-11-27): everything the window shows is English; a tooltip alone is
// English or Japanese, chosen with the EN / JP button in each window's header (app_version.h's languageButton). English
// at first; the choice is kept as "language" ("en" / "ja") in ~/.neo2p/neo2p-view.json (gui_settings.h) and read at the
// next start. No file is needed. (The earlier viewer: its own ui.yml, Japanese by default, no button.)
#pragma once

#include <string>

namespace neo2p::core::gui {

// The language in use: the settings file's at first (English without one), then as set.
bool japaneseTooltips();
// Changes it from now on (every tooltip asks each time it is drawn) and keeps it in the settings file.
void setJapaneseTooltips(bool japanese);

// Selects the localized string for a tooltip (`ja` when `japanese` is true and non-empty, else `en`).
inline const char* pickText(bool japanese, const char* en, const char* ja) {
    return (japanese && ja && *ja) ? ja : (en ? en : "");
}

// The tooltip text in the language chosen (`ja` when Japanese is chosen and `ja` is non-empty).
inline std::string tipText(const std::string& en, const std::string& ja) {
    return japaneseTooltips() && !ja.empty() ? ja : en;
}

}  // namespace neo2p::core::gui
