// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "ui_language.h"

#include <atomic>

#include "error_log.h"
#include "gui_settings.h"

namespace neo2p::core::gui {

namespace {
std::atomic<int> g_japanese{-1};  // -1: not read yet
}

bool japaneseTooltips() {
    int v = g_japanese.load();
    if (v < 0) {
        v = guiSettings().japaneseTooltips == 1 ? 1 : 0;  // not said: English
        g_japanese = v;
    }
    return v == 1;
}

void setJapaneseTooltips(bool japanese) {
    g_japanese = japanese ? 1 : 0;
    std::string err;
    if (!saveGuiLanguage(japanese, err)) errorlog::write("neo2p-view", "ERROR tooltip language not kept: " + err);
}

}  // namespace neo2p::core::gui
