// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The program's name and build (CMakeLists.txt: NEO2P_VIEW_VERSION) for every GUI (the version
// on every main GUI, where a screenshot keeps it, and surely in the log):
//   - setAppVersion() before gui::run (or the program's own window): one line in the log at start;
//   - gui::run (Windows; not gui_metal.mm) puts it in the window's title, also in screen captures of the whole window;
//   - versionLabel() draws it as small grey text inside the window, beside the camera button, so that the
//     app's own screenshot (the window's inside only) shows it too.
// Header only, as gui_dx11.cpp and gui_metal.mm share it.
#pragma once

#include <algorithm>
#include <string>

#include "error_log.h"
#include "imgui.h"
#include "ui_language.h"

namespace neo2p::core::gui {

struct AppVersion {
    std::string app;      // "neo2p-view"
    std::string version;  // "v0.9.0" (with "-dirty" for uncommitted changes)
    std::string commit;   // "4c697fd"
    bool dirty = false;
    std::string note;     // how it was built (CMakeLists.txt: NEO2P_BUILD_NOTE): "own build", "internal, MKL", ...; "" the download
    // "neo2p-view v0.9.0 (4c697fd)", " (own build)" after it when there is a note; empty before setAppVersion().
    std::string text() const { return app.empty() ? std::string() : app + " " + version + " (" + commit + ")" + (note.empty() ? "" : " (" + note + ")"); }
    // What versionLabel() shows: the version, and the note
    std::string label() const { return version + (note.empty() ? "" : " (" + note + ")"); }
};

inline AppVersion& appVersion() {
    static AppVersion v;
    return v;
}

// Kept for the title and versionLabel(), and written to the log (~/.neo2p/<logSource or app>_YYYYMMDD.txt).
inline void setAppVersion(const char* app, const char* version, const char* commit, bool dirty, const char* logSource = nullptr, const char* note = "") {
    AppVersion& v = appVersion();
    v.app = app, v.version = version, v.commit = commit, v.dirty = dirty, v.note = note ? note : "";
    errorlog::write(logSource ? logSource : v.app, v.text() + " started" + (dirty ? " (built with uncommitted changes)" : ""));
}

// The width versionLabel() takes (0 before setAppVersion()).
inline float versionLabelWidth() {
    const AppVersion& v = appVersion();
    return v.version.empty() ? 0.f : ImGui::CalcTextSize(v.label().c_str()).x;
}

// The EN / JP button's width (languageButton).
inline float languageButtonWidth() {
    return std::max(ImGui::CalcTextSize("EN").x, ImGui::CalcTextSize("JP").x) + 2 * ImGui::GetStyle().FramePadding.x;
}

// The tooltips' language (the owner, 2026-11-27: the window is English, only the tooltips are English or Japanese, chosen
// with an EN / JP button in the header): the button shows the language in use, a click changes to the other at once
// and keeps it for the next start (ui_language.h).
inline void languageButton() {
    const bool ja = japaneseTooltips();
    if (ImGui::Button(ja ? "JP##tiplang" : "EN##tiplang", ImVec2(languageButtonWidth(), 0))) setJapaneseTooltips(!ja);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("%s", pickText(ja, "Tooltip language: English. Click for Japanese (the labels stay English)",
                                         "説明 (ツールチップ) の言語: 日本語。クリックで英語にする (ラベルは英語のまま)"));
}

// versionLabel() (the version and the EN / JP button) and the gap after it, to leave before a camera at a line's right end.
inline float versionLabelSpace() {
    const float w = versionLabelWidth();
    return (w > 0 ? w + ImGui::GetStyle().ItemSpacing.x : 0.f) + languageButtonWidth() + ImGui::GetStyle().ItemSpacing.x;
}

// The version as small grey text on the current line (none before setAppVersion()), the program and commit in its
// tooltip; then the EN / JP button.
inline void versionLabel() {
    const AppVersion& v = appVersion();
    if (!v.version.empty()) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextDisabled("%s", v.label().c_str());
    if (ImGui::IsItemHovered()) {
        const bool own = v.note.find("own build") != std::string::npos, mkl = v.note.find("MKL") != std::string::npos;
        const std::string en = std::string(own ? "\nBuilt here (build.bat / build.sh), not by the download's scripts" : "\nBuilt by the download's scripts") +
                               (mkl ? "\nWith Intel MKL: not to be given to others (its license does not go with the GPL; NOTICE.md)" : "");
        const std::string ja = std::string(own ? "\n自前のビルド (build.bat / build.sh)。配布用のスクリプトで作ったものではない" : "\n配布用のスクリプトで作ったもの") +
                               (mkl ? "\nIntel MKL 入り: ほかの人に渡さない (MKL のライセンスは GPL と合わない。NOTICE.md)" : "");
        ImGui::SetTooltip("%s", tipText(v.app + " " + v.version + "\ncommit " + v.commit + (v.dirty ? " (uncommitted changes)" : "") + en +
                                            "\nAlso in the window's title and in the log at start (~/.neo2p)",
                                        v.app + " " + v.version + "\ncommit " + v.commit + (v.dirty ? " (コミットしていない変更あり)" : "") + ja +
                                            "\nウィンドウのタイトルと、起動時のログ (~/.neo2p) にも残す")
                                    .c_str());
    }
        ImGui::SameLine();
    }
    languageButton();
}

}  // namespace neo2p::core::gui
