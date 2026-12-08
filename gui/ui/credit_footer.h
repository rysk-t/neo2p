// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The footer of every window: the name.
#pragma once

#include <algorithm>

#include "imgui.h"
#include "imgui_internal.h"  // BeginViewportSideBar

namespace neo2p::ui {

constexpr const char* kRepositoryUrl = "https://github.com/rysk-t/neo2p";

// A one-line bar along the bottom of the main viewport. Call it before the other windows: it takes
// its height off the viewport's work area, so windows laid out on WorkPos / WorkSize end above it.
inline void creditFooter(float scale) {
    const float padY = 2 * scale;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(ImGui::GetStyle().WindowPadding.x, padY));
    const float h = ImGui::GetTextLineHeight() + 2 * padY;
    if (ImGui::BeginViewportSideBar("##creditFooter", ImGui::GetMainViewport(), ImGuiDir_Down, h,
                                    ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse |
                                        ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                                        ImGuiWindowFlags_NoNav)) {
        const ImVec2 a = ImGui::GetWindowPos();
        ImGui::GetWindowDrawList()->AddLine(a, ImVec2(a.x + ImGui::GetWindowWidth(), a.y), ImGui::GetColorU32(ImGuiCol_Separator));
        // The name alone, small: "neo" in the text's colour, "2p" in the accent, as the logo.
        const float w = ImGui::CalcTextSize("neo2p").x;
        ImGui::SetCursorPosX(std::max(ImGui::GetCursorPosX(), (ImGui::GetWindowWidth() - w) * 0.5f));
        ImGui::TextUnformatted("neo");
        ImGui::SameLine(0, 0);
        ImGui::TextColored(ImGui::GetStyle().Colors[ImGuiCol_CheckMark], "2p");
    }
    ImGui::End();
    ImGui::PopStyleVar();
}

}  // namespace neo2p::ui
