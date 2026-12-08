// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The colours every GUI uses, chosen in the settings file only (gui_settings.h; no switch on screen). neo2p-view's default is slate:
//   grey_red  (the default) text boxes, buttons and headers grey, a red accent where something is hovered,
//             pressed, chosen or checked
//   light     ImGui's light style
//   classic   ImGui's classic style
//   slate     blue-grey slate with a teal accent
//   night     for a darkened room: near-black, warm dim text, an amber accent (easy on dark-adapted eyes)
// The buttons coloured for what they mean (Live, Snap, the shutter's state, Run Acquisition) and the warning
// texts keep their own in every theme. The corners are slightly rounded in all of them.
#pragma once

#include <string>

#include "imgui.h"
#include "ui_theme_names.h"  // kThemes

namespace neo2p::ui {

// A dark theme: neutral or tinted backgrounds and one accent.
struct ThemePalette {
    ImVec4 window, popup, border, frame, frameHovered, frameActive, button, buttonHovered, header, title, titleActive;
    ImVec4 tab, tabDimmed, tabSelected, tabDimmedSelected, separator, resizeGrip, text, textDisabled, accent;
};

inline void applyPalette(ImGuiStyle& s, const ThemePalette& p) {
    ImGui::StyleColorsDark(&s);
    auto accent = [&](float a) { return ImVec4(p.accent.x, p.accent.y, p.accent.z, a); };
    ImVec4* c = s.Colors;
    c[ImGuiCol_Text] = p.text;
    c[ImGuiCol_TextDisabled] = p.textDisabled;
    c[ImGuiCol_WindowBg] = p.window;
    c[ImGuiCol_ChildBg] = ImVec4(0, 0, 0, 0);
    c[ImGuiCol_PopupBg] = p.popup;
    c[ImGuiCol_Border] = p.border;
    c[ImGuiCol_FrameBg] = p.frame;  // text boxes, check boxes, sliders, combos
    c[ImGuiCol_FrameBgHovered] = p.frameHovered;
    c[ImGuiCol_FrameBgActive] = p.frameActive;
    c[ImGuiCol_TitleBg] = p.title;
    c[ImGuiCol_TitleBgActive] = p.titleActive;
    c[ImGuiCol_TitleBgCollapsed] = ImVec4(p.window.x, p.window.y, p.window.z, 0.75f);
    c[ImGuiCol_MenuBarBg] = p.title;
    c[ImGuiCol_CheckMark] = p.accent;
    c[ImGuiCol_SliderGrab] = accent(0.85f);
    c[ImGuiCol_SliderGrabActive] = p.accent;
    c[ImGuiCol_Button] = p.button;
    c[ImGuiCol_ButtonHovered] = p.buttonHovered;
    c[ImGuiCol_ButtonActive] = p.accent;
    c[ImGuiCol_Header] = p.header;  // selectables, tree nodes, a toggled button's "open"
    c[ImGuiCol_HeaderHovered] = accent(0.80f);
    c[ImGuiCol_HeaderActive] = p.accent;
    c[ImGuiCol_Separator] = p.separator;
    c[ImGuiCol_SeparatorHovered] = accent(0.78f);
    c[ImGuiCol_SeparatorActive] = p.accent;
    c[ImGuiCol_ResizeGrip] = p.resizeGrip;
    c[ImGuiCol_ResizeGripHovered] = accent(0.67f);
    c[ImGuiCol_ResizeGripActive] = accent(0.95f);
    c[ImGuiCol_Tab] = p.tab;
    c[ImGuiCol_TabHovered] = accent(0.80f);
    c[ImGuiCol_TabSelected] = p.tabSelected;
    c[ImGuiCol_TabSelectedOverline] = p.accent;
    c[ImGuiCol_TabDimmed] = p.tabDimmed;
    c[ImGuiCol_TabDimmedSelected] = p.tabDimmedSelected;
    c[ImGuiCol_DockingPreview] = accent(0.70f);
    c[ImGuiCol_PlotHistogram] = p.accent;  // progress bars
    c[ImGuiCol_TextSelectedBg] = accent(0.35f);
    c[ImGuiCol_DragDropTarget] = p.accent;
    c[ImGuiCol_NavCursor] = p.accent;
}

inline ThemePalette greyRedPalette() {
    auto g = [](float v, float a = 1.0f) { return ImVec4(v, v, v, a); };
    ThemePalette p;
    p.window = g(0.10f), p.popup = g(0.12f, 0.96f), p.border = g(0.30f, 0.50f);
    p.frame = g(0.24f), p.frameHovered = g(0.31f), p.frameActive = g(0.37f);
    p.button = g(0.29f), p.buttonHovered = g(0.38f), p.header = g(0.29f);
    p.title = g(0.14f), p.titleActive = g(0.20f);
    p.tab = g(0.20f), p.tabDimmed = g(0.15f);
    p.tabSelected = ImVec4(0.66f, 0.17f, 0.21f, 1.0f), p.tabDimmedSelected = ImVec4(0.42f, 0.14f, 0.17f, 1.0f);
    p.separator = g(0.34f, 0.60f), p.resizeGrip = g(0.40f, 0.20f);
    p.text = ImVec4(1.00f, 1.00f, 1.00f, 1.0f), p.textDisabled = ImVec4(0.50f, 0.50f, 0.50f, 1.0f);
    p.accent = ImVec4(0.86f, 0.21f, 0.27f, 1.0f);
    return p;
}

inline ThemePalette slatePalette() {
    auto sl = [](float v, float a = 1.0f) { return ImVec4(v * 0.86f, v * 0.95f, v * 1.08f, a); };  // grey with a cool cast
    ThemePalette p;
    p.window = sl(0.12f), p.popup = sl(0.14f, 0.96f), p.border = sl(0.32f, 0.50f);
    p.frame = sl(0.22f), p.frameHovered = sl(0.28f), p.frameActive = sl(0.34f);
    p.button = sl(0.26f), p.buttonHovered = sl(0.34f), p.header = sl(0.26f);
    p.title = sl(0.15f), p.titleActive = sl(0.21f);
    p.tab = sl(0.19f), p.tabDimmed = sl(0.15f);
    p.tabSelected = ImVec4(0.11f, 0.47f, 0.47f, 1.0f), p.tabDimmedSelected = ImVec4(0.11f, 0.31f, 0.32f, 1.0f);
    p.separator = sl(0.34f, 0.60f), p.resizeGrip = sl(0.40f, 0.20f);
    p.text = ImVec4(0.92f, 0.95f, 0.97f, 1.0f), p.textDisabled = ImVec4(0.50f, 0.56f, 0.62f, 1.0f);
    p.accent = ImVec4(0.16f, 0.70f, 0.68f, 1.0f);
    return p;
}

inline ThemePalette nightPalette() {
    auto w = [](float v, float a = 1.0f) { return ImVec4(v, v * 0.92f, v * 0.84f, a); };  // grey with a warm cast
    ThemePalette p;
    p.window = w(0.045f), p.popup = w(0.07f, 0.97f), p.border = w(0.20f, 0.50f);
    p.frame = w(0.12f), p.frameHovered = w(0.16f), p.frameActive = w(0.20f);
    p.button = w(0.15f), p.buttonHovered = w(0.21f), p.header = w(0.15f);
    p.title = w(0.07f), p.titleActive = w(0.11f);
    p.tab = w(0.10f), p.tabDimmed = w(0.07f);
    p.tabSelected = ImVec4(0.55f, 0.32f, 0.06f, 1.0f), p.tabDimmedSelected = ImVec4(0.33f, 0.20f, 0.05f, 1.0f);
    p.separator = w(0.22f, 0.60f), p.resizeGrip = w(0.30f, 0.20f);
    p.text = ImVec4(0.86f, 0.79f, 0.70f, 1.0f), p.textDisabled = ImVec4(0.45f, 0.40f, 0.35f, 1.0f);
    p.accent = ImVec4(0.93f, 0.56f, 0.12f, 1.0f);
    return p;
}

// The theme `name` (gui_settings.h's theme; "" = grey_red). False when the name is not one of kThemes: the
// default is used then.
inline bool applyTheme(ImGuiStyle& s, const std::string& name = "") {
    bool known = true;
    if (name == "light") {
        ImGui::StyleColorsLight(&s);
    } else if (name == "classic") {
        ImGui::StyleColorsClassic(&s);
    } else if (name == "slate") {
        applyPalette(s, slatePalette());
    } else if (name == "night") {
        applyPalette(s, nightPalette());
    } else {
        known = name.empty() || name == "grey_red";
        applyPalette(s, greyRedPalette());
    }
    // Slightly rounded corners (3, then half that; pixels before the display scale): the controls,
    // tabs, popups, child windows. Windows stay square (the main ones fill the app's window).
    s.FrameRounding = s.GrabRounding = s.TabRounding = s.PopupRounding = s.ScrollbarRounding = s.ChildRounding = 1.5f;
    s.WindowRounding = 0;
    return known;
}

}  // namespace neo2p::ui
