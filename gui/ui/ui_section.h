// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// A foldable section of a side panel with its own tint (2026-11-19, 2026-11-20: "the
// panes in slightly different colours, easier to see"): a header mixed from the theme's header and the tint, its
// label in the large bold font, and a bar of the tint at the contents' left. From the theme's own colours, so it suits
// every theme. RAII: the contents go between the constructor and the destructor, drawn only when open().
//   { const gui::Section sec("Display", kTint, ImGuiTreeNodeFlags_DefaultOpen); if (sec.open()) { ... } }
#pragma once

#include "gui_dx11.h"  // largeFont()
#include "imgui.h"

namespace neo2p::core::gui {

class Section {
public:
    Section(const char* label, ImVec4 tint, ImGuiTreeNodeFlags flags = 0) : tint_(tint) {
        const ImGuiStyle& st = ImGui::GetStyle();
        // A little room above, from the section before ("a little more room from the category before")
        // (The cursor moved, not an item: a SetNextItemOpen / Width given before the Section still reaches its header.)
        ImGui::SetCursorPosY(ImGui::GetCursorPosY() + st.ItemSpacing.y);
        // Darkened (the label's contrast): the same hue, 65 % of the lightness.
        auto mix = [&](ImGuiCol c, float t) {
            const ImVec4 b = st.Colors[c];
            constexpr float dim = 0.65f;
            return ImVec4((b.x + (tint.x - b.x) * t) * dim, (b.y + (tint.y - b.y) * t) * dim, (b.z + (tint.z - b.z) * t) * dim, 1.0f);
        };
        ImGui::PushStyleColor(ImGuiCol_Header, mix(ImGuiCol_Header, 0.45f));
        ImGui::PushStyleColor(ImGuiCol_HeaderHovered, mix(ImGuiCol_Header, 0.65f));
        ImGui::PushStyleColor(ImGuiCol_HeaderActive, mix(ImGuiCol_Header, 0.80f));
        // The label bold , at the UI's own size ("the categories' headers alone are large and
        // look cluttered on a laptop, the viewer above all"; it was ~1.17x, the large font at 0.9): the semibold large
        // font scaled down to the size of the text around it, so a header is a row as tall as the others.
        ImFont* bold = neo2p::core::gui::largeFont();
        float keep = 1.0f;
        if (bold) {
            keep = bold->Scale;
            // The current font's size before FontGlobalScale and the window's scale, which apply to both (a review:
            // GetFontSize() includes them, and on a Retina Mac, FontGlobalScale 0.5, the header was half the text's size)
            const ImFont* cur = ImGui::GetFont();
            if (bold->FontSize > 0 && cur) bold->Scale = cur->FontSize * cur->Scale / bold->FontSize;
            ImGui::PushFont(bold);
        }
        open_ = ImGui::CollapsingHeader(label, flags);
        if (bold) {
            ImGui::PopFont();
            bold->Scale = keep;
        }
        ImGui::PopStyleColor(3);
        if (!open_) return;
        dl_ = ImGui::GetWindowDrawList();
        split_.Split(dl_, 2);
        split_.SetCurrentChannel(dl_, 1);  // the contents above, the wash below
        top_ = ImGui::GetCursorScreenPos();
        width_ = ImGui::GetContentRegionAvail().x;
        ImGui::Indent(indent());
    }
    ~Section() {
        if (!open_) return;
        ImGui::Unindent(indent());
        ImGui::Spacing();
        const ImVec2 end = ImGui::GetCursorScreenPos();
        split_.SetCurrentChannel(dl_, 0);
        const ImVec2 a(top_.x, top_.y - ImGui::GetStyle().ItemSpacing.y * 0.5f), b(top_.x + width_, end.y - ImGui::GetStyle().ItemSpacing.y * 0.5f);
        // No wash behind the contents (the bar at the left is enough); the window's own background.
        dl_->AddRectFilled(a, ImVec2(a.x + bar(), b.y), ImGui::GetColorU32(ImVec4(tint_.x, tint_.y, tint_.z, 0.85f)));
        split_.Merge(dl_);
    }
    Section(const Section&) = delete;
    Section& operator=(const Section&) = delete;
    bool open() const { return open_; }
    // The bar's width and the contents' indent past it, by the text's size (on a Retina Mac the indent,
    // 4 x FontGlobalScale 0.5, was 2 px, under the 3 px bar: the text touched it)
    static float bar() { return 3.0f * ImGui::GetFontSize() / 13.0f; }
    static float indent() { return bar() + 5.0f * ImGui::GetFontSize() / 13.0f; }

private:
    ImVec4 tint_;
    bool open_ = false;
    ImDrawList* dl_ = nullptr;
    ImDrawListSplitter split_;
    ImVec2 top_;
    float width_ = 0;
};

}  // namespace neo2p::core::gui
