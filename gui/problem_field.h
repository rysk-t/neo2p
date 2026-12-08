// neo2p: GPL-3.0-only.
#pragma once
#include "imgui.h"
#include <string>

namespace neo2p::core::gui {
// The Signal Extraction "missing fs" outline, shared with Advanced preprocess.
inline constexpr ImVec4 problemColor{1.f,.72f,.25f,1.f};
inline void problemFieldTip(const std::string& reason){
    if(reason.empty()||!ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort|ImGuiHoveredFlags_AllowWhenDisabled))return;
    if(ImGui::BeginTooltip()){
        ImGui::PushTextWrapPos(ImGui::GetFontSize()*42.f);ImGui::TextUnformatted(reason.c_str());
        ImGui::PopTextWrapPos();ImGui::EndTooltip();
    }
}
class ProblemField {
public:
    explicit ProblemField(const std::string& reason,float scale=1.f):reason_(reason),active_(!reason.empty()){
        if(active_){ImGui::PushStyleColor(ImGuiCol_Border,problemColor);ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize,1.5f*scale);}
    }
    ProblemField(const ProblemField&)=delete;
    ~ProblemField(){end();}
    void end(){if(active_){ImGui::PopStyleVar();ImGui::PopStyleColor();active_=false;}}
    void finish(){end();problemFieldTip(reason_);}
private:
    std::string reason_;
    bool active_=false;
};
}

