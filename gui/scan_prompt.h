// neo2p: GPL-3.0-only. Shared confirmation for unknown recording scan direction.
#pragma once
#include "gui_settings.h"
#include "preprocess_preview.h"
#include "scan_recording.h"
#include "ui_language.h"
#include "imgui.h"
#include "export_file.h"
#include <fstream>

namespace neo2p::core::gui {
class ScanPrompt {
    using Recording=neo2p::core::vproc::Recording;
    using Json=nlohmann::json;
public:
    const Json& evidence()const{return evidence_;}
    const neo2p::scan::GeometryOverride& choice()const{return choice_;}
    bool pending()const{return pending_;}
    bool chosen()const{return chosen_;}
    const std::string& origin()const{return origin_;}
    bool autoEnabled(){if(!loadedAuto_)refreshAuto();return auto_;}
    void reloadAuto(){refreshAuto();}
    void clear(){evidence_=identity_=Json();choice_={};file_.clear();name_.clear();origin_.clear();pending_=chosen_=false;error_.clear();}
    void begin(const Recording& r,bool explicitGeometry=false,bool priorExplicit=false,
               const std::atomic<bool>* cancel=nullptr,int autoMode=-1,bool persistAuto=true){
        clear();if(autoMode<0)refreshAuto();else{auto_=autoMode!=0;loadedAuto_=true;}
        try{
            evidence_=neo2p::core::vproc::inspectScanDirection(r,cancel);
            if(cancel&&*cancel)return;
            if(evidence_.value("source",std::string())!="image"||explicitGeometry)return;
            identity_=neo2p::preprocess::recordingIdentity(r);
            name_=r.firstFile().filename().u8string();
            const auto cache=neo2p::core::vproc::cacheDir(r);
            if(!cache.empty())file_=cache/std::filesystem::u8path(r.firstFile().stem().u8string()+"_scan_direction_choice.json");
            if(!file_.empty()&&neo2p::runPathExists(file_)){
                try{
                    std::ifstream f(neo2p::ioPath(file_));Json j;f>>j;
                    if(j.value("format",std::string())=="neo2p scan direction choice 1"&&j.at("recording")==identity_){
                        const auto mode=j.at("choice").get<std::string>();
                        if(mode=="correct"){
                            const auto& g=j.at("geometry");
                            choice_={true,g.at("forward_parity").get<int>(),g.at("fill_time").get<double>()};
                            std::string err;if(choice_.valid(err))chosen_=true;else choice_={};
                        }else if(mode=="skip"){choice_.explicitUnidirectional=true;chosen_=true;}
                        if(chosen_)origin_="cache";
                    }
                }catch(const std::exception&){/* stale or invalid choices are not applied */}
            }
            if(chosen_||priorExplicit||evidence_.value("status",std::string())!="present")return;
            if(auto_){select(true,false,persistAuto);origin_="image";}else pending_=true;
        }catch(const std::exception& e){error_=e.what();}
    }
    // The popup exists only for a real, resolved positive result. true means
    // the current choice was made during this frame.
    bool draw(){
        bool changed=false;
        if(pending_){
            const char* title=pickText(japaneseTooltips(),"Alternating scan phase detected###scan_direction_prompt","往復走査の位相ずれを検出###scan_direction_prompt");
            ImGui::OpenPopup(title);
            ImGui::SetNextWindowSize(ImVec2(520,0),ImGuiCond_Appearing);
            if(ImGui::BeginPopupModal(title,nullptr,ImGuiWindowFlags_AlwaysAutoResize)){
                ImGui::TextWrapped("%s",name_.c_str());
                ImGui::TextWrapped("%s",pickText(japaneseTooltips(),
                    "The recording has no bidirectional scan metadata. Both odd/even row comparisons indicate a reproducible horizontal shift.",
                    "往復走査のメタデータがありません。奇数・偶数行を上下両方で比較すると、再現性のある左右のずれが見つかりました。"));
                const auto& p=evidence_.at("proposal");const auto& range=evidence_.at("band_range_pixels");
                ImGui::Text(pickText(japaneseTooltips(),"Odd/even shift: %.3f px (band range %.3f to %.3f)","奇数・偶数行のずれ: %.3f px (行帯 %.3f ～ %.3f)"),
                    evidence_.at("shift_pixels").get<double>(),range[0].get<double>(),range[1].get<double>());
                ImGui::TextUnformatted(pickText(japaneseTooltips(),"Proposal: bidirectional, Forward even (0-based)","提案: 往復、偶数行を往路 (0 始まり)"));
                ImGui::Text(pickText(japaneseTooltips(),"Fill %.3f; image width %d px","Fill %.3f、画像幅 %d px"),p.at("fill_time").get<double>(),p.at("width_pixels").get<int>());
                if(p.at("fill_interval").is_array())ImGui::Text(pickText(japaneseTooltips(),"Fill interval: %.3f - %.3f","Fill 推定区間: %.3f ～ %.3f"),p["fill_interval"][0].get<double>(),p["fill_interval"][1].get<double>());
                if(!p.value("fill_resolved",false))ImGui::TextWrapped("%s",pickText(japaneseTooltips(),"Fill unresolved; uniform dwell proposed (phase only).","Fill は未確定。等速走査を提案 (位相のみ)。"));
                ImGui::TextWrapped("%s",pickText(japaneseTooltips(),"This is image evidence, not a hardware measurement. The choice is saved for this recording.","画像による判定であり装置の計測値ではありません。この記録の選択を保存します。"));
                if(ImGui::Button(pickText(japaneseTooltips(),"Correct","補正する"))){select(true,false);changed=true;ImGui::CloseCurrentPopup();}
                ImGui::SameLine();
                if(ImGui::Button(pickText(japaneseTooltips(),"Do not correct","補正しない"))){select(false,false);changed=true;ImGui::CloseCurrentPopup();}
                if(ImGui::Button(pickText(japaneseTooltips(),"Always correct automatically (Auto)","今後は自動で補正する (Auto)"))){select(true,true);changed=true;ImGui::CloseCurrentPopup();}
                ImGui::EndPopup();
            }
        }
        return changed;
    }
    bool settings(){
        if(!loadedAuto_)refreshAuto();
        const bool changed=ImGui::Checkbox(pickText(japaneseTooltips(),"Auto correct detected scan phase##autoScan","検出した走査位相を自動補正 (Auto)##autoScan"),&auto_);
        if(changed){
            std::string err;if(!neo2p::core::saveGuiAutoScan(auto_,err))error_=err;
        }
        if(!evidence_.is_null()&&evidence_.value("source",std::string())=="image"){
            const auto summary=neo2p::core::vproc::scanDirectionSummary(evidence_);
            ImGui::TextWrapped("%s",summary.c_str());
            if(chosen_){
                ImGui::TextUnformatted(choice_.bidirectional?pickText(japaneseTooltips(),"Saved choice: Correct","記録の選択: 補正する"):
                    pickText(japaneseTooltips(),"Saved choice: Do not correct","記録の選択: 補正しない"));
                if(evidence_.value("status",std::string())=="present"&&ImGui::SmallButton(pickText(japaneseTooltips(),"Change choice...","選択を変更...")))
                    pending_=true;
            }
        }
        if(!error_.empty())ImGui::TextWrapped("%s",error_.c_str());
        return changed;
    }
    // Preflight in the extraction window is read-only; commit an automatic
    // recording choice when Run is actually requested.
    void persistAutoChoice(){if(chosen_&&origin_=="image")saveChoice();}
private:
    void refreshAuto(){
        neo2p::core::GuiSettings g;std::string err;
        if(neo2p::core::loadGuiSettings(neo2p::core::guiSettingsFile(),g,err))auto_=g.autoBidirectionalScan;
        else error_=err;
        loadedAuto_=true;
    }
    void select(bool correct,bool always,bool persist=true){
        choice_=correct?neo2p::core::vproc::suggestedScanOverride(evidence_):neo2p::scan::GeometryOverride{};
        if(!correct)choice_.explicitUnidirectional=true;
        chosen_=true;pending_=false;origin_="user";
        if(always){auto_=true;std::string err;if(!neo2p::core::saveGuiAutoScan(true,err))error_=err;}
        if(persist)saveChoice();
    }
    void saveChoice(){
        try{
            if(file_.empty())throw std::runtime_error("no recording cache location");
            std::string err;
            if(!neo2p::ensureCacheDirectory(file_.parent_path(),err)||!neo2p::checkRunFile(file_,err))throw std::runtime_error(err);
            Json j={{"format","neo2p scan direction choice 1"},{"recording",identity_},{"choice",choice_.bidirectional?"correct":"skip"},
                {"geometry",{{"forward_parity",choice_.forwardParity},{"fill_time",choice_.fillTime}}},{"evidence",evidence_}};
            neo2p::core::vproc::ExportFile tmp;if(!tmp.create(file_,err))throw std::runtime_error(err);
            {std::ofstream f(tmp.path);f<<j.dump(2)<<'\n';f.close();if(!f)throw std::runtime_error("cannot write scan direction choice");}
            if(!tmp.publish(file_,err))throw std::runtime_error(err);
        }catch(const std::exception& e){error_=e.what();}
    }
    Json evidence_,identity_;
    neo2p::scan::GeometryOverride choice_;
    std::filesystem::path file_;
    std::string name_,error_,origin_;
    bool pending_=false,chosen_=false,auto_=false,loadedAuto_=false;
};
} // namespace neo2p::core::gui
