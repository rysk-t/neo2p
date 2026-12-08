// neo2p: GPL-3.0-only. Compact view of an actual or planned scan calibration.
#pragma once
#include "imgui.h"
#include "ui_language.h"
#include <nlohmann/json.hpp>

namespace neo2p::core::gui {
inline const char* scanText(const char* en,const char* ja){return pickText(japaneseTooltips(),en,ja);}
inline void scanTip(const char* en,const char* ja){
    if(!ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort|ImGuiHoveredFlags_AllowWhenDisabled))return;
    if(ImGui::BeginTooltip()){
        ImGui::PushTextWrapPos(ImGui::GetFontSize()*42.f);
        ImGui::TextUnformatted(scanText(en,ja));
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    }
}
inline void scanFillTip(){
    scanTip("Positive fill is the fraction of one resonant half-period spent acquiring the image. It determines the per-column dwell of the sinusoidal scan. Fill 0 means the uniform-dwell model, not zero acquired pixels. Brackets give an approximate image-derived uncertainty interval when available.",
        "正の fill は共振走査の半周期のうち画像を取得する時間の割合です。正弦走査での列ごとの画素滞在時間を決めます。0 は等速（一定滞在時間）モデルで、取得画素がないという意味ではありません。角括弧は画像から推定できた場合のおおよその不確かさの区間です。");
}
inline const char* scanStatus(const std::string& s){
    return s=="present"?scanText("Present","あり"):s=="none"?scanText("None","なし"):scanText("Unknown","不明");
}
inline const char* scanOrigin(const std::string& s){
    if(s=="metadata")return scanText("Recording metadata","メタデータ");
    if(s=="image")return scanText("Image-derived Auto","画像からの自動判定");
    if(s=="cache")return scanText("Saved recording choice (_cached)","記録の保存済み選択 (_cached)");
    if(s=="user")return scanText("User settings / calibration","ユーザーの指定・校正");
    return scanText("Off / not selected","オフ・未指定");
}
// A single compact summary of the session. Show the first applied lane's
// timing values, just like the main viewer; Details retains every member/lane.
inline void drawScanSummary(const nlohmann::json& rows){
    size_t applied=0;
    double delta=0.,tau=0.;
    for(const auto& e:rows)for(const auto& c:e.value("corrections",nlohmann::json::array())){
        if(c.value("applied",false)&&++applied==1){
            delta=c.at("phase_or_delay").get<double>();tau=c.value("tau",0.);
        }
    }
    if(applied)ImGui::Text(scanText("%zu member(s), %zu corrected lanes: Δ %.3f, τ %.3f","%zu 記録・補正 lane %zu: Δ %.3f, τ %.3f"),rows.size(),applied,delta,tau);
    else ImGui::TextDisabled(scanText("%zu member(s): no correction","%zu 記録: 補正なし"),rows.size());
    scanTip("Total number of members, number of corrected lanes, and the first applied lane's Δ and τ (central-pixel dwell times). Details shows all members, image evidence, geometry and lane values.",
        "記録数と補正する lane の数、最初の補正 lane の Δ と τ（中央画素の滞在時間単位）です。詳細には全記録の画像判定、走査形状、lane ごとの値があります。");
}
inline void drawScanValues(const nlohmann::json& e){
    using Json=nlohmann::json;
    const bool metadata=e.value("source",std::string())=="metadata";
    const auto status=e.value("status",std::string("unknown"));
    if(metadata)ImGui::Text(scanText("Metadata available; image: %s","メタデータあり・画像: %s"),scanStatus(status));
    else ImGui::Text(scanText("Image phase: %s","画像判定: %s"),scanStatus(status));
    scanTip("Image evidence of alternating-row phase: Present means a repeatable odd/even horizontal shift was detected; None means no significant repeatable shift; Unknown means the image evidence is inconclusive. Neither None nor Unknown proves unidirectional scanning.",
        "画像から判定した奇数行・偶数行の水平方向の位相ずれです。ありは再現性のあるずれを検出、なしは有意なずれを検出せず、不明は画像だけでは判定できない状態です。なし・不明でも片方向走査とは断定できません。");
    if(e.contains("shift_pixels")&&e.at("shift_pixels").is_number()){
        const auto a=e.value("band_range_pixels",Json::array());
        ImGui::Text(scanText("Odd/even %.3f px","奇数/偶数行 %.3f px"),e.at("shift_pixels").get<double>());
        scanTip("Estimated horizontal displacement of odd versus even rows in the image, in image pixels. This is image evidence, not the applied timing correction Δ.",
            "画像上で推定した奇数行と偶数行の水平方向のずれ（画像の画素単位）です。画像からの判定値であり、適用する時間ずれ Δ とは別の値です。");
        if(a.is_array()&&a.size()==2){
            ImGui::Text(scanText("Row-band range [%.3f, %.3f] px","行帯ごとの範囲 [%.3f, %.3f] px"),a[0].get<double>(),a[1].get<double>());
            scanTip("Minimum and maximum odd/even displacement estimates across row bands, in pixels. A wide or inconsistent range can make the image phase estimate unreliable.",
                "画像を行方向の帯に分け、各行帯で推定した奇数・偶数行のずれの最小値と最大値（画素）です。帯によって大きく異なる場合、画像からの位相判定は不確かです。");
        }
        if(e.contains("width_pixels")&&e.contains("bands")){
            ImGui::TextDisabled(scanText("Image width %d px; %d row bands","画像幅 %d px・行帯 %d 個"),e.at("width_pixels").get<int>(),e.at("bands").get<int>());
            scanTip("Width of the image in pixels and the number of row bands used to assess the odd/even displacement. Bands provide independent spatial checks of consistency.",
                "画像の横幅（画素）と、奇数・偶数行のずれの評価に用いた行帯の数です。行帯ごとの値で空間的な一貫性を確認します。");
        }
    }else {
        ImGui::TextDisabled("%s",scanText("Odd/even shift: unresolved","奇数/偶数行のずれ: 未同定"));
        scanTip("No reliable odd/even image displacement in pixels was available. A recording's metadata or an explicit choice can still specify its geometry.",
            "画像上の奇数・偶数行のずれ（画素）を確かに推定できませんでした。記録のメタデータや明示的な指定から走査形状を決めることはできます。");
    }
    ImGui::TextWrapped(scanText("Source: %s","出どころ: %s"),scanOrigin(e.value("choice_source",std::string("off"))));
    scanTip("Origin of the selected scan geometry/correction choice: recording metadata, an image-derived automatic proposal, a saved recording choice in _cached, user settings/calibration, or Off.",
        "選択した走査形状・補正の出どころです。記録メタデータ、画像からの自動判定、_cached に保存した記録ごとの選択、ユーザー指定・校正、またはオフです。");
    const auto g=e.value("resolved_geometry",Json::object());
    if(g.is_object()&&!g.empty()){
        const bool bidi=g.value("bidirectional",false);
        if(bidi)ImGui::Text("%s",scanText("Geometry: bidirectional","形状: 往復"));
        else ImGui::TextWrapped("%s",metadata?scanText("Geometry: no supported bidirectional scan","形状: 往復補正なし")
            :scanText("Geometry: no bidirectional assumption","形状: 往復の仮定なし"));
        scanTip("Scan geometry used by correction: bidirectional means increasing-x and decreasing-x rows alternate. No bidirectional assumption means the alternating-row correction model is not used; it does not establish the hardware's true direction.",
            "補正に用いる走査形状です。往復は x が増える走査線と減る走査線が交互に並ぶモデルです。往復の仮定なしはこの補正モデルを使わないという意味で、装置が片方向であると断定するものではありません。");
        if(bidi){
            const auto forward=g.value("forward_parity",Json(nullptr));
            if(forward.is_number_integer()){
                ImGui::Text(scanText("Forward: %s (0-based)","往路: %s (0 始まり)"),
                    forward==0?scanText("even rows","偶数行"):scanText("odd rows","奇数行"));
                scanTip("Rows acquired in the increasing-x (forward) direction in an even physical scan frame, counting rows from 0. With an odd number of physical lines per frame the parity flips in the next physical frame.",
                    "偶数番目の物理走査フレームで x が増える方向（往路）に走査した行です。行番号は 0 始まりです。1 フレームの物理走査線数が奇数なら次の物理フレームでは偶奇が反転します。");
            }
            const auto fill=g.value("fill_time",Json(nullptr)),range=g.value("fill_interval",Json(nullptr));
            if(fill.is_number()){
                if(range.is_array()&&range.size()==2&&range[0].is_number()&&range[1].is_number()){
                    ImGui::Text(scanText("Fill %.3f  [%.3f, %.3f]","fill %.3f  [%.3f, %.3f]"),
                        fill.get<double>(),range[0].get<double>(),range[1].get<double>());
                    scanFillTip();
                }else {
                    const auto proposal=e.value("proposal",Json::object());
                    const auto uncertain=proposal.value("fill_interval",Json(nullptr));
                    if(e.value("choice_source",std::string())=="image"&&!proposal.value("fill_resolved",false)
                       &&uncertain.is_array()&&uncertain.size()==2&&uncertain[0].is_number()&&uncertain[1].is_number()){
                        ImGui::Text(scanText("Fill %.3f (uniform fallback)","fill %.3f (等速走査)"),fill.get<double>());scanFillTip();
                        ImGui::TextDisabled(scanText("Fill unresolved [%.3f, %.3f]","fill 未確定 [%.3f, %.3f]"),uncertain[0].get<double>(),uncertain[1].get<double>());scanFillTip();
                    }else {ImGui::Text(scanText("Fill %.3f (no estimated interval)","fill %.3f (推定区間なし)"),fill.get<double>());scanFillTip();}
                }
            }else {ImGui::TextDisabled("%s",scanText("Fill: unavailable / custom dwell","fill: 不明・個別の滞在時間"));scanFillTip();}
        }
        ImGui::Text(scanText("Interpolation kernel: %s","補間核: %s"),g.value("kernel",std::string("short")).c_str());
        scanTip("Interpolation for scan phase correction. Short uses a local 6-tap Lanczos-3 phase-only kernel; Long uses a longer bounded FIR. When an independently identified response tail τ > 0 is corrected, the general FIR is used even with Short.",
            "走査位相補正の補間方法です。Short は位相のみ補正する局所 6 タップ Lanczos-3、Long は長い有界 FIR を使います。独立に同定できた応答の尾 τ > 0 も補正する場合は Short 指定でも一般の FIR を使います。");
    }
    bool any=false;
    for(const auto& c:e.value("corrections",Json::array())){
        const int p=c.value("plane",0),l=c.value("lane",0);
        if(c.value("applied",false)){
            any=true;
            const auto interval=c.value("interval95",Json(nullptr));
            ImGui::Text(scanText("P%d C%d: Δ %.3f, τ %.3f","P%d C%d: Δ %.3f, τ %.3f"),p+1,l+1,
                c.at("phase_or_delay").get<double>(),c.value("tau",0.));
            scanTip("P/C are the one-based path and AD lane numbers. Δ is the signed timing offset along the scan, and τ is the first-order response time constant (e.g. PMT/amplifier tail), both in central-pixel dwell times. If only effective phase Δ+τ is identifiable, that phase is displayed as Δ, τ=0, and only phase is corrected; zero does not prove a physically zero tail.",
                "P/C は 1 始まりの path と AD lane です。Δ は走査方向の符号付き時間ずれ、τ は PMT・増幅器などの一次応答の尾の時定数です。単位はともに中央画素の滞在時間です。実効位相 Δ+τ だけ同定できる場合、Δ 欄にその値、τ=0 と表示し位相だけを補正します。物理的な尾がゼロとは断定できません。");
            if(interval.is_array()&&interval.size()==2&&interval[0].is_number()&&interval[1].is_number()){
                ImGui::TextDisabled("  Δ [%.3f, %.3f]",interval[0].get<double>(),interval[1].get<double>());
                scanTip("Approximate block-based 95% uncertainty interval from the directional phase fit (effective phase when phase-only, joint Δ otherwise), in central-pixel dwell times. Not a calibrated instrument confidence interval.",
                    "方向別位相の推定からブロック単位で求めた近似 95% 不確かさの区間です。位相のみの場合は実効位相、分離時は joint Δ の区間で、単位は中央画素の滞在時間です。装置の計測による校正済みの信頼区間ではありません。");
            }
        }else {
            ImGui::TextDisabled(scanText("P%d C%d: no correction","P%d C%d: 補正しない"),p+1,l+1);
            scanTip("No scan phase/response correction is applied to this path and AD lane (disabled or not identifiable).","この path・AD lane には走査位相・応答補正を適用しません（無効または同定できないため）。");
        }
    }
    if(!any){
        ImGui::TextColored(ImVec4(.95f,.65f,.32f,1),"%s",scanText("No correction","補正しない"));
        scanTip("No lane of this member has an applied scan phase/response correction.","この記録のどの lane にも走査位相・応答補正を適用しません。");
    }
}
} // namespace neo2p::core::gui
