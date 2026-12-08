#pragma once
#include "deepcad_progress.h"
#include "imgui.h"
#include "ui_language.h"
namespace neo2p::core::gui {
inline void drawDeepCadProgress(const neo2p::preprocess::DeepCadProgressState& p){
    using Stage=neo2p::preprocess::DeepCadProgressState::Stage;
    if(p.stage==Stage::None)return;
    const auto tr=[](const char* en,const char* ja){return pickText(japaneseTooltips(),en,ja);};
    if(p.members>0)ImGui::Text(tr("DeepCAD: member %d/%d, plane %d","DeepCAD: member %d/%d、plane %d"),p.member,p.members,p.plane);
    switch(p.stage){
    case Stage::Prepare:ImGui::TextUnformatted(tr("Preparing registered movie","登録済み動画を準備中"));break;
    case Stage::Noise:ImGui::TextUnformatted(tr("Checking temporal noise","時間ノイズを検査中"));break;
    case Stage::Train:case Stage::Validate:{
        ImGui::TextUnformatted(p.stage==Stage::Train?tr("DeepCAD training","DeepCAD 学習中"):tr("DeepCAD validation","DeepCAD 検証中"));
        if(p.epochs>0){
            ImGui::Text(tr("Epoch %d / %d","epoch %d / %d"),p.epoch,p.epochs);
            ImGui::ProgressBar(p.trainFraction(),ImVec2(-1,0),tr("Training total (this member/lane)","学習全体 (この member/lane)"));
        }
        if(p.stage==Stage::Train&&p.steps>0){
            ImGui::Text(tr("Step %d / %d","step %d / %d"),p.step,p.steps);
            ImGui::ProgressBar(p.epochFraction(),ImVec2(-1,0),tr("Current epoch","現在の epoch"));
        }else if(p.stage==Stage::Validate&&p.batches>0){
            ImGui::Text(tr("Validation batch %d / %d","検証 batch %d / %d"),p.batch,p.batches);
            ImGui::ProgressBar(float(p.batch)/p.batches,ImVec2(-1,0),tr("Validation","検証"));
        }
        if(p.haveLoss)ImGui::Text(tr("Latest train loss %.6g","直近 train loss %.6g"),p.loss);
        if(p.elapsed>0)ImGui::Text(tr("Elapsed %.1f s","経過 %.1f 秒"),p.elapsed);
        break;}
    case Stage::Infer:
        ImGui::TextUnformatted(tr("DeepCAD inference","DeepCAD 推論中"));
        if(p.tiles>0){ImGui::Text(tr("Tile %lld / %lld","tile %lld / %lld"),p.tile,p.tiles);ImGui::ProgressBar(p.inferFraction(),ImVec2(-1,0),tr("Inference","推論"));}
        break;
    case Stage::Write:ImGui::TextUnformatted(tr("Writing weights or output","重み・出力を書き出し中"));break;
    case Stage::Cache:ImGui::TextUnformatted(tr("Using cached model","保存済みモデルを使用"));break;
    case Stage::Done:ImGui::TextUnformatted(tr("DeepCAD stage complete","DeepCAD 処理完了"));break;
    default:break;
    }
    if(p.eta>=0&&(p.stage==Stage::Train||p.stage==Stage::Validate||p.stage==Stage::Infer))ImGui::Text(tr("Estimated remaining %.1f s","残り時間の目安 %.1f 秒"),p.eta);
    for(const auto& e:p.history)ImGui::Text(tr("Epoch %d  train %.6g  val %.6g","epoch %d  train %.6g  val %.6g"),e.number,e.train,e.val);
}
}
