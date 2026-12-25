// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include "signal_settings.h"
#include "cell_size.h"
#include "cnn/scale.h"
#include "s2p_shared.h"
#include <array>
#include <set>
#include <map>

namespace neo2p::quick {
inline constexpr const char* source="https://suite2p.readthedocs.io/en/dev/settings.html";
struct Probe { const char* name; double tau; bool estimate; const char* reason; };
inline const std::array<Probe,9>& probes(){
    static const std::array<Probe,9> p={{
        {"GCaMP6f",.7,false,"Suite2p settings: recommended tau 0.7 s."},
        {"GCaMP6m",1.,false,"Suite2p settings: recommended tau 1.0 s."},
        {"GCaMP6s",1.25,false,"Suite2p settings: recommended 1.25-1.5 s; starts at the lower end, editable."},
        {"jGCaMP7f",.7,true,"Starting point from neo2p's existing jGCaMP7f preset, not a measured decay constant."},
        {"jGCaMP8f",.26,true,"Estimate: 0.7 s * 67.4 / 181.9, rounded. Janelia cultured-neuron half-decay (8f / 7f, ms); scaled to neo2p's 7f preset, not a measured tau. https://www.janelia.org/jgcamp8-calcium-indicators"},
        {"jGCaMP8m",.46,true,"Estimate: 0.7 s * 118.3 / 181.9, rounded. Janelia cultured-neuron half-decay (8m / 7f, ms); scaled to neo2p's 7f preset, not a measured tau. https://www.janelia.org/jgcamp8-calcium-indicators"},
        {"jGCaMP8s",1.18,true,"Estimate: 0.7 s * 306.7 / 181.9, rounded. Janelia cultured-neuron half-decay (8s / 7f, ms); scaled to neo2p's 7f preset, not a measured tau. https://www.janelia.org/jgcamp8-calcium-indicators"},
        {"RCaMP3",1.5,true,"Uses neo2p's existing RCaMP3 preset (1.5 s); an operational starting point, not a literature decay constant."},
        {"Custom",1.,true,"Enter the timescale appropriate to your recording."}
    }};return p;
}
enum class Target {Normal,Dendrite,Axon,OneP};
struct TargetRule {const char* name; bool connected,somaCrop; int highpass; bool classifier; const char* reason;};
inline const std::array<TargetRule,4>& targets(){
    static const std::array<TargetRule,4> r={{
        {"normal (soma)",DetectOptions{}.connected,DetectOptions{}.somaCrop,DetectOptions{}.highpassTime,true,"neo2p defaults: connected off, soma_crop on, high_pass 100."},
        {"dendrite",false,false,100,false,"Suite2p recommends connected off for dendrites; disable soma cropping, soma classifier and minimum soma size."},
        {"axon (boutons)",false,false,100,false,"Suite2p recommends connected off for boutons; disable soma cropping, soma classifier and minimum soma size."},
        {"1p",DetectOptions{}.connected,true,5,false,"Suite2p recommends high_pass below 10 for full-field brightness changes; 5 is a starting point. Connected keeps neo2p's default (off). Only supported detection settings are changed."}
    }};return r;
}
// Both buttons need a valid proposal and an idle session. Only a save request
// may inspect the name or write a preset. A save never falls through to Apply.
struct Actions {
    bool enabled;
    Actions(const std::string& validation, bool running) : enabled(validation.empty() && !running) {}
    template<class Apply, class Save>
    void submit(bool use, bool save, Apply applyProposal, Save savePreset) const {
        if (!enabled) return;
        if (use) applyProposal();
        else if (save) savePreset();
    }
};

// Apply the detector's classifier default only on a switch. Preview, presets and Run share this proposal.
inline nlohmann::json settings(const nlohmann::json& base,double diameter,bool physical,double ux,double uy,double tau,double fs,Target target,
                               DetectMethod method=DetectOptions{}.method,const std::string& classifierBeforeSoma=kBuiltinClassifier){
    if(!std::isfinite(diameter)||diameter<=0||!std::isfinite(tau)||tau<=0||!std::isfinite(fs)||fs<=0||tau*fs>1e8)
        throw std::runtime_error("Enter a positive diameter, tau and frame rate.");
    auto j=base;const auto a=autoSettings(diameter,physical?uy:1.,physical?ux:1.);
    const auto& rule=targets().at(size_t(target));auto& d=j["detection"];
    const auto previous = DetectMethod(d.value("method", int(DetectMethod::Suite2p)));
    d["method"]=int(method);d["diameter"]={a.diameterPx[0],a.diameterPx[1]};
    if (!usesCnn(method)) {
        d["spatialScale"]=a.spatialScale;d["highpassNeuropil"]=a.spatialHpDetect;
        d["connected"]=rule.connected;d["somaCrop"]=rule.somaCrop;d["highpassTime"]=rule.highpass;
    }
    j["minDiameterUm"]=physical&&(target==Target::Normal||target==Target::OneP)?a.minDiameterUm:0.;
    j["tau"]=tau;j["fs"]=fs;
    if (method == DetectMethod::NeoSoma && !d.contains("somaWand")) d["somaWand"] = DetectOptions{}.somaWand;
    if (supportsSomaScales(method) && !d.contains("somaMultiScale")) d["somaMultiScale"] = DetectOptions{}.somaMultiScale;
    if (usesMax(previous) && !usesMax(method)) d.erase("cnnDevice");
    if (method == DetectMethod::NeoSomaCnn && !d.contains("cnnDevice")) d["cnnDevice"] = "auto";
    if (usesCellpose(method)) {
        if (!d.contains("cellposeImage")) d["cellposeImage"] = cellposeImageName(DetectOptions{}.cellposeImage);
        if (!d.contains("cellposeModel")) d["cellposeModel"] = "";
    } else {
        d.erase("cellposeImage");
        d.erase("cellposeModel");
    }
    if (usesMax(method)) {
        if (!usesMax(previous) || !d.contains("cnnDevice")) d["cnnDevice"] = "cpu";
        if (!d.contains("cnnWeights")) d["cnnWeights"] = "";
        j["binSize"] = 0;
    } else {
        d.erase("cnnWeights");
        d.erase("cnnWeightsSha256");
        d.erase("maxModel");
    }
    if (method == DetectMethod::NeoSomaCnn && !d.contains("cnnWand")) d["cnnWand"] = DetectOptions{}.cnnWand;
    // For the CNN detectors; another detector refuses the option rather than ignoring it. Max has it in its settings
    // only when on.
    if (!usesCnn(method) || (usesMax(method) && !d.value("cnnMatchDiameter", false)))
        d.erase("cnnMatchDiameter");
    else if (!d.contains("cnnMatchDiameter")) d["cnnMatchDiameter"] = DetectOptions{}.cnnMatchDiameter;
    if (!rule.classifier) j["classifier"] = "";
    else if (j.contains("classifier") || method != previous)
        j["classifier"] = switchedClassifier(previous, method, j.value("classifier", std::string()), classifierBeforeSoma);
    return j;
}
// The note below the option that matches the CNN input to the diameter (cnnMatchDiameter). It changes no setting and
// reads no image. Off, it suggests trying the option for somata of 4 to 8 px (enlarged 3 to 1.5 times): a guide from
// the coarse recording the option was tested on, not a limit of accuracy. On, it says what the detection will do.
enum class MatchNote {None,Try,Resampled,Limited,Unchanged};
struct MatchHint {MatchNote note=MatchNote::None; double factor=1,requested=1;};
inline MatchHint matchHint(double diameter,bool physical,double ux,double uy,Target target,DetectMethod method,bool on){
    if(!usesCnn(method)||target!=Target::Normal||!std::isfinite(diameter)||diameter<=0||
       (physical&&!(std::isfinite(ux)&&ux>0&&std::isfinite(uy)&&uy>0)))return {};
    // The whole pixels that settings() gives the detector, and the detector's own factor.
    const auto a=autoSettings(diameter,physical?uy:1.,physical?ux:1.);
    const auto match=cnn::matchFactor(a.diameterPx);
    if(!cnn::matchUsable(match))return {};
    MatchHint hint{MatchNote::None,match.applied,match.requested};
    if(on)hint.note=match.bypass?MatchNote::Unchanged:match.clamped?MatchNote::Limited:MatchNote::Resampled;
    else{
        const double low=std::min(a.diameterPx[0],a.diameterPx[1]),high=std::max(a.diameterPx[0],a.diameterPx[1]);
        // One factor serves both axes, so not for pixels far from square.
        if(low>=4&&high<=8&&high<=1.5*low)hint.note=MatchNote::Try;
    }
    return hint;
}
inline std::string fieldLabel(const std::string& path){
    static const std::map<std::string,std::string> names={
        {"/tau","tau [s]"},{"/fs","fs [Hz] (0: the recording's)"},{"/nbinned","Maximum detection bins"},{"/binSize","Frames per bin (0: auto)"},
        {"/classifier","Classifier (empty: off)"},{"/minDiameterUm","Minimum diameter [um]"},
        {"/detection/method","Detector (0 Suite2p, 1 LCCD, 2 Hybrid (retired), 3 neoSoma, 4 neoSoma CNN 1.0 Light, 5 neoSoma CNN 1.0 Max, 6 Cellpose-SAM, 7 neoSoma CNN 1.0 Max x Cellpose-SAM, 8 Suite2p x Cellpose-SAM)"},
        {"/detection/cellposeImage","Cellpose-SAM input image (mean, enhanced, or max: the maximum projection)"},
        {"/detection/cellposeModel","Cellpose-SAM model file (empty: the downloaded cpsam_v2)"},
        {"/detection/somaWand","Refine neoSoma contours with Magic wand"},
        {"/detection/somaMultiScale","Review candidates at +/-15% soma diameter"},
        {"/detection/cnnDevice","CNN device"},{"/detection/cnnWeights","neoSoma CNN 1.0 Max weights"},
        {"/detection/cnnWeightsSha256","Max weights SHA-256"},
        {"/detection/maxModel","Max model (absent: Max 1.0)"},
        {"/detection/cnnWand","Refine neoSoma CNN 1.0 Light contours with Magic wand"},
        {"/detection/cnnMatchDiameter","Match the neoSoma CNN input to the diameter (coarse imaging)"},
        {"/detection/diameter/0","Diameter Y [px]"},{"/detection/diameter/1","Diameter X [px]"},
        {"/detection/spatialScale","spatial_scale"},{"/detection/highpassNeuropil","spatial_hp_detect"},{"/detection/highpassTime","high_pass"},
        {"/detection/connected","Connected masks"},{"/detection/somaCrop","Soma crop"}
    };
    if(path.rfind("/planes/",0)==0)return "Plane "+path.substr(8)+" extracted (1: yes)";
    const auto it=names.find(path);return it==names.end()?path:it->second;
}
struct Change {std::string field,before,after;};
inline std::vector<Change> differences(const nlohmann::json& before,const nlohmann::json& after){
    std::vector<Change> out;const auto a=before.flatten(),b=after.flatten();
    std::set<std::string> keys;for(auto it=a.begin();it!=a.end();++it)keys.insert(it.key());for(auto it=b.begin();it!=b.end();++it)keys.insert(it.key());
    for(const auto& k:keys){auto x=a.contains(k)?a.at(k):nlohmann::json(),y=b.contains(k)?b.at(k):nlohmann::json();if(x!=y)out.push_back({k,x.dump(),y.dump()});}
    return out;
}
}
