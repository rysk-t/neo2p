// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include "detect.h"
#include "extract.h"
#include "preprocess.h"
#include <nlohmann/json.hpp>
#include <cmath>
#include <algorithm>
#include <cctype>

namespace neo2p {
// Detector-specific classifiers require the corresponding scores. Preserve explicit alternatives, including Off.
inline bool detectorClassifier(const std::string& selected) {
    return selected == kSomaClassifier || selected == kCnnClassifier;
}

inline std::string compatibleClassifier(DetectMethod method, const std::string& selected, const std::string& beforeSoma) {
    if (!detectorClassifier(selected) || (selected == kSomaClassifier && method == DetectMethod::NeoSoma) ||
        (selected == kCnnClassifier && method == DetectMethod::NeoSomaCnn)) return selected;
    if (choosesCells(method) || detectorClassifier(beforeSoma)) return {};
    return beforeSoma;
}

// A detector switch selects the matching default. Reapplying a detector keeps explicit user choices.
inline std::string switchedClassifier(DetectMethod previous, DetectMethod next, const std::string& selected,
                                      const std::string& beforeSoma) {
    if (previous != next) {
        if (choosesCells(next)) return {};  // already ranked and selected by the CNN, or Cellpose-SAM's masks
        if (next == DetectMethod::NeoSoma) return kSomaClassifier;
        if (choosesCells(previous) && selected.empty() && !detectorClassifier(beforeSoma)) return beforeSoma;
    }
    return compatibleClassifier(next, selected, beforeSoma);
}

inline nlohmann::json portableSignalSettings(nlohmann::json j,bool known,double ux,double uy,
                                             const std::vector<std::filesystem::path>& recordingRoots,
                                             const std::vector<std::filesystem::path>& classifierRoots={}){
    auto diameter=j.at("detection").at("diameter"),margin=j.at("margin");
    if(known){
        for(int i=0;i<2;++i)diameter[i]=diameter[i].get<double>()*(i?ux:uy);
        for(int i=0;i<4;++i)margin[i]=margin[i].get<double>()*(i<2?uy:ux);
    }
    j["geometry"]={{"units",known?"um":"px"},{"diameter",diameter},{"margin",margin},{"source_pixel_um",{uy,ux}}};
    j.erase("detectArea");  // a recording's own (drawn on its image): not a preset's
    if(j.contains("registration"))j["registration"].erase("file");
    const auto normalized=[](const std::filesystem::path& path){
            auto text=std::filesystem::absolute(path).lexically_normal().generic_u8string();
#ifdef _WIN32
            std::transform(text.begin(),text.end(),text.begin(),[](unsigned char c){return char(std::tolower(c));});
#endif
            return std::filesystem::u8path(text);
    };
    const auto dependent=[&](const std::string& value){
        if(value.empty()||value.rfind("builtin:",0)==0||value=="none")return false;
        const auto p=normalized(std::filesystem::u8path(value));
        for(const auto& root:recordingRoots){
            if(root.empty())continue;
            auto rel=p.lexically_relative(normalized(root));
            if(!rel.empty()&&*rel.begin()!="..")return true;
        }
        for(const auto& part:p)if(part=="_run_artifacts"||part=="_cached")return true;
        return false;
    };
    const auto classifier=j.value("classifier",std::string());
    bool globalClassifier=false;
    if(!classifier.empty()&&classifier.rfind("builtin:",0)!=0)
        for(const auto& root:classifierRoots)if(!root.empty()&&normalized(std::filesystem::u8path(classifier)).parent_path()==normalized(root))globalClassifier=true;
    // Omitted means keep the destination's classifier; empty explicitly means off.
    if(!globalClassifier&&dependent(classifier))j.erase("classifier");
    if (j["detection"].contains("cnnWeights") && dependent(j["detection"].at("cnnWeights").get<std::string>())) {
        // An empty path is the built-in model. The hash stays, so that it is not used in place of another one.
        j["detection"]["cnnWeights"] = "";
    }
    // (the downloaded model, an empty path, is found again on the other PC)
    if (j["detection"].contains("cellposeModel") && dependent(j["detection"].at("cellposeModel").get<std::string>()))
        j["detection"]["cellposeModel"] = "";
    auto& model=j["filters"]["deepcad"]["model"];
    if(model.is_string()&&dependent(model.get<std::string>()))model="";
    return j;
}
inline nlohmann::json presetGeometry(nlohmann::json j,bool known,double ux,double uy){
    if(!j.contains("geometry")||j["geometry"].value("units",std::string())!="um"||!known)return j;
    const auto& g=j.at("geometry");
    const auto px=[](double v){return int(std::lround(std::clamp(v,0.,1e6)));};
    for(int i=0;i<2;++i)j["detection"]["diameter"][i]=std::max(1,px(g["diameter"][i].get<double>()/(i?ux:uy)));
    for(int i=0;i<4;++i)j["margin"][i]=px(g["margin"][i].get<double>()/(i<2?uy:ux));
    const int scale=j["detection"].value("spatialScale",0);
    if(scale>0){
        const double area=g["source_pixel_um"][0].get<double>()*g["source_pixel_um"][1].get<double>()/(ux*uy);
        j["detection"]["spatialScale"]=std::clamp(int(std::lround(scale+.5*std::log2(area))),1,4);
    }
    return j;
}
// Explicit schemas: no recording paths, frame rate, selected planes or output
// directory are part of a reusable preset. History adds those separately.
inline nlohmann::json detectionSettings(const DetectOptions& o){
    nlohmann::json j;
#define FIELD(k) j[#k]=o.k
    FIELD(diameter);FIELD(highpassTime);FIELD(thresholdScaling);FIELD(rawNoiseFloorRatio);FIELD(rawNoiseFloorQuantile);
    FIELD(retainNoiseMaps);FIELD(maxRois);FIELD(highpassNeuropil);FIELD(spatialScale);FIELD(maxOverlap);
    FIELD(somaCrop);FIELD(connected);FIELD(npixNormMin);FIELD(npixNormMax);FIELD(lccdThreshold);
    FIELD(lccdRadius);FIELD(lccdMeanImage);FIELD(somaThreshold);
    j["somaPolarity"]=somaPolarityName(o.somaPolarity);
    if (usesCnn(o.method) || o.cnnDevice != CnnDevice::Auto)
        j["cnnDevice"] = cnnDeviceName(o.cnnDevice);
    if (usesMax(o.method)) {
        j["cnnWeights"] = o.cnnWeights;
        if (!o.cnnWeightsSha256.empty()) j["cnnWeightsSha256"] = o.cnnWeightsSha256;
        // Only when another than the default: settings of Max 1.0 stay as they were before there was a choice.
        if (o.cnnModel != CnnModel::Max10) j["maxModel"] = cnnModelId(o.cnnModel);
    }
    if (usesCellpose(o.method)) {
        j["cellposeImage"] = cellposeImageName(o.cellposeImage);
        j["cellposeModel"] = o.cellposeModel;
    }
    if (o.method == DetectMethod::NeoSoma || o.somaWand != DetectOptions{}.somaWand) j["somaWand"] = o.somaWand;
    if (o.method == DetectMethod::NeoSoma || o.somaWandGrow) j["somaWandGrow"] = o.somaWandGrow;
    if (supportsSomaScales(o.method) || o.somaMultiScale != DetectOptions{}.somaMultiScale)
        j["somaMultiScale"] = o.somaMultiScale;
    if (o.method == DetectMethod::NeoSomaCnn || o.cnnWand != DetectOptions{}.cnnWand) j["cnnWand"] = o.cnnWand;
    // For Max only when on: its settings with the option off stay as they were before Max had it.
    if (o.method == DetectMethod::NeoSomaCnn || o.cnnMatchDiameter) j["cnnMatchDiameter"] = o.cnnMatchDiameter;
#undef FIELD
    j["method"]=int(o.method);return j;
}
inline void readDetectionSettings(const nlohmann::json& j,DetectOptions& o){
#define FIELD(k) if(j.contains(#k))j.at(#k).get_to(o.k)
    if(j.contains("diameter"))for(int i=0;i<2;++i)o.diameter[i]=j.at("diameter").at(i).get<double>();
    FIELD(highpassTime);FIELD(thresholdScaling);FIELD(rawNoiseFloorRatio);FIELD(rawNoiseFloorQuantile);
    FIELD(retainNoiseMaps);FIELD(maxRois);FIELD(highpassNeuropil);FIELD(spatialScale);FIELD(maxOverlap);
    FIELD(somaCrop);FIELD(connected);FIELD(npixNormMin);FIELD(npixNormMax);FIELD(lccdThreshold);
    FIELD(lccdRadius);FIELD(lccdMeanImage);FIELD(somaThreshold);
#undef FIELD
    // Preserve the explicitly requested dark-core pass in earlier presets; otherwise the current default.
    const auto polarity = j.value("somaPolarity", std::string(j.value("somaDarkCores", false) ? "both" : somaPolarityName(DetectOptions{}.somaPolarity)));
    if (!parseSomaPolarity(polarity, o.somaPolarity)) throw std::runtime_error("Invalid neoSoma polarity");
    const int method = j.value("method", int(o.method));
    if (method < 0 || method > int(lastDetectMethod)) throw std::runtime_error("Invalid detector");
    const bool max = usesMax(DetectMethod(method));
    // Absent in the settings of the other detectors: the mean image and the downloaded model.
    if (!parseCellposeImage(j.value("cellposeImage", std::string(cellposeImageName(DetectOptions{}.cellposeImage))), o.cellposeImage))
        throw std::runtime_error("Invalid Cellpose-SAM image");
    o.cellposeModel = usesCellpose(DetectMethod(method)) ? j.value("cellposeModel", std::string()) : std::string();
    o.cellposeLoaded.reset();
    o.cellposeProjections.reset();
    if (!parseCnnDevice(j.value("cnnDevice", std::string(max ? "cpu" : "auto")), o.cnnDevice))
        throw std::runtime_error("Invalid neoSoma CNN device");
    o.cnnWeights = max ? j.value("cnnWeights", std::string()) : std::string();
    o.cnnWeightsSha256 = max ? j.value("cnnWeightsSha256", std::string()) : std::string();
    o.residualModel.reset();
    o.max11Model.reset();
    o.cnnModel = CnnModel::Max10;
    if (max && j.contains("maxModel") && !parseCnnModel(j.at("maxModel").get<std::string>(), o.cnnModel))
        throw std::runtime_error("Invalid Max model");
    o.somaWand = j.value("somaWand", DetectOptions{}.somaWand);
    o.somaWandGrow = j.value("somaWandGrow", DetectOptions{}.somaWandGrow);
    o.somaMultiScale = j.value("somaMultiScale", DetectOptions{}.somaMultiScale);
    o.cnnWand = j.value("cnnWand", DetectOptions{}.cnnWand);
    // Absent in earlier settings: off, the native image as before.
    o.cnnMatchDiameter = j.value("cnnMatchDiameter", DetectOptions{}.cnnMatchDiameter);
    if (o.cnnMatchDiameter && !usesCnn(DetectMethod(method)))
        throw std::runtime_error("cnnMatchDiameter applies to neoSoma CNN 1.0 Light and Max only");
    o.method = DetectMethod(method);
}
inline nlohmann::json extractionSettings(const ExtractOptions& o){
    nlohmann::json j;
#define FIELD(k) j[#k]=o.k
    FIELD(neuropilCoefficient);FIELD(innerNeuropilRadius);FIELD(minNeuropilPixels);FIELD(lamPercentile);
    FIELD(allowOverlap);FIELD(winBaseline);FIELD(sigBaseline);
#undef FIELD
    j["rawMode"]=int(o.rawMode);return j;
}
inline void readExtractionSettings(const nlohmann::json& j,ExtractOptions& o){
#define FIELD(k) if(j.contains(#k))j.at(#k).get_to(o.k)
    FIELD(neuropilCoefficient);FIELD(innerNeuropilRadius);FIELD(minNeuropilPixels);FIELD(lamPercentile);
    FIELD(allowOverlap);FIELD(winBaseline);FIELD(sigBaseline);
#undef FIELD
    int mode=j.value("rawMode",int(o.rawMode));if(mode<0||mode>2)throw std::runtime_error("Invalid extraction mode");o.rawMode=RawExtractMode(mode);
}
inline nlohmann::json filterSettings(const preprocess::Filters& f){
    return {{"xy",int(f.xy)},{"time",int(f.time)},{"x",f.x},{"y",f.y},{"t",f.t},{"scope",int(f.scope)},
        {"llr",int(f.llr)},{"llrPatch",f.llrPatch},{"gat",f.gat},{"deepcad",preprocess::deepCadSettings(f.deepcad)}};
}
inline preprocess::Filters readFilterSettings(const nlohmann::json& j){
    preprocess::Filters f;f.xy=preprocess::FilterKind(j.at("xy").get<int>());f.time=preprocess::FilterKind(j.at("time").get<int>());
    f.x=j.at("x");f.y=j.at("y");f.t=j.at("t");f.scope=preprocess::FilterScope(j.at("scope").get<int>());
    f.llr=denoise::Method(j.at("llr").get<int>());f.llrPatch=j.at("llrPatch");f.gat=j.at("gat");
    f.deepcad=preprocess::readDeepCadSettings(j.at("deepcad"));
    std::string err;if(int(f.xy)<0||int(f.xy)>3||int(f.time)<0||int(f.time)>3||int(f.scope)<0||int(f.scope)>3||!f.valid(err))throw std::runtime_error("Invalid denoise settings: "+err);
    return f;
}
template<class Options> nlohmann::json signalSettings(const Options& o,int maxBins,int xbin){
    return {{"version",1},{"tau",o.tau},{"nbinned",maxBins},{"binSize",o.binSize},{"xbin",xbin},
        {"denoise",o.denoise},{"denoiseBlock",o.denoiseBlock},{"margin",o.margin},{"marginMode",o.marginAuto?"auto":"manual"},{"detectArea",o.detectArea.polygons},{"minDiameterUm",o.minDiameterUm},
        {"classifier",o.classifier},{"detection",detectionSettings(o.detect)},{"extraction",extractionSettings(o.extract)},
        {"filters",filterSettings(o.preprocessing.filters)}};
}
template<class Options> void readSignalSettings(const nlohmann::json& j,Options& o,int& xbin){
    if(j.at("version")!=1)throw std::runtime_error("Unsupported settings version");
    o.tau=j.at("tau");o.nbinned=j.at("nbinned");o.binSize=j.at("binSize");xbin=j.at("xbin");
    o.denoise=j.at("denoise");o.denoiseBlock=j.at("denoiseBlock");o.minDiameterUm=j.at("minDiameterUm");
    if(j.contains("classifier"))o.classifier=j.at("classifier");
    for(int i=0;i<4;++i)o.margin[i]=j.at("margin").at(i).get<int>();
    // (settings from before 2026-12-22 have no mode: the px in them were given)
    const auto marginMode=j.value("marginMode",std::string("manual"));
    if(marginMode!="auto"&&marginMode!="manual")throw std::runtime_error("Invalid margin mode");
    o.marginAuto=marginMode=="auto";
    // (settings from before the area, and presets, have none: the area set stays)
    if(j.contains("detectArea")){
        DetectArea area;j.at("detectArea").get_to(area.polygons);
        for(const auto& polygon:area.polygons){
            if(polygon.size()<3)throw std::runtime_error("Invalid detection area");
            for(const auto& v:polygon)if(!std::isfinite(v[0])||!std::isfinite(v[1]))throw std::runtime_error("Invalid detection area");
        }
        o.detectArea=std::move(area);
    }
    readDetectionSettings(j.at("detection"),o.detect);readExtractionSettings(j.at("extraction"),o.extract);
    o.preprocessing.filters=readFilterSettings(j.at("filters"));
    if(!(o.tau>0)||o.nbinned<1||std::abs(xbin)<1||std::abs(xbin)>4)throw std::runtime_error("Invalid main settings");
}
}
