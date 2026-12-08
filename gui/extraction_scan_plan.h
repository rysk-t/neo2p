// neo2p: GPL-3.0-only. Read-only (until Run) background scan preflight.
#pragma once
#include "run_artifacts.h"  // PreviousResults::scan: the current result's calibration
#include "scan_prompt.h"
#include "session.h"

namespace neo2p::core::gui {
struct ExtractionScanPlan {
    std::shared_ptr<std::vector<neo2p::Member>> members;
    std::vector<ScanPrompt> prompts;
    neo2p::preprocess::Options options;
    nlohmann::json rows;
    bool hasPreset=false,newCorrection=false;
    std::string error;

    // `results` (the output folder) and `which` (the planes to run): the current result's scan calibration offered for
    // reuse (Options::scanReuse), each member's estimate taken from it only where nothing it depended
    // on changed. Empty `results`: estimated afresh ("Refresh scan values").
    bool build(const std::vector<std::filesystem::path>& paths,const std::string& preset,
               bool automatic,const std::atomic<bool>& cancel,int threads,
               const std::filesystem::path& results={},const std::vector<int>& which={}){
        using namespace neo2p::preprocess;
        using Json=nlohmann::json;
        try{
            members=std::make_shared<std::vector<neo2p::Member>>();
            if(!neo2p::openSession(paths,0,*members,error)||cancel)return false;
            hasPreset=!preset.empty();
            if(hasPreset){
                Json identity;
                if(!readPreviewPreset(std::filesystem::u8path(preset),options,identity,error))return false;
                if(identity!=previewPresetIdentity(*members)){error="Settings recording identity differs";return false;}
            }
            if(!results.empty()&&!which.empty()){
                std::filesystem::path saved;std::string why;
                if(neo2p::PreviousResults(neo2p::ioPath(results,48)).scan(*members,which,saved,why)&&!saved.empty())
                    options.scanReuse=saved;
            }
            const bool explicitPreset=hasPreset&&(options.sessionPreset||options.scan!=ScanMode::None||options.manualScan.explicitUnidirectional);
            options.scanEvidence=Json::array();
            prompts.resize(members->size());
            for(size_t i=0;i<members->size();++i){
                if(cancel)return false;
                auto& prompt=prompts[i];
                prompt.begin(*(*members)[i].r,explicitPreset,false,&cancel,automatic?1:0,false);
                if(cancel)return false;
                const auto& e=prompt.evidence();
                if(!e.is_object()){error="Cannot inspect scan geometry";return false;}
                options.scanEvidence.push_back(e);
                if(explicitPreset){if(!options.sessionPreset)options.scanChoiceSource.push_back("user");continue;}
                scan::GeometryOverride g;
                bool enable=false;std::string source="off";
                if(prompt.chosen()){
                    g=prompt.choice();enable=g.bidirectional;source=prompt.origin();
                    if(source=="image")g.detectBidirectional=true;
                }else if(automatic&&e.value("source",std::string())=="metadata"){
                    // Auto has the same semantics as CLI auto: known
                    // metadata is authoritative, not replaced by the image.
                    enable=e.value("metadata_bidirectional",false);
                    if(enable)g.bidirectional=g.detectBidirectional=true;
                    source="metadata";
                }else if(automatic){
                    // Keep the requested Auto mode for a negative/unresolved
                    // image, even though no correction will be applied.
                    g.bidirectional=g.detectBidirectional=true;source="image";
                }
                options.memberScan.push_back(g);
                options.memberScanEnabled.push_back(enable);
                options.scanChoiceSource.push_back(source);
                newCorrection|=enable;
            }
            if(newCorrection)options.scan=ScanMode::Auto;
            // This uses exactly the same scan calibrator, frames, kernels,
            // per-member consent and estimates as the eventual pipeline.
            // No calibration, motion or choice file is written in preflight.
            Chain chain(*members,1);std::string report;
            if(!chain.calibrate(options,{},report,error,cancel,threads)||cancel)return false;
            rows=chain.scanDirections();
            for(size_t i=0;i<prompts.size();++i)
                rows[i]["pending_choice"]=prompts[i].pending();
            return true;
        }catch(const std::exception& e){error=e.what();return false;}
    }
};
} // namespace neo2p::core::gui
