#pragma once
// neo2p: GPL-3.0-only. Bind a replay to the result's original data files.
#include "pipeline.h"
#include "run_artifacts.h"
#include <algorithm>
#include <cctype>
#include <fstream>

namespace neo2p {
// The run's record of its recordings: in the plane's ops.json, else in run_index.json (empty: none kept).
inline nlohmann::json resultRecords(const std::filesystem::path& results,const nlohmann::json& ops){
    using nlohmann::json;
    json records=ops.value("recording_index",json::array());
    if(records.empty()&&ops.contains("run_id")){
        std::ifstream in(ioPath(results/"run_index.json"));
        if(in){const auto index=json::parse(in);const auto& runs=index.at("runs");
            const auto id=ops.at("run_id").get<std::string>();
            if(runs.contains(id))records=runs.at(id).value("recordings",json::array());}
    }
    return records;
}
// How the result's run took the pages of each of its recordings (Recording::pageOrder; empty: as before 2026-12-22,
// also where the run kept no record).
inline std::vector<std::string> resultPageOrders(const std::filesystem::path& results,const nlohmann::json& ops){
    std::vector<std::string> v;
    try{
        for(const auto& r:resultRecords(results,ops))
            v.push_back(r.contains("identity")?r.at("identity").value("page_order",std::string()):std::string());
    }catch(const std::exception&){}
    return v;
}
// The Planes by frame the result's run opened its recordings with (the run's record of them; 1: not split; 0: not
// recorded). A run of the command line with --planes-by-frame leaves no choice beside the recording, and the choice
// beside it can be changed after the run, so the recording opened again by itself would not be the run's.
inline int resultPlanesByFrame(const std::filesystem::path& results,const nlohmann::json& ops){
    using nlohmann::json;
    try{
        const json records=resultRecords(results,ops);
        if(records.is_array()&&!records.empty()&&records.front().contains("identity"))
            return std::max(0,records.front().at("identity").value("frames_per_cycle",0));
    }catch(const std::exception&){}
    return 0;
}
// Resolve directories/sequences first: a folder basename is not an identity.
// Relocation requires saved size and modification time; if the original still
// exists, a different file is not a relocation.
inline bool resultRecordingMatches(const std::vector<Member>& members,const std::filesystem::path& results,
                                   const nlohmann::json& ops,std::string& err){
    namespace fs=std::filesystem;
    using nlohmann::json;
    auto path=[](std::string s){std::replace(s.begin(),s.end(),'\\','/');return fs::u8path(s);};
    auto lower=[](std::string s){for(auto& c:s)c=char(std::tolower(static_cast<unsigned char>(c)));return s;};
    auto mismatch=[&](const std::string& detail){err="The recording opened is not the result's: "+detail;return false;};
    json records=resultRecords(results,ops),calibration;
    fs::path calibrationFile;
    if(resolveResultArtifact(ops,results,"scan_calibration_file",calibrationFile)&&!calibrationFile.empty()){
        std::ifstream in(ioPath(calibrationFile));if(in)calibration=json::parse(in);
    }
    if(!records.empty()&&records.size()!=members.size())return mismatch("member count differs");
    const auto orders=resultPageOrders(results,ops);
    for(size_t k=0;k<members.size();++k)
        if((k<orders.size()?orders[k]:std::string())!=members[k].r->pageOrder)
            return err="The result was made with this recording's pages taken as other slices and frames: Run again",false;
    for(size_t k=0;k<members.size();++k){
        const auto actual=members[k].r->dataFiles();json expected=json::array();
        if(!records.empty()){
            const auto& record=records.at(k);
            if(record.contains("identity"))expected=record.at("identity").at("files");
            else if(record.contains("data_files"))for(const auto& f:record.at("data_files"))
                expected.push_back(f.is_string()?json{{"path",f}}:f);
        }
        if(calibration.contains("members")&&k<calibration.at("members").size()){
            const auto& member=calibration.at("members").at(k);
            if(member.contains("file_identity")){
                json files=json::array();
                for(size_t i=0;i<member.at("files").size();++i){
                    auto f=member.at("file_identity").at(i);f["path"]=member.at("files").at(i);files.push_back(f);
                }
                // Calibration has sizes/timestamps even in older run indexes.
                if(expected.empty()||!expected.front().contains("bytes"))expected=std::move(files);
            }
        }
        if(expected.empty()){
            std::string name;
            if(ops.contains("filelist")&&k<ops.at("filelist").size())name=ops.at("filelist").at(k).get<std::string>();
            else if(members.size()==1)name=ops.value("recording",std::string());
            if(name.empty())return mismatch("result has no recording identity");
            auto saved=path(name);
            // Legacy ops name only the first file of a numbered TIFF sequence.
            const auto ext=lower(saved.extension().u8string()),stem=saved.stem().u8string();
            const bool sequence=(ext==".tif"||ext==".tiff")&&!stem.empty()&&std::isdigit(static_cast<unsigned char>(stem.back()));
            std::error_code ec;
            if(fs::is_directory(ioPath(saved),ec)){
                for(const auto& f:actual)expected.push_back({{"path",(saved/f.filename()).u8string()}});
            }else if(actual.size()>1&&sequence){
                bool anchor=false;for(const auto& f:actual)anchor|=lower(f.filename().u8string())==lower(saved.filename().u8string());
                if(!anchor)return mismatch("TIFF sequence does not include the recorded file");
                for(const auto& f:actual)expected.push_back({{"path",(saved.parent_path()/f.filename()).u8string()}});
            }else{
                json f={{"path",name}};
                if(ops.contains("recording_bytes"))f["bytes"]=ops.at("recording_bytes");
                if(ops.contains("recording_modified"))f["modified"]=ops.at("recording_modified");
                expected.push_back(f);
            }
        }
        if(expected.size()!=actual.size())return mismatch("data file count differs");
        for(size_t i=0;i<actual.size();++i){
            const auto& saved=expected.at(i);const auto original=path(saved.at("path").get<std::string>());
            const auto current=ioPath(actual[i]);std::error_code ec;
            if(lower(original.filename().u8string())!=lower(actual[i].filename().u8string()))return mismatch("data file name differs");
            const bool exists=fs::is_regular_file(ioPath(original),ec);
            if(exists&&!fs::equivalent(ioPath(original),current,ec))return mismatch("original path points to a different file");
            json size=saved.value("bytes",json()),modified=saved.value("modified",json());
            if(size.is_null()&&exists)size=fs::file_size(ioPath(original));
            if(size.is_null()||size!=fs::file_size(current))return mismatch("data file size differs or is unavailable");
            if(!modified.is_null()&&modified!=fs::last_write_time(current).time_since_epoch().count())return mismatch("data file modification time differs");
            if(!exists&&modified.is_null())return mismatch("relocated recording has no saved modification time");
        }
    }
    return true;
}
} // namespace neo2p
