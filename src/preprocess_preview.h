// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE).
#pragma once
#include "preprocess.h"
#include "view_scan.h"

namespace neo2p::preprocess {

// Display-only, single-lane movie in TYX order, in the units of the input
// movie. Mapped TIFF and seekable NPY: never load the entire movie.
class ExternalMovie {
public:
    ExternalMovie()=default;
    ExternalMovie(const ExternalMovie&)=delete;
    ExternalMovie& operator=(const ExternalMovie&)=delete;
    ~ExternalMovie();
    bool open(const std::filesystem::path& path,std::string& err);
    bool read(int t,float* out) const;
    int W=0,H=0,T=0;
private:
    HANDLE file_=INVALID_HANDLE_VALUE,map_=nullptr;
    const uint8_t* data_=nullptr;
    uint64_t size_=0,offset_=0;
    int bits_=0,format_=0;
    bool bigEndian_=false;
    std::vector<uint64_t> pages_;
};

enum class PreviewBuffer { RAM, OnDemand };
class PreviewFrames;
struct PreviewRequest {
    std::shared_ptr<const core::vproc::Recording> recording;
    std::filesystem::path reference,external,scanFile,motionFile;
    std::filesystem::path deepcadInput,deepcadOutput,deepcadMask;
    std::shared_ptr<core::vproc::ViewScan> deepcadScan;
    nlohmann::json deepcadSourceIdentity,deepcadMotionIdentity;
    int begin=0,count=64,z=0,path=0,lane=0;
    double memoryGiB=4.;
    PreviewBuffer buffer=PreviewBuffer::RAM; // headless API retains materialized default; GUI defaults to OnDemand
    // Preview budget excludes the DeepCAD subprocess and OS file cache.
    ScanMode scan=ScanMode::None;
    scan::GeometryOverride geometry;
    scan::PhaseKernel kernel=scan::PhaseKernel::Short;
    bool motion=false;
    Filters filters;
};
struct PreviewResult {
    int W=0,H=0,begin=0,frameCount=0;
    std::shared_ptr<PreviewFrames> source; // non-null only for on-demand results
    int count()const{return source?frameCount:int(before.size());}
    std::vector<std::vector<float>> before,after;
    // One row-packed observation mask per displayed frame. Empty mask means
    // all pixels observed for a present frame; empty movie frame is absent.
    std::vector<std::vector<uint64_t>> beforeInvalid,afterInvalid;
    std::shared_ptr<core::vproc::ViewScan> scan;
    bool motionCompatible=false,motionApplied=false;
    std::string motionStatus,notice;
    nlohmann::json shot;
    nlohmann::json motionIdentity,sourceIdentity;
};
struct PreviewMemoryPlan{int count=0,lo=0,hi=0,maxFrames=0;double requiredGiB=0;};
bool previewMemoryPlan(int W,int H,int T,int begin,int count,const Filters&,double budgetGiB,PreviewMemoryPlan&,std::string& err);
bool previewDemandMemoryPlan(int W,int H,int T,int begin,int count,const Filters&,double budgetGiB,PreviewMemoryPlan&,std::string& err);
bool preview(const PreviewRequest& q,PreviewResult& result,const std::atomic<bool>& cancel,std::string& err);
struct PreviewSeries { std::vector<float> before,after;std::vector<int> beforeCount,afterCount; };
bool previewMeans(const PreviewResult&,int first,int count,PreviewSeries&,const std::atomic<bool>&,std::string& err,std::atomic<int>* progress=nullptr);
enum class PreviewProjection { Mean,Std,Max };
// Projection over the whole displayed interval with observed pixels only.
bool previewProjection(const PreviewResult&,PreviewProjection,PreviewSeries&,const std::atomic<bool>&,std::string& err,std::atomic<int>* progress=nullptr);
bool previewTraces(const PreviewResult&,int x,int y,int radius,PreviewSeries&,const std::atomic<bool>&,std::string& err,std::atomic<int>* progress=nullptr,bool circular=false);
// These are the GUI's displayed quantities (not the padded filter backing).
// NaN denotes no observed sample. Optional counts expose the actual denominator.
std::vector<float> previewMean(const PreviewResult&,bool after,int first,int count,std::vector<int>* counts=nullptr);
std::vector<float> previewTrace(const PreviewResult&,bool after,int x,int y,int radius,std::vector<int>* counts=nullptr);


// Export the entire selected member/lane using the same scan and motion
// calibration as the verified preview (not a sequence of independently fitted windows).
bool exportDeepCadPreview(const PreviewRequest&,const PreviewResult&,
    const std::filesystem::path& input,const std::filesystem::path& mask,
    std::string& fp,const std::atomic<bool>& cancel,std::string& err,nlohmann::json* guards=nullptr);

// Saved settings are for the complete recording, not just the displayed window.
// The calibration file name is immutable per fingerprint; external movies are
// comparison-only, not executable denoising settings.
nlohmann::json recordingIdentity(const core::vproc::Recording& r);
nlohmann::json previewPresetIdentity(const std::vector<neo2p::Member>& members);
bool saveSessionPreviewPreset(const std::vector<neo2p::Member>& members,const Options& options,
    std::filesystem::path& file,std::string& err);
bool savePreviewPreset(const PreviewRequest& q,const PreviewResult& result,const std::string& name,
                       std::filesystem::path& file,std::string& err);
bool readPreviewPreset(const std::filesystem::path& file,Options& options,nlohmann::json& identity,
                       std::string& err);
} // namespace neo2p::preprocess
