// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE).
#include "preprocess.h"
#include "run_path.h"
#include "finite_bits.h"
#include "session.h"
#include "scan_recording.h"
#include "npy.h"
#include "denoise_llr_json.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <deque>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace neo2p::preprocess {
using namespace core::vproc;
using core::Frame;
using core::motion::ThreadPool;
using nlohmann::json;
namespace fs=std::filesystem;
namespace {
const char* kind(FilterKind k) {
    switch(k){case FilterKind::Gaussian:return "gaussian";case FilterKind::Mean:return "mean";case FilterKind::Median:return "median";default:return "none";}
}
std::vector<std::string> files(const Recording& r) {
    std::vector<std::string> v;
    for(const auto& f:r.dataFiles())v.push_back(fs::absolute(f).lexically_normal().u8string());
    return v;
}
json fileIdentity(const Recording& r) {
    json a=json::array();
    for(const auto& p:r.dataFiles()) {
        std::error_code ec1,ec2;const auto n=fs::file_size(p,ec1);const auto t=fs::last_write_time(p,ec2);
        a.push_back({{"bytes",ec1?json(nullptr):json(n)},
                     {"modified",ec2?json(nullptr):json(t.time_since_epoch().count())}});
    }
    return a;
}
std::vector<std::string> normalized(const json& j) {
    std::vector<std::string> v;
    for(const auto& s:j) v.push_back(fs::absolute(fs::u8path(s.get<std::string>())).lexically_normal().u8string());
    return v;
}
json geometryJson(const scan::ScanGeometry& g,int first) {
    json j={{"width",g.width},{"height",g.height},{"lines_per_frame",g.linesPerFrame},
            {"bidirectional",g.bidirectional},{"dwell",g.dwell},{"first_ordinal",first},{"source",g.source}};
    if(g.source.find("user-assumed")==0)j["first_direction"]=g.firstDirection;
    return j;
}
bool matchesGeometry(const json& a,const scan::ScanGeometry& g,int first) {
    if(a.at("width")!=g.width||a.at("height")!=g.height||a.at("lines_per_frame")!=g.linesPerFrame||
       a.at("bidirectional")!=g.bidirectional) return false;
    if(a.contains("first_ordinal") && a.at("first_ordinal")!=first)return false;
    if(a.value("first_direction",0)!=g.firstDirection)return false;
    if(a.contains("first_direction")!=(g.source.find("user-assumed")==0))return false;
    const auto dw=a.at("dwell").get<std::array<std::vector<double>,2>>();
    for(int d=0;d<2;++d) {
        if(dw[d].size()!=g.dwell[d].size())return false;
        for(size_t x=0;x<dw[d].size();++x)
            if(!std::isfinite(dw[d][x])||std::abs(dw[d][x]-g.dwell[d][x])>1e-9)return false;
    }
    return true;
}
scan::ScanEstimate decodeEstimate(const json& j) {
    scan::ScanEstimate e;
    e.apply=j.at("applied").get<bool>();e.phaseOnly=j.at("phase_only").get<bool>();
    e.tau=j.at("applied_tau").get<double>();
    e.method=j.value("method",std::string());e.fallback=j.value("fallback",std::string());
    if(e.apply)e.delay=j.at(e.phaseOnly?"applied_effective_phase":"applied_delta").get<double>();
    if(!std::isfinite(e.delay)||!std::isfinite(e.tau)||std::abs(e.delay)>10||e.tau<0||e.tau>4||
       (e.phaseOnly&&e.tau!=0)||(!e.apply&&e.tau!=0))throw std::runtime_error("invalid scan calibration coefficients");
    if(e.tau>0&&!scanTauEvidenceAgrees(j))throw std::runtime_error("saved tau lacks agreeing independent estimates; estimate again");
    return e;
}
std::vector<double> gaussian(double sigma) {
    if(sigma<=0)return {1};
    const int r=int(std::ceil(3*sigma));
    std::vector<double> k(size_t(2*r+1));double s=0;
    for(int i=-r;i<=r;++i)s+=(k[size_t(i+r)]=std::exp(-.5*i*i/(sigma*sigma)));
    for(double& x:k)x/=s;
    return k;
}
float median(std::vector<float>& a) {
    const size_t n=a.size(),m=n/2;
    std::nth_element(a.begin(),a.begin()+m,a.end());
    const float hi=a[m];
    return n%2?hi:(*std::max_element(a.begin(),a.begin()+m)+hi)*.5f;
}
bool writeJson(const fs::path& p,const json& j) {
    std::string err;if(!checkRunFile(p,err))return false;
    std::ofstream f(ioPath(p));f<<j.dump(2)<<'\n';f.close();return bool(f);
}
}

bool Filters::valid(std::string& err)const {
    auto odd=[](double a,double max){return std::isfinite(a)&&a>=1&&a<=max&&a==int(a)&&(int(a)&1);};
    if(xy==FilterKind::Gaussian && (!(std::isfinite(x)&&std::isfinite(y)&&x>=0&&y>=0&&x<=16&&y<=16&&(x>0||y>0))))
        return err="spatial Gaussian: each sigma 0..16, at least one >0",false;
    if(xy==FilterKind::Median && (!odd(x,31)||!odd(y,31)))return err="spatial median: odd widths 1..31",false;
    if(xy==FilterKind::Mean)return err="spatial mean not supported",false;
    if(time==FilterKind::Gaussian && (!(std::isfinite(t)&&t>0&&t<=21)))return err="time Gaussian sigma 0..21 (positive)",false;
    if((time==FilterKind::Mean||time==FilterKind::Median)&&!odd(t,129))return err="temporal window: odd size 1..129",false;
    if(llr!=denoise::Method::None&&(xy!=FilterKind::None||time!=FilterKind::None))
        return err="choose LLR/Wiener or XY/T filters, not both",false;
    if(llr!=denoise::Method::None&&(llrPatch<2||llrPatch>128))return err="LLR patch side: 2..128 pixels",false;
    if(deepcad.enabled&&(gat||xy!=FilterKind::None||time!=FilterKind::None||llr!=denoise::Method::None))
        return err="DeepCAD-RT cannot combine with other denoising or GAT",false;
    if(!deepcad.valid(err))return false;
    if(gat&&(!configured()||(xy!=FilterKind::None&&time!=FilterKind::None)))
        return err="GAT requires exactly one denoise method",false;
    return true;
}
bool setDenoiseMethod(Filters& f,const std::string& method,std::string& err) {
    Filters o;o.scope=f.scope;
    std::string m=method;
    if(m.compare(0,4,"gat-")==0){o.gat=true;m.erase(0,4);}
    if(m=="none"){}
    else if(m=="deepcad-rt")o.deepcad.enabled=true;
    else if(m=="wiener")o.llr=denoise::Method::Wiener;
    else if(m=="mp"||m=="mp-hard")o.llr=denoise::Method::MpHard;
    else if(m=="optimal")o.llr=denoise::Method::Optimal;
    else if(m=="xy-gaussian"){o.xy=FilterKind::Gaussian;o.x=o.y=1;}
    else if(m=="xy-median"){o.xy=FilterKind::Median;o.x=o.y=3;}
    else if(m=="time-gaussian"){o.time=FilterKind::Gaussian;o.t=1;}
    else if(m=="time-median"){o.time=FilterKind::Median;o.t=3;}
    else return err="unknown denoise method: "+method,false;
    if(!o.valid(err))return false;
    f=o;return true;
}
bool parseFilterScope(const std::string& text,FilterScope& s){
    if(text=="detect")s=FilterScope::Detect;
    else if(text=="signal"||text=="both")s=FilterScope::Signal;
    else if(text=="extract")s=FilterScope::Extract;
    else if(text=="none")s=FilterScope::None;
    else return false;
    return true;
}
const char* signalDenoiseWarning(){
    return "WARNING: in the F / spks bias evaluation, signal-scope denoising methods performed worse than none. "
           "Prefer detect scope (F/Fneu/spks from unfiltered signal).";
}
bool signalFiltered(const json& prep){
    const auto f=prep.value("filters",json::object());
    FilterScope scope;
    return parseFilterScope(f.value("scope",std::string()),scope)&&usesExtraction(scope)&&
        (f.value("xy",std::string("none"))!="none"||f.value("time",std::string("none"))!="none"||
         f.value("llr",std::string("none"))!="none"||f.value("deepcad",json::object()).value("enabled",false));
}
bool summaryFiltered(const json& prep){
    const auto f=prep.value("filters",json::object());
    if(f.contains("summary_movie")){
        // The mean's provenance, not the movie used for ROI traces, is
        // authoritative for day alignment. Reject unknown provenance.
        return f.at("summary_movie")!="registered";
    }
    FilterScope scope;
    return parseFilterScope(f.value("scope",std::string()),scope)&&scope==FilterScope::Signal&&signalFiltered(prep);
}
json settings(const Options& o,const std::string& fp) {
    json j={{"scan",o.scan==ScanMode::Auto?"auto":o.scan==ScanMode::File?"file":"none"},{"scan_fingerprint",fp},
        {"scan_file",o.scanFile.u8string()},{"scan_frames_per_member",o.scan==ScanMode::None&&o.scanFrames==400?500:o.scanFrames},
        {"filters",{{"xy",kind(o.filters.xy)},{"x",o.filters.x},{"y",o.filters.y},{"time",kind(o.filters.time)},
        {"t",o.filters.t},{"scope",filterScopeName(o.filters.scope)},
        {"use_for_detection",o.filters.detect()},{"use_for_roi_extraction",o.filters.extract()},
        {"summary_movie",o.filters.detect()&&o.filters.extract()?"filtered":"registered"},
        {"saved_movie",o.filters.extract()?"filtered":"registered"},
        {"spatial_edge","repeat"},{"time_edge","truncate and renormalize; no crossing members; missing center stays missing"}}},
        {"align_file",o.alignFile.u8string()},{"align_reference",o.alignReference.u8string()},{"noise_pairs",o.noisePairs},
        {"order",fp.empty()?json::array({"legacy raw integer read","legacy motion","xbin and AD zero","day alignment","filter or detection denoise","detection and extraction"}):
            json::array({"unclipped float and AD zero","plane/lane","exclude gaps","scan inverse","fill gaps","motion","xbin","day alignment","filter or detection denoise","detection and extraction"})}};
    if(o.manualScan.bidirectional)j["manual_scan_geometry"]={{"forward_parity",std::max(0,o.manualScan.forwardParity)},
        {"fill_time",o.manualScan.estimateFill?json("auto"):json(std::max(0.,o.manualScan.fillTime))}};
    if(o.scan!=ScanMode::None)j["scan_kernel"]=o.scanKernel==scan::PhaseKernel::Long?"long":"short";
    if(o.manualScan.detectBidirectional)j["manual_scan_geometry"]["bidirectional"]="auto";
    if(o.manualScan.explicitUnidirectional)j["manual_scan_geometry"]={{"bidirectional",false}};
    if(o.filters.configured()){
        j["filters"]["llr"]=denoise::name(o.filters.llr);
        if(o.filters.llr!=denoise::Method::None)j["filters"]["llr_patch"]=o.filters.llrPatch;
        j["filters"]["gat"]=o.filters.gat;
        if(o.filters.deepcad.enabled){
            j["filters"]["deepcad"]=deepCadSettings(o.filters.deepcad);
            j["filters"]["spatial_edge"]="member/lane tiles; tail aligned";
            j["filters"]["time_edge"]="no crossing members; nearest network-valid context within split during train, within member during infer; excluded frames copied, acquired frames retained downstream";
        }
        if(o.filters.extract())j["signal_denoise_warning"]=signalDenoiseWarning();
    }
    if(o.recommended)j["preset"]="recommended (phase-only auto including image-derived geometry, detect time Gaussian sigma=1 frame)";
    return j;
}
std::string fingerprint(const json& j) {
    uint64_t h=14695981039346656037ull;
    for(unsigned char c:j.dump())h=(h^c)*1099511628211ull;
    std::ostringstream s;s<<std::hex<<std::setfill('0')<<std::setw(16)<<h;return s.str();
}
bool sameScanValues(const json& expected,const json& actual){
    if(!expected.is_object()||!actual.is_object())return false;
    for(const char* key:{"member","member_name","source","status","shift_pixels","band_range_pixels","choice_source",
                          "correction_enabled","resolved_geometry","corrections"}){
        if(expected.contains(key)!=actual.contains(key))return false;
        if(expected.contains(key)&&expected.at(key)!=actual.at(key))return false;
    }
    return expected.contains("resolved_geometry")&&actual.contains("resolved_geometry");
}
struct Chain::ReadScratch {PlaneReader reader;std::vector<float> a,b;std::vector<uint8_t> support,source;};
Chain::~Chain()=default;
Chain::Chain(const std::vector<Member>& m,int xbin):members_(m),W_(m.front().r->W),H_(m.front().r->H),
    T_(m.back().t0+m.back().r->T),xbin_(xbin),cal_(m.size()) {}
size_t Chain::memberAt(int t)const {
    auto it=std::upper_bound(members_.begin(),members_.end(),t,[](int a,const Member& m){return a<m.t0;});
    return it==members_.begin()?0:size_t(it-members_.begin()-1);
}
std::vector<int> Chain::boundaries()const {
    std::vector<int> b;for(const auto& m:members_)b.push_back(m.t0);b.push_back(T_);return b;
}
const scan::ScanGeometry& Chain::geometry(int t)const{return cal_[memberAt(t)].geometry;}
bool Chain::measured(int t,int x,int y)const {
    const size_t m=memberAt(t);const auto& g=cal_[m].geometry;
    const auto& mask=members_[m].r->gapMask;
    const size_t i=size_t(y)*W_+x;
    return g.measured(g.direction(ordinal(t),y),x)&&
        (mask.empty()||!(mask[i>>6]&(uint64_t(1)<<(i&63))));
}
int64_t Chain::ordinal(int t)const {const size_t m=memberAt(t);return int64_t(t-members_[m].t0)+cal_[m].firstOrdinal;}
bool Chain::raw(size_t m,int t,Lane lane,float* out,PlaneReader& rd,const scan::ScanCorrection* shortPhase,int64_t ord)const {
    const auto& r=*members_[m].r;
    if(!r.laneAcquired(t,0,lane.path,lane.channel))return false;
    Recording::ScanReadTiming ts;
    const bool ok=r.readScanPlane(t,0,lane.path*r.adCh+lane.channel,out,rd.buf,rd.own[0],&ts,shortPhase,ord);
    readTiming_[0].fetch_add(int64_t(ts.read*1e9),std::memory_order_relaxed);
    readTiming_[1].fetch_add(int64_t(ts.convert*1e9),std::memory_order_relaxed);
    readTiming_[2].fetch_add(int64_t(ts.fused*1e9),std::memory_order_relaxed);
    return ok;
}

std::unique_ptr<Chain::ReadScratch> Chain::takeScratch()const {
    std::lock_guard<std::mutex> lock(scratchMutex_);
    if(scratch_.empty())return std::make_unique<ReadScratch>();
    auto s=std::move(scratch_.back());scratch_.pop_back();return s;
}
void Chain::giveScratch(std::unique_ptr<ReadScratch> s)const {
    std::lock_guard<std::mutex> lock(scratchMutex_);
    scratch_.push_back(std::move(s));
}

std::string Chain::takeReadTiming()const {
    std::string s="scan frame stages (thread-s):";
    const char* names[]={" read="," convert="," FIR="," warp="," alloc_copy_xbin="};
    for(size_t i=0;i<readTiming_.size();++i)s+=names[i]+std::to_string(readTiming_[i].exchange(0)*1e-9);
    // Called between completed passes; do not retain a frame-sized pool while
    // detection owns its (potentially much larger) binned movie.
    {std::lock_guard<std::mutex> lock(scratchMutex_);scratch_.clear();}
    return s+"\n";
}

bool Chain::calibrate(const Options& o,const fs::path& out,std::string& report,std::string& err,const std::atomic<bool>& cancel,int threads,const fs::path& saveAs,const json* savedCalibration) {
    try {
        useFloat_=o.scan!=ScanMode::None;
        manifest_={{"format","neo2p scan calibration 2"},{"algorithm",scan::correctionAlgorithm(o.scanKernel)},{"members",json::array()}};
        scanDirections_=json::array();
        if(!o.memberScan.empty()&&o.memberScan.size()!=members_.size())return err="scan choices do not match session members",false;
        if(!o.memberScanEnabled.empty()&&o.memberScanEnabled.size()!=members_.size())return err="scan consent does not match session members",false;
        if(!o.scanChoiceSource.empty()&&o.scanChoiceSource.size()!=members_.size())return err="scan choice sources do not match session members",false;
        if(!o.scanEvidence.is_null()&&(!o.scanEvidence.is_array()||o.scanEvidence.size()!=members_.size()))return err="scan evidence does not match session members",false;
        json saved,identity=json::array();
        bool old=false;
        if(o.scan==ScanMode::File) {
            if(savedCalibration)saved=*savedCalibration;
            else{
                std::ifstream f(ioPath(o.scanFile.empty()?out/"scan_calibration.json":o.scanFile));
                if(!f)return err="scan calibration file cannot be read",false;
                f>>saved;
            }
            if(saved.contains("algorithm")&&scanKernelFromJson(saved)!=o.scanKernel)
                return err="scan calibration kernel differs; choose the matching --scan-kernel or estimate again",false;
            old=saved.value("format",std::string())!="neo2p scan calibration 2";
            if(old) {
                if(saved.value("version",0)!=1)return err="unknown scan calibration format",false;
                std::vector<std::string> all;
                for(const auto& m:members_){auto v=files(*m.r);all.insert(all.end(),v.begin(),v.end());}
                if(normalized(saved.at("files"))!=all)return err="scan calibration files differ from recording",false;
                if(saved.contains("metadata")&&!saved["metadata"]["first_scan_ordinal"].is_null()&&
                   saved["metadata"]["first_scan_ordinal"]!=o.firstOrdinal)return err="scan ordinal differs",false;
            } else if(saved.at("members").size()!=members_.size())return err="scan calibration member count differs",false;
        }
        // An earlier calibration offered for reuse (Options::scanReuse): only the new format, the same members and kernel
        json reusable;
        if(o.scan!=ScanMode::File&&useFloat_&&!o.scanReuse.empty()){
            std::ifstream f(ioPath(o.scanReuse));
            reusable=json::parse(f,nullptr,false);
            if(!reusable.is_object()||reusable.value("format",std::string())!="neo2p scan calibration 2"||!reusable.contains("members")||
               !reusable["members"].is_array()||reusable["members"].size()!=members_.size()||!reusable.contains("algorithm")||
               scanKernelFromJson(reusable)!=o.scanKernel){
                report+="scan calibration: saved calibration not reusable (format, members or kernel differ): "+o.scanReuse.u8string()+"\n";
                reusable=json();
            }
        }
        for(size_t m=0;m<members_.size();++m) {
            if(cancel)return err="Canceled",false;
            const auto& r=*members_[m].r;
            auto& c=cal_[m];c.firstOrdinal=std::max(0,o.firstOrdinal);
            const bool enabled=useFloat_&&(o.memberScanEnabled.empty()||o.memberScanEnabled[m]);
            double ns=0;json meta;
            auto manual=o.memberScan.empty()?o.manualScan:o.memberScan[m];
            if(o.recommended&&!manual.bidirectional&&!manual.explicitUnidirectional)
                manual.bidirectional=manual.detectBidirectional=true;
            const bool autoRequested=manual.detectBidirectional;
            auto evidence=o.scanEvidence.is_null()?inspectScanDirection(r,&cancel):o.scanEvidence.at(m);
            if(cancel)return err="Canceled",false;
            const bool image=evidence.value("source",std::string())=="image";
            const bool present=evidence.value("status",std::string())=="present";
            const bool unknown=evidence.value("status",std::string())=="unknown";
            std::string warning;
            if(manual.detectBidirectional){
                if(o.scan==ScanMode::File)return err="use the resolved explicit geometry from the saved calibration with --scan file",false;
                if(!image){manual={};evidence["decision"]="metadata retained";}
                else if(present){
                    auto resolved=suggestedScanOverride(evidence);
                    if(manual.forwardParity>=0)resolved.forwardParity=manual.forwardParity;
                    if(manual.fillTime>=0)resolved.fillTime=manual.fillTime;
                    manual=resolved;evidence["decision"]="image-derived automatic correction";
                    evidence["applied_geometry"]={{"forward_parity",manual.forwardParity},{"fill_time",manual.fillTime}};
                }else{
                    manual={};evidence["decision"]="no geometry override";
                    if(unknown)warning="WARNING: alternating-row scan direction unresolved; no image-derived correction";
                }
            }else if(manual.estimateFill){
                if(o.scan==ScanMode::File)return err="use the resolved explicit geometry from the saved calibration with --scan file",false;
                json proposal;manual=resolveScanOverride(r,manual,std::min(r.T,o.scanFrames),o.firstOrdinal,proposal,&cancel);
                evidence["decision"]="explicit automatic fill";evidence["fill_proposal"]=proposal;
            }else if(manual.bidirectional)evidence["decision"]="explicit bidirectional geometry";
            else if(!image)evidence["decision"]="metadata retained";
            else if(manual.explicitUnidirectional)evidence["decision"]="explicit no correction";
            else if(o.scan==ScanMode::File)evidence["decision"]="saved calibration";
            else {
                evidence["decision"]="no image-derived correction (not requested)";
                if(present)warning="WARNING: alternating-row scan phase detected; not corrected, use --scan-bidirectional auto or specify geometry";
            }
            if(!image&&present&&!evidence.value("metadata_bidirectional",false))
                warning="WARNING: image phase evidence differs from metadata; retaining metadata";
            if(manual.bidirectional&&!evidence.contains("applied_geometry"))
                evidence["applied_geometry"]={{"forward_parity",std::max(0,manual.forwardParity)},{"fill_time",std::max(0.,manual.fillTime)}};
            if(!o.scanChoiceSource.empty())evidence["choice_source"]=o.scanChoiceSource[m];
            else evidence["choice_source"]=o.scan==ScanMode::File?"user":!image?"metadata":
                autoRequested?"image":manual.bidirectional||manual.explicitUnidirectional?"user":"off";
            evidence["member"]=m;
            evidence["member_name"]=members_[m].name;
            evidence["correction_enabled"]=enabled;
            // Resolve the actual geometry even for an off member, so the UI
            // distinguishes recorded metadata from a correction being used.
            c.geometry=scanGeometry(r,false,o.firstOrdinal,meta,ns,manual);
            const auto& geom=c.geometry;
            json fill=nullptr,interval=nullptr;
            if(geom.bidirectional){
                if(meta.contains("manual_scan_geometry"))fill=meta.at("manual_scan_geometry").at("fill_time");
                else if(meta.contains("scanFillFraction")){
                    try{const double f=std::stod(meta.at("scanFillFraction").get<std::string>());if(std::isfinite(f)&&f>=0&&f<=1)fill=f;}catch(...){}
                }
                if(fill.is_null()&&geom.source.find("constant velocity")!=std::string::npos)fill=0.;
                if(fill.is_number()&&evidence.contains("proposal")){
                    const auto& p=evidence["proposal"];
                    if(p.value("fill_resolved",false)&&std::abs(p.value("fill_time",-1.)-fill.get<double>())<1e-9)
                        interval=p.value("fill_interval",json(nullptr));
                }
            }
            evidence["resolved_geometry"]={{"bidirectional",geom.bidirectional},{"forward_parity",geom.bidirectional?json(geom.firstDirection):json(nullptr)},
                {"fill_time",fill},{"fill_interval",interval},{"source",geom.source},
                {"kernel",o.scanKernel==scan::PhaseKernel::Long?"long":"short"}};
            evidence["corrections"]=json::array();
            const std::string line="scan direction member "+std::to_string(m)+": "+scanDirectionSummary(evidence)+
                "; "+evidence.value("decision",std::string());
            report+=line+"\n";
            report+="scan resolved geometry member "+std::to_string(m)+": "+evidence["resolved_geometry"].dump()+
                "; choice source="+evidence["choice_source"].get<std::string>()+"; correction "+(enabled?"enabled":"off")+"\n";
            if(!warning.empty()){
                warning+=": "+scanDirectionSummary(evidence)+"\n";report+=warning;
                if(o.emitScanWarnings)std::cerr<<warning<<std::flush;
            }
            scanDirections_.push_back(evidence);
            if(!useFloat_&&!o.noisePairs&&!o.filters.gat)continue;
            // For diagnostics of unidirectional sample metadata, retain measured support.
            if(!useFloat_)continue;
            auto g=geometryJson(c.geometry,c.firstOrdinal);
            const auto fi=fileIdentity(r);
            json entry={{"files",files(r)},{"file_identity",fi},{"frames",r.T},{"geometry",g},{"metadata",meta},{"lanes",json::array()}};
            json ident={{"files",files(r)},{"file_identity",fi},{"frames",r.T},{"geometry",g},{"lanes",json::array()}};
            const json* prior=nullptr;
            if(o.scan==ScanMode::File) {
                prior=old?&saved:&saved.at("members").at(m);
                const auto& geom=old?*prior:prior->at("geometry");
                if(!matchesGeometry(geom,c.geometry,c.firstOrdinal))return err="scan calibration geometry differs",false;
                if(!old && (normalized(prior->at("files"))!=files(r)||prior->at("frames")!=r.T||
                   (prior->contains("file_identity")&&prior->at("file_identity")!=fi)))
                    return err="scan calibration recording identity differs",false;
            }
            // What the lanes' estimate depends on beside the recording and the geometry, kept with the member so a
            // later run can reuse it (Options::scanReuse) only when all of it is the same
            const int sampleBegin=std::clamp(o.previewBegin,0,r.T-1);
            const json inputs={{"frames",std::min(r.T-sampleBegin,o.scanFrames)},{"begin",sampleBegin},{"enabled",enabled},
                {"explicit",manual.bidirectional||o.recommended},{"kernel",o.scanKernel==scan::PhaseKernel::Long?"long":"short"}};
            bool reused=false;
            if(!prior&&reusable.is_object()){
                const auto& sm=reusable["members"][m];
                if(sm.is_object()&&sm.value("estimate_inputs",json())==inputs&&sm.contains("geometry")&&sm.contains("lanes")&&
                   sm.contains("files")&&normalized(sm.at("files"))==files(r)&&sm.value("frames",-1)==r.T&&
                   sm.value("file_identity",json())==fi&&matchesGeometry(sm.at("geometry"),c.geometry,c.firstOrdinal))
                    prior=&sm,reused=true;
                else report+="scan member "+std::to_string(m)+": saved calibration differs (recording, geometry or sampling); estimated again\n";
            }
            if(reused)report+="scan member "+std::to_string(m)+": saved calibration reused: "+o.scanReuse.u8string()+"\n";
            if(o.scan!=ScanMode::File)entry["estimate_inputs"]=inputs;
            else if(prior->contains("estimate_inputs"))entry["estimate_inputs"]=prior->at("estimate_inputs");
            c.correction.resize(r.C);
            json actual=json::array();bool applied=false;
            for(int s=0;s<r.planes;++s)for(int lane=0;lane<r.adCh;++lane) {
                const int ch=s*r.adCh+lane;
                if(ch>=r.C)continue;
                scan::ScanEstimate e;json ej,metrics;
                if(prior) {
                    const json* match=nullptr;
                    for(const auto& a:prior->at("lanes"))
                        if(a.value("z",0)==0&&a.at("plane")==s&&a.at("lane")==lane) {
                            if(match)return err="duplicate scan calibration lane",false;match=&a;
                        }
                    if(!match)return err="missing scan calibration lane",false;
                    ej=match->at("estimate");e=decodeEstimate(ej);metrics=match->value("diagnostic",json::object());
                } else {
                    const int begin=std::clamp(o.previewBegin,0,r.T-1);
                    const int n=std::min(r.T-begin,o.scanFrames);
                    if(c.geometry.bidirectional&&enabled) {
                        const size_t px=size_t(W_)*H_;
                        PlaneReader rd;
                        Recording::ScanReadTiming rs;
                        auto d=scan::estimate(c.geometry,n,[&](int t,std::vector<float>& v){
                            t+=begin;
                            if(cancel||r.missing(t,0,s))return false;v.resize(px);
                            return r.readScanPlane(t,0,ch,v.data(),rd.buf,rd.own[0],&rs);
                        },[&](int t){return int64_t(t)+begin+c.firstOrdinal;},manual.bidirectional||o.recommended,false,threads,false,o.scanKernel);
                        e=d.estimate;
                        const auto& ts=d.timing;
                        report+="scan calibration stages (s): read="+std::to_string(ts.read)+" mean="+std::to_string(ts.mean)+
                            " noise="+std::to_string(ts.noise)+" spectra="+std::to_string(ts.spectra)+" fit="+std::to_string(ts.fit)+
                            " filter="+std::to_string(ts.filter)+" after_noise="+std::to_string(ts.afterNoise)+" metrics="+std::to_string(ts.metrics)+"\n";
                        report+="scan calibration reader (s): raw="+std::to_string(rs.read)+" convert="+std::to_string(rs.convert)+"\n";
                        metrics={{"frames",d.frames},{"pairs",d.pairs},{"residual_before",d.residualBefore},{"residual_after",d.residualAfter}};
                        if(o.suggestScanGeometry)metrics["geometry_proposal"]=scanProposalJson(proposeScan(r,c.geometry,n,0,ch,o.firstOrdinal,&d,&cancel,begin));
                    } else e.fallback=enabled?c.geometry.source:"scan correction off for this member";
                    if(!c.geometry.bidirectional&&o.suggestScanGeometry)
                        metrics["geometry_proposal"]=scanProposalJson(proposeScan(r,c.geometry,n,0,ch,o.firstOrdinal,nullptr,&cancel,begin));
                    ej=scanEstimateJson(e,ns);
                }
                if(e.apply&&!c.geometry.bidirectional)return err="calibration applies to unsupported scan geometry",false;
                if(manual.bidirectional&&e.tau>0)return err="manual scan geometry does not calibrate PMT tau",false;
                // Nikon's saved resonant samples have an unknown vendor resampling
                // response. The independent control experiment does not identify
                // it separately from PMT tau; reject automatic PMT inversion there.
                if(r.nd2 && e.tau>0) {
                    if(prior)return err="ND2 PMT tau is not calibrated across vendor resampling",false;
                    if(e.effective.valid){e.apply=true;e.phaseOnly=true;e.delay=e.effective.value;e.tau=0;}
                    else {e.apply=false;e.phaseOnly=false;e.delay=e.tau=0;}
                    e.method=e.apply?"effective directional phase only":"";
                    e.fallback="unknown Nikon resonant resampling; PMT inversion not identified";
                    ej=scanEstimateJson(e,ns);
                    metrics["residual_after"]=nullptr; // the estimate's original inversion was not used
                }
                if(e.apply){c.correction[size_t(ch)]=std::make_unique<scan::ScanCorrection>(c.geometry,e,.04,3.,o.scanKernel==scan::PhaseKernel::Short);c.correction[size_t(ch)]->prepareRows();}
                entry["lanes"].push_back({{"plane",s},{"lane",lane},{"estimate",ej},{"diagnostic",metrics}});
                ident["lanes"].push_back({{"plane",s},{"lane",lane},{"apply",e.apply},{"delay",e.delay},{"tau",e.tau},{"phase_only",e.phaseOnly}});
                actual.push_back({{"plane",s},{"lane",lane},{"applied",e.apply},{"phase_or_delay",e.apply?json(e.delay):json(nullptr)},{"tau",e.tau},
                    {"phase_only",e.phaseOnly},{"interval95",ej.value(e.phaseOnly?"effective_phase":"joint_delta",json::object()).value("interval95",json(nullptr))},
                    {"fallback",e.fallback}});
                applied|=e.apply;
                report+="scan member "+std::to_string(m)+" plane "+std::to_string(s)+" lane "+std::to_string(lane)+": "+
                        (e.apply?e.method+" delay="+std::to_string(e.delay)+" tau="+std::to_string(e.tau):"none")+" "+e.fallback+"\n";
            }
            auto& direction=scanDirections_.back();direction["corrections"]=std::move(actual);
            if(direction.value("decision",std::string())=="image-derived automatic correction"&&!applied){
                direction["decision"]="image-derived geometry chosen; phase correction unresolved";
                const std::string line="WARNING: image-derived geometry selected, but full phase calibration did not resolve a correction\n";
                report+=line;if(o.emitScanWarnings)std::cerr<<line<<std::flush;
            }
            manifest_["members"].push_back(std::move(entry));identity.push_back(std::move(ident));
        }
        if(!useFloat_)return true;
        if(cancel)return err="Canceled",false;
        fingerprint_=fingerprint({{"algorithm",scan::correctionAlgorithm(o.scanKernel)},{"regularization",.04},{"gain_cap",3.},{"members",identity}});
        manifest_["scan_fingerprint"]=fingerprint_;
        if((!out.empty()||!saveAs.empty())&&!writeJson(saveAs.empty()?out/"scan_calibration.json":saveAs,manifest_))return err="cannot write scan_calibration.json",false;
        return true;
    } catch(const std::exception& e){return err=std::string("scan calibration: ")+e.what(),false;}
}

void sourceObservationSupport(const Frame* source,int channel,bool corrected,std::vector<uint8_t>& support){
    support.clear();
    if(!source||!source->hasInvalid())return;
    const int W=source->width,H=source->height;
    support.resize(size_t(W)*H);
    for(int y=0;y<H;++y){
        bool bad=false;
        for(int x=0;x<W;++x){const bool good=source->isValid(x,y,channel);support[size_t(y)*W+x]=good;bad|=!good;}
        if(corrected&&bad)std::fill_n(support.data()+size_t(y)*W,W,uint8_t(0));
    }
}

bool Chain::read(int t,Lane lane,Stage stage,float* out,std::vector<uint64_t>* invalid,const Frame* sourceForTest)const {
    if(invalid)invalid->clear();
    if(t<0||t>=T_||(invalid&&(stage==Stage::Raw||stage==Stage::Scan)))return false;
    const size_t m=memberAt(t);const auto& r=*members_[m].r;const int local=t-members_[m].t0;
    if(lane.channel<0||lane.channel>=std::min(r.adCh,kMaxChannels))return false;
    if(sourceForTest&&(sourceForTest->width!=W_||sourceForTest->height!=H_||lane.channel>=sourceForTest->channels))return false;
    if(!r.laneAcquired(local,0,lane.path,lane.channel))return false;
    const size_t px=size_t(W_)*H_;
    auto compact=[&]{if(invalid&&std::none_of(invalid->begin(),invalid->end(),[](uint64_t v){return v!=0;}))invalid->clear();};
    auto pack=[&](const std::vector<uint8_t>& support){
        if(!invalid||support.empty())return;
        const int xb=stage==Stage::Motion?1:xbin_,wo=W_/xb;const size_t rw=(size_t(wo)+63)/64;
        invalid->assign(size_t(H_)*rw,0);
        for(int y=0;y<H_;++y)for(int x=0;x<wo;++x)for(int k=0;k<xb;++k)
            if(!support[size_t(y)*W_+x*xb+k]){(*invalid)[size_t(y)*rw+x/64]|=uint64_t(1)<<(x%64);break;}
        compact();
    };
    auto alignValues=[&](const core::dayalign::Map& map,const float* values){
        if(invalid){
            std::vector<uint64_t> aligned(size_t(H_)*((size_t(W_/xbin_)+63)/64));
            core::dayalign::applyMap(map,values,0.f,out,invalid->empty()?nullptr:invalid->data(),aligned.data());
            invalid->swap(aligned);compact();
        }else core::dayalign::applyMap(map,values,0.f,out);
    };
    using Clock=std::chrono::steady_clock;
    auto start=Clock::now();
    auto record=[&](int k){const auto now=Clock::now();if(useFloat_)readTiming_[k].fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(now-start).count(),std::memory_order_relaxed);start=now;};
    if(useFloat_){
        if(lane.path<0||lane.path>=r.planes||lane.channel<0||lane.channel>=r.adCh||lane.path*r.adCh+lane.channel>=r.C)return false;
        auto s=takeScratch();
        s->support.clear();
        // Return file handles and buffers to this recording's pool even on early return.
        struct Return { const Chain* chain;std::unique_ptr<ReadScratch>& s;~Return(){try{chain->giveScratch(std::move(s));}catch(...){}} } give{this,s};
        const auto& corr=cal_[m].correction[size_t(lane.path*r.adCh+lane.channel)];
        const auto* fused=corr&&corr->shortPhase()?corr.get():nullptr;
        if(stage==Stage::Raw||(stage==Stage::Scan&&!corr)){
            record(4);return raw(m,local,lane,out,s->reader);
        }
        if(stage==Stage::Scan&&fused){record(4);return raw(m,local,lane,out,s->reader,fused,ordinal(t));}
        auto& a=s->a;auto& b=s->b;a.resize(px);
        const auto* al=stage==Stage::Align&&align_?align_->plane(lane.path):nullptr;
        const bool direct=stage==Stage::Motion||(xbin_==1&&!al);
        if(stage!=Stage::Scan&&(!direct||(corr&&!fused)))b.resize(px);
        record(4);
        if(!raw(m,local,lane,a.data(),s->reader,fused,ordinal(t)))return false;
        start=Clock::now();
        if(stage==Stage::Scan){corr->frame(ordinal(t),a.data(),out);record(2);return true;}
        if(corr&&!fused){corr->frame(ordinal(t),a.data(),b.data());a.swap(b);}
        record(2);
        // readScanPlane succeeds only for a complete lane page; sourceForTest
        // exercises the same path with the partial masks a future reader may supply.
        sourceObservationSupport(sourceForTest,lane.channel,bool(corr),s->source);
        if(invalid){s->support=s->source;if(motion_&&s->support.empty())s->support.assign(px,1);}
        const uint8_t* source=s->source.empty()?nullptr:s->source.data();
        if(direct){
            if(motion_&&motion_->applyFloat(lane.path,lane.channel,t,0,W_,H_,a.data(),out,invalid?s->support.data():nullptr,source))record(3);
            else {std::copy_n(a.data(),px,out);record(4);}
            if(stage!=Stage::Motion){for(size_t i=0;i<px;++i)out[i]=0.f+out[i];record(4);}
            pack(s->support);
            return true;
        }
        if(motion_&&motion_->applyFloat(lane.path,lane.channel,t,0,W_,H_,a.data(),b.data(),invalid?s->support.data():nullptr,source))a.swap(b);
        record(3);
        pack(s->support);
        const int Wo=W_/xbin_;
        float* dst=al?b.data():out;
        for(int y=0;y<H_;++y)for(int x=0;x<Wo;++x){
            float sum=0;for(int k=0;k<xbin_;++k)sum+=a[size_t(y)*W_+x*xbin_+k];
            dst[size_t(y)*Wo+x]=sum/float(xbin_);
        }
        if(al)alignValues(al->map,dst);
        record(4);return true;
    }
    std::vector<float> a(px),b(px);
    record(4);
    if(stage==Stage::Raw||stage==Stage::Scan||useFloat_) {
        PlaneReader rd;
        if(!raw(m,local,lane,a.data(),rd))return false;
        start=Clock::now();
        if(stage!=Stage::Raw && useFloat_) {
            const size_t ch=size_t(lane.path*r.adCh+lane.channel);
            const auto& c=cal_[m];
            if(c.correction[ch]){c.correction[ch]->frame(ordinal(t),a.data(),b.data());a.swap(b);}
        }
        record(2);
        if(stage==Stage::Raw||stage==Stage::Scan){std::copy(a.begin(),a.end(),out);record(4);return true;}
        if(motion_&&motion_->applyFloat(lane.path,lane.channel,t,0,W_,H_,a.data(),b.data()))a.swap(b);
        record(3);
    } else {
        // Only the explicitly enabled scan route changes the old int16 motion
        // rounding. Diagnostics/filter-only runs keep the legacy signal.
        Frame f,g;PlaneReader rd;
        if(!planeFrame(r,local,0,lane.path,nullptr,f,&rd)||!r.laneAcquired(local,0,lane.path,lane.channel))return false;
        ThreadPool one(1);
        const auto& v=motion_&&motion_->apply(lane.path,t,0,f,g,one)?g:f;
        if(lane.channel>=v.channels)return false;
        if(invalid&&v.hasInvalid()){
            std::vector<uint8_t> support(px);
            for(size_t i=0;i<px;++i)support[i]=v.isValidIdx(i,lane.channel);
            pack(support);
        }
        const int16_t* p=v.channel(lane.channel);
        if(stage==Stage::Motion){for(size_t i=0;i<px;++i)out[i]=float(p[i])-float(r.cfg.adZero);return true;}
        const int Wo=W_/xbin_;
        for(int y=0;y<H_;++y)for(int x=0;x<Wo;++x){
            float sum=0;for(int k=0;k<xbin_;++k)sum+=float(p[size_t(y)*W_+x*xbin_+k]);
            a[size_t(y)*Wo+x]=sum/float(xbin_)-float(r.cfg.adZero);
        }
        a.resize(size_t(Wo)*H_);
        if(stage==Stage::Align&&align_) {
            if(const auto* p2=align_->plane(lane.path)){alignValues(p2->map,a.data());return true;}
        }
        std::copy(a.begin(),a.end(),out);return true;
    }
    if(stage==Stage::Motion){std::copy(a.begin(),a.end(),out);record(4);return true;}
    const int Wo=W_/xbin_;b.resize(size_t(Wo)*H_);
    for(int y=0;y<H_;++y)for(int x=0;x<Wo;++x) {
        float sum=0;for(int k=0;k<xbin_;++k)sum+=a[size_t(y)*W_+x*xbin_+k];
        b[size_t(y)*Wo+x]=sum/float(xbin_);
    }
    if(stage==Stage::Align&&align_) {
        if(const auto* p=align_->plane(lane.path)){core::dayalign::applyMap(p->map,b.data(),0.f,out);record(4);return true;}
    }
    std::copy(b.begin(),b.end(),out);record(4);return true;
}

bool Chain::observed(int t,Lane lane,std::vector<uint64_t>& invalid)const {
    invalid.clear();
    if(t<0||t>=T_)return false;
    const size_t m=memberAt(t);const auto& r=*members_[m].r;
    if(!r.laneAcquired(t-members_[m].t0,0,lane.path,lane.channel))return false;
    Frame f,g;PlaneReader rd;
    if(!planeFrame(r,t-members_[m].t0,0,lane.path,nullptr,f,&rd)||lane.channel>=f.channels||
       !r.laneAcquired(t-members_[m].t0,0,lane.path,lane.channel))return false;
    const size_t px=size_t(W_)*H_;
    std::vector<uint8_t> support(px,1);
    if(useFloat_){
        if(f.hasInvalid()){
            const bool corrected=bool(cal_[m].correction[size_t(lane.path*r.adCh+lane.channel)]);
            for(int y=0;y<H_;++y){
                bool bad=false;
                for(int x=0;x<W_;++x){const bool v=f.isInvalid(x,y,lane.channel);support[size_t(y)*W_+x]=!v;bad|=v;}
                // A scan FIR is row-local but can mix across the row. Fully reject a
                // row with missing source observations rather than invent support.
                if(corrected&&bad)std::fill_n(support.data()+size_t(y)*W_,W_,uint8_t(0));
            }
        }
        if(motion_){core::motion::Result shift;
            if(motion_->shiftForLane(lane.path,lane.channel,t,0,W_,H_,shift)){
                std::vector<uint8_t> warped(px);
                core::motion::supportShiftsFloat(W_,H_,shift,warped.data(),motion_->opt.interpolation,support.data());
                support.swap(warped);
            }
        }
    }else{
        ThreadPool one(1);
        const auto& v=motion_&&motion_->apply(lane.path,t,0,f,g,one)?g:f;
        if(v.hasInvalid())for(size_t i=0;i<px;++i)support[i]=v.isValidIdx(i,lane.channel);
    }
    const int Wo=W_/xbin_;
    const size_t rw=(size_t(Wo)+63)/64;
    invalid.assign(size_t(H_)*rw,0);
    for(int y=0;y<H_;++y)for(int x=0;x<Wo;++x)for(int k=0;k<xbin_;++k)
        if(!support[size_t(y)*W_+x*xbin_+k]){invalid[size_t(y)*rw+x/64]|=uint64_t(1)<<(x%64);break;}
    if(align_)if(const auto* al=align_->plane(lane.path)){
        std::vector<uint64_t> aligned(invalid.size());
        const auto& map=al->map;
        auto good=[&](int x,int y){return !(invalid[size_t(y)*rw+x/64]>>(x%64)&1ULL);};
        for(size_t i=0;i<size_t(Wo)*H_;++i){
            const float x=map.sx[i],y=map.sy[i];
            bool ok=std::isfinite(x)&&std::isfinite(y)&&x>=0&&y>=0&&x<=Wo-1&&y<=H_-1;
            if(ok)ok=good(int(x),int(y))&&good(int(std::ceil(x)),int(y))&&good(int(x),int(std::ceil(y)))&&good(int(std::ceil(x)),int(std::ceil(y)));
            if(!ok)aligned[i/Wo*rw+(i%Wo)/64]|=uint64_t(1)<<(i%Wo%64);
        }
        invalid.swap(aligned);
    }
    if(std::none_of(invalid.begin(),invalid.end(),[](uint64_t v){return v!=0;}))invalid.clear();
    return true;
}

bool Chain::measure(int path,const MotionOptions& o,const std::vector<std::vector<int>>& lanesIn,ThreadPool& pool,
                    std::vector<PlaneMotion>& out,const std::atomic<bool>& cancel,std::string& err,std::atomic<int>* done)const {
    const auto lanes=lanesIn.empty()?std::vector<std::vector<int>>{{}}:lanesIn;
    const int C=members_.front().r->adCh;const size_t px=size_t(W_)*H_;
    out.clear();
    for(size_t l=0;l<lanes.size();++l) {
        auto channels=lanes[l];
        if(channels.empty()&&o.channel>=0)channels.push_back(o.channel);
        if(channels.empty())for(int c=0;c<C;++c)channels.push_back(c);
        PlaneMotion p;p.plane=path;p.lane=lanes[l].empty()?-1:int(l);p.channels=lanes[l];
        p.width=W_;p.height=H_;p.frames.resize(T_);p.passes.resize(o.passes);
        core::motion::Options mo;mo.nonrigid=o.nonrigid;mo.block=o.block;mo.blockH=o.blockH;
        mo.suite2p=o.suite2p;mo.whiten=o.whiten;mo.smoothSigma=o.smoothSigma;mo.maxRigid=o.maxRigid;mo.maxBlock=o.maxBlock;mo.adZero=0;
        core::motion::PlaneCorrector pc(pool);
        for(int pass=0;pass<o.passes&&!cancel;++pass) {
            auto reg=[&](int t,std::vector<float>& v){
                std::vector<float> a;
                if(channels.size()==1){
                    v.resize(px);if(!read(t,{path,channels[0]},Stage::Scan,v.data()))return false;
                    for(float& x:v)x=0.f+x;
                }else{
                    v.assign(px,0);a.resize(px);
                    for(int ch:channels){if(!read(t,{path,ch},Stage::Scan,a.data()))return false;for(size_t i=0;i<px;++i)v[i]+=a[i];}
                }
                const auto& sh=p.frames[size_t(t)];
                if(pass>0&&sh.ok) {
                    a.resize(px);
                    core::motion::Result rs;rs.rigid[0]=sh.rigid[0];rs.rigid[1]=sh.rigid[1];
                    if(!sh.dx.empty()){rs.bx=p.bx;rs.by=p.by;rs.cx=p.cx;rs.cy=p.cy;rs.dx=sh.dx;rs.dy=sh.dy;}
                    core::motion::applyShiftsFloat(W_,H_,v.data(),rs,a.data());v.swap(a);
                }
                return true;
            };
            pc.reset(mo);const auto start=std::chrono::steady_clock::now();
            const bool spread=spreadReference(o,T_,false);
            const int lim=int(std::max<size_t>(1,(size_t(512)<<20)/(px*4)));
            const int n=std::min({T_,spread?400:o.refFrames,lim});
            std::vector<std::vector<float>> refs(static_cast<size_t>(n));
            std::vector<uint8_t> present(static_cast<size_t>(n));
            pool.run(n,[&](int i){if(!cancel)present[i]=reg(spread?int(int64_t(i)*T_/n):i,refs[i]);});
            if(pool.failed())return err="float motion reference worker failed",false;
            if(cancel)return err="Canceled",false;
            size_t kept=0;
            for(int i=0;i<n;++i)if(present[i]){if(kept!=size_t(i))refs[kept]=std::move(refs[i]);++kept;}
            refs.resize(kept); // preserve the original sampling order, including omitted lanes
            if(refs.empty())return err="no scan-corrected motion reference",false;
            pc.buildReferenceFloat(refs,W_,H_,spread);refs.clear();
            if(!pc.hasReference())return err="no float motion reference",false;
            p.refSeconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            std::vector<core::motion::Result> results(static_cast<size_t>(T_));
            std::atomic<int> next{0};
            pool.run(pool.size(),[&](int){
                ThreadPool one(1);std::vector<float> v;
                for(int t;!cancel&&!pool.failed()&&(t=next++)<T_;){
                    if(reg(t,v))pc.measureSharedFloat(v,results[size_t(t)],one);
                    if(done)done->fetch_add(1,std::memory_order_relaxed);
                }
            });
            if(pool.failed())return err="float motion worker failed",false;
            auto& ps=p.passes[size_t(pass)];
            for(int t=0;t<T_;++t) {
                auto& rs=results[size_t(t)];if(!rs.ok||!rs.trusted)continue;
                auto& sh=p.frames[size_t(t)];
                if(rs.bx>0&&!rs.dx.empty()&&!p.bx){p.bx=rs.bx;p.by=rs.by;p.block=rs.block;p.blockH=rs.blockH;p.cx=rs.cx;p.cy=rs.cy;}
                ++ps.frames;ps.rigidPx+=std::hypot(rs.rigid[0],rs.rigid[1]);
                for(size_t i=0;i<rs.dx.size();++i)ps.blockPx+=std::hypot(rs.dx[i]-rs.rigid[0],rs.dy[i]-rs.rigid[1])/rs.dx.size();
                if(!sh.ok||pass==0){sh.ok=true;sh.rigid[0]=float(rs.rigid[0]);sh.rigid[1]=float(rs.rigid[1]);sh.dx=std::move(rs.dx);sh.dy=std::move(rs.dy);sh.good=std::move(rs.good);}
                else {
                    if(sh.dx.empty()&&!rs.dx.empty()){sh.dx.assign(rs.dx.size(),sh.rigid[0]);sh.dy.assign(rs.dy.size(),sh.rigid[1]);sh.good.assign(rs.dx.size(),1);}
                    for(size_t i=0;i<sh.dx.size();++i){
                        sh.dx[i]+=i<rs.dx.size()?rs.dx[i]:float(rs.rigid[0]);sh.dy[i]+=i<rs.dy.size()?rs.dy[i]:float(rs.rigid[1]);
                        if(i<sh.good.size())sh.good[i]=sh.good[i]&&i<rs.good.size()&&rs.good[i];
                    }
                    sh.rigid[0]+=float(rs.rigid[0]);sh.rigid[1]+=float(rs.rigid[1]);
                }
            }
            if(ps.frames){ps.rigidPx/=ps.frames;ps.blockPx/=ps.frames;}
        }
        if(cancel)return err="Canceled",false;
        p.prepareInterpolation(T_,1,false);
        out.push_back(std::move(p));
    }
    return true;
}

// Frame::invalid is packed per row (not a contiguous W*H bitstream).
bool observationAt(const std::vector<uint64_t>* invalid,int W,size_t i){
    return !invalid||invalid->empty()||!((*invalid)[i/W*((size_t(W)+63)/64)+(i%W)/64]>>(i%W%64)&1ULL);
}
bool addObserved(int W,int H,const float* values,const std::vector<uint64_t>& invalid,
                 std::vector<double>& sum,std::vector<int>& counts){
    const size_t px=size_t(W)*H;
    if(!values||sum.size()!=px||counts.size()!=px||
       (!invalid.empty()&&invalid.size()!=size_t(H)*((size_t(W)+63)/64)))return false;
    for(size_t i=0;i<px;++i)if(observationAt(&invalid,W,i)&&core::finiteBits(values[i])){
        sum[i]+=values[i];++counts[i];
    }
    return true;
}
std::vector<float> observedMean(const std::vector<double>& sum,const std::vector<int>& counts){
    std::vector<float> mean(sum.size(),std::numeric_limits<float>::quiet_NaN());
    for(size_t i=0;i<sum.size();++i)if(counts[i])mean[i]=float(sum[i]/counts[i]);
    return mean;
}
bool sampleAutoMean(int W,int H,int T,int plane,const Reader& read,const ObservationReader& observation,
                    const std::atomic<bool>& cancel,AutoMean& out,std::string& err){
    out={};
    if(W<1||H<1||T<1)return err="invalid Auto image geometry",false;
    const size_t px=size_t(W)*H;
    std::vector<float> values(px);std::vector<double> sum(px);
    out.counts.resize(px);
    const int n=std::min(200,T);
    for(int j=0;j<n&&!cancel;++j){
        const int t=int(int64_t(j)*T/n);
        if(!read(t,plane,values.data()))continue;
        std::vector<uint64_t> invalid;
        if(observation&&!observation(t,plane,invalid))return err="Auto center observation unavailable after filtered read",false;
        if(!addObserved(W,H,values.data(),invalid,sum,out.counts))return err="Auto center observation mask geometry differs",false;
        ++out.acquired;
    }
    if(cancel)return err="Canceled",false;
    out.mean=observedMean(sum,out.counts);
    return true;
}
void spatialFilter(int W,int H,const Filters& o,const float* in,float* out,const std::vector<uint64_t>* invalid) {
    const size_t px=size_t(W)*H;
    if(o.xy==FilterKind::None){if(in!=out)std::copy_n(in,px,out);return;}
    if(in==out){std::vector<float> save(in,in+px);spatialFilter(W,H,o,save.data(),out,invalid);return;}
    if(invalid&&!invalid->empty()){
        if(o.xy==FilterKind::Gaussian){
            // Separable numerator and weight convolution, with a single
            // final normalization (not independently normalized XY passes).
            const auto gx=gaussian(o.x),gy=gaussian(o.y);
            const int rx=int(gx.size()/2),ry=int(gy.size()/2);
            std::vector<double> sum(px),weight(px);
            for(int y=0;y<H;++y)for(int x=0;x<W;++x){
                const size_t i=size_t(y)*W+x;
                for(int k=-rx;k<=rx;++k){
                    const size_t j=size_t(y)*W+std::clamp(x+k,0,W-1);
                    if(observationAt(invalid,W,j)){const double w=gx[size_t(k+rx)];sum[i]+=w*in[j];weight[i]+=w;}
                }
            }
            for(int y=0;y<H;++y)for(int x=0;x<W;++x){
                const size_t i=size_t(y)*W+x;double s=0,w=0;
                if(!observationAt(invalid,W,i)){out[i]=in[i];continue;}
                for(int k=-ry;k<=ry;++k){const size_t j=size_t(std::clamp(y+k,0,H-1))*W+x;
                    const double q=gy[size_t(k+ry)];s+=q*sum[j];w+=q*weight[j];}
                out[i]=w>0?float(s/w):in[i];
            }
        }else{
            const int rx=int(o.x)/2,ry=int(o.y)/2;std::vector<float> a;
            a.reserve(size_t(2*rx+1)*(2*ry+1));
            for(int y=0;y<H;++y)for(int x=0;x<W;++x){
                const size_t i=size_t(y)*W+x;if(!observationAt(invalid,W,i)){out[i]=in[i];continue;}
                a.clear();
                for(int j=-ry;j<=ry;++j)for(int k=-rx;k<=rx;++k){
                    const size_t p=size_t(std::clamp(y+j,0,H-1))*W+std::clamp(x+k,0,W-1);
                    if(observationAt(invalid,W,p))a.push_back(in[p]);
                }
                out[i]=a.empty()?in[i]:median(a);
            }
        }
        return;
    }
    if(o.xy==FilterKind::Gaussian) {
        const auto gx=gaussian(o.x),gy=gaussian(o.y);
        const int rx=int(gx.size()/2),ry=int(gy.size()/2);std::vector<float> a(px);
        for(int y=0;y<H;++y)for(int x=0;x<W;++x){double v=0;for(int k=-rx;k<=rx;++k)v+=gx[size_t(k+rx)]*in[size_t(y)*W+std::clamp(x+k,0,W-1)];a[size_t(y)*W+x]=float(v);}
        for(int y=0;y<H;++y)for(int x=0;x<W;++x){double v=0;for(int k=-ry;k<=ry;++k)v+=gy[size_t(k+ry)]*a[size_t(std::clamp(y+k,0,H-1))*W+x];out[size_t(y)*W+x]=float(v);}
    } else {
        const int rx=int(o.x)/2,ry=int(o.y)/2;std::vector<float> a; a.reserve(size_t(2*rx+1)*(2*ry+1));
        for(int y=0;y<H;++y)for(int x=0;x<W;++x){
            a.clear();for(int j=-ry;j<=ry;++j)for(int k=-rx;k<=rx;++k)a.push_back(in[size_t(std::clamp(y+j,0,H-1))*W+std::clamp(x+k,0,W-1)]);
            out[size_t(y)*W+x]=median(a);
        }
    }
}
void temporalReduce(const std::vector<const float*>& frames,const std::vector<double>& w,FilterKind kind,size_t px,float* out,
                    int W,const std::vector<const std::vector<uint64_t>*>& invalid) {
    const bool masked=!invalid.empty()&&std::any_of(invalid.begin(),invalid.end(),[](auto* p){return p&&!p->empty();});
    if(masked){
        std::vector<float> a;if(kind==FilterKind::Median)a.reserve(frames.size());
        for(size_t i=0;i<px;++i){
            double sum=0,norm=0;a.clear();
            for(size_t k=0;k<frames.size();++k)if(observationAt(invalid[k],W,i)){
                if(kind==FilterKind::Median)a.push_back(frames[k][i]);
                else{sum+=w[k]*frames[k][i];norm+=w[k];}
            }
            out[i]=kind==FilterKind::Median?(a.empty()?0.f:median(a)):(norm>0?float(sum/norm):0.f);
        }
        return;
    }
    if(frames.empty()){std::fill_n(out,px,0.f);return;}
    if(kind==FilterKind::Median){std::vector<float> a(frames.size());for(size_t i=0;i<px;++i){for(size_t k=0;k<frames.size();++k)a[k]=frames[k][i];out[i]=median(a);}return;}
    const double norm=std::accumulate(w.begin(),w.end(),0.0);
    for(size_t i=0;i<px;++i){double sum=0;for(size_t k=0;k<frames.size();++k)sum+=w[k]*frames[k][i];out[i]=float(sum/norm);}
}
bool FiniteFilter::init(int W,int H,int T,const std::vector<int>& planes,const std::vector<int>& cuts,
                        const Filters& f,const ShotModel& shot,std::string& err,uint64_t maxRingBytes) {
    if(!f.valid(err))return false;
    if(f.llr!=denoise::Method::None||f.deepcad.enabled)return err="finite filter cannot run LLR/Wiener/DeepCAD",false;
    if(W<=0||H<=0||T<=0||planes.empty()||cuts.size()<2||cuts.front()!=0||cuts.back()!=T||
       !std::is_sorted(cuts.begin(),cuts.end()))return err="invalid filter dimensions or member boundaries",false;
    W_=W;H_=H;T_=T;px_=size_t(W)*H;f_=f;planes_=planes;cuts_=cuts;
    weights_=f.time==FilterKind::Gaussian?gaussian(f.t):std::vector<double>(f.time==FilterKind::None?1:size_t(f.t),1.);
    if(uint64_t(px_)*std::min<size_t>(weights_.size(),size_t(T))*4>maxRingBytes)return err="temporal ring would exceed the permitted per-lane buffer",false;
    segments_.resize(size_t(T));
    models_.clear();models_.resize(planes.size()*members());
    for(int s=0;s<members();++s){
        std::fill(segments_.begin()+cuts[s],segments_.begin()+cuts[s+1],s);
        if(cuts[s]==cuts[s+1]||!f.gat)continue;
        for(size_t p=0;p<planes.size();++p){
            const ShotNoise* raw=shot?shot(planes[p],s):nullptr;
            if(!raw)return err="missing GAT model for lane/member",false;
            auto& m=models_[p*members()+s];
            m.gat=std::make_unique<Anscombe>(*raw);m.offset=float(raw->offset);
        }
    }
    return true;
}
void FiniteFilter::prepare(int t,int p,const float* raw,float* out,FilterCounts& c,const std::vector<uint64_t>* invalid)const {
    const auto& m=model(t,p);
    if(m.gat){
        for(size_t i=0;i<px_;++i){out[i]=m.gat->forward(raw[i]);if(observationAt(invalid,W_,i)){c.forwardClip+=out[i]==0;++c.forwardTotal;}}
        if(f_.xy!=FilterKind::None)spatialFilter(W_,H_,f_,out,out,invalid);
    }else spatialFilter(W_,H_,f_,raw,out,invalid);
}
void FiniteFilter::reduce(int t,int p,const std::vector<const float*>& taps,float* out,FilterCounts& c,
                          const std::vector<const std::vector<uint64_t>*>& invalid)const {
    std::vector<const float*> frames;std::vector<double> w;
    const int begin=first(t),offset=begin-t+radius();
    frames.reserve(taps.size());w.reserve(taps.size());std::vector<const std::vector<uint64_t>*> masks;
    for(size_t j=0;j<taps.size();++j)if(taps[j]){frames.push_back(taps[j]);w.push_back(weights_[size_t(offset)+j]);if(!invalid.empty())masks.push_back(invalid[j]);}
    temporalReduce(frames,w,f_.time,px_,out,W_,masks);
    const auto& m=model(t,p);
    if(m.gat){
        const auto* center=invalid.empty()?nullptr:invalid[size_t(t-begin)];
        for(size_t i=0;i<px_;++i){out[i]=m.gat->inverse(out[i]);if(observationAt(center,W_,i)){c.inverseFloor+=out[i]==m.offset;++c.inverseTotal;}}
    }
}
bool FiniteFilter::read(int t,int plane,const Reader& base,float* out,const ObservationReader& invalid)const {
    if(t<0||t>=T_)return false;
    const auto it=std::find(planes_.begin(),planes_.end(),plane);
    if(it==planes_.end())return false;
    const int p=int(it-planes_.begin()),begin=first(t),end=last(t);
    std::vector<std::vector<float>> rows(size_t(end-begin+1));
    std::vector<const float*> taps(rows.size(),nullptr);
    std::vector<std::vector<uint64_t>> bits(rows.size());
    std::vector<const std::vector<uint64_t>*> masks(rows.size(),nullptr);
    std::vector<float> raw(needsPrepared()?px_:0);
    FilterCounts ignored;
    for(int j=begin;j<=end;++j){
        auto& row=rows[size_t(j-begin)];row.resize(px_);
        if(!base(j,plane,needsPrepared()?raw.data():row.data())){if(j==t)return false;continue;}
        auto& b=bits[size_t(j-begin)];
        if(invalid&&!invalid(j,plane,b))return false;
        if(needsPrepared())prepare(j,p,raw.data(),row.data(),ignored,&b);
        taps[size_t(j-begin)]=row.data();masks[size_t(j-begin)]=&b;
    }
    reduce(t,p,taps,out,ignored,masks);return true;
}
json FiniteFilter::diagnostics(const std::vector<FilterCounts>& counts)const {
    json d=json::array();
    if(!f_.gat)return d;
    for(size_t p=0;p<planes_.size();++p)for(int s=0;s<members();++s)if(cuts_[s]<cuts_[s+1]){
        const auto& c=counts[p*members()+s];
        d.push_back({{"plane",planes_[p]},{"member",s},{"gat",{
            {"forward_clip_fraction",c.forwardTotal?json(double(c.forwardClip)/c.forwardTotal):json()},
            {"inverse_floor_fraction",c.inverseTotal?json(double(c.inverseFloor)/c.inverseTotal):json()}}}});
    }
    return d;
}
FilteredMovie::~FilteredMovie(){
    in_.close();for(auto& part:deepParts_)part.in.close();
    if(!path_.empty()){std::error_code ec;neo2p::removeRunTree(path_.parent_path(),ec);}
}
bool deepCadMotionSupport(const core::vproc::MotionTable* motion,const core::vproc::AlignTable* alignment,
                          int path,int channel,int t,int z,int W,int H,int xbin,int32_t* rows){
    const int Wo=W/xbin;
    std::vector<uint8_t> support(size_t(W)*H,1);
    if(motion){
        core::motion::Result shift;bool measured=false;
        if(!motion->shiftForLane(path,channel,t,z,W,H,shift,&measured)||!measured)return false;
        core::motion::supportShiftsFloat(W,H,shift,support.data(),motion->opt.interpolation,nullptr,true);
    }
    std::vector<uint8_t> binned(size_t(Wo)*H,1);
    for(int y=0;y<H;++y)for(int x=0;x<Wo;++x)for(int k=0;k<xbin;++k)
        binned[size_t(y)*Wo+x]&=support[size_t(y)*W+x*xbin+k];
    if(alignment)if(const auto* a=alignment->plane(path)){
        const auto& m=a->map;std::vector<uint8_t> aligned(binned.size(),0);
        for(size_t i=0;i<aligned.size();++i){
            const float x=m.sx[i],y=m.sy[i];
            if(!std::isfinite(x)||!std::isfinite(y)||x<0||y<0||x>Wo-1||y>H-1)continue;
            const int x0=int(x),x1=int(std::ceil(x)),y0=int(y),y1=int(std::ceil(y));
            aligned[i]=binned[size_t(y0)*Wo+x0]&&binned[size_t(y0)*Wo+x1]&&
                binned[size_t(y1)*Wo+x0]&&binned[size_t(y1)*Wo+x1];
        }
        binned.swap(aligned);
    }
    // Compact, conservative mask. If a highly distorted row has disjoint
    // valid islands, discard the shorter ones rather than bridge a hole.
    for(int y=0;y<H;++y){
        int lo=0,hi=0;
        for(int x=0;x<Wo;){
            if(!binned[size_t(y)*Wo+x]){++x;continue;}
            const int begin=x;while(x<Wo&&binned[size_t(y)*Wo+x])++x;
            if(x-begin>hi-lo)lo=begin,hi=x;
        }
        rows[2*y]=lo;rows[2*y+1]=hi;
    }
    return true;
}

uint64_t filterScratchBytes(int W,int H,int T,size_t planes,const std::vector<int>& cuts,bool deepcad,
                            bool support,bool observation,int binSize,int binCount){
    auto add=[](uint64_t a,uint64_t b){return b>UINT64_MAX-a?UINT64_MAX:a+b;};
    auto mul=[](uint64_t a,uint64_t b){return a&&b>UINT64_MAX/a?UINT64_MAX:a*b;};
    if(W<=0||H<=0||T<=0||!planes||cuts.size()<2||cuts.front()!=0||cuts.back()!=T||
       !std::is_sorted(cuts.begin(),cuts.end())||binSize<0||binCount<0)return UINT64_MAX;
    const uint64_t frame=mul(mul(uint64_t(W),uint64_t(H)),4);
    if(!deepcad)return mul(mul(frame,uint64_t(T)),planes);
    uint64_t retained=0,peak=0;
    // Header allowance per tiny/large NPY, including validity/acquisition
    // masks. Metadata, logs and filesystem headroom use the common reserve.
    constexpr uint64_t header=4096;
    for(size_t p=0;p<planes;++p)for(size_t k=1;k<cuts.size();++k){
        const int begin=cuts[k-1],n=cuts[k]-begin;if(!n)continue;
        const int frames=binSize?std::min(n/binSize,binCount-begin/binSize):n;
        if(frames<0)return UINT64_MAX;
        uint64_t staged=add(mul(frame,n),header); // registered input
        staged=add(staged,mul(2,add(n,header))); // valid/acquired
        if(support||observation)staged=add(staged,add(mul(mul(uint64_t(n),H),8),header));
        if(binSize&&observation)staged=add(staged,mul(mul(mul(uint64_t(n),H),(uint64_t(W)+63)/64),8));
        retained=add(retained,add(mul(frame,frames),header)); // current + all prior outputs
        peak=std::max(peak,add(retained,staged));
    }
    return peak;
}
bool filterScratchFits(uint64_t available,uint64_t bytes,uint64_t reserve){
    return bytes<=available&&reserve<=available-bytes;
}

bool FilteredMovie::build(int W,int H,int T,const std::vector<int>& planes,const std::vector<int>& cuts,const Filters& f,
                          const Reader& base,const fs::path& scratchGiven,const std::atomic<bool>& cancel,std::string& err,
                          const ShotModel& shot,int threads,json* diagnostics,FilterTiming* timing,
                          const std::vector<fs::path>& caches,const DeepCadProgress& progress,const DeepCadLaneSupport& support,int binSize,int binCount,const ObservationReader& invalid,uint64_t scratchLimitForTest) {
    if(!f.valid(err))return false;
    if(f.gat&&!shot)return err="GAT requires raw-coordinate noise calibration",false;
    if(W<=0||H<=0||T<=0||planes.empty()||cuts.size()<2||cuts.front()!=0||cuts.back()!=T||
       !std::is_sorted(cuts.begin(),cuts.end()))return err="invalid filter dimensions or member boundaries",false;
    if(f.deepcad.enabled){
        if(caches.size()!=cuts.size()-1||std::any_of(caches.begin(),caches.end(),[](const auto& p){return p.empty();}))
            return err="DeepCAD requires one recording cache per member",false;
        for(size_t i=1;i<cuts.size();++i)if(cuts[i]>cuts[i-1]&&!f.deepcad.fits(W,H,cuts[i]-cuts[i-1],false,err)){
            err="DeepCAD member "+std::to_string(i-1)+": "+err;return false;
        }
    }
    if(binSize){
        if(!f.deepcad.enabled||binSize<1||binCount<1||int64_t(binCount)*binSize>T)return err="invalid DeepCAD direct bin settings",false;
        for(size_t i=1;i<cuts.size();++i){
            const int begin=cuts[i-1],end=cuts[i];
            if(begin%binSize||(i+1<cuts.size()&&end%binSize)||begin/binSize>=binCount||end-begin<binSize||
                !deepCadBinFits(f.deepcad,W,H,end-begin,binSize))return err="DeepCAD direct-bin member boundary or RAM budget incompatible",false;
        }
    }
    const auto scratch=ioPath(scratchGiven,112);
    binSize_=binSize;binCount_=binCount;
    px_=size_t(W)*H;T_=T;planes_=planes;valid_.assign(size_t(T)*planes.size(),0);
    auto weights=f.time==FilterKind::Gaussian?gaussian(f.t):std::vector<double>(f.time==FilterKind::None?1:size_t(f.t),1.);
    const int r=int(weights.size()/2);
    if(uint64_t(px_)*(2*r+1)*4>(uint64_t(1024)<<20))return err="temporal ring would exceed 1 GiB per lane",false;
    const uint64_t bytes=filterScratchBytes(W,H,T,planes.size(),cuts,f.deepcad.enabled,bool(support),bool(invalid),binSize,binCount);
    std::error_code ec;const auto space=neo2p::diskSpace(scratch,ec);
    if(ec)return err="cannot query temporary filter disk space: "+ec.message(),false;
    if(!filterScratchFits(std::min<uint64_t>(space.available,scratchLimitForTest),bytes,uint64_t(64)<<20))
        return err="not enough disk space for temporary float filtered movie and masks (required scratch bytes "+std::to_string(bytes)+")",false;
    const auto owned=createRunScratch(scratch,".neo2p-float-",112,ec);
    if(owned.empty())return err="cannot create temporary float movie directory: "+ec.message(),false;
    path_=owned/"movie.f32";
    std::ofstream file;
    if(f.deepcad.enabled){cuts_=cuts;deepParts_.resize(planes.size()*(cuts.size()-1));}
    else {file.open(path_,std::ios::binary|std::ios::trunc);if(!file)return err="cannot create temporary float movie",false;}
    struct Row{int t;bool valid;std::vector<float> v;std::vector<uint64_t> bits;};
    std::vector<float> raw(px_),buf(px_,0.f);
    using Clock=std::chrono::steady_clock;
    auto elapsed=[](Clock::time_point start){return std::chrono::duration<double>(Clock::now()-start).count();};
    auto readBase=[&](int t,int p,float* a){const auto start=Clock::now();bool ok=base(t,p,a);
        if(timing)timing->read+=elapsed(start);return ok;};
    for(size_t p=0;p<planes.size();++p)for(size_t segment=1;segment<cuts.size();++segment) {
        const int begin=cuts[segment-1],end=cuts[segment];int next=begin;
        if(end==begin)continue;
        std::unique_ptr<Anscombe> gat;
        const ShotNoise* model=nullptr;
        if(f.gat){
            model=shot(planes[p],int(segment-1));
            if(!model)return err="missing GAT model for lane/member",false;
            gat=std::make_unique<Anscombe>(*model);
        }
        uint64_t forwardClips=0,inverseFloor=0,forwardTotal=0,inverseTotal=0;
        auto forward=[&](float* a,const std::vector<uint64_t>* bits=nullptr){if(gat)for(size_t i=0;i<px_;++i){a[i]=gat->forward(a[i]);if(observationAt(bits,W,i)){forwardClips+=a[i]==0;++forwardTotal;}}};
        auto inverse=[&](float* a,const std::vector<uint64_t>* bits=nullptr){if(gat)for(size_t i=0;i<px_;++i){a[i]=gat->inverse(a[i]);if(observationAt(bits,W,i)){inverseFloor+=a[i]==float(model->offset);++inverseTotal;}}};
        auto write=[&](const float* a){
            const auto start=Clock::now();
            file.write(reinterpret_cast<const char*>(a),std::streamsize(px_*4));
            if(timing)timing->write+=elapsed(start);
            return bool(file);
        };
        json entry={{"plane",planes[p]},{"member",segment-1}};
        if(f.deepcad.enabled){
            if(progress)progress("DeepCAD member "+std::to_string(segment)+"/"+std::to_string(cuts.size()-1)+" plane "+std::to_string(planes[p]));
            const auto work=fs::path(path_.wstring()+L".deepcad");
            if(!fs::create_directory(work))return err="cannot create DeepCAD temporary directory",false;
            struct Cleanup{fs::path d;~Cleanup(){std::error_code ec;neo2p::removeRunTree(d,ec);}} cleanup{work};
            std::vector<uint8_t> valid,acquired;std::string fp;
            const auto input=work/"input.npy",mask=work/"valid.npy",output=work/"output.npy";
            auto read=[&](int t,float* a){return readBase(begin+t,planes[p],a);};
            DeepCadSupport laneSupport;
            if(support)laneSupport=[&](int t,int32_t* rows){return support(begin+t,planes[p],rows);};
            DeepCadInvalid laneInvalid;
            if(invalid)laneInvalid=[&](int t,std::vector<uint64_t>& bits){return invalid(begin+t,planes[p],bits);};
            json guards;
            if(!deepCadExport(W,H,end-begin,read,input,mask,valid,fp,cancel,err,laneSupport,&guards,&acquired,laneInvalid,binSize!=0))return false;
            const auto start=Clock::now();
            const int localBins=binSize?std::min((end-begin)/binSize,binCount-begin/binSize):0;
            const bool ok=deepCadRun(f.deepcad,input,mask,fp,caches[segment-1]/"deepcad-rt"/("plane"+std::to_string(planes[p])),
                output,cancel,err,entry["deepcad"],progress,false,true,binSize,localBins);
            entry["deepcad"]["motion_guard"]=guards;
            if(!ok){if(diagnostics)diagnostics->push_back(entry);return false;}
            if(timing)timing->temporal+=elapsed(start);
            auto* out=_wfopen(output.wstring().c_str(),L"rb");
            if(!out)return err="cannot read DeepCAD output",false;
            std::unique_ptr<FILE,decltype(&std::fclose)> close(out,&std::fclose);
            std::string dtype;std::vector<int64_t> shape;
            if(!readNpyHeader(out,dtype,shape)||dtype!="<f4"||shape!=std::vector<int64_t>{binSize?localBins:end-begin,H,W})
                return err="invalid DeepCAD output shape/type",false;
            const auto dataOffset=_ftelli64(out);
            for(int t=begin;t<end;++t)valid_[p*size_t(T)+t]=acquired[size_t(t-begin)];
            if(binSize){
                const auto& inf=entry["deepcad"]["inference"];
                if(inf.value("output_layout",std::string())!="bin_sums"||inf.value("bin_size",0)!=binSize||
                    inf.value("bin_count",0)!=localBins)return err="invalid DeepCAD direct-bin response",false;
            }else for(int t=begin;t<end;++t){
                if(cancel)return err="Canceled",false;
                if(std::fread(buf.data(),4,px_,out)!=px_)return err="truncated DeepCAD output",false;
                // The network has already copied excluded frames verbatim.
                // Only a missing registered acquisition is missing downstream.
                if(acquired[size_t(t-begin)]&&!std::all_of(buf.begin(),buf.end(),[](float x){return std::isfinite(x);}))
                    return err="DeepCAD output contains nonfinite valid pixels (official brightness correction may be undefined)",false;
            }
            close.reset();
            auto& part=deepParts_[p*(cuts.size()-1)+segment-1];
            part.path=fs::path(path_.wstring()+L".p"+std::to_wstring(p)+L".m"+std::to_wstring(segment-1)+L".npy");
            neo2p::renameRunEntry(output,part.path,ec);if(ec)return err="cannot retain DeepCAD filtered backing file",false;
            part.offset=dataOffset;part.in.open(part.path,std::ios::binary);
            if(!part.in)return err="cannot open DeepCAD filtered backing file",false;
            entry["deepcad"]["temporary_storage"]={{"directory",scratch.u8string()},
                {"registered_input_bytes",uint64_t(px_)*(end-begin)*4},
                {"filtered_output_bytes",uint64_t(px_)*(binSize?localBins:end-begin)*4},{"extra_output_copy",false},
                {"output_layout",binSize?"bin_sums":"frames"}};
        }else if(f.llr!=denoise::Method::None){
            // The core requires a validity mask in advance and random reads.
            // Only one member/lane is fitted at a time, so neither noise
            // estimation nor the overlap windows cross recording boundaries.
            std::vector<uint8_t> valid(size_t(end-begin),0);
            bool pairs=false;
            for(int t=begin;t<end;++t){
                if(cancel)return err="Canceled",false;
                valid[size_t(t-begin)]=valid_[p*size_t(T)+t]=readBase(t,planes[p],raw.data());
                if(valid[size_t(t-begin)]&&invalid){
                    std::vector<uint64_t> bits;
                    if(!invalid(t,planes[p],bits))return err="cannot read registered observation mask",false;
                    if(std::any_of(bits.begin(),bits.end(),[](uint64_t w){return w!=0;}))
                        return err="LLR/Wiener does not support partially invalid registered pixels; choose a finite filter or DeepCAD",false;
                }
                pairs|=t>begin&&valid[size_t(t-begin)]&&valid[size_t(t-begin-1)];
            }
            denoise::Options o;o.method=f.llr;o.threads=threads;o.patch=f.llrPatch;
            // Limit the frame-major chunk to about 512 MiB (other core work
            // arrays require additional memory). Retain 1000/200 on small images.
            o.chunk=int(std::clamp((uint64_t(512)<<20)/(uint64_t(px_)*4),uint64_t(2),uint64_t(o.chunk)));
            o.overlap=std::min(o.overlap,o.chunk/5);
            denoise::Diagnostics d;
            auto read=[&](int t,float* a){
                if(cancel)return false;
                if(!valid[size_t(t)]){std::fill_n(a,px_,0.f);return true;}
                if(!readBase(begin+t,planes[p],a))return false;
                // The core may reread frames for its noise model; report
                // forward clip counts only for ordinary XY/T ring processing.
                const auto start=Clock::now();
                if(gat&&pairs)for(size_t i=0;i<px_;++i)a[i]=gat->forward(a[i]);
                if(timing)timing->spatial+=elapsed(start);
                return true;
            };
            auto output=[&](int t,const float* a){
                if(cancel)return false;
                if(gat&&pairs&&valid[size_t(t)]){const auto start=Clock::now();std::copy_n(a,px_,buf.data());inverse(buf.data());
                    if(timing)timing->spatial+=elapsed(start);return write(buf.data());}
                return write(a);
            };
            const auto start=Clock::now();
            const double other=timing?timing->read+timing->spatial+timing->write:0;
            if(!denoise::run(end-begin,H,W,read,output,valid,o,d,err))return false;
            if(timing)timing->temporal+=std::max(0.,elapsed(start)-(timing->read+timing->spatial+timing->write-other));
            entry["llr"]=denoise::diagnosticsJson(d,o);
        } else {
        std::deque<Row> ring;
        for(int t=begin;t<end;++t) {
            if(cancel)return err="Canceled",false;
            while(!ring.empty()&&ring.front().t<t-r)ring.pop_front();
            while(next<=std::min(end-1,t+r)) {
                Row row{next,readBase(next,planes[p],raw.data()),{},{}};
                const auto start=Clock::now();
                if(row.valid){
                    if(invalid&&!invalid(next,planes[p],row.bits))return err="cannot read registered observation mask",false;
                    forward(raw.data(),&row.bits);row.v.resize(px_);spatialFilter(W,H,f,raw.data(),row.v.data(),&row.bits);
                }
                if(timing)timing->spatial+=elapsed(start);
                ring.push_back(std::move(row));++next;
            }
            const bool center=ring[size_t(t-ring.front().t)].valid;
            valid_[p*size_t(T)+t]=center;
            if(center) {
                std::vector<const float*> v;std::vector<double> w;std::vector<const std::vector<uint64_t>*> bits;
                for(const auto& row:ring)if(row.valid){v.push_back(row.v.data());w.push_back(weights[size_t(row.t-t+r)]);bits.push_back(&row.bits);}
                const auto start=Clock::now();
                temporalReduce(v,w,f.time,px_,buf.data(),W,bits);
                inverse(buf.data(),&ring[size_t(t-ring.front().t)].bits);
                if(timing)timing->temporal+=elapsed(start);
            } else std::fill(buf.begin(),buf.end(),0.f);
            if(!write(buf.data()))return err="temporary float movie write failed",false;
        }
        }
        if(gat)entry["gat"]={{"forward_clip_fraction",forwardTotal?json(double(forwardClips)/forwardTotal):json()},
                             {"inverse_floor_fraction",inverseTotal?json(double(inverseFloor)/inverseTotal):json()}};
        if(diagnostics&&(gat||f.llr!=denoise::Method::None||f.deepcad.enabled))diagnostics->push_back(std::move(entry));
    }
    if(f.deepcad.enabled)return true;
    file.close();if(!file)return err="temporary float movie close failed",false;
    in_.open(path_,std::ios::binary);return bool(in_)||(err="cannot read temporary float movie",false);
}
bool FilteredMovie::valid(int t,int plane)const {
    if(t<0||t>=T_)return false;
    const auto it=std::find(planes_.begin(),planes_.end(),plane);
    return it!=planes_.end()&&valid_[size_t(it-planes_.begin())*T_+t];
}
bool FilteredMovie::read(int t,int plane,float* out)const {
    if(binSize_||t<0||t>=T_)return false;
    const auto it=std::find(planes_.begin(),planes_.end(),plane);if(it==planes_.end())return false;
    const size_t i=size_t(it-planes_.begin())*T_+t;
    if(!valid_[i])return false;
    std::lock_guard<std::mutex> lock(mutex_);
    if(!deepParts_.empty()){
        const auto s=size_t(std::upper_bound(cuts_.begin(),cuts_.end(),t)-cuts_.begin()-1);
        auto& part=deepParts_[size_t(it-planes_.begin())*(cuts_.size()-1)+s];
        part.in.clear();part.in.seekg(part.offset+std::streamoff(uint64_t(t-cuts_[s])*px_*4));
        part.in.read(reinterpret_cast<char*>(out),std::streamsize(px_*4));
        if(!part.in)throw std::runtime_error("DeepCAD temporary float movie read failed");
        return true;
    }
    in_.clear();in_.seekg(std::streamoff(uint64_t(i)*px_*4));in_.read(reinterpret_cast<char*>(out),std::streamsize(px_*4));
    if(!in_)throw std::runtime_error("temporary float movie read failed");
    return true;
}

bool FilteredMovie::readBinSum(int b,int plane,float* out)const {
    if(!binSize_||b<0||b>=binCount_)return false;
    const auto it=std::find(planes_.begin(),planes_.end(),plane);if(it==planes_.end())return false;
    const auto t=b*binSize_;
    const auto s=size_t(std::upper_bound(cuts_.begin(),cuts_.end(),t)-cuts_.begin()-1);
    std::lock_guard<std::mutex> lock(mutex_);
    auto& part=deepParts_[size_t(it-planes_.begin())*(cuts_.size()-1)+s];
    part.in.clear();part.in.seekg(part.offset+std::streamoff(uint64_t((t-cuts_[s])/binSize_)*px_*4));
    part.in.read(reinterpret_cast<char*>(out),std::streamsize(px_*4));
    return bool(part.in);
}

bool noiseDiagnostic(int W,int H,const std::vector<int>& cuts,int maxPairs,const Reader& src,int plane,const Support& mask,
                     int step,const fs::path& prefix,json& info,const std::atomic<bool>& cancel,std::string& err) {
    const size_t px=size_t(W)*H;std::vector<int> times;
    for(size_t j=1;j<cuts.size();++j)for(int t=cuts[j-1];t+step<cuts[j];++t)
        if(((t-cuts[j-1])/step)%2==0)times.push_back(t);
    const int n=std::min(maxPairs,int(times.size()));
    struct Moment{double a=0,b=0,aa=0,bb=0,ab=0;uint64_t n=0;void add(double x,double y){a+=x;b+=y;aa+=x*x;bb+=y*y;ab+=x*y;++n;}
        double corr()const{if(n<2)return std::nan("");double d=(aa-a*a/n)*(bb-b*b/n);return d>0?(ab-a*b/n)/std::sqrt(d):std::nan("");}};
    std::array<std::array<Moment,6>,2> ac{};
    std::vector<double> m(px,0),sum(px,0),sq(px,0);std::vector<uint32_t> count(px,0);
    std::vector<float> a(px),b(px),d(px);std::vector<uint8_t> valid(px);int pairs=0;
    for(int k=0;k<n&&!cancel;++k) {
        const int t=times[size_t(int64_t(k)*times.size()/n)];
        if(!src(t,plane,a.data())||!src(t+step,plane,b.data()))continue;
        ++pairs;
        for(int y=0;y<H;++y)for(int x=0;x<W;++x) {
            const size_t i=size_t(y)*W+x;
            valid[i]=std::isfinite(a[i])&&std::isfinite(b[i])&&(!mask||(mask(t,x,y)&&mask(t+step,x,y)));
            if(!valid[i])continue;
            d[i]=b[i]-a[i];m[i]+=(double(a[i])+b[i])*.5;sum[i]+=d[i];sq[i]+=double(d[i])*d[i];++count[i];
        }
        for(int y=0;y<H;++y)for(int x=0;x<W;++x) {
            const size_t i=size_t(y)*W+x;if(!valid[i])continue;
            for(int lag=0;lag<=5;++lag){
                if(x+lag<W&&valid[i+lag])ac[0][lag].add(d[i],d[i+lag]);
                if(y+lag<H&&valid[i+size_t(lag)*W])ac[1][lag].add(d[i],d[i+size_t(lag)*W]);
            }
        }
    }
    if(cancel)return err="Canceled",false;
    const float nan=std::numeric_limits<float>::quiet_NaN();std::vector<float> mean(px,nan),var(px,nan);
    Moment mv;
    for(size_t i=0;i<px;++i)if(count[i]>1) {
        mean[i]=float(m[i]/count[i]);var[i]=float(std::max(0.,(sq[i]-sum[i]*sum[i]/count[i])/(2*(count[i]-1))));mv.add(mean[i],var[i]);
    }
    if(!checkRunDirectory(prefix.parent_path(),err))return false;
    auto file=[&](const char* tail){return ioPath(fs::path(prefix.wstring()+fs::u8path(tail).wstring()));};
    if(!writeNpy(file("_mean.npy"),"<f4",{H,W},mean)||!writeNpy(file("_variance.npy"),"<f4",{H,W},var)||
       !writeNpy(file("_pairs.npy"),"<u4",{H,W},count))return err="cannot write noise diagnostics",false;
    const double den=mv.n?mv.aa-mv.a*mv.a/mv.n:0;
    const double slope=den>0?(mv.ab-mv.a*mv.b/mv.n)/den:std::nan("");
    std::vector<double> x,y;for(int k=0;k<=5;++k){x.push_back(ac[0][k].corr());y.push_back(ac[1][k].corr());}
    info={{"pairs",pairs},{"requested_pairs",maxPairs},{"frame_difference",step},{"acf_x",x},{"acf_y",y},
          {"variance_mean_slope",slope},{"variance_mean_intercept",mv.n?(mv.b-slope*mv.a)/mv.n:std::nan("")},
          {"variance_mean_correlation",mv.corr()},{"prefix",prefix.filename().u8string()},
          {"variance","unbiased variance of temporal difference / 2; movement and calcium can remain"}};
    return true;
}
} // namespace neo2p::preprocess
