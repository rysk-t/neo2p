// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// Diagnostic command only. Nothing is written to the recording or its cache.

#include "commands.h"
#include "scan_correct.h"
#include "scan_recording.h"
#include "npy.h"
#include "run_path.h"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cwchar>
#include <fstream>
#include <iomanip>
#include <limits>
#include <regex>
#include <sstream>

namespace neo2p::core::vproc {
namespace fs = std::filesystem;
namespace {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
constexpr double pi = 3.14159265358979323846;

double elapsed(Clock::time_point from) { return std::chrono::duration<double>(Clock::now()-from).count(); }
int fail(const std::string& why) { std::fprintf(stderr,"--scan-estimate: %s\n",why.c_str()); return 1; }

bool positiveInt(const wchar_t* arg, int& n, bool zero = false) {
    wchar_t* end = nullptr;
    const long long v = std::wcstoll(arg,&end,10);
    if (!end || end == arg || *end || v < (zero?0:1) || v > std::numeric_limits<int>::max()) return false;
    n = int(v);
    return true;
}

// Explicit contiguous numbered TIFFs, including series whose first file is not _000.
// The suffix and directory are not globbed (no partial downloads are opened).
bool tiffSequence(const fs::path& first, int n, std::vector<fs::path>& paths) {
    std::string ext = first.extension().u8string();
    std::transform(ext.begin(),ext.end(),ext.begin(),[](unsigned char c){return char(std::tolower(c));});
    if (ext != ".tif" && ext != ".tiff") return false;
    if (n == 1) { paths.push_back(first); return fs::is_regular_file(first); }
    std::smatch m;
    const std::string stem = first.stem().u8string();
    if (!std::regex_match(stem,m,std::regex("^(.*_)([0-9]+)$"))) return false;
    const auto start = std::stoll(m[2].str());
    for (int i = 0; i < n; ++i) {
        std::ostringstream name;
        name << m[1].str() << std::setfill('0') << std::setw(int(m[2].length())) << start+i << first.extension().u8string();
        paths.push_back(first.parent_path()/fs::u8path(name.str()));
        if (!fs::is_regular_file(paths.back())) return false;
    }
    return true;
}

} // namespace

bool hasScanMetadata(const Recording& r){
    if(!r.gapMask.empty())return true; // unknown dwell of the gap support cannot be overridden
    for(const auto& desc:r.scanImage4Descriptions)
        if(!tiffValue(desc,"scanimage.SI4.scanMode").empty())return true;
    if(r.nd2&&!r.nd2ScanDirection.empty())return true;
    if(r.session.is_object()&&r.session.contains("scan")){
        const auto& s=r.session.at("scan");
        if(s.is_object()&&(s.contains("bidirectional")||s.contains("samples_per_pixel")))return true;
    }
    return false;
}

scan::ScanGeometry scanGeometry(const Recording& r, bool uniform, int firstOrdinal, Json& meta, double& nsPerUnit,const scan::GeometryOverride& manual) {
    auto disabled = [&](const char* reason) {
        auto g = scan::ScanGeometry::uniform(r.W,r.H,r.H,false);
        g.source = reason;
        return g;
    };
    scan::ScanGeometry g = disabled("no bidirectional scan metadata");
    nsPerUnit = 0;
    if(manual.bidirectional){
        std::string err;
        if(!manual.valid(err))return disabled("invalid manual scan geometry");
        if(manual.detectBidirectional||manual.estimateFill)throw std::invalid_argument("unresolved automatic scan geometry");
        if(!r.gapMask.empty())throw std::invalid_argument("manual bidirectional geometry cannot establish the dwell of known gap pixels");
        if(hasScanMetadata(r))throw std::invalid_argument("manual bidirectional geometry is only for recordings without scan metadata");
        // Explicit assumption only; no claim of known physical timing or PMT response.
        const bool sine=manual.fillTime>0&&!uniform;
        g=sine?scan::ScanGeometry::sinusoidal(r.W,r.H,r.H,manual.fillTime):scan::ScanGeometry::uniform(r.W,r.H,r.H,true);
        g.firstDirection=manual.forwardParity==1?1:0;
        g.source=sine?"user-assumed bidirectional sinusoidal dwell":"user-assumed bidirectional constant velocity";
        meta["manual_scan_geometry"]={{"bidirectional",true},{"forward_parity",g.firstDirection},{"fill_time",sine?manual.fillTime:0.0},
                                      {"lines_per_frame_assumed",r.H}};
        meta["ns_conversion"]="not established (manual geometry has no absolute dwell calibration)";
    } else if (!r.scanImage4Descriptions.empty()) {
        const std::string prefix = "scanimage.SI4.";
        const auto& desc = r.scanImage4Descriptions.front();
        auto field = [&](const std::string& k) { return tiffValue(desc,prefix+k); };
        auto number = [&](const std::string& k) {
            const std::string s = field(k);
            char* end = nullptr;
            const double x = std::strtod(s.c_str(),&end);
            return end != s.c_str() && std::isfinite(x) ? x : 0.0;
        };
        for (const char* key : {"scanMode","scanLinesPerFrame","scanPixelsPerLine","scanFillFraction","scanFillFractionSpatial",
                 "scanPixelTimeMaxMinRatio","scanLinePeriod","scanPixelTimeMean","scanFrameRate","scanPhase","scanPhaseFine",
                 "acqNumAveragedFrames"}) meta[key] = field(key);
        // Only file-level headers are retained by the TIFF reader. A changed scan
        // setup across parts is not one calibration.
        for (const auto& hd : r.scanImage4Descriptions)
            for (const char* key : {"scanMode","scanLinesPerFrame","scanPixelsPerLine","scanFillFraction","scanFillFractionSpatial",
                                    "scanLinePeriod","scanPixelTimeMean","scanPhase","scanPhaseFine","acqNumAveragedFrames"})
                if (tiffValue(hd,prefix+key) != field(key)) return disabled("ScanImage 4 scan metadata changes between TIFF parts");
        const double lines = number("scanLinesPerFrame"), pixels = number("scanPixelsPerLine"), fill = number("scanFillFraction");
        if (field("scanMode").find("bidirectional") == std::string::npos) return disabled("ScanImage 4 is not explicitly bidirectional");
        if (lines < r.H || lines > std::numeric_limits<int>::max() || lines != int(lines) ||
            (pixels > 0 && pixels != r.W)) return disabled("ScanImage 4 line geometry is missing or inconsistent");
        g = scan::ScanGeometry::sinusoidal(r.W,r.H,int(lines),fill);
        meta["formula_spatial_fill"] = fill > 0 && fill <= 1 ? Json(std::sin(pi*fill/2)) : Json(nullptr);
        const double period = number("scanLinePeriod"), header = number("scanPixelTimeMean");
        const double formula = period*fill/r.W;
        meta["header_mean_dwell_ns"] = header > 0 ? Json(header*1e9) : Json(nullptr);
        meta["formula_mean_dwell_ns"] = formula > 0 ? Json(formula*1e9) : Json(nullptr);
        meta["header_to_formula_dwell_ratio"] = formula > 0 && header > 0 ? Json(header/formula) : Json(nullptr);
        meta["ns_conversion"] = "not established (no verified ADC frequency / dwell calibration)";
        if ((g.linesPerFrame & 1) && number("acqNumAveragedFrames") != 1)
            return disabled("odd line count and unknown or averaged physical frames");
    } else if (r.nd2) {
        meta["scanner"] = r.nd2Scanner;
        meta["scan_direction"] = r.nd2ScanDirection;
        meta["line_average"] = r.nd2LineAverage;
        meta["ns_conversion"] = "not established (pixel dwell / ADC rate are unknown)";
        if (r.nd2Scanner == "Resonant" && r.nd2ScanDirection == "Bi-Direction" && r.nd2LineAverage == "None") {
            if (r.H & 1) return disabled("ND2 odd image height: physical lines per frame not known");
            g = scan::ScanGeometry::uniform(r.W,r.H,r.H,true);
            g.source = "Nikon ND2 resonant bidirectional (constant velocity approximation; dwell shape unknown)";
        } else return disabled("ND2 not confirmed resonant bidirectional without line averaging");
    } else if (r.session.is_object() && r.session.contains("scan")) {
        try {
            const auto& s = r.session.at("scan");
            const int lines = s.value("lines_per_frame",0);
            if (lines < r.H) return disabled("scan line count not known");
            if (s.contains("samples_per_pixel")) {
                const auto& sp = s.at("samples_per_pixel");
                const auto f = sp.value("forward",std::vector<double>{}), b = sp.value("backward",std::vector<double>{});
                g = scan::ScanGeometry::sampling(r.W,r.H,lines,f,b);
            } else if (s.value("bidirectional",false)) {
                g = scan::ScanGeometry::uniform(r.W,r.H,lines,true);
            }
            if (s.contains("bidirectional") && !s.at("bidirectional").get<bool>()) g.bidirectional = false;
            // Convert only an explicit ADC sample rate, not a frame or line frequency.
            const double hz = s.value("adc_sample_rate_hz",0.0);
            if (hz > 0 && std::isfinite(hz) && g.centerSamples > 0) {
                nsPerUnit = 1e9*g.centerSamples/hz;
                meta["adc_sample_rate_hz"] = hz;
            }
        } catch (const std::exception&) { return disabled("invalid session scan metadata"); }
    }
    if (g.bidirectional && (g.linesPerFrame & 1) &&
        (firstOrdinal < 0 || r.Z != 1 || r.planes != 1 || r.cfg.average != 1 ||
         r.filledBlocks > 0 || r.framesPerCycle != 1))
        return disabled("odd line count: physical scan ordinal is ambiguous (need consecutive single-plane unaveraged frames and --first-scan-ordinal)");
    if (uniform && g.bidirectional&&!manual.bidirectional) {
        auto count = g.dwell;
        for (auto& direction : count)
            for (double& d : direction) if (d > 0) d = 1;
        g = scan::ScanGeometry::sampling(r.W,r.H,g.linesPerFrame,count[0],count[1]);
        g.source = "constant velocity comparison (measured support unchanged)";
        g.centerSamples = 0;
        nsPerUnit = 0;
    }
    meta["first_scan_ordinal"] = firstOrdinal >= 0 ? Json(firstOrdinal) : Json(nullptr);
    meta["direction_convention"] = g.firstDirection?"row 1 of even physical scan ordinal is forward (+x)":"row 0 of even physical scan ordinal is forward (+x)";
    return g;
}

static Json fitJson(const scan::Estimate& e, double nsPerUnit) {
    // An unresolved fit has no point estimate; its interval is restricted to the
    // search range where finite, not evidence that the true parameter is inside it.
    Json j = {{"value",e.valid?Json(e.value):Json(nullptr)}, {"interval95",{e.blocks?Json(e.lo):Json(nullptr),e.blocks?Json(e.hi):Json(nullptr)}},
              {"valid",e.valid},{"blocks",e.blocks},{"loss",e.blocks?Json(e.loss):Json(nullptr)},{"reason",e.reason}};
    if (nsPerUnit > 0 && e.valid) {
        j["value_ns"] = e.value*nsPerUnit;
        j["interval95_ns"] = {e.lo*nsPerUnit,e.hi*nsPerUnit};
    }
    return j;
}

Json scanEstimateJson(const scan::ScanEstimate& e, double nsPerUnit) {
    Json j = {{"noise_tau",fitJson(e.noiseTau,nsPerUnit)},{"joint_tau",fitJson(e.jointTau,nsPerUnit)},
              {"joint_delta",fitJson(e.jointDelay,nsPerUnit)},{"effective_phase",fitJson(e.effective,nsPerUnit)},
              {"conditional_delta",fitJson(e.conditionalDelay,nsPerUnit)},
              {"applied",e.apply},{"phase_only",e.phaseOnly},{"method",e.method},{"fallback",e.fallback},
              {"applied_delta",e.apply&&!e.phaseOnly?Json(e.delay):Json(nullptr)},{"applied_tau",e.tau},
              {"applied_effective_phase",e.phaseOnly?Json(e.delay):Json(nullptr)}};
    if (nsPerUnit > 0 && e.apply) {
        j["applied_tau_ns"] = e.tau*nsPerUnit;
        j[e.phaseOnly?"applied_effective_phase_ns":"applied_delta_ns"] = e.delay*nsPerUnit;
    }
    return j;
}

bool scanTauEvidenceAgrees(const Json& j){
    auto fit=[&](const char* key){
        scan::Estimate e;
        if(!j.contains(key))return e;
        const auto& f=j.at(key);
        if(!f.is_object()||!f.value("valid",false)||!f.contains("interval95")||!f.contains("value")||!f.at("value").is_number())return e;
        const auto& i=f.at("interval95");
        if(!i.is_array()||i.size()!=2||!i[0].is_number()||!i[1].is_number())return e;
        e.value=f.at("value").get<double>();e.lo=i[0].get<double>();e.hi=i[1].get<double>();
        e.valid=std::isfinite(e.value)&&std::isfinite(e.lo)&&std::isfinite(e.hi)&&e.lo<=e.value&&e.value<=e.hi;
        return e;
    };
    return scan::tauEvidenceAgrees(fit("noise_tau"),fit("joint_tau"))&&fit("joint_delta").valid;
}

scan::PhaseKernel scanKernelFromJson(const Json& root){
    const auto a=root.value("algorithm",std::string(scan::kCorrectionAlgorithm));
    if(a==scan::correctionAlgorithm(scan::PhaseKernel::Short))return scan::PhaseKernel::Short;
    if(a==scan::correctionAlgorithm(scan::PhaseKernel::Long))return scan::PhaseKernel::Long;
    throw std::runtime_error("unknown scan calibration kernel algorithm; estimate again");
}

Json scanProposalJson(const scan::GeometryProposal& p){
    return {{"bidirectional_evidence",p.bidirectional},{"reason",p.reason},{"frames",p.frames},
            {"phase",fitJson(p.phase,0)},{"fill",fitJson(p.fill,0)},{"fill_best_candidate",p.fill.blocks?Json(p.fill.value):Json(nullptr)},
            {"consistent_bands",p.consistentBands},{"loss_zero",p.lossZero},{"loss_uniform",p.lossUniform},{"loss_sine",p.lossSine},
            {"residual_before",p.residualBefore},{"residual_after",p.residualAfter},
            {"interpretation","image-derived phase evidence only; absence is not proof of unidirectional scanning; fill interval is approximate"}};
}

namespace {
// For each of six y bands, select bright, textured even rows. Compare the
// even row with the odd row on EACH side separately. A real alternating
// displacement has the same sign in both comparisons; a diagonal feature
// has opposite signs. Normalized row correlations remove DC/brightness
// differences. The interval is an empirical band range, not hardware CI.
struct RowShift {double dx=0,corr=0;bool valid=false;};
RowShift rowShift(const std::array<double,9>& score,int count){
    if(!count)return {};
    const int k=int(std::max_element(score.begin(),score.end())-score.begin());
    if(k==0||k==8||score[k]/count<.15)return {};
    const double den=score[k-1]-2*score[k]+score[k+1];
    if(!(den< -1e-8))return {};
    return {k-4+std::clamp(.5*(score[k-1]-score[k+1])/den,-.5,.5),score[k]/count,true};
}
double rowCorr(const float* a,const float* b,int w,int shift){
    // All candidate shifts use the same interior support.
    double sa=0,sb=0,aa=0,bb=0,ab=0;int n=0;
    for(int x=8;x<w-8;x+=2){
        // Smooth the row locally before comparing: a few sampled frames
        // on low-photon-count data otherwise have little adjacent-row
        // gradient correlation. Demeaning each pair removes vertical DC.
        double u=0,v=0;
        for(int j=-2;j<=2;++j){u+=a[x+j];v+=b[x+shift+j];}
        sa+=u;sb+=v;aa+=u*u;bb+=v*v;ab+=u*v;++n;
    }
    if(!n)return 0;
    const double x=aa-sa*sa/n,y=bb-sb*sb/n;
    return x>0&&y>0?(ab-sa*sb/n)/std::sqrt(x*y):0;
}
Json inspectLane(const Recording& r,int sig,const std::atomic<bool>* cancel){
    const int w=r.W,h=r.H,total=int(std::min<int64_t>(INT32_MAX,int64_t(r.T)*r.Z)),n=std::min(16,total);
    Json j={{"lane",sig},{"status","unknown"},{"frames",0}};
    if(w<96||h<24||(h&1)||n<4){j["reason"]="insufficient samples or unknown odd-height scan parity";return j;}
    const size_t px=size_t(w)*h;
    std::vector<float> mean(px,0),frame(px);PlaneReader rd;int got=0;
    for(int k=0;k<n;++k){
        if(cancel&&*cancel)return j;
        const int i=int(int64_t(k)*total/n),t=i/r.Z,z=i%r.Z;
        if(r.missing(t,z,sig/r.adCh)||!r.readScanPlane(t,z,sig,frame.data(),rd.buf,rd.own[0]))continue;
        ++got;
        for(size_t p=0;p<px;++p)mean[p]+=frame[p];
    }
    j["frames"]=got;
    if(got<4){j["reason"]="insufficient valid frames";return j;}
    std::vector<double> shifts,above,below;int same=0;
    for(int band=0;band<6;++band){
        std::vector<std::pair<double,int>> rows;
        const int a=std::max(2,(band*h/6+1)&~1),b=std::min(h-1,(band+1)*h/6);
        for(int y=a;y<b;y+=2){
            const auto* p=mean.data()+size_t(y)*w;double brightness=0,texture=0;
            for(int x=8;x<w-8;x+=4){brightness+=p[x];const double d=double(p[x+2])-p[x-2];texture+=d*d;}
            if(texture>0)rows.push_back({brightness,y});
        }
        std::sort(rows.begin(),rows.end(),[](auto a,auto b){return a.first>b.first;});
        std::array<double,9> up{},down{};int pairs=0;
        for(size_t i=0;i<std::min<size_t>(24,rows.size());++i){
            const int y=rows[i].second;const auto* p=mean.data()+size_t(y)*w;
            std::array<double,9> u{},d{};
            for(int k=-4;k<=4;++k){
                u[k+4]=rowCorr(p,p-w,w,k);d[k+4]=rowCorr(p,p+w,w,k);
            }
            // Reject untextured/uncorrelated pairs regardless of shift.
            if(*std::max_element(u.begin(),u.end())<.15||*std::max_element(d.begin(),d.end())<.15)continue;
            for(int k=0;k<9;++k){up[k]+=u[k];down[k]+=d[k];}++pairs;
        }
        if(pairs<3)continue;
        const auto u=rowShift(up,pairs),d=rowShift(down,pairs);
        if(!u.valid||!d.valid)continue;
        above.push_back(u.dx);below.push_back(d.dx);shifts.push_back((u.dx+d.dx)/2);
        same+=u.dx*d.dx>0&&std::abs(u.dx-d.dx)<.8;
    }
    j["bands"]=shifts.size();j["same_sign_bands"]=same;j["band_shift_pixels"]=shifts;
    if(shifts.size()<4){j["reason"]="too few textured, correlated row bands";return j;}
    auto median=[](std::vector<double> v){std::sort(v.begin(),v.end());return (v[(v.size()-1)/2]+v[v.size()/2])/2;};
    const double shift=median(shifts),u=median(above),d=median(below);
    const auto [lo,hi]=std::minmax_element(shifts.begin(),shifts.end());
    j["shift_pixels"]=shift;j["band_range_pixels"]={*lo,*hi};j["above_pixels"]=u;j["below_pixels"]=d;
    if(std::abs(shift)<.18&&*lo>-.4&&*hi<.4){j["status"]="none";j["reason"]="no reproducible alternating-row displacement";return j;}
    const int consistent=int(std::count_if(shifts.begin(),shifts.end(),[&](double v){return v*shift>0&&std::abs(v)>.18;}));
    if(std::abs(shift)<.22||consistent<4||same<4||u*d<=0||std::abs(u-d)>.7){
        j["reason"]="row pairings or bands disagree; tissue structure or unresolved phase";return j;
    }
    // Only a positive quick screen needs the more expensive spectral fill
    // proposal. Reuse the same means, not hundreds of additional frames.
    const auto g=scan::ScanGeometry::uniform(w,h,h,true);
    scan::Diagnostics means;means.frames=got;
    for(auto& v:means.before)v.assign(px,std::numeric_limits<float>::quiet_NaN());
    for(int y=0;y<h;++y)for(int x=0;x<w;++x){
        const size_t p=size_t(y)*w+x;means.before[y&1][p]=mean[p]/got;
    }
    auto p=scan::proposeGeometry(g,means);j["geometry_proposal"]=scanProposalJson(p);
    if(!p.bidirectional){j["reason"]="quick displacement not confirmed by symmetric spectral phase";return j;}
    j["status"]="present";j["reason"]="both adjacent-row pairings and spectral phase agree";
    j["proposal"]={{"bidirectional",true},{"forward_parity",0},{"fill_time",p.fill.valid?p.fill.value:0.0},
        {"fill_interval",p.fill.blocks?Json::array({p.fill.lo,p.fill.hi}):Json(nullptr)},
        {"fill_resolved",p.fill.valid},{"width_pixels",w},{"phase",p.phase.value}};
    return j;
}
}

Json inspectScanDirection(const Recording& r,const std::atomic<bool>* cancel){
    const auto start=Clock::now();
    Json result={{"source","image"},{"status","unknown"},{"reason","no resolved lane"},{"width_pixels",r.W},{"lanes",Json::array()}};
    for(int sig=0;sig<r.C;++sig){
        if(cancel&&*cancel)break;
        auto lane=inspectLane(r,sig,cancel);
        result["lanes"].push_back(lane);
        if(sig==0||lane["status"]=="present"||(lane["status"]=="none"&&result["status"]=="unknown")||
           (result["status"]=="unknown"&&!result.contains("shift_pixels")&&lane.contains("shift_pixels"))){
            auto lanes=std::move(result["lanes"]);result=lane;result["source"]="image";result["width_pixels"]=r.W;result["lanes"]=std::move(lanes);
        }
        if(result["status"]=="present")break; // one resolved lane establishes alternating displacements
    }
    if(hasScanMetadata(r)){
        Json meta;double ns=0;const auto g=scanGeometry(r,false,-1,meta,ns,{});
        result["source"]="metadata";result["metadata_bidirectional"]=g.bidirectional;result["metadata_geometry"]=g.source;
    }
    result["elapsed_s"]=elapsed(start);return result;
}
scan::GeometryOverride suggestedScanOverride(const Json& e){
    if(e.value("source",std::string())!="image"||e.value("status",std::string())!="present"||!e.contains("proposal"))return {};
    const auto& p=e.at("proposal");return {true,p.at("forward_parity").get<int>(),p.at("fill_time").get<double>()};
}
std::string scanDirectionSummary(const Json& e){
    std::ostringstream s;s<<std::fixed<<std::setprecision(3)<<"image phase "<<e.value("status",std::string());
    if(e.contains("shift_pixels")){
        const auto& a=e.at("band_range_pixels");
        s<<": odd/even shift "<<e.at("shift_pixels").get<double>()<<" px, band range ["<<a[0].get<double>()<<", "<<a[1].get<double>()<<"]";
    }
    if(e.contains("metadata_bidirectional"))s<<"; metadata "<<(e.at("metadata_bidirectional").get<bool>()?"bidirectional":"no supported bidirectional geometry")
        <<" ("<<e.value("metadata_geometry",std::string())<<")";
    if(e.contains("proposal")){const auto& p=e.at("proposal");s<<"; proposal bidirectional, forward even, fill "<<p.at("fill_time").get<double>()
        <<", width "<<p.at("width_pixels").get<int>()<<" px";
        const auto& a=p.at("fill_interval");if(a.is_array())s<<", fill interval ["<<a[0].get<double>()<<", "<<a[1].get<double>()<<"]";
        if(!p.value("fill_resolved",false))s<<" (fill unresolved, uniform dwell)";
    }
    s<<" ("<<e.value("elapsed_s",0.)<<" s) "<<e.value("reason",std::string());return s.str();
}

scan::GeometryProposal proposeScan(const Recording& r,const scan::ScanGeometry& g,int frames,int z,int sig,int firstOrdinal,
                                 const scan::Diagnostics* means,const std::atomic<bool>* cancel,int begin){
    if(g.bidirectional&&means)return scan::proposeGeometry(g,*means);
    if(!r.gapMask.empty()&&!g.bidirectional){scan::GeometryProposal p;p.reason="unknown gap support";return p;}
    if(!g.bidirectional&&(r.H&1)){scan::GeometryProposal p;p.reason="odd image height: physical scan ordinal unknown";return p;}
    const auto hypothesis=g.bidirectional?g:scan::ScanGeometry::uniform(r.W,r.H,r.H,true);
    PlaneReader rd;const size_t px=size_t(r.W)*r.H;
    const int total=z<0?int(std::min<int64_t>(int64_t(r.T)*r.Z,INT32_MAX)):r.T;
    const int n=std::min(frames,total-begin);
    return scan::proposeGeometry(hypothesis,n,[&](int k,std::vector<float>& v){
        if(cancel&&*cancel)return false;
        const int i=z<0?int(int64_t(k)*total/n):begin+k;
        const int t=z<0?i/r.Z:i,zz=z<0?i%r.Z:z;
        if(r.missing(t,zz,sig/r.adCh))return false;
        v.resize(px);return r.readScanPlane(t,zz,sig,v.data(),rd.buf,rd.own[0]);
    },[&](int t){return int64_t(t)+begin+std::max(0,firstOrdinal);});
}

scan::GeometryOverride resolveScanOverride(const Recording& r,const scan::GeometryOverride& manual,int frames,int firstOrdinal,
                                        Json& proposal,const std::atomic<bool>* cancel){
    if(!manual.detectBidirectional&&!manual.estimateFill)return manual;
    if(hasScanMetadata(r))throw std::invalid_argument("automatic manual scan geometry is only for recordings without scan metadata or known gaps");
    scan::GeometryOverride resolved=manual;
    resolved.detectBidirectional=resolved.estimateFill=false;
    if(r.C!=1){proposal={{"bidirectional_evidence",false},{"reason","automatic geometry selection requires a single lane; inspect per-lane proposals and specify geometry"}};return {};}
    const auto g=scan::ScanGeometry::uniform(r.W,r.H,r.H,false);
    const auto p=proposeScan(r,g,frames,r.Z==1?0:-1,0,firstOrdinal,nullptr,cancel);
    proposal=scanProposalJson(p);
    if(!p.bidirectional||(manual.estimateFill&&!p.fill.valid))return {};
    if(manual.estimateFill)resolved.fillTime=p.fill.value;
    return resolved;
}

namespace {
bool saveMeans(const fs::path& out, const std::string& stem, const scan::ScanGeometry& g, const scan::Diagnostics& d) {
    const std::vector<int64_t> shape = {g.height,g.width};
    for (int direction = 0; direction < 2; ++direction) {
        const auto name = stem+(direction?"_backward":"_forward");
        if (!writeNpy(out/(name+"_before.npy"),"<f4",shape,d.before[direction]) ||
            !writeNpy(out/(name+"_after.npy"),"<f4",shape,d.after[direction])) return false;
    }
    return true;
}

} // namespace

int scanEstimateCheck(const fs::path& path, const fs::path& givenOut, int argc, wchar_t** argv, int first) {
    const auto out=ioPath(givenOut,80);
    try {
        int frames = 400, tiffCount = 0, firstOrdinal = -1, onlyZ = -1;
        bool uniform = false, phaseOnly=false;
        scan::PhaseKernel kernel=scan::PhaseKernel::Short;
        int suiteFrames=0;
        scan::GeometryOverride manual;
        for (int i = first; i < argc; ++i) {
            const std::wstring a = argv[i];
            if (a == L"--uniform") uniform = true;
            else if(a==L"--phase-only")phaseOnly=true;
            else if(a==L"--scan-kernel"&&i+1<argc){
                const std::wstring v=argv[++i];if(v!=L"short"&&v!=L"long")return fail("--scan-kernel: short or long");
                kernel=v==L"long"?scan::PhaseKernel::Long:scan::PhaseKernel::Short;
            }
            else if(a==L"--suite2p-bidiphase"&&i+1<argc&&positiveInt(argv[i+1],suiteFrames))++i;
            else if(a==L"--scan-bidirectional"){
                manual.bidirectional=true;
                if(i+1<argc&&std::wstring(argv[i+1])==L"auto"){++i;manual.detectBidirectional=true;}
            }
            else if(a==L"--scan-forward"&&i+1<argc){
                const std::wstring v=argv[++i];if(v!=L"even"&&v!=L"odd")return fail("--scan-forward: even or odd");
                manual.forwardParity=v==L"odd"?1:0;
            } else if(a==L"--scan-fill"&&i+1<argc){
                if(std::wstring(argv[i+1])==L"auto"){++i;manual.estimateFill=true;continue;}
                wchar_t* end=nullptr;const auto* v=argv[++i];manual.fillTime=std::wcstod(v,&end);
                if(end==v||*end||!(manual.fillTime>=0&&manual.fillTime<=1))return fail("--scan-fill: 0 (uniform) or time fraction (0,1]");
            }
            else if (a == L"--frames" && i+1 < argc && positiveInt(argv[i+1],frames)) ++i;
            else if (a == L"--tiff-count" && i+1 < argc && positiveInt(argv[i+1],tiffCount)) ++i;
            else if (a == L"--first-scan-ordinal" && i+1 < argc && positiveInt(argv[i+1],firstOrdinal,true)) ++i;
            else if (a == L"--z" && i+1 < argc && positiveInt(argv[i+1],onlyZ,true)) ++i;
            else return fail("unknown or invalid option: "+fs::path(a).u8string());
        }
        std::string err;
        if(!manual.valid(err))return fail(err);
        if(uniform&&(manual.fillTime>0||manual.estimateFill))return fail("--uniform and positive/automatic --scan-fill conflict");
        const auto start = Clock::now();
        if (!runPathExists(path) || path.extension() == ".part") return fail("recording path does not exist or is a partial file");
        Recording r;
        if (tiffCount) {
            std::vector<fs::path> files;
            if (!tiffSequence(fs::absolute(path),tiffCount,files)) return fail("numbered TIFF sequence is missing or invalid");
            const auto own = tiffOwner(files);  // a Snap's roles; part of a series: its AD zero
            if (!own.mixed.empty()) return fail(own.mixed);
            r.assumeRig = own.rig;
            if (!r.openTiff(files, own.roles, own.session, err)) return fail(err);
        } else {
            std::vector<Entry> entries;
            int pick = 0;
            if (!openRecording(path,entries,pick,err)) return fail(err);
            if (entries[pick].mosaic) return fail("scan calibration of stitched mosaics is not supported");
            if (!openEntry(r,entries[pick],err,1)) return fail(err);
        }
        if (r.W <= 0 || r.H <= 0 || r.T <= 0 || r.C <= 0) return fail("empty recording");
        if (onlyZ >= r.Z) return fail("Z slice is outside recording");
        const int n = frames > 0 ? std::min(frames,r.T) : r.T;
        Json metadata = Json::object();
        double nsPerUnit = 0;
        Json proposal;
        const int proposalFrames=r.Z>1&&onlyZ<0?int(std::min<int64_t>(frames>0?frames:INT32_MAX,int64_t(r.T)*r.Z)):n;
        const auto resolved=resolveScanOverride(r,manual,proposalFrames,firstOrdinal,proposal);
        const auto g = scanGeometry(r,uniform,firstOrdinal,metadata,nsPerUnit,resolved);
        if(!proposal.is_null())metadata["geometry_proposal"]=proposal;
        if(!checkRunFile(out/"scan.json",err))return fail(err);
        fs::create_directories(out);
        Json root = {{"version",1},{"algorithm",scan::correctionAlgorithm(kernel)},{"units","central_pixel_dwell"},{"geometry_source",g.source},{"bidirectional",g.bidirectional},
                     {"width",g.width},{"height",g.height},{"lines_per_frame",g.linesPerFrame},{"dwell",g.dwell},
                     {"central_dwell_samples",g.centerSamples>0?Json(g.centerSamples):Json(nullptr)},
                     {"ns_per_unit",nsPerUnit>0?Json(nsPerUnit):Json(nullptr)},
                     {"metadata",metadata},{"frames_requested",n},{"frames_available",r.T},
                     {"regularization",0.04},{"gain_cap",3.0},
                     {"uncertainty","approximate 95% block intervals (temporal for noise, spatial row bands for phase); not calibrated absolute confidence"},
                     {"noise_method","non-overlapping same-direction frame differences, every fourth row pair, lags 1..5 fit with amplitude and baseline"},
                     {"phase_method","paired directional means, Hann windows, circular cross-spectrum fit"},
                     {"preprocessing_order",{"unclipped float, subtract AD zero","separate plane and lane",
                         "exclude acquisition gaps","directional time-coordinate phase and regularized inverse",
                         "interpolate output gaps (masked in diagnostic means)"}},
                     {"limits",{{"tau_search",{0,4}},{"effective_delay_search",{-6,6}}}},
                     {"lanes",Json::array()},{"files",Json::array()},{"reader_note",r.note}};
        if(g.source.find("user-assumed")==0)root["first_direction"]=g.firstDirection;
        for (const auto& f : r.dataFiles()) root["files"].push_back(f.u8string());
        const size_t px = size_t(r.W)*r.H;
        for (int z = onlyZ<0?0:onlyZ; z < (onlyZ<0?r.Z:onlyZ+1); ++z) for (int s = 0; s < r.planes; ++s) for (int lane = 0; lane < r.adCh; ++lane) {
            const auto laneStart = Clock::now();
            const int sig = s*r.adCh+lane;
            if (sig >= r.C) continue;
            PlaneReader rd;
            rd.buf.resize(px);
            const auto reader = [&](int t,std::vector<float>& buffer) {
                if (r.missing(t,z,s)) return false;
                buffer.resize(px);
                return r.readScanPlane(t,z,sig,buffer.data(),rd.buf,rd.own[0]);
            };
            const auto d = scan::estimate(g,n,reader,[&](int t){return int64_t(t)+std::max(0,firstOrdinal);},manual.bidirectional||phaseOnly,true,0,false,kernel);
            const auto& e = d.estimate;
            const std::string stem = "z"+std::to_string(z)+"_plane"+std::to_string(s)+"_lane"+std::to_string(lane);
            if (!saveMeans(out,stem,g,d)) return fail("cannot write directional mean NPY files");
            const int ch = lane<int(r.chNo.size())?r.chNo[lane]:lane+1;
            int physicalPlane = s;
            bool delayed = channelDelayed(r,lane);
            if (r.lanesAsPlanes) {
                const auto& slice = r.session.at("data").at("tiff").at("time_multiplex").at("slices").at(s);
                physicalPlane = slice.value("path",s);
                delayed = slice.value("delayed",false);
            }
            Json item = {{"z",z},{"plane",s},{"physical_plane",physicalPlane},{"lane",lane},{"channel",ch},
                         {"pmt",r.chPmt.count(ch)?Json(r.chPmt.at(ch)):Json(nullptr)},{"delayed",delayed},
                         {"name",r.planeName(s)},{"mean_file_prefix",stem},{"frames_read",d.frames},{"noise_pairs",d.pairs},
                         {"estimate",scanEstimateJson(e,nsPerUnit)},{"residual_before",d.residualBefore},{"residual_after",d.residualAfter},
                         {"sharpness_before",d.sharpnessBefore},{"sharpness_after",d.sharpnessAfter},{"zones",Json::array()}};
            if(r.Z==1||onlyZ>=0){
                const auto suggestion=proposeScan(r,g,n,z,sig,firstOrdinal,&d);
                item["geometry_proposal"]=scanProposalJson(suggestion);
                std::printf("  geometry proposal: %s; fill %s\n",suggestion.reason.c_str(),
                    suggestion.fill.valid?std::to_string(suggestion.fill.value).c_str():"unresolved");
            }
            for (const auto& zone : d.zones)
                item["zones"].push_back({{"x_begin",zone.begin},{"x_end",zone.end},{"dwell",zone.dwell},
                    {"residual_before",zone.residualBefore},{"residual_after",zone.residualAfter},
                    {"noise_acf_before",zone.acfBefore},{"noise_acf_after",zone.acfAfter},{"pair_counts",zone.counts}});
            if(suiteFrames){
                const auto b=scan::suite2pBaseline(g,d,n,suiteFrames,reader);
                item["suite2p_bidi"]={{"valid",b.valid},{"sampled_frames",b.frames},{"reason",b.reason},
                    {"method","suite2p v1.1.0; fixed spread sampling, integer shift of odd rows"}};
                if(b.valid)item["suite2p_bidi"].update({{"bidiphase",b.shift},{"mean_image_bidiphase",b.meanShift},
                    {"residual_after",b.residual},{"sharpness_after",b.sharpness},
                    {"mean_image_residual_after",b.meanResidual},{"mean_image_sharpness_after",b.meanSharpness}});
            }
            item["elapsed_seconds"] = elapsed(laneStart);
            root["lanes"].push_back(std::move(item));
            std::printf("%s: %d frames, %s (%s), residual %.4g -> %.4g, %.3f s\n",stem.c_str(),d.frames,
                        e.method.c_str(),e.fallback.c_str(),d.residualBefore,d.residualAfter,elapsed(laneStart));
        }
        if(r.Z>1&&onlyZ<0){
            root["geometry_proposals"]=Json::array();
            const int count=int(std::min<int64_t>(frames>0?frames:INT32_MAX,int64_t(r.T)*r.Z));
            for(int sig=0;sig<r.C;++sig){
                const auto p=proposeScan(r,g,count,-1,sig,firstOrdinal);
                root["geometry_proposals"].push_back({{"plane",sig/r.adCh},{"lane",sig%r.adCh},{"proposal",scanProposalJson(p)}});
                std::printf("stack geometry P%d C%d: %s; fill %s\n",sig/r.adCh,sig%r.adCh,p.reason.c_str(),p.fill.valid?std::to_string(p.fill.value).c_str():"unresolved");
            }
        }
        // No pooling: report only differences between independently identifiable lane estimates.
        root["lane_tau_comparisons"] = Json::array();
        for (size_t i = 0; i < root["lanes"].size(); ++i) for (size_t k = i+1; k < root["lanes"].size(); ++k) {
            const auto& a = root["lanes"][i]; const auto& b = root["lanes"][k];
            if (a["z"] != b["z"] || a["physical_plane"] != b["physical_plane"]) continue;
            Json comparison = {{"a",a["mean_file_prefix"]},{"b",b["mean_file_prefix"]}};
            for (const char* key : {"noise_tau","joint_tau"}) {
                const auto& ea = a["estimate"][key]; const auto& eb = b["estimate"][key];
                Json delta = nullptr, agree = nullptr;
                if (ea["valid"].get<bool>() && eb["valid"].get<bool>()) {
                    delta = ea["value"].get<double>()-eb["value"].get<double>();
                    agree = ea["interval95"][0].get<double>() <= eb["interval95"][1].get<double>() &&
                            eb["interval95"][0].get<double>() <= ea["interval95"][1].get<double>();
                }
                comparison[key] = {{"difference",delta},{"intervals_overlap",agree}};
            }
            root["lane_tau_comparisons"].push_back(std::move(comparison));
        }
        root["elapsed_seconds"] = elapsed(start);
        std::ofstream json(out/"scan.json");
        json << root.dump(2) << "\n";
        json.close();
        if (!json) return fail("cannot write scan.json");
        return 0;
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}

} // namespace neo2p::core::vproc
