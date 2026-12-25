// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "recording_process.h"
#include "run_path.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <climits>
#include <condition_variable>
#include <cstddef>
#include <stdexcept>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <type_traits>

#include "export_file.h"
#include "frame_batch.h"
#include "plain_tiff.h"
#include "preprocess.h"
#include "session.h"
#include "text.h"
#include <chrono>

namespace neo2p::core::vproc {

namespace fs = std::filesystem;
using namespace detail;

namespace {
using nlohmann::json;

std::vector<neo2p::Member> scanMember(const Recording& r) {
    neo2p::Member m;
    // Chain is synchronous and does not own or mutate the recording.
    m.r = std::shared_ptr<Recording>(const_cast<Recording*>(&r), [](Recording*) {});
    return {std::move(m)};
}

json scanFiles(const Recording& r) {
    json a = json::array();
    for (const auto& p : r.dataFiles()) a.push_back(fs::absolute(p).lexically_normal().u8string());
    return a;
}
json scanFileIdentity(const Recording& r) {
    json a = json::array();
    for (const auto& p : r.dataFiles()) {
        std::error_code e1, e2;
        const auto n = fs::file_size(p, e1);
        const auto t = fs::last_write_time(p, e2);
        a.push_back({{"bytes", e1 ? json(nullptr) : json(n)}, {"modified", e2 ? json(nullptr) : json(t.time_since_epoch().count())}});
    }
    return a;
}
json scanGeomJson(const scan::ScanGeometry& g, int first) {
    json j = {{"width",g.width},{"height",g.height},{"lines_per_frame",g.linesPerFrame},{"bidirectional",g.bidirectional},
              {"dwell",g.dwell},{"first_ordinal",first},{"source",g.source}};
    if (g.source.find("user-assumed") == 0) j["first_direction"] = g.firstDirection;
    return j;
}
scan::GeometryOverride scanManual(const json& meta) {
    scan::GeometryOverride m;
    if (meta.contains("manual_scan_geometry")) {
        const auto& j = meta.at("manual_scan_geometry");
        m.bidirectional = j.value("bidirectional", true);
        m.forwardParity = j.at("forward_parity").get<int>();
        m.fillTime = j.at("fill_time").get<double>();
    }
    return m;
}
int scanOrdinal(const json& meta) {
    const auto v = meta.value("first_scan_ordinal", json(nullptr));
    return v.is_null() ? -1 : v.get<int>();
}
scan::ScanEstimate scanDecode(const json& j) {
    scan::ScanEstimate e;
    e.apply = j.at("applied").get<bool>(); e.phaseOnly = j.at("phase_only").get<bool>();
    e.tau = j.at("applied_tau").get<double>();
    if (e.apply) e.delay = j.at(e.phaseOnly ? "applied_effective_phase" : "applied_delta").get<double>();
    if (!std::isfinite(e.delay) || !std::isfinite(e.tau) || std::abs(e.delay) > 10 || e.tau < 0 || e.tau > 4 ||
        (e.phaseOnly && e.tau != 0) || (!e.apply && e.tau != 0)) throw std::runtime_error("Invalid scan calibration coefficients");
    if(e.tau>0&&!scanTauEvidenceAgrees(j))throw std::runtime_error("Saved tau lacks agreeing independent estimates; estimate again");
    return e;
}

json scanIdentity(const json& entry, const Recording& r) {
    json ident = {{"files",entry.at("files")},{"file_identity",entry.at("file_identity")},{"frames",entry.at("frames")},
                  {"geometry",entry.at("geometry")},{"lanes",json::array()}};
    if (r.Z > 1) ident["z_steps"] = r.Z;
    for (const auto& a : entry.at("lanes")) {
        const auto e = scanDecode(a.at("estimate"));
        ident["lanes"].push_back({{"plane",a.at("plane")},{"lane",a.at("lane")},{"apply",e.apply},
                                  {"delay",e.delay},{"tau",e.tau},{"phase_only",e.phaseOnly}});
    }
    return ident;
}
std::string scanId(const json& entry, const Recording& r,scan::PhaseKernel kernel) {
    return neo2p::preprocess::fingerprint({{"algorithm",scan::correctionAlgorithm(kernel)},{"regularization",.04},{"gain_cap",3.},
                                          {"members",json::array({scanIdentity(entry,r)})}});
}
} // namespace

bool ViewScan::hasMetadata(const Recording& r) {
    return hasScanMetadata(r);
}

bool ViewScan::finish(const Recording& r, const json& root, std::string& err) {
    if (root.at("members").size() != 1) return err = "Scan calibration must describe one recording", false;
    const auto& a = root.at("members").at(0);
    if (a.at("files") != scanFiles(r) || a.at("file_identity") != scanFileIdentity(r) || a.at("frames") != r.T ||
        a.value("z_steps",1) != r.Z) return err = "Scan calibration recording identity differs; estimate again", false;
    manual_ = scanManual(a.at("metadata"));
    const int first = scanOrdinal(a.at("metadata")); firstOrdinal_ = std::max(0,first);
    json meta; double ns = 0;
    geometry_ = scanGeometry(r,false,first,meta,ns,manual_);
    if (a.at("geometry") != scanGeomJson(geometry_,firstOrdinal_)) return err = "Scan calibration geometry differs; estimate again", false;
    kernel_=scanKernelFromJson(root);
    id_ = scanId(a,r,kernel_);
    if (root.at("scan_fingerprint") != id_) return err = "Scan calibration fingerprint differs; estimate again", false;
    corrections_.resize(size_t(r.C));
    std::vector<bool> seen(size_t(r.C),false);
    for (const auto& lane : a.at("lanes")) {
        const int s = lane.at("plane"), c = lane.at("lane"), sig = s*r.adCh+c;
        if (s<0 || s>=r.planes || c<0 || c>=r.adCh || sig>=r.C || seen[size_t(sig)]) return err = "Invalid or duplicate scan lane", false;
        seen[size_t(sig)] = true;
        const auto e = scanDecode(lane.at("estimate"));
        if ((e.apply && !geometry_.bidirectional) || ((manual_.bidirectional || r.nd2) && e.tau > 0))
            return err = "Unsupported scan calibration", false;
        if (e.apply) { corrections_[size_t(sig)] = std::make_unique<scan::ScanCorrection>(geometry_,e,.04,3.,kernel_==scan::PhaseKernel::Short); corrections_[size_t(sig)]->prepareRows(); applied_ = true; }
    }
    for (bool s : seen) if (!s) return err = "Missing scan calibration lane", false;
    manifest_ = root;
    return true;
}

std::shared_ptr<ViewScan> ViewScan::estimate(const Recording& r, const scan::GeometryOverride& manual,
                                            int frames, const std::atomic<bool>& cancel, std::string& err,scan::PhaseKernel kernel,int begin,int previewZ) {
    try {
        if (!manual.valid(err)) return {};
        auto v = std::make_shared<ViewScan>();
        json root;
        if (r.Z == 1) {
            const auto members = scanMember(r);
            neo2p::preprocess::Chain chain(members,1);
            neo2p::preprocess::Options o; o.scan = neo2p::preprocess::ScanMode::Auto; o.scanFrames = frames; o.manualScan = manual;
            o.scanKernel=kernel;
            o.suggestScanGeometry=true;
            o.previewBegin=begin;
            std::string report;
            // Calibration is already retained in memory; no temporary manifest
            // is needed for estimation, loading, cancellation or preview.
            if (!chain.calibrate(o,{},report,err,cancel)) return {};
            root = chain.calibration();
        } else {
            // A stack is not a --run time series. Fit static phase from its
            // saved steps, without treating changes in depth as PMT noise pairs.
            json meta; double ns = 0;
            const auto g = scanGeometry(r,false,-1,meta,ns,manual);
            json a = {{"files",scanFiles(r)},{"file_identity",scanFileIdentity(r)},{"frames",r.T},{"z_steps",r.Z},
                      {"geometry",scanGeomJson(g,0)},{"metadata",meta},{"lanes",json::array()}};
            const int64_t total = previewZ<0?int64_t(r.T)*r.Z:r.T-begin;
            const int n = int(std::min<int64_t>(frames,total));
            for (int s=0;s<r.planes;++s) for (int c=0;c<r.adCh && s*r.adCh+c<r.C;++c) {
                if (cancel) return err="Canceled",nullptr;
                scan::ScanEstimate e; json metrics;
                if (g.bidirectional) {
                    PlaneReader rd;
                    auto d = scan::estimate(g,n,[&](int k,std::vector<float>& buf) {
                        const int64_t at = int64_t(k)*total/n; const int t = previewZ<0?int(at/r.Z):begin+k, z = previewZ<0?int(at%r.Z):previewZ;
                        if (cancel || r.missing(t,z,s)) return false;
                        buf.resize(size_t(r.W)*r.H);
                        return r.readScanPlane(t,z,s*r.adCh+c,buf.data(),rd.buf,rd.own[0]);
                    },{},true,false,0,false,kernel);
                    e = d.estimate;
                    e.noiseTau={}; e.noiseTau.reason="Z steps are not repeated temporal samples";
                    metrics = {{"frames",d.frames},{"pairs",nullptr},{"residual_before",d.residualBefore},{"residual_after",d.residualAfter}};
                    metrics["geometry_proposal"]=scanProposalJson(proposeScan(r,g,n,previewZ,s*r.adCh+c,-1,&d,&cancel,begin));
                } else e.fallback=g.source;
                if(!g.bidirectional)metrics["geometry_proposal"]=scanProposalJson(proposeScan(r,g,n,previewZ,s*r.adCh+c,-1,nullptr,&cancel,begin));
                a["lanes"].push_back({{"plane",s},{"lane",c},{"estimate",scanEstimateJson(e,ns)},{"diagnostic",metrics}});
            }
            root = {{"format","neo2p scan calibration 2"},{"algorithm",scan::correctionAlgorithm(kernel)},{"members",json::array({a})},{"scan_fingerprint",scanId(a,r,kernel)}};
        }
        if (cancel) return err="Canceled",nullptr;
        return v->finish(r,root,err) ? v : nullptr;
    } catch (const std::exception& e) { err = e.what(); return {}; }
}

std::shared_ptr<ViewScan> ViewScan::load(const Recording& r, const fs::path& file, std::string& err) {
    try {
        std::ifstream f(neo2p::ioPath(file)); if (!f) return err="Cannot read scan calibration",nullptr;
        json root; f >> root;
        if (r.Z==1) {
            const bool v2 = root.value("format",std::string())=="neo2p scan calibration 2";
            const auto& meta = v2 ? root.at("members").at(0).at("metadata") : root.at("metadata");
            const auto members=scanMember(r);
            neo2p::preprocess::Chain chain(members,1);
            neo2p::preprocess::Options o; o.scan=neo2p::preprocess::ScanMode::File; o.scanFile=file;
            o.scanKernel=scanKernelFromJson(root);
            o.manualScan=scanManual(meta); o.firstOrdinal=scanOrdinal(meta);
            std::atomic<bool> cancel{false}; std::string report;
            if (!chain.calibrate(o,{},report,err,cancel,0,{},&root)) return {};
            if (v2 && root.contains("scan_fingerprint") && root.at("scan_fingerprint") != chain.id())
                return err="Scan calibration fingerprint differs; estimate again",nullptr;
            root=chain.calibration();
        } else if (root.value("format",std::string())!="neo2p scan calibration 2")
            return err="This calibration does not describe the entire Z stack",nullptr;
        auto v=std::make_shared<ViewScan>();
        return v->finish(r,root,err) ? v : nullptr;
    } catch (const std::exception& e) { err=e.what(); return {}; }
}

bool ViewScan::save(const fs::path& file, std::string& err) const {
    try {
        const auto dest=neo2p::ioPath(file,64);
        if(!neo2p::checkRunFile(dest,err)||(!dest.parent_path().empty()&&!neo2p::checkCacheDirectory(dest.parent_path(),err,false)))return false;
        if(!dest.parent_path().empty())fs::create_directories(neo2p::ioPath(dest.parent_path(),64));
        ExportFile temp;if(!temp.create(dest,err))return false;
        std::ofstream f(temp.path); f<<manifest_.dump(2)<<'\n'; f.close();
        if (!f) return err="Cannot write scan calibration",false;
        return temp.publish(dest,err);
    } catch (const std::exception& e) { err=e.what(); return false; }
}

bool ViewScan::read(const Recording& r,int t,int z,int s,int c,std::vector<float>& v,const MotionTable* m,const AlignTable* al,
                    const uint16_t* pixelMin,std::vector<uint64_t>* invalid,motion::ThreadPool* pool,const Frame* sourceForTest) const {
    if(invalid)invalid->clear();
    if(c<0||c>=std::min(r.adCh,kMaxChannels))return false;
    if(sourceForTest&&(sourceForTest->width!=r.W||sourceForTest->height!=r.H||c>=sourceForTest->channels))return false;
    const int sig=s*r.adCh+c; const size_t px=size_t(r.W)*r.H;
    if ((m && m->scanFingerprint!=id_) || (al && al->scanFingerprint!=id_)) return false;
    if (sig<0 || sig>=int(corrections_.size()) || !r.laneAcquired(t,z,s,c)) return false;
    PlaneReader rd; v.resize(px);
    const auto& sc=corrections_[size_t(sig)];
    const auto* fused=sc&&sc->shortPhase()&&!pixelMin?sc.get():nullptr;
    if (!r.readScanPlane(t,z,sig,v.data(),rd.buf,rd.own[0],nullptr,fused,int64_t(t)+firstOrdinal_)) return false;
    if (pixelMin) for (size_t i=0;i<px;++i) v[i]+=float(r.cfg.adZero)-float(pixelMin[i]);
    std::vector<float> tmp(px);
    std::vector<uint8_t> support;
    // The raw reader rejects absent/failed lane pages. A successfully read raw lane
    // has no per-pixel invalidity (gapMask is separate); no other channels need reading.
    std::vector<uint8_t> source;
    neo2p::preprocess::sourceObservationSupport(sourceForTest,c,bool(sc),source);
    if(invalid){support=source;if(support.empty())support.assign(px,1);}
    if (sc&&!fused) { sc->frame(int64_t(t)+firstOrdinal_,v.data(),tmp.data()); v.swap(tmp); }
    if (m && m->applyFloat(s,c,t,z,r.W,r.H,v.data(),tmp.data(),invalid?support.data():nullptr,source.empty()?nullptr:source.data(),pool))v.swap(tmp);
    if(invalid){
        const size_t rw=(size_t(r.W)+63)/64;
        invalid->assign(size_t(r.H)*rw,0);
        for(size_t i=0;i<px;++i)if(!support[i])(*invalid)[i/r.W*rw+(i%r.W)/64]|=uint64_t(1)<<(i%r.W%64);
    }
    if (al && al->scanFingerprint==id_) if (const auto* p=al->plane(s)) {
        if (p->map.W!=r.W || p->map.H!=r.H) return false;
        if(invalid){
            std::vector<uint64_t> aligned(invalid->size());
            dayalign::applyMap(p->map,v.data(),0.f,tmp.data(),invalid->data(),aligned.data());invalid->swap(aligned);
        }else dayalign::applyMap(p->map,v.data(),0.f,tmp.data());
        v.swap(tmp);
    }
    if(invalid&&std::none_of(invalid->begin(),invalid->end(),[](uint64_t v){return v!=0;}))invalid->clear();
    return true;
}

bool ViewScan::frame(const Recording& r,int t,int z,int s,Frame& f,const MotionTable* m,const AlignTable* al,
                     const std::vector<std::vector<uint16_t>>* pm,bool keepZero,motion::ThreadPool* pool) const {
    f=Frame{}; f.width=r.W; f.height=r.H; f.channels=std::min(r.adCh,kMaxChannels);
    if (!m && !al) f.gaps=r.gapMask;
    const size_t px=size_t(r.W)*r.H; f.pixels.assign(px*f.channels,0);
    bool any=false; std::vector<float> v;std::vector<uint64_t> bits;
    f.initInvalid(true);
    for (int c=0;c<f.channels;++c) {
        const size_t sig=size_t(s)*r.adCh+c;
        const uint16_t* mn=pm && sig<pm->size() && (*pm)[sig].size()==px ? (*pm)[sig].data() : nullptr;
        if (!read(r,t,z,s,c,v,m,al,mn,&bits,pool)) continue;
        if(bits.empty())std::fill_n(f.invalidPlane(c),size_t(r.H)*f.invalidRowWords(),uint64_t(0));
        else std::copy(bits.begin(),bits.end(),f.invalidPlane(c));
        any=true;
        const float offset=keepZero ? float(r.cfg.adZero) : 0.f;
        for (size_t i=0;i<px;++i) f.channel(c)[i]=int16_t(std::lround(std::clamp(v[i]+offset,-32768.f,32767.f)));
    }
    f.compactInvalid();return any;
}

bool ViewScan::projectionFrame(const Recording& r,int s,const std::vector<float>& v,int mode,Frame& f,const AlignTable* al) const {
    const size_t px=size_t(r.W)*r.H;
    if (v.size()!=px*size_t(r.C) || (al && al->scanFingerprint!=id_)) return false;
    const auto* pa=al?al->plane(s):nullptr;
    if (pa && (pa->map.W!=r.W || pa->map.H!=r.H)) return false;
    f=Frame{}; f.width=r.W; f.height=r.H; f.channels=std::min(r.adCh,kMaxChannels);
    if (!al) f.gaps=r.gapMask;
    f.pixels.assign(px*f.channels,0);
    std::vector<float> tmp(px);
    for (int c=0;c<f.channels && s*r.adCh+c<r.C;++c) {
        const float* src=v.data()+size_t(s*r.adCh+c)*px;
        if (pa) { dayalign::applyMap(pa->map,src,mode==3?0.f:float(r.cfg.adZero),tmp.data()); src=tmp.data(); }
        for (size_t i=0;i<px;++i) f.channel(c)[i]=int16_t(std::lround(std::clamp(src[i],-32768.f,32767.f)));
    }
    return true;
}

bool ViewScan::measure(const Recording& r,int s,const MotionOptions& o,const std::vector<std::vector<int>>& lanes,
                       motion::ThreadPool& pool,std::vector<PlaneMotion>& out,const std::atomic<bool>& cancel,std::string& err,
                       std::atomic<int>* done) const {
    try {
        const auto members=scanMember(r);
        neo2p::preprocess::Chain chain(members,1);
        neo2p::preprocess::Options opt; opt.scan=neo2p::preprocess::ScanMode::File;
        opt.scanKernel=kernel_;
        opt.manualScan=manual_; opt.firstOrdinal=scanOrdinal(manifest_.at("members").at(0).at("metadata"));
        std::string report;
        return chain.calibrate(opt,{},report,err,cancel,0,{},&manifest_) && chain.measure(s,o,lanes,pool,out,cancel,err,done);
    } catch (const std::exception& e) { err=e.what(); return false; }
}

bool applyViewAlign(const AlignTable& al,int s,const Frame& f,Frame& out,motion::ThreadPool& pool,int16_t zero) {
    if (al.scanFingerprint.empty()) return al.apply(s,f,out,pool);
    const auto* p=al.plane(s);
    if (!p || p->map.W!=f.width || p->map.H!=f.height) return false;
    out=f; out.gaps.clear();
    pool.run(f.channels,[&](int c){ dayalign::applyMap(p->map,f.channel(c),zero,out.channel(c)); });
    return true;
}

bool viewAlignmentReferenceMatches(const AlignTable& table,std::string& err) {
    if (table.reference.empty() || (table.scanFingerprint.empty() && table.referenceFingerprint.empty())) return true;
    const auto ref=fs::u8path(table.reference);
    const auto check=[&](const fs::path& file,bool ops) {
        std::ifstream f(file); if (!f) return true; // frozen transform
        json j; f>>j;
        const auto fp=ops?j.value("preprocessing",json::object()).value("scan_fingerprint",std::string()):
            j.value("scan_fingerprint",std::string());
        if (fp==table.referenceFingerprint) return true;
        err="Alignment reference scan fingerprint differs; measure alignment again";
        return false;
    };
    try {
        // A CLI reference is an output directory. Its ops files describe the
        // signal grid and scan calibration actually used in that run.
        bool foundOps=false;
        std::error_code ec;
        if (fs::is_directory(ref,ec)) for (const auto& p:fs::directory_iterator(ref,ec)) {
            if (!p.is_directory(ec) || p.path().filename().u8string().find("plane")!=0) continue;
            const auto file=p.path()/"ops.json";
            if (fs::exists(file,ec)) { foundOps=true; if (!check(file,true)) return false; }
        }
        if (foundOps) return true;
        // A viewer reference is a recording: identify its entry without
        // mapping the full movie, then look for the matching cache directory.
        std::vector<Entry> entries; int pick=0; std::string note;
        if (!fs::exists(ref,ec) || !openRecording(ref,entries,pick,note) || entries[size_t(pick)].mosaic) return true;
        const auto& e=entries[size_t(pick)]; auto d=e.folder/"_cached";
        // (its own folder when its pages are taken otherwise than before, which only the opened file tells)
        for (const auto& p:fs::directory_iterator(d,ec)) {
            if (p.path().filename().u8string().rfind("slices_",0)!=0) continue;
            Recording r; std::string why;
            if (openEntry(r,e,why)) return check(cacheDir(r)/fs::u8path(e.name+"_scan_calibration.json"),false);
            break;
        }
        std::ifstream p(d/fs::u8path(e.name+"_planes_by_frame.json"));
        if (p) { json j; p>>j; const int n=j.value("planes",1); if (n>1 && n<=8) d/=fs::u8path("planes_by_frame_"+std::to_string(n)); }
        return check(d/fs::u8path(e.name+"_scan_calibration.json"),false);
    } catch (const std::exception&) {
        err="Cannot verify reference scan fingerprint; measure alignment again";
        return false;
    }
}

std::string ViewProc::key() const {
    std::string k = motion ? fmt("m%p", static_cast<const void*>(motion.get())) : std::string("-");
    if (scan) k += " scan " + scan->id();
    if (motion) k += interpolationName(motion->opt.interpolation);
    if (median) k += fmt(" med %d %d %d", size[0], size[1], size[2]);
    if (gauss) k += fmt(" gau %.3g %.3g %.3g", sigma[0], sigma[1], sigma[2]);
    return k;
}

static std::vector<Frame> processedStackImpl(const Recording& rec, const Mosaic* mosaic, int t, int s, const ViewProc& p,
                                  motion::ThreadPool& pool, const std::atomic<bool>& cancel,
                                  const std::function<void(int)>& onFrame, PlaneReader* reader, batch::TestOptions* stats) {
    const Recording& r = mosaic ? *mosaic->tiles[0] : rec;
    std::vector<Frame> st;
    for (int z = 0; z < r.Z && !cancel; ++z) {
        Frame f, g;
        bool got;
        {
            batch::Timer read(stats ? &stats->read : nullptr);
            got = mosaic ? mosaic->frame(t, z, s, nullptr, f) : p.scan ? p.scan->frame(rec,t,z,s,f,p.motion.get(),nullptr,nullptr,true,&pool) : planeFrame(rec, t, z, s, nullptr, f, reader);
        }
        batch::Timer process(stats ? &stats->process : nullptr);
        if (!got && (mosaic || !rec.missing(t, z, s))) break;  // stopped early (a filled block stays as its zeros)
        if (got && p.motion && !mosaic && !p.scan && p.motion->apply(s, t, z, f, g, pool)) f = std::move(g);
        if (!got) f.initInvalid(true);
        st.push_back(std::move(f));
        if (onFrame) onFrame(z);
    }
    if (st.size() > 1) {
        batch::Timer process(stats ? &stats->process : nullptr);
        if (p.median && !cancel) median3d(st, p.size, pool, cancel);
        if (p.gauss && !cancel) gauss3d(st, p.sigma, pool, cancel);
    }
    if (cancel) st.clear();
    return st;
}

std::vector<Frame> processedStack(const Recording& rec, const Mosaic* mosaic, int t, int s, const ViewProc& p,
                                  motion::ThreadPool& pool, const std::atomic<bool>& cancel,
                                  const std::function<void(int)>& onFrame) {
    return processedStackImpl(rec, mosaic, t, s, p, pool, cancel, onFrame, nullptr, nullptr);
}

int maxMedian(int frames, bool overT) {
    if (!overT) return 1;
    const int k = std::min(kMaxMedian, frames);
    return k >= 3 ? (k % 2 ? k : k - 1) : 1;
}

const char* projName(int mode) { return mode == 1 ? "mean" : mode == 3 ? "std" : "max"; }

namespace {
size_t checkedProduct(size_t a, size_t b) {
    if (b && a > std::numeric_limits<size_t>::max() / b) throw std::length_error("projection dimensions");
    return a * b;
}

size_t checkedSum(size_t a, size_t b) {
    if (a > std::numeric_limits<size_t>::max() - b) throw std::length_error("projection size");
    return a + b;
}

size_t roundedBytes(size_t bytes, size_t alignment = alignof(std::max_align_t)) {
    return checkedSum(bytes, alignment - 1) / alignment * alignment;
}

struct SelectedPlane {
    Frame frame;
    bool present = false;
};

struct ProjectionSlot {
    std::vector<SelectedPlane> planes;
    Frame scratch;
    motion::ThreadPool one{1};
    std::unique_ptr<PlaneReader> reader;
};

struct FrameCapacity {
    size_t pixels, invalid, gaps;
    size_t bytes() const {
        return checkedSum(roundedBytes(checkedProduct(pixels, sizeof(int16_t)), PageAllocator<int16_t>::kAlign),
                          checkedSum(roundedBytes(checkedProduct(invalid, sizeof(uint64_t))),
                                     roundedBytes(checkedProduct(gaps, sizeof(uint64_t)))));
    }
    size_t reserve(Frame& f) const {
        f.pixels.reserve(pixels);
        f.invalid.reserve(invalid);
        f.gaps.reserve(gaps);
        return FrameCapacity{f.pixels.capacity(), f.invalid.capacity(), f.gaps.capacity()}.bytes();
    }
};

Projections projectAllImpl(const Recording& r, bool overT, int t, int z, const bool want[3], const MotionTable* m,
                                  const std::atomic<bool>* cancel, std::atomic<int>* progress, int maxFrames, ProjectionTestOptions* test, const ViewScan* scan=nullptr) {
    const int total = overT ? r.T : r.Z, n = projFrames(r, overT, maxFrames);
    const auto src = [&](int k) { return n >= total ? k : int(int64_t(k) * total / n); };
    if (r.W <= 0 || r.H <= 0 || r.C <= 0) return {};
    const int channels = std::min(r.adCh, kMaxChannels);
    if (m && (channels <= 0 || r.planes <= 0 || int64_t(r.planes - 1) * r.adCh + channels > r.C)) return {};
    const size_t px = checkedProduct(r.W, r.H), S = size_t(r.C);
    const size_t values = checkedProduct(px, S);
    const double zero = r.cfg.adZero;
    const bool wSum = want[0] || want[1], wSq = want[1], wMax = want[2];
    std::vector<double> sum(wSum ? values : 0, 0.0), sq(wSq ? values : 0, 0.0);
    std::vector<float> mx(wMax ? values : 0, -1e30f);
    std::vector<int> used(S, 0);
    // The median's frames: each signal's last K, round (K x px each).
    const int K = wMax ? maxMedian(n, overT) : 1;
    std::vector<float> ring(K > 1 ? checkedProduct(K, values) : 0);
    // Pixels i0 .. i1 of signal sig's frame q, the had-th it takes.
    // A frame's value: a plane's from the file as neo2p takes it (valueOf), a corrected Frame's as it is.
    const auto val = [&](auto x) { if constexpr (std::is_same_v<decltype(x), uint16_t>) return float(valueOf(r, x)); else return float(x); };
    const auto addRange = [&](size_t sig, const auto* q, int had, size_t i0, size_t i1) {
        double* a = wSum ? sum.data() + sig * px : nullptr;
        double* b = wSq ? sq.data() + sig * px : nullptr;
        float* c = wMax && K == 1 ? mx.data() + sig * px : nullptr;
        float* slot = wMax && K > 1 ? ring.data() + (sig * size_t(K) + size_t(had % K)) * px : nullptr;
        // Pixels from .. to of the frame, their values src[i - base].
        const auto seg = [&](const auto* src, size_t base, size_t from, size_t to) {
            for (size_t i = from; i < to; ++i) {
                const double v = double(val(src[i - base])) - zero;
                if (a) a[i] += v;
                if (b) b[i] += v * v;
                if (c) c[i] = std::max(c[i], val(src[i - base]));
            }
            if (slot)
                for (size_t i = from; i < to; ++i) slot[i] = val(src[i - base]);
        };
        // A DCIMG frame in the file: its camera's 4 marked pixels with the values they stand for (Recording::marks).
        size_t mat = 0;
        uint16_t mv[4];
        bool marked = false;
        if constexpr (std::is_same_v<std::decay_t<decltype(*q)>, uint16_t>) marked = r.marks(q, mat, mv) && mat + 4 > i0 && mat < i1;
        if (!marked) {
            seg(q, 0, i0, i1);
        } else {
            seg(q, 0, i0, std::max(i0, mat));
            seg(mv, mat, std::max(i0, mat), std::min(i1, mat + 4));
            seg(q, 0, std::min(i1, mat + 4), i1);
        }
        if (!wMax || K == 1) return;
        if (had + 1 < K) return;
        const float* f0 = ring.data() + sig * size_t(K) * px;
        float* mxs = mx.data() + sig * px;
        const auto ce = [](float& u, float& v) {  // compare-exchange: u the smaller
            const float lo = std::min(u, v), hi = std::max(u, v);
            u = lo, v = hi;
        };
        if (K == 3)
            for (size_t i = i0; i < i1; ++i) {
                float p0 = f0[i], p1 = f0[px + i], p2 = f0[2 * px + i];
                ce(p0, p1), ce(p1, p2), ce(p0, p1);
                mxs[i] = std::max(mxs[i], p1);
            }
        else
            for (size_t i = i0; i < i1; ++i) {  // the median of 5 (7 exchanges)
                float p0 = f0[i], p1 = f0[px + i], p2 = f0[2 * px + i], p3 = f0[3 * px + i], p4 = f0[4 * px + i];
                ce(p0, p1), ce(p3, p4), ce(p0, p3), ce(p1, p4), ce(p1, p2), ce(p2, p3), ce(p1, p2);
                mxs[i] = std::max(mxs[i], p2);
            }
    };
    const auto add = [&](size_t sig, const auto* q) {
        if (sig < S) addRange(sig, q, used[sig]++, 0, px);
    };
    // No correction (2026-11-07): a band of pixels a thread, each band through every frame in order, so each pixel's
    // sums, maximum and median are made as one by one (the same values). The frames come a run at a time (~32 MB),
    // read ahead by kReaders threads (up to 4 runs, ~128 MB of planes; ~200 MB with the copies' slack and the run in
    // use): with ReadFile where the run is one stretch of one file (faster than the mapping's page faults), else from
    // the mapping; taken in order. False (the sums part made) when it could not go on (memory, threads): the caller
    // starts again one by one.
    const auto parallelPass = [&]() -> bool {
        constexpr int kReaders = 3;
        motion::ThreadPool bandPool(0);
        const int bands = bandPool.size();
        const size_t step = (px + size_t(bands) - 1) / size_t(bands), planeBytes = px * 2;
        const int F = std::clamp(int((size_t(32) << 20) / (planeBytes * S)), 1, 256), runs = (n + F - 1) / F;
        const int kAhead = std::clamp(int((size_t(128) << 20) / (size_t(F) * planeBytes * S)), 1, 4);
        struct Run {
            int k0 = 0, n = 0;
            std::vector<const uint16_t*> at;  // [frame * S + signal]: its plane (null: none, or a filled block)
            std::vector<uint8_t> buf;
        };
        std::vector<std::vector<int>> had(size_t(bands), std::vector<int>(S, 0));
        std::mutex mu;
        std::condition_variable cv;
        std::map<int, std::unique_ptr<Run>> ready;  // by run
        int nextRun = 0, taken = 0, readersLeft = 0;  // taken: runs the bands have had
        bool stop = false, failed = false;
        const auto read = [&] {
            try {
                for (;;) {
                    int j;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&] { return stop || nextRun >= runs || nextRun < taken + kAhead; });
                        if (stop || nextRun >= runs || (cancel && *cancel)) break;
                        j = nextRun++;
                    }
                    auto run = std::make_unique<Run>();
                    run->k0 = j * F, run->n = std::min(F, n - j * F);
                    run->at.assign(size_t(run->n) * S, nullptr);
                    const uint8_t *lo = nullptr, *hi = nullptr;
                    size_t sum = 0;
                    for (int i = 0; i < run->n; ++i) {
                        const int k = src(run->k0 + i), tt = overT ? k : t, zz = overT ? z : k;
                        for (size_t c = 0; c < S; ++c) {
                            if (r.signalFilled(tt, zz, int(c))) continue;
                            const uint16_t* p = r.plane(tt, zz, int(c));  // with the working-set bookkeeping
                            if (!p) continue;
                            run->at[size_t(i) * S + c] = p;
                            const auto* a = reinterpret_cast<const uint8_t*>(p);
                            lo = lo ? std::min(lo, a) : a, hi = std::max(hi, a + planeBytes), sum += planeBytes;
                        }
                    }
                    // One stretch, at most a quarter more than the planes (ND2's frame headers; not the other Z
                    // steps between them): copied, else the mapping read.
                    if (lo && size_t(hi - lo) <= sum + sum / 4 && r.readRun(lo, size_t(hi - lo), run->buf)) {
                        for (const uint16_t*& p : run->at)
                            if (p) p = reinterpret_cast<const uint16_t*>(run->buf.data() + (reinterpret_cast<const uint8_t*>(p) - lo));
                    } else if (lo && size_t(hi - lo) > sum + sum / 4) {
                        // Planes apart (frames spread over the recording, maxFrames; the other Z steps between them):
                        // each read by itself into one buffer, kSparse at once. On a NAS (1 GbE) 500 frames of a 4.5 GB
                        // ND2 took 20.7 s through the mapping, 18.7 s read one after another, 6.0 s with 8 at once (4
                        // here from each of the 3 readers). Not read this way (no ReadFile, memory, a thread): the
                        // mapping, as before.
                        constexpr size_t kSparse = 4;
                        std::vector<size_t> which;
                        for (size_t i = 0; i < run->at.size(); ++i)
                            if (run->at[i]) which.push_back(i);
                        std::vector<uint8_t> buf;
                        bool ok = true;
                        try {
                            buf.resize(which.size() * planeBytes);
                        } catch (const std::bad_alloc&) {
                            ok = false;
                        }
                        std::atomic<size_t> next{0};
                        std::atomic<bool> bad{false};
                        const auto work = [&] {
                            Recording::OwnFile own;  // (reads at once need a handle each)
                            for (size_t j; !bad && (j = next++) < which.size();)
                                if (!r.readAt(run->at[which[j]], planeBytes, buf.data() + j * planeBytes, &own)) bad = true;
                            Recording::release(own);
                        };
                        if (ok) {
                            std::vector<std::thread> th;
                            try {
                                for (size_t k = 1; k < std::min(kSparse, which.size()); ++k) th.emplace_back(work);
                            } catch (...) {  // fewer threads: those there are
                            }
                            work();
                            for (std::thread& t : th) t.join();
                        }
                        if (ok && !bad) {
                            for (size_t j = 0; j < which.size(); ++j) run->at[which[j]] = reinterpret_cast<const uint16_t*>(buf.data() + j * planeBytes);
                            run->buf = std::move(buf);
                        }
                    }
                    std::lock_guard<std::mutex> lk(mu);
                    ready[j] = std::move(run);
                    cv.notify_all();
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(mu);
                failed = true;
            }
            std::lock_guard<std::mutex> lk(mu);
            --readersLeft;
            cv.notify_all();
        };
        struct Readers {  // stopped and joined however the pass ends
            std::vector<std::thread> th;
            std::mutex& mu;
            std::condition_variable& cv;
            bool& stop;
            ~Readers() {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    stop = true;
                }
                cv.notify_all();
                for (std::thread& t : th) t.join();
            }
        } readers{{}, mu, cv, stop};
        readers.th.reserve(kReaders);
        for (int i = 0; i < kReaders; ++i) {
            {
                std::lock_guard<std::mutex> lk(mu);
                ++readersLeft;
            }
            try {
                readers.th.emplace_back(read);
            } catch (...) {
                std::lock_guard<std::mutex> lk(mu);
                --readersLeft;
                throw;
            }
        }
        for (;;) {
            std::unique_ptr<Run> run;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return failed || ready.count(taken) || readersLeft == 0; });
                if (failed) return false;
                const auto it = ready.find(taken);
                if (it == ready.end()) break;  // the readers stopped (cancel) or all runs taken
                run = std::move(it->second);
                ready.erase(it);
                ++taken;
                cv.notify_all();
            }
            bandPool.run(bands, [&](int b) {
                const size_t i0 = std::min(px, size_t(b) * step), i1 = std::min(px, i0 + step);
                for (int i = 0; i < run->n; ++i)
                    for (size_t c = 0; c < S; ++c)
                        if (const uint16_t* p = run->at[size_t(i) * S + c]) addRange(c, p, had[size_t(b)][c]++, i0, i1);
            });
            if (progress) *progress = run->k0 + run->n;
            if (cancel && *cancel) return used = had[0], true;  // stopped part way, as one by one would
        }
        if (taken < runs) return false;  // not all frames (a reader gave up)
        used = had[0];
        return true;
    };
    bool done = false;
    if (!m && !scan) {
        try {
            if (!(test && test->batchLimit == 1)) done = parallelPass();
        } catch (...) {
            done = false;
        }
        if (!done && !(cancel && *cancel)) {  // again from the start, one by one from the mapping
            std::fill(sum.begin(), sum.end(), 0.0), std::fill(sq.begin(), sq.end(), 0.0);
            std::fill(mx.begin(), mx.end(), -1e30f), std::fill(used.begin(), used.end(), 0);
            for (int k = 0; k < n && !(cancel && *cancel); ++k) {
                const int tt = overT ? src(k) : t, zz = overT ? z : src(k);
                for (int c = 0; c < r.C; ++c) {
                    if (r.signalFilled(tt, zz, c)) continue;
                    const uint16_t* p = r.plane(tt, zz, c);
                    if (p) add(size_t(c), p);
                }
                if (progress) *progress = k + 1;
            }
        }
    }
    std::vector<int> validCount(m || scan ? values : 0, 0);
    motion::ThreadPool pool(m ? 0 : 1);
    const auto accumulate = [&](const Frame& use, int s, size_t begin, size_t end) {
        for (int c = 0; c < use.channels; ++c) {
            const size_t sig = size_t(s * r.adCh + c);
            const int16_t* q = use.channel(c);
            for (size_t i = begin; i < end; ++i) {
                if (!use.isValidIdx(i, c)) continue;
                const size_t index = sig * px + i;
                const int had = validCount[index]++;
                const float value = q[i];
                const double v = value - zero;
                if (wSum) sum[index] += v;
                if (wSq) sq[index] += v * v;
                if (!wMax) continue;
                if (K == 1)
                    mx[index] = std::max(mx[index], value);
                else {
                    auto* history = ring.data() + sig * K * px + i;
                    history[(had % K) * px] = value;
                    if (had + 1 < K)
                        mx[index] = std::max(mx[index], value);
                    else {
                        float sorted[kMaxMedian];
                        for (int j = 0; j < K; ++j) sorted[j] = history[j * px];
                        std::sort(sorted, sorted + K);
                        mx[index] = had + 1 == K ? sorted[K / 2] : std::max(mx[index], sorted[K / 2]);
                    }
                }
            }
        }
    };
    const auto accumulateScan=[&](const std::vector<float>& v,const std::vector<uint64_t>& bits,size_t sig,size_t begin,size_t end){
        const size_t rw=(size_t(r.W)+63)/64;
        for(size_t i=begin;i<end;++i){
            if(!bits.empty()&&(bits[i/r.W*rw+(i%r.W)/64]>>(i%r.W%64)&1ULL))continue;
            const size_t index=sig*px+i;const int had=validCount[index]++;
            const float value=v[i]+float(zero);const double zvalue=value-zero;
            if(wSum)sum[index]+=zvalue;
            if(wSq)sq[index]+=zvalue*zvalue;
            if(!wMax)continue;
            if(K==1)mx[index]=std::max(mx[index],value);
            else{auto* history=ring.data()+sig*K*px+i;history[(had%K)*px]=value;
                if(had+1<K)mx[index]=std::max(mx[index],value);
                else{float sorted[kMaxMedian];for(int j=0;j<K;++j)sorted[j]=history[j*px];
                    std::sort(sorted,sorted+K);mx[index]=had+1==K?sorted[K/2]:std::max(mx[index],sorted[K/2]);}}
        }
    };
    const auto admitted = [&](int k) { return !(cancel && *cancel) && !(test && k == test->stopAt); };
    const auto publish = [&](int end) {
        if (progress) *progress = end;
        if (test && test->trackProgress) test->committed.push_back(end);
    };
    int base = 0, admittedEnd = 0;
    if (test) test->threads = pool.size();
    if(scan&&n>2&&admitted(0)&&!(test&&test->batchLimit==1)){
        struct Lane {std::vector<float> values;std::vector<uint64_t> invalid;bool present=false;};
        std::vector<std::vector<Lane>> slots;
        int B=0;
        try{
            // Values, packed validity, reader buffers and float warp scratch, including every lane.
            const size_t bytes=checkedProduct(checkedProduct(px,size_t(r.C)),size_t(16));
            B=int(std::min<size_t>(std::min(n,pool.size()),(size_t(128)<<20)/bytes));
            if(test&&test->batchLimit>0)B=std::min(B,test->batchLimit);
            if(B>=2){slots.resize(B);for(auto& slot:slots)slot.resize(r.C);}
            if(test){test->batchSize=B>=2?B:0;test->slotBytes=bytes;}
        }catch(const std::bad_alloc&){B=0;}catch(const std::length_error&){B=0;}
        while(B>=2&&base<n){
            const int limit=base+std::min(B,n-base);
            while(admittedEnd<limit&&admitted(admittedEnd))++admittedEnd;
            const int cnt=admittedEnd-base;if(!cnt)break;
            try{
                pool.run(cnt,[&](int j){
                    const int k=base+j,tt=overT?src(k):t,zz=overT?z:src(k);
                    if(test&&k==test->failDecodeAt)throw std::bad_alloc();
                    for(int s=0;s<r.planes;++s)for(int c=0;c<r.adCh&&s*r.adCh+c<r.C;++c){
                        auto& lane=slots[j][s*r.adCh+c];
                        lane.present=scan->read(r,tt,zz,s,c,lane.values,m,nullptr,nullptr,&lane.invalid);
                    }
                });
                if(test&&base==test->failReduceSetupAt)throw std::bad_alloc();
            }catch(const std::bad_alloc&){if(test)test->resumedAt=base;break;}
            const int stripes=int(std::min<size_t>(px,pool.size()));
            pool.run(stripes,[&](int stripe){
                const size_t begin=px*stripe/stripes,end=px*(stripe+1)/stripes;
                for(int j=0;j<cnt;++j)for(int c=0;c<r.C;++c){const auto& lane=slots[j][c];
                    if(lane.present)accumulateScan(lane.values,lane.invalid,c,begin,end);}
            });
            base=admittedEnd;publish(base);if(base<limit)break;
        }
    }
    if (m && !scan && n > 2 && admitted(0) && (px >= 4096 || (test && test->batchLimit >= 2)) && !(test && test->batchLimit == 1)) {
        constexpr size_t budget = size_t(128) << 20;
        // Stage one can fail, but never touches the accumulators. ThreadPool::run
        // joins all callbacks before propagating their exception.
        std::vector<std::unique_ptr<ProjectionSlot>> slots;
        int B = 0;
        try {
            const size_t planes = size_t(r.planes);
            const FrameCapacity capacity{checkedProduct(px, channels),
                checkedProduct(checkedProduct(r.H, channels), checkedSum(r.W, 63) / 64), r.gapMask.size()};
            const auto overhead = [&](size_t count) {
                return checkedSum(roundedBytes(sizeof(ProjectionSlot)), roundedBytes(checkedProduct(count, sizeof(SelectedPlane))));
            };
            const bool direct = r.canReadPlanes();
            const size_t header = direct ? r.planeVerificationHeaderBytes() : 0;
            const size_t verify = header ? checkedSum(header, checkedProduct(px, sizeof(uint16_t))) : 0;
            const size_t handles = r.channelFiles() ? std::min(channels, 4) : 1;
            const size_t readerBytes = direct ? checkedSum(roundedBytes(sizeof(PlaneReader)),
                checkedSum(roundedBytes(checkedProduct(px, sizeof(uint16_t))), checkedProduct(handles, roundedBytes(verify)))) : 0;
            const size_t estimate = checkedSum(readerBytes, checkedSum(overhead(planes), checkedProduct(planes + 1, capacity.bytes())));
            B = int(std::min<size_t>(std::min(n, pool.size()), budget / estimate));
            if (test && test->batchLimit > 0) B = std::min(B, test->batchLimit);
            size_t spent = 0;
            for (int j = 0; B >= 2 && j < B; ++j) {
                auto slot = std::make_unique<ProjectionSlot>();
                slot->planes.resize(planes);
                size_t bytes = checkedSum(overhead(slot->planes.capacity()), capacity.reserve(slot->scratch));
                for (auto& p : slot->planes) bytes = checkedSum(bytes, capacity.reserve(p.frame));
                if (direct) {
                    slot->reader = std::make_unique<PlaneReader>();
                    auto& reader = *slot->reader;
                    reader.buf.reserve(px);
                    bytes = checkedSum(bytes, checkedSum(roundedBytes(sizeof(reader)),
                        roundedBytes(checkedProduct(reader.buf.capacity(), sizeof(uint16_t)))));
                    for (size_t i = 0; i < handles; ++i) {
                        reader.own[i].buf.reserve(verify);
                        bytes = checkedSum(bytes, roundedBytes(reader.own[i].buf.capacity()));
                    }
                }
                if (bytes > budget - spent) { B = j; break; }
                spent += bytes;
                B = j + 1 + int(std::min<size_t>(B - j - 1, (budget - spent) / bytes));
                if (test) {
                    test->slotBytes = bytes;
                    test->scratchCapacity = {slot->scratch.pixels.capacity(), slot->scratch.invalid.capacity(),
                                             slot->scratch.gaps.capacity()};
                }
                slots.push_back(std::move(slot));
            }
            if (test) test->batchSize = B >= 2 ? B : 0;
        } catch (const std::bad_alloc&) {
            B = 0;
        } catch (const std::length_error&) {
            B = 0;
        }
        while (B >= 2 && base < n) {
            const int limit = base + std::min(B, n - base);
            while (admittedEnd < limit && admitted(admittedEnd)) ++admittedEnd;
            const int cnt = admittedEnd - base;
            if (!cnt) break;
            const int stripes = int(std::min<size_t>(px, pool.size()));
            const size_t width = px / stripes, extra = px % stripes;
            std::function<void(int)> reduce;
            try {
                pool.run(cnt, [&](int j) {
                    const int k = base + j, tt = overT ? src(k) : t, zz = overT ? z : src(k);
                    if (test && k == test->failDecodeAt) throw std::bad_alloc();
                    auto& slot = *slots[j];
                    for (int s = 0; s < r.planes; ++s) {
                        auto& p = slot.planes[s];
                        p.present = planeFrame(r, tt, zz, s, nullptr, p.frame, slot.reader.get());
                        if (p.present && m->apply(s, tt, zz, p.frame, slot.scratch, slot.one))
                            std::swap(p.frame, slot.scratch);
                    }
                });
                if (test && base == test->failReduceSetupAt) throw std::bad_alloc();
                reduce = [&](int stripe) {
                    const size_t begin = width * stripe + std::min<size_t>(stripe, extra);
                    const size_t end = begin + width + (size_t(stripe) < extra);
                    for (int j = 0; j < cnt; ++j)
                        for (int s = 0; s < r.planes; ++s) {
                            const auto& p = slots[j]->planes[s];
                            if (p.present) accumulate(p.frame, s, begin, end);
                        }
                };
            } catch (const std::bad_alloc&) {
                if (test) test->resumedAt = base;
                break;
            }
            pool.run(stripes, reduce);
            base = admittedEnd;
            publish(base);
            if (base < limit) break;
        }
    }
    for (int k = base; (m || scan) && k < n && (k < admittedEnd || admitted(k)); ++k) {
        const int tt = overT ? src(k) : t, zz = overT ? z : src(k);
        for (int s = 0; s < r.planes; ++s) {
            if (scan) {
                std::vector<float> v;std::vector<uint64_t> bits;
                for (int c=0;c<r.adCh && s*r.adCh+c<r.C;++c) {
                    if (!scan->read(r,tt,zz,s,c,v,m,nullptr,nullptr,&bits)) continue;
                    const size_t sig=size_t(s*r.adCh+c);
                    accumulateScan(v,bits,sig,0,px);
                }
                continue;
            }
            Frame f, g;
            if (planeFrame(r, tt, zz, s, nullptr, f))
                accumulate(m->apply(s, tt, zz, f, g, pool) ? g : f, s, 0, px);
        }
        publish(k + 1);
    }
    for (size_t sig = 0; sig < S && K > 1; ++sig)  // fewer frames than K (blocks missing): their maximum
        if (used[sig] > 0 && used[sig] < K)
            for (int k = 0; k < used[sig]; ++k) {
                const float* f = ring.data() + (sig * size_t(K) + size_t(k)) * px;
                for (size_t i = 0; i < px; ++i) mx[sig * px + i] = std::max(mx[sig * px + i], f[i]);
            }
    Projections out;
    if (want[0]) out.mean.assign(values, 0.f);
    if (want[1]) out.std.assign(values, 0.f);
    if (want[2]) out.max = std::move(mx);
    for (size_t sig = 0; sig < S; ++sig) {
        for (size_t i = sig * px, e = i + px; i < e; ++i) {
            const double u = m || scan ? validCount[i] : used[sig];
            if (!u) {
                if (out.invalid.empty()) out.invalid.assign(values, 0);
                out.invalid[i] = 1;
            }
            if (want[0] && u > 0) out.mean[i] = float(sum[i] / u + zero);
            if (want[1] && u > 1) out.std[i] = float(std::sqrt(std::max(0.0, (sq[i] - sum[i] * sum[i] / u) / (u - 1))));
            if (want[2]) out.max[i] = m || scan ? (u ? out.max[i] : 0.f) : std::max(out.max[i], 0.f);
        }
    }
    return out;
}

} // namespace

Projections projectAll(const Recording& r, bool overT, int t, int z, const bool want[3], const MotionTable* m,
                       const std::atomic<bool>* cancel, std::atomic<int>* progress, int maxFrames, const ViewScan* scan) {
    return projectAllImpl(r, overT, t, z, want, m, cancel, progress, maxFrames, nullptr,scan);
}

Projections projectAllForTest(const Recording& r, bool overT, int t, int z, const bool want[3], const MotionTable* m,
                              const std::atomic<bool>* cancel, std::atomic<int>* progress, int maxFrames, ProjectionTestOptions& options,const ViewScan* scan) {
    return projectAllImpl(r, overT, t, z, want, m, cancel, progress, maxFrames, &options,scan);
}
Projections projectAllForTest(const Recording& r, bool overT, int t, int z, const bool want[3], const MotionTable& m,
                              const std::atomic<bool>* cancel, std::atomic<int>* progress, int maxFrames, ProjectionTestOptions& options) {
    return projectAllForTest(r,overT,t,z,want,&m,cancel,progress,maxFrames,options);
}

std::vector<float> project(const Recording& r, bool overT, int t, int z, int mode, const std::atomic<bool>* cancel,
                           std::atomic<int>* progress) {
    const bool want[3] = {mode == 1, mode == 3, mode == 2};
    return std::move(projectAll(r, overT, t, z, want, nullptr, cancel, progress).of(mode));
}

std::vector<float> projectCorrected(const Recording& r, bool overT, int t, int z, int mode, const MotionTable& m,
                                    const std::atomic<bool>* cancel, std::atomic<int>* progress) {
    const bool want[3] = {mode == 1, mode == 3, mode == 2};
    return std::move(projectAll(r, overT, t, z, want, &m, cancel, progress).of(mode));
}

// One mode of the projections at `at` along the other axis, for exportTiff: alone, or with the other modes of the batch
// made in the same pass and kept for the files after this one (ExportOptions::projShare).
static std::vector<float> projectionFor(const Recording& r, bool overT, int at, const ExportOptions& o, const MotionTable* mc,
                                        const std::atomic<bool>* cancel, std::atomic<int>* progress) {
    const int tt = overT ? 0 : at, zz = overT ? at : 0;
    if (!o.projShare || o.projBatch.size() < 2) {
        const bool want[3] = {o.projMode == 1, o.projMode == 3, o.projMode == 2};
        return projectAll(r, overT, tt, zz, want, mc, cancel, progress,0,o.proc.scan.get()).takeForDisplay(o.projMode);
    }
    const std::string key = fmt("%p|%d|%d|%p", static_cast<const void*>(&r), overT ? 1 : 0, at, static_cast<const void*>(mc));
    {
        std::lock_guard<std::mutex> g(o.projShare->lock);
        const auto it = o.projShare->held.find(key);
        if (it != o.projShare->held.end()) {
            std::vector<float> v = it->second.p.takeForDisplay(o.projMode);
            if (--it->second.left <= 0) o.projShare->held.erase(it);
            return v;
        }
    }
    bool want[3] = {false, false, false};
    for (int mode : o.projBatch) want[mode == 1 ? 0 : mode == 3 ? 1 : 2] = true;
    Projections p = projectAll(r, overT, tt, zz, want, mc, cancel, progress,0,o.proc.scan.get());
    if (cancel && *cancel) return {};
    std::vector<float> v = p.takeForDisplay(o.projMode);
    ProjectionShare::Held h;
    h.p = std::move(p), h.left = int(o.projBatch.size()) - 1;
    if (h.left > 0) {
        std::lock_guard<std::mutex> g(o.projShare->lock);
        o.projShare->held[key] = std::move(h);
    }
    return v;
}

PixelMin recordingPixelMin(const Recording& r, const std::atomic<bool>* cancel, std::atomic<int>* progress) {
    const size_t px = size_t(r.W) * r.H;
    const int S = std::min(r.C, r.planes * r.adCh);
    PixelMin m(size_t(S), std::vector<uint16_t>(px, 65535));
    // 0 is no data in the rig's recordings; another software's (DCIMG, ND2, TIFF) can have it as a value.
    const uint16_t zeroAs = r.rigColours ? uint16_t(65535) : uint16_t(0);
    for (int t = 0; t < r.T && !(cancel && *cancel); ++t)
        for (int z = 0; z < r.Z && !(cancel && *cancel); ++z) {
            for (int c = 0; c < S; ++c) {
                if (r.signalFilled(t, z, c)) continue;
                const uint16_t* p = r.plane(t, z, c);
                if (!p) continue;
                uint16_t* d = m[size_t(c)].data();
                const int shift = r.valueShift;
                const auto seg = [&](const uint16_t* src, size_t base, size_t from, size_t to) {
                    for (size_t i = from; i < to; ++i) {  // branchless: vectorised
                        // at most 32767, as planeFrame takes the frames (a pixel always above it, its minimum unclipped,
                        // would be taken off the clipped frames to below 0 in every frame)
                        const uint16_t v = std::min<uint16_t>(uint16_t(src[i - base] >> shift), 32767);
                        d[i] = std::min(d[i], v ? v : zeroAs);
                    }
                };
                size_t mat = 0;
                uint16_t mv[4];
                if (r.marks(p, mat, mv)) {  // a DCIMG's camera mark: the values it stands for
                    seg(p, 0, 0, mat), seg(mv, mat, mat, mat + 4), seg(p, 0, mat + 4, px);
                } else {
                    seg(p, 0, 0, px);
                }
            }
            if (progress) *progress = t * r.Z + z + 1;
        }
    if (cancel && *cancel) return {};
    for (auto& v : m)
        for (uint16_t& x : v)
            if (x == 65535) x = 0;
    return m;
}

bool subtractPixelMin(const Recording& r, const PixelMin& m, int s, Frame& f, bool keepZero) {
    const size_t px = size_t(f.width) * f.height;
    const int zero = keepZero ? int(std::lround(r.cfg.adZero)) : 0;
    bool any = false;
    for (int c = 0; c < f.channels; ++c) {
        const size_t sig = size_t(s) * r.adCh + c;
        if (sig >= m.size() || m[sig].size() != px) continue;
        int16_t* d = f.channel(c);
        const uint16_t* q = m[sig].data();
        for (size_t i = 0; i < px; ++i) d[i] = int16_t(std::clamp(int(d[i]) - int(q[i]) + zero, -32768, 32767));
        any = true;
    }
    return any;
}

std::vector<std::vector<std::vector<double>>> summaryImages(const Recording& r, const MotionTable* m, bool max,
                                                            const std::atomic<bool>* cancel, std::atomic<int>* progress, const ViewScan* scan) {
    const size_t px = size_t(r.W) * r.H;
    const int P = std::min(r.planes, kMaxPlanes), block = std::max(1, std::min(50, r.T));
    std::vector<std::vector<double>> sum(size_t(P), std::vector<double>(px, 0.0)), part = sum,
        mx(size_t(P), std::vector<double>(px, -1e300));
    std::vector<std::vector<int>> counts(size_t(P), std::vector<int>(px, 0)), blockCounts = counts;
    std::vector<int> n(size_t(P), 0), inPart(size_t(P), 0);
    motion::ThreadPool pool(0);
    const double zero = r.cfg.adZero;
    for (int t = 0; t < r.T && !(cancel && *cancel); ++t) {
        for (int s = 0; s < P; ++s) {
            std::vector<double>& a = sum[size_t(s)];
            std::vector<double>& b = part[size_t(s)];
            if (scan) {
                bool any=false; std::vector<float> v;std::vector<uint64_t> bits;
                std::vector<double> total(px);std::vector<uint8_t> valid(px,1);
                const size_t rw=(size_t(r.W)+63)/64;
                for (int c=0;c<r.adCh && s*r.adCh+c<r.C;++c) {
                    if (!scan->read(r,t,0,s,c,v,m,nullptr,nullptr,&bits)){std::fill(valid.begin(),valid.end(),0);continue;}
                    any=true;
                    for(size_t i=0;i<px;++i){total[i]+=v[i];if(!bits.empty()&&(bits[i/r.W*rw+(i%r.W)/64]>>(i%r.W%64)&1ULL))valid[i]=0;}
                }
                if (!any) continue;
                for(size_t i=0;i<px;++i)if(valid[i]){a[i]+=total[i];b[i]+=total[i];++counts[s][i];++blockCounts[s][i];}
            } else {
            Frame f, g;
            if (!planeFrame(r, t, 0, s, nullptr, f)) continue;
            const Frame& use = m && m->apply(s, t, 0, f, g, pool) ? g : f;
            std::vector<double>& a = sum[size_t(s)];
            std::vector<double>& b = part[size_t(s)];
            for (size_t i = 0; i < px; ++i) {
                double value = 0;
                int c = 0;
                for (; c < use.channels && use.isValidIdx(i, c); ++c) value += use.channel(c)[i] - zero;
                if (c != use.channels) continue;
                a[i] += value;
                b[i] += value;
                ++counts[s][i];
                ++blockCounts[s][i];
            }
            }
            ++n[size_t(s)];
            if (++inPart[size_t(s)] == block) {
                for (size_t i = 0; i < px; ++i) {
                    if (blockCounts[s][i]) mx[s][i] = std::max(mx[s][i], b[i] / blockCounts[s][i]);
                    b[i] = 0;
                    blockCounts[s][i] = 0;
                }
                inPart[size_t(s)] = 0;
            }
        }
        if (progress) *progress = t + 1;
    }
    std::vector<std::vector<std::vector<double>>> out(static_cast<size_t>(P));
    for (int s = 0; s < P; ++s) {
        if (!n[size_t(s)]) continue;
        // No whole block (frames missing from a short recording): the max is the mean of those there are,
        // not -1e300. A part block after whole ones is left out.
        for (size_t i = 0; i < px; ++i) {
            const double missing = std::numeric_limits<double>::quiet_NaN();
            sum[s][i] = counts[s][i] ? sum[s][i] / counts[s][i] : missing;
            if (mx[s][i] == -1e300) mx[s][i] = blockCounts[s][i] ? part[s][i] / blockCounts[s][i] : missing;
        }
        out[size_t(s)].push_back(std::move(sum[size_t(s)]));
        if (max) out[size_t(s)].push_back(std::move(mx[size_t(s)]));
    }
    return out;
}

bool alignToReference(const Recording& rec, const MotionTable* m, const fs::path& refPath, AlignTable& out,
                      std::vector<std::vector<std::vector<double>>>& mine, std::vector<std::vector<std::vector<double>>>& theirs,
                      std::string& note, std::string& err, const std::atomic<bool>* cancel, std::atomic<int>* progress, bool imagesOnly,
                      const ViewScan* scan,const AlignTable* expected) {
    std::vector<Entry> list;
    int pick = 0;
    if (!openRecording(refPath, list, pick, err)) return false;
    const Entry& e = list[size_t(pick)];
    if (e.mosaic) return err = "The reference is a tiling", false;
    Recording ref;
    if (!openEntry(ref, e, err)) return false;
    if (ref.Z > 1 || rec.Z > 1) return err = "Z stacks cannot be aligned (time series and single images only)", false;
    std::shared_ptr<MotionTable> rm;
    std::shared_ptr<ViewScan> rs;
    {
        const fs::path f = motionCacheFile(ref,e.name);
        std::error_code ec;
        std::string e2;
        auto t = std::make_shared<MotionTable>();
        if (fs::exists(f, ec) && t->load(f, e2) && t->T == ref.T && t->Z == ref.Z) rm = t;
    }
    // A reference scan is selected from the cached calibration when correction
    // is on, or when the reference motion was explicitly measured with it.
    if (scan || (rm && !rm->scanFingerprint.empty()) || (expected && !expected->referenceFingerprint.empty())) {
        const auto f=cachedOrBeside(ref,e.name+"_scan_calibration.json");
        std::error_code ec;
        if (!f.empty() && fs::exists(f,ec)) {
            rs=ViewScan::load(ref,f,err);
            if (!rs) return false;
        }
        if(rs){
            auto matching=std::make_shared<MotionTable>();std::string e2;
            const auto file=motionCacheFile(ref,e.name,rs->id());
            if(matching->load(file,e2)&&matching->T==ref.T&&matching->Z==ref.Z&&matching->scanFingerprint==rs->id())
                rm=std::move(matching);
        }
        if (rm && rm->scanFingerprint!=(rs?rs->id():"")) return err="Reference motion scan fingerprint differs; measure reference motion again",false;
    }
    if (expected && expected->referenceFingerprint!=(rs?rs->id():""))
        return err="Alignment reference scan fingerprint differs; measure alignment again",false;
    const bool both = ref.T > 1 && rec.T > 1 && !imagesOnly;  // a single image on either side: the means alone
    theirs = summaryImages(ref, rm.get(), both, cancel, progress,rs.get());
    if (!(cancel && *cancel)) mine = summaryImages(rec, m, both, cancel, progress,scan);
    if (cancel && *cancel) return err = "Canceled", false;
    if (imagesOnly) return true;
    out = AlignTable{};
    if (scan) out.scanFingerprint=scan->id();
    if (rs) out.referenceFingerprint=rs->id();
    out.reference = refPath.u8string();
    out.types = both ? std::vector<std::string>{"mean", "max"} : std::vector<std::string>{"mean"};
    // The planes on threads (each alignment on one), taken in the planes' order afterwards.
    const int P = std::min(rec.planes, kMaxPlanes);
    std::vector<PlaneAlign> done(static_cast<size_t>(P));
    std::vector<std::string> why(static_cast<size_t>(P));
    std::vector<uint8_t> got(static_cast<size_t>(P), 0);
    motion::ThreadPool pool(0);
    pool.run(P, [&](int s) {
        const size_t k = size_t(s);
        if (s >= int(theirs.size())) {
            why[k] = "not in the reference";
            return;
        }
        if (ref.W != rec.W || ref.H != rec.H) {
            why[k] = fmt("%d x %d px, the reference %d x %d", rec.W, rec.H, ref.W, ref.H);
            return;
        }
        done[k].plane = s;
        if (!dayalign::align(theirs[k], mine[k], rec.H, rec.W, {}, done[k].r, why[k])) return;
        done[k].map = dayalign::makeMap(done[k].r);
        got[k] = 1;
    });
    for (int s = 0; s < P; ++s) {
        const std::string name = rec.planeName(s).empty() ? fmt("Path %d", s) : rec.planeName(s);
        if (got[size_t(s)]) out.planes.push_back(std::move(done[size_t(s)]));
        else note += (note.empty() ? "" : "; ") + name + ": " + why[size_t(s)];
    }
    if (out.planes.empty()) return err = note.empty() ? "Nothing aligned" : note, false;
    return true;
}

void roiTraces(const Recording& r, bool alongT, int fixed, const RoiMasks& masks, const MotionTable* m, const AlignTable* al,
               const std::atomic<bool>& cancel, std::atomic<int>* progress, std::map<int, RoiTrace>& out) {
    std::vector<RoiTraceItem> items;
    for (const auto& [roi, idx] : masks) items.push_back({roi.id, roi.plane, {}, idx, {}});
    roiTraces(r, alongT, fixed, items, m, al, cancel, progress, out);
}

void roiTraces(const Recording& r, bool alongT, int fixed, const std::vector<RoiTraceItem>& items, const MotionTable* m, const AlignTable* al,
               const std::atomic<bool>& cancel, std::atomic<int>* progress, std::map<int, RoiTrace>& out) {
    motion::ThreadPool pool(0);
    const int C = std::min(r.adCh, kMaxChannels), N = alongT ? r.T : r.Z;
    struct TraceSlot : batch::Slot {
        std::map<int, Frame> planes;
        Frame scratch;
        struct Sample { std::array<float, kMaxChannels> v{}, np{}; };
        std::vector<Sample> samples;
    };
    std::map<int, std::pair<size_t, size_t>> appendCounts;
    std::set<int> needed;
    for (const auto& it : items) {
        needed.insert(it.plane);
        if (it.plane2 >= 0) needed.insert(it.plane2);
        auto& counts = appendCounts[it.id];
        ++counts.first;
        if (!it.np.empty()) ++counts.second;
    }
    const size_t bytes = batch::correctionBytes(r, m) + batch::product(needed.size() + (m || al ? 1 : 0), batch::frameBytes(r.W, r.H, C, r.gapMask.size()) + 128)
        + batch::product(items.size(), sizeof(TraceSlot::Sample));
    auto* stats = batch::testOptions();
    auto prepare = [&](TraceSlot& slot, int k, motion::ThreadPool& inner) {
        auto& planes = slot.planes;
        auto& scratch = slot.scratch;
        if (planes.empty()) for (int p : needed) planes.try_emplace(p);
        slot.samples.resize(items.size());
        const int ft = alongT ? k : fixed, fz = alongT ? fixed : k;
        for (auto& [p, f] : planes) {
            bool present;
            { batch::Timer read(stats ? &stats->read : nullptr); present = planeFrame(r, ft, fz, p, nullptr, f, slot.reader.get()); }
            if (!present) {
                f.channels = 0;
                continue;
            }
            batch::Timer correction(stats ? &stats->process : nullptr);
            if (m && m->apply(p, ft, fz, f, scratch, inner)) std::swap(f, scratch);
            if (al && al->apply(p, f, scratch, inner)) std::swap(f, scratch);
        }
        batch::Timer aggregate(stats ? &stats->process : nullptr);
        for (size_t j = 0; j < items.size(); ++j) {
            const auto& it = items[j];
            const Frame& a = planes.at(it.plane);
            const Frame& b = it.plane2 < 0 ? a : planes.at(it.plane2);
            for (int c = 0; c < C; ++c) {
                auto mean = [&](const std::vector<uint32_t>& idx) {
                    double sum = 0;
                    size_t count = 0;
                    const bool ratio = &a != &b;
                    if (c < a.channels && c < b.channels)
                        for (uint32_t i : idx) {
                            if (!a.isValidIdx(i, c)) continue;
                            double value = a.channel(c)[i];
                            if (ratio) {
                                if (!b.isValidIdx(i, c)) continue;
                                const double den = b.channel(c)[i] - it.ratioZero;
                                if (den <= 0) continue;
                                value = (value - it.ratioZero) / den;
                            }
                            sum += value;
                            ++count;
                        }
                    const double offset = ratio ? 0 : it.plane2 < 0 ? r.cfg.adZero : it.ratioZero;
                    return count ? float(sum / count - offset) : std::numeric_limits<float>::quiet_NaN();
                };
                slot.samples[j].v[c] = mean(it.idx);
                if (!it.np.empty()) slot.samples[j].np[c] = mean(it.np);
            }
        }
    };
    auto commit = [&](TraceSlot& slot, int k) {
        batch::Timer publish(stats ? &stats->write : nullptr);
        std::map<int, RoiTrace> added;
        auto reserve = [](std::vector<float>& v, size_t n) {
            const size_t required = checkedSum(v.size(), n);
            if (required > v.capacity()) v.reserve(std::max(required, checkedSum(v.capacity(), v.capacity() / 2)));
        };
        for (const auto& [id, counts] : appendCounts) {
            if (!C) break;
            auto pos = out.find(id);
            auto& trace = pos == out.end() ? added[id] : pos->second;
            batch::allocation(stats, batch::Allocation::result, k);
            for (int c = 0; c < C; ++c) {
                reserve(trace.v[c], counts.first);
                reserve(trace.np[c], counts.second);
            }
        }
        out.merge(added);
        for (size_t j = 0; C && j < items.size(); ++j) {
            auto& trace = out.at(items[j].id);
            for (int c = 0; c < C; ++c) {
                trace.v[c].push_back(slot.samples[j].v[c]);
                if (!items[j].np.empty()) trace.np[c].push_back(slot.samples[j].np[c]);
            }
        }
        if (progress) *progress = k + 1;
        return true;
    };
    auto reserve = [&](TraceSlot& slot) {
        size_t extra = batch::reserve(slot.samples, items.size());
        for (int p : needed) extra += batch::reserveFrame(slot.planes[p], r, C);
        if (m || al) extra += batch::reserveFrame(slot.scratch, r, C);
        return extra;
    };
    batch::run<TraceSlot>(r, N, bytes, pool, cancel, reserve, prepare, commit);
}

std::vector<std::vector<int>> exportLanes(const Recording& r, int C) {
    std::vector<int> pmt(size_t(C), -1), pmts;
    std::vector<bool> del(size_t(C), false);
    bool direct = false, delayed = false;
    for (int c = 0; c < C; ++c) {
        const int n = c < int(r.chNo.size()) ? r.chNo[size_t(c)] : c + 1;
        const auto p = r.chPmt.find(n);
        const auto d = r.chDelayed.find(n);
        if (p != r.chPmt.end()) pmt[size_t(c)] = p->second, pmts.push_back(p->second);
        del[size_t(c)] = d != r.chDelayed.end() && d->second;
        (del[size_t(c)] ? delayed : direct) = true;
    }
    std::sort(pmts.begin(), pmts.end()), pmts.erase(std::unique(pmts.begin(), pmts.end()), pmts.end());
    if (direct && delayed && int(pmts.size()) * 2 == C && pmts.front() >= 0) {
        std::vector<std::vector<int>> lanes(2);
        for (int lane = 0; lane < 2; ++lane)
            for (int p : pmts)
                for (int c = 0; c < C; ++c)
                    if (pmt[size_t(c)] == p && del[size_t(c)] == (lane == 1)) {
                        lanes[size_t(lane)].push_back(c);
                        break;
                    }
        if (int(lanes[0].size() + lanes[1].size()) == C) return lanes;
    }
    std::vector<int> all;
    for (int c = 0; c < C; ++c) all.push_back(c);
    return {all};
}

std::vector<std::vector<int>> motionLanes(const Recording& r) {
    const std::vector<std::vector<int>> lanes = exportLanes(r, std::min(r.adCh, kMaxChannels));
    return lanes.size() > 1 ? lanes : std::vector<std::vector<int>>{{}};
}

namespace {

// Each output coordinate uses the same contributors on every row/channel.
struct ResampleSpan {
    int lo, hi;
    double start, end;
};
std::vector<ResampleSpan> resampleSpans(int from, int to) {
    std::vector<ResampleSpan> spans(to);
    const double scale = double(from)/to;
    for (int i = 0; i < to; ++i) {
        if (scale > 1) {
            const double a = i*scale, b = (i+1)*scale;
            spans[i] = {int(a), std::min(from-1,int(std::ceil(b))-1), a,b};
        } else {
            const double pos = (i+.5)*scale-.5;
            const int k = int(std::floor(pos));
            spans[i] = {std::clamp(k,0,from-1),std::clamp(k+1,0,from-1),pos-k,0};
        }
    }
    return spans;
}

void resampleLine(const int16_t* src, int16_t* dst, const std::vector<ResampleSpan>& spans, bool shrink) {
    for (const auto& s : spans) {
        double v = 0;
        if (shrink) {
            for (int j = s.lo; j <= s.hi; ++j) v += (std::min(s.end,j+1.)-std::max(s.start,double(j)))*src[j];
            v /= s.end-s.start;
        } else v = (1-s.start)*src[s.lo]+s.start*src[s.hi];
        *dst++ = int16_t(std::clamp(std::lround(v),-32768L,32767L));
    }
}

}  // namespace

// The size for square pixels: aspect 1 (x interpolated) the width with x's pixels as large as y's, 2 (y) the height
// with y's as large as x's; 0 as it is. um: the pixel size along x and y, then.
void squareSize(int aspect, int W, int H, double umX, double umY, int& w, int& h, double& ux, double& uy) {
    w = W, h = H, ux = umX > 0 ? umX : 1, uy = umY > 0 ? umY : 1;
    if (umX <= 0 || umY <= 0) return;
    if (aspect == 1) w = std::max(1, int(std::lround(W * umX / umY))), ux = umX * W / w;
    if (aspect == 2) h = std::max(1, int(std::lround(H * umY / umX))), uy = umY * H / h;
}
// f's channels at w x h (one axis at a time; the gap mask dropped: the pixels moved).
Frame resampleFrame(const Frame& f, int w, int h) {
    if (w == f.width && h == f.height) return f;
    Frame a;
    a.channels = f.channels;
    a.index = f.index, a.volume = f.volume, a.volumePlane = f.volumePlane, a.path = f.path, a.beam = f.beam;
    a.planeOffsetUm = f.planeOffsetUm, a.qpcStart = f.qpcStart, a.qpcEnd = f.qpcEnd;
    a.stackStep = f.stackStep, a.stepVolume = f.stepVolume, a.stage = f.stage, a.phaseNs = f.phaseNs;
    a.width = w, a.height = h;
    const bool horiz = h == f.height;
    const int srcLen = horiz ? f.width : f.height, dstLen = horiz ? w : h;
    const bool shrink = srcLen > dstLen;
    const auto spans = resampleSpans(srcLen, dstLen);
    if (f.hasInvalid()) {
        a.initInvalid();
        for (int c = 0; c < f.channels; ++c)
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    const auto& span = spans[horiz ? x : y];
                    const int hi = shrink || span.start != 0 ? span.hi : span.lo;
                    for (int j = span.lo; j <= hi; ++j)
                        if (f.isInvalid(horiz ? j : x, horiz ? y : j, c)) {
                            a.markInvalid(size_t(y) * w + x, c);
                            break;
                        }
                }
        a.compactInvalid();
    }
    a.pixels.assign(size_t(w) * size_t(h) * size_t(f.channels), 0);
    for (int c = 0; c < f.channels; ++c) {
        const int16_t* s = f.channel(c);
        int16_t* d = a.channel(c);
        if (h == f.height)
            for (int y = 0; y < h; ++y) resampleLine(s + size_t(y)*f.width, d + size_t(y)*w, spans, shrink);
        else {
            std::vector<double> sums(shrink ? size_t(w) : 0);
            for (int y = 0; y < h; ++y) {
                int16_t* row = d + size_t(y) * w;
                const auto& span = spans[y];
                if (shrink) {
                    const double a = span.start, b = span.end;
                    std::fill(sums.begin(), sums.end(), 0.);
                    for (int j = span.lo; j <= span.hi; ++j) {
                        const double weight = std::min(b, j + 1.) - std::max(a, double(j));
                        const auto* from = s + size_t(j) * w;
                        for (int x = 0; x < w; ++x) sums[x] += weight * from[x];
                    }
                    for (int x = 0; x < w; ++x) row[x] = int16_t(std::clamp(std::lround(sums[x] / (b-a)), -32768L, 32767L));
                } else {
                    const double t = span.start;
                    const auto* upper = s + size_t(span.lo)*w;
                    const auto* lower = s + size_t(span.hi)*w;
                    for (int x = 0; x < w; ++x) row[x] = int16_t(std::clamp(std::lround((1-t)*upper[x] + t*lower[x]), -32768L, 32767L));
                }
            }
        }
    }
    return a;
}

std::string ExportOptions::describe(const Recording& r) const {
    std::string s;
    for (size_t k = 0; k < planes.size(); ++k) {
        const std::string n = r.planeName(planes[k]);
        s += (k ? ", " : "") + (n.empty() ? fmt("Path %d", planes[k]) : n);
    }
    if (proc.scan) s += "; Scan correction (" + proc.scan->id() + ")";
    if (proc.motion)
        s += fmt("; Motion (%s%s)", proc.motion->opt.nonrigid ? fmt("nonrigid, block %s px", proc.motion->opt.blockPx().c_str()).c_str() : "rigid",
                 proc.motion->opt.suite2p ? ", suite2p" : "");
    if (proc.motion && proc.motion->opt.passes > 1 && !proc.motion->alongZ) s += fmt(" x %d", proc.motion->opt.passes);
    if (proc.motion && !(proc.motion->opt.suite2p && !proc.motion->alongZ)) {  // the search, when not the default (2026-11-09)
        const MotionOptions& mo = proc.motion->opt;
        const MotionOptions d{};
        if (mo.maxRigid != d.maxRigid || (mo.nonrigid && mo.maxBlock != d.maxBlock))
            s += mo.nonrigid ? fmt(" max shift ±%d / ±%d px", mo.maxRigid, mo.maxBlock) : fmt(" max shift ±%d px", mo.maxRigid);
    }
    if (align) s += "; Align to ref (" + fs::u8path(align->reference).filename().u8string() + ")";
    if (proc.median) s += fmt("; Median %d x %d x %d", proc.size[0], proc.size[1], proc.size[2]);
    if (proc.gauss) s += fmt("; Gaussian σ %.1f, %.1f, %.1f", proc.sigma[0], proc.sigma[1], proc.sigma[2]);
    if (aspect) s += aspect == 1 ? "; Square pixels (interp x)" : "; Square pixels (interp y)";
    if (projMode)
        s += fmt("; %s (%s)",
                 projMode == 1   ? "Mean"
                 : projMode == 3 ? "Std (n - 1, offset kept)"
                 : maxMedian(r.T, !projOverZ) > 1 ? fmt("Max (after %d-frame temporal median)", maxMedian(r.T, true)).c_str()
                                                  : "Max",
                 projOverZ ? "along Z, per time" : "along time, per Z");
    // A DCIMG's values are the camera's counts halved (Recording::valueShift): "Raw AD values" would read as the file's own
    const std::string of = r.valueShift ? fmt(", camera counts / %d", 1 << r.valueShift) : "";
    // (not on a Std: put() takes nothing off it, nor the offset with the pixel min chosen)
    if (pixelMin && projMode != 3) {
        s += "; Subtract pixel min (F - Fmin per pixel, uint16" + of + ")";
        if (projMode && (proc.motion || align)) s += "; the minimum taken off the projection of the corrected frames";
        if (proc.filters() && r.Z > 1) s += "; the minimum taken off the filtered frames";
    } else if (subtractOffset && !pixelMin) {
        s += "; Subtract offset (int16" + of + ")";
    } else {
        s += r.valueShift ? "; Camera counts / " + std::to_string(1 << r.valueShift) + " (uint16)" : "; Raw AD values (uint16)";
    }
    return s;
}

std::wstring ExportOptions::suffix(const Recording& r) const {
    std::wstring s = projMode == 1 ? L"_mean" : projMode == 2 ? L"_max" : projMode == 3 ? L"_std" : L"";
    if (proc.scan) s += L"_scan";
    if (proc.motion) s += L"_mc";
    if (align) s += L"_aligned";
    if (proc.filters() && r.Z > 1) s += L"_filt";
    if (aspect) s += aspect == 1 ? L"_xinterp" : L"_yinterp";
    if (pixelMin && projMode != 3) s += L"_minsub";
    else if (subtractOffset && !pixelMin) s += L"_signed";
    return s;
}

bool exportTiff(const Recording& rec, const Mosaic* mosaic, const ExportOptions& o, const fs::path& path, const std::atomic<bool>& cancel,
                ExportProgress& prog, std::string& err) {
    const Recording& r = mosaic ? *mosaic->tiles[0] : rec;
    const std::vector<int>& planes = o.planes;
    const bool proj = o.projMode > 0, overZ = proj && o.projOverZ;
    const bool filtered = o.proc.filters() && r.Z > 1;
    const MotionTable* mc = mosaic ? nullptr : o.proc.motion.get();
    const AlignTable* al = mosaic || r.Z > 1 ? nullptr : o.align.get();
    if (filtered && proj && !overZ) return err = "The 3D filters do not go on a projection over time", false;
    const int C = std::min(r.adCh, kMaxChannels), Z = overZ ? 1 : r.Z, T = proj && !overZ ? 1 : r.T;
    const std::vector<std::vector<int>> lanes = exportLanes(r, C);
    const int L = int(lanes.size()), N = int(lanes[0].size());  // lanes per plane, channels per lane
    const bool asSlices = (L > 1 || r.lanesAsPlanes) && Z == 1;  // the planes (x lanes) as slices
    const int P = int(planes.size()) * L;
    const int zero = int(std::lround(r.cfg.adZero));
    PlainTiffWriter::Layout l;
    const int srcW = mosaic ? mosaic->W : r.W, srcH = mosaic ? mosaic->H : r.H;  // the frames'; the pages' with square pixels
    l.channels = asSlices ? N : P * N, l.slices = asSlices ? P : Z, l.frames = T;
    const PixelMin* pxMin = !mosaic && o.pixelMin ? o.pixelMin.get() : nullptr;  // F - Fmin: uint16
    l.signedValues = o.subtractOffset && !pxMin;
    // Where the pages' 0 V is: the AD values as recorded at the AD zero; signed, F - Fmin and a Std at 0
    l.adZero = l.signedValues || pxMin || o.projMode == 3 ? 0 : zero;
    const double sx = mosaic ? mosaic->stepX : r.cfg.step[1], sy = mosaic ? mosaic->stepY : r.cfg.step[2];
    squareSize(o.aspect, srcW, srcH, sx, sy, l.width, l.height, l.umPerPxX, l.umPerPxY);
    const bool resample = l.width != srcW || l.height != srcH;
    l.sliceUm = Z > 1 ? r.cfg.step[3] : 0;
    ExportFile output;
    if (!output.create(path, err)) return false;
    PlainTiffWriter w;
    if (planes.empty() || !w.open(output.path, l, err)) return err = err.empty() ? "No paths" : err, false;
    motion::ThreadPool pool(0);
    std::vector<uint16_t> page(size_t(l.width) * l.height);
    std::vector<std::array<int, 3>> missing;  // (t, z, path) written as zeros: filled blocks
    // Plane k (of `planes`) at (ti, zi) of the file: its lanes' pages.
    // done: Subtract pixel min already taken off (the frames: before their motion correction, so the minimum is where it was
    // measured).
    auto* stats = batch::testOptions();
    auto convert = [&](const Frame& fr, bool got, int k, bool done, auto emit) {
        // Subtract pixel min: before the square pixels (the minimum is at the recording's size); not on a Std
        Frame sub;
        const bool minus = pxMin && !done && got && o.projMode != 3 && fr.width == srcW && fr.height == srcH;
        if (minus) sub = fr, subtractPixelMin(r, *pxMin, planes[size_t(k)], sub, false);
        const Frame& f0 = minus ? sub : fr;
        const Frame sq = got && resample && f0.width == srcW && f0.height == srcH ? resampleFrame(f0, l.width, l.height) : Frame();
        const Frame& f = sq.width > 0 ? sq : f0;
        for (int lane = 0; lane < L; ++lane)
            for (int j = 0; j < N; ++j) {
                const int c = lanes[lane][j];
                auto fill = [&](std::vector<uint16_t>& page) {
                    batch::Timer conversion(stats ? &stats->render : nullptr);
                    if (got && f.width == l.width && f.height == l.height && c < f.channels) {
                        const int16_t* q = f.channel(c);
                        if (o.subtractOffset && !pxMin && o.projMode != 3)  // a std has no AD zero
                            for (size_t i = 0; i < page.size(); ++i)
                                page[i] = proj && !f.isValidIdx(i, c) ? 0 : uint16_t(int16_t(std::clamp(int(q[i]) - zero, -32768, 32767)));
                        else
                            for (size_t i = 0; i < page.size(); ++i) page[i] = proj && !f.isValidIdx(i, c) ? 0 : uint16_t(std::max<int16_t>(0, q[i]));
                    } else {
                        std::fill(page.begin(), page.end(), uint16_t(0));  // a step that never came
                    }
                };
                if (!emit(lane, j, fill)) return;
            }
    };
    auto write = [&](int k, int zi, int ti, int lane, int j, const auto& pixels) {
        batch::Timer io(stats ? &stats->write : nullptr);
        if (cancel) return false;
        const int p = k * L + lane;
        if (!w.writePage(asSlices ? w.pageIndex(j, p, ti) : w.pageIndex(p * N + j, zi, ti), pixels.data(), err)) return false;
        ++prog.pages;
        return true;
    };
    auto put = [&](const Frame& fr, bool got, int k, int zi, int ti, bool done = false) {
        convert(fr, got, k, done, [&](int lane, int j, auto fill) {
            fill(page);
            return write(k, zi, ti, lane, j, page);
        });
    };
    if (!proj) {
        struct ExportSlot : batch::Slot {
            std::vector<std::vector<uint16_t>> pages;
            int read = 0;
        };
        const size_t paths = planes.size(), depths = filtered ? 1 : Z;
        const size_t units = checkedProduct(T, checkedProduct(paths, depths));
        if (units > INT_MAX) return err = "Too many export units", false;
        const size_t frame = batch::frameBytes(srcW, srcH, C, r.gapMask.size());
        const size_t pagesPerUnit = checkedProduct(checkedProduct(L, N), filtered ? Z : 1);
        // Output pages remain allocated while the next stack is read and filtered.
        // Inside each filter there is just one worker, and its row/ring scratch
        // is released before page conversion starts.
        const size_t converted = resample ? batch::frameBytes(l.width,l.height,C,0)
            + batch::product(std::max(l.width,l.height),32) : 0;
        const size_t pageBytes = batch::product(pagesPerUnit, batch::product(page.size(),2) + sizeof(page));
        const size_t blend = mosaic ? batch::product(batch::product(srcW,srcH), 2*sizeof(float))
            + batch::product(r.W,sizeof(int)) : 0;
        const size_t decode = blend + (mc || al ? frame : 0) + batch::correctionBytes(r,mc);
        size_t scratch = std::max(decode, converted + (pxMin ? frame : 0));
        if (filtered) {
            const size_t mask = batch::product(batch::product(size_t(srcH)*C, (size_t(srcW)+63)/64), sizeof(uint64_t));
            scratch = std::max(scratch, batch::product(Z, mask + sizeof(std::vector<uint64_t>)));
            if (o.proc.median) {
                const size_t ring = std::min(Z, std::max(1,o.proc.size[2])/2+1);
                const size_t planes = batch::product(ring, batch::product(batch::product(srcW,srcH),2) + sizeof(std::vector<int16_t>));
                scratch = std::max(scratch, planes + (65536 + 256)*sizeof(size_t));
            }
            if (o.proc.gauss) {
                size_t kernels = 0, rows = 0;
                for (int axis = 0; axis < 3; ++axis) {
                    const double radius = std::max(1., std::ceil(3.*o.proc.sigma[axis]));
                    const size_t rad = radius < batch::budget ? size_t(radius) : batch::budget;
                    kernels += batch::product(2*rad+1, 2*sizeof(double));
                    rows = std::max(rows, axis == 0 ? batch::product(size_t(srcW)+2*rad,2)
                        : batch::product(std::min(size_t(axis==1 ? srcH : Z),rad+1),64));
                }
                scratch = std::max(scratch, kernels + rows + batch::product(Z, mask + sizeof(std::vector<uint64_t>)));
            }
        }
        const size_t bytes = pageBytes + batch::product(filtered ? Z : 1, frame + sizeof(Frame)) + scratch;
        auto reservePages = [&](ExportSlot& slot, size_t count) {
            size_t extra = batch::reserve(slot.pages, count);
            slot.pages.resize(count);
            for (auto& pixels : slot.pages) extra += batch::reserve(pixels, page.size());
            return extra;
        };
        auto render = [&](ExportSlot& slot, size_t offset, const Frame& f, bool got, int k, bool done) {
            convert(f, got, k, done, [&](int, int, auto fill) {
                auto& pixels = slot.pages[offset++];
                pixels.resize(page.size());
                fill(pixels);
                return true;
            });
        };
        auto publishDepth = [&](const ExportSlot& slot, size_t offset, int ti, int k, int zi) {
            for (int lane = 0; lane < L; ++lane)
                for (int j = 0; j < N; ++j)
                    if (!write(k, zi, ti, lane, j, slot.pages[offset++])) return false;
            if (!mosaic && rec.missing(ti, zi, planes[k])) missing.push_back({ti, zi, planes[k]});
            return true;
        };
        const size_t perDepth = size_t(L)*N;
        auto reserveMissing = [&](size_t count) {
            if (!mosaic && missing.capacity() - missing.size() < count)
                missing.reserve(std::max(missing.size()*2, missing.size()+count));
        };
        auto prepare = [&](ExportSlot& slot, int unit, motion::ThreadPool& inner) {
            const int k = int(unit / depths % paths), ti = int(unit / depths / paths);
            const bool stream = &inner == &pool;
            batch::allocation(stats, batch::Allocation::render, unit);
            slot.read = 0;
            if (filtered) {
                const auto stack = processedStackImpl(rec, mosaic, ti, planes[k], o.proc, inner, cancel,
                    [&](int) {
                        ++slot.read;
                        if (stats && stats->afterStackRead) stats->afterStackRead();
                    }, slot.reader.get(), stats);
                if (cancel) return;
                const Frame empty;
                auto slice = [&](int z) -> const Frame& { return z < int(stack.size()) ? stack[z] : empty; };
                if (stream) {
                    prog.read += slot.read;
                    reserveMissing(Z);
                    // This stack already belongs to the sequential algorithm. Only the
                    // page buffers and conversion scratch count against the batch budget.
                    auto makeDepth = [&](ExportSlot& depth, int z, motion::ThreadPool& worker) {
                        const bool got = z < int(stack.size());
                        if (&worker == &pool) {
                            put(slice(z), got, k, z, ti);
                            if (err.empty() && !mosaic && rec.missing(ti, z, planes[k])) missing.push_back({ti,z,planes[k]});
                        } else render(depth, 0, slice(z), got, k, false);
                    };
                    auto consume = [&](ExportSlot& depth, int z) {
                        return depth.pages.empty() ? err.empty() : publishDepth(depth, 0, ti, k, z);
                    };
                    const size_t depthBytes = frame + batch::frameBytes(l.width,l.height,C,0) + batch::product(std::max(l.width,l.height),32)
                        + batch::product(perDepth, batch::product(page.size(),2) + sizeof(page));
                    batch::run<ExportSlot>(r, Z, depthBytes, pool, cancel,
                        [&](ExportSlot& depth) { return reservePages(depth, perDepth); }, makeDepth, consume, false);
                } else for (int z = 0; z < Z && !cancel; ++z)
                    render(slot, size_t(z)*perDepth, slice(z), z < int(stack.size()), k, false);
                return;
            }
            const int zi = int(unit % depths);
            Frame f, g;
            bool got, done = false;
            {
                batch::Timer read(stats ? &stats->read : nullptr);
                got = mosaic ? mosaic->frame(ti, zi, planes[k], nullptr, f)
                    : o.proc.scan ? o.proc.scan->frame(rec,ti,zi,planes[k],f,mc,al,pxMin,!pxMin,&inner)
                                  : planeFrame(rec, ti, zi, planes[k], nullptr, f, slot.reader.get());
            }
            {
                batch::Timer correction(stats ? &stats->process : nullptr);
                if(o.proc.scan)done=got&&pxMin;
                else {
                    if (got && pxMin) done = subtractPixelMin(r, *pxMin, planes[k], f, false);
                    if (got && mc && mc->apply(planes[k], ti, zi, f, g, inner)) f = std::move(g);
                    if (got && al && al->apply(planes[k], f, g, inner)) f = std::move(g);
                }
            }
            if (stream) {
                put(f, got, k, zi, ti, done);
                if (err.empty() && !mosaic && rec.missing(ti, zi, planes[k])) missing.push_back({ti, zi, planes[k]});
            } else render(slot, 0, f, got, k, done);
        };
        auto commit = [&](ExportSlot& slot, int unit) {
            if (slot.pages.empty()) return err.empty();
            const int k = int(unit / depths % paths), ti = int(unit / depths / paths);
            const int first = int(unit % depths), count = filtered ? Z : 1;
            reserveMissing(count);
            prog.read += slot.read;
            for (int dz = 0; dz < count; ++dz)
                if (!publishDepth(slot, size_t(dz)*perDepth, ti, k, first+dz)) return false;
            return true;
        };
        batch::run<ExportSlot>(r, int(units), bytes, pool, cancel,
            [&](ExportSlot& slot) { return reservePages(slot, pagesPerUnit); }, prepare, commit);
    } else if (!filtered) {
        // A projection (every path, every tile) at each place along the other axis.
        std::vector<const Recording*> src;
        if (mosaic)
            for (const auto& t : mosaic->tiles) src.push_back(t.get());
        else
            src.push_back(&rec);
        for (int at = 0; at < (overZ ? r.T : r.Z) && err.empty() && !cancel; ++at) {
            std::vector<std::vector<float>> pj;
            for (const Recording* s : src) {
                if (cancel) break;
                pj.push_back(projectionFor(*s, !overZ, at, o, mc, &cancel, &prog.reading));
                prog.read += overZ ? s->Z : s->T, prog.reading = 0;
            }
            for (size_t k = 0; k < planes.size() && err.empty() && !cancel; ++k) {
                Frame f, g;
                const bool got = mosaic ? mosaic->frame(0, 0, planes[k], &pj, f) : o.proc.scan ?
                    o.proc.scan->projectionFrame(rec,planes[k],pj[0],o.projMode,f,al) : planeFrame(rec, 0, 0, planes[k], &pj[0], f);
                if (got && al && !o.proc.scan && al->apply(planes[k], f, g, pool)) f = std::move(g);
                put(f, got, int(k), overZ ? 0 : at, overZ ? at : 0);
            }
        }
    } else {
        for (int ti = 0; ti < T && err.empty() && !cancel; ++ti)
            for (size_t k = 0; k < planes.size() && err.empty() && !cancel; ++k) {
                const auto st = processedStack(rec, mosaic, ti, planes[k], o.proc, pool, cancel, [&](int) { ++prog.read; });
                if (cancel) break;
                Frame f;
                project(st, o.projMode, f);
                if (!mosaic && rec.missing(ti, 0, planes[k])) missing.push_back({ti, 0, planes[k]});
                put(f, f.width > 0, int(k), 0, ti);
            }
    }
    if ((cancel || (stats && stats->stopped)) && err.empty()) err = "Canceled";
    std::string cerr;
    w.close(cancel ? 0 : l.slices, cerr);
    if (err.empty()) err = cerr;
    if (!err.empty()) return false;
    fs::path list = path;
    list.replace_extension();
    list += L"_missing.csv";
    ExportFile csv;
    if (!missing.empty()) {
        if (!csv.create(list, err)) return false;
        std::ofstream m(csv.path, std::ios::binary);
        m << "t,z,path\n";
        for (const auto& [t, z, s] : missing) m << t << ',' << z << ',' << s << '\n';
        m.close();
        if (!m) return err = "cannot finish " + u8(list.filename()), false;
    }
    if (!publishExport(output, path, csv, list, cancel, err, stats ? stats->beforePublish : std::function<void()>{})) return false;
    prog.missing = int(missing.size());
    return true;
}

int exportWork(const Recording& rec, const Mosaic* mosaic, const ExportOptions& o) {
    const Recording& r = mosaic ? *mosaic->tiles[0] : rec;
    const bool proj = o.projMode > 0, overZ = proj && o.projOverZ, filtered = o.proc.filters() && r.Z > 1;
    const int P = int(o.planes.size()), C = std::min(r.adCh, kMaxChannels), Z = overZ ? 1 : r.Z, T = proj && !overZ ? 1 : r.T;
    int frames = 0;
    if (filtered) {
        frames = P * T * r.Z;
    } else if (proj) {
        int along = 0;
        if (mosaic)
            for (const auto& t : mosaic->tiles) along += overZ ? t->Z : t->T;
        else
            along = overZ ? rec.Z : rec.T;
        frames = (overZ ? r.T : r.Z) * along;
    }
    return P * C * Z * T + frames;
}

}  // namespace neo2p::core::vproc
