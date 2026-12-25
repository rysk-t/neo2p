// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
// Parts ported from suite2p 1.1 (https://github.com/MouseLand/suite2p), Copyright (C) 2023 Howard Hughes Medical Institute, Authored by Carsen Stringer and Marius Pachitariu; GPL-3.0: suite2p's bin size,
// enhanced mean image and registered binary (as pipeline.cpp). Modified: translated to C++ for neo2p (2026).

#include "finite_bits.h"
#include "local_cache.h"  // localcache::tempDir: the run's temporary files
#include "s2p_run.h"
#include "soma_features.h"
#include "soma_model.h"
#include "signal_settings.h"
#include "stat_io.h"
#include "detection_history.h"
#include "run_artifacts.h"
#include "run_folders.h"
#include "run_path.h"
#include "s2p_opt.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <io.h>  // _chsize_s
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>

#include "export_file.h"
#include "lccd.h"
#include "cnn/project.h"
#include "cnn/residual.h"
#include "cellpose/detector.h"
#include "motion_correct.h"
#include "pipeline.h"
#include "linalg.h"
#include "per_thread.h"
#include "s2p_select.h"
#include "suite2p_project.h"
#include "text.h"

namespace s2p {

bool Source::read(int t, const std::vector<int>& which, const std::vector<float*>& bufs,
                  const std::vector<std::vector<uint64_t>*>& invalid, bool mask) const {
    if (frameEx) return frameEx(t, which, bufs, invalid, mask);
    if (!frame || !frame(t, which, bufs)) return false;
    const size_t words = (size_t(W) + 63) / 64;
    for (size_t k = 0; k < invalid.size(); ++k) {
        if (!invalid[k]) continue;
        auto& bits = *invalid[k];
        bits.clear();
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                if (!neo2p::core::finiteBits(bufs[k][size_t(y) * W + x])) {
                    if (bits.empty()) bits.resize(size_t(H) * words);
                    bits[size_t(y) * words + x / 64] |= uint64_t(1) << (x % 64);
                }
    }
    return true;
}


namespace fs = std::filesystem;
using json = nlohmann::json;
using neo2p::core::vproc::detail::fmt;
using Clock = std::chrono::steady_clock;

namespace {

// suite2p's registered binary (RunOptions::writeBin): int16 frames of px values, each written at its place (frame t at
// t x px x 2 bytes) from any thread; rounded to the nearest, clamped, a value that is not a number 0. The file is a
// temporary one (data.bin.new) the run puts in place; whatever is left of it goes when this goes: closed first, then
// removed, nothing thrown.
class BinFile {
public:
    ~BinFile() {
        try {
            if (f_) std::fclose(f_);
            std::error_code e;
            if (!path_.empty()) neo2p::removeRunEntry(path_, e);  // gone already once put in place
        } catch (...) {
        }
    }
    bool open(const fs::path& p, size_t px) {
        px_ = px;
        std::string err;if(!neo2p::checkRunFile(p,err))return false;
        path_ = neo2p::ioPath(p);
        f_ = _wfopen(path_.wstring().c_str(), L"wb");
        return f_ != nullptr;
    }
    // False (never thrown) if it cannot be written, out of memory included.
    bool put(int t, const float* v) {
        try {
            NEO2P_THREAD_LOCAL(std::vector<int16_t>, q);
            q.resize(px_);
            neo2p::floatToInt16RoundEven(v, q.data(), px_);
            std::lock_guard<std::mutex> lk(mu_);
            return f_ && _fseeki64(f_, int64_t(t) * int64_t(px_) * 2, SEEK_SET) == 0 && std::fwrite(q.data(), 2, px_, f_) == px_;
        } catch (...) {
            return false;
        }
    }
    // T frames long (the frames not read at the end 0), closed.
    bool close(int T) {
        if (!f_) return false;
        bool ok = std::fflush(f_) == 0 && _chsize_s(_fileno(f_), int64_t(T) * int64_t(px_) * 2) == 0;
        ok = std::fclose(f_) == 0 && ok;
        f_ = nullptr;
        return ok;
    }

private:
    std::FILE* f_ = nullptr;
    fs::path path_;
    size_t px_ = 0;
    std::mutex mu_;
};

using neo2p::run_detail::BinnedSwap;
using neo2p::run_detail::ownRunFile;
using neo2p::run_detail::RunFolders;

}  // namespace

static double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

// median2d, enhancedMean: s2p_shared.h (neo2p::; shared with neo2p --run, 2026-11-28).
using neo2p::enhancedMean;

// suite2p's pca_denoise on the binned movie (nb x Ly x Lx, in place): neo2p's (pipeline.cpp; with MKL, Accelerate or its
// own linear algebra).
bool pcaDenoise(std::vector<float>& mov, int nb, int Ly, int Lx, int block, int threads, const std::atomic<bool>* cancel) {
    return neo2p::pcaDenoise(mov, nb, Ly, Lx, block, threads, false, cancel);
}

static json extractJson(const ExtractOptions& e) {
    return {{"neucoeff", e.neuropilCoefficient},
            {"inner_neuropil_radius", e.innerNeuropilRadius},
            {"min_neuropil_pixels", e.minNeuropilPixels},
            {"lam_percentile", e.lamPercentile},
            {"allow_overlap", e.allowOverlap},
            {"win_baseline", e.winBaseline},
            {"sig_baseline", e.sigBaseline},
            {"tau", e.tau},
            {"fs", e.fs}};
}
static ExtractOptions extractFrom(const json& j) {
    ExtractOptions e;
    e.neuropilCoefficient = j.value("neucoeff", e.neuropilCoefficient);
    e.innerNeuropilRadius = j.value("inner_neuropil_radius", e.innerNeuropilRadius);
    e.minNeuropilPixels = j.value("min_neuropil_pixels", e.minNeuropilPixels);
    e.lamPercentile = j.value("lam_percentile", e.lamPercentile);
    e.allowOverlap = j.value("allow_overlap", e.allowOverlap);
    e.winBaseline = j.value("win_baseline", e.winBaseline);
    e.sigBaseline = j.value("sig_baseline", e.sigBaseline);
    e.tau = j.value("tau", e.tau), e.fs = j.value("fs", e.fs);
    return e;
}

// The presets' settings are s2p_shared.cpp's (neo2p --run takes the same); fs, the bin size given: the recording's,
// suite2p's.
static void applyPreset(RunOptions& o, int& xbin, const neo2p::PresetSettings& p) {
    xbin = p.xbin;
    o.tau = p.tau, o.fs = 0, o.nbinned = p.nbins, o.binSize = 0;
    o.detect = p.detect;
    o.denoise = p.denoise, o.denoiseBlock = p.denoiseBlock;
    std::copy(std::begin(p.margin), std::end(p.margin), std::begin(o.margin)), o.marginAuto = false;
    o.extract = p.extract;
}

void rcamp3Preset(RunOptions& o, int& xbin) { applyPreset(o, xbin, neo2p::rcamp3Settings()); }

void jgcamp7fPreset(RunOptions& o, int& xbin) { applyPreset(o, xbin, neo2p::jgcamp7fSettings()); }

bool run(const Source& src, const RunOptions& given, const fs::path& output, std::vector<PlaneResult>& out, std::string& report, std::string& err,
         const std::atomic<bool>& cancel, Progress* progress) {
    const auto outDir=neo2p::ioPath(output,48);
    RunOptions o = given;  // (its detection's settings changed by Auto-optimize when asked)
    out.clear();
    if (o.optimizePlane >= 0 && neo2p::fixedDetection(o.detect.method))
        return err = neo2p::cnnOptimizeError(o.detect.method), false;
    o.detect.cnnExtraCandidates = o.classifier == neo2p::kCnnClassifier;
    if (o.detect.cnnExtraCandidates && o.detect.method != neo2p::DetectMethod::NeoSomaCnn)
        return err = "Select the neoSoma CNN 1.0 Light detector to use its classifier", false;
    if (o.classifier == neo2p::kSomaClassifier && o.detect.method != neo2p::DetectMethod::NeoSoma)
        return err = "Select the neoSoma detector to use its classifier", false;
    if(!neo2p::validatePreprocessing(o.preprocessing,o.denoise,err))return false;
    if(o.optimizePlane>=0&&o.preprocessing.filters.active())return err="Auto-optimize v2 searches PCA and detection settings on unfiltered bins; turn off the preprocessing filter",false;
    if(src.rawMembers&&!src.rawMembers->empty()){
        // One implementation of the raw float chain and filtered signal/detect
        // branches; do not register or scan-correct a pre-registered Source.
        neo2p::RunOptions p;p.preprocessing=o.preprocessing;p.planes=o.planes;
        if(progress)p.deepCadProgress=[progress](const std::string& s){progress->recordDeepCad(s);};
        p.xbin=src.xbin;p.fs=o.fs>0?o.fs:src.fsFrom.rfind("ScanImage",0)==0?0:src.fs;  // (0: the run takes the TIFF's own and says so)
        p.tau=o.tau;p.nbins=o.nbinned;p.binSize=o.binSize;
        p.keepBinned=o.keepBinned;p.dataBin=o.writeBin;p.denoise=o.denoise;p.denoiseBlock=o.denoiseBlock;
        std::copy_n(o.margin,4,p.margin);p.marginAuto=o.marginAuto;p.detectArea=o.detectArea;p.detect=o.detect;p.extract=o.extract;p.classifier=o.classifier;
        p.binningTestHooks=o.binningTestHooks;
        p.minDiameterUm=o.minDiameterUm;p.threads=o.threads;p.mc=o.rawMotionOptions;p.interpolation=o.rawInterpolation;
        p.optimize=o.optimizePlane>=0&&o.optimized;p.optimizePlane=o.optimizePlane;p.optimized=o.optimized;
        p.optimizeTrials=o.optimizeTrials;p.optimizeBins=o.optimizeBins;
        p.motion=o.rawMotion==RunOptions::RawMotion::None?neo2p::RunOptions::kNone:
            o.rawMotion==RunOptions::RawMotion::Cache?neo2p::RunOptions::kCache:
            o.rawMotion==RunOptions::RawMotion::File?neo2p::RunOptions::kFile:
            o.rawMotion==RunOptions::RawMotion::Auto?neo2p::RunOptions::kAuto:neo2p::RunOptions::kMeasure;
        std::vector<neo2p::PlaneOutput> result;
        auto chosen=p.planes;
        const int planeCount=int(neo2p::planeSpecs(*src.rawMembers->front().r).size());
        if(chosen.empty())for(int i=0;i<planeCount;++i)chosen.push_back(i);
        std::sort(chosen.begin(),chosen.end());chosen.erase(std::unique(chosen.begin(),chosen.end()),chosen.end());
        for(int k:chosen)if(k<0||k>=planeCount)return err="invalid raw plane",false;
        if(!neo2p::checkRunOutput(outDir,chosen,err,o.preprocessing.noisePairs>0))return false;
        if (!neo2p::cnn::residual::safeForRun(o.detect, outDir, chosen, err)) return false;
        // Capture current ops before RunFolders moves them aside. The
        // artifact lifetime also encloses rollback (including Cancel).
        neo2p::RunArtifacts artifacts(outDir);
        // Keep the front end's existing rollback behavior for plane folders.
        RunFolders folders(report,err,o.requireSafeOutput||o.writeBin);if(!folders.output(outDir))return false;
        for(int k:chosen){fs::path dir;if(!folders.plane(k,dir))return false;}
        if(progress)progress->set("Raw float preprocessing",src.T,0,report.size());
        // The report's length with each stage: the window puts the lines a stage wrote under it (the callback runs
        // on this thread, the only one writing the report)
        if(progress)p.stage=[progress,&report](const std::string& s,int n,int initial){progress->set(s,n,initial,report.size());};
        p.traces=progress?&progress->traces:nullptr;
        json history;
        if(!neo2p::runPipeline(*src.rawMembers,p,outDir,result,report,err,cancel,progress?&progress->done:nullptr,&artifacts,&history))return false;
        for(const auto& r:result){PlaneResult q;q.plane=r.plane;q.dir=outDir/fs::u8path("plane"+std::to_string(r.plane));q.rois=r.rois;q.cells=r.cells;out.push_back(q);}
        if(!folders.keep())return false;
        artifacts.publishFirstAliases(report);
        artifacts.publishMotionCache(*src.rawMembers,report);
        if(!history.empty()){
            history["settings"].update(o.historySettings.is_object()?o.historySettings:json::object());
            neo2p::saveDetectionHistory(outDir,std::move(history),report);
        }
        return true;
    }
    if(o.extract.rawMode!=neo2p::RawExtractMode::None||o.preprocessing.scan!=neo2p::preprocess::ScanMode::None||!o.preprocessing.motionFile.empty()||!o.preprocessing.alignFile.empty()||
       !o.preprocessing.alignReference.empty()||o.preprocessing.noisePairs>0||(o.preprocessing.filters.active()&&(o.preprocessing.filters.gat||o.preprocessing.filters.deepcad.enabled)))
        return err="raw preprocessing requires Source.rawMembers (the legacy Source is already registered)",false;
    json historyPlanes = json::array();
    const int W = src.W, H = src.H, T = src.T;
    if ((!src.frame && !src.frameEx) || W < 8 || H < 8 || T < 2) return err = "Not a time-series recording (requires >= 2 frames)", false;
    std::vector<int> which = o.planes;
    if (which.empty())
        for (int k = 0; k < int(src.planes.size()); ++k) which.push_back(k);
    for (int k : which)
        if (k < 0 || k >= int(src.planes.size())) return err = fmt("Plane %d does not exist", k), false;
    if (which.empty()) return err = "No planes", false;
    if(!neo2p::checkRunOutput(outDir,which,err))return false;
    if (!neo2p::cnn::residual::safeForRun(o.detect, outDir, which, err)) return false;
    const double fs = o.fs > 0 ? o.fs : src.fs;
    if (const std::string note = neo2p::frameRateNote(o.fs, src.fs, src.fsFrom); !note.empty()) report += "warning: " + note + "\n";
    if (!(fs > 0)) return err = "Frame rate (fs) unknown from recording: please enter it", false;
    const int bin = neo2p::detectionBinSize(o.detect.method, T, o.nbinned, o.tau, fs, o.binSize);
    const int nb = neo2p::binCount(T, o.nbinned, bin);
    if (!neo2p::validateCnnBins(o.detect.method, T, o.nbinned, o.tau, fs, o.binSize, err)) return false;
    for (int k : which) {  // (the motion, if any, is known: src.planes have its crop)
        const auto margins = neo2p::detectMargins(src.planes[size_t(k)], o.marginAuto, o.margin, W, H, src.xbin);
        report += neo2p::marginsLine(src.planes[size_t(k)], o.marginAuto, margins);
        if (!neo2p::checkDetectRegion(H, W, margins.data(), o.detectArea, o.detect.method, err))
            return err = src.planes[size_t(k)].name + ": " + err + (o.marginAuto ? " (margins from the motion correction: check it, or give the margins by hand)" : ""), false;
    }
    if (neo2p::usesMax(o.detect.method) &&
        !neo2p::cnn::residual::prepare(o.detect, err)) return false;
    // Cellpose-SAM's model: on the PC, or downloaded when the window has asked (cellposeDownload).
    if (neo2p::usesCellpose(o.detect.method)) {
        if (!neo2p::cellpose::prepare(o.detect, o.detect.cellposeDownload, err, [&](std::uint64_t done, std::uint64_t total) {
                if (progress) progress->set(fmt("Cellpose-SAM model: %.0f / %.0f MB", done / 1e6, total / 1e6), 1, 0, report.size());
            }, &cancel, [&](const std::string& text) { report += text + "\n"; })) return false;
    }
    if (o.detect.method == neo2p::DetectMethod::NeoSoma) o.detect.somaTauBins = o.tau * fs / bin;
    const size_t px = size_t(W) * size_t(H);
    const int P = int(which.size());
    std::error_code ec;
    neo2p::RunArtifacts artifacts(outDir); // after rollback, only unreferenced new artifacts are cleaned
    RunFolders folders(report, err, o.requireSafeOutput || o.writeBin);  // before the writers below
    if(!folders.output(outDir))return false;
    if(!artifacts.prepare(src.motionTable?std::vector<std::string>{"motion.json"}:std::vector<std::string>{},err))return false;
    std::string motionUsed=src.motionFile;
    std::vector<std::string> motionWarnings(src.planes.size());
    if(src.motionTable){
        const auto frozen=artifacts.file("motion.json",err);
        if(frozen.empty()||!src.motionTable->save(frozen,err,true,src.recordingFingerprint))return false;
        motionUsed=neo2p::absolutePath(frozen).u8string();
        // Legacy GUI Measure/Auto registration happens before this run.
        // Preserve its values and warn about channels with no usable shift.
        for(int k:which){
            const auto& ps=src.planes[size_t(k)];
            if(!src.motionTable->hasMeasuredShift(ps.path,ps.channel)){
                auto& warning=motionWarnings[size_t(k)];
                warning=neo2p::core::vproc::noMeasuredMotionWarning(ps.path,ps.channel);
                report+=warning+"\n";std::cerr<<warning<<std::endl;
            }
        }
    }
    json inputs=src.recordingIndex.is_array()?src.recordingIndex:json::array();
    if(inputs.empty()&&src.files.empty()){if(!src.recording.empty())inputs.push_back({{"name",fs::u8path(src.recording).stem().u8string()},{"path",src.recording},{"frames",T}});}
    else if(inputs.empty()) for(size_t i=0;i<src.files.size()&&i<src.framesPerFile.size();++i)inputs.push_back({{"name",fs::u8path(src.files[i]).stem().u8string()},{"path",src.files[i]},{"frames",src.framesPerFile[i]}});
    if(!artifacts.record(inputs,src.recordingFingerprint,"",which,err))return false;
    const auto& filt=o.preprocessing.filters;
    if(o.preprocessing.scanEvidence.is_array())for(const auto& e:o.preprocessing.scanEvidence)
        report+="scan direction member "+std::to_string(e.value("member",0))+": "+e.dump()+"\n";
    const bool filtered=filt.detect(), detectOnly=filtered&&!filt.extract(), extractOnly=filt.extract()&&!filtered;
    // Only Suite2p and Hybrid use the unfiltered movie to estimate a detection noise floor.
    const bool rawNoiseGuard = filtered && neo2p::usesSuite2p(o.detect.method);
    const bool needRawBins = rawNoiseGuard && !detectOnly;
    neo2p::preprocess::FilteredMovie movie;
    // Always use the source's current frameEx/read contract, including
    // per-plane fallback. Source.frame may be a legacy copy of an earlier
    // callback and need not represent the current plane selection.
    neo2p::preprocess::Reader base=[&](int t,int k,float* v){
        return (!filtered||!src.acquired||src.acquired(t,k))&&src.read(t,{k},{v},{},false)&&
            (!filtered||!src.acquired||src.acquired(t,k));
    };
    neo2p::preprocess::Reader signal=base,detection=base;
    if(filt.active()){
        std::vector<int> cuts{0};
        if(!src.framesPerFile.empty())for(int n:src.framesPerFile)cuts.push_back(cuts.back()+n);
        else cuts.push_back(T);
        std::vector<uint64_t> bits;int lastT=-1,lastK=-1;
        neo2p::preprocess::Reader filteredBase=[&](int t,int k,float* v){
            bits.clear();lastT=t;lastK=k;
            return (!src.acquired||src.acquired(t,k))&&src.read(t,{k},{v},{&bits},false)&&(!src.acquired||src.acquired(t,k));
        };
        neo2p::preprocess::ObservationReader observation=[&](int t,int k,std::vector<uint64_t>& b){
            if(t!=lastT||k!=lastK)return false;b=bits;return true;
        };
        if(!movie.build(W,H,T,which,cuts,filt,filteredBase,outDir,cancel,err,{},o.threads,nullptr,nullptr,{}, {}, {},0,0,observation))return false;
        neo2p::preprocess::Reader denoised=[&](int t,int k,float* v){return movie.read(t,k,v);};
        if(filt.detect())detection=denoised;
        if(filt.extract())signal=denoised;
    }
    if(filt.configured())report+="preprocessing: "+neo2p::preprocess::settings(o.preprocessing,"").dump()+"\n";
    if(filt.extract())report+=std::string(neo2p::preprocess::signalDenoiseWarning())+"\n";
    // The bins the detection reads (binned.npy, a plane each): kept (keepBinned) in each plane's folder; else written to a
    // folder of the local temporary directory, read back once and removed (2026-11-22: the output folder is
    // the recording's by default, often on a NAS, and reading 431 MB back from there took the detection from 2.5 to 6.2 s
    // a plane), or in the plane's folder as before when the temporary directory has not the room. Whatever is left of
    // them goes when this goes (after the writers below, made later, have closed them). In a plane's folder they have a name
    // of this run's own until its ops are written (BinnedSwap): the folder can be the earlier result's (RunFolders).
    struct TempBins {
        fs::path dir;
        std::vector<fs::path> files;
        ~TempBins() {
            std::error_code e;
            for (const fs::path& f : files) neo2p::removeRunEntry(f, e);
            if (!dir.empty()) neo2p::removeRunTree(dir, e);
        }
    } temp;
    if(rawNoiseGuard&&o.detect.highpassTime<10){  // (the Gaussian's ring: said before any file is opened or
        // allocated)
        const uint64_t need=neo2p::BinnedDetectionNoise::bytes(px,o.detect.highpassTime)*uint64_t(P),
            room=2*neo2p::binningMemoryBudget(o.binningTestHooks?o.binningTestHooks->availableBytes:UINT64_MAX);
        if(need>room)
            return err=fmt("high_pass %d: the pre-denoise noise reference needs %.1f GB for %d planes, more than the memory free for it (%.1f GB); "
                           "set high_pass to 10 or more, or run without denoise",o.detect.highpassTime,need/1e9,P,room/1e9),false;
    }
    std::vector<neo2p::BinnedDetectionNoise> rawNoise;  // (allocated before any file is opened)
    if(rawNoiseGuard)for(int k=0;k<P;++k)rawNoise.emplace_back(nb,px,o.detect.highpassTime);
    const uint64_t binnedBytes = uint64_t(P) * uint64_t(nb) * px * 4;
    if (!o.keepBinned) {
        std::error_code te;
        const fs::path base = neo2p::core::localcache::tempDir(te);  // the local cache's _temp, else TEMP 
        fs::space_info room = te ? fs::space_info{} : neo2p::diskSpace(base, te);
        if (o.binningTestHooks) room.available = std::min<uintmax_t>(room.available, o.binningTestHooks->tempBytes);
        if (!te && room.available >= binnedBytes + (uint64_t(256) << 20)) {
            temp.dir=neo2p::createRunScratch(base,"neo2p-binned-",64,te);
        }
    }
    std::vector<fs::path> dirs(static_cast<size_t>(P));
    std::vector<NpyWriter> bw(static_cast<size_t>(P));
    std::vector<fs::path> made(static_cast<size_t>(P));  // each plane's bins
    if(!temp.dir.empty()){
        for(int k=0;k<P;++k){
            const auto f=made[size_t(k)]=neo2p::ioPath(temp.dir/fs::u8path(fmt("plane%d_binned.npy",which[size_t(k)])));temp.files.push_back(f);
            if(!bw[size_t(k)].open(f,"<f4",{nb,H,W})){
                for(auto& w:bw)w.close();
                std::error_code rm;neo2p::removeRunTree(temp.dir,rm);
                if(rm)return err="Cannot clean failed local detection-bin directory: "+temp.dir.u8string(),false;
                temp.dir.clear();temp.files.clear();
                report+="Local detection bins unavailable; using output directory\n";
                break;
            }
        }
    }
    const auto space = neo2p::diskSpace(outDir, ec);
    const uint64_t need = (temp.dir.empty() ? binnedBytes : 0) + (o.writeBin ? uint64_t(P) * uint64_t(T) * px * 2 : 0) + (uint64_t(64) << 20);
    if (!ec && space.available < need)
        return err = fmt("Insufficient disk space: %s needs %.1f GB (%.1f GB free)", outDir.u8string().c_str(), need / 1e9, space.available / 1e9), false;
    for (int q = 0; q < P; ++q)
        if (!folders.plane(which[size_t(q)], dirs[size_t(q)])) return false;
    for (const fs::path& dir : dirs) {  // an earlier binned.npy that cannot give way when its plane is done: said before the pass
        neo2p::RunEntry earlier;
        if (!neo2p::inspectRunEntry(dir / L"binned.npy", earlier, err)) return false;
        if ((o.keepBinned || earlier == neo2p::RunEntry::File) && !neo2p::checkRunFileReplaceable(dir / L"binned.npy", err)) return false;
    }
    // suite2p's registered binary, a plane each (writeBin): each frame at its place as it is read (the bins are read in
    // parallel), the file cut to T frames at the end. Written as data.bin.new and put in place as data.bin only when its
    // plane's ops are written (an earlier run's data.bin stays with its ops until then); a
    // run that stops before leaves no .new behind (each BinFile removes its own as it goes).
    std::vector<std::unique_ptr<BinFile>> bins;
    try {
        for (int k = 0; k < P && o.writeBin; ++k) {
            bins.push_back(std::make_unique<BinFile>());
            if (!bins.back()->open(dirs[size_t(k)] / L"data.bin.new", px))
                return err = "Cannot write: " + (dirs[size_t(k)] / L"data.bin.new").u8string(), false;
        }
    } catch (const std::exception&) {
        return err = "data.bin: out of memory", false;
    }
    std::atomic<bool> binFailed{false};
    // Frame t into each plane's file: from the frames read together when they all were there; else each plane read on its
    // own (a path missing at t must not take the others' frame away: F is read plane by plane), a plane not there
    // left 0. Never throws: a failure is binFailed.
    auto toBin = [&](int t, const std::vector<std::vector<float>>& f, bool all) {
        if (bins.empty()) return;
        try {
            std::vector<float> one;
            for (int k = 0; k < int(bins.size()); ++k) {
                const float* v = f[size_t(k)].data();
                if (!all||extractOnly) {
                    one.resize(px);
                    if (!signal(t,which[size_t(k)],one.data())) continue;
                    v = one.data();
                }
                if (!bins[size_t(k)]->put(t, v)) binFailed = true;
            }
        } catch (...) {
            binFailed = true;
        }
    };
    report += fmt("%d x %d px, %d frames, fs %.3f Hz (%s), tau %.2f s: bins of %d frames, %d bins; %d planes\n", W, H, T, fs,
                  o.fs > 0 ? "given" : src.fsFrom.c_str(), o.tau, bin, nb, P);
    if (!temp.dir.empty()) report += "binned.npy: " + temp.dir.u8string() + " (local, removed after the detection)\n";

    // One read: the bins (in chunks of `threads` bins, a bin per thread), every plane's mean and binned maximum.
    const auto t0 = Clock::now();
    auto binPool = std::make_unique<neo2p::core::motion::ThreadPool>(o.threads);
    // chunk + frame + optional filtered chunk, two double accumulators,
    // per-pixel invalid counts and row-packed support for each selected plane.
    const int floatArrays=2+int(detectOnly)+int(needRawBins);
    const uint64_t slotBytes=neo2p::binningSlotBytes(P,px,floatArrays*sizeof(float)+2*sizeof(double)+sizeof(int),
        size_t(H)*((size_t(W)+63)/64),floatArrays*sizeof(std::vector<float>)+2*sizeof(std::vector<double>)+
        sizeof(std::vector<int>)+sizeof(std::vector<uint64_t>)+sizeof(int),sizeof(std::vector<std::vector<float>>));
    const int nw=neo2p::boundedBinningSlots(binPool->size(),nb,slotBytes,
        neo2p::binningMemoryBudget(o.binningTestHooks?o.binningTestHooks->availableBytes:UINT64_MAX));
    if(!nw)return err="Invalid binning scratch dimensions",false;
    if(o.binningTestHooks){o.binningTestHooks->slotBytes=slotBytes;o.binningTestHooks->slots=nw;o.binningTestHooks->ringSize=nw;}
    for (int k = 0; k < P && temp.dir.empty(); ++k) {
        const fs::path& f = made[size_t(k)] = ownRunFile(dirs[size_t(k)], "binned");
        temp.files.push_back(f);
        if (!bw[size_t(k)].open(f, "<f4", {nb, H, W})) return err = "Cannot write: " + f.u8string(), false;
    }
    std::vector<std::vector<double>> sum(size_t(P), std::vector<double>(px, 0.0));
    std::vector<std::vector<double>> sq(size_t(P), std::vector<double>(px, 0.0));  // the sum of squares (the Std image)
    std::vector<std::vector<float>> mx(size_t(P), std::vector<float>(px, -std::numeric_limits<float>::infinity()));
    std::vector<std::vector<float>> mn(size_t(P), std::vector<float>(px, std::numeric_limits<float>::infinity()));  // (minImg: Max - Min, )
    std::vector<int> used(size_t(P), 0);
    std::vector<neo2p::MissingBins> missing(static_cast<size_t>(P));  // (neoSoma CNN 1.0 Max)
    std::vector<uint8_t> somaFrameRead;
    if (o.detect.method == neo2p::DetectMethod::NeoSoma && !filtered) somaFrameRead.resize(size_t(nb) * bin);
    std::vector<std::vector<float>> chunk(size_t(nw) * size_t(P), std::vector<float>(px));  // [slot * P + k]: a bin's mean
    std::vector<std::vector<double>> csum(size_t(nw) * size_t(P), std::vector<double>(px));  // the bin's sum (for the mean image)
    std::vector<std::vector<double>> csq(size_t(nw) * size_t(P), std::vector<double>(px));  // the bin's sum of squares
    std::vector<std::vector<int>> totalInvalid(size_t(P), std::vector<int>(px, 0));
    std::vector<std::vector<int>> binInvalid(size_t(nw) * P);
    std::vector<std::vector<uint64_t>> support(size_t(nw) * P);
    std::vector<int> cn(size_t(nw)*size_t(P), 0);
    std::vector<std::vector<float>> detectChunk;
    if(detectOnly)detectChunk.assign(size_t(nw)*P,std::vector<float>(px));
    std::vector<std::vector<float>> rawChunk;
    if(needRawBins)rawChunk.assign(size_t(nw)*P,std::vector<float>(px));
    if (progress) progress->set("Reading (binning)", T, 0, report.size());
    auto readInto = [&](int slot, int t, std::vector<std::vector<float>>& bufs) {
        std::vector<float*> ptr;
        for (auto& b : bufs) ptr.push_back(b.data());
        std::vector<std::vector<uint64_t>*> invalid;
        for (int k = 0; k < P; ++k) invalid.push_back(&support[size_t(slot) * P + k]);
        return src.read(t, which, ptr, invalid, false);
    };
    std::vector<std::vector<std::vector<float>>> slotF(static_cast<size_t>(nw), std::vector<std::vector<float>>(static_cast<size_t>(P), std::vector<float>(px)));
    for (int b0 = 0; b0 < nb && !cancel; b0 += nw) {
        const int n = std::min(nw, nb - b0);
        binPool->run(n, [&](int slot) {
            const int b = b0 + slot;
            auto& f = slotF[size_t(slot)];
            for (int k = 0; k < P; ++k) {
                auto& counts = binInvalid[size_t(slot) * P + k];
                counts.clear();
                std::fill(csum[size_t(slot) * P + k].begin(), csum[size_t(slot) * P + k].end(), 0.0);
                std::fill(csq[size_t(slot) * P + k].begin(), csq[size_t(slot) * P + k].end(), 0.0);
                std::fill(chunk[size_t(slot) * P + k].begin(), chunk[size_t(slot) * P + k].end(), 0.f);
                    if(detectOnly)std::fill(detectChunk[size_t(slot)*P+k].begin(),detectChunk[size_t(slot)*P+k].end(),0.f);
                    if(needRawBins)std::fill(rawChunk[size_t(slot)*P+k].begin(),rawChunk[size_t(slot)*P+k].end(),0.f);
                    cn[size_t(slot)*P+k]=0;
            }
            int got = 0;
            for (int t = b * bin; t < (b + 1) * bin && !cancel; ++t) {
                if(filtered){
                    std::vector<float> df(px);
                    for(int k=0;k<P;++k)if(signal(t,which[size_t(k)],f[size_t(k)].data())){
                        const size_t at=size_t(slot)*P+k;
                        ++cn[at];
                        if(!bins.empty()&&!bins[size_t(k)]->put(t,f[size_t(k)].data()))binFailed=true;
                        double* s=csum[at].data();double* s2=csq[at].data();float* m=chunk[at].data();
                        const float* v=f[size_t(k)].data();
                        auto& bits=support[at];const int plane=which[size_t(k)];
                        if(!src.read(t,{plane},{df.data()},{&bits},false)){binFailed=true;continue;}
                        auto& counts=binInvalid[at];if(!bits.empty()&&counts.empty())counts.resize(px);
                        neo2p::accumulateRows(W,0,H,v,bits,s,s2,m,counts.data(),nullptr);
                        auto add=[&](float* dst){
                            const size_t rw=(size_t(W)+63)/64;
                            for(size_t i=0;i<px;++i)if(bits.empty()||!(bits[i/W*rw+(i%W)/64]>>(i%W%64)&1ULL))dst[i]+=df[i];
                        };
                        if(detectOnly){
                            if(!detection(t,which[size_t(k)],df.data())){binFailed=true;continue;}
                            add(detectChunk[at].data());
                        }else if(needRawBins){
                            if(!base(t,which[size_t(k)],df.data())){binFailed=true;continue;}
                            add(rawChunk[at].data());
                        }
                    }
                    if(progress)++progress->done;
                    continue;
                }
                const bool there = readInto(slot, t, f);
                if (!somaFrameRead.empty()) somaFrameRead[size_t(t)] = there;
                toBin(t, f, there);
                if (there) {
                    ++got;
                    for (int k = 0; k < P; ++k) {
                        double* s = csum[size_t(slot) * P + k].data();
                        float* m = chunk[size_t(slot) * P + k].data();  // the bin summed in float, frame after frame (as neo2p, suite2p's float32)
                        const float* v = f[size_t(k)].data();
                        double* s2 = csq[size_t(slot) * P + k].data();
                        auto& counts = binInvalid[size_t(slot) * P + k];
                        const auto& bits = support[size_t(slot) * P + k];
                        if (!bits.empty() && counts.empty()) counts.resize(px);
                        neo2p::accumulateRows(W, 0, H, v, bits, s, s2, m, counts.data(), nullptr);
                    }
                }
                if (progress) ++progress->done;
            }
            for (int k = 0; k < P; ++k) {  // its mean (NaN where none of its frames was there, as neo2p)
                const size_t at=size_t(slot)*P+k;
                if(!filtered)cn[at]=got;
                const int c=cn[at];
                float* m = chunk[size_t(slot) * P + k].data();
                const auto& counts = binInvalid[size_t(slot) * P + k];
                const bool cnnBins = neo2p::usesCnn(o.detect.method);
                if (cnnBins && !detectOnly) neo2p::cnn::binMean(m, px, c, counts.empty() ? nullptr : counts.data());
                else for (size_t i = 0; i < px; ++i) {
                    const int valid = c - (counts.empty() ? 0 : counts[i]);
                    m[i] = valid ? m[i] / float(valid) : std::numeric_limits<float>::quiet_NaN();
                }
                auto divide=[&](std::vector<float>& a){for(size_t i=0;i<px;++i){const int n=c-(counts.empty()?0:counts[i]);a[i]=n?a[i]/float(n):std::numeric_limits<float>::quiet_NaN();}};
                if (detectOnly && cnnBins)
                    neo2p::cnn::binMean(detectChunk[at].data(), px, c, counts.empty() ? nullptr : counts.data());
                else if (detectOnly) divide(detectChunk[at]);
                if(needRawBins)divide(rawChunk[at]);
            }
        });
        for (int slot = 0; slot < n; ++slot)  // in order: the files, the sums, the maxima
            for (int k = 0; k < P; ++k) {
                const std::vector<float>& m = chunk[size_t(slot) * P + k];
                const auto& d=detectOnly?detectChunk[size_t(slot)*P+k]:m;
                if(rawNoiseGuard&&!rawNoise[size_t(k)].add((detectOnly?m:rawChunk[size_t(slot)*P+k]).data()))
                    return err="Cannot accumulate raw detection noise",false;
                if (neo2p::usesMax(o.detect.method)) missing[size_t(k)].add(d.data(), px);
                if (!bw[size_t(k)].write(d.data(), px * 4)) return err = "Cannot write: " + made[size_t(k)].u8string(), false;
                const double* s = csum[size_t(slot) * P + k].data();
                double* a = sum[size_t(k)].data();
                float* x = mx[size_t(k)].data();
                float* xn = mn[size_t(k)].data();
                const double* s2 = csq[size_t(slot) * P + k].data();
                double* a2 = sq[size_t(k)].data();
                const auto& counts = binInvalid[size_t(slot) * P + k];
                for (size_t i = 0; i < px; ++i) {
                    const int bad = counts.empty() ? 0 : counts[i];
                    if (bad) totalInvalid[k][i] += bad;
                    if (cn[size_t(slot)*P+k] == bad) continue;
                    a[i] += s[i], a2[i] += s2[i], x[i] = std::max(x[i], m[i]), xn[i] = std::min(xn[i], m[i]);
                }
                used[size_t(k)] += cn[size_t(slot)*P+k];
            }
    }
    {  // the frames after the last bin: into the mean only
        std::vector<std::vector<float>> f(static_cast<size_t>(P), std::vector<float>(px));
        for (int t = nb * bin; t < T && !cancel; ++t) {
            if(filtered){
                for(int k=0;k<P;++k)if(signal(t,which[size_t(k)],f[size_t(k)].data())){
                    if(!bins.empty()&&!bins[size_t(k)]->put(t,f[size_t(k)].data()))binFailed=true;
                    std::vector<float> scratch(px);std::vector<uint64_t> bits;
                    if(!src.read(t,{which[size_t(k)]},{scratch.data()},{&bits},false)){binFailed=true;continue;}
                    neo2p::accumulateRows(W,0,H,f[size_t(k)].data(),bits,sum[size_t(k)].data(),sq[size_t(k)].data(),nullptr,totalInvalid[size_t(k)].data(),nullptr);
                    ++used[size_t(k)];
                }
                if(progress)++progress->done;
                continue;
            }
            const bool there = readInto(0, t, f);
            toBin(t, f, there);
            if (there)
                for (int k = 0; k < P; ++k) {
                    double* a = sum[size_t(k)].data();
                    double* a2 = sq[size_t(k)].data();
                    neo2p::accumulateRows(W, 0, H, f[size_t(k)].data(), support[k], a, a2, nullptr, totalInvalid[k].data(), nullptr);
                    ++used[size_t(k)];
                }
            if (progress) ++progress->done;
        }
    }
    binPool.reset();
    for (NpyWriter& w : bw) w.close();
    for (int k = 0; k < int(bins.size()); ++k)
        if (!bins[size_t(k)]->close(T)) binFailed = true;
    if (cancel) return err = "Canceled", false;
    if (binFailed) return err = "Cannot write data.bin (disk full?): " + outDir.u8string(), false;
    const double readS = since(t0);
    report += fmt("read %.1f s\n", readS);

    // Auto-optimize on the bins just made of the plane asked for: the settings found for every plane
    if (o.optimizePlane >= 0 && o.optimized) {
        int qo = 0;
        for (int q = 0; q < P; ++q)
            if (which[size_t(q)] == o.optimizePlane) qo = q;
        const PlaneSpec& ps = src.planes[size_t(which[size_t(qo)])];
        const auto margins = neo2p::detectMargins(ps, o.marginAuto, o.margin, W, H, src.xbin);
        neo2p::DetectRegion region;  // (with an area: its bounding box inside the margins, and its mask)
        if (!neo2p::detectRegion(H, W, 0, 0, margins.data(), o.detectArea, region, err)) return err = ps.name + ": " + err, false;
        const int y0 = region.y0, y1 = region.y1, x0 = region.x0, x1 = region.x1;
        const int Lyc = y1 - y0, Lxc = x1 - x0;
        std::vector<float> cm;
        std::vector<int64_t> sh;
        if (!readNpyAs(made[size_t(qo)], "<f4", sh, cm) || sh.size() != 3 || sh[0] != nb || sh[1] != H || sh[2] != W)
            return err = "Cannot read: " + made[size_t(qo)].u8string(), false;
        for (int b = 0; b < nb; ++b)
            for (int y = 0; y < Lyc; ++y)
                std::memmove(&cm[(size_t(b) * Lyc + size_t(y)) * Lxc], &cm[(size_t(b) * H + size_t(y + y0)) * W + size_t(x0)], size_t(Lxc) * 4);
        cm.resize(size_t(nb) * size_t(Lyc) * size_t(Lxc));
        const OptimizeOptions base{o.detect, o.denoise, o.denoiseBlock, o.threads, o.extract.neuropilCoefficient, o.classifier,
                                   o.optimizeTrials, o.optimizeBins};
        OptimizeResult& found = *o.optimized;
        if (!optimizeDetectBinned(cm, nb, Lyc, Lxc, src.umPerPxY, src.umPerPxX, base, found, err, cancel, progress))
            return err.empty() || cancel ? (err = "Canceled", false) : false;
        found.cropY0 += y0, found.cropY1 += y0, found.cropX0 += x0, found.cropX1 += x0;
        report += fmt("Auto-optimize on plane%d\n", which[size_t(qo)]) + optimizeReport(found);
        applyOptimizeResult(found, o.detect, o.denoise);
    }

    // The detection's region of the q-th plane (yrange / xrange): the image less the margins (detectMargins), with an area
    // its bounding box inside that and its mask; for neoSoma CNN 1.0 Max where enough bins have a value.
    const auto planeRegion = [&](int q, const std::array<int, 4>& margins, neo2p::DetectRegion& region, neo2p::MaxRegionUse& use) {
        if (neo2p::detectRegion(H, W, 0, 0, margins.data(), o.detectArea, region, err) &&
            (!neo2p::usesMax(o.detect.method) || neo2p::maxDetectRegion(missing[size_t(q)], H, W, o.detect, region, use, err))) return true;
        return err = src.planes[size_t(which[size_t(q)])].name + ": " + err, false;
    };
    if (neo2p::usesMax(o.detect.method))  // every plane's looked at before the first is detected
        for (int q = 0; q < P; ++q) {
            neo2p::DetectRegion region;
            neo2p::MaxRegionUse use;
            if (!planeRegion(q, neo2p::detectMargins(src.planes[size_t(which[size_t(q)])], o.marginAuto, o.margin, W, H, src.xbin), region, use)) return false;
        }

    // Each plane: the detection on its bins (cropped), then the traces (the recording read again for it), OASIS, the classifier.
    for (int q = 0; q < P && !cancel; ++q) {
        const int k = which[size_t(q)];
        const PlaneSpec& ps = src.planes[size_t(k)];
        const fs::path& dir = dirs[size_t(q)];
        PlaneResult res;
        res.plane = k, res.dir = dir, res.readSeconds = readS;
        res.motionFile=motionUsed;
        std::vector<float> mean(px, 0.f);

        for (float& v : mx[size_t(q)])
            if (!neo2p::core::finiteBits(v)) v = 0;
        for (float& v : mn[size_t(q)])
            if (!neo2p::core::finiteBits(v)) v = 0;
        std::vector<float> sdi(px, 0.f);  // the Std image (n - 1) over every frame read (Mean / Max / Std in the curation)
        for (size_t i = 0; i < px; ++i) {
            const double nu = used[q] - totalInvalid[q][i];
            if (nu) mean[i] = float(sum[q][i] / nu);
            if (nu < 2) continue;
            const double m = sum[size_t(q)][i] / nu;
            sdi[i] = float(std::sqrt(std::max(0.0, (sq[size_t(q)][i] - nu * m * m) / (nu - 1))));
        }
        if (!writeNpy(dir / L"stdImg.npy", "<f4", {H, W}, sdi)) return err = "Cannot write: " + dir.u8string(), false;
        if (!writeNpy(dir / L"meanImg.npy", "<f4", {H, W}, mean) || !writeNpy(dir / L"maxImg.npy", "<f4", {H, W}, mx[size_t(q)]) ||
            !writeNpy(dir / L"minImg.npy", "<f4", {H, W}, mn[size_t(q)]))
            return err = "Cannot write: " + dir.u8string(), false;
        if (progress) progress->set(fmt("Detect: %s", ps.name.c_str()), 1, 0, report.size());
        const auto t1 = Clock::now();
        const auto margins = neo2p::detectMargins(ps, o.marginAuto, o.margin, W, H, src.xbin);
        neo2p::DetectRegion region;
        neo2p::MaxRegionUse maxUse;
        if (!planeRegion(q, margins, region, maxUse)) return false;
        if (maxUse.missing) report += neo2p::maxRegionLine(ps.name, maxUse);
        const int y0 = region.y0, y1 = region.y1, x0 = region.x0, x1 = region.x1;
        const int Lyc = y1 - y0, Lxc = x1 - x0;
        std::vector<float> cm;
        std::vector<int64_t> sh;
        if (!readNpyAs(made[size_t(q)], "<f4", sh, cm) || sh.size() != 3 || sh[0] != nb || sh[1] != H || sh[2] != W)
            return err = "Cannot read: " + made[size_t(q)].u8string(), false;
        for (int b = 0; b < nb; ++b)
            for (int y = 0; y < Lyc; ++y)
                std::memmove(&cm[(size_t(b) * Lyc + size_t(y)) * Lxc], &cm[(size_t(b) * H + size_t(y + y0)) * W + size_t(x0)], size_t(Lxc) * 4);
        cm.resize(size_t(nb) * size_t(Lyc) * size_t(Lxc));
        // Cellpose-SAM's images from the bins as they were read, whatever is done to them for the other detector.
        std::shared_ptr<const neo2p::cellpose::Projections> cellposeKept;
        if (neo2p::usesCellpose(o.detect.method)) cellposeKept = neo2p::cellpose::keep(cm, nb, Lyc, Lxc, o.threads);
        if (o.detect.method != neo2p::DetectMethod::NeoSoma && !neo2p::usesCnn(o.detect.method))
            neo2p::fillNonFiniteBins(cm, nb, Lyc, Lxc);
        if (maxUse.missing) neo2p::interpolateMissingBins(cm, nb, Lyc, Lxc);
        if (!o.keepBinned) neo2p::removeRunEntry(made[size_t(q)], ec);
        const bool appliedDenoise = o.denoise && neo2p::usesSuite2p(o.detect.method);
        neo2p::LccdBlocks originalBlocks;
        if (appliedDenoise) {
            if (o.detect.method == neo2p::DetectMethod::Hybrid &&
                !neo2p::makeLccdBlocks(cm, nb, Lyc, Lxc, o.threads, originalBlocks, err, &cancel)) return false;
            if (progress) progress->set(fmt("denoise: %s", ps.name.c_str()), 1, 0, report.size());
            if (!pcaDenoise(cm, nb, Lyc, Lxc, o.denoiseBlock, o.threads, &cancel)) return err = cancel ? "Canceled" : ps.name + ": denoise failed", false;
        }
        DetectOptions dop = o.detect;
        dop.threads = o.threads;
        dop.area = region.mask;
        dop.cellposeProjections = cellposeKept;
        if (!o.detectArea.empty()) report += fmt("%s: detection area %.1f%% of the image, rows %d .. %d, columns %d .. %d\n", ps.name.c_str(), 100 * region.fraction, y0, y1, x0, x1);
        DetectOutput det;
        std::vector<float> rawSd;
        if(rawNoiseGuard){
            std::vector<float> full;
            if(!rawNoise[size_t(q)].finish(full))return err=ps.name+": incomplete raw detection noise",false;
            rawSd.resize(size_t(Lyc)*Lxc);
            for(int y=0;y<Lyc;++y)std::copy_n(full.data()+size_t(y+y0)*W+x0,Lxc,rawSd.data()+size_t(y)*Lxc);
            dop.rawNoiseFloorRatio=neo2p::kDenoiseNoiseFloorRatio;dop.rawNoiseFloorQuantile=-1;
        }
        const auto* blocks = originalBlocks.maps.empty() ? nullptr : &originalBlocks;
        if (!neo2p::detectWithMethod(cm, nb, Lyc, Lxc, y0, x0, H, W, dop, det, err,&cancel,blocks,rawSd.empty()?nullptr:&rawSd)) return err = ps.name + ": " + err, false;
        if(det.limitReached){const auto warning=ps.name+": "+neo2p::detectionLimitWarning(dop,det);report+=warning+"\n";std::cerr<<warning<<std::endl;}
        if(!rawSd.empty())report+=fmt("%s: raw detection noise floor %.3f, activity threshold %.2f\n",ps.name.c_str(),det.noiseFloorRatioUsed,det.activityThreshold);
        cm.clear(), cm.shrink_to_fit();
        std::vector<RoiStat> stat = std::move(det.stat);
        res.detectSeconds = since(t1);
        if (cancel) break;
        if (progress) progress->set(fmt("Traces: %s", ps.name.c_str()), T, 0, report.size());
        ExtractOptions eo = o.extract;
        eo.fs = fs, eo.tau = o.tau, eo.threads = o.threads;
        const std::vector<int> one = {k};
        auto frame = [&](int t, float* buf) {
            if (cancel) return false;  // (the rest of the frames not read: cellsAndSave then says Canceled)
            if(!filt.extract())return (!filtered||!src.acquired||src.acquired(t,k))&&src.read(t,one,{buf},{},true)&&(!filtered||!src.acquired||src.acquired(t,k));
            if(!signal(t,k,buf))return false;
            std::vector<float> scratch(px);std::vector<uint64_t> bits;
            if(!src.read(t,one,{scratch.data()},{&bits},false))return false;
            if(!bits.empty())for(size_t i=0;i<px;++i)if(bits[i/W*((W+63)/64)+(i%W)/64]>>(i%W%64)&1ULL)buf[i]=std::numeric_limits<float>::quiet_NaN();
            return true;
        };
        CellsOutput co;
        std::string line;
        const auto t2 = Clock::now();
        shapeStats(stat, src.umPerPxY, src.umPerPxX, true);  // roughness, solidity into stat 
        if (!stat.empty() && !cellsAndSave(stat, H, W, T, frame, eo, o.classifier, dir, co, line, err, &cancel, {}, progress ? &progress->traces : nullptr))
            return cancel ? (err = "Canceled", false) : (err = ps.name + ": " + err, false);
        if (stat.empty()) {  // the files still there (empty), so the window opens the plane
            for (const wchar_t* f : {L"F.npy", L"Fneu.npy", L"spks.npy"}) writeNpy(dir / f, "<f4", {0, T}, std::vector<float>());
            writeStatNpy(dir / L"stat.npy", stat, err), writeStatJson(dir / L"stat.json", stat, err);
        }
        if (co.iscell.empty()) {  // no classifier: every ROI a cell, its probability unknown (NaN)
            co.iscell.clear();
            for (size_t r = 0; r < stat.size(); ++r) co.iscell.push_back(1), co.iscell.push_back(std::numeric_limits<double>::quiet_NaN());
            writeNpy(dir / L"iscell.npy", "<f8", {int64_t(stat.size()), 2}, co.iscell);
        }
        int small = 0;
        if (o.minDiameterUm > 0 && !stat.empty()) {  // the small ones not cells (the classifier's labels kept, as saveIscell does)
            small = markSmall(stat, co.iscell, o.minDiameterUm, src.umPerPxX, src.umPerPxY);
            std::error_code ec;
            if (small && !neo2p::runPathExists(dir / L"iscell_classifier.npy", ec)) fs::copy_file(dir / L"iscell.npy", dir / L"iscell_classifier.npy", ec);
            if (small) writeNpy(dir / L"iscell.npy", "<f8", {int64_t(stat.size()), 2}, co.iscell);
        }
        res.extractSeconds = since(t2);
        res.rois = int(stat.size());
        for (size_t r = 0; r < co.iscell.size(); r += 2) res.cells += co.iscell[r] > 0;
        json ops = {{"name", ps.name},
                          {"path", ps.path},
                          {"channel", ps.channel},
                          {"delayed", ps.delayed},
                          {"Lx", W},
                          {"Ly", H},
                          {"nframes", T},
                          {"fs", fs},
                          {"fs_from", o.fs > 0 ? "given" : src.fsFrom},
                          {"tau", o.tau},
                          {"bin", bin},
                          {"nbinned", nb},
                          {"crop", {y0, y1, x0, x1}},
                          {"denoise", appliedDenoise},
                          {"um_per_px", {src.umPerPxY, src.umPerPxX}},
                          {"xbin", src.xbin},
                          {"detect", detectJson(o.detect)},
                          {"extract", extractJson(eo)},
                          {"classifier", o.classifier},
                          {"spatscale_pix", det.spatscalePix},
                          {"scale_estimated", det.scaleEstimated},
                          {"found", det.found},
                          {"rois", res.rois},
                          {"cells", res.cells},
                          {"min_diameter_um", o.minDiameterUm},
                          {"too_small", small},
                          {"read_s", readS},
                          {"detect_s", res.detectSeconds},
                          {"extract_s", res.extractSeconds},
                          {"made_by", "neo2p-view signal extraction (suite2p 1.1 as neo2p ported it)"}};
        if (!src.recording.empty()) ops["recording"]=src.recording;
        if (src.files.size() > 1) ops.update({{"filelist", src.files}, {"frames_per_file", src.framesPerFile}});
        ops["preprocessing"]=neo2p::preprocess::settings(o.preprocessing,"");
        if(!motionWarnings[size_t(k)].empty()){
            ops["motion_unmeasured"]=true;
            ops["motion_warning"]=motionWarnings[size_t(k)];
        }
        ops["detection_limit_reached"]=det.limitReached;
        if (neo2p::usesCnn(dop.method)) neo2p::addCnnMetadata(ops, dop, det);
        if (neo2p::usesCellpose(dop.method)) neo2p::addCellposeMetadata(ops, dop, det);
        if (dop.method == neo2p::DetectMethod::NeoSoma) neo2p::addSomaMetadata(ops, dop, det, somaFrameRead);
        ops["detect_region"]={y0,y1,x0,x1};
        ops["margins"]=neo2p::marginsJson(ps,o.marginAuto,o.margin,margins);
        if(maxUse.missing)ops["detect_missing"]=neo2p::maxRegionJson(maxUse);
        if(!o.detectArea.empty())ops["detect_area"]=o.detectArea.polygons,ops["detect_area_fraction"]=region.fraction;
        if(det.limitReached)ops["detection_warning"]=neo2p::detectionLimitWarning(dop,det);
        if(det.limitReached&&det.nextScore>0)ops["detection_next_score"]=det.nextScore,ops["detection_score_threshold"]=det.energyThreshold;
        if(o.preprocessing.scanEvidence.is_array())ops["preprocessing"]["scan_direction"]=o.preprocessing.scanEvidence;
        if(o.preprocessing.scanPreview.is_array())ops["preprocessing"]["scan_preview"]=o.preprocessing.scanPreview;
        if(!rawSd.empty())ops["detect_noise_reference"]={{"mode","raw_floor"},{"ratio_used",det.noiseFloorRatioUsed},{"activity_threshold",det.activityThreshold}};
        // This plane's data.bin with its ops: the new one put in place (writeBin, below), or an earlier run's taken away (it
        // would not be these frames; one in use that cannot be taken away is said in the report, and these ops do not name
        // it).
        const fs::path binPath = dir / L"data.bin", binNew = dir / L"data.bin.new";
        std::error_code bec;
        if (o.writeBin) {
            ops["reg_file"] = neo2p::absolutePath(binPath).u8string();  // suite2p's registered binary (int16)
            // What suite2p's manual ROIs read besides it: 0.14's batch_size and prctile_baseline at the top, 1.x's
            // extraction / dcnv_preprocess (merged over its defaults one level deep, so every key of theirs), with the
            // settings this run used.
            ops["batch_size"] = 500;
            ops["prctile_baseline"] = 8.0;
            ops["extraction"] = {{"snr_threshold", 0.0},
                                 {"batch_size", 500},
                                 {"neuropil_extract", true},
                                 {"neuropil_coefficient", eo.neuropilCoefficient},
                                 {"inner_neuropil_radius", eo.innerNeuropilRadius},
                                 {"min_neuropil_pixels", eo.minNeuropilPixels},
                                 {"lam_percentile", eo.lamPercentile},
                                 {"allow_overlap", eo.allowOverlap},
                                 {"circular_neuropil", false}};
            ops["dcnv_preprocess"] = {{"baseline", "maximin"}, {"win_baseline", eo.winBaseline}, {"sig_baseline", eo.sigBaseline}, {"prctile_baseline", 8.0}};
        } else if (neo2p::runPathExists(binPath, bec)) {
            neo2p::removeRunMovie(binPath, bec);
            if (bec) report += fmt("plane%d: an earlier data.bin could not be removed (in use?): %s\n", k, binPath.u8string().c_str());
        }
        ops["run_id"]=artifacts.id();
        ops["recording_index"]=inputs;
        ops["motion_file"] = motionUsed;
        if (!motionUsed.empty()) ops["motion"]["interpolation"] = interpolationName(src.interpolation);
        const double aspect = o.detect.diameter[1] > 0 ? o.detect.diameter[0] / o.detect.diameter[1] : 1.0;
        ops.update({{"yrange", {y0, y1}}, {"xrange", {x0, x1}}, {"Lyc", Lyc}, {"Lxc", Lxc},
                    {"diameter", {o.detect.diameter[0], o.detect.diameter[1]}}, {"aspect", aspect},
                    {"nchannels", 1}, {"functional_chan", 1}, {"chan2_thres", 0.6},
                    {"save_path", neo2p::absolutePath(dir).u8string()}, {"ad_zero_subtracted", true},
                    {"baseline", "maximin"}, {"date_proc", int64_t(std::time(nullptr))}});
        ops.update(detectJson(o.detect));
        ops.update(extractJson(eo));
        const auto enhanced = [&] {
            neo2p::core::motion::ThreadPool pool(o.threads);
            return enhancedMean(mean, H, W, det.spatscalePix, aspect, pool);
        }();
        const std::string opsText = ops.dump(1);
        // Everything made, then the new data.bin put in place, then the files that go with it. From the rename until the
        // ops are written, any failure, returned or thrown, takes that data.bin away again (the earlier ops must not name
        // these frames), and the error says whether it could.
        if (o.writeBin && !neo2p::publishRunMovie(binNew, binPath, artifacts.id(), k, cancel, err)) return false;
        bool written = false;
        BinnedSwap swap(dir, err);
        try {
            written = writeNpy(dir / L"meanImgE.npy", "<f4", {H, W}, enhanced) && writeNpy(dir / L"Vcorr.npy", "<f4", {Lyc, Lxc}, det.Vcorr) &&
                      writeNpy(dir / L"max_proj.npy", "<f4", {Lyc, Lxc}, det.maxProj) && writeOpsNpy(dir, ops, err);
            if (!written && err.empty()) err = "Cannot write suite2p images: " + dir.u8string();
            if (written) written = swap.place(o.keepBinned ? made[size_t(q)] : fs::path(), ownRunFile(dir, "earlier-binned"));
            if (written) {
                std::ofstream oj(dir / L"ops.json", std::ios::binary | std::ios::trunc);
                oj << opsText << "\n";
                oj.close();
                written = !oj.fail();
                if (!written) err = "Cannot write: " + (dir / L"ops.json").u8string();
            }
        } catch (...) {
            written = false;
            try {
                err = "Cannot write (out of memory?): " + dir.u8string();
            } catch (...) {
            }
        }
        if (!written) {
            std::error_code e;
            const bool gone = !o.writeBin || (neo2p::removeRunMovie(binPath, e), !e);
            try {
                if (o.writeBin) err += gone ? " (data.bin was removed: run extraction again)" : " (could not remove data.bin: mismatched with previous ops; delete it before extracting again)";
            } catch (...) {
            }
            return false;
        }
        swap.keep(report);
        report += fmt("plane%d %s: scale %d px%s%s%s, %d found, %d ROIs, %d cells%s; detection %.1f s, traces %.1f s\n", k, ps.name.c_str(), det.spatscalePix,
                      det.scaleEstimated ? " (estimated)" : "",
                      neo2p::usesCnn(dop.method) ? (", " + neo2p::cnnReport(det.cnn)).c_str() :
                      dop.method == neo2p::DetectMethod::NeoSoma ? (", neoSoma polarity " + neo2p::somaPolarityReport(dop.somaPolarity, det.somaPolarityUsed)).c_str() : "",
                      neo2p::usesCellpose(dop.method) ? (", " + neo2p::cellposeReport(dop, det.cellpose)).c_str() : "", det.found, res.rois, res.cells,
                      o.minDiameterUm > 0 ? fmt(" (%d not cells: under %.1f um)", small, o.minDiameterUm).c_str() : "", res.detectSeconds, res.extractSeconds);
        out.push_back(res);
        historyPlanes.push_back({{"plane", k}, {"detector", neo2p::detectMethodName(o.detect.method)},
                                 {"written_files", neo2p::runResultFiles(dir)}, {"vmult_bins", o.detect.vmultBins > 0 ? o.detect.vmultBins : nb}, {"ops", std::move(ops)}});
    }
    if (cancel) return err = "Canceled", false;
    if(!folders.keep())return false;
    artifacts.publishFirstAliases(report);
    if (!historyPlanes.empty())
        neo2p::saveDetectionHistory(outDir, {{"program", "neo2p-view"},
                                             {"settings", [&]{auto s=neo2p::signalSettings(o,o.nbinned,src.decimateX?-src.xbin:src.xbin); s["fs"]=o.fs; s["keepBinned"]=o.keepBinned; s["writeBin"]=o.writeBin; if(o.historySettings.is_object())s.update(o.historySettings); return s;}()},
                                             {"mode", o.optimizePlane >= 0 ? "auto-optimize" : "run"},
                                             {"recordings", src.files},
                                             {"frames_per_recording", src.framesPerFile},
                                             {"motion_paths", src.motionPaths},
                                             {"decimate_x", src.decimateX},
                                             {"margins_px", o.marginAuto ? json("auto") : json(o.margin)},
                                             {"detect_area", o.detectArea.polygons},
                                             {"max_bins", o.nbinned},
                                             {"denoise_block_px", o.denoiseBlock},
                                             {"threads", o.threads},
                                             {"planes", std::move(historyPlanes)}}, report);
    return true;
}

// The junk (Junk) of p.dir, empty when there is none or it does not fit (its files left as they are).
static void loadJunk(PlaneData& p) {
    Junk& j = p.junk;
    j = Junk{};
    const fs::path d = p.dir / L"junk";
    std::error_code ec;
    if (!neo2p::runPathExists(d / L"stat.json", ec)) return;
    std::string e;
    std::vector<int64_t> sh;
    if (!readStatJson(d / L"stat.json", j.stat, e)) return void(j = Junk{});
    const int64_t n = int64_t(j.stat.size());
    auto traces = [&](const wchar_t* f, std::vector<float>& v) {
        return readNpyAs(d / f, "<f4", sh, v) && sh.size() == 2 && sh[0] == n && sh[1] == p.T;
    };
    if (!traces(L"F.npy", j.F) || !traces(L"Fneu.npy", j.Fneu) || !traces(L"spks.npy", j.spks) ||
        !readNpyAs(d / L"iscell.npy", "<f8", sh, j.iscell) || sh.size() != 2 || sh[0] != n || sh[1] != 2)
        return void(j = Junk{});
    try {
        std::ifstream in(d / L"junk.json", std::ios::binary);
        if (in) j.removedAt = json::parse(in).value("removed_at", std::vector<int64_t>());
    } catch (...) {
    }
    j.removedAt.resize(size_t(n), 0);
}
static bool stageJunk(const PlaneData& p, const fs::path& d, std::string& err) {
    const Junk& j = p.junk;
    std::error_code ec;
    const int64_t n = int64_t(j.stat.size());
    if (n == 0) return true;
    if(j.F.size()!=size_t(n)*p.T||j.Fneu.size()!=j.F.size()||j.spks.size()!=j.F.size()||j.iscell.size()!=size_t(n)*2||j.removedAt.size()!=size_t(n))
        return err="Invalid Junk edit array shapes",false;
    fs::create_directories(neo2p::ioPath(d,48), ec);
    if(ec)return err="Cannot stage junk: "+d.u8string()+": "+ec.message(),false;
    if (!writeNpy(d / L"F.npy", "<f4", {n, p.T}, j.F) || !writeNpy(d / L"Fneu.npy", "<f4", {n, p.T}, j.Fneu) ||
        !writeNpy(d / L"spks.npy", "<f4", {n, p.T}, j.spks) || !writeNpy(d / L"iscell.npy", "<f8", {n, 2}, j.iscell) ||
        !writeStatNpy(d / L"stat.npy", j.stat, err) || !writeStatJson(d / L"stat.json", j.stat, err))
        return err.empty() ? (err = "Cannot write: " + d.u8string(), false) : false;
    std::ofstream out(neo2p::ioPath(d / L"junk.json"), std::ios::binary | std::ios::trunc);
    out << json{{"removed_at", j.removedAt}, {"note", "ROIs taken out of the plane (neo2p-view), the plane's files; restored from the window"}}.dump(1) << "\n";
    out.close();if(!out)return err="Cannot stage junk.json",false;
    return true;
}

static bool detectionCrop(const PlaneData& p, int& y0, int& y1, int& x0, int& x1) {
    if (p.W <= 0 || p.H <= 0) return false;
    y0 = 0, y1 = p.H, x0 = 0, x1 = p.W;
    const auto crop = p.ops.find("crop");
    if (crop != p.ops.end()) {
        if (!crop->is_array() || crop->size() != 4 ||
            !std::all_of(crop->begin(), crop->end(), [](const json& v) { return v.is_number_integer(); })) return false;
        const int64_t a = (*crop)[0].get<int64_t>(), b = (*crop)[1].get<int64_t>();
        const int64_t c = (*crop)[2].get<int64_t>(), d = (*crop)[3].get<int64_t>();
        if (a < 0 || a >= b || b > p.H || c < 0 || c >= d || d > p.W) return false;
        y0 = int(a), y1 = int(b), x0 = int(c), x1 = int(d);
    }
    return true;
}

static std::vector<float> loadDetectionImage(const PlaneData& p, const wchar_t* file) {
    int y0, y1, x0, x1;
    if (!detectionCrop(p, y0, y1, x0, x1)) return {};
    std::vector<int64_t> shape;
    std::vector<float> cropped;
    const int h = y1 - y0, w = x1 - x0;
    if (!readNpyAs(p.dir / file, "<f4", shape, cropped) || shape.size() != 2 || shape[0] != h || shape[1] != w ||
        cropped.size() != size_t(h) * w) return {};
    if (h == p.H && w == p.W) return cropped;
    std::vector<float> full(size_t(p.W) * p.H, std::numeric_limits<float>::quiet_NaN());
    for (int y = 0; y < h; ++y)
        std::copy_n(cropped.data() + size_t(y) * w, w, full.data() + size_t(y + y0) * p.W + x0);
    return full;
}

bool loadPlane(const fs::path& given, PlaneData& p, std::string& err) {
    const auto dir=neo2p::ioPath(given,64);
    p = PlaneData{};
    p.dir = dir;
    try {
        std::ifstream in(dir / L"ops.json", std::ios::binary);
        if (!in) return err = "Cannot read: " + (dir / L"ops.json").u8string(), false;
        p.ops = json::parse(in);
    } catch (const std::exception& e) {
        return err = std::string("ops.json: ") + e.what(), false;
    }
    p.name = p.ops.value("name", dir.filename().u8string());
    p.W = p.ops.value("Lx", 0), p.H = p.ops.value("Ly", 0), p.T = p.ops.value("nframes", 0), p.fs = p.ops.value("fs", 0.0);
    if (!readStatJson(dir / L"stat.json", p.stat, err)) return false;
    {  // a result from before 2026-10-31 has no roughness / solidity: computed here (written with the next change)
        double umY = 1, umX = 1;
        if (p.ops.contains("um_per_px") && p.ops["um_per_px"].is_array() && p.ops["um_per_px"].size() == 2)
            umY = p.ops["um_per_px"][0].get<double>(), umX = p.ops["um_per_px"][1].get<double>();
        shapeStats(p.stat, umY, umX);
    }
    const int64_t n = int64_t(p.stat.size());
    std::vector<int64_t> sh;
    auto traces = [&](const wchar_t* f, std::vector<float>& v) {
        return readNpyAs(dir / f, "<f4", sh, v) && sh.size() == 2 && sh[0] == n && sh[1] == p.T;
    };
    if (!traces(L"F.npy", p.F) || !traces(L"Fneu.npy", p.Fneu) || !traces(L"spks.npy", p.spks)) return err = "F / Fneu / spks do not match stat: " + dir.u8string(), false;
    std::error_code ec;
    const bool hasCells = neo2p::runPathExists(dir / L"iscell.npy", ec);
    if (ec) return err = "Cannot check iscell.npy (error " + std::to_string(ec.value()) + "): " + dir.u8string(), false;
    if (hasCells) {  // one there that does not fit is an error, never every ROI a cell
        if (!readNpyAs(dir / L"iscell.npy", "<f8", sh, p.iscell) || sh.size() != 2 || sh[0] != n || sh[1] != 2)
            return err = "Cannot read iscell.npy or does not match stat: " + dir.u8string(), false;
    } else {  // none (no classifier): every ROI a cell, its probability unknown
        p.iscell.clear();
        for (int64_t r = 0; r < n; ++r) p.iscell.push_back(1), p.iscell.push_back(std::numeric_limits<double>::quiet_NaN());
    }
    p.meanImgMissing = !readNpyAs(dir / L"meanImg.npy", "<f4", sh, p.meanImg) || p.meanImg.size() != size_t(p.W) * p.H;
    if (p.meanImgMissing) p.meanImg.assign(size_t(p.W) * p.H, 0.f);
    if (!readNpyAs(dir / L"maxImg.npy", "<f4", sh, p.maxImg) || p.maxImg.size() != size_t(p.W) * p.H) p.maxImg.assign(size_t(p.W) * p.H, 0.f);
    if (!readNpyAs(dir / L"stdImg.npy", "<f4", sh, p.stdImg) || p.stdImg.size() != size_t(p.W) * p.H) p.stdImg.assign(size_t(p.W) * p.H, 0.f);
    if (!readNpyAs(dir / L"minImg.npy", "<f4", sh, p.minImg) || p.minImg.size() != size_t(p.W) * p.H) p.minImg.clear();  // (none before 2026-12-09)
    if (!readNpyAs(dir / L"meanImgE.npy", "<f4", sh, p.meanImgE) || p.meanImgE.size() != size_t(p.W) * p.H) p.meanImgE.assign(size_t(p.W) * p.H, 0.f);
    p.vcorr = loadDetectionImage(p, L"Vcorr.npy");
    p.maxProj = loadDetectionImage(p, L"max_proj.npy");
    loadJunk(p);
    p.loadedFromDisk = true;
    return true;
}

static std::optional<std::string> opsRunId(const json& ops) {
    if (!ops.is_object()) return {};
    const auto id = ops.find("run_id");
    if (id == ops.end()) return std::string{};  // legacy or imported result
    if (!id->is_string() || id->get_ref<const std::string&>().empty()) return {};
    return id->get<std::string>();
}

PlaneRunRef planeRunRef(const fs::path& dir) {
    PlaneRunRef ref{dir, std::nullopt};
    const auto path = neo2p::ioPath(dir / "ops.json");
    std::string why;
    if (!neo2p::checkRunFile(path, why)) return ref;
    std::ifstream in(path, std::ios::binary);
    if (in) ref.id = opsRunId(json::parse(in, nullptr, false));
    return ref;
}

// A viewer can outlive the Run on disk (for example a paused Movie during a CLI re-run).
// Serialize the identity check and the edit with the previous plane being set aside.
static bool lockRoiEdit(const PlaneData& p, neo2p::core::vproc::ExportLock& lock, std::string& err) {
    if (!lock.acquire(p.dir / ".roi-edit", err)) return false;
    const auto path = neo2p::ioPath(p.dir / "ops.json");
    neo2p::RunEntry kind;
    if (!neo2p::inspectRunEntry(path, kind, err)) return false;
    // Standalone traces from cellsAndSave can be deconvolved before their first ops.json exists.
    if (kind == neo2p::RunEntry::Missing && !p.loadedFromDisk && !p.ops.contains("run_id")) return true;
    if (kind != neo2p::RunEntry::File) return err = "Cannot find ops.json. Reopen the result before editing.", false;
    std::ifstream in(path, std::ios::binary);
    const auto current = in ? opsRunId(json::parse(in, nullptr, false)) : std::nullopt;
    if (!current) return err = "Cannot verify ops.json. Reopen the result before editing.", false;
    if (opsRunId(p.ops) == current) return true;
    return err = "The Run on disk has changed or is unavailable. Reopen the result before editing.", false;
}

static bool saveIscellImpl(PlaneData& p, std::string& err, const SaveIscellTestHooks* hooks) {
    std::error_code ec;
    const fs::path f = neo2p::ioPath(p.dir / L"iscell.npy",64), keep = neo2p::ioPath(p.dir / L"iscell_classifier.npy",64);
    if(!neo2p::checkRunDirectory(p.dir,err)||!neo2p::checkRunFile(f,err)||!neo2p::checkRunFile(keep,err))return false;
    neo2p::core::vproc::ExportLock lock;
    if(!lockRoiEdit(p,lock,err))return false;
    if (p.iscell.size() != p.stat.size() * 2) return err = "Invalid iscell shape: " + f.u8string(), false;
    if (neo2p::suite2p::imported(p.ops) && !neo2p::suite2p::keepOriginals(p.dir, {"iscell.npy"}, err)) return false;
    neo2p::core::vproc::ExportFile tmp;
    if (!tmp.create(f, err)) return false;
    {
        neo2p::NpyWriter w;
        const bool opened = w.open(tmp.path, "<f8", {int64_t(p.stat.size()), 2});
        const size_t bytes = p.iscell.size() * sizeof(double);
        bool wrote = false;
        if (opened) {
            if (hooks && hooks->failWrite) {
                if (bytes > 0) w.write(p.iscell.data(), bytes / 2);
                wrote = false;
            } else {
                wrote = w.write(p.iscell.data(), bytes);
            }
        }
        const bool closed = w.close() && !(hooks && hooks->failClose);
        if (!opened || !wrote || !closed) return err = "Cannot write: " + f.u8string(), false;
    }
    const bool keepExists = neo2p::runPathExists(keep, ec);
    if (ec) return err = "Cannot check " + keep.u8string() + ": " + ec.message(), false;
    const bool fExists = neo2p::runPathExists(f, ec);
    if (ec) return err = "Cannot check " + f.u8string() + ": " + ec.message(), false;
    bool createdKeep = false;
    if (!keepExists && fExists) {
        neo2p::core::vproc::ExportFile keepTmp;
        if (!keepTmp.create(keep, err)) return false;
        fs::copy_file(f, keepTmp.path, fs::copy_options::overwrite_existing, ec);
        if (ec) return err = "Cannot back up " + keep.u8string() + ": " + ec.message(), false;
        if (!keepTmp.publish(keep, err)) return false;
        createdKeep = true;
    }
    if ((hooks && hooks->failReplace) || !tmp.publish(f, err)) {
        if (err.empty()) err = "Cannot replace: " + f.u8string();
        if (createdKeep) {
            std::error_code rmEc;
            neo2p::removeRunEntry(keep, rmEc);
        }
        return false;
    }
    return true;
}

bool saveIscell(PlaneData& p, std::string& err) { return saveIscellImpl(p, err, nullptr); }

bool saveIscellForTest(PlaneData& p, std::string& err, const SaveIscellTestHooks& hooks) {
    return saveIscellImpl(p, err, &hooks);
}

bool setCellLabel(PlaneData& p, int roi, bool cell, std::string& err, const SaveIscellTestHooks* hooks) {
    if (roi < 0 || roi >= int(p.stat.size()) || p.iscell.size() != p.stat.size() * 2)
        return err = "Invalid cell label index or shape", false;
    double& label = p.iscell[size_t(2 * roi)];
    if ((label > 0.5) == cell) return true;
    const double before = label;
    label = cell ? 1.0 : 0.0;
    if (!saveIscellImpl(p, err, hooks)) {
        label = before;
        return false;
    }
    return true;
}

bool setCellLabels(PlaneData& p, const std::vector<int>& rois, bool cell, int& changed, std::string& err,
                   const SaveIscellTestHooks* hooks) {
    changed = 0;
    if (p.iscell.size() != p.stat.size() * 2) return err = "Invalid cell labels shape", false;
    std::vector<double> before = p.iscell;
    const double target = cell ? 1.0 : 0.0;
    int n = 0;
    for (int r : rois) {
        if (r < 0 || r >= int(p.stat.size())) return p.iscell.swap(before), err = "ROI index out of range", false;
        if ((p.iscell[size_t(2 * r)] > 0.5) != cell) p.iscell[size_t(2 * r)] = target, ++n;
    }
    if (n == 0) return true;
    if (!saveIscellImpl(p, err, hooks)) {
        p.iscell.swap(before);
        return false;
    }
    changed = n;
    return true;
}

bool applyMinSizeLabels(PlaneData& p, double minDiameterUm, double umX, double umY, int& changed, std::string& err,
                        const SaveIscellTestHooks* hooks) {
    changed = 0;
    if (p.iscell.size() != p.stat.size() * 2) return err = "Invalid cell labels shape", false;
    std::vector<double> before = p.iscell;
    const int n = markSmall(p.stat, p.iscell, minDiameterUm, umX, umY);
    if (n == 0) return true;
    if (!saveIscellImpl(p, err, hooks)) {
        p.iscell.swap(before);
        return false;
    }
    changed = n;
    return true;
}

template<class GetScore>
static bool applyScore(PlaneData& p, GetScore scoreAt, double threshold, std::string& err) {
    if (!neo2p::core::finiteBits(threshold) || !(threshold >= 0.0 && threshold <= 1.0) || p.iscell.size() != p.stat.size() * 2)
        return err = "Invalid score threshold or cell labels", false;
    std::vector<double> before = p.iscell;
    bool changed = false;
    for (size_t i = 0; i < p.stat.size(); ++i) {
        const double score = scoreAt(i);
        if (!neo2p::core::finiteBits(score)) continue;
        const double label = score >= threshold ? 1.0 : 0.0;
        if (p.iscell[2 * i] != label) p.iscell[2 * i] = label, changed = true;
    }
    if (!changed || saveIscell(p, err)) return true;
    p.iscell.swap(before);
    return false;
}

bool applyNeoProb(PlaneData& p, double threshold, std::string& err) {
    return applyScore(p, [&](size_t i) { return p.stat[i].neoProb; }, threshold, err);
}

bool applySomaScore(PlaneData& p, double threshold, std::string& err) {
    return applyScore(p, [&](size_t i) { return p.stat[i].somaScore; }, threshold, err);
}

bool applyCnnClassifier(PlaneData& p, double threshold, std::string& err) {
    const auto classifier = p.ops.find("classifier");
    if (classifier == p.ops.end() || *classifier != neo2p::kCnnClassifier)
        return err = "The plane has no neoSoma CNN 1.0 Light classifier scores", false;
    return applyScore(p, [&](size_t i) {
        return p.stat[i].manual ? std::numeric_limits<double>::quiet_NaN() : p.iscell[2 * i + 1];
    }, threshold, err);
}

bool saveTypes(PlaneData& p, std::string& err) {
    // Written beside it, then put in place (a review: a failed write left stat.json cut, the plane unreadable).
    const fs::path f = neo2p::ioPath(p.dir / L"stat.json",64);
    if(!neo2p::checkRunDirectory(p.dir,err)||!neo2p::checkRunFile(f,err))return false;
    neo2p::core::vproc::ExportLock lock;
    if(!lockRoiEdit(p,lock,err))return false;
    neo2p::core::vproc::ExportFile tmp;
    if (!tmp.create(f, err)) return false;
    if (!writeStatJson(tmp.path, p.stat, err)) return false;
    return tmp.publish(f, err);
}

bool setCellTypes(PlaneData& p, const std::vector<int>& rois, const std::string& type, std::string& err) {
    for (int i : rois) if (i < 0 || i >= int(p.stat.size())) return err = "ROI index out of range", false;
    if (rois.empty()) return true;
    std::vector<std::string> previous(rois.size(), type);
    for (size_t i = 0; i < rois.size(); ++i) p.stat[size_t(rois[i])].type.swap(previous[i]);
    try {
        if (saveTypes(p, err)) return true;
    } catch (const std::exception& e) {
        err = std::string("Cannot save ROI types: ") + e.what();
    }
    for (size_t i = rois.size(); i-- > 0;) p.stat[size_t(rois[i])].type.swap(previous[i]);
    return false;
}

namespace {
// MinGW's system_category::message() can return the Windows ANSI code
// page, not UTF-8. Keep file errors usable in the GUI and JSON curation
// report (in particular a sharing violation on a Japanese Windows PC).
static std::string roiEditError(const std::error_code& ec){
#ifdef _WIN32
    if(ec.category()==std::system_category()){
        wchar_t message[1024]{};
        DWORD n=FormatMessageW(FORMAT_MESSAGE_FROM_SYSTEM|FORMAT_MESSAGE_IGNORE_INSERTS,nullptr,
            DWORD(ec.value()),0,message,DWORD(sizeof(message)/sizeof(message[0])),nullptr);
        while(n&&(message[n-1]==L'\n'||message[n-1]==L'\r'||message[n-1]==L' '))--n;
        const int bytes=WideCharToMultiByte(CP_UTF8,0,message,int(n),nullptr,0,nullptr,nullptr);
        if(bytes>0){std::string s(size_t(bytes),'\0');WideCharToMultiByte(CP_UTF8,0,message,int(n),s.data(),bytes,nullptr,nullptr);return s;}
        return "Windows error "+std::to_string(ec.value());
    }
#endif
    return ec.message();
}
// Stage the complete ROI set and optional Junk / first-detection backups on
// the same volume. Old files are moved, never truncated. In particular a
// sharing violation on iscell.npy during reservation cannot leave any new
// ROI-count files published. If publication fails, reverse the moves.
struct RoiEditTransaction {
    struct Entry {fs::path name;bool staged=true,old=false,saved=false,published=false;};
    fs::path dir,root,stage,backup;
    std::vector<Entry> entries;
    bool retain=false;
    explicit RoiEditTransaction(const fs::path& p):dir(neo2p::ioPath(p,112)){}
    ~RoiEditTransaction(){if(!root.empty()&&!retain){std::error_code ec;neo2p::removeRunTree(root,ec);}}
    bool start(std::string& err){
        std::error_code ec;
        root=neo2p::createRunScratch(dir,".roi-edit-",96,ec);
        if(root.empty())return err="Cannot create ROI edit staging directory: "+roiEditError(ec),false;
        stage=root/"new";backup=root/"old";
        fs::create_directory(stage,ec);if(ec)return err="Cannot stage ROI edit: "+roiEditError(ec),false;
        fs::create_directory(backup,ec);if(ec)return err="Cannot stage ROI backup: "+roiEditError(ec),false;
        return true;
    }
    bool add(const fs::path& name,bool hasStage,bool directory,std::string& err){
        neo2p::RunEntry kind;
        if(!neo2p::inspectRunEntry(dir/name,kind,err))return false;
        if(kind!=neo2p::RunEntry::Missing&&kind!=(directory?neo2p::RunEntry::Directory:neo2p::RunEntry::File))
            return err="Unexpected ROI edit entry: "+(dir/name).u8string(),false;
        if(directory&&kind==neo2p::RunEntry::Directory&&!neo2p::checkRunTree(dir/name,err))return false;
        entries.push_back({name,hasStage,kind!=neo2p::RunEntry::Missing});
        return true;
    }
    bool rollback(std::string& err){
        retain=true; // preserve old files even if rollback itself throws
        bool ok=true;
        for(auto it=entries.rbegin();it!=entries.rend();++it){
            try{
            std::error_code ec;
            if(it->published){
                neo2p::renameRunEntry(dir/it->name,stage/it->name,ec);
                if(ec){ok=false;continue;}
                it->published=false;
            }
            if(it->saved){
                neo2p::renameRunEntry(backup/it->name,dir/it->name,ec);
                if(ec)ok=false;else it->saved=false;
            }
            }catch(...){ok=false;}
        }
        if(!ok)err+="; rollback incomplete; original files retained in "+backup.u8string();
        retain=!ok;
        return false;
    }
    bool publish(const RoiEditTestHooks* hooks,std::string& err){
        try{
            for(auto& e:entries)if(e.old){
                std::error_code ec;
                neo2p::renameRunEntry(dir/e.name,backup/e.name,ec);
                if(ec){err="Cannot reserve ROI edit entry "+(dir/e.name).u8string()+": "+roiEditError(ec);return rollback(err);}
                e.saved=true;
            }
            int published=0;
            for(auto& e:entries)if(e.staged){
                std::error_code ec;
                if(hooks&&hooks->failPublishAfter==published)ec=std::make_error_code(std::errc::io_error);
                else neo2p::renameRunEntry(stage/e.name,dir/e.name,ec);
                if(ec){err="Cannot publish ROI edit entry "+(dir/e.name).u8string()+": "+roiEditError(ec);return rollback(err);}
                e.published=true;++published;
            }
            return true;
        }catch(const std::exception& e){err=e.what();return rollback(err);}
    }
};
static bool copyRoiFile(const fs::path& src,const fs::path& dest,std::string& err){
    std::error_code ec;
    fs::copy_file(neo2p::ioPath(src),neo2p::ioPath(dest),fs::copy_options::none,ec);
    if(ec)return err="Cannot back up "+src.u8string()+": "+roiEditError(ec),false;
    return true;
}
// The rows of v (width values each) not in drop (sorted, no repeats) kept in order, in one pass (offsets as ptrdiff_t:
// long is 32 bits on Win64, and n x T traces pass 2^31 values) (taking
// thousands of ROIs to the junk was slow, each one erased on its own).
template <class V> static void dropRows(std::vector<V>& v, const std::vector<int>& drop, size_t width) {
    if (drop.empty() || !width) return;
    const size_t n = v.size() / width;
    size_t out = 0, d = 0;
    for (size_t i = 0; i < n; ++i) {
        if (d < drop.size() && size_t(drop[d]) == i) {
            ++d;
            continue;
        }
        if (out != i) std::move(v.begin() + std::ptrdiff_t(i * width), v.begin() + std::ptrdiff_t((i + 1) * width), v.begin() + std::ptrdiff_t(out * width));
        ++out;
    }
    v.erase(v.begin() + std::ptrdiff_t(out * width), v.end());
}
// The per-ROI diagnostics of a raw extraction (pipeline.cpp, --extract-raw): a row a ROI as F.npy, and not in PlaneData.
// They follow the ROIs an edit moves between the plane and its junk, so that row k stays ROI k in every file.
static const wchar_t* const kRoiRowFiles[]={L"F_weight_sq.npy",L"Fneu_weight_sq.npy",L"F_weight_mass.npy",L"Fneu_weight_mass.npy"};
// The rows an edit moves: which (sorted, no repeats) of the plane to the junk's end (toJunk), or of the junk to the
// plane's end; the ROIs the plane and the junk held before it.
struct RoiRowMove{bool toJunk=false;std::vector<int> which;size_t planeBefore=0,junkBefore=0;};
static bool saveRoiEdit(PlaneData& p,bool changeJunk,bool keepDetected,std::string& err,const RoiEditTestHooks* hooks=nullptr,
                        const RoiRowMove* move=nullptr,const std::atomic<bool>* cancel=nullptr){
    err.clear();
    try{
    const auto dir=neo2p::ioPath(p.dir,112);
    if(!neo2p::checkRunDirectory(dir,err))return false;
    neo2p::core::vproc::ExportLock lock;
    if(!lockRoiEdit(p,lock,err))return false;
    RoiEditTransaction tx(dir);
    if(!tx.start(err))return false;
    const auto& stage=tx.stage;
    const std::vector<fs::path> mainFiles={L"F.npy",L"Fneu.npy",L"spks.npy",L"stat.npy",L"stat.json",L"ops.json",L"iscell.npy"};
    for(const auto& f:mainFiles)if(!tx.add(f,true,false,err))return false;
    if(!neo2p::checkRunFile(dir/"ops.npy",err)||!neo2p::checkRunFile(dir/"iscell_classifier.npy",err))return false;
    // A suite2p project's plane (suite2p_project.h): its ops.npy is suite2p's and stays; its stat.npy keeps suite2p's entries.
    const bool s2pProject=neo2p::suite2p::imported(p.ops);
    const bool hasOps=!s2pProject&&neo2p::runPathExists(dir/"ops.npy");
    if(hasOps&&!tx.add("ops.npy",true,false,err))return false;
    if(!neo2p::runPathExists(dir/"iscell_classifier.npy")&&neo2p::runPathExists(dir/"iscell.npy")){
        if(!tx.add("iscell_classifier.npy",true,false,err)||!copyRoiFile(dir/"iscell.npy",stage/"iscell_classifier.npy",err))return false;
    }
    if(keepDetected){
        if(!neo2p::checkRunDirectory(dir/"detected",err))return false;
        if(!neo2p::runPathExists(dir/"detected")){
            std::error_code ec;fs::create_directory(stage/"detected",ec);
            if(ec)return err="Cannot stage detected backup: "+roiEditError(ec),false;
            for(const auto& f:mainFiles)if(neo2p::runPathExists(dir/f)&&!copyRoiFile(dir/f,stage/"detected"/f,err))return false;
            if(hasOps&&!copyRoiFile(dir/"ops.npy",stage/"detected"/"ops.npy",err))return false;
            for(const auto* f:kRoiRowFiles){
                neo2p::RunEntry kind;
                if(!neo2p::inspectRunEntry(dir/f,kind,err))return false;
                if(kind==neo2p::RunEntry::File&&!copyRoiFile(dir/f,stage/"detected"/f,err))return false;
            }
            if(!tx.add("detected",true,true,err))return false;
        }
    }
    bool junkByFile=false;
    if(changeJunk){
        if(!neo2p::checkRunTree(dir/"junk",err))return false;
        const bool hasJunk=neo2p::runPathExists(dir/"junk");
        if(!stageJunk(p,stage/"junk",err))return false;
        if(p.junk.stat.empty()||!hasJunk){
            if(!tx.add("junk",!p.junk.stat.empty(),true,err))return false;
        }else{
            // Retain unrelated existing entries in a nonempty Junk folder.
            junkByFile=true;
            std::error_code ec;fs::create_directory(tx.backup/"junk",ec);
            if(ec)return err="Cannot stage junk backup: "+roiEditError(ec),false;
            for(const auto* f:{L"F.npy",L"Fneu.npy",L"spks.npy",L"iscell.npy",L"stat.npy",L"stat.json",L"junk.json"})
                if(!tx.add(fs::path("junk")/f,true,false,err))return false;
        }
    }
    const int64_t n = int64_t(p.stat.size());
    if(p.iscell.size()!=size_t(n)*2||p.F.size()!=size_t(n)*p.T||p.Fneu.size()!=p.F.size()||p.spks.size()!=p.F.size())
        return err="Invalid ROI edit array shapes",false;
    if(move&&changeJunk&&!move->which.empty()){
        const size_t T=size_t(p.T);
        const int64_t nj=int64_t(p.junk.stat.size());
        for(const auto* name:kRoiRowFiles){
            const fs::path f=name;
            neo2p::RunEntry kind;
            if(!neo2p::inspectRunEntry(dir/f,kind,err))return false;
            if(kind!=neo2p::RunEntry::File)continue;  // (not a raw extraction's result)
            std::vector<int64_t> sh;
            std::vector<float> rows,junk;
            // A file that is not a row a ROI of this plane (one an earlier version's edit left as it was) is not touched.
            if(!readNpyAs(dir/f,"<f4",sh,rows)||sh!=std::vector<int64_t>{int64_t(move->planeBefore),int64_t(T)})continue;
            // The junk's rows: of a junk made without them (an earlier version's), not a number.
            neo2p::RunEntry junkKind;
            if(!neo2p::inspectRunEntry(dir/"junk"/f,junkKind,err))return false;
            if(junkKind==neo2p::RunEntry::Directory)return err="Unexpected ROI edit entry: "+(dir/"junk"/f).u8string(),false;
            if(junkKind!=neo2p::RunEntry::File||!readNpyAs(dir/"junk"/f,"<f4",sh,junk)||
               sh!=std::vector<int64_t>{int64_t(move->junkBefore),int64_t(T)})
                junk.assign(move->junkBefore*T,std::numeric_limits<float>::quiet_NaN());
            auto& from=move->toJunk?rows:junk;
            auto& to=move->toJunk?junk:rows;
            to.reserve(to.size()+move->which.size()*T);
            for(int i:move->which)
                to.insert(to.end(),from.begin()+std::ptrdiff_t(size_t(i)*T),from.begin()+std::ptrdiff_t(size_t(i+1)*T));
            dropRows(from,move->which,T);
            if(rows.size()!=size_t(n)*T||junk.size()!=size_t(nj)*T)return err="Invalid ROI edit diagnostic shapes",false;
            if(!writeNpy(stage/f,"<f4",{n,p.T},rows))return err="Cannot stage ROI arrays: "+dir.u8string(),false;
            if(!tx.add(f,true,false,err))return false;
            if(nj==0)continue;  // (no junk left: its folder goes whole)
            if(!writeNpy(stage/"junk"/f,"<f4",{nj,p.T},junk))return err="Cannot stage junk: "+dir.u8string(),false;
            if(junkByFile&&!tx.add(fs::path("junk")/f,true,false,err))return false;
        }
    }
    if (!writeNpy(stage / L"F.npy", "<f4", {n, p.T}, p.F) || !writeNpy(stage / L"Fneu.npy", "<f4", {n, p.T}, p.Fneu) ||
        !writeNpy(stage / L"spks.npy", "<f4", {n, p.T}, p.spks) || !writeStatNpy(stage / L"stat.npy", p.stat, err) ||
        !writeStatJson(stage / L"stat.json", p.stat, err)||!writeNpy(stage/L"iscell.npy","<f8",{n,2},p.iscell))
        return err.empty() ? (err = "Cannot stage ROI arrays: " + dir.u8string(), false) : false;
    auto ops=p.ops;
    ops["rois"] = n;
    ops["cells"] = 0;
    for (size_t i = 0; i + 1 < p.iscell.size(); i += 2)
        if (p.iscell[i] > 0.5) ops["cells"] = ops["cells"].get<int>() + 1;
    if(s2pProject){
        std::vector<std::string> planeFiles,junkFiles;
        if(!neo2p::suite2p::stageEdit(dir,stage,p.stat,changeJunk?&p.junk.stat:nullptr,ops,planeFiles,junkFiles,err))return false;
        for(const auto& f:planeFiles)if(!tx.add(fs::u8path(f),true,false,err))return false;
        if(junkByFile)for(const auto& f:neo2p::suite2p::rowTables()){
            const bool staged=std::find(junkFiles.begin(),junkFiles.end(),f)!=junkFiles.end();
            if((staged||neo2p::runPathExists(dir/"junk"/fs::u8path(f)))&&!tx.add(fs::path("junk")/fs::u8path(f),staged,false,err))return false;
        }
        std::vector<std::string> originals={"F.npy","Fneu.npy","spks.npy","stat.npy","iscell.npy"};
        originals.insert(originals.end(),planeFiles.begin(),planeFiles.end());
        if(!neo2p::suite2p::keepOriginals(dir,originals,err))return false;
    }
    std::ofstream out(stage/L"ops.json",std::ios::binary|std::ios::trunc);out<<ops.dump(1)<<"\n";out.close();
    if(!out)return err="Cannot stage ops.json",false;
    // Older results have no detection images from which to rebuild ops.npy.
    if(hasOps&&!writeOpsNpy(dir,ops,err,stage/L"ops.npy"))return false;
    // Staging a long recording can take time. Once publication starts it must finish as a unit.
    if(cancel&&*cancel)return err="Canceled",false;
    if(!tx.publish(hooks,err))return false;
    p.ops.swap(ops);
    return true;
    }catch(const std::exception& e){return err=std::string("Cannot save ROI edit: ")+e.what(),false;}
}

// Capture only the ROI and the surround needed by somaFeatures while reading its trace.
// The saved binned.npy is optional and can belong to another run after a history restore.
struct ManualSomaBins {
    struct Pixel { float sum = 0; int count = 0; };
    int bin = 1, nBins = 0, y0 = 0, x0 = 0, h = 0, w = 0;
    size_t pixels = 0, offset = 0;
    std::vector<Pixel> samples;
    std::vector<uint8_t> pending;

    ManualSomaBins(const PlaneData& p, const RoiStat& r, const DetectOptions& d, const json& prep) {
        // The registered trace source cannot reproduce detection-only filtering or another model.
        const auto& ops = p.ops;
        if (!ops.contains("soma_score_model") || ops["soma_score_model"] != soma_model::identifier ||
            !ops.contains("detect") || !ops["detect"].contains("diameter") || ops.value("denoise", false) ||
            prep.value("filters", json::object()).value("use_for_detection", false)) return;
        const int length = ops.value("bin", 0), nb = ops.value("nbinned", 0);
        int top, bottom, left, right;
        if (length <= 0 || nb < 2 || nb > p.T / length || !detectionCrop(p, top, bottom, left, right)) return;
        if (d.diameter[0] > 200 || d.diameter[1] > 200) return;
        const auto [ymin, ymax] = std::minmax_element(r.ypix.begin(), r.ypix.end());
        const auto [xmin, xmax] = std::minmax_element(r.xpix.begin(), r.xpix.end());
        if (*ymin < top || *ymax >= bottom || *xmin < left || *xmax >= right) return;
        const int dy = int(std::ceil(d.diameter[0])), dx = int(std::ceil(d.diameter[1]));
        y0 = std::max(top, *ymin - dy);
        x0 = std::max(left, *xmin - dx);
        h = std::min(bottom, *ymax + dy + 1) - y0;
        w = std::min(right, *xmax + dx + 1) - x0;
        pixels = size_t(h) * w;
        // A very large drawing must still be addable without allocating a second full-field movie.
        constexpr size_t budget = size_t(128) << 20;
        const size_t frames = size_t(nb) * length;
        if (frames >= budget || pixels > (budget - frames) / (sizeof(float) + sizeof(int)) / size_t(nb)) return;
        pending.assign(frames, 1);
        const auto skipped = ops.find("soma_excluded_frames");
        if (skipped != ops.end()) {
            if (!skipped->is_array()) return;
            for (const auto& t : *skipped) {
                if (!t.is_number_integer() || t < 0 || t >= frames) return;
                pending[t.get<size_t>()] = 0;
            }
        } else if (!ops.contains("frames_read") || ops["frames_read"] != p.T) {
            // Older runs can only establish the original frame set when every frame was read.
            return;
        }
        bin = length, nBins = nb;
    }

    // extractTraces assigns each complete bin to one worker, in frame order.
    void add(int t, const float* frame, int stride, Pixel* dst) {
        if (!pending[size_t(t)]) return;
        pending[size_t(t)] = 0;
        for (int y = 0; y < h; ++y) {
            const float* row = frame + size_t(y + y0) * stride + x0;
            for (int x = 0; x < w; ++x, ++dst)
                if (core::finiteBits(row[x])) dst->sum += row[x], ++dst->count;
        }
    }

    void score(RoiStat& r, const DetectOptions& d) const {
        // A previously available frame could not be read this time. Do not score a different movie.
        if (samples.empty() || std::find(pending.begin(), pending.end(), 1) != pending.end()) return;
        std::vector<float> movie(samples.size());
        std::vector<double> sum(pixels);
        std::vector<int> n(pixels);
        std::vector<float> mean(pixels), amplitude(pixels);
        std::vector<uint8_t> missing(pixels);
        for (size_t start = 0; start < movie.size(); start += pixels) {
            for (size_t j = 0; j < pixels; ++j) {
                const size_t i = start + j;
                if (samples[i].count) {
                    movie[i] = samples[i].sum / float(samples[i].count);
                    sum[j] += movie[i];
                    ++n[j];
                } else movie[i] = std::numeric_limits<float>::quiet_NaN();
            }
        }
        for (size_t j = 0; j < pixels; ++j) {
            missing[j] = n[j] == 0;
            if (n[j]) mean[j] = float(sum[j] / n[j]);
        }
        for (size_t k = 0; k < r.ypix.size(); ++k)
            if (missing[size_t(r.ypix[k] - y0) * w + r.xpix[k] - x0]) return;
        for (size_t start = 0; start < movie.size(); start += pixels)
            for (size_t j = 0; j < pixels; ++j)
                if (samples[start + j].count) amplitude[j] = std::max(amplitude[j], movie[start + j] - mean[j]);
        r.somaScore = somaPrediction(somaFeatures(r, movie, mean, amplitude, h, w, y0, x0, d.diameter[0], d.diameter[1], missing));
    }
};

// One pass even when the neoSoma crops together exceed the binning budget. In that case each worker keeps just one
// bin. Only the binned pixels go to a temporary file, never ROI rows. ExportFile removes it on every exit.
bool addedTraces(const PlaneData& p, const Masks& masks, const Source& src, int plane, const std::vector<uint8_t>& valid,
                 const DetectOptions& dop, std::vector<RoiStat>& rois, uint64_t budget, std::vector<float>& F, std::vector<float>& Fneu,
                 std::string& err, const std::atomic<bool>& cancel, Progress* progress) {
    using Pixel = ManualSomaBins::Pixel;
    const auto prep = p.ops.value("preprocessing", json::object());
    std::vector<ManualSomaBins> bins;
    bins.reserve(rois.size());
    size_t pixels = 0;
    int group = 1, nb = 0;
    for (const auto& roi : rois) {
        auto& b = bins.emplace_back(p, roi, dop, prep);
        if (!b.nBins) continue;  // unavailable for this ROI
        group = b.bin, nb = b.nBins;  // same run, same bins
        b.offset = pixels;
        pixels += b.pixels;
    }
    const bool spill = nb && pixels > budget / sizeof(Pixel) / nb;
    neo2p::core::vproc::ExportFile scratch;
    std::fstream file;
    std::mutex mutex;
    std::atomic<bool> failed{false}, readAny{false};
    int threads = 0;
    if (spill) {
        std::error_code ec;
        const auto dir = neo2p::core::localcache::tempDir(ec);
        if (ec || dir.empty()) return err = "No temporary folder for neoSoma bins", false;
        if (!scratch.create(dir / "binned", err)) return false;
        file.open(scratch.path, std::ios::in | std::ios::out | std::ios::binary);
        if (!file) return err = "Cannot open temporary neoSoma bins", false;
        threads = neo2p::boundedBinningSlots(std::max(1, int(std::thread::hardware_concurrency())), nb, pixels * sizeof(Pixel), budget);
    } else {
        for (auto& b : bins) b.samples.resize(b.pixels * b.nBins);
    }
    if (progress) progress->set("Traces (added ROI)", p.T);
    const std::vector<int> which = {plane};
    auto frame = [&](int t, float* buf) {
        if (progress) ++progress->done;
        if (cancel || failed) return false;
        const bool read = (valid.empty() || valid[t]) && src.read(t, which, {buf}, {}, true);
        if (read && !readAny) readAny = true;
        if (t >= nb * group) return read;
        const size_t bin = size_t(t / group);
        NEO2P_THREAD_LOCAL(std::vector<Pixel>, row);
        if (spill && t % group == 0) row.assign(pixels, Pixel{});
        if (read) for (auto& b : bins)
            if (b.nBins) b.add(t, buf, p.W, spill ? row.data() + b.offset : b.samples.data() + bin * b.pixels);
        // The first or last frame of a bin may itself be missing.
        if (spill && t % group == group - 1) {
            std::lock_guard<std::mutex> lock(mutex);
            file.seekp(std::streamoff(bin * pixels * sizeof(Pixel)));
            if (!file.write(reinterpret_cast<const char*>(row.data()), std::streamsize(pixels * sizeof(Pixel)))) failed = true;
        }
        return read;
    };
    extractTraces(masks, p.T, size_t(p.W) * p.H, frame, threads, F, Fneu, true, group);
    if (cancel) return err = "Canceled", false;
    if (spill && (failed || !file.flush())) return err = "Cannot write temporary neoSoma bins", false;
    if (!readAny) return err = "Could not read any frames for the added ROIs", false;
    for (size_t i = 0; i < bins.size(); ++i) {
        if (cancel) return err = "Canceled", false;
        auto& b = bins[i];
        if (!b.nBins) continue;
        if (spill) {
            b.samples.resize(b.pixels * nb);
            for (int j = 0; j < nb; ++j) {
                file.seekg(std::streamoff((size_t(j) * pixels + b.offset) * sizeof(Pixel)));
                if (!file.read(reinterpret_cast<char*>(b.samples.data() + size_t(j) * b.pixels), std::streamsize(b.pixels * sizeof(Pixel))))
                    return err = "Cannot read temporary neoSoma bins", false;
            }
        }
        b.score(rois[i], dop);
        std::vector<Pixel>().swap(b.samples);
    }
    return true;
}
} // namespace

bool saveAll(PlaneData& p, std::string& err) {
    return saveRoiEdit(p,false,false,err);
}

bool canAddRois(const PlaneData& p, std::string& err) {
    if(p.ops.contains("raw_extraction")||neo2p::preprocess::signalFiltered(p.ops.value("preprocessing",json::object())))
        return err="ROI re-extraction needs the same experimental preprocessing; rerun the raw processing",false;
    return true;
}

bool addRoi(PlaneData& p, RoiStat roi, const Source& src, int plane, std::string& err, const std::atomic<bool>& cancel, Progress* progress,const RoiEditTestHooks* hooks) {
    std::vector<RoiStat> one;
    one.push_back(std::move(roi));
    return addRois(p, std::move(one), src, plane, err, cancel, progress, hooks);
}

bool addRois(PlaneData& p, std::vector<RoiStat> rois, const Source& src, int plane, std::string& err, const std::atomic<bool>& cancel, Progress* progress,const RoiEditTestHooks* hooks) {
    // The viewer still supplies a legacy source. Never extract a newly added ROI
    // from different signal coordinates or filter settings than the original run.
    const auto prep=p.ops.value("preprocessing",json::object());
    // A scan-corrected or aligned result's frames only from its Run chain replayed (s2pview::prepareResultSource
    //). Raw-coordinate extraction and filtered signals are not replayed.
    const bool replayed=!src.replayedRun.empty()&&src.replayedRun==p.ops.value("run_id",std::string());
    const bool chain=!prep.value("scan_fingerprint",std::string()).empty()||!prep.value("align_file",std::string()).empty()||
                     !prep.value("align_reference",std::string()).empty();
    if(!canAddRois(p,err))return false;
    if(chain&&!replayed)
        return err="ROI re-extraction needs the same experimental preprocessing; rerun the raw processing",false;
    if (rois.empty()) return err = "No ROIs", false;
    if (p.W <= 0 || p.H <= 0 || p.T <= 0 || p.W != src.W || p.H != src.H || p.T != src.T ||
        plane < 0 || (!src.planes.empty() && size_t(plane) >= src.planes.size()))
        return err = "Recording geometry or frame count differs from result", false;
    for (RoiStat& roi : rois) {
        if (roi.ypix.empty()) return err = "No pixels", false;
        if (roi.ypix.size() != roi.xpix.size() || roi.ypix.size() != roi.lam.size())
            return err = "Inconsistent manual ROI pixels or weights", false;
        // As in detection, put med on an actual mask pixel, even for a concave drawing.
        const double my = math::median(roi.ypix), mx = math::median(roi.xpix);
        double best = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < roi.ypix.size(); ++i) {
            const int y = roi.ypix[i], x = roi.xpix[i];
            if (y < 0 || y >= p.H || x < 0 || x >= p.W) return err = "Manual ROI outside image", false;
            const double distance = (y - my) * (y - my) + (x - mx) * (x - mx);
            if (distance < best) best = distance, roi.med[0] = y, roi.med[1] = x;
        }
        roi.residualScore = roi.cnnScore = roi.somaScore = roi.somaMotionR2 = std::numeric_limits<double>::quiet_NaN();
        roi.detectedBy.clear();  // (drawn by hand, whatever it was copied from)
        roi.residualCenter = {};
        roi.somaDiameterOffset = 0;
        roi.somaOutlineExtra.clear();
        roi.manual = true;
    }
    std::vector<uint8_t> valid;
    if(p.ops.value("validity_mask",std::string())=="Valid.npy"){
        std::vector<int64_t> shape;
        if(!neo2p::readNpyAs(p.dir/"Valid.npy","|u1",shape,valid)||shape!=std::vector<int64_t>{p.T})
            return err="Missing or invalid DeepCAD Valid.npy; rerun extraction",false;
    }
    DetectOptions dop;
    if (p.ops.contains("detect")) {
        const json& d = p.ops["detect"];
        if (d.contains("diameter")) {
            const auto& diam = d["diameter"];
            if (!diam.is_array() || diam.size() != 2 || !diam[0].is_number() || !diam[1].is_number())
                return err = "Invalid ROI diameter", false;
            for (int k = 0; k < 2; ++k) {
                dop.diameter[k] = diam[k].get<double>();
                if (!core::finiteBits(dop.diameter[k]) || dop.diameter[k] <= 0) return err = "Invalid ROI diameter", false;
            }
        }
    }
    dop.somaCrop = false, dop.maxOverlap = 1, dop.npixNormMin = -1e30, dop.npixNormMax = 1e30;
    ExtractOptions eo = extractFrom(p.ops.value("extract", json::object()));
    eo.threads = 0;
    double umY = 1, umX = 1;
    if (p.ops.contains("um_per_px") && p.ops["um_per_px"].is_array() && p.ops["um_per_px"].size() == 2)
        umY = p.ops["um_per_px"][0].get<double>(), umX = p.ops["um_per_px"][1].get<double>();
    // Each in turn among the ROIs there and those before it, so that several added at once are as added one by one: a
    // ROI's neuropil leaves out the pixels of the ones before it, not of the ones after it.
    std::vector<RoiStat> all = p.stat;
    all.reserve(all.size() + rois.size());
    Masks added;
    if (progress) progress->set("Masks (added ROI)", int(rois.size()));
    for (RoiStat& roi : rois) {
        if (cancel) return err = "Canceled", false;
        // Its statistics as roi_stats makes them among the others (none dropped), the others left as they were.
        all.push_back(roi);
        roiStats(all, p.H, p.W, dop);
        roi = all.back();
        roi.manual = true;
        std::vector<RoiStat> one = {roi};
        shapeStats(one, umY, umX, true);
        roi.roughness = one[0].roughness, roi.solidity = one[0].solidity;
        // Its masks among every ROI's (its neuropil leaves their pixels out), its traces from the recording.
        Masks m;
        createMasks(all, p.H, p.W, eo, m);
        added.cell.push_back(std::move(m.cell.back())), added.neuropil.push_back(std::move(m.neuropil.back())), added.lam.push_back(std::move(m.lam.back()));
        if (progress) ++progress->done;
    }
    const uint64_t budget = hooks && hooks->somaBinBytes ? hooks->somaBinBytes : neo2p::binningMemoryBudget();
    std::vector<float> F, Fneu;
    if (!addedTraces(p, added, src, plane, valid, dop, rois, budget, F, Fneu, err, cancel, progress)) return false;
    auto spks = deconvolveTraces(F, Fneu, p.T, eo, rois);
    // Preserve the human Cell call, even if the original classifier would reject the ROI.
    // A saved path alone cannot identify the exact weights of an external classifier.
    std::vector<double> probability(rois.size(), std::numeric_limits<double>::quiet_NaN());
    const auto classifier = p.ops.find("classifier");
    if (classifier != p.ops.end() && *classifier == kSomaClassifier)
        for (size_t k = 0; k < rois.size(); ++k) probability[k] = rois[k].somaScore;
    else if (classifier != p.ops.end() && *classifier == kBuiltinClassifier) {
        Classifier cls;
        if (!cls.load(kBuiltinClassifier, err, false)) return false;
        const auto labels = cls.run(rois);
        for (size_t k = 0; k < rois.size(); ++k) probability[k] = labels[2 * k + 1];
    }
    if (cancel) return err = "Canceled", false;
    auto candidate=p;
    candidate.stat.insert(candidate.stat.end(), rois.begin(), rois.end());
    for(auto& r:candidate.stat)r.advancedImageMeasured=false;
    candidate.F.insert(candidate.F.end(), F.begin(), F.end());
    candidate.Fneu.insert(candidate.Fneu.end(), Fneu.begin(), Fneu.end());
    candidate.spks.insert(candidate.spks.end(), spks.begin(), spks.end());
    for (double v : probability) candidate.iscell.push_back(1), candidate.iscell.push_back(v);
    if(!saveRoiEdit(candidate,false,false,err,hooks,nullptr,&cancel))return false;
    p=std::move(candidate);return true;
}

ProjectMovie::ProjectMovie(const PlaneData& p)
    : dir(p.dir), W(p.W), H(p.H), T(p.T), fs(p.fs), imported(neo2p::suite2p::imported(p.ops)) {}

bool projectSource(const ProjectMovie& p, int plane, Source& src, std::string& err) {
    src = {};
    if (!p.imported || plane < 0 || p.W <= 0 || p.H <= 0 || p.T <= 0) return err = "Not a suite2p project's plane", false;
    const fs::path bin = neo2p::ioPath(p.dir / L"data.bin", 48);
    std::error_code ec;
    const auto size = fs::file_size(bin, ec);
    if (ec) return err = "No data.bin (suite2p's registered movie) in " + p.dir.u8string() + ": ROIs cannot be added", false;
    const size_t px = size_t(p.W) * p.H;
    if (size != uintmax_t(px) * uintmax_t(p.T) * 2)
        return err = "data.bin is not " + std::to_string(p.T) + " frames of " + std::to_string(p.W) + " x " + std::to_string(p.H) + ": " + bin.u8string(), false;
    src.W = p.W, src.H = p.H, src.T = p.T, src.fs = p.fs, src.fsFrom = "suite2p";
    src.planes.resize(size_t(plane) + 1);
    for (size_t k = 0; k < src.planes.size(); ++k) src.planes[k].name = "plane" + std::to_string(k);
    const int T = p.T;
    src.frame = [bin, px, T, plane](int t, const std::vector<int>& which, const std::vector<float*>& out) {
        if (t < 0 || t >= T || which.size() != out.size()) return false;
        std::vector<int16_t> raw(px);
        for (size_t i = 0; i < which.size(); ++i) {
            if (which[i] != plane) return false;
            std::ifstream f(bin, std::ios::binary);
            f.seekg(std::streamoff(t) * std::streamoff(px) * 2);
            if (!f.read(reinterpret_cast<char*>(raw.data()), std::streamsize(px) * 2)) return false;
            for (size_t j = 0; j < px; ++j) out[i][j] = float(raw[j]);
        }
        return true;
    };
    return true;
}

double cellDiameterUm(const PlaneData& p, double ux, double uy, int& cells) {
    std::vector<double> d;
    for (size_t i = 0; i < p.stat.size(); ++i)
        if (2 * i < p.iscell.size() && p.iscell[2 * i] > 0.5) d.push_back(roiDiameterUm(p.stat[i], ux, uy));
    cells = int(d.size());
    if (d.empty()) return 0;
    std::sort(d.begin(), d.end());
    return d[d.size() / 2];
}

namespace {
struct Moments {
    size_t count = 0;
    double mean = 0, m2 = 0;
    void add(double value) {
        const double delta = value - mean;
        mean += delta / double(++count);
        m2 += delta * (value - mean);
    }
    double sd() const { return count ? std::sqrt(std::max(0.0, m2 / double(count))) : 0.0; }
};

std::pair<double, double> robustCenter(std::vector<double> values, double madFactor) {
    const auto median = [](std::vector<double>& v) {
        auto middle = v.begin() + v.size() / 2;
        std::nth_element(v.begin(), middle, v.end());
        return v.size() % 2 ? *middle : 0.5 * (*std::max_element(v.begin(), middle) + *middle);
    };
    const double center = median(values);
    Moments moments;
    for (double& v : values) {
        moments.add(v);
        v = std::abs(v - center);
    }
    const double mad = madFactor * median(values), sd = moments.sd();
    return {center, mad > 1e-3 * sd ? mad : sd};
}

bool standardize(std::vector<double>& values, bool imputeMissing) {
    Moments moments;
    for (double v : values)
        if (neo2p::core::finiteBits(v)) moments.add(v);
    double sd = moments.sd();
    if (imputeMissing && !values.empty()) sd *= std::sqrt(double(moments.count) / values.size());
    const bool varies = sd > 1e-12 && neo2p::core::finiteBits(sd);
    for (double& v : values) {
        if (neo2p::core::finiteBits(v)) v = varies ? (v - moments.mean) / sd : 0;
        else if (imputeMissing) v = 0;
    }
    return varies;
}

bool normalizeFeature(std::vector<double>& values, curation::Transform transform, bool imputeMissing) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> finite;
    finite.reserve(values.size());
    for (double& v : values) {
        if (!neo2p::core::finiteBits(v)) continue;
        if (transform == curation::Transform::Log) v = v > 0 ? std::log(v) : nan;
        if (neo2p::core::finiteBits(v)) finite.push_back(v);
    }
    if (finite.empty()) return false;
    if (transform == curation::Transform::AsinhScaled) {
        const auto centerScale = robustCenter(finite, 1.0);
        const auto scaled = [&](double v) {
            return centerScale.second > 0 ? std::asinh((v - centerScale.first) / centerScale.second) : 0.0;
        };
        for (double& v : values)
            if (neo2p::core::finiteBits(v)) v = scaled(v);
        for (double& v : finite) v = scaled(v);
    }
    const auto [center, scale] = robustCenter(finite, 1.4826);
    for (double& v : values)
        if (neo2p::core::finiteBits(v)) v = scale > 0 ? std::clamp((v - center) / scale, -5.0, 5.0) : 0.0;
    return standardize(values, imputeMissing);
}

std::vector<double> featureValues(const std::vector<RoiStat>& stat, curation::Column column) {
    std::vector<double> values(stat.size());
    const std::vector<double> noLabels;  // Feature columns only contain fields of RoiStat.
    for (size_t i = 0; i < stat.size(); ++i) values[i] = curation::value(stat, noLabels, int(i), column);
    return values;
}
}  // namespace

std::vector<std::vector<double>> curation::scatterFeatures(const std::vector<RoiStat>& stat, FeatureMask mask) {
    return scatterFeatures(std::vector<const std::vector<RoiStat>*>{&stat}, mask);
}

std::vector<std::vector<double>> curation::scatterFeatures(const std::vector<const std::vector<RoiStat>*>& planes, FeatureMask mask) {
    std::vector<std::vector<double>> scores;
    for (const Feature& f : features) {
        if (!(mask & featureBit(f.column))) continue;
        std::vector<double> values;
        for (const auto* stat : planes) {
            const auto more = featureValues(*stat, f.column);
            values.insert(values.end(), more.begin(), more.end());
        }
        if (normalizeFeature(values, f.transform, true)) scores.push_back(std::move(values));
    }
    return scores;
}

bool curation::scatterPca(const std::vector<std::vector<double>>& scores, std::vector<double>& x, std::vector<double>& y,
                          double (&variancePercent)[2]) {
    x.clear(), y.clear();
    variancePercent[0] = variancePercent[1] = 0;
    if (scores.size() < 2 || scores.front().empty()) return false;
    const int d = int(scores.size());
    const size_t n = scores.front().size();
    std::vector<double> cov(size_t(d) * d), vectors(size_t(d) * 2);
    double eigenvalues[2] = {}, total = 0;
    for (int a = 0; a < d; ++a) {
        for (int b = a; b < d; ++b) {
            double sum = 0;
            for (size_t i = 0; i < n; ++i) sum += scores[size_t(a)][i] * scores[size_t(b)][i];
            cov[size_t(a) * d + b] = cov[size_t(b) * d + a] = sum / double(n);
        }
        total += cov[size_t(a) * d + a];
    }
    if (neo2p::la::topEigen(cov.data(), d, 2, vectors.data(), eigenvalues) != 2) return false;
    x.assign(n, 0), y.assign(n, 0);
    for (int a = 0; a < d; ++a)
        for (size_t i = 0; i < n; ++i) {
            x[i] += vectors[size_t(a) * 2 + 1] * scores[size_t(a)][i];
            y[i] += vectors[size_t(a) * 2] * scores[size_t(a)][i];
        }
    if (total > 0) {
        variancePercent[0] = 100 * eigenvalues[1] / total;
        variancePercent[1] = 100 * eigenvalues[0] / total;
    }
    return true;
}

std::vector<double> neoProbReviewScores(const std::vector<RoiStat>& stat) {
    auto groupMedian = [&](curation::FeatureGroup group) {
        std::vector<std::vector<double>> ranks;
        for (const auto& f : curation::features) {
            if (!f.core || f.group != group) continue;
            auto values = featureValues(stat, f.column);
            std::vector<double> finite;
            finite.reserve(values.size());
            for (double& v : values) {
                if (!neo2p::core::finiteBits(v)) continue;
                if (f.column == curation::Compact) v = -v;
                finite.push_back(v);
            }
            std::sort(finite.begin(), finite.end());
            for (double& v : values) {
                if (finite.size() < 2 || !neo2p::core::finiteBits(v)) {
                    v = 0.5;
                    continue;
                }
                const auto bounds = std::equal_range(finite.begin(), finite.end(), v);
                v = ((bounds.first - finite.begin()) + (bounds.second - finite.begin())) / (2.0 * finite.size());
            }
            ranks.push_back(std::move(values));
        }
        std::vector<double> result(stat.size()), votes(ranks.size());
        for (size_t i = 0; i < stat.size(); ++i) {
            for (size_t j = 0; j < ranks.size(); ++j) votes[j] = ranks[j][i];
            std::sort(votes.begin(), votes.end());
            result[i] = (votes[(votes.size() - 1) / 2] + votes[votes.size() / 2]) * 0.5;
        }
        return result;
    };
    auto scores = groupMedian(curation::FeatureGroup::Structure);
    const auto function = groupMedian(curation::FeatureGroup::Function);
    for (size_t i = 0; i < stat.size(); ++i) scores[i] = 0.75 * scores[i] + 0.25 * function[i];
    return scores;
}

const std::vector<std::string>& neoProbClassifierKeys() {
    static const std::vector<std::string> keys = {"skew", "compact", "npix_norm", "snr", "solidity", "peak_z", "spks_max_z",
                                                  "max_f_excess_z", "vcorr_ring", "max_proj_ring", "img_corr"};
    return keys;
}

void computeNeoProb(PlaneData& p, const neo2p::Classifier* richClassifier) {
    if (p.stat.empty()) return;
    if (std::any_of(p.stat.begin(), p.stat.end(), [](const auto& s) { return neo2p::core::finiteBits(s.somaScore); })) {
        const auto review = neoProbReviewScores(p.stat);
        for (size_t i = 0; i < p.stat.size(); ++i) p.stat[i].somaReview = review[i];
    }
    if (richClassifier) {
        const std::vector<double> labels = richClassifier->run(p.stat);
        for (size_t i = 0; i < p.stat.size(); ++i) p.stat[i].neoProb = labels[2 * i + 1];
        return;
    }
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const auto groupScores = [&](curation::FeatureGroup group) {
        std::vector<double> sums(p.stat.size(), 0.0);
        std::vector<int> counts(p.stat.size(), 0);
        std::vector<uint8_t> seen(p.stat.size(), 0);  // a value of the group there, informative or not
        for (const curation::Feature& f : curation::features) {
            if (!f.core || f.group != group) continue;
            auto values = featureValues(p.stat, f.column);
            // A measure that is the same for every ROI (or has one value only) says nothing: not in the mean, so that it
            // does not pull every ROI's toward 0 (review 2026-11-30); a ROI with only such values scores 0 (no evidence)
            const bool informative = normalizeFeature(values, f.transform, false);
            const double direction = f.column == curation::Compact ? -1.0 : 1.0;
            for (size_t i = 0; i < sums.size(); ++i) {
                if (!neo2p::core::finiteBits(values[i])) continue;
                seen[i] = 1;
                if (!informative) continue;
                sums[i] += direction * values[i];
                ++counts[i];
            }
        }
        for (size_t i = 0; i < sums.size(); ++i) sums[i] = counts[i] ? sums[i] / counts[i] : seen[i] ? 0.0 : nan;
        standardize(sums, false);
        return sums;
    };
    const auto fn = groupScores(curation::FeatureGroup::Function);
    const auto st = groupScores(curation::FeatureGroup::Structure);
    for (size_t i = 0; i < p.stat.size(); ++i) {
        const double z = neo2p::core::finiteBits(fn[i]) && neo2p::core::finiteBits(st[i]) ? 0.5 * (fn[i] + st[i]) : neo2p::core::finiteBits(fn[i]) ? fn[i] : st[i];
        p.stat[i].neoProb = neo2p::core::finiteBits(z) ? 1.0 / (1.0 + std::exp(-1.5 * z)) : nan;
    }
}

namespace {
// Display-only evidence. Neither knownStat nor either classifier consumes these fields.
void advancedRoiMeasures(const PlaneData& p, std::vector<RoiStat>& output, neo2p::core::motion::ThreadPool& pool,
                         const std::atomic<bool>* cancel) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const auto finite = [](double v) { return neo2p::core::finiteBits(v); };
    const size_t pixels = size_t(std::max(0,p.W))*size_t(std::max(0,p.H));
    const auto available = [&](const std::vector<float>& image) {
        return pixels && image.size()==pixels && std::any_of(image.begin(),image.end(),[&](float v){return finite(v)&&v!=0;});
    };
    const bool meanAvailable = pixels && !p.meanImgMissing && p.meanImg.size()==pixels;
    const auto* meanCorr = available(p.meanImgE) ? &p.meanImgE : meanAvailable ? &p.meanImg : nullptr;
    const auto* actCorr = available(p.maxProj) ? &p.maxProj : available(p.vcorr) ? &p.vcorr : nullptr;
    std::vector<uint8_t> occupied(pixels,0);
    for (const auto& s:p.stat)
        for (size_t k=0;k<std::min(s.xpix.size(),s.ypix.size());++k) {
            const int x=s.xpix[k],y=s.ypix[k];
            if (x>=0&&y>=0&&x<p.W&&y<p.H) occupied[size_t(y)*p.W+x]=1;
        }
    const double tau=p.ops.is_object()?p.ops.value("tau",0.0):0.0, fs=p.fs;
    double coefficient=.7;
    if(p.ops.contains("extract")&&p.ops["extract"].is_object())coefficient=p.ops["extract"].value("neucoeff",.7);
    const bool timed=finite(fs)&&fs>0, decay=timed&&finite(tau)&&tau>0&&finite(tau*fs);
    double dy=nan,dx=nan;
    const auto pair = [&](const char* key,double& y,double& x) {
        if(p.ops.contains(key)&&p.ops[key].is_array()&&p.ops[key].size()==2&&p.ops[key][0].is_number()&&p.ops[key][1].is_number())
            y=p.ops[key][0].get<double>(),x=p.ops[key][1].get<double>();
    };
    pair("diameter",dy,dx);
    if((!finite(dy)||!finite(dx))&&p.ops.contains("detect")&&p.ops["detect"].contains("diameter")) {
        const auto& d=p.ops["detect"]["diameter"];
        if(d.is_array()&&d.size()==2&&d[0].is_number()&&d[1].is_number())dy=d[0].get<double>(),dx=d[1].get<double>();
    }
    const bool diameterKnown=finite(dy)&&finite(dx)&&dy>0&&dx>0;
    struct Pairs {
        int n=0;double mx=0,my=0,xx=0,yy=0,xy=0;
        void add(double x,double y) {
            const double a=x-mx,b=y-my;++n;mx+=a/n;my+=b/n;xx+=a*(x-mx);yy+=b*(y-my);xy+=a*(y-my);
        }
        double correlation() const {return n>=3&&xx>0&&yy>0?std::clamp(xy/std::sqrt(xx*yy),-1.0,1.0):std::numeric_limits<double>::quiet_NaN();}
    };
    const int workers=std::min<int>(int(p.stat.size()),std::max(1,pool.size()));
    pool.run(workers,[&](int worker) {
        std::vector<double> work,ring,trace,residual,differences,weights;
        std::vector<size_t> indices;
        const auto median = [&](std::vector<double>& v) {
            if(v.empty())return nan;
            const size_t k=v.size()/2;std::nth_element(v.begin(),v.begin()+k,v.end());
            return v.size()%2?v[k]:.5*(v[k]+*std::max_element(v.begin(),v.begin()+k));
        };
        const auto centerNoise = [&](const std::vector<double>& v) {
            work.clear();for(double x:v)if(finite(x))work.push_back(x);
            const double center=median(work);
            differences.clear();
            for(size_t t=1;t<v.size();++t)if(finite(v[t])&&finite(v[t-1]))differences.push_back(v[t]-v[t-1]);
            work=differences;const double md=median(work);
            for(double& x:work)x=std::abs(x-md);
            return std::pair<double,double>{center,median(work)/(.6744897501960817*std::sqrt(2.0))};
        };
        for(int i=worker;i<int(p.stat.size());i+=workers) {
            if(cancel&&cancel->load())return;
            auto& s=output[size_t(i)];
            if(s.advancedMeasured&&s.advancedImageMeasured)continue;
            const bool tracesCached=s.advancedMeasured;
            s.advancedMeasured=true;
            s.advancedImageMeasured=true;
            s.meanRingZ=s.coreShell=s.angularSupport=s.imgCorrMean=s.imgCorrAct=s.lamEffFrac=s.diamRatio=nan;
            if(!tracesCached)s.timeAsym=s.tauMatchZ=s.secondPeakZ=s.neuRegPeakZ=s.neuSlope=nan;
            indices.clear();double cx=0,cy=0,sl=0,sll=0;
            int xmin=p.W,ymin=p.H,xmax=-1,ymax=-1;
            bool lam=s.lam.size()==s.xpix.size()&&s.ypix.size()==s.xpix.size();
            for(size_t k=0;k<std::min(s.xpix.size(),s.ypix.size());++k) {
                const int x=s.xpix[k],y=s.ypix[k];
                if(x<0||y<0||x>=p.W||y>=p.H)continue;
                indices.push_back(k);cx+=x;cy+=y;xmin=std::min(xmin,x);xmax=std::max(xmax,x);ymin=std::min(ymin,y);ymax=std::max(ymax,y);
                if(lam) {const double l=s.lam[k];if(!finite(l)||l<0)lam=false;else sl+=l,sll+=l*l;}
            }
            if(!indices.empty()) {
                const double count=double(indices.size());cx/=count;cy/=count;
                if(lam&&sll>0)s.lamEffFrac=sl*sl/(count*sll);
                if(diameterKnown)s.diamRatio=2*std::sqrt(count/3.14159265358979323846)/std::sqrt(dy*dx);
                const int x0=std::max(0,xmin-3),y0=std::max(0,ymin-3),x1=std::min(p.W-1,xmax+3),y1=std::min(p.H-1,ymax+3);
                const int width=x1-x0+1,height=y1-y0+1;
                weights.assign(size_t(width)*height,0);
                if(lam)for(size_t k:indices)weights[size_t(s.ypix[k]-y0)*width+s.xpix[k]-x0]=s.lam[k];
                Pairs corrMean,corrAct;ring.clear();
                for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x) {
                    const size_t j=size_t(y)*p.W+x;
                    const double l=weights[size_t(y-y0)*width+x-x0];
                    if(lam&&meanCorr&&finite((*meanCorr)[j]))corrMean.add(l,(*meanCorr)[j]);
                    if(lam&&actCorr&&finite((*actCorr)[j]))corrAct.add(l,(*actCorr)[j]);
                    if(meanAvailable&&!occupied[j]&&(x<xmin||x>xmax||y<ymin||y>ymax)&&finite(p.meanImg[j]))ring.push_back(p.meanImg[j]);
                }
                s.imgCorrMean=corrMean.correlation();s.imgCorrAct=corrAct.correlation();
                if(meanAvailable&&ring.size()>=8) {
                    const double bg=median(ring),eps=1e-6*std::max(1.0,std::abs(bg));
                    for(double& v:ring)v=std::abs(v-bg);
                    const double mad=median(ring);
                    if(mad>0&&finite(s.meanIntensity))s.meanRingZ=(s.meanIntensity-bg)/(1.4826*mad);
                    // Equal-area radius and uniform pixel centroid; inspect the image inside the circle, including a dark nucleus.
                    const double radius=std::sqrt(count/3.14159265358979323846),r2=radius*radius;
                    const bool fullCircle=cx-radius>=0&&cy-radius>=0&&cx+radius<=p.W-1&&cy+radius<=p.H-1;
                    double core=0,shell=0;int nc=0,ns=0,support[8]={},sampled[8]={};
                    const int ax0=std::max(0,int(std::floor(cx-radius))),ay0=std::max(0,int(std::floor(cy-radius)));
                    const int ax1=std::min(p.W-1,int(std::ceil(cx+radius))),ay1=std::min(p.H-1,int(std::ceil(cy+radius)));
                    for(int y=ay0;y<=ay1;++y)for(int x=ax0;x<=ax1;++x) {
                        const double v=p.meanImg[size_t(y)*p.W+x],rx=x-cx,ry=y-cy,rr=rx*rx+ry*ry;
                        if(!finite(v))continue;
                        if(rr<=.35*.35*r2)core+=v,++nc;
                        if(rr>=.45*.45*r2&&rr<=r2) {
                            shell+=v;++ns;
                            int sector=int(std::floor((std::atan2(ry,rx)+3.14159265358979323846)*4/3.14159265358979323846))%8;
                            ++sampled[sector];if(v>bg+std::max(1.4826*mad,eps))++support[sector];
                        }
                    }
                    // A shell indistinguishable from ring noise cannot support a core/shell ratio.
                    if(fullCircle&&nc&&ns&&shell/ns-bg>eps&&shell/ns-bg>=1.4826*mad)
                        s.coreShell=(shell/ns-core/nc)/(shell/ns-bg);
                    if(fullCircle&&std::all_of(std::begin(sampled),std::end(sampled),[](int v){return v>0;})) {
                        int directions=0;for(int d=0;d<8;++d)directions+=double(support[d])/sampled[d]>=.3;
                        s.angularSupport=double(directions)/8;
                    }
                }
            }
            if(tracesCached)continue;
            const int T=p.T;
            if(T<8||p.F.size()<p.stat.size()*size_t(T)||p.Fneu.size()<p.stat.size()*size_t(T))continue;
            const float* F=p.F.data()+size_t(i)*T;const float* N=p.Fneu.data()+size_t(i)*T;
            trace.assign(size_t(T),nan);residual.assign(size_t(T),nan);Pairs regression;
            for(int t=0;t<T;++t) {
                if(finite(F[t])&&(coefficient==0||finite(N[t])))trace[size_t(t)]=coefficient==0?F[t]:F[t]-coefficient*N[t];
                if(finite(F[t])&&finite(N[t]))regression.add(N[t],F[t]);
            }
            const auto traceStats=centerNoise(trace);
            const double center=traceStats.first,noise=traceStats.second;
            if(differences.size()>=3) {
                const double mean=std::accumulate(differences.begin(),differences.end(),0.0)/differences.size();
                double m2=0,m3=0;for(double v:differences) {const double d=v-mean;m2+=d*d;m3+=d*d*d;}
                m2/=differences.size();m3/=differences.size();if(m2>0)s.timeAsym=m3/std::pow(m2,1.5);
            }
            if(decay&&finite(center)&&finite(noise)&&noise>0) {
                // Future-looking exponential matched filter, normalized for finite segment length; O(T), no convolution window.
                const double a=std::exp(-1/(tau*fs));double sum=0,norm=0,peak=0;
                for(int t=T-1;t>=0;--t) {
                    if(!finite(trace[size_t(t)])) {sum=norm=0;continue;}
                    sum=trace[size_t(t)]-center+a*sum;norm=1+a*a*norm;peak=std::max(peak,sum/(noise*std::sqrt(norm)));
                }
                s.tauMatchZ=peak;
                int first=-1;double highest=0;
                const auto event = [&](int t) {
                    const double v=trace[size_t(t)];
                    return finite(v)&&v>center&&(t==0||(finite(trace[size_t(t-1)])&&v>trace[size_t(t-1)]))&&
                           (t+1==T||(finite(trace[size_t(t+1)])&&v>=trace[size_t(t+1)]));
                };
                for(int t=0;t<T;++t)if(event(t)&&trace[size_t(t)]-center>highest)highest=trace[size_t(t)]-center,first=t;
                double second=0;
                if(first>=0)for(int t=0;t<T;++t)if(std::abs(t-first)>=2*tau*fs&&event(t))second=std::max(second,(trace[size_t(t)]-center)/noise);
                s.secondPeakZ=second;
            }
            if(regression.n>=3&&regression.xx>0) {
                s.neuSlope=std::clamp(regression.xy/regression.xx,0.0,2.0);
                for(int t=0;t<T;++t)if(finite(F[t])&&finite(N[t]))residual[size_t(t)]=(F[t]-regression.my)-s.neuSlope*(N[t]-regression.mx);
                const auto [base,sigma]=centerNoise(residual);
                if(finite(base)&&finite(sigma)&&sigma>0) {
                    double peak=0;for(double v:residual)if(finite(v))peak=std::max(peak,v-base);
                    s.neuRegPeakZ=peak/sigma;
                }
            }
        }
    });
}
}  // namespace


RoiMeasureResult calculateRoiMeasures(const PlaneData& p, bool advanced, const neo2p::Classifier* richClassifier,
                                     const std::atomic<bool>* cancel, bool onlyUnmeasured) {
    RoiMeasureResult result;
    result.stat=p.stat;
    const int n = int(p.stat.size()), T = p.T;
    if (n == 0) return result;
    for(auto& st:result.stat) {
        if(!onlyUnmeasured)st.measured=st.advancedMeasured=st.advancedImageMeasured=false;
        if(!st.measured)st.advancedMeasured=st.advancedImageMeasured=false;
        if(!st.measured)++result.baseComputed;
        if(advanced&&!st.advancedMeasured)++result.advancedComputed;
        if(advanced&&!st.advancedImageMeasured)++result.imageComputed;
    }
    if((cancel&&cancel->load())||(!result.baseComputed&&!result.advancedComputed&&!result.imageComputed))return result;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double c = p.ops.contains("extract") && p.ops["extract"].is_object() ? p.ops["extract"].value("neucoeff", 0.7) : 0.7;
    const bool traces = T >= 8 && p.F.size() >= size_t(n) * size_t(T) && p.Fneu.size() >= size_t(n) * size_t(T);
    const bool hasSpks = traces && p.spks.size() >= size_t(n) * size_t(T);
    // The image the ROIs are compared with: the first of these that is there (not all 0)
    const size_t px = size_t(std::max(0, p.W)) * size_t(std::max(0, p.H));
    const bool hasVcorr = px && p.vcorr.size() == px, hasMaxProj = px && p.maxProj.size() == px;
    const std::vector<float>* img = nullptr;
    for (const std::vector<float>* cand : {&p.meanImgE, &p.maxImg, &p.stdImg, &p.meanImg}) {
        if (img || px == 0 || cand->size() != px) continue;
        for (float v : *cand)
            if (v != 0) {
                img = cand;
                break;
            }
    }
    neo2p::core::motion::ThreadPool pool(0);
    const int nw = std::min<int>(n, std::max(1, pool.size()));
    pool.run(nw, [&](int wid) {
        std::vector<float> a, b;
        std::vector<uint8_t> inside;
        // The value at fraction f of v's sorted order (v reordered)
        const auto q = [](std::vector<float>& v, double f) {
            if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
            const size_t k = std::min(v.size() - 1, size_t(f * double(v.size() - 1) + 0.5));
            std::nth_element(v.begin(), v.begin() + long(k), v.end());
            return double(v[k]);
        };
        for (int i = wid; i < n; i += nw) {
            if(cancel&&cancel->load())return;
            RoiStat& s = result.stat[size_t(i)];
            if(s.measured)continue;
            s.peakZ = s.fRatio = s.maxF = s.neuCorr = s.asym = s.imgCorr = s.overlapFrac = nan;
            s.spksMaxZ = s.maxFExcessZ = s.vcorrRing = s.maxProjRing = nan;
            s.meanIntensity = nan;
            if (!p.meanImgMissing && px && p.meanImg.size() == px && s.xpix.size() == s.ypix.size()) {
                double sum = 0;
                size_t count = 0;
                for (size_t k = 0; k < s.xpix.size(); ++k) {
                    const int x = s.xpix[k], y = s.ypix[k];
                    if (x < 0 || y < 0 || x >= p.W || y >= p.H) continue;
                    const float v = p.meanImg[size_t(y) * p.W + x];
                    if (neo2p::core::finiteBits(v)) sum += v, ++count;
                }
                if (count) s.meanIntensity = sum / count;
            }
            if (traces) {
                const float* F = p.F.data() + size_t(i) * size_t(T);
                const float* N = p.Fneu.data() + size_t(i) * size_t(T);
                a.clear(), b.clear();
                float prev = std::numeric_limits<float>::quiet_NaN();
                for (int t = 0; t < T; ++t) {
                    if (!neo2p::core::finiteBits(F[t]) || (c != 0 && !neo2p::core::finiteBits(N[t]))) {
                        prev = std::numeric_limits<float>::quiet_NaN();
                        continue;
                    }
                    const float dF = c == 0 ? F[t] : float(double(F[t]) - c * double(N[t]));
                    if (neo2p::core::finiteBits(dF)) {
                        a.push_back(dF);
                        if (neo2p::core::finiteBits(prev)) {
                            const float diff = dF - prev;
                            if (neo2p::core::finiteBits(diff)) b.push_back(diff);
                        }
                    }
                    prev = dF;
                }
                const double dmed = q(b, 0.5);
                for (float& v : b) v = float(std::fabs(double(v) - dmed));
                const double noise = q(b, 0.5) / (0.6745 * std::sqrt(2.0));
                const double p50 = q(a, 0.5), p99 = q(a, 0.99), p01 = q(a, 0.01);
                if (noise > 0 && neo2p::core::finiteBits(noise)) {
                    s.peakZ = (p99 - p50) / noise;
                    s.asym = (p99 - p50) / std::max(p50 - p01, 0.1 * noise);
                }
                a.clear();
                for (int t = 0; t < T; ++t)
                    if (neo2p::core::finiteBits(F[t])) a.push_back(F[t]);
                const double medF = q(a, 0.5);
                s.maxF = q(a, 0.99);
                a.clear();
                for (int t = 0; t < T; ++t)
                    if (neo2p::core::finiteBits(N[t])) a.push_back(N[t]);
                const double medN = q(a, 0.5);
                if (medN > 1e-9 && neo2p::core::finiteBits(medF)) s.fRatio = medF / medN;
                if (noise > 0 && neo2p::core::finiteBits(noise)) {
                    if (neo2p::core::finiteBits(s.maxF) && neo2p::core::finiteBits(medN)) s.maxFExcessZ = (s.maxF - medN) / noise;
                    if (hasSpks) {
                        const float* spikes = p.spks.data() + size_t(i) * T;
                        double peak = -std::numeric_limits<double>::infinity();
                        for (int t = 0; t < T; ++t)
                            if (neo2p::core::finiteBits(spikes[t])) peak = std::max(peak, double(spikes[t]));
                        if (neo2p::core::finiteBits(peak)) s.spksMaxZ = peak / noise;
                    }
                }
                double sf = 0, sn = 0;
                int pairs = 0;
                for (int t = 0; t < T; ++t) if (neo2p::core::finiteBits(F[t]) && neo2p::core::finiteBits(N[t])) sf += F[t], sn += N[t], ++pairs;
                const double mf = sf / std::max(1, pairs), mn = sn / std::max(1, pairs);
                double cff = 0, cnn = 0, cfn = 0;
                for (int t = 0; t < T; ++t) {
                    if (!neo2p::core::finiteBits(F[t]) || !neo2p::core::finiteBits(N[t])) continue;
                    const double x = F[t] - mf, y = N[t] - mn;
                    cff += x * x, cnn += y * y, cfn += x * y;
                }
                if (cff > 0 && cnn > 0) s.neuCorr = cfn / std::sqrt(cff * cnn);
            }
            if (!s.overlap.empty()) {
                size_t ov = 0;
                for (uint8_t o : s.overlap) ov += o != 0;
                s.overlapFrac = double(ov) / double(s.overlap.size());
            }
            if ((img || hasVcorr || hasMaxProj) && !s.xpix.empty() && s.ypix.size() == s.xpix.size()) {
                const int pad = 3;
                const int x0 = int(std::max<int64_t>(0, int64_t(*std::min_element(s.xpix.begin(), s.xpix.end())) - pad));
                const int x1 = int(std::min<int64_t>(p.W - 1, int64_t(*std::max_element(s.xpix.begin(), s.xpix.end())) + pad));
                const int y0 = int(std::max<int64_t>(0, int64_t(*std::min_element(s.ypix.begin(), s.ypix.end())) - pad));
                const int y1 = int(std::min<int64_t>(p.H - 1, int64_t(*std::max_element(s.ypix.begin(), s.ypix.end())) + pad));
                if (x1 >= x0 && y1 >= y0) {
                    const int bw = x1 - x0 + 1, bh = y1 - y0 + 1;
                    const bool hasWeights = s.lam.size() == s.xpix.size();
                    a.assign(size_t(bw) * size_t(bh), 0.f);
                    inside.assign(a.size(), 0);
                    for (size_t k = 0; k < s.xpix.size(); ++k) {
                        const int x = s.xpix[k], y = s.ypix[k];
                        if (x < x0 || x > x1 || y < y0 || y > y1) continue;
                        const size_t j = size_t(y - y0) * bw + size_t(x - x0);
                        inside[j] = 1;
                        if (hasWeights) a[j] = s.lam[k];
                    }
                    const auto ringMeans = [&](const std::vector<float>& image) {
                        double sums[2] = {};
                        size_t counts[2] = {};
                        for (int y = 0; y < bh; ++y)
                            for (int x = 0; x < bw; ++x) {
                                const float v = image[size_t(y + y0) * p.W + size_t(x + x0)];
                                if (!neo2p::core::finiteBits(v)) continue;
                                const uint8_t region = inside[size_t(y) * bw + x];
                                sums[region] += v;
                                ++counts[region];
                            }
                        return std::pair<double, double>{counts[1] ? sums[1] / counts[1] : nan, counts[0] ? sums[0] / counts[0] : nan};
                    };
                    if (hasVcorr) {
                        const auto [roi, ring] = ringMeans(p.vcorr);
                        s.vcorrRing = roi - ring;
                    }
                    if (hasMaxProj) {
                        const auto [roi, ring] = ringMeans(p.maxProj);
                        if (ring > 0) s.maxProjRing = roi / std::max(ring, 1e-6);
                    }
                    if (!(img && hasWeights)) {
                        s.measured = true;
                        continue;
                    }
                    double sl = 0, si = 0;
                    const size_t m = a.size();
                    for (int y = 0; y < bh; ++y)
                        for (int x = 0; x < bw; ++x) sl += a[size_t(y) * bw + x], si += (*img)[size_t(y + y0) * size_t(p.W) + size_t(x + x0)];
                    const double ml = sl / double(m), mi = si / double(m);
                    double cll = 0, cii = 0, cli = 0;
                    for (int y = 0; y < bh; ++y)
                        for (int x = 0; x < bw; ++x) {
                            const double l = a[size_t(y) * bw + x] - ml, v = (*img)[size_t(y + y0) * size_t(p.W) + size_t(x + x0)] - mi;
                            cll += l * l, cii += v * v, cli += l * v;
                        }
                    if (cll > 0 && cii > 0) s.imgCorr = cli / std::sqrt(cll * cii);
                }
            }
            s.measured = true;
        }
    });
    if(advanced)advancedRoiMeasures(p,result.stat,pool,cancel);
    if(!(cancel&&cancel->load())) {
        PlaneData scores;scores.stat=std::move(result.stat);
        computeNeoProb(scores,richClassifier);result.stat=std::move(scores.stat);
    }
    return result;
}

void roiMeasures(PlaneData& p, const neo2p::Classifier* richClassifier, bool advanced) {
    p.stat=calculateRoiMeasures(p,advanced,richClassifier,nullptr,false).stat;
}

bool estimateTau(const PlaneData& p, TauEstimate& out, const std::vector<int>* rois) {
    out = TauEstimate{};
    if (p.T < 40 || !(p.fs > 0)) return false;
    const int T = p.T, win = std::max(1, int(2 * p.fs)), seg = int(5 * p.fs);
    const double e = std::exp(1.0);
    struct Ev {
        double amp, t;
    };
    std::vector<Ev> ev;
    std::vector<int> cellIds;
    cellIds.reserve(p.stat.size());
    if (rois) {
        for (int i : *rois)
            if (i >= 0 && i < int(p.stat.size())) cellIds.push_back(i);
    } else {
        for (int i = 0; i < int(p.stat.size()); ++i)
            if (p.iscell[size_t(2 * i)] >= 0.5) cellIds.push_back(i);
    }
    out.cells = int(cellIds.size());
    std::vector<std::vector<Ev>> perCell(cellIds.size());
    neo2p::core::motion::ThreadPool pool(0);
    const int nw = std::min<int>(std::max(1, int(cellIds.size())), pool.size());
    const int sw = std::max(1, int(std::lround(0.3 * p.fs))) | 1;
    // (review 2026-12-01, a jGCaMP7f session estimated at 0.16 s) F less the neuropil as the extraction takes it; a decay to
    // 1 / e of at least 0.1 s (2 frames or more), so a frame or two of noise is not an event; the estimate the median of
    // the cells' own medians, so the noisy ROIs with many small events do not outweigh the rest.
    const double nc = extractFrom(p.ops.value("extract", json::object())).neuropilCoefficient;
    const bool neu = p.Fneu.size() == p.F.size();
    const int kMin = std::max(2, int(std::lround(0.1 * p.fs)));
    pool.run(nw, [&](int wid) {
        std::vector<float> s(static_cast<size_t>(T)), fc(static_cast<size_t>(T));
        std::vector<double> d(static_cast<size_t>(T)), a(size_t(T - 1)), ds(static_cast<size_t>(T)), cum(size_t(T) + 1);
        for (size_t ci = size_t(wid); ci < cellIds.size(); ci += size_t(nw)) {
            const int i = cellIds[ci];
            const float* Fr = p.F.data() + size_t(i) * size_t(T);
            const float* Fn = neu ? p.Fneu.data() + size_t(i) * size_t(T) : nullptr;
            for (int t = 0; t < T; ++t) fc[size_t(t)] = Fn ? float(Fr[t] - nc * Fn[t]) : Fr[t];
            const float* F = fc.data();
            // dF/F against the 20th percentile via O(T) nth_element instead of full sort.
            std::copy_n(F, T, s.data());
            const double pos = 0.2 * (T - 1);
            const size_t loIdx = size_t(pos), hiIdx = std::min(size_t(T - 1), loIdx + 1);
            std::nth_element(s.begin(), s.begin() + long(loIdx), s.end());
            const float vLo = s[loIdx];
            const float vHi = hiIdx > loIdx ? *std::min_element(s.begin() + long(loIdx + 1), s.end()) : vLo;
            const double base = double(vLo) + (pos - std::floor(pos)) * (double(vHi) - double(vLo));
            const double div = std::max(base, 1.0);
            for (int t = 0; t < T; ++t) d[size_t(t)] = (F[t] - base) / div;
            for (int t = 1; t < T; ++t) a[size_t(t - 1)] = std::fabs(d[size_t(t)] - d[size_t(t - 1)]);
            std::nth_element(a.begin(), a.begin() + long(a.size() / 2), a.end());
            double med = a[a.size() / 2];
            if (a.size() % 2 == 0) {
                const double lo = *std::max_element(a.begin(), a.begin() + long(a.size() / 2));
                med = (med + lo) / 2;
            }
            const double sd = med / 0.6745 / std::sqrt(2.0);
            if (!(sd > 0)) continue;
            if (sw > 1) {
                cum[0] = 0.0;
                for (int t = 0; t < T; ++t) cum[size_t(t) + 1] = cum[size_t(t)] + d[size_t(t)];
                for (int t = 0; t < T; ++t) {
                    const int aa = std::max(0, t - sw / 2), bb = std::min(T - 1, t + sw / 2);
                    ds[size_t(t)] = (cum[size_t(bb) + 1] - cum[size_t(aa)]) / (bb - aa + 1);
                }
            } else {
                ds = d;
            }
            auto& cev = perCell[ci];
            for (int q = 16; q + seg <= T; ++q) {
                const int lo = q - win / 2, hi = q + (win - 1 - win / 2);
                bool top = d[size_t(q)] > 6 * sd;
                for (int u = std::max(0, lo); u <= std::min(T - 1, hi) && top; ++u)
                    if (d[size_t(u)] > d[size_t(q)]) top = false;
                if (!top) continue;
                double pre = 0;
                for (int u = q - 15; u < q - 8; ++u) pre += d[size_t(u)];
                pre /= 7;
                if (pre > 2 * sd) continue;
                const double amp = d[size_t(q)] - pre;
                int k = -1;
                for (int u = 0; u < seg; ++u)
                    if (d[size_t(q + u)] - pre < amp / e) {
                        k = u;
                        break;
                    }
                if (k < kMin) continue;
                bool rise = false;
                for (int u = 1; u < k; ++u) rise = rise || d[size_t(q + u)] - pre > amp * 1.05;
                if (rise) continue;
                int qs = q;
                for (int u = std::max(0, q - sw / 2); u <= std::min(T - 1, q + sw / 2); ++u)
                    if (ds[size_t(u)] > ds[size_t(qs)]) qs = u;
                const double amps = ds[size_t(qs)] - pre;
                const auto crossing = [&](double level) {
                    for (int u = 1; u < seg && qs + u < T; ++u) {
                        const double v1 = ds[size_t(qs + u - 1)] - pre, v2 = ds[size_t(qs + u)] - pre;
                        if (v2 < level) return v1 > v2 ? (u - 1) + std::clamp((v1 - level) / (v1 - v2), 0.0, 1.0) : double(u);
                    }
                    return -1.0;
                };
                if (!(amps > 0)) continue;
                const double ta = crossing(0.6 * amps), tb = crossing(0.6 * amps / e);
                if (ta < 0 || tb <= ta) continue;
                cev.push_back({amp / sd, (tb - ta) / p.fs});
            }
        }
    });
    for (auto& cev : perCell) ev.insert(ev.end(), cev.begin(), cev.end());
    out.events = int(ev.size());
    const auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v.empty() ? 0.0 : v.size() % 2 ? v[v.size() / 2] : (v[v.size() / 2 - 1] + v[v.size() / 2]) / 2;
    };
    const double edges[5] = {6, 10, 20, 40, 1e30};
    for (int c = 0; c < 4; ++c) {
        std::vector<double> v;
        for (const Ev& x : ev)
            if (x.amp >= edges[c] && x.amp < edges[c + 1]) v.push_back(x.t);
        out.classN[c] = int(v.size()), out.classTau[c] = median(v);
    }
    // The estimate: the isolated events of 6 .. 20 SD (the larger ones are mostly bursts)
    std::vector<double> use;
    for (const Ev& x : ev)
        if (x.amp >= 6 && x.amp < 20) use.push_back(x.t);
    if (use.size() < 5) return false;
    out.used = int(use.size());
    std::vector<double> perMedian;  // each cell's median, of the cells with such events
    for (auto& cev : perCell) {
        std::vector<double> v;
        for (const Ev& x : cev)
            if (x.amp >= 6 && x.amp < 20) v.push_back(x.t);
        if (!v.empty()) perMedian.push_back(median(v));
    }
    out.usedCells = int(perMedian.size());
    out.perCell = perMedian.size() >= 3;
    if (out.perCell) use = std::move(perMedian);  // (fewer cells: the events pooled, as before)
    std::sort(use.begin(), use.end());
    out.tau = median(use), out.q25 = use[use.size() / 4], out.q75 = use[use.size() * 3 / 4];
    return true;
}

bool redeconvolve(PlaneData& p, double tau, std::string& err, const RoiEditTestHooks* hooks) {
    err.clear();
    try {
        const auto dir=neo2p::ioPath(p.dir,112);
        if(!neo2p::checkRunDirectory(dir,err))return false;
        neo2p::core::vproc::ExportLock lock;
        if(!lockRoiEdit(p,lock,err))return false;
        RoiEditTransaction tx(dir);
        if(!tx.start(err)||!tx.add("spks.npy",true,false,err)||!tx.add("ops.json",true,false,err))return false;
        if(!neo2p::checkRunFile(dir/"ops.npy",err))return false;
        const bool s2pProject=neo2p::suite2p::imported(p.ops);  // (its ops.npy is suite2p's and stays; its spks.npy kept once)
        const bool hasOps=!s2pProject&&neo2p::runPathExists(dir/"ops.npy");
        if(hasOps&&!tx.add("ops.npy",true,false,err))return false;
        if(s2pProject&&!neo2p::suite2p::keepOriginals(dir,{"spks.npy"},err))return false;
        ExtractOptions eo = extractFrom(p.ops.value("extract", json::object()));
        eo.tau = tau;
        const int n = int(p.stat.size());
        if(p.T<=0||p.F.size()!=size_t(n)*p.T||p.Fneu.size()!=p.F.size())return err="Invalid traces for re-deconvolution",false;
        // The computation temporarily fills gaps and updates the ROI measures.
        // Keep the loaded result unchanged until all new files are published.
        auto F=p.F,Fneu=p.Fneu;
        auto stat=p.stat;
        for(auto& st:stat)st.measured=st.advancedMeasured=st.advancedImageMeasured=false;
        auto spks=deconvolveTraces(F,Fneu,p.T,eo,stat);
        auto ops=p.ops;
        ops["tau"] = tau;
        if (ops.contains("extract")) ops["extract"]["tau"] = tau;
        if(!writeNpy(tx.stage/"spks.npy","<f4",{n,p.T},spks))return err="Cannot stage spks.npy",false;
        std::ofstream out(tx.stage/"ops.json",std::ios::binary|std::ios::trunc);
        out<<ops.dump(1)<<"\n";out.close();
        if(!out)return err="Cannot stage ops.json",false;
        if(hasOps&&!writeOpsNpy(dir,ops,err,tx.stage/"ops.npy"))return false;
        if(!tx.publish(hooks,err))return false;
        p.spks.swap(spks);p.ops.swap(ops);p.stat.swap(stat);
        return true;
    }catch(const std::exception& e){return err=std::string("Cannot re-deconvolve: ")+e.what(),false;}
}

bool redeconvolvePlanes(const std::vector<PlaneRunRef>& planes, double tau, int& completed, std::string& err) {
    completed = 0;
    err.clear();
    const auto changed = [&](const fs::path& dir) {
        err = "The Run on disk has changed or is unavailable. Reopen the result before editing: " + dir.u8string();
        return false;
    };
    // Reject any stale plane before saving even the first one. Reload traces one plane at a time.
    for (const auto& ref : planes)
        if (!ref.id || planeRunRef(ref.dir).id != ref.id) return changed(ref.dir);
    for (const auto& ref : planes) {
        PlaneData p;
        if (!loadPlane(ref.dir, p, err)) return false;
        if (opsRunId(p.ops) != ref.id) return changed(ref.dir);
        // redeconvolve checks this same ID against disk under the ROI edit lock.
        if (!redeconvolve(p, tau, err)) return false;
        ++completed;
    }
    return true;
}

bool removeRois(PlaneData& original, std::vector<int> which, std::string& err,const RoiEditTestHooks* hooks) {
    std::sort(which.begin(), which.end());
    which.erase(std::unique(which.begin(), which.end()), which.end());
    for (int i : which)
        if (i < 0 || i >= int(original.stat.size())) return err = "No ROI", false;
    if (which.empty()) return true;
    // Build changes separately; both disk and the caller's loaded result stay
    // unchanged until publication of the entire edit succeeds.
    auto p=original;
    const size_t T = size_t(p.T);
    const int64_t now = int64_t(std::time(nullptr));
    Junk& j = p.junk;  // to the junk, in ROI order
    j.stat.reserve(j.stat.size() + which.size()), j.removedAt.reserve(j.removedAt.size() + which.size());
    for (std::vector<float>* v : {&j.F, &j.Fneu, &j.spks}) v->reserve(v->size() + which.size() * T);
    for (int i : which) {
        j.stat.push_back(p.stat[size_t(i)]);
        for (auto [from, to] : {std::pair<std::vector<float>*, std::vector<float>*>{&p.F, &j.F}, {&p.Fneu, &j.Fneu}, {&p.spks, &j.spks}})
            to->insert(to->end(), from->begin() + std::ptrdiff_t(size_t(i) * T), from->begin() + std::ptrdiff_t(size_t(i + 1) * T));
        j.iscell.insert(j.iscell.end(), p.iscell.begin() + 2 * i, p.iscell.begin() + 2 * i + 2);
        j.removedAt.push_back(now);
    }
    dropRows(p.stat, which, 1), dropRows(p.iscell, which, 2);  // (once: one erase a ROI moved the traces after it each time)
    for (std::vector<float>* v : {&p.F, &p.Fneu, &p.spks}) dropRows(*v, which, T);
    const RoiRowMove move{true,which,original.stat.size(),original.junk.stat.size()};
    if(!saveRoiEdit(p,true,true,err,hooks,&move))return false;
    for(auto& r:p.stat)r.advancedImageMeasured=false;
    original=std::move(p);return true;
}

bool removeRoi(PlaneData& p, int i, std::string& err) { return removeRois(p, {i}, err); }

bool restoreJunk(PlaneData& original, std::vector<int> which, std::string& err,const RoiEditTestHooks* hooks) {
    std::sort(which.begin(), which.end());
    which.erase(std::unique(which.begin(), which.end()), which.end());
    for (int i : which)
        if (i < 0 || i >= int(original.junk.stat.size())) return err = "No junk ROI", false;
    if (which.empty()) return true;
    auto p=original;
    Junk& j = p.junk;
    const size_t T = size_t(p.T);
    for (int i : which) {
        p.stat.push_back(j.stat[size_t(i)]);
        for (auto [from, to] : {std::pair<std::vector<float>*, std::vector<float>*>{&j.F, &p.F}, {&j.Fneu, &p.Fneu}, {&j.spks, &p.spks}})
            to->insert(to->end(), from->begin() + std::ptrdiff_t(size_t(i) * T), from->begin() + std::ptrdiff_t(size_t(i + 1) * T));
        p.iscell.insert(p.iscell.end(), j.iscell.begin() + 2 * i, j.iscell.begin() + 2 * i + 2);
    }
    dropRows(j.stat, which, 1), dropRows(j.iscell, which, 2), dropRows(j.removedAt, which, 1);
    for (std::vector<float>* v : {&j.F, &j.Fneu, &j.spks}) dropRows(*v, which, T);
    const RoiRowMove move{false,which,original.stat.size(),original.junk.stat.size()};
    if(!saveRoiEdit(p,true,false,err,hooks,&move))return false;
    for(auto& r:p.stat)r.advancedImageMeasured=false;
    original=std::move(p);return true;
}

}  // namespace s2p
