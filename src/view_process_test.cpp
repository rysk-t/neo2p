// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// CPU-only regression and reproducible Release benchmark for the viewer's filters.
#include "view_process.h"
#include "commands.h"
#include "s2p_view.h"
#include "view_process_reference.h"
#include "view_process_stage1.h"
#include "view_numeric.h"
#include "finite_bits.h"
#include "display.h"
#include "roi_traces.h"
#include "recording_cache.h"
#include "view_ratio.h"
#include "view_average.h"
#include "plain_tiff.h"
#include "recording_cache.h"
#include "roi_traces.h"
#include "preprocess.h"
#include "session.h"
#include "movie.h"
#include "frame_batch.h"
#include "export_file.h"
#include "avi_writer.h"
#include "s2p_shared.h"
#include "test_temp_env.h"
#include <windows.h>
#include <psapi.h>
#include <wincodec.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cfenv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <limits>
#include <random>
#include <stdexcept>

using namespace neo2p::core;
using Stack = std::vector<Frame>;
static std::atomic<bool> cancel{false};
static int comparisons = 0;

static void scanViewChecks() {
    namespace fs=std::filesystem;
    using namespace neo2p::core::vproc;
    using namespace neo2p::preprocess;
    constexpr int W=192,H=72,T=16; const size_t px=size_t(W)*H;
    const auto dir=fs::temp_directory_path()/fs::u8path("neo2p_view_scan_test_"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directory(dir);
    struct Clean { fs::path p; ~Clean(){std::error_code e; fs::remove_all(p,e);} } clean{dir};
    const auto file=dir/"movie.tif";
    std::string err;
    const auto require=[&](bool ok,const char* what){if(!ok)throw std::runtime_error(std::string("view scan: ")+what+": "+err);};
    PlainTiffWriter w; PlainTiffWriter::Layout l; l.width=W;l.height=H;l.frames=T;
    require(w.open(file,l,err),"write movie");
    std::vector<uint16_t> a(px);
    for(int t=0;t<T;++t) {
        for(int y=0;y<H;++y)for(int x=0;x<W;++x) {
            const double X=x+(y%2?-.65:.65); double v=4000+4*t;
            for(int k:{5,9,13,19,28,37,53}) v+=150*std::sin(6.283185307179586*k*X/W+.0008*k*y+.37*k*k);
            a[size_t(y)*W+x]=uint16_t(std::lround(v));
        }
        require(w.writePage(t,a.data(),err),"write page");
    }
    require(w.close(1,err),"close movie");
    auto rec=std::make_shared<Recording>(); require(rec->openTiff({file},{},fs::path(),err),"open movie");
    const auto evidence=inspectScanDirection(*rec);
    require(evidence.at("status")=="present"&&evidence.at("source")=="image"&&
            evidence.at("same_sign_bands").get<int>()>=4,"quick image inspection detects alternating phase");
    // Known pixel shifts, same analytic image generator as movie.tif.
    // Test the lower detection boundary as well as the positive controls.
    for(double shift:{0.,.10,.20,.30,.50,.70,1.50}){
        const auto p=dir/("phase-"+std::to_string(shift)+".tif");PlainTiffWriter writer;
        require(writer.open(p,l,err),"write known phase fixture");
        for(int t=0;t<T;++t){
            for(int y=0;y<H;++y)for(int x=0;x<W;++x){
                const double X=x+(y%2?-.5:.5)*shift;double v=4000+4*t+10*y;
                for(int k:{5,9,13,19,28,37,53})v+=150*std::sin(6.283185307179586*k*X/W+.0008*k*y+.37*k*k);
                a[size_t(y)*W+x]=uint16_t(std::lround(v));
            }
            require(writer.writePage(t,a.data(),err),"write known phase page");
        }
        require(writer.close(1,err),"close known phase fixture");
        Recording r;require(r.openTiff({p},{},fs::path(),err),"open known phase fixture");
        const auto q=inspectScanDirection(r);
        std::printf("scan phase fixture: true %.2f px, %s\n",shift,scanDirectionSummary(q).c_str());
        if(shift==0)require(q.at("status")=="none","zero alternating phase is negative");
        if(shift>=.30)require(q.at("status")=="present"&&std::abs(q.at("shift_pixels").get<double>()-shift)<.18,
            "known alternating phase detected accurately");
    }
    // A diagonal feature is displaced in opposite directions when the even
    // row is paired with the odd row above versus below. It is not bidi.
    for(bool flat:{false,true}){
        const auto p=dir/(flat?"flat.tif":"diagonal.tif");PlainTiffWriter writer;
        require(writer.open(p,l,err),"write non-bidi fixture");
        for(int t=0;t<T;++t){
            for(int y=0;y<H;++y)for(int x=0;x<W;++x){
                const double X=x+.65*y;double v=4000+4*t+10*y;
                if(!flat)for(int k:{5,9,13,19,28,37,53})v+=150*std::sin(6.283185307179586*k*X/W+.37*k*k);
                a[size_t(y)*W+x]=uint16_t(std::lround(v));
            }
            require(writer.writePage(t,a.data(),err),"write non-bidi page");
        }
        require(writer.close(1,err),"close non-bidi fixture");
        Recording r;require(r.openTiff({p},{},fs::path(),err),"open non-bidi fixture");
        const auto q=inspectScanDirection(r);
        require(q.at("status")== (flat?"unknown":"none"),"diagonal/flat rows must not become alternating scan phase");
    }
    auto proposed=ViewScan::estimate(*rec,{},T,cancel,err);
    require(proposed&&!proposed->applied(),"metadata-free proposal alone never applies scan correction");
    require(proposed->manifest().at("members").at(0).at("lanes").at(0).at("diagnostic").contains("geometry_proposal"),
            "metadata-free estimate includes a geometry proposal");
    const neo2p::scan::GeometryOverride manual{true,0,.0};
    auto sc=ViewScan::estimate(*rec,manual,T,cancel,err);
    require(sc && sc->applied(),"phase identified");
    const auto calibration=dir/"viewer_scan.json";
    require(sc->save(calibration,err)&&sc->save(calibration,err),"atomic save and replacement");
    auto loaded=ViewScan::load(*rec,calibration,err);
    require(loaded && loaded->id()==sc->id(),"cached identity");
    {
        // Neither estimate nor load needs a writable/short temporary folder.
        auto deep=dir/"deep-temp";
        while(neo2p::absolutePath(deep).wstring().size()<217)deep/=std::string(24,'t');
        fs::create_directories(neo2p::ioPath(deep));
        for(const auto& temp:{deep,deep/"not-a-directory"}){
            TestTempEnv env(temp);
            auto estimate=ViewScan::estimate(*rec,manual,T,cancel,err);
            auto restored=ViewScan::load(*rec,calibration,err);
            require(estimate&&restored&&estimate->id()==sc->id()&&restored->id()==sc->id(),"scan estimation and load independent of TEMP");
            const std::atomic<bool> stopped{true};
            require(!ViewScan::estimate(*rec,manual,T,stopped,err),"scan cancel without scratch");
        }
        bool empty=false;require(neo2p::runDirectoryEmpty(deep,empty,err)&&empty,"scan left no scratch");
    }
    neo2p::Member member; member.r=rec; member.file=file;
    std::vector<neo2p::Member> members{member}; Chain cli(members,1);
    {
        Chain raw(members,1);Options none;std::string warning;
        require(raw.calibrate(none,dir,warning,err,cancel)&&!raw.floatPath()&&raw.scanDirections()[0]["status"]=="present"&&
            warning.find("WARNING: alternating-row")!=std::string::npos,"default records warning without changing raw path");
        Chain automatic(members,1),explicitChoice(members,1);Options ao;ao.scan=ScanMode::Auto;ao.scanFrames=T;
        ao.manualScan.bidirectional=ao.manualScan.detectBidirectional=true;
        Options eo=ao;eo.manualScan=suggestedScanOverride(evidence);
        require(automatic.calibrate(ao,dir,warning,err,cancel)&&explicitChoice.calibrate(eo,dir,warning,err,cancel)&&
            automatic.id()==explicitChoice.id()&&automatic.scanDirections()[0]["decision"]=="image-derived automatic correction",
            "auto matches explicit suggested geometry");
        Chain previewed(members,1);
        require(previewed.calibrate(ao,{},warning,err,cancel)&&sameScanValues(previewed.scanDirections()[0],automatic.scanDirections()[0]),
            "read-only preflight predicts actual scan coefficients");
        auto changed=automatic.scanDirections()[0];
        changed["corrections"][0]["phase_or_delay"]=123.;
        require(!sameScanValues(previewed.scanDirections()[0],changed),"changed coefficient is detected");
        changed=automatic.scanDirections()[0];changed["member_name"]="other member";
        require(!sameScanValues(previewed.scanDirections()[0],changed),"different member is detected");
        auto second=member;second.t0=T;second.name="other member";
        std::vector<neo2p::Member> joined{member,second};Chain mixed(joined,1);
        Options mo=eo;mo.memberScan={eo.manualScan,{}};
        mo.memberScanEnabled={true,false};mo.scanChoiceSource={"cache","off"};
        require(mixed.calibrate(mo,{},warning,err,cancel)&&mixed.scanDirections()[0]["corrections"][0]["applied"]==true&&
            mixed.scanDirections()[1]["corrections"][0]["applied"]==false&&mixed.scanDirections()[1]["correction_enabled"]==false,
            "member-specific consent controls correction");
        // Metadata takes precedence even over a positive image screen.
        auto oldSession=rec->session;rec->session={{"scan",{{"lines_per_frame",H},{"bidirectional",false}}}};
        Chain known(members,1);
        require(known.calibrate(ao,dir,warning,err,cancel)&&known.scanDirections()[0]["decision"]=="metadata retained"&&
            !known.geometry(0).bidirectional,"metadata beats automatic geometry");
        rec->session=oldSession;
    }
    Options o; o.scan=ScanMode::File; o.scanFile=calibration; o.manualScan=manual;
    std::string report; require(cli.calibrate(o,dir,report,err,cancel)&&cli.id()==sc->id(),"GUI calibration accepted by CLI");
    auto cliFile=ViewScan::load(*rec,dir/"scan_calibration.json",err);
    require(cliFile && cliFile->id()==sc->id(),"CLI calibration accepted by GUI");
    std::vector<float> expected(px), actual;
    require(cli.read(0,{0,0},Stage::Scan,expected.data())&&sc->read(*rec,0,0,0,0,actual)&&actual==expected,"float scan matches CLI");
    {
        const auto longScan=ViewScan::estimate(*rec,manual,T,cancel,err,neo2p::scan::PhaseKernel::Long);
        require(longScan&&longScan->applied()&&longScan->id()!=sc->id(),"long kernel has separate identity");
        const auto longFile=dir/"long_scan.json";
        require(longScan->save(longFile,err),"save long kernel calibration");
        auto longLoaded=ViewScan::load(*rec,longFile,err);
        require(longLoaded&&longLoaded->kernel()==neo2p::scan::PhaseKernel::Long&&longLoaded->id()==longScan->id(),"long kernel survives GUI reload");
        Chain longCli(members,1);Options lo=o;lo.scanFile=longFile;
        require(!longCli.calibrate(lo,dir,report,err,cancel)&&err.find("kernel differs")!=std::string::npos,"reject mismatched kernel on file replay");
        lo.scanKernel=neo2p::scan::PhaseKernel::Long;
        require(longCli.calibrate(lo,dir,report,err,cancel)&&longCli.id()==longLoaded->id(),"long calibration accepted by matching CLI");
        std::vector<float> lv(px),gv;
        require(longCli.read(0,{0,0},Stage::Scan,lv.data())&&longLoaded->read(*rec,0,0,0,0,gv)&&lv==gv&&lv!=expected,"long kernel float output matches CLI and differs from short");
        auto unsafe=sc->manifest();auto& e=unsafe["members"][0]["lanes"][0]["estimate"];
        e["applied_tau"]=.4;e["phase_only"]=false;e["applied_delta"]=-.535;
        e["noise_tau"]["valid"]=false;e["joint_tau"]["valid"]=true;e["joint_tau"]["interval95"]={.25,.55};
        const auto badFile=dir/"unsafe_tau.json";{std::ofstream f(badFile);f<<unsafe.dump();}
        Chain unsafeCli(members,1);Options bad=o;bad.scanFile=badFile;
        require(!unsafeCli.calibrate(bad,dir,report,err,cancel)&&err.find("lacks agreeing independent estimates")!=std::string::npos,"reject saved joint-only tau before replay");
        err.clear();
    }
    auto mt=std::make_shared<MotionTable>(); mt->T=T;mt->Z=1;mt->scanFingerprint=sc->id();
    PlaneMotion pm;pm.plane=0;pm.width=W;pm.height=H;pm.frames.resize(T);
    for(auto& f:pm.frames){f.ok=true;f.rigid[0]=.23f;f.rigid[1]=.43f;}
    mt->planes.push_back(pm);cli.motion(mt.get());
    require(cli.read(0,{0,0},Stage::Motion,expected.data())&&sc->read(*rec,0,0,0,0,actual,mt.get())&&actual==expected,"scan before float motion matches CLI");
    auto wrong=*mt;wrong.scanFingerprint="wrong";
    require(!sc->read(*rec,0,0,0,0,actual,&wrong),"mismatched motion cannot be read");
    const auto raw=cachedProjections(*rec,true,0,{1},nullptr,"",nullptr,nullptr)[0];
    const auto fixed=cachedProjections(*rec,true,0,{1},nullptr,"",nullptr,nullptr,nullptr,0,sc.get())[0];
    require(raw!=fixed,"projection changes when enabled");
    int hits=0; const auto rawAgain=cachedProjections(*rec,true,0,{1},nullptr,"",nullptr,nullptr,&hits)[0];
    require(rawAgain==raw && hits==1,"raw cache stays reusable");
    const auto correctedAgain=cachedProjections(*rec,true,0,{1},nullptr,"",nullptr,nullptr,&hits,0,loaded.get())[0];
    require(correctedAgain==fixed && hits==1,"corrected cache reuses fingerprint");
    const uint32_t i=17*W+80;
    RoiTracer tracer(*rec,true,0,mt,nullptr,sc); RoiTracer::Item item;item.id=1;item.idx={i};item.key="test"; tracer.add(item);
    std::vector<RoiTracer::Done> done;
    for(int n=0;n<300&&done.empty();++n){std::this_thread::sleep_for(std::chrono::milliseconds(10));done=tracer.take();}
    require(done.size()==1&&done[0].trace.v[0].size()==T&&done[0].trace.v[0][0]==expected[i],"ROI F uses identical float scan + motion");
    ExportOptions ex;ex.planes={0};ex.proc.scan=sc;ex.proc.motion=mt;ExportProgress prog;
    require(exportTiff(*rec,nullptr,ex,dir/"export.tif",cancel,prog,err),"TIFF export");
    Recording exported;require(exported.openTiff({dir/"export.tif"},{},fs::path(),err),"read exported TIFF");
    Frame f; require(planeFrame(exported,0,0,0,nullptr,f),"read exported frame");
    require(f.channel(0)[i]==std::max(0,int(std::lround(expected[i]+rec->cfg.adZero))),"export value from scan + motion");
    AlignTable al; al.scanFingerprint=sc->id(); al.referenceFingerprint=sc->id(); al.reference=(dir/"reference").u8string();
    fs::create_directories(dir/"reference/plane0");
    const auto ops=dir/"reference/plane0/ops.json";
    const auto writeRef=[&](const std::string& fp){std::ofstream o(ops);o<<nlohmann::json{{"preprocessing",{{"scan_fingerprint",fp}}}};};
    writeRef(sc->id());require(viewAlignmentReferenceMatches(al,err),"reference fingerprint matches");
    writeRef("changed");require(!viewAlignmentReferenceMatches(al,err),"changed reference fingerprint rejected");
    al.reference=(dir/"offline").u8string();require(viewAlignmentReferenceMatches(al,err),"offline reference keeps frozen transform");
    const auto stackFile=dir/"stack.tif"; PlainTiffWriter stackWriter; l.frames=1;l.slices=T;
    require(stackWriter.open(stackFile,l,err),"write stack");
    PlaneReader rd;
    for(int z=0;z<T;++z) {
        require(rec->readScanPlane(z,0,0,actual.data(),rd.buf,rd.own[0]),"read stack fixture");
        for(size_t k=0;k<px;++k) a[k]=uint16_t(std::lround(actual[k]+rec->cfg.adZero));
        require(stackWriter.writePage(z,a.data(),err),"write stack step");
    }
    require(stackWriter.close(T,err),"close stack");
    Recording stackRec;require(stackRec.openTiff({stackFile},{},fs::path(),err)&&stackRec.Z==T&&stackRec.T==1,"open stack");
    auto stackScan=ViewScan::estimate(stackRec,manual,T,cancel,err);
    require(stackScan && stackScan->applied() && stackScan->id()!=sc->id(),"stack phase estimated separately");
    require(stackScan->save(dir/"stack_scan.json",err),"save stack calibration");
    auto stackLoaded=ViewScan::load(stackRec,dir/"stack_scan.json",err);
    require(stackLoaded && stackLoaded->id()==stackScan->id() && stackLoaded->frame(stackRec,0,T-1,0,f),"reuse stack calibration at last Z");
    std::puts("view scan: CLI round trip, scan-before-motion, cache, ROI and TIFF: OK");
}

static Stack image(int w, int h, int z, int c, int pattern = 0, uint32_t seed = 0x12345678) {
    Stack st(static_cast<size_t>(z));
    for (int k = 0; k < z; ++k) {
        Frame& f = st[size_t(k)];
        f.width = w; f.height = h; f.channels = c;
        f.index = k + 7; f.stackStep = k; f.phaseNs = 1.25;
        f.gaps = {0x123}; f.stage.valid = true; f.stage.raw[0] = 13;
        f.pixels.resize(size_t(w) * h * c);
        for (size_t i = 0; i < f.pixels.size(); ++i) {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            int value = int(seed & 65535) - 32768;
            if (pattern == 1) value = (i % 2) ? 32767 : -32768;
            if (pattern == 2) value = -12345;
            if (pattern == 3) value = int((i * 19 + k * 79) % 10000) - 3000;
            if (pattern == 4) value = ((i + k) % 2) ? 1 : 0;
            f.pixels[i] = int16_t(value);
        }
    }
    return st;
}
static void equal(const Frame& a, const Frame& b, const char* label) {
    if (a.width != b.width || a.height != b.height || a.channels != b.channels || a.pixels != b.pixels ||
        a.gaps != b.gaps || a.index != b.index || a.stackStep != b.stackStep || a.phaseNs != b.phaseNs ||
        a.stage.valid != b.stage.valid || a.stage.raw[0] != b.stage.raw[0]) {
        for (size_t i = 0; i < std::min(a.pixels.size(), b.pixels.size()); ++i)
            if (a.pixels[i] != b.pixels[i]) {
                std::printf("%s pixel %zu: reference %d optimized %d\n", label, i, a.pixels[i], b.pixels[i]); break;
            }
        throw std::runtime_error(label);
    }
    ++comparisons;
}
static void equal(const Stack& a, const Stack& b, const char* label) {
    if (a.size() != b.size()) throw std::runtime_error(label);
    for (size_t z = 0; z < a.size(); ++z) equal(a[z], b[z], label);
}
static void kernelPeakChecks() {
    // The 2-D Gaussian is separable. Solve the seven 1-D interpolation
    // coefficients at each subpixel and form their outer product as a reference.
    double weights[61][7]{};
    const auto gaussian = [](double x) { return std::exp(-x * x / (2 * .85 * .85)); };
    for (int q = 0; q < 61; ++q) {
        double a[7][8];
        for (int i = 0; i < 7; ++i) {
            for (int j = 0; j < 7; ++j) a[i][j] = gaussian(i - j);
            a[i][7] = gaussian(i - q * .1);
        }
        for (int c = 0; c < 7; ++c) {
            const double pivot = a[c][c];
            for (int j = c; j <= 7; ++j) a[c][j] /= pivot;
            for (int i = 0; i < 7; ++i) {
                if (i == c) continue;
                const double factor = a[i][c];
                for (int j = c; j <= 7; ++j) a[i][j] -= factor * a[c][j];
            }
        }
        for (int i = 0; i < 7; ++i) weights[q][i] = a[i][7];
    }
    std::mt19937 rng(13);
    for (int trial = 0; trial < 20; ++trial) {
        float patch[49]{};
        if (trial == 1) patch[22] = 1.f, patch[26] = 1.00001f;
        if (trial >= 2)
            for (float& value : patch) value = std::uniform_real_distribution<float>(-1, 1)(rng);
        float best = -std::numeric_limits<float>::infinity();
        int bx = 0, by = 0;
        for (int y = 0; y < 61; ++y)
            for (int x = 0; x < 61; ++x) {
                float sum = 0;
                for (int p = 0; p < 49; ++p)
                    sum += patch[p] * float(weights[y][p / 7] * weights[x][p % 7]);
                if (sum > best) best = sum, bx = x, by = y;
            }
        double dx, dy;
        motion::kernelPeak(patch, dx, dy);
        if (dx != (bx - 30) / 10.0 || dy != (by - 30) / 10.0)
            throw std::runtime_error("Gaussian interpolation peak");
    }
}

static void alignTableChecks() {
    const Frame src = image(29, 53, 1, 3).front();
    vproc::AlignTable table;
    table.planes.emplace_back();
    auto& m = table.planes.front().map;
    m.W = src.width;
    m.H = src.height;
    for (int y = 0; y < m.H; ++y)
        for (int x = 0; x < m.W; ++x) {
            m.sx.push_back(x == 0 ? std::nanf("") : x - .5f);
            m.sy.push_back(std::min(y + .25f, float(m.H - 1)));
        }
    Frame reference = src, out;
    reference.gaps.clear();
    for (int c = 0; c < src.channels; ++c)
        dayalign::applyMap(m, src.channel(c), 0, reference.channel(c));
    motion::ThreadPool pool(4);
    if (!table.apply(0, src, out, pool)) throw std::runtime_error("alignment lookup");
    equal(reference, out, "row-band alignment");
    motion::ThreadPool serial(1);
    Frame masked = src;
    masked.initInvalid();
    masked.markInvalid(1, 0);
    masked.markInvalid(masked.width * masked.height - 1, masked.channels - 1);
    dayalign::setMapSimd(false);
    table.apply(0, masked, reference, serial);
    dayalign::setMapSimd(true);
    out.initInvalid(true);
    table.apply(0, masked, out, pool);
    if (reference.pixels != out.pixels || reference.invalid != out.invalid) throw std::runtime_error("parallel alignment masks");
    table.apply(0, masked, masked, pool);
    if (masked.pixels != out.pixels || masked.invalid != out.invalid) throw std::runtime_error("in-place alignment masks");
}

static void requireSupport(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

static void warpSupportChecks() {
    motion::ThreadPool pool(4);
    FramePool frames(65, 2, 3, 1);
    {
        auto f = frames.get();
        f->initInvalid(true);
        requireSupport(f->invalid.size() == 12 && f->invalid.back() == 1, "row padding");
    }
    requireSupport(!frames.get()->hasInvalid(), "recycled frame");
    const bool simdWas = motion::applyShiftsSimd();
    for (bool simd : {false, true})
        for (int w : {1, 7, 8, 9, 63, 64, 65, 67})
            for (int channels : {1, 3})
                for (int h : {1, 3, 33}) {
                    Frame f = image(w, h, 1, channels).front(), out;
                    for (size_t i = 0; i < f.pixels.size(); ++i) f.pixels[i] = int16_t(i % w);
                    motion::setApplyShiftsSimd(simd);
                    for (bool field : {false, true})
                        for (float dx : {-20.f, 0.f, .5f, 20.f}) {
                            motion::Result r;
                            r.rigid[0] = dx;
                            if (field) {
                                r.bx = r.by = 1;
                                r.cx = r.cy = {0};
                                r.dx = {dx};
                                r.dy = {0};
                            }
                            motion::applyShifts(pool, f, r, out);
                            for (int c = 0; c < channels; ++c)
                                for (int y = 0; y < h; ++y)
                                    for (int x = 0; x < w; ++x) {
                                        const float sx = x + dx;
                                        requireSupport(out.isInvalid(x, y, c) == (sx < 0 || sx > w - 1), "shift border");
                                        requireSupport(out.channel(c)[size_t(y) * w + x] == std::lround(std::clamp(sx, 0.f, float(w - 1))),
                                                       "replicated edge");
                                    }
                        }
                    if (w > 1) {
                        motion::Result r;
                        r.bx = 2;
                        r.by = 1;
                        r.cx = {0, float(w - 1)};
                        r.cy = {0};
                        r.dx = {0, 20};
                        r.dy = {0, 0};
                        motion::applyShifts(pool, f, r, out);
                        for (int x = 0; x < w; ++x) requireSupport(out.isInvalid(x, 0) == (x + 20. * x / (w - 1) > w - 1), "local nonrigid border");
                    }
                }
    // Fractional sampling propagates only the corners with positive weight, even when remapping a channel.
    for (bool simd : {false, true}) for (bool field : {false, true}) {
        motion::setApplyShiftsSimd(simd);
        Frame f = image(65, 3, 1, 2).front(), out = f;
        f.initInvalid();
        f.markInvalid(1, 1);
        out.initInvalid(true);
        const int source = 1, dest = 0;
        float centre = 0, dx = .5f, dy = 0;
        motion::ShiftFieldView v;
        v.rigid[0] = dx;
        if (field) {
            v.bx = v.by = 1;
            v.cx = v.cy = &centre;
            v.dx = &dx; v.dy = &dy;
        }
        bool any = false;
        motion::applyShiftsChannels(pool, f, v, &source, &dest, 1, out, out.invalid.data(), out.invalidRowWords(), &any);
        requireSupport(any && out.isInvalid(0,0) && out.isInvalid(1,0) && out.isValid(2,0) && out.isValid(1,1) &&
                       out.isInvalid(64,2) && out.isInvalid(2,0,1), "selective warp support");
        v.rigid[0] = dx = 0;
        motion::applyShiftsChannels(pool, f, v, &source, &dest, 1, out, out.invalid.data(), out.invalidRowWords(), &any);
        requireSupport(any && out.isValid(0,0) && out.isInvalid(1,0) && out.isValid(64,2), "zero weight isolation");
    }
    motion::setApplyShiftsSimd(simdWas);
    vproc::MotionTable mt;
    mt.T = 3;
    mt.Z = 1;
    Frame f = image(65, 2, 1, 3).front(), out;
    f.initInvalid();
    f.markInvalid(17, 2);
    for (int c = 0; c < 2; ++c) {
        auto& lane = mt.planes.emplace_back();
        lane.plane = 0;
        lane.width = 65;
        lane.height = 2;
        lane.channels = {c};
        lane.frames.resize(3);
        for (int t : {0, 2}) {
            lane.frames[t].ok = true;
            lane.frames[t].rigid[0] = c ? -1 : 1;
        }
    }
    for (int mask : {7, 5, 2, 7}) {
        requireSupport(mt.applyMask(0, 1, 0, f, out, mask, pool), "lane lookup");
        requireSupport(out.invalid.size() == 12, "channel mask dimensions");
        for (int c = 0; c < 3; ++c)
            if (mask & (1 << c))
                for (int y = 0; y < 2; ++y)
                    for (int x = 0; x < 65; ++x)
                        requireSupport(out.isInvalid(x, y, c) == (c == 0 ? x == 64 : c == 1 ? x == 0 : x == 17 && y == 0), "lane mask");
    }
    vproc::AlignTable al;
    auto& map = al.planes.emplace_back().map;
    map = {2, 65, std::vector<float>(130, .5f), std::vector<float>(130, 0)};
    map.sx[1] = 63.5f;
    Frame chained;
    requireSupport(al.apply(0, out, chained, pool) && chained.isValid(0, 0) && chained.isInvalid(1, 0), "composed maps");
    Stack st = image(1, 1, 5, 1);
    for (auto& z : st) z.pixels[0] = 10;
    st[2].pixels[0] = 999;
    st[2].initInvalid(true);
    for (bool gaussian : {false, true}) {
        auto filtered = st;
        const int size[] = {1, 1, 3};
        const float sigma[] = {0, 0, .25f};
        if (gaussian)
            vproc::gauss3d(filtered, sigma, pool, cancel);
        else
            vproc::median3d(filtered, size, pool, cancel);
        for (int z = 0; z < 5; ++z) requireSupport(filtered[z].isInvalid(0, 0) == (z > 0 && z < 4), "filter support");
        for (int mode : {1, 2, 3}) {
            vproc::project(filtered, mode, out);
            requireSupport(!out.hasInvalid() && out.pixels[0] == (mode == 3 ? 0 : 10), "filtered projection");
        }
    }
}

static void traceSupportChecks() {
    using namespace vproc;
    Recording r;
    uint16_t raw[] = {8212, 8212, 8212, 8212};
    r.W = 4;
    r.H = r.T = r.Z = r.adCh = 1;
    r.C = r.planes = 2;
    r.cfg.adZero = 8192;
    r.tiff = true;
    r.pagePtr = {raw, raw};
    auto al = std::make_shared<AlignTable>();
    al->planes.emplace_back().map = {1, 4, {1, 2, 3, 4}, {0, 0, 0, 0}};
    std::vector<RoiTraceItem> items;
    for (int den : {-1, 0, 1})
        for (bool border : {false, true}) {
            RoiTraceItem it;
            it.id = int(items.size());
            it.plane2 = den;
            it.ratioZero = 8192;
            it.idx = border ? std::vector<uint32_t>{3} : std::vector<uint32_t>{0, 1, 2, 3};
            it.np = {3};
            items.push_back(it);
        }
    std::map<int, RoiTrace> sync;
    roiTraces(r, true, 0, items, nullptr, al.get(), cancel, nullptr, sync);
    RoiTracer tracer(r, true, 0, nullptr, al);
    for (auto it : items) tracer.add(it);
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (tracer.busy() && std::chrono::steady_clock::now() < until) std::this_thread::yield();
    auto async = tracer.take();
    requireSupport(async.size() == items.size(), "ROI tracer completion");
    for (const auto& result : async) {
        for (const RoiTrace* tr : {static_cast<const RoiTrace*>(&sync[result.id]), &result.trace}) {
            const float v = tr->v[0].at(0);
            requireSupport(result.id % 2 ? !finiteBits(v) : v == (result.id == 4 ? 1 : 20), "ROI valid mean");
            requireSupport(!finiteBits(tr->np[0].at(0)), "independent neuropil");
        }
    }
    Frame a = image(1, 1, 1, 1).front(), b = a;
    a.pixels[0] = 8212;
    b.pixels[0] = 8202;
    for (bool same : {false, true}) {
        double sum = 0;
        int count = 0;
        for (int t = 0; t < 2; ++t) {
            a.invalid.clear();
            if (t) a.initInvalid(true);
            double value;
            if (ratioSample(a, b, 0, 0, 8192, same, nullptr, value)) sum += value, ++count;
        }
        const float baseline = float(sum / count);
        requireSupport(count == 1 && baseline == (same ? 20 : 2), "R0 valid observation");
        a.invalid.clear();
        double display;
        requireSupport(ratioSample(a, b, 0, 0, 8192, same, &baseline, display) && display == (same ? 1 : 2), "ratio display");
    }
    double v;
    b.initInvalid(true);
    requireSupport(!ratioSample(a, b, 0, 0, 8192, false, nullptr, v), "invalid denominator");
    b.invalid.clear();
    b.pixels[0] = 8192;
    requireSupport(!ratioSample(a, b, 0, 0, 8192, false, nullptr, v), "zero denominator");
}

static void spatialSupportChecks() {
    motion::ThreadPool pool(4);
    for (int axis : {0, 1}) {
        Stack src = image(axis == 0 ? 5 : 1, axis == 1 ? 5 : 1, 1, 1);
        src[0].pixels = {10, 10, 999, 10, 10};
        src[0].initInvalid();
        src[0].markInvalid(2, 0);
        for (bool gaussian : {false, true}) {
            auto st = src;
            int size[] = {1, 1, 1};
            size[axis] = 3;
            float sigma[] = {0, 0, 0};
            sigma[axis] = .25f;
            if (gaussian)
                vproc::gauss3d(st, sigma, pool, cancel);
            else
                vproc::median3d(st, size, pool, cancel);
            for (int i = 0; i < 5; ++i) requireSupport(st[0].isValidIdx(i) == (i == 0 || i == 4), "spatial filter support");
        }
    }
}

static void averageSupportChecks() {
    auto st = image(65, 2, 4, 2);
    vproc::AvgAcc window, full;
    Frame got = st.front(), expected = got;
    {
        vproc::AvgAcc zero;
        zero.reset(0);
        Frame zf;
        zero.write(zf);
        requireSupport(zf.pixels.empty() && !zf.hasInvalid(), "zero-size average write");
    }
    window.reset(got.pixels.size());
    window.write(got);
    requireSupport(got.hasInvalid() && std::all_of(got.pixels.begin(), got.pixels.end(), [](int16_t v) { return v == 0; }),
                   "empty average marks all invalid");
    for (int y = 0; y < got.height; ++y)
        for (int x = 0; x < got.width; ++x)
            for (int c = 0; c < got.channels; ++c) requireSupport(got.isInvalid(x, y, c), "empty average bit valid bounds");

    for (int t = 0; t < 4; ++t) {
        st[t].initInvalid();
        st[t].markInvalid(64, 1);
        st[t].markInvalid(t, 0);
    }
    window.reset(got.pixels.size());
    for (int t = 0; t < 4; ++t) {
        window.accumulate(st[t], 1);
        if (t >= 2) window.accumulate(st[t-2], -1);
        full.reset(got.pixels.size());
        for (int j = std::max(0,t-1); j <= t; ++j) full.accumulate(st[j], 1);
        window.write(got);
        full.write(expected);
        requireSupport(got.pixels == expected.pixels && got.invalid == expected.invalid && got.isInvalid(64,0,1), "sliding average support");
        if (t) requireSupport(got.channel(0)[t] == st[t-1].channel(0)[t], "one valid observation in average");
    }

    {
        auto partial = image(65, 2, 2, 1);
        partial[0].initInvalid();
        partial[0].markInvalid(0, 0);
        partial[0].markInvalid(64, 0);
        Frame pgot = partial[0];
        vproc::AvgAcc p;
        p.reset(partial[0].pixels.size());
        p.accumulate(partial[0], 1);
        p.accumulate(partial[1], 1);
        p.write(pgot);
        requireSupport(p.invalidTotal == 2 && !pgot.hasInvalid() && pgot.channel(0)[0] == partial[1].channel(0)[0]
                       && pgot.channel(0)[64] == partial[1].channel(0)[64],
                       "partial invalid omits empty mask");
        p.accumulate(partial[0], -1);
        p.write(pgot);
        requireSupport(p.invalidTotal == 0 && !pgot.hasInvalid() && pgot.pixels == partial[1].pixels,
                       "sliding out invalid frame clears invalidTotal");
    }

    {
        auto unmasked = image(17, 2, 16, 1);
        const int16_t vals[] = {-32768, -32767, -17, -9, -1, 0, 1, 7, 15, 32766, 32767};
        for (int t = 0; t < 16; ++t) {
            unmasked[t].invalid.clear();
            for (size_t i = 0; i < unmasked[t].pixels.size(); ++i)
                unmasked[t].pixels[i] = vals[(i + size_t(t) * 3) % std::size(vals)];
        }
        Frame ugot = unmasked[0];
        vproc::AvgAcc u;
        u.reset(unmasked[0].pixels.size());
        std::vector<int64_t> exact(unmasked[0].pixels.size(), 0);
        for (int n = 1; n <= 16; ++n) {
            u.accumulate(unmasked[size_t(n - 1)], 1);
            for (size_t i = 0; i < exact.size(); ++i) exact[i] += unmasked[size_t(n - 1)].pixels[i];
            u.write(ugot);
            requireSupport(u.invalidTotal == 0 && !ugot.hasInvalid(), "unmasked average omits mask");
            bool ok = true;
            for (size_t i = 0; i < exact.size(); ++i) {
                const int16_t want = int16_t((exact[i] + n / 2) / n);
                if (ugot.pixels[i] != want) { ok = false; break; }
            }
            requireSupport(ok, "unmasked rounding parity across n=1..16");
        }
    }
}

static void projectionFileChecks() {
    using namespace vproc;
    namespace fs = std::filesystem;
    struct TempDirectory {
        fs::path path;
        ~TempDirectory() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    } dir{fs::temp_directory_path() / ("neo2p_support_" + std::to_string(GetCurrentProcessId()))};
    fs::create_directories(dir.path);
    PlainTiffWriter writer;
    PlainTiffWriter::Layout layout;
    layout.width = 4;
    layout.height = 2;
    layout.frames = 2;
    const uint16_t pixels[] = {1, 2, 3, 4, 5, 6, 7, 8};
    std::string err;
    const auto input = dir.path / "raw.tif", output = dir.path / "projection.tif";
    requireSupport(writer.open(input, layout, err), "open support fixture");
    for (int t = 0; t < 2; ++t) requireSupport(writer.writePage(t, pixels, err), "write support fixture");
    requireSupport(writer.close(1, err), "finish support fixture");
    Recording r;
    requireSupport(r.openTiff({input}, {}, {}, err), "read support fixture");
    auto mt = std::make_shared<MotionTable>();
    mt->T = r.T;
    mt->Z = r.Z;
    auto& lane = mt->planes.emplace_back();
    lane.width = 4;
    lane.height = 2;
    lane.frames.resize(r.T * r.Z);
    for (auto& shift : lane.frames) {
        shift.ok = true;
        shift.rigid[0] = 1;
    }
    int hits = -1;
    Frame before, after;
    auto cached = [&](Frame& f) {
        auto data = cachedProjections(r, true, 0, {1}, mt.get(), "fixture", &cancel, nullptr, &hits);
        requireSupport(planeFrame(r, 0, 0, 0, &data[0], f), "cached projection conversion");
    };
    cached(before);
    requireSupport(hits == 0, "fresh projection cache");
    cached(after);
    requireSupport(hits == 1 && after.invalid == before.invalid && after.pixels == before.pixels, "cached support parity");
    {
        PlainTiffWriter two;
        auto l = layout;
        l.channels = 2;
        const auto in = dir.path / "missing-lane.tif";
        requireSupport(two.open(in, l, err), "open missing-lane cache fixture");
        for (int t = 0; t < 2; ++t)
            for (int c = 0; c < 2; ++c)
                requireSupport(two.writePage(two.pageIndex(c, 0, t), pixels, err), "write lane fixture");
        requireSupport(two.close(1, err), "close lane fixture");
        Recording missing;
        requireSupport(missing.openTiff({in}, {}, {}, err) && missing.C == 2 && missing.T == 2, "read two lane fixture");
        for (int t = 0; t < missing.T; ++t) missing.pagePtr[size_t(t) * 2 + 1] = nullptr;
        std::vector<float> old(16, 0.f);
        for (int k = 0; k < 8; ++k) old[k] = float(pixels[k]);
        for (int mode : {1, 2, 3}) {
            const auto oldFile = cacheDir(missing) / fs::u8path(missing.cacheName() + "_proj_" + projName(mode) + "_overT_at0.f32");
            nlohmann::json head = {{"what", "projection"}, {"mode", projName(mode)}, {"stamp", recordingStamp(missing)},
                                   {"over", "T"}, {"at", 0}, {"motion", "-"}, {"values", 16}, {"median", 1}};
            requireSupport(saveCache(oldFile, head, old.data(), old.size() * sizeof(float)), "seed old raw projection");
        }
        int nHits = -1;
        auto data = cachedProjections(missing, true, 0, {1, 2, 3}, nullptr, "", nullptr, nullptr, &nHits);
        std::printf("  legacy raw projection cache: hits=%d lane1=%f\n", nHits, data[0][8]);
        auto invalidLane = [](const auto& v) {
            return v.size() == 16 && std::all_of(v.begin() + 8, v.end(), [](float x) { return !finiteBits(x); });
        };
        requireSupport(nHits == 0 && std::all_of(data.begin(), data.end(), invalidLane), "old raw projection cache invalidated");
        auto again = cachedProjections(missing, true, 0, {1, 2, 3}, nullptr, "", nullptr, nullptr, &nHits);
        requireSupport(nHits == 3 && std::all_of(again.begin(), again.end(), invalidLane), "new projection cache preserves missing signal");
        for (size_t k = 0; k < data.size(); ++k)
            requireSupport(std::memcmp(data[k].data(), again[k].data(), 16 * sizeof(float)) == 0, "raw cache miss/hit bit equality");
        const auto revised = cacheDir(missing) / fs::u8path(missing.cacheName() + "_proj_mean_overT_at0_obs5.f32");
        nlohmann::json head;
        std::vector<char> stored;
        requireSupport(loadCache(revised, {{"observation_version", 5}}, head, stored), "new raw cache version and filename");
        head.erase("observation_version");
        requireSupport(saveCache(revised, head, old.data(), old.size() * sizeof(float)), "seed stale header at new name");
        auto refreshed = cachedProjections(missing, true, 0, {1}, nullptr, "", nullptr, nullptr, &nHits);
        requireSupport(nHits == 0 && invalidLane(refreshed[0]), "raw cache version rejected at new name");
        refreshed = cachedProjections(missing, true, 0, {1}, nullptr, "", nullptr, nullptr, &nHits);
        requireSupport(nHits == 1 && invalidLane(refreshed[0]), "replaced raw cache can be reused");
    }
    // Replay one measured table through the CLI and restore the effective method for ROI extraction.
    {
        const auto tif = dir.path / "interpolation.tif", table = dir.path / "saved.json";
        layout.width = layout.height = 16;
        PlainTiffWriter fixture;
        std::vector<uint16_t> step(256);
        for (size_t i = 0; i < step.size(); ++i) step[i] = (i % 16 >= 8) ? 10000 : 1000;
        requireSupport(fixture.open(tif, layout, err), "open CLI movie");
        for (int t = 0; t < 2; ++t) requireSupport(fixture.writePage(t, step.data(), err), "write CLI movie");
        requireSupport(fixture.close(1, err), "close CLI movie");
        MotionTable tableData = *mt;
        tableData.opt.interpolation = motion::Interpolation::Bicubic;
        auto& plane = tableData.planes.front();
        plane.width = plane.height = 16;
        for (auto& sh : plane.frames) sh.rigid[0] = .5;
        requireSupport(tableData.save(table, err), "save CLI table");
        const auto binary = dir.path / "saved.f32", result = dir.path / "run";
        auto run = [&](std::wstring mc, std::wstring interp, std::wstring lastMc = {}) {
            std::vector<std::wstring> args{L"--mc", mc, L"--no-cells", L"--fs", L"7.5", L"--data-bin"};
            if (!lastMc.empty()) args.insert(args.end(), {L"--mc", lastMc});
            if (!interp.empty()) {
                args.push_back(L"--mc-interpolation");
                args.push_back(interp);
            }
            std::vector<wchar_t*> argv;
            for (auto& a : args) argv.push_back(a.data());
            return runCheck(tif, result, int(argv.size()), argv.data(), 0);
        };
        for(bool badOption:{false,true}){
            std::vector<std::wstring> args{L"--mc",L"none",L"--no-cells"};
            if(badOption)args.push_back(L"--invalid-option");
            std::vector<wchar_t*> argv;for(auto& a:args)argv.push_back(a.data());
            std::ostringstream captured;
            int code;
            {struct Restore{std::streambuf* previous;~Restore(){std::cerr.rdbuf(previous);}} restore{std::cerr.rdbuf(captured.rdbuf())};
             code=runCheck(tif,result,int(argv.size()),argv.data(),0);}
            std::ifstream in(result/"run.txt");std::string log((std::istreambuf_iterator<char>(in)),{});
            const auto reason=captured.str();
            requireSupport(code==1&&!reason.empty()&&log.size()>=reason.size()&&log.compare(log.size()-reason.size(),reason.size(),reason)==0&&
                reason.find(badOption?"bad option":"give --fs")!=std::string::npos,"CLI --run failure reports same reason to stderr and run.txt");
        }
        std::string cubic;
        for (std::wstring interp : {L"", L"bilinear"}) {
            requireSupport(run(binary.wstring(), interp) == 0, "run saved interpolation");
            const auto ops = nlohmann::json::parse(std::ifstream(result / "plane0" / "ops.json"));
            motion::Interpolation restored;
            requireSupport(s2pview::resultInterpolation(ops, restored, err) &&
                               restored == (interp.empty() ? motion::Interpolation::Bicubic : motion::Interpolation::Bilinear),
                           "restore effective ROI interpolation");
            std::ifstream in(result / "plane0" / "data.bin", std::ios::binary);
            std::string pixels((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            requireSupport(!pixels.empty(), "read CLI movie");
            if (interp.empty())
                cubic = pixels;
            else
                requireSupport(pixels != cubic, "override changes final movie");
        }
        requireSupport(run(binary.wstring(), L"", L"file") != 0, "run repeated motion option");
        std::wstring flag = L"--mc", savedPath = binary.wstring(), mode = L"file";
        wchar_t* repeated[] = {flag.data(), savedPath.data(), flag.data(), mode.data()};
        auto exportArgs = parseExportArgs(4, repeated, 0);
        requireSupport(exportArgs.bad.empty() && exportArgs.mc == 3 && exportArgs.mcFile.empty(), "export repeated motion option");
        {
            MotionTable bad = tableData;
            bad.alongZ = true;
            bad.planes[0].frames[1].ok = false;
            const auto axis = dir.path / "bad-axis.json", dest = dir.path / "bad-axis.tif";
            requireSupport(bad.save(axis, err), "save wrong interpolation axis");
            exportArgs.mcFile = axis;
            requireSupport(exportCheck(tif, dest, exportArgs, {}) != 0 && !fs::exists(dest), "export rejects along_z on time series");
            requireSupport(run(axis.wstring(), L"") != 0, "run rejects along_z on time series");
            bad.alongZ = false;
            bad.planes[0].frames[0].ok = false;
            const auto unmeasured = dir.path / "unmeasured.json";
            requireSupport(bad.save(unmeasured, err), "save unmeasured table");
            exportArgs.mcFile = unmeasured;
            requireSupport(exportCheck(tif, dest, exportArgs, {}) != 0 && !fs::exists(dest), "export rejects unmeasured series");
            requireSupport(run(unmeasured.wstring(), L"") != 0, "run rejects unmeasured series");
        }
        plane.width = plane.height = 8;
        const auto wrong = dir.path / "wrong.json";
        requireSupport(tableData.save(wrong, err), "save different size table");
        requireSupport(run(wrong.wstring(), L"") != 0, "run rejects different size table");
        exportArgs.mcFile = wrong;
        const auto dest = dir.path / "wrong.tif";
        requireSupport(exportCheck(tif, dest, exportArgs, {}) != 0 && !fs::exists(dest), "export rejects different size table");
        for (auto log : {result / "run.txt", fs::path(dest.wstring() + L".txt")}) {
            std::ifstream inputLog(log);
            std::string message((std::istreambuf_iterator<char>(inputLog)), {});
            requireSupport(message.find("path 0") != std::string::npos && message.find("expected 16x16, table 8x8") != std::string::npos,
                           "motion table dimension diagnostic");
        }
        MotionTable stored;
        requireSupport(stored.load(binary, err) && stored.opt.interpolation == motion::Interpolation::Bicubic, "unmodified motion table");
        requireSupport(run(L"none", L"bilinear") != 0 && run(binary.wstring(), L"unknown") != 0, "reject invalid run options");
    }
    {
        MotionTable m;
        m.T = 4; m.Z = 2;
        auto& p = m.planes.emplace_back();
        p.width = p.height = 32;
        p.frames.resize(8);
        p.frames[0].ok = true;
        requireSupport(m.validateGeometry(4, 2, err) && !m.validateChannel(0, 0, 32, 32, err) &&
                       err.find("Z line 1") != std::string::npos, "time interpolation rejects unmeasured Z line");
        m.alongZ = true;
        requireSupport(!m.validateChannel(0, 0, 32, 32, err) && err.find("time line 1") != std::string::npos,
                       "Z interpolation rejects unmeasured time line");
        m.alongZ = false;
        PlainTiffWriter w;
        PlainTiffWriter::Layout l;
        l.width = l.height = 32; l.slices = 2; l.frames = 4;
        const auto in = dir.path / "motion-multi-z.tif", table = dir.path / "motion-multi-z.json";
        std::vector<uint16_t> a(1024, 9200);
        requireSupport(w.open(in, l, err), "open multi-Z fixture");
        for (int i = 0; i < 8; ++i) requireSupport(w.writePage(i, a.data(), err), "write multi-Z fixture");
        requireSupport(w.close(2, err), "close multi-Z fixture");
        ExportArgs ex;
        ex.mc = 3; ex.mcFile = table;
        const auto bad = dir.path / "bad-multi-z.tif";
        requireSupport(m.save(table, err) && exportCheck(in, bad, ex, {}) != 0 && !fs::exists(bad), "export rejects unmeasured Z line");
        p.frames[1].ok = true;
        requireSupport(m.validateChannel(0, 0, 32, 32, err) && m.save(table, err) &&
                       exportCheck(in, dir.path / "good-multi-z.tif", ex, {}) == 0, "export accepts one measured shift per line");
        m.alongZ = true;
        requireSupport(m.save(table, err) && exportCheck(in, bad, ex, {}) != 0 && !fs::exists(bad), "export rejects unmeasured time line");
        for (int t = 0; t < m.T; ++t) p.frames[size_t(t) * 2].ok = true;
        requireSupport(m.validateChannel(0, 0, 32, 32, err) && m.save(table, err) &&
                       exportCheck(in, dir.path / "good-along-z.tif", ex, {}) == 0, "export accepts measured along-Z lines");
        requireSupport(!m.validateGeometry(4, 1, err), "motion geometry rejects different dimensions");
        m.T = 1; m.alongZ = false;
        requireSupport(!m.validateGeometry(1, 2, err), "motion geometry rejects along-time on single Z stack");
        err.clear();
    }
    const auto cacheFile = cacheDir(r) / fs::u8path(r.cacheName() + "_proj_mean_overT_at0_mc2_obs5.f32");
    std::ifstream oldCache(cacheFile, std::ios::binary);
    std::string header;
    requireSupport(bool(std::getline(oldCache, header)), "read projection header");
    auto legacy = nlohmann::json::parse(header);
    legacy.erase("interpolation");
    std::string payload((std::istreambuf_iterator<char>(oldCache)), std::istreambuf_iterator<char>());
    oldCache.close();
    std::ofstream(cacheFile, std::ios::binary) << legacy.dump() << "\n" << payload;
    cached(after);
    requireSupport(hits == 1, "legacy projection matches bilinear");
    ViewProc proc;
    proc.motion = mt;
    const auto bilinearKey = proc.key();
    mt->opt.interpolation = motion::Interpolation::Bicubic;
    cached(after);
    requireSupport(hits == 0 && proc.key() != bilinearKey, "cubic projection and view keys");
    cached(after);
    requireSupport(hits == 1, "cubic projection cache hit");
    mt->opt.interpolation = motion::Interpolation::Bilinear;
    cached(after);
    requireSupport(hits == 0, "bilinear must reject cubic projection");
    ExportOptions opt;
    opt.planes = {0};
    opt.projMode = 1;
    opt.proc.motion = mt;
    ExportProgress progress;
    requireSupport(exportTiff(r, nullptr, opt, output, cancel, progress, err), "export corrected projection");
    Recording saved;
    requireSupport(saved.openTiff({output}, {}, {}, err), "read projected TIFF");
    const auto* page = saved.plane(0, 0, 0);
    requireSupport(page && page[0] == 2 && page[2] == 4 && page[3] == 0 && before.isInvalid(3, 0), "finite TIFF with missing border");

    std::vector<uint16_t> first(8, 100), second(8, 500);
    Recording movieInput;
    movieInput.tiff = true;
    movieInput.W = 4, movieInput.H = movieInput.T = 2;
    movieInput.Z = movieInput.C = movieInput.adCh = movieInput.planes = 1;
    movieInput.pagePtr = {first.data(), second.data()};
    lane.frames[1].rigid[0] = 2;
    MovieOptions movie;
    movie.planes = {0};
    movie.format = MovieOptions::kTiff16;
    movie.average = 2;
    movie.motion = mt;
    std::atomic<int> written{0};
    const auto file = dir.path / "movie.tif";
    requireSupport(writeMovie(movieInput, true, 0, movie, file, cancel, written, err), "export averaged movie");
    Recording averaged;
    requireSupport(averaged.openTiff({file}, {}, {}, err), "open averaged movie");
    const auto* last = averaged.plane(1, 0, 0);
    requireSupport(last && last[0] == 300 && last[2] == 100 && last[3] == 0, "movie averages only valid observations");
}

template<class T>
static bool sameBytes(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || !std::memcmp(a.data(), b.data(), a.size() * sizeof(T)));
}

static void compareProjection(const vproc::Projections& a, const vproc::Projections& b) {
    requireSupport(sameBytes(a.mean, b.mean) && sameBytes(a.std, b.std) && sameBytes(a.max, b.max)
                   && sameBytes(a.invalid, b.invalid), "projection bytes");
}

static void batchProjectionChecks(int frames) {
    using namespace vproc;
    Recording r;
    r.W = 65; r.H = 17; r.planes = r.adCh = 2; r.C = 4; r.Z = 3; r.T = frames;
    r.cfg.adZero = 1024;
    r.tiff = true;
    const size_t px = size_t(r.W) * r.H;
    std::vector<uint16_t> raw(px * r.C * r.Z * r.T);
    for (int t = 0; t < r.T; ++t)
        for (int z = 0; z < r.Z; ++z)
            for (int c = 0; c < r.C; ++c) {
                auto* q = raw.data() + r.pagePtr.size() * px;
                for (size_t i = 0; i < px; ++i) q[i] = uint16_t((t ? t * 20 : 20000) + z * 304 + c * 50 + i);
                r.pagePtr.push_back(z == 0 && ((t == 1 && c == 1) || (t == 2 && c >= 2) || t == 3) ? nullptr : q);
            }
    MotionTable mt;
    mt.T = frames; mt.Z = r.Z;
    auto& lane = mt.planes.emplace_back();
    lane.width = r.W; lane.height = r.H; lane.channels = {0};
    const auto grid = motion::blockGrid(r.W, r.H, 16);
    lane.bx = int(grid.cx.size()); lane.by = int(grid.cy.size()); lane.cx = grid.cx; lane.cy = grid.cy;
    lane.block = grid.block; lane.blockH = grid.blockH;
    lane.frames.resize(frames * r.Z);
    for (int t = 0; t < frames; ++t)
        for (int z = 0; z < r.Z; ++z) {
            auto& shift = lane.frames[t * r.Z + z];
            shift.ok = t != 1;
            shift.rigid[0] = float(t + 1) + (t % 2 ? 0.25f : 0.f);
            shift.dx.assign(lane.bx * lane.by, 0.f);
            shift.dy.assign(lane.bx * lane.by, 0.f);
            if (t % 2 && !shift.dy.empty()) shift.dy.front() = 0.5f;
        }
    for (int scenario = 0; scenario < 8; ++scenario)
        for (int mask = 1; mask <= 7; ++mask) {
            const bool modes[] = {bool(mask & 1), bool(mask & 2), bool(mask & 4)};
            const bool overT = scenario != 1;
            const int maxFrames = scenario == 2 ? 4 : 0;
            const int z = scenario == 6 ? 1 : 0;
            MotionTable empty;
            auto& motion = scenario == 6 ? empty : mt;
            std::atomic<bool> stop{scenario == 3};
            Projections ref;
            for (int batch : {1, 2, 3}) {
                ProjectionTestOptions opt;
                opt.batchLimit = batch;
                opt.trackProgress = true;
                opt.stopAt = scenario == 4 ? 3 : -1;
                opt.failReduceSetupAt = scenario == 7 && batch > 1 ? batch : -1;
                opt.failDecodeAt = scenario == 5 && batch > 1 ? batch : -1;
                std::atomic<int> progress{-1};
                auto got = projectAllForTest(r, overT, 0, z, modes, motion, &stop, &progress, maxFrames, opt);
                const int end = stop ? -1 : scenario == 4 ? 3 : projFrames(r, overT, maxFrames);
                requireSupport(progress == end && std::is_sorted(opt.committed.begin(), opt.committed.end()), "committed prefix");
                if (batch > 1 && !stop && opt.threads >= batch) {
                    requireSupport(opt.batchSize == batch, "batch selection");
                    if (scenario == 5 || scenario == 7) {
                        requireSupport(opt.resumedAt == batch, "resume uncommitted batch");
                        std::vector<int> commits{batch};
                        for (int k = batch + 1; k <= end; ++k) commits.push_back(k);
                        requireSupport(opt.committed == commits, "fallback progress sequence");
                    }
                }
                if (scenario == 6) requireSupport(got.invalid.empty(), "fully observed projection");
                if (batch == 1) { ref = std::move(got); continue; }
                compareProjection(ref, got);
                for (int mode : {1, 2, 3}) {
                    if (got.of(mode).empty()) continue;
                    auto display = got.takeForDisplay(mode);
                    for (size_t i = 0; i < display.size(); ++i)
                        requireSupport(!finiteBits(display[i]) == (!ref.invalid.empty() && ref.invalid[i]), "display NaN");
                }
            }
        }
}

static void projectionSupportChecks() {
    using namespace vproc;
    {
        Recording r;
        r.W = r.H = 2048;
        r.Z = r.C = r.adCh = r.planes = 1;
        r.T = 7;
        r.tiff = true;
        MotionTable mt;
        const bool modes[] = {false, false, false};
        ProjectionTestOptions opt;
        opt.stopAt = 1;
        requireSupport(r.canReadPlanes(), "direct projection fixture");
        projectAllForTest(r, true, 0, 0, modes, mt, nullptr, nullptr, 0, opt);
        if (opt.threads >= 2) {
            constexpr size_t budget = size_t(128) << 20;
            requireSupport(opt.slotBytes >= size_t(3) * r.W * r.H * sizeof(uint16_t), "direct reader budget");
            requireSupport(opt.batchSize == std::min<int>(opt.threads, int(budget / opt.slotBytes)) &&
                           opt.batchSize <= 5, "direct reader batch limit");
        }
    }
    for (std::vector<int> seq : {std::vector<int>{300, 2, 4, 3},
                                 {300, 2, 4, -1}, {300, 2, -1, -1},
                                 {300, 2, 4, 3, 1, 5, -1}, {300, 2, 4, 3, 1, -1, -1},
                                 {300, 2, 4, 3, -1, -1, -1}, {1, -1, 9, 5},
                                 {1, -1, 9, 3, -1, 7, 5},
                                 {1, -1, 9, 3, -1, 7, 5, 11},
                                 {1, -1, 9, -1, -1},
                                 {-1, -1, 9, -1, -1},
                                 {-1, -1, -1, -1, -1}}) {
        Recording r;
        r.W = r.H = r.adCh = r.C = r.planes = r.Z = 1;
        r.T = int(seq.size());
        r.tiff = true;
        MotionTable mt;
        mt.T = r.T;
        mt.Z = 1;
        auto& lane = mt.planes.emplace_back();
        lane.width = lane.height = 1;
        lane.frames.resize(r.T);
        std::vector<uint16_t> raw(seq.size());
        std::vector<int> valid;
        for (int t = 0; t < r.T; ++t) {
            raw[t] = uint16_t(seq[t] < 0 ? 999 : seq[t]);
            r.pagePtr.push_back(&raw[t]);
            lane.frames[t].ok = true;
            lane.frames[t].rigid[0] = seq[t] < 0;
            if (seq[t] >= 0) valid.push_back(seq[t]);
        }
        const bool modes[] = {true, true, true};
        auto p = projectAll(r, true, 0, 0, modes, &mt, nullptr, nullptr);
        for (int batch : {2, 3}) {
            ProjectionTestOptions opt;
            opt.batchLimit = batch;
            compareProjection(p, projectAllForTest(r, true, 0, 0, modes, mt, nullptr, nullptr, 0, opt));
        }
        requireSupport(valid.empty() == (!p.invalid.empty() && p.invalid[0]), "projected mask");
        double mean = 0, sd = 0;
        for (int x : valid) mean += x;
        mean /= std::max<size_t>(1, valid.size());
        for (int x : valid) sd += (x - mean) * (x - mean);
        sd = valid.size() > 1 ? std::sqrt(sd / (valid.size() - 1)) : 0;
        const int k = maxMedian(r.T, true);
        int mx = 0;
        if (int(valid.size()) < k) {
            if (!valid.empty()) mx = *std::max_element(valid.begin(), valid.end());
        } else
            for (size_t end = k; end <= valid.size(); ++end) {
                std::vector<int> window(valid.begin() + end - k, valid.begin() + end);
                std::sort(window.begin(), window.end());
                mx = std::max(mx, window[k / 2]);
            }
        requireSupport(std::abs(p.mean[0] - mean) < 1e-5 && std::abs(p.std[0] - sd) < 1e-5 && p.max[0] == mx, "valid rolling statistics");
        auto values = p.takeForDisplay(1);
        Frame f;
        requireSupport(planeFrame(r, 0, 0, 0, &values, f) && f.isInvalid(0, 0) == valid.empty(), "projection to frame");
        requireSupport(planeFrame(r, 0, 0, 0, nullptr, f) && !f.hasInvalid(), "reuse for raw frame");
    }
    {
        Recording r;
        r.W = 3; r.H = 2; r.adCh = 2; r.C = 2; r.planes = 1; r.Z = 1; r.T = 4; r.tiff = true;
        const size_t px = size_t(r.W) * size_t(r.H);
        std::vector<uint16_t> ch0(size_t(r.T) * px);
        for (int t = 0; t < r.T; ++t) {
            for (size_t i = 0; i < px; ++i) ch0[size_t(t) * px + i] = uint16_t(100 + t * 10 + i);
            r.pagePtr.push_back(ch0.data() + size_t(t) * px);
            r.pagePtr.push_back(nullptr);
        }
        const bool modes[] = {true, true, true};
        const auto p = projectAll(r, true, 0, 0, modes, nullptr, nullptr, nullptr);
        requireSupport(p.invalid.size() == px * 2, "raw missing signal mask size");
        for (size_t i = 0; i < px; ++i) {
            requireSupport(p.invalid[i] == 0 && p.invalid[px + i] == 1, "raw missing signal mask values");
            requireSupport(p.mean[px + i] == 0.f && p.std[px + i] == 0.f && p.max[px + i] == 0.f,
                           "raw missing signal zero accumulators");
        }
        for (int mode : {1, 2, 3}) {
            auto copy = p;
            const auto disp = copy.takeForDisplay(mode);
            for (size_t i = 0; i < px; ++i)
                requireSupport(finiteBits(disp[i]) && !finiteBits(disp[px + i]), "raw missing signal display NaN");
        }
    }
}

static void checks() {
    spatialSupportChecks();
    projectionFileChecks();
    averageSupportChecks();
    warpSupportChecks();
    traceSupportChecks();
    projectionSupportChecks();
    batchProjectionChecks(4);
    batchProjectionChecks(7);
    kernelPeakChecks();
    alignTableChecks();
    size_t roundingChecks = 0;
    const int savedRounding = std::fegetround();
    for (int mode : {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
        if (std::fesetround(mode)) throw std::runtime_error("cannot set floating-point rounding mode");
        for (int i = -32769; i <= 32768; ++i) {
            const double half = double(i) + 0.5;
            for (double v : {double(i), half, std::nextafter(half,-INFINITY), std::nextafter(half,INFINITY)}) {
                const int16_t expected = int16_t(std::clamp<long>(std::lround(v),-32768,32767));
                if (vproc::roundToInt16(v) != expected) throw std::runtime_error("rounding boundary mismatch");
                ++roundingChecks;
            }
            const double values[]={0,half,std::nextafter(half,-INFINITY),std::nextafter(half,INFINITY),
                -half,-std::nextafter(half,-INFINITY),-std::nextafter(half,INFINITY),double(i),double(i+1),0};
            int16_t packed[11]; std::fill_n(packed,11,int16_t(1234));
            vproc::roundToInt16Batch(values+1,packed+1,9);
            for(int lane=0;lane<9;++lane) {
                if(packed[lane+1]!=int16_t(std::clamp<long>(std::lround(values[lane+1]),-32768,32767)))
                    throw std::runtime_error("packed rounding boundary mismatch");
                ++roundingChecks;
            }
            if(packed[0]!=1234 || packed[10]!=1234) throw std::runtime_error("packed rounding bounds write");
        }
        for (double v : {-1e6,1e6,-std::numeric_limits<double>::infinity(),std::numeric_limits<double>::infinity(),std::numeric_limits<double>::quiet_NaN()}) {
            const int16_t expected = int16_t(std::clamp<long>(std::lround(v),-32768,32767));
            if (vproc::roundToInt16(v) != expected) throw std::runtime_error("exceptional rounding mismatch");
            ++roundingChecks;
        }
        const double exceptional[]={0.5,-0.5,std::numeric_limits<double>::quiet_NaN(),1e6,
            -std::numeric_limits<double>::infinity(),32767,32767.5,-32768,-32768.5,0,1,-1,0.49,-0.49,2.5,-2.5,0};
        for(int n=0;n<=17;++n) {
            int16_t packed[19]; std::fill_n(packed,19,int16_t(1234));
            vproc::roundToInt16Batch(exceptional,packed+1,n);
            for(int lane=0;lane<n;++lane) {
                if(packed[lane+1]!=int16_t(std::clamp<long>(std::lround(exceptional[lane]),-32768,32767)))
                    throw std::runtime_error("packed exceptional/tail mismatch");
                ++roundingChecks;
            }
            if(packed[0]!=1234 || packed[n+1]!=1234) throw std::runtime_error("packed rounding tail write");
        }
    }
    std::fesetround(savedRounding);
    motion::ThreadPool serial(1), parallel(4);
    const std::array<std::array<int, 3>, 10> sizes{{{1,1,1},{0,-2,2},{3,1,1},{1,5,1},{1,1,5},
        {3,3,3},{4,2,2},{7,7,5},{9,3,7},{15,1,1}}};
    const std::array<std::array<float, 3>, 9> sigmas{{{0,0,0},{-1,0,0},{1,0,0},{0,1.25f,0},
        {0,0,2},{0.5f,1.25f,0.75f},{3,2,4},{0.01f,0.01f,0.01f},{1,1,1}}};
    const std::array<std::array<int, 4>, 10> shapes{{{1,1,1,1},{1,7,3,2},{9,1,2,1},{7,5,1,2},
        {17,13,5,2},{65,37,5,1},{257,3,3,2},{5,9,19,3},{1,1,9,3},{2,17,9,2}}};
    for (const auto& shape : shapes) for (int pattern = 0; pattern < 5; ++pattern) {
        const Stack original = image(shape[0], shape[1], shape[2], shape[3], pattern);
        for (const auto& size : sizes) {
            Stack ref = original;
            view_reference::median3d(ref, size.data(), serial, cancel);
            for (motion::ThreadPool* pool : {&serial, &parallel}) {
                Stack got = original;
                vproc::median3d(got, size.data(), *pool, cancel);
                equal(ref, got, "median");
            }
        }
        for (const auto& sigma : sigmas) {
            Stack ref = original;
            view_reference::gauss3d(ref, sigma.data(), serial, cancel);
            for (motion::ThreadPool* pool : {&serial, &parallel}) {
                Stack got = original;
                vproc::gauss3d(got, sigma.data(), *pool, cancel);
                equal(ref, got, "gaussian");
            }
        }
        for (int mode : {0,1,2}) {
            Frame ref, got;
            view_reference::project(original, mode, ref);
            vproc::project(original, mode, got);
            equal(ref, got, "projection");
        }
        {  // mode 3 is the standard deviation (n - 1) since 2026-10-29: against it computed here, lround's rounding
            Frame ref = original[0], got;
            const size_t n = ref.pixels.size();
            const double k = double(original.size());
            for (size_t i = 0; i < n; ++i) {
                double s = 0, q = 0;
                for (const Frame& f : original) s += f.pixels[i], q += double(f.pixels[i]) * f.pixels[i];
                const double v = k > 1 ? std::sqrt(std::max(0.0, (q - s * s / k) / (k - 1))) : 0.0;
                ref.pixels[i] = int16_t(std::clamp<long>(std::lround(v), -32768, 32767));
            }
            vproc::project(original, 3, got);
            equal(ref, got, "projection std");
        }
        Stack ref = original, got = original;
        const int size[] = {4,3,2}; const float sigma[] = {0.7f,1.2f,0.8f};
        view_reference::median3d(ref, size, serial, cancel);
        view_reference::gauss3d(ref, sigma, serial, cancel);
        vproc::median3d(got, size, parallel, cancel);
        vproc::gauss3d(got, sigma, parallel, cancel);
        equal(ref, got, "filter chain");
        cancel = true;
        got = original;
        vproc::median3d(got, size, parallel, cancel);
        vproc::gauss3d(got, sigma, parallel, cancel);
        equal(original, got, "pre-cancelled"); cancel = false;
    }
    for (Stack bad : {Stack{}, image(0,3,2,1), image(3,3,2,1)}) {
        if (!bad.empty() && bad[0].width) ++bad.back().width;
        Stack ref = bad, got = bad;
        const int size[] = {3,3,3}; const float sigma[] = {1,1,1};
        vproc::median3d(got, size, parallel, cancel);
        vproc::gauss3d(got, sigma, parallel, cancel);
        equal(ref, got, "invalid stack");
        Frame sentinel = image(1,1,1,1)[0], out = sentinel;
        vproc::project(bad, 1, out); equal(sentinel, out, "invalid projection");
    }
    for (Stack empty : {image(3,0,2,1), image(3,3,2,0)}) {
        Stack got = empty;
        const int size[] = {3,3,3}; const float sigma[] = {1,1,1};
        vproc::median3d(got, size, parallel, cancel);
        vproc::gauss3d(got, sigma, parallel, cancel);
        equal(empty, got, "zero height/channels");
    }
    // Different seeds and rounding-sensitive signals, including repeated ring wraps.
    for (int width : {8,9,10,11,16,17,18,19,31,32,33,65,67}) {
        for (int pattern : {0,1,2,3,4}) {
            Stack ref=image(width,17,7,2,pattern,uint32_t(width*7919)), got=ref;
            const int size[]={3,3,3};
            view_reference::median3d(ref,size,serial,cancel);
            vproc::median3d(got,size,parallel,cancel);
            equal(ref,got,"median SIMD boundaries and tails");
        }
    }
    for (uint32_t seed = 1; seed <= 8; ++seed) {
        const float sigma[] = {float(seed)/4,0.625f,1.75f};
        const int size[] = {3,5,3};
        Stack ref = image(37,19,9,2,0,seed), got = ref;
        view_reference::median3d(ref, size, serial, cancel);
        vproc::median3d(got, size, parallel, cancel);
        equal(ref, got, "seeded median");
        view_reference::gauss3d(ref, sigma, serial, cancel);
        vproc::gauss3d(got, sigma, parallel, cancel);
        equal(ref, got, "seeded gaussian");
    }
    // Half-integers must round away from zero for projections.
    for (int value : {-32768,-2,-1,0,1,32766}) {
        Stack input = image(3,1,2,1);
        std::fill(input[0].pixels.begin(), input[0].pixels.end(), int16_t(value));
        std::fill(input[1].pixels.begin(), input[1].pixels.end(), int16_t(value+1));
        Frame ref,got;
        view_reference::project(input,1,ref); vproc::project(input,1,got);
        equal(ref,got,"half-integer mean");
    }
    {
        Stack ref=image(1,2,3,1), got=ref;
        const int size[]={1,65,65};
        view_reference::median3d(ref,size,serial,cancel);
        vproc::median3d(got,size,parallel,cancel);
        equal(ref,got,"narrow large histogram");
    }
    // Replicated samples count too: the full neighborhood, not image size,
    // decides whether 16-bit histogram counters can represent every bucket.
    for (int count : {65535,65537}) for (int pattern : {0,1,2}) {
        Stack input=image(3,count==65535 ? 5 : 2,count==65535 ? 2 : 1,1);
        if(pattern) for(Frame& f:input)
            std::fill(f.pixels.begin(),f.pixels.end(),int16_t(pattern==1 ? -32768 : 32767));
        Stack ref=input,got=input;
        const int smallCounterSize[]={3,5,4369};
        const int wideCounterSize[]={1,65537,1};
        const int* size=count==65535 ? smallCounterSize : wideCounterSize;
        view_reference::median3d(ref,size,serial,cancel);
        vproc::median3d(got,size,parallel,cancel);
        equal(ref,got,"histogram counter boundary");
    }
    {
        MEMORYSTATUSEX memory{sizeof(memory)};
        GlobalMemoryStatusEx(&memory);
        if(memory.ullAvailPhys < 3ull*1024*1024*1024) throw std::runtime_error("mean-bound test needs 3 GiB free RAM headroom");
        // Frame pixels are page-aligned: use ONE serially reused stack even though
        // the logical volume has only 128 KiB of pixels. No comparison copy.
        Stack many=image(1,1,65536,1);
        for(size_t count : {size_t(65536),size_t(65537)}) {
            if(many.size()<count) many.push_back(image(1,1,1,1)[0]);
            auto verifyMean = [&](int expected, const char* label) {
                Frame ref,prior,got;
                view_reference::project(many,1,ref);
                view_stage1::project(many,1,prior);
                vproc::project(many,1,got);
                equal(ref,prior,label); equal(ref,got,label);
                if(got.pixels[0]!=expected) throw std::runtime_error(label);
            };
            for(int value : {-32768,32767}) {
                for(Frame& f : many) f.pixels[0]=int16_t(value);
                verifyMean(value,"65536/65537 signed mean bound");
            }
            for(size_t z=0;z<many.size();++z) many[z].pixels[0] = z%2 ? 32767 : -32768;
            if(count==65536) verifyMean(-1,"int32 exact negative half");
            else {
                many.back().pixels[0]=0; verifyMean(0,"double just above negative half");
                many.back().pixels[0]=-1; verifyMean(-1,"double just below negative half");
            }
        }
    }
    // Cancellation can arrive after dispatch; returning must join every worker.
    for (bool gaussian : {false,true}) {
        Stack work = image(256,256,8,1);
        const int size[] = {15,15,5}; const float sigma[] = {3,3,2};
        std::thread stopper([] { std::this_thread::sleep_for(std::chrono::milliseconds(2)); cancel = true; });
        if (gaussian) vproc::gauss3d(work,sigma,parallel,cancel);
        else vproc::median3d(work,size,parallel,cancel);
        stopper.join();
        Stack snapshot = work;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        equal(snapshot,work,"cancelled workers joined");
        cancel = false;
    }
    PROCESS_MEMORY_COUNTERS testMemory{};
    GetProcessMemoryInfo(GetCurrentProcess(), &testMemory, sizeof(testMemory));
    std::printf("PASS: %d frame comparisons; exact pixels and metadata, 1/4 threads; %zu rounding boundaries; peak %.2f MiB\n",
        comparisons, roundingChecks, double(testMemory.PeakWorkingSetSize)/(1024*1024));
}

struct Case { const char* name; int w,h,z,c; int size[3]; float sigma[3]; int mode; };
static const Case cases[] = {
    {"median3",256,256,16,2,{3,3,3},{},0},
    {"median7",256,256,16,2,{7,7,5},{},0},
    {"median2d",512,512,1,1,{7,7,1},{},0},
    {"median_narrow",1,512,32,1,{7,7,5},{},0},
    {"median_deep",64,64,64,1,{7,7,5},{},0},
    {"gauss",512,512,16,2,{}, {1.5f,1.5f,1},0},
    {"gauss_x",512,512,16,2,{}, {1.5f,0,0},0},
    {"gauss_y",512,512,16,2,{}, {0,1.5f,0},0},
    {"gauss_z",512,512,16,2,{}, {0,0,1},0},
    {"gauss_round",512,512,16,2,{}, {0.01f,0.01f,0.01f},0},
    {"gauss_deep",64,64,64,1,{}, {1.5f,1.5f,1},0},
    {"gauss2d",1024,512,1,1,{}, {2,2,0},0},
    {"mean",512,512,16,2,{}, {},1},
    {"max",512,512,16,2,{}, {},2},
    {"chain",256,256,16,2,{7,7,5},{1.5f,1.5f,1},1}
};
static uint64_t checksum(const Frame& f) {
    uint64_t hash = 14695981039346656037ull;
    for (int16_t v : f.pixels) hash = (hash ^ uint16_t(v)) * 1099511628211ull;
    return hash;
}
static uint64_t checksum(const Stack& st) {
    uint64_t hash = 14695981039346656037ull;
    for (const Frame& f : st) for (int16_t v : f.pixels) hash = (hash ^ uint16_t(v)) * 1099511628211ull;
    return hash;
}
static void fixture(const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    Stack input = image(37,19,5,2,3);
    for (Frame& f : input) for (int16_t& v : f.pixels) v += 5000;
    PlainTiffWriter writer;
    PlainTiffWriter::Layout layout;
    layout.width=37; layout.height=19; layout.channels=2; layout.slices=5;
    std::string error;
    if(!writer.open(directory/"input.tif",layout,error)) throw std::runtime_error(error);
    for(int z=0;z<5;++z) for(int c=0;c<2;++c)
        if(!writer.writePage(writer.pageIndex(c,z,0),reinterpret_cast<const uint16_t*>(input[size_t(z)].channel(c)),error))
            throw std::runtime_error(error);
    if(!writer.close(5,error)) throw std::runtime_error(error);
    motion::ThreadPool pool(1);
    const int size[]={4,3,2}; const float sigma[]={0.7f,1.2f,0.8f};
    view_reference::median3d(input,size,pool,cancel);
    view_reference::gauss3d(input,sigma,pool,cancel);
    for(int mode : {1,2}) {
        Frame out;
        view_reference::project(input,mode,out);
        std::ofstream file(directory/(mode==1 ? "mean.raw" : "max.raw"),std::ios::binary);
        file.write(reinterpret_cast<const char*>(out.pixels.data()),std::streamsize(out.pixels.size()*sizeof(int16_t)));
        if(!file) throw std::runtime_error("fixture write failed");
    }
    std::puts("Wrote bounded 37x19x5, 2-channel viewer export fixture and scalar-oracle pixels");
}
static void benchmark(const Case& c, int implementation, int threads, int repeats, int pattern) {
    motion::ThreadPool pool(threads);
    // One work volume, regenerated outside timing. No retained comparison volume.
    auto run = [&](Stack& st, Frame& out) {
        if (c.size[0]) {
            if (implementation==0) view_reference::median3d(st,c.size,pool,cancel);
            else if (implementation==1) view_stage1::median3d(st,c.size,pool,cancel);
            else vproc::median3d(st,c.size,pool,cancel);
        }
        if (c.sigma[0] || c.sigma[1] || c.sigma[2]) {
            if (implementation==0) view_reference::gauss3d(st,c.sigma,pool,cancel);
            else if (implementation==1) view_stage1::gauss3d(st,c.sigma,pool,cancel);
            else vproc::gauss3d(st,c.sigma,pool,cancel);
        }
        if (c.mode) {
            if (implementation==0) view_reference::project(st,c.mode,out);
            else if (implementation==1) view_stage1::project(st,c.mode,out);
            else vproc::project(st,c.mode,out);
        }
    };
    { Stack warm = image(c.w,c.h,c.z,c.c,pattern); Frame out; run(warm,out); }
    std::vector<double> ms;
    uint64_t hash = 0;
    for (int repeat=0; repeat<repeats; ++repeat) {
        Stack st = image(c.w,c.h,c.z,c.c,pattern);
        Frame out;
        auto begin = std::chrono::steady_clock::now(); run(st,out);
        ms.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count());
        uint64_t next = c.mode ? checksum(out) : checksum(st);
        if (repeat && hash != next) throw std::runtime_error("nondeterministic benchmark");
        hash = next;
    }
    std::sort(ms.begin(),ms.end());
    PROCESS_MEMORY_COUNTERS memory{};
    GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory));
    std::printf("%s,%s,%d,%d,%d,%d,%d,%d,%d,%.3f,%.3f,%.3f,%llu,%.3f\n", c.name,
        implementation==0 ? "reference" : implementation==1 ? "stage1" : "optimized",c.w,c.h,c.z,c.c,pool.size(),repeats,pattern,ms[ms.size()/2],ms.front(),ms.back(),
        static_cast<unsigned long long>(hash),double(memory.PeakWorkingSetSize)/(1024*1024));
}
// A small image with the default options (2026-11-09): 64 x 64, 100 frames moved +10 / -10 / 0 / 0 px in x,
// noise +-300. The spread reference's search there is +-6 (10 % of the side); widening the rest it is compared with
// turned its alignments down, unaligned frames went into it, and 29 frames were left uncorrected.
static void smallImageDefaultChecks() {
    const int W = 64, H = 64, C = 128, T = 100;
    const int moves[4] = {10, -10, 0, 0};
    const std::vector<float> canvas = motion::testImage(C, C, 1);
    auto get = [&](int t, int, Frame& f) {
        const int x0 = (C - W) / 2 + moves[t % 4], y0 = (C - H) / 2;
        std::mt19937 rng(uint32_t(100 + t));
        std::uniform_int_distribution<int> noise(-300, 300);
        f.width = W, f.height = H, f.channels = 1, f.index = t;
        f.pixels.resize(size_t(W) * H);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) f.pixels[size_t(y) * W + x] = int16_t(8192 + std::lround(canvas[size_t(y0 + y) * C + x0 + x]) + noise(rng));
        return true;
    };
    motion::ThreadPool pool(2);
    std::vector<vproc::PlaneMotion> pm;
    std::atomic<int> done{0};
    std::string err;
    if (!vproc::measureLanes(0, T, 1, false, vproc::MotionOptions{}, {}, get, pool, pm, cancel, done, err) || pm.size() != 1)
        throw std::runtime_error("small image: measureLanes failed: " + err);
    int trusted = 0;
    double sum = 0, sum2 = 0;  // the shift + the move: the same for every frame (the reference's own place)
    for (int t = 0; t < T; ++t) {
        const vproc::PlaneMotion::Shift& s = pm[0].frames[size_t(t)];
        if (!s.ok) continue;
        ++trusted;
        const double r = s.rigid[0] + moves[t % 4];
        sum += r, sum2 += r * r;
    }
    const double sd = trusted > 1 ? std::sqrt(std::max(0.0, sum2 / trusted - (sum / trusted) * (sum / trusted))) : 99;
    std::printf("small image (64 x 64, default options): %d / %d frames trusted, shift - move SD %.3f px\n", trusted, T, sd);
    if (trusted != T || sd > 0.5) throw std::runtime_error("small image: frames left uncorrected or misplaced with the default options");
}
// A small range with the first frames' reference (2026-11-09): 256 x 256, 12 frames moved +6 / -6 / 0 / 0 px
// in x, noise +-300, sigma 1.15, rigid +-14. The reference's own alignment took the +-14 too (the earlier version:
// always +-40), turned the moved frames down, and left them unaligned in it: 6 of 12 then uncorrected.
static void firstReferenceSmallRangeChecks() {
    const int W = 256, C = 320, T = 12;
    const int moves[4] = {6, -6, 0, 0};
    const std::vector<float> canvas = motion::testImage(C, C, 1);
    auto get = [&](int t, int, Frame& f) {
        const int x0 = (C - W) / 2 + moves[t % 4], y0 = (C - W) / 2;
        std::mt19937 rng(uint32_t(100 + t));
        std::uniform_int_distribution<int> noise(-300, 300);
        f.width = W, f.height = W, f.channels = 1, f.index = t;
        f.pixels.resize(size_t(W) * W);
        for (int y = 0; y < W; ++y)
            for (int x = 0; x < W; ++x) f.pixels[size_t(y) * W + x] = int16_t(8192 + std::lround(canvas[size_t(y0 + y) * C + x0 + x]) + noise(rng));
        return true;
    };
    motion::ThreadPool pool(2);
    for (const bool nr : {false, true}) {
        vproc::MotionOptions o;
        o.nonrigid = nr, o.spreadRef = false, o.smoothSigma = 1.15, o.maxRigid = 14;
        std::vector<vproc::PlaneMotion> pm;
        std::atomic<int> done{0};
        std::string err;
        if (!vproc::measureLanes(0, T, 1, false, o, {}, get, pool, pm, cancel, done, err) || pm.size() != 1)
            throw std::runtime_error("first reference: measureLanes failed: " + err);
        int trusted = 0;
        double sum = 0, sum2 = 0;
        for (int t = 0; t < T; ++t) {
            const vproc::PlaneMotion::Shift& s = pm[0].frames[size_t(t)];
            if (!s.ok) continue;
            ++trusted;
            const double r = s.rigid[0] + moves[t % 4];
            sum += r, sum2 += r * r;
        }
        const double sd = trusted > 1 ? std::sqrt(std::max(0.0, sum2 / trusted - (sum / trusted) * (sum / trusted))) : 99;
        std::printf("first reference, rigid +-14, sigma 1.15, %s: %d / %d frames trusted, shift - move SD %.3f px\n", nr ? "nonrigid" : "rigid",
                    trusted, T, sd);
        if (trusted != T || sd > 0.5) throw std::runtime_error("first reference: a small range left frames moved within it uncorrected");
    }
}
// The motion correction's search range (MotionOptions::maxRigid / maxBlock, 2026-11-09): a frame moved 60 px is not
// found within +-40 px and is within +-80; a 1 px move is found within +-3 (no frame was trusted with a
// search of +-6 or less); the range goes to <name>_motion.json and back; an older file reads as 40 / 6.
static void motionRangeChecks() {
    const int W = 256, H = 256, S = 64, T = 12, kMoved = 10;
    int ox = 60, oy = -12;  // frames kMoved.. cut this far from the others
    const std::vector<float> canvas = motion::testImage(W + 2 * S, H + 2 * S, 7);
    auto get = [&](int t, int, Frame& f) {
        const int x0 = S + (t >= kMoved ? ox : 0), y0 = S + (t >= kMoved ? oy : 0);
        f.width = W, f.height = H, f.channels = 1, f.index = t;
        f.pixels.resize(size_t(W) * H);
        uint32_t seed = 0x9e3779b9u + uint32_t(t);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                seed ^= seed << 13, seed ^= seed >> 17, seed ^= seed << 5;
                f.pixels[size_t(y) * W + x] = int16_t(8192 + std::lround(canvas[size_t(y0 + y) * (W + 2 * S) + x0 + x]) + int(seed % 21) - 10);
            }
        return true;
    };
    motion::ThreadPool pool(2);
    auto run = [&](int maxRigid, bool nonrigid = false, int maxBlock = 6) {
        vproc::MotionOptions o;
        o.nonrigid = nonrigid, o.block = 64, o.refFrames = 8, o.spreadRef = false, o.maxRigid = maxRigid, o.maxBlock = maxBlock;
        std::vector<vproc::PlaneMotion> pm;
        std::atomic<int> done{0};
        std::string err;
        if (!vproc::measureLanes(0, T, 1, false, o, {}, get, pool, pm, cancel, done, err) || pm.size() != 1)
            throw std::runtime_error("motion range: measureLanes failed: " + err);
        return pm[0];
    };
    auto found = [&](const vproc::PlaneMotion::Shift& s) {  // the move measured (shift = -offset)
        return s.ok && std::abs(s.rigid[0] + ox) < 1 && std::abs(s.rigid[1] + oy) < 1;
    };
    const vproc::PlaneMotion narrow = run(40), wide = run(80);
    for (int t = 0; t < kMoved; ++t)
        if (!wide.frames[size_t(t)].ok || std::abs(wide.frames[size_t(t)].rigid[0]) > 1 || std::abs(wide.frames[size_t(t)].rigid[1]) > 1)
            throw std::runtime_error("motion range: an unmoved frame measured as moved");
    for (int t = kMoved; t < T; ++t) {
        const vproc::PlaneMotion::Shift &a = narrow.frames[size_t(t)], &b = wide.frames[size_t(t)];
        std::printf("motion range: frame %d moved %+d %+d px: +-40 %s (%+.2f %+.2f), +-80 %s (%+.2f %+.2f)\n", t, ox, oy,
                    a.ok ? "trusted" : "not trusted", a.rigid[0], a.rigid[1], b.ok ? "trusted" : "not trusted", b.rigid[0], b.rigid[1]);
        if (found(a)) throw std::runtime_error("motion range: found beyond +-40 px");
        if (!found(b)) throw std::runtime_error("motion range: not found within +-80 px");
    }
    // A small search: every frame trusted, the 1 px move found (rigid; nonrigid with blocks searched +-1).
    ox = 1, oy = -1;
    for (const bool nr : {false, true}) {
        const vproc::PlaneMotion p = nr ? run(3, true, 1) : run(3);
        int trusted = 0;
        for (int t = 0; t < T; ++t) {
            const vproc::PlaneMotion::Shift& s = p.frames[size_t(t)];
            trusted += s.ok;
            const bool right = t >= kMoved ? found(s) : s.ok && std::abs(s.rigid[0]) < 0.5 && std::abs(s.rigid[1]) < 0.5;
            if (!right) {
                char m[160];
                std::snprintf(m, sizeof m, "motion range: +-3 %s, frame %d: %s %+.2f %+.2f", nr ? "nonrigid" : "rigid", t,
                              s.ok ? "trusted" : "not trusted", s.rigid[0], s.rigid[1]);
                throw std::runtime_error(m);
            }
        }
        std::printf("motion range: +-3 px %s, a 1 px move: %d / %d frames trusted, frame %d at %+.2f %+.2f\n", nr ? "nonrigid (blocks +-1)" : "rigid",
                    trusted, T, kMoved, p.frames[size_t(kMoved)].rigid[0], p.frames[size_t(kMoved)].rigid[1]);
    }
    // The range in the file and back.
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "neo2p_view_process_test";
    std::filesystem::create_directories(dir);
    vproc::MotionTable m;
    m.opt.interpolation = motion::Interpolation::Bicubic;
    m.opt.nonrigid = true, m.opt.maxRigid = 80, m.opt.maxBlock = 12, m.T = T, m.Z = 1;
    m.planes.push_back(wide);
    std::string err;
    vproc::MotionTable back;
    if (!m.save(dir / "range_motion.json", err) || !back.load(dir / "range_motion.json", err))
        throw std::runtime_error("motion range: save / load: " + err);
    if (back.opt.interpolation != m.opt.interpolation) throw std::runtime_error("motion interpolation round trip");
    if (back.opt.maxRigid != 80 || back.opt.maxBlock != 12) throw std::runtime_error("motion range: not kept in the file");
    // The .f32 beside the .json (neo2p's layout): read first, the same table as the .json's; a .json written
    // again since wins over it; without the .json the .f32 alone; the numbers in the .json in their shortest form.
    {
        m.planes.push_back(run(80, true));  // a nonrigid plane too, so that the blocks go through the file
        if (!m.save(dir / "range_motion.json", err) || !back.load(dir / "range_motion.json", err))
            throw std::runtime_error("motion f32: save / load: " + err);
        auto same = [](const vproc::MotionTable& a, const vproc::MotionTable& b) {
            if (a.T != b.T || a.Z != b.Z || a.planes.size() != b.planes.size() || a.opt.maxRigid != b.opt.maxRigid ||
                a.opt.interpolation != b.opt.interpolation || a.opt.nonrigid != b.opt.nonrigid || a.opt.block != b.opt.block)
                return false;
            for (size_t k = 0; k < a.planes.size(); ++k) {
                const vproc::PlaneMotion &p = a.planes[k], &q = b.planes[k];
                if (p.bx != q.bx || p.by != q.by || p.cx != q.cx || p.cy != q.cy || p.frames.size() != q.frames.size()) return false;
                for (size_t t = 0; t < p.frames.size(); ++t) {
                    const auto &s = p.frames[t], &u = q.frames[t];
                    if (s.ok != u.ok || (s.ok && (s.rigid[0] != u.rigid[0] || s.rigid[1] != u.rigid[1] || s.dx != u.dx || s.dy != u.dy ||
                                                  s.good != u.good)))
                        return false;
                }
            }
            return true;
        };
        const std::filesystem::path js = dir / "range_motion.json", fb = dir / "range_motion.f32";
        if (!std::filesystem::exists(fb)) throw std::runtime_error("motion f32: not written");
        vproc::MotionTable viaJson;
        std::filesystem::rename(fb, dir / "aside.f32");
        if (!viaJson.load(js, err)) throw std::runtime_error("motion f32: the .json alone: " + err);
        std::filesystem::rename(dir / "aside.f32", fb);
        if (!same(back, viaJson)) throw std::runtime_error("motion f32: not the .json's table");
        for (const auto &file : {js, fb}) {
            std::ifstream in(file, std::ios::binary);
            std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            const auto tag = data.find("bicubic");
            requireSupport(tag != std::string::npos, "saved interpolation tag");
            const auto bad = dir / ("invalid_mode" + file.extension().string());
            data.replace(tag, 7, "unknown");
            std::ofstream(bad, std::ios::binary).write(data.data(), std::streamsize(data.size()));
            requireSupport(!viaJson.load(bad, err) && err.find("interpolation") != std::string::npos, "reject unknown saved mode");
            std::filesystem::remove(bad);
            if (file == fb) {
                const auto key = data.find("\"interpolation\":\"unknown\",");
                requireSupport(key != std::string::npos, "f32 interpolation field");
                data.erase(key, std::strlen("\"interpolation\":\"unknown\","));
                std::ofstream(bad, std::ios::binary).write(data.data(), std::streamsize(data.size()));
                requireSupport(viaJson.load(bad, err) && viaJson.opt.interpolation == motion::Interpolation::Bilinear, "legacy f32 mode");
                std::filesystem::remove(bad);
            }
        }
        int nonrigid = 0;
        for (const auto& p : back.planes)
            for (const auto& s : p.frames) nonrigid += !s.dx.empty();
        if (nonrigid == 0) throw std::runtime_error("motion f32: no nonrigid frame to compare");
        std::string text;
        {
            std::ifstream in(js, std::ios::binary);
            text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        }
        if (text.find("00000000") != std::string::npos || text.find("99999999") != std::string::npos)
            throw std::runtime_error("motion f32: a long number in the .json");
        const size_t at = text.find("\"max_rigid\":80");
        if (at == std::string::npos) throw std::runtime_error("motion f32: max_rigid not in the .json");
        text.replace(at, 14, "\"max_rigid\":81");  // the same size: only the contents tell
        {
            std::ofstream o(js, std::ios::binary | std::ios::trunc);
            o << text;
        }
        vproc::MotionTable again;
        if (!again.load(js, err) || again.opt.maxRigid != 81) throw std::runtime_error("motion f32: a .json written again did not win");
        if (!back.save(js, err)) throw std::runtime_error("motion f32: save again: " + err);
        std::filesystem::remove(js);
        vproc::MotionTable gone;  // the .json deleted by hand: its .f32 is not read either
        if (gone.load(js, err)) throw std::runtime_error("motion f32: the .f32 read after its .json was deleted");
        const std::filesystem::path js2 = fb;  // the .f32 itself asked for: read
        vproc::MotionTable alone;
        if (!alone.load(js2, err) || !same(back, alone)) throw std::runtime_error("motion f32: the .f32 alone: " + err);
        for (const char* earlier : {"\"read2px motion f32 1\"", "\"twop motion f32 1\""}) {  // the head's earlier names: read too
            {
                std::ifstream in(fb, std::ios::binary);
                std::string all((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                in.close();
                const std::string now = "\"neo2p motion f32 1\"";
                size_t at2 = all.find(now);
                if (at2 == std::string::npos) at2 = all.find("\"read2px motion f32 1\"");
                if (at2 == std::string::npos) throw std::runtime_error("motion f32: the head is not named neo2p's");
                all.replace(at2, all.find('"', at2 + 1) + 1 - at2, earlier);
                std::ofstream o(fb, std::ios::binary | std::ios::trunc);
                o << all;
            }
            vproc::MotionTable former;
            if (!former.load(js2, err) || !same(back, former)) throw std::runtime_error(std::string("motion f32: an earlier name not read: ") + earlier + ": " + err);
        }
        {  // a broken .f32 that goes with no .json: an error, not a table
            std::ofstream o(fb, std::ios::binary | std::ios::app);
            o << "x";
        }
        vproc::MotionTable broken;
        if (broken.load(js2, err) || err.find("Size") == std::string::npos)
            throw std::runtime_error("motion f32: a .f32 of the wrong size read, or not said: " + err);
        if (!back.save(js, err)) throw std::runtime_error("motion f32: save before bad-header checks: " + err);
        for (const char* badHead : {R"({"format":123})", R"({"format":"asoscan-view motion 1","f32":123})",
                                    R"({"format":"asoscan-view motion 1","f32":"read2px motion f32 1","json_bytes":"bad"})",
                                    R"({"format":"asoscan-view motion 1","f32":"read2px motion f32 1","json_bytes":0,"json_hash":"bad"})"}) {
            {
                std::ofstream o(fb, std::ios::binary | std::ios::trunc);
                o << badHead << "\n";
            }
            vproc::MotionTable direct;
            if (direct.load(fb, err) || err.empty())
                throw std::runtime_error(std::string("motion f32: bad header accepted directly: ") + badHead);
            vproc::MotionTable fallback;
            err.clear();
            if (!fallback.load(js, err) || !same(back, fallback) || !err.empty())
                throw std::runtime_error(std::string("motion f32: failed to fall back to .json for ") + badHead + ": " + err);
        }
        std::printf("motion f32: the same table as the .json (%d nonrigid frames); a .json written again wins; none without the .json; the .f32 asked for reads; "
                    "short numbers: OK\n", nonrigid);
    }
    {
        std::ofstream old(dir / "old_motion.json", std::ios::binary | std::ios::trunc);
        old << R"({"format":"asoscan-view motion 1","along_z":false,"nonrigid":true,"block":128,"ref_frames":50,"channel":-1,)"
               R"("ad_zero":8192,"t":1,"z":1,"planes":[]})";
    }
    vproc::MotionTable old;
    if (!old.load(dir / "old_motion.json", err)) throw std::runtime_error("motion range: an older file: " + err);
    if (old.opt.interpolation != motion::Interpolation::Bilinear) throw std::runtime_error("legacy interpolation");
    if (old.opt.maxRigid != 40 || old.opt.maxBlock != 6) throw std::runtime_error("motion range: an older file not read as 40 / 6");
    std::filesystem::remove_all(dir);
    std::printf("motion range: +-40 misses a 60 px move, +-80 finds it, +-3 a 1 px one; kept in the file; an older file 40 / 6: OK\n");
}

// A range below the default with moves inside it (2026-11-10): 128 x 128, 80 frames moved by
// round(4 sin 0.7t), round(3 cos 0.5t) px, noise +-1000, the structure faded differently in each frame (0.2 / 80 .. 0.2)
// so that the frames' z lies on both sides of minZRigid. The peak's rest was taken over the search alone (+-14 at +-10
// with sigma 3), so the same frame got another z there and fewer were trusted (neo2p b50f980, rigid: 27 / 27 / 35 / 45 of
// 80 at +-10 / 14 / 20 / 30 against 45 at +-40; 20 / 20 / 10 / 4 frames otherwise). Now each frame as at +-40: trusted
// or not, the same shift and blocks.
static void smallRangeSameAsDefaultChecks() {
    const int W = 128, C = 176, T = 80;
    const std::vector<float> canvas = motion::testImage(C, C, 3);
    auto get = [&](int t, int, Frame& f) {
        const int x0 = (C - W) / 2 + int(std::lround(4 * std::sin(0.7 * t))), y0 = (C - W) / 2 + int(std::lround(3 * std::cos(0.5 * t)));
        const double gain = 0.2 * double((t * 37) % T + 1) / T;
        std::mt19937 rng(uint32_t(500 + t));
        std::uniform_int_distribution<int> noise(-1000, 1000);
        f.width = W, f.height = W, f.channels = 1, f.index = t;
        f.pixels.resize(size_t(W) * W);
        for (int y = 0; y < W; ++y)
            for (int x = 0; x < W; ++x)
                f.pixels[size_t(y) * W + x] = int16_t(std::clamp(8192 + std::lround(gain * canvas[size_t(y0 + y) * C + x0 + x]) + noise(rng), 0L, 32767L));
        return true;
    };
    motion::ThreadPool pool(2);
    auto run = [&](int maxRigid, bool nonrigid) {
        vproc::MotionOptions o;
        o.nonrigid = nonrigid, o.block = 64, o.maxRigid = maxRigid;
        std::vector<vproc::PlaneMotion> pm;
        std::atomic<int> done{0};
        std::string err;
        if (!vproc::measureLanes(0, T, 1, false, o, {}, get, pool, pm, cancel, done, err) || pm.size() != 1)
            throw std::runtime_error("small range: measureLanes failed: " + err);
        return pm[0];
    };
    for (const bool nr : {false, true}) {
        const vproc::PlaneMotion def = run(40, nr);
        int trustedDef = 0;
        for (const auto& s : def.frames) trustedDef += s.ok;
        if (trustedDef < T / 4 || trustedDef > T - T / 8)
            throw std::runtime_error("small range: the frames are not on both sides of minZRigid (" + std::to_string(trustedDef) + " of " + std::to_string(T) +
                                     " trusted at +-40)");
        int worst = 0;
        for (const int r : {10, 14, 20, 30}) {
            const vproc::PlaneMotion p = run(r, nr);
            int trusted = 0, differ = 0;
            for (int t = 0; t < T; ++t) {
                const vproc::PlaneMotion::Shift &a = p.frames[size_t(t)], &b = def.frames[size_t(t)];
                trusted += a.ok;
                differ += a.ok != b.ok || (a.ok && (a.rigid[0] != b.rigid[0] || a.rigid[1] != b.rigid[1] || a.dx != b.dx || a.dy != b.dy));
            }
            std::printf("small range, %s: +-%d %d / %d frames trusted (+-40: %d), %d frames otherwise\n", nr ? "nonrigid" : "rigid", r, trusted, T,
                        trustedDef, differ);
            worst = std::max(worst, differ);
        }
        if (worst) throw std::runtime_error("small range: frames moved within it measured otherwise than at +-40");
    }
}

// Blocks about square on the sample: 256 x 128 px standing for pixels 4 times as tall as wide (lines
// skipped). Frames from the 8th on are sheared: row y moved along x by round(3 sin(2 pi y / 128)) px. Square 128 px
// blocks are one row (128 = the height) and cannot see it; 128 x 32 px blocks are 6 rows and follow it.
static void rectBlockChecks() {
    int bw = 0, bh = 0;
    motion::blockShape(128, 0.695, 2.785, bw, bh);
    if (bw != 128 || bh != 32) throw std::runtime_error("block shape: 0.695 x 2.785 um/px not 128 x 32");
    motion::blockShape(128, 2.785, 0.695, bw, bh);
    if (bw != 32 || bh != 128) throw std::runtime_error("block shape: 2.785 x 0.695 um/px not 32 x 128");
    motion::blockShape(128, 1.39, 1.39, bw, bh);
    if (bw != 128 || bh != 128) throw std::runtime_error("block shape: square pixels not 128 x 128");
    motion::blockShape(128, 1.0, 1.4, bw, bh);
    if (bw != 128 || bh != 128) throw std::runtime_error("block shape: a ratio of 1.4 not left square");
    motion::blockShape(32, 1, 16, bw, bh);
    if (bw != 32 || bh != 16) throw std::runtime_error("block shape: not kept at 16 px");
    motion::blockShape(128, 0, 2, bw, bh);
    if (bw != 128 || bh != 128) throw std::runtime_error("block shape: an unknown pixel size not square");
    const motion::BlockGrid sq = motion::blockGrid(512, 256, 128), re = motion::blockGrid(512, 256, 128, 32);
    if (sq.block != 128 || sq.blockH != 128 || sq.cx.size() != 6 || sq.cy.size() != 3) throw std::runtime_error("block grid: square 128 on 512 x 256 not 6 x 3");
    if (re.block != 128 || re.blockH != 32 || re.cx.size() != 6 || re.cy.size() != 12) throw std::runtime_error("block grid: 128 x 32 on 512 x 256 not 6 x 12");
    if (re.py.back() + 32 != 256 || re.px.back() + 128 != 512) throw std::runtime_error("block grid: the last block not at the edge");

    const int W = 256, H = 128, S = 8, T = 16, kMoved = 8;
    const std::vector<float> canvas = motion::testImage(W + 2 * S, H, 5);
    auto shear = [&](int y) { return int(std::lround(3 * std::sin(2 * 3.14159265358979 * y / H))); };
    auto get = [&](int tt, int, Frame& f) {
        f.width = W, f.height = H, f.channels = 1, f.index = tt;
        f.pixels.resize(size_t(W) * H);
        uint32_t seed = uint32_t(900 + tt);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                seed ^= seed << 13, seed ^= seed >> 17, seed ^= seed << 5;
                const int x0 = S + x + (tt >= kMoved ? shear(y) : 0);
                f.pixels[size_t(y) * W + x] = int16_t(8192 + std::lround(canvas[size_t(y) * (W + 2 * S) + x0]) + int(seed % 21) - 10);
            }
        return true;
    };
    motion::ThreadPool pool(2);
    std::atomic<bool> cancel{false};
    auto run = [&](bool byUm) {
        vproc::MotionOptions o;
        o.nonrigid = true, o.refFrames = kMoved, o.spreadRef = false;
        o.setBlock(128, byUm, 1, 4);
        std::vector<vproc::PlaneMotion> pm;
        std::atomic<int> done{0};
        std::string err;
        if (!vproc::measureLanes(0, T, 1, false, o, {}, get, pool, pm, cancel, done, err) || pm.size() != 1)
            throw std::runtime_error("rect blocks: measureLanes failed: " + err);
        return pm[0];
    };
    // the mean distance, over the image's rows, of the x shift there (the blocks' mean in each row of blocks, joined by
    // straight lines between the rows' centres, as the correction joins them) from the shear (the content moved by
    // +shear: the shift is -shear)
    auto error = [&](const vproc::PlaneMotion& p) {
        double e = 0;
        int n = 0;
        for (int tt = kMoved; tt < T; ++tt) {
            const vproc::PlaneMotion::Shift& s = p.frames[size_t(tt)];
            if (!s.ok || s.dx.size() != size_t(p.bx) * size_t(p.by)) throw std::runtime_error("rect blocks: a frame without blocks");
            std::vector<double> row(size_t(p.by), 0.0);
            for (int b = 0; b < p.bx * p.by; ++b) row[size_t(b / p.bx)] += s.dx[size_t(b)] / p.bx;
            for (int y = 0; y < H; ++y, ++n) {
                int k = 0;
                while (k + 1 < p.by && p.cy[size_t(k + 1)] < y) ++k;
                double v = row[size_t(k)];
                if (k + 1 < p.by && y > p.cy[size_t(k)]) v += (row[size_t(k + 1)] - v) * (y - p.cy[size_t(k)]) / (p.cy[size_t(k + 1)] - p.cy[size_t(k)]);
                e += std::fabs(v + shear(y));
            }
        }
        return e / n;
    };
    const vproc::PlaneMotion square = run(false), rect = run(true);
    if (square.block != 128 || square.blockH != 128 || square.by != 1) throw std::runtime_error("rect blocks: the square ones not one row of 128");
    if (rect.block != 128 || rect.blockH != 32 || rect.bx != 3 || rect.by != 6) throw std::runtime_error("rect blocks: not 3 x 6 of 128 x 32");
    const double es = error(square), er = error(rect);
    std::printf("rect blocks: shear along y, blocks' mean error %.2f px square (1 row), %.2f px 128 x 32 (6 rows)\n", es, er);
    if (!(er < 0.8) || !(es > 2 * er)) throw std::runtime_error("rect blocks: 128 x 32 does not follow the shear along y");
    // the file: the shape kept; a square one written as before; an older reader's key ("block") still the side along x
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "neo2p_rect_blocks_test";
    std::filesystem::create_directories(dir);
    vproc::MotionTable m, back;
    m.opt.nonrigid = true, m.opt.setBlock(128, true, 1, 4), m.T = T, m.Z = 1;
    m.planes.push_back(rect);
    std::string err;
    if (!m.save(dir / "r_motion.json", err) || !back.load(dir / "r_motion.json", err)) throw std::runtime_error("rect blocks: save / load: " + err);
    if (back.opt.block != 128 || back.opt.blockH != 32 || !back.opt.blockUm || back.opt.side() != 128 || back.planes[0].blockH != 32 || back.planes[0].block != 128)
        throw std::runtime_error("rect blocks: the shape not kept in the file");
    m.opt.setBlock(128, false, 1, 4), m.planes[0] = square;
    if (!m.save(dir / "s_motion.json", err)) throw std::runtime_error("rect blocks: save: " + err);
    std::ifstream in(dir / "s_motion.json", std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (text.find("block_h") != std::string::npos || text.find("block_um") != std::string::npos) throw std::runtime_error("rect blocks: a square file has the new keys");
    in.close();
    std::filesystem::remove_all(dir);
    std::printf("rect blocks: shape from the pixel size, grid, file: OK\n");
}

// Independent Keys kernel, evaluated by distance in double precision.
static double keys(double d) {
    d = std::abs(d);
    if (d <= 1) return 1 + d * d * (1.5 * d - 2.5);
    if (d < 2) return 2 + d * (-4 + d * (2.5 - .5 * d));
    return 0;
}

static double cubicReference(const Frame& src, double sx, double sy) {
    sx = std::clamp(sx, 0., double(src.width - 1));
    sy = std::clamp(sy, 0., double(src.height - 1));
    double sum = 0;
    for (int j = int(sy) - 1; j <= int(sy) + 2; ++j)
        for (int i = int(sx) - 1; i <= int(sx) + 2; ++i)
            sum += keys(i - sx) * keys(j - sy) *
                   src.pixels[size_t(std::clamp(j, 0, src.height - 1)) * src.width + std::clamp(i, 0, src.width - 1)];
    return std::clamp(sum, -32768., 32767.);
}

static void cubicChecks() {
    using motion::Interpolation;
    auto parse = [](std::wstring mc, std::wstring method) {
        std::wstring a = L"--mc", b = L"--mc-interpolation";
        wchar_t* args[] = {a.data(), mc.data(), b.data(), method.data()};
        return vproc::parseExportArgs(4, args, 0);
    };
    requireSupport(!parse(L"none", L"bicubic").bad.empty() && !parse(L"rigid", L"bogus").bad.empty(), "invalid interpolation CLI");
    auto args = parse(L"saved.f32", L"bicubic");
    requireSupport(args.bad.empty() && args.mcFile == L"saved.f32" && args.interpolation == Interpolation::Bicubic, "saved table CLI");
    const bool was = motion::setApplyShiftsSimd(false);
    motion::ThreadPool serial(1), pool(4);
    for (int w : {1, 2, 3, 8, 65}) {
        const int h = 33;
        Frame f = image(w, h, 1, 1).front();
        for (int pattern = 0; pattern < 9; ++pattern) {
            if (pattern)
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x) {
                        double v = 4567;
                        if (pattern == 2) v = x == 32 && y == 16 ? 30000 : 0;
                        if (pattern == 3) v = 20000 * std::exp(-((x - 32.) * (x - 32.) + (y - 16.) * (y - 16.)) / 12.);
                        if (pattern >= 4 && pattern <= 6) v = 24000 * std::sin((pattern - 3) * x * 0.31);
                        if (pattern >= 7) v = x >= w / 2 ? (pattern == 7 ? 10000 : 32767) : (pattern == 7 ? 0 : -32768);
                        f.pixels[size_t(y) * w + x] = int16_t(std::lround(v));
                    }
            for (double t : {-1., 0., .25, .5, .75, .12345}) {
                motion::Result r;
                r.rigid[0] = t;
                r.rigid[1] = -t;
                Frame out, ref;
                motion::setApplyShiftsSimd(false);
                motion::applyShifts(serial, f, r, ref, Interpolation::Bicubic);
                motion::setApplyShiftsSimd(true);
                motion::applyShifts(pool, f, r, out, Interpolation::Bicubic);
                requireSupport(out.pixels == ref.pixels && out.invalid == ref.invalid, "cubic backend / worker parity");
                double mass = 0, mx = 0, my = 0, power = 0, refPower = 0;
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x) {
                        const auto value = out.pixels[size_t(y) * w + x];
                        const double expect = cubicReference(f, float(x) + float(t), float(y) - float(t));
                        requireSupport(std::abs(value - std::lround(expect)) <= 1, "cubic double reference");
                        requireSupport(out.isInvalid(x, y) == (x + t < 0 || x + t > w - 1 || y - t < 0 || y - t > h - 1), "cubic border");
                        if (x >= 3 && x < w - 3 && y >= 3 && y < h - 3) {
                            mass += value;
                            mx += value * x;
                            my += value * y;
                            power += double(value) * value;
                            refPower += expect * expect;
                        }
                    }
                if (w == 65 && pattern == 3)
                    requireSupport(std::hypot(mx / mass - (32 - t), my / mass - (16 + t)) <= .05, "cubic PSF centroid");
                if (w == 65 && pattern >= 4 && pattern <= 6)
                    requireSupport(std::abs(std::sqrt(power / refPower) - 1) <= .01, "cubic sine amplitude");
                if (w == 65 && pattern == 7 && t >= .25) {
                    auto extrema = std::minmax_element(out.pixels.begin(), out.pixels.end());
                    std::printf("cubic step phase %.2f undershoot %d overshoot %d\n", t, *extrema.first, *extrema.second - 10000);
                }
            }
        }
    }
    for (int w : {1, 2, 3, 8, 65}) {
        Frame row = image(w, 1, 1, 1).front(), warped;
        motion::Result r;
        r.rigid[0] = -.25;
        motion::applyShifts(pool, row, r, warped, Interpolation::Bicubic);
        for (int x = 0; x < w; ++x)
            requireSupport(std::abs(warped.pixels[x] - std::lround(cubicReference(row, x - .25, 0))) <= 1 &&
                               warped.isInvalid(x, 0) == (x == 0),
                           "cubic single row");
    }
    {
        Frame row = image(3, 1, 1, 1).front(), warped;
        row.initInvalid();
        row.markInvalid(2, 0);
        motion::Result r;
        r.rigid[0] = std::ldexp(1., -80);
        for (bool simd : {false, true}) {
            motion::setApplyShiftsSimd(simd);
            motion::applyShifts(pool, row, r, warped, Interpolation::Bicubic);
            requireSupport(!warped.isInvalid(0, 0), "zero cubic coefficient after underflow");
        }
    }
    Frame f = image(65, 33, 1, 2).front(), out = f;
    const int from = 1, to = 0;
    for (bool field : {false, true})
        for (float dx : {0.f, .5f})
            for (float dy : {0.f, .25f}) {
                float centre = 0;
                motion::ShiftFieldView v;
                v.interpolation = Interpolation::Bicubic;
                v.rigid[0] = dx;
                v.rigid[1] = dy;
                if (field) {
                    v.bx = v.by = 1;
                    v.cx = v.cy = &centre;
                    v.dx = &dx;
                    v.dy = &dy;
                }
                for (int j = -1; j <= 2; ++j)
                    for (int i = -1; i <= 2; ++i) {
                        f.initInvalid();
                        f.markInvalid(size_t(10 + j) * 65 + 10 + i, from);
                        out.initInvalid(true);
                        bool any = false;
                        motion::applyShiftsChannels(pool, f, v, &from, &to, 1, out, out.invalid.data(), out.invalidRowWords(), &any);
                        requireSupport(any && out.isInvalid(10, 10, to) == ((dx || !i) && (dy || !j)), "cubic support");
                        requireSupport((out.invalidPlane(to)[1] & ~uint64_t(1)) == 0, "cubic padding");
                    }
                f.invalid.clear();
                motion::applyShiftsChannels(pool, f, v, &from, &to, 1, out, out.invalid.data(), out.invalidRowWords());
                Frame channel = f;
                std::copy_n(f.channel(from), size_t(f.width) * f.height, channel.channel(0));
                for (int y = 0; y < f.height; ++y)
                    for (int x = 0; x < f.width; ++x)
                        requireSupport(
                            std::abs(out.channel(to)[size_t(y) * f.width + x] - std::lround(cubicReference(channel, x + dx, y + dy))) <= 1,
                            "cubic remapped channel values");
                f.initInvalid(true);
                motion::applyShiftsChannels(pool, f, v, &from, &to, 1, out, out.invalid.data(), out.invalidRowWords());
                requireSupport(out.isInvalid(30, 30, to), "cubic all invalid");
            }
    for (bool field : {false, true}) {
        float nan = std::numeric_limits<float>::quiet_NaN(), zero = 0;
        motion::ShiftFieldView v;
        v.interpolation = Interpolation::Bicubic;
        v.rigid[0] = nan;
        if (field) {
            v.bx = v.by = 1;
            v.cx = v.cy = v.dy = &zero;
            v.dx = &nan;
        }
        f.invalid.clear();
        motion::applyShiftsChannels(pool, f, v, &from, &to, 1, out, out.invalid.data(), out.invalidRowWords());
        requireSupport(out.isInvalid(10, 10, to) && out.channel(to)[660] == f.channel(from)[field ? 650 : 660], "cubic nonfinite");
    }
    motion::setApplyShiftsSimd(was);
}

static void motionApplyChecks() {
    struct SimdGuard {
        bool prev = motion::setApplyShiftsSimd(true);
        ~SimdGuard() { motion::setApplyShiftsSimd(prev); }
    } guard;
    motion::ThreadPool pool(2);
    std::mt19937 rng(20261201);
    std::uniform_int_distribution<int> pix(-4000, 12000);

    // 1. Rigid exact integer shifts (0, 0), (3, -2), (-7, 5): SIMD vs scalar bit-exact parity.
    {
        Frame f;
        f.width = 131, f.height = 97, f.channels = 2;
        f.pixels.resize(size_t(f.width) * f.height * f.channels);
        for (auto& v : f.pixels) v = int16_t(pix(rng));
        for (const auto& sh : std::array<std::array<double, 2>, 3>{{{0.0, 0.0}, {3.0, -2.0}, {-7.0, 5.0}}}) {
            motion::Result r;
            r.ok = true;
            r.rigid[0] = sh[0], r.rigid[1] = sh[1];
            Frame a, b;
            motion::setApplyShiftsSimd(true);
            motion::applyShifts(pool, f, r, a);
            motion::setApplyShiftsSimd(false);
            motion::applyShifts(pool, f, r, b);
            if (a.pixels != b.pixels) throw std::runtime_error("rigid integer applyShifts SIMD vs scalar mismatch");
            // Check edge clamped pixel directly on (3, -2): (x=0, y=0) samples (3, 0).
            if (sh[0] == 3.0 && sh[1] == -2.0) {
                for (int c = 0; c < f.channels; ++c)
                    if (a.channel(c)[0] != f.channel(c)[3]) throw std::runtime_error("rigid integer edge clamp mismatch");
            }
        }
    }

    // 2. Non-rigid SIMD vs scalar parity across smooth warps, strong shears (gather path), tiny 1D edges, and +/-0.5 ties.
    {
        struct Case { int W, H, C, blk; bool shear; };
        const Case cases[] = {
            {1, 16, 1, 16, false}, {16, 1, 2, 16, false}, {67, 53, 1, 16, false},
            {128, 128, 3, 32, false}, {256, 192, 2, 64, true},
        };
        for (const Case& cs : cases) {
            Frame f;
            f.width = cs.W, f.height = cs.H, f.channels = cs.C;
            f.pixels.resize(size_t(cs.W) * cs.H * cs.C);
            for (int c = 0; c < cs.C; ++c)
                for (int i = 0; i < cs.W * cs.H; ++i)
                    f.channel(c)[i] = (i % 5 == 0) ? int16_t((i & 1) ? 101 : -101) : int16_t(pix(rng));
            const motion::BlockGrid g = motion::blockGrid(cs.W, cs.H, cs.blk);
            motion::Result r;
            r.ok = true;
            r.bx = int(g.px.size()), r.by = int(g.py.size());
            r.block = g.block, r.blockH = g.blockH;
            r.cx = g.cx, r.cy = g.cy;
            r.dx.resize(size_t(r.bx) * r.by);
            r.dy.resize(size_t(r.bx) * r.by);
            for (int y = 0; y < r.by; ++y)
                for (int x = 0; x < r.bx; ++x) {
                    const size_t idx = size_t(y) * r.bx + x;
                    if (cs.shear) {
                        r.dx[idx] = (x & 1) ? 11.3f : -9.7f;
                        r.dy[idx] = (x & 1) ? 3.5f : -2.5f;
                    } else {
                        r.dx[idx] = -1.5f + 0.75f * float(x) + 0.25f * float(y);
                        r.dy[idx] = 2.5f - 0.5f * float(x) + 0.5f * float(y);
                    }
                }
            Frame simdOut, scalOut;
            motion::setApplyShiftsSimd(true);
            motion::applyShifts(pool, f, r, simdOut);
            motion::setApplyShiftsSimd(false);
            motion::applyShifts(pool, f, r, scalOut);
            int maxDiff = 0;
            for (size_t i = 0; i < simdOut.pixels.size(); ++i)
                maxDiff = std::max(maxDiff, std::abs(int(simdOut.pixels[i]) - int(scalOut.pixels[i])));
            if (maxDiff > 1) throw std::runtime_error("nonrigid SIMD vs scalar maxDiff > 1");
        }
    }

    // 3. MotionTable::apply vs MotionTable::applyMask (multi-lane, unshifted channel passthrough, interpolated frame).
    {
        const int W = 96, H = 80, C = 4, T = 4;
        const motion::BlockGrid g = motion::blockGrid(W, H, 32);
        vproc::MotionTable mt;
        mt.T = T, mt.Z = 1;
        auto makeLane = [&](int lane, std::vector<int> chs, float baseX, float baseY) {
            vproc::PlaneMotion pm;
            pm.plane = 0, pm.width = W, pm.height = H, pm.lane = lane, pm.channels = std::move(chs);
            pm.bx = int(g.px.size()), pm.by = int(g.py.size()), pm.block = g.block, pm.blockH = g.blockH;
            pm.cx = g.cx, pm.cy = g.cy;
            pm.frames.resize(T);
            for (int t = 0; t < T; ++t) {
                if (t == 1) continue;  // interpolated frame
                auto& sh = pm.frames[size_t(t)];
                sh.ok = true;
                sh.rigid[0] = baseX + 0.3f * t, sh.rigid[1] = baseY - 0.2f * t;
                sh.dx.assign(size_t(pm.bx) * pm.by, sh.rigid[0]);
                sh.dy.assign(size_t(pm.bx) * pm.by, sh.rigid[1]);
                for (size_t k = 0; k < sh.dx.size(); ++k) sh.dx[k] += 0.25f * float(k % 3), sh.dy[k] -= 0.15f * float(k / 3);
            }
            return pm;
        };
        mt.planes.push_back(makeLane(0, {0, 2}, 1.4f, -0.7f));
        mt.planes.push_back(makeLane(1, {1}, -2.1f, 0.9f));  // channel 3 left unshifted passthrough
        Frame f;
        f.width = W, f.height = H, f.channels = C;
        f.pixels.resize(size_t(W) * H * C);
        for (auto& v : f.pixels) v = int16_t(pix(rng));
        for (int t = 0; t < T; ++t) {
            Frame fullOut, maskOut;
            if (!mt.apply(0, t, 0, f, fullOut, pool)) throw std::runtime_error("MotionTable::apply failed");
            // Unshifted channel 3 must match input pixel-for-pixel.
            for (size_t i = 0; i < size_t(W) * H; ++i)
                if (fullOut.channel(3)[i] != f.channel(3)[i]) throw std::runtime_error("MotionTable passthrough channel mismatch");
            for (uint64_t mask : {uint64_t(0b0101), uint64_t(0b0010), uint64_t(0b1000)}) {
                if (!mt.applyMask(0, t, 0, f, maskOut, mask, pool)) throw std::runtime_error("MotionTable::applyMask failed");
                for (int c = 0; c < C; ++c) {
                    if (!((mask >> c) & 1ULL)) continue;
                    for (size_t i = 0; i < size_t(W) * H; ++i)
                        if (maskOut.channel(c)[i] != fullOut.channel(c)[i]) throw std::runtime_error("applyMask != apply on masked channel");
                }
            }
        }
    }

    // 4. PlaneCorrector with whiten = 0.5 subpixel shift recovery.
    {
        const int W = 256, H = 256, C = 320;
        const std::vector<float> canvas = motion::testImage(C, C, 42);
        auto makeImg = [&](double sx, double sy) {
            Frame f;
            f.width = W, f.height = H, f.channels = 1;
            f.pixels.resize(size_t(W) * H);
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W; ++x) {
                    const double fx = (C - W) / 2.0 + x + sx, fy = (C - H) / 2.0 + y + sy;
                    const int x0 = int(std::floor(fx)), y0 = int(std::floor(fy));
                    const double ax = fx - x0, ay = fy - y0;
                    const double v = (1 - ax) * (1 - ay) * canvas[size_t(y0) * C + x0] +
                                     ax * (1 - ay) * canvas[size_t(y0) * C + x0 + 1] +
                                     (1 - ax) * ay * canvas[size_t(y0 + 1) * C + x0] +
                                     ax * ay * canvas[size_t(y0 + 1) * C + x0 + 1];
                    f.pixels[size_t(y) * W + x] = int16_t(8192 + std::lround(v));
                }
            return std::make_shared<Frame>(std::move(f));
        };
        motion::Options opt;
        opt.whiten = 0.5, opt.nonrigid = true, opt.block = 64, opt.refFrames = 1;
        motion::PlaneCorrector pc(pool);
        pc.reset(opt);
        Frame ref = *makeImg(0.0, 0.0);
        pc.setReference(ref);
        motion::Result r;
        if (!pc.measure(makeImg(-3.25, 2.75), r) || !r.trusted ||
            std::abs(r.rigid[0] - 3.25) > 0.15 || std::abs(r.rigid[1] + 2.75) > 0.15)
            throw std::runtime_error("whiten=0.5 subpixel rigid shift recovery failed");
        for (size_t k = 0; k < r.dx.size(); ++k)
            if (std::abs(r.dx[k] - 3.25f) > 0.35f || std::abs(r.dy[k] + 2.75f) > 0.35f)
                throw std::runtime_error("whiten=0.5 subpixel nonrigid shift recovery failed");
    }
    std::printf("motion apply (integer, nonrigid SIMD vs scalar, applyMask, whiten=0.5): OK\n");
}

static Tile renderTileRef(const Frame& f, const std::vector<ChannelView>& views, int decim) {
    decim = std::max(1, decim);
    Tile out;
    const int W = f.width, H = f.height;
    out.width = W / decim, out.height = H / decim;
    out.rgba.resize(size_t(out.width) * out.height);
    if (out.width == 0 || out.height == 0) return out;
    const int n = decim * decim;
    for (int oy = 0; oy < out.height; ++oy) {
        for (int ox = 0; ox < out.width; ++ox) {
            uint32_t rr = 0, gg = 0, bb = 0, satCol = 0;
            bool sat = false;
            for (int c = 0; c < f.channels && c < int(views.size()); ++c) {
                const ChannelView& v = views[size_t(c)];
                if (!v.on) continue;
                int64_t sum = 0;
                const int16_t* s0 = f.channel(c) + size_t(oy) * decim * W + size_t(ox) * decim;
                for (int dy = 0; dy < decim; ++dy)
                    for (int dx = 0; dx < decim; ++dx) sum += s0[size_t(dy) * W + dx];
                const int64_t span = std::max(1, v.hi - v.lo);
                const int64_t base = int64_t(v.lo) * n;
                const int64_t scale = (int64_t(255) << 24) / (span * n);
                const uint32_t idx = uint32_t(std::clamp<int64_t>((sum - base) * scale >> 24, 0, 255));
                if (const uint8_t* lut = colormapTable(v.cmap)) {
                    const uint8_t* e = lut + size_t(idx) * 3;
                    rr += uint32_t(e[0]) * 255;
                    gg += uint32_t(e[1]) * 255;
                    bb += uint32_t(e[2]) * 255;
                } else {
                    rr += idx * v.r;
                    gg += idx * v.g;
                    bb += idx * v.b;
                }
                if (v.sat && sum >= int64_t(v.hi) * n) {
                    sat = true;
                    satCol = 0xFF000000u | (uint32_t(v.sb) << 16) | (uint32_t(v.sg) << 8) | v.sr;
                }
            }
            const uint32_t r8 = std::min<uint32_t>(255, rr / 255);
            const uint32_t g8 = std::min<uint32_t>(255, gg / 255);
            const uint32_t b8 = std::min<uint32_t>(255, bb / 255);
            out.rgba[size_t(oy) * out.width + size_t(ox)] = sat ? satCol : (0xFF000000u | (b8 << 16) | (g8 << 8) | r8);
        }
    }
    return out;
}

static void renderTileChecks() {
    auto mkView = [](bool on, int lo, int hi, uint8_t r, uint8_t g, uint8_t b, uint8_t cmap, bool sat) {
        ChannelView v;
        v.on = on, v.lo = lo, v.hi = hi, v.r = r, v.g = g, v.b = b, v.cmap = cmap, v.sat = sat;
        saturationColour(v);
        return v;
    };
    const std::vector<std::pair<int, int>> dims = {{1, 1}, {7, 3}, {13, 5}, {65, 11}};
    std::mt19937 rng(98765);
    std::uniform_int_distribution<int> dist(-32768, 32767);
    for (const auto& [W, H] : dims) {
        for (int C : {1, 2, 3}) {
            Frame f;
            f.width = W, f.height = H, f.channels = C;
            f.pixels.resize(size_t(W) * H * C);
            for (int16_t& px : f.pixels) px = int16_t(dist(rng));
            // Inject explicit boundary values in the first few pixels.
            if (size_t(W) * H >= 5) {
                f.channel(0)[0] = -32768, f.channel(0)[1] = -500, f.channel(0)[2] = 0, f.channel(0)[3] = 4000, f.channel(0)[4] = 32767;
                if (C > 1) f.channel(1)[3] = 5000, f.channel(1)[4] = 32767;
            }
            const std::vector<std::vector<ChannelView>> suites = {
                {},
                {mkView(false, 0, 1000, 255, 255, 255, kCmapNone, false)},
                {mkView(true, -1000, 4000, 255, 255, 255, kCmapNone, true)},
                {mkView(true, 100, 100, 0, 255, 128, kCmapNone, true)},
                {mkView(true, 500, 100, 200, 100, 50, kCmapNone, false)},
                {mkView(true, -2000, 6000, 255, 255, 255, kCmapViridis, true)},
                {mkView(true, -500, 3500, 0, 255, 0, kCmapNone, true), mkView(true, 0, 4500, 255, 0, 255, kCmapNone, true)},
                {mkView(true, -300, 5000, 255, 255, 255, kCmapHot, false),
                 mkView(true, 0, 2000, 0, 255, 255, kCmapNone, true),
                 mkView(true, -1000, 3000, 255, 255, 0, kCmapTurbo, true)},
            };
            for (const auto& views : suites) {
                for (int decim : {1, 2, 3}) {
                    const Tile exp = renderTileRef(f, views, decim);
                    Tile got;
                    renderTile(f, views, decim, got);
                    if (got.width != exp.width || got.height != exp.height || got.rgba != exp.rgba)
                        throw std::runtime_error("renderTile mismatch at " + std::to_string(W) + "x" + std::to_string(H) +
                                                 " C=" + std::to_string(C) + " decim=" + std::to_string(decim));
                }
            }
        }
    }
    // This full-scale block sums to more than INT_MAX; saturation uses the unscaled sum.
    Frame bright;
    bright.width = bright.height = 257;
    bright.channels = 1;
    bright.pixels.assign(size_t(257) * 257, 32767);
    const std::vector<ChannelView> saturated = {mkView(true, 0, 32767, 255, 255, 255, kCmapNone, true)};
    Tile tile;
    renderTile(bright, saturated, 257, tile);
    if (tile.rgba != renderTileRef(bright, saturated, 257).rgba)
        throw std::runtime_error("renderTile saturation differs for a full-scale 257x257 block");
    std::printf("renderTile bit-exactness (1/2/3ch, cmap, sat, decim 1..3): OK\n");
}

static void floatToInt16Checks() {
    const float inf = std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> edge = {
        -32768.6f, -32768.5f, -32768.4f, -32767.5f, -2.5f, -1.5f, -0.5f, -0.0f,
        0.0f, 0.5f, 1.5f, 2.5f, 32766.5f, 32767.4f, 32767.5f, 32767.6f,
        1e10f, -1e10f, inf, -inf, qnan, -123.49f, 123.51f, 32767.f, -32768.f
    };
    volatile uint32_t patterns[] = {0x7fc12345u, 0xffc00001u, 0x7f800000u, 0xff800000u, 0x80000000u, 0x7f7fffffu, 0xff7fffffu};
    for (size_t i = 0; i < 7; ++i) {
        const uint32_t bits = patterns[i];
        float v;
        std::memcpy(&v, &bits, sizeof(v));
        if (finiteBits(v) != (i >= 4)) throw std::runtime_error("runtime binary32 classification");
        edge.push_back(v);
    }
    std::mt19937 rng(424242);
    std::uniform_real_distribution<float> dist(-40000.f, 40000.f);
    for (int i = 0; i < 80; ++i) edge.push_back(dist(rng));
    for (size_t n : {size_t(0), size_t(1), size_t(7), size_t(15), size_t(16), size_t(17), size_t(35), edge.size()}) {
        std::vector<int16_t> got(n, int16_t(111)), exp(n);
        neo2p::floatToInt16RoundEven(edge.data(), got.data(), n);
        for (size_t i = 0; i < n; ++i) {
            const float v = edge[i];
            exp[i] = std::isfinite(v) ? int16_t(std::clamp(std::nearbyint(v), -32768.f, 32767.f)) : int16_t(0);
            if (got[i] != exp[i])
                throw std::runtime_error("floatToInt16RoundEven mismatch at n=" + std::to_string(n) + " i=" + std::to_string(i));
        }
    }
    std::printf("floatToInt16RoundEven bit-exactness (ties, clamp, non-finite): OK\n");
}

// --load-time IN DIR: a motion table IN read, written into DIR as before (.json) and with its .f32, then
// each read 5 times: the .json alone (no .f32 beside it) and the pair (the .f32 read); the tables compared.
static int loadTime(const std::filesystem::path& in, const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    std::string err;
    vproc::MotionTable m;
    if (!m.load(in, err)) return std::printf("cannot read %s: %s\n", in.u8string().c_str(), err.c_str()), 1;
    fs::create_directories(dir / "json_alone");
    const fs::path pair = dir / "t_motion.json", alone = dir / "json_alone" / "t_motion.json";
    if (!m.save(pair, err)) return std::printf("cannot write: %s\n", err.c_str()), 1;
    fs::copy_file(pair, alone, fs::copy_options::overwrite_existing);
    size_t frames = 0, nonrigid = 0;
    for (const auto& p : m.planes)
        for (const auto& s : p.frames) ++frames, nonrigid += !s.dx.empty();
    std::printf("%s: %zu planes, %zu frames (%zu nonrigid); .json %.1f MB, .f32 %.1f MB\n", in.filename().u8string().c_str(), m.planes.size(),
                frames, nonrigid, fs::file_size(pair) / 1e6, fs::file_size(dir / "t_motion.f32") / 1e6);
    auto time = [&](const fs::path& f, vproc::MotionTable& out) {
        double best = 1e9, sum = 0;
        for (int k = 0; k < 5; ++k) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!out.load(f, err)) return std::printf("cannot read back: %s\n", err.c_str()), -1.0;
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            best = std::min(best, s), sum += s;
        }
        std::printf("  %-28s best %.3f s, mean %.3f s\n", f.parent_path().filename() == "json_alone" ? ".json alone" : ".json + .f32 (the .f32)", best, sum / 5);
        return best;
    };
    vproc::MotionTable a, b;
    const double ta = time(alone, a), tb = time(pair, b);
    if (ta < 0 || tb < 0) return 1;
    bool same = a.planes.size() == b.planes.size() && a.T == b.T && a.Z == b.Z;
    for (size_t k = 0; same && k < a.planes.size(); ++k)
        for (size_t t = 0; same && t < a.planes[k].frames.size(); ++t) {
            const auto &s = a.planes[k].frames[t], &u = b.planes[k].frames[t];
            same = s.ok == u.ok && (!s.ok || (s.rigid[0] == u.rigid[0] && s.rigid[1] == u.rigid[1] && s.dx == u.dx && s.dy == u.dy && s.good == u.good));
        }
    std::printf("  %.1fx faster; the two tables %s\n", ta / tb, same ? "the same" : "DIFFER");
    return same ? 0 : 1;
}

// Scratch directory supplied by the caller. Delete the generated input after
// the recording closes, including when a byte comparison fails.
static void projectionBenchmark(const std::filesystem::path& dir) {
    using namespace vproc;
    constexpr int W = 2048, H = 2048, T = 240;
    const auto file = dir / "projection-benchmark.tif";
    if (std::filesystem::exists(file)) throw std::runtime_error("benchmark file already exists");
    struct Cleanup {
        std::filesystem::path file;
        ~Cleanup() { std::error_code ec; std::filesystem::remove(file, ec); }
    } cleanup{file};
    PlainTiffWriter writer;
    PlainTiffWriter::Layout layout;
    layout.width = W; layout.height = H; layout.frames = T;
    std::string err;
    if (!writer.open(file, layout, err)) throw std::runtime_error(err);
    std::vector<uint16_t> pixels(size_t(W) * H);
    for (int t = 0; t < T; ++t) {
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) pixels[size_t(y) * W + x] = uint16_t((17*x + 31*y + 13*t) % 32000);
        if (!writer.writePage(t, pixels.data(), err)) throw std::runtime_error(err);
    }
    if (!writer.close(1, err)) throw std::runtime_error(err);
    Recording r;
    if (!r.openTiff({file}, {}, {}, err)) throw std::runtime_error(err);
    requireSupport(r.T == T && r.Z == 1 && r.C == 1 && r.planes == 1 && r.valueShift == 0, "benchmark axes and values");
    r.cfg.adZero = 1024;
    MotionTable mt;
    mt.T = T; mt.Z = 1;
    auto& lane = mt.planes.emplace_back();
    lane.width = W; lane.height = H; lane.frames.resize(T);
    for (int t = 0; t < T; ++t) {
        lane.frames[t].ok = true;
        lane.frames[t].rigid[0] = float(t % 7) - 3 + 0.25f;
        lane.frames[t].rigid[1] = float(t % 5) - 2 + 0.5f;
    }
    std::puts("mode,iteration,path,seconds,batch,pool,slot_bytes,pixel_capacity,invalid_capacity,gap_capacity,peak_bytes");
    for (bool all : {false, true}) {
        const bool want[] = {true, all, all};
        Projections reference;
        for (int iter = 0; iter <= 7; ++iter)
            for (bool parallel : {false, true}) {
                ProjectionTestOptions opt;
                opt.batchLimit = parallel ? 0 : 1;
                const auto start = std::chrono::steady_clock::now();
                auto output = projectAllForTest(r, true, 0, 0, want, mt, nullptr, nullptr, 0, opt);
                const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                if (!iter && !parallel) reference = std::move(output);
                else compareProjection(reference, output);
                PROCESS_MEMORY_COUNTERS memory{};
                GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory));
                std::printf("%s,%d,%s,%.6f,%d,%d,%zu,%zu,%zu,%zu,%zu\n", all ? "all" : "mean", iter,
                            parallel ? "batch" : "serial", seconds, opt.batchSize, opt.threads, opt.slotBytes,
                            opt.scratchCapacity[0], opt.scratchCapacity[1], opt.scratchCapacity[2], size_t(memory.PeakWorkingSetSize));
                std::fflush(stdout);
            }
    }
}

// One operation per process lets the benchmark collect an independent peak working set.
static void exportFixture(const std::filesystem::path& file, int side, int frames, int slices) {
    PlainTiffWriter writer;
    PlainTiffWriter::Layout layout;
    layout.width = layout.height = side;
    layout.frames = frames / slices;
    layout.slices = slices;
    std::string err;
    if (!writer.open(file, layout, err)) throw std::runtime_error(err);
    std::vector<uint16_t> page(size_t(side) * side);
    uint32_t seed = 7181;
    for (int t = 0; t < frames; ++t) {
        for (size_t i = 0; i < page.size(); ++i) {
            seed = seed * 1664525u + 1013904223u;
            page[i] = uint16_t(((seed >> 25) + i / side + 3 * t) % 4096);
        }
        if (!writer.writePage(t, page.data(), err)) throw std::runtime_error(err);
    }
    if (!writer.close(slices, err)) throw std::runtime_error(err);
}

static void exportBenchmark(const std::filesystem::path& file, const std::filesystem::path& output,
                            const std::string& name, vproc::batch::TestOptions& options, int average = 1) {
    using namespace vproc;
    std::string err;
    Recording r;
    if (!r.openTiff({file}, {}, {}, err)) throw std::runtime_error(err);
    auto motion = std::make_shared<MotionTable>();
    motion->T = r.T; motion->Z = r.Z;
    auto& lane = motion->planes.emplace_back();
    lane.width = r.W; lane.height = r.H; lane.frames.resize(size_t(r.T)*r.Z);
    for (size_t t = 0; t < lane.frames.size(); ++t) {
        lane.frames[t].ok = true;
        lane.frames[t].rigid[0] = float(int(t%7)-3) + .25f;
        lane.frames[t].rigid[1] = float(int(t%5)-2) + .5f;
    }
    MovieOptions movie;
    movie.planes = {0}; movie.views.resize(1); movie.views[0].hi = 4095;
    movie.outH = r.H; movie.average = average;
    movie.format = name == "avi" ? MovieOptions::kAvi : name == "rgb" ? MovieOptions::kTiffRgb : MovieOptions::kTiff16;
    ExportOptions ex;
    ex.planes = {0}; ex.proc.motion = motion;
    if (name == "stack") { ex.proc.motion.reset(); ex.proc.gauss = true; }
    std::vector<RoiTraceItem> items(16);
    for (int j = 0; j < 16; ++j) {
        auto& it = items[j]; it.id = j / 2;
        for (size_t i = j; i < size_t(r.W)*r.H; i += 16) it.idx.push_back(uint32_t(i));
        it.np = {0, 0, uint32_t(j % r.W)};
    }
    auto* old = batch::testOptions();
    batch::testOptions() = &options;
    struct Reset { batch::TestOptions* old; ~Reset() { batch::testOptions() = old; } } reset{old};
    std::atomic<int> progress{0};
    ExportProgress prog;
    std::map<int, RoiTrace> traces;
    const auto start = std::chrono::steady_clock::now();
    if (name == "export" || name == "stack") {
        if (!exportTiff(r, nullptr, ex, output, cancel, prog, err)) throw std::runtime_error(err);
    } else if (name == "roi" || name == "roi-mc") {
        traces[0].v[0] = {-7.5f};
        roiTraces(r, true, 0, items, name == "roi" ? nullptr : motion.get(), nullptr, cancel, &progress, traces);
    } else if (!writeMovie(r, true, 0, movie, output, cancel, progress, err)) throw std::runtime_error(err);
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    if (!traces.empty()) {
        std::ofstream f(output, std::ios::binary);
        for (const auto& entry : traces)
            for (auto* values : {&entry.second.v[0], &entry.second.np[0]})
                f.write(reinterpret_cast<const char*>(values->data()), std::streamsize(values->size()*sizeof(float)));
        f.close();
        if (!f) throw std::runtime_error("writing trace comparison");
    }
    PROCESS_MEMORY_COUNTERS mem{};
    GetProcessMemoryInfo(GetCurrentProcess(), &mem, sizeof(mem));
    if (average != 1) return;
    std::printf("batch-result %.6f %d %zu %zu %d %lld %lld %lld %lld %lld %d %d %d\n", elapsed,
        options.width, options.reserved, size_t(mem.PeakWorkingSetSize), options.fallback,
        (long long)options.read.load(), (long long)options.process.load(), (long long)options.render.load(),
        (long long)options.jpeg.load(), (long long)options.write.load(), progress.load(), prog.pages.load(), prog.read.load());
}

namespace neo2p::core {
struct AviWriterTest {
    static void limit(MjpegAviWriter& writer, uint64_t bytes) { writer.partBytes_ = bytes; }
};
}

template<class T> struct CodecRef {
    T* p = nullptr;
    ~CodecRef() { if (p) p->Release(); }
};
static std::vector<uint8_t> decodeJpeg(IWICImagingFactory& factory, const uint8_t* bytes, size_t length) {
    CodecRef<IWICStream> stream;
    CodecRef<IWICBitmapDecoder> decoder;
    CodecRef<IWICBitmapFrameDecode> frame;
    CodecRef<IWICFormatConverter> converter;
    requireSupport(SUCCEEDED(factory.CreateStream(&stream.p))
        && SUCCEEDED(stream.p->InitializeFromMemory(const_cast<BYTE*>(bytes), DWORD(length)))
        && SUCCEEDED(factory.CreateDecoderFromStream(stream.p, nullptr, WICDecodeMetadataCacheOnLoad, &decoder.p))
        && SUCCEEDED(decoder.p->GetFrame(0, &frame.p)) && SUCCEEDED(factory.CreateFormatConverter(&converter.p))
        && SUCCEEDED(converter.p->Initialize(frame.p, GUID_WICPixelFormat24bppBGR, WICBitmapDitherTypeNone, nullptr, 0,
                                             WICBitmapPaletteTypeCustom)), "decode indexed AVI JPEG");
    UINT w, h;
    requireSupport(SUCCEEDED(converter.p->GetSize(&w,&h)) && w==32 && h==32, "indexed frame dimensions");
    std::vector<uint8_t> result(w*h*3);
    requireSupport(SUCCEEDED(converter.p->CopyPixels(nullptr, w*3, UINT(result.size()), result.data())), "decoded BGR pixels");
    return result;
}

static void aviIndexChecks(const std::filesystem::path& file) {
    struct Apartment {
        HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        ~Apartment() { if (SUCCEEDED(hr)) CoUninitialize(); }
    } apartment;
    CodecRef<IWICImagingFactory> factory;
    requireSupport(SUCCEEDED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                               IID_PPV_ARGS(&factory.p))), "AVI decoder factory");
    MjpegAviWriter avi;
    AviWriterTest::limit(avi, 6500);
    std::string err;
    requireSupport(avi.open(file, 32, 32, 12.5, 90, err), "open multipart AVI");
    std::vector<uint32_t> rgba(32*32);
    std::vector<std::vector<uint8_t>> frames;
    bool odd = false;
    for (int t = 0; t < 21; ++t) {
        for (size_t i = 0; i < rgba.size(); ++i) rgba[i] = uint32_t((i + t*701)*1234567);
        auto& jpeg = frames.emplace_back();
        requireSupport(MjpegAviWriter::encode(rgba.data(), 32, 32, 90, jpeg, err), "encode multipart JPEG");
        odd |= (jpeg.size() & 1) != 0;
        requireSupport(avi.addEncoded(jpeg, err), "append multipart JPEG");
    }
    requireSupport(avi.close(err) && odd, "close AVI containing odd chunks");
    std::ifstream input(file, std::ios::binary);
    std::vector<uint8_t> data(std::istreambuf_iterator<char>(input), {});
    auto u32 = [&](size_t off) {
        requireSupport(off+4 <= data.size(), "AVI field extent");
        uint32_t n; std::memcpy(&n, data.data()+off, 4); return n;
    };
    auto tag = [&](size_t off, const char* id) {
        return off+4 <= data.size() && !std::memcmp(data.data()+off, id, 4);
    };
    size_t pos = 0, frame = 0, parts = 0, super = 0;
    while (pos < data.size()) {
        requireSupport(tag(pos,"RIFF") && tag(pos+8, parts ? "AVIX" : "AVI "), "RIFF part");
        const size_t end = pos+8+u32(pos+4);
        size_t movi = pos+12;
        if (!parts) {
            requireSupport(tag(movi, "LIST") && tag(movi+8,"hdrl"), "AVI header list");
            for (size_t off = movi+12; off < movi+8+u32(movi+4); ++off)
                if (tag(off, "indx")) { super = off; break; }
            requireSupport(super != 0, "AVI super index");
            movi += 8+u32(movi+4);
        }
        requireSupport(tag(movi,"LIST") && tag(movi+8,"movi"), "AVI movie list");
        const size_t first = frame;
        size_t off = movi+12;
        std::vector<size_t> offsets;
        while (tag(off,"00dc")) {
            const size_t len = u32(off+4);
            requireSupport(frame < frames.size() && len == frames[frame].size() && off+8+len <= data.size(), "JPEG size");
            requireSupport(!std::memcmp(data.data()+off+8, frames[frame].data(), len), "JPEG bytes");
            requireSupport(decodeJpeg(*factory.p, data.data()+off+8,len) == decodeJpeg(*factory.p,frames[frame].data(),len), "indexed decode");
            if (len & 1) requireSupport(data.at(off+8+len) == 0, "AVI zero pad");
            offsets.push_back(off);
            off += 8+len+(len&1);
            ++frame;
        }
        requireSupport(tag(off,"ix00") && u32(off+12) == offsets.size() && u32(off+20) == movi, "standard index");
        const size_t entry = super+32+16*parts;
        requireSupport(u32(entry) == off && u32(entry+8) == 8+u32(off+4) && u32(entry+12) == offsets.size(), "super entry");
        for (size_t i = 0; i < offsets.size(); ++i)
            requireSupport(movi+u32(off+32+8*i) == offsets[i]+8 && u32(off+36+8*i) == frames[first+i].size(), "standard entry");
        off += 8+u32(off+4);
        if (!parts) {
            requireSupport(tag(off,"idx1") && u32(off+4) == offsets.size()*16, "legacy index");
            for (size_t i = 0; i < offsets.size(); ++i)
                requireSupport(movi+8+u32(off+16+16*i) == offsets[i], "legacy chunk offset");
            off += 8+u32(off+4);
        }
        requireSupport(off == end, "RIFF extent");
        pos = end; ++parts;
    }
    requireSupport(parts > 1 && parts == u32(super+12) && frame == frames.size(), "all AVI frames indexed");
}

static void exportBatchChecks() {
    namespace fs = std::filesystem;
    using namespace vproc;
    const auto dir = fs::temp_directory_path() / ("neo2p_batch_" + std::to_string(GetCurrentProcessId()));
    if (!fs::create_directory(dir)) throw std::runtime_error("batch test directory exists");
    struct Cleanup { fs::path dir; ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); } } cleanup{dir};
    for (int count : {0,1,2}) {
        Recording r;
        r.W = 65; r.H = 64; r.Z = 1; r.T = count; r.C = r.planes = r.adCh = 1;
        r.tiff = true;
        std::vector<uint16_t> plane(size_t(r.W)*r.H, 42);
        r.pagePtr.assign(count, plane.data());
        std::vector<RoiTraceItem> items(1);
        items[0].idx = {0};
        std::map<int,RoiTrace> out;
        std::atomic<int> progress{0};
        roiTraces(r,true,0,items,nullptr,nullptr,cancel,&progress,out);
        requireSupport(progress==count && (count ? int(out.at(0).v[0].size())==count : out.empty()), "short ROI series");
        MovieOptions movie;
        movie.format = MovieOptions::kTiff16; movie.planes = {0};
        std::string err;
        requireSupport(writeMovie(r,true,0,movie,dir/"short-movie",cancel,progress,err) == (count != 0), "short movie");
        requireSupport(progress==count, "short movie progress");
        ExportOptions ex; ex.planes = {0};
        ExportProgress pages;
        err.clear();
        requireSupport(exportTiff(r,nullptr,ex,dir/"short-export",cancel,pages,err) == (count != 0), "short export");
        requireSupport(pages.pages==count, "short export progress");
    }
    {
        Recording r;
        r.tiff = true; r.W = 65; r.H = 2; r.planes = 2; r.adCh = 2; r.C = 4; r.Z = 1; r.T = 7;
        r.cfg.adZero = 10.25;
        std::vector<std::vector<uint16_t>> data(size_t(r.C)*r.T, std::vector<uint16_t>(size_t(r.W)*r.H));
        for (size_t i = 0; i < data.size(); ++i) {
            for (size_t x = 0; x < data[i].size(); ++x) data[i][x] = uint16_t((i+x)%37);
            r.pagePtr.push_back(i%5==1 || i/4==4 ? nullptr : data[i].data());
        }
        std::vector<RoiTraceItem> items(3);
        for (int i = 0; i < 3; ++i) {
            items[i].id = 13; items[i].plane2 = i-1; items[i].ratioZero = 7.75;
            items[i].idx = {0,64,65,65,97}; if (i) items[i].np = {2,64};
        }
        for (int stop : {-1,0,3,6}) {
            std::map<int,RoiTrace> baseline;
            for (int width : {1,2,3}) {
                batch::TestOptions control;
                control.limit = width; control.stop = stop; control.reverse = width==2;
                batch::testOptions() = &control;
                std::map<int,RoiTrace> out; out[13].v[1] = {-9.5f};
                std::atomic<int> progress{0};
                roiTraces(r,true,0,items,nullptr,nullptr,cancel,&progress,out);
                batch::testOptions() = nullptr;
                requireSupport(progress==(stop<0 ? r.T : stop), "ordered trace stop");
                if (width==1) baseline = out;
                for (int c = 0; c < 2; ++c)
                    requireSupport(sameBytes(out[13].v[c],baseline[13].v[c]) && sameBytes(out[13].np[c],baseline[13].np[c]),
                                   "trace float bits, NaNs, duplicate ids and neuropil");
            }
        }
    }
    aviIndexChecks(dir/"multipart.avi");
    auto bytes = [](const fs::path& p) {
        std::ifstream in(p, std::ios::binary);
        return std::vector<char>(std::istreambuf_iterator<char>(in), {});
    };
    {
        exportFixture(dir/"tiles.tif", 65, 21, 3);
        // Two independently opened kernel handles must serialize aliases of the same path.
        const auto target = dir/"pair.tif", sidecar = dir/"pair_missing.csv";
        std::future<bool> contender;
        std::string err;
        {
            ExportLock first;
            requireSupport(first.acquire(sidecar, err), "first export lock");
            std::promise<void> started;
            auto ready = started.get_future();
            contender = std::async(std::launch::async, [&] {
                ExportLock second;
                std::string message;
                started.set_value();
                return second.acquire(dir/"."/sidecar.filename(), message);
            });
            ready.wait();
            requireSupport(contender.wait_for(std::chrono::milliseconds(30)) == std::future_status::timeout,
                           "independent export lock blocks");
        }
        requireSupport(contender.get(), "waiting lock acquired after release");
        auto publishPair = [&](const std::string& generation, bool fail) {
            ExportFile image, list;
            std::string message;
            if (!image.create(target, message) || !list.create(sidecar, message)) return false;
            std::ofstream(image.path) << generation;
            std::ofstream(list.path) << generation;
            if (fail) fs::remove(image.path);
            return publishExport(image, target, list, sidecar, cancel, message);
        };
        auto writer = std::async(std::launch::async, [&] { return publishPair("first", false); });
        requireSupport(publishPair("second", false) && writer.get() && bytes(target) == bytes(sidecar),
                       "concurrent publishers commit matching generations");
        const auto beforeFailure = bytes(target);
        requireSupport(!publishPair("failed", true) && bytes(target) == beforeFailure && bytes(sidecar) == beforeFailure,
                       "TIFF rename failure restores the matching CSV");
        Recording fixture;
        requireSupport(fixture.openTiff({dir/"tiles.tif"}, {}, {}, err), "open export cancel fixture");
        std::ofstream(target) << "previous image";
        std::ofstream(sidecar) << "previous missing list";
        const auto oldImage = bytes(target), oldList = bytes(sidecar);
        for (bool duringRead : {true, false}) {
            std::atomic<bool> stop{false};
            ExportOptions options;
            options.planes = {0};
            options.proc.median = duringRead;
            batch::TestOptions controls;
            controls.limit = 1;
            int reads = 0;
            if (duringRead) controls.afterStackRead = [&] { ++reads; stop = true; };
            else controls.beforePublish = [&] { stop = true; };
            batch::testOptions() = &controls;
            ExportProgress progress;
            err.clear();
            const bool ok = exportTiff(fixture, nullptr, options, target, stop, progress, err);
            batch::testOptions() = nullptr;
            requireSupport(!ok && err == "Canceled" && bytes(target) == oldImage && bytes(sidecar) == oldList,
                           "canceled export preserves both generations");
            if (duringRead) requireSupport(reads == 1 && progress.pages == 0, "stop inside first filtered stack");
            for (const auto& f : fs::directory_iterator(dir))
                requireSupport(f.path().filename().string().find(".part.") == std::string::npos, "clean canceled staging");
        }
        {
            ExportOptions overwriteOpts;
            overwriteOpts.planes = {0};
            ExportProgress overwriteProg;
            err.clear();
            requireSupport(exportTiff(fixture, nullptr, overwriteOpts, target, cancel, overwriteProg, err),
                           "exportTiff overwrites existing destination");
            requireSupport(bytes(target) != oldImage && !fs::exists(sidecar),
                           "overwrite replaces TIFF and removes stale missing CSV");
            Recording reopened;
            requireSupport(reopened.openTiff({target}, {}, {}, err) && reopened.W == fixture.W && reopened.H == fixture.H &&
                               reopened.T == fixture.T,
                           "overwritten TIFF reopens cleanly");
            const auto movieTarget = dir / "overwrite.avi";
            {
                std::ofstream prev(movieTarget, std::ios::binary);
                prev << "previous movie";
            }
            const auto oldMovie = bytes(movieTarget);
            MovieOptions aviOpts;
            aviOpts.format = MovieOptions::kAvi;
            aviOpts.planes = {0};
            aviOpts.outH = fixture.H;
            std::atomic<int> movieProg{0};
            err.clear();
            requireSupport(writeMovie(fixture, true, 0, aviOpts, movieTarget, cancel, movieProg, err),
                           "writeMovie overwrites existing destination");
            const auto aviBytes = bytes(movieTarget);
            requireSupport(aviBytes != oldMovie && aviBytes.size() >= 12 &&
                               std::string(aviBytes.begin(), aviBytes.begin() + 4) == "RIFF",
                           "overwritten AVI has valid header");
            for (const auto& f : fs::directory_iterator(dir))
                requireSupport(f.path().filename().string().find(".part.") == std::string::npos,
                               "clean overwrite staging");
        }
        err.clear();
        Mosaic mosaic;
        for (int i = 0; i < 2; ++i) {
            auto tile = std::make_unique<Recording>();
            requireSupport(tile->openTiff({dir/"tiles.tif"}, {}, {}, err), "open mosaic tile");
            mosaic.tiles.push_back(std::move(tile));
        }
        mosaic.ox = {0,32}; mosaic.oy = {0,4}; mosaic.W = 97; mosaic.H = 69;
        mosaic.stepX = 1; mosaic.stepY = 1.5;
        auto& r = *mosaic.tiles.front();
        for (bool filtered : {false,true}) {
            ExportOptions options;
            options.planes = {0,0}; options.aspect = 2;
            options.proc.median = filtered; options.proc.gauss = filtered;
            for (int limit : {1,3}) {
                batch::TestOptions control; control.limit = limit;
                batch::testOptions() = &control;
                ExportProgress progress;
                const bool ok = exportTiff(r,&mosaic,options,dir/(limit==1 ? "ref" : "bat"),cancel,progress,err);
                batch::testOptions() = nullptr;
                requireSupport(ok && progress.pages == 42 && progress.read == (filtered ? 42 : 0), "mosaic batch progress");
            }
            requireSupport(bytes(dir/"ref")==bytes(dir/"bat"), "overlapping mosaic export");
        }
        MovieOptions options;
        options.format = MovieOptions::kTiff16; options.planes = {0,0}; options.average = 4; options.gap = true;
        for (int limit : {1,2}) {
            batch::TestOptions control; control.limit = limit;
            batch::testOptions() = &control;
            std::atomic<int> progress{0};
            bool ok = writeMovie(r,false,2,options,dir/(limit==1 ? "ref" : "bat"),cancel,progress,err);
            batch::testOptions() = nullptr;
            requireSupport(ok && progress==3, "movie along Z");
        }
        requireSupport(bytes(dir/"ref")==bytes(dir/"bat"), "movie along Z with duplicate planes");
    }
    for (int side : {1, 63, 64, 65}) {
        const auto input = dir/"input.tif";
        exportFixture(input, side, 7, 1);
        for (const std::string name : {"raw", "rgb", "avi", "roi", "roi-mc", "export", "stack"}) {
            if (name == "stack") exportFixture(input, side, 21, 3);
            batch::TestOptions serial;
            serial.limit = 1;
            exportBenchmark(input, dir/"reference", name, serial, 4);
            if (side == 65) {
                using Stage = batch::Allocation;
                std::vector<Stage> failures = {Stage::slot, Stage::read};
                if (name == "raw" || name == "avi") failures.push_back(Stage::average);
                if (name == "avi") failures.push_back(Stage::jpeg);
                if (name == "roi") failures.push_back(Stage::result);
                if (name == "export" || name == "rgb") failures.push_back(Stage::render);
                for (Stage stage : failures) {
                    batch::TestOptions trial;
                    trial.limit = 3; trial.failAt = stage; trial.failUnit = stage == Stage::slot ? 1 : 4;
                    exportBenchmark(input, dir/"result", name, trial, 4);
                    requireSupport(trial.injected && trial.fallback >= 0 && bytes(dir/"reference")==bytes(dir/"result"),
                                   "allocation retry resumes from unpublished prefix");
                }
            }
            if (side == 65 && name != "roi" && name != "roi-mc") {
                for (int stop : {0, 3, 6}) {
                    batch::TestOptions interrupted;
                    interrupted.limit = 3; interrupted.stop = stop;
                    auto existing = dir/"result";
                    { std::ofstream sentinel(existing, std::ios::binary); sentinel << "existing"; }
                    bool canceled = false;
                    try { exportBenchmark(input, existing, name, interrupted, 4); }
                    catch (const std::runtime_error& e) { canceled = std::string(e.what()) == "Canceled"; }
                    auto retained = bytes(existing);
                    requireSupport(canceled && std::string(retained.begin(),retained.end())=="existing", "preserve destination on cancel");
                    for (auto& f : fs::directory_iterator(dir))
                        requireSupport(f.path().filename().string().find(".part.") == std::string::npos, "clean temporary export");
                }
            }
            for (int limit : {2, 3}) {
                batch::TestOptions parallel;
                parallel.limit = limit;
                parallel.reverse = limit == 2;
                if (limit == 2) parallel.failPrepare = 4;
                else parallel.failCommit = 4;
                exportBenchmark(input, dir/"result", name, parallel, 4);
                requireSupport(bytes(dir/"reference") == bytes(dir/"result"), "ordered batch byte comparison");
            }
        }
    }
}

int main(int argc, char** argv) {
    try {
        if (argc == 6 && !std::strcmp(argv[1], "--export-fixture")) {
            exportFixture(std::filesystem::u8path(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]));
            return 0;
        }
        if (argc == 6 && !std::strcmp(argv[1], "--export-bench")) {
            vproc::batch::TestOptions opt;
            opt.limit = std::stoi(argv[5]);
            exportBenchmark(std::filesystem::u8path(argv[2]), std::filesystem::u8path(argv[3]), argv[4], opt);
            return 0;
        }
        if (argc == 3 && !std::strcmp(argv[1], "--projection-bench")) { projectionBenchmark(std::filesystem::u8path(argv[2])); return 0; }
        if(argc==3 && !std::strcmp(argv[1],"--fixture")) { fixture(std::filesystem::u8path(argv[2])); return 0; }
        if (argc == 4 && !std::strcmp(argv[1], "--load-time")) return loadTime(std::filesystem::u8path(argv[2]), std::filesystem::u8path(argv[3]));
        bool bench=false; int implementation=2, threads=4, repeats=5, pattern=3; const char* which="all";
        for(int i=1;i<argc;++i) {
            if(!std::strcmp(argv[i],"--bench")) bench=true;
            else if(!std::strcmp(argv[i],"--reference")) implementation=0;
            else if(!std::strcmp(argv[i],"--stage1")) implementation=1;
            else if(!std::strcmp(argv[i],"--case") && i+1<argc) which=argv[++i];
            else if(!std::strcmp(argv[i],"--threads") && i+1<argc) threads=std::atoi(argv[++i]);
            else if(!std::strcmp(argv[i],"--repeats") && i+1<argc) repeats=std::atoi(argv[++i]);
            else if(!std::strcmp(argv[i],"--pattern") && i+1<argc) pattern=std::atoi(argv[++i]);
            else throw std::runtime_error("usage: neo2p_view_process_test [--bench [--reference] --case NAME --threads N --repeats N]");
        }
        if(threads<1 || threads>4 || repeats<1 || repeats>30) throw std::runtime_error("threads 1..4, repeats 1..30");
        if(pattern<0 || pattern>4) throw std::runtime_error("pattern 0=random, 1=extremes, 2=constant, 3=structured, 4=rounding");
        if(!bench) exportBatchChecks(), cubicChecks(), checks(), motionRangeChecks(), smallImageDefaultChecks(), firstReferenceSmallRangeChecks(), smallRangeSameAsDefaultChecks(), rectBlockChecks(), motionApplyChecks(), renderTileChecks(), floatToInt16Checks(), scanViewChecks();
        else {
            std::puts("case,implementation,width,height,depth,channels,threads,repeats,pattern,median_ms,min_ms,max_ms,checksum,peak_working_set_MiB");
            bool found=false;
            for(const Case& c:cases) if(!std::strcmp(which,"all") || !std::strcmp(which,c.name)) {
                found=true; benchmark(c,implementation,threads,repeats,pattern);
            }
            if(!found) throw std::runtime_error("unknown benchmark case");
        }
    } catch(const std::exception& e) { std::fprintf(stderr,"FAIL: %s\n",e.what()); return 1; }
}
