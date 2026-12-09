// Deterministic regression and opt-in real recording benchmark.
#include "pipeline.h"
#include "recording_process.h"
#include "s2p_shared.h"
#include "plain_tiff.h"
#include "perf_mc_float_reference.h"
#include "perf_mc_pool_reference.h"
#include "motion_pooling.h"
#include "perf_mc_observed_reference.h"
#include "s2p_run.h"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <cstring>
#include <random>
#include <limits>

using namespace neo2p;
using namespace neo2p::core::vproc;
namespace fs=std::filesystem;
static void require(bool ok,const std::string& message){if(!ok)throw std::runtime_error(message);}
template<class T> static uint64_t hash(const std::vector<T>& v){
    uint64_t h=1469598103934665603ULL;const auto* p=reinterpret_cast<const unsigned char*>(v.data());
    for(size_t i=0;i<v.size()*sizeof(T);++i){h^=p[i];h*=1099511628211ULL;}return h;
}
static void bench(const fs::path& input,const fs::path& dest){
    fs::create_directories(dest);std::vector<Member> members;std::string err;
    require(openSession({input},1,members,err),err);const auto& r=*members[0].r;
    std::atomic<bool> cancel{false};scan::GeometryOverride manual;
    manual.bidirectional=true;manual.forwardParity=0;manual.fillTime=0;
    auto scan=ViewScan::estimate(r,manual,40,cancel,err);require(bool(scan),err);
    require(scan->save(dest/"scan.json",err),err);
    std::printf("data %dx%d T=%d C=%d scan_applied=%d\n",r.W,r.H,r.T,r.C,scan->applied());
    for(int enabled=0;enabled<2;++enabled){
        auto motion=std::make_shared<MotionTable>();motion->T=r.T;motion->Z=r.Z;
        if(enabled)motion->scanFingerprint=scan->id();
        for(int s=0;s<r.planes;++s){PlaneMotion p;p.plane=s;p.width=r.W;p.height=r.H;p.frames.resize(size_t(r.T)*r.Z);
            for(size_t t=0;t<p.frames.size();++t){auto& sh=p.frames[t];sh.ok=true;sh.rigid[0]=float(int(t%11)-5)*.125f;sh.rigid[1]=float(int(t%7)-3)*.25f;}
            motion->planes.push_back(std::move(p));}
        require(motion->save(dest/(enabled?"scan_motion.json":"raw_motion.json"),err,true),err);
        for(int repeat=0;repeat<3;++repeat){
            using Clock=std::chrono::steady_clock;auto start=Clock::now();const bool want[3]={true,true,true};
            auto p=projectAll(r,true,0,0,want,motion.get(),&cancel,nullptr,0,enabled?scan.get():nullptr);
            double secs=std::chrono::duration<double>(Clock::now()-start).count();
            std::printf("projection scan=%d repeat=%d seconds=%.6f hash=%llu,%llu,%llu,%llu\n",enabled,repeat,secs,hash(p.mean),hash(p.std),hash(p.max),hash(p.invalid));std::fflush(stdout);
            ExportOptions o;for(int s=0;s<r.planes;++s)o.planes.push_back(s);o.proc.motion=motion;if(enabled)o.proc.scan=scan;ExportProgress progress;
            start=Clock::now();require(exportTiff(r,nullptr,o,dest/(enabled?"scan.tif":"raw.tif"),cancel,progress,err),err);
            secs=std::chrono::duration<double>(Clock::now()-start).count();
            std::printf("export scan=%d repeat=%d seconds=%.6f\n",enabled,repeat,secs);std::fflush(stdout);
        }
    }
}
static void safetyChecks(){
    for(bool alongZ:{false,true})for(int pattern=0;pattern<4;++pattern){
        const int T=alongZ?3:307,Z=alongZ?307:3;
        PlaneMotion slow;slow.frames.resize(size_t(T)*Z);
        for(int t=0;t<T;++t)for(int z=0;z<Z;++z){
            const int i=alongZ?z:t,line=alongZ?t:z;
            auto& s=slow.frames[size_t(t)*Z+z];
            s.ok=line!=2&&(pattern==0||(pattern==1&&(i==19||i==281))||(pattern==2&&i==150));
            s.rigid[0]=float(i)*.13f;s.rigid[1]=float(i)*-.037f;
            if(i%2){s.dx={s.rigid[0],.125f};s.dy={.25f,s.rigid[1]};s.good={1,0};}
        }
        auto fast=slow;fast.prepareInterpolation(T,Z,alongZ);
        for(int t=0;t<T;++t)for(int z=0;z<Z;++z){
            PlaneMotion::Shift a,b;bool ia,ib;
            bool ha=slow.shiftAt(t,z,T,Z,alongZ,a,&ia),hb=fast.shiftAt(t,z,T,Z,alongZ,b,&ib);
            require(ha==hb&&ia==ib&&fast.shiftAvailable(t,z,T,Z,alongZ)==ha,"shift availability");
            if(ha)require(!std::memcmp(a.rigid,b.rigid,sizeof(a.rigid))&&hash(a.dx)==hash(b.dx)&&hash(a.dy)==hash(b.dy)&&a.good==b.good,"interpolated shift bits");
        }
    }
    PlaneMotion longGap;longGap.frames.resize(200000);longGap.frames.front().ok=longGap.frames.back().ok=true;
    longGap.frames.back().rigid[0]=1;longGap.prepareInterpolation(200000,1,false);
    for(int t=0;t<200000;++t){PlaneMotion::Shift s;require(longGap.shiftAt(t,0,200000,1,false,s),"long gap");}
    std::mt19937 rng(714);
    for(int nb:{1,3,41})for(int width:{1,63,1025})for(int missing=0;missing<3;++missing){
        const size_t px=size_t(width)*3;std::vector<float> expected(px*nb);
        for(size_t i=0;i<expected.size();++i){expected[i]=float(int(rng()%200001)-100000)*.013f;
            if(missing==1&&i%7==0)expected[i]=i%2?std::numeric_limits<float>::infinity():std::numeric_limits<float>::quiet_NaN();
            if(missing==2)expected[i]=std::numeric_limits<float>::quiet_NaN();}
        auto actual=expected;
        for(size_t i=0;i<px;++i){double sum=0;int n=0;for(int t=0;t<nb;++t){float v=expected[size_t(t)*px+i];if(std::isfinite(v)){sum+=v;++n;}}
            if(n==nb)continue;float fill=n?float(sum/n):0.f;for(int t=0;t<nb;++t)if(!std::isfinite(expected[size_t(t)*px+i]))expected[size_t(t)*px+i]=fill;}
        fillNonFiniteBins(actual,nb,3,width);require(hash(actual)==hash(expected),"tiled fill bits");
    }
    const auto bytes=binningSlotBytes(2,1024,64,0);
    require(bytes==131072,"slot allocation estimate");
    require(boundedBinningSlots(64,3,bytes,1<<20)==3,"slots bounded by bins");
    require(boundedBinningSlots(64,100,bytes,1<<20)==8,"slots bounded by RAM");
    require(boundedBinningSlots(64,100,bytes,1<<20,3)==5,"halo budget");
    require(boundedBinningSlots(64,100,bytes,0,16)==1,"mandatory slot despite zero RAM");
    require(binningSlotBytes(SIZE_MAX,1024,64,0)==0,"budget overflow");
    require(binningMemoryBudget(uint64_t(256)<<30)==uint64_t(64)<<30,"no fixed 1 GiB cap");
    for(int w:{512,2048})for(int planes:{1,4}){
        const auto slot=binningSlotBytes(planes,size_t(w)*w,12,size_t(w)*((w+63)/64));
        for(uint64_t available:{uint64_t(0),uint64_t(1024),uint64_t(3)<<30,uint64_t(256)<<30})
            require(boundedBinningSlots(72,100,slot,binningMemoryBudget(available),16)>=1,"large halo remains runnable");
    }

}
static void floatChecks(){
    using namespace neo2p::core::motion;
    std::mt19937 rng(319);ThreadPool pool(4);
    for(int W:{1,2,65,128})for(int H:{1,3,37})for(auto mode:{Interpolation::Bilinear,Interpolation::Bicubic})
    for(int field=0;field<2;++field)for(float shift:{0.f,.125f,-.3f,1.f,200.f,std::numeric_limits<float>::quiet_NaN()}){
        Result r;r.rigid[0]=shift;r.rigid[1]=-shift*.7;
        if(field){r.bx=r.by=2;r.cx={0.f,float(W-1)};r.cy={0.f,float(H-1)};r.dx={shift,1.f,-1.3f,.17f};r.dy={.7f,shift,-2.f,0.f};}
        std::vector<float> src(size_t(W)*H),actual(src.size());std::vector<uint8_t> source(src.size()),support(src.size()),expected(src.size());
        for(size_t i=0;i<src.size();++i){src[i]=float(int(rng()%200001)-100000)*.0017f;source[i]=i%11!=0;}
        std::vector<float> value(src.size());perf_reference::warpOriginal(W,H,src.data(),r,value.data(),mode);
        for(bool masked:{false,true})for(bool parallel:{false,true}){
            supportShiftsFloat(W,H,r,expected.data(),mode,masked?source.data():nullptr);
            applyShiftsFloat(W,H,src.data(),r,actual.data(),mode,support.data(),masked?source.data():nullptr,parallel?&pool:nullptr);
            if(std::memcmp(actual.data(),value.data(),actual.size()*4)){
                for(size_t i=0;i<actual.size();++i)if(std::memcmp(&actual[i],&value[i],4)){
                    std::fprintf(stderr,"warp mismatch W=%d H=%d mode=%d field=%d shift=%g masked=%d parallel=%d pixel=%zu got=%a expected=%a\n",W,H,int(mode),field,shift,masked,parallel,i,actual[i],value[i]);
                    break;}
                require(false,"float warp bits");
            }
            require(support==expected,"combined support bits");
        }
    }
}
static void scanChecks(){
    using namespace neo2p::preprocess;using namespace neo2p::core;
    const auto dir=fs::temp_directory_path()/fs::u8path("neo2p_perf_mc_"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directory(dir);struct Clean{fs::path p;~Clean(){std::error_code e;fs::remove_all(p,e);}}clean{dir};
    constexpr int W=128,H=64,T=17;const size_t px=W*H;
    std::string err;neo2p::core::PlainTiffWriter writer;neo2p::core::PlainTiffWriter::Layout layout;layout.width=W;layout.height=H;layout.frames=T;layout.channels=2;
    require(writer.open(dir/"input.tif",layout,err),err);std::vector<uint16_t> raw(px),pattern(px);std::mt19937 rng(819);
    for(auto& v:pattern)v=uint16_t(1000+rng()%3000);
    for(int t=0;t<T;++t)for(int c=0;c<2;++c){
        for(int y=0;y<H;++y)for(int x=0;x<W;++x)raw[size_t(y)*W+x]=pattern[size_t(std::clamp(y+t%3-1,0,H-1))*W+std::clamp(x+t%5-2,0,W-1)]+c*10;
        require(writer.writePage(writer.pageIndex(c,0,t),raw.data(),err),err);}
    require(writer.close(1,err),err);std::vector<Member> members;require(openSession({dir/"input.tif"},1,members,err),err);
    auto& rec=*members[0].r;std::atomic<bool> cancel{false};scan::GeometryOverride manual;
    manual.bidirectional=true;manual.forwardParity=0;manual.fillTime=0;
    auto scan=ViewScan::estimate(rec,manual,T,cancel,err);require(bool(scan),err);
    rec.pagePtr[3*2+1]=nullptr;rec.pagePtr[10*2]=nullptr;
    MotionTable table;table.T=T;table.Z=1;PlaneMotion p;p.width=W;p.height=H;p.frames.resize(T);
    for(int t=0;t<T;++t){p.frames[t].ok=t%3!=0;p.frames[t].rigid[0]=.125f*(t-8);p.frames[t].rigid[1]=-.27f;}
    p.prepareInterpolation(T,1,false);table.planes.push_back(p);
    for(auto mode:{motion::Interpolation::Bilinear,motion::Interpolation::Bicubic}){
        table.opt.interpolation=mode;table.scanFingerprint=scan->id();const bool want[3]={true,true,true};
        for(int stop:{-1,9}){
            ProjectionTestOptions serial;serial.batchLimit=1;serial.stopAt=stop;
            const auto ref=projectAllForTest(rec,true,0,0,want,&table,&cancel,nullptr,0,serial,scan.get());
            for(int batch:{2,5,0})for(int fail:{-1,4}){
                ProjectionTestOptions parallel;parallel.batchLimit=batch;parallel.stopAt=stop;parallel.failDecodeAt=fail;
                const auto got=projectAllForTest(rec,true,0,0,want,&table,&cancel,nullptr,0,parallel,scan.get());
                require(hash(ref.mean)==hash(got.mean)&&hash(ref.std)==hash(got.std)&&hash(ref.max)==hash(got.max)&&ref.invalid==got.invalid,"Scan projection time order and fallback");
            }
        }
        for(bool enabled:{false,true})for(int xb:{1,2,4})for(bool aligned:{false,true}){
            Chain chain(members,xb);Options opts;opts.manualScan=manual;opts.scanFrames=T;if(enabled)opts.scan=ScanMode::Auto;
            std::string report;require(chain.calibrate(opts,{},report,err,cancel,2),err);
            table.scanFingerprint=enabled?chain.id():"";chain.motion(&table);
            AlignTable al;PlaneAlign pa;pa.map.W=W/xb;pa.map.H=H;pa.map.sx.resize(px/xb);pa.map.sy.resize(px/xb);
            for(int y=0;y<H;++y)for(int x=0;x<W/xb;++x){pa.map.sx[size_t(y)*(W/xb)+x]=x+.2f;pa.map.sy[size_t(y)*(W/xb)+x]=y-.125f;}
            al.planes.push_back(pa);if(aligned)chain.align(&al);
            for(int t:{0,3,8,10,16})for(int c=0;c<2;++c){
                std::vector<float> a(px/xb),b(a.size());std::vector<uint64_t> before,after;
                bool had=chain.read(t,{0,c},Stage::Align,a.data());bool mask=chain.observed(t,{0,c},before);
                bool got=chain.read(t,{0,c},Stage::Align,b.data(),&after);
                require(got==(had&&mask),"combined lane acquisition");
                if(got)require(!std::memcmp(a.data(),b.data(),a.size()*4)&&before==after,"combined Chain values and packed validity");
            }
        }
    }
    // Explicit old observed oracle, including partial rows and gaps. Current raw
    // readers only return complete pages, so inject the Frame's source support.
    for(bool corrected:{false,true})for(int xb:{1,2,4}){
        rec.gapMask.clear();
        auto saved=scan->manifest();
        for(auto& lane:saved["members"][0]["lanes"]){auto& e=lane["estimate"];
            e["applied"]=corrected;e["phase_only"]=true;e["applied_tau"]=0.;e["applied_effective_phase"]=.25;}
        Chain checked(members,xb);Options opt;opt.scan=ScanMode::File;opt.manualScan=manual;
        std::string report;require(checked.calibrate(opt,{},report,err,cancel,2,{},&saved),err);
        const auto scanFile=dir/"controlled-scan.json";{std::ofstream f(scanFile);f<<checked.calibration();}
        auto view=ViewScan::load(rec,scanFile,err);require(bool(view),err);
        rec.gapMask.assign((px+63)/64,0);rec.gapMask[0]=3;
        for(int shiftMode=0;shiftMode<4;++shiftMode)for(int maskMode=0;maskMode<3;++maskMode)for(int alignMode=0;alignMode<3;++alignMode){
            MotionTable mt;mt.T=T;mt.Z=1;mt.scanFingerprint=view->id();PlaneMotion p;p.width=W;p.height=H;p.frames.resize(T);
            for(auto& sh:p.frames){sh.ok=true;sh.rigid[0]=shiftMode==2?1.f:shiftMode==3?.125f:0.f;sh.rigid[1]=shiftMode==3?-.27f:0.f;}
            mt.planes.push_back(p);const auto* motion=shiftMode?&mt:nullptr;checked.motion(motion);
            Frame source;source.width=W;source.height=H;source.channels=2;source.gaps=rec.gapMask;
            if(maskMode){source.initInvalid(maskMode==2);source.markInvalid(0,0);source.markInvalid(W*7+63,1);source.markInvalid(px-1,1);}
            AlignTable al;al.scanFingerprint=view->id();PlaneAlign pa;pa.map.W=W/xb;pa.map.H=H;pa.map.sx.resize(px/xb);pa.map.sy.resize(px/xb);
            for(int y=0;y<H;++y)for(int x=0;x<W/xb;++x){auto i=size_t(y)*(W/xb)+x;
                pa.map.sx[i]=float(x)+(alignMode==2?.2f:0.f);pa.map.sy[i]=float(y)-(alignMode==2?.125f:0.f);}
            if(alignMode==2)pa.map.sx[1]=std::numeric_limits<float>::quiet_NaN();
            al.planes.push_back(pa);checked.align(alignMode?&al:nullptr);
            for(int c=0;c<2;++c){
                std::vector<float> a(px/xb),b(px/xb);std::vector<uint64_t> bits;
                require(checked.read(8,{0,c},Stage::Align,a.data()),"partial source values reference");
                require(checked.read(8,{0,c},Stage::Align,b.data(),&bits,&source),"partial source fused read");
                require(!std::memcmp(a.data(),b.data(),a.size()*4),"partial source leaves values identical");
                require(bits==perf_reference::observedOriginal(source,c,corrected,motion,8,xb,alignMode?&pa.map:nullptr),"Chain old observed partial/gap/map bits");
                if(xb==1){
                    std::vector<float> v,old;require(view->read(rec,8,0,0,c,old,motion,alignMode?&al:nullptr),"view values reference");
                    require(view->read(rec,8,0,0,c,v,motion,alignMode?&al:nullptr,nullptr,&bits,nullptr,&source),"view partial source read");
                    require(!std::memcmp(v.data(),old.data(),v.size()*4)&&bits==perf_reference::observedOriginal(source,c,corrected,motion,8,1,alignMode?&pa.map:nullptr),"ViewScan old observed partial/gap/map bits");
                }
            }
        }
    }
    rec.gapMask.clear();
    Chain chain(members,1);Options opts;opts.manualScan=manual;opts.scanFrames=T;opts.scan=ScanMode::Auto;
    std::string report;require(chain.calibrate(opts,{},report,err,cancel,2),err);
    for(bool spread:{false,true})for(int passes:{1,2}){
        MotionOptions opts;opts.nonrigid=true;opts.block=32;opts.refFrames=8;opts.spreadRef=spread;opts.passes=passes;
        motion::ThreadPool one(1),many(4);std::vector<PlaneMotion> a,b;
        require(chain.measure(0,opts,{{0,1}},one,a,cancel,err),err);
        require(chain.measure(0,opts,{{0,1}},many,b,cancel,err),err);
        require(a.size()==1&&b.size()==1&&a[0].hasMeasuredShift(),"measured reference fixture");
        require(a[0].bx==b[0].bx&&a[0].by==b[0].by&&a[0].cx==b[0].cx&&a[0].cy==b[0].cy,"reference block grid");
        for(int t=0;t<T;++t){const auto& x=a[0].frames[t];const auto& y=b[0].frames[t];
            require(x.ok==y.ok&&!std::memcmp(x.rigid,y.rigid,sizeof(x.rigid))&&hash(x.dx)==hash(y.dx)&&hash(x.dy)==hash(y.dy)&&x.good==y.good,"parallel reference preserves motion bits");}
    }
}

static std::vector<char> fileBytes(const fs::path& p){
    std::ifstream f(p,std::ios::binary);require(bool(f),"read test output: "+p.u8string());
    return {std::istreambuf_iterator<char>(f),std::istreambuf_iterator<char>()};
}
static void channelLimitChecks(){
    using namespace neo2p::preprocess;
    const auto dir=fs::temp_directory_path()/fs::u8path("neo2p_channels_"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directory(dir);struct Clean{fs::path p;~Clean(){std::error_code e;fs::remove_all(p,e);}}clean{dir};
    neo2p::core::PlainTiffWriter writer;neo2p::core::PlainTiffWriter::Layout l;l.width=l.height=32;l.channels=5;l.frames=3;std::string err,report;
    require(writer.open(dir/"five.tif",l,err),err);std::vector<uint16_t> raw(1024,100);
    for(int t=0;t<3;++t)for(int c=0;c<5;++c)require(writer.writePage(writer.pageIndex(c,0,t),raw.data(),err),err);
    require(writer.close(1,err),err);std::vector<Member> members;require(openSession({dir/"five.tif"},1,members,err),err);
    const auto& r=*members[0].r;require(r.adCh==5,"five channel fixture");std::atomic<bool> cancel{false};
    scan::GeometryOverride manual;manual.bidirectional=true;manual.forwardParity=0;manual.fillTime=0;
    auto view=ViewScan::estimate(r,manual,3,cancel,err);require(bool(view),err);
    Chain chain(members,1);Options opts;opts.scan=ScanMode::Auto;opts.manualScan=manual;opts.scanFrames=3;
    require(chain.calibrate(opts,{},report,err,cancel,2),err);
    std::vector<float> v(1024);std::vector<uint64_t> bits;
    require(chain.read(0,{0,3},Stage::Align,v.data(),&bits),"fourth channel retained");
    require(!chain.read(0,{0,4},Stage::Align,v.data(),&bits)&&!view->read(r,0,0,0,4,v,nullptr,nullptr,nullptr,&bits),"fifth channel skipped as before");
    require(!chain.read(0,{0,0},Stage::Raw,v.data(),&bits)&&!chain.read(0,{0,0},Stage::Scan,v.data(),&bits),"unsupported raw support stage rejected");
    const bool want[3]={true,true,true};auto p=projectAll(r,true,0,0,want,nullptr,&cancel,nullptr,0,view.get());
    require(p.invalid.size()==5120&&std::all_of(p.invalid.begin()+4096,p.invalid.end(),[](uint8_t b){return b!=0;}),"fifth channel not aggregated");
}
static void memoryChecks(const fs::path& keep={}){
    const auto dir=keep.empty()?fs::temp_directory_path()/fs::u8path("neo2p_memory_"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())):keep;
    fs::create_directories(dir/"proc/self");fs::create_directories(dir/"cgroup/team/leaf");
    struct Clean{fs::path p;~Clean(){if(!p.empty()){std::error_code e;fs::remove_all(p,e);}}}clean{keep.empty()?dir:fs::path{}};
    auto put=[](const fs::path& p,const std::string& s){std::ofstream f(p);f<<s;};
    const auto proc=dir/"proc",cg=dir/"cgroup";
    require(linuxAvailableMemory(123,proc,cg)==123,"meminfo missing fallback");
    put(proc/"meminfo","MemFree: 1 kB\nMemAvailable: 8192 kB\n");
    require(linuxAvailableMemory(123,proc,cg)==8192*1024,"MemAvailable includes cache");
    put(proc/"self/cgroup","0::/team/leaf\n");put(cg/"memory.max","max");
    put(cg/"team/memory.max","4194304");put(cg/"team/memory.current","1048576");
    put(cg/"team/leaf/memory.max","2097152");put(cg/"team/leaf/memory.current","1048576");
    require(linuxAvailableMemory(123,proc,cg)==1048576,"nested cgroup headroom");
    put(cg/"team/leaf/memory.current","3145728");
    require(linuxAvailableMemory(123,proc,cg)==0,"exhausted cgroup saturates");
    std::atomic<bool> cancel{false};std::string err,report;std::vector<PlaneOutput> out;
    for(int W:{512,2048}){
        const int T=W==512?19:3,radius=W==512?8:1;const size_t px=size_t(W)*W;
        const auto input=dir/(std::to_string(W)+".tif");neo2p::core::PlainTiffWriter writer;neo2p::core::PlainTiffWriter::Layout l;
        l.width=l.height=W;l.channels=4;l.frames=T;require(writer.open(input,l,err),err);
        std::vector<uint16_t> raw(px);
        for(int t=0;t<T;++t)for(int c=0;c<4;++c){
            for(size_t i=0;i<px;++i)raw[i]=uint16_t(100+c*7+(i*13+t*19)%2000);
            require(writer.writePage(writer.pageIndex(c,0,t),raw.data(),err),err);
        }
        require(writer.close(1,err),err);raw.clear();raw.shrink_to_fit();
        std::vector<Member> members;require(openSession({input},1,members,err),err);
        RunOptions o;o.motion=RunOptions::kNone;o.fs=30;o.cells=false;o.keepBinned=true;o.binSize=2;o.threads=2;
        o.preprocessing.filters.time=preprocess::FilterKind::Mean;o.preprocessing.filters.t=radius*2+1;
        // C=4 but select one lane for the 2048 case; slot memory must use P=1.
        if(W==2048)o.channel=2;
        const int P=W==512?4:1;
        BinningTestHooks hooks;o.binningTestHooks=&hooks;
        const auto high=dir/(std::to_string(W)+"-high"),low=dir/(std::to_string(W)+"-low");
        hooks.availableBytes=uint64_t(256)<<30;
        require(runPipeline(members,o,high,out,report,err,cancel),"unbounded schedule: "+err);
        require(hooks.slots==std::min(4,T)&&hooks.slotBytes<uint64_t(P)*(px*8+size_t(W)*((W+63)/64)*8+1024),"actual selected-lane slot allocation");
        hooks.availableBytes=0;
        require(runPipeline(members,o,low,out,report,err,cancel),"one slot + mandatory halo: "+err);
        require(hooks.slots==1&&hooks.ringSize==1+2*radius,"one centre plus mandatory ring halo");
        for(int k=0;k<P;++k)for(const char* leaf:{"binned.npy","meanImg.npy","stdImg.npy","maxImg.npy","minImg.npy"}){
            const auto plane="plane"+std::to_string(W==2048?2:k);
            require(fileBytes(high/plane/leaf)==fileBytes(low/plane/leaf),"low RAM pipeline output bits");
        }
        // Fail at the real scratch allocation boundary, with previous outputs in place.
        const auto target=low/(W==2048?"plane2":"plane0");
        put(target/"mov.npy","old movie");put(target/"data.bin.new","old binary");
        auto bins=fileBytes(target/"binned.npy");
        hooks.failAllocation=true;o.movie=o.dataBin=true;
        require(!runPipeline(members,o,low,out,report,err,cancel)&&err=="Binning scratch: out of memory","injected scratch allocation failure");
        require(fileBytes(target/"binned.npy")==bins&&fileBytes(target/"mov.npy")==std::vector<char>({'o','l','d',' ','m','o','v','i','e'})&&
            fileBytes(target/"data.bin.new")==std::vector<char>({'o','l','d',' ','b','i','n','a','r','y'}),"prior files survive scratch failure");
    }
    // Registered GUI source uses a different per-bin working set.
    ::s2p::Source source;source.W=65;source.H=32;source.T=9;source.fs=30;source.planes.resize(4);
    for(int c=0;c<4;++c)source.planes[c].channel=c;
    source.frame=[](int t,const std::vector<int>& which,const std::vector<float*>& values){
        for(size_t c=0;c<which.size();++c)for(int i=0;i<2080;++i)values[c][i]=float((t*19+i*13+which[c])%1000)/7;return true;};
    ::s2p::RunOptions opts;opts.fs=30;opts.threads=4;opts.keepBinned=true;opts.binSize=3;
    opts.detect.thresholdScaling=1e6;BinningTestHooks hooks;opts.binningTestHooks=&hooks;
    std::vector<::s2p::PlaneResult> planes;
    hooks.availableBytes=uint64_t(256)<<30;require(::s2p::run(source,opts,dir/"gui-high",planes,report,err,cancel),err);
    require(hooks.slots==3,"GUI slots bounded by bin count");
    hooks.availableBytes=0;require(::s2p::run(source,opts,dir/"gui-low",planes,report,err,cancel),err);
    require(hooks.slots==1,"GUI minimum slot");
    for(int k=0;k<4;++k)for(const char* leaf:{"binned.npy","meanImg.npy","stdImg.npy","maxImg.npy","minImg.npy"})
        require(fileBytes(dir/"gui-high"/("plane"+std::to_string(k))/leaf)==fileBytes(dir/"gui-low"/("plane"+std::to_string(k))/leaf),"low RAM GUI output bits");
}
static void poolingChecks(bool benchmark=false){
    using namespace neo2p::core::motion;using Clock=std::chrono::steady_clock;
    std::vector<std::pair<int,int>> grids=benchmark?std::vector<std::pair<int,int>>{{60,41}}:
        std::vector<std::pair<int,int>>{{1,1},{1,19},{19,1},{3,7},{17,13},{29,31},{60,41}};
    for(auto [nx,ny]:grids)for(int repeat=0;repeat<(benchmark?3:1);++repeat){
        const int nb=nx*ny;auto start=Clock::now();
        auto once=perf_reference::poolWeights(nx,ny),twice=perf_reference::poolTwice(nx,ny,once);
        const double oldSeconds=std::chrono::duration<double>(Clock::now()-start).count();start=Clock::now();
        const auto actual=blockPoolingSparse(nx,ny);
        const double newSeconds=std::chrono::duration<double>(Clock::now()-start).count();
        for(int pass=0;pass<2;++pass){const auto& dense=pass?twice:once;const auto& pool=actual[pass];size_t at=0;
            for(int b=0;b<nb;++b){require(pool.offsets[b]==int(at),"pool row start");
                for(int a=0;a<nb;++a){const float w=dense[size_t(b)*nb+a];if(w<1e-6f)continue;
                    require(at<pool.weights.size()&&pool.indices[at]==a&&!std::memcmp(&w,&pool.weights[at],4),"sparse pool weights and threshold bits");++at;}
                require(pool.offsets[b+1]==int(at),"pool row end");}
            require(at==pool.weights.size(),"pool length");}
        if(benchmark)std::printf("pool %dx%d repeat=%d dense=%.6f sparse=%.6f seconds bits=equal\n",nx,ny,repeat,oldSeconds,newSeconds);
    }
    if(!benchmark){const auto large=blockPoolingSparse(120,96);require(large[1].weights.size()<=size_t(120)*96*289,"bounded pooling stencil");}
}
int main(int argc,char** argv){try{
    if(argc==4&&std::string(argv[1])=="--bench"){bench(fs::u8path(argv[2]),fs::u8path(argv[3]));return 0;}
    if(argc==3&&std::string(argv[1])=="--memory-fixture"){memoryChecks(fs::u8path(argv[2]));return 0;}
    if(argc==2&&std::string(argv[1])=="--pool-bench"){poolingChecks(true);return 0;}
    safetyChecks();floatChecks();scanChecks();poolingChecks();channelLimitChecks();memoryChecks();std::puts("perf_mc: ok");return 0;
}catch(const std::exception& e){std::fprintf(stderr,"perf_mc: %s\n",e.what());return 1;}}
