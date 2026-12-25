// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE).
#include "preprocess.h"
#include "preprocess_preview.h"
#include "preprocess_handoff.h"
#include "commands.h"
#include "pipeline.h"
#include "s2p_run.h"
#include "s2p_view.h"
#include "s2p_opt.h"
#include "run_artifacts.h"
#include "result_recording.h"
#include "detection_history.h"
#include "signal_settings.h"
#include "quick_config.h"
#include <future>
#include <thread>
#include "plain_tiff.h"
#include "finite_bits.h"
#include "cell_size.h"
#include "npy.h"
#include "test_temp_env.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <iostream>
#include <map>
#ifdef _WIN32
#include <psapi.h>
#endif

namespace fs=std::filesystem;
using namespace neo2p;
using namespace neo2p::preprocess;
using namespace neo2p::core::vproc;
using nlohmann::json;
static int failures=0;
static void check(const char* name,bool ok,const std::string& err={}){
    std::printf("  %s  %s  %s\n",ok?"PASS":"FAIL",name,err.c_str());if(!ok)++failures;
}
static bool closeEnough(float a,float b){return std::abs(a-b)<1e-5f;}
static std::vector<float> array(const fs::path& p){std::vector<int64_t> shape;std::vector<float> v;readNpyAs(p,"<f4",shape,v);return v;}
static std::string bytes(const fs::path& p){
    std::ifstream in(ioPath(p),std::ios::binary);
    return {std::istreambuf_iterator<char>(in),std::istreambuf_iterator<char>()};
}
static bool motionFixture(const fs::path& p,std::string& err,int channels=1,bool flatFirst=false,unsigned seed=8217){
    core::PlainTiffWriter w;core::PlainTiffWriter::Layout l;l.width=l.height=96;l.frames=160;l.channels=channels;
    if(!w.open(p,l,err))return false;
    std::mt19937 rng(seed);
    std::vector<uint16_t> pattern(96*96),a(pattern.size());
    for(auto& v:pattern)v=uint16_t(1000+rng()%3000);
    for(int t=0;t<160;++t){
        const int dx=(t/2)%5-2,dy=(t/10)%5-2;
        for(int c=0;c<channels;++c){
            for(int y=0;y<96;++y)for(int x=0;x<96;++x){
                const int block=channels>1&&y>=48?(t/2)%7-3:0;
                a[size_t(y)*96+x]=flatFirst&&c==0?1000:
                    pattern[size_t(std::clamp(y+dy,0,95))*96+std::clamp(x+dx+block,0,95)]+uint16_t(t%2*200+c*100);
            }
            if(!w.writePage(w.pageIndex(c,0,t),a.data(),err))return false;
        }
    }
    return w.close(1,err);
}
static bool tiff(const fs::path& p,std::string& err){
    core::PlainTiffWriter w;core::PlainTiffWriter::Layout l;l.width=l.height=32;l.frames=12;
    if(!w.open(p,l,err))return false;
    std::vector<uint16_t> a(1024);
    for(int t=0;t<12;++t){for(int y=0;y<32;++y)for(int x=0;x<32;++x)a[y*32+x]=uint16_t(1000+200*((x+y)&1)+10*t*t+5*x);
        if(!w.writePage(t,a.data(),err))return false;}
    return w.close(1,err);
}
// Two-channel movie, with independently missing lane pages inserted in memory.
static bool laneFixture(const fs::path& f,std::vector<Member>& members,std::string& err,bool constant){
    core::PlainTiffWriter writer;core::PlainTiffWriter::Layout l;
    l.width=l.height=32;l.frames=40;l.channels=2;
    if(!writer.open(f,l,err))return false;
    std::vector<uint16_t> row(1024);
    for(int t=0;t<40;++t)for(int c=0;c<2;++c){
        for(int i=0;i<1024;++i)row[i]=uint16_t(9000+c*100+(constant?0:((i*13+t*17)%101)));
        if(!writer.writePage(writer.pageIndex(c,0,t),row.data(),err))return false;
    }
    if(!writer.close(1,err)||!openSession({f},1,members,err))return false;
    auto& r=*members.front().r;
    if(r.adCh!=2||r.T!=40||r.pagePtr.size()!=80)return err="bad lane fixture",false;
    for(int t:{3,21,39})r.pagePtr[size_t(t)*2+1]=nullptr;
    return true;
}
// ImageJ's contiguous single-IFD layout (signed 16-bit, stored + 32768).
// All observed frames are identical; the filled frame is deliberately high.
static bool singleIfdFilledFixture(const fs::path& f,bool odd,std::vector<Member>& members,std::string& err,bool partial=false){
    constexpr int W=32,H=32,T=40;
    const int bad=partial?0:4;
    std::vector<uint8_t> data;
    auto le=[&](uint32_t v,int n){for(int i=0;i<n;++i)data.push_back(uint8_t(v>>(8*i)));};
    le(0x4949,2);le(42,2);le(0,4);
    std::string desc="ImageJ=1.54f\nimages=40\nframes=40\nloop=false\ncf=0\nc0=-32768.0\nc1=1.0\nvunit=Gray Value\n";
    if((desc.size()+9)%2!=size_t(odd))desc+=' ';
    const uint32_t descBytes=uint32_t(desc.size()+1);
    data.insert(data.end(),desc.begin(),desc.end());data.push_back(0);
    const uint32_t first=uint32_t(data.size());
    for(int t=0;t<T;++t)for(int y=0;y<H;++y)for(int x=0;x<W;++x)
        le(uint32_t(32768+(t==bad?30000:4352+16*y+x)),2);
    if(data.size()%2)data.push_back(0);
    const uint32_t ifd=uint32_t(data.size());
    for(int i=0;i<4;++i)data[4+i]=uint8_t(ifd>>(8*i));
    le(9,2);
    auto tag=[&](uint16_t kind,uint16_t type,uint32_t count,uint32_t value){le(kind,2);le(type,2);le(count,4);le(value,4);};
    tag(256,3,1,W);tag(257,3,1,H);tag(258,3,1,16);tag(259,3,1,1);tag(262,3,1,1);
    tag(270,2,descBytes,8);tag(273,4,1,first);tag(278,3,1,H);tag(279,4,1,W*H*2);le(0,4);
    std::ofstream(f,std::ios::binary).write(reinterpret_cast<const char*>(data.data()),data.size());
    std::ofstream(f.parent_path()/(f.stem().wstring()+L"_session.json"))<<json{{"result",{{"blocks_filled",1}}}}.dump();
    std::ofstream csv(f.parent_path()/(f.stem().wstring()+L"_frames.csv"));csv<<"file,offset_bytes,filled\n";
    for(int t=0;t<T;++t)if(!partial||t==bad)
        csv<<f.filename().u8string()<<","<<(partial&&!odd?ifd:first+size_t(t)*W*H*2)<<","<<(t==bad?1:0)<<"\n";
    csv.close();
    return openSession({f},1,members,err);
}
// Cell-shaped images, independent alternating acquisition lanes, with a
// known moving edge-support stripe when an explicit table is applied.
static bool autoLaneFixture(const fs::path& f,std::vector<Member>& members,std::string& err){
    core::PlainTiffWriter w;core::PlainTiffWriter::Layout l;l.width=l.height=96;l.frames=40;l.channels=2;
    if(!w.open(f,l,err))return false;
    std::vector<uint16_t> a(96*96);
    for(int t=0;t<40;++t)for(int c=0;c<2;++c){
        for(int y=0;y<96;++y)for(int x=0;x<96;++x){
            double v=9000;
            for(int cy:{14,36,58,80})for(int cx:{14,36,58,80}){
                const double sigma=3.+c;v+=2400*std::exp(-((x-cx)*(x-cx)+(y-cy)*(y-cy))/(2*sigma*sigma));
            }
            a[y*96+x]=uint16_t(std::lround(v));
        }
        if(!w.writePage(w.pageIndex(c,0,t),a.data(),err))return false;
    }
    if(!w.close(1,err)||!openSession({f},1,members,err))return false;
    auto& r=*members.front().r;
    if(r.adCh!=2||r.T!=40||r.pagePtr.size()!=80)return err="bad auto lane fixture",false;
    for(int t=0;t<40;++t)r.pagePtr[size_t(t)*2+(t%2==0?1:0)]=nullptr;
    return true;
}
// Table of the three implicit File rules. All rows use the *real* five-channel
// recording (two paths, only four channels per path in planeSpecs).
static void fileSelectionCases(const std::vector<Member>& members,const fs::path& dir){
    const auto& r=*members.front().r;
    const auto specs=planeSpecs(r);
    check("planeSpecs uses UTF-8 middle dot separator",!specs.empty()&&std::all_of(specs.begin(),specs.end(),[](const PlaneSpec& s){
        return s.name.find(" \xC2\xB7 ")!=std::string::npos&&s.name.find(" \xEF\xBE\x82\xEF\xBD\xB7 ")==std::string::npos;
    }));
    const auto id=motionRecordingFingerprint(members);
    const auto base=members.front().e.name;
    fs::create_directories(dir);
    std::string err;
    check("File rules fixture recording fingerprint",!id.empty());
    auto table=[&](const char* name,std::vector<int> paths,float dx,const std::string& scan="",
                   const std::string& record="",bool badShape=false,bool badLane=false,int validLaneFrames=-1){
        MotionTable m;m.T=r.T;m.Z=r.Z;m.scanFingerprint=scan;m.recordingFingerprint=record;
        for(int path:paths){
            PlaneMotion p;p.plane=path;p.width=r.W-(badShape?1:0);p.height=r.H;p.frames.resize(r.T);
            if(badLane&&path==1){p.lane=0;p.channels={1};}
            for(auto& sh:p.frames){sh.ok=true;sh.rigid[0]=dx;}
            if(validLaneFrames>=0&&path==1){
                // Ch0 is the tested lane. Other channels on the SAME path
                // still have valid shifts, so validity must be lane-specific.
                auto other=p;other.lane=1;other.channels={1,2,3};
                m.planes.push_back(std::move(other));
                p.lane=0;p.channels={0};
                if(validLaneFrames!=r.T){
                    for(auto& sh:p.frames)sh=PlaneMotion::Shift{};
                    if(validLaneFrames>0){p.frames[r.T/2].ok=true;p.frames[r.T/2].rigid[0]=dx;}
                }
            }
            m.planes.push_back(std::move(p));
        }
        const auto file=dir/(std::string(name)+".json");
        check("File rule table fixture",m.save(file,err,true),err);
    };
    table("A",{0,1},1.25f,"",id);table("Acopy",{0,1},1.25f,"",id);
    table("B",{0,1},2.5f,"",id);
    table("partial",{0},3.f,"",id);
    table("shape",{0,1},4.f,"",id,true);
    table("lane",{0,1},5.f,"",id,false,true);
    table("scan",{0,1},6.f,"other-scan",id);
    table("record",{0,1},7.f,"","wrong-record");
    table("legacy",{0,1},8.f);
    table("legacyScan",{0,1},9.f,"scan-proof");
    table("unmeasured",{0,1},3.25f,"",id,false,false,0);
    table("one",{0,1},3.25f,"",id,false,false,1);
    table("filled",{0,1},3.25f,"",id,false,false,r.T);

    enum class Bad {None,Mapping,Recording,Scan,Unknown,Malformed};
    struct Ref{int k;const char* file;Bad bad=Bad::None;};
    enum class Expect {Error,Selected,Other,Cache,Root,Explicit};
    struct Case{
        const char* name;
        std::vector<Ref> refs;
        const char* cache;
        const char* root;
        Expect expect;
        const char* table;
        std::vector<int> which={4};
        const char* scan="";
        const char* explicitFile="";
        const char* movieTable=""; // replay actual File in the pipeline; "-" tests rejection
    };
    const std::vector<Case> cases={
        {"a selected current outranks other/cache/root",{{4,"A"},{0,"B"}},"B","B",Expect::Selected,"A"},
        {"b selected wrong mapping",{{4,"A",Bad::Mapping},{0,"A"}},"A","A",Expect::Error,""},
        {"b selected wrong recording",{{4,"A",Bad::Recording}},"A","A",Expect::Error,""},
        {"b selected wrong ops scan fingerprint",{{4,"A",Bad::Scan}},"A","A",Expect::Error,""},
        {"b selected missing referenced table",{{4,"missing"}},"A","A",Expect::Error,""},
        {"b selected wrong shape",{{4,"shape"}},"A","A",Expect::Error,""},
        {"b selected partial coverage",{{4,"partial"}},"A","A",Expect::Error,""},
        {"b selected wrong lane",{{4,"lane"}},"A","A",Expect::Error,""},
        {"b selected wrong table scan fingerprint",{{4,"scan"}},"A","A",Expect::Error,""},
        {"b selected wrong table recording fingerprint",{{4,"record"}},"A","A",Expect::Error,""},
        {"b distinct selected tables",{{0,"A"},{4,"B"}},"A","A",Expect::Error,"",{0,4}},
        {"a identical selected copies",{{0,"A"},{4,"Acopy"}},"B","B",Expect::Selected,"A",{0,4}},
        {"a one selected ref covers new selected path",{{0,"A"}},"B","B",Expect::Selected,"A",{0,4}},
        {"b selected ref lacks newly selected path",{{0,"partial"}},"A","A",Expect::Error,"",{0,4}},
        {"b unreadable selected ops",{{4,"A",Bad::Malformed}},"A","A",Expect::Error,""},
        {"c no selected result unique other",{{0,"A"}},"B","B",Expect::Other,"A"},
        {"c empty selected ref same-path other channel",{{4,""},{5,"A"}},"B","B",Expect::Other,"A"},
        {"c identical other copies",{{0,"A"},{1,"Acopy"}},"B","B",Expect::Other,"A"},
        {"b distinct full other candidates",{{0,"A"},{1,"B"}},"A","A",Expect::Error,""},
        {"c partial other falls back to cache",{{0,"partial"}},"legacy","B",Expect::Cache,"legacy"},
        {"c other result has all-unmeasured lane",{{5,"unmeasured"}},"A","B",Expect::Cache,"A",{4},"","","A"},
        {"b selected result has all-unmeasured lane",{{4,"unmeasured"}},"A","B",Expect::Error,"",{4},"","","-"},
        {"a selected lane with one measured frame",{{4,"one"}},"A","B",Expect::Selected,"one",{4},"","","filled"},
        {"a selected valid lane despite another unmeasured lane",{{5,"unmeasured"}},"A","B",Expect::Selected,"unmeasured",{5}},
        {"c all-unmeasured cache falls back to root",{},"unmeasured","A",Expect::Root,"A"},
        {"b explicit all-unmeasured table rejected",{},"A","B",Expect::Error,"",{4},"","unmeasured"},
        {"c invalid unrelated provenance ignored",{{0,"A",Bad::Mapping}},"legacy","B",Expect::Cache,"legacy"},
        {"c partial other falls back to root",{{0,"partial"}},"","A",Expect::Root,"A"},
        {"c bad cache shape falls back to root",{},"shape","A",Expect::Root,"A"},
        {"c bad cache lane falls back to root",{},"lane","A",Expect::Root,"A"},
        {"c bad cache identity falls back to root",{},"record","A",Expect::Root,"A"},
        {"c empty ref compatible root",{{4,""}},"","A",Expect::Root,"A"},
        {"c old scan root has independent identity",{{4,""}},"","legacyScan",Expect::Root,"legacyScan",{4},"scan-proof"},
        {"c unbound raw root not guessed",{{4,""}},"","legacy",Expect::Error,""},
        {"c wrong root recording fingerprint",{},"","record",Expect::Error,""},
        {"c wrong root scan fingerprint",{},"","scan",Expect::Error,""},
        {"c no compatible table",{{0,"partial"}},"","",Expect::Error,""},
        {"c old GUI cache ref without recording key",{{4,"cache",Bad::Unknown}},"legacy","B",Expect::Selected,"legacy"},
        {"explicit overrides incompatible selected",{{4,"missing"}},"","",Expect::Explicit,"A",{4},"","A"},
    };
    auto fileFor=[&](const std::string& name){return dir/(name+".json");};
    auto copyPair=[&](const char* name,const fs::path& to){
        auto side=to;side.replace_extension(".f32");
        std::error_code ec;fs::remove(to,ec);fs::remove(side,ec);
        if(!*name)return;
        fs::create_directories(to.parent_path());
        auto from=fileFor(name),bin=from;bin.replace_extension(".f32");
        fs::copy_file(from,to);
        fs::copy_file(bin,side);
    };
    auto source=[](Expect e){
        switch(e){
        case Expect::Selected:return MotionFileSource::SelectedResult;
        case Expect::Other:return MotionFileSource::OtherResult;
        case Expect::Cache:return MotionFileSource::RecordingCache;
        case Expect::Root:return MotionFileSource::CompatibilityRoot;
        default:return MotionFileSource::Explicit;
        }
    };
    for(size_t i=0;i<cases.size();++i){
        const auto& c=cases[i];
        const auto out=dir/("case"+std::to_string(i));
        fs::create_directories(out);
        const auto cache=motionCacheFile(r,base,c.scan,true);
        const auto root=out/(base+(std::string(c.scan).empty()?"":"_scan-"+std::string(c.scan))+"_motion.json");
        copyPair(c.cache,cache);copyPair(c.root,root);
        for(const auto& ref:c.refs){
            const auto pd=out/("plane"+std::to_string(ref.k));fs::create_directories(pd);
            const auto f=std::string(ref.file)=="cache"?cache:fileFor(ref.file);
            json j={{"recording",fs::absolute(r.firstFile()).u8string()},{"path",specs[size_t(ref.k)].path},
                {"channel",specs[size_t(ref.k)].channel},{"nframes",r.T},{"Lx",r.W},{"Ly",r.H},{"xbin",1},
                {"motion_file",*ref.file?fs::absolute(f).u8string():std::string()},
                {"preprocessing",{{"scan_fingerprint",c.scan}}}};
            if(ref.bad==Bad::Mapping)j["path"]=1-specs[size_t(ref.k)].path;
            if(ref.bad==Bad::Recording)j["recording"]="another-recording";
            if(ref.bad==Bad::Scan)j["preprocessing"]["scan_fingerprint"]="wrong-scan";
            if(ref.bad==Bad::Unknown)j.erase("recording");
            std::ofstream o(pd/"ops.json");
            if(ref.bad==Bad::Malformed)o<<"{";else o<<j.dump();
        }
        MotionSelection selected;err.clear();
        const bool ok=PreviousResults(out).motion(members,c.which,c.scan,*c.explicitFile?fileFor(c.explicitFile):fs::path(),selected,err);
        const bool correct=c.expect==Expect::Error?!ok&&(*c.explicitFile?err.find("--mc file:")!=std::string::npos:
            err.find("--motion-file")!=std::string::npos):
            ok&&selected.source==source(c.expect)&&selected.table&&bytes(selected.file)==bytes(fileFor(c.table));
        check((std::string("File rule: ")+c.name).c_str(),correct,ok?motionFileSourceName(selected.source):err);
        if(*c.movieTable){
            RunOptions run;run.fs=30;run.threads=2;run.binSize=4;run.cells=false;run.dataBin=true;
            run.planes=c.which;run.motion=RunOptions::kFile;
            std::vector<PlaneOutput> result;
            std::string report;
            const auto pd=out/("plane"+std::to_string(c.which.front()));
            const auto previousOps=bytes(pd/"ops.json");
            err.clear();
            const bool ran=runPipeline(members,run,out,result,report,err,std::atomic<bool>{false});
            if(c.expect==Expect::Error){
                std::printf("  unmeasured selected reference File: exit-success=%d movie-written=%d\n",
                    ran,fs::exists(pd/"data.bin"));
                check("all-unmeasured selected table cannot publish a File result",
                    !ran&&bytes(pd/"ops.json")==previousOps&&!fs::exists(pd/"data.bin"),err);
            }else{
                const auto expected=dir/("movie-expected"+std::to_string(i));
                run.preprocessing.motionFile=fileFor(c.movieTable);
                const bool explicitOk=runPipeline(members,run,expected,result,report,err,std::atomic<bool>{false});
                const auto want=bytes(expected/pd.filename()/"data.bin");
                const bool same=!want.empty()&&bytes(pd/"data.bin")==want;
                std::ifstream in(pd/"ops.json");const auto j=json::parse(in,nullptr,false);
                MotionTable frozen;
                const auto actual=j.is_object()?fs::u8path(j.value("motion_file",std::string())):fs::path();
                const bool loaded=!actual.empty()&&frozen.load(actual,err);
                auto actualBinary=actual,expectedBinary=fileFor(c.table);
                actualBinary.replace_extension(".f32");expectedBinary.replace_extension(".f32");
                const bool sameTable=loaded&&bytes(actual)==bytes(fileFor(c.table))&&!bytes(actualBinary).empty()&&
                    bytes(actualBinary)==bytes(expectedBinary);
                std::printf("  %s: implicit-success=%d movie-equal=%d\n",c.name,ran,same);
                bool interpolated=true;
                if(std::string(c.table)=="one"){
                    const auto p=loaded?frozen.plane(1,0):nullptr;
                    PlaneMotion::Shift shift;bool put=false;
                    interpolated=p&&p->shiftAt(0,0,r.T,r.Z,false,shift,&put)&&put&&shift.rigid[0]==3.25f;
                }
                check("File selected table's registered movie matches explicit reference",
                    correct&&ran&&explicitOk&&same&&sameTable&&interpolated,err);
            }
        }
    }
    {
        // Legacy motion-import ops named the original bilinear table although the
        // actual result was bicubic. The source is unchanged by replay.
        const auto out=dir/"legacy-interpolation";
        const auto file=fileFor("A");
        auto writeRef=[&](int k,const fs::path& f,const char* mode){
            const auto pd=out/("plane"+std::to_string(k));fs::create_directories(pd);
            json j={{"recording",fs::absolute(r.firstFile()).u8string()},{"path",specs[size_t(k)].path},
                {"channel",specs[size_t(k)].channel},{"nframes",r.T},{"Lx",r.W},{"Ly",r.H},{"xbin",1},
                {"motion_file",fs::absolute(f).u8string()}};
            if(mode)j["motion"]["interpolation"]=mode;
            std::ofstream(pd/"ops.json")<<j.dump();
        };
        using Mode=core::motion::Interpolation;
        writeRef(0,file,"bicubic");writeRef(4,file,"bilinear");
        MotionSelection chosen;
        bool ok=PreviousResults(out).motion(members,{0},"",{},chosen,err);
        check("legacy PR8 effective interpolation in ops overrides source",ok&&chosen.table->opt.interpolation==Mode::Bicubic,err);
        check("same source table distinct result interpolations conflict",!PreviousResults(out).motion(members,{0,4},"",{},chosen,err)&&
            err.find("--mc-interpolation")!=std::string::npos,err);
        check("explicit interpolation resolves same-table mixed mode",PreviousResults(out).motion(members,{0,4},"",{},chosen,err,Mode::Bicubic),err);
        RunOptions run;run.fs=30;run.threads=2;run.cells=false;run.dataBin=true;run.planes={0};run.motion=RunOptions::kFile;
        std::vector<PlaneOutput> outputs;std::string report;const std::atomic<bool> cancel{false};
        ok=runPipeline(members,run,out,outputs,report,err,cancel);
        const auto recorded=json::parse(std::ifstream(out/"plane0/ops.json"),nullptr,false);
        run.preprocessing.motionFile=file;run.interpolation=Mode::Bicubic;
        const auto expected=dir/"explicit-cubic";
        ok=ok&&runPipeline(members,run,expected,outputs,report,err,cancel);
        check("legacy ops implicit replay exact cubic registered movie",ok&&recorded["motion"]["interpolation"]=="bicubic"&&
            bytes(out/"plane0/data.bin")==bytes(expected/"plane0/data.bin")&&!bytes(out/"plane0/data.bin").empty(),err);
        MotionTable original;check("legacy source table not edited",original.load(file,err)&&original.opt.interpolation==Mode::Bilinear,err);
        const auto frozen=out/"_run_artifacts"/"legacy-test"/"motion.json";
        fs::create_directories(frozen.parent_path());copyPair("A",frozen);
        writeRef(0,frozen,"bicubic");
        check("frozen table contradicting ops cannot be overridden",!PreviousResults(out).motion(members,{0},"",{},chosen,err,Mode::Bilinear)&&
              err.find("contradicts")!=std::string::npos,err);
        const auto oldCubic=dir/"legacy-cubic.json";original.opt.interpolation=Mode::Bicubic;
        ok=original.save(oldCubic,err,true);writeRef(0,oldCubic,nullptr);
        check("old ops without interpolation means bilinear",ok&&PreviousResults(out).motion(members,{0},"",{},chosen,err)&&
            chosen.table->opt.interpolation==Mode::Bilinear,err);
        writeRef(0,file,"garbage");
        check("invalid ops interpolation rejected",!PreviousResults(out).motion(members,{0},"",{},chosen,err),err);
    }
    const auto scanOut=dir/"scan-selection";
    auto scanOps=[&](int k,int path,const char* id){
        const auto pd=scanOut/("plane"+std::to_string(k));fs::create_directories(pd);
        const auto f=scanOut/(std::string(id)+".json");
        std::ofstream(f)<<"{}";
        std::ofstream(pd/"ops.json")<<json{{"recording",fs::absolute(r.firstFile()).u8string()},
            {"path",path},{"channel",specs[size_t(k)].channel},{"nframes",r.T},{"Lx",r.W},{"Ly",r.H},
            {"scan_calibration_file",fs::absolute(f).u8string()},{"preprocessing",{{"scan_fingerprint",id}}}};
    };
    scanOps(0,0,"cal0");scanOps(4,1,"cal1");
    fs::path scanSelected;
    check("five-ch scan File selects plane4 calibration",PreviousResults(scanOut).scan(members,{4},scanSelected,err)&&
        scanSelected==fs::absolute(scanOut/"cal1.json"),err);
    scanOps(4,0,"cal1");
    check("five-ch scan File rejects contradictory selected plane metadata",
        !PreviousResults(scanOut).scan(members,{4},scanSelected,err)&&err.find("--scan-file")!=std::string::npos,err);
}

static bool exactFloats(const std::vector<float>& a,const std::vector<float>& b){
    return a.size()==b.size()&&(a.empty()||std::memcmp(a.data(),b.data(),a.size()*sizeof(float))==0);
}
static bool sameSeries(const PreviewSeries& a,const PreviewSeries& b){
    return exactFloats(a.before,b.before)&&exactFloats(a.after,b.after)&&a.beforeCount==b.beforeCount&&a.afterCount==b.afterCount;
}
static bool previewBufferParity(PreviewRequest q,std::string& err){
    const std::atomic<bool> no{false};PreviewResult ram,demand;
    q.buffer=PreviewBuffer::RAM;if(!preview(q,ram,no,err))return false;
    q.buffer=PreviewBuffer::OnDemand;if(!preview(q,demand,no,err))return false;
    if(!demand.source||!demand.before.empty()||!demand.after.empty()||ram.count()!=demand.count())return err="buffer state",false;
    PreviewSeries a,b;
    // Non-sequential frames exercise LRU eviction, then whole range averages and trace.
    for(int t=ram.count()-1;t>=0;--t)
        if(!previewMeans(ram,t,1,a,no,err)||!previewMeans(demand,t,1,b,no,err)||!sameSeries(a,b))return err="frame parity: "+std::to_string(t)+" "+err,false;
    if(!previewMeans(ram,0,ram.count(),a,no,err)||!previewMeans(demand,0,demand.count(),b,no,err)||!sameSeries(a,b))return err="mean parity: "+err,false;
    for(auto mode:{PreviewProjection::Std,PreviewProjection::Max}){
        std::atomic<int> projected{0};
        if(!previewProjection(ram,mode,a,no,err)||!previewProjection(demand,mode,b,no,err,&projected)||!sameSeries(a,b)||projected!=demand.count())
            return err="projection parity: "+err,false;
    }
    if(!previewTraces(ram,1,16,3,a,no,err,nullptr,true)||!previewTraces(demand,1,16,3,b,no,err,nullptr,true)||!sameSeries(a,b))return err="circular trace parity: "+err,false;
    std::atomic<int> progressed{0};
    if(!previewTraces(ram,1,16,1,a,no,err)||!previewTraces(demand,1,16,1,b,no,err,&progressed)||!sameSeries(a,b)||progressed!=demand.count())
        return err="trace parity: "+err,false;
    const std::atomic<bool> stopped{true};
    const bool canceled=!previewTraces(demand,1,16,1,b,stopped,err);if(canceled)err.clear();return canceled;
}
static int previewBench(const fs::path& movie,bool onDemand,int frames){
    // Separate process per mode, real map/read/filter/trace callbacks; not
    // a substitute for the exact value regression above.
    using C=std::chrono::steady_clock;
    auto seconds=[](C::time_point t){return std::chrono::duration<double>(C::now()-t).count();};
    const std::atomic<bool> no{false};PreviewRequest q;q.reference=movie;q.count=frames;
    std::vector<Member> members;std::string openErr;
    if(movie.extension()!=".npy"){if(!openSession({movie},1,members,openErr)){std::cerr<<openErr<<std::endl;return 1;}q.recording=members.front().r;}
    q.buffer=onDemand?PreviewBuffer::OnDemand:PreviewBuffer::RAM;
    std::string err;setDenoiseMethod(q.filters,"time-gaussian",err);
    PreviewResult a;auto start=C::now();
    if(!preview(q,a,no,err)){std::cerr<<err<<"\n";return 1;}
    json j={{"width",a.W},{"height",a.H},{"frames",a.count()},{"mode",onDemand?"on-demand":"ram"},{"prepare_s",seconds(start)}};
    PreviewSeries view;start=C::now();
    if(!previewMeans(a,0,1,view,no,err)){std::cerr<<err<<"\n";return 1;}
    j["first_display_s"]=seconds(start);std::vector<double> lat;
    for(int i=1;i<std::min(12,a.count());++i){start=C::now();
        if(!previewMeans(a,i,1,view,no,err)){std::cerr<<err<<"\n";return 1;}lat.push_back(seconds(start));}
    j["following_display_s"]=lat;start=C::now();std::atomic<int> progress{0};
    if(!previewTraces(a,a.W/2,a.H/2,1,view,no,err,&progress)){std::cerr<<err<<"\n";return 1;}
    j["trace_s"]=seconds(start);j["trace_frames"]=int(progress);
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX memory{};memory.cb=sizeof(memory);
    if(K32GetProcessMemoryInfo(GetCurrentProcess(),reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&memory),sizeof(memory))){
        j["peak_working_set_bytes"]=uint64_t(memory.PeakWorkingSetSize);j["peak_private_commit_bytes"]=uint64_t(memory.PeakPagefileUsage);}
#endif
    std::cout<<j.dump(2)<<std::endl;return 0;
}
static void historyPresetTests(const fs::path& dir){
    const auto root=dir/"history-results";fs::create_directories(root/"plane0"/"junk");
    const auto put=[](const fs::path& f,const std::string& value){std::ofstream out(ioPath(f),std::ios::binary);out<<value;};
    const json ops={{"fs",30},{"tau",1},{"rois",2},{"cells",1}};
    put(root/"plane0"/"ops.json",ops.dump());
    for(const auto* f:{"F.npy","Fneu.npy","spks.npy","stat.npy","stat.json","ops.npy","meanImg.npy","F_weight_mass.npy"})put(root/"plane0"/f,std::string("original ")+f);
    put(root/"plane0"/"junk"/"stat.json","curated junk");
    for(const auto* f:{"data.bin","data_chan2.bin","binned.npy","mov.npy","movie.npy"})put(root/"plane0"/f,std::string("movie ")+f);
    writeNpy(root/"plane0"/"iscell.npy","<f8",{2,2},std::vector<double>{1,.9,0,.2});
    const auto entry=json{{"mode","run"},{"settings",signalSettings(::s2p::RunOptions{},5000,1)},
        {"planes",json::array({{{"plane",0},{"detector","suite2p"},{"ops",ops}}})}};
    std::string err,report;fs::path saved;
    bool ok=snapshotDetection(root,entry,saved,err);
    check("History copies known results without carry-over curation",ok&&bytes(saved/"plane0"/"F.npy")==bytes(root/"plane0"/"F.npy")&&
        !fs::exists(saved/"plane0"/"junk"/"stat.json")&&fs::exists(saved/"plane0"/"F_weight_mass.npy"),err);
    bool noMovie=true;for(const auto* f:{"data.bin","data_chan2.bin","binned.npy","mov.npy","movie.npy"})noMovie=noMovie&&!fs::exists(saved/"plane0"/f);
    check("History excludes registered, binned and other movie files",ok&&noMovie);
    auto entries=detectionHistory(root,err);
    check("History lists byte totals and actual label counts",entries.size()==1&&entries[0].bytes>0&&entries[0].entry["planes"][0]["rois"]==2&&entries[0].entry["planes"][0]["cells"]==1,err);
    put(root/"plane0"/"F.npy","new fluorescence");put(root/"plane0"/"new.json","stale result");
    auto curatedOps=ops;curatedOps["cells"]=0;put(root/"plane0"/"ops.json",curatedOps.dump());
    writeNpy(root/"plane0"/"iscell.npy","<f8",{2,2},std::vector<double>{0,.9,1,.2});
    const auto curated=bytes(root/"plane0"/"iscell.npy"),movie=bytes(root/"plane0"/"data.bin");
#ifdef _WIN32
    {
        // Backup can read it, but commit cannot rename it. Other files moved
        // earlier in the transaction must return byte-for-byte on rollback.
        HANDLE lock=CreateFileW((root/"plane0"/"stat.npy").c_str(),GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE,nullptr,OPEN_EXISTING,0,nullptr);
        const bool locked=lock!=INVALID_HANDLE_VALUE;
        const bool restored=locked&&restoreDetectionHistory(root,saved,report,err);
        if(locked)CloseHandle(lock);
        check("Restore rolls back earlier replacements when a current result is locked",locked&&!restored&&
            bytes(root/"plane0"/"F.npy")=="new fluorescence"&&bytes(root/"plane0"/"iscell.npy")==curated&&bytes(root/"plane0"/"data.bin")==movie,err);
    }
#endif
    ok=restoreDetectionHistory(root,saved,report,err);entries=detectionHistory(root,err);
    bool before=false;for(const auto& e:entries)if(e.entry.value("mode",std::string())=="before-restore")
        before=e.entry.contains("settings")&&bytes(e.dir/"plane0"/"iscell.npy")==curated&&bytes(e.dir/"plane0"/"F.npy")=="new fluorescence";
    check("Restore saves curated current result first and preserves unrelated files",ok&&before&&fs::exists(root/"plane0"/"new.json")&&
        bytes(root/"plane0"/"iscell.npy")==bytes(saved/"plane0"/"iscell.npy")&&bytes(root/"plane0"/"F.npy")==bytes(saved/"plane0"/"F.npy"),err);
    check("Restore retains current data.bin and other movies",ok&&bytes(root/"plane0"/"data.bin")==movie&&fs::exists(root/"plane0"/"mov.npy"));
    // A truncated copy must fail before backing up or replacing current results.
    put(saved/"plane0"/"F.npy","truncated");const auto intact=bytes(root/"plane0"/"F.npy");
    check("Restore rejects incomplete snapshot before modifying current output",!restoreDetectionHistory(root,saved,report,err)&&bytes(root/"plane0"/"F.npy")==intact);
    fs::path failed;auto invalid=entry;invalid["planes"][0]["plane"]=7;
    check("Copy failure returns no saved entry",!snapshotDetection(root,invalid,failed,err)&&failed.empty());
    entries=detectionHistory(root,err);bool incomplete=false;
    for(const auto& e:entries)if(!e.results)incomplete=!restoreDetectionHistory(root,e.dir,report,err);
    check("Failed snapshot leaves no incomplete entry",!incomplete);
    const auto countBefore=detectionHistory(root,err).size();
    HistoryTestHooks noSpace;noSpace.available=0;fs::path rejected;
    check("Low space skips history without creating an entry",!snapshotDetection(root,entry,rejected,err,&noSpace)&&detectionHistory(root,err).size()==countBefore);
    HistoryTestHooks copyFailure;copyFailure.beforeCopy=[](size_t i){if(i==1)throw std::runtime_error("injected copy failure");};
    check("Failed copy removes the whole partial entry",!snapshotDetection(root,entry,rejected,err,&copyFailure)&&detectionHistory(root,err).size()==countBefore);
    fs::path scoped;check("Snapshot before partial-plane restore",snapshotDetection(root,entry,scoped,err),err);
    fs::create_directories(root/"plane1");put(root/"plane1"/"F.npy","other plane");put(root/"plane1"/"ops.json",ops.dump());
    const auto beforeLowSpace=bytes(root/"plane0"/"F.npy");
    check("Restore checks combined backup and staging space first",!restoreDetectionHistory(root,scoped,report,err,&noSpace)&&bytes(root/"plane0"/"F.npy")==beforeLowSpace);
    ok=restoreDetectionHistory(root,scoped,report,err);entries=detectionHistory(root,err);
    check("Partial-plane restore and backup leave other plane intact",ok&&bytes(root/"plane1"/"F.npy")=="other plane"&&
        entries.front().entry["planes"].size()==1&&!fs::exists(entries.front().dir/"plane1"),err);
    check("Movie mismatch warning covers retained geometry",restoreMovieWarning(root,entry).find("Warning")!=std::string::npos);
    put(root/"plane0"/"unknown.raw","user movie");put(root/"plane0"/"denoised.npy","user movie");put(root/"plane0"/"junk.json","carry-over");
    fs::create_directories(root/"plane0"/"detected");put(root/"plane0"/"detected"/"F.npy","old run");
    ok=snapshotDetection(root,entry,rejected,err);
    check("Allowlist excludes unknown movies and carry-over curation",ok&&!fs::exists(rejected/"plane0"/"denoised.npy")&&!fs::exists(rejected/"plane0"/"unknown.raw")&&
        !fs::exists(rejected/"plane0"/"junk.json")&&!fs::exists(rejected/"plane0"/"detected"),err);
    auto exactRun=entry;exactRun["planes"][0]["written_files"]={"ops.json","F.npy","iscell.npy"};
    ok=snapshotDetection(root,exactRun,rejected,err);
    check("Per-run written manifest excludes carried known filenames",ok&&!fs::exists(rejected/"plane0"/"F_weight_mass.npy")&&fs::exists(rejected/"plane0"/"F.npy"),err);
    // history failure must not throw or change successful result files.
    const auto blocked=dir/"blocked-history";fs::create_directories(blocked);put(blocked/"detection_history","occupied");
    report.clear();saveDetectionHistory(blocked,entry,report);
    check("History failure is a warning alongside intact results",report.find("Warning: could not save detection history")!=std::string::npos&&bytes(root/"plane0"/"F.npy")==intact);
    {
        ::s2p::Source src;src.W=src.H=32;src.T=12;src.fs=30;src.planes.push_back({"test"});
        src.frame=[](int t,const std::vector<int>&,const std::vector<float*>& bufs){for(auto b:bufs)for(int i=0;i<1024;++i)b[i]=float(1000+i%17+t);return true;};
        ::s2p::RunOptions o;o.fs=30;o.binSize=4;o.threads=1;
        const std::atomic<bool> cancel{false};std::vector<::s2p::PlaneResult> results;report.clear();err.clear();
        check("Successful GUI run stays successful when history cannot be written",::s2p::run(src,o,blocked,results,report,err,cancel)&&
            report.find("Warning: could not save detection history")!=std::string::npos&&fs::exists(blocked/"plane0"/"stat.npy"),err);
    }
    check("History deletion is confined to a direct entry",!deleteDetectionHistory(root,root/"plane0",err)&&fs::exists(root/"plane0"/"F.npy"));
    check("Delete removes exactly the selected history entry",deleteDetectionHistory(root,saved,err)&&!fs::exists(saved)&&fs::exists(root/"plane0"/"F.npy"),err);
    ::s2p::RunOptions o;o.tau=1.7;o.fs=47;o.nbinned=1777;o.binSize=5;o.denoise=true;o.denoiseBlock=32;o.minDiameterUm=4.2;
    o.detect.method=DetectMethod::Hybrid;o.detect.diameter[0]=11;o.detect.diameter[1]=9;o.detect.thresholdScaling=.65;
    o.detect.lccdRadius=4;o.detect.lccdThreshold=3.1;o.extract.neuropilCoefficient=.8;o.extract.winBaseline=73;o.extract.allowOverlap=true;
    o.margin[0]=5;o.detectArea.polygons={{{.1,.1},{.5,.125},{.3,.6}}};o.classifier="builtin:suite2p";o.preprocessing.filters.llr=denoise::Method::Optimal;o.preprocessing.filters.gat=true;
    auto settings=signalSettings(o,o.nbinned,2);settings["registration"]={{"mode",1},{"nonrigid",false},{"block",64},{"blockUm",true},{"interpolation",1}};
    settings["fs"]=o.fs;settings["output"]="recording/output";settings["planes"]={1};
    const auto presetDir=dir/"presets";json loaded;
    ok=saveSignalPreset(presetDir,u8"my calcium 設定",settings,false,err)&&readSignalPreset(presetDir/fs::u8path(u8"my calcium 設定.json"),loaded,err);
    auto expected=settings;expected.erase("fs");expected.erase("output");expected.erase("planes");
    ::s2p::RunOptions restored;restored.fs=99;int xb=1;if(ok)readSignalSettings(loaded,restored,xb);
    check("Preset round trip keeps all settings including registration and denoise, excluding recording fields",ok&&loaded==expected&&
        signalSettings(restored,restored.nbinned,xb)==signalSettings(o,o.nbinned,2)&&restored.fs==99,err);
    DetectOptions dark;
    dark.method=DetectMethod::NeoSoma;
    dark.somaPolarity=neo2p::SomaPolarity::Both;
    auto detection=detectionSettings(dark);
    DetectOptions reopened;
    readDetectionSettings(detection,reopened);
    check("NeoSoma preset retains dark soma detection",reopened.somaPolarity==neo2p::SomaPolarity::Both);
    detection.erase("somaPolarity");
    detection["somaDarkCores"]=true;
    readDetectionSettings(detection,reopened);
    check("Legacy dark cores maps to both",reopened.somaPolarity==neo2p::SomaPolarity::Both);
    detection.erase("somaDarkCores");
    readDetectionSettings(detection,reopened);
    check("Earlier NeoSoma presets take the default polarity (both)",reopened.somaPolarity==neo2p::SomaPolarity::Both);
    settings["classifier"]=(root/"neo2p_classifier.json").u8string();settings["filters"]["deepcad"]["model"]=(root/"model.pt").u8string();
    auto physical=portableSignalSettings(settings,true,1.4,.7,{root});
    auto converted=presetGeometry(physical,true,.7,.35);
    auto sameScale=presetGeometry(physical,true,1.4,.7);
    check("Preset micrometre roundtrip and different pixel size conversion",sameScale["detection"]["diameter"]==settings["detection"]["diameter"]&&
        converted["detection"]["diameter"][0]==22&&converted["detection"]["diameter"][1]==18&&converted["margin"][0]==10);
    check("Preset excludes recording-dependent classifier and model",!physical.contains("classifier")&&physical["filters"]["deepcad"]["model"]=="");
    {
        // The detection area: kept by the settings (a history's), not a preset's; settings without one leave the area set
        ::s2p::RunOptions kept=o;int x2=1;auto before=settings;before.erase("detectArea");readSignalSettings(before,kept,x2);
        check("Detection area: in the settings, left out of a portable preset, kept when the settings have none",
            settings.at("detectArea").size()==1&&restored.detectArea.polygons==o.detectArea.polygons&&!physical.contains("detectArea")&&
            kept.detectArea.polygons==o.detectArea.polygons);
    }
    check("Unknown scale preset explicitly retains pixels",portableSignalSettings(settings,false,1,1,{root})["geometry"]["units"]=="px");
    check("Preset creation cannot overwrite without explicit overwrite",!saveSignalPreset(presetDir,u8"my calcium 設定",settings,false,err));
    check("Reserved presets and traversal names are rejected",!saveSignalPreset(presetDir,"RCaMP3",settings,true,err)&&!saveSignalPreset(presetDir,"../escape",settings,false,err));
    settings["tau"]=2.3;
    check("Preset overwrite and delete",saveSignalPreset(presetDir,u8"my calcium 設定",settings,true,err)&&
        readSignalPreset(presetDir/fs::u8path(u8"my calcium 設定.json"),loaded,err)&&loaded["tau"]==2.3&&deleteSignalPreset(presetDir,u8"my calcium 設定",err),err);
}
static void quickConfigTests(const fs::path& dir){
    ::s2p::RunOptions o;
    check("New runs and recording presets start with neoSoma",
          o.detect.method==DetectMethod::NeoSoma&&RunOptions{}.detect.method==DetectMethod::NeoSoma&&
          rcamp3Settings().detect.method==DetectMethod::NeoSoma&&jgcamp7fSettings().detect.method==DetectMethod::NeoSoma);
    o.detect.method=DetectMethod::Suite2p;o.classifier=kBuiltinClassifier;
    auto base=signalSettings(o,o.nbinned,1);base["fs"]=30;
    const auto original=base;
    const double expectedTau[]={.7,1.,1.25,.7,.26,.46,1.18,1.5,1.};
    bool probes=true;for(size_t i=0;i<quick::probes().size();++i)probes=probes&&quick::probes()[i].tau==expectedTau[i]&&
        quick::probes()[i].estimate==(i>=3)&&std::string(quick::probes()[i].reason).size()>20;
    check("Quick config probe table distinguishes recommendations and starting points",probes&&quick::probes()[3].tau==jgcamp7fSettings().tau&&quick::probes()[7].tau==rcamp3Settings().tau);
    bool targets=true;for(int i=0;i<4;++i){
        auto j=quick::settings(base,12,true,.5,1.,.7,30,quick::Target(i),DetectMethod::Suite2p);
        targets=targets&&j["detection"]["connected"]==DetectOptions{}.connected&&j["detection"]["somaCrop"]==(i==0||i==3)&&
            j["detection"]["highpassTime"]==(i==3?5:100)&&j["classifier"]==(i==0?"builtin:suite2p":"")&&
            j["detection"]["diameter"]==json::array({12.,24.})&&j["minDiameterUm"]==(i==0||i==3?6.:0.);
    }
    check("Quick config target table and physical size match the existing estimator",targets&&base==original);
    const auto soma=quick::settings(base,12,true,.5,1.,.7,30,quick::Target::Normal,DetectMethod::NeoSoma);
    {
        check("Quick config enables neoSoma contours on switching detectors", soma.at("detection").at("somaWand") == true);
        auto saved = soma;
        saved["detection"]["somaWand"] = false;
        auto selected = quick::settings(saved,12,true,.5,1.,.7,30,quick::Target::Normal,DetectMethod::NeoSomaCnn);
        selected = quick::settings(selected,12,true,.5,1.,.7,30,quick::Target::Normal,DetectMethod::NeoSoma);
        DetectOptions restored;
        readDetectionSettings(selected.at("detection"), restored);
        check("The two Magic wand options are independent", !restored.somaWand && restored.cnnWand &&
              detectionSettings(restored).at("somaWand") == false);
        saved["detection"].erase("somaWand");
        readDetectionSettings(saved.at("detection"), restored);
        check("Earlier presets get the new default", restored.somaWand);
    }
    {
        const auto cnn = DetectMethod::NeoSomaCnn;
        auto selected = quick::settings(soma,12,true,.5,1.,.7,30,quick::Target::Normal,cnn);
        check("Quick config enables contours and leaves classification off on switching to CNN",
              selected["detection"]["method"] == int(cnn) && selected["detection"]["cnnDevice"] == "auto" &&
              selected["detection"]["cnnWand"] == true && selected["classifier"] == "" &&
              compatibleClassifier(cnn, kSomaClassifier, "custom.json").empty());
        const auto back = quick::settings(selected,12,true,.5,1.,.7,30,quick::Target::Normal,DetectMethod::Suite2p,"custom.json");
        check("Leaving CNN restores a previous classifier", back["classifier"] == "custom.json" &&
              switchedClassifier(cnn, DetectMethod::NeoSoma, "", "custom.json") == kSomaClassifier);
        selected["classifier"] = kBuiltinClassifier;
        selected["detection"]["cnnDevice"] = "cpu";
        auto resized = quick::settings(selected,14,true,.5,1.,.7,30,quick::Target::Normal,cnn);
        ::s2p::RunOptions applied;
        int xbin=1;
        readSignalSettings(resized,applied,xbin);
        check("Keeping CNN preserves the device and explicit classifier", applied.detect.method == cnn &&
              applied.detect.cnnDevice == CnnDevice::Cpu && applied.classifier == kBuiltinClassifier);
        selected["classifier"] = kCnnClassifier;
        selected["detection"]["cnnWand"] = false;
        resized = quick::settings(selected,14,true,.5,1.,.7,30,quick::Target::Normal,cnn);
        readSignalSettings(resized,applied,xbin);
        check("Quick config preserves explicit CNN review settings only on a compatible target",
              !applied.detect.cnnWand && applied.classifier == kCnnClassifier &&
              quick::settings(selected,14,true,.5,1.,.7,30,quick::Target::Axon,cnn)["classifier"] == "" &&
              quick::settings(selected,14,true,.5,1.,.7,30,quick::Target::Normal,DetectMethod::Suite2p,"custom.json")
                  ["classifier"] == "custom.json");
    }
    {
        using quick::MatchNote;
        using quick::Target;
        const auto light = DetectMethod::NeoSomaCnn, max = DetectMethod::NeoSomaResidualCnn;
        const auto px = [&](double d, bool on = false, Target target = Target::Normal, DetectMethod method = DetectMethod::NeoSomaCnn) {
            return quick::matchHint(d, false, 0, 0, target, method, on);
        };
        const auto is = [](const quick::MatchHint& h, MatchNote note, double factor = 1) {
            return h.note == note && (note == MatchNote::None || std::fabs(h.factor - factor) < 1e-12);
        };
        bool methods = true;
        for (const auto method : {light, max})
            methods = methods && is(px(8, false, Target::Normal, method), MatchNote::Try, 1.5) &&
                      is(px(8, true, Target::Normal, method), MatchNote::Resampled, 1.5);
        // 8.4 and 3.6 px are detected as 8 and 4 px, 8.5 and 3.4 px as 9 and 3 px.
        check("Quick config suggests matching the diameter for 4 to 8 px somata", methods && is(px(8.4), MatchNote::Try, 1.5) &&
              is(px(3.6), MatchNote::Try, 3) && is(px(5), MatchNote::Try, 2.4) && is(px(8.5), MatchNote::None) && is(px(3.4), MatchNote::None) &&
              is(px(12), MatchNote::None) && is(px(24), MatchNote::None));
        check("Quick config says what a matched diameter does", is(px(12, true), MatchNote::Unchanged) && is(px(11.6, true), MatchNote::Unchanged) &&
              is(px(16, true), MatchNote::Resampled, .75) && is(px(3, true), MatchNote::Limited, 3) && px(3, true).requested == 4 &&
              is(px(30, true), MatchNote::Limited, .5));
        // Micrometres: 10 um at 1.25 um/px is 8 px. 1.25 (x) and 2 um/px (y) give 5 x 8 px, too far from square to suggest.
        check("Quick config note uses the pixels given to the detector",
              is(quick::matchHint(10, true, 1.25, 1.25, Target::Normal, max, false), MatchNote::Try, 1.5) &&
              is(quick::matchHint(10, true, .8, .8, Target::Normal, max, false), MatchNote::None) &&
              is(quick::matchHint(10, true, 1.25, 1.6, Target::Normal, light, false), MatchNote::Try, 12 / std::sqrt(48.)) &&
              is(quick::matchHint(10, true, 1.25, 2, Target::Normal, light, false), MatchNote::None) &&
              is(quick::matchHint(10, true, 1.25, 2, Target::Normal, light, true), MatchNote::Resampled, 12 / std::sqrt(40.)));
        bool none = true;
        for (const bool on : {false, true}) {
            for (const auto target : {Target::Dendrite, Target::Axon, Target::OneP}) none = none && is(px(8, on, target), MatchNote::None);
            for (const auto method : {DetectMethod::Suite2p, DetectMethod::Lccd, DetectMethod::Hybrid, DetectMethod::NeoSoma})
                none = none && is(px(8, on, Target::Normal, method), MatchNote::None);
            for (const double bad : {0., -8., std::nan(""), HUGE_VAL}) none = none && is(px(bad, on), MatchNote::None);
            none = none && is(quick::matchHint(8, true, 0, 1, Target::Normal, light, on), MatchNote::None) &&
                   is(quick::matchHint(8, true, 1, std::nan(""), Target::Normal, light, on), MatchNote::None);
        }
        check("Quick config has no such note for other targets, detectors or invalid sizes", none);
        // The option itself stays off, also at a diameter for which the note appears.
        const auto lightAt8 = quick::settings(base,8,false,0,0,.7,30,Target::Normal,light);
        const auto maxAt8 = quick::settings(base,8,false,0,0,.7,30,Target::Normal,max);
        check("The suggestion leaves matching off", lightAt8["detection"]["cnnMatchDiameter"] == false &&
              !maxAt8["detection"].contains("cnnMatchDiameter") && lightAt8["detection"]["diameter"] == json::array({8., 8.}));
    }
    const auto somaDendrite=quick::settings(base,12,true,.5,1.,.7,30,quick::Target::Dendrite,DetectMethod::NeoSoma);
    check("Quick config detector: neoSoma with its classifier, none for non-soma targets",
          soma["detection"]["method"]==int(DetectMethod::NeoSoma)&&soma["classifier"]==kSomaClassifier&&
          somaDendrite["classifier"]==""&&quick::settings(base,12,true,.5,1.,.7,30,quick::Target::Normal)==soma);
    for(const char* choice:{kBuiltinClassifier,"","custom.json",kSomaClassifier}){
        auto current=soma;current["classifier"]=choice;
        const auto resized=quick::settings(current,14,true,.5,1.,.7,30,quick::Target::Normal,DetectMethod::NeoSoma);
        const auto changes=quick::differences(current,resized);
        ::s2p::RunOptions applied;int xbin=1;
        readSignalSettings(resized,applied,xbin);
        check("Quick config resizing only keeps the selected classifier in the preview and applied settings",
              applied.classifier==choice&&applied.detect.method==DetectMethod::NeoSoma&&
              resized["detection"]["diameter"]==json::array({14.,28.})&&
              std::none_of(changes.begin(),changes.end(),[](const auto& c){return c.field=="/classifier";}),choice);
    }
    const auto restored=quick::settings(soma,12,true,.5,1.,.7,30,quick::Target::Normal,DetectMethod::Suite2p,"custom.json");
    const auto off=quick::settings(soma,12,true,.5,1.,.7,30,quick::Target::Normal,DetectMethod::Lccd,"");
    const auto axon=quick::settings(soma,12,true,.5,1.,.7,30,quick::Target::Axon,DetectMethod::NeoSoma);
    check("Quick config restores the previous classifier in the proposal and still disables it for boutons",
          restored["classifier"]=="custom.json"&&off["classifier"]==""&&axon["classifier"]=="");
    check("Suite2p defaults restore a compatible classifier and keep explicit choices",
          compatibleClassifier(DetectMethod::Suite2p,kSomaClassifier,kBuiltinClassifier)==kBuiltinClassifier&&
          compatibleClassifier(DetectMethod::Suite2p,kSomaClassifier,"").empty()&&
          compatibleClassifier(DetectMethod::Suite2p,"custom.json",kBuiltinClassifier)=="custom.json");
    auto px=quick::settings(base,12,false,1,1,1,30,quick::Target::Normal);
    check("Quick config unknown scale uses pixels without inventing a physical minimum",px["minDiameterUm"]==0&&px["detection"]["diameter"]==json::array({12.,12.}));
    const auto normalDiff=quick::differences(base,px);
    check("Normal keeps neo2p connected default without a spurious diff",!DetectOptions{}.connected&&px["detection"]["connected"]==base["detection"]["connected"]&&
        std::none_of(normalDiff.begin(),normalDiff.end(),[](const auto& c){return c.field=="/detection/connected";}));
    const auto oneP=quick::settings(base,12,false,1,1,1,30,quick::Target::OneP);
    const auto onePDiff=quick::differences(base,oneP);
    check("1p keeps neo2p connected default without a spurious diff",oneP["detection"]["connected"]==DetectOptions{}.connected&&
        std::none_of(onePDiff.begin(),onePDiff.end(),[](const auto& c){return c.field=="/detection/connected";}));
    const auto& p=quick::probes();bool ratios=true;const double halfDecay[]={67.4,118.3,306.7};
    for(int i=0;i<3;++i)ratios=ratios&&std::abs(p[i+4].tau-.7*halfDecay[i]/181.9)<.005&&p[i+4].estimate&&
        std::string(p[i+4].reason).find("https://www.janelia.org/")!=std::string::npos;
    check("jGCaMP8 estimates follow published half-decay ratios with 8f < 8m < 7f",ratios&&p[4].tau<p[5].tau&&p[5].tau<p[3].tau);
    auto changed=base;changed["tau"]=.7;changed["detection"]["connected"]=!base["detection"]["connected"].get<bool>();
    const auto diff=quick::differences(base,changed);
    check("Quick config diff lists exactly the changed nested fields",diff.size()==2&&diff[0].field=="/detection/connected"&&diff[1].field=="/tau"&&diff[1].before=="1.0"&&diff[1].after=="0.7");
    bool rejected=false;try{quick::settings(base,12,true,1,1,1,0,quick::Target::Normal);}catch(...){rejected=true;}
    check("Quick config requires a known or entered frame rate",rejected);
    check("Quick config bin preview uses the pipeline bin rule",suite2pBinSize(240,5000,.7,30,0)==21&&binCount(240,5000,21)==11&&suite2pBinSize(240,5000,.7,30,4)==4);
    const auto proposal=quick::settings(base,12,true,.5,1.,.7,30,quick::Target::Normal);
    auto portable=portableSignalSettings(proposal,true,.5,1.,{dir});std::string err;json loaded;
    const auto dest=dir/"quick-presets";
    bool saved=saveSignalPreset(dest,"Quick config",portable,false,err)&&readSignalPreset(dest/"Quick config.json",loaded,err);
    const auto applied=saved?presetGeometry(loaded,true,.25,.5):json();
    check("Quick config preset saves micrometres and reapplies to another recording",saved&&loaded["geometry"]["units"]=="um"&&!loaded.contains("fs")&&
        applied["detection"]["diameter"]==json::array({24,48}),err);
    const quick::Actions ready("", false);
    int uses = 0, saves = 0;
    std::string name;
    auto use = [&] { ++uses; };
    auto save = [&] { ++saves; saved = saveSignalPreset(dest, name, portable, false, err); };
    ready.submit(true, false, use, save);
    check("Quick config applies without a preset name", uses == 1 && saves == 0);
    ready.submit(false, true, use, save);
    check("Quick config rejects empty names only on save", !saved && uses == 1 && saves == 1);
    name = "Quick config";
    ready.submit(false, true, use, save);
    ready.submit(true, false, use, save);
    check("Quick config can apply after a failed save", !saved && uses == 2 && saves == 2);
    name = "Save only";
    ready.submit(false, true, use, save);
    check("Quick config saves without applying", saved && uses == 2 && saves == 3 && fs::exists(dest / "Save only.json"));
    name = "Apply only";
    ready.submit(true, false, use, save);
    check("Quick config ignores a filled name on apply", uses == 3 && saves == 3 && !fs::exists(dest / "Apply only.json"));
    for (const auto guard : {quick::Actions("Missing frame rate", false), quick::Actions("", true)}) {
        guard.submit(true, false, use, save);
        guard.submit(false, true, use, save);
        check("Quick config blocks both actions for invalid input or a running job", !guard.enabled && uses == 3 && saves == 3);
    }
}
static void historyReviewRegressionTests(const fs::path& dir){
    const auto root=dir/"review-history",plane=root/"plane0";fs::create_directories(plane);
    const auto put=[](const fs::path& f,const std::string& value){std::ofstream out(ioPath(f),std::ios::binary);out<<value;};
    json ops={{"Ly",2},{"Lx",2},{"nframes",3},{"bin",1},{"nbinned",3},{"validity_mask","Valid.npy"},
        {"motion",{{"interpolation","bilinear"},{"nonrigid",true},{"block",128}}},
        {"preprocessing",{{"scan_fingerprint","same geometry"}}}};
    ops["preprocessing"]=preprocess::settings(preprocess::Options{},"same geometry");
    ops["preprocessing"]["filters"]["deepcad"]=deepCadSettings(DeepCadSettings{});
    put(plane/"ops.json",ops.dump());put(plane/"F.npy","original fluorescence");put(plane/"data.bin",std::string(24,'x'));
    writeNpy(plane/"Valid.npy","|u1",{3},std::vector<uint8_t>{1,0,1});
    writeNpy(plane/"binned.npy","<f4",{3,2,2},std::vector<float>(12,1));
    json entry={{"mode","run"},{"planes",json::array({{{"plane",0},{"ops",ops},{"written_files",runResultFiles(plane)}}})}};
    fs::path saved;std::string err,report;
    bool ok=snapshotDetection(root,entry,saved,err);
    const auto originalMask=bytes(plane/"Valid.npy");
    check("Valid.npy is included in run manifest and snapshot",ok&&bytes(saved/"plane0"/"Valid.npy")==originalMask,err);
    check("Matching retained movies do not warn",restoreMovieWarning(root,entry).empty());
    auto diagnostic=ops;diagnostic["run_id"]="later run";diagnostic["motion_file"]="_run_artifacts/new/motion.json";
    diagnostic["motion"]["file"]="new/motion.json";diagnostic["motion"]["reference_s"]=3.7;
    diagnostic["preprocessing"]["denoise_diagnostics"]={{"seconds",12.3}};
    diagnostic["preprocessing"]["scan_preview"]={"different UI diagnostics"};
    diagnostic["preprocessing"]["scan_evidence"]={"different evidence"};
    diagnostic["preprocessing"]["noise"]={{"estimate",17.}};
    diagnostic["preprocessing"]["filters"]["seconds"]=3.1;
    diagnostic["preprocessing"]["filters"]["deepcad"]["seconds"]=12.3;
    diagnostic["preprocessing"]["filter_storage"]="stream";put(plane/"ops.json",diagnostic.dump());
    check("Per-run paths and preprocessing diagnostics do not trigger movie warning",restoreMovieWarning(root,entry).empty());
    const json changes={{"/preprocessing/filters/xy","gaussian"},{"/preprocessing/filters/x",2.},
        {"/preprocessing/filters/y",3.},{"/preprocessing/filters/time","median"},{"/preprocessing/filters/t",2.},
        {"/preprocessing/filters/scope","both"},{"/preprocessing/filters/llr","optimal"},
        {"/preprocessing/filters/llr_patch",32},{"/preprocessing/filters/gat",true},
        {"/preprocessing/filters/saved_movie","filtered"},{"/preprocessing/filters/deepcad/enabled",true},
        {"/preprocessing/filters/deepcad/model","different-model.pt"},
        {"/preprocessing/scan","file"},{"/preprocessing/scan_file","different-scan.json"},
        {"/preprocessing/align_file","different-alignment.json"},{"/preprocessing/scan_frames_per_member",200}};
    // Detection-only filters leave data.bin registered, but binned.npy is made
    // from the detection movie.
    {auto changed=diagnostic;changed["preprocessing"]["filters"]["xy"]="gaussian";changed["preprocessing"]["filters"]["x"]=2.;
        put(plane/"ops.json",changed.dump());
        check("Detection-only filter change warns while binned.npy is retained",!restoreMovieWarning(root,entry).empty());
        fs::rename(plane/"binned.npy",root/"binned.parked");
        check("Detection-only filter change does not warn for data.bin alone",restoreMovieWarning(root,entry).empty());
        fs::rename(root/"binned.parked",plane/"binned.npy");}
    // Older ops have no saved_movie: the scope decides whether data.bin was filtered.
    {fs::rename(plane/"binned.npy",root/"binned.parked");
        auto legacy=entry;auto& lf=legacy["planes"][0]["ops"]["preprocessing"]["filters"];lf.erase("saved_movie");lf["scope"]="signal";
        auto cur=diagnostic;auto& cf=cur["preprocessing"]["filters"];cf.erase("saved_movie");cf["scope"]="signal";
        put(plane/"ops.json",cur.dump());
        check("Legacy signal-scope ops with same filters do not warn",restoreMovieWarning(root,legacy).empty());
        cf["xy"]="gaussian";put(plane/"ops.json",cur.dump());
        check("Legacy signal-scope ops compare filters",!restoreMovieWarning(root,legacy).empty());
        cf["xy"]="none";put(plane/"ops.json",diagnostic.dump());
        check("Legacy signal scope without a filter is a registered movie",restoreMovieWarning(root,legacy).empty());
        auto legacyFiltered=legacy;legacyFiltered["planes"][0]["ops"]["preprocessing"]["filters"]["xy"]="gaussian";
        check("Legacy signal scope with a filter is a filtered movie",!restoreMovieWarning(root,legacyFiltered).empty());
        auto legacyDetect=entry;auto& df=legacyDetect["planes"][0]["ops"]["preprocessing"]["filters"];df.erase("saved_movie");df["scope"]="detect";df["xy"]="gaussian";
        put(plane/"ops.json",diagnostic.dump());
        check("Legacy detect-scope history matches a new registered movie",restoreMovieWarning(root,legacyDetect).empty());
        fs::rename(root/"binned.parked",plane/"binned.npy");}
    // With a filtered saved movie, every filter setting is compared.
    auto filteredEntry=entry;filteredEntry["planes"][0]["ops"]["preprocessing"]["filters"]["saved_movie"]="filtered";
    auto filteredOps=diagnostic;filteredOps["preprocessing"]["filters"]["saved_movie"]="filtered";
    put(plane/"ops.json",filteredOps.dump());
    check("Filtered saved movie with same filters does not warn",restoreMovieWarning(root,filteredEntry).empty());
    fs::rename(plane/"binned.npy",root/"binned.parked"); // data.bin path alone
    for(auto it=changes.begin();it!=changes.end();++it){
        if(it.key()=="/preprocessing/filters/saved_movie"){
            auto changed=diagnostic;changed[json::json_pointer(it.key())]=it.value();put(plane/"ops.json",changed.dump());
            check("Movie warning detects saved movie change",!restoreMovieWarning(root,entry).empty());continue;
        }
        auto changed=filteredOps;changed[json::json_pointer(it.key())]=it.value();put(plane/"ops.json",changed.dump());
        check(("Movie warning detects setting "+it.key()).c_str(),!restoreMovieWarning(root,filteredEntry).empty());
    }
    fs::rename(root/"binned.parked",plane/"binned.npy");
    {fs::remove(plane/"data.bin");auto changed=diagnostic;changed["preprocessing"]["filters"]["scope"]="both";put(plane/"ops.json",changed.dump());
        check("binned.npy alone ignores scope-only changes",restoreMovieWarning(root,entry).empty());
        put(plane/"data.bin",std::string(24,'x'));}
    for(const char* key:{"Ly","Lx","nframes"}){
        auto changed=diagnostic;changed[key]=9;put(plane/"ops.json",changed.dump());
        check((std::string("Movie warning detects changed ")+key).c_str(),!restoreMovieWarning(root,entry).empty());
    }
    auto changed=diagnostic;changed["motion"]["nonrigid"]=false;put(plane/"ops.json",changed.dump());
    check("Movie warning detects changed registration settings",!restoreMovieWarning(root,entry).empty());
    put(plane/"ops.json",ops.dump());
    writeNpy(plane/"Valid.npy","|u1",{3},std::vector<uint8_t>{0,1,0});const auto curatedMask=bytes(plane/"Valid.npy");
    ok=restoreDetectionHistory(root,saved,report,err);auto entries=detectionHistory(root,err);
    check("Restore replaces Valid.npy and backs up the previous validity mask",ok&&bytes(plane/"Valid.npy")==originalMask&&
        entries.front().entry["mode"]=="before-restore"&&bytes(entries.front().dir/"plane0"/"Valid.npy")==curatedMask,err);
    fs::remove(plane/"ops.json");put(plane/"F.npy","current without ops");const auto count=entries.size();
    report.clear();ok=restoreDetectionHistory(root,saved,report,err);
    check("Missing current ops stops Restore without making an unrestorable backup",!ok&&err.find("Missing result ops")!=std::string::npos&&
        detectionHistory(root,report).size()==count&&bytes(plane/"F.npy")=="current without ops"&&!fs::exists(plane/"ops.json"),err);
    auto before=entry;before["mode"]="before-restore";fs::path rejected;
    check("Direct before-restore snapshot requires ops too",!snapshotDetection(root,before,rejected,err)&&rejected.empty()&&detectionHistory(root,report).size()==count,err);
    // Move only the result files aside; the movie stays in the plane folder.
    const auto parked=root/"parked-plane0";fs::create_directories(parked);
    for(const auto& f:runResultFiles(plane))fs::rename(plane/f,parked/f);
    const auto movieBytes=bytes(plane/"data.bin");const auto countBefore=detectionHistory(root,report).size();
    report.clear();ok=restoreDetectionHistory(root,saved,report,err);
    check("Moving the result files aside allows Restore, keeps the movie and makes no empty backup",ok&&fs::exists(plane/"ops.json")&&
        bytes(parked/"F.npy")=="current without ops"&&bytes(plane/"data.bin")==movieBytes&&fs::exists(plane/"binned.npy")&&
        detectionHistory(root,err).size()==countBefore&&report.find("Warning")==std::string::npos&&
        report.find("no current result files")!=std::string::npos,err+report);

    ::s2p::RunOptions o;auto settings=signalSettings(o,5000,1);json loaded;int xb=1;
    const auto global=root/"app";const auto defaults=(global/"neo2p_classifier.json").u8string();
    for(const auto& classifier:{std::string("builtin:suite2p"),defaults}){
        settings["classifier"]=classifier;
        auto portable=portableSignalSettings(settings,false,1,1,{root},{global});
        ok=saveSignalPreset(root/"presets","classifier",portable,true,err)&&readSignalPreset(root/"presets"/"classifier.json",loaded,err);
        o.classifier="destination classifier";if(ok)readSignalSettings(loaded,o,xb);
        check("Preset roundtrip preserves builtin and global default classifiers",ok&&o.classifier==classifier,err);
    }
    settings["classifier"]=(plane/"neo2p_classifier.json").u8string();
    auto portable=portableSignalSettings(settings,false,1,1,{root},{global});
    ok=saveSignalPreset(root/"presets","local classifier",portable,false,err)&&readSignalPreset(root/"presets"/"local classifier.json",loaded,err);
    o.classifier="builtin:suite2p";if(ok)readSignalSettings(loaded,o,xb);
    check("Omitted recording classifier keeps the destination classifier",ok&&!loaded.contains("classifier")&&o.classifier=="builtin:suite2p",err);
    settings["classifier"]="";readSignalSettings(portableSignalSettings(settings,false,1,1,{root}),o,xb);
    check("Explicit classifier off remains distinct from omitted classifier",o.classifier.empty());
    const auto legacyFile=root/"presets"/"legacy.json";
    put(legacyFile,json{{"format","neo2p signal preset 1"},{"settings",settings}}.dump());const auto legacyBytes=bytes(legacyFile);
    ok=readSignalPreset(legacyFile,loaded,err);o.classifier="builtin:suite2p";if(ok)readSignalSettings(loaded,o,xb);
    check("Version 1 empty classifier keeps current classifier without rewriting the preset",ok&&!loaded.contains("classifier")&&
        o.classifier=="builtin:suite2p"&&bytes(legacyFile)==legacyBytes,err);
    settings["classifier"]="builtin:suite2p";put(legacyFile,json{{"format","neo2p signal preset 1"},{"settings",settings}}.dump());
    ok=readSignalPreset(legacyFile,loaded,err);o.classifier="other";if(ok)readSignalSettings(loaded,o,xb);
    check("Version 1 nonempty classifier is still applied",ok&&o.classifier=="builtin:suite2p",err);
    settings["classifier"]="";
    ok=saveSignalPreset(root/"presets","explicit off",settings,false,err)&&readSignalPreset(root/"presets"/"explicit off.json",loaded,err);
    o.classifier="builtin:suite2p";if(ok)readSignalSettings(loaded,o,xb);
    check("Version 2 saved empty classifier explicitly disables classification",ok&&loaded.contains("classifier")&&o.classifier.empty()&&
        json::parse(bytes(root/"presets"/"explicit off.json"))["format"]=="neo2p signal preset 2",err);
    put(legacyFile,json{{"format","neo2p signal preset 3"},{"settings",settings}}.dump());
    check("Unknown future preset versions are rejected",!readSignalPreset(legacyFile,loaded,err));
}
// The GUI uses these same source and Pearson-map functions. This opt-in bench
// only reads results/recordings; all generated evidence goes to the explicit out.
static int correlationBench(const fs::path& root,const fs::path& out){
    const auto start=std::chrono::steady_clock::now();
    std::atomic<bool> no{false};std::string err,report;::s2p::PlaneData p;::s2p::Source src;
    std::vector<std::vector<float>> maps;int frames=0;
    if(!::s2p::loadPlane(root/"plane0",p,err)||p.stat.empty()||
       !s2pview::prepareCorrelationSource(s2pview::sessionFiles(root),root,p.ops,0,src,report,err,no)||
       !::s2p::post::correlationMap(src,p.stat.front(),0,maps,frames,err,no,nullptr,1024,4)){
        std::cerr<<report<<err<<'\n';return 1;
    }
    json j={{"frames",frames},{"width",src.W},{"height",src.H},{"roi",0},{"source",report}};
    j["seconds"]=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    fs::create_directories(out);
    for(size_t k=0;k<maps.size();++k){
        size_t finite=0;float lo=1,hi=-1;for(float v:maps[k])if(core::finiteBits(v)){++finite;lo=std::min(lo,v);hi=std::max(hi,v);}
        j["planes"].push_back({{"finite",finite},{"min",lo},{"max",hi}});
        if(!writeNpy(out/("correlation-plane"+std::to_string(k)+".npy"),"<f4",{src.H,src.W},maps[k]))return 2;
    }
    std::ofstream f(out/"correlation.json");f<<j.dump(2)<<'\n';std::cout<<j.dump(2)<<'\n';return f?0:2;
}
static void offlineMovieTests(const fs::path& dir){
    const auto root=dir/"offline-movie",plane=root/"plane1",binary=plane/"data.bin",staged=plane/"data.bin.new";
    fs::create_directories(plane);
    const std::atomic<bool> no{false},cancel{true};
    std::string err,report;
    ::s2p::Source src;
    auto run=[&](const std::string& id,int value,json& ops,fs::path& saved){
        ops={{"run_id",id},{"Lx",8},{"Ly",8},{"nframes",3},{"fs",10.},{"rois",1},{"cells",1},{"reg_file",binary.u8string()}};
        {std::ofstream out(staged,std::ios::binary);std::vector<int16_t> px(3*8*8,int16_t(value));
            out.write(reinterpret_cast<const char*>(px.data()),std::streamsize(px.size()*sizeof(int16_t)));}
        if(!publishRunMovie(staged,binary,id,1,no,err))return false;
        {std::ofstream out(plane/"ops.json");out<<ops.dump();}
        for(const auto* f:{"F.npy","Fneu.npy","spks.npy","stat.npy","stat.json","ops.npy","meanImg.npy"})
            std::ofstream(plane/f)<<id;
        writeNpy(plane/"iscell.npy","<f8",{1,2},std::vector<double>{1,.9});
        return snapshotDetection(root,{{"mode","run"},{"planes",json::array({{{"plane",1},{"ops",ops}}})}},saved,err);
    };
    auto open=[&](const json& ops){return s2pview::prepareCorrelationSource({},root,ops,1,src,report,err,no,nullptr,true,s2pview::ResultView::Movie);};
    json a,b;fs::path first,second;
    std::vector<float> frame(64);
    bool ok=run("aaaaaaaaaaaa",11,a,first);
    check("Movie opens plane1 offline without plane0",ok&&open(a)&&src.read(1,{1},{frame.data()},{},true)&&frame[12]==11&&
          !src.read(1,{0},{frame.data()},{},true)&&!fs::exists(first/"plane1"/kMovieOrigin),err);
    src={};
    if(!ok)return;
    {std::ofstream out(staged);out<<"canceled";}
    check("Canceled movie publication preserves the previous owner",!publishRunMovie(staged,binary,"bbbbbbbbbbbb",1,cancel,err)&&
          matchesRunMovie(binary,"aaaaaaaaaaaa",1)&&open(a),err);
    src={};err.clear();
#ifdef _WIN32
    // The sidecar can be replaced, but the locked data.bin cannot. Roll back both as a pair.
    {std::ofstream out(staged);out<<"blocked";}
    HANDLE locked=CreateFileW(binary.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,0,nullptr);
    const bool blocked=locked!=INVALID_HANDLE_VALUE&&!publishRunMovie(staged,binary,"bbbbbbbbbbbb",1,no,err);
    if(locked!=INVALID_HANDLE_VALUE)CloseHandle(locked);
    check("Failed data.bin replacement rolls back its origin",blocked&&matchesRunMovie(binary,"aaaaaaaaaaaa",1)&&
          open(a)&&src.read(2,{1},{frame.data()},{},true)&&frame[12]==11,err);
    src={};err.clear();
#endif
    const bool paused=open(a)&&src.read(1,{1},{frame.data()},{},true)&&frame[12]==11;
    ok=run("bbbbbbbbbbbb",22,b,second);
    check("A paused Movie allows replacement and never reads the next Run's pixels",paused&&ok&&
          !src.read(1,{1},{frame.data()},{},true),err);
    check("The new movie owns its binary",ok&&open(b)&&src.read(2,{1},{frame.data()},{},true)&&frame[12]==22,err);
    src={};
    if(!ok)return;
    ok=restoreDetectionHistory(root,first,report,err)&&deleteDetectionHistory(root,second,err);
    check("Restoring A and deleting B's history cannot attach B's movie to A",ok&&matchesRunMovie(binary,"bbbbbbbbbbbb",1)&&
          json::parse(bytes(plane/"ops.json")).at("run_id")==a.at("run_id")&&!open(a)&&err.find("verify")!=std::string::npos,err);
    {std::ofstream out(plane/"ops.json");out<<b.dump();}
    std::error_code ec;fs::remove(plane/kMovieOrigin,ec);
    check("Offline playback fails closed without binary provenance",!open(b)&&err.find("verify")!=std::string::npos,err);
}
static void movieRerunTests(const fs::path& root,const std::vector<Member>& ms){
    const auto plane=root/"plane0",backup=root/"plane0.before-run";
    std::atomic<bool> stop{false};std::string err,report;std::vector<PlaneOutput> result;
    RunOptions opt;opt.fs=30;opt.threads=2;opt.motion=RunOptions::kNone;opt.cells=opt.dataBin=true;
    RoiInput roi;roi.plane=0;
    for(int y=40;y<43;++y)for(int x=20;x<23;++x)roi.xpix.push_back(x),roi.ypix.push_back(y);
    opt.rois={roi};
    auto run=[&]{err.clear();return runPipeline(ms,opt,root,result,report,err,stop);};
    if(!run()){check("Movie re-run fixture",false,err);return;}
    std::ofstream(plane/"notes.txt")<<"keep";
    auto snapshot=[&]{
        std::map<fs::path,std::string> files;
        for(const auto& item:fs::directory_iterator(plane))if(item.is_regular_file())files.emplace(item.path(),bytes(item.path()));
        return files;
    };
    auto old=snapshot();
    auto intact=[&]{
        for(const auto& [file,data]:old)if(!fs::exists(file)||bytes(file)!=data)return false;
        for(const auto& item:fs::directory_iterator(plane))if(!old.count(item.path()))return false;
        return true;
    };
    const auto ops=json::parse(old.at(plane/"ops.json"));
    for(auto& x:opt.rois[0].xpix)x+=12;
    opt.movie=true;
#ifdef _WIN32
    HANDLE lock=CreateFileW((plane/"data.bin").c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,0,nullptr);
    const bool blocked=lock!=INVALID_HANDLE_VALUE&&!run();
    if(lock!=INVALID_HANDLE_VALUE)CloseHandle(lock);
    check("A locked data.bin stops CLI before it changes any plane file",blocked&&intact()&&!fs::exists(backup),err);
#endif
    opt.stage=[&](const std::string& stage,int,int){if(stage=="Reading (binning)")stop=true;};
    const bool canceled=!run()&&stop;
    check("Canceling a CLI movie re-run restores every plane file",canceled&&intact()&&!fs::exists(backup),err);
    stop=false;opt.stage={};
    // The collision becomes visible at commit, after the new movie and ops have both been written.
    fs::create_directory(plane/"mov.npy");
    std::ofstream(plane/"mov.npy"/"note")<<"original";
    const bool conflict=!run()&&bytes(plane/"mov.npy"/"note")=="original";
    if(conflict){
        fs::remove(plane/"mov.npy"/"note");
        fs::remove(plane/"mov.npy");
    }
    check("A late output collision preserves an unrelated directory and the entire Run",conflict&&intact()&&!fs::exists(backup),err);
    err.clear();
    ::s2p::PlaneData previous;
    const bool loaded=::s2p::loadPlane(plane,previous,err)&&previous.stat.size()==1&&previous.iscell.size()==2;
    check("Load the plane before replacing it with different ROIs",loaded,err);
    const auto openedRun=::s2p::planeRunRef(plane);
    ::s2p::Source paused;
    const bool opened=s2pview::prepareCorrelationSource({},root,ops,0,paused,report,err,stop,nullptr,true,s2pview::ResultView::Movie);
    std::vector<float> frame(size_t(paused.W)*paused.H);
    const bool replaced=opened&&paused.read(1,{0},{frame.data()},{},true)&&run();
    check("A paused Movie permits a full CLI re-run and rejects its replacement",replaced&&
        !paused.read(2,{0},{frame.data()},{},true)&&!fs::exists(backup)&&bytes(plane/"notes.txt")=="keep"&&
        bytes(plane/"stat.json")!=old.at(plane/"stat.json")&&
        matchesRunMovie(plane/"data.bin",json::parse(bytes(plane/"ops.json")).at("run_id"),0),err);
    if(!loaded||!replaced)return;
    // The paused viewer still holds the old ROIs. Even matching dimensions and count cannot authorize a write.
    old=snapshot();
    const double label=previous.iscell.front();
    check("A stale viewer cannot relabel the next Run",!::s2p::setCellLabel(previous,0,label<.5,err)&&
          err.find("Reopen")!=std::string::npos&&previous.iscell.front()==label&&intact(),err);
    const auto type=previous.stat.front().type;
    check("A stale Type edit restores the displayed type and preserves the next Run",!::s2p::setCellTypes(previous,{0},"edited",err)&&
          err.find("Reopen")!=std::string::npos&&previous.stat.front().type==type&&intact(),err);
    check("A stale viewer cannot replace the next Run's spikes",!::s2p::redeconvolve(previous,2.,err)&&
          err.find("Reopen")!=std::string::npos&&intact(),err);
    check("A stale viewer cannot rewrite the next Run's ROIs",!::s2p::removeRoi(previous,0,err)&&
          err.find("Reopen")!=std::string::npos&&previous.stat.size()==1&&intact(),err);
    // An unchanged plane comes first in the GUI batch. A stale later plane must prevent *any* write.
    const auto peer=root/"plane1";
    fs::create_directory(peer);
    for(const auto& [file,data]:old)if(file.filename()!="data.bin"&&file.filename()!=kMovieOrigin&&file.filename()!="mov.npy")
        fs::copy_file(file,peer/file.filename());
    const auto firstPlane=::s2p::planeRunRef(peer);
    int completed=0;
    check("A later stale plane blocks re-deconvolution before the first write",
          !::s2p::redeconvolvePlanes({firstPlane,openedRun},2.25,completed,err)&&completed==0&&
          err.find("Reopen")!=std::string::npos&&bytes(peer/"ops.json")==old.at(plane/"ops.json")&&
          bytes(peer/"spks.npy")==old.at(plane/"spks.npy")&&intact(),err);
    check("Reopening all planes enables batch re-deconvolution",
          ::s2p::redeconvolvePlanes({firstPlane,::s2p::planeRunRef(plane)},2.25,completed,err)&&completed==2&&
          json::parse(bytes(peer/"ops.json")).at("tau")==2.25&&json::parse(bytes(plane/"ops.json")).at("tau")==2.25,err);
    err.clear();
    ::s2p::PlaneData current;
    check("Reopening the current Run enables editing again",::s2p::loadPlane(plane,current,err)&&current.iscell.size()==2&&
          ::s2p::setCellLabel(current,0,current.iscell.front()<.5,err)&&bytes(plane/"iscell.npy")!=old.at(plane/"iscell.npy"),err);
    check("Type edits persist on the reopened plane",::s2p::setCellTypes(current,{0},"edited",err)&&
          ::s2p::loadPlane(plane,current,err)&&current.stat.size()==1&&current.stat.front().type=="edited",err);
    old=snapshot();
    check("Failed Type serialization leaves no pending change or file",
          !::s2p::setCellTypes(current,{0},std::string(1,char(0xff)),err)&&current.stat.front().type=="edited"&&intact(),err);
    auto legacy=current.ops;
    legacy.erase("run_id");
    {std::ofstream f(plane/"ops.json");f<<legacy.dump();}
    const bool reopened=::s2p::loadPlane(plane,current,err);
    fs::rename(plane/"ops.json",plane/"ops.saved");
    old=snapshot();
    check("A loaded legacy result cannot write into a plane missing its ops",reopened&&
          !::s2p::saveIscell(current,err)&&err.find("Reopen")!=std::string::npos&&intact(),err);
}
// A re-run that writes no mov.npy does not leave the earlier run's beside its own results (as data.bin).
static void staleMovieTests(const fs::path& root,const std::vector<Member>& ms){
    const auto plane=root/"plane0",mov=plane/"mov.npy";
    std::atomic<bool> stop{false};std::string err,report;std::vector<PlaneOutput> result;
    RunOptions opt;opt.fs=30;opt.threads=2;opt.motion=RunOptions::kNone;opt.cells=false;
    auto run=[&](bool movie,bool bin){err.clear();opt.movie=movie;opt.dataBin=bin;return runPipeline(ms,opt,root,result,report,err,stop);};
    bool ok=run(true,false)&&fs::is_regular_file(mov);
    check("Stale movie fixture: a run with a movie",ok,err);if(!ok)return;
    std::ofstream(plane/"notes.txt")<<"keep";
    const auto first=bytes(mov);
    check("A re-run with a movie replaces it",run(true,false)&&bytes(mov)==first,err);
    // written in place (no data.bin)
    ok=run(false,false);
    check("A re-run in place without a movie removes the earlier mov.npy",ok&&!fs::exists(mov)&&fs::exists(plane/"meanImg.npy")&&
          bytes(plane/"notes.txt")=="keep",err);
    // the folder set aside (data.bin)
    ok=run(true,true)&&fs::is_regular_file(mov)&&run(false,true);
    check("A re-run with data.bin and without a movie does not carry the earlier mov.npy over",ok&&!fs::exists(mov)&&
          fs::exists(plane/"data.bin")&&bytes(plane/"notes.txt")=="keep"&&!fs::exists(root/"plane0.before-run"),err);
    // a folder of that name is not the program's
    fs::create_directory(mov);
    std::ofstream(mov/"note")<<"original";
    ok=run(false,false);
    check("A folder named mov.npy stays through a re-run in place",ok&&bytes(mov/"note")=="original",err);
    ok=run(false,true);
    check("A folder named mov.npy stays through a re-run with data.bin",ok&&bytes(mov/"note")=="original"&&
          !fs::exists(root/"plane0.before-run"),err);
}
static void correlationReplayTests(const fs::path& dir){
    const auto a=dir/"corr-a.tif",b=dir/"corr-b.tif",root=dir/"corr-run";
    std::atomic<bool> no{false};std::string err,report;std::vector<Member> ms;
    RunOptions o;o.fs=30;o.threads=2;o.cells=false;o.movie=true;o.dataBin=true;o.binSize=4;o.xbin=2;
    o.preprocessing.scan=ScanMode::Auto;o.preprocessing.memberScan={{true,0,.9},{true,0,.975}};
    std::vector<PlaneOutput> result;
    ::s2p::Progress progress;bool initial=false;
    progress.set("old stage",4,3);
    check("Progress publishes the initial count with its stage",progress.stage()=="old stage"&&progress.done==3&&progress.total==4);
    // (the plane's stage starts at 0 of 1; the stages before the pass and the run summary after it are not the plane's)
    bool motionStart=false,motionEnd=false;
    o.stage=[&](const std::string& stage,int total,int done){
        const auto before=progress.snapshot();
        if(before.stage=="Motion correction"&&stage!=before.stage)
            motionEnd=before.total==320&&before.done==before.total;
        progress.set(stage,total,done);
        if(stage=="Motion correction"&&total>0)motionStart=total==320&&done==0;
        if(stage.rfind("Detection and traces",0)==0)initial=total==1&&progress.done==0;
    };
    bool ok=motionFixture(a,err)&&motionFixture(b,err)&&openSession({a,b},1,ms,err)&&runPipeline(ms,o,root,result,report,err,no,&progress.done);
    check("Correlation fixture: joined scan-corrected Run with xbin and motion",ok,err);if(!ok)return;
    check("Scan motion stage counts both recordings before binning",motionStart&&motionEnd);
    check("Single-plane progress reaches its total",initial&&progress.done==1&&progress.total==1);
    o.stage={};
    auto readOps=[&](const fs::path& r){std::ifstream f(r/"plane0/ops.json");return json::parse(f);};
    auto ops=readOps(root);::s2p::Source src;
    {std::ifstream in(root/"run_index.json");const auto index=json::parse(in);
        check("Run index freezes the original input sizes",index.at("runs").at(ops.at("run_id").get<std::string>()).at("recordings")[0]
            .at("identity").at("files")[0].at("bytes")==fs::file_size(a));}
    auto sameMovie=[&](const fs::path& r,const json& j){
        std::vector<int64_t> sh;std::vector<int16_t> saved;
        if(!s2pview::prepareCorrelationSource({a,b},r,j,0,src,report,err,no,nullptr,false)||
           !readNpyAs(r/"plane0/mov.npy","<i2",sh,saved))return false;
        const size_t px=size_t(src.W)*src.H;if(saved.size()!=size_t(src.T)*px)return false;
        std::vector<float> frame(px);
        for(int t=0;t<src.T;++t){
            if(!src.read(t,{0},{frame.data()},{},false))return false;
            for(size_t i=0;i<px;++i)if(int16_t(std::clamp<long>(std::lround(frame[i]),-32768,32767))!=saved[size_t(t)*px+i]){
                err="Replay differs from Run at frame "+std::to_string(t)+", pixel "+std::to_string(i);return false;
            }
        }return true;
    };
    check("Correlation replay exactly matches Run mov.npy after int16 quantization",sameMovie(root,ops),err);
    const auto cal=fs::u8path(ops.at("scan_calibration_file").get<std::string>());
    const auto calBefore=bytes(cal),motionBefore=bytes(fs::u8path(ops.at("motion_file").get<std::string>()));
    auto filtered=ops;filtered["preprocessing"]["filters"]={{"xy","mean"},{"x",9},{"y",9},{"time","gaussian"},{"t",2},{"scope","both"},{"saved_movie","filtered"}};
    check("Correlation replay deliberately excludes configured XY and temporal filters",sameMovie(root,filtered),err);
    check("Filtered data.bin is skipped in favour of unfiltered replay",s2pview::prepareCorrelationSource({a,b},root,filtered,0,src,report,err,no)&&bool(src.rawMembers),err);
    check("Unfiltered data.bin works with offline recordings",s2pview::prepareCorrelationSource({},root,ops,0,src,report,err,no)&&!src.rawMembers,err);
    std::vector<float> frame(size_t(src.W)*src.H);const auto bin=bytes(root/"plane0/data.bin");
    bool binary=src.read(17,{0},{frame.data()},{},false);
    for(size_t i=0;binary&&i<frame.size();++i){int16_t v;std::memcpy(&v,bin.data()+2*(17*frame.size()+i),2);binary=frame[i]==v;}
    check("Correlation binary source reads the result's exact int16 pixels",binary);
    auto bad=ops;bad["preprocessing"]["scan_fingerprint"]="wrong-coordinates";
    check("Correlation refuses mismatched scan fingerprints",!s2pview::prepareCorrelationSource({a,b},root,bad,0,src,report,err,no,nullptr,false)&&err.find("fingerprint")!=std::string::npos,err);
    check("A fingerprint mismatch is not passed through data.bin",!s2pview::prepareCorrelationSource({a,b},root,bad,0,src,report,err,no)&&err.find("fingerprint")!=std::string::npos,err);
    {const auto other=dir/"other-name.tif";std::error_code ec;fs::copy_file(a,other,fs::copy_options::overwrite_existing,ec);
        auto single=ops;single.erase("filelist");single.erase("frames_per_file");single["recording"]=(dir/"elsewhere"/"different.bin").u8string();
        check("Another recording opened stops instead of using data.bin",!s2pview::prepareCorrelationSource({other},root,single,0,src,report,err,no)&&
            err.find("not the result's")!=std::string::npos,err);}
    {   // A ROI added to a scan-corrected result (Magic wand could not add): from its Run chain replayed
        auto c=o;c.cells=true;c.movie=false;c.dataBin=false;const auto cells=dir/"corr-cells";
        {RoiInput given;given.plane=0;for(int y=40;y<43;++y)for(int x=20;x<23;++x)given.xpix.push_back(x),given.ypix.push_back(y);c.rois={given};}
        std::vector<PlaneOutput> out;err.clear();
        const bool ran=runPipeline(ms,c,cells,out,report,err,no);
        ::s2p::PlaneData p;
        const bool loaded=ran&&::s2p::loadPlane(cells/"plane0",p,err);
        check("ROI add fixture: scan-corrected Run with traces",loaded&&p.T==320,err);
        if(loaded){
            ::s2p::Source legacy;legacy.W=p.W;legacy.H=p.H;legacy.T=p.T;
            ::s2p::RoiStat roi;
            if(!p.stat.empty())roi.xpix=p.stat[0].xpix,roi.ypix=p.stat[0].ypix,roi.lam=p.stat[0].lam;
            else for(int y=40;y<43;++y)for(int x=20;x<23;++x)roi.xpix.push_back(x),roi.ypix.push_back(y),roi.lam.push_back(1.f);
            auto refused=p;
            check("ROI add refuses a scan-corrected result without its replayed chain",!::s2p::addRoi(refused,roi,legacy,0,err,no)&&
                err.find("same experimental preprocessing")!=std::string::npos,err);
            ::s2p::Source replay;err.clear();
            const bool prepared=s2pview::prepareResultSource({a,b},cells,p.ops,0,replay,report,err,no);
            check("ROI add source replays the result's Run chain",prepared&&replay.replayedRun==p.ops.value("run_id",std::string()),err);
            const size_t n=p.stat.size();const int T=p.T;
            const bool added=prepared&&::s2p::addRoi(p,roi,replay,0,err,no);
            check("ROI added to a scan-corrected result",added&&p.stat.size()==n+1&&p.F.size()==(n+1)*size_t(T),err);
            if(added&&n>0){  // the same mask as ROI 0: the same F as the Run extracted
                double worst=0,scale=1e-6;
                for(int t=0;t<T;++t){
                    const float a0=p.F[size_t(t)],b0=p.F[n*size_t(T)+size_t(t)];
                    if(std::isfinite(a0)&&std::isfinite(b0))worst=std::max(worst,double(std::abs(a0-b0))),scale=std::max(scale,double(std::abs(a0)));
                }
                check("ROI added from the replayed chain has the Run's F for the same mask",worst<=1e-4*scale,"max |dF| "+std::to_string(worst)+" of "+std::to_string(scale));
            }
        }
    }
    AlignTable align;align.scanFingerprint=ops["preprocessing"]["scan_fingerprint"];PlaneAlign pa;
    pa.r.W=48;pa.r.H=96;pa.r.types=1;pa.r.affine[2]=1.25;pa.map=core::dayalign::makeMap(pa.r);align.planes.push_back(pa);
    const auto alignFile=dir/"corr-align.json",aligned=dir/"corr-aligned";
    o.preprocessing.scan=ScanMode::File;o.preprocessing.scanFile=cal;o.preprocessing.alignFile=alignFile;
    ok=align.save(alignFile,err)&&runPipeline(ms,o,aligned,result,report,err,no);
    check("Correlation replay includes saved alignment after xbin",ok&&sameMovie(aligned,readOps(aligned)),err);
    if(ok){
        ::s2p::RoiStat roi;roi.xpix={24};roi.ypix={48};roi.lam={1};std::vector<std::vector<float>> maps;int frames=0;
        ok=::s2p::post::correlationMap(src,roi,0,maps,frames,err,no,nullptr,1,2);
        check("Shared correlation calculation reads every joined frame with r=1 at the seed",ok&&frames==320&&maps.size()==1&&std::abs(maps[0][48*48+24]-1)<1e-5f,err);
    }
    check("Correlation replay leaves frozen correction artifacts unchanged",calBefore==bytes(cal)&&motionBefore==bytes(fs::u8path(ops.at("motion_file").get<std::string>())));
    movieRerunTests(dir/"movie-rerun",ms);
    staleMovieTests(dir/"stale-movie",ms);
}
static void correlationIdentityTests(const fs::path& dir){
    const auto first=dir/"day-one"/"recording",second=dir/"day-two"/"recording";
    fs::create_directories(first);fs::create_directories(second);
    const auto a=first/"movie.tif",b=second/"movie.tif";
    std::string err,report;std::atomic<bool> no{false};std::vector<Member> members;
    if(!motionFixture(a,err)||!openSession({a},1,members,err)){check("Identity fixture",false,err);return;}
    fs::copy_file(a,b);fs::last_write_time(b,fs::last_write_time(a));
    json ops={{"recording",a.u8string()},{"Lx",96},{"Ly",96},{"nframes",160},{"fs",30},{"run_id","012345abcdef"},{"motion_file",""}};
    const auto id=recordingIdentity(*members.front().r);
    ops["recording_index"]=json::array({{{"identity",id}}});
    ::s2p::Source source;
    auto prepare=[&](const fs::path& input){err.clear();return s2pview::prepareCorrelationSource({input},dir/"identity-result",ops,0,source,report,err,no,nullptr,false);};
    check("Correlation accepts its original recording opened as a directory",prepare(first),err);
    auto timed=ops;timed["fs"]=10.;
    check("Movie uses the frame rate entered for extraction",
          s2pview::prepareCorrelationSource({a},dir/"identity-result",timed,0,source,report,err,no,nullptr,true,s2pview::ResultView::Movie)&&source.fs==10.,err);
    timed.erase("motion_file");timed.erase("run_id");
    check("Movie refuses unknown legacy motion without measuring or creating a cache",
          !s2pview::prepareCorrelationSource({a},dir/"identity-result",timed,0,source,report,err,no,nullptr,true,s2pview::ResultView::Movie)&&
          err.find("motion information")!=std::string::npos&&!fs::exists(first/"_cached"),err);
    check("Same basename/size/timestamp in another directory is not the original",!prepare(b)&&err.find("different file")!=std::string::npos,err);
    check("Directory input from another day cannot bypass identity",!prepare(second)&&err.find("different file")!=std::string::npos,err);
    auto& file=ops["recording_index"][0]["identity"]["files"][0];
    file["bytes"]=file.at("bytes").get<uintmax_t>()+1;
    check("Stored result size is checked even at the original path",!prepare(a)&&err.find("size differs")!=std::string::npos,err);
    file["bytes"]=fs::file_size(a);
    file["path"]=(dir/"offline"/"movie.tif").u8string();
    fs::last_write_time(b,fs::last_write_time(a)+std::chrono::hours(24));
    check("Same-size recording from another day fails saved modification time",!prepare(b)&&err.find("modification time")!=std::string::npos,err);
    fs::last_write_time(b,fs::last_write_time(a));
    check("Relocated recording with name size and timestamp preserved is accepted",prepare(b),err);
    const auto savedRecords=ops.at("recording_index");
    fs::create_directories(dir/"identity-result");
    auto indexFile=dir/"identity-result/run_index.json";
    auto writeRecords=[&](const json& records){std::ofstream out(indexFile);out<<json{{"version",1},
        {"runs",{{"012345abcdef",{{"recordings",records},{"artifacts",json::object()}}}}}};};
    writeRecords(savedRecords);
    ops.erase("recording_index");
    check("Correlation recovers file sizes from run_index",prepare(b),err);
    auto missingSize=savedRecords;missingSize[0]["identity"]["files"][0].erase("bytes");
    writeRecords(missingSize);
    auto calibrationFile=dir/"identity-calibration.json";
    const auto savedFile=savedRecords[0]["identity"]["files"][0];
    {std::ofstream out(calibrationFile);out<<json{{"members",json::array({{{"files",json::array({savedFile.at("path")})},
        {"file_identity",json::array({{{"bytes",savedFile.at("bytes")},{"modified",savedFile.at("modified")}}})}}})}};}
    ops["scan_calibration_file"]=calibrationFile.u8string();
    check("Correlation recovers old run sizes from calibration",prepare(b),err);
    ops.erase("scan_calibration_file");
    writeRecords(json::array());
    check("Legacy directory input is checked against the original file",prepare(first)&&!prepare(second),err);
    ops["recording"]=(first/"different-name.tif").u8string();
    check("Matching parent name alone cannot identify an ordinary recording",!prepare(a),err);
}
// The margins taken from the motion correction: suite2p 1.1.0's compute_crop. The expected px are what
// that function itself gave for these shifts on 400 x 400 px (its 10 % = the 40 px searched here), corrXY 1.
static void motionMarginTests(const fs::path& dir){
    fs::create_directories(dir);
    const auto table=[](int n,auto shift,int W,int H){
        PlaneMotion m;m.width=W;m.height=H;m.frames.resize(size_t(n));
        for(int t=0;t<n;++t){auto& f=m.frames[size_t(t)];f.ok=true;shift(t,f);}
        m.prepareInterpolation(n,1,false);return m;
    };
    using Shift=PlaneMotion::Shift;
    struct Case{const char* name;int n;std::function<void(int,Shift&)> shift;int y,x;bool every=false;int outliers=0,limit=0,unmeasured=0;};
    const auto swing=[](int t,Shift& f){f.rigid[0]=t%2?-2.f:2.f;};
    const auto jump=[](int n){return [n](int t,Shift& f){const float v=t%2?-.25f:.25f;f.rigid[0]=t==n/2?-30.f:v;f.rigid[1]=t==n/2?20.f:v/2;};};
    const float two[][2]={{1.5f,0},{-2.5f,.5f}},three[][2]={{1.5f,0},{-2.5f,.5f},{.5f,-3}};
    const Case cases[]={
        {"no movement",400,[](int,Shift&){},0,0},
        {"to one side only",400,[](int t,Shift& f){f.rigid[0]=t/50%2?-3.f:0.f;},0,3},
        {"fractions of a px, rounded up",400,[](int t,Shift& f){f.rigid[0]=t%4?-.5f:1.25f;f.rigid[1]=t%5?1.f:-2.01f;},3,2},
        {"one frame far off",400,jump(400),1,1,false,1},
        {"one frame far off among 60, not told apart by the rule",60,jump(60),20,30},
        {"40 frames at the range's end",400,[=](int t,Shift& f){swing(t,f);if(t>=100&&t<140)f.rigid[0]=38.5f;},0,2,false,0,40},
        {"half of the frames at the range's end: every frame",400,[=](int t,Shift& f){swing(t,f);if(t<200)f.rigid[0]=39;},0,39,true,0,200},
        {"one fewer",400,[=](int t,Shift& f){swing(t,f);if(t<199)f.rigid[0]=39;},0,2,false,0,199},
        {"10 frames with no clear peak",400,[=](int t,Shift& f){swing(t,f);if(t>=200&&t<210)f=Shift{};},0,2,false,0,0,10},
        {"a slow drift",400,[](int t,Shift& f){f.rigid[0]=float(std::nearbyint(12.*t/400*4)/4);},0,12},
        {"two frames",2,[&](int t,Shift& f){f.rigid[0]=two[t][0];f.rigid[1]=two[t][1];},1,3},
        {"three frames",3,[&](int t,Shift& f){f.rigid[0]=three[t][0];f.rigid[1]=three[t][1];},3,3},
    };
    std::string wrong;
    for(const auto& c:cases){
        const auto m=motionMargins(table(c.n,c.shift,400,400),MotionOptions{},400,400);
        if(!m.corrected||m.frames!=c.n||m.y!=c.y||m.x!=c.x||m.every!=c.every||m.outliers!=c.outliers||m.atLimit!=c.limit||m.unmeasured!=c.unmeasured)
            wrong+=std::string(c.name)+": y "+std::to_string(m.y)+" x "+std::to_string(m.x)+" outlying "+std::to_string(m.outliers)+" limit "+std::to_string(m.atLimit)+"; ";
    }
    check("margins from the motion correction: as suite2p's compute_crop",wrong.empty(),wrong);
    {
        // The blocks' shifts are not in them; suite2p's own method is limited to 10 % of each side; nothing measured: none
        auto blocks=table(400,swing,400,400);
        for(auto& f:blocks.frames)f.dx.assign(4,7.f),f.dy.assign(4,-7.f);
        const auto a=motionMargins(blocks,MotionOptions{},400,400);
        MotionOptions ten;ten.suite2p=true;
        const auto wide=table(400,[=](int t,Shift& f){swing(t,f);if(t<10)f.rigid[0]=30;if(t>=10&&t<20)f.rigid[1]=30;},800,200);
        const auto b=motionMargins(wide,ten,800,200);  // 76 px along x, 19 along y
        PlaneMotion none;none.width=none.height=400;none.frames.resize(400);
        const auto c=motionMargins(none,MotionOptions{},400,400);
        check("margins from the motion correction: rigid shifts only, suite2p's own range, and none without a measured frame",
              a.x==2&&a.y==0&&b.x==30&&b.y==0&&b.atLimit==10&&!c.corrected&&c.x==0&&c.y==0);
        PlaneSpec p;p.name="Path 0";p.motion=a;p.motion.x=5;p.motion.y=3;p.xcut=9;p.ycut=40;
        const int given[4]={1,50,20,2};
        const auto automatic=detectMargins(p,true,given,100,100,2),hand=detectMargins(p,false,given,100,100,2);
        check("margins: auto by the motion alone (x binned, rounded up); by hand with the largest shift, a quarter at most",
              automatic==std::array<int,4>{3,3,3,3}&&hand==std::array<int,4>{25,50,20,9});
    }
    // Runs with a known motion table: x 2.25 then -1 px, y -3.5 px, one frame 20 px off
    const auto file=dir/"margins.tif";std::string err,report;std::atomic<bool> no{false};std::vector<Member> ms;
    if(!motionFixture(file,err)||!openSession({file},1,ms,err))return check("margins: fixture",false,err);
    const auto saved=[&](const char* name,float y){
        MotionTable t;t.T=160;t.Z=1;
        t.planes.push_back(table(160,[=](int k,Shift& f){f.rigid[0]=(k<80?2.25f:-1.f)+(k==40?20.f:0.f);f.rigid[1]=y;},96,96));
        const auto f=dir/name;std::string why;check("margins: table saved",t.save(f,why,true,motionRecordingFingerprint(*ms.front().r)),why);return f;
    };
    const auto first=saved("first_motion.json",-3.5f),second=saved("second_motion.json",6.f);
    const auto opsOf=[](const fs::path& out){std::ifstream in(out/"plane0/ops.json");return json::parse(in,nullptr,false);};
    const auto px=[](const json& j){return j.value("margins",json::object()).value("px",std::vector<int>());};
    const auto out=dir/"margins-run";
    const auto run=[&](bool automatic,int motion,const fs::path& mc,std::array<int,4> hand={0,0,0,0},int xbin=1){
        RunOptions o;o.fs=30;o.binSize=4;o.threads=2;o.motion=motion;o.mcFile=mc;o.marginAuto=automatic;o.xbin=xbin;
        std::copy(hand.begin(),hand.end(),o.margin);
        std::vector<PlaneOutput> result;report.clear();err.clear();
        return runPipeline(ms,o,out,result,report,err,no)?opsOf(out):json();
    };
    auto j=run(true,RunOptions::kFile,first);
    check("margins auto: from the table, frames kept, how they came kept in ops",px(j)==std::vector<int>{4,4,3,3}&&j.value("crop",json())==json{4,92,3,93}&&
        j["margins"].value("mode","")=="auto"&&j["margins"].value("motion_corrected",false)&&j["margins"].value("frames_outlying",0)==1&&j.value("nframes",0)==160&&
        report.find("margins 4 / 4 / 3 / 3 px")!=std::string::npos&&report.find("1 outlying")!=std::string::npos,err+j.value("margins",json()).dump());
    j=run(true,RunOptions::kFile,second);
    check("margins auto: another table in the same output, its own",px(j)==std::vector<int>{6,6,3,3},err+j.value("margins",json()).dump());
    j=run(true,RunOptions::kFile,first,{0,0,0,0},2);
    check("margins auto: x binned by 2",px(j)==std::vector<int>{4,4,2,2}&&j.value("crop",json())==json{4,92,2,46},err+j.value("margins",json()).dump());
    j=run(true,RunOptions::kMeasure,{});
    const auto measured=px(j);  // (the fixture moves over 4 px, from a frame of it)
    j=run(true,RunOptions::kFile,{});
    check("margins auto: measured in the run, and the same from the table it left",measured.size()==4&&measured[0]>=2&&measured[0]<=5&&measured[2]>=2&&measured[2]<=5&&px(j)==measured,err+j.value("margins",json()).dump());
    j=run(true,RunOptions::kNone,{});
    check("margins auto: no motion correction, 0 and said so",px(j)==std::vector<int>{0,0,0,0}&&j["margins"].contains("motion_corrected")&&!j["margins"].value("motion_corrected",true)&&
        j.value("crop",json())==json{0,96,0,96}&&report.find("no motion correction applied")!=std::string::npos,err+j.value("margins",json()).dump());
    j=run(false,RunOptions::kFile,first,{5,6,7,24});
    check("margins by hand: as before, with the largest shift of any frame",px(j)==std::vector<int>{5,6,23,24}&&j["margins"].value("mode","")=="manual"&&
        j["margins"].value("given_px",std::vector<int>())==std::vector<int>{5,6,7,24}&&j.value("crop",json())==json{5,90,23,72},err+j.value("margins",json()).dump());
    {
        std::string note;const auto runs=detectionHistory(out,note);
        int automatic=0,manual=0,modes=0;
        for(const auto& h:runs){
            const auto s=h.entry.value("settings",json::object());const auto mode=s.value("marginMode",std::string());
            automatic+=mode=="auto"&&h.entry.value("margins_px",json())=="auto";manual+=mode=="manual"&&h.entry.value("margins_px",json())==json{5,6,7,24};++modes;
        }
        check("margins: the history keeps auto or the px given",modes==7&&automatic==6&&manual==1,note+std::to_string(modes));
    }
    // The window's own path: the recording corrected first, then the run
    ::s2p::Source src;s2pview::Motion mc;mc.mode=s2pview::Motion::kFile;mc.file=first;
    report.clear();
    const bool prepared=s2pview::prepare(file,mc,src,report,err,no,nullptr);
    ::s2p::RunOptions go;go.fs=30;go.binSize=4;go.threads=2;go.marginAuto=true;
    std::vector<::s2p::PlaneResult> planes;
    const bool ran=prepared&&::s2p::run(src,go,dir/"margins-window",planes,report,err,no);
    j=opsOf(dir/"margins-window");
    check("margins auto: the window's extraction gives the same",ran&&px(j)==std::vector<int>{4,4,3,3}&&j.value("crop",json())==json{4,92,3,93},err+j.value("margins",json()).dump());
    if(prepared){
        // 88 px are left of 96: too few for Max, said before the recording is read
        auto max=go;max.detect.method=DetectMethod::NeoSomaResidualCnn;max.binSize=0;max.fs=2;
        err.clear();const bool refused=!::s2p::run(src,max,dir/"margins-max",planes,report,err,no);
        check("margins auto: too little left for the detector, said with the margins",refused&&err.find("margins 4 / 4 / 3 / 3 px")!=std::string::npos&&
            err.find("needs 96 x 96")!=std::string::npos&&err.find("from the motion correction")!=std::string::npos,err);
    }
    // Settings: the mode kept; those from before it, given by hand
    ::s2p::RunOptions o,back;int xb=1;o.marginAuto=true;
    auto s=signalSettings(o,o.nbinned,1);readSignalSettings(s,back,xb);const bool kept=back.marginAuto;
    s.erase("marginMode");s["margin"]={20,4,16,16};readSignalSettings(s,back,xb);
    const bool earlier=!back.marginAuto&&back.margin[0]==20&&back.margin[3]==16;
    bool invalid=false;s["marginMode"]="other";try{readSignalSettings(s,back,xb);}catch(const std::exception&){invalid=true;}
    check("margins in saved settings: the mode kept, settings from before it by hand, an unknown mode refused",kept&&earlier&&invalid);
    RunOptions preset;preset.marginAuto=true;rcamp3Preset(preset);
    check("margins of the command line's presets: as before",!preset.marginAuto&&preset.margin[0]==20&&preset.margin[1]==4&&preset.margin[2]==16&&preset.margin[3]==16);
}
// Weights for neoSoma CNN 1.0 Max made here, in the format of tools/convert_max_weights.py: the mean plane alone reaches
// the centre head and every mask logit is 0, so a bright 2 x 2 px spot gives one ROI of 30 x 30 px around it.
static bool maxTestWeights(const fs::path& file){
    std::string b("N2PMAX\0\0",8);
    const auto put=[&](const void* p,size_t n){b.append(static_cast<const char*>(p),n);};
    const auto number=[&](uint32_t v){put(&v,4);};
    number(1);number(150);b.append(32,'\1');
    const auto head=[&](const std::string& key,uint32_t kind,const std::vector<uint32_t>& dims){
        std::string k=key;k.resize(64,'\0');b+=k;number(kind);number(uint32_t(dims.size()));
        for(size_t i=0;i<4;++i)number(i<dims.size()?dims[i]:0);
    };
    const auto floats=[&](const std::string& key,const std::vector<uint32_t>& dims,const std::vector<float>& v){head(key,1,dims);put(v.data(),v.size()*4);};
    std::vector<int64_t> off;
    for(int64_t y=-7;y<=7;++y)for(int64_t x=-7;x<=7;++x)off.push_back(y),off.push_back(x);
    head("off",2,{15,15,2});put(off.data(),off.size()*8);
    std::vector<float> pos(8*225);
    for(int i=0;i<225;++i){
        const float x=float(off[size_t(2*i+1)])/3.5f,y=float(off[size_t(2*i)])/3.5f,r=std::sqrt(x*x+y*y);
        const float v[]={x,y,r,x*x,y*y,x*y,std::exp(-r*r),1};
        for(int j=0;j<8;++j)pos[size_t(j*225+i)]=v[j];
    }
    floats("pos",{1,8,15,15},pos);
    // ones: the entries that are 1 in the first output's first input; bias: the first output's
    const auto layer=[&](const std::string& key,uint32_t in,uint32_t out,uint32_t k,bool norm,std::vector<int> ones={},float bias=0){
        std::vector<float> w(size_t(in)*out*k*k),zero(out),one(out,1.f);
        for(int i:ones)w[size_t(i)]=1;
        floats(key+(norm?".0.weight":".weight"),{out,in,k,k},w);
        zero[0]=bias;
        if(!norm)return floats(key+".bias",{out},zero);
        floats(key+".1.weight",{out},one);floats(key+".1.bias",{out},zero);
        floats(key+".1.running_mean",{out},zero);floats(key+".1.running_var",{out},one);
        const int64_t batches=0;head(key+".1.num_batches_tracked",2,{});put(&batches,8);
    };
    layer("encoder.stem",32,64,4,true,{5,6,9,10});
    for(int i=0;i<16;++i)layer("encoder.blocks."+std::to_string(i/2)+".body."+std::to_string(i%2),64,64,3,true);
    layer("maps.0",64,48,3,true,{4});layer("maps.1",48,5,1,false,{0},-2);layer("compress",64,24,1,true);
    layer("mask.0",32,32,3,true);
    for(int i=0;i<4;++i)layer("mask."+std::to_string(1+i/2)+".body."+std::to_string(i%2),32,32,3,true);
    layer("mask.3",32,4,1,false);
    // SHA-256 of what is before it (FIPS 180-4)
    uint32_t h[8]={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    static const uint32_t k[64]={
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    std::string text=b;const uint64_t bits=uint64_t(b.size())*8;
    text+='\x80';while(text.size()%64!=56)text+='\0';
    for(int i=7;i>=0;--i)text+=char(bits>>(8*i));
    const auto rot=[](uint32_t v,int n){return v>>n|v<<(32-n);};
    for(size_t at=0;at<text.size();at+=64){
        uint32_t w[64];
        for(int i=0;i<16;++i){w[i]=0;for(int j=0;j<4;++j)w[i]=w[i]<<8|uint8_t(text[at+size_t(4*i+j)]);}
        for(int i=16;i<64;++i)w[i]=w[i-16]+w[i-7]+(rot(w[i-15],7)^rot(w[i-15],18)^w[i-15]>>3)+(rot(w[i-2],17)^rot(w[i-2],19)^w[i-2]>>10);
        uint32_t s[8];std::copy_n(h,8,s);
        for(int i=0;i<64;++i){
            const uint32_t t1=s[7]+(rot(s[4],6)^rot(s[4],11)^rot(s[4],25))+((s[4]&s[5])^(~s[4]&s[6]))+k[i]+w[i];
            const uint32_t t2=(rot(s[0],2)^rot(s[0],13)^rot(s[0],22))+((s[0]&s[1])^(s[0]&s[2])^(s[1]&s[2]));
            for(int j=7;j>0;--j)s[j]=s[j-1];
            s[4]+=t1;s[0]=t1+t2;
        }
        for(int i=0;i<8;++i)h[i]+=s[i];
    }
    for(uint32_t v:h)for(int i=3;i>=0;--i)b+=char(v>>(8*i));
    std::ofstream out(file,std::ios::binary);out.write(b.data(),std::streamsize(b.size()));return bool(out);
}
// What maxMissingTests needs of the counting, the region and the filling, one by one
static void missingBinTests(){
    const float nan=std::numeric_limits<float>::quiet_NaN(),inf=std::numeric_limits<float>::infinity();
    std::string err;
    {
        MissingBins m;const float full[]={1,2,3,4},first[]={nan,2,3,4},last[]={1,2,inf,-inf},none[]={nan,nan,nan,nan};
        m.add(full,4);m.add(full,4);const bool lazy=m.pixels.empty();m.add(first,4);m.add(none,4);m.add(last,4);m.add(last,4);
        check("Missing bins: counted at each pixel, those empty at every pixel apart",lazy&&m.bins==6&&m.empty==1&&m.pixels==std::vector<int>{1,0,2,2});
    }
    {
        // 7 bins of 5 pixels: between two bins, over three, at both ends, one value alone, none
        const float g=nan;
        std::vector<float> v={0,g,g,g,g, 2,g,g,g,g, g,1,g,g,g, 6,g,8,g,g, 8,g,9,g,g, 10,5,g,7,g, 12,6,g,g,g};
        const std::vector<float> want={0,1,8,7,g, 2,1,8,7,g, 4,1,8,7,g, 6,7/3.f,8,7,g, 8,11/3.f,9,7,g, 10,5,9,7,g, 12,6,9,7,g};
        interpolateMissingBins(v,7,1,5);bool ok=v.size()==want.size();
        for(size_t i=0;ok&&i<v.size();++i)ok=core::finiteBits(want[i])?closeEnough(v[i],want[i]):!core::finiteBits(v[i]);
        // Wider than a tile, every pixel its own gap: a drift comes back as it was
        const int nb=40,W=70,H=61;std::vector<float> a(size_t(nb)*W*H);
        for(int t=0;t<nb;++t)for(int i=0;i<W*H;++i)a[size_t(t)*W*H+i]=float(100+i%17+t*(i%5));
        auto b=a;for(int t=0;t<nb;++t)for(int i=0;i<W*H;++i)if(t>0&&t<nb-1&&(t+i)%7<3)b[size_t(t)*W*H+i]=nan;
        interpolateMissingBins(b,nb,H,W);double worst=0;for(size_t i=0;i<a.size();++i)worst=std::max(worst,double(std::abs(a[i]-b[i])));
        check("Missing bins: filled along time, a pixel with no value left as it is",ok&&worst<1e-4,std::to_string(worst));
    }
    DetectOptions o;o.method=DetectMethod::NeoSomaResidualCnn;MaxRegionUse use;
    const auto whole=[](int H,int W){DetectRegion r;r.y1=H;r.x1=W;return r;};
    {
        // 75 % of 40 bins is 30: a pixel with 30 stays, one with 29 goes. The empty bins count too.
        const int W=120,H=110;
        const auto edge=[&](int missing,int empty){
            MissingBins m;m.bins=40;m.empty=empty;m.pixels.assign(size_t(W)*H,0);
            for(int y=0;y<H;++y)m.pixels[size_t(y)*W+W-1]=missing;
            auto r=whole(H,W);return maxDetectRegion(m,H,W,o,r,use,err)?r.x1:-1;
        };
        const int a=edge(10,0);const bool filled=use.missing&&use.interpolated==size_t(H)&&use.leftOut==std::array<int,4>{};
        const int b=edge(11,0);const bool cut=use.leftOut==std::array<int,4>{0,0,0,1}&&use.interpolated==0;
        const int c=edge(8,2);const bool gaps=use.empty==2&&use.interpolated==size_t(W)*H;
        const int d=edge(9,2),e=edge(0,8);const bool enough=e==W;const int f=edge(0,9);const bool few=err.find("31 of 40")!=std::string::npos;
        auto r=whole(H,W);MissingBins finite;finite.bins=40;const bool same=maxDetectRegion(finite,H,W,o,r,use,err)&&!use.missing&&r.y1==H&&r.x1==W&&r.fraction==1;
        // A gap outside the region is not its own
        MissingBins outside;outside.bins=40;outside.pixels.assign(size_t(W)*H,0);outside.pixels[0]=40;
        r=whole(H,W);r.y0=1;const bool apart=maxDetectRegion(outside,H,W,o,r,use,err)&&!use.missing&&r.y0==1;
        check("Missing bins: 75 % of them needed, nothing done without one",a==W&&filled&&b==W-1&&cut&&c==W&&gaps&&d==W-1&&enough&&f==-1&&few&&same&&apart,err);
    }
    {
        // Against every rectangle: gaps here and there near the edges
        const int W=112,H=106;std::mt19937 rng(5);bool ok=true;std::string why;int found=0;
        for(int n=0;n<60&&ok;++n){
            MissingBins m;m.bins=40;m.pixels.assign(size_t(W)*H,0);
            const int reach=2+n%9;  // px from the edge
            for(int k=0;k<4+3*(n%7);++k){
                int y=int(rng()%H),x=int(rng()%W);
                (rng()%2?y=(rng()%2?H-1-y%reach:y%reach):x=(rng()%2?W-1-x%reach:x%reach));
                m.pixels[size_t(y)*W+x]=8+int(rng()%8);  // (10 at most stay)
            }
            std::vector<int> sum(size_t(H+1)*(W+1));
            for(int y=0;y<H;++y)for(int x=0;x<W;++x)sum[size_t(y+1)*(W+1)+x+1]=(m.pixels[size_t(y)*W+x]>10)+sum[size_t(y)*(W+1)+x+1]+sum[size_t(y+1)*(W+1)+x]-sum[size_t(y)*(W+1)+x];
            const auto bad=[&](int y0,int y1,int x0,int x1){return sum[size_t(y1)*(W+1)+x1]-sum[size_t(y0)*(W+1)+x1]-sum[size_t(y1)*(W+1)+x0]+sum[size_t(y0)*(W+1)+x0];};
            int best=0;
            for(int y0=0;y0+96<=H;++y0)for(int y1=y0+96;y1<=H;++y1)for(int x0=0;x0+96<=W;++x0)for(int x1=x0+96;x1<=W;++x1)
                if((y1-y0)*(x1-x0)>best&&!bad(y0,y1,x0,x1))best=(y1-y0)*(x1-x0);
            auto r=whole(H,W);const bool got=maxDetectRegion(m,H,W,o,r,use,err);
            const int area=got?(r.y1-r.y0)*(r.x1-r.x0):0;found+=got;
            ok=area==best&&(!got||(!bad(r.y0,r.y1,r.x0,r.x1)&&use.leftOut==std::array<int,4>{r.y0,H-r.y1,r.x0,W-r.x1}&&std::abs(r.fraction-double(area)/(W*H))<1e-12));
            if(!ok)why=std::to_string(n)+": "+std::to_string(area)+" of "+std::to_string(best)+" "+err;
        }
        check("Missing bins: the largest region of 96 x 96 px or more, against every rectangle",ok&&found>5&&found<55,why+std::to_string(found)+" of 60");
    }
    {
        // The area's mask goes with the region
        const int W=130,H=120;MissingBins m;m.bins=40;m.pixels.assign(size_t(W)*H,0);
        for(int y=0;y<H;++y)for(int x=0;x<W;++x)if(y<3||x>=W-10)m.pixels[size_t(y)*W+x]=40;
        const auto masked=[&](std::function<bool(int,int)> in,DetectRegion& r){
            auto v=std::make_shared<std::vector<uint8_t>>(size_t(W)*H);for(int y=0;y<H;++y)for(int x=0;x<W;++x)(*v)[size_t(y)*W+x]=in(y,x);
            r=whole(H,W);r.mask=v;return maxDetectRegion(m,H,W,o,r,use,err);
        };
        DetectRegion a,b,c;
        const bool part=masked([](int y,int x){return y>=x;},a)&&a.y0==3&&a.x1==W-10&&a.mask&&a.mask->size()==size_t(117*120)&&(*a.mask)[3]==1&&(*a.mask)[4]==0&&(*a.mask)[120+4]==1;
        size_t count=0;if(part)for(uint8_t v:*a.mask)count+=v;
        const bool all=masked([](int y,int x){return y>=3&&x<W-10;},b)&&!b.mask&&std::abs(b.fraction-117.*120/(W*H))<1e-12;
        const bool nothing=!masked([](int y,int){return y<3;},c)&&err.find("no pixel")!=std::string::npos;
        check("Missing bins: the area cut with the region",part&&std::abs(a.fraction-double(count)/(W*H))<1e-12&&all&&nothing,err);
        // The diameter matched to 14 px (x 0.857) needs 112 px
        o.cnnMatchDiameter=true;o.diameter[0]=o.diameter[1]=14;auto r=whole(H,W);const bool wide=maxDetectRegion(m,H,W,o,r,use,err);
        r=whole(H,W);r.y1=111;const bool low=!maxDetectRegion(MissingBins{},H,W,o,r,use,err)&&err.find("needs 112 x 112 px")!=std::string::npos;
        check("Missing bins: longer sides with the diameter matched",wide&&low,err);
    }
}
// neoSoma CNN 1.0 Max on frames that the blocks of a nonrigid correction, or the day alignment, moved further than the
// margins: at the image's edge a pixel can then have no value in a one-second bin, or in none of them.
static void maxMissingTests(const fs::path& dir){
    fs::create_directories(dir);
    constexpr int W=136,H=112,T=80;  // 2 frames/s: 40 bins
    std::string err,report;const std::atomic<bool> no{false};
    const auto weights=dir/"max-test.n2pm";
    if(!maxTestWeights(weights))return check("Max, missing bins: weights",false);
    // Two spots on a static texture, as day 1 or `moved` px to the right on another day
    const auto fixture=[&](const char* name,int texture,int moved,std::vector<Member>& ms){
        core::PlainTiffWriter w;core::PlainTiffWriter::Layout l;l.width=W;l.height=H;l.frames=T;
        const auto file=dir/name;
        if(!w.open(file,l,err))return false;
        std::mt19937 rng(31);std::vector<int> scene(size_t(H)*(W+64));
        for(int& v:scene)v=300+(texture?int(rng()%unsigned(2*texture+1))-texture:0);
        for(int y:{0,1})for(int x:{0,1})scene[size_t(34+y)*(W+64)+32+52+x]=scene[size_t(76+y)*(W+64)+32+80+x]=900;
        std::vector<uint16_t> a(size_t(W)*H);
        for(int t=0;t<T;++t){
            for(int y=0;y<H;++y)for(int x=0;x<W;++x)a[size_t(y)*W+x]=uint16_t(scene[size_t(y)*(W+64)+32+x-moved]+(t%2?3:-3)+t/20);
            if(!w.writePage(w.pageIndex(0,0,t),a.data(),err))return false;
        }
        return w.close(1,err)&&openSession({file},1,ms,err);
    };
    std::vector<Member> ms,day1,day2;
    if(!fixture("spots.tif",0,0,ms)||!fixture("day1.tif",25,0,day1)||!fixture("day2.tif",25,9,day2))return check("Max, missing bins: fixture",false,err);
    // The blocks' shifts of frame t at block (x, y); the rigid ones reach 2 px along x (Auto's margins: 0 / 0 / 2 / 2)
    const auto grid=core::motion::blockGrid(W,H,32);
    const int bx=int(grid.cx.size()),by=int(grid.cy.size());
    const auto table=[&](const char* name,std::function<void(int,int,int,float&,float&)> shift){
        MotionTable m;m.T=T;m.Z=1;m.opt.nonrigid=true;m.opt.block=32;
        PlaneMotion p;p.width=W;p.height=H;p.bx=bx;p.by=by;p.block=p.blockH=grid.block;p.cx=grid.cx;p.cy=grid.cy;p.frames.resize(T);
        for(int t=0;t<T;++t){
            auto& f=p.frames[size_t(t)];f.ok=true;f.rigid[0]=t==4?2.f:0.f;f.dx.assign(size_t(bx)*by,0.f);f.dy=f.dx;
            for(int y=0;y<by;++y)for(int x=0;x<bx;++x)shift(t,x,y,f.dx[size_t(y)*bx+x],f.dy[size_t(y)*bx+x]);
        }
        p.prepareInterpolation(T,1,false);m.planes.push_back(p);
        const auto file=dir/name;std::string why;
        check("Max, missing bins: motion table",m.save(file,why,true,motionRecordingFingerprint(*ms.front().r)),why);return file;
    };
    const auto still=table("still.json",[](int,int,int,float&,float&){});
    const auto onceTop=table("once-top.json",[&](int t,int,int y,float&,float& dy){if(y==0&&t/2==10)dy=-6;});
    const auto onceCorner=table("once-corner.json",[&](int t,int x,int y,float& dx,float& dy){if(x==bx-1&&y==by-1&&t/2==39)dx=dy=1;});
    const auto both=table("both.json",[&](int t,int x,int y,float& dx,float& dy){if(y==0&&t/2==10)dy=-6;if(x==bx-1&&t%8<4)dx=5;});
    const auto right=table("right.json",[&](int t,int x,int,float& dx,float&){if(x==bx-1&&t%8<4)dx=5;});
    const auto left=table("left.json",[&](int t,int x,int,float& dx,float&){if(x==0&&t%8<4)dx=-5;});
    const auto wide=table("wide.json",[&](int,int,int,float& dx,float&){dx=30;});
    const auto most=table("most.json",[&](int,int,int,float& dx,float&){dx=50;});
    const auto dayFile=[&](const char* name,double x,double y){
        AlignTable t;PlaneAlign p;p.r.W=W;p.r.H=H;p.r.types=1;p.r.affine[2]=x;p.r.affine[5]=y;p.map=core::dayalign::makeMap(p.r);t.planes.push_back(p);
        const auto file=dir/name;std::string why;check("Max, missing bins: alignment table",t.save(file,why),why);return file;
    };
    const auto day=dayFile("day.json",7,-4);  // rows 0-3 and the last 7 columns come from outside that day's image
    const auto between=dayFile("between.json",7.5,-4.5);  // one more row and column only partly inside it
    const auto apart=dayFile("apart.json",W+10,0);

    struct Settings{
        fs::path motion;bool automatic=true;std::array<int,4> margin{};bool match=false;double diameter=12;
        fs::path align,reference;DetectArea area;DetectMethod method=DetectMethod::NeoSomaResidualCnn;
        int gapFrom=T,gapTo=T;  // the frames taken away
        bool keep=false,binary=false,room=true;  // --keep-binned, --data-bin; the temporary folder has room for the bins
        // The window's registered frames: called at each read, with their number so far and the planes read
        std::function<void(int,const std::vector<int>&)> onRead;const std::atomic<bool>* cancel=nullptr;
    };
    BinningTestHooks noRoom;noRoom.tempBytes=0;
    const auto detection=[&](const Settings& s){
        DetectOptions d;d.method=s.method;d.diameter[0]=d.diameter[1]=s.diameter;d.cnnMatchDiameter=s.match;
        if(s.method==DetectMethod::NeoSomaResidualCnn)d.cnnWeights=weights.u8string(),d.cnnDevice=CnnDevice::Cpu;
        return d;
    };
    const auto options=[&](const Settings& s){
        RunOptions o;o.fs=2;o.threads=0;o.motion=s.motion.empty()?RunOptions::kNone:RunOptions::kFile;o.mcFile=s.motion;
        o.marginAuto=s.automatic;std::copy(s.margin.begin(),s.margin.end(),o.margin);o.detect=detection(s);o.detectArea=s.area;
        o.preprocessing.alignFile=s.align;o.preprocessing.alignReference=s.reference;
        o.keepBinned=s.keep;o.dataBin=s.binary;if(!s.room)o.binningTestHooks=&noRoom;
        return o;
    };
    const auto run=[&](bool window,const Settings& s,const fs::path& out,std::vector<Member>* session=nullptr){
        const auto& stop=s.cancel?*s.cancel:no;
        auto members=session?*session:ms;err.clear();report.clear();
        const bool aligned=!s.align.empty()||!s.reference.empty();
        if(!window){
            const auto o=options(s);
            auto& pages=members.front().r->pagePtr;const auto all=pages;
            for(int t=s.gapFrom;t<s.gapTo;++t)pages[size_t(t)]=nullptr;
            std::vector<PlaneOutput> result;const bool ok=runPipeline(members,o,out,result,report,err,no);
            pages=all;return ok;
        }
        ::s2p::RunOptions o;o.fs=2;o.threads=0;o.marginAuto=s.automatic;std::copy(s.margin.begin(),s.margin.end(),o.margin);
        o.detect=detection(s);o.detectArea=s.area;o.keepBinned=s.keep;o.writeBin=s.binary;
        if(!s.room)o.binningTestHooks=&noRoom;
        ::s2p::Source src;std::vector<::s2p::PlaneResult> planes;
        if(aligned){  // the window hands an aligned run to the raw route
            src.rawMembers=std::make_shared<const std::vector<Member>>(members);src.fs=2;src.T=T;
            o.preprocessing.alignFile=s.align;o.preprocessing.alignReference=s.reference;
            if(!s.motion.empty())o.rawMotion=::s2p::RunOptions::RawMotion::File,o.preprocessing.motionFile=s.motion;
            else o.rawMotion=::s2p::RunOptions::RawMotion::None;
            return ::s2p::run(src,o,out,planes,report,err,no);
        }
        s2pview::Motion mc;mc.mode=s.motion.empty()?s2pview::Motion::kNone:s2pview::Motion::kFile;mc.file=s.motion;
        if(!s2pview::prepare(members.front().file,mc,src,report,err,no,nullptr))return false;
        if(s.gapFrom<s.gapTo){
            auto frame=src.frame;auto more=src.frameEx;const int a=s.gapFrom,b=s.gapTo;
            if(frame)src.frame=[=](int t,const std::vector<int>& k,const std::vector<float*>& v){return (t<a||t>=b)&&frame(t,k,v);};
            if(more)src.frameEx=[=](int t,const std::vector<int>& k,const std::vector<float*>& v,const std::vector<std::vector<uint64_t>*>& m,bool e){return (t<a||t>=b)&&more(t,k,v,m,e);};
        }
        std::atomic<int> reads{0};
        if(s.onRead){
            auto frame=src.frame;auto more=src.frameEx;
            if(frame)src.frame=[&,frame](int t,const std::vector<int>& k,const std::vector<float*>& v){s.onRead(++reads,k);return frame(t,k,v);};
            if(more)src.frameEx=[&,more](int t,const std::vector<int>& k,const std::vector<float*>& v,const std::vector<std::vector<uint64_t>*>& m,bool e){s.onRead(++reads,k);return more(t,k,v,m,e);};
        }
        return ::s2p::run(src,o,out,planes,report,err,stop);
    };
    const auto read=[](const fs::path& p){std::ifstream in(ioPath(p),std::ios::binary);const auto j=json::parse(in,nullptr,false);return j.is_discarded()?json::object():j;};
    // The ROIs' boxes in the image, in order: y0, y1, x0, x1 (inclusive)
    const auto boxes=[&](const fs::path& out){
        std::vector<std::array<int,4>> r;const auto stat=read(out/"plane0/stat.json");
        for(const auto& s:stat){
            const auto y=s.at("ypix").get<std::vector<int>>(),x=s.at("xpix").get<std::vector<int>>();
            r.push_back({*std::min_element(y.begin(),y.end()),*std::max_element(y.begin(),y.end()),*std::min_element(x.begin(),x.end()),*std::max_element(x.begin(),x.end())});
        }
        std::sort(r.begin(),r.end());return r;
    };
    // Exactly the two spots at their place in the image, within `off` px, and nothing at the edges
    const auto spots=[&](const fs::path& out,int off,int half,int dy,int dx){
        const auto b=boxes(out);if(b.size()!=2)return false;
        const int at[2][2]={{34+dy,52+dx},{76+dy,80+dx}};bool ok=true;
        for(int i=0;i<2;++i)for(int k=0;k<4;++k){
            const int want=at[i][k/2]+(k%2?half:1-half);
            ok=ok&&std::abs(b[size_t(i)][size_t(k)]-want)<=off;
        }
        return ok;
    };
    const auto files=[&](const fs::path& root){
        std::map<std::string,std::string> r;std::error_code ec;
        for(const auto& e:fs::recursive_directory_iterator(root,ec))if(e.is_regular_file())r[e.path().lexically_relative(root).generic_u8string()]=bytes(e.path());
        return r;
    };
    const auto say=[&](const json& ops,const fs::path& out){
        std::string s=err+" region "+ops.value("detect_region",json()).dump()+" missing "+ops.value("detect_missing",json()).dump()+" ROIs";
        for(const auto& b:boxes(out))s+=" ["+std::to_string(b[0])+" "+std::to_string(b[1])+" "+std::to_string(b[2])+" "+std::to_string(b[3])+"]";
        return s;
    };
    const auto region=[](const json& ops){return ops.value("detect_region",std::vector<int>());};
    using Box=std::vector<int>;
    {
        // Two channels; in the second run one of them has too few frames: neither one's earlier result is touched
        core::PlainTiffWriter w;core::PlainTiffWriter::Layout l;l.width=W;l.height=H;l.frames=T;l.channels=2;
        const auto file=dir/"two.tif",out=dir/"two";std::vector<uint16_t> a(size_t(W)*H,300);std::vector<Member> two;
        for(int y:{34,35})for(int x:{52,53})a[size_t(y)*W+x]=900;
        bool ok=w.open(file,l,err);
        for(int t=0;t<T;++t)for(int c=0;c<2;++c)ok=ok&&w.writePage(w.pageIndex(c,0,t),a.data(),err);
        ok=ok&&w.close(1,err)&&openSession({file},1,two,err);
        RunOptions o;o.fs=2;o.threads=0;o.motion=RunOptions::kNone;o.detect.method=DetectMethod::NeoSomaResidualCnn;
        o.detect.cnnWeights=weights.u8string();o.detect.cnnDevice=CnnDevice::Cpu;o.keepBinned=true;std::vector<PlaneOutput> result;
        ok=ok&&runPipeline(two,o,out,result,report,err,no)&&result.size()==2&&result[0].rois==1&&result[1].rois==1;
        const auto before0=files(out/"plane0"),before1=files(out/"plane1");
        ok=ok&&before0.count("binned.npy")&&before1.count("binned.npy");
        if(ok)for(int t=0;t<24;++t)two.front().r->pagePtr[size_t(t)*2+1]=nullptr;
        for(bool keep:{true,false})for(const BinningTestHooks* room:{static_cast<const BinningTestHooks*>(nullptr),static_cast<const BinningTestHooks*>(&noRoom)}){
            o.keepBinned=keep;o.binningTestHooks=room;err.clear();
            const bool refused=ok&&!runPipeline(two,o,out,result,report,err,no)&&err.find("28 of 40")!=std::string::npos;
            check((std::string("Max, one plane of two refused: both earlier results and their bins kept")+(keep?", --keep-binned":"")+(room?", no room in TEMP":"")).c_str(),
                refused&&before0.size()>10&&before0==files(out/"plane0")&&before1==files(out/"plane1"),err);
        }
    }
    {
        // binned.npy and the ops.json beside it are of one run (plane.detect() reads both), however a run ends
        const auto base=dir/"bins",temp=base/"temp";fs::create_directories(temp);
#ifdef _WIN32
        TestTempEnv env(temp);
#endif
        std::vector<std::string> bad;
        const auto expect=[&](bool ok,const std::string& what){if(!ok)bad.push_back(what+" ("+err+")");};
        const auto done=[&](const char* what){
            std::string s;for(const auto& b:bad)s+="\n        "+b;
            check(what,bad.empty(),s);bad.clear();
        };
        const auto differ=[&](const std::map<std::string,std::string>& a,const std::map<std::string,std::string>& b){
            std::string s;for(const auto& f:a)if(!b.count(f.first))s+=" -"+f.first;else if(b.at(f.first)!=f.second)s+=" *"+f.first;
            for(const auto& f:b)if(!a.count(f.first))s+=" +"+f.first;return s;
        };
        const auto bins=[&](const fs::path& out){return bytes(out/"plane0/binned.npy")+bytes(out/"plane0/ops.json");};
        const auto own=[&](const fs::path& out){  // a file left of a run's own
            for(const auto& f:files(out))if(f.first.find(".neo2p")!=std::string::npos||f.first.find(".new")!=std::string::npos)return true;
            return false;
        };
        const auto copy=[&](const fs::path& from,const fs::path& to){fs::create_directories(to);fs::copy(from,to,fs::copy_options::recursive);};
        Settings earlier{still},next{{},false},stops{most};next.align=day;
        for(bool keep:{false,true}){
            auto s=earlier;s.keep=keep;expect(run(false,s,base/(keep?"kept":"plain")),"an earlier run");
            s=next;s.keep=keep;expect(run(false,s,base/(keep?"next-kept":"next-plain")),"the next run alone");
        }
        {auto s=earlier;s.keep=s.binary=true;expect(run(false,s,base/"binary"),"an earlier run with data.bin");}
        const auto want=files(base/"next-kept/plane0"),plain=files(base/"next-plain/plane0");
        expect(files(base/"kept/plane0").count("binned.npy")&&want.count("binned.npy")&&!plain.count("binned.npy")&&!own(base)&&
            files(base/"kept/plane0").at("binned.npy")!=want.at("binned.npy")&&files(base/"binary/plane0").count("data.bin"),"the runs to compare with");
        done("Kept bins: only with --keep-binned");
        const auto name=[](bool window,bool room,const char* before,bool keep,bool binary=false){
            return std::string(window?"window, ":"")+(room?"":"no room in TEMP, ")+"over "+before+(keep?", --keep-binned":"")+(binary?", --data-bin":"");
        };
        for(bool window:{false,true})for(bool room:{true,false})for(const char* before:{"plain","kept","binary"})for(bool keep:{false,true})for(bool binary:{false,true}){
            const auto what=name(window,room,before,keep,binary);const auto out=base/"refused";
            fs::remove_all(out);copy(base/before,out);const auto was=files(out/"plane0");
            auto s=stops;s.keep=keep;s.room=room;s.binary=binary;
            const bool ran=run(window,s,out);const auto changed=differ(was,files(out/"plane0"));
            expect(!ran&&err.find("needs 96 x 96 px")!=std::string::npos&&changed.empty()&&!fs::exists(out/"plane0.before-run"),what+":"+changed);
        }
        done("Kept bins: a run refused after the pass leaves the earlier ones, and none of its own");
        for(bool window:{false,true})for(bool room:{true,false})for(const char* before:{"plain","kept"})for(bool keep:{false,true}){
            if(window&&(!room||std::string(before)=="plain"))continue;
            const auto what=name(window,room,before,keep);const auto out=base/"over";
            fs::remove_all(out);copy(base/before,out);
            auto s=next;s.keep=keep;s.room=room;
            const bool ran=run(window,s,out);const auto now=files(out/"plane0");const auto& expected=keep?want:plain;
            std::string changed;for(const auto& f:expected)if(!now.count(f.first))changed+=" -"+f.first;
            for(const auto& f:now)if(!expected.count(f.first))changed+=" +"+f.first;
            for(const char* f:{"binned.npy","F.npy","stat.json"})if(expected.count(f)&&now.count(f)&&now.at(f)!=expected.at(f))changed+=std::string(" *")+f;
            expect(ran&&changed.empty()&&region(read(out/"plane0/ops.json"))==std::vector<int>{4,H,0,W-7},what+":"+changed);
        }
        done("Kept bins: a run that ends has its own with --keep-binned, none without");
        for(const std::string stage:{"Reading (binning)","Detection and traces"})for(bool room:{true,false})for(bool keep:{false,true}){
            const auto what="canceled at "+stage+", "+name(false,room,"kept",keep);const auto out=base/"canceled";
            fs::remove_all(out);copy(base/"kept",out);const auto was=bins(out);
            auto s=next;s.keep=keep;s.room=room;auto o=options(s);
            std::atomic<bool> cancel{false};std::vector<PlaneOutput> result;err.clear();
            o.stage=[&](const std::string& now,int,int){if(now.rfind(stage,0)==0)cancel=true;};
            expect(!runPipeline(ms,o,out,result,report,err,cancel)&&cancel,what+": not canceled");
            expect(bins(out)==was&&!own(out),what+":"+differ(files(base/"kept/plane0"),files(out/"plane0")));
        }
        done("Kept bins: a canceled run leaves the earlier ones with their ops");
        {
            // Without detection (--no-cells) the bins are kept all the same
            for(bool room:{true,false}){
                const auto out=base/"no-cells";fs::remove_all(out);copy(base/"kept",out);
                auto s=next;s.keep=true;s.room=room;auto o=options(s);o.cells=false;std::vector<PlaneOutput> result;
                expect(runPipeline(ms,o,out,result,report,err,no)&&bytes(out/"plane0/binned.npy")==want.at("binned.npy")&&!own(out),"--no-cells --keep-binned");
            }
            done("Kept bins: --no-cells");
        }
#ifdef _WIN32
        for(const char* locked:{"binned.npy","ops.json"})for(bool room:{true,false})for(bool keep:{false,true}){
            // The bins open in another program as numpy maps them: said before the pass. ops.json: only when it is written.
            const bool early=std::string(locked)=="binned.npy";
            const auto what=std::string(locked)+" open elsewhere, "+name(false,room,"kept",keep);const auto out=base/"locked";
            fs::remove_all(out);copy(base/"kept",out);const auto was=files(out/"plane0");const auto pair=bins(out);
            const HANDLE h=CreateFileW((out/"plane0"/locked).c_str(),GENERIC_READ,early?FILE_SHARE_READ|FILE_SHARE_WRITE:FILE_SHARE_READ,nullptr,OPEN_EXISTING,0,nullptr);
            auto s=next;s.keep=keep;s.room=room;const bool ran=run(false,s,out);CloseHandle(h);
            expect(h!=INVALID_HANDLE_VALUE&&!ran&&err.find(locked)!=std::string::npos&&bins(out)==pair&&!own(out)&&(!early||files(out/"plane0")==was),
                what+":"+differ(was,files(out/"plane0")));
        }
        for(bool room:{true,false})for(bool keep:{false,true}){
            // Opened only while the run detects: the swap itself fails
            const auto what="binned.npy opened during the run, "+name(false,room,"kept",keep);const auto out=base/"locked";
            fs::remove_all(out);copy(base/"kept",out);const auto pair=bins(out);HANDLE h=INVALID_HANDLE_VALUE;
            auto s=next;s.keep=keep;s.room=room;auto o=options(s);std::vector<PlaneOutput> result;err.clear();
            o.stage=[&](const std::string& now,int,int){if(now.rfind("Detection",0)==0)h=CreateFileW((out/"plane0/binned.npy").c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,0,nullptr);};
            const bool ran=runPipeline(ms,o,out,result,report,err,no);CloseHandle(h);
            expect(h!=INVALID_HANDLE_VALUE&&!ran&&err.find("Cannot replace")!=std::string::npos&&err.find("binned.npy")!=std::string::npos&&bins(out)==pair&&!own(out),what);
        }
        done("Kept bins: a file that cannot be replaced leaves the earlier ones with their ops");
#endif
        // The window's run sets an earlier plane folder aside. Where it cannot (one is there already, or a file in the folder
        // is open elsewhere) it writes in the folder as it is: the bins are kept with their ops there too.
        struct Way{const char* name;Settings ends,stops;const char* why;};
        Settings outOfView{{},false};outOfView.align=apart;
        const Way ways[]={{"registered frames",{both},stops,"needs 96 x 96 px"},{"raw frames",next,outOfView,"0 of 40"}};  // (raw: runPipeline)
        const auto occupy=[&](const fs::path& out){fs::create_directories(out/"plane0.before-run");for(const char* f:{"ops.json","binned.npy"})std::ofstream(out/"plane0.before-run"/f)<<"set aside before: "<<f;};
        // (runPipeline begins the report anew, without the line about the folder)
        const auto inPlace=[&]{return report.find("plane0 as it is")!=std::string::npos||report.find("writes in it as it is")!=std::string::npos;};
        const auto fixed=[&](const fs::path& out){std::error_code e;fs::rename(out/"plane0",out/"plane0.before-run",e);return bool(e);};
#ifdef _WIN32
        const auto open=[&](const fs::path& f,DWORD share){return CreateFileW(f.c_str(),GENERIC_READ,share,nullptr,OPEN_EXISTING,0,nullptr);};
        const DWORD others=FILE_SHARE_READ|FILE_SHARE_WRITE;
#endif
        for(const auto& way:ways){
            std::map<std::string,std::string> fresh[2];
            for(bool keep:{false,true}){
                auto s=way.ends;s.keep=keep;const auto out=base/(std::string("fresh-")+way.name+(keep?"-kept":""));
                expect(run(true,s,out)&&!inPlace(),std::string(way.name)+", a new folder");fresh[keep]=files(out/"plane0");
                expect(read(out/"plane0/ops.json").value("rois",0)==2,std::string(way.name)+": the ROIs");
            }
            expect(fresh[1].count("binned.npy")&&!fresh[0].count("binned.npy")&&fresh[1].at("binned.npy")!=files(base/"kept/plane0").at("binned.npy"),"the runs to compare with");
            if(&way==ways){  // the folder set aside as usual, the bins made in the new one
                auto s=way.ends;s.room=false;const auto out=base/"set-aside";copy(base/"kept",out);
                const bool ran=run(true,s,out);const auto now=files(out/"plane0");
                expect(ran&&!inPlace()&&now.size()==fresh[0].size()&&now.at("F.npy")==fresh[0].at("F.npy")&&now.at("stat.json")==fresh[0].at("stat.json")&&
                    !fs::exists(out/"plane0.before-run"),"a folder that can be set aside, no room in TEMP");
            }
            for(const std::string cause:{"a folder set aside before","a file open elsewhere"})for(bool room:{true,false})for(const char* before:{"plain","kept"})for(bool keep:{false,true}){
                if(keep&&!room)continue;  // (the bins kept never go to the temporary folder)
                if(cause=="a file open elsewhere"&&std::string(before)=="plain")continue;
#ifndef _WIN32
                if(cause=="a file open elsewhere")continue;
#endif
                for(const std::string end:{"refused","canceled at the first frame","canceled at the traces","done"}){
                    const bool raw=!way.ends.align.empty(),canceled=end.rfind("canceled",0)==0;
                    if(raw&&canceled)continue;  // (runPipeline's: above)
                    const bool aside=cause=="a folder set aside before",kept=std::string(before)=="kept";
                    if((end=="done"||end=="canceled at the traces")&&((!aside&&(keep||!room))||(!room&&!kept)||(raw&&(!aside||!room||!kept))))continue;  // (the detection takes the time)
                    const auto what=std::string(way.name)+", "+cause+", "+end+", "+name(true,room,before,keep);const auto out=base/"in-place";
                    fs::remove_all(out);copy(base/before,out);std::ofstream(out/"plane0/notes.txt")<<"the user's";
                    if(aside)occupy(out);
                    const auto was=files(out/"plane0"),set=files(out/"plane0.before-run");const auto pair=bins(out);
                    std::atomic<bool> cancel{false};
                    auto s=end=="refused"?way.stops:way.ends;s.keep=keep;s.room=room;
                    if(canceled)s.cancel=&cancel,s.onRead=[&](int n,const std::vector<int>&){if(n>(end=="canceled at the traces"?T:0))cancel=true;};
#ifdef _WIN32
                    const HANDLE h=aside?nullptr:open(out/"plane0/notes.txt",others);
#endif
                    const bool stays=fixed(out),ran=run(true,s,out),said=raw||inPlace();
#ifdef _WIN32
                    if(!aside)CloseHandle(h);
#endif
                    const auto now=files(out/"plane0");
                    bool ok=stays&&said&&!own(out)&&files(out/"plane0.before-run")==set&&now.count("notes.txt")&&now.at("notes.txt")==was.at("notes.txt");
                    if(end=="done"){
                        ok=ok&&ran&&now.count("binned.npy")==size_t(keep)&&(!keep||now.at("binned.npy")==fresh[1].at("binned.npy"))&&now.size()==fresh[keep].size()+1;
                        for(const char* f:{"F.npy","Fneu.npy","spks.npy","stat.json","stat.npy","iscell.npy","meanImg.npy","maxImg.npy","Vcorr.npy","max_proj.npy"})ok=ok&&now.at(f)==fresh[keep].at(f);
                        ok=ok&&region(read(out/"plane0/ops.json"))==region(json::parse(fresh[keep].at("ops.json")));
                    }else ok=ok&&!ran&&bins(out)==pair&&now.count("binned.npy")==was.count("binned.npy")&&
                        (end=="refused"?err.find(way.why)!=std::string::npos&&now==was:cancel&&err.find("Canceled")!=std::string::npos)&&
                        (end!="canceled at the first frame"||now==was)&&(end!="canceled at the traces"||now.at("meanImg.npy")!=was.at("meanImg.npy"));
                    expect(ok,what+":"+differ(was,now));
                }
            }
#ifdef _WIN32
            for(const std::string locked:{"binned.npy","ops.json"})for(bool room:{true,false})for(bool keep:{false,true}){
                if((keep&&!room)||(&way!=ways&&locked=="ops.json"&&!keep))continue;
                const auto what=std::string(way.name)+", "+locked+" open elsewhere, "+name(true,room,"kept",keep);const auto out=base/"in-place";
                fs::remove_all(out);copy(base/"kept",out);const auto was=files(out/"plane0");const auto pair=bins(out);
                const HANDLE h=open(out/"plane0"/locked,locked=="ops.json"?FILE_SHARE_READ:others);
                auto s=way.ends;s.keep=keep;s.room=room;const bool stays=fixed(out),ran=run(true,s,out);CloseHandle(h);
                expect(stays&&!ran&&err.find(locked)!=std::string::npos&&bins(out)==pair&&!own(out)&&(locked!="binned.npy"||files(out/"plane0")==was),what+":"+differ(was,files(out/"plane0")));
            }
#endif
            done((std::string("Kept bins: the window's run in a folder it cannot set aside, ")+way.name).c_str());
        }
#ifdef _WIN32
        for(bool keep:{false,true}){
            const auto what="binned.npy opened at the traces, "+name(true,true,"kept",keep);const auto out=base/"in-place";
            fs::remove_all(out);copy(base/"kept",out);occupy(out);const auto pair=bins(out);HANDLE h=nullptr;
            std::mutex once;auto s=ways[0].ends;s.keep=keep;
            s.onRead=[&](int n,const std::vector<int>&){std::lock_guard<std::mutex> l(once);if(n>T&&!h)h=open(out/"plane0/binned.npy",FILE_SHARE_READ);};
            const bool ran=run(true,s,out);const bool opened=h&&h!=INVALID_HANDLE_VALUE;if(opened)CloseHandle(h);
            expect(opened&&!ran&&err.find("Cannot replace")!=std::string::npos&&bins(out)==pair&&!own(out),what);
        }
        done("Kept bins: the window's run whose swap fails");
#endif
        {
            // Two planes in folders that cannot be set aside, stopped in the second one's traces: each has a pair of one run
            const auto record=[&](const char* name,int level,std::vector<Member>& m){
                core::PlainTiffWriter w;core::PlainTiffWriter::Layout l;l.width=W;l.height=H;l.frames=T;l.channels=2;
                std::vector<uint16_t> a(size_t(W)*H,uint16_t(level));for(int y:{34,35})for(int x:{52,53})a[size_t(y)*W+x]=900;
                bool ok=w.open(dir/name,l,err);for(int t=0;t<T;++t)for(int c=0;c<2;++c)ok=ok&&w.writePage(w.pageIndex(c,0,t),a.data(),err);
                return ok&&w.close(1,err)&&openSession({dir/name},1,m,err);
            };
            std::vector<Member> one,other;const auto out=base/"two";
            Settings s{{},false};s.keep=true;
            expect(record("two-a.tif",300,one)&&record("two-b.tif",310,other)&&run(true,s,out,&one),"two planes");
            for(int k:{0,1})fs::create_directories(out/("plane"+std::to_string(k)+".before-run"));
            const auto pair=[&](int k){const auto p=out/("plane"+std::to_string(k));return bytes(p/"binned.npy")+bytes(p/"ops.json");};
            const auto level=[&](int k){std::vector<int64_t> n;std::vector<float> v;return readNpyAs(out/("plane"+std::to_string(k))/"binned.npy","<f4",n,v)?v.front():0.f;};
            const auto id=[&](int k){return read(out/("plane"+std::to_string(k))/"ops.json").value("run_id",std::string());};
            const auto second=pair(1),earlier=id(0);std::atomic<bool> cancel{false};s.cancel=&cancel;
            s.onRead=[&](int n,const std::vector<int>& k){if(n>T&&k==std::vector<int>{1})cancel=true;};
            const bool ran=run(true,s,out,&other);
            expect(!ran&&cancel&&inPlace()&&level(0)==310&&!id(0).empty()&&id(0)!=earlier&&
                pair(1)==second&&level(1)==300&&!own(out),"canceled in the second plane");
            done("Kept bins: the window's run in two folders, each pair of one run");
        }
        check("Kept bins: nothing left in the temporary folder",fs::is_empty(temp));
    }
    for(bool window:{false,true}){
        const std::string by=window?" (window)":" (command line)";
        const auto name=[&](const std::string& s){return "Max, "+s+by;};
        const auto base=dir/(window?"window":"cli");
        const auto test=[&](const std::string& what,const Settings& s,const Box& expected,int off,json left,int filled=0,int half=15,int dy=0,int dx=0){
            static int n=0;const auto out=base/std::to_string(n++);
            const bool ran=run(window,s,out);const auto ops=read(out/"plane0/ops.json");
            const auto missing=ops.value("detect_missing",json::object());
            const auto leftOut=missing.value("left_out_px",json{0,0,0,0});
            bool ok=ran&&region(ops)==expected&&ops.value("crop",Box())==expected&&ops.value("yrange",Box())==Box{expected[0],expected[1]}&&
                ops.value("xrange",Box())==Box{expected[2],expected[3]}&&ops.value("Lyc",0)==expected[1]-expected[0]&&ops.value("Lxc",0)==expected[3]-expected[2];
            std::vector<int64_t> shape;std::vector<float> v;
            for(const char* f:{"Vcorr.npy","max_proj.npy"})ok=ok&&readNpyAs(out/"plane0"/f,"<f4",shape,v)&&shape==std::vector<int64_t>{expected[1]-expected[0],expected[3]-expected[2]};
            ok=ok&&readNpyAs(out/"plane0/F.npy","<f4",shape,v)&&shape==std::vector<int64_t>{2,T};
            ok=ok&&spots(out,off,half,dy,dx)&&(left.is_null()?missing.empty():leftOut==left&&missing.value("pixels_interpolated",-1)==filled)&&
                (report.find("one-second bins without a value")==std::string::npos)==left.is_null();
            check(name(what).c_str(),ok,ok?std::string():say(ops,out));
            return out;
        };
        const auto whole=test("no movement: the whole image, nothing said",{still},{0,H,2,W-2},0,nullptr);
        test("blocks beyond Auto, 6 px in one second and 5 px half of the time: filled in, and left out",{both},{0,H,2,W-5},0,json{0,0,0,3},6*(W-7));
        test("the left blocks beyond Auto, the diameter matched to 8 px (x1.5)",{left,true,{},true,8},{0,H,5,W-2},4,json{0,0,3,0},0,10);
        {Settings s{{},false};s.align=day;test("another day 7 / 4 px away, margins 0",s,{4,H,0,W-7},1,json{4,0,0,7},0,15,4,-7);}
        {Settings s{{},false};s.align=between;test("another day 7.5 / 4.5 px away: no edge partly from outside",s,{5,H,0,W-8},2,json{5,0,0,8},0,15,4,-7);}
        {Settings s{onceTop,true,{},true,8};s.align=day;test("another day and the blocks beyond Auto, the diameter matched",s,{4,H,2,W-7},4,json{4,0,0,5},6*(W-9),10,4,-7);}
        {Settings s{onceCorner,false,{3,0,20,2}};s.gapFrom=20;s.gapTo=24;test("two seconds without a frame, margins by hand",s,{3,H-1,20,W-2},1,json{0,0,0,0},(H-4)*(W-22));}
        {
            // A triangle around one of the spots, its tip on the missing columns
            Settings s{right};s.area.polygons={{{.05,.03},{1,.03},{.05,.93}}};
            const auto out=base/"area";const bool ran=run(window,s,out);const auto ops=read(out/"plane0/ops.json");const auto b=boxes(out);
            check(name("an area reaching the missing columns").c_str(),ran&&region(ops).size()==4&&region(ops)[3]==W-5&&b.size()==1&&std::abs(b[0][0]-20)<=1&&std::abs(b[0][2]-38)<=1&&
                ops.value("detect_area_fraction",1.)<.45,say(ops,out));
        }
        // Too little left: said before anything of the earlier result is replaced
        const auto refused=[&](const std::string& what,const Settings& s,const std::vector<std::string>& texts){
            const auto before=files(whole/"plane0");const bool ran=run(window,s,whole);const auto after=files(whole/"plane0");
            bool ok=!ran&&before.size()>10&&before==after;for(const auto& t:texts)ok=ok&&err.find(t)!=std::string::npos;
            std::string changed;for(const auto& f:before)if(!after.count(f.first)||after.at(f.first)!=f.second)changed+=" "+f.first;
            check(name(what).c_str(),ok,err+" changed:"+changed);
        };
        refused("50 px beyond Auto: too narrow, the earlier result kept",{most},{"84 x 112 px","needs 96 x 96 px","motion correction","day alignment"});
        refused("30 px beyond Auto with the diameter matched: too narrow",{wide,true,{},true,14},{"104 x 112 px","needs 112 x 112 px"});
        {Settings s{{},false};s.gapFrom=0;s.gapTo=24;refused("12 of 40 seconds without a frame",s,{"28 of 40 one-second bins","no frame"});}
        {Settings s{{},false};s.align=apart;refused("another day moved out of view",s,{"0 of 40 one-second bins","day alignment moved the whole image out of view"});}
        {
            // The other day measured in the run, against an earlier run's mean image
            Settings first{{},false};first.method=DetectMethod::NeoSoma;const auto reference=base/"day1",out=base/"day2";
            const bool made=run(window,first,reference,&day1);
            Settings s{{},false};s.reference=reference;const bool ran=made&&run(window,s,out,&day2);
            const auto ops=read(out/"plane0/ops.json");const auto r=region(ops);
            check(name("another day measured in the run: 9 px to the right of the first").c_str(),ran&&r.size()==4&&r[0]<=1&&r[1]>=H-1&&r[2]==0&&r[3]>=W-11&&r[3]<=W-9&&spots(out,1,15,0,0),say(ops,out));
        }
        // The others as before: their own ways with a missing bin, the margins alone
        for(auto method:{DetectMethod::Suite2p,DetectMethod::NeoSoma,DetectMethod::NeoSomaCnn}){
            Settings s{right};s.method=method;const auto out=base/("other"+std::to_string(int(method)));
            const bool ran=run(window,s,out);const auto ops=read(out/"plane0/ops.json");
            check(name("another detector: the margins' region, as before").c_str(),ran&&region(ops)==Box{0,H,2,W-2}&&!ops.contains("detect_missing"),say(ops,out));
        }
    }
}
int main(int argc,char** argv){
    if(argc==4&&std::string(argv[1])=="--correlation-bench")return correlationBench(fs::u8path(argv[2]),fs::u8path(argv[3]));
    if(argc==5&&std::string(argv[1])=="--preview-bench")
        return previewBench(fs::u8path(argv[2]),std::string(argv[3])=="on-demand",std::stoi(argv[4]));
    {
        PreviewResult a;a.W=a.H=3;a.frameCount=3;
        a.before.assign(3,std::vector<float>(9));a.after.assign(3,std::vector<float>(9));
        a.beforeInvalid.assign(3,std::vector<uint64_t>(3));a.afterInvalid=a.beforeInvalid;
        for(int t=0;t<3;++t)for(int i=0;i<9;++i){a.before[t][i]=float(-5+2*t+i);a.after[t][i]=float(t+i);}
        for(auto& b:a.beforeInvalid)b[0]=1; // no samples at (0,0)
        a.afterInvalid[1][0]=2; // one missing sample at (1,0)
        const std::atomic<bool> no{false},stopped{true};std::string why;PreviewSeries x;
        check("Max projection handles signed values and observation masks",previewProjection(a,PreviewProjection::Max,x,no,why)&&
            !core::finiteBits(x.before[0])&&x.beforeCount[0]==0&&x.before[1]==0&&x.after[1]==3&&x.afterCount[1]==2,why);
        check("Std projection uses population denominator over observed samples",previewProjection(a,PreviewProjection::Std,x,no,why)&&
            std::abs(x.before[1]-std::sqrt(8.f/3))<1e-5f&&std::abs(x.after[1]-1.f)<1e-5f&&!core::finiteBits(x.before[0]),why);
        check("Circular ROI radius 1 samples five centres, not nine",previewTraces(a,1,1,1,x,no,why,nullptr,true)&&x.beforeCount[0]==5&&x.afterCount[1]==4,why);
        check("Projection cooperatively cancels",!previewProjection(a,PreviewProjection::Std,x,stopped,why),why);
    }

    const fs::path dir=fs::temp_directory_path()/fs::u8path("neo2p_preprocess_test_"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    struct Clean{fs::path p;~Clean(){std::error_code ec;removeRunTree(p,ec);}} clean{dir};
    const std::atomic<bool> no{false};std::string err,report;
    {   // Advanced preprocess -> Signal extraction: the handed-over settings file
        const fs::path a=dir/"rec_a.tif",b=dir/"rec_b.tif",settings=dir/"_cached"/"x_advanced_preprocess_1.json";
        {std::ofstream(a)<<"x";std::ofstream(b)<<"x";}
        const bool none=neo2p::preprocess::readHandoff({a,b})==std::string();
        const bool wrote=neo2p::preprocess::writeHandoff({a,b},settings,err);
        const auto same=neo2p::preprocess::readHandoff({a,b}),other=neo2p::preprocess::readHandoff({a}),swapped=neo2p::preprocess::readHandoff({b,a});
        const std::string mine=same?*same:std::string();
        neo2p::preprocess::removeHandoff({a},mine);           // another session's: left
        neo2p::preprocess::removeHandoff({a,b},"elsewhere");  // another window's settings: left
        const auto kept=neo2p::preprocess::readHandoff({a,b});
        neo2p::preprocess::removeHandoff({a,b},mine);
        check("Handoff: the settings read by the same recordings only, removed by the window that handed them over",none&&wrote&&
              fs::u8path(mine)==normalizedLogicalPath(settings)&&other==std::string()&&swapped==std::string()&&kept&&*kept==mine&&
              neo2p::preprocess::readHandoff({a,b})==std::string(),err);
        neo2p::preprocess::writeHandoff({a},settings,err);neo2p::preprocess::writeHandoff({b},dir/"other.json",err);
        check("Handoff: two recordings of one folder, each its own",neo2p::preprocess::readHandoff({a})==normalizedLogicalPath(settings).u8string()&&
              neo2p::preprocess::readHandoff({b})==normalizedLogicalPath(dir/"other.json").u8string());
        {std::ofstream(neo2p::preprocess::handoffFile({a,b}))<<"{ broken";}
        check("Handoff: an unreadable file not taken for no file",!neo2p::preprocess::readHandoff({a,b}).has_value());
    }
    {
        Options preset;preset.filters.deepcad.enabled=true;preset.filters.scope=FilterScope::None;
        check("Disabled-scope DeepCAD preset follows build policy",validatePreprocessing(preset,false,err)==deepCadAvailableInBuild,err);
    }
#ifdef NEO2P_PUBLIC_BUILD
    {
        DeepCadSettings s;s.enabled=true;
        check("Public build rejects DeepCAD preflight",!validateDeepCadDevice(s,err)&&err.find("laboratory builds")!=std::string::npos,err);
        check("Public build never resolves a DeepCAD child",deepCadExe().empty());
        json info;const auto out=dir/"public-deepcad-output.npy";
        for(bool enabled:{false,true}){
            s.enabled=enabled;err.clear();
            check("Public execution guard rejects before creating output",!deepCadRun(s,dir/"missing.npy",{},"test",dir/"public-cache",out,no,err,info)&&
                err.find("laboratory builds")!=std::string::npos&&!fs::exists(out)&&!fs::exists(dir/"public-cache"),err);
        }
        check("Public build accepts inactive DeepCAD settings",validateDeepCadDevice(s=DeepCadSettings{},err));
    }
#endif
    historyPresetTests(dir);
    offlineMovieTests(dir);
    quickConfigTests(dir);
    historyReviewRegressionTests(dir);
    correlationReplayTests(dir);
    correlationIdentityTests(dir);
    motionMarginTests(dir/"margins");
    missingBinTests();
    maxMissingTests(dir/"max-missing");
#ifdef _WIN32
    {
        auto deep=dir/"deep-temp-bins";
        while(logicalPath(absolutePath(deep)).wstring().size()<217){
            const auto n=logicalPath(absolutePath(deep)).wstring().size();deep/=std::string(std::min<size_t>(24,216-n),'t');
        }
        fs::create_directories(ioPath(deep,64));
        const auto rec=dir/"temp-bin-recording.tif";
        std::vector<Member> members;const bool made=motionFixture(rec,err)&&openSession({rec},1,members,err);
        for(bool corrected:{false,true})for(bool fallback:{false,true}){
            TestTempEnv env(fallback?deep/"not-a-directory":deep);
            RunOptions o;o.motion=RunOptions::kNone;o.fs=30;o.threads=2;o.binSize=4;
            if(corrected){o.preprocessing.scan=ScanMode::Auto;o.preprocessing.manualScan={true,0,.9};}
            const auto out=dir/(std::string("temp-bin-")+(corrected?"raw":"legacy")+(fallback?"-fallback":"-local"));
            std::vector<PlaneOutput> result;err.clear();report.clear();bool empty=false;
            const bool ran=made&&runPipeline(members,o,out,result,report,err,no);
            check("Detection bins at deep TEMP / output fallback",ran&&
                (report.find("(local, removed after the detection)")!=std::string::npos)==!fallback&&
                !runPathExists(out/"plane0/binned.npy")&&runDirectoryEmpty(deep,empty,err)&&empty,err+report);
        }
        // An ordinary diagnostic tree is reusable. Linked generated entries
        // are rejected by preflight; the test only uses disposable fixtures.
        RunOptions o;o.motion=RunOptions::kNone;o.fs=30;o.threads=1;o.cells=false;o.preprocessing.noisePairs=2;
        std::vector<PlaneOutput> result;const auto out=dir/"noise-preflight";
        bool normal=made&&runPipeline(members,o,out,result,report,err,no)&&runPipeline(members,o,out,result,report,err,no);
        check("Ordinary noise diagnostics directory is reusable",normal&&runPathExists(out/"noise/plane0_raw_measured_mean.npy"),err);
        const auto target=dir/"noise-link-target",linkedRoot=dir/"noise-linked-root";
        fs::create_directories(target);fs::create_directories(linkedRoot);
        std::ofstream(target/"marker.txt")<<"untouched";
        const auto link=linkedRoot/"noise";
        if(CreateSymbolicLinkW(link.c_str(),target.c_str(),SYMBOLIC_LINK_FLAG_DIRECTORY|0x2)){
            err.clear();report.clear();
            check("Linked noise tree rejected before run writes diagnostics",!runPipeline(members,o,linkedRoot,result,report,err,no)&&
                err.find("Linked run output")!=std::string::npos&&bytes(target/"marker.txt")=="untouched"&&
                !runPathExists(linkedRoot/"plane0"),err);
        }else std::printf("  SKIP  Noise directory link (host permissions; external junction test)\n");
    }
#endif
    {
        // Output validation operates only on generated descendants, not the
        // explicitly chosen output root. Test ordinary files/directories and
        // a disposable link if the host permits directory symlinks.
        const auto root=dir/"safe-output",target=dir/"safe-target";
        fs::create_directories(root/"plane0");fs::create_directory(target);
        std::ofstream(target/"user-file.txt")<<"unchanged";
        std::ofstream(root/"plane0"/"existing.txt")<<"keep";
        check("Ordinary generated run directories pass preflight",checkRunOutput(root,{0},err),err);
        std::error_code ec;
        const auto link=root/"plane0"/"linked";
#ifdef _WIN32
        const auto nativeLink=ioPath(link),nativeTarget=ioPath(target);
        const bool linked=CreateSymbolicLinkW(nativeLink.c_str(),nativeTarget.c_str(),SYMBOLIC_LINK_FLAG_DIRECTORY|0x2)!=0;
#else
        fs::create_directory_symlink(target,link,ec);const bool linked=!ec;
#endif
        if(linked){
            check("Run preflight rejects linked generated descendants without changing target",
                !checkRunOutput(root,{0},err)&&err.find("Linked run output")!=std::string::npos&&bytes(target/"user-file.txt")=="unchanged",err);
            // A cleanup of an owned test tree must unlink, never descend.
            removeRunTree(root,ec);
            check("Native short-path cleanup does not follow directory links",!ec&&bytes(target/"user-file.txt")=="unchanged",ec.message());
        }else std::printf("  SKIP  Directory symlink regression (host permissions); junction regression is separate\n");
        auto deep=dir/"long-scratch";
        while(logicalPath(absolutePath(deep)).wstring().size()<286)deep/=fs::path(std::string(24,'u'));
        Clean longScratch{ioPath(deep,48)};
        const auto backup=ioPath(deep,48)/"scratch";
        fs::create_directories(backup/".after"/"plane0");
        std::ofstream(backup/".after"/"plane0"/"old.txt")<<"backup";
        err.clear();ec.clear();
        std::vector<fs::path> names;
        const bool listed=runChildren(backup,names,err)&&names==std::vector<fs::path>{fs::path(".after")};
        check("Extended-path enumeration uses the intended tree",listed&&bytes(backup/".after"/"plane0"/"old.txt")=="backup",err);
        const bool protectedTree=!removeRunEntry(backup,ec)&&bool(ec)&&bytes(backup/".after"/"plane0"/"old.txt")=="backup";
        check("Non-recursive removal preserves a nonempty extended directory",protectedTree,ec.message());
        ec.clear();
        const bool safe=checkRunTree(backup,err);
        if(safe)removeRunTree(backup,ec);
        RunEntry kind=RunEntry::Directory;
        const bool gone=safe&&!ec&&inspectRunEntry(backup,kind,err)&&kind==RunEntry::Missing;
        const bool reserved=gone&&fs::create_directory(backup,ec);
        check("Extended-path cleanup removes only its owned scratch directory",reserved&&!ec,err+ec.message());
    }
    {
        // Review 15: only disposable test-owned directories; never run a
        // destructive old implementation against a real result. Check all
        // CWD/target combinations, including cancellation after RunFolders
        // has reserved the plane and started reading.
        const auto emptyCwd=dir/"cwd-empty",busyCwd=dir/"cwd-nonempty";
        fs::create_directory(emptyCwd);fs::create_directory(busyCwd);
        std::ofstream(busyCwd/"cwd.txt")<<"not a plane";
        struct RestoreCwd{fs::path p;~RestoreCwd(){std::error_code ec;fs::current_path(p,ec);}} restore{fs::current_path()};
        auto longRoot=dir/"long-transaction";
        while(logicalPath(absolutePath(longRoot)).wstring().size()<286)longRoot/=std::string(24,'t');
        fs::create_directories(ioPath(longRoot,48));
        ::s2p::Source src;src.W=src.H=32;src.T=12;src.fs=30;src.planes.resize(1);
        const auto frames=[](int t,const std::vector<int>&,const std::vector<float*>& bufs){
            for(int p=0;p<1024;++p)bufs[0][p]=float(100+(t+p)%7);
            return true;
        };
        src.frame=frames;
        ::s2p::RunOptions opts;opts.fs=30;opts.threads=1;opts.binSize=1;opts.keepBinned=true;opts.writeBin=true;
        std::vector<::s2p::PlaneResult> results;
        for(int working=0;working<2;++working){
            fs::current_path(working?busyCwd:emptyCwd);
            for(int occupied=0;occupied<2;++occupied){
                const auto root=longRoot/("cwd"+std::to_string(working)+"-plane"+std::to_string(occupied));
                const auto plane=ioPath(root,48)/"plane0";
                fs::create_directories(plane);
                bool ok=true;err.clear();report.clear();
                std::map<std::string,std::string> before;
                std::vector<fs::path> historyBefore;
                if(occupied){
                    src.frame=frames;
                    ok=::s2p::run(src,opts,root,results,report,err,no);
                    if(ok){
                        std::ofstream(plane/"user.txt")<<"old analysis";
                        for(const auto* n:{"ops.json","data.bin","F.npy","binned.npy","user.txt"})before[n]=bytes(plane/n);
                        ok=!before["ops.json"].empty()&&!before["data.bin"].empty()&&!before["F.npy"].empty();
                        ok=ok&&runChildren(root/"detection_history",historyBefore,err,false,true)&&historyBefore.size()==1;
                        if(ok){
                            std::ifstream h(ioPath(root/"detection_history"/historyBefore.front()/"run.json"));
                            auto j=json::parse(h,nullptr,false);
                            ok=j.is_object()&&j.value("program",std::string())=="neo2p-view"&&j.value("mode",std::string())=="run"&&
                               j.at("planes").at(0).at("ops")==json::parse(before["ops.json"]);
                        }
                    }
                }
                bool empty=false;std::string why;
                ok=ok&&runDirectoryEmpty(plane,empty,why)&&empty==!occupied;
                std::atomic<bool> stopped{false},entered{false};
                src.frame=[&](int t,const std::vector<int>& which,const std::vector<float*>& bufs){
                    entered=true;stopped=true;return frames(t,which,bufs);
                };
                err.clear();report.clear();results.clear();
                const bool canceled=!::s2p::run(src,opts,root,results,report,err,stopped)&&entered&&err=="Canceled";
                bool afterEmpty=false;
                ok=ok&&canceled&&runDirectoryEmpty(plane,afterEmpty,why)&&afterEmpty==!occupied;
                for(const auto& item:before)ok=ok&&bytes(plane/item.first)==item.second;
                ok=ok&&!runPathExists(ioPath(root,48)/"plane0.before-run");
                std::vector<fs::path> historyAfter;
                ok=ok&&runChildren(root/"detection_history",historyAfter,why)&&historyAfter==historyBefore;
                bool cwdEmpty=false;
                ok=ok&&runDirectoryEmpty(fs::current_path(),cwdEmpty,why)&&cwdEmpty==!working;
                const auto label="Long plane cancellation preserves "+std::string(occupied?"nonempty":"empty")+" target with "+(working?"nonempty":"empty")+" CWD";
                check(label.c_str(),ok,err+" "+why);
            }
        }
        fs::current_path(restore.p);
        bool empty=true;err.clear();
        check("Missing directory cannot be classified as empty",!runDirectoryEmpty(longRoot/"missing",empty,err)&&!empty,err);
        src.frame=frames;err.clear();report.clear();results.clear();
        auto root=dir/"carry-over";
        while(logicalPath(absolutePath(root)).wstring().size()<190){
            const auto n=logicalPath(absolutePath(root)).wstring().size();
            root/=std::string(std::min<size_t>(24,189-n),'l');
        }
        fs::create_directories(ioPath(root,48)/"plane0");
        const auto leaf=fs::path(std::string(80,'f')),parent=root/"plane0",file=parent/leaf;
        std::ofstream(ioPath(file))<<"long analysis payload";
        fs::create_directory(ioPath(parent/"analysis"));
        std::ofstream(ioPath(parent/"analysis"/leaf))<<"nested analysis payload";
        bool moved=::s2p::run(src,opts,root,results,report,err,no);
#ifdef _WIN32
        moved=moved&&!extendedPath(ioPath(root,48))&&extendedPath(ioPath(file));
#endif
        moved=moved&&bytes(ioPath(file))=="long analysis payload"&&bytes(ioPath(parent/"analysis"/leaf))=="nested analysis payload"&&
            !runPathExists(root/"plane0.before-run")&&report.find("could not be moved back or removed")==std::string::npos;
        check("Normal Run carries over long leaf and nested analysis under short root without backup residue",moved,err+" "+report);
    }
    {
        Options o;setDenoiseMethod(o.filters,"time-gaussian",err);
        o.filters.scope=FilterScope::Extract;const auto extract=settings(o,"");
        o.filters.scope=FilterScope::Signal;auto both=settings(o,"");
        auto old=both;old["filters"].erase("summary_movie");old["filters"]["scope"]="signal";
        check("Day alignment accepts registered extract-only summary but ROI extraction stays filtered",
            signalFiltered(extract)&&!summaryFiltered(extract)&&summaryFiltered(both)&&summaryFiltered(old));
    }
    {
        std::vector<Member> ms;
        bool ok=laneFixture(dir/"all-missing-preview.tif",ms,err,false);
        if(ok){
            PreviewRequest q;q.recording=ms.front().r;q.lane=1;q.begin=3;q.count=1;
            PreviewResult a,b;q.buffer=PreviewBuffer::RAM;
            ok=preview(q,a,no,err);q.buffer=PreviewBuffer::OnDemand;ok=ok&&preview(q,b,no,err);
            PreviewSeries x,y;ok=ok&&previewMeans(a,0,1,x,no,err)&&previewMeans(b,0,1,y,no,err)&&sameSeries(x,y)&&
                std::all_of(x.beforeCount.begin(),x.beforeCount.end(),[](int n){return n==0;})&&
                std::all_of(x.after.begin(),x.after.end(),[](float v){return !core::finiteBits(v);});
        }
        check("All-unacquired selected interval displays NaN consistently in RAM/on-demand",ok,err);
    }
    {
        DeepCadProgressState p;p.accept("DeepCAD member 2/3 plane 1");p.accept("DeepCAD noise check");
        p.accept("[DeepCAD-RT] temporal noise lag1: {\"lag1\":0.2}");
        check("DeepCAD progress ignores diagnostic JSON",p.stage==DeepCadProgressState::Stage::Noise&&p.member==2);
        p.accept("DeepCAD training");p.accept("[DeepCAD-RT] train epoch 2/4 step 25/100 elapsed=4 s ETA=8 s loss=0.42");
        check("DeepCAD step progress and ETA",p.stage==DeepCadProgressState::Stage::Train&&p.epoch==2&&p.step==25&&p.eta==8&&p.epochFraction()==.25f&&p.trainFraction()==.3125f);
        p.accept("[DeepCAD-RT] validation epoch 2/4 batch 1/3 elapsed=7 s ETA=6 s");
        p.accept("[DeepCAD-RT] epoch 2/4 train=0.4 val=0.5 (4 s), ETA=8 s, AMP skipped=0");
        check("DeepCAD epoch train/validation loss",p.history.size()==1&&p.history[0].train==.4&&p.history[0].val==.5);
        p.accept("DeepCAD inference");p.accept("[DeepCAD-RT] tile 4/8, ETA=2 s");
        check("DeepCAD inference tile progress",p.inferFraction()==.5f&&p.eta==2);
    }
    {
        Filters f;PreviewMemoryPlan p;std::string why;
        bool small=previewMemoryPlan(512,512,3000,0,600,f,4.,p,why);
        const int maxFrames=p.maxFrames;
        PreviewMemoryPlan demand;
        check("on-demand 2048x2048 accepts full 3000-frame selection without movie allocation",
            previewDemandMemoryPlan(2048,2048,3000,0,3000,f,4.,demand,why)&&demand.maxFrames==3000&&demand.requiredGiB<1.,why);
        check("default 4 GiB allows hundreds of 512x512 preview frames",small&&maxFrames>=600,why);
        check("preview RAM exact boundary",previewMemoryPlan(512,512,3000,0,maxFrames,f,4.,p,why)&&
            !previewMemoryPlan(512,512,3000,0,maxFrames+1,f,4.,p,why)&&why.find("requires")!=std::string::npos&&
            why.find("budget")!=std::string::npos&&why.find("Frames")!=std::string::npos,why);
        f.llr=denoise::Method::Optimal;
        check("LLR context shares configurable preview budget",previewMemoryPlan(512,512,3000,100,600,f,4.,p,why)&&
            p.lo<100&&p.requiredGiB<=4.,why);
        check("preview RAM budget range checked",!previewMemoryPlan(512,512,3000,0,1,f,9.,p,why),why);
    }
    {
        // The fixed artifact basename still crosses MAX_PATH with a deep
        // output root. Exercise production CLI and the exact old ops spelling.
        auto root=dir/"long-output";
        while(fs::absolute(root).wstring().size()<232)root/=fs::path(std::string(24,'a'));
        Clean longOutput{ioPath(root,48)};
        const auto rec=dir/"long-path-rec.tif";
        std::vector<Member> ms;
        bool ready=motionFixture(rec,err)&&openSession({rec},1,ms,err);
        RunOptions o;o.fs=30;o.threads=2;o.cells=false;o.dataBin=true;o.binSize=4;
        o.preprocessing.scan=ScanMode::Auto;o.preprocessing.manualScan={true,0,.9};
        std::vector<PlaneOutput> out;
        bool ran=ready&&runPipeline(ms,o,root,out,report,err,no);
        auto readOps=[&]{std::ifstream f(ioPath(root/"plane0/ops.json"));return json::parse(f,nullptr,false);};
        auto j=readOps();auto originalMovie=bytes(root/"plane0/data.bin");
        auto motion=j.is_object()?fs::u8path(j.value("motion_file",std::string())):fs::path();
        auto scanFile=j.is_object()?fs::u8path(j.value("scan_calibration_file",std::string())):fs::path();
        auto bin=motion;bin.replace_extension(".f32");
        std::ifstream ix(ioPath(root/"run_index.json"));auto index=json::parse(ix,nullptr,false);ix.close();
        MotionTable loaded;
        bool indexed=ran&&j.is_object()&&index.is_object()&&index["runs"].contains(j.value("run_id",std::string()));
        if(indexed){const auto& entry=index["runs"][j.value("run_id",std::string())];
            indexed=entry.at("recordings").at(0).at("path")==fs::absolute(rec).u8string()&&
                entry.at("scan_fingerprint")==j.at("preprocessing").at("scan_fingerprint")&&
                entry.at("artifacts").at("motion.json")== (fs::path("_run_artifacts")/motion.parent_path().filename()/"motion.json").generic_u8string();}
        check("long run writes motion JSON/F32, scan and index",ran&&indexed&&motion.filename()=="motion.json"&&
            logicalPath(motion).wstring().size()>260&&!bytes(bin).empty()&&!bytes(scanFile).empty()&&loaded.load(motion,err),err);
        if(ran){
            std::error_code spaceError;auto space=diskSpace(ioPath(root/"_run_artifacts"/motion.parent_path().filename(),48),spaceError);
            check("native disk-space query on extended artifact directory",!spaceError&&space.capacity>0&&space.available<=space.capacity,spaceError.message());
            auto indexOnly=j;indexOnly.erase("motion_file");fs::path indexedMotion;
            check("run_id resolves artifact through relative index",resolveResultArtifact(indexOnly,ioPath(root,48),"motion_file",indexedMotion)&&bytes(indexedMotion)==bytes(motion),err);
            auto legacyDir=root/"_run_artifacts"/"legacy-long-filename";
            fs::create_directories(ioPath(legacyDir));
            auto legacy=legacyDir/(std::string(62,'r')+"_motion.json"),legacyBin=legacy;legacyBin.replace_extension(".f32");
            auto oldScan=legacyDir/"scan_calibration.json";
            fs::copy_file(ioPath(motion),ioPath(legacy));fs::copy_file(ioPath(bin),ioPath(legacyBin));fs::copy_file(ioPath(scanFile),ioPath(oldScan));
            const auto oldBytes=bytes(legacy),oldBinary=bytes(legacyBin);
            j["motion_file"]=logicalPath(legacy).u8string();j["scan_calibration_file"]=logicalPath(oldScan).u8string();j.erase("run_id");
            {std::ofstream f(ioPath(root/"plane0/ops.json"));f<<j.dump();}
            o.motion=RunOptions::kFile;o.preprocessing.scan=ScanMode::File;
            const bool replay=runPipeline(ms,o,root,out,report,err,no);
            check("long legacy ops replay retains the old JSON and F32",replay&&!originalMovie.empty()&&
                bytes(root/"plane0/data.bin")==originalMovie&&bytes(legacy)==oldBytes&&bytes(legacyBin)==oldBinary,err);
        }
        // Detection history must be committed once per successful run even
        // when its timestamped leaf is beyond MAX_PATH; both front ends
        // use the same immutable snapshot of the saved ops.
        auto historyRoot=dir/"long-history";
        while(logicalPath(absolutePath(historyRoot)).wstring().size()<286)historyRoot/=std::string(24,'h');
        for(bool gui:{false,true}){
            const auto dest=historyRoot/(gui?"gui":"cli");
            RunOptions opt;opt.fs=30;opt.threads=1;opt.motion=RunOptions::kNone;opt.binSize=4;
            ::s2p::Source src;src.rawMembers=std::make_shared<const std::vector<Member>>(ms);
            src.fs=30;src.T=ready?ms.front().r->T:0;
            ::s2p::RunOptions go;go.fs=30;go.threads=1;go.binSize=4;go.rawMotion=::s2p::RunOptions::RawMotion::None;
            std::vector<::s2p::PlaneResult> results;
            auto run=[&]{return gui?::s2p::run(src,go,dest,results,report,err,no):runPipeline(ms,opt,dest,out,report,err,no);};
            std::vector<fs::path> first,second;
            const auto history=dest/"detection_history";
            bool ok=ready&&run()&&runChildren(history,first,err,false,true)&&first.size()==1;
            std::string original;
            if(ok){
                original=bytes(history/first.front()/"run.json");
                const auto before=json::parse(original,nullptr,false);
                const auto ops=json::parse(bytes(dest/"plane0/ops.json"),nullptr,false);
                ok=before.is_object()&&before.value("program",std::string())==(gui?"neo2p-view":"neo2p")&&
                    before.value("mode",std::string())=="run"&&before.at("planes").at(0).at("ops")==ops&&
                    before.value("results_complete",false)&&before.contains("settings")&&
                    bytes(history/first.front()/"plane0/F.npy")==bytes(dest/"plane0/F.npy")&&
                    bytes(history/first.front()/"plane0/ops.json")==bytes(dest/"plane0/ops.json")&&
                    !runPathExists(history/first.front()/"plane0/binned.npy");
            }
            ok=ok&&run()&&runChildren(history,second,err,false,true)&&second.size()==2&&
                bytes(history/first.front()/"run.json")==original;
            if(ok)for(const auto& n:second)ok=ok&&!runPathExists(history/n/"run.json.new");
            check(gui?"Long raw GUI runs append immutable detection history":"Long CLI runs append immutable detection history",ok,err);
        }
        const auto blocked=dir/"blocked-index";
        fs::create_directories(blocked/"run_index.json");
        o.motion=RunOptions::kMeasure;o.preprocessing.scan=ScanMode::Auto;
        err.clear();report.clear();
        check("unwritable index fails before scan or motion",ready&&!runPipeline(ms,o,blocked,out,report,err,no)&&
            err.find("run_index.json")!=std::string::npos&&report.find("motion correction measured")==std::string::npos&&
            report.find("scan calibration:")==std::string::npos,err);
    }
    {
        const auto folder=dir/"bounded-name";fs::create_directory(folder);
        const auto a=folder/(std::string(65,'a')+"_001.tif"),b=folder/(std::string(65,'a')+"_002.tif");
        std::vector<Member> ms;::s2pview::Info info;
        bool made=motionFixture(a,err)&&motionFixture(b,err)&&openSession({a,b},1,ms,err);
        bool inspected=made&&::s2pview::inspectSession({a,b},info,err);
        check("new session output name bounded",inspected&&info.outName.size()<=36&&info.outName.rfind("neo2p_",0)==0,err);
        if(made){
            const auto firstName=info.outName;fs::create_directory(folder/fs::u8path(firstName));
            check("occupied shortened session name is not reused for unrelated output",::s2pview::inspectSession({a,b},info,err)&&info.outName!=firstName&&info.outName.size()<=36,err);
            const auto legacy=folder/fs::u8path("neo2p_"+sessionStem(ms));
            RunOptions o;o.fs=30;o.threads=2;o.cells=false;o.motion=RunOptions::kNone;o.binSize=4;
            std::vector<PlaneOutput> outputs;
            bool ran=runPipeline(ms,o,legacy,outputs,report,err,no);
            check("old session folder still reused by GUI",ran&&::s2pview::inspectSession({a,b},info,err)&&info.outName==legacy.filename().u8string(),err);
        }
    }
    {
        const auto folder=dir/"joined-preset";fs::create_directory(folder);
        const auto a=folder/"first.tif",b=folder/"second.tif";
        std::vector<Member> ms;fs::path saved;
        bool ok=motionFixture(a,err)&&motionFixture(b,err,1,false,8218)&&openSession({a,b},1,ms,err);
        Options o;o.sessionPreset=true;o.sessionMotionMeasure=false;
        o.memberScan={{true,0,.8},{}};o.memberScanEnabled={true,false};o.scanChoiceSource={"user","off"};
        o.filters.xy=FilterKind::Median;o.filters.x=o.filters.y=3;
        Options loaded;json id;
        ok=ok&&saveSessionPreviewPreset(ms,o,saved,err)&&readPreviewPreset(saved,loaded,id,err);
        if(ok){
            auto reversed=ms;std::reverse(reversed.begin(),reversed.end());
            check("joined preset binds ordered member identities and per-member scan choices",loaded.sessionPreset&&!loaded.sessionMotionMeasure&&
                id==previewPresetIdentity(ms)&&id!=previewPresetIdentity(reversed)&&loaded.memberScanEnabled==std::vector<bool>{true,false}&&
                loaded.memberScan[0].fillTime==.8&&loaded.memberScan[0].forwardParity==0,err);
            RunOptions p;p.fs=30;p.threads=2;p.cells=false;p.motion=RunOptions::kNone;p.binSize=8;p.preprocessing=loaded;
            std::vector<PlaneOutput> results;
            const auto out=folder/"run";
            ok=runPipeline(ms,p,out,results,report,err,no);
            auto ops=json::parse(std::ifstream(out/"plane0/ops.json"),nullptr,false);
            check("joined preset resolves scan independently for both members",ok&&ops.is_object()&&ops["nframes"]==320&&
                ops["preprocessing"]["scan_direction"][0]["correction_enabled"]==true&&ops["preprocessing"]["scan_direction"][1]["correction_enabled"]==false,err);
            if(_wgetenv(L"NEO2P_TEST_DEEPCAD_PROCESS")){
                o.memberScan={{},{}};o.memberScanEnabled={false,false};o.scanChoiceSource={"off","off"};
                setDenoiseMethod(o.filters,"deepcad-rt",err);o.filters.deepcad.patchT=o.filters.deepcad.patchXY=8;
                o.filters.deepcad.batch=o.filters.deepcad.epochs=o.filters.deepcad.steps=o.filters.deepcad.valBatches=1;o.filters.deepcad.valFraction=.4;
                ok=saveSessionPreviewPreset(ms,o,saved,err)&&readPreviewPreset(saved,loaded,id,err);p.preprocessing=loaded;p.denoise=false;
                p.keepBinned=true;p.cells=true;const auto gpu=folder/"deepcad";
                ok=ok&&runPipeline(ms,p,gpu,results,report,err,no);
                auto j=json::parse(std::ifstream(gpu/"plane0/ops.json"),nullptr,false);
                const auto diag=j.is_object()?j["preprocessing"].value("denoise_diagnostics",json::array()):json::array();
                check("joined saved DeepCAD settings train separate member inputs",ok&&diag.size()==2&&
                    diag[0]["deepcad"]["cache_hit"]==false&&diag[1]["deepcad"]["cache_hit"]==false&&
                    diag[0]["deepcad"]["input_fingerprint"]!=diag[1]["deepcad"]["input_fingerprint"],err);
            }
        }else check("joined preset roundtrip",false,err);
    }
    {
        const auto folder=dir/"joined-auto-fill";fs::create_directory(folder);
        // A directional phase with nonconstant sinusoidal dwell, no scan
        // metadata. Both members must retain the unspecified (-1) overrides.
        const auto g=scan::ScanGeometry::sinusoidal(512,72,72,.9);
        auto write=[&](const fs::path& file,int offset){
            core::PlainTiffWriter writer;core::PlainTiffWriter::Layout l;l.width=512;l.height=72;l.frames=20;
            if(!writer.open(file,l,err))return false;
            std::vector<uint16_t> a(512*72);
            for(int y=0;y<72;++y)for(int x=0;x<512;++x){
                const double u=x-(g.direction(0,y)?-1.:1.)*.6/g.dwell[0][x];
                a[size_t(y)*512+x]=uint16_t(std::lround(100*(100+20*std::sin(.42*u+.002*y)+17*std::sin(.77*u+.004*y)+11*std::sin(.16*u-.002*y))+offset));
            }
            for(int t=0;t<20;++t)if(!writer.writePage(t,a.data(),err))return false;
            return writer.close(1,err);
        };
        const auto a=folder/"first.tif",b=folder/"second.tif";std::vector<Member> ms;
        bool ok=write(a,100)&&write(b,200)&&openSession({a,b},1,ms,err);
        Options o;o.sessionPreset=true;o.sessionMotionMeasure=false;
        scan::GeometryOverride automatic;automatic.bidirectional=automatic.detectBidirectional=true;
        o.memberScan={automatic,automatic};o.memberScanEnabled={true,true};o.scanChoiceSource={"image","image"};
        fs::path saved;Options loaded;json id;
        ok=ok&&saveSessionPreviewPreset(ms,o,saved,err)&&readPreviewPreset(saved,loaded,id,err);
        if(ok)for(const auto& x:loaded.memberScan)ok&=x.detectBidirectional&&x.forwardParity==-1&&x.fillTime==-1;
        RunOptions p;p.fs=30;p.motion=RunOptions::kNone;p.cells=false;p.threads=2;p.preprocessing=loaded;
        std::vector<PlaneOutput> results;const auto out=folder/"run";
        ok=ok&&runPipeline(ms,p,out,results,report,err,no);
        if(ok){
            const auto ops=json::parse(std::ifstream(out/"plane0/ops.json"),nullptr,false);
            const auto rows=ops.at("preprocessing").at("scan_direction");
            const double f0=rows.at(0).at("resolved_geometry").at("fill_time"),f1=rows.at(1).at("resolved_geometry").at("fill_time");
            ok=f0>0&&f0==f1;
        }
        check("Joined automatic geometry preset keeps both unspecified fills and resolves positive fill",ok,err);
    }
    {
        // A uniform reference channel can have a correctly sized motion
        // table but no trusted shift. The bright channel exposes whether
        // the original movie is silently passed through.
        const auto file=dir/"unmeasured-ref.tif";
        std::vector<Member> ms;
        bool ok=motionFixture(file,err,2,true)&&openSession({file},1,ms,err);
        if(ok)for(bool scan:{false,true}){
            RunOptions o;o.fs=30;o.threads=2;o.cells=false;o.dataBin=true;o.binSize=4;
            o.planes={1};o.mc.channel=0;o.mc.nonrigid=false;
            if(scan){o.preprocessing.scan=ScanMode::Auto;o.preprocessing.manualScan={true,0,.9};}
            std::vector<PlaneOutput> result;
            const auto out=dir/(scan?"unmeasured-measure-scan":"unmeasured-measure"),
                raw=dir/(scan?"unmeasured-none-scan":"unmeasured-raw");
            bool ran=runPipeline(ms,o,out,result,report,err,no);
            const auto measuredReport=report;
            std::ifstream in(out/"plane1/ops.json");const auto j=json::parse(in,nullptr,false);
            MotionTable m;
            const bool allNull=j.is_object()&&m.load(fs::u8path(j.value("motion_file",std::string())),err)&&m.plane(0)&&
                m.plane(0)->frames.size()==size_t(ms.front().r->T)&&std::none_of(m.plane(0)->frames.begin(),m.plane(0)->frames.end(),[](const auto& sh){return sh.ok;});
            o.motion=RunOptions::kNone;
            const bool rawOk=runPipeline(ms,o,raw,result,report,err,no);
            const auto movie=bytes(out/"plane1/data.bin");
            const bool same=rawOk&&!movie.empty()&&movie==bytes(raw/"plane1/data.bin");
            std::printf("  Measure flat reference (%s): success=%d all-null=%d same-as-none=%d warning=%d\n",scan?"scan":"raw",ran,allNull,same,
                measuredReport.find("WARNING: no measured motion shifts")!=std::string::npos);
            check(scan?"scan float Measure all-unmeasured lane warns":"CLI Measure all-unmeasured lane warns but preserves raw values",
                ran&&allNull&&same&&measuredReport.find("WARNING: no measured motion shifts")!=std::string::npos&&
                j.value("motion_unmeasured",false)&&report.find("WARNING: no measured motion shifts")==std::string::npos,err);
        }else check("uniform motion reference fixture",false,err);
        if(ok){
            const auto& r=*ms.front().r;
            const auto cache=motionCacheFile(r,ms.front().e.name,{},true);
            fs::create_directories(cache.parent_path());
            MotionTable one;one.T=r.T;
            PlaneMotion lane;lane.width=r.W;lane.height=r.H;lane.lane=0;lane.channels={1};
            lane.frames.resize(r.T);lane.frames[0].ok=true;one.planes.push_back(lane);
            s2pview::Motion saved;saved.mode=s2pview::Motion::kCache;saved.selectedPlanes={1};
            ::s2p::Source replay;std::string log,why;
            check("Raw viewer cache requires only the selected channel",one.save(cache,why,true,motionRecordingFingerprint(r))&&
                s2pview::prepare(file,saved,replay,log,why,no,nullptr),why);
            saved.selectedPlanes={0};
            check("Raw viewer cache refuses an uncovered channel without measuring",
                !s2pview::prepare(file,saved,replay,log,why,no,nullptr)&&log.find("motion correction measured")==std::string::npos,why);
        }
        const auto flat=dir/"unmeasured-gui.tif";
        s2pview::Motion mc;mc.mode=s2pview::Motion::kMeasure;mc.nonrigid=false;
        ::s2p::Source src;
        ok=motionFixture(flat,err,1,true)&&s2pview::prepare(flat,mc,src,report,err,no,nullptr);
        if(ok){
            ::s2p::RunOptions go;go.fs=30;go.threads=2;go.binSize=4;go.writeBin=true;go.planes={0};
            std::vector<::s2p::PlaneResult> results;
            const auto out=dir/"unmeasured-gui-result",raw=dir/"unmeasured-gui-none";
            report.clear();
            bool ran=::s2p::run(src,go,out,results,report,err,no);
            const auto measuredReport=report;
            std::ifstream in(out/"plane0/ops.json");const auto j=json::parse(in,nullptr,false);
            const auto p=src.motionTable?src.motionTable->plane(0):nullptr;
            const bool allNull=p&&p->frames.size()==size_t(src.T)&&std::none_of(p->frames.begin(),p->frames.end(),[](const auto& sh){return sh.ok;});
            mc.mode=s2pview::Motion::kNone;
            report.clear();
            const bool rawOk=s2pview::prepare(flat,mc,src,report,err,no,nullptr)&&::s2p::run(src,go,raw,results,report,err,no);
            const auto movie=bytes(out/"plane0/data.bin");
            const bool same=rawOk&&!movie.empty()&&movie==bytes(raw/"plane0/data.bin");
            std::printf("  GUI Measure flat: success=%d all-null=%d same-as-none=%d warning=%d\n",ran,allNull,same,
                measuredReport.find("WARNING: no measured motion shifts")!=std::string::npos);
            check("GUI Measure all-unmeasured lane warns but preserves raw values",ran&&allNull&&same&&
                measuredReport.find("WARNING: no measured motion shifts")!=std::string::npos&&j.value("motion_unmeasured",false)&&
                report.find("WARNING: no measured motion shifts")==std::string::npos,err);
        }else check("uniform GUI fixture",false,err);
    }
    {
        auto opsAt=[](const fs::path& out,int plane){
            std::ifstream f(out/fs::u8path("plane"+std::to_string(plane))/"ops.json");
            return json::parse(f,nullptr,false);
        };
        auto motionAt=[](const json& j){return j.is_object()?fs::u8path(j.value("motion_file",std::string())):fs::path();};
        std::vector<PlaneOutput> result;
        RunOptions o;o.fs=30;o.threads=2;o.cells=false;o.dataBin=true;o.binSize=4;
        const auto multi=dir/"five-ch.tif";
        std::vector<Member> ms;
        bool ok=motionFixture(multi,err,5)&&openSession({multi},2,ms,err);
        check("five-channel two-path ImageJ fixture",ok&&ms.front().r->adCh==5&&ms.front().r->planes==2&&
            planeSpecs(*ms.front().r).size()==8&&planeSpecs(*ms.front().r)[4].path==1&&planeSpecs(*ms.front().r)[4].channel==0,err);
        if(ok){
            const auto out=dir/"five-ch-result";
            o.mc.nonrigid=false;
            ok=runPipeline(ms,o,out,result,report,err,no);
            auto rigid=opsAt(out,4);const auto rigidMovie=bytes(out/"plane4/data.bin");
            o.paths={1};o.mc.nonrigid=true;o.mc.block=32;
            ok=ok&&runPipeline(ms,o,out,result,report,err,no);
            auto nonrigid=opsAt(out,4);const auto nonrigidMovie=bytes(out/"plane4/data.bin");
            o.paths.clear();o.planes={4};o.motion=RunOptions::kFile;
            ok=ok&&runPipeline(ms,o,out,result,report,err,no);
            auto replay=opsAt(out,4);
            if(replay.is_object())
                std::printf("  five-ch File: nonrigid=%d registered movie matches measured=%d\n",
                    replay["motion"].value("nonrigid",false),bytes(out/"plane4/data.bin")==nonrigidMovie);
            check("five-ch plane4 File replays current path1 nonrigid table",ok&&!rigidMovie.empty()&&!nonrigidMovie.empty()&&
                rigidMovie!=nonrigidMovie&&motionAt(rigid)!=motionAt(nonrigid)&&
                bytes(motionAt(replay))==bytes(motionAt(nonrigid))&&bytes(out/"plane4/data.bin")==nonrigidMovie,err);
            // Legacy GUI Source shares the exact PlaneSpec list and uses
            // the resolver's loaded table, even for a capped channel count.
            s2pview::Info info;MotionSelection selected;
            bool guiOk=s2pview::setPlanesByFrame({multi},2,err)&&s2pview::inspect(multi,info,err)&&
                info.planes.size()==8&&info.planes[4].path==1&&info.planes[4].channel==0&&
                PreviousResults(out).motion(ms,{4},"",{},selected,err);
            if(guiOk){
                s2pview::Motion m;m.mode=s2pview::Motion::kFile;m.paths={1};m.file=selected.file;m.resolvedTable=selected.table;
                ::s2p::Source src;
                guiOk=s2pview::prepare(multi,m,src,report,err,no,nullptr);
                ::s2p::RunOptions go;go.fs=30;go.threads=2;go.binSize=4;go.writeBin=true;go.planes={4};
                std::vector<::s2p::PlaneResult> results;
                const auto guiOut=dir/"five-ch-gui";
                guiOk=guiOk&&::s2p::run(src,go,guiOut,results,report,err,no)&&
                    bytes(guiOut/"plane4/data.bin")==nonrigidMovie;
            }
            check("five-ch GUI plane4 File uses the shared specification and exact movie",guiOk,err);
            fileSelectionCases(ms,dir/"file-rules");
        }
        const auto a=dir/"new-path-a.tif",b=dir/"new-path-b.tif";
        bool made=motionFixture(a,err)&&motionFixture(b,err);
        for(bool joined:{false,true}){
            std::vector<Member> members;
            ok=made&&openSession(joined?std::vector<fs::path>{a,b}:std::vector<fs::path>{a},2,members,err);
            if(!ok){check("new path fixture",false,err);continue;}
            const auto& r=*members.front().r;
            const auto base=joined?sessionStem(members)+"_session":members.front().e.name;
            MotionTable cached;cached.T=members.back().t0+members.back().r->T;cached.Z=r.Z;
            for(int path=0;path<2;++path){
                PlaneMotion p;p.plane=path;p.width=r.W;p.height=r.H;p.frames.resize(cached.T);
                for(auto& sh:p.frames){sh.ok=true;sh.rigid[0]=float(path+1)+.25f;}
                cached.planes.push_back(std::move(p));
            }
            const auto cache=motionCacheFile(r,base,{},true);
            fs::create_directories(cache.parent_path());
            const auto out=dir/(joined?"new-session-path":"new-record-path"),expected=dir/(joined?"expected-session-path":"expected-record-path");
            RunOptions p;p.fs=30;p.threads=2;p.cells=false;p.dataBin=true;p.binSize=4;p.mc.nonrigid=false;
            p.paths={0};
            ok=cached.save(cache,err)&&runPipeline(members,p,out,result,report,err,no);
            p.paths={1};p.motion=RunOptions::kFile;
            p.preprocessing.motionFile=cache;
            ok=ok&&runPipeline(members,p,expected,result,report,err,no);
            p.preprocessing.motionFile.clear();
            ok=ok&&runPipeline(members,p,out,result,report,err,no);
            const auto want=bytes(expected/"plane1/data.bin");
            check(joined?"new session path File falls back to its recording cache":"new recording path File falls back to its recording cache",
                ok&&!want.empty()&&bytes(out/"plane1/data.bin")==want,err);
        }
        const auto legacy=dir/"old-root.tif";
        ms.clear();ok=motionFixture(legacy,err)&&openSession({legacy},2,ms,err);
        for(bool scan:{true,false})if(ok){
            const auto out=dir/(scan?"old-root-scan":"old-root-raw");
            RunOptions p;p.fs=30;p.threads=2;p.cells=false;p.dataBin=true;p.binSize=4;p.paths={1};p.mc.nonrigid=false;
            if(scan){p.preprocessing.scan=ScanMode::Auto;p.preprocessing.manualScan={true,0,.9};}
            bool ran=runPipeline(ms,p,out,result,report,err,no);
            const auto snapshot=motionAt(opsAt(out,1));
            const auto want=bytes(out/"plane1/data.bin");
            if(scan&&ran){
                // Exercise a genuine pre-fingerprint compatibility root:
                // the calibrated scan ID itself binds it to this recording.
                const auto root=out/fs::u8path(compatibilityName(ms.front().e.name+"_scan-"+opsAt(out,1).at("preprocessing").at("scan_fingerprint").get<std::string>()+"_motion.json"));
                MotionTable old;
                ran=old.load(root,err);
                old.recordingFingerprint.clear();
                ran=ran&&old.save(root,err,true);
            }
            p.motion=RunOptions::kNone;
            ran=ran&&runPipeline(ms,p,out,result,report,err,no);
            p.motion=RunOptions::kFile;
            if(scan)p.preprocessing.scan=ScanMode::File;
            ran=ran&&runPipeline(ms,p,out,result,report,err,no);
            check(scan?"motion None then File reuses compatible root scan table":"motion None then File reuses compatible root raw table",
                ran&&!want.empty()&&bytes(out/"plane1/data.bin")==want&&bytes(motionAt(opsAt(out,1)))==bytes(snapshot),err);
            if(!scan&&ran){
                const auto otherFolder=dir/"same-name-different-recording";
                fs::create_directories(otherFolder);
                const auto other=otherFolder/legacy.filename();
                fs::copy_file(legacy,other);
                std::vector<Member> different;
                p.motion=RunOptions::kNone;
                const bool none=openSession({other},2,different,err)&&runPipeline(different,p,out,result,report,err,no);
                p.motion=RunOptions::kFile;
                check("root alias from another same-name recording is not reused",none&&
                    !runPipeline(different,p,out,result,report,err,no)&&err.find("recording fingerprint differs")!=std::string::npos,err);
            }
        }
    }
    {
        // A failed CLI run can already have published a plane, or a
        // transaction may have moved it into an Undo/rollback backup.
        for(const auto* plane:{"plane0","auto-optimize-undo/plane0","plane0.before-run"}){
            const auto root=dir/fs::u8path(std::string("artifact-keep-")+std::to_string(std::strlen(plane)));
            fs::path file;
            {
                RunArtifacts a(root);file=a.file("motion.json",err);std::ofstream(file)<<"test";
                const auto pd=root/fs::u8path(plane);fs::create_directories(pd);
                std::ofstream(pd/"ops.json")<<json{{"motion_file",fs::absolute(file).u8string()}};
            }
            check("artifact cleanup retains partial/backup reference",!file.empty()&&bytes(file)=="test");
        }
        const auto root=dir/"artifact-discard";
        fs::path abandoned;
        {
            RunArtifacts a(root);abandoned=a.file("motion.json",err);std::ofstream(abandoned)<<"test";
        }
        check("artifact cleanup discards unreferenced run",!abandoned.empty()&&!fs::exists(abandoned.parent_path()));
    }
    {
        Filters f;check("DeepCAD defaults",setDenoiseMethod(f,"deepcad-rt",err)&&f.active()&&f.scope==FilterScope::Detect&&
            f.deepcad.profile=="eval"&&f.deepcad.checkpoint=="last"&&f.deepcad.model.empty()&&f.deepcad.epochs==20&&f.deepcad.steps==1000,err);
        check("DeepCAD cannot combine GAT",!setDenoiseMethod(f,"gat-deepcad-rt",err));err.clear();
        check("DeepCAD training rejects short member without explicit settings",!f.deepcad.fits(512,512,500,false,err));err.clear();
        f.deepcad.patchT=112;f.deepcad.valFraction=.45;
        check("DeepCAD 500-frame explicit patch fits",f.deepcad.fits(512,512,500,false,err),err);
        f.deepcad.model="explicit-model";check("DeepCAD eval can infer short member",f.deepcad.fits(32,32,12,false,err),err);
        f.deepcad.profile="official";check("DeepCAD official 150 never reduced silently",!f.deepcad.fits(512,512,149,false,err));err.clear();
        f.deepcad.ramGb=.25;
        check("DeepCAD config round trip",deepCadSettings(readDeepCadSettings(deepCadSettings(f.deepcad)))==deepCadSettings(f.deepcad));
        auto prior=deepCadSettings(f.deepcad);prior.erase("ram_gb");prior.erase("checkpoint");
        check("DeepCAD older presets default to 1 GiB and last",readDeepCadSettings(prior).ramGb==1.&&readDeepCadSettings(prior).checkpoint=="last");
        f.deepcad.checkpoint="best";check("DeepCAD best checkpoint setting round trip",readDeepCadSettings(deepCadSettings(f.deepcad)).checkpoint=="best");
        check("DeepCAD defaults CUDA and historical device field optional",f.deepcad.device=="cuda"&&readDeepCadSettings(prior).device=="cuda");
        auto oldDevice=prior;oldDevice.erase("device");check("DeepCAD old device-absent preset defaults CUDA",readDeepCadSettings(oldDevice).device=="cuda");
        f.deepcad.device="cpu";const auto cpuSaved=deepCadSettings(f.deepcad);
        check("DeepCAD CPU preset preserves device and disables AMP",readDeepCadSettings(cpuSaved).device=="cpu"&&cpuSaved["amp"]==false);
        f.deepcad.device="other";check("DeepCAD unknown device rejected",!f.deepcad.valid(err));err.clear();f.deepcad.device="cuda";
        const auto policyDir=dir/"cpu-policy";fs::create_directories(policyDir);
        const auto childExe=policyDir/"neo2p_deepcad.exe",yaml=policyDir/"neo2p_deepcad.yaml";
        struct Case {const char* label;const char* contents;bool cpu,cuda;};
        for(const Case c:std::initializer_list<Case>{
            {"missing",nullptr,false,true},{"false","allow_cpu: false\n",false,true},
            {"true","allow_cpu: true\n",true,true},{"BOM/comments","\xef\xbb\xbf# install\r\nallow_cpu: true # yes\r\n",true,true},
            {"invalid bool","allow_cpu: yes\n",false,false},{"unknown","allow_cpu: true\nother: false\n",false,false},
            {"duplicate","allow_cpu: true\nallow_cpu: false\n",false,false},{"empty","# no value\n",false,false},
            {"quoted","allow_cpu: \"true\"\n",false,false},{"missing separator","allow_cpu:true\n",false,false},
            {"CRLF","# install\r\nallow_cpu: true # yes\r\n",true,true},
            {"CR-only duplicate after comment","allow_cpu: true # previous setting\rallow_cpu: false\r",false,false},
            {"CR-only unknown after comment","allow_cpu: true # previous setting\rother: false\r",false,false},
            {"CR-only one line","allow_cpu: true\r",false,false},
            {"CR embedded before LF","allow_cpu: true # previous setting\rother: false\r\n",false,false}}){
            if(c.contents)std::ofstream(yaml,std::ios::binary)<<c.contents;else fs::remove(yaml);
            const auto policy=deepCadCpuPolicy(childExe);std::string a,b;
            const auto saved=readDeepCadSettings(cpuSaved);
            check((std::string("DeepCAD CPU policy: ")+c.label).c_str(),policy.permits(saved.device,a)==c.cpu&&policy.permits("cuda",b)==c.cuda&&
                (c.cpu||a.find("allow_cpu: true")!=std::string::npos)&&saved.device=="cpu"&&policy.file==yaml,a);
        }
#ifdef _WIN32
        // The fake exe need not implement policy. A denied execution must not
        // even create the child log, irrespective of the enabled bit.
        const wchar_t* priorExe=_wgetenv(L"NEO2P_DEEPCAD_EXE");
        const std::wstring restoreExe=priorExe?priorExe:L"";
        struct RestoreChild{std::wstring value;~RestoreChild(){_wputenv_s(L"NEO2P_DEEPCAD_EXE",value.c_str());}} restore{restoreExe};
        std::ofstream(childExe)<<"not an executable";
        _wputenv_s(L"NEO2P_DEEPCAD_EXE",childExe.c_str());
        fs::remove(yaml);
        DeepCadSettings inactive;inactive.device="cpu";json denied;
        for(bool enabled:{false,true}){
            inactive.enabled=enabled;err.clear();
            check(enabled?"DeepCAD execution denies unpermitted enabled CPU before child":"DeepCAD execution denies unpermitted disabled CPU before child",
                !deepCadRun(inactive,policyDir/"missing.npy",policyDir/"mask.npy","x",policyDir/"cache",policyDir/"out.npy",no,err,denied,{},true)&&
                err.find(deepCadAvailableInBuild?"allow_cpu: true":"laboratory builds")!=std::string::npos&&!fs::exists(policyDir/"deepcad-process.log")&&!fs::exists(policyDir/"cache"),err);
        }
        std::ofstream(yaml)<<"allow_cpu: true\n";inactive.enabled=false;err.clear();
        check("DeepCAD execution rejects inactive method even with CPU permission",
            !deepCadRun(inactive,policyDir/"missing.npy",policyDir/"mask.npy","x",policyDir/"cache",{},no,err,denied,{},true)&&
            err.find(deepCadAvailableInBuild?"enabled DeepCAD-RT method":"laboratory builds")!=std::string::npos&&!fs::exists(policyDir/"deepcad-process.log"),err);
#endif
        err.clear();
        std::vector<uint8_t> valid;std::string fp,again,changed;
        auto source=[](int t,float* a){for(int p=0;p<64;++p)a[p]=float(t*64+p-10);return t!=5;};
        const auto input=dir/"deepcad-input.npy",mask=dir/"deepcad-mask.npy";
        bool ok=deepCadExport(8,8,12,source,input,mask,valid,fp,no,err);
        auto v=array(input);
        check("DeepCAD exported mask and invalid pixels",ok&&valid.size()==12&&valid[5]==0&&valid[4]&&valid[6]&&
            v.size()==768&&v[0]==-10&&std::all_of(v.begin()+320,v.begin()+384,[](float x){return x==0;})&&v[384]==374,err);
        check("DeepCAD fingerprint deterministic",ok&&deepCadExport(8,8,12,source,input,mask,valid,again,no,err)&&fp==again,err);
        check("DeepCAD fingerprint covers validity",deepCadExport(8,8,12,[&](int t,float* a){source(t,a);return true;},input,mask,valid,changed,no,err)&&fp!=changed,err);
        json guard;const DeepCadSupport support=[](int t,int32_t* rows){
            if(t==7)return false;for(int y=0;y<8;++y){rows[2*y]=1;rows[2*y+1]=7;}return true;
        };
        std::vector<uint8_t> available;
        ok=deepCadExport(8,8,12,source,input,mask,valid,changed,no,err,support,&guard,&available);
        std::vector<int64_t> ss;std::vector<int32_t> spans;
        check("DeepCAD motion guard distinguishes interpolated and absent frames",ok&&valid[5]==0&&valid[7]==0&&valid[6]&&
            guard["unmeasured_intervals"]==json::array({{7,8}})&&guard["acquisition_missing_intervals"]==json::array({{5,6}})&&
            guard["excluded_pixels"]==160&&array(input)[7*64]==438&&changed!=fp&&
            readNpyAs(dir/"support.npy","<i4",ss,spans)&&ss==std::vector<int64_t>({12,8,2})&&spans[0]==1&&spans[1]==7&&spans[7*16+1]==0,err);
        std::vector<uint8_t> acquired;
        check("DeepCAD diagnostic acquisition mask does not enable invalid teachers",readNpyAs(dir/"acquired.npy","|u1",ss,acquired)&&
            acquired.size()==12&&acquired[7]==1&&valid[7]==0&&acquired[5]==0&&acquired==available&&guard["acquired_frames"]==11,err);
        check("DeepCAD plain re-export clears reserved support sidecars",deepCadExport(8,8,12,source,input,mask,valid,again,no,err)&&again==fp&&
            !fs::exists(dir/"support.npy")&&!fs::exists(dir/"acquired.npy"),err);
    }
#ifdef _WIN32
    // Optional real legacy child (no YAML implementation). Exercise the
    // guarded launch, including permission revoked after initial preflight.
    if(const wchar_t* legacy=deepCadAvailableInBuild?_wgetenv(L"NEO2P_TEST_LEGACY_DEEPCAD_EXE"):nullptr){
        const fs::path work=dir/"legacy-policy";fs::create_directory(work);
        const fs::path exe=work/"neo2p_deepcad.exe",yaml=work/"neo2p_deepcad.yaml",
            input=work/"input.npy",mask=work/"valid.npy",cache=work/"cache",out=work/"out.npy";
        fs::copy_file(fs::path(legacy),exe);
        const wchar_t* p=_wgetenv(L"NEO2P_DEEPCAD_EXE");
        struct RestoreChild{std::wstring value;~RestoreChild(){_wputenv_s(L"NEO2P_DEEPCAD_EXE",value.c_str());}} restore{p?p:L""};
        _wputenv_s(L"NEO2P_DEEPCAD_EXE",exe.c_str());
        DeepCadSettings s;s.device="cpu";s.patchT=s.patchXY=8;s.batch=s.epochs=s.steps=s.valBatches=1;s.valFraction=.4;
        std::vector<uint8_t> valid;std::string fp;json info;
        const auto source=[](int t,float* a){for(int i=0;i<64;++i)a[i]=float((t+3*i)%37+100);return true;};
        const bool made=deepCadExport(8,8,40,source,input,mask,valid,fp,no,err);
        check("Legacy child fixture exported",made,err);
        for(bool enabled:{false,true}){
            s.enabled=enabled;err.clear();
            check(enabled?"Legacy child: denied enabled CPU never launches":"Legacy child: denied disabled CPU never launches",
                made&&!deepCadRun(s,input,mask,fp,cache,out,no,err,info,{},true)&&err.find("allow_cpu: true")!=std::string::npos&&
                !fs::exists(work/"deepcad-process.log")&&!fs::exists(cache)&&!fs::exists(out),err);
        }
        auto permit=[&](bool yes){std::ofstream(yaml)<<"allow_cpu: "<<(yes?"true":"false")<<"\n";};
        permit(true);bool revoked=false;err.clear();
        auto revoke=[&](const std::string& line){if(line=="DeepCAD training"){permit(false);revoked=true;}};
        check("Legacy child: revoke before training launch after noise check",
            made&&!deepCadRun(s,input,mask,fp,cache,out,no,err,info,revoke,true)&&revoked&&err.find("allow_cpu: true")!=std::string::npos&&
            fs::is_empty(cache)&&bytes(work/"deepcad-process.log").find("temporal noise lag1")!=std::string::npos,err);
        permit(true);err.clear();info={};
        const bool trained=made&&deepCadRun(s,input,mask,fp,cache,out,no,err,info,{},true);
        check("Legacy child: permitted CPU train",trained&&info["model_metadata"]["device"]=="cpu",err);
        if(trained){
            DeepCadSettings explicitModel=s;explicitModel.model=fs::u8path(info["model"].get<std::string>());
            revoked=false;err.clear();
            auto revokeInfer=[&](const std::string& line){if(line=="DeepCAD inference"){permit(false);revoked=true;}};
            check("Legacy child: revoke before inference launch after noise check",
                !deepCadRun(explicitModel,input,mask,fp,cache,out,no,err,info,revokeInfer)&&revoked&&
                err.find("allow_cpu: true")!=std::string::npos&&!fs::exists(out)&&bytes(work/"deepcad-process.log").find("temporal noise lag1")!=std::string::npos,err);
            permit(true);err.clear();info={};
            check("Legacy child: permitted CPU infer",deepCadRun(explicitModel,input,mask,fp,cache,out,no,err,info)&&fs::exists(out),err);
        }
        err.clear();
    }
#endif
    if(_wgetenv(L"NEO2P_TEST_DEEPCAD_PROCESS")){
        // Optional CUDA process test. The default OFF build never requires a GPU.
        Filters f;setDenoiseMethod(f,"deepcad-rt",err);f.deepcad.patchT=f.deepcad.patchXY=8;
        f.deepcad.batch=f.deepcad.epochs=f.deepcad.steps=f.deepcad.valBatches=1;f.deepcad.valFraction=.4;
        const Reader base=[](int t,int p,float* a){
            for(int j=0;j<64;++j)a[j]=float((t/40)*100+p*30+(t+j)%17);
            return t!=5&&t!=62;
        };
        auto deepRoot=dir/"deep-long";while(fs::absolute(deepRoot).wstring().size()<245)deepRoot/=fs::path(std::string(24,'d'));
        fs::create_directories(ioPath(deepRoot,112));
        Clean longCache{ioPath(deepRoot,112)};
        const std::vector<fs::path> caches{deepRoot/"member0",deepRoot/"member1"};
        json first=json::array(),second=json::array();
        FilteredMovie a,b;bool ok=a.build(8,8,80,{0,1},{0,40,80},f,base,deepRoot,no,err,{},1,&first,nullptr,caches);
        check("DeepCAD independent lane/member training",ok&&first.size()==4,err);
        if(ok){
            std::set<std::string> models;
            bool metadata=true;
            for(auto& e:first){auto j=e.at("deepcad");models.insert(j.at("model"));
                metadata&=!j.at("cache_hit").get<bool>()&&j.at("model_input_fingerprint")==j.at("input_fingerprint")&&
                    j.at("model_metadata").at("shape")==json::array({40,8,8})&&j.at("model_fingerprint").is_string();}
            check("DeepCAD four independent model fingerprints",models.size()==4&&metadata);
            float v[64];check("DeepCAD missing frames stay missing",!a.read(5,0,v)&&!a.read(62,1,v)&&a.read(39,0,v)&&a.read(40,0,v));
            f.deepcad.ramGb=.25; // runtime-only setting: same cache, same pixels
            ok=b.build(8,8,80,{0,1},{0,40,80},f,base,deepRoot,no,err,{},1,&second,nullptr,caches);
            bool hits=ok&&second.size()==4;
            for(size_t k=0;k<second.size()&&hits;++k)hits&=second[k]["deepcad"]["cache_hit"]==true&&
                second[k]["deepcad"]["model_fingerprint"]==first[k]["deepcad"]["model_fingerprint"];
            check("DeepCAD repeated input skips training",hits,err);
            bool equal=ok;
            for(int p:{0,1})for(int t=0;t<80&&equal;++t){float x[64],y[64];
                bool xok=a.read(t,p,x),yok=b.read(t,p,y);equal=xok==yok&&(!xok||std::memcmp(x,y,sizeof x)==0);}
            check("DeepCAD cached inference reproduces output",equal);
            const auto cacheFp=first[0]["deepcad"]["input_fingerprint"].get<std::string>();
            const auto planeCache=caches[0]/"deepcad-rt"/"plane0";
            const auto exact=deepCadCacheState(f.deepcad,planeCache,cacheFp),candidate=deepCadCacheState(f.deepcad,planeCache);
            const auto missing=deepCadCacheState(f.deepcad,planeCache,"0000000000000000");
            check("DeepCAD cache query distinguishes candidate, exact match and missing fingerprint",
                exact==DeepCadCacheState::Match&&candidate==DeepCadCacheState::Candidate&&missing==DeepCadCacheState::Missing,
                "exact="+std::to_string(int(exact))+" candidate="+std::to_string(int(candidate))+" missing="+std::to_string(int(missing)));
            if(deepCadBinSupported(dir,no)){
                FilteredMovie direct;json diag=json::array();
                const bool made=direct.build(8,8,80,{0,1},{0,40,80},f,base,deepRoot,no,err,{},1,&diag,nullptr,caches,{}, {},8,10);
                bool same=made;
                for(int p:{0,1})for(int bi=0;bi<10&&same;++bi){
                    float expect[64]={},got[64];
                    for(int t=bi*8;t<(bi+1)*8;++t){float row[64];if(a.read(t,p,row))for(int i=0;i<64;++i)expect[i]+=row[i];}
                    same=direct.readBinSum(bi,p,got)&&std::memcmp(got,expect,sizeof got)==0;
                }
                check("DeepCAD direct sums match full movie on aligned members and lanes",same,err);
            }
            const auto work=dir/"subprocess-extra";fs::create_directory(work);
            const auto input=work/"input.npy",mask=work/"valid.npy";
            std::vector<uint8_t> valid;std::string fp;
            auto other=[](int t,float* x){for(int p=0;p<64;++p)x[p]=float(500+t+p);return t!=10;};
            ok=deepCadExport(8,8,40,other,input,mask,valid,fp,no,err);
            DeepCadSettings explicitModel=f.deepcad;explicitModel.model=fs::u8path(first[0]["deepcad"]["model"].get<std::string>());
            json inference;
            check("DeepCAD explicit model reuse requires no training",ok&&deepCadRun(explicitModel,input,mask,fp,caches[0],work/"explicit.npy",no,err,inference,{},false,false)&&
                inference["explicit_model"]==true&&inference["input_fingerprint"]!=inference["model_input_fingerprint"]&&
                inference["model_fingerprint"]==first[0]["deepcad"]["model_fingerprint"],err);
            for(bool odd:{false,true})for(bool partial:{false,true}){
                // Exercise the production DeepCAD pipeline preflight/export,
                // with the real child, using original single-IFD metadata.
                const auto folder=work/(std::string(odd?"single-ifd-odd":"single-ifd-even")+(partial?"-partial":""));fs::create_directory(folder);
                std::vector<Member> members;err.clear();
                bool ran=singleIfdFilledFixture(folder/"movie.tif",odd,members,err,partial);
                RunOptions o;o.motion=RunOptions::kNone;o.fs=10;o.threads=2;o.binSize=5;
                o.keepBinned=true;o.dataBin=true;o.denoise=false;
                o.preprocessing.filters.deepcad=explicitModel;o.preprocessing.filters.deepcad.enabled=true;
                std::vector<PlaneOutput> outputs;std::string log;
                ran=ran&&runPipeline(members,o,folder/"run",outputs,log,err,no);
                if(ran){
                    const auto ops=json::parse(std::ifstream(folder/"run/plane0/ops.json"),nullptr,false);
                    const auto& guard=ops.at("preprocessing").at("denoise_diagnostics")[0].at("deepcad").at("motion_guard");
                    const int bad=partial?0:4;
                    ran=ops["frames_read"]==39&&guard["acquired_frames"]==39&&guard["valid_frames"]==39&&
                        guard["acquisition_missing_intervals"]==json::array({{bad,bad+1}});
                }
                check("single-IFD actual DeepCAD pipeline exports only acquired frames",ran,err);
            }
            {
                std::vector<Member> members;bool ok=laneFixture(work/"partial-cad.tif",members,err,false);
                RunOptions o;o.motion=RunOptions::kNone;o.fs=10;o.threads=2;o.binSize=5;o.cells=true;
                o.keepBinned=true;o.dataBin=true;o.planes={1};o.denoise=false;
                o.preprocessing.filters.deepcad=explicitModel;
                o.preprocessing.filters.deepcad.enabled=true;
                std::vector<PlaneOutput> outputs;std::string report;
                std::vector<float> direct,full,signal;
                for(int k=0;k<3&&ok;++k){
                    o.preprocessing.noisePairs=k==1?1:0;
                    o.preprocessing.filters.scope=k==2?FilterScope::Signal:FilterScope::Detect;
                    const auto out=work/("partial-run"+std::to_string(k));
                    ok=runPipeline(members,o,out,outputs,report,err,no);
                    if(!ok)break;
                    const auto ops=json::parse(std::ifstream(out/"plane1/ops.json"),nullptr,false);
                    const auto& guard=ops.at("preprocessing").at("denoise_diagnostics")[0].at("deepcad").at("motion_guard");
                    ok=ops["frames_read"]==37&&guard["acquired_frames"]==37&&guard["acquisition_missing_frames"]==3&&
                        guard["no_supported_pixels_frames"]==0&&guard["acquisition_missing_intervals"]==json::array({{3,4},{21,22},{39,40}});
                    if(k==0){direct=array(out/"plane1/binned.npy");ok&=ops["preprocessing"]["filter_storage"]=="streamed DeepCAD detection bin sums";}
                    if(k==1)full=array(out/"plane1/binned.npy");
                    if(k==2)signal=array(out/"plane1/binned.npy");
                }
                check("DeepCAD actual partial lane direct/full/signal acquisition + per-bin denominators",ok&&!direct.empty()&&direct==full&&full==signal,err);
                // Fixed ROI extraction must identify the same absent samples.
                if(ok){
                    RoiInput roi;roi.plane=1;roi.xpix={14,15,14,15,14,15};roi.ypix={14,14,15,15,16,16};o.rois={roi};
                    o.preprocessing.filters.scope=FilterScope::Detect;
                    const auto out=work/"partial-fixed-roi";
                    ok=runPipeline(members,o,out,outputs,report,err,no);
                    const auto trace=array(out/"plane1/F.npy");
                    check("DeepCAD fixed ROI extracts acquired samples and missing lane is NaN",ok&&trace.size()==40&&
                        std::isnan(trace[3])&&std::isnan(trace[21])&&std::isnan(trace[39])&&std::isfinite(trace[4]),err);
                }
            }
            const auto fallback=work/"motion-fallback";fs::create_directory(fallback);json fallbackInfo,guard;
            std::vector<uint8_t> few;std::string fewFp;
            ok=deepCadExport(8,8,40,other,fallback/"input.npy",fallback/"valid.npy",few,fewFp,no,err,
                [](int t,int32_t* rows){if(t>=3)return false;for(int y=0;y<8;++y){rows[2*y]=0;rows[2*y+1]=8;}return true;},&guard);
            check("DeepCAD diagnostic fallback never changes teacher validity",ok&&std::count(few.begin(),few.end(),uint8_t(1))==3&&
                deepCadRun(explicitModel,fallback/"input.npy",fallback/"valid.npy",fewFp,caches[0],fallback/"output.npy",no,err,fallbackInfo,{},false,false)&&
                fallbackInfo["temporal_noise"]["measured_only_result"]["lag1"].is_null()&&guard["valid_frames"]==3,err);
            // Motion validity is a network mask only. The filter reader must
            // keep the acquired, copied frames for binning/extraction and
            // still reject a truly unread frame.
            FilteredMovie guarded;Filters gf=f;gf.deepcad=explicitModel;json gd=json::array();
            ok=guarded.build(8,8,40,{0},{0,40},gf,[&](int t,int,float* x){return other(t,x);},dir,no,err,{},1,&gd,nullptr,{caches[0]},{},
                [](int t,int,int32_t* rows){if(t>=3)return false;for(int y=0;y<8;++y){rows[2*y]=0;rows[2*y+1]=8;}return true;});
            float copied[64],original[64];other(7,original);
            check("DeepCAD acquired unmeasured frame is retained downstream, true gap excluded",ok&&guarded.valid(7,0)&&
                guarded.read(7,0,copied)&&std::memcmp(copied,original,sizeof original)==0&&!guarded.valid(10,0)&&!guarded.read(10,0,copied)&&
                gd[0]["deepcad"]["motion_guard"]["valid_frames"]==3&&gd[0]["deepcad"]["motion_guard"]["acquired_frames"]==39,err);
            DeepCadSettings changed=f.deepcad;changed.seed=1;json fresh;
            check("DeepCAD changed training settings create distinct key",deepCadRun(changed,input,mask,fp,caches[0],{},no,err,fresh,{},true)&&
                fresh["cache_hit"]==false&&fresh["model"]!=inference["model"],err);
            DeepCadSettings stopped=changed;stopped.seed=2;stopped.epochs=20;stopped.steps=1000;
            std::atomic<bool> stop{false};json aborted;
            const auto progress=[&](const std::string& line){if(line.rfind("Loaded ",0)==0)stop=true;};
            const bool succeeded=deepCadRun(stopped,input,mask,fp,caches[0],{},stop,err,aborted,progress,true);
            const bool noModel=aborted.contains("model")&&!fs::exists(fs::u8path(aborted["model"].get<std::string>()));
            bool noPartial=true;for(auto& file:fs::directory_iterator(ioPath(caches[0],112)))noPartial&=file.path().filename().u8string().find(".partial-")==std::string::npos;
            check("DeepCAD cancel terminates child and never publishes partial model",!succeeded&&err=="Canceled"&&noModel&&noPartial,err);
        }
    }
    {
        // Verify streaming reference across high-pass and 1000-bin chunk
        // boundaries (non-aligned highpass), with large DC and changing signal.
        const int nb=1031,H=16,W=16;const size_t px=size_t(H)*W;
        DetectOptions o;o.highpassTime=73;o.threads=2;
        std::vector<float> bins(size_t(nb)*px);
        std::mt19937 rng(17);std::normal_distribution<float> gauss(0.f,3.f);
        for(int t=0;t<nb;++t)for(size_t p=0;p<px;++p)bins[size_t(t)*px+p]=2000.f+float(p)+float(t/73)*50.f+gauss(rng);
        BinnedDetectionNoise streamed(nb,px,o.highpassTime);bool ok=true;
        for(int t=0;t<nb;++t)ok=streamed.add(bins.data()+size_t(t)*px)&&ok;
        std::vector<float> a,b;auto copy=bins;
        ok=ok&&streamed.finish(a)&&detectionNoiseMap(copy,nb,H,W,o,b,err)&&a.size()==b.size();
        for(size_t p=0;p<a.size()&&ok;++p)ok=std::abs(a[p]-b[p])<=1e-5f*std::max(1.f,b[p]);
        check("streamed pre-denoise sdmov agrees with legacy estimator",ok,err);
    }
    {
        // highpass_time below 10: suite2p's Gaussian high-pass (x - scipy gaussian_filter1d(x, w), mode reflect), values
        // from scipy for x = sin(0.7 t) + 0.05 t^2, t = 0..11 .
        const float want3[12]={-0.7769608f,-0.1367892f,0.2471362f,0.2109419f,-0.2002125f,-0.7573012f,-1.1531993f,-1.1378210f,-0.6198289f,0.3104079f,1.4439778f,2.5696492f};
        const float want1[12]={-0.2808676f,0.0511317f,0.1613007f,0.1374910f,0.0227933f,-0.1262182f,-0.2393812f,-0.2634737f,-0.1870284f,-0.0414219f,0.1621494f,0.6035252f};
        for(int w:{3,1}){
            std::vector<float> x(12);for(int i=0;i<12;++i)x[size_t(i)]=float(std::sin(0.7*i)+0.05*i*i);
            DetectOptions o;o.highpassTime=w;o.threads=1;std::vector<float> sd;std::string e;
            bool ok=detectionNoiseMap(x,12,1,1,o,sd,e);
            for(int i=0;i<12&&ok;++i)ok=std::abs(x[size_t(i)]-(w==3?want3:want1)[i])<=2e-6f;
            check(("Gaussian high-pass matches scipy (high_pass "+std::to_string(w)+")").c_str(),ok,e);
        }
        // the streamed pre-denoise reference with the Gaussian: as the estimator itself, across the 1000-bin chunks, and
        // a movie shorter than the kernel (high_pass 9: radius 36 > 20 bins)
        for(auto [nb,w]:std::vector<std::pair<int,int>>{{1031,5},{1031,1},{20,9}}){
            const int H=8,W=8;const size_t px=size_t(H)*W;
            std::vector<float> bins(size_t(nb)*px);
            std::mt19937 rng(23);std::normal_distribution<float> gauss(0.f,3.f);
            for(int t=0;t<nb;++t)for(size_t p=0;p<px;++p)bins[size_t(t)*px+p]=2000.f+float(p)+40.f*float(std::sin(0.01*t))+gauss(rng);
            DetectOptions o;o.highpassTime=w;o.threads=2;
            BinnedDetectionNoise streamed(nb,px,w);bool ok=true;
            for(int t=0;t<nb;++t)ok=streamed.add(bins.data()+size_t(t)*px)&&ok;
            std::vector<float> a,b;auto copy=bins;std::string e;
            ok=ok&&streamed.finish(a)&&detectionNoiseMap(copy,nb,H,W,o,b,e)&&a.size()==b.size();
            for(size_t p=0;p<a.size()&&ok;++p)ok=std::abs(a[p]-b[p])<=1e-4f*std::max(1.f,b[p]);
            check(("streamed Gaussian sdmov agrees with the estimator ("+std::to_string(nb)+" bins, high_pass "+std::to_string(w)+")").c_str(),ok,e);
        }
    }
    {
        const int nb=16,H=32,W=32;const size_t px=size_t(H)*W;
        DetectOptions o;o.threads=2;o.spatialScale=1;o.maxRois=30;o.retainNoiseMaps=true;
        std::vector<float> raw(size_t(nb)*px);
        std::mt19937 rng(29);std::normal_distribution<float> gauss(0.f,2.f);
        for(int t=0;t<nb;++t)for(size_t p=0;p<px;++p)raw[size_t(t)*px+p]=25.f+gauss(rng)+(p%32>=12&&p%32<=19&&p/32>=12&&p/32<=19&&t==8?30.f:0.f);
        {
            // The scale-only path must use exactly the undecorated raw
            // detector's vote, not denoised noise-floor normalization.
            DetectOptions autoOpt=o;autoOpt.spatialScale=0;autoOpt.retainNoiseMaps=false;
            auto rawCopy=raw,full=raw,fixed=raw;DetectionScale scale;DetectOutput ref,selected;
            bool ok=estimateDetectionScale(rawCopy,nb,H,W,autoOpt,scale,err)&&
                detect(full,nb,H,W,0,0,H,W,autoOpt,ref,err);
            check("raw scale-only vote identical to full none detection",ok&&ref.spatscalePix==(3<<scale.index)&&
                ref.scaleEstimated==scale.estimated&&std::equal(ref.scaleVotes,ref.scaleVotes+5,scale.votes),err);
            autoOpt.spatialScale=scale.index;
            ok=ok&&detect(fixed,nb,H,W,0,0,H,W,autoOpt,selected,err);
            useDetectionScale(selected,scale);
            check("raw-selected scale preserves fixed-scale detection",ok&&ref.Vmax==selected.Vmax&&ref.Vcorr==selected.Vcorr&&
                ref.found==selected.found&&std::equal(ref.scaleVotes,ref.scaleVotes+5,selected.scaleVotes),err);
        }
        auto a=raw,b=raw,c=raw;DetectOutput da,db,dc;
        bool ok=detect(a,nb,H,W,0,0,H,W,o,da,err);
        o.rawNoiseFloorQuantile=kDenoiseNoiseFloorQuantile;
        ok=ok&&detect(b,nb,H,W,0,0,H,W,o,db,err,nullptr,&da.noiseSelf);
        check("identical raw reference preserves legacy detection",ok&&da.Vmax==db.Vmax&&da.Vcorr==db.Vcorr&&da.noiseSelf==db.noiseUsed&&db.noiseFloorRatioUsed==1,err);
        auto limited=raw;DetectOptions cap=o;cap.maxRois=1;cap.thresholdScaling=.01;cap.rawNoiseFloorQuantile=-1;DetectOutput one;
        check("detection iteration cap reported before roi_stats",detect(limited,nb,H,W,0,0,H,W,cap,one,err)&&one.found==1&&one.limitReached,err);
        // the cap reports the candidate it cut off: no stronger than the one kept, and named in the warning with the
        // threshold; a search that ends by itself reports none
        check("detection cap reports the strongest candidate left",one.nextScore>0&&one.Vmax.size()==1&&one.nextScore<=double(one.Vmax[0])&&
              detectionLimitWarning(1,one.nextScore,one.energyThreshold).find("The strongest candidate left scored")!=std::string::npos&&
              detectionLimitWarning(1).find("candidate left")==std::string::npos&&!da.limitReached&&da.nextScore==0,
              "next "+std::to_string(one.nextScore)+" kept "+std::to_string(one.Vmax.empty()?0.f:one.Vmax[0]));
        {
            // The detection area: the region read and the mask, then sparsery inside the area only.
            const int none[4]={0,0,0,0},wide[4]={8,8,8,8};DetectRegion all,rect,tri,tiny,bad;DetectArea area;std::string e;
            bool ok=detectRegion(H,W,2,3,none,area,all,e)&&all.y0==2&&all.y1==H-2&&all.x0==3&&all.x1==W-3&&!all.mask;
            area.polygons={{{.25,.25},{.75,.25},{.75,.875},{.25,.875}}};  // on the pixel grid (x 8 .. 24, y 8 .. 28): the crop alone
            ok=ok&&detectRegion(H,W,0,0,none,area,rect,e)&&rect.y0==8&&rect.y1==28&&rect.x0==8&&rect.x1==24&&!rect.mask&&
                std::abs(rect.fraction-20.*16/(H*W))<1e-12;
            area.polygons={{{0.,0.},{1.,0.},{0.,1.}}};  // the upper left half: the pixels whose middle is above the diagonal
            ok=ok&&detectRegion(H,W,0,0,none,area,tri,e)&&tri.mask&&tri.y0==0&&tri.x0==0&&tri.y1==31&&tri.x1==31&&tri.mask->size()==31u*31u;
            size_t inside=0;if(ok)for(uint8_t v:*tri.mask)inside+=v;
            ok=ok&&inside==496&&std::abs(tri.fraction-496./(H*W))<1e-12;
            area.polygons={{{.5,.5},{.6,.5},{.6,.6},{.5,.6}}};  // 3 x 3 px: a box of 16 px round it, the mask the 9 pixels
            ok=ok&&detectRegion(H,W,0,0,none,area,tiny,e)&&tiny.mask&&tiny.y1-tiny.y0==16&&tiny.x1-tiny.x0==16&&tiny.y0<=16&&tiny.y1>=19&&
                std::count(tiny.mask->begin(),tiny.mask->end(),uint8_t(1))==9;
            check("detection region: margins, a rectangle as a crop, a polygon's mask, a small area's box",ok,e);
            area.polygons={{{0.,0.},{.1,0.},{.1,.1},{0.,.1}}};
            const bool outside=!detectRegion(H,W,0,0,wide,area,bad,e);
            area.polygons={{{0.,0.},{1.,1.}}};
            const bool twoVertices=!detectRegion(H,W,0,0,none,area,bad,e);
            std::vector<std::array<double,2>> parsed;
            check("detection area: an area in the margins and a polygon of two vertices refused; the list parsed",outside&&twoVertices&&
                parseDetectPolygon("0,0,1,0,0.5,1",parsed)&&parsed.size()==3&&parsed[2][0]==.5&&parsed[2][1]==1&&
                !parseDetectPolygon("0,0,1,0",parsed)&&!parseDetectPolygon("0,0,1,0,2,1",parsed)&&!parseDetectPolygon("0,0,1,0,0.5",parsed)&&
                !parseDetectPolygon("0,0,1,0,0.5,x",parsed)&&!parseDetectPolygon("",parsed),e);
            {
                // The region each detector needs, checked before a recording is read 
                using M=neo2p::DetectMethod;const DetectArea whole;std::string why;
                const auto left=[&](int h,int w,std::array<int,4> m,M method){why.clear();return neo2p::checkDetectRegion(h,w,m.data(),whole,method,why);};
                bool good=left(256,256,{20,20,20,20},M::NeoSomaCnn)&&left(256,256,{80,80,80,80},M::NeoSomaResidualCnn)&&left(16,16,{0,0,0,0},M::NeoSoma)&&
                    left(256,256,{120,120,120,120},M::NeoSomaCnn);
                for(const auto method:{M::Suite2p,M::Lccd,M::Hybrid,M::NeoSoma,M::NeoSomaCnn,M::NeoSomaResidualCnn})
                    good=good&&!left(256,256,{253,51,202,202},method)&&why.find("too small")!=std::string::npos&&
                        why.find("253 / 51 / 202 / 202")!=std::string::npos&&why.find("404 of 256 px in x and 304 of 256 px in y")!=std::string::npos&&
                        why.find(method==M::NeoSomaResidualCnn?"Max needs 96 x 96":"needs 16 x 16")!=std::string::npos;
                good=good&&!left(256,256,{81,80,80,80},M::NeoSomaResidualCnn)&&!left(256,256,{121,120,120,120},M::NeoSomaCnn)&&
                    !left(256,256,{0,0,INT_MAX,INT_MAX},M::NeoSoma);
                check("detection region needed by each detector: enough, one pixel short, and none left",good,why);
                DetectArea corner;corner.polygons={{{.25,.25},{.5,.25},{.5,.5},{.25,.5}}};  // 64 x 64 of 256 x 256 px
                check("detection region needed: an area too small for Max only",neo2p::checkDetectRegion(256,256,none,corner,M::NeoSomaCnn,why)&&
                    !neo2p::checkDetectRegion(256,256,none,corner,M::NeoSomaResidualCnn,why)&&why.find("64 x 64")!=std::string::npos,why);
            }
            {
                // The pixel sizes the presets are not converted by: ScanImage's from objectiveResolution = 15 with the preset's
                // cell over 8 % of the image. The seven Diesel2p recordings (their files' sizes), then those that must stay converted.
                struct Size{int w,h;double x,y,objective;bool known,given,doubtful;const char* name;};
                const Size sizes[]={
                    {1024,1024,.16479,.16479,15,true,false,true,"Fig3a_Ch01"},{256,256,.10986,.10986,15,true,false,true,"Fig3a_Ch02"},
                    {256,256,.10986,.10986,15,true,false,true,"Fig3b_Ch01"},{1024,1024,.08239,.08239,15,true,false,true,"Fig3b_Ch02"},
                    {1024,2064,.16479,.16642,15,true,false,true,"Fig3c_Ch01"},{256,528,.10937,.10937,15,true,false,true,"Fig3c_Ch02"},
                    {1024,1024,.16479,.16479,15,true,false,true,"Fig3d_Ch01"},
                    {654,726,.99269,.99005,157.5,true,false,false,"a calibrated ScanImage recording"},
                    {512,512,.695,1.39,157.5,true,false,false,"the preset's own pixels"},
                    {256,256,.10986,.10986,157.5,true,false,false,"a small field, another objectiveResolution"},
                    {256,256,.10986,.10986,0,true,false,false,"a small field, not ScanImage (ND2)"},
                    {512,512,.695,1.39,15,true,false,false,"objectiveResolution 15, an ordinary field"},
                    {512,512,.5,.5,15,true,false,false,"objectiveResolution 15, a field of 256 um"},
                    {256,256,.10986,.10986,15,true,true,false,"the pixel size given by hand"},
                    {256,256,1,1,15,false,false,false,"no pixel size"},{256,256,0,0,15,true,false,false,"a size of 0"}};
                std::string wrong;
                for(const auto& s:sizes)if(neo2p::doubtfulPixelSize(s.w,s.h,s.x,s.y,s.known,s.given,s.objective)!=s.doubtful)wrong+=std::string(s.name)+"; ";
                check("doubtful pixel size: ScanImage's 15 with a cell over 8 % of the image, and nothing else",wrong.empty(),wrong);
            }
            // sparsery with the triangle's mask (the active square is across its edge): ROIs found, no pixel outside
            DetectOptions inArea=o;inArea.thresholdScaling=.01;inArea.rawNoiseFloorQuantile=-1;inArea.retainNoiseMaps=false;inArea.area=tri.mask;
            std::vector<float> crop(size_t(nb)*31*31);
            for(int t=0;t<nb;++t)for(int y=0;y<31;++y)std::copy_n(raw.data()+size_t(t)*px+size_t(y)*W,31,crop.data()+(size_t(t)*31+y)*31);
            DetectOutput din;size_t pixels=0,out=0;
            ok=tri.mask&&detect(crop,nb,31,31,0,0,H,W,inArea,din,err);
            if(ok)for(const auto& s:din.stat)for(size_t i=0;i<s.ypix.size();++i){++pixels;out+=!(s.ypix[i]<31&&s.xpix[i]<31&&(*tri.mask)[size_t(s.ypix[i])*31+s.xpix[i]]);}
            check("sparsery inside the detection area only",ok&&!din.stat.empty()&&pixels>0&&out==0,
                  err+" rois "+std::to_string(din.stat.size())+" pixels "+std::to_string(pixels)+" outside "+std::to_string(out));
            auto whole=raw;DetectOutput wrong;std::string sizeErr;
            check("an area mask of another size is refused",tri.mask&&!detect(whole,nb,H,W,0,0,H,W,inArea,wrong,sizeErr)&&sizeErr.find("area")!=std::string::npos,sizeErr);
        }
        for(float& v:c)v*=.1f;
        ok=detect(c,nb,H,W,0,0,H,W,o,dc,err,nullptr,&da.noiseSelf);
        bool floor=ok&&dc.noiseFloorRatioUsed==kDenoiseNoiseFloorMin&&dc.noiseUsed.size()==da.noiseSelf.size();
        for(size_t p=0;p<dc.noiseUsed.size()&&floor;++p)floor=dc.noiseUsed[p]==std::max(dc.noiseSelf[p],float(.25*da.noiseSelf[p]));
        check("adaptive normalization cannot collapse below quarter raw SD",floor,err);
    }
    {
        // A moving invalid stripe (including an acquired all-invalid frame)
        // must not contaminate an observed constant pixel, for any finite method.
        constexpr int W=7,H=5,T=7,px=W*H;
        std::vector<std::vector<uint64_t>> masks(T,std::vector<uint64_t>(H));
        for(int t=0;t<T;++t)for(int y=0;y<H;++y)masks[t][y]=t==4?127ULL:1ULL<<((t+y)%W);
        Reader r=[&](int t,int,float* v){if(t==2)return false;for(int i=0;i<px;++i)v[i]=(masks[t][i/W]>>(i%W)&1)?10000.f:17.f;return true;};
        ObservationReader b=[&](int t,int,std::vector<uint64_t>& v){v=masks[t];return true;};
        for(auto xy:{FilterKind::None,FilterKind::Gaussian,FilterKind::Median})for(auto time:{FilterKind::None,FilterKind::Gaussian,FilterKind::Median,FilterKind::Mean}){
            if(xy==FilterKind::None&&time==FilterKind::None)continue;
            Filters f;f.xy=xy;f.x=f.y=xy==FilterKind::Median?3:1.0;f.time=time;f.t=time==FilterKind::Median||time==FilterKind::Mean?3:1.0;
            FilteredMovie movie;FiniteFilter finite;
            bool ok=movie.build(W,H,T,{0},{0,T},f,r,dir,no,err,{},1,nullptr,nullptr,{}, {}, {},0,0,b)&&
                finite.init(W,H,T,{0},{0,T},f,{},err);
            for(int t=0;t<T&&ok;++t){
                float a[px]{},z[px]{};const bool present=movie.read(t,0,a),random=finite.read(t,0,r,z,b);
                ok=present==random&&present==(t!=2);
                if(present)for(int i=0;i<px;++i)if(!(masks[t][i/W]>>(i%W)&1))ok&=closeEnough(a[i],17)&&a[i]==z[i];
            }
            check("masked finite spatial/time taps exclude invalid and missing samples",ok,err);
        }
        Filters llr;setDenoiseMethod(llr,"wiener",err);FilteredMovie rejected;
        check("LLR explicitly refuses partial observation support",!rejected.build(W,H,T,{0},{0,T},llr,r,dir,no,err,{},1,nullptr,nullptr,{}, {}, {},0,0,b)&&
            err.find("partially invalid")!=std::string::npos,err);
    }
    for(bool odd:{false,true})for(bool partial:{false,true}){
        // The real single-IFD storage and frames.csv must reach both the
        // normal Step 8 reader and the DeepCAD preview export, not merely
        // the projection/statistics API.
        const auto work=dir/(std::string(odd?"single-ifd-odd":"single-ifd-even")+(partial?"-partial":""));fs::create_directory(work);
        std::vector<Member> members;err.clear();
        const int bad=partial?0:4;
        const bool made=singleIfdFilledFixture(work/"movie.tif",odd,members,err,partial);
        bool acquired=made&&members.front().r->T==40&&members.front().r->filledBlocks==1&&members.front().r->filledFound==1;
        if(acquired)for(int t=0;t<40;++t)acquired&=members.front().r->laneAcquired(t,0,0,0)==(t!=bad);
        check("single-IFD filled lane is not acquired",acquired,err);
        if(!acquired)continue;
        PreviewRequest q;q.recording=members.front().r;q.count=40;
        setDenoiseMethod(q.filters,"time-gaussian",err);PreviewResult pv;
        const size_t px=32*32;
        const auto expected=[&](size_t p){return float(4352+16*(p/32)+p%32)-float(q.recording->cfg.adZero);};
        const bool previewed=preview(q,pv,no,err);
        check("RAM/on-demand missing lane and Gaussian temporal parity",previewed&&previewBufferParity(q,err),err);
        for(auto method:{"xy-gaussian","xy-median","time-median"}){
            auto compare=q;setDenoiseMethod(compare.filters,method,err);
            check((std::string("RAM/on-demand ")+method+" pixel/trace parity").c_str(),previewBufferParity(compare,err),err);
        }
        bool shown=previewed&&pv.before.size()==40&&pv.after.size()==40;
        for(int t=0;t<40&&shown;++t){
            if(t==bad){shown&=pv.before[t].empty()&&pv.after[t].empty();continue;}
            shown&=pv.before[t].size()==px&&pv.after[t].size()==px;
            for(size_t p=0;p<px&&shown;++p)shown&=pv.before[t][p]==expected(p)&&std::abs(pv.after[t][p]-expected(p))<.002f;
        }
        if(shown){std::vector<int> counts;const auto trace=previewTrace(pv,true,16,16,1,&counts);
            shown=trace.size()==40&&counts[bad]==0&&!core::finiteBits(trace[bad])&&counts[bad+1]==9;}
        check("single-IFD preview excludes filled center and taps",shown,err);
        const auto input=work/"input.npy",mask=work/"valid.npy";
        std::string fp;json guard;
        bool exported=previewed&&exportDeepCadPreview(q,pv,input,mask,fp,no,err,&guard);
        const auto values=array(input);std::vector<int64_t> shape;std::vector<uint8_t> valid;
        exported=exported&&readNpyAs(mask,"|u1",shape,valid)&&valid.size()==40&&values.size()==40*px&&
            guard["acquired_frames"]==39&&guard["acquisition_missing_frames"]==1&&guard["acquisition_missing_intervals"]==json::array({{bad,bad+1}});
        for(int t=0;t<40&&exported;++t){exported&=valid[t]==(t!=bad);
            for(size_t p=0;p<px&&exported;++p)exported&=values[size_t(t)*px+p]==(t==bad?0.f:expected(p));}
        check("single-IFD DeepCAD preview export excludes filled teacher and input",exported,err);
        RunOptions o;o.motion=RunOptions::kNone;o.fs=10;o.threads=2;o.binSize=5;o.cells=false;
        o.keepBinned=true;o.dataBin=true;o.denoise=false;o.preprocessing.filters=q.filters;
        std::vector<PlaneOutput> planes;
        for(auto scope:{FilterScope::Detect,FilterScope::Signal}){
            o.preprocessing.filters.scope=scope;const auto out=work/(scope==FilterScope::Detect?"detect":"signal");
            const bool ran=runPipeline(members,o,out,planes,report,err,no);
            const auto ops=json::parse(std::ifstream(out/"plane0/ops.json"),nullptr,false);
            const auto bins=array(out/"plane0/binned.npy");
            bool good=ran&&ops.is_object()&&ops["frames_read"]==39&&bins.size()==8*px;
            for(size_t i=0;i<bins.size()&&good;++i)good&=std::abs(bins[i]-expected(i%px))<.002f;
            check("single-IFD Step 8 pipeline omits filled frame and renormalizes bins",good,err);
        }
    }
    {
        // Actual lane-by-lane pipeline; three absent pages with sibling
        // acquired. Scope changes must not change availability or denominators.
        std::vector<Member> ms;bool ok=laneFixture(dir/"partial-lane.tif",ms,err,true);
        check("independent lane acquisition predicate",ok&&ms.front().r->laneAcquired(3,0,0,0)&&!ms.front().r->laneAcquired(3,0,0,1),err);
        RunOptions o;o.motion=RunOptions::kNone;o.fs=10;o.threads=2;o.binSize=5;o.cells=false;o.keepBinned=true;o.dataBin=true;o.planes={1};o.denoise=false;
        std::vector<PlaneOutput> result;
        for(auto method:{"time-gaussian","time-median"})for(auto scope:{FilterScope::Detect,FilterScope::Signal}){
            if(!ok)break;
            setDenoiseMethod(o.preprocessing.filters,method,err);o.preprocessing.filters.scope=scope;
            const auto out=dir/(std::string("partial-")+method+(scope==FilterScope::Detect?"-detect":"-signal"));
            bool ran=runPipeline(ms,o,out,result,report,err,no);
            const auto ops=json::parse(std::ifstream(out/"plane1/ops.json"),nullptr,false);
            const auto bins=array(out/"plane1/binned.npy");
            const float expected=9100.f-float(ms.front().r->cfg.adZero);
            check("partial lane finite pipeline excludes absent frame and renormalizes",ran&&ops.is_object()&&ops["frames_read"]==37&&
                !bins.empty()&&std::all_of(bins.begin(),bins.end(),[&](float v){return closeEnough(v,expected);}),err);
        }
    }
    {
        // A 20k-frame direct-bin job formerly passed a capacity that did
        // not fit the 625 MiB observation mask and transient support.npy.
        const uint64_t old=uint64_t(512)*512*4*(20000+666);
        const uint64_t reserve=uint64_t(64)<<20;
        const auto required=filterScratchBytes(512,512,20000,1,{0,20000},true,false,true,30,666);
        check("direct-bin scratch includes support + packed observation even without motion callback",required>=old+uint64_t(20000)*512*(8+64)&&
            !filterScratchFits(old+reserve,required,reserve)&&filterScratchFits(required+reserve,required,reserve));
        Filters deep;setDenoiseMethod(deep,"deepcad-rt",err);
        deep.deepcad.patchT=deep.deepcad.patchXY=8;deep.deepcad.valFraction=.45;
        FilteredMovie movie;int calls=0;
        Reader r=[&](int,int,float*){++calls;return true;};
        ObservationReader obs=[](int,int,std::vector<uint64_t>& v){v.clear();return true;};
        const uint64_t need=filterScratchBytes(32,32,40,1,{0,40},true,false,true,5,8);
        check("scratch fallback rejects simulated capacity before any frame export",!movie.build(32,32,40,{0},{0,40},deep,r,dir,no,err,
            {},1,nullptr,nullptr,{dir/"cache"},{},{},5,8,obs,need+reserve-1)&&calls==0&&err.find("disk space")!=std::string::npos,err);
    }
    {
        std::vector<Member> ms;bool made=autoLaneFixture(dir/"auto-alternating.tif",ms,err);
        RunOptions o;o.motion=RunOptions::kNone;o.fs=10;o.threads=2;o.binSize=5;
        o.cells=false;o.autoSettings=true;o.denoise=false;o.keepBinned=true;
        setDenoiseMethod(o.preprocessing.filters,"time-gaussian",err);
        std::vector<PlaneOutput> out;
        const auto autoMeta=[&](const fs::path& path,int k){
            const auto j=json::parse(std::ifstream(path/("plane"+std::to_string(k))/"ops.json"),nullptr,false);
            return j.is_object()?j["preprocessing"]["auto_size"]:json::array();
        };
        std::vector<json> single(2);
        for(int k:{0,1}){
            o.planes={k};err.clear();const auto target=dir/("auto-single-"+std::to_string(k));
            bool ran=made&&runPipeline(ms,o,target,out,report,err,no);
            if(ran)single[k]=autoMeta(target,k).at(0);
            check("single lane auto succeeds",ran&&single[k]["acquired_centers"]==20&&single[k]["count_min"]==20,err);
        }
        o.planes={0,1};err.clear();
        const auto target=dir/"auto-both";
        bool ran=made&&runPipeline(ms,o,target,out,report,err,no);
        auto info=ran?autoMeta(target,0):json::array();
        bool equal=ran&&info.size()==2&&info[0]==single[0]&&info[1]==single[1];
        if(ran)std::printf("%s\n",report.c_str());
        check("alternating two-lane auto matches individual counts and size estimates",equal,err);

        // Independent expected masks from the known integer shifts. The
        // filtered movie is sampled without counting its padded center values.
        MotionTable table;table.T=40;table.Z=1;
        auto& pm=table.planes.emplace_back();pm.plane=0;pm.width=pm.height=96;pm.frames.resize(40);
        for(int t=0;t<40;++t){pm.frames[t].ok=true;pm.frames[t].rigid[0]=t%3==1?-3.f:t%3==2?2.f:0.f;}
        const auto file=dir/"auto-moving_motion.json";made=made&&table.save(file,err,true);
        o.motion=RunOptions::kFile;o.preprocessing.motionFile=file;o.preprocessing.filters.scope=FilterScope::Signal;
        const auto moving=dir/"auto-moving";
        ran=made&&runPipeline(ms,o,moving,out,report,err,no);
        info=ran?autoMeta(moving,0):json::array();
        bool correct=ran&&info.size()==2;
        for(int k:{0,1})if(correct){
            PreviewRequest req;req.recording=ms.front().r;req.lane=k;req.motion=true;req.motionFile=file;req.count=40;req.filters=o.preprocessing.filters;
            PreviewResult pv;
            if(!preview(req,pv,no,err)){correct=false;break;}
            const size_t px=96*96;std::vector<double> sum(px);std::vector<int> denom(px);
            for(int t=0;t<40;++t)if(t%2==k){
                const int dx=int(pm.frames[t].rigid[0]);
                for(size_t i=0;i<px;++i)if(int(i%96)+dx>=0&&int(i%96)+dx<96){
                    sum[i]+=pv.after[t][i];++denom[i];
                }
            }
            std::vector<float> expected(px);
            for(size_t i=0;i<px;++i)expected[i]=denom[i]?float(sum[i]/denom[i]):NAN;
            AutoMean actual;
            const Reader read=[&](int t,int,float* dst){if(pv.after[t].empty())return false;std::copy(pv.after[t].begin(),pv.after[t].end(),dst);return true;};
            const ObservationReader obs=[&](int t,int,std::vector<uint64_t>& bits){bits=pv.afterInvalid[t];return true;};
            const bool sampled=sampleAutoMean(96,96,40,k,read,obs,no,actual,err);
            const auto mean=array(moving/("plane"+std::to_string(k))/"meanImg.npy");
            const auto counts=std::minmax_element(denom.begin(),denom.end());
            SizeEstimate expectedSize;
            bool sizeOk=estimateDiameter(expected,96,96,1,1,expectedSize);
            correct&=sampled&&actual.acquired==20&&actual.counts==denom&&actual.mean==expected&&mean==expected&&sizeOk&&
                info[k]["count_min"]==*counts.first&&info[k]["count_max"]==*counts.second&&
                info[k]["acquired_centers"]==20&&info[k]["diameter_um"]==expectedSize.diameterUm&&info[k]["blobs"]==expectedSize.blobs;
            std::printf("  moving Auto lane %d: acquired %d, pixel counts %d..%d, size %.5f um\n",
                k,actual.acquired,*counts.first,*counts.second,expectedSize.diameterUm);
        }
        check("moving support Auto mean/counts/diameter equal observed Run signal",correct,err);
    }
    {
        // A real motion table moves the left border support across a selected
        // ROI. The registered pixel is finite even when it is not observed.
        const auto f=dir/"preview-moving.tif";
        core::PlainTiffWriter w;core::PlainTiffWriter::Layout l;l.width=l.height=32;l.frames=12;
        bool ok=w.open(f,l,err);std::vector<uint16_t> v(32*32);
        for(int t=0;t<12&&ok;++t){for(int y=0;y<32;++y)for(int x=0;x<32;++x)v[y*32+x]=uint16_t(9200+x*20+t*10);
            ok=w.writePage(t,v.data(),err);}
        ok=ok&&w.close(1,err);
        std::vector<Member> ms;ok=ok&&openSession({f},1,ms,err);
        MotionTable m;m.T=12;m.Z=1;
        PlaneMotion p;p.plane=0;p.width=p.height=32;p.frames.resize(12);
        for(int t=0;t<12;++t){p.frames[t].ok=true;p.frames[t].rigid[0]=t%3==1?-6.f:t%3==2?-2.f:0.f;}
        m.planes.push_back(p);const auto table=dir/"preview-moving_motion.json";ok=ok&&m.save(table,err,true);
        PreviewRequest q;if(ok)q.recording=ms.front().r;q.motion=true;q.motionFile=table;q.count=12;
        setDenoiseMethod(q.filters,"time-gaussian",err);PreviewResult previewed;
        ok=ok&&preview(q,previewed,no,err);
        check("moving support raw preview fixture",ok&&previewed.motionApplied,err);
        RunOptions o;o.motion=RunOptions::kFile;o.preprocessing.motionFile=table;o.preprocessing.filters=q.filters;
        o.preprocessing.filters.scope=FilterScope::Signal;o.fs=10;o.threads=2;o.binSize=1;o.denoise=false;o.keepBinned=true;
        RoiInput roi;roi.plane=0;
        for(int y=15;y<=17;++y)for(int x=0;x<=2;++x){roi.xpix.push_back(x);roi.ypix.push_back(y);}
        o.rois={roi};std::vector<PlaneOutput> out;
        ok=ok&&runPipeline(ms,o,dir/"preview-moving-run",out,report,err,no);
        const auto F=array(dir/"preview-moving-run"/"plane0"/"F.npy");
        if(ok&&F.size()==12)std::printf("  RUN F t=0,1,2 = %.6f %.6f %.6f\n",F[0],F[1],F[2]);
        check("moving support fixed ROI run fixture",ok&&F.size()==12&&!core::finiteBits(F[1]),err);
        std::vector<int> beforeCount,afterCount,meanCount;
        const auto before=previewTrace(previewed,false,1,16,1,&beforeCount);
        const auto after=previewTrace(previewed,true,1,16,1,&afterCount);
        const auto mean=previewMean(previewed,true,0,12,&meanCount);
        const auto runMean=array(dir/"preview-moving-run"/"plane0"/"meanImg.npy");
        bool traces=ok&&before.size()==12&&after.size()==F.size()&&mean==runMean;
        for(int t=0;t<12&&traces;++t){
            traces&=beforeCount[t]==9&&afterCount[t]==(t%3==1?0:t%3==2?3:9)&&
                (core::finiteBits(F[t])?std::abs(F[t]-after[t])<.001f:!core::finiteBits(after[t]));
        }
        const auto one=previewMean(previewed,true,1,1);
        check("RAM and on-demand motion + temporal Gaussian, partial mask and trace bit parity",previewBufferParity(q,err),err);
        check("preview displayed ROI and mean equal signal Run; no observation is NaN",traces&&
            !core::finiteBits(one[16*32+1])&&meanCount[16*32+1]==4,err);
        if(traces)std::printf("  preview ROI counts %d,%d,%d, trace %.6f %f %.6f\n",
            afterCount[0],afterCount[1],afterCount[2],after[0],after[1],after[2]);

        // DeepCAD display reads full input/output files, but must use the
        // actual geometric mask rather than the conservative network spans.
        const auto deepDir=dir/"preview-native";fs::create_directories(deepDir);
        const auto input=deepDir/"input.npy",mask=deepDir/"valid.npy",output=deepDir/"output.npy";
        std::string fp;
        bool native=ok&&exportDeepCadPreview(q,previewed,input,mask,fp,no,err);
        if(native){
            fs::copy_file(input,output);
            q.deepcadInput=input;q.deepcadOutput=output;q.deepcadMask=fs::exists(deepDir/"acquired.npy")?deepDir/"acquired.npy":mask;
            q.deepcadMotionIdentity=previewed.motionIdentity;q.deepcadSourceIdentity=previewed.sourceIdentity;
            PreviewResult replay;
            native=preview(q,replay,no,err)&&replay.beforeInvalid==previewed.afterInvalid&&replay.afterInvalid==previewed.afterInvalid&&
                !core::finiteBits(previewTrace(replay,true,1,16,1)[1]);
        }
        check("DeepCAD preview reuses actual registered observation support",native,err);
        if(native)check("RAM and on-demand mapped DeepCAD output and mask bit parity",previewBufferParity(q,err),err);

    }
    Filters f;f.xy=FilterKind::Gaussian;f.x=1.25;f.y=.7;
    float a[9]={-3,-3,-3,-3,-3,-3,-3,-3,-3},b[9]{};
    spatialFilter(3,3,f,a,b);check("Gaussian DC, including negative values",std::all_of(b,b+9,[](float v){return closeEnough(v,-3);}));
    f.xy=FilterKind::Median;f.x=f.y=3; a[0]=a[1]=a[2]=a[3]=99;
    spatialFilter(3,3,f,a,b);check("true 2D median",closeEnough(b[4],-3));
    f.time=FilterKind::Median;f.t=2;
    check("even temporal window rejected",!f.valid(err));err.clear();
    f={};f.time=FilterKind::Mean;f.t=3;
    const Reader reader=[](int t,int,float* a){if(t==1)return false;*a=t<4?float(t):100.f+t;return true;};
    {
        FilteredMovie m;
        bool ok=m.build(1,1,8,{0},{0,4,8},f,reader,dir,no,err);
        check("build temporal movie",ok,err);
        if(ok){float v;check("missing center stays missing",!m.read(1,0,&v));
            check("missing neighbor omitted",m.read(2,0,&v)&&closeEnough(v,2.5f));
            check("member boundary truncated",m.read(3,0,&v)&&closeEnough(v,2.5f)&&m.read(4,0,&v)&&closeEnough(v,104.5f));
            check("temporal end renormalized",m.read(7,0,&v)&&closeEnough(v,106.5f));}
    }
    for(FilterKind k:{FilterKind::Gaussian,FilterKind::Median}){
        f.time=k;f.t=k==FilterKind::Gaussian?1.:3.;FilteredMovie m;
        float v=0;
        check(k==FilterKind::Gaussian?"Gaussian temporal boundary":"median temporal boundary",
            m.build(1,1,8,{0},{0,4,8},f,reader,dir,no,err)&&m.read(3,0,&v)&&v>=2&&v<=3&&m.read(4,0,&v)&&v>=104&&v<=107,err);
    }
    // Compare random bounded diagnostic windows to the old movie, including
    // time and spatial combinations, separate lane models, missing neighbours,
    // and cuts which fall inside a temporal window.
    {
        const std::vector<int> planes{0,3},cuts{0,5,9,15};
        const Reader raw=[](int t,int p,float* a){
            if((p==0&&t==4)||(p==3&&(t==5||t==13)))return false;
            for(int i=0;i<35;++i)a[i]=float((t<5?0:t<9?100:200)+p*7+(i*i+t*13)%29-15);
            return true;
        };
        ShotNoise models[3]={{1,-20},{2,50},{3,100}};
        ShotModel shot=[&](int,int s){return &models[s];};
        for(const char* method:{"xy-gaussian","xy-median","time-gaussian","time-median","gat-xy-median","gat-time-gaussian"}){
            Filters f;setDenoiseMethod(f,method,err);
            if(!f.gat&&f.xy!=FilterKind::None){f.time=FilterKind::Mean;f.t=3;}
            FilteredMovie old;FiniteFilter finite;
            bool ok=old.build(7,5,15,planes,cuts,f,raw,dir,no,err,shot)&&finite.init(7,5,15,planes,cuts,f,shot,err);
            for(int p:planes)for(int t=14;t>=0&&ok;--t){
                float a[35],b[35];const bool expected=old.read(t,p,a),actual=finite.read(t,p,raw,b);
                ok=expected==actual&&(!actual||std::memcmp(a,b,sizeof a)==0);
            }
            check(method,ok,err);
        }
    }
    // Raw Poisson observations with a known effective offset. No registered
    // data is supplied to the calibration; invalid support is excluded.
    {
        constexpr int W=128,H=128,T=128;
        std::mt19937 rng(42);
        std::vector<float> frames(size_t(T)*W*H);
        for(int t=0;t<T;++t)for(int y=0;y<H;++y)for(int x=0;x<W;++x){
            std::poisson_distribution<int> p(10.+x*1.5);
            frames[(size_t(t)*H+y)*W+x]=float(2*p(rng)-20);
        }
        Reader raw=[&](int t,int,float* v){std::copy_n(frames.data()+size_t(t)*W*H,W*H,v);return true;};
        ShotNoise noise;json model;
        bool ok=calibrateShotNoise(W,H,0,T,0,raw,[](int,int x,int){return x>5;},noise,model,no,err);
        check("raw effective gain and offset",ok&&std::abs(noise.gain-2)<.35&&std::abs(noise.offset+20)<20,err);
        if(ok){
            Anscombe g({2,-20});
            check("Anscombe exact zero-count inverse and high-count continuity",
                std::abs(g.inverse(g.forward(-20))+20)<1e-3f&&std::abs(g.inverse(g.forward(20000))-20000)<3.f);
        }
        Filters med;
        check("GAT median selector",setDenoiseMethod(med,"gat-xy-median",err)&&med.gat&&med.xy==FilterKind::Median,err);
        ShotNoise a{2,-20},b{4,50};
        ShotModel shot=[&](int,int s){return s==0?&a:&b;};
        FilteredMovie movie;
        float v[9]{};
        check("GAT requires calibration",!movie.build(3,3,8,{0},{0,4,8},med,reader,dir,no,err));
        Reader r=[](int t,int,float* p){if(t==1)return false;std::fill_n(p,9,t<4?20.f:200.f);return true;};
        check("GAT member models and missing validity",movie.build(3,3,8,{0},{0,4,8},med,r,dir,no,err,shot)&&
            !movie.read(1,0,v)&&movie.read(0,0,v)&&std::abs(v[0]-20)<2&&movie.read(4,0,v)&&std::abs(v[0]-200)<3,err);
    }
    // LLR/Wiener is the same core as --denoise-test; test the new
    // materialization/validity route, including member boundaries.
    for(const char* method:{"wiener","mp-hard","optimal","gat-mp"}){
        Filters llr;check("LLR method selector",setDenoiseMethod(llr,method,err),err);
        ShotNoise model{1,0};
        Reader r=[](int t,int,float* p){if(t==1)return false;for(int i=0;i<64;++i)p[i]=float((t<4?20:100)+(t+i*i)%7);return true;};
        FilteredMovie movie;json d=json::array();float v[64]{};
        check(method,movie.build(8,8,8,{0},{0,4,8},llr,r,dir,no,err,[&](int,int){return &model;},1,&d)&&
            d.size()==2&&!movie.read(1,0,v)&&movie.read(3,0,v)&&v[0]<60&&movie.read(4,0,v)&&v[0]>60,err);
    }
    json diag;
    const bool nd=noiseDiagnostic(3,2,{0,4,8},10,[](int t,int,float* v){for(int i=0;i<6;++i)v[i]=float((t*t+i)%7);return true;},0,
        [](int,int x,int){return x>0;},1,dir/"noise",diag,no,err);
    const auto var=array(dir/"noise_variance.npy");
    check("noise diagnostic support and member cuts",nd&&diag.at("pairs")==4&&var.size()==6&&std::isnan(var[0])&&std::isfinite(var[1]),err);
    {
        MotionTable m;m.T=4;m.Z=2;PlaneMotion p;p.width=p.height=32;p.frames.resize(8);p.frames[0].ok=true;m.planes={p};
        check("motion geometry rejects alongZ on time series",!([&]{MotionTable t=m;t.Z=1;t.alongZ=true;return t.validateGeometry(4,1,err);}()));
        check("time interpolation rejects unmeasured Z line",m.validateGeometry(4,2,err)&&!m.validateChannel(0,0,32,32,err)&&err.find("Z line 1")!=std::string::npos,err);
        m.alongZ=true;
        check("Z interpolation rejects unmeasured time line",!m.validateChannel(0,0,32,32,err)&&err.find("time line 1")!=std::string::npos,err);
        m.alongZ=false;m.planes[0].frames[1].ok=true;
        check("one measured shift per axis line is sufficient",m.validateGeometry(4,2,err)&&m.validateChannel(0,0,32,32,err),err);
        core::PlainTiffWriter w;core::PlainTiffWriter::Layout l;l.width=l.height=32;l.slices=2;l.frames=4;
        const auto input=dir/"motion-multi-z.tif",table=dir/"motion-multi-z.json";
        std::vector<uint16_t> a(1024,9200);bool ok=w.open(input,l,err);
        for(int i=0;i<8&&ok;++i)ok=w.writePage(i,a.data(),err);
        ok=ok&&w.close(2,err);
        ExportArgs ex;ex.mc=3;ex.mcFile=table;
        m.planes[0].frames[1].ok=false;
        check("export rejects table with unmeasured Z line",ok&&m.save(table,err,true)&&exportCheck(input,dir/"bad-multi-z.tif",ex,{})!=0,err);
        m.planes[0].frames[1].ok=true;
        check("export accepts measured per-line table",ok&&m.save(table,err,true)&&exportCheck(input,dir/"good-multi-z.tif",ex,{})==0,err);
        const auto time=dir/"motion-time-axis.tif";ok=tiff(time,err);m.T=12;m.Z=1;m.alongZ=true;m.planes[0].frames.assign(12,PlaneMotion::Shift{});m.planes[0].frames[0].ok=true;
        check("export rejects wrong along_z on actual time series",ok&&m.save(table,err,true)&&exportCheck(time,dir/"bad-time-axis.tif",ex,{})!=0,err);
    }
    MotionTable mt;mt.T=1;mt.Z=1;mt.scanFingerprint="scan-id";PlaneMotion pm;pm.width=pm.height=3;pm.frames.resize(1);pm.frames[0].ok=true;pm.frames[0].rigid[0]=.2537f;mt.planes.push_back(pm);
    check("save fingerprinted motion",mt.save(dir/"m.json",err),err);
    for(const auto* ext:{"m.json","m.f32"}){MotionTable got;bool ok=got.load(dir/ext,err);float x[9]={0,1,2,0,1,2,0,1,2};
        check("motion fingerprint and exact fractional float shift",ok&&got.scanFingerprint==mt.scanFingerprint&&got.planes[0].frames[0].rigid[0]==pm.frames[0].rigid[0]&&got.applyFloat(0,0,0,0,3,3,x,b)&&!closeEnough(b[4],std::round(b[4])),err);}
    fs::remove(dir/"m.f32");MotionTable mj;
    check("fingerprinted JSON preserves full shift precision without cache",mj.load(dir/"m.json",err)&&mj.planes[0].frames[0].rigid[0]==pm.frames[0].rigid[0],err);
    {
        MotionTable guarded;guarded.T=3;guarded.Z=1;PlaneMotion p;p.width=p.height=3;p.frames.resize(3);
        p.frames[0].ok=p.frames[2].ok=true;p.frames[0].rigid[0]=p.frames[2].rigid[0]=.25f;
        guarded.planes.push_back(p);int32_t rows[6]{};
        bool ok=deepCadMotionSupport(&guarded,nullptr,0,0,0,0,3,3,1,rows);
        core::motion::Result s;bool measured=true;
        check("DeepCAD rigid support excludes repeated edge and interpolated frame",ok&&rows[0]==0&&rows[1]==2&&rows[5]==2&&
            guarded.shiftForLane(0,0,1,0,3,3,s,&measured)&&!measured&&!deepCadMotionSupport(&guarded,nullptr,0,0,1,0,3,3,1,rows));
        auto& m=guarded.planes[0];m.bx=m.by=1;m.cx=m.cy={1.f};m.frames[0].dx={1.f};m.frames[0].dy={-1.f};
        ok=deepCadMotionSupport(&guarded,nullptr,0,0,0,0,3,3,1,rows);
        check("DeepCAD support follows nonrigid total shifts",ok&&rows[0]==0&&rows[1]==0&&rows[2]==0&&rows[3]==2&&rows[5]==2);
    }
    {
        MotionTable cubic;cubic.T=3;cubic.Z=1;cubic.opt.interpolation=core::motion::Interpolation::Bicubic;
        PlaneMotion p;p.width=p.height=8;p.frames.resize(3);p.frames[0].ok=p.frames[2].ok=true;
        p.frames[0].rigid[0]=p.frames[2].rigid[0]=.2537f;cubic.planes.push_back(p);
        int32_t rows[16]{};bool ok=deepCadMotionSupport(&cubic,nullptr,0,0,0,0,8,8,1,rows);
        check("DeepCAD cubic teacher guard excludes repeated nonzero edge taps",ok&&rows[0]==1&&rows[1]==6&&rows[14]==1&&rows[15]==6);
        MotionTable replay;const auto file=dir/"bicubic-motion.json";
        ok=cubic.save(file,err,true)&&replay.load(file,err);
        core::Frame f,a,b;f.width=f.height=8;f.channels=1;f.pixels.resize(64);
        for(int i=0;i<64;++i)f.pixels[i]=int16_t(i*i%53);
        f.initInvalid();f.markInvalid(28,0);core::motion::ThreadPool pool(1);
        check("Frozen bicubic mode and full shifts replay exact pixels and support",ok&&
            replay.opt.interpolation==core::motion::Interpolation::Bicubic&&cubic.apply(0,0,0,f,a,pool)&&replay.apply(0,0,0,f,b,pool)&&
            a.pixels==b.pixels&&a.invalid==b.invalid&&replay.planes[0].frames[0].rigid[0]==.2537f,err);
        core::motion::Result shift;cubic.shiftForLane(0,0,0,0,8,8,shift);
        std::vector<uint8_t> src(64,1),support(64);src[28]=0;
        core::motion::supportShiftsFloat(8,8,shift,support.data(),cubic.opt.interpolation,src.data());
        bool same=true;for(size_t i=0;i<64;++i)same&=bool(support[i])==a.isValidIdx(i);
        check("Bicubic float observation support agrees with Frame::invalid",same);
    }
    AlignTable at;at.scanFingerprint="moving";at.referenceFingerprint="reference";at.reference="day1";at.types={"mean"};
    PlaneAlign pa;pa.r.H=pa.r.W=3;pa.r.types=1;pa.map=core::dayalign::makeMap(pa.r);at.planes.push_back(pa);AlignTable ar;
    check("align fingerprint round trip",at.save(dir/"a.json",err)&&ar.load(dir/"a.json",err)&&ar.scanFingerprint==at.scanFingerprint&&ar.referenceFingerprint==at.referenceFingerprint,err);
    {
        // A legacy cache created by the scan-enabled viewer before the
        // coordinate-specific filenames were introduced.
        const auto folder=dir/"legacy-motion",file=folder/"jitter.tif";
        fs::create_directory(folder);
        bool ok=motionFixture(file,err)&&s2pview::setPlanesByFrame({file},2,err);
        check("legacy motion fixture (two paths)",ok,err);
        if(ok){
            const auto cache=folder/"_cached"/"planes_by_frame_2";
            fs::create_directories(cache);
            const auto legacy=cache/"jitter_motion.json";
            MotionTable bad;bad.T=80;bad.Z=1;bad.scanFingerprint="62aee13f71234567";
            for(int path=0;path<2;++path){
                PlaneMotion p;p.plane=path;p.width=p.height=96;p.frames.resize(80);
                for(auto& s:p.frames){s.ok=true;s.rigid[0]=3.f;}
                bad.planes.push_back(p);
            }
            check("legacy cache fixture saved",bad.save(legacy,err),err);
            ::s2p::Source raw,source;
            s2pview::Motion opts;opts.mode=s2pview::Motion::kNone;
            const bool rawOk=s2pview::prepare(file,opts,raw,report,err,no,nullptr);
            opts.mode=s2pview::Motion::kFile;opts.file=legacy;bool fileError=false;
            const bool accepted=s2pview::prepare(file,opts,source,report,err,no,nullptr,1,&fileError);
            if(accepted&&rawOk){
                std::vector<float> x(96*96),y(x.size());
                const bool same=raw.frame(2,{0},{x.data()})&&source.frame(2,{0},{y.data()})&&x==y;
                std::printf("  REPRO: legacy File accepted scan table, raw frame exact=%d\n",same);
            }
            check("legacy explicit File rejects a scan-coordinate motion table",!accepted&&fileError&&err.find("scan")!=std::string::npos,err);
            // Reset the bad cache for both Auto and Measure. They must not
            // inherit its fingerprint, and both paths must be registered.
            for(int mode:{s2pview::Motion::kAuto,s2pview::Motion::kMeasure}){
                const auto alternate=cache/"jitter_raw_motion.json";
                std::error_code ec;fs::remove(alternate,ec);auto binary=alternate;binary.replace_extension(".f32");fs::remove(binary,ec);
                bad.save(legacy,err);const auto original=bytes(legacy),originalBinary=bytes(cache/"jitter_motion.f32");
                opts.file.clear();opts.mode=mode;opts.nonrigid=false;
                report.clear();err.clear();
                ::s2p::Progress measured;
                const bool prepared=s2pview::prepare(file,opts,source,report,err,no,&measured);
                check("Raw motion progress counts both paths",prepared&&measured.stage()=="Motion correction"&&
                      measured.total==160&&measured.done==160);
                MotionTable recovered;
                const bool loaded=prepared&&recovered.load(fs::u8path(source.motionFile),err);
                bool moved=false;
                if(loaded&&rawOk)for(int path=0;path<2;++path)for(int t=0;t<5;++t){
                    std::vector<float> x(96*96),y(x.size());
                    moved|=raw.frame(t,{path},{x.data()})&&source.frame(t,{path},{y.data()})&&x!=y;
                }
                check(mode==s2pview::Motion::kAuto?"legacy Auto remeasures raw coordinates":"legacy Measure clears scan fingerprint",
                    loaded&&recovered.fullPrecision&&!recovered.recordingFingerprint.empty()&&recovered.scanFingerprint.empty()&&recovered.plane(0)&&recovered.plane(1)&&moved&&
                    bytes(legacy)==original&&bytes(cache/"jitter_motion.f32")==originalBinary&&fs::u8path(source.motionFile)==alternate,report+err);
            }
            // New scan cache writes cannot overwrite the recovered raw table.

            std::vector<Member> ms;
            ok=neo2p::openSession({file},2,ms,err);
            check("open split recording for cache/rollback tests",ok,err);
            if(ok){
                const auto& rr=*ms.front().r;
                const auto rawCache=motionCacheFile(rr,"jitter");
                const auto rawBytes=bytes(rawCache);
                {
                    s2pview::Motion cached;cached.mode=s2pview::Motion::kCache;
                    ::s2p::Source replay;std::string log,why;
                    std::vector<float> first(96*96),second(first.size());
                    check("Viewer cache reuses exact raw shifts without measuring",s2pview::prepare(file,cached,replay,log,why,no,nullptr)&&
                        replay.motionTable&&replay.motionTable->recordingFingerprint==motionRecordingFingerprint(rr)&&
                        source.frame(7,{1},{first.data()})&&replay.frame(7,{1},{second.data()})&&first==second&&
                        log.find("motion correction measured")==std::string::npos&&bytes(rawCache)==rawBytes,why);
                    if(replay.motionTable){
                        const auto& m=*replay.motionTable;
                        check("Viewer rejects another recording of identical size",!matchesMotionCache(m,rr.T,rr,"other",{},why));
                        check("Viewer rejects a different scan calibration",!matchesMotionCache(m,rr.T,rr,m.recordingFingerprint,"other",why));
                    }
                }
                const auto scanCache=motionCacheFile(rr,"jitter",bad.scanFingerprint,true);
                check("raw and scan motion cache paths differ",scanCache!=rawCache&&bad.save(scanCache,err)&&
                    motionCacheFile(rr,"jitter",bad.scanFingerprint)==scanCache&&bytes(rawCache)==rawBytes,err);

                // GUI legacy sources freeze their applied motion table in
                // the result, even if the cache is replaced afterwards.
                auto binaryInput=rawCache;binaryInput.replace_extension(".f32");
                s2pview::Motion fromBinary;fromBinary.mode=s2pview::Motion::kFile;fromBinary.file=binaryInput;
                const bool binaryPrepared=s2pview::prepare(file,fromBinary,source,report,err,no,nullptr);
                check("legacy explicit raw F32 input remains usable",binaryPrepared,err);
                ::s2p::RunOptions legacyRun;legacyRun.fs=30;legacyRun.binSize=4;legacyRun.threads=2;legacyRun.planes={0};
                std::vector<::s2p::PlaneResult> legacyOut;
                const auto legacyDir=dir/"legacy-result";
                bool ran=::s2p::run(source,legacyRun,legacyDir,legacyOut,report,err,no);
                json legacyOps;std::ifstream lf(legacyDir/"plane0/ops.json");if(lf)lf>>legacyOps;
                const auto frozen=fs::u8path(legacyOps.is_object()?legacyOps.value("motion_file",std::string()):std::string());
                const auto previous=bytes(frozen);
                auto frozenBinary=frozen;frozenBinary.replace_extension(".f32");const auto previousBinary=bytes(frozenBinary);
                MotionTable rawTable;if(rawTable.load(rawCache,err)){rawTable.planes[0].frames[0].rigid[0]+=10;rawTable.save(rawCache,err);}
                check("legacy result motion is a frozen snapshot",ran&&binaryPrepared&&frozen.extension()==".json"&&!previous.empty()&&!previousBinary.empty()&&
                    frozen!=rawCache&&bytes(frozen)==previous&&bytes(frozenBinary)==previousBinary,err);

                // Raw explicit input with sub-hundredth shifts (the old JSON
                // format accepts them even without its full_precision tag).
                const auto preciseInput=dir/"precise-input.json";
                MotionTable precise;precise.T=80;precise.Z=1;precise.fullPrecision=true;
                PlaneMotion pm;pm.width=pm.height=96;pm.frames.resize(80);
                for(auto& sh:pm.frames){sh.ok=true;sh.rigid[0]=0.2537f;sh.rigid[1]=-0.1179f;}
                precise.planes.push_back(pm);
                bool wrote=precise.save(preciseInput,err);
                if(wrote){
                    std::ifstream f(preciseInput);auto j=json::parse(f);f.close();
                    j.erase("full_precision");std::ofstream out(preciseInput);out<<j.dump();
                }
                auto loadOpsAt=[](const fs::path& path){std::ifstream f(path/"plane0/ops.json");return json::parse(f,nullptr,false);};
                auto preciseReplay=[&](const json& j){
                    if(!j.is_object())return false;
                    auto file=fs::u8path(j.value("motion_file",std::string()));
                    auto binary=file;binary.replace_extension(".f32");
                    MotionTable restored;
                    const auto text=json::parse(bytes(file),nullptr,false);
                    return text.is_object()&&text.value("full_precision",false)&&
                        text["planes"][0]["frames"][0][0].get<float>()==0.2537f&&
                        restored.load(binary,err)&&restored.plane(0)&&restored.plane(0)->frames[0].rigid[0]==0.2537f;
                };
                RunOptions exactCli;exactCli.fs=30;exactCli.threads=1;exactCli.planes={0};exactCli.cells=false;exactCli.dataBin=true;
                exactCli.motion=RunOptions::kFile;exactCli.preprocessing.motionFile=preciseInput;
                const auto exactA=dir/"exact-cli",exactB=dir/"exact-cli-replay";
                std::vector<PlaneOutput> exactOut;
                bool exactOk=wrote&&runPipeline(ms,exactCli,exactA,exactOut,report,err,no);
                auto exactOps=loadOpsAt(exactA);
                if(exactOps.is_object())exactCli.preprocessing.motionFile=fs::u8path(exactOps.value("motion_file",std::string()));
                const bool exactSecond=exactOk&&runPipeline(ms,exactCli,exactB,exactOut,report,err,no);
                const auto cliMovie=bytes(exactA/"plane0/data.bin");
                check("raw CLI provenance keeps exact float shifts and registered movie",exactSecond&&preciseReplay(exactOps)&&
                    !cliMovie.empty()&&bytes(exactB/"plane0/data.bin")==cliMovie,err);
                s2pview::Motion exactMotion;exactMotion.mode=s2pview::Motion::kFile;exactMotion.file=preciseInput;exactMotion.paths={0};
                ::s2p::Source exactSrc;
                legacyRun.writeBin=true;
                const auto exactG=dir/"exact-gui",exactH=dir/"exact-gui-replay";
                exactOk=s2pview::prepare(file,exactMotion,exactSrc,report,err,no,nullptr)&&
                    ::s2p::run(exactSrc,legacyRun,exactG,legacyOut,report,err,no);
                auto exactGuiOps=loadOpsAt(exactG);
                if(exactGuiOps.is_object())exactMotion.file=fs::u8path(exactGuiOps.value("motion_file",std::string()));
                const bool exactGuiSecond=exactOk&&s2pview::prepare(file,exactMotion,exactSrc,report,err,no,nullptr)&&
                    ::s2p::run(exactSrc,legacyRun,exactH,legacyOut,report,err,no);
                const auto guiMovie=bytes(exactG/"plane0/data.bin");
                check("raw GUI provenance keeps exact float shifts and registered movie",exactGuiSecond&&preciseReplay(exactGuiOps)&&
                    !guiMovie.empty()&&bytes(exactH/"plane0/data.bin")==guiMovie,err);
                MotionSelection selected;
                check("raw GUI implicit File selects the current exact result",PreviousResults(exactG).motion(ms,{0},"",{},selected,err)&&
                    selected.source==MotionFileSource::SelectedResult&&selected.file==fs::u8path(exactGuiOps.value("motion_file",std::string()))&&selected.table&&
                    selected.table->plane(0)->frames[0].rigid[0]==0.2537f,err);
                // Actual raw GUI runner: a subset rerun and Undo only move
                // plane folders; each plane's immutable provenance must survive.
                ::s2p::Source rawSrc;rawSrc.rawMembers=std::make_shared<const std::vector<Member>>(ms);
                rawSrc.W=96;rawSrc.H=96;rawSrc.T=80;rawSrc.fs=30;rawSrc.xbin=1;
                ::s2p::RunOptions opt;opt.fs=30;opt.threads=1;opt.binSize=4;opt.keepBinned=true;opt.writeBin=true;
                opt.preprocessing.scan=ScanMode::Auto;opt.preprocessing.manualScan={true,0,.9};
                opt.rawMotion=::s2p::RunOptions::RawMotion::Measure;opt.rawMotionOptions.nonrigid=false;
                const auto runDir=dir/"raw-gui-artifacts";
                std::vector<::s2p::PlaneResult> results;
                auto readOps=[&](int plane){std::ifstream f(runDir/fs::u8path("plane"+std::to_string(plane))/"ops.json");return json::parse(f,nullptr,false);};
                auto refs=[&](const json& ops){
                    std::map<fs::path,std::string> contents;
                    if(!ops.is_object())return contents;
                    for(const auto* key:{"scan_calibration_file","motion_file","alignment_file"}){
                        const auto file=fs::u8path(ops.value(key,std::string()));
                        if(file.empty())continue;
                        contents[file]=bytes(file);
                        if(std::string(key)=="motion_file"){auto bin=file;bin.replace_extension(".f32");contents[bin]=bytes(bin);}
                    }
                    return contents;
                };
                auto unchanged=[](const auto& refs){
                    return refs.size()>=3&&std::all_of(refs.begin(),refs.end(),[](const auto& item){return !item.second.empty()&&bytes(item.first)==item.second;});
                };
                err.clear();report.clear();
                const auto rawBeforeScan=bytes(rawCache);
                ::s2p::Progress planeProgress;
                ran=::s2p::run(rawSrc,opt,runDir,results,report,err,no,&planeProgress);
                check("raw GUI first run saves scan and both motion paths",ran&&results.size()==2,err);
                check("Last plane completes progress",ran&&planeProgress.total==2&&planeProgress.done==2);
                {   // The stages kept with the report's length then (the window's log puts each stage's lines under it)
                    const auto stages=planeProgress.stages();
                    auto find=[&](const char* name){for(const auto& s:stages)if(s.stage==name)return s.reportAt;return std::string::npos;};
                    const size_t pass=find("Reading (binning)"),summary=find("Run summary");
                    bool ordered=!stages.empty();
                    for(size_t k=1;k<stages.size();++k)ordered=ordered&&stages[k].reportAt>=stages[k-1].reportAt&&stages[k].start>=stages[k-1].start;
                    check("Run stages keep ordered report offsets",ran&&ordered&&pass<summary&&summary<=report.size());
                    check("Run summary stage holds the pass's timing line",ran&&summary<=report.size()&&report.find("the pass ",summary)!=std::string::npos);
                }
                if(ran&&results.size()==2){
                    auto old1=readOps(1);const auto oldRefs=refs(old1);
                    const auto rootScan=bytes(runDir/"scan_calibration.json");
                    const auto aliasName=compatibilityName(ms.front().e.name+"_scan-"+old1.at("preprocessing").at("scan_fingerprint").get<std::string>()+"_motion.json");
                    const auto rootMotion=bytes(runDir/fs::u8path(aliasName));
                    {
                        // Use the main viewer's actual scan and motion readers, then
                        // measure a different two-pass table as Compute would.
                        const auto id=old1.at("preprocessing").at("scan_fingerprint").get<std::string>();
                        const auto saved=motionCacheFile(rr,ms.front().e.name,id);
                        const auto recordingId=motionRecordingFingerprint(rr);
                        std::string why,log;
                        auto sc=ViewScan::load(rr,fs::u8path(old1.at("scan_calibration_file").get<std::string>()),why);
                        MotionTable shown;
                        const bool loaded=sc&&sc->id()==id&&shown.load(saved,why)&&shown.fullPrecision&&
                            matchesMotionCache(shown,rr.T,rr,recordingId,sc->id(),why)&&shown.plane(0)&&shown.plane(1);
                        check("Extraction publishes exact shifts for the matching viewer scan",loaded&&
                            bytes(saved)==bytes(fs::u8path(old1.at("motion_file").get<std::string>())),why);
                        check("A scan-corrected Run preserves the raw cache",!rawBeforeScan.empty()&&bytes(rawCache)==rawBeforeScan);
                        if(loaded){
                            std::vector<::s2p::PlaneResult> replay;
                            auto partial=opt;partial.planes={0};
                            MotionTable both;
                            check("Measuring a subset preserves other compatible viewer paths",
                                ::s2p::run(rawSrc,partial,dir/"partial-share",replay,log,why,no)&&both.load(saved,why)&&
                                both.plane(0)&&both.plane(1),why);
                            core::motion::ThreadPool pool(2);
                            std::atomic<int> done{0};
                            shown.opt.passes=2;
                            const bool computed=sc->measure(rr,0,shown.opt,{{}},pool,shown.planes,no,why,&done)&&
                                shown.save(saved,why,true,recordingId);
                            check("Viewer Compute counts every scan pass",computed&&done==2*rr.T,why);
                            auto reuse=opt;reuse.planes={0};reuse.rawMotion=::s2p::RunOptions::RawMotion::Cache;
                            const auto target=dir/"viewer-cache-replay";
                            const auto measured=bytes(saved);
                            log.clear();why.clear();
                            const bool used=computed&&::s2p::run(rawSrc,reuse,target,replay,log,why,no);
                            std::ifstream fileIn(target/"plane0/ops.json");const auto op=json::parse(fileIn,nullptr,false);
                            check("Extraction uses the viewer's two-pass table without measuring",used&&op.is_object()&&
                                log.find("recording cache")!=std::string::npos&&log.find("motion correction measured")==std::string::npos&&
                                bytes(fs::u8path(op.value("motion_file",std::string())))==measured&&bytes(saved)==measured,why);
                            reuse.planes={1};log.clear();why.clear();
                            check("Viewer cache does not silently measure a missing path",!::s2p::run(rawSrc,reuse,target,replay,log,why,no)&&
                                why.find("viewer motion cache")!=std::string::npos&&bytes(saved)==measured,why);
                            reuse.planes={0};reuse.rawMotion=::s2p::RunOptions::RawMotion::Auto;
                            reuse.rawMotionOptions=shown.opt;log.clear();why.clear();
                            check("Auto finds matching Compute in a fresh output folder",::s2p::run(rawSrc,reuse,dir/"viewer-cache-auto",replay,log,why,no)&&
                                log.find("recording cache")!=std::string::npos&&log.find("motion correction measured")==std::string::npos,why);
                        }
                    }
                    // A File replay creates a different immutable filename
                    // but exactly the same table. It must remain possible
                    // to select both paths, without asking unnecessarily.
                    opt.planes={1};opt.rawMotion=::s2p::RunOptions::RawMotion::File;
                    const bool sameReplay=::s2p::run(rawSrc,opt,runDir,results,report,err,no);
                    MotionSelection together;
                    check("identical separately frozen tables are not ambiguous",sameReplay&&
                        PreviousResults(runDir).motion(ms,{0,1},readOps(0).at("preprocessing").at("scan_fingerprint").get<std::string>(),
                            {},together,err)&&together.source==MotionFileSource::SelectedResult&&together.table&&
                            together.table->plane(0)&&together.table->plane(1),err);
                    if(sameReplay)old1=readOps(1);
                    opt.rawMotion=::s2p::RunOptions::RawMotion::Measure;
                    opt.planes={0};
                    opt.rawMotionOptions.nonrigid=true;opt.rawMotionOptions.block=32;
                    err.clear();report.clear();
                    ran=::s2p::run(rawSrc,opt,runDir,results,report,err,no);
                    MotionTable original;const bool full=original.load(fs::u8path(old1.at("motion_file").get<std::string>()),err)&&original.plane(0)&&original.plane(1);
                    check("partial raw rerun keeps old two-path motion and calibration",ran&&readOps(1)==old1&&unchanged(oldRefs)&&full&&
                        bytes(runDir/"scan_calibration.json")==rootScan&&
                        !rootMotion.empty()&&bytes(runDir/fs::u8path(aliasName))==rootMotion,err);
                    // Target path 0 must take the second (nonrigid) table,
                    // not the immutable first-run (rigid) alias. Then CLI
                    // path 1 must take its own older, full-path table.
                    const auto measured0=readOps(0);
                    const auto measuredMovie=bytes(runDir/"plane0/data.bin");
                    opt.rawMotion=::s2p::RunOptions::RawMotion::File;
                    opt.planes.clear();
                    check("different selected motion tables require explicit File",!::s2p::run(rawSrc,opt,runDir,results,report,err,no)&&
                        err.find("--motion-file")!=std::string::npos&&readOps(0)==measured0&&readOps(1)==old1,err);
                    opt.planes={0};
                    RunOptions pathFile;pathFile.fs=30;pathFile.threads=1;pathFile.paths={1};pathFile.motion=RunOptions::kFile;
                    pathFile.preprocessing=opt.preprocessing;pathFile.cells=false;pathFile.dataBin=true;
                    pathFile.preprocessing.scan=ScanMode::File;
                    // Editing a different result (e.g. re-deconvolution)
                    // must not make its table more authoritative.
                    fs::last_write_time(runDir/"plane0/ops.json",fs::file_time_type::clock::now()+std::chrono::hours(1));
                    const auto measured1Movie=bytes(runDir/"plane1/data.bin");
                    err.clear();report.clear();
                    ran=runPipeline(ms,pathFile,runDir,exactOut,report,err,no);
                    auto replay1=readOps(1);
                    check("CLI File other path after partial rerun",ran&&replay1.is_object()&&
                        bytes(fs::u8path(replay1.value("motion_file",std::string())))==bytes(fs::u8path(old1.value("motion_file",std::string())))&&
                        !measured1Movie.empty()&&bytes(runDir/"plane1/data.bin")==measured1Movie,report+err);
                    if(ran)old1=replay1;
                    opt.rawMotion=::s2p::RunOptions::RawMotion::File;
                    err.clear();report.clear();
                    ran=::s2p::run(rawSrc,opt,runDir,results,report,err,no);
                    auto replay0=readOps(0);
                    check("GUI Measure rigid then nonrigid then File uses current plane",ran&&
                        measured0.at("motion").at("nonrigid")==true&&replay0.at("motion").at("nonrigid")==true&&
                        bytes(fs::u8path(replay0.value("motion_file",std::string())))==bytes(fs::u8path(measured0.value("motion_file",std::string())))&&
                        !measuredMovie.empty()&&bytes(runDir/"plane0/data.bin")==measuredMovie,report+err);
                    {   // Auto (kAuto): the current table when measured with the same settings and scan values, else measured
                        opt.rawMotion=::s2p::RunOptions::RawMotion::Auto;
                        err.clear();report.clear();
                        const auto cachePath=motionCacheFile(rr,ms.front().e.name,measured0.at("preprocessing").at("scan_fingerprint").get<std::string>());
                        auto side=cachePath;side.replace_extension(".f32");fs::remove(cachePath);fs::remove(side);
                        ran=::s2p::run(rawSrc,opt,runDir,results,report,err,no);
                        const auto auto0=readOps(0);
                        check("Auto restores a missing viewer cache from an existing Run",ran&&
                            bytes(cachePath)==bytes(fs::u8path(measured0.at("motion_file").get<std::string>()))&&fs::exists(side),err);
                        check("motion Auto reuses the table measured with the same settings",ran&&
                            report.find("motion Auto: the saved table")!=std::string::npos&&report.find("motion correction measured")==std::string::npos&&
                            bytes(fs::u8path(auto0.value("motion_file",std::string())))==bytes(fs::u8path(measured0.value("motion_file",std::string())))&&
                            bytes(runDir/"plane0/data.bin")==measuredMovie,report+err);
                        opt.rawMotionOptions.block=64;err.clear();report.clear();
                        ran=::s2p::run(rawSrc,opt,runDir,results,report,err,no);
                        check("motion Auto measures with other settings",ran&&report.find("motion Auto: measuring (measured with other settings")!=std::string::npos&&
                            report.find("motion correction measured")!=std::string::npos,report+err);
                        opt.rawMotionOptions.block=32;
                    }
                    opt.rawMotion=::s2p::RunOptions::RawMotion::Measure;
                    const auto old0=readOps(0);const auto priorRefs=refs(old0);
                    // Cancel after a new calibration was written, before
                    // the new motion/result stage completes.
                    std::set<fs::path> existing;
                    const auto artifactDir=runDir/"_run_artifacts";
                    for(const auto& item:fs::directory_iterator(artifactDir))existing.insert(item.path());
                    std::atomic<bool> canceled{false};
                    opt.preprocessing.scanKernel=scan::PhaseKernel::Long;
                    opt.rawMotionOptions.nonrigid=true;opt.rawMotionOptions.block=16;opt.rawMotionOptions.passes=2;
                    std::string cancelReport,cancelErr;
                    std::vector<::s2p::PlaneResult> canceledResults;
                    auto job=std::async(std::launch::async,[&]{
                        return ::s2p::run(rawSrc,opt,runDir,canceledResults,cancelReport,cancelErr,canceled);
                    });
                    bool observed=false;
                    while(job.wait_for(std::chrono::milliseconds(1))!=std::future_status::ready){
                        std::error_code ec;
                        for(fs::directory_iterator it(artifactDir,ec),end;!ec&&it!=end;it.increment(ec)){
                            if(!existing.count(it->path())&&fs::is_regular_file(it->path()/"scan_calibration.json",ec)){
                                observed=true;canceled=true;break;
                            }
                        }
                        if(observed)break;
                    }
                    const bool canceledResult=job.get();
                    check("Cancel after calibration restores old plane and provenance",observed&&!canceledResult&&readOps(0)==old0&&readOps(1)==old1&&
                        unchanged(oldRefs)&&unchanged(priorRefs),cancelErr);
                    std::set<fs::path> afterCancel;for(const auto& item:fs::directory_iterator(artifactDir))afterCancel.insert(item.path());
                    check("Cancel removes only abandoned new run artifacts",afterCancel==existing);
                    // Auto-optimize keeps its prior immutable run artifacts,
                    // and saves a new detection history instead of Undo.
                    opt.rawMotionOptions.nonrigid=false;opt.rawMotionOptions.passes=1;
                    ::s2p::OptimizeResult optimized;opt.optimizePlane=0;opt.optimizeTrials=1;opt.optimized=&optimized;
                    opt.requireSafeOutput=true;
                    report.clear();err.clear();
                    ran=::s2p::run(rawSrc,opt,runDir,results,report,err,no);
                    const auto new0=readOps(0);
                    fs::path latestScan;
                    bool historyFound=false;
                    std::vector<fs::path> historyNames;
                    if(runChildren(runDir/"detection_history",historyNames,err,false,true)){
                        for(const auto& n:historyNames){
                            std::ifstream in(ioPath(runDir/"detection_history"/n/"run.json"));
                            const auto h=json::parse(in,nullptr,false);
                            if(h.is_object()&&h.value("mode",std::string())=="auto-optimize"&&h.value("program",std::string())=="neo2p-view"&&
                               h.at("planes").at(0).at("ops")==new0)historyFound=true;
                        }
                    }
                    check("Auto-optimize saves history and retains prior scan/motion references",ran&&optimized.applied&&historyFound&&
                        readOps(1)==old1&&unchanged(oldRefs)&&unchanged(priorRefs)&&new0.is_object()&&
                        PreviousResults(runDir).scan(ms,{0},latestScan,err)&&latestScan==fs::u8path(new0.value("scan_calibration_file",std::string()))&&
                        !runPathExists(runDir/"plane0.before-run"),err);

                    // File inside optimization and the next Run (all planes in
                    // a single-plane recording). Both must replay the
                    // nonrigid table, even though the root alias is rigid.
                    const auto single=folder/"single.tif";
                    fs::copy_file(file,single);
                    std::vector<Member> one;bool oneOk=openSession({single},1,one,err);
                    if(oneOk){
                        ::s2p::Source ss;ss.rawMembers=std::make_shared<const std::vector<Member>>(one);
                        ss.T=one.front().r->T;ss.fs=30;ss.xbin=1;
                        ::s2p::RunOptions oo;oo.fs=30;oo.threads=1;oo.binSize=4;oo.keepBinned=true;oo.writeBin=true;
                        oo.preprocessing=pathFile.preprocessing;oo.preprocessing.scan=ScanMode::Auto;
                        oo.rawMotion=::s2p::RunOptions::RawMotion::Measure;oo.rawMotionOptions.nonrigid=false;
                        const auto singleDir=dir/"single-gui";
                        oneOk=::s2p::run(ss,oo,singleDir,results,report,err,no);
                        oo.rawMotionOptions.nonrigid=true;oo.rawMotionOptions.block=32;
                        oneOk=oneOk&&::s2p::run(ss,oo,singleDir,results,report,err,no);
                        const auto last=loadOpsAt(singleDir);
                        const auto movie=bytes(singleDir/"plane0/data.bin");
                        const auto table=last.is_object()?bytes(fs::u8path(last.value("motion_file",std::string()))):std::string();
                        oo.rawMotion=::s2p::RunOptions::RawMotion::File;
                        oneOk=oneOk&&::s2p::run(ss,oo,singleDir,results,report,err,no);
                        auto same=[&]{
                            const auto j=loadOpsAt(singleDir);
                            return j.is_object()&&!table.empty()&&bytes(fs::u8path(j.value("motion_file",std::string())))==table&&
                                !movie.empty()&&bytes(singleDir/"plane0/data.bin")==movie;
                        };
                        check("GUI File all planes replays the second measurement",oneOk&&same(),err);
                        ::s2p::OptimizeResult trial;oo.optimizePlane=0;oo.optimizeTrials=1;oo.optimized=&trial;
                        oo.requireSafeOutput=true;
                        oneOk=oneOk&&::s2p::run(ss,oo,singleDir,results,report,err,no);
                        check("GUI Auto-optimize File uses the previous table",oneOk&&trial.applied&&same(),err);
                        if(oneOk){
                            oo.requireSafeOutput=false;oo.optimizePlane=-1;oo.optimized=nullptr;
                            oneOk=::s2p::run(ss,oo,singleDir,results,report,err,no);
                        }
                        check("GUI File after Auto-optimize uses latest table",oneOk&&same(),err);
                    }else check("Single plane GUI fixture",false,err);
                }
            }
        }
    }
    auto r=std::make_shared<Recording>();const auto tif=dir/"movie.tif";
    if(tiff(tif,err)&&r->openTiff({tif},{},fs::path(),err)){
        {
            PreviewRequest q;q.recording=r;q.begin=2;q.count=3;
            setDenoiseMethod(q.filters,"deepcad-rt",err);q.filters.deepcad.patchXY=8;q.filters.deepcad.patchT=8;
            q.filters.deepcad.profile="eval";q.filters.deepcad.model=dir/"explicit-model";
            PreviewResult p;fs::path saved;Options loaded;json identity;
            const bool ok=preview(q,p,no,err);
            check("DeepCAD native preview does not train implicitly",ok&&p.before==p.after,err);
            check("DeepCAD preset round trip",ok&&savePreviewPreset(q,p,"movie",saved,err)&&readPreviewPreset(saved,loaded,identity,err)&&
                deepCadSettings(q.filters.deepcad)==deepCadSettings(loaded.filters.deepcad)&&loaded.filters.scope==FilterScope::Detect,err);
            q.filters.deepcad.device="cpu";
            fs::path cpuPreset;Options cpuLoaded;std::string denied;
            check("DeepCAD CPU preset stays CPU when missing installation permission",ok&&savePreviewPreset(q,p,"movie",cpuPreset,err)&&
                readPreviewPreset(cpuPreset,cpuLoaded,identity,err)&&cpuLoaded.filters.deepcad.device=="cpu"&&
                !deepCadCpuPolicy(dir/"not-installed"/"neo2p_deepcad.exe").permits(cpuLoaded.filters.deepcad.device,denied)&&
                denied.find("allow_cpu: true")!=std::string::npos,err);
        }
        // The advanced preview has to match the full temporal filter on
        // interior frames, including neighbors outside the display window.
        {
            PreviewRequest request;request.recording=r;request.begin=4;request.count=3;
            setDenoiseMethod(request.filters,"time-gaussian",err);
            PreviewResult previewed;err.clear();
            bool ok=preview(request,previewed,no,err);
            FilteredMovie full;PlaneReader rd;std::vector<float> v(1024);
            Reader read=[&](int t,int,float* p){core::Frame f;if(!planeFrame(*r,t,0,0,nullptr,f,&rd))return false;for(size_t i=0;i<v.size();++i)p[i]=float(f.channel(0)[i])-float(r->cfg.adZero);return true;};
            ok=ok&&full.build(32,32,12,{0},{0,12},request.filters,read,dir,no,err);
            for(int i=0;i<3&&ok;++i)ok=full.read(4+i,0,v.data())&&previewed.after[size_t(i)]==v;
            check("bounded preview matches full temporal Gaussian (halo)",ok,err);
            fs::path saved;Options loaded;json identity;
            check("advanced settings round trip",ok&&savePreviewPreset(request,previewed,"movie",saved,err)&&readPreviewPreset(saved,loaded,identity,err)&&
                identity==recordingIdentity(*r)&&loaded.filters.time==FilterKind::Gaussian&&loaded.filters.t==1&&loaded.filters.scope==FilterScope::Detect,err);
            if(!saved.empty()){
                const auto basePreset=saved;std::ifstream original(saved);json ps;original>>ps;
                for(const auto scope:{FilterScope::Detect,FilterScope::Extract,FilterScope::Signal,FilterScope::None}){
                    auto candidate=request;candidate.filters.scope=scope;fs::path preset;Options test;
                    check((std::string("preset round trip scope ")+filterScopeName(scope)).c_str(),
                        savePreviewPreset(candidate,previewed,"movie",preset,err)&&readPreviewPreset(preset,test,identity,err)&&test.filters.scope==scope,err);
                }
                auto& legacyFilters=ps["settings"]["filters"];legacyFilters["scope"]="signal";
                for(const char* k:{"use_for_detection","use_for_roi_extraction","summary_movie","saved_movie"})legacyFilters.erase(k);
                ps["fingerprint"]=nullptr;ps.erase("fingerprint");ps["fingerprint"]=fingerprint(ps);
                const auto legacyScope=dir/"legacy-signal-settings.json";
                std::ofstream(legacyScope)<<ps.dump();Options old;
                check("old signal-scope preset maps to both",readPreviewPreset(legacyScope,old,identity,err)&&old.filters.scope==FilterScope::Signal,err);
                saved=basePreset;
                const auto cliOut=dir/"preview-cli";std::vector<std::wstring> args={L"--preprocess",L"file",saved.wstring(),L"--no-cells",L"--fs",L"30",L"--keep-binned",L"--bin",L"1"};
                std::vector<wchar_t*> argv;for(auto& a:args)argv.push_back(a.data());
                check("CLI uses saved advanced settings",runCheck(tif,cliOut,int(argv.size()),argv.data(),0)==0,err);
                args.erase(std::find(args.begin(),args.end(),L"--no-cells"));
                args.insert(args.end(),{L"--spatial-scale",L"2"});argv.clear();for(auto& a:args)argv.push_back(a.data());
                const auto outScale=dir/"preview-cli-scale";
                bool scaled=runCheck(tif,outScale,int(argv.size()),argv.data(),0)==0;
                json scaleOps;std::ifstream os(outScale/"plane0/ops.json");if(os)os>>scaleOps;
                check("saved preset permits independent detector spatial-scale",scaled&&scaleOps.value("spatscale_pix",0)==12);
                args.insert(args.end(),{L"--spatial-median",L"3,3"});argv.clear();for(auto& a:args)argv.push_back(a.data());
                check("saved preset rejects explicit Step 8 spatial filter",runCheck(tif,dir/"preview-cli-conflict",int(argv.size()),argv.data(),0)!=0);
            }
            std::atomic<bool> stopped{true};PreviewResult stoppedResult;
            check("canceled preview returns no success",!preview(request,stoppedResult,stopped,err));
            std::vector<float> external(size_t(12)*1024);for(size_t i=0;i<external.size();++i)external[i]=float(i%37)-4.f;
            const auto ext=dir/"reference.npy";writeNpy(ext,"<f4",{12,32,32},external);
            request.external=ext;request.filters={};err.clear();
            check("RAM and on-demand external mapped NPY pixel/trace parity",previewBufferParity(request,err),err);
            check("external NPY comparison reads only requested range",preview(request,previewed,no,err)&&previewed.after.size()==3&&
                std::equal(previewed.after[0].begin(),previewed.after[0].end(),external.begin()+4*1024),err);
            request.external=dir/"wrong.npy";writeNpy(request.external,"<f4",{1,32,32},std::vector<float>(1024));
            check("external shape mismatch rejected",!preview(request,previewed,no,err));
            request.external=tif;err.clear();
            check("external uncompressed TIFF reads selected frame",preview(request,previewed,no,err)&&previewed.after[0][0]==1160.f,err);
            request.external.clear();request.filters={};request.scan=ScanMode::Auto;request.begin=0;request.count=12;request.geometry={true,0,.9};err.clear();
            bool scanOk=preview(request,previewed,no,err)&&savePreviewPreset(request,previewed,"movie",saved,err)&&readPreviewPreset(saved,loaded,identity,err);
            check("RAM and on-demand scan corrected pixel/trace parity",scanOk&&previewBufferParity(request,err),err);
            check("scan preview preset reload",scanOk&&loaded.scan==ScanMode::File&&loaded.manualScan.bidirectional&&loaded.manualScan.fillTime==.9&&bool(ViewScan::load(*r,loaded.scanFile,err)),err);
            if(scanOk){
                const auto cliOut=dir/"preview-scan-cli";std::vector<std::wstring> args={L"--preprocess",L"file",saved.wstring(),L"--no-cells",L"--fs",L"30"};
                std::vector<wchar_t*> argv;for(auto& a:args)argv.push_back(a.data());
                bool ok=runCheck(tif,cliOut,int(argv.size()),argv.data(),0)==0;
                json ops;std::ifstream in(cliOut/"plane0/ops.json");if(in)in>>ops;
                check("CLI preset uses exact preview scan fingerprint",ok&&ops.at("preprocessing").at("scan_fingerprint")==previewed.scan->id(),err);
            }
            request.scan=ScanMode::None;request.geometry={};request.motion=true;request.motionFile=dir/"preview-motion.json";
            MotionTable motion;motion.T=12;motion.Z=1;PlaneMotion shift;shift.width=shift.height=32;shift.frames.resize(12);
            for(auto& s:shift.frames){s.ok=true;s.rigid[0]=1;}
            motion.planes.push_back(shift);motion.scanFingerprint="different";err.clear();
            check("preview rejects incompatible motion fingerprint",motion.save(request.motionFile,err)&&preview(request,previewed,no,err)&&!previewed.motionApplied&&previewed.before==previewed.after,err);
            motion.scanFingerprint.clear();err.clear();
            check("preview applies compatible existing motion table",motion.save(request.motionFile,err)&&preview(request,previewed,no,err)&&previewed.motionApplied&&previewed.before!=previewed.after,err);
            check("motion settings round trip",savePreviewPreset(request,previewed,"movie",saved,err)&&readPreviewPreset(saved,loaded,identity,err)&&!loaded.motionFile.empty(),err);
            const auto side=fs::path(request.motionFile).replace_extension(".f32");
            fs::last_write_time(side,fs::last_write_time(side)+std::chrono::seconds(2));
            check("changed motion sidecar invalidates settings",!readPreviewPreset(saved,loaded,identity,err));
            request.motion=false;request.motionFile.clear();request.begin=4;request.count=3;
            setDenoiseMethod(request.filters,"mp-hard",err);request.filters.llrPatch=8;
            const bool llrOk=preview(request,previewed,no,err);
            // A deterministic rank-one input may be retained exactly by LLR;
            // require a valid window and the saved model parameter, not a change
            // to a signal it is allowed to preserve.
            check("LLR preview with custom patch",llrOk&&previewed.after.size()==3&&previewed.after[0].size()==1024,err);
            check("RAM and on-demand LLR block pixel/trace parity",previewBufferParity(request,err),err);
            auto wholeLlr=request;wholeLlr.begin=0;wholeLlr.count=r->T;
            check("LLR full short member uses same effective block/cache capacity in both modes",previewBufferParity(wholeLlr,err),err);
            check("RAM and on-demand Wiener pixel/trace parity",setDenoiseMethod(request.filters,"wiener",err)&&previewBufferParity(request,err),err);
            setDenoiseMethod(request.filters,"mp-hard",err);request.filters.llrPatch=8;
            check("LLR patch preset reload",llrOk&&savePreviewPreset(request,previewed,"movie",saved,err)&&readPreviewPreset(saved,loaded,identity,err)&&loaded.filters.llrPatch==8,err);
        }
        Member m;m.r=r;m.file=tif;m.name=m.e.name="movie";std::vector<Member> members{m};
        {
            // GUI Auto leaves the requested geometry in the plan, but no
            // member is enabled on an absent/unknown image decision.
            ::s2p::Source legacy;legacy.W=legacy.H=32;legacy.T=12;legacy.fs=30;legacy.planes.resize(1);
            legacy.frame=[](int t,const std::vector<int>&,const std::vector<float*>& bufs){
                for(int p=0;p<1024;++p)bufs[0][p]=float(100+(t+p)%7);return true;
            };
            for(const char* scenario:{"none","unknown","joined-unknown"}){
                const bool joined=std::string(scenario)=="joined-unknown";
                const char* status=joined?"unknown":scenario;
                auto selected=members;
                if(joined){Member second=m;second.t0=12;selected.push_back(second);}
                legacy.T=joined?24:12;
                Options plan;scan::GeometryOverride requested;requested.bidirectional=requested.detectBidirectional=true;
                for(size_t i=0;i<selected.size();++i){
                    plan.memberScan.push_back(requested);plan.memberScanEnabled.push_back(false);plan.scanChoiceSource.push_back("image");
                    if(!plan.scanEvidence.is_array())plan.scanEvidence=json::array();
                    plan.scanEvidence.push_back({{"source","image"},{"status",status},{"member_name","movie"}});
                }
                // The Chain preflight succeeds without a correction or fingerprint.
                Chain chain(selected,1);report.clear();err.clear();
                const bool ready=chain.calibrate(plan,{},report,err,no,1);
                if(ready)plan.scanEvidence=chain.scanDirections();
                ::s2p::RunOptions opts;opts.preprocessing=plan;opts.fs=30;opts.threads=1;opts.binSize=1;
                std::vector<::s2p::PlaneResult> result;
                const auto outDir=dir/fs::u8path(std::string("scan-auto-")+scenario);
                const bool ran=ready&&::s2p::run(legacy,opts,outDir,result,report,err,no);
                json op;std::ifstream f(outDir/"plane0/ops.json");if(f)f>>op;
                const auto info=op["preprocessing"]["scan_direction"];
                bool recorded=info.is_array()&&info.size()==selected.size();
                if(recorded)for(const auto& member:info)recorded&=member["status"]==status&&
                    member["correction_enabled"]==false&&member["choice_source"]=="image";
                check(scenario,ran&&recorded,err);
                plan.memberScanEnabled[0]=true;
                check("enabled bidirectional override with scan=None still rejected",!validatePreprocessing(plan,false,err));
            }
        }
        neo2p::RunOptions o;o.motion=neo2p::RunOptions::kNone;o.fs=30;o.threads=2;o.cells=false;o.binSize=1;o.keepBinned=true;
        std::vector<PlaneOutput> out;
        auto run=[&](const char* label){err.clear();const bool ok=runPipeline(members,o,dir/label,out,report,err,no);check(label,ok,err);return ok;};
        if(run("none")){
            const auto mean=array(dir/"none/plane0/meanImg.npy"),bins=array(dir/"none/plane0/binned.npy");
            {
                // End-to-end ring wrap (batch=4, radius=3), a recording cut
                // inside a detection bin, and the final partial bin.
                std::vector<Member> joined=members;
                Member second=m;second.t0=12;joined.push_back(second);
                neo2p::RunOptions stream=o;stream.binSize=5;
                stream.preprocessing.filters.xy=FilterKind::Median;
                stream.preprocessing.filters.x=stream.preprocessing.filters.y=3;
                stream.preprocessing.filters.time=FilterKind::Gaussian;stream.preprocessing.filters.t=1;
                FilteredMovie materialized;
                Reader get=[&](int t,int,float* v){std::copy_n(bins.data()+size_t(t%12)*1024,1024,v);return true;};
                std::vector<float> expected(4*1024,0.f),frame(1024);
                bool ok=materialized.build(32,32,24,{0},{0,12,24},stream.preprocessing.filters,get,dir,no,err);
                if(ok)for(int t=0;t<20;++t){
                    if(!materialized.read(t,0,frame.data())){ok=false;break;}
                    for(size_t i=0;i<1024;++i)expected[size_t(t/5)*1024+i]+=frame[i];
                }
                for(float& v:expected)v/=5.f;
                check("streaming pipeline ring/member/bin equivalence",
                    ok&&runPipeline(joined,stream,dir/"stream-joined",out,report,err,no)&&
                    expected==array(dir/"stream-joined/plane0/binned.npy")&&mean==array(dir/"stream-joined/plane0/meanImg.npy"),err);
            }
            o.preprocessing.scan=ScanMode::Auto;o.preprocessing.noisePairs=4;
            if(run("auto")){
                check("metadata-free scan auto copies signal",!mean.empty()&&mean==array(dir/"auto/plane0/meanImg.npy")&&bins==array(dir/"auto/plane0/binned.npy"));
                o.preprocessing.scan=ScanMode::File;o.preprocessing.scanFile=dir/"auto/scan_calibration.json";
                if(run("file")){std::ifstream i(dir/"auto/scan_calibration.json"),j(dir/"file/scan_calibration.json");json x,y;i>>x;j>>y;check("auto/file same fingerprint",x["scan_fingerprint"]==y["scan_fingerprint"]);}
                mt.T=12;mt.planes[0].frames.resize(12,mt.planes[0].frames[0]);mt.planes[0].width=mt.planes[0].height=32;
                mt.save(dir/"wrong-motion.json",err);
                o.motion=neo2p::RunOptions::kFile;o.preprocessing.motionFile=dir/"wrong-motion.json";
                check("mismatched motion rejected",!runPipeline(members,o,dir/"wrong",out,report,err,no));
            }
            o.motion=neo2p::RunOptions::kNone;o.preprocessing={};o.preprocessing.scan=ScanMode::Auto;
            o.preprocessing.manualScan={true,1,.5};
            if(run("manual")){
                std::ifstream i(dir/"manual/scan_calibration.json"),j(dir/"manual/plane0/ops.json");json x,ops;i>>x;j>>ops;
                const auto& g=x["members"][0]["geometry"];
                check("manual override persisted with odd forward and sinusoidal shape",g["bidirectional"]==true&&g["first_direction"]==1&&g["dwell"][0][0].get<double>()>g["dwell"][0][16].get<double>());
                check("opt-in suite2p ops keys",ops.contains("bidiphase")&&ops.contains("bidiphase_subpixel"));
                o.preprocessing.scan=ScanMode::File;o.preprocessing.scanFile=dir/"manual/scan_calibration.json";
                check("manual calibration file matches",run("manual-file"));
                {   // Options::scanReuse: the same estimate taken from the saved calibration when nothing it used changed
                    auto keep=o.preprocessing;
                    o.preprocessing.scan=ScanMode::Auto;o.preprocessing.scanFile.clear();o.preprocessing.scanReuse=dir/"manual/scan_calibration.json";
                    report.clear();
                    if(run("manual-reuse")){
                        std::ifstream i(dir/"manual/scan_calibration.json"),j(dir/"manual-reuse/scan_calibration.json");json x,y;i>>x;j>>y;
                        check("scan reuse: saved calibration reused, same fingerprint",report.find("saved calibration reused")!=std::string::npos&&
                            x["scan_fingerprint"]==y["scan_fingerprint"]&&y["members"][0]["lanes"]==x["members"][0]["lanes"]&&
                            y["members"][0]["estimate_inputs"]==x["members"][0]["estimate_inputs"]);
                        check("scan reuse: the reusing run's own calibration written",fs::exists(dir/"manual-reuse/scan_calibration.json"));
                    }
                    o.preprocessing.manualScan.fillTime=.6;report.clear();
                    if(run("manual-reuse-other"))
                        check("scan reuse: another geometry estimated again",report.find("saved calibration reused")==std::string::npos&&
                            report.find("saved calibration differs")!=std::string::npos);
                    o.preprocessing.manualScan.fillTime=.5;o.preprocessing.previewBegin=2;report.clear();
                    if(run("manual-reuse-frames"))
                        check("scan reuse: other sampled frames estimated again",report.find("saved calibration reused")==std::string::npos);
                    o.preprocessing=keep;
                }
                o.preprocessing.manualScan.forwardParity=0;err.clear();
                check("manual file rejects different parity",!runPipeline(members,o,dir/"manual-wrong",out,report,err,no));
            }
            o.preprocessing={};o.preprocessing.manualScan.bidirectional=true;err.clear();
            check("manual assumption cannot silently activate scan",!runPipeline(members,o,dir/"manual-none",out,report,err,no));
            o.motion=neo2p::RunOptions::kNone;o.preprocessing={};o.preprocessing.filters.xy=FilterKind::Median;o.preprocessing.filters.x=o.preprocessing.filters.y=3;
            o.preprocessing.filters.time=FilterKind::Mean;o.preprocessing.filters.t=3;
            if(run("detect"))check("detect filter changes bins not mean",mean==array(dir/"detect/plane0/meanImg.npy")&&bins!=array(dir/"detect/plane0/binned.npy"));
            o.preprocessing.filters.scope=FilterScope::Signal;
            if(run("signal"))check("signal filter changes mean and same detector bins",mean!=array(dir/"signal/plane0/meanImg.npy")&&array(dir/"signal/plane0/binned.npy")==array(dir/"detect/plane0/binned.npy"));
            o.denoise=true;check("denoise + filter rejected",!runPipeline(members,o,dir/"bad",out,report,err,no));
            ::s2p::Source src;src.W=src.H=32;src.T=12;src.fs=30;src.rawMembers=std::make_shared<std::vector<Member>>(members);
            ::s2p::RunOptions so;so.rawMotion=::s2p::RunOptions::RawMotion::None;so.preprocessing=o.preprocessing;so.fs=30;so.threads=2;so.binSize=1;so.keepBinned=true;
            so.detect.method=DetectMethod::Suite2p;  // raw noise floor is specific to the Suite2p pass
            std::vector<::s2p::PlaneResult> result;
            err.clear();check("s2p raw backend",::s2p::run(src,so,dir/"s2p",result,report,err,no,nullptr),err);
            so.preprocessing={};err.clear();
            check("s2p raw backend without experimental options",::s2p::run(src,so,dir/"s2p-none",result,report,err,no,nullptr),err);
            {
                std::ifstream a(dir/"s2p/plane0/ops.json"),b(dir/"s2p-none/plane0/ops.json");json x,y;
                if(a&&b){a>>x;b>>y;check("opt-in denoise records raw noise floor; none has no guard",x.contains("detect_noise_reference")&&
                    x["detect_noise_reference"]["mode"]=="raw_floor"&&x["detect_noise_reference"]["ratio_used"]==kDenoiseNoiseFloorRatio&&!y.contains("detect_noise_reference"));}
                else check("opt-in denoise ops output",false);
            }
            {
                // The registered viewer route does not delegate to runPipeline.
                ::s2p::Source registered;registered.W=registered.H=32;registered.T=12;registered.fs=30;
                registered.planes.push_back({"registered",0,0,false,0,0});
                registered.frame=[&](int t,const std::vector<int>& which,const std::vector<float*>& out){
                    for(size_t i=0;i<which.size();++i)std::copy_n(bins.data()+size_t(t)*1024,1024,out[i]);return true;};
                auto ro=so;setDenoiseMethod(ro.preprocessing.filters,"time-gaussian",err);
                ro.preprocessing.filters.scope=FilterScope::Detect;
                const bool d=::s2p::run(registered,ro,dir/"reg-detect",result,report,err,no,nullptr);
                ro.preprocessing.filters.scope=FilterScope::Signal;
                const bool s=::s2p::run(registered,ro,dir/"reg-signal",result,report,err,no,nullptr);
                std::ifstream a(dir/"reg-detect/plane0/ops.json"),b(dir/"reg-signal/plane0/ops.json");json x,y;
                if(a&&b){a>>x;b>>y;check("registered viewer detect/signal use same raw floor and bins",d&&s&&
                    x["detect_noise_reference"]==y["detect_noise_reference"]&&x["detect_noise_reference"]["ratio_used"]==kDenoiseNoiseFloorRatio&&
                    array(dir/"reg-detect/plane0/binned.npy")==array(dir/"reg-signal/plane0/binned.npy"),err);}
                else check("registered viewer detection ops",false,err);
                ro.preprocessing.filters.scope=FilterScope::Extract;ro.writeBin=true;
                const bool extract=::s2p::run(registered,ro,dir/"reg-extract",result,report,err,no,nullptr);
                ro.preprocessing.filters.scope=FilterScope::None;
                const bool off=::s2p::run(registered,ro,dir/"reg-off",result,report,err,no,nullptr);
                check("registered viewer extract-only detection is unfiltered",extract&&off&&
                    array(dir/"reg-extract/plane0/binned.npy")==array(dir/"reg-off/plane0/binned.npy")&&
                    array(dir/"reg-extract/plane0/meanImg.npy")==array(dir/"reg-off/plane0/meanImg.npy")&&
                    bytes(dir/"reg-extract/plane0/data.bin")!=bytes(dir/"reg-off/plane0/data.bin"),err);
            }
            o.denoise=false;o.cells=true;o.dataBin=true;o.preprocessing={};
            RoiInput roi;roi.plane=0;roi.xpix={14,15,14,15,14,15};roi.ypix={14,14,15,15,16,16};o.rois={roi};
            if(run("fixed-none")){
                const auto F=array(dir/"fixed-none/plane0/F.npy"),Fs=array(dir/"fixed-none/plane0/spks.npy");
                setDenoiseMethod(o.preprocessing.filters,"time-gaussian",err);
                if(run("fixed-detect"))check("detect scope preserves original fixed-ROI F and spks",
                    !F.empty()&&F==array(dir/"fixed-detect/plane0/F.npy")&&Fs==array(dir/"fixed-detect/plane0/spks.npy"));
                o.preprocessing.filters.scope=FilterScope::Extract;
                if(run("fixed-extract"))check("extract-only preserves raw detection bins and summary, changes F",
                    F!=array(dir/"fixed-extract/plane0/F.npy")&&
                    array(dir/"fixed-none/plane0/binned.npy")==array(dir/"fixed-extract/plane0/binned.npy")&&
                    array(dir/"fixed-none/plane0/meanImg.npy")==array(dir/"fixed-extract/plane0/meanImg.npy")&&
                    bytes(dir/"fixed-none/plane0/data.bin")!=bytes(dir/"fixed-extract/plane0/data.bin")&&
                    report.find(signalDenoiseWarning())!=std::string::npos);
                o.preprocessing.filters.scope=FilterScope::None;
                if(run("fixed-off"))check("both unchecked preserves raw bins, F and spks",
                    F==array(dir/"fixed-off/plane0/F.npy")&&Fs==array(dir/"fixed-off/plane0/spks.npy")&&
                    array(dir/"fixed-none/plane0/binned.npy")==array(dir/"fixed-off/plane0/binned.npy")&&
                    bytes(dir/"fixed-none/plane0/data.bin")==bytes(dir/"fixed-off/plane0/data.bin")&&
                    report.find(signalDenoiseWarning())==std::string::npos);
                o.preprocessing.filters.scope=FilterScope::Signal;
                if(run("fixed-signal"))check("signal scope changes F and records warning",
                    F!=array(dir/"fixed-signal/plane0/F.npy")&&
                    array(dir/"fixed-signal/plane0/F.npy")==array(dir/"fixed-extract/plane0/F.npy")&&
                    bytes(dir/"fixed-signal/plane0/data.bin")==bytes(dir/"fixed-extract/plane0/data.bin")&&
                    bytes(dir/"fixed-detect/plane0/data.bin")==bytes(dir/"fixed-none/plane0/data.bin")&&
                    report.find(signalDenoiseWarning())!=std::string::npos);
                setDenoiseMethod(o.preprocessing.filters,"deepcad-rt",err);
                o.preprocessing.filters.scope=FilterScope::None;o.preprocessing.filters.deepcad.device="cpu";
#ifdef NEO2P_PUBLIC_BUILD
                check("Public Run rejects DeepCAD preset even with both usage flags off",!runPipeline(members,o,dir/"fixed-deepcad-off",out,report,err,no)&&
                    err.find("laboratory builds")!=std::string::npos&&!fs::exists(dir/"fixed-deepcad-off/plane0/ops.json"),err);
#else
                if(run("fixed-deepcad-off"))check("unused DeepCAD skips child, policy and filters with raw SHA-equivalent outputs",
                    F==array(dir/"fixed-deepcad-off/plane0/F.npy")&&
                    bytes(dir/"fixed-none/plane0/data.bin")==bytes(dir/"fixed-deepcad-off/plane0/data.bin")&&
                    report.find("float filter preparation")==std::string::npos);
                json op;std::ifstream opFile(dir/"fixed-deepcad-off/plane0/ops.json");if(opFile)opFile>>op;
                check("unused DeepCAD settings persist with both false",op.contains("preprocessing")&&op["preprocessing"]["filters"].value("scope",std::string())=="none"&&
                    op["preprocessing"]["filters"].value("use_for_roi_extraction",true)==false&&
                    op["preprocessing"]["filters"].value("use_for_detection",true)==false);
#endif
            }
        }
    }else check("synthetic TIFF",false,err);
    return failures?1:0;
}
