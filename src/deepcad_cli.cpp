// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only.
// DeepCAD-RT authors (Xinyang Li, Yixin Li, Yiliang Zhou et al., Nature Biotechnology 2023,
// doi:10.1038/s41587-022-01450-8), GPL-3.0, upstream commit
// 0f53a5e09b4355d03b5ab2d9923b6caa96ddd643, train_collection.py,
// test_collection.py and data_process.py: standalone C++ CLI and I/O.
#include "deepcad.h"
#include "deepcad_process.h"
#include "npy.h"
#include "run_path.h"
#include "plain_tiff.h"
#include "recording.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cwchar>
#include <cwctype>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>

namespace {
using namespace neo2p::deepcad;
using neo2p::core::vproc::Recording;
void require(bool b,const char* msg){if(!b)throw std::runtime_error(msg);}
struct InputOptions {
    int h=0,w=0,z=-1,channel=-1;
    fs::path valid,support;
    bool zeroFilled=false,subtractAdZero=false,allowJoinedReference=false,diagnosticOnly=false;
};
struct File {
    FILE* f=nullptr;
    std::vector<float> floats;
    std::vector<uint16_t> words;
    explicit File(const fs::path& p):f(_wfopen(neo2p::ioPath(p).c_str(),L"rb")){require(f!=nullptr,"cannot open movie");}
    ~File(){std::fclose(f);}
    // Read one contiguous stripe, then crop/convert. On a full float frame
    // read directly into the destination (no extra full-frame allocation).
    void rect(uint64_t off,int w,int y,int x,int nh,int nw,const std::string& dtype,bool bigEndian,float* dst){
        const bool floating=dtype=="<f4";
        const size_t count=size_t(nh)*w;
        require(_fseeki64(f,off+uint64_t(y)*w*(floating?4:2),SEEK_SET)==0,"movie seek failed");
        if(floating&&nw==w){require(std::fread(dst,4,count,f)==count,"short movie read");return;}
        if(floating){
            floats.resize(count);require(std::fread(floats.data(),4,count,f)==count,"short movie read");
            for(int j=0;j<nh;++j)std::copy_n(floats.data()+size_t(j)*w+x,nw,dst+size_t(j)*nw);
        }else{
            words.resize(count);require(std::fread(words.data(),2,count,f)==count,"short movie read");
            for(int j=0;j<nh;++j)for(int k=0;k<nw;++k){
                uint16_t v=words[size_t(j)*w+x+k];if(bigEndian)v=uint16_t((v>>8)|(v<<8));
                *dst++=dtype=="<u2"?float(v):float(int(v)-(v&0x8000?65536:0));
            }
        }
    }
};
// The acquisition reader deliberately refuses ordinary signed TIFF (its
// viewer expects AD counts). DeepCAD consumes already registered signed
// values; use the shared TIFF directory parser, but decode the signed pages
// without clipping or adding an AD offset. Do not change Recording's default.
struct TiffMapping {
    HANDLE file=INVALID_HANDLE_VALUE,map=nullptr;const uint8_t* data=nullptr;uint64_t size=0;
    ~TiffMapping(){if(data)UnmapViewOfFile(data);if(map)CloseHandle(map);if(file!=INVALID_HANDLE_VALUE)CloseHandle(file);}
    bool open(const fs::path& p) {
        file=CreateFileW(neo2p::ioPath(p).c_str(),GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
        if(file==INVALID_HANDLE_VALUE)return false;
        LARGE_INTEGER n{};if(!GetFileSizeEx(file,&n)||n.QuadPart<=0)return false;size=uint64_t(n.QuadPart);
        map=CreateFileMappingW(file,nullptr,PAGE_READONLY,0,0,nullptr);
        if(!map)return false;data=static_cast<const uint8_t*>(MapViewOfFile(map,FILE_MAP_READ,0,0,0));return data!=nullptr;
    }
};
bool signedTiff(const fs::path& p,const InputOptions& o,Movie& m) {
    using namespace neo2p::core::vproc;
    TiffMapping map;TiffInfo t;std::string err;
    if(!map.open(p)||!readTiff(map.data,map.size,t,err,false)||t.sampleFormat!=2||t.compression!=1)return false;  // (PackBits: through Recording)
    // Hierarchies specific to ScanImage remain the responsibility of
    // Recording; do not guess their axes in this fallback.
    if(t.description.find("SI.")!=std::string::npos||t.software.find("SI.")!=std::string::npos||
       t.description.find("scanimage.")!=std::string::npos||t.description.find("<OME")!=std::string::npos)return false;
    require(!o.subtractAdZero,"ordinary signed processed TIFF already has its offset removed");
    const auto session=p.parent_path()/(p.stem().wstring()+L"_session.json");
    const auto frames=p.parent_path()/(p.stem().wstring()+L"_frames.csv");
    require((!fs::exists(session)&&!fs::exists(frames))||!o.valid.empty()||o.zeroFilled,
            "signed TIFF with recording metadata requires explicit --valid or --zero-filled");
    m.h=t.H;m.w=t.W;
    int c=1,z=1,nt=int(t.pages.size());
    uint64_t images=t.pages.size();
    if(t.description.rfind("ImageJ=",0)==0) {
        auto axis=[&](const char* key,int def){
            const auto s=tiffValue(t.description,key);if(s.empty())return def;
            char* end=nullptr;long v=std::strtol(s.c_str(),&end,10);require(end!=s.c_str()&&v>0&&v<=INT_MAX,"bad ImageJ axis");
            return int(v);
        };
        images=uint64_t(axis("images",nt));c=axis("channels",1);z=axis("slices",1);nt=axis("frames",1);
        if(uint64_t(c)*z*nt!=images){require(images%c==0,"inconsistent ImageJ axes");z=1;nt=int(images/c);}
    }
    require((c==1||o.channel>=0)&&(z==1||o.z>=0),"multiplane/multilane TIFF requires --z and/or --channel");
    const int channel=std::max(0,o.channel),slice=std::max(0,o.z);
    require(channel<c&&slice<z&&nt>0&&m.h>0&&m.w>0,"invalid signed TIFF axes");
    require((!o.h||o.h==m.h)&&(!o.w||o.w==m.w),"--image disagrees with TIFF shape");
    m.t=nt;m.valid.assign(nt,1);
    const auto pageBytes=uint64_t(m.frameSize())*2;
    std::vector<uint64_t> offsets(nt,UINT64_MAX);
    for(int i=0;i<nt;++i) {
        const uint64_t k=(uint64_t(i)*z+slice)*c+channel;
        const uint64_t off=t.pages.size()==1&&images>1&&!t.stopped?t.pages[0]+k*pageBytes:
                           k<t.pages.size()?t.pages[size_t(k)]:map.size;
        if(off>map.size||pageBytes>map.size-off){m.valid[i]=0;continue;}
        offsets[i]=off;
    }
    auto f=std::make_shared<File>(p);
    m.reader=[f,offsets=std::move(offsets),w=m.w,big=t.bigEndian](int z,int y,int x,int nh,int nw,float* dst){
        if(offsets[z]==UINT64_MAX){std::fill_n(dst,size_t(nh)*nw,0.f);return;}
        f->rect(offsets[z],w,y,x,nh,nw,"<i2",big,dst);
    };
    return true;
}
Json readJson(const fs::path& p) {
    std::ifstream f(neo2p::ioPath(p));require(bool(f),"cannot read JSON");Json j;f>>j;return j;
}
void writeJson(const fs::path& p,const Json& j) {
    std::string err;if(!neo2p::checkRunFile(p,err))throw std::runtime_error(err);
    std::ofstream f(neo2p::ioPath(p));f<<j.dump(2)<<'\n';f.close();require(bool(f),"cannot save JSON");
}
Movie readMovie(const fs::path& p,const InputOptions& o) {
    Movie m;
    auto ext=p.extension().wstring();std::transform(ext.begin(),ext.end(),ext.begin(),::towlower);
    if(ext==L".npy"||ext==L".bin") {
        require(o.z<0&&o.channel<0&&!o.subtractAdZero,"--z, --channel and --subtract-ad-zero only apply to TIFF");
        auto holder=std::make_shared<File>(p);auto& f=*holder;
        std::string dtype="<i2";int64_t dataOffset=0;
        const auto opsPath=p.parent_path()/"ops.json";
        Json ops;
        if(fs::exists(opsPath))ops=readJson(opsPath);
        if(ext==L".npy") {
            std::vector<int64_t> sh;
            require(neo2p::readNpyHeader(f.f,dtype,sh)&&sh.size()==3&&
                    std::all_of(sh.begin(),sh.end(),[](int64_t n){return n>0&&n<=INT_MAX;}),"need a C-order T x H x W NPY");
            m.t=int(sh[0]);m.h=int(sh[1]);m.w=int(sh[2]);dataOffset=_ftelli64(f.f);
            require((!o.h||o.h==m.h)&&(!o.w||o.w==m.w),"--image disagrees with NPY shape");
        } else {
            m.h=o.h;m.w=o.w;
            if(ops.is_object()) {
                if(!m.h)m.h=ops.value("Ly",0);if(!m.w)m.w=ops.value("Lx",0);
            }
        }
        require(m.h>0&&m.w>0&&m.h<=8192&&m.w<=8192,"data.bin requires --image H,W (or ops.json)");
        require(dtype=="<f4"||dtype=="<i2"||dtype=="<u2","movie must be float32, int16 or uint16");
        require(_fseeki64(f.f,0,SEEK_END)==0,"seek failed");
        const int64_t bytes=_ftelli64(f.f)-dataOffset,frameBytes=int64_t(m.h)*m.w*(dtype=="<f4"?4:2);
        require(bytes>0&&bytes%frameBytes==0&&bytes/frameBytes<=INT_MAX&&(!m.t||m.t==bytes/frameBytes),"movie file size mismatch");
        m.t=int(bytes/frameBytes);
        if(ops.is_object()) {
            // Pipeline records member boundaries as frames_per_file; a
            // self-contained benchmark NPY can have the same adjacent ops.
            const bool joined=ops.contains("members")||ops.contains("member_boundaries")||
                (ops.contains("frames_per_file")&&ops.at("frames_per_file").is_array()&&ops.at("frames_per_file").size()>1);
            require(!joined||o.allowJoinedReference,"split joined session into members (benchmark-only override: --allow-joined-reference)");
            require(ops.value("frames_read",m.t)==m.t||!o.valid.empty()||o.zeroFilled,"movie has missing frames; use --valid or --zero-filled");
        }
        m.valid.assign(m.t,1);
        m.reader=[holder,w=m.w,dataOffset,frameBytes,dtype](int z,int y,int x,int nh,int nw,float* dst){
            holder->rect(uint64_t(dataOffset)+uint64_t(z)*frameBytes,w,y,x,nh,nw,dtype,false,dst);
        };
    } else if(ext==L".tif"||ext==L".tiff") {
        // Exactly the explicitly selected file, never automatically join
        // adjacent recordings; select exactly one Z and signal lane.
        auto recOwner=std::make_shared<Recording>();auto& rec=*recOwner;std::string err;
        const auto own=tiffOwner({p});  // a Snap's roles; a part's: its series' AD zero 
        rec.assumeRig=own.rig;
        if(!rec.openTiff({p},own.roles,own.session,err)) {
            if(!signedTiff(p,o,m))throw std::runtime_error(err);
        } else {
        require((rec.Z==1||o.z>=0)&&(rec.C==1||o.channel>=0),"multiplane/multilane TIFF requires --z and/or --channel");
        const int z=std::max(0,o.z),c=std::max(0,o.channel);
        require(z<rec.Z&&c<rec.C,"TIFF Z/channel out of range");
        require(rec.filledBlocks<=rec.filledFound||!o.valid.empty()||o.zeroFilled,"unknown filled TIFF locations; supply --valid or --zero-filled");
        m.t=rec.T;m.h=rec.H;m.w=rec.W;
        require(m.t>0&&m.h>0&&m.w>0,"empty TIFF");
        require((!o.h||o.h==m.h)&&(!o.w||o.w==m.w),"--image disagrees with TIFF shape");
        m.valid.assign(m.t,1);
        if(!o.subtractAdZero)rec.cfg.adZero=0;
        rec.valueShift=0;
        int identified=0;
        for(int t=0;t<m.t;++t)for(int zz=0;zz<rec.Z;++zz)for(int s=0;s<rec.planes;++s) {
            if(rec.missing(t,zz,s)){++identified;if(zz==z&&s==c/rec.adCh)m.valid[t]=0;}
        }
        require(identified>=rec.filledFound||!o.valid.empty()||o.zeroFilled,"filled TIFF offsets could not be matched; supply --valid");
        for(int t=0;t<m.t;++t) {
            const auto k=(size_t(t)*rec.Z+z)*rec.C+c;
            if(k>=rec.pagePtr.size()||!rec.pagePtr[k])m.valid[t]=0;
        }
        struct ReaderState{
            Recording::OwnFile own;std::vector<uint16_t> scratch;std::vector<float> frame;int last=-1;
            ~ReaderState(){Recording::release(own);}
        };
        auto state=std::make_shared<ReaderState>();
        m.reader=[recOwner,state,z,c,w=m.w,h=m.h](int t,int y,int x,int nh,int nw,float* dst){
            auto& rec=*recOwner;
            const auto k=(size_t(t)*rec.Z+z)*rec.C+c;
            if(k>=rec.pagePtr.size()||!rec.pagePtr[k]||rec.missing(t,z,c/rec.adCh)){std::fill_n(dst,size_t(nh)*nw,0.f);return;}
            if(nh==h&&nw==w){
                require(rec.readScanPlane(t,z,c,dst,state->scratch,state->own),"TIFF frame read failed");return;
            }
            if(state->last!=t){
                state->frame.resize(size_t(w)*h);
                require(rec.readScanPlane(t,z,c,state->frame.data(),state->scratch,state->own),"TIFF frame read failed");state->last=t;
            }
            for(int j=0;j<nh;++j)std::copy_n(state->frame.data()+size_t(y+j)*w+x,nw,dst+size_t(j)*nw);
        };
        }
    } else throw std::runtime_error("movie must be NPY, data.bin, or TIFF");
    if(!o.valid.empty()) {
        std::vector<int64_t> sh;std::string dtype;std::vector<char> v;
        require(neo2p::readNpy(o.valid,dtype,sh,v)&&sh==std::vector<int64_t>{m.t}&&v.size()==size_t(m.t)&&
                (dtype=="|u1"||dtype=="|b1"),"--valid requires uint8/bool vector of T values");
        for(int t=0;t<m.t;++t)m.valid[t]=m.valid[t]&&v[t];
    }
    if(o.zeroFilled){
        std::vector<float> frame(m.frameSize());
        for(int t=0;t<m.t;++t)if(m.valid[t]){
            m.read(t,0,0,m.h,m.w,frame.data());
            m.valid[t]=!std::all_of(frame.begin(),frame.end(),[](float v){return v==0;});
        }
    }
    if(!o.support.empty()){
        std::vector<int64_t> shape;
        require(neo2p::readNpyAs(o.support,"<i4",shape,m.support)&&shape==std::vector<int64_t>{m.t,m.h,2},
            "--support requires int32 T x H x 2 measured row intervals [lo,hi)");
    }
    m.check(!o.diagnosticOnly);return m;
}
int intArg(const wchar_t* s,int min,int max) {
    wchar_t* end;const long v=std::wcstol(s,&end,10);require(end!=s&&!*end&&v>=min&&v<=max,"invalid integer option");return int(v);
}
double floatArg(const wchar_t* s) {
    wchar_t* end;double v=std::wcstod(s,&end);require(end!=s&&!*end&&std::isfinite(v),"invalid numeric option");return v;
}
void ensureNew(const fs::path& p){std::string err;if(!neo2p::checkRunFile(p,err))throw std::runtime_error(err);require(!neo2p::runPathExists(p),"refusing to overwrite an existing output");}
int run(int argc,wchar_t** argv,bool selfTestInvocation=false);
// CPU-only CLI round trip. Test the movie formats using native fixture
// writers, the actual argument parser, and persisted weights/meta; no Python
// package or benchmark data is required for this test.
void selfTestIo() {
    const fs::path dir=fs::temp_directory_path()/
        ("neo2p-deepcad-io-"+std::to_string(GetCurrentProcessId())+"-"+
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    require(fs::create_directory(dir),"cannot make new test directory");
    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code ec;
            for(const char* f:{"input.npy","data.bin","input.tif","multi.tif","valid.npy","support.npy","ops.json","eval.npy","eval.npy.json","best.npy","best.npy.json","fallback.npy","fallback.npy.json","acquired.npy","bins.npy","bins.npy.json","bin-invalid.bits","masked-bins.npy","masked-bins.npy.json"})
                fs::remove(dir/f,ec);
            fs::remove(dir/"model/weights.pt",ec);fs::remove(dir/"model/weights_best.pt",ec);fs::remove(dir/"model/meta.json",ec);
            fs::remove(dir/"model",ec);fs::remove(dir,ec);
        }
    } cleanup{dir};
    const int t=38,h=9,w=10;const size_t pixels=size_t(h)*w;
    std::vector<uint16_t> values(size_t(t)*pixels);
    std::vector<uint8_t> valid(t,1);valid[0]=valid[18]=valid[19]=0;
    for(size_t i=0;i<values.size();++i)
        values[i]=uint16_t(int16_t(int(i%127)-50));
    require(neo2p::writeNpy(dir/"input.npy","<i2",{t,h,w},values)&&
        neo2p::writeNpy(dir/"valid.npy","|u1",{t},valid),"cannot make NPY test fixture");
    {
        std::ofstream f(dir/"data.bin",std::ios::binary);f.write(reinterpret_cast<const char*>(values.data()),
            std::streamsize(values.size()*sizeof(uint16_t)));f.close();require(bool(f),"cannot make bin test fixture");
    }
    auto tiff=[&](const fs::path& name,int c,int z) {
        neo2p::core::PlainTiffWriter writer;neo2p::core::PlainTiffWriter::Layout l;
        l.width=w;l.height=h;l.frames=t;l.channels=c;l.slices=z;l.signedValues=true;
        std::string err;if(!writer.open(name,l,err))throw std::runtime_error(err);
        std::vector<uint16_t> other(pixels,543);
        for(int i=0;i<t;++i)for(int zz=0;zz<z;++zz)for(int cc=0;cc<c;++cc)
            if(!writer.writePage(writer.pageIndex(cc,zz,i),cc==c-1&&zz==z-1?values.data()+size_t(i)*pixels:other.data(),err))
                throw std::runtime_error(err);
        if(!writer.close(z,err))throw std::runtime_error(err);
    };
    tiff(dir/"input.tif",1,1);tiff(dir/"multi.tif",2,2);
    InputOptions in;in.h=h;in.w=w;in.valid=dir/"valid.npy";
    const auto m=readMovie(dir/"input.npy",in);
    Movie ref{t,h,w,std::vector<float>(size_t(t)*pixels),valid};
    for(int i=0;i<t;++i)m.read(i,0,0,h,w,ref.data.data()+size_t(i)*pixels);
    require(m.t==t&&m.h==h&&m.w==w&&m.valid==valid&&ref.data[0]==-50.f&&m.data.empty(),"signed NPY or valid mask incorrect");
    for(const auto& f:{"data.bin","input.tif"})
        require(fingerprint(readMovie(dir/f,in))==fingerprint(m),"bin/signed TIFF does not match NPY");
    bool rejected=false;
    try{(void)readMovie(dir/"multi.tif",in);}catch(const std::runtime_error&){rejected=true;}
    require(rejected,"multi-plane/lane TIFF accepted implicit selection");
    in.z=1;in.channel=1;
    require(fingerprint(readMovie(dir/"multi.tif",in))==fingerprint(m),"explicit TIFF plane/lane differs from NPY");
    in.z=in.channel=-1;
    auto command=[&](std::vector<std::wstring> args) {
        std::vector<wchar_t*> a;for(auto& v:args)a.push_back(v.data());
        require(run(int(a.size()),a.data(),true)==0,"CPU CLI test failed");
    };
    const auto path=[&](const char* name){return (dir/name).wstring();};
    command({L"neo2p_deepcad",L"--deepcad-train",path("input.npy"),path("model"),L"--valid",path("valid.npy"),
        L"--cpu",L"--patch-t",L"8",L"--patch-xy",L"8",L"--batch-size",L"1",L"--epochs",L"1",
        L"--steps-per-epoch",L"1",L"--val-batches",L"1",L"--val-frac",L"0.5"});
    const auto meta=readJson(dir/"model/meta.json");
    require(meta["total_patches"]==1&&meta["fingerprint_fnv1a64"]==fingerprint(m)&&meta["val_losses"].size()==1&&
        fs::is_regular_file(dir/"model/weights_best.pt")&&meta["best_val_epoch"]==1&&meta["last_val_epoch"]==1&&meta["best_val_loss"]==meta["last_val_loss"],
        "training metadata incorrect");
    const std::vector<std::wstring> inference{L"neo2p_deepcad",L"--deepcad-infer",path("input.npy"),path("model"),path("eval.npy"),
        L"--valid",path("valid.npy"),L"--cpu"};
    command(inference);
    std::vector<int64_t> shape;std::vector<float> out;
    require(neo2p::readNpyAs(dir/"eval.npy","<f4",shape,out)&&shape==std::vector<int64_t>{t,h,w},"CLI NPY output incorrect");
    auto best=inference;best[4]=path("best.npy");best.insert(best.end(),{L"--checkpoint",L"best"});command(best);
    std::vector<float> bestOut;require(neo2p::readNpyAs(dir/"best.npy","<f4",shape,bestOut)&&bestOut==out&&readJson(dir/"best.npy.json")["checkpoint"]=="best",
        "best checkpoint not selectable or differs from sole epoch");
    for(int f=0;f<t;++f)for(size_t k=0;k<pixels;++k) {
        const size_t i=size_t(f)*pixels+k;
        require(valid[f]?std::isfinite(out[i]):out[i]==ref.data[i],"CLI missing-frame/finite check failed");
    }
    InferOptions o;o.cpu=true;o.patch=8;
    Json oldReport;
    const Stats s{meta["input_mean"].get<float>(),meta["input_std"].get<float>()};
    auto old=infer(ref,dir/"model/weights.pt",s,o,oldReport);
    require(out==old.data,"streaming CLI differs from full-memory eval");
    command({L"neo2p_deepcad",L"--deepcad-infer",path("input.npy"),path("model"),path("fallback.npy"),
        L"--valid",path("valid.npy"),L"--cpu",L"--ram-gb",L"0.0000051"});
    std::vector<float> fallback;
    require(neo2p::readNpyAs(dir/"fallback.npy","<f4",shape,fallback)&&fallback==out,"random-access NPY output differs");
    const auto fallbackMeta=readJson(dir/"fallback.npy.json");
    require(fallbackMeta["buffered_output_time_tiles"]==0&&fallbackMeta["buffered_output_bands"]==0,"small-budget test did not exercise random-access output");
    BinSums bins;bins.size=7;bins.count=t/bins.size;bins.acquired=valid;bins.acquired[18]=1;
    require(neo2p::writeNpy(dir/"acquired.npy","|u1",{t},bins.acquired),"cannot write acquired mask");
    auto accum=[&](const std::vector<float>& frames){
        std::vector<float> sum(size_t(bins.count)*pixels,0.f);
        for(int i=0;i<bins.count*bins.size;++i)if(bins.acquired[i])
            for(size_t k=0;k<pixels;++k)sum[size_t(i/bins.size)*pixels+k]+=frames[size_t(i)*pixels+k];
        return sum;
    };
    command({L"neo2p_deepcad",L"--deepcad-infer",path("input.npy"),path("model"),path("bins.npy"),
        L"--valid",path("valid.npy"),L"--cpu",L"--bin-sums",L"7",L"--bin-count",std::to_wstring(bins.count),L"--acquired",path("acquired.npy")});
    std::vector<float> sums;auto expectedSums=accum(out);
    require(neo2p::readNpyAs(dir/"bins.npy","<f4",shape,sums)&&shape==std::vector<int64_t>{bins.count,h,w}&&
        std::memcmp(sums.data(),expectedSums.data(),sums.size()*4)==0,"CLI direct bins differ from chronological float sums");
    // Observation masks are independent of the network's valid frames.
    // Include an acquired frame excluded from training, and noncontiguous row holes.
    const size_t rw=(size_t(w)+63)/64;
    std::vector<uint64_t> bits(size_t(t)*h*rw);
    for(int i=0;i<t;++i)for(int y=0;y<h;++y)for(int x=0;x<w;++x)
        if((i+y+x)%7==0)bits[(size_t(i)*h+y)*rw+x/64]|=uint64_t(1)<<(x%64);
    {std::ofstream f(dir/"bin-invalid.bits",std::ios::binary);f.write(reinterpret_cast<const char*>(bits.data()),std::streamsize(bits.size()*8));require(bool(f),"write bin mask");}
    command({L"neo2p_deepcad",L"--deepcad-infer",path("input.npy"),path("model"),path("masked-bins.npy"),
        L"--valid",path("valid.npy"),L"--cpu",L"--bin-sums",L"7",L"--bin-count",std::to_wstring(bins.count),
        L"--acquired",path("acquired.npy"),L"--bin-invalid",path("bin-invalid.bits")});
    expectedSums.assign(expectedSums.size(),0.f);
    for(int i=0;i<bins.count*bins.size;++i)if(bins.acquired[i])
        for(int y=0;y<h;++y)for(int x=0;x<w;++x)if(!(bits[(size_t(i)*h+y)*rw+x/64]>>(x%64)&1ULL))
            expectedSums[size_t(i/bins.size)*pixels+size_t(y)*w+x]+=out[size_t(i)*pixels+size_t(y)*w+x];
    require(neo2p::readNpyAs(dir/"masked-bins.npy","<f4",shape,sums)&&shape==std::vector<int64_t>{bins.count,h,w}&&
        std::memcmp(sums.data(),expectedSums.data(),sums.size()*4)==0,"CLI masked direct sums differ from full movie");
    // Nonconstant trained weights, several time/spatial tiles, shifted final
    // tiles and invalid frames. Official overlaps preserve last-write-wins.
    for(auto profile:{Profile::Eval,Profile::Official}){
        o.profile=profile;
        old=infer(ref,dir/"model/weights.pt",s,o,oldReport);
        for(double gb:{1.,.00000945,.000006,.0000051}){
            o.ramGb=gb;Json streamReport;std::fill(out.begin(),out.end(),-12345.f);
            inferTo(m,dir/"model/weights.pt",s,o,[&](int t,int y,int x,int nh,int nw,const float* src){
                for(int j=0;j<nh;++j)std::copy_n(src+size_t(j)*nw,nw,out.data()+ref.offset(t,y+j,x));
            },streamReport);
            size_t diff=0;
            for(size_t i=0;i<out.size();++i)
                diff+=std::memcmp(&out[i],&old.data[i],sizeof(float))!=0&&!(std::isnan(out[i])&&std::isnan(old.data[i]));
            require(diff==0&&streamReport["output_nan_voxels"]==oldReport["output_nan_voxels"]&&
                streamReport["anomalies"]==oldReport["anomalies"],"streaming/reference pixel or anomaly mismatch");
            if(profile==Profile::Eval&&gb==.00000945)require(streamReport["buffered_input_bands"].get<int>()>0,"input band test did not exercise bands");
            if(profile==Profile::Eval&&gb==.000006)require(streamReport["buffered_output_bands"].get<int>()>0,"output band test did not exercise bands");
            std::cout<<"Streaming parity: "<<(profile==Profile::Eval?"eval":"official")<<", "<<out.size()
                <<" pixels, differing="<<diff<<", buffer budget="<<streamReport["ram_budget_bytes"]<<std::endl;
        }
        if(oldReport["output_nan_voxels"]==0&&oldReport["output_inf_voxels"]==0){
            o.ramGb=.000012;
            Json sumReport;auto expected=accum(old.data);std::fill(sums.begin(),sums.end(),-12345.f);
            inferTo(m,dir/"model/weights.pt",s,o,[&](int b,int y,int x,int nh,int nw,const float* src){
                require(y==0&&x==0&&nh==h&&nw==w,"direct bin sink did not write full bin");
                std::copy_n(src,pixels,sums.data()+size_t(b)*pixels);
            },sumReport,bins);
            require(std::memcmp(sums.data(),expected.data(),sums.size()*4)==0&&sumReport["output_layout"]=="bin_sums",
                "direct-bin streaming/reference sum mismatch");
            std::cout<<"Direct-bin parity: "<<(profile==Profile::Eval?"eval":"official")<<", "<<sums.size()<<" sums, differing=0"<<std::endl;
        }
    }
    rejected=false;try{command(inference);}catch(const std::runtime_error&){rejected=true;}
    require(rejected,"CLI accepted overwriting existing output");
    writeJson(dir/"ops.json",{{"Ly",h},{"Lx",w},{"frames_per_file",{19,19}}});
    rejected=false;try{(void)readMovie(dir/"input.npy",in);}catch(const std::runtime_error&){rejected=true;}
    require(rejected,"implicitly joined input accepted");
    in.allowJoinedReference=true;
    require(fingerprint(readMovie(dir/"input.npy",in))==fingerprint(m),"explicit compatibility join changed input");
    std::cout<<"DeepCAD CPU CLI I/O, plane/lane selection, train/infer round trip and member boundary tests OK\n";
}
int run(int argc,wchar_t** argv,bool selfTestInvocation) {
    if(argc>=2&&std::wstring(argv[1])==L"--self-test") {
        require(argc==2||(argc==3&&std::wstring(argv[2])==L"--cpu"),"self-test accepts only --cpu");
        selfTest(argc==3);return 0;
    }
    if(argc>=2&&std::wstring(argv[1])==L"--self-test-io") {
        require(argc==2,"self-test-io takes no options (always CPU)");
        selfTestIo();return 0;
    }
    if(argc>=2&&std::wstring(argv[1])==L"--golden") {
        require(argc==5||(argc==6&&std::wstring(argv[5])==L"--cpu"),"--golden WEIGHTS.pt INPUT.npy EXPECTED.npy [--cpu]");
        golden(argv[2],argv[3],argv[4],argc==6);return 0;
    }
    if(argc>=2&&std::wstring(argv[1])==L"--import") {
        require(argc==5,"--import PYTHON.pth META.json MODEL_DIR");
        const fs::path dir=neo2p::ioPath(argv[4],64);
        std::string err;if(!neo2p::checkRunDirectory(dir,err))throw std::runtime_error(err);
        ensureNew(dir/"weights.pt");ensureNew(dir/"meta.json");
        auto j=readJson(argv[3]);require(j.contains("input_mean")&&j.contains("input_std"),"import metadata lacks normalization");
        j["upstream"]=upstream;j["imported_checkpoint"]=fs::path(argv[2]).u8string();
        fs::create_directories(dir);importWeights(argv[2],dir/"weights.pt");writeJson(dir/"meta.json",j);
        return 0;
    }
    if(argc==2&&std::wstring(argv[1])==L"--bin-sums-capability"){
        std::cout<<"deepcad-bin-sums-v2"<<std::endl;return 0;
    }
    const bool training=argc>=2&&std::wstring(argv[1])==L"--deepcad-train";
    const bool inference=argc>=2&&std::wstring(argv[1])==L"--deepcad-infer";
    const bool checking=argc>=2&&std::wstring(argv[1])==L"--deepcad-check";
    if(!training&&!inference&&!checking) {
        std::cerr<<"neo2p_deepcad --deepcad-train MOVIE MODEL_DIR [--epochs N --steps-per-epoch N --batch-size N --patch-t N --patch-xy N --lr R --val-frac R --val-batches N --seed N]\n"
                   "neo2p_deepcad --deepcad-infer MOVIE MODEL_DIR OUT.npy [--profile eval|official --patch N --checkpoint last|best]\n"
                   "Optional detection sums: --bin-sums N --bin-count N --acquired MASK.npy [--bin-invalid ROW_MASK.bits]\n"
                   "neo2p_deepcad --deepcad-check MOVIE OUT.json (CPU noise lag1)\n"
                   "Both: [--cpu --fp32 --ram-gb GiB --valid MASK.npy --support ROWS.npy --image H,W --zero-filled --z Z --channel C --subtract-ad-zero]\n"
                   "CPU train/infer requires allow_cpu: true in neo2p_deepcad.yaml next to this executable; CPU training is extremely slow. No fallback from CUDA.\n"
                   "Benchmark only: [--allow-joined-reference] (match historical Python joined-session input)\n"
                   "neo2p_deepcad --import PYTHON.pth META.json MODEL_DIR | --golden WEIGHTS.pt INPUT.npy EXPECTED.npy [--cpu]\n"
                   "Tests: --self-test [--cpu] | --self-test-io (always CPU)\n";
        return 2;
    }
    require(argc>=(inference?5:4),"missing required positional arguments");
    InputOptions in;in.diagnosticOnly=checking;TrainOptions tr;InferOptions inf;std::string checkpoint="last";BinSums bins;fs::path acquired,binInvalid;
    for(int i=inference?5:4;i<argc;++i) {
        const std::wstring a=argv[i];
        if(a==L"--cpu"){tr.cpu=inf.cpu=true;continue;}
        if(a==L"--fp32"){tr.amp=inf.amp=false;continue;}
        if(a==L"--zero-filled"){in.zeroFilled=true;continue;}
        if(a==L"--subtract-ad-zero"){in.subtractAdZero=true;continue;}
        if(a==L"--allow-joined-reference"){in.allowJoinedReference=true;continue;}
        require(i+1<argc,"missing option value");const auto* v=argv[++i];
        if(a==L"--valid")in.valid=v;
        else if(a==L"--support")in.support=v;
        else if(a==L"--ram-gb")tr.ramGb=inf.ramGb=floatArg(v);
        else if(a==L"--image"){wchar_t suffix;require(std::swscanf(v,L"%d,%d%c",&in.h,&in.w,&suffix)==2&&in.h>0&&in.w>0,"bad --image");}
        else if(a==L"--z")in.z=intArg(v,0,INT_MAX);
        else if(a==L"--channel")in.channel=intArg(v,0,INT_MAX);
        else if(training&&a==L"--patch-t")tr.patchT=intArg(v,8,512);
        else if(training&&a==L"--patch-xy")tr.patchXY=intArg(v,8,512);
        else if(training&&a==L"--batch-size")tr.batch=intArg(v,1,64);
        else if(training&&a==L"--epochs")tr.epochs=intArg(v,1,100000);
        else if(training&&a==L"--steps-per-epoch")tr.steps=intArg(v,1,1000000);
        else if(training&&a==L"--val-batches")tr.valBatches=intArg(v,1,100000);
        else if(training&&a==L"--lr")tr.lr=floatArg(v);
        else if(training&&a==L"--val-frac")tr.valFraction=floatArg(v);
        else if(training&&a==L"--seed")tr.seed=intArg(v,0,INT_MAX-999);
        else if(inference&&a==L"--patch")inf.patch=intArg(v,8,512);
        else if(inference&&a==L"--bin-sums")bins.size=intArg(v,1,INT_MAX);
        else if(inference&&a==L"--bin-count")bins.count=intArg(v,1,INT_MAX);
        else if(inference&&a==L"--acquired")acquired=v;
        else if(inference&&a==L"--bin-invalid")binInvalid=v;
        else if(inference&&a==L"--checkpoint"){
            const std::wstring s=v;require(s==L"last"||s==L"best","checkpoint must be last or best");checkpoint=fs::path(s).u8string();
        }
        else if(inference&&a==L"--profile"){
            const std::wstring s=v;require(s==L"eval"||s==L"official","unknown inference profile");
            inf.profile=s==L"eval"?Profile::Eval:Profile::Official;
        } else throw std::runtime_error("unknown option: "+fs::path(a).u8string());
    }
    if((training||inference)&&!selfTestInvocation){
        namespace policy=neo2p::preprocess;
        std::string err;
        if(!policy::deepCadCpuPolicy(policy::deepCadSelfExe()).permits(tr.cpu?"cpu":"cuda",err))throw std::runtime_error(err);
        if(tr.cpu)std::cerr<<policy::deepCadCpuWarning()<<std::endl;
    }
    const fs::path input=neo2p::ioPath(argv[2],64),dir=neo2p::ioPath(argv[3],64);
    const auto m=readMovie(input,in);
    std::cout<<"Loaded "<<m.t<<" x "<<m.h<<" x "<<m.w<<" (streaming input metadata)"<<std::endl;
    if(checking){
        ensureNew(dir);const auto j=noiseLag1(m);writeJson(dir,j);
        std::cout<<"[DeepCAD-RT] temporal noise lag1: "<<j.dump()<<std::endl;
        if(j.value("warning",false))std::cerr<<j.at("message").get<std::string>()<<" (lag1="<<j.at("lag1").dump()<<")"<<std::endl;
    }else if(training) {
        std::string pathError;if(!neo2p::checkRunDirectory(dir,pathError))throw std::runtime_error(pathError);
        for(const auto* leaf:{"weights.pt","weights_best.pt","meta.json"})ensureNew(dir/leaf);
        auto report=train(m,dir,tr);report["input"]=input.u8string();
        report["allow_joined_reference"]=in.allowJoinedReference;
        recordPeakRam(report);
        writeJson(dir/"meta.json",report);
        std::cout<<"[DeepCAD-RT] RAM "<<report.dump()<<std::endl;
    } else {
        const fs::path output=neo2p::ioPath(argv[4],32),meta=neo2p::ioPath(output.wstring()+L".json");
        require(output.extension()==L".npy","inference output must be float32 .npy");
        ensureNew(output);ensureNew(meta);
        const auto j=readJson(dir/"meta.json");
        if(!inf.patch&&inf.profile==Profile::Eval&&j.contains("patch_size")) {
            const auto p=j.at("patch_size");if(p.size()==3&&p[0]==p[1]&&p[1]==p[2])inf.patch=p[0].get<int>();
        }
        if(output.has_parent_path())fs::create_directories(output.parent_path());
        struct Cleanup {fs::path movie,meta;bool complete=false;~Cleanup(){if(!complete){std::error_code ec;neo2p::removeRunEntry(movie,ec);neo2p::removeRunEntry(meta,ec);}}} cleanup{output,meta};
        if(bins.size||bins.count||!acquired.empty()){
            std::vector<int64_t> sh;std::string dtype;std::vector<char> v;
            require(bins.size>0&&bins.count>0&&int64_t(bins.size)*bins.count<=m.t&&
                    neo2p::readNpy(acquired,dtype,sh,v)&&sh==std::vector<int64_t>{m.t}&&v.size()==size_t(m.t)&&
                    (dtype=="|u1"||dtype=="|b1"),"--bin-sums and --bin-count require --acquired uint8/bool T mask");
            bins.acquired.assign(v.begin(),v.end());
        }
        std::ifstream bitFile;std::vector<uint64_t> bitFrame;int cached=-1;
        if(!binInvalid.empty()){
            const size_t words=size_t(m.h)*((size_t(m.w)+63)/64);
            require(bins.size>0&&fs::file_size(binInvalid)==uint64_t(m.t)*words*sizeof(uint64_t),"invalid detection mask size");
            bitFile.open(binInvalid,std::ios::binary);require(bool(bitFile),"cannot open detection mask");
            bitFrame.resize(words);
            bins.invalidFrame=[&,words](int t)->const uint64_t*{
                if(cached!=t){bitFile.seekg(std::streamoff(uint64_t(t)*words*8));
                    require(bool(bitFile.read(reinterpret_cast<char*>(bitFrame.data()),std::streamsize(words*8))),"cannot read detection mask");cached=t;}
                return bitFrame.data();
            };
        }
        neo2p::NpyWriter writer;require(writer.open(output,"<f4",{bins.size?bins.count:m.t,m.h,m.w}),"cannot create denoised output");
        Json report;
        const fs::path weights=dir/(checkpoint=="best"?"weights_best.pt":"weights.pt");
        require(fs::is_regular_file(weights),"selected checkpoint missing (older models may only have last)");
        inferTo(m,weights,{j.at("input_mean").get<float>(),j.at("input_std").get<float>()},inf,
            [&](int t,int y,int x,int nh,int nw,const float* values){
                if(nw==m.w)require(writer.writeAt(uint64_t(m.offset(t,y,x))*4,values,size_t(nh)*nw*4),"cannot write denoised output");
                else for(int i=0;i<nh;++i)require(writer.writeAt(uint64_t(m.offset(t,y+i,x))*4,values+size_t(i)*nw,size_t(nw)*4),"cannot write denoised output");
            },report,bins);
        std::cout<<"[DeepCAD-RT] writing output"<<std::endl;
        require(writer.close(),"cannot close denoised output");
        report["input"]=input.u8string();report["model"]=dir.u8string();
        report["checkpoint"]=checkpoint;
        report["allow_joined_reference"]=in.allowJoinedReference;
        recordPeakRam(report);writeJson(meta,report);cleanup.complete=true;std::cout<<report.dump(2)<<std::endl;
    }
    return 0;
}
}
int wmain(int argc,wchar_t** argv) {
    try{return run(argc,argv);}
    catch(const std::exception& e){std::cerr<<"DeepCAD-RT: "<<e.what()<<"\n";return 1;}
}
