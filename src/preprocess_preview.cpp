// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE).
#include "preprocess_preview.h"
#include "session.h"
#include "run_path.h"
#include "export_file.h"
#include "recording_process.h"
#include "npy.h"
#include "finite_bits.h"
#include <cmath>
#include <cstring>
#include <limits>
#include <sstream>
#include <iomanip>
#include <list>
#include <unordered_map>
#include <thread>

namespace neo2p::preprocess {
namespace fs=std::filesystem;
using namespace core::vproc;
using json=nlohmann::json;

static json fileIdentity(const fs::path& p){
    return {{"path",normalizedLogicalPath(p).u8string()},{"bytes",fs::file_size(ioPath(p))},{"modified",fs::last_write_time(ioPath(p)).time_since_epoch().count()}};
}
static json motionIdentity(const fs::path& p){
    json id=fileIdentity(p);auto side=p;side.replace_extension(p.extension()==".f32"?".json":".f32");
    id["sidecar"]=neo2p::runPathExists(ioPath(side))?fileIdentity(side):json(nullptr);return id;
}

ExternalMovie::~ExternalMovie(){
    if(data_)UnmapViewOfFile(data_);
    if(map_)CloseHandle(map_);
    if(file_!=INVALID_HANDLE_VALUE)CloseHandle(file_);
}
bool ExternalMovie::open(const fs::path& path,std::string& err){
    if(data_)return err="External movie already open",false;
    if(path.extension()==L".npy"){
        std::FILE* f=_wfopen(ioPath(path).wstring().c_str(),L"rb");
        if(!f)return err="Cannot open NPY",false;
        std::string d;std::vector<int64_t> shape;
        const bool ok=readNpyHeader(f,d,shape);
        const auto start=_ftelli64(f);std::fclose(f);
        if(!ok||start<0||shape.size()!=3||std::any_of(shape.begin(),shape.end(),[](int64_t n){return n<=0||n>INT32_MAX;}))
            return err="Expected C-order NPY with shape (T,Y,X)",false;
        T=int(shape[0]);H=int(shape[1]);W=int(shape[2]);offset_=uint64_t(start);
        if(d=="<f4"){bits_=32;format_=3;}
        else if(d=="<u2"){bits_=16;format_=1;}
        else if(d=="<i2"){bits_=16;format_=2;}
        else return err="External NPY must be float32, uint16 or int16 (little endian)",false;
    }
    file_=CreateFileW(ioPath(path).wstring().c_str(),GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
    LARGE_INTEGER size{};
    if(file_==INVALID_HANDLE_VALUE||!GetFileSizeEx(file_,&size)||size.QuadPart<=0)return err="Cannot open external movie",false;
    size_=uint64_t(size.QuadPart);
    map_=CreateFileMappingW(file_,nullptr,PAGE_READONLY,0,0,nullptr);
    if(map_)data_=static_cast<const uint8_t*>(MapViewOfFile(map_,FILE_MAP_READ,0,0,0));
    if(!data_)return err="Cannot map external movie",false;
    if(bits_){
        const uint64_t frameBytes=uint64_t(W)*H*(bits_/8);
        if(offset_>size_||frameBytes>(size_-offset_)/T||frameBytes*T!=size_-offset_)return err="NPY file size differs from shape",false;
    }else{
        TiffInfo info;
        if(!readTiff(data_,size_,info,err,true))return false;
        W=info.W;H=info.H;bits_=info.bits;format_=info.sampleFormat;bigEndian_=info.bigEndian;
        if(format_<1||format_>3||info.pages.size()>INT32_MAX||W<=0||H<=0)return err="Unsupported external TIFF",false;
        pages_=std::move(info.pages);T=int(pages_.size());
        // ImageJ may keep one IFD and consecutive pages. Refuse ambiguous
        // multi-channel/Z TIFFs rather than silently flattening them into time.
        auto dimension=[&](const char* key){const auto s=tiffValue(info.description,key);return s.empty()?1:std::stoi(s);};
        if(dimension("channels")!=1||dimension("slices")!=1)return err="External TIFF must be one TYX lane",false;
        const int frames=dimension("frames"),images=dimension("images");
        if(T==1&&images>1){
            const uint64_t bytes=uint64_t(W)*H*(bits_/8);
            if(pages_[0]>size_||bytes>(size_-pages_[0])/images)return err="Truncated ImageJ external TIFF",false;
            const auto start=pages_[0];pages_.resize(size_t(images));
            for(int i=0;i<images;++i)pages_[size_t(i)]=start+uint64_t(i)*bytes;
            T=images;
        }
        if((frames>1&&frames!=T)||(images>1&&images!=T))return err="External TIFF frame count differs from metadata",false;
    }
    return true;
}
bool ExternalMovie::read(int t,float* out)const{
    if(!data_||t<0||t>=T||!out)return false;
    const size_t px=size_t(W)*H;const uint64_t bytes=uint64_t(px)*(bits_/8);
    const uint64_t at=pages_.empty()?offset_+uint64_t(t)*bytes:pages_[size_t(t)];
    if(at>size_||bytes>size_-at)return false;
    const auto* p=data_+at;
    if(bits_==32&&!bigEndian_)std::memcpy(out,p,size_t(bytes));
    else for(size_t i=0;i<px;++i){
        if(bits_==32){uint32_t v=uint32_t(p[0])<<24|uint32_t(p[1])<<16|uint32_t(p[2])<<8|p[3];std::memcpy(out+i,&v,4);p+=4;}
        else {uint16_t v=bigEndian_?uint16_t(p[0]<<8|p[1]):uint16_t(p[1]<<8|p[0]);out[i]=format_==2?float(int(v)-(v&0x8000?65536:0)):float(v);p+=2;}
    }
    return std::all_of(out,out+px,[](float v){return std::isfinite(v);});
}

static void previewInvalid(const core::Frame& f,int lane,std::vector<uint64_t>& bits){
    bits.clear();
    if(f.hasInvalid())bits.assign(f.invalidPlane(lane),f.invalidPlane(lane)+size_t(f.height)*f.invalidRowWords());
}
static bool previewRawFrame(const Recording& r,int t,int z,int path,int lane,core::Frame& f,PlaneReader& rd){
    return r.laneAcquired(t,z,path,lane)&&planeFrame(r,t,z,path,nullptr,f,&rd)&&
        lane<f.channels&&r.laneAcquired(t,z,path,lane);
}
bool previewMemoryPlan(int W,int H,int T,int begin,int count,const Filters& f,double budgetGiB,
                       PreviewMemoryPlan& plan,std::string& err){
    plan={};
    if(W<=0||H<=0||T<=0||begin<0||begin>=T||count<1)return err="Invalid preview range",false;
    if(!std::isfinite(budgetGiB)||budgetGiB<1||budgetGiB>8)return err="Preview memory budget (GiB) must be between 1 and 8",false;
    if(!f.valid(err))return false;
    const double gib=double(uint64_t(1)<<30),budget=budgetGiB*gib;
    const double px=double(W)*H,mask=double(H)*((uint64_t(W)+63)/64)*8;
    const bool llr=f.llr!=denoise::Method::None;
    const int radius=llr?32:f.time==FilterKind::Gaussian?int(std::ceil(3*f.t)):f.time==FilterKind::None?0:int(f.t)/2;
    PreviewMemoryPlan demand;std::string ignored;
    previewDemandMemoryPlan(W,H,T,begin,count,f,budgetGiB,demand,ignored);
    auto calc=[&](int n,int& lo,int& hi){
        auto bytes=[&]{const double N=double(hi)-lo;return px*(2.*n+2.*N)*sizeof(float)+mask*(2.*n+N);};
        int r=radius;
        auto bounds=[&]{lo=std::max(0,begin-r);hi=int(std::min<int64_t>(T,int64_t(begin)+n+r));};
        bounds();
        if(llr)while(r&&bytes()>budget){--r;bounds();}
        return std::max(bytes(),demand.requiredGiB*gib+double(n)*(2.*px*sizeof(float)+2.*mask+128.));
    };
    int n=std::min(count,T-begin);plan.count=n;
    const double needed=calc(n,plan.lo,plan.hi);plan.requiredGiB=needed/gib;
    int low=0,high=T-begin;
    while(low<high){
        const int mid=low+int((int64_t(high)-low+1)/2);int lo,hi;
        if(calc(mid,lo,hi)<=budget)low=mid;else high=mid-1;
    }
    plan.maxFrames=low;
    if(needed>budget){
        std::ostringstream a;a<<std::fixed<<std::setprecision(3)<<"Preview requires "<<plan.requiredGiB<<" GiB; budget "<<budgetGiB
            <<" GiB; reduce Frames to about "<<plan.maxFrames<<" (or increase Preview memory budget).";
        return err=a.str(),false;
    }
    return true;
}


namespace {
struct PreviewPair {
    std::vector<float> before,after;
    std::vector<uint64_t> beforeInvalid,afterInvalid;
};
struct PreviewBase {
    std::vector<float> before,registered;
    std::vector<uint64_t> beforeInvalid,invalid;
};
// Bounded LRU; even all-missing frames are cached. Values currently in use
// are held by the caller until a reduction finishes.
template<class V> class PreviewLru {
    using Entry=std::pair<int,std::shared_ptr<V>>;
    std::list<Entry> order_;
    std::unordered_map<int,typename std::list<Entry>::iterator> map_;
public:
    size_t limit=1;
    std::shared_ptr<V> get(int t) {
        auto it=map_.find(t);if(it==map_.end())return {};
        order_.splice(order_.begin(),order_,it->second);return it->second->second;
    }
    void put(int t,const std::shared_ptr<V>& v) {
        if(auto it=map_.find(t);it!=map_.end()){order_.erase(it->second);map_.erase(it);}
        order_.emplace_front(t,v);map_[t]=order_.begin();
        while(order_.size()>limit){map_.erase(order_.back().first);order_.pop_back();}
    }
};
// Separate read-only mapped mask. The acquisition mask is one byte per frame;
// never allocate another movie-sized array or read the entire NPY.
class PreviewMask {
    FILE* f_=nullptr;int64_t offset_=0;
public:
    ~PreviewMask(){if(f_)std::fclose(f_);}
    bool open(const fs::path& p,int T){
        f_=_wfopen(ioPath(p).wstring().c_str(),L"rb");if(!f_)return false;
        std::string d;std::vector<int64_t> sh;
        if(!readNpyHeader(f_,d,sh)||d!="|u1"||sh!=std::vector<int64_t>{T})return false;
        offset_=_ftelli64(f_);if(offset_<0||_fseeki64(f_,0,SEEK_END))return false;
        return _ftelli64(f_)==offset_+T;
    }
    int read(int t){return _fseeki64(f_,offset_+t,SEEK_SET)?EOF:std::fgetc(f_);}
};
// LLR/Wiener fits a local window, not a single independent frame. Use the
// same deterministic, size-bounded blocks in RAM and on-demand. The context
// is capped by padded FFT size to keep its dense matrices bounded.
int llrSpan(int W,int H){
    auto pow2=[](int n){int q=1;while(q<n&&q<8192)q*=2;return q;};
    return int(std::clamp((uint64_t(128)<<20)/(uint64_t(pow2(W))*pow2(H)*4),uint64_t(2),uint64_t(80)));
}
int finiteRadius(const Filters& f){return !f.configured()||f.deepcad.enabled?0:f.time==FilterKind::Gaussian?int(std::ceil(3*f.t)):f.time==FilterKind::None?0:int(f.t)/2;}
}
bool previewDemandMemoryPlan(int W,int H,int T,int begin,int count,const Filters& f,double budgetGiB,
                             PreviewMemoryPlan& p,std::string& err){
    p={};
    if(W<=0||H<=0||T<=0||begin<0||begin>=T||count<1)return err="Invalid preview range",false;
    if(!std::isfinite(budgetGiB)||budgetGiB<1||budgetGiB>8)return err="Preview memory budget (GiB) must be between 1 and 8",false;
    if(!f.valid(err))return false;
    const int rad=finiteRadius(f);
    const bool llr=f.llr!=denoise::Method::None;
    const int context=llr?std::min(T,llrSpan(W,H)):std::min(T,2*rad+1);
    const double px=double(W)*H,mask=double(H)*((uint64_t(W)+63)/64)*8.;
    const double gib=double(uint64_t(1)<<30);
    // Count all simultaneously pinned input/output frames, masks, temporary
    // spatial buffers, texture/mean staging; LLR has extra FFT/covariance data.
    const double need=(context+std::max(10.,llr?double(context/5+2):0.))*(2*px*4+2*mask)+(llr?std::max(64.*px*4,8.*context*px*4):16.*px*4);
    p.count=std::min(count,T-begin);p.lo=std::max(0,begin-rad);p.hi=int(std::min<int64_t>(T,int64_t(begin)+p.count+rad));p.maxFrames=T-begin;
    p.requiredGiB=(need+double(p.count)*24.)/gib;
    if(p.requiredGiB>budgetGiB){
        std::ostringstream why;why<<std::fixed<<std::setprecision(3)<<"Preview filter context requires "<<p.requiredGiB
           <<" GiB; budget "<<budgetGiB<<" GiB; reduce the temporal window or increase Preview memory budget.";
        return err=why.str(),false;
    }
    return true;
}
class PreviewFrames {
public:
    PreviewRequest q;
    int W=0,H=0,T=0,n=0;
    std::shared_ptr<ViewScan> scan;
    MotionTable motion;
    bool motionApplied=false;
    ExternalMovie reference,external,input,output;
    PreviewMask mask;
    PlaneReader reader;
    core::Frame legacy,moved;
    core::motion::ThreadPool one{1};
    ShotNoise shot;
    std::unique_ptr<FiniteFilter> finite;
    std::unique_ptr<Anscombe> gat;
    std::mutex mutex;
    PreviewLru<PreviewBase> baseCache;
    PreviewLru<PreviewPair> pairCache;
    // On-demand buffers use only a small fraction of the budget for cached
    // completed frames; reserve the majority for pinned temporal context.
    void configureCache(double budget){
        const auto px=double(W)*H;
        const auto bytes=2*px*4+2.*H*((W+63)/64)*8;
        const int span=q.filters.llr!=denoise::Method::None?std::min(T,llrSpan(W,H)):std::min(T,2*finiteRadius(q.filters)+1);
        baseCache.limit=size_t(std::max(1,span));
        pairCache.limit=size_t(std::clamp(budget*double(uint64_t(1)<<30)/64/bytes,1.,8.));
        if(q.filters.llr!=denoise::Method::None)pairCache.limit=std::max(pairCache.limit,size_t(std::max(1,span/5)));
    }
    bool raw(int t,float* out,const std::atomic<bool>& cancel){
        const auto* r=q.recording.get();
        return !cancel&&(r?(r->laneAcquired(t,q.z,q.path,q.lane)&&r->readScanPlane(t,q.z,q.path*r->adCh+q.lane,out,reader.buf,reader.own[0])):reference.read(t,out));
    }
    bool registered(int t,std::vector<float>& v,std::vector<uint64_t>& bits){
        const auto* r=q.recording.get();if(!r)return false;
        if(scan)return scan->read(*r,t,q.z,q.path,q.lane,v,motionApplied?&motion:nullptr,nullptr,nullptr,&bits);
        if(!previewRawFrame(*r,t,q.z,q.path,q.lane,legacy,reader))return false;
        const auto& frame=motionApplied&&motion.apply(q.path,t,q.z,legacy,moved,one)?moved:legacy;
        const auto* p=frame.channel(q.lane);v.resize(size_t(W)*H);
        for(size_t i=0;i<v.size();++i)v[i]=float(p[i])-float(r->cfg.adZero);
        previewInvalid(frame,q.lane,bits);return true;
    }
    std::shared_ptr<PreviewBase> base(int t,const std::atomic<bool>& cancel){
        if(cancel)return {};
        if(auto v=baseCache.get(t))return v;
        auto b=std::make_shared<PreviewBase>();const auto* r=q.recording.get();const size_t px=size_t(W)*H;
        if(!r||r->laneAcquired(t,q.z,q.path,q.lane)){
            b->before.resize(px);
            if(r&&!scan&&q.external.empty()){
                if(previewRawFrame(*r,t,q.z,q.path,q.lane,legacy,reader)){
                    const auto* p=legacy.channel(q.lane);
                    for(size_t i=0;i<px;++i)b->before[i]=float(p[i])-float(r->cfg.adZero);
                    previewInvalid(legacy,q.lane,b->beforeInvalid);
                    const auto& frame=motionApplied&&motion.apply(q.path,t,q.z,legacy,moved,one)?moved:legacy;
                    p=frame.channel(q.lane);b->registered.resize(px);
                    for(size_t i=0;i<px;++i)b->registered[i]=float(p[i])-float(r->cfg.adZero);
                    previewInvalid(frame,q.lane,b->invalid);
                }else b->before.clear();
            }else if(raw(t,b->before.data(),cancel)){
                if(scan&&q.external.empty()){
                    if(!registered(t,b->registered,b->invalid))b->registered.clear();
                }else if(q.external.empty())b->registered=b->before;
            }else b->before.clear();
        }
        if(finite&&finite->needsPrepared()&&!b->registered.empty()){
            FilterCounts counts;finite->prepare(t,0,b->registered.data(),b->registered.data(),counts,&b->invalid);
        }
        if(cancel)return {};
        baseCache.put(t,b);return b;
    }
    bool llrBlock(int i,const std::atomic<bool>& cancel,std::string& err){
        const int span=std::min(T,llrSpan(W,H)),block=std::max(1,span/5),first=(i/block)*block,last=std::min(n,first+block);
        const int halo=std::max(1,(span-block)/2),lo=std::max(0,q.begin+first-halo),hi=std::min(T,q.begin+last+halo),N=hi-lo;
        const size_t px=size_t(W)*H;
        std::vector<std::shared_ptr<PreviewBase>> b;std::vector<uint8_t> valid(size_t(N),0);
        for(int t=lo;t<hi;++t){
            if(cancel)return err="Canceled",false;
            auto v=base(t,cancel);if(!v)return err="Canceled",false;
            if(std::any_of(v->invalid.begin(),v->invalid.end(),[](uint64_t w){return w!=0;}))
                return err="LLR/Wiener does not support partially invalid registered pixels; choose a finite filter or DeepCAD",false;
            valid[size_t(t-lo)]=!v->registered.empty();b.push_back(std::move(v));
        }
        std::vector<std::shared_ptr<PreviewPair>> frames;
        for(int k=first;k<last;++k){auto v=std::make_shared<PreviewPair>();auto& src=*b[size_t(q.begin+k-lo)];
            v->before=src.before;v->beforeInvalid=src.beforeInvalid;v->afterInvalid=src.invalid;frames.push_back(std::move(v));}
        denoise::Options o;o.method=q.filters.llr;o.patch=q.filters.llrPatch;o.chunk=std::max(2,N);o.overlap=0;o.cancel=&cancel;
        denoise::Diagnostics d;
        if(!denoise::run(N,H,W,[&](int t,float* v){
            if(cancel)return false;if(valid[size_t(t)]){std::copy_n(b[size_t(t)]->registered.data(),px,v);
                if(gat)for(size_t k=0;k<px;++k)v[k]=gat->forward(v[k]);}
            else std::fill_n(v,px,0.f);return true;
        },[&](int t,const float* v){
            if(cancel)return false;const int k=t+lo-q.begin-first;
            if(k>=0&&k<int(frames.size())&&valid[size_t(t)]){auto& dst=frames[size_t(k)]->after;dst.assign(v,v+px);
                if(gat)for(auto& x:dst)x=gat->inverse(x);}
            return true;
        },valid,o,d,err))return false;
        if(cancel)return err="Canceled",false;
        for(int k=first;k<last;++k)pairCache.put(k,frames[size_t(k-first)]);
        return true;
    }
    std::shared_ptr<PreviewPair> get(int i,const std::atomic<bool>& cancel,std::string& err){
        std::lock_guard<std::mutex> lock(mutex);if(cancel)return err="Canceled",nullptr;
        if(i<0||i>=n)return err="Preview frame out of range",nullptr;
        if(auto v=pairCache.get(i))return v;
        auto v=std::make_shared<PreviewPair>();const int t=q.begin+i;const size_t px=size_t(W)*H;
        if(!q.deepcadOutput.empty()){
            const int valid=mask.read(t);if(valid==EOF)return err="Cannot read DeepCAD preview mask",nullptr;
            if(valid){
                v->before.resize(px);v->after.resize(px);
                if(!input.read(t,v->before.data())||!output.read(t,v->after.data()))
                    return err="DeepCAD output has nonfinite values or cannot be read",nullptr;
                if(q.recording){std::vector<float> scratch;
                    if(!registered(t,scratch,v->beforeInvalid))return err="DeepCAD preview registered observation unavailable",nullptr;}
                v->afterInvalid=v->beforeInvalid;
            }
        }else if(q.filters.llr!=denoise::Method::None&&q.external.empty()){
            if(!llrBlock(i,cancel,err))return {};
            return pairCache.get(i);
        }else{
            auto b=base(t,cancel);if(!b)return err="Canceled",nullptr;
            v->before=b->before;v->beforeInvalid=b->beforeInvalid;
            if(!q.external.empty()){
                if(!v->before.empty()){v->after.resize(px);if(!external.read(t,v->after.data()))return err="Cannot read external frame (or non-finite samples)",nullptr;}
            }else if(!b->registered.empty()){
                v->afterInvalid=b->invalid;
                if(!finite)v->after=b->registered;
                else{
                    std::vector<std::shared_ptr<PreviewBase>> pinned;
                    std::vector<const float*> taps;std::vector<const std::vector<uint64_t>*> masks;
                    for(int j=finite->first(t);j<=finite->last(t);++j){
                        auto f=base(j,cancel);if(!f)return err="Canceled",nullptr;
                        taps.push_back(f->registered.empty()?nullptr:f->registered.data());masks.push_back(&f->invalid);
                        pinned.push_back(std::move(f));
                    }
                    FilterCounts counts;v->after.resize(px);finite->reduce(t,0,taps,v->after.data(),counts,masks);
                }
            }
        }
        if(cancel)return err="Canceled",nullptr;
        pairCache.put(i,v);return v;
    }
};
bool preview(const PreviewRequest& q,PreviewResult& a,const std::atomic<bool>& cancel,std::string& err){
    try{
        a={};if(cancel)return err="Canceled",false;
        auto source=std::make_shared<PreviewFrames>();auto& p=*source;p.q=q;
        const auto* r=q.recording.get();const auto& f=q.filters;
        if(!r&&!p.reference.open(q.reference,err))return false;
        const int W=p.W=r?r->W:p.reference.W,H=p.H=r?r->H:p.reference.H,T=p.T=r?r->T:p.reference.T;
        if(r&&(q.z<0||q.z>=r->Z||q.path<0||q.path>=r->planes||q.lane<0||q.lane>=r->adCh||q.path*r->adCh+q.lane>=r->C))return err="Invalid preview lane",false;
        if(!r&&(q.scan!=ScanMode::None||q.motion||f.gat))return err="Scan, motion and GAT require the original recording",false;
        PreviewMemoryPlan memory;
        if(!previewDemandMemoryPlan(W,H,T,q.begin,q.count,f,q.memoryGiB,memory,err))return false;
        if(q.buffer==PreviewBuffer::RAM&&!previewMemoryPlan(W,H,T,q.begin,q.count,f,q.memoryGiB,memory,err))return false;
        const int n=p.n=memory.count;a.W=W;a.H=H;a.begin=q.begin;a.frameCount=n;
        p.configureCache(q.memoryGiB);
        if(r)a.sourceIdentity=recordingIdentity(*r);
        if(!q.external.empty()){
            if(!p.external.open(q.external,err))return false;
            if(p.external.T!=T||p.external.W!=W||p.external.H!=H)return err="External movie shape must match selected recording lane (T,Y,X)",false;
        }
        if(r&&q.scan!=ScanMode::None){
            a.scan=!q.deepcadOutput.empty()?q.deepcadScan:q.scan==ScanMode::Auto?ViewScan::estimate(*r,q.geometry,n,cancel,err,q.kernel,q.begin,q.z):ViewScan::load(*r,q.scanFile,err);
            if(!a.scan)return false;
        }
        p.scan=a.scan;
        if(r){
            std::error_code ec;const bool exists=!q.motionFile.empty()&&neo2p::runPathExists(ioPath(q.motionFile),ec);
            std::string why;const auto original=exists?motionIdentity(q.motionFile):json(nullptr);
            if(!exists)a.motionStatus="No motion table";
            else if(!p.motion.load(q.motionFile,why))a.motionStatus="Cannot load motion table: "+why;
            else if(original!=motionIdentity(q.motionFile))a.motionStatus="Motion table changed during preview";
            else if(p.motion.T!=r->T||p.motion.Z!=r->Z||!std::any_of(p.motion.planes.begin(),p.motion.planes.end(),[&](const auto& m){return m.plane==q.path&&m.width==W&&m.height==H&&(m.channels.empty()||std::find(m.channels.begin(),m.channels.end(),q.lane)!=m.channels.end());}))a.motionStatus="Motion table dimensions/plane/lane differ";
            else if(p.motion.scanFingerprint!=(a.scan?a.scan->id():std::string()))a.motionStatus="Motion table scan fingerprint differs";
            else {a.motionCompatible=true;a.motionStatus="Motion table matches scan fingerprint";a.motionIdentity=original;}
        }
        p.motionApplied=a.motionApplied=q.motion&&a.motionCompatible;
        if(q.motion&&!a.motionCompatible)a.notice="Motion requested but not applied: "+a.motionStatus;
        if(!q.deepcadOutput.empty()){
            if(r&&(a.sourceIdentity!=q.deepcadSourceIdentity||(q.motion&&(!a.motionApplied||a.motionIdentity!=q.deepcadMotionIdentity))))
                return err="Recording or motion table changed after DeepCAD inference; rebuild result",false;
            if(!p.input.open(q.deepcadInput,err)||!p.output.open(q.deepcadOutput,err))return false;
            if(p.input.W!=W||p.input.H!=H||p.input.T!=T||p.output.W!=W||p.output.H!=H||p.output.T!=T||!p.mask.open(q.deepcadMask,T))
                return err="DeepCAD preview shape/mask mismatch",false;
            a.notice="DeepCAD-RT: input versus denoised output (same member/lane; unmeasured motion frames copied, acquisition gaps stay missing)";
        }else if(!q.external.empty())a.notice="External result (comparison only; replaces the output stage; no external observation mask)";
        else if(f.deepcad.enabled)a.notice+=" DeepCAD preview input only. Train and run inference to compare the denoised output.";
        else if(f.configured()){
            if(f.gat){
                json meta;double ns=0;const auto g=scanGeometry(*r,false,-1,meta,ns,a.scan?a.scan->manual():scan::GeometryOverride{});
                const int rad=f.llr!=denoise::Method::None?32:finiteRadius(f);
                const int lo=std::max(0,q.begin-rad),hi=int(std::min<int64_t>(T,int64_t(q.begin)+n+rad)),N=hi-lo;
                const int modelN=std::min(T,std::max(24,N)),modelLo=std::clamp(lo-(modelN-N)/2,0,T-modelN);
                if(!calibrateShotNoise(W,H,modelLo,modelLo+modelN,0,[&](int t,int,float* v){return p.raw(t,v,cancel);},[&](int t,int x,int y){
                    const size_t i=size_t(y)*W+x;return g.measured(g.direction(t,y),x)&&(r->gapMask.empty()||!(r->gapMask[i>>6]&(uint64_t(1)<<(i&63))));
                },p.shot,a.shot,cancel,err))return false;
                a.notice+=" GAT: local shot-noise fit; full-recording estimate may differ.";
            }
            if(f.llr==denoise::Method::None){
                p.finite=std::make_unique<FiniteFilter>();
                if(!p.finite->init(W,H,T,{0},{0,T},f,[&](int,int){return &p.shot;},err,uint64_t(q.memoryGiB*double(uint64_t(1)<<30))))return false;
            }else{
                if(f.gat)p.gat=std::make_unique<Anscombe>(p.shot);
                a.notice+=" LLR/Wiener: bounded local block fit (same for both buffer modes); full-recording output may differ.";
            }
        }
        if(q.buffer==PreviewBuffer::OnDemand){
            // Prepare one frame so validation errors appear before the GUI
            // enables actions, but do not walk the remaining selection.
            if(!p.get(0,cancel,err))return false;
            a.source=std::move(source);return !cancel;
        }
        a.before.resize(n);a.after.resize(n);a.beforeInvalid.resize(n);a.afterInvalid.resize(n);
        for(int i=0;i<n;++i){const auto v=p.get(i,cancel,err);if(!v)return false;
            a.before[i]=v->before;a.after[i]=v->after;a.beforeInvalid[i]=v->beforeInvalid;a.afterInvalid[i]=v->afterInvalid;}
        // An interval consisting solely of missing acquisition frames is a
        // valid (all-unobserved) preview, just as in on-demand mode.
        return !cancel;
    }catch(const std::exception& e){return err=e.what(),false;}
}
namespace {
template<class F> bool visitFrames(const PreviewResult& a,int first,int count,const std::atomic<bool>& cancel,std::string& err,F visit,std::atomic<int>* progress=nullptr){
    try{
        for(int t=std::max(0,first);t<a.count()&&t-first<count;++t){
            if(cancel)return err="Canceled",false;
            if(a.source){auto v=a.source->get(t,cancel,err);if(!v)return false;visit(t,v->before,v->after,v->beforeInvalid,v->afterInvalid);}
            else visit(t,a.before[size_t(t)],a.after[size_t(t)],a.beforeInvalid[size_t(t)],a.afterInvalid[size_t(t)]);
            if(progress){*progress=t-first+1;std::this_thread::yield();}
        }
        return !cancel;
    }catch(const std::exception& e){return err=e.what(),false;}
}
}
bool previewMeans(const PreviewResult& a,int first,int count,PreviewSeries& out,const std::atomic<bool>& cancel,std::string& err,std::atomic<int>* progress){
    const size_t px=size_t(a.W)*a.H;
    if(count==1&&first>=0&&first<a.count()){
        const float nan=std::numeric_limits<float>::quiet_NaN();
        return visitFrames(a,first,1,cancel,err,[&](int,const auto& b,const auto& v,const auto& mb,const auto& mv){
            auto copy=[&](const auto& src,const auto& mask,std::vector<float>& dst,std::vector<int>& n){
                dst.assign(px,nan);n.assign(px,0);
                if(src.size()==px)for(size_t i=0;i<px;++i)if(observationAt(&mask,a.W,i)&&core::finiteBits(src[i])){dst[i]=src[i];n[i]=1;}
            };
            copy(b,mb,out.before,out.beforeCount);copy(v,mv,out.after,out.afterCount);
        },progress);
    }
    std::vector<double> sum[2];std::vector<int> n[2];
    for(int k=0;k<2;++k){sum[k].resize(px);n[k].resize(px);}
    if(!visitFrames(a,first,count,cancel,err,[&](int,const auto& b,const auto& v,const auto& mb,const auto& mv){
        if(b.size()==px)addObserved(a.W,a.H,b.data(),mb,sum[0],n[0]);
        if(v.size()==px)addObserved(a.W,a.H,v.data(),mv,sum[1],n[1]);
    },progress))return false;
    out.before=observedMean(sum[0],n[0]);out.after=observedMean(sum[1],n[1]);
    out.beforeCount=std::move(n[0]);out.afterCount=std::move(n[1]);return true;
}
bool previewProjection(const PreviewResult& a,PreviewProjection mode,PreviewSeries& out,const std::atomic<bool>& cancel,std::string& err,std::atomic<int>* progress){
    if(mode==PreviewProjection::Mean)return previewMeans(a,0,a.count(),out,cancel,err,progress);
    const size_t px=size_t(a.W)*a.H;
    const auto nan=std::numeric_limits<float>::quiet_NaN();
    out.before.assign(px,nan);out.after.assign(px,nan);out.beforeCount.assign(px,0);out.afterCount.assign(px,0);
    // Online moments: bounded in time and numerically stable even when the
    // camera's DC level is much larger than the variation.
    std::vector<double> mean[2],m2[2];
    if(mode==PreviewProjection::Std)for(int k=0;k<2;++k){mean[k].resize(px);m2[k].resize(px);}
    if(!visitFrames(a,0,a.count(),cancel,err,[&](int,const auto& b,const auto& v,const auto& mb,const auto& mv){
        auto one=[&](int k,const auto& f,const auto& mask,std::vector<float>& dst,std::vector<int>& n){
            if(f.size()!=px)return;
            for(size_t i=0;i<px;++i)if(observationAt(&mask,a.W,i)&&core::finiteBits(f[i])){
                const int seen=++n[i];
                if(mode==PreviewProjection::Max){if(seen==1||f[i]>dst[i])dst[i]=f[i];}
                else{const double d=double(f[i])-mean[k][i];mean[k][i]+=d/seen;m2[k][i]+=d*(double(f[i])-mean[k][i]);}
            }
        };
        one(0,b,mb,out.before,out.beforeCount);one(1,v,mv,out.after,out.afterCount);
    },progress))return false;
    if(mode==PreviewProjection::Std)for(size_t i=0;i<px;++i){
        if(out.beforeCount[i])out.before[i]=float(std::sqrt(std::max(0.,m2[0][i]/out.beforeCount[i])));
        if(out.afterCount[i])out.after[i]=float(std::sqrt(std::max(0.,m2[1][i]/out.afterCount[i])));
    }
    return true;
}
bool previewTraces(const PreviewResult& a,int x,int y,int radius,PreviewSeries& out,const std::atomic<bool>& cancel,std::string& err,std::atomic<int>* progress,bool circular){
    const auto nan=std::numeric_limits<float>::quiet_NaN();const size_t px=size_t(a.W)*a.H;
    out.before.assign(a.count(),nan);out.after.assign(a.count(),nan);out.beforeCount.assign(a.count(),0);out.afterCount.assign(a.count(),0);
    return visitFrames(a,0,a.count(),cancel,err,[&](int t,const auto& b,const auto& v,const auto& mb,const auto& mv){
        auto one=[&](const auto& frames,const auto& mask,float& dst,int& n){
            if(frames.size()!=px)return;double sum=0;
            for(int yy=std::max(0,y-radius);yy<=std::min(a.H-1,y+radius);++yy)
                for(int xx=std::max(0,x-radius);xx<=std::min(a.W-1,x+radius);++xx){
                    if(circular&&int64_t(xx-x)*(xx-x)+int64_t(yy-y)*(yy-y)>int64_t(radius)*radius)continue;
                    const size_t k=size_t(yy)*a.W+xx;
                    if(observationAt(&mask,a.W,k)&&core::finiteBits(frames[k])){sum+=frames[k];++n;}
                }
            if(n)dst=float(sum/n);
        };
        one(b,mb,out.before[t],out.beforeCount[t]);one(v,mv,out.after[t],out.afterCount[t]);
    },progress);
}
std::vector<float> previewMean(const PreviewResult& a,bool after,int first,int count,std::vector<int>* counts){
    PreviewSeries v;const std::atomic<bool> cancel{false};std::string err;
    if(!previewMeans(a,first,count,v,cancel,err))return {};
    if(counts)*counts=std::move(after?v.afterCount:v.beforeCount);
    return std::move(after?v.after:v.before);
}
std::vector<float> previewTrace(const PreviewResult& a,bool after,int x,int y,int radius,std::vector<int>* counts){
    PreviewSeries v;const std::atomic<bool> cancel{false};std::string err;
    if(!previewTraces(a,x,y,radius,v,cancel,err))return {};
    if(counts)*counts=std::move(after?v.afterCount:v.beforeCount);
    return std::move(after?v.after:v.before);
}
bool exportDeepCadPreview(const PreviewRequest& q,const PreviewResult& a,const fs::path& input,const fs::path& mask,
    std::string& fp,const std::atomic<bool>& cancel,std::string& err,json* guards){
    try{
        ExternalMovie reference;const auto* r=q.recording.get();
        if(!r&&!reference.open(q.reference,err))return false;
        if(!r){
            const auto ops=q.reference.parent_path()/"ops.json";
            if(neo2p::runPathExists(ops)){
                std::ifstream f(ioPath(ops));json j;f>>j;
                if(j.contains("members")||j.contains("member_boundaries")||
                    (j.contains("frames_per_file")&&j.at("frames_per_file").is_array()&&j.at("frames_per_file").size()>1)||
                    j.value("frames_read",reference.T)!=reference.T)
                    return err="External reference has joined members or missing frames; use a selected original recording/lane",false;
            }
        }
        if(r&&r->filledBlocks>r->filledFound)return err="DeepCAD cannot locate all reported filled blocks; repair frame metadata",false;
        if(r&&(a.sourceIdentity!=recordingIdentity(*r)||(q.scan!=ScanMode::None&&!a.scan)||(q.motion&&!a.motionApplied)))
            return err="Preview scan or motion calibration is not ready or recording changed",false;
        const int W=r?r->W:reference.W,H=r?r->H:reference.H,T=r?r->T:reference.T;
        MotionTable motion;
        if(a.motionApplied&&(!motion.load(q.motionFile,err)||a.motionIdentity!=motionIdentity(q.motionFile)))
            return err="Motion table changed since preview",false;
        PlaneReader rd;core::motion::ThreadPool one(1);core::Frame legacy,moved;std::vector<float> v;
        std::vector<uint64_t> lastInvalid;
        auto read=[&](int t,float* dst){
            lastInvalid.clear();
            if(cancel)return false;
            if(!r)return reference.read(t,dst);
            if(!r->laneAcquired(t,q.z,q.path,q.lane))return false;
            if(a.scan){
                if(!a.scan->read(*r,t,q.z,q.path,q.lane,v,a.motionApplied?&motion:nullptr,nullptr,nullptr,&lastInvalid))return false;
                std::copy_n(v.data(),size_t(W)*H,dst);return true;
            }
            if(!previewRawFrame(*r,t,q.z,q.path,q.lane,legacy,rd))return false;
            const auto& frame=a.motionApplied&&motion.apply(q.path,t,q.z,legacy,moved,one)?moved:legacy;
            const auto* p=frame.channel(q.lane);
            if(frame.hasInvalid())lastInvalid.assign(frame.invalidPlane(q.lane),frame.invalidPlane(q.lane)+size_t(H)*frame.invalidRowWords());
            for(size_t i=0;i<size_t(W)*H;++i)dst[i]=float(p[i])-float(r->cfg.adZero);
            return true;
        };
        std::vector<uint8_t> valid;
        DeepCadSupport support;
        if(a.motionApplied)support=[&](int t,int32_t* rows){return deepCadMotionSupport(&motion,nullptr,q.path,q.lane,t,q.z,W,H,1,rows);};
        return deepCadExport(W,H,T,read,input,mask,valid,fp,cancel,err,support,guards,nullptr,
            r?DeepCadInvalid{[&](int,std::vector<uint64_t>& bits){bits=lastInvalid;return true;}}:DeepCadInvalid{});
    }catch(const std::exception& e){return err=e.what(),false;}
}
json recordingIdentity(const Recording& r){
    json files=json::array();for(const auto& p:r.dataFiles())files.push_back(fileIdentity(p));
    json configs=json::array();for(const auto& p:r.parts)if(!p.config.empty())configs.push_back(fileIdentity(p.config));
    json id={{"files",files},{"configs",configs},{"width",r.W},{"height",r.H},{"frames",r.T},{"z",r.Z},{"channels",r.C},{"paths",r.planes},{"lanes",r.adCh},
        {"ad_zero",r.cfg.adZero},{"value_shift",r.valueShift},{"frames_per_cycle",r.framesPerCycle},{"metadata_fingerprint",fingerprint({{"session",r.session},{"gaps",r.gapMask},{"channels",r.chNo},{"steps",r.cfg.step}})}};
    if(!r.pageOrder.empty())id["page_order"]=r.pageOrder;  // (only then: the identities kept before stay the same)
    return id;
}
json previewPresetIdentity(const std::vector<neo2p::Member>& members){
    if(members.size()==1)return recordingIdentity(*members.front().r);
    json result=json::array();
    for(const auto& m:members)result.push_back(recordingIdentity(*m.r));
    return result;
}
bool saveSessionPreviewPreset(const std::vector<neo2p::Member>& members,const Options& requested,fs::path& file,std::string& err){
    try{
        if(members.size()<2||requested.memberScan.size()!=members.size()||requested.memberScanEnabled.size()!=members.size()||
           requested.scanChoiceSource.size()!=members.size())return err="Session settings require every ordered member's scan choice",false;
        Options o=requested;
        if(!o.filters.valid(err))return false;
        if(o.filters.deepcad.enabled&&!o.filters.deepcad.model.empty())o.filters.deepcad.model=normalizedLogicalPath(o.filters.deepcad.model);
        o.scan=std::any_of(o.memberScanEnabled.begin(),o.memberScanEnabled.end(),[](bool x){return x;})?ScanMode::Auto:ScanMode::None;
        o.scanFile.clear();o.motionFile.clear();
        json choices=json::array();
        for(size_t i=0;i<members.size();++i){
            const auto& g=o.memberScan[i];if(!g.valid(err))return false;
            choices.push_back({{"enabled",o.memberScanEnabled[i]},{"source",o.scanChoiceSource[i]},
                {"bidirectional",g.bidirectional},{"forward_parity",g.forwardParity},{"fill_time",g.fillTime},
                {"detect_bidirectional",g.detectBidirectional},{"estimate_fill",g.estimateFill},{"explicit_unidirectional",g.explicitUnidirectional}});
        }
        json j={{"format","neo2p advanced preprocess session 1"},{"recording",previewPresetIdentity(members)},
            {"settings",settings(o,"")},{"member_scan",choices},{"session_motion",o.sessionMotionMeasure?"measure":"none"},
            {"motion",nullptr},{"scan_calibration",nullptr}};
        j["fingerprint"]=fingerprint(j);
        const auto dir=cacheDir(*members.front().r);if(!ensureCacheDirectory(dir,err))return false;
        file=dir/fs::u8path(boundedName(sessionStem(members),48)+"_advanced_session_"+j.at("fingerprint").get<std::string>()+".json");
        if(!checkRunFile(file,err))return false;
        if(!neo2p::runPathExists(file)){
            ExportFile tmp;if(!tmp.create(file,err))return false;
            std::ofstream f(tmp.path);f<<j.dump(2)<<'\n';f.close();
            if(!f)return err="Cannot write session settings",false;
            if(!tmp.publish(file,err))return false;
        }else{
            std::ifstream f(ioPath(file));json old;
            if(!f||!(f>>old)||old!=j)return err="Existing session settings file differs",false;
        }
        return true;
    }catch(const std::exception& e){return err=e.what(),false;}
}
bool savePreviewPreset(const PreviewRequest& q,const PreviewResult& a,const std::string& name,fs::path& file,std::string& err){
    try{
        if(!q.recording||q.recording->Z!=1||!q.external.empty()||(q.motion&&!a.motionApplied))return err="Only executable time-series settings can be saved (correct incompatible motion or remove external comparison)",false;
        if(a.sourceIdentity!=recordingIdentity(*q.recording))return err="Recording changed since preview",false;
        if(a.motionApplied&&a.motionIdentity!=motionIdentity(q.motionFile))return err="Motion table changed since preview",false;
        const auto dir=cacheDir(*q.recording);if(!ensureCacheDirectory(dir,err))return false;
        Options o;o.filters=q.filters;o.scanKernel=q.kernel;
        if(q.scan==ScanMode::None)o.manualScan.explicitUnidirectional=q.geometry.explicitUnidirectional;
        if(o.filters.deepcad.enabled&&!o.filters.deepcad.model.empty())o.filters.deepcad.model=normalizedLogicalPath(o.filters.deepcad.model);
        if(q.scan!=ScanMode::None){
            if(!a.scan)return err="Scan preview is not ready",false;
            o.scan=ScanMode::File;o.scanKernel=a.scan->kernel();o.manualScan=a.scan->manual();
            o.scanFile=absolutePath(dir/fs::u8path(boundedName(name,48)+"_scan_"+a.scan->id()+".json"));
            if(!checkRunFile(o.scanFile,err))return false;
            if(!neo2p::runPathExists(ioPath(o.scanFile))){if(!a.scan->save(o.scanFile,err))return false;}
            else {auto s=ViewScan::load(*q.recording,o.scanFile,err);if(!s||s->id()!=a.scan->id())return err="Existing calibration file differs",false;}
        }
        if(a.motionApplied)o.motionFile=absolutePath(q.motionFile);
        json j={{"format","neo2p advanced preprocess 1"},{"recording",recordingIdentity(*q.recording)},
                {"settings",settings(o,a.scan?a.scan->id():std::string())},
                {"motion",o.motionFile.empty()?json(nullptr):a.motionIdentity},
                {"scan_calibration",o.scanFile.empty()?json(nullptr):fileIdentity(o.scanFile)},
                {"preview",{{"begin",q.begin},{"count",q.count},{"path",q.path},{"lane",q.lane}}}};
        if(a.scan){const auto& meta=a.scan->manifest().at("members").at(0).at("metadata");j["first_scan_ordinal"]=meta.value("first_scan_ordinal",json(nullptr));}
        j["fingerprint"]=fingerprint(j);
        file=dir/fs::u8path(boundedName(name,48)+"_advanced_preprocess_"+j.at("fingerprint").get<std::string>()+".json");
        if(!checkRunFile(file,err))return false;
        if(!neo2p::runPathExists(file)){ExportFile tmp;if(!tmp.create(file,err))return false;std::ofstream f(tmp.path);f<<j.dump(2)<<'\n';f.close();if(!f)return err="Cannot write settings",false;if(!tmp.publish(file,err))return false;}
        else {std::ifstream f(ioPath(file));json old;if(!f||!(f>>old)||old!=j)return err="Existing settings file differs; remove or rename it before saving",false;}
        return true;
    }catch(const std::exception& e){return err=e.what(),false;}
}
bool readPreviewPreset(const fs::path& file,Options& o,json& identity,std::string& err){
    try{
        std::ifstream f(ioPath(file));if(!f)return err="Cannot open preprocessing settings",false;
        json j;f>>j;const bool joined=j.at("format")=="neo2p advanced preprocess session 1";
        if(!joined&&(j.at("format")!="neo2p advanced preprocess 1"||!j.at("recording").is_object()))return err="Unknown preprocessing settings format",false;
        const auto id=j.at("fingerprint").get<std::string>();j.erase("fingerprint");
        if(id!=fingerprint(j))return err="Preprocessing settings fingerprint differs",false;
        Options p;const auto& s=j.at("settings");const auto& filters=s.at("filters");
        const auto mode=s.at("scan").get<std::string>();
        if(joined){
            p.sessionPreset=true;
            if(mode!="auto"&&mode!="none")return err="Joined settings require per-member scan estimation or Off",false;
            p.scan=mode=="auto"?ScanMode::Auto:ScanMode::None;
            const auto kernel=s.value("scan_kernel",std::string("short"));
            if(kernel!="short"&&kernel!="long")return err="Invalid kernel",false;
            p.scanKernel=kernel=="long"?scan::PhaseKernel::Long:scan::PhaseKernel::Short;
            const auto motion=j.at("session_motion").get<std::string>();
            if(motion!="measure"&&motion!="none")return err="Invalid session registration setting",false;
            p.sessionMotionMeasure=motion=="measure";
            const auto& records=j.at("recording");const auto& choices=j.at("member_scan");
            if(!records.is_array()||records.size()<2||!choices.is_array()||choices.size()!=records.size())
                return err="Joined settings member count differs",false;
            for(const auto& c:choices){
                scan::GeometryOverride g;g.bidirectional=c.at("bidirectional").get<bool>();
                g.forwardParity=c.at("forward_parity").get<int>();g.fillTime=c.at("fill_time").get<double>();
                g.detectBidirectional=c.at("detect_bidirectional").get<bool>();g.estimateFill=c.at("estimate_fill").get<bool>();
                g.explicitUnidirectional=c.at("explicit_unidirectional").get<bool>();
                if(!g.valid(err))return false;
                const auto source=c.at("source").get<std::string>();
                if(source!="metadata"&&source!="image"&&source!="user"&&source!="cache"&&source!="off")return err="Invalid session scan choice source",false;
                p.memberScan.push_back(g);p.memberScanEnabled.push_back(c.at("enabled").get<bool>());p.scanChoiceSource.push_back(source);
            }
            if((p.scan==ScanMode::Auto)!=std::any_of(p.memberScanEnabled.begin(),p.memberScanEnabled.end(),[](bool x){return x;}))
                return err="Joined settings scan mode differs from member choices",false;
            if(!j.at("motion").is_null()||!j.at("scan_calibration").is_null())return err="Joined settings must not freeze a single member table",false;
        }else if(mode=="file"){
            p.scan=ScanMode::File;p.scanFile=fs::u8path(s.at("scan_file").get<std::string>());
            if(fileIdentity(p.scanFile)!=j.at("scan_calibration"))return err="Scan calibration changed since settings were saved",false;
            const auto kernel=s.at("scan_kernel").get<std::string>();if(kernel!="short"&&kernel!="long")return err="Invalid kernel",false;
            p.scanKernel=kernel=="long"?scan::PhaseKernel::Long:scan::PhaseKernel::Short;
            if(j.contains("first_scan_ordinal")&&!j.at("first_scan_ordinal").is_null())p.firstOrdinal=j.at("first_scan_ordinal");
            if(s.contains("manual_scan_geometry")){const auto& m=s.at("manual_scan_geometry");p.manualScan={true,m.at("forward_parity").get<int>(),m.at("fill_time").get<double>()};}
        }else if(mode!="none")return err="Invalid saved scan mode",false;
        else if(s.contains("manual_scan_geometry")&&!s.at("manual_scan_geometry").value("bidirectional",true))
            p.manualScan.explicitUnidirectional=true;
        if(!j.at("motion").is_null()){
            p.motionFile=fs::u8path(j.at("motion").at("path").get<std::string>());
            if(motionIdentity(p.motionFile)!=j.at("motion"))return err="Motion table changed since settings were saved",false;
        }
        auto kind=[](const std::string& k){if(k=="none")return FilterKind::None;if(k=="gaussian")return FilterKind::Gaussian;if(k=="median")return FilterKind::Median;if(k=="mean")return FilterKind::Mean;throw std::runtime_error("Unknown filter kind");};
        const auto llr=filters.value("llr",std::string("none"));
        if(!setDenoiseMethod(p.filters,llr,err))return false;
        p.filters.xy=kind(filters.at("xy"));p.filters.time=kind(filters.at("time"));p.filters.x=filters.at("x");p.filters.y=filters.at("y");p.filters.t=filters.at("t");p.filters.gat=filters.value("gat",false);
        p.filters.llrPatch=filters.value("llr_patch",16);
        if(filters.contains("deepcad"))p.filters.deepcad=readDeepCadSettings(filters.at("deepcad"));
        if(!parseFilterScope(filters.at("scope").get<std::string>(),p.filters.scope))return err="Unknown filter scope",false;
        if(!p.filters.valid(err)||!p.manualScan.valid(err))return false;
        identity=j.at("recording");o=std::move(p);return true;
    }catch(const std::exception& e){return err=e.what(),false;}
}
} // namespace neo2p::preprocess
