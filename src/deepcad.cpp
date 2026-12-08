// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only.
// Adapted from Xinyang Li, Yixin Li, Yiliang Zhou et al. (Nature Biotechnology 2023,
// doi:10.1038/s41587-022-01450-8), cabooster/DeepCAD-RT GPL-3.0,
// commit 0f53a5e09b4355d03b5ab2d9923b6caa96ddd643:
// network.py, model_3DUnet.py, buildingblocks.py, data_process.py,
// train_collection.py, test_collection.py. Rewritten using LibTorch C++,
// with evaluation profile, explicit missing-frame handling and validation.
#include "deepcad.h"
#include "npy.h"
#include <torch/torch.h>
#include <torch/version.h>
#include <ATen/autocast_mode.h>
#include <caffe2/serialize/inline_container.h>
#include <torch/csrc/jit/serialization/import_read.h>
#include <torch/csrc/jit/serialization/unpickler.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <tuple>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#undef near
#undef far
#endif

namespace neo2p::deepcad {
namespace {
using torch::Tensor;
using Clock=std::chrono::steady_clock;
using torch::indexing::Slice;
void require(bool b,const char* message) {if(!b) throw std::runtime_error(message);}
double seconds(Clock::time_point t) {return std::chrono::duration<double>(Clock::now()-t).count();}
torch::Device device(bool cpu) {
    torch::set_num_threads(2);
    if(cpu) return torch::Device(torch::kCPU);
    require(torch::cuda::is_available(),"CUDA unavailable; no automatic CPU fallback (explicit CPU requires allow_cpu: true)");
    return torch::Device(torch::kCUDA,0);
}
// Same convolution ordering and channel counts as the Python Network_3D_Unet.
// Parameter names for interchange are kept separate from the C++ registration names.
struct Net : torch::nn::Module {
    std::vector<torch::nn::Conv3d> conv;
    std::vector<std::string> names;
    Net() {
        const auto add=[&](int a,int b,int k,const std::string& name) {
            auto c=torch::nn::Conv3d(torch::nn::Conv3dOptions(a,b,k).padding(k==3?1:0));
            conv.push_back(register_module("conv_"+std::to_string(conv.size()),c));
            names.push_back("Generator."+name);
        };
        for(int i=0;i<4;++i) {
            const int out=16<<i,in=i?out/2:1,mid=std::max(in,out/2);
            const auto p="encoders."+std::to_string(i)+".basic_module.SingleConv";
            add(in,mid,3,p+"1.conv");add(mid,out,3,p+"2.conv");
        }
        for(int i=0;i<3;++i) {
            const int out=64>>i;
            const auto p="decoders."+std::to_string(i)+".basic_module.SingleConv";
            add(out*3,out,3,p+"1.conv");add(out,out,3,p+"2.conv");
        }
        add(16,1,1,"final_conv");
    }
    Tensor forward(Tensor x) {
        std::vector<Tensor> enc;
        for(int i=0;i<4;++i) {
            if(i) x=torch::max_pool3d(x,{2,2,2});
            x=conv[2*i]->forward(x).relu_();
            x=conv[2*i+1]->forward(x).relu_();
            enc.push_back(x);
        }
        for(int i=0;i<3;++i) {
            const auto& skip=enc[2-i];
            x=torch::nn::functional::interpolate(x,torch::nn::functional::InterpolateFuncOptions()
                .size(std::vector<int64_t>{skip.size(2),skip.size(3),skip.size(4)}).mode(torch::kNearest));
            x=torch::cat({skip,x},1);
            x=conv[8+2*i]->forward(x).relu_();
            x=conv[9+2*i]->forward(x).relu_();
        }
        return conv.back()->forward(x); // upstream's final sigmoid is commented out
    }
};
struct Autocast {
    bool on,previous=false;
    explicit Autocast(bool enable):on(enable) {
        if(on){previous=at::autocast::is_autocast_enabled(at::kCUDA);
            at::autocast::set_autocast_enabled(at::kCUDA,true);at::autocast::increment_nesting();}
    }
    ~Autocast(){if(on){if(at::autocast::decrement_nesting()==0)at::autocast::clear_cache();
        at::autocast::set_autocast_enabled(at::kCUDA,previous);}}
};
void save(Net& model,const fs::path& path) {
    torch::serialize::OutputArchive ar;
    for(size_t i=0;i<model.conv.size();++i) {
        ar.write("w"+std::to_string(i),model.conv[i]->weight.detach().cpu());
        ar.write("b"+std::to_string(i),model.conv[i]->bias.detach().cpu());
    }
    std::ofstream f(path,std::ios::binary);require(bool(f),"cannot write weights");
    ar.save_to(f);f.close();require(bool(f),"cannot finish weights");
}
void load(Net& model,const fs::path& path) {
    torch::NoGradGuard ng;
    std::ifstream f(path,std::ios::binary);require(bool(f),"cannot open weights");
    torch::serialize::InputArchive ar;ar.load_from(f,torch::Device(torch::kCPU));
    for(size_t i=0;i<model.conv.size();++i) {
        Tensor w,b;ar.read("w"+std::to_string(i),w);ar.read("b"+std::to_string(i),b);
        require(w.sizes()==model.conv[i]->weight.sizes()&&b.sizes()==model.conv[i]->bias.sizes(),"weight shape mismatch");
        model.conv[i]->weight.copy_(w);model.conv[i]->bias.copy_(b);
    }
}
// Nearest valid frame; ties towards the earlier frame. Restrict to the given
// interval so the training data never draws pixels from the held-out interval.
std::vector<int> nearest(const Movie& m,int lo,int hi) {
    std::vector<int> good;
    for(int i=lo;i<hi;++i)if(m.valid[i])good.push_back(i);
    require(!good.empty(),"interval has no valid frames");
    std::vector<int> result(m.t,-1);
    for(int i=lo;i<hi;++i) {
        auto j=std::lower_bound(good.begin(),good.end(),i);
        result[i]=j==good.begin()?*j:j==good.end()?good.back():i-*(j-1)<=*j-i?*(j-1):*j;
    }
    return result;
}
void patch(const Movie& m,const std::vector<int>& near,int t,int y,int x,int nt,int nh,int nw,int step,
           Stats s,bool official,float* dest) {
    const size_t n=size_t(nh)*nw;
    for(int z=0;z<nt;++z) {
        m.read(near[t+z*step],y,x,nh,nw,dest);
        for(size_t k=0;k<n;++k)dest[k]=official?dest[k]/s.std-s.mean:(dest[k]-s.mean)/s.std;
        if(!m.support.empty())for(int j=0;j<nh;++j){
            const auto [lo,hi]=m.span(near[t+z*step],y+j);
            float* r=dest+size_t(j)*nw;
            std::fill(r,r+std::clamp(lo-x,0,nw),0.f);
            std::fill(r+std::clamp(hi-x,0,nw),r+nw,0.f);
        }
        dest+=n;
    }
}
Tensor loss(Net& net,const Tensor& x,const Tensor& y,bool amp,const Tensor& mask={}) {
    Autocast a(amp);auto p=net.forward(x);
    if(mask.defined()){
        const auto diff=p-y;
        // Only pairs for which BOTH samples are measured are teachers.
        return (.5*(diff.abs()*mask).sum()+.5*(diff.square()*mask).sum())/mask.sum();
    }
    return .5*torch::l1_loss(p,y)+.5*torch::mse_loss(p,y);
}
// The C++ frontend has no Python GradScaler. Use the same initial scale,
// backoff/growth and foreach unscale+finite test; skip Adam on overflow.
struct Scaler {
    float scale=65536.f;int growth=0,skipped=0;
    bool step(Tensor value,Net& net,torch::optim::Adam& opt,bool amp) {
        if(!amp){value.backward();opt.step();return true;}
        (value*scale).backward();
        std::vector<Tensor> grads;
        for(auto& p:net.parameters()) if(p.grad().defined())grads.push_back(p.grad());
        auto found=torch::zeros({},value.options().dtype(torch::kFloat32));
        auto inv=torch::full({},1.f/scale,found.options());
        at::_amp_foreach_non_finite_check_and_unscale_(grads,found,inv);
        if(found.item<float>()!=0){scale*=.5f;growth=0;++skipped;return false;}
        opt.step();if(++growth==2000){scale*=2;growth=0;}return true;
    }
};
struct Coord {int t,y,x;bool swap;};
using Rng=std::mt19937;
int randomInt(Rng& r,int lo,int hi){return std::uniform_int_distribution<int>(lo,hi)(r);}
Coord coordinate(Rng& r,const Movie& m,int lo,int hi,const TrainOptions& o,bool augment) {
    for(int attempt=0;attempt<1000;++attempt){
        Coord c{randomInt(r,lo,hi-2*o.patchT),randomInt(r,0,m.h-o.patchXY),randomInt(r,0,m.w-o.patchXY),
            augment&&randomInt(r,0,1)!=0};
        for(int i=c.t;i<c.t+2*o.patchT;i+=2)if(m.valid[i]&&m.valid[i+1]){
            if(m.support.empty())return c;
            for(int j=c.y;j<c.y+o.patchXY;++j){
                const auto a=m.span(i,j),b=m.span(i+1,j);
                if(std::max({a.first,b.first,c.x})<std::min({a.second,b.second,c.x+o.patchXY}))return c;
            }
        }
    }
    throw std::runtime_error("no measured odd/even pair in sampled patches; revise patch/validation split or motion correction");
}
struct Batches {
    std::vector<float> x,y;
    std::vector<uint8_t> mask;
    size_t n;
    Batches(const TrainOptions& o,bool guarded):n(size_t(o.patchT)*o.patchXY*o.patchXY) {x.resize(n*o.batch);y.resize(n*o.batch);if(guarded)mask.resize(n*o.batch);}
    std::tuple<Tensor,Tensor,Tensor> get(const Movie& m,const std::vector<int>& near,Stats s,const TrainOptions& o,
                                const std::vector<Coord>& coords,torch::Device d,Rng* aug) {
        size_t measured=0;
        for(int b=0;b<o.batch;++b) {
            auto c=coords[b];
            patch(m,near,c.t+c.swap,c.y,c.x,o.patchT,o.patchXY,o.patchXY,2,s,false,x.data()+n*b);
            patch(m,near,c.t+!c.swap,c.y,c.x,o.patchT,o.patchXY,o.patchXY,2,s,false,y.data()+n*b);
            if(!mask.empty())for(int i=0;i<o.patchT;++i)for(int j=0;j<o.patchXY;++j){
                const int t=c.t+2*i;
                const auto a=m.span(t,c.y+j),v=m.span(t+1,c.y+j);
                const int lo=std::clamp(std::max(a.first,v.first)-c.x,0,o.patchXY);
                const int hi=std::max(lo,std::clamp(std::min(a.second,v.second)-c.x,0,o.patchXY));
                auto* row=mask.data()+n*b+(size_t(i)*o.patchXY+j)*o.patchXY;
                std::fill_n(row,o.patchXY,uint8_t(0));
                if(m.valid[t]&&m.valid[t+1]){std::fill(row+lo,row+hi,uint8_t(1));measured+=hi-lo;}
            }
        }
        const std::vector<int64_t> shape{o.batch,1,o.patchT,o.patchXY,o.patchXY};
        auto a=torch::from_blob(x.data(),shape,torch::kFloat32).to(d);
        auto b=torch::from_blob(y.data(),shape,torch::kFloat32).to(d);
        Tensor w;
        if(!mask.empty()&&measured<mask.size()){
            require(measured!=0,"no measured teacher pixels in batch");
            w=torch::from_blob(mask.data(),shape,torch::kUInt8).to(d,torch::kFloat32);
        }
        if(aug) {
            // Uniform eight rotations/reflections (D4); apply the same spatial
            // transform to both halves. The evaluated Python uses the whole batch.
            const int k=randomInt(*aug,0,3);
            if(randomInt(*aug,0,1)){a=a.flip({4});b=b.flip({4});if(w.defined())w=w.flip({4});}
            if(k){a=a.rot90(k,{3,4});b=b.rot90(k,{3,4});if(w.defined())w=w.rot90(k,{3,4});}
        }
        return {a,b,w};
    }
};
void jsonWrite(const fs::path& path,const Json& j) {
    std::ofstream f(path);f<<j.dump(2)<<'\n';f.close();require(bool(f),"cannot write metadata");
}
// Python's default torch.save(state_dict()) starts with a protocol-2
// collections.OrderedDict, which LibTorch's unpickler deliberately treats as
// None (it normally appears only as an empty backward-hooks dictionary).
// Adapt ONLY that pinned tensor-only checkpoint layout to a plain dictionary,
// removing the trailing module-version metadata and empty hooks. Walk pickle
// opcodes to avoid changing bytes inside names, shapes or memo IDs; reject
// other layouts rather than guessing. Tensor storage still comes from Torch.
std::optional<torch::IValue> orderedState(caffe2::serialize::PyTorchStreamReader& archive) {
    auto [ptr,len]=archive.getRecord("data.pkl");
    std::string_view b(static_cast<const char*>(ptr.get()),len);
    constexpr char prefix[]="\x80\x02" "ccollections\nOrderedDict\nq\0)Rq\1(";
    if(!b.starts_with(std::string_view(prefix,sizeof(prefix)-1)))return std::nullopt;
    std::string plain("\x80\x02}q\1(",6);
    size_t i=sizeof(prefix)-1;
    bool end=false;
    while(i<b.size()) {
        size_t start=i;const char op=b[i++];
        if(op=='u'){plain+="u.";end=true;break;} // top-level SETITEMS
        if(op=='h'&&i+2<b.size()&&b[i]==0&&b[i+1]==')'&&b[i+2]=='R') {
            plain+='N';i+=3;continue;
        }
        switch(static_cast<unsigned char>(op)) {
        case 'X': { // BINUNICODE
            require(b.size()-i>=4,"truncated checkpoint pickle");
            uint32_t n;std::memcpy(&n,b.data()+i,4);i+=4;
            require(n<=b.size()-i,"truncated checkpoint string");i+=n;break;
        }
        case 'c': // GLOBAL: two newline-delimited names
            for(int n=0;n<2;++n){auto e=b.find('\n',i);require(e!=b.npos,"truncated checkpoint global");i=e+1;}
            break;
        case 'q':case 'h':case 'K':i+=1;break;
        case 'M':i+=2;break;
        case 'J':case 'r':case 'j':i+=4;break;
        case '(':case ')':case 'Q':case 'R':case 't':case 0x85:case 0x86:case 0x87:case 0x88:case 0x89:break;
        default:throw std::runtime_error("unsupported OrderedDict checkpoint layout; export torch.save(dict(state_dict))");
        }
        require(i<=b.size(),"truncated checkpoint pickle");
        plain.append(b.substr(start,i-start));
    }
    require(end,"incomplete OrderedDict checkpoint");
    size_t pos=0;
    torch::jit::Unpickler unpickler(
        [&](char* dest,size_t n){n=std::min(n,plain.size()-pos);std::memcpy(dest,plain.data()+pos,n);pos+=n;return n;},
        nullptr,nullptr,
        [&](const std::string& name){auto [data,size]=archive.getRecord("data/"+name);return std::move(data);},
        torch::Device(torch::kCPU));
    unpickler.set_version(archive.version());
    return unpickler.parse_ivalue();
}
}

void Movie::check(bool requireValid) const {
    require(t>0&&h>0&&w>0&&size_t(t)<=SIZE_MAX/frameSize()&&(reader||data.size()==size_t(t)*frameSize())&&
        valid.size()==size_t(t),"invalid movie shape/mask");
    if(requireValid)require(std::any_of(valid.begin(),valid.end(),[](int i){return i!=0;}),"no valid frames");
    require(support.empty()||support.size()==size_t(t)*h*2,"invalid measured-pixel support shape");
    for(size_t i=0;i<support.size();i+=2)require(support[i]>=0&&support[i]<=support[i+1]&&support[i+1]<=w,"invalid measured-pixel interval");
    if(!support.empty())for(int i=0;i<t;++i)if(valid[i]){
        bool any=false;for(int y=0;y<h&&!any;++y){const auto [lo,hi]=span(i,y);any=hi>lo;}
        require(any,"frame marked valid but no measured pixel; set its valid mask to zero");
    }
}
void Movie::read(int z,int y,int x,int nh,int nw,float* dest) const {
    if(reader){reader(z,y,x,nh,nw,dest);return;}
    for(int j=0;j<nh;++j)std::copy_n(data.data()+offset(z,y+j,x),nw,dest+size_t(j)*nw);
}
uint64_t ramBudget(double gb) {
    require(std::isfinite(gb)&&gb>0&&gb<=1024,"--ram-gb must be positive and <=1024 GiB");
    return uint64_t(gb*(uint64_t(1)<<30));
}
void recordPeakRam(Json& j) {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX m{};
    m.cb=sizeof(m);
    if(K32GetProcessMemoryInfo(GetCurrentProcess(),reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&m),sizeof(m))) {
        j["peak_working_set_bytes"]=uint64_t(m.PeakWorkingSetSize);
        j["peak_commit_bytes"]=uint64_t(m.PeakPagefileUsage);
    }
#endif
}
namespace {
struct Scan {
    uint64_t hash=14695981039346656037ull;
    double sum=0,sq=0,officialSum=0;
    uint64_t n=0,held=0,officialN=0;
    void bytes(const void* ptr,size_t n){auto p=static_cast<const uint8_t*>(ptr);while(n--){hash^=*p++;hash*=1099511628211ull;}}
    std::string fingerprint() const {std::ostringstream s;s<<std::hex<<std::setfill('0')<<std::setw(16)<<hash;return s.str();}
    Stats trainingStats() const {
        require(n!=0,"no valid training samples");
        const double mean=sum/n,sd=std::sqrt(std::max(0.,sq/n-mean*mean));
        return {float(mean),sd<1e-6?1.f:float(sd)};
    }
};
// Maintain the historical byte hash and accumulation order; one sequential
// read checks valid samples, measures the training split and hashes ALL pixels.
Scan scan(const Movie& m,int trainEnd,bool official=false,float scale=1.f) {
    Scan r;
    r.bytes(&m.t,sizeof(m.t));r.bytes(&m.h,sizeof(m.h));r.bytes(&m.w,sizeof(m.w));
    r.bytes(m.valid.data(),m.valid.size());
    std::vector<float> frame(m.frameSize());
    for(int t=0;t<m.t;++t) {
        m.read(t,0,0,m.h,m.w,frame.data());
        r.bytes(frame.data(),frame.size()*sizeof(float));
        if(!m.valid[t])continue;
        uint64_t n=0;for(int y=0;y<m.h;++y){const auto [lo,hi]=m.span(t,y);n+=hi-lo;
            for(int x=lo;x<hi;++x){const float f=frame[size_t(y)*m.w+x];
                const double v=f;require(std::isfinite(v),"nonfinite valid input");
                if(t<trainEnd){r.sum+=v;r.sq+=v*v;}
                if(official)r.officialSum+=f/scale;
            }
        }
        if(t<trainEnd)r.n+=n;else r.held+=n;
        if(official)r.officialN+=n;
    }
    if(!m.support.empty())r.bytes(m.support.data(),m.support.size()*sizeof(int32_t));
    return r;
}
}
Stats stats(const Movie& m,int lo,int hi) {
    require(0<=lo&&lo<hi&&hi<=m.t,"invalid statistics interval");
    double sum=0,sq=0;uint64_t n=0;
    std::vector<float> frame(m.frameSize());
    for(int t=lo;t<hi;++t)if(m.valid[t]) {
        m.read(t,0,0,m.h,m.w,frame.data());
        for(int y=0;y<m.h;++y){const auto [lo,hi]=m.span(t,y);n+=hi-lo;for(int x=lo;x<hi;++x){const double v=frame[size_t(y)*m.w+x];require(std::isfinite(v),"nonfinite valid input");sum+=v;sq+=v*v;}}
    }
    require(n!=0,"no valid training samples");
    const double mean=sum/n,sd=std::sqrt(std::max(0.,sq/n-mean*mean));
    return {float(mean),sd<1e-6?1.f:float(sd)};
}
std::string fingerprint(const Movie& m) {
    return scan(m,0).fingerprint();
}
Json noiseLag1(const Movie& m){
    m.check(false);const auto start=Clock::now();
    constexpr double threshold=.12;
    Json r={{"method","dark stable 18x18 tiles, vertical second difference, linear detrend per contiguous block, white-noise bias correction"},
        {"threshold_abs",threshold},{"lag1",nullptr},{"warning",false}};
    auto finish=[&]{r["elapsed_s"]=seconds(start);return r;};
    std::vector<int> good;int run=0,maxRun=0;
    for(int t=0;t<m.t;++t){if(m.valid[t]){good.push_back(t);maxRun=std::max(maxRun,++run);}else run=0;}
    const int n=std::min(64,maxRun),side=std::min({18,m.h,m.w});
    if(n<8||side<4){r["reason"]="not enough consecutive measured frames or spatial samples";return finish();}
    struct TileSample{int y,x,count=0;double sum=0,sq=0;};
    std::vector<TileSample> tiles;
    for(int y=0;y+side<=m.h;y+=side)for(int x=0;x+side<=m.w;x+=side)tiles.push_back({y,x});
    auto supported=[&](int t,int y,int x){for(int j=y;j<y+side;++j){auto [lo,hi]=m.span(t,j);if(lo>x||hi<x+side)return false;}return true;};
    std::vector<float> frame(m.frameSize());
    const int samples=std::min(16,int(good.size()));
    for(int j=0;j<samples;++j){
        const int t=good[size_t(j)*(good.size()-1)/std::max(1,samples-1)];m.read(t,0,0,m.h,m.w,frame.data());
        for(auto& a:tiles)if(supported(t,a.y,a.x)){
            double s=0;for(int y=a.y;y<a.y+side;++y)for(int x=a.x;x<a.x+side;++x)s+=frame[size_t(y)*m.w+x];
            s/=side*side;++a.count;a.sum+=s;a.sq+=s*s;
        }
    }
    tiles.erase(std::remove_if(tiles.begin(),tiles.end(),[&](const auto& a){return a.count!=samples;}),tiles.end());
    if(tiles.empty()){r["reason"]="no stable fully measured spatial tile";return finish();}
    std::sort(tiles.begin(),tiles.end(),[](const auto& a,const auto& b){return a.sum<b.sum;});
    tiles.resize(std::min(tiles.size(),std::max<size_t>(24,(tiles.size()+3)/4)));
    auto variance=[](const TileSample& a){return std::max(0.,a.sq/a.count-(a.sum/a.count)*(a.sum/a.count));};
    std::stable_sort(tiles.begin(),tiles.end(),[&](const auto& a,const auto& b){return variance(a)<variance(b);});
    tiles.resize(std::min<size_t>(24,tiles.size()));
    std::vector<int> candidates;run=0;
    for(int t=0;t<m.t;++t){run=m.valid[t]?run+1:0;if(run>=n)candidates.push_back(t-n+1);}
    std::vector<int> starts;
    for(int i=0;i<4;++i){const int t=candidates[size_t(i)*(candidates.size()-1)/3];if(starts.empty()||t>=starts.back()+n)starts.push_back(t);}
    const int fields=(side-2)*side;
    double xy=0,xx=0,yy=0;uint64_t series=0;int used=0;
    const double center=(n-1)*.5,ss=n*(double(n)*n-1)/12.;
    double biasXY=0,biasX=0,biasY=0;
    for(int t=0;t<n-1;++t){const double a=t-center,b=t+1-center;
        biasXY-=1./n+a*b/ss;biasX+=1-1./n-a*a/ss;biasY+=1-1./n-b*b/ss;}
    const double bias=biasXY/std::sqrt(biasX*biasY);
    // For modest frames a single sequential read per sample is faster;
    // for large fields read only 18-row stripes around selected tiles.
    const bool full=m.frameSize()<=size_t(512)*512;
    std::vector<float> patch(size_t(side)*side),values(size_t(n)*fields*tiles.size());
    for(int begin:starts){
        std::vector<uint8_t> usable(tiles.size(),1);
        for(size_t k=0;k<tiles.size();++k)for(int i=0;i<n&&usable[k];++i)usable[k]=supported(begin+i,tiles[k].y,tiles[k].x);
        for(int i=0;i<n;++i){
            const int t=begin+i;if(full)m.read(t,0,0,m.h,m.w,frame.data());
            for(size_t k=0;k<tiles.size();++k)if(usable[k]){
                auto a=tiles[k];const float* p;
                if(full)p=frame.data()+size_t(a.y)*m.w+a.x;
                else {m.read(t,a.y,a.x,side,side,patch.data());p=patch.data();}
                const int stride=full?m.w:side;auto* dst=values.data()+(k*n+i)*fields;
                for(int y=1;y<side-1;++y)for(int x=0;x<side;++x)*dst++=p[y*stride+x]-.5f*(p[(y-1)*stride+x]+p[(y+1)*stride+x]);
            }
        }
        for(size_t k=0;k<tiles.size();++k)if(usable[k]){
            ++used;
            for(int f=0;f<fields;++f){
                const float* p=values.data()+k*n*fields+f;double mean=0,slope=0;
                for(int i=0;i<n;++i){mean+=p[i*fields];slope+=(i-center)*p[i*fields];}
                mean/=n;slope/=ss;double prev=p[0]-mean+center*slope;
                for(int i=1;i<n;++i){const double next=p[i*fields]-mean-(i-center)*slope;
                    xy+=prev*next;xx+=prev*prev;yy+=next*next;prev=next;}
                ++series;
            }
        }
    }
    r["tile_side"]=side;r["tiles_selected"]=tiles.size();r["tile_blocks_used"]=used;r["block_length"]=n;r["block_starts"]=starts;
    r["pixel_series"]=series;r["white_noise_lag1_bias"]=bias;
    if(xx>0&&yy>0&&series){const double raw=xy/std::sqrt(xx*yy),lag=std::clamp(raw-bias,-1.,1.);
        r["raw_lag1"]=raw;r["lag1"]=lag;r["warning"]=std::abs(lag)>=threshold;
        if(r["warning"]==true)r["message"]="WARNING: temporal noise correlation violates the Noise2Noise premise; DeepCAD may be ineffective";
    }else r["reason"]="no nonzero measured high-pass residuals";
    return finish();
}
std::vector<Tile> tiles(int n,int p,Profile profile) {
    require(n>=8&&p>=8,"inference dimensions must be at least 8 for three pools");
    if(n<=p) {
        require(profile==Profile::Eval||n==p,"official profile requires axes >= patch (choose smaller --patch explicitly)");
        return {{0,n,0,n}};
    }
    const int stride=profile==Profile::Eval?p*3/4:int(p*.4);
    std::vector<int> starts;
    for(int64_t i=0;i<=n-p;i+=stride)starts.push_back(int(i));
    if(starts.back()!=n-p)starts.push_back(n-p);
    std::vector<Tile> out;
    for(size_t i=0;i<starts.size();++i) {
        int s=starts[i],e=s+p;
        int a,b;
        if(profile==Profile::Eval) {
            a=i?(s+(starts[i-1]+p))/2:0;
            b=i+1<starts.size()?(e+starts[i+1])/2:n;
        } else {
            // Official uses *nominal* overlap even when the last tile is
            // shifted back; last write wins in the overlapped tail.
            a=i?s+(p-stride)/2:0;
            b=i+1<starts.size()?s+(p+stride)/2:n;
        }
        out.push_back({s,e,a,b});
    }
    return out;
}

void importWeights(const fs::path& input,const fs::path& output) {
    // CPU remapping: read the original pinned Python state_dict or a
    // tensor-only torch.save(dict(state_dict)) archive.
    Net net;torch::NoGradGuard ng;
    std::ifstream f(input,std::ios::binary);require(bool(f),"cannot read checkpoint");
    caffe2::serialize::PyTorchStreamReader reader(&f);
    auto ordered=orderedState(reader);
    auto state=(ordered?*ordered:torch::jit::readArchiveAndTensors("data","","",std::nullopt,std::nullopt,torch::Device(torch::kCPU),reader)).toGenericDict();
    require(state.size()==net.conv.size()*2,"unexpected number of Python parameters");
    for(size_t i=0;i<net.conv.size();++i) {
        const auto w=state.at(net.names[i]+".weight").toTensor(),b=state.at(net.names[i]+".bias").toTensor();
        require(w.sizes()==net.conv[i]->weight.sizes()&&b.sizes()==net.conv[i]->bias.sizes(),"Python parameter shape mismatch");
        net.conv[i]->weight.copy_(w);net.conv[i]->bias.copy_(b);
    }
    save(net,output);
}
Json train(const Movie& m,const fs::path& dir,const TrainOptions& o) {
    m.check();
    require(o.patchT>=8&&o.patchXY>=8&&o.patchXY<=m.h&&o.patchXY<=m.w&&o.batch>0&&o.epochs>0&&o.steps>0&&
        o.valBatches>0&&o.lr>0&&o.valFraction>0&&o.valFraction<1,"invalid training settings or movie too small");
    const int trainEnd=int(m.t*(1-o.valFraction));
    require(trainEnd>=2*o.patchT&&m.t-trainEnd>=2*o.patchT,
        "train and held-out intervals must each contain 2*patch-t frames; set smaller --patch-t and adjust --val-frac explicitly");
    const uint64_t budget=ramBudget(o.ramGb);
    const bool guarded=!m.support.empty()||std::any_of(m.valid.begin(),m.valid.end(),[](int v){return !v;});
    const uint64_t hostBuffers=uint64_t(2*sizeof(float)+(guarded?1:0))*o.patchT*o.patchXY*o.patchXY*o.batch+
        uint64_t(3)*m.frameSize()*sizeof(float)+uint64_t(m.support.size())*sizeof(int32_t);
    require(hostBuffers<=budget,"DeepCAD training movie/batch buffers exceed --ram-gb; increase budget or reduce patch/batch size");
    const auto trainNear=nearest(m,0,trainEnd),valNear=nearest(m,trainEnd,m.t);
    const auto noise=noiseLag1(m);
    std::cout<<"[DeepCAD-RT] temporal noise lag1: "<<noise.dump()<<std::endl;
    if(noise.value("warning",false))std::cerr<<noise.at("message").get<std::string>()<<" (lag1="<<noise.at("lag1").dump()<<")"<<std::endl;
    const auto scanStart=Clock::now();
    const auto scanned=scan(m,trainEnd);
    const double scanSeconds=seconds(scanStart);
    const Stats s=scanned.trainingStats();
    require(scanned.held!=0,"no valid held-out samples");
    const auto fp=scanned.fingerprint();
    const auto d=device(o.cpu);const bool amp=o.amp&&!o.cpu;
    torch::manual_seed(o.seed);
    Net net;net.to(d);
    torch::optim::Adam opt(net.parameters(),torch::optim::AdamOptions(o.lr).betas({.5,.999}));
    Scaler scaler;Rng rng(o.seed),valRng(o.seed+999);
    Batches buffers(o,guarded);
    std::vector<std::vector<Coord>> validation(o.valBatches,std::vector<Coord>(o.batch));
    for(auto& batch:validation)for(auto& c:batch)c=coordinate(valRng,m,trainEnd,m.t,o,false);
    Json report={{"upstream",upstream},{"libtorch_version",TORCH_VERSION},{"params",1020337},{"fingerprint_fnv1a64",fp},{"shape",{m.t,m.h,m.w}},
        {"input_mean",s.mean},{"input_std",s.std},{"train_frames",{0,trainEnd}},{"val_frames",{trainEnd,m.t}},
        {"valid_frames",std::count_if(m.valid.begin(),m.valid.end(),[](int i){return i!=0;})},
        {"patch_size",{o.patchT,o.patchXY,o.patchXY}},{"batch_size",o.batch},{"epochs",o.epochs},
        {"steps_per_epoch",o.steps},{"total_patches",int64_t(o.batch)*o.epochs*o.steps},{"lr",o.lr},
        {"seed",o.seed},{"val_batches",o.valBatches},{"val_fraction",o.valFraction},{"adam_betas",{.5,.999}},
        {"loss","0.5*L1+0.5*MSE"},{"augmentation","uniform D4 and random input/target swap"},
        {"missing_policy","nearest valid input context, same split, earlier on ties; exclude both halves if either frame missing"},
        {"pixel_policy","exclude unsupported pixels from normalization and both halves of loss; neutral normalized input outside support"},
        {"guard_version",1}, {"pixel_support",!m.support.empty()}, {"train_measured_pixels",scanned.n},{"val_measured_pixels",scanned.held},{"temporal_noise",noise},
        {"ram_budget_bytes",budget},{"movie_buffer_bound_bytes",hostBuffers},{"scan_s",scanSeconds},{"streaming",true},
        {"amp",amp},{"device",o.cpu?"cpu":"cuda"},{"torch_threads",torch::get_num_threads()},
        {"train_losses",Json::array()},{"val_losses",Json::array()}};
    require(!fs::exists(dir/"weights.pt")&&!fs::exists(dir/"weights_best.pt")&&!fs::exists(dir/"meta.json"),"model directory already contains a model");
    fs::create_directories(dir);
    const auto start=Clock::now();
    double bestLoss=std::numeric_limits<double>::infinity();int bestEpoch=0;
    auto lastProgress=start;
    for(int epoch=0;epoch<o.epochs;++epoch) {
        auto ep=Clock::now();net.train();double total=0;
        auto eta=[&](int step){
            const int64_t done=int64_t(epoch)*o.steps+step,all=int64_t(o.epochs)*o.steps;
            return done?seconds(start)/double(done)*double(all-done):-1.;
        };
        std::cout<<"[DeepCAD-RT] train epoch "<<epoch+1<<"/"<<o.epochs<<" step 0/"<<o.steps
            <<" elapsed="<<seconds(start)<<" s ETA="<<eta(0)<<" s"<<std::endl;
        for(int i=0;i<o.steps;++i) {
            std::vector<Coord> coords(o.batch);for(auto& c:coords)c=coordinate(rng,m,0,trainEnd,o,true);
            auto [x,y,w]=buffers.get(m,trainNear,s,o,coords,d,&rng);
            opt.zero_grad();auto l=loss(net,x,y,amp,w);
            const float v=l.item<float>();require(std::isfinite(v),"nonfinite training loss");total+=v;
            scaler.step(l,net,opt,amp);
            if(i==0||i+1==o.steps||(i+1)%25==0||seconds(lastProgress)>=2.){
                std::cout<<"[DeepCAD-RT] train epoch "<<epoch+1<<"/"<<o.epochs<<" step "<<i+1<<"/"<<o.steps
                    <<" elapsed="<<seconds(start)<<" s ETA="<<eta(i+1)<<" s loss="<<v<<std::endl;
                lastProgress=Clock::now();
            }
        }
        double val=0;int validationBatch=0;
        std::cout<<"[DeepCAD-RT] validation epoch "<<epoch+1<<"/"<<o.epochs<<" batch 0/"<<o.valBatches
            <<" elapsed="<<seconds(start)<<" s ETA="<<eta(o.steps)<<" s"<<std::endl;
        {torch::NoGradGuard ng;net.eval();
            for(auto& coords:validation) {
                auto [x,y,w]=buffers.get(m,valNear,s,o,coords,d,nullptr);
                const float v=loss(net,x,y,amp,w).item<float>();require(std::isfinite(v),"nonfinite validation loss");val+=v;
                ++validationBatch;
                if(validationBatch==1||validationBatch==o.valBatches||seconds(lastProgress)>=2.){
                    std::cout<<"[DeepCAD-RT] validation epoch "<<epoch+1<<"/"<<o.epochs<<" batch "<<validationBatch<<"/"<<o.valBatches
                        <<" elapsed="<<seconds(start)<<" s ETA="<<eta(o.steps)<<" s"<<std::endl;
                    lastProgress=Clock::now();
                }
            }}
        total/=o.steps;val/=o.valBatches;
        if(val<bestLoss){bestLoss=val;bestEpoch=epoch+1;save(net,dir/"weights_best.pt");}
        report["train_losses"].push_back(total);report["val_losses"].push_back(val);
        std::cout<<"[DeepCAD-RT] epoch "<<epoch+1<<"/"<<o.epochs<<" train="<<total<<" val="<<val
                 <<" ("<<seconds(ep)<<" s), ETA="<<seconds(start)/(epoch+1)*(o.epochs-epoch-1)<<" s, AMP skipped="<<scaler.skipped<<std::endl;
    }
    report["train_s"]=seconds(start);report["amp_skipped_steps"]=scaler.skipped;
    report["best_val_loss"]=bestLoss;report["best_val_epoch"]=bestEpoch;
    report["last_val_loss"]=report["val_losses"].back();report["last_val_epoch"]=o.epochs;
    require(scaler.skipped<int64_t(o.epochs)*o.steps,"all optimizer steps were skipped");
    std::cout<<"[DeepCAD-RT] writing weights"<<std::endl;
    save(net,dir/"weights.pt");recordPeakRam(report);jsonWrite(dir/"meta.json",report);return report;
}
Movie infer(const Movie& m,const fs::path& weights,Stats s,const InferOptions& o,Json& report) {
    m.check();require(s.std>0&&std::isfinite(s.std)&&std::isfinite(s.mean),"bad normalization");
    stats(m,0,m.t); // check valid input before inference
    const bool official=o.profile==Profile::Official;
    if(official) {
        // As in the evaluated official adapter: mean of valid pixels / the
        // training standard deviation (scale_factor), not the training mean.
        double sum=0;uint64_t n=0;
        for(int t=0;t<m.t;++t)if(m.valid[t]) {
            const float* p=m.data.data()+m.offset(t,0,0);
            for(int y=0;y<m.h;++y){const auto [lo,hi]=m.span(t,y);n+=hi-lo;
                for(int x=lo;x<hi;++x)sum+=p[size_t(y)*m.w+x]/s.std;}
        }
        s.mean=float(sum/n);
    }
    const auto near=nearest(m,0,m.t);
    const int p=o.patch?o.patch:official?150:128;
    auto tz=tiles(m.t,p,o.profile),ty=tiles(m.h,p,o.profile),tx=tiles(m.w,p,o.profile);
    auto d=device(o.cpu);Net net;load(net,weights);net.to(d);net.eval();
    const bool amp=o.amp&&!o.cpu;torch::NoGradGuard ng;
    Movie out{m.t,m.h,m.w,std::vector<float>(m.data.size()),m.valid};
    std::vector<float> buf(size_t(std::min(m.t,p))*std::min(m.h,p)*std::min(m.w,p));
    const int64_t tileCount=int64_t(tz.size())*ty.size()*tx.size();
    int64_t count=0,anomaly=0;double minScale=std::numeric_limits<double>::infinity(),maxScale=0;
    Json anomalies=Json::array();
    const auto start=Clock::now();
    const auto run=[&](Tile t,Tile y,Tile x) {
        const int nt=t.end-t.begin,nh=y.end-y.begin,nw=x.end-x.begin;
        patch(m,near,t.begin,y.begin,x.begin,nt,nh,nw,1,s,official,buf.data());
        auto input=torch::from_blob(buf.data(),{1,1,nt,nh,nw},torch::kFloat32).to(d);
        Tensor pred;{Autocast a(amp);pred=net.forward(input);}
        pred=pred.to(torch::kCPU,torch::kFloat32).contiguous();
        const float* pr=pred.data_ptr<float>();
        auto local=[&](int i,int j,int k){return (size_t(i-t.begin)*nh+j-y.begin)*nw+k-x.begin;};
        float scale=1;
        if(official) {
            double raw=0,den=0;uint64_t supported=0;
            for(int i=t.keepBegin;i<t.keepEnd;++i)if(m.valid[i])for(int j=y.keepBegin;j<y.keepEnd;++j){
                const auto [lo,hi]=m.span(i,j);for(int k=std::max(lo,x.keepBegin);k<std::min(hi,x.keepEnd);++k) {
                const auto u=local(i,j,k);raw+=buf[u]+s.mean;den+=pr[u]+s.mean;
                ++supported;
            }}
            const double ratio=!supported?1.:den==0?std::numeric_limits<double>::quiet_NaN():raw/den;
            if(!std::isfinite(ratio)||ratio<0) {
                ++anomaly;scale=std::numeric_limits<float>::quiet_NaN();
                if(anomalies.size()<20)anomalies.push_back({{"patch_idx",count},{"stack_box",{t.keepBegin,t.keepEnd,y.keepBegin,y.keepEnd,x.keepBegin,x.keepEnd}},
                    {"sum_raw",raw},{"sum_out",den},{"reason",den==0?"zero_denominator":"negative_or_nonfinite_ratio"}});
            } else {scale=float(std::sqrt(ratio));minScale=std::min(minScale,double(scale));maxScale=std::max(maxScale,double(scale));}
        }
        for(int i=t.keepBegin;i<t.keepEnd;++i)for(int j=y.keepBegin;j<y.keepEnd;++j)for(int k=x.keepBegin;k<x.keepEnd;++k) {
            const float v=pr[local(i,j,k)];
            out.data[out.offset(i,j,k)]=official?(v+s.mean)*scale*s.std:v*s.std+s.mean;
        }
        ++count;
        if(count==tileCount||count%std::max<int64_t>(1,tileCount/20)==0)
            std::cout<<"[DeepCAD-RT] tile "<<count<<"/"<<tileCount
                     <<", ETA="<<seconds(start)/count*(tileCount-count)<<" s"<<std::endl;
    };
    // B matches official H/W/T ordering, including overwrites on the tail.
    if(official)for(auto y:ty)for(auto x:tx)for(auto t:tz)run(t,y,x);
    else for(auto t:tz)for(auto y:ty)for(auto x:tx)run(t,y,x);
    size_t nan=0,inf=0;
    for(int t=0;t<m.t;++t) {
        auto* dst=out.data.data()+out.offset(t,0,0);
        if(!m.valid[t])std::copy_n(m.data.data()+m.offset(t,0,0),m.frameSize(),dst);
        else for(int y=0;y<m.h;++y){const auto [lo,hi]=m.span(t,y);
            const auto* src=m.data.data()+m.offset(t,y,0);auto* row=dst+size_t(y)*m.w;
            std::copy_n(src,lo,row);std::copy(src+hi,src+m.w,row+hi);
            for(int x=lo;x<hi;++x){nan+=std::isnan(row[x]);inf+=std::isinf(row[x]);}}
    }
    report={{"upstream",upstream},{"libtorch_version",TORCH_VERSION},{"profile",official?"official":"eval"},{"shape",{m.t,m.h,m.w}},{"amp",amp},{"device",o.cpu?"cpu":"cuda"},{"torch_threads",torch::get_num_threads()},
        {"mean",s.mean},{"scale_factor",s.std},{"patch",p},{"num_patches",count},{"inf_s",seconds(start)},
        {"anomaly_patch_count",anomaly},{"anomalies",anomalies},{"output_nan_voxels",nan},{"output_inf_voxels",inf}};
    if(official){report["brightness_scale_min"]=std::isfinite(minScale)?Json(minScale):Json(nullptr);
        report["brightness_scale_max"]=std::isfinite(minScale)?Json(maxScale):Json(nullptr);}
    if(nan||inf||anomaly)std::cerr<<"DeepCAD inference anomalies: "<<anomaly<<" patches, "<<nan<<" NaN and "<<inf<<" Inf valid output pixels; see metadata\n";
    return out;
}
void inferTo(const Movie& m,const fs::path& weights,Stats s,const InferOptions& o,const Writer& write,Json& report,const BinSums& bins) {
    m.check();require(s.std>0&&std::isfinite(s.std)&&std::isfinite(s.mean),"bad normalization");
    const bool official=o.profile==Profile::Official;
    const int p=o.patch?o.patch:official?150:128;
    const auto tz=tiles(m.t,p,o.profile),ty=tiles(m.h,p,o.profile),tx=tiles(m.w,p,o.profile);
    const uint64_t budget=ramBudget(o.ramGb),frameBytes=uint64_t(m.frameSize())*sizeof(float);
    const uint64_t patchBytes=uint64_t(std::min(m.t,p))*std::min(m.h,p)*std::min(m.w,p)*sizeof(float);
    // Include reader conversion/stripe scratch, the invalid-frame copy and
    // normalized/predicted patch storage. Torch's network/allocator is separate.
    const bool direct=bins.size>0;
    require(!direct||(bins.count>0&&int64_t(bins.count)*bins.size<=m.t&&bins.acquired.size()==size_t(m.t)),
        "invalid DeepCAD bin sum dimensions/acquisition mask");
    if(direct)for(int t=0;t<m.t;++t)require(!m.valid[t]||bins.acquired[t],"teacher validity exceeds acquisition mask");
    // At most ceil(tile length/bin)+1 active sum images and one carry
    // image. Their size counts against the existing movie RAM budget.
    const uint64_t binBuffers=direct?(uint64_t((std::min(m.t,p)-1)/bins.size)+3)*frameBytes:0;
    const uint64_t fixed=3*frameBytes+2*patchBytes+uint64_t(m.w)*sizeof(float)+uint64_t(m.support.size())*sizeof(int32_t)+binBuffers+
        (bins.invalidFrame?uint64_t(m.h)*((uint64_t(m.w)+63)/64)*8:0);
    require(fixed<=budget,"DeepCAD inference movie/patch buffers exceed --ram-gb; increase budget or reduce --patch");
    const auto scanStart=Clock::now();
    const auto scanned=scan(m,0,official,s.std);
    if(official)s.mean=float(scanned.officialSum/scanned.officialN);
    const double scanSeconds=seconds(scanStart);
    const auto near=nearest(m,0,m.t);
    auto d=device(o.cpu);Net net;load(net,weights);net.to(d);net.eval();
    const bool amp=o.amp&&!o.cpu;torch::NoGradGuard ng;
    std::vector<float> buf(size_t(patchBytes/sizeof(float))),row(size_t(m.w)),invalid(m.frameSize());
    const int64_t tileCount=int64_t(tz.size())*ty.size()*tx.size();
    int64_t count=0,anomaly=0;size_t nan=0,inf=0;
    double minScale=std::numeric_limits<double>::infinity(),maxScale=0;
    Json anomalies=Json::array();
    uint64_t maxBuffers=fixed;int bufferedInputTiles=0,bufferedOutputTiles=0;
    uint64_t bufferedInputBands=0,bufferedOutputBands=0;
    // In the official profile the shifted final tile can overlap its
    // predecessor's keep range. Compute brightness over the FULL old range,
    // but emit only the pixels whose last writer is this tile. This is exactly
    // the old H/W/T last-write-wins result, even when traversing T first.
    auto finalEnd=[](const std::vector<Tile>& a,size_t i){
        return i+1<a.size()?std::min(a[i].keepEnd,a[i+1].keepBegin):a[i].keepEnd;
    };
    const auto start=Clock::now();
    std::vector<float> carry(direct?m.frameSize():0,0.f);
    for(size_t ti=0;ti<tz.size();++ti) {
        const auto t=tz[ti];const int te=finalEnd(tz,ti);
        const int nt=t.end-t.begin;
        const uint64_t outputBytes=uint64_t(te-t.keepBegin)*frameBytes,inputBytes=uint64_t(nt)*frameBytes;
        const int b0=direct?std::min(bins.count,t.keepBegin/bins.size):0,
                  b1=direct?std::min<int64_t>(bins.count,(int64_t(te)+bins.size-1)/bins.size):0;
        std::vector<float> sums(size_t(b1-b0)*m.frameSize(),0.f);
        if(direct&&b0<b1&&t.keepBegin%bins.size)
            std::copy(carry.begin(),carry.end(),sums.begin());
        const bool bufferOut=!direct&&outputBytes<=budget-fixed;
        const bool bufferIn=inputBytes<=budget-fixed-(bufferOut?outputBytes:0);
        const uint64_t slabBuffers=fixed+(bufferOut?outputBytes:0)+(bufferIn?inputBytes:0);
        maxBuffers=std::max(maxBuffers,slabBuffers);
        bufferedInputTiles+=bufferIn;bufferedOutputTiles+=bufferOut;
        std::vector<float> inputSlab,outputSlab;
        if(bufferOut)outputSlab.resize(size_t(outputBytes/4));
        if(bufferIn) {
            inputSlab.resize(size_t(inputBytes/4));
            for(int i=t.begin;i<t.end;++i) {
                auto* dst=inputSlab.data()+size_t(i-t.begin)*m.frameSize();
                if(i>t.begin&&near[i]==near[i-1])std::copy_n(dst-m.frameSize(),m.frameSize(),dst);
                else m.read(near[i],0,0,m.h,m.w,dst);
            }
        }
        for(size_t yi=0;yi<ty.size();++yi) {
            const auto y=ty[yi];const int ye=finalEnd(ty,yi),nh=y.end-y.begin;
            // A large image can exceed the budget even for a single time
            // slab. Reuse a full-width Y band across the X tiles and flush
            // the completed band contiguously, rather than rereading the
            // same rows for every X and seeking for every output tile row.
            const size_t inputBandSize=size_t(nh)*m.w,outputBandSize=size_t(ye-y.keepBegin)*m.w;
            const uint64_t inputBandBytes=uint64_t(nt)*inputBandSize*4,
                outputBandBytes=uint64_t(te-t.keepBegin)*outputBandSize*4;
            const bool bandOut=!direct&&!bufferOut&&outputBandBytes<=budget-slabBuffers;
            const bool bandIn=!bufferIn&&inputBandBytes<=budget-slabBuffers-(bandOut?outputBandBytes:0);
            maxBuffers=std::max(maxBuffers,slabBuffers+(bandOut?outputBandBytes:0)+(bandIn?inputBandBytes:0));
            bufferedInputBands+=bandIn;bufferedOutputBands+=bandOut;
            std::vector<float> inputBand,outputBand;
            if(bandOut)outputBand.resize(size_t(outputBandBytes/4));
            if(bandIn){
                inputBand.resize(size_t(inputBandBytes/4));
                for(int i=t.begin;i<t.end;++i){
                    auto* dst=inputBand.data()+size_t(i-t.begin)*inputBandSize;
                    if(i>t.begin&&near[i]==near[i-1])std::copy_n(dst-inputBandSize,inputBandSize,dst);
                    else m.read(near[i],y.begin,0,nh,m.w,dst);
                }
            }
            auto emitRow=[&](int i,int j,int x,int nw,const float* v){
                if(direct){
                    // XY tiles own disjoint pixels; for each pixel i increases
                    // strictly, including acquired frames excluded from the net.
                    if(!bins.acquired[i])return;
                    require(std::all_of(v,v+nw,[](float value){return std::isfinite(value);}),
                        "nonfinite acquired denoised pixel (official brightness correction may be undefined)");
                    const int b=i/bins.size;
                    if(b>=b1)return; // trailing frames are not a detection bin
                    auto* dst=sums.data()+size_t(b-b0)*m.frameSize()+size_t(j)*m.w+x;
                    if(const auto* bits=bins.invalidFrame?bins.invalidFrame(i):nullptr){
                        bits+=size_t(j)*((size_t(m.w)+63)/64);
                        for(int k=0;k<nw;++k)if(!(bits[(x+k)/64]>>((x+k)%64)&1ULL))dst[k]+=v[k];
                    }else for(int k=0;k<nw;++k)dst[k]+=v[k];
                }else if(bufferOut)std::copy_n(v,nw,outputSlab.data()+size_t(i-t.keepBegin)*m.frameSize()+size_t(j)*m.w+x);
                else if(bandOut)std::copy_n(v,nw,outputBand.data()+size_t(i-t.keepBegin)*outputBandSize+size_t(j-y.keepBegin)*m.w+x);
                else write(i,j,x,1,nw,v);
            };
        for(size_t xi=0;xi<tx.size();++xi) {
            const auto x=tx[xi];const int xe=finalEnd(tx,xi);
            const int nw=x.end-x.begin;
            if(bufferIn||bandIn) {
                float* dst=buf.data();
                for(int z=0;z<nt;++z)for(int j=y.begin;j<y.end;++j) {
                    const auto* src=bufferIn?inputSlab.data()+size_t(z)*m.frameSize()+size_t(j)*m.w+x.begin:
                        inputBand.data()+size_t(z)*inputBandSize+size_t(j-y.begin)*m.w+x.begin;
                    const auto [lo,hi]=m.span(near[t.begin+z],j);
                    for(int k=0;k<nw;++k)*dst++=x.begin+k>=lo&&x.begin+k<hi?(official?src[k]/s.std-s.mean:(src[k]-s.mean)/s.std):0.f;
                }
            }else patch(m,near,t.begin,y.begin,x.begin,nt,nh,nw,1,s,official,buf.data());
            auto input=torch::from_blob(buf.data(),{1,1,nt,nh,nw},torch::kFloat32).to(d);
            Tensor pred;{Autocast a(amp);pred=net.forward(input);}
            pred=pred.to(torch::kCPU,torch::kFloat32).contiguous();
            const float* pr=pred.data_ptr<float>();
            auto local=[&](int i,int j,int k){return (size_t(i-t.begin)*nh+j-y.begin)*nw+k-x.begin;};
            float scale=1;
            if(official) {
                double raw=0,den=0;uint64_t supported=0;
                for(int i=t.keepBegin;i<t.keepEnd;++i)if(m.valid[i])for(int j=y.keepBegin;j<y.keepEnd;++j){
                    const auto [lo,hi]=m.span(i,j);for(int k=std::max(lo,x.keepBegin);k<std::min(hi,x.keepEnd);++k) {
                    const auto u=local(i,j,k);raw+=buf[u]+s.mean;den+=pr[u]+s.mean;
                    ++supported;
                }}
                const double ratio=!supported?1.:den==0?std::numeric_limits<double>::quiet_NaN():raw/den;
                if(!std::isfinite(ratio)||ratio<0) {
                    ++anomaly;scale=std::numeric_limits<float>::quiet_NaN();
                    const int64_t index=(int64_t(yi)*tx.size()+xi)*tz.size()+ti;
                    Json a={{"patch_idx",index},{"stack_box",{t.keepBegin,t.keepEnd,y.keepBegin,y.keepEnd,x.keepBegin,x.keepEnd}},
                        {"sum_raw",raw},{"sum_out",den},{"reason",den==0?"zero_denominator":"negative_or_nonfinite_ratio"}};
                    // Keep the first 20 in historical H/W/T ordering.
                    auto pos=std::find_if(anomalies.begin(),anomalies.end(),[&](const Json& v){return v.at("patch_idx").get<int64_t>()>index;});
                    if(pos!=anomalies.end()||anomalies.size()<20){anomalies.insert(pos,a);if(anomalies.size()>20)anomalies.erase(anomalies.end()-1);}
                } else {scale=float(std::sqrt(ratio));minScale=std::min(minScale,double(scale));maxScale=std::max(maxScale,double(scale));}
            }
            for(int i=t.keepBegin;i<te;++i)if(m.valid[i]||(direct&&bins.acquired[i]))for(int j=y.keepBegin;j<ye;++j) {
                if(!m.valid[i]){
                    // The motion mask excludes this frame from the network but
                    // it is an acquisition: add its original registered values
                    // at the ORIGINAL time (not after the other valid frames).
                    m.read(i,j,x.keepBegin,1,xe-x.keepBegin,row.data());
                    emitRow(i,j,x.keepBegin,xe-x.keepBegin,row.data());continue;
                }
                const auto [lo,hi]=m.span(i,j);
                if(lo>x.keepBegin||hi<xe){
                    // Keep the original registered values outside measured support,
                    // not the network's extrapolation. In buffered modes reuse
                    // the raw slab/band; valid i maps to itself in nearest().
                    if(bufferIn)std::copy_n(inputSlab.data()+size_t(i-t.begin)*m.frameSize()+size_t(j)*m.w+x.keepBegin,xe-x.keepBegin,row.data());
                    else if(bandIn)std::copy_n(inputBand.data()+size_t(i-t.begin)*inputBandSize+size_t(j-y.begin)*m.w+x.keepBegin,xe-x.keepBegin,row.data());
                    else m.read(i,j,x.keepBegin,1,xe-x.keepBegin,row.data());
                }
                for(int k=std::max(lo,x.keepBegin);k<std::min(hi,xe);++k) {
                    const float v=pr[local(i,j,k)];
                    const float val=official?(v+s.mean)*scale*s.std:v*s.std+s.mean;
                    row[k-x.keepBegin]=val;nan+=std::isnan(val);inf+=std::isinf(val);
                }
                emitRow(i,j,x.keepBegin,xe-x.keepBegin,row.data());
            }
            ++count;
            if(count==tileCount||count%std::max<int64_t>(1,tileCount/20)==0)
                std::cout<<"[DeepCAD-RT] tile "<<count<<"/"<<tileCount
                         <<", ETA="<<seconds(start)/count*(tileCount-count)<<" s"<<std::endl;
        }
            if(bandOut)for(int i=t.keepBegin;i<te;++i)if(m.valid[i])
                write(i,y.keepBegin,0,ye-y.keepBegin,m.w,outputBand.data()+size_t(i-t.keepBegin)*outputBandSize);
        }
        if(direct){
            for(int b=b0;b<b1;++b){
                const auto* src=sums.data()+size_t(b-b0)*m.frameSize();
                if(int64_t(b+1)*bins.size<=te)write(b,0,0,m.h,m.w,src);
                else std::copy_n(src,m.frameSize(),carry.data());
            }
        }else for(int i=t.keepBegin;i<te;++i)if(!m.valid[i]) {
            m.read(i,0,0,m.h,m.w,invalid.data());
            if(bufferOut)std::copy_n(invalid.data(),m.frameSize(),outputSlab.data()+size_t(i-t.keepBegin)*m.frameSize());
            else write(i,0,0,m.h,m.w,invalid.data());
        }
        if(bufferOut)for(int i=t.keepBegin;i<te;++i)
            write(i,0,0,m.h,m.w,outputSlab.data()+size_t(i-t.keepBegin)*m.frameSize());
    }
    report={{"upstream",upstream},{"libtorch_version",TORCH_VERSION},{"profile",official?"official":"eval"},{"shape",{m.t,m.h,m.w}},{"amp",amp},{"device",o.cpu?"cpu":"cuda"},{"torch_threads",torch::get_num_threads()},
        {"mean",s.mean},{"scale_factor",s.std},{"patch",p},{"num_patches",count},{"inf_s",seconds(start)},
        {"scan_s",scanSeconds},{"fingerprint_fnv1a64",scanned.fingerprint()},
        {"anomaly_patch_count",anomaly},{"anomalies",anomalies},{"output_nan_voxels",nan},{"output_inf_voxels",inf},
        {"ram_budget_bytes",budget},{"movie_buffer_bound_bytes",maxBuffers},{"buffered_input_time_tiles",bufferedInputTiles},
        {"pixel_support",!m.support.empty()},{"missing_policy","nearest valid context; copy original missing frames and unsupported pixels"},
        {"buffered_output_time_tiles",bufferedOutputTiles},{"buffered_input_bands",bufferedInputBands},
        {"buffered_output_bands",bufferedOutputBands},{"time_tiles",tz.size()},{"streaming",true}};
    if(direct){report["output_layout"]="bin_sums";report["bin_size"]=bins.size;report["bin_count"]=bins.count;
        report["bin_buffer_bound_bytes"]=binBuffers;report["observation_mask"]=bool(bins.invalidFrame);}
    if(official){report["brightness_scale_min"]=std::isfinite(minScale)?Json(minScale):Json(nullptr);
        report["brightness_scale_max"]=std::isfinite(minScale)?Json(maxScale):Json(nullptr);}
    recordPeakRam(report);
    if(nan||inf||anomaly)std::cerr<<"DeepCAD inference anomalies: "<<anomaly<<" patches, "<<nan<<" NaN and "<<inf<<" Inf valid output pixels; see metadata\n";
}
void golden(const fs::path& weights,const fs::path& input,const fs::path& expected,bool cpu) {
    std::vector<int64_t> sh,outsh;std::vector<float> x,y;
    require(readNpyAs(input,"<f4",sh,x)&&readNpyAs(expected,"<f4",outsh,y)&&sh==outsh&&sh.size()==3,"golden expects equal 3D float32 NPYs");
    const auto d=device(cpu);Net net;load(net,weights);net.to(d);net.eval();
    torch::NoGradGuard ng;
    auto p=net.forward(torch::from_blob(x.data(),{1,1,sh[0],sh[1],sh[2]},torch::kFloat32).to(d)).cpu().contiguous();
    const float* a=p.data_ptr<float>();double err=0,max=0,ref=0;
    for(size_t i=0;i<y.size();++i){const double e=double(a[i])-y[i];require(std::isfinite(e),"nonfinite golden result");err+=e*e;max=std::max(max,std::abs(e));ref=std::max(ref,std::abs(double(y[i])));}
    std::cout<<"golden max_abs="<<max<<" rmse="<<std::sqrt(err/y.size())<<" ref_max_abs="<<ref<<"\n";
    require(max<=2e-4+2e-4*ref,"golden FP32 error exceeded tolerance");
}
void selfTest(bool cpu) {
    const auto d=device(cpu);
    for(auto profile:{Profile::Eval,Profile::Official})for(int n:{128,129,177,224,512}) {
        auto a=tiles(n,128,profile);std::vector<int> covered(n);
        for(auto k:a){require(k.begin<=k.keepBegin&&k.keepBegin<k.keepEnd&&k.keepEnd<=k.end,"bad tile");
            for(int j=k.keepBegin;j<k.keepEnd;++j)++covered[j];}
        for(int c:covered)require(profile==Profile::Eval?c==1:c>=1,"tile coverage failed");
    }
    const auto shortEval=tiles(9,128,Profile::Eval);
    require(shortEval.size()==1&&shortEval[0].begin==0&&shortEval[0].end==9&&
        shortEval[0].keepBegin==0&&shortEval[0].keepEnd==9,"short eval tile failed");
    bool rejected=false;
    try{(void)tiles(127,128,Profile::Official);}catch(const std::runtime_error&){rejected=true;}
    require(rejected,"official short patch not rejected");
    Net net;int64_t n=0;for(auto p:net.parameters())n+=p.numel();require(n==1020337,"wrong parameter count");
    net.to(d);auto x=torch::randn({2,1,8,16,16},torch::TensorOptions().device(d)),y=torch::randn_like(x);
    auto before=net.conv.front()->weight.detach().clone();
    torch::optim::Adam opt(net.parameters(),torch::optim::AdamOptions(5e-5).betas({.5,.999}));
    Scaler scaler;auto l=loss(net,x,y,!cpu);require(std::isfinite(l.item<float>()),"bad test loss");
    // Small batches may overflow at the initial AMP scale; check recovery, too.
    for(int i=0;i<8;++i){if(scaler.step(l,net,opt,!cpu))break;opt.zero_grad();l=loss(net,x,y,!cpu);}
    require(!torch::equal(before,net.conv.front()->weight),"Adam failed to change weights");
    auto result=net.forward(torch::randn({1,1,9,17,19},x.options()));
    require(result.sizes()==torch::IntArrayRef({1,1,9,17,19}),"odd-sized patch changed shape");
    Movie movie{38,17,19,std::vector<float>(38*17*19),std::vector<uint8_t>(38,1)};
    for(int t=0;t<movie.t;++t)std::fill_n(movie.data.data()+movie.offset(t,0,0),movie.frameSize(),float(t+1));
    movie.valid[0]=movie.valid[18]=movie.valid[19]=0;
    require(nearest(movie,0,19)[18]==17&&nearest(movie,19,38)[19]==20,"nearest frame crosses validation boundary");
    const auto st=stats(movie,0,19);
    require(st.mean==10.f&&std::abs(st.std-std::sqrt(24.f))<1e-5f,"statistics include invalid/held-out frames");
    TrainOptions tr;tr.patchT=8;tr.patchXY=8;tr.batch=1;
    Batches batch(tr,true);
    auto [even,odd,mask]=batch.get(movie,nearest(movie,0,19),{0,1},tr,{{1,1,1,false}},d,nullptr);
    require(even[0][0][0][0][0].item<float>()==2&&odd[0][0][0][0][0].item<float>()==3&&
        even[0][0][7][0][0].item<float>()==16&&odd[0][0][7][0][0].item<float>()==17,"interlaced batch failed");
    auto [swappedInput,swappedTarget,swapMask]=batch.get(movie,nearest(movie,0,19),{0,1},tr,{{1,1,1,true}},d,nullptr);
    require(swappedInput[0][0][0][0][0].item<float>()==3&&swappedTarget[0][0][0][0][0].item<float>()==2,
        "interlaced batch swap failed");
    auto guarded=movie;guarded.support.resize(size_t(movie.t)*movie.h*2);
    for(size_t i=0;i<guarded.support.size();i+=2){guarded.support[i]=2;guarded.support[i+1]=movie.w;}
    auto [gx,gy,gm]=batch.get(guarded,nearest(guarded,0,19),{0,1},tr,{{0,0,0,false}},d,nullptr);
    require(gm.defined()&&gm[0][0][0].sum().item<float>()==0&&gm[0][0][1][0][0].item<float>()==0&&
        gm[0][0][1][0][2].item<float>()==1&&gx[0][0][1][0][0].item<float>()==0,
        "unmeasured frames/pixels enter the teacher mask or input");
    {torch::NoGradGuard ng;net.eval();const auto a=loss(net,gx,gy,false,gm).item<float>(),b=loss(net,gx,gy+1000.f*(1.f-gm),false,gm).item<float>();
        require(a==b,"masked target pixels changed loss");}
    {
        // High-pass removes a fixed/linearly changing spatial signal; correlated
        // residuals should be distinguished from independent noise.
        Movie independent{256,36,36,std::vector<float>(256*36*36),std::vector<uint8_t>(256,1)},correlated=independent;
        Rng rnd(113);std::normal_distribution<float> g(0.f,1.f);std::vector<float> state(independent.frameSize(),0.f);
        for(int t=0;t<independent.t;++t)for(size_t i=0;i<state.size();++i){
            const float v=g(rnd);state[i]=.35f*state[i]+v;
            const float signal=float(i%36)*3.f+float(i/36)*.2f*t;
            independent.data[independent.offset(t,0,0)+i]=signal+v;correlated.data[correlated.offset(t,0,0)+i]=signal+state[i];
        }
        const auto a=noiseLag1(independent),b=noiseLag1(correlated);
        require(a["warning"]==false&&std::abs(a["lag1"].get<double>())<.05&&b["warning"]==true&&b["lag1"].get<double>()>.2,
            "noise lag1 screen confuses linear trends or misses correlated residuals");
        std::fill(independent.valid.begin(),independent.valid.end(),uint8_t(0));
        require(noiseLag1(independent)["lag1"].is_null(),"all-invalid diagnostic should record unresolved");
    }
    // A constant network makes it possible to check every stitched pixel and
    // the handling of invalid frames independent of convolution arithmetic.
    Net constant;{torch::NoGradGuard ng;for(auto& p:constant.parameters())p.zero_();}
    const auto path=fs::temp_directory_path()/("neo2p-deepcad-test-"+std::to_string(Clock::now().time_since_epoch().count())+".pt");
    require(!fs::exists(path),"test temporary path collision");
    struct Cleanup{fs::path p;~Cleanup(){std::error_code ec;fs::remove(p,ec);}} cleanup{path};
    save(constant,path);
    InferOptions o;o.cpu=cpu;o.amp=false;o.patch=16;
    Json report;
    auto out=infer(movie,path,{2,3},o,report);
    for(int t=0;t<movie.t;++t)for(size_t k=0;k<movie.frameSize();++k) {
        const auto i=movie.offset(t,0,0)+k;
        require(out.data[i]==(movie.valid[t]?2.f:movie.data[i]),"eval stitching or invalid preservation failed");
    }
    auto masked=infer(guarded,path,{2,3},o,report);std::vector<float> streamed(guarded.data.size());
    o.ramGb=.00005;
    inferTo(guarded,path,{2,3},o,[&](int t,int y,int x,int nh,int nw,const float* values){
        for(int j=0;j<nh;++j)std::copy_n(values+size_t(j)*nw,nw,streamed.data()+guarded.offset(t,y+j,x));
    },report);
    require(streamed==masked.data,"masked streamed inference differs from whole-movie reference");
    for(int t=0;t<guarded.t;++t)for(int y=0;y<guarded.h;++y)for(int x=0;x<guarded.w;++x){
        const auto i=guarded.offset(t,y,x);
        require(masked.data[i]==(guarded.valid[t]&&x>=2?2.f:guarded.data[i]),"unsupported pixel/frame changed by inference");
    }
    o.ramGb=1.;
    // Positive constant movie: with zero network, mean subtraction and
    // brightness correction must return the original constant exactly.
    std::fill(movie.data.begin(),movie.data.end(),12.f);
    o.profile=Profile::Official;
    out=infer(movie,path,{2,3},o,report);
    require(report["anomaly_patch_count"]==0,"unexpected official brightness anomaly");
    for(float v:out.data)require(std::abs(v-12.f)<1e-5f,"official stitching or brightness failed");
    // A zero movie is an explicit zero denominator, not an arbitrary clamp.
    std::fill(movie.data.begin(),movie.data.end(),0.f);
    out=infer(movie,path,{2,3},o,report);
    require(report["anomaly_patch_count"]>0&&std::isnan(out.data[movie.offset(1,0,0)])&&out.data[0]==0,
        "official zero denominator was not reported or missing frame changed");
    // Opposite signs in raw/predicted intensity sums also produce an explicit
    // anomaly (not abs(ratio), epsilon clamping, or silent replacement).
    std::fill(movie.data.begin(),movie.data.end(),12.f);
    {torch::NoGradGuard ng;constant.conv.back()->bias.fill_(-10.f);}
    save(constant,path);
    out=infer(movie,path,{2,3},o,report);
    require(report["anomaly_patch_count"]>0&&report["anomalies"][0]["reason"]=="negative_or_nonfinite_ratio"&&
        std::isnan(out.data[movie.offset(1,0,0)])&&out.data[0]==12.f,"official negative ratio was not reported");
    std::cout<<"DeepCAD tile coverage/stitching, 1020337 parameters, odd shapes, Noise2Noise pairs, training step OK\n";
}
}
