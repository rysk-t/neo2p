// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE).
#include "raw_extract.h"
#include "pipeline.h"
#include "plain_tiff.h"
#include "s2p_run.h"
#include "npy.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <numeric>

namespace fs=std::filesystem;
using namespace neo2p;
using namespace neo2p::core;
using nlohmann::json;
using Clock=std::chrono::steady_clock;
static const std::atomic<bool> no{false};

static void require(bool ok,const char* what){if(!ok)throw std::runtime_error(what);}
static bool closeEnough(double a,double b,double tol=2e-5){return std::abs(a-b)<=tol;}
static double elapsed(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
static std::vector<float> npy(const fs::path& p){std::vector<float> v;std::vector<int64_t> sh;require(readNpyAs(p,"<f4",sh,v),"read test NPY");return v;}

static void testWeights(){
    const int W=6,H=4,T=3;
    Masks m;m.cell={{7,8},{7},{4,5}};m.lam={{.5f,.5f},{1},{.5f,.5f}};m.neuropil={{0,1},{1,2},{4,5}};
    std::string err;std::vector<float> F,N;RawTraceDiagnostics d;
    RawTraceFrame get=[&](int t,float* a,float* var,motion::Result& r){
        if(t==2)return false;
        for(int i=0;i<W*H;++i){a[i]=float(i);if(var)var[i]=4;}
        r.rigid[0]=.5;r.rigid[1]=t==0?0:.5;return true;
    };
    require(extractRawTraces(m,T,W,H,1,nullptr,RawExtractMode::Adjoint,get,2,no,F,N,d,true,err),"adjoint weights");
    require(closeEnough(F[0],8)&&closeEnough(d.cellMass[0],1)&&closeEnough(d.cellSq[0],.375)&&closeEnough(d.cellVariance[0],1.5),"merge adjacent pixel weights before squaring");
    require(closeEnough(d.cellSq[4],.25)&&closeEnough(d.cellVariance[4],1),"half pixel in two dimensions");
    require(closeEnough(d.cellSq[6],.625)&&closeEnough(d.cellMass[6],1),"motion edge repeat merges weights");
    require(std::isnan(F[2])&&std::isnan(d.cellSq[2])&&std::isnan(N[2]),"missing frame stays NaN");
    require(extractRawTraces(m,T,W,H,1,nullptr,RawExtractMode::Nearest,get,1,no,F,N,d,true,err),"nearest weights");
    require(closeEnough(F[0],8.5)&&closeEnough(d.cellSq[0],.5)&&closeEnough(d.cellSq[6],1),"nearest rounding and collisions");
    std::puts("PASS  normalized and merged weights, edge and missing handling");
}
static void testComposition(){
    const int W=12,H=8,T=7,xb=2,Wo=W/xb;
    Masks m;m.cell={{0,1,8,9,16,19},{5,11,17},{13,14}};
    m.lam={{.1f,.2f,.15f,.15f,.2f,.2f},{.2f,.3f,.5f},{.5f,.5f}};
    m.neuropil={{3,4,5,20},{1,8,9},{3,5,8,11,18}};
    dayalign::Result dr;dr.W=Wo;dr.H=H;dr.affine={1,0,.4,0,1,-.3};auto map=dayalign::makeMap(dr);
    RawTraceFrame get=[&](int t,float* a,float*,motion::Result& r){
        if(t==3)return false;
        std::mt19937 rng(512+t);std::uniform_real_distribution<float> un(-90,110);
        for(int i=0;i<W*H;++i)a[i]=un(rng);
        r.bx=r.by=2;r.cx={2,9};r.cy={1,6};r.dx={.25f,-.45f,1.2f,-1.4f};r.dy={-.5f,.3f,-.8f,.65f};
        for(float& v:r.dx)v+=.15f*t;return true;
    };
    std::vector<float> F,N,Fref,Nref,F2,N2;RawTraceDiagnostics d,d2;std::string err;
    require(extractRawTraces(m,T,W,H,xb,&map,RawExtractMode::Adjoint,get,1,no,F,N,d,false,err),"adjoint composition");
    require(extractRawTraces(m,T,W,H,xb,&map,RawExtractMode::Adjoint,get,3,no,F2,N2,d2,false,err),"threaded composition");
    extractTraces(m,T,size_t(Wo)*H,[&](int t,float* a){
        std::vector<float> raw(size_t(W)*H),warped(raw.size()),bin(size_t(Wo)*H);motion::Result r;
        if(!get(t,raw.data(),nullptr,r))return false;
        motion::applyShiftsFloat(W,H,raw.data(),r,warped.data());
        for(int y=0;y<H;++y)for(int x=0;x<Wo;++x)bin[size_t(y)*Wo+x]=(warped[size_t(y)*W+2*x]+warped[size_t(y)*W+2*x+1])*.5f;
        dayalign::applyMap(map,bin.data(),0.f,a);return true;
    },2,Fref,Nref);
    for(size_t i=0;i<F.size();++i){
        if(std::isnan(Fref[i])){require(std::isnan(F[i])&&std::isnan(F2[i]),"composition missing");continue;}
        require(F[i]==F2[i]&&N[i]==N2[i]&&d.cellSq[i]==d2.cellSq[i],"thread repeatability");
        require(closeEnough(F[i],Fref[i],5e-5)&&closeEnough(N[i],Nref[i],5e-5),"adjoint equals materialized float warp/bin/align");
    }
    require(d.cellMass[0]<1&&d.cellMass[0]>0,"day alignment zero-fill mass documented");
    std::puts("PASS  nonrigid, xbin, day align, thread determinism and float adjoint identity");
}
static void testWhiteNoise(){
    const int W=16,H=16,T=1600;Masks m;m.cell={{100},{100,101}};m.lam={{1},{.5f,.5f}};m.neuropil=m.cell;
    RawTraceFrame read=[&](int t,float* a,float* var,motion::Result& r){
        std::mt19937 rng(95432+unsigned(t)*771u);std::normal_distribution<float> g(0,2.f);
        for(int i=0;i<W*H;++i){a[i]=g(rng);if(var)var[i]=4;}
        r.rigid[0]=r.rigid[1]=(t%2)?.5:0.;return true;
    };
    for(auto mode:{RawExtractMode::Adjoint,RawExtractMode::Nearest}){
        std::vector<float> F,N;RawTraceDiagnostics d;std::string err;
        require(extractRawTraces(m,T,W,H,1,nullptr,mode,read,3,no,F,N,d,true,err),"white signal extraction");
        for(int k=0;k<2;++k)for(int phase=0;phase<2;++phase){double e=0,v=0;
            for(int t=phase;t<T;t+=2){const size_t i=size_t(k)*T+t;e+=double(F[i])*F[i];v+=d.cellVariance[i];}
            require(e/v>.78&&e/v<1.22,"Monte Carlo variance prediction");
        }
    }
    std::puts("PASS  Monte Carlo independent noise variance equals merged squared weights");
}
static void testPipeline(){
    const fs::path dir=fs::temp_directory_path()/fs::u8path("neo2p_raw_test_"+std::to_string(Clock::now().time_since_epoch().count()));
    fs::create_directories(dir);struct Clean{fs::path p;~Clean(){std::error_code e;fs::remove_all(p,e);}} clean{dir};
    PlainTiffWriter writer;PlainTiffWriter::Layout l;l.width=l.height=32;l.frames=14;std::string e,report;
    const auto tif=dir/"a.tif";require(writer.open(tif,l,e),"synthetic TIFF open");
    std::vector<uint16_t> a(1024);
    for(int t=0;t<14;++t){for(size_t i=0;i<a.size();++i)a[i]=uint16_t(1000+i%32+2*(i/32)+t*t);require(writer.writePage(t,a.data(),e),"write TIFF");}
    require(writer.close(1,e),"close TIFF");auto r=std::make_shared<core::vproc::Recording>();require(r->openTiff({tif},{},fs::path(),e),"read TIFF");
    Member m;m.r=r;m.file=tif;m.name=m.e.name="a";std::vector<Member> members{m};
    RunOptions o;o.motion=RunOptions::kNone;o.fs=30;o.threads=2;o.xbin=2;
    RoiInput roi;roi.plane=0;roi.xpix={6,7,6,7,6,7};roi.ypix={9,9,10,10,11,11};o.rois={roi};std::vector<PlaneOutput> out;
    // The frames read are counted apart from the planes (progress: what --progress prints), on either way of extraction
    TraceProgress traces;std::atomic<int> planes{0};o.traces=&traces;
    const auto counted=[&]{return traces.step==TraceProgress::Writing&&traces.frames==14&&traces.total==14&&planes==1;};
    require(runPipeline(members,o,dir/"registered",out,report,e,no,&planes),e.c_str());
    require(counted(),"registered extraction counts its frames");planes=0;
    o.extract.rawMode=RawExtractMode::Adjoint;require(runPipeline(members,o,dir/"adjoint",out,report,e,no,&planes),e.c_str());
    require(counted(),"raw extraction counts its frames");o.traces=nullptr;
    auto F=npy(dir/"registered/plane0/F.npy"),G=npy(dir/"adjoint/plane0/F.npy"),q=npy(dir/"adjoint/plane0/F_weight_sq.npy");
    require(F.size()==14&&G.size()==14&&q.size()==14,"run raw diagnostics sizes");
    for(size_t i=0;i<F.size();++i)require(closeEnough(F[i],G[i],.001)&&q[i]>0,"identity xbin trace");
    o.preprocessing.filters.xy=preprocess::FilterKind::Gaussian;o.preprocessing.filters.x=1;o.preprocessing.filters.y=0;o.preprocessing.filters.scope=preprocess::FilterScope::Signal;
    require(!runPipeline(members,o,dir/"incompatible",out,report,e,no),"raw extraction rejects signal filters");
    o.preprocessing.filters.scope=preprocess::FilterScope::Extract;
    require(!runPipeline(members,o,dir/"incompatible-extract",out,report,e,no),"raw extraction rejects ROI extraction filters");
    o.preprocessing.filters.scope=preprocess::FilterScope::None;
    require(runPipeline(members,o,dir/"unused-filter",out,report,e,no),"raw extraction accepts unused filter");
    std::puts("PASS  --run raw extraction and default identity, incompatible filters rejected");
}

// The diagnostics are a row a ROI as F.npy: an edit that moves ROIs between the plane and its junk moves their rows.
static void testRoiEdit(){
    const fs::path dir=fs::temp_directory_path()/fs::u8path("neo2p_raw_edit_test_"+std::to_string(Clock::now().time_since_epoch().count()));
    fs::create_directories(dir);struct Clean{fs::path p;~Clean(){std::error_code e;fs::remove_all(p,e);}} clean{dir};
    PlainTiffWriter writer;PlainTiffWriter::Layout l;l.width=l.height=32;l.frames=14;std::string e,report;
    const auto tif=dir/"a.tif";require(writer.open(tif,l,e),"synthetic TIFF open");
    std::vector<uint16_t> a(1024);
    for(int t=0;t<14;++t){for(size_t i=0;i<a.size();++i)a[i]=uint16_t(1000+i%32+2*(i/32)+t*t);require(writer.writePage(t,a.data(),e),"write TIFF");}
    require(writer.close(1,e),"close TIFF");auto r=std::make_shared<core::vproc::Recording>();require(r->openTiff({tif},{},fs::path(),e),"read TIFF");
    Member m;m.r=r;m.file=tif;m.name=m.e.name="a";std::vector<Member> members{m};
    RunOptions o;o.motion=RunOptions::kNone;o.fs=30;o.threads=2;o.xbin=2;o.extract.rawMode=RawExtractMode::Adjoint;
    RoiInput r0,r1,r2;r0.plane=r1.plane=r2.plane=0;
    r0.xpix={6,7,6,7,6,7};r0.ypix={9,9,10,10,11,11};
    r1.xpix={2,3,2,3};r1.ypix={20,20,21,21};
    r2.xpix={10,11,12,10,11,12,10,11,12};r2.ypix={3,3,3,4,4,4,5,5,5};
    o.rois={r0,r1,r2};std::vector<PlaneOutput> out;
    require(runPipeline(members,o,dir/"run",out,report,e,no),e.c_str());
    const auto plane=dir/"run/plane0";
    const std::vector<std::string> files={"F_weight_sq.npy","Fneu_weight_sq.npy","F_weight_mass.npy","Fneu_weight_mass.npy"};
    const size_t T=14;
    const float unknown=std::numeric_limits<float>::quiet_NaN();
    auto read=[&](const fs::path& f){
        std::vector<float> v;std::vector<int64_t> sh;
        require(readNpyAs(f,"<f4",sh,v)&&sh.size()==2&&sh[1]==int64_t(T)&&v.size()==size_t(sh[0])*T,"read a diagnostic");return v;
    };
    std::vector<std::vector<float>> first;
    for(const auto& f:files)first.push_back(read(plane/f));
    require(first[0].size()==3*T&&!std::equal(first[0].begin(),first[0].begin()+T,first[0].begin()+T)&&
            !std::equal(first[0].begin()+T,first[0].begin()+2*T,first[0].begin()+2*T),"the run's rows differ between the ROIs");
    // (-1: a row that is not a number)
    auto holds=[&](const fs::path& d,const std::vector<int>& want){
        for(size_t k=0;k<files.size();++k){
            const auto v=read(d/files[k]);
            if(v.size()!=want.size()*T)return false;
            for(size_t j=0;j<want.size();++j)for(size_t t=0;t<T;++t){
                const float x=v[j*T+t];
                if(want[j]<0?!std::isnan(x):std::memcmp(&x,&first[k][size_t(want[j])*T+t],sizeof x)!=0)return false;
            }
        }
        return true;
    };
    auto rowsOf=[&](const fs::path& f){std::vector<float> v;std::vector<int64_t> sh;require(readNpyAs(f,"<f4",sh,v)&&sh.size()==2,"read traces");return sh[0];};
    ::s2p::PlaneData p;require(::s2p::loadPlane(plane,p,e),e.c_str());
    require(::s2p::removeRois(p,{0},e),e.c_str());
    require(rowsOf(plane/"F.npy")==2&&holds(plane,{1,2})&&holds(plane/"junk",{0})&&holds(plane/"detected",{0,1,2}),"a removed ROI's rows go to the junk");
    // a publication that fails leaves every file as it was
    ::s2p::RoiEditTestHooks fail;fail.failPublishAfter=1;
    require(!::s2p::removeRois(p,{1},e,&fail)&&p.stat.size()==2&&rowsOf(plane/"F.npy")==2&&holds(plane,{1,2})&&holds(plane/"junk",{0}),"a failed edit moves no row");
    require(::s2p::removeRois(p,{1},e),e.c_str());
    require(rowsOf(plane/"F.npy")==1&&holds(plane,{1})&&holds(plane/"junk",{0,2})&&holds(plane/"detected",{0,1,2}),"a second removal adds to the junk's rows");
    require(::s2p::restoreJunk(p,{0},e),e.c_str());
    require(rowsOf(plane/"F.npy")==2&&holds(plane,{1,0})&&holds(plane/"junk",{2}),"a restored ROI's rows come back at the end");
    require(::s2p::restoreJunk(p,{0},e),e.c_str());
    require(rowsOf(plane/"F.npy")==3&&holds(plane,{1,0,2})&&!fs::exists(plane/"junk"),"the last restored ROI leaves no junk");
    // a reopened plane edits the same
    ::s2p::PlaneData again;require(::s2p::loadPlane(plane,again,e),e.c_str());
    require(::s2p::removeRois(again,{0,2},e)&&holds(plane,{0})&&holds(plane/"junk",{1,2}),"two ROIs removed at once");
    // a junk made without the rows (an earlier version's edit): what is not known is not a number
    for(const auto& f:files)fs::remove(plane/"junk"/f);
    require(::s2p::removeRois(again,{0},e),e.c_str());
    require(rowsOf(plane/"F.npy")==0&&holds(plane,{})&&holds(plane/"junk",{-1,-1,0}),"unknown junk rows are not a number");
    require(::s2p::restoreJunk(again,{1,2},e)&&holds(plane,{-1,0})&&holds(plane/"junk",{-1}),"unknown rows restored as not a number");
    // a file that is not a row a ROI (an earlier version removed ROIs and left it) is left as it is
    const auto stale=read(plane/"F_weight_sq.npy");
    require(writeNpy(plane/"F_weight_sq.npy","<f4",{3,int64_t(T)},first[0]),"write a stale diagnostic");
    require(::s2p::removeRois(again,{0},e),e.c_str());
    require(read(plane/"F_weight_sq.npy")==first[0]&&read(plane/"Fneu_weight_sq.npy").size()==T&&stale.size()==2*T,"a mismatched file is not touched");
    std::puts("PASS  ROI edits move the raw extraction diagnostics' rows with their ROIs");
}

// Adaptation of the fixed-cell synthetic generator from denoise-llr commit
// 3ff54c4: same footprint, baseline, amplitude grid, spike patterns/taus,
// independent Poisson + Gaussian read noise, and five rigid fractional phases.
// Added an invertible, smoothly varying nonrigid displacement on a block grid.
// Signal is sampled in raw coordinates before generating independent noise.
struct Cell{
    int y,x;float tau,amplitude;int pattern;
    std::vector<uint32_t> pixels;std::vector<float> spikes,ca;
    double base=0,map=0,foot=0;
};
struct Movie{
    int T,H,W;size_t px;std::vector<Cell> cells;std::vector<int> owner;
    std::vector<float> base,foot,neuMap,neu,raw,mean;Masks masks;
    Movie(int t,int h,int w):T(t),H(h),W(w),px(size_t(H)*W),owner(px,-1),base(px),foot(px),neuMap(px),neu(T),raw(size_t(T)*px),mean(raw.size()){
        for(int y=0;y<H;++y)for(int x=0;x<W;++x){size_t i=size_t(y)*W+x;base[i]=float(24+6*std::sin(6.283*x/W)+4*std::cos(6.283*y/H));neuMap[i]=float(1+.3*std::sin(6.283*x/W)*std::cos(6.283*y/H));}
        const float amps[]={2,4,7,11,17,25};
        for(int y=12;y+6<H;y+=28)for(int x=12;x+6<W;x+=28){
            int i=int(cells.size());Cell c;c.y=y;c.x=x;c.tau=(i/6)%2?.5f:1.5f;c.amplitude=amps[i%6];c.pattern=(i/12)%3;
            c.spikes.assign(T,0);c.ca.assign(T,0);const int start=std::min(T-3,50+(i*83)%std::max(1,T/3));
            auto add=[&](int s){if(s>0&&s<T-2)c.spikes[s]=1;};
            if(c.pattern==0)add(start);
            else if(c.pattern==1){for(int s=start;s<T-80;s+=300){add(s);add(s+4);add(s+8);}}
            else for(int s=start;s<T-30;s+=137+i%35)add(s);
            for(int t0=0;t0<T;++t0)c.ca[t0]=(t0?c.ca[t0-1]*std::exp(-1/(30*c.tau)):0)+c.spikes[t0];
            for(int dy=-4;dy<=4;++dy)for(int dx=-4;dx<=4;++dx)if(dx*dx+dy*dy<=16){
                const size_t p=size_t(y+dy)*W+x+dx;owner[p]=i;foot[p]=float(.65+.35*std::exp(-(dx*dx+dy*dy)/8.));base[p]+=12*foot[p];
                c.pixels.push_back(uint32_t(p));c.base+=base[p];c.map+=neuMap[p];c.foot+=foot[p];
            }
            c.base/=c.pixels.size();c.map/=c.pixels.size();c.foot/=c.pixels.size();cells.push_back(std::move(c));
        }
        for(int t0=0;t0<T;++t0)neu[t0]=float(1.2*std::sin(t0*.032)+.7*std::sin(t0*.013));
        for(const auto& c:cells){
            masks.cell.push_back(c.pixels);masks.lam.emplace_back(c.pixels.size(),1.f/c.pixels.size());std::vector<uint32_t> n;
            for(int y=std::max(0,c.y-12);y<std::min(H,c.y+13);++y)for(int x=std::max(0,c.x-12);x<std::min(W,c.x+13);++x){
                const int d=(y-c.y)*(y-c.y)+(x-c.x)*(x-c.x);const size_t p=size_t(y)*W+x;
                if(d>=49&&d<=144&&owner[p]<0)n.push_back(uint32_t(p));
            }
            masks.neuropil.push_back(std::move(n));
        }
    }
    float truth(int t,size_t p,bool quiet=false)const{
        const int k=owner[p];return std::round(8*(base[p]+neu[t]*neuMap[p]+(!quiet&&k>=0?cells[k].amplitude*cells[k].ca[t]*foot[p]:0)))/8;
    }
    static int phase(int t){return (t/8)%5;}
    static bool valid(int t,int T){return t!=T/5&&t!=3*T/5;}
    motion::Result shift(int t,bool nr)const{
        motion::Result r;const float f=.125f*phase(t);
        r.rigid[0]=((t/8)&1?1:-1)*(1+f);r.rigid[1]=((t/16)&1?1:-1)*(1+f);
        if(nr){r.bx=r.by=3;r.cx={W*.15f,W*.5f,W*.85f};r.cy={H*.15f,H*.5f,H*.85f};
            for(int y=0;y<3;++y)for(int x=0;x<3;++x){
                r.dx.push_back(float(r.rigid[0])+.8f*f*float(std::sin(t*.035+x*1.5+y*.9)));
                r.dy.push_back(float(r.rigid[1])+.8f*f*float(std::cos(t*.021-x*.8+y*1.4)));
            }
        }return r;
    }
    static float blockAt(const std::vector<float>& z,const motion::Result& r,float x,float y){
        auto loc=[](const std::vector<float>& c,float p){int j=0;while(j+1<int(c.size())-1&&p>c[size_t(j+1)])++j;return std::pair<int,float>{j,std::clamp((p-c[size_t(j)])/(c[size_t(j+1)]-c[size_t(j)]),0.f,1.f)};};
        auto a=loc(r.cx,x),b=loc(r.cy,y);const int i=b.first*r.bx+a.first;
        const float u=z[size_t(i)]+a.second*(z[size_t(i+1)]-z[size_t(i)]);
        const float v=z[size_t(i+r.bx)]+a.second*(z[size_t(i+r.bx+1)]-z[size_t(i+r.bx)]);
        return u+b.second*(v-u);
    }
    float sample(const std::vector<float>& a,float x,float y)const{
        x=std::clamp(x,0.f,float(W-1));y=std::clamp(y,0.f,float(H-1));
        int x0=int(x),y0=int(y),x1=std::min(x0+1,W-1),y1=std::min(y0+1,H-1);
        float u=a[size_t(y0)*W+x0]+(x-x0)*(a[size_t(y0)*W+x1]-a[size_t(y0)*W+x0]);
        float v=a[size_t(y1)*W+x0]+(x-x0)*(a[size_t(y1)*W+x1]-a[size_t(y1)*W+x0]);return u+(y-y0)*(v-u);
    }
    void generate(bool nr,int threads){
        constexpr int levels=2400;std::vector<std::vector<float>> cdf(levels+1);
        for(int i=0;i<=levels;++i){double la=i/8.,p=std::exp(-la),s=p;auto& v=cdf[i];v.push_back(float(s));
            for(int j=1;s<1-1e-9&&j<700;++j){p*=la/j;s+=p;v.push_back(float(s));}v.back()=1;}
        motion::ThreadPool pool(threads);pool.run(T,[&](int t){
            const auto r=shift(t,nr);std::vector<float> target(px);for(size_t i=0;i<px;++i)target[i]=truth(t,i);
            std::mt19937 rng(9821+uint32_t(t)*92821u);std::uniform_real_distribution<float> un;std::normal_distribution<float> g(0,2);
            for(int y=0;y<H;++y)for(int x=0;x<W;++x){
                float qx=x-float(r.rigid[0]),qy=y-float(r.rigid[1]);
                if(nr)for(int j=0;j<4;++j){float dx=blockAt(r.dx,r,qx,qy),dy=blockAt(r.dy,r,qx,qy);qx=x-dx;qy=y-dy;}
                const float la=std::round(8*sample(target,qx,qy))/8;const int k=int(la*8);
                require(k>=0&&k<=levels,"synthetic lambda exceeds table");const auto& c=cdf[k];
                const float u=un(rng);const size_t i=size_t(t)*px+size_t(y)*W+x;
                mean[i]=la;raw[i]=float(std::lower_bound(c.begin(),c.end(),u)-c.begin())+g(rng);
            }
        });require(!pool.failed(),"synthetic generation failed");
    }
};
struct Moment{
    double x=0,xx=0,y=0,yy=0,xy=0;size_t n=0;
    void add(double a,double b=0){x+=a;xx+=a*a;y+=b;yy+=b*b;xy+=a*b;++n;}
    double mean()const{return n?x/n:0;}
    double var()const{return n?std::max(0.,xx/n-std::pow(x/n,2)):0;}
    double slope()const{return xx>x*x/n?(xy-x*y/n)/(xx-x*x/n):0;}
    double corr()const{double a=xx-x*x/n,b=yy-y*y/n;return a>0&&b>0?(xy-x*y/n)/std::sqrt(a*b):0;}
};
struct Data{std::vector<float> F,N,cleanF,cleanN;RawTraceDiagnostics d;double seconds=0;};
static Data rawData(const Movie& m,bool nr,RawExtractMode mode,int threads){
    Data a;std::string err;const auto start=Clock::now();
    auto read=[&](bool clean){return [&,clean](int t,float* out,float* var,motion::Result& r){
        if(!Movie::valid(t,m.T))return false;
        const size_t i=size_t(t)*m.px;std::copy_n((clean?m.mean:m.raw).data()+i,m.px,out);
        if(var)for(size_t p=0;p<m.px;++p)var[p]=m.mean[i+p]+4;
        r=m.shift(t,nr);return true;
    };};
    require(extractRawTraces(m.masks,m.T,m.W,m.H,1,nullptr,mode,read(false),threads,no,a.F,a.N,a.d,true,err),err.c_str());
    a.seconds=elapsed(start);RawTraceDiagnostics unused;
    require(extractRawTraces(m.masks,m.T,m.W,m.H,1,nullptr,mode,read(true),threads,no,a.cleanF,a.cleanN,unused,false,err),err.c_str());return a;
}
static Data registeredData(const Movie& m,bool nr,int threads,const RawTraceDiagnostics& diag){
    Data a;const auto start=Clock::now();
    auto read=[&](bool clean){return [&,clean](int t,float* out){
        if(!Movie::valid(t,m.T))return false;motion::applyShiftsFloat(m.W,m.H,(clean?m.mean:m.raw).data()+size_t(t)*m.px,m.shift(t,nr),out);return true;
    };};
    extractTraces(m.masks,m.T,m.px,read(false),threads,a.F,a.N);a.seconds=elapsed(start);
    extractTraces(m.masks,m.T,m.px,read(true),threads,a.cleanF,a.cleanN);a.d=diag;return a;
}
static json measure(const Movie& m,const Data& a,const char* name,bool nr,std::ofstream& per){
    Moment slopes,correlations,intercepts;size_t isolated=0,detected=0;
    struct Phase{double e=0,v=0,q=0,ne=0,nv=0;size_t n=0;};
    std::array<Phase,5> ps{};std::vector<double> errFrame(size_t(m.T),0),predFrame(size_t(m.T),0);
    for(size_t k=0;k<m.cells.size();++k){
        const auto& c=m.cells[k];Moment reg,cor;std::vector<float> signal(size_t(m.T),std::numeric_limits<float>::quiet_NaN());
        for(int t=0;t<m.T;++t)if(Movie::valid(t,m.T)){
            const size_t i=k*size_t(m.T)+t;double truth=0,b=0;
            for(auto p:c.pixels){truth+=m.truth(t,p);b+=m.truth(t,p,true);}
            truth/=c.pixels.size();b/=c.pixels.size();reg.add((truth-b)/b,(a.F[i]-b)/b);signal[size_t(t)]=float(a.F[i]-b);
            const double e=a.F[i]-a.cleanF[i],v=a.d.cellVariance[i],ne=a.N[i]-a.cleanN[i];auto& p=ps[size_t(Movie::phase(t))];
            p.e+=e*e;p.v+=v;p.q+=a.d.cellSq[i];p.ne+=ne*ne;p.nv+=a.d.neuVariance[i];++p.n;
            errFrame[size_t(t)]+=e*e/m.cells.size();predFrame[size_t(t)]+=v/m.cells.size();
        }
        slopes.add(reg.slope());const double intercept=(reg.y-reg.slope()*reg.x)/reg.n;intercepts.add(intercept);
        fillMissing(signal.data(),1,m.T);const auto sp=oasis(signal,1,m.T,c.tau,30);
        size_t nc=0,nd=0;const int gap=int(std::ceil(3*c.tau*30));
        for(int t=0;t<m.T;++t)if(Movie::valid(t,m.T)){
            cor.add(c.spikes[t],sp[t]);if(c.spikes[t]==0)continue;
            bool alone=true;for(int j=std::max(0,t-gap);j<std::min(m.T,t+gap+1);++j)if(j!=t&&c.spikes[j]>0)alone=false;
            if(alone){++nc;float peak=0;for(int j=std::max(0,t-1);j<std::min(m.T,t+2);++j)if(Movie::valid(j,m.T))peak=std::max(peak,sp[j]);nd+=peak>=.25*c.amplitude*c.foot;}
        }
        correlations.add(cor.corr());isolated+=nc;detected+=nd;
        per<<(nr?"nonrigid":"rigid")<<','<<name<<','<<k<<','<<c.tau<<','<<c.pattern<<','<<c.amplitude<<','<<reg.slope()<<','<<intercept<<','<<cor.corr()<<','<<nc<<','<<nd<<'\n';
    }
    json phases=json::array();Phase total;
    for(int i=0;i<5;++i){const auto& p=ps[size_t(i)];if(!p.n)continue;
        phases.push_back({{"fraction",i*.125},{"samples",p.n},{"measured_F_variance",p.e/p.n},{"predicted_F_variance",p.v/p.n},{"F_weight_sq",p.q/p.n},{"measured_Fneu_variance",p.ne/p.n},{"predicted_Fneu_variance",p.nv/p.n}});
        total.e+=p.e;total.v+=p.v;total.ne+=p.ne;total.nv+=p.nv;total.n+=p.n;
    }
    Moment frame,ep,pr;for(int t=0;t<m.T;++t)if(Movie::valid(t,m.T)){frame.add(errFrame[t],predFrame[t]);ep.add(errFrame[t]);pr.add(predFrame[t]);}
    return {{"condition",nr?"nonrigid":"rigid"},{"method",name},{"T",m.T},{"H",m.H},{"W",m.W},{"ROIs",m.cells.size()},
        {"slope",slopes.mean()},{"intercept",intercepts.mean()},{"oasis_r",correlations.mean()},{"isolated",isolated},{"detected",detected},{"recall",isolated?double(detected)/isolated:0},
        {"measured_F_variance",total.e/total.n},{"predicted_F_variance",total.v/total.n},{"measured_Fneu_variance",total.ne/total.n},{"predicted_Fneu_variance",total.nv/total.n},
        {"frame_measured_cv",std::sqrt(ep.var())/ep.mean()},{"frame_predicted_cv",std::sqrt(pr.var())/pr.mean()},{"frame_variance_r",frame.corr()},{"extract_s",a.seconds},{"phases",phases}};
}
static void benchmark(const fs::path& out,int W,int T,int threads){
    require(W>=64&&T>=300,"benchmark dimensions too small");fs::create_directories(out);
    Movie movie(T,W,W);std::ofstream per(out/"per_roi.csv");per<<"condition,method,roi,tau,pattern,amplitude,slope,intercept,oasis_r,isolated,detected\n";json results=json::array();
    for(bool nr:{false,true}){
        std::printf("generate %s %d x %d x %d, %zu cells\n",nr?"nonrigid":"rigid",T,W,W,movie.cells.size());std::fflush(stdout);
        const auto start=Clock::now();movie.generate(nr,threads);double gen=elapsed(start);
        auto adj=rawData(movie,nr,RawExtractMode::Adjoint,threads);
        auto reg=registeredData(movie,nr,threads,adj.d);
        double maxF=0,maxN=0,ss=0;size_t n=0;
        for(size_t i=0;i<adj.F.size();++i)if(std::isfinite(adj.F[i])&&std::isfinite(reg.F[i])){
            double d=double(adj.F[i])-reg.F[i];maxF=std::max(maxF,std::abs(d));maxN=std::max(maxN,std::abs(double(adj.N[i])-reg.N[i]));ss+=d*d;++n;
        }
        auto jj=measure(movie,reg,"registered",nr,per);jj["generation_s"]=gen;results.push_back(jj);
        jj=measure(movie,adj,"adjoint",nr,per);jj["registered_max_F_difference"]=maxF;jj["registered_max_Fneu_difference"]=maxN;jj["registered_rms_F_difference"]=std::sqrt(ss/n);results.push_back(jj);
        auto nearest=rawData(movie,nr,RawExtractMode::Nearest,threads);results.push_back(measure(movie,nearest,"nearest",nr,per));
        std::ofstream(out/"synthetic.json")<<results.dump(2)<<'\n';
        for(size_t k=results.size()-3;k<results.size();++k)std::printf("%s %s F variance %.4f predicted %.4f slope %.4f recall %.4f OASIS %.4f\n",results[k]["condition"].get<std::string>().c_str(),results[k]["method"].get<std::string>().c_str(),results[k]["measured_F_variance"].get<double>(),results[k]["predicted_F_variance"].get<double>(),results[k]["slope"].get<double>(),results[k]["recall"].get<double>(),results[k]["oasis_r"].get<double>());
        std::fflush(stdout);
    }
}
int main(int argc,char** argv){
    try{
        if(argc>=3&&std::string(argv[1])=="--benchmark"){benchmark(fs::u8path(argv[2]),argc>3?std::stoi(argv[3]):192,argc>4?std::stoi(argv[4]):2200,argc>5?std::stoi(argv[5]):4);return 0;}
        testWeights();testComposition();testWhiteNoise();testPipeline();testRoiEdit();return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
}
