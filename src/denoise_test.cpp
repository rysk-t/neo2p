// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
#include "denoise_llr_json.h"
#include "extract.h"
#include "motion_correct.h"
#include "npy.h"
#include "scan_correct.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

using namespace neo2p::denoise;
namespace fs=std::filesystem;
using nlohmann::json;

namespace {
void require(bool ok,const char* s) {if(!ok) throw std::runtime_error(s);}
std::vector<float> process(const std::vector<float>& in,int T,int H,int W,const std::vector<uint8_t>& mask,const Options& o,Diagnostics& d) {
    std::vector<float> out(in.size()); const size_t px=size_t(H)*W; std::string err; int next=0;
    const bool ok=run(T,H,W,[&](int t,float* p){std::copy_n(in.data()+size_t(t)*px,px,p);return true;},
        [&](int t,const float* p){require(t==next++,"write order");std::copy_n(p,px,out.data()+size_t(t)*px);return true;},mask,o,d,err);
    if(!ok) throw std::runtime_error(err);
    require(next==T,"incomplete output"); return out;
}
double correlation(const std::vector<float>& a,const std::vector<float>& b) {
    double ma=0,mb=0,aa=0,bb=0,ab=0;
    for(size_t i=0;i<a.size();++i) {ma+=a[i];mb+=b[i];aa+=double(a[i])*a[i];bb+=double(b[i])*b[i];ab+=double(a[i])*b[i];}
    const double n=a.size(); aa-=ma*ma/n;bb-=mb*mb/n;ab-=ma*mb/n;return aa>0&&bb>0?ab/std::sqrt(aa*bb):0;
}
double maxDiff(const std::vector<float>& a,const std::vector<float>& b) {
    double m=0; for(size_t i=0;i<a.size();++i) if(std::isfinite(a[i])&&std::isfinite(b[i])) m=std::max(m,std::abs(double(a[i])-b[i])); return m;
}
void unitTests() {
    Options o;o.threads=2;o.patch=8;o.chunk=150;o.overlap=30;o.noisePairs=96;
    Diagnostics d;
    {
        const int T=181,H=13,W=17; const size_t px=size_t(H)*W;
        std::vector<float> in(px*T);
        for(int t=0;t<T;++t) for(size_t p=0;p<px;++p) in[size_t(t)*px+p]=float(int(p%17)-7);
        for(auto method:{Method::None,Method::Wiener,Method::MpHard,Method::Optimal}) {
            o.method=method; const auto out=process(in,T,H,W,{},o,d);
            require(maxDiff(in,out)<1e-5,"static image / baseline preservation");
        }
    }
    const int T=360,H=16,W=16; const size_t px=size_t(H)*W;
    std::mt19937 gen(6723);
    // A specified Box-Muller transform rather than the implementation-defined
    // normal_distribution sequence (MSVC/MinGW gave different noisy peak times).
    auto norm=[](std::mt19937& rng){
        const double u=(double(rng())+.5)/4294967296.0;
        const double v=(double(rng())+.5)/4294967296.0;
        return float(std::sqrt(-2*std::log(u))*std::cos(6.2831853071795864769*v));
    };
    std::vector<float> noise(px*T),colored(px*T),alternating(px*T),signal(px*T),truth(T),spikes(T);
    for(float& v:noise) v=norm(gen);
    {
        std::vector<float> intermittent(px*T);
        for(float& v:intermittent) v=(double(gen())+.5)/4294967296.0<.2?norm(gen)*std::sqrt(5.f):0;
        o.method=Method::None;
        process(intermittent,T,H,W,{},o,d);
        std::printf("intermittent counts: zero MAD %llu/%zu, scaled variance p99 %.3f\n",
            static_cast<unsigned long long>(d.zeroMadPixels),px,d.scaledVarianceP99);
        require(d.zeroMadPixels>px/2&&d.scaledVarianceP99<3.5,"zero MAD fallback must estimate variance instead of magnify rare counts");
    }
    for(int t=0;t<T;++t) for(int y=0;y<H;++y) for(int x=0;x<W;++x) {
        const size_t k=size_t(t)*px+y*W+x;
        colored[k]=(noise[k]+.7f*noise[size_t(t)*px+y*W+(x+W-1)%W])/std::sqrt(1.49f);
        const int nx=(x+((y&1)?1:W-1))%W;
        alternating[k]=(noise[k]+((y&1)?-.7f:.7f)*noise[size_t(t)*px+y*W+nx])/std::sqrt(1.49f);
    }
    for(int t=0;t<T;++t) {
        spikes[t]=(t==79||t==205)?3.f:0.f;
        truth[t]=(t?truth[t-1]*std::exp(-1.f/15):0)+spikes[t];
        for(int y=0;y<H;++y) for(int x=0;x<W;++x) {
            const size_t k=size_t(t)*px+y*W+x;
            signal[k]=noise[k]+20+((y-8)*(y-8)+(x-8)*(x-8)<=16?truth[t]:0);
        }
    }
    for(auto method:{Method::MpHard,Method::Optimal}) {
        o.method=method;
        for(const auto* a:{&noise,&colored}) {
            process(*a,T,H,W,{},o,d);
            std::printf("%s noise: rank %.3f white diff var %.3f lag-x %.3f residual var %.3f\n",name(method),d.rankMean,d.whitenedDifferences.variance,d.whitenedDifferences.x,d.whitenedResidual.variance);
            require(d.rankMean<3,"pure noise retained too many components");
            if(a==&noise) require(d.rankMin==0,"pure noise never selected zero rank");
            require(d.whitenedDifferences.variance>.65&&d.whitenedDifferences.variance<1.4,"white difference variance");
            require(d.whitenedResidual.variance>.5&&d.whitenedResidual.variance<1.5,"white residual variance");
            require(std::abs(d.whitenedDifferences.x)<.12,"stationary whitening did not remove x covariance");
        }
        process(alternating,T,H,W,{},o,d);
        std::printf("%s parity: white diff even %.3f odd %.3f pooled %.3f\n",name(method),d.whitenedDifferences.xEven,d.whitenedDifferences.xOdd,d.whitenedDifferences.x);
        require(d.whitenedDifferences.xEven>.25&&d.whitenedDifferences.xOdd<-.25&&std::abs(d.whitenedDifferences.x)<.12,
                "pooled PSD must expose remaining parity-dependent covariance");
        o.patch=16;o.chunk=200;o.overlap=40;
        const auto out=process(signal,T,H,W,{},o,d);
        {
            Diagnostics external;std::string err;uint64_t changed=0;int frames=0;
            require(compare(T,H,W,[&](int t,float* p){std::copy_n(signal.data()+size_t(t)*px,px,p);return true;},
                [&](int t,float* p){std::copy_n(out.data()+size_t(t)*px,px,p);return true;},{},o,external,changed,
                [&](int,const float*,const float*){++frames;},err),"external residual scoring failed");
            require(changed==0&&frames==T&&external.sigma==d.sigma&&external.psd==d.psd&&
                    external.whitenedResidual.variance==d.whitenedResidual.variance&&external.whitenedResidual.time==d.whitenedResidual.time,
                    "external residual metrics differ from denoising diagnostics");
        }
        std::vector<float> trace(T); int count=0;
        for(int t=0;t<T;++t) {
            count=0; for(int y=0;y<H;++y) for(int x=0;x<W;++x) if((y-8)*(y-8)+(x-8)*(x-8)<=16) {trace[t]+=out[size_t(t)*px+y*W+x]-20;++count;}
            trace[t]/=count;
        }
        auto sp=neo2p::oasis(trace,1,T,.5,30);
        const double peak=trace[79]/truth[79],c=correlation(truth,trace),sc=correlation(spikes,sp);
        std::printf("%s spike: peak ratio %.3f trace r %.3f spike r %.3f residual t %.3f\n",name(method),peak,c,sc,d.whitenedResidual.time);
        require(peak>.65&&peak<1.35&&c>.90&&sc>.6,"single spike preservation");
        require(std::max_element(trace.begin()+76,trace.begin()+84)-trace.begin()==79,"onset peak lag");
        require(std::abs(d.whitenedResidual.time)<.05,"residual temporal correlation");
        o.patch=8;o.chunk=150;o.overlap=30;
        o.threads=1; const auto serial=process(signal,T,H,W,{},o,d);
        o.threads=8; const auto parallel=process(signal,T,H,W,{},o,d);
        require(serial==parallel,"thread-count determinism");
        // Compare FP32 BLAS / eigensolver and portable double reference. Use a strongly separated spectrum.
        Options p=o;p.patch=4;p.chunk=90;p.overlap=18;p.threads=1;
        const auto fast=process(signal,T,H,W,{},p,d); p.ownOnly=true; const auto ref=process(signal,T,H,W,{},p,d);
        std::printf("%s precision max difference %.6g\n",name(method),maxDiff(fast,ref));
        require(maxDiff(fast,ref)<.025,"FP32 versus double reference");
        std::vector<uint8_t> mask(T,1);mask[40]=mask[149]=mask[150]=0;
        auto a=signal,b=signal;
        for(int t:{40,149,150}) {std::fill_n(a.data()+size_t(t)*px,px,-999.f);std::fill_n(b.data()+size_t(t)*px,px,std::numeric_limits<float>::quiet_NaN());}
        const auto fa=process(a,T,H,W,mask,o,d),fb=process(b,T,H,W,mask,o,d);
        for(int t=0;t<T;++t) for(size_t i=0;i<px;++i) {
            const size_t k=size_t(t)*px+i;
            require(mask[t]?fa[k]==fb[k]:(fa[k]==-999&&std::isnan(fb[k])),"filled frame affected fit or was changed");
        }
        Diagnostics external;std::string error;uint64_t changed=0;int frames=0;
        require(compare(T,H,W,[&](int t,float* p){std::copy_n(a.data()+size_t(t)*px,px,p);return true;},
            [&](int t,float* p){std::copy_n(fb.data()+size_t(t)*px,px,p);return true;},mask,o,external,changed,
            [&](int t,const float*,const float*){require(mask[t]!=0,"invalid frame was scored");++frames;},error),"filled compare failed");
        require(changed==3&&frames==T-3,"external filled changes not diagnosed");
    }
    // Time Gram branch, including removal of the known zero mode from the centred spectrum.
    o.method=Method::Optimal;o.patch=16;o.chunk=12;o.overlap=3;
    std::vector<float> small(signal.begin(),signal.begin()+17*px);
    auto shortResult=process(small,17,H,W,{},o,d);
    require(std::all_of(shortResult.begin(),shortResult.end(),[](float v){return std::isfinite(v);}),"short chunk nonfinite");
    std::vector<uint8_t> isolated(17);isolated[2]=isolated[6]=1;
    require(process(small,17,H,W,isolated,o,d)==small&&d.pairs==0,"no valid pairs should copy");
    // The same missing-frame rule also holds for the spatial Wiener baseline.
    o.method=Method::Wiener;o.chunk=150;o.overlap=30;
    std::vector<uint8_t> mask(T,1);mask[80]=0;
    auto a=signal,b=signal;std::fill_n(a.data()+80*px,px,-999.f);std::fill_n(b.data()+80*px,px,std::numeric_limits<float>::quiet_NaN());
    const auto wa=process(a,T,H,W,mask,o,d),wb=process(b,T,H,W,mask,o,d);
    for(int t=0;t<T;++t)for(size_t p=0;p<px;++p)require(mask[t]?wa[size_t(t)*px+p]==wb[size_t(t)*px+p]:std::isnan(wb[size_t(t)*px+p]),"Wiener missing frame affected fit");
    o.method=Method::None;require(process(signal,T,H,W,{},o,d)==signal,"none must copy every frame exactly");
    // Alternative whitening models: stationary parity, and five frame-specific
    // bilinear kernels. The ordinary external score stays the pooled model.
    o=Options{};o.method=Method::Optimal;o.patch=8;o.chunk=160;o.overlap=32;o.threads=2;o.noisePairs=96;
    o.whitening=Whitening::Parity;
    const auto parityResult=process(alternating,T,H,W,{},o,d);
    std::printf("parity adaptive white diff even %.3f odd %.3f var %.3f\n",d.adaptiveDifferences.xEven,d.adaptiveDifferences.xOdd,d.adaptiveDifferences.variance);
    require(std::abs(d.adaptiveDifferences.xEven)<.2&&std::abs(d.adaptiveDifferences.xOdd)<.2,"parity-specific PSD did not remove alternating correlation");
    {Options own=o;own.ownOnly=true;own.threads=1;const auto p=process(alternating,T,H,W,{},own,d);require(std::all_of(p.begin(),p.end(),[](float v){return std::isfinite(v);})&&maxDiff(parityResult,p)<.03,"parity portable FFT/eigen precision");}
    std::vector<float> motionNoise(px*T),staticImage(px*T);o.motion.resize(T);
    for(int t=0;t<T;++t) {
        const float f=.125f*((t/8)%5);o.motion[t]={f,f};
        for(int y=0;y<H;++y)for(int x=0;x<W;++x){
            const size_t k=size_t(t)*px+y*W+x;const float* p=noise.data()+size_t(t)*px;
            const int yy=(y+1)%H,xx=(x+1)%W;
            motionNoise[k]=(1-f)*((1-f)*p[y*W+x]+f*p[y*W+xx])+f*((1-f)*p[yy*W+x]+f*p[yy*W+xx]);
            staticImage[k]=float(17+x-y);
        }
    }
    for(auto mode:{Whitening::MotionAnalytic,Whitening::MotionGrouped,Whitening::PatchAnalytic,Whitening::PatchGrouped}) {
        o.whitening=mode;o.threads=2;o.motionAt=[shifts=o.motion](int t,float,float){return shifts[t];};
        const auto corrected=process(motionNoise,T,H,W,{},o,d);
        std::printf("%s adaptive white diff var %.3f x %.3f, rank %.3f, supported %llu fallback %llu\n",name(mode),d.adaptiveDifferences.variance,d.adaptiveDifferences.x,d.rankMean,
            static_cast<unsigned long long>(d.supportedGroups),static_cast<unsigned long long>(d.fallbackFrames));
        require(d.adaptiveDifferences.variance>.6&&d.adaptiveDifferences.variance<1.5,"adaptive noise variance");
        require(std::abs(d.adaptiveDifferences.x)<.25,"adaptive noise x correlation");
        require(std::all_of(corrected.begin(),corrected.end(),[](float v){return std::isfinite(v);}),"adaptive output nonfinite");
        if(mode==Whitening::MotionGrouped||mode==Whitening::PatchGrouped)require(d.supportedGroups>0&&d.groupedFrames>0,"no empirical motion groups used");
        {Options own=o;own.ownOnly=true;own.threads=1;const auto p=process(motionNoise,T,H,W,{},own,d);require(std::all_of(p.begin(),p.end(),[](float v){return std::isfinite(v);})&&maxDiff(corrected,p)<.03,"motion portable FFT/eigen precision");}
        require(maxDiff(staticImage,process(staticImage,T,H,W,{},o,d))<1e-5,"adaptive constant baseline preservation");
        o.threads=1;const auto serial=process(a,T,H,W,mask,o,d);o.threads=3;
        const auto savedShift=o.motion[80];o.motion[80]={std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::quiet_NaN()};
        o.motionAt=[shifts=o.motion](int t,float,float){return shifts[t];};
        const auto parallel=process(b,T,H,W,mask,o,d);o.motion[80]=savedShift;
        for(int t=0;t<T;++t)for(size_t p=0;p<px;++p)require(mask[t]?serial[size_t(t)*px+p]==parallel[size_t(t)*px+p]:std::isnan(parallel[size_t(t)*px+p]),"adaptive thread determinism or filled isolation");
    }
    o.whitening=Whitening::PatchAnalytic;o.motionAt={};
    const auto uniformPatch=process(motionNoise,T,H,W,{},o,d);
    o.motionAt=[shifts=o.motion,H,W](int t,float y,float x){return ShiftYX{shifts[t][0]*(.5f+.5f*y/(H-1)),shifts[t][1]*(.5f+.5f*x/(W-1))};};
    const auto varyingPatch=process(motionNoise,T,H,W,{},o,d);
    require(maxDiff(uniformPatch,varyingPatch)>1e-4,"patch centre field not used");
    std::puts("All denoise tests passed");
}

// Benchmark fixture: known sparse/burst/isolated events, two decay constants, and a weak
// smooth neuropil signal. Poisson means are quantised to one eighth photon; inverse-CDF
// tables make full-sized movies possible without external Python libraries.
struct Cell {
    int y,x; float tau, amplitude; int pattern;
    std::vector<size_t> pixels;
    std::vector<float> spikes,ca;
    float baseline=0;
};
// Independent approximate physical forward model for the optional scan/warp case.
// Piecewise-constant rate per sample, integrated first-order analog response, and
// the opposite fractional phase shift on the two directions. The inverse is the
// existing scan_correct implementation, not a hand-inverted copy of this model.
void scanForward(const neo2p::scan::ScanGeometry& g,int d,const float* in,float* out,double tau,double delay) {
    const int sign=d?-1:1,W=g.width;
    double state=in[d?W-1:0];
    for(int k=0;k<W;++k) {
        const int x=d?W-1-k:k;
        const double xf=std::clamp(x-sign*delay/g.dwell[d][x],0.,double(W-1));
        const int a=int(xf),b=std::min(a+1,W-1);
        const double rate=in[a]+(in[b]-in[a])*(xf-a),dt=g.dwell[d][x];
        const double decay=std::exp(-dt/tau),box=tau/dt*(1-decay);
        out[x]=float(box*state+(1-box)*rate); state=decay*state+(1-decay)*rate;
    }
}
void warp(const float* src,float* dst,int H,int W,double dy,double dx) {
    for(int y=0;y<H;++y) for(int x=0;x<W;++x) {
        const double yy=std::clamp(y+dy,0.,double(H-1)),xx=std::clamp(x+dx,0.,double(W-1));
        const int y0=int(yy),x0=int(xx),y1=std::min(y0+1,H-1),x1=std::min(x0+1,W-1);
        const double a=src[size_t(y0)*W+x0]+(src[size_t(y0)*W+x1]-src[size_t(y0)*W+x0])*(xx-x0);
        const double b=src[size_t(y1)*W+x0]+(src[size_t(y1)*W+x1]-src[size_t(y1)*W+x0])*(xx-x0);
        dst[size_t(y)*W+x]=float(a+(b-a)*(yy-y0));
    }
}
int motionPhase(int t) {return (t/8)%5;}
double motionFraction(int t) {return .125*motionPhase(t);}
double motionX(int t) {return ((t/8)&1?1:-1)*motionFraction(t);}
double motionY(int t) {return ((t/16)&1?1:-1)*motionFraction(t);}
json analyticalScanCovariance(int H,int W) {
    const auto g=neo2p::scan::ScanGeometry::sinusoidal(W,H,H,.7);
    neo2p::scan::ScanEstimate e;e.apply=true;e.tau=.8;e.delay=.35;
    const neo2p::scan::ScanCorrection correction(g,e);
    json j=json::array();
    for(int d=0;d<2;++d) {
        std::vector<float> impulse(W),prior(W),after(W);
        double xx=0,yy=0,xy=0,ax=0,ay=0,axy=0;
        const int center=W/2;
        for(int i=0;i<W;++i) {
            impulse[i]=1;scanForward(g,d,impulse.data(),prior.data(),e.tau,e.delay);
            correction.row(d,prior.data(),after.data());impulse[i]=0;
            xx+=prior[center]*prior[center];yy+=prior[center+1]*prior[center+1];xy+=prior[center]*prior[center+1];
            ax+=after[center]*after[center];ay+=after[center+1]*after[center+1];axy+=after[center]*after[center+1];
        }
        j.push_back({{"direction",d},{"C_var",xx},{"C_lag_x",xy/std::sqrt(xx*yy)},
            {"GCGt_var",ax},{"GCGt_lag_x",axy/std::sqrt(ax*ay)}});
    }
    return {{"description","center of row, homogeneous independent unit innovations, before fractional motion warp; diagnostic only"},{"directions",j}};
}
struct Movie {
    int T,H,W; size_t px;
    std::vector<Cell> cells;
    std::vector<int> owner;
    std::vector<float> base,foot,neuMap,neu,raw;
    Movie(int t,int h,int w):T(t),H(h),W(w),px(size_t(h)*w),owner(px,-1),base(px),foot(px),neuMap(px),neu(T),raw(size_t(T)*px) {
        for(int y=0;y<H;++y) for(int x=0;x<W;++x) {
            const size_t i=size_t(y)*W+x; base[i]=float(24+6*std::sin(6.283*x/W)+4*std::cos(6.283*y/H));
            neuMap[i]=float(1+.3*std::sin(6.283*x/W)*std::cos(6.283*y/H));
        }
        const float amps[]={2,4,7,11,17,25};
        for(int y=12;y+6<H;y+=28) for(int x=12;x+6<W;x+=28) {
            const int i=int(cells.size()); Cell c; c.y=y;c.x=x;c.tau=(i/6)%2?.5f:1.5f;c.amplitude=amps[i%6];c.pattern=(i/12)%3;
            c.spikes.assign(T,0);c.ca.assign(T,0);
            const int start=std::min(T-3,50+(i*83)%std::max(1,T/3));
            auto add=[&](int s){if(s>0&&s<T-2)c.spikes[s]=1;};
            if(c.pattern==0) add(start);
            else if(c.pattern==1) {for(int s=start;s<T-80;s+=300) {add(s);add(s+4);add(s+8);}}
            else {for(int s=start;s<T-30;s+=137+i%35) add(s);}
            for(int t=0;t<T;++t)c.ca[t]=(t?c.ca[t-1]*std::exp(-1/(30*c.tau)):0)+c.spikes[t];
            for(int dy=-4;dy<=4;++dy) for(int dx=-4;dx<=4;++dx) if(dx*dx+dy*dy<=16) {
                const size_t p=size_t(y+dy)*W+x+dx; owner[p]=i; foot[p]=float(.65+.35*std::exp(-(dx*dx+dy*dy)/8.));base[p]+=12*foot[p];
                c.pixels.push_back(p);c.baseline+=base[p];
            }
            c.baseline/=float(c.pixels.size());cells.push_back(std::move(c));
        }
        for(int t=0;t<T;++t)neu[t]=float(1.2*std::sin(t*.032)+.7*std::sin(t*.013));
    }
    float truth(int t,size_t p) const {
        const int k=owner[p]; return std::round(8*(base[p]+neu[t]*neuMap[p]+(k>=0?cells[k].amplitude*cells[k].ca[t]*foot[p]:0)))/8;
    }
    // Signal sampling is displaced before generating independent photon and read
    // noise. Only the correction's one bilinear resampling correlates that noise.
    void motionMean(int t,std::vector<float>& moved) const {
        std::vector<float> target(px);moved.resize(px);
        for(size_t p=0;p<px;++p)target[p]=truth(t,p);
        warp(target.data(),moved.data(),H,W,motionY(t),motionX(t));
        for(float& v:moved)v=std::round(8*v)/8;
    }
    void motionClean(int t,std::vector<float>& clean) const {
        std::vector<float> moved;motionMean(t,moved);clean.resize(px);
        warp(moved.data(),clean.data(),H,W,-motionY(t),-motionX(t));
    }
    void generate(int condition,int threads) {
        // Largest possible lambda > all generated means, with an adaptive tail bound.
        constexpr int levels=1600;
        std::vector<std::vector<float>> cdf(levels+1);
        for(int i=0;i<=levels;++i) {
            const double lam=i/8.;double prob=std::exp(-lam),sum=prob;auto& v=cdf[i];v.push_back(float(sum));
            for(int k=1;sum<1-1e-9&&k<500;++k) {prob*=lam/k;sum+=prob;v.push_back(float(sum));}
            v.back()=1;
        }
        neo2p::core::motion::ThreadPool pool(threads);
        const auto geometry=neo2p::scan::ScanGeometry::sinusoidal(W,H,H,.7);
        neo2p::scan::ScanEstimate e;e.apply=condition==2;e.tau=.8;e.delay=.35;
        const neo2p::scan::ScanCorrection correction(geometry,e);
        pool.run(T,[&](int t){
            std::mt19937 rng(9821+uint32_t(t)*92821u);std::uniform_real_distribution<float> un;std::normal_distribution<float> gauss(0,2);
            std::vector<float> n(px),mean(px);
            if(condition==3)motionMean(t,mean);
            for(size_t p=0;p<px;++p) {
                if(condition!=3)mean[p]=truth(t,p);int k=int(mean[p]*8);require(k>=0&&k<=levels,"synthetic Poisson table exceeded");
                const auto& c=cdf[k];const float u=un(rng);n[p]=float(std::lower_bound(c.begin(),c.end(),u)-c.begin())-mean[p]+gauss(rng);
            }
            for(int y=0;y<H;++y) for(int x=0;x<W;++x) {
                const size_t p=size_t(y)*W+x;float v=n[p];
                if(condition==1) {
                    // Reverse one-sided scan direction and sign every row. Reversal alone of stationary
                    // white-noise convolution has identical autocovariance; the opposite lobe creates
                    // real parity-dependent covariance. x-dependent strength mimics dwell/warp variation.
                    const int dir=(y&1)?1:-1,xx=std::clamp(x+dir,0,W-1);
                    const float a=(.35f+.35f*x/W)*((y&1)?-1:1);
                    const float b=.15f;
                    v=(v+a*n[size_t(y)*W+xx]+b*n[size_t(std::max(0,y-1))*W+xx])/std::sqrt(1+a*a+b*b);
                }
                raw[size_t(t)*px+p]=mean[p]+v;
            }
            if(condition==2) {
                float* frame=raw.data()+size_t(t)*px;
                const double dy=.25*std::sin(.13*t),dx=.35*std::sin(.07*t);
                std::vector<float> moved(px),response(px),corrected(px);
                warp(frame,moved.data(),H,W,dy,dx);
                for(int y=0;y<H;++y)scanForward(geometry,geometry.direction(t,y),moved.data()+size_t(y)*W,response.data()+size_t(y)*W,e.tau,e.delay);
                correction.frame(t,response.data(),corrected.data());
                warp(corrected.data(),frame,H,W,-dy,-dx);
            } else if(condition==3) {
                float* frame=raw.data()+size_t(t)*px;const std::vector<float> moved(frame,frame+px);
                warp(moved.data(),frame,H,W,-motionY(t),-motionX(t));
            }
        });
    }
};

struct Sum {double x=0,xx=0;uint64_t n=0;void add(double a){x+=a;xx+=a*a;++n;}double var()const{return n?std::max(0.,xx/n-(x/n)*(x/n)):0;}double mean()const{return n?x/n:0;}};
struct Regress {double x=0,y=0,xx=0,xy=0;int n=0;void add(double a,double b){x+=a;y+=b;xx+=a*a;xy+=a*b;++n;}
    double slope()const{return xx>x*x/n?(xy-x*y/n)/(xx-x*x/n):0;}double intercept()const{return n?(y-slope()*x)/n:0;}};

const char* conditionName(int mode) {return mode==3?"motion-only":mode==2?"scan-warp":mode==1?"alternating":"independent";}
std::vector<uint8_t> benchmarkValid(int T) {
    std::vector<uint8_t> valid(T,1);if(T>700)valid[199]=valid[699]=0;return valid;
}
struct ScoreCell {
    float tau=0,amplitude=0,baseline=0;int pattern=0;
    double fp=0,neu=0;
    std::vector<size_t> pixels;
    std::vector<float> spikes,ca;
};
struct Reference {
    int T=0,H=0,W=0;std::string condition;
    std::vector<uint8_t> valid;std::vector<float> neu;
    std::vector<ScoreCell> cells;
    Reference()=default;
    Reference(const Movie& m,int mode):T(m.T),H(m.H),W(m.W),condition(conditionName(mode)),valid(benchmarkValid(m.T)),neu(m.neu) {
        for(const auto& c:m.cells) {
            ScoreCell s;s.tau=c.tau;s.amplitude=c.amplitude;s.baseline=c.baseline;s.pattern=c.pattern;
            s.pixels=c.pixels;s.spikes=c.spikes;s.ca=c.ca;
            for(size_t p:c.pixels){s.fp+=m.foot[p];s.neu+=m.neuMap[p];}
            s.fp/=c.pixels.size();s.neu/=c.pixels.size();cells.push_back(std::move(s));
        }
    }
};

// Shared scorer: both the original in-memory benchmark and an independently
// stored candidate go through this exact code. The reference movie is passed
// explicitly, rather than regenerated when scoring an external result.
struct Scorer {
    const Reference& ref;size_t px,nc;
    double errorSq=0;uint64_t n=0;Sum actR,quietR,actE,quietE;
    std::vector<std::vector<float>> inTrace,trueTrace,trace;
    Scorer(const Reference& r):ref(r),px(size_t(r.H)*r.W),nc(r.cells.size()),inTrace(nc,std::vector<float>(r.T)),trueTrace(inTrace),trace(inTrace) {}
    void add(int t,const float* raw,const float* truth,const float* out) {
        if(!ref.valid[t])return;
        for(size_t i=0;i<px;++i){const double delta=out[i]-truth[i];errorSq+=delta*delta;++n;}
        for(size_t k=0;k<nc;++k) {
            const auto& c=ref.cells[k];double a=0,b=0,f=0;
            for(size_t i:c.pixels) {
                a+=raw[i];b+=truth[i];f+=out[i];const double r=raw[i]-out[i],e=out[i]-truth[i];
                if(c.ca[t]>=.5f){actR.add(r);actE.add(e);}else if(c.ca[t]<.05f){quietR.add(r);quietE.add(e);}
            }
            inTrace[k][t]=float(a/c.pixels.size());trueTrace[k][t]=float(b/c.pixels.size());trace[k][t]=float(f/c.pixels.size());
        }
    }
    static void headers(std::ostream& csv,std::ostream& roi) {
        csv<<"condition,method,patch,rmse,slope_mean,intercept_mean,mean_abs_lag,isolated_recall,oasis_r,active_residual_var,quiet_residual_var,active_error_var,quiet_error_var,rank,white_diff_x_even,white_diff_x_odd,white_residual_var,white_residual_x,white_residual_x_even,white_residual_x_odd,white_residual_t,sure\n";
        roi<<"condition,method,patch,roi,tau,pattern,pixel_peak_snr,roi_peak_snr_in,slope,intercept,lag,isolated,detected,oasis_r,peak_ratio\n";
    }
    json finish(const Diagnostics& d,const Options& o,const std::string& label,std::ostream& csv,std::ostream& roi,bool external=false) const {
        const int T=ref.T;const std::string& condition=ref.condition;
        require(n>0&&nc>0,"no valid samples or ROIs");
        Sum slope,intercept,absLag,spr;int isolated=0,detected=0;
        for(size_t k=0;k<nc;++k) {
            const auto& c=ref.cells[k];Regress fit;Sum inputQuiet;
            std::vector<float> activity(T),target(T),deriv(T),refDeriv(T);
            for(int t=0;t<T;++t) if(ref.valid[t]) {
                fit.add((trueTrace[k][t]-c.baseline)/c.baseline,(trace[k][t]-c.baseline)/c.baseline);
                if(c.ca[t]<.05f)inputQuiet.add(inTrace[k][t]-trueTrace[k][t]);
                // Same known baseline/neuropil and missing-frame convention as Stage 1.
                activity[t]=float(trace[k][t]-c.baseline-c.neu*ref.neu[t]);target[t]=float(c.amplitude*c.fp*c.ca[t]);
            }
            for(int t=1;t<T;++t)if(!ref.valid[t]){activity[t]=activity[t-1];target[t]=target[t-1];}
            for(int t=1;t<T;++t)if(ref.valid[t]&&ref.valid[t-1]){deriv[t]=activity[t]-activity[t-1];refDeriv[t]=target[t]-target[t-1];}
            int lag=0;double best=-1e300;
            for(int l=-5;l<=5;++l){double v=0;for(int t=6;t<T-6;++t)v+=double(refDeriv[t])*deriv[t+l];if(v>best){best=v;lag=l;}}
            auto sp=neo2p::oasis(activity,1,T,c.tau,30);
            const double r=correlation(sp,c.spikes),ss=fit.slope(),ii=fit.intercept();
            int ni=0,nd=0;Sum peak;
            for(int t=2;t<T-2;++t)if(c.spikes[t]&&ref.valid[t]) {
                bool solo=true;const int gap=int(3*c.tau*30);
                for(int j=std::max(0,t-gap);j<=std::min(T-1,t+gap);++j)if(j!=t&&c.spikes[j])solo=false;
                if(!solo)continue;++ni;
                if(*std::max_element(sp.begin()+t-1,sp.begin()+t+2)>.25*c.amplitude*c.fp)++nd;
                peak.add(activity[t]/(c.amplitude*c.fp));
            }
            isolated+=ni;detected+=nd;slope.add(ss);intercept.add(ii);absLag.add(std::abs(lag));spr.add(r);
            roi<<condition<<','<<label<<','<<o.patch<<','<<k<<','<<c.tau<<','<<c.pattern<<','<<c.amplitude*c.fp/std::sqrt(c.baseline+4)<<','<<c.amplitude*c.fp/std::max(1e-8,std::sqrt(inputQuiet.var()))<<','<<ss<<','<<ii<<','<<lag<<','<<ni<<','<<nd<<','<<r<<','<<peak.mean()<<'\n';
        }
        const double rmse=std::sqrt(errorSq/n),recall=isolated?double(detected)/isolated:0;
        auto j=diagnosticsJson(d,o);j["method"]=label;j["condition"]=condition;j["rmse"]=rmse;j["slope_mean"]=slope.mean();j["intercept_mean"]=intercept.mean();j["mean_abs_lag"]=absLag.mean();j["isolated_recall"]=recall;j["isolated_count"]=isolated;j["oasis_r"]=spr.mean();j["active_residual_var"]=actR.var();j["quiet_residual_var"]=quietR.var();j["active_error_var"]=actE.var();j["quiet_error_var"]=quietE.var();
        // Rank and SURE depend on the estimator's internal singular values and
        // cannot be inferred from a movie; empty CSV cells and null JSON for external scores.
        csv<<condition<<','<<label<<','<<o.patch<<','<<rmse<<','<<slope.mean()<<','<<intercept.mean()<<','<<absLag.mean()<<','<<recall<<','<<spr.mean()<<','<<actR.var()<<','<<quietR.var()<<','<<actE.var()<<','<<quietE.var()<<',';
        if(!external)csv<<d.rankMean;
        csv<<','<<d.whitenedDifferences.xEven<<','<<d.whitenedDifferences.xOdd<<','<<d.whitenedResidual.variance<<','<<d.whitenedResidual.x<<','<<d.whitenedResidual.xEven<<','<<d.whitenedResidual.xOdd<<','<<d.whitenedResidual.time<<',';
        if(!external)csv<<d.sure;csv<<'\n';
        return j;
    }
};

// Measure conditional covariance on held-out frames with known signal, not from
// averages of differently interpolated frames. The alternatives below are just
// noise-whiteness diagnostics, not alternate denoisers; real nonrigid motion
// requires a spatially varying interpolation model rather than one FFT per frame.
struct SpatialMoments {
    Sum value;double xx=0,xy=0,yx=0,yy=0,ax=0,ay=0;
    void add(const float* p,int H,int W) {
        // Exclude the border affected by the clamped interpolation.
        for(int y=2;y<H-3;++y)for(int x=2;x<W-3;++x) {
            const size_t i=size_t(y)*W+x;const double a=p[i],b=p[i+1],c=p[i+W];
            value.add(a);ax+=a*a;ay+=a*a;xx+=b*b;yy+=c*c;xy+=a*b;yx+=a*c;
        }
    }
    double lagX()const{return ax&&xx?xy/std::sqrt(ax*xx):0;}
    double lagY()const{return ay&&yy?yx/std::sqrt(ay*yy):0;}
};
struct MotionProbe {
    using Fft=neo2p::core::motion::Fft2;
    const Movie& movie; const std::vector<uint8_t>& valid; Fft fft;
    std::vector<float> data,tmp,clean,global;
    std::vector<Fft::cf> spectrum;
    std::array<std::vector<float>,5> analytical,grouped;
    std::array<SpatialMoments,5> raw,white,analyticWhite,groupWhite,residual,error;
    std::array<int,5> frames{},pairs{};
    bool ready=false;
    MotionProbe(const Movie& m,const std::vector<uint8_t>& v):movie(m),valid(v),data(m.px),tmp(m.px),spectrum(size_t(m.H)*(m.W/2+1)) {
        require((m.H&(m.H-1))==0&&(m.W&(m.W-1))==0,"motion diagnostics need power-of-two size");
        require(fft.init(m.W,m.H),"motion diagnostics FFT");
    }
    double kernel(double f,int x,int y)const {
        const double c=(1-f)*(1-f)+f*f,b=2*f*(1-f),pi=3.14159265358979323846;
        return (c+b*std::cos(2*pi*x/movie.W))*(c+b*std::cos(2*pi*y/movie.H));
    }
    void init(const Diagnostics& d) {
        const int H=movie.H,W=movie.W,half=W/2+1;
        const size_t nf=spectrum.size();global.resize(nf);
        for(int k=0;k<5;++k){analytical[k].resize(nf);grouped[k].resize(nf);}
        std::array<std::vector<double>,5> power;for(auto& p:power)p.resize(nf);
        // Adjacent pairs within a run of the same subpixel displacement (first
        // pair of each eight-frame run). Hold out t%8==4 for the noise evaluation.
        for(int t=0;t+1<movie.T;t+=8)if(valid[t]&&valid[t+1]) {
            const int k=motionPhase(t);++pairs[k];
            for(size_t p=0;p<movie.px;++p)data[p]=(movie.raw[size_t(t+1)*movie.px+p]-movie.raw[size_t(t)*movie.px+p])/(std::sqrt(2.f)*d.sigma[p]);
            fft.forwardReal(data.data(),spectrum.data());for(size_t j=0;j<nf;++j)power[k][j]+=std::norm(spectrum[j]);
        }
        for(int y=0;y<H;++y)for(int x=0;x<half;++x) {
            const size_t j=size_t(y)*half+x;global[j]=1/std::sqrt(d.psd[j]);
            double mean=0;for(int k=0;k<5;++k)mean+=kernel(.125*k,x,y)/5;
            for(int k=0;k<5;++k) {
                // Known relative bilinear transfer power; scale by the measured
                // mean PSD to keep the physical variance normalization common.
                analytical[k][j]=float(1/std::sqrt(std::max(.01,d.psd[j]*kernel(.125*k,x,y)/mean)));
                double s=0;
                for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx) {
                    int yy=(y+dy+H)%H,xx=(x+dx+W)%W;
                    if(xx>W/2){xx=W-xx;yy=(H-yy)%H;}
                    s+=power[k][size_t(yy)*half+xx];
                }
                grouped[k][j]=pairs[k]?float(1/std::sqrt(std::max(.01,s/(9.*pairs[k]*movie.px)))):global[j];
            }
        }
        ready=true;
    }
    void measure(const std::vector<float>& gain,SpatialMoments& m) {
        std::vector<Fft::cf> s=spectrum;for(size_t i=0;i<s.size();++i)s[i]*=gain[i];
        fft.inverseReal(s.data(),tmp.data());m.add(tmp.data(),movie.H,movie.W);
    }
    void add(int t,const float* output,const Diagnostics& d) {
        if(t%8!=4)return;if(!ready)init(d);
        const int k=motionPhase(t);++frames[k];movie.motionClean(t,clean);
        const float* input=movie.raw.data()+size_t(t)*movie.px;
        for(size_t i=0;i<movie.px;++i)data[i]=input[i]-clean[i];
        raw[k].add(data.data(),movie.H,movie.W);
        for(size_t i=0;i<movie.px;++i)data[i]/=d.sigma[i];
        fft.forwardReal(data.data(),spectrum.data());
        measure(global,white[k]);measure(analytical[k],analyticWhite[k]);measure(grouped[k],groupWhite[k]);
        for(size_t i=0;i<movie.px;++i)data[i]=(input[i]-output[i])/d.sigma[i];
        fft.forwardReal(data.data(),spectrum.data());measure(global,residual[k]);
        for(size_t i=0;i<movie.px;++i)data[i]=output[i]-clean[i];error[k].add(data.data(),movie.H,movie.W);
    }
    void save(std::ostream& out,const Options& o)const {
        auto metric=[&](const SpatialMoments& s){out<<','<<s.value.var()<<','<<s.lagX()<<','<<s.lagY();};
        for(int k=0;k<5;++k) {
            const double f=.125*k,c=(1-f)*(1-f)+f*f;
            out<<name(o.method)<<','<<o.patch<<','<<f<<','<<frames[k]<<','<<pairs[k]<<','<<c*c<<','<<f*(1-f)/c;
            metric(raw[k]);metric(white[k]);metric(analyticWhite[k]);metric(groupWhite[k]);metric(residual[k]);metric(error[k]);out<<'\n';
        }
    }
};

void benchmark(const fs::path& out,int H,int T,int threads,int only) {
    require(H>=32&&T>=200,"benchmark dimensions too small");fs::create_directories(out);
    Movie movie(T,H,H);const size_t nc=movie.cells.size();require(nc>0,"no synthetic cells");
    std::ofstream csv(out/"synthetic_summary.csv"),roi(out/"synthetic_roi.csv");
    std::ofstream motion;
    if(only==3) {
        motion.open(out/"motion_phase_diagnostics.csv");
        motion<<"method,patch,fraction,heldout_frames,group_pairs,theory_relative_var,theory_lag,raw_noise_var,raw_noise_x,raw_noise_y,global_white_var,global_white_x,global_white_y,analytical_white_var,analytical_white_x,analytical_white_y,grouped_white_var,grouped_white_x,grouped_white_y,global_residual_var,global_residual_x,global_residual_y,output_error_var,output_error_x,output_error_y\n";
    }
    Scorer::headers(csv,roi);json all=json::array();
    for(int mode:only?std::vector<int>{only}:std::vector<int>{0,1}) {
        const char* condition=conditionName(mode);
        std::printf("Generating %s %d x %d x %d (%zu cells)\n",condition,T,H,H,nc);std::fflush(stdout);
        movie.generate(mode,threads);
        if(mode==2)std::ofstream(out/"theoretical_scan_covariance.json")<<analyticalScanCovariance(H,H).dump(2)<<'\n';
        const Reference ref(movie,mode);const auto& valid=ref.valid;
        for(int t=0;t<T;++t)if(!valid[t])std::fill_n(movie.raw.data()+size_t(t)*movie.px,movie.px,-999.f);
        for(auto method:{Method::None,Method::Wiener,Method::MpHard,Method::Optimal})for(int patch:{16,24}) {
            if((method==Method::None||method==Method::Wiener)&&patch==24)continue;
            std::printf("%s %s patch %d\n",condition,name(method),patch);std::fflush(stdout);
            Options o;o.method=method;o.patch=patch;o.threads=threads;
            Diagnostics d;std::string err;Scorer scorer(ref);std::vector<float> truth(movie.px);
            std::unique_ptr<MotionProbe> probe;if(mode==3)probe=std::make_unique<MotionProbe>(movie,valid);
            const bool ok=run(T,H,H,[&](int t,float* p){std::copy_n(movie.raw.data()+size_t(t)*movie.px,movie.px,p);return true;},
                [&](int t,const float* p){
                    if(!valid[t])return true;
                    if(probe)probe->add(t,p,d);
                    for(size_t i=0;i<movie.px;++i)truth[i]=movie.truth(t,i);
                    scorer.add(t,movie.raw.data()+size_t(t)*movie.px,truth.data(),p);return true;
                },valid,o,d,err);
            if(!ok)throw std::runtime_error(err);
            if(probe){probe->save(motion,o);motion.flush();}
            all.push_back(scorer.finish(d,o,name(method),csv,roi));std::ofstream(out/"synthetic.json")<<all.dump(2)<<'\n';
            csv.flush();roi.flush();
        }
    }
}

// Strict C-order float32 movie reader (bounded memory, random frame access).
struct NpyMovie {
    std::FILE* file=nullptr;int T=0,H=0,W=0;uint64_t offset=0,frameBytes=0;
    ~NpyMovie(){if(file)std::fclose(file);}
    NpyMovie(const fs::path& path) {
        file=_wfopen(path.wstring().c_str(),L"rb");
        if(!file)throw std::runtime_error("cannot open "+path.u8string());
        try {
            std::vector<int64_t> sh;std::string dtype;
            require(neo2p::readNpyHeader(file,dtype,sh)&&dtype=="<f4"&&sh.size()==3,"expected a C-order little-endian float32 T,H,W NPY");
            require(sh[0]>0&&sh[0]<=std::numeric_limits<int>::max()&&sh[1]>0&&sh[1]<=8192&&sh[2]>0&&sh[2]<=8192,"invalid NPY dimensions");
            T=int(sh[0]);H=int(sh[1]);W=int(sh[2]);const auto at=_ftelli64(file);require(at>=0,"cannot locate NPY payload");offset=uint64_t(at);
            frameBytes=uint64_t(H)*W*sizeof(float);
            require(fs::file_size(path)==offset+frameBytes*T,"NPY file size does not match shape");
        }catch(...){std::fclose(file);file=nullptr;throw;}
    }
    bool read(int t,float* p) {return t>=0&&t<T&&_fseeki64(file,offset+frameBytes*t,SEEK_SET)==0&&std::fread(p,1,size_t(frameBytes),file)==frameBytes;}
    bool same(const NpyMovie& b)const{return T==b.T&&H==b.H&&W==b.W;}
};
template<class V> std::vector<V> exactArray(const fs::path& path,const char* dtype,const std::vector<int64_t>& expected) {
    std::FILE* f=_wfopen(path.wstring().c_str(),L"rb");if(!f)throw std::runtime_error("cannot open "+path.u8string());
    std::unique_ptr<std::FILE,decltype(&std::fclose)> guard(f,std::fclose);
    std::string d;std::vector<int64_t> sh;require(neo2p::readNpyHeader(f,d,sh)&&d==dtype&&sh==expected,"unexpected reference array shape/type");
    size_t n=1;for(int64_t v:sh)n*=size_t(v);std::vector<V> data(n);
    require(std::fread(data.data(),sizeof(V),n,f)==n&&std::fgetc(f)==EOF,"incomplete or excess array payload");return data;
}
void newDirectory(const fs::path& out) {
    if(fs::exists(out))require(fs::is_directory(out)&&fs::is_empty(out),"output directory must be empty");else fs::create_directories(out);
}

void exportOne(const fs::path& out,int mode,int H,int T,int threads) {
    require(mode>=0&&mode<=3&&H>=32&&T>=200,"invalid export condition or size");newDirectory(out);
    Movie movie(T,H,H);movie.generate(mode,threads);const Reference ref(movie,mode);const int nc=int(ref.cells.size());
    std::printf("Exporting %s: %d x %d x %d, %d cells\n",ref.condition.c_str(),T,H,H,nc);std::fflush(stdout);
    neo2p::NpyWriter raw,truth,masks;
    require(raw.open(out/"input.npy","<f4",{T,H,H})&&truth.open(out/"truth.npy","<f4",{T,H,H})&&masks.open(out/"roi_masks.npy","|u1",{nc,H,H}),"cannot create export arrays");
    std::vector<float> frame(movie.px),f(size_t(nc)*T),dff(f.size()),spikes(f.size()),ca(f.size()),f0(nc),shifts(size_t(T)*2);
    for(int t=0;t<T;++t) {
        float* p=movie.raw.data()+size_t(t)*movie.px;
        if(!ref.valid[t])std::fill_n(p,movie.px,-999.f);
        for(size_t i=0;i<movie.px;++i)frame[i]=movie.truth(t,i);
        require(raw.write(p,movie.px*sizeof(float))&&truth.write(frame.data(),movie.px*sizeof(float)),"cannot write movie arrays");
        for(int k=0;k<nc;++k) {
            const auto& c=ref.cells[k];double a=0;
            for(size_t i:c.pixels)a+=frame[i];
            f[size_t(k)*T+t]=float(a/c.pixels.size());dff[size_t(k)*T+t]=(f[size_t(k)*T+t]-c.baseline)/c.baseline;
        }
        if(mode==3){shifts[size_t(t)*2]=float(-motionY(t));shifts[size_t(t)*2+1]=float(-motionX(t));}
        else if(mode==2){shifts[size_t(t)*2]=float(-.25*std::sin(.13*t));shifts[size_t(t)*2+1]=float(-.35*std::sin(.07*t));}
    }
    json cells=json::array();std::vector<uint8_t> mask(movie.px);
    for(int k=0;k<nc;++k) {
        const auto& c=ref.cells[k];f0[k]=c.baseline;std::copy(c.spikes.begin(),c.spikes.end(),spikes.begin()+size_t(k)*T);std::copy(c.ca.begin(),c.ca.end(),ca.begin()+size_t(k)*T);
        std::fill(mask.begin(),mask.end(),0);for(size_t i:c.pixels)mask[i]=1;
        require(masks.write(mask.data(),mask.size()),"cannot write ROI masks");
        cells.push_back({{"id",k},{"tau",c.tau},{"amplitude",c.amplitude},{"baseline",c.baseline},{"pattern",c.pattern},
                         {"mean_footprint",c.fp},{"mean_neuropil",c.neu},{"pixels",c.pixels}});
    }
    require(raw.close()&&truth.close()&&masks.close(),"cannot close export movies");
    require(neo2p::writeNpy(out/"true_F.npy","<f4",{nc,T},f)&&neo2p::writeNpy(out/"true_dff.npy","<f4",{nc,T},dff)&&
        neo2p::writeNpy(out/"spikes.npy","<f4",{nc,T},spikes)&&neo2p::writeNpy(out/"calcium.npy","<f4",{nc,T},ca)&&
        neo2p::writeNpy(out/"F0.npy","<f4",{nc},f0)&&neo2p::writeNpy(out/"neuropil_time.npy","<f4",{T},ref.neu)&&
        neo2p::writeNpy(out/"valid.npy","|u1",{T},ref.valid)&&neo2p::writeNpy(out/"motion_shifts_yx.npy","<f4",{T,2},shifts),"cannot write export metadata arrays");
    // Written last: a complete reference, with all score conventions and precise ROI weights.
    json settings={{"schema","neo2p-denoise-bench-v1"},{"condition",ref.condition},{"condition_id",mode},{"shape",{T,H,H}},{"fs",30},
        {"n_rois",nc},{"seed_per_frame","9821 + uint32(t)*92821"},{"poisson_quantum",.125},{"gaussian_sd",2},
        {"generator_source","src/denoise_test.cpp Movie (stage 1, commit 3ff54c4)"},
        {"baseline_map","24 + 6*sin(6.283*x/W) + 4*cos(6.283*y/H); add 12*footprint within soma"},
        {"footprint","radius 4 disk, .65+.35*exp(-r^2/8); cell centers start at (12,12), step 28 in x/y"},
        {"neuropil_map","(1+.3*sin(6.283*x/W)*cos(6.283*y/H)) times neuropil_time.npy"},
        {"neuropil_time","1.2*sin(.032*t)+.7*sin(.013*t)"},
        {"event_patterns","start=50+(ROI*83)%max(1,T/3), capped at T-3; single once, bursts +0,+4,+8 every 300, sparse every 137+ROI%35; exact spike indicators exported"},
        {"alternating_filter","a=(.35+.35*x/W)*(-1)^y, b=.15, neighbor direction reversed on odd rows"},
        {"scan_warp",{{"fill",.7},{"tau_central_dwell",.8},{"delay_central_dwell",.35},{"dy_amplitude",.25},{"dx_amplitude",.35}}},
        {"motion_only","8-frame blocks, fractional shifts 0,.125,.25,.375,.5, alternating signs; shot/read noise before single correcting resample"},
        {"truth","un-degraded noiseless target, including neuropil and baseline; even on invalid frames"},
        {"missing_value",-999},{"score_noise_pairs",192},{"cells",cells}};
    std::ofstream s(out/"settings.json");s<<settings.dump(2)<<'\n';s.close();require(bool(s),"cannot write settings");
    std::ofstream readme(out/"README.md");readme<<"# "<<ref.condition<<"\n\nAll arrays are C-order, zero-based axes. No normalization or clipping.\n\n"
        "- input.npy, truth.npy: float32 T,H,W; photon-equivalent fluorescence. Truth is the un-degraded noiseless target (including baseline and neuropil), not a noise-free blurred observation.\n"
        "- true_F.npy, true_dff.npy: float32 ROI,T; arithmetic mean over ROI mask and (F-F0)/F0 (dimensionless).\n"
        "- F0.npy: float32 ROI; known baseline fluorescence. spikes.npy: float32 ROI,T; binary spike indicators (1 event). calcium.npy: unit-event calcium accumulation, exponential decay with each ROI's tau.\n"
        "- roi_masks.npy: uint8 ROI,H,W; 1 is a soma pixel. settings.json contains the exact flattened pixel indices, tau (s), amplitude (photon equivalent), baseline, mean footprint, mean neuropil and generator settings. Pattern 0 single, 1 burst, 2 sparse.\n"
        "- neuropil_time.npy: float32 T; multiply by each ROI's mean_neuropil for known neuropil fluorescence.\n"
        "- valid.npy: uint8 T; 1 valid, 0 filled. Input invalid frames contain -999, truth retains the latent signal. Copy invalid input frames unchanged in outputs.\n"
        "- motion_shifts_yx.npy: float32 T,2, in pixels; applied correcting resampling offsets (y,x), zero in independent/alternating.\n"
        "\nScore a candidate of identical shape and float32 units: neo2p_denoise_test --evaluate EXPORT_DIR DENOISED.npy OUTDIR [--label NAME --patch N --threads N].\n"
        "The scorer ignores invalid frames in pixel/ROI regressions and residual metrics; the original Stage 1 OASIS convention joins the two invalid frames using the preceding value. Rank and SURE are unavailable for arbitrary external output.\n";
    readme.close();require(bool(readme),"cannot write export README");
}

Reference loadReference(const fs::path& dir,const NpyMovie& input) {
    std::ifstream f(dir/"settings.json");require(bool(f),"reference settings missing");json s;f>>s;
    require(s.value("schema",std::string())=="neo2p-denoise-bench-v1"&&s.at("shape").get<std::vector<int>>()==std::vector<int>{input.T,input.H,input.W},"reference settings disagree with input");
    Reference r;r.T=input.T;r.H=input.H;r.W=input.W;r.condition=s.at("condition").get<std::string>();
    const int nc=s.at("n_rois").get<int>();require(nc>0&&nc<=r.H*r.W,"invalid ROI count");
    r.valid=exactArray<uint8_t>(dir/"valid.npy","|u1",{r.T});r.neu=exactArray<float>(dir/"neuropil_time.npy","<f4",{r.T});
    auto ca=exactArray<float>(dir/"calcium.npy","<f4",{nc,r.T}),spikes=exactArray<float>(dir/"spikes.npy","<f4",{nc,r.T});
    require(int(s.at("cells").size())==nc,"ROI metadata length differs");
    for(int k=0;k<nc;++k) {
        const auto& j=s.at("cells")[k];ScoreCell c;c.tau=j.at("tau").get<float>();c.amplitude=j.at("amplitude").get<float>();
        c.baseline=j.at("baseline").get<float>();c.pattern=j.at("pattern").get<int>();c.fp=j.at("mean_footprint").get<double>();c.neu=j.at("mean_neuropil").get<double>();
        c.pixels=j.at("pixels").get<std::vector<size_t>>();require(!c.pixels.empty()&&c.baseline>0&&c.tau>0&&c.amplitude>0&&c.fp>0,"invalid ROI metadata");
        for(size_t i:c.pixels)require(i<size_t(r.H)*r.W,"ROI pixel outside image");
        c.ca.assign(ca.begin()+size_t(k)*r.T,ca.begin()+size_t(k+1)*r.T);c.spikes.assign(spikes.begin()+size_t(k)*r.T,spikes.begin()+size_t(k+1)*r.T);r.cells.push_back(std::move(c));
    }
    return r;
}
void evaluate(const fs::path& dir,const fs::path& candidate,const fs::path& out,const Options& o,const std::string& label) {
    NpyMovie input(dir/"input.npy"),truth(dir/"truth.npy"),result(candidate);
    require(input.same(truth)&&input.same(result),"candidate and reference T,H,W must match exactly");
    const Reference ref=loadReference(dir,input);newDirectory(out);
    Scorer scorer(ref);std::vector<float> target(size_t(ref.H)*ref.W);Diagnostics d;std::string err;uint64_t changed=0;
    const bool ok=compare(ref.T,ref.H,ref.W,[&](int t,float* p){return input.read(t,p);},[&](int t,float* p){return result.read(t,p);},ref.valid,o,d,changed,
        [&](int t,const float* a,const float* b){require(truth.read(t,target.data()),"cannot read truth frame");scorer.add(t,a,target.data(),b);},err);
    if(!ok)throw std::runtime_error(err);
    std::ofstream csv(out/"synthetic_summary.csv"),roi(out/"synthetic_roi.csv");Scorer::headers(csv,roi);
    auto j=scorer.finish(d,o,label,csv,roi,true);j["invalid_frames_changed"]=changed;j["candidate"]=candidate.u8string();j["reference"]=dir.u8string();
    csv.close();roi.close();require(bool(csv)&&bool(roi),"cannot write score CSVs");
    std::ofstream js(out/"synthetic.json");js<<json::array({j}).dump(2)<<'\n';js.close();require(bool(js),"cannot write score JSON");
    std::printf("%s %s: RMSE %.6f, slope %.6f, isolated recall %.6f, OASIS r %.6f, changed invalid %llu\n",ref.condition.c_str(),label.c_str(),j["rmse"].get<double>(),j["slope_mean"].get<double>(),j["isolated_recall"].get<double>(),j["oasis_r"].get<double>(),static_cast<unsigned long long>(changed));
}
void diagnose(const fs::path& original,const fs::path& candidate,const fs::path& mask,const fs::path& out,const Options& o,const std::string& label) {
    NpyMovie input(original),result(candidate);require(input.same(result),"candidate shape differs from original");
    const auto valid=exactArray<uint8_t>(mask,"|u1",{input.T});newDirectory(out);
    Diagnostics d;std::string err;uint64_t changed=0;
    if(!compare(input.T,input.H,input.W,[&](int t,float* p){return input.read(t,p);},[&](int t,float* p){return result.read(t,p);},valid,o,d,changed,{},err))throw std::runtime_error(err);
    auto j=diagnosticsJson(d,o);j["method"]=label;j["invalid_frames_changed"]=changed;j["shape"]={input.T,input.H,input.W};
    std::ofstream f(out/"diagnostics.json");f<<j.dump(2)<<'\n';f.close();require(bool(f),"cannot write diagnostics JSON");
}
void scoreOptions(int argc,char** argv,int first,Options& o,std::string& label) {
    o.method=Method::None;o.patch=0;label="external";
    for(int i=first;i<argc;i+=2){require(i+1<argc,"missing score option value");const std::string a=argv[i];
        if(a=="--label")label=argv[i+1];else if(a=="--patch")o.patch=std::stoi(argv[i+1]);else if(a=="--threads")o.threads=std::stoi(argv[i+1]);else require(false,"unknown score option");}
    require(o.patch>=0&&o.patch<=128&&o.threads>=0&&!label.empty()&&label.find_first_of(",\r\n") == std::string::npos,"invalid score option");
}
int conditionId(const std::string& name) {
    for(int k=0;k<4;++k)if(name==conditionName(k))return k;throw std::runtime_error("unknown export condition");
}
} // namespace

int main(int argc,char** argv) {
    try {
        if(argc==2&&std::string(argv[1])=="--help") {
            std::puts("neo2p_denoise_test [--benchmark OUTDIR [SIDE FRAMES THREADS [--scan-only|--motion-only]]]\n"
                      "  --export-benchmark ROOT [THREADS]\n  --export-one DIR independent|alternating|motion-only|scan-warp SIDE FRAMES THREADS\n"
                      "  --evaluate EXPORT_DIR DENOISED.npy OUTDIR [--label NAME --patch N --threads N]\n"
                      "  --diagnose INPUT.npy DENOISED.npy VALID.npy OUTDIR [--label NAME --patch N --threads N]");return 0;
        }
        if(argc>=3&&std::string(argv[1])=="--export-benchmark") {
            require(argc<=4,"too many export arguments");const auto root=fs::u8path(argv[2]);fs::create_directories(root);
            const int threads=argc==4?std::stoi(argv[3]):6;
            for(int mode:{0,1,3,2})exportOne(root/conditionName(mode),mode,mode<2?512:256,mode<2?2200:1200,threads);
            std::ofstream readme(root/"README.md");readme<<"# neo2p denoise benchmarks, stage 1 data\n\n"
                "independent and alternating: 2200 x 512 x 512, 324 cells. motion-only and scan-warp: 1200 x 256 x 256, 81 cells. 30 Hz, same generator and seed as Stage 1. Each condition's README.md describes arrays and units.\n\n"
                "Evaluate an external C-order float32 movie, unchanged shape and fluorescence units:\n\n"
                "neo2p_denoise_test --evaluate CONDITION_DIR DENOISED.npy OUTDIR --label NAME --threads 6\n\n"
                "Score outputs: synthetic_summary.csv, synthetic_roi.csv and synthetic.json. Use valid.npy to exclude filled frames and retain them unchanged. Do not train on or use truth.npy for inference.\n";
            readme.close();require(bool(readme),"cannot write root README");return 0;
        }
        if(argc==7&&std::string(argv[1])=="--export-one") {exportOne(fs::u8path(argv[2]),conditionId(argv[3]),std::stoi(argv[4]),std::stoi(argv[5]),std::stoi(argv[6]));return 0;}
        if(argc>=5&&std::string(argv[1])=="--evaluate") {Options o;std::string label;scoreOptions(argc,argv,5,o,label);evaluate(fs::u8path(argv[2]),fs::u8path(argv[3]),fs::u8path(argv[4]),o,label);return 0;}
        if(argc>=6&&std::string(argv[1])=="--diagnose") {Options o;std::string label;scoreOptions(argc,argv,6,o,label);diagnose(fs::u8path(argv[2]),fs::u8path(argv[3]),fs::u8path(argv[4]),fs::u8path(argv[5]),o,label);return 0;}
        if(argc>=3&&std::string(argv[1])=="--benchmark") {
            const std::string condition=argc>6?argv[6]:"";require(condition.empty()||condition=="--scan-only"||condition=="--motion-only","unknown benchmark condition");
            benchmark(fs::u8path(argv[2]),argc>3?std::stoi(argv[3]):512,argc>4?std::stoi(argv[4]):2200,argc>5?std::stoi(argv[5]):6,
                      condition=="--motion-only"?3:condition=="--scan-only"?2:0);return 0;
        }
        if(argc!=1)return 2;
        unitTests();return 0;
    } catch(const std::exception& e){std::fprintf(stderr,"denoise test: %s\n",e.what());return 1;}
}
