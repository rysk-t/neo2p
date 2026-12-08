// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "scan_correct.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <limits>
#include <random>

using namespace neo2p::scan;
namespace {
int failed = 0;
constexpr double pi = 3.14159265358979323846;
void check(const char* what, bool ok) {
    std::printf("  %s %s\n",ok?"ok":"FAILED",what);
    failed += !ok;
}

double signal(double x, int y, int w, double contrast) {
    // Several spatial frequencies, with smooth variation along y so that alternating
    // rows can be paired. The phases are not identical in the different y bands.
    double s = 0;
    for (int k : {5,9,13,19,28,37,53,71})
        s += std::sin(2*pi*k*x/w+0.0008*k*y+0.37*k*k);
    return 700+contrast*s;
}

double position(const ScanGeometry& g, int d, double t) {
    std::vector<int> measured;
    for (int x = 0; x < g.width; ++x) if (g.measured(d,x)) measured.push_back(x);
    const auto it = std::lower_bound(measured.begin(),measured.end(),t,[&](int x,double t0){return g.center[d][x]<t0;});
    if (it == measured.begin()) return measured.front();
    if (it == measured.end()) return measured.back();
    const int a = *std::prev(it), b = *it;
    return a+(b-a)*(t-g.center[d][a])/(g.center[d][b]-g.center[d][a]);
}

struct Movie {
    std::vector<std::vector<float>> frames;
    std::array<std::vector<float>,2> truth;
};

// Independent forward simulation: shot counts at short time steps, first-order analog
// response, and the mean of that response over the actual dwell. Gaps get a poison value.
Movie simulate(const ScanGeometry& g, int n, double delay, double tau, double contrast) {
    constexpr int sub = 16;
    const int w = g.width, h = g.height;
    const size_t px = size_t(w)*h;
    Movie m;
    m.frames.assign(n,std::vector<float>(px));
    std::array<std::vector<double>,2> rates;
    std::array<std::vector<double>,2> decay, box;
    for (int d = 0; d < 2; ++d) {
        rates[d].resize(px*sub); decay[d].resize(w); box[d].resize(w); m.truth[d].resize(px);
        const int sign = d ? -1 : 1;
        for (int x = 0; x < w; ++x) {
            if (!g.measured(d,x)) continue;
            const double dt = g.dwell[d][x]/sub;
            decay[d][x] = tau > 0 ? std::exp(-dt/tau) : 0;
            box[d][x] = tau > 0 ? tau/dt*(1-decay[d][x]) : 0;
            for (int s = 0; s < sub; ++s) {
                const double t = g.center[d][x]+sign*((s+0.5)*dt-g.dwell[d][x]/2);
                const double rawX = position(g,d,t-sign*delay), truthX = position(g,d,t);
                for (int y = 0; y < h; ++y) {
                    const size_t i = size_t(y)*w+x;
                    rates[d][i*sub+s] = signal(rawX,y,w,contrast)*dt;
                    m.truth[d][i] += float(signal(truthX,y,w,contrast)/sub);
                }
            }
        }
    }
    std::mt19937 rng(89017);
    std::poisson_distribution<int> poisson;
    for (int t = 0; t < n; ++t)
        for (int y = 0; y < h; ++y) {
            const int d = g.direction(t,y);
            double state = 700;
            for (int k = 0; k < w; ++k) {
                const int x = d ? w-1-k : k;
                const size_t i = size_t(y)*w+x;
                if (!g.measured(d,x)) { m.frames[t][i] = -1e6f; continue; }
                const double dt = g.dwell[d][x]/sub;
                double avg = 0;
                for (int s = 0; s < sub; ++s) {
                    const double input = poisson(rng, std::poisson_distribution<int>::param_type(rates[d][i*sub+s]))/dt;
                    avg += box[d][x]*state+(1-box[d][x])*input;
                    state = decay[d][x]*state+(1-decay[d][x])*input;
                }
                m.frames[t][i] = float(avg/sub);
            }
        }
    return m;
}

Diagnostics fit(const ScanGeometry& g, const Movie& m) {
    return estimate(g,int(m.frames.size()),[&](int t,std::vector<float>& f){ f=m.frames[t]; return true; });
}

void synthetic(bool odd, bool gaps) {
    constexpr int w=192,h=72,n=96;
    constexpr double delta=0.65,tau=1.0;
    ScanGeometry g = ScanGeometry::sinusoidal(w,h,h+odd,0.7);
    if (gaps) {
        auto d = g.dwell;
        d[0][25] = 0; d[0][110] = 0; d[1][40] = 0; d[1][150] = 0;
        g = ScanGeometry::sampling(w,h,h+odd,d[0],d[1]);
    }
    const Movie m = simulate(g,n,delta,tau,55);
    const Diagnostics d = fit(g,m);
    const auto& e=d.estimate;
    std::printf("  odd=%d gaps=%d: noise tau %.3f [%.3f,%.3f] (%d, %s), joint tau %.3f [%.3f,%.3f] (%d, %s)\n",
        odd,gaps,e.noiseTau.value,e.noiseTau.lo,e.noiseTau.hi,e.noiseTau.valid,e.noiseTau.reason.c_str(),
        e.jointTau.value,e.jointTau.lo,e.jointTau.hi,e.jointTau.valid,e.jointTau.reason.c_str());
    std::printf("  joint delay %.3f, effective %.3f, applied delay %.3f tau %.3f; %s (%s)\n",
        e.jointDelay.value,e.effective.value,e.delay,e.tau,e.method.c_str(),e.fallback.c_str());
    check("noise tau recovered",e.noiseTau.valid && std::abs(e.noiseTau.value-tau)<0.25);
    check("joint tau recovered",e.jointTau.valid && std::abs(e.jointTau.value-tau)<0.4);
    check("delay and tau separately recovered",e.apply && !e.phaseOnly && std::abs(e.delay-delta)<0.35 && std::abs(e.tau-tau)<0.3);
    check("directional residual reduced",d.residualAfter<0.75*d.residualBefore);
    double rm0=0,rm1=0;
    size_t count=0;
    for (int dir=0;dir<2;++dir)
        for (int y=0;y<h;++y)
            for (int x=12;x<w-12;++x) {
                const size_t i=size_t(y)*w+x;
                if (!std::isfinite(d.before[dir][i]) || !std::isfinite(d.after[dir][i])) continue;
                const double a=d.before[dir][i]-m.truth[dir][i],b=d.after[dir][i]-m.truth[dir][i];
                rm0+=a*a; rm1+=b*b; ++count;
            }
    std::printf("  RMS directional %.3f -> %.3f, truth %.3f -> %.3f\n",
        d.residualBefore,d.residualAfter,std::sqrt(rm0/count),std::sqrt(rm1/count));
    check("mean truth RMSE reduced",rm1<0.75*rm0);
    ScanCorrection c(g,e);
    std::vector<float> a(size_t(w)*h), b(a.size());
    c.frame(1,m.frames[1].data(),a.data(),1);
    c.frame(1,m.frames[1].data(),b.data(),4);
    check("thread count does not change correction",a==b);
    if (!odd && !gaps) {
        // Preserve the directional signal but remove all temporal noise. The
        // cross-spectrum identifies tau, whereas the independent noise method
        // cannot. This used to take the joint-only PMT inversion branch.
        std::vector<double> sum(a.size());std::vector<float> mean(a.size());
        for(const auto& f:m.frames)for(size_t i=0;i<sum.size();++i)sum[i]+=f[i];
        for(size_t i=0;i<sum.size();++i)mean[i]=float(sum[i]/m.frames.size());
        const auto jointOnly=estimate(g,n,[&](int,std::vector<float>& f){f=mean;return true;},{},false,false).estimate;
        check("joint-only synthetic identifies directional tau, not noise tau",jointOnly.jointTau.valid&&!jointOnly.noiseTau.valid);
        check("joint-only synthetic may apply effective phase but never tau",jointOnly.effective.valid&&jointOnly.apply&&jointOnly.phaseOnly&&jointOnly.tau==0);
        // Preserve the correlated temporal fluctuations, replacing only the
        // mean with a phase-only image. Noise can identify tau but the
        // directional mean contains no corresponding low-pass response.
        const auto noiseOnly=estimate(g,n,[&](int t,std::vector<float>& f){
            f.resize(mean.size());
            for(int y=0;y<h;++y)for(int x=0;x<w;++x){
                const int dir=g.direction(0,y);const size_t i=size_t(y)*w+x;
                f[i]=float(signal(x-(dir?-1:1)*delta/g.dwell[dir][x],y,w,55))+m.frames[t][i]-mean[i];
            }
            return true;
        },{},false,false).estimate;
        check("noise-only synthetic identifies noise tau, not directional tau",noiseOnly.noiseTau.valid&&!noiseOnly.jointTau.valid);
        check("noise-only synthetic uses effective phase, never tau",noiseOnly.effective.valid&&noiseOnly.apply&&noiseOnly.phaseOnly&&noiseOnly.tau==0);
        // A fractional vertical motion warp mixes the two scan directions. Test
        // the order against a warped, undistorted reference (mean, not shot noise).
        auto warp = [&](const std::vector<float>& in) {
            auto out=in;
            for (int y=0;y<h-1;++y) for (int x=0;x<w;++x)
                out[size_t(y)*w+x]=0.55f*in[size_t(y)*w+x]+0.45f*in[size_t(y+1)*w+x];
            return out;
        };
        std::vector<float> raw(a.size()), truth(a.size()), corrected(a.size()), wrong(a.size());
        for (int y=0;y<h;++y) {
            const int dir=g.direction(0,y);
            std::copy_n(d.before[dir].data()+size_t(y)*w,w,raw.data()+size_t(y)*w);
            std::copy_n(m.truth[dir].data()+size_t(y)*w,w,truth.data()+size_t(y)*w);
        }
        c.frame(0,raw.data(),corrected.data());
        const auto right=warp(corrected), target=warp(truth), mixed=warp(raw);
        c.frame(0,mixed.data(),wrong.data());
        double er=0,ew=0;
        for (int y=1;y<h-2;++y) for (int x=12;x<w-12;++x) {
            const size_t i=size_t(y)*w+x;
            er+=(right[i]-target[i])*(right[i]-target[i]);
            ew+=(wrong[i]-target[i])*(wrong[i]-target[i]);
        }
        std::printf("  warp after scan / scan after warp MSE ratio %.3f\n",er/ew);
        check("correct scan before a warp mixing row directions",er<0.8*ew);
    }
    if (gaps) {
        auto poison=m.frames[1];
        for (int y=0;y<h;++y) for(int x=0;x<w;++x)
            if(!g.measured(g.direction(1,y),x)) poison[size_t(y)*w+x]=std::numeric_limits<float>::quiet_NaN();
        c.frame(1,poison.data(),b.data(),2);
        check("gap values are never measurements",a==b);
    }
}
} // namespace

int main() {
    {
        constexpr int w=512,h=72,n=20;
        const auto hypothesis=ScanGeometry::uniform(w,h,h,true);
        const auto sine=ScanGeometry::sinusoidal(w,h,h,.9);
        std::vector<float> a(size_t(w)*h);
        auto make=[&](double phase,const ScanGeometry& g){
            for(int y=0;y<h;++y)for(int x=0;x<w;++x){
                const int dir=g.direction(0,y);
                const double u=x-(dir?-1:1)*phase/g.dwell[dir][x];
                a[size_t(y)*w+x]=float(100+20*std::sin(.42*u+.002*y)+17*std::sin(.77*u+.004*y)+11*std::sin(.16*u-.002*y));
            }
        };
        auto read=[&](int,std::vector<float>& b){b=a;return true;};
        make(.6,sine);
        auto p=proposeGeometry(hypothesis,n,read);
        std::printf("  geometry proposal: bidi %d, fill %.3f [%.3f, %.3f]\n",p.bidirectional,p.fill.value,p.fill.lo,p.fill.hi);
        check("nonzero alternating phase and sine dwell identifiable",p.bidirectional&&p.fill.valid&&std::abs(p.fill.value-.9)<.12);
        make(.6,hypothesis);p=proposeGeometry(hypothesis,n,read);
        check("constant velocity phase does not identify sine fill",p.bidirectional&&!p.fill.valid);
        make(0,hypothesis);p=proposeGeometry(hypothesis,n,read);
        check("unidirectional structured image has no directional proposal",!p.bidirectional);
        std::fill(a.begin(),a.end(),100.f);p=proposeGeometry(hypothesis,n,read);
        check("flat image has no directional proposal",!p.bidirectional&&!p.fill.valid);
        make(.6,sine);
        const auto full=estimate(sine,n,read,{},true),fast=estimate(sine,n,read,{},true,false);
        check("calibration without after-noise read preserves applied coefficients and row residuals",
            full.estimate.apply==fast.estimate.apply&&full.estimate.delay==fast.estimate.delay&&
            full.residualBefore==fast.residualBefore&&full.residualAfter==fast.residualAfter&&fast.timing.afterNoise==0);
        const auto oneThread=estimate(sine,n,read,{},true,false,1),manyThreads=estimate(sine,n,read,{},true,false,12);
        const auto direct=estimate(sine,n,read,{},true,false,1,true);
        check("parallel FFT phase estimate is deterministic",oneThread.estimate.delay==manyThreads.estimate.delay&&
            oneThread.estimate.effective.loss==manyThreads.estimate.effective.loss&&oneThread.residualAfter==manyThreads.residualAfter);
        check("FFT phase agrees with direct DFT reference",oneThread.estimate.apply&&direct.estimate.apply&&
            std::abs(oneThread.estimate.delay-direct.estimate.delay)<=.00501);
    }
    synthetic(false,false);
    synthetic(true,true);
    const auto g=ScanGeometry::sinusoidal(96,36,36,0.5);
    {
        auto rev=g;rev.firstDirection=1;
        check("manual forward parity reverses physical directions",rev.direction(0,0)==1&&rev.direction(0,1)==0);
        const auto m=simulate(rev,48,.65,0,55);
        const auto d=estimate(rev,int(m.frames.size()),[&](int t,std::vector<float>& a){a=m.frames[t];return true;},{},true);
        check("manual phase-only with odd forward parity",d.estimate.apply&&d.estimate.phaseOnly&&d.estimate.tau==0&&std::abs(d.estimate.delay-.65)<.25);
    }
    for(int w:{96,128}){
        const int h=w==96?35:36;
        auto fixed=ScanGeometry::uniform(w,h,36,true);
        std::vector<float> a(size_t(w)*h);
        std::mt19937 rng(2901);std::vector<float> row(w);for(float& x:row)x=float(rng()%1000);
        for(int y=0;y<h;++y)for(int x=0;x<w;++x)a[size_t(y)*w+x]=row[(x+(y%2?3:0))%w];
        auto read=[&](int,std::vector<float>& b){b=a;return true;};
        const auto d=estimate(fixed,12,read,{},true);
        const auto b=suite2pBaseline(fixed,d,12,4,read);
        check("suite2p exact integer odd-row shift (including non-power-of-two width)",b.valid&&b.frames==4&&b.shift==3&&b.meanShift==3&&b.residual<1e-4);
    }
    check("sinusoidal dwell is slower at the edge",g.dwell[0][0]>g.dwell[0][48]);
    const auto flat=simulate(g,48,0.65,1,0);
    const auto none=fit(g,flat).estimate;
    check("flat/low SNR has no identifiable phase",!none.apply);
    {
        Estimate a,b;a.valid=b.valid=true;a.lo=.4;a.hi=.8;b.lo=.9;b.hi=1.2;
        check("both identifiable but disjoint tau intervals cannot authorize inversion",!tauEvidenceAgrees(a,b));
        b.lo=.8;check("overlapping intervals authorize conditional fit",tauEvidenceAgrees(a,b));
        b.valid=false;check("noise tau alone cannot authorize inversion",!tauEvidenceAgrees(a,b));
    }
    const auto weak=simulate(g,48,0.65,1,0.002);
    check("very low contrast cannot establish phase",!fit(g,weak).estimate.apply);
    const auto phase=fit(g,simulate(g,72,0.65,0,55)).estimate;
    check("no resolvable PMT time constant: effective phase only",
          phase.apply && phase.phaseOnly && phase.tau==0 && std::abs(phase.delay-0.65)<0.2);
    const auto one=ScanGeometry::sampling(96,36,36,std::vector<double>(96,4),{});
    const auto unknown=ScanGeometry::uniform(96,36,36,false);
    const auto oneway=fit(one,flat);
    const auto metadataMissing=fit(unknown,flat);
    check("unidirectional scan disabled",!oneway.estimate.apply);
    check("unknown metadata disables correction",!metadataMissing.estimate.apply);
    const ScanCorrection off(one,oneway.estimate);
    auto unchanged=flat.frames.front();
    off.frame(0,flat.frames.front().data(),unchanged.data(),3);
    check("disabled correction copies pixels",unchanged==flat.frames.front());
    ScanEstimate e; e.apply=true; e.delay=1; e.tau=1;
    const ScanCorrection c(g,e);
    std::vector<float> a(g.width,-17.f), b(g.width);
    c.row(0,a.data(),b.data());
    check("DC and negative values preserved",std::all_of(b.begin(),b.end(),[](float x){return std::abs(x+17)<1e-4;}));
    {
        ScanCorrection scalar(g,e),batched(g,e);batched.prepareRows();
        std::mt19937 rng(123);for(float& x:a)x=float(int(rng()%2048)-1024);
        std::vector<float> fast(a.size());
        const auto close=[](const std::vector<float>& a,const std::vector<float>& b,float inputMax){
            // Same coefficients and supports; permit only rounding-level
            // differences between the compiler's scalar and SIMD reductions.
            const float tol=8*std::numeric_limits<float>::epsilon()*inputMax;
            for(size_t i=0;i<a.size();++i)if(std::abs(a[i]-b[i])>tol)return false;
            return true;
        };
        for(int dir=0;dir<2;++dir){scalar.row(dir,a.data(),b.data());batched.row(dir,a.data(),fast.data());check("batched taps agree with scalar reference",close(b,fast,1024));}
        const auto si=ScanGeometry::sinusoidal(512,512,512,.1);
        ScanEstimate pe;pe.apply=true;pe.phaseOnly=true;pe.delay=-.155;
        ScanCorrection ref(si,pe),opt(si,pe);opt.prepareRows();
        std::vector<float> raw(512),v0(512),v1(512);
        bool same=true;
        for(int k=0;k<128;++k){for(float& x:raw)x=float(int(rng()%8192)-4096)/32;
            for(int d=0;d<2;++d){ref.row(d,raw.data(),v0.data());opt.row(d,raw.data(),v1.data());same=same&&close(v0,v1,128);}}
        check("batched phase-only taps agree with scalar reference at near-uniform dwell",same);
        raw.resize(512*512);v0.resize(raw.size());v1.resize(raw.size());
        for(float& x:raw)x=float(int(rng()%8192)-4096);
        ref.frame(0,raw.data(),v0.data());opt.frame(0,raw.data(),v1.data());
        check("batched phase-only frame agrees with scalar reference",close(v0,v1,4096));
        opt.frame(0,raw.data(),v0.data(),12);
        check("batched phase-only frame is deterministic across thread counts",std::memcmp(v0.data(),v1.data(),v0.size()*sizeof(float))==0);
        ScanCorrection shortKernel(si,pe,.04,3.,true);shortKernel.prepareRows();
        std::vector<uint16_t> packed(raw.size());
        for(size_t i=0;i<packed.size();++i){const int v=int(rng()%8192)-4096;packed[i]=uint16_t(v);raw[i]=float(v);}
        shortKernel.frame(0,raw.data(),v0.data());shortKernel.frameRaw(0,packed.data(),v1.data(),true,0,0);
        check("short fused signed AD conversion agrees with float reference",close(v0,v1,4096));
        for(size_t i=0;i<packed.size();++i){packed[i]=uint16_t(rng()%65536);raw[i]=float((packed[i]>>2)-8192.25);}
        shortKernel.frame(0,raw.data(),v0.data());shortKernel.frameRaw(0,packed.data(),v1.data(),false,2,8192.25);
        check("short fused unsigned shift/AD offset agrees with float reference",close(v0,v1,8193));
        auto dw=si.dwell;dw[0][25]=0;dw[1][110]=0;
        const auto gaps=ScanGeometry::sampling(512,512,512,dw[0],dw[1]);
        ScanCorrection gapKernel(gaps,pe,.04,3.,true);gapKernel.prepareRows();
        gapKernel.frameRaw(0,packed.data(),v0.data(),false,2,8192.25);
        for(int y=0;y<gaps.height;++y)for(int x=0;x<gaps.width;++x)if(!gaps.measured(gaps.direction(0,y),x))packed[size_t(y)*512+x]^=65535;
        gapKernel.frameRaw(0,packed.data(),v1.data(),false,2,8192.25);
        check("short fused gap values are never observations",std::memcmp(v0.data(),v1.data(),v0.size()*sizeof(float))==0);
    }
    std::fill(a.begin(),a.end(),0); a.front()=1; c.row(0,a.data(),b.data());
    check("no circular wrap",std::all_of(b.end()-10,b.end(),[](float x){return x==0;}));
    const ScanCorrection capped(g,e,0.04,1.5);
    for(size_t i=0;i<a.size();++i) a[i]=i%2?1:-1;
    capped.row(0,a.data(),b.data());
    check("gain bounded",std::all_of(b.begin(),b.end(),[](float x){return std::abs(x)<=1.50001;}));
    std::printf(failed?"%d failed\n":"all passed\n",failed);
    return failed?1:0;
}
