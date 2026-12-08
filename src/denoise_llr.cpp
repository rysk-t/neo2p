// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
#include "denoise_llr.h"
#include "linalg.h"
#include "motion_correct.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#if defined(NEO2P_HAVE_MKL) || defined(NEO2P_ACCELERATE)
#include <mkl_cblas.h>
#include <mkl_lapacke.h>
#endif

namespace neo2p::denoise {
namespace {
using core::motion::Fft2;
using core::motion::ThreadPool;
constexpr double pi = 3.14159265358979323846;

int power2(int n) { int p = 1; while (p < n) p *= 2; return p; }
int reflect(int i, int n) { if (n == 1) return 0; const int r = i % (2*n-2); return std::min(r, 2*n-2-r); }
struct Geometry {
    int h, w, ny, nx, half;
    size_t px, padded, freq;
    Geometry(int H, int W) : h(H), w(W), ny(power2(H)), nx(power2(W)), half(nx/2+1),
        px(size_t(h)*w), padded(size_t(ny)*nx), freq(size_t(ny)*half) {}
};
struct Correlation {
    double xy = 0, xx = 0, yy = 0;
    void add(double a, double b) { xy += a*b; xx += a*a; yy += b*b; }
    double value() const { return xx > 0 && yy > 0 ? xy/std::sqrt(xx*yy) : 0; }
};
struct Moments {
    double sum = 0, sq = 0;
    uint64_t n = 0;
    Correlation x, y, even, odd, dp, dm, t;
    void add(const float* a, const float* prev, int h, int w, int pitch) {
        for (int j = 0; j < h; ++j) for (int i = 0; i < w; ++i) {
            const size_t k = size_t(j)*pitch+i;
            const double v = a[k];
            sum += v; sq += v*v; ++n;
            if (i+1 < w) { const double b=a[k+1]; x.add(v,b); (j&1?odd:even).add(v,b); }
            if (j+1 < h) {
                y.add(v,a[k+pitch]);
                if (i+1 < w) dp.add(v,a[k+pitch+1]);
                if (i > 0) dm.add(v,a[k+pitch-1]);
            }
            if (prev) t.add(v,prev[k]);
        }
    }
    NoiseStats stats() const {
        return {n?std::max(0.,sq/n-(sum/n)*(sum/n)):0, x.value(),y.value(),even.value(),odd.value(),dp.value(),dm.value(),t.value(),n};
    }
    void merge(const Moments& a,bool swapParity=false) {
        sum+=a.sum;sq+=a.sq;n+=a.n;
        auto add=[](Correlation& u,const Correlation& v){u.xy+=v.xy;u.xx+=v.xx;u.yy+=v.yy;};
        add(x,a.x);add(y,a.y);add(even,swapParity?a.odd:a.even);add(odd,swapParity?a.even:a.odd);
        add(dp,a.dp);add(dm,a.dm);add(t,a.t);
    }
};

struct Transform {
    const Geometry& g;
    Fft2 fft;
    std::vector<float> buf;
    std::vector<Fft2::cf> spectrum;
    Transform(const Geometry& geo, bool own) : g(geo), buf(g.padded), spectrum(g.freq) {
        if (!fft.init(g.nx,g.ny,own)) throw std::runtime_error("FFT size not supported");
    }
    void pad(const float* a, const float* mean=nullptr, const float* sigma=nullptr) {
        for (int y=0;y<g.ny;++y) for (int x=0;x<g.nx;++x) {
            const size_t i=size_t(reflect(y,g.h))*g.w+reflect(x,g.w);
            buf[size_t(y)*g.nx+x]=(a[i]-(mean?mean[i]:0))/(sigma?sigma[i]:1);
        }
    }
    void forward() { fft.forwardReal(buf.data(),spectrum.data()); }
    void apply(const std::vector<float>& gain, float* out) {
        forward();
        for (size_t i=0;i<g.freq;++i) spectrum[i]*=gain[i];
        fft.inverseReal(spectrum.data(),out);
    }
    void inverseFilter(const float* a,const std::vector<float>& gain,float* out) {
        fft.forwardReal(a,spectrum.data());
        for (size_t i=0;i<g.freq;++i) spectrum[i]*=gain[i];
        fft.inverseReal(spectrum.data(),out);
    }
};

std::vector<int> samplePairs(int T,const std::vector<uint8_t>& valid,int n) {
    std::vector<int> pairs;
    for(int t=0;t+1<T;++t) if(valid[t]&&valid[t+1]) { pairs.push_back(t); ++t; }
    if(int(pairs.size())<=n) return pairs;
    std::vector<int> sampled;
    for(int i=0;i<n;++i) sampled.push_back(pairs[size_t((2LL*i+1)*pairs.size()/(2LL*n))]);
    return sampled;
}
void readFrame(const Read& read,int t,float* out,size_t px,bool valid) {
    if(!read(t,out)) throw std::runtime_error("cannot read frame "+std::to_string(t));
    if(valid && !std::all_of(out,out+px,[](float x){return std::isfinite(x);}))
        throw std::runtime_error("nonfinite value in valid frame "+std::to_string(t));
}

// Power is normalised by padded pixel count (white unit-variance noise has PSD 1).
// Smooth in frequency, preserving the symmetry of a real transform.
std::vector<double> smooth(const Geometry& g,const std::vector<double>& a) {
    std::vector<double> b(g.freq);
    for(int y=0;y<g.ny;++y) for(int x=0;x<g.half;++x) {
        double s=0;
        for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx) {
            int yy=(y+dy+g.ny)%g.ny, xx=(x+dx+g.nx)%g.nx;
            if(xx>g.nx/2) {xx=g.nx-xx; yy=(g.ny-yy)%g.ny;}
            s+=a[size_t(yy)*g.half+xx];
        }
        b[size_t(y)*g.half+x]=s/9;
    }
    return b;
}
struct NoiseModel { std::vector<float> white, unwhite; };
NoiseModel estimate(const Geometry& g,const Read& read,const std::vector<int>& pairs,const Options& o,ThreadPool& pool,Diagnostics& d) {
    const int n=int(pairs.size());
    Transform tr(g,o.ownOnly);
    std::vector<float> a(g.px),b(g.px),diff(size_t(n)*g.px);
    std::vector<double> rawP(g.freq),obsP(g.freq),unitP(g.freq);
    std::vector<std::complex<double>> obsMean(g.freq);
    Moments raw, whitened;
    for(int k=0;k<n;++k) {
        readFrame(read,pairs[k],a.data(),g.px,true); readFrame(read,pairs[k]+1,b.data(),g.px,true);
        for(const auto* f:{a.data(),b.data()}) if(o.method==Method::Wiener) {
            tr.pad(f); tr.forward();
            for(size_t j=0;j<g.freq;++j) {const std::complex<double> c=tr.spectrum[j]; obsMean[j]+=c; obsP[j]+=std::norm(c);}
        }
        float* df=diff.data()+size_t(k)*g.px;
        for(size_t i=0;i<g.px;++i) df[i]=(b[i]-a[i])*float(1/std::sqrt(2.));
        raw.add(df,nullptr,g.h,g.w,g.w);
        if(o.method==Method::Wiener) {tr.pad(df); tr.forward(); for(size_t j=0;j<g.freq;++j) rawP[j]+=std::norm(tr.spectrum[j]);}
    }
    d.differences=raw.stats(); d.sigma.resize(g.px);
    std::vector<float> secondMoment(g.px);
    std::vector<uint64_t> zeroMads(pool.size());
    // Median of the mean squared differences in blocks of about 16 pairs. The MAD of
    // individual differences can vanish for a pixel with intermittent photon counts (TIFF
    // and int16 data); using that value alone lets these pixels dominate the global PSD.
    // The block median estimates a typical second moment while resisting a minority of
    // event-contaminated blocks. Use the larger of it and the Gaussian-calibrated MAD.
    const int groups=std::max(1,n/16);
    const int nw=std::min<int>(pool.size(),int(g.px));
    pool.run(nw,[&](int k){
        std::vector<float> sample(n);
        std::vector<double> means(groups);
        for(size_t i=k;i<g.px;i+=nw) {
            if(o.cancel&&*o.cancel)throw std::runtime_error("Canceled");
            for(int j=0;j<n;++j) sample[j]=std::abs(diff[size_t(j)*g.px+i]);
            double total=0;
            for(int b=0;b<groups;++b) {
                const int lo=b*n/groups,hi=(b+1)*n/groups;
                double sq=0;for(int j=lo;j<hi;++j)sq+=double(sample[j])*sample[j];
                means[b]=sq/(hi-lo);total+=sq;
            }
            std::nth_element(sample.begin(),sample.begin()+n/2,sample.end());
            float med=sample[n/2];
            if(!(n&1)) med=(med+*std::max_element(sample.begin(),sample.begin()+n/2))/2;
            if(med==0)++zeroMads[k];
            std::nth_element(means.begin(),means.begin()+groups/2,means.end());
            double var=means[groups/2];
            if(!(groups&1))var=(var+*std::max_element(means.begin(),means.begin()+groups/2))/2;
            // Very sparse nonzero samples can even make the block median zero. In that
            // case use the empirical second moment (rather than amplify the rare samples).
            if(var==0)var=total/n;
            d.sigma[i]=float(std::max(double(med)/0.67448975,std::sqrt(var)));
            secondMoment[i]=float(total/n);
        }
    });
    d.zeroMadPixels=std::accumulate(zeroMads.begin(),zeroMads.end(),uint64_t(0));
    // Quantised or constant pixels can have zero MAD. Avoid a singular rescaling.
    std::vector<float> positive;
    for(float v:d.sigma) if(v>0) positive.push_back(v);
    float floor=1;
    if(!positive.empty()) {std::nth_element(positive.begin(),positive.begin()+positive.size()/2,positive.end()); floor=std::max(1e-12f,0.1f*positive[positive.size()/2]);}
    for(float& v:d.sigma) v=std::max(v,floor);
    for(size_t i=0;i<g.px;++i) secondMoment[i]=float(double(secondMoment[i])/(double(d.sigma[i])*d.sigma[i]));
    std::sort(secondMoment.begin(),secondMoment.end());
    const auto q=[&](double p){return double(secondMoment[size_t(p*(g.px-1))]);};
    d.scaledVarianceP10=q(.1);d.scaledVarianceP50=q(.5);d.scaledVarianceP90=q(.9);d.scaledVarianceP99=q(.99);
    for(int k=0;k<n;++k) {
        if(o.cancel&&*o.cancel)throw std::runtime_error("Canceled");
        tr.pad(diff.data()+size_t(k)*g.px,nullptr,d.sigma.data());
        // Keep the full second moment of the scaled differences. Clipping at a fixed
        // number of MADs can badly underestimate the PSD on intermittent/quantised data.
        tr.forward();
        for(size_t j=0;j<g.freq;++j) unitP[j]+=std::norm(tr.spectrum[j]);
    }
    unitP=smooth(g,unitP);
    d.psd.resize(g.freq); NoiseModel m; m.white.resize(g.freq); m.unwhite.resize(g.freq);
    for(size_t j=0;j<g.freq;++j) {
        // A fixed floor caps the whitening gain on spectral nulls. No normalisation of the measured power to unity.
        d.psd[j]=float(std::max(0.01,unitP[j]/(double(n)*g.padded)));
        m.unwhite[j]=std::sqrt(d.psd[j]); m.white[j]=1/m.unwhite[j];
    }
    for(int k=0;k<n;++k) {
        if(o.cancel&&*o.cancel)throw std::runtime_error("Canceled");
        tr.pad(diff.data()+size_t(k)*g.px,nullptr,d.sigma.data()); tr.apply(m.white,tr.buf.data());
        whitened.add(tr.buf.data(),nullptr,g.h,g.w,g.nx);
    }
    d.whitenedDifferences=whitened.stats();
    if(o.method==Method::Wiener) {
        for(size_t j=0;j<g.freq;++j) obsP[j]=std::max(0.,obsP[j]/(2*n)-std::norm(obsMean[j]/double(2*n)));
        obsP=smooth(g,obsP); rawP=smooth(g,rawP); d.wienerGain.resize(g.freq);
        for(size_t j=0;j<g.freq;++j) d.wienerGain[j]=obsP[j]>0?float(std::clamp(1-rawP[j]/(n*obsP[j]),0.,1.)):0;
        d.wienerGain[0]=1; // spatial DC in physical fluorescence units
    }
    return m;
}

// Patches are coloured so members of one batch never intersect. Accumulation order is fixed,
// independently of worker count, without per-worker copies of the full output movie.
std::vector<std::vector<int>> bands(int dim,int side,int step) {
    std::vector<int> starts{0};
    while(starts.back()+side<dim) starts.push_back(std::min(starts.back()+step,dim-side));
    std::vector<std::vector<int>> groups;
    for(int s:starts) {
        auto it=std::find_if(groups.begin(),groups.end(),[&](const auto& b){return b.back()+side<=s;});
        if(it==groups.end()) groups.push_back({s}); else it->push_back(s);
    }
    return groups;
}

bool localMode(Whitening w){return w==Whitening::PatchAnalytic||w==Whitening::PatchGrouped;}
bool groupedMode(Whitening w){return w==Whitening::MotionGrouped||w==Whitening::PatchGrouped;}
bool motionMode(Whitening w){return w!=Whitening::Global&&w!=Whitening::Parity;}
struct Fractions {
    float y=0,x=0,gy=0,gx=0;
    explicit Fractions(ShiftYX shift) {
        if(!std::isfinite(shift[0])||!std::isfinite(shift[1]))throw std::runtime_error("nonfinite motion shift");
        y=std::abs(shift[0]-std::round(shift[0]));x=std::abs(shift[1]-std::round(shift[1]));
        gy=2*y*(1-y);gx=2*x*(1-x);
    }
    int group(int bins)const{return std::clamp(int(std::lround(y*2*(bins-1))),0,bins-1)*bins+
        std::clamp(int(std::lround(x*2*(bins-1))),0,bins-1);}
};
struct DifferenceSet {
    std::vector<int> times;std::vector<uint8_t> base;std::vector<float> data;
};
DifferenceSet moreDifferences(const Geometry& g,const Read& read,const std::vector<int>& pairs,
                              const std::vector<uint8_t>& valid,const Options& o,const Diagnostics& d) {
    DifferenceSet ds;ds.times=pairs;
    // More pairs for empirical groups, but use precisely the original pairs for
    // the global scale and average transfer. Limit extra I/O and temporary memory.
    if(groupedMode(o.whitening)) {
        auto extra=samplePairs(int(valid.size()),valid,std::max(o.noisePairs,512));
        ds.times.insert(ds.times.end(),extra.begin(),extra.end());std::sort(ds.times.begin(),ds.times.end());
        ds.times.erase(std::unique(ds.times.begin(),ds.times.end()),ds.times.end());
    }
    ds.base.resize(ds.times.size());ds.data.resize(ds.times.size()*g.px);
    std::vector<float> a(g.px),b(g.px);
    for(size_t k=0;k<ds.times.size();++k) {
        int t=ds.times[k];ds.base[k]=std::binary_search(pairs.begin(),pairs.end(),t);
        readFrame(read,t,a.data(),g.px,true);readFrame(read,t+1,b.data(),g.px,true);
        float* p=ds.data.data()+k*g.px;
        for(size_t i=0;i<g.px;++i)p[i]=((b[i]-a[i])*float(1/std::sqrt(2.)))/d.sigma[i];
    }
    return ds;
}
struct Support {
    uint64_t pairs=0,groups=0,frames=0,fallback=0;
    void add(const Support& b){pairs+=b.pairs;groups+=b.groups;frames+=b.frames;fallback+=b.fallback;}
};

// Bilinear power |H_f|^2 = (1-gx*(1-cos kx))*(1-gy*(1-cos ky)).
// Mean transfer is evaluated on both endpoints of the exact input difference
// pairs. The empirical pooled spectrum divided by that transfer retains other
// (non-motion) stationary correlations. The local finite-window periodogram
// uses the lag-one Bartlett factor 1-1/side, since opposite patch edges are not
// adjacent observations. It is an approximation for a varying nonrigid field.
struct SpectrumModel {
    int nx=0,ny=0,half=0,bins=0;
    std::vector<Fractions> fractions;
    std::vector<float> dx,dy,baseRatio;
    std::vector<std::vector<float>> groupPSD;
    std::vector<int> counts;
    double transfer(const Fractions& f,int x,int y)const{return std::max(0.,(1.-f.gx*dx[x])*(1.-f.gy*dy[y]));}
    const float* groupAt(int t)const {if(groupPSD.empty())return nullptr;const auto& p=groupPSD[fractions[t].group(bins)];return p.empty()?nullptr:p.data();}
    float analytic(const Fractions& f,int x,int y,size_t j)const{return float(std::max(.01,double(baseRatio[j])*transfer(f,x,y)));}
    void gain(int t,std::vector<float>& out,bool inverse=false)const {
        out.resize(baseRatio.size());const auto& f=fractions[t];const float* group=groupAt(t);
        for(int y=0;y<ny;++y)for(int x=0;x<half;++x){const size_t j=size_t(y)*half+x;const float v=std::sqrt(group?group[j]:analytic(f,x,y,j));out[j]=inverse?v:1/v;}
    }
    void pairGain(int t,std::vector<float>& out)const {
        out.resize(baseRatio.size());const float* a=groupAt(t),*b=groupAt(t+1);const auto& fa=fractions[t];const auto& fb=fractions[t+1];
        for(int y=0;y<ny;++y)for(int x=0;x<half;++x){const size_t j=size_t(y)*half+x;out[j]=1/std::sqrt(((a?a[j]:analytic(fa,x,y,j))+(b?b[j]:analytic(fb,x,y,j)))*.5f);}
    }
};

void regionInput(Transform& tr,const Geometry& full,const float* a,int y0,int x0,bool local) {
    if(!local){tr.pad(a);return;}
    if(tr.g.ny==tr.g.h&&tr.g.nx==tr.g.w) {
        for(int y=0;y<tr.g.h;++y)std::copy_n(a+size_t(y0+y)*full.w+x0,tr.g.w,tr.buf.data()+size_t(y)*tr.g.w);
        return;
    }
    for(int y=0;y<tr.g.ny;++y)for(int x=0;x<tr.g.nx;++x)
        tr.buf[size_t(y)*tr.g.nx+x]=a[size_t(y0+reflect(y,tr.g.h))*full.w+x0+reflect(x,tr.g.w)];
}
SpectrumModel motionSpectrum(const Geometry& full,const Geometry& region,int y0,int x0,bool local,
                             const DifferenceSet& ds,const std::vector<uint8_t>& valid,const Options& o,const Diagnostics& d,
                             Moments& white,Support& support) {
    SpectrumModel model;model.nx=region.nx;model.ny=region.ny;model.half=region.half;model.bins=o.motionBins;
    const bool grouped=groupedMode(o.whitening);
    // Patch centre in the output coordinate system: the same point used in
    // the block-shift interpolation, not the rigid shift plus the block shift.
    const float cy=y0+(region.h-1)*.5f,cx=x0+(region.w-1)*.5f;
    model.fractions.reserve(valid.size());for(int t=0;t<int(valid.size());++t) {
        // Missing-frame shifts, like the missing pixels, may be undefined.
        model.fractions.emplace_back(valid[t]?(local&&o.motionAt?o.motionAt(t,cy,cx):o.motion[size_t(t)]):ShiftYX{0,0});
    }
    model.dx.resize(region.half);model.dy.resize(region.ny);
    const double tx=local?1.-1./region.w:1.,ty=local?1.-1./region.h:1.;
    for(int x=0;x<region.half;++x)model.dx[x]=float(1-tx*std::cos(2*pi*x/region.nx));
    for(int y=0;y<region.ny;++y)model.dy[y]=float(1-ty*std::cos(2*pi*y/region.ny));
    double gx=0,gy=0,gxy=0;int nb=0;
    for(size_t k=0;k<ds.times.size();++k)if(ds.base[k]) {
        for(int t:{ds.times[k],ds.times[k]+1}){const auto& f=model.fractions[t];gx+=f.gx;gy+=f.gy;gxy+=f.gx*f.gy;++nb;}
    }
    gx/=nb;gy/=nb;gxy/=nb;
    const int groups=grouped?o.motionBins*o.motionBins:0;
    std::vector<std::vector<double>> power(groups);model.counts.assign(groups,0);
    std::vector<double> pooled(local?region.freq:0);
    Transform tr(region,o.ownOnly);
    for(size_t k=0;k<ds.times.size();++k) {
        const int t=ds.times[k],a=grouped?model.fractions[t].group(o.motionBins):-1,b=grouped?model.fractions[t+1].group(o.motionBins):-2;
        const bool groupMatch=grouped&&a==b;
        if(!(local&&ds.base[k])&&!groupMatch)continue;
        regionInput(tr,full,ds.data.data()+k*full.px,y0,x0,local);tr.forward();
        if(local&&ds.base[k])for(size_t j=0;j<region.freq;++j)pooled[j]+=std::norm(tr.spectrum[j]);
        if(groupMatch) {
            if(power[a].empty())power[a].resize(region.freq);
            ++model.counts[a];for(size_t j=0;j<region.freq;++j)power[a][j]+=std::norm(tr.spectrum[j]);
        }
    }
    if(local)pooled=smooth(region,pooled);
    model.baseRatio.resize(region.freq);
    for(int y=0;y<region.ny;++y)for(int x=0;x<region.half;++x) {
        const size_t j=size_t(y)*region.half+x;
        const double mean=1-gx*model.dx[x]-gy*model.dy[y]+gxy*model.dx[x]*model.dy[y];
        const double base=local?std::max(.01,pooled[j]/(double(nb/2)*region.padded)):d.psd[j];
        model.baseRatio[j]=float(base/std::max(.0001,mean));
    }
    model.groupPSD.resize(groups);
    for(int k=0;k<groups;++k) {
        support.pairs+=model.counts[k];if(model.counts[k]<o.minGroupPairs)continue;
        ++support.groups;auto p=smooth(region,power[k]);model.groupPSD[k].resize(region.freq);
        for(size_t j=0;j<region.freq;++j)model.groupPSD[k][j]=float(std::max(.01,p[j]/(double(model.counts[k])*region.padded)));
    }
    if(grouped)for(int t=0;t<int(valid.size());++t)if(valid[t]) {
        if(model.groupPSD[model.fractions[t].group(o.motionBins)].empty())++support.fallback;else ++support.frames;
    }
    // Pair-wise conditional covariance diagnostics on the original sample pairs.
    // Different shifts at the two endpoints: use their average noise spectrum.
    std::vector<float> gain;
    for(size_t k=0;k<ds.times.size();++k)if(ds.base[k]) {
        regionInput(tr,full,ds.data.data()+k*full.px,y0,x0,local);model.pairGain(ds.times[k],gain);
        tr.apply(gain,tr.buf.data());white.add(tr.buf.data(),nullptr,region.h,region.w,region.nx);
    }
    return model;
}

struct ParityFilter {
    Geometry g;Transform tr;
    ParityFilter(const Geometry& full,bool own):g(full.ny/2,full.nx),tr(g,own) {}
    void apply(const float* in,const std::array<std::vector<float>,2>& gains,float* out) {
        for(int p=0;p<2;++p) {
            for(int y=0;y<g.ny;++y)std::copy_n(in+size_t(2*y+p)*g.nx,g.nx,tr.buf.data()+size_t(y)*g.nx);
            tr.apply(gains[p],tr.buf.data());
            for(int y=0;y<g.ny;++y)std::copy_n(tr.buf.data()+size_t(y)*g.nx,g.nx,out+size_t(2*y+p)*g.nx);
        }
    }
};
struct LocalPatch {int y=0,x=0;SpectrumModel model;};
struct AdaptiveNoise {
    SpectrumModel motion;
    std::array<std::vector<float>,2> parityWhite,parityInverse;
    std::vector<LocalPatch> patches;std::vector<std::vector<int>> batches;
};
AdaptiveNoise makeAdaptive(const Geometry& g,const Read& read,const std::vector<int>& pairs,const std::vector<uint8_t>& valid,
                           const Options& o,ThreadPool& pool,Diagnostics& d) {
    AdaptiveNoise a;auto ds=moreDifferences(g,read,pairs,valid,o,d);Moments white;Support support;
    if(o.whitening==Whitening::Parity) {
        Geometry pg(g.ny/2,g.nx);Transform tr(pg,o.ownOnly),full(g,o.ownOnly);
        for(int p=0;p<2;++p) {
            std::vector<double> power(pg.freq);
            for(size_t k=0;k<ds.times.size();++k) {
                full.pad(ds.data.data()+k*g.px);
                for(int y=0;y<pg.ny;++y)std::copy_n(full.buf.data()+size_t(2*y+p)*g.nx,g.nx,tr.buf.data()+size_t(y)*g.nx);
                tr.forward();for(size_t j=0;j<pg.freq;++j)power[j]+=std::norm(tr.spectrum[j]);
            }
            power=smooth(pg,power);a.parityWhite[p].resize(pg.freq);a.parityInverse[p].resize(pg.freq);
            for(size_t j=0;j<pg.freq;++j){a.parityInverse[p][j]=float(std::sqrt(std::max(.01,power[j]/(ds.times.size()*double(pg.padded)))));a.parityWhite[p][j]=1/a.parityInverse[p][j];}
        }
        ParityFilter filter(g,o.ownOnly);
        for(size_t k=0;k<ds.times.size();++k){full.pad(ds.data.data()+k*g.px);filter.apply(full.buf.data(),a.parityWhite,full.buf.data());white.add(full.buf.data(),nullptr,g.h,g.w,g.nx);}
    } else if(localMode(o.whitening)) {
        const int side=o.patch,step=o.stride?o.stride:side/2;
        const auto ys=bands(g.h,side,step),xs=bands(g.w,side,step);
        for(const auto& yg:ys)for(const auto& xg:xs){a.batches.emplace_back();for(int y:yg)for(int x:xg){a.batches.back().push_back(int(a.patches.size()));a.patches.push_back({y,x,{}});}}
        Geometry pg(side,side);std::vector<Moments> moments(a.patches.size());std::vector<Support> supports(a.patches.size());
        pool.run(int(a.patches.size()),[&](int k){auto& p=a.patches[k];p.model=motionSpectrum(g,pg,p.y,p.x,true,ds,valid,o,d,moments[k],supports[k]);});
        for(size_t k=0;k<a.patches.size();++k){white.merge(moments[k],a.patches[k].y&1);support.add(supports[k]);}
        d.adaptivePatches=int(a.patches.size());
    } else a.motion=motionSpectrum(g,g,0,0,false,ds,valid,o,d,white,support);
    d.adaptiveDifferences=white.stats();d.groupedPairs=support.pairs;d.supportedGroups=support.groups;d.groupedFrames=support.frames;d.fallbackFrames=support.fallback;
    return a;
}
struct FitStats { int rank=0; double sigma2=0, sure=0; };

// Eigenvalues of the smaller Gram matrix (ascending); centered data have one known
// null mode if the time dimension is the smaller one. Work in float on MKL,
// with the built-in double algebra as the portable / precision reference path.
void eig(const std::vector<float>& X,int T,int P,bool own,std::vector<float>& U,std::vector<float>& l) {
    const bool time=T<=P;
    const int q=std::min(T,P), k=std::max(T,P);
    U.resize(size_t(q)*q); l.resize(q);
#ifdef NEO2P_HAVE_MKL
    if(!own) {
        std::vector<float> G(size_t(q)*q);
        cblas_ssyrk(CblasRowMajor,CblasUpper,time?CblasNoTrans:CblasTrans,q,k,1,X.data(),P,0,G.data(),q);
        lapack_int found=0; std::vector<lapack_int> support(size_t(2)*q);
        if(LAPACKE_ssyevr(LAPACK_ROW_MAJOR,'V','A','U',q,G.data(),q,0,0,1,q,0,&found,l.data(),U.data(),q,support.data())!=0 || found!=q)
            throw std::runtime_error("LLR eigen decomposition failed");
        return;
    }
#endif
    std::vector<double> x(size_t(q)*k),g(size_t(q)*q),u(size_t(q)*q),w(q);
    if(time) std::copy(X.begin(),X.end(),x.begin());
    else for(int t=0;t<T;++t) for(int p=0;p<P;++p) x[size_t(p)*T+t]=X[size_t(t)*P+p];
#if defined(NEO2P_ACCELERATE)
    if(!own) {
        cblas_dsyrk(CblasRowMajor,CblasUpper,CblasNoTrans,q,k,1,x.data(),k,0,g.data(),q);
        lapack_int found=0; std::vector<lapack_int> support(size_t(2)*q);
        if(LAPACKE_dsyevr(LAPACK_ROW_MAJOR,'V','I','U',q,g.data(),q,0,0,1,q,0,&found,w.data(),u.data(),q,support.data())!=0 || found!=q)
            throw std::runtime_error("LLR eigen decomposition failed");
    } else
#endif
    {
        (void)own;
        la::gram(x.data(),q,k,g.data());
        if(la::topEigen(g.data(),q,q,u.data(),w.data())!=q) throw std::runtime_error("LLR eigen decomposition failed");
    }
    std::copy(w.begin(),w.end(),l.begin()); std::copy(u.begin(),u.end(),U.begin());
}

FitStats fit(std::vector<float>& X,int T,int P,const Options& o,std::vector<float>& R) {
    const int q=std::min(T,P), m=std::min(T-1,P), n=std::max(T-1,P), offset=q-m;
    R.assign(X.size(),0);
    if(m==0) return {};
    std::vector<float> U,l;
    eig(X,T,P,o.ownOnly,U,l);
    for(float& v:l) v=std::max(v,0.f);
    // Veraart et al., NeuroImage 142 (2016) 394-406, eqs. 10-12. Raw Gram
    // eigenvalues have the factor n that cancels in the comparison of the two estimates.
    double sum=0; for(int i=offset;i<q;++i) sum+=l[i];
    int bulk=m;
    while(bulk>1 && sum/bulk<(l[offset+bulk-1]-l[offset])/(4*std::sqrt(double(bulk)/n))) {
        --bulk; sum-=l[offset+bulk];
    }
    FitStats st; st.sigma2=std::max(0.,sum/(double(bulk)*n));
    std::vector<double> a(q),deriv(q);
    for(int i=offset;i<q;++i) {
        const double v=l[i];
        if(o.method==Method::MpHard) {
            if(i>=offset+bulk && v>0) a[i]=deriv[i]=1;
        } else {
            // Gavish-Donoho Frobenius shrinker for unit noise in the whitened space.
            const double edge=std::sqrt(double(m))+std::sqrt(double(n));
            if(v>edge*edge) {
                a[i]=std::sqrt(std::max(0.,(v-m-n)*(v-m-n)-4.*m*n))/v;
                if(a[i]>0) deriv[i]=(1-std::pow(double(n-m)/v,2))/a[i];
            }
        }
        if(a[i]>0) ++st.rank;
    }
    // Spectral Stein divergence (Candes, Sing-Long & Trzasko 2013). For the
    // discontinuous hard rule this is only a local-divergence risk proxy, not unbiased SURE.
    double err=0,div=0;
    for(int i=offset;i<q;++i) {
        err+=l[i]*(1-a[i])*(1-a[i]); div+=deriv[i]+(n-m)*a[i];
        for(int j=offset;j<i;++j) {
            const double gap=double(l[i])-l[j];
            if(gap>1e-8*std::max(1.f,l[i])) div+=2*(l[i]*a[i]-l[j]*a[j])/gap;
            else div+=0.5*(a[i]+deriv[i]+a[j]+deriv[j]);
        }
    }
    st.sure=(err+2*div)/(double(m)*n)-1;
    if(!st.rank) return st;
    const int r=st.rank;
    std::vector<float> V(size_t(q)*r),C(size_t(r)*std::max(P,T));
    for(int i=0;i<q;++i) for(int j=0;j<r;++j) V[size_t(i)*r+j]=U[size_t(i)*q+q-r+j];
#if defined(NEO2P_HAVE_MKL) || defined(NEO2P_ACCELERATE)
    if(!o.ownOnly) {
        if(T<=P) {
            cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,r,P,T,1,V.data(),r,X.data(),P,0,C.data(),P);
            for(int j=0;j<r;++j) for(int p=0;p<P;++p) C[size_t(j)*P+p]*=float(a[q-r+j]);
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,T,P,r,1,V.data(),r,C.data(),P,0,R.data(),P);
        } else {
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,T,r,P,1,X.data(),P,V.data(),r,0,C.data(),r);
            for(int t=0;t<T;++t) for(int j=0;j<r;++j) C[size_t(t)*r+j]*=float(a[q-r+j]);
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,T,P,r,1,C.data(),r,V.data(),r,0,R.data(),P);
        }
        return st;
    }
#endif
    if(T<=P) {
        for(int j=0;j<r;++j) for(int p=0;p<P;++p) {
            double c=0; for(int t=0;t<T;++t) c+=double(V[size_t(t)*r+j])*X[size_t(t)*P+p];
            C[size_t(j)*P+p]=float(c*a[q-r+j]);
        }
        for(int t=0;t<T;++t) for(int p=0;p<P;++p) {
            double c=0; for(int j=0;j<r;++j) c+=double(V[size_t(t)*r+j])*C[size_t(j)*P+p]; R[size_t(t)*P+p]=float(c);
        }
    } else {
        for(int t=0;t<T;++t) for(int j=0;j<r;++j) {
            double c=0; for(int p=0;p<P;++p) c+=double(X[size_t(t)*P+p])*V[size_t(p)*r+j]; C[size_t(t)*r+j]=float(c*a[q-r+j]);
        }
        for(int t=0;t<T;++t) for(int p=0;p<P;++p) {
            double c=0; for(int j=0;j<r;++j) c+=double(C[size_t(t)*r+j])*V[size_t(p)*r+j]; R[size_t(t)*P+p]=float(c);
        }
    }
    return st;
}

void patches(const Geometry& g,const Options& o,int T,const std::vector<float>& white,std::vector<float>& rec,ThreadPool& pool,Diagnostics& d) {
    const int ph=std::min(o.patch,g.ny),pw=std::min(o.patch,g.nx),P=ph*pw,step=o.stride?o.stride:o.patch/2;
    const auto ys=bands(g.ny,ph,std::min(step,ph)),xs=bands(g.nx,pw,std::min(step,pw));
    std::vector<float> weight(P),norm(g.padded);
    for(int y=0;y<ph;++y) for(int x=0;x<pw;++x) weight[y*pw+x]=float(std::pow(std::sin(pi*(y+0.5)/ph)*std::sin(pi*(x+0.5)/pw),2));
    rec.assign(white.size(),0);
    for(const auto& yg:ys) for(const auto& xg:xs) {
        const int count=int(yg.size()*xg.size());
        std::vector<FitStats> stats(count);
        pool.run(count,[&](int k){
            if(o.cancel&&*o.cancel)throw std::runtime_error("Canceled");
            const int y0=yg[k/xg.size()],x0=xg[k%xg.size()];
            std::vector<float> X(size_t(T)*P),R;
            for(int t=0;t<T;++t) for(int y=0;y<ph;++y)
                std::copy_n(white.data()+size_t(t)*g.padded+size_t(y0+y)*g.nx+x0,pw,X.data()+size_t(t)*P+y*pw);
            stats[k]=fit(X,T,P,o,R);
            for(int y=0;y<ph;++y) for(int x=0;x<pw;++x) norm[size_t(y0+y)*g.nx+x0+x]+=weight[y*pw+x];
            for(int t=0;t<T;++t) for(int y=0;y<ph;++y) for(int x=0;x<pw;++x)
                rec[size_t(t)*g.padded+size_t(y0+y)*g.nx+x0+x]+=weight[y*pw+x]*R[size_t(t)*P+y*pw+x];
        });
        for(const auto& s:stats) {
            d.rankMin=d.patches?std::min(d.rankMin,s.rank):s.rank; d.rankMax=std::max(d.rankMax,s.rank);
            ++d.patches; d.rankMean+=s.rank; d.localNoiseVariance+=s.sigma2; d.sure+=s.sure;
        }
    }
    pool.run(T,[&](int t){float* p=rec.data()+size_t(t)*g.padded; for(size_t i=0;i<g.padded;++i) p[i]/=norm[i];});
}

void centerWhite(std::vector<float>& x,int T,size_t P,std::vector<float>& mean) {
    // A frame-dependent whitening matrix does not commute with temporal
    // centring. Restore this second mean after fitting; do not discard it as
    // a component (the T-1 degrees of freedom in fit() rely on centring).
    std::vector<double> sum(P);mean.resize(P);
    for(int t=0;t<T;++t)for(size_t p=0;p<P;++p)sum[p]+=x[size_t(t)*P+p];
    for(size_t p=0;p<P;++p)mean[p]=float(sum[p]/T);
    for(int t=0;t<T;++t)for(size_t p=0;p<P;++p)x[size_t(t)*P+p]-=mean[p];
}
void recordFit(Diagnostics& d,const FitStats& s) {
    d.rankMin=d.patches?std::min(d.rankMin,s.rank):s.rank;d.rankMax=std::max(d.rankMax,s.rank);
    ++d.patches;d.rankMean+=s.rank;d.localNoiseVariance+=s.sigma2;d.sure+=s.sure;
}

void localAdaptiveChunk(const Geometry& g,const Options& o,const AdaptiveNoise& a,int start,const std::vector<float>& raw,
                        const std::vector<int>& keep,const std::vector<float>& mean,std::vector<float>& out,ThreadPool& pool,Diagnostics& d) {
    const int T=int(keep.size()),side=o.patch,P=side*side;
    Geometry pg(side,side);std::vector<float> weight(P),norm(g.px);
    for(int y=0;y<side;++y)for(int x=0;x<side;++x)weight[y*side+x]=float(std::pow(std::sin(pi*(y+.5)/side)*std::sin(pi*(x+.5)/side),2));
    for(int t:keep)std::fill_n(out.data()+size_t(t)*g.px,g.px,0.f);
    // The same disjoint colour batches as the original LLR, but apply the
    // inverse transform before putting patches together in physical space.
    for(const auto& batch:a.batches) {
        std::vector<FitStats> stats(batch.size());
        pool.run(int(batch.size()),[&](int k){
            const auto& patch=a.patches[batch[k]];const int y0=patch.y,x0=patch.x;
            Transform tr(pg,o.ownOnly);std::vector<float> X(size_t(T)*P),R,whiteMean,gain;
            for(int t=0;t<T;++t) {
                const float* p=raw.data()+size_t(keep[t])*g.px;
                for(int y=0;y<side;++y)for(int x=0;x<side;++x){const size_t i=size_t(y0+y)*g.w+x0+x;tr.buf[y*side+x]=(p[i]-mean[i])/d.sigma[i];}
                patch.model.gain(start+keep[t],gain);tr.apply(gain,X.data()+size_t(t)*P);
            }
            centerWhite(X,T,P,whiteMean);stats[k]=fit(X,T,P,o,R);
            for(int y=0;y<side;++y)for(int x=0;x<side;++x)norm[size_t(y0+y)*g.w+x0+x]+=weight[y*side+x];
            for(int t=0;t<T;++t) {
                float* r=R.data()+size_t(t)*P;for(int i=0;i<P;++i)r[i]+=whiteMean[i];
                patch.model.gain(start+keep[t],gain,true);tr.inverseFilter(r,gain,tr.buf.data());
                float* p=out.data()+size_t(keep[t])*g.px;
                for(int y=0;y<side;++y)for(int x=0;x<side;++x)p[size_t(y0+y)*g.w+x0+x]+=weight[y*side+x]*tr.buf[y*side+x];
            }
        });
        for(const auto& s:stats)recordFit(d,s);
    }
    pool.run(T,[&](int t){float* p=out.data()+size_t(keep[t])*g.px;for(size_t i=0;i<g.px;++i)p[i]=mean[i]+d.sigma[i]*(p[i]/norm[i]);});
}

void adaptiveChunk(const Geometry& g,const Options& o,const AdaptiveNoise& a,int start,const std::vector<float>& raw,
                   const std::vector<int>& keep,std::vector<float>& out,ThreadPool& pool,Diagnostics& d) {
    out=raw;if(keep.size()<2)return;
    const int T=int(keep.size()),nw=std::min(T,pool.size());
    std::vector<double> acc(g.px);std::vector<float> mean(g.px);
    for(int k:keep)for(size_t i=0;i<g.px;++i)acc[i]+=raw[size_t(k)*g.px+i];
    for(size_t i=0;i<g.px;++i)mean[i]=float(acc[i]/T);
    if(localMode(o.whitening)){localAdaptiveChunk(g,o,a,start,raw,keep,mean,out,pool,d);return;}
    const bool parity=o.whitening==Whitening::Parity;
    std::vector<float> white(size_t(T)*g.padded),rec,wm;
    pool.run(nw,[&](int w){
        Transform tr(g,o.ownOnly);std::unique_ptr<ParityFilter> pf;if(parity)pf=std::make_unique<ParityFilter>(g,o.ownOnly);
        std::vector<float> gain;
        for(int t=w;t<T;t+=nw) {
            tr.pad(raw.data()+size_t(keep[t])*g.px,mean.data(),d.sigma.data());
            if(parity)pf->apply(tr.buf.data(),a.parityWhite,white.data()+size_t(t)*g.padded);
            else {a.motion.gain(start+keep[t],gain);tr.apply(gain,white.data()+size_t(t)*g.padded);}
        }
    });
    if(!parity)centerWhite(white,T,g.padded,wm);
    patches(g,o,T,white,rec,pool,d);std::vector<float>().swap(white);
    pool.run(nw,[&](int w){
        Transform tr(g,o.ownOnly);std::unique_ptr<ParityFilter> pf;if(parity)pf=std::make_unique<ParityFilter>(g,o.ownOnly);
        std::vector<float> gain;
        for(int t=w;t<T;t+=nw) {
            float* r=rec.data()+size_t(t)*g.padded;
            if(parity)pf->apply(r,a.parityInverse,tr.buf.data());
            else {for(size_t i=0;i<g.padded;++i)r[i]+=wm[i];a.motion.gain(start+keep[t],gain,true);tr.inverseFilter(r,gain,tr.buf.data());}
            float* p=out.data()+size_t(keep[t])*g.px;
            for(int y=0;y<g.h;++y)for(int x=0;x<g.w;++x){size_t i=size_t(y)*g.w+x;p[i]=mean[i]+d.sigma[i]*tr.buf[size_t(y)*g.nx+x];}
        }
    });
}

void filterChunk(const Geometry& g,const Options& o,const NoiseModel& m,const std::vector<float>& raw,
                 const std::vector<int>& keep,std::vector<float>& out,ThreadPool& pool,Diagnostics& d) {
    out=raw;
    if(o.method==Method::None || keep.size()<2) return;
    const int T=int(keep.size());
    const bool llr=o.method!=Method::Wiener;
    std::vector<double> accum(g.px);
    for(int k:keep) for(size_t i=0;i<g.px;++i) accum[i]+=raw[size_t(k)*g.px+i];
    std::vector<float> mean(g.px);
    for(size_t i=0;i<g.px;++i) mean[i]=float(accum[i]/T);
    const int nw=std::min(T,pool.size());
    std::vector<float> white(llr?size_t(T)*g.padded:0),rec;
    pool.run(nw,[&](int w){
        Transform tr(g,o.ownOnly);
        for(int t=w;t<T;t+=nw) {
            if(o.cancel&&*o.cancel)throw std::runtime_error("Canceled");
            tr.pad(raw.data()+size_t(keep[t])*g.px,mean.data(),llr?d.sigma.data():nullptr);
            if(llr) tr.apply(m.white,white.data()+size_t(t)*g.padded);
            else {
                tr.apply(d.wienerGain,tr.buf.data());
                float* p=out.data()+size_t(keep[t])*g.px;
                for(int y=0;y<g.h;++y) for(int x=0;x<g.w;++x) p[size_t(y)*g.w+x]=mean[size_t(y)*g.w+x]+tr.buf[size_t(y)*g.nx+x];
            }
        }
    });
    if(!llr) return;
    patches(g,o,T,white,rec,pool,d);
    std::vector<float>().swap(white);
    pool.run(nw,[&](int w){
        Transform tr(g,o.ownOnly);
        for(int t=w;t<T;t+=nw) {
            if(o.cancel&&*o.cancel)throw std::runtime_error("Canceled");
            tr.inverseFilter(rec.data()+size_t(t)*g.padded,m.unwhite,tr.buf.data());
            float* p=out.data()+size_t(keep[t])*g.px;
            for(int y=0;y<g.h;++y) for(int x=0;x<g.w;++x) {
                const size_t k=size_t(y)*g.w+x;
                p[k]=mean[k]+d.sigma[k]*tr.buf[size_t(y)*g.nx+x];
            }
        }
    });
}

// One common accumulator for run() and an external candidate. Invalid frames are
// never passed here. Sampling does not depend on the denoising method or chunk size.
struct ResidualAccumulator {
    const Geometry& g;const NoiseModel& model;Diagnostics& d;Transform tr;
    std::vector<float> df,prevRaw,prevWhite;
    Moments residual,whiteResidual;
    int previous=-2,step;
    ResidualAccumulator(const Geometry& geo,const NoiseModel& m,Diagnostics& diag,const Options& o,int T)
        :g(geo),model(m),d(diag),tr(g,o.ownOnly),df(g.px),prevRaw(g.px),prevWhite(g.padded),
         step(int(std::max<int64_t>(2,T/std::max<int64_t>(2,2LL*o.noisePairs)))) {}
    void add(int t,const float* a,const float* p) {
        for(size_t i=0;i<g.px;++i){d.inputMean+=a[i];d.outputMean+=p[i];}
        if(t%step>1 || d.pairs==0)return;
        for(size_t i=0;i<g.px;++i)df[i]=a[i]-p[i];
        residual.add(df.data(),previous==t-1?prevRaw.data():nullptr,g.h,g.w,g.w);
        tr.pad(df.data(),nullptr,d.sigma.data());tr.apply(model.white,tr.buf.data());
        whiteResidual.add(tr.buf.data(),previous==t-1?prevWhite.data():nullptr,g.h,g.w,g.nx);
        prevRaw=df;prevWhite=tr.buf;previous=t;
    }
    void finish(){
        if(d.validFrames){const double n=double(d.validFrames)*g.px;d.inputMean/=n;d.outputMean/=n;}
        d.residual=residual.stats();d.whitenedResidual=whiteResidual.stats();
    }
};
} // namespace

const char* name(Method m) {
    switch(m) {case Method::None:return "none";case Method::Wiener:return "wiener";case Method::MpHard:return "mp-hard";case Method::Optimal:return "optimal";}
    return "unknown";
}
const char* name(Whitening w) {
    switch(w){case Whitening::Global:return "global";case Whitening::MotionAnalytic:return "motion-analytic";
        case Whitening::MotionGrouped:return "motion-grouped";case Whitening::Parity:return "parity";
        case Whitening::PatchAnalytic:return "patch-analytic";case Whitening::PatchGrouped:return "patch-grouped";}
    return "unknown";
}

bool run(int T,int H,int W,const Read& read,const Write& write,const std::vector<uint8_t>& mask,const Options& o,Diagnostics& d,std::string& error) {
    d={}; error.clear();
    if(T<1||H<1||W<1||H>8192||W>8192||o.patch<2||o.patch>128||o.stride<0||o.stride>o.patch||
        o.chunk<2||o.overlap<0||o.overlap>o.chunk/2||o.noisePairs<1||o.threads<0||(!mask.empty()&&mask.size()!=size_t(T))) {
        error="invalid denoise dimensions, mask or options"; return false;
    }
    if(o.whitening!=Whitening::Global && (o.method==Method::Wiener||o.motionBins<2||o.motionBins>16||o.minGroupPairs<2||
       (motionMode(o.whitening)&&o.motion.size()!=size_t(T)) || (o.whitening==Whitening::Parity&&H<2) ||
       (localMode(o.whitening)&&(o.patch>H||o.patch>W||(o.patch&(o.patch-1))!=0)))) {
        error="adaptive whitening requires LLR/none, T motion shifts for motion modes, H>=2 for parity, and a power-of-two patch inside the image for patch modes";return false;
    }
    try {
        const Geometry g(H,W);
        d.fftHeight=g.ny; d.fftWidth=g.nx;
        const auto valid=mask.empty()?std::vector<uint8_t>(T,1):mask;
        d.validFrames=int(std::count_if(valid.begin(),valid.end(),[](uint8_t v){return v!=0;}));
        const auto pairs=samplePairs(T,valid,o.noisePairs); d.pairs=int(pairs.size());
        ThreadPool pool(o.threads);
        NoiseModel m;
        if(!pairs.empty()) m=estimate(g,read,pairs,o,pool,d);
        std::unique_ptr<AdaptiveNoise> adaptive;
        if(!pairs.empty()&&o.whitening!=Whitening::Global)adaptive=std::make_unique<AdaptiveNoise>(makeAdaptive(g,read,pairs,valid,o,pool,d));
        std::vector<float> tail,rawTail,raw,out;
        ResidualAccumulator residual(g,m,d,o,T);
        for(int s=0;s<T;) {
            if(o.cancel&&*o.cancel)throw std::runtime_error("Canceled");
            const int end=s+std::min(o.chunk,T-s), len=end-s, next=end==T?T:end-o.overlap;
            raw.resize(size_t(len)*g.px);
            std::copy(rawTail.begin(),rawTail.end(),raw.begin());
            const int copied=int(rawTail.size()/g.px);
            std::vector<int> keep;
            for(int k=0;k<len;++k) {
                if(k>=copied) readFrame(read,s+k,raw.data()+size_t(k)*g.px,g.px,valid[s+k]!=0);
                if(valid[s+k]) keep.push_back(k);
            }
            if(pairs.empty())out=raw;
            else if(adaptive&&o.method!=Method::None)adaptiveChunk(g,o,*adaptive,s,raw,keep,out,pool,d);
            else filterChunk(g,o,m,raw,keep,out,pool,d);
            for(int t=s;t<next;++t) {
                const int k=t-s; float* p=out.data()+size_t(k)*g.px; const float* a=raw.data()+size_t(k)*g.px;
                if(valid[t]) {
                    if(k<copied && o.method!=Method::None && !pairs.empty()) {
                        const float w=float(0.5*(1-std::cos(pi*(k+0.5)/o.overlap)));
                        for(size_t i=0;i<g.px;++i) p[i]=(1-w)*tail[size_t(k)*g.px+i]+w*p[i];
                    }
                    residual.add(t,a,p);
                } else std::memcpy(p,a,g.px*sizeof(float)); // even NaNs and filled values survive unchanged
                if(!write(t,p)) throw std::runtime_error("cannot write frame "+std::to_string(t));
            }
            tail.assign(out.begin()+size_t(next-s)*g.px,out.end());
            rawTail.assign(raw.begin()+size_t(next-s)*g.px,raw.end());
            s=next;
        }
        if(d.patches) {d.rankMean/=d.patches; d.localNoiseVariance/=d.patches; d.sure/=d.patches;}
        residual.finish();
        return true;
    } catch(const std::exception& e) { error=e.what(); return false; }
}

bool compare(int T,int H,int W,const Read& input,const Read& result,const std::vector<uint8_t>& mask,
             const Options& options,Diagnostics& d,uint64_t& changedInvalid,const Observe& observe,std::string& error) {
    d={};changedInvalid=0;error.clear();
    if(T<1||H<1||W<1||H>8192||W>8192||options.noisePairs<1||options.threads<0||(!mask.empty()&&mask.size()!=size_t(T))) {
        error="invalid compare dimensions, mask or options";return false;
    }
    try {
        Options o=options;o.method=Method::None;o.whitening=Whitening::Global;
        const Geometry g(H,W);d.fftHeight=g.ny;d.fftWidth=g.nx;
        const auto valid=mask.empty()?std::vector<uint8_t>(T,1):mask;
        d.validFrames=int(std::count_if(valid.begin(),valid.end(),[](uint8_t v){return v!=0;}));
        const auto pairs=samplePairs(T,valid,o.noisePairs);d.pairs=int(pairs.size());
        ThreadPool pool(o.threads);NoiseModel m;
        if(!pairs.empty())m=estimate(g,input,pairs,o,pool,d);
        ResidualAccumulator residual(g,m,d,o,T);std::vector<float> a(g.px),b(g.px);
        for(int t=0;t<T;++t) {
            readFrame(input,t,a.data(),g.px,valid[t]!=0);readFrame(result,t,b.data(),g.px,valid[t]!=0);
            if(valid[t]){residual.add(t,a.data(),b.data());if(observe)observe(t,a.data(),b.data());}
            else if(std::memcmp(a.data(),b.data(),g.px*sizeof(float))!=0)++changedInvalid;
        }
        residual.finish();return true;
    }catch(const std::exception& e){error=e.what();return false;}
}
} // namespace neo2p::denoise
