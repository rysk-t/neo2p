// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE).
#include "preprocess.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace neo2p::preprocess {
namespace {
double quantile(std::vector<double> a,double q) {
    std::sort(a.begin(),a.end());
    const double at=q*(a.size()-1);
    const size_t i=size_t(at);
    return a[i]+(a[std::min(i+1,a.size()-1)]-a[i])*(at-i);
}
}
bool calibrateShotNoise(int W,int H,int begin,int end,int plane,const Reader& raw,
                        const Support& measured,ShotNoise& model,nlohmann::json& info,
                        const std::atomic<bool>& cancel,std::string& err) {
    using nlohmann::json;
    // Four disjoint sample blocks where available; at least three blocks
    // with four-frame groups (selection, difference pair, independent mean).
    const int n=std::min(32,(end-begin)/3/4*4);
    if(W<8||H<8||n<8)return err="GAT needs at least 24 raw frames and an 8x8 image per member",false;
    const int step=std::max(2,(std::max(W,H)+255)/256);
    const int nx=(W-5)/step+1,ny=(H-5)/step+1;
    const size_t np=size_t(nx)*ny,px=size_t(W)*H;
    std::vector<float> frame(px),diff(np);
    std::vector<double> gains,intercepts;
    json blocks=json::array();
    for(int b=0;b<4;++b) {
        const int t0=begin+int(int64_t(end-begin-n)*b/3);
        std::vector<double> sel(np),mean(np),var(np);
        std::vector<uint8_t> good(np,1);
        bool ok=true;
        for(int k=0;k<n;++k) {
            if(cancel)return err="Canceled",false;
            if(!raw(t0+k,plane,frame.data())){ok=false;break;}
            for(int y=0;y<ny;++y)for(int x=0;x<nx;++x) {
                const size_t i=size_t(y)*nx+x;
                const int xx=2+x*step,yy=2+y*step;
                const float v=frame[size_t(yy)*W+xx];
                if(!std::isfinite(v)||(measured&&!measured(t0+k,xx,yy))){good[i]=0;continue;}
                switch(k%4) {
                case 0:sel[i]+=v;break;
                case 1:diff[i]=v;break;
                case 2:{const double d=double(diff[i])-v;var[i]+=d*d*.5;break;}
                case 3:mean[i]+=v;break;
                }
            }
        }
        if(!ok)continue;
        struct Sample {double selection,mean,var,gradient;};
        std::vector<Sample> samples;
        const double groups=n/4;
        for(int y=1;y<ny-1;++y)for(int x=1;x<nx-1;++x) {
            const size_t i=size_t(y)*nx+x;
            if(!good[i]||!good[i-1]||!good[i+1]||!good[i-nx]||!good[i+nx])continue;
            // Central-difference gradient on the sampled raw mean, never on
            // the registered/interpolated signal. Suppress moving structures.
            const double g=std::hypot(sel[i+1]-sel[i-1],sel[i+nx]-sel[i-nx]);
            samples.push_back({sel[i]/groups,mean[i]/groups,var[i]/groups,g/groups});
        }
        std::sort(samples.begin(),samples.end(),[](const Sample& a,const Sample& b){return a.selection<b.selection;});
        std::vector<double> xs,ys;
        for(int j=0;j<16;++j) {
            const size_t lo=size_t(samples.size()*(.02+.96*j/16)),hi=size_t(samples.size()*(.02+.96*(j+1)/16));
            if(hi-lo<16)continue;
            std::nth_element(samples.begin()+lo,samples.begin()+lo+(hi-lo)/2,samples.begin()+hi,
                [](const Sample& a,const Sample& b){return a.gradient<b.gradient;});
            double x=0,v=0;
            const size_t count=(hi-lo)/2;
            for(size_t i=lo;i<lo+count;++i){x+=samples[i].mean;v+=samples[i].var;}
            xs.push_back(x/count);ys.push_back(v/count);
        }
        if(xs.size()<4)continue;
        const double mx=std::accumulate(xs.begin(),xs.end(),0.)/xs.size(),my=std::accumulate(ys.begin(),ys.end(),0.)/ys.size();
        double xx=0,xy=0;
        for(size_t i=0;i<xs.size();++i){xx+=(xs[i]-mx)*(xs[i]-mx);xy+=(xs[i]-mx)*(ys[i]-my);}
        if(!(xx>0))continue;
        const double a=xy/xx,c=my-a*mx;
        if(!std::isfinite(a)||!std::isfinite(c))continue;
        gains.push_back(a);intercepts.push_back(c);
        blocks.push_back({{"start",t0},{"frames",n},{"gain",a},{"intercept",c},{"mean",xs},{"variance",ys}});
    }
    if(gains.size()<3)return err="GAT: fewer than three usable raw noise calibration blocks",false;
    const double a=quantile(gains,.5),c=quantile(intercepts,.5),b=-c/a;
    if(!(a>0)||!std::isfinite(a)||!std::isfinite(b))return err="GAT: positive gain not resolved by raw noise calibration",false;
    model={a,b};
    info={{"source","raw measured coordinates, AD zero subtracted, before scan/motion"},
          {"gain",a},{"intercept",c},{"offset",b},{"read_sigma",0},
          {"convention","effective offset only (physical black and read noise not separately identified)"},
          {"gain_q05_q95",{quantile(gains,.05),quantile(gains,.95)}},
          {"intercept_q05_q95",{quantile(intercepts,.05),quantile(intercepts,.95)}},{"blocks",blocks}};
    return true;
}

Anscombe::Anscombe(ShotNoise model):model_(model) {
    if(!(model.gain>0)||!std::isfinite(model.gain)||!std::isfinite(model.offset))
        throw std::invalid_argument("invalid GAT effective noise model");
    // E[2 sqrt(P+3/8)] for P~Poisson(lambda). With the effective
    // sigma=0 convention no Gaussian quadrature is necessary. Evaluate
    // around the Poisson mode (stable even at high count), then invert.
    auto add=[&](double l){
        const int mode=int(l);
        const double pm=l==0?1:std::exp(mode*std::log(l)-l-std::lgamma(mode+1.));
        double p=pm,z=p*2*std::sqrt(mode+.375),norm=p;
        for(int k=mode;k>0;--k){p*=k/l;z+=p*2*std::sqrt(k-1+.375);norm+=p;if(p<1e-18)break;}
        p=pm;
        for(int k=mode+1;;++k){p*=l/k;z+=p*2*std::sqrt(k+.375);norm+=p;if(p<1e-18)break;}
        lambda_.push_back(l);z_.push_back(z/norm);
    };
    for(int i=0;i<640;++i)add(i*.025);
    for(int i=0;i<=1200;++i){const double x=4.+i*.05;add(x*x);}
    if(!std::is_sorted(z_.begin(),z_.end()))throw std::runtime_error("non-monotone Anscombe inverse");
}
float Anscombe::forward(float v)const {
    return float(2*std::sqrt(std::max(0.,(v-model_.offset)/model_.gain+.375)));
}
float Anscombe::inverse(float v)const {
    double l=0;
    if(v>=z_.back())l=lambda_.back()+(double(v)*v-z_.back()*z_.back())*.25;
    else if(v>z_.front()){
        const size_t i=size_t(std::lower_bound(z_.begin(),z_.end(),v)-z_.begin());
        l=lambda_[i-1]+(lambda_[i]-lambda_[i-1])*(v-z_[i-1])/(z_[i]-z_[i-1]);
    }
    return float(model_.offset+model_.gain*l);
}
} // namespace neo2p::preprocess
