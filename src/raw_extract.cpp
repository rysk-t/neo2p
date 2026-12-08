// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE).
#include "raw_extract.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace neo2p {
const char* rawExtractName(RawExtractMode m){switch(m){case RawExtractMode::Nearest:return "nearest";case RawExtractMode::Adjoint:return "adjoint";default:return "registered";}}
namespace {
struct Stencil {
    std::array<uint32_t,4> i{};
    std::array<float,4> w{};
};
Stencil stencil(float x,float y,int W,int H,bool nearest){
    Stencil s;
    if(!std::isfinite(x)||!std::isfinite(y)||x<0||y<0||x>W-1||y>H-1)return s;
    if(nearest){s.i[0]=uint32_t(size_t(std::floor(y+.5f))*W+size_t(std::floor(x+.5f)));s.w[0]=1;return s;}
    const int x0=int(x),y0=int(y),x1=std::min(x0+1,W-1),y1=std::min(y0+1,H-1);
    const float a=x-x0,b=y-y0;
    s.i={uint32_t(size_t(y0)*W+x0),uint32_t(size_t(y0)*W+x1),uint32_t(size_t(y1)*W+x0),uint32_t(size_t(y1)*W+x1)};
    s.w={(1-a)*(1-b),a*(1-b),(1-a)*b,a*b};return s;
}
struct Moments {double value=0,mass=0,sq=0,var=0;};
// Dense local scratch with a sparse list of touched pixels; no per-mask sort,
// hash table, or full-frame clear. Positive weights allow exact duplicate merging.
class Scatter {
public:
    Scatter(size_t px):weight_(px,0.){}
    void add(uint32_t i,double w){if(w==0)return;if(weight_[i]==0)touched_.push_back(i);weight_[i]+=w;}
    Moments finish(const float* raw,const float* var){
        Moments a;
        for(uint32_t i:touched_){const double w=weight_[i];a.value+=w*raw[i];a.mass+=w;const double q=w*w;a.sq+=q;if(var)a.var+=q*var[i];weight_[i]=0;}
        touched_.clear();return a;
    }
private:
    std::vector<double> weight_;
    std::vector<uint32_t> touched_;
};
}
bool extractRawTraces(const Masks& m,int T,int W,int H,int xbin,const core::dayalign::Map* align,RawExtractMode mode,
    const RawTraceFrame& read,int threads,const std::atomic<bool>& cancel,std::vector<float>& F,std::vector<float>& Fneu,
    RawTraceDiagnostics& d,bool predictVariance,std::string& err){
    if(T<=0||W<=0||H<=0||xbin<=0||W/xbin<=0||!read||mode==RawExtractMode::None||uint64_t(W)*H>UINT32_MAX)
        return err="invalid raw extraction dimensions or mode",false;
    const int Wo=W/xbin;const size_t px=size_t(W)*H,po=size_t(Wo)*H,n=m.cell.size();
    if(m.lam.size()!=n||m.neuropil.size()!=n)return err="raw extraction mask sizes differ",false;
    for(size_t k=0;k<n;++k){
        if(m.cell[k].size()!=m.lam[k].size())return err="cell weights differ from mask",false;
        for(size_t i=0;i<m.cell[k].size();++i)if(m.cell[k][i]>=po||!std::isfinite(m.lam[k][i])||m.lam[k][i]<0)return err="invalid cell mask index or weight",false;
        for(uint32_t i:m.neuropil[k])if(i>=po)return err="invalid neuropil mask index",false;
    }
    std::vector<Stencil> day;
    if(align){
        if(align->W!=Wo||align->H!=H||align->sx.size()!=po||align->sy.size()!=po)return err="raw extraction alignment geometry differs",false;
        day.resize(po);for(size_t i=0;i<po;++i)day[i]=stencil(align->sx[i],align->sy[i],Wo,H,false);
    }
    const float nan=std::numeric_limits<float>::quiet_NaN();auto init=[&](std::vector<float>& a){a.assign(n*size_t(T),nan);};
    init(F);init(Fneu);d={};init(d.cellMass);init(d.neuMass);init(d.cellSq);init(d.neuSq);
    if(predictVariance){init(d.cellVariance);init(d.neuVariance);}
    if(n==0)return true;
    core::motion::ThreadPool pool(threads);const int K=pool.size();std::atomic<int> next{0};
    const int chunk=std::clamp(T/std::max(1,4*K),1,16);const bool nearest=mode==RawExtractMode::Nearest;
    pool.run(K,[&](int){
        std::vector<float> raw(px),var(predictVariance?px:0),sx,sy;std::vector<Stencil> motion(px);
        Scatter scatter(px);
        for(int t0;!cancel&&!pool.failed()&&(t0=next.fetch_add(chunk))<T;){
            for(int t=t0;t<std::min(T,t0+chunk)&&!cancel&&!pool.failed();++t){
                core::motion::Result r;
                if(!read(t,raw.data(),predictVariance?var.data():nullptr,r))continue;
                core::motion::mapShiftsFloat(W,H,r,sx,sy);
                for(size_t i=0;i<px;++i)motion[i]=stencil(sx[i],sy[i],W,H,nearest);
                auto fromBin=[&](uint32_t i,double w){
                    if(w==0)return;const size_t a=size_t(i/Wo)*W+size_t(i%Wo)*xbin;
                    w/=xbin;
                    for(int k=0;k<xbin;++k){const auto& s=motion[a+k];for(int j=0;j<(nearest?1:4);++j)scatter.add(s.i[j],w*s.w[j]);}
                };
                auto fromRef=[&](uint32_t i,double w){
                    if(day.empty())fromBin(i,w);
                    else {const auto& s=day[i];for(int j=0;j<4;++j)fromBin(s.i[j],w*s.w[j]);}
                };
                for(size_t k=0;k<n;++k){
                    const size_t i=k*size_t(T)+t;
                    for(size_t j=0;j<m.cell[k].size();++j)fromRef(m.cell[k][j],m.lam[k][j]);
                    auto a=scatter.finish(raw.data(),predictVariance?var.data():nullptr);
                    F[i]=float(a.value);d.cellMass[i]=float(a.mass);d.cellSq[i]=float(a.sq);if(predictVariance)d.cellVariance[i]=float(a.var);
                    if(!m.neuropil[k].empty()){const double w=1./m.neuropil[k].size();for(uint32_t j:m.neuropil[k])fromRef(j,w);}
                    a=scatter.finish(raw.data(),predictVariance?var.data():nullptr);
                    Fneu[i]=float(a.value);d.neuMass[i]=float(a.mass);d.neuSq[i]=float(a.sq);if(predictVariance)d.neuVariance[i]=float(a.var);
                }
            }
        }
    });
    if(cancel)return err="Canceled",false;
    if(pool.failed())return err="raw extraction worker failed",false;
    return true;
}
} // namespace neo2p
