// Original float warp from eac0f14, kept as a bit-exact regression oracle.
#pragma once
#include "motion_correct.h"
#include "per_thread.h"
#include <algorithm>
#include <cmath>
#include <array>
namespace perf_reference {
using namespace neo2p::core::motion;
inline float clampCoord(float x,float last){return std::clamp(x,0.f,last);}
inline void between(const std::vector<float>& c, float p, int& i, float& w) {
    const int n = int(c.size());
    if (n < 2 || p <= c[0]) {
        i = 0, w = 0;
        return;
    }
    if (p >= c[size_t(n - 1)]) {
        i = n - 1, w = 0;
        return;
    }
    i = 0;
    while (i + 1 < n - 1 && c[size_t(i + 1)] <= p) ++i;
    w = (p - c[size_t(i)]) / (c[size_t(i + 1)] - c[size_t(i)]);
}

struct CubicAxis {
    int tap[4];
    std::array<float, 4> w;
};

inline std::array<float, 4> cubicWeights(float t) {
    const float u = 1.f - t, tt = t * t;
    return {-0.5f * t * u * u, std::fma(tt, std::fma(1.5f, t, -2.5f), 1.f), std::fma(tt, std::fma(-1.5f, t, 2.f), 0.5f * t),
            -0.5f * tt * u};
}

inline CubicAxis cubicAxis(float raw, int last) {
    const float s = clampCoord(raw, float(last));
    // float(last) may round up for a very wide image. Handle the endpoint before converting to int.
    if (double(s) >= last) return {{std::max(0, last - 1), last, last, last}, {0.f, 1.f, 0.f, 0.f}};
    const int i = int(s);
    const float t = s - float(i);
    return {{std::max(0, i - 1), i, i + 1, i + std::min(2, last - i)}, cubicWeights(t)};
}

template<class Visit>
static void visitShiftsFloat(int W,int H,const Result& r,const Visit& visit,bool clamp=true) {
    const bool field=r.bx>0 && r.by>0 && r.dx.size()==size_t(r.bx)*r.by &&
                     r.dy.size()==r.dx.size() && r.cx.size()==size_t(r.bx) && r.cy.size()==size_t(r.by);
    auto shift=[](double v,int n){return std::isfinite(v)?float(std::clamp(v,-double(n),double(n))):0.f;};
    const float rx=shift(r.rigid[0],W), ry=shift(r.rigid[1],H);
    // x interpolation of the displacement grid is independent of y.
    NEO2P_THREAD_LOCAL(std::vector<int>, floatIx);
    NEO2P_THREAD_LOCAL(std::vector<float>, floatWx);
    if(field){
        floatIx.resize(W);floatWx.resize(W);
        for(int x=0;x<W;++x)between(r.cx,float(x),floatIx[x],floatWx[x]);
    }
    for(int y=0;y<H;++y) {
        int iy=0;float wy=0;
        if(field)between(r.cy,float(y),iy,wy);
        for(int x=0;x<W;++x) {
            float dx=rx,dy=ry;
            if(field) {
                const int ix=floatIx[x];const float wx=floatWx[x];
                const int jx=std::min(ix+1,r.bx-1),jy=std::min(iy+1,r.by-1);
                auto val=[&](const std::vector<float>& a){
                    const float p=a[size_t(iy)*r.bx+ix],q=a[size_t(iy)*r.bx+jx],
                                u=a[size_t(jy)*r.bx+ix],v=a[size_t(jy)*r.bx+jx];
                    const float m=p+wx*(q-p),n=u+wx*(v-u);return m+wy*(n-m);
                };
                dx=shift(val(r.dx),W);dy=shift(val(r.dy),H);
            }
            const float fx=float(x)+dx,fy=float(y)+dy;
            if(!clamp){visit(size_t(y)*W+x,fx,fy);continue;}
            visit(size_t(y)*W+x,std::clamp(fx,0.f,float(W-1)),std::clamp(fy,0.f,float(H-1)));
        }
    }
}
inline void warpOriginal(int W, int H, const float* src, const Result& r, float* dst, Interpolation interpolation) {
    // Keep the visitor's capture small. GCC 16.2 MinGW AVX2 incorrectly
    // copied a four-pointer capture into a stack slot aligned to only 16 B.
    struct Context {int W,H;const float* src;float* dst;} context{W,H,src,dst};
    if(interpolation==Interpolation::Bicubic){
        visitShiftsFloat(W,H,r,[&context](size_t p,float fx,float fy){
            const auto W=context.W,H=context.H;const auto* src=context.src;
            const auto x=cubicAxis(fx,W-1), y=cubicAxis(fy,H-1);
            float v=0;
            for(int j=0;j<4;++j){float z=x.w[0]*src[size_t(y.tap[j])*W+x.tap[0]];
                for(int k=1;k<4;++k)z=std::fma(x.w[k],src[size_t(y.tap[j])*W+x.tap[k]],z);
                v=std::fma(y.w[j],z,v);}
            context.dst[p]=v;
        },false);return;
    }
    visitShiftsFloat(W,H,r,[&context](size_t p,float fx,float fy){
            const auto W=context.W,H=context.H;const auto* src=context.src;
            const int x0=int(fx),y0=int(fy),x1=std::min(x0+1,W-1),y1=std::min(y0+1,H-1);
            const float ax=fx-x0,ay=fy-y0;
            const float a=src[size_t(y0)*W+x0]+ax*(src[size_t(y0)*W+x1]-src[size_t(y0)*W+x0]);
            const float b=src[size_t(y1)*W+x0]+ax*(src[size_t(y1)*W+x1]-src[size_t(y1)*W+x0]);
            context.dst[p]=a+ay*(b-a);
    });
}
}
