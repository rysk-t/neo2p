// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE).
#include "motion_pooling.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace neo2p::core::motion {
std::array<BlockPoolWeights,2> blockPoolingSparse(int nx,int ny){
    std::array<BlockPoolWeights,2> out;
    if(nx<1||ny<1)return out;
    if(size_t(nx)*ny>=size_t(std::numeric_limits<int>::max()))throw std::length_error("motion block grid");
    const int nb=nx*ny;
    // exp(-28^2) rounds to zero in double. Skip only those zero terms,
    // preserving the old column sum's increasing row/column order exactly.
    static constexpr int radius=27,side=2*radius+1;
    static const auto gaussian=[] {
        std::array<double,side*side> values;
        for(int y=-radius;y<=radius;++y)for(int x=-radius;x<=radius;++x)
            values[size_t(y+radius)*side+x+radius]=std::exp(-double(x*x+y*y));
        return values;
    }();
    std::vector<double> sums(nb);
    for(int b=0;b<nb;++b){
        const int x=b%nx,y=b/nx;double sum=0;
        for(int ay=std::max(0,y-radius);ay<=std::min(ny-1,y+radius);++ay)
            for(int ax=std::max(0,x-radius);ax<=std::min(nx-1,x+radius);++ax)
                sum+=gaussian[size_t(ay-y+radius)*side+ax-x+radius];
        sums[b]=sum;
    }
    // Store each radius-four row once. Composition then uses the same rounded
    // float operands as dense1, without repeating division for every multiply.
    std::vector<std::array<float,81>> near(static_cast<size_t>(nb));
    for(int b=0;b<nb;++b)for(int dy=-4;dy<=4;++dy)for(int dx=-4;dx<=4;++dx)
        near[b][size_t(dy+4)*9+dx+4]=float(gaussian[size_t(dy+radius)*side+dx+radius]/sums[b]);
    auto weight=[&](int b,int dx,int dy){return near[b][size_t(dy+4)*9+dx+4];};
    for(auto& p:out){p.offsets.resize(size_t(nb)+1);p.offsets[0]=0;}
    auto append=[](BlockPoolWeights& p,int a,float w){if(w>=1e-6f){p.indices.push_back(a);p.weights.push_back(w);}};
    for(int b=0;b<nb;++b){
        const int x=b%nx,y=b/nx;
        // The threshold cannot retain a first-pool coefficient beyond four grid steps.
        for(int ay=std::max(0,y-4);ay<=std::min(ny-1,y+4);++ay)
            for(int ax=std::max(0,x-4);ax<=std::min(nx-1,x+4);++ax)
                append(out[0],ay*nx+ax,weight(b,ax-x,ay-y));
        std::array<float,17*17> row{};
        // Do not threshold the intermediate weights: even small terms are part
        // of the old multiply/add sequence before the final 1e-6 test.
        for(int ky=std::max(0,y-4);ky<=std::min(ny-1,y+4);++ky)
            for(int kx=std::max(0,x-4);kx<=std::min(nx-1,x+4);++kx){
                const int k=ky*nx+kx;const float w1=weight(b,kx-x,ky-y);
                for(int ay=std::max(0,ky-4);ay<=std::min(ny-1,ky+4);++ay)
                    for(int ax=std::max(0,kx-4);ax<=std::min(nx-1,kx+4);++ax)
                        row[size_t(ay-y+8)*17+ax-x+8]+=w1*weight(k,ax-kx,ay-ky);
            }
        for(int ay=std::max(0,y-8);ay<=std::min(ny-1,y+8);++ay)
            for(int ax=std::max(0,x-8);ax<=std::min(nx-1,x+8);++ax)
                append(out[1],ay*nx+ax,row[size_t(ay-y+8)*17+ax-x+8]);
        for(auto& p:out)p.offsets[size_t(b)+1]=int(p.indices.size());
    }
    return out;
}
}
