// Test oracle: the original dense pooling construction, retained only for small grids.
#pragma once
#include <vector>
#include <cmath>
#include <algorithm>
namespace perf_reference {
inline std::vector<float> poolWeights(int nx,int ny){
    const int nb=nx*ny;std::vector<double> R(size_t(nb)*nb);
    for(int a=0;a<nb;++a)for(int b=0;b<nb;++b){
        const int dx=a%nx-b%nx,dy=a/nx-b/nx;R[size_t(a)*nb+b]=std::exp(-double(dx*dx+dy*dy));}
    std::vector<float> w(size_t(nb)*nb);
    for(int a=0;a<nb;++a){double s=0;for(int b=0;b<nb;++b)s+=R[size_t(b)*nb+a];
        for(int b=0;b<nb;++b)w[size_t(a)*nb+b]=float(R[size_t(b)*nb+a]/s);}
    return w;
}
inline std::vector<float> poolTwice(int nx,int ny,const std::vector<float>& dense1){
    const int nb=nx*ny,r=4;std::vector<float> dense2(size_t(nb)*nb,0.f);
    for(int b=0;b<nb;++b){const int bxi=b%nx,byi=b/nx;
        for(int ky=std::max(0,byi-r);ky<=std::min(ny-1,byi+r);++ky)
            for(int kx=std::max(0,bxi-r);kx<=std::min(nx-1,bxi+r);++kx){
                int k=ky*nx+kx;float w1=dense1[size_t(b)*nb+k];
                for(int ay=std::max(0,ky-r);ay<=std::min(ny-1,ky+r);++ay)
                    for(int ax=std::max(0,kx-r);ax<=std::min(nx-1,kx+r);++ax)
                        dense2[size_t(b)*nb+ay*nx+ax]+=w1*dense1[size_t(k)*nb+ay*nx+ax];
            }
    }
    return dense2;
}
}
