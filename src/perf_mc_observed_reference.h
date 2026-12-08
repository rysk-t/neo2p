// eac0f14 observed() reference: keep separate from the fused source/motion/map path.
#pragma once
#include "view_process.h"
namespace perf_reference {
inline std::vector<uint64_t> observedOriginal(const neo2p::core::Frame& f,int c,bool corrected,
        const neo2p::core::vproc::MotionTable* motion,int t,int xbin,
        const neo2p::core::dayalign::Map* map=nullptr) {
    const int W=f.width,H=f.height,Wo=W/xbin;const size_t px=size_t(W)*H;
    std::vector<uint8_t> support(px,1);
    if(f.hasInvalid())for(int y=0;y<H;++y){
        bool bad=false;
        for(int x=0;x<W;++x){const bool v=f.isInvalid(x,y,c);support[size_t(y)*W+x]=!v;bad|=v;}
        if(corrected&&bad)std::fill_n(support.data()+size_t(y)*W,W,uint8_t(0));
    }
    if(motion){neo2p::core::motion::Result shift;
        if(motion->shiftForLane(0,c,t,0,W,H,shift)){
            std::vector<uint8_t> warped(px);
            neo2p::core::motion::supportShiftsFloat(W,H,shift,warped.data(),motion->opt.interpolation,support.data());
            support.swap(warped);
        }
    }
    const size_t rw=(size_t(Wo)+63)/64;std::vector<uint64_t> invalid(size_t(H)*rw,0);
    for(int y=0;y<H;++y)for(int x=0;x<Wo;++x)for(int k=0;k<xbin;++k)
        if(!support[size_t(y)*W+x*xbin+k]){invalid[size_t(y)*rw+x/64]|=uint64_t(1)<<(x%64);break;}
    if(map){
        std::vector<uint64_t> aligned(invalid.size());
        auto good=[&](int x,int y){return !(invalid[size_t(y)*rw+x/64]>>(x%64)&1ULL);};
        for(size_t i=0;i<size_t(Wo)*H;++i){const float x=map->sx[i],y=map->sy[i];
            bool ok=std::isfinite(x)&&std::isfinite(y)&&x>=0&&y>=0&&x<=Wo-1&&y<=H-1;
            if(ok)ok=good(int(x),int(y))&&good(int(std::ceil(x)),int(y))&&good(int(x),int(std::ceil(y)))&&good(int(std::ceil(x)),int(std::ceil(y)));
            if(!ok)aligned[i/Wo*rw+(i%Wo)/64]|=uint64_t(1)<<(i%Wo%64);
        }
        invalid.swap(aligned);
    }
    if(std::none_of(invalid.begin(),invalid.end(),[](uint64_t v){return v!=0;}))invalid.clear();
    return invalid;
}
}
