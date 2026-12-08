#pragma once
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace neo2p::preprocess {
// Human-readable child protocol. Ignore diagnostic JSON rather than
// displaying a raw partial JSON line as the current job status.
struct DeepCadProgressState {
    enum class Stage {None,Prepare,Noise,Train,Validate,Infer,Write,Cache,Done};
    Stage stage=Stage::None;
    int member=0,members=0,plane=0,epoch=0,epochs=0,step=0,steps=0,batch=0,batches=0;
    long long tile=0,tiles=0;
    double elapsed=0,eta=-1,loss=0;
    bool haveLoss=false;
    struct Epoch{int number;double train,val;};
    std::vector<Epoch> history;
    void accept(const std::string& s){
        int e=0,E=0,j=0,J=0,p=0;double a=0,b=0,c=0,d=0;long long i=0,N=0;
        if(std::sscanf(s.c_str(),"DeepCAD member %d/%d plane %d",&e,&E,&p)==3){
            *this={};stage=Stage::Prepare;member=e;members=E;plane=p;return;
        }
        if(s=="DeepCAD preparing input"){stage=Stage::Prepare;return;}
        if(s=="DeepCAD noise check"){stage=Stage::Noise;return;}
        if(s=="DeepCAD training"){stage=Stage::Train;epoch=epochs=step=steps=0;history.clear();haveLoss=false;eta=-1;return;}
        if(s=="DeepCAD cached model"){stage=Stage::Cache;return;}
        if(s=="DeepCAD inference"){stage=Stage::Infer;tile=tiles=0;eta=-1;return;}
        if(s=="DeepCAD writing output"||s=="[DeepCAD-RT] writing weights"||s=="[DeepCAD-RT] writing output"){stage=Stage::Write;return;}
        if(s=="DeepCAD complete"){stage=Stage::Done;return;}
        int parsed=std::sscanf(s.c_str(),"[DeepCAD-RT] train epoch %d/%d step %d/%d elapsed=%lf s ETA=%lf s loss=%lf",&e,&E,&j,&J,&a,&b,&c);
        if(parsed>=6){stage=Stage::Train;epoch=e;epochs=E;step=j;steps=J;elapsed=a;eta=b;haveLoss=parsed==7;if(haveLoss)loss=c;return;}
        if(std::sscanf(s.c_str(),"[DeepCAD-RT] validation epoch %d/%d batch %d/%d elapsed=%lf s ETA=%lf s",&e,&E,&j,&J,&a,&b)==6){
            stage=Stage::Validate;epoch=e;epochs=E;batch=j;batches=J;elapsed=a;eta=b;return;
        }
        if(std::sscanf(s.c_str(),"[DeepCAD-RT] epoch %d/%d train=%lf val=%lf (%lf s), ETA=%lf s",&e,&E,&a,&b,&c,&d)==6){
            stage=Stage::Train;epoch=e;epochs=E;step=steps;eta=d;loss=a;haveLoss=true;
            history.push_back({e,a,b});if(history.size()>12)history.erase(history.begin());return;
        }
        if(std::sscanf(s.c_str(),"[DeepCAD-RT] tile %lld/%lld, ETA=%lf s",&i,&N,&a)==3){
            stage=Stage::Infer;tile=i;tiles=N;eta=a;return;
        }
    }
    float epochFraction()const{return steps>0?std::clamp(float(step)/steps,0.f,1.f):0.f;}
    float trainFraction()const{return epochs>0?std::clamp((std::max(0,epoch-1)+epochFraction())/epochs,0.f,1.f):0.f;}
    float inferFraction()const{return tiles>0?std::clamp(float(double(tile)/double(tiles)),0.f,1.f):0.f;}
};
}
