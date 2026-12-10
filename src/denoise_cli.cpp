// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
// Experimental command only. Reads the input unchanged; no pipeline or cache modifications.
#include "commands.h"
#include "denoise_llr_json.h"
#include "npy.h"
#include "run_path.h"
#include <chrono>
#include <climits>
#include <cwchar>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace neo2p::core::vproc {
namespace {
namespace fs=std::filesystem;
using nlohmann::json;
using namespace neo2p::denoise;
int fail(const std::string& s) {std::fprintf(stderr,"--denoise-test: %s\n",s.c_str());return 1;}
int number(const wchar_t* arg,int lo,int hi) {
    wchar_t* end=nullptr; const long v=std::wcstol(arg,&end,10);
    if(end==arg||*end||v<lo||v>hi) throw std::runtime_error("bad integer option");
    return int(v);
}
struct FileReader {
    std::FILE* f=nullptr;
    int T=0,H=0,W=0;
    int64_t offset=0;
    std::string dtype="<i2";
    std::vector<uint16_t> scratch;
    ~FileReader(){if(f) std::fclose(f);}
    void open(const fs::path& path,int h,int w) {
        H=h; W=w;
        f=_wfopen(ioPath(path).wstring().c_str(),L"rb");
        if(!f) throw std::runtime_error("cannot open input");
        if(path.extension()==L".npy") {
            std::vector<int64_t> sh;
            if(!readNpyHeader(f,dtype,sh)||sh.size()!=3||sh[0]<1||sh[0]>INT_MAX||sh[1]<1||sh[1]>8192||sh[2]<1||sh[2]>8192)
                throw std::runtime_error("need a C-order T x H x W .npy");
            if((H&&H!=sh[1])||(W&&W!=sh[2])) throw std::runtime_error("--image disagrees with NPY shape");
            T=int(sh[0]); H=int(sh[1]); W=int(sh[2]); offset=_ftelli64(f);
        }
        if(H<1||H>8192||W<1||W>8192) throw std::runtime_error("data.bin needs --image H,W or ops.json");
        if(dtype!="<i2"&&dtype!="<u2"&&dtype!="<f4") throw std::runtime_error("NPY must be little-endian int16, uint16 or float32");
        const int64_t bytes=int64_t(H)*W*(dtype=="<f4"?4:2);
        if(_fseeki64(f,0,SEEK_END)!=0) throw std::runtime_error("cannot seek input");
        const int64_t size=_ftelli64(f)-offset;
        if(size<=0||size%bytes||size/bytes>INT_MAX||(T&&T!=size/bytes)) throw std::runtime_error("input size does not match complete frames");
        T=int(size/bytes);
        if(dtype!="<f4") scratch.resize(size_t(H)*W);
    }
    bool read(int t,float* p) {
        const size_t px=size_t(H)*W,bytes=px*(dtype=="<f4"?4:2);
        if(_fseeki64(f,offset+int64_t(t)*bytes,SEEK_SET)!=0) return false;
        if(dtype=="<f4") return std::fread(p,1,bytes,f)==bytes;
        if(std::fread(scratch.data(),1,bytes,f)!=bytes) return false;
        for(size_t i=0;i<px;++i) p[i]=dtype=="<u2"?float(scratch[i]):float(int(scratch[i])-(scratch[i]&0x8000?65536:0));
        return true;
    }
};

// Resolve the persisted MotionTable exactly as the registration path did. The
// block entries are TOTAL shifts (do not add the rigid shift a second time).
struct MotionField {
    int bx=0,by=0;std::vector<float> cx,cy;std::vector<PlaneMotion::Shift> frames;
    static void between(const std::vector<float>& c,float p,int& i,float& w) {
        const int n=int(c.size());if(n<2||p<=c.front()){i=0;w=0;return;}
        if(p>=c.back()){i=n-1;w=0;return;}
        i=0;while(i+1<n-1&&c[size_t(i+1)]<=p)++i;w=(p-c[i])/(c[i+1]-c[i]);
    }
    ShiftYX at(int t,float y,float x)const {
        const auto& s=frames[size_t(t)];if(s.dx.empty())return {s.rigid[1],s.rigid[0]};
        int ix=0,iy=0;float wx=0,wy=0;between(cx,x,ix,wx);between(cy,y,iy,wy);
        const int ix1=std::min(ix+1,bx-1),iy1=std::min(iy+1,by-1);
        auto interp=[&](const std::vector<float>& v){
            const float a=v[size_t(iy)*bx+ix]+wy*(v[size_t(iy1)*bx+ix]-v[size_t(iy)*bx+ix]);
            const float b=v[size_t(iy)*bx+ix1]+wy*(v[size_t(iy1)*bx+ix1]-v[size_t(iy)*bx+ix1]);
            return a+wx*(b-a);
        };
        return {interp(s.dy),interp(s.dx)};
    }
};
void motionTable(const fs::path& path,int plane,int lane,int T,int H,int W,Options& o,json& details) {
    MotionTable mt;std::string err;if(!mt.load(path,err))throw std::runtime_error(err);
    if(mt.T!=T||mt.Z!=1||mt.alongZ)throw std::runtime_error("motion table T/Z disagrees with this time-series movie");
    const PlaneMotion* pm=nullptr;
    for(const auto& p:mt.planes)if(p.plane==plane&&(lane<0||p.lane==lane)) {
        if(pm)throw std::runtime_error("ambiguous motion lane; specify --motion-lane");pm=&p;
    }
    if(!pm||pm->width!=W||pm->height!=H)throw std::runtime_error("motion table plane/dimensions disagree with this movie (use pre-xbin coordinates)");
    auto field=std::make_shared<MotionField>();field->bx=pm->bx;field->by=pm->by;field->cx=pm->cx;field->cy=pm->cy;
    field->frames.resize(T);o.motion.resize(T);int interpolated=0,without=0,blocks=0;
    for(int t=0;t<T;++t) {
        bool put=false;auto& s=field->frames[t];
        if(!pm->shiftAt(t,0,T,1,false,s,&put)){s=PlaneMotion::Shift{};++without;}
        if(put)++interpolated;if(!s.dx.empty())++blocks;
        o.motion[t]={s.rigid[1],s.rigid[0]};
        if(!s.dx.empty()&&(field->bx<=0||field->by<=0||field->cx.size()!=size_t(field->bx)||field->cy.size()!=size_t(field->by)||
            s.dx.size()!=size_t(field->bx)*field->by||s.dy.size()!=s.dx.size()))throw std::runtime_error("motion field size mismatch");
    }
    o.motionAt=[field](int t,float y,float x){return field->at(t,y,x);};
    details={{"source",path.u8string()},{"plane",plane},{"lane",pm->lane},{"blocks_x",pm->bx},{"blocks_y",pm->by},
             {"frames_with_blocks",blocks},{"interpolated_frames",interpolated},{"uncorrected_frames",without},
             {"global_representative","rigid shift"},{"local_representative","total interpolated shift at patch centre"}};
}
} // namespace

int denoiseTestCheck(const fs::path& input,const fs::path& givenOut,int argc,wchar_t** argv,int first) {
    const auto out=ioPath(givenOut,64);
    try {
        if(!fs::is_regular_file(input)) return fail("input file does not exist");
        Options o; int H=0,W=0,T=0,z=0,c=0,bin=0; bool zeroFilled=false,subtractAdZero=false,tiff=false,rigidOnly=false;
        double tiffAdZero=0;
        fs::path maskFile,shiftFile,tableFile;int motionPlane=0,motionLane=-1;json motionDetails;
        for(int i=first;i<argc;++i) {
            const std::wstring a=argv[i];
            if(a==L"--own") {o.ownOnly=true;continue;}
            if(a==L"--zero-filled") {zeroFilled=true;continue;}
            if(a==L"--subtract-ad-zero") {subtractAdZero=true;continue;}
            if(a==L"--motion-rigid-only") {rigidOnly=true;continue;}
            if(i+1>=argc) return fail("missing option value");
            const wchar_t* v=argv[++i];
            if(a==L"--image") {wchar_t end; if(std::swscanf(v,L"%d,%d%c",&H,&W,&end)!=2||H<1||W<1) return fail("bad --image");}
            else if(a==L"--method") {
                const std::wstring s=v;
                if(s==L"none") o.method=Method::None;
                else if(s==L"wiener") o.method=Method::Wiener;
                else if(s==L"mp-hard") o.method=Method::MpHard;
                else if(s==L"optimal") o.method=Method::Optimal;
                else return fail("unknown denoise method");
            } else if(a==L"--patch") o.patch=number(v,2,128);
            else if(a==L"--whiten") {
                const std::wstring s=v;
                if(s==L"global")o.whitening=Whitening::Global;
                else if(s==L"motion-analytic")o.whitening=Whitening::MotionAnalytic;
                else if(s==L"motion-grouped")o.whitening=Whitening::MotionGrouped;
                else if(s==L"parity")o.whitening=Whitening::Parity;
                else if(s==L"patch-analytic")o.whitening=Whitening::PatchAnalytic;
                else if(s==L"patch-grouped")o.whitening=Whitening::PatchGrouped;
                else return fail("unknown whitening mode");
            } else if(a==L"--motion-shifts")shiftFile=v;
            else if(a==L"--motion-table")tableFile=v;
            else if(a==L"--motion-plane")motionPlane=number(v,0,INT_MAX);
            else if(a==L"--motion-lane")motionLane=number(v,-1,INT_MAX);
            else if(a==L"--motion-bins")o.motionBins=number(v,2,16);
            else if(a==L"--min-group-pairs")o.minGroupPairs=number(v,2,10000);
            else if(a==L"--stride") o.stride=number(v,1,128);
            else if(a==L"--chunk") o.chunk=number(v,2,100000);
            else if(a==L"--overlap") o.overlap=number(v,0,50000);
            else if(a==L"--pairs") o.noisePairs=number(v,1,10000);
            else if(a==L"--threads") o.threads=number(v,0,1024);
            else if(a==L"--valid") maskFile=v;
            else if(a==L"--bin") bin=number(v,1,100000);
            else if(a==L"--z") z=number(v,0,INT_MAX);
            else if(a==L"--channel") c=number(v,0,INT_MAX);
            else return fail("unknown option: "+fs::path(a).u8string());
        }
        FileReader file; Recording rec; Recording::OwnFile own; std::vector<uint16_t> scratch;
        struct Release {Recording::OwnFile& h; ~Release(){Recording::release(h);}} release{own};
        Read read; std::vector<uint8_t> valid; std::string err;
        json ops;
        const auto ext=input.extension().wstring();
        if(ext==L".npy"||ext==L".bin") {
            if(z||c||subtractAdZero) return fail("--z/--channel/--subtract-ad-zero only for TIFF");
            if(ext==L".bin") {
                std::ifstream f(input.parent_path()/L"ops.json");
                if(f) {f>>ops; if(!H) H=ops.value("Ly",0); if(!W) W=ops.value("Lx",0);}
            }
            file.open(input,H,W); H=file.H; W=file.W; T=file.T;
            if(ops.is_object() && ops.value("frames_read",T)!=T && maskFile.empty() && !zeroFilled)
                return fail("data.bin has missing frames; give --valid mask.npy or explicit --zero-filled");
            read=[&](int t,float* p){return file.read(t,p);}; valid.assign(T,1);
        } else if(ext==L".tif"||ext==L".tiff"||ext==L".TIF"||ext==L".TIFF") {
            tiff=true;
            // Use the recording entry when it exists, including its session and frames.csv
            // (and all the TIFF parts of that entry). Never accept openRecording's default pick
            // of an unrelated recording if the requested TIFF is not in the list.
            std::vector<Entry> entries; int pick=0;
            const bool listed=openRecording(input,entries,pick,err)&&!entries[pick].mosaic&&
                std::any_of(entries[pick].tiffs.begin(),entries[pick].tiffs.end(),[&](const fs::path& p){return p.filename()==input.filename();});
            if(listed) {if(!openEntry(rec,entries[pick],err,1)) return fail(err);}
            else {
                const auto own=tiffOwner({input});  // a Snap's roles; a part's: its series' AD zero
                rec.assumeRig=own.rig;
                if(!rec.openTiff({input},own.roles,own.session,err)) return fail(err);
            }
            H=rec.H; W=rec.W; T=rec.T;
            if(z>=rec.Z||c>=rec.C) return fail("TIFF channel or Z is outside recording");
            if(rec.filledBlocks>rec.filledFound&&maskFile.empty()&&!zeroFilled)
                return fail("TIFF has filled blocks of unknown location; supply --valid mask.npy or explicit --zero-filled");
            // Unlike the raw scan calibration, this command can take an already processed
            // TIFF. Do not silently subtract the reader's default ADC zero (or halve camera
            // counts). Signed SI4 and ImageJ's signed-value calibration remain as readScanPlane
            // interprets them. This is a local Recording instance, not a pipeline setting.
            tiffAdZero=rec.cfg.adZero;
            if(!subtractAdZero) rec.cfg.adZero=0;
            rec.valueShift=0;
            valid.assign(T,1);
            const auto page=[&](int t,int zz,int cc){
                const size_t k=(size_t(t)*rec.Z+zz)*rec.C+cc;
                return k<rec.pagePtr.size()?rec.pagePtr[k]:nullptr;
            };
            int identified=0;
            for(int t=0;t<T;++t) for(int zz=0;zz<rec.Z;++zz) for(int s=0;s<rec.planes;++s) {
                // The original-file metadata lookup covers COW and copied pages.
                if(rec.missing(t,zz,s)) {++identified;if(zz==z&&s==c/rec.adCh)valid[t]=0;}
            }
            if(identified<rec.filledFound&&maskFile.empty()&&!zeroFilled)
                return fail("filled TIFF offsets could not be matched to the page table; supply --valid or --zero-filled");
            for(int t=0;t<T;++t)if(!page(t,z,c))valid[t]=0;
            read=[&](int t,float* p){
                const size_t k=(size_t(t)*rec.Z+z)*rec.C+c;
                if(k>=rec.pagePtr.size()||!rec.pagePtr[k]||rec.missing(t,z,c/rec.adCh)) {std::fill_n(p,size_t(H)*W,0.f); return true;}
                return rec.readScanPlane(t,z,c,p,scratch,own);
            };
        } else return fail("input must be a TIFF, .npy, or .bin");
        const size_t px=size_t(H)*W;
        if(!maskFile.empty()) {
            std::vector<int64_t> shape; std::string dtype; std::vector<char> data;
            if(!readNpy(maskFile,dtype,shape,data)||shape!=std::vector<int64_t>{T}||data.size()!=size_t(T)||(dtype!="|u1"&&dtype!="|b1"))
                return fail("--valid needs a uint8/bool vector of T values");
            for(int t=0;t<T;++t) valid[t]=valid[t]&&data[t];
        }
        if(zeroFilled) {
            std::vector<float> a(px);
            for(int t=0;t<T;++t) if(valid[t]) {
                if(!read(t,a.data())) return fail("cannot read for zero-filled mask");
                valid[t]=!std::all_of(a.begin(),a.end(),[](float v){return v==0;});
            }
        }
        const bool needMotion=o.whitening!=Whitening::Global&&o.whitening!=Whitening::Parity;
        if(needMotion) {
            if(shiftFile.empty()==tableFile.empty())return fail("give exactly one --motion-shifts or --motion-table for motion whitening");
            if(!tableFile.empty())motionTable(tableFile,motionPlane,motionLane,T,H,W,o,motionDetails);
            else {
                std::vector<int64_t> shape;std::string dtype;std::vector<char> data;
                if(!readNpy(shiftFile,dtype,shape,data)||dtype!="<f4"||shape!=std::vector<int64_t>{T,2}||data.size()!=size_t(T)*2*sizeof(float))
                    return fail("--motion-shifts expects C-order float32 T,2 (dy,dx)");
                o.motion.resize(T);for(int t=0;t<T;++t)std::memcpy(o.motion[t].data(),data.data()+size_t(t)*2*sizeof(float),2*sizeof(float));
                motionDetails={{"source",shiftFile.u8string()},{"global_representative","given dy,dx"},{"local_representative","uniform field; given dy,dx"}};
            }
            if(rigidOnly) {
                if(tableFile.empty()||(o.whitening!=Whitening::PatchAnalytic&&o.whitening!=Whitening::PatchGrouped))
                    return fail("--motion-rigid-only is an ablation for patch whitening with --motion-table");
                o.motionAt={};motionDetails["local_representative"]="rigid-only ablation";
            }
        } else if(!shiftFile.empty()||!tableFile.empty()||rigidOnly)return fail("motion input is only used for motion whitening modes");
        int y0=0,y1=H,x0=0,x1=W;
        if(ops.is_object()&&ops.contains("crop")) {
            const auto crop=ops["crop"].get<std::vector<int>>();
            if(crop.size()!=4||crop[0]<0||crop[1]>H||crop[0]>=crop[1]||crop[2]<0||crop[3]>W||crop[2]>=crop[3]) return fail("invalid crop in ops.json");
            y0=crop[0];y1=crop[1];x0=crop[2];x1=crop[3];
        }
        if(bin>T) return fail("bin exceeds movie length");
        fs::create_directories(out);
        for(const auto* n:{L"denoised.npy",L"denoised.npy.new",L"diagnostics.json",L"sigma.npy",L"psd.npy",L"wiener_gain.npy",L"valid.npy",L"binned.npy"}){
            if(!checkRunFile(out/n,err))return fail(err);
            if(runPathExists(out/n))return fail("output exists; use an empty output directory");
        }
        NpyWriter writer,binned;
        if(!writer.open(out/L"denoised.npy.new","<f4",{T,H,W})) return fail("cannot open output movie");
        const size_t bp=size_t(y1-y0)*(x1-x0);
        std::vector<double> acc(bin?bp:0); std::vector<float> bv(bin?bp:0); int count=0;
        if(bin&&!binned.open(out/L"binned.npy","<f4",{T/bin,y1-y0,x1-x0})) return fail("cannot open binned output");
        Write write=[&](int t,const float* p){
            if(!writer.write(p,px*sizeof(float))) return false;
            if(bin&&t<(T/bin)*bin) {
                if(valid[t]) {
                    for(int y=y0;y<y1;++y) for(int x=x0;x<x1;++x) acc[size_t(y-y0)*(x1-x0)+x-x0]+=p[size_t(y)*W+x];
                    ++count;
                }
                if((t+1)%bin==0) {
                    for(size_t i=0;i<bp;++i) bv[i]=count?float(acc[i]/count):0;
                    if(!binned.write(bv.data(),bp*sizeof(float))) return false;
                    std::fill(acc.begin(),acc.end(),0);count=0;
                }
            }
            return true;
        };
        Diagnostics d;
        if(!denoise::run(T,H,W,read,write,valid,o,d,err)) return fail(err);
        if(!writer.close()||!binned.close()) return fail("failed to close output movie");
        if(!writeNpy(out/L"valid.npy","|u1",{T},valid)) return fail("cannot write validity mask");
        if(d.pairs&&(!writeNpy(out/L"sigma.npy","<f4",{H,W},d.sigma)||!writeNpy(out/L"psd.npy","<f4",{d.fftHeight,d.fftWidth/2+1},d.psd))) return fail("cannot write noise model");
        if(!d.wienerGain.empty()&&!writeNpy(out/L"wiener_gain.npy","<f4",{d.fftHeight,d.fftWidth/2+1},d.wienerGain)) return fail("cannot write Wiener gain");
        json j=diagnosticsJson(d,o); j["input"]=input.u8string(); j["shape"]={T,H,W}; j["crop"]={y0,y1,x0,x1}; j["bin"]=bin;
        if(o.whitening!=Whitening::Global) {
            j["whitening"]=name(o.whitening);j["model_whitened_differences"]=statsJson(d.adaptiveDifferences);
            j["model_noise_note"]="pair-average covariance, model-specific; common residual and psd.npy remain the original pooled score";
            j["model_patches"]=d.adaptivePatches;j["motion"]=motionDetails;j["motion_bins"]=o.motionBins;j["min_group_pairs"]=o.minGroupPairs;
            j["grouped_pairs"]=d.groupedPairs;j["supported_groups"]=d.supportedGroups;j["grouped_frames"]=d.groupedFrames;j["analytic_fallback_frames"]=d.fallbackFrames;
        }
        if(tiff) {
            j["tiff_reader_note"]=rec.note;j["tiff_ad_zero"]=tiffAdZero;j["tiff_subtract_ad_zero"]=subtractAdZero;
            j["channel"]=c;j["z"]=z;j["input_files"]=json::array();
            for(const auto& f:rec.dataFiles())j["input_files"].push_back(f.u8string());
        }
        std::ofstream report(out/L"diagnostics.json");report<<j.dump(2)<<"\n";report.close();
        if(!report) return fail("cannot write diagnostics");
        neo2p::renameRunEntry(out/L"denoised.npy.new",out/L"denoised.npy");
        std::printf("%s: %d x %d x %d, %d valid, %d noise pairs, %d patches, rank %.3f\n",name(o.method),T,H,W,d.validFrames,d.pairs,d.patches,d.rankMean);
        return 0;
    } catch(const std::exception& e) {return fail(e.what());}
}
} // namespace neo2p::core::vproc
