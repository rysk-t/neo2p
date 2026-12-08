// neo2p: GPL-3.0-only. DeepCAD-RT process integration; LibTorch stays in separate executable.
#include "deepcad_process.h"
#include "run_path.h"
#include "npy.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <climits>
#include <iterator>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#ifdef _WIN32
#include <windows.h>
#endif
namespace neo2p::preprocess {
namespace fs=std::filesystem;
using nlohmann::json;
using Clock=std::chrono::steady_clock;
static constexpr const char* upstream="0f53a5e09b4355d03b5ab2d9923b6caa96ddd643";
static double since(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
static std::string hex(uint64_t h){std::ostringstream s;s<<std::hex<<std::setfill('0')<<std::setw(16)<<h;return s.str();}
static void hashBytes(uint64_t& h,const void* p,size_t n){auto b=static_cast<const uint8_t*>(p);while(n--)h=(h^*b++)*1099511628211ull;}
static std::string digest(const std::string& s){uint64_t h=14695981039346656037ull;hashBytes(h,s.data(),s.size());return hex(h);}
bool DeepCadSettings::valid(std::string& err)const {
    if(!enabled)return true;
    if(device!="cuda"&&device!="cpu")return err="DeepCAD device must be cuda or cpu",false;
    if(profile!="eval"&&profile!="official")return err="DeepCAD profile must be eval or official",false;
    if(checkpoint!="last"&&checkpoint!="best")return err="DeepCAD checkpoint must be last or best",false;
    if(!std::isfinite(ramGb)||ramGb<=0||ramGb>1024)return err="DeepCAD --deepcad-ram-gb must be positive and <=1024 GiB",false;
    if(patchT<8||patchT>512||patchXY<8||patchXY>512||batch<1||batch>64||epochs<1||epochs>100000||
       steps<1||steps>1000000||valBatches<1||valBatches>100000||seed<0||seed>INT_MAX-999||
       !std::isfinite(lr)||lr<=0||!(valFraction>0&&valFraction<1))
        return err="Invalid DeepCAD training settings",false;
    return true;
}
bool DeepCadSettings::fits(int W,int H,int T,bool training,std::string& err)const {
    if(std::min({W,H,T})<8)return err="DeepCAD requires all dimensions >=8",false;
    if(!training&&profile=="official"&&std::min({W,H,T})<150)
        return err="Official DeepCAD profile requires all axes >=150; use eval on shorter/smaller input",false;
    if(training||model.empty()){
        const int end=int(T*(1-valFraction));
        if(W<patchXY||H<patchXY||end<2*patchT||T-end<2*patchT)
            return err="DeepCAD requires each member/lane train and held-out intervals >=2*patch-t and spatial axes >=patch-xy; set --deepcad-patch-t, --deepcad-patch-xy and --deepcad-val-frac explicitly (or use --deepcad-model)",false;
    }
    return true;
}
static json trainingSettings(const DeepCadSettings& s) {
    return {{"upstream",upstream},{"patch_size",{s.patchT,s.patchXY,s.patchXY}},{"batch_size",s.batch},
        {"epochs",s.epochs},{"steps_per_epoch",s.steps},{"val_batches",s.valBatches},{"seed",s.seed},
        {"lr",s.lr},{"val_fraction",s.valFraction},{"amp",s.device=="cuda"},{"device",s.device},{"guard_version",1}};
}
json deepCadSettings(const DeepCadSettings& s) {
    auto j=trainingSettings(s);j["enabled"]=s.enabled;j["profile"]=s.profile;j["checkpoint"]=s.checkpoint;j["model"]=s.model.u8string();j["ram_gb"]=s.ramGb;return j;
}
DeepCadSettings readDeepCadSettings(const json& j){
    DeepCadSettings s;s.enabled=j.at("enabled");s.profile=j.at("profile");s.model=fs::u8path(j.at("model").get<std::string>());
    auto p=j.at("patch_size");s.patchT=p.at(0);s.patchXY=p.at(1);
    if(p.at(2)!=s.patchXY)throw std::runtime_error("DeepCAD requires square spatial patches");
    s.batch=j.at("batch_size");s.epochs=j.at("epochs");s.steps=j.at("steps_per_epoch");s.valBatches=j.at("val_batches");
    s.seed=j.at("seed");s.lr=j.at("lr");s.valFraction=j.at("val_fraction");s.ramGb=j.value("ram_gb",1.);s.checkpoint=j.value("checkpoint",std::string("last"));s.device=j.value("device",std::string("cuda"));return s;
}
fs::path deepCadSelfExe(){
#ifdef _WIN32
    wchar_t p[32768];const DWORD m=GetModuleFileNameW(nullptr,p,DWORD(std::size(p)));
    if(m&&m<std::size(p))return fs::path(p);
#endif
    return {};
}
static fs::path deepCadCandidate(){
#ifdef _WIN32
    wchar_t p[32768];const DWORD n=GetEnvironmentVariableW(L"NEO2P_DEEPCAD_EXE",p,DWORD(std::size(p)));
    if(n)return n<std::size(p)?absolutePath(p):fs::path();
    const auto self=deepCadSelfExe();if(!self.empty())return self.parent_path()/"neo2p_deepcad.exe";
#endif
    return {};
}
fs::path deepCadExe(){
    if(!deepCadAvailableInBuild)return {};
    const auto p=deepCadCandidate();std::error_code ec;
    return !p.empty()&&fs::is_regular_file(p,ec)?p:fs::path();
}
std::string DeepCadCpuPolicy::cpuDenied()const {
    return "DeepCAD CPU disabled. To allow CPU, set allow_cpu: true in "+
        (file.empty()?std::string("neo2p_deepcad.yaml beside neo2p_deepcad.exe"):file.u8string())+". CPU training can be extremely slow.";
}
bool DeepCadCpuPolicy::permits(const std::string& device,std::string& err)const {
    if(device!="cuda"&&device!="cpu")return err="DeepCAD device must be cuda or cpu",false;
    if(!error.empty())return err=error,false;
    if(device=="cpu"&&!allowCpu)return err=cpuDenied(),false;
    return true;
}
DeepCadCpuPolicy deepCadCpuPolicy(const fs::path& exe){
    DeepCadCpuPolicy p;if(exe.empty())return p;
    p.file=exe.parent_path()/"neo2p_deepcad.yaml";
    auto fail=[&](const std::string& why){p.allowCpu=false;p.error="Invalid DeepCAD CPU policy "+p.file.u8string()+": "+why+"; expected allow_cpu: true or allow_cpu: false";};
    std::error_code ec;const auto status=fs::status(p.file,ec);
    if(status.type()==fs::file_type::not_found)return p;
    if(ec||!fs::is_regular_file(status)){fail("not a readable regular file");return p;}
    const auto bytes=fs::file_size(p.file,ec);
    if(ec||bytes>4096){fail("unreadable or larger than 4096 bytes");return p;}
    std::ifstream in(p.file,std::ios::binary);if(!in){fail("cannot open");return p;}
    auto trim=[](const std::string& x){const auto l=x.find_first_not_of(" \t\r");return l==std::string::npos?std::string():x.substr(l,x.find_last_not_of(" \t\r")-l+1);};
    std::string line;bool seen=false;size_t n=0;
    while(std::getline(in,line)){
        // getline consumes LF, not a lone CR. Check before stripping comments:
        // an embedded CR must never hide a second key after '#'.
        if(!line.empty()&&line.back()=='\r'&&!in.eof())line.pop_back();
        if(line.find('\r')!=std::string::npos){fail("unsupported CR-only line ending on line "+std::to_string(n+1)+" (use LF or CRLF)");return p;}
        if(++n==1&&line.compare(0,3,"\xef\xbb\xbf")==0)line.erase(0,3);
        const auto comment=line.find('#');if(comment!=std::string::npos){
            if(comment&&line[comment-1]!=' '&&line[comment-1]!='\t'){fail("comment must be separated by whitespace on line "+std::to_string(n));return p;}
            line.erase(comment);
        }
        line=trim(line);if(line.empty())continue;
        const auto colon=line.find(':');
        if(colon==std::string::npos||colon+1==line.size()||(line[colon+1]!=' '&&line[colon+1]!='\t')||trim(line.substr(0,colon))!="allow_cpu"||seen){fail("unknown, missing or duplicate key on line "+std::to_string(n));return p;}
        const auto value=trim(line.substr(colon+1));
        if(value!="true"&&value!="false"){fail("invalid boolean on line "+std::to_string(n));return p;}
        p.allowCpu=value=="true";seen=true;
    }
    if(!in.eof()||!seen)fail("missing allow_cpu key or read failure");
    return p;
}
DeepCadCpuPolicy deepCadCpuPolicy(){return deepCadCpuPolicy(deepCadCandidate());}
bool validateDeepCadDevice(const DeepCadSettings& s,std::string& err){
    if(s.enabled&&!deepCadAvailableInBuild)return err=deepCadBuildReason,false;
    return !s.enabled||deepCadCpuPolicy().permits(s.device,err);
}
const char* deepCadCpuWarning(){return "WARNING: DeepCAD CPU training can be extremely slow (40,000 patches by default); CPU inference may also take a long time. No automatic device fallback.";}

bool deepCadExport(int W,int H,int T,const std::function<bool(int,float*)>& read,
    const fs::path& inputGiven,const fs::path& maskGiven,std::vector<uint8_t>& valid,std::string& fp,const std::atomic<bool>& cancel,std::string& err,
    const DeepCadSupport& support,json* guards,std::vector<uint8_t>* acquiredFrames,const DeepCadInvalid& invalid,bool binMask){
    const auto input=ioPath(inputGiven,64),mask=ioPath(maskGiven,64);
    if(W<8||H<8||T<8)return err="DeepCAD requires all dimensions >=8",false;
    NpyWriter writer;if(!writer.open(input,"<f4",{T,H,W}))return err="cannot create DeepCAD input",false;
    const auto supportPath=input.parent_path()/"support.npy";
    const auto acquiredPath=input.parent_path()/"acquired.npy";
    if(!support&&neo2p::runPathExists(supportPath)){std::error_code ec;neo2p::removeRunEntry(supportPath,ec);if(ec)return err="cannot remove stale DeepCAD support sidecar",false;}
    NpyWriter supportWriter;
    bool guarded=bool(support)||bool(invalid);
    const size_t rw=(size_t(W)+63)/64, words=rw*H;
    std::ofstream bitsFile;
    if(!(binMask&&invalid)&&neo2p::runPathExists(input.parent_path()/"bin-invalid.bits")){std::error_code ec;neo2p::removeRunEntry(input.parent_path()/"bin-invalid.bits",ec);if(ec)return err="cannot remove stale detection mask",false;}
    if(binMask&&invalid){bitsFile.open(input.parent_path()/"bin-invalid.bits",std::ios::binary|std::ios::trunc);if(!bitsFile)return err="cannot create detection mask",false;}
    if(guarded&&!supportWriter.open(supportPath,"<i4",{T,H,2}))return err="cannot create DeepCAD measured-pixel support",false;
    std::vector<float> row(size_t(W)*H);valid.assign(T,0);std::vector<uint8_t> acquired(T,0);
    std::vector<int32_t> spans(size_t(H)*2);std::vector<int> unmeasured,missing,noSupport;
    uint64_t unsupported=0,measuredFrames=0;int framesWithClamp=0;
    const auto guardStart=Clock::now();
    for(int t=0;t<T;++t){
        if(cancel)return err="Canceled",false;
        const bool present=read(t,row.data());valid[t]=acquired[t]=present;
        if(!present){std::fill(row.begin(),row.end(),0.f);missing.push_back(t);}
        else if(!std::all_of(row.begin(),row.end(),[](float x){return std::isfinite(x);}))return err="DeepCAD input contains nonfinite pixels",false;
        std::vector<uint64_t> bits;
        if(present&&invalid&&!invalid(t,bits))return err="cannot read registered observation mask",false;
        const bool observedHoles=!bits.empty();
        if(observedHoles&&bits.size()!=words)return err="wrong registered observation mask geometry",false;
        if(binMask&&invalid){if(bits.empty())bits.resize(words);bitsFile.write(reinterpret_cast<const char*>(bits.data()),std::streamsize(words*8));if(!bitsFile)return err="cannot write detection mask",false;}
        if(guarded){
            std::fill(spans.begin(),spans.end(),0);
            if(present){
                if(!support)for(int y=0;y<H;++y)spans[2*y+1]=W;
                if(support&&!support(t,spans.data())){valid[t]=0;unmeasured.push_back(t);std::fill(spans.begin(),spans.end(),0);}
                else {
                    uint64_t n=0;for(int y=0;y<H;++y){const int lo=spans[2*y],hi=spans[2*y+1];
                        if(lo<0||lo>hi||hi>W)return err="invalid DeepCAD measured-pixel interval",false;
                        if(observedHoles){
                            int bestLo=0,bestHi=0;
                            for(int x=lo;x<hi;){if(bits[size_t(y)*rw+x/64]>>(x%64)&1ULL){++x;continue;}
                                const int begin=x;while(x<hi&&!(bits[size_t(y)*rw+x/64]>>(x%64)&1ULL))++x;
                                if(x-begin>bestHi-bestLo)bestLo=begin,bestHi=x;
                            }
                            spans[2*y]=bestLo;spans[2*y+1]=bestHi;n+=bestHi-bestLo;
                        }else n+=hi-lo;
                    }
                    if(!n){valid[t]=0;noSupport.push_back(t);}
                    else {++measuredFrames;unsupported+=row.size()-n;framesWithClamp+=n!=row.size();}
                }
            }
            if(!supportWriter.write(spans.data(),spans.size()*sizeof(int32_t)))return err="cannot write DeepCAD measured-pixel support",false;
        }
        if(!writer.write(row.data(),row.size()*4))return err="cannot write DeepCAD input",false;
    }
    if(!writer.close()||!writeNpy(mask,"|u1",{T},valid))return err="cannot close DeepCAD input/mask",false;
    if(bitsFile.is_open()){bitsFile.close();if(!bitsFile)return err="cannot close detection mask",false;}
    if(guarded&&!supportWriter.close())return err="cannot close DeepCAD measured-pixel support",false;
    if(guarded&&!support&&unsupported==0&&noSupport.empty()){std::error_code ec;neo2p::removeRunEntry(supportPath,ec);if(ec)return err="cannot remove empty support mask",false;guarded=false;}
    // Preserve the acquisition mask separately for diagnostics and preview.
    // It is never passed as the training/inference validity mask.
    if(acquired!=valid){if(!writeNpy(acquiredPath,"|u1",{T},acquired))return err="cannot write DeepCAD acquisition mask",false;}
    else if(neo2p::runPathExists(acquiredPath)){std::error_code ec;neo2p::removeRunEntry(acquiredPath,ec);if(ec)return err="cannot remove stale DeepCAD acquisition mask",false;}
    auto intervals=[](const std::vector<int>& a){json r=json::array();for(size_t i=0;i<a.size();){size_t j=i+1;while(j<a.size()&&a[j]==a[j-1]+1)++j;r.push_back({a[i],a[j-1]+1});i=j;}return r;};
    if(guards)*guards={{"motion_support",guarded},{"policy","longest contiguous measured interval per row; no motion interpolation in loss"},
        {"unmeasured_frames",unmeasured.size()},{"unmeasured_intervals",intervals(unmeasured)},
        {"acquisition_missing_frames",missing.size()},{"acquisition_missing_intervals",intervals(missing)},
        {"no_supported_pixels_frames",noSupport.size()},{"no_supported_pixels_intervals",intervals(noSupport)},
        {"frames_with_excluded_pixels",framesWithClamp},{"excluded_pixels",unsupported},
        {"valid_frames",std::count(valid.begin(),valid.end(),uint8_t(1))},
        {"acquired_frames",std::count(acquired.begin(),acquired.end(),uint8_t(1))},
        {"downstream_policy","acquired registered frames retained in detection and extraction; network-excluded pixels/frames copied unchanged"},
        {"excluded_pixel_fraction",measuredFrames?double(unsupported)/(measuredFrames*row.size()):0.},
        {"interval_convention","zero-based half-open, member-local"},{"export_s",since(guardStart)}};
    uint64_t h=14695981039346656037ull;
    hashBytes(h,&T,sizeof(T));hashBytes(h,&H,sizeof(H));hashBytes(h,&W,sizeof(W));hashBytes(h,valid.data(),valid.size());
    std::ifstream in(input,std::ios::binary);in.seekg(-std::streamoff(uint64_t(T)*row.size()*4),std::ios::end);
    for(int t=0;t<T;++t){
        if(cancel)return err="Canceled",false;
        if(!in.read(reinterpret_cast<char*>(row.data()),std::streamsize(row.size()*4)))return err="cannot hash DeepCAD input",false;
        hashBytes(h,row.data(),row.size()*4);
    }
    if(guarded){
        std::ifstream s(supportPath,std::ios::binary);s.seekg(-std::streamoff(uint64_t(T)*spans.size()*sizeof(int32_t)),std::ios::end);
        for(int t=0;t<T;++t){if(cancel)return err="Canceled",false;
            if(!s.read(reinterpret_cast<char*>(spans.data()),std::streamsize(spans.size()*sizeof(int32_t))))return err="cannot hash DeepCAD pixel support",false;
            hashBytes(h,spans.data(),spans.size()*sizeof(int32_t));}
    }
    fp=hex(h);if(acquiredFrames)*acquiredFrames=std::move(acquired);return true;
}
// Model commands have a device; diagnostic commands do not. Construct the
// mode and CPU switch only at the subprocess boundary, where the exact exe's
// policy is checked even for callers that bypass UI/CLI preflight or old children.
enum class ChildMode { Capability, Check, Train, Infer };
#ifdef _WIN32
// Windows CRT argument quoting (including embedded quotes and trailing backslashes).
static std::wstring quote(const std::wstring& a){
    std::wstring q=L"\"";size_t slash=0;
    for(auto c:a){if(c==L'\\'){++slash;continue;}if(c==L'"')q.append(slash*2+1,L'\\');else q.append(slash,L'\\');slash=0;q+=c;}
    q.append(slash*2,L'\\');q+=L'"';return q;
}
static bool child(const fs::path& exe,ChildMode mode,const std::vector<std::wstring>& a,const fs::path& log,
    const std::atomic<bool>& cancel,std::string& err,const DeepCadProgress& progress,const std::string& device={}){
    const wchar_t* command=nullptr;
    switch(mode){
        case ChildMode::Capability:command=L"--bin-sums-capability";break;
        case ChildMode::Check:command=L"--deepcad-check";break;
        case ChildMode::Train:command=L"--deepcad-train";break;
        case ChildMode::Infer:command=L"--deepcad-infer";break;
    }
    if(!command)return err="Unknown DeepCAD child command",false;
    const bool modelWork=mode==ChildMode::Train||mode==ChildMode::Infer;
    if(modelWork){if(!deepCadCpuPolicy(exe).permits(device,err))return false;}
    else if(!device.empty())return err="Device is only used for DeepCAD learning/inference",false;
    // Do not accept an independently assembled CPU switch. All callers use
    // the selected device above; there is no fallback or unguarded model mode.
    if(std::find(a.begin(),a.end(),L"--cpu")!=a.end())return err="Internal DeepCAD device argument must use the launch policy",false;
    if(cancel)return err="Canceled",false;
    if(!checkRunFile(log,err))return false;
    SECURITY_ATTRIBUTES sa{sizeof(sa),nullptr,TRUE};
    HANDLE file=CreateFileW(ioPath(log).c_str(),GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE,&sa,CREATE_ALWAYS,FILE_ATTRIBUTE_NORMAL,nullptr);
    if(file==INVALID_HANDLE_VALUE)return err="cannot create DeepCAD process log",false;
    HANDLE nul=CreateFileW(L"NUL",GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE,&sa,OPEN_EXISTING,0,nullptr);
    STARTUPINFOW si{};si.cb=sizeof(si);si.dwFlags=STARTF_USESTDHANDLES;si.hStdOutput=si.hStdError=file;si.hStdInput=nul;
    PROCESS_INFORMATION pi{};std::wstring cmd=quote(exe.wstring())+L" "+command;for(const auto& v:a){cmd+=L" ";cmd+=quote(v);}
    if(modelWork&&device=="cpu")cmd+=L" --cpu";
    const BOOL ok=CreateProcessW(exe.c_str(),cmd.data(),nullptr,nullptr,TRUE,CREATE_NO_WINDOW,nullptr,nullptr,&si,&pi);
    const auto why=GetLastError();CloseHandle(file);if(nul!=INVALID_HANDLE_VALUE)CloseHandle(nul);
    if(!ok)return err="cannot start neo2p_deepcad.exe (Windows error "+std::to_string(why)+")",false;
    CloseHandle(pi.hThread);
    std::streamoff pos=0;std::string partial,tail;
    auto drain=[&]{
        // ReadFile with explicit sharing: the CRT file sharing mode varies.
        HANDLE f=CreateFileW(ioPath(log).c_str(),GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE,nullptr,OPEN_EXISTING,0,nullptr);
        if(f==INVALID_HANDLE_VALUE)return;
        LARGE_INTEGER offset;offset.QuadPart=pos;SetFilePointerEx(f,offset,nullptr,FILE_BEGIN);
        char b[4096];DWORD n=0;while(ReadFile(f,b,sizeof(b),&n,nullptr)&&n){pos+=n;partial.append(b,n);}
        CloseHandle(f);size_t k;
        while((k=partial.find('\n'))!=std::string::npos){auto s=partial.substr(0,k);partial.erase(0,k+1);if(!s.empty()&&s.back()=='\r')s.pop_back();
            if(progress)progress(s);tail+=s+"\n";if(tail.size()>8192)tail.erase(0,tail.size()-8192);}
    };
    bool canceled=false;
    for(;;){
        const auto w=WaitForSingleObject(pi.hProcess,200);drain();
        if(cancel||w==WAIT_FAILED){canceled=true;if(w!=WAIT_OBJECT_0){TerminateProcess(pi.hProcess,1);WaitForSingleObject(pi.hProcess,INFINITE);}break;}
        if(w==WAIT_OBJECT_0)break;
    }
    drain();DWORD code=0;GetExitCodeProcess(pi.hProcess,&code);CloseHandle(pi.hProcess);
    if(canceled)return err="Canceled",false;
    if(code!=0)return err="DeepCAD process failed (exit "+std::to_string(code)+"). Check CUDA GPU / LibTorch DLLs.\n"+tail+partial,false;
    return true;
}
#else
static bool child(const fs::path&,ChildMode,const std::vector<std::wstring>&,const fs::path&,const std::atomic<bool>&,std::string& err,const DeepCadProgress&,const std::string& ={}){return err="DeepCAD process integration requires Windows",false;}
#endif
static std::string fileHash(const fs::path& p){
    std::ifstream f(p,std::ios::binary);if(!f)throw std::runtime_error("cannot read model weights");
    uint64_t h=14695981039346656037ull;std::vector<char> b(65536);
    while(f){f.read(b.data(),b.size());hashBytes(h,b.data(),size_t(f.gcount()));}
    if(!f.eof())throw std::runtime_error("cannot hash model weights");return hex(h);
}
static json readJson(const fs::path& p){std::ifstream f(ioPath(p));json j;f>>j;return j;}
static bool sameModel(const fs::path& dir,const json& expected,const std::string& fp){
    try{
        if(!fs::is_regular_file(dir/"weights.pt")||!fs::is_regular_file(dir/"weights_best.pt"))return false;
        const auto j=readJson(dir/"meta.json");
        if(j.at("fingerprint_fnv1a64")!=fp)return false;
        for(auto it=expected.begin();it!=expected.end();++it)if(j.at(it.key())!=it.value())return false;
        return true;
    }catch(...){return false;}
}
DeepCadCacheState deepCadCacheState(const DeepCadSettings& s,const fs::path& given,const std::string& fp){
    try{
        std::string why;if(!s.valid(why)||!s.model.empty()||given.empty())return DeepCadCacheState::Unknown;
        const auto cache=ioPath(given,100);const auto ts=trainingSettings(s);const auto suffix="-"+digest(ts.dump());
        if(!fp.empty())return sameModel(cache/fs::u8path(fp+suffix),ts,fp)?DeepCadCacheState::Match:DeepCadCacheState::Missing;
        std::error_code ec;
        if(!neo2p::runPathExists(cache,ec))return ec?DeepCadCacheState::Unknown:DeepCadCacheState::Missing;
        auto candidate=[&](const std::string& name){return name.size()==16+suffix.size()&&name.substr(16)==suffix&&sameModel(cache/fs::u8path(name),ts,name.substr(0,16));};
#ifdef _WIN32
        WIN32_FIND_DATAW data{};
        const auto h=FindFirstFileW((cache/L"*").c_str(),&data);
        if(h==INVALID_HANDLE_VALUE)return GetLastError()==ERROR_FILE_NOT_FOUND?DeepCadCacheState::Missing:DeepCadCacheState::Unknown;
        struct Close{HANDLE h;~Close(){FindClose(h);}} close{h};
        do{if((data.dwFileAttributes&FILE_ATTRIBUTE_DIRECTORY)&&candidate(fs::path(data.cFileName).u8string()))return DeepCadCacheState::Candidate;}while(FindNextFileW(h,&data));
        if(GetLastError()!=ERROR_NO_MORE_FILES)return DeepCadCacheState::Unknown;
#else
        for(const auto& entry:fs::directory_iterator(cache))if(candidate(entry.path().filename().u8string()))return DeepCadCacheState::Candidate;
#endif
        return DeepCadCacheState::Missing;
    }catch(...){return DeepCadCacheState::Unknown;}
}
bool deepCadBinSupported(const fs::path& scratch,const std::atomic<bool>& cancel,bool requireMask){
#ifdef _WIN32
    const auto exe=deepCadExe();if(exe.empty()||cancel)return false;
    const auto log=ioPath(scratch,100)/fs::u8path(".deepcad-capabilities-"+std::to_string(Clock::now().time_since_epoch().count())+".tmp");
    struct Cleanup{fs::path p;~Cleanup(){std::error_code ec;neo2p::removeRunEntry(p,ec);}} cleanup{log};
    std::string err;
    if(!child(exe,ChildMode::Capability,{},log,cancel,err,{}))return false;
    std::ifstream f(log);std::string line;
    return bool(std::getline(f,line))&&(line=="deepcad-bin-sums-v2"||(!requireMask&&line=="deepcad-bin-sums-v1"));
#else
    (void)scratch;(void)cancel;return false;
#endif
}
bool deepCadBinFits(const DeepCadSettings& s,int W,int H,int T,int bin){
    if(W<=0||H<=0||T<=0||bin<=0)return false;
    const int p=s.profile=="official"?150:128;
    const uint64_t frame=uint64_t(W)*H*4, patch=uint64_t(std::min(W,p))*std::min(H,p)*std::min(T,p)*4;
    // Conservative: include full support table even if no motion/align.
    const uint64_t fixed=(6+uint64_t((std::min(T,p)-1)/bin))*frame+2*patch+uint64_t(W)*4+uint64_t(T)*H*8+uint64_t(H)*((W+63)/64)*8;
    return double(fixed)<=s.ramGb*double(uint64_t(1)<<30);
}
bool deepCadRun(const DeepCadSettings& s,const fs::path& inputGiven,const fs::path& maskGiven,const std::string& fp,
    const fs::path& cacheGiven,const fs::path& outputGiven,const std::atomic<bool>& cancel,std::string& err,json& info,
    const DeepCadProgress& progress,bool trainOnly,bool allowTrain,int binSize,int binCount){
    if(!deepCadAvailableInBuild)return err=deepCadBuildReason,false;
    try{
        if(cancel)return err="Canceled",false;
        const auto exe=deepCadExe();if(exe.empty())return err="DeepCAD-RT requires neo2p_deepcad.exe beside neo2p.exe or NEO2P_DEEPCAD_EXE; build CUDA DeepCAD first",false;
        // This is an execution API, not general settings validation. Never
        // short-circuit policy on enabled=false; fail before even checking noise.
        if(!deepCadCpuPolicy(exe).permits(s.device,err))return false;
        if(!s.enabled)return err="DeepCAD execution requires an enabled DeepCAD-RT method",false;
        if(!s.valid(err))return false;
        const auto input=ioPath(inputGiven,64),mask=ioPath(maskGiven,64),output=ioPath(outputGiven,16);
        const auto ts=trainingSettings(s);const auto key=fp+"-"+digest(ts.dump());
        auto real=[](double v){std::wostringstream a;a<<std::setprecision(17)<<v;return a.str();};
        const auto log=input.parent_path()/"deepcad-process.log";
        const auto cache=ioPath(cacheGiven,100);
        fs::path model=s.model.empty()?cache/key:ioPath(absolutePath(s.model),24);
        if(s.model.empty()&&(!checkCacheDirectory(cache,err)||!checkRunTree(model,err)))return false;
        info={{"settings",deepCadSettings(s)},{"device",s.device},{"input_fingerprint",fp},{"model",model.u8string()},{"explicit_model",!s.model.empty()}};
        if(s.device=="cpu"){
            info["device_warning"]=deepCadCpuWarning();
            if(progress)progress(deepCadCpuWarning());else std::cerr<<deepCadCpuWarning()<<std::endl;
        }
        // A cheap CPU-only screen on the actual registered input, including
        // cached/explicit-model inference. The child also records it in a new
        // model's metadata when standalone training is used.
        const auto noisePath=input.parent_path()/fs::u8path("noise-"+std::to_string(Clock::now().time_since_epoch().count())+".json");
        struct NoiseCleanup{fs::path p;~NoiseCleanup(){std::error_code ec;neo2p::removeRunEntry(p,ec);}} noiseCleanup{noisePath};
        if(progress)progress("DeepCAD noise check");
        std::vector<std::wstring> check={input.wstring(),noisePath.wstring(),L"--valid",mask.wstring()};
        if(fs::is_regular_file(input.parent_path()/"support.npy")){check.push_back(L"--support");check.push_back((input.parent_path()/"support.npy").wstring());}
        if(!child(exe,ChildMode::Check,check,log,cancel,err,progress))return false;
        auto noise=readJson(noisePath);
        noise["diagnostic_source"]="measured registered frames and pixels";
        // rs030 is a useful example: almost every displacement was
        // unmeasured, so the strict teacher mask has no contiguous block.
        // An independence screen can still inspect the acquired pixels;
        // label this weaker evidence and never use it as teacher validity.
        const auto acquired=input.parent_path()/"acquired.npy";
        if((!noise.contains("lag1")||noise["lag1"].is_null())&&fs::is_regular_file(acquired)){
            const auto alternative=fs::path(noisePath.wstring()+L".acquired.json");NoiseCleanup fallbackCleanup{alternative};
            if(!child(exe,ChildMode::Check,{input.wstring(),alternative.wstring(),L"--valid",acquired.wstring()},log,cancel,err,progress))return false;
            auto fallback=readJson(alternative);
            fallback["diagnostic_source"]="acquired registered frames including unmeasured motion (diagnostic only; no teacher pixels enabled)";
            fallback["measured_only_result"]=noise;
            fallback["elapsed_s"] = fallback.value("elapsed_s",0.)+noise.value("elapsed_s",0.);
            noise=std::move(fallback);
        }
        info["temporal_noise"]=noise;
        if(noise.value("warning",false)){
            auto warn=noise.at("message").get<std::string>()+" (lag1="+noise.at("lag1").dump()+")";
            if(noise.contains("measured_only_result"))warn+="; estimated on acquired frames including unmeasured motion, for diagnosis only";
            if(progress)progress(warn);else std::cerr<<warn<<std::endl;
        }
        if(s.model.empty()){
            const bool hit=sameModel(model,ts,fp);info["cache_hit"]=hit;
            if(!hit){
                if(!allowTrain)return err="No trained model matches this registered input and settings (input fingerprint "+fp+
                    ", expected cache "+model.u8string()+"); train first or select an explicit model",false;
                if(neo2p::runPathExists(model))return err="DeepCAD cache model is incomplete or mismatched: "+model.u8string(),false;
                if(!ensureCacheDirectory(cache,err))return false;
                std::error_code ec;
                const auto part=createRunScratch(cache,key+".partial-",64,ec);
                if(part.empty())return err="Cannot stage DeepCAD model: "+ec.message(),false;
                struct Cleanup{fs::path p;~Cleanup(){std::error_code ec;neo2p::removeRunTree(p,ec);}} cleanup{part};
                if(progress)progress("DeepCAD training");
                auto n=[](auto v){return std::to_wstring(v);};
                const auto start=Clock::now();
                std::vector<std::wstring> args={input.wstring(),part.wstring(),L"--valid",mask.wstring(),
                    L"--patch-t",n(s.patchT),L"--patch-xy",n(s.patchXY),L"--batch-size",n(s.batch),L"--epochs",n(s.epochs),
                    L"--steps-per-epoch",n(s.steps),L"--val-batches",n(s.valBatches),L"--lr",real(s.lr),
                    L"--val-frac",real(s.valFraction),L"--seed",n(s.seed),L"--ram-gb",real(s.ramGb)};
                if(fs::is_regular_file(input.parent_path()/"support.npy")){args.push_back(L"--support");args.push_back((input.parent_path()/"support.npy").wstring());}
                if(!child(exe,ChildMode::Train,args,log,cancel,err,progress,s.device))return false;
                info["train_wall_s"]=since(start);
                if(!sameModel(part,ts,fp))return err="DeepCAD trained model metadata does not match input/settings",false;
                if(cancel)return err="Canceled",false;
                neo2p::renameRunEntry(part,model);
            }else{info["train_wall_s"]=0.;if(progress)progress("DeepCAD cached model");}
        }else if(trainOnly)return err="Training cannot overwrite an explicitly selected model",false;
        const auto weights=model/(s.checkpoint=="best"?"weights_best.pt":"weights.pt");
        if(!fs::is_regular_file(weights))return err="DeepCAD "+s.checkpoint+" checkpoint missing: "+weights.u8string()+" (older models may only have last)",false;
        const auto meta=readJson(model/"meta.json");info["model_input_fingerprint"]=meta.value("fingerprint_fnv1a64",std::string());
        info["model_fingerprint"]=fileHash(weights);info["model_metadata"]=meta;info["checkpoint"]=s.checkpoint;
        const auto epoch=s.checkpoint=="best"?meta.value("best_val_epoch",json(nullptr)):meta.value("last_val_epoch",meta.value("epochs",json(nullptr)));
        const auto loss=s.checkpoint=="best"?meta.value("best_val_loss",json(nullptr)):meta.value("last_val_loss",json(nullptr));
        info["checkpoint_epoch"]=epoch;info["checkpoint_val_loss"]=loss;
        if(cancel)return err="Canceled",false;
        if(trainOnly){if(progress)progress("DeepCAD complete");return true;}
        if(progress)progress("DeepCAD inference");
        const auto start=Clock::now();
        std::vector<std::wstring> args={input.wstring(),model.wstring(),output.wstring(),L"--valid",mask.wstring(),
            L"--profile",fs::path(s.profile).wstring(),L"--ram-gb",real(s.ramGb),L"--checkpoint",fs::path(s.checkpoint).wstring()};
        if(fs::is_regular_file(input.parent_path()/"support.npy")){args.push_back(L"--support");args.push_back((input.parent_path()/"support.npy").wstring());}
        if(s.profile=="eval"){args.push_back(L"--patch");args.push_back(L"128");}
        if(binSize)args.insert(args.end(),{L"--bin-sums",std::to_wstring(binSize),L"--bin-count",std::to_wstring(binCount),
            L"--acquired",(fs::is_regular_file(acquired)?acquired:mask).wstring()});
        const auto bits=input.parent_path()/"bin-invalid.bits";
        if(binSize&&fs::is_regular_file(bits))args.insert(args.end(),{L"--bin-invalid",bits.wstring()});
        if(!child(exe,ChildMode::Infer,args,log,cancel,err,progress,s.device))return false;
        if(progress)progress("DeepCAD writing output");
        info["infer_wall_s"]=since(start);info["inference"]=readJson(output.wstring()+L".json");
        if(progress)progress("DeepCAD complete");return true;
    }catch(const std::exception& e){return err=std::string("DeepCAD: ")+e.what(),false;}
}
}
