#pragma once
// neo2p: GPL-3.0-only. Standalone DeepCAD-RT process integration (no LibTorch).
#include <atomic>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

namespace neo2p::preprocess {
#ifdef NEO2P_PUBLIC_BUILD
inline constexpr bool deepCadAvailableInBuild=false;
#else
inline constexpr bool deepCadAvailableInBuild=true;
#endif
inline constexpr const char* deepCadBuildReason="DeepCAD-RT is available only in laboratory builds; unavailable in the public build.";
struct DeepCadSettings {
    bool enabled=false;
    std::string profile="eval",checkpoint="last",device="cuda";
    std::filesystem::path model;
    int patchT=128,patchXY=128,batch=2,epochs=20,steps=1000,valBatches=30,seed=0;
    double lr=5e-5,valFraction=.15,ramGb=1.;
    bool valid(std::string& err)const;
    bool fits(int W,int H,int T,bool training,std::string& err)const;
};
using DeepCadProgress=std::function<void(const std::string&)>;
// Each row contains a half-open interval of measured pixels [lo, hi).
// False: motion was not measured for this entire frame. The movie is still
// exported for exact fallback, but valid[t] is false.
using DeepCadSupport=std::function<bool(int,int32_t*)>;
using DeepCadInvalid=std::function<bool(int,std::vector<uint64_t>&)>;
std::filesystem::path deepCadExe();
std::filesystem::path deepCadSelfExe(); // actual executable, never the environment override
struct DeepCadCpuPolicy {
    std::filesystem::path file;
    bool allowCpu=false;
    std::string error;
    std::string cpuDenied()const;
    bool permits(const std::string& device,std::string& err)const;
};
// Per-installation policy; never taken from a recording, preset, or cwd.
DeepCadCpuPolicy deepCadCpuPolicy(const std::filesystem::path& childExe);
DeepCadCpuPolicy deepCadCpuPolicy();
bool validateDeepCadDevice(const DeepCadSettings&,std::string& err);
inline bool validateDeepCadSelection(const DeepCadSettings& s,bool active,std::string& err){
    // Public builds reject even a preset whose two usage checkboxes are off.
    return (!active&&(deepCadAvailableInBuild||!s.enabled))||validateDeepCadDevice(s,err);
}
const char* deepCadCpuWarning();
// A new parent can still use an older child (full float backing movie).
bool deepCadBinSupported(const std::filesystem::path& scratch,const std::atomic<bool>& cancel,bool requireMask=false);
bool deepCadBinFits(const DeepCadSettings&,int W,int H,int T,int bin);
nlohmann::json deepCadSettings(const DeepCadSettings&);
// Inspect only already existing cache manifests; exact match requires the
// exported input fingerprint. Never train or infer here.
enum class DeepCadCacheState { Unknown,Missing,Candidate,Match };
DeepCadCacheState deepCadCacheState(const DeepCadSettings&,const std::filesystem::path& cache,const std::string& fingerprint={});
DeepCadSettings readDeepCadSettings(const nlohmann::json&);
// Input is one registered member/lane, never a joined session. Mask is T uint8
// for the network. acquiredFrames optionally reports downstream availability
// before the motion/support guard; it must not be used as the network mask.
bool deepCadExport(int W,int H,int T,const std::function<bool(int,float*)>& read,
    const std::filesystem::path& input,const std::filesystem::path& mask,
    std::vector<uint8_t>& valid,std::string& fingerprint,const std::atomic<bool>& cancel,std::string& err,
    const DeepCadSupport& support={},nlohmann::json* guards=nullptr,std::vector<uint8_t>* acquiredFrames=nullptr,const DeepCadInvalid& invalid={},bool binMask=false);
bool deepCadRun(const DeepCadSettings&,const std::filesystem::path& input,const std::filesystem::path& mask,
    const std::string& fingerprint,const std::filesystem::path& cache,const std::filesystem::path& output,
    const std::atomic<bool>& cancel,std::string& err,nlohmann::json& info,
    const DeepCadProgress& progress={},bool trainOnly=false,bool allowTrain=true,int binSize=0,int binCount=0);
}
