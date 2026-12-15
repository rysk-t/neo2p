// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE).
#pragma once

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <fstream>
#include <nlohmann/json.hpp>
#include "view_process.h"
#include "scan_correct.h"
#include "denoise_llr.h"
#include "deepcad_process.h"

namespace neo2p {struct Member;}
namespace neo2p::core::vproc {struct PlaneReader;}
namespace neo2p::preprocess {

enum class ScanMode { None, Auto, File };
enum class FilterKind { None, Gaussian, Mean, Median };
// Signal is the historical name for Both.
enum class FilterScope { Detect, Signal, Extract, None };
inline bool usesDetection(FilterScope s){return s==FilterScope::Detect||s==FilterScope::Signal;}
inline bool usesExtraction(FilterScope s){return s==FilterScope::Extract||s==FilterScope::Signal;}
inline FilterScope filterScope(bool detect,bool extract){return detect?(extract?FilterScope::Signal:FilterScope::Detect):(extract?FilterScope::Extract:FilterScope::None);}
inline const char* filterScopeName(FilterScope s){return s==FilterScope::Detect?"detect":s==FilterScope::Extract?"extract":s==FilterScope::Signal?"both":"none";}
bool parseFilterScope(const std::string&,FilterScope&);
struct Filters {
    FilterKind xy=FilterKind::None, time=FilterKind::None;
    double x=0, y=0, t=0;  // sigma in pixels/frames (Gaussian), odd window size otherwise
    FilterScope scope=FilterScope::Detect;
    denoise::Method llr=denoise::Method::None;
    int llrPatch=16; // spatial patch used by MP-hard / optimal (the existing default)
    bool gat=false;
    DeepCadSettings deepcad;
    bool configured() const {return xy!=FilterKind::None || time!=FilterKind::None || llr!=denoise::Method::None || deepcad.enabled;}
    bool active() const {return configured()&&scope!=FilterScope::None;}
    bool detect() const {return configured()&&usesDetection(scope);}
    bool extract() const {return configured()&&usesExtraction(scope);}
    bool valid(std::string& err) const;
};
// Standard denoise names map to the existing XY/T filter implementation;
// the legacy parameterized flags are another spelling, not another stage.
bool setDenoiseMethod(Filters& f,const std::string& method,std::string& err);
const char* signalDenoiseWarning();
bool signalFiltered(const nlohmann::json& preprocessing);
bool summaryFiltered(const nlohmann::json& preprocessing);
struct Options {
    ScanMode scan=ScanMode::None;
    scan::PhaseKernel scanKernel=scan::PhaseKernel::Short;
    std::filesystem::path scanFile,motionFile,alignFile,alignReference;
    int scanFrames=400, firstOrdinal=-1;
    scan::GeometryOverride manualScan;
    // GUI/session choices, one entry per member (when supplied). Never
    // alter the CLI's default pixels just because inspection found phase.
    bool sessionPreset=false,sessionMotionMeasure=false; // joined preview settings: re-estimate per member and optionally register the full session
    std::vector<scan::GeometryOverride> memberScan;
    std::vector<bool> memberScanEnabled; // optional per-member scan consent
    nlohmann::json scanEvidence;          // preflight evidence for these opened members
    std::vector<std::string> scanChoiceSource; // metadata/image/user/cache/off
    nlohmann::json scanPreview;           // displayed pre-run values, persisted for comparison
    bool emitScanWarnings=false;
    int noisePairs=0;
    Filters filters;
    bool recommended=false; // resolved preset: phase-only auto, time Gaussian sigma=1, detect
    bool suggestScanGeometry=false; // additional viewer calibration diagnostics
    int previewBegin=0; // calibration sample offset within a member (advanced preview only)
    // Runtime only (never in settings / presets / ops): a saved scan_calibration.json (an earlier run's) whose members'
    // lane estimates are reused when everything that estimate depended on is the same now (the recording, the geometry
    // resolved now, the frames sampled, the kernel; the scan calibration not estimated again each Run).
    // Any difference, or an unreadable file, and the member is estimated as without it.
    std::filesystem::path scanReuse;
    bool experimental() const {
        return scan!=ScanMode::None || !alignFile.empty() || !alignReference.empty() || filters.active() || noisePairs>0;
    }
};
struct Lane { int path=0, channel=0; };
enum class Stage { Raw, Scan, Motion, Xbin, Align };
using Reader=std::function<bool(int t,int plane,float* out)>;
using DeepCadLaneSupport=std::function<bool(int t,int plane,int32_t* rows)>;
// Motion geometry in the registered grid, then conservative xbin/alignment
// support. Retain the longest contiguous measured interval of each row.
bool deepCadMotionSupport(const core::vproc::MotionTable*,const core::vproc::AlignTable*,
    int path,int channel,int t,int z,int W,int H,int xbin,int32_t* rows);
using Support=std::function<bool(int t,int x,int y)>;

struct ShotNoise {
    double gain=0, offset=0; // effective offset, sigma=0; not physical black calibration
};
// Blockwise independent mean / difference variance regression in measured raw
// coordinates, before any scan or registration interpolation.
bool calibrateShotNoise(int W,int H,int begin,int end,int plane,const Reader& raw,
                        const Support& measured,ShotNoise& model,nlohmann::json& info,
                        const std::atomic<bool>& cancel,std::string& err);
class Anscombe {
public:
    explicit Anscombe(ShotNoise model);
    float forward(float value)const;
    float inverse(float value)const;
private:
    ShotNoise model_;
    std::vector<double> z_,lambda_;
};
using ShotModel=std::function<const ShotNoise*(int plane,int segment)>;

nlohmann::json settings(const Options& o,const std::string& fingerprint);
// Compare correction values, not timing/progress, from the displayed plan
// and the actual run. Missing values are not silently treated as equal.
bool sameScanValues(const nlohmann::json& expected,const nlohmann::json& actual);
// FNV-1a over canonical JSON, not a security hash.
std::string fingerprint(const nlohmann::json& j);

// One ordered raw-coordinate source. The none route in the callers is deliberately
// retained for bitwise compatibility; this chain is opt-in. Calibration is per member and lane.
class Chain {
public:
    Chain(const std::vector<Member>& members,int xbin);
    ~Chain();
    // Empty out: compute the same calibration without publishing a file
    // (the extraction window's background preflight).
    bool calibrate(const Options& o,const std::filesystem::path& out,std::string& report,
                   std::string& err,const std::atomic<bool>& cancel,int threads=0,
                   const std::filesystem::path& saveAs={},const nlohmann::json* savedCalibration=nullptr);
    const std::string& id() const {return fingerprint_;}
    const nlohmann::json& calibration() const {return manifest_;}
    const nlohmann::json& scanDirections() const {return scanDirections_;}
    bool floatPath() const {return useFloat_;}
    void motion(const core::vproc::MotionTable* m){motion_=m;}
    void align(const core::vproc::AlignTable* a){align_=a;}
    int width(Stage s) const {return s==Stage::Xbin||s==Stage::Align?W_/xbin_:W_;}
    int height() const {return H_;}
    std::vector<int> boundaries() const;
    const scan::ScanGeometry& geometry(int t)const;
    bool measured(int t,int x,int y)const;
    int64_t ordinal(int t)const;
    // Values and optional packed support from one read and warp (Motion/Xbin/Align only).
    // sourceForTest injects partial raw support, which current whole-page readers cannot produce.
    bool read(int t,Lane lane,Stage stage,float* out,std::vector<uint64_t>* invalid=nullptr,const core::Frame* sourceForTest=nullptr)const;
    // Packed observation support on the registered/xbinned/aligned grid. Independent of whether a motion shift was measured.
    bool observed(int t,Lane lane,std::vector<uint64_t>& invalid)const;
    // Sum of elapsed time inside each worker (not parallel wall time).
    std::string takeReadTiming()const;
    bool measure(int path,const core::vproc::MotionOptions& o,const std::vector<std::vector<int>>& lanes,
                 core::motion::ThreadPool& pool,std::vector<core::vproc::PlaneMotion>& out,
                 const std::atomic<bool>& cancel,std::string& err,std::atomic<int>* done=nullptr)const;
private:
    struct MemberCal {
        scan::ScanGeometry geometry;
        int firstOrdinal=0;
        std::vector<std::unique_ptr<scan::ScanCorrection>> correction;
    };
    size_t memberAt(int t)const;
    struct ReadScratch;
    bool raw(size_t m,int t,Lane lane,float* out,core::vproc::PlaneReader& rd,const scan::ScanCorrection* shortPhase=nullptr,int64_t ordinal=0)const;
    std::unique_ptr<ReadScratch> takeScratch()const;
    void giveScratch(std::unique_ptr<ReadScratch> s)const;
    const std::vector<Member>& members_;
    int W_,H_,T_,xbin_;
    bool useFloat_=false;
    std::vector<MemberCal> cal_;
    std::string fingerprint_;
    nlohmann::json manifest_;
    nlohmann::json scanDirections_;
    const core::vproc::MotionTable* motion_=nullptr;
    const core::vproc::AlignTable* align_=nullptr;
    mutable std::array<std::atomic<int64_t>,5> readTiming_{};
    mutable std::mutex scratchMutex_;
    mutable std::vector<std::unique_ptr<ReadScratch>> scratch_;
};

// Empty support means an entirely observed source. Gaps are interpolation metadata,
// independent of observation validity. A scan FIR rejects an incomplete whole row.
void sourceObservationSupport(const core::Frame* source,int channel,bool corrected,std::vector<uint8_t>& support);
using ObservationReader=std::function<bool(int,int,std::vector<uint64_t>&)>;
// Row-packed observation support; an empty bit mask means all pixels observed.
bool observationAt(const std::vector<uint64_t>* invalid,int W,size_t i);
bool addObserved(int W,int H,const float* values,const std::vector<uint64_t>& invalid,
                 std::vector<double>& sum,std::vector<int>& counts);
std::vector<float> observedMean(const std::vector<double>& sum,const std::vector<int>& counts);
struct AutoMean {
    std::vector<float> mean;
    std::vector<int> counts;
    int acquired=0;
};
// Step 8 Auto uses the same spread of up to 200 centers, independently per lane.
bool sampleAutoMean(int W,int H,int T,int plane,const Reader&,const ObservationReader&,
                    const std::atomic<bool>& cancel,AutoMean&,std::string& err);
// A true 2-D median or separable Gaussian. Repeated spatial edges.
void spatialFilter(int W,int H,const Filters& o,const float* in,float* out,const std::vector<uint64_t>* invalid=nullptr);
// Temporal reduction on a caller-supplied valid window, absent neighbors omitted.
// The center must be present; callers never turn a missing center into a measurement.
void temporalReduce(const std::vector<const float*>& frames,const std::vector<double>& weights,
                    FilterKind kind,size_t px,float* out,int W=0,const std::vector<const std::vector<uint64_t>*>& invalid={});

// Finite XY/T filters can consume the registered frames already owned by a
// caller's bounded ring. Only valid centres are emitted. Frame preparation is
// done once, temporal taps are in the original order, and GAT is inverted
// after the temporal reduction (same arithmetic as FilteredMovie).
struct FilterCounts {
    uint64_t forwardClip=0,forwardTotal=0,inverseFloor=0,inverseTotal=0;
    void add(const FilterCounts& b) {
        forwardClip+=b.forwardClip;forwardTotal+=b.forwardTotal;
        inverseFloor+=b.inverseFloor;inverseTotal+=b.inverseTotal;
    }
};
class FiniteFilter {
public:
    bool init(int W,int H,int T,const std::vector<int>& planes,const std::vector<int>& cuts,
              const Filters& f,const ShotModel& shot,std::string& err,uint64_t maxRingBytes=uint64_t(1)<<30);
    int radius()const{return int(weights_.size()/2);}
    bool needsPrepared()const{return f_.gat||f_.xy!=FilterKind::None;}
    int segment(int t)const{return segments_[size_t(t)];}
    int first(int t)const{return std::max(cuts_[size_t(segment(t))],t-radius());}
    int last(int t)const{return std::min(cuts_[size_t(segment(t))+1]-1,t+radius());}
    int members()const{return int(cuts_.size())-1;}
    void prepare(int t,int planeIndex,const float* raw,float* out,FilterCounts& counts,const std::vector<uint64_t>* invalid=nullptr)const;
    // taps is indexed by consecutive t=first(t)..last(t); null means missing.
    void reduce(int t,int planeIndex,const std::vector<const float*>& taps,float* out,FilterCounts& counts,
                const std::vector<const std::vector<uint64_t>*>& invalid={})const;
    // Random diagnostic read (auto size/noise diagnostics only); bounded
    // window, no disk, no interaction with the streaming pass's counts.
    bool read(int t,int plane,const Reader& base,float* out,const ObservationReader& invalid={})const;
    nlohmann::json diagnostics(const std::vector<FilterCounts>& counts)const;
private:
    struct Model { std::unique_ptr<Anscombe> gat; float offset=0; };
    const Model& model(int t,int p)const{return models_[size_t(p)*members()+segment(t)];}
    int W_=0,H_=0,T_=0;
    size_t px_=0;
    Filters f_;
    std::vector<int> planes_,cuts_,segments_;
    std::vector<double> weights_;
    std::vector<Model> models_;
};

// Maximum simultaneously live scratch bytes; child output from earlier
// lanes/members is retained, input and sidecars only for the current one.
uint64_t filterScratchBytes(int W,int H,int T,size_t planes,const std::vector<int>& cuts,bool deepcad,
                            bool support,bool observation,int binSize=0,int binCount=0);
bool filterScratchFits(uint64_t available,uint64_t bytes,uint64_t reserve);
struct FilterTiming {
    double read=0,spatial=0,temporal=0,write=0;
};

// Materialize filtered frames in an automatically removed temporary float file.
// One ordered pass per lane, bounded ring memory, same result for binning and
// subsequent random/repeated reads by the extraction. Segments never mix.
class FilteredMovie {
public:
    ~FilteredMovie();
    bool build(int W,int H,int T,const std::vector<int>& planes,const std::vector<int>& cuts,
               const Filters& f,const Reader& base,const std::filesystem::path& scratch,
               const std::atomic<bool>& cancel,std::string& err,const ShotModel& shot={},
               int threads=0,nlohmann::json* diagnostics=nullptr,FilterTiming* timing=nullptr,
               const std::vector<std::filesystem::path>& caches={},const DeepCadProgress& progress={},const DeepCadLaneSupport& support={},int binSize=0,int binCount=0,
               const ObservationReader& invalid={},uint64_t scratchLimitForTest=UINT64_MAX);
    // Availability of the registered acquisition, not the network's motion mask.
    bool valid(int t,int plane)const;
    bool read(int t,int plane,float* out)const;
    // Only for direct DeepCAD bin sums, in global bin order.
    bool readBinSum(int b,int plane,float* out)const;
private:
    std::filesystem::path path_;
    mutable std::ifstream in_;
    // DeepCAD's child writes the backing NPY directly, avoiding an extra
    // copy into the aggregate raw-float temporary file.
    struct DeepPart {
        std::filesystem::path path;
        mutable std::ifstream in;
        std::streamoff offset=0;
    };
    std::vector<DeepPart> deepParts_;
    std::vector<int> cuts_;
    mutable std::mutex mutex_;
    std::vector<int> planes_;
    std::vector<uint8_t> valid_;
    size_t px_=0;int T_=0,binSize_=0,binCount_=0;
};

// Deterministic adjacent-frame differences, separated by member boundaries.
// The optional support predicate excludes original gaps at raw/scan stages.
bool noiseDiagnostic(int W,int H,const std::vector<int>& cuts,int maxPairs,
                     const Reader& src,int plane,const Support& support,int step,
                     const std::filesystem::path& prefix,nlohmann::json& info,
                     const std::atomic<bool>& cancel,std::string& err);

} // namespace neo2p::preprocess
