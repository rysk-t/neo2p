// neo2p: GPL-3.0-only. Result provenance lives outside replaceable plane folders.
#pragma once
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>
#include "session.h"
#include "run_path.h"
#include "view_process.h"

namespace neo2p {

// data.bin and its sidecar stay together when a history restore replaces the plane's ops.
inline constexpr const char* kMovieOrigin = "data.bin.run.json";
bool publishRunMovie(const std::filesystem::path& staged, const std::filesystem::path& movie, const std::string& runId,
                     int plane, const std::atomic<bool>& cancel, std::string& err);
bool matchesRunMovie(const std::filesystem::path& movie, const std::string& runId, int plane);
void removeRunMovie(const std::filesystem::path& movie, std::error_code& ec);

// An optional identity for new result motion tables. Uses ordered member
// recording identities (not ops mtimes); empty only if identity is unavailable.
std::string motionRecordingFingerprint(const std::vector<const core::vproc::Recording*>& records);
std::string motionRecordingFingerprint(const core::vproc::Recording& recording);
// Interactive display may use a table covering only some paths. Every
// included path must belong to these frames and this coordinate system.
bool matchesMotionCache(const core::vproc::MotionTable& table,int frames,const core::vproc::Recording& first,
                        const std::string& recordingId,const std::string& scanId,std::string& err);
template<class M> std::string motionRecordingFingerprint(const std::vector<M>& members){
    std::vector<const core::vproc::Recording*> records;
    for(const auto& m:members)records.push_back(m.r.get());
    return motionRecordingFingerprint(records);
}
enum class MotionFileSource {Explicit,SelectedResult,OtherResult,RecordingCache,CompatibilityRoot};
const char* motionFileSourceName(MotionFileSource source);
bool resultMotionInterpolation(const nlohmann::json&,core::motion::Interpolation&,std::string& err);
// Current ops link the run index by ID. Older ops directly name an absolute
// or output-relative artifact. The external absolute keys remain for readers
// that predate the index.
bool resolveResultArtifact(const nlohmann::json&,const std::filesystem::path& root,const char* key,std::filesystem::path&);
struct MotionSelection {
    std::filesystem::path file;
    std::shared_ptr<core::vproc::MotionTable> table;
    MotionFileSource source=MotionFileSource::Explicit;
};

// Snapshot live plane ops BEFORE moving any plane into rollback/Undo.
// All implicit motion File callers use the same rules:
// (a) selected result references are authoritative;
// (b) invalid authoritative or different compatible tables require explicit File;
// (c) with no selected reference, try a unique other full-coverage result,
//     then recording cache, then a recording-bound root compatibility table.
class PreviousResults {
public:
    explicit PreviousResults(const std::filesystem::path& root);
    bool motion(const std::vector<Member>& session,const std::vector<int>& which,
                const std::string& scanId,const std::filesystem::path& explicitFile,
                MotionSelection& selected,std::string& err,std::optional<core::motion::Interpolation> overrideMode={},
                bool cacheOnly=false)const;
    bool scan(const std::vector<Member>& session,const std::vector<int>& which,
              std::filesystem::path& chosen,std::string& err)const;
private:
    std::filesystem::path root_;
    std::map<int,nlohmann::json> planes_;
};

// Every run has its own immutable location for calibration, motion (JSON
// and paired F32), and alignment. Even a canceled/partial run cannot
// mutate the files referenced by an existing plane or its Undo backup.
// The lifetime encloses GUI RunFolders: cleanup is AFTER rollback, never
// before a possible restore. Only the current run's unreferenced directory
// is deleted; CLI partial success and Undo/rollback backups are preserved.
inline std::string compatibilityName(const std::string& name){
    const auto p=std::filesystem::u8path(name);
    auto stem=p.stem().u8string();
    if(stem.size()>60)for(const std::string suffix:{"_motion","_align"})
        if(stem.size()>=suffix.size()&&stem.compare(stem.size()-suffix.size(),suffix.size(),suffix)==0)
            return boundedName(stem.substr(0,stem.size()-suffix.size()),60-suffix.size())+suffix+p.extension().u8string();
    return boundedName(stem,60)+p.extension().u8string();
}

class RunArtifacts {
public:
    explicit RunArtifacts(const std::filesystem::path& root):previous(ioPath(root,48)),root_(ioPath(root,48)){}
    RunArtifacts(const RunArtifacts&)=delete;
    RunArtifacts& operator=(const RunArtifacts&)=delete;
    ~RunArtifacts(){try{discardIfUnreferenced();}catch(...){/* keep on uncertainty */}}
    const PreviousResults previous;
    bool prepare(const std::vector<std::string>& names,std::string& err);
    bool record(const nlohmann::json& records,const std::string& sessionFingerprint,const std::string& scanFingerprint,
                const std::vector<int>& planes,std::string& err);
    std::string id()const{return dir_.filename().u8string();}
    // Publish after the GUI commits. Auto may backfill a missing cache from
    // an older result. Replaying a file must never replace an existing cache.
    std::shared_ptr<const core::vproc::MotionTable> motionForViewer;
    bool fillMissingCacheOnly=false;
    void publishMotionCache(const std::vector<Member>& session,std::string& report)const;
    std::filesystem::path file(const std::string& name,std::string& err) {
        namespace fs=std::filesystem;
        const auto base=root_/"_run_artifacts";
        if(!checkRunDirectory(base,err))return {};
        if(dir_.empty()){
            std::error_code ec;
            fs::create_directories(ioPath(base),ec);
            if(ec){err="Cannot create run artifacts directory "+base.u8string()+": "+ec.message();return {};}
            static std::atomic<unsigned> serial{0};
            for(int attempt=0;attempt<100;++attempt){
                const auto tick=uint64_t(std::chrono::system_clock::now().time_since_epoch().count());
                const auto code=(tick+serial++)&0xffffffffffffULL;
                const char* hex="0123456789abcdef";std::string id;
                for(int i=11;i>=0;--i)id+=hex[(code>>(i*4))&15];
                const auto candidate=base/fs::u8path(id);
                ec.clear();
                if(fs::create_directory(ioPath(candidate),ec)){dir_=candidate;break;}
                if(ec){err="Cannot reserve run artifacts directory "+candidate.u8string()+": "+ec.message();return {};}
            }
            if(dir_.empty()){err="Cannot reserve unique run artifacts directory";return {};}
        }
        const auto result=dir_/std::filesystem::u8path(name);
        if(!checkRunDirectory(dir_,err)||!checkRunFile(result,err))return {};
        return result;
    }
    // Keep first-run conventional filenames for older CLI scripts; these
    // are compatibility copies, never updated and never used by new ops.
    void firstAlias(const std::filesystem::path& file,const std::string& name,bool paired=false){aliases_.push_back({file,name,paired});}
    void publishFirstAliases(std::string& report)const{
        namespace fs=std::filesystem;
        for(const auto& a:aliases_){
            const auto old=ioPath(root_/fs::u8path(a.name));
            const auto dst=ioPath(root_/fs::u8path(compatibilityName(a.name)));
            const auto src=ioPath(a.file);
            std::error_code ec;
            auto binary=src;binary.replace_extension(".f32");
            auto dstBinary=dst;dstBinary.replace_extension(".f32");
            auto oldBinary=old;oldBinary.replace_extension(".f32");
            std::string why;
            if(!checkRunFile(dst,why)||(a.paired&&!checkRunFile(dstBinary,why))){
                report+="Not publishing compatibility copy: "+why+"\n";continue;
            }
            if(old.filename().wstring().size()<=255&&
               (runPathExists(old,ec)||ec||(a.paired&&(runPathExists(oldBinary,ec)||ec))))continue;
            // Do not overwrite even an older result's fixed-name pair.
            if(runPathExists(dst,ec)||ec||(a.paired&&(runPathExists(dstBinary,ec)||ec)))continue;
            if(!fs::copy_file(src,dst,fs::copy_options::none,ec)){
                report+="Cannot publish first compatibility copy "+dst.u8string()+": "+ec.message()+"\n";continue;
            }
            if(a.paired&&runPathExists(binary,ec)&&!ec)
                if(!fs::copy_file(binary,dstBinary,fs::copy_options::none,ec))
                    report+="Cannot publish first compatibility binary "+dstBinary.u8string()+": "+ec.message()+"\n";
        }
    }
private:
    void discardIfUnreferenced()const {
        namespace fs=std::filesystem;
        if(dir_.empty())return;
        const auto owned=normalizedLogicalPath(dir_);
        std::string why;
        if(!checkRunDirectory(dir_.parent_path(),why)||!checkRunTree(dir_,why)||!checkRunFile(root_/"run_index.json",why))return;
        const auto unreferenced=[&](auto&& self,const fs::path& parent,bool selectedRoot)->bool{
            std::vector<fs::path> names;
            if(!runChildren(parent,names,why,selectedRoot))return false;
            for(const auto& name:names){
                const auto p=ioPath(parent,48)/name;
                if(selectedRoot&&name=="_run_artifacts")continue;
                // A linked output might contain ops we cannot safely enumerate.
                // Preserve artifacts on uncertainty.
                RunEntry kind;if(!inspectRunEntry(p,kind,why))return false;
                if(kind==RunEntry::Directory){if(!self(self,p,false))return false;continue;}
                if(name!="ops.json")continue;
                if(kind!=RunEntry::File)return false;
                std::ifstream in(ioPath(p));
                const auto j=nlohmann::json::parse(in,nullptr,false);
                if(!j.is_object()||j.value("run_id",std::string())==id())return false;
                for(const auto* key:{"motion_file","scan_calibration_file","alignment_file"}){
                    auto f=fs::u8path(j.value(key,std::string()));
                    if(f.empty())continue;
                    if(!isAbsolutePath(f))f=root_/f;
                    if(normalizedLogicalPath(f).parent_path()==owned)return false;
                }
            }
            return true;
        };
        if(!unreferenced(unreferenced,root_,true))return;
        std::error_code ec;
        removeRunTree(dir_,ec);
        if(!ec){discardIndex();removeRunEntry(dir_.parent_path(),ec);} // remove base only if empty
    }
    void discardIndex()const;
    struct Alias{std::filesystem::path file;std::string name;bool paired;};
    std::filesystem::path root_,dir_;
    std::vector<Alias> aliases_;
    std::vector<std::string> names_;
};

} // namespace neo2p
