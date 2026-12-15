// neo2p: GPL-3.0-only. File selection from immutable result provenance.
#include "run_artifacts.h"
#include "plane_specs.h"
#include "export_file.h"
#include "preprocess_preview.h"

#include <algorithm>
#include <array>
#include <cctype>

namespace neo2p {
namespace fs=std::filesystem;
using nlohmann::json;
using core::vproc::MotionTable;
using core::vproc::Recording;
using core::vproc::motionCacheFile;

bool publishRunMovie(const fs::path& staged, const fs::path& movie, const std::string& runId, int plane,
                     const std::atomic<bool>& cancel, std::string& err) {
    const auto sidecar = ioPath(movie.parent_path() / kMovieOrigin, 48);
    if (!checkRunFile(sidecar, err) || !checkRunFile(staged, err)) return false;
    std::error_code ec;
    const auto modified = fs::last_write_time(ioPath(staged), ec);
    if (ec || runId.empty()) return err = "Cannot identify data.bin for this Run", false;
    core::vproc::ExportFile origin, binary;
    if (!origin.create(sidecar, err)) return false;
    std::ofstream out(origin.path);
    out << json{{"run_id",runId},{"plane",plane},{"modified",modified.time_since_epoch().count()}} << '\n';
    out.close();
    if (!out) return err = "Cannot write " + sidecar.u8string(), false;
    // Publish the sidecar first, with rollback if replacing the binary fails.
    binary.path = staged;
    return core::vproc::publishExport(binary, movie, origin, sidecar, cancel, err);
}

bool matchesRunMovie(const fs::path& movie, const std::string& runId, int plane) {
    if (runId.empty()) return false;
    const auto sidecar = ioPath(movie.parent_path() / kMovieOrigin);
    std::string err;
    if (!checkRunFile(sidecar, err) || !checkRunFile(movie, err)) return false;
    std::ifstream in(sidecar);
    if (!in) return false;
    const auto origin = json::parse(in, nullptr, false);
    std::error_code ec;
    const auto modified = fs::last_write_time(ioPath(movie), ec);
    return !ec && origin.is_object() && origin.contains("run_id") && origin.at("run_id") == runId &&
           origin.contains("plane") && origin.at("plane") == plane &&
           origin.contains("modified") && origin.at("modified") == modified.time_since_epoch().count();
}

void removeRunMovie(const fs::path& movie, std::error_code& ec) {
    removeRunEntry(movie, ec);
    if (ec) return;
    const auto sidecar = movie.parent_path() / kMovieOrigin;
    RunEntry kind;
    std::string why;
    if (inspectRunEntry(sidecar, kind, why) && kind == RunEntry::File) removeRunEntry(sidecar, ec);
}

std::string motionRecordingFingerprint(const Recording& r){
    std::vector<const Recording*> records;
    if(r.joined())for(const auto& member:r.members())records.push_back(member.get());
    else records.push_back(&r);
    return motionRecordingFingerprint(records);
}

std::string motionRecordingFingerprint(const std::vector<const Recording*>& records){
    try{
        json members=json::array();
        for(const auto* r:records){
            if(!r)return {};
            auto id=preprocess::recordingIdentity(*r);
            // Footers/gap metadata may be loaded lazily in the viewer.
            // The input file identity, shape and frame split are stable.
            id.erase("metadata_fingerprint");
            if(id.at("files").empty())return {};
            for(const auto* key:{"files","configs"})for(auto& item:id.at(key)){
                std::error_code ec;
                const auto p=fs::u8path(item.at("path").get<std::string>());
                const auto canonical=fs::weakly_canonical(p,ec);
                auto name=(ec?p:canonical).u8string();
#ifdef _WIN32
                for(char& c:name)c=char(std::tolower(static_cast<unsigned char>(c)));
#endif
                item["path"]=name;
            }
            members.push_back(std::move(id));
        }
        return members.empty()?std::string():preprocess::fingerprint(members);
    }catch(const std::exception&){return {};} // unavailable original file: do not claim identity
}

bool matchesMotionCache(const MotionTable& table,int frames,const Recording& first,
                        const std::string& recordingId,const std::string& scanId,std::string& err){
    if(!table.validateGeometry(frames,first.Z,err))return false;
    if(table.scanFingerprint!=scanId)return err="Motion table uses different scan coordinates",false;
    if(!table.recordingFingerprint.empty()&&table.recordingFingerprint!=recordingId)
        return err="Motion table belongs to another recording or session",false;
    if(table.planes.empty())return err="Empty motion table",false;
    for(const auto& p:table.planes){
        if(p.plane<0||p.plane>=first.planes||p.width!=first.W||p.height!=first.H)
            return err="Motion table plane dimensions differ",false;
        for(int c:p.channels)if(c<0||c>=first.adCh)return err="Motion table channel differs",false;
    }
    return true;
}

// Copy the already serialized result without re-encoding a potentially large
// nonrigid table. The optional binary is hash-bound to the JSON by MotionTable.
static bool copyMotionCache(const fs::path& source,const fs::path& dest,std::string& err){
    const auto copy=[&](const fs::path& from,const fs::path& to){
        core::vproc::ExportFile temp;
        if(!checkRunFile(from,err)||!checkRunFile(to,err)||!temp.create(to,err))return false;
        std::error_code ec;
        if(!fs::copy_file(ioPath(from),temp.path,fs::copy_options::overwrite_existing,ec))
            return err="Cannot copy "+from.u8string()+": "+ec.message(),false;
        return temp.publish(to,err);
    };
    if(!copy(source,dest))return false;
    auto binary=source,cache=dest;
    binary.replace_extension(".f32");cache.replace_extension(".f32");
    if(runPathExists(ioPath(binary))&&!copy(binary,cache))err="Binary motion cache skipped: "+err;
    return true;
}

void RunArtifacts::publishMotionCache(const std::vector<Member>& session,std::string& report)const{
    if(!motionForViewer||session.empty())return;
    const auto& m=*motionForViewer;
    const auto& r=*session.front().r;
    std::string why;
    try{
        const auto base=session.size()>1?sessionStem(session)+"_session":session.front().e.name;
        if(fillMissingCacheOnly&&runPathExists(ioPath(motionCacheFile(r,base,m.scanFingerprint))))return;
        const auto dest=motionCacheFile(r,base,m.scanFingerprint,true);
        if(dest.empty())why="no cache location";
        else if(m.recordingFingerprint.empty()||m.recordingFingerprint!=motionRecordingFingerprint(session))
            why="recording identity unavailable or changed";
        else if(ensureCacheDirectory(dest.parent_path(),why)){
            // A run may have measured just one path. Keep the other paths
            // only when the table describes the same measurement settings.
            MotionTable previous;
            const MotionTable* share=&m;
            bool partial=false;
            for(int path=0;path<r.planes;++path)if(!m.plane(path))partial=true;
            if(partial){
                std::string ignored;
                if(previous.load(motionCacheFile(r,base,m.scanFingerprint),ignored)&&previous.fullPrecision&&
                   previous.recordingFingerprint==m.recordingFingerprint&&
                   matchesMotionCache(previous,m.T,r,m.recordingFingerprint,m.scanFingerprint,ignored)&&sameMotionMeasurement(previous.opt,m.opt,m.T)&&
                   previous.opt.interpolation==m.opt.interpolation){
                    auto& paths=previous.planes;
                    paths.erase(std::remove_if(paths.begin(),paths.end(),[&](const auto& p){return m.plane(p.plane)!=nullptr;}),paths.end());
                    if(!paths.empty()){
                        paths.insert(paths.end(),m.planes.begin(),m.planes.end());
                        share=&previous;
                    }
                }
            }
            if(share==&m?copyMotionCache(dir_/"motion.json",dest,why):share->save(dest,why,true,m.recordingFingerprint)){
                report+="Motion cache for the viewer: "+dest.u8string()+"\n";
                if(!why.empty())report+=why+"\n";
                return;
            }
        }
    }catch(const std::exception& e){why=e.what();}
    report+="Cannot share motion cache with the viewer: "+why+"\n";
}

const char* motionFileSourceName(MotionFileSource source){
    switch(source){
    case MotionFileSource::SelectedResult:return "selected plane result";
    case MotionFileSource::OtherResult:return "compatible other result";
    case MotionFileSource::RecordingCache:return "recording cache";
    case MotionFileSource::CompatibilityRoot:return "compatibility root";
    default:return "explicit file";
    }
}

bool resultMotionInterpolation(const json& ops,core::motion::Interpolation& mode,std::string& err){
    mode=core::motion::Interpolation::Bilinear;
    try{
        const auto m=ops.find("motion");
        if(m==ops.end()||m->is_null())return true;
        if(!m->is_object())return err="Invalid result motion metadata",false;
        if(m->contains("interpolation"))mode=core::motion::parseInterpolation(m->at("interpolation").get<std::string>());
        return true;
    }catch(const std::exception& e){return err=std::string("Cannot restore motion interpolation: ")+e.what(),false;}
}

PreviousResults::PreviousResults(const fs::path& root):root_(root){
    std::string reason;std::vector<fs::path> names;
    if(!runChildren(root,names,reason,true))return;
    for(const auto& leaf:names){
        const auto name=leaf.u8string();
        if(name.size()<=5||name.compare(0,5,"plane")!=0||
            name.find_first_not_of("0123456789",5)!=std::string::npos)continue;
        try{
            const int k=std::stoi(name.substr(5));
            if(name!="plane"+std::to_string(k))continue;
            const auto plane=ioPath(root,48)/leaf;
            const auto p=plane/"ops.json";
            std::string why;
            if(!checkRunDirectory(plane,why)||!checkRunFile(p,why))continue;
            std::error_code x;
            if(!neo2p::runPathExists(ioPath(p),x)&&!x)continue; // empty plane folder, no result
            std::ifstream in(ioPath(p));
            planes_.emplace(k,json::parse(in,nullptr,false));
        }catch(const std::exception&){continue;}
    }
}

namespace {
bool sameFile(const fs::path& saved,const fs::path& current){
    if(saved.empty()||current.empty())return false;
    if(normalizedLogicalPath(saved)==normalizedLogicalPath(current))return true;
    std::error_code ec;return fs::equivalent(saved,current,ec)&&!ec;
}

bool sameTable(const fs::path& a,const fs::path& b){
    if(a==b)return true;
    if(a.extension()!=b.extension()||(a.extension()!=".json"&&a.extension()!=".f32"))return false;
    std::error_code ec;
    if(!fs::is_regular_file(ioPath(a),ec)||ec||!fs::is_regular_file(ioPath(b),ec)||ec)return false;
    // Same-content snapshots are one candidate, including the F32 pair.
    auto equal=[](const fs::path& x,const fs::path& y){
        std::error_code e;
        const bool hasX=neo2p::runPathExists(ioPath(x),e);if(e)return false;
        const bool hasY=neo2p::runPathExists(ioPath(y),e);if(e||hasX!=hasY)return false;
        if(!hasX)return true;
        const auto size=fs::file_size(ioPath(x),e);if(e||fs::file_size(ioPath(y),e)!=size||e)return false;
        std::ifstream p(ioPath(x),std::ios::binary),q(ioPath(y),std::ios::binary);
        std::array<char,65536> v{},w{};
        if(!p||!q)return false;
        for(;;){
            p.read(v.data(),v.size());q.read(w.data(),w.size());
            if(p.gcount()!=q.gcount())return false;
            if(!std::equal(v.begin(),v.begin()+p.gcount(),w.begin()))return false;
            if(p.eof()&&q.eof())return !p.bad()&&!q.bad();
            if(!p||!q)return false;
        }
    };
    auto aj=a,bj=b,ab=a,bb=b;
    aj.replace_extension(".json");bj.replace_extension(".json");
    ab.replace_extension(".f32");bb.replace_extension(".f32");
    return equal(aj,bj)&&equal(ab,bb);
}

// "Unknown" supports old GUI ops that have no recording name: a table
// bound to this recording by its own fingerprint/cache path can still be
// used. A contradictory path/channel/recording/shape is never unknown.
enum class Identity {Mismatch,Unknown,Match};
Identity resultIdentity(const json& j,const std::vector<Member>& session,const PlaneSpec& spec){
    try{
        const auto& r=*session.front().r;
        if(j.value("path",-1)!=spec.path||j.value("channel",-1)!=spec.channel||
            j.value("nframes",-1)!=session.back().t0+session.back().r->T||
            j.value("Ly",-1)!=r.H||j.value("Lx",-1)!=r.W/std::max(1,j.value("xbin",1)))return Identity::Mismatch;
        if(j.contains("filelist")){
            const auto files=j.at("filelist").get<std::vector<std::string>>();
            const auto frames=j.at("frames_per_file").get<std::vector<int>>();
            if(files.size()!=session.size()||frames.size()!=session.size())return Identity::Mismatch;
            for(size_t i=0;i<session.size();++i)
                if(frames[i]!=session[i].r->T||!sameFile(fs::u8path(files[i]),session[i].file))return Identity::Mismatch;
            return Identity::Match;
        }
        if(!j.contains("recording"))return Identity::Unknown;
        if(session.size()!=1)return Identity::Mismatch;
        return sameFile(fs::u8path(j.at("recording").get<std::string>()),r.firstFile())?Identity::Match:Identity::Mismatch;
    }catch(const std::exception&){return Identity::Mismatch;}
}

bool resultScanId(const json& j,std::string& id){
    id.clear();
    const auto p=j.find("preprocessing");
    if(p==j.end()||p->is_null())return true;
    if(!p->is_object())return false;
    const auto it=p->find("scan_fingerprint");
    if(it==p->end()||it->is_null())return true;
    if(!it->is_string())return false;
    id=it->get<std::string>();
    return true;
}

bool validSelection(const std::vector<PlaneSpec>& specs,const std::vector<int>& which){
    return !which.empty()&&std::all_of(which.begin(),which.end(),[&](int k){return k>=0&&size_t(k)<specs.size();});
}

// Validate the data actually used by MotionTable::apply/applyFloat:
// channels (empty = whole path), shape and frame count, not an invented
// index formula. Selected channels must have an unambiguous lane.
bool compatible(const MotionTable& m,const Recording& r,int T,
                const std::vector<PlaneSpec>& specs,const std::vector<int>& which,
                const std::string& scanId,std::string& why){
    if(!m.validateGeometry(T,r.Z,why))return false;
    if(m.scanFingerprint!=scanId)return why="scan fingerprint differs",false;
    for(int k:which){
        const auto& spec=specs[size_t(k)];
        if(!m.validateChannel(spec.path,spec.channel,r.W,r.H,why))return false;
    }
    return true;
}

const char* motionError="; specify --motion-file (or Measure motion again)";
} // namespace

bool PreviousResults::motion(const std::vector<Member>& session,const std::vector<int>& which,
                const std::string& scanId,const fs::path& explicitFile,
                MotionSelection& selected,std::string& err,std::optional<core::motion::Interpolation> overrideMode,bool cacheOnly)const{
    selected={};
    if(session.empty())return err="no recording",false;
    const auto& r=*session.front().r;
    const auto specs=planeSpecs(r);
    if(!validSelection(specs,which))return err="invalid selected motion plane",false;
    const int T=session.back().t0+session.back().r->T;
    if(cacheOnly&&!explicitFile.empty())return err="Viewer cache cannot be combined with an explicit motion file",false;
    const auto recordId=explicitFile.empty()?motionRecordingFingerprint(session):std::string();

    // "bound" means the location or a matching result ops identifies the
    // recording even for a legacy table without recording_fingerprint.
    auto load=[&](const fs::path& f,bool bound,bool explicitChoice,std::shared_ptr<MotionTable>& table,std::string& why){
        auto m=std::make_shared<MotionTable>();
        if(f.empty()||!m->load(f,why)||!compatible(*m,r,T,specs,which,scanId,why))return false;
        if(!explicitChoice){
            if(!m->recordingFingerprint.empty()&&m->recordingFingerprint!=recordId)
                return why="recording fingerprint differs",false;
            // A scan fingerprint is bound to the ordered files and their
            // geometry by Chain::calibrate; raw root aliases need proof.
            if(!bound&&scanId.empty()&&m->recordingFingerprint.empty())
                return why="recording identity cannot be verified",false;
        }
        table=std::move(m);return true;
    };
    if(!explicitFile.empty()){
        std::string why;
        if(!load(explicitFile,true,true,selected.table,why))return err="--mc file: "+explicitFile.u8string()+": "+why,false;
        selected.file=explicitFile;selected.source=MotionFileSource::Explicit;return true;
    }
    const auto base=session.size()>1?sessionStem(session)+"_session":session.front().e.name;
    const auto cache=motionCacheFile(r,base,scanId);
    const auto useCache=[&](std::string& why){
        if(!load(cache,true,false,selected.table,why))return false;
        selected.file=cache;selected.source=MotionFileSource::RecordingCache;return true;
    };
    if(cacheOnly){
        std::string why;
        if(useCache(why))return true;
        return err="No compatible viewer motion cache for the selected planes and scan correction: "+why+
                   " (Compute in the viewer or choose Measure)",false;
    }
    const auto root=root_/fs::u8path(base+(scanId.empty()?"":"_scan-"+scanId)+"_motion.json");

    // Collect authoritative references first, even when their metadata
    // are incompatible: a selected plane with a bad reference is an error,
    // not a missing reference that can fall through to an older table.
    using Mode=core::motion::Interpolation;
    std::map<std::pair<fs::path,Mode>,bool> refs;
    auto collect=[&](int k,const json& j,bool authoritative){
        fs::path f;std::string id;
        const bool readable=resolveResultArtifact(j,root_,"motion_file",f);
        if(readable&&f.empty())return true;
        const auto identity=k>=0&&size_t(k)<specs.size()?resultIdentity(j,session,specs[size_t(k)]):Identity::Mismatch;
        if(!readable||identity==Identity::Mismatch||!resultScanId(j,id)||id!=scanId){
            if(!authoritative)return true;
            return err="Selected plane "+std::to_string(k)+" has incompatible motion provenance"+motionError,false;
        }
        Mode mode;std::string why;
        if(!resultMotionInterpolation(j,mode,why)){
            if(!authoritative)return true;
            return err="Selected plane "+std::to_string(k)+": "+why+motionError,false;
        }
        const auto key=std::make_pair(f,mode);
        refs[key]=refs[key]||identity==Identity::Match||sameFile(f,cache);
        return true;
    };
    for(int k:which){
        const auto found=planes_.find(k);
        if(found!=planes_.end()&&!collect(k,found->second,true))return false;
    }
    const bool authoritative=!refs.empty();
    if(!authoritative)for(const auto& item:planes_)collect(item.first,item.second,false);
    for(const auto& ref:refs){
        std::shared_ptr<MotionTable> table;std::string why;
        const auto& file=ref.first.first;
        const auto mode=ref.first.second;
        if(!load(file,ref.second,false,table,why)){
            if(authoritative)return err="Selected plane motion table is incompatible: "+why+motionError+
                " ("+file.u8string()+")",false;
            continue; // no selected reference: an unrelated partial table is not a conflict
        }
        // A run-owned frozen table must agree with the ops that refer to it.
        // A result from the older motion-import path instead named the *source* table:
        // the final interpolation override was recorded only in its ops.
        const bool frozen=std::any_of(file.begin(),file.end(),[](const auto& p){return p=="_run_artifacts";});
        if(frozen&&table->opt.interpolation!=mode){
            if(authoritative)return err="Frozen motion table contradicts result interpolation"+std::string(motionError),false;
            continue;
        }
        table->opt.interpolation=mode;
        if(!selected.file.empty()){
            if(!sameTable(selected.file,file))
                return err="Different compatible motion tables for the selected planes"+std::string(motionError),false;
            if(selected.table->opt.interpolation!=mode&&!overrideMode)
                return err="Different effective motion interpolations for the selected planes; specify --mc-interpolation or re-measure",false;
            continue;
        }
        selected.file=file;selected.table=std::move(table);
        selected.source=authoritative?MotionFileSource::SelectedResult:MotionFileSource::OtherResult;
    }
    if(!selected.file.empty())return true;

    // No authoritative reference and no compatible other table: try
    // the old recording-owned cache first, then the root compatibility
    // alias (only with independent recording identity evidence).
    std::string cacheWhy,rootWhy;
    if(useCache(cacheWhy))return true;
    const auto shortRoot=root.parent_path()/fs::u8path(compatibilityName(root.filename().u8string()));
    const auto candidate=neo2p::runPathExists(ioPath(root))?root:shortRoot;
    if(load(candidate,false,false,selected.table,rootWhy)){
        selected.file=candidate;selected.source=MotionFileSource::CompatibilityRoot;return true;
    }
    return err="No compatible motion File for the selected planes (cache: "+cache.u8string()+": "+cacheWhy+
        "; root: "+root.u8string()+": "+rootWhy+")"+motionError,false;
}

bool PreviousResults::scan(const std::vector<Member>& session,const std::vector<int>& which,
              fs::path& chosen,std::string& err)const{
    chosen.clear();
    if(session.empty())return err="no recording",false;
    const auto specs=planeSpecs(*session.front().r);
    if(!validSelection(specs,which))return err="invalid selected scan plane",false;
    std::map<fs::path,std::string> refs;
    auto collect=[&](int k,const json& j,bool authoritative){
        fs::path f;std::string id;
        const bool readable=resolveResultArtifact(j,root_,"scan_calibration_file",f);
        if(readable&&f.empty())return true;
        std::error_code ec;
        if(!readable||k<0||size_t(k)>=specs.size()||resultIdentity(j,session,specs[size_t(k)])==Identity::Mismatch||
            !resultScanId(j,id)||!fs::is_regular_file(ioPath(f),ec)||ec){
            if(!authoritative)return true;
            return err="Selected plane "+std::to_string(k)+" has incompatible scan provenance; specify --scan-file",false;
        }
        refs[f]=id;return true;
    };
    for(int k:which){
        const auto found=planes_.find(k);
        if(found!=planes_.end()&&!collect(k,found->second,true))return false;
    }
    if(refs.empty())for(const auto& item:planes_)collect(item.first,item.second,false);
    if(refs.empty())return true; // Chain validates the old root calibration's identity/geometry
    const auto& first=*refs.begin();
    for(const auto& c:refs)
        if(c.second!=first.second||(first.second.empty()&&c.first!=first.first))
            return err="Selected planes refer to different scan calibrations; specify --scan-file",false;
    chosen=first.first;return true;
}


namespace {
bool readIndex(const fs::path& path,json& index,std::string& err){
    std::error_code ec;
    if(!neo2p::runPathExists(ioPath(path),ec)&&!ec){index={{"version",1},{"runs",json::object()}};return true;}
    std::ifstream in(ioPath(path));
    index=json::parse(in,nullptr,false);
    if(!index.is_object()||index.value("version",0)!=1||!index.contains("runs")||!index["runs"].is_object())
        return err="Cannot read run_index.json: "+path.u8string(),false;
    return true;
}
bool writeIndex(const fs::path& given,const json& index,std::string& err){
    const auto path=ioPath(given,48);
    core::vproc::ExportFile temp;
    if(!temp.create(path,err))return false;
    std::ofstream f(temp.path);f<<index.dump(2)<<'\n';f.close();
    if(!f)return err="Cannot write run_index.json: "+path.u8string(),false;
    return temp.publish(path,err);
}
}

bool resolveResultArtifact(const json& j,const fs::path& root,const char* key,fs::path& f){
    f.clear();
    try{
        if(!j.is_object())return false;
        const auto it=j.find(key);
        if(it!=j.end()&&!it->is_null()){
            if(!it->is_string())return false;
            f=fs::u8path(it->get<std::string>());
            if(!f.empty()){
                if(!isAbsolutePath(f))f=root/f;
                f=absolutePath(f);
            }
        }
        const auto id=j.value("run_id",std::string());
        if(id.empty())return true;
        const auto indexPath=root/"run_index.json";
        // An independently copied legacy result may not carry the index.
        if(!neo2p::runPathExists(ioPath(indexPath)))return true;
        json idx;std::string err;
        if(!readIndex(indexPath,idx,err)||!idx["runs"].contains(id))return false;
        if(id.size()!=12||id.find_first_not_of("0123456789abcdef")!=std::string::npos)return false;
        const std::string name=std::string(key)=="motion_file"?"motion.json":
            std::string(key)=="scan_calibration_file"?"scan_calibration.json":"align.json";
        const auto& paths=idx["runs"].at(id).at("artifacts");
        if(!paths.contains(name))return true; // legacy registered Source may refer to an external motion table
        const auto relative=fs::path("_run_artifacts")/fs::u8path(id)/fs::u8path(name);
        if(paths.at(name)!=relative.generic_u8string())return false;
        // If present, the old compatibility value must describe this same
        // snapshot (even if the output tree itself has been moved).
        if(!f.empty()&&(f.filename()!=relative.filename()||f.parent_path().filename()!=fs::u8path(id)||
            f.parent_path().parent_path().filename()!="_run_artifacts"))return false;
        f=absolutePath(root/relative);
        return true;
    }catch(...){return false;}
}

bool RunArtifacts::prepare(const std::vector<std::string>& names,std::string& err){
    // Reserve the actual run directory and exercise create/close/rename
    // before any calibration, motion measurement or plane replacement.
    names_=names;
    if(!checkRunDirectory(root_/"_run_artifacts",err)||!checkRunFile(root_/"run_index.json",err))return false;
    const auto probe=file("probe.json",err);
    if(probe.empty())return false;
    try{
        auto check=[&](const fs::path& p){
            core::vproc::ExportFile a;
            if(!a.create(ioPath(p,48),err))return false;
            const auto dest=fs::path(a.path.wstring()+L".probe");
            if(!a.publish(dest,err))return false;
            std::error_code ec;neo2p::removeRunEntry(dest,ec);
            if(ec)return err="Cannot remove run output probe: "+ec.message(),false;
            return true;
        };
        const auto indexPath=root_/"run_index.json";
        json index;
        if(!readIndex(indexPath,index,err)||!check(indexPath))return false;
        if(neo2p::runPathExists(ioPath(indexPath))){
#ifdef _WIN32
            // Test delete-sharing as well as write access: the atomic update
            // needs to replace the existing index, not merely open it for read.
            const auto p=ioPath(indexPath);
            HANDLE existing=CreateFileW(p.c_str(),GENERIC_WRITE|DELETE,FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,
                nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
            if(existing==INVALID_HANDLE_VALUE)return err="Cannot replace run_index.json: "+indexPath.u8string(),false;
            CloseHandle(existing);
#else
            std::fstream existing(ioPath(indexPath),std::ios::in|std::ios::out);
            if(!existing)return err="Cannot update run_index.json: "+indexPath.u8string(),false;
#endif
        }
        for(const auto& name:names){
            const auto dest=dir_/fs::u8path(name);
            if(!check(dest))return false;
            if(name=="motion.json"&&!check(dir_/"motion.f32.tmp"))return false;
        }
        return true;
    }catch(const std::exception& e){return err=std::string("Cannot prepare run output: ")+e.what(),false;}
}

bool RunArtifacts::record(const json& records,const std::string& sessionFingerprint,const std::string& scanFingerprint,
                          const std::vector<int>& planes,std::string& err){
    try{
        const auto path=root_/"run_index.json";
        if(!checkRunDirectory(root_/"_run_artifacts",err)||!checkRunDirectory(dir_,err)||!checkRunFile(path,err))return false;
        core::vproc::ExportLock lock;
        if(!lock.acquire(logicalPath(path),err))return false;
        json index;
        if(!readIndex(path,index,err))return false;
        if(index["runs"].contains(id()))return err="Run index ID collision",false;
        json artifacts=json::object();
        for(const auto& name:names_){
            artifacts[name]=(fs::path("_run_artifacts")/dir_.filename()/fs::u8path(name)).generic_u8string();
            if(name=="motion.json"&&fs::is_regular_file(ioPath(dir_/"motion.f32")))artifacts["motion.f32"]=(fs::path("_run_artifacts")/dir_.filename()/"motion.f32").generic_u8string();
        }
        json ops=json::array();for(int k:planes)ops.push_back("plane"+std::to_string(k)+"/ops.json");
        index["runs"][id()]={{"created_unix_ms",std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count()},
            {"recordings",records},{"session_fingerprint",sessionFingerprint},{"scan_fingerprint",scanFingerprint},{"artifacts",artifacts},{"ops",ops}};
        return writeIndex(path,index,err);
    }catch(const std::exception& e){return err=std::string("Cannot update run index: ")+e.what(),false;}
}
void RunArtifacts::discardIndex()const{
    const auto path=root_/"run_index.json";
    std::string err;
    core::vproc::ExportLock lock;
    if(!lock.acquire(logicalPath(path),err))return;
    json index;
    if(readIndex(path,index,err)&&index["runs"].erase(id()))writeIndex(path,index,err);
}

} // namespace neo2p
