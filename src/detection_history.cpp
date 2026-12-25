// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only
#include "detection_history.h"
#include "run_path.h"
#include "npy.h"
#include <algorithm>
#include <cctype>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>

namespace neo2p {
namespace fs=std::filesystem;
using nlohmann::json;
namespace {
void require(bool ok,const std::string& err){if(!ok)throw std::runtime_error(err);}
json readJson(const fs::path& p){std::ifstream f(ioPath(p),std::ios::binary);require(bool(f),"Cannot read "+p.u8string());return json::parse(f);}
void writeJson(const fs::path& p,const json& j){
    std::ofstream f(ioPath(p),std::ios::binary);f<<j.dump(2)<<'\n';f.close();require(bool(f),"Cannot write "+p.u8string());
}
bool planeName(const fs::path& p){
    const auto s=p.u8string();return s.size()>5&&s.substr(0,5)=="plane"&&
        std::all_of(s.begin()+5,s.end(),[](unsigned char c){return c>='0'&&c<='9';});
}
std::vector<fs::path> children(const fs::path& p){std::vector<fs::path> v;std::string err;require(runChildren(p,v,err),err);return v;}
// runChildren/inspectRunEntry reject junctions as well as symlinks, also on MinGW.
void files(const fs::path& root,const fs::path& rel,std::vector<fs::path>& out,bool movies=false){
    for(const auto& n:children(root/rel)){
        if(!movies&&historyMovie(n))continue;
        RunEntry k;std::string err;require(inspectRunEntry(root/rel/n,k,err),err);
        if(k==RunEntry::Directory)files(root,rel/n,out,movies);
        else if(k==RunEntry::File)out.push_back(rel/n);
    }
}
const std::set<std::string> resultNames={"F.npy","Fneu.npy","spks.npy","iscell.npy","iscell_classifier.npy","stat.npy","stat.json","ops.npy","ops.json","meanImg.npy","meanImgE.npy","maxImg.npy","minImg.npy","stdImg.npy","Vcorr.npy","max_proj.npy","F_weight_sq.npy","Fneu_weight_sq.npy","F_weight_mass.npy","Fneu_weight_mass.npy","Valid.npy"};
std::vector<fs::path> planeFiles(const fs::path& root,int k,bool curation){
    const fs::path name="plane"+std::to_string(k);std::vector<fs::path> out;std::string err;
    require(checkRunDirectory(root/name,err),err);
    const auto add=[&](const fs::path& f){RunEntry type;require(inspectRunEntry(root/name/f,type,err),err);if(type==RunEntry::File)out.push_back(name/f);};
    for(const auto& n:resultNames)add(n);
    if(curation){add("junk.json");for(const char* d:{"junk","detected"}){
        require(checkRunDirectory(root/name/d,err),err);
        for(const auto& n:resultNames)add(fs::path(d)/n);add(fs::path(d)/"junk.json");
    }}
    return out;
}
std::set<int> planeSet(const json& entry){
    std::set<int> out;for(const auto& p:entry.at("planes")){int k=p.at("plane");require(k>=0&&out.insert(k).second,"Invalid history plane");}return out;
}
uintmax_t fileBytes(const fs::path& root,const std::vector<fs::path>& list){
    uintmax_t n=0;for(const auto& f:list){auto b=fs::file_size(ioPath(root/f));require(b<=UINTMAX_MAX-n,"History size overflow");n+=b;}return n;
}
void checkSpace(const fs::path& root,uintmax_t bytes,const HistoryTestHooks* hooks){
    std::error_code ec;const auto available=hooks&&hooks->available?*hooks->available:diskSpace(root,ec).available;
    require(!ec,"Cannot check history free space: "+ec.message());
    constexpr uintmax_t reserve=64u*1024*1024;
    require(available>=reserve&&bytes<=available-reserve,"Insufficient free space for history/restore (needs "+std::to_string(bytes)+" bytes plus 64 MiB reserve)");
}
std::vector<fs::path> resultFiles(const fs::path& root){
    std::vector<fs::path> out;
    for(const auto& n:children(root))if(planeName(n)){
        std::string err;require(checkRunDirectory(root/n,err),err);auto list=planeFiles(root,std::stoi(n.u8string().substr(5)),true);out.insert(out.end(),list.begin(),list.end());
    }
    return out;
}
void copyResult(const fs::path& a,const fs::path& b){
    fs::create_directories(ioPath(b.parent_path(),80));
    require(fs::copy_file(ioPath(a),ioPath(b),fs::copy_options::none),"Cannot copy "+a.u8string());
}
void removeTree(const fs::path& p){
    std::string err;require(checkRunTree(p,err),err);
    for(const auto& n:children(p)){
        RunEntry k;require(inspectRunEntry(p/n,k,err),err);
        if(k==RunEntry::Directory)removeTree(p/n);
        else {std::error_code ec;removeRunEntry(p/n,ec);if(ec)throw fs::filesystem_error("remove",p/n,ec);}
    }
    std::error_code ec;removeRunEntry(p,ec);if(ec)throw fs::filesystem_error("remove",p,ec);
}
fs::path historyPath(const fs::path& output,const fs::path& requested){
    const auto root=normalizedLogicalPath(output/"detection_history"),p=normalizedLogicalPath(requested);
    require(p.parent_path()==root&&p.filename()!="."&&p.filename()!="..","History entry must be directly inside this output's detection_history");
    std::string err;require(checkRunDirectory(root,err)&&checkRunTree(p,err),err);
    return ioPath(p,80);
}
std::string timestamp(std::time_t now,bool local){
    std::tm t{};
#ifdef _WIN32
    if(local)localtime_s(&t,&now);else gmtime_s(&t,&now);
#else
    if(local)localtime_r(&now,&t);else gmtime_r(&now,&t);
#endif
    char b[64]{};std::strftime(b,sizeof(b),local?"%Y-%m-%d %H:%M:%S":"%Y%m%dT%H%M%SZ",&t);return b;
}
// Compare movie geometry and preprocessing settings, excluding generated run
// paths, timings, noise estimates and preview diagnostics.
// Older ops (before saved_movie was written) record only the scope: signal /
// both / extract filtered the saved movie.
std::string savedMovie(const json& f){
    if(f.contains("saved_movie"))return f.at("saved_movie").get<std::string>();
    const auto scope=f.value("scope",std::string());
    // As signalFiltered(): a scope alone filters nothing without a filter set.
    const auto set=[&](const char* key){return f.contains(key)&&f.at(key).is_string()&&!f.at(key).get<std::string>().empty()&&f.at(key)!="none";};
    const bool configured=set("xy")||set("time")||set("llr")||(f.contains("deepcad")&&f.at("deepcad").value("enabled",false));
    return configured&&(scope=="signal"||scope=="both"||scope=="extract")?"filtered":"registered";
}
// allFilters: compare every filter setting (binned.npy is made from the
// detection movie, so detection-only filters change it). Otherwise compare
// them only when data.bin itself is the filtered movie.
json movieGeometry(const json& ops,bool allFilters){
    json j=json::object();
    for(const char* key:{"Ly","Lx","nframes","xbin","registered","motion_interpolation","interpolation"})
        if(ops.contains(key))j[key]=ops.at(key);
    if(ops.contains("motion"))for(const char* key:{"interpolation","nonrigid","block","block_h","block_um","method","whiten","sigma","passes","max_rigid","max_block","reference"})
        if(ops.at("motion").contains(key))j["motion"][key]=ops.at("motion").at(key);
    const json none=json::object();
    const auto& p=ops.contains("preprocessing")?ops.at("preprocessing"):none;
    const auto& f=p.contains("filters")?p.at("filters"):none;
    const auto saved=savedMovie(f);
    // binned.npy: only what makes the detection movie; data.bin: what was saved.
    if(!allFilters)j["preprocessing"]["filters"]["saved_movie"]=saved;
    {
        for(const char* key:{"scan","scan_file","scan_frames_per_member","align_file","align_reference","scan_fingerprint","scan_kernel","manual_scan_geometry"})
            if(p.contains(key))j["preprocessing"][key]=p.at(key);
        if(allFilters||saved=="filtered"){
            for(const char* key:{"xy","x","y","time","t","spatial_edge","time_edge","llr","llr_patch","gat"})
                if(f.contains(key))j["preprocessing"]["filters"][key]=f.at(key);
            if(allFilters&&f.contains("use_for_detection"))j["preprocessing"]["filters"]["use_for_detection"]=f.at("use_for_detection");
            if(!allFilters)for(const char* key:{"scope","use_for_detection","use_for_roi_extraction","summary_movie"})
                if(f.contains(key))j["preprocessing"]["filters"][key]=f.at(key);
            if(f.contains("deepcad"))for(const char* key:{"enabled","profile","checkpoint","model","ram_gb","upstream","patch_size","batch_size","epochs","steps_per_epoch","val_batches","seed","lr","val_fraction","amp","device","guard_version"})
                if(f.at("deepcad").contains(key))j["preprocessing"]["filters"]["deepcad"][key]=f.at("deepcad").at(key);
        }
    }
    return j;
}
json currentEntry(const fs::path& root,const std::set<int>& selected){
    json j={{"program","neo2p"},{"mode","before-restore"},{"planes",json::array()}};
    for(const auto& n:children(root))if(planeName(n)&&selected.count(std::stoi(n.u8string().substr(5)))){
        // A plane with no result files (only data.bin / binned.npy) has
        // nothing to back up.
        if(planeFiles(root,std::stoi(n.u8string().substr(5)),true).empty())continue;
        const auto ops=runPathExists(root/n/"ops.json")?readJson(root/n/"ops.json"):json::object();
        j["planes"].push_back({{"plane",std::stoi(n.u8string().substr(5))},{"ops",ops},{"detector",ops.value("detect",json::object()).value("detector",std::string("suite2p"))}});
    }
    // Curation updates counts and re-deconvolution updates tau. Identify the
    // first plane's original run, then overlay its current tau/frame rate.
    // Per-plane ops remain available when a current output mixes runs.
    if(!j["planes"].empty()){
        std::string why;const auto prior=detectionHistory(root,why);
        for(const auto& h:prior){
            if(!h.entry.contains("settings"))continue;
            const auto& p=j["planes"].front();bool same=false;
            for(const auto& q:h.entry["planes"])if(p["plane"]==q["plane"]){
                auto a=p["ops"],b=q["ops"];
                const auto id=a.value("run_id",std::string());
                for(const char* key:{"rois","cells"}){a.erase(key);b.erase(key);}
                same=a==b||(!id.empty()&&id==b.value("run_id",std::string()));
                if(same)break;
            }
            if(same){
                j["settings"]=h.entry["settings"];
                j["settings"]["tau"]=p["ops"].value("tau",1.);
                j["settings"]["fs"]=p["ops"].value("fs",0.);
                break;
            }
        }
    }
    return j;
}
void counts(json& planes,const fs::path& root){
    for(auto& p:planes){
        const auto dir=root/("plane"+std::to_string(p.at("plane").get<int>()));
        std::vector<int64_t> shape;std::vector<double> v;
        if(readNpyAs(dir/"iscell.npy","<f8",shape,v)&&shape.size()==2&&shape[1]==2){
            size_t cells=0;for(size_t i=0;i+1<v.size();i+=2)cells+=v[i]>.5;
            p["rois"]=shape[0];p["cells"]=cells;
        }
    }
}
std::vector<fs::path> verify(const fs::path& p,const json& entry){
    require(entry.value("results_complete",false),"This history has settings only or an incomplete result copy");
    auto actual=resultFiles(p);std::set<std::string> found;
    for(const auto& n:actual)found.insert(n.generic_u8string());
    const auto& manifest=entry.at("result_files");require(manifest.is_object(),"Invalid history manifest");
    require(manifest.size()==found.size(),"History files differ from the manifest");
    for(auto it=manifest.begin();it!=manifest.end();++it){
        require(found.count(it.key())!=0,"Missing history result: "+it.key());
        require(fs::file_size(ioPath(p/fs::u8path(it.key())))==it.value().get<uintmax_t>(),"Truncated history result: "+it.key());
    }
    for(const auto& plane:entry.at("planes")){
        const auto name="plane"+std::to_string(plane.at("plane").get<int>());
        require(found.count(name+"/ops.json")!=0,"Missing plane ops: "+name);
    }
    return actual;
}
bool presetName(const std::string& name){
    if(name.empty()||name.size()>120||name.back()=='.'||name.back()==' ')return false;
    for(unsigned char c:name)if(c<32||std::string("<>:\"/\\|?*").find(char(c))!=std::string::npos)return false;
    auto lower=name;std::transform(lower.begin(),lower.end(),lower.begin(),[](unsigned char c){return char(std::tolower(c));});
    const auto base=lower.substr(0,lower.find('.'));
    if(lower=="rcamp3"||lower=="jgcamp7f"||lower=="suite2p defaults")return false;
    return base!="con"&&base!="prn"&&base!="aux"&&base!="nul"&&
        !(base.size()==4&&(base.substr(0,3)=="com"||base.substr(0,3)=="lpt")&&base[3]>='0'&&base[3]<='9');
}
}
bool historyMovie(const fs::path& file){
    auto n=file.filename().u8string();std::transform(n.begin(),n.end(),n.begin(),[](unsigned char c){return char(std::tolower(c));});
    const auto ext=fs::u8path(n).extension().u8string();
    return ext==".bin"||ext==".tif"||ext==".tiff"||ext==".avi"||ext==".mp4"||ext==".h5"||ext==".hdf5"||ext==".dat"||
        n.rfind("binned.npy",0)==0||n.rfind("d_binned.npy",0)==0||n.rfind("mov.npy",0)==0||n.rfind("movie.npy",0)==0||n.rfind("data.bin",0)==0||n.rfind("data_chan",0)==0||n.rfind("reg_tif",0)==0||n.rfind("raw_movie",0)==0;
}
std::vector<std::string> runResultFiles(const fs::path& plane,bool classifierWritten){
    std::vector<std::string> out;for(const auto& n:resultNames)if((classifierWritten||n!="iscell_classifier.npy")&&runPathExists(plane/n))out.push_back(n);return out;
}
bool snapshotDetection(const fs::path& output,json entry,fs::path& saved,std::string& err,const HistoryTestHooks* hooks){
    saved.clear();err.clear();fs::path dir;bool created=false;
    try{
        const auto root=ioPath(output,96),history=ioPath(root/"detection_history",96);
        require(checkRunDirectory(history,err),err);
        const bool backup=entry.value("mode",std::string())=="before-restore";
        planeSet(entry);std::vector<fs::path> list;
        for(const auto& plane:entry.at("planes")){
            const int k=plane.at("plane");const fs::path name="plane"+std::to_string(k);
            auto found=planeFiles(root,k,backup);
            if(!runPathExists(root/name/"ops.json")){
                std::string left;for(const auto& f:found){if(!left.empty())left+=", ";left+=f.lexically_relative(name).generic_u8string();}
                throw std::runtime_error("Missing result ops: "+name.u8string()+"; cannot create a restorable history entry"+
                    (backup&&!left.empty()?" (move these result files aside to restore: "+left+")":std::string()));
            }
            for(const auto& f:found){
                if(!backup&&plane.contains("written_files")){
                    const auto& written=plane.at("written_files");
                    if(std::find(written.begin(),written.end(),f.filename().u8string())==written.end())continue;
                }
                list.push_back(f);
            }
        }
        checkSpace(root,fileBytes(root,list)+entry.dump().size()+65536,hooks);
        fs::create_directories(history);
        const auto now=std::time(nullptr);const auto stamp=timestamp(now,false);
        for(unsigned i=0;i<10000;++i){dir=ioPath(history/(stamp+(i?"-"+std::to_string(i):"")),96);if(fs::create_directory(dir)){created=true;break;}dir.clear();}
        require(!dir.empty(),"Too many history entries in the same second");
        entry["schema_version"]=1;entry["created_unix"]=int64_t(now);
        entry["created_at_utc"]=stamp.substr(0,4)+"-"+stamp.substr(4,2)+"-"+stamp.substr(6,2)+"T"+stamp.substr(9,2)+":"+stamp.substr(11,2)+":"+stamp.substr(13,2)+"Z";
        entry["results_complete"]=false;writeJson(dir/"run.json",entry);
        json manifest=json::object();size_t index=0;
        for(const auto& f:list){if(hooks&&hooks->beforeCopy)hooks->beforeCopy(index++);copyResult(root/f,dir/f);manifest[f.generic_u8string()]=fs::file_size(ioPath(dir/f));}
        counts(entry["planes"],dir);entry["result_files"]=manifest;entry["results_complete"]=true;
        writeJson(dir/"run.json.new",entry);renameRunEntry(dir/"run.json.new",dir/"run.json",true);
        saved=dir;return true;
    }catch(const std::exception& e){
        err=e.what();if(created)try{removeTree(dir);}catch(const std::exception& cleanup){err+="; incomplete entry cleanup failed: "+std::string(cleanup.what());}return false;
    }
}
std::vector<DetectionHistory> detectionHistory(const fs::path& output,std::string& err){
    std::vector<DetectionHistory> entries;err.clear();
    try{
        const auto root=ioPath(output/"detection_history",96);
        for(const auto& n:children(root)){
            const auto p=root/n;RunEntry k;std::string e;if(!inspectRunEntry(p,k,e)||k!=RunEntry::Directory)continue;
            if(!runPathExists(p/"run.json"))continue;
            try{
                DetectionHistory h;h.dir=p;h.entry=readJson(p/"run.json");h.results=h.entry.value("results_complete",false);
                std::vector<fs::path> list;files(p,{},list,true);for(const auto& f:list)h.bytes+=fs::file_size(ioPath(p/f));
                int64_t rois=0,cells=0;std::set<std::string> detectors;
                for(const auto& plane:h.entry.at("planes")){rois+=plane.value("rois",int64_t(0));cells+=plane.value("cells",int64_t(0));detectors.insert(plane.value("detector",std::string("suite2p")));}
                std::string detector;for(const auto& d:detectors){if(!detector.empty())detector+="/";detector+=d;}
                h.label=h.entry.contains("created_unix")?timestamp(std::time_t(h.entry.at("created_unix").get<int64_t>()),true):h.entry.value("created_at_utc",n.u8string());
                h.label+=" | "+h.entry.value("mode",std::string("run"))+" | "+detector+" | "+std::to_string(rois)+" ROI / "+std::to_string(cells)+" cells";
                if(!h.results)h.label+=" (settings only)";
                entries.push_back(std::move(h));
            }catch(const std::exception& ex){err+="Cannot read "+p.u8string()+": "+ex.what()+"\n";}
        }
        std::sort(entries.begin(),entries.end(),[](const auto& a,const auto& b){
            const auto at=a.entry.value("created_at_utc",std::string()),bt=b.entry.value("created_at_utc",std::string());
            if(at!=bt)return at>bt;
            const auto suffix=[](const fs::path& p){const auto s=p.filename().u8string();auto i=s.find('-');return i==std::string::npos?0:std::stoi(s.substr(i+1));};
            return suffix(a.dir)>suffix(b.dir);
        });
    }catch(const std::exception& e){err+=e.what();}
    return entries;
}
bool verifyDetectionHistory(const fs::path& output,const fs::path& entry,std::string& err){
    err.clear();
    try{
        const auto source=historyPath(output,entry);
        const auto j=readJson(source/"run.json");
        verify(source,j);
        return true;
    }catch(const std::exception& e){err=e.what();return false;}
}
bool deleteDetectionHistory(const fs::path& output,const fs::path& entry,std::string& err){
    err.clear();
    try{removeTree(historyPath(output,entry));return true;}catch(const std::exception& e){err=e.what();return false;}
}
std::string restoreMovieWarning(const fs::path& output,const json& entry){
    std::string warning;
    for(const auto& p:entry.at("planes")){
        const auto name="plane"+std::to_string(p.at("plane").get<int>());const auto dir=output/name;
        if(!runPathExists(dir/"data.bin")&&!runPathExists(dir/"binned.npy"))continue;
        bool mismatch=false;
        try{
            const auto saved=p.at("ops");
            // Without the current ops.json (its result files moved aside), only
            // the file sizes and the binned.npy header can be compared.
            const bool known=runPathExists(dir/"ops.json");
            const auto current=known?readJson(dir/"ops.json"):json::object();
            if(known&&runPathExists(dir/"data.bin"))mismatch=mismatch||movieGeometry(current,false)!=movieGeometry(saved,false);
            if(known&&runPathExists(dir/"binned.npy"))mismatch=mismatch||movieGeometry(current,true)!=movieGeometry(saved,true);
            if(!known)warning+="Note: "+name+" has no ops.json; retained movies checked by size only.\n";
            if(runPathExists(dir/"data.bin")){
                const auto bytes=saved.value("Ly",uintmax_t(0))*saved.value("Lx",uintmax_t(0))*saved.value("nframes",uintmax_t(0))*2;
                if(!bytes||fs::file_size(ioPath(dir/"data.bin"))!=bytes)mismatch=true;
            }
            if(runPathExists(dir/"binned.npy")){
                if(known)for(const char* key:{"bin","nbinned"})if(current.value(key,json())!=saved.value(key,json()))mismatch=true;
                std::FILE* file=_wfopen(ioPath(dir/"binned.npy").wstring().c_str(),L"rb");
                std::string type;std::vector<int64_t> shape;
                const bool ok=file&&readNpyHeader(file,type,shape);if(file)std::fclose(file);
                if(!ok||shape!=std::vector<int64_t>{saved.value("nbinned",int64_t(0)),saved.value("Ly",int64_t(0)),saved.value("Lx",int64_t(0))})mismatch=true;
            }
        }catch(...){mismatch=true;}
        if(mismatch)warning+="Warning: "+name+" retained data.bin / binned.npy may not match restored geometry, frames or registration; do not interpret these movies using restored ops.\n";
    }
    return warning;
}
bool restoreDetectionHistory(const fs::path& output,const fs::path& entry,std::string& report,std::string& err,const HistoryTestHooks* hooks){
    err.clear();
    fs::path scratch;std::vector<fs::path> oldMoved,newMoved;
    const auto root=ioPath(output,96);
    try{
        const auto source=historyPath(output,entry);const auto j=readJson(source/"run.json");const auto incoming=verify(source,j);
        const auto selected=planeSet(j);std::vector<fs::path> current;
        for(int k:selected){auto found=planeFiles(root,k,true);current.insert(current.end(),found.begin(),found.end());}
        for(const auto& f:incoming)require(selected.count(std::stoi(f.begin()->u8string().substr(5)))!=0,"Manifest plane is outside history selection");
        checkSpace(root,fileBytes(root,current)+fileBytes(source,incoming)+131072,hooks);
        const auto warning=restoreMovieWarning(root,j);if(!warning.empty())report+=warning+"\n";
        // Refuse file/directory conflicts before moving anything. This also
        // guarantees that newly created parents cannot obstruct rollback.
        for(const auto& f:incoming){
            for(auto p=f.parent_path();!p.empty();p=p.parent_path())require(checkRunDirectory(root/p,err),err);
            require(checkRunFile(root/f,err),err);
        }
        const auto backup=currentEntry(root,selected);
        if(backup["planes"].empty())report+="Before restore: no current result files to back up\n";
        else{
            fs::path before;if(!snapshotDetection(root,backup,before,err,hooks))
                throw std::runtime_error("Cannot back up current results: "+err);
            report+="Before restore: "+logicalPath(before).u8string()+"\n";
        }
        std::error_code ec;scratch=createRunScratch(root,".restore-",96,ec);if(ec)throw fs::filesystem_error("restore staging",root,ec);
        for(const auto& f:incoming)copyResult(source/f,scratch/"new"/f);
        for(const auto& f:current){fs::create_directories(ioPath((scratch/"old"/f).parent_path(),80));renameRunEntry(root/f,scratch/"old"/f);oldMoved.push_back(f);}
        for(const auto& f:incoming){fs::create_directories(ioPath((root/f).parent_path(),80));renameRunEntry(scratch/"new"/f,root/f);newMoved.push_back(f);}
    }catch(const std::exception& e){
        err=e.what();bool rollback=true;
        for(auto it=newMoved.rbegin();it!=newMoved.rend();++it){std::error_code ec;removeRunEntry(root/(*it),ec);rollback=rollback&&!ec;}
        for(auto it=oldMoved.rbegin();it!=oldMoved.rend();++it){std::error_code ec;renameRunEntry(scratch/"old"/(*it),root/(*it),ec);rollback=rollback&&!ec;}
        if(!rollback)err+="; rollback incomplete, recover files from "+scratch.u8string();
        else if(!scratch.empty())try{removeTree(scratch);}catch(...){}
        return false;
    }
    try{removeTree(scratch);}catch(const std::exception& e){report+="Warning: restore cleanup: "+std::string(e.what())+"\n";}
    report+="Restored result from "+logicalPath(entry).u8string()+" (movie files retained)\n";return true;
}
bool saveSignalPreset(const fs::path& directory,const std::string& name,const json& settings,bool overwrite,std::string& err){
    err.clear();
    fs::path scratch;
    try{
        require(presetName(name),"Choose a non-reserved name without path separators or Windows filename characters");
        require(settings.is_object(),"Invalid preset settings");
        require(checkRunDirectory(directory,err),err);fs::create_directories(ioPath(directory,160));
        const auto file=ioPath(directory/fs::u8path(name+".json"),48);require(checkRunFile(file,err),err);
        require(overwrite||!runPathExists(file),"A preset with this name already exists; use its overwrite action");
        std::error_code ec;scratch=createRunScratch(directory,".preset-",160,ec);if(ec)throw fs::filesystem_error("preset staging",directory,ec);
        auto clean=settings;clean.erase("fs");clean.erase("planes");clean.erase("output");clean.erase("preprocess_path");
        writeJson(scratch/"preset.json",{{"format","neo2p signal preset 2"},{"name",name},{"settings",clean}});
        renameRunEntry(scratch/"preset.json",file,overwrite);removeTree(scratch);return true;
    }catch(const std::exception& e){err=e.what();if(!scratch.empty())try{removeTree(scratch);}catch(...){}return false;}
}
bool readSignalPreset(const fs::path& file,json& settings,std::string& err){
    err.clear();
    try{
        const auto j=readJson(file);const bool legacy=j.at("format")=="neo2p signal preset 1";
        require((legacy||j.at("format")=="neo2p signal preset 2")&&j.at("settings").is_object(),"Invalid signal preset");
        settings=j.at("settings");
        // Version 1 wrote an empty string when a recording-specific classifier
        // was omitted. Version 2 reserves the empty string for explicit off.
        if(legacy&&settings.contains("classifier")&&settings.at("classifier")=="")settings.erase("classifier");
        return true;
    }
    catch(const std::exception& e){err=e.what();return false;}
}
bool deleteSignalPreset(const fs::path& directory,const std::string& name,std::string& err){
    err.clear();
    try{require(presetName(name),"Invalid preset name");require(checkRunDirectory(directory,err),err);auto file=ioPath(directory/fs::u8path(name+".json"));require(checkRunFile(file,err),err);
        std::error_code ec;removeRunEntry(file,ec);if(ec)throw fs::filesystem_error("delete preset",file,ec);return true;}
    catch(const std::exception& e){err=e.what();return false;}
}
}
