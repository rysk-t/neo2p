#pragma once
#include <filesystem>
#include <atomic>
#include <chrono>
#include <string>
#include <system_error>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#endif

namespace neo2p {
inline std::filesystem::path logicalPath(const std::filesystem::path& path) {
#ifdef _WIN32
    auto p=path;p.make_preferred();const auto s=p.native();
    if(s.rfind(L"\\\\?\\UNC\\",0)==0)return std::filesystem::path(L"\\\\"+s.substr(8));
    if(s.rfind(L"\\\\?\\",0)==0)return std::filesystem::path(s.substr(4));
#endif
    return path;
}
#ifdef _WIN32
inline bool extendedPath(const std::filesystem::path& p) {
    auto path=p;path.make_preferred();const auto s=path.native();
    return s.rfind(L"\\\\?\\",0)==0||s.rfind(L"\\\\.\\",0)==0;
}
// MinGW's filesystem treats UNC and extended paths as drive-relative and
// lexically_normal() collapses their initial double slash. Use the wide
// Win32 lexical resolver (no filesystem lookup) for Windows path identity.
inline std::filesystem::path fullWindowsPath(const std::filesystem::path& path,std::error_code& ec) {
    ec.clear();if(path.empty())return path;
    auto p=path;p.make_preferred();
    if(extendedPath(p))return p;
    const DWORD n=GetFullPathNameW(p.c_str(),0,nullptr,nullptr);
    if(!n){ec=std::error_code(int(GetLastError()),std::system_category());return {};}
    std::wstring full(n,L'\0');
    const DWORD used=GetFullPathNameW(p.c_str(),n,full.data(),nullptr);
    if(!used||used>=n){ec=std::error_code(int(used?ERROR_INSUFFICIENT_BUFFER:GetLastError()),std::system_category());return {};}
    full.resize(used);return std::filesystem::path(full);
}
#endif
inline std::filesystem::path absolutePath(const std::filesystem::path& p,std::error_code& ec) {
#ifdef _WIN32
    return fullWindowsPath(p,ec);
#else
    return std::filesystem::absolute(p,ec);
#endif
}
inline std::filesystem::path absolutePath(const std::filesystem::path& p) {
    std::error_code ec;auto out=absolutePath(p,ec);
    if(ec)throw std::filesystem::filesystem_error("absolute path",p,ec);
    return out;
}
inline bool isAbsolutePath(const std::filesystem::path& p) {
#ifdef _WIN32
    auto n=p;n.make_preferred();
    if(n.native().rfind(L"\\\\",0)==0)return true;
#endif
    return p.is_absolute();
}
inline std::filesystem::path normalizedLogicalPath(const std::filesystem::path& p) {
#ifdef _WIN32
    return absolutePath(logicalPath(p));
#else
    return std::filesystem::absolute(p).lexically_normal();
#endif
}
// Windows extended paths work even when the host has LongPathsEnabled=0.
// Keep short paths unchanged. Normalize before adding the prefix: Win32
// does not interpret '/' or '..' after it.
inline std::filesystem::path ioPath(const std::filesystem::path& path, size_t reserve=0) {
#ifdef _WIN32
    namespace fs=std::filesystem;
    if(path.empty())return path;
    if(extendedPath(path)){auto p=path;p.make_preferred();return p;}
    const auto p=absolutePath(path);const auto s=p.native();
    if(s.size()+reserve<248)return path;
    if(s.rfind(L"\\\\",0)==0)return fs::path(L"\\\\?\\UNC\\"+s.substr(2));
    return fs::path(L"\\\\?\\"+s);
#else
    (void)reserve;
    return path;
#endif
}
// MinGW's filesystem::space does not understand the extended-path prefix.
// Query the existing directory directly through the wide Win32 API instead.
inline std::filesystem::space_info diskSpace(const std::filesystem::path& path,std::error_code& ec) {
#ifdef _WIN32
    const auto p=ioPath(path);
    ULARGE_INTEGER available{},capacity{},free{};
    if(!GetDiskFreeSpaceExW(p.c_str(),&available,&capacity,&free)){
        ec=std::error_code(int(GetLastError()),std::system_category());
        const auto invalid=static_cast<uintmax_t>(-1);
        return {invalid,invalid,invalid};
    }
    ec.clear();return {uintmax_t(capacity.QuadPart),uintmax_t(free.QuadPart),uintmax_t(available.QuadPart)};
#else
    return std::filesystem::space(path,ec);
#endif
}
// A caller chooses the output root (which may itself be a link). Everything
// generated below that root must be an ordinary entry. Inspect the entry
// itself, not its target; in particular Windows junctions are not reliably
// reported as symlinks by std::filesystem.
enum class RunEntry { Missing,File,Directory };
// Existence for a caller-selected root or for a read-only file. Unlike
// inspectRunEntry this deliberately does not reject a linked entry.
inline bool runPathExists(const std::filesystem::path& path,std::error_code& ec) {
#ifdef _WIN32
    try{
    const auto p=ioPath(path,48);
    if(GetFileAttributesW(p.c_str())!=INVALID_FILE_ATTRIBUTES){ec.clear();return true;}
    const DWORD code=GetLastError();
    if(code==ERROR_FILE_NOT_FOUND||code==ERROR_PATH_NOT_FOUND)ec.clear();
    else ec=std::error_code(int(code),std::system_category());
    return false;
    }catch(const std::filesystem::filesystem_error& e){ec=e.code();}catch(...){ec=std::make_error_code(std::errc::io_error);}
    return false;
#else
    return std::filesystem::exists(path,ec);
#endif
}
inline bool runPathExists(const std::filesystem::path& path) {
    std::error_code ec;const bool exists=runPathExists(path,ec);
    if(ec)throw std::filesystem::filesystem_error("inspect run path",path,ec);
    return exists;
}
inline bool inspectRunEntry(const std::filesystem::path& path,RunEntry& kind,std::string& err) {
    namespace fs=std::filesystem;
    const auto p=ioPath(path,48);
#ifdef _WIN32
    const DWORD a=GetFileAttributesW(p.c_str());
    if(a==INVALID_FILE_ATTRIBUTES){
        const DWORD code=GetLastError();
        if(code==ERROR_FILE_NOT_FOUND||code==ERROR_PATH_NOT_FOUND){kind=RunEntry::Missing;return true;}
        return err="Cannot inspect run output: "+logicalPath(p).u8string()+": "+std::error_code(int(code),std::system_category()).message(),false;
    }
    if(a&FILE_ATTRIBUTE_REPARSE_POINT)
        return err="Linked run output is not safe to write or replace: "+logicalPath(p).u8string(),false;
    kind=a&FILE_ATTRIBUTE_DIRECTORY?RunEntry::Directory:RunEntry::File;
#else
    std::error_code ec;
    const auto a=fs::symlink_status(p,ec);
    if(a.type()==fs::file_type::not_found||ec==std::errc::no_such_file_or_directory){kind=RunEntry::Missing;return true;}
    if(ec)return err="Cannot inspect run output: "+p.u8string()+": "+ec.message(),false;
    if(fs::is_symlink(a))return err="Linked run output is not safe to write or replace: "+p.u8string(),false;
    if(!fs::is_directory(a)&&!fs::is_regular_file(a))return err="Unsupported run output entry: "+p.u8string(),false;
    kind=fs::is_directory(a)?RunEntry::Directory:RunEntry::File;
#endif
    return true;
}
inline bool checkRunDirectory(const std::filesystem::path& p,std::string& err) {
    RunEntry k;
    if(!inspectRunEntry(p,k,err))return false;
    if(k==RunEntry::File)return err="Run output is not a directory: "+logicalPath(p).u8string(),false;
    return true;
}
inline bool checkRunFile(const std::filesystem::path& p,std::string& err) {
    RunEntry k;
    if(!inspectRunEntry(p,k,err))return false;
    if(k==RunEntry::Directory)return err="Run output is not a file: "+logicalPath(p).u8string(),false;
    return true;
}
// Recording caches are generated below a user-selected recording folder.
// Check the entire generated ancestry (_cached, plane split, model etc.),
// not the recording directory itself. For other locations the caller owns
// the selection of the parent; the final generated entry is checked.
inline bool checkCacheDirectory(const std::filesystem::path& given,std::string& err,bool checkOrdinaryParent=true) {
    namespace fs=std::filesystem;
    if(given.empty())return err="No cache directory",false;
    auto p=normalizedLogicalPath(given);
    std::vector<fs::path> children;
    for(auto d=p;!d.empty();){
        children.push_back(d);
        if(d.filename()=="_cached"){
            for(auto it=children.rbegin();it!=children.rend();++it)if(!checkRunDirectory(*it,err))return false;
            return true;
        }
        const auto parent=d.parent_path();if(parent==d)break;d=parent;
    }
    return !checkOrdinaryParent||checkRunDirectory(p,err);
}
inline bool ensureCacheDirectory(const std::filesystem::path& p,std::string& err) {
    if(!checkCacheDirectory(p,err))return false;
    std::error_code ec;std::filesystem::create_directories(ioPath(p,80),ec);
    if(ec)return err="Cannot create cache directory: "+p.u8string()+": "+ec.message(),false;
    return true;
}
// A newly-owned scratch directory, never reuse an existing name. The base
// must exist and the generated leaf is expanded before creation, including
// headroom for the files that will be created inside it.
inline std::filesystem::path createRunScratch(const std::filesystem::path& base,const std::string& prefix,size_t reserve,std::error_code& ec) {
    namespace fs=std::filesystem;
    if(base.empty()){ec=std::make_error_code(std::errc::invalid_argument);return {};}
    static std::atomic<unsigned long long> serial{0};
    const auto tick=std::chrono::steady_clock::now().time_since_epoch().count();
    for(int i=0;i<100;++i){
        const auto p=ioPath(base/fs::u8path(prefix+std::to_string(tick)+"-"+std::to_string(serial++)),reserve);
        if(fs::create_directory(p,ec))return p;
        if(ec&&ec!=std::errc::file_exists)return {};
    }
    ec=std::make_error_code(std::errc::file_exists);return {};
}
// MinGW can enumerate the current working directory instead of an extended
// Windows path with its filesystem iterator. Return leaf names from Win32.
inline bool runChildren(const std::filesystem::path& given,std::vector<std::filesystem::path>& names,std::string& err,bool selectedRoot=false,bool requireExisting=false) {
    namespace fs=std::filesystem;
    names.clear();
    const auto dir=ioPath(given,48);
    if(!selectedRoot){
        RunEntry k;if(!inspectRunEntry(dir,k,err))return false;
        if(k==RunEntry::Missing)return !requireExisting||(err="Run directory no longer exists: "+logicalPath(dir).u8string(),false);
        if(k!=RunEntry::Directory)return err="Run output is not a directory: "+logicalPath(dir).u8string(),false;
    }
#ifdef _WIN32
    WIN32_FIND_DATAW data{};
    HANDLE h=FindFirstFileW((dir/L"*").c_str(),&data);
    if(h==INVALID_HANDLE_VALUE){
        const auto code=GetLastError();
        if(code==ERROR_FILE_NOT_FOUND||code==ERROR_PATH_NOT_FOUND){
            if(!requireExisting)return true;
            // ERROR_FILE_NOT_FOUND can mean an empty directory, but not a
            // missing directory. Recheck the directory before recording zero.
            RunEntry k;
            if(code==ERROR_FILE_NOT_FOUND&&inspectRunEntry(dir,k,err)&&k==RunEntry::Directory)return true;
            if(!err.empty())return false;
        }
        return err="Cannot enumerate run output: "+logicalPath(dir).u8string()+": "+std::error_code(int(code),std::system_category()).message(),false;
    }
    struct Close{HANDLE h;~Close(){FindClose(h);}} close{h};
    do{
        const std::wstring name=data.cFileName;
        if(name!=L"."&&name!=L"..")names.emplace_back(name);
    }while(FindNextFileW(h,&data));
    const auto code=GetLastError();
    if(code!=ERROR_NO_MORE_FILES)return err="Cannot enumerate run output: "+logicalPath(dir).u8string()+": "+std::error_code(int(code),std::system_category()).message(),false;
#else
    std::error_code ec;
    for(fs::directory_iterator it(dir,ec),end;!ec&&it!=end;it.increment(ec))names.push_back(it->path().filename());
    if(ec&&(requireExisting||ec!=std::errc::no_such_file_or_directory))return err="Cannot enumerate run output: "+dir.u8string()+": "+ec.message(),false;
#endif
    return true;
}
// Empty is proved only by successful enumeration of an existing ordinary
// directory. In particular MinGW filesystem::is_empty can inspect CWD
// instead of an extended-path directory.
inline bool runDirectoryEmpty(const std::filesystem::path& dir,bool& empty,std::string& err) {
    empty=false;err.clear();
    std::vector<std::filesystem::path> names;
    if(!runChildren(dir,names,err,false,true))return false;
    empty=names.empty();return true;
}
// Non-recursive removal: never delete children of a directory, even if a
// previous empty check becomes stale. Never follow a reparse point.
inline bool removeRunEntry(const std::filesystem::path& given,std::error_code& ec) {
#ifdef _WIN32
    try{
    const auto p=ioPath(given,48);
    const DWORD a=GetFileAttributesW(p.c_str());
    if(a==INVALID_FILE_ATTRIBUTES){
        const DWORD code=GetLastError();
        if(code==ERROR_FILE_NOT_FOUND||code==ERROR_PATH_NOT_FOUND)ec.clear();
        else ec=std::error_code(int(code),std::system_category());
        return false;
    }
    if((a&FILE_ATTRIBUTE_DIRECTORY?RemoveDirectoryW(p.c_str()):DeleteFileW(p.c_str()))){ec.clear();return true;}
    ec=std::error_code(int(GetLastError()),std::system_category());return false;
    }catch(const std::filesystem::filesystem_error& e){ec=e.code();}catch(...){ec=std::make_error_code(std::errc::io_error);}
    return false;
#else
    return std::filesystem::remove(given,ec);
#endif
}
// Whether an earlier generated file can be renamed and removed when its
// successor is ready. Windows refuses that while another program has it open
// without sharing it (numpy's memory map, for one), and removes no read-only file.
inline bool checkRunFileReplaceable(const std::filesystem::path& given,std::string& err) {
    if(!checkRunFile(given,err))return false;
#ifdef _WIN32
    const auto p=ioPath(given,48);
    const DWORD a=GetFileAttributesW(p.c_str());
    if(a==INVALID_FILE_ATTRIBUTES)return true;  // none
    DWORD code=0;
    if(a&FILE_ATTRIBUTE_READONLY)code=ERROR_ACCESS_DENIED;
    else{
        const HANDLE h=CreateFileW(p.c_str(),DELETE,FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,nullptr,OPEN_EXISTING,FILE_FLAG_OPEN_REPARSE_POINT,nullptr);
        if(h==INVALID_HANDLE_VALUE)code=GetLastError();else CloseHandle(h);
    }
    if(code)return err="Cannot replace "+logicalPath(p).u8string()+" (open in another program, or read-only?): "+std::error_code(int(code),std::system_category()).message(),false;
#endif
    return true;
}
// The two FINAL paths need independent expansion (a short parent can have
// a long carried-over leaf). Do not follow/replace a linked generated entry.
inline void renameRunEntry(const std::filesystem::path& given,const std::filesystem::path& dest,std::error_code& ec,bool replace=false) {
    namespace fs=std::filesystem;
    const auto src=ioPath(given,48),dst=ioPath(dest,48);
    RunEntry a,b;std::string err;
    if(!inspectRunEntry(src,a,err)||!inspectRunEntry(dst,b,err)){ec=std::make_error_code(std::errc::operation_not_permitted);return;}
    if(a==RunEntry::Missing){ec=std::make_error_code(std::errc::no_such_file_or_directory);return;}
    if(!replace&&b!=RunEntry::Missing){ec=std::make_error_code(std::errc::file_exists);return;}
#ifdef _WIN32
    if(MoveFileExW(src.c_str(),dst.c_str(),replace?MOVEFILE_REPLACE_EXISTING:0)){ec.clear();return;}
    ec=std::error_code(int(GetLastError()),std::system_category());
#else
    fs::rename(src,dst,ec);
#endif
}
inline void renameRunEntry(const std::filesystem::path& given,const std::filesystem::path& dest,bool replace=false) {
    std::error_code ec;renameRunEntry(given,dest,ec,replace);
    if(ec)throw std::filesystem::filesystem_error("rename run entry",given,dest,ec);
}
// Selected existing plane/rollback trees can contain files the application
// would carry over or replace. Refuse links at any level before touching them.
inline bool checkRunTree(const std::filesystem::path& given,std::string& err) {
    namespace fs=std::filesystem;
    const auto root=ioPath(given,48);
    RunEntry top;if(!inspectRunEntry(root,top,err))return false;
    if(top==RunEntry::Missing)return true;
    if(top!=RunEntry::Directory)return err="Run output is not a directory: "+logicalPath(root).u8string(),false;
    const auto visit=[&](auto&& self,const fs::path& dir)->bool{
        const auto native=ioPath(dir,48);
        std::vector<fs::path> names;if(!runChildren(native,names,err,false,true))return false;
        for(const auto& name:names){
            const auto p=native/name;RunEntry k;
            if(!inspectRunEntry(p,k,err)||(k==RunEntry::Directory&&!self(self,p)))return false;
        }
        return true;
    };
    return visit(visit,root);
}
inline bool checkRunOutput(const std::filesystem::path& given,const std::vector<int>& planes,std::string& err,bool noise=false) {
    const auto root=ioPath(given,48);
    // History is best-effort after a successful run. Its writer independently
    // rejects links and unwritable paths without aborting extraction.
    if(!checkRunDirectory(root/"_run_artifacts",err)||!checkRunFile(root/"run_index.json",err)||
       !checkRunFile(root/"run.txt",err))return false;
    if(noise&&!checkRunTree(root/"noise",err))return false;
    for(int k:planes){
        const auto name=std::filesystem::u8path("plane"+std::to_string(k));
        if(!checkRunTree(root/name,err)||!checkRunTree(root/std::filesystem::u8path(name.u8string()+".before-run"),err))return false;
    }
    return true;
}
// Owned run/scratch directories only. MinGW's remove_all on extended
// path roots can loop in its path decomposition and exhaust memory. Win32
// enumeration preserves the prefix and never descends into a reparse point.
inline void removeRunTree(const std::filesystem::path& given,std::error_code& ec) {
#ifdef _WIN32
    namespace fs=std::filesystem;
    try{
        if(given.empty()||normalizedLogicalPath(given).filename().empty()){
            ec=std::make_error_code(std::errc::invalid_argument);return;
        }
        const auto root=ioPath(given,48);
        // Use non-following native traversal for short paths too (junctions).
        auto failure=[&](DWORD code){ec=std::error_code(int(code),std::system_category());};
        const auto recurse=[&](auto&& self,const fs::path& givenPath)->bool{
            const auto path=ioPath(givenPath,48);
            const DWORD attrs=GetFileAttributesW(path.c_str());
            if(attrs==INVALID_FILE_ATTRIBUTES){const DWORD code=GetLastError();
                if(code==ERROR_FILE_NOT_FOUND||code==ERROR_PATH_NOT_FOUND)return true;
                failure(code);return false;
            }
            const bool dir=(attrs&FILE_ATTRIBUTE_DIRECTORY)!=0;
            if(dir&&!(attrs&FILE_ATTRIBUTE_REPARSE_POINT)){
                WIN32_FIND_DATAW data{};
                HANDLE h=FindFirstFileW((path/L"*").c_str(),&data);
                if(h!=INVALID_HANDLE_VALUE){
                    struct Close{HANDLE h;~Close(){FindClose(h);}} close{h};
                    do{
                        const std::wstring name=data.cFileName;
                        if(name==L"."||name==L"..")continue;
                        if(!self(self,path/name))return false;
                    }while(FindNextFileW(h,&data));
                    const auto code=GetLastError();
                    if(code!=ERROR_NO_MORE_FILES){failure(code);return false;}
                }else{const auto code=GetLastError();if(code!=ERROR_FILE_NOT_FOUND){failure(code);return false;}}
            }
            if(!removeRunEntry(path,ec)&&ec)return false;
            return true;
        };
        ec.clear();recurse(recurse,root);
    }catch(const fs::filesystem_error& e){ec=e.code();}catch(...){ec=std::make_error_code(std::errc::io_error);}
#else
    std::filesystem::remove_all(given,ec);
#endif
}
// Bound generated names in UTF-8 bytes, never split a code point. Keep
// ordinary names untouched so existing output and compatibility paths work.
inline std::string boundedName(const std::string& name,size_t limit=48) {
    if(name.size()<=limit)return name;
    unsigned long long h=14695981039346656037ULL;
    for(unsigned char c:name)h=(h^c)*1099511628211ULL;
    const char* hex="0123456789abcdef";std::string suffix="_";
    for(int i=7;i>=0;--i)suffix+=hex[(h>>(4*i))&15];
    size_t n=limit-suffix.size();
    while(n&&(static_cast<unsigned char>(name[n])&0xc0)==0x80)--n;
    return name.substr(0,n)+suffix;
}
}
