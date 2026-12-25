// neo2p: GPL-3.0-only. Roll back the plane outputs of an incomplete Run.
#pragma once

#include "export_file.h"
#include "run_artifacts.h"
#include "run_path.h"
#include "text.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <string>
#include <vector>

namespace neo2p::run_detail {
namespace fs = std::filesystem;
using core::vproc::detail::fmt;

// Set each previous result aside before opening writers. On failure all planes are
// rolled back together. On success keep the new outputs and carry over unrelated
// files, excluding stale movie and bin files. Declare before all plane writers
// so they have closed their handles by the time rollback starts on Windows.
// In-place fallback is allowed only when the caller explicitly permits it.
class RunFolders {
public:
    RunFolders(std::string& report, std::string& err, bool requireSafeOutput)
        : report_(report), err_(err), requireSafeOutput_(requireSafeOutput) {}
    RunFolders(const RunFolders&) = delete;
    RunFolders& operator=(const RunFolders&) = delete;
    ~RunFolders() {
        if (kept_) return;
        try {
            for (auto it = planes_.rbegin(); it != planes_.rend(); ++it) {
                std::error_code e;
                if (it->how == Made) neo2p::removeRunTree(it->dir,e);
                else if (it->how == Empty) neo2p::removeRunTree(it->dir,e), fs::create_directory(it->dir, e);
                else if (it->how == Aside) {
                    neo2p::removeRunTree(it->dir,e);
                    std::error_code r;
                    neo2p::renameRunEntry(it->aside, it->dir, r);
                    if (e || r)
                        err_ += fmt(" (the folder before this run could not be put back: it is %s)", it->aside.u8string().c_str());
                }
            }
            std::error_code e;
            if (outMade_) neo2p::removeRunEntry(out_, e);  // (only when empty)
        } catch (...) {
        }
    }
    // The output folder made if it is not there.
    bool output(const fs::path& outDir) {
        std::error_code ec;
        out_ = outDir;
        outMade_ = !neo2p::runPathExists(outDir, ec) && !ec;
        if(ec)return err_="Cannot inspect output directory: "+outDir.u8string()+": "+ec.message(),false;
        fs::create_directories(outDir, ec);
        if(ec)return err_="Cannot create output directory: "+outDir.u8string()+": "+ec.message(),false;
        return true;
    }
    // Plane k's folder, new and empty (or the earlier one, written in place).
    bool plane(int k, fs::path& dir) {
        // Allocate the rollback entry before the first rename.
        planes_.emplace_back();
        Plane& p=planes_.back();
        p.dir = out_ / fs::u8path(fmt("plane%d", k));
        p.aside = out_ / fs::u8path(fmt("plane%d.before-run", k));
        std::error_code e;
        // Wait for an ongoing ROI edit before the rename. Later edits recheck the Run ID.
        // Release at the end of staging this plane, not after the entire extraction.
        core::vproc::ExportLock edits;
        if(!edits.acquire(p.dir/".roi-edit",err_))return false;
        if(!neo2p::checkRunTree(p.dir,err_)||!neo2p::checkRunTree(p.aside,err_))return false;
        neo2p::RunEntry kind,asideKind;
        if(!neo2p::inspectRunEntry(p.dir,kind,err_)||!neo2p::inspectRunEntry(p.aside,asideKind,err_))return false;
        if (requireSafeOutput_ && asideKind!=neo2p::RunEntry::Missing)
            return err_="Cannot safely set aside the previous result: backup already exists at "+p.aside.u8string(),false;
        bool empty=false;
        if(kind==neo2p::RunEntry::Missing)p.how=Made;
        else if(kind!=neo2p::RunEntry::Directory)return err_="Run output is not a directory: "+p.dir.u8string(),false;
        else if(!neo2p::runDirectoryEmpty(p.dir,empty,err_))return false;
        else if(empty)p.how=Empty;
        else if(asideKind!=neo2p::RunEntry::Missing){
            report_ += fmt("plane%d: %s is there (left by a run that did not finish: the results before it, not touched); this run "
                           "writes in plane%d as it is\n", k, p.aside.u8string().c_str(), k);
        }
        else {
            neo2p::renameRunEntry(p.dir, p.aside, e);
            if (!e) p.how = Aside;
            else if (!requireSafeOutput_) report_ += fmt("plane%d: the folder could not be set aside (a file in it open in another program?); this run writes in it as it is\n", k);
        }
        if (requireSafeOutput_ && p.how == InPlace)
            return err_ = "Cannot safely set aside the previous result: " + p.dir.u8string() + " (" + e.message() + ")", false;
        fs::create_directories(p.dir, e);
        if (e) return err_ = "Cannot create directory: " + p.dir.u8string(), false;
        dir = p.dir;
        return true;
    }
    // The run done: its folders kept, with the earlier folders' other files.
    bool keep() {
        // Validate the generated trees before moving even one carry-over entry.
        for(Plane& p:planes_){
            if(p.how!=Aside)continue;
            std::vector<fs::path> names;
            if(!neo2p::checkRunTree(p.aside,err_)||!neo2p::checkRunTree(p.dir,err_)||
               !neo2p::runChildren(p.aside,names,err_,false,true))return false;
            for(const auto& n:names){
                neo2p::RunEntry kind;
                if(!neo2p::inspectRunEntry(p.dir/n,kind,err_))return false;
                if(kind!=neo2p::RunEntry::Missing||n=="data.bin"||n=="data.bin.new"||n==neo2p::kMovieOrigin||n=="binned.npy"){
                    // Never discard an unrelated directory named after a generated file.
                    if(!neo2p::checkRunFile(p.aside/n,err_))return false;
                }else if(n=="mov.npy"){
                    // An earlier run's movie is not this run's signal (as data.bin): not carried over. A folder of
                    // that name is not the program's and is.
                    neo2p::RunEntry old;
                    if(!neo2p::inspectRunEntry(p.aside/n,old,err_))return false;
                    if(old!=neo2p::RunEntry::File)p.carry.push_back(n);
                }else p.carry.push_back(n);
            }
        }
        kept_ = true;
        for (const Plane& p : planes_) {
            if (p.how != Aside) continue;
            std::error_code e;
            bool all = true;
            for (const fs::path& n : p.carry) {
                std::error_code x;neo2p::renameRunEntry(p.aside/n,p.dir/n,x);
                if(x)all=false;
            }
            if (all) neo2p::removeRunTree(p.aside,e);
            if (!all || e)
                report_ += fmt("%s: the folder before this run could not be moved back or removed entirely: %s\n", p.dir.filename().u8string().c_str(),
                               p.aside.u8string().c_str());
        }
        return true;
    }

private:
    enum How { InPlace, Made, Empty, Aside };
    struct Plane {
        fs::path dir, aside;
        std::vector<fs::path> carry;
        How how = InPlace;
    };
    std::string& report_;
    std::string& err_;
    std::vector<Plane> planes_;
    fs::path out_;
    bool requireSafeOutput_ = false;
    bool outMade_ = false, kept_ = false;
};

// A name of this run's own for a file in dir.
inline fs::path ownRunFile(const fs::path& dir, const char* what) {
    static std::atomic<unsigned> serial{0};
    return neo2p::ioPath(dir / fs::u8path(fmt(".neo2p-%s-%llx-%u.npy", what, (unsigned long long)std::chrono::steady_clock::now().time_since_epoch().count(), serial++)));
}

// A plane's binned.npy belongs to the ops.json beside it (plane.detect() reads both, and the bins do not say whose they
// are), so the two change together: right before the ops are written an earlier run's bins are set aside and this run's
// moved in. Without keep() (the ops could not be written) the earlier ones come back and this run's go.
class BinnedSwap {
public:
    BinnedSwap(const fs::path& dir, std::string& err) : file_(dir / L"binned.npy"), err_(err) {}
    BinnedSwap(const BinnedSwap&) = delete;
    BinnedSwap& operator=(const BinnedSwap&) = delete;
    ~BinnedSwap() {
        try {
            std::error_code e;
            if (placed_) neo2p::removeRunEntry(file_, e);
            if (aside_.empty()) return;
            neo2p::renameRunEntry(aside_, file_, e);
            if (e) err_ += " (the earlier binned.npy could not be put back: it is " + neo2p::logicalPath(aside_).u8string() + ")";
        } catch (...) {
        }
    }
    // made: this run's bins, in the same folder (empty: not kept); aside: a free name there
    bool place(const fs::path& made, const fs::path& aside) {
        neo2p::RunEntry earlier;
        if (!neo2p::inspectRunEntry(file_, earlier, err_)) return false;
        std::error_code e;
        if (earlier == neo2p::RunEntry::File) {
            neo2p::renameRunEntry(file_, aside, e);
            if (!e) aside_ = aside;
        }
        if (!e && !made.empty()) neo2p::renameRunEntry(made, file_, e), placed_ = !e;
        if (e) err_ = "Cannot replace " + neo2p::logicalPath(file_).u8string() + " (open in another program?): " + e.message();
        return !e;
    }
    void keep(std::string& report) {
        std::error_code e;
        if (!aside_.empty()) neo2p::removeRunEntry(aside_, e);
        if (e) report += "an earlier run's binned.npy could not be removed (in use?): " + neo2p::logicalPath(aside_).u8string() + "\n";
        aside_.clear(), placed_ = false;
    }

private:
    fs::path file_, aside_;
    bool placed_ = false;
    std::string& err_;
};

}  // namespace neo2p::run_detail
