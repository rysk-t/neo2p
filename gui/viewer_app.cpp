// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// ViewerApp (viewer_app.h): the window and a frame of it, opening a recording, the recent list, moving through time and Z.
#include "viewer_app.h"

#ifdef _WIN32
#include <shlobj.h>  // SHBrowseForFolderW (Open folder...)
#endif

#include "png_write.h"  // the previews of the recent list
#include "local_cache.h"
#include "storage_kind.h"
#include "suite2p_project.h"
#include "neo2p_banner_png.h"  // the logo (CMakeLists.txt makes it from res/neo2p-banner.png)

namespace viewer {

void autoRange(const Frame& f, int c, ChannelView& v, double loPct, double hiPct) {
    const size_t n = size_t(f.width) * f.height, step = std::max<size_t>(1, n / 200000);
    std::vector<int16_t> s;
    const int16_t* p = f.channel(c);
    for (size_t i = 0; i < n; i += step)
        if (p[i] != 0 && f.isValidIdx(i,c)) s.push_back(p[i]);
    if (s.size() < 16) return;
    std::sort(s.begin(), s.end());
    v.lo = s[size_t(loPct / 100 * double(s.size() - 1))];
    v.hi = std::max(v.lo + 1, int(s[size_t(hiPct / 100 * double(s.size() - 1))]));
}

ViewerApp::ViewerApp(const fs::path& start, const std::vector<fs::path>& more) {
    // The colour combinations (gui_settings.h: the built-in ones, or the settings file's).
    const GuiSettings& g = guiSettings();
    luts_ = lutsOrDefault(g);
    lut_ = std::clamp(g.display.lut, 0, int(luts_.size()) - 1);
    auto grey = std::find_if(luts_.begin(), luts_.end(), [](const GuiSettings::Lut& l) {
        return !l.colours.empty() && std::all_of(l.colours.begin(), l.colours.end(), [](const std::string& c) { return c == "gray" || c == "grey"; });
    });
    if (grey == luts_.end()) { luts_.push_back({"Grey", {"grey", "grey", "grey", "grey"}}); greyLut_ = int(luts_.size()) - 1; }
    else greyLut_ = int(grey - luts_.begin());
    // Which way tiles go: the image's +x / +y along the stage's +X / +Y at first (the tiles' controls change it; the earlier
    // viewer takes it from the rig's rig.yaml).
    opticsFor("");
    rigImageX_ = imageX_, rigImageY_ = imageY_;
    for (ChannelView& v : views_) v.lo = kDisplayLo, v.hi = kDisplayHi;
    for (bool& b : planeOn_) b = true;
    // As it was left the last time (gui::state(); the owner, 2026-11-27): the folder Open starts in, the colours, the
    // display's choices, the playback's speed, the ROIs' size and plots. (The sections' folding: viewer_controls.cpp.)
    try {
        const nlohmann::json& s = gui::state();
        if (s.contains("folder")) folder_ = fs::u8path(s.at("folder").get<std::string>());
        lut_ = std::clamp(s.value("lut", lut_), 0, int(luts_.size()) - 1);
        split_ = s.value("split", split_), showSat_ = s.value("saturation", showSat_);
        vopt_.xRaw = s.value("x_raw", vopt_.xRaw), vopt_.yRaw = s.value("y_raw", vopt_.yRaw);
        zoom_ = std::clamp(s.value("zoom", zoom_), 0.0, 8.0);
        fps_ = std::clamp(s.value("fps", fps_), 1.f, 240.f);
        projMaxFrames_ = std::max(0, s.value("proj_max_frames", projMaxFrames_));
        roiUm_ = std::clamp(s.value("roi_um", roiUm_), 1.f, 500.f), roiPx_ = s.value("roi_px", false), neuropilUm_ = std::clamp(s.value("neuropil_um", neuropilUm_), 0.f, 500.f);
        plotH_ = std::clamp(s.value("plot_height", plotH_), 0, 2000);
    } catch (const std::exception&) {  // a state file of another shape: the defaults
    }
    loadRecent();
    if (!start.empty() && !more.empty()) {  // several: joined
        std::vector<fs::path> files = {fs::absolute(start)};
        for (const fs::path& p : more) files.push_back(fs::absolute(p));
        openJoined(files, u8(files.front().filename()) + fmt(" + %zu joined", more.size()));
    } else if (!start.empty()) {
        openPath(start);
    }
}

ViewerApp::~ViewerApp() {
    {  // kept for the next run (the constructor reads it; gui::run writes it after this)
        nlohmann::json& s = gui::state();
        if (!folder_.empty()) s["folder"] = u8(folder_);
        s["lut"] = lutGreyed_ ? lutBeforeGrey_ : lut_;  // (not the Grey a recording without the rig's colours was opened in)
        s["split"] = split_, s["saturation"] = showSat_, s["x_raw"] = vopt_.xRaw, s["y_raw"] = vopt_.yRaw;
        s["zoom"] = zoom_, s["fps"] = fps_, s["proj_max_frames"] = projMaxFrames_;
        s["roi_um"] = roiUm_, s["roi_px"] = roiPx_, s["neuropil_um"] = neuropilUm_, s["plot_height"] = plotH_;
    }
    if (openJob_ && openJob_->th.joinable()) openJob_->th.join();  // it only reads files; nothing of the window's
    cancelThumb();
    cancelProjection();
    cancelVolume();
    cancelExport();
    cancelMotion();
    cancelScan();
    cancelAlign();
    cancelStack();
    cancelRoiJob();
    cancelMin();
    cancelMovie();
    cancelR0();
    cancelPxMin();
}

void ViewerApp::frame(float scale) {
    scale_ = scale;
    for (const std::wstring& d : gui::takeDroppedFiles()) {
        if (openJob_) droppedWhileOpening_ = fs::path(d);  // opened when this open is done (pollOpen)
        else openPath(fs::path(d));
        break;  // the first one
    }
    pollOpen();
    pollLocalCache();
    pollThumb();
    ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(vp->WorkPos);
    ImGui::SetNextWindowSize(vp->WorkSize);
    ImGui::Begin("view", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings);
    keys();
    play();
    pollProjection();
    pollVolume();
    pollExport();
    pollMotion();
    pollScan();
    pollFrameTimes();
    pollAlign();
    pollMin();
    pollPxMin();
    pollMovie();
    maintainStack();
    maintainRois();
    maintainR0();
    const bool v3 = show3d();
    if (!ref_ && !v3) {  // nothing open: no left column; Open and the rest above, the logo and the list across
        controls();
        recentStart();
        ImGui::End();
        return;
    }
    // The controls scroll above Export, which stays at the bottom (its height from the frame before).
    ImGui::BeginChild("left", ImVec2(340 * scale, 0), ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    const float exportH = ref_ ? std::max(exportH_, ImGui::GetFrameHeightWithSpacing()) : 0.f;
    ImGui::BeginChild("controls", ImVec2(0, exportH > 0 ? -exportH : 0), ImGuiChildFlags_None);
    controls();
    ImGui::EndChild();
    ImGui::BeginDisabled(openJob_ != nullptr);  // a folder being listed: an export started now would be cut off
    if (ref_) exportPanel();
    ImGui::EndDisabled();
    ImGui::EndChild();
    ImGui::SameLine();
    ImGui::BeginChild("image", ImVec2(0, 0), ImGuiChildFlags_None,
                      v3 ? ImGuiWindowFlags_NoScrollWithMouse : 0);  // the images scroll in their own child (imagePanel)
    if (v3) volumePanel();
    else if (!ref_) recentStart();  // nothing open: the recently opened, as a table across the area
    else imagePanel();
    ImGui::EndChild();
    if(scanPrompt_.draw())applyScanChoice();
    ImGui::End();
}

// Play / Pause (the button, Space). Played over a projection over time: the frames shown again (Proj None; 
//a projection does not move with time). Over Z, the projection follows the time played.
bool ViewerApp::listKeys(int& sel, int n) {
    if (n <= 0 || ImGui::GetIO().WantTextInput || openJob_) return false;
    const int was = sel;
    if (ImGui::IsKeyPressed(ImGuiKey_DownArrow)) sel = std::min(sel + 1, n - 1);
    if (ImGui::IsKeyPressed(ImGuiKey_UpArrow)) sel = std::max(sel - 1, 0);
    if (ImGui::IsKeyPressed(ImGuiKey_PageDown)) sel = std::min(sel + 10, n - 1);
    if (ImGui::IsKeyPressed(ImGuiKey_PageUp)) sel = std::max(sel - 10, 0);
    if (ImGui::IsKeyPressed(ImGuiKey_Home, false)) sel = 0;
    if (ImGui::IsKeyPressed(ImGuiKey_End, false)) sel = n - 1;
    if (sel != was) listMoved_ = true;
    return ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false);
}

void ViewerApp::togglePlay() {
    playing_ = !playing_, playAt_ = ImGui::GetTime();
    if (playing_ && proj_ && projAxis_ == 0) {
        proj_ = 0, markFrameDirty();
        cancelProjection(), projReady_ = false;
    }
}

void ViewerApp::goHome() {
    if (openJob_ || !leaveRecording()) return;
    if (chooseIn_.empty() || entries_.size() < 2) entries_.clear(), chooseIn_.clear();  // (a folder's list: back to it)
    else if (entries_.size() > chooseKeys_.size()) entries_.resize(chooseKeys_.size());  // (a session opened from it: gone)
    entry_ = -1;
    error_.clear();
    previewFor_.clear();  // its preview may have been made just now
}

void ViewerApp::openPath(const fs::path& p) {
    // A suite2p project (its folder, a plane folder or a file of one): no recording to show here, its
    // ROIs open in the signal extraction window (suite2p_project.h), as one of neo2p's own runs does from there.
    if (fs::path root, plane; neo2p::suite2p::findProject(p, root, &plane)) return openProject(plane.empty() ? root : plane);  // (a plane named: that one shown)
    if (openJob_) return;  // one open at a time
    if (planesByFrame_ > 0 && rec_) {  // a Planes by frame choice of the last frame: applied first (controls), then this
        droppedWhileOpening_ = p;
        return;
    }
    // The folder listed in a thread; what is shown stays (and can be used) until recordings are found there.
    auto job = std::make_unique<OpenJob>();
    OpenJob* j = job.get();
    j->listing = true, j->given = p;
    j->th = std::thread([j] {
        try {
            j->listed = openRecording(j->given, j->list, j->pick, j->err, &j->prog);
        } catch (const std::exception& e) {
            j->listed = false, j->err = std::string("Cannot open: ") + e.what();
        }
        j->finished = true;
    });
    openJob_ = std::move(job);
}

// The recording shown let go (unload), its ROIs written first where they were not yet (a drag still held, an edit of
// the last frame): with entries_ / entry_ still its own, so before any of them changes. False, with the error shown
// and the recording kept, if they cannot be written. Every way a recording goes for another passes here.
bool ViewerApp::leaveRecording() {
    if (rec_ && entry_ >= 0 && entry_ < int(entries_.size()) && !writeRois())
        return setError("Cannot save ROIs (kept current recording open): " + u8(roisFile())), false;
    planesByFrame_ = 0;
    unload();
    return true;
}

// entries_[i] opened by a thread (finishLoad takes it), after leaveRecording: from here to then nothing is shown, so
// nothing of the old recording can be edited, exported or set meanwhile.
void ViewerApp::startLoad(int i) {
    entry_ = i;
    error_.clear();
    auto job = std::make_unique<OpenJob>();
    OpenJob* j = job.get();
    j->index = i;
    j->prog.step(1);
    const Entry entry = entries_[size_t(i)];
    ImageAxes ax;
    ax.x = imageX_, ax.y = imageY_, ax.scale[0] = imageScale_[0], ax.scale[1] = imageScale_[1], ax.rotDeg = imageRot_;
    j->th = std::thread([j, entry, ax] {
        try {
            if (entry.mosaic) {
                j->opened = openMosaic(entry, ax, j->mosaic, j->err, &j->prog);
            } else {
                auto r = std::make_unique<Recording>();
                r->footersLater = true;  // a DCIMG on a hard disk: its frames' times read after it shows (pollFrameTimes)
                j->opened = openEntry(*r, entry, j->err, 0, &j->prog);
                if (j->opened) j->rec = std::move(r);
            }
        } catch (const std::exception& e) {
            j->opened = false, j->rec.reset(), j->mosaic.reset(), j->err = std::string("Cannot open: ") + e.what();
        }
        j->finished = true;
    });
    openJob_ = std::move(job);
}

// The finished step of an open taken into the window (frame): the listing -> the picked recording's open -> shown.
// Then a folder / file dropped meanwhile.
void ViewerApp::pollOpen() {
    if (openJob_ && openJob_->finished) {
        openJob_->th.join();
        const std::unique_ptr<OpenJob> j = std::move(openJob_);
        if (!j->listing) {
            finishLoad(*j);
        } else if (j->listed) {
            const fs::path& p = j->given;
            if (!leaveRecording()) return;  // (before entries_ changes) its ROIs not written: it stays, the error shown
            entries_ = std::move(j->list);
            std::error_code ec;
            const bool dir = fs::is_directory(p, ec);
            folder_ = dir ? p : p.parent_path();
            chooseIn_.clear(), chooseKeys_.clear();
            // A folder of one tiling (the tiles and the entry putting them together): the tiling, not a list (a review:
            // from the recent list it stopped at the list every time)
            int tiling = -1, tilings = 0;
            for (size_t k = 0; k < entries_.size(); ++k)
                if (entries_[k].mosaic) tiling = int(k), ++tilings;
            const bool oneTiling = tilings == 1 && entries_.size() == 1 + entries_[size_t(tiling)].tiles.size();
            if (dir && oneTiling) j->pick = tiling;
            if (dir && entries_.size() > 1 && !oneTiling) {  // several recordings: listed at the start, one to be chosen (chooseStart)
                chooseIn_ = p, entry_ = -1, hoveredChoose_ = 0, chooseJoin_.assign(entries_.size(), 0);
                for (const Entry& e : entries_) chooseKeys_.push_back(recordingKey(e));
                checkRecent();
            } else {
                startLoad(j->pick);  // (in recent_ once it is open: finishLoad)
            }
        } else {
            setError(j->err);
        }
    }
    if (!openJob_ && !droppedWhileOpening_.empty() && planesByFrame_ == 0) {
        const fs::path p = droppedWhileOpening_;
        droppedWhileOpening_.clear();
        openPath(p);
    }
}

void ViewerApp::loadRecent() {
    recent_.clear();
    try {
        std::ifstream in(recentFile(), std::ios::binary);
        if (!in) return;
        const nlohmann::json j = nlohmann::json::parse(in);
        for (const nlohmann::json& e : j)
            if (e.is_object() && e.contains("path") && e["path"].is_string())
                recent_.push_back({e["path"].get<std::string>(), e.value("opened", int64_t(0)), e.value("label", std::string()),
                                   e.value("paths", std::vector<std::string>())});
    } catch (...) {
        recent_.clear();  // a broken file: started again
    }
    checkRecent();
}

void ViewerApp::saveRecent() const {
    nlohmann::json j = nlohmann::json::array();
    for (const Recent& r : recent_) {
        nlohmann::json e = {{"path", r.path}, {"opened", r.opened}};
        if (!r.label.empty()) e["label"] = r.label;
        if (!r.paths.empty()) e["paths"] = r.paths;
        j.push_back(e);
    }
    std::ofstream(recentFile(), std::ios::binary) << j.dump(1) << "\n";
}

void ViewerApp::addRecent(const fs::path& p, const std::string& label, const std::vector<std::string>& paths) {
    std::error_code ec;
    fs::path a = fs::absolute(p, ec);
    if (ec) a = p;
    const std::string u = a.lexically_normal().u8string();
    recent_.erase(std::remove_if(recent_.begin(), recent_.end(), [&](const Recent& r) { return _stricmp(r.path.c_str(), u.c_str()) == 0; }),
                  recent_.end());
    recent_.insert(recent_.begin(), {u, int64_t(std::time(nullptr)), label, paths});
    lastRecent_ = u;
    if (recent_.size() > 20) recent_.resize(20);
    saveRecent();
    checkRecent();
}

// One path looked at (on its own thread): whether it is there, its size and when it was recorded. Throws nothing
// (a review: a range-for over directory_iterator advanced with the throwing increment, and a share dropping
// mid-listing ended the whole viewer from this detached thread).
void ViewerApp::probeRecent(const std::string& path, RecentProbe& r) noexcept {
    try {
        // A last write time as unix seconds (C++17: by the two clocks' now)
        const auto unixOf = [](fs::file_time_type t) {
            const auto d = t - fs::file_time_type::clock::now();
            return int64_t(std::chrono::duration_cast<std::chrono::seconds>(
                               (std::chrono::system_clock::now() + std::chrono::duration_cast<std::chrono::system_clock::duration>(d))
                                   .time_since_epoch())
                               .count());
        };
        std::error_code ec;
        const fs::path p = fs::u8path(path);
        const fs::file_status s = fs::status(p, ec);
        const bool there = !ec && fs::exists(s), dir = there && fs::is_directory(s);
        r.state = int8_t(!there ? 0 : dir ? 2 : 1);
        if (!there) return;
        // Its size and when it was recorded: a file's; a folder's files directly in it (the newest); a
        // Config_<name>.txt its <name>*.dat
        const std::string name = p.filename().u8string();
        const bool config = !dir && name.rfind("Config_", 0) == 0 && p.extension() == ".txt" && name.size() > 11;  // (Config_.txt: no name, not all the folder's .dat)
        if (!dir && !config) {
            const uintmax_t n = fs::file_size(p, ec);
            if (!ec) r.bytes = int64_t(n);
            const fs::file_time_type t = fs::last_write_time(p, ec);
            if (!ec) r.recorded = unixOf(t);
            return;
        }
        const std::string base = config ? name.substr(7, name.size() - 11) : std::string();
        int64_t sum = 0, newest = -1;
        fs::directory_iterator it(dir ? p : p.parent_path(), ec);
        for (const fs::directory_iterator end; !ec && it != end; it.increment(ec)) {
            const fs::directory_entry& e = *it;
            std::error_code e2;
            if (!e.is_regular_file(e2)) continue;
            if (config) {
                const std::string f = e.path().filename().u8string();
                if (f.rfind(base, 0) != 0 || e.path().extension() != ".dat") continue;
            }
            const uintmax_t n = e.file_size(e2);
            if (!e2) sum += int64_t(n);
            const fs::file_time_type t = e.last_write_time(e2);
            if (!e2) newest = std::max(newest, unixOf(t));
        }
        if (!ec) r.bytes = sum, r.recorded = newest;  // a listing cut short: not known
    } catch (...) {  // (a name not in UTF-8, out of memory): what is known so far
    }
}

void ViewerApp::checkRecent() {
    // Each path looked at once (kept while it is listed; a review: every change of the list started a thread for each
    // entry again), the new ones by at most 4 threads taking them in turn (a folder of many recordings: not a thread each)
    std::map<std::string, std::shared_ptr<RecentProbe>> probes;
    std::vector<std::pair<std::string, std::string>> paths;  // (its key, the path looked at: a session's first recording)
    for (const Recent& r : recent_) paths.emplace_back(r.path, r.paths.empty() ? r.path : r.paths[0]);
    for (const std::string& k : chooseKeys_) paths.emplace_back(k, k);
    struct Queue {
        std::vector<std::pair<std::string, std::shared_ptr<RecentProbe>>> todo;
        std::atomic<size_t> next{0};
    };
    auto q = std::make_shared<Queue>();
    for (const auto& [path, target] : paths) {
        if (probes.count(path)) continue;
        const auto was = recentProbes_.find(path);
        if (was != recentProbes_.end()) {
            probes[path] = was->second;
            continue;
        }
        auto probe = std::make_shared<RecentProbe>();
        q->todo.emplace_back(target, probe);
        probes[path] = std::move(probe);
    }
    const size_t workers = std::min<size_t>(4, q->todo.size());
    for (size_t k = 0; k < workers; ++k) {
        try {
            std::thread([q] {
                for (size_t i; (i = q->next++) < q->todo.size();) {
                    probeRecent(q->todo[i].first, *q->todo[i].second);
                    q->todo[i].second->done = true;
                }
            }).detach();
        } catch (...) {  // no thread: the others take them; none at all: not known (shown as it is, opened if clicked)
        }
    }
    recentProbes_ = std::move(probes);  // those off the list dropped (a thread still running keeps its own)
}

const ViewerApp::RecentProbe* ViewerApp::recentProbe(size_t i) const { return i < recent_.size() ? probeOf(recent_[i].path) : nullptr; }

const ViewerApp::RecentProbe* ViewerApp::probeOf(const std::string& path) const {
    const auto it = recentProbes_.find(path);
    return it == recentProbes_.end() ? nullptr : it->second.get();
}

namespace {
fs::path memberFileOf(const Entry& e) {  // (s2p_view.cpp's memberFile)
    if (!e.configs.empty()) return e.configs[0];
    if (!e.tiffs.empty()) return e.tiffs[0];
    return e.folder;
}
std::string normalKey(const fs::path& p) {
    std::error_code ec;
    fs::path a = fs::absolute(p, ec);
    if (ec) a = p;
    return a.lexically_normal().u8string();
}
}  // namespace

// From the entry alone (a review: by how it was opened, a folder of one recording was its folder one time and its Config
// another): its first file; a tiling its folder (opened from there as the one tiling in it: pollOpen).
std::string ViewerApp::recordingKey(const Entry& e) const {
    if (!e.joined.empty()) return normalKey(e.folder / fs::u8path(e.name.empty() ? "session" : e.name));  // (not a file: its recordings in Recent::paths)
    if (e.mosaic) return normalKey(e.folder);
    return normalKey(memberFileOf(e));
}

int ViewerApp::recentState(size_t i) const {
    const RecentProbe* r = recentProbe(i);
    return r ? r->state.load() : -1;
}

int64_t ViewerApp::recentBytes(size_t i) const {
    const RecentProbe* r = recentProbe(i);
    return r ? r->bytes.load() : -1;
}

int64_t ViewerApp::recentRecorded(size_t i) const {
    const RecentProbe* r = recentProbe(i);
    return r ? r->recorded.load() : -1;
}

namespace {

// What an entry is, from its name (and, for a folder, the check).
std::string recentKind(const fs::path& p, int state) {
    if (state == 2) return "Folder";
    std::string ext = p.extension().u8string();
    for (char& ch : ext) ch = char(std::tolower((unsigned char)ch));
    const std::string name = p.filename().u8string();
    if (ext == ".dcimg") return "DCIMG";
    if (ext == ".nd2") return "ND2";
    if (ext == ".tif" || ext == ".tiff") return "TIFF";
    if (ext == ".dat" || (ext == ".txt" && name.rfind("Config_", 0) == 0)) return ".dat";
    // Not by its name (a review: a folder named 2026.11.21 was "File" until checked, a missing one for good):
    // a file once checked; before (or not there), a folder only when it has no extension.
    if (state == 1) return "File";
    return ext.empty() ? "Folder" : "";
}

// A size as people read it (1024s: as Explorer shows it).
std::string sizeText(int64_t b) {
    if (b < 0) return "";
    const char* unit[] = {"B", "KB", "MB", "GB", "TB"};
    double v = double(b);
    int k = 0;
    while (v >= 1024 && k < 4) v /= 1024, ++k;
    char s[32];
    std::snprintf(s, sizeof s, k == 0 ? "%.0f %s" : v < 10 ? "%.2f %s" : v < 100 ? "%.1f %s" : "%.0f %s", v, unit[k]);
    return s;
}

// Unix seconds as local "YYYY-MM-DD HH:MM", "" for none.
std::string whenText(int64_t s) {
    if (s <= 0) return "";
    const std::time_t t = std::time_t(s);
    std::tm tm = *std::localtime(&t);
    char w[32] = "";
    std::strftime(w, sizeof(w), "%Y-%m-%d %H:%M", &tm);
    return w;
}

}  // namespace

int ViewerApp::recentTable(const char* id, float height) {
    int open = -1, remove = -1;
    const ImGuiTableFlags flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_BordersOuterH |
                                  ImGuiTableFlags_Resizable | ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingStretchProp;
    if (!ImGui::BeginTable(id, 7, flags, ImVec2(0, height))) return -1;
    ImGui::TableSetupScrollFreeze(0, 1);
    const float whenW = ImGui::CalcTextSize("2026-11-21 23:59").x + 8 * scale_;
    ImGui::TableSetupColumn("Name", ImGuiTableColumnFlags_WidthStretch, 3.f);
    ImGui::TableSetupColumn("Kind", ImGuiTableColumnFlags_WidthFixed, ImGui::CalcTextSize("Folder  ").x + 8 * scale_);
    ImGui::TableSetupColumn("Recorded", ImGuiTableColumnFlags_WidthFixed, whenW);
    ImGui::TableSetupColumn("Opened", ImGuiTableColumnFlags_WidthFixed, whenW);
    ImGui::TableSetupColumn("Size", ImGuiTableColumnFlags_WidthFixed, ImGui::CalcTextSize("1023.9 MB").x + 8 * scale_);
    ImGui::TableSetupColumn("Folder", ImGuiTableColumnFlags_WidthStretch, 4.f);
    ImGui::TableSetupColumn("##remove", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFrameHeight());
    ImGui::TableHeadersRow();
    for (int i = 0; i < int(recent_.size()); ++i) {
        const Recent& r = recent_[size_t(i)];
        const fs::path p = fs::u8path(r.path);
        const int st = recentState(size_t(i));
        ImGui::TableNextRow();
        ImGui::PushID(i);
        ImGui::TableSetColumnIndex(0);
        // Its name; a path ending in a separator its folder's, a drive's root the whole path (a review: a blank row)
        std::string name = r.label.empty() ? u8(p.filename()) : r.label;
        if (name.empty()) name = u8(p.parent_path().filename());
        if (name.empty()) name = r.path;
        ImGui::BeginDisabled(st == 0);  // not there: greyed (its × still takes it off)
        // At the start: a click chooses it (its preview below, which stays when the mouse goes), a double
        // click (or Open beside the preview) opens it; in Recent's popup a click opens it
        const bool start = !ref_;
        if (ImGui::Selectable(name.c_str(), start && i == hoveredRecent_,
                              ImGuiSelectableFlags_SpanAllColumns | ImGuiSelectableFlags_AllowOverlap | (start ? ImGuiSelectableFlags_AllowDoubleClick : 0))) {
            if (!start || ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) open = i;
            else hoveredRecent_ = i;
        }
        if (start && i == hoveredRecent_ && listMoved_) ImGui::SetScrollHereY(), listMoved_ = false;
        ImGui::EndDisabled();
        tip(st == 0 ? r.path + tipText("\n(Not found)", "\n(見つからない)") : st < 0 ? r.path + tipText("\n(Checking...)", "\n(確かめている)") : r.path);
        ImGui::TableSetColumnIndex(1);
        ImGui::TextUnformatted(r.paths.size() > 1 ? "Joined" : recentKind(p, st).c_str());
        ImGui::TableSetColumnIndex(2);  // when recorded: its data's last write
        const std::string rec = whenText(recentRecorded(size_t(i)));
        ImGui::TextUnformatted(rec.c_str());
        if (!rec.empty())
            tip(st == 2 ? tipText("Last write of the newest file directly in this folder (when the recording ended)",
                                  "このフォルダの直下で一番新しいファイルの最終更新 (記録を終えたとき)")
                        : tipText("Last write of the data file (when the recording ended)", "データのファイルの最終更新 (記録を終えたとき)"));
        ImGui::TableSetColumnIndex(3);
        ImGui::TextUnformatted(whenText(r.opened).c_str());
        ImGui::TableSetColumnIndex(4);  // right-aligned; a folder's: its files directly in it
        const std::string size = sizeText(recentBytes(size_t(i)));
        if (!size.empty()) {
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.f, ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(size.c_str()).x));
            ImGui::TextUnformatted(size.c_str());
            if (st == 2) tip("The files directly in this folder (not its folders')", "このフォルダの直下のファイルの合計 (中のフォルダの分は入らない)");
        }
        ImGui::TableSetColumnIndex(5);
        ImGui::TextDisabled("%s", u8(p.parent_path()).c_str());
        ImGui::TableSetColumnIndex(6);
        if (ImGui::SmallButton("x")) remove = i;
        tip("Remove from this list (the files are not deleted)", "この一覧から外す (記録は消えない)");
        ImGui::PopID();
    }
    ImGui::EndTable();
    if (remove >= 0) {
        recent_.erase(recent_.begin() + remove);
        saveRecent();
        checkRecent();
        return -1;
    }
    return open;
}

// The logo, centred at the top of the start screen (nothing open). Decoded once; nothing is shown if the
// system's codec cannot read it.
void ViewerApp::startLogo() {
    if (!logoTried_) {
        logoTried_ = true;
        std::vector<uint32_t> px;
        int W = 0, H = 0;
        if (gui::decodePng(kNeo2pBannerPng, sizeof(kNeo2pBannerPng), px, W, H)) logoTex_.upload(px, W, H);
    }
    if (!logoTex_.srv || logoTex_.w <= 0) return;
    const float avail = ImGui::GetContentRegionAvail().x;
    const float w = std::min({420 * scale_, avail * 0.6f, float(logoTex_.w)});
    const float h = w * float(logoTex_.h) / float(logoTex_.w);
    ImGui::Dummy(ImVec2(0, 12 * scale_));
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.f, (avail - w) * 0.5f));
    gui::image(logoTex_.srv, w, h, false);
    ImGui::Dummy(ImVec2(0, 12 * scale_));
}

void ViewerApp::recentStart() {
    startLogo();
    if (!chooseIn_.empty() && entries_.size() > 1) return chooseStart();
    ImGui::BeginDisabled(openJob_ != nullptr);
    if (recent_.empty()) {
        const char* t = "Open a recording: Open (top left), or drop a folder or file onto this window";
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.f, (ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(t).x) * 0.5f));
        ImGui::TextDisabled("%s", t);
    } else {
        ImGui::SeparatorText("Recently Opened");
        // The table as tall as its rows, at most what leaves the lower half or so to the preview
        const float below = ImGui::GetFrameHeightWithSpacing() + ImGui::GetStyle().ItemSpacing.y;
        const float rows = (float(recent_.size()) + 1.5f) * ImGui::GetFrameHeight();
        const float avail = ImGui::GetContentRegionAvail().y;
        const float previewH = std::max(160 * scale_, avail * 0.5f);
        const float tableH = std::max(ImGui::GetFrameHeight() * 4, std::min(rows, avail - previewH - below));
        hoveredRecent_ = std::clamp(hoveredRecent_, 0, int(recent_.size()) - 1);
        const bool enter = listKeys(hoveredRecent_, int(recent_.size()));  // (the arrow keys move it)
        int open = recentTable("##recentstart", tableH);
        if (enter && open < 0 && recentState(size_t(hoveredRecent_)) != 0) open = hoveredRecent_;  // (not a missing one)
        if (ImGui::SmallButton("Clear list")) recent_.clear(), saveRecent(), checkRecent();
        tip("Clear the recent items list (files on disk are not deleted)", "最近開いたものの一覧を消す (記録は消えない)");
        if (open >= 0) {
            ImGui::EndDisabled();
            openRecent(recent_[size_t(open)]);  // after the table: opening reorders the list
            return;
        }
        if (!recent_.empty() &&
            recentPreview(recent_[size_t(hoveredRecent_)].path, recent_[size_t(hoveredRecent_)].opened, ImGui::GetContentRegionAvail().y)) {
            ImGui::EndDisabled();
            openRecent(recent_[size_t(hoveredRecent_)]);
            return;
        }
    }
    ImGui::EndDisabled();
}

// A folder of several recordings: its recordings to choose from, each with its preview when opened before.
void ViewerApp::chooseStart() {
    ImGui::BeginDisabled(openJob_ != nullptr);
    if (ImGui::SmallButton("Back to Recent")) {
        ImGui::EndDisabled();
        chooseIn_.clear(), chooseKeys_.clear(), entries_.clear(), entry_ = -1;
        checkRecent();
        return;
    }
    ImGui::SameLine();
    ImGui::TextDisabled("%s", u8(chooseIn_).c_str());
    // The folder's recordings (a session opened from them comes after: not one of them)
    const size_t nRec = std::min(entries_.size(), chooseKeys_.size());
    ImGui::SeparatorText(fmt("%zu recordings in this folder", nRec).c_str());
    if (!error_.empty()) ImGui::TextColored(kWarn, "%s", error_.c_str());  // (a session that cannot be joined says why here)
    chooseJoin_.resize(nRec, 0);
    {  // Open joined: the ticked ones as one session, in their files' order (as Signal Extraction joins them)
        std::vector<fs::path> files;
        for (size_t i = 0; i < nRec; ++i)
            if (chooseJoin_[i] && !entries_[i].mosaic) files.push_back(fs::u8path(chooseKeys_[i]));
        std::sort(files.begin(), files.end());
        ImGui::BeginDisabled(files.size() < 2 || openJob_ != nullptr);
        if (ImGui::Button(fmt("Open joined (%zu)", files.size()).c_str())) {
            std::string first;
            for (size_t i = 0; i < nRec; ++i)
                if (fs::u8path(chooseKeys_[i]) == files.front()) first = entries_[i].label;
            ImGui::EndDisabled();
            ImGui::EndDisabled();  // (chooseStart's)
            return openJoined(files, first + fmt(" + %zu joined", files.size() - 1));
        }
        ImGui::EndDisabled();
        tip("Open the ticked recordings joined in time, as one (the same size, planes and channels; as Signal Extraction joins them)",
            "チェックした記録を時間でつないで 1 本として開く (大きさ、面、チャンネルが同じもの。Signal Extraction のつなぎ方と同じ)");
        ImGui::SameLine();
        if (ImGui::SmallButton("Select all"))  // (a tiling's not: it is not joined)
            for (size_t i = 0; i < nRec; ++i) chooseJoin_[i] = !entries_[i].mosaic;
        tip("Tick every recording", "全部の記録にチェック");
        ImGui::SameLine();
        if (ImGui::SmallButton("Select none")) std::fill(chooseJoin_.begin(), chooseJoin_.end(), 0);
    }
    const float avail = ImGui::GetContentRegionAvail().y;
    const float previewH = std::max(160 * scale_, avail * 0.5f);
    const float rows = (float(nRec) + 1.5f) * ImGui::GetFrameHeight();
    const float tableH = std::max(ImGui::GetFrameHeight() * 4, std::min(rows, avail - previewH));
    hoveredChoose_ = std::clamp(hoveredChoose_, 0, std::max(0, int(nRec) - 1));
    int open = listKeys(hoveredChoose_, int(nRec)) ? hoveredChoose_ : -1;
    const ImGuiTableFlags flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_BordersOuterH |
                                  ImGuiTableFlags_Resizable | ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingStretchProp;
    if (ImGui::BeginTable("##choose", 6, flags, ImVec2(0, tableH))) {
        ImGui::TableSetupScrollFreeze(0, 1);
        const float whenW = ImGui::CalcTextSize("2026-11-21 23:59").x + 8 * scale_;
        ImGui::TableSetupColumn("Join", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFrameHeight() + 8 * scale_);
        ImGui::TableSetupColumn("Recording", ImGuiTableColumnFlags_WidthStretch, 3.f);
        ImGui::TableSetupColumn("Kind", ImGuiTableColumnFlags_WidthFixed, ImGui::CalcTextSize("Folder  ").x + 8 * scale_);
        ImGui::TableSetupColumn("Recorded", ImGuiTableColumnFlags_WidthFixed, whenW);
        ImGui::TableSetupColumn("Size", ImGuiTableColumnFlags_WidthFixed, ImGui::CalcTextSize("1023.9 MB").x + 8 * scale_);
        ImGui::TableSetupColumn("File", ImGuiTableColumnFlags_WidthStretch, 3.f);
        ImGui::TableHeadersRow();
        for (int i = 0; i < int(nRec); ++i) {
            const std::string& key = chooseKeys_[size_t(i)];
            const RecentProbe* pr = probeOf(key);
            const int st = pr ? pr->state.load() : -1;
            ImGui::TableNextRow();
            ImGui::PushID(i);
            ImGui::TableSetColumnIndex(0);
            const float cellX = ImGui::GetCursorPosX();
            // The row first (overlapped by the tick box after it: the box takes its own clicks, the rest of the row opens)
            if (ImGui::Selectable("##row", i == hoveredChoose_,
                                  ImGuiSelectableFlags_SpanAllColumns | ImGuiSelectableFlags_AllowOverlap | ImGuiSelectableFlags_AllowDoubleClick,
                                  ImVec2(0, ImGui::GetFrameHeight()))) {
                if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) open = i;  // (a click chooses it: its preview)
                else hoveredChoose_ = i;
            }
            if (i == hoveredChoose_ && listMoved_) ImGui::SetScrollHereY(), listMoved_ = false;
            tip(key);
            ImGui::SameLine();
            ImGui::SetCursorPosX(cellX);  // (back to the cell's start)
            ImGui::BeginDisabled(entries_[size_t(i)].mosaic);  // (a tiling: not joined)
            bool tick = chooseJoin_[size_t(i)] != 0;
            if (ImGui::Checkbox("##join", &tick)) chooseJoin_[size_t(i)] = tick;
            tip("Tick to join (Open joined)", "つなぐものにチェック (Open joined)");
            ImGui::EndDisabled();
            ImGui::TableSetColumnIndex(1);
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(entries_[size_t(i)].label.c_str());
            ImGui::TableSetColumnIndex(2);
            ImGui::TextUnformatted(entries_[size_t(i)].mosaic ? "Tiles" : recentKind(fs::u8path(key), st).c_str());
            ImGui::TableSetColumnIndex(3);
            ImGui::TextUnformatted(whenText(pr ? pr->recorded.load() : -1).c_str());
            ImGui::TableSetColumnIndex(4);
            const std::string size = sizeText(pr ? pr->bytes.load() : -1);
            if (!size.empty()) {
                ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.f, ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(size.c_str()).x));
                ImGui::TextUnformatted(size.c_str());
            }
            ImGui::TableSetColumnIndex(5);
            std::error_code ec;
            const fs::path rel = fs::relative(fs::u8path(key), chooseIn_, ec);
            ImGui::TextDisabled("%s", u8(ec || rel.empty() ? fs::u8path(key) : rel).c_str());
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    ImGui::EndDisabled();
    if (open >= 0 && !openJob_) return startLoad(open);
    int64_t opened = 0;  // when it was opened, if it is in the recent list
    for (const Recent& r : recent_)
        if (size_t(hoveredChoose_) < nRec && _stricmp(r.path.c_str(), chooseKeys_[size_t(hoveredChoose_)].c_str()) == 0) opened = r.opened;
    // With two or more ticked, the large button at the bottom opens them joined , as Open joined above
    std::vector<fs::path> joined;
    for (size_t i = 0; i < nRec; ++i)
        if (chooseJoin_[i] && !entries_[i].mosaic) joined.push_back(fs::u8path(chooseKeys_[i]));
    std::sort(joined.begin(), joined.end());
    const std::string footer = joined.size() >= 2 ? fmt("Open joined  (%zu recordings)", joined.size()) : std::string();
    if (size_t(hoveredChoose_) < nRec && recentPreview(chooseKeys_[size_t(hoveredChoose_)], opened, ImGui::GetContentRegionAvail().y, footer) && !openJob_) {
        if (joined.size() >= 2) {
            std::string first;
            for (size_t i = 0; i < nRec; ++i)
                if (fs::u8path(chooseKeys_[i]) == joined.front()) first = entries_[i].label;
            return openJoined(joined, first + fmt(" + %zu joined", joined.size() - 1));
        }
        startLoad(hoveredChoose_);
    }
}

// The local cache, in the Recording section: nothing for a recording on this PC's own disks. On a file server:
// without a folder set, that is suggested (the setting is one for every recording: ~/.neo2p/local_cache.json); with one,
// "Copy to local cache" copies the recording's files there and opens it again, which reads the copies; then it says so.
void ViewerApp::refreshLocalCache() {
    cacheUsageAt_ = -1;
    cacheHave_ = 0;
    for (const fs::path& f : cacheFiles_) cacheHave_ += !neo2p::core::localcache::copyOf(f).empty();
}

void ViewerApp::pollLocalCache() {
    if (!cacheJob_ || !cacheJob_->finished) return;
    if (rec_ && (planesByFrame_ > 0 || pxApply_)) return;  // apply pending edits to this recording first
    const std::shared_ptr<CacheJob> j = std::move(cacheJob_);
    if (!rec_ || j->forRec != rec_.get()) return;
    refreshLocalCache();
    if (!j->err.empty()) {
        cacheNote_ = j->err == "Canceled" ? "" : "Local cache: " + j->err;
    } else if (entry_ >= 0 && !openJob_) {
        errorlog::write("neo2p-view", fmt("local cache: %zu file(s) copied to %s; reopening the recording", j->files.size(),
                                         u8(neo2p::core::localcache::dir()).c_str()));
        load(entry_);
    }
}

void ViewerApp::localCacheControls() {
    namespace lc = neo2p::core::localcache;
    if (!rec_) return;
    if (cacheFor_ != rec_.get()) {  // (looked at once for a recording: asking a server takes time)
        cacheFor_ = rec_.get(), cacheNote_.clear();
        cacheFiles_ = rec_->rawFiles();
        cacheNet_ = !cacheFiles_.empty() && neo2p::core::storageKind(cacheFiles_[0]) == neo2p::core::StorageKind::Network;
        refreshLocalCache();
    }
    if (!cacheNet_ && cacheHave_ == 0) return;
    const auto choose = [&] {
        BROWSEINFOW bi = {};
        bi.lpszTitle = L"Local cache folder (on this PC's disk)";
        bi.ulFlags = BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE;
        PIDLIST_ABSOLUTE id = SHBrowseForFolderW(&bi);
        if (!id) return;
        wchar_t b[MAX_PATH] = L"";
        const bool ok = SHGetPathFromIDListW(id, b) != FALSE;
        CoTaskMemFree(id);
        std::string err;
        if (ok && !lc::setDir(fs::path(b), err)) cacheNote_ = "Local cache: " + err;
        else if (ok) cacheNote_.clear(), refreshLocalCache();
    };
    const fs::path dir = lc::dir();
    const int n = int(cacheFiles_.size());
    const double gb = rec_->bytes() / 1e9;
    const char* tipEn = "A recording on a file server is read at the network's speed (about 25 s for every pass over 2.7 GB at 1 Gbps). With a local cache folder set (on this PC's SSD),\n"
                        "its files can be copied there once and are read from the copies after that; the recording's name, its _cached and its results stay where the files are.\n"
                        "The folder is one setting for every recording (~/.neo2p/local_cache.json); its max_gb limits the copies together, the ones used longest ago removed for room.";
    const char* tipJa = "ファイルサーバーの記録は、回線の速さでしか読めない (1 Gbps で 2.7 GB を 1 回読むのに約 25 秒)。ローカルキャッシュのフォルダ (この PC の SSD) を決めておくと、\n"
                        "記録のファイルを 1 回そこにコピーして、あとはコピーから読む。記録の名前、_cached、結果の場所は、もとのファイルのところのまま。\n"
                        "フォルダは、どの記録にも共通の設定 (~/.neo2p/local_cache.json)。max_gb で合計の上限を決め、超えるときは使ってからいちばん長いコピーから消す";
    if (cacheJob_) {
        const float f = cacheJob_->total > 0 ? float(double(cacheJob_->done.load()) / double(cacheJob_->total)) : 0.f;
        ImGui::ProgressBar(f > 0 ? f : -float(ImGui::GetTime()), ImVec2(-80 * scale_, 0), fmt("Local cache %.1f / %.1f GB", cacheJob_->done.load() / 1e9, cacheJob_->total / 1e9).c_str());
        ImGui::SameLine();
        if (ImGui::Button("Cancel##lc")) cacheJob_->cancel = true;
    } else if (dir.empty()) {
        ImGui::PushTextWrapPos(0);
        ImGui::TextColored(kWarn, "On a file server: slow to read. Set a local cache folder to read it from this PC.");
        ImGui::PopTextWrapPos();
        if (ImGui::SmallButton("Local cache folder...")) choose();
        tip(tipEn, tipJa);
    } else if (cacheHave_ < n) {
        ImGui::TextColored(kWarn, cacheHave_ ? "On a file server (%d / %d files in the local cache)" : "On a file server: slow to read", cacheHave_, n);
        if (ImGui::Button(fmt("Copy to local cache (%.1f GB)", gb).c_str())) {
            auto job = std::make_shared<CacheJob>();
            for (const fs::path& f : cacheFiles_)
                if (lc::copyOf(f).empty()) {
                    std::error_code ec;
                    const uintmax_t b = fs::file_size(f, ec);
                    job->files.push_back(f), job->total += ec ? 0 : int64_t(b);
                }
            job->forRec = rec_.get();
            cacheJob_ = job, cacheNote_.clear();
            std::thread([job] {
                for (const fs::path& f : job->files) {
                    std::string err;
                    if (!lc::copyIn(f, job->done, job->cancel, err)) {
                        job->err = err;
                        break;
                    }
                }
                job->finished = true;
            }).detach();
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            const double nowTime = ImGui::GetTime();
            if (cacheUsageAt_ < 0 || nowTime - cacheUsageAt_ >= 2.0) {
                cacheUsed_ = lc::usedBytes();
                cacheUsageAt_ = nowTime;
            }
            const uint64_t lim = lc::maxBytes();
            const std::string now = fmt("%s (%.1f GB used%s)", u8(dir).c_str(), cacheUsed_ / 1e9, lim ? fmt(" of %.0f", lim / 1e9).c_str() : ", no limit");
            tip(fmt("%s\nNow: %s", tipEn, now.c_str()), fmt("%s\nいまのフォルダ: %s", tipJa, now.c_str()));
        }
        ImGui::SameLine();
        if (ImGui::SmallButton("...##lcdir")) choose();
        tip("Another local cache folder", "ローカルキャッシュのフォルダを変える");
    } else {
        ImGui::TextDisabled("Read from the local cache");
        tip(fmt("%s\nNow: %s", tipEn, u8(dir).c_str()), fmt("%s\nいまのフォルダ: %s", tipJa, u8(dir).c_str()));
        ImGui::SameLine();
        if (ImGui::SmallButton("...##lcdir")) choose();
        tip("Another local cache folder (the copies in this one are no longer used)", "ローカルキャッシュのフォルダを変える (いまのフォルダのコピーは使われなくなる)");
    }
    if (!cacheNote_.empty()) ImGui::TextColored(kWarn, "%s", cacheNote_.c_str());
}

void ViewerApp::openFolder() {
    BROWSEINFOW bi = {};
    bi.lpszTitle = L"Folder of recordings";
    bi.ulFlags = BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE;
    PIDLIST_ABSOLUTE id = SHBrowseForFolderW(&bi);
    if (!id) return;
    wchar_t b[MAX_PATH] = L"";
    const bool ok = SHGetPathFromIDListW(id, b) != FALSE;
    CoTaskMemFree(id);
    if (ok) openPath(fs::path(b));
}

// A session opened (Open joined, or a session in the recent list): its Entry put after the folder's (the list at the
// top switches to it and back), opened as the others are (openEntry joins them).
void ViewerApp::openJoined(const std::vector<fs::path>& files, const std::string& label, bool fromRecent) {
    if (openJob_ || files.size() < 2 || !leaveRecording()) return;
    if (fromRecent) chooseIn_.clear(), chooseKeys_.clear();  // (only once the recording shown has gone: a review)
    Entry e;
    e.joined = files, e.label = label, e.folder = files.front().parent_path();
    if (chooseIn_.empty()) entries_.clear(), folder_ = e.folder;
    else if (entries_.size() > chooseKeys_.size()) entries_.resize(chooseKeys_.size());  // (a session opened before: replaced)
    entries_.push_back(std::move(e));
    startLoad(int(entries_.size()) - 1);
}

void ViewerApp::openRecent(Recent r) {
    if (r.paths.size() < 2) return openPath(fs::u8path(r.path));
    std::vector<fs::path> files;
    for (const std::string& p : r.paths) files.push_back(fs::u8path(p));
    openJoined(files, r.label, true);
}

namespace {
uint64_t fnv1a(const std::string& s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
    return h;
}
}  // namespace

fs::path ViewerApp::thumbBase(const std::string& recentPath) {
    std::string low = recentPath;
    for (char& c : low) c = char(std::tolower((unsigned char)c));  // (the list matches paths without case)
    return errorlog::directory() / "thumbs" / fmt("%016llx", (unsigned long long)fnv1a(low));
}

void ViewerApp::saveThumbMeta() {
    if (lastRecent_.empty() || !ref_) return;
    const Recording& r = *ref_;
    const ConfigInfo& c = r.cfg;
    nlohmann::json m;
    m["name"] = u8(fs::u8path(lastRecent_).filename());
    if (entry_ >= 0 && entry_ < int(entries_.size())) m["recording"] = entries_[size_t(entry_)].label;
    m["size_px"] = fmt("%d x %d", r.W, r.H);
    if (r.scaleKnown) m["field_um"] = fmt("%.0f x %.0f", c.range[1], c.range[2]), m["um_per_px"] = fmt("%.3f x %.3f", c.step[1], c.step[2]);
    m["planes"] = r.planes, m["channels"] = r.adCh, m["frames"] = r.T;
    if (r.Z > 1) m["z"] = fmt("%d x %.2f µm", r.Z, c.step[3]);
    if (r.frameSeconds.size() > 1 && r.frameSeconds.back() > r.frameSeconds.front())
        m["frame_rate_hz"] = fmt("%.2f", double(r.frameSeconds.size() - 1) / (r.frameSeconds.back() - r.frameSeconds.front()));
    if (c.recordS >= 0) m["duration_s"] = fmt("%.1f", c.recordS);
    m["gb"] = fmt("%.2f", r.bytes() / 1e9);
    m["thumb_rank"] = thumbRank_;
    m["thumb_version"] = 3;  // the mean of every plane side by side, no gap in it (startThumbMean)
    m["thumb_planes"] = thumbPlanes_;
    if (r.tiff && !r.source.empty()) m["source"] = r.source;
    try {
        const fs::path b = thumbBase(lastRecent_);
        std::error_code ec;
        fs::create_directories(b.parent_path(), ec);
        std::ofstream(fs::path(b).replace_extension(".json"), std::ios::binary) << m.dump(1) << "\n";
    } catch (...) {  // (no thumbnail: nothing else depends on it)
    }
    if (previewFor_ == lastRecent_) previewFor_.clear();  // read again
}

void ViewerApp::saveThumbImage(const std::vector<uint32_t>& rgba, int sw, int sh, double aspect) {
    // The first image shown, until the mean (startThumbMean) is there or when it cannot be made
    if (!thumbPending_ || !ref_ || thumbRank_ >= 0) return;
    thumbPending_ = false;
    if (sw <= 0 || sh <= 0 || aspect <= 0 || rgba.size() < size_t(sw) * size_t(sh)) return;
    int w = std::min(sw, 480), h = int(std::lround(w * aspect));  // its own aspect, at most 480 px
    if (h > 480) h = 480, w = std::max(1, int(std::lround(h / aspect)));
    h = std::clamp(h, 1, sh), w = std::clamp(w, 1, sw);
    std::vector<uint8_t> rgb(size_t(w) * size_t(h) * 3);
    for (int y = 0; y < h; ++y) {
        const int y0 = int(int64_t(y) * sh / h), y1 = std::max(y0 + 1, int(int64_t(y + 1) * sh / h));
        for (int x = 0; x < w; ++x) {
            const int x0 = int(int64_t(x) * sw / w), x1 = std::max(x0 + 1, int(int64_t(x + 1) * sw / w));
            uint64_t s[3] = {0, 0, 0};
            for (int yy = y0; yy < y1; ++yy)
                for (int xx = x0; xx < x1; ++xx) {
                    const uint32_t v = rgba[size_t(yy) * size_t(sw) + size_t(xx)];  // R G B A in memory
                    s[0] += v & 255, s[1] += (v >> 8) & 255, s[2] += (v >> 16) & 255;
                }
            const uint64_t n = uint64_t(y1 - y0) * uint64_t(x1 - x0);
            for (int c = 0; c < 3; ++c) rgb[(size_t(y) * size_t(w) + size_t(x)) * 3 + size_t(c)] = uint8_t(s[c] / n);
        }
    }
    writeThumb(rgb, w, h, 0);
}

void ViewerApp::writeThumb(const std::vector<uint8_t>& rgb, int w, int h, int rank, int planes) {
    if (lastRecent_.empty() || w <= 0 || h <= 0) return;
    try {
        const fs::path b = thumbBase(lastRecent_);
        std::error_code ec;
        fs::create_directories(b.parent_path(), ec);
        if (neo2p::core::writePng(fs::path(b).replace_extension(".png"), rgb.data(), w, h, 3)) {
            thumbRank_ = rank, thumbPlanes_ = planes;
            saveThumbMeta();  // its rank with what the recording is
        }
    } catch (...) {
    }
    if (previewFor_ == lastRecent_) previewFor_.clear();
}

void ViewerApp::cancelThumb() {
    if (!thumbJob_) return;
    thumbJob_->cancel = true;
    if (thumbJob_->th.joinable()) thumbJob_->th.join();
    thumbJob_.reset();
}

// The mean over time of each plane (as the Mean projection: from _cached when there, else made and kept there),
// motion-corrected when the correction is there; a time series only (a Z stack, a tiling: to be decided).
void ViewerApp::startThumbMean() {
    cancelThumb();
    if (!rec_ || mosaic_ || lastRecent_.empty() || rec_->Z > 1 || rec_->T < 2) return;
    const std::shared_ptr<const MotionTable> m = proc().motion;
    const int rank = m ? 2 : 1;
    if (rank <= thumbRank_) return;
    auto j = std::make_unique<ThumbJob>();
    ThumbJob* jp = j.get();
    jp->forPath = lastRecent_, jp->rank = rank;
    const Recording* r = rec_.get();
    const std::string ms = motionStamp_;
    const int maxFrames = std::max(0, projMaxFrames_);
    const double aspect = stepX() > 0 && stepY() > 0 ? stepY() / stepX() : 1.0;
    j->th = gui::jobThread("Preview", [jp](const std::string&) { jp->rgb.clear(), jp->done = true; }, [jp, r, m, ms, maxFrames, aspect] {
        const std::vector<float> proj = std::move(cachedProjections(*r, true, 0, {1}, m.get(), ms, &jp->cancel, &jp->progress, nullptr, maxFrames)[0]);
        if (jp->cancel || proj.empty()) return void(jp->done = true);
        const int P = std::clamp(r->planes, 1, 4);  // 2 or more: side by side
        const int W = r->W, H = r->H;
        const int cellW = std::max(1, std::min(W, 480 / P)), cellH = std::max(1, int(std::lround(cellW * aspect * H / W)));
        const int gap = 0;  // (the gap drawn by the preview: the window's background between the planes)
        const int w = P * cellW + (P - 1) * gap, h = std::min(cellH, 480);
        std::vector<uint8_t> rgb(size_t(w) * size_t(h) * 3, 0);
        for (int s = 0; s < P; ++s) {
            Frame f;
            if (!::viewer::planeFrame(*r, 0, 0, s, &proj, f) || f.width <= 0 || f.height <= 0 || f.pixels.empty()) continue;
            // Grey, from 0.5 to 99.8 % of the first channel's values
            const size_t n = size_t(f.width) * size_t(f.height);
            std::vector<int16_t> v;
            v.reserve(n);
            for (size_t i = 0; i < n; ++i)
                if (f.isValidIdx(i)) v.push_back(f.pixels[i]);
            if (v.empty()) continue;
            std::sort(v.begin(), v.end());
            const float lo = v[size_t(double(v.size() - 1) * .005)], hi = std::max(lo + 1.f, float(v[size_t(double(v.size() - 1) * .998)]));
            for (int y = 0; y < h; ++y) {
                const int y0 = int(int64_t(y) * f.height / h), y1 = std::max(y0 + 1, int(int64_t(y + 1) * f.height / h));
                for (int x = 0; x < cellW; ++x) {
                    const int x0 = int(int64_t(x) * f.width / cellW), x1 = std::max(x0 + 1, int(int64_t(x + 1) * f.width / cellW));
                    double sum = 0;
                    int count = 0;
                    for (int yy = y0; yy < y1; ++yy)
                        for (int xx = x0; xx < x1; ++xx)
                            if (f.isValid(xx, yy)) {
                                sum += f.pixels[size_t(yy) * f.width + xx];
                                ++count;
                            }
                    const double a = count ? sum / count : lo;
                    const uint8_t g = uint8_t(std::clamp((a - lo) / (hi - lo) * 255.0, 0.0, 255.0));
                    uint8_t* o = &rgb[(size_t(y) * size_t(w) + size_t(s * (cellW + gap) + x)) * 3];
                    o[0] = o[1] = o[2] = g;
                }
            }
        }
        jp->w = w, jp->h = h, jp->planes = P, jp->rgb = std::move(rgb);
        jp->done = true;
    });
    thumbJob_ = std::move(j);
}

void ViewerApp::pollThumb() {
    if (thumbJob_ && thumbJob_->done) {
        if (thumbJob_->th.joinable()) thumbJob_->th.join();
        const std::unique_ptr<ThumbJob> j = std::move(thumbJob_);
        if (!j->rgb.empty() && j->forPath == lastRecent_ && j->rank > thumbRank_) writeThumb(j->rgb, j->w, j->h, j->rank, j->planes);
    }
    // Once the motion correction is there (measured, or read from _cached): the corrected mean
    if (rec_ && !thumbJob_ && !thumbMotionTried_ && thumbRank_ < 2 && proc().motion) {
        thumbMotionTried_ = true;
        startThumbMean();
    }
}

// Below the table at the start: the entry under the mouse (the last one), its image on the left, what it is on the right.
bool ViewerApp::recentPreview(const std::string& path, int64_t opened, float height, const std::string& footer) {
    // (room for the large Open button under it too: a child given a height below 0 takes all that is left, and the
    // button went out of the window; review 2026-11-30)
    if (height < 40 * scale_ + ImGui::GetFrameHeight() * 1.8f + 2 * ImGui::GetStyle().ItemSpacing.y || path.empty()) return false;
    bool openIt = false;
    if (previewFor_ != path) {
        previewFor_ = path;
        previewTex_.release();
        std::error_code ec;  // (looked at once here, not each frame: a file server's path held the window)
        const fs::path pp = fs::u8path(path);
        previewReveal_ = fs::exists(pp, ec) ? pp : fs::exists(pp.parent_path(), ec) ? pp.parent_path() : fs::path();
        previewMeta_ = nlohmann::json();
        const fs::path b = thumbBase(path);
        try {
            std::ifstream in(fs::path(b).replace_extension(".png"), std::ios::binary);
            const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            std::vector<uint32_t> px;
            int W = 0, H = 0;
            if (!bytes.empty() && gui::decodePng(bytes.data(), bytes.size(), px, W, H)) previewTex_.upload(px, W, H);
            std::ifstream mj(fs::path(b).replace_extension(".json"), std::ios::binary);
            if (mj) previewMeta_ = nlohmann::json::parse(mj);
        } catch (...) {
            previewMeta_ = nlohmann::json();
        }
    }
    ImGui::Separator();
    // Open, a large button along the bottom (the small one beside the name was hard to find)
    const float openH = ImGui::GetFrameHeight() * 1.8f;
    ImGui::BeginChild("##recentpreview", ImVec2(0, height - openH - 2 * ImGui::GetStyle().ItemSpacing.y), ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);
    const float h = ImGui::GetContentRegionAvail().y;
    float imgW = 0;
    if (previewTex_.srv && previewTex_.w > 0 && previewTex_.h > 0) {
        const float sc = std::min(h / float(previewTex_.h), ImGui::GetContentRegionAvail().x * 0.5f / float(previewTex_.w));
        const int P = std::clamp(previewMeta_.value("thumb_planes", 1), 1, 4);
        const float gap = P > 1 ? 4 * scale_ : 0.f;
        const float sc2 = std::min(sc, (ImGui::GetContentRegionAvail().x * 0.5f - gap * float(P - 1)) / float(previewTex_.w));
        imgW = float(previewTex_.w) * sc2 + gap * float(P - 1);
        for (int k = 0; k < P; ++k) {  // each plane, a small gap between them
            if (k) ImGui::SameLine(0, gap);
            ImGui::Image(ImTextureID(previewTex_.srv), ImVec2(float(previewTex_.w) * sc2 / float(P), float(previewTex_.h) * sc2),
                         ImVec2(float(k) / float(P), 0), ImVec2(float(k + 1) / float(P), 1));
        }
    } else {
        imgW = std::min(h, ImGui::GetContentRegionAvail().x * 0.5f);
        const ImVec2 p = ImGui::GetCursorScreenPos();
        ImGui::GetWindowDrawList()->AddRect(p, ImVec2(p.x + imgW, p.y + h), ImGui::GetColorU32(ImGuiCol_Border));
        const char* t = "No preview yet (made when it is opened)";
        const ImVec2 ts = ImGui::CalcTextSize(t);
        ImGui::GetWindowDrawList()->AddText(ImVec2(p.x + std::max(4.f, (imgW - ts.x) * 0.5f), p.y + (h - ts.y) * 0.5f),
                                            ImGui::GetColorU32(ImGuiCol_TextDisabled), t);
        ImGui::Dummy(ImVec2(imgW, h));
    }
    ImGui::SameLine(0, 16 * scale_);
    ImGui::BeginGroup();
    const fs::path p = fs::u8path(path);
    std::string name = u8(p.filename());
    if (name.empty()) name = path;
    ImGui::TextUnformatted(name.c_str());
    {  // Show in Finder / Explorer: the file; a session (not a file) its first recording's folder
        ImGui::SameLine();
        ImGui::BeginDisabled(previewReveal_.empty());
        if (ImGui::SmallButton(fmt("Show in %s", gui::fileManagerName()).c_str())) gui::revealInFileManager(previewReveal_.wstring());
        ImGui::EndDisabled();
        tip(previewReveal_.empty() ? std::string("Not found") : u8(previewReveal_));
    }
    const auto row = [](const char* k, const std::string& v) {
        if (v.empty()) return;
        ImGui::TextDisabled("%s", k);
        ImGui::SameLine(110 * ImGui::GetFontSize() / 13.f);
        ImGui::TextUnformatted(v.c_str());
    };
    const auto str = [&](const char* k) -> std::string {
        if (!previewMeta_.contains(k)) return "";
        const nlohmann::json& v = previewMeta_[k];
        return v.is_string() ? v.get<std::string>() : v.is_number() ? v.dump() : "";
    };
    const RecentProbe* pr = probeOf(path);
    const int st = pr ? pr->state.load() : -1;
    size_t joinedN = 0;  // a session: its recordings
    for (const Recent& r : recent_)
        if (r.paths.size() > 1 && r.path == path) joinedN = r.paths.size();
    row("Kind", joinedN ? fmt("Joined (%zu recordings)", joinedN) : recentKind(p, st));
    row("Folder", u8(p.parent_path()));
    row("Recorded", whenText(pr ? pr->recorded.load() : -1));
    row("Opened", whenText(opened));
    row("Size", sizeText(pr ? pr->bytes.load() : -1));
    if (!previewMeta_.is_null()) {
        row("Recording", str("recording"));
        row("Image", str("size_px").empty() ? "" : str("size_px") + " px");
        row("Field", str("field_um").empty() ? "" : str("field_um") + " µm (" + str("um_per_px") + " µm/px)");
        row("Frames", str("frames"));
        row("Frame rate", str("frame_rate_hz").empty() ? "" : str("frame_rate_hz") + " Hz");
        row("Duration", str("duration_s").empty() ? "" : str("duration_s") + " s");
        row("Planes", str("planes"));
        row("Channels", str("channels"));
        row("Z", str("z"));
        if (!str("source").empty()) {
            ImGui::PushTextWrapPos(0);
            ImGui::TextDisabled("%s", str("source").c_str());
            ImGui::PopTextWrapPos();
        }
    } else {
        ImGui::TextDisabled("%s", opened > 0 ? "Opened before previews were kept: open it once to make its preview" : "Not opened yet: its preview is made when it is opened");
    }
    if (st == 0) ImGui::TextColored(kWarn, "Not found");
    ImGui::EndGroup();
    ImGui::EndChild();
    {
        const ImVec4 ac = ImGui::GetStyleColorVec4(ImGuiCol_CheckMark);  // the accent, as Open... at the top
        ImGui::BeginDisabled(footer.empty() && previewReveal_.empty());  // (not found: not opened)
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(ac.x, ac.y, ac.z, 0.55f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(ac.x, ac.y, ac.z, 0.75f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(ac.x, ac.y, ac.z, 0.95f));
        if (ImGui::Button(((footer.empty() ? "Open  " + name : footer) + "##preview").c_str(), ImVec2(-1, openH))) openIt = true;
        ImGui::PopStyleColor(3);
        ImGui::EndDisabled();
        if (footer.empty()) tip("Open it (or double-click its row, or Enter)", "開く (行のダブルクリック、Enter でも)");
        else tip("Open the ticked recordings joined in time, as one (a double-click on a row opens that one alone)",
                 "チェックした記録を時間でつないで 1 本として開く (行のダブルクリックは、その 1 本だけを開く)");
    }
    return openIt;
}

void ViewerApp::recentPanel() {
    if (!ref_ || recent_.empty()) return;  // nothing open: the table is across the image area (recentStart)
    if (ImGui::Button("Recent##recentbtn", ImVec2(-1, 0))) ImGui::OpenPopup("##recentpop");
    tip("Recently opened folders and files (newest first, up to 20)", "最近開いたフォルダとファイル (新しい順、20 まで)");
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowSize(ImVec2(std::min(1100 * scale_, vp->WorkSize.x * 0.9f), 0));
    if (ImGui::BeginPopup("##recentpop")) {
        const float h = std::min((float(recent_.size()) + 1.5f) * ImGui::GetFrameHeight(), vp->WorkSize.y * 0.7f);
        const int open = recentTable("##recentpoptable", h);
        if (open >= 0) {
            ImGui::CloseCurrentPopup();
            ImGui::EndPopup();
            openRecent(recent_[size_t(open)]);  // after the table: opening reorders the list
            return;
        }
        ImGui::EndPopup();
    }
}

// The recording shown (and every job on it) let go.
void ViewerApp::unload() {
    cancelThumb();  // it reads the recording that goes
    cancelProjection();
    cancelVolume();  // its thread reads the recording that goes now
    cancelExport();
    cancelMotion();
    cancelScan();
    cancelAlign();
    cancelStack();
    cancelRoiJob();  // the same; the ROIs belong to the recording that goes
    cancelMin();
    cancelMovie();
    cancelR0();  // it reads the recording that goes
    r0Key_.clear(), r0_.clear();
    cancelPxMin();  // the same
    pxMin_.reset();
    movieNote_.clear();
    recMin_.clear();
    avgFrames_.clear(), avgAcc_.clear(), avgKey_.clear();
    rois_.clear(), roiTraces_.clear(), shown_.clear(), roiDisk_.clear(), nextRoi_ = 1, roisSaved_.clear();
    roiCtx_.clear(), pixelsSig_.clear(), selRoi_ = dragRoi_ = 0;
    motionStamp_.clear(), alignStamp_.clear();
    motion_.reset(), motionErr_.clear(), stack_.clear(), stackKey_.clear();
    scan_.reset(), scanErr_.clear(), scanOn_=scanDirty_=scanManual_=scanMetadata_=false, scanParity_=0, scanFill_=0.f;
    scanPrompt_.clear();
    scanLongKernel_=false;
    align_.reset(), ovFor_.reset(), ovRef_.clear(), ovMine_.clear(), alignErr_.clear(), alignNote_.clear();
    alignReferenceOk_=true;
    alignOn_ = overlay_ = false;  // alignRef_ stays: the next day is often aligned to the same one
    volBuiltFor_.clear(), volError_.clear();
    volPlane_ = 0;
    cacheFor_ = nullptr;
    if (cacheJob_) cacheJob_->forRec = nullptr;
    rec_.reset();
    mosaic_.reset();
    ref_ = nullptr;
}

void ViewerApp::load(int i) {
    if (openJob_ || i < 0 || i >= int(entries_.size())) return;  // one open at a time (the controls are off meanwhile)
    if (leaveRecording()) startLoad(i);
}

// The recording startLoad's thread opened (j) shown.
void ViewerApp::finishLoad(OpenJob& j) {
    if (!j.opened) {
        setError(j.err);
        // A session that could not be joined: off the list (a review: it stayed in the list at the top, failing again)
        if (j.index >= 0 && j.index < int(entries_.size()) && !entries_[size_t(j.index)].joined.empty()) {
            entries_.erase(entries_.begin() + j.index);
            entry_ = -1;
        }
        return;
    }
    if (j.mosaic) {
        mosaic_ = std::move(j.mosaic);
        ref_ = mosaic_->tiles[0].get();
    } else {
        rec_ = std::move(j.rec);
        ref_ = rec_.get();
    }
    if (entry_ >= 0 && entry_ < int(entries_.size()) && rec_ && rec_->joined()) {  // a session: named by it, its recordings kept
        Entry& e = entries_[size_t(entry_)];
        e.name = rec_->sessionName;
        std::vector<std::string> paths;
        for (const fs::path& f : e.joined) paths.push_back(normalKey(f));
        addRecent(fs::u8path(recordingKey(e)), e.label, paths);
    } else if (entry_ >= 0 && entry_ < int(entries_.size())) {  // in the recent list as this one recording 
        const Entry& e = entries_[size_t(entry_)];
        // (a folder of one recording, as the acquisition software's: named by its folder)
        const bool ownFolder = entries_.size() == 1 && !e.configs.empty();
        addRecent(fs::u8path(recordingKey(e)), ownFolder ? u8(e.folder.filename()) : e.label);
    }
    pxEdit_[0] = ref_->cfg.step[1], pxEdit_[1] = ref_->cfg.step[2];
    thumbRank_ = -1, thumbPlanes_ = 1;
    try {
        std::ifstream mj(fs::path(thumbBase(lastRecent_)).replace_extension(".json"), std::ios::binary);
        if (mj) {
            const nlohmann::json k = nlohmann::json::parse(mj);
            // (kept by an earlier build: its mean was the one plane shown, not every plane: made again)
            if (k.value("thumb_version", 0) == 3) thumbRank_ = k.value("thumb_rank", -1), thumbPlanes_ = k.value("thumb_planes", 1);
        }
        if (thumbRank_ >= 0 && !fs::exists(fs::path(thumbBase(lastRecent_)).replace_extension(".png"))) thumbRank_ = -1;
    } catch (...) {
        thumbRank_ = -1;
    }
    saveThumbMeta();
    thumbPending_ = !lastRecent_.empty();
    thumbMotionTried_ = false;
    startThumbMean();
    bool hasDelayed = false;
    for (int c = 0; c < ref_->adCh; ++c) hasDelayed = hasDelayed || channelDelayed(*ref_, c);
    if (hasDelayed) split_ = true, lut_ = greyLut_;
    // Grey for a recording whose channels have no colours of this rig (DCIMG, ND2, another software's TIFF
    //); the LUT before back for one of this rig's, unless another was chosen meanwhile.
    if (!ref_->rigColours) {
        if (!lutGreyed_) lutBeforeGrey_ = lut_;
        lut_ = greyLut_, lutGreyed_ = true;
    } else if (lutGreyed_) {
        if (lut_ == greyLut_ && !hasDelayed) lut_ = lutBeforeGrey_;
        lutGreyed_ = false;
    }
    // The ratio's planes: as they were when this recording has them, else the second over the first.
    if (ratioNum_ >= ref_->planes || ratioDen_ >= ref_->planes) ratioNum_ = 1, ratioDen_ = 0;  // (the same path: F / F0)
    if (ratioCh_ >= ref_->adCh) ratioCh_ = 0;
    ratioAuto_ = ratioMode_ == 0;  // R's range from this recording's first ratio image (ΔR/R0 keeps its own)
    // The range: an ND2 / DCIMG (not AD values) 0 .. its top; AD values after one back to their own (else the range stays as set)
    if (ref_->displayMax > 0)
        for (ChannelView& v : views_) v.lo = 0, v.hi = ref_->displayMax;
    else if (rangeCounts_)
        for (ChannelView& v : views_) v.lo = kDisplayLo, v.hi = kDisplayHi;
    rangeCounts_ = ref_->displayMax > 0;
    rangePlane_ = 0;
    fillPlaneRanges();  // Per plane: this recording's planes, then each from its image (Auto once below)
    autoOnce_ = false;  // an Auto once still waiting for the last recording's image
    // neo2p-view: every recording opens with the range of its first image, as Auto once gives it (; the
    // fixed 8192 .. 16384 left most of them dark).
    autoOnce_ = true;
    opticsFor(ref_->cfg.objective);
    loadScan();
    loadMotion();
    loadAlign();
    loadTimes();
    if (rec_ && rec_->T > 1) movieFps_ = recordingRate() > 0 ? std::clamp(float(recordingRate()), 1.f, 240.f) : 10.f;  // the movie's speed: the recording's
    movieFpsAuto_ = movieFps_;
    if (rec_) loadRois();     // set before (_cached)
    if (subMin_) startMin();  // the new recording's minimum (from _cached when there)
    // and per pixel when the display uses it (the export's: when Export TIFF is pressed; a review: every
    // recording opened was read through while the export's box stayed ticked)
    if (subMin_ && subMinPx_) startPxMin();
    t_ = z_ = 0;
    playing_ = false;
    proj_ = 0;
    projReady_ = false;
    projOuts_.clear();
    for (int c = 0; c < kMaxChannels; ++c) views_[c].on = true;
    for (bool& b : planeOn_) b = true;
    for (bool& b : exportPlane_) b = true;  // Frames / Mean / Std / Max stay as chosen (the next recordings alike)
    shownPlanes_.clear();
    markFrameDirty();
}

void ViewerApp::loadTimes() {
    times_.clear();
    if (!rec_ || rec_->T <= 1) return;
    const fs::path dir = rec_->firstFile().parent_path();
    const std::string& name = entries_[size_t(entry_)].name;
    times_ = frameTimes(*rec_, dir / fs::u8path(name + "_Timestamp.csv"));  // the traces' axis, the playback's x1
}

// A DCIMG's frame times read after it opened (on a hard disk: Recording::footersLater): the traces' axis read again
// with them.
void ViewerApp::pollFrameTimes() {
    if (!rec_ || !rec_->takeFrameSeconds()) return;
    // The plots' shared range kept unless it was all of the old axis (not zoomed in), the movie's speed unless typed in
    const bool whole = !times_.empty() && linkX0_ == times_.front() && linkX1_ == times_.back();
    const bool fpsOwn = movieFps_ == movieFpsAuto_;
    // The new axis
    if (entry_ >= 0 && entry_ < int(entries_.size()))
        times_ = frameTimes(*rec_, rec_->firstFile().parent_path() / fs::u8path(entries_[size_t(entry_)].name + "_Timestamp.csv"));
    if (whole && !times_.empty()) linkX0_ = times_.front(), linkX1_ = times_.back();
    if (fpsOwn && rec_->T > 1) movieFps_ = movieFpsAuto_ = recordingRate() > 0 ? std::clamp(float(recordingRate()), 1.f, 240.f) : 10.f;
}

void ViewerApp::opticsFor(const std::string& line) {
    struct Objective {
        std::string model, immersion = "Water";
        double magnification = 0, na = 0;
        std::string label() const { return model + fmt(" %gx ", magnification) + immersion + fmt(" NA %.2f", na); }
    } o;
    std::vector<std::string> f;
    std::stringstream ss(line);
    for (std::string t; std::getline(ss, t, ',');) {
        const size_t a = t.find_first_not_of(' '), b = t.find_last_not_of(' ');
        f.push_back(a == std::string::npos ? std::string() : t.substr(a, b - a + 1));
    }
    if (f.size() >= 4 && std::atof(f[1].c_str()) > 0) {
        Objective r;
        r.model = f[0], r.magnification = std::atof(f[1].c_str()), r.immersion = f[2];
        if (startsWith(f[3], "NA:")) r.na = std::atof(f[3].c_str() + 3);
        o = r;
    }
    const std::string key = o.label();
    if (key == psfFor_) return;
    psfFor_ = key;
    if (o.na > 0) optics_.na = o.na;
    std::string imm = o.immersion;
    for (char& ch : imm) ch = char(std::tolower(static_cast<unsigned char>(ch)));
    optics_.n = imm.find("si") != std::string::npos ? 1.406 : imm.find("oil") != std::string::npos ? 1.515
                : imm.find("glyc") != std::string::npos ? 1.47
                : imm.find("air") != std::string::npos || imm.find("dry") != std::string::npos ? 1.0 : 1.333;
    vol::psfFwhm(optics_, volOpt_.fwhmXyUm, volOpt_.fwhmZUm);
}

void ViewerApp::browse() {
    wchar_t file[MAX_PATH] = L"";
    OPENFILENAMEW ofn = {};
    ofn.lStructSize = sizeof(ofn);
    ofn.lpstrFilter = L"Recordings (Config_*.txt, *.dat, *.tif, *.nd2, *.dcimg)\0Config_*.txt;*.dat;*.tif;*.tiff;*.nd2;*.dcimg\0All files\0*.*\0";
    ofn.lpstrFile = file;
    ofn.nMaxFile = MAX_PATH;
    const std::wstring init = folder_.wstring();
    if (!folder_.empty()) ofn.lpstrInitialDir = init.c_str();
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_NOCHANGEDIR;
    if (GetOpenFileNameW(&ofn)) openPath(fs::path(file));
}

void ViewerApp::setError(const std::string& e) {
    error_ = e;
    errorlog::write("neo2p-view", "ERROR " + e);
}

void ViewerApp::step(int& v, int n, int d) {
    const int w = std::clamp(v + d, 0, n - 1);
    if (w != v) v = w, moved(v);
}

void ViewerApp::moved(const int& v) {
    markFrameDirty();
    if (proj_ && (&v == &t_) != (projAxis_ == 0)) startProjection();
}

void ViewerApp::keys() {
    if (!ref_ || ImGui::GetIO().WantTextInput) return;
    if (ImGui::IsKeyPressed(ImGuiKey_RightArrow)) step(along(), alongCount(), 1);
    if (ImGui::IsKeyPressed(ImGuiKey_LeftArrow)) step(along(), alongCount(), -1);
    if (ref_->T > 1 && ref_->Z > 1) {
        if (ImGui::IsKeyPressed(ImGuiKey_DownArrow)) step(z_, ref_->Z, 1);
        if (ImGui::IsKeyPressed(ImGuiKey_UpArrow)) step(z_, ref_->Z, -1);
    }
    if (ImGui::IsKeyPressed(ImGuiKey_Space, false)) togglePlay();
    if (selRoi_ && ImGui::IsKeyPressed(ImGuiKey_Delete, false)) removeRoi(selRoi_);  // the ROI picked
}

void ViewerApp::play() {
    if (!ref_ || !playing_ || alongCount() < 2) return;
    const double now = ImGui::GetTime();
    const int n = int((now - playAt_) * fps_);
    if (n < 1) return;
    playAt_ = n > 30 ? now : playAt_ + n / double(fps_);  // after a pause (a slow frame) from now
    int& v = along();
    v = (v + n) % alongCount();
    moved(v);
}
}  // namespace viewer
