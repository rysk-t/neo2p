// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The signal extraction window (suite2p in the viewer, opened from 「Signal extraction」
// above Export in a window of its own): run-suite2p's settings, the run (s2p_run.h on the recording as the view reads
// it, s2p_view.h), then the curation of the ROIs found: the mean / max image with the ROIs, a ROI picked by a left-click
// (or in the list), cell / not a cell (G / B or right-click), a ROI added by Alt+left click (an ellipse of the
// size set), one added by hand removed (Delete or X); its traces (F, the neuropil, the spikes) below. Every change is
// written to the plane's files at once (iscell.npy; the classifier's first one kept as iscell_classifier.npy).
#include "finite_bits.h"
#include <windows.h>
#ifdef _WIN32
#include <commdlg.h>
#include <shellapi.h>  // ShellExecuteW (the log's run.txt; macOS: mac/compat/windows.h)
#endif
#ifdef _WIN32
#include <shlobj.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "app_version.h"
#include "gui_dx11.h"
#include "ui_language.h"
#include "ui_section.h"  // Section::bar() / indent(), largeFont: the categories as the main window's sections
#include "problem_field.h"
#include "imgui.h"
#include "imgui_internal.h"
#include "implot.h"
#include "motion_correct.h"
#include "npy.h"
#include "pipeline.h"  // classifierFolders
#include "roi_wand.h"
#include "run_artifacts.h"
#include "run_path.h"
#include "detection_history.h"
#include "suite2p_project.h"
#include "signal_settings.h"
#include "cnn/cell_fit.h"
#include "quick_config.h"
#include "export_file.h"
#include "deepcad_progress_gui.h"
#include "s2p_view.h"
#include "preprocess_preview.h"
#include "preprocess_handoff.h"
#include "session.h"
#include "error_log.h"
#include "s2p_select.h"
#include "s2p_opt.h"
#include "linalg.h"  // topEigen (the scatter plot's principal components)
#include "umap.h"    // the scatter plot's UMAP
#include "job_thread.h"
#include "scan_prompt.h"
#include "extraction_scan_plan.h"
#include "scan_values.h"
#include "scatter_trace.h"
#include "scatter_trace_cache.h"
#include "roi_selection_outline.h"
#include "scatter_view.h"

namespace fs = std::filesystem;
using namespace neo2p::core;

namespace {

constexpr ImVec4 kCellColor{0.20f, 0.78f, 0.66f, 1.f};
constexpr ImVec4 kNotCellColor{0.90f, 0.25f, 0.72f, 1.f};  // magenta: chromatic against gray, distinct from teal

std::string fmt(const char* f, ...) {
    char b[2048];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(b, sizeof(b), f, ap);
    va_end(ap);
    return b;
}
void tip(const std::string& s) {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("%s", s.c_str());
}
void tip(const std::string& en, const std::string& ja) {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_AllowWhenDisabled))
        ImGui::SetTooltip("%s", gui::pickText(gui::japaneseTooltips(), en.c_str(), ja.c_str()));
}
fs::path exeDir() {
    wchar_t b[MAX_PATH] = L"";
    GetModuleFileNameW(nullptr, b, MAX_PATH);
    return fs::path(b).parent_path();
}
// A ROI's colour (hue from its number, as suite2p colours them at random): r, g, b.
void roiRgb(int i, uint8_t& r, uint8_t& g, uint8_t& b) {
    const double h = std::fmod(i * 0.618033988749895, 1.0) * 6, s = 1.0, v = 1.0;  // full saturation, as suite2p's hsv
    const int k = int(h);
    const double f = h - k, p = v * (1 - s), q = v * (1 - s * f), t = v * (1 - s * (1 - f));
    double rr = v, gg = t, bb = p;
    if (k == 1) rr = q, gg = v, bb = p;
    if (k == 2) rr = p, gg = v, bb = t;
    if (k == 3) rr = p, gg = q, bb = v;
    if (k == 4) rr = t, gg = p, bb = v;
    if (k == 5) rr = v, gg = p, bb = q;
    r = uint8_t(rr * 255), g = uint8_t(gg * 255), b = uint8_t(bb * 255);
}
bool chooseFile(std::string& out, const wchar_t* filter) {
    wchar_t file[8192] = L"";
    OPENFILENAMEW ofn = {};
    ofn.lStructSize = sizeof(ofn);
    ofn.lpstrFilter = filter;
    ofn.lpstrFile = file;
    ofn.nMaxFile = DWORD(std::size(file));
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_NOCHANGEDIR;
    if (!GetOpenFileNameW(&ofn)) return false;
    out = fs::path(file).u8string();
    return true;
}
bool chooseFolder(std::string& out) {
    BROWSEINFOW bi = {};
    bi.lpszTitle = L"Folder to save results";
    bi.ulFlags = BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE;
    PIDLIST_ABSOLUTE id = SHBrowseForFolderW(&bi);
    if (!id) return false;
    wchar_t b[MAX_PATH] = L"";
    const bool ok = SHGetPathFromIDListW(id, b) != FALSE;
    CoTaskMemFree(id);
    if (ok) out = fs::path(b).u8string();
    return ok;
}

// The same recordings in the same order, as Windows names files (relative or absolute, any case).
bool sameFiles(const std::vector<fs::path>& a, const std::vector<fs::path>& b) {
    if (a.size() != b.size()) return false;
    const auto canon = [](const fs::path& x) {
        std::error_code ec;
        const fs::path c = fs::weakly_canonical(x, ec);
        return (ec ? x : c).wstring();
    };
    for (size_t i = 0; i < a.size(); ++i) {
        const std::wstring p = canon(a[i]), q = canon(b[i]);
        if (CompareStringOrdinal(p.c_str(), int(p.size()), q.c_str(), int(q.size()), TRUE) != CSTR_EQUAL) return false;
    }
    return true;
}

class ExtractApp {
public:
    explicit ExtractApp(const fs::path& path, const std::vector<fs::path>& more = {}) : path_(path) {
        // A new installation (or a state file from before these keys) starts with all three on.
        const auto& state = gui::state();
        const auto defaultOn = [&](const char* key) {
            const auto i = state.find(key);
            return i == state.end() || !i->is_boolean() || i->get<bool>();
        };
        scatterTraces_ = defaultOn("scatter_traces");
        scatterAutoSelect_ = defaultOn("scatter_auto_select");
        histAutoSelect_ = defaultOn("hist_auto_select");
        scatterTraceImage_ = defaultOn("scatter_trace_image");
        loadTypes();
        // A suite2p project (; suite2p_project.h): its folder, a plane folder of it or a file of one
        // (stat.npy) opened as it is, without its recording: the left panel says what it is (projectPanel), the right
        // curates it as any result, written back into the folder for suite2p.
        if (fs::path root, plane; more.empty() && neo2p::suite2p::findProject(path_, root, &plane)) {
            openProject(root, plane);
            return;
        }
        if (!more.empty()) {  // these recordings joined (the main window's session, ): as ticked here
            std::vector<fs::path> all = {path};
            all.insert(all.end(), more.begin(), more.end());
            container_ = all[0].parent_path();  // their common folder: a session's result goes there
            for (const fs::path& p : all) {
                const fs::path here = container_, dir = p.parent_path();
                fs::path common;
                for (auto i = here.begin(), j = dir.begin(); i != here.end() && j != dir.end() && *i == *j; ++i, ++j) common /= *i;
                container_ = common;
            }
            if (container_.empty()) container_ = all[0].parent_path();  // (on two drives: the first's folder)
            for (const fs::path& p : all) {
                // Its name as a session names it (session.cpp's sessionName): a folder of one Config by the folder, else its own
                std::string name = p.stem().u8string();
                const std::string f = p.filename().u8string();
                if (f.rfind("Config_", 0) == 0) {
                    int configs = 0;
                    std::error_code ec;
                    for (const auto& d : fs::directory_iterator(p.parent_path(), ec)) {
                        const std::string n = d.path().filename().u8string();
                        configs += n.rfind("Config_", 0) == 0 && d.path().extension() == ".txt";
                    }
                    name = configs == 1 ? p.parent_path().filename().u8string() : f.substr(7, f.size() - 11);
                }
                found_.push_back({p, name, 1});
            }
            foundOn_.assign(found_.size(), 1);
            session_ = all;
            openSession();
            return;
        }
        // The recordings joined into one (as suite2p reads a folder). A folder of recordings: all of them,
        // after asking how many folders down when there are any below the first; a recording: it alone, those beside it
        // offered.
        if (!s2pview::isRecording(path_)) {
            container_ = path_;
            found_ = s2pview::findRecordings(container_, kMaxLevels);
            for (const s2pview::Found& f : found_) maxLevel_ = std::max(maxLevel_, f.level);
            if (found_.empty()) openErr_ = "No recording (Config_*.txt and .dat, TIFF, ND2 or DCIMG) found: " + path_.u8string();
            else if (maxLevel_ > 1) {
                askLevels_ = true;
                levels_ = maxLevel_;
                for (const s2pview::Found& f : found_) levels_ = std::min(levels_, f.level);  // the first level with any
            }
            else if (!chooseLevels(1)) {  // not all joinable: the first alone, the reason said under Recordings
                const std::string why = levelsErr_;
                levelsErr_.clear();
                foundOn_.assign(found_.size(), 0);
                foundOn_[0] = 1, session_ = {found_[0].path};
                openSession();
                if (openErr_.empty()) sessionErr_ = "Cannot join all: " + why;
            }
            return;
        }
        fs::path member;
        if (!s2pview::memberPath(path_, member, container_, openErr_)) return;
        found_ = s2pview::findRecordings(container_, 1);
        foundOn_.assign(found_.size(), 0);
        for (size_t i = 0; i < found_.size(); ++i) foundOn_[i] = found_[i].path == member;
        session_ = {member};
        openSession();
    }
    // The levels chosen (n folders down): every recording there, then the session opened.
    // Not joinable: said in the dialog, which stays.
    bool chooseLevels(int n) {
        std::vector<fs::path> next;
        std::vector<char> on(found_.size(), 0);
        for (size_t i = 0; i < found_.size(); ++i)
            if (found_[i].level <= n) on[i] = 1, next.push_back(found_[i].path);
        s2pview::Info check;
        if (next.empty()) return levelsErr_ = "No recordings within this depth", false;
        if (!s2pview::inspectSession(next, check, levelsErr_)) return false;
        askLevels_ = false, levelsErr_.clear();
        foundOn_ = on, session_ = next;
        openSession();
        return true;
    }
    // A folder with recordings below its first level ("a dialog that asks how many levels of folders to read", as suite2p's
    // look_one_level_down): how many folders down to take, before anything is opened.
    void levelsDialog() {
        ImGui::TextUnformatted(container_.u8string().c_str());
        ImGui::Spacing();  // a small gap between the categories
        ImGui::SeparatorText("Levels");
        tip("How many subfolder levels under this folder to join. 1 = directly inside this folder (recording folders, or TIFF / ND2 / DCIMG files right here)",
            "このフォルダの何階層下までの記録をつなぐか。1 はこのフォルダの直下 (記録のフォルダ、または直下の TIFF / ND2 / DCIMG)");
        for (int n = 1; n <= maxLevel_; ++n) {
            int count = 0;
            for (const s2pview::Found& f : found_) count += f.level <= n;
            ImGui::RadioButton(fmt("%d (%d recording%s)", n, count, count == 1 ? "" : "s").c_str(), &levels_, n);
        }
        int chosen = 0;
        for (const s2pview::Found& f : found_) chosen += f.level <= levels_;
        ImGui::BeginDisabled(chosen == 0);
        if (ImGui::Button("Open", ImVec2(160 * scale_, 0))) chooseLevels(levels_);
        ImGui::EndDisabled();
        if (!levelsErr_.empty()) ImGui::TextColored(ImVec4(1, 0.45f, 0.35f, 1), "%s", levelsErr_.c_str());
    }
    // The first opening: the settings from the recording (the first of a session), the results there loaded.
    void openSession() {
        if (!s2pview::inspectSession(session_, info_, openErr_)) return;
        planeOn_.assign(info_.planes.size(), 1);
        for (size_t k = 0; k < info_.planes.size(); ++k) {  // the first channel and its own delayed copy (by name: "Ch0", "Ch0 delayed")
            const auto label = [](const std::string& n) { const size_t d = n.rfind(" · "); return d == std::string::npos ? n : n.substr(d + 4); };
            std::string first;
            for (const s2p::PlaneSpec& p : info_.planes)
                if (p.channel == 0) first = label(p.name);
            const std::string l = label(info_.planes[k].name);
            planeOn_[k] = info_.planes[k].channel == 0 || l == first + " delayed";
        }
        // suite2p's diameter from 10 um (the pixels are seldom square here): y, x in px
        // The RCaMP3 settings ; x binned only where it is sampled ~2x finer
        rcamp3();
        outDir_ = (info_.folder / fs::u8path(info_.outName)).u8string();
        // The classifier beside the exe (or in ~/.neo2p: classifierFile), the first there is: rcamp3_classifier.json (one a
        // user fitted to a manual curation, uses snr), then suite2p's (neo2p_classifier.json, README), then
        // s2p_classifier.json.
        presetClassifier({"rcamp3_classifier.json", "neo2p_classifier.json", "s2p_classifier.json"});
        addUm_ = 10;
        loadPlanes();
    }
    // `plane`: the plane folder the path named (plane1\stat.npy), shown first; empty: the first plane.
    void openProject(const fs::path& root, const fs::path& plane) {
        project_ = true, projectRoot_ = root, container_ = root, projectPlane_ = plane;
        outDir_ = root.u8string();
        info_ = s2pview::Info{};
        info_.name = info_.label = "suite2p project", info_.folder = root.parent_path();
        presetClassifier({"rcamp3_classifier.json", "neo2p_classifier.json", "s2p_classifier.json"});
        addUm_ = 10;
        loadPlanes();
        if (planes_.empty()) openErr_ = projectErr_.empty() ? "No plane of this suite2p folder could be read: " + root.u8string() : projectErr_;
        else if (plane_ >= 0 && pd_.ops.is_object()) ro_.tau = pd_.ops.value("tau", ro_.tau), ro_.fs = pd_.fs;
    }
    // Offscreen-only hook for automated checks of which plane an edit of a suite2p project goes to (as NEO2P_AREA_DEMO;
    // unlike it, this one writes: the label of ROI 0 of the plane shown is turned over, as a click on its box does).
    // NEO2P_PROJECT_DEMO: steps separated by ';', one a frame: "reload" (Read the folder again), "label" (ROI 0).
    void applyProjectDemo() {
        const wchar_t* off = _wgetenv(L"NEO2P_GUI_OFFSCREEN");
        const wchar_t* specW = _wgetenv(L"NEO2P_PROJECT_DEMO");
        if (!project_ || !off || !*off || !specW || !*specW || projectDemoStep_ < 0) return;
        std::vector<std::string> steps;
        const std::string spec = fs::path(specW).u8string();
        for (size_t a = 0; a <= spec.size();) {
            const size_t b = std::min(spec.find(';', a), spec.size());
            steps.push_back(spec.substr(a, b - a));
            a = b + 1;
        }
        if (projectDemoStep_ >= int(steps.size())) return void(projectDemoStep_ = -1);
        if (plane_ < 0 || !labelsValid_) return;  // (the plane not yet shown: the next frame)
        const std::string& step = steps[size_t(projectDemoStep_++)];
        if (step == "reload") loadPlanes(false);
        else if (step == "label" && !pd_.iscell.empty()) setCell(0, pd_.iscell[0] < 0.5);
    }
    std::string progressLabel(const s2p::Progress::Snapshot& p) const {
        if (p.stage != "Motion correction" || p.total <= 0) return p.stage;
        if (!p.done) return p.stage + " (reference image)";
        return p.stage + fmt("  %d / %d  (%d%%)",p.done,p.total,int(100LL*p.done/p.total));
    }
    void jobProgress(float width) const {
        const auto p = prog_.snapshot();
        const float f = p.total > 0 && p.done > 0 ? float(p.done) / float(p.total) : -float(ImGui::GetTime());
        ImGui::ProgressBar(f, ImVec2(width, 0), progressLabel(p).c_str());
    }
    // The left panel of a suite2p project: what is open, what an edit writes, and the two things done to the whole
    // plane here (tau estimated, spks made again). Nothing is detected or extracted in this folder.
    void projectPanel() {
        const float h = ImGui::GetFrameHeight();
        const float atRight = ImGui::GetWindowContentRegionMax().x - gui::ScreenshotButton::width(h) - gui::versionLabelSpace();
        ImGui::TextUnformatted("suite2p project");
        tip(projectRoot_.u8string());
        ImGui::SameLine(atRight);
        gui::versionLabel();
        ImGui::SameLine();
        shot_.draw("neo2p-extract", h, [this](const std::string& file, const std::string& err) {
            errorlog::write("neo2p-view", err.empty() ? "screenshot: " + file : "ERROR screenshot: " + err);
        });
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(projectRoot_.u8string().c_str());
        if (plane_ >= 0 && neo2p::suite2p::imported(pd_.ops)) {
            const std::string version = pd_.ops[neo2p::suite2p::kMark].value("version", std::string());
            ImGui::TextDisabled("suite2p %s: %d x %d px, %d frames, %.3f frames/s, %zu plane%s", version.empty() ? "(version unknown)" : version.c_str(), pd_.W,
                                pd_.H, pd_.T, pd_.fs, planes_.size(), planes_.size() == 1 ? "" : "s");
        }
        ImGui::Spacing();
        ImGui::TextDisabled("%s", gui::scanText(
            "Opened as suite2p wrote it. What is changed on the right (cell labels, ROIs taken out, put back or added, tau) is written into this "
            "folder in suite2p's formats, so that suite2p opens it again. suite2p's first files are kept in suite2p_original in each plane folder; "
            "ops.npy is never changed. Nothing is detected here: open the recording to run neo2p on it.",
            "suite2p が書いたままの状態で開いています。右で変えた内容 (細胞ラベル、ROI の削除・復元・追加、tau) は、このフォルダに suite2p の形式で"
            "書き戻すので、suite2p でそのまま開けます。suite2p が最初に書いたファイルは各 plane フォルダの suite2p_original に残し、ops.npy は"
            "書き換えません。ここでは検出は行いません: neo2p で検出するには元の記録を開いてください。"));
        if (movieFor_ != plane_) {
            std::error_code ec;
            movieFor_ = plane_;
            projectMovie_ = plane_ >= 0 && fs::exists(neo2p::ioPath(planes_[size_t(plane_)] / "data.bin", 48), ec);
        }
        if (plane_ >= 0 && !projectMovie_)
            ImGui::TextColored(ImVec4(1, 0.7f, 0.35f, 1), "%s", gui::scanText(
                "No data.bin (suite2p's registered movie) in this plane: ROIs cannot be added (labels and removal work).",
                "この plane に data.bin (suite2p の位置合わせ済み動画) がないため、ROI の追加はできません (ラベルと削除はできます)。"));
        ImGui::PopTextWrapPos();
        ImGui::Spacing();
        ImGui::Separator();
        ImGui::Spacing();
        if (!job_.joinable()) {
            ImGui::SetNextItemWidth(120 * scale_);
            ImGui::InputDouble("tau [s]", &ro_.tau, 0, 0, "%.2f");
            tip("tau: indicator decay time constant [s], for the OASIS deconvolution below (GCaMP6f 0.7, 6m 1.0, 6s 1.25-1.5, jRGECO/RCaMP ~1).",
                "tau: 指示薬の減衰の時定数。下の OASIS のやり直しに使う (GCaMP6f 0.7、6m 1.0、6s 1.25-1.5、jRGECO / RCaMP は 1 前後)");
            ro_.tau = std::clamp(ro_.tau, 0.01, 100.0);
            ImGui::SameLine();
            ImGui::BeginDisabled(plane_ < 0);
            if (ImGui::SmallButton("Estimate##tau")) estimateTauNow(false);
            ImGui::EndDisabled();
            ImGui::BeginDisabled(plane_ < 0 || select_.chosen.empty());
            if (ImGui::SmallButton("Estimate from selected ROIs##tau")) estimateTauNow(true);
            ImGui::EndDisabled();
            if (!tauText_.empty()) {
                ImGui::PushTextWrapPos(0.0f);
                ImGui::TextDisabled("%s", tauText_.c_str());
                ImGui::PopTextWrapPos();
            }
            ImGui::BeginDisabled(planes_.empty());
            if (ImGui::Button(fmt("Re-deconvolve (tau %.2f s)", ro_.tau).c_str(), ImVec2(-1, 0))) redeconvolveAll();
            ImGui::EndDisabled();
            tip("Recompute spks.npy of every plane with this tau (suite2p's first spks.npy is kept in suite2p_original)",
                "すべての plane の spks.npy を、この tau で作り直す (suite2p の最初の spks.npy は suite2p_original に残る)");
            if (ImGui::Button(gui::scanText("Read the folder again", "フォルダを読み直す"), ImVec2(-1, 0))) loadPlanes(false);
            tip("Read suite2p's files again (after suite2p itself changed them: its ROIs merged, detection run again)",
                "suite2p のファイルを読み直す (suite2p 側で ROI の結合や再検出をしたあと)");
        } else {
            jobProgress(-70 * scale_);
            ImGui::SameLine();
            if (ImGui::Button("Cancel", ImVec2(-1, 0))) cancel_ = true;
        }
        for (const std::string* e : {&projectErr_, &jobErr_})
            if (!e->empty()) {
                ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1, 0.45f, 0.35f, 1));
                ImGui::TextWrapped("%s", e->c_str());
                ImGui::PopStyleColor();
            }
        if (!projectReport_.empty()) ImGui::TextWrapped("%s", projectReport_.c_str());
        drawLog();
    }
    // The recordings ticked changed: the session again (its frames, name and output); the plane choice kept when the
    // planes are the same. Not joinable: said, the last good one kept for Run.
    void sessionChanged() {
        std::vector<fs::path> next;
        for (size_t i = 0; i < found_.size(); ++i)
            if (foundOn_[i]) next.push_back(found_[i].path);
        if (next.empty()) return void(sessionErr_ = "Select at least one recording");
        s2pview::Info info;
        std::string err;
        if (!s2pview::inspectSession(next, info, err)) return void(sessionErr_ = err);
        sessionErr_.clear();
        prepPath_.clear(); prepSummary_.clear(); prepErr_.clear(); prepInput_.clear(); handoff_.clear(), handoffAt_ = -10;
        if (session_ != next) ro_.detectArea = {}, areaDraft_.clear();  // (an area is its recordings' own)
        session_ = next;
        s2pview::keepOnlyMembers(session_);  // the others' files let go
        const bool samePlanes = info.planes.size() == info_.planes.size();
        const s2pview::Info old = info_;
        info_ = info, src_.reset();  // the frames read for an added ROI: these recordings' from now on
        previewN_ = 0;                // (the planes shown were of the session before)
        squareForInfo(old);
        if (!samePlanes) planeOn_.assign(info_.planes.size(), 1);
        outDir_ = (info_.folder / fs::u8path(info_.outName)).u8string();
        loadPlanes(false);
        try {  // the left panel as it was left 
            const nlohmann::json& s = gui::state();
            leftW_ = std::clamp(s.value("left_width", leftW_), kLeftMin, kLeftMax), leftHidden_ = s.value("left_hidden", false);
        } catch (const std::exception&) {
        }
    }
    ~ExtractApp() {
        stopMovie();
        stopMeasures();
        {
            nlohmann::json& s = gui::state();
            s["left_width"] = leftW_, s["left_hidden"] = leftHidden_;
            s["scatter_traces"] = scatterTraces_;
            s["scatter_auto_select"] = scatterAutoSelect_;
            s["hist_auto_select"] = histAutoSelect_;
            s["scatter_trace_image"] = scatterTraceImage_;
        }
        if(scanPlan_){scanPlan_->cancel=true;if(scanPlan_->thread.joinable())scanPlan_->thread.join();}
        cancel_ = true;
        if (job_.joinable()) job_.join();
    }

    void frame(float scale) {
        scale_ = scale;
        pollJob();
        applyAreaDemo();
        applyProjectDemo();
        traceCache_.beginFrame();
        struct EndTraceFrame {
            scatter_trace::DisplayCache& cache;
            ~EndTraceFrame() { cache.endFrame(); }
        } endTraceFrame{traceCache_};
        ImGuiViewport* vp = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(vp->WorkPos);
        ImGui::SetNextWindowSize(vp->WorkSize);
        ImGui::Begin("extract", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                                           ImGuiWindowFlags_NoBringToFrontOnFocus);  // (the floating scatter plot stays over it; 2026-11-30)
        if (askLevels_) {
            levelsDialog();
            ImGui::End();
            return;
        }
        if (!openErr_.empty()) {
            ImGui::TextColored(ImVec4(1, 0.45f, 0.35f, 1), "%s", openErr_.c_str());
            ImGui::End();
            return;
        }
        // The left panel: its width dragged at the bar on its right, hidden and shown again by the bar's
        // button (or a double click on the bar)
        if (!leftHidden_) {
            ImGui::BeginChild("left", ImVec2(leftW_ * scale, 0), ImGuiChildFlags_None);
            if (project_) projectPanel();
            else settings();
            ImGui::EndChild();
            ImGui::SameLine(0, 0);
        }
        leftBar(scale);
        ImGui::SameLine(0, 0);
        ImGui::BeginChild("curation", ImVec2(0, 0), ImGuiChildFlags_None);
        curation();
        ImGui::EndChild();
        if(scanPrompt_.draw()){
            scanSettings_.reloadAuto();++scanPlanRevision_;
            scanPrompt_.clear();
            // The new choice changes the values. Display its completed
            // calibration before the user starts registration/extraction.
            scanReviewChoice_=true;
        }
        ImGui::End();
        quickConfigWindow();
        areaWindow();
    }

private:
    static constexpr float kLeftMin = 240, kLeftMax = 900;  // (px at scale 1)
    float leftW_ = 380;
    bool leftHidden_ = false;
    // The bar between the left panel and the rest: a button on top hides or shows the panel, the rest drags its width
    void leftBar(float scale) {
        const float w = 12 * scale, h = ImGui::GetContentRegionAvail().y;
        ImGui::BeginGroup();
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(0, 2 * scale));
        if (ImGui::Button(leftHidden_ ? ">##leftbar" : "<##leftbar", ImVec2(w, 0))) leftHidden_ = !leftHidden_;
        ImGui::PopStyleVar();
        tip(leftHidden_ ? "Show the settings panel" : "Hide the settings panel (drag the bar below to change its width)",
            leftHidden_ ? "設定のパネルを出す" : "設定のパネルを隠す (下の帯をドラッグすると幅が変わる)");
        const float rest = std::max(1.f, h - ImGui::GetItemRectSize().y - ImGui::GetStyle().ItemSpacing.y);
        ImGui::InvisibleButton("##leftsplit", ImVec2(w, rest));
        const bool hot = ImGui::IsItemHovered() || ImGui::IsItemActive();
        if (hot) ImGui::SetMouseCursor(leftHidden_ ? ImGuiMouseCursor_Hand : ImGuiMouseCursor_ResizeEW);
        if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) leftHidden_ = !leftHidden_;
        else if (!leftHidden_ && ImGui::IsItemActive() && ImGui::GetIO().MouseDelta.x != 0)
            leftW_ = std::clamp(leftW_ + ImGui::GetIO().MouseDelta.x / scale, kLeftMin, kLeftMax);
        const ImVec2 a = ImGui::GetItemRectMin(), b = ImGui::GetItemRectMax();
        const float x = (a.x + b.x) / 2;
        ImGui::GetWindowDrawList()->AddLine(ImVec2(x, a.y), ImVec2(x, b.y), ImGui::GetColorU32(hot ? ImGuiCol_SeparatorActive : ImGuiCol_Separator),
                                            (hot ? 3.f : 1.f) * scale);
        ImGui::EndGroup();
    }
    // A category of the settings, foldable: folded each time the window opens ;
    // `mustOpen` opens it (a problem in it to be seen: no frame rate, a failed scan plan).
    // The header in the theme's accent, as the main window's sections (grey was hard to see), at full
    // strength and foldable while the settings are disabled (a run going, a past run viewed), as only the view changes.
    // An open category's contents as the main window's sections (gui::Section; as the preview window):
    // indented past a bar of the accent at their left, from under the header to the end of the contents. The bar is
    // drawn by the next category() or by categoryEnd() after the last one. `shade` darkens the header (the Log's).
    struct CategoryBar {
        ImGuiWindow* window = nullptr;  // the category open (nullptr: none)
        int frame = -1;
        ImVec2 top;
        ImU32 col = 0;
    };
    static CategoryBar& categoryBar() { static CategoryBar b; return b; }
    static void categoryEnd() {
        CategoryBar& b = categoryBar();
        if (!b.window) return;
        const bool same = b.window == ImGui::GetCurrentWindow() && b.frame == ImGui::GetFrameCount();
        b.window = nullptr;
        if (!same) return;
        ImGui::Unindent(gui::Section::indent());
        const float half = ImGui::GetStyle().ItemSpacing.y * 0.5f;
        const float bottom = ImGui::GetCursorScreenPos().y - half;
        ImGui::GetWindowDrawList()->AddRectFilled(ImVec2(b.top.x, b.top.y - half), ImVec2(b.top.x + gui::Section::bar(), bottom), b.col);
    }
    static bool category(const char* label, bool mustOpen = false, float shade = 1.0f) {
        categoryEnd();
        ImGui::SetNextItemOpen(false, ImGuiCond_Once);
        if (mustOpen) ImGui::SetNextItemOpen(true, ImGuiCond_Always);
        const ImGuiContext& g = *ImGui::GetCurrentContext();
        const ImGuiStyle& st = ImGui::GetStyle();
        const ImVec4 tint = st.Colors[ImGuiCol_CheckMark];
        const auto mix = [&](float t) {  // the theme's header toward the accent, darkened for the label (as gui::Section)
            const ImVec4 b = st.Colors[ImGuiCol_Header];
            const float dim = 0.65f * shade;
            return ImVec4((b.x + (tint.x - b.x) * t) * dim, (b.y + (tint.y - b.y) * t) * dim, (b.z + (tint.z - b.z) * t) * dim, 1.0f);
        };
        ImGui::PushStyleVar(ImGuiStyleVar_Alpha, g.DisabledStackSize > 0 ? g.DisabledAlphaBackup : st.Alpha);
        ImGui::PushStyleColor(ImGuiCol_Header, mix(0.45f));
        ImGui::PushStyleColor(ImGuiCol_HeaderHovered, mix(0.65f));
        ImGui::PushStyleColor(ImGuiCol_HeaderActive, mix(0.80f));
        ImGui::PushItemFlag(ImGuiItemFlags_Disabled, false);
        // The label bold at the text's size, as gui::Section's
        ImFont* bold = gui::largeFont();
        float keep = 1.0f;
        if (bold) {
            keep = bold->Scale;
            const ImFont* cur = ImGui::GetFont();
            if (bold->FontSize > 0 && cur) bold->Scale = cur->FontSize * cur->Scale / bold->FontSize;
            ImGui::PushFont(bold);
        }
        const bool open = ImGui::CollapsingHeader((std::string(label) + "###category_" + label).c_str());
        if (bold) {
            ImGui::PopFont();
            bold->Scale = keep;
        }
        ImGui::PopItemFlag();
        ImGui::PopStyleColor(3);
        ImGui::PopStyleVar();
        if (open) {
            CategoryBar& b = categoryBar();
            b.window = ImGui::GetCurrentWindow(), b.frame = ImGui::GetFrameCount();
            b.top = ImGui::GetCursorScreenPos();
            // the accent as gui::Section's bar (0.85), not dimmed with the settings
            b.col = ImGui::ColorConvertFloat4ToU32(ImVec4(tint.x, tint.y, tint.z, shade < 1 ? 0.85f * shade : 0.85f));
            ImGui::Indent(gui::Section::indent());
        }
        return open;
    }
    void recordings() {
        if (found_.size() < 2 || foundOn_.size() != found_.size()) return;
        if (!category("Recordings", !sessionErr_.empty())) return;  // (open when the joining failed: its reason below)
        tip("Join checked recordings along time and extract them as one recording (same as suite2p reading a folder: one motion-correction reference across all frames, one ROI set, and filelist / frames_per_file in ops.json).\n"
            "Only recordings with matching dimensions, paths, and channels (and frame rates within 1%) can be joined. Output goes to " +
                container_.u8string() + " as neo2p_<first>+<rest>_<8hex>\n"
            "(reuses any existing folder from joining the same recordings in the same order).",
            "チェックした記録を時間方向につないで 1 つの記録として抽出する (suite2p がフォルダを読むときと同じ: 揺れ補正は全部のフレームを 1 つの\n"
            "基準に、ROI は全部で 1 組、ops.json の filelist と frames_per_file に各記録とそのフレーム数)。大きさ・パス・チャンネルが同じで、\n"
            "フレームレートの差が 1 % 以内のものだけつなげる。結果は " + container_.u8string() + " の neo2p_<最初>+<残りの数>_<8 桁>\n"
            "(同じ記録を同じ順でつないだ結果がすでにあれば、その名前のまま)");
        recordingChecks("recs", 8);
    }
    // The recordings to join, checked (the Recordings category and Quick config); a change makes the session again.
    // True when the selection changed.
    bool recordingChecks(const char* id, float rows) {
        const float row = ImGui::GetFrameHeightWithSpacing();
        bool changed = false;
        if (ImGui::SmallButton(fmt("Select all##%s", id).c_str()))
            for (char& on : foundOn_) changed = changed || !on, on = 1;
        tip("Check all recordings in the list (if the combination cannot be joined, the reason is shown below)",
            "一覧の記録を全部チェックする (つなげない組み合わせなら、下に理由を出す)");
        ImGui::BeginChild(fmt("##%s", id).c_str(), ImVec2(0, std::min(float(found_.size()), rows) * row + 2 * ImGui::GetStyle().WindowPadding.y), ImGuiChildFlags_Borders);
        for (size_t i = 0; i < found_.size(); ++i) {
            std::error_code ec;
            const fs::path rel = fs::relative(found_[i].path.parent_path(), container_, ec);
            const std::string where = found_[i].level > 1 && !ec ? rel.u8string() + " / " : std::string();
            bool on = foundOn_[i] != 0;
            if (ImGui::Checkbox(fmt("%s%s##%s%zu", where.c_str(), found_[i].name.c_str(), id, i).c_str(), &on)) foundOn_[i] = on, changed = true;
            tip(found_[i].path.u8string());
        }
        ImGui::EndChild();
        if (changed) sessionChanged();
        if (session_.size() > 1 && !info_.framesPerFile.empty()) ImGui::TextDisabled("%zu recordings, %d frames", session_.size(), info_.T);
        if (!sessionErr_.empty()) {  // wrapped: the reason is at its end
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1, 0.45f, 0.35f, 1));
            ImGui::TextWrapped("%s", sessionErr_.c_str());
            ImGui::PopStyleColor();
        }
        return changed;
    }
    bool historyViewing() const { return !selectedHistory_.empty(); }
    fs::path resultRoot() const { return neo2p::ioPath(historyViewing()?selectedHistory_:fs::u8path(outDir_),96); }
    nlohmann::json registrationSettings() const {
        return {{"mode",mc_.mode},{"nonrigid",mc_.nonrigid},{"block",mc_.block},{"blockUm",mc_.blockUm},
            {"interpolation",mc_.interpolation?int(*mc_.interpolation):-1}};
    }
    nlohmann::json currentSettings(bool preset=false) {
        auto o=ro_;o.classifier=classifier_;
        if(!presetFilters_ && scanPlanReady())o.preprocessing.filters=scanPlan_->plan.options.filters;
        if(o.preprocessing.filters.active())o.denoise=false;
        auto j=neo2p::signalSettings(o,o.nbinned,xbin_);
        j["registration"]=registrationSettings();j["xSquare"]=xSquare_;
        j["keepBinned"]=ro_.keepBinned;j["writeBin"]=ro_.writeBin;
        if(!preset){
            j["fs"]=ro_.fs;j["planes"]=planeOn_;j["preprocess_path"]=prepPath_;
            j["preset_filters"]=presetFilters_;j["registration"]["file"]=mc_.file;
        }
        if(preset){std::vector<fs::path> roots={fs::u8path(outDir_)};for(const auto& p:session_)roots.push_back(p.parent_path());
            j=neo2p::portableSignalSettings(j,info_.scaleKnown,umX(),umY(),roots,neo2p::classifierFolders(exeDir()));}
        return j;
    }
    bool applySettings(const nlohmann::json& saved,bool preset=false) {
        try {
            auto o=ro_;o.classifier=classifier_;auto mc=mc_;int xb=saved.at("xbin");
            if(preset&&saved.value("xSquare",false))xb=info_.scaleKnown?squareXbin():1;
            auto j=preset?neo2p::presetGeometry(saved,info_.scaleKnown,info_.umPerPxX*std::abs(xb),umY()):saved;
            j["xbin"]=xb;neo2p::readSignalSettings(j,o,xb);
            if(!preset&&!saved.contains("detectArea"))o.detectArea={};  // (a run from before the area: the whole image)
            if(j.contains("registration")){
                const auto& m=j.at("registration");mc.mode=m.at("mode");mc.nonrigid=m.at("nonrigid");
                mc.block=m.at("block");mc.blockUm=m.at("blockUm");
                int i=m.value("interpolation",-1);if(i<0)mc.interpolation.reset();else mc.interpolation=motion::Interpolation(i);
                if(mc.mode<0||mc.mode>s2pview::Motion::kCache||mc.block<1)throw std::runtime_error("Invalid registration settings");
                mc.file=preset?std::string():m.value("file",std::string());mc.resolvedTable.reset();
            }
            bool square=j.value("xSquare",false);
            if(preset&&square)xb=squareXbin();
            o.keepBinned=j.value("keepBinned",o.keepBinned);o.writeBin=j.value("writeBin",o.writeBin);
            if(!preset){
                o.fs=j.value("fs",o.fs);
                if(j.contains("planes")){
                    auto planes=j.at("planes").get<std::vector<char>>();
                    if(planes.size()==planeOn_.size())planeOn_=std::move(planes);
                }
            }
            if (ro_.detect.method == o.detect.method && neo2p::detectorClassifier(o.classifier) &&
                !neo2p::detectorClassifier(classifier_) && !(o.classifier == neo2p::kCnnClassifier && classifier_.empty()))
                classifierBeforeSoma_ = classifier_;
            else rememberClassifier(o.detect.method);
            if (!j.contains("classifier") && o.detect.method == neo2p::DetectMethod::NeoSomaCnn &&
                ro_.detect.method != o.detect.method) o.classifier.clear();
            o.classifier = neo2p::compatibleClassifier(o.detect.method, o.classifier, classifierBeforeSoma_);
            ro_=o;mc_=mc;xbin_=xb;xSquare_=square;classifier_=o.classifier;
            presetFilters_=preset||j.value("preset_filters",true);
            if(preset){prepPath_.clear();prepSummary_.clear();prepInput_.clear();prepErr_.clear();}
            else {prepPath_=j.value("preprocess_path",std::string());prepInput_=prepPath_;prepSummary_=prepPath_.empty()?"":"Recorded preprocess settings";}
            forgetX();syncXBase();
            if(preset) {
                const bool physical=saved.contains("geometry")&&saved.at("geometry").value("units",std::string())=="um";
                presetNote_=physical&&info_.scaleKnown?"Preset geometry converted from micrometres.":"Preset geometry uses pixels: physical scale is unavailable; check diameter and margins.";
            }
            // The scan plan not made again (Run waited ~15 s after Quick config): it depends on the
            // recordings, the preprocess settings file (prepPath_, in its key) and Auto alone, none of which a preset sets.
            return true;
        }catch(const std::exception& e){historyNote_=e.what();return false;}
    }
    void newRun(bool useSettings) {
        overwriteRun_.clear();overwriteLabel_.clear();
        const auto chosen=currentSettings();
        selectedHistory_.clear();selectedEntry_=nlohmann::json();
        if(useSettings)applySettings(chosen);else if(!draftSettings_.is_null())applySettings(draftSettings_);
        draftSettings_=nlohmann::json();previewN_=0;loadPlanes(false);
    }
    void selectHistory(const neo2p::DetectionHistory& h) {
        quickOpen_=false;
        nlohmann::json settings=h.entry.value("settings",nlohmann::json());
        if(settings.is_null()){historyNote_="This older entry has no editable settings snapshot. Its recorded ops are shown below.";}
        const auto previous=currentSettings();
        if(!settings.is_null()&&!applySettings(settings))return;
        if(!settings.is_null())historyNote_.clear();
        if(!historyViewing())draftSettings_=previous;
        selectedHistory_=h.dir;selectedEntry_=h.entry;
        if(h.entry.contains("planes")&&!h.entry.at("planes").empty()){
            const auto& ops=h.entry.at("planes").front().at("ops");ro_.fs=ops.value("fs",ro_.fs);
            planeOn_.assign(info_.planes.size(),0);
            for(const auto& p:h.entry.at("planes")){const int k=p.at("plane");if(k>=0&&k<int(planeOn_.size()))planeOn_[size_t(k)]=1;}
        }
        previewN_=0;loadPlanes(false);
    }
    // A past run's settings are read-only: a click on them asks whether to copy them to a new
    // run (as Use these settings) and edit them there; the past run, its results and files, stay as they are.
    void editPastRun(float top, float bottom) {
        if (historyViewing() && !job_.joinable() && selectedEntry_.contains("settings") && ImGui::IsMouseClicked(ImGuiMouseButton_Left) &&
            ImGui::IsWindowHovered() && bottom > top) {
            const ImVec2 w = ImGui::GetWindowPos(), lo = ImGui::GetWindowContentRegionMin(), hi = ImGui::GetWindowContentRegionMax();
            if (ImGui::IsMouseHoveringRect(ImVec2(w.x + lo.x, top), ImVec2(w.x + hi.x, bottom), false)) ImGui::OpenPopup("Edit as a new run?");
        }
        if (ImGui::BeginPopupModal("Edit as a new run?", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::TextUnformatted(gui::scanText("This is a past run: its settings cannot be changed.\n"
                                                 "Copy them to a new run and edit them there?\n"
                                                 "The past run, its results and files, stay as they are.",
                                                 "これは過去の run で、設定は変えられません。\n"
                                                 "この設定を新しい run にコピーして、そこで編集しますか?\n"
                                                 "過去の run とその結果・ファイルはそのまま残ります。"));
            if (ImGui::Button(gui::scanText("Copy to a new run", "新しい run にコピー"))) newRun(true), ImGui::CloseCurrentPopup();
            ImGui::SameLine();
            if (ImGui::Button(gui::scanText("Overwrite this run", "この run を上書き"))) {
                const fs::path target = selectedHistory_;
                std::string label;
                for (const auto& h : histories_)
                    if (h.dir == target) label = h.label;
                newRun(true);
                overwriteRun_ = target, overwriteLabel_ = label;
                ImGui::CloseCurrentPopup();
            }
            tip("Edit these settings; when the next Run succeeds, this past run (its saved results) is deleted and the new run takes its place.",
                "この設定を編集し、次の Run が成功したら、この過去の run (保存した結果) を消して新しい run に置き換える");
            ImGui::SameLine();
            if (ImGui::Button(gui::scanText("Cancel", "キャンセル"))) ImGui::CloseCurrentPopup();
            ImGui::EndPopup();
        }
    }
    // A past run's results are read-only: an edit of them (a label, a type, a ROI added or deleted) asks whether to restore
    // it and edit it there (the dialog: historyControls). True: a past run is shown, so the edit is not made.
    bool pastRunAsked() {
        if (!historyViewing()) return false;
        if (!job_.joinable() && selectedEntry_.value("results_complete", false)) askRestore_ = true;
        return true;
    }
    // The past run shown made the current result (what was there is kept as before-restore), the same plane shown and the
    // same ROIs selected as before, so that the edit asked for can be made at once.
    void restorePastRun() {
        historyNote_.clear();
        std::string report;
        if (neo2p::restoreDetectionHistory(fs::u8path(outDir_), selectedHistory_, report, historyNote_)) {
            const std::string plane = plane_ >= 0 && plane_ < int(planes_.size()) ? planes_[size_t(plane_)].filename().u8string() : std::string();
            const auto chosen = select_;
            const size_t rois = pd_.stat.size();
            src_.reset(); newRun(true); log_ = report; clearRunLog(); logOpenOnce_ = true;
            for (int k = 0; k < int(planes_.size()); ++k)
                if (planes_[size_t(k)].filename().u8string() == plane) {
                    if (k != plane_) openPlane(k);
                    if (pd_.stat.size() == rois) select_ = chosen, scrollTo_ = select_.active;
                }
        }
        ++resultRevision_;
        historyDirty_ = true;
    }
    void historyControls() {
        if(historyOutput_!=outDir_){historyDirty_=true;historyOutput_=outDir_;overwriteRun_.clear();overwriteLabel_.clear();}  // (another output: its runs)
        if(historyDirty_&&!job_.joinable()){
            std::string note;histories_=neo2p::detectionHistory(fs::u8path(outDir_),note);
            if(!note.empty())historyNote_=note;historyDirty_=false;
        }
        ImGui::BeginDisabled(job_.joinable());
        const char* label="New run";
        for(const auto& h:histories_)if(h.dir==selectedHistory_)label=h.label.c_str();
        ImGui::SetNextItemWidth(-1);
        if(ImGui::BeginCombo("##run_history",label)){
            if(ImGui::Selectable("New run",!historyViewing())&&historyViewing())newRun(false);
            for(const auto& h:histories_){
                ImGui::PushID(h.dir.u8string().c_str());
                if(ImGui::Selectable(h.label.c_str(),h.dir==selectedHistory_))selectHistory(h);
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
        ImGui::BeginDisabled(historyViewing());
        const ImVec4 accent = ImGui::GetStyleColorVec4(ImGuiCol_CheckMark);
        const bool quickEnabled=!historyViewing()&&!job_.joinable();
        if(quickEnabled){
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(accent.x, accent.y, accent.z, .55f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(accent.x, accent.y, accent.z, .8f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(accent.x, accent.y, accent.z, 1.f));
        }
        if(ImGui::Button("Quick config...", ImVec2(-1, ImGui::GetFrameHeight()*1.15f)))openQuickConfig();
        if(quickEnabled)ImGui::PopStyleColor(3);
        ImGui::EndDisabled();
        uintmax_t bytes=0;for(const auto& h:histories_)bytes+=h.bytes;
        ImGui::TextDisabled("History: %zu runs, %.2f MiB",histories_.size(),double(bytes)/1048576.);
        ImGui::SameLine();if(ImGui::SmallButton("Refresh##history"))historyDirty_=true;
        if(historyViewing()){
            ImGui::TextUnformatted("Read-only result");
            tip("Settings: click them below to copy them to a new run and edit them there (or press Use these settings).\n"
                "Results: change a label or add or delete a ROI, and a dialog offers to restore this run and edit it (or press Restore this result).",
                "設定: 下の設定をクリックすると、新しい run にコピーしてそこで編集できます (Use these settings と同じ)\n"
                "結果: ラベルの変更や ROI の追加・削除をしようとすると、この run を復元して編集するか確認します (Restore this result と同じ)");
            ImGui::BeginDisabled(!selectedEntry_.contains("settings"));
            if(ImGui::Button("Use these settings"))newRun(true);
            ImGui::EndDisabled();
            if(historyViewing()){
                ImGui::BeginDisabled(!selectedEntry_.value("results_complete",false));
                if(ImGui::Button("Restore this result")){restoreToEdit_=false;ImGui::OpenPopup("Restore result?");}
                ImGui::EndDisabled();
                ImGui::SameLine();if(ImGui::Button("Delete run..."))ImGui::OpenPopup("Delete run?");
            }
        }
        if(askRestore_){
            askRestore_=false;
            if(historyViewing()&&!job_.joinable()){restoreToEdit_=true;ImGui::OpenPopup("Restore result?");}
        }
        if(ImGui::BeginPopupModal("Restore result?",nullptr,ImGuiWindowFlags_AlwaysAutoResize)){
            if(restoreToEdit_){
                ImGui::TextUnformatted(gui::scanText("This is a past run: its results cannot be changed here.\nRestore it as the current result and edit it there?",
                    "これは過去の run で、ここでは結果を変えられません。\nこの結果を現在の結果に復元して、そこで編集しますか?"));
                ImGui::Separator();
            }
            std::string targets;for(const auto& p:selectedEntry_.at("planes")){if(!targets.empty())targets+=", ";targets+="plane"+std::to_string(p.at("plane").get<int>());}
            ImGui::Text("Restore only: %s",targets.c_str());
            ImGui::TextUnformatted("Save these planes' current results (including curation), then restore?\nOther planes and movie files stay in the current output.");
            const auto warning=neo2p::restoreMovieWarning(fs::u8path(outDir_),selectedEntry_);
            if(!warning.empty())ImGui::TextWrapped("%s",warning.c_str());
            if(ImGui::Button("Restore")){
                restorePastRun();ImGui::CloseCurrentPopup();
            }
            ImGui::SameLine();if(ImGui::Button("Cancel"))ImGui::CloseCurrentPopup();ImGui::EndPopup();
        }
        if(ImGui::BeginPopupModal("Delete run?",nullptr,ImGuiWindowFlags_AlwaysAutoResize)){
            ImGui::TextUnformatted("Permanently delete this history entry and its saved results?");
            if(ImGui::Button("Delete")){
                if(neo2p::deleteDetectionHistory(fs::u8path(outDir_),selectedHistory_,historyNote_))newRun(false);
                ++resultRevision_;
                historyDirty_=true;ImGui::CloseCurrentPopup();
            }
            ImGui::SameLine();if(ImGui::Button("Cancel"))ImGui::CloseCurrentPopup();ImGui::EndPopup();
        }
        if(!overwriteRun_.empty()&&!historyViewing()){
            ImGui::TextWrapped("%s",(std::string(gui::scanText("Run replaces the past run: ","Run で過去の run を置き換えます: "))+overwriteLabel_).c_str());
            if(ImGui::SmallButton(gui::scanText("Keep it (run as a new run)##overwrite","残す (新しい run として実行)##overwrite")))overwriteRun_.clear(),overwriteLabel_.clear();
        }
        ImGui::EndDisabled();
        if(!historyNote_.empty())ImGui::TextWrapped("%s",historyNote_.c_str());
        if(historyViewing()&&ImGui::TreeNode("Recorded settings / ops")){
            ImGui::TextWrapped("%s",selectedEntry_.dump(2).c_str());ImGui::TreePop();
        }
        ImGui::Separator();
    }
    void presetControls() {
        const auto directory=errorlog::directory()/"presets";
        if(presetsDirty_){
            presets_.clear();std::vector<fs::path> names;std::string err;
            if(neo2p::runChildren(directory,names,err)){for(const auto& p:names)if(p.extension()==".json")presets_.push_back(directory/p);}
            else if(!err.empty())presetNote_=err;
            std::sort(presets_.begin(),presets_.end());presetsDirty_=false;
        }
        for(const auto& file:presets_){
            const auto name=file.stem().u8string();ImGui::PushID(name.c_str());
            if(ImGui::SmallButton(name.c_str())){
                nlohmann::json j;if(neo2p::readSignalPreset(file,j,presetNote_)&&!applySettings(j,true))presetNote_=historyNote_;
            }
            if(ImGui::BeginPopupContextItem()){
                if(ImGui::MenuItem("Overwrite with current settings...")){presetName_=name;presetAction_="overwrite";}
                if(ImGui::MenuItem("Delete...")){presetName_=name;presetAction_="delete";}
                ImGui::EndPopup();
            }
            ImGui::PopID();
        }
        if(ImGui::SmallButton("Save preset...")){presetName_.clear();presetNote_.clear();ImGui::OpenPopup("Save preset");}
        if(!presetAction_.empty()){ImGui::OpenPopup("Change preset?");}
        if(ImGui::BeginPopupModal("Save preset",nullptr,ImGuiWindowFlags_AlwaysAutoResize)){
            inputText("Name",presetName_);
            ImGui::TextUnformatted(info_.scaleKnown?"Diameter / margins saved in micrometres.":"Unknown pixel size: diameter / margins saved in pixels.");
            if(ImGui::Button("Save")){
                if(neo2p::saveSignalPreset(directory,presetName_,currentSettings(true),false,presetNote_)){presetsDirty_=true;ImGui::CloseCurrentPopup();}
            }
            ImGui::SameLine();if(ImGui::Button("Cancel"))ImGui::CloseCurrentPopup();
            if(!presetNote_.empty())ImGui::TextWrapped("%s",presetNote_.c_str());ImGui::EndPopup();
        }
        if(ImGui::BeginPopupModal("Change preset?",nullptr,ImGuiWindowFlags_AlwaysAutoResize)){
            ImGui::Text("%s preset '%s'?",presetAction_=="delete"?"Delete":"Overwrite",presetName_.c_str());
            if(ImGui::Button("Confirm")){
                const bool ok=presetAction_=="delete"?neo2p::deleteSignalPreset(directory,presetName_,presetNote_):
                    neo2p::saveSignalPreset(directory,presetName_,currentSettings(true),true,presetNote_);
                if(ok){presetsDirty_=true;presetAction_.clear();ImGui::CloseCurrentPopup();}
            }
            ImGui::SameLine();if(ImGui::Button("Cancel")){presetAction_.clear();ImGui::CloseCurrentPopup();}
            if(!presetNote_.empty())ImGui::TextWrapped("%s",presetNote_.c_str());ImGui::EndPopup();
        }
        if(presetFilters_&&ro_.preprocessing.filters.configured())ImGui::TextWrapped("Preset denoise enabled (%s)",neo2p::preprocess::filterScopeName(ro_.preprocessing.filters.scope));
        if(!presetNote_.empty())ImGui::TextWrapped("%s",presetNote_.c_str());
    }
    void quickImage(const std::vector<float>& image,int w,int h,double ux,double uy,const char* label) {
        if(w<=0||h<=0||image.size()!=size_t(w)*h)return;
        std::vector<uint32_t> pixels;grayscale(image,pixels,image.size(),.01,.995,1.f);
        quickTex_.upload(pixels,w,h);quickW_=w;quickH_=h;quickImageX_=ux;quickImageY_=uy;quickImageLabel_=label;
    }
    void openQuickConfig() {
        if(job_.joinable()||historyViewing())return;
        quickBase_=currentSettings();quickSession_=session_;quickPhysical_=info_.scaleKnown;
        quickUx_=umX();quickUy_=umY();quickTau_=ro_.tau;quickFs_=ro_.fs>0?ro_.fs:info_.fs;
        quickDiameter_=float(quickPhysical_?(.5*(ro_.detect.diameter[0]*quickUy_+ro_.detect.diameter[1]*quickUx_)):
            std::sqrt(ro_.detect.diameter[0]*ro_.detect.diameter[1]));
        quickCnnClassify_ = classifier_ == neo2p::kCnnClassifier;
        quickCnnClassifyChanged_ = false;
        quickMultiScale_ = ro_.detect.somaMultiScale;
        quickProbe_=8;quickTarget_=0;quickMethod_=int(ro_.detect.method);quickCnnDevice_=ro_.detect.cnnDevice;quickCnnWand_=ro_.detect.cnnWand;quickSomaWand_=ro_.detect.somaWand;quickSave_=false;quickName_.clear();quickError_.clear();quickCenter_=ImVec2(.5f,.5f);quickView_.reset();quickDown_=quickDragged_=false;
        quickOpen_=true;quickImageRefresh();
    }
    void quickImageRefresh() {
        quickTex_.release();quickW_=quickH_=0;quickAwaitPreview_=false;
        double ux=1,uy=1;pdUm(ux,uy);
        if(pd_.maxImg.size()==size_t(pd_.W)*pd_.H&&pd_.W>0)quickImage(pd_.maxImg,pd_.W,pd_.H,ux,uy,"Maximum projection");
        else if(pd_.meanImg.size()==size_t(pd_.W)*pd_.H&&pd_.W>0)quickImage(pd_.meanImg,pd_.W,pd_.H,ux,uy,"Mean image (maximum unavailable)");
        else {quickAwaitPreview_=true;startPreview();}
    }
    void quickConfigWindow() {
        if(!quickOpen_)return;
        ImGui::SetNextWindowSize(ImVec2(870*scale_,820*scale_),ImGuiCond_FirstUseEver);
        if(!ImGui::Begin("Quick config",&quickOpen_)){ImGui::End();return;}
        // The settings scroll; the buttons below stay in view however small the window is .
        const float quickFooter=ImGui::GetFrameHeight()*1.5f+ImGui::GetStyle().ItemSpacing.y*3+ImGui::GetStyle().SeparatorTextPadding.y+
            (quickError_.empty()?0.f:ImGui::GetTextLineHeightWithSpacing()*2);
        ImGui::BeginChild("##quickbody",ImVec2(0,-quickFooter));
        ImGui::TextUnformatted("1. Recordings  /  2. ROI size  /  3. Probe and frame rate  /  4. Target and detector  /  Review");
        // The recordings here too ; a change carries Quick config's own entries over to the new session
        ImGui::SeparatorText("Recordings");
        if(found_.size()>=2&&foundOn_.size()==found_.size()){
            ImGui::BeginDisabled(job_.joinable());
            if(recordingChecks("quickrecs",5)&&sessionErr_.empty()&&session_!=quickSession_){
                const auto nb=quickBase_.at("nbinned"),bin=quickBase_.at("binSize");
                quickBase_=currentSettings();quickBase_["nbinned"]=nb;quickBase_["binSize"]=bin;quickSession_=session_;
                if(!(quickFs_>0)&&info_.fs>0)quickFs_=info_.fs;
                quickImageRefresh();
            }
            ImGui::EndDisabled();
        }else ImGui::TextWrapped("%s",session_.empty()?"No recording":session_.front().filename().u8string().c_str());
        if(ImGui::BeginTable("##quicktop",2,ImGuiTableFlags_SizingStretchSame)){
            ImGui::TableNextColumn();
            if(quickTex_.srv){
                ImGui::TextUnformatted(quickImageLabel_.c_str());
                const double imageX=quickPhysical_?quickImageX_:1.,imageY=quickPhysical_?quickImageY_:1.;
                const float aspect=float(quickH_*imageY/(quickW_*imageX));
                const float w=std::min(ImGui::GetContentRegionAvail().x,330*scale_/std::max(.01f,aspect)),h=w*aspect;
                const ImVec2 p=ImGui::GetCursorScreenPos();
                ImGui::InvisibleButton("##quickimage",ImVec2(w,h),ImGuiButtonFlags_MouseButtonLeft);
                ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelY);
                const bool hovered=ImGui::IsItemHovered();
                const auto m=ImGui::GetMousePos();
                const auto& io=ImGui::GetIO();
                if(hovered && io.MouseWheel!=0)quickView_.wheel(io.MouseWheel,(m.x-p.x)/w,(m.y-p.y)/h);
                if(hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left)){
                    quickDown_=true;quickDragged_=false;quickStart_=quickLast_=m;
                }
                if(quickDown_ && (ImGui::IsMouseDown(ImGuiMouseButton_Left)||ImGui::IsMouseReleased(ImGuiMouseButton_Left))){
                    const float dx=m.x-quickStart_.x,dy=m.y-quickStart_.y;
                    const bool wasDragging=quickDragged_;
                    if(dx*dx+dy*dy>=16*scale_*scale_)quickDragged_=true;
                    if(quickDragged_){
                        const ImVec2 from=wasDragging?quickLast_:quickStart_;
                        quickView_.pan((m.x-from.x)/w,(m.y-from.y)/h);
                    }
                    quickLast_=m;
                }
                if(quickDown_ && ImGui::IsMouseReleased(ImGuiMouseButton_Left)){
                    if(hovered && !quickDragged_)quickCenter_=ImVec2(float(quickView_.u((m.x-p.x)/w)),float(quickView_.v((m.y-p.y)/h)));
                    quickDown_=false;
                }
                const ImVec2 c(p.x+float((quickCenter_.x-quickView_.x)*quickView_.zoom*w),
                               p.y+float((quickCenter_.y-quickView_.y)*quickView_.zoom*h));
                const float radius=float(.5*quickDiameter_/imageX/quickW_*w*quickView_.zoom);
                auto draw=ImGui::GetWindowDrawList();draw->PushClipRect(p,ImVec2(p.x+w,p.y+h),true);
                draw->AddImage(ImTextureID(quickTex_.srv),p,ImVec2(p.x+w,p.y+h),
                               ImVec2(float(quickView_.x),float(quickView_.y)),
                               ImVec2(float(quickView_.u(1)),float(quickView_.v(1))));
                draw->AddCircle(c,radius,IM_COL32(255,230,90,255),96,2.5f*scale_);draw->PopClipRect();
                if(ImGui::SmallButton("Reset##quickimage"))quickView_.reset();
                ImGui::SameLine();ImGui::Text("%.2fx",quickView_.zoom);
                ImGui::TextDisabled("Wheel: zoom. Drag: pan. Click: place circle.");
            }else ImGui::TextWrapped(quickAwaitPreview_?"Loading a sampled mean image...":"No image available; check the pixel diameter manually.");
            ImGui::SliderFloat(quickPhysical_?"Diameter [um]":"Diameter [px]",&quickDiameter_,1.f,100.f,"%.2f");
            if(quickPhysical_)ImGui::Text("%.2f um = %.1f x %.1f px (Y, X)",quickDiameter_,quickDiameter_/quickUy_,quickDiameter_/quickUx_);
            else ImGui::TextWrapped("Unknown pixel size: pixels only; min_size in um stays off.");
            ImGui::TableNextColumn();
            const auto& probes=neo2p::quick::probes();
            if(ImGui::BeginCombo("Probe",probes[size_t(quickProbe_)].name)){
                for(size_t i=0;i<probes.size();++i){
                    const std::string label=std::string(probes[i].name)+(probes[i].estimate?" (estimate / 目安)":"");
                    if(ImGui::Selectable(label.c_str(),int(i)==quickProbe_)){quickProbe_=int(i);if(i+1<probes.size())quickTau_=probes[i].tau;}
                    if(ImGui::IsItemHovered())ImGui::SetTooltip("%s\n%s",probes[i].reason,neo2p::quick::source);
                }ImGui::EndCombo();
            }
            ImGui::TextWrapped("%s",probes[size_t(quickProbe_)].reason);
            if(probes[size_t(quickProbe_)].estimate)ImGui::TextUnformatted("Estimate / 目安: adjust to the recording.");
            ImGui::InputDouble("tau [s]##quick",&quickTau_,0,0,"%.3f");
            const bool missingRate=!(quickFs_>0)||!std::isfinite(quickFs_);
            const char* rateHint=gui::scanText("Enter a positive recording frame rate in Hz.","記録のフレームレートを正の値で入力してください（Hz）。");
            gui::ProblemField fsField(missingRate?rateHint:"",scale_);
            ImGui::InputDouble("fs [Hz]##quick",&quickFs_,0,0,"%.3f");
            fsField.finish();
            if(missingRate)ImGui::TextColored(gui::problemColor,"%s",gui::scanText("Frame rate is required.","フレームレートを入力してください。"));
            int nb=quickBase_.at("nbinned"),bin=quickBase_.at("binSize");
            if(ImGui::InputInt("nbinned##quick",&nb))quickBase_["nbinned"]=std::max(1,nb);
            if(ImGui::InputInt("bin (0: auto)##quick",&bin))quickBase_["binSize"]=std::max(0,bin);
            if(quickFs_>0&&quickTau_>0&&std::isfinite(quickFs_)&&std::isfinite(quickTau_)&&quickFs_*quickTau_<1e8&&info_.T>0){
                const int b=neo2p::detectionBinSize(neo2p::DetectMethod(quickMethod_),info_.T,quickBase_.at("nbinned"),quickTau_,quickFs_,quickBase_.at("binSize"));
                ImGui::Text("Detection: %d frames/bin, %d bins",b,neo2p::binCount(info_.T,quickBase_.at("nbinned"),b));
                if (quickMethod_ == int(neo2p::DetectMethod::NeoSomaCnn))
                    ImGui::TextWrapped("%s", gui::scanText("Automatic CNN bins are about 1 s, subject to the bin limit.",
                                                          "CNN の自動ビン幅は約 1 秒です。ビン数の上限に合わせて調整します。"));
                else ImGui::TextWrapped("Auto bin = max(1, frames / nbinned, round(tau * fs)); before unavailable frames are excluded.");
            }
            ImGui::EndTable();
        }
        ImGui::SeparatorText("Target");
        for(size_t i=0;i<neo2p::quick::targets().size();++i){if(i)ImGui::SameLine();ImGui::RadioButton(neo2p::quick::targets()[i].name,&quickTarget_,int(i));}
        if (quickMethod_ != int(neo2p::DetectMethod::NeoSomaCnn))
            ImGui::TextWrapped("%s",neo2p::quick::targets()[size_t(quickTarget_)].reason);
        ImGui::SetNextItemWidth(220*scale_);
        ImGui::Combo("Detector##quick",&quickMethod_,kDetectorNames,IM_ARRAYSIZE(kDetectorNames));
        tip("For normal (soma), switching to neoSoma selects its classifier. Keeping the detector preserves your classifier.",
            "normal (soma) では、neoSoma に切り替えると専用分類器を選びます。検出器を変えなければ現在の分類器を維持します。");
        if (quickMethod_ == int(neo2p::DetectMethod::NeoSoma)) wandOption(quickSomaWand_);
        if (neo2p::supportsSomaScales(neo2p::DetectMethod(quickMethod_))) scaleOption(quickMultiScale_);
        if (quickMethod_ == int(neo2p::DetectMethod::NeoSomaCnn)) {
            cnnDeviceCombo(quickCnnDevice_, "CNN device##quick");
            wandOption(quickCnnWand_);
            if (neo2p::quick::targets()[size_t(quickTarget_)].classifier) {
                if (cnnClassifierOption(quickCnnClassify_)) quickCnnClassifyChanged_ = true;
            } else {
                ImGui::TextDisabled("%s", gui::scanText("Classifier off for this target.", "この対象では分類器はオフです。"));
            }
            ImGui::TextWrapped("%s", gui::scanText("The CNN was trained on Neurofinder and Allen somata.",
                                                   "CNN は Neurofinder と Allen の細胞体で学習しています。"));
        }
        if(quickTarget_==3)ImGui::TextWrapped("This does not enable a dedicated one-photon registration pipeline.");
        if (quickMethod_ != int(neo2p::DetectMethod::NeoSomaCnn))
            ImGui::TextWrapped("Source: %s",neo2p::quick::source);
        nlohmann::json proposed;std::string validation;
        try{proposed=neo2p::quick::settings(quickBase_,quickDiameter_,quickPhysical_,quickUx_,quickUy_,quickTau_,quickFs_,neo2p::quick::Target(quickTarget_),
                                              neo2p::DetectMethod(quickMethod_),classifierBeforeSoma_);
            if (quickMethod_ == int(neo2p::DetectMethod::NeoSoma)) proposed["detection"]["somaWand"] = quickSomaWand_;
            if (neo2p::supportsSomaScales(neo2p::DetectMethod(quickMethod_)))
                proposed["detection"]["somaMultiScale"] = quickMultiScale_;
            if (quickMethod_ == int(neo2p::DetectMethod::NeoSomaCnn)) {
                proposed["detection"]["cnnDevice"] = neo2p::cnnDeviceName(quickCnnDevice_);
                proposed["detection"]["cnnWand"] = quickCnnWand_;
                if (quickCnnClassifyChanged_ && neo2p::quick::targets()[size_t(quickTarget_)].classifier)
                    proposed["classifier"] = quickCnnClassify_ ? neo2p::kCnnClassifier : "";
            }
        }
        catch(const std::exception& e){validation=e.what();}
        if (validation.empty() && info_.T > 0 && quickMethod_ == int(neo2p::DetectMethod::NeoSomaCnn)) {
            const int bins = quickBase_.at("nbinned");
            const int width = neo2p::detectionBinSize(neo2p::DetectMethod::NeoSomaCnn, info_.T, bins,
                                                      quickTau_, quickFs_, quickBase_.at("binSize"));
            if (neo2p::binCount(info_.T, bins, width) < 2)
                validation = gui::scanText("CNN detection needs at least two time bins.", "CNN 検出には 2 ビン以上が必要です。");
        }
        if(quickSession_!=session_)validation="Recording selection changed; reopen Quick config.";
        ImGui::SeparatorText("Current settings -> proposed settings");
        if(validation.empty()){
            const auto changes=neo2p::quick::differences(currentSettings(),proposed);
            ImGui::BeginChild("##quickdiff",ImVec2(0,190*scale_),ImGuiChildFlags_Borders);
            if(ImGui::BeginTable("##quickchanges",3,ImGuiTableFlags_RowBg|ImGuiTableFlags_SizingStretchProp)){
                ImGui::TableSetupColumn("Setting");ImGui::TableSetupColumn("Current");ImGui::TableSetupColumn("Proposed");ImGui::TableHeadersRow();
                for(const auto& c:changes){ImGui::TableNextRow();ImGui::TableNextColumn();ImGui::TextUnformatted(neo2p::quick::fieldLabel(c.field).c_str());ImGui::TableNextColumn();ImGui::TextWrapped("%s",c.before.c_str());ImGui::TableNextColumn();ImGui::TextWrapped("%s",c.after.c_str());}
                ImGui::EndTable();
            }
            if(changes.empty())ImGui::TextUnformatted("No parameter changes.");ImGui::EndChild();
        }else ImGui::TextWrapped("%s",validation.c_str());
        if(ImGui::Button("Save as preset..."))quickSave_=!quickSave_;
        if(quickSave_){inputText("Preset name",quickName_);ImGui::TextUnformatted(quickPhysical_?"Saved with \"Use this configuration\"; geometry in micrometres.":"Saved with \"Use this configuration\"; unknown pixel size, geometry in pixels.");}
        ImGui::EndChild();
        ImGui::Separator();
        ImGui::BeginDisabled(!validation.empty()||job_.joinable()||(quickSave_&&quickName_.empty()));
        ImGui::PushStyleColor(ImGuiCol_Button,ImVec4(.16f,.52f,.30f,1));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered,ImVec4(.22f,.64f,.38f,1));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive,ImVec4(.12f,.44f,.25f,1));
        ImGui::PushStyleColor(ImGuiCol_Text,ImVec4(1,1,1,1));
        const bool useIt=ImGui::Button("Use this configuration",ImVec2(240*scale_,ImGui::GetFrameHeight()*1.5f));
        ImGui::PopStyleColor(4);
        if(useIt){
            bool saved=true;
            if(quickSave_){
                std::vector<fs::path> roots={fs::u8path(outDir_)};for(const auto& p:session_)roots.push_back(p.parent_path());
                const auto portable=neo2p::portableSignalSettings(proposed,quickPhysical_,quickUx_,quickUy_,roots,neo2p::classifierFolders(exeDir()));
                saved=neo2p::saveSignalPreset(errorlog::directory()/"presets",quickName_,portable,false,quickError_);
                if(saved)presetsDirty_=true;
            }
            if(saved){if(historyViewing())newRun(false);if(applySettings(proposed))quickOpen_=false;else quickError_=historyNote_;}
        }
        ImGui::EndDisabled();ImGui::SameLine();
        if(ImGui::Button("Cancel",ImVec2(90*scale_,ImGui::GetFrameHeight()*1.5f)))quickOpen_=false;
        if(!quickError_.empty())ImGui::TextWrapped("%s",quickError_.c_str());
        ImGui::End();
    }

    // ---- Define area (「ROIをとるためのROI」, a stage after the motion correction): the area ROIs are
    // looked for in, drawn on an image; kept in ro_.detectArea as fractions of the image (the same after x is binned)
    // and handed to the run, which detects inside it from the start (detect.h: DetectArea). The image: the result shown
    // (its mean or max image, motion-corrected), else the mean of 100 frames, corrected when the recording has a cached
    // motion table. The margins (Detection) are drawn too: the detection reads the area inside them.
    struct AreaStatus { std::string key, text, error; double fraction = 1; };
    int runW() const { return std::max(1, info_.W / std::max(1, std::abs(xbin_))); }
    const AreaStatus& areaStatus() {
        const int w = runW(), h = std::max(1, info_.H);
        std::string key = nlohmann::json{ro_.detectArea.polygons, ro_.margin, w, h}.dump();
        if (key != areaStatus_.key) {
            AreaStatus s;
            s.key = std::move(key);
            neo2p::DetectRegion region;
            std::string err;
            if (w >= 16 && h >= 16) {
                if (neo2p::detectRegion(h, w, 0, 0, ro_.margin, ro_.detectArea, region, err)) s.fraction = region.fraction;
                else s.error = err;
            }
            const size_t n = ro_.detectArea.polygons.size();
            s.text = n ? fmt("%d polygon%s: %.1f%% of the image", int(n), n > 1 ? "s" : "", 100 * s.fraction) : std::string("Whole image");
            areaStatus_ = std::move(s);
        }
        return areaStatus_;
    }
    void areaImage(const std::vector<float>& image, int w, int h, double ux, double uy, const std::string& label) {
        if (w <= 0 || h <= 0 || image.size() != size_t(w) * h) return;
        std::vector<uint32_t> pixels;
        grayscale(image, pixels, image.size(), .01, .995, 1.f);
        areaTex_.upload(pixels, w, h);
        areaW_ = w, areaH_ = h, areaUx_ = ux, areaUy_ = uy, areaImageLabel_ = label;
    }
    bool areaResultImage(int which) {  // the result shown: 0 its mean image, 1 its max image
        double ux = 1, uy = 1;
        pdUm(ux, uy);
        const auto& image = which == 1 ? pd_.maxImg : pd_.meanImg;
        if (pd_.W <= 0 || image.size() != size_t(pd_.W) * pd_.H) return false;
        areaImage(image, pd_.W, pd_.H, ux, uy, which == 1 ? "Max image of the result shown (motion-corrected)" : "Mean image of the result shown (motion-corrected)");
        return true;
    }
    // Offscreen-only demo hook for automated pictures of Define area (as NEO2P_WAND_DEMO: never writes to disk).
    // NEO2P_AREA_DEMO: "poly=x,y,x,y,...;poly=...;draft=x,y,x,y,...;margins=t,b,l,r;tool=0|1;image=0|1" (fractions of
    // the image); the window opened (open=0: not), its category too. clicks=x,y,x,y,... and drag=x0,y0,x1,y1: the left
    // button's clicks and one drag on the image, fed to ImGui one event a frame (the window's own handling is what runs).
    void applyAreaDemo() {
        if (areaDemoDone_) return;
        areaDemoDone_ = true;
        const wchar_t* off = _wgetenv(L"NEO2P_GUI_OFFSCREEN");
        const wchar_t* specW = _wgetenv(L"NEO2P_AREA_DEMO");
        if (!off || !*off || !specW || !*specW) return;
        const std::string spec = fs::path(specW).u8string();
        std::vector<std::array<double, 2>> draft;
        bool show = true;
        for (size_t pos = 0; pos < spec.size();) {
            size_t end = spec.find(';', pos);
            if (end == std::string::npos) end = spec.size();
            const std::string tok = spec.substr(pos, end - pos);
            pos = end + 1;
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) continue;
            const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
            std::vector<std::array<double, 2>> polygon;
            if (k == "poly" && neo2p::parseDetectPolygon(v, polygon)) ro_.detectArea.polygons.push_back(std::move(polygon));
            else if (k == "draft" && neo2p::parseDetectPolygon(v, polygon)) draft = std::move(polygon);
            else if (k == "margins") std::sscanf(v.c_str(), "%d,%d,%d,%d", &ro_.margin[0], &ro_.margin[1], &ro_.margin[2], &ro_.margin[3]);
            else if (k == "tool") areaTool_ = std::clamp(std::atoi(v.c_str()), 0, 1);
            else if (k == "image") areaImage_ = std::clamp(std::atoi(v.c_str()), 0, 1);
            else if (k == "open") show = std::atoi(v.c_str()) != 0;
            else if (k == "clicks" || k == "drag") {
                std::vector<double> n;
                for (size_t a = 0; a < v.size();) {
                    size_t b = v.find(',', a);
                    if (b == std::string::npos) b = v.size();
                    n.push_back(std::atof(v.substr(a, b - a).c_str()));
                    a = b + 1;
                }
                for (size_t i = 0; i + 1 < n.size(); i += 2) {
                    areaDemoEvents_.push_back({0., n[i], n[i + 1]});
                    if (k == "clicks") areaDemoEvents_.push_back({1., 0., 0.}), areaDemoEvents_.push_back({2., 0., 0.});
                    else areaDemoEvents_.push_back({i ? 2. : 1., 0., 0.});
                }
            }
        }
        areaDemo_ = true;
        if (show) openArea();
        areaDraft_ = std::move(draft);
    }
    void openArea() {
        areaOpen_ = true, areaDown_ = false, areaAwaitPreview_ = false, areaSession_ = session_;
        areaDraft_.clear(), areaView_.reset();
        areaTex_.release(), areaW_ = areaH_ = 0, areaFromResult_ = false;
        if (areaResultImage(areaImage_) || areaResultImage(areaImage_ = 0)) areaFromResult_ = true;
        else if (!job_.joinable()) areaAwaitPreview_ = true, startPreview(true);
    }
    void areaWindow() {
        if (!areaOpen_) return;
        {  // first beside the settings, which stay in view (the margins are set there)
            const ImGuiViewport* vp = ImGui::GetMainViewport();
            ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + (leftHidden_ ? 0.f : leftW_ * scale_) + 24 * scale_, vp->WorkPos.y + 48 * scale_), ImGuiCond_FirstUseEver);
        }
        ImGui::SetNextWindowSize(ImVec2(760 * scale_, 840 * scale_), ImGuiCond_FirstUseEver);
        if (!ImGui::Begin("Define area", &areaOpen_)) { ImGui::End(); return; }
        auto& polygons = ro_.detectArea.polygons;
        const bool locked = historyViewing() || job_.joinable() || areaSession_ != session_;  // shown, not changed
        const auto close = [&] {
            if (areaDraft_.size() >= 3) polygons.push_back(areaDraft_);
            areaDraft_.clear();
        };
        ImGui::BeginDisabled(locked);
        ImGui::RadioButton("Polygon", &areaTool_, 0);
        tip("Click the corners; close with a click on the first corner, a double-click, Enter or a right-click. Esc: this polygon away.",
            "角をクリックしていく。最初の角をクリック、ダブルクリック、Enter、右クリックのどれかで閉じる。Esc: 描きかけを消す");
        ImGui::SameLine();
        ImGui::RadioButton("Rectangle", &areaTool_, 1);
        tip("Drag from one corner to the opposite one.", "角から対角までドラッグする");
        if (areaTool_ == 1) areaDraft_.clear();
        ImGui::SameLine();
        ImGui::BeginDisabled(areaDraft_.empty() && polygons.empty());
        if (ImGui::Button("Undo##area")) {
            if (!areaDraft_.empty()) areaDraft_.pop_back();
            else polygons.pop_back();
        }
        tip("The last corner, or the last polygon, away.", "最後の角、または最後の多角形を取り消す");
        ImGui::SameLine();
        if (ImGui::Button("Clear##area")) polygons.clear(), areaDraft_.clear();
        tip("No area: ROIs are looked for in the whole image again.", "領域なしに戻す (画像全体で検出)");
        ImGui::EndDisabled();
        ImGui::EndDisabled();
        if (areaFromResult_ && pd_.maxImg.size() == size_t(pd_.W) * pd_.H && pd_.W > 0) {
            ImGui::SameLine();
            int which = areaImage_;
            ImGui::SetNextItemWidth(90 * scale_);
            if (ImGui::Combo("##areaimagekind", &which, "Mean\0Max\0") && areaResultImage(which)) areaImage_ = which;
        }
        ImGui::SameLine();
        if (ImGui::Button("Reset view##area")) areaView_.reset();
        const AreaStatus& status = areaStatus();
        if (areaTex_.srv) {
            ImGui::TextDisabled("%s", areaImageLabel_.c_str());
            const float below = 3.2f * ImGui::GetTextLineHeightWithSpacing();
            const ImVec2 avail = ImGui::GetContentRegionAvail();
            const auto fit = s2p::curation::View::fit(areaW_, areaH_, areaUx_, areaUy_, std::max(64.f, avail.x), std::max(64.f, avail.y - below));
            const float w = float(fit.x), h = float(fit.y);
            const ImVec2 p = ImGui::GetCursorScreenPos(), m = ImGui::GetMousePos();
            ImGui::InvisibleButton("##areaimage", ImVec2(w, h), ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight | ImGuiButtonFlags_MouseButtonMiddle);
            ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelY);
            const bool hovered = ImGui::IsItemHovered();
            const auto& io = ImGui::GetIO();
            if (hovered && io.MouseWheel != 0) areaView_.wheel(io.MouseWheel, (m.x - p.x) / w, (m.y - p.y) / h);
            if (ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Middle, 0.f) && (io.MouseDelta.x != 0 || io.MouseDelta.y != 0))
                areaView_.pan(io.MouseDelta.x / w, io.MouseDelta.y / h);
            const auto fraction = [&](const ImVec2& s) {  // the screen's point as a fraction of the image
                return std::array<double, 2>{std::clamp(areaView_.u((s.x - p.x) / w), 0.0, 1.0), std::clamp(areaView_.v((s.y - p.y) / h), 0.0, 1.0)};
            };
            const auto screen = [&](const std::array<double, 2>& f) {
                return ImVec2(p.x + float((f[0] - areaView_.x) * areaView_.zoom * w), p.y + float((f[1] - areaView_.y) * areaView_.zoom * h));
            };
            const std::array<double, 2> at = fraction(m);
            if (!locked) {
                if (areaTool_ == 0) {
                    if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                        bool atFirst = false;
                        if (areaDraft_.size() >= 3) {
                            const ImVec2 first = screen(areaDraft_.front());
                            atFirst = std::hypot(first.x - m.x, first.y - m.y) < 8 * scale_;
                        }
                        if (atFirst || ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) close();
                        else areaDraft_.push_back(at);
                    } else if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Right) && !areaDraft_.empty()) close();
                    if (!areaDraft_.empty() && ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) && !io.WantTextInput) {
                        if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) areaDraft_.clear();
                        else if (ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false)) close();
                    }
                } else {
                    if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) areaDown_ = true, areaStart_ = m, areaRectFrom_ = at;
                    if (areaDown_ && ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
                        if (std::abs(m.x - areaStart_.x) >= 4 * scale_ && std::abs(m.y - areaStart_.y) >= 4 * scale_) {
                            const double x0 = std::min(areaRectFrom_[0], at[0]), x1 = std::max(areaRectFrom_[0], at[0]);
                            const double y0 = std::min(areaRectFrom_[1], at[1]), y1 = std::max(areaRectFrom_[1], at[1]);
                            polygons.push_back({{{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}}});
                        }
                        areaDown_ = false;
                    }
                }
            }
            if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) areaDown_ = false;
            ImDrawList* draw = ImGui::GetWindowDrawList();
            draw->PushClipRect(p, ImVec2(p.x + w, p.y + h), true);
            draw->AddImage(ImTextureID(areaTex_.srv), p, ImVec2(p.x + w, p.y + h), ImVec2(float(areaView_.x), float(areaView_.y)),
                           ImVec2(float(areaView_.u(1)), float(areaView_.v(1))));
            // the margins (Detection): what they leave out darker, their rectangle outlined
            const double mt = ro_.margin[0] / double(std::max(1, info_.H)), mb = ro_.margin[1] / double(std::max(1, info_.H));
            const double ml = ro_.margin[2] / double(runW()), mr = ro_.margin[3] / double(runW());
            if (mt > 0 || mb > 0 || ml > 0 || mr > 0) {
                const ImVec2 o0 = screen({0., 0.}), o1 = screen({1., 1.}), i0 = screen({ml, mt}), i1 = screen({1 - mr, 1 - mb});
                const ImU32 dark = IM_COL32(0, 0, 0, 120), line = IM_COL32(255, 150, 40, 255);
                draw->AddRectFilled(o0, ImVec2(o1.x, i0.y), dark);
                draw->AddRectFilled(ImVec2(o0.x, i1.y), o1, dark);
                draw->AddRectFilled(ImVec2(o0.x, i0.y), ImVec2(i0.x, i1.y), dark);
                draw->AddRectFilled(ImVec2(i1.x, i0.y), ImVec2(o1.x, i1.y), dark);
                draw->AddRect(i0, i1, line, 0, 0, 1.5f * scale_);
            }
            const ImU32 edge = IM_COL32(90, 220, 255, 255), fill = IM_COL32(90, 220, 255, 45);
            std::vector<ImVec2> pts;
            for (const auto& polygon : polygons) {
                pts.clear();
                for (const auto& v : polygon) pts.push_back(screen(v));
                if (pts.size() >= 3) draw->AddConcavePolyFilled(pts.data(), int(pts.size()), fill);
                draw->AddPolyline(pts.data(), int(pts.size()), edge, ImDrawFlags_Closed, 2.f * scale_);
            }
            if (!areaDraft_.empty()) {  // the polygon being drawn, and its next side to the pointer
                pts.clear();
                for (const auto& v : areaDraft_) pts.push_back(screen(v));
                if (hovered && !locked) pts.push_back(m);
                draw->AddPolyline(pts.data(), int(pts.size()), IM_COL32(255, 235, 90, 255), ImDrawFlags_None, 2.f * scale_);
                for (size_t i = 0; i < areaDraft_.size(); ++i)
                    draw->AddCircleFilled(screen(areaDraft_[i]), (i ? 3.f : 5.f) * scale_, IM_COL32(255, 235, 90, 255));
            }
            if (areaDown_ && areaTool_ == 1 && !locked) draw->AddRect(screen(areaRectFrom_), screen(at), IM_COL32(255, 235, 90, 255), 0, 0, 2.f * scale_);
            draw->PopClipRect();
            if (areaDemoAt_ < areaDemoEvents_.size() && ++areaDemoWait_ > 10 && areaDemoWait_ % 3 == 0) {  // (applyAreaDemo)
                const auto& e = areaDemoEvents_[areaDemoAt_++];
                if (e[0] == 0) {
                    const ImVec2 s = screen({e[1], e[2]});
                    ImGui::GetIO().AddMousePosEvent(s.x, s.y);
                } else ImGui::GetIO().AddMouseButtonEvent(ImGuiMouseButton_Left, e[0] == 1);
            }
        } else {
            ImGui::TextWrapped("%s", areaAwaitPreview_ ? "Loading a sampled mean image..." : "No image available (a run in progress, or the frames cannot be read).");
        }
        if (!status.error.empty()) ImGui::TextColored(ImVec4(1, .5f, .3f, 1), "%s", status.error.c_str());
        else ImGui::Text("%s%s", status.text.c_str(), polygons.empty() ? ": ROIs are looked for everywhere (inside the margins)" : ", ROIs are looked for there only");
        ImGui::TextDisabled("%s", gui::scanText("Wheel: zoom. Middle-drag: pan. Orange: the margins (Detection). The motion's edges are left out at Run.",
                                                 "ホイール: 拡大。中ボタンのドラッグ: 移動。橙: margins (Detection)。揺れ補正の縁は Run のときに除かれる"));
        if (locked) ImGui::TextDisabled("%s", gui::scanText("Shown only: a past run is selected, a job is running, or the recordings changed (open it again).",
                                                             "表示のみ: 過去の Run を選択中、処理中、または記録の選択が変わった (開き直す)"));
        ImGui::End();
    }

    void settings() {
        historyControls();
        if(historyViewing()&&!selectedEntry_.contains("settings"))return;
        ImGui::BeginDisabled(historyViewing());
        // The name, cut at the version and the camera at the right as in the main window (2026-11-30: a long name, as a
        // session's, pushed them past the column's edge, where they were cut).
        const float h = ImGui::GetFrameHeight();
        const float atRight = ImGui::GetWindowContentRegionMax().x - gui::ScreenshotButton::width(h) - gui::versionLabelSpace();
        {
            const ImVec2 at = ImGui::GetCursorScreenPos();
            const float w = std::max(1.f, atRight - ImGui::GetStyle().ItemSpacing.x - ImGui::GetCursorPosX());
            ImGui::PushClipRect(at, ImVec2(at.x + w, at.y + h), true);
            ImGui::TextUnformatted(info_.label.c_str());
            ImGui::PopClipRect();
        }
        tip(fmt("%s\n%s\n%d x %d px (%.3f x %.3f µm/px), %d frames, %s", info_.label.c_str(), path_.u8string().c_str(), info_.W, info_.H, info_.umPerPxX, info_.umPerPxY, info_.T,
                info_.fs > 0 ? fmt("%.3f frames/s", info_.fs).c_str() : "frames/s unknown"));
        {  // the camera (every window of the viewer): this window to Pictures\neo2p-extract_<time>.png
            ImGui::SameLine(atRight);
            gui::versionLabel();  // the build, in the screenshot too (app_version.h)
            ImGui::SameLine();
            shot_.draw("neo2p-extract", h, [this](const std::string& file, const std::string& err) {
                errorlog::write("neo2p-view", err.empty() ? "screenshot: " + file : "ERROR screenshot: " + err);
            });
        }
        const bool busy = historyViewing() || job_.joinable();
        if (!busy) followHandoff();
        const float settingsTop = ImGui::GetCursorScreenPos().y;  // (a click on the past run's settings: below)
        ImGui::BeginDisabled(busy);
        recordings();
        if (category("Advanced preprocess settings (beta)", !prepErr_.empty() || (scanPlan_ && scanPlan_->done && scanPlan_->key == scanPlanKey() && !scanPlan_->ok))) {
            scanSettings_.settings();
            if(ImGui::SmallButton("Advanced preprocess (beta)...##session")&&!session_.empty()){
                wchar_t exe[32768]{};GetModuleFileNameW(nullptr,exe,DWORD(std::size(exe)));
                std::wstring cmd=L"\""+std::wstring(exe)+L"\" --preprocess \""+session_.front().wstring()+L"\"";
                for(size_t i=1;i<session_.size();++i)cmd+=L" --join \""+session_[i].wstring()+L"\"";
                STARTUPINFOW si{};si.cb=sizeof(si);PROCESS_INFORMATION pi{};
                if(CreateProcessW(nullptr,cmd.data(),nullptr,nullptr,FALSE,0,nullptr,nullptr,&si,&pi)){CloseHandle(pi.hThread);CloseHandle(pi.hProcess);}
                else prepErr_="Cannot open Advanced preprocess";
            }
            tip("Preview one selected member at a time, save settings, then load them here for the whole session.",
                "Member を選んでプレビューし、設定を保存してここから連結全体用の設定として読み込みます。");
            if (ImGui::SmallButton("Load settings...##preprocess")) {
                std::string file;
                if(chooseFile(file,L"JSON\0*.json\0")){prepInput_=file;loadPreprocessPreset(file);}
            }
            tip("Load a matching saved preset. Run then uses the raw preprocessing chain instead of the legacy registered source.",
                "一致する前処理設定を読み込む。Run では既存の補正済み経路ではなく生データからの前処理を使う。");
            ImGui::TextUnformatted(gui::scanText("Or paste the saved settings path and press Enter","または保存設定のパスを貼り付けて Enter"));
            char presetText[8192]{};std::snprintf(presetText,sizeof(presetText),"%s",prepInput_.c_str());
            ImGui::SetNextItemWidth(-1);
            if(ImGui::InputText("##presetPath",presetText,sizeof(presetText),ImGuiInputTextFlags_EnterReturnsTrue)){
                prepInput_=presetText;if(!prepInput_.empty())loadPreprocessPreset(prepInput_);
            }
            tip("Paste Copy path from Advanced preprocess here. This also avoids the Windows file dialog path-length limit.",
                "Advanced preprocess の Copy path から貼り付けられます。Windows のファイル選択ダイアログのパス長制限も回避します。");
            if (!prepErr_.empty()) {
                ImGui::PushStyleColor(ImGuiCol_Text,ImVec4(1,.45f,.35f,1));ImGui::TextWrapped("%s",prepErr_.c_str());ImGui::PopStyleColor();
                if (ImGui::SmallButton("Clear failed load##preprocess")) prepErr_.clear();
            }
            if (!prepPath_.empty()) {
                if (prepPath_ == handoff_)
                    ImGui::TextWrapped("%s", gui::scanText("From Advanced preprocess (Use this setting for Signal extraction): follows it while that is on.",
                                                           "Advanced preprocess から (この設定を Signal extraction で使う): オンの間はそれに従います。"));
                ImGui::TextWrapped("%s",prepSummary_.c_str());
                ImGui::TextWrapped("Run uses saved scan / motion / filter settings; overrides the motion and legacy PCA denoise controls below.");
                ImGui::TextWrapped("Loaded: %s",prepPath_.c_str());
                if (ImGui::SmallButton("Clear##preprocess")) { prepPath_.clear(); prepSummary_.clear(); }
                ImGui::SameLine();
                if (ImGui::SmallButton("Copy CLI command##preprocess")&&!session_.empty()&&!prepPath_.empty()) {
                    auto command="neo2p --run \""+session_[0].u8string()+"\" \""+outDir_+"\" --preprocess file \""+prepPath_+"\"";
                    for(size_t i=1;i<session_.size();++i)command+=" --join \""+session_[i].u8string()+"\"";
                    ImGui::SetClipboardText(command.c_str());
                }
            }
            if (!historyViewing()) scanPlanControls();
        } else if (!historyViewing()) maintainScanPlan();  // folded: the scan plan still kept up to date for Run
        if (category("Planes")) {
            if (info_.splittable) {  // Planes by frame, here too , with a look at what each plane is
                ImGui::SetNextItemWidth(70 * scale_);
                if (ImGui::BeginCombo("Planes by frame", fmt("%d", info_.planesByFrame).c_str())) {
                    for (int k = 1; k <= 8; ++k)
                        if (ImGui::Selectable(fmt("%d", k).c_str(), k == info_.planesByFrame) && k != info_.planesByFrame) setPlanesByFrame(k);
                    ImGui::EndCombo();
                }
                tip("Number of planes cycled across frames (for piezo/focus-stepping recordings where frame t * N + k is plane k; 1 = off).\n"
                    "Applies the same count to all checked recordings and saves it under each recording's _cached (shared with the main window's Planes by frame).\n"
                    "Changing this changes the output folder (neo2p..._planes_by_frame_<n> for 1 recording, or the trailing 8-hex hash when joined).",
                    "フレームが順にめぐる面の数 (ピエゾなどで 1 フレームごとに焦点を替えた記録: フレーム t x 面数 + k が面 k)。1 = 分けない。\n"
                    "チェックした記録の全部に同じ数を入れ、各記録の _cached に残す (メインのウィンドウの Planes by frame と同じ設定)。\n"
                    "変えると出力のフォルダも変わる (分け方ごとに別の結果: 記録 1 本なら neo2p..._planes_by_frame_<n>、つないだ記録なら末尾の 8 桁)");
                ImGui::SameLine();
                if (ImGui::SmallButton("Preview##planes")) startPreview();
                tip("Show mean images of each plane with the current split side-by-side on the right (100 frames across the recording, no motion correction). Distinct images per plane confirm the split.",
                    "いまの分け方で、各面の平均像 (記録全体から 100 フレーム、揺れ補正なし) を右に並べる。面ごとに違う像なら分け方が合っている");
            }
            for (size_t k = 0; k < info_.planes.size(); ++k) {
                bool on = planeOn_[k] != 0;
                if (ImGui::Checkbox(fmt("%s##pl%zu", info_.planes[k].name.c_str(), k).c_str(), &on)) planeOn_[k] = on;
            }
        }
        if (category("Presets")) {
            if (ImGui::SmallButton("RCaMP3")) {
                presetFilters_ = false;
                rcamp3();
                presetClassifier({"rcamp3_classifier.json", "neo2p_classifier.json", "s2p_classifier.json"});
            }
            tip("Preset for RCaMP3 recordings (tuned with suite2p 0.14.6): square pixels via x bin (1/2 = 1.39 µm on 512 x 512), tau 1.5, spatial_scale 1,\n"
                "threshold_scaling 0.5, denoise, high_pass 50, margins 20 / 4 / 16 / 16, diameter 10 (at 1.39 µm/px; scaled to match µm when pixel size is known). Default when opened.",
                "RCaMP3 の記録向けの設定 (suite2p 0.14.6 で調整): x は正方形の画素に (512 x 512 の記録で 1/2、1.39 µm)、tau 1.5、spatial_scale 1、\n"
                "threshold_scaling 0.5、denoise、high_pass 50、margins 20 / 4 / 16 / 16、diameter 10 (1.39 µm の画素での数。画素の大きさが分かる記録では、同じ µm になる px に直す)。開いたときはこれ");
            ImGui::SameLine();
            if (ImGui::SmallButton("jGCaMP7f")) {
                presetFilters_ = false;
                rcamp3(true);
                presetClassifier({"neo2p_classifier.json", "s2p_classifier.json"});
            }
            tip("Preset for jGCaMP7f recordings (mainly Nikon ND2): suite2p defaults (no denoise, margins 0, threshold_scaling 1, estimated spatial_scale, high_pass 100) with\n"
                "tau 0.7 (suite2p fast GCaMP value), diameter matching RCaMP3 physically (13.9 µm converted to px when pixel size is known),\n"
                "x bin nearest to square pixels, and suite2p's classifier (neo2p_classifier.json beside the executable or in ~/.neo2p).",
                "jGCaMP7f の記録 (主に Nikon の ND2) 用: suite2p の既定 (denoise なし、margins 0、threshold_scaling 1、spatial_scale 推定、high_pass 100) に、\n"
                "tau 0.7 (suite2p が速い GCaMP に使う値)、diameter は RCaMP3 と同じ大きさ (13.9 µm を、画素の大きさが分かる記録ではその px に)。\n"
                "x は正方形に一番近い数 (正方形の画素ならそのまま)。分類器は suite2p のもの (exe の隣か ~/.neo2p の neo2p_classifier.json) にする");
            ImGui::SameLine();
            if (ImGui::SmallButton("suite2p defaults")) {
                classifier_ = neo2p::switchedClassifier(ro_.detect.method, neo2p::DetectMethod::Suite2p, classifier_, classifierBeforeSoma_);
                presetFilters_ = false, ro_.detect = s2p::DetectOptions{}, ro_.extract = s2p::ExtractOptions{}, ro_.tau = 1, ro_.denoise = false;
                ro_.detect.method = neo2p::DetectMethod::Suite2p;
                std::fill(std::begin(ro_.margin), std::end(ro_.margin), 0), xbin_ = 1, xSquare_ = false, forgetX();
            }
            tip("suite2p defaults (no x bin, no denoise, threshold_scaling 1, estimated spatial_scale, high_pass 100, diameter 12)",
                "suite2p の既定 (x はそのまま、denoise なし、threshold_scaling 1、spatial_scale 推定、high_pass 100、diameter 12)");
            ImGui::Spacing();  // a small gap between the categories
            presetControls();
        }
        if (category("Main", fsMissing())) {
            // x binned: to square pixels where the scale is known , else 1/1, 1/2, 1/4 by hand (line-skipped
            // data may carry no scale)
            const auto xLabel = [&](int n) { return fmt("1/%d", n); };
            ImGui::SetNextItemWidth(120 * scale_);
            if (ImGui::BeginCombo("x", xSquare_ ? fmt("Square (1/%d)", xbin_).c_str() : xLabel(xbin_).c_str())) {
                if (info_.scaleKnown && ImGui::Selectable(fmt("Square (1/%d)", squareXbin()).c_str(), xSquare_)) xSquare_ = true, setXbin(squareXbin());
                for (int n : {1, 2, 4})
                    if (ImGui::Selectable(xLabel(n).c_str(), !xSquare_ && xbin_ == n)) xSquare_ = false, setXbin(n);
                ImGui::EndCombo();
            }
            tip(fmt("Average adjacent pixels along x (currently %.2f x %.2f µm -> %.2f x %.2f µm). Square: choose divisor closest to square pixels\n"
                    "(only when pixel size is known). 1/1, 1/2, 1/4: set manually (e.g., line-skipped data from other software).\n"
                    "Changing this rescales diameter x and left/right margins in px to preserve µm, and updates spatial_scale (keeps 0 = auto).",
                    info_.umPerPxX, info_.umPerPxY, umX(), umY()),
                fmt("x の隣り合う画素を平均する (いま %.2f x %.2f µm → %.2f x %.2f µm)。Square: 記録の画素の大きさから、正方形に一番近くなる数にする\n"
                    "(画素の大きさが分かる記録だけ)。1/1、1/2、1/4: 手で決める (ほかのソフトでラインを間引いた記録など)。\n"
                    "変えると、diameter の x と左右の margins を同じ µm になる px に直し、spatial_scale も数え直す (0 = 推定 はそのまま)",
                    info_.umPerPxX, info_.umPerPxY, umX(), umY()));
            ImGui::SetNextItemWidth(120 * scale_);
            ImGui::InputDouble("tau [s]", &ro_.tau, 0, 0, "%.2f");
            if (ro_.detect.method == neo2p::DetectMethod::NeoSomaCnn)
                tip("Indicator decay time for OASIS deconvolution. CNN binning is independent of tau.",
                    "OASIS で使う指示薬の減衰時定数です。CNN のビン幅には影響しません。");
            else tip("tau: indicator decay time constant [s]. Used for bin length (tau x fs frames) and OASIS deconvolution (GCaMP6f 0.7, 6m 1.0, 6s 1.25-1.5, jRGECO/RCaMP ~1).",
                "tau: 指示薬の減衰の時定数。ビンの長さ (tau x fs フレーム) と OASIS に使う (GCaMP6f 0.7、6m 1.0、6s 1.25-1.5、jRGECO / RCaMP は 1 前後)");
            ImGui::SameLine();
            ImGui::EndDisabled();
            ImGui::BeginDisabled(busy || plane_ < 0);
            if (ImGui::SmallButton("Estimate##tau")) estimateTauNow(false);
            tip("Estimate from cells in the result open on the right : isolated peaks exceeding 6 SD above dF/F (vs 20th percentile).\n"
                "Measures decay time from 60% to 60%/e of peak on a ~0.3 s moving average (avoids noise bias).\n"
                "Reports by amplitude class; uses the median of 6-20 SD (larger transients can include bursts and appear longer).",
                "右で開いている結果の細胞から: dF/F (20 パーセンタイルに対して) の 6 SD を超える孤立した山の減衰の時間。\n"
                "約 0.3 秒の移動平均をかけた波形で、山の 60 % から 60 % / e まで下がる時間を測る (雑音で短く出るのを避ける)。\n"
                "振幅別に出し、6-20 SD の中央値を推定にする (大きい山は burst を含み長め)");
            ImGui::EndDisabled();
            // The same from the selected ROIs alone , on a line of its own (the column is narrow)
            ImGui::BeginDisabled(busy || plane_ < 0 || select_.chosen.empty());
            if (ImGui::SmallButton("Estimate from selected ROIs##tau")) estimateTauNow(true);
            ImGui::EndDisabled();
            tip("The same estimate from the ROIs selected on the right alone (cells or not)",
                "同じ推定を、右で選んでいる ROI だけから (細胞かどうかは問わない)");
            ImGui::BeginDisabled(busy);
            if (!tauText_.empty()) {
                ImGui::PushTextWrapPos(0.0f);
                ImGui::TextDisabled("%s", tauText_.c_str());
                ImGui::PopTextWrapPos();
                if (tauEst_ > 0) {
                    if (ImGui::SmallButton("Use##tau")) ro_.tau = std::round(tauEst_ * 100) / 100;
                    tip("Apply to tau. Rebuild spks for the current result with \"Re-deconvolve\" on the right (keeps ROIs and traces).",
                        "tau に入れる。今の結果の spks は右の「Re-deconvolve」で作り直せる (検出と時系列はそのまま)");
                }
            }
            ImGui::SetNextItemWidth(120 * scale_);
            // No frame rate in the recording and none typed (said before Run, not after the motion is
            // measured): the box outlined, a line under it, and Run does not start (startRun).
            const bool noFs = fsMissing();
            gui::ProblemField fsField(noFs?gui::scanText(kNoFsText,"記録にフレームレートがありません。Run の前に Main の fs [Hz] を入力してください。"):"",scale_);
            ImGui::InputDouble("fs [Hz]", &ro_.fs, 0, 0, ro_.fs > 0 ? "%.3f" : (info_.fs > 0 ? "auto" : "enter"));
            fsField.finish();
            if(!noFs)tip(fmt("fs: frames (volumes) per second. 0 uses the recording rate (%s)", info_.fs > 0 ? fmt("%.3f Hz", info_.fs).c_str() : "unknown: enter manually"),
                fmt("fs: 1 秒のフレーム (ボリューム) 数。0 で記録から (%s)", info_.fs > 0 ? fmt("%.3f Hz", info_.fs).c_str() : "分からない: 入れる"));
            drawFsWarning(fsMissing());
            ImGui::SetNextItemWidth(120 * scale_);
            ImGui::InputInt("nbinned", &ro_.nbinned);
            tip("nbinned: maximum number of time bins used for ROI detection", "nbinned: 検出に使うビンの数の上限");
        }
        if (category("Registration")) {
            ImGui::BeginDisabled(!prepPath_.empty());
            const char* modes[] = {"Auto", "Measure", "File", "None", "Viewer cache"};
            ImGui::SetNextItemWidth(150 * scale_);
            ImGui::Combo("##mcmode", &mc_.mode, modes, IM_ARRAYSIZE(modes));
            tip("Auto: use the main window's motion correction (_cached\\<name>_motion.json) if available, otherwise measure. With scan correction or a filter:\n"
                "use a result or cache with matching measurement settings and scan values, otherwise measure. Viewer cache: only use saved shifts for these scan coordinates, even if measurement settings differ. Measure: recompute (time-multiplex splits direct and delayed,\n"
                "and saves to _cached so view can also open it). File: use the selected planes' compatible result table; each required lane needs at least one measured shift (other frames are interpolated). If no selected reference, try a unique compatible other result, recording cache, then verified compatibility root. Incompatible references or different tables require Measure or a valid explicit file. None: no motion correction.",
                "Auto: メインのウィンドウの揺れ補正 (_cached\\<名前>_motion.json) があれば使い、なければ測る。走査補正かフィルタがあるときは、\n"
                "同じ設定・走査補正値で測った結果かキャッシュがあれば使い、なければ測る。Viewer cache: 計測設定が違っても同じ走査座標の保存済み補正だけを使い、再計測しない。Measure: 測り直す (time-multiplex は直進と\n"
                "delayed を別々に。_cached に残すので view でも見られる)。File: 選択 plane の適合表を優先、必要 lane に測定済み shift が最低1つ必要（他は補間）。参照が無ければ他の適合表、記録キャッシュ、記録確認済みの直下互換表の順。不適合や異なる表なら Measure または適合ファイルの明示指定。None: 補正しない");
            ImGui::SameLine();
            if (scanPlanReady()) ImGui::TextDisabled(scanPlan_->plan.motionCacheFound ? "cache found" : "no cache at scan check");
            else ImGui::TextDisabled("checking cache...");
            ImGui::BeginDisabled(mc_.mode==s2pview::Motion::kNone);
            const char* interpolations[]={"Saved / bilinear","Bilinear","Bicubic"};
            int interpolation=mc_.interpolation?(*mc_.interpolation==neo2p::core::motion::Interpolation::Bicubic?2:1):0;
            ImGui::SetNextItemWidth(155*scale_);
            if(ImGui::Combo("Interpolation",&interpolation,interpolations,3)){
                if(!interpolation)mc_.interpolation.reset();
                else mc_.interpolation=interpolation==2?neo2p::core::motion::Interpolation::Bicubic:neo2p::core::motion::Interpolation::Bilinear;
            }
            tip("Saved / bilinear: replay the result's effective interpolation from ops (old results: bilinear), or the table's interpolation for a standalone file. Conflicting result modes require an explicit selection or Measure. Explicit override is recorded in the run.",
                u8"保存値 / bilinear: 結果の ops に記録した実効補間を再現（旧結果は bilinear）、表を直接指定した時は表の補間を使用。結果の補間が競合する場合は明示選択または Measure。変更は run に記録します。");
            ImGui::EndDisabled();
            ImGui::BeginDisabled(mc_.mode == s2pview::Motion::kFile || mc_.mode == s2pview::Motion::kCache || mc_.mode == s2pview::Motion::kNone);
            ImGui::Checkbox("nonrigid", &mc_.nonrigid);
            tip("nonrigid: also estimate blockwise shifts when measuring. For weaker time-multiplex delayed signal, rigid was sharper (2026-10-30).",
                "nonrigid: ブロックごとのずれも (測るとき)。time-multiplex の delayed は信号が弱く、剛体のほうがくっきりした (2026-10-30)");
            ImGui::SameLine();
            ImGui::SetNextItemWidth(80 * scale_);
            ImGui::InputInt("block_size", &mc_.block, 0);
            tip("block_size: side length of nonrigid blocks [px] (32 / 64 / 128 / 256)", "block_size: 非剛体のブロックの一辺 [px] (32 / 64 / 128 / 256)");
            ImGui::SameLine();
            ImGui::BeginDisabled(!info_.scaleKnown);
            ImGui::Checkbox("real scale", &mc_.blockUm);
            ImGui::EndDisabled();
            {
                int bw = mc_.block, bh = mc_.block;
                if (info_.scaleKnown) motion::blockShape(mc_.block, info_.umPerPxX, info_.umPerPxY, bw, bh);
                tip(fmt("real scale: make blocks nearly square in physical length (shortens the side along the larger pixel axis by the pixel ratio; same as \"Square\" in view's Processing).\n"
                        "Prevents vertically elongated blocks on line-skipped recordings. Computed from pixels before x binning. This recording: %d x %d px.\n"
                        "Applies only when measuring, like block_size: in Auto mode with an existing motion file, the file's block size is kept (use Measure to recompute).",
                        mc_.blockUm ? bw : mc_.block, mc_.blockUm ? bh : mc_.block),
                    fmt("real scale: ブロックを実際の長さでほぼ正方形にする (画素の大きいほうの軸の辺を、画素の比だけ短くする。view の Processing の「Square」と同じ)。\n"
                        "行を間引いた記録では、そのままだとブロックが縦に長くなる。x のビニングの前の画素で決める。この記録: %d x %d px。\n"
                        "block_size と同じく測るときだけ効く: Auto で揺れのファイルがあるときはそのファイルのブロックのまま (Measure で測り直す)",
                        mc_.blockUm ? bw : mc_.block, mc_.blockUm ? bh : mc_.block));
            }
            ImGui::EndDisabled();
            ImGui::EndDisabled();
        }
        {
            // Define area: a stage of its own between the registration and the detection
            const AreaStatus& area = areaStatus();
            if (category("Define area", !area.error.empty() || areaDemo_)) {
                if (!area.error.empty()) ImGui::TextColored(ImVec4(1, .5f, .3f, 1), "%s", area.error.c_str());
                else ImGui::TextUnformatted(area.text.c_str());
                if (ImGui::Button("Draw area...")) openArea();
                tip("The area ROIs are looked for in, drawn on the (motion-corrected) image: polygons or rectangles, their union. The detection\n"
                    "reads that area only from the start (Suite2p: no candidate and no ROI pixel outside; LCCD, neoSoma and neoSoma CNN: no cell whose middle is outside),\n"
                    "inside the margins below (Detection) and the motion's edges. No area: the whole image. Kept with the run, not in a preset.",
                    "ROI を探す領域を (揺れ補正後の) 画像の上に描く: 多角形か矩形、いくつ描いてもその合わせた範囲。検出ははじめからそこだけを読む\n"
                    "(Suite2p: 領域の外には候補も ROI の画素もできない。LCCD、neoSoma、neoSoma CNN: 中心が外にある細胞を作らない)。\n"
                    "下の margins (Detection) と揺れ補正の縁の内側で。領域なし: 画像全体。Run の設定として残り、プリセットには入らない");
                ImGui::SameLine();
                ImGui::BeginDisabled(ro_.detectArea.empty());
                if (ImGui::Button("Clear##definearea")) ro_.detectArea = {}, areaDraft_.clear();
                ImGui::EndDisabled();
            }
        }
        if (category("Detection")) {
            int methodIndex = int(ro_.detect.method);
            ImGui::SetNextItemWidth(200 * scale_);
            if (ImGui::Combo("Detector", &methodIndex, kDetectorNames, IM_ARRAYSIZE(kDetectorNames))) {
                const auto previous = ro_.detect.method;
                const auto next = neo2p::DetectMethod(methodIndex);
                rememberClassifier(next);
                classifier_ = neo2p::switchedClassifier(previous, next, classifier_, classifierBeforeSoma_);
                ro_.detect.method = next;
                // Retain the LCCD/Hybrid radius while comparing either neoSoma detector.
                if (previous != neo2p::DetectMethod::NeoSoma && next != neo2p::DetectMethod::NeoSoma &&
                    previous != neo2p::DetectMethod::NeoSomaCnn && next != neo2p::DetectMethod::NeoSomaCnn)
                    ro_.detect.lccdRadius = 0;
            }
            const bool somaOnly = ro_.detect.method == neo2p::DetectMethod::NeoSoma;
            const bool cnn = ro_.detect.method == neo2p::DetectMethod::NeoSomaCnn;
            tip("neoSoma uses anatomy and local activity with its own classifier. neoSoma CNN estimates centres and masks "
                "and selects the highest ranked candidates. The additional classifier starts off for CNN.",
                "neoSoma は形状と局所活動を使い、専用の分類器で判定します。neoSoma CNN は中心と輪郭を推定して"
                "上位の候補を選びます。CNN の追加分類器は初期設定でオフです。");
            if (cnn) {
                cnnDeviceCombo(ro_.detect.cnnDevice, "CNN device");
                wandOption(ro_.detect.cnnWand);
                scaleOption(ro_.detect.somaMultiScale);
                bool useCnn = classifier_ == neo2p::kCnnClassifier;
                if (cnnClassifierOption(useCnn)) setCnnClassifier(useCnn);
                ImGui::TextWrapped("%s", gui::scanText(
                    "CNN uses its training scale as the reference. Diameter affects ROI statistics only. "
                    "Automatic bins are about 1 s. Detection needs at least two bins.",
                    "CNN は学習時のスケールを基準に検出します。設定径は ROI 統計にのみ使います。"
                    "自動設定では約 1 秒ごとにまとめます。検出には 2 ビン以上が必要です。"));
            }
            if (neo2p::usesLccd(ro_.detect.method)) {
                ImGui::SetNextItemWidth(120 * scale_);
                double threshold = ro_.detect.lccdThreshold;
                if (ImGui::InputDouble("LCCD threshold (Z)", &threshold, 0, 0, "%.2f") && std::isfinite(threshold) && threshold > 0)
                    ro_.detect.lccdThreshold = threshold;
                tip("LCCD uses a robust Z threshold on each time block. Higher values keep fewer, stronger soma candidates.",
                    "時間ブロックごとにロバスト Z スコアで細胞体を検出します。閾値が高いほど強い候補だけが残ります。");
                ImGui::SetNextItemWidth(120 * scale_);
                double radius = ro_.detect.lccdRadius;
                if (ImGui::InputDouble("LCCD radius [px]", &radius, 0, 0, radius > 0 ? "%.2f" : "from diameter") && std::isfinite(radius))
                    ro_.detect.lccdRadius = radius <= 0 ? 0 : std::clamp(radius, 2.0, 100.0);
                tip("Auto-optimize selects the LCCD radius. Set 0 to use diameter.",
                    "自動最適化で LCCD の半径を選びます。0 を指定すると diameter を使います。");
            }
            if (somaOnly) {
                ImGui::SetNextItemWidth(120 * scale_);
                double threshold = ro_.detect.somaThreshold;
                if (ImGui::InputDouble("neoSoma threshold", &threshold, 0, 0, "%.2f") && std::isfinite(threshold) && threshold > 0)
                    ro_.detect.somaThreshold = threshold;
                tip("Higher thresholds keep stronger candidates. Set diameter to the outer cell-body size. "
                    "3.5 uses the benchmark sensitivity.",
                    "閾値を上げると強い候補だけを残します。diameter は細胞体の外径です。ベンチマークの設定は 3.5 です。");
                wandOption(ro_.detect.somaWand);
                ImGui::BeginDisabled(!ro_.detect.somaWand);
                ImGui::Checkbox("Expand undersized ROI masks", &ro_.detect.somaWandGrow);
                ImGui::EndDisabled();
                tip("Allow Magic wand to add pixels when the mean and temporal deviation support a wider contour. Added pixels enter fluorescence extraction.",
                    "平均画像と時間標準偏差画像が外側の輪郭を支持するとき、Magic wand で ROI に画素を追加します。追加画素は蛍光抽出に使います。");
                scaleOption(ro_.detect.somaMultiScale);
                const char* polarityNames[] = {"Auto", "Bright", "Dark", "Both"};
                int polarity = int(ro_.detect.somaPolarity);
                ImGui::SetNextItemWidth(120 * scale_);
                if (ImGui::Combo("Soma polarity", &polarity, polarityNames, IM_ARRAYSIZE(polarityNames)))
                    ro_.detect.somaPolarity = neo2p::SomaPolarity(polarity);
                tip("Auto uses bright somata and coherent activity, switching to dark contours when dark rings dominate. "
                    "Both adds dark contours after bright and active cells.",
                    "Auto は明るい細胞体と活動を使い、暗いリングが優勢な視野では暗い細胞の輪郭を検出します。"
                    "Both は明るい細胞と活動を先に検出し、暗い細胞を追加します。");
                bool useSoma = classifier_ == neo2p::kSomaClassifier;
                if (ImGui::Checkbox("Use neoSoma classifier (beta)", &useSoma)) {
                    if (useSoma) classifierBeforeSoma_ = classifier_;
                    classifier_ = useSoma ? neo2p::kSomaClassifier : classifierBeforeSoma_;
                }
                somaClassifierTip();
            }
            ImGui::SetNextItemWidth(160 * scale_);
            double d[2] = {ro_.detect.diameter[0], ro_.detect.diameter[1]};
            if (ImGui::InputScalarN("diameter [px]", ImGuiDataType_Double, d, 2, nullptr, nullptr, "%.0f"))
                ro_.detect.diameter[0] = std::max(1.0, d[0]), ro_.detect.diameter[1] = std::max(1.0, d[1]);
            tip(fmt("diameter: expected cell diameter y, x [px] (currently %.1f x %.1f µm). Default is 10 µm.", ro_.detect.diameter[0] * umY(), ro_.detect.diameter[1] * umX()),
                fmt("diameter: 細胞の直径 y, x [px] (いま %.1f x %.1f µm)。既定は 10 µm", ro_.detect.diameter[0] * umY(), ro_.detect.diameter[1] * umX()));
            ImGui::SameLine();
            if (ImGui::SmallButton("Estimate##size")) estimateSize();  // (called Auto until 2026-11-30: one word for both estimates)
            tip("Estimates median bright blob size (DoG 1-12 µm; excludes planes stuck at the minimum size as noise) from each selected plane's mean image\n"
                "(uses output mean after Run, or reads 200 frames before Run), yielding diameter (y and x in px), spatial_scale (closest of 6/12/24/48 px), and min_size (half diameter).\n"
                "Click Use to apply. After Run, also reports detected cell sizes.",
                "選んだ plane それぞれの平均像 (Run した後はその出力、前は 200 フレームを読む) の明るい塊の大きさ (ガウスの差、1-12 µm) の中央値から\n"
                "(いちばん小さい大きさに張り付いた plane は雑音として除く)、\n"
                "diameter (y と x の画素それぞれ)、spatial_scale (6 / 12 / 24 / 48 px のうち diameter に近いもの)、min_size (直径の半分) を出す。\n"
                "Use で入れる。Run した後は、見つかった細胞の大きさも出す");
            // From the selected ROIs alone: the median of their sizes (as the table's), no image read
            ImGui::BeginDisabled(plane_ < 0 || select_.chosen.empty() || job_.joinable());
            if (ImGui::SmallButton("Estimate from selected ROIs##size")) estimateSizeSelected();
            ImGui::EndDisabled();
            tip("The median size of the ROIs selected on the right (their cell body's equivalent diameter, as in the table). Click Use to apply.",
                "右で選んでいる ROI の大きさ (細胞体と同じ面積の円の直径、表と同じ値) の中央値。Use で入れる");
            if (job_.joinable() && jobKind_ == kSize) ImGui::TextDisabled("%s", prog_.stage().c_str());
            if (!sizeText_.empty()) {  // the estimate on screen, each plane's in its tooltip
                const size_t nl = sizeText_.find('\n');
                ImGui::TextDisabled("%s", sizeText_.substr(0, nl).c_str());
                if (nl != std::string::npos) tip(sizeText_.substr(nl + 1));
                if (sizeUm_ > 0) {
                    ImGui::SameLine();
                    if (ImGui::SmallButton("Use##size")) {
                        const s2p::AutoSettings a = s2p::autoSettings(sizeUm_, umY(), umX());
                        ro_.detect.diameter[0] = a.diameterPx[0], ro_.detect.diameter[1] = a.diameterPx[1];
                        ro_.detect.spatialScale = a.spatialScale, ro_.minDiameterUm = a.minDiameterUm;
                        // the settings that go with the size, as one 
                        ro_.detect.highpassNeuropil = a.spatialHpDetect, ro_.detect.lccdRadius = 0;
                    }
                    {
                        const s2p::AutoSettings a = s2p::autoSettings(sizeUm_, umY(), umX());
                        tip(fmt("Apply diameter %.0f x %.0f px, spatial_scale %d, spatial_hp_detect %d px (twice the diameter), min_size %.1f µm,\n"
                                "and lccd_radius 0 (half the diameter) (at current pixel size %.2f x %.2f µm).\n"
                                "spatial_scale also sets the detection's threshold (the larger, the stricter).",
                                a.diameterPx[0], a.diameterPx[1], a.spatialScale, a.spatialHpDetect, a.minDiameterUm, umY(), umX()),
                            fmt("diameter %.0f x %.0f px、spatial_scale %d、spatial_hp_detect %d px (直径の 2 倍)、min_size %.1f µm、\n"
                                "lccd_radius 0 (直径の半分) を入れる (いまの画素 %.2f x %.2f µm で)。\n"
                                "spatial_scale は検出のしきい値も決める (大きいほど厳しい)",
                                a.diameterPx[0], a.diameterPx[1], a.spatialScale, a.spatialHpDetect, a.minDiameterUm, umY(), umX()));
                    }
                }
            }
            if (!cnn) {
                ImGui::BeginDisabled(somaOnly);
                ImGui::SetNextItemWidth(120 * scale_);
                ImGui::InputInt("spatial_scale", &ro_.detect.spatialScale);
                ro_.detect.spatialScale = std::clamp(ro_.detect.spatialScale, 0, 4);
                tip("spatial_scale: 1-4 = 6 / 12 / 24 / 48 px; it also sets the detection's threshold (threshold_scaling x 5 x spatial_scale).\n"
                    "0 = estimated from the data (the scale most of the 50 strongest blobs are strongest at; run.txt gives the votes).\n"
                    "Set it when the estimate splits from one recording to the next.",
                    "spatial_scale: 1-4 で 6 / 12 / 24 / 48 px。検出のしきい値も決める (threshold_scaling x 5 x spatial_scale)。\n"
                    "0 はデータから推定 (いちばん強い 50 個の塊がいちばん強く出る大きさの多数決。run.txt に票)。\n"
                    "記録ごとに推定が割れるときは決めて入れる");
                ImGui::EndDisabled();
            }
            ImGui::SetNextItemWidth(120 * scale_);
            ImGui::InputDouble("min_size [µm]", &ro_.minDiameterUm, 0, 0, ro_.minDiameterUm > 0 ? "%.1f" : "off");
            ro_.minDiameterUm = std::max(0.0, ro_.minDiameterUm);
            tip("min_size: marks ROIs smaller than this soma diameter (from pixel area) as Not a cell after Run (does not delete; 0 = disabled).\n"
                "Original classifier predictions are preserved in iscell_classifier.npy.",
                "min_size: 細胞体の大きさ (面積からの直径) がこれより小さい ROI を、Run の後に Not a cell にする (消さない。0 で何もしない)。\n"
                "分類器の判定は iscell_classifier.npy に残る");
            ImGui::SameLine();
            ImGui::EndDisabled();
            ImGui::BeginDisabled(busy || plane_ < 0 || !(ro_.minDiameterUm > 0));
            if (ImGui::SmallButton("Apply##minsize")) applyMinSize();
            tip("Apply the current min_size to the plane open on the right (marks small cells as Not a cell)",
                "右で開いている plane の結果に、いまの min_size をかける (小さい cell を Not a cell に)");
            ImGui::EndDisabled();
            ImGui::BeginDisabled(busy);
            if (!minNote_.empty()) ImGui::TextDisabled("%s", minNote_.c_str());
            if (!cnn) {
                ImGui::BeginDisabled(somaOnly);
                ImGui::SetNextItemWidth(120 * scale_);
                ImGui::InputDouble("threshold_scaling", &ro_.detect.thresholdScaling, 0, 0, "%.2f");
                tip("threshold_scaling: higher values keep fewer, stronger ROIs", "threshold_scaling: 大きいほど少なく、強い ROI だけ");
                ImGui::EndDisabled();
            }
            ImGui::SetNextItemWidth(120 * scale_);
            ImGui::InputDouble("max_overlap", &ro_.detect.maxOverlap, 0, 0, "%.2f");
            if (somaOnly)
                tip("max_overlap: maximum overlapping pixel fraction per ROI (NeoSoma also suppresses near duplicates, with an upper limit of 0.5).",
                    "max_overlap: ROI ごとの重複画素割合の上限です（NeoSoma は重複候補を除くため、最大でも 0.5）。");
            else
                tip("max_overlap: discard ROIs whose overlapping pixel fraction exceeds this value", "max_overlap: ほかと重なる画素がこの割合を超える ROI は捨てる");
            if (!cnn) {
                ImGui::SetNextItemWidth(120 * scale_);
                if (ImGui::InputInt("high_pass", &ro_.detect.highpassTime)) ro_.detect.highpassTime = std::max(1, ro_.detect.highpassTime);
                if (somaOnly)
                    tip("NeoSoma: centred temporal baseline window in bins (at least eight decay times); used only for detection.",
                        "NeoSoma: 検出時だけ、時間方向の中心化移動平均を引く窓のビン数（少なくとも tau の約 8 倍）です。");
                else
                    tip("high_pass: temporal high-pass filter (subtracts the mean of each run of this many bins; below 10, as suite2p, the bins smoothed by a Gaussian of this many bins (sigma): for one-photon recordings)",
                        "high_pass: 時間方向の高域通過 (この数のビンごとの平均を引く。10 未満では suite2p と同じく、この数のビンを σ とするガウスで平滑化したものを引く: 1-photon の記録向け)");
                ImGui::SetNextItemWidth(120 * scale_);
                ImGui::InputInt("spatial_hp_detect", &ro_.detect.highpassNeuropil);
                if (somaOnly)
                    tip("NeoSoma: spatial background subtraction window [px], at least twice the expected cell diameter along each axis.",
                        "NeoSoma: 空間背景の平均を引く窓の幅 [px]（各軸で少なくとも細胞体直径の約 2 倍）です。");
                else
                    tip("spatial_hp_detect: spatial high-pass filter (subtracts box mean of this width [px])", "spatial_hp_detect: 空間の高域通過 (この大きさ [px] の箱の平均を引く)");
            }
            ImGui::SetNextItemWidth(120 * scale_);
            ImGui::InputInt("max_iterations", &ro_.detect.maxRois);
            tip("max_iterations: maximum number of ROIs to detect", "max_iterations: 探す ROI の数の上限");
            if (!cnn) {
                bool somaCrop = ro_.detect.somaCrop && !somaOnly;
                ImGui::BeginDisabled(somaOnly);
                if (ImGui::Checkbox("soma_crop", &somaCrop)) ro_.detect.somaCrop = somaCrop;
                tip("soma_crop: exclude pixels extending outside the soma when computing ROI statistics (NeoSoma masks are already restricted to the cell body).",
                    "soma_crop: 細胞体の外に伸びた画素を統計から除く（NeoSoma は最初から細胞体に限定したマスクです）。");
                ImGui::EndDisabled();
                ImGui::SameLine();
                ImGui::Checkbox("connected", &ro_.detect.connected);
                if (somaOnly)
                    tip("NeoSoma always keeps a connected foreground; checked: 4-connected instead of 8-connected.",
                        "NeoSoma は常に連結した前景を使います。チェックすると 8 近傍ではなく 4 近傍で連結します。");
                else tip("connected: keep only pixels 4-connected to the peak-lambda pixel (suite2p's get_connected).\n"
                    "In suite2p this applies only when sparse_mode is off (so not with its sparse_mode default); here it runs after detection.",
                    "connected: ROI を、λ が最大の画素とつながった部分だけにする (4 近傍、suite2p の get_connected)。\n"
                    "suite2p は sparse_mode を切ったときだけ使い、既定の sparse_mode では効いていない。ここでは検出の後に使う");
                const bool noPca = !neo2p::usesSuite2p(ro_.detect.method) || !prepPath_.empty() || (presetFilters_ && ro_.preprocessing.filters.active());
                bool denoise = ro_.denoise && !noPca;
                ImGui::BeginDisabled(noPca);
                if (ImGui::Checkbox("denoise", &denoise)) ro_.denoise = denoise;
                tip("PCA-smooth the binned movie in 64 px blocks for Suite2p. In Hybrid this applies to the Suite2p branch only.\n"
                    "Denoise is unavailable with LCCD and NeoSoma (NeoSoma has its own detection-only filters). It can reduce structured noise such as vertical stripes.",
                    "Suite2p の検出前にビン動画を 64 px ごとに PCA で平滑化します。Hybrid では Suite2p 側だけに適用します。\n"
                    "LCCD と NeoSoma では適用されません（NeoSoma は独自の検出用フィルタを使います）。縦縞のような構造的なノイズを減らせることがあります。");
                ImGui::EndDisabled();
            }
            ImGui::SetNextItemWidth(200 * scale_);
            ImGui::InputInt4("margins [px]", ro_.margin);
            for (int& m : ro_.margin) m = std::max(0, m);
            tip("Edges excluded from detection: top, bottom, left, right (in Run pixels, i.e., after x binning; suite2p yrange/xrange). Takes max with motion-correction margin.",
                "検出で除く縁: 上、下、左、右 (Run の画素で、x を 1/2 にしたらその後の画素。suite2p の yrange / xrange)。揺れ補正の縁と大きいほう");
        }
        if (category("Extraction")) {
            ImGui::SetNextItemWidth(120 * scale_);
            ImGui::InputDouble("neucoeff", &ro_.extract.neuropilCoefficient, 0, 0, "%.2f");
            tip("neucoeff: uses F - neucoeff * Fneu for statistics and spike deconvolution", "neucoeff: F − neucoeff × Fneu を統計とスパイク推定に使う");
            ImGui::SetNextItemWidth(120 * scale_);
            ImGui::InputInt("inner_neuropil_radius", &ro_.extract.innerNeuropilRadius);
            tip("inner_neuropil_radius: gap between ROI and neuropil annulus [px]", "inner_neuropil_radius: ROI とニューロピルの間を空ける [px]");
            ImGui::SetNextItemWidth(120 * scale_);
            ImGui::InputInt("min_neuropil_pixels", &ro_.extract.minNeuropilPixels);
            tip("min_neuropil_pixels: minimum number of neuropil pixels", "min_neuropil_pixels: ニューロピルの画素の最小数");
            ImGui::Checkbox("allow_overlap", &ro_.extract.allowOverlap);
            tip("allow_overlap: include overlapping pixels between ROIs", "allow_overlap: ROI の重なった画素も使う");
        }
        if (category("Deconvolution")) {
            ImGui::SetNextItemWidth(120 * scale_);
            ImGui::InputDouble("win_baseline [s]", &ro_.extract.winBaseline, 0, 0, "%.0f");
            tip("win_baseline: window for maximin baseline", "win_baseline: ベースライン (maximin) の窓");
            ImGui::SetNextItemWidth(120 * scale_);
            ImGui::InputDouble("sig_baseline", &ro_.extract.sigBaseline, 0, 0, "%.1f");
            tip("sig_baseline: Gaussian sigma before baseline [trace samples]", "sig_baseline: ベースラインの前のガウスの σ [時系列サンプル]");
        }
        if (category("Classification")) {
            const bool somaDetector = ro_.detect.method == neo2p::DetectMethod::NeoSoma;
            const bool cnnDetector = ro_.detect.method == neo2p::DetectMethod::NeoSomaCnn;
            const bool custom = !classifier_.empty() && classifier_ != neo2p::kBuiltinClassifier && !neo2p::detectorClassifier(classifier_);
            const char* preview = custom ? "Custom JSON" : classifier_.empty() ? "Off" :
                                  classifier_ == neo2p::kCnnClassifier ? "neoSoma CNN (beta)" :
                                  classifier_ == neo2p::kSomaClassifier ? "neoSoma (Neurofinder, beta)" : "Suite2p (built-in)";
            ImGui::SetNextItemWidth(220 * scale_);
            if (ImGui::BeginCombo("Classifier", preview)) {
                if (ImGui::Selectable("Suite2p (built-in)", classifier_ == neo2p::kBuiltinClassifier))
                    classifier_ = neo2p::kBuiltinClassifier;
                ImGui::BeginDisabled(!somaDetector);
                if (ImGui::Selectable("neoSoma (Neurofinder, beta)", classifier_ == neo2p::kSomaClassifier) &&
                    classifier_ != neo2p::kSomaClassifier) {
                    classifierBeforeSoma_ = classifier_;
                    classifier_ = neo2p::kSomaClassifier;
                }
                ImGui::EndDisabled();
                if (somaDetector) somaClassifierTip();
                ImGui::BeginDisabled(!cnnDetector);
                if (ImGui::Selectable("neoSoma CNN (beta)", classifier_ == neo2p::kCnnClassifier)) setCnnClassifier(true);
                ImGui::EndDisabled();
                if (cnnDetector) cnnClassifierTip();
                if (ImGui::Selectable("Custom JSON...", custom)) chooseFile(classifier_, L"json\0*.json\0");
                if (ImGui::Selectable("Off", classifier_.empty())) classifier_.clear();
                ImGui::EndCombo();
            }
            tip("Each neoSoma classifier requires its matching detector. Off keeps all candidates as cells without a score.",
                "各 neoSoma 分類器は同名の検出器で使えます。Off では全候補がスコアなしで細胞になります。");
            if (custom) {
                ImGui::SetNextItemWidth(-60 * scale_);
                inputText("##cls", classifier_);
                tip("Classifier JSON made in this window or by tools/suite2p_classifier.py.",
                    "この画面か tools/suite2p_classifier.py で作成した分類器の JSON を使います。");
                ImGui::SameLine();
                if (ImGui::SmallButton("...##cls")) chooseFile(classifier_, L"json\0*.json\0");
            }
            // A classifier fitted to this output's ROIs as they are labelled now 
            ImGui::BeginDisabled(planes_.empty());
            if (ImGui::SmallButton("Make classifier from this run")) makeClassifier();
            ImGui::EndDisabled();
            tip("Fit a classifier to every plane's ROIs of this output as they are labelled now (Cell / Not a cell, after your curation), from skew, compact, npix_norm and snr, as suite2p fits its own.\n"
                "Written as neo2p_classifier.json in the output folder and put in the box above. Needs 200 ROIs or more, and 10 or more of each label.\n"
                "To make it the default, copy it beside the executable or into ~/.neo2p.",
                "この出力の全部の plane の ROI と、いまのラベル (Cell / Not a cell、手で直した後のもの) に分類器を当てはめる (skew、compact、npix_norm、snr から。suite2p が自分の分類器を作るのと同じ計算)。\n"
                "出力のフォルダに neo2p_classifier.json として書き、上の欄に入れる。ROI が 200 個以上、どちらのラベルも 10 個以上要る。\n"
                "既定にするには、exe の隣か ~/.neo2p にコピーする");
            if (!clsNote_.empty()) ImGui::TextWrapped("%s", clsNote_.c_str());
            ImGui::BeginDisabled(planes_.empty() || job_.joinable());
            if (ImGui::SmallButton("Make NeoProb classifier")) makeRichClassifier();
            ImGui::EndDisabled();
            tip("Train the 11-feature NeoProb classifier on the current labels and save neo2p_rich_classifier.json in the output folder.",
                "現在のラベルで 11 指標の NeoProb 分類器を学習し、出力フォルダに neo2p_rich_classifier.json を保存");
            ImGui::SameLine();
            if (ImGui::SmallButton("Load NeoProb classifier...")) {
                std::string file;
                if (chooseFile(file, L"json\0*.json\0") && loadRichClassifier(file)) richAuto_ = false;
            }
            if (richClassifier_) {
                ImGui::SameLine();
                if (ImGui::SmallButton("Use NeoScore")) {
                    richAuto_ = false;
                    loadRichClassifier({});
                }
            }
            if (!richNote_.empty()) ImGui::TextWrapped("%s", richNote_.c_str());
        }
        if (category("Output")) {
            ImGui::SetNextItemWidth(-60 * scale_);
            if (inputText("##out", outDir_)) outputEdited_ = true;
            if (outputEdited_ && ImGui::IsItemDeactivatedAfterEdit()) { outputEdited_ = false; loadPlanes(); }
            tip("save_path: per plane<k>, writes F.npy, Fneu.npy, spks.npy, iscell.npy, stat.npy (suite2p format), stat.json, meanImg/maxImg.npy, and ops.json\n"
                "(checking data.bin (suite2p) also writes registered frames to data.bin).",
                "save_path: plane<k> ごとに F.npy、Fneu.npy、spks.npy、iscell.npy、stat.npy (suite2p と同じ形)、stat.json、meanImg / maxImg.npy、ops.json\n"
                "(data.bin (suite2p) を選ぶと、揺れ補正したフレームの data.bin も)");
            ImGui::SameLine();
            if (ImGui::SmallButton("...##out") && chooseFolder(outDir_)) loadPlanes();
            ImGui::Checkbox("keep binned.npy", &ro_.keepBinned);
            ImGui::SameLine();
            ImGui::Checkbox("data.bin (suite2p)", &ro_.writeBin);
            tip("plane<k>\\data.bin: registered int16 frames (with AD zero subtracted, after x binning). Compatible with suite2p's registered binary\n"
                "(reg_file in ops), allowing playback or custom ROI trace extraction in suite2p GUI. Size: Ly x Lx x 2 bytes per frame.",
                "plane<k>\\data.bin: 揺れ補正したフレームを int16 で (AD のゼロを引いた値、x のビンの後)。suite2p の registered binary\n"
                "(ops の reg_file) なので、suite2p の GUI で動画を見たり、描いた ROI の時系列を出したりできる。1 フレーム Ly x Lx x 2 バイト");
        }
        categoryEnd();  // the last category's box
        ImGui::EndDisabled();
        pastRunTop_ = settingsTop, pastRunBottom_ = ImGui::GetCursorScreenPos().y;  // (the click and its dialog: after EndDisabled)
        ImGui::Spacing();
        if (!busy && !historyViewing()) {
            std::string deviceError;
            const auto& selectedFilters=presetFilters_?ro_.preprocessing.filters:scanPlanReady()?scanPlan_->plan.options.filters:ro_.preprocessing.filters;
            const bool deviceOk=neo2p::preprocess::validateDeepCadSelection(selectedFilters.deepcad,selectedFilters.active(),deviceError);
            if(!deviceOk){ImGui::PushStyleColor(ImGuiCol_Text,ImVec4(1,.45f,.35f,1));ImGui::TextWrapped("%s",deviceError.c_str());ImGui::PopStyleColor();}
            else if(scanPlanReady()&&scanPlan_->plan.options.filters.active()&&scanPlan_->plan.options.filters.deepcad.enabled&&scanPlan_->plan.options.filters.deepcad.device=="cpu")
                ImGui::TextWrapped("%s",gui::scanText(neo2p::preprocess::deepCadCpuWarning(),"警告: CPU で DeepCAD を実行します。学習は非常に遅く、推論にも長時間かかる場合があります。"));
            ImGui::BeginDisabled(!sessionErr_.empty()||!prepErr_.empty()||!scanPlanReady()||!deviceOk);  // the recordings ticked cannot be joined
            drawFsWarning(fsMissing());  // beside Run too: fs is far above
            {  // Run in the accent's colour (brighter), a separator before what works on a result there
                const ImVec4 ac = ImGui::GetStyleColorVec4(ImGuiCol_CheckMark);
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(ac.x, ac.y, ac.z, 0.70f));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(ac.x, ac.y, ac.z, 0.85f));
                ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(ac.x, ac.y, ac.z, 1.f));
                ImGui::BeginDisabled(!deviceOk);
                if (ImGui::Button("Run", ImVec2(-1, ImGui::GetFrameHeight() * 1.3f))) startRun(ro_);
                ImGui::EndDisabled();
                ImGui::PopStyleColor(3);
            }
            tip("Registration -> single-pass binning -> detection -> traces (re-reads per plane) -> OASIS -> classifier",
                "揺れ補正 (Registration) → 1 回の読みでビン → 検出 → 時系列 (plane ごとにもう一度読む) → OASIS → 分類器");
            runWaitNote();
            ImGui::Spacing();
            ImGui::Separator();
            ImGui::Spacing();
            ImGui::BeginDisabled(planes_.empty());
            if (ImGui::Button(fmt("Re-deconvolve (tau %.2f s)", ro_.tau).c_str(), ImVec2(-1, 0))) redeconvolveAll();
            ImGui::EndDisabled();
            tip("Recompute spks for every plane in the output using this tau (keeps detected ROIs and raw traces; takes a few seconds)",
                "出力のすべての plane の spks を、この tau で作り直す (検出と時系列はそのまま。数秒)");
            if (ro_.detect.method != neo2p::DetectMethod::NeoSomaCnn) {
                // The settings from the result open on the right, then Run again
                ImGui::BeginDisabled(plane_ < 0 || !sessionErr_.empty() || !scanPlanReady() || (scanPlanReady() && scanPlan_->plan.options.filters.active()) || (presetFilters_ && ro_.preprocessing.filters.active()));
                if (ImGui::Button("Auto-optimize and re-run (beta)##autoopt", ImVec2(-1, 0))) autoOptimizeRun();
                ImGui::EndDisabled();
                tip("Estimate tau and size from the selected ROIs or cells. Tune the selected detector on one plane's bins,\n"
                    "then run all selected planes with the winning settings. Hybrid tunes both detectors.\n"
                    "NeoSoma keeps the chosen outer diameter and tunes its Z threshold.",
                    "選択 ROI または細胞から tau とサイズを推定し、1 面のビン動画で選択中の検出器を最適化します。\n"
                    "Hybrid は両方の検出器を最適化します。採用設定で選択した全平面を実行します。\n"
                    "NeoSoma は指定した細胞体外径を維持し、Z 閾値を最適化します。");
                if (scanPlanReady() && scanPlan_->plan.options.filters.active()) ImGui::TextWrapped("%s",gui::scanText("Auto-optimize searches unfiltered bins (including PCA). Clear the filter preset first.","Auto-optimize はフィルタなしのビン（PCAを含む）を探索します。先にフィルタ設定を解除してください。"));
                // The number of trials ("the rounds should be given"), typed or by - / + (a drag was not plain)
                ImGui::InputInt("trials (0: all)##opttrials", &ro_.optimizeTrials);
                ro_.optimizeTrials = std::clamp(ro_.optimizeTrials, 0, 30);
                tip("Auto-optimize: at most this many detection trials per detector, the current settings first (0: all, up to 7 for NeoSoma, 12 to 15 otherwise).\n"
                    "Each trial is one detection on the plane's bins (at most 1000 of them, from the middle of the run).",
                    "Auto-optimize: 検出器ごとの試行の数の上限 (今の設定から。0: すべて、NeoSoma は最大 7 回、その他は 12-15 回)。\n"
                    "1 回の試行は、その面のビン (中ほどの最大 1000 個) での検出 1 回。");
            }
            ImGui::EndDisabled();
        } else if (job_.joinable()) {
            jobProgress(-70 * scale_);
            ImGui::SameLine();
            if (ImGui::Button("Cancel", ImVec2(-1, 0))) cancel_ = true;
            if(jobKind_==kRun){
                auto [status,warning]=prog_.deepCad();
                if(!warning.empty()){
                    ImGui::PushStyleColor(ImGuiCol_Text,ImVec4(1,.36f,.25f,1));
                    ImGui::TextWrapped("%s",gui::scanText("WARNING: temporal noise correlation violates Noise2Noise; DeepCAD may be ineffective.","警告: ノイズの時間相関により Noise2Noise の前提が崩れています。DeepCAD が効かない可能性が高いです。"));
                    ImGui::TextWrapped("%s",warning.c_str());ImGui::PopStyleColor();
                }
                gui::drawDeepCadProgress(status);
            }
        }
        if (!jobErr_.empty()) {
            ImGui::PushStyleColor(ImGuiCol_Text,ImVec4(1,0.45f,0.35f,1));
            ImGui::TextWrapped("%s",jobErr_.c_str());
            ImGui::PopStyleColor();
        }
        if (!optNote_.empty()) ImGui::TextWrapped("%s", optNote_.c_str());
        drawLog();
        ImGui::EndDisabled();
        editPastRun(pastRunTop_, pastRunBottom_);  // outside every disabled block, so that its dialog's buttons work
    }
    // A time as read: "8.0 s", "2 min 05 s"
    static std::string stageTime(double s) {
        if (!(s >= 0)) s = 0;
        if (s < 60) return fmt("%.1f s", s);
        const int t = int(s + 0.5);
        return t < 3600 ? fmt("%d min %02d s", t / 60, t % 60) : fmt("%d h %02d min", t / 3600, t / 60 % 60);
    }
    // The log's lines that say what came out (a summary): the diagnostics left to the full log (the
    // settings' json, the readers' and the stages' seconds, the resolved geometry, the denoise diagnostics).
    static std::vector<std::string> logSummary(const std::string& log) {
        std::vector<std::string> out;
        size_t i = 0;
        while (i < log.size()) {
            size_t e = log.find('\n', i);
            if (e == std::string::npos) e = log.size();
            std::string line = log.substr(i, e - i);
            i = e + 1;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line.size() > 600) continue;
            const auto starts = [&](const char* p) { return line.rfind(p, 0) == 0; };
            if (starts("preprocessing: ") || starts("scan resolved geometry") || starts("Step 8 denoise:")) continue;
            if (line.find("(thread-s)") != std::string::npos || line.find("(s): ") != std::string::npos || line.find("(wall)") != std::string::npos) continue;
            out.push_back(std::move(line));
        }
        return out;
    }
    // The log under the settings: a category of its own, folded as the others; open when a run starts
    // and when it ends. Its summary: each stage with its time (live while the run goes) and, after the run, under each
    // stage the report's lines it wrote (Progress::StageStart::reportAt; the lines before the first stage under the
    // first); the whole log in a box of fixed height that scrolls; Copy, and run.txt opened. Readable and usable while
    // a past run is viewed (the settings disabled then).
    void drawLog() {
        const bool running = job_.joinable() && jobKind_ == kRun;
        const std::vector<s2p::Progress::StageStart> stages = running ? prog_.stages() : runStages_;
        const double end = running ? prog_.elapsed() : runEnd_;
        if (log_.empty() && stages.empty() && !running) return;  // (open at once on Run, before the first stage)
        ImGui::Spacing();
        const bool open = category("Log", logOpenOnce_, 0.75f);  // its header darker than the settings' 
        logOpenOnce_ = false;
        if (!open) return categoryEnd();
        if (running && stages.empty()) ImGui::TextDisabled("Starting...");
        const ImGuiContext& g = *ImGui::GetCurrentContext();
        ImGui::PushStyleVar(ImGuiStyleVar_Alpha, g.DisabledStackSize > 0 ? g.DisabledAlphaBackup : ImGui::GetStyle().Alpha);
        ImGui::PushItemFlag(ImGuiItemFlags_Disabled, false);
        const ImVec4 accent = ImGui::GetStyleColorVec4(ImGuiCol_CheckMark), warn(1, .62f, .25f, 1);
        const auto lines = [&](const std::vector<std::string>& ls) {
            for (const auto& line : ls) {
                const bool w = line.find("WARNING") != std::string::npos;
                ImGui::PushStyleColor(ImGuiCol_Text, w ? warn : ImGui::GetStyleColorVec4(ImGuiCol_Text));
                ImGui::TextWrapped("%s", line.c_str());
                ImGui::PopStyleColor();
            }
        };
        // The report's part each stage wrote: [at[k], the next stage's at); a stage without its offset none
        const size_t L = log_.size();
        std::vector<size_t> at(stages.size(), std::string::npos);
        size_t first = std::string::npos;
        if (!running)
            for (size_t k = 0; k < stages.size(); ++k)
                if (stages[k].reportAt <= L) at[k] = stages[k].reportAt, first = std::min(first, at[k]);
        const auto part = [&](size_t k) {
            std::string s;
            if (k == 0 && first != std::string::npos) s = log_.substr(0, first);
            if (at[k] == std::string::npos) return s;
            size_t e = L;
            for (size_t j = k + 1; j < stages.size(); ++j)
                if (at[j] != std::string::npos) { e = std::max(at[j], at[k]); break; }
            return s + log_.substr(at[k], e - at[k]);
        };
        if (!stages.empty() && ImGui::BeginTable("##logstages", 2, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
            ImGui::TableSetupColumn("Stage", ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableSetupColumn("Time", ImGuiTableColumnFlags_WidthFixed, ImGui::CalcTextSize("00 min 00 s").x);
            for (size_t k = 0; k < stages.size(); ++k) {
                const bool now = running && k + 1 == stages.size();
                const double t = (k + 1 < stages.size() ? stages[k + 1].start : end) - stages[k].start;
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::PushStyleColor(ImGuiCol_Text, accent);  // the stages' names in the accent, their lines below
                const auto label = now ? progressLabel(prog_.snapshot()) : stages[k].stage;
                ImGui::TextWrapped("%s%s", label.c_str(), now ? " ..." : "");
                ImGui::PopStyleColor();
                if (first != std::string::npos) {
                    ImGui::Indent();
                    lines(logSummary(part(k)));
                    ImGui::Unindent();
                }
                ImGui::TableNextColumn();
                if (now) ImGui::PushStyleColor(ImGuiCol_Text, accent);
                ImGui::TextUnformatted(stageTime(t).c_str());
                if (now) ImGui::PopStyleColor();
            }
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(running ? "Elapsed" : jobErr_.empty() ? "Total" : "Total (stopped)");
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(stageTime(end).c_str());
            ImGui::EndTable();
        }
        if (!log_.empty()) {
            if (first == std::string::npos) {  // a log without the stages' offsets (a Restore, Re-deconvolve): its lines
                ImGui::Spacing();
                lines(logSummary(log_));
            }
            ImGui::Spacing();
            if (ImGui::SmallButton("Copy log")) ImGui::SetClipboardText(log_.c_str());
            tip("The whole log to the clipboard", "ログ全体をクリップボードへ");
            if (!runTxt_.empty()) {
                ImGui::SameLine();
                if (ImGui::SmallButton("Open run.txt")) ShellExecuteW(nullptr, L"open", runTxt_.wstring().c_str(), nullptr, nullptr, SW_SHOWNORMAL);
                tip(runTxt_.u8string());
            }
            ImGui::TextDisabled("Full log");
            ImGui::BeginChild("##fulllog", ImVec2(0, 10 * ImGui::GetTextLineHeightWithSpacing()), ImGuiChildFlags_Borders);
            ImGui::TextWrapped("%s", log_.c_str());
            ImGui::EndChild();
        }
        ImGui::PopItemFlag();
        ImGui::PopStyleVar();
        categoryEnd();
    }
    // The settings handed over by Advanced preprocess ("Use this setting for Signal extraction", preprocess_handoff.h),
    // looked for once a second: loaded when they appear or change, dropped when that option is turned off (if still the
    // ones in use).
    void followHandoff(){
        if (session_.empty() || ImGui::GetTime() - handoffAt_ < 1) return;
        handoffAt_ = ImGui::GetTime();
        const auto read = neo2p::preprocess::readHandoff(session_);
        if (!read) return;  // the file there but not readable just now: looked at again in a second
        const std::string h = *read;
        if (h == handoff_) return;
        const std::string before = handoff_;
        handoff_ = h;
        if (!h.empty()) {
            if (h != prepPath_) prepInput_ = h, loadPreprocessPreset(h);
        } else if (!before.empty() && prepPath_ == before) {
            prepPath_.clear(); prepSummary_.clear(); prepInput_.clear();
        }
    }
    void loadPreprocessPreset(const std::string& file){
        prepSummary_.clear();prepPath_.clear();prepErr_.clear();
        neo2p::preprocess::Options p;nlohmann::json identity;
        if(!neo2p::preprocess::readPreviewPreset(fs::u8path(file),p,identity,prepErr_))return;
        std::vector<neo2p::Member> members;
        if(!neo2p::openSession(session_,0,members,prepErr_))return;
        try{
            if(identity!=neo2p::preprocess::previewPresetIdentity(members)){prepErr_="Settings recording identity differs";return;}
            prepPath_=file;const auto j=neo2p::preprocess::settings(p,"");
            presetFilters_=false;  // (Run, as shown here, with this file's filters, not a preset's held before)
            prepSummary_="Scan: "+j.at("scan").get<std::string>()+"  |  Motion: "+
                (p.sessionPreset?(p.sessionMotionMeasure?"measure session":"off"):(p.motionFile.empty()?"off":"file"))+
                "\n"+std::string(gui::scanText("Use for detection: ","検出に使う: "))+
                (p.filters.detect()?"ON":"OFF")+"  |  "+gui::scanText("Use for ROI extraction: ","ROI の抽出に使う: ")+
                (p.filters.extract()?"ON":"OFF")+"\nFilters: "+j.at("filters").dump();
            if(p.filters.extract())prepSummary_+="\n"+std::string(gui::scanText(
                "WARNING: F/Fneu and spks use filtered signal; may bias F.",
                "警告: F/Fneu と spks はフィルタ後の信号を使います。偏りが生じる可能性があります。"));
        }catch(const std::exception& e){prepErr_=e.what();}
    }

    static bool inputText(const char* id, std::string& s) {
        char b[1024];
        std::snprintf(b, sizeof(b), "%s", s.c_str());
        if (!ImGui::InputText(id, b, sizeof(b))) return false;
        s = b;
        return true;
    }

    // The recording has no frame rate and none is typed: nothing to run with (s2p::run would stop there, after the
    // motion is measured).
    bool fsMissing() const { return sessionErr_.empty() && !info_.planes.empty() && !(ro_.fs > 0) && !(info_.fs > 0); }
    static constexpr ImVec4 kNoFs=gui::problemColor;
    static constexpr const char* kNoFsText = "No frame rate in the recording: enter fs [Hz] (Main) before Run";
    // Keep both warning slots at the same height after fs is entered, so
    // neither the remaining controls nor Run move underneath the pointer.
    static void drawFsWarning(bool missing) {
        if (missing) {
            ImGui::TextColored(kNoFs, "%s", gui::scanText("No frame rate: enter fs [Hz] (Main)","フレームレートなし: Main の fs [Hz] を入力"));
            gui::scanTip(kNoFsText,"記録にフレームレートがありません。Run の前に Main の fs [Hz] を入力してください。");
        } else ImGui::Dummy(ImVec2(0,ImGui::GetTextLineHeight()));
    }
    struct ScanPlanJob {
        std::thread thread;std::atomic<bool> cancel{false},done{false};
        std::string key;gui::ExtractionScanPlan plan;bool ok=false;
        gui::ScanPlanProgress progress;std::chrono::steady_clock::time_point started=std::chrono::steady_clock::now();
    };
    // Below Run while it is off: what it waits for or why it cannot start (after Select all, Run
    // stayed off for a while with nothing saying why; that was the scan check of every recording).
    void runWaitNote(){
        std::string why;bool problem=true;
        if(!sessionErr_.empty())why=gui::scanText("Cannot run: the recordings checked cannot be joined (see Recordings).","実行できません: チェックした記録をつなげません (Recordings を参照)。");
        else if(!prepErr_.empty())why=std::string(gui::scanText("Cannot run: preprocess settings: ","実行できません: 前処理の設定: "))+prepErr_;
        else if(scanPlan_&&scanPlan_->done&&!scanPlan_->thread.joinable()&&!scanPlan_->ok&&scanPlan_->key==scanPlanKey())
            why=std::string(gui::scanText("Cannot run: the scan check failed: ","実行できません: 走査の確認に失敗: "))+scanPlan_->plan.error;
        else if(!scanPlanReady()){
            problem=false;
            const auto* j=scanPlan_&&scanPlan_->key==scanPlanKey()?scanPlan_.get():nullptr;
            const int n=j?j->progress.members.load():0,k=j?j->progress.inspected.load():0;
            const double s=j?std::chrono::duration<double>(std::chrono::steady_clock::now()-j->started).count():0;
            if(!j||j->progress.stage==gui::ScanPlanProgress::Opening)
                why=gui::scanText("Waiting: scan check before Run (opening the recordings)...","待機中: Run 前の走査確認 (記録を開いています)...");
            else if(j->progress.stage==gui::ScanPlanProgress::Inspecting)
                why=fmt(gui::scanText("Waiting: scan check before Run, scan direction %d / %d recordings (%.0f s)...","待機中: Run 前の走査確認、走査方向 %d / %d 記録 (%.0f 秒)..."),k,n,s);
            else why=fmt(gui::scanText("Waiting: scan check before Run, calibrating the scan correction of %d recordings (%.0f s)...","待機中: Run 前の走査確認、%d 記録の走査補正を校正中 (%.0f 秒)..."),n,s);
        }
        if(why.empty())return;
        const ImGuiContext& g=*ImGui::GetCurrentContext();  // full strength, though Run's disabled block is around it
        ImGui::PushStyleVar(ImGuiStyleVar_Alpha,g.DisabledStackSize>0?g.DisabledAlphaBackup:ImGui::GetStyle().Alpha);
        ImGui::PushStyleColor(ImGuiCol_Text,problem?ImVec4(1,.45f,.35f,1):ImVec4(1,.82f,.35f,1));
        ImGui::TextWrapped("%s",why.c_str());
        ImGui::PopStyleColor();ImGui::PopStyleVar();
        if(!problem)tip("Run starts once the scan direction of every recording checked is known and its correction calibrated (Advanced preprocess settings shows the values).",
                 "チェックした全記録の走査方向を判定し、その補正を校正し終えると Run を押せます (値は Advanced preprocess settings に表示)。");
    }
    std::string scanPlanKey(){
        nlohmann::json p=nlohmann::json::array();
        for(const auto& path:session_)p.push_back(path.u8string());
        // (the output, the planes and the result there too: the calibration offered for reuse is the current result's)
        return nlohmann::json({p,info_.planesByFrame,prepPath_,scanSettings_.autoEnabled(),scanPlanRevision_,outDir_,selectedPlanes(),resultRevision_}).dump();
    }
    std::vector<int> selectedPlanes()const{
        std::vector<int> which;
        for(size_t k=0;k<planeOn_.size();++k)if(planeOn_[k])which.push_back(int(k));
        return which;
    }
    bool scanPlanReady(){
        return scanPlan_&&scanPlan_->done&&!scanPlan_->thread.joinable()&&scanPlan_->ok&&scanPlan_->key==scanPlanKey();
    }
    void maintainScanPlan(){
        const auto key=scanPlanKey();
        if(scanPlan_&&scanPlan_->thread.joinable()){
            if(scanPlan_->key!=key)scanPlan_->cancel=true;
            if(!scanPlan_->done)return;
            scanPlan_->thread.join();
        }
        if(scanPlan_&&scanPlan_->key==key)return;
        if(job_.joinable()||session_.empty())return;
        scanPlan_=std::make_unique<ScanPlanJob>();auto* j=scanPlan_.get();j->key=key;
        // The current result's scan calibration reused where nothing changed , not after Refresh
        const fs::path results=scanFreshAt_==scanPlanRevision_?fs::path():fs::u8path(outDir_);
        j->thread=std::thread([j,paths=session_,preset=prepPath_,automatic=scanSettings_.autoEnabled(),threads=ro_.threads,results,which=selectedPlanes()]{
            j->ok=j->plan.build(paths,preset,automatic,j->cancel,threads,results,which,&j->progress);
            errorlog::write("neo2p-view", std::string("scan plan: ")+(j->ok?"ready":"failed: "+j->plan.error)+
                            (j->plan.options.scanReuse.empty()?", no saved calibration offered":", saved calibration offered: "+j->plan.options.scanReuse.u8string())+
                            " (results "+results.u8string()+", planes "+std::to_string(which.size())+")");
            j->done=true;
        });
    }
    void scanPlanControls(){
        maintainScanPlan();
        ImGui::SeparatorText(gui::scanText("Scan values before Run","実行前の走査補正値"));
        gui::scanTip("Planned scan values for the current member selection before Run. Review them before extraction; changing settings triggers a new plan.","現在選択している記録の Run 前の走査補正予定値です。抽出の前に確認してください。設定変更時には再計算します。");
        if(ImGui::SmallButton(gui::scanText("Refresh scan values","走査補正値を再確認")))scanFreshAt_=++scanPlanRevision_;  // estimated afresh
        gui::scanTip("Estimate the scan values again from the recording, not reusing the current result's scan calibration.",
                     "今の結果の走査補正値を使わずに、記録から推定し直す。");
        if(!scanPlanReady()){
            if(scanPlan_&&scanPlan_->done&&scanPlan_->key==scanPlanKey()&&!scanPlan_->ok)
                ImGui::TextColored(ImVec4(1,.45f,.35f,1),"%s",scanPlan_->plan.error.c_str());
            else ImGui::TextUnformatted(gui::scanText("Inspecting / calibrating scan...","走査判定・校正中..."));
        }else{
            auto& p=scanPlan_->plan;
            if(scanReviewChoice_)ImGui::TextWrapped("%s",gui::scanText("Review the recalculated values, then Run.","再計算した値を確認して Run を押してください。"));
            ImGui::PushID("planned_scan");
            gui::drawScanSummary(p.rows);
            // Confirmation is an action, not a diagnostic: keep it accessible
            // even when the numerical calibration details are collapsed.
            for(size_t i=0;i<p.rows.size();++i){
                const auto& e=p.rows[i];
                if(!e.value("pending_choice",false))continue;
                ImGui::PushID(int(i));
                ImGui::TextWrapped("%s: %s",e.value("member_name",std::string("Member "+std::to_string(i+1))).c_str(),
                    gui::scanText("Detected phase; correction requires confirmation.","位相ずれあり。補正は確認してから。"));
                if(ImGui::SmallButton(gui::scanText("Choose correction...","補正を選択...")))scanPrompt_=p.prompts[i];
                ImGui::PopID();
            }
            if(ImGui::TreeNode(gui::scanText("Details","詳細"))){
            for(size_t i=0;i<p.rows.size();++i){
                ImGui::PushID(int(i));
                const auto& e=p.rows[i];
                const auto label=e.value("member_name",std::string("Member "+std::to_string(i+1)));
                if(p.rows.size()<=3)ImGui::SetNextItemOpen(true,ImGuiCond_Once);
                if(ImGui::TreeNode(label.c_str())){
                    gui::drawScanValues(e);
                    ImGui::TreePop();
                }
                ImGui::PopID();
            }
            ImGui::TreePop();
            }
            ImGui::PopID();
        }
        // Results belong to the session that was run, not necessarily the
        // current selection. Keep the recorded member grouping independent
        // of the live preflight, even while it is being recalculated.
        const auto prep=pd_.ops.is_object()?pd_.ops.value("preprocessing",nlohmann::json::object()):nlohmann::json::object();
        const auto actual=prep.value("scan_direction",nlohmann::json::array());
        const auto expected=prep.value("scan_preview",nlohmann::json::array());
        if(actual.is_array()&&!actual.empty()){
            ImGui::SeparatorText(gui::scanText("Actual (last result)","実際の値（前回結果）"));
            gui::scanTip("Recorded scan values actually used for the last displayed plane result, from its ops.json. These can belong to a different member selection than the current plan.","表示中の前回 plane 結果に実際に適用した走査値です。その ops.json から表示するため、現在選択している記録の予定値とは別の場合があります。");
            bool anyMismatch=false;
            if(expected.is_array()&&!expected.empty()){
                anyMismatch=expected.size()!=actual.size();
                for(size_t i=0;i<std::min(expected.size(),actual.size());++i)
                    anyMismatch|=!neo2p::preprocess::sameScanValues(expected[i],actual[i]);
            }
            if(anyMismatch){
                ImGui::TextColored(ImVec4(1,.36f,.25f,1),"%s",gui::scanText("WARNING: actual values differ from pre-run plan","警告: 実行前と実際の値が違います"));
                gui::scanTip("One or more recorded member values differ from the plan displayed before this Run. Compare the recorded values below; the actual values are authoritative for this result.","この Run の実行前に表示した予定値と、実際に記録された値が一部異なります。以下の値を比較してください。この結果では実際の値が正です。");
            }
            ImGui::PushID("actual_scan");
            gui::drawScanSummary(actual);
            if(ImGui::TreeNode(gui::scanText("Details","詳細"))){
            for(size_t i=0;i<actual.size();++i){
                ImGui::PushID(int(i));
                const auto& e=actual[i];
                const auto label=e.value("member_name",std::string("Member "+std::to_string(i+1)));
                if(actual.size()<=3)ImGui::SetNextItemOpen(true,ImGuiCond_Once);
                if(ImGui::TreeNode(label.c_str())){
                    const bool haveExpected=expected.is_array()&&i<expected.size();
                    const bool equal=haveExpected&&neo2p::preprocess::sameScanValues(expected[i],e);
                    if(haveExpected&&!equal){
                        ImGui::TextColored(ImVec4(1,.36f,.25f,1),"%s",gui::scanText("DIFFERS from displayed plan","実行前の表示と異なる"));
                        gui::scanTip("This member's saved status, geometry, origin or correction values differ from the recorded pre-run plan. Expand Recorded pre-run values to compare; the actual values are those used.","この記録の保存済み判定・走査形状・出どころ・補正値などが実行前の予定値と異なります。「保存された実行前の値」を開いて比較できます。実際の値が適用値です。");
                    }else if(equal){
                        ImGui::TextColored(ImVec4(.44f,.9f,.6f,1),"%s",gui::scanText("Matches pre-run plan","実行前と一致"));
                        gui::scanTip("This member's recorded status, geometry, origin and correction values match the pre-run plan. This confirms matching settings/values, not independently verified physical accuracy.","この記録の判定・走査形状・出どころ・補正値などが実行前の予定値と一致しています。表示した値との一致の確認であり、物理的な精度を独立に検証した意味ではありません。");
                    }
                    gui::drawScanValues(e);
                    if(haveExpected&&!equal&&ImGui::TreeNode(gui::scanText("Recorded pre-run values","保存された実行前の値"))){
                        gui::drawScanValues(expected[i]);ImGui::TreePop();
                    }
                    ImGui::TreePop();
                }
                ImGui::PopID();
            }
            ImGui::TreePop();
            }
            ImGui::PopID();
        }
    }
    void startRun(s2p::RunOptions o, int optimizePlane = -1, double estimatedSize = 0) {
        if(historyViewing())return;
        if(!scanPlanReady())return;
        auto& p=scanPlan_->plan;
        const auto& filters=presetFilters_?o.preprocessing.filters:p.options.filters;
        if(!neo2p::preprocess::validateDeepCadSelection(filters.deepcad,filters.active(),jobErr_))return;
        for(const auto& prompt:p.prompts)if(prompt.pending()){scanPrompt_=prompt;return;}
        for(auto& prompt:p.prompts)prompt.persistAutoChoice();
        scanReviewChoice_=false;
        launchRun(p.members,p.options,p.rows,p.hasPreset,p.newCorrection,std::move(o),optimizePlane,estimatedSize);
    }
    void launchRun(std::shared_ptr<std::vector<neo2p::Member>> scanMembers,
                   neo2p::preprocess::Options preflight,nlohmann::json expected,
                   bool hasPreset,bool newCorrection,s2p::RunOptions o,int optimizePlane,double estimatedSize) {
        jobErr_.clear(), log_.clear();
        prog_.clearDeepCad();
        prog_.clearStages(), clearRunLog();
        cancel_ = false;
        autoRunOptions_.reset();
        if (fsMissing()) return void(jobErr_ = kNoFsText);
        o.planes.clear();
        for (size_t k = 0; k < planeOn_.size(); ++k)
            if (planeOn_[k]) o.planes.push_back(int(k));
        if (o.planes.empty()) return void(jobErr_ = "Select at least one plane");
        o.classifier = classifier_;
        o.historySettings = {{"registration", registrationSettings()}, {"xSquare",xSquare_}, {"preprocess_path",prepPath_}};
        o.historySettings["registration"]["file"]=mc_.file;
        if(presetFilters_){preflight.filters=ro_.preprocessing.filters;if(preflight.filters.active())o.denoise=false;}
        jobOptimization_ = {};
        if (optimizePlane >= 0) {
            autoRunOptions_ = o;
            autoRunSize_ = estimatedSize;
            o.requireSafeOutput = true;
            o.optimizePlane = optimizePlane;
            o.optimized = &jobOptimization_;
        }
        s2pview::Motion mc = mc_;  // only the paths of the planes run measured
        mc.selectedPlanes=o.planes;
        for (int k : o.planes)
            if (std::find(mc.paths.begin(), mc.paths.end(), info_.planes[size_t(k)].path) == mc.paths.end()) mc.paths.push_back(info_.planes[size_t(k)].path);
        const fs::path out = neo2p::ioPath(fs::u8path(outDir_),48);
        if(!neo2p::checkRunOutput(out,o.planes,jobErr_,preflight.noisePairs>0)){autoRunOptions_.reset();return;}
        jobKind_ = kRun;
        overwriteBefore_.clear();
        if (!overwriteRun_.empty()) {  // the runs before this one: the new one known after it, before the past one is deleted
            std::string note;
            for (const auto& h : neo2p::detectionHistory(fs::u8path(outDir_), note)) overwriteBefore_.insert(h.dir);
        }
        logOpenOnce_ = true;  // the stages seen as they go, the Log open as Run is pressed 
        const int xb = xbin_;
        job_ = gui::jobThread("Extraction", [this](const std::string& e) { jobReport_.clear(), jobResult_ = e, jobDone_ = true; }, [this, o, mc, out, xb, optimizePlane, paths = session_, dir = outDir_, preset=prepPath_, fsHz=info_.fs,
                scanMembers=std::move(scanMembers),preflight=std::move(preflight),expected=std::move(expected),hasPreset,newCorrection]() mutable {
            std::string report, err;
            auto src = std::make_shared<s2p::Source>();
            if (optimizePlane >= 0) o.optimizePlane = optimizePlane, o.optimized = &jobOptimization_;
            bool ok;
            if(!hasPreset&&preflight.scan==neo2p::preprocess::ScanMode::None){
                neo2p::RunArtifacts check(out);
                const auto names=mc.mode==s2pview::Motion::kNone?std::vector<std::string>{}:std::vector<std::string>{"motion.json"};
                if(!check.prepare(names,err)){jobReport_=report;jobResult_=err;jobDone_=true;return;}
            }
            const bool corrected=preflight.scan!=neo2p::preprocess::ScanMode::None || preflight.filters.active();
            o.preprocessing=std::move(preflight);o.preprocessing.scanPreview=expected;
            if(!hasPreset&&corrected){
                const auto& r=*scanMembers->front().r;
                src->rawMembers=scanMembers;src->xbin=xb;src->fs=fsHz;src->T=scanMembers->back().t0+scanMembers->back().r->T;
                // Auto: the current result's table when measured with these settings and scan values, else measured
                // (Auto measured again every time on this path)
                o.rawMotion=mc.mode==s2pview::Motion::kNone?s2p::RunOptions::RawMotion::None:
                    mc.mode==s2pview::Motion::kCache?s2p::RunOptions::RawMotion::Cache:
                    mc.mode==s2pview::Motion::kFile?s2p::RunOptions::RawMotion::File:
                    mc.mode==s2pview::Motion::kAuto?s2p::RunOptions::RawMotion::Auto:s2p::RunOptions::RawMotion::Measure;
                o.rawInterpolation=mc.interpolation;
                o.rawMotionOptions.nonrigid=mc.nonrigid;o.rawMotionOptions.adZero=r.cfg.adZero;o.rawMotionOptions.passes=1;
                o.rawMotionOptions.setBlock(mc.block,mc.blockUm&&r.scaleKnown,r.cfg.step[1],r.cfg.step[2]);
                if(mc.mode==s2pview::Motion::kFile)o.preprocessing.motionFile=mc.file;
                ok=true;
            }else if (!hasPreset){
                o.preprocessing.scanEvidence=expected; // no scan is performed on the legacy Source
                ok=true;
                if(mc.mode==s2pview::Motion::kFile){
                    // Same selection, validation and fallback as --run
                    // (also covers a new path with no current result).
                    neo2p::PreviousResults previous(out);
                    neo2p::MotionSelection selected;
                    ok=scanMembers&&!scanMembers->empty()&&previous.motion(*scanMembers,o.planes,"",mc.file,selected,err,mc.interpolation);
                    if(ok){
                        mc.file=selected.file;mc.resolvedTable=std::move(selected.table);
                        report+="motion File selected: "+selected.file.u8string()+" ("+neo2p::motionFileSourceName(selected.source)+")\n";
                    }else if(err.empty())err="Cannot identify recording for motion File";
                }
                if(ok)ok = s2pview::prepareSession(paths, mc, *src, report, err, cancel_, &prog_, xb);
            }
            else {
                auto members=scanMembers;nlohmann::json identity;neo2p::preprocess::Options checked;
                ok=neo2p::preprocess::readPreviewPreset(fs::u8path(preset),checked,identity,err);
                if (ok&&identity!=neo2p::preprocess::previewPresetIdentity(*members))ok=false,err="Settings recording identity differs";
                if (!ok&&err.empty()) err="Settings require their original recording";
                if (ok) {
                    src->rawMembers=members;src->xbin=xb;src->fs=fsHz;src->T=members->back().t0+members->back().r->T;
                    o.denoise=false;o.rawMotion=o.preprocessing.sessionPreset&&o.preprocessing.sessionMotionMeasure?s2p::RunOptions::RawMotion::Measure:o.preprocessing.motionFile.empty()?s2p::RunOptions::RawMotion::None:s2p::RunOptions::RawMotion::File;
                    if(newCorrection){
                        if(o.rawMotion==s2p::RunOptions::RawMotion::File){
                            // The user just selected a different raw geometry.
                            // A saved legacy motion table cannot be reused.
                            o.preprocessing.motionFile.clear();o.rawMotion=s2p::RunOptions::RawMotion::Measure;
                            report+="New scan correction: measure motion in the corrected coordinates rather than reuse the previous table.\n";
                        }
                    }
                }
            }
            std::vector<s2p::PlaneResult> res;
            if (ok) ok = s2p::run(*src, o, out, res, report, err, cancel_, &prog_);
            // The GUI previously kept only a transient log. Keep the actual
            // scan values in the same run.txt as the CLI, alongside ops.json.
            std::string safeLog;
            if(fs::is_directory(out)&&neo2p::checkRunFile(out/"run.txt",safeLog)){
                std::ofstream f(out/"run.txt",std::ios::binary|std::ios::trunc);
                f<<report;if(!ok)f<<err<<"\n";f.close();
                if(!f)report+="Cannot write run.txt\n";
            }else if(!safeLog.empty())report+=safeLog+"\n";
            jobReport_ = report, jobResult_ = ok ? "" : err;
            if (ok) {
                if(!hasPreset&&!corrected&&!res.empty())src->motionFile=res.front().motionFile;
                src_ = !hasPreset&&!corrected?src:nullptr; srcFor_ = dir; srcPath_ = -1;
            }
            jobDone_ = true;
        });
    }
    void pollJob() {
        if (!job_.joinable() || !jobDone_) return;
        job_.join();
        jobDone_ = false;
        log_ = jobReport_, jobErr_ = jobResult_;
        if (jobKind_ == kRun) ++resultRevision_;  // the scan plan again with the new result's calibration
        if (jobKind_ == kRun) {  // the stages' times kept with the run's log
            runStages_ = prog_.stages(), runEnd_ = prog_.elapsed(), logOpenOnce_ = true;
            std::error_code ec;
            const fs::path txt = fs::u8path(outDir_) / "run.txt";
            runTxt_ = fs::is_regular_file(txt, ec) ? txt : fs::path();
        } else {
            clearRunLog();
        }
        if (jobKind_ == kRun && !overwriteRun_.empty() && jobErr_.empty()) {
            // Overwrite this run: the past run deleted only once this run is in the history (its snapshot can fail,
            // e.g. for want of space, while the run itself succeeds): the entry its report names, there
            bool saved = false;
            const std::string mark = "Detection history: ";
            if (const size_t at = log_.find(mark); at != std::string::npos) {
                const size_t end = log_.find('\n', at);
                const fs::path runJson = fs::u8path(log_.substr(at + mark.size(), end == std::string::npos ? std::string::npos : end - at - mark.size()));
                std::error_code ec;
                saved = fs::is_regular_file(neo2p::ioPath(runJson), ec) && !overwriteBefore_.count(runJson.parent_path());
            }
            if (!saved) historyNote_ = "The new run could not be saved in the history, so the past run was kept.";
            else if (!neo2p::deleteDetectionHistory(fs::u8path(outDir_), overwriteRun_, historyNote_))
                historyNote_ = "The new run is saved, but the past run could not be deleted: " + historyNote_;
            overwriteRun_.clear(), overwriteLabel_.clear(), historyDirty_ = true;
        }
        if (jobKind_ == kRun && autoRunOptions_) {
            if (jobErr_.empty()) {
                ro_.tau = autoRunOptions_->tau;
                ro_.detect = autoRunOptions_->detect;
                classifier_ = neo2p::compatibleClassifier(ro_.detect.method, classifier_, classifierBeforeSoma_);
                ro_.minDiameterUm = autoRunOptions_->minDiameterUm;
                sizeUm_ = autoRunSize_;
                if (jobOptimization_.applied) {
                    s2p::applyOptimizeResult(jobOptimization_, ro_.detect, ro_.denoise);
                    optNote_ += "\n" + jobOptimization_.summary;
                    errorlog::write("neo2p-view", "extraction: " + optNote_);
                }
            } else {
                optNote_ = "Auto-optimize stopped.";
            }
            autoRunOptions_.reset();
        }
        if (jobKind_ == kRun) {
            const int keep = plane_;
            loadPlanes();
            if (keep >= 0 && keep < int(planes_.size())) openPlane(keep);
        } else if (jobKind_ == kSize) {
            sizeText_ = jobReport_;
        } else if (jobKind_ == kPreview) {
            log_.clear();
            previewN_ = 0;
            for (size_t k = 0; k < previewMeans_.size() && k < kMaxPreview && jobErr_.empty(); ++k) {
                // grey between the 1st and 99.9th percentiles
                std::vector<float> s(previewMeans_[k]);
                if (s.empty()) continue;
                std::sort(s.begin(), s.end());
                const float lo = s[s.size() / 100], hi = std::max(lo + 1e-6f, s[size_t(double(s.size() - 1) * 0.999)]);
                std::vector<uint32_t> rgba(s.size());
                for (size_t i = 0; i < rgba.size(); ++i) {
                    const uint32_t g = uint32_t(std::clamp((previewMeans_[k][i] - lo) / (hi - lo), 0.f, 1.f) * 255.f + 0.5f);
                    rgba[i] = 0xFF000000u | (g << 16) | (g << 8) | g;
                }
                previewTex_[previewN_++].upload(rgba, previewW_, previewH_);
            }
            if(areaAwaitPreview_){
                if(areaSession_==session_&&jobErr_.empty()&&!previewMeans_.empty())
                    areaImage(previewMeans_.front(),previewW_,previewH_,info_.umPerPxX,info_.umPerPxY,
                        previewCorrected_?"Mean of 100 frames (motion-corrected with the cached table)":"Mean of 100 frames (not motion-corrected: no cached motion yet)");
                areaAwaitPreview_=false;
            }
            if(quickAwaitPreview_){
                if(quickSession_==session_&&jobErr_.empty()&&!previewMeans_.empty())
                    quickImage(previewMeans_.front(),previewW_,previewH_,info_.umPerPxX,info_.umPerPxY,"Sampled mean (maximum unavailable)");
                quickAwaitPreview_=false;
            }
            previewMeans_.clear();
        } else {
            stopMeasures();
            pd_ = std::move(added_);
            dirty_ = true;
            if (jobErr_.empty() && !pd_.stat.empty()) select_.click(int(pd_.stat.size()) - 1, rows_);
            scrollTo_ = select_.active;
            updateStd();
        }
    }

    // ------------------------------------------------------------------ the curation
    // adopt: a session's result opened (its recordings taken from its filelist); false after the ticks changed: the
    // recordings ticked stay.
    void loadPlanes(bool adopt = true) {
        if (!historyViewing()) historyDirty_ = true;
        labelsValid_ = false;
        stopMeasures();
        // A suite2p project keeps the plane shown (Read the folder again), or shows the one its path named: an edit
        // goes to the plane shown, so it must not fall back to the first unasked (2026-12-10).
        const fs::path wanted = !project_ ? fs::path() : plane_ >= 0 && plane_ < int(planes_.size()) ? planes_[size_t(plane_)] : projectPlane_;
        planes_.clear(), planeRuns_.clear(), plane_ = -1, pd_ = s2p::PlaneData{}, dirty_ = true;
        tauText_.clear(), tauEst_ = 0;
        select_.clear();
        std::error_code ec;
        if(historyViewing()&&!selectedEntry_.value("results_complete",false))return;
        const fs::path out = resultRoot();
        if (project_) {  // suite2p's files read (the first time, and again where suite2p changed them since)
            std::string report;
            projectErr_.clear(), movieFor_ = -2;
            if (!neo2p::suite2p::refresh(projectRoot_, report, projectErr_)) return;
            if (!report.empty()) projectReport_ = report;
        }
        if (richAuto_) {
            const fs::path rich = out / "neo2p_rich_classifier.json";
            loadRichClassifier({});
            if (fs::exists(rich, ec)) loadRichClassifier(rich.u8string());
        }
        for (int k = 0; k < 64; ++k)
            if (neo2p::runPathExists(out / fs::u8path(fmt("plane%d", k)) / "ops.json", ec)) planes_.push_back(out / fs::u8path(fmt("plane%d", k)));
        for (const auto& dir : planes_) planeRuns_.push_back(s2p::planeRunRef(dir));
        // A session's result (its ops.json's filelist): those recordings, so adding a ROI reads the frames it was made of
        const std::vector<fs::path> files = s2pview::sessionFiles(out);
        if (adopt && !historyViewing() && !files.empty() && !sameFiles(files, session_)) adoptSession(files);  // (the Source kept when only the spelling differs)
        int first = 0;
        if (!wanted.empty() && !planes_.empty()) {
            const std::string name = wanted.filename().u8string();
            const auto it = std::find_if(planes_.begin(), planes_.end(), [&](const fs::path& p) { return p.filename().u8string() == name; });
            if (it != planes_.end()) first = int(it - planes_.begin());
            else projectErr_ = name + " could not be read; " + planes_[0].filename().u8string() + " is shown instead.";
        }
        if (!planes_.empty()) openPlane(first);
    }
    void adoptSession(const std::vector<fs::path>& files) {
        s2pview::Info info;
        std::string err;
        fs::path member, container;
        if (!s2pview::inspectSession(files, info, err) || !s2pview::memberPath(files[0], member, container, err))
            return void(sessionErr_ = "Cannot open this result's recording: " + err);
        sessionErr_.clear();
        if (info.planes.size() != info_.planes.size()) planeOn_.assign(info.planes.size(), 1);
        const s2pview::Info old = info_;
        session_ = files, info_ = info, src_.reset();
        prepPath_.clear(); prepSummary_.clear(); prepErr_.clear(); prepInput_.clear(); handoff_.clear(), handoffAt_ = -10;
        squareForInfo(old);
        if (container != container_) container_ = container, found_ = s2pview::findRecordings(container_, 1);
        foundOn_.assign(found_.size(), 0);
        for (size_t i = 0; i < found_.size(); ++i) foundOn_[i] = std::find(files.begin(), files.end(), found_[i].path) != files.end();
    }
    // The Multi-D feature view's button, at the top right of the ROI panel (moved there from the end
    // of the line above the image; the usual button colours)
    float mdViewButton() {
            const float height = ImGui::GetFrameHeight() * 1.5f;
            const float bottom = ImGui::GetCursorPosY() + height;
            {  // The scatter plot's button (an important view, its checkbox hard to see): large, a scatter
               // plot drawn on it
                const float bh = height, icon = bh - 6 * scale_;
                const char* label = "Multi-D feature view";
                const float bw = icon + ImGui::CalcTextSize(label).x + 26 * scale_;
                const ImVec2 back = ImGui::GetCursorPos();  // (drawn over the panel's first lines, at its right end)
                ImGui::SetCursorPos(ImVec2(std::max(back.x, ImGui::GetWindowContentRegionMax().x - bw), back.y));
                const ImVec2 at = ImGui::GetCursorScreenPos();
                if (ImGui::Button("##mdview", ImVec2(bw, bh))) scatterOn_ = !scatterOn_;
                ImGui::SetCursorPos(back);
                ImDrawList* dl = ImGui::GetWindowDrawList();
                const ImU32 ink = ImGui::GetColorU32(ImGuiCol_Text);
                const ImVec2 o(at.x + 7 * scale_, at.y + 3 * scale_);  // the icon: two axes and two groups of dots
                dl->AddLine(ImVec2(o.x + 2, o.y + 1), ImVec2(o.x + 2, o.y + icon - 2), ink, 1.5f * scale_);
                dl->AddLine(ImVec2(o.x + 2, o.y + icon - 2), ImVec2(o.x + icon - 1, o.y + icon - 2), ink, 1.5f * scale_);
                const float dots[][3] = {{0.30f, 0.70f, 0}, {0.38f, 0.58f, 0}, {0.25f, 0.55f, 0}, {0.42f, 0.74f, 0}, {0.33f, 0.45f, 0},
                                         {0.68f, 0.30f, 1}, {0.78f, 0.22f, 1}, {0.72f, 0.40f, 1}, {0.85f, 0.33f, 1}, {0.62f, 0.20f, 1}};
                for (const auto& d : dots)
                    dl->AddCircleFilled(ImVec2(o.x + d[0] * icon, o.y + d[1] * icon), 2.2f * scale_,
                                        d[2] > 0 ? IM_COL32(255, 220, 90, 255) : IM_COL32(120, 230, 210, 255));
                dl->AddText(ImVec2(o.x + icon + 8 * scale_, at.y + (bh - ImGui::GetTextLineHeight()) / 2), ink, label);
            }
            tip("Multi-D feature view (a floating window): every ROI as a point, by two principal components of its measures, by UMAP, by LDA, or by two measures chosen;\n"
                "drag a range or draw a polygon on it to select or label its ROIs. Click again to close it.",
                "Multi-D feature view (別の小さいウィンドウ): ROI を 1 点ずつ、特徴量の主成分 2 つ、UMAP、LDA、または選んだ特徴量 2 つで描く。\n"
                "図の上で範囲や多角形を描いて、その ROI を選んだりラベルを付けたりできる。もう一度押すと閉じる");
            return bottom;
    }
    void clearScatterRange() { scatterRange_ = scatterDrag_ = polyClosed_ = scatterRangeSelected_ = false, poly_.clear(); }
    // No ROI selected (the scatter plot's click on nothing, Esc, Clear range)
    void deselectAll() {
        if (select_.chosen.empty() && select_.active < 0) return;
        select_.clear(), dirty_ = true;
    }
    void openPlane(int k) {
        plane_ = k, dirty_ = true;
        clearScatterRange();  // (in another plane's coordinates)
        scatterView_.reset(), scatterPan_ = false;
        pcaFor_ = -2, umap_.reset();  // (of the plane read before: the same number and count of ROIs need not be the same ROIs)
        tauText_.clear(), tauEst_ = 0;  // (it was the plane open before's)
        select_.clear();
        rows_.clear();
        view_.reset();
        imageDown_ = imageDragged_ = imageAlt_ = imageChord_ = false;
        scrollTo_ = -1, junkSel_ = -1;
        clearWandCandidate();
        wandDemoResults_.clear();
        std::string err;
        stopMeasures();
        if (!s2p::loadPlane(planes_[size_t(k)], pd_, err)) pd_ = s2p::PlaneData{}, curErr_ = err, labelsValid_ = false;
        else {
            labelsValid_ = pd_.iscell.size() == pd_.stat.size() * 2;
            curErr_ = labelsValid_ ? "" : "Invalid iscell.npy shape.";
            if (!labelsValid_) pd_ = s2p::PlaneData{};
        }
        updateStd();
        resetWandDefaults();
        applyWandDemo();
        // Offscreen-only demo hook (as NEO2P_WAND_DEMO; never writes): NEO2P_MOVIE_DEMO=<frame> shows the Movie playing from it.
        if (const wchar_t* off = _wgetenv(L"NEO2P_GUI_OFFSCREEN"); off && *off && pd_.T > 0)
            if (const wchar_t* m = _wgetenv(L"NEO2P_MOVIE_DEMO"); m && *m)
                bg_ = 6, movieT_ = std::clamp(int(std::wcstol(m, nullptr, 10)), 0, pd_.T - 1), moviePlaying_ = true, movieLast_ = 0, dirty_ = true;
        // (the same, NEO2P_QUICK_DEMO=1: Quick config open)
        if (const wchar_t* off = _wgetenv(L"NEO2P_GUI_OFFSCREEN"); off && *off && !quickOpen_)
            if (const wchar_t* q = _wgetenv(L"NEO2P_QUICK_DEMO"); q && *q == L'1') openQuickConfig();
    }
    void pollMeasures() {
        if(!measuresThread_.joinable()||!measuresDone_.load())return;
        measuresThread_.join();
        if(!measuresCancel_.load()&&measuresError_.empty()) {
            pd_.stat=std::move(measuresResult_.stat);
            dirty_=true;pcaFor_=-2;umap_.reset();
        }
        measuresResult_={};measuresDone_=false;
    }
    void stopMeasures() {
        pollMeasures();
        if(measuresThread_.joinable()) {
            measuresCancel_=true;measuresThread_.join();
        }
        measuresResult_={};measuresDone_=false;measuresError_.clear();
    }
    void startMeasures(bool advanced) {
        measuresCancel_=false;measuresDone_=false;measuresAdvanced_=advanced;
        const auto classifier=richClassifier_?std::make_shared<neo2p::Classifier>(*richClassifier_):nullptr;
        measuresThread_=std::thread([this,advanced,classifier] {
            try {measuresResult_=s2p::calculateRoiMeasures(pd_,advanced,classifier.get(),&measuresCancel_);}
            catch(const std::exception& e){measuresError_=e.what();}
            catch(...){measuresError_="Unknown calculation failure";}
            measuresDone_=true;
        });
    }
    void updateStd() {
        scatterMeanTex_.release();
        invalidateTraceDisplay();
        hasStd_ = std::any_of(pd_.stdImg.begin(), pd_.stdImg.end(), [](float v) { return std::isfinite(v) && v != 0; });
        if (!hasStd_ && bg_ == 2) bg_ = 0;
        hasE_ = std::any_of(pd_.meanImgE.begin(), pd_.meanImgE.end(), [](float v) { return std::isfinite(v) && v != 0; });
        if (!hasE_ && bg_ == 4) bg_ = 0;
        const size_t nPix = pd_.W > 0 && pd_.H > 0 ? size_t(pd_.W) * size_t(pd_.H) : 0;
        hasVcorr_ = nPix > 0 && pd_.vcorr.size() == nPix &&
                    std::any_of(pd_.vcorr.begin(), pd_.vcorr.end(), [](float v) { return std::isfinite(v) && v != 0; });
        hasMaxProj_ = nPix > 0 && pd_.maxProj.size() == nPix &&
                      std::any_of(pd_.maxProj.begin(), pd_.maxProj.end(), [](float v) { return std::isfinite(v) && v != 0; });
        // Max - Min of the binned movie (for one-photon recordings: the background that stays cancels)
        maxMinImg_.clear();
        if (nPix > 0 && pd_.minImg.size() == nPix && pd_.maxImg.size() == nPix) {
            maxMinImg_.resize(nPix);
            for (size_t i = 0; i < nPix; ++i) maxMinImg_[i] = pd_.maxImg[i] - pd_.minImg[i];
        }
        hasMaxMin_ = std::any_of(maxMinImg_.begin(), maxMinImg_.end(), [](float v) { return std::isfinite(v) && v != 0; });
        if (!hasMaxMin_ && bg_ == 5) bg_ = 0;
        if ((wandSource_ == 2 && !hasE_) || (wandSource_ == 4 && !hasStd_) || (wandSource_ == 5 && !hasVcorr_) || (wandSource_ == 6 && !hasMaxProj_) ||
            (wandSource_ == 7 && !hasMaxMin_))
            wandSource_ = 0;
    }
    bool isCell(int i) const { return pd_.iscell[size_t(2 * i)] > 0.5; }
    void setCell(int i, bool cell) {
        if (pastRunAsked()) return;
        if (!labelsValid_ || (job_.joinable() && jobKind_ != kSize)) return;
        std::string err;
        if (!s2p::setCellLabel(pd_, i, cell, err)) {
            curErr_ = err;
            return;
        }
        curErr_.clear();
        dirty_ = true;
    }
    // These ROIs the selection (the histogram's range; as the chat's select): the list on the tab that holds them.
    void selectRois(const std::vector<int>& rois, bool followSelection = true) {
        select_.clear();
        int cells = 0, others = 0;
        for (int i : rois)
            if (i >= 0 && i < int(pd_.stat.size())) select_.chosen.insert(i), ++(isCell(i) ? cells : others);
        if (followSelection && (cells || others)) show_ = !others ? 0 : !cells ? 1 : 2;
        rebuildRows();
        if (!select_.chosen.empty()) select_.active = select_.anchor = *select_.chosen.begin(), scrollTo_ = select_.active;
        dirty_ = true;
    }
    // min_size on the open plane's result: its cells smaller than it made not cells.
    void applyMinSize() {
        if (historyViewing()) return;
        if (!labelsValid_ || plane_ < 0 || pd_.stat.empty()) return;
        double ux = 1, uy = 1;
        pdUm(ux, uy);
        int n = 0;
        std::string err;
        if (!s2p::applyMinSizeLabels(pd_, ro_.minDiameterUm, ux, uy, n, err)) {
            curErr_ = err;
            minNote_.clear();
            return;
        }
        curErr_.clear();
        minNote_ = fmt("plane%d: %d marked Not a cell (< %.1f µm)", plane_, n, ro_.minDiameterUm);
        errorlog::write("neo2p-view", "extraction: min_size " + fmt("%.1f um", ro_.minDiameterUm) + ", " + minNote_);
        rebuildRows();
        dirty_ = true;
    }
    // Every selected ROI taken out (detected ones too), the files written once.
    void removeSelected() {
        if (!labelsValid_ || job_.joinable() || select_.chosen.empty()) return;
        if (pastRunAsked()) return;
        const std::set<int> chosen = select_.chosen;
        std::string err;
        invalidateTraceDisplay();
        stopMeasures();
        const bool ok = s2p::removeRois(pd_, std::vector<int>(chosen.begin(), chosen.end()), err);
        if (ok) {
            select_.removed(std::vector<int>(chosen.begin(), chosen.end()));
            s2p::computeNeoProb(pd_, richClassifier_.get());
        } else
            curErr_ = err;
        dirty_ = true;
    }
    // Apply one label to the whole selection, saving once .
    bool labelSelected(bool cell) {
        if (!labelsValid_ || (job_.joinable() && jobKind_ != kSize)) return false;
        if (select_.chosen.empty()) return false;
        if (pastRunAsked()) return false;
        // The row to go on to (not back to the top; s2p::curation::nextAfterLabel).
        const int next = s2p::curation::nextAfterLabel(rows_, select_.chosen);
        int changed = 0;
        std::string err;
        if (!s2p::setCellLabels(pd_, std::vector<int>(select_.chosen.begin(), select_.chosen.end()), cell, changed, err)) {
            curErr_ = err;
            return false;
        }
        curErr_.clear();
        rebuildRows();
        if (next >= 0) select_.click(next, rows_), scrollTo_ = next;
        dirty_ = true;
        return true;
    }
    void labelWithOptionalRange(bool cell, const std::vector<int>* range) {
        const auto prevSelect = select_;
        const int prevShow = show_, prevScroll = scrollTo_;
        const bool prevRangeSelected = scatterRangeSelected_;
        const bool hadRange = range && !range->empty();
        if (hadRange) {
            selectRois(*range, false);
            scatterRangeSelected_ = true;
        }
        if (!labelSelected(cell) && hadRange) {
            select_ = prevSelect;
            show_ = prevShow;
            scrollTo_ = prevScroll;
            scatterRangeSelected_ = prevRangeSelected;
            rebuildRows();
        }
    }
    // The cell types to choose from (chosen from a list decided beforehand): %USERPROFILE%\.neo2p\neo2p-view_cell_types.json,
    // a JSON list of names (a broken file: an empty list, said).
    static fs::path typesFile() { return errorlog::directory() / L"neo2p-view_cell_types.json"; }
    void loadTypes() {
        types_.clear();
        std::ifstream f(typesFile(), std::ios::binary);
        if (!f) return;
        try {
            const nlohmann::json j = nlohmann::json::parse(f);
            for (const auto& v : j)
                if (v.is_string() && !v.get<std::string>().empty()) types_.push_back(v.get<std::string>());
        } catch (const std::exception& e) {
            curErr_ = "cell types: " + typesFile().u8string() + " not read: " + e.what();
        }
    }
    void saveTypesList() {
        std::ofstream f(typesFile(), std::ios::binary | std::ios::trunc);
        f << nlohmann::json(types_).dump(1) << '\n';
        if (!f) curErr_ = "cell types: cannot write " + typesFile().u8string();
    }
    // The selected ROIs' type set at once (for all the selected ROIs at once); "" clears it. Saved to stat.json now.
    void typeSelected(const std::string& type) {
        stopMeasures();
        if (!labelsValid_ || job_.joinable() || select_.chosen.empty()) return;
        if (pastRunAsked()) return;
        std::string err;
        if (!s2p::setCellTypes(pd_, std::vector<int>(select_.chosen.begin(), select_.chosen.end()), type, err)) {
            curErr_ = err;
            return;
        }
        curErr_.clear();
        errorlog::write("neo2p-view", fmt("extraction: type [%s] for %zu ROIs (%s)", type.c_str(), select_.chosen.size(), pd_.dir.u8string().c_str()));
        rebuildRows();
        dirty_ = true;
    }
    void typeControls() {
        const bool busy = !labelsValid_ || job_.joinable();
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Type");
        ImGui::SameLine();
        std::vector<std::string> choices = types_;
        // types in this plane not in the list: offered too
        for (const auto& st : pd_.stat)
            if (!st.type.empty() && std::find(choices.begin(), choices.end(), st.type) == choices.end()) choices.push_back(st.type);
        // The choice by its name (a review: an index moved to another name when the list changed); gone: (none).
        if (!typePick_.empty() && std::find(choices.begin(), choices.end(), typePick_) == choices.end()) typePick_.clear();
        ImGui::SetNextItemWidth(130 * scale_);
        if (ImGui::BeginCombo("##type", typePick_.empty() ? "(none)" : typePick_.c_str())) {
            if (ImGui::Selectable("(none)", typePick_.empty())) typePick_.clear();
            for (size_t k = 0; k < choices.size(); ++k)
                if (ImGui::Selectable(fmt("%s##t%zu", choices[k].c_str(), k).c_str(), typePick_ == choices[k])) typePick_ = choices[k];
            ImGui::EndCombo();
        }
        tip("The type to give (Set): from the list (Types...); (none) clears it", "付ける Type (Set で)。一覧 (Types...) から。(none) は消す");
        ImGui::SameLine();
        ImGui::BeginDisabled(busy || select_.chosen.empty());
        if (ImGui::Button("Set")) typeSelected(typePick_);
        ImGui::EndDisabled();
        tip("Give all the selected ROIs this type (saved to stat.json now)", "選択した ROI 全部にこの Type を付ける (stat.json にすぐ保存)");
        ImGui::SameLine();
        if (ImGui::Button("Types...")) ImGui::OpenPopup("##types");
        tip("Edit the list of types (the same list for every recording: neo2p-view_cell_types.json)",
            "Type の一覧を編集する (どの記録でも同じ一覧: neo2p-view_cell_types.json)");
        if (ImGui::BeginPopup("##types")) {
            ImGui::TextUnformatted("Types");
            int remove = -1;
            for (size_t k = 0; k < types_.size(); ++k) {
                ImGui::PushID(int(k));
                if (ImGui::SmallButton("x")) remove = int(k);
                ImGui::SameLine();
                ImGui::TextUnformatted(types_[k].c_str());
                ImGui::PopID();
            }
            if (remove >= 0) types_.erase(types_.begin() + remove), saveTypesList();
            ImGui::SetNextItemWidth(130 * scale_);
            const bool enter = ImGui::InputText("##newtype", newType_, sizeof(newType_), ImGuiInputTextFlags_EnterReturnsTrue);
            ImGui::SameLine();
            if ((ImGui::Button("Add") || enter) && newType_[0]) {
                const std::string t = newType_;
                if (std::find(types_.begin(), types_.end(), t) == types_.end()) types_.push_back(t), saveTypesList();
                newType_[0] = 0;
            }
            ImGui::TextDisabled("(a name removed here stays on the ROIs that have it)");
            ImGui::EndPopup();
        }
    }
    void keys(bool focused, const std::vector<int>* range = nullptr) {
        if (!focused || plane_ < 0 || ImGui::GetIO().WantTextInput || ImGui::IsAnyItemActive()) return;
        // G cell, B not a cell, V Cells <-> Not cells (Tab moved the focus to the Add slider), Space the
        // ROIs shown or not.
        const bool cell = ImGui::IsKeyPressed(ImGuiKey_G, false);
        const bool notCell = ImGui::IsKeyPressed(ImGuiKey_B, false);
        const bool junk = ImGui::IsKeyPressed(ImGuiKey_Delete, false) || ImGui::IsKeyPressed(ImGuiKey_X, false);
        const bool useRange = range && !range->empty() && !scatterRangeSelected_ && labelsValid_ && !job_.joinable();
        if (!range || useRange || scatterRangeSelected_) {
            if (cell) labelWithOptionalRange(true, useRange ? range : nullptr);
            if (notCell) labelWithOptionalRange(false, useRange ? range : nullptr);
            if (junk) {
                if (useRange) selectRois(*range, false), scatterRangeSelected_ = true;
                removeSelected();
            }
        }
        if (ImGui::IsKeyPressed(ImGuiKey_V, false)) show_ = show_ == 0 ? 1 : 0, dirty_ = true;  // from All: Cells
        if (ImGui::IsKeyPressed(ImGuiKey_Space, false)) showRois_ = !showRois_, dirty_ = true;
    }
    // A manual ROI added from its pixel mask (ellipse or Magic wand), extracted on a thread.
    void addRoiStat(s2p::RoiStat roi) {
        if (historyViewing()) return;
        if (!labelsValid_ || job_.joinable() || plane_ < 0 || roi.xpix.empty()) return;
        if (project_) {  // a suite2p project: the frames suite2p's own traces are of (its registered data.bin)
            jobErr_.clear(), cancel_ = false, jobKind_ = kAdd;
            stopMeasures();
            added_ = pd_;
            const int planeNo = planeIndex();
            job_ = gui::jobThread("Adding the ROI", [this](const std::string& e) { jobReport_.clear(), jobResult_ = e, jobDone_ = true; },
                                  [this, roi = std::move(roi), planeNo] {
                std::string err;
                s2p::Source src;
                bool ok = s2p::projectSource(added_, planeNo, src, err);
                if (ok) ok = s2p::addRoi(added_, roi, src, planeNo, err, cancel_, &prog_);
                jobReport_ = ok ? fmt("Added ROI %zu (%zu px), from suite2p's data.bin", added_.stat.size(), roi.xpix.size()) : "", jobResult_ = ok ? "" : err;
                jobDone_ = true;
            });
            return;
        }
        // The frames read as the result was made: its recordings (a session's are taken
        // from its filelist when it opens), its correction (ops.json's motion_file: that file, read as it is or not at all;
        // "" none) and its xbin. A result from before motion_file was kept: a recording's tries its usual file, else none,
        // as before; a session's is refused (which correction it had cannot be told).
        const std::vector<fs::path> made = s2pview::sessionFiles(neo2p::ioPath(fs::u8path(outDir_),48));
        if (made.empty() ? session_.size() > 1 : !sameFiles(made, session_))
            return void(jobErr_ = made.empty() ? "This result is from a single recording: select only that recording to add ROIs"
                                               : "The recording for this result is not open: cannot add ROIs");
        // A scan-corrected or aligned result (Magic wand could not add on one): its recording replayed
        // with the Run's chain (s2pview::prepareResultSource), kept for further ROIs of the same Run.
        const auto prep = pd_.ops.value("preprocessing", nlohmann::json::object());
        if (!prep.value("scan_fingerprint", std::string()).empty() || !prep.value("align_file", std::string()).empty() ||
            !prep.value("align_reference", std::string()).empty()) {
            const std::string run = pd_.ops.value("run_id", std::string());
            if (src_ && (srcFor_ != outDir_ || src_->replayedRun.empty() || src_->replayedRun != run)) src_.reset();
            jobErr_.clear(), cancel_ = false, jobKind_ = kAdd;
            stopMeasures();
            added_ = pd_;
            const int planeNo = planeIndex();
            job_ = gui::jobThread("Adding the ROI", [this](const std::string& e) { jobReport_.clear(), jobResult_ = e, jobDone_ = true; },
                                  [this, roi = std::move(roi), planeNo, paths = session_, dir = outDir_, ops = pd_.ops] {
                std::string report, err;
                bool ok = true;
                if (!src_) {
                    auto src = std::make_shared<s2p::Source>();
                    ok = s2pview::prepareResultSource(paths, neo2p::ioPath(fs::u8path(dir), 48), ops, planeNo, *src, report, err, cancel_, &prog_);
                    if (ok) src_ = src, srcFor_ = dir, srcPath_ = -1;
                }
                if (ok && src_->T != added_.T) ok = false, err = fmt("Recording frame count (%d) differs from this result (%d): cannot add ROI", src_->T, added_.T);
                if (ok) ok = s2p::addRoi(added_, roi, *src_, planeNo, err, cancel_, &prog_);
                jobReport_ = ok ? fmt("Added ROI %zu (%zu px)", added_.stat.size(), roi.xpix.size()) : "", jobResult_ = ok ? "" : err;
                jobDone_ = true;
            });
            return;
        }
        const bool known = pd_.ops.contains("run_id")||(pd_.ops.contains("motion_file") && pd_.ops["motion_file"].is_string());
        neo2p::core::motion::Interpolation interpolation;
        if (!s2pview::resultInterpolation(pd_.ops, interpolation, jobErr_)) return;
        fs::path correction;
        if(known&&!neo2p::resolveResultArtifact(pd_.ops,neo2p::ioPath(fs::u8path(outDir_),48),"motion_file",correction))
            return void(jobErr_="Invalid motion artifact reference in result index");
        const std::string motionFile=correction.u8string();
        if (!known && session_.size() > 1) return void(jobErr_ = "This result has no recorded motion info: Run again to add ROIs");
        const int xb = pd_.ops.value("xbin", 1);  // as the result was made
        const int planeNo = planeIndex();
        // Only this plane's path needs its correction in the file (a run of some paths keeps only theirs)
        const int path = planeNo >= 0 && planeNo < int(info_.planes.size()) ? info_.planes[size_t(planeNo)].path : pd_.ops.value("path", 0);
        // The Source kept (from the run, or the ROI before) only when it was made for this output, the same way: by this
        // motion_file, holding this path's correction (else made again, which stops when the file lacks it); an
        // old result's (no motion_file) only for the path it was made for, as its usual file may hold some paths and not
        // others (one path's fall-back to none is not another's)
        const auto holds = [this](int p) { return std::find(src_->motionPaths.begin(), src_->motionPaths.end(), p) != src_->motionPaths.end(); };
        if (src_ && (srcFor_ != outDir_ || !src_->replayedRun.empty() || src_->interpolation != interpolation || src_->xbin != std::clamp(std::abs(xb), 1, 4) ||
                     (known ? src_->motionFile != motionFile || (!motionFile.empty() && !holds(path)) : srcPath_ != path)))
            src_.reset();
        jobErr_.clear(), cancel_ = false, jobKind_ = kAdd;
        stopMeasures();
        added_ = pd_;
        const bool fallback = !known;  // (one recording here)
        const s2pview::Motion mc = {known && motionFile.empty() ? s2pview::Motion::kNone : s2pview::Motion::kFile, true, 128, {path},
                                    fs::u8path(motionFile), false, interpolation};
        job_ = gui::jobThread("Adding the ROI", [this](const std::string& e) { jobReport_.clear(), jobResult_ = e, jobDone_ = true; }, [this, roi = std::move(roi), planeNo, mc, xb, fallback, path, paths = session_, dir = outDir_] {
            std::string report, err;
            bool ok = true;
            if (!src_) {  // the recording opened once, its correction from the file the run kept
                auto src = std::make_shared<s2p::Source>();
                bool motionErr = false;
                ok = s2pview::prepareSession(paths, mc, *src, report, err, cancel_, &prog_, xb, &motionErr);
                if (!ok && fallback && motionErr) {
                    report.clear(), err.clear();
                    ok = s2pview::prepareSession(paths, s2pview::Motion{s2pview::Motion::kNone, true, 128, {}}, *src, report, err, cancel_, &prog_, xb);
                }
                if (ok) src_ = src, srcFor_ = dir, srcPath_ = fallback ? path : -1;  // (a new result's is not an old one's)
            }
            if (ok && src_->T != added_.T) ok = false, err = fmt("Recording frame count (%d) differs from this result (%d): cannot add ROI", src_->T, added_.T);
            if (ok) ok = s2p::addRoi(added_, roi, *src_, planeNo, err, cancel_, &prog_);
            jobReport_ = ok ? fmt("Added ROI %zu (%zu px)", added_.stat.size(), roi.xpix.size()) : "", jobResult_ = ok ? "" : err;
            jobDone_ = true;
        });
    }
    // A ROI added by hand at image pixel (x, y): an ellipse addUm_ across (as the viewer's), on a thread.
    void addAt(float x, float y) {
        if (!labelsValid_ || job_.joinable() || plane_ < 0 || pastRunAsked()) return;
        s2p::RoiStat roi;
        double ux = 1, uy = 1;
        pdUm(ux, uy);
        const double rx = addUm_ / 2 / ux, ry = addUm_ / 2 / uy;
        for (int yy = std::max(0, int(std::floor(y - ry))); yy <= std::min(pd_.H - 1, int(std::ceil(y + ry))); ++yy)
            for (int xx = std::max(0, int(std::floor(x - rx))); xx <= std::min(pd_.W - 1, int(std::ceil(x + rx))); ++xx) {
                const double u = (xx - x) / std::max(0.5, rx), v = (yy - y) / std::max(0.5, ry);
                if (u * u + v * v <= 1) roi.xpix.push_back(xx), roi.ypix.push_back(yy), roi.lam.push_back(1.f);
            }
        addRoiStat(std::move(roi));
    }
    double wandBaseUm() const {
        double ux = 1, uy = 1;
        pdUm(ux, uy);
        if (pd_.ops.contains("detect") && pd_.ops["detect"].contains("diameter") && pd_.ops["detect"]["diameter"].is_array() &&
            pd_.ops["detect"]["diameter"].size() == 2) {
            const double dy = pd_.ops["detect"]["diameter"][0].get<double>();
            const double dx = pd_.ops["detect"]["diameter"][1].get<double>();
            if (dx > 0 && dy > 0 && std::isfinite(dx) && std::isfinite(dy)) return 0.5 * (dy * uy + dx * ux);
        }
        return addUm_ > 0 ? double(addUm_) : 10.0;
    }
    void resetWandDefaults() {
        const double base = wandBaseUm();
        wandMinUm_ = float(std::clamp(std::round(base * 0.5 * 10.0) / 10.0, 1.0, 80.0));
        wandMaxUm_ = float(std::clamp(std::round(base * 2.0 * 10.0) / 10.0, double(wandMinUm_) + 1.0, 120.0));
    }
    void clearWandCandidate() {
        wandHasCandidate_ = false;
        wandRes_ = s2p::MagicWandResult{};
        wandErr_.clear();
    }
    const std::vector<float>* wandImagePtr(const char** label = nullptr) const {
        const auto pick = [&](const std::vector<float>& img, const char* name) -> const std::vector<float>* {
            if (pd_.W > 0 && pd_.H > 0 && img.size() == size_t(pd_.W) * size_t(pd_.H)) {
                if (label) *label = name;
                return &img;
            }
            return nullptr;
        };
        int src = wandSource_;
        if (src == 0) src = (bg_ == 4 && hasE_) ? 2 : (bg_ == 1) ? 3 : (bg_ == 2 && hasStd_) ? 4 : (bg_ == 5 && hasMaxMin_) ? 7 : 1;
        if (src == 2 && hasE_) if (auto* p = pick(pd_.meanImgE, "Enhanced")) return p;
        if (src == 3) if (auto* p = pick(pd_.maxImg, "Max")) return p;
        if (src == 4 && hasStd_) if (auto* p = pick(pd_.stdImg, "Std")) return p;
        if (src == 5 && hasVcorr_) if (auto* p = pick(pd_.vcorr, "Vcorr")) return p;
        if (src == 6 && hasMaxProj_) if (auto* p = pick(pd_.maxProj, "MaxProj")) return p;
        if (src == 7 && hasMaxMin_) if (auto* p = pick(maxMinImg_, "Max-Min")) return p;
        return pick(pd_.meanImg, "Mean");
    }
    void runWandAt(double x, double y) {
        if (plane_ < 0 || pd_.W <= 0 || pd_.H <= 0) return;
        const std::vector<float>* img = wandImagePtr();
        if (!img) {
            wandHasCandidate_ = false;
            wandErr_ = "No image available for Magic wand";
            return;
        }
        double ux = 1, uy = 1;
        pdUm(ux, uy);
        s2p::MagicWandOptions wopt;
        wopt.minDiameterUm = wandMinUm_;
        wopt.maxDiameterUm = wandMaxUm_;
        wopt.smoothness = wandSmooth_;
        wopt.darkNucleus = (wandType_ == 1);
        wopt.umPerPxX = ux;
        wopt.umPerPxY = uy;
        wandSeedX_ = x;
        wandSeedY_ = y;
        wandRes_ = s2p::magicWand(*img, pd_.W, pd_.H, x, y, wopt);
        wandHasCandidate_ = wandRes_.ok;
        wandErr_ = wandRes_.ok ? "" : wandRes_.error;
    }
    void confirmWand() {
        if (!wandHasCandidate_ || !wandRes_.ok || wandRes_.xpix.empty()) return;
        // Keep the candidate when it cannot be added now (a past run shown, another job running): Enter must not drop it.
        if (!labelsValid_ || job_.joinable() || plane_ < 0) {
            wandErr_ = "Cannot add now (another job is running); the candidate is kept";
            return;
        }
        if (pastRunAsked()) return;
        s2p::RoiStat roi;
        roi.xpix = wandRes_.xpix;
        roi.ypix = wandRes_.ypix;
        roi.lam = wandRes_.lam;
        clearWandCandidate();
        addRoiStat(std::move(roi));
    }
    // Offscreen-only read-only demo hook for automated visual evidence (never writes to disk).
    // Format of NEO2P_WAND_DEMO: "bg=<0..5>;src=<0..7>;type=<0|1>;smooth=<f>;min=<f>;max=<f>;rois=<0|1>;pts=x1,y1;x2,y2;..."
    void applyWandDemo() {
        const wchar_t* off = _wgetenv(L"NEO2P_GUI_OFFSCREEN");
        const wchar_t* specW = _wgetenv(L"NEO2P_WAND_DEMO");
        if (!off || !*off || !specW || !*specW || pd_.W <= 0 || pd_.H <= 0) return;
        std::string spec = fs::path(specW).u8string();
        addMode_ = 1;
        bg_ = hasE_ ? 4 : 0;
        showRois_ = false;
        std::vector<std::pair<double, double>> pts;
        double demoZoom = 0, demoCx = -1, demoCy = -1;
        size_t pos = 0;
        while (pos < spec.size()) {
            size_t end = spec.find(';', pos);
            if (end == std::string::npos) end = spec.size();
            const std::string tok = spec.substr(pos, end - pos);
            pos = end + 1;
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) {
                const size_t comma = tok.find(',');
                if (comma != std::string::npos) pts.emplace_back(std::atof(tok.substr(0, comma).c_str()), std::atof(tok.substr(comma + 1).c_str()));
                continue;
            }
            const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
            if (k == "bg") bg_ = std::clamp(std::atoi(v.c_str()), 0, 5);
            else if (k == "src") wandSource_ = std::clamp(std::atoi(v.c_str()), 0, 7);
            else if (k == "type") wandType_ = std::clamp(std::atoi(v.c_str()), 0, 1);
            else if (k == "smooth") wandSmooth_ = std::clamp(float(std::atof(v.c_str())), 0.f, 1.f);
            else if (k == "min") wandMinUm_ = std::clamp(float(std::atof(v.c_str())), 1.f, 120.f);
            else if (k == "max") wandMaxUm_ = std::clamp(float(std::atof(v.c_str())), wandMinUm_ + 0.5f, 120.f);
            else if (k == "rois") showRois_ = (std::atoi(v.c_str()) != 0);
            else if (k == "zoom") demoZoom = std::clamp(std::atof(v.c_str()), 1.0, 32.0);
            else if (k == "cx") demoCx = std::atof(v.c_str());
            else if (k == "cy") demoCy = std::atof(v.c_str());
            else if (k == "pts") {
                const size_t comma = v.find(',');
                if (comma != std::string::npos) pts.emplace_back(std::atof(v.substr(0, comma).c_str()), std::atof(v.substr(comma + 1).c_str()));
            }
        }
        if (demoZoom > 1.0 && !pts.empty()) {
            if (demoCx < 0 || demoCy < 0) {
                demoCx = 0, demoCy = 0;
                for (const auto& pt : pts) demoCx += pt.first, demoCy += pt.second;
                demoCx /= double(pts.size()), demoCy /= double(pts.size());
            }
            view_.zoom = demoZoom;
            view_.x = (demoCx + 0.5) / pd_.W - 0.5 / view_.zoom;
            view_.y = (demoCy + 0.5) / pd_.H - 0.5 / view_.zoom;
            view_.clamp();
        }
        dirty_ = true;
        wandDemoResults_.clear();
        for (size_t i = 0; i < pts.size(); ++i) {
            runWandAt(pts[i].first, pts[i].second);
            if (i + 1 < pts.size() && wandRes_.ok) wandDemoResults_.push_back(wandRes_);
        }
    }
    // The open plane's index among the Source's planes (its folder's name: plane<k>).
    int planeIndex() const {
        const std::string n = planes_[size_t(plane_)].filename().u8string();
        return n.size() > 5 ? std::atoi(n.c_str() + 5) : 0;
    }

    void curation() {
        if (planes_.empty()) {
            if (project_) return ImGui::TextDisabled("No plane of this suite2p folder could be read (%s)", outDir_.c_str());
            ImGui::TextDisabled("No results: configure settings on the left and click Run (output: %s)", outDir_.c_str());
            previews();
            return;
        }
        pollMeasures();
        const bool advancedNeeded=advanced_ || (scatterOn_ &&
            ((scatterMode_==1 && (scatterCol_[0]>=s2p::curation::MeanRingZ || scatterCol_[1]>=s2p::curation::MeanRingZ)) ||
             (scatterMode_!=1 && (featureMask_&s2p::curation::advancedFeatures()))));
        if(measuresThread_.joinable()&&measuresAdvanced_&&!advancedNeeded)stopMeasures();
        if(plane_>=0&&!job_.joinable()&&!measuresThread_.joinable()&&measuresError_.empty()) {
            const bool need=std::any_of(pd_.stat.begin(),pd_.stat.end(),[&](const auto& st){return !st.measured||(advancedNeeded&&(!st.advancedMeasured||!st.advancedImageMeasured));});
            if(need)startMeasures(advancedNeeded);
        }
        if(measuresThread_.joinable())ImGui::TextDisabled("Computing ROI measures in background...");
        if(!measuresThread_.joinable()&&!measuresError_.empty()) {
            ImGui::TextWrapped("ROI measures: %s",measuresError_.c_str());
            if(ImGui::SmallButton("Retry measures"))measuresError_.clear();
        }
        curationKeys_ = ImGui::IsWindowFocused(ImGuiFocusedFlags_ChildWindows) && !ImGui::GetIO().WantTextInput && !ImGui::IsAnyItemActive();
        keys(curationKeys_);
        if(pd_.ops.is_object()){
            if(pd_.ops.value("motion_unmeasured",false)){
                ImGui::PushStyleColor(ImGuiCol_Text,ImVec4(1,.36f,.25f,1));
                ImGui::TextWrapped(gui::scanText("WARNING: path %d channel %d has no measured motion shifts; motion correction was not applied. Measure again with a suitable reference.","警告: path %d channel %d の揺れを一度も測定できず、揺れ補正を行っていません。適切な基準信号で測り直してください。"),
                    pd_.ops.value("path",0),pd_.ops.value("channel",0));
                ImGui::PopStyleColor();
            }
            if (pd_.ops.value("cnn_peak_limit_reached", false)) {
                ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1,.65f,.21f,1));
                ImGui::TextWrapped(gui::scanText("CNN evaluated the %d strongest candidates. Some ROIs may be missing.",
                                                "CNN の候補が上限に達し、上位 %d 件を評価しました。未検出の ROI が残る可能性があります。"),
                                   pd_.ops.value("cnn_peak_count", 0));
                ImGui::PopStyleColor();
            }
            const int maxRois=pd_.ops.value("max_rois",20000);
            const bool limit=pd_.ops.value("detection_limit_reached",maxRois>0&&pd_.ops.value("found",0)>=maxRois);
            if(limit){
                ImGui::PushStyleColor(ImGuiCol_Text,ImVec4(1,.36f,.25f,1));
                ImGui::TextWrapped(gui::scanText("WARNING: ROI detection reached max_iterations (%d); additional ROIs may remain.","警告: 検出数が max_iterations (%d) に達しました。未検出の ROI が残る可能性があります。"),maxRois);
                ImGui::PopStyleColor();
            }
            const auto prep=pd_.ops.value("preprocessing",nlohmann::json::object());
            for(const auto& e:prep.value("denoise_diagnostics",nlohmann::json::array()))if(e.contains("deepcad")){
                const auto n=e["deepcad"].value("temporal_noise",nlohmann::json::object());
                if(n.value("warning",false)&&n.contains("lag1")&&n["lag1"].is_number()){
                    ImGui::PushStyleColor(ImGuiCol_Text,ImVec4(1,.36f,.25f,1));
                    ImGui::TextWrapped(gui::scanText("WARNING: member %d plane %d, noise lag1 %.3f. Noise2Noise premise violated; DeepCAD may be ineffective.","警告: 記録 %d plane %d のノイズ lag1 %.3f。Noise2Noise の前提が崩れ、DeepCAD が効かない可能性が高いです。"),e.value("member",0)+1,e.value("plane",0)+1,n["lag1"].get<double>());
                    ImGui::PopStyleColor();
                }
            }
        }
        // The controls over the image in boxes by what they do: the image shown; which ROIs and how; the
        // mouse on the image (Polygon selection, adding ROIs by Ellipse or Magic wand). A box's line `pad` around its
        // controls; the rows `pad` further apart so the boxes keep one ItemSpacing between them.
        const float pad = std::floor(3 * scale_);
        const ImVec4 ac = ImGui::GetStyleColorVec4(ImGuiCol_CheckMark);
        const ImU32 boxCol = ImGui::ColorConvertFloat4ToU32(ImVec4(ac.x, ac.y, ac.z, 0.45f));
        // a row of boxes `pad` lower and `pad` to the right (the pane clips at its left edge: the line seen whole)
        const auto boxRow = [&] { ImGui::SetCursorPos(ImVec2(ImGui::GetCursorPosX() + pad + 1, ImGui::GetCursorPosY() + pad)); };
        const auto boxBegin = [&] { ImGui::BeginGroup(); };
        const auto boxEnd = [&] {
            ImGui::EndGroup();
            const ImVec2 a = ImGui::GetItemRectMin(), b = ImGui::GetItemRectMax();
            ImGui::GetWindowDrawList()->AddRect(ImVec2(a.x - pad, a.y - pad), ImVec2(b.x + pad, b.y + pad), boxCol, ImGui::GetStyle().FrameRounding);
        };
        const auto boxNext = [&] { ImGui::SameLine(0, ImGui::GetStyle().ItemSpacing.x + 2 * pad); };
        boxRow();
        boxBegin();
        ImGui::SetNextItemWidth(260 * scale_);
        const std::string cur = plane_ >= 0 ? planes_[size_t(plane_)].filename().u8string() + "  " + pd_.name : "";
        ImGui::BeginDisabled(job_.joinable() && jobKind_ == kAdd);
        if (ImGui::BeginCombo("##plane", cur.c_str())) {
            for (int k = 0; k < int(planes_.size()); ++k) {
                const std::string l = planes_[size_t(k)].filename().u8string();
                if (ImGui::Selectable(l.c_str(), k == plane_)) openPlane(k);
            }
            ImGui::EndCombo();
        }
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (ImGui::RadioButton("ROIs", &bg_, 3)) dirty_ = true;
        tip("ROIs only on black (suite2p's ROIs). Brightness reflects pixel lambda", "黒の上に ROI だけ (suite2p の ROIs)。色の濃さは各画素の λ");
        ImGui::SameLine();
        if (ImGui::RadioButton("Mean", &bg_, 0)) dirty_ = true;
        ImGui::SameLine();
        ImGui::BeginDisabled(!hasE_);
        if (ImGui::RadioButton("Enhanced", &bg_, 4)) dirty_ = true;
        ImGui::EndDisabled();
        tip(hasE_ ? "suite2p's meanImgE (locally normalized mean image)" : "No meanImgE.npy (older result); re-extract to generate it",
            hasE_ ? "suite2p の meanImgE (平均像を局所的に正規化したもの)" : "meanImgE.npy がない (古い結果)。再抽出すると保存される");
        ImGui::SameLine();
        if (ImGui::RadioButton("Max", &bg_, 1)) dirty_ = true;
        ImGui::SameLine();
        ImGui::BeginDisabled(!hasStd_);
        if (ImGui::RadioButton("Std", &bg_, 2)) dirty_ = true;
        ImGui::EndDisabled();
        if (!hasStd_) tip("No Std image (older result or all zeros); re-extract to generate it", "Std 像がない (古い結果、または全画素が 0)。再抽出すると保存される");
        ImGui::SameLine();
        ImGui::BeginDisabled(!hasMaxMin_);
        if (ImGui::RadioButton("Max-Min", &bg_, 5)) dirty_ = true;
        ImGui::EndDisabled();
        tip(hasMaxMin_ ? "Max - Min of the binned movie (each pixel's maximum less its minimum over the bins): what stays the same in every bin, such as a one-photon recording's background, cancels"
                       : "No minImg.npy (a result made before 2026-12-09); re-extract to generate it",
            hasMaxMin_ ? "ビン化した動画の Max - Min (各画素のビンの中の最大から最小を引いたもの)。1-photon の記録の背景のように、どのビンでも変わらない明るさは消える"
                       : "minImg.npy がない (2026-12-09 より前の結果)。再抽出すると保存される");
        ImGui::SameLine();
        if (ImGui::RadioButton("Movie", &bg_, 6)) dirty_ = true, movieLast_ = ImGui::GetTime();
        tip("The motion-corrected, unfiltered frames of this result (as the correlation map reads them), with the ROIs over them.\n"
            "Opens the recording the first time; the display range is fixed from the mean and max images (LUT beside).\n"
            "Click a trace below to jump to that frame and pause.",
            "この結果の揺れ補正済み・フィルタなしのフレームを ROI と重ねて再生する (相関マップと同じ読み方)。\n"
            "最初に記録を開く。表示範囲は平均像と最大像から決めて固定する (横の LUT で調整)。\n"
            "下のトレースをクリックすると、そのフレームへ移動して一時停止する。");
        if (bg_ != 3) {  // the background's LUT ("mean / max / std saturate too much")
            ImGui::SameLine();
            ImGui::SetNextItemWidth(170 * scale_);
            if (ImGui::DragFloatRange2("##lut", &lutLo_[bg_], &lutHi_[bg_], 0.05f, 0.f, 100.f, "%.1f %%", "%.2f %%",
                                       ImGuiSliderFlags_AlwaysClamp))
                lutHi_[bg_] = std::max(lutHi_[bg_], lutLo_[bg_] + 0.01f), dirty_ = true;
            tip("Background LUT: black and white percentiles [%] from this image's pixel distribution (remembered per image).\n"
                "Raise the upper bound if too bright/saturated. Double-click to type a value.",
                "背景の LUT: 黒にするパーセンタイルと白にするパーセンタイル [%]。この像の画素の分布から (像ごとに覚える)。\n"
                "白が多い (サチる) ときは右を上げる。ダブルクリックで数値を入力");
            ImGui::SameLine();
            ImGui::SetNextItemWidth(70 * scale_);
            if (ImGui::DragFloat("##gamma", &lutGamma_[bg_], 0.01f, 0.2f, 5.f, "Gamma %.2f", ImGuiSliderFlags_AlwaysClamp)) dirty_ = true;
            tip("Gamma: > 1 enhances dark details, < 1 enhances bright differences", "ガンマ。1 より大きいと暗いところが見えやすく、小さいと明るいところの差が見えやすい");
            ImGui::SameLine();
            if (ImGui::SmallButton("Reset##lut")) lutLo_[bg_] = 1, lutHi_[bg_] = 99.5f, lutGamma_[bg_] = 1, dirty_ = true;
            tip("Reset to 1 % - 99.5 %, Gamma 1", "1 % - 99.5 %、ガンマ 1 に戻す");
        }
        movieControls();
        gui::sameLineIfFits(ImGui::CalcTextSize("Reset view").x+2*ImGui::GetStyle().FramePadding.x);
        if (ImGui::Button("Reset view")) view_.reset();
        boxEnd();
        boxRow();
        boxBegin();
        if (ImGui::RadioButton("Cells", &show_, 0)) dirty_ = true;
        ImGui::SameLine();
        if (ImGui::RadioButton("Not cells", &show_, 1)) dirty_ = true;
        ImGui::SameLine();
        if (ImGui::RadioButton("All", &show_, 2)) dirty_ = true;
        tip("Filter Cells / Not cells (press V to toggle Cells vs Not cells). All shows every ROI (non-cells are magenta under Random color).",
            "Cells / Not cells の絞り込み (V で Cells と Not cells を切り替え)。All は全 ROI (Random のとき、細胞でないものはマゼンタ)");
        gui::sameLineIfFits(ImGui::CalcTextSize("ROIs").x + ImGui::GetFrameHeight() * 2);
        if (ImGui::Checkbox("ROIs##show", &showRois_)) dirty_ = true;
        tip("Show ROIs on image (Space)", "像に ROI を描く (Space)");
        ImGui::SameLine();
        if (ImGui::Checkbox(fmt("Junk (%zu)##junk", pd_.junk.stat.size()).c_str(), &showJunk_)) dirty_ = true, junkSel_ = -1;
        tip("Show deleted ROIs (from plane's junk\\ folder) as dashed gray outlines. Click on empty area over one to select and click Restore.",
            "消した ROI (plane のフォルダの junk\\) を灰色の点線で像に描く。上に ROI がないところをクリックすると選び、Restore で戻せる");
        ImGui::SameLine();
        if (ImGui::Checkbox("Selected only", &selectedOnly_)) dirty_ = true;
        tip("Display only selected ROIs on the image; list keeps Cells / Not cells / All", "像には選択中の ROI だけを表示。一覧は Cells / Not cells / All のまま");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(130 * scale_);
        const char* colors[IM_ARRAYSIZE(colorColumns_)];
        colors[0] = "Random";
        for (int k = 1; k < IM_ARRAYSIZE(colorColumns_); ++k) colors[k] = s2p::curation::columnName(colorColumns_[k]);
        if (ImGui::Combo("Color", &color_, colors, advanced_ ? IM_ARRAYSIZE(colors) : IM_ARRAYSIZE(colors) - 4)) dirty_ = true;
        tip(color_ ? (colorRange_ ? fmt("5th-95th percentile of finite values across all ROIs in this plane (cells and not cells): %.4g - %.4g\nBlue -> Cyan -> Yellow; out-of-range uses endpoint colors, missing values are gray", colorLo_, colorHi_)
                                 : "No finite values in visible ROIs; shown in gray")
                   : "Cells colored by ROI number; non-cells are magenta with a solid outline",
            color_ ? (colorRange_ ? fmt("この平面の全 ROI (cell と not a cell の両方) の有限な値の 5–95 パーセンタイル: %.4g – %.4g\n青 → シアン → 黄。範囲外は端の色、値がない ROI は灰色", colorLo_, colorHi_)
                                 : "表示中の ROI に有限な値がない。灰色で表示")
                   : "Cell は ROI 番号で決まる色、Not a cell はマゼンタの色と実線の輪郭");
        int cells = 0;
        for (int i = 0; i < int(pd_.stat.size()); ++i) cells += isCell(i);
        ImGui::SameLine();
        ImGui::TextDisabled("%d / %zu cells", cells, pd_.stat.size());
        boxEnd();
        boxRow();
        boxBegin();
        if (ImGui::RadioButton("Ellipse##addmode", &addMode_, 0)) clearWandCandidate();
        tip("Manual ROI mode: Alt + left-click on the image to add an elliptical ROI of the specified diameter",
            "手動 ROI 追加 (楕円): 像の上で Alt + 左クリックすると、指定した直径の楕円 ROI を足す");
        ImGui::SameLine();
        if (ImGui::RadioButton("Magic wand##addmode", &addMode_, 1)) imgSel_ = kSelSingle, imgPolyPts_.clear();
        tip("Cell Magic Wand mode: click inside a cell on the image to preview its contour, adjust min/max diameter with the mouse wheel,\n"
            "and press Enter or click Confirm to add as a manual ROI (Esc or right-click to cancel).",
            "Cell Magic Wand モード: 像の上で細胞の中をクリックして輪郭候補を表示し、ホイールで直径範囲を調整、\n"
            "Enter または Confirm で手動 ROI として追加 (Esc または右クリックで取り消し)。");
        if (addMode_ == 0) {
            ImGui::SameLine();
            ImGui::SetNextItemWidth(110 * scale_);
            ImGui::SliderFloat("##addum", &addUm_, 2, 40, "Add %.0f µm");
            tip("Alt + left-click on the image to add an elliptical ROI of this diameter (re-reads the recording to extract traces)",
                "像の上で Alt + 左クリックすると、この直径の ROI を足す (楕円。時系列は記録をもう一度読んで計算する)");
            ImGui::SameLine();
            if (ImGui::SmallButton("Size##addum")) {  // from the cells as they are now 
                double ux = 1, uy = 1;
                pdUm(ux, uy);
                int cells = 0;
                const double d = s2p::cellDiameterUm(pd_, ux, uy, cells);
                if (cells > 0 && d > 0) addUm_ = float(std::clamp(std::round(d * 10) / 10, 2.0, 40.0)), addSizeNote_ = fmt("Median of %d cells: %.1f µm", cells, d);
                else addSizeNote_ = "No cells";
            }
            tip("Set Add diameter to the median equivalent soma diameter of current cell ROIs (iscell)" +
                    (addSizeNote_.empty() ? std::string() : "\nLast: " + addSizeNote_),
                "Add の直径を、いま細胞にしている ROI (iscell) の大きさの中央値 (細胞体の画素の面積からの直径) にする" +
                    (addSizeNote_.empty() ? std::string() : "\n前回: " + addSizeNote_));
        } else {
            bool wandChanged = false;
            ImGui::SameLine();
            ImGui::SetNextItemWidth(175 * scale_);
            if (ImGui::DragFloatRange2("##wanddia", &wandMinUm_, &wandMaxUm_, 0.2f, 1.0f, 120.0f, "Min %.1f µm", "Max %.1f µm",
                                       ImGuiSliderFlags_AlwaysClamp)) {
                wandMaxUm_ = std::max(wandMaxUm_, wandMinUm_ + 0.5f);
                wandChanged = true;
            }
            tip("Minimum and maximum cell diameter [µm] for Magic wand (default: 0.5x to 2x of the configured diameter).\n"
                "While a candidate is shown, scroll wheel adjusts Max diameter and Shift+wheel adjusts Min diameter.",
                "Magic wand の最小・最大直径 [µm]（既定: 設定 diameter の 0.5〜2 倍）。\n"
                "候補の表示中はホイールで最大直径、Shift+ホイールで最小直径を調整できます。");
            ImGui::SameLine();
            if (ImGui::SmallButton("Reset##wanddia")) resetWandDefaults(), wandChanged = true;
            tip("Reset min/max diameter to 0.5x - 2x of the plane's configured diameter",
                "最小・最大直径をこの plane の設定 diameter の 0.5〜2 倍に戻す");
            ImGui::SameLine();
            ImGui::SetNextItemWidth(95 * scale_);
            if (ImGui::SliderFloat("##wandsmooth", &wandSmooth_, 0.f, 1.f, "Smooth %.2f", ImGuiSliderFlags_AlwaysClamp)) wandChanged = true;
            tip("Boundary smoothness (0 = follows fine irregularities, 1 = circular; inverse of ImageJ Cell Magic Wand's roughness).",
                "輪郭の滑らかさ（0: 細かい凹凸に追従、1: 円形。ImageJ Cell Magic Wand の roughness の逆方向）。");
            ImGui::SameLine();
            ImGui::SetNextItemWidth(115 * scale_);
            const char* wandTypes[] = {"Bright cell", "Dark nucleus"};
            if (ImGui::Combo("##wandtype", &wandType_, wandTypes, 2)) wandChanged = true;
            tip("Bright cell: filled bright soma on a darker background.\nDark nucleus: bright cytoplasmic ring surrounding a darker nucleus.",
                "Bright cell: 暗い背景上の明るい細胞体。\nDark nucleus: 暗い核を囲む明るいリング状の細胞体。");
            ImGui::SameLine();
            ImGui::SetNextItemWidth(95 * scale_);
            const char* srcNames[] = {"Current", "Mean", "Enhanced", "Max", "Std", "Vcorr", "MaxProj", "Max-Min"};
            const bool srcAvail[] = {true, true, hasE_, true, hasStd_, hasVcorr_, hasMaxProj_, hasMaxMin_};
            if (ImGui::BeginCombo("##wandsrc", srcNames[std::clamp(wandSource_, 0, 7)])) {
                for (int s = 0; s < 8; ++s) {
                    ImGui::BeginDisabled(!srcAvail[s]);
                    if (ImGui::Selectable(srcNames[s], wandSource_ == s)) wandSource_ = s, wandChanged = true;
                    ImGui::EndDisabled();
                }
                ImGui::EndCombo();
            }
            const char* usedSrcName = "Mean";
            wandImagePtr(&usedSrcName);
            tip(fmt("Image used by Magic wand to find the cell contour (currently: %s).\nCurrent uses the displayed background image, or Mean when ROIs-only is shown.", usedSrcName),
                fmt("Magic wand が輪郭抽出に使う画像（現在: %s）。\nCurrent は表示中の背景画像（ROIs のみ表示時は Mean）を使います。", usedSrcName));
            if (wandChanged && wandHasCandidate_) runWandAt(wandSeedX_, wandSeedY_);
            if (wandHasCandidate_) {
                ImGui::SameLine();
                ImGui::BeginDisabled(!labelsValid_ || job_.joinable());
                if (ImGui::SmallButton("Confirm##wand")) confirmWand();
                ImGui::EndDisabled();
                tip("Add the candidate contour as a manual ROI (Enter); extracts traces and computes ROI measures",
                    "候補の輪郭を手動 ROI として追加 (Enter)。時系列の抽出と特徴量の計算を行います");
                ImGui::SameLine();
                if (ImGui::SmallButton("Cancel##wand")) clearWandCandidate();
                tip("Discard the current Magic wand candidate (Esc / right-click)", "現在の Magic wand 候補を取り消す (Esc / 右クリック)");
                ImGui::SameLine();
                ImGui::TextDisabled("%zu px (%.1f µm)", wandRes_.xpix.size(), wandRes_.equivDiameterUm);
            }
            if (!wandErr_.empty()) ImGui::TextColored(ImVec4(1, 0.45f, 0.35f, 1), "Magic wand: %s", wandErr_.c_str());
        }
        boxEnd();
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(ImGui::GetStyle().ItemSpacing.x, 0));
        ImGui::Dummy(ImVec2(1, pad));  // the image below the last box's line, one ItemSpacing as between the rows
        ImGui::PopStyleVar();
        if (!curErr_.empty()) ImGui::TextColored(ImVec4(1, 0.45f, 0.35f, 1), "%s", curErr_.c_str());
        if (plane_ < 0 || pd_.W <= 0) return;
        const ImVec2 avail = ImGui::GetContentRegionAvail();
        const float listW = std::min(520 * scale_, avail.x * 0.52f), traceH = 310 * scale_;
        double ux = 1, uy = 1;
        pdUm(ux, uy);
        const float below = ImGui::GetFrameHeightWithSpacing() + 2 * pad;  // the selection's box under the image
        const auto fit = s2p::curation::View::fit(pd_.W, pd_.H, ux, uy, std::max(40.f, avail.x - listW - 8 * scale_),
                                                 std::max(80.f, avail.y - traceH - below));
        const float w = float(fit.x), h = float(fit.y);
        rebuildRows();
        if (dirty_) render();
        ImGui::BeginGroup();
        imagePanel(w, h);
        // How ROIs are selected on the image, under it: Single (a click), Rect (a box dragged), Polygon
        boxRow();
        boxBegin();
        ImGui::AlignTextToFramePadding();
        ImGui::TextDisabled("Select");
        ImGui::SameLine();
        const int selBefore = imgSel_;
        ImGui::RadioButton("Single##imgsel", &imgSel_, kSelSingle);
        tip("Click an ROI on the image to select it (Ctrl: toggle, Shift: range in the list). Left-drag: pan.",
            "像の上の ROI をクリックで選ぶ (Ctrl: 追加 / 解除、Shift: 一覧の順で範囲)。左ドラッグ: 移動");
        ImGui::SameLine();
        ImGui::RadioButton("Rect##imgsel", &imgSel_, kSelRect);
        tip("Drag a rectangle on the image: the ROIs whose centres are inside are selected (Ctrl held: added to the selection).\n"
            "A click still selects one ROI. Middle-drag: pan.",
            "像の上で四角をドラッグ: 中心が中にある ROI を選ぶ (Ctrl を押していれば今の選択に足す)。\n"
            "クリックは 1 つの ROI を選ぶ。中ボタンのドラッグ: 移動");
        ImGui::SameLine();
        ImGui::RadioButton("Polygon##imgsel", &imgSel_, kSelPolygon);
        tip("Select ROIs on the image by a polygon: click its corners; close it by clicking its first corner, a double click,\n"
            "a right click or Enter (Ctrl held: added to the selection). The ROIs whose centres are inside are selected. Esc: drop it.",
            "像の上で多角形で ROI を選ぶ: 角をクリックで置き、最初の角のクリック、ダブルクリック、右クリック、Enter で閉じる\n"
            "(Ctrl を押していれば今の選択に足す)。中心が中にある ROI を選ぶ。Esc: やめる");
        if (imgSel_ != selBefore) {
            imgPolyPts_.clear();
            if (imgSel_ != kSelSingle) addMode_ = 0, clearWandCandidate();  // (a click in Magic wand adds a contour)
        }
        boxEnd();
        ImGui::EndGroup();
        const float columnH = ImGui::GetItemRectSize().y;
        ImGui::SameLine();
        ImGui::BeginChild("rois", ImVec2(0, columnH), ImGuiChildFlags_None);
        roiPanel();
        ImGui::EndChild();
        traces();
    }
    void rebuildRows() {
        rows_.clear();
        for (int i = 0; i < int(pd_.stat.size()); ++i)
            if (s2p::curation::inGroup(isCell(i), show_)) rows_.push_back(i);
        s2p::curation::sortRows(rows_, pd_.stat, pd_.iscell, sortColumn_, sortAscending_);
        if (sortByType_)  // by its type's name, none last, ties by ROI # 
            std::stable_sort(rows_.begin(), rows_.end(), [&](int a, int b) {
                const std::string &x = pd_.stat[size_t(a)].type, &y = pd_.stat[size_t(b)].type;
                if (x.empty() != y.empty()) return y.empty();
                if (x != y) return sortAscending_ ? x < y : x > y;
                return a < b;
            });
    }
    // The image zoomed to ROI i: a square 4 times its extent, at least 40 um (40 px without a pixel size) across, as the
    // post-process window's zoomed image; Reset view goes back to the whole image.
    void zoomToRoi(int i) {
        if (i < 0 || i >= int(pd_.stat.size()) || pd_.W <= 0 || pd_.H <= 0) return;
        const DisplayPixels st(pd_.stat[size_t(i)], pd_.W, pd_.H);
        if (st.xpix.empty() || st.ypix.size() != st.xpix.size()) return;
        double ux = 1, uy = 1;
        pdUm(ux, uy);
        const auto [x0, x1] = std::minmax_element(st.xpix.begin(), st.xpix.end());
        const auto [y0, y1] = std::minmax_element(st.ypix.begin(), st.ypix.end());
        const double side = std::max({40.0, 4 * (*x1 - *x0 + 1) * ux, 4 * (*y1 - *y0 + 1) * uy});  // on the sample
        // (the view shows 1 / zoom of the image along both axes)
        const double frac = std::max(side / (pd_.W * ux), side / (pd_.H * uy));
        view_.zoom = std::clamp(1.0 / std::max(1e-9, frac), 1.0, 32.0);
        view_.x = (*x0 + *x1 + 1) / 2.0 / pd_.W - 0.5 / view_.zoom, view_.y = (*y0 + *y1 + 1) / 2.0 / pd_.H - 0.5 / view_.zoom;
        view_.clamp();
        dirty_ = true;
    }
    void pick(int i) {
        const auto& io = ImGui::GetIO();
        select_.click(i, rows_, io.KeyCtrl, io.KeyShift);
        scrollTo_ = select_.active;
        dirty_ = true;
    }
    // A click is committed on release; once the drag threshold is crossed it stays a pan .
    void imagePanel(float w, float h) {
        const ImVec2 p0 = ImGui::GetCursorScreenPos(), m = ImGui::GetMousePos();
        ImGui::InvisibleButton("##roiimage", ImVec2(w, h), ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight |
                                                               ImGuiButtonFlags_MouseButtonMiddle);
        ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelY);
        const bool hovered = ImGui::IsItemHovered();
        const double sx = (m.x - p0.x) / w, sy = (m.y - p0.y) / h;
        auto& io = ImGui::GetIO();
        // Rect: a left-drag draws the box instead of panning; the middle button pans in every mode
        const bool rectMode = imgSel_ == kSelRect && addMode_ == 0;
        if (ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Middle, 0.f) && (io.MouseDelta.x != 0 || io.MouseDelta.y != 0))
            view_.pan(io.MouseDelta.x / w, io.MouseDelta.y / h);
        if (hovered && io.MouseWheel != 0) {
            if (addMode_ == 1 && wandHasCandidate_ && !io.KeyCtrl) {
                const float factor = io.MouseWheel > 0 ? 1.1f : (1.0f / 1.1f);
                if (io.KeyShift) wandMinUm_ = std::clamp(wandMinUm_ * factor, 1.0f, std::max(1.0f, wandMaxUm_ - 0.5f));
                else wandMaxUm_ = std::clamp(wandMaxUm_ * factor, wandMinUm_ + 0.5f, 120.0f);
                runWandAt(wandSeedX_, wandSeedY_);
            } else {
                view_.wheel(io.MouseWheel, sx, sy);
            }
        }
        if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left) && !ImGui::IsMouseDown(ImGuiMouseButton_Right) &&
            !ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
            imageDown_ = true; imageDragged_ = false; imageAlt_ = io.KeyAlt; imageChord_ = false; imageStart_ = imageLast_ = m;
        }
        if (imageDown_ && (ImGui::IsMouseDown(ImGuiMouseButton_Right) || ImGui::IsMouseClicked(ImGuiMouseButton_Right))) imageChord_ = true;
        if (imageDown_ && (ImGui::IsMouseDown(ImGuiMouseButton_Left) || ImGui::IsMouseReleased(ImGuiMouseButton_Left))) {
            const float dx = m.x - imageStart_.x, dy = m.y - imageStart_.y;
            const bool wasDragging = imageDragged_;
            if (dx * dx + dy * dy >= 16 * scale_ * scale_) imageDragged_ = true;
            if (imageDragged_ && !(rectMode && !imageAlt_)) {
                const ImVec2 from = wasDragging ? imageLast_ : imageStart_;
                view_.pan((m.x - from.x) / w, (m.y - from.y) / h);
            }
            imageLast_ = m;
        }
        const auto pixel = view_.pixel(m.x - p0.x, m.y - p0.y, w, h, pd_.W, pd_.H);
        const double px = pixel.x, py = pixel.y;
        const int x = std::clamp(int(std::floor(px)), 0, pd_.W - 1), y = std::clamp(int(std::floor(py)), 0, pd_.H - 1);
        if (imageDown_ && ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
            if (imageDragged_ && rectMode && !imageAlt_ && !imageChord_) {  // the box's ROIs (released outside the image too)
                const auto a = view_.pixel(imageStart_.x - p0.x, imageStart_.y - p0.y, w, h, pd_.W, pd_.H);
                const double x0 = std::min(a.x, px), x1 = std::max(a.x, px), y0 = std::min(a.y, py), y1 = std::max(a.y, py);
                selectCentresInside([&](double cx, double cy) { return cx >= x0 && cx <= x1 && cy >= y0 && cy <= y1; });
            } else if (hovered && !imageDragged_ && !imageChord_) {
                const int r = map_[size_t(y) * pd_.W + x], jr = r < 0 ? junkAt(x, y) : -1;
                if (addMode_ == 1) runWandAt(px - 0.5, py - 0.5);
                else if (imageAlt_) addAt(float(px - .5), float(py - .5));
                else if (imgSel_ == kSelPolygon) imgPolyClick(m, p0, w, h, px, py);
                else if (jr >= 0) junkSel_ = jr, dirty_ = true;  // a junk ROI (shown, none on top of it)
                else junkSel_ = -1, pick(r);
            }
            imageDown_ = false;
        }
        if (addMode_ == 1 && wandHasCandidate_ && !io.WantTextInput && !ImGui::IsAnyItemActive()) {
            if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) clearWandCandidate();
            else if (ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false)) confirmWand();
        }
        const bool imgPoly = imgSel_ == kSelPolygon;
        if (imgPoly && hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
            if (imgPolyPts_.size() >= 2) {  // (its first click put a corner here already)
                const ImVec2 a = imgToScreen(imgPolyPts_.back(), p0, w, h), b = imgToScreen(imgPolyPts_[imgPolyPts_.size() - 2], p0, w, h);
                if (std::hypot(a.x - b.x, a.y - b.y) < 4 * scale_) imgPolyPts_.pop_back();
            }
            imgPolyClose();
            imageDown_ = false;  // (its release then puts no corner)
        }
        if (imgPoly && !imgPolyPts_.empty() && (hovered || imageDown_) && !io.WantTextInput) {
            if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) imgPolyPts_.clear();
            else if (ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false)) imgPolyClose();
        }
        if (addMode_ == 1 && wandHasCandidate_ && hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Right) && !imageDown_) {
            clearWandCandidate();
        } else if (imgPoly && !imgPolyPts_.empty() && hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Right) && !imageDown_) {
            imgPolyClose();
        } else if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Right) && !imageDown_ &&
            !ImGui::IsMouseDown(ImGuiMouseButton_Left) && !ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
            const int roi = map_[size_t(y) * pd_.W + x];
            if (roi >= 0 && roi < int(pd_.stat.size()) && labelsValid_) setCell(roi, !isCell(roi));
        }
        ImGui::GetWindowDrawList()->AddImage(ImTextureID(tex_.srv), p0, ImVec2(p0.x + w, p0.y + h),
                                           ImVec2(float(view_.x), float(view_.y)), ImVec2(float(view_.u(1)), float(view_.v(1))));
        if (showRois_ && pd_.ops.is_object() && pd_.ops.contains("detect_area")) {  // the area this result was detected in (Define area)
            try {
                ImDrawList* dl = ImGui::GetWindowDrawList();
                dl->PushClipRect(p0, ImVec2(p0.x + w, p0.y + h), true);
                std::vector<ImVec2> pts;
                for (const auto& polygon : pd_.ops.at("detect_area").get<std::vector<std::vector<std::array<double, 2>>>>()) {
                    pts.clear();
                    for (const auto& v : polygon) pts.push_back(imgToScreen(ImVec2(float(v[0] * pd_.W), float(v[1] * pd_.H)), p0, w, h));
                    dl->AddPolyline(pts.data(), int(pts.size()), IM_COL32(90, 220, 255, 190), ImDrawFlags_Closed, 1.5f * scale_);
                }
                dl->PopClipRect();
            } catch (const std::exception&) {
            }
        }
        auto drawWandContour = [&](const s2p::MagicWandResult& wr, ImU32 lineCol, ImU32 fillCol, bool drawBounds) {
            if (!wr.ok || wr.contourX.size() < 3) return;
            ImDrawList* dl = ImGui::GetWindowDrawList();
            dl->PushClipRect(p0, ImVec2(p0.x + w, p0.y + h), true);
            std::vector<ImVec2> pts(wr.contourX.size());
            for (size_t k = 0; k < wr.contourX.size(); ++k)
                pts[k] = imgToScreen(ImVec2(wr.contourX[k] + 0.5f, wr.contourY[k] + 0.5f), p0, w, h);
            if (fillCol) dl->AddConvexPolyFilled(pts.data(), int(pts.size()), fillCol);
            dl->AddPolyline(pts.data(), int(pts.size()), lineCol, ImDrawFlags_Closed, 2.0f * scale_);
            const ImVec2 sc = imgToScreen(ImVec2(float(wr.seedX) + 0.5f, float(wr.seedY) + 0.5f), p0, w, h);
            const float arm = 4.5f * scale_;
            dl->AddLine(ImVec2(sc.x - arm, sc.y), ImVec2(sc.x + arm, sc.y), IM_COL32(255, 230, 60, 255), 1.5f * scale_);
            dl->AddLine(ImVec2(sc.x, sc.y - arm), ImVec2(sc.x, sc.y + arm), IM_COL32(255, 230, 60, 255), 1.5f * scale_);
            if (drawBounds) {
                double ux = 1, uy = 1;
                pdUm(ux, uy);
                auto drawRing = [&](double diaUm, ImU32 col) {
                    std::vector<ImVec2> ring(48);
                    for (int k = 0; k < 48; ++k) {
                        const double th = 2.0 * 3.14159265358979323846 * double(k) / 48.0;
                        const double rx = (0.5 * diaUm) / ux, ry = (0.5 * diaUm) / uy;
                        ring[size_t(k)] = imgToScreen(ImVec2(float(wr.seedX + rx * std::cos(th)) + 0.5f,
                                                             float(wr.seedY + ry * std::sin(th)) + 0.5f), p0, w, h);
                    }
                    dl->AddPolyline(ring.data(), int(ring.size()), col, ImDrawFlags_Closed, 1.0f * scale_);
                };
                drawRing(wandMinUm_, IM_COL32(255, 220, 80, 95));
                drawRing(wandMaxUm_, IM_COL32(255, 220, 80, 95));
            }
            dl->PopClipRect();
        };
        for (const auto& dr : wandDemoResults_) drawWandContour(dr, IM_COL32(80, 255, 160, 255), 0, false);
        if (addMode_ == 1 && wandHasCandidate_) drawWandContour(wandRes_, IM_COL32(60, 240, 255, 255), 0, true);
        if (rectMode && imageDown_ && imageDragged_ && !imageAlt_) {  // the box being dragged
            ImDrawList* dl = ImGui::GetWindowDrawList();
            dl->PushClipRect(p0, ImVec2(p0.x + w, p0.y + h), true);
            const ImVec2 a(std::min(imageStart_.x, m.x), std::min(imageStart_.y, m.y)), b(std::max(imageStart_.x, m.x), std::max(imageStart_.y, m.y));
            dl->AddRectFilled(a, b, IM_COL32(255, 220, 60, 40));
            dl->AddRect(a, b, IM_COL32(255, 220, 60, 255), 0, 0, 1.5f * scale_);
            dl->PopClipRect();
        }
        if (imgPoly && !imgPolyPts_.empty()) {
            ImDrawList* dl = ImGui::GetWindowDrawList();
            dl->PushClipRect(p0, ImVec2(p0.x + w, p0.y + h), true);
            std::vector<ImVec2> pts;
            for (const ImVec2& q : imgPolyPts_) pts.push_back(imgToScreen(q, p0, w, h));
            const ImU32 col = IM_COL32(255, 220, 60, 255);
            for (size_t k = 1; k < pts.size(); ++k) dl->AddLine(pts[k - 1], pts[k], col, 2 * scale_);
            if (hovered) dl->AddLine(pts.back(), m, IM_COL32(255, 220, 60, 150), 1.5f * scale_);  // to the mouse
            for (const ImVec2& q : pts) dl->AddCircleFilled(q, 3 * scale_, col);
            if (pts.size() >= 3) dl->AddCircle(pts.front(), 9 * scale_, IM_COL32(255, 220, 60, 160), 0, 1.5f * scale_);  // click here to close
            dl->PopClipRect();
        }
        if (hovered && !imageDown_) {
            const int r = map_[size_t(y) * pd_.W + x];
            const int jr = r < 0 ? junkAt(x, y) : -1;
            const char* help = addMode_ == 1 ? (gui::japaneseTooltips()
                                   ? "x %d, y %d%s%s\nMagic wand: 左クリックで輪郭候補を表示、Enter / Confirm で手動 ROI を追加、Esc / 右クリックで取り消し\n候補表示中: ホイールで最大直径、Shift + ホイールで最小直径を調整 (Ctrl + ホイール: 拡大 / 縮小)、左ドラッグ: 移動"
                                   : "x %d, y %d%s%s\nMagic wand: left-click to preview contour, Enter / Confirm to add manual ROI, Esc / right-click to cancel\nWith candidate: wheel adjusts Max diameter, Shift + wheel adjusts Min diameter (Ctrl + wheel: zoom), left-drag: pan")
                               : rectMode ? (gui::japaneseTooltips()
                                   ? "x %d, y %d%s%s\n四角: ドラッグで囲んだ ROI (中心が中) を選ぶ (Ctrl: 足す)、クリック: 1 つ選ぶ\nAlt + 左クリック: ROI を追加、ホイール: 拡大 / 縮小、中ボタンのドラッグ: 移動"
                                   : "x %d, y %d%s%s\nRect: drag a box to select the ROIs whose centres are inside (Ctrl: add); click: select one\nAlt + left-click: add ROI, wheel: zoom, middle-drag: pan")
                               : imgPoly ? (gui::japaneseTooltips()
                                   ? "x %d, y %d%s%s\n多角形: クリックで角を置く、最初の角 / ダブルクリック / 右クリック / Enter で閉じて選ぶ (Ctrl: 足す)\nEsc: やめる、Alt + 左クリック: ROI を追加、ホイール: 拡大 / 縮小、左ドラッグ: 移動"
                                   : "x %d, y %d%s%s\nPolygon: click to put a corner; its first corner, a double click, a right click or Enter closes it and selects (Ctrl: add)\nEsc: drop it, Alt + left-click: add ROI, wheel: zoom, left-drag: pan")
                               : gui::japaneseTooltips()
                                   ? "x %d, y %d%s%s\n左クリック: 選択 (Ctrl: 追加 / 解除、Shift: 一覧の順で範囲)\nAlt + 左クリック: ROI を追加、右クリック: cell / not cell を切り替え\nホイール: 拡大 / 縮小、左ドラッグ: 移動"
                                   : "x %d, y %d%s%s\nLeft-click: select (Ctrl: toggle, Shift: range in list)\nAlt + left-click: add ROI, right-click: toggle cell / not cell\nWheel: zoom, left-drag: pan";
            ImGui::SetTooltip(help,
                              x, y, r >= 0 ? fmt("  ROI %d  %s", r, sizeOf(pd_.stat[size_t(r)]).c_str()).c_str() : "",
                              jr >= 0 ? fmt("  Junk %d  %s", jr, sizeOf(pd_.junk.stat[size_t(jr)]).c_str()).c_str() : "");
        }
    }
    // How ROIs are selected on the image (Single / Rect / Polygon, under the image)
    enum { kSelSingle = 0, kSelRect = 1, kSelPolygon = 2 };
    int imgSel_ = kSelSingle;
    // The polygon on the image (; the scatter plot's on the image): its corners in image pixels
    std::vector<ImVec2> imgPolyPts_;
    // The ROIs shown (Cells / Not cells / All) whose centre pixel (+0.5, image pixels) satisfies `inside` selected, added
    // to the selection with Ctrl
    template <class F> void selectCentresInside(F&& inside) {
        std::vector<int> in;
        if (ImGui::GetIO().KeyCtrl) in.assign(select_.chosen.begin(), select_.chosen.end());
        for (int i = 0; i < int(pd_.stat.size()); ++i) {
            const double cx = pd_.stat[size_t(i)].med[1] + 0.5, cy = pd_.stat[size_t(i)].med[0] + 0.5;
            if (visible(i) && inside(cx, cy) && std::find(in.begin(), in.end(), i) == in.end()) in.push_back(i);
        }
        selectRois(in);
    }
    ImVec2 imgToScreen(const ImVec2& q, const ImVec2& p0, float w, float h) const {
        return ImVec2(p0.x + float((q.x / pd_.W - view_.x) * view_.zoom * w), p0.y + float((q.y / pd_.H - view_.y) * view_.zoom * h));
    }
    void imgPolyClick(const ImVec2& m, const ImVec2& p0, float w, float h, double px, double py) {
        if (imgPolyPts_.size() >= 3) {
            const ImVec2 first = imgToScreen(imgPolyPts_.front(), p0, w, h);
            if (std::hypot(m.x - first.x, m.y - first.y) < 9 * scale_) return imgPolyClose();
        }
        imgPolyPts_.push_back(ImVec2(float(px), float(py)));
    }
    // Closed: the ROIs whose centre pixel is inside (even-odd) selected, added to the selection with Ctrl
    void imgPolyClose() {
        if (imgPolyPts_.size() < 3) return imgPolyPts_.clear();
        const std::vector<ImVec2> poly = std::move(imgPolyPts_);
        imgPolyPts_.clear();
        selectCentresInside([&](double cx, double cy) {
            bool inside = false;
            for (size_t a = 0, b = poly.size() - 1; a < poly.size(); b = a++) {
                const ImVec2 &pa = poly[a], &pb = poly[b];
                if ((pa.y > cy) != (pb.y > cy) && cx < (pb.x - pa.x) * (cy - pa.y) / (pb.y - pa.y) + pa.x) inside = !inside;
            }
            return inside;
        });
    }
    // The junk ROI clicked: when it was taken out, and Restore.
    void junkLine() {
        if (!showJunk_ || junkSel_ < 0 || junkSel_ >= int(pd_.junk.stat.size())) return;
        const int64_t at = pd_.junk.removedAt[size_t(junkSel_)];
        char when[32] = "";
        if (at > 0) {
            const std::time_t t = std::time_t(at);
            std::tm tm = *std::localtime(&t);
            std::strftime(when, sizeof(when), "%m-%d %H:%M", &tm);
        }
        ImGui::TextColored(ImVec4(1.f, 0.6f, 0.2f, 1.f), "Junk %d", junkSel_);
        tip(fmt("Deleted ROI (removed %s, was %s)", when, pd_.junk.iscell[size_t(2 * junkSel_)] > 0.5 ? "cell" : "not a cell"),
            fmt("消した ROI (%s に消した、消したときは %s)", when, pd_.junk.iscell[size_t(2 * junkSel_)] > 0.5 ? "cell" : "not a cell"));
        ImGui::SameLine();
        ImGui::BeginDisabled(!labelsValid_ || job_.joinable());
        if (ImGui::SmallButton("Restore##junk") && !pastRunAsked()) {
            std::string err;
            const int back = int(pd_.stat.size());
            invalidateTraceDisplay();
            stopMeasures();
            if (!s2p::restoreJunk(pd_, {junkSel_}, err)) curErr_ = err;
            else {
                errorlog::write("neo2p-view", fmt("extraction: junk %d restored as ROI %d (%s)", junkSel_, back, pd_.dir.u8string().c_str()));
                junkSel_ = -1;
                selectRois({back});
            }
            dirty_ = true;
        }
        tip("Restore as ROI (appended at end with its previous cell / not a cell label)",
            "ROI に戻す (番号は最後に付く。消したときの cell / not a cell で)");
        ImGui::EndDisabled();
    }
    // The junk ROI at image pixel (x, y) when shown (the lowest number on top); -1 if none.
    int junkAt(int x, int y) const {
        if (!showJunk_ || junkMap_.size() != size_t(pd_.W) * pd_.H || x < 0 || y < 0 || x >= pd_.W || y >= pd_.H) return -1;
        return junkMap_[size_t(y) * pd_.W + size_t(x)];
    }
    void roiPanel() {
        using namespace s2p::curation;
        const float featureBottom = mdViewButton();
        junkLine();
        const int active = select_.active;
        if (active >= 0 && active < int(pd_.stat.size())) {
            ImGui::Text("ROI %d%s  %zu selected", active, pd_.stat[size_t(active)].manual ? " (manual)" : "", select_.chosen.size());
        } else {
            ImGui::Text("%zu selected", select_.chosen.size());
        }
        if (const auto backend = pd_.ops.find("cnn_backend"); backend != pd_.ops.end() && backend->is_string()) {
            // The feature-view button overlays the right side of the first two lines.
            ImGui::SetCursorPosY(std::max(ImGui::GetCursorPosY(), featureBottom + ImGui::GetStyle().ItemSpacing.y));
            const auto label = "neoSoma CNN (Beta)  " + backend->get_ref<const std::string&>();
            ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
            ImGui::TextWrapped("%s", label.c_str());
            ImGui::PopStyleColor();
            if (const auto reason = pd_.ops.find("cnn_fallback"); reason != pd_.ops.end() && reason->is_string())
                tip(reason->get_ref<const std::string&>());
            if (active >= 0 && active < int(pd_.stat.size()) && neo2p::core::finiteBits(pd_.stat[size_t(active)].cnnScore)) {
                gui::sameLineIfFits(ImGui::CalcTextSize("CNN score 0.000").x);
                ImGui::TextDisabled("CNN score %.3f", pd_.stat[size_t(active)].cnnScore);
                tip("Relative score used to rank candidates within this plane. It does not estimate a probability.",
                    "この面の候補を順位付けした相対スコアです。細胞である確率とは異なります。");
            }
        }
        const bool adding = !labelsValid_ || (job_.joinable() && jobKind_ == kAdd);
        ImGui::BeginDisabled(select_.chosen.empty() || adding);
        if (ImGui::Button("Cell (G)")) labelSelected(true);
        tip("Mark all selected ROIs as cell (G); saved immediately to iscell.npy", "選択した ROI 全部を細胞に (G)。iscell.npy にすぐ保存");
        ImGui::SameLine();
        if (ImGui::Button("Not a cell (B)")) labelSelected(false);
        tip("Mark all selected ROIs as not a cell (B)", "選択した ROI 全部を細胞でないものに (B)");
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::BeginDisabled(!labelsValid_ || select_.chosen.empty() || job_.joinable());
        if (ImGui::Button("Junk (X)")) removeSelected();
        ImGui::EndDisabled();
        tip("Delete all selected ROIs (detected or manually added; X / Delete). Removes them from all files and saves the original Run results in plane's detected\\ on first deletion.\n"
            "To merely mark as non-cell without deleting, use Not a cell (B).",
            "選択した ROI を全部消す (検出した ROI も、手で足した ROI も。X / Delete でも)。全部のファイルから除き、最初に消したときに\n"
            "Run の結果を plane のフォルダの detected\\ に残す。細胞でないことにするだけなら Not a cell (B)");
        typeControls();
        const auto planeClassifier = pd_.ops.find("classifier");
        if (planeClassifier != pd_.ops.end() && *planeClassifier == neo2p::kCnnClassifier) {
            ImGui::SetNextItemWidth(120 * scale_);
            ImGui::SliderFloat("##cnncut", &cnnCut_, 0.f, 1.f, "CNN Prob %.2f", ImGuiSliderFlags_AlwaysClamp);
            ImGui::SameLine();
            ImGui::BeginDisabled(!labelsValid_ || job_.joinable());
            if (ImGui::SmallButton(fmt("Apply CNN Prob >= %.2f##cnnreview", cnnCut_).c_str()) && !pastRunAsked()) {
                if (s2p::applyCnnClassifier(pd_, std::round(100.0 * cnnCut_) / 100, curErr_)) {
                    curErr_.clear();
                    rebuildRows();
                    dirty_ = true;
                }
            }
            ImGui::EndDisabled();
            tip(fmt("Save Cell labels for all CNN-scored ROIs in this plane, overwriting edits. "
                    "Leaves hand-drawn ROIs and Prob unchanged. Default cut %.2f. Scores are relative.", neo2p::cnn::cell_fit::threshold),
                fmt("この面で CNN の判定値がある ROI の Cell 判定を一括保存し、手で変更した判定も上書きします。"
                    "手描き ROI と Prob は保持します。初期閾値は %.2f です。スコアは相対値です。", neo2p::cnn::cell_fit::threshold));
        }
        const bool hasSomaScores = planeHasSomaScores();
        if (hasSomaScores) {
            ImGui::SetNextItemWidth(120 * scale_);
            ImGui::SliderFloat("##somacut", &somaCut_, 0.f, 1.f, "neoSoma %.2f", ImGuiSliderFlags_AlwaysClamp);
            ImGui::SameLine();
            ImGui::BeginDisabled(!labelsValid_ || job_.joinable());
            if (ImGui::SmallButton(fmt("Apply neoSoma >= %.2f##somareview", somaCut_).c_str()) && !pastRunAsked()) {
                if (s2p::applySomaScore(pd_, std::round(100.0 * somaCut_) / 100, curErr_)) {
                    curErr_.clear();
                    rebuildRows();
                    dirty_ = true;
                }
            }
            ImGui::EndDisabled();
            tip(fmt("Update all scored Cell labels in this plane, including any manual edits. Keeps the original Prob column. "
                    "The built-in neoSoma classifier uses %.2f. Scores represent relative evidence for a cell.", neo2p::somaScoreThreshold()),
                fmt("この面でスコアのある ROI の Cell 判定を一括更新し、手で変更した判定も上書きします。Prob 列は保持します。"
                    "組み込み neoSoma の閾値は %.2f です。スコアは相対値です。", neo2p::somaScoreThreshold()));
            if (active >= 0 && active < int(pd_.stat.size()) && neo2p::core::finiteBits(pd_.stat[size_t(active)].somaScore)) {
                ImGui::SameLine();
                ImGui::TextDisabled("Score %.3f", pd_.stat[size_t(active)].somaScore);
            }
        }
        ImGui::SetNextItemWidth(120 * scale_);
        ImGui::SliderFloat("##neoprobthreshold", &neoThreshold_, 0.f, 1.f, "NeoProb %.2f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::SameLine();
        const bool hasScores = std::any_of(pd_.stat.begin(), pd_.stat.end(), [](const auto& st) { return std::isfinite(st.neoProb); });
        ImGui::BeginDisabled(!labelsValid_ || job_.joinable() || !hasScores);
        if (ImGui::SmallButton(fmt("Apply NeoProb >= %.2f##neoprob", neoThreshold_).c_str()) && !pastRunAsked()) {
            std::string err;
            if (!s2p::applyNeoProb(pd_, neoThreshold_, err)) curErr_ = err;
            else {
                curErr_.clear();
                rebuildRows();
                dirty_ = true;
            }
        }
        ImGui::EndDisabled();
        tip(richClassifier_
                ? "NeoProb comes from the loaded 11-feature classifier. Apply updates the cell label of every scored ROI in this plane and preserves Prob."
                : "NeoProb is the zero-shot NeoScore, scaled to 0–1. Apply updates the cell label of every scored ROI in this plane and preserves Prob.",
            richClassifier_
                ? "NeoProb は読み込んだ 11 指標の分類器の出力。Apply でこの面の計算済み ROI のラベルを更新し、Prob は保持する。"
                : "NeoProb は NeoScore を 0〜1 にしたスコア。Apply でこの面の計算済み ROI のラベルを更新し、Prob は保持する。");
        // The scatter plot, in a floating window 
        if (ImGui::Checkbox("Show advanced features", &advanced_) && !advanced_ && color_ >= IM_ARRAYSIZE(colorColumns_) - 4)
            color_ = 0, dirty_ = true;
        tip("More columns in the table: MaxF (the 99th percentile of F), NeuCorr (r of F and Fneu), Asym ((p99 - p50) / (p50 - p1) of F - c Fneu),\n"
            "ImgCorr (r of the ROI's weights and the image around it), Overlap (the share of its pixels in other ROIs too).\n"
            "PeakZ (the 99th percentile of F - c Fneu over its median, in units of its fast noise) and F/Fneu (median F / median Fneu) are always shown.\n"
            "SpksZ and MaxFExZ are noise-normalized. VcorrRing and MaxPRing compare the ROI with its local background.",
            "表の列を増やす: MaxF (F の 99 パーセンタイル)、NeuCorr (F と Fneu の相関)、Asym (F - c Fneu の (p99 - p50) / (p50 - p1))、\n"
            "ImgCorr (ROI の重みとまわりの像の相関)、Overlap (ほかの ROI にも入っている画素の割合)。\n"
            "PeakZ (F - c Fneu の 99 パーセンタイルから中央値を引き、速い雑音で割ったもの) と F/Fneu (F の中央値 / Fneu の中央値) はいつも出る。\n"
            "SpksZ と MaxFExZ は雑音で正規化。VcorrRing と MaxPRing は ROI とその周囲を比較する。");
        if (hasSomaScores) {
            // Read the resolved polarity of this result independently of the settings for the next run.
            const auto used = pd_.ops.find("soma_polarity_used");
            if (used != pd_.ops.end() && used->is_string()) {
                ImGui::SameLine();
                ImGui::TextDisabled("neoSoma  %s", used->get_ref<const std::string&>().c_str());
                tip("Polarity used for this plane.", "この面の検出で実際に使われた極性です。");
            }
            if (active >= 0 && active < int(pd_.stat.size())) {
                const auto& st = pd_.stat[size_t(active)];
                if (neo2p::core::finiteBits(st.somaMotionR2)) {
                    ImGui::SameLine();
                    const bool flagged = st.somaMotionR2 >= .25;
                    ImGui::TextColored(flagged ? ImVec4(1.f, .65f, .21f, 1.f) : ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled),
                                       "Motion R2 %.2f%s", st.somaMotionR2, flagged ? "  Review" : "");
                    tip("Activity correlated with residual motion. A review hint only, with no effect on the Cell label.",
                        "残留運動と活動波形の関連を示します。確認の目安で、Cell 判定には影響しません。");
                }
            }
        }
        if (!sortByType_ && !columnVisible(sortColumn_, advanced_, hasSomaScores)) sortColumn_ = Id, sortAscending_ = true;
        for (int& cc : scatterCol_)
            if (!columnVisible(cc, advanced_, hasSomaScores)) {
                cc = &cc == &scatterCol_[0] ? int(Skew) : int(Snr);
                clearScatterRange();
                scatterView_.reset();
            }
        const auto columns = tableColumns(advanced_, hasSomaScores);
        const int nShown = int(columns.size());
        // The action above may have removed rows, or changed which pass the cell filter.
        rebuildRows();
        const ImGuiTableFlags flags = ImGuiTableFlags_ScrollY | ImGuiTableFlags_ScrollX | ImGuiTableFlags_RowBg |
                                      ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_SizingFixedFit |
                                      ImGuiTableFlags_Sortable | ImGuiTableFlags_Resizable;
        // Sorted by a measure (Prob ... Radius): its histogram below the table .
        const bool hist = !sortByType_ && sortColumn_ >= Prob && sortColumn_ < Scale;
        const float histH = hist ? std::min(170 * scale_, ImGui::GetContentRegionAvail().y * 0.45f) : 0.f;
        // Type follows Cell; its persisted user ID remains fixed as new measures are appended.
        // (a table of its own with the advanced columns: its columns differ)
        const auto widthFor = [&](int c) {
            if (c == Scale) return 60 * scale_;
            if (c >= MeanRingZ) return std::max(75 * scale_, ImGui::CalcTextSize(columnName(c)).x + 30 * scale_);
            return (c == Cell ? 48 : 75) * scale_;
        };
        float innerWidth = 90 * scale_ + (nShown + 1) * (2 * ImGui::GetStyle().CellPadding.x + scale_);
        for (int c : columns) innerWidth += widthFor(c);
        const char* tableName = !advanced_ ? "roitable" : hasSomaScores ? "roitableadv_soma" : "roitableadv";
        if (ImGui::BeginTable(tableName, nShown + 1, flags, ImVec2(0, hist ? -histH : 0.f), innerWidth)) {
            ImGui::TableSetupScrollFreeze(2, 1);
            for (int c : columns) {
                const ImGuiTableColumnFlags columnFlags = c == Id ? ImGuiTableColumnFlags_DefaultSort : 0;
                ImGui::TableSetupColumn(columnName(c), columnFlags, widthFor(c), ImGuiID(columnTableId(c)));
                if (c == Cell) ImGui::TableSetupColumn("Type", 0, 90 * scale_, ImGuiID(kTypeColumn));
            }
            ImGui::TableNextRow(ImGuiTableRowFlags_Headers);
            for (int c : columns) {
                ImGui::TableNextColumn();ImGui::TableHeader(columnName(c));
                if (*columnTip(c,false)) measureTip(c);
                else tip("Click header to sort ascending / descending. Missing values sort last; ties break by ROI #. 'M' indicates manual ROIs.",
                         "見出しをクリックして昇順 / 降順。値がないものは最後。同値は ROI 番号順。M は手動 ROI");
                if (c == Cell) {ImGui::TableNextColumn();ImGui::TableHeader("Type");}
            }
            if (ImGuiTableSortSpecs* specs = ImGui::TableGetSortSpecs()) {
                if (specs->SpecsCount > 0) {
                    sortByType_ = specs->Specs[0].ColumnUserID == ImGuiID(kTypeColumn);
                    if (!sortByType_) sortColumn_ = Column(columnFromTableId(int(specs->Specs[0].ColumnUserID)));
                    sortAscending_ = specs->Specs[0].SortDirection != ImGuiSortDirection_Descending;
                    rebuildRows();
                }
                specs->SpecsDirty = false;
            }
            if (curationKeys_) {
                const int step = ImGui::IsKeyPressed(ImGuiKey_UpArrow) ? -1 : ImGui::IsKeyPressed(ImGuiKey_DownArrow) ? 1 : 0;
                const bool shift = ImGui::GetIO().KeyShift;
                if (step && select_.move(rows_, step, shift)) {
                    scrollTo_ = select_.active;
                    dirty_ = true;
                    if (!shift) zoomToRoi(select_.active);
                }
            }
            const auto target = std::find(rows_.begin(), rows_.end(), scrollTo_);
            ImGuiListClipper clip;
            clip.Begin(int(rows_.size()));
            if (target != rows_.end()) clip.IncludeItemByIndex(int(target - rows_.begin()));
            while (clip.Step())
                for (int r = clip.DisplayStart; r < clip.DisplayEnd; ++r) {
                    const int i = rows_[size_t(r)];
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    if (ImGui::Selectable(fmt("%d%s##r%d", i, pd_.stat[size_t(i)].manual ? " M" : "", i).c_str(), select_.has(i),
                                          ImGuiSelectableFlags_SpanAllColumns | ImGuiSelectableFlags_AllowOverlap)) {
                        const bool single = !ImGui::GetIO().KeyCtrl && !ImGui::GetIO().KeyShift;
                        pick(i);
                        if (single) zoomToRoi(i);  // one row clicked: the image around that ROI 
                    }
                    if (i == scrollTo_) ImGui::SetScrollHereY();
                    ImGui::TableNextColumn();
                    bool c = isCell(i);
                    ImGui::BeginDisabled(adding);
                    if (ImGui::Checkbox(fmt("##c%d", i).c_str(), &c)) setCell(i, c);
                    ImGui::EndDisabled();
                    ImGui::TableNextColumn();
                    const std::string& ty = pd_.stat[size_t(i)].type;
                    ImGui::TextUnformatted(ty.empty() ? "-" : ty.c_str());
                    for (int col : columns) {
                        if (col < Prob) continue;
                        ImGui::TableNextColumn();
                        const double v = value(pd_.stat, pd_.iscell, i, Column(col));
                        if (!std::isfinite(v)) ImGui::TextUnformatted("-");
                        else if (col == Scale) ImGui::Text(v == 0 ? "%d%%" : "%+d%%", int(v));
                        else if (col == Npix) ImGui::Text("%.0f", v);
                        else ImGui::Text("%.3g", v);
                    }
                }
            scrollTo_ = -1;
            ImGui::EndTable();
        }
        if (hist && sortColumn_ != Scale) histogram();
        // The scatter plot in a floating window of its own: moved and resized freely over this one,
        // always over it (a click on this one does not cover it), folded with its arrow, closed with its x (or the checkbox)
        if (scatterOn_) scatterWindow();
    }
    void scatterWindow() {
        const ImGuiViewport* vp = ImGui::GetMainViewport();
        const float traceWidth = 560 * scale_;  // the ROI traces' pane at the right of the plot
        const ImVec2 minSize(std::min(320 * scale_, vp->WorkSize.x), std::min(240 * scale_, vp->WorkSize.y));
        const auto inside = [&](ImVec2 pos, ImVec2 size) {
            return ImVec2(std::clamp(pos.x, vp->WorkPos.x, vp->WorkPos.x + std::max(0.f, vp->WorkSize.x - size.x)),
                          std::clamp(pos.y, vp->WorkPos.y, vp->WorkPos.y + std::max(0.f, vp->WorkSize.y - size.y)));
        };
        ImGui::SetNextWindowSizeConstraints(minSize, vp->WorkSize);
        if (scatterFirst_) {
            const float base = std::clamp(560 * scale_, minSize.y, std::max(minSize.y, vp->WorkSize.y * 0.8f));
            const float baseW = std::clamp(720 * scale_, minSize.x, std::max(minSize.x, vp->WorkSize.x * 0.8f));
            scatterExtraHeight_ = scatterTraces_ ? std::clamp(vp->WorkSize.x - baseW, 0.f, traceWidth) : 0;  // (extra width)
            const ImVec2 size(baseW + scatterExtraHeight_, base);
            ImGui::SetNextWindowSize(size);
            ImGui::SetNextWindowPos(inside(ImVec2(vp->WorkPos.x + vp->WorkSize.x * 0.2f, vp->WorkPos.y + vp->WorkSize.y * 0.15f), size));
            scatterFirst_ = false;
        }
        const bool workChanged = scatterWorkSize_.x != vp->WorkSize.x || scatterWorkSize_.y != vp->WorkSize.y;
        if (scatterResize_ || (workChanged && scatterSize_.x > 0)) {
            const ImVec2 size(std::clamp(scatterSize_.x, minSize.x, vp->WorkSize.x), std::clamp(scatterSize_.y, minSize.y, vp->WorkSize.y));
            ImGui::SetNextWindowSize(size);
            ImGui::SetNextWindowPos(inside(scatterPos_, size));
            scatterResize_ = false;
        }
        scatterWorkSize_ = vp->WorkSize;
        ImGui::SetNextWindowBgAlpha(scatterBg_);
        const bool open = ImGui::Begin("Multi-D feature view##scatterwin", &scatterOn_, ImGuiWindowFlags_NoSavedSettings);
        scatterSize_ = ImGui::GetCurrentWindow()->SizeFull;  // retain the expanded size even when folded
        scatterPos_ = ImGui::GetWindowPos();
        if (open) {
            if (ImGui::Checkbox("ROI-trace view", &scatterTraces_)) {
                // The traces at the right of the plot (easier than below): the window wider by them.
                if (scatterTraces_) {
                    scatterExtraHeight_ = std::clamp(vp->WorkSize.x - scatterSize_.x, 0.f, traceWidth);
                    scatterSize_.x += scatterExtraHeight_;
                } else {
                    scatterSize_.x = std::max(minSize.x, scatterSize_.x - scatterExtraHeight_);
                }
                scatterResize_ = true;
            }
            tip("Show the selected ROI traces at the right of the scatter plot", "散布図の右に選択した ROI の時系列を表示する");
            std::vector<int> range;
            const float availW = ImGui::GetContentRegionAvail().x;
            // Both panes grow when the window is made wider.
            const float plotWidth = scatterTraces_ ? std::max(1.f, availW * 0.5f - ImGui::GetStyle().ItemSpacing.x) : 0.f;
            const ImGuiWindowFlags plotFlags = (scatterTraces_ ? plotWidth : availW) < 480 * scale_ ? ImGuiWindowFlags_HorizontalScrollbar : 0;
            if (ImGui::BeginChild("##featureplot", ImVec2(plotWidth, 0), 0, plotFlags)) scatterPlot(range);
            ImGui::EndChild();
            if (scatterTraces_) {
                ImGui::SameLine();
                if (ImGui::BeginChild("##selectedtraces", ImVec2(0, 0), ImGuiChildFlags_Borders)) scatterTracePanel();
                ImGui::EndChild();
            }
            const bool pendingRange = !scatterRangeSelected_ && (scatterRange_ || polyClosed_);
            keys(ImGui::IsWindowFocused(ImGuiFocusedFlags_ChildWindows), pendingRange ? &range : nullptr);
        }
        ImGui::End();
    }
    struct TracePlotOptions {
        bool haveFs = false, available = false;
        int signal = scatter_trace::Corrected, baselineMode = scatter_trace::Unchanged, filter = scatter_trace::None;
        float c = 0.7f;
        double rate = 1, widthFrames = 0;
        neo2p::ExtractOptions baseline;
        scatter_trace::Extra extra;  // the percentile F0 and the median before the filter
        std::vector<int> members;
        std::string label, axisLabel;
    };
    using DisplayedTrace = scatter_trace::DisplayedTrace;
    void invalidateTraceDisplay() {
        traceCache_.invalidate();
    }
    bool hasTrace(const std::vector<float>& v) const {
        return pd_.T > 1 && v.size() / size_t(pd_.T) >= pd_.stat.size();
    }
    // The two panels share their processing choices, controls, signal computation and descriptions.
    TracePlotOptions traceDisplayControls() {
        TracePlotOptions opts;
        const auto extract = pd_.ops.find("extract");
        const auto parameter = [&](const char* key, double fallback) {
            const auto read = [&](const nlohmann::json& ops, double def) {
                const auto i = ops.find(key);
                if (i == ops.end() || !i->is_number()) return def;
                const double v = i->get<double>();
                return finiteBits(v) ? v : def;
            };
            const double legacy = read(pd_.ops, fallback);
            return extract != pd_.ops.end() && extract->is_object() ? read(*extract, legacy) : legacy;
        };
        const bool haveFs = finiteBits(pd_.fs) && pd_.fs > 0;
        const double rate = haveFs ? pd_.fs : 1;
        const float savedC = float(parameter("neucoeff", 0.7));
        const float opsC = finiteBits(savedC) ? savedC : 0.7f;
        bool changed = false;
        const auto sameLineIfRoom = [&](float width) {
            const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
            if (right - ImGui::GetItemRectMax().x >= width * scale_) ImGui::SameLine();
        };
        const char* signals[] = {"F - c Fneu", "F", "Fneu", "spks", "F and c Fneu"};
        const char* baselines[] = {"None", "Subtract maximin", "ΔF/F (maximin)", "Subtract percentile", "ΔF/F (percentile)"};
        const char* filters[] = {"None", "Moving average", "Moving median", "Gaussian"};
        ImGui::SetNextItemWidth(135 * scale_);
        changed |= ImGui::Combo("Signal", &displayTraceSignal_, signals, IM_ARRAYSIZE(signals));
        tip("Display only: corrected fluorescence, raw fluorescence, neuropil, saved spikes, or comparison of F and c Fneu. Shared by both ROI-trace panels; does not change extraction files.",
            "表示専用: 補正蛍光、蛍光 F、ニューロピル、保存済み spks、または F と c Fneu の比較。2つの ROI trace に共通。抽出ファイルは変更しない");
        sameLineIfRoom(220);
        ImGui::SetNextItemWidth(150 * scale_);
        const bool spikes = displayTraceSignal_ == scatter_trace::Spks;
        int baselineMode = spikes ? scatter_trace::Unchanged : displayTraceBaseline_;
        ImGui::BeginDisabled(spikes);
        if (ImGui::Combo("Baseline", &baselineMode, baselines, IM_ARRAYSIZE(baselines))) displayTraceBaseline_ = baselineMode, changed = true;
        ImGui::EndDisabled();
        tip("None: leave signal as is. Subtract: X - F0. ΔF/F: (X - F0) / F0, undefined when F0 <= 0. Maximin uses the saved extraction window and Gaussian sigma; percentile is a running percentile over the window set beside it (0: the whole trace), as the post-process window. Each is computed within each recording member. Not applied to extracted spikes.",
            "None: そのまま。Subtract: X − F0。ΔF/F: (X − F0) / F0 (F0 が非正なら空白)。maximin は抽出時の窓幅と Gaussian σ、percentile は横で決める窓 (0: トレース全体) での移動パーセンタイル (post-process の窓と同じ)。どれも結合記録の各メンバー内で計算する。spks には適用しない");
        if (scatter_trace::isPercentile(baselineMode)) {
            sameLineIfRoom(170);
            ImGui::SetNextItemWidth(60 * scale_);
            double pctIn = displayTracePct_;
            if (ImGui::InputDouble("Pct [%]", &pctIn, 0, 0, "%.3g") && finiteBits(pctIn)) displayTracePct_ = std::clamp(pctIn, 0.0, 100.0), changed = true;
            tip("The percentile taken as F0 [%] (20: about the quiet level of a cell that fires sparsely)", "F0 にするパーセンタイル [%] (20: まばらに発火する細胞の静かなときの高さくらい)");
            ImGui::SameLine();
            ImGui::SetNextItemWidth(70 * scale_);
            double& pw = haveFs ? displayTracePctWindowS_ : displayTracePctWindowFrames_;
            double pwIn = pw;
            if (ImGui::InputDouble(haveFs ? "Window [s]##pct" : "Window [frames]##pct", &pwIn, 0, 0, "%.3g") && finiteBits(pwIn)) pw = std::max(0.0, pwIn), changed = true;
            tip("The centred window the percentile is taken over (0: the whole trace, one F0)", "パーセンタイルを取る中心付きの窓 (0: トレース全体で 1 つの F0)");
        }
        sameLineIfRoom(195);
        ImGui::SetNextItemWidth(135 * scale_);
        changed |= ImGui::Combo("Filter", &displayTraceFilter_, filters, IM_ARRAYSIZE(filters));
        tip("Centred temporal filter applied after baseline processing, within each recording member. No filter by default. Long calculations run in the background.",
            "baseline 処理後の中心付き時間フィルター。結合記録の各メンバー内で計算する。既定はなし。長い計算はバックグラウンドで行う");
        const bool corrected = displayTraceSignal_ == scatter_trace::Corrected || displayTraceSignal_ == scatter_trace::Pair;
        ImGui::BeginDisabled(!corrected);
        if (ImGui::Checkbox("Use ops c", &displayTraceUseOpsC_)) {
            if (!displayTraceUseOpsC_) displayTraceC_ = opsC;
            changed = true;
        }
        tip("Use this plane's saved extraction neucoeff. Uncheck to choose a display-only coefficient.",
            "この面の抽出時の neucoeff を使う。オフにすると表示専用の係数を選べる");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(75 * scale_);
        float c = displayTraceUseOpsC_ ? opsC : displayTraceC_;
        ImGui::BeginDisabled(displayTraceUseOpsC_);
        if (ImGui::InputFloat("c", &c, 0, 0, "%.3f") && finiteBits(c)) displayTraceC_ = c, changed = true;
        tip("Display-only neuropil coefficient c (used for corrected fluorescence or F and c Fneu)",
            "表示専用のニューロピル係数 c (補正蛍光、または F と c Fneu の比較に使用)");
        ImGui::EndDisabled();
        ImGui::EndDisabled();
        c = displayTraceUseOpsC_ ? opsC : displayTraceC_;
        double& width = haveFs ? displayTraceWidthSeconds_ : displayTraceWidthFrames_;
        const double maxWidth = scatter_trace::kMaxFilterFrames / rate;
        ImGui::BeginDisabled(displayTraceFilter_ == scatter_trace::None);
        sameLineIfRoom(185);
        ImGui::SetNextItemWidth(80 * scale_);
        double inputWidth = std::min(width, maxWidth);
        if (ImGui::InputDouble(haveFs ? "Width [s]" : "Width [frames]", &inputWidth, 0, 0, "%.3g") && finiteBits(inputWidth)) {
            width = std::clamp(inputWidth, 0.0, maxWidth);
            changed = true;
        }
        ImGui::EndDisabled();
        tip("Moving average/median: centred full window (odd frame count). Gaussian: sigma. Width up to 1000 frames; use the available finite samples at edges, missing centres stay gaps.",
            "移動平均・移動中央値は中心付きの窓幅 (奇数フレーム)、Gaussian は σ。最大 1000 フレーム。端では有効サンプルだけを使い、欠測位置は空白のまま");
        if (changed) invalidateTraceDisplay();
        opts.baseline.fs = rate;
        opts.baseline.winBaseline = parameter("win_baseline", opts.baseline.winBaseline);
        opts.baseline.sigBaseline = parameter("sig_baseline", opts.baseline.sigBaseline);
        if (opts.baseline.winBaseline < 0) opts.baseline.winBaseline = 60;
        if (opts.baseline.sigBaseline < 0) opts.baseline.sigBaseline = 10;
        const double effectiveWidth = std::min(width, maxWidth);
        opts.haveFs = haveFs, opts.rate = rate, opts.c = c, opts.signal = displayTraceSignal_, opts.baselineMode = baselineMode,
        opts.filter = displayTraceFilter_, opts.widthFrames = effectiveWidth * rate;
        opts.members = scatter_trace::memberLengths(pd_.ops, pd_.T);
        opts.extra.pct = displayTracePct_;
        opts.extra.windowFrames = haveFs ? displayTracePctWindowS_ * rate : displayTracePctWindowFrames_;
        std::string label = signals[opts.signal];
        if (opts.signal == scatter_trace::Corrected) label = fmt("F - %.3g Fneu", c);
        if (opts.signal == scatter_trace::Pair) label = fmt("F, %.3g x Fneu", c);
        opts.axisLabel = scatter_trace::isDff(opts.baselineMode) ? "ΔF/F" : opts.baselineMode != scatter_trace::Unchanged ? "X - F0" : label;
        if (scatter_trace::isPercentile(opts.baselineMode)) label += fmt(" | %s (percentile %.3g%%, %s)",
            scatter_trace::isDff(opts.baselineMode) ? "ΔF/F" : "X - F0", opts.extra.pct,
            opts.extra.windowFrames > 0 ? fmt("window %.3g %s", haveFs ? displayTracePctWindowS_ : displayTracePctWindowFrames_, haveFs ? "s" : "frames").c_str() : "whole trace");
        else if (opts.baselineMode != scatter_trace::Unchanged) label += fmt(" | %s (maximin %.3g %s, sigma %.3g frames)",
            scatter_trace::isDff(opts.baselineMode) ? "ΔF/F" : "X - F0", opts.baseline.winBaseline, haveFs ? "s" : "frames", opts.baseline.sigBaseline);
        else label += " | No baseline";
        if (opts.filter != scatter_trace::None) label += fmt(" | %s %.3g %s%s", filters[opts.filter], effectiveWidth,
            haveFs ? "s" : "frames", opts.filter == scatter_trace::Gaussian ? " sigma" : "");
        else label += " | No filter";
        label += haveFs ? " | Time [s]" : " | Frame";
        const bool processing = opts.baselineMode != scatter_trace::Unchanged || opts.filter != scatter_trace::None;
        if (opts.members.size() > 1) label += fmt(" | %zu members (processed separately)", opts.members.size());
        else if (opts.members.empty() && processing) label += " | Invalid frames_per_file: processing unavailable";
        opts.label = label;
        ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
        ImGui::TextWrapped("%s", label.c_str());
        ImGui::PopStyleColor();
        if (opts.baselineMode != scatter_trace::Unchanged && !scatter_trace::isPercentile(opts.baselineMode))
            tip("Maximin baseline of the selected signal, using the saved extraction window and sigma. For F and c Fneu, baseline is estimated separately for each curve. Unknown fs: the baseline window is counted in frames.",
                "選択した信号の maximin ベースライン (抽出時の窓幅と σ)。F と c Fneu の比較ではそれぞれの曲線に適用。fs 不明時は窓幅をフレームとして扱う");
        opts.available = corrected ? hasTrace(pd_.F) && hasTrace(pd_.Fneu) : opts.signal == scatter_trace::F ? hasTrace(pd_.F) :
                         opts.signal == scatter_trace::Fneu ? hasTrace(pd_.Fneu) : hasTrace(pd_.spks);
        if (processing && opts.members.empty()) opts.available = false;
        return opts;
    }
    const DisplayedTrace* displayedTrace(int roi, const TracePlotOptions& opts) {
        if (const auto* ready = traceCache_.get(roi)) return ready;
        if (traceCache_.failed(roi)) return nullptr;
        const size_t offset = size_t(roi) * size_t(pd_.T);
        const auto ptr = [&](const auto& v) { return hasTrace(v) ? v.data() + offset : nullptr; };
        const auto compute = [opts, n = pd_.T](const float* f, const float* neu, const float* spks, const std::atomic<bool>* cancel) {
            const auto make = [&](int signal) {
                return scatter_trace::make(f, neu, spks, n, signal, opts.c, opts.baseline, opts.baselineMode, opts.filter,
                                           opts.widthFrames, opts.members, cancel, opts.extra);
            };
            DisplayedTrace tr;
            if (opts.signal == scatter_trace::Pair) tr.y = make(scatter_trace::F), tr.comparison = make(scatter_trace::ScaledFneu);
            else tr.y = make(opts.signal);
            if (tr.y.size() != size_t(n) || (opts.signal == scatter_trace::Pair && tr.comparison.size() != size_t(n))) return DisplayedTrace{};
            return tr;
        };
        // Raw/no-filter is a single linear pass. Time processing is never done in the drawing thread.
        if (opts.baselineMode == scatter_trace::Unchanged && opts.filter == scatter_trace::None)
            return traceCache_.put(roi, compute(ptr(pd_.F), ptr(pd_.Fneu), ptr(pd_.spks), nullptr));
        if (!traceCache_.idle()) return nullptr;
        const auto copy = [&](const std::vector<float>& v) {
            const auto* p = ptr(v);
            return p ? std::vector<float>(p, p + pd_.T) : std::vector<float>{};
        };
        const bool pair = opts.signal == scatter_trace::Pair, corrected = opts.signal == scatter_trace::Corrected;
        traceCache_.launch(roi, [compute,
                                f = pair || corrected || opts.signal == scatter_trace::F ? copy(pd_.F) : std::vector<float>{},
                                neu = pair || corrected || opts.signal == scatter_trace::Fneu ? copy(pd_.Fneu) : std::vector<float>{},
                                spks = opts.signal == scatter_trace::Spks ? copy(pd_.spks) : std::vector<float>{}](const std::atomic<bool>& cancel) {
            return compute(f.empty() ? nullptr : f.data(), neu.empty() ? nullptr : neu.data(), spks.empty() ? nullptr : spks.data(), &cancel);
        });
        return nullptr;
    }
    void scatterTracePanel() {
        ImGui::Text("%zu selected ROIs", select_.chosen.size());
        ImGui::Checkbox("ROI image", &scatterTraceImage_);
        tip("Show the mean image around each selected ROI", "選択した各 ROI の周辺の平均像を表示する");
        ImGui::SameLine();
        ImGui::BeginDisabled(!scatterTraceImage_);
        ImGui::Checkbox("ROI outline", &scatterTraceOutline_);
        ImGui::EndDisabled();
        tip("Overlay the ROI outline (teal: cell, magenta: not a cell)", "ROI の輪郭を重ねる (青緑: Cell、マゼンタ: Not a cell)");
        const TracePlotOptions opts = traceDisplayControls();
        const bool haveTraces = opts.available;
        if (select_.chosen.empty()) return;
        if (!haveTraces) ImGui::TextDisabled("Selected signal unavailable");
        std::vector<int> selected;
        for (int roi : select_.chosen)
            if (roi >= 0 && roi < int(pd_.stat.size())) selected.push_back(roi);
        const float height = 92 * scale_;
        const float imageWidth = std::max(1.f, std::min(height, ImGui::GetContentRegionAvail().x * 0.4f));
        if (scatterTraceImage_ && !scatterMeanTex_.srv && pd_.W > 0 && pd_.H > 0 && pd_.meanImg.size() == size_t(pd_.W) * pd_.H) {
            std::vector<uint32_t> pixels;
            grayscale(pd_.meanImg, pixels, pd_.meanImg.size(), 0.01, 0.995, 1.f);
            scatterMeanTex_.upload(pixels, pd_.W, pd_.H);
        }
        const bool canLabel = labelsValid_ && (!job_.joinable() || jobKind_ == kSize);
        ImGuiListClipper clip;
        clip.Begin(int(selected.size()));
        int exclude = -1;
        while (clip.Step()) {
            for (int row = clip.DisplayStart; row < clip.DisplayEnd; ++row) {
                const int roi = selected[size_t(row)];
                ImGui::PushID(roi);
                ImGui::Text("ROI %d", roi);
                ImGui::SameLine();
                ImGui::BeginDisabled(!canLabel);
                if (ImGui::RadioButton("Cell", isCell(roi))) setCell(roi, true);
                ImGui::SameLine();
                if (ImGui::RadioButton("Not a cell", !isCell(roi))) setCell(roi, false);
                ImGui::EndDisabled();
                const float buttonWidth = ImGui::CalcTextSize("X").x + 2 * ImGui::GetStyle().FramePadding.x;
                ImGui::SameLine(ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x - buttonWidth);
                if (ImGui::SmallButton("X")) exclude = roi;
                tip("Remove this ROI from the selection", "この ROI を選択から外す");
                const ImVec4 color = isCell(roi) ? kCellColor : kNotCellColor;
                if (scatterTraceImage_) {
                    scatterRoiImage(pd_.stat[size_t(roi)], ImVec2(imageWidth, height), color, !isCell(roi));
                    if (haveTraces) ImGui::SameLine();
                }
                if (haveTraces) {
                    const DisplayedTrace* data = displayedTrace(roi, opts);
                    if (!data) {
                        ImGui::BeginDisabled();
                        ImGui::Button(traceCache_.failed(roi) ? "Trace unavailable" : "Processing trace...", ImVec2(-1, height));
                        ImGui::EndDisabled();
                        ImGui::PopID();
                        continue;
                    }
                    struct Trace { const float* y; double step; };
                    Trace trace{data->y.data(), 1.0 / opts.rate};
                    const bool pair = !data->comparison.empty();
                    const ImPlotFlags flags = (pair ? ImPlotFlags_NoTitle | ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect : ImPlotFlags_CanvasOnly) | ImPlotFlags_NoInputs;
                    if (ImPlot::BeginPlot("##roi", ImVec2(-1, height), flags)) {
                        ImPlot::SetupAxes(nullptr, nullptr, ImPlotAxisFlags_AutoFit | ImPlotAxisFlags_NoGridLines,
                                          ImPlotAxisFlags_AutoFit | ImPlotAxisFlags_NoGridLines);
                        ImPlotSpec spec;
                        spec.LineColor = color;
                        const auto point = [](int t, void* data) {
                            const auto& tr = *static_cast<Trace*>(data);
                            return ImPlotPoint(t * tr.step, tr.y[t]);
                        };
                        ImPlot::PlotLineG(pair ? "F" : "##signal", point, &trace, pd_.T, spec);
                        if (pair) {
                            Trace neu{data->comparison.data(), trace.step};
                            spec.LineColor = ImVec4(1.f, 0.68f, 0.22f, 1.f);
                            ImPlot::PlotLineG(fmt("%.3g x Fneu", opts.c).c_str(), point, &neu, pd_.T, spec);
                        }
                        ImPlot::EndPlot();
                    }
                }
                ImGui::PopID();
            }
        }
        if (exclude >= 0) {
            select_.chosen.erase(exclude);
            if (scatterRange_ || polyClosed_) scatterRangeSelected_ = true;
            const int first = select_.chosen.empty() ? -1 : *select_.chosen.begin();
            if (select_.active == exclude) select_.active = scrollTo_ = first;
            if (select_.anchor == exclude) select_.anchor = first;
            dirty_ = true;
        }
    }
    void scatterRoiImage(const s2p::RoiStat& stat, ImVec2 slot, const ImVec4& color, bool halo) {
        const DisplayPixels roi(stat, pd_.W, pd_.H);
        const ImVec2 pos = ImGui::GetCursorScreenPos();
        ImGui::Dummy(slot);
        if (!scatterMeanTex_.srv || roi.xpix.empty() || roi.ypix.size() != roi.xpix.size()) return;
        const int W = pd_.W, H = pd_.H;
        int x0 = W, x1 = -1, y0 = H, y1 = -1;
        for (size_t k = 0; k < roi.xpix.size(); ++k) {
            const int x = roi.xpix[k], y = roi.ypix[k];
            if (x < 0 || x >= W || y < 0 || y >= H) continue;
            x0 = std::min(x0, x), x1 = std::max(x1, x), y0 = std::min(y0, y), y1 = std::max(y1, y);
        }
        if (x0 > x1) return;
        double ux = 1, uy = 1;
        pdUm(ux, uy);
        if (!(ux > 0) || !std::isfinite(ux) || !(uy > 0) || !std::isfinite(uy)) ux = uy = 1;
        const int roiW = x1 - x0 + 1, roiH = y1 - y0 + 1;
        const double span = std::max({40.0, 4.0 * roiW * ux, 4.0 * roiH * uy});
        const int cropW = int(std::ceil(std::clamp(span / ux, double(roiW), double(W))));
        const int cropH = int(std::ceil(std::clamp(span / uy, double(roiH), double(H))));
        const int left = std::clamp(x0 - (cropW - roiW) / 2, 0, W - cropW);
        const int top = std::clamp(y0 - (cropH - roiH) / 2, 0, H - cropH);
        const double scale = std::min(slot.x / (cropW * ux), slot.y / (cropH * uy));
        const float dx = float(scale * ux), dy = float(scale * uy);
        const ImVec2 lo(pos.x + (slot.x - dx * cropW) * 0.5f, pos.y + (slot.y - dy * cropH) * 0.5f);
        const ImVec2 hi(lo.x + dx * cropW, lo.y + dy * cropH);
        ImDrawList* draw = ImGui::GetWindowDrawList();
        draw->AddImage(ImTextureID(scatterMeanTex_.srv), lo, hi, ImVec2(float(left) / W, float(top) / H),
                       ImVec2(float(left + cropW) / W, float(top + cropH) / H));
        if (!scatterTraceOutline_) return;
        const size_t stride = size_t(roiW) + 2;
        std::vector<uint8_t> mask(stride * (size_t(roiH) + 2), 0);
        const auto offset = [&](int x, int y) { return size_t(y - y0 + 1) * stride + size_t(x - x0 + 1); };
        for (size_t k = 0; k < roi.xpix.size(); ++k) {
            const int x = roi.xpix[k], y = roi.ypix[k];
            if (x >= x0 && x <= x1 && y >= y0 && y <= y1) mask[offset(x, y)] = 1;
        }
        const ImU32 outline = ImGui::ColorConvertFloat4ToU32(color);
        // The colored contour remains readable on bright mean images, with a dark edge behind it.
        draw->PushClipRect(lo, hi, true);
        for (int pass = halo ? 0 : 1; pass < 2; ++pass)
            for (size_t k = 0; k < roi.xpix.size(); ++k) {
                const int x = roi.xpix[k], y = roi.ypix[k];
                if (x < x0 || x > x1 || y < y0 || y > y1) continue;
                const size_t p = offset(x, y);
                if (mask[p - 1] && mask[p + 1] && mask[p - stride] && mask[p + stride]) continue;
                const ImVec2 a(lo.x + (x - left) * dx, lo.y + (y - top) * dy);
                const float pad = pass == 0 ? std::max(1.f, scale_) : 0.f;
                draw->AddRectFilled(ImVec2(a.x - pad, a.y - pad), ImVec2(a.x + dx + pad, a.y + dy + pad),
                                    pass == 0 ? IM_COL32(26, 17, 23, 255) : outline);
            }
        draw->PopClipRect();
    }
    // The one discriminant of Cell / Not a cell of the measures Z (Z[measure][ROI]): each ROI's score w . z with
    // Sw w = mean(cells) - mean(not cells) (Sw the pooled within-class covariance, a small ridge on its diagonal), as a
    // z score, cells the larger. dprime: the two means' distance over the pooled SD; wrong: the ROIs on the other side of
    // the midpoint of the two means. False: fewer than 3 of a class, no measures, or no direction.
    bool ldaScores(const std::vector<std::vector<double>>& Z, std::vector<double>& out, double& dprime, int& wrong) const {
        const int n = int(pd_.stat.size()), D = int(Z.size());
        int n1 = 0;
        for (int i = 0; i < n; ++i) n1 += isCell(i);
        const int n0 = n - n1;
        if (D == 0 || n1 < 3 || n0 < 3) return false;
        std::vector<double> mu(size_t(D) * 2, 0.0);
        for (int a = 0; a < D; ++a) {
            for (int i = 0; i < n; ++i) mu[size_t(a) * 2 + (isCell(i) ? 1 : 0)] += Z[size_t(a)][size_t(i)];
            mu[size_t(a) * 2] /= n0, mu[size_t(a) * 2 + 1] /= n1;
        }
        std::vector<double> Sw(size_t(D) * D, 0.0), dw(static_cast<size_t>(D));
        for (int i = 0; i < n; ++i) {
            const int cls = isCell(i) ? 1 : 0;
            for (int a = 0; a < D; ++a) dw[size_t(a)] = Z[size_t(a)][size_t(i)] - mu[size_t(a) * 2 + cls];
            for (int a = 0; a < D; ++a)
                for (int b = a; b < D; ++b) Sw[size_t(a) * D + b] += dw[size_t(a)] * dw[size_t(b)];
        }
        double tr = 0;
        for (int a = 0; a < D; ++a) {
            for (int b = a; b < D; ++b) Sw[size_t(b) * D + a] = Sw[size_t(a) * D + b] /= n;
            tr += Sw[size_t(a) * D + a];
        }
        for (int a = 0; a < D; ++a) Sw[size_t(a) * D + a] += 1e-6 * tr / D + 1e-12;
        std::vector<double> w(static_cast<size_t>(D));
        for (int a = 0; a < D; ++a) w[size_t(a)] = mu[size_t(a) * 2 + 1] - mu[size_t(a) * 2];
        for (int c = 0; c < D; ++c) {  // Gaussian elimination, partial pivoting
            int piv = c;
            for (int r = c + 1; r < D; ++r)
                if (std::fabs(Sw[size_t(r) * D + c]) > std::fabs(Sw[size_t(piv) * D + c])) piv = r;
            if (std::fabs(Sw[size_t(piv) * D + c]) < 1e-300) return false;
            if (piv != c) {
                for (int b = 0; b < D; ++b) std::swap(Sw[size_t(c) * D + b], Sw[size_t(piv) * D + b]);
                std::swap(w[size_t(c)], w[size_t(piv)]);
            }
            for (int r = c + 1; r < D; ++r) {
                const double f = Sw[size_t(r) * D + c] / Sw[size_t(c) * D + c];
                for (int b = c; b < D; ++b) Sw[size_t(r) * D + b] -= f * Sw[size_t(c) * D + b];
                w[size_t(r)] -= f * w[size_t(c)];
            }
        }
        for (int c = D - 1; c >= 0; --c) {
            for (int b = c + 1; b < D; ++b) w[size_t(c)] -= Sw[size_t(c) * D + b] * w[size_t(b)];
            w[size_t(c)] /= Sw[size_t(c) * D + c];
        }
        out.assign(size_t(n), 0.0);
        double sm = 0, sq = 0;
        for (int i = 0; i < n; ++i) {
            double v = 0;
            for (int a = 0; a < D; ++a) v += w[size_t(a)] * Z[size_t(a)][size_t(i)];
            out[size_t(i)] = v, sm += v, sq += v * v;
        }
        const double xm = sm / n, xs = std::sqrt(std::max(1e-300, sq / n - xm * xm));
        double m1 = 0, m0 = 0, v1 = 0, v0 = 0;
        for (int i = 0; i < n; ++i) {
            out[size_t(i)] = (out[size_t(i)] - xm) / xs;
            (isCell(i) ? m1 : m0) += out[size_t(i)];
        }
        m1 /= n1, m0 /= n0;
        wrong = 0;
        for (int i = 0; i < n; ++i) {
            const double e = out[size_t(i)] - (isCell(i) ? m1 : m0);
            (isCell(i) ? v1 : v0) += e * e;
            wrong += (out[size_t(i)] > 0.5 * (m1 + m0)) != isCell(i);
        }
        const double pooled = std::sqrt((v1 + v0) / n);
        dprime = pooled > 0 ? (m1 - m0) / pooled : 0.0;
        return true;
    }
    // The scatter plot ("a 2D scatter from the measures by dimensionality reduction, a range chosen on it made
    // Cell / Not a cell / junk; two fixed measures to choose as well"): every ROI of the open plane a point, at its first two
    // principal components (of the measures below, each as a z score; npix as its log) or at two measures chosen. A range
    // dragged across it: its ROIs selected, or labelled at once.
    void scatterPlot(std::vector<int>& range) {
        using namespace s2p::curation;
        const char* names[ColumnCount];
        for (int c = 0; c < ColumnCount; ++c) names[c] = columnName(c);
        constexpr FeatureMask function = groupFeatures(FeatureGroup::Function,true);
        constexpr FeatureMask structure = groupFeatures(FeatureGroup::Structure,true);
        const FeatureMask previous = featureMask_;
        if (ImGui::SmallButton("Core")) featureMask_ = coreFeatures();
        ImGui::SameLine();
        if (ImGui::SmallButton("Function")) featureMask_ = groupFeatures(FeatureGroup::Function);
        ImGui::SameLine();
        if (ImGui::SmallButton("Structure")) featureMask_ = groupFeatures(FeatureGroup::Structure);
        ImGui::SameLine();
        if (ImGui::SmallButton("All##features")) featureMask_ = groupFeatures(FeatureGroup::Function) | groupFeatures(FeatureGroup::Structure);
        if (previous != featureMask_) pcaFor_ = -2;
        const int n = int(pd_.stat.size());
        if (n == 0) return;
        // The measures from the traces and the images are computed when no job runs: until then no picture (it would be
        // of the other measures alone, and UMAP's would be kept)
        for (const s2p::RoiStat& st : pd_.stat)
            if (!st.measured) {
                ImGui::TextDisabled("Waiting for ROI measures (computed in background).");
                return;
            }
        bool axes = false;
        if (ImGui::CollapsingHeader("Features (expert)")) {
            for (FeatureGroup group : {FeatureGroup::Function, FeatureGroup::Structure}) {
                ImGui::TextDisabled("%s", group == FeatureGroup::Function ? "Function" : "Structure / Image");
                const float lineEnd = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
                float next = 0;
                for (const Feature& feature : features) {
                    if (feature.group != group) continue;
                    const char* label = columnName(feature.column);
                    const FeatureMask bit = featureBit(feature.column);
                    const float width = ImGui::GetFrameHeight() + ImGui::GetStyle().ItemInnerSpacing.x + ImGui::CalcTextSize(label).x;
                    if (next > 0 && next + width <= lineEnd) ImGui::SameLine();
                    bool enabled = (featureMask_ & bit) != 0;
                    if (ImGui::Checkbox(label, &enabled)) featureMask_ ^= bit;
                    measureTip(feature.column);
                    next = ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x;
                }
            }
        }
        {  // the window's and the points' opacity
            ImGui::SetNextItemWidth(110 * scale_);
            ImGui::SliderFloat("##scbg", &scatterBg_, 0.15f, 1.f, "Window %.2f", ImGuiSliderFlags_AlwaysClamp);
            tip("This window's opacity (lower: what is under it shows through)", "このウィンドウの不透明度 (下げると、下にあるものが透けて見える)");
            ImGui::SameLine();
            ImGui::SetNextItemWidth(110 * scale_);
            ImGui::SliderFloat("##scpt", &scatterPt_, 0.05f, 1.f, "Points %.2f", ImGuiSliderFlags_AlwaysClamp);
            tip("The points' opacity (lower: where many lie over one another shows as denser)", "点の不透明度 (下げると、点が重なっているところが濃く見える)");
            ImGui::SameLine();
            if (ImGui::Checkbox("1:1##scequal", &scatterEqual_)) scatterView_.reset();
            tip("x and y on the same scale (a unit as long on both axes; on by default). Off: each axis fills the plot",
                "x と y を同じ縮尺にする (どちらの軸でも 1 の長さが同じ。最初はオン)。オフ: それぞれの軸が図いっぱいに広がる");
            const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
            if (right - ImGui::GetItemRectMax().x >= 90 * scale_) ImGui::SameLine();
            if (ImGui::SmallButton("Reset view##sc")) scatterView_.reset(), scatterPan_ = false;
            tip("Reset to the whole scatter. Wheel over the plot zooms about the cursor; middle-button drag pans. Box and polygon selections remain in place.",
                "散布図の全体表示に戻す。グラフ上のホイールでカーソルを中心に拡大・縮小、中ボタンのドラッグで移動。四角・多角形の選択は維持する");
        }
        if (ImGui::RadioButton("Cells##s", &show_, 0)) dirty_ = true;
        ImGui::SameLine();
        if (ImGui::RadioButton("Not cells##s", &show_, 1)) dirty_ = true;
        ImGui::SameLine();
        if (ImGui::RadioButton("All##s", &show_, 2)) dirty_ = true;
        tip("ROIs drawn (and taken by a range): teal cells, magenta non-cells; selected ROIs highlighted in yellow",
            "描く ROI (範囲に入るのもこの中から): 青緑は Cell、マゼンタは Not a cell、選択中は黄色で強調");
        axes |= ImGui::RadioButton("Two measures##s", &scatterMode_, 1);
        tip("Two measures chosen, as they are", "選んだ特徴量 2 つを、そのままの値で");
        ImGui::SameLine();
        axes |= ImGui::RadioButton("PCA##s", &scatterMode_, 0);
        tip("The first two principal components of the selected features. The default uses 11 core features. Each varying feature has unit standard deviation after clipping its robust z scores.",
            "選んだ特徴量の第 1、第 2 主成分。既定はコア 11 指標。ロバストな z スコアをクリップしてから各指標の標準偏差を 1 にそろえる。");
        ImGui::SameLine();
        axes |= ImGui::RadioButton("UMAP##s", &scatterMode_, 2);
        tip("UMAP of the same measures (the same scores) to two dimensions (umappp), with the neighbours and min_dist set beside it. Computed for the plane's ROIs on a thread (seconds for thousands of ROIs) and kept in the plane's folder.\n"
            "The axes have no meaning of their own: near points are ROIs with like measures.",
            "同じ特徴量 (同じ変換) の UMAP (2 次元、umappp)。近傍の数と min_dist は横で決める。plane の ROI について別スレッドで計算し (数千個で数秒)、plane のフォルダに残す。\n"
            "軸そのものに意味はない: 近い点は特徴量の似た ROI");
        ImGui::SameLine();
        axes |= ImGui::RadioButton("LDA##s", &scatterMode_, 3);
        tip("Linear discriminant analysis with the labels as they are now (Cell / Not a cell): x is the direction that best separates the two (LD1, cells to the right),\n"
            "y the first principal component of what LD1 leaves. Two classes give one discriminant, so y is not one. Follows the labels as they change.\n"
            "It shows how well the measures can tell the present labels apart: ROIs on the other side are the ones to look at.",
            "いまのラベル (Cell / Not a cell) での線形判別分析: x は 2 つをいちばんよく分ける向き (LD1、細胞が右)、\n"
            "y は LD1 で説明できない残りの第 1 主成分 (2 クラスでは判別の軸は 1 本なので、y は判別の軸ではない)。ラベルを変えると図も変わる。\n"
            "特徴量でいまのラベルがどれだけ分けられるかを見る図: 反対側にいる ROI が見直す候補");
        if (scatterMode_ == 2) {
            ImGui::SetNextItemWidth(95 * scale_);
            ImGui::DragInt("##umapnn", &umapNN_, 0.3f, 2, 200, "%d neighbours", ImGuiSliderFlags_AlwaysClamp);
            if (!ImGui::IsItemActive()) umapNNUsed_ = umapNN_;
            tip("num_neighbors (default 30). Fewer (5-15): small local groups come apart, the overall shape is lost. More (50-200): the overall shape, small groups merge. Double-click to type.",
                "num_neighbors (既定 30)。少ない (5-15): 細かい塊に分かれ、全体の形は失われる。多い (50-200): 全体の形が出て、細かい塊はまとまる。ダブルクリックで数字を打てる");
            ImGui::SameLine();
            ImGui::SetNextItemWidth(95 * scale_);
            ImGui::DragFloat("##umapmd", &umapMinDist_, 0.002f, 0.f, 0.99f, "min_dist %.3f", ImGuiSliderFlags_AlwaysClamp);
            if (!ImGui::IsItemActive()) umapMinDistUsed_ = umapMinDist_;
            tip("min_dist (default 0.03). Smaller (0 - 0.01): the points of a group packed together, more room between groups. Larger (0.1 - 0.5): spread evenly.",
                "min_dist (既定 0.03)。小さい (0 - 0.01): 塊の中の点が詰まり、塊どうしの間が空く。大きい (0.1 - 0.5): 全体に均等に広がる");
            ImGui::SameLine();
            ImGui::Checkbox("Cosine##umap", &umapCosine_);
            tip("The distance between two ROIs by the angle between their measures (each ROI's scores made a unit vector), not by how far apart they are: ROIs with the same pattern of measures are near, whatever their size",
                "2 つの ROI の距離を、特徴量のベクトルの角度で測る (各 ROI のスコアを長さ 1 にそろえる)。値の大きさが違っても、特徴量の出方が同じ ROI は近くなる");
            ImGui::SameLine();
            ImGui::Checkbox("Guided##umap", &umapGuided_);
            tip("Weight each measure by its separation of Cell and Not a cell. Uses equal weights if either label has fewer than three ROIs.",
                "Cell と Not a cell の分離度で特徴量に重みを付ける。どちらかが 3 ROI 未満の場合は等しい重みを使う");
            ImGui::SameLine();
            if (ImGui::SmallButton("Defaults##umap")) {
                umapNN_ = umapNNUsed_ = 30;
                umapMinDist_ = umapMinDistUsed_ = 0.03f;
                umapCosine_ = umapGuided_ = false;
            }
            if (umapGuided_) {
                const float room = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x - ImGui::GetItemRectMax().x;
                const float needed = ImGui::CalcTextSize("Refresh labels").x + 2 * ImGui::GetStyle().FramePadding.x + ImGui::GetStyle().ItemSpacing.x;
                if (room >= needed) ImGui::SameLine();
                if (ImGui::SmallButton("Refresh labels##umap")) ++umapGen_, axes = true;
                tip("Recompute with the current Cell / Not a cell labels", "現在の Cell / Not a cell ラベルで計算し直す");
            }
        }
        const bool bothGroups = (featureMask_ & function) && (featureMask_ & structure);
        if (scatterMode_ == 3 && bothGroups) {
            ImGui::SameLine();
            if (ImGui::Checkbox("Function x structure##lda", &ldaSplit_)) axes = true;
            tip("Separate discriminants of the selected function (x) and structure (y) features.\n"
                "Cells to the right and up. A ROI to the right but low looks like a cell by its traces and not by its shape, and the other way round.",
                "選んだ function の特徴量 (x) と structure の特徴量 (y) から別々に判別軸を求める。\n"
                "細胞は右と上。右にあって下にある ROI は、時系列では細胞らしく、形では細胞らしくないもの (逆も同じ)");
        }
        if (scatterMode_ == 1) {
            for (int a = 0; a < 2; ++a) {
                if (a != 0) ImGui::SameLine();
                ImGui::SetNextItemWidth(135 * scale_);
                if (ImGui::BeginCombo(a == 0 ? "##scx" : "##scy", names[scatterCol_[a]])) {
                    for (int c : tableColumns(advanced_, planeHasSomaScores())) {
                        if (c < Prob || c == Scale) continue;
                        if (ImGui::Selectable(names[c], c == scatterCol_[a])) scatterCol_[a] = c, axes = true;
                        measureTip(c);
                    }
                    ImGui::EndCombo();
                }
                tip(a == 0 ? "x axis" : "y axis", a == 0 ? "x 軸" : "y 軸");
            }
        }
        if (previous != featureMask_) {
            pcaFor_ = -2;
            axes |= scatterMode_ != 1;
        }
        if (axes) clearScatterRange(), scatterView_.reset(), scatterPan_ = false;
        // The points: (x, y) of each ROI, NaN where it has none
        const bool needsAdvanced=scatterMode_==1 ? (scatterCol_[0]>=MeanRingZ||scatterCol_[1]>=MeanRingZ)
                                                 : (featureMask_&advancedFeatures())!=0;
        if(needsAdvanced&&std::any_of(pd_.stat.begin(),pd_.stat.end(),[](const auto& st){return !st.advancedMeasured||!st.advancedImageMeasured;})) {
            ImGui::TextDisabled("Advanced measures are being computed in background.");
            return;
        }
        std::vector<double> X(static_cast<size_t>(n)), Y(static_cast<size_t>(n));
        std::string xName, yName;
        bool umapWait = false;
        if (scatterMode_ == 1) {
            for (int i = 0; i < n; ++i)
                X[size_t(i)] = value(pd_.stat, pd_.iscell, i, Column(scatterCol_[0])), Y[size_t(i)] = value(pd_.stat, pd_.iscell, i, Column(scatterCol_[1]));
            xName = names[scatterCol_[0]], yName = names[scatterCol_[1]];
        } else if (scatterMode_ == 2) {
            // UMAP: once for this plane's ROIs, on a thread of its own (the job holds what it reads and writes, so the
            // window can go, or ask for another, while it runs)
            bool current = umap_ && umap_->plane == plane_ && umap_->n == n && umap_->out == resultRoot().u8string() &&
                           umap_->nn == umapNNUsed_ && umap_->md == umapMinDistUsed_ && umap_->mask == featureMask_ &&
                           umap_->cosine == umapCosine_ && umap_->guided == umapGuided_ && umap_->gen == umapGen_;
            if (!current) clearScatterRange(), scatterView_.reset(), scatterPan_ = false;
            if (!current && (!umap_ || umap_->state.load() != 1)) {
                const auto Z = scatterFeatures(pd_.stat, featureMask_);
                auto job = std::make_shared<UmapJob>();
                job->plane = plane_, job->n = n, job->out = resultRoot().u8string(), job->nn = umapNNUsed_, job->md = umapMinDistUsed_, job->mask = featureMask_, job->gen = umapGen_;
                job->cosine = umapCosine_, job->guided = umapGuided_;
                const int nn = umapNNUsed_;
                const double md = double(umapMinDistUsed_);
                const int D = int(Z.size());
                std::vector<double> data(size_t(n) * size_t(std::max(1, D)));
                // Guided: each measure times 0.25 + |d|, d the two labels' means apart over the pooled SD (3 or more of each)
                std::vector<double> wgt(size_t(std::max(1, D)), 1.0);
                if (job->guided) {
                    int n1 = 0;
                    for (int i = 0; i < n; ++i) n1 += isCell(i);
                    const int n0 = n - n1;
                    if (n1 >= 3 && n0 >= 3)
                        for (int a = 0; a < D; ++a) {
                            double m1 = 0, m0 = 0, v1 = 0, v0 = 0;
                            for (int i = 0; i < n; ++i) (isCell(i) ? m1 : m0) += Z[size_t(a)][size_t(i)];
                            m1 /= n1, m0 /= n0;
                            for (int i = 0; i < n; ++i) {
                                const double e = Z[size_t(a)][size_t(i)] - (isCell(i) ? m1 : m0);
                                (isCell(i) ? v1 : v0) += e * e;
                            }
                            const double pooled = std::sqrt((v1 + v0) / std::max(1, n - 2));
                            wgt[size_t(a)] = 0.25 + (pooled > 1e-12 ? std::fabs(m1 - m0) / pooled : 0.0);
                        }
                }
                for (int a = 0; a < D; ++a)
                    for (int i = 0; i < n; ++i) data[size_t(i) * D + a] = wgt[size_t(a)] * Z[size_t(a)][size_t(i)];
                // Cosine: each ROI's scores a unit vector (the Euclidean distance between two of them then goes with the
                // angle between them); one that is all 0 left as it is
                if (job->cosine)
                    for (int i = 0; i < n; ++i) {
                        double len = 0;
                        for (int a = 0; a < D; ++a) len += data[size_t(i) * D + a] * data[size_t(i) * D + a];
                        len = std::sqrt(len);
                        if (len > 1e-12)
                            for (int a = 0; a < D; ++a) data[size_t(i) * D + a] /= len;
                    }
                umap_ = job;
                current = true;
                // Kept in the plane's folder ("can UMAP not be cached?"): umap_cache.bin, with a key of
                // what it was computed from (the measures' scores and UMAP's settings), so that it is read again only for
                // the same ROIs with the same measures; anything else computes it again and replaces the file.
                uint64_t key = 1469598103934665603ull;  // FNV-1a
                const auto mix = [&](const void* ptr, size_t bytes) {
                    const unsigned char* c = static_cast<const unsigned char*>(ptr);
                    for (size_t k = 0; k < bytes; ++k) key = (key ^ c[k]) * 1099511628211ull;
                };
                const int32_t head[] = {kUmapVersion, int32_t(n), int32_t(D), int32_t(nn), int32_t(std::lround(md * 1e6)),
                                       int32_t(job->mask & 0xffffffffu), int32_t(job->mask >> 32)};
                mix(head, sizeof(head));
                mix(data.data(), data.size() * sizeof(double));
                const fs::path cache = pd_.dir / "umap_cache.bin";
                const bool persistCache=!historyViewing();
                bool read = false;
                {
                    std::ifstream in(neo2p::ioPath(cache), std::ios::binary);
                    uint64_t k = 0;
                    int32_t m = 0;
                    FeatureMask mask = 0;
                    if (in && in.read(reinterpret_cast<char*>(&k), sizeof(k)) && in.read(reinterpret_cast<char*>(&m), sizeof(m)) &&
                        in.read(reinterpret_cast<char*>(&mask), sizeof(mask)) && k == key && m == n && mask == job->mask) {
                        std::vector<double> xy(size_t(n) * 2);
                        if (in.read(reinterpret_cast<char*>(xy.data()), std::streamsize(xy.size() * sizeof(double)))) job->xy = std::move(xy), job->state = 2, read = true;
                    }
                }
                if (!read)
                    std::thread([job, data = std::move(data), n, D, key, cache, nn, md, persistCache] {
                        std::string err;
                        std::vector<double> xy;
                        double secs[2] = {0, 0};
                        const bool ok = neo2p::umap::embed2d(data, n, D, 0, nn, md, xy, err, &job->progress, secs);
                        job->knnS = secs[0], job->layoutS = secs[1];
                        if (ok) errorlog::write("neo2p-view", fmt("extraction: UMAP of %d ROIs (%d measures, %d neighbours, min_dist %.3f): neighbours %.2f s, layout %.2f s", n, D, nn, md, secs[0], secs[1]));
                        if (ok && persistCache) {
                            // Older and newer Apply requests can finish together. Publish a complete layout at once.
                            std::string cacheError;
                            neo2p::core::vproc::ExportFile tmp;
                            if(neo2p::checkRunDirectory(cache.parent_path(),cacheError)&&neo2p::checkRunFile(cache,cacheError)&&tmp.create(cache,cacheError)){
                            std::ofstream out(tmp.path, std::ios::binary | std::ios::trunc);
                            const int32_t m = int32_t(n);
                            out.write(reinterpret_cast<const char*>(&key), sizeof(key)), out.write(reinterpret_cast<const char*>(&m), sizeof(m));
                            out.write(reinterpret_cast<const char*>(&job->mask), sizeof(job->mask));
                            out.write(reinterpret_cast<const char*>(xy.data()), std::streamsize(xy.size() * sizeof(double)));
                            out.close();
                            if(out)tmp.publish(cache,cacheError);
                            }
                        }
                        job->xy = std::move(xy), job->err = err;
                        job->state = ok ? 2 : 3;
                    }).detach();
            }
            const int st = umap_->state.load();
            if (current && st == 2 && umap_->xy.size() == size_t(n) * 2) {
                for (int i = 0; i < n; ++i) X[size_t(i)] = umap_->xy[size_t(i) * 2], Y[size_t(i)] = umap_->xy[size_t(i) * 2 + 1];
            } else {
                umapWait = true;
                if (current && st == 3) {
                    ImGui::TextDisabled("%s", umap_->err.c_str());
                } else {  // a bar while it is computed: moving while the neighbours are found, then by the layout's epochs
                    const int pm = umap_->progress.load();
                    ImGui::ProgressBar(pm <= 0 ? -1.f * float(ImGui::GetTime()) : float(pm) / 1000.f, ImVec2(-1, 0),
                                       pm <= 0 ? fmt("UMAP of %d ROIs: neighbours", n).c_str() : fmt("UMAP of %d ROIs: layout %d %%", n, pm / 10).c_str());
                }
            }
            xName = "UMAP 1", yName = "UMAP 2";
        } else if (scatterMode_ == 3 && bothGroups && ldaSplit_) {
            // LDA of the function measures on x, of the structure measures on y (each its own discriminant of Cell / Not a cell)
            double dF = 0, dS = 0;
            int wF = 0, wS = 0, DF = 0, DS = 0;
            const auto ZF = scatterFeatures(pd_.stat, featureMask_ & function);
            const auto ZS = scatterFeatures(pd_.stat, featureMask_ & structure);
            DF = int(ZF.size()), DS = int(ZS.size());
            if (!ldaScores(ZF, X, dF, wF) || !ldaScores(ZS, Y, dS, wS)) {
                ImGui::TextDisabled("LDA needs 3 or more of both cells and not cells, and measures that give a direction");
                return;
            }
            ldaNote_ = fmt("function (%d): d' %.2f, %.1f %% on the other side; structure (%d): d' %.2f, %.1f %%", DF, dF, 100.0 * wF / n, DS, dS, 100.0 * wS / n);
            xName = "LD1 of function (cells to the right)", yName = "LD1 of structure (cells up)";
        } else if (scatterMode_ == 3) {
            // LDA with the labels as they are (two classes: one discriminant). x: w . z with Sw w = mean(cells) - mean(not
            // cells), Sw the pooled within-class covariance (a small ridge on its diagonal), as a z score; y: the first
            // principal component of the measures less what x explains of each. Computed each frame (cheap: n x D x D).
            const auto Z = scatterFeatures(pd_.stat, featureMask_);
            const int D = int(Z.size());
            int n1 = 0;
            for (int i = 0; i < n; ++i) n1 += isCell(i);
            const int n0 = n - n1;
            if (D < 2 || n1 < 3 || n0 < 3) {
                ImGui::TextDisabled("LDA needs 3 or more of both cells and not cells (here %d and %d)", n1, n0);
                return;
            }
            std::vector<double> mu(size_t(D) * 2, 0.0), mean(size_t(D), 0.0);
            for (int a = 0; a < D; ++a) {
                for (int i = 0; i < n; ++i) mu[size_t(a) * 2 + (isCell(i) ? 1 : 0)] += Z[size_t(a)][size_t(i)];
                mean[size_t(a)] = (mu[size_t(a) * 2] + mu[size_t(a) * 2 + 1]) / n;
                mu[size_t(a) * 2] /= n0, mu[size_t(a) * 2 + 1] /= n1;
            }
            std::vector<double> Sw(size_t(D) * D, 0.0), C(size_t(D) * D, 0.0);  // within the classes; of all
            std::vector<double> dw(static_cast<size_t>(D)), dc(static_cast<size_t>(D));
            for (int i = 0; i < n; ++i) {
                const int cls = isCell(i) ? 1 : 0;
                for (int a = 0; a < D; ++a) dw[size_t(a)] = Z[size_t(a)][size_t(i)] - mu[size_t(a) * 2 + cls], dc[size_t(a)] = Z[size_t(a)][size_t(i)] - mean[size_t(a)];
                for (int a = 0; a < D; ++a)
                    for (int b = a; b < D; ++b) Sw[size_t(a) * D + b] += dw[size_t(a)] * dw[size_t(b)], C[size_t(a) * D + b] += dc[size_t(a)] * dc[size_t(b)];
            }
            double tr = 0;
            for (int a = 0; a < D; ++a) {
                for (int b = a; b < D; ++b) Sw[size_t(b) * D + a] = Sw[size_t(a) * D + b] /= n, C[size_t(b) * D + a] = C[size_t(a) * D + b] /= n;
                tr += Sw[size_t(a) * D + a];
            }
            for (int a = 0; a < D; ++a) Sw[size_t(a) * D + a] += 1e-6 * tr / D + 1e-12;
            std::vector<double> w(static_cast<size_t>(D));
            for (int a = 0; a < D; ++a) w[size_t(a)] = mu[size_t(a) * 2 + 1] - mu[size_t(a) * 2];
            bool solved = true;  // Sw w = the difference of the means (Gaussian elimination, partial pivoting)
            for (int c = 0; c < D && solved; ++c) {
                int piv = c;
                for (int r = c + 1; r < D; ++r)
                    if (std::fabs(Sw[size_t(r) * D + c]) > std::fabs(Sw[size_t(piv) * D + c])) piv = r;
                if (std::fabs(Sw[size_t(piv) * D + c]) < 1e-300) solved = false;
                if (piv != c) {
                    for (int b = 0; b < D; ++b) std::swap(Sw[size_t(c) * D + b], Sw[size_t(piv) * D + b]);
                    std::swap(w[size_t(c)], w[size_t(piv)]);
                }
                for (int r = c + 1; r < D && solved; ++r) {
                    const double f = Sw[size_t(r) * D + c] / Sw[size_t(c) * D + c];
                    for (int b = c; b < D; ++b) Sw[size_t(r) * D + b] -= f * Sw[size_t(c) * D + b];
                    w[size_t(r)] -= f * w[size_t(c)];
                }
            }
            for (int c = D - 1; c >= 0 && solved; --c) {
                for (int b = c + 1; b < D; ++b) w[size_t(c)] -= Sw[size_t(c) * D + b] * w[size_t(b)];
                w[size_t(c)] /= Sw[size_t(c) * D + c];
            }
            if (!solved) {
                ImGui::TextDisabled("LDA: the measures do not give a direction");
                return;
            }
            double sm = 0, sq = 0;
            for (int i = 0; i < n; ++i) {
                double v = 0;
                for (int a = 0; a < D; ++a) v += w[size_t(a)] * Z[size_t(a)][size_t(i)];
                X[size_t(i)] = v, sm += v, sq += v * v;
            }
            const double xm = sm / n, xs = std::sqrt(std::max(1e-300, sq / n - xm * xm));
            double m1 = 0, m0 = 0, v1 = 0, v0 = 0;
            for (int i = 0; i < n; ++i) {
                X[size_t(i)] = (X[size_t(i)] - xm) / xs;
                (isCell(i) ? m1 : m0) += X[size_t(i)];
            }
            m1 /= n1, m0 /= n0;
            int wrong = 0;  // on the other side of the midpoint of the two means
            for (int i = 0; i < n; ++i) {
                const double e = X[size_t(i)] - (isCell(i) ? m1 : m0);
                (isCell(i) ? v1 : v0) += e * e;
                wrong += (X[size_t(i)] > 0.5 * (m1 + m0)) != isCell(i);
            }
            const double pooled = std::sqrt((v1 + v0) / n);
            // y: what x explains of each measure taken off (b = cov(z, x), x of variance 1), the first principal component of the rest
            std::vector<double> bx(size_t(D), 0.0);
            for (int a = 0; a < D; ++a) {
                for (int i = 0; i < n; ++i) bx[size_t(a)] += (Z[size_t(a)][size_t(i)] - mean[size_t(a)]) * X[size_t(i)];
                bx[size_t(a)] /= n;
            }
            for (int a = 0; a < D; ++a)
                for (int b = 0; b < D; ++b) C[size_t(a) * D + b] -= bx[size_t(a)] * bx[size_t(b)];
            std::vector<double> U(static_cast<size_t>(D)), ev(1, 0.0);
            if (neo2p::la::topEigen(C.data(), D, 1, U.data(), ev.data()) == 1)
                for (int i = 0; i < n; ++i) {
                    double v = 0;
                    for (int a = 0; a < D; ++a) v += U[size_t(a)] * (Z[size_t(a)][size_t(i)] - mean[size_t(a)] - bx[size_t(a)] * X[size_t(i)]);
                    Y[size_t(i)] = v;
                }
            ldaNote_ = fmt("%d measures; d' %.2f; %d of %d ROIs (%.1f %%) on the other side", D, pooled > 0 ? (m1 - m0) / pooled : 0.0, wrong, n, 100.0 * wrong / n);
            xName = "LD1 (cells to the right)", yName = "PC1 of the rest";
        } else {
            if (pcaFor_ != plane_ || pcaRois_ != n) {
                pcaFor_ = plane_, pcaRois_ = n;
                const auto Z = scatterFeatures(pd_.stat, featureMask_);
                double variance[2] = {};
                if (scatterPca(Z, pcaX_, pcaY_, variance))
                    pcaNote_ = fmt("%zu measures; PC1 %.0f %%, PC2 %.0f %% of the variance", Z.size(), variance[0], variance[1]);
                else pcaNote_ = Z.size() < 2 ? "PCA needs two varying features" : "PCA could not compute two components";
                clearScatterRange();
                scatterView_.reset(), scatterPan_ = false;
            }
            if (pcaX_.empty()) {
                ImGui::TextDisabled("%s", pcaNote_.c_str());
                return;
            }
            X = pcaX_, Y = pcaY_;
            xName = "PC1", yName = "PC2";
        }
        if (umapWait) return;
        const auto drawn = [&](int i) {
            return s2p::curation::inGroup(isCell(i), show_) &&
                   std::isfinite(X[size_t(i)]) && std::isfinite(Y[size_t(i)]);
        };
        const std::string umapNote = scatterMode_ == 2 && umap_ && umap_->state.load() == 2
                                         ? (umap_->layoutS < 0 ? std::string("UMAP read from the plane's folder")
                                                               : fmt("UMAP: neighbours %.2f s, layout %.2f s", umap_->knnS, umap_->layoutS))
                                         : std::string();
        const std::string& note = scatterMode_ == 0 ? pcaNote_ : scatterMode_ == 3 ? ldaNote_ : umapNote;
        if (!note.empty()) ImGui::TextDisabled("%s", note.c_str());
        // (the plot's own backgrounds as see-through as the window)
        ImVec4 plotBg = ImPlot::GetStyle().Colors[ImPlotCol_PlotBg], frameBg = ImPlot::GetStyle().Colors[ImPlotCol_FrameBg];
        if (plotBg.w < 0) plotBg = ImGui::GetStyleColorVec4(ImGuiCol_WindowBg);  // (IMPLOT_AUTO_COL: taken from ImGui's)
        if (frameBg.w < 0) frameBg = ImGui::GetStyleColorVec4(ImGuiCol_FrameBg);
        plotBg.w *= scatterBg_, frameBg.w *= scatterBg_;
        ImPlot::PushStyleColor(ImPlotCol_PlotBg, plotBg);
        ImPlot::PushStyleColor(ImPlotCol_FrameBg, frameBg);
        const bool plotOpen = ImPlot::BeginPlot("##scatter", ImVec2(-1, std::max(100 * scale_, ImGui::GetContentRegionAvail().y - 2 * ImGui::GetFrameHeightWithSpacing())),
                                                ImPlotFlags_NoLegend | ImPlotFlags_NoMenus | ImPlotFlags_NoTitle | ImPlotFlags_NoBoxSelect);
        ImPlot::PopStyleColor(2);
        if (plotOpen) {
            std::vector<double> px[4], py[4];  // not cells, cells, selected cells, selected non-cells
            double lo[2] = {0, 0}, hi[2] = {1, 1};
            bool any = false;
            for (int i = 0; i < n; ++i) {
                if (!drawn(i)) continue;
                const int g = select_.has(i) ? (isCell(i) ? 2 : 3) : isCell(i) ? 1 : 0;
                const double x = X[size_t(i)], y = Y[size_t(i)];
                px[g].push_back(x), py[g].push_back(y);
            }
            // (of every ROI, shown or not: the axes, and a range on them, stay as they are when Cells / Not cells / All is
            // changed)
            for (int i = 0; i < n; ++i) {
                const double x = X[size_t(i)], y = Y[size_t(i)];
                if (!std::isfinite(x) || !std::isfinite(y)) continue;
                if (!any) lo[0] = hi[0] = x, lo[1] = hi[1] = y, any = true;
                lo[0] = std::min(lo[0], x), hi[0] = std::max(hi[0], x), lo[1] = std::min(lo[1], y), hi[1] = std::max(hi[1], y);
            }
            // Both axes from the least to the largest value drawn, 10 % of that span beyond each end 
            // 1:1 (the default): the axis with more room per unit widened about its middle, so that a unit is as long on
            // both; from the plot area's size of the frame before (ImPlot's own Equal does not act on limits set each frame)
            ImPlot::SetupAxes(xName.c_str(), yName.c_str(), ImPlotAxisFlags_Lock, ImPlotAxisFlags_Lock);
            double a0[2], a1[2];
            for (int a = 0; a < 2; ++a) {
                const double span = hi[a] - lo[a], pad = span > 0 ? 0.1 * span : 0.5;
                a0[a] = lo[a] - pad, a1[a] = hi[a] + pad;
            }
            if (scatterEqual_ && scatterPlotPx_.x > 10 && scatterPlotPx_.y > 10) {
                const double u = std::max((a1[0] - a0[0]) / scatterPlotPx_.x, (a1[1] - a0[1]) / scatterPlotPx_.y);  // units a pixel
                const double half[2] = {u * scatterPlotPx_.x / 2, u * scatterPlotPx_.y / 2};
                for (int a = 0; a < 2; ++a) {
                    const double mid = (a0[a] + a1[a]) / 2;
                    a0[a] = mid - half[a], a1[a] = mid + half[a];
                }
            }
            const auto current = scatterView_.limits({{a0[0], a0[1]}, {a1[0], a1[1]}});
            ImPlot::SetupAxisLimits(ImAxis_X1, current.lo[0], current.hi[0], ImPlotCond_Always);
            ImPlot::SetupAxisLimits(ImAxis_Y1, current.lo[1], current.hi[1], ImPlotCond_Always);
            scatterPlotPx_ = ImPlot::GetPlotSize();  // (for the next frame)
            ImVec4 cols[4] = {kNotCellColor, kCellColor, ImVec4(1.f, 0.9f, 0.2f, std::min(1.f, scatterPt_ + 0.3f)), kNotCellColor};
            cols[0].w = cols[1].w = scatterPt_;
            const char* ids[4] = {"##notcells", "##cells", "##chosenCells", "##chosenNotCells"};
            for (int g = 0; g < 4; ++g) {
                if (px[g].empty()) continue;
                ImPlotSpec spec;
                spec.Marker = ImPlotMarker_Circle, spec.MarkerSize = (g >= 2 ? 3.f : 2.f) * scale_;
                // Filled discs with no outline (not rings; an outline over a see-through fill showed as one)
                spec.MarkerFillColor = cols[g], spec.LineColor = cols[g], spec.FillAlpha = 1.f;
                spec.MarkerLineColor = ImVec4(cols[g].x, cols[g].y, cols[g].z, 0.f), spec.LineWeight = 0.f;
                if (g == 3) spec.MarkerLineColor = cols[2], spec.LineWeight = scale_;  // selection ring, class still visible
                ImPlot::PlotScatter(ids[g], px[g].data(), py[g].data(), int(px[g].size()), spec);
            }
            const bool hovered = ImPlot::IsPlotHovered();
            // GetPlotMousePos extrapolates beyond the plot during a captured drag.
            const auto limits = ImPlot::GetPlotLimits();
            const scatter_view::Limits selectionLimits{{limits.X.Min, limits.Y.Min}, {limits.X.Max, limits.Y.Max}};
            const auto selectionPoint = [&] {
                const auto m = ImPlot::GetPlotMousePos();
                return scatter_view::clampPoint(selectionLimits, {m.x, m.y});
            };
            // Middle-button panning leaves left selection and polygon right-click completion untouched.
            // The wheel belongs to the plot while hovered, not the surrounding scrollable child.
            if (hovered) ImGui::SetKeyOwner(ImGuiKey_MouseWheelY, ImGui::GetCurrentWindow()->ID);
            auto& io = ImGui::GetIO();
            if (!ImGui::IsMouseDown(ImGuiMouseButton_Middle)) scatterPan_ = false;
            const bool startPan = hovered && !scatterDrag_ && !ImGui::IsMouseDown(ImGuiMouseButton_Left) && ImGui::IsMouseClicked(ImGuiMouseButton_Middle);
            if (startPan) scatterPan_ = true;
            else if (scatterPan_ && scatterPlotPx_.x > 0 && scatterPlotPx_.y > 0 && (io.MouseDelta.x != 0 || io.MouseDelta.y != 0))
                scatterView_.pan(current, io.MouseDelta.x / scatterPlotPx_.x, io.MouseDelta.y / scatterPlotPx_.y);
            else if (hovered && !scatterPan_ && !scatterDrag_ && !ImGui::IsMouseDown(ImGuiMouseButton_Left) && io.MouseWheel != 0) {
                const auto m = ImPlot::GetPlotMousePos();
                scatterView_.zoom(current, m.x, m.y, io.MouseWheel);
            }
            if (selectMode_ == 0) {
                if (ImGui::IsWindowFocused(ImGuiFocusedFlags_ChildWindows) && ImGui::IsKeyPressed(ImGuiKey_Escape, false)) clearScatterRange(), deselectAll();
                if (hovered && !scatterPan_ && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                    scatterDrag_ = true, scatterRange_ = scatterRangeSelected_ = false;
                    scatterA_ = scatterB_ = selectionPoint();
                }
                if (scatterDrag_) {
                    // Both corners remain visible even if the plot is resized mid-drag.
                    scatterA_ = scatter_view::clampPoint(selectionLimits, scatterA_);
                    scatterB_ = selectionPoint();
                    if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                        // A click without a drag (under 4 px): the range and the ROIs selected let go 
                        const ImVec2 pa = ImPlot::PlotToPixels(scatterA_[0], scatterA_[1]), pb = ImPlot::PlotToPixels(scatterB_[0], scatterB_[1]);
                        scatterDrag_ = false, scatterRange_ = std::fabs(pa.x - pb.x) >= 4 * scale_ && std::fabs(pa.y - pb.y) >= 4 * scale_;
                        if (!scatterRange_) deselectAll();
                    }
                }
                if (scatterRange_ || scatterDrag_) {  // the range shaded
                    const ImVec2 a = ImPlot::PlotToPixels(scatterA_[0], scatterA_[1]), b = ImPlot::PlotToPixels(scatterB_[0], scatterB_[1]);
                    const ImVec2 lo2(std::min(a.x, b.x), std::min(a.y, b.y)), hi2(std::max(a.x, b.x), std::max(a.y, b.y));
                    ImPlot::PushPlotClipRect();
                    ImPlot::GetPlotDrawList()->AddRectFilled(lo2, hi2, IM_COL32(255, 140, 50, 50));
                    ImPlot::GetPlotDrawList()->AddRect(lo2, hi2, IM_COL32(255, 140, 50, 220));
                    ImPlot::PopPlotClipRect();
                }
            } else {
                // The polygon: a corner at each click; closed by a click on its first corner, a double-click, a right-click
                // or Enter (fewer than 3 corners: taken away); Esc takes it away, drawn or being drawn.
                const bool focused = ImGui::IsWindowFocused(ImGuiFocusedFlags_ChildWindows);
                const auto close = [&] {
                    if (poly_.size() >= 3) polyClosed_ = true;
                    else clearScatterRange();
                };
                if (focused && ImGui::IsKeyPressed(ImGuiKey_Escape, false)) clearScatterRange(), deselectAll();
                if (!polyClosed_ && !poly_.empty() && focused && (ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false))) close();
                if (hovered && !scatterPan_ && !polyClosed_ && !poly_.empty() && ImGui::IsMouseClicked(ImGuiMouseButton_Right)) close();
                else if (hovered && !scatterPan_ && !polyClosed_ && !poly_.empty() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                    if (poly_.size() >= 2) {  // (its first click put a corner here already)
                        const ImVec2 a = ImPlot::PlotToPixels(poly_.back()), b = ImPlot::PlotToPixels(poly_[poly_.size() - 2]);
                        if (std::hypot(a.x - b.x, a.y - b.y) < 3 * scale_) poly_.pop_back();
                    }
                    close();
                } else if (hovered && !scatterPan_ && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                    // Vertices require plot hover; also clamp to guard against edge rounding.
                    const auto p = selectionPoint();
                    const ImPlotPoint m(p[0], p[1]);
                    if (polyClosed_) {
                        // A click with a polygon closed: it and the ROIs selected let go ; the next click
                        // begins another
                        clearScatterRange(), deselectAll();
                    } else {
                        const ImVec2 mp = ImPlot::PlotToPixels(m);
                        const ImVec2 first = poly_.empty() ? mp : ImPlot::PlotToPixels(poly_.front());
                        if (poly_.size() >= 3 && std::hypot(mp.x - first.x, mp.y - first.y) < 9 * scale_) close();
                        else poly_.push_back(m);
                    }
                }
                if (!poly_.empty()) {
                    std::vector<ImVec2> pts;
                    for (const ImPlotPoint& q : poly_) pts.push_back(ImPlot::PlotToPixels(q));
                    ImDrawList* dl = ImPlot::GetPlotDrawList();
                    ImPlot::PushPlotClipRect();
                    const ImU32 line = IM_COL32(255, 140, 50, 230);
                    if (polyClosed_) {
                        dl->AddConcavePolyFilled(pts.data(), int(pts.size()), IM_COL32(255, 140, 50, 45));  // (concave ones too)
                        dl->AddPolyline(pts.data(), int(pts.size()), line, ImDrawFlags_Closed, 1.5f * scale_);
                    } else {
                        dl->AddPolyline(pts.data(), int(pts.size()), line, ImDrawFlags_None, 1.5f * scale_);
                        if (hovered) dl->AddLine(pts.back(), ImGui::GetMousePos(), IM_COL32(255, 140, 50, 140), 1.f * scale_);  // to the mouse
                    }
                    for (size_t k = 0; k < pts.size(); ++k)
                        dl->AddCircleFilled(pts[k], (k == 0 && !polyClosed_ ? 5.f : 3.f) * scale_, k == 0 && !polyClosed_ ? IM_COL32(255, 220, 120, 255) : line);
                    ImPlot::PopPlotClipRect();
                }
            }
            ImPlot::EndPlot();
        }
        const int previousMode = selectMode_;
        ImGui::RadioButton("Box##sel", &selectMode_, 0);
        tip("Drag a box across the plot; the selection stops at the plot edge", "グラフの上で四角をドラッグする。選択範囲はグラフの端まで");
        ImGui::SameLine();
        ImGui::RadioButton("Polygon##sel", &selectMode_, 1);
        tip("Click each vertex. Close with the first vertex, double-click, right-click or Enter. Esc clears the range.",
            "角を 1 つずつクリック。最初の角、ダブルクリック、右クリック、Enter で閉じる。Esc で範囲を消す");
        if (previousMode != selectMode_) clearScatterRange();
        ImGui::SameLine();
        ImGui::Checkbox("Select-auto", &scatterAutoSelect_);
        tip("Select the ROIs when a box or polygon is completed", "四角か多角形を描き終えたら、中の ROI を選ぶ");
        ImGui::SameLine();
        if (ImGui::SmallButton("Clear range##sc")) clearScatterRange(), deselectAll();

        const bool ranged = selectMode_ == 0 ? scatterRange_ : polyClosed_;
        if (ranged) {
            // Inside the polygon: a ray to +x crosses its edges an odd number of times (even-odd)
            const auto inPoly = [&](double x, double y) {
                bool in = false;
                for (size_t a = 0, b = poly_.size() - 1; a < poly_.size(); b = a++) {
                    const ImPlotPoint &pa = poly_[a], &pb = poly_[b];
                    if ((pa.y > y) != (pb.y > y) && x < (pb.x - pa.x) * (y - pa.y) / (pb.y - pa.y) + pa.x) in = !in;
                }
                return in;
            };
            for (int i = 0; i < n; ++i) {
                if (!drawn(i)) continue;
                const double x = X[size_t(i)], y = Y[size_t(i)];
                if (selectMode_ == 0 ? scatter_view::inBox(scatterA_, scatterB_, x, y) : inPoly(x, y)) range.push_back(i);
            }
        }
        const auto selectRange = [&] {
            selectRois(range, false);
            scatterRangeSelected_ = true;
        };
        if (ranged && scatterAutoSelect_ && !scatterRangeSelected_) selectRange();
        ImGui::BeginDisabled(range.empty());
        if (ImGui::SmallButton("Select##sc")) selectRange();
        ImGui::EndDisabled();
        const bool useRange = ranged && !scatterRangeSelected_;
        const bool canLabel = labelsValid_ && !job_.joinable() && (useRange ? !range.empty() : !select_.chosen.empty());
        ImGui::BeginDisabled(!canLabel);
        ImGui::SameLine();
        const bool cell = ImGui::SmallButton("Cell (G)##sc");
        ImGui::SameLine();
        const bool notCell = ImGui::SmallButton("Not a cell (B)##sc");
        ImGui::SameLine();
        const bool junk = ImGui::SmallButton("Junk (X)##sc");
        tip("Move the ROIs to Junk (X or Delete)", "ROI ? Junk ??? (X ??? Delete)");
        ImGui::EndDisabled();
        if (ranged) {
            ImGui::SameLine();
            ImGui::TextDisabled("%zu in range", range.size());
        }
        if (cell || notCell || junk) {
            if (cell || notCell) {
                labelWithOptionalRange(cell, useRange ? &range : nullptr);
            } else {
                if (useRange) selectRange();
                removeSelected();
                range.clear();
            }
        }
    }
    // The sorted measure's histogram ("when the table is sorted by a column such as prob, show that measure's
    // histogram under the table, with a cell / not a cell / all toggle; by default the mode chosen only"): of the cells, the not cells or
    // all ROIs of the plane, following the list's Cells / Not cells / All until changed here; the active ROI's value marked.
    void measureTip(int column) {
        if (*s2p::curation::columnTip(column,false)) tip(s2p::curation::columnTip(column,false),s2p::curation::columnTip(column,true));
    }
    void histogram() {
        using namespace s2p::curation;
        if (histShow_ != show_) histWhich_ = show_, histShow_ = show_;
        const char* names[ColumnCount];
        for (int c = 0; c < ColumnCount; ++c) names[c] = columnName(c);
        const int whichBefore = histWhich_;
        ImGui::RadioButton("Cells##h", &histWhich_, 0);
        ImGui::SameLine();
        ImGui::RadioButton("Not cells##h", &histWhich_, 1);
        ImGui::SameLine();
        ImGui::RadioButton("All##h", &histWhich_, 2);
        if (histWhich_ != whichBefore) histRangeSelected_ = false;
        tip("ROIs included in histogram (defaults to matching the table's Cells / Not cells / All filter)",
            "ヒストグラムに入れる ROI。既定は一覧の Cells / Not cells / All と同じ");
        std::vector<double> v;
        for (int i = 0; i < int(pd_.stat.size()); ++i)
            if (s2p::curation::inGroup(isCell(i), histWhich_)) {
                const double x = value(pd_.stat, pd_.iscell, i, sortColumn_);
                if (std::isfinite(x)) v.push_back(x);
            }
        ImGui::SameLine();
        ImGui::SetNextItemWidth(90 * scale_);
        ImGui::DragInt("##bins", &histBins_, 0.2f, 5, 300, "%d bins", ImGuiSliderFlags_AlwaysClamp);
        tip("Number of histogram bins", "ヒストグラムの区切りの数");
        ImGui::SameLine();
        ImGui::Checkbox("Select-auto##hist", &histAutoSelect_);
        tip("Select the ROIs in the range when it is drawn or its ends are moved", "範囲を引いたとき、端を動かしたときに、その中の ROI を選ぶ");
        ImGui::SameLine();
        ImGui::TextDisabled("%s, n %zu", names[sortColumn_], v.size());
        // A range ("choose a range on the histogram to select ROIs"): dragged across the plot, its ends dragged after;
        // Select puts its ROIs (of the histogram's Cells / Not cells / All) in the selection, for Cell / Not a cell / X.
        if (histCol_ != sortColumn_) histRange_ = histDrag_ = histRangeSelected_ = false, histCol_ = sortColumn_;
        if (histRange_) {
            const std::vector<int> in = inRange(pd_.stat, pd_.iscell, sortColumn_, histLo_, histHi_, histWhich_);
            ImGui::TextDisabled("%.4g - %.4g:", std::min(histLo_, histHi_), std::max(histLo_, histHi_));
            ImGui::SameLine();
            if (ImGui::SmallButton(fmt("Select %zu##hist", in.size()).c_str())) selectRois(in);
            tip("Select ROIs in this range (from the current Cells / Not cells / All filter) for batch Cell / Not a cell / X",
                "この範囲の ROI を選ぶ (いまのヒストグラムの Cells / Not cells / All から)。Cell / Not a cell / X がまとめてかかる");
            ImGui::SameLine();
            if (ImGui::SmallButton("Clear range##hist")) histRange_ = false;
        }
        if (v.empty()) return;
        // The range stays within the values there, 10 % of their span beyond each end (the axis fits
        // what is drawn, so a range dragged past the data kept running away).
        const auto [vmin, vmax] = std::minmax_element(v.begin(), v.end());
        const double pad = 0.1 * (*vmax - *vmin), least = *vmin - pad, most = *vmax + pad;
        const auto within = [&] { histLo_ = std::clamp(histLo_, least, most), histHi_ = std::clamp(histHi_, least, most); };
        if (ImPlot::BeginPlot("##hist", ImVec2(-1, -1), ImPlotFlags_NoLegend | ImPlotFlags_NoMenus | ImPlotFlags_NoTitle | ImPlotFlags_NoBoxSelect)) {
            ImPlot::SetupAxes(names[sortColumn_], "ROIs", ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
            ImPlot::PlotHistogram("##h", v.data(), int(v.size()), histBins_);  // Sturges was too coarse
            bool onEnd = false;  // an end's line under the mouse or held: no new range
            if (histRange_ && !histDrag_) {
                const ImVec4 c(1.f, 0.55f, 0.2f, 1.f);
                bool h0 = false, h1 = false, d0 = false, d1 = false;
                ImPlot::DragLineX(1, &histLo_, c, 2, ImPlotDragToolFlags_None, nullptr, &h0, &d0);
                ImPlot::DragLineX(2, &histHi_, c, 2, ImPlotDragToolFlags_None, nullptr, &h1, &d1);
                onEnd = h0 || h1 || d0 || d1;
                if (d0 || d1) within(), histRangeSelected_ = false;  // only an end being dragged: a range kept while other ROIs are shown stays as set
            }
            if (ImPlot::IsPlotHovered() && !onEnd && ImGui::IsMouseClicked(ImGuiMouseButton_Left))
                histDrag_ = true, histRange_ = histRangeSelected_ = false, histLo_ = histHi_ = ImPlot::GetPlotMousePos().x;
            if (histDrag_) {
                histHi_ = ImPlot::GetPlotMousePos().x;
                within();
                if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) histDrag_ = false, histRange_ = histLo_ != histHi_;
            }
            if (histRange_ || histDrag_) {  // the range shaded
                const ImPlotRect lim = ImPlot::GetPlotLimits();
                const ImVec2 a = ImPlot::PlotToPixels(std::min(histLo_, histHi_), lim.Y.Max), b = ImPlot::PlotToPixels(std::max(histLo_, histHi_), lim.Y.Min);
                ImPlot::PushPlotClipRect();
                ImPlot::GetPlotDrawList()->AddRectFilled(a, b, IM_COL32(255, 140, 50, 50));
                ImPlot::PopPlotClipRect();
            }
            const int a = select_.active;
            if (a >= 0 && a < int(pd_.stat.size())) {
                const double x = value(pd_.stat, pd_.iscell, a, sortColumn_);
                if (std::isfinite(x)) {
                    ImPlotSpec spec;
                    spec.LineColor = ImVec4(1, 1, 0.3f, 1);
                    spec.LineWeight = 2;
                    ImPlot::PlotInfLines("##active", &x, 1, spec);
                }
            }
            ImPlot::EndPlot();
        }
        // Select-auto (on by default, as the scatter plot's): the range's ROIs selected once it is drawn
        // or an end let go, and again when Cells / Not cells / All changes
        if (histAutoSelect_ && histRange_ && !histDrag_ && !histRangeSelected_ && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            selectRois(inRange(pd_.stat, pd_.iscell, sortColumn_, histLo_, histHi_, histWhich_), false);
            histRangeSelected_ = true;
        }
    }
    void movieTraceCursor(double rate) {
        if (bg_ != 6 || !movie_ || movie_->state != 1) return;

        // Seek on release so the plot's left-drag panning also works during playback.
        constexpr auto button = ImGuiMouseButton_Left;
        if (ImPlot::IsPlotHovered() && ImGui::IsMouseReleased(button) && !ImGui::IsMouseDragPastThreshold(button)) {
            const ImVec2 pos = ImPlot::GetPlotPos(), size = ImPlot::GetPlotSize();
            const ImRect plot(pos, ImVec2(pos.x + size.x, pos.y + size.y));
            if (plot.Contains(ImGui::GetIO().MouseClickedPos[button])) {
                const double frame = ImPlot::GetPlotMousePos(ImAxis_X1).x * rate;
                if (finiteBits(frame)) {
                    movieT_ = int(std::round(std::clamp(frame, 0.0, double(movie_->T - 1))));
                    moviePlaying_ = false;
                }
            }
        }
        const double time = movieT_ / rate;
        ImPlotSpec cursor;
        cursor.Flags = ImPlotItemFlags_NoLegend | ImPlotItemFlags_NoFit;
        cursor.LineColor = ImVec4(1.f, .75f, .24f, 1.f);
        cursor.LineWeight = 1.5f * scale_;
        ImPlot::PlotInfLines("##movieposition", &time, 1, cursor);
    }

    void traces() {
        if (job_.joinable() && jobKind_ == kAdd) {
            jobProgress(-1);
        } else if (!log_.empty() && jobKind_ == kAdd) {
            ImGui::TextDisabled("%s", log_.c_str());
        }
        const int sel = select_.active;
        if (sel < 0 || sel >= int(pd_.stat.size()) || pd_.T < 2) return;
        const TracePlotOptions opts = traceDisplayControls();
        const size_t T = size_t(pd_.T);
        xs_.resize(T);
        for (size_t t = 0; t < T; ++t) xs_[t] = float(double(t) / opts.rate);
        // As before: overlays selected ROIs in their colors (active first); F and c Fneu compares the active ROI.
        const bool pair = opts.signal == scatter_trace::Pair;
        constexpr int kMaxTraces = 32;
        std::vector<int> rois = {sel};
        if (!pair)
            for (int i : select_.chosen)
                if (i != sel && i >= 0 && i < int(pd_.stat.size()) && int(rois.size()) < kMaxTraces) rois.push_back(i);
        if (!pair && int(select_.chosen.size()) > kMaxTraces) {
            ImGui::TextDisabled("%d / %zu ROIs", kMaxTraces, select_.chosen.size());
        }
        if (pair) {
            ImGui::TextDisabled("Comparison: active ROI %d", sel);
            tip("Compare F and c Fneu of the active ROI; each goes through the selected baseline and filter separately.",
                "最後に選んだ ROI の F と c Fneu を比較。選んだ baseline とフィルターはそれぞれの曲線に適用する");
        }
        // The ROI's colour, lifted toward white when dark (blue and other dark colours hard to see on
        // the dark plot): luma (weighted sum of the sRGB values) at least 0.55, the hue kept.
        const auto colourOf = [&](int i) {
            uint8_t r, g, b;
            roiRgb(i, r, g, b);
            ImVec4 c(r / 255.f, g / 255.f, b / 255.f, 1.f);
            const float lum = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z, want = 0.55f;
            if (lum < want) {
                const float k = (want - lum) / std::max(1e-3f, 1.f - lum);
                c.x += (1 - c.x) * k, c.y += (1 - c.y) * k, c.z += (1 - c.z) * k;
            }
            return c;
        };
        std::vector<const DisplayedTrace*> traces;
        size_t readyCount = 0, failedCount = 0;
        if (opts.available) {
            for (int roi : rois) {
                const auto* tr = displayedTrace(roi, opts);
                traces.push_back(tr);
                if (tr) ++readyCount;
                else if (traceCache_.failed(roi)) ++failedCount;
            }
            if (readyCount < rois.size()) ImGui::TextDisabled("Trace processing: %zu / %zu ready%s", readyCount, rois.size(), failedCount ? " (some unavailable)" : "");
        }
        if (!opts.available) ImGui::TextDisabled("Selected signal unavailable");
        const ImVec2 avail = ImGui::GetContentRegionAvail();
        // Signal above, spks below: 0.4 / 0.6 of the height (spks too low at 0.6 / 0.4, twice its plot: its
        // time axis takes about half of a 0.4 share)
        if (opts.available && ImPlot::BeginPlot("##f", ImVec2(-1, std::max(80.f, avail.y * 0.4f)), ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect)) {
            ImPlot::SetupAxes(nullptr, opts.axisLabel.c_str(), ImPlotAxisFlags_NoTickLabels, ImPlotAxisFlags_AutoFit);
            ImPlot::SetupAxisLinks(ImAxis_X1, &x0_, &x1_);
            // The raw F of the active ROI, thin and light grey behind , on its own hidden y axis so the
            // processed signal keeps its scale
            const bool raw = !pair && hasTrace(pd_.F);
            if (raw) {
                ImPlot::SetupAxis(ImAxis_Y2, nullptr, ImPlotAxisFlags_NoTickLabels | ImPlotAxisFlags_NoTickMarks | ImPlotAxisFlags_NoGridLines |
                                                          ImPlotAxisFlags_NoLabel | ImPlotAxisFlags_AutoFit | ImPlotAxisFlags_Opposite);
                ImPlot::SetAxes(ImAxis_X1, ImAxis_Y2);
                ImPlotSpec grey;
                grey.LineColor = ImVec4(0.78f, 0.78f, 0.78f, 0.35f);
                grey.LineWeight = 1.f;
                ImPlot::PlotLine("F (raw)", xs_.data(), pd_.F.data() + size_t(sel) * T, int(T), grey);
                ImPlot::SetAxes(ImAxis_X1, ImAxis_Y1);
            }
            for (size_t k = 0; k < rois.size(); ++k) {
                const int i = rois[k];
                const auto* data = traces[k];
                if (!data) continue;
                if (pair) {
                    ImPlot::PlotLine(fmt("%.3g x Fneu", opts.c).c_str(), xs_.data(), data->comparison.data(), int(T));
                    ImPlot::PlotLine("F", xs_.data(), data->y.data(), int(T));
                } else {
                    ImPlotSpec spec;
                    spec.LineColor = colourOf(i);
                    ImPlot::PlotLine(fmt("ROI %d", i).c_str(), xs_.data(), data->y.data(), int(T), spec);
                }
            }
            movieTraceCursor(opts.rate);
            ImPlot::EndPlot();
        }
        // The lower plot is the original, unprocessed saved spikes for comparison; select spks above to filter them.
        if (hasTrace(pd_.spks) && ImPlot::BeginPlot("##s", ImVec2(-1, -1), ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect | ImPlotFlags_NoLegend)) {
            ImPlot::SetupAxes(opts.haveFs ? "Time [s]" : "Frame", "spks (raw)", 0, ImPlotAxisFlags_AutoFit);
            ImPlot::SetupAxisLinks(ImAxis_X1, &x0_, &x1_);
            for (int i : rois) {
                ImPlotSpec spec;
                if (rois.size() > 1) spec.LineColor = colourOf(i);
                ImPlot::PlotLine(fmt("spks %d", i).c_str(), xs_.data(), pd_.spks.data() + size_t(i) * T, int(T), spec);
            }
            movieTraceCursor(opts.rate);
            ImPlot::EndPlot();
        }
        if (xFor_ != plane_) xFor_ = plane_, x0_ = xs_.front(), x1_ = xs_.back();
    }

    // The image with the ROIs shown over it (and the pixel -> ROI map for picking).
    bool visible(int i) const {
        return s2p::curation::inGroup(isCell(i), show_) && (!selectedOnly_ || select_.has(i));
    }
    double colorValue(int i) const {
        return s2p::curation::value(pd_.stat, pd_.iscell, i, colorColumns_[color_]);
    }
    static void grayscale(const std::vector<float>& img, std::vector<uint32_t>& rgba, size_t pixels, double ql, double qh, float gamma,
                          const float* fixedLo = nullptr, const float* fixedHi = nullptr) {
        std::vector<float> s;
        if (!fixedLo) for (size_t i = 0; i < img.size(); i += 7) if (std::isfinite(img[i])) s.push_back(img[i]);
        float lo = fixedLo ? *fixedLo : 0, hi = fixedHi ? *fixedHi : 1;
        if (!s.empty()) {
            std::sort(s.begin(), s.end());
            lo = s[size_t(ql * double(s.size() - 1))], hi = std::max(lo + 1e-3f, s[size_t(qh * double(s.size() - 1))]);
        }
        rgba.resize(pixels);
        for (size_t i = 0; i < rgba.size(); ++i) {
            const float t = i < img.size() && std::isfinite(img[i]) ? (img[i] - lo) / (hi - lo) : 0;
            const float u = std::clamp(t, 0.f, 1.f);
            const int v = int((gamma == 1.f ? u : std::pow(u, gamma)) * 255);
            rgba[i] = IM_COL32(v, v, v, 255);
        }
    }
    // ---- The Movie background
    std::string movieKey() const {
        return outDir_ + "|" + std::to_string(plane_) + "|" + pd_.ops.value("run_id", std::string()) + "|" + std::to_string(pd_.T) + "|" +
               std::to_string(pd_.W) + "x" + std::to_string(pd_.H);
    }
    void stopMovie() {
        if (movie_) {
            {
                std::lock_guard<std::mutex> lk(movie_->mu);
                movie_->cancel = true;
            }
            movie_->cv.notify_all();
            movie_.reset();  // (its thread holds its own reference and ends)
        }
        moviePlaying_ = false;
        if (!movieFrame_.empty()) movieFrame_.clear(), dirty_ = true;
    }
    void startMovie() {
        const bool playing = moviePlaying_;
        stopMovie();
        moviePlaying_ = playing, movieLast_ = -1;  // wait for the source to open before starting the clock
        if (plane_ < 0 || pd_.W <= 0 || pd_.H <= 0 || pd_.T <= 0) return;
        auto job = std::make_shared<MovieJob>();
        job->key = movieKey(), job->W = pd_.W, job->H = pd_.H, job->T = pd_.T;
        movie_ = job;
        movieT_ = std::clamp(movieT_, 0, pd_.T - 1);
        const int planeNo = planeIndex();
        const fs::path results = neo2p::ioPath(fs::u8path(outDir_), 48);
        // The recording: a session's files from the result, else the one open here (as a ROI added reads it)
        const bool project = project_;
        const s2p::ProjectMovie plane(pd_);
        std::vector<fs::path> paths;
        nlohmann::json ops;
        if (!project) {
            paths = s2pview::sessionFiles(results);
            if (paths.empty()) paths = session_;
            ops = pd_.ops;
        }
        job->prog.set("Opening the movie", 0);
        std::thread([job, paths = std::move(paths), results, ops = std::move(ops), planeNo, project, plane] {
            auto src = std::make_shared<s2p::Source>();
            std::string report, err;
            bool ok = false;
            try {
                ok = project ? s2p::projectSource(plane, planeNo, *src, err)
                             : s2pview::prepareCorrelationSource(paths, results, ops, planeNo, *src, report, err, job->cancel, &job->prog,
                                                                true, s2pview::ResultView::Movie);
            } catch (const std::exception& e) {
                ok = false, err = e.what();
            }
            if (ok && (src->W != job->W || src->H != job->H || src->T != job->T))
                ok = false, err = fmt("the movie (%d x %d, %d frames) is not this result's (%d x %d, %d frames)", src->W, src->H, src->T, job->W, job->H, job->T);
            if (!ok) {
                job->err = job->cancel ? "" : err, job->state = 2;
                return;
            }
            if (report.find("result data.bin") != std::string::npos) job->note = "from the result's data.bin (recording not opened)";
            job->fs = src->fs;
            job->state = 1;
            s2pview::MovieFrameReader reader(*src,planeNo);
            std::vector<float> buf;
            for (;;) {
                int t, average;
                {
                    std::unique_lock<std::mutex> lk(job->mu);
                    job->cv.wait(lk, [&] { return job->cancel.load() || job->want != job->have || job->wantAverage != job->haveAverage; });
                    if (job->cancel) return;
                    t = job->want;
                    average = job->wantAverage;
                }
                bool got = false;
                try {
                    got = reader.read(t,average,buf,job->cancel);
                } catch (...) {
                }
                std::lock_guard<std::mutex> lk(job->mu);
                job->have = t, job->haveAverage = average;
                if (got) job->frame.swap(buf), job->readErr.clear();
                else job->frame.clear(), job->readErr = fmt("frame %d could not be read", t + 1);
                job->fresh = true;  // discard the previous frame on a failed read, too
            }
        }).detach();
    }
    // The Movie's row (under the background's): opening, then play / pause, the frame and the rate. Called every frame.
    void movieControls() {
        if (bg_ != 6) {
            if (movie_) stopMovie();
            return;
        }
        if (plane_ < 0 || !pd_.ops.is_object()) {  // (no result shown: none loaded, or a load failed)
            if (movie_) stopMovie();
            return;
        }
        if (job_.joinable() && jobKind_ == kRun) {  // (the result is being made again)
            if (movie_) stopMovie();
            ImGui::TextDisabled("Movie: waiting for the run to finish");
            return;
        }
        if (!movie_ || movie_->key != movieKey()) startMovie();
        if (!movie_) {
            ImGui::TextDisabled("Movie: no result in this plane");
            return;
        }
        MovieJob& m = *movie_;
        if (m.state == 0) {
            ImGui::TextDisabled("Movie: %s", m.prog.stage().c_str());
            ImGui::SameLine();
            if (ImGui::SmallButton("Cancel##movie")) stopMovie(), bg_ = 0, dirty_ = true;
            return;
        }
        if (m.state == 2) {
            ImGui::TextColored(ImVec4(1, .5f, .3f, 1), "Movie: %s", m.err.empty() ? "canceled" : m.err.c_str());
            ImGui::SameLine();
            if (ImGui::SmallButton("Retry##movie")) startMovie();
            return;
        }
        const int T = m.T;
        const double now = ImGui::GetTime();
        const double rate = movieFps_ > 0 ? double(movieFps_) : std::min(m.fs > 0 ? m.fs : 30., 30.);
        if (moviePlaying_) movieT_ = s2pview::advanceMovieFrame(movieT_, T, rate, now, movieLast_);
        if (ImGui::Button(moviePlaying_ ? "Pause##movie" : "Play##movie", ImVec2(60 * scale_, 0))) moviePlaying_ = !moviePlaying_, movieLast_ = now;
        ImGui::SameLine();
        ImGui::SetNextItemWidth(220 * scale_);
        int t = movieT_ + 1;
        if (ImGui::SliderInt("##movieframe", &t, 1, T, "frame %d")) movieT_ = std::clamp(t - 1, 0, T - 1), moviePlaying_ = false;
        ImGui::SameLine();
        ImGui::Text("/ %d", T);
        if (m.fs > 0) ImGui::SameLine(), ImGui::Text("(%.2f s)", movieT_ / m.fs);
        gui::sameLineIfFits(205 * scale_);
        ImGui::SetNextItemWidth(150 * scale_);
        float fps = float(rate);
        if (ImGui::SliderFloat("##moviefps", &fps, 1.f, 240.f, "%.1f fps",
                               ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp))
            movieFps_ = fps, movieLast_ = now;
        tip("Playback speed only. Intermediate frames are skipped when reading or drawing is slower.",
            "動画の再生速度。読み込みや描画が追いつかない場合は途中のフレームを飛ばします。");
        ImGui::SameLine();
        const bool autoRate = movieFps_ == 0;
        if (autoRate) ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
        if (ImGui::SmallButton("Auto##moviefps")) movieFps_ = 0, movieLast_ = now;
        if (autoRate) ImGui::PopStyleColor();
        tip("Use the recording rate up to 30 fps.", "記録のフレームレートに戻します（上限 30 fps）。");
        if (m.fs > 0) {
            gui::sameLineIfFits(148 * scale_);
            for (float speed : {0.5f,1.f,2.f,4.f}) {
                if (speed != 0.5f) ImGui::SameLine();
                const float target = std::clamp(float(speed*m.fs),1.f,240.f);
                if (ImGui::SmallButton(fmt("x%g##movie",speed).c_str())) movieFps_ = target, movieLast_ = now;
                tip(fmt("%gx recording rate (%.1f fps)",speed,target),fmt("記録速度の %g 倍（%.1f fps）",speed,target));
            }
        }
        gui::sameLineIfFits(215 * scale_);
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Average");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(150 * scale_);
        ImGui::SliderInt("##movieaverage", &movieAverage_, 1, s2pview::MovieFrameReader::maxAverage,
                         movieAverage_ > 1 ? "%d frames" : "1 frame (off)", ImGuiSliderFlags_AlwaysClamp);
        tip("Display only. Average the current frame and the previous N - 1 frames, skipping missing samples. ROI traces are unchanged.",
            "表示だけに適用します。今のフレームと直前の N − 1 枚を欠損値を除いて平均します。ROI の時系列は変わりません。");
        std::string readErr;
        {
            std::lock_guard<std::mutex> lk(m.mu);
            if (m.want != movieT_ || m.wantAverage != movieAverage_) {
                m.want = movieT_, m.wantAverage = movieAverage_;
                m.cv.notify_one();
            }
            if (m.haveAverage == movieAverage_ && (moviePlaying_ || m.have == movieT_)) {
                if (m.fresh) movieFrame_.swap(m.frame), m.fresh = false, dirty_ = true;
                readErr = m.readErr;
            }
        }
        if (!readErr.empty()) gui::sameLineIfFits(ImGui::CalcTextSize(readErr.c_str()).x), ImGui::TextColored(ImVec4(1, .5f, .3f, 1), "%s", readErr.c_str());
        else if (!m.note.empty()) gui::sameLineIfFits(ImGui::CalcTextSize(m.note.c_str()).x+10*scale_), ImGui::TextDisabled("(%s)", m.note.c_str());
    }
    // The Movie's fixed display range: black from the mean image, white from the max image (no flicker between frames).
    void movieRange(double ql, double qh, float& lo, float& hi) const {
        const auto quantile = [](const std::vector<float>& img, double q, float fallback) {
            std::vector<float> s;
            for (size_t i = 0; i < img.size(); i += 7) if (std::isfinite(img[i])) s.push_back(img[i]);
            if (s.empty()) return fallback;
            const size_t k = size_t(q * double(s.size() - 1));
            std::nth_element(s.begin(), s.begin() + std::ptrdiff_t(k), s.end());
            return s[k];
        };
        lo = quantile(pd_.meanImg, ql, 0.f);
        hi = std::max(lo + 1e-3f, quantile(pd_.maxImg.empty() ? pd_.meanImg : pd_.maxImg, qh, lo + 1.f));
    }
    void render() {
        dirty_ = false;
        const int W = pd_.W, H = pd_.H;
        static const std::vector<float> none;
        const bool movie = bg_ == 6 && movieFrame_.size() == size_t(W) * H;  // (the mean until its first frame is read)
        const std::vector<float>& img = bg_ == 3 ? none : movie ? movieFrame_ : bg_ == 5 ? maxMinImg_ : bg_ == 4 ? pd_.meanImgE : bg_ == 2 ? pd_.stdImg : bg_ == 1 ? pd_.maxImg : pd_.meanImg;
        const int b = std::clamp(bg_, 0, 6);  // (5: Max-Min, 6: Movie, each its own LUT)
        const double ql = std::clamp(double(lutLo_[b]) / 100, 0., 1.), qh = std::clamp(double(lutHi_[b]) / 100, 0., 1.);
        float movieLo = 0, movieHi = 1;
        if (bg_ == 6) movieRange(ql, qh, movieLo, movieHi);
        grayscale(img, rgba_, size_t(W) * H, ql, qh, 1.f / std::max(0.2f, lutGamma_[b]), bg_ == 6 ? &movieLo : nullptr, bg_ == 6 ? &movieHi : nullptr);
        // The colour range from every ROI of the plane, cells and not cells ("a yellow SNR among the not cells means
        // nothing if it is poor beside the cells'"): a colour means the same whichever list is shown.
        std::vector<double> values;
        if (color_)
            for (int i = 0; i < int(pd_.stat.size()); ++i)
                if (std::isfinite(colorValue(i))) values.push_back(colorValue(i));
        colorRange_ = !values.empty();
        colorLo_ = 0; colorHi_ = 1;
        if (colorRange_) {
            std::sort(values.begin(), values.end());
            const auto quantile = [&](double q) {
                const double p = q * (values.size() - 1);
                const size_t j = size_t(p), k = std::min(j + 1, values.size() - 1);
                return values[j] + (values[k] - values[j]) * (p - j);
            };
            colorLo_ = quantile(.05); colorHi_ = quantile(.95);
        }
        // As suite2p's GUI draws them ("suite2p's nice picture of the ROIs over the image"): each pixel shows
        // only the ROI on top (the lowest number), in its colour, as opaque as 0.75 lam / mean lam (lam over the ROI's sum,
        // the mean over every shown pixel), at most 1 over black (ROIs) or 1/2 over an image.
        map_.assign(size_t(W) * H, -1);
        std::vector<float> weight(size_t(W) * H, 0.f);
        double lamSum = 0;
        size_t lamCount = 0;
        for (int i = int(pd_.stat.size()) - 1; i >= 0; --i) {
            if (!showRois_ || !visible(i)) continue;
            const s2p::RoiStat& st = pd_.stat[size_t(i)];
            double sum = 0;
            for (float l : st.lam) sum += l;
            if (!(sum > 0)) sum = 1;
            for (size_t k = 0; k < st.xpix.size(); ++k) {
                if (st.xpix[k] < 0 || st.xpix[k] >= W || st.ypix[k] < 0 || st.ypix[k] >= H) continue;
                const size_t p = size_t(st.ypix[k]) * W + size_t(st.xpix[k]);
                const float l = k < st.lam.size() ? float(st.lam[k] / sum) : 0.f;
                map_[p] = i, weight[p] = l;
            }
            // A fainter halo is selectable, but never covers an actual fluorescence pixel.
            for (const auto& yx : st.somaOutlineExtra) {
                if (yx[0] < 0 || yx[0] >= H || yx[1] < 0 || yx[1] >= W) continue;
                const size_t p = size_t(yx[0]) * W + yx[1];
                if (map_[p] < 0) map_[p] = i, weight[p] = -1.f;
            }
        }
        for (size_t p = 0; p < map_.size(); ++p)
            if (map_[p] >= 0 && weight[p] > 1e-10f) lamSum += weight[p], ++lamCount;
        const float lamMean = lamCount ? float(lamSum / double(lamCount)) : 1.f, opacity = bg_ == 3 ? 1.f : 0.5f;
        std::vector<uint32_t> cols(pd_.stat.size(), 0);
        for (int i = 0; i < int(pd_.stat.size()); ++i) {
            if (!showRois_ || !visible(i)) continue;
            uint8_t r, g, b;
            roiRgb(i, r, g, b);
            if (color_) {
                const double v = colorValue(i);
                if (!std::isfinite(v)) r = g = b = 150;
                else {
                    const double t = colorHi_ > colorLo_ ? std::clamp((v - colorLo_) / (colorHi_ - colorLo_), 0.0, 1.0) : .5;
                    // A continuous blue / cyan / yellow map, also kept on selected ROIs .
                    const double rgb[5][3] = {{68, 1, 84}, {59, 82, 139}, {33, 145, 140}, {94, 201, 98}, {253, 231, 37}};
                    const double p = t * 4;
                    const int j = std::min(3, int(p));
                    const double f = p - j;
                    r = uint8_t(rgb[j][0] * (1 - f) + rgb[j + 1][0] * f);
                    g = uint8_t(rgb[j][1] * (1 - f) + rgb[j + 1][1] * f);
                    b = uint8_t(rgb[j][2] * (1 - f) + rgb[j + 1][2] * f);
                }
            } else if (!isCell(i)) {
                r = uint8_t(kNotCellColor.x * 255 + 0.5f), g = uint8_t(kNotCellColor.y * 255 + 0.5f), b = uint8_t(kNotCellColor.z * 255 + 0.5f);
            }
            cols[size_t(i)] = IM_COL32(r, g, b, 255);
        }
        for (size_t p = 0; p < map_.size(); ++p) {
            if (map_[p] < 0) continue;
            const uint32_t c = cols[size_t(map_[p])], q = rgba_[p];
            const float a = opacity * (weight[p] < 0 ? .28f : std::clamp(0.75f * weight[p] / lamMean, 0.f, 1.f));
            rgba_[p] = IM_COL32(uint8_t((q & 0xFF) * (1 - a) + (c & 0xFF) * a), uint8_t(((q >> 8) & 0xFF) * (1 - a) + ((c >> 8) & 0xFF) * a),
                                uint8_t(((q >> 16) & 0xFF) * (1 - a) + ((c >> 16) & 0xFF) * a), 255);
        }
        // The junk (shown): each removed ROI's outline, grey and dotted, the one clicked orange; junkMap_ for the clicks.
        junkMap_.clear();
        if (showJunk_ && !pd_.junk.stat.empty()) {
            junkMap_.assign(size_t(W) * H, -1);
            std::vector<uint8_t> jin;
            for (int j = int(pd_.junk.stat.size()) - 1; j >= 0; --j) {
                const DisplayPixels st(pd_.junk.stat[size_t(j)], W, H);
                if (st.xpix.empty()) continue;
                const int x0 = *std::min_element(st.xpix.begin(), st.xpix.end()), x1 = *std::max_element(st.xpix.begin(), st.xpix.end());
                const int y0 = *std::min_element(st.ypix.begin(), st.ypix.end()), y1 = *std::max_element(st.ypix.begin(), st.ypix.end());
                const int bw = x1 - x0 + 3, bh = y1 - y0 + 3;
                jin.assign(size_t(bw) * size_t(bh), 0);
                for (size_t k = 0; k < st.xpix.size(); ++k) jin[size_t(st.ypix[k] - y0 + 1) * bw + size_t(st.xpix[k] - x0 + 1)] = 1;
                const bool sel = j == junkSel_;
                for (size_t k = 0; k < st.xpix.size(); ++k) {
                    const int x = st.xpix[k], y = st.ypix[k];
                    if (x < 0 || x >= W || y < 0 || y >= H) continue;
                    junkMap_[size_t(y) * W + size_t(x)] = j;
                    const size_t c = size_t(y - y0 + 1) * bw + size_t(x - x0 + 1);
                    if (jin[c - 1] && jin[c + 1] && jin[c - size_t(bw)] && jin[c + size_t(bw)]) continue;  // inside
                    if (sel) rgba_[size_t(y) * W + size_t(x)] = IM_COL32(255, 150, 50, 255);
                    else if ((x + y) % 2 == 0) rgba_[size_t(y) * W + size_t(x)] = IM_COL32(160, 160, 160, 255);
                }
            }
        }
        // Class contours first. Selection is an independent overlay, active last, even when ROIs overlap.
        if (!color_)
            for (int i = 0; i < int(pd_.stat.size()); ++i) {
                if (!showRois_ || !visible(i) || isCell(i)) continue;
                const DisplayPixels st(pd_.stat[size_t(i)], W, H);
                const bool selected = select_.has(i) || i == select_.active;
                roi_selection_outline::boundary(st.xpix, st.ypix, W, H, [&](size_t p, const auto&, int) {
                    if (selected || map_[p] == i) rgba_[p] = cols[size_t(i)];
                });
            }
        std::vector<int> outline;
        for (int i = 0; i < int(pd_.stat.size()); ++i)
            if (showRois_ && select_.has(i) && i != select_.active && visible(i)) outline.push_back(i);
        if (select_.active >= 0 && select_.active < int(pd_.stat.size()) && showRois_ && visible(select_.active)) outline.push_back(select_.active);
        for (int i : outline) {
            const DisplayPixels st(pd_.stat[size_t(i)], W, H);
            const uint32_t col = i == select_.active ? IM_COL32(255, 255, 255, 255) : IM_COL32(255, 220, 0, 255);
            roi_selection_outline::paint(rgba_, st.xpix, st.ypix, W, H, col, !color_ && !isCell(i));
        }
        tex_.upload(rgba_, W, H);
    }

    // ------------------------------------------------------------------ the estimates 
    // The cell size (Auto): each chosen plane's mean image (the output's when run, else 200 frames read uncorrected), the
    // median of the planes' estimates that are not stuck at the smallest sizes (s2p::medianTrusted; 2026-11-01: a dim
    // delayed plane gave noise's 3.6 um); with the size of the cells found when there are some; on a thread.
    void estimateSize() {
        if (job_.joinable()) return;
        std::vector<int> ks;
        for (size_t i = 0; i < planeOn_.size(); ++i)
            if (planeOn_[i]) ks.push_back(int(i));
        if (ks.empty()) return void(sizeText_ = "Select a plane");
        jobErr_.clear(), cancel_ = false, jobKind_ = kSize, sizeUm_ = 0;
        const int xb = xbin_;
        job_ = gui::jobThread("Size estimate", [this](const std::string& e) { jobReport_.clear(), jobResult_ = e, jobDone_ = true; }, [this, ks, xb, paths = session_] {
            std::string err, text, cellsText;
            const size_t P = ks.size();
            std::vector<std::vector<float>> means(P);
            std::vector<int> Ws(P, info_.W / xb), Hs(P, info_.H);
            std::vector<double> uxs(P, info_.umPerPxX * xb), uys(P, info_.umPerPxY);
            std::vector<std::string> from(P, "output");
            std::vector<int> unread;  // planes without an output: read
            for (size_t j = 0; j < P; ++j) {
                s2p::PlaneData pd;
                std::string e;
                if (!s2p::loadPlane(neo2p::ioPath(fs::u8path(outDir_),48) / fs::u8path(fmt("plane%d", ks[j])), pd, e)) {
                    unread.push_back(int(j));
                    continue;
                }
                means[j] = pd.meanImg, Ws[j] = pd.W, Hs[j] = pd.H;
                if (pd.ops.contains("um_per_px")) uys[j] = pd.ops["um_per_px"][0].get<double>(), uxs[j] = pd.ops["um_per_px"][1].get<double>();
                int cells = 0;
                const double cd = pd.stat.empty() ? 0 : s2p::cellDiameterUm(pd, uxs[j], uys[j], cells);
                if (cells) cellsText += fmt("\n%s detected cells: %.1f µm (median of %d)", info_.planes[size_t(ks[j])].name.c_str(), cd, cells);
            }
            if (!unread.empty()) {
                s2p::Source src;
                std::string report;
                if (s2pview::prepareSession(paths, s2pview::Motion{s2pview::Motion::kNone, true, 128, {}}, src, report, err, cancel_, &prog_, xb)) {
                    const size_t px = size_t(src.W) * src.H;
                    std::vector<int> which;
                    for (int j : unread) which.push_back(ks[size_t(j)]);
                    std::vector<std::vector<double>> sum(unread.size(), std::vector<double>(px, 0.0));
                    std::vector<std::vector<int>> counts(unread.size(), std::vector<int>(px));
                    std::vector<std::vector<float>> buf(unread.size(), std::vector<float>(px));
                    std::vector<float*> ptr;
                    for (auto& b : buf) ptr.push_back(b.data());
                    const int n = std::min(200, src.T);
                    int got = 0;
                    prog_.set("Mean image", n);
                    for (int t = 0; t < n && !cancel_; ++t, ++prog_.done)
                        if (src.read(int(int64_t(t) * src.T / n), which, ptr, {}, true)) {
                            ++got;
                            for (size_t q = 0; q < unread.size(); ++q)
                                for (size_t i = 0; i < px; ++i) if (neo2p::core::finiteBits(buf[q][i])) sum[q][i] += buf[q][i], ++counts[q][i];
                        }
                    for (size_t q = 0; q < unread.size() && got; ++q) {
                        const size_t j = size_t(unread[q]);
                        means[j].resize(px), Ws[j] = src.W, Hs[j] = src.H, uxs[j] = src.umPerPxX, uys[j] = src.umPerPxY;
                        for (size_t i = 0; i < px; ++i) means[j][i] = counts[q][i] ? float(sum[q][i] / counts[q][i]) : std::numeric_limits<float>::quiet_NaN();
                        from[j] = fmt("%d frames", got);
                    }
                }
            }
            std::vector<s2p::SizeEstimate> per(P);
            for (size_t j = 0; j < P; ++j) {
                const std::string name = info_.planes[size_t(ks[j])].name;
                if (means[j].empty() || !s2p::estimateDiameter(means[j], Ws[j], Hs[j], uxs[j], uys[j], per[j])) {
                    text += fmt("\n%s: cannot estimate", name.c_str());
                    continue;
                }
                text += fmt("\n%s: %.1f µm (%.1f-%.1f, %d blobs in %s mean image)%s", name.c_str(), per[j].diameterUm, per[j].q25Um, per[j].q75Um,
                            per[j].blobs, from[j].c_str(), s2p::sizeTrusted(per[j]) ? "" : " noisy: excluded");
            }
            sizeUm_ = s2p::medianTrusted(per);
            text = (sizeUm_ > 0 ? fmt("%.1f µm", sizeUm_) : std::string("cannot estimate") + (err.empty() ? "" : ": " + err)) + text + cellsText;
            jobReport_ = text, jobResult_.clear();
            jobDone_ = true;
        });
    }
    // Auto-optimize and re-run: tau and the cell size from the open plane (the selected ROIs, else its cells), then Run.
    void autoOptimizeRun() {
        if (historyViewing()) return;
        if(!scanPlanReady() || scanPlan_->plan.options.filters.active() || (presetFilters_ && ro_.preprocessing.filters.active())) return;
        for(const auto& prompt:scanPlan_->plan.prompts)if(prompt.pending()){scanPrompt_=prompt;return;}
        if (plane_ < 0 || job_.joinable()) return;
        if (fsMissing()) return void(jobErr_ = kNoFsText);
        std::vector<int> selectedPlanes;
        for (size_t k = 0; k < planeOn_.size(); ++k)
            if (planeOn_[k]) selectedPlanes.push_back(int(k));
        if (selectedPlanes.empty()) return void(jobErr_ = "Select at least one plane");
        // tau and the size come from the plane shown, and the search is on it: it must be one of those run (review 2026-12-01)
        const int optimizePlane = planeIndex();
        if (std::find(selectedPlanes.begin(), selectedPlanes.end(), optimizePlane) == selectedPlanes.end())
            return void(jobErr_ = "Auto-optimize: check the plane shown (its ROIs give tau and the size, and the search is on it)");
        s2p::RunOptions options = ro_;
        double estimatedSize = sizeUm_;
        const bool sel = !select_.chosen.empty();
        std::vector<int> rois;
        if (sel) rois.assign(select_.chosen.begin(), select_.chosen.end());
        else
            for (int i = 0; i < int(pd_.stat.size()); ++i)
                if (isCell(i)) rois.push_back(i);
        std::string note = fmt("Auto-optimized from %zu %s of %s: ", rois.size(), sel ? "selected ROIs" : "cells", pd_.name.c_str());
        s2p::TauEstimate te;
        // An estimate out of 0.25 .. 5 s is not taken (0.16 s for jGCaMP7f, nine times the bins): the bins and
        // OASIS keep the tau they had
        constexpr double kTauLo = 0.25, kTauHi = 5.0;
        if (!rois.empty() && s2p::estimateTau(pd_, te, &rois)) {
            const double t = std::round(te.tau * 100) / 100;
            if (t >= kTauLo && t <= kTauHi) {
                note += fmt("tau %.2f -> %.2f s", options.tau, t);
                options.tau = t;
            } else {
                note += fmt("tau kept at %.2f s (the estimate, %.2f s, is out of %.2f .. %.2f s: check it with Estimate)", options.tau, t, kTauLo, kTauHi);
            }
        } else {
            note += fmt("tau kept at %.2f s (cannot estimate: %d large transients)", options.tau, te.events);
        }
        double ux = 1, uy = 1;
        pdUm(ux, uy);
        std::vector<double> d;
        for (int i : rois)
            if (i >= 0 && i < int(pd_.stat.size())) d.push_back(s2p::roiDiameterUm(pd_.stat[size_t(i)], ux, uy));
        std::sort(d.begin(), d.end());
        if (options.detect.method == neo2p::DetectMethod::NeoSoma) {
            note += fmt("; NeoSoma diameter kept at %.0f x %.0f px (outer cell-body size)", options.detect.diameter[0], options.detect.diameter[1]);
        } else if (!d.empty() && d[d.size() / 2] > 0) {
            const double um = d[d.size() / 2];
            const s2p::AutoSettings a = s2p::autoSettings(um, umY(), umX());
            if (options.detect.method == neo2p::DetectMethod::Lccd) {
                note += fmt("\nEstimated cell size %.1f µm, min_size %.1f µm", um, a.minDiameterUm);
            } else {
                note += fmt("; size %.1f µm: diameter %.0f x %.0f -> %.0f x %.0f px, spatial_scale %d, min_size %.1f µm", um, options.detect.diameter[0],
                            options.detect.diameter[1], a.diameterPx[0], a.diameterPx[1], a.spatialScale, a.minDiameterUm);
                options.detect.diameter[0] = a.diameterPx[0], options.detect.diameter[1] = a.diameterPx[1];
                options.detect.spatialScale = a.spatialScale;
                note += fmt(", spatial_hp_detect %d -> %d px", options.detect.highpassNeuropil, a.spatialHpDetect);
                options.detect.highpassNeuropil = a.spatialHpDetect, options.detect.lccdRadius = 0;  // (as Use: )
            }
            options.minDiameterUm = a.minDiameterUm;
            estimatedSize = um;
        } else {
            note += "; size kept (cannot estimate)";
        }
        optNote_ = std::move(note);
        errorlog::write("neo2p-view", "extraction: " + optNote_);
        startRun(std::move(options), optimizePlane, estimatedSize);
    }
    // Make classifier from this run: fitted to every plane's ROIs and labels of the output, written into its folder.
    void makeClassifier() {
        if (historyViewing()) return;
        std::vector<s2p::RoiStat> stat;
        std::vector<double> iscell;
        std::string err;
        for (const fs::path& d : planes_) {
            s2p::PlaneData p;
            if (!s2p::loadPlane(d, p, err)) return void(clsNote_ = "Cannot make a classifier: " + err);
            for (size_t i = 0; i < p.stat.size() && 2 * i + 1 < p.iscell.size(); ++i)
                stat.push_back(p.stat[i]), iscell.push_back(p.iscell[2 * i]), iscell.push_back(p.iscell[2 * i + 1]);
        }
        neo2p::Classifier c;
        if (!c.fit(stat, iscell, {"skew", "compact", "npix_norm", "snr"}, err)) return void(clsNote_ = err);
        const std::string file = (neo2p::ioPath(fs::u8path(outDir_),48) / "neo2p_classifier.json").u8string();
        if (!c.save(file, outDir_, int(stat.size()), err)) return void(clsNote_ = err);
        const std::vector<double> again = c.run(stat);
        size_t cells = 0, same = 0;
        for (size_t i = 0; i < stat.size(); ++i) cells += iscell[2 * i] > 0.5, same += (again[2 * i] > 0.5) == (iscell[2 * i] > 0.5);
        classifier_ = file;
        clsNote_ = fmt("Classifier from %zu ROIs (%zu cells, %zu not cells, %zu plane%s); it gives %.1f %% of them their label. Written: %s", stat.size(), cells,
                       stat.size() - cells, planes_.size(), planes_.size() == 1 ? "" : "s", 100.0 * double(same) / double(stat.size()), file.c_str());
        errorlog::write("neo2p-view", "extraction: " + clsNote_);
    }
    bool loadRichClassifier(const std::string& file) {
        stopMeasures();
        if (file.empty()) {
            richClassifier_.reset();
            richNote_.clear();
        } else {
            auto classifier = std::make_unique<neo2p::Classifier>();
            std::string err;
            if (!classifier->load(file, err)) return richNote_ = err, false;
            const auto& keys = s2p::neoProbClassifierKeys();
            if (!std::is_permutation(keys.begin(), keys.end(), classifier->keys.begin(), classifier->keys.end()))
                return richNote_ = "NeoProb expects the 11-feature classifier: " + file, false;
            richClassifier_ = std::move(classifier);
            richNote_ = "NeoProb classifier: " + file;
        }
        if (std::all_of(pd_.stat.begin(), pd_.stat.end(), [](const auto& st) { return st.measured; }))
            s2p::computeNeoProb(pd_, richClassifier_.get());
        dirty_ = true;
        return true;
    }
    void makeRichClassifier() {
        if (historyViewing()) return;
        std::vector<s2p::RoiStat> stat;
        std::vector<double> labels;
        std::string err;
        for (const fs::path& dir : planes_) {
            s2p::PlaneData p;
            if (!s2p::loadPlane(dir, p, err)) return void(richNote_ = err);
            s2p::roiMeasures(p);
            stat.insert(stat.end(), std::make_move_iterator(p.stat.begin()), std::make_move_iterator(p.stat.end()));
            labels.insert(labels.end(), p.iscell.begin(), p.iscell.end());
        }
        neo2p::Classifier classifier;
        if (!classifier.fit(stat, labels, s2p::neoProbClassifierKeys(), err)) return void(richNote_ = err);
        const std::string file = (neo2p::ioPath(fs::u8path(outDir_),48) / "neo2p_rich_classifier.json").u8string();
        if (!classifier.save(file, outDir_, int(stat.size()), err)) return void(richNote_ = err);
        loadRichClassifier(file);
    }
    // The cell size from the selected ROIs: the median of their diameters (roiDiameterUm, at the open plane's pixel size).
    void estimateSizeSelected() {
        if (plane_ < 0 || select_.chosen.empty()) return;
        double ux = 1, uy = 1;
        pdUm(ux, uy);
        std::vector<double> d;
        for (int i : select_.chosen)
            if (i >= 0 && i < int(pd_.stat.size())) d.push_back(s2p::roiDiameterUm(pd_.stat[size_t(i)], ux, uy));
        if (d.empty()) return;
        std::sort(d.begin(), d.end());
        const auto q = [&](double f) { return d[std::min(d.size() - 1, size_t(f * double(d.size())))]; };
        sizeUm_ = q(0.5);
        sizeText_ = fmt("%.1f µm (%.1f-%.1f, %zu selected ROIs, %s)", sizeUm_, q(0.25), q(0.75), d.size(), pd_.name.c_str());
    }
    // tau: from the open plane's cells (their large transients' decays).
    // selected: from the selected ROIs alone .
    void estimateTauNow(bool selected) {
        s2p::TauEstimate te;
        if (plane_ < 0) return void(tauText_ = "Open a result (right)");
        const std::vector<int> rois(select_.chosen.begin(), select_.chosen.end());
        if (selected && rois.empty()) return void(tauText_ = "Select ROIs (right)"), void(tauEst_ = 0);
        if (!s2p::estimateTau(pd_, te, selected ? &rois : nullptr))
            return void(tauText_ = fmt("Cannot estimate (%d large transients%s)", te.events, selected ? fmt(" in the %d selected ROIs", te.cells).c_str() : "")), void(tauEst_ = 0);
        tauEst_ = te.tau;
        const char* group = selected ? "selected ROIs" : "cells";
        const std::string pop = te.perCell
            ? fmt("IQR %.2f-%.2f across %d %s' medians; %d transients of 6-20 SD in %d %s",
                  te.q25, te.q75, te.usedCells, selected ? "selected ROI" : "cell", te.used, te.cells, group)
            : fmt("IQR %.2f-%.2f across %d transients of 6-20 SD in %d %s",
                  te.q25, te.q75, te.used, te.cells, group);
        tauText_ = fmt("%.2f s (%s, %s)\n1/e by amplitude: 6-10 SD %.2f s (%d), 10-20 %.2f s (%d), 20-40 %.2f s (%d), 40+ %.2f s (%d)",
                       te.tau, pop.c_str(), pd_.name.c_str(), te.classTau[0], te.classN[0], te.classTau[1], te.classN[1],
                       te.classTau[2], te.classN[2], te.classTau[3], te.classN[3]);
    }
    // spks again with tau, every plane of the output (cheap: F / Fneu kept).
    void redeconvolveAll() {
        if (historyViewing()) return;
        std::string err;
        int n = 0;
        if (!s2p::redeconvolvePlanes(planeRuns_, ro_.tau, n, err))
            err=fmt("Re-deconvolve stopped after %d plane(s): ",n)+(err.empty()?"save failed":err);
        log_ = err.empty() ? fmt("Recomputed spks with tau %.2f s (%d plane%s)", ro_.tau, n, n == 1 ? "" : "s") : "";
        clearRunLog();
        jobErr_ = err;
        if (n > 0 && plane_ >= 0) openPlane(plane_);
    }

    int xbin_ = 1;  // x binned by this for the run (2: the RCaMP3 settings' square pixels)
    bool xSquare_ = false;  // xbin_ from the recording's pixel size (squareXbin)
    int squareXbin() const { return std::clamp(int(std::lround(info_.umPerPxY / info_.umPerPxX)), 1, 4); }  // nearest to square pixels
    // The settings counted in the run's x pixels (diameter x, the left / right margins) keep their size when x is binned
    // differently . xBase_: them in the recording's own x pixels, unrounded, so that going to 1/4 and
    // back gives the same numbers; xSet_: what was last written from it (a value that differs was edited or set by
    // Auto / a preset since: the base is taken from it).
    double xBase_[3] = {0, 0, 0}, xSet_[3] = {-1, -1, -1};
    // spatial_scale the same way (counted again when x changes): a cell's px (the pixels' mean) halve
    // when x is binned by 4, one step of the scale (3 x 2^scale px). sBase_: the scale for x not binned, unrounded;
    // 0 (estimated in the run) stays 0.
    double sBase_ = 0;
    int sSet_ = -1;
    static double scaleShift(double f) { return 0.5 * std::log2(std::max(1e-9, f)); }  // the px mean x f: this many steps
    static int scaleOf(double s) { return std::clamp(int(std::lround(std::clamp(s, 0.0, 8.0))), 1, 4); }
    void readX(double v[3]) const { v[0] = ro_.detect.diameter[1], v[1] = ro_.margin[2], v[2] = ro_.margin[3]; }
    void syncXBase() {
        double v[3];
        readX(v);
        for (int i = 0; i < 3; ++i)
            if (v[i] != xSet_[i]) xBase_[i] = v[i] * xbin_, xSet_[i] = v[i];
        if (ro_.detect.spatialScale != sSet_) sBase_ = ro_.detect.spatialScale + scaleShift(xbin_), sSet_ = ro_.detect.spatialScale;
    }
    static int px(double v) { return int(std::lround(std::clamp(v, 0.0, 1e6))); }  // a px count (a broken scale cannot overflow)
    void writeX() {
        ro_.detect.diameter[1] = std::max(1, px(xBase_[0] / xbin_));
        ro_.margin[2] = px(xBase_[1] / xbin_), ro_.margin[3] = px(xBase_[2] / xbin_);
        readX(xSet_);
        if (ro_.detect.spatialScale > 0) ro_.detect.spatialScale = scaleOf(sBase_ - scaleShift(xbin_));
        sSet_ = ro_.detect.spatialScale;
    }
    void forgetX() { std::fill(std::begin(xSet_), std::end(xSet_), -1.0), sSet_ = -1; }  // xbin_ and the settings were set together
    void setXbin(int n) {
        if (n == xbin_) return;
        syncXBase();
        xbin_ = n;
        writeX();
    }
    // The recordings changed (info_, was old): Square follows the new first recording's pixels, 1/1 where it has none (a
    // number chosen by hand stays); where both give their pixel size, the px settings keep their um.
    void squareForInfo(const s2pview::Info& old) {
        syncXBase();
        if (old.scaleKnown && info_.scaleKnown) {
            const double fy = old.umPerPxY / info_.umPerPxY, fx = old.umPerPxX / info_.umPerPxX;
            ro_.detect.diameter[0] = std::max(1, px(ro_.detect.diameter[0] * fy));
            ro_.margin[0] = px(ro_.margin[0] * fy), ro_.margin[1] = px(ro_.margin[1] * fy);
            for (double& v : xBase_) v *= fx;
            sBase_ += scaleShift(fx * fy);
        }
        if (xSquare_) xSquare_ = info_.scaleKnown, xbin_ = xSquare_ ? squareXbin() : 1;
        writeX();
    }
    // The RCaMP3 preset. Its px counts (diameter 10, margins 20 / 4 / 16 / 16) are for its 1.39 um pixels (512 x 512,
    // x halved): where the recording gives its pixel size, the same um in this run's pixels (x binned to square); else
    // the counts as they are, x not binned.
    void rcamp3(bool gcamp7f = false) {  // (or the jGCaMP7f preset: the same px counts' handling)
        gcamp7f ? s2p::jgcamp7fPreset(ro_, xbin_) : s2p::rcamp3Preset(ro_, xbin_);
        classifier_ = neo2p::compatibleClassifier(ro_.detect.method, classifier_, classifierBeforeSoma_);
        xSquare_ = info_.scaleKnown, xbin_ = xSquare_ ? squareXbin() : 1;
        forgetX();
        if (!xSquare_) return;
        // the x settings and the scale from their unrounded values (so that another x gives what the preset would there)
        const double fy = kPresetUm / umY(), fx = kPresetUm / umX();
        ro_.detect.diameter[0] = std::max(1, px(ro_.detect.diameter[0] * fy));
        ro_.margin[0] = px(ro_.margin[0] * fy), ro_.margin[1] = px(ro_.margin[1] * fy);
        xBase_[0] = ro_.detect.diameter[1] * fx * xbin_, xBase_[1] = ro_.margin[2] * fx * xbin_, xBase_[2] = ro_.margin[3] * fx * xbin_;
        sBase_ = ro_.detect.spatialScale + scaleShift(fx * fy) + scaleShift(xbin_);
        writeX();
    }
    // A preset's classifier: the first of these beside the exe, then the first of them in ~/.neo2p (neo2p::classifierFolders;
    // a macOS app's exe is inside its bundle); none there: left as it is.
    void presetClassifier(std::initializer_list<const char*> names) {
        // Keep the preset's previous classifier available when switching back to Suite2p.
        const bool soma = !project_ && ro_.detect.method == neo2p::DetectMethod::NeoSoma;
        auto& fallback = soma ? classifierBeforeSoma_ : classifier_;
        if (soma) classifier_ = neo2p::kSomaClassifier;
        std::error_code ec;
        for (const fs::path& d : neo2p::classifierFolders(exeDir()))
            for (const char* n : names)
                if (fs::exists(d / n, ec)) return void(fallback = (d / n).u8string());
        // none of them: suite2p's, built in, where suite2p's was asked for 
        for (const char* n : names)
            if (std::string(n) == "neo2p_classifier.json") return void(fallback = neo2p::kBuiltinClassifier);
    }
    static constexpr double kPresetUm = 1.39;  // the preset's pixel [um]
    double umX() const { return info_.umPerPxX * xbin_; }  // the run's pixels
    double umY() const { return info_.umPerPxY; }
    // The open result's pixels (its ops.json; before 2026-10-30: the recording's).
    void pdUm(double& ux, double& uy) const {
        ux = info_.umPerPxX, uy = info_.umPerPxY;
        if (pd_.ops.contains("um_per_px")) uy = pd_.ops["um_per_px"][0].get<double>(), ux = pd_.ops["um_per_px"][1].get<double>();
        if (!(ux > 0) || !std::isfinite(ux)) ux = 1;
        if (!(uy > 0) || !std::isfinite(uy)) uy = 1;
    }
    // A ROI's size as read out under the mouse: its cell body's equivalent diameter (roiDiameterUm,
    // what Min size compares) in the result's own pixels.
    std::string sizeOf(const s2p::RoiStat& st) const {
        double ux, uy;
        pdUm(ux, uy);
        return fmt("%.1f µm", s2p::roiDiameterUm(st, ux, uy));
    }
    // Planes by frame for every recording ticked, then the session again and its planes shown.
    void setPlanesByFrame(int n) {
        if (job_.joinable()) return;
        std::string err;
        // the recordings ticked (not session_: with ones ticked that cannot be joined it is the last that could)
        std::vector<fs::path> ticked;
        for (size_t i = 0; i < found_.size() && i < foundOn_.size(); ++i)
            if (foundOn_[i]) ticked.push_back(found_[i].path);
        if (ticked.empty()) ticked = session_;
        if (!s2pview::setPlanesByFrame(ticked, n, err)) return void(sessionErr_ = err);
        sessionChanged();
        if (sessionErr_.empty()) startPreview();
    }
    // Each plane's mean image as the session is split now (100 frames over the whole of it, uncorrected), on a thread.
    // corrected (Define area): with the recording's cached motion table when there is one and Registration is not None.
    void startPreview(bool corrected = false) {
        if (job_.joinable()) return;
        jobErr_.clear(), cancel_ = false, jobKind_ = kPreview, previewN_ = 0;
        previewCorrected_ = corrected && info_.motionFile && mc_.mode != s2pview::Motion::kNone;
        previewNames_.clear();
        for (const s2p::PlaneSpec& p : info_.planes) previewNames_.push_back(p.name);
        job_ = gui::jobThread("Preview", [this](const std::string& e) { jobReport_.clear(), jobResult_ = e, jobDone_ = true; }, [this, paths = session_, useMotion = previewCorrected_] {
            std::string err, report;
            s2p::Source src;
            std::vector<std::vector<float>> means;
            if (s2pview::prepareSession(paths, s2pview::Motion{useMotion ? s2pview::Motion::kAuto : s2pview::Motion::kNone, true, 128, {}}, src, report, err, cancel_, &prog_, 1)) {
                const size_t P = std::min(src.planes.size(), size_t(kMaxPreview)), px = size_t(src.W) * src.H;
                std::vector<int> which;
                for (size_t k = 0; k < P; ++k) which.push_back(int(k));
                std::vector<std::vector<double>> sum(P, std::vector<double>(px, 0.0));
                std::vector<std::vector<int>> counts(P, std::vector<int>(px));
                std::vector<std::vector<float>> buf(P, std::vector<float>(px));
                std::vector<float*> ptr;
                for (auto& b : buf) ptr.push_back(b.data());
                const int n = std::min(100, src.T);
                int got = 0;
                prog_.set("Mean image", n);
                for (int t = 0; t < n && !cancel_; ++t, ++prog_.done)
                    if (src.read(int(int64_t(t) * src.T / n), which, ptr, {}, true)) {
                        ++got;
                        for (size_t k = 0; k < P; ++k)
                            for (size_t i = 0; i < px; ++i) if (neo2p::core::finiteBits(buf[k][i])) sum[k][i] += buf[k][i], ++counts[k][i];
                    }
                if (!got) err = "Cannot read frames";
                means.assign(P, std::vector<float>(px));
                for (size_t k = 0; k < P && got; ++k)
                    for (size_t i = 0; i < px; ++i) means[k][i] = counts[k][i] ? float(sum[k][i] / counts[k][i]) : 0.f;
                previewW_ = src.W, previewH_ = src.H;
            }
            previewMeans_ = err.empty() ? std::move(means) : std::vector<std::vector<float>>{};
            jobReport_.clear(), jobResult_ = err;
            jobDone_ = true;
        });
    }
    // The planes' mean images side by side (where the result would be), each as large as fits.
    void previews() {
        if (previewN_ <= 0 || previewW_ <= 0 || previewH_ <= 0) return;
        const ImVec2 avail = ImGui::GetContentRegionAvail();
        const float gap = ImGui::GetStyle().ItemSpacing.x, line = ImGui::GetTextLineHeightWithSpacing();
        // on screen in the recording's proportions (its pixels are not always square)
        const double aspect = (previewH_ * info_.umPerPxY) / std::max(1e-9, previewW_ * info_.umPerPxX);
        float w = (avail.x - gap * float(previewN_ - 1)) / float(previewN_);
        w = std::max(32.f, std::min(w, (avail.y - line) / float(aspect)));
        for (int k = 0; k < previewN_; ++k) {
            if (k) ImGui::SameLine();
            ImGui::BeginGroup();
            ImGui::TextUnformatted(k < int(previewNames_.size()) ? previewNames_[size_t(k)].c_str() : "");
            ImGui::Image(ImTextureID(previewTex_[k].srv), ImVec2(w, w * float(aspect)));
            ImGui::EndGroup();
        }
    }
    enum { kRun, kAdd, kSize, kPreview };
    static constexpr int kMaxPreview = 16;
    gui::Texture previewTex_[kMaxPreview];
    int previewN_ = 0, previewW_ = 0, previewH_ = 0;
    std::vector<std::vector<float>> previewMeans_;  // from the thread, made textures when it is done
    std::vector<std::string> previewNames_;
    std::string sizeText_, tauText_;
    std::string optNote_, clsNote_;  // what Auto-optimize and re-run changed; what Make classifier from this run wrote
    std::optional<s2p::RunOptions> autoRunOptions_;
    double autoRunSize_ = 0;
    s2p::OptimizeResult jobOptimization_;
    double sizeUm_ = 0, tauEst_ = 0;
    std::string minNote_;  // what Apply (min_size) did
    fs::path path_;
    s2pview::Info info_;
    std::string openErr_;
    // A suite2p project open instead of a recording (openProject): its folder, what was read of it, and whether the
    // plane shown has suite2p's registered movie (for a ROI added).
    bool project_ = false, projectMovie_ = false;
    int movieFor_ = -2;
    fs::path projectRoot_, projectPlane_;  // (the plane the path named, shown first)
    int projectDemoStep_ = 0;
    std::string projectReport_, projectErr_;
    // The session: the recordings joined (one: a recording by itself), those offered with their ticks,
    // the folder they are in, and how many folders down a folder was searched.
    static constexpr int kMaxLevels = 3;
    std::vector<fs::path> session_;
    std::vector<s2pview::Found> found_;
    std::vector<char> foundOn_;
    fs::path container_;
    int maxLevel_ = 1, levels_ = 1;
    bool askLevels_ = false;
    std::string sessionErr_, levelsErr_;
    float scale_ = 1;
    std::vector<char> planeOn_;
    s2pview::Motion mc_;
    s2p::RunOptions ro_;
    // Most ROIs reuse their extraction coordinates directly. For a grown neoSoma
    // footprint only, append the geometric pixels for outlines, previews and zoom.
    struct DisplayPixels {
        std::vector<int> xs, ys;
        const std::vector<int>& xpix;
        const std::vector<int>& ypix;
        DisplayPixels(const s2p::RoiStat& r, int w, int h)
            : xpix(r.somaOutlineExtra.empty() ? r.xpix : xs), ypix(r.somaOutlineExtra.empty() ? r.ypix : ys) {
            if (r.somaOutlineExtra.empty()) return;
            xs = r.xpix;
            ys = r.ypix;
            for (auto p : r.somaOutlineExtra)
                if (p[0] >= 0 && p[0] < h && p[1] >= 0 && p[1] < w) xs.push_back(p[1]), ys.push_back(p[0]);
        }
        DisplayPixels(const DisplayPixels&) = delete;
    };

    bool planeHasSomaScores() const {
        return std::any_of(pd_.stat.begin(), pd_.stat.end(),
                           [](const auto& st) { return neo2p::core::finiteBits(st.somaScore); });
    }

    void rememberClassifier(neo2p::DetectMethod next) {
        using Method = neo2p::DetectMethod;
        if (ro_.detect.method == next || (next != Method::NeoSoma && next != Method::NeoSomaCnn)) return;
        if (!neo2p::detectorClassifier(classifier_) && !(ro_.detect.method == Method::NeoSomaCnn && classifier_.empty()))
            classifierBeforeSoma_ = classifier_;
    }

    void setCnnClassifier(bool enabled) {
        if (enabled && !classifier_.empty() && !neo2p::detectorClassifier(classifier_)) classifierBeforeSoma_ = classifier_;
        classifier_ = enabled ? neo2p::kCnnClassifier : "";
    }
    void cnnClassifierTip() {
        tip(fmt("Keep up to 50%% more proposals for review. After extraction, score each candidate using the CNN, mask and "
                "fluorescence traces. Primary ROIs with Prob >= %.2f start as Cell. Additional diameters start in Not cells.", neo2p::cnn::cell_fit::threshold),
            fmt("候補を約 1.5 倍まで広げ、抽出後に CNN の得点、形状、蛍光波形で判定します。"
                "基準径で Prob が %.2f 以上なら Cell、別の直径から追加した候補は Not cells から始めます。", neo2p::cnn::cell_fit::threshold));
    }
    bool cnnClassifierOption(bool& enabled) {
        const bool changed = ImGui::Checkbox("Use CNN classifier", &enabled);
        cnnClassifierTip();
        return changed;
    }
    void scaleOption(bool& enabled) {
        ImGui::Checkbox("Search +/-15% soma diameter", &enabled);
        tip("Search at the reference diameter and two nearby sizes. Extra candidates start in Not cells. "
            "The Scale column shows each ROI's diameter offset. CNN uses the training scale as reference.",
            "基準径と、その前後 15% の大きさで検出します。追加分は Not cells から始まり、"
            "ROI 一覧の Scale 列で基準径との差を確認できます。CNN の基準は学習時のスケールです。");
    }
    void wandOption(bool& enabled) {
        ImGui::Checkbox("Refine contours with Magic wand", &enabled);
        tip("On by default. Before extracting traces, adjust near-circular masks using the mean and temporal deviation images. "
            "Keeps the centre and avoids new overlaps.",
            "既定はオンです。波形の抽出前に、平均画像と時間標準偏差画像を使って円に近い ROI の輪郭を補正します。"
            "中心を保ち、新たに重なる補正は行いません。");
    }
    void cnnDeviceCombo(neo2p::CnnDevice& device, const char* label) {
        static constexpr const char* devices[] = {"Auto (GPU / CPU)", "CPU", "GPU (OpenCL)"};
        int index = int(device);
        ImGui::SetNextItemWidth(200 * scale_);
        if (ImGui::Combo(label, &index, devices, IM_ARRAYSIZE(devices))) device = neo2p::CnnDevice(index);
        tip("Auto uses an OpenCL GPU if available and retries on CPU if needed. GPU requires a compatible driver. "
            "The run log shows the device used for CNN inference.",
            "Auto は対応する GPU を使い、利用できない場合は CPU で再実行します。GPU 指定には OpenCL 対応ドライバーが必要です。"
            "CNN の推論に使ったデバイスを実行ログに記録します。");
    }

    void somaClassifierTip() {
        tip("Uses the shape, local contrast and time course of each neoSoma ROI. Trained on Neurofinder labels and simulated PMT noise. "
            "Sets the initial Cell label and score. All ROIs stay available for review.",
            "Neurofinder の正解ラベルと PMT 模擬ノイズで学習した分類器です。形状、局所コントラスト、時間変化から "
            "Cell の初期判定とスコアを付けます。すべての ROI を後で見直せます。");
    }

    static constexpr const char* kDetectorNames[] = {"Suite2p", "LCCD (fast soma)", "Hybrid (Suite2p + LCCD) (beta)", "neoSoma (beta) (default)", "neoSoma CNN (Beta)"};
    std::string classifierBeforeSoma_ = neo2p::kBuiltinClassifier;
    std::string classifier_, outDir_, richNote_;
    std::vector<neo2p::DetectionHistory> histories_;
    bool quickOpen_=false,quickPhysical_=false,quickSave_=false,quickAwaitPreview_=false;
    neo2p::CnnDevice quickCnnDevice_ = neo2p::CnnDevice::Auto;
    bool quickCnnWand_ = neo2p::DetectOptions{}.cnnWand;
    bool quickSomaWand_ = neo2p::DetectOptions{}.somaWand;
    bool quickMultiScale_ = neo2p::DetectOptions{}.somaMultiScale;
    bool quickCnnClassify_ = false, quickCnnClassifyChanged_ = false;
    int quickMethod_=int(neo2p::DetectOptions{}.method);  // the detector chosen in Quick config
    nlohmann::json quickBase_;
    std::vector<fs::path> quickSession_;
    gui::Texture quickTex_;
    int quickW_=0,quickH_=0,quickProbe_=8,quickTarget_=0;
    double quickUx_=1,quickUy_=1,quickImageX_=1,quickImageY_=1,quickTau_=1,quickFs_=0;
    float quickDiameter_=10;
    ImVec2 quickCenter_={.5f,.5f},quickStart_={},quickLast_={};
    s2p::curation::View quickView_;
    bool quickDown_=false,quickDragged_=false;
    std::string quickName_,quickError_,quickImageLabel_;
    // Define area: the window, its image, the polygon being drawn (the area itself: ro_.detectArea)
    bool areaOpen_=false,areaAwaitPreview_=false,areaDown_=false,areaFromResult_=false,previewCorrected_=false,areaDemo_=false,areaDemoDone_=false;
    int areaTool_=0,areaW_=0,areaH_=0,areaImage_=0;  // the tool: 0 a polygon, 1 a rectangle; the result's image: 0 mean, 1 max
    double areaUx_=1,areaUy_=1;
    gui::Texture areaTex_;
    s2p::curation::View areaView_;
    std::vector<std::array<double,2>> areaDraft_;
    std::array<double,2> areaRectFrom_={};
    ImVec2 areaStart_={};
    std::string areaImageLabel_;
    std::vector<fs::path> areaSession_;
    AreaStatus areaStatus_;
    std::vector<std::array<double,3>> areaDemoEvents_;  // (applyAreaDemo: 0 move to x y, 1 button down, 2 up)
    size_t areaDemoAt_=0;
    int areaDemoWait_=0;
    fs::path selectedHistory_;
    std::string historyOutput_, historyNote_, presetNote_, presetName_, presetAction_;
    nlohmann::json draftSettings_, selectedEntry_;
    std::vector<fs::path> presets_;
    bool historyDirty_=true, presetsDirty_=true, presetFilters_=false;

    std::unique_ptr<neo2p::Classifier> richClassifier_;
    bool richAuto_ = true;
    float neoThreshold_ = 0.5f;
    float somaCut_ = float(neo2p::somaScoreThreshold());
    float cnnCut_ = float(neo2p::cnn::cell_fit::threshold);
    std::string prepPath_,prepSummary_,prepErr_,prepInput_,handoff_,overwriteLabel_;
    bool askRestore_ = false, restoreToEdit_ = false;  // an edit of a past run asked for; the dialog opened by one
    fs::path overwriteRun_;  // Overwrite this run: the past run deleted after the next Run succeeds
    std::set<fs::path> overwriteBefore_;  // the history's runs when that Run began
    float pastRunTop_ = 0, pastRunBottom_ = 0;  // where a past run's settings were drawn (editPastRun)
    double handoffAt_ = -10;
    gui::ScanPrompt scanPrompt_,scanSettings_;
    std::unique_ptr<ScanPlanJob> scanPlan_;
    unsigned scanPlanRevision_=0;
    unsigned scanFreshAt_=~0u;   // the revision "Refresh scan values" asked for: estimated without the saved calibration
    unsigned resultRevision_=0;  // a new result in the output (a Run, a Restore, a Delete): the plan made again
    bool scanReviewChoice_=false;
    bool outputEdited_ = false, labelsValid_ = false;
    // The job (the run, or a ROI added) on its thread.
    std::thread job_;
    int jobKind_ = kRun;
    std::atomic<bool> cancel_{false}, jobDone_{false};
    s2p::Progress prog_;
    std::string jobReport_, jobResult_, log_, jobErr_;
    // The last run's stages with their starts, its end (s) and its run.txt, shown with log_ (drawLog)
    std::vector<s2p::Progress::StageStart> runStages_;
    double runEnd_ = 0;
    fs::path runTxt_;
    bool logOpenOnce_ = false;  // the log's category opened on the next frame (a run started or ended)
    void clearRunLog() { runStages_.clear(), runEnd_ = 0, runTxt_.clear(); }
    std::shared_ptr<s2p::Source> src_;  // kept from the run (or opened for the first ROI added)
    std::string srcFor_;                // the output src_ was made for (another's ROIs read their own way)
    int srcPath_ = -1;                  // the path an old result's ROI made src_ for (-1: made by its motion_file, the run's or a ROI's)
    s2p::PlaneData added_;              // the plane with the ROI being added
    // The curation.
    std::vector<fs::path> planes_;
    std::vector<s2p::PlaneRunRef> planeRuns_;
    int plane_ = -1, bg_ = 3, show_ = 0, xFor_ = -2;
    int histWhich_ = 0, histShow_ = -1, histBins_ = 100;  // (half the width of 50 bins)
    bool histRange_ = false, histDrag_ = false;  // the histogram's range: set; being dragged
    bool histAutoSelect_ = true, histRangeSelected_ = false;  // Select-auto (kept as hist_auto_select); the range's ROIs selected
    // UMAP's layout of one plane's ROIs, computed on a thread (state 1 running, 2 done, 3 failed: err)
    struct UmapJob {
        int plane = -2, n = 0, nn = 0;
        s2p::curation::FeatureMask mask = 0;
        float md = 0;
        std::string out, err;
        std::atomic<int> state{1};
        std::atomic<int> progress{0};  // 0 the neighbours, 1 .. 1000 the layout
        int gen = 0;                    // The guided refresh count
        bool cosine = false, guided = false;
        double knnS = -1, layoutS = -1;  // how long the neighbours and the layout took (-1: read from the file kept)
        std::vector<double> xy;
    };
    std::shared_ptr<UmapJob> umap_;
    bool umapCosine_ = false, umapGuided_ = false;
    int umapGen_ = 0;  // manual refreshes of the guided layout
    static constexpr int32_t kUmapVersion = 7;  // CoreShell now rejects shells below background noise; discard old embeddings.
    int umapNN_ = 30, umapNNUsed_ = 30;                    // editable value and value after release
    float umapMinDist_ = 0.03f, umapMinDistUsed_ = 0.03f;  // min_dist
    // The scatter plot: shown; 0 the principal components, 2 UMAP, 1 two measures (scatterCol_: x, y); its range's two corners
    bool scatterOn_ = false, scatterRange_ = false, scatterDrag_ = false;
    bool scatterRangeSelected_ = false, scatterAutoSelect_ = true;
    bool scatterTraces_ = true, scatterResize_ = false, scatterFirst_ = true;
    bool scatterTraceImage_ = true, scatterTraceOutline_ = true;
    // Shared by the main bottom plot and the Multi-D trace panel; session-only display options.
    int displayTraceSignal_ = scatter_trace::Corrected, displayTraceBaseline_ = scatter_trace::Unchanged, displayTraceFilter_ = scatter_trace::None;
    bool displayTraceUseOpsC_ = true;
    float displayTraceC_ = 0.7f;
    double displayTraceWidthSeconds_ = 0.5, displayTraceWidthFrames_ = 5;
    double displayTracePct_ = 20, displayTracePctWindowS_ = 60, displayTracePctWindowFrames_ = 600;  // the percentile F0 
    scatter_trace::DisplayCache traceCache_;  // union of the panels' visible ROIs, generation invalidates on data/option changes
    gui::Texture scatterMeanTex_;
    float scatterExtraHeight_ = 0;
    ImVec2 scatterSize_{0, 0}, scatterPos_{0, 0}, scatterWorkSize_{0, 0};
    bool advanced_ = false;            // "Show advanced features": the table's columns from FirstAdvanced on
    s2p::curation::FeatureMask featureMask_ = s2p::curation::coreFeatures();
    float scatterBg_ = 0.92f, scatterPt_ = 0.8f;  // the scatter window's and its points' opacity
    std::string ldaNote_;
    bool ldaSplit_ = false;            // LDA with all the measures: function's discriminant on x, structure's on y
    int selectMode_ = 0;               // the scatter plot's range: 0 a box, 1 a polygon
    bool scatterEqual_ = true;         // the scatter plot's axes on one scale (1:1)
    ImVec2 scatterPlotPx_{0, 0};       // its plot area, the frame before
    scatter_view::View scatterView_;
    bool scatterPan_ = false;
    std::vector<ImPlotPoint> poly_;    // the polygon's corners (plot coordinates)
    bool polyClosed_ = false;          // closed: its ROIs are the range's
    int scatterMode_ = 0, scatterCol_[2] = {s2p::curation::Skew, s2p::curation::Snr};
    std::array<double, 2> scatterA_{}, scatterB_{};
    int pcaFor_ = -2;                 // the plane pcaX_ / pcaY_ are of
    int pcaRois_ = 0;
    std::vector<double> pcaX_, pcaY_;
    std::string pcaNote_;
    double histLo_ = 0, histHi_ = 0;
    int histCol_ = -1;  // the column the range is of
    bool showJunk_ = false;     // the removed ROIs drawn (Junk)
    int junkSel_ = -1;          // the junk ROI clicked
    std::vector<int> junkMap_;  // image pixel -> junk ROI (when shown)  // the histogram's ROIs (follows show_ when that changes), bins
    gui::ScreenshotButton shot_;  // the camera at the top left
    float lutLo_[7] = {1, 1, 1, 1, 1, 1, 1}, lutHi_[7] = {99.5f, 99.5f, 99.5f, 99.5f, 99.5f, 99.5f, 99.5f}, lutGamma_[7] = {1, 1, 1, 1, 1, 1, 1};  // per background [%] (6: Movie)
    // The Movie background: the result's corrected, unfiltered frames as the correlation map reads
    // them (s2pview::prepareCorrelationSource; a suite2p project: its data.bin), one at a time on a thread of their own.
    struct MovieJob {
        std::atomic<bool> cancel{false};
        std::atomic<int> state{0};  // 0 opening, 1 ready, 2 failed
        s2p::Progress prog;
        std::string err, note, key;
        int W = 0, H = 0, T = 0;
        double fs = 0;
        std::mutex mu;
        std::condition_variable cv;
        int want = -1, have = -1;  // the frame asked for, the one read last
        int wantAverage = 1, haveAverage = 1;
        std::vector<float> frame;
        bool fresh = false;
        std::string readErr;
    };
    std::shared_ptr<MovieJob> movie_;
    std::vector<float> movieFrame_;
    int movieT_ = 0;
    int movieAverage_ = 1;
    bool moviePlaying_ = false;
    double movieLast_ = 0;
    float movieFps_ = 0;  // 0: the recording's rate (at most 30 frames/s)
    std::vector<float> maxMinImg_;  // pd_.maxImg - pd_.minImg (bg_ 5), when the result has minImg.npy
    bool hasMaxMin_ = false;
    // Curation state uses ROI identities, independent of the current table order .
    s2p::curation::Selection select_;
    s2p::curation::View view_;
    s2p::curation::Column sortColumn_ = s2p::curation::Id;
    static constexpr int kTypeColumn = s2p::curation::TypeTableId;  // the Type column's table id (not a measure)
    bool sortByType_ = false;
    std::vector<std::string> types_;  // the list to choose from (typesFile)
    std::string typePick_;            // the type Set gives ("" none)
    char newType_[64] = {};
    std::vector<int> rows_;
    bool sortAscending_ = true, selectedOnly_ = false, hasStd_ = false, hasE_ = false, curationKeys_ = false, showRois_ = true;
    std::string addSizeNote_;  // what the Add size was last set from
    int scrollTo_ = -1, color_ = 0;
    static constexpr s2p::curation::Column colorColumns_[] = {
        s2p::curation::Id, s2p::curation::Skew, s2p::curation::Snr, s2p::curation::Compact, s2p::curation::Npix,
        s2p::curation::Std, s2p::curation::Aspect, s2p::curation::Prob, s2p::curation::NeoProb, s2p::curation::Roughness,
        s2p::curation::Solidity, s2p::curation::SpksZ, s2p::curation::MaxFExZ, s2p::curation::VcorrRing, s2p::curation::MaxPRing};
    double colorLo_ = 0, colorHi_ = 1;
    bool colorRange_ = false, imageDown_ = false, imageDragged_ = false, imageAlt_ = false, imageChord_ = false;
    ImVec2 imageStart_, imageLast_;
    s2p::PlaneData pd_;
    std::thread measuresThread_;
    std::atomic<bool> measuresCancel_{false},measuresDone_{false};
    bool measuresAdvanced_=false;
    s2p::RoiMeasureResult measuresResult_;
    std::string measuresError_;
    std::string curErr_;
    float addUm_ = 10;
    int addMode_ = 0;  // 0 = Ellipse, 1 = Magic wand
    float wandMinUm_ = 5.0f, wandMaxUm_ = 20.0f, wandSmooth_ = 0.5f;
    int wandType_ = 0;    // 0 = Bright cell, 1 = Dark nucleus
    int wandSource_ = 0;  // 0 = Current, 1 = Mean, 2 = Enhanced, 3 = Max, 4 = Std, 5 = Vcorr, 6 = MaxProj
    bool wandHasCandidate_ = false, hasVcorr_ = false, hasMaxProj_ = false;
    double wandSeedX_ = 0, wandSeedY_ = 0;
    s2p::MagicWandResult wandRes_;
    std::string wandErr_;
    std::vector<s2p::MagicWandResult> wandDemoResults_;
    bool dirty_ = true;
    gui::Texture tex_;
    std::vector<uint32_t> rgba_;
    std::vector<int> map_;
    std::vector<float> xs_;  // the time axis (floats, as the traces)
    double x0_ = 0, x1_ = 1;
};

}  // namespace

namespace s2pview {
int runWindow(void* inst, const fs::path& path, const std::vector<fs::path>& more) {
    gui::AppOptions opt;
    opt.className = L"neo2p_extract";
    opt.title = L"neo2p-view: signal extraction";
    opt.width = 1500;
    opt.japanese = true;
    std::unique_ptr<ExtractApp> app;
    return gui::run(
        static_cast<HINSTANCE>(inst), opt, [&](float) { app = std::make_unique<ExtractApp>(path, more); }, [&](float s) { app->frame(s); }, [&] { app.reset(); });
}
}  // namespace s2pview
