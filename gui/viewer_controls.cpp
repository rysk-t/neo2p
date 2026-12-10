// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// ViewerApp (viewer_app.h): the controls on the left.
#include "viewer_app.h"
#include "view_ratio.h"

#include "app_version.h"
#include "ui_section.h"

namespace viewer {

// The side panel's sections, foldable with a tint each (; ui_section.h): one hue
// each, mid lightness (read on the dark themes and the light one).
using gui::Section;
// The sections' headers in the theme's accent (one colour, the slate theme's teal; a tint each before);
// Signal Extraction amber (the one warm header: the way on to the next stage; red before, which read as a warning), Export grey.
const ImVec4 kTintExtraction(0.93f, 0.66f, 0.20f, 1), kTintExport(0.60f, 0.60f, 0.60f, 1);
#define kTintRecording ImGui::GetStyle().Colors[ImGuiCol_CheckMark]
#define kTintTiles kTintRecording
#define kTintPaths kTintRecording
#define kTintDisplay kTintRecording
#define kTintProcessing kTintRecording
#define kTint3d kTintRecording
constexpr ImGuiTreeNodeFlags kOpen = ImGuiTreeNodeFlags_DefaultOpen;

// A section that opens as it was left the last time (gui::state(), "open_<key>"; the owner, 2026-11-27), and as `atFirst`
// says on the very first run: Signal Extraction and Export folded, the others open.
// kept false: as atFirst at every start (Signal Extraction and Export folded each time the window opens).
struct KeptFold {
    KeptFold(const char* key, bool atFirst, bool kept) {
        ImGui::SetNextItemOpen(kept ? gui::state().value(std::string("open_") + key, atFirst) : atFirst, ImGuiCond_Once);
    }
};
class KeptSection : KeptFold, public Section {
public:
    KeptSection(const char* label, ImVec4 tint, const char* key, bool atFirst, bool kept = true)
        : KeptFold(key, atFirst, kept), Section(label, tint, 0) {
        gui::state()[std::string("open_") + key] = open();
    }
};

void ViewerApp::controls() {
    ImGui::BeginDisabled(openJob_ != nullptr);  // one open at a time
    if (ref_) {  // a recording shown: Home, back to the start screen 
        if (ImGui::Button("Home", ImVec2(80 * scale_, 0))) goHome();
        ImGui::EndDisabled();
        tip("Back to the start screen (the recently opened, and Open... for another recording)",
            "最初の画面 (最近開いたもの、ほかの記録を開く Open...) に戻る");
    } else {
        // In the accent's colour (it did not stand out): the first thing to press on the start screen.
        const ImVec4 ac = ImGui::GetStyleColorVec4(ImGuiCol_CheckMark);
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(ac.x, ac.y, ac.z, 0.55f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(ac.x, ac.y, ac.z, 0.75f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(ac.x, ac.y, ac.z, 0.95f));
        if (ImGui::Button("Open...", ImVec2(80 * scale_, 0))) browse();
        ImGui::PopStyleColor(3);
        ImGui::EndDisabled();
        tip("Choose a recording (Config_*.txt, .dat, TIFF, ND2, or DCIMG). You can also drop a folder or file onto this window.\n"
        "If the parent of recording folders is opened, its recordings are listed newest first",
        "記録 (Config_*.txt、.dat、TIFF、ND2、DCIMG) を選ぶ。フォルダやファイルをウィンドウにドロップしても開ける。\n"
        "記録の入ったフォルダの親なら、その中の記録を新しい順に並べる");
        ImGui::SameLine();
        ImGui::BeginDisabled(openJob_ != nullptr);
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(ac.x, ac.y, ac.z, 0.55f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(ac.x, ac.y, ac.z, 0.75f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(ac.x, ac.y, ac.z, 0.95f));
        if (ImGui::Button("Open folder...")) openFolder();
        ImGui::PopStyleColor(3);
        ImGui::EndDisabled();
        tip("Choose a folder: one recording opens; several are listed to choose from (also the parent of recording folders)",
            "フォルダを選ぶ。記録が 1 つならそのまま開き、いくつもあれば一覧から選ぶ (記録フォルダの親も)");
    }
    ImGui::SameLine();
    // The folder's name, cut at the version and the camera at the right (the version on every GUI).
    const float h = ImGui::GetFrameHeight();
    const float atRight = ImGui::GetWindowContentRegionMax().x - gui::ScreenshotButton::width(h) - gui::versionLabelSpace();
    {
        const ImVec2 p = ImGui::GetCursorScreenPos();
        const float w = std::max(1.f, atRight - ImGui::GetStyle().ItemSpacing.x - ImGui::GetCursorPosX());
        ImGui::PushClipRect(p, ImVec2(p.x + w, p.y + h), true);
        ImGui::TextDisabled("%s", folder_.empty() || !ref_ ? "Drop a folder or file" : u8(folder_.filename()).c_str());
        ImGui::PopClipRect();
        tip(u8(folder_));
    }
    {  // the camera (every window of the viewer): this window to Pictures\neo2p-view_<time>.png
        ImGui::SameLine(atRight);
        gui::versionLabel();  // the build, in the screenshot too (app_version.h)
        ImGui::SameLine();
        shot_.draw("neo2p-view", h, [this](const std::string& file, const std::string& err) {
            errorlog::write("neo2p-view", err.empty() ? "screenshot: " + file : "ERROR screenshot: " + err);
        });
    }
    if (!error_.empty()) ImGui::TextColored(kWarn, "%s", error_.c_str());
    if (openJob_) {  // a folder / file being read: the step and, where it counts, how far
        const int total = openJob_->prog.total, done = openJob_->prog.done;
        const char* what = openJob_->prog.stage == 0 ? "Listing" : "Opening";
        ImGui::ProgressBar(total > 0 ? float(done) / float(total) : -float(ImGui::GetTime()), ImVec2(-1, 0),
                           total > 0 ? fmt("%s %d / %d", what, done, total).c_str() : what);
    }
    ImGui::BeginDisabled(openJob_ != nullptr);
    recentPanel();
    ImGui::EndDisabled();
    if (entries_.size() > 1 && ref_) {  // (nothing open: the folder's list at the start is the choice)
        ImGui::BeginDisabled(openJob_ != nullptr);
        ImGui::SetNextItemWidth(-1);
        if (ImGui::BeginCombo("##rec", entry_ >= 0 ? entries_[size_t(entry_)].label.c_str() : "")) {
            for (int i = 0; i < int(entries_.size()); ++i)
                if (ImGui::Selectable(entries_[size_t(i)].label.c_str(), i == entry_)) load(i);
            ImGui::EndCombo();
        }
        ImGui::EndDisabled();
    }
    if (planesByFrame_ > 0 && rec_ && entry_ >= 0 && !openJob_) {  // chosen in info() last frame: kept for the recording, opened again
        const int n = planesByFrame_;
        planesByFrame_ = 0;
        if (!savePlanesByFrame(*rec_, entries_[size_t(entry_)], n)) setError("Planes by frame: cannot write " + u8(planesByFrameFile(*rec_, entries_[size_t(entry_)])));
        else load(entry_);
    }
    if (pxApply_ && rec_ && entry_ >= 0 && !openJob_) {  // typed in pixelSizeControls last frame: kept, opened again
        pxApply_ = false;
        if (!savePixelSize(*rec_, entries_[size_t(entry_)], pxApplyVal_[0], pxApplyVal_[1]))
            setError("Pixel size: cannot write " + u8(pixelSizeFile(*rec_, entries_[size_t(entry_)])));
        else load(entry_);
    }
    if (!ref_) return;
    const Recording& r = *ref_;
    // Sections as the acquisition software's (the buttons put in order): the recording, its
    // tiles, moving through it, the paths, Display, 3D; Export below them all (exportPanel).
    ImGui::Spacing();  // a small gap between the categories
    {
        const KeptSection sec("Recording", kTintRecording, "Recording", true);
        if (sec.open()) info();
    }
    if (mosaic_) {
        const KeptSection sec("Tiles", kTintTiles, "Tiles", true);
        if (sec.open()) mosaicControls();
    }
    // Planes (paths).
    if (r.planes > 1) {
        const KeptSection sec("Paths", kTintPaths, "Paths", true);
        if (sec.open()) {
            for (int s = 0; s < std::min(r.planes, kMaxPlanes); ++s) {
                const std::string l = fmt("%s##pl%d", r.planeName(s).c_str(), s);
                if (s) gui::sameLineIfFits(gui::checkboxWidth(l.c_str()));
                if (ImGui::Checkbox(l.c_str(), &planeOn_[s])) markFrameDirty();
            }
            if (rec_ && !mosaic_) {
                ImGui::Dummy(ImVec2(0, 6 * scale_));  // Ratio apart from the paths' checkboxes 
                ratioControls();
            }
        }
    }
    if (!(mosaic_ && r.Z < 2)) {  // (a tiling of one plane: nothing to process)
        const KeptSection sec("Pre-processing###Processing", kTintProcessing, "Processing", true);
        if (sec.open()) processingControls();
    }
    {  // Display: moving through the recording (Play), then the channels and their colours, then the geometry 
        const KeptSection sec("Display", kTintDisplay, "Display", true);
        if (sec.open()) {
            if (r.T > 1 || r.Z > 1) {
                ImGui::SeparatorText(r.T > 1 ? "Play" : "Z");
                timeControls();
                averageControl();
            }
            ImGui::SeparatorText("Channels / LUT");
            displayControls();
        }
    }
    // 3D: the Z steps as a volume, turned any way.
    if (r.Z > 1) {
        const KeptSection sec("3D", kTint3d, "3d", true);
        if (sec.open()) {
            ImGui::Checkbox("Show##3d", &view3d_);
            tip("Build a 3D volume from Z slices to inspect from any angle (controls appear below). Uses current t and selected path below.\n"
                "Tilings use stitched Z slices; Z spacing is interpolated because Z steps are much coarser than XY pixels.\n"
                "Optional Richardson-Lucy deconvolution sharpens out-of-focus PSF blur",
                "Z の段を 3D のボリュームに組み立てて、好きな向きから見る (下に設定が出る)。時刻は今の t、パスは下で選ぶ。\n"
                "タイリングはつないだ像の段ごと。Z の段の間隔は x、y の画素よりずっと粗いので、段の間を補間する。\n"
                "逆畳み込み (Richardson-Lucy) で、PSF (点像) の広がりを戻すこともできる");
            if (show3d()) volumeControls();
        }
    }
}

// The t / Z section: moving through time and Z, playback, projections.
void ViewerApp::timeControls() {
    const Recording& r = *ref_;
    if (r.T > 1) dimRow("t", t_, r.T);
    if (r.Z > 1) dimRow("z", z_, r.Z);
    if (alongCount() > 1) {
        if (ImGui::Button(playing_ ? "Pause##play" : "Play##play", ImVec2(80 * scale_, 0))) togglePlay();
        tip(std::string("Or press Space. Left / Right arrows step 1 frame") + (r.T > 1 && r.Z > 1 ? "; Up / Down arrows step Z" : ""),
            "スペースキーでも。← → で 1 枚ずつ" + std::string(r.T > 1 && r.Z > 1 ? "、↑ ↓ で Z" : ""));
        ImGui::SameLine();
        // x0.5 .. x4 of the recording's own speed: along time, when its times are known.
        const double rate = r.T > 1 ? recordingRate() : 0.0;
        static const float speeds[] = {0.5f, 1, 2, 4};
        float bw = 0;
        if (rate > 0)
            for (float k : speeds) bw += ImGui::CalcTextSize(fmt("x%g", k).c_str()).x + ImGui::GetStyle().FramePadding.x * 2 + ImGui::GetStyle().ItemSpacing.x;
        ImGui::SetNextItemWidth(rate > 0 ? -bw : -1);
        ImGui::SliderFloat("##fps", &fps_, 1, 240, "%.0f frames/s", ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
        tip("Playback frame rate (max 240 frames/s; drops intermediate frames if faster than display refresh)",
            "再生の速さ (最大 240 frames/s。画面の書き換えより速いときは、間のフレームを飛ばして進む)");
        if (rate > 0)
            for (float k : speeds) {
                const float f = std::clamp(float(rate * k), 1.f, 240.f);
                ImGui::SameLine();
                const bool now = std::abs(fps_ - f) < 0.05f * f;
                if (now) ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
                if (ImGui::SmallButton(fmt("x%g", k).c_str())) fps_ = f;
                if (now) ImGui::PopStyleColor();
                tip(fmt("%gx recording rate (%.1f frames/s)", k, rate * k),
                    fmt("記録の速さの %g 倍 (%.1f frames/s)", k, rate * k));
            }
    }
    // Projections.
    if (r.T > 1 || r.Z > 1) {
        int p = proj_;
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Proj");
        tip("Cached in the recording folder's _cached directory and reused later (computed from motion-corrected frames when enabled)",
            "一度作った投影は記録のフォルダの _cached に残し、次からはそれを読む (揺れ補正済みは補正したフレームから)");
        ImGui::SameLine(60 * scale_);
        bool ch = ImGui::RadioButton("None", &p, 0);
        ImGui::SameLine();
        ch |= ImGui::RadioButton("Mean", &p, 1);
        ImGui::SameLine();
        ch |= ImGui::RadioButton("Std", &p, 3);
        tip("Sample standard deviation (n - 1)", "標準偏差 (n - 1)");
        ImGui::SameLine();
        ch |= ImGui::RadioButton("Max", &p, 2);
        if (maxMedian(r.T, true) > 1)
            tip(fmt("Along time, applies a %d-frame temporal median per pixel before taking the maximum (suppresses single-frame shot noise)",
                    maxMedian(r.T, true)),
                fmt("時間方向は、各画素に %d フレームの median をかけてから最大 (1 フレームだけのショットノイズを拾わない)",
                    maxMedian(r.T, true)));
        if (r.T > 1 && r.Z > 1) {
            ImGui::SameLine();
            ImGui::SetNextItemWidth(-1);
            const char* axes[] = {"Time", "Z"};
            ch |= ImGui::Combo("##axis", &projAxis_, axes, 2);
        } else {
            projAxis_ = r.T > 1 ? 0 : 1;
        }
        if (r.T > 1) {  // over time: not every frame of a long recording
            ImGui::SetCursorPosX(60 * scale_);
            ImGui::SetNextItemWidth(90 * scale_);
            if (ImGui::InputInt("Max frames", &projMaxFrames_, 0)) projMaxFrames_ = std::clamp(projMaxFrames_, 0, r.T);
            const bool edited = ImGui::IsItemDeactivatedAfterEdit();
            tip(fmt("Maximum frames sampled for time projections (recording has %d frames; 0 = all). Subsamples uniformly across the recording\n"
                    "(Max temporal median operates on that sequence). Applies to display projections only (TIFF export uses all frames); cached per frame count (..._n<count>.f32)",
                    r.T),
                fmt("時間方向の投影に使うフレームの数の上限 (この記録は %d フレーム)。0 = 全部。少ないときは記録全体から等間隔に取る\n"
                    "(Max の median はその並びで)。画面の投影だけで、TIFF の書き出しの投影は全フレーム。_cached には枚数別に残す (..._n<枚数>.f32)",
                    r.T));
            if (edited && proj_ && projAxis_ == 0) ch = true, p = proj_;
        }
        if (ch) {
            proj_ = p;
            markFrameDirty();
            if (proj_ && projAxis_ == 0) playing_ = false;  // a projection over time shown: the playback stops 
            if (proj_) startProjection();
            else cancelProjection(), projReady_ = false;
        }
        if (job_) {
            const int done = job_->before + job_->progress;
            const float f = job_->total ? float(done) / float(job_->total) : 0.f;
            ImGui::ProgressBar(f > 0 ? f : -float(ImGui::GetTime()), ImVec2(-1, 0), fmt("%d / %d", done, job_->total).c_str());
        }
    }
}

void ViewerApp::openProject(const fs::path& root) {
    extractErr_.clear();
    wchar_t exe[MAX_PATH] = L"";
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
    std::wstring cmd = L"\"" + std::wstring(exe) + L"\" --extract \"" + root.wstring() + L"\"";
    STARTUPINFOW si = {};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi = {};
    if (!CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi))
        return void(setError(fmt("Cannot open the suite2p project (%lu): ", GetLastError()) + u8(root)));
    CloseHandle(pi.hThread), CloseHandle(pi.hProcess);
}

void ViewerApp::openExtraction(const wchar_t* mode) {
    playing_ = false;  // the playback stops: the other window reads the same recording 
    extractErr_.clear();
    const Entry& e = entries_[size_t(entry_)];
    const fs::path f = !e.joined.empty() ? e.joined[0] : !e.configs.empty() ? e.configs[0] : !e.tiffs.empty() ? e.tiffs[0] : fs::path();
    if (f.empty()) return void(extractErr_ = "Recording file is unknown");
    wchar_t exe[MAX_PATH] = L"";
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
    std::wstring cmd = L"\"" + std::wstring(exe) + L"\" " + mode + L" \"" + f.wstring() + L"\"";
    if (std::wstring(mode) == L"--preprocess")
        for(size_t k=1;k<e.joined.size();++k)cmd+=L" --join \""+e.joined[k].wstring()+L"\"";
    if (std::wstring(mode) == L"--extract")  // a session: every recording of it, joined there too
        for (size_t k = 1; k < e.joined.size(); ++k) cmd += L" \"" + e.joined[k].wstring() + L"\"";
    STARTUPINFOW si = {};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi = {};
    if (!CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi))
        return void(extractErr_ = fmt("Cannot launch (%lu)", GetLastError()));
    CloseHandle(pi.hThread), CloseHandle(pi.hProcess);
}

void ViewerApp::exportPanel() {
    const Recording& r = *ref_;
    const float y0 = ImGui::GetCursorPosY();
    if (rec_ && !mosaic_ && r.T > 1 && r.Z == 1) {
        const KeptSection sec("Signal Extraction", kTintExtraction, "Extraction", false, false);  // folded at every start (2026-11-30)
        if (sec.open()) {
            if (ImGui::Button("Signal extraction", ImVec2(-1, 0))) openExtraction();
            tip("suite2p (1.1)-compatible ROI detection, trace extraction, spike deconvolution, and classifier in a separate window: configure and run,\n"
                "curate ROIs (cell / not a cell), and Alt + left-click to add ROIs. Outputs default to neo2p in the recording folder",
                "suite2p (1.1) と同じ検出・時系列・スパイク推定・分類を別のウインドウで: run-suite2p の設定と実行、\n"
                "見つかった ROI の手での選別 (細胞 / 細胞でない) と、Alt + 左クリックでの ROI の追加。結果は既定で記録のフォルダの neo2p に");
            if (ImGui::Button("Post-process", ImVec2(-1, 0))) openExtraction(L"--post");
            tip("Inspect extracted traces across all (or one) planes vertically stacked in a separate window: baseline (maximin / percentile),\n"
                "dF/F, moving average, Z-score, per-plane mean. Exports PNG / NPY / CSV without modifying extraction outputs",
                "抽出結果の時系列を、全平面 (または 1 平面) の ROI を縦に並べて一望する別のウインドウで: baseline (maximin / パーセンタイル)、\n"
                "dF/F、移動平均、Z-score、平面ごとの平均。PNG / NPY / CSV に書き出す (抽出結果は書き換えない)");
            if (!extractErr_.empty()) ImGui::TextColored(kWarn, "%s", extractErr_.c_str());
        }
    }
    const KeptSection exportSec("Export", kTintExport, "Export", false, false);  // folded at every start (2026-11-30)
    if (!exportSec.open()) {
        exportH_ = ImGui::GetCursorPosY() - y0;  // folded: only its header (and Signal Extraction's) stays at the bottom
        return;
    }
    tip("TIFF exports depend strictly on the checkboxes in this section.\n"
        "Display settings (display range, Subtract min, interpolation, LUT, Motion-corrected, Paths, t/Z projections, Processing Median/Gaussian) do not affect exports",
        "TIFF に書き出すものは、この欄のチェックだけで決まる。\n"
        "表示の設定 (Display の表示レンジ・Subtract min・補間・色・揺れ補正済み、Paths、t / Z の投影、Processing の Median / Gaussian) は効かない");
    if (r.planes > 1) {
        for (int s = 0; s < std::min(r.planes, kMaxPlanes); ++s) {
            const std::string l = fmt("%s##ex%d", r.planeName(s).c_str(), s);
            if (s) gui::sameLineIfFits(gui::checkboxWidth(l.c_str()));
            ImGui::Checkbox(l.c_str(), &exportPlane_[s]);
        }
    }
    if (!mosaic_) {
        const bool can = motionForExport();
        bool on = exportMotion_ && can;
        ImGui::BeginDisabled(!can);
        ImGui::Checkbox("Motion##ex", &on);
        ImGui::EndDisabled();
        if (can) exportMotion_ = on;
        if (can)
            tip(fmt("Export motion-corrected frames (%s, %s; projections are built from corrected frames)",
                    motion_->opt.nonrigid ? fmt("non-rigid, block %s px", motion_->opt.blockPx().c_str()).c_str() : "rigid",
                    u8(motionFile().filename()).c_str()),
                fmt("揺れ補正したフレームを書く (%s、%s。投影は補正したフレームから)",
                    motion_->opt.nonrigid ? fmt("非剛体、ブロック %s px", motion_->opt.blockPx().c_str()).c_str() : "剛体",
                    u8(motionFile().filename()).c_str()));
        else
            tip("Motion shifts not computed: measure in Processing -> Compute (loads <name>_motion.json from _cached if present)",
                "揺れ補正が未計算: Processing の「計算」で測る (_cached (前は記録の隣) に <名前>_motion.json があれば開いたときに読む)");
        if (alignable()) {  // 2026-10-26
            const bool canA = alignCompatible();
            bool onA = exportAlign_ && canA;
            gui::sameLineIfFits(gui::checkboxWidth("Align to ref"));
            ImGui::BeginDisabled(!canA);
            ImGui::Checkbox("Align to ref##ex", &onA);
            ImGui::EndDisabled();
            if (canA) exportAlign_ = onA;
            if (canA)
                tip(fmt("Resample frames into the reference day (%s) coordinates (applied after motion correction; projections warp the projection image)",
                        u8(fs::u8path(align_->reference).filename()).c_str()),
                    fmt("基準の日 (%s) の画素に直したフレームを書く (揺れ補正の後に。投影は投影を直す)",
                        u8(fs::u8path(align_->reference).filename()).c_str()));
            else
                tip("Cross-day alignment not computed: run Processing -> Ref day -> Align (loads <name>_align.json from _cached if present)",
                    "基準の日に合わせていない: Processing の「基準の日」で合わせる (_cached (前は記録の隣) に <名前>_align.json があれば開いたときに読む)");
        }
    }
    if (r.Z > 1) {
        const bool can = filtersForExport();
        bool med = exportMedian_ && can, gau = exportGauss_ && can;
        if (!mosaic_) ImGui::SameLine();
        ImGui::BeginDisabled(!can);
        ImGui::Checkbox("Median##ex", &med);
        ImGui::EndDisabled();
        tip(can ? tipText(fmt("3D median filter using Processing window %d x %d [px] x %d [steps]", medSize_[0], medSize_[1], medSize_[2]),
                          fmt("3D の中央値フィルタ。窓は Processing の %d x %d [px] x %d [段]", medSize_[0], medSize_[1], medSize_[2]))
                : tipText("Applies only to Frames or Z projections (not time projections)",
                          "Frames か Z の投影にだけかける (時間の投影にはかけない)"));
        ImGui::SameLine();
        ImGui::BeginDisabled(!can);
        ImGui::Checkbox("Gaussian##ex", &gau);
        ImGui::EndDisabled();
        tip(can ? tipText(fmt("3D Gaussian filter using Processing sigma %.1f, %.1f [px], %.1f [steps]", sigma_[0], sigma_[1], sigma_[2]),
                          fmt("3D のガウスフィルタ。σ は Processing の %.1f, %.1f [px], %.1f [段]", sigma_[0], sigma_[1], sigma_[2]))
                : tipText("Applies only to Frames or Z projections (not time projections)",
                          "Frames か Z の投影にだけかける (時間の投影にはかけない)"));
        if (can) exportMedian_ = med, exportGauss_ = gau;
    }
    // What is written: the frames and the projections ticked, each its own file.
    ImGui::Checkbox("Frames##ex", &exportFrames_);
    tip("Write all t and Z frames as-is", "全部の t と Z をそのまま書く");
    if (projForExport()) {
        const char* alongEn = exportOverZ() ? "along Z, 1 slice per time point" : "along time, 1 slice per Z step";
        const char* alongJa = exportOverZ() ? "Z 方向、時刻ごとに 1 枚" : "時間方向、Z ごとに 1 枚";
        ImGui::SameLine();
        ImGui::Checkbox("Mean##ex", &exportMean_);
        tip(fmt("Write mean projection (%s; independent of currently displayed slice)", alongEn),
            fmt("平均を書く (%s。表示している位置によらない)", alongJa));
        ImGui::SameLine();
        ImGui::Checkbox("Std##ex", &exportStd_);
        tip(fmt("Write sample standard deviation n - 1 (%s), rounded to integer. Does not subtract 0 V offset even when Subtract offset is checked", alongEn),
            fmt("標準偏差 (n - 1) を書く (%s)。整数に丸める。Subtract offset でも 0 V を引かない", alongJa));
        ImGui::SameLine();
        ImGui::Checkbox("Max##ex", &exportMax_);
        tip(fmt("Write maximum projection (%s). Time axis applies a %d-frame median per pixel before max", alongEn, maxMedian(r.T, true)),
            fmt("最大を書く (%s)。時間方向は各画素に %d フレームの median をかけてから", alongJa, maxMedian(r.T, true)));
        if (r.T > 1 && r.Z > 1) {
            ImGui::SameLine();
            ImGui::SetNextItemWidth(-1);
            const char* axes[] = {"Time", "Z"};
            ImGui::Combo("##exaxis", &exportAxis_, axes, 2);
        }
    }
    {  // square pixels: x or y interpolated, one at a time
        const double ux = mosaic_ ? mosaic_->stepX : r.cfg.step[1], uy = mosaic_ ? mosaic_->stepY : r.cfg.step[2];
        const int W0 = viewW(), H0 = viewH();
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Interp");
        for (int a = 1; a <= 2; ++a) {
            ImGui::SameLine();
            bool on = exportInterp_ == a;
            if (ImGui::Checkbox(a == 1 ? "x##exi" : "y##exi", &on)) exportInterp_ = on ? a : 0;
            int w = W0, h = H0;
            double qx = 0, qy = 0;
            squareSize(a, W0, H0, ux, uy, w, h, qx, qy);
            tip(fmt("Resample pixels to square aspect: interpolate %s from %d x %d -> %d x %d px (%.3f x %.3f µm/px). %s\n"
                    "Upsampling uses linear interpolation; downsampling averages covered pixels. Applies to TIFF and 16-bit Movie (AVI/RGB keep width on x or height on y for square aspect)",
                    a == 1 ? "x (width)" : "y (height)", W0, H0, w, h, qx, qy, a == 1 ? "Uncheck to keep original pixel dimensions" : "x and y are mutually exclusive"),
                fmt("画素を正方形にして書く: %s を補間して %d x %d → %d x %d 画素 (%.3f x %.3f µm/画素)。%s\n"
                    "増やす向きは線形、減らす向きは覆う画素の平均。TIFF と Movie の 16-bit に (AVI と RGB は x なら幅で、ほかは高さで正方形に)",
                    a == 1 ? "x (幅)" : "y (高さ)", W0, H0, w, h, qx, qy, a == 1 ? "外すと記録のまま" : "x と y はどちらか一方"));
        }
        ImGui::SameLine();
    }
    ImGui::BeginDisabled(exportPxMin_ && pxMinUsable());  // F - Fmin has the offset off already
    ImGui::Checkbox("Subtract offset##ex", &exportOffset_);
    ImGui::EndDisabled();
    tip(fmt("Subtract AD 0 V offset (%.0f) and write int16 (0 V = 0; preserves negative values).\n"
            "When unchecked, writes raw AD values as uint16 (clamped >= 0). ImageJ opens signed 16-bit with +32768 offset while preserving calibrated display values.\n"
            "Signed TIFFs written with this option cannot be reopened in neo2p-view",
            r.cfg.adZero),
        fmt("AD の 0 V (%.0f) を引いた値を int16 で書く (0 V = 0、負の値も残る)。\n"
            "外すと AD の値そのまま (uint16、0 未満は 0)。ImageJ は符号付き 16 bit を 32768 足して開く (表示の値は元のまま)。\n"
            "この TIFF は neo2p-view では開けない",
            r.cfg.adZero));
    // Subtract pixel min: F - Fmin per pixel in the TIFF.
    // Not measured yet: Export TIFF measures it first (pressed again when done); being measured: it waits
    const bool pxMinWanted = exportPxMin_ && pxMinUsable() && !pxMin_, pxMinWait = pxMinWanted && pxMinJob_;
    if (pxMinUsable()) {
        gui::sameLineIfFits(gui::checkboxWidth("Subtract pixel min"));
        if (ImGui::Checkbox("Subtract pixel min##ex", &exportPxMin_) && exportPxMin_) startPxMin();
        tip("Write each pixel less its own darkest value across the recording (all t and Z): F - Fmin, uint16 (below 0 written as 0).\n"
            "The same minimum as Display's Subtract min > Per pixel (_cached\\<name>_pxmin.u16; measured once). It includes the 0 V offset,\n"
            "so Subtract offset does not apply with it. On the frames (before their motion correction, where it was measured) and on\n"
            "Mean / Max (from the projection of the corrected frames); with the 3D filters, from the filtered frames; not on Std.\n"
            "With motion correction a projection or a filtered stack thus has it at the uncorrected places (small when the motion is). The file name ends in _minsub",
            "画素ごとに、記録全体 (全部の t と Z) で一番暗い値を引いて書く: F − Fmin、uint16 (0 未満は 0)。\n"
            "Display の Subtract min > Per pixel と同じ最小値 (_cached\\<名前>_pxmin.u16。1 回だけ測る)。0 V の値も含むので、\n"
            "Subtract offset はいっしょにかからない。フレーム (揺れ補正の前に。測った場所のまま) と Mean / Max (補正後のフレームの投影から) に。\n"
            "3D フィルタのときはフィルタ後のフレームから。Std にはかけない。揺れ補正があると、投影とフィルタ後のフレームでは補正前の場所の最小値を引く\n"
            "(揺れが小さければ差も小さい)。ファイル名は _minsub で終わる");
        if (pxMinJob_) {
            ImGui::SameLine();
            ImGui::TextDisabled("%d %%", pxMinJob_->total ? 100 * pxMinJob_->progress / pxMinJob_->total : 0);
        }
    }
    if (export_) {
        const int done = export_->prog.pages + export_->prog.read + export_->prog.reading;
        const float f = export_->total ? std::min(1.f, float(done) / float(export_->total)) : 0.f;
        ImGui::ProgressBar(f > 0 ? f : -float(ImGui::GetTime()), ImVec2(-80 * scale_, 0), "TIFF");
        tip(export_->what);
        ImGui::SameLine();
        if (ImGui::Button("Cancel##tiff")) export_->cancel = true;
    } else {
        const std::vector<int> items = exportItems();
        const ExportOptions o = exportOptions(items.size() == 1 ? items[0] : 0);
        ImGui::BeginDisabled(o.planes.empty() || items.empty() || pxMinWait);
        if (ImGui::Button(pxMinWanted ? "Measure min##tiff" : "Export TIFF")) pxMinWanted ? startPxMin() : startExport();
        ImGui::EndDisabled();
        const bool tm = r.lanesAsPlanes || exportLanes(r, std::min(r.adCh, kMaxChannels)).size() > 1;
        std::string filesEn, filesJa;
        for (int m : items) {
            const char* name = m ? (m == 1 ? "Mean" : m == 3 ? "Std" : "Max") : "Frames";
            filesEn += std::string(filesEn.empty() ? "" : ", ") + name;
            filesJa += std::string(filesJa.empty() ? "" : "、") + name;
        }
        tip(pxMinWait ? tipText("Measuring each pixel's darkest value for Subtract pixel min; Export TIFF waits for it",
                                "Subtract pixel min のために画素ごとの一番暗い値を測っている。終わるまで書き出せない")
            : pxMinWanted ? tipText("Subtract pixel min: measure each pixel's darkest value first (reads the recording once, kept in _cached); then Export TIFF",
                                    "Subtract pixel min: 先に画素ごとの一番暗い値を測る (記録を 1 回読み、_cached に残す)。そのあと Export TIFF")
            : o.planes.empty() ? tipText("No path selected for export", "書き出すパスがない")
            : items.empty()  ? tipText("No output item selected (Frames, Mean, Std, Max)", "書き出すもの (Frames、Mean、Std、Max) がない")
                             : tipText("Export ImageJ hyperstack (16-bit, µm scale calibrated): " + filesEn +
                                           (items.size() > 1 ? " into separate files (projections use <name>_mean.tif etc.)" : "") + ". " +
                                           o.describe(r) + ".\nIncludes all t and Z slices (or 1 slice for projections), paths x all channels" +
                                           (tm ? ".\nTime-multiplex layout: as the acquisition's TIFF (channels = PMTs, slices = direct then delayed per path)" : "") +
                                           (mosaic_ ? ".\nTiles are stitched into the full mosaic (with the same binning)" : ""),
                                       "ImageJ のハイパースタック (16 bit、µm の目盛り付き) に書き出す: " + filesJa +
                                           (items.size() > 1 ? " をそれぞれのファイルに (投影は選んだ名前_mean.tif など)" : "") + "。" + o.describe(r) +
                                           "。\n全部の t と Z (投影はその 1 枚ずつ)、パス x 全部の ch" +
                                           (tm ? "。\n時間多重の記録: 取得ソフトの TIFF と同じ並び (ch は PMT、スライスは各パスの直進、遅延の順)" : "") +
                                           (mosaic_ ? "。\nタイルはつないだ像 (合成と同じ間引き)" : "")));
        if (!exportNote_.empty()) {
            ImGui::SameLine();
            ImGui::TextDisabled("%s", exportNote_.c_str());
            tip(u8(exportPath_) + "\n" + exportWhat_);
        }
    }
    if (rec_ && (r.T > 1 || r.Z > 1)) {  // the movie of every path 
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Movie");
        tip("Export a side-by-side movie of the paths selected above (all t, or all Z slices for Z-stacks). Uses Motion and Align checkboxes above.\n"
            "AVI and TIFF RGB render using Display colors, range, Merge/Split, Subtract min, and square-pixel interpolation.\n"
            "TIFF 16-bit writes raw AD values (ImageJ channels = AD channels, calibrated in µm)",
            "上で選んだパスを並べた動画 (全部の t。Z スタックは全部の段)。揺れ補正と基準に合わせるは上のチェックのまま。\n"
            "AVI と TIFF RGB は Display の色・レンジ・ch (Merge / Split)・Subtract min・補間で描く (画素は正方形に)。\n"
            "TIFF 16-bit は生の値 (ImageJ のチャンネル = AD のチャンネル、µm の目盛り付き)");
        ImGui::SameLine(60 * scale_);
        ImGui::SetNextItemWidth(110 * scale_);
        const char* fmts[] = {"AVI", "TIFF RGB", "TIFF 16-bit"};
        ImGui::Combo("##movfmt", &movieFormat_, fmts, 3);
        tip("AVI: Motion-JPEG (OpenDML extended past 1 GB; playable in VLC, Windows Media Player, ImageJ)\n"
            "TIFF RGB: 8-bit color as displayed\nTIFF 16-bit: raw AD values",
            "AVI: Motion-JPEG (1 GB を超えても OpenDML で続く。VLC、Windows のプレーヤー、ImageJ で開ける)\n"
            "TIFF RGB: 8 bit のカラー (表示のまま)\nTIFF 16-bit: 生の値");
        ImGui::SameLine();
        ImGui::Checkbox("Gap##mov", &movieGap_);
        tip(fmt("%d px gap between tiled paths (black; 0 in 16-bit)", kMovieGap),
            fmt("タイルの間に %d px の隙間 (黒、16-bit では 0)", kMovieGap));
        ImGui::SetNextItemWidth(140 * scale_);
        ImGui::SliderInt("##movavg", &movieAverage_, 1, 16, movieAverage_ > 1 ? "Average %d frames" : "Average off", ImGuiSliderFlags_AlwaysClamp);
        tip("Average each frame with its previous N - 1 frames (skipping missing frames)",
            "各フレームを、それとその前の N - 1 枚 (欠けたフレームは除く) の平均にする");
        if (movieFormat_ == MovieOptions::kAvi) {
            ImGui::SameLine();
            ImGui::SetNextItemWidth(70 * scale_);
            if (ImGui::InputFloat("[frames/s]##movfps", &movieFps_, 0, 0, "%.1f")) movieFps_ = std::clamp(movieFps_, 1.f, 240.f);
            tip("AVI playback speed (initialized to recording rate when opened)",
                "AVI の再生の速さ (開いたときは記録の速さ)");
        }
        if (movieJob_) {
            const float f = movieJob_->total ? std::min(1.f, float(movieJob_->progress) / float(movieJob_->total)) : 0.f;
            ImGui::ProgressBar(f > 0 ? f : -float(ImGui::GetTime()), ImVec2(-80 * scale_, 0), fmt("%d / %d", movieJob_->progress.load(), movieJob_->total).c_str());
            ImGui::SameLine();
            if (ImGui::Button("Cancel##movie")) movieJob_->cancel = true;
        } else {
            const bool none = exportOptions().planes.empty();
            // Per pixel being measured: a rendered movie waits for it, as the display
            const bool wait = pxMinShown() && !pxMin_ && movieFormat_ != MovieOptions::kTiff16;
            ImGui::BeginDisabled(none || wait);
            if (ImGui::Button("Export movie")) startMovie();
            ImGui::EndDisabled();
            tip(wait   ? tipText("Measuring each pixel's darkest value for Subtract min > Per pixel; the movie waits for it",
                                 "Subtract min > Per pixel のために画素ごとの一番暗い値を測っている。終わるまで動画は書けない")
                : none ? tipText("No path selected for export", "書き出すパスがない")
                       : tipText("Export a movie with the paths selected above", "上で選んだパスを並べた動画を書く"));
            if (!movieNote_.empty()) {
                ImGui::SameLine();
                ImGui::TextDisabled("%s", movieNote_.c_str());
                tip(u8(moviePath_));
            }
        }
    }
    // (+ the Spacing() the Export section adds when it closes, after this line)
    exportH_ = ImGui::GetCursorPosY() - y0 + ImGui::GetStyle().ItemSpacing.y;
}

void ViewerApp::dimRow(const char* label, int& v, int n) {
    ImGui::PushID(label);
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(label);
    ImGui::SameLine(24 * scale_);
    const float bw = ImGui::GetFrameHeight();
    ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - 2 * (bw + ImGui::GetStyle().ItemSpacing.x));
    int shown = v + 1;
    if (ImGui::SliderInt("##s", &shown, 1, n, fmt("%%d / %d", n).c_str())) {
        v = std::clamp(shown - 1, 0, n - 1);
        moved(v);
    }
    ImGui::SameLine();
    if (ImGui::Button("<", ImVec2(bw, 0))) step(v, n, -1);
    ImGui::SameLine();
    if (ImGui::Button(">", ImVec2(bw, 0))) step(v, n, 1);
    ImGui::PopID();
}

void ViewerApp::mosaicControls() {
    Mosaic& m = *mosaic_;
    static const char* dirs[] = {"+X", "-X", "+Y", "-Y"};
    bool ch = false;
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Axes");
    tip("Which stage axis corresponds to image +x (right) and +y (down)",
        "像の +x (右) / +y (下) がステージのどの向きか");
    for (int a = 0; a < 2; ++a) {
        std::string& d = a ? imageY_ : imageX_;
        ImGui::SameLine(a ? 0.f : 60 * scale_);
        ImGui::TextUnformatted(a ? "+y =" : "+x =");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(56 * scale_);
        if (ImGui::BeginCombo(a ? "##iy" : "##ix", d.c_str())) {
            for (const char* o : dirs)
                if (ImGui::Selectable(o, d == o)) d = o, ch = true;
            ImGui::EndCombo();
        }
        tip(fmt("Which stage direction corresponds to image %s (seams align when correct)\nAt first: %s",
                a ? "+y (down)" : "+x (right)", (a ? rigImageY_ : rigImageX_).c_str()),
            fmt("像の %s がステージのどの向きか。継ぎ目がそろう向きが正しい\n最初の向き: %s",
                a ? "+y (下)" : "+x (右)", (a ? rigImageY_ : rigImageX_).c_str()));
    }
    ImGui::SameLine();
    ImGui::Checkbox("Outlines", &tileFrames_);
    tip("Draw tile boundaries and row/col labels", "各タイルの範囲と行・列");
    if (ch && (imageX_[1] == imageY_[1])) ch = false, imageY_ = imageX_[1] == 'X' ? "+Y" : "+X";  // one axis each
    if (ImGui::Checkbox("Align overlaps", &m.useReg)) ch = true;
    std::string tEn = fmt("Align neighboring tiles using overlap correlation (search +/-%d px around stage positions; pairs with r >= %.2f are used).\n"
                          "Measured on Z mean by default (some slices may be blank if the sample is tilted) or the slice chosen with 'Re-align slice'.\n"
                          "Stage coordinates are mapped with scale %.3f / %.3f and rotation %.2f deg (from the recording's session.json; 1 and 0 without it); overlaps blend by distance from tile edges",
                          kRegSearch, kRegMinNcc, m.axes.scale[0], m.axes.scale[1], m.axes.rotDeg);
    std::string tJa = fmt("隣どうしのタイルを、重なりの相関で合わせる (ステージの位置から ±%d 画素を探す。相関 %.2f 以上の組だけ使う)。\n"
                          "測る像は Z の平均 (既定。1 つの段では、傾いた試料のタイルに何も写っていないことがある) か、「この面で合わせ直す」の面。\n"
                          "ステージの位置は、像の動きの縮尺 %.3f / %.3f と回り %.2f° を掛けて置く (記録の session.json から。なければ 1 と 0)。"
                          "重なりは、各タイルの端からの距離で重みを付けて混ぜる",
                          kRegSearch, kRegMinNcc, m.axes.scale[0], m.axes.scale[1], m.axes.rotDeg);
    for (const Mosaic::Pair& q : m.pairs) {
        tEn += fmt("\nr%dc%d - r%dc%d: r = %.2f, (%+d, %+d) px from stage%s", m.row[size_t(q.a)], m.col[size_t(q.a)],
                   m.row[size_t(q.b)], m.col[size_t(q.b)], q.ncc, q.offX, q.offY, q.used ? "" : " (unused)");
        tJa += fmt("\nr%dc%d - r%dc%d: 相関 %.2f、ステージの位置から (%+d, %+d) 画素%s", m.row[size_t(q.a)], m.col[size_t(q.a)],
                   m.row[size_t(q.b)], m.col[size_t(q.b)], q.ncc, q.offX, q.offY, q.used ? "" : " (使わない)");
    }
    tip(tEn, tJa);
    ImGui::SameLine();
    ImGui::TextDisabled("%d / %zu pairs (%s)", m.pairsUsed(), m.pairs.size(), m.regZ < 0 ? "Z mean" : fmt("z %d", m.regZ + 1).c_str());
    tip(tEn, tJa);
    const char* realignLbl = "Re-align slice";
    gui::sameLineIfFits(ImGui::CalcTextSize(realignLbl).x + ImGui::GetStyle().FramePadding.x * 2);
    bool again = ImGui::SmallButton(realignLbl);
    tip("Recompute overlap alignment on the currently displayed t / z slice", "いま表示している t / z の面で重なりを測り直す");
    bool mean = false;
    if (ref_ && ref_->Z > 1) {
        const char* zMeanLbl = "Use Z mean";
        gui::sameLineIfFits(ImGui::CalcTextSize(zMeanLbl).x + ImGui::GetStyle().FramePadding.x * 2);
        mean = ImGui::SmallButton(zMeanLbl);
        tip("Recompute overlap alignment using Z mean (initial default on open)", "Z の平均で重なりを測り直す (開いたときの合わせ方)");
    }
    if (ch || again || mean) {
        ImageAxes ax = m.axes;
        ax.x = imageX_, ax.y = imageY_;
        m.registerTiles(again ? t_ : 0, again ? z_ : (ref_ && ref_->Z > 1 ? -1 : 0), ax);
        markFrameDirty();
    }
}

// The pixel size: the file's unless typed here, kept for the recording (<name>_pixel_size.json in _cached)
// and used by everything that reads it (the scale bar, the ROIs in µm, Signal Extraction, the export, neo2p).
void ViewerApp::pixelSizeControls() {
    const Recording& r = *ref_;
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("µm/px");
    ImGui::SameLine();
    const float w = 70 * scale_;
    bool done = false;
    ImGui::SetNextItemWidth(w);
    ImGui::InputDouble("##pxx", &pxEdit_[0], 0, 0, "%.4f");
    done |= ImGui::IsItemDeactivatedAfterEdit();
    tip("Pixel size in x [µm/px]. Type to set it (kept for this recording); the file's value by default",
        "x の画素の大きさ [µm/画素]。入力して決める (この記録に保存)。既定はファイルの値");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(w);
    ImGui::InputDouble("##pxy", &pxEdit_[1], 0, 0, "%.4f");
    done |= ImGui::IsItemDeactivatedAfterEdit();
    tip("Pixel size in y [µm/px]", "y の画素の大きさ [µm/画素]");
    if (r.scaleGiven) {
        ImGui::SameLine();
        if (ImGui::SmallButton("File's")) pxApply_ = true, pxApplyVal_[0] = pxApplyVal_[1] = 0;
        tip(r.fileStep[0] > 0 ? fmt("Back to the file's: %.4f x %.4f µm/px", r.fileStep[0], r.fileStep[1])
                              : std::string("Back to the file's (it gives none: 1 µm/px shown)"),
            r.fileStep[0] > 0 ? fmt("ファイルの値に戻す: %.4f x %.4f µm/画素", r.fileStep[0], r.fileStep[1])
                              : std::string("ファイルの値に戻す (ファイルにないので 1 µm/画素 で表示)"));
    }
    if (done && pxEdit_[0] > 0) {
        if (pxEdit_[1] <= 0) pxEdit_[1] = pxEdit_[0];
        if (std::fabs(pxEdit_[0] - r.cfg.step[1]) > 1e-9 || std::fabs(pxEdit_[1] - r.cfg.step[2]) > 1e-9 || !r.scaleKnown)
            pxApply_ = true, pxApplyVal_[0] = pxEdit_[0], pxApplyVal_[1] = pxEdit_[1];
    } else if (done) {
        pxEdit_[0] = r.cfg.step[1], pxEdit_[1] = r.cfg.step[2];  // (0 or less: not a size)
    }
    ImGui::TextDisabled("%s", r.scaleGiven ? "(given by hand)" : r.scaleKnown ? "(from the file)" : "(not in the file: 1 µm/px shown)");
}

void ViewerApp::info() {
    const Recording& r = *ref_;
    const ConfigInfo& c = r.cfg;
    if (mosaic_) {
        const Mosaic& m = *mosaic_;
        ImGui::TextDisabled("%zu tiles, %.0f x %.0f µm", m.tiles.size(), m.fullW * c.step[1], m.fullH * c.step[2]);
        tip(fmt("Mosaic %d x %d px%s\n", m.W, m.H, m.decim > 1 ? fmt(" (1/%d binned)", m.decim).c_str() : "") +
                (m.stageFrom.empty() ? "No stage positions: laid out on a non-overlapping row/col grid"
                                     : "Placed by stage coordinates (" + m.stageFrom + ") with overlap blending"),
            fmt("合成 %d x %d 画素%s\n", m.W, m.H, m.decim > 1 ? fmt(" (1/%d に間引き)", m.decim).c_str() : "") +
                (m.stageFrom.empty() ? "ステージの位置がないので、行と列で重ならないように並べた"
                                     : "ステージの位置 (" + m.stageFrom + ") で並べ、重なりは平均"));
    }
    std::string s = fmt("%s%d x %d px, %.0f x %.0f µm, ", mosaic_ ? "Per tile: " : "", r.W, r.H, c.range[1], c.range[2]);
    s += r.planes > 1 ? fmt("%d %s x %d ch", r.planes, r.framesPerCycle > 1 ? "planes" : "paths", r.adCh) : fmt("%d ch", r.adCh);
    if (r.T > 1) s += fmt(", %d frames", r.T);
    if (r.Z > 1) s += fmt(", Z %d steps x %.2f µm", r.Z, c.step[3]);
    ImGui::PushTextWrapPos(0);
    ImGui::TextDisabled("%s", s.c_str());
    ImGui::PopTextWrapPos();
    localCacheControls();
    if (!mosaic_ && !(rec_ && rec_->joined())) pixelSizeControls();
    else if (rec_ && rec_->joined())  // (each recording's own: set on it alone, the session takes the first's)
        ImGui::TextDisabled("%.4f x %.4f µm/px (the first recording's)", r.cfg.step[1], r.cfg.step[2]);
    std::string moreEn = fmt("%.3f x %.3f µm/px, %.2f GB", c.step[1], c.step[2], r.bytes() / 1e9);
    std::string moreJa = fmt("%.3f x %.3f µm/画素、%.2f GB", c.step[1], c.step[2], r.bytes() / 1e9);
    if (c.average > 1) {
        moreEn += fmt(", %d-frame avg", c.average);
        moreJa += fmt("、%d 枚平均", c.average);
    }
    if (c.recordS >= 0) {
        moreEn += fmt(", %.1f s", c.recordS);
        moreJa += fmt("、記録 %.1f 秒", c.recordS);
    }
    if (r.tiff) {
        moreEn += "\n" + r.source;
        moreJa += "\n" + r.source;
    } else {
        const std::string cfgLine = r.parts.empty() ? std::string("\n(joined recordings)")
                                                    : fmt("\nConfig: %s\nFileDataOrderNum:", u8(r.parts.front().config.filename()).c_str());
        moreEn += cfgLine;
        moreJa += cfgLine;
        for (int o : c.order) {
            const std::string os = fmt(" %d", o);
            moreEn += os;
            moreJa += os;
        }
    }
    moreEn += fmt("\nAD 0 V = %.0f", c.adZero);
    moreJa += fmt("\nAD 0 V = %.0f", c.adZero);
    if (c.hasStage) {
        moreEn += fmt("\nStage x %.1f, y %.1f, z %.1f µm (first split)", c.stage[0], c.stage[1], c.stage[2]);
        moreJa += fmt("\nステージ x %.1f, y %.1f, z %.1f µm (最初の分割)", c.stage[0], c.stage[1], c.stage[2]);
    }
    if (r.session.is_object()) {
        const std::string nm = r.session.value("name", std::string());
        moreEn += "\n" + nm + "_session.json present";
        moreJa += "\n" + nm + "_session.json あり";
    }
    moreEn += r.filledBlocks < 0 ? "\nMissing blocks: unknown (no frames.csv)" : fmt("\nMissing blocks: %d", r.filledBlocks);
    moreJa += r.filledBlocks < 0 ? "\n欠けたブロック: 不明 (frames.csv なし)" : fmt("\n欠けたブロック: %d", r.filledBlocks);
    tip(moreEn, moreJa);
    if (r.filledBlocks > 0) {
        ImGui::TextColored(kWarn, "Missing blocks: %d", r.filledBlocks);
        tip("Blocks dropped during acquisition and zero-filled by the acquisition software (filled entries in <name>_frames.csv).\n"
            "Excluded from projections, ROI traces (NaN), and motion correction; remain zero in display and exports (<file>_missing.csv lists them on export)",
            "記録中にフレームが届かず、取得ソフトがゼロで埋めたブロック (<name>_frames.csv の filled)。\n"
            "投影、ROI のトレース (NaN)、揺れ補正からは外す。表示と書き出しではゼロのまま (書き出すと <ファイル名>_missing.csv に一覧)");
    }
    if (!r.note.empty()) ImGui::TextColored(kWarn, "%s", r.note.c_str());
    // Planes by frame: a time series whose frames cycle through n focuses, as n planes.
    if (!mosaic_ && rec_ && !rec_->joined() && r.tiff && r.Z == 1 && (r.planes == 1 || r.framesPerCycle > 1) && r.T * r.framesPerCycle >= 4) {
        int n = r.framesPerCycle;
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Planes by frame");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(70 * scale_);
        ImGui::BeginDisabled(openJob_ != nullptr);  // a folder being listed: the recording may be about to go
        if (ImGui::BeginCombo("##planesbyframe", fmt("%d", n).c_str())) {
            for (int k = 1; k <= 4; ++k)
                if (ImGui::Selectable(fmt("%d", k).c_str(), k == n) && k != n) planesByFrame_ = k;
            ImGui::EndCombo();
        }
        ImGui::EndDisabled();
        tip("Split a time series whose frames cycle across n focal planes (e.g., an ND2 time loop) into n planes.\n"
            "With n = 2, even frames (0, 2, ...) and odd frames (1, 3, ...) become 2 planes, advancing t by 1 every n frames.\n"
            "Reopens the recording when changed; saved in _cached for subsequent opens and signal extraction. Set 1 to restore",
            "フレームごとに焦点を切り替えて撮った時系列 (ND2 の時間ループなど) を面に分ける。\n"
            "n = 2 なら偶数フレーム (0, 2, ...) と奇数フレーム (1, 3, ...) が 2 つの面になる。t は n フレームで 1 つ進む。\n"
            "選ぶと記録を開き直す。選んだ数は _cached に残り、次に開いたときと信号抽出にも使われる。1 で元に戻す");
    }
}

std::string ViewerApp::chName(int c) const {
    const int n = chNumber(c);
    if (ref_) {
        const auto it = ref_->chLabel.find(n);
        if (it != ref_->chLabel.end() && !it->second.empty()) return it->second;
    }
    return fmt("Ch%d", n - 1);  // from 0, as System.exe numbers its PMTs
}

bool ViewerApp::chDelayed(int c) const {
    if (ref_) {
        const auto it = ref_->chDelayed.find(chNumber(c));
        if (it != ref_->chDelayed.end()) return it->second;
    }
    return delayedName(chName(c));
}

std::string ViewerApp::lutColourName(int c) const {
    const auto& cols = luts_[size_t(lut_)].colours;
    const int n = chNumber(c);
    int k = n - 1;  // its place among the colours: as session.json gives it, else its number
    if (ref_) {
        const auto it = ref_->chPlace.find(n);
        if (it != ref_->chPlace.end()) k = it->second;
    }
    return k >= 0 && k < int(cols.size()) ? cols[size_t(k)] : "grey";
}

void ViewerApp::makeRatio(const std::vector<std::pair<const Frame*, const Frame*>>& pairs, Frame& f) const {
    const int W = pairs.empty() ? viewW() : pairs[0].first->width, H = pairs.empty() ? viewH() : pairs[0].first->height;
    f.width = W, f.height = H, f.channels = 1;
    const size_t px = size_t(W) * size_t(H);
    f.pixels.assign(px, INT16_MIN);
    f.initInvalid(true);
    f.gaps = pairs.empty() ? std::vector<uint64_t>() : pairs[0].first->gaps;
    const int c = ratioCh_;
    const double zero = (ref_ ? ref_->cfg.adZero : 0.0) + ratioOff_;
    const bool delta = ratioDelta(), same = ratioSame();
    // R0 (F0 for the same path) not there, or a projection (not what R0 is the mean of): nothing shown
    if ((delta || same) && (ratioOnProjection() || !r0Ready() || r0_.size() != px)) return;
    // Each pair's own ratio per pixel, then their mean (the pixels whose den is above the zero); the same path: F / F0
    std::vector<double> sum(px, 0.0);
    std::vector<int> cnt(px, 0);
    for (const auto& [a, b] : pairs) {
        if (a->width != W || a->height != H || b->width != W || b->height != H || c >= a->channels || c >= b->channels) continue;
        for (size_t i = 0; i < px; ++i) {
            double value;
            if (neo2p::core::vproc::ratioSample(*a, *b, i, c, zero, same, same ? r0_.data() : nullptr, value)) sum[i] += value, ++cnt[i];
        }
    }
    const double scale = ratioScale();
    for (size_t i = 0; i < px; ++i) {
        if (!cnt[i]) continue;
        double v = sum[i] / cnt[i];
        if (delta && same) {  // dF/F0 = F / F0 - 1
            v -= 1;
        } else if (delta) {  // R / R0 - 1, R0 the pixel's mean R over time
            if (!neo2p::core::finiteBits(r0_[i]) || !(r0_[i] > 0)) continue;
            v = v / r0_[i] - 1;
        }
        // In range before rounding (a review: lround past a 32-bit long gave LONG_MIN, a bright pixel dark)
        f.invalid[(i / W) * f.invalidRowWords() + (i % W) / 64] &= ~(uint64_t(1) << (i % W % 64));
        f.pixels[i] = int16_t(std::lround(std::clamp(v * scale, -32767.0, 32767.0)));
    }
    f.compactInvalid();
}

int ViewerApp::r0First() const {
    if (!rec_ || rec_->T < 2) return 0;
    int k = 0;
    if (times_.size() == size_t(rec_->T))
        while (k < rec_->T - 1 && times_[size_t(k)] - times_[0] < ratioSkipS_) ++k;
    else
        k = int(std::lround(ratioSkipS_));
    return std::clamp(k, 0, rec_->T - 1);
}

std::string ViewerApp::r0Wanted() const {
    if (!ratioShown() || !ratioNeedsR0()) return "";  // ΔR/R0, or the same path's F0 (R and ΔR/R0)
    // proc().key(): the motion correction and, on Z stacks, the 3D filters (a review: R filtered, R0 not)
    return fmt("%d %d %d/%d c%d off %.6g from %d max %d proc %s al %p", entry_, z_, ratioNum_, ratioDen_, ratioCh_, ratioOff_, r0First(),
               projMaxFrames_, proc().key().c_str(), (const void*)shownAlign().get());
}

void ViewerApp::cancelR0() {
    if (!r0Job_) return;
    r0Job_->cancel = true;
    if (r0Job_->th.joinable()) r0Job_->th.join();
    r0Job_.reset();
}

void ViewerApp::maintainR0() {
    if (r0Job_ && r0Job_->done) {  // done: kept (cancelled: dropped)
        if (r0Job_->th.joinable()) r0Job_->th.join();
        if (!r0Job_->cancel && !r0Job_->r0.empty()) r0Key_ = r0Job_->key, r0_ = std::move(r0Job_->r0), markRatioDirty();
        r0Job_.reset();
    }
    const std::string want = r0Wanted();
    if (want.empty() || want == r0Key_ || (r0Job_ && r0Job_->key == want)) return;
    if (ImGui::IsAnyItemActive()) return;  // "R0 from" or Offset being dragged: when it is let go
    // "R0 from" [s] not on a DCIMG's times while they are evenly spread (its footers being read): when they are in, not
    // on these first (a gap would take other frames). Not read at all: on the even times, as noted.
    if (ratioSkipS_ > 0 && rec_ && rec_->frameSecondsPending()) return;
    cancelR0();
    auto j = std::make_unique<R0Job>();
    j->key = want;
    const Recording* r = rec_.get();
    const ViewProc vp = proc();
    const std::shared_ptr<const AlignTable> al = shownAlign();  // as shown (a review: R aligned, R0 not)
    const int num = ratioNum_, den = ratioDen_, ch = ratioCh_, z = z_, k0 = r0First(), n = r->T - k0;
    const int count = projMaxFrames_ > 0 ? std::min(n, projMaxFrames_) : n;
    const double zero = r->cfg.adZero + ratioOff_;  // as makeRatio's
    j->total = count;
    R0Job* jp = j.get();
    j->th = gui::jobThread("Ratio baseline", [jp](const std::string&) { jp->r0.clear(), jp->done = true; }, [jp, r, vp, al, num, den, ch, z, k0, n, count, zero] {
        motion::ThreadPool pool(0);
        const size_t px = size_t(r->W) * size_t(r->H);
        std::vector<double> sum(px, 0.0);  // each pixel's R(t) summed, over the frames whose den is above the zero
        std::vector<int> cnt(px, 0);
        int used = 0;
        Frame a, b, g;
        // The frame of plane s at t as shown: with the 3D filters on a Z stack, the filtered stack's step z (each step
        // motion-corrected, then filtered across Z, as the display's stack); else the frame, motion-corrected
        const bool filtered = vp.filters() && r->Z > 1;
        const auto shown = [&](int s, int t, Frame& f) {
            if (filtered) {
                std::vector<Frame> st = processedStack(*r, nullptr, t, s, vp, pool, jp->cancel);
                if (z >= int(st.size())) return false;
                f = std::move(st[size_t(z)]);
                return true;
            }
            if (vp.scan) return vp.scan->frame(*r,t,z,s,f,vp.motion.get(),al.get(),nullptr,true,&pool);
            if (!viewer::planeFrame(*r, t, z, s, nullptr, f)) return false;
            if (vp.motion && vp.motion->apply(s, t, z, f, g, pool)) std::swap(f, g);
            return true;
        };
        for (int i = 0; i < count && !jp->cancel; ++i) {
            const int t = k0 + int(int64_t(i) * n / count);  // spread evenly, as the projections
            jp->progress = i + 1;
            if (r->missing(t, z, num) || r->missing(t, z, den)) continue;
            const bool same = num == den;
            if (!shown(num, t, a) || (!same && !shown(den, t, b))) continue;
            if (al && !vp.scan && al->apply(num, a, g, pool)) std::swap(a, g);
            if (!same && al && !vp.scan && al->apply(den, b, g, pool)) std::swap(b, g);
            const Frame& denFrame = same ? a : b;
            if (ch >= a.channels || ch >= denFrame.channels || size_t(a.width) * a.height != px || size_t(denFrame.width) * denFrame.height != px)
                continue;
            for (size_t k = 0; k < px; ++k) {
                double value;
                if (neo2p::core::vproc::ratioSample(a, denFrame, k, ch, zero, same, nullptr, value)) sum[k] += value, ++cnt[k];
            }
            ++used;
        }
        if (!jp->cancel && used) {
            jp->r0.resize(px);
            for (size_t k = 0; k < px; ++k) jp->r0[k] = cnt[k] ? float(sum[k] / cnt[k]) : std::numeric_limits<float>::quiet_NaN();
        }
        jp->done = true;
    });
    r0Job_ = std::move(j);
}

void ViewerApp::ratioControls() {
    const Recording& r = *rec_;
    bool redraw = ImGui::Checkbox("Ratio##ratio", &ratioOn_);
    // R's range from the image it gives (0.5 - 1.5 saturated); ΔR/R0 keeps its own (-2.5 .. 5 %).
    const bool autoR = ratioMode_ == 0;
    if (redraw && ratioOn_) ratioAuto_ = autoR;
    tip("Show one more image: one path divided by another, pixel by pixel ((num - offset) / (den - offset), each less the 0 V value first).\n"
        "ROIs placed on the ratio image trace the mean of their pixels' own ratios (pixels whose den is not above the offset left out;\n"
        "baseline and ΔF/F apply to it; Subtract neuropil does not: it is of intensities, not of ratios)",
        "もう 1 枚、パスどうしを画素ごとに割った像を出す ((分子 − オフセット) / (分母 − オフセット)。どちらも先に 0 V の値を引く)。\n"
        "ratio の像に置いた ROI は、ROI の画素ごとの比の平均を時系列にする (分母がオフセット以下の画素は除く。baseline・ΔF/F はかかる。\n"
        "Subtract neuropil は蛍光の値から引くもので比にはかけない)");
    if (!ratioOn_) {
        if (redraw) markRatioDirty();
        return;
    }
    const auto planeCombo = [&](const char* id, int& v) {
        ImGui::SetNextItemWidth(std::max(60 * scale_, (ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(" / ").x) / 2));
        if (ImGui::BeginCombo(id, r.planeName(v).c_str())) {
            for (int s = 0; s < std::min(r.planes, kMaxPlanes); ++s)
                if (ImGui::Selectable(fmt("%s##%d", r.planeName(s).c_str(), s).c_str(), s == v)) v = s, redraw = true, ratioAuto_ = autoR;
            ImGui::EndCombo();
        }
    };
    planeCombo("##rnum", ratioNum_);
    tip("Numerator path", "分子のパス");
    ImGui::SameLine(0, 0);
    ImGui::TextUnformatted(" / ");
    ImGui::SameLine(0, 0);
    planeCombo("##rden", ratioDen_);
    tip("Denominator path", "分母のパス");
    if (ratioSame()) {  // the same path over itself (as the acquisition software's "the same channel twice")
        if (r.T > 1) ImGui::TextDisabled("Same path: F / F0, ΔF / F0 (F0 its mean)");
        else ImGui::TextColored(kWarn, "Same path: needs a time series (F / F0)");
        tip("The same path over itself shows its change over time: R = F / F0, ΔR/R0 = F / F0 - 1 (dF/F0),\n"
            "F0 each pixel's mean F over time (from 'F0 from' on, Max frames of them, as shown), each less the 0 V value and the Offset.\n"
            "ROIs on it trace F (less the same); the plots' ΔF/F gives their change",
            "同じパスどうしは時間の変化を出す: R = F / F0、ΔR/R0 = F / F0 − 1 (dF/F0)。\n"
            "F0 は画素ごとの時間平均の F (「F0 from」以降の Max frames 枚、表示しているとおりの像で)。どちらも 0 V の値と Offset を引いてから。\n"
            "この像に置いた ROI は F (同じく引いた値) を時系列にする。変化はグラフの ΔF/F で");
    }
    if (r.adCh > 1) {
        ImGui::SetNextItemWidth(-1);
        if (ImGui::BeginCombo("##rch", chName(ratioCh_).c_str())) {
            for (int c = 0; c < std::min(r.adCh, kMaxChannels); ++c)
                if (ImGui::Selectable(chName(c).c_str(), c == ratioCh_)) ratioCh_ = c, redraw = true, ratioAuto_ = autoR;
            ImGui::EndCombo();
        }
        tip("Channel of the ratio", "比を取る ch");
    }
    const char* defLabel = "Default##roff";
    ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize("Default").x - ImGui::GetStyle().FramePadding.x * 2 -
                            ImGui::GetStyle().ItemSpacing.x);
    redraw |= ImGui::DragFloat("##roff", &ratioOff_, 1, -32768, 32767, "Offset %.0f");
    tip(fmt("Subtracted from both paths before dividing, in the values shown (after the 0 V value %.0f is subtracted)%s.\n"
            "E.g. the camera's dark level, so that the ratio is of the signal",
            r.cfg.adZero, r.valueShift ? "; this recording's values are camera counts / 2" : ""),
        fmt("割る前に両方のパスから引く値 (表示している値で。0 V の値 %.0f を引いた後)%s。\n"
            "カメラの暗レベルなど: 信号どうしの比にするため",
            r.cfg.adZero, r.valueShift ? "。この記録の値はカメラのカウント ÷ 2" : ""));
    // Default ("a button that subtracts the default offset"): the camera's own offset from the file, as shown.
    ImGui::SameLine();
    const bool known = r.cameraOffset >= 0;
    const double def = known ? r.cameraOffset / double(1 << r.valueShift) : 0.0;
    ImGui::BeginDisabled(!known);
    if (ImGui::Button(defLabel)) ratioOff_ = float(def), redraw = true, ratioAuto_ = autoR;  // R's range again for it
    ImGui::EndDisabled();
    tip(known ? fmt("Set Offset to the camera's offset from the file: %.0f counts%s = %.0f as shown (HCImage's eOffset1; electrons = (counts - offset) x eCoeff1). "
                    "The ratio range is set again as Auto",
                    r.cameraOffset, r.valueShift ? " / 2" : "", def)
              : std::string("The file has no camera offset (only a DCIMG's eOffset1 is read)"),
        known ? fmt("Offset をファイルにあるカメラのオフセットにする: %.0f カウント%s = 表示の値で %.0f (HCImage の eOffset1。電子数 = (カウント − オフセット) × eCoeff1)。"
                    "比の範囲も Auto と同じに決め直す",
                    r.cameraOffset, r.valueShift ? " ÷ 2" : "", def)
              : std::string("このファイルにはカメラのオフセットがない (読むのは DCIMG の eOffset1 だけ)"));
    // R or ΔR/R0 (a ratio dF/F).
    ImGui::BeginDisabled(r.T < 2);
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Show");
    ImGui::SameLine();
    redraw |= ImGui::RadioButton(ratioSame() ? "F/F0##rmode" : "R##rmode", &ratioMode_, 0);
    tip("The ratio itself, R = num / den", "比そのもの R = 分子 / 分母");
    ImGui::SameLine();
    redraw |= ImGui::RadioButton(ratioSame() ? "ΔF/F0##rmode" : "ΔR/R0##rmode", &ratioMode_, 1);
    tip("Each pixel's ratio relative to its own mean ratio over time: R / R0 - 1, R0 = the pixel's R(t) averaged over time (from 'R0 from' on;\n"
        "Max frames of them spread evenly, motion-corrected when shown so; computed on opening it and again when the Offset changes).\n"
        "Static differences (vessels, inside / outside the brain) cancel and only changes over time remain\n"
        "(a ratio dF/F; another form divides by mean(g) / mean(v) instead)",
        "画素ごとに、その画素の時間平均の比に対する比: R / R0 − 1。R0 = その画素の R(t) の時間平均 (「R0 from」以降の、Max frames 枚を均等に。\n"
        "揺れ補正を表示しているときは補正した像で。選んだときと Offset を変えたときに計算する)。場所ごとの違い (血管、脳の内と外) は打ち消し合い、\n"
        "時間の変化だけが残る (比の dF/F。mean(g) / mean(v) で割る形もある)");
    ImGui::EndDisabled();
    if (ratioNeedsR0()) {  // ΔR/R0, or the same path's F0
        const bool hasTimes = times_.size() == size_t(r.T);
        ImGui::SetNextItemWidth(-1);
        if (ImGui::DragFloat("##rskip", &ratioSkipS_, hasTimes ? 0.1f : 1.f, 0, 1e6f,
                             ratioSame() ? (hasTimes ? "F0 from %.1f s" : "F0 from frame %.0f") : (hasTimes ? "R0 from %.1f s" : "R0 from frame %.0f"),
                             ImGuiSliderFlags_AlwaysClamp))
            redraw = true;
        tip("R0's mean leaves out the time before this (the MATLAB script's waitSec: e.g. the first seconds before the stimuli or while bleaching settles)",
            "R0 の平均にこれより前は入れない (MATLAB の waitSec: 刺激の前や褪色が落ち着くまでの最初の数秒など)");
        if (ratioSkipS_ > 0 && rec_ && rec_->frameSecondsPending())
            ImGui::TextDisabled("%s", tipText(fmt("%s waits for the frames' own times (being read from the hard disk)", ratioSame() ? "F0" : "R0"),
                                              fmt("%s はフレームの時刻を待っている (ハードディスクから読み込み中)", ratioSame() ? "F0" : "R0"))
                                          .c_str());
        if (r0Job_) {
            const float f = r0Job_->total ? float(r0Job_->progress) / float(r0Job_->total) : 0.f;
            ImGui::ProgressBar(f > 0 ? f : -float(ImGui::GetTime()), ImVec2(-1, 0), fmt("%s %d / %d frames", ratioSame() ? "F0" : "R0", int(r0Job_->progress), r0Job_->total).c_str());
        }
    }
    if (redraw) markRatioDirty();
}

// The ratio image's own LUT and range, in Display under the channels' ("an LUT of its own for
// the ratio image"): the channels' LUT does not go on it.
void ViewerApp::ratioLutControls() {
    bool redraw = false;
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Ratio LUT");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(-1);
    if (ImGui::BeginCombo("##rcmap", kRatioCmaps[std::clamp(ratioCmap_, 0, int(std::size(kRatioCmaps)) - 1)])) {
        for (int k = 0; k < int(std::size(kRatioCmaps)); ++k)
            if (ImGui::Selectable(kRatioCmaps[k], k == ratioCmap_)) ratioCmap_ = k, redraw = true;
        ImGui::EndCombo();
    }
    tip("Colours of the ratio image only (a colormap, or one colour from black). The channels' LUT above does not apply to it",
        "ratio の像だけの色 (カラーマップ、または黒からの 1 色)。上の ch の LUT はかからない");
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(ratioSame() ? (ratioDelta() ? "ΔF/F0" : "F/F0") : ratioDelta() ? "ΔR/R0" : "Ratio");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize("Auto").x - ImGui::GetStyle().FramePadding.x * 2 -
                            ImGui::GetStyle().ItemSpacing.x);
    if (ratioDelta()) {
        redraw |= ImGui::DragFloatRange2("##drange", &deltaLo_, &deltaHi_, 0.05f, -300.f, 300.f, "%.2f %%", "%.2f %%");
        tip("ΔR/R0 shown from the LUT's bottom (left) to its top (right), in % (the MATLAB script's crange: -2.5 .. 5 %)",
            "LUT の下 (左) から上 (右) にする ΔR/R0 の範囲 [%] (MATLAB の crange: −2.5 〜 5 %)");
    } else {
        redraw |= ImGui::DragFloatRange2("##rrange", &ratioLo_, &ratioHi_, 0.005f, -32.f, 32.f, "%.3f", "%.3f");
        tip("Ratio shown from the LUT's bottom (left) to its top (right)", "LUT の下 (左) から上 (右) にする比の範囲");
    }
    ImGui::SameLine();
    if (ImGui::Button("Auto##ratio")) ratioAuto_ = redraw = true;
    tip("Set the ratio range once from the ratio image shown (2nd-98th percentiles)", "比の範囲を、いま表示している ratio の像から 1 回だけ決める (2 〜 98 パーセンタイル)");
    if (redraw) markDisplayDirty();
}

// The frames' mean for the display, at the bottom of Display's Play group (; among the channels' before).
void ViewerApp::averageControl() {
    if (rec_ && rec_->T > 1) {  // the frames' mean 
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Average");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(150 * scale_);
        ImGui::BeginDisabled(proj_ != 0);
        if (ImGui::SliderInt("##dispavg", &dispAvg_, 1, 16, dispAvg_ > 1 ? "%d frames" : "1 frame (off)", ImGuiSliderFlags_AlwaysClamp)) markFrameDirty();
        ImGui::EndDisabled();
        tip("Display only: average current frame with the preceding N - 1 frames (excluding missing frames), applied after motion correction and before ref-day alignment.\nDoes not affect ROI traces, projections, or exports; disabled while showing a projection",
            "表示だけ: 今のフレームとその前の N - 1 枚 (欠けたフレームは除く) の平均を出す。揺れ補正済みなら補正してから平均し、"
            "基準に合わせるはその後。\nROI の時系列、投影、書き出しは変わらない。投影を出している間は効かない");
    }
}

void ViewerApp::displayControls() {
    bool redraw = false;
    const bool pxMinBefore = pxMinShown();
    tip("Display settings only: does not modify recording data", "表示だけの設定: 記録のデータは変わらない");
    int sp = split_ ? 1 : 0;
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("ch");
    ImGui::SameLine(40 * scale_);
    redraw |= ImGui::RadioButton("Merge", &sp, 0);
    ImGui::SameLine();
    redraw |= ImGui::RadioButton("Split", &sp, 1);
    split_ = sp == 1;
    {  // Auto Once: the ranges from the image shown, once (as the acquisition software's)
        const char* label = "Auto once";
        const float bw = ImGui::CalcTextSize(label).x + ImGui::GetStyle().FramePadding.x * 2;
        ImGui::SameLine();
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.f, ImGui::GetContentRegionAvail().x - bw));
        if (ImGui::Button(label)) autoOnce_ = true, redraw = true;
        tip("Set display ranges once from the currently displayed image (5th-99.98th percentiles per channel)",
            "表示レンジを、いま表示している像から 1 回だけ決める (ch ごとに 5 〜 99.98 パーセンタイル)");
    }
    redraw |= ImGui::Checkbox("Saturation", &showSat_);
    tip("Highlight pixels >= display range max (red for grayscale, complementary hue for colors).\n"
        "Set max to 16383 (+1 V, AD full scale) to inspect AD saturation",
        "表示レンジの上限以上の画素を、グレーなら赤、色なら反対の色相 (マゼンタ → 緑など) で塗る。\n"
        "上限を 16383 (+1 V、AD の最大) にすると AD の飽和が見える");
    ImGui::SameLine();
    if (ImGui::Checkbox("Subtract min", &subMin_)) {
        redraw = true;
        if (subMin_ && recMin_.empty() && !minJob_) startMin();
        if (subMin_ && subMinPx_) startPxMin();
    }
    {
        std::string vals;
        for (size_t s = 0; s < recMin_.size(); ++s)
            for (size_t c = 0; c < recMin_[s].size(); ++c)
                vals += fmt("\n  %s%s%s: %d", ref_->planes > 1 ? ref_->planeName(int(s)).c_str() : "", ref_->planes > 1 ? " " : "",
                            chName(int(c)).c_str(), recMin_[s][c]);
        const double zeroV = ref_ ? ref_->cfg.adZero : double(kDisplayLo);
        tip(fmt("Subtract each path/channel's darkest value across the entire recording (all t and Z), shifting the display range so that minimum aligns with 0 V (%.0f).\n"
                "Ignores 0 (no data) pixels and missing blocks; scans the whole recording once and caches in _cached\\<name>_min.json.\n"
                "Auto once and Reset apply relative to this shift. Display only: TIFF export, projections, ROIs, and pixel readouts use original values%s",
                zeroV, vals.empty() ? "" : ("\nDarkest values:" + vals).c_str()),
            fmt("記録全体 (全部の t と Z) で一番暗い値を、パスごと ch ごとに引いて見る: その値を 0 V (%.0f) として、表示レンジをその分ずらす。\n"
                "0 (データなし) の画素と欠けたブロックは数えない。初めての記録は全部を読んで測り、_cached\\<名前>_min.json に残す。\n"
                "Auto once と Reset はずらした上での値。表示だけ: TIFF の書き出し、投影、ROI、値の読み取りは元の値のまま%s",
                zeroV, vals.empty() ? "" : ("\n一番暗い値:" + vals).c_str()));
    }
    if (minJob_) {
        ImGui::SameLine();
        ImGui::TextDisabled("%d %%", minJob_->total ? 100 * (minJob_->before + minJob_->progress) / minJob_->total : 0);
        tip("Measuring darkest values across the recording", "記録全体の一番暗い値を測っている");
    }
    // Per pixel ("can Subtract min take each pixel's minimum").
    if (subMin_ && pxMinUsable()) {
        gui::sameLineIfFits(gui::checkboxWidth("Per pixel"));
        if (ImGui::Checkbox("Per pixel##submin", &subMinPx_)) {
            redraw = true;
            if (subMinPx_) startPxMin();
        }
        tip("Subtract each pixel's own darkest value across the recording (all t and Z) instead: the image shows F - Fmin, with 0 at 0 V.\n"
            "Differences between places (inside / outside the brain, vessels, uneven light) mostly cancel. The minimum is of the frames as recorded\n"
            "(before motion correction) and lies a little below the dark level (the noise's lowest). Scans the recording once and caches in\n"
            "_cached\\<name>_pxmin.u16. Display only (pixel readouts show F - Fmin); the TIFF export has its own Subtract pixel min",
            "代わりに、画素ごとに記録全体 (全部の t と Z) で一番暗い値を引く: 像は F − Fmin (0 V が 0)。\n"
            "場所による違い (脳の内と外、血管、照明のむら) はほぼ消える。最小値は記録のままのフレーム (揺れ補正の前) から取り、\n"
            "ノイズの一番低いところを拾うので暗レベルより少し低い。初めての記録は全部を読んで測り、_cached\\<名前>_pxmin.u16 に残す。\n"
            "表示だけ (値の読み取りも F − Fmin)。TIFF の書き出しには別に Subtract pixel min がある");
        if (pxMinJob_) {
            ImGui::SameLine();
            ImGui::TextDisabled("%d %%", pxMinJob_->total ? 100 * pxMinJob_->progress / pxMinJob_->total : 0);
            tip("Measuring each pixel's darkest value across the recording", "画素ごとに記録全体の一番暗い値を測っている");
        }
    }
    // The range a recording opens with: AD values 8192 .. 16384, an ND2 (not AD values) 0 .. its significant bits' top, a DCIMG 0 .. the 2^n - 1 above its first frame
    const bool counts = ref_ && ref_->displayMax > 0;
    const int resetLo = counts ? 0 : kDisplayLo, resetHi = counts ? ref_->displayMax : kDisplayHi;
    const std::string reset = fmt("Reset %d-%d", resetLo, resetHi);
    gui::sameLineIfFits(ImGui::CalcTextSize(reset.c_str()).x + ImGui::GetStyle().FramePadding.x * 2);
    if (ImGui::SmallButton((reset + "##reset").c_str())) {
        for (ChannelView& v : views_) v.lo = resetLo, v.hi = resetHi;
        if (perPlaneOn()) fillPlaneRanges();  // every plane's
        autoOnce_ = false, redraw = true;  // an Auto once still waiting for an image must not undo this
    }
    tip(counts ? fmt("Reset display range to 0-%d (%s)", resetHi, ref_->dcimg ? "2^n - 1 above this DCIMG's first frame" : "effective bit depth top for this ND2")
               : std::string("Reset display range to 8192-16384 (0 to +1 V)"),
        counts ? fmt("表示レンジを 0 〜 %d (%s) に戻す", resetHi, ref_->dcimg ? "この DCIMG の最初のフレームの最大を超える 2^n - 1" : "この ND2 の有効ビットの上限")
               : std::string("表示レンジを 8192 〜 16384 (0 〜 +1 V) に戻す"));
    ImGui::SetNextItemWidth(-1);
    if (ImGui::BeginCombo("##lut", luts_[size_t(lut_)].name.c_str())) {
        for (int i = 0; i < int(luts_.size()); ++i)
            if (ImGui::Selectable(luts_[size_t(i)].name.c_str(), i == lut_)) lut_ = i, redraw = true;
        ImGui::EndCombo();
    }
    const int C = std::min(ref_->adCh, kMaxChannels);
    // Per plane: each plane's own range; the plane chosen here is the one the ranges below set
    if (ref_->planes > 1) {
        if (ImGui::Checkbox("Per plane", &perPlane_)) {
            if (perPlane_) fillPlaneRanges();  // every plane from the shared ranges
            else if (rangePlane_ >= 0 && rangePlane_ < int(planeRanges_.size()))  // the shared ranges from the plane edited
                for (int c = 0; c < kMaxChannels; ++c)
                    views_[c].lo = planeRanges_[size_t(rangePlane_)][size_t(c)].lo, views_[c].hi = planeRanges_[size_t(rangePlane_)][size_t(c)].hi;
            redraw = true;
        }
        tip("Each plane keeps its own display range (Auto once sets every plane shown from its own image; Reset sets all).\n"
            "The colours and the channels shown stay common. The movie export uses each plane's range",
            "plane ごとに表示レンジを持つ (Auto once は表示中の各 plane を自分の像から決める。Reset は全部)。\n"
            "色と表示する ch は共通。動画の書き出しも plane ごとのレンジで");
        if (perPlaneOn()) {
            ImGui::SameLine();
            ImGui::SetNextItemWidth(-1);
            if (ImGui::BeginCombo("##rangeplane", ref_->planeName(rangePlane_).c_str())) {
                for (int s = 0; s < ref_->planes; ++s)
                    if (ImGui::Selectable(ref_->planeName(s).c_str(), s == rangePlane_)) rangePlane_ = s;
                ImGui::EndCombo();
            }
            tip("The plane whose ranges the rows below set", "下の行で設定する plane");
        }
    }
    std::vector<std::string> names;
    for (int c = 0; c < C; ++c) names.push_back(chName(c));
    const float rangeX = gui::afterCheckboxes(names, 70 * scale_);
    const bool own = perPlaneOn() && rangePlane_ >= 0 && rangePlane_ < int(planeRanges_.size());
    for (int c = 0; c < C; ++c) {
        ImGui::PushID(c);
        redraw |= ImGui::Checkbox(chName(c).c_str(), &views_[c].on);
        ImGui::SameLine(rangeX);
        ImGui::SetNextItemWidth(-1);
        int* lo = own ? &planeRanges_[size_t(rangePlane_)][size_t(c)].lo : &views_[c].lo;
        int* hi = own ? &planeRanges_[size_t(rangePlane_)][size_t(c)].hi : &views_[c].hi;
        redraw |= ImGui::DragIntRange2("##win", lo, hi, 5, 0, std::max(32767, resetHi), "%d", "%d");
        ImGui::PopID();
    }
    if (pxMinShown() != pxMinBefore) markFrameDirty();
    else if (redraw) markDisplayDirty();
    if (ratioShown()) {
        ImGui::Dummy(ImVec2(0, 6 * scale_));  // the ratio's rows apart from the channels' 
        ratioLutControls();
    }
    redraw = false;
    // The view's time and geometry after the channels' ("geometry controls should not sit among the channel controls"):
    // Average, then Interp, the motion correction / alignment shown, Rotate.
    ImGui::SeparatorText("Geometry");
    bool xi = !vopt_.xRaw, yi = !vopt_.yRaw;
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Interp");
    ImGui::SameLine();
    redraw |= ImGui::Checkbox("x##interp", &xi);
    if (rec_ && !rec_->gapMask.empty())
        tip(fmt("Interpolate along x (resonant axis): fill unsampled pixels from line neighbors. Uncheck for raw pixels (unfilled shown in navy).\n"
                "Unsampled pixels: %d px/frame, %.1f %% (from session.json scan.samples_per_pixel)",
                rec_->gapsPerFrame, 100.0 * rec_->gapsPerFrame / std::max(1, rec_->W * rec_->H)),
            fmt("x (レゾナントの向き) を補間する: サンプルの入らなかった画素を同じ行の隣から埋める。外すと生の画素 (その画素は紺)。\n"
                "サンプルの入らなかった画素: 1 フレーム %d 画素、%.1f %% (session.json の scan.samples_per_pixel から)",
                rec_->gapsPerFrame, 100.0 * rec_->gapsPerFrame / std::max(1, rec_->W * rec_->H)));
    else
        tip("Interpolate along x (resonant axis). Uncheck for raw nearest pixels (square blocks when zoomed). Gap pixel map is not stored in this recording",
            "x (レゾナントの向き) を補間する。外すと生の画素 (拡大したときに四角で)。補完した画素の位置は、この記録には残っていない");
    ImGui::SameLine();
    redraw |= ImGui::Checkbox("y##interp", &yi);
    tip("Interpolate along y (lines). Uncheck to draw each scan line as a flat band",
        "y (ライン) を補間する。外すとラインをそのまま帯で出す");
    if (motionCompatible() && !mosaic_) {  // measured (Processing) or read from <name>_motion.json 
        gui::sameLineIfFits(gui::checkboxWidth("Motion-corrected"));
        if (ImGui::Checkbox("Motion-corrected", &motionOn_)) afterProcChange();
        const MotionOptions& mo = motion_->opt;
        tip(fmt("View motion-corrected frames (uncheck for uncorrected; use Export 'Motion' for TIFF). %s%s%s, %s.\nShifts from %s",
                mo.nonrigid ? fmt("Non-rigid (block %s px)", mo.blockPx().c_str()).c_str() : "Rigid",
                mo.passes > 1 && !motion_->alongZ ? fmt(", %d passes", mo.passes).c_str() : "",
                mo.suite2p && !motion_->alongZ ? ", suite2p mode"
                : mo.nonrigid                  ? fmt(", max shift +/-%d px (block +/-%d px)", mo.maxRigid, mo.maxBlock).c_str()
                                               : fmt(", max shift +/-%d px", mo.maxRigid).c_str(),
                motion_->alongZ                  ? "aligning each Z step to the previous"
                : motion_->spreadReference() ? "using reference across whole recording"
                                                 : fmt("using mean of first %d frames", std::min(motion_->T, motion_->opt.refFrames)).c_str(),
                u8(motionFile().filename()).c_str()),
            fmt("揺れ補正したフレームを見る (外すと補正前。TIFF には Export の「揺れ補正」で)。%s%s%s、%s。\nずれは %s",
                mo.nonrigid ? fmt("非剛体 (ブロック %s px)", mo.blockPx().c_str()).c_str() : "剛体",
                mo.passes > 1 && !motion_->alongZ ? fmt("、%d 回", mo.passes).c_str() : "",
                mo.suite2p && !motion_->alongZ ? "、suite2p 方式"
                : mo.nonrigid                  ? fmt("、最大ずれ ±%d px (ブロック ±%d px)", mo.maxRigid, mo.maxBlock).c_str()
                                               : fmt("、最大ずれ ±%d px", mo.maxRigid).c_str(),
                motion_->alongZ                  ? "Z の段を 1 つ前の段に合わせて"
                : motion_->spreadReference() ? "記録全体から作った参照に合わせて"
                                                 : fmt("最初の %d 枚の平均に合わせて", std::min(motion_->T, motion_->opt.refFrames)).c_str(),
                u8(motionFile().filename()).c_str()));
    }
    if (alignCompatible() && alignable()) {  // aligned (Processing) or read from <name>_align.json (2026-10-26)
        if (ImGui::Checkbox("Align to ref", &alignOn_)) afterProcChange();
        tip(fmt("Resample frames into the reference day (%s) coordinates (after motion correction; affects ROI traces too). Uncheck for original FOV.\nFor TIFF export use Export 'Align to ref'",
                u8(fs::u8path(align_->reference).filename()).c_str()),
            fmt("この日のフレームを基準の日 (%s) の画素に直して見る (揺れ補正の後に。ROI の時系列も)。外すと元の位置。\nTIFF には Export の「基準に合わせる」で",
                u8(fs::u8path(align_->reference).filename()).c_str()));
        ImGui::SameLine();
        if (ImGui::Checkbox("Overlay", &overlay_)) {
            if (overlay_ && ovFor_ != align_ && !alignJob_) startAlign(true);  // the mean images again (read from the file)
            markDisplayDirty();
        }
        tip("Overlay reference day mean (red) and current day mean (cyan, warped if 'Align to ref' is checked; matching regions appear white).\n"
            "Builds mean images from the files if loaded from cache (requires reference file). Hidden while viewing a projection",
            "基準の日の平均 (赤) と、この日の平均 (水色。「基準に合わせる」なら合わせた後) を重ねて見る。重なると白。\n"
            "ファイルから読んだときは平均の像を作り直す (基準の記録が要る)。投影中は出さない");
    }
    vopt_.xRaw = !xi;
    vopt_.yRaw = !yi;
    {  // Rotate: the angle from the recording's orientation, clockwise; the one chosen lit
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Rotate");
        const int before = rot_;
        for (int k = 0; k < 4; ++k) {
            ImGui::SameLine();
            const bool on = rot_ == k;
            if (on) ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
            if (ImGui::SmallButton(fmt("%d##rot", k * 90).c_str())) rot_ = k;
            if (on) ImGui::PopStyleColor();
            tip(k ? fmt("Show the images turned %d degrees clockwise from the recording's orientation (display only: ROIs, traces and exports are of the recording as it is)", k * 90)
                  : std::string("Show the images as recorded"),
                k ? fmt("像を記録の向きから時計回りに %d 度回して見る (表示だけ。ROI・時系列・書き出しは記録のまま)", k * 90)
                  : std::string("記録の向きのまま見る"));
        }
    }
    if (redraw) markDisplayDirty();
}

int ViewerApp::minShift(int s, int c) const {
    if (s < 0 || s >= int(recMin_.size()) || c < 0 || c >= int(recMin_[size_t(s)].size()) || recMin_[size_t(s)][size_t(c)] <= 0) return 0;
    return recMin_[size_t(s)][size_t(c)] - int(std::lround(ref_ ? ref_->cfg.adZero : double(kDisplayLo)));
}

void ViewerApp::cancelMin() {
    if (!minJob_) return;
    minJob_->cancel = true;
    if (minJob_->th.joinable()) minJob_->th.join();
    minJob_.reset();
}

void ViewerApp::startMin() {
    cancelMin();
    if (!ref_) return;
    auto j = std::make_unique<MinJob>();
    const std::vector<const Recording*> src = sources();
    for (const Recording* r : src) j->total += r->T * r->Z;
    MinJob* jp = j.get();
    j->th = gui::jobThread("Subtract min", [jp](const std::string&) { jp->out.clear(), jp->done = true; }, [jp, src] {
        for (const Recording* r : src) {
            if (jp->cancel) break;
            const std::vector<std::vector<int>> m = cachedMin(*r, &jp->cancel, &jp->progress);
            if (jp->cancel) break;
            // The tiles' together: the least that is not 0.
            for (size_t s = 0; s < m.size(); ++s) {
                if (jp->out.size() <= s) jp->out.resize(s + 1);
                for (size_t c = 0; c < m[s].size(); ++c) {
                    if (jp->out[s].size() <= c) jp->out[s].resize(c + 1, 0);
                    int& o = jp->out[s][c];
                    if (m[s][c] > 0) o = o > 0 ? std::min(o, m[s][c]) : m[s][c];
                }
            }
            jp->before += r->T * r->Z, jp->progress = 0;
        }
        jp->done = true;
    });
    minJob_ = std::move(j);
}

void ViewerApp::pollMin() {
    if (!minJob_ || !minJob_->done) return;
    if (minJob_->th.joinable()) minJob_->th.join();
    if (!minJob_->cancel) recMin_ = std::move(minJob_->out);
    minJob_.reset();
    markDisplayDirty();
}

void ViewerApp::cancelPxMin() {
    if (!pxMinJob_) return;
    pxMinJob_->cancel = true;
    if (pxMinJob_->th.joinable()) pxMinJob_->th.join();
    pxMinJob_.reset();
}

void ViewerApp::startPxMin() {
    if (!pxMinUsable() || pxMin_ || pxMinJob_) return;  // there, or being made
    auto j = std::make_unique<PxMinJob>();
    const Recording* r = rec_.get();
    j->total = r->T * r->Z;
    PxMinJob* jp = j.get();
    j->th = gui::jobThread("Subtract pixel min", [jp](const std::string&) { jp->out.clear(), jp->done = true; }, [jp, r] {
        jp->out = cachedPixelMin(*r, &jp->cancel, &jp->progress);
        jp->done = true;
    });
    pxMinJob_ = std::move(j);
}

void ViewerApp::pollPxMin() {
    if (!pxMinJob_ || !pxMinJob_->done) return;
    if (pxMinJob_->th.joinable()) pxMinJob_->th.join();
    if (!pxMinJob_->cancel && !pxMinJob_->out.empty()) pxMin_ = std::make_shared<const PixelMin>(std::move(pxMinJob_->out));
    pxMinJob_.reset();
    if (pxMinShown()) markFrameDirty();
    else markDisplayDirty();
}
}  // namespace viewer
