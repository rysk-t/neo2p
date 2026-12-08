// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// ViewerApp (viewer_app.h): the 3D view.
#include "viewer_app.h"

namespace viewer {

std::string ViewerApp::volSource() const {
    std::string k = fmt("%d/%d/%d/%d ", entry_, volPlane_, t_, mosaic_ ? mosaic_->decim : 0) + proc().key();
    return k;
}

std::string ViewerApp::volOptionsKey() const {
    return fmt("%d %d %d %d %.4g %.4g", volOpt_.bin, volOpt_.zUp, int(volOpt_.deconvolve), volOpt_.iterations, volOpt_.fwhmXyUm,
               volOpt_.fwhmZUm);
}

void ViewerApp::cancelVolume() {
    volCancel_ = true;
    if (volJob_.joinable()) volJob_.join();
    volCancel_ = false;
    volBusy_ = false;
}

void ViewerApp::startVolume() {
    cancelVolume();
    if (!ref_ || ref_->Z < 2) return;
    volError_.clear();
    volBusy_ = true;
    volDone_ = false;
    volReadProgress_ = 0, volBuildProgress_ = 0;
    volBuiltFor_ = volSource();
    volBuiltOptions_ = volOptionsKey();
    vol::BuildOptions o = volOpt_;
    o.adZero = ref_->cfg.adZero;
    // From the memory free now: building in RAM, the texture on the GPU.
    const vol::MemoryInfo mi = vol::memoryInfo(&volRenderer_);
    o.maxVoxels = vol::maxVoxels(mi, std::min(ref_->adCh, 2), o.deconvolve);
    volNote_.clear();
    volMemNote_ = tipText(
        fmt("limit %.0f M voxels / ch (free: RAM %.1f GB, GPU %s)", double(o.maxVoxels) / 1e6, double(mi.ramFree) / 1e9,
            mi.gpuFree ? fmt("%.1f GB", double(mi.gpuFree) / 1e9).c_str() : "unknown"),
        fmt("上限 %.0f M ボクセル / ch (空き: メモリ %.1f GB、GPU %s)", double(o.maxVoxels) / 1e6, double(mi.ramFree) / 1e9,
            mi.gpuFree ? fmt("%.1f GB", double(mi.gpuFree) / 1e9).c_str() : "不明"));
    const int plane = std::clamp(volPlane_, 0, ref_->planes - 1), t = t_, Z = ref_->Z;
    const double ux = stepX() > 0 ? stepX() : 1, uy = stepY() > 0 ? stepY() : 1, uz = ref_->cfg.step[3] > 0 ? ref_->cfg.step[3] : 1;
    const ViewProc vp = proc();  // as shown: corrected, filtered (2026-10-23)
    volJob_ = gui::jobThread("3D volume", [this](const std::string& e) { volJobError_ = e, volDone_ = true; }, [this, o, plane, t, Z, ux, uy, uz, vp] {
        motion::ThreadPool pool(0);
        const std::vector<Frame> st = processedStack(*ref_, mosaic_.get(), t, plane, vp, pool, volCancel_,
                                                     [&](int z) { volReadProgress_ = float(z + 1) / float(Z); });
        std::vector<vol::Plane> planes;
        planes.reserve(st.size());
        for (const Frame& f : st) {
            vol::Plane p;
            p.width = f.width, p.height = f.height, p.channels = f.channels;
            p.pixels.assign(f.pixels.begin(), f.pixels.end());
            planes.push_back(std::move(p));
        }
        auto v = std::make_unique<vol::Volume>();
        std::string err;
        if (vol::build(planes, ux, uy, uz, o, *v, volCancel_, volBuildProgress_, err)) {
            if (int(planes.size()) < Z) v->note += fmt(" (%d of %d steps)", int(planes.size()), Z);
            volNew_ = std::move(v);
        } else {
            volJobError_ = err;
        }
        volDone_ = true;
    });
}

void ViewerApp::pollVolume() {
    if (!volBusy_ || !volDone_) return;
    if (volJob_.joinable()) volJob_.join();
    volBusy_ = false;
    if (!volNew_) {
        volError_ = volJobError_;
        return;
    }
    volume_ = std::move(*volNew_);
    volNew_.reset();
    std::string err;
    if (!volRenderer_.upload(volume_, err)) {
        volError_ = err;
        return;
    }
    for (int c = 0; c < 2; ++c) volLo_[c] = volume_.p95[size_t(c)], volHi_[c] = volume_.top[size_t(c)];
}

void ViewerApp::volumeControls() {
    ImGui::PushID("volume");
    const Recording& r = *ref_;
    if (r.planes > 1) {
        ImGui::SetNextItemWidth(180 * scale_);
        if (ImGui::BeginCombo("Path##vol", r.planeName(volPlane_).c_str())) {
            for (int s = 0; s < std::min(r.planes, kMaxPlanes); ++s)
                if (ImGui::Selectable(r.planeName(s).c_str(), s == volPlane_)) volPlane_ = s;
            ImGui::EndCombo();
        }
    }
    // Building.
    const int bins[] = {1, 2, 4, 8}, ups[] = {1, 2, 4, 8};
    auto pick = [&](const char* label, int& v, const int* opts, const char* const* names, const char* enHelp,
                    const char* jaHelp) {
        int k = 0;
        for (int i = 0; i < 4; ++i)
            if (opts[i] == v) k = i;
        ImGui::SetNextItemWidth(110 * scale_);
        if (ImGui::Combo(label, &k, names, 4)) v = opts[k];
        tip(enHelp, jaHelp);
    };
    const char* binNames[] = {"1", "2", "4", "8"};
    const char* upNames[] = {"None", "x 2", "x 4", "x 8"};
    pick("XY binning", volOpt_.bin, bins, binNames,
         "Average every n x n XY pixels before building. Automatically increases when exceeding free PC/GPU RAM or when any dimension exceeds 2048 (GPU 3D texture limit)",
         "x、y の画素を n x n ごとに平均してから組み立てる。空きメモリ (PC と GPU) に収まらないときと、"
         "辺が 2048 を超えるとき (GPU の 3D テクスチャの上限) は自動で間引きを上げる");
    pick("Z interpolation", volOpt_.zUp, ups, upNames,
         "Insert slices between Z steps (Catmull-Rom cubic interpolation). For example, x 4 turns 5 µm steps into 1.25 µm spacing.\n"
         "Adds no new information, but reduces stair-stepping when viewed from side or oblique angles",
         "段と段の間に面を足す (Catmull-Rom の 3 次補間)。x 4 なら 5 µm の段が 1.25 µm 間隔になる。\n"
         "情報が増えるわけではないが、斜めや横から見たときの段々が目立たなくなる");
    ImGui::Checkbox("Deconvolve", &volOpt_.deconvolve);
    tip("Richardson-Lucy iterative deconvolution (non-negative) on the interpolated volume using a Gaussian PSF.\n"
        "PSF uses FWHM below. Defaults to the diffraction-limited 2P PSF from the NA of the recording's objective (Config's Objective lens) and the wavelength (typically broader in tissue).\n"
        "More iterations sharpen features further, at the cost of stronger noise",
        "Richardson-Lucy: PSF (点像の広がり、ガウス形) で、補間した後のボリュームを逆畳み込みする。正の値を保つ反復法。\n"
        "PSF は下の FWHM (半値全幅)。既定は記録の対物 (Config の Objective lens) の NA と波長からの 2 光子の PSF (回折限界、組織の中では普通もっと広い)。\n"
        "反復を増やすほど締まるが、ノイズも強まる");
    if (volOpt_.deconvolve) {
        ImGui::SetNextItemWidth(110 * scale_);
        ImGui::SliderInt("Iterations", &volOpt_.iterations, 1, 50);
        ImGui::SetNextItemWidth(70 * scale_);
        ImGui::InputDouble("##fxy", &volOpt_.fwhmXyUm, 0, 0, "%.2f");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(70 * scale_);
        ImGui::InputDouble("PSF FWHM [µm]", &volOpt_.fwhmZUm, 0, 0, "%.2f");
        volOpt_.fwhmXyUm = std::clamp(volOpt_.fwhmXyUm, 0.05, 50.0), volOpt_.fwhmZUm = std::clamp(volOpt_.fwhmZUm, 0.05, 200.0);
        tip("PSF FWHM in x/y and z (µm). Defaults to the diffraction limit of the recording's objective; use measured values from a bead Z-stack if available",
            "PSF の x/y と z の半値全幅 (µm)。既定は記録の対物の回折限界の値。実測 (小さな蛍光ビーズの Z スタック) があればその値");
        if (ImGui::TreeNode("From optics")) {
            ImGui::SetNextItemWidth(80 * scale_);
            ImGui::InputDouble("Wavelength [µm]", &optics_.lambdaUm, 0, 0, "%.3f");
            ImGui::SetNextItemWidth(80 * scale_);
            ImGui::InputDouble("NA", &optics_.na, 0, 0, "%.2f");
            ImGui::SetNextItemWidth(80 * scale_);
            ImGui::InputDouble("Immersion n", &optics_.n, 0, 0, "%.3f");
            optics_.lambdaUm = std::clamp(optics_.lambdaUm, 0.3, 2.0), optics_.na = std::clamp(optics_.na, 0.05, 1.5);
            optics_.n = std::clamp(optics_.n, 1.0, 1.6);
            double fxy = 0, fz = 0;
            vol::psfFwhm(optics_, fxy, fz);
            if (ImGui::Button(fmt("Apply to PSF (%.2f / %.2f µm)", fxy, fz).c_str())) volOpt_.fwhmXyUm = fxy, volOpt_.fwhmZUm = fz;
            tip("Diffraction-limited two-photon PSF (Zipfel, Williams & Webb 2003). NA and immersion n come from Config's Objective lens.\n"
                "Actual PSF is broader if the back aperture is underfilled or tissue aberrations are present",
                "2 光子励起の PSF (Zipfel, Williams & Webb 2003): 回折限界の値。NA と液浸は記録の対物 (Config の Objective lens) から。\n"
                "後ろ側の開口を満たしていない、組織の収差がある、などのときは実際にはもっと広い");
            ImGui::TreePop();
        }
    }
    const bool stale = volBuiltFor_ != volSource() || volBuiltOptions_ != volOptionsKey();
    if (volBusy_) {
        const float f = 0.3f * volReadProgress_ + 0.7f * volBuildProgress_;
        ImGui::ProgressBar(f > 0 ? f : -float(ImGui::GetTime()), ImVec2(-80 * scale_, 0), "Building...");
        ImGui::SameLine();
        if (ImGui::Button("Cancel##vol")) cancelVolume(), volError_ = "Canceled";
    } else {
        if (stale) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.65f, 0.35f, 0.15f, 1));
        if (ImGui::Button("Rebuild")) startVolume();
        if (stale) ImGui::PopStyleColor();
        tip(std::string(stale ? "Settings, path, or time changed: click to rebuild" : "Rebuild with current settings") +
                (volMemNote_.empty() ? "" : "\n\nLast build " + volMemNote_ + "\n") +
                "\nLimit is chosen from free memory at build time: up to 50% of RAM (6 B / voxel / ch, +12 B when deconvolving) and 60% of GPU memory (2 B 3D texture); XY binning increases automatically if exceeded",
            std::string(stale ? "設定か、パス・時刻が変わった: 押すと組み立て直す" : "今の設定で組み立て直す") +
                (volMemNote_.empty() ? "" : "\n\n前回の" + volMemNote_ + "\n") +
                "\n上限は組み立てるときの空きメモリから決める: メモリはその半分まで (1 ボクセル・1 ch あたり 6 バイト、"
                "逆畳み込みは 12 バイト足す)、GPU は 6 割まで (3D テクスチャ 2 バイト)。超えるときは x / y の間引きを上げる");
        ImGui::SameLine();
        ImGui::BeginDisabled(volume_.data.empty());
        if (ImGui::Button("Save TIFF")) saveVolume();
        ImGui::EndDisabled();
        tip("Save the built volume (after interpolation and deconvolution) as an ImageJ hyperstack TIFF (16-bit, zero-offset AD values, with voxel size)",
            "組み立てたボリューム (補間・逆畳み込みの後) を ImageJ のハイパースタックの TIFF に (16 bit、0 V の値を引いた AD の値、"
            "ボクセルの大きさ付き)");
    }
    if (!volError_.empty()) ImGui::TextColored(kWarn, "%s", volError_.c_str());
    if (!volNote_.empty()) {
        ImGui::TextDisabled("%s", volNote_.c_str());
        tip(volSaved_);
    }
    // Drawing.
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Show");
    ImGui::SameLine(60 * scale_);
    ImGui::RadioButton("Max", &volView_.mode, 0);
    tip("Maximum intensity projection along viewing ray (MIP)", "視線に沿った最大値 (MIP)");
    ImGui::SameLine();
    ImGui::RadioButton("Depth", &volView_.mode, 1);
    tip("Color by depth of maximum intensity (shallow blue -> green -> yellow -> red deep); first channel",
        "最大値の深さで色を付ける (浅い 青 → 緑 → 黄 → 赤 深い)。1 つ目の ch");
    ImGui::SameLine();
    ImGui::RadioButton("Alpha", &volView_.mode, 2);
    tip("Front-to-back compositing (brighter voxels are more opaque); adjusted by Opacity",
        "手前から重ねる (明るいところほど不透明)。不透明度で調整");
    if (volView_.mode == 2) {
        ImGui::SetNextItemWidth(160 * scale_);
        ImGui::SliderFloat("Opacity", &volView_.opacity, 0.002f, 0.5f, "%.3f", ImGuiSliderFlags_Logarithmic);
    }
    ImGui::SetNextItemWidth(160 * scale_);
    ImGui::SliderFloat("Z scale", &volView_.zScale, 0.2f, 5.f, "%.2f", ImGuiSliderFlags_Logarithmic);
    tip("Z display scale factor (1 = true aspect ratio)", "Z を何倍に伸ばして描くか (1 = 実際の比率)");
    ImGui::SetNextItemWidth(160 * scale_);
    ImGui::SliderFloat("Quality", &volView_.quality, 0.5f, 3.f, "%.1f");
    tip("Samples per voxel along each ray; higher is sharper but slower",
        "視線 1 本あたりのサンプル数 (ボクセルあたり)。上げると細かいが重い");
    std::vector<std::string> volNames;
    for (int c = 0; c < std::min(volume_.nch, 2); ++c) volNames.push_back(chName(c));
    const float volRangeX = gui::afterCheckboxes(volNames, 70 * scale_);
    for (int c = 0; c < std::min(volume_.nch, 2); ++c) {
        ImGui::PushID(c + 100);
        ImGui::Checkbox(volNames[size_t(c)].c_str(), &views_[c].on);
        ImGui::SameLine(volRangeX);
        ImGui::SetNextItemWidth(-1);
        ImGui::DragFloatRange2("##vwin", &volLo_[c], &volHi_[c], std::max(1.f, volume_.top[size_t(c)] / 500), 0,
                               volume_.top[size_t(c)] * 4, "%.0f", "%.0f");
        tip("3D display range (zero-offset AD units); resets to 95-99.99th percentiles on each rebuild",
            "3D の表示レンジ (0 V の値を引いた AD の値)。組み立てるたびに 95 〜 99.99 パーセンタイルにする");
        ImGui::PopID();
    }
    if (ImGui::Button("Top")) vol::preset(volView_, vol::Preset::top);
    ImGui::SameLine();
    if (ImGui::Button("Front")) vol::preset(volView_, vol::Preset::front);
    tip("X vs depth (looking along Y)", "x と深さ (y の向きに見る)");
    ImGui::SameLine();
    if (ImGui::Button("Side")) vol::preset(volView_, vol::Preset::side);
    tip("Y vs depth (looking along X)", "y と深さ (x の向きに見る)");
    ImGui::SameLine();
    if (ImGui::Button("Oblique")) vol::preset(volView_, vol::Preset::oblique);
    ImGui::PopID();
}

void ViewerApp::volumePanel() {
    if (!volBusy_ && volBuiltFor_ != volSource() && volError_.empty()) startVolume();  // a new source: build it
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const float readoutH = ImGui::GetTextLineHeightWithSpacing();
    const int w = std::clamp(int(avail.x), 16, 4096), h = std::clamp(int(avail.y - readoutH), 16, 4096);
    if (!volRenderer_.ready()) {
        if (!volBusy_ && !volError_.empty()) ImGui::TextColored(kWarn, "%s", volError_.c_str());
        return;
    }
    for (int c = 0; c < 2; ++c) {
        uint8_t rgb[3] = {255, 255, 255};
        lutColour(lutColourName(c), rgb);
        volView_.colour[size_t(c)] = {rgb[0] / 255.f, rgb[1] / 255.f, rgb[2] / 255.f};
        volView_.on[size_t(c)] = views_[c].on;
        volView_.lo[size_t(c)] = volLo_[c], volView_.hi[size_t(c)] = std::max(volHi_[c], volLo_[c] + 1);
    }
    std::string err;
    const ImVec2 p0 = ImGui::GetCursorScreenPos();
    void* srv = volRenderer_.render(w, h, volView_, err);
    if (srv) gui::image(srv, float(w), float(h), false);
    else ImGui::Dummy(ImVec2(float(w), float(h)));
    // Turned by dragging, moved by dragging with the right button, zoomed with the wheel.
    ImGui::SetCursorScreenPos(p0);
    ImGui::InvisibleButton("##vol3d", ImVec2(float(w), float(h)),
                           ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight | ImGuiButtonFlags_MouseButtonMiddle);
    ImGuiIO& io = ImGui::GetIO();
    if (ImGui::IsItemActive() && (io.MouseDelta.x != 0 || io.MouseDelta.y != 0)) {
        if (ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            vol::turn(volView_, io.MouseDelta.y * 0.008f, -io.MouseDelta.x * 0.008f);
        } else {
            const float k = volRenderer_.pxPerUm(w, h, volView_);
            volView_.panX -= io.MouseDelta.x / k, volView_.panY -= io.MouseDelta.y / k;
        }
    }
    if (ImGui::IsItemHovered()) {
        if (io.MouseWheel != 0) volView_.zoom = std::clamp(volView_.zoom * std::pow(1.15f, io.MouseWheel), 0.1f, 50.f);
        if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) volView_.zoom = 1, volView_.panX = volView_.panY = 0;
    }
    // The volume's box (the first step's face brighter), its axes, and a scale bar.
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->PushClipRect(p0, ImVec2(p0.x + w, p0.y + h), true);
    const auto c = volRenderer_.corners(w, h, volView_);
    auto at = [&](int i) { return ImVec2(p0.x + c[size_t(i)][0], p0.y + c[size_t(i)][1]); };
    for (int i = 0; i < 8; ++i)
        for (int b : {1, 2, 4})
            if (!(i & b)) dl->AddLine(at(i), at(i | b), (i & 4) || b == 4 ? IM_COL32(110, 120, 135, 110) : IM_COL32(170, 185, 205, 170), 1.0f);
    dl->AddText(at(1), IM_COL32(200, 210, 225, 220), "x");
    dl->AddText(at(2), IM_COL32(200, 210, 225, 220), "y");
    dl->AddText(at(4), IM_COL32(200, 210, 225, 220), "z (deep)");
    const float k = volRenderer_.pxPerUm(w, h, volView_);
    double bar = 1;
    for (double m : {1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0})
        if (m * k <= w * 0.25) bar = m;
    const ImVec2 b0(p0.x + 16 * scale_, p0.y + h - 16 * scale_);
    dl->AddLine(b0, ImVec2(b0.x + float(bar * k), b0.y), IM_COL32(230, 230, 230, 230), 3 * scale_);
    dl->AddText(ImVec2(b0.x, b0.y - ImGui::GetTextLineHeight() - 4), IM_COL32(230, 230, 230, 230), fmt("%g µm", bar).c_str());
    dl->PopClipRect();
    ImGui::SetCursorScreenPos(ImVec2(p0.x, p0.y + float(h)));
    ImGui::TextDisabled("%d x %d x %d", volume_.nx, volume_.ny, volume_.nz);
    const std::string help =
        volume_.note + tipText("\nDrag to rotate, right-drag to pan, wheel to zoom, double-click to reset view",
                               "\nドラッグで回す、右ドラッグで動かす、ホイールで拡大、ダブルクリックで大きさと位置を戻す");
    tip(help);
    if (volume_.reduced) {
        ImGui::SameLine();
        ImGui::TextColored(kWarn, "Downsampled %d, Z x%d", volume_.bin, volume_.zUp);
        tip(help);
    }
    if (!err.empty()) ImGui::TextColored(kWarn, "%s", err.c_str());
}

void ViewerApp::saveVolume() {
    wchar_t file[MAX_PATH] = L"";
    const std::wstring name = fs::path(ref_->fileName()).stem().wstring() + L"_3d.tif";
    wcsncpy(file, name.c_str(), MAX_PATH - 1);
    OPENFILENAMEW ofn = {};
    ofn.lStructSize = sizeof(ofn);
    ofn.lpstrFilter = L"TIFF (*.tif)\0*.tif\0";
    ofn.lpstrFile = file;
    ofn.nMaxFile = MAX_PATH;
    ofn.lpstrDefExt = L"tif";
    const std::wstring init = folder_.wstring();
    if (!folder_.empty()) ofn.lpstrInitialDir = init.c_str();
    ofn.Flags = OFN_OVERWRITEPROMPT | OFN_NOCHANGEDIR;
    if (!GetSaveFileNameW(&ofn)) return;
    std::string err;
    if (vol::saveTiff(volume_, file, err)) volError_.clear(), volNote_ = "Saved", volSaved_ = u8(fs::path(file));
    else setError("3D TIFF: " + err), volError_ = err;
}
}  // namespace viewer
