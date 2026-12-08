// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// ViewerApp (viewer_app.h): the ROIs, their traces and the nonrigid motion's blocks.
#include "viewer_app.h"

namespace viewer {

RoiScale ViewerApp::roiScale() const {
    RoiScale s;
    s.um = roiUm_, s.pxX = stepX(), s.pxY = stepY(), s.own = true;
    return s;
}

double ViewerApp::recordingRate() const {
    return times_.size() > 1 && times_.back() > times_.front() ? double(times_.size() - 1) / (times_.back() - times_.front()) : 0.0;
}

Roi* ViewerApp::roiById(int id) {
    for (Roi& r : rois_)
        if (r.id == id) return &r;
    return nullptr;
}

void ViewerApp::removeRoi(int id) {
    rois_.erase(std::remove_if(rois_.begin(), rois_.end(), [&](const Roi& r) { return r.id == id; }), rois_.end());
    if (selRoi_ == id) selRoi_ = 0;
    if (dragRoi_ == id) dragRoi_ = 0;
}

void ViewerApp::clearRois() {
    rois_.clear(), roiTraces_.clear(), shown_.clear(), roiDisk_.clear();
    selRoi_ = dragRoi_ = 0, nextRoi_ = 1;
    std::error_code ec;
    for (const fs::path& f : {roisFile(), tracesFile()}){
        std::string err;
        if(!f.empty()&&neo2p::checkCacheDirectory(f.parent_path(),err)&&neo2p::checkRunFile(f,err))neo2p::removeRunEntry(f,ec);
    }
    roisSaved_ = roisKey();  // nothing to write again
}

void ViewerApp::roiClick(const std::vector<RoiTile>& tiles, RoiTile at, float x, float y, bool every) {
    const RoiChange ch = neo2p::core::roiClick(rois_, nextRoi_, tiles, at, x, y, roiScale(), every);
    for (const Roi& r : ch.removed)
        if (selRoi_ == r.id) selRoi_ = 0;
}

void ViewerApp::roiPick(int t, RoiTile at, float x, float y) {
    const int k = roiAt(rois_, at, x, y, roiScale());
    selRoi_ = k < 0 ? 0 : rois_[size_t(k)].id;
    dragRoi_ = selRoi_, dragTile_ = t;
    if (k >= 0) dragOff_ = ImVec2(x - rois_[size_t(k)].x, y - rois_[size_t(k)].y);
}

void ViewerApp::roiDrag(int t, float x, float y, int W, int H) {
    if (!dragRoi_ || t != dragTile_ || !ImGui::IsMouseDown(ImGuiMouseButton_Left)) return;
    if (Roi* r = roiById(dragRoi_)) r->x = std::clamp(x - dragOff_.x, 0.f, float(W - 1)), r->y = std::clamp(y - dragOff_.y, 0.f, float(H - 1));
}

void ViewerApp::drawRois(RoiTile at, ImVec2 p0, float w, float hh, int W, int H) const {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const RoiScale s = roiScale();
    for (const Roi& r : rois_) {
        if (!roiOnTile(r, at.plane, at.lane, at.ch)) continue;
        const bool sel = r.id == selRoi_;
        const ImVec2 c = toScreen(r.x + 0.5f, r.y + 0.5f, p0, w, hh, W, H);  // (Rotate)
        const ImVec2 rad = screenAxes(float(s.rx(r)), float(s.ry(r)), w, hh, W, H);
        const float ax = rad.x, ay = rad.y;
        dl->AddEllipse(c, ImVec2(std::max(2.f, ax), std::max(2.f, ay)), r.colour, 0, 0, (sel ? 3.f : 1.5f) * scale_);
        if (sel && neuropilUm_ > 0) {  // its neuropil ring's edges
            const ImU32 faint = (r.colour & 0x00FFFFFFu) | 0x90000000u;
            const ImVec2 gap = screenAxes(float(kNeuropilGapUm / s.pxX), float(kNeuropilGapUm / s.pxY), w, hh, W, H);
            const ImVec2 ring = screenAxes(float(neuropilUm_ / s.pxX), float(neuropilUm_ / s.pxY), w, hh, W, H);
            dl->AddEllipse(c, ImVec2(ax + gap.x, ay + gap.y), faint, 0, 0, 1.f * scale_);
            dl->AddEllipse(c, ImVec2(ax + gap.x + ring.x, ay + gap.y + ring.y), faint, 0, 0, 1.f * scale_);
        }
        dl->AddText(ImVec2(c.x + ax + 2, c.y - ImGui::GetTextLineHeight()), r.colour, fmt("%d", r.id).c_str());
    }
}

void ViewerApp::drawBlocks(int s, int lane, ImVec2 p0, float w, float hh, int W, int H) const {
    if (!motionNonrigid_ || !(blockPoints_ || blockArrows_)) return;
    const PlaneMotion* pm = measuredBlocks() ? motion_->plane(s, lane == 0 || lane == 1 ? lane : -1) : nullptr;  // the tile's lane (2026-10-30)
    if (pm && (pm->bx <= 0 || pm->width != W || pm->height != H)) pm = nullptr;
    const PlaneMotion::Shift* sh = nullptr;
    const bool proj = proj_ && projReady_ && !projOuts_.empty();
    if (pm && !proj && t_ < motion_->T && z_ < motion_->Z) {
        const PlaneMotion::Shift& f = pm->frames[size_t(t_) * size_t(motion_->Z) + size_t(z_)];
        if (f.ok && f.dx.size() == size_t(pm->bx) * size_t(pm->by)) sh = &f;
    }
    const motion::BlockGrid g = pm ? motion::BlockGrid() : motion::blockGrid(W, H, blockChosen().block, blockChosen().blockH);
    const std::vector<float>& cx = pm ? pm->cx : g.cx;
    const std::vector<float>& cy = pm ? pm->cy : g.cy;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    for (size_t by = 0; by < cy.size(); ++by)
        for (size_t bx = 0; bx < cx.size(); ++bx) {
            const size_t b = by * cx.size() + bx;
            const bool good = !sh || sh->good.empty() || sh->good[b];
            const ImU32 col = !sh ? IM_COL32(235, 235, 235, 220) : good ? IM_COL32(255, 220, 60, 230) : IM_COL32(160, 160, 160, 200);
            const ImVec2 a = toScreen(cx[bx] + 0.5f, cy[by] + 0.5f, p0, w, hh, W, H);  // (Rotate)
            if (blockPoints_) dl->AddCircleFilled(a, 2.0f * scale_, col);
            if (blockArrows_ && sh)  // its own shift x 5, in the image, then turned as it is
                dl->AddLine(a,
                            toScreen(cx[bx] + 0.5f + 5 * (sh->dx[b] - sh->rigid[0]), cy[by] + 0.5f + 5 * (sh->dy[b] - sh->rigid[1]), p0, w, hh, W, H),
                            col, 1.5f * scale_);
        }
}

std::string ViewerApp::roiContext() const {
    return fmt("%d %d %d %p %p", entry_, int(roiAlongT()), roiAlongT() ? z_ : t_, (const void*)proc().motion.get(),
               (const void*)shownAlign().get())+(shownScan()?" scan "+scanId():"");
}

std::string ViewerApp::roiCacheContext() const {
    const ViewProc v = proc();
    const std::shared_ptr<const AlignTable> al = shownAlign();
    if ((v.motion && motionStamp_.empty()) || (al && alignStamp_.empty())) return "";
    return fmt("%d %d mc %s al %s", int(roiAlongT()), roiAlongT() ? z_ : t_, v.motion ? motionStamp_.c_str() : "-", al ? alignStamp_.c_str() : "-")+(v.scan?" scan "+v.scan->id():"");
}

fs::path ViewerApp::tracesFile() const {
    if (!rec_ || entry_ < 0) return {};
    return roiTraceCacheFile(*rec_, entries_[size_t(entry_)].name + (shownScan()?"_scan_"+scanId():""));
}

nlohmann::json ViewerApp::tracesWant(const std::string& ctx) const {
    return roiTraceCacheWant(*rec_, ctx);
}

const std::map<int, ViewerApp::RoiPixels>& ViewerApp::roiPixels() {
    std::string sig = fmt("%.4g %.6g %.6g %d %d r%d/%d o%.6g", neuropilUm_, stepX(), stepY(), rec_->W, rec_->H, ratioNum_, ratioDen_, ratioOff_);
    for (const Roi& r : rois_) sig += fmt(" %d:%d:%d:%.2f:%.2f:%.4g", r.id, r.plane, r.lane, r.x, r.y, r.um);
    if (sig == pixelsSig_) return pixels_;
    pixelsSig_ = sig;
    pixels_.clear();
    const RoiScale s = roiScale();
    const auto hash = [](const std::vector<uint32_t>& v) {
        unsigned long long h = 1469598103934665603ull;  // FNV-1a
        for (uint32_t x : v) h = (h ^ x) * 1099511628211ull;
        return h;
    };
    for (const Roi& r : rois_) {
        RoiPixels& p = pixels_[r.id];
        p.idx = roiMask(r, s.rx(r), s.ry(r), rec_->W, rec_->H);
        p.np = neuropilMask(r, rois_, s, kNeuropilGapUm, neuropilUm_, rec_->W, rec_->H);
        // A ratio ROI's trace is of the two planes the ratio is of now and its Offset (each pixel's ratio: another pair or
        // offset, another trace).
        const std::string on = r.plane == kRatioPlane ? fmt("r%d/%d o%.6g", ratioNum_, ratioDen_, ratioOff_) : fmt("p%d", r.plane);
        p.key = fmt("%s %zu:%016llx np %zu:%016llx", on.c_str(), p.idx.size(), hash(p.idx), p.np.size(), hash(p.np));
    }
    return pixels_;
}

void ViewerApp::maintainRois() {
    saveRois();
    if (dragRoi_ && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) dragRoi_ = 0;
    if (!rec_ || rois_.empty()) {
        tracer_.reset();
        roiTraces_.clear(), shown_.clear();
        return;
    }
    const std::string ctx = roiContext();
    if (ctx != roiCtx_ || !tracer_) {
        if (ctx != roiCtx_) roiTraces_.clear(), shown_.clear();
        roiCtx_ = ctx;
        tracer_ = std::make_unique<RoiTracer>(*rec_, roiAlongT(), roiAlongT() ? z_ : t_, proc().motion, shownAlign(),shownScan());
        roiDiskCtx_ = roiCacheContext();
        roiDisk_.clear();
        const fs::path f = tracesFile();
        if (!f.empty() && !roiDiskCtx_.empty())
            loadTraces(f, tracesWant(roiDiskCtx_), std::min(rec_->adCh, kMaxChannels), tracer_->frames(), roiDisk_);
    }
    for (RoiTracer::Done& d : tracer_->take()) {
        roiTraces_[d.id] = {d.key, std::move(d.trace), ++roiGen_};
        roiUnsaved_ = true;
    }
    if (dragRoi_ || ImGui::IsAnyItemActive()) return;  // a ROI being dragged, a size being set: asked for when let go
    const std::map<int, RoiPixels>& px = roiPixels();
    std::set<std::pair<int, std::string>> want;
    for (const Roi& r : rois_) {
        const RoiPixels& p = px.at(r.id);
        want.insert({r.id, p.key});
        const auto it = roiTraces_.find(r.id);
        if (it != roiTraces_.end() && it->second.key == p.key) continue;
        if (const auto d = roiDisk_.find(p.key); d != roiDisk_.end()) {
            roiTraces_[r.id] = {p.key, d->second, ++roiGen_};
            continue;
        }
        if (tracer_->has(r.id, p.key)) continue;
        if (r.plane != kRatioPlane) tracer_->add({r.id, r.plane, p.key, p.idx, p.np});
        else if (ratioNum_ < rec_->planes && ratioDen_ < rec_->planes)  // (the same path: its F; RoiTracer)
            tracer_->add({r.id, ratioNum_, p.key, p.idx, p.np, ratioDen_, rec_->cfg.adZero + ratioOff_});
    }
    tracer_->keep(want);
    for (auto it = roiTraces_.begin(); it != roiTraces_.end();)  // ROIs gone
        it = px.count(it->first) ? std::next(it) : roiTraces_.erase(it);
    if (roiUnsaved_ && !tracer_->busy()) {  // kept for the next time: the traces of the ROIs as they are now
        roiUnsaved_ = false;
        const fs::path f = tracesFile();
        if (f.empty() || roiDiskCtx_.empty()) return;
        std::vector<std::pair<std::string, const RoiTrace*>> keep;
        for (const auto& [id, kt] : roiTraces_)
            if (px.at(id).key == kt.key) keep.push_back({kt.key, &kt.trace});
        saveTraces(f, tracesWant(roiDiskCtx_), std::min(rec_->adCh, kMaxChannels), tracer_->frames(), keep);
    }
}

fs::path ViewerApp::roisFile() const {
    if (!rec_ || entry_ < 0 || cacheDir(*rec_).empty()) return {};
    return cacheDir(*rec_) / fs::u8path(entries_[size_t(entry_)].name + "_rois.json");
}

std::string ViewerApp::roisKey() const {
    std::string k = fmt("%.4g", roiUm_);
    for (const Roi& r : rois_) k += fmt(" %d:%d:%d:%d:%.2f:%.2f:%.4g:%u", r.id, r.plane, r.lane, r.ch, r.x, r.y, r.um, r.colour);
    return k;
}

void ViewerApp::saveRois() {
    if (!rec_ || dragRoi_ || ImGui::IsAnyItemActive()) return;
    writeRois();
}

// The ROIs written where they differ from the file; roisSaved_ only when they were (a failed write is tried again:
// the next frame's, and leaveRecording's, which stops there). True: the file has them (or there is no file to have).
bool ViewerApp::writeRois() {
    const std::string k = roisKey();
    if (k == roisSaved_) return true;
    const fs::path f = roisFile();
    if (!f.empty() && !saveRoisFile(f, rois_, roiUm_)) return false;
    roisSaved_ = k;
    return true;
}

void ViewerApp::loadRois() {
    const fs::path f = roisFile();
    if (!f.empty()) loadRoisFile(f, rec_->planes, rois_, roiUm_, nextRoi_);
    roisSaved_ = roisKey();
}

std::vector<int> ViewerApp::roiChannels(const Roi& r) const {
    const int C = std::max(1, std::min(ref_->adCh, kMaxChannels));
    if (r.plane == kRatioPlane) return {std::clamp(ratioCh_, 0, C - 1)};  // the ratio's channel now
    if (r.ch >= 0 && r.ch < C) return {r.ch};
    std::vector<int> v;
    for (int c = 0; c < C; ++c)
        if (r.lane < 0 || chDelayed(c) == (r.lane == 1)) v.push_back(c);
    if (v.empty()) v.push_back(0);
    return v;
}

int ViewerApp::baseHalf() const {
    const double rate = recordingRate();
    return std::max(1, int(std::lround(baseWin_ / 2 * (rate > 0 ? rate : 1.0))));
}

const ViewerApp::ShownTrace& ViewerApp::shownTrace(const Roi& r, const KeyedTrace& kt) {
    const std::vector<int> chans = roiChannels(r);
    const bool base = baseOn_ && roiAlongT();
    // Of ratios (not the same path over itself: that ROI traces F, an intensity: neuropil and F0 as the others')
    const bool ratio = r.plane == kRatioPlane && !ratioSame();
    std::string key = fmt("%lld %d %d %.3g %d %.3g %d %d %d", kt.gen, plotMode_, int(npSub_ && neuropilUm_ > 0), npR_, int(base), basePct_,
                          base ? baseHalf() : 0, int(roiSmooth_), roiSmoothHalf_);
    for (int c : chans) key += fmt(" %d", c);
    ShownTrace& s = shown_[r.id];
    if (s.key == key) return s;
    s.key = key, s.chans = chans, s.y.clear();
    for (int c : chans) {
        std::vector<float> f = kt.trace.v[c];
        const std::vector<float>& np = kt.trace.np[c];
        // A ratio ROI's trace is its pixels' mean ratio already; neuropil subtraction is of intensities, not of ratios.
        if (npSub_ && neuropilUm_ > 0 && np.size() == f.size() && !ratio)
            for (size_t i = 0; i < f.size(); ++i) f[i] -= npR_ * np[i];
        std::vector<float> f0;
        if (base) f0 = runningPercentile(f, baseHalf(), basePct_);
        if (plotMode_ == 1) {  // ΔF/F (%)
            if (f0.empty()) {
                std::vector<float> q;
                for (float v : f)
                    if (!std::isnan(v)) q.push_back(v);
                if (!q.empty()) std::nth_element(q.begin(), q.begin() + long(q.size() / 5), q.end());
                f0.assign(f.size(), q.empty() ? 1.f : q[q.size() / 5]);
            }
            for (size_t i = 0; i < f.size(); ++i) {
                // F0 at least 1 for intensities; a ratio's (ΔR/R) only above 0
                const float b = ratio ? (f0[i] > 0 ? f0[i] : std::numeric_limits<float>::quiet_NaN()) : std::isnan(f0[i]) ? 1.f : std::max(1.f, f0[i]);
                f[i] = 100.f * (f[i] - b) / b;
            }
        } else if (!f0.empty()) {
            for (size_t i = 0; i < f.size(); ++i) f[i] -= f0[i];
        }
        if (roiSmooth_) movingMean(f, roiSmoothHalf_);
        s.y.push_back(std::move(f));
    }
    return s;
}

// Ctrl + click on a trace (xResetArmed_ from the press): all of x again when the button comes up without a drag (a
// Ctrl + drag pans what was zoomed, it must not reset first). After the plots: each of them reads the link.
void ViewerApp::releaseXReset(double x0, double x1) {
    if (!xResetArmed_ || ImGui::IsMouseDown(ImGuiMouseButton_Left)) return;
    xResetArmed_ = false;
    const float thr = ImGui::GetIO().MouseDragThreshold;
    if (ImGui::GetIO().MouseDragMaxDistanceSqr[ImGuiMouseButton_Left] < thr * thr) linkX0_ = x0, linkX1_ = x1;
}

void ViewerApp::roiPanel() {
    // The column's plots: the wheel scrolls the column, Ctrl + wheel zooms x, Ctrl + click shows all of x again (
    //; ImPlot's own is the wheel alone, which kept the column from scrolling under the mouse). ImPlot drops a
    // plot's input while its OverrideMod is held, and that is Ctrl: moved to Alt here, or Ctrl + wheel does nothing.
    struct ZoomWithCtrl {
        int zoom = ImPlot::GetInputMap().ZoomMod, over = ImPlot::GetInputMap().OverrideMod;
        ZoomWithCtrl() { ImPlot::GetInputMap().ZoomMod = ImGuiMod_Ctrl, ImPlot::GetInputMap().OverrideMod = ImGuiMod_Alt; }
        ~ZoomWithCtrl() { ImPlot::GetInputMap().ZoomMod = zoom, ImPlot::GetInputMap().OverrideMod = over; }
    } zoomWithCtrl;
    const float sp = ImGui::GetStyle().ItemSpacing.x;
    ImGui::SetNextItemWidth(85 * scale_);
    const char* modes[] = {"Intensity", "ΔF/F"};
    ImGui::Combo("##pm", &plotMode_, modes, 2);
    tip("Intensity: mean ROI pixel value minus AD 0 V offset (or F - F0 when Baseline is enabled)\n"
        "ΔF/F: (F - F0) / F0, where F0 comes from Baseline if enabled, otherwise the 20th percentile of the ROI's full trace (clamped >= 1)",
        "輝度: ROI の画素の平均 − AD の 0 V の値 (Baseline のときは F − F0)\n"
        "ΔF/F: (F − F0) / F0。F0 は Baseline のときはその値、ほかはその ROI の記録全体の 20 パーセンタイル (1 未満は 1)");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(90 * scale_);
    if (ImGui::BeginCombo("##ph", plotH_ ? fmt("%d px", plotH_).c_str() : "Fit")) {
        for (int h : {0, 40, 60, 80, 120, 160})
            if (ImGui::Selectable(h ? fmt("%d px", h).c_str() : "Fit", plotH_ == h)) plotH_ = h;
        ImGui::EndCombo();
    }
    tip("Plot height per ROI. Fit scales plots to fit the column height",
        "ROI ごとのグラフの高さ。Fit: 列の高さに収める");
    ImGui::SameLine();
    ImGui::BeginDisabled(!selRoi_);
    if (ImGui::SmallButton("X##roi")) removeRoi(selRoi_);
    ImGui::EndDisabled();
    tip(selRoi_ ? tipText(fmt("Delete selected ROI (%d) (or press Delete)", selRoi_), fmt("選んだ ROI (%d) を消す。Delete キーでも", selRoi_))
                : tipText("Select an ROI (left-click image or trace) to delete it (or press Delete)",
                          "ROI を選ぶ (像かグラフを左クリック) と、それを消せる。Delete キーでも"));
    ImGui::SameLine();
    if (ImGui::SmallButton("Clear all")) clearRois();
    tip("Delete all ROIs and remove their cached ROIs/traces (<name>_rois.json, _traces_obs5.f32 in _cached). To delete one at a time, select and press X/Delete or right-click on the image",
        "ROI を全部消し、_cached の ROI と時系列 (<名前>_rois.json、_traces_obs5.f32) も消す。1 つずつなら選んで X か Delete、または像の上で右クリック");
    if (ImGui::SmallButton(roiPx_ ? "px##roiunit" : "µm##roiunit")) roiPx_ = !roiPx_;
    tip("The ROI's size in µm or in pixels (x); click to switch", "ROI の大きさを µm か画素 (x) で。押して切り替え");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(120 * scale_);
    if (roiPx_ && stepX() > 0) {  // in pixels: kept as µm (the ROIs' files and the other images), shown and set as x pixels
        float px = float(roiUm_ / stepX());
        if (ImGui::SliderFloat("##pr", &px, 2, 100, "ROI %.0f px", ImGuiSliderFlags_Logarithmic)) roiUm_ = float(std::max(0.01, px * stepX()));
    } else {
        ImGui::SliderFloat("##pr", &roiUm_, 2, 50, "ROI %.0f µm", ImGuiSliderFlags_Logarithmic);
    }
    tip(fmt("Diameter of newly placed ROIs (currently %.1f x %.1f px). Existing ROIs keep their size.\n"
            "Right-click on an image to add/remove (that image only: per path, direct vs. delayed, per channel). Ctrl + right-click applies to all shown images at the same position.\n"
            "Left-click to select and drag to move (traces recompute on release). ROIs placed while computing join the run.\n"
            "Uses motion-corrected frames when 'Motion-corrected' is checked",
            roiUm_ / stepX(), roiUm_ / stepY()),
        fmt("これから置く ROI の直径 (いま %.1f x %.1f 画素)。置いてある ROI の大きさは変わらない。\n"
            "像の上で右クリックで追加 / 削除 (その像だけ: パス、直進と delayed、ch ごとの像は別)。Ctrl + 右クリックで、表示しているすべての像の同じ場所に。\n"
            "左クリックで選び、ドラッグで動かす (時系列は離したときに計算し直す)。計算中に置いた ROI はその計算に加わる。\n"
            "「揺れ補正済み」のときは、補正した後の像で計算する",
            roiUm_ / stepX(), roiUm_ / stepY()));
    ImGui::SameLine();
    ImGui::SetNextItemWidth(-1);
    ImGui::SliderFloat("##np", &neuropilUm_, 0, 30, neuropilUm_ > 0 ? "Neuropil %.0f µm" : "Neuropil off");
    tip(fmt("Neuropil ring width starting %.0f µm outside the ROI boundary (excluding other ROIs and their %.0f µm buffer). Shown around selected ROI; 0 disables",
            kNeuropilGapUm, kNeuropilGapUm),
        fmt("Neuropil: ROI の縁の %.0f µm 外から、この幅のリング (ほかの ROI とその %.0f µm 外は除く)。選んだ ROI にその縁を描く。0 で使わない",
            kNeuropilGapUm, kNeuropilGapUm));
    ImGui::BeginDisabled(neuropilUm_ <= 0);
    ImGui::Checkbox("Subtract neuropil", &npSub_);
    tip("Plot F - r x F_neuropil (suite2p-style; default r = 0.7)",
        "F − r × F_neuropil を描く (suite2p と同じ形。r の既定 0.7)");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(80 * scale_);
    ImGui::SliderFloat("##npr", &npR_, 0, 1.5f, "r %.2f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::EndDisabled();
    ImGui::Checkbox("Time filter", &roiSmooth_);
    tip("Display traces with a symmetric moving average (+/- X samples; truncated near edges). Display only; exported ROI values remain unfiltered",
        "時系列を前後の平均で表示する (各点とその前後 X 点の平均。端では少ない点で)。表示だけで、ROI の値の書き出しは元のまま");
    ImGui::SameLine();
    ImGui::BeginDisabled(!roiSmooth_);
    ImGui::SetNextItemWidth(-1);
    ImGui::SliderInt("##smooth", &roiSmoothHalf_, 1, 50, roiAlongT() ? "±%d frames" : "±%d steps", ImGuiSliderFlags_AlwaysClamp);
    ImGui::EndDisabled();
    if (roiAlongT()) {
        ImGui::Checkbox("Baseline", &baseOn_);
        tip("Estimate slow-varying F0 using the Xth percentile within a sliding window around each time point. ΔF/F divides by this F0, and Intensity plots F - F0.\n"
            "Applied in order: neuropil subtraction -> baseline -> time filter (display only)",
            "F0 を各点の前後 (窓) の X パーセンタイルにする (褪色などのゆっくりした変化を除く)。ΔF/F はこの F0 で割り、輝度は F − F0 を描く。\n"
            "順に neuropil を引く → baseline → 時間フィルタ。表示だけ");
        ImGui::SameLine();
        ImGui::BeginDisabled(!baseOn_);
        ImGui::SetNextItemWidth(80 * scale_);
        ImGui::SliderFloat("##bp", &basePct_, 1, 50, "%.0f %%", ImGuiSliderFlags_AlwaysClamp);
        tip("Percentile", "パーセンタイル");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(-1);
        ImGui::SliderFloat("##bw", &baseWin_, 2, 600, recordingRate() > 0 ? "Window %.0f s" : "Window %.0f frames",
                           ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
        ImGui::EndDisabled();
    }
    if (rois_.empty()) return;
    // The axis: seconds from <name>_Timestamp.csv (or the record length), else frames; µm along Z.
    const bool alongT = roiAlongT();
    const int N = alongT ? ref_->T : ref_->Z;
    std::vector<double> xs(static_cast<size_t>(N));
    const char* xLabel = "Frame";
    if (alongT) {
        const bool t = times_.size() == size_t(N);
        for (int k = 0; k < N; ++k) xs[size_t(k)] = t ? times_[size_t(k)] : k;
        if (t) xLabel = "Time [s]";
    } else {
        const double dz = ref_->cfg.step[3];
        for (int k = 0; k < N; ++k) xs[size_t(k)] = dz > 0 ? k * dz : k;
        xLabel = dz > 0 ? "Z [µm]" : "Step";
    }
    const std::string linkFor = fmt("%d %d %d", entry_, int(alongT), N);  // the x range the plots share, all at first
    if (linkFor != linkFor_) linkFor_ = linkFor, linkX0_ = xs.front(), linkX1_ = xs.back();
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const int R = int(rois_.size());
    const float gapY = 2 * scale_, axisH = ImGui::GetTextLineHeightWithSpacing() * 2;
    const float h = plotH_ ? plotH_ * scale_ : std::max(46 * scale_, (avail.y - axisH - float(R - 1) * gapY) / float(R));
    const float pw = std::max(80 * scale_, avail.x);
    const int at = std::clamp(alongT ? t_ : z_, 0, N - 1);
    const double now = xs[size_t(at)];
    const char* unit = plotMode_ == 1 ? " %" : "";
    std::vector<double> px, py;
    ImPlot::PushStyleVar(ImPlotStyleVar_PlotPadding, ImVec2(4 * scale_, 2 * scale_));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(sp, gapY));
    for (int k = 0; k < R; ++k) {
        const Roi& r = rois_[size_t(k)];
        const bool last = k == R - 1;
        if (ImPlot::BeginPlot(fmt("##roi%d", r.id).c_str(), ImVec2(pw, last ? h + axisH : h),
                              ImPlotFlags_NoLegend | ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect)) {
            ImPlot::SetupAxis(ImAxis_X1, last ? xLabel : nullptr, last ? ImPlotAxisFlags_None : ImPlotAxisFlags_NoTickLabels);
            ImPlot::SetupAxisLinks(ImAxis_X1, &linkX0_, &linkX1_);
            ImPlot::SetupAxis(ImAxis_Y1, nullptr, ImPlotAxisFlags_AutoFit);
            const bool ratio = r.plane == kRatioPlane;
            // (the same path over itself: its F, as the ratio tile's F / F0 is of)
            std::string where = ratio && ratioSame() ? "F " + ref_->planeName(ratioNum_)
                                : ratio              ? "Ratio " + ref_->planeName(ratioNum_) + " / " + ref_->planeName(ratioDen_)
                                : ref_->planes > 1   ? ref_->planeName(r.plane)
                                                     : "";
            if (r.lane == 1) where += where.empty() ? "delayed" : " delayed";
            std::string label = fmt("%d", r.id) + (where.empty() ? "" : "  " + where);
            const auto it = roiTraces_.find(r.id);
            if (it != roiTraces_.end()) {
                const ShownTrace& st = shownTrace(r, it->second);
                for (size_t j = 0; j < st.chans.size(); ++j) {
                    const std::vector<float>& vals = st.y[j];
                    if (vals.size() != size_t(N)) continue;
                    const size_t n = vals.size(), stride = std::max<size_t>(1, n / size_t(2 * std::max(40.f, pw)));
                    px.clear(), py.clear();
                    for (size_t i = 0; i < n; i += stride) px.push_back(xs[i]), py.push_back(vals[i]);
                    const int c = st.chans[j];
                    const ChannelView& v = views_[c];
                    ImPlotSpec spec;  // one channel: the ROI's colour; several: each channel's
                    spec.LineColor = ImGui::ColorConvertU32ToFloat4(st.chans.size() == 1 ? r.colour : IM_COL32(v.r, v.g, v.b, 255));
                    spec.LineWeight = 1.2f * scale_;
                    ImPlot::PlotLine(fmt("##v%d", c).c_str(), px.data(), py.data(), int(px.size()), spec);
                    const char* num = ratio && !ratioSame() && plotMode_ != 1 ? "%.3f" : "%.1f";  // a ratio's own value: 3 decimals
                    label += st.chans.size() == 1 ? fmt((std::string("   ") + num + "%s").c_str(), vals[size_t(at)], unit)
                                                  : fmt((std::string("   %s ") + num + "%s").c_str(), chName(c).c_str(), vals[size_t(at)], unit);
                }
            }
            const double pr = tracer_ ? tracer_->progress(r.id) : -1;
            if (pr >= 0) label += fmt("  (Computing %.0f %%)", 100 * pr);
            else if (it == roiTraces_.end()) label += "  (Computing)";
            ImPlot::PlotInfLines("##now", &now, 1);  // the frame (step) shown
            if (ImPlot::IsPlotHovered() && ImGui::IsMouseClicked(ImGuiMouseButton_Left) && ImGui::GetIO().KeyCtrl) {
                xResetArmed_ = true;  // Ctrl + click: all of x again (on release, below)
            } else if (ImPlot::IsPlotHovered() && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {  // go there; the ROI picked
                const double mx = ImPlot::GetPlotMousePos().x;
                const int to = int(std::clamp<ptrdiff_t>(std::lower_bound(xs.begin(), xs.end(), mx) - xs.begin(), 0, N - 1));
                int& v = along();
                if (to != v) v = to, moved(v);
                selRoi_ = r.id;
            }
            const ImVec2 pp = ImPlot::GetPlotPos(), ps = ImPlot::GetPlotSize();
            if (r.id == selRoi_) ImPlot::GetPlotDrawList()->AddRect(pp, ImVec2(pp.x + ps.x, pp.y + ps.y), r.colour, 0, 0, 2 * scale_);
            ImPlot::GetPlotDrawList()->AddText(ImVec2(pp.x + 4, pp.y + 2), r.colour, label.c_str());
            ImPlot::EndPlot();
        }
    }
    ImGui::PopStyleVar();
    ImPlot::PopStyleVar();
    releaseXReset(xs.front(), xs.back());
}
}  // namespace viewer
