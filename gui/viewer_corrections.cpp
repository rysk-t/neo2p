// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// ViewerApp (viewer_app.h): the motion correction, the 3D filters and the alignment to another day.
#include "finite_bits.h"
#include "viewer_app.h"
#include "plane_specs.h"
#include "run_artifacts.h"
#include "scan_values.h"

namespace viewer {

static std::string motionMeasureWarnings(const Recording& r,const MotionTable& m){
    std::string warnings;
    if(r.T>1&&r.Z==1)for(const auto& p:neo2p::planeSpecs(r))
        if(!m.hasMeasuredShift(p.path,p.channel)){
            if(!warnings.empty())warnings+="\n";
            warnings+=noMeasuredMotionWarning(p.path,p.channel);
        }
    return warnings;
}

ViewProc ViewerApp::proc() const {
    ViewProc p;
    p.scan=shownScan();
    if (motionOn_ && !mosaic_ && motionCompatible()) p.motion = motion_;
    if (ref_ && ref_->Z > 1) {
        p.median = medianOn_, p.gauss = gaussOn_;
        for (int a = 0; a < 3; ++a) p.size[a] = medSize_[a], p.sigma[a] = sigma_[a];
    }
    return p;
}

fs::path ViewerApp::scanFile() const {
    if (!rec_ || entry_<0) return {};
    const auto d=cacheDir(*rec_);
    return d.empty()?fs::path():d/fs::u8path(entries_[size_t(entry_)].name+"_scan_calibration.json");
}

void ViewerApp::loadScan() {
    if (!rec_ || mosaic_ || rec_->joined()) return;
    scanMetadata_=ViewScan::hasMetadata(*rec_);
    const auto file=scanFile(); std::error_code ec;
    if (!file.empty() && fs::exists(file,ec))scan_=ViewScan::load(*rec_,file,scanErr_);
    if (scan_) {
        const auto& m=scan_->manual(); scanManual_=m.bidirectional;
        scanParity_=std::max(0,m.forwardParity); scanFill_=std::max(0.,m.fillTime);
        scanLongKernel_=scan_->kernel()==neo2p::scan::PhaseKernel::Long;
        scanOn_=scan_->applied();
    }
    scanPrompt_.begin(*rec_,false,scan_&&scan_->manual().bidirectional);
    if(scanPrompt_.chosen())applyScanChoice();
}

void ViewerApp::applyScanChoice(){
    const auto g=scanPrompt_.choice();
    if(!g.bidirectional){
        scanManual_=false;scanOn_=false;scanDirty_=scan_&&scan_->manual().bidirectional;scanChanged();return;
    }
    scanManual_=true;scanParity_=g.forwardParity;scanFill_=g.fillTime;
    if(scan_&&scan_->manual().bidirectional&&scan_->manual().forwardParity==g.forwardParity&&scan_->manual().fillTime==g.fillTime){
        scanDirty_=false;scanOn_=scan_->applied();scanChanged();return;
    }
    scanDirty_=true;scanOn_=false;scanChanged();startScan();
}

void ViewerApp::cancelScan() {
    if (!scanJob_) return;
    scanJob_->cancel=true;
    if (scanJob_->th.joinable()) scanJob_->th.join();
    scanJob_.reset();
}

void ViewerApp::startScan(const fs::path& import) {
    if (!rec_ || mosaic_ || rec_->joined() || scanJob_ || motionJob_ || alignJob_) return;
    auto j=std::make_unique<ScanJob>();
    ScanJob* jp=j.get(); const Recording* r=rec_.get();
    neo2p::scan::GeometryOverride manual;
    if (scanManual_ && !scanMetadata_) manual={true,scanParity_,scanFill_};
    const auto file=scanFile(); const int frames=scanFrames_;
    const auto kernel=scanLongKernel_?neo2p::scan::PhaseKernel::Long:neo2p::scan::PhaseKernel::Short;
    j->th=gui::jobThread("Scan phase",[jp](const std::string& e){ jp->err=e; jp->done=true; },[jp,r,manual,file,frames,import,kernel] {
        auto v=import.empty()?ViewScan::estimate(*r,manual,frames,jp->cancel,jp->err,kernel):ViewScan::load(*r,import,jp->err);
        if (v && !jp->cancel) {
            if (!file.empty() && !v->save(file,jp->saveErr)) jp->saveErr="Cannot save scan calibration: "+jp->saveErr;
            jp->out=std::move(v);
        }
        jp->done=true;
    });
    scanJob_=std::move(j);
    scanErr_.clear();
}

void ViewerApp::pollScan() {
    if (!scanJob_ || !scanJob_->done) return;
    if (scanJob_->th.joinable()) scanJob_->th.join();
    if (scanJob_->out) {
        scan_=scanJob_->out; scanDirty_=false; scanOn_=scan_->applied();
        const auto& m=scan_->manual(); scanManual_=m.bidirectional;
        scanParity_=std::max(0,m.forwardParity); scanFill_=std::max(0.,m.fillTime);
        scanLongKernel_=scan_->kernel()==neo2p::scan::PhaseKernel::Long;
    }
    scanErr_=!scanJob_->err.empty()?scanJob_->err:scanJob_->saveErr;
    scanJob_.reset();
    scanChanged();
}

void ViewerApp::scanChanged() {
    if (!motionCompatible()) {
        motionOn_=false;motion_.reset();motionStamp_.clear();motionErr_.clear();
        loadMotion();
    }
    if (!alignCompatible()) alignOn_=overlay_=false;
    ovFor_.reset();
    afterProcChange();
}

void ViewerApp::scanControls() {
    const bool busy=scanJob_ || motionJob_ || alignJob_;
    ImGui::AlignTextToFramePadding(); ImGui::TextUnformatted("Scan phase");
    tip("Estimate the forward/backward line phase in the original scan coordinates, before motion correction. Uses scan metadata when available. The calibration is saved in _cached and can be shared with --scan file.",
        "往路と復路の行の位相を生の走査座標で推定し、揺れ補正より前に適用する。走査メタデータがあれば自動で使う。推定値は _cached に残し、CLI の --scan file と共用できる。");
    ImGui::SameLine(110*scale_);
    ImGui::BeginDisabled(busy);
    if (ImGui::Button("Estimate##scan")) startScan();
    tip("Estimate from this recording; replaces its cached calibration only on success", "この記録から推定する。成功したときだけ既存の校正を更新する。");
    ImGui::SameLine();
    if (ImGui::Button("Load##scan")) {
        wchar_t file[MAX_PATH]=L""; OPENFILENAMEW ofn={}; ofn.lStructSize=sizeof(ofn);
        ofn.lpstrFilter=L"Scan calibration (*.json)\0*.json\0"; ofn.lpstrFile=file; ofn.nMaxFile=MAX_PATH;
        const auto initial=folder_.wstring(); ofn.lpstrInitialDir=initial.c_str(); ofn.Flags=OFN_FILEMUSTEXIST|OFN_NOCHANGEDIR;
        if (GetOpenFileNameW(&ofn)) startScan(fs::path(file));
    }
    tip("Load a matching CLI scan_calibration.json or scan.json; verify its geometry and recording identity", "同じ記録について CLI で作った scan_calibration.json または scan.json を読み込む (走査形状と記録を照合)。");
    bool changed=false;
    scanPrompt_.settings();
    ImGui::BeginDisabled(!scan_ || scanDirty_);
    if (ImGui::Checkbox("Apply scan correction##scan",&scanOn_)) scanChanged();
    ImGui::EndDisabled();
    tip("Toggle to compare before/after with the same display range. Applies to frames, projections, ROI traces and all exports; incompatible motion/alignment tables are disabled.",
        "表示範囲を変えずに補正前後を比較。フレーム、投影、ROI 時系列、すべての書き出しに適用し、指紋が異なる揺れ補正・位置合わせは使わない。");
    ImGui::EndDisabled();
    if (scanJob_) {
        ImGui::TextDisabled("Estimating scan phase..."); ImGui::SameLine();
        if (ImGui::Button("Cancel##scan")) scanJob_->cancel=true;
    }
    if (!scanErr_.empty()) { ImGui::PushStyleColor(ImGuiCol_Text,kWarn); ImGui::TextWrapped("%s",scanErr_.c_str()); ImGui::PopStyleColor(); }
    if (scanDirty_) ImGui::TextColored(kWarn,"Geometry changed: estimate again");
    if(scan_){
        const auto& lanes=scan_->manifest().at("members").at(0).at("lanes");
        int applied=0;double first=0.;bool phaseOnly=true;
        for(const auto& lane:lanes){
            const auto& e=lane.at("estimate");
            if(e.value("applied",false)){
                if(applied++==0){phaseOnly=e.value("phase_only",false);first=e.at(phaseOnly?"applied_effective_phase":"applied_delta").get<double>();}
            }
        }
        if(!applied)ImGui::TextColored(kWarn,"%s",gui::scanText("No correction: phase not resolved / unsupported geometry","補正なし: 位相未同定・走査形状不適合"));
        else if(scanDirty_)ImGui::TextDisabled("%s",gui::scanText("Previous calibration; estimate again","旧校正: 再推定が必要"));
        else if(scanOn_)ImGui::TextWrapped(gui::scanText("Correcting %d/%zu lanes; %s %.3f","補正中 %d/%zu lane・%s %.3f"),applied,lanes.size(),phaseOnly?"phase":"delta",first);
        else ImGui::TextWrapped(gui::scanText("Correction off; calibrated %s %.3f","補正オフ・校正 %s %.3f"),phaseOnly?"phase":"delta",first);
        gui::scanTip("Summary of the actual selected calibration (the first applied lane is shown). Details has each path/lane, uncertainty and diagnostics.","選択した校正の要約です（補正を適用する最初の lane を表示）。Details に path/lane ごとの値・区間・診断があります。");
    }else if(!scanJob_)ImGui::TextDisabled("%s",gui::scanText("No scan calibration yet","走査校正なし"));
    if(ImGui::TreeNode(gui::scanText("Details##scan","詳細##scan"))){
        ImGui::BeginDisabled(busy);
    if (scanMetadata_) ImGui::TextDisabled("Geometry: metadata");
    else {
        changed|=ImGui::Checkbox("Assume bidirectional##scan",&scanManual_);
        tip("Only for recordings without scan metadata. This is a user assumption, not an instrument calibration; only phase, never PMT inversion, is applied.",
            "走査情報のない記録だけ。利用者の仮定であり装置の校正ではないため、位相だけを適用し PMT の逆変換は行わない。");
        if (scanManual_) {
            ImGui::TextUnformatted("Forward"); ImGui::SameLine(110*scale_);
            changed|=ImGui::RadioButton("Even##scan",&scanParity_,0); ImGui::SameLine();
            changed|=ImGui::RadioButton("Odd##scan",&scanParity_,1);
            tip("Which displayed rows are forward (+x), using zero-based row numbers. Unknown physical direction changes the fitted sign, not the fixed-parity result.",
                "+x の往路となる行 (0 始まり) を選ぶ。物理方向が不明な場合、固定パリティなら推定値の符号だけが変わる。");
            ImGui::TextUnformatted("Fill fraction"); ImGui::SameLine(110*scale_); ImGui::SetNextItemWidth(100*scale_);
            if (ImGui::InputDouble("##scanfill",&scanFill_,0,0,"%.3f")) { scanFill_=std::isfinite(scanFill_)?std::clamp(scanFill_,0.,1.):0.; changed=true; }
            tip("0: constant velocity; (0, 1]: fraction of the resonant half-period recording pixels (sinusoidal velocity).", "0 は等速、0 より大きく 1 以下は正弦走査の半周期内の記録時間割合。");
        }
    }
    ImGui::TextUnformatted("Scan frames"); ImGui::SameLine(110*scale_); ImGui::SetNextItemWidth(100*scale_);
    if (ImGui::InputInt("##scanframes",&scanFrames_,0,0)) scanFrames_=std::clamp(scanFrames_,1,1000000);
    tip("Maximum saved frames used for estimation (Z stacks use evenly spaced steps).", "推定に使う最大フレーム数。Z スタックでは均等に選んだ段を使う。");
    changed|=ImGui::Checkbox("Long phase kernel##scan",&scanLongKernel_);
    tip("Use the longer phase FIR instead of the faster Lanczos-3. It preserves more high-frequency detail and typically introduces less x-lag1 noise correlation.",
        "高速な Lanczos-3 の代わりに長い位相 FIR を使う。高周波の減衰や x lag1 ノイズ相関の増加が小さい傾向がある。");
    if (changed) { scanDirty_=true; scanOn_=false; scanChanged(); }
        ImGui::EndDisabled();
    if (scan_) {
        const auto& a=scan_->manifest().at("members").at(0);
        ImGui::TextWrapped("%s",a.at("geometry").value("source",std::string()).c_str());
        tip("The geometry actually used by this calibration", "この校正で実際に使った走査形状。");
        ImGui::TextDisabled("ID %s",scan_->id().c_str());
        tip("Calibration fingerprint. Motion and alignment must use the same raw-coordinate correction.\n"+u8(scanFile()),
            "走査補正の指紋。揺れ補正と日間位置合わせでは同じものを使う必要がある。\n"+u8(scanFile()));
        for (const auto& lane:a.at("lanes")) {
            const auto& e=lane.at("estimate"); const auto& phase=e.at("effective_phase");
            const int s=lane.at("plane"), c=lane.at("lane");
            const std::string name=fmt("P%d C%d",s+1,c+1);
            if (phase.at("valid").get<bool>()) {
                const auto ci=phase.at("interval95");
                ImGui::TextDisabled("%s: %.3f [%.3f, %.3f]",name.c_str(),phase.at("value").get<double>(),ci[0].get<double>(),ci[1].get<double>());
            } else ImGui::TextDisabled("%s: unresolved phase",name.c_str());
            tip("Effective phase and approximate 95% block interval in central-pixel dwell units. Not an absolute hardware confidence interval.",
                "中央画素の滞在時間単位の実効位相とブロック近似 95% 区間。ハードウェアの絶対的な信頼区間ではない。");
            const bool applied=e.at("applied").get<bool>();
            ImGui::TextWrapped("%s%s",applied?e.value("method",std::string()).c_str():"No correction",applied?"":" (fallback)");
            gui::scanTip("Identified correction model: effective phase only if timing and response tail cannot be independently separated.","同定できた補正モデルです。時間ずれと応答尾を独立に分離できない場合は実効位相だけ補正します。");
            if (applied) {ImGui::TextDisabled("Applied %s %.3f, tau %.3f",e.at("phase_only").get<bool>()?"phase":"delta",
                 e.at(e.at("phase_only").get<bool>()?"applied_effective_phase":"applied_delta").get<double>(), e.at("applied_tau").get<double>());
            gui::scanTip("Applied timing offset Δ and response-tail time constant τ in central-pixel dwell units. Phase-only uses effective Δ+τ with τ=0 because the two were not separately identified.","適用する時間ずれ Δ と応答尾の時定数 τ（中央画素滞在時間単位）。位相のみの場合は実効 Δ+τ を適用し、分離できないため τ=0 とします。"); }
            const auto diagnostic=lane.value("diagnostic",nlohmann::json::object());
            if(diagnostic.contains("geometry_proposal")){
                const auto& suggestion=diagnostic.at("geometry_proposal");
                const bool bidi=suggestion.value("bidirectional_evidence",false);
                ImGui::TextWrapped("Geometry proposal: %s",suggestion.value("reason",std::string()).c_str());
                gui::scanTip("Image-derived evidence for alternating scan direction; not hardware measurements.","画像からの往復走査判定です。装置の計測値ではありません。");
                if(suggestion.contains("fill")){
                    const auto& fill=suggestion.at("fill");
                    if(fill.value("valid",false)){
                        const auto ci=fill.at("interval95");const double value=fill.at("value");
                        ImGui::TextDisabled("Suggested fill %.3f [%.3f, %.3f]",value,ci[0].get<double>(),ci[1].get<double>());gui::scanFillTip();
                        if(bidi&&!scanMetadata_&&!scanManual_&&a.at("lanes").size()==1&&!busy){
                            if(ImGui::Button("Use suggested geometry##scan")){
                                scanManual_=true;scanParity_=0;scanFill_=value;scanDirty_=true;scanOn_=false;scanChanged();startScan();
                            }
                            tip("Explicitly use the proposed bidirectional geometry and estimate correction; the proposal itself never applies anything.",
                                "往復・fill の提案値を明示的に選び、補正を推定する。提案のみでは適用しない。");
                        }
                    }else{
                        if(fill.value("blocks",0)>0){
                            const auto ci=fill.at("interval95");
                            ImGui::TextDisabled("Unresolved fill candidate %.3f [%.3f, %.3f]",suggestion.at("fill_best_candidate").get<double>(),ci[0].get<double>(),ci[1].get<double>());gui::scanFillTip();
                        }
                        ImGui::TextWrapped("Fill not suggested: %s",fill.value("reason",std::string("insufficient directional phase")).c_str());gui::scanFillTip();
                    }
                }
            }
            if (diagnostic.is_object() && diagnostic.contains("residual_before") && diagnostic.contains("residual_after") &&
                diagnostic["residual_before"].is_number() && diagnostic["residual_after"].is_number()){
                ImGui::TextDisabled("Row RMS %.3g -> %.3g",diagnostic["residual_before"].get<double>(),diagnostic["residual_after"].get<double>());
                gui::scanTip("Adjacent-row residual RMS before and after correction, in AD units; lower can indicate better consistency but is not independent ground truth.","補正前後の隣接行残差 RMS（AD 単位）。小さいほど整合する傾向ですが独立の正解値ではありません。");
            }
            if (!e.value("fallback",std::string()).empty()){
                ImGui::TextWrapped("%s",e.at("fallback").get<std::string>().c_str());
                gui::scanTip("Reason the full timing/response decomposition was not identifiable; phase-only or no correction is used.","時間ずれと応答尾を分離同定できなかった理由です。位相のみ、または補正なしを使います。");
            }
        }
    }
        ImGui::TreePop();
    }
    if (motion_ && !motionCompatible()) { ImGui::TextColored(kWarn,"Motion: scan differs; recompute"); tip("This motion table was measured under a different scan correction.","走査補正の指紋が異なる揺れ補正表。現在の設定で測り直す。"); }
    if (align_ && !alignCompatible()) { ImGui::TextColored(kWarn,"Alignment: scan differs; recompute"); tip("This alignment table was measured under a different scan correction.","走査補正の指紋が異なる日間位置合わせ表。現在の設定で測り直す。"); }
}

fs::path ViewerApp::motionFile() const {
    if (!rec_ || entry_ < 0) return {};
    return motionCacheFile(*rec_,entries_[size_t(entry_)].name,scanId());
}

fs::path ViewerApp::motionFileToWrite() const {
    if (!rec_ || entry_ < 0) return {};
    return motionCacheFile(*rec_,entries_[size_t(entry_)].name,scanId(),true);
}

bool ViewerApp::loadMotion(bool requested) {
    const fs::path f = motionFile();
    std::error_code ec;
    if (f.empty() || !fs::exists(neo2p::ioPath(f), ec)) {
        if (requested) motionErr_ = "No saved motion for the current recording and scan correction";
        return false;
    }
    auto m = std::make_shared<MotionTable>();
    std::string err;
    if (m->load(f, err) && neo2p::matchesMotionCache(*m,rec_->T,*rec_,neo2p::motionRecordingFingerprint(*rec_),scanId(),err)) {
        motion_ = m, motionNonrigid_ = m->opt.nonrigid, motionBlock_ = m->opt.side(), motionBlockUm_ = m->opt.blockUm, motionPasses_ = m->opt.passes, motionStamp_ = fileStamp(f);
        motionMaxRigid_ = std::clamp(m->opt.maxRigid, 1, MotionOptions::kMaxRigidLimit);
        motionMaxBlock_ = std::clamp(m->opt.maxBlock, 1, MotionOptions::kMaxBlockLimit);
        motionErr_=motionMeasureWarnings(*rec_,*m);
        return true;
    } else {
        motionErr_ = err.empty()?"Motion table differs in dimensions or scan coordinates; recompute":err;
        return false;
    }
}

void ViewerApp::cancelMotion() {
    if (!motionJob_) return;
    motionJob_->cancel = true;
    if (motionJob_->th.joinable()) motionJob_->th.join();
    motionJob_.reset();
}

void ViewerApp::startMotion() {
    cancelMotion();
    if (!rec_ || mosaic_ || scanJob_) return;
    const Recording* r = rec_.get();
    auto j = std::make_unique<MotionJob>();
    const bool alongZ = r->T == 1 && r->Z > 1;
    std::vector<int> planes;
    for (int s = 0; s < std::min(r->planes, kMaxPlanes); ++s) planes.push_back(s);
    MotionOptions o;
    if (motion_) o.interpolation = motion_->opt.interpolation;
    o.nonrigid = motionNonrigid_;
    o.block = blockChosen().block, o.blockH = blockChosen().blockH, o.blockUm = o.blockH > 0;
    o.passes = motionPasses_;
    o.maxRigid = motionMaxRigid_, o.maxBlock = motionMaxBlock_;
    const auto sc=shownScan();
    o.adZero = sc && r->Z==1 ? 0 : r->cfg.adZero;
    MotionJob* jp = j.get();
    const fs::path file = motionFileToWrite();
    // Time-multiplex: the direct and delayed images measured apart, each lane's shifts on its channels.
    const std::vector<std::vector<int>> lanes = motionLanes(*r);
    const int perFrame = sc && r->Z==1 ? std::max(1,int(lanes.size())) : r->Z;
    const int64_t total = int64_t(planes.size()) * r->T * perFrame * (alongZ ? 1 : motionPasses_);
    j->total = total <= std::numeric_limits<int>::max() ? int(total) : 0;
    j->th = std::thread([jp, r, planes, alongZ, o, file, lanes,sc] {
        auto m = std::make_shared<MotionTable>();
        m->alongZ = alongZ, m->opt = o, m->T = r->T, m->Z = r->Z;
        if (sc) m->scanFingerprint=sc->id();
        // A failure on the way (memory for the frames, which the pool's workers now pass on: review 2026-11-26) ends
        // this job with its message, not the viewer.
        try {
            motion::ThreadPool pool(0);
            for (int s : planes) {
                std::vector<PlaneMotion> pm;
                std::string err;
                // ReadFile reads, a reader lent each frame (2026-11-26: through the mapping, a DCIMG on an HDD read at
                // ~11 MB/s the first time); the readers held with r, gone with this getter.
                const auto readers = std::make_shared<viewer::PlaneReaders>();
                auto get = [r, s, readers,sc](int t, int z, Frame& f) { return sc?sc->frame(*r,t,z,s,f):readers->planeFrame(*r, t, z, s, f); };
                const bool ok=sc && r->Z==1 ? sc->measure(*r,s,o,lanes,pool,pm,jp->cancel,err,&jp->progress) :
                    measureLanes(s, r->T, r->Z, alongZ, o, lanes, get, pool, pm, jp->cancel, jp->progress, err);
                if (ok)
                    for (PlaneMotion& p : pm) m->planes.push_back(std::move(p));
                else if (jp->cancel) break;
                else if (sc) { jp->err=err; break; }
            }
        } catch (const std::exception& e) {
            jp->err = std::string("Motion correction failed: ") + e.what();
            jp->done = true;
            return;
        }
        if (jp->cancel) jp->err = "Canceled";
        else if (m->planes.empty()) jp->err = "Motion correction: no frames to measure";
        else if (jp->err.empty() && !file.empty() && (!neo2p::ensureCacheDirectory(file.parent_path(),jp->saveErr)||
                 !m->save(file,jp->saveErr,true,neo2p::motionRecordingFingerprint(*r)))) jp->saveErr = "Cannot save motion shifts: " + jp->saveErr;
        if (jp->err.empty()) jp->out = m;
        jp->done = true;
    });
    motionJob_ = std::move(j);
}

void ViewerApp::pollMotion() {
    if (!motionJob_ || !motionJob_->done) return;
    if (motionJob_->th.joinable()) motionJob_->th.join();
    if (motionJob_->out)  // shown corrected (Display); named by its file when saved (the ROI traces' cache)
        motion_ = motionJob_->out, motionOn_ = true, motionStamp_ = motionJob_->saveErr.empty() ? fileStamp(motionFileToWrite()) : "";
    motionErr_ = !motionJob_->err.empty() ? motionJob_->err : motionJob_->saveErr;
    if(motionJob_->out&&rec_){
        const auto warnings=motionMeasureWarnings(*rec_,*motionJob_->out);
        if(!warnings.empty()){
            if(!motionErr_.empty())motionErr_+="\n";
            motionErr_+=warnings;
        }
    }
    motionJob_.reset();
    afterProcChange();
}

void ViewerApp::afterProcChange() {
    markFrameDirty();
    if (proj_) startProjection();
}

fs::path ViewerApp::alignFile() const {
    if (!rec_ || entry_ < 0) return {};
    return cachedOrBeside(*rec_, entries_[size_t(entry_)].name + "_align.json");
}

fs::path ViewerApp::alignFileToWrite() const {
    if (!rec_ || entry_ < 0) return {};
    const fs::path d = cacheDir(*rec_);
    return d.empty() ? fs::path() : d / fs::u8path(entries_[size_t(entry_)].name + "_align.json");
}

void ViewerApp::loadAlign() {
    const fs::path f = alignFile();
    std::error_code ec;
    if (f.empty() || !fs::exists(f, ec) || !alignable()) return;
    auto t = std::make_shared<AlignTable>();
    std::string err;
    if (!t->load(f, err)) {
        alignErr_ = err;
        return;
    }
    for (const PlaneAlign& pa : t->planes)
        if (pa.r.W != rec_->W || pa.r.H != rec_->H) {
            alignErr_ = u8(f.filename()) + ": for a recording of another size";
            return;
        }
    align_ = t, alignRef_ = fs::u8path(t->reference), alignStamp_ = fileStamp(f);
    alignReferenceOk_=viewAlignmentReferenceMatches(*t,alignErr_);
}

void ViewerApp::chooseReference() {
    wchar_t file[MAX_PATH] = L"";
    OPENFILENAMEW ofn = {};
    ofn.lStructSize = sizeof(ofn);
    ofn.lpstrFilter = L"Recording or image (Config_*.txt, *.dat, *.tif, *.nd2, *.dcimg)\0Config_*.txt;*.dat;*.tif;*.tiff;*.nd2;*.dcimg\0All files\0*.*\0";
    ofn.lpstrFile = file;
    ofn.nMaxFile = MAX_PATH;
    const std::wstring init = (alignRef_.empty() ? folder_ : alignRef_.parent_path()).wstring();
    if (!init.empty()) ofn.lpstrInitialDir = init.c_str();
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_NOCHANGEDIR;
    if (GetOpenFileNameW(&ofn)) alignRef_ = fs::path(file), alignErr_.clear(), alignNote_.clear();
}

void ViewerApp::cancelAlign() {
    if (!alignJob_) return;
    alignJob_->cancel = true;
    if (alignJob_->th.joinable()) alignJob_->th.join();
    alignJob_.reset();
}

void ViewerApp::startAlign(bool imagesOnly) {
    cancelAlign();
    if (!alignable() || alignRef_.empty() || scanJob_) return;
    auto j = std::make_unique<AlignJob>();
    j->imagesOnly = imagesOnly;
    j->total = rec_->T;
    AlignJob* jp = j.get();
    const Recording* r = rec_.get();
    const std::shared_ptr<const MotionTable> m = motionCompatible()?motion_:nullptr;
    const auto sc=shownScan();
    const auto expected=imagesOnly?align_:nullptr;
    const fs::path refPath = alignRef_, file = alignFileToWrite();
    j->th = gui::jobThread("Alignment", [jp](const std::string& e) { jp->err = e, jp->done = true; }, [jp, r, m, refPath, file,sc,expected] {
        auto t = std::make_shared<AlignTable>();
        if (alignToReference(*r, m.get(), refPath, *t, jp->mine, jp->theirs, jp->note, jp->err, &jp->cancel, &jp->progress, jp->imagesOnly,sc.get(),expected.get())) {
            if (!jp->imagesOnly && !file.empty() && (!neo2p::ensureCacheDirectory(file.parent_path(),jp->saveErr)||!t->save(file, jp->saveErr))) jp->saveErr = "Cannot save alignment transform: " + jp->saveErr;
            jp->out = t;
        }
        jp->done = true;
    });
    alignJob_ = std::move(j);
}

void ViewerApp::pollAlign() {
    if (!alignJob_ || !alignJob_->done) return;
    if (alignJob_->th.joinable()) alignJob_->th.join();
    AlignJob& j = *alignJob_;
    if (j.out) {
        if (!j.imagesOnly)
            align_ = j.out, alignOn_ = true, alignReferenceOk_=true, alignNote_ = j.note, alignStamp_ = j.saveErr.empty() ? fileStamp(alignFileToWrite()) : "";
        ovMine_.clear(), ovRef_.clear();
        for (const auto& v : j.mine) ovMine_.push_back(v.empty() ? std::vector<double>() : v[0]);
        for (const auto& v : j.theirs) ovRef_.push_back(v.empty() ? std::vector<double>() : v[0]);
        ovFor_ = align_;
    }
    alignErr_ = !j.err.empty() ? j.err : j.saveErr;
    if (!j.err.empty()) {
        overlay_ = false;
        if (j.imagesOnly && j.err.find("reference scan fingerprint differs")!=std::string::npos)
            alignReferenceOk_=alignOn_=false;
    }
    alignJob_.reset();
    afterProcChange();
}

bool ViewerApp::overlayFrame(int s, Frame& f) const {
    if (!align_ || ovFor_ != align_ || s >= int(ovRef_.size()) || s >= int(ovMine_.size()) || ovRef_[size_t(s)].empty()) return false;
    const PlaneAlign* pa = align_->plane(s);
    if (!pa) return false;
    const int W = pa->r.W, H = pa->r.H;
    if (ovRef_[size_t(s)].size() != size_t(W) * H || ovMine_[size_t(s)].size() != size_t(W) * H) return false;
    std::vector<float> mine(ovMine_[size_t(s)].begin(), ovMine_[size_t(s)].end()), al(size_t(W) * H, std::nanf(""));
    if (alignOn_) dayalign::applyMap(pa->map, mine.data(), std::nanf(""), al.data());
    else if (mine.size() == al.size()) al = mine;
    f = Frame{};
    f.width = W, f.height = H, f.channels = 2;
    f.pixels.assign(size_t(W) * H * 2, 0);
    f.initInvalid();
    auto put = [&](const std::vector<float>& v, int c) {
        std::vector<float> s2;
        for (float x : v)
            if (neo2p::core::finiteBits(x)) s2.push_back(x);
        for (size_t i = 0; i < v.size(); ++i)
            if (!neo2p::core::finiteBits(v[i])) f.markInvalid(i, c);
        if (s2.empty()) return;
        std::sort(s2.begin(), s2.end());
        const float lo = s2[size_t(0.005 * double(s2.size() - 1))], hi = s2[size_t(0.998 * double(s2.size() - 1))];
        int16_t* d = f.channel(c);
        for (size_t i = 0; i < v.size(); ++i)
            d[i] = !neo2p::core::finiteBits(v[i]) ? 0 : int16_t(std::clamp((v[i] - lo) / std::max(1e-6f, hi - lo) * 10000.f, 0.f, 10000.f));
    };
    put(std::vector<float>(ovRef_[size_t(s)].begin(), ovRef_[size_t(s)].end()), 0);
    put(al, 1);
    f.compactInvalid();
    return true;
}

void ViewerApp::alignControls() {
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Ref day");
    tip("Align to the same FOV from another day to track the same cells across days.\n"
        "Computes a rotation and shift, an affine transform fitted to the blocks' shifts, then a correction per block, from both mean and max projections (after motion correction if measured).\n"
        "Saved to _cached\\<name>_align.json and loaded automatically next time. View with Display 'Align to ref' / 'Overlay', and export with Export 'Align to ref'.\n"
        "Supported between time-series or single images with matching pixel dimensions per path",
        "別の日の同じ視野に合わせる (同じ細胞を日をまたいで見るため)。\n"
        "両方の平均と最大の像 (揺れ補正を測ってあれば補正後) から、回転と平行移動、ブロックのずれに当てはめたアフィン変換、残りのブロックごとの補正を求める。\n"
        "結果は記録のフォルダの _cached\\<名前>_align.json に残し、次に開いたときはそれを使う。見るのは Display の「基準に合わせる」と「重ねる」、TIFF には Export の「基準に合わせる」で。\n"
        "時系列か 1 枚の像どうし、パスごとに同じ画素数のときだけ");
    ImGui::SameLine(110 * scale_);
    ImGui::BeginDisabled(alignJob_ != nullptr || scanJob_ != nullptr);
    if (ImGui::Button("Choose##al")) chooseReference();
    tip("Choose a reference-day recording (Config_*.txt, .dat, TIFF, ND2) or mean image (TIFF)",
        "基準にする日の記録 (Config_*.txt、.dat、TIFF) か、平均の像 (TIFF) を選ぶ");
    ImGui::SameLine();
    ImGui::BeginDisabled(alignRef_.empty());
    if (ImGui::Button("Align##al")) startAlign(false);
    ImGui::EndDisabled();
    ImGui::EndDisabled();
    tip(align_ ? "Recompute alignment and overwrite <name>_align.json" : "Compute alignment and save <name>_align.json",
        align_ ? "合わせ直して <名前>_align.json を書き直す" : "合わせて <名前>_align.json に書く");
    if (!alignRef_.empty()) {
        ImGui::SameLine();
        ImGui::TextDisabled("%s", u8(alignRef_.filename()).c_str());
        tip(u8(alignRef_));
    }
    if (alignJob_) {
        const float f = alignJob_->total ? float(alignJob_->progress) / float(alignJob_->total) : 0.f;
        ImGui::ProgressBar(f > 0 ? f : -float(ImGui::GetTime()), ImVec2(-80 * scale_, 0), alignJob_->imagesOnly ? "Building mean" : "Aligning");
        ImGui::SameLine();
        if (ImGui::Button("Cancel##al")) alignJob_->cancel = true;
    } else if (!alignErr_.empty()) {
        ImGui::TextColored(kWarn, "%s", alignErr_.c_str());
    } else if (align_) {
        for (const PlaneAlign& pa : align_->planes) {
            const auto c = pa.r.centreShift();
            const std::string name = ref_->planes > 1 ? (ref_->planeName(pa.plane).empty() ? fmt("Path %d ", pa.plane) : ref_->planeName(pa.plane) + " ") : "";
            const auto sc = pa.r.scale();
            ImGui::TextDisabled("%s%.2f°, %.1f, %.1f px, r %.3f", name.c_str(), pa.r.rotationDeg(), c[0], c[1], pa.r.corr[3]);
            tip(fmt("Rotation %.3f deg, scale %.4f x %.4f, centre shift %.2f, %.2f px (current day relative to reference day).\n"
                    "Correlation with the reference: %.3f before, %.3f after the rotation and shift, %.3f after the affine fit (%d blocks), %.3f at the end.\n"
                    "Per-block correction: %s",
                    pa.r.rotationDeg(), sc[0], sc[1], c[0], c[1], pa.r.corr[0], pa.r.corr[1], pa.r.corr[2], pa.r.fitted, pa.r.corr[3],
                    pa.r.used ? "used" : "not used (it did not raise the correlation)"),
                fmt("回転 %.3f°、倍率 %.4f x %.4f、中心のずれ %.2f, %.2f px (基準の日から見たこの日の位置)。\n"
                    "基準との相関: 合わせる前 %.3f、回転と平行移動のあと %.3f、アフィン変換のあと %.3f (%d ブロック)、最後 %.3f。\n"
                    "ブロックごとの補正: %s",
                    pa.r.rotationDeg(), sc[0], sc[1], c[0], c[1], pa.r.corr[0], pa.r.corr[1], pa.r.corr[2], pa.r.fitted, pa.r.corr[3],
                    pa.r.used ? "使った" : "使っていない (相関が上がらなかった)"));
        }
        if (!alignNote_.empty()) ImGui::TextColored(kWarn, "%s", alignNote_.c_str());
    }
}

std::string ViewerApp::stackWanted() const {
    const ViewProc p = proc();
    if (!ref_ || !p.filters() || ref_->Z < 2) return "";
    std::string k = fmt("%d/%d/%d ", entry_, t_, mosaic_ ? mosaic_->decim : 0) + p.key() + " planes";
    for (int s : shownPlanes()) k += fmt(" %d", s);
    return k;
}

std::vector<int> ViewerApp::shownPlanes() const {
    std::vector<int> v;
    for (int s = 0; ref_ && s < std::min(ref_->planes, kMaxPlanes); ++s)
        if (planeOn_[s] || ref_->planes == 1) v.push_back(s);
    return v;
}

const std::vector<Frame>* ViewerApp::readyStack(int s) const {
    if (stackKey_.empty() || stackKey_ != stackWanted()) return nullptr;
    auto it = stack_.find(s);
    return it == stack_.end() || it->second.empty() ? nullptr : &it->second;
}

void ViewerApp::cancelStack() {
    if (!stackJob_) return;
    stackJob_->cancel = true;
    if (stackJob_->th.joinable()) stackJob_->th.join();
    stackJob_.reset();
}

void ViewerApp::maintainStack() {
    const std::string want = stackWanted();
    if (stackJob_ && stackJob_->done) {
        if (stackJob_->th.joinable()) stackJob_->th.join();
        if (!stackJob_->cancel) stack_ = std::move(stackJob_->out), stackKey_ = stackJob_->key, markFrameDirty();
        stackJob_.reset();
    }
    if (want.empty()) {
        cancelStack();
        if (!stack_.empty()) stack_.clear(), stackKey_.clear(), markFrameDirty();
        return;
    }
    if (want == stackKey_ || (stackJob_ && stackJob_->key == want)) return;
    cancelStack();
    auto j = std::make_unique<StackJob>();
    j->key = want;
    StackJob* jp = j.get();
    j->th = gui::jobThread("3D filters", [jp](const std::string&) { jp->out.clear(), jp->done = true; }, [this, jp, p = proc(), t = t_, planes = shownPlanes()] {
        motion::ThreadPool pool(0);
        for (int s : planes) {
            if (jp->cancel) break;
            jp->out[s] = processedStack(*ref_, mosaic_.get(), t, s, p, pool, jp->cancel);
        }
        jp->done = true;
    });
    stackJob_ = std::move(j);
}

void ViewerApp::processingControls() {
    const Recording& r = *ref_;
    if (mosaic_ && r.Z < 2) return;
    auto advanced=[&]{
        if(mosaic_)return;
        ImGui::SeparatorText("Advanced preprocess (beta)");
        if(r.joined())ImGui::TextWrapped("%s",gui::scanText("Joined scan values are resolved for each member. Preview a member and save session settings for Signal Extraction.","連結記録の走査補正は member ごとに解決します。member をプレビューし Signal Extraction 用の連結設定を保存します。"));
        if(ImGui::Button("Advanced preprocess (beta)",ImVec2(-1,0)))openExtraction(L"--preprocess");
        tip("Open the before/after preprocessing preview. Joined recordings have a member selector and save settings for the entire ordered session.",
            "前処理を比較・プレビューします。連結記録では member を選択し、順序を含めたセッション全体の設定を保存します。");
        if(!extractErr_.empty())ImGui::TextWrapped("%s",extractErr_.c_str());
    };
    if (!mosaic_) {
        if(!r.joined())scanControls();
        ImGui::SeparatorText("Registration");
        const bool alongZ = r.T == 1 && r.Z > 1;
        const char* howEn =
            alongZ ? "Aligns each Z slice sequentially to the previously corrected slice"
                   : "Aligns each frame to a per-Z reference built from the best-correlating subset of up to 400 evenly spaced frames (suite2p style; uses all frames if <= 50)";
        const char* howJa =
            alongZ ? "Z の段ごとに、補正した 1 つ前の段に合わせていく (連続して)"
                   : "フレームごとに、その Z の参照に合わせる。参照は記録全体から均等に選んだ (最大 400 枚) うち、互いに似たフレームから作る (suite2p と同じ。50 枚以下の記録は全部の平均)";
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Motion");
        tip(std::string(howEn) +
                ". Measured for all paths in the background (time-multiplex measures direct and delayed images separately and applies each to its channels).\n"
                "Shifts (rigid and optional non-rigid blocks) are saved to _cached\\<name>_motion.json and reused automatically.\n"
                "Toggle via Display 'Motion-corrected' (auto-enabled on completion; affects display, projections, and 3D) and Export 'Motion' (unused in tiling)",
            std::string(howJa) +
                "。全部のパスを裏で測る (time-multiplex は直進と delayed の像を別々に測り、それぞれの ch にかける)。\n"
                "ずれ (剛体と、非剛体ならブロックごと) だけを記録のフォルダの _cached\\<名前>_motion.json に残し、次に開いたときはそれを使う。\n"
                "見るのは Display の「揺れ補正済み」で (計算が終わると入る)。表示、投影、3D に効く。TIFF には Export の「揺れ補正」で (タイルの合成には使わない)");
        ImGui::SameLine(110 * scale_);
        int nr = motionNonrigid_ ? 1 : 0;
        ImGui::RadioButton("Rigid##mc", &nr, 0);
        tip("Align whole frames with a single global shift", "フレーム全体を 1 つのずれで合わせる");
        ImGui::SameLine();
        ImGui::RadioButton("Non-rigid##mc", &nr, 1);
        tip(fmt("Measure smooth per-block shifts across %s px blocks (block phase correlation)", blockChosen().blockPx().c_str()),
            fmt("%s 画素のブロックごとのずれを滑らかにつないで合わせる (ブロックごとの位相相関)", blockChosen().blockPx().c_str()));
        motionNonrigid_ = nr == 1;
        ImGui::AlignTextToFramePadding();
        ImGui::TextDisabled("%s", motionCompatible() ? (motionOn_ ? "Applied" : "Loaded") : "Shifts");
        ImGui::SameLine(110 * scale_);
        ImGui::BeginDisabled(motionJob_ != nullptr || scanJob_ != nullptr || alignJob_ != nullptr);
        if (ImGui::Button("Compute##mc")) startMotion();
        tip("Compute and save shifts for the current scan coordinates; raw and scan-corrected tables are separate.",
            "現在の走査座標で揺れを計測・保存する。生の表と走査補正付きの表は別ファイル。");
        gui::sameLineIfFits(ImGui::CalcTextSize("Load saved").x+2*ImGui::GetStyle().FramePadding.x);
        if (ImGui::Button("Load saved##mc") && loadMotion(true)) {
            motionOn_=true;
            afterProcChange();
        }
        tip("Show the saved shifts from Signal extraction or Compute without measuring again. Select the same scan correction first.",
            "Signal extraction または Compute で保存した揺れ補正を再計算せずに表示します。走査補正は同じものを選んでください。");
        ImGui::EndDisabled();
        if (motionNonrigid_) {  // as the acquisition software's 
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted("Block [px]");
            ImGui::SameLine(110 * scale_);
            ImGui::SetNextItemWidth(70 * scale_);
            static const int sizes[] = {32, 64, 128, 256};
            if (ImGui::BeginCombo("##mcblock", fmt("%d", motionBlock_).c_str())) {
                for (int s : sizes)
                    if (ImGui::Selectable(fmt("%d", s).c_str(), motionBlock_ == s)) motionBlock_ = s;
                ImGui::EndCombo();
            }
            tip("Side length of overlapping blocks (50% overlap). Smaller blocks track finer local deformation, but blocks with too little signal cannot be measured\n"
                "(unmeasurable blocks fall back to smoothing with neighboring block correlations, as in suite2p)",
                "ブロックの一辺。半分ずつ重ねて並べる。小さいほど細かい変形を追えるが、構造の少ないブロックは測れない\n"
                "(測れないブロックは、隣のブロックの相関とならして測る。suite2p と同じ)");
            {  // about square on the sample 
                const double ux = r.scaleKnown ? r.cfg.step[1] : 0, uy = r.scaleKnown ? r.cfg.step[2] : 0;
                int bw = motionBlock_, bh = motionBlock_;
                motion::blockShape(motionBlock_, ux, uy, bw, bh);
                ImGui::SameLine();
                ImGui::BeginDisabled(bw == bh);
                bool um = motionBlockUm_ && bw != bh;
                if (ImGui::Checkbox("Square##mcblock", &um)) motionBlockUm_ = um;
                ImGui::EndDisabled();
                const std::string nowEn =
                    ux > 0 && uy > 0 ? fmt("This recording (%.2f x %.2f µm/px): %d x %d px = %.0f x %.0f µm", ux, uy, um ? bw : motionBlock_,
                                           um ? bh : motionBlock_, (um ? bw : motionBlock_) * ux, (um ? bh : motionBlock_) * uy)
                                     : std::string("Pixel size is unknown for this recording");
                const std::string nowJa =
                    ux > 0 && uy > 0 ? fmt("この記録 (%.2f x %.2f µm/px): %d x %d px = %.0f x %.0f µm", ux, uy, um ? bw : motionBlock_,
                                           um ? bh : motionBlock_, (um ? bw : motionBlock_) * ux, (um ? bh : motionBlock_) * uy)
                                     : std::string("この記録は画素の大きさが分からない");
                tip("Make blocks roughly square in physical sample µm rather than pixels: shortens the coarser-pixel side by the pixel aspect ratio rounded to a power of two (down to 16 px).\n"
                    "Useful for line-decimated recordings (where y µm/px is much larger than x) so blocks are not elongated vertically with fewer rows.\n"
                    "Block [px] specifies the longer side; recompute after changing. Disabled when pixels are nearly square\n" + nowEn,
                    "ブロックを、画素の数ではなく実際の長さでほぼ正方形にする: 画素の大きいほうの軸の辺を、画素の比 (2 のべき乗に丸める) だけ短くする (16 px まで)。\n"
                    "行を間引いた記録 (y の画素が x の何倍もある) では、そのままだとブロックが縦に長く、行の数も少なくなる。\n"
                    "Block [px] は長いほうの辺。変えたら「計算」で測り直す。画素がほぼ正方形の記録では選べない\n" + nowJa);
            }
            // The blocks over the images (a preview, as the acquisition software's arrows).
            ImGui::SameLine();
            ImGui::Checkbox("Dots##mcblock", &blockPoints_);
            tip("Draw block centers on images. White: grid only (before computing at this size, projections, or unshifted frames);\n"
                "Yellow: measured on current frame; Gray: smoothed from neighbors",
                "各ブロックの中心を像の上に。白: 並びだけ (この大きさで「計算」する前、投影、ずれのないフレーム)、\n"
                "黄: 表示しているフレームで測れた、灰: 測れず、隣のブロックとならして測った");
            gui::sameLineIfFits(gui::checkboxWidth("Arrows##mcblock"));  // (on the next line where the panel is narrow: its label was cut off)
            ImGui::BeginDisabled(!measuredBlocks());
            ImGui::Checkbox("Arrows##mcblock", &blockArrows_);
            ImGui::EndDisabled();
            tip("Draw 5x-scaled residual block shift vectors relative to rigid shift from each block center\n"
                "(available after computing at this block size, when not viewing a projection)",
                "表示しているフレームの、各ブロックの剛体のずれからの残りのずれを 5 倍の矢印で (ブロックの中心から。\n"
                "この大きさで「計算」した後、投影でないとき)");
        }
        if (!alongZ) {  // how many times (motion seemed to be left)
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted("Passes");
            ImGui::SameLine(110 * scale_);
            ImGui::SetNextItemWidth(70 * scale_);
            if (ImGui::BeginCombo("##mcpasses", fmt("%d", motionPasses_).c_str())) {
                for (int k = 1; k <= 4; ++k)
                    if (ImGui::Selectable(fmt("%d", k).c_str(), motionPasses_ == k)) motionPasses_ = k;
                ImGui::EndCombo();
            }
            std::string lastEn, lastJa;  // what the passes found, when measured here
            if (motion_)
                for (const PlaneMotion& pm : motion_->planes) {
                    if (pm.passes.empty()) continue;
                    lastEn += "\n" + (rec_->planes > 1 ? rec_->planeName(pm.plane) : std::string("Shift")) + (pm.lane == 1 ? " delayed" : pm.lane == 0 ? " direct" : "") + ":";
                    lastJa += "\n" + (rec_->planes > 1 ? rec_->planeName(pm.plane) : std::string("ずれ")) + (pm.lane == 1 ? " delayed" : pm.lane == 0 ? " 直進" : "") + ":";
                    for (size_t k = 0; k < pm.passes.size(); ++k) {
                        lastEn += fmt("  pass %zu %.2f / %.2f px", k + 1, pm.passes[k].rigidPx, pm.passes[k].blockPx);
                        lastJa += fmt("  %zu 回目 %.2f / %.2f px", k + 1, pm.passes[k].rigidPx, pm.passes[k].blockPx);
                    }
                }
            tip("Number of motion correction passes. Pass 2+ rebuilds the reference from previously corrected frames and adds residual shifts.\n"
                "Runtime scales linearly with passes" +
                    (lastEn.empty() ? std::string() : "\n\nMean measured shift per pass (rigid / non-rigid residual after rigid; pass 2+ is residual):" + lastEn),
                "揺れ補正を何回かけるか。2 回目からは、それまでの補正をかけたフレームで参照を作り直し、残ったずれを測って足す。\n"
                "時間は回数倍" + (lastJa.empty() ? std::string() : "\n\n前の計算で測ったずれの平均 (剛体 / ブロックの剛体からの残り。2 回目からは残り):" + lastJa));
        }
        // How far the shifts are searched (changeable; always 40 / 6 px before).
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Max shift [px]");
        tip("Maximum shift search range. Frames moving farther cannot be measured accurately (typically left uncorrected or clamped at the boundary).\n"
            "Too wide a range risks false matches with distant structures. Recompute after changing",
            "ずれを探す範囲。これより大きく動いたフレームは正しく測れない (たいていは補正しない。範囲の端のずれで補正されることもある)。\n"
            "広げすぎると、離れた似た構造と取り違えやすくなる。変えたら「計算」で測り直す");
        ImGui::SameLine(110 * scale_);
        ImGui::SetNextItemWidth(70 * scale_);
        if (ImGui::InputInt("Rigid##mcmax", &motionMaxRigid_, 0, 0))
            motionMaxRigid_ = std::clamp(motionMaxRigid_, 1, MotionOptions::kMaxRigidLimit);
        {
            const double ux = r.cfg.step[1], uy = r.cfg.step[2];  // r: the recording (no tiles here)
            tip(fmt("Whole-frame rigid search range (±px, 1-%d, default 40)%s.\n"
                    "Capped at half the central region (up to 512 x 512) minus 2 (e.g., 254 for 512 x 512)",
                    MotionOptions::kMaxRigidLimit,
                    ux > 0 && uy > 0 ? fmt("; ±%.0f µm (x) / ±%.0f µm (y) for this recording", motionMaxRigid_ * ux, motionMaxRigid_ * uy).c_str() : ""),
                fmt("フレーム全体のずれを探す範囲 (±px、1〜%d、既定 40)%s。\n"
                    "像の中央 (最大 512 × 512) の半分 − 2 までしか探さない (512 × 512 なら 254)",
                    MotionOptions::kMaxRigidLimit,
                    ux > 0 && uy > 0 ? fmt("。この記録では ±%.0f µm (x) / ±%.0f µm (y)", motionMaxRigid_ * ux, motionMaxRigid_ * uy).c_str() : ""));
        }
        if (motionNonrigid_) {
            ImGui::SameLine();
            ImGui::SetNextItemWidth(70 * scale_);
            if (ImGui::InputInt("Block##mcmax", &motionMaxBlock_, 0, 0))
                motionMaxBlock_ = std::clamp(motionMaxBlock_, 1, MotionOptions::kMaxBlockLimit);
            const int cap = std::max(1, (blockChosen().blockH > 0 ? std::min(blockChosen().block, blockChosen().blockH) : motionBlock_) / 2 - 2);
            tip(fmt("Per-block residual search range relative to rigid shift (±px, 1-%d, default 6).\n"
                    "Capped at half the shorter block side minus 2 (%d for current %s px blocks)",
                    MotionOptions::kMaxBlockLimit, cap, blockChosen().blockPx().c_str()),
                fmt("各ブロックの、剛体のずれからの残りを探す範囲 (±px、1〜%d、既定 6)。\n"
                    "ブロックの短いほうの辺の半分 − 2 までしか探さない (今の %s px なら %d)",
                    MotionOptions::kMaxBlockLimit, blockChosen().blockPx().c_str(), cap));
        }
        if (motionJob_) {
            const float f = motionJob_->total ? float(motionJob_->progress) / float(motionJob_->total) : 0.f;
            // (nothing counted yet, as while the reference image is made from frames spread over the recording, slow from a
            // file server: a bar that moves, not one standing at 0; . The same for the other bars here.)
            ImGui::ProgressBar(f > 0 ? f : -float(ImGui::GetTime()), ImVec2(-80 * scale_, 0), f > 0 ? "Measuring motion" : "Measuring motion: reference image");
            ImGui::SameLine();
            if (ImGui::Button("Cancel##mc")) motionJob_->cancel = true;
        } else if (!motionErr_.empty()) {
            ImGui::PushStyleColor(ImGuiCol_Text,kWarn);
            ImGui::TextWrapped("%s",motionErr_.c_str());
            ImGui::PopStyleColor();
        }
    }
    if (alignable()) alignControls();
    if (r.Z < 2) {advanced();return;}
    // 3D filters on the steps: x and y in pixels, z in steps.
    ImGui::Checkbox("Median", &medianOn_);
    tip("3D median filter window x, y [px], z [steps] (odd values; 1 disables filtering along that axis).\n"
        "Applies to display, Z projections, and 3D. Use Export 'Median' for TIFF export with these window sizes",
        "3D の中央値フィルタ。窓の大きさ x、y [px]、z [段] (奇数、1 = その向きにはかけない)。\n"
        "チェックは表示、Z の投影、3D に。TIFF には Export の「Median」で (窓はここの値)");
    ImGui::SameLine(110 * scale_);
    ImGui::SetNextItemWidth(-1);
    if (ImGui::InputInt3("##median", medSize_))
        for (int& v : medSize_) v = std::clamp(v | 1, 1, 15);
    tip("x, y [px], z [steps]", "x、y [px]、z [段]");
    ImGui::Checkbox("Gaussian", &gaussOn_);
    tip("3D Gaussian filter sigma x, y [px], z [steps] (0 disables filtering along that axis; truncated at +/- 3 sigma).\n"
        "Applies to display, Z projections, and 3D. Use Export 'Gaussian' for TIFF export with these sigmas",
        "3D のガウスフィルタ。σ x、y [px]、z [段] (0 = その向きにはかけない。±3σ まで)。\n"
        "チェックは表示、Z の投影、3D に。TIFF には Export の「Gaussian」で (σ はここの値)");
    ImGui::SameLine(110 * scale_);
    ImGui::SetNextItemWidth(-1);
    if (ImGui::InputFloat3("##gauss", sigma_, "%.1f"))
        for (float& v : sigma_) v = std::clamp(v, 0.f, 10.f);
    tip("sigma x, y [px], z [steps]", "σ x、y [px]、z [段]");
    if (stackJob_) ImGui::TextDisabled("Filtering");
    advanced();
}
}  // namespace viewer
