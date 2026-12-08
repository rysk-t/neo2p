// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// ViewerApp (viewer_app.h): "Export TIFF", the movie and the projections.
#include "viewer_app.h"

namespace viewer {

void ViewerApp::cancelExport() {
    if (!export_) return;
    export_->cancel = true;
    if (export_->th.joinable()) export_->th.join();
    export_.reset();
}

std::vector<int> ViewerApp::exportItems() const {
    std::vector<int> v;
    if (exportFrames_) v.push_back(0);
    if (projForExport()) {
        if (exportMean_) v.push_back(1);
        if (exportStd_) v.push_back(3);
        if (exportMax_) v.push_back(2);
    }
    return v;
}

ExportOptions ViewerApp::exportOptions(int mode) const {
    ExportOptions o;
    const Recording& r = *ref_;
    for (int s = 0; s < std::min(r.planes, kMaxPlanes); ++s)
        if (exportPlane_[s] || r.planes == 1) o.planes.push_back(s);
    o.proc.scan=shownScan();
    if (exportMotion_ && motionForExport()) o.proc.motion = motion_;
    if (exportAlign_ && alignCompatible() && alignable()) o.align = align_;
    if (mode && projForExport()) {
        o.projMode = mode, o.projOverZ = exportOverZ();
        for (int m : exportItems())
            if (m) o.projBatch.push_back(m);
    }
    if (filtersForExport() && (!o.projMode || o.projOverZ)) {
        o.proc.median = exportMedian_, o.proc.gauss = exportGauss_;
        for (int a = 0; a < 3; ++a) o.proc.size[a] = medSize_[a], o.proc.sigma[a] = sigma_[a];
    }
    o.subtractOffset = exportOffset_;
    if (exportPxMin_ && pxMinUsable()) o.pixelMin = pxMin_;  // (null while being measured: Export TIFF waits)
    o.aspect = exportInterp_;
    return o;
}

fs::path ViewerApp::itemPath(const fs::path& chosen, int mode, size_t items) {
    if (items == 1 || !mode) return chosen;
    fs::path p = chosen;
    p.replace_extension();
    p += fs::u8path(std::string("_") + projName(mode) + ".tif");
    return p;
}

void ViewerApp::startExport() {
    if (!ref_ || export_) return;
    const Recording& r = *ref_;
    const std::vector<int> items = exportItems();
    const ExportOptions o = exportOptions(items.size() == 1 ? items[0] : 0);
    if (o.planes.empty() || items.empty()) return;
    std::wstring name = mosaic_ ? fs::u8path(entries_[size_t(entry_)].name + "_tiles").wstring()
                                : fs::path(r.fileName()).stem().wstring();
    name += o.suffix(r);
    wchar_t file[MAX_PATH] = L"";
    wcsncpy(file, (name + L".tif").c_str(), MAX_PATH - 1);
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
    auto e = std::make_unique<Export>();
    std::vector<std::pair<ExportOptions, fs::path>> jobs;
    // The projections ticked (Mean / Std / Max, each its own file) made together in one pass over the frames.
    const auto share = std::make_shared<ProjectionShare>();
    for (int m : items) {
        jobs.emplace_back(exportOptions(m), itemPath(fs::path(file), m, items.size()));
        if (jobs.back().first.projBatch.size() > 1) jobs.back().first.projShare = share;
        e->total += exportWork(*ref_, mosaic_.get(), jobs.back().first);
        e->what += (e->what.empty() ? "" : "\n") + u8(jobs.back().second.filename()) + ": " + jobs.back().first.describe(r);
    }
    e->path = jobs.front().second;  // the first (the frames when ticked: its missing frames' list)
    exportNote_.clear();
    Export* ep = e.get();
    e->th = gui::jobThread("TIFF export", [ep](const std::string& e) { ep->err = e, ep->done = true; }, [this, ep, jobs] {
        for (const auto& [x, path] : jobs) {
            if (ep->cancel || !ep->err.empty()) break;
            exportTiff(*ref_, mosaic_.get(), x, path, ep->cancel, ep->prog, ep->err);
        }
        ep->done = true;
    });
    export_ = std::move(e);
}

void ViewerApp::cancelMovie() {
    if (!movieJob_) return;
    movieJob_->cancel = true;
    if (movieJob_->th.joinable()) movieJob_->th.join();
    movieJob_.reset();
}

MovieOptions ViewerApp::movieOptions() const {
    MovieOptions m;
    const Recording& r = *rec_;
    const ExportOptions x = exportOptions();
    m.planes = x.planes, m.motion = x.proc.motion, m.align = x.align, m.scan=x.proc.scan;
    m.format = movieFormat_, m.gap = movieGap_, m.average = movieAverage_, m.fps = movieFps_, m.aspect = x.aspect;
    const int C = std::min(r.adCh, kMaxChannels);
    m.views.assign(views_, views_ + C);
    m.shown.clear();
    if (split_)
        for (int c = 0; c < C; ++c)
            if (views_[c].on) m.shown.push_back(c);
    if (m.shown.empty()) m.shown.push_back(-1);
    if (perPlaneOn())  // Display > Per plane: each plane's own ranges
        for (int s = 0; s < r.planes; ++s) {
            m.ranges.emplace_back();
            for (int c = 0; c < C; ++c) {
                int lo = 0, hi = 0;
                rangeOf(s, c, lo, hi);
                m.ranges.back().emplace_back(lo, hi);
            }
        }
    if (pxMinShown() && pxMin_) m.pixelMin = pxMin_;  // per pixel: the frames less it, the ranges as they are
    else if (subMin_)
        for (int s = 0; s < r.planes; ++s) {
            m.shift.emplace_back();
            for (int c = 0; c < C; ++c) m.shift.back().push_back(minShift(s, c));
        }
    m.vopt = vopt_;
    m.outH = std::clamp(int(std::lround(r.H * (stepX() > 0 && stepY() > 0 ? stepY() / stepX() : 1.0))), 1, 8192);
    return m;
}

void ViewerApp::startMovie() {
    if (!rec_ || movieJob_) return;
    const MovieOptions m = movieOptions();
    if (m.planes.empty()) return;
    const bool avi = m.format == MovieOptions::kAvi;
    std::wstring name = fs::path(rec_->fileName()).stem().wstring() + L"_movie" + (m.scan?L"_scan":L"") + (m.motion ? L"_mc" : L"") + (avi ? L".avi" : L".tif");
    wchar_t file[MAX_PATH] = L"";
    wcsncpy(file, name.c_str(), MAX_PATH - 1);
    OPENFILENAMEW ofn = {};
    ofn.lStructSize = sizeof(ofn);
    ofn.lpstrFilter = avi ? L"AVI (*.avi)\0*.avi\0" : L"TIFF (*.tif)\0*.tif\0";
    ofn.lpstrFile = file;
    ofn.nMaxFile = MAX_PATH;
    ofn.lpstrDefExt = avi ? L"avi" : L"tif";
    const std::wstring init = folder_.wstring();
    if (!folder_.empty()) ofn.lpstrInitialDir = init.c_str();
    ofn.Flags = OFN_OVERWRITEPROMPT | OFN_NOCHANGEDIR;
    if (!GetSaveFileNameW(&ofn)) return;
    auto j = std::make_unique<MovieJob>();
    j->path = file;
    const bool alongT = rec_->T > 1;
    j->total = alongT ? rec_->T : rec_->Z;
    const int fixed = alongT ? z_ : t_;
    const Recording* r = rec_.get();
    MovieJob* jp = j.get();
    movieNote_.clear();
    j->th = gui::jobThread("Movie export", [jp](const std::string& e) { jp->err = e, jp->done = true; }, [jp, r, alongT, fixed, m] {
        writeMovie(*r, alongT, fixed, m, jp->path, jp->cancel, jp->progress, jp->err);
        jp->done = true;
    });
    movieJob_ = std::move(j);
}

void ViewerApp::pollMovie() {
    if (!movieJob_ || !movieJob_->done) return;
    if (movieJob_->th.joinable()) movieJob_->th.join();
    if (movieJob_->err.empty()) movieNote_ = "Saved", moviePath_ = movieJob_->path;
    else setError("Movie: " + movieJob_->err);
    movieJob_.reset();
}

void ViewerApp::pollExport() {
    if (!export_ || !export_->done) return;
    if (export_->th.joinable()) export_->th.join();
    if (export_->err.empty()) {
        fs::path list = export_->path;
        list.replace_extension();
        list += L"_missing.csv";
        exportNote_ = export_->prog.missing ? fmt("Saved (%d missing frames zeroed)", export_->prog.missing) : "Saved";
        exportWhat_ = export_->what +
                      (export_->prog.missing ? "\nMissing frames list: " + u8(list) + " (t, z, path are 0-based)" : "");
    }
    else setError("TIFF: " + export_->err);
    exportPath_ = export_->path;
    export_.reset();
}

std::vector<const Recording*> ViewerApp::sources() const {
    std::vector<const Recording*> v;
    if (mosaic_)
        for (const auto& t : mosaic_->tiles) v.push_back(t.get());
    else if (rec_)
        v.push_back(rec_.get());
    return v;
}

void ViewerApp::cancelProjection() {
    if (job_) {
        job_->cancel = true;
        if (job_->th.joinable()) job_->th.join();
        job_.reset();
    }
}

void ViewerApp::startProjection() {
    cancelProjection();
    projReady_ = false;
    if (!ref_ || !proj_) return;
    auto j = std::make_unique<Projection>();
    const std::vector<const Recording*> src = sources();
    const bool overT = projAxis_ == 0;
    const int t = t_, z = z_, mode = proj_, maxFrames = std::max(0, projMaxFrames_);
    for (const Recording* r : src) j->total += projFrames(*r, overT, maxFrames);
    Projection* jp = j.get();
    const std::shared_ptr<const MotionTable> m = mosaic_ ? nullptr : proc().motion;
    const auto sc=shownScan();
    const std::string ms = motionStamp_;
    j->corrected = m != nullptr || sc != nullptr;
    j->th = gui::jobThread("Projection", [jp](const std::string&) { jp->out.clear(), jp->done = true; }, [jp, src, overT, t, z, mode, m, ms, maxFrames,sc] {
        for (const Recording* r : src) {
            if (jp->cancel) break;
            // From _cached when made before , else computed and kept there.
            jp->out.push_back(std::move(cachedProjections(*r, overT, overT ? z : t, {mode}, m.get(), ms, &jp->cancel, &jp->progress, nullptr, maxFrames,sc.get())[0]));
            jp->before += projFrames(*r, overT, maxFrames);
            jp->progress = 0;
        }
        jp->done = true;
    });
    job_ = std::move(j);
}

void ViewerApp::pollProjection() {
    if (job_ && job_->done) {
        if (job_->th.joinable()) job_->th.join();
        projOuts_ = std::move(job_->out);
        projCorrected_ = job_->corrected;
        job_.reset();
        projReady_ = true;
        markFrameDirty();
    }
}

bool ViewerApp::planeFrame(int s, Frame& f, bool pxMin) const {
    const auto sc=shownScan(); const auto al=shownAlign();
    if (sc && !readyStack(s)) {
        if (proj_ && projReady_ && !projOuts_.empty()) return sc->projectionFrame(*rec_,s,projOuts_[0],proj_,f,al.get());
        if (dispAvg_<=1 || rec_->T<=1) {
            const bool sub=pxMin && pxMinInRaw(s);
            return sc->frame(*rec_,t_,z_,s,f,proc().motion.get(),al.get(),sub?pxMin_.get():nullptr);
        }
    }
    if (!planeFrameRaw(s, f, pxMin)) return false;
    Frame g;
    if (al && applyViewAlign(*al,s, f, g, uiPool_,int16_t(std::clamp(rec_->cfg.adZero,-32768.,32767.)))) f = std::move(g);
    return true;
}

bool ViewerApp::pxMinInRaw(int s) const {
    return pxMinShown() && pxMin_ && !(proj_ && projReady_ && !projOuts_.empty()) && !readyStack(s);
}

bool ViewerApp::planeFrameRaw(int s, Frame& f, bool pxMin) const {
    const bool p = proj_ && projReady_ && !projOuts_.empty();
    if (const std::vector<Frame>* st = readyStack(s)) {  // filtered (2026-10-23)
        if (!p && z_ < int(st->size())) return f = (*st)[size_t(z_)], true;
        if (p && projAxis_ == 1) return project(*st, proj_, f), f.width > 0;
    }
    if (!p && !mosaic_) {
        const ViewProc v = proc();
        // Subtract min per pixel: each frame less it before its motion correction, where it was measured
        const bool sub = pxMin && pxMinInRaw(s);
        if (dispAvg_ > 1 && rec_->T > 1) return averagedFrame(s, v.motion.get(), f, sub);
        if (v.scan) return v.scan->frame(*rec_,t_,z_,s,f,v.motion.get(),nullptr,sub?pxMin_.get():nullptr,true,&uiPool_);
        Frame g;
        if (viewer::planeFrame(*rec_, t_, z_, s, nullptr, f)) {
            if (sub) subtractPixelMin(*rec_, *pxMin_, s, f, true);
            if (v.motion && v.motion->apply(s, t_, z_, f, g, uiPool_)) f = std::move(g);
            return true;
        }
        return false;
    }
    if (mosaic_) return mosaic_->frame(t_, z_, s, p ? &projOuts_ : nullptr, f);
    if (p) if (const auto sc=shownScan()) return sc->projectionFrame(*rec_,s,projOuts_[0],proj_,f);
    return viewer::planeFrame(*rec_, t_, z_, s, p ? &projOuts_[0] : nullptr, f);
}

bool ViewerApp::averagedFrame(int s, const MotionTable* m, Frame& f, bool pxMin) const {
    const auto sc=shownScan();
    const std::string key = fmt("%p %d %p %p", (const void*)rec_.get(), z_, (const void*)m, (const void*)pxMin_.get())+(sc?" scan "+sc->id():"");
    if (key != avgKey_) avgFrames_.clear(), avgAcc_.clear(), avgKey_ = key;
    // The frames with the per-pixel minimum off (the display) and without (the ratio) kept apart: slot s * 2 + pxMin
    // (a review: one key for both threw the other's away at every drawing).
    const int slot = s * 2 + (pxMin ? 1 : 0);
    const int from = std::max(0, t_ - dispAvg_ + 1);
    auto loadSlotFrame = [&](int t) {
        auto it = avgFrames_.find({slot, t});
        if (it == avgFrames_.end()) {
            Frame a, g;
            if (sc) {
                if (!sc->frame(*rec_,t,z_,s,a,m,nullptr,pxMin?pxMin_.get():nullptr)) a=Frame{};
            } else if (!viewer::planeFrame(*rec_, t, z_, s, nullptr, a)) {
                a = Frame{};  // not there (width 0)
            } else {
                if (pxMin) subtractPixelMin(*rec_, *pxMin_, s, a, true);  // before the correction, where it was measured
                if (m && m->apply(s, t, z_, a, g, uiPool_)) a = std::move(g);
            }
            it = avgFrames_.emplace(std::make_pair(slot, t), std::move(a)).first;
        }
        return it;
    };
    const Frame* firstValid = nullptr;
    for (int t = from; t <= t_; ++t) {
        const Frame& a = loadSlotFrame(t)->second;
        if (a.width > 0 && !firstValid) firstValid = &a;
    }
    if (!firstValid) {
        for (auto it = avgFrames_.begin(); it != avgFrames_.end();)
            it = it->first.first == slot && (it->first.second < from || it->first.second > t_) ? avgFrames_.erase(it) : std::next(it);
        avgAcc_.erase(slot);
        return false;
    }
    const size_t nPx = firstValid->pixels.size();
    AvgAcc& acc = avgAcc_[slot];
    const int ovA = std::max(acc.from, from), ovB = std::min(acc.to, t_);
    bool delta = acc.to >= acc.from && ovA <= ovB && acc.count > 0 && acc.sum.size() == nPx && (ovB - ovA + 1) * 2 >= (t_ - from + 1);
    for (int t = from; t <= t_ && delta; ++t) {
        if (t >= acc.from && t <= acc.to) continue;
        const Frame& a = avgFrames_.find({slot, t})->second;
        if (a.width > 0 && a.pixels.size() != nPx) delta = false;
    }
    if (delta) {
        for (int t = acc.from; t <= acc.to; ++t) {
            if (t >= from && t <= t_) continue;
            const auto it = avgFrames_.find({slot, t});
            if (it == avgFrames_.end()) continue;
            const Frame& a = it->second;
            if (a.width <= 0 || a.pixels.size() != nPx) continue;
            acc.accumulate(a, -1);
        }
        for (int t = from; t <= t_; ++t) {
            if (t >= acc.from && t <= acc.to) continue;
            const Frame& a = avgFrames_.find({slot, t})->second;
            if (a.width <= 0 || a.pixels.size() != nPx) continue;
            acc.accumulate(a, 1);
        }
        if (acc.count <= 0) delta = false;
    }
    if (!delta) {
        acc.reset(nPx);
        for (int t = from; t <= t_; ++t) {
            const Frame& a = avgFrames_.find({slot, t})->second;
            if (a.width <= 0 || a.pixels.size() != nPx) continue;
            acc.accumulate(a, 1);
        }
    }
    acc.from = from, acc.to = t_;
    for (auto it = avgFrames_.begin(); it != avgFrames_.end();)
        it = it->first.first == slot && (it->first.second < from || it->first.second > t_) ? avgFrames_.erase(it) : std::next(it);
    if (acc.count <= 0) return false;
    f.width = firstValid->width;
    f.height = firstValid->height;
    f.channels = firstValid->channels;
    f.gaps = firstValid->gaps;
    f.index = firstValid->index;
    f.volume = firstValid->volume;
    f.volumePlane = firstValid->volumePlane;
    f.path = firstValid->path;
    f.beam = firstValid->beam;
    f.planeOffsetUm = firstValid->planeOffsetUm;
    f.qpcStart = firstValid->qpcStart;
    f.qpcEnd = firstValid->qpcEnd;
    f.stackStep = firstValid->stackStep;
    f.stepVolume = firstValid->stepVolume;
    f.stage = firstValid->stage;
    f.phaseNs = firstValid->phaseNs;
    acc.write(f);
    return true;
}
}  // namespace viewer
