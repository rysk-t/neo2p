// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// ViewerApp (viewer_app.h): the image on the right.
#include "viewer_app.h"

namespace viewer {

ImVec2 ViewerApp::toScreen(float x, float y, ImVec2 p0, float w, float h, int W, int H) const {
    const float a = x / float(W), b = y / float(H);
    float u = a, v = b;  // the place in the tile, 0 .. 1
    switch (rot_ & 3) {
    case 1: u = 1 - b, v = a; break;  // 90 clockwise: the image's top left to the tile's top right
    case 2: u = 1 - a, v = 1 - b; break;
    case 3: u = b, v = 1 - a; break;
    }
    return ImVec2(p0.x + u * w, p0.y + v * h);
}

void ViewerApp::fromScreen(ImVec2 m, ImVec2 p0, float w, float h, int W, int H, float& x, float& y) const {
    const float u = (m.x - p0.x) / w, v = (m.y - p0.y) / h;
    float a = u, b = v;
    switch (rot_ & 3) {
    case 1: a = v, b = 1 - u; break;
    case 2: a = 1 - u, b = 1 - v; break;
    case 3: a = 1 - v, b = u; break;
    }
    x = a * float(W), y = b * float(H);
}

ImVec2 ViewerApp::screenAxes(float rx, float ry, float w, float h, int W, int H) const {
    return (rot_ & 1) ? ImVec2(ry * w / float(H), rx * h / float(W)) : ImVec2(rx * w / float(W), ry * h / float(H));
}

void ViewerApp::imagePanel() {
    if (!ref_) return;
    const Recording& r = *ref_;
    const int VW = viewW(), VH = viewH();
    std::vector<int> planes;
    for (int s = 0; s < std::min(r.planes, kMaxPlanes); ++s)
        if (planeOn_[s] || r.planes == 1) planes.push_back(s);
    const int C = std::min(r.adCh, kMaxChannels);
    std::vector<int> shown;  // per plane: -1 = merged
    const bool ov = overlayShown();
    if (!split_ || ov) shown.push_back(-1);
    else
        for (int c = 0; c < C; ++c)
            if (views_[c].on) shown.push_back(c);
    if (planes.empty() || shown.empty()) {
        ImGui::TextDisabled("No path or ch to show");
        return;
    }
    // The ratio (ratioShown): one more tile after the paths' (index RT).
    const bool ratio = ratioShown();
    const int n = int(shown.size()), P = int(planes.size()), RT = n * P, T = RT + (ratio ? 1 : 0);
    // Room for the ROIs' traces on the right when there are ROIs (not on tilings).
    const ImVec2 full = ImGui::GetContentRegionAvail(), origin = ImGui::GetCursorScreenPos();
    const float plotW = rois_.empty() || !rec_ ? 0.f : std::max(300 * scale_, full.x * 0.32f);  // the ROIs' traces
    const ImVec2 avail(full.x - (plotW > 0 ? plotW + 8 * scale_ : 0.f), full.y);
    const float gap = 6 * scale_, readoutH = 2 * ImGui::GetTextLineHeightWithSpacing();
    // h / w on screen; turned a quarter (Rotate 90, 270), the image's height across
    const double unturned = (stepX() > 0 && stepY() > 0 ? stepY() / stepX() : 1.0) * VH / VW;
    const bool across = rot_ & 1;
    const double aspect = across ? 1.0 / unturned : unturned;
    float w = 16, h = 16;
    int cols = T;
    for (int k = 1; k <= T; ++k) {
        const int rows = (T + k - 1) / k;
        float tw = (avail.x - gap * float(k - 1)) / float(k), th = float(tw * aspect);
        const float maxH = (avail.y - readoutH - gap * float(rows - 1)) / float(rows);
        if (th > maxH) th = std::max(16.f, maxH), tw = float(th / aspect);
        if (tw * th > w * h * 1.0001f || (tw * th >= w * h * 0.9999f && k == n)) w = tw, h = th, cols = k;
    }
    if (zoom_ > 0) {  // a fixed size: zoom x the image's x pixels (a mosaic's at full size) on screen, scrolled
        const double xs = VW * (mosaic_ ? mosaic_->decim : 1) * zoom_;  // the image's width on screen
        w = float(across ? xs * unturned : xs), h = float(w * aspect);
        cols = std::clamp(int((avail.x + gap) / (w + gap)), 1, T);
    }
    // The rows view::prepare makes: the image's height on screen (turned a quarter: across, the tile's width).
    // When magnifying (outH > VH) and x/y interpolation modes match, upload at native height VH and let the GPU sampler scale.
    const int outH = std::clamp(int(std::lround(across ? w : h)), 1, 4096);
    const int prepH = (outH > VH && vopt_.xRaw == vopt_.yRaw) ? VH : outH;
    const bool stdShown = proj_ == 3 && projReady_ && !projOuts_.empty();
    const bool pxMin = pxMinShown() && pxMin_ && !stdShown;
    const bool needFrames = frameDirty_ || frames_.size() != size_t(P) || shownPlanes_ != planes || framesPxMin_ != pxMin;
    const bool needRatio = ratio && (needFrames || ratioDirty_ || ratioFrame_.width <= 0);
    const bool needDisplay = displayDirty_ || needFrames || needRatio || prepH != texRows_ || T != texCount_;
    if (needDisplay) {
        if (needFrames) {
            frames_.resize(size_t(P));
            // Subtract min per pixel: F - Fmin (0 V the AD zero). The recording's frames have it before their motion correction
            // (planeFrameRaw); a projection or a filtered stack here, after. Not on a Std (no AD zero in it), as the export.
            for (int i = 0; i < P; ++i) {
                planeFrame(planes[size_t(i)], frames_[size_t(i)]);
                if (pxMin && !pxMinInRaw(planes[size_t(i)])) subtractPixelMin(*rec_, *pxMin_, planes[size_t(i)], frames_[size_t(i)], true);
            }
            shownPlanes_ = planes;
            framesPxMin_ = pxMin;
            frameDirty_ = false;
        }
        if (autoOnce_ && !frames_.empty() && perPlaneOn()) {  // Per plane: each plane shown from its own image
            for (size_t k = 0; k < frames_.size() && k < planes.size(); ++k) {
                const int s = planes[k];
                if (s < 0 || s >= int(planeRanges_.size()) || frames_[k].width <= 0) continue;
                for (int c = 0; c < C && c < frames_[k].channels; ++c) {
                    ChannelView v = views_[c];
                    autoRange(frames_[k], c, v, 5, 99.98);
                    const int d = subMin_ && !(pxMinShown() && pxMin_) ? minShift(s, c) : 0;  // kept relative to the minimum
                    planeRanges_[size_t(s)][size_t(c)] = {v.lo - d, v.hi - d};
                }
            }
            autoOnce_ = false;
        }
        if (autoOnce_ && !frames_.empty()) {
            for (int c = 0; c < C; ++c) {
                // Over every plane shown (the first alone left the brighter planes saturated), 5 .. 99.98 % (99.8 saturated
                // too many pixels: ): the lowest low and the highest high.
                autoRange(frames_[0], c, views_[c], 5, 99.98);
                for (size_t k = 1; k < frames_.size() && k < planes.size(); ++k) {
                    if (frames_[k].channels <= c || frames_[k].width <= 0) continue;
                    ChannelView v = views_[c];
                    autoRange(frames_[k], c, v, 5, 99.98);
                    views_[c].lo = std::min(views_[c].lo, v.lo), views_[c].hi = std::max(views_[c].hi, v.hi);
                }
                const int d = subMin_ && !(pxMinShown() && pxMin_) ? minShift(planes[0], c) : 0;  // kept relative to the minimum
                views_[c].lo -= d, views_[c].hi -= d;
            }
            autoOnce_ = false;
        }
        for (int c = 0; c < C; ++c) {
            uint8_t rgb[3] = {255, 255, 255};
            lutColour(lutColourName(c), rgb);
            views_[c].r = rgb[0], views_[c].g = rgb[1], views_[c].b = rgb[2];
            views_[c].cmap = uint8_t(colormapId(lutColourName(c)));
            views_[c].sat = showSat_;
            saturationColour(views_[c]);
        }
        auto uploadPrepared = [&](const Frame& sf, gui::Texture& tex, bool saveThumb) {
            const int th = tile_.height;
            const int targetH = (outH > th && vopt_.xRaw == vopt_.yRaw) ? th : outH;
            const bool needGapMark = vopt_.xRaw && !sf.gaps.empty();
            if (targetH == th && !needGapMark && tile_.rgba.size() >= size_t(tile_.width) * size_t(th)) {
                if (saveThumb) saveThumbImage(tile_.rgba, tile_.width, th, unturned);
                tex.upload(tile_.rgba, tile_.width, th);
            } else {
                view::prepare(sf, tile_, targetH, vopt_, rows_);
                if (saveThumb) saveThumbImage(rows_, tile_.width, targetH, unturned);
                if (rows_.size() >= size_t(tile_.width) * size_t(targetH)) tex.upload(rows_, tile_.width, targetH);
            }
        };
        for (int i = 0; i < P; ++i)
            for (int k = 0; k < n; ++k) {
                Frame of;
                if (ov && overlayFrame(planes[size_t(i)], of)) {  // the reference day red, this day cyan (2026-10-26)
                    std::vector<ChannelView> v(2);
                    v[0].lo = v[1].lo = 0, v[0].hi = v[1].hi = 10000;
                    v[0].r = 255, v[0].g = 0, v[0].b = 0;
                    v[1].r = 0, v[1].g = 255, v[1].b = 255;
                    renderTile(of, v, 1, tile_);
                    uploadPrepared(of, texs_[size_t(i * n + k)], false);
                    continue;
                }
                std::vector<ChannelView> v(views_, views_ + C);
                for (int c = 0; c < C; ++c) rangeOf(planes[size_t(i)], c, v[size_t(c)].lo, v[size_t(c)].hi);
                if (shown[size_t(k)] >= 0)
                    for (int c = 0; c < C; ++c) v[size_t(c)].on = c == shown[size_t(k)];
                if (subMin_ && !(pxMinShown() && pxMin_))  // shown only: this path's ranges moved by the recording's minimum (per pixel: the frames, once measured)
                    for (int c = 0; c < C; ++c) {
                        const int d = minShift(planes[size_t(i)], c);
                        v[size_t(c)].lo += d, v[size_t(c)].hi += d;
                    }
                renderTile(frames_[size_t(i)], v, 1, tile_);
                uploadPrepared(frames_[size_t(i)], texs_[size_t(i * n + k)], i == 0 && k == 0);
            }
        if (ratio) {  // its planes' frames as shown (those of paths not shown made here)
            if (needRatio) {
                Frame num, den;
                const auto frameOf = [&](int s, Frame& own) -> const Frame& {
                    for (int i = 0; i < P && !pxMin; ++i)  // (per-pixel min subtracted from those: the ratio is of the values)
                        if (planes[size_t(i)] == s) return frames_[size_t(i)];
                    planeFrame(s, own, false);  // of the values: no per-pixel minimum off
                    return own;
                };
                // Display's Average on the recording's frames: each frame's own ratio, then their mean (the ratio is per pixel;
                // a review: the averaged frames' ratio was not what R0 is the mean of). The window's frames are those
                // averagedFrame keeps (made by planeFrame), aligned as shown.
                std::vector<std::pair<const Frame*, const Frame*>> pairs;
                std::vector<Frame> held;
                const bool window = dispAvg_ > 1 && rec_->T > 1 && !ratioOnProjection() && !readyStack(ratioNum_) && !readyStack(ratioDen_);
                if (window) {
                    planeFrame(ratioNum_, num, false), planeFrame(ratioDen_, den, false);  // the window's frames into avgFrames_
                    const auto al = shownAlign();
                    const int from = std::max(0, t_ - dispAvg_ + 1);
                    held.reserve(size_t(2 * (t_ - from + 1)));
                    for (int t = from; t <= t_; ++t) {
                        const auto a = avgFrames_.find({ratioNum_ * 2, t}), b = avgFrames_.find({ratioDen_ * 2, t});
                        if (a == avgFrames_.end() || b == avgFrames_.end() || a->second.width <= 0 || b->second.width <= 0) continue;
                        held.push_back(a->second), held.push_back(b->second);
                        Frame g;
                        if (al && al->apply(ratioNum_, held[held.size() - 2], g, uiPool_)) held[held.size() - 2] = std::move(g);
                        if (al && al->apply(ratioDen_, held.back(), g, uiPool_)) held.back() = std::move(g);
                    }
                    for (size_t k = 0; k + 1 < held.size(); k += 2) pairs.push_back({&held[k], &held[k + 1]});
                } else {
                    pairs.push_back({&frameOf(ratioNum_, num), &frameOf(ratioDen_, den)});
                }
                makeRatio(pairs, ratioFrame_);
                ratioDirty_ = false;
            }
            const bool delta = ratioDelta();
            const double scale = ratioScale();
            if (ratioAuto_ && (!(delta || ratioSame()) || r0Ready())) {  // the range from this image: its 2 - 98 percentiles
                std::vector<int16_t> s;
                const size_t px = ratioFrame_.pixels.size(), step = std::max<size_t>(1, px / 200000);
                for (size_t k = 0; k < px; k += step)
                    if (ratioFrame_.isValidIdx(k)) s.push_back(ratioFrame_.pixels[k]);
                if (s.size() >= 16) {
                    std::sort(s.begin(), s.end());
                    const float lo = float(s[s.size() * 2 / 100] / scale), hi = float(s[s.size() * 98 / 100] / scale);
                    if (delta) deltaLo_ = 100 * lo, deltaHi_ = std::max(deltaLo_ + 0.01f, 100 * hi);  // [%]
                    else ratioLo_ = lo, ratioHi_ = std::max(ratioLo_ + 0.001f, hi);
                }
                ratioAuto_ = false;
            }
            ChannelView v;
            const double lo = delta ? deltaLo_ / 100.0 : ratioLo_, hi = delta ? deltaHi_ / 100.0 : ratioHi_;
            v.lo = int(std::lround(lo * scale)), v.hi = std::max(v.lo + 1, int(std::lround(hi * scale)));
            const char* lut = kRatioCmaps[std::clamp(ratioCmap_, 0, int(std::size(kRatioCmaps)) - 1)];
            v.cmap = uint8_t(colormapId(lut));
            uint8_t rgb[3] = {255, 255, 255};
            if (v.cmap == kCmapNone) lutColour(lut, rgb), v.r = rgb[0], v.g = rgb[1], v.b = rgb[2];  // one colour from black
            renderTile(ratioFrame_, {v}, 1, tile_);
            // No ratio there (den not above the zero, R0 not there): black, not the LUT's bottom
            if (tile_.rgba.size() == ratioFrame_.pixels.size())
                for (size_t k = 0; k < tile_.rgba.size(); ++k)
                    if (ratioFrame_.pixels[k] == INT16_MIN) tile_.rgba[k] = 0xFF000000u;
            uploadPrepared(ratioFrame_, ratioTex_, false);
        }
        texRows_ = prepH;
        texCount_ = T;
        displayDirty_ = false;
    }
    std::vector<RoiTile> tiles(static_cast<size_t>(T));  // each tile's plane, lane and channel: the ROIs on it
    {
        std::vector<bool> del(static_cast<size_t>(C)), on(static_cast<size_t>(C));
        for (int c = 0; c < C; ++c) del[size_t(c)] = chDelayed(c), on[size_t(c)] = views_[c].on;
        for (int t = 0; t < RT; ++t) tiles[size_t(t)] = {planes[size_t(t / n)], tileLane(shown[size_t(t % n)], del, on), shown[size_t(t % n)]};
        // Its ROIs: on it alone, whichever channel it shows (a review: put with the channel, a ROI was lost from
        // the tile when another was chosen); their traces are of the ratio's channel (roiChannels).
        if (ratio) tiles[size_t(RT)] = {kRatioPlane, kNoLanes, -1};
    }
    ImGui::BeginChild("images", avail, ImGuiChildFlags_None, zoom_ > 0 ? ImGuiWindowFlags_HorizontalScrollbar : 0);
    int hx = -1, hy = -1, hp = 0;  // hp: the path under the mouse, -1 the ratio
    for (int t = 0; t < T; ++t) {
        const bool isRatio = ratio && t == RT;
        const int i = isRatio ? 0 : t / n;
        if (t % cols) ImGui::SameLine(0, gap);
        const ImVec2 p0 = ImGui::GetCursorScreenPos();
        gui::image(isRatio ? ratioTex_.srv : texs_[size_t(t)].srv, w, h, vopt_.xRaw, rot_);
        if (rec_) {  // ROIs (not on tilings)
            float mx = 0, my = 0;  // the image pixel under the mouse (Rotate turned back)
            fromScreen(ImGui::GetMousePos(), p0, w, h, VW, VH, mx, my);
            mx -= 0.5f, my -= 0.5f;
            if (ImGui::IsItemClicked(ImGuiMouseButton_Right)) roiClick(tiles, tiles[size_t(t)], mx, my, ImGui::GetIO().KeyCtrl);
            if (ImGui::IsItemClicked(ImGuiMouseButton_Left)) roiPick(t, tiles[size_t(t)], mx, my);
            roiDrag(t, mx, my, VW, VH);
            drawRois(tiles[size_t(t)], p0, w, h, VW, VH);
            if (!isRatio) drawBlocks(planes[size_t(i)], tiles[size_t(t)].lane, p0, w, h, VW, VH);
        }
        if (ImGui::IsItemHovered()) {
            float x = 0, y = 0;
            fromScreen(ImGui::GetMousePos(), p0, w, h, VW, VH, x, y);
            hx = std::clamp(int(x), 0, VW - 1);
            hy = std::clamp(int(y), 0, VH - 1);
            hp = isRatio ? -1 : i;
        }
        if (mosaic_ && tileFrames_) {  // each tile's outline and place in the grid
            const Mosaic& mo = *mosaic_;
            ImDrawList* dl = ImGui::GetWindowDrawList();
            for (size_t k = 0; k < mo.tiles.size(); ++k) {
                const ImVec2 c0 = toScreen(float(mo.ox[k]), float(mo.oy[k]), p0, w, h, mo.fullW, mo.fullH),
                             c1 = toScreen(float(mo.ox[k] + r.W), float(mo.oy[k] + r.H), p0, w, h, mo.fullW, mo.fullH);
                const ImVec2 a(std::min(c0.x, c1.x), std::min(c0.y, c1.y)), b(std::max(c0.x, c1.x), std::max(c0.y, c1.y));
                dl->AddRect(a, b, IM_COL32(255, 220, 60, 170), 0, 0, 1.5f);
                dl->AddText(ImVec2(a.x + 4, b.y - ImGui::GetTextLineHeight() - 2), IM_COL32(255, 220, 60, 230),
                            fmt("r%dc%d", mo.row[k], mo.col[k]).c_str());
            }
        }
        std::string l;
        if (isRatio) {
            l = ratioSame() ? (ratioDelta() ? "ΔF/F0 " : "F/F0 ") + r.planeName(ratioNum_)  // (the same path over itself)
                            : (ratioDelta() ? "ΔR/R0 " : "Ratio ") + r.planeName(ratioNum_) + " / " + r.planeName(ratioDen_);
            if (r.adCh > 1) l += " · " + chName(ratioCh_);
            if (ratioSame() && r.T < 2)
                l += "  (a time series only)";
            else if ((ratioDelta() || ratioSame()) && ratioOnProjection())
                l += "  (not on a projection)";
            else if ((ratioDelta() || ratioSame()) && !r0Ready())
                l += r0Job_ && r0Job_->total ? fmt("  (%s %.0f %%)", ratioSame() ? "F0" : "R0", 100.0 * r0Job_->progress / r0Job_->total) : std::string(ratioSame() ? "  (F0)" : "  (R0)");
        } else {
            l = r.planeName(planes[size_t(i)]);
            if (shown[size_t(t % n)] >= 0) l += (l.empty() ? "" : " · ") + chName(shown[size_t(t % n)]);
        }
        // A filled block at this t / z (its zeros shown; not with a projection)
        const bool notProj = rec_ && !mosaic_ && !(proj_ && projReady_ && !projOuts_.empty());
        const bool gone = notProj && (isRatio ? rec_->missing(t_, z_, ratioNum_) || rec_->missing(t_, z_, ratioDen_)
                                              : rec_->missing(t_, z_, planes[size_t(i)]));
        const char* goneText = "Missing";
        if (!l.empty() || gone) {
            ImDrawList* dl = ImGui::GetWindowDrawList();
            const float lw = l.empty() ? 0 : ImGui::CalcTextSize(l.c_str()).x;
            const float gx = p0.x + 5 + (l.empty() ? 0 : lw + 6), end = gone ? gx + ImGui::CalcTextSize(goneText).x : p0.x + 5 + lw;
            dl->AddRectFilled(ImVec2(p0.x + 2, p0.y + 2), ImVec2(end + 3, p0.y + ImGui::GetTextLineHeight() + 4), IM_COL32(0, 0, 0, 150), 3.0f);
            if (!l.empty()) dl->AddText(ImVec2(p0.x + 5, p0.y + 3), IM_COL32(235, 235, 235, 255), l.c_str());
            if (gone) dl->AddText(ImVec2(gx, p0.y + 3), ImGui::GetColorU32(kWarn), goneText);
        }
    }
    std::string where;
    if (r.T > 1) where += fmt("t %d / %d  ", t_ + 1, r.T);
    if (r.Z > 1) where += fmt("z %d / %d  ", z_ + 1, r.Z);
    if (proj_)
        where += fmt("%s (%s)  ", proj_ == 1 ? "Mean" : proj_ == 3 ? "Std" : "Max", projAxis_ == 0 ? "Time" : "Z") +
                 std::string(projReady_ ? "" : "Computing  ");
    if (hx >= 0 && hp < 0) {  // the ratio
        const size_t k = size_t(hy) * ratioFrame_.width + hx;
        const int16_t q = k < ratioFrame_.pixels.size() ? ratioFrame_.pixels[k] : INT16_MIN;
        const std::string v = q == INT16_MIN ? std::string("-") : ratioDelta() ? fmt("%.2f %%", double(q) / 100) : fmt("%.3f", double(q) / kRatioScale);
        ImGui::Text(ratioSame() ? (ratioDelta() ? "%sΔF/F0  x %d, y %d (%.1f, %.1f µm):  %s" : "%sF/F0  x %d, y %d (%.1f, %.1f µm):  %s")
                    : ratioDelta() ? "%sΔR/R0  x %d, y %d (%.1f, %.1f µm):  %s" : "%sRatio  x %d, y %d (%.1f, %.1f µm):  %s", where.c_str(), hx, hy, (hx + 0.5) * stepX(), (hy + 0.5) * stepY(), v.c_str());
    } else if (hx >= 0) {
        const Frame& f = frames_[size_t(hp)];
        std::string v;
        for (int c = 0; c < f.channels; ++c) v += fmt("  %s %d", chName(c).c_str(), f.channel(c)[size_t(hy) * f.width + hx]);
        ImGui::Text("%s%sx %d, y %d (%.1f, %.1f µm):%s%s", where.c_str(),
                    r.planes > 1 ? (r.planeName(planes[size_t(hp)]) + "  ").c_str() : "", hx, hy, (hx + 0.5) * stepX(),
                    (hy + 0.5) * stepY(), v.c_str(), f.isGap(hx, hy) ? "  (interpolated)" : "");
    } else {
        ImGui::TextDisabled("%s%s", where.c_str(),
                            mosaic_ ? (entries_[size_t(entry_)].name + "_r..c..").c_str() : r.fileName().c_str());
        if (rec_)
            tip("Right-click on an image to add / remove an ROI (that image only; traces on the right). Ctrl + right-click to apply at the same position on all shown images.\n"
                "Left-click to select an ROI and drag to move it. Press Delete to remove the selected ROI",
                "像の上で右クリックで ROI を追加 / 削除 (その像だけ。右に時系列)。Ctrl + 右クリックで、表示しているすべての像の同じ場所に。\n"
                "左クリックで ROI を選び、ドラッグで動かす。選んだ ROI は Delete で消す");
    }
    gui::zoomCombo("##zoom", zoom_, scale_);  // Fit - 400 % ; prepH != texRows_ uploads when resolution changes
    ImGui::EndChild();
    if (plotW > 0) {  // the ROIs' traces in a column of their own on the right
        ImGui::SetCursorScreenPos(ImVec2(origin.x + avail.x + 8 * scale_, origin.y));
        ImGui::BeginChild("roiplots", ImVec2(plotW, full.y), ImGuiChildFlags_None);
        roiPanel();
        ImGui::EndChild();
    }
}
}  // namespace viewer
