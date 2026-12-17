// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The post-process window ("a post-process window opened from the viewer (a button
// under extraction): baseline filter, averaging and the like, the ROI traces of all planes / each plane stacked to see at
// a glance, and exported"): opened from "Post-process" under Signal extraction (neo2p-view --post PATH, a process of its own as
// --extract is). It reads the extraction's results (<output>\plane<k>: F, Fneu, spks, iscell, ops) and never writes
// them; the traces (s2p_post.h: the signal, its baseline, smoothing, scale) of every plane's or one plane's cells, not
// cells or all ROIs, or each plane's mean, one row each, as a heatmap or as lines stacked, time along x. Export (only
// what is ticked) goes to <output>\post\<YYYYMMDD_HHMMSS>\: traces.npy (rows x T float32) + rows.csv, traces.csv (time
// and a column per row), traces.png (the view drawn again, 2000 px wide), and settings.json always.
#include "finite_bits.h"
#include "run_artifacts.h"
#include <windows.h>
#ifdef _WIN32
#include <shellapi.h>
#endif
#ifdef _WIN32
#include <shlobj.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "app_version.h"
#include "gui_dx11.h"
#include "ui_language.h"
#include "imgui.h"
#include "implot.h"
#include "error_log.h"
#include "motion_correct.h"  // ThreadPool (the correlation map's frames)
#include "npy.h"
#include "colormap_data.h"  // turbo, RdBu (the correlation map's window)
#include "colorbar.h"
#include "png_write.h"
#include "recording.h"  // the maximum number of paths and channels
#include "roi_cluster.h"  // the cluster map
#include "s2p_post.h"
#include "s2p_view.h"

namespace fs = std::filesystem;
using namespace neo2p::core;

namespace {

std::string fmt(const char* f, ...) {
    char b[2048];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(b, sizeof(b), f, ap);
    va_end(ap);
    return b;
}
void tip(const std::string& en, const std::string& ja) {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_AllowWhenDisabled))
        ImGui::SetTooltip("%s", gui::pickText(gui::japaneseTooltips(), en.c_str(), ja.c_str()));
}
bool chooseFolder(std::string& out) {
    BROWSEINFOW bi = {};
    bi.lpszTitle = L"Extraction output folder (containing plane0, plane1, ...)";
    bi.ulFlags = BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE;
    PIDLIST_ABSOLUTE id = SHBrowseForFolderW(&bi);
    if (!id) return false;
    wchar_t b[MAX_PATH] = L"";
    const bool ok = SHGetPathFromIDListW(id, b) != FALSE;
    CoTaskMemFree(id);
    if (ok) out = fs::path(b).u8string();
    return ok;
}
const ImVec4 kWarn(1, 0.45f, 0.35f, 1);
constexpr int kMaxRows = 16384, kHeatCols = 4096, kLineCols = 1500;
const ImVec4 kChosen(1.f, 0.55f, 0.2f, 1.f);  // the row chosen and its ROI's outline

void addTextVertical(ImDrawList* dl, ImVec2 pos, ImU32 col, const char* text) {
    if (!dl || !text || !*text) return;
    ImFont* font = ImGui::GetFont();
    const float fontSize = ImGui::GetFontSize();
    if (!font || !(font->FontSize > 0.f)) return;
    const float sc = fontSize / font->FontSize;
    pos.x = std::floor(pos.x);
    pos.y = std::floor(pos.y);
    dl->PushTextureID(font->ContainerAtlas->TexID);
    const char* p = text;
    const char* end = text + std::strlen(text);
    while (p < end) {
        const uint32_t cp = neo2p::colorbar::nextUtf8(p, end);
        if (!cp) break;
        const ImFontGlyph* g = font->FindGlyph(ImWchar(cp));
        if (!g) continue;
        if (g->Visible) {
            dl->PrimReserve(6, 4);
            dl->PrimQuadUV(ImVec2(pos.x + g->Y0 * sc, pos.y - g->X0 * sc),
                           ImVec2(pos.x + g->Y0 * sc, pos.y - g->X1 * sc),
                           ImVec2(pos.x + g->Y1 * sc, pos.y - g->X1 * sc),
                           ImVec2(pos.x + g->Y1 * sc, pos.y - g->X0 * sc),
                           ImVec2(g->U0, g->V0), ImVec2(g->U1, g->V0),
                           ImVec2(g->U1, g->V1), ImVec2(g->U0, g->V1), col);
        }
        pos.y -= g->AdvanceX * sc;
    }
    dl->PopTextureID();
}

// A row of the view: a ROI, or a plane's mean of the ROIs shown (roi -1, n of them); built by s2p::post::buildTable.
using Row = s2p::post::TableRow;

class PostApp {
public:
    // args: --lines (the lines view), --csv (CSV ticked too), --rastermap (that order), --gray / --gray_r (colour map),
    // --gain=G / --gap=G / --clip (the lines' height, the gap between rows, cut at the range), --width=W / --colours (the lines' width, a colour per row), --select=PLANE,ROI (that row chosen), --offset=V, --floor=K (x noise), --median=N (frames), --savgol=S,ORDER
    // (Savitzky-Golay over S seconds), --spec=SPEC.json (the signal, baseline, smoothing and scale as --post-run takes them;
    // its rows and order not), --export (export once the traces are ready; for scripts and tests).
    PostApp(const fs::path& path, const std::vector<std::wstring>& args) : path_(path) {
        for (const std::wstring& a : args) {
            if (a == L"--lines") mode_ = 1;
            if (a == L"--csv") exCsv_ = true;
            if (a == L"--export") exportAtStart_ = true;
            if (a == L"--corr") sort_ = 1;
            if (a == L"--rastermap") sort_ = 2;
            if (a == L"--kmeans") sort_ = 3;
            if (a == L"--mix") mixPlanes_ = true;
            if (a.rfind(L"--clusters=", 0) == 0) clusters_ = std::max(0, _wtoi(a.c_str() + 11));
            if (a == L"--gray") cmap_ = 1;
            if (a == L"--gray_r") cmap_ = 2;
            if (a.rfind(L"--gain=", 0) == 0) gain_ = std::clamp(float(_wtof(a.c_str() + 7)), 0.1f, 10.f);
            if (a.rfind(L"--gap=", 0) == 0) gap_ = std::clamp(float(_wtof(a.c_str() + 6)), 0.f, 10.f);
            if (a == L"--clip") clip_ = true;
            if (a.rfind(L"--width=", 0) == 0) lineWidth_ = std::clamp(float(_wtof(a.c_str() + 8)), 0.5f, 6.f);
            if (a == L"--colours") lineColours_ = true;
            if (a.rfind(L"--select=", 0) == 0) {  // PLANE,ROI (the plane's index among the results; for scripts and tests)
                int p = -1, r = -1;
                if (std::swscanf(a.c_str() + 9, L"%d,%d", &p, &r) == 2) selPlane_ = p, selRoi_ = r, selected_ = true;
            }
            if (a.rfind(L"--spec=", 0) == 0) spec_ = fs::path(a.substr(7));
            if (a.rfind(L"--floor=", 0) == 0) o_.dffFloor = std::clamp(_wtof(a.c_str() + 8), 0.0, 20.0);
            if (a.rfind(L"--offset=", 0) == 0) o_.offset = std::clamp(_wtof(a.c_str() + 9), -65535.0, 65535.0);
            if (a.rfind(L"--median=", 0) == 0) o_.medianFrames = std::clamp(_wtoi(a.c_str() + 9), 0, 99);
            if (a.rfind(L"--smooth-median=", 0) == 0) o_.smoothMedianFrames = std::clamp(_wtoi(a.c_str() + 16), 0, 99);
            if (a.rfind(L"--savgol=", 0) == 0) {
                o_.smoothMethod = 1, o_.smoothS = std::max(0.0, _wtof(a.c_str() + 9));
                const size_t comma = a.find(L',');
                if (comma != std::wstring::npos) o_.sgOrder = std::clamp(_wtoi(a.c_str() + comma + 1), 0, 6);
            }
        }
        fs::path results;
        if (!s2pview::resolveResults(path_, results, folder_, name_, openErr_)) return;
        outDir_ = results.u8string();
        load();
        if (!spec_.empty()) {  // after load: the spec's values over the extraction's, all or none (a spec not
                               // taken stops the window, so nothing is exported with other settings)
            std::ifstream in(spec_, std::ios::binary);
            const nlohmann::json j = in ? nlohmann::json::parse(in, nullptr, false) : nlohmann::json();
            s2p::post::Options o = o_;
            s2p::post::Selection ignored;
            std::string why = !in ? "cannot read it" : j.is_discarded() ? "not JSON" : "";
            if (why.empty() && !s2p::post::fromJson(j, o, ignored, why) && why.empty()) why = "not taken";
            if (why.empty() && (o.sgOrder < 0 || o.sgOrder > 6)) why = "savgol_order outside 0 - 6";
            if (!why.empty()) {
                openErr_ = "--spec " + spec_.u8string() + ": " + why;
                exportAtStart_ = false;
                return;
            }
            o_ = o;
        }
    }

    void frame(float scale) {
        scale_ = scale;
        ImGuiViewport* vp = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(vp->WorkPos);
        ImGui::SetNextWindowSize(vp->WorkSize);
        ImGui::Begin("post", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                                          ImGuiWindowFlags_NoBringToFrontOnFocus);  // (the correlation map's floating window stays over it)
        if (!openErr_.empty()) {
            ImGui::TextColored(kWarn, "%s", openErr_.c_str());
            ImGui::End();
            return;
        }
        ImGui::BeginChild("left", ImVec2(330 * scale, 0), ImGuiChildFlags_None);
        controls();
        ImGui::EndChild();
        ImGui::SameLine();
        if (dirty_) recompute();
        // Up / Down: the previous / next row , while no text field takes the keys.
        if (selRow_ >= 0 && selRow_ < int(rows_.size()) && !ImGui::GetIO().WantTextInput &&
            ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows | ImGuiFocusedFlags_NoPopupHierarchy) &&
            !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId)) {
            int to = selRow_;
            if (ImGui::IsKeyPressed(ImGuiKey_UpArrow)) --to;
            if (ImGui::IsKeyPressed(ImGuiKey_DownArrow)) ++to;
            to = std::clamp(to, 0, int(rows_.size()) - 1);
            if (to != selRow_) selRow_ = to, selPlane_ = rows_[size_t(to)].plane, selRoi_ = rows_[size_t(to)].roi;
        }
        // The row chosen (a click on the plot): its plane's image and the ROI at the right .
        const bool side = selRow_ >= 0 && selRow_ < int(rows_.size());
        const float sideW = side ? std::min(300 * scale, ImGui::GetContentRegionAvail().x * 0.4f) : 0.f;
        ImGui::BeginChild("view", ImVec2(side ? -(sideW + ImGui::GetStyle().ItemSpacing.x) : 0.f, 0), ImGuiChildFlags_None);
        if (exportAtStart_ && !rows_.empty()) exportAtStart_ = false, exportNow();
        view();
        ImGui::EndChild();
        if (side) {
            ImGui::SameLine();
            ImGui::BeginChild("roi", ImVec2(0, 0), ImGuiChildFlags_None);
            if (selRow_ >= 0 && selRow_ < int(rows_.size())) roiPanel();  // (let go by a click in view() this frame)
            ImGui::EndChild();
        }
        ImGui::End();
    }

private:
    // ------------------------------------------------------------------ data
    void load() {
        if (corr_) corr_->cancel = true;
        corr_.reset();
        corrView_ = false;
        corrTexFor_ = corrViewFor_ = nullptr;
        corrViewKey_.clear();
        corrViewRgba_.clear();
        corrSaved_.clear();
        planes_.clear(), loadErr_.clear(), dirty_ = true;
        if (!loadedDir_.empty() && outDir_ != loadedDir_) selected_ = false, selRow_ = -1;  // another result: its rows are other ROIs (not the first one read: --select)
        loadedDir_ = outDir_;
        selTexFor_ = {-1, -1, -1, -1};  // the panel's image made again from what is read now
        s2pview::loadResults(fs::u8path(outDir_), planes_, loadErr_);
        // A session's result ("post-process the joined recordings too"): every recording's events on the joined axis
        session_ = s2pview::sessionAxis(fs::u8path(outDir_), fs(), axis_);
        events_ = axis_.events;  // (none in neo2p: it does not read the acquisition's events.log)
        if (!planes_.empty()) {
            const nlohmann::json& ops = planes_[0].d.ops;
            o_.neucoeff = ops.value("neucoeff", 0.7);
            o_.winS = ops.value("win_baseline", 60.0), o_.sigFrames = ops.value("sig_baseline", 10.0);
        }
        planeSel_ = std::clamp(planeSel_, -1, int(planes_.size()) - 1);
    }
    std::string planeLabel(int pi) const {
        const s2pview::LoadedPlane& p = planes_[size_t(pi)];
        const std::string k = "plane" + std::to_string(p.number);
        return k + (p.d.name.empty() || p.d.name == k ? std::string() : " " + p.d.name);
    }
    double fs() const { return !planes_.empty() && planes_[0].d.fs > 0 ? planes_[0].d.fs : 1.0; }
    int frames() const {
        int T = 0;
        for (const s2pview::LoadedPlane& p : planes_) T = T ? std::min(T, p.d.T) : p.d.T;
        return T;
    }
    s2p::post::Selection selection() const {
        s2p::post::Selection sel;
        sel.plane = planeSel_, sel.which = which_, sel.average = average_, sel.sort = sort_, sel.mix = mixPlanes_, sel.clusters = clusters_;
        sel.maxRows = kMaxRows;
        return sel;
    }
    s2p::post::Options options() const {
        s2p::post::Options o = o_;
        o.fs = fs();
        return o;
    }
    // The rows and their traces (T each: s2p::post::buildTable, as --post-run makes them), the heatmap texture and the
    // lines' points.
    void recompute() {
        dirty_ = false, dirtyLimits_ = true;
        ++valuesGen_;  // the traces changed: a cluster map of the old ones no longer current (not the buffer's address)
        std::vector<const s2p::PlaneData*> ps;
        for (const s2pview::LoadedPlane& p : planes_) ps.push_back(&p.d);
        s2p::post::Table t = s2p::post::buildTable(ps, options(), selection());
        T_ = t.T, rows_ = std::move(t.rows), values_ = std::move(t.values), groups_ = std::move(t.groups), maxSet_ = t.maxSet;
        range();
        findSelected();
        if (rows_.empty()) return;
        heatmap(std::min(T_, kHeatCols), heat_, heatW_);
        uploadHeat();
        lines(kLineCols);
    }
    // The row chosen, by its plane and ROI (roi -1: the plane's mean), among the rows as they are now; -1 when not shown.
    void findSelected() {
        selRow_ = -1;
        for (int r = 0; selected_ && r < int(rows_.size()); ++r)
            if (rows_[size_t(r)].plane == selPlane_ && rows_[size_t(r)].roi == selRoi_) {
                selRow_ = r;
                break;
            }
    }
    // A row's colour (Lines, Colours on): a hue from its plane, ROI and the seed (Shuffle draws another seed), bright on
    // the window, darker for the PNG's white.
    static void hueRgb(double h, double s, double v, float rgb[3]) {
        h = (h - std::floor(h)) * 6;
        const int k = int(h) % 6;
        const double f = h - int(h), p = v * (1 - s), q = v * (1 - s * f), t = v * (1 - s * (1 - f));
        const double c[6][3] = {{v, t, p}, {q, v, p}, {p, v, t}, {p, q, v}, {t, p, v}, {v, p, q}};
        for (int i = 0; i < 3; ++i) rgb[i] = float(c[k][i]);
    }
    void rowRgb(const Row& r, bool onWhite, float rgb[3]) const {
        uint32_t x = uint32_t(r.plane + 1) * 0x9E3779B1u ^ uint32_t(r.roi + 2) * 0x85EBCA77u ^ colourSeed_ * 0xC2B2AE3Du;
        x ^= x >> 15, x *= 0x2C1B3C6Du, x ^= x >> 12, x *= 0x297A2D39u, x ^= x >> 15;
        hueRgb(double(x & 0xFFFF) / 65536.0, onWhite ? 0.9 : 0.65, onWhite ? 0.7 : 1.0, rgb);
    }
    // The heatmap to the GPU, each cell repeated (up to 4096 x 8192 texels) so the plot's linear filtering only blends at
    // the cells' edges: rows stay apart.
    void uploadHeat() {
        const int R = std::max<int>(1, int(rows_.size()));
        const int kx = std::max(1, 4096 / std::max(1, heatW_)), ky = std::clamp(8192 / R, 1, 16);
        std::vector<uint32_t> big(size_t(heatW_) * kx * size_t(R) * ky);
        for (int y = 0; y < R * ky; ++y)
            for (int x = 0; x < heatW_ * kx; ++x) big[size_t(y) * heatW_ * kx + x] = heat_[size_t(y / ky) * heatW_ + size_t(x / kx)];
        tex_.upload(big, heatW_ * kx, R * ky);
    }
    // The colour / line range: percentiles of every value shown.
    void range() {
        std::vector<float> s;
        const size_t step = std::max<size_t>(1, values_.size() / 200000);
        for (size_t i = 0; i < values_.size(); i += step)
            if (std::isfinite(values_[i])) s.push_back(values_[i]);
        lo_ = 0, hi_ = 1;
        if (s.empty()) return;
        std::sort(s.begin(), s.end());
        lo_ = s[size_t(double(lutLo_) / 100 * double(s.size() - 1))];
        hi_ = s[size_t(double(lutHi_) / 100 * double(s.size() - 1))];
        // Squeezed to nothing (sparse spikes: both percentiles 0): every value's whole range (not the sample's: a sparse peak
        // may fall between), so a line's height stays finite
        if (!(hi_ - lo_ > 1e-6f * std::max(1.f, std::fabs(lo_))))
            for (float v : values_)
                if (std::isfinite(v)) lo_ = std::min(lo_, v), hi_ = std::max(hi_, v);
        hi_ = std::max(lo_ + 1e-6f, hi_);
    }
    float unit(float v) const { return std::isfinite(v) ? std::clamp((v - lo_) / (hi_ - lo_), 0.f, 1.f) : 0.f; }
    // A line's height: past the range too unless clipped (peaks were cut flat at the 99 %).
    float lineUnit(float v) const {
        if (!std::isfinite(v)) return 0.f;
        const float u = (v - lo_) / (hi_ - lo_);
        return clip_ ? std::clamp(u, 0.f, 1.f) : u;
    }
    // The rows' pitch on the plot: 1 row + the gap (Lines; the heatmap's rows touch).
    double linePitch() const { return 1.0 + gap_; }
    double pitch() const { return mode_ == 1 ? linePitch() : 1.0; }
    // The plot's bottom: below the last row when a line (not clipped) reaches past it.
    double plotBottom() const {
        const double rows = rows_.empty() ? 1.0 : (double(rows_.size()) - 1) * pitch() + 1;
        return mode_ == 1 ? std::max(rows, double(lineBottom_)) : rows;
    }
    // The plot's top: above row 0 when a line (not clipped) reaches past it.
    double plotTop() const { return mode_ == 1 ? std::min(0.0, double(lineTop_)) : 0.0; }
    // rows x W colours: each column the mean of its frames, viridis.
    void heatmap(int W, std::vector<uint32_t>& rgba, int& width) const {
        width = std::max(1, W);
        const int R = int(rows_.size()), T = T_;
        rgba.assign(size_t(width) * size_t(std::max(R, 1)), IM_COL32(0, 0, 0, 255));
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < width; ++c) {
                const int a = int(int64_t(c) * T / width), b = std::max(a + 1, int(int64_t(c + 1) * T / width));
                double s = 0;
                for (int t = a; t < b; ++t) s += values_[size_t(r) * T + size_t(t)];
                const ImVec4 col = ImPlot::SampleColormap(unit(float(s / (b - a))), colormap());
                rgba[size_t(r) * width + size_t(c)] = IM_COL32(int(col.x * 255), int(col.y * 255), int(col.z * 255), 255);
            }
    }
    // Each row's minimum and maximum per column (2 points a column) over the frames [a0, a1), on the rows' axis: row r
    // spans r .. r + 1, high up.
    void lineRange(int a0, int a1, int W) {
        const int R = int(rows_.size()), T = T_;
        a0 = std::clamp(a0, 0, T), a1 = std::clamp(a1, a0, T);
        const int n = std::max(1, a1 - a0);
        W = std::max(1, std::min(W, n));
        lineX_.resize(size_t(2 * W)), lineY_.assign(size_t(R) * size_t(2 * W), 0.f);
        for (int c = 0; c < W; ++c) {
            const int a = a0 + int(int64_t(c) * n / W), b = std::max(a + 1, a0 + int(int64_t(c + 1) * n / W));
            lineX_[size_t(2 * c)] = lineX_[size_t(2 * c + 1)] = float((a + b) * 0.5 / fs());
            for (int r = 0; r < R; ++r) {
                float mn = INFINITY, mx = -INFINITY;
                for (int t = a; t < b; ++t) mn = std::min(mn, values_[size_t(r) * T + size_t(t)]), mx = std::max(mx, values_[size_t(r) * T + size_t(t)]);
                const bool up = c % 2 == 0;  // alternate so the min / max zigzag joins up
                lineY_[size_t(r) * 2 * W + size_t(2 * c)] = rowY(r, up ? mn : mx);
                lineY_[size_t(r) * 2 * W + size_t(2 * c + 1)] = rowY(r, up ? mx : mn);
            }
        }
        lineW_ = W;
    }
    // The whole recording at kLineCols columns: the Y range of the view (plotTop / plotBottom) comes from it.
    void lines(int W) {
        lineRange(0, T_, W);
        lineTop_ = 0, lineBottom_ = 0;
        for (float y : lineY_) lineTop_ = std::min(lineTop_, y), lineBottom_ = std::max(lineBottom_, y);
        lineView_ = {-1, -1, -1};  // the zoomed build below is stale
    }
    // The Lines view at the plot's zoom (zoomed in, the envelope's columns showed as zigzags). Its
    // columns follow the frames in view, about one a physical pixel, so a zoom shows the data and not the overview's
    // straight segments between 1500 columns. Rebuilt only when the range or the width changes.
    void updateLineView(float plotPx) {
        const ImPlotRect lim = ImPlot::GetPlotLimits();
        const double rate = fs();
        int a = int(std::floor(lim.X.Min * rate)) - 1, b = int(std::ceil(lim.X.Max * rate)) + 1;
        a = std::clamp(a, 0, T_), b = std::clamp(b, a, T_);
        if (b <= a) return;
        const int W = std::max(1, int(plotPx * ImGui::GetIO().DisplayFramebufferScale.x));
        const std::array<int, 3> key{a, b, W};
        if (key == lineView_) return;
        lineView_ = key;
        lineRange(a, b, W);
    }
    // Made for the Lines view whichever is shown (made under the heatmap, they kept its pitch).
    float rowY(int r, float v) const { return float(r * linePitch()) + 1.f - gain_ * lineUnit(v) * 0.95f - 0.025f; }

    // ------------------------------------------------------------------ the controls
    void controls() {
        // The name, cut at the version and the camera at the right as in the main window (a long name
        // pushed the camera past the column's edge, where it was cut).
        const float h = ImGui::GetFrameHeight();
        const float atRight = ImGui::GetWindowContentRegionMax().x - gui::ScreenshotButton::width(h) - gui::versionLabelSpace();
        {
            const ImVec2 p = ImGui::GetCursorScreenPos();
            const float w = std::max(1.f, atRight - ImGui::GetStyle().ItemSpacing.x - ImGui::GetCursorPosX());
            ImGui::PushClipRect(p, ImVec2(p.x + w, p.y + h), true);
            ImGui::TextUnformatted(name_.c_str());
            ImGui::PopClipRect();
            tip(name_, name_);
        }
        {  // the camera (every window of the viewer): this window to Pictures\neo2p-post_<time>.png
            ImGui::SameLine(atRight);
            gui::versionLabel();  // the build, in the screenshot too (app_version.h)
            ImGui::SameLine();
            shot_.draw("neo2p-post", h, [this](const std::string& file, const std::string& err) {
                errorlog::write("neo2p-view", err.empty() ? "screenshot: " + file : "ERROR screenshot: " + err);
            });
        }
        ImGui::Spacing();  // a small gap between the categories
        ImGui::SeparatorText("Results");
        ImGui::SetNextItemWidth(-ImGui::CalcTextSize("...").x - 3 * ImGui::GetStyle().ItemSpacing.x - 4);
        char b[1024];
        std::snprintf(b, sizeof(b), "%s", outDir_.c_str());
        if (ImGui::InputText("##out", b, sizeof(b), ImGuiInputTextFlags_EnterReturnsTrue)) outDir_ = b, load();
        tip("Extraction output folder (containing plane0, plane1, ...). Read-only here; never modified. Press Enter to reload.",
            "抽出結果のフォルダ (plane0, plane1, ...)。ここは読むだけで書き換えない。Enter で読み直す");
        ImGui::SameLine();
        if (ImGui::SmallButton("...##out") && chooseFolder(outDir_)) load();
        if (ImGui::SmallButton("Reload")) load();
        tip("Reload extraction results (after changing labels in the extraction window)",
            "抽出結果を読み直す (抽出のウインドウでラベルを変えたあと)");
        if (!loadErr_.empty()) ImGui::TextColored(kWarn, "%s", loadErr_.c_str());
        // (a session's result, also when opened from one of its recordings: how many recordings joined)
        const std::string what = session_ ? std::to_string(axis_.files.size()) + " recordings joined" : name_;
        ImGui::TextDisabled("%s, %zu planes, %d frames, %.3g frames/s", what.c_str(), planes_.size(), frames(), fs());

        ImGui::Spacing();  // a small gap between the categories
        ImGui::SeparatorText("ROIs");
        const std::string cur = planeSel_ < 0 ? std::string("All planes") : planeLabel(planeSel_);
        ImGui::SetNextItemWidth(-1);
        if (ImGui::BeginCombo("##plane", cur.c_str())) {
            if (ImGui::Selectable("All planes", planeSel_ < 0)) planeSel_ = -1, dirty_ = true;
            for (int k = 0; k < int(planes_.size()); ++k)
                if (ImGui::Selectable(planeLabel(k).c_str(), k == planeSel_)) planeSel_ = k, dirty_ = true;
            ImGui::EndCombo();
        }
        tip("Show all planes stacked vertically or just one plane", "全平面を縦に続けて並べるか、1 平面だけ");
        if (ImGui::RadioButton("Cells", &which_, 0)) dirty_ = true;
        ImGui::SameLine();
        if (ImGui::RadioButton("Not cells", &which_, 1)) dirty_ = true;
        ImGui::SameLine();
        if (ImGui::RadioButton("All", &which_, 2)) dirty_ = true;
        if (ImGui::Checkbox("Plane mean", &average_)) dirty_ = true;
        tip("Show one mean row per plane (averaged across selected ROIs after signal, baseline, and smoothing, then Scale) instead of individual ROIs",
            "ROI ごとではなく、平面ごとに選んだ ROI の平均を 1 行に (信号と baseline、平滑化の後で平均し、そのあと Scale)");
        ImGui::BeginDisabled(average_);
        const char* sorts[] = {"Default", "Corr", "Rastermap", "K-means", "Coupling"};
        ImGui::SetNextItemWidth(130 * scale_);
        if (ImGui::Combo("Sort", &sort_, sorts, 5)) dirty_ = true;
        tip("Row ordering. Default: plane, then ROI #.\n"
            "Coupling: population coupling, the highest first: each ROI's correlation with the mean trace of all the other ROIs shown (every plane chosen, itself left out), of the Signal chosen (dF/F, Spikes, ...).\n"
            "Corr: highest correlation with the plane's population mean trace (even with Mix planes on, correlation is against each ROI's own plane).\n"
            "Rastermap: place similar traces nearby (built-in rastermap-style ordering: k-means up to 100 clusters on PCs, order clusters by similarity, then order within clusters; not the rastermap package).\n"
            "K-means: same clustering ordered by cluster size descending, and proximity to cluster centroid within each cluster.",
            "行の並べ方。Default: 平面、ROI 番号の順。\n"
            "Coupling: population coupling の高い順。各 ROI と、ほかの全部の ROI (選んだ平面の全部、自分は除く) の平均の時系列との相関。Signal で選んだ信号 (dF/F、Spikes など) で計算する。\n"
            "Corr: その平面の集団応答 (選んだ ROI の平均の時系列) との相関が高い順 (平面を混ぜても、相関は各 ROI の平面の集団応答と)。\n"
            "Rastermap: 似た時系列が隣り合うように (rastermap の考え方を自前で: 主成分を k-means で最大 100 群に分け、似た群が隣になるように\n"
            "群を並べ、群の中は前後の群への近さで。rastermap パッケージそのものではない)。\n"
            "K-means: 同じ群分けで、大きい群から、群の中は群の中心に近い順");
        ImGui::SameLine();
        ImGui::BeginDisabled(sort_ == 0 || planeSel_ >= 0 || planes_.size() < 2);
        if (ImGui::Checkbox("Mix planes", &mixPlanes_)) dirty_ = true;
        ImGui::EndDisabled();
        tip("When All planes is selected, sort across planes together (off = sort within each plane and stack planes vertically)",
            "全平面のとき、平面を混ぜて並べる (切ると平面ごとに並べて縦に続ける)");
        if (sort_ == 2 || sort_ == 3) {
            ImGui::SetNextItemWidth(130 * scale_);
            if (ImGui::DragInt("Clusters", &clusters_, 0.2f, 0, 500, clusters_ ? "%d" : "auto", ImGuiSliderFlags_AlwaysClamp)) dirty_ = true;
            tip(fmt("Number of k-means clusters (Rastermap and K-means). auto (0) = ROIs / 5, clamped 2-100 (up to %d in the largest current set; capped at ROI count).",
                    s2p::post::autoClusters(maxSet_)),
                fmt("k-means の群の数 (Rastermap と K-means)。auto (0) は ROI 数 / 5、2 - 100 (いまの最大の並べる組で %d)。ROI 数より多くはならない",
                    s2p::post::autoClusters(maxSet_)));
        }
        ImGui::EndDisabled();

        ImGui::Spacing();  // a small gap between the categories
        ImGui::SeparatorText("Signal");
        const char* signals[] = {"F", "Fneu", "F - c·Fneu", "F - F0", "dF/F", "Spikes"};
        ImGui::SetNextItemWidth(-1);
        if (ImGui::Combo("##signal", &o_.signal, signals, 6)) dirty_ = true;
        tip("F - F0 subtracts baseline from (F - c*Fneu). dF/F divides that by the baseline of raw F itself\n"
            "(because F - c*Fneu baseline approaches 0 for dim cells and blows up). The denominator is floored at Floor x ROI noise (from adjacent F differences).\n"
            "Spikes uses extracted spks (OASIS).",
            "F - F0 は F - c·Fneu (神経網の補正の後) からその baseline を引いたもの。dF/F はそれを、F そのものの baseline で割ったもの\n"
            "(F - c·Fneu の baseline は暗い細胞で 0 に近づき、割ると飛び値になるため)。分母はその ROI の雑音の Floor 倍 (F の隣り合うフレームの差から) より小さくしない。\n"
            "Spikes は抽出の spks (OASIS)");
        const bool usesNeu = o_.signal >= s2p::post::kCorrected && o_.signal <= s2p::post::kDff;
        ImGui::BeginDisabled(!usesNeu);
        float c = float(o_.neucoeff);
        ImGui::SetNextItemWidth(120 * scale_);
        if (ImGui::DragFloat("c (neuropil)", &c, 0.01f, 0.f, 2.f, "%.2f", ImGuiSliderFlags_AlwaysClamp)) o_.neucoeff = c, dirty_ = true;
        tip("Neuropil coefficient (defaults to neucoeff in extraction ops.json)", "神経網 (neuropil) の係数。既定は抽出の ops.json の neucoeff");
        ImGui::EndDisabled();
        ImGui::BeginDisabled(o_.signal == s2p::post::kSpikes);
        float off = float(o_.offset);
        ImGui::SetNextItemWidth(120 * scale_);
        if (ImGui::DragFloat("Offset", &off, 10.f, -65535.f, 65535.f, "%.0f", ImGuiSliderFlags_AlwaysClamp)) o_.offset = off, dirty_ = true;
        tip("Residual dark offset (AD units) in F and Fneu; subtracted from both first.\n"
            "0 for neo2p's extractions (already subtracted). For legacy/System recordings use ~8000 (AD zero).\n"
            "dF/F divides (F - c*Fneu - F0) by the baseline of offset-subtracted F (unsubtracted offset underestimates dF/F).\n"
            "Negative values shift F and Fneu upward.",
            "光がないときに F と Fneu に残っている値 (AD のオフセット)。最初に両方から引く。\n"
            "neo2p の抽出結果は引いてあるので 0。System の記録から作った結果などでは約 8000 (0 V の AD 値) を入れる。\n"
            "dF/F は (F − c·Fneu − その F0) を、F そのものの baseline (オフセットを引いたもの) で割る。オフセットが残っていると dF/F が小さく出る。\n"
            "負の値を入れると、その分だけ F と Fneu を持ち上げる");
        ImGui::EndDisabled();
        ImGui::BeginDisabled(!(o_.signal == s2p::post::kDff && o_.baseline != s2p::post::kNoBaseline));
        float fl = float(o_.dffFloor);
        ImGui::SetNextItemWidth(120 * scale_);
        if (ImGui::DragFloat("Floor [x noise]", &fl, 0.05f, 0.f, 20.f, fl > 0 ? "%.1f" : "off", ImGuiSliderFlags_AlwaysClamp)) o_.dffFloor = fl, dirty_ = true;
        {
            int on = 0, of = 0;
            for (const Row& r : rows_) on += r.floored, of += r.n;
            tip(fmt("Lower floor for dF/F denominator (F baseline): at least this multiple of the ROI's noise (SD from frame-to-frame F differences). Default 3; 0 disables.\n"
                    "Prevents extreme spikes when dim ROIs have near-zero F baseline. Floored ROIs have dff_floor = 1 in rows.csv\n"
                    "(currently %d of %d visible)", on, of),
                fmt("dF/F の分母 (F の baseline) の下限: その ROI の雑音 (F の隣り合うフレームの差から出した SD) のこの倍数より小さくしない。既定 3、0 でなし。\n"
                    "光のほとんどない ROI では F の baseline も 0 付近になり、そのまま割ると飛び値になる。下限に当たった ROI は rows.csv の dff_floor に 1\n"
                    "(いま表示している %d 個のうち %d 個)", of, on));
        }
        ImGui::EndDisabled();
        ImGui::BeginDisabled(o_.signal == s2p::post::kSpikes);
        ImGui::SetNextItemWidth(120 * scale_);
        if (ImGui::DragInt("Median [frames]", &o_.medianFrames, 0.05f, 0, 99, o_.medianFrames > 1 ? "%d" : "off", ImGuiSliderFlags_AlwaysClamp)) dirty_ = true;
        tip(fmt("Despiking median filter on F, Fneu, and F - c*Fneu (before baseline and smoothing): replaces each sample with the median over this window.\n"
                "0 or 1 = off; even values round up to odd (currently %d frames). Use 3 for 1-frame glitches, 5 for 2-frame glitches. Boundary samples use edge windows of the same length. Unused for Spikes.",
                s2p::post::medianWindow(T_, o_.medianFrames)),
            fmt("飛び値の補正: 信号 (F、Fneu、F - c·Fneu) の各点を、前後あわせてこの数のフレームの中央値に置き換える (baseline と平滑化の前)。\n"
                "0 か 1 でなし。偶数は 1 つ増やして奇数にする (いまは %d フレーム)。1 フレームだけの飛びには 3、2 フレーム続くものには 5。端に近い点は、その端の同じ数のフレームで取る。Spikes には使わない",
                s2p::post::medianWindow(T_, o_.medianFrames)));
        ImGui::EndDisabled();

        ImGui::Spacing();  // a small gap between the categories
        ImGui::SeparatorText("Baseline");
        const bool usesBase = o_.signal == s2p::post::kMinusBaseline || o_.signal == s2p::post::kDff;
        ImGui::BeginDisabled(!usesBase);
        if (ImGui::RadioButton("Maximin", &o_.baseline, s2p::post::kMaximin)) dirty_ = true;
        tip("suite2p maximin: Gaussian smooth, rolling minimum, then rolling maximum (same as extraction)",
            "suite2p の maximin: ガウスで平滑化し、窓の中の最小、さらに最大 (抽出と同じ計算)");
        ImGui::SameLine();
        if (ImGui::RadioButton("Percentile", &o_.baseline, s2p::post::kPercentile)) dirty_ = true;
        tip("Rolling percentile in window; window 0 computes one percentile over the entire trace",
            "窓の中のパーセンタイル。窓 0 は全体で 1 つ");
        ImGui::SameLine();
        if (ImGui::RadioButton("None##base", &o_.baseline, s2p::post::kNoBaseline)) dirty_ = true;
        tip("Do not subtract F0 (dF/F stays raw F - c*Fneu)", "F0 を引かない (dF/F は F - c·Fneu のまま)");
        if (o_.baseline == s2p::post::kMaximin) {
            dirty_ |= drag("Window [s]", o_.winS, 1, 1, 3600, "%.0f");
            dirty_ |= drag("Sigma [frames]", o_.sigFrames, 0.1f, 0.1, 200, "%.1f");
        } else if (o_.baseline == s2p::post::kPercentile) {
            dirty_ |= drag("Percentile [%]", o_.percentile, 0.5f, 0, 100, "%.1f");
            dirty_ |= drag("Window [s]##pct", o_.pctWinS, 1, 0, 3600, "%.0f");
        }
        ImGui::EndDisabled();

        ImGui::Spacing();  // a small gap between the categories
        ImGui::SeparatorText("Smoothing and Scale");
        ImGui::BeginDisabled(o_.signal == s2p::post::kSpikes);
        ImGui::SetNextItemWidth(120 * scale_);
        if (ImGui::DragInt("Median first [frames]", &o_.smoothMedianFrames, 0.05f, 0, 99, o_.smoothMedianFrames > 1 ? "%d" : "off", ImGuiSliderFlags_AlwaysClamp))
            dirty_ = true;
        tip(fmt("A median over this window just before the smoothing below (after the baseline): each sample replaced by the median of the frames around it.\n"
                "0 or 1 = off; even values round up to odd (currently %d frames). Unused for Spikes. (Median [frames] above is the one before the baseline.)",
                s2p::post::medianWindow(T_, o_.smoothMedianFrames)),
            fmt("下の平滑化の直前 (baseline の後) にかける中央値: 各点を前後あわせてこの数のフレームの中央値に置き換える。\n"
                "0 か 1 でなし。偶数は 1 つ増やして奇数にする (いまは %d フレーム)。Spikes には使わない (上の Median [frames] は baseline の前にかけるもの)",
                s2p::post::medianWindow(T_, o_.smoothMedianFrames)));
        ImGui::EndDisabled();
        const char* methods[] = {"Moving mean", "Savitzky-Golay"};
        ImGui::SetNextItemWidth(-1);
        if (ImGui::Combo("##smooth", &o_.smoothMethod, methods, 2)) dirty_ = true;
        tip("Smoothing method. Savitzky-Golay fits a least-squares polynomial in the window (better preserves peak height and shape).\n"
            "Edges evaluate the first/last window's polynomial (matches scipy savgol_filter mode='interp').",
            "平滑化のやり方。Savitzky-Golay は窓の中を多項式で最小二乗にあてはめた値 (山の高さと形を保ちやすい)。\n"
            "端は最初 / 最後の窓にあてはめた多項式 (scipy の savgol_filter の mode interp と同じ)");
        dirty_ |= drag("Window [s]##smooth", o_.smoothS, 0.01f, 0, 60, "%.2f");
        const int requestedWindow = int(std::clamp(std::nearbyint(o_.smoothS * fs()), 0.0,
                                                   double(std::numeric_limits<int>::max() - 2)));
        tip(fmt("Smoothing window width (0 = off; currently %d frames%s)", requestedWindow,
                o_.smoothMethod == 1 ? ", rounded to odd >= order + 2" : ""),
            fmt("平滑化の窓の幅。0 でなし (いまは %d フレーム%s)", requestedWindow,
                o_.smoothMethod == 1 ? "、奇数にし、次数 + 2 以上にする" : ""));
        const int smoothW = smoothWindowButtons(requestedWindow);
        if (o_.smoothMethod == 1) {
            ImGui::SetNextItemWidth(120 * scale_);
            if (ImGui::DragInt("Order", &o_.sgOrder, 0.05f, 0, 6, "%d", ImGuiSliderFlags_AlwaysClamp)) dirty_ = true;
            tip("Savitzky-Golay polynomial order (typically 2 or 3)", "Savitzky-Golay の多項式の次数 (2 か 3 がふつう)");
            const int step = stepButtons("smoothingOrder", o_.sgOrder > 0, o_.sgOrder < 6);
            if (step != 0) o_.sgOrder += step, dirty_ = true;
        }
        // A window too short for the method leaves the traces as they are: said, not hidden 
        if (o_.smoothS > 0 && T_ > 0) {
            const char* s = smoothW == 1 ? "" : "s";
            const int order = std::clamp(o_.sgOrder, 0, 10);  // as the smoothing takes it
            if (o_.smoothMethod == 1 && s2p::post::savitzkyGolayWindow(T_, smoothW, order) == 0) {
                if (smoothW <= order + 1) ImGui::TextColored(kWarn, "Not smoothed: %d frame%s, %d needed", smoothW, s, order + 2);
                else ImGui::TextColored(kWarn, "Not smoothed: %d frames, the traces %d", smoothW + (smoothW % 2 == 0), T_);
            } else if (o_.smoothMethod == 0 && smoothW <= 1)
                ImGui::TextColored(kWarn, "Not smoothed: %d frame%s", smoothW, s);
            else if (o_.smoothMethod == 0 && T_ <= 1)
                ImGui::TextColored(kWarn, "Not smoothed: the traces 1 frame");
        }
        const char* scales[] = {"None", "Z-score", "Min - max"};
        ImGui::SetNextItemWidth(-1);
        if (ImGui::Combo("##scale", &o_.scale, scales, 3)) dirty_ = true;
        tip("Per row: Z-score normalizes to mean 0, SD 1; Min - max normalizes to 0-1", "行ごとに: Z-score は平均 0、標準偏差 1。Min - max は 0 - 1");

        ImGui::Spacing();  // a small gap between the categories
        ImGui::SeparatorText("View");
        if (ImGui::RadioButton("Heatmap", &mode_, 0)) dirtyLimits_ = true;  // the rows' axis differs
        ImGui::SameLine();
        if (ImGui::RadioButton("Lines", &mode_, 1)) dirtyLimits_ = true;
        ImGui::SameLine();
        const char* cmaps[] = {"viridis", "gray", "gray_r"};
        ImGui::SetNextItemWidth(-1);
        if (ImGui::Combo("##cmap", &cmap_, cmaps, 3) && !rows_.empty()) {
            heatmap(std::min(T_, kHeatCols), heat_, heatW_);
            uploadHeat();
        }
        tip("Heatmap colormap (gray: low=black, gray_r: low=white); also used for PNG export",
            "Heatmap の色 (gray: 低いほど黒、gray_r: 低いほど白)。PNG にも");
        ImGui::SetNextItemWidth(-1);
        if (ImGui::DragFloatRange2("##range", &lutLo_, &lutHi_, 0.05f, 0.f, 100.f, "%.1f %%", "%.2f %%", ImGuiSliderFlags_AlwaysClamp) &&
            !rows_.empty()) {
            lutHi_ = std::max(lutHi_, lutLo_ + 0.01f);
            range();
            heatmap(std::min(T_, kHeatCols), heat_, heatW_);
            uploadHeat();
            lines(kLineCols);
            dirtyLimits_ = true;
        }
        tip(fmt("Color / line-height range as percentiles of all visible values [%%] (currently %.3g - %.3g)", lo_, hi_),
            fmt("色 (線の高さ) の範囲: 表示している全部の値のパーセンタイル [%%]。いまは %.3g - %.3g", lo_, hi_));
        if (mode_ == 1) {
            ImGui::SetNextItemWidth(120 * scale_);
            if (ImGui::DragFloat("Gain", &gain_, 0.01f, 0.1f, 10.f, "%.2f", ImGuiSliderFlags_AlwaysClamp) && !rows_.empty()) {
                lines(kLineCols);
                dirtyLimits_ = true;
            }
            tip("Line amplitude scale (1 = full row height per range); > 1 overlaps adjacent rows",
                "線の高さ (1 = 範囲の値で行の高さいっぱい)。1 より大きいと隣の行に重なる");
            ImGui::SameLine();
            ImGui::SetNextItemWidth(120 * scale_);
            if (ImGui::DragFloat("Gap", &gap_, 0.01f, 0.f, 10.f, "%.2f", ImGuiSliderFlags_AlwaysClamp) && !rows_.empty()) {
                lines(kLineCols);
                dirtyLimits_ = true;
            }
            tip("Vertical gap between rows (1 = one row height); also applies to PNG",
                "行と行のあいだの空き (1 = 行の高さ 1 つ分)。PNG にも");
            if (ImGui::Checkbox("Clip", &clip_) && !rows_.empty()) {
                lines(kLineCols);
                dirtyLimits_ = true;
            }
            tip("Clip lines to the display range percentiles above; when off, large peaks extend into rows above",
                "線を範囲 (上のパーセンタイル) で切る。切らないと、範囲を超える山は上の行に重なって出る");
            ImGui::SameLine();
            ImGui::SetNextItemWidth(120 * scale_);
            ImGui::DragFloat("Width [px]", &lineWidth_, 0.02f, 0.5f, 6.f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
            tip("Line width; also applies to PNG (rounded to integer px)", "線の太さ。PNG にも (1 px 単位に丸める)");
            ImGui::Checkbox("Colours", &lineColours_);
            tip("Color each row (derived from plane and ROI #, so re-sorting preserves ROI colors); also applies to PNG",
                "行ごとに色をつける (平面と ROI の番号から決まる色。同じ ROI は並べ替えても同じ色)。PNG にも");
            ImGui::SameLine();
            ImGui::BeginDisabled(!lineColours_);
            if (ImGui::SmallButton("Shuffle")) colourSeed_ = colourSeed_ * 1664525u + 1013904223u;
            ImGui::EndDisabled();
            tip("Reshuffle line colors", "色を引き直す");
        }

        // Population coupling as a map: every ROI shown, in the colour of its coupling
        ImGui::BeginDisabled(average_ || rows_.size() < 3);
        if (ImGui::Button("Population coupling map", ImVec2(-1, 0))) cplView_ = true;
        ImGui::EndDisabled();
        tip("A floating window: each ROI shown, painted in the colour of its population coupling (its correlation with the mean trace of all the other ROIs shown, of the Signal chosen), over the plane's mean image",
            "別の小さいウィンドウに、表示している ROI を population coupling (ほかの全部の ROI の平均の時系列との相関。Signal で選んだ信号で) の色で塗って、その平面の平均像に重ねる");
        if (cplView_) couplingMapWindow();
        // Clusters of the rows' traces as a map 
        ImGui::BeginDisabled(average_ || rows_.size() < 3);
        if (ImGui::Button("Cluster map", ImVec2(-1, 0))) cluView_ = true;
        ImGui::EndDisabled();
        tip("A floating window: the ROIs shown, grouped by their traces (the Signal chosen, each z-scored) with k-means or a Rastermap-style order,\n"
            "painted in their cluster's colour over the plane's mean or max image",
            "別の小さいウィンドウに、表示している ROI を時系列 (Signal で選んだ信号を ROI ごとに z-score) で k-means か Rastermap 風の並びに分け、\n"
            "クラスタの色で平均像か最大像に重ねて描く");
        if (cluView_) clusterMapWindow();
        ImGui::Spacing();  // a small gap between the categories
        ImGui::SeparatorText("Export");
        ImGui::Checkbox("NPY", &exNpy_);
        tip("traces.npy (rows x frames, float32, displayed values) and rows.csv (plane, ROI #, cell per row)",
            "traces.npy (行 x フレーム、float32: 表示している値) と rows.csv (行ごとの平面、ROI 番号、cell)");
        ImGui::SameLine();
        ImGui::Checkbox("CSV", &exCsv_);
        tip("traces.csv: time [s] and one column per row", "traces.csv: 時刻 [s] と行ごとの列");
        ImGui::SameLine();
        ImGui::Checkbox("PNG", &exPng_);
        tip("traces.png: current view (Heatmap / Lines) re-rendered at 2000 px width; in Heatmap mode also saves transparent colorbar.png",
            "traces.png: いまの表示 (Heatmap / Lines) を幅 2000 px で描き直したもの。Heatmap では背景透過の colorbar.png も保存");
        if (exPng_) {
            ImGui::TextDisabled("Colorbar PNG:");
            ImGui::SameLine();
            ImGui::RadioButton("Black##cbarexp", &cbarText_, 0);
            ImGui::SameLine();
            ImGui::RadioButton("White##cbarexp", &cbarText_, 1);
            tip("Tick and label color in exported transparent colorbar PNGs (also used by Correlation / Coupling map Save)",
                "背景透過カラーバー PNG の目盛・文字色 (Correlation / Coupling map の Save でも共通)");
        }
        ImGui::BeginDisabled(rows_.empty() || (!exNpy_ && !exCsv_ && !exPng_));
        if (ImGui::Button("Export", ImVec2(-1, 0))) exportNow();
        ImGui::EndDisabled();
        tip("Write checked files and settings.json under <output>\\post\\<timestamp>\\",
            "抽出結果のフォルダの post\\<日時>\\ に、チェックしたものと settings.json を書く");
        if (!exportMsg_.empty()) {
            ImGui::TextWrapped("%s", exportMsg_.c_str());
            if (!exportDir_.empty() && ImGui::SmallButton("Open folder"))
                ShellExecuteW(nullptr, L"open", exportDir_.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
        }
    }
    bool drag(const char* label, double& v, float speed, double lo, double hi, const char* f) {
        float x = float(v);
        ImGui::SetNextItemWidth(120 * scale_);
        if (!ImGui::DragFloat(label, &x, speed, float(lo), float(hi), f, ImGuiSliderFlags_AlwaysClamp)) return false;
        v = x;
        return true;
    }
    int stepButtons(const char* id, bool canDecrease, bool canIncrease) {
        ImGui::PushID(id);
        ImGui::SameLine();
        ImGui::BeginDisabled(!canDecrease);
        const bool decrease = ImGui::SmallButton("-");
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::BeginDisabled(!canIncrease);
        const bool increase = ImGui::SmallButton("+");
        ImGui::EndDisabled();
        ImGui::PopID();
        return int(increase) - int(decrease);
    }
    int smoothWindowButtons(int requested) {
        const double rate = fs();
        const int maxFrames = int(std::min(std::floor(60 * rate), double(std::numeric_limits<int>::max() - 2)));
        const bool savgol = o_.smoothMethod == 1;
        const int order = std::clamp(o_.sgOrder, 0, 10);
        int previous = std::clamp(requested - 1, 0, maxFrames);
        int next = requested < maxFrames ? requested + 1 : requested;
        if (savgol) {
            // Step between distinct valid windows, including off. Even requests
            // round up in the filter, so a one-frame step can repeat the same fit.
            const int first = (order + 2) | 1;
            const int limit = std::min(maxFrames, T_);
            const int last = limit % 2 ? limit : limit - 1;
            const int rounded = requested | 1;
            previous = rounded > first && last >= first ? std::min(last, rounded - 2) : 0;
            const int candidate = requested <= order + 1 ? first : rounded + 2;
            next = candidate <= last ? candidate : requested;
        }
        const int step = stepButtons("smoothingWindow", previous < requested || (previous == 0 && o_.smoothS > 0),
                                     next > requested);
        if (step != 0) {
            o_.smoothS = (step < 0 ? previous : next) / rate;
            dirty_ = true;
        }
        const int frames = step < 0 ? previous : step > 0 ? next : requested;
        ImGui::SameLine();
        ImGui::TextDisabled("%d fr", savgol ? s2p::post::savitzkyGolayWindow(T_, frames, order) : frames);
        return frames;
    }

    // ------------------------------------------------------------------ the view
    std::string rowLabel(const Row& r) const {
        const std::string p = fmt("plane%d", r.plane < int(planes_.size()) ? planeNumber(r.plane) : r.plane);
        return r.roi < 0 ? p + fmt(" mean (%d)", r.n) : p + fmt(" ROI %d", r.roi);
    }
    int planeNumber(int pi) const { return pi >= 0 && pi < int(planes_.size()) ? planes_[size_t(pi)].number : pi; }
    void view() {
        const int R = int(rows_.size());
        if (R == 0) {
            ImGui::TextDisabled(planes_.empty() ? "No results" : "No ROIs to display");
            return;
        }
        if (ImGui::SmallButton("Reset view")) fitNow_ = true;
        tip("Reset view to show all rows and full time range (or double-click on plot)",
            "全部の行と全部の時間が見えるように戻す (図の上のダブルクリックでも)");
        ImGui::SameLine();
        ImGui::TextDisabled("%d rows%s", R, R >= kMaxRows ? fmt(" (first %d rows)", kMaxRows).c_str() : "");
        // The vertical lines on and off, above the plot: where each joined recording begins, the events.
        // The exported PNG follows them.
        if (session_ && axis_.startS.size() > 1) {
            ImGui::SameLine();
            ImGui::Checkbox("Recording starts", &showJoints_);
            tip("Blue vertical lines where each joined recording begins; also applies to PNG",
                "つないだ記録それぞれの始まりの青い縦線。PNG にも");
        }
        if (!events_.empty()) {
            ImGui::SameLine();
            ImGui::Checkbox("Events", &showEvents_);
            tip("Red vertical lines and triangles at the events", "イベントの赤い縦線と三角");
        }
        const double tMax = double(T_) / fs();
        // the colour bar right of the heatmap 
        const float barW = mode_ == 0 ? 96 * scale_ : 0.f;
        const float plotW = std::max(100.f, ImGui::GetContentRegionAvail().x - barW - (barW > 0 ? ImGui::GetStyle().ItemSpacing.x : 0));
        // a strip above the plot for the events' markers ("the triangles outside the heatmap / graph")
        const bool marks = showEvents_ && !events_.empty();
        const float stripH = marks ? 14 * scale_ : 0.f;
        const float stripY = ImGui::GetCursorScreenPos().y;
        if (marks) ImGui::Dummy(ImVec2(plotW, stripH - ImGui::GetStyle().ItemSpacing.y));
        const float plotH = ImGui::GetContentRegionAvail().y;
        markX_.clear();
        if (ImPlot::BeginPlot("##traces", ImVec2(plotW, plotH), ImPlotFlags_NoLegend | ImPlotFlags_NoMenus)) {
            ImPlot::SetupAxes("Time [s]", nullptr, 0, ImPlotAxisFlags_Invert);
            ImPlot::SetupAxisLimits(ImAxis_X1, 0, tMax, fitNow_ ? ImPlotCond_Always : ImPlotCond_Once);
            ImPlot::SetupAxisLimits(ImAxis_Y1, plotTop(), plotBottom(), dirtyLimits_ || fitNow_ ? ImPlotCond_Always : ImPlotCond_Once);
            dirtyLimits_ = false, fitNow_ = false;
            std::vector<double> pos;
            std::vector<std::string> labels;
            if (R <= 40) {
                for (int r = 0; r < R; ++r) pos.push_back(r * pitch() + 0.5), labels.push_back(rowLabel(rows_[size_t(r)]));
            } else {
                for (const auto& [row, pi] : groups_)
                    pos.push_back(row * pitch()), labels.push_back(pi < 0 ? std::string("all planes") : fmt("plane%d", planeNumber(pi)));
            }
            std::vector<const char*> ls;
            for (const std::string& l : labels) ls.push_back(l.c_str());
            if (!pos.empty()) ImPlot::SetupAxisTicks(ImAxis_Y1, pos.data(), int(pos.size()), ls.data());
            if (mode_ == 0) {
                ImPlot::PlotImage("##heat", ImTextureID(tex_.srv), ImPlotPoint(0, R), ImPlotPoint(tMax, 0));
            } else {
                updateLineView(plotW);
                ImPlotSpec spec;
                spec.LineColor = ImGui::GetStyleColorVec4(ImGuiCol_Text);
                spec.LineWeight = lineWidth_;
                for (int r = 0; r < R; ++r) {
                    if (lineColours_) {
                        float c[3];
                        rowRgb(rows_[size_t(r)], false, c);
                        spec.LineColor = ImVec4(c[0], c[1], c[2], 1.f);
                    }
                    if (r == selRow_) continue;  // last, over its neighbours
                    ImPlot::PlotLine(fmt("##r%d", r).c_str(), lineX_.data(), lineY_.data() + size_t(r) * 2 * lineW_, 2 * lineW_, spec);
                }
                if (selRow_ >= 0 && selRow_ < R) {
                    spec.LineColor = kChosen, spec.LineWeight = lineWidth_ + 1.f;
                    ImPlot::PlotLine("##chosen", lineX_.data(), lineY_.data() + size_t(selRow_) * 2 * lineW_, 2 * lineW_, spec);
                }
            }
            if (mode_ == 0 && selRow_ >= 0 && selRow_ < R) {  // the heatmap's chosen row: a line above and below it
                ImPlotSpec mark;
                mark.LineColor = kChosen;
                for (int k = 0; k < 2; ++k) {
                    const double xs[2] = {0, tMax}, ys[2] = {double(selRow_ + k), double(selRow_ + k)};
                    ImPlot::PlotLine("##chosenrow", xs, ys, 2, mark);
                }
            }
            if (showEvents_ && !events_.empty()) drawEvents();
            for (size_t k = 1; session_ && showJoints_ && k < axis_.startS.size(); ++k) {  // where each joined recording begins
                ImPlotSpec joint;
                joint.LineColor = ImVec4(0.55f, 0.75f, 1.f, 0.9f);
                joint.LineWeight = 1.5f;
                const double xs[2] = {axis_.startS[k], axis_.startS[k]}, ys[2] = {plotTop(), plotBottom()};
                ImPlot::PlotLine("##joint", xs, ys, 2, joint);
            }
            for (size_t g = 1; g < groups_.size(); ++g) {  // the planes apart
                const double y = groups_[g].first * pitch() - gap_ * (mode_ == 1) / 2;
                ImPlotSpec sep;
                sep.LineColor = ImVec4(1, 0.45f, 0.35f, 0.8f);
                const double xs[2] = {0, tMax}, ys[2] = {y, y};
                ImPlot::PlotLine("##sep", xs, ys, 2, sep);
            }
            if (ImPlot::IsPlotHovered()) {
                const ImPlotPoint m = ImPlot::GetPlotMousePos();
                const int r = int(std::floor(m.y / pitch()));
                const int t = int(m.x * fs());
                if (r >= 0 && r < R && t >= 0 && t < T_)
                    ImGui::SetTooltip("%s\n%.2f s: %.4g", rowLabel(rows_[size_t(r)]).c_str(), m.x, values_[size_t(r) * T_ + size_t(t)]);
                // A click (not a drag, which moves the plot) chooses the row; on the chosen row, lets it go.
                // Not a double click's (it fits the view), nor a click in the gap between two rows.
                const float still = 4 * scale_;
                const bool onRow = m.y - r * pitch() <= 1.0;
                if (ImGui::IsMouseReleased(ImGuiMouseButton_Left) && ImGui::GetIO().MouseDragMaxDistanceSqr[0] < still * still &&
                    ImGui::GetIO().MouseClickedLastCount[0] == 1 && onRow && r >= 0 && r < R) {
                    if (r == selRow_) selected_ = false, selRow_ = -1;
                    else selected_ = true, selRow_ = r, selPlane_ = rows_[size_t(r)].plane, selRoi_ = rows_[size_t(r)].roi;
                }
            }
            ImPlot::EndPlot();
        }
        if (marks) {  // ▽ in the strip, the tip just above the plot
            ImDrawList* wl = ImGui::GetWindowDrawList();
            const float s = 6 * scale_, tip = stripY + stripH - 2 * scale_;
            for (float x : markX_) wl->AddTriangleFilled(ImVec2(x - s, tip - 1.6f * s), ImVec2(x + s, tip - 1.6f * s), ImVec2(x, tip), IM_COL32(255, 95, 85, 240));
        }
        if (barW > 0) {
            ImGui::SameLine();
            drawColorbar(valueLabel().c_str(), lo_, hi_, barW, plotH, heatmapLut(), false);
        }
    }
    // The chosen row's plane and ROI ("choose a trace, and its plane and ROI are shown in the side panel"): the plane's
    // mean (or max) image with the ROI's outline, the pixels as large on the sample along x and y (ops.json's
    // um_per_px), and the same image around the ROI below it. A plane's mean row: the image alone.
    void roiPanel() {
        if (selRow_ < 0 || selRow_ >= int(rows_.size())) return;
        const Row& r = rows_[size_t(selRow_)];
        if (r.plane < 0 || r.plane >= int(planes_.size())) return;
        const s2p::PlaneData& d = planes_[size_t(r.plane)].d;
        ImGui::TextUnformatted(rowLabel(r).c_str());
        ImGui::SameLine(std::max(ImGui::GetCursorPosX(), ImGui::GetWindowContentRegionMax().x - ImGui::CalcTextSize("X").x - 2 * ImGui::GetStyle().FramePadding.x));
        if (ImGui::SmallButton("X##roi")) {
            selected_ = false, selRow_ = -1;
            return;
        }
        const bool roi = r.roi >= 0 && r.roi < int(d.stat.size());
        if (roi) {
            const s2p::RoiStat& st = d.stat[size_t(r.roi)];
            const double prob = d.iscell.size() >= size_t(r.roi) * 2 + 2 ? d.iscell[size_t(r.roi) * 2 + 1] : std::nan("");
            ImGui::TextDisabled("%s, x %d y %d, %d px%s", r.cell ? "cell" : "not a cell", st.med[1], st.med[0], st.npix,
                                std::isfinite(prob) ? fmt(", prob %.2f", prob).c_str() : "");
            if (std::isfinite(r.coupling)) {
                ImGui::TextDisabled("population coupling %.3f", r.coupling);
                tip("Its correlation with the mean trace of all the other ROIs shown (of the Signal chosen)", "ほかの全部の ROI の平均の時系列との相関 (Signal で選んだ信号で)");
            }
        }
        ImGui::RadioButton("Mean##roi", &selImage_, 0);
        ImGui::SameLine();
        ImGui::RadioButton("Max##roi", &selImage_, 1);
        const std::vector<float>& img = selImage_ == 1 && d.maxImg.size() == size_t(d.W) * d.H ? d.maxImg : d.meanImg;
        if (d.W <= 0 || d.H <= 0 || img.size() != size_t(d.W) * d.H) {
            ImGui::TextDisabled("No image");
            return;
        }
        const std::array<int, 4> key{r.plane, roi ? r.roi : -1, selImage_, int(planes_.size())};
        if (key != selTexFor_ || !selTex_.srv) {
            selTexFor_ = key;
            std::vector<float> s;
            const size_t step = std::max<size_t>(1, img.size() / 100000);
            for (size_t i = 0; i < img.size(); i += step)
                if (std::isfinite(img[i])) s.push_back(img[i]);
            std::sort(s.begin(), s.end());
            const float lo = s.empty() ? 0.f : s[size_t(0.01 * double(s.size() - 1))], hi = s.empty() ? 1.f : s[size_t(0.999 * double(s.size() - 1))];
            std::vector<uint32_t> rgba(img.size());
            for (size_t i = 0; i < img.size(); ++i) {
                const int v = int(255 * std::clamp((img[i] - lo) / std::max(1e-6f, hi - lo), 0.f, 1.f));
                rgba[i] = IM_COL32(v, v, v, 255);
            }
            if (roi) {  // the outline: the ROI's pixels with a neighbour outside it
                const s2p::RoiStat& st = d.stat[size_t(r.roi)];
                std::vector<uint8_t> in(img.size(), 0);
                for (size_t k = 0; k < st.xpix.size() && k < st.ypix.size(); ++k)
                    if (st.xpix[k] >= 0 && st.xpix[k] < d.W && st.ypix[k] >= 0 && st.ypix[k] < d.H) in[size_t(st.ypix[k]) * d.W + st.xpix[k]] = 1;
                for (int y = 0; y < d.H; ++y)
                    for (int x = 0; x < d.W; ++x) {
                        if (!in[size_t(y) * d.W + x]) continue;
                        const bool edge = x == 0 || y == 0 || x == d.W - 1 || y == d.H - 1 || !in[size_t(y) * d.W + x - 1] || !in[size_t(y) * d.W + x + 1] ||
                                          !in[size_t(y - 1) * d.W + x] || !in[size_t(y + 1) * d.W + x];
                        if (edge) rgba[size_t(y) * d.W + x] = ImGui::ColorConvertFloat4ToU32(kChosen);
                    }
            }
            selTex_.upload(rgba, d.W, d.H);
        }
        double umX = 1, umY = 1;
        bool um = false;  // the pixel size is given (else pixels)
        if (d.ops.contains("um_per_px") && d.ops["um_per_px"].is_array() && d.ops["um_per_px"].size() == 2 && d.ops["um_per_px"][0].is_number() &&
            d.ops["um_per_px"][1].is_number())
            umY = d.ops["um_per_px"][0].get<double>(), umX = d.ops["um_per_px"][1].get<double>(), um = true;
        if (!(umX > 0) || !(umY > 0)) umX = umY = 1, um = false;
        const ImVec2 avail = ImGui::GetContentRegionAvail();
        const double sx = d.W * umX, sy = d.H * umY;  // the image on the sample
        float w = avail.x, h = float(w * sy / sx);
        const float most = roi ? avail.y * 0.55f : avail.y;
        if (h > most) h = most, w = float(h * sx / sy);
        const ImVec2 p0 = ImGui::GetCursorScreenPos();
        ImGui::Image(ImTextureID(selTex_.srv), ImVec2(w, h));
        if (!roi) return;
        // Around the ROI: 4 times its extent, at least 40 um (40 px without a pixel size) across, square on the sample.
        const s2p::RoiStat& st = d.stat[size_t(r.roi)];
        // (the pixels within the image only, in double, and the half sides at most half the image)
        const auto inX = [&](int v) { return double(std::clamp(v, 0, d.W - 1)); };
        const auto inY = [&](int v) { return double(std::clamp(v, 0, d.H - 1)); };
        double x0 = inX(st.med[1]), x1 = x0, y0 = inY(st.med[0]), y1 = y0;
        for (size_t k = 0; k < st.xpix.size() && k < st.ypix.size(); ++k)
            x0 = std::min(x0, inX(st.xpix[k])), x1 = std::max(x1, inX(st.xpix[k])), y0 = std::min(y0, inY(st.ypix[k])), y1 = std::max(y1, inY(st.ypix[k]));
        const double side = std::min({std::max({40.0, 4 * (x1 - x0 + 1) * umX, 4 * (y1 - y0 + 1) * umY}), sx, sy});
        const double hx = std::min(side / umX / 2, d.W / 2.0), hy = std::min(side / umY / 2, d.H / 2.0);  // half the side [px]
        const double cx = std::clamp((x0 + x1 + 1) / 2.0, hx, d.W - hx), cy = std::clamp((y0 + y1 + 1) / 2.0, hy, d.H - hy);
        ImDrawList* dl = ImGui::GetWindowDrawList();
        dl->AddRect(ImVec2(p0.x + float((cx - hx) / d.W) * w, p0.y + float((cy - hy) / d.H) * h),
                    ImVec2(p0.x + float((cx + hx) / d.W) * w, p0.y + float((cy + hy) / d.H) * h), ImGui::ColorConvertFloat4ToU32(kChosen));
        // Each pixel's correlation with the ROI's trace (of the whole field of view, in every plane), under
        // the zoomed image: made when its button is pressed (the recording's frames are read again), for the ROI chosen then.
        const bool mine = corr_ && corr_->plane == r.plane && corr_->roi == r.roi && corr_->out == outDir_;
        const int cst = mine ? corr_->state.load() : 0;
        const bool maps = mine && cst == 2 && !corr_->r.empty();
        const ImVec2 left = ImGui::GetContentRegionAvail();
        const float lineH = ImGui::GetTextLineHeightWithSpacing(), rowH = ImGui::GetFrameHeightWithSpacing();
        // (with the maps under it, the zoomed image a third of what is left: the maps scroll below)
        const float z = std::max(1.f, std::min(left.x, maps ? left.y * 0.33f : left.y - lineH - rowH - (mine ? lineH : 0.f)));
        ImGui::Image(ImTextureID(selTex_.srv), ImVec2(z, z), ImVec2(float((cx - hx) / d.W), float((cy - hy) / d.H)),
                     ImVec2(float((cx + hx) / d.W), float((cy + hy) / d.H)));
        ImGui::TextDisabled("%.0f x %.0f %s", side, side, um ? "µm" : "px");
        if (mine && cst == 1) {
            const int total = corr_->prog.total.load();
            ImGui::ProgressBar(total ? float(corr_->prog.done.load()) / float(total) : -1.f * float(ImGui::GetTime()), ImVec2(-1, 0), corr_->prog.stage().c_str());
        } else {
            if (ImGui::Button("Correlation map", ImVec2(-1, 0))) startCorrMap(r.plane, r.roi);
            tip("Each pixel's correlation (Pearson's r) with this ROI's trace, over the whole field of view of every plane: the recording's frames are read again, motion-corrected as the result was made\n"
                "(every frame up to 6000, else evenly spaced ones). The ROI's trace is the mean of its pixels, weighted as in the result, in those frames.\n"
                "Red: the pixel goes with the ROI; blue: against it; white: neither. The ROI's own pixels are one red patch; other cells or processes that are active with it show elsewhere, in its plane or another.",
                "各画素とこの ROI の時系列の相関 (ピアソンの r) を、全部の plane の視野全体について出す。記録のフレームをもう一度読む (結果を作ったときと同じ揺れ補正で。\n"
                "6000 フレームまでは全部、それより多ければ等間隔に間引く)。ROI の時系列は、そのフレームでの ROI の画素の平均 (結果と同じ重み)。\n"
                "赤: ROI と一緒に動く画素、青: 逆に動く画素、白: どちらでもない。ROI 自身の画素は赤いかたまりになり、一緒に活動するほかの細胞や突起は、同じ plane やほかの plane の別の場所に出る");
        }
        if (mine && cst == 3 && !corr_->err.empty()) ImGui::TextColored(kWarn, "%s", corr_->err.c_str());
        if (maps) {  // the map in a floating window of its own 
            if (ImGui::Button("View", ImVec2(-1, 0))) corrView_ = true, corrViewPlane_ = corr_->srcPlane;
            tip("The map in a floating window: larger, with turbo or RdBu colours, blended with the mean image, and saved from there",
                "マップを別の小さいウィンドウに出す: 大きく見られ、色を turbo / RdBu から選び、平均像と重ねられ、そこから保存できる");
        }
        if (corrView_ && corr_ && corr_->out == loadedDir_ && loadedDir_ == outDir_ && corr_->state.load() == 2 && !corr_->r.empty()) corrViewWindow(sx, sy);
        if (maps) {
            const int P = std::min(int(corr_->r.size()), int(kMaxCorr)), cw = corr_->W, chh = corr_->H;
            const size_t cpx = size_t(cw) * chh;
            if (corrTexFor_ != corr_.get()) {  // the maps as pictures, once
                corrTexFor_ = corr_.get();
                std::vector<uint8_t> in(cpx, 0);  // the ROI's pixels (its own plane)
                for (size_t k = 0; k < st.xpix.size() && k < st.ypix.size(); ++k)
                    if (st.xpix[k] >= 0 && st.xpix[k] < cw && st.ypix[k] >= 0 && st.ypix[k] < chh) in[size_t(st.ypix[k]) * cw + st.xpix[k]] = 1;
                // r from -m to m: m the 99.9th percentile of |r| outside the ROI, over every plane (at least 0.1), so
                // that what goes with the ROI elsewhere is seen and the ROI itself, far above it, does not set the scale
                std::vector<float> mags;
                for (int k = 0; k < P; ++k) {
                    const size_t step = std::max<size_t>(1, cpx * size_t(P) / 400000);
                    for (size_t i = 0; i < cpx; i += step)
                        if (!(k == corr_->srcPlane && in[i]) && std::isfinite(corr_->r[size_t(k)][i])) mags.push_back(std::fabs(corr_->r[size_t(k)][i]));
                }
                float m = 0.1f;
                if (!mags.empty()) {
                    const size_t q = size_t(0.999 * double(mags.size() - 1));
                    std::nth_element(mags.begin(), mags.begin() + long(q), mags.end());
                    m = std::max(m, mags[q]);
                }
                corrMax_ = m;
                std::vector<uint32_t> rgba(cpx);
                for (int k = 0; k < P; ++k) {
                    const std::vector<float>& rr = corr_->r[size_t(k)];
                    for (size_t i = 0; i < cpx; ++i) {  // RdBu: blue below 0, white at 0, red above 
                        const float v = std::isfinite(rr[i]) ? std::clamp(rr[i] / m, -1.f, 1.f) : 0.f;
                        const uint8_t* cm = cmapdata::kRdBu + 3 * size_t(std::clamp(int((v + 1) * 0.5f * 255 + 0.5f), 0, 255));
                        rgba[i] = IM_COL32(cm[0], cm[1], cm[2], 255);
                    }
                    corrTex_[k].upload(rgba, cw, chh);
                }
            }
            ImGui::TextDisabled("r: blue %.2f, white 0, red %.2f; %d frames", -corrMax_, corrMax_, corr_->frames);
            for (int k = 0; k < P; ++k) {
                if (!corrTex_[k].srv) continue;
                const bool own = k == corr_->srcPlane;
                ImGui::TextUnformatted((size_t(k) < corr_->names.size() ? corr_->names[size_t(k)] : fmt("plane%d", k)).c_str());
                if (own) ImGui::SameLine(), ImGui::TextDisabled("(the ROI's)");
                const float mw = std::max(1.f, ImGui::GetContentRegionAvail().x), mh = float(mw * sy / sx);
                const ImVec2 m0 = ImGui::GetCursorScreenPos();
                ImGui::Image(ImTextureID(corrTex_[k].srv), ImVec2(mw, mh));
                // where the ROI is (the zoomed square), in every plane: what is over or under it too
                // (magenta over black: neither is among RdBu's colours)
                const ImVec2 q0(m0.x + float((cx - hx) / d.W) * mw, m0.y + float((cy - hy) / d.H) * mh), q1(m0.x + float((cx + hx) / d.W) * mw, m0.y + float((cy + hy) / d.H) * mh);
                ImGui::GetWindowDrawList()->AddRect(q0, q1, IM_COL32(0, 0, 0, own ? 255 : 120), 0, 0, 3.f * scale_);
                ImGui::GetWindowDrawList()->AddRect(q0, q1, own ? IM_COL32(255, 0, 255, 255) : IM_COL32(255, 0, 255, 130), 0, 0, 1.5f * scale_);
            }
        }
    }
    // The population coupling map , a floating window: a plane's ROIs among the rows shown, each
    // painted in the colour of its coupling (RdBu or turbo over -m .. m) on the plane's mean image (grey, blended);
    // saved as a PNG (as shown, at the image's pixels) in <results>/post.
    void couplingMapWindow() {
        if (planes_.empty()) return;
        cplPlane_ = std::clamp(cplPlane_, 0, int(planes_.size()) - 1);
        const ImGuiViewport* vp = ImGui::GetMainViewport();
        ImGui::SetNextWindowSize(ImVec2(std::min(760 * scale_, vp->WorkSize.x * 0.6f), std::min(820 * scale_, vp->WorkSize.y * 0.85f)), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + vp->WorkSize.x * 0.28f, vp->WorkPos.y + vp->WorkSize.y * 0.06f), ImGuiCond_FirstUseEver);
        if (!ImGui::Begin("Population coupling##cplview", &cplView_, ImGuiWindowFlags_NoSavedSettings)) return void(ImGui::End());
        const s2pview::LoadedPlane& lp = planes_[size_t(cplPlane_)];
        const s2p::PlaneData& d = lp.d;
        const int W = d.W, H = d.H;
        if (planes_.size() > 1) {
            ImGui::SetNextItemWidth(200 * scale_);
            if (ImGui::BeginCombo("##cplplane", fmt("plane%d  %s", lp.number, d.name.c_str()).c_str())) {
                for (int k = 0; k < int(planes_.size()); ++k)
                    if (ImGui::Selectable(fmt("plane%d  %s", planes_[size_t(k)].number, planes_[size_t(k)].d.name.c_str()).c_str(), k == cplPlane_)) cplPlane_ = k;
                ImGui::EndCombo();
            }
            ImGui::SameLine();
        }
        ImGui::RadioButton("RdBu##cpl", &cplCmap_, 1);
        ImGui::SameLine();
        ImGui::RadioButton("turbo##cpl", &cplCmap_, 0);
        tip("RdBu: blue below 0, white at 0, red above. turbo: blue the lowest, green at 0, red the highest", "RdBu: 0 より下が青、0 が白、上が赤。turbo: いちばん低いところが青、0 が緑、いちばん高いところが赤");
        // the rows of this plane, and the largest |coupling| among all the rows (the colours' range unless one is typed)
        float most = 0;
        int count = 0;
        for (const Row& r : rows_)
            if (r.roi >= 0 && std::isfinite(r.coupling)) most = std::max(most, std::fabs(r.coupling)), count += r.plane == cplPlane_;
        if (!(cplMax_ > 0)) cplMax_ = std::clamp(std::ceil(most * 20) / 20, 0.05f, 1.f);
        ImGui::SameLine(0, 16 * scale_);
        ImGui::SetNextItemWidth(140 * scale_);
        ImGui::DragFloat("##cplmax", &cplMax_, 0.002f, 0.01f, 1.f, "r \xc2\xb1 %.2f", ImGuiSliderFlags_AlwaysClamp);
        tip("The colours' range: coupling from minus this to plus this (double-click to type)", "色の幅: coupling がこの値のマイナスからプラスまで (ダブルクリックで数字を打てる)");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(150 * scale_);
        ImGui::SliderFloat("##cplblend", &cplBlend_, 0.f, 1.f, "Mean image %.2f", ImGuiSliderFlags_AlwaysClamp);
        tip("How much of the mean image shows through the ROIs: 0 the ROIs in full colour, 1 the mean image alone", "ROI の下の平均像をどれだけ見せるか: 0 で ROI を色だけで、1 で平均像だけ");
        ImGui::SameLine();
        const bool save = ImGui::Button("Save##cpl");
        tip("Save what is shown as a PNG (the image's pixels) and transparent *_colorbar.png in the results' post folder; the values are in rows.csv (Export, NPY)",
            "いま出している図の PNG (像の画素のまま) と背景透過 *_colorbar.png を、結果の post フォルダに保存する。値は rows.csv (Export の NPY) に入る");
        {
            const char* cbarCols[] = {"Black", "White"};
            const float cw = 68.f * scale_;
            gui::sameLineIfFits(cw);
            ImGui::SetNextItemWidth(cw);
            ImGui::Combo("##cplcbartext", &cbarText_, cbarCols, 2);
            tip("Tick and label color in exported transparent colorbar PNG",
                "背景透過カラーバー PNG の目盛・文字色");
        }
        const size_t px = size_t(std::max(0, W)) * size_t(std::max(0, H));
        if (px == 0 || d.meanImg.size() != px) {
            ImGui::TextDisabled("No image");
            return void(ImGui::End());
        }
        const char* signals[] = {"F", "Fneu", "F - c Fneu", "F - F0", "dF/F", "Spikes"};
        const std::string key = fmt("%p|%d|%d|%.4f|%.4f|%zu|%d|%d|%d", static_cast<const void*>(rows_.data()), cplPlane_, cplCmap_, cplMax_, cplBlend_, rows_.size(), o_.signal, which_, sort_);
        if (key != cplKey_ || !cplTex_.srv) {
            cplKey_ = key;
            std::vector<float> v;
            const size_t step = std::max<size_t>(1, px / 100000);
            for (size_t i = 0; i < px; i += step)
                if (std::isfinite(d.meanImg[i])) v.push_back(d.meanImg[i]);
            std::sort(v.begin(), v.end());
            const float lo = v.empty() ? 0.f : v[size_t(0.01 * double(v.size() - 1))], hi = v.empty() ? 1.f : v[size_t(0.999 * double(v.size() - 1))];
            cplRgba_.assign(px, 0);
            for (size_t i = 0; i < px; ++i) {
                const int g = int(255 * std::clamp((d.meanImg[i] - lo) / std::max(1e-6f, hi - lo), 0.f, 1.f) * 0.6f);  // (dimmed: the ROIs stand out)
                cplRgba_[i] = IM_COL32(g, g, g, 255);
            }
            const uint8_t* table = cplCmap_ == 0 ? cmapdata::kTurbo : cmapdata::kRdBu;
            for (const Row& r : rows_) {  // (in the rows' order: with Sort Coupling, the weakest last, on top where ROIs overlap)
                if (r.plane != cplPlane_ || r.roi < 0 || r.roi >= int(d.stat.size()) || !std::isfinite(r.coupling)) continue;
                const s2p::RoiStat& st = d.stat[size_t(r.roi)];
                const float t = std::clamp(r.coupling / std::max(1e-6f, cplMax_), -1.f, 1.f);
                const uint8_t* cm = table + 3 * size_t(std::clamp(int((t + 1) * 0.5f * 255 + 0.5f), 0, 255));
                for (size_t k = 0; k < st.xpix.size() && k < st.ypix.size(); ++k) {
                    const int x = st.xpix[k], y = st.ypix[k];
                    if (x < 0 || x >= W || y < 0 || y >= H) continue;
                    const uint32_t under = cplRgba_[size_t(y) * W + x];
                    const float g = float(under & 0xFF), b = cplBlend_;
                    cplRgba_[size_t(y) * W + x] = IM_COL32(int(cm[0] * (1 - b) + g * b), int(cm[1] * (1 - b) + g * b), int(cm[2] * (1 - b) + g * b), 255);
                }
            }
            cplTex_.upload(cplRgba_, W, H);
        }
        if (save && cplRgba_.size() == px) {
            std::error_code ec;
            const fs::path dir = fs::u8path(outDir_) / "post";
            fs::create_directories(dir, ec);
            const std::string base = fmt("coupling_plane%d_%s", lp.number, o_.signal == 5 ? "spikes" : o_.signal == 4 ? "dff" : "signal");
            std::vector<uint8_t> rgb(px * 3);
            for (size_t i = 0; i < px; ++i)
                rgb[3 * i] = uint8_t(cplRgba_[i] & 0xFF), rgb[3 * i + 1] = uint8_t((cplRgba_[i] >> 8) & 0xFF), rgb[3 * i + 2] = uint8_t((cplRgba_[i] >> 16) & 0xFF);
            const bool okPng = !ec && writePng(dir / fs::u8path(base + ".png"), rgb.data(), W, H, 3);
            const bool okBar = !ec && saveColorbarPng(dir / fs::u8path(base + "_colorbar.png"), -cplMax_, cplMax_,
                                                      cplCmap_ == 0 ? cmapdata::kTurbo : cmapdata::kRdBu, "r", true);
            cplSaved_ = okPng && okBar ? "Saved: " + (dir / fs::u8path(base + ".png")).u8string() + ", _colorbar.png" : "Cannot write: " + dir.u8string();
            errorlog::write("neo2p-view", "post-process: population coupling map " + cplSaved_);
        }
        ImGui::TextDisabled("%d ROIs of plane%d; coupling of %s with the mean of the other %zu ROIs shown; largest |r| %.2f%s%s", count, lp.number,
                            signals[std::clamp(o_.signal, 0, 5)], rows_.empty() ? size_t(0) : rows_.size() - 1, most, cplSaved_.empty() ? "" : "; ", cplSaved_.c_str());
        if (cplTex_.srv) {
            double ux = 1, uy = 1;
            if (d.ops.contains("um_per_px") && d.ops["um_per_px"].is_array() && d.ops["um_per_px"].size() == 2 && d.ops["um_per_px"][0].is_number() && d.ops["um_per_px"][1].is_number())
                uy = d.ops["um_per_px"][0].get<double>(), ux = d.ops["um_per_px"][1].get<double>();
            if (!(ux > 0) || !(uy > 0)) ux = uy = 1;
            const double sx = W * ux, sy = H * uy;
            const ImVec2 av = ImGui::GetContentRegionAvail();
            const float cbarW = 78.f * scale_, cbarGap = 6.f * scale_;
            const float imgAvailX = std::max(32.f, av.x - cbarW - cbarGap);
            float w = imgAvailX, h = float(w * sy / sx);
            if (h > av.y && av.y > 1) h = av.y, w = float(h * sx / sy);
            ImGui::Image(ImTextureID(cplTex_.srv), ImVec2(w, h));
            ImGui::SameLine(0, cbarGap);
            drawColorbar("r", -cplMax_, cplMax_, cbarW, std::max(60.f * scale_, h),
                         cplCmap_ == 0 ? cmapdata::kTurbo : cmapdata::kRdBu, true);
        }
        ImGui::End();
    }
    // A cluster's colour: k-means a fixed palette (tab10, then hues), Rastermap-style turbo along its line
    void clusterColour(int label, float position, uint8_t rgb[3]) const {
        static const uint8_t tab10[10][3] = {{31, 119, 180}, {255, 127, 14}, {44, 160, 44}, {214, 39, 40}, {148, 103, 189},
                                             {140, 86, 75},  {227, 119, 194}, {127, 127, 127}, {188, 189, 34}, {23, 190, 207}};
        if (cluMethod_ == 1) {
            const uint8_t* c = cmapdata::kTurbo + 3 * size_t(std::clamp(int(position * 255 + 0.5f), 0, 255));
            rgb[0] = c[0], rgb[1] = c[1], rgb[2] = c[2];
        } else if (label < 10) {
            rgb[0] = tab10[label][0], rgb[1] = tab10[label][1], rgb[2] = tab10[label][2];
        } else {  // golden-ratio hues
            const float h = std::fmod(0.11f + 0.618034f * float(label), 1.f) * 6.f;
            const int i = int(h);
            const float f = h - float(i), v = 230.f, s = 0.75f, p = v * (1 - s), q = v * (1 - s * f), t = v * (1 - s * (1 - f));
            const float r[6] = {v, q, p, p, t, v}, g[6] = {t, v, v, q, p, p}, b[6] = {p, p, t, v, v, q};
            rgb[0] = uint8_t(r[i % 6]), rgb[1] = uint8_t(g[i % 6]), rgb[2] = uint8_t(b[i % 6]);
        }
    }
    // The cluster map , a floating window: the rows shown (every plane's, together) grouped by their
    // traces (cluster.h: k-means or a Rastermap-style order), a plane's ROIs painted in their cluster's colour over its
    // mean or max image; saved as a PNG and clusters.csv in <results>/post.
    void clusterMapWindow() {
        if (planes_.empty()) return;
        cluPlane_ = std::clamp(cluPlane_, 0, int(planes_.size()) - 1);
        const ImGuiViewport* vp = ImGui::GetMainViewport();
        ImGui::SetNextWindowSize(ImVec2(std::min(760 * scale_, vp->WorkSize.x * 0.6f), std::min(860 * scale_, vp->WorkSize.y * 0.85f)), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + vp->WorkSize.x * 0.30f, vp->WorkPos.y + vp->WorkSize.y * 0.08f), ImGuiCond_FirstUseEver);
        if (!ImGui::Begin("Cluster map##cluview", &cluView_, ImGuiWindowFlags_NoSavedSettings)) return void(ImGui::End());
        const s2pview::LoadedPlane& lp = planes_[size_t(cluPlane_)];
        const s2p::PlaneData& d = lp.d;
        const int W = d.W, H = d.H;
        if (planes_.size() > 1) {
            ImGui::SetNextItemWidth(200 * scale_);
            if (ImGui::BeginCombo("##cluplane", fmt("plane%d  %s", lp.number, d.name.c_str()).c_str())) {
                for (int k = 0; k < int(planes_.size()); ++k)
                    if (ImGui::Selectable(fmt("plane%d  %s", planes_[size_t(k)].number, planes_[size_t(k)].d.name.c_str()).c_str(), k == cluPlane_)) cluPlane_ = k;
                ImGui::EndCombo();
            }
            ImGui::SameLine();
        }
        ImGui::RadioButton("k-means##clu", &cluMethod_, 0);
        tip("k-means on the rows' principal components (at most 32; each row z-scored over at most 1000 time bins). k-means++ start, the best of 5;\n"
            "the same rows give the same clusters. Clusters numbered by size (0 the largest)",
            "行の主成分 (最大 32。各行を最大 1000 の時間ビンで z-score) に k-means。k-means++ で始め、5 回のうち一番よいもの。\n"
            "同じ行なら同じクラスタになる。クラスタの番号は大きい順 (0 が最大)");
        ImGui::SameLine();
        ImGui::RadioButton("Rastermap-style##clu", &cluMethod_, 1);
        tip("Many k-means clusters ordered along one line so that neighbours are alike (cosine of the centroids; a greedy chain, then 2-opt),\n"
            "coloured by their place on the line (turbo). After the idea of Rastermap (Stringer et al.), not that algorithm itself",
            "多めの k-means クラスタを、隣どうしが似るように 1 本の線に並べる (重心のコサイン類似度。貪欲に繋いでから 2-opt)。\n"
            "線上の位置の色 (turbo) で塗る。Rastermap (Stringer et al.) の考え方に倣ったもので、Rastermap そのものではない");
        ImGui::SameLine(0, 16 * scale_);
        int& k = cluMethod_ == 0 ? cluK_ : cluKr_;
        ImGui::SetNextItemWidth(120 * scale_);
        ImGui::SliderInt("##cluk", &k, 2, cluMethod_ == 0 ? 20 : 100, "Clusters %d", ImGuiSliderFlags_AlwaysClamp);
        ImGui::SameLine();
        const char* signals[] = {"F", "Fneu", "F - c Fneu", "F - F0", "dF/F", "Spikes"};
        const std::string want = fmt("%llu|%zu|%d|%d|%d|%d|%d", (unsigned long long)valuesGen_, rows_.size(), T_, o_.signal, cluMethod_, k, sort_);
        const bool current = want == cluFor_ && cluRes_.label.size() == rows_.size();
        if (ImGui::Button(current ? "Recompute##clu" : "Compute##clu")) {
            std::string err;
            const int R = int(rows_.size());
            neo2p::cluster::Result res;
            const bool ok = cluMethod_ == 0 ? neo2p::cluster::kmeans(values_, R, T_, std::min(k, R), res, err)
                                            : neo2p::cluster::rastermapStyle(values_, R, T_, std::min(k, R), res, err);
            if (ok) cluRes_ = std::move(res), cluFor_ = want, cluErr_.clear(), cluKey_.clear(), cluSaved_.clear();
            else cluErr_ = err;
            errorlog::write("neo2p-view", fmt("post-process: cluster map %s, %d clusters of %d rows: %s", cluMethod_ ? "Rastermap-style" : "k-means", k, R, ok ? "done" : err.c_str()));
        }
        tip("Group the rows shown now (every plane's together)", "いま表示している行 (全部の平面をまとめて) を分ける");
        ImGui::RadioButton("Mean##clu", &cluImage_, 0);
        ImGui::SameLine();
        ImGui::RadioButton("Max##clu", &cluImage_, 1);
        ImGui::SameLine();
        ImGui::SetNextItemWidth(150 * scale_);
        ImGui::SliderFloat("##clublend", &cluBlend_, 0.f, 1.f, "Image %.2f", ImGuiSliderFlags_AlwaysClamp);
        tip("How much of the image shows through the ROIs: 0 the ROIs in full colour, 1 the image alone", "ROI の下の像をどれだけ見せるか: 0 で ROI を色だけで、1 で像だけ");
        ImGui::SameLine();
        ImGui::BeginDisabled(!current);
        const bool save = ImGui::Button("Save##clu");
        ImGui::EndDisabled();
        tip("Save what is shown as a PNG (the image's pixels) and clusters.csv (plane, ROI #, cluster, position) in the results' post folder",
            "いま出している図の PNG (像の画素のまま) と clusters.csv (平面、ROI 番号、クラスタ、位置) を、結果の post フォルダに保存する");
        if (!cluErr_.empty()) ImGui::TextColored(ImVec4(1, 0.45f, 0.35f, 1), "%s", cluErr_.c_str());
        if (!current) {
            ImGui::TextDisabled(cluRes_.label.empty() ? "Press Compute to group the %zu rows shown (%s)" : "The rows or settings changed: press Compute (%zu rows, %s)",
                                rows_.size(), signals[std::clamp(o_.signal, 0, 5)]);
            return void(ImGui::End());
        }
        const size_t px = size_t(std::max(0, W)) * size_t(std::max(0, H));
        const std::vector<float>& img = cluImage_ == 1 && d.maxImg.size() == px ? d.maxImg : d.meanImg;
        if (px == 0 || img.size() != px) {
            ImGui::TextDisabled("No image");
            return void(ImGui::End());
        }
        const std::string key = fmt("%s|%d|%d|%.4f", cluFor_.c_str(), cluPlane_, cluImage_, cluBlend_);
        if (key != cluKey_ || !cluTex_.srv) {
            cluKey_ = key;
            std::vector<float> v;
            const size_t step = std::max<size_t>(1, px / 100000);
            for (size_t i = 0; i < px; i += step)
                if (std::isfinite(img[i])) v.push_back(img[i]);
            std::sort(v.begin(), v.end());
            const float lo = v.empty() ? 0.f : v[size_t(0.01 * double(v.size() - 1))], hi = v.empty() ? 1.f : v[size_t(0.999 * double(v.size() - 1))];
            cluRgba_.assign(px, 0);
            for (size_t i = 0; i < px; ++i) {
                const int g = int(255 * std::clamp((img[i] - lo) / std::max(1e-6f, hi - lo), 0.f, 1.f) * 0.6f);
                cluRgba_[i] = IM_COL32(g, g, g, 255);
            }
            for (size_t r = 0; r < rows_.size(); ++r) {
                const Row& row = rows_[r];
                const int l = cluRes_.label[r];
                if (row.plane != cluPlane_ || row.roi < 0 || row.roi >= int(d.stat.size()) || l < 0) continue;
                uint8_t c[3];
                clusterColour(l, cluRes_.position[r], c);
                const s2p::RoiStat& st = d.stat[size_t(row.roi)];
                for (size_t q = 0; q < st.xpix.size() && q < st.ypix.size(); ++q) {
                    const int x = st.xpix[q], y = st.ypix[q];
                    if (x < 0 || x >= W || y < 0 || y >= H) continue;
                    const float g = float(cluRgba_[size_t(y) * W + x] & 0xFF), b = cluBlend_;
                    cluRgba_[size_t(y) * W + x] = IM_COL32(int(c[0] * (1 - b) + g * b), int(c[1] * (1 - b) + g * b), int(c[2] * (1 - b) + g * b), 255);
                }
            }
            cluTex_.upload(cluRgba_, W, H);
        }
        if (save && cluRgba_.size() == px) {
            std::error_code ec;
            const fs::path dir = fs::u8path(outDir_) / "post";
            fs::create_directories(dir, ec);
            const std::string base = fmt("clusters_%s%d_plane%d", cluMethod_ ? "rastermap_style" : "kmeans", cluRes_.clusters, lp.number);
            std::vector<uint8_t> rgb(px * 3);
            for (size_t i = 0; i < px; ++i)
                rgb[3 * i] = uint8_t(cluRgba_[i] & 0xFF), rgb[3 * i + 1] = uint8_t((cluRgba_[i] >> 8) & 0xFF), rgb[3 * i + 2] = uint8_t((cluRgba_[i] >> 16) & 0xFF);
            bool ok = !ec && writePng(dir / fs::u8path(base + ".png"), rgb.data(), W, H, 3);
            std::ofstream csv(dir / fs::u8path(fmt("clusters_%s%d.csv", cluMethod_ ? "rastermap_style" : "kmeans", cluRes_.clusters)));
            csv << "plane,roi,cluster,position\n";
            for (size_t r = 0; r < rows_.size(); ++r)
                if (rows_[r].roi >= 0)
                    csv << planes_[size_t(rows_[r].plane)].number << ',' << rows_[r].roi << ',' << cluRes_.label[r] << ','
                        << (std::isfinite(cluRes_.position[r]) ? fmt("%.6f", cluRes_.position[r]) : std::string()) << '\n';
            ok = ok && bool(csv);
            cluSaved_ = ok ? "Saved: " + (dir / fs::u8path(base + ".png")).u8string() + ", clusters csv" : "Cannot write: " + dir.u8string();
            errorlog::write("neo2p-view", "post-process: cluster map " + cluSaved_);
        }
        int count = 0;
        for (const Row& r : rows_) count += r.plane == cluPlane_ && r.roi >= 0;
        ImGui::TextDisabled("%d ROIs of plane%d; %d clusters of %zu rows (%s, %d components)%s%s", count, lp.number, cluRes_.clusters, rows_.size(),
                            signals[std::clamp(o_.signal, 0, 5)], cluRes_.dims, cluSaved_.empty() ? "" : "; ", cluSaved_.c_str());
        if (cluTex_.srv) {
            double ux = 1, uy = 1;
            if (d.ops.contains("um_per_px") && d.ops["um_per_px"].is_array() && d.ops["um_per_px"].size() == 2 && d.ops["um_per_px"][0].is_number() && d.ops["um_per_px"][1].is_number())
                uy = d.ops["um_per_px"][0].get<double>(), ux = d.ops["um_per_px"][1].get<double>();
            if (!(ux > 0) || !(uy > 0)) ux = uy = 1;
            const double sx = W * ux, sy = H * uy;
            const ImVec2 av = ImGui::GetContentRegionAvail();
            const float legendW = 110.f * scale_, gap = 6.f * scale_;
            float w = std::max(32.f, av.x - legendW - gap), h = float(w * sy / sx);
            if (h > av.y && av.y > 1) h = av.y, w = float(h * sx / sy);
            ImGui::Image(ImTextureID(cluTex_.srv), ImVec2(w, h));
            ImGui::SameLine(0, gap);
            if (cluMethod_ == 1) drawColorbar("line", 0, 1, 78.f * scale_, std::max(60.f * scale_, h), cmapdata::kTurbo);
            else {  // a swatch and the size of each cluster (all planes)
                ImGui::BeginChild("##clulegend", ImVec2(legendW, h));
                std::vector<int> size(size_t(cluRes_.clusters), 0);
                for (int l : cluRes_.label)
                    if (l >= 0) ++size[size_t(l)];
                for (int c = 0; c < cluRes_.clusters; ++c) {
                    uint8_t rgb[3];
                    clusterColour(c, 0, rgb);
                    const ImVec2 p = ImGui::GetCursorScreenPos();
                    const float s = ImGui::GetTextLineHeight();
                    ImGui::GetWindowDrawList()->AddRectFilled(p, ImVec2(p.x + s, p.y + s), IM_COL32(rgb[0], rgb[1], rgb[2], 255));
                    ImGui::Dummy(ImVec2(s, s));
                    ImGui::SameLine();
                    ImGui::Text("%d  (%d)", c, size[size_t(c)]);
                }
                ImGui::EndChild();
            }
        }
        ImGui::End();
    }
    // The correlation map in a floating window: a plane of it, in turbo or RdBu (blue low, red high)
    // over -m .. m, blended with that plane's mean image, saved as a PNG (as shown, at the image's pixels) and a npy
    // (r, H x W float32) in <results>/post. sx, sy: the image's size on the sample (its aspect).
    void corrViewWindow(double sx, double sy) {
        const CorrJob& c = *corr_;
        const int P = std::min(int(c.r.size()), int(kMaxCorr)), W = c.W, H = c.H;
        if (P <= 0 || W <= 0 || H <= 0) return;
        if (P <= 1) corrViewPlane_ = 0;
        else corrViewPlane_ = std::clamp(corrViewPlane_, -1, P - 1);
        const bool allPlanes = P > 1 && corrViewPlane_ < 0;
        if (corrViewFor_ != &c) corrViewFor_ = &c, corrViewMax_ = corrMax_, corrViewKey_.clear(), corrSaved_.clear();
        const ImGuiViewport* vp = ImGui::GetMainViewport();
        ImGui::SetNextWindowSize(ImVec2(std::min(760 * scale_, vp->WorkSize.x * 0.6f), std::min(820 * scale_, vp->WorkSize.y * 0.85f)), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + vp->WorkSize.x * 0.25f, vp->WorkPos.y + vp->WorkSize.y * 0.08f), ImGuiCond_FirstUseEver);
        if (!ImGui::Begin("Correlation map##corrview", &corrView_, ImGuiWindowFlags_NoSavedSettings)) return void(ImGui::End());
        const auto planeName = [&](int k) {
            return k >= 0 && size_t(k) < c.names.size() ? c.names[size_t(k)] : fmt("plane%d", k);
        };
        const std::string pname = allPlanes ? std::string("All planes") : planeName(corrViewPlane_);
        if (P > 1) {
            ImGui::SetNextItemWidth(200 * scale_);
            if (ImGui::BeginCombo("##corrplane", pname.c_str())) {
                if (ImGui::Selectable("All planes", corrViewPlane_ < 0)) corrViewPlane_ = -1;
                for (int k = 0; k < P; ++k)
                    if (ImGui::Selectable(planeName(k).c_str(), k == corrViewPlane_)) corrViewPlane_ = k;
                ImGui::EndCombo();
            }
            ImGui::SameLine();
        }
        ImGui::RadioButton("turbo##corr", &corrCmap_, 0);
        ImGui::SameLine();
        ImGui::RadioButton("RdBu##corr", &corrCmap_, 1);
        tip("RdBu: blue below 0, white at 0, red above. turbo: blue the lowest, green at 0, red the highest", "RdBu: 0 より下が青、0 が白、上が赤。turbo: いちばん低いところが青、0 が緑、いちばん高いところが赤");
        ImGui::SameLine(0, 16 * scale_);
        ImGui::SetNextItemWidth(140 * scale_);
        ImGui::DragFloat("##corrmax", &corrViewMax_, 0.002f, 0.01f, 1.f, "r ± %.2f", ImGuiSliderFlags_AlwaysClamp);
        tip("The colours' range: r from minus this to plus this (double-click to type)", "色の幅: r がこの値のマイナスからプラスまで (ダブルクリックで数字を打てる)");
        ImGui::SameLine();
        {
            const char* bgs[] = {"None", "Mean", "Max"};
            ImGui::SetNextItemWidth(70 * scale_);
            ImGui::Combo("##corrbg", &corrBg_, bgs, 3);
            tip("Background image under the map: None (black), the plane's mean image, or its max projection",
                "マップの下に置く背景画像: None (黒)、その plane の平均像、最大投射像");
            ImGui::SameLine();
        }
        ImGui::BeginDisabled(corrBg_ == 0);
        ImGui::SetNextItemWidth(150 * scale_);
        ImGui::SliderFloat("##corrblend", &corrBlend_, 0.f, 1.f, corrBg_ == 2 ? "Max image %.2f" : "Mean image %.2f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::EndDisabled();
        tip("Blended with the background image: 0 the map alone, 1 the background alone", "背景画像と重ねる: 0 でマップだけ、1 で背景画像だけ");
        ImGui::SameLine();
        {  // the ROI mask: the map only inside the ROIs, nothing of it outside them
            const char* areas[] = {"Whole map", "Inside cells", "Inside all ROIs"};
            ImGui::SetNextItemWidth(130 * scale_);
            ImGui::Combo("##corrarea", &corrArea_, areas, 3);
            tip("ROI mask. Whole map: every pixel in its colour. Inside cells / all ROIs: the map only on the pixels of that plane's cells (or of all its ROIs); outside them the map is fully transparent,\n"
                "so only the mean image shows there (black when the plane has none).",
                "ROI マスク。Whole map: 全部の画素に色を付ける。Inside cells / all ROIs: その plane の細胞 (または全部の ROI) の画素にだけマップを出す。その外ではマップを完全に透明にして、\n"
                "平均像だけを見せる (その plane の平均像がなければ黒)");
            ImGui::SameLine();
        }
        {  // which ROIs' outlines are drawn 
            const char* masks[] = {"No ROIs", "Seed ROI", "Seed + cells", "Seed + all ROIs"};
            ImGui::SetNextItemWidth(130 * scale_);
            ImGui::Combo("##corrmask", &corrMask_, masks, 4);
            tip("The ROIs outlined on the map. Seed ROI: the one the map is of, in magenta with a ring round it (its own plane; in another plane only the ring, where it would be).\n"
                "Cells / all ROIs: that plane's, thin (black on RdBu, white on turbo).",
                "マップに輪郭を描く ROI。Seed ROI: このマップのもとの ROI を、マゼンタの輪郭とそれを囲む輪で (ROI のある plane で。ほかの plane では、その位置に輪だけ)。\n"
                "Cells / all ROIs: その plane の ROI を細い線で (RdBu では黒、turbo では白)");
        }
        ImGui::SameLine();
        const bool save = ImGui::Button("Save##corr");
        tip("Save what is shown as a PNG (the image's pixels; tiled grid for All planes), transparent *_colorbar.png, and r as a npy (float32, rows x columns, or planes x rows x columns for All planes), in the results' post folder",
            "いま出している図の PNG (像の画素のまま、All planes ではタイル配置)、背景透過 *_colorbar.png、r の npy (float32、行 x 列、All planes では plane x 行 x 列) を結果の post フォルダに保存する");
        {
            const char* cbarCols[] = {"Black", "White"};
            const float cw = 68.f * scale_;
            gui::sameLineIfFits(cw);
            ImGui::SetNextItemWidth(cw);
            ImGui::Combo("##corrcbartext", &cbarText_, cbarCols, 2);
            tip("Tick and label color in exported transparent colorbar PNG",
                "背景透過カラーバー PNG の目盛・文字色");
        }
        // The picture, made again when what it is of changes
        const std::string key = fmt("%p|%d|%d|%.4f|%.4f|%d|%d|%d", static_cast<const void*>(&c), corrViewPlane_, corrCmap_, corrViewMax_, corrBlend_, corrMask_, corrArea_, corrBg_);
        const size_t px = size_t(W) * H;
        const int first = allPlanes ? 0 : corrViewPlane_;
        const int last = allPlanes ? P - 1 : corrViewPlane_;
        bool texReady = int(corrViewRgba_.size()) == P;
        if (texReady) {
            for (int k = first; k <= last; ++k)
                if (!corrViewTex_[k].srv || corrViewRgba_[size_t(k)].size() != px) { texReady = false; break; }
        }
        if (key != corrViewKey_ || !texReady) {
            corrViewKey_ = key;
            corrViewRgba_.resize(size_t(P));
            const uint8_t* table = corrCmap_ == 0 ? cmapdata::kTurbo : cmapdata::kRdBu;
            const ImU32 thin = corrCmap_ == 1 ? IM_COL32(0, 0, 0, 255) : IM_COL32(255, 255, 255, 255);
            std::vector<uint8_t> in;
            const auto renderPlane = [&](int planeIdx) {
                const std::vector<float>& r = c.r[size_t(planeIdx)];
                if (r.size() != px) return;
                // that plane's mean image, grey between its 1st and 99.9th percentiles (none: black)
                const std::vector<float>* mean = nullptr;
                for (const s2pview::LoadedPlane& lp : planes_) {
                    if (lp.number != planeIdx) continue;
                    if (corrBg_ == 1 && lp.d.meanImg.size() == px) mean = &lp.d.meanImg;
                    if (corrBg_ == 2 && lp.d.maxImg.size() == px &&
                        std::any_of(lp.d.maxImg.begin(), lp.d.maxImg.end(), [](float v) { return v != 0.f; }))
                        mean = &lp.d.maxImg;  // (no max image read: all zeros, shown as None)
                }
                float lo = 0, hi = 1;
                if (mean) {
                    std::vector<float> v;
                    const size_t step = std::max<size_t>(1, px / 100000);
                    for (size_t i = 0; i < px; i += step)
                        if (std::isfinite((*mean)[i])) v.push_back((*mean)[i]);
                    std::sort(v.begin(), v.end());
                    if (!v.empty()) lo = v[size_t(0.01 * double(v.size() - 1))], hi = v[size_t(0.999 * double(v.size() - 1))];
                }
                const float b = mean ? corrBlend_ : 0.f;
                // The ROI mask: the pixels of the plane's cells (or all its ROIs); outside them nothing of the map
                std::vector<uint8_t> inside;
                if (corrArea_ > 0) {
                    inside.assign(px, 0);
                    for (const s2pview::LoadedPlane& lp : planes_) {
                        if (lp.number != planeIdx || lp.d.W != W || lp.d.H != H) continue;
                        for (size_t i = 0; i < lp.d.stat.size(); ++i) {
                            const bool cell = lp.d.iscell.size() > 2 * i && lp.d.iscell[2 * i] > 0.5;
                            if (corrArea_ == 1 && !cell) continue;
                            const s2p::RoiStat& st = lp.d.stat[i];
                            for (size_t k = 0; k < st.xpix.size() && k < st.ypix.size(); ++k)
                                if (st.xpix[k] >= 0 && st.xpix[k] < W && st.ypix[k] >= 0 && st.ypix[k] < H) inside[size_t(st.ypix[k]) * W + st.xpix[k]] = 1;
                        }
                    }
                }
                std::vector<uint32_t>& rgba = corrViewRgba_[size_t(planeIdx)];
                rgba.assign(px, IM_COL32(0, 0, 0, 255));
                for (size_t i = 0; i < px; ++i) {
                    const float v = std::isfinite(r[i]) ? std::clamp(r[i] / std::max(1e-6f, corrViewMax_), -1.f, 1.f) : 0.f;
                    const uint8_t* cm = table + 3 * size_t(std::clamp(int((v + 1) * 0.5f * 255 + 0.5f), 0, 255));
                    const float g = mean ? 255 * std::clamp(((*mean)[i] - lo) / std::max(1e-6f, hi - lo), 0.f, 1.f) : 0.f;
                    const float bb = !inside.empty() && !inside[i] ? 1.f : b;  // (outside the mask: the mean image alone)
                    rgba[i] = IM_COL32(int(cm[0] * (1 - bb) + g * bb), int(cm[1] * (1 - bb) + g * bb), int(cm[2] * (1 - bb) + g * bb), 255);
                }
                // The ROIs' outlines (a ROI's pixels with a neighbour outside it). The other ROIs of the plane shown: thin, in
                // a colour the map does not use at its middle (black on RdBu's white, white on turbo's green). The seed, the ROI
                // the map is of (it was hard to see, one white pixel wide on a map that is white at 0):
                // magenta, with a black line round it on the outside, drawn last.
                const auto outline = [&](const s2p::RoiStat& st, ImU32 col, bool halo) {
                    int x0 = W, x1 = -1, y0 = H, y1 = -1;
                    for (size_t k = 0; k < st.xpix.size() && k < st.ypix.size(); ++k) {
                        const int x = st.xpix[k], y = st.ypix[k];
                        if (x < 0 || x >= W || y < 0 || y >= H) continue;
                        x0 = std::min(x0, x), x1 = std::max(x1, x), y0 = std::min(y0, y), y1 = std::max(y1, y);
                    }
                    if (x1 < x0 || y1 < y0) return;
                    const int bw = x1 - x0 + 3, bh = y1 - y0 + 3;
                    in.assign(size_t(bw) * size_t(bh), 0);
                    const auto boxAt = [&](int x, int y) -> uint8_t& {
                        return in[size_t(y - y0 + 1) * size_t(bw) + size_t(x - x0 + 1)];
                    };
                    for (size_t k = 0; k < st.xpix.size() && k < st.ypix.size(); ++k) {
                        const int x = st.xpix[k], y = st.ypix[k];
                        if (x >= x0 && x <= x1 && y >= y0 && y <= y1) boxAt(x, y) = 1;
                    }
                    const auto at = [&](int x, int y) { return x >= x0 && y >= y0 && x <= x1 && y <= y1 && boxAt(x, y); };
                    for (int y = std::max(0, y0 - 1); y <= std::min(H - 1, y1 + 1); ++y)
                        for (int x = std::max(0, x0 - 1); x <= std::min(W - 1, x1 + 1); ++x) {
                            const bool edge = at(x, y) && !(at(x - 1, y) && at(x + 1, y) && at(x, y - 1) && at(x, y + 1));
                            if (edge) rgba[size_t(y) * W + x] = col;
                            else if (halo && !at(x, y) && (at(x - 1, y) || at(x + 1, y) || at(x, y - 1) || at(x, y + 1))) rgba[size_t(y) * W + x] = IM_COL32(0, 0, 0, 255);
                        }
                };
                const bool own = planeIdx == c.srcPlane && c.plane >= 0 && c.plane < int(planes_.size()) && c.roi >= 0 && c.roi < int(planes_[size_t(c.plane)].d.stat.size());
                if (corrMask_ >= 2)
                    for (const s2pview::LoadedPlane& lp : planes_) {
                        if (lp.number != planeIdx || lp.d.W != W || lp.d.H != H) continue;
                        for (size_t i = 0; i < lp.d.stat.size(); ++i) {
                            if (own && &lp == &planes_[size_t(c.plane)] && int(i) == c.roi) continue;
                            const bool cell = lp.d.iscell.size() > 2 * i && lp.d.iscell[2 * i] > 0.5;
                            if (corrMask_ == 3 || cell) outline(lp.d.stat[i], thin, false);
                        }
                    }
                if (corrMask_ >= 1 && own) outline(planes_[size_t(c.plane)].d.stat[size_t(c.roi)], IM_COL32(255, 0, 255, 255), true);
                corrViewTex_[planeIdx].upload(rgba, W, H);
            };
            for (int k = first; k <= last; ++k) renderPlane(k);
        }
        const float gapX = 8.f * scale_, gapY = ImGui::GetStyle().ItemSpacing.y;
        const float textH = ImGui::GetTextLineHeight(), labelH = ImGui::GetTextLineHeightWithSpacing();
        const auto gridLayout = [&](ImVec2 av, int& cols, float& tw, float& th) {
            const double aspect = sy / std::max(1e-9, sx);
            tw = 16.f;
            th = 16.f;
            cols = P;
            for (int k = 1; k <= P; ++k) {
                const int rows = (P + k - 1) / k;
                float cw = std::max(16.f, (av.x - gapX * float(k - 1)) / float(k));
                float ch = float(cw * aspect);
                const float maxH = (av.y - gapY * float(rows - 1)) / float(rows) - labelH;
                if (maxH <= 16.f) ch = 16.f, cw = float(ch / aspect);
                else if (ch > maxH) ch = maxH, cw = float(ch / aspect);
                if (cw * ch > tw * th * 1.0001f) tw = cw, th = ch, cols = k;
            }
        };
        const float cbarW = 78.f * scale_, cbarGap = 6.f * scale_;
        const uint8_t* corrLut = corrCmap_ == 0 ? cmapdata::kTurbo : cmapdata::kRdBu;
        if (save) {
            const int roiPlane = c.plane >= 0 && c.plane < int(planes_.size()) ? planes_[size_t(c.plane)].number : c.srcPlane;
            if (!allPlanes) {
                const auto& rgba = corrViewRgba_[size_t(corrViewPlane_)];
                if (rgba.size() == px) {
                    std::error_code ec;
                    const fs::path dir = fs::u8path(c.out) / "post";
                    fs::create_directories(dir, ec);
                    const std::string base = fmt("corrmap_plane%d_roi%d_of_plane%d", roiPlane, c.roi, corrViewPlane_);
                    std::vector<uint8_t> rgb(px * 3);
                    for (size_t i = 0; i < px; ++i)
                        rgb[3 * i] = uint8_t(rgba[i] & 0xFF), rgb[3 * i + 1] = uint8_t((rgba[i] >> 8) & 0xFF), rgb[3 * i + 2] = uint8_t((rgba[i] >> 16) & 0xFF);
                    const bool okPng = !ec && writePng(dir / fs::u8path(base + ".png"), rgb.data(), W, H, 3);
                    const bool okBar = !ec && saveColorbarPng(dir / fs::u8path(base + "_colorbar.png"), -corrViewMax_, corrViewMax_, corrLut, "r", true);
                    const bool okNpy = !ec && neo2p::writeNpy(dir / fs::u8path(base + ".npy"), "<f4", {int64_t(H), int64_t(W)}, c.r[size_t(corrViewPlane_)]);
                    corrSaved_ = okPng && okBar && okNpy ? "Saved: " + (dir / fs::u8path(base)).u8string() + ".png, .npy, _colorbar.png" : "Cannot write: " + dir.u8string();
                    errorlog::write("neo2p-view", "post-process: correlation map " + corrSaved_);
                }
            } else {
                bool readyAll = int(corrViewRgba_.size()) == P;
                if (readyAll) {
                    for (int k = 0; k < P; ++k)
                        if (corrViewRgba_[size_t(k)].size() != px || c.r[size_t(k)].size() != px) { readyAll = false; break; }
                }
                if (readyAll) {
                    const ImVec2 avNow = ImGui::GetContentRegionAvail();
                    int cols = P;
                    float dummyW = 0, dummyH = 0;
                    gridLayout(ImVec2(std::max(32.f, avNow.x - cbarW - cbarGap), std::max(1.f, avNow.y - labelH)), cols, dummyW, dummyH);
                    const int rows = (P + cols - 1) / cols, pad = 2;
                    const int outW = cols * W + (cols - 1) * pad, outH = rows * H + (rows - 1) * pad;
                    std::vector<uint8_t> rgb(size_t(outW) * size_t(outH) * 3, 0);
                    for (int k = 0; k < P; ++k) {
                        const int gx = (k % cols) * (W + pad), gy = (k / cols) * (H + pad);
                        const auto& rgba = corrViewRgba_[size_t(k)];
                        for (int y = 0; y < H; ++y)
                            for (int x = 0; x < W; ++x) {
                                const uint32_t q = rgba[size_t(y) * W + x];
                                const size_t dst = (size_t(gy + y) * outW + size_t(gx + x)) * 3;
                                rgb[dst] = uint8_t(q & 0xFF);
                                rgb[dst + 1] = uint8_t((q >> 8) & 0xFF);
                                rgb[dst + 2] = uint8_t((q >> 16) & 0xFF);
                            }
                    }
                    std::vector<float> allR(size_t(P) * px);
                    for (int k = 0; k < P; ++k)
                        std::copy_n(c.r[size_t(k)].data(), px, allR.data() + size_t(k) * px);
                    std::error_code ec;
                    const fs::path dir = fs::u8path(c.out) / "post";
                    fs::create_directories(dir, ec);
                    const std::string base = fmt("corrmap_plane%d_roi%d_all_planes", roiPlane, c.roi);
                    const bool okPng = !ec && writePng(dir / fs::u8path(base + ".png"), rgb.data(), outW, outH, 3);
                    const bool okBar = !ec && saveColorbarPng(dir / fs::u8path(base + "_colorbar.png"), -corrViewMax_, corrViewMax_, corrLut, "r", true);
                    const bool okNpy = !ec && neo2p::writeNpy(dir / fs::u8path(base + ".npy"), "<f4", {int64_t(P), int64_t(H), int64_t(W)}, allR);
                    corrSaved_ = okPng && okBar && okNpy ? "Saved: " + (dir / fs::u8path(base)).u8string() + ".png, .npy, _colorbar.png" : "Cannot write: " + dir.u8string();
                    errorlog::write("neo2p-view", "post-process: correlation map " + corrSaved_);
                }
            }
        }
        if (allPlanes) ImGui::TextDisabled("All planes (%d); %d frames%s%s", P, c.frames, corrSaved_.empty() ? "" : "; ", corrSaved_.c_str());
        else ImGui::TextDisabled("%s; %d frames%s%s", pname.c_str(), c.frames, corrSaved_.empty() ? "" : "; ", corrSaved_.c_str());
        if (!c.note.empty()) ImGui::TextColored(ImVec4(1.f, 0.75f, 0.3f, 1.f), "%s", c.note.c_str());
        // The seed's ring: round where the ROI is, at least 9 px on the screen however small the ROI is drawn; whole in
        // its own plane, fainter in another (where it would be)
        const auto drawSeedRing = [&](ImVec2 i0, float w, float h, bool ownPlane) {
            if (corrMask_ >= 1 && c.plane >= 0 && c.plane < int(planes_.size()) && c.roi >= 0 && c.roi < int(planes_[size_t(c.plane)].d.stat.size())) {
                const s2p::RoiStat& st = planes_[size_t(c.plane)].d.stat[size_t(c.roi)];
                if (!st.xpix.empty() && st.ypix.size() == st.xpix.size()) {
                    const auto [xa, xb] = std::minmax_element(st.xpix.begin(), st.xpix.end());
                    const auto [ya, yb] = std::minmax_element(st.ypix.begin(), st.ypix.end());
                    const float cx = i0.x + float((*xa + *xb + 1) / 2.0 / W) * w, cy = i0.y + float((*ya + *yb + 1) / 2.0 / H) * h;
                    const float rad = std::max(9.f * scale_, 0.9f * std::max(float(*xb - *xa + 1) / W * w, float(*yb - *ya + 1) / H * h) + 4 * scale_);
                    ImDrawList* dl = ImGui::GetWindowDrawList();
                    dl->AddCircle(ImVec2(cx, cy), rad, IM_COL32(0, 0, 0, ownPlane ? 255 : 140), 48, 4.f * scale_);
                    dl->AddCircle(ImVec2(cx, cy), rad, ownPlane ? IM_COL32(255, 0, 255, 255) : IM_COL32(255, 0, 255, 150), 48, 2.f * scale_);
                }
            }
        };
        if (!allPlanes) {
            gui::Texture& tex = corrViewTex_[corrViewPlane_];
            if (tex.srv) {
                const ImVec2 av = ImGui::GetContentRegionAvail();
                const float imgAvailX = std::max(32.f, av.x - cbarW - cbarGap);
                float w = imgAvailX, h = float(w * sy / sx);
                if (h > av.y && av.y > 1) h = av.y, w = float(h * sx / sy);
                const ImVec2 i0 = ImGui::GetCursorScreenPos();
                ImGui::Image(ImTextureID(tex.srv), ImVec2(w, h));
                drawSeedRing(i0, w, h, corrViewPlane_ == c.srcPlane);
                ImGui::SameLine(0, cbarGap);
                drawColorbar("r", -corrViewMax_, corrViewMax_, cbarW, std::max(60.f * scale_, h), corrLut, true);
            }
        } else {
            const ImVec2 av = ImGui::GetContentRegionAvail();
            const float gridW = std::max(32.f, av.x - cbarW - cbarGap);
            int cols = P;
            float tw = 16.f, th = 16.f;
            gridLayout(ImVec2(gridW, av.y), cols, tw, th);
            ImGui::BeginGroup();
            for (int k = 0; k < P; ++k) {
                if (k % cols) ImGui::SameLine(0, gapX);
                ImGui::BeginGroup();
                const std::string title = planeName(k);
                const bool own = k == c.srcPlane;
                const std::string fullTitle = own ? title + " (the ROI's)" : title;
                const ImVec2 lp = ImGui::GetCursorScreenPos();
                ImGui::Dummy(ImVec2(tw, textH));
                tip(fullTitle, fullTitle);
                ImDrawList* dl = ImGui::GetWindowDrawList();
                dl->PushClipRect(lp, ImVec2(lp.x + tw, lp.y + textH), true);
                dl->AddText(lp, ImGui::GetColorU32(ImGuiCol_Text), title.c_str());
                if (own) {
                    const float nameW = ImGui::CalcTextSize(title.c_str()).x + ImGui::GetStyle().ItemSpacing.x;
                    dl->AddText(ImVec2(lp.x + nameW, lp.y), ImGui::GetColorU32(ImGuiCol_TextDisabled), "(the ROI's)");
                }
                dl->PopClipRect();
                const ImVec2 i0 = ImGui::GetCursorScreenPos();
                if (corrViewTex_[k].srv) ImGui::Image(ImTextureID(corrViewTex_[k].srv), ImVec2(tw, th));
                else ImGui::Dummy(ImVec2(tw, th));
                drawSeedRing(i0, tw, th, own);
                ImGui::EndGroup();
            }
            ImGui::EndGroup();
            ImGui::SameLine(0, cbarGap);
            const int gridRows = (P + cols - 1) / cols;
            const float gridTotalH = float(gridRows) * (labelH + th) + float(std::max(0, gridRows - 1)) * gapY;
            drawColorbar("r", -corrViewMax_, corrViewMax_, cbarW, std::max(60.f * scale_, std::min(av.y, gridTotalH)), corrLut, true);
        }
        ImGui::End();
    }
    // The correlation map of ROI `roi` of plane `pi`: every plane's whole field of view, on a thread of its own: the
    // recording opened as the result was made (its files, its motion file, its xbin), the frames read on several threads,
    // each pixel's and the ROI's sums kept, Pearson's r from them. The job holds what the thread reads and writes, so the
    // window can go, or ask for another ROI's, while it runs.
    static constexpr int kMaxCorr = vproc::kMaxPlanes * vproc::kMaxChannels;
    struct CorrJob {
        int plane = -1, roi = -1, srcPlane = 0, W = 0, H = 0, frames = 0;
        std::string out, err;
        std::string note;  // shown under the map: made from the result's data.bin (the recording not opened)
        std::atomic<int> state{1};  // 1 running, 2 done, 3 failed (err) or let go
        std::atomic<bool> cancel{false};
        s2p::Progress prog;
        std::vector<std::vector<float>> r;  // [plane of the recording][W x H]
        std::vector<std::string> names;     // the planes' names
    };
    void startCorrMap(int pi, int roi) {
        if (pi < 0 || pi >= int(planes_.size())) return;
        const s2p::PlaneData& d = planes_[size_t(pi)].d;
        if (roi < 0 || roi >= int(d.stat.size())) return;
        if (corr_) corr_->cancel = true;  // (another ROI's still running: let go)
        auto job = std::make_shared<CorrJob>();
        job->plane = pi, job->roi = roi, job->out = outDir_, job->W = d.W, job->H = d.H, job->srcPlane = planes_[size_t(pi)].number;
        corr_ = job, corrTexFor_ = nullptr;
        const fs::path results = neo2p::ioPath(fs::u8path(outDir_),48);
        // The recording: a session's files from the result; else what this window was opened with, when that is the
        // recording and not the results folder; else the folder the results are in
        std::vector<fs::path> paths = s2pview::sessionFiles(results);
        std::error_code ec;
        if (paths.empty()) paths.push_back(fs::equivalent(path_, results, ec) ? folder_ : path_);
        const auto ops=d.ops;
        const s2p::RoiStat st=d.stat[size_t(roi)];
        job->prog.set("Opening the recording",0);
        std::thread([job,paths,results,ops,st] {
            try {
                std::string report,err;s2p::Source src;
                if(!s2pview::prepareCorrelationSource(paths,results,ops,job->srcPlane,src,report,err,job->cancel,&job->prog)||
                   !s2p::post::correlationMap(src,st,job->srcPlane,job->r,job->frames,err,job->cancel,&job->prog,kMaxCorr)){
                    job->err=job->cancel?"":"Correlation map: "+err;job->state=3;return;
                }
                for(size_t k=0;k<job->r.size();++k)job->names.push_back(src.planes[k].name);
                if(report.find("result data.bin")!=std::string::npos)
                    job->note="Made from the result's data.bin (recording not opened); pixels not observed read as 0";
                job->state=2;
            } catch (const std::exception& e) {
                job->err = std::string("Correlation map: ") + e.what(), job->state = 3;
            } catch (...) {
                job->err = "Correlation map failed", job->state = 3;
            }
        }).detach();
    }
    // The events on the plot ("the events are too faint to see ... a rather bright red, and a triangle above the graph"):
    // a fairly opaque light red band (a line when narrower than 2 px), its start drawn; the ▽ above the plot (markX_, drawn
    // after it).
    void drawEvents() {
        const ImPlotRect lim = ImPlot::GetPlotLimits();
        ImDrawList* dl = ImPlot::GetPlotDrawList();
        const ImU32 fill = IM_COL32(255, 85, 75, 110), edge = IM_COL32(255, 95, 85, 240);
        const float left = ImPlot::GetPlotPos().x, right = left + ImPlot::GetPlotSize().x;
        ImPlot::PushPlotClipRect();
        for (const auto& [a, b] : events_) {
            if (b < lim.X.Min || a > lim.X.Max) continue;
            const ImVec2 p0 = ImPlot::PlotToPixels(a, lim.Y.Min), p1 = ImPlot::PlotToPixels(std::max(a, b), lim.Y.Max);
            const float y0 = std::min(p0.y, p1.y), y1 = std::max(p0.y, p1.y);
            if (p1.x - p0.x >= 2 * scale_) dl->AddRectFilled(ImVec2(p0.x, y0), ImVec2(p1.x, y1), fill);
            dl->AddLine(ImVec2(p0.x, y0), ImVec2(p0.x, y1), edge, 1.5f * scale_);
            if (p0.x >= left && p0.x <= right) markX_.push_back(p0.x);
        }
        ImPlot::PopPlotClipRect();
    }
    // What the values are, for the colour bar: the signal and its scale.
    std::string valueLabel() const {
        const char* signals[] = {"F", "Fneu", "F - c Fneu", "F - F0", "dF/F", "Spikes"};
        const char* scales[] = {"", " (z)", " (0 - 1)"};
        return std::string(signals[o_.signal]) + scales[o_.scale];
    }
    // viridis, or gray / gray_r (added to ImPlot once: low black / low white).
    ImPlotColormap colormap() const {
        if (cmap_ == 0) return ImPlotColormap_Viridis;
        const char* name = cmap_ == 1 ? "gray" : "gray_r";
        ImPlotColormap c = ImPlot::GetColormapIndex(name);
        if (c < 0) {
            const ImU32 g[2] = {IM_COL32(0, 0, 0, 255), IM_COL32(255, 255, 255, 255)}, r[2] = {g[1], g[0]};
            c = ImPlot::AddColormap(name, cmap_ == 1 ? g : r, 2, false);
        }
        return c;
    }
    const uint8_t* heatmapLut() const {
        if (cmap_ == 1) return neo2p::colorbar::grayLut();
        if (cmap_ == 2) return neo2p::colorbar::grayRevLut();
        return cmapdata::kViridis;
    }
    bool ensureCbarFont() {
        if (cbarFont_ && cbarAtlasPx_ && cbarAtlasW_ > 0 && cbarAtlasH_ > 0) return true;
        cbarAtlas_.Clear();
        constexpr float pxSize = 28.f;
        static const ImWchar ranges[] = {0x0020, 0x00FF, 0x0370, 0x03FF, 0x2212, 0x2212, 0};
        ImFontConfig cfg;
        cfg.OversampleH = 1;
        cfg.OversampleV = 1;
        cfg.PixelSnapH = true;
        std::error_code ec;
        cbarFont_ = nullptr;
#ifdef _WIN32
        for (const char* p : {"C:\\Windows\\Fonts\\segoeui.ttf", "C:\\Windows\\Fonts\\arial.ttf"}) {
            if (fs::exists(fs::u8path(p), ec)) {
                cbarFont_ = cbarAtlas_.AddFontFromFileTTF(p, pxSize, &cfg, ranges);
                if (cbarFont_) break;
            }
        }
#else
        for (const char* p : {"/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf"}) {
            if (fs::exists(fs::u8path(p), ec)) {
                cbarFont_ = cbarAtlas_.AddFontFromFileTTF(p, pxSize, &cfg, ranges);
                if (cbarFont_) break;
            }
        }
#endif
        if (!cbarFont_) cbarFont_ = cbarAtlas_.AddFontDefault();
        cbarAtlas_.GetTexDataAsAlpha8(&cbarAtlasPx_, &cbarAtlasW_, &cbarAtlasH_);
        if (!cbarFont_ || !cbarAtlasPx_ || cbarAtlasW_ <= 0 || cbarAtlasH_ <= 0) return false;
        cbarDigitMidY_ = cbarFont_->Ascent * 0.6f;
        if (const ImFontGlyph* g = cbarFont_->FindGlyphNoFallback('0')) {
            const int sx0 = int(std::lround(g->U0 * cbarAtlasW_)), sy0 = int(std::lround(g->V0 * cbarAtlasH_));
            const int sw = int(std::lround((g->U1 - g->U0) * cbarAtlasW_)), sh = int(std::lround((g->V1 - g->V0) * cbarAtlasH_));
            int minY = sh, maxY = -1;
            for (int py = 0; py < sh; ++py) {
                for (int px = 0; px < sw; ++px) {
                    const int ax = sx0 + px, ay = sy0 + py;
                    if (ax >= 0 && ax < cbarAtlasW_ && ay >= 0 && ay < cbarAtlasH_ &&
                        cbarAtlasPx_[size_t(ay) * size_t(cbarAtlasW_) + size_t(ax)] > 32) {
                        minY = std::min(minY, py);
                        maxY = std::max(maxY, py);
                    }
                }
            }
            if (maxY >= minY) cbarDigitMidY_ = g->Y0 + 0.5f * float(minY + maxY + 1);
        }
        return true;
    }
    bool saveColorbarPng(const fs::path& file, double lo, double hi, const uint8_t* lut256, const std::string& label, bool symmetric) {
        if (!ensureCbarFont()) return false;
        const int lineH = std::max(1, int(std::ceil(cbarFont_->FontSize)));
        const auto rasterize = [&](const std::string& text) -> neo2p::colorbar::AlphaBitmap {
            neo2p::colorbar::AlphaBitmap bmp;
            bmp.h = lineH;
            if (text.empty()) return bmp;
            struct PlacedGlyph {
                int dx, dy, sx0, sy0, sw, sh;
            };
            std::vector<PlacedGlyph> placed;
            float cx = 0.f;
            int minX = 0, maxX = 0;
            bool first = true;
            const char* p = text.data();
            const char* end = p + text.size();
            while (p < end) {
                const uint32_t cp = neo2p::colorbar::nextUtf8(p, end);
                if (!cp) break;
                const ImFontGlyph* g = cbarFont_->FindGlyph(ImWchar(cp));
                if (!g) continue;
                if (g->Visible) {
                    const int sx0 = int(std::lround(g->U0 * cbarAtlasW_));
                    const int sy0 = int(std::lround(g->V0 * cbarAtlasH_));
                    const int sw = std::max(0, int(std::lround((g->U1 - g->U0) * cbarAtlasW_)));
                    const int sh = std::max(0, int(std::lround((g->V1 - g->V0) * cbarAtlasH_)));
                    const int dx = int(std::lround(cx + g->X0));
                    const int dy = int(std::floor(g->Y0));
                    if (sw > 0 && sh > 0) {
                        minX = first ? dx : std::min(minX, dx);
                        maxX = first ? (dx + sw) : std::max(maxX, dx + sw);
                        first = false;
                        placed.push_back({dx, dy, sx0, sy0, sw, sh});
                    }
                }
                cx += g->AdvanceX;
            }
            const int endX = std::max(maxX, int(std::ceil(cx)));
            const int shiftX = minX < 0 ? -minX : 0;
            bmp.w = std::max(1, endX + shiftX);
            bmp.alpha.assign(size_t(bmp.w) * size_t(bmp.h), 0);
            for (const PlacedGlyph& pg : placed) {
                for (int py = 0; py < pg.sh; ++py) {
                    const int ty = pg.dy + py, sy = pg.sy0 + py;
                    if (ty < 0 || ty >= bmp.h || sy < 0 || sy >= cbarAtlasH_) continue;
                    for (int px = 0; px < pg.sw; ++px) {
                        const int tx = pg.dx + shiftX + px, sx = pg.sx0 + px;
                        if (tx < 0 || tx >= bmp.w || sx < 0 || sx >= cbarAtlasW_) continue;
                        const uint8_t a = cbarAtlasPx_[size_t(sy) * size_t(cbarAtlasW_) + size_t(sx)];
                        uint8_t& dst = bmp.alpha[size_t(ty) * size_t(bmp.w) + size_t(tx)];
                        dst = std::max(dst, a);
                    }
                }
            }
            return bmp;
        };
        std::vector<uint8_t> rgba;
        int outW = 0, outH = 0;
        if (!neo2p::colorbar::renderRgba(lo, hi, lut256, label, cbarText_ == 1, symmetric, cbarDigitMidY_, lineH, rasterize, rgba, outW, outH))
            return false;
        return writePng(file, rgba.data(), outW, outH, 4);
    }
    void drawColorbar(const char* label, double lo, double hi, float width, float height, const uint8_t* lut256, bool symmetric = false) {
        const ImVec2 p0 = ImGui::GetCursorScreenPos();
        const float w = std::max(1.f, width), h = std::max(1.f, height);
        ImGui::Dummy(ImVec2(w, h));
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const ImPlotStyle& ps = ImPlot::GetStyle();
        const ImVec2 pad = ps.PlotPadding;
        const float rounding = ImGui::GetStyle().FrameRounding;
        dl->AddRectFilled(p0, ImVec2(p0.x + w, p0.y + h), ImGui::GetColorU32(ImGuiCol_FrameBg), rounding);

        const float gradX0 = p0.x + pad.x, gradY0 = p0.y + pad.y;
        const float gradY1 = std::max(gradY0 + 8.f, p0.y + h - pad.y);
        const float gradH = gradY1 - gradY0;
        const float barW = std::clamp(16.f * scale_, 8.f, std::max(8.f, w - 2.f * pad.x));
        const float gradX1 = gradX0 + barW;

        constexpr int kStrips = 64;
        for (int s = 0; s < kStrips; ++s) {
            const float fy0 = gradY0 + gradH * float(s) / float(kStrips);
            const float fy1 = gradY0 + gradH * float(s + 1) / float(kStrips);
            const double tTop = 1.0 - double(s) / double(kStrips);
            const double tBot = 1.0 - double(s + 1) / double(kStrips);
            uint8_t rt, gt, bt, rb, gb, bb;
            neo2p::colorbar::sampleLut(lut256, tTop, rt, gt, bt);
            neo2p::colorbar::sampleLut(lut256, tBot, rb, gb, bb);
            const ImU32 cTop = IM_COL32(rt, gt, bt, 255);
            const ImU32 cBot = IM_COL32(rb, gb, bb, 255);
            dl->AddRectFilledMultiColor(ImVec2(gradX0, fy0), ImVec2(gradX1, fy1), cTop, cTop, cBot, cBot);
        }
        dl->AddRect(ImVec2(gradX0, gradY0), ImVec2(gradX1, gradY1), ImGui::GetColorU32(ImGuiCol_Border));

        const int maxTicks = symmetric ? (gradH >= 240.f * scale_ ? 5 : 3) : std::clamp(int(gradH / (90.f * scale_)), 3, 6);
        const auto ts = neo2p::colorbar::ticks(lo, hi, maxTicks, symmetric);
        const ImU32 textCol = ImGui::GetColorU32(ImGuiCol_Text);
        const float tickLen = 4.f * scale_, txtGap = 4.f * scale_;
        const float textH = ImGui::GetTextLineHeight();
        float maxTickW = 0.f;
        for (const auto& t : ts) maxTickW = std::max(maxTickW, ImGui::CalcTextSize(t.label.c_str()).x);

        dl->PushClipRect(p0, ImVec2(p0.x + w, p0.y + h), true);
        for (const auto& t : ts) {
            const double u = hi > lo ? std::clamp((t.value - lo) / (hi - lo), 0.0, 1.0) : 0.5;
            const float ty = std::floor(gradY1 - float(u) * gradH + 0.5f);
            dl->AddLine(ImVec2(gradX1, ty), ImVec2(gradX1 + tickLen, ty), textCol, std::max(1.f, scale_));
            const float txtX = gradX1 + tickLen + txtGap;
            const float txtY = std::clamp(ty - textH * 0.5f, p0.y + 1.f, p0.y + h - textH - 1.f);
            dl->AddText(ImVec2(txtX, txtY), textCol, t.label.c_str());
        }
        if (label && *label) {
            const ImVec2 lsz = ImGui::CalcTextSize(label, nullptr, true);
            const float lblX = std::min(p0.x + w - pad.x - textH, gradX1 + tickLen + txtGap + maxTickW + 4.f * scale_);
            const float lblY = gradY0 + (gradH + lsz.x) * 0.5f;
            if (lblX + textH <= p0.x + w) addTextVertical(dl, ImVec2(lblX, lblY), textCol, label);
        }
        dl->PopClipRect();
    }

    // ------------------------------------------------------------------ export
    void exportNow() {
        exportMsg_.clear(), exportDir_.clear();
        const std::time_t now = std::time(nullptr);
        std::tm tm = *std::localtime(&now);
        char stamp[32];
        std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", &tm);
        std::vector<std::string> wrote;
        std::string err;
        fs::path dir;
        if(!s2pview::createPostExportDirectory(fs::u8path(outDir_),stamp,dir,err))return void(exportMsg_=err);
        s2p::post::Table t;
        t.T = T_, t.rows = rows_, t.values = values_, t.groups = groups_;
        bool ok = s2pview::writePostTable(dir, t, planes_, fs(), exNpy_, exCsv_, err);
        if (ok&&exNpy_) wrote.push_back("traces.npy, rows.csv");
        if (ok&&exCsv_) wrote.push_back("traces.csv");
        if (exPng_) {
            std::vector<uint32_t> img;
            int W = 0, H = 0;
            picture(2000, img, W, H);
            std::vector<uint8_t> rgb(size_t(W) * size_t(H) * 3);  // R8G8B8A8 (0xAABBGGRR) -> R G B
            for (size_t i = 0; i < size_t(W) * size_t(H) && i < img.size(); ++i)
                rgb[3 * i] = uint8_t(img[i]), rgb[3 * i + 1] = uint8_t(img[i] >> 8), rgb[3 * i + 2] = uint8_t(img[i] >> 16);
            if (writePng(dir / "traces.png", rgb.data(), W, H, 3)) wrote.push_back("traces.png");
            else {ok = false; if(err.empty())err="Cannot write traces.png";}
            if (mode_ == 0) {
                if (saveColorbarPng(dir / "colorbar.png", lo_, hi_, heatmapLut(), valueLabel(), false)) wrote.push_back("colorbar.png");
                else {ok = false; if(!err.empty())err += "; "; err += "Cannot write colorbar.png";}
            }
        }
        s2p::post::Table meta;
        meta.T = T_, meta.rows = rows_, meta.groups = groups_;
        nlohmann::json s = s2pview::postSettings(options(), selection(), meta, planes_, events_, fs::u8path(outDir_), session_ ? &axis_ : nullptr);
        s["recording"] = path_.u8string();
        s["view_range"] = {lo_, hi_};
        if (mode_ == 1) s["lines"] = {{"gain", gain_}, {"gap", gap_}, {"clip", clip_}};
        s["colormap"] = cmap_ == 0 ? "viridis" : cmap_ == 1 ? "gray" : "gray_r";
        std::ofstream settings(dir/"settings.json",std::ios::binary);
        settings<<s.dump(2)<<"\n";settings.close();
        if(settings)wrote.push_back("settings.json");
        else {ok=false;if(!err.empty())err+="; ";err+="Cannot write settings.json";}
        std::string list;
        for (const std::string& w : wrote) list += (list.empty() ? "" : ", ") + w;
        exportMsg_ = (ok ? "Saved: " : "Partially failed: ") + dir.u8string() + (list.empty()?"":" ("+list+")") + (err.empty()?"":"; "+err);
        exportDir_ = dir.wstring();
    }
    // The view drawn again for the PNG: W px wide, rows of 2 .. 24 px (at most ~6000 px tall), the colour range as
    // shown; lines in black on white, the planes apart by a red line.
    void picture(int W, std::vector<uint32_t>& img, int& outW, int& outH) const {
        const int R = int(rows_.size());
        const double top = plotTop(), span = std::max(1.0, plotBottom() - top);  // the lines past the rows too
        const int rh = std::clamp(int(6000 / span), 2, 24);
        // px per row: rh, less when the span would make it taller than 8000 px (lines far past the range)
        const double py = std::min(double(rh), 8000.0 / span);
        outW = W, outH = std::max(1, int(std::ceil(span * py)));
        if (mode_ == 0) {
            std::vector<uint32_t> heat;
            int hw = 0;
            heatmap(std::min(T_, W), heat, hw);
            img.assign(size_t(outW) * outH, 0);
            for (int y = 0; y < outH; ++y)
                for (int x = 0; x < outW; ++x)
                    img[size_t(y) * outW + x] = heat[size_t(std::min(R - 1, int(y / py))) * hw + size_t(int64_t(x) * hw / outW)];
        } else {
            img.assign(size_t(outW) * outH, IM_COL32(255, 255, 255, 255));
            const int T = T_;
            const int extra = std::max(0, int(std::lround(lineWidth_)) - 1);  // the width: this many more px, half above and half below
            for (int r = 0; r < R; ++r) {
                uint32_t ink = IM_COL32(0, 0, 0, 255);
                if (lineColours_) {
                    float c[3];
                    rowRgb(rows_[size_t(r)], true, c);
                    ink = IM_COL32(int(c[0] * 255), int(c[1] * 255), int(c[2] * 255), 255);
                }
                for (int x = 0; x < outW; ++x) {
                    // the trace between this pixel's edges (linear between frames, so fewer frames than pixels join up)
                    const float* v = &values_[size_t(r) * T];
                    auto at = [&](double u) {
                        u = std::clamp(u, 0.0, double(T - 1));
                        const int i = std::min(int(u), T - 2 >= 0 ? T - 2 : 0);
                        const double f = T > 1 ? u - i : 0;
                        return float(v[i] * (1 - f) + (T > 1 ? v[i + 1] : v[i]) * f);
                    };
                    const double u0 = double(x) * (T - 1) / outW, u1 = double(x + 1) * (T - 1) / outW;
                    float mn = std::min(at(u0), at(u1)), mx = std::max(at(u0), at(u1));
                    for (int t = int(std::ceil(u0)); t <= int(std::floor(u1)) && t < T; ++t) mn = std::min(mn, v[t]), mx = std::max(mx, v[t]);
                    const int y0 = std::clamp(int((rowY(r, mx) - top) * py), 0, outH - 1), y1 = std::clamp(int((rowY(r, mn) - top) * py), 0, outH - 1);
                    const int ya = std::max(0, std::min(y0, y1) - extra / 2), yb = std::min(outH - 1, std::max(y0, y1) + (extra + 1) / 2);
                    for (int y = ya; y <= yb; ++y) img[size_t(y) * outW + x] = ink;
                }
            }
        }
        for (size_t g = 1; g < groups_.size(); ++g) {
            const int y = std::clamp(int((groups_[g].first * pitch() - gap_ * (mode_ == 1) / 2 - top) * py), 0, outH - 1);
            for (int x = 0; x < outW; ++x) img[size_t(y) * outW + x] = IM_COL32(230, 60, 50, 255);
        }
        // Where each joined recording begins, in blue, at its first frame t0 as this picture lays the frames out:
        // the heatmap's columns split T frames (t0 / T), the lines run frame 0 .. T - 1 (t0 / (T - 1)).
        const double across = mode_ == 0 ? std::max(1, T_) : std::max(1, T_ - 1);
        int t0 = 0;
        for (size_t k = 1; session_ && showJoints_ && k < axis_.frames.size(); ++k) {
            t0 += axis_.frames[k - 1];
            const int x = std::clamp(int(std::lround(t0 / across * outW)), 0, outW - 1);
            for (int y = 0; y < outH; ++y) img[size_t(y) * outW + x] = IM_COL32(60, 120, 230, 255);
        }
    }

    fs::path path_, folder_, spec_;
    std::string name_, outDir_, openErr_, loadErr_, exportMsg_;
    std::wstring exportDir_;
    std::vector<s2pview::LoadedPlane> planes_;
    s2p::post::Options o_;
    int planeSel_ = -1, which_ = 0, mode_ = 0, T_ = 0, heatW_ = 1, lineW_ = 1;
    std::array<int, 3> lineView_{-1, -1, -1};  // updateLineView's frames [a, b) and columns of the last build
    bool exportAtStart_ = false, fitNow_ = false;
    int sort_ = 0, cmap_ = 0;  // default / corr / rastermap / k-means; viridis / gray / gray_r
    bool mixPlanes_ = false, showEvents_ = true, showJoints_ = true;  // (the two: the checkboxes above the plot)
    int clusters_ = 0, maxSet_ = 0;  // k-means clusters (0: auto); the largest set of rows ordered together
    std::vector<std::pair<double, double>> events_;  // on the time axis [s]: start, end
    bool session_ = false;                           // a session's result: its recordings on the axis (axis_)
    s2pview::SessionAxis axis_;
    std::vector<float> markX_;                      // the events' ▽ (screen x), this frame
    bool average_ = false, dirty_ = true, dirtyLimits_ = true, exNpy_ = true, exCsv_ = false, exPng_ = true;
    float lutLo_ = 1, lutHi_ = 99, lo_ = 0, hi_ = 1, gain_ = 1, gap_ = 0, scale_ = 1, lineTop_ = 0, lineBottom_ = 0;
    bool clip_ = false;  // Lines: cut at the range (off: peaks past it shown into the row above)
    // Lines: the lines' width [px], a colour per row and the seed the colours are drawn with.
    float lineWidth_ = 1;
    bool lineColours_ = false;
    uint32_t colourSeed_ = 1;
    // The row chosen by a click: its plane (an index into planes_) and ROI (-1: the plane's mean), kept over a
    // recompute (selRow_: where it is now, -1 when not among the rows); the panel's image (0 mean, 1 max) and texture.
    bool selected_ = false;
    int selPlane_ = -1, selRoi_ = -1, selRow_ = -1, selImage_ = 0;
    std::array<int, 4> selTexFor_{-1, -1, -1, -1};
    gui::Texture selTex_;
    // The population coupling map's window: shown; the plane (an index into planes_); 0 turbo, 1 RdBu; r's range (0: from
    // the rows); the mean image's share; what the picture is of; the picture
    bool cplView_ = false;
    int cplPlane_ = 0, cplCmap_ = 1;
    float cplMax_ = 0.f, cplBlend_ = 0.15f;
    std::string cplKey_, cplSaved_;
    std::vector<uint32_t> cplRgba_;
    gui::Texture cplTex_;
    // The cluster map's window: shown; the plane (an index into planes_); 0 k-means, 1 Rastermap-style;
    // the clusters asked for (each method its own); 0 the mean image, 1 the max; the image's share; the result and
    // what it is of; the picture
    bool cluView_ = false;
    int cluPlane_ = 0, cluMethod_ = 0, cluK_ = 6, cluKr_ = 30, cluImage_ = 0;
    float cluBlend_ = 0.15f;
    neo2p::cluster::Result cluRes_;
    std::string cluFor_, cluKey_, cluErr_, cluSaved_;
    uint64_t valuesGen_ = 0;  // bumped by recompute(): the traces' generation for the cluster map's key
    std::vector<uint32_t> cluRgba_;
    gui::Texture cluTex_;
    std::shared_ptr<CorrJob> corr_;      // the correlation map asked for last
    const CorrJob* corrTexFor_ = nullptr;  // the one corrTex_ are of
    gui::Texture corrTex_[kMaxCorr];       // a plane each
    // The map's floating window: shown; the plane (-1: All planes when P > 1, 0 .. P - 1: single plane); 0 turbo, 1 RdBu; r's range; the mean
    // image's share; the ROI's outline drawn; the picture as shown (also what Save writes)
    bool corrView_ = false;
    int corrMask_ = 1;  // the ROIs outlined: 0 none, 1 the seed, 2 and the plane's cells, 3 and all its ROIs
    int corrArea_ = 0;  // the ROI mask: 0 the whole map, 1 inside the plane's cells only, 2 inside all its ROIs
    int corrViewPlane_ = 0, corrCmap_ = 0;
    float corrViewMax_ = 0.1f, corrBlend_ = 0.f;
    int corrBg_ = 1;  // Correlation map background: 0 None, 1 Mean, 2 Max
    const CorrJob* corrViewFor_ = nullptr;
    std::string corrViewKey_, corrSaved_;
    std::vector<std::vector<uint32_t>> corrViewRgba_;
    gui::Texture corrViewTex_[kMaxCorr];
    float corrMax_ = 0.1f;
    std::string loadedDir_;  // the results folder last read
    std::vector<Row> rows_;
    std::vector<std::pair<int, int>> groups_;  // first row, plane index
    std::vector<float> values_, lineX_, lineY_;
    std::vector<uint32_t> heat_;
    gui::Texture tex_;
    int cbarText_ = 0;  // 0: Black, 1: White in transparent exported colorbar PNGs
    ImFontAtlas cbarAtlas_;
    ImFont* cbarFont_ = nullptr;
    unsigned char* cbarAtlasPx_ = nullptr;
    int cbarAtlasW_ = 0, cbarAtlasH_ = 0;
    float cbarDigitMidY_ = 14.f;
    gui::ScreenshotButton shot_;  // the camera at the top left
};

}  // namespace

namespace s2pview {
int runPostWindow(void* inst, const fs::path& path, const std::vector<std::wstring>& args) {
    gui::AppOptions opt;
    opt.className = L"neo2p_post";
    opt.title = L"neo2p-view: post-process";
    opt.width = 1500;
    opt.japanese = true;
    std::unique_ptr<PostApp> app;
    return gui::run(
        static_cast<HINSTANCE>(inst), opt, [&](float) { app = std::make_unique<PostApp>(path, args); }, [&](float s) { app->frame(s); }, [&] { app.reset(); });
}
}  // namespace s2pview
