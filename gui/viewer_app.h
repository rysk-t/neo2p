// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// neo2p-view's window: ViewerApp holds what is open (a recording or the tiles put together), what is shown (time,
// Z, paths, channels, the display range, projections, corrections) and the jobs running on threads (motion
// correction, projections, export, movie, ROI traces, placement, 3D), and draws a frame of the window each time
// (frame()). Its member functions are in viewer_*.cpp by the part of the window they belong to:
//   viewer_app.cpp          opening a recording, the recent list, moving through time and Z
//   viewer_corrections.cpp  the motion correction, the 3D filters, the alignment to another day
//   viewer_export.cpp       "Export TIFF", the movie, the projections
//   viewer_controls.cpp     the controls on the left
//   viewer_image.cpp        the image on the right
//   viewer_rois.cpp         the ROIs, their traces, the nonrigid motion's blocks
//   viewer_placement.cpp    the planes placed in a reference Z stack
//   viewer_volume.cpp       the 3D view
// What they do with a recording is in recording.h, frames.h, corrections.h, export_tiff.h, roi_traces.h,
// placement.h, movie.h; main.cpp starts the window or a command.
#pragma once

#include <cstdlib>

#include <windows.h>
#ifdef _WIN32
#include <commdlg.h>
#endif
#ifdef _WIN32
#include <shellapi.h>
#endif

#include <climits>
#include <condition_variable>
#include <algorithm>
#include <array>
#include <chrono>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>
#include "scan_prompt.h"

#include "imgui.h"
#include "imgui_internal.h"
#include "implot.h"

#include "avi_writer.h"
#include "bmp_writer.h"
#include "display.h"
#include "error_log.h"
#include "gui_dx11.h"
#include "gui_settings.h"
#include "job_thread.h"
#include "mosaic.h"
#include "movie.h"
#include "nd2.h"
#include "npy.h"
#include "plain_tiff.h"
#include "recording.h"
#include "recording_cache.h"
#include "recording_process.h"
#include "roi.h"
#include "roi_traces.h"
#include "s2p_view.h"
#include "tile_register.h"
#include "ui_language.h"
#include "view_process.h"
#include "view_average.h"
#include "volume3d.h"

namespace viewer {

// The window works with the library's types throughout (neo2p::core: Frame, ChannelView, gui::, view::; neo2p::core::vproc:
// Recording, Mosaic, MotionTable, ...).
using namespace neo2p::core;
using namespace neo2p::core::vproc;
namespace fs = std::filesystem;

// The display range a recording of AD values opens with.
constexpr int kDisplayLo = 8192, kDisplayHi = 16384;
// lo / hi at the given percentiles of channel c's values that are not 0 (0: no data), from a subsample.
void autoRange(const Frame& f, int c, ChannelView& v, double loPct, double hiPct);

// Helpers the window's files share.
inline std::string fmt(const char* f, ...) {
    char b[1024];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(b, sizeof(b), f, ap);
    va_end(ap);
    return b;
}

inline const ImVec4 kWarn(1.0f, 0.55f, 0.4f, 1.0f);

inline bool japaneseTooltips() { return gui::japaneseTooltips(); }

inline std::string tipText(const std::string& en, const std::string& ja) {
    return japaneseTooltips() && !ja.empty() ? ja : en;
}

// Wrapped at 42 font sizes (2026-12-26: ImGui's SetTooltip puts a sentence on one line as wide as the screen).
inline void tip(const std::string& t) {
    if (t.empty() || !ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled) || !ImGui::BeginTooltipEx(ImGuiTooltipFlags_OverridePrevious, ImGuiWindowFlags_None)) return;
    ImGui::PushTextWrapPos(ImGui::GetFontSize() * 42.f);
    ImGui::TextUnformatted(t.c_str());
    ImGui::PopTextWrapPos();
    ImGui::EndTooltip();
}

inline void tip(const std::string& en, const std::string& ja) { tip(tipText(en, ja)); }

inline std::string u8(const fs::path& p) { return p.u8string(); }

inline bool startsWith(const std::string& s, const char* p) { return s.compare(0, std::strlen(p), p) == 0; }

class ViewerApp {
public:
    // start: opened at once; with more after it (neo2p-view A B ...): those recordings joined in time (a session)
    explicit ViewerApp(const fs::path& start, const std::vector<fs::path>& more = {});
    ~ViewerApp();

    void frame(float scale);

private:
    // ------------------------------------------------------------------ opening
    void openPath(const fs::path& p);
    void goHome();  // Home: the recording let go (its ROIs written), back to the start screen
    void togglePlay();  // Play / Pause (Proj None when a projection over time is shown)

    // Recently opened folders and files ("a list of recently opened folders / files right after
    // starting, for quick access"): ~/.neo2p/neo2p-view_recent.json, the newest first, at most 20. As a table (
    //"the recent list as a proper table, easier to read"): name, kind, when, folder, a × to take it off;
    // at the start (nothing open) across the image area, with a recording open in Recent's popup.
    // Each entry one recording: a folder of one recording by its folder, else the recording's own file
    // (its first Config_*.txt or TIFF / ND2 / DCIMG; a tiling: its folder): recordingKey.
    struct Recent {
        std::string path;  // UTF-8
        int64_t opened = 0;  // unix seconds
        std::string label;   // its name as listed (else the path's last part)
        std::vector<std::string> paths;  // a session: its recordings (the files that name them), joined in this order
    };
    static fs::path recentFile() { return errorlog::directory() / "neo2p-view_recent.json"; }
    void loadRecent();
    void saveRecent() const;
    void addRecent(const fs::path& p, const std::string& label = "", const std::vector<std::string>& paths = {});
    void openRecent(Recent r);  // a session's: its recordings joined; else the path
    std::string recordingKey(const Entry& e) const;  // the entry of entries_ e as recent_ and the previews name it
    // A folder of several recordings opened: listed at the start for one to be chosen (entries_), their
    // previews as the recent list's; Back to Recent goes back.
    fs::path chooseIn_;
    std::vector<std::string> chooseKeys_;
    std::vector<uint8_t> chooseJoin_;  // ticked to be joined (Open joined)
    int hoveredChoose_ = 0;
    bool listMoved_ = false;  // the start screen's row moved by a key: scrolled into view
    // Up / Down move the chosen row of n, Home / End to the ends; true when Enter is pressed (open it)
    bool listKeys(int& sel, int n);
    void openJoined(const std::vector<fs::path>& files, const std::string& label, bool fromRecent = false);
    void chooseStart();
    void openFolder();  // Open folder...
    // Whether each entry is there, looked at once while it is listed, by at most 4 threads (detached:
    // a file server not answering holds up neither the others nor the window, nor its closing). Before: a file system
    // query of every entry at every frame (on the file server's paths, the window waited on the network).
    // With its size ("the size too"): a file's; a folder's files directly in it (not its folders': a file
    // server's tree would take long); a Config_<name>.txt its <name>*.dat.
    // One check per path at a time (a review: a path on a file server that does not answer held a thread that
    // never returned, and each change of the list started another): a path still being checked is not checked again, its
    // result is awaited where it is.
    struct RecentProbe {
        std::atomic<int8_t> state{-1};    // -1 not known yet, 0 not there, 1 a file, 2 a folder
        std::atomic<int64_t> bytes{-1};   // -1 not known (yet)
        // When it was recorded ("the recording date too"): its data's last write [unix s] (written until the
        // recording ended), the newest of the files counted for bytes; -1 not known (yet).
        std::atomic<int64_t> recorded{-1};
        std::atomic<bool> done{false};    // its thread has finished
    };
    std::map<std::string, std::shared_ptr<RecentProbe>> recentProbes_;  // by path: those in recent_
    const RecentProbe* recentProbe(size_t i) const;
    const RecentProbe* probeOf(const std::string& path) const;
    static void probeRecent(const std::string& path, RecentProbe& r) noexcept;
    void checkRecent();  // recent_'s and chooseKeys_'s
    int recentState(size_t i) const;
    int64_t recentBytes(size_t i) const;
    int64_t recentRecorded(size_t i) const;
    // The table; the entry clicked (-1 none). height 0: as tall as its rows.
    int recentTable(const char* id, float height);
    // Left: with a recording open, Recent and its popup (the table).
    void recentPanel();
    // The image area with nothing open: the table across it.
    void recentStart();
    void startLogo();  // the logo above the start screen (res/neo2p-banner.png)
    gui::Texture logoTex_;
    bool logoTried_ = false;
    // A preview of each recently opened entry: made when it is opened (the first image shown, at most
    // 480 px, and what it is), kept in ~/.neo2p/thumbs/<hash of its path>.png and .json; at the start, the row under the
    // mouse (the last one, else the newest) shown below the table, its image on the left and what it is on the right.
    static fs::path thumbBase(const std::string& recentPath);
    void saveThumbMeta();           // finishLoad: what the recording is
    // imagePanel: rows_ (tile_.width x outH; its h / w aspect) as the preview when better than the one kept (
    //the motion-corrected mean > the mean > a frame; a Z stack: its frame, for now)
    void saveThumbImage(const std::vector<uint32_t>& rgba, int sw, int sh, double aspect);
    // true: its Open pressed. footer: the large button's text when it is not to open this entry (Open joined)
    bool recentPreview(const std::string& path, int64_t opened, float height, const std::string& footer = "");
    std::string lastRecent_;        // the entry the recording shown was opened from (addRecent)
    bool thumbPending_ = false;
    int thumbRank_ = -1;            // the preview kept: 0 a frame, 1 the mean, 2 the motion-corrected mean (-1 none)
    // The mean made on a thread when a recording is opened (and again once its motion correction is there), from
    // _cached when made before: the planes side by side when 2 or more (at most 4), grey, as the preview .
    struct ThumbJob {
        std::thread th;
        std::atomic<bool> cancel{false}, done{false};
        std::atomic<int> progress{0};
        std::string forPath;
        int rank = 0, w = 0, h = 0, planes = 1;
        std::vector<uint8_t> rgb;
    };
    std::unique_ptr<ThumbJob> thumbJob_;
    bool thumbMotionTried_ = false;
    int thumbPlanes_ = 1;           // the planes side by side in the preview kept (drawn with a gap between them)
    void startThumbMean();
    void pollThumb();
    void cancelThumb();
    void writeThumb(const std::vector<uint8_t>& rgb, int w, int h, int rank, int planes = 1);
    int hoveredRecent_ = 0;
    std::string previewFor_;        // the entry previewTex_ / previewMeta_ are of
    gui::Texture previewTex_;
    nlohmann::json previewMeta_;
    fs::path previewReveal_;        // what Show in Finder / Explorer selects (empty: not there), found once per entry

    void load(int i);

    // The frames' times (times_: frameTimes, the ROI traces' axis), read when a recording is opened.
    void loadTimes();
    void unload();  // the recording shown and its jobs let go (load)
    // Opening off the window's thread, with a bar (a progress bar while a folder / file is read), in two
    // steps, each a thread whose result pollOpen (frame) takes:
    //   listing (openPath): openRecording on the folder / file. What is shown stays and can be used; nothing is
    //     changed if no recording is found there.
    //   open (startLoad: after a listing, or load(i)): the recording shown is let go first (its ROIs written), then
    //     openEntry / openMosaic. Nothing is shown meanwhile, as when the open ran on the window's thread.
    // One at a time: the controls that open are off meanwhile, a drop waits (droppedWhileOpening_).
    struct OpenJob {
        std::thread th;
        std::atomic<bool> finished{false};
        OpenProgress prog;
        bool listing = false;
        fs::path given;       // (listing) openPath's folder / file
        int index = 0;        // (open) entries_[index]
        bool listed = false;  // (listing) openRecording found recordings
        std::vector<Entry> list;
        int pick = 0;
        bool opened = false;
        std::unique_ptr<Recording> rec;
        std::unique_ptr<Mosaic> mosaic;
        std::string err;
    };
    std::unique_ptr<OpenJob> openJob_;
    fs::path droppedWhileOpening_;  // the last one only
    bool leaveRecording();
    void startLoad(int i);
    void pollOpen();
    void finishLoad(OpenJob& j);
    // The 3D view's PSF: the objective the recording was made with (its Config's "Objective lens" line, "LWD16X, 16x,
    // Water, NA:0.80, WD:3.0"): its NA and immersion, the PSF the diffraction limit. Set again only when the objective
    // changes, so a PSF typed in stays for the recordings of the same objective. (The earlier viewer also takes the
    // rig's measured PSF from rig.yaml; neo2p has no rig files.)
    void opticsFor(const std::string& line);

    void browse();

    void setError(const std::string& e);

    // ------------------------------------------------------------------ moving through it
    // The axis the slider steps and play runs along: time, or Z for a stack of single volumes.
    int& along() { return ref_->T > 1 ? t_ : z_; }
    int alongCount() const { return ref_->T > 1 ? ref_->T : ref_->Z; }

    void step(int& v, int n, int d);
    // t_ or z_ changed: a projection along the other axis is computed again.
    void moved(const int& v);

    void keys();

    // Up to 240 frames/s: as many frames on as the time since the last step holds, so the speed
    // does not stop at the screen's refresh rate (the frames between are not drawn).
    void play();

    // ------------------------------------------------------------------ processing 
    // The motion correction (measured on a thread for every path, kept as <name>_motion.json beside the
    // recording and read from it when it is opened again) and, on Z stacks, the 3D filters (the current
    // time's steps of the paths shown, on a thread). Shown, projected, built in 3D and exported.
    ViewProc proc() const;
    fs::path scanFile() const;
    void loadScan();
    void startScan(const fs::path& import = {});
    void cancelScan();
    void pollScan();
    void scanControls();
    void applyScanChoice();
    void scanChanged();
    std::shared_ptr<const ViewScan> shownScan() const { return scanOn_ && !scanDirty_ && !mosaic_ ? scan_ : nullptr; }
    std::string scanId() const { const auto v=shownScan(); return v ? v->id() : ""; }
    bool motionCompatible() const { return motion_ && motion_->scanFingerprint==scanId(); }
    bool alignCompatible() const { return align_ && alignReferenceOk_ && align_->scanFingerprint==scanId(); }
    struct ScanJob {
        std::thread th;
        std::atomic<bool> cancel{false}, done{false};
        std::shared_ptr<ViewScan> out;
        std::string err, saveErr;
    };
    // <name>_motion.json: read from _cached (or beside the recording, before 2026-10-29), written to _cached.
    fs::path motionFile() const;
    fs::path motionFileToWrite() const;
    bool loadMotion(bool requested=false);
    struct MotionJob {
        std::thread th;
        std::atomic<bool> cancel{false}, done{false};
        std::atomic<int> progress{0};
        int total = 0;
        std::shared_ptr<MotionTable> out;
        std::string err, saveErr;
    };
    void cancelMotion();
    void startMotion();
    void pollMotion();
    void pollFrameTimes();  // a DCIMG's footers read after opening (Recording::footersLater): the axes read again
    void afterProcChange();

    // ------------------------------------------------------------------ alignment to another day 
    // The reference day chosen (a recording or an image), aligned on a thread (AlignTable: the summary images,
    // motion-corrected when measured), kept as _cached\<name>_align.json and read when it is opened again (also from
    // beside the recording, before 2026-10-29). Shown (Display "Align to ref", also for the ROIs' traces), overlaid
    // (the means, red / cyan) and exported.
    bool alignable() const { return rec_ && !mosaic_ && rec_->Z == 1; }
    std::shared_ptr<const AlignTable> shownAlign() const { return alignOn_ && alignable() && alignCompatible() ? align_ : nullptr; }
    fs::path alignFile() const;
    fs::path alignFileToWrite() const;
    void loadAlign();
    void chooseReference();
    struct AlignJob {
        std::thread th;
        std::atomic<bool> cancel{false}, done{false};
        std::atomic<int> progress{0};
        int total = 0;
        bool imagesOnly = false;  // the overlay's images for a table read from the file
        std::shared_ptr<AlignTable> out;
        std::vector<std::vector<std::vector<double>>> mine, theirs;
        std::string note, err, saveErr;
    };
    void cancelAlign();
    // imagesOnly: the summary images again (the overlay after reopening), the alignment kept.
    void startAlign(bool imagesOnly);
    void pollAlign();
    // The overlay's frame of plane s (the reference day's mean in channel 0, this day's in 1, aligned when shown so),
    // scaled to 0 .. 10000 between each one's 0.5 and 99.8 percentiles; false when its images are not there.
    bool overlayFrame(int s, Frame& f) const;
    bool overlayShown() const { return overlay_ && alignable() && alignCompatible() && ovFor_ == align_ && !proj_; }
    void alignControls();
    // The filtered steps (Z stacks), the current time's, for the paths shown.
    struct StackJob {
        std::thread th;
        std::atomic<bool> cancel{false}, done{false};
        std::string key;
        std::map<int, std::vector<Frame>> out;
    };
    std::string stackWanted() const;
    std::vector<int> shownPlanes() const;
    const std::vector<Frame>* readyStack(int s) const;
    void cancelStack();
    void maintainStack();
    void processingControls();

    // ------------------------------------------------------------------ TIFF 
    // exportTiff on a worker thread, with what the Export block says (exportOptions).
    struct Export {
        std::thread th;
        std::atomic<bool> cancel{false}, done{false};
        ExportProgress prog;
        int total = 0;
        std::string err, what;
        fs::path path;
    };
    void cancelExport();
    // The Export block's choices: only what can go on this recording.
    bool motionForExport() const { return motionCompatible() && !mosaic_; }
    bool projForExport() const { return ref_ && (ref_->T > 1 || ref_->Z > 1); }
    bool exportOverZ() const { return ref_->T > 1 && ref_->Z > 1 ? exportAxis_ == 1 : ref_->Z > 1; }
    // The 3D filters go on the frames and on projections over Z (not over time).
    bool filtersForExport() const { return ref_ && ref_->Z > 1 && (exportFrames_ || exportOverZ()); }
    // What "Export TIFF" writes: the frames and the projections ticked, each its own file
    // (0 the frames, 1 Mean, 3 Std, 2 Max).
    std::vector<int> exportItems() const;
    // Item `mode`'s options (exportItems; 0: the frames).
    ExportOptions exportOptions(int mode = 0) const;
    // Item `mode`'s file for the path chosen: as chosen when it is the only one, else the frames there and each
    // projection beside it (<chosen>_mean.tif, _std, _max).
    static fs::path itemPath(const fs::path& chosen, int mode, size_t items);
    void startExport();
    // The movie of every path (Export's Movie, ; writeMovie): the Export block's paths, motion correction
    // and alignment; the display's colours, ranges, channels (Merge / Split), Subtract min and interpolation.
    struct MovieJob {
        std::thread th;
        std::atomic<bool> cancel{false}, done{false};
        std::atomic<int> progress{0};
        int total = 0;
        std::string err;
        fs::path path;
    };
    void cancelMovie();
    MovieOptions movieOptions() const;
    void startMovie();
    void pollMovie();
    void pollExport();

    // ------------------------------------------------------------------ projections
    // The mean or the maximum over time (at this Z) or over Z (at this time), every signal channel
    // (of every tile), on a worker thread.
    struct Projection {
        std::thread th;
        std::atomic<bool> cancel{false}, done{false};
        std::atomic<int> progress{0}, before{0};  // frames done in this recording, in those before it
        int total = 0;
        bool corrected = false;               // from the motion-corrected frames
        std::vector<std::vector<float>> out;  // per recording (tile): [signal][y][x]
    };
    std::vector<const Recording*> sources() const;

    void cancelProjection();
    void startProjection();
    void pollProjection();

    // Plane s (a path) at the current place: the projection when one is on and ready; aligned to the reference day
    // when shown so (after the motion correction; a projection: the projection).
    // pxMin: Subtract min > Per pixel on the frames that come from the recording (pxMinInRaw), before their motion
    // correction; false for the ratio's (of the values).
    bool planeFrame(int s, Frame& f, bool pxMin = true) const;
    bool planeFrameRaw(int s, Frame& f, bool pxMin = true) const;
    // Plane s's frame shown comes from the recording's frames (not a projection, a filtered stack): the per-pixel minimum
    // goes on them in planeFrameRaw; else (projections, stacks) on what is shown, after (imagePanel).
    bool pxMinInRaw(int s) const;
    // Display's Average: plane s's frames t_ - N + 1 .. t_ at z_ that are there (motion-corrected
    // first by m; less the per-pixel minimum before that with pxMin), their mean. The frames are kept for the next step
    // (one new frame a step when playing).
    bool averagedFrame(int s, const MotionTable* m, Frame& f, bool pxMin = false) const;
    // Ratio ("show the ratio of plane 2 to plane 1"): plane ratioNum_ over plane ratioDen_, channel
    // ratioCh_, each less the AD zero and ratioOff_, as one more tile (after the paths) through a colormap from ratioLo_ to
    // ratioHi_. ROIs put on it (kRatioPlane) trace the same ratio of their means. Not on tilings.
    static constexpr int kRatioScale = 1000;  // the ratio tile's values: ratio x this (int16), INT16_MIN where none
    // Its LUT's choices: colormaps, then one colour from black.
    static constexpr const char* kRatioCmaps[] = {"grey", "hot", "viridis", "turbo", "jet", "RdBu", "green", "magenta", "red", "cyan", "yellow", "blue"};
    bool ratioShown() const {
        return ratioOn_ && rec_ && !mosaic_ && rec_->planes > 1 && ratioNum_ < rec_->planes && ratioDen_ < rec_->planes;
    }
    // The same path over itself ("the same channel twice shows the rate of change, as the imager does", as the acquisition software's "the
    // same channel twice: F / B"): F / F0 (R) and dF/F0 = F / F0 - 1 (ΔR/R0), F0 each pixel's mean F over time (the R0
    // job's, the zero and the Offset off); a time series only. Its ROIs trace F (less the zero and the Offset).
    bool ratioSame() const { return ratioNum_ == ratioDen_; }
    bool ratioNeedsR0() const { return ratioDelta() || (ratioSame() && rec_ && rec_->T > 1); }
    // The ratio into f: one channel, ratio x ratioScale(). pairs: (num, den) frames, one pair, or Display's Average's
    // window (each pair's own ratio per pixel, then their mean: the ratio is per pixel).
    void makeRatio(const std::vector<std::pair<const Frame*, const Frame*>>& pairs, Frame& f) const;
    // A projection is shown: ΔR/R0 is not made of it (R0 is the frames' ratios' mean; a projection's ratio is not one).
    bool ratioOnProjection() const { return proj_ && projReady_ && !projOuts_.empty(); }
    void ratioControls();     // Paths: on, the paths, the channel, the offset
    void ratioLutControls();  // Display: its own LUT and range
    // ΔR/R0 (a ratio dF/F, as (g ./ v) ./ base3 - 1 with base3 = mean(g) / mean(v) in another form):
    // R0 per pixel the mean over time of its own ratio R(t) ("the ratio is the division pixel by pixel";
    // before, the mean numerator over the mean denominator), from ratioSkipS_ on (Max frames spread evenly, as the
    // projections), motion-corrected as shown, the frames whose denominator is not above the zero left out. Made on a
    // thread (R0Job) and kept (r0_, for r0Key_, which has the offset in it: each R(t) is of the values less it).
    bool ratioDelta() const { return ratioMode_ == 1 && rec_ && rec_->T > 1; }
    int ratioScale() const { return ratioDelta() ? 10000 : kRatioScale; }  // ΔR/R0: its fraction x 10000 (0.01 %)
    struct R0Job {
        std::thread th;
        std::atomic<bool> cancel{false}, done{false};
        std::atomic<int> progress{0};
        int total = 0;
        std::string key;
        std::vector<float> r0;
    };
    std::string r0Wanted() const;  // the key of the means ΔR/R0 needs now, "" none
    int r0First() const;           // the first frame R0 takes (ratioSkipS_)
    bool r0Ready() const { return !r0_.empty() && r0Key_ == r0Wanted(); }
    void maintainR0();
    void cancelR0();

    // What is shown: the recording, or the canvas of the tiles.
    int viewW() const { return mosaic_ ? mosaic_->W : ref_->W; }
    int viewH() const { return mosaic_ ? mosaic_->H : ref_->H; }
    double stepX() const { return mosaic_ ? mosaic_->stepX : ref_->cfg.step[1]; }
    double stepY() const { return mosaic_ ? mosaic_->stepY : ref_->cfg.step[2]; }

    // ------------------------------------------------------------------ controls (left)
    void controls();

    // Export: at the bottom left, always in view. What the TIFF gets is chosen here
    // alone: the paths, the motion correction, the 3D filters (Processing's sizes), a projection, the
    // offset; nothing shown (Display, Paths, the projection shown) goes into it.
    // The signal extraction (suite2p's, above Export, in a window of its own): this exe again with
    // --extract and this recording's first Config (or TIFF), as its own process (s2p_gui.cpp).
    void openExtraction(const wchar_t* mode = L"--extract");
    // A suite2p project (dropped, or given at start) opened in the signal extraction window, as its own process.
    void openProject(const fs::path& root);
    void exportPanel();

    void dimRow(const char* label, int& v, int n);

    // The tiles: which way they go (to check rig.yaml's stage.image_x / image_y by the seams), and
    // their outlines.
    void mosaicControls();

    void info();

    // The detector of AD channel c (1 = ch1): a file with ch2 alone shows it as ch2, in ch2's colour.
    int chNumber(int c) const { return ref_ && c < int(ref_->chNo.size()) ? ref_->chNo[size_t(c)] : c + 1; }
    std::string chName(int c) const;
    // Whether AD channel c is a PMT's delayed copy (time-multiplex): session.json's detectors, else its name.
    bool chDelayed(int c) const;
    std::string lutColourName(int c) const;

    // As the acquisition software's Display: ch Merge / Split with Auto Once at the right,
    // Interp x / y, Saturation and Reset, the colours, each channel's range.
    void displayControls();
    void averageControl();  // Display's Average, at the bottom of its Play group
    void timeControls();  // the t / Z section: dimRow, playback, projections

    // Subtract min (the whole recording's darkest value, to see the brightness above it; before, the
    // image shown's): plane s's channel c's least value over every t and Z (recordingMin; on a mosaic, of every tile)
    // less the AD zero, by which its ranges move; 0 while not known. Read from _cached\<name>_min.json, else measured
    // on a thread and kept there.
    int minShift(int s, int c) const;
    struct MinJob {
        std::thread th;
        std::atomic<bool> cancel{false}, done{false};
        std::atomic<int> progress{0}, before{0};  // t * Z + z done in this recording, in those before it
        int total = 0;
        std::vector<std::vector<int>> out;
    };
    void cancelMin();
    void startMin();
    void pollMin();
    // Subtract min per pixel (for the display and the TIFF export): each pixel's least value over the
    // recording (cachedPixelMin), made on a thread; not on tilings.
    struct PxMinJob {
        std::thread th;
        std::atomic<bool> cancel{false}, done{false};
        std::atomic<int> progress{0};
        int total = 0;
        PixelMin out;
    };
    bool pxMinUsable() const { return rec_ && !mosaic_; }
    void cancelPxMin();
    void startPxMin();
    void pollPxMin();

    // ------------------------------------------------------------------ image (right)
    void imagePanel();

    // ------------------------------------------------------------------ ROIs (as the acquisition software)
    // Right-click on an image adds a ROI there (a diameter in µm: the size set when it was put) or
    // removes the one under the mouse; a left-click picks one, dragged it moves . Each one's mean per
    // channel over the whole recording - along time, or along Z for a Z stack (T = 1) - and its neuropil ring's are
    // computed on a thread (RoiTracer: a ROI put meanwhile joins it) from the frames as shown (motion-corrected when
    // "Motion-corrected" is on) and drawn in a column right of the images; a click there goes to that frame. Not on tilings.
    static constexpr float kNeuropilGapUm = 2;  // between a ROI's edge and its neuropil ring
    RoiScale roiScale() const;
    bool roiAlongT() const { return ref_ && ref_->T > 1; }
    // The recording's frames (t) per second from their times; 0 when unknown.
    double recordingRate() const;
    Roi* roiById(int id);
    void removeRoi(int id);
    // Clear all (the cache too): every ROI, their traces, and _cached's <name>_rois.json and current _traces_obs5.f32.
    void clearRois();

    // Right-click on tile `at` at image pixel (x, y): removes the ROI there, else adds one on that tile alone
    // (its plane, its lane: the direct and delayed images apart, and its channel); with Ctrl on every tile (roi.h).
    void roiClick(const std::vector<RoiTile>& tiles, RoiTile at, float x, float y, bool every);
    // Left-click on tile t at image pixel (x, y): picks the ROI there (none there: none picked) and holds it.
    void roiPick(int t, RoiTile at, float x, float y);
    // While the left button stays down after picking on tile t: the ROI follows the mouse (its traces are asked for
    // when the button goes up: maintainRois).
    void roiDrag(int t, float x, float y, int W, int H);
    void drawRois(RoiTile at, ImVec2 p0, float w, float hh, int W, int H) const;

    // Display's Rotate ("a rotate in Display"): the images turned rot_ quarter turns clockwise,
    // display only. Everything drawn on or picked from a tile (at p0, w x h on screen, of an image W x H) goes through
    // these: image coordinates (x in [0, W), y in [0, H), a pixel's centre at +0.5) to the screen and back, and an
    // image's half axes (rx along x, ry along y) as the screen's radii.
    // rows_ (tile_.width x prepH, as view::prepare made it, or tile_.rgba directly) unrotated into tex.
    int rot_ = 0;
    ImVec2 toScreen(float x, float y, ImVec2 p0, float w, float h, int W, int H) const;
    void fromScreen(ImVec2 m, ImVec2 p0, float w, float h, int W, int H, float& x, float& y) const;
    ImVec2 screenAxes(float rx, float ry, float w, float h, int W, int H) const;

    // ------------------------------------------------------------------ the nonrigid blocks 
    // Processing's Dots / Arrows over the images, as the acquisition software's: the grid of the Block size chosen, or,
    // once measured with it, the shown frame's blocks (measured or not) and their own shifts x 5.
    // The blocks as chosen now (Block [px] and Square on the open recording's pixel size): block x blockH, blockH 0 = square.
    MotionOptions blockChosen() const {
        MotionOptions o;
        const bool um = motionBlockUm_ && rec_ && rec_->scaleKnown;
        o.setBlock(motionBlock_, um, um ? rec_->cfg.step[1] : 0, um ? rec_->cfg.step[2] : 0);
        return o;
    }
    bool measuredBlocks() const {
        const MotionOptions o = blockChosen();
        return motionCompatible() && motion_->opt.nonrigid && motion_->opt.block == o.block && motion_->opt.blockH == o.blockH;
    }
    void drawBlocks(int s, int lane, ImVec2 p0, float w, float hh, int W, int H) const;

    // What the traces are for, but the ROIs: the recording, the axis and the place on the other one, the frames as
    // shown. A change starts them all again (a new RoiTracer).
    std::string roiContext() const;
    // The same for _cached\<name>_traces_obs5.f32: the motion correction and the alignment by their files' stamps. "" when they
    // cannot be named (computed but not saved).
    std::string roiCacheContext() const;
    fs::path tracesFile() const;
    nlohmann::json tracesWant(const std::string& ctx) const;
    struct KeyedTrace {
        std::string key;    // the pixels it is of (roiPixels)
        RoiTrace trace;
        long long gen = 0;  // when it came (shownTrace's key)
    };
    // Each ROI's pixels, its neuropil's and their key (the trace's name: the same pixels, the same trace), made again
    // when the ROIs, their sizes or the neuropil change (not every frame).
    struct RoiPixels {
        std::string key;
        std::vector<uint32_t> idx, np;
    };
    const std::map<int, RoiPixels>& roiPixels();
    void cancelRoiJob() { tracer_.reset(); }
    // Each frame: the traces done taken; the ROIs without one (or whose pixels changed) read from _cached or given to the
    // tracer, those gone taken from it; all of them written to _cached when none is left to compute.
    void maintainRois();
    // The ROIs (set once, read again the next time): _cached\<name>_rois.json, written when they or
    // the size set change (not while a size is being set or a ROI dragged), read when the recording is opened.
    fs::path roisFile() const;
    std::string roisKey() const;
    void saveRois();
    bool writeRois();
    void loadRois();

    // The channels ROI r is drawn in (no channel to choose, a ROI is on its plane's channel): its own,
    // else (put on a tile of several) those of its lane.
    std::vector<int> roiChannels(const Roi& r) const;
    // The baseline's window, points on either side: baseWin_ seconds (frames when the times are not known).
    int baseHalf() const;
    // ROI r's traces as drawn, one per channel: the neuropil taken off (F - r Fneu), F0 (the baseline: the running
    // percentile; without it, for ΔF/F, the trace's 20th percentile), ΔF/F (F0 below 1 taken as 1) or F - F0, then the
    // time filter. Made again when the trace or a choice changes, not every frame.
    struct ShownTrace {
        std::string key;
        std::vector<int> chans;
        std::vector<std::vector<float>> y;
    };
    const ShownTrace& shownTrace(const Roi& r, const KeyedTrace& kt);

    // The column right of the images: the choices, then one plot per ROI (time / Z linked across them).
    void roiPanel();

    // ------------------------------------------------------------------ 3D 
    // One plane's (path's) Z steps at the current time, a recording's or a tiling's put together,
    // made into a volume on a thread (volume3d.h: binned, resampled along Z, optionally deconvolved)
    // and drawn on the GPU from any angle. Built again when the recording, plane or time changes,
    // or with Rebuild after the options.
    bool show3d() const { return view3d_ && ref_ && ref_->Z > 1; }
    std::string volSource() const;
    std::string volOptionsKey() const;
    void cancelVolume();
    void startVolume();
    void pollVolume();

    void volumeControls();

    void volumePanel();

    void saveVolume();

    std::unique_ptr<Export> export_;
    // The Export block (exportOptions).
    bool exportPlane_[kMaxPlanes] = {};                // the paths written (all, on opening)
    bool exportMotion_ = true;                         // motion-corrected frames, when measured
    bool exportMedian_ = false, exportGauss_ = false;  // the 3D filters (Z stacks), with Processing's sizes
    // Export's Movie: the format (MovieOptions::Format), a gap, the frames averaged, the AVI's speed
    // (the recording's on opening), the job, what was written last.
    int movieFormat_ = MovieOptions::kAvi, movieAverage_ = 1;
    bool movieGap_ = false;
    float movieFps_ = 10;
    float movieFpsAuto_ = 10;  // movieFps_ as the recording's times gave it (pollFrameTimes: unless typed in since)
    std::unique_ptr<MovieJob> movieJob_;
    std::string movieNote_;
    fs::path moviePath_;
    int exportAxis_ = 0;                               // the projections over 0 time, 1 Z
    bool exportFrames_ = true, exportMean_ = false, exportStd_ = false, exportMax_ = false;  // each its own file
    bool exportOffset_ = false;                        // int16 with the AD zero taken off (Subtract offset)
    int exportInterp_ = 0;                             // square pixels: 1 x interpolated, 2 y, 0 as recorded
    float exportH_ = 0;                                // the block's height, last drawn
    std::string exportWhat_;                           // what the last file got (ExportOptions::describe)

    bool scanOn_ = false, scanDirty_ = false, scanManual_ = false, scanMetadata_ = false;
    bool scanLongKernel_ = false;
    int scanParity_ = 0, scanFrames_ = 400;
    double scanFill_ = 0.;
    std::shared_ptr<const ViewScan> scan_;
    std::unique_ptr<ScanJob> scanJob_;
    std::string scanErr_;
    gui::ScanPrompt scanPrompt_;
    bool motionOn_ = false, motionNonrigid_ = true;
    int motionBlock_ = MotionOptions().block;  // nonrigid: the blocks' side (px)
    // Square: the blocks about square on the sample, not in pixels (MotionOptions::setBlock;
    // lines skipped: 0.70 x 2.78 um/px gave 3 rows of 89 x 356 um blocks). motionBlock_ is then the longer side.
    bool motionBlockUm_ = false;
    int motionPasses_ = 1;                              // a time series measured this many times (MotionOptions::passes)
    int motionMaxRigid_ = MotionOptions().maxRigid, motionMaxBlock_ = MotionOptions().maxBlock;  // the search (px)
    std::string extractErr_;                            // opening the signal extraction window failed
    std::map<std::vector<fs::path>, DWORD> extractionWindows_;  // last extraction opened here for each recording/session
    bool blockPoints_ = false, blockArrows_ = false;   // the blocks over the images (drawBlocks)
    std::shared_ptr<const MotionTable> motion_;  // this recording's (measured, or read from <name>_motion.json)
    std::unique_ptr<MotionJob> motionJob_;
    std::string motionErr_;
    // The alignment to another day (2026-10-26): its table (aligned, or read from <name>_align.json), the reference
    // chosen, whether shown / overlaid / exported, the overlay's mean images (per plane; for the table ovFor_).
    std::shared_ptr<const AlignTable> align_, ovFor_;
    std::unique_ptr<AlignJob> alignJob_;
    fs::path alignRef_;
    bool alignOn_ = false, overlay_ = false, exportAlign_ = true;
    bool alignReferenceOk_ = true;
    std::string alignErr_, alignNote_;
    std::vector<std::vector<double>> ovRef_, ovMine_;
    bool medianOn_ = false, gaussOn_ = false;
    int medSize_[3] = {3, 3, 3};
    float sigma_[3] = {1, 1, 1};
    std::unique_ptr<StackJob> stackJob_;
    std::map<int, std::vector<Frame>> stack_;  // the filtered steps at stackKey_, by path
    std::string stackKey_;
    mutable motion::ThreadPool uiPool_;  // the correction of the frames shown
    std::string exportNote_;
    fs::path exportPath_;

    bool view3d_ = false;
    std::string psfFor_;                              // the objective the PSF was last set for (opticsFor)
    vol::Optics optics_;
    vol::BuildOptions volOpt_;
    vol::Volume volume_;
    vol::Renderer volRenderer_;
    vol::ViewParams volView_;
    int volPlane_ = 0;
    float volLo_[2] = {0, 0}, volHi_[2] = {1, 1};
    std::thread volJob_;
    std::atomic<bool> volCancel_{false}, volDone_{false};
    std::atomic<float> volReadProgress_{0}, volBuildProgress_{0};
    bool volBusy_ = false;
    std::unique_ptr<vol::Volume> volNew_;  // from the thread, taken once volDone_
    std::string volJobError_, volError_, volNote_, volSaved_, volBuiltFor_, volBuiltOptions_, volMemNote_;

    float scale_ = 1;
    std::vector<Entry> entries_;
    int entry_ = -1;
    int planesByFrame_ = 0;  // Planes by frame chosen (info()): applied at the next frame
    fs::path folder_;
    std::unique_ptr<Recording> rec_;
    std::unique_ptr<Mosaic> mosaic_;  // or the tiles put together
    const Recording* ref_ = nullptr;  // rec_, or the first tile: the axes, channels and planes
    std::string imageX_ = "+X", imageY_ = "+Y", rigImageX_ = "+X", rigImageY_ = "+Y";  // which way tiles go (the defaults)
    double imageScale_[2] = {1, 1}, imageRot_ = 0;  // and how far (a recording's own wins)
    bool tileFrames_ = false;
    std::string error_;
    gui::ScreenshotButton shot_;  // the camera beside Open
    std::vector<Recent> recent_;  // recently opened, the newest first
    int t_ = 0, z_ = 0;
    bool playing_ = false;
    float fps_ = 10;
    double playAt_ = 0;
    int proj_ = 0, projAxis_ = 0;  // projection: 0 none, 1 mean, 2 max; over 0 time, 1 Z
    // A projection over time shown in the window takes at most this many frames, spread evenly (a long
    // recording's mean took long); 0: every frame. Not the export's (its projections are of every frame).
    int projMaxFrames_ = 500;
    std::unique_ptr<Projection> job_;
    std::vector<std::vector<float>> projOuts_;  // per recording (tile)
    bool projReady_ = false;
    bool projCorrected_ = false;  // projOuts_ made from the motion-corrected frames
    bool planeOn_[kMaxPlanes] = {};
    // ROIs (roiPanel): theirs, the size set, the one picked / held, the plot's choices, the traces and what they were
    // made for.
    std::vector<Roi> rois_;
    int nextRoi_ = 1;
    float roiUm_ = 10;                              // for the ROIs put next
    bool roiPx_ = false;                            // its size set in pixels (x) rather than µm 
    // The pixel size typed in the Recording section: the fields, and one to keep and open with
    double pxEdit_[2] = {0, 0};
    bool pxApply_ = false;
    double pxApplyVal_[2] = {0, 0};
    void pixelSizeControls();
    // The local cache: for a recording on a file server, the folder suggested, its files copied there
    // (on a thread), the recording opened again to read from the copies. viewer_app.cpp.
    void localCacheControls();
    void refreshLocalCache();
    void pollLocalCache();
    struct CacheJob {
        std::vector<fs::path> files;
        std::atomic<int64_t> done{0};
        int64_t total = 0;
        std::atomic<bool> cancel{false}, finished{false};
        std::string err;
        const void* forRec = nullptr;  // the recording it was started for
    };
    std::shared_ptr<CacheJob> cacheJob_;
    const void* cacheFor_ = nullptr;  // the recording the three below are of
    std::vector<fs::path> cacheFiles_;  // its files
    bool cacheNet_ = false;             // on a file server
    int cacheHave_ = 0;                 // how many of them have a copy
    uint64_t cacheUsed_ = 0;
    double cacheUsageAt_ = -1;
    std::string cacheNote_;
    int selRoi_ = 0, dragRoi_ = 0, dragTile_ = -1;  // picked (left-click), held (its id), the tile it was picked on
    ImVec2 dragOff_{};                              // the mouse less its centre, image pixels
    float neuropilUm_ = 10;                         // the neuropil ring's width (0: none)
    bool npSub_ = false;                            // F - npR_ Fneu drawn
    float npR_ = 0.7f;
    int plotMode_ = 0;                // Intensity / ΔF/F
    int plotH_ = 80;                  // each plot's height [px], 0 fit
    bool roiSmooth_ = false;          // the time filter (movingMean) on the traces shown
    int roiSmoothHalf_ = 2;           // its points on either side
    bool baseOn_ = false;             // the baseline percentile filter
    float basePct_ = 8, baseWin_ = 60;  // its percentile, its window [s] (frames without the times)
    std::unique_ptr<RoiTracer> tracer_;
    std::map<int, KeyedTrace> roiTraces_;      // by ROI id: the last done (the one before while its next is computed)
    std::map<std::string, RoiTrace> roiDisk_;  // current _cached\<name>_traces_obs5.f32's, by key
    std::map<int, ShownTrace> shown_;          // by ROI id
    std::map<int, RoiPixels> pixels_;          // by ROI id (roiPixels)
    std::string pixelsSig_, roiCtx_, roiDiskCtx_;
    long long roiGen_ = 0;
    bool roiUnsaved_ = false;           // traces done since _cached was written
    std::string linkFor_;               // the plots' shared x range (linkX0_ .. linkX1_) is for this
    double linkX0_ = 0, linkX1_ = 1;
    std::string roisSaved_;                 // roisKey() as last written to _cached\<name>_rois.json
    std::string motionStamp_, alignStamp_;  // the motion / align json's fileStamp ("" while not saved): the traces' cache key

    std::vector<GuiSettings::Lut> luts_;
    int lut_ = 0, greyLut_ = 0;
    // A recording without this rig's colours opened in Grey (Recording::rigColours, ); the LUT before, put
    // back when one of this rig's is opened next (if Grey is still the one chosen).
    bool lutGreyed_ = false;
    int lutBeforeGrey_ = 0;
    // Ratio (ratioShown): on, the planes, the channel, the offset (as the values shown), the range, the colormap
    // (kRatioCmaps), the last ratio image (its Auto and the readout) and its texture.
    bool ratioOn_ = false;
    int ratioNum_ = 1, ratioDen_ = 0, ratioCh_ = 0, ratioCmap_ = 0;
    float ratioOff_ = 0, ratioLo_ = 0.5f, ratioHi_ = 1.5f;
    bool ratioAuto_ = false;  // Auto: the range from the next ratio image (2 - 98 percentiles)
    int ratioMode_ = 0;                        // 0 R, 1 ΔR/R0 (ratioDelta)
    float ratioSkipS_ = 0;                     // R0 from this time on [s] (the MATLAB script's waitSec)
    float deltaLo_ = -2.5f, deltaHi_ = 5.f;    // ΔR/R0's range [%] (the MATLAB script's crange)
    std::unique_ptr<R0Job> r0Job_;
    std::string r0Key_;
    std::vector<float> r0_;                    // R0 per pixel (NaN where none), for r0Key_
    Frame ratioFrame_;
    gui::Texture ratioTex_;
    bool split_ = false, autoOnce_ = false;
    bool frameDirty_ = false, ratioDirty_ = false, displayDirty_ = false;
    bool framesPxMin_ = false;
    std::vector<int> shownPlanes_;
    void markFrameDirty() { frameDirty_ = ratioDirty_ = displayDirty_ = true; }
    void markRatioDirty() { ratioDirty_ = displayDirty_ = true; }
    void markDisplayDirty() { displayDirty_ = true; }
    bool xResetArmed_ = false;  // Ctrl + left pressed on a trace: all of x again on release, if not dragged
    void releaseXReset(double x0, double x1);
    bool rangeCounts_ = false;  // the ranges were last set for an ND2's values (load)
    double zoom_ = 0;  // the images' size: 0 = Fit, else screen pixels per image pixel (gui::zoomCombo)
    bool showSat_ = true;  // pixels at the range's top in the saturation colour
    int dispAvg_ = 1;      // Display's Average: the last N frames' mean shown (averagedFrame), 1 = off
    mutable std::map<std::pair<int, int>, Frame> avgFrames_;  // its frames by (plane * 2 + per-pixel min off, t), for avgKey_
    mutable std::map<int, AvgAcc> avgAcc_;                     // sliding O(1) sum accumulator per slot for avgKey_
    mutable std::string avgKey_;                               // the recording, z and motion correction they are for
    bool subMin_ = false;  // Subtract min: the recording's minimum per path and channel shown as 0 V (the ranges move)
    bool subMinPx_ = false;  // ... per pixel instead: F - Fmin shown (the frames change, the ranges stay)
    std::shared_ptr<const PixelMin> pxMin_;  // that minimum (cachedPixelMin), null while not known
    std::unique_ptr<PxMinJob> pxMinJob_;
    bool exportPxMin_ = false;  // the TIFF written as F - Fmin (Export's Subtract pixel min)
    // The per-pixel subtraction on the display now (the frames change: minShift is not added to the ranges).
    bool pxMinShown() const { return subMin_ && subMinPx_ && pxMinUsable(); }
    std::vector<std::vector<int>> recMin_;  // that minimum: [plane][channel] (recordingMin), empty while not known
    std::unique_ptr<MinJob> minJob_;
    // The frames' times on the ROI axis (frameTimes).
    std::vector<double> times_;  // each t's start [s] (frameTimes; empty: none), read when opened
    view::Options vopt_;
    ChannelView views_[kMaxChannels];
    // Display > Per plane: each plane's own range (lo, hi) per channel; the LUT and the channels' on
    // shared. planeRanges_[plane][channel], filled from views_ when it is turned on or a recording opens.
    struct PlaneRange { int lo = 0, hi = 0; };
    bool perPlane_ = false;
    int rangePlane_ = 0;  // the plane whose ranges the Display section edits
    std::vector<std::array<PlaneRange, kMaxChannels>> planeRanges_;
    void fillPlaneRanges() {  // every plane's ranges as views_' (sized to the recording's planes)
        planeRanges_.assign(ref_ ? size_t(std::max(ref_->planes, 0)) : 0, {});
        for (auto& p : planeRanges_)
            for (int c = 0; c < kMaxChannels; ++c) p[size_t(c)] = {views_[c].lo, views_[c].hi};
        rangePlane_ = std::clamp(rangePlane_, 0, std::max(0, int(planeRanges_.size()) - 1));
    }
    bool perPlaneOn() const { return perPlane_ && ref_ && ref_->planes > 1 && planeRanges_.size() == size_t(ref_->planes); }
    // The range channel c of plane s is shown with (before Subtract min's shift)
    void rangeOf(int s, int c, int& lo, int& hi) const {
        if (perPlaneOn() && s >= 0 && s < int(planeRanges_.size())) lo = planeRanges_[size_t(s)][size_t(c)].lo, hi = planeRanges_[size_t(s)][size_t(c)].hi;
        else lo = views_[c].lo, hi = views_[c].hi;
    }
    std::vector<Frame> frames_;
    Tile tile_;
    std::vector<uint32_t> rows_;
    gui::Texture texs_[kMaxPlanes * kMaxChannels];
    int texRows_ = 0, texCount_ = 0;
};

}  // namespace viewer
