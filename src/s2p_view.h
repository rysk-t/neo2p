// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// What the signal extraction window (s2p_gui.cpp) takes from the view (s2p_view.cpp): the recording opened as the
// view opens it, its motion correction (the view's _cached\<name>_motion.json, or measured as the view measures it:
// time-multiplex lanes apart), and every path's every AD channel as a plane (s2p::Source).
#pragma once
#include "interpolation.h"
#include <optional>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "s2p_post.h"
#include "s2p_run.h"

namespace s2pview {

// Consume only complete playback intervals. The remainder carries over to the next UI redraw.
inline int advanceMovieFrame(int frame, int count, double fps, double now, double& last) {
    if (last < 0 || now < last || count <= 0 || !(fps > 0)) {
        last = now;
        return frame;
    }
    const double steps = std::floor((now - last) * fps + 1e-9);
    if (steps < 1) return frame;
    last += steps / fps;
    return int((int64_t(frame) + int64_t(std::fmod(steps, double(count)))) % count);
}

// A seek changes the playhead without changing Play/Pause or the user's rate.
// During playback the reader may trail the clock. After a seek, wait for the
// exact requested frame and start a fresh interval when it reaches the screen.
struct MoviePlayback {
    int frame = 0;  // request to the reader, which may be ahead of the displayed frame
    bool playing = false;
    double last = -1;

    void stop() {
        playing = waiting = dragging = false;
        displayed = -1;
        last = -1;
    }
    int shown() const { return displayed < 0 ? frame : displayed; }
    int sliderFrame() const { return waiting || dragging ? frame : shown(); }
    void toggle(double now) {
        playing = !playing;
        if (!playing && !waiting) frame = shown();
        last = now;
    }
    void advance(int count, double fps, double now) {
        if (playing && !waiting && !dragging) frame = advanceMovieFrame(frame, count, fps, now, last);
    }
    void seek(int target) {
        frame = target;
        waiting = true;
    }
    void holdSlider(bool held, double now) {
        if (dragging && !held) last = now;
        dragging = held;
    }
    bool accept(int delivered, double now) {
        if (delivered < 0 || (delivered != frame && (waiting || dragging || !playing))) return false;
        if (waiting) last = now, waiting = false;
        displayed = delivered;
        return true;
    }
private:
    bool waiting = false, dragging = false;
    int displayed = -1;
};

// One reader per Movie worker. Keep overlapping frames so advancing by one
// frame costs only one source read, even with the longest display average.
class MovieFrameReader {
public:
    static constexpr int maxAverage = 16;
    MovieFrameReader(const s2p::Source& source, int plane) : source_(source), plane_(plane) {}
    bool read(int t, int average, std::vector<float>& out, const std::atomic<bool>& cancel);
private:
    const s2p::Source& source_;
    int plane_;
    struct Slot { int t = -1; std::vector<float> pixels; };
    std::vector<Slot> frames_;
    std::vector<double> sum_;
    std::vector<uint8_t> count_;
};

struct Motion {
    enum Mode { kAuto, kMeasure, kFile, kNone, kCache };  // persisted in detection history
    int mode = kAuto;
    bool nonrigid = true;
    int block = 128;
    std::vector<int> paths;  // measured: these paths (the planes run); empty: all. The other paths of the file kept
    // file: this file, read as it is or not at all (a result's motion_file, so a ROI added reads its frames as the result
    // was made); empty: the recording's (the session's) usual one.
    std::filesystem::path file;
    bool blockUm = false;  // blocks about square on the sample
    std::optional<neo2p::core::motion::Interpolation> interpolation;
    // File selected and validated by the shared resolver. Use the exact
    // loaded values, rather than opening a mutable recording cache twice.
    std::shared_ptr<const neo2p::core::vproc::MotionTable> resolvedTable;
    // A selected path can contain both direct and delayed channels. Only
    // require shifts for the planes actually requested by Signal Extraction.
    std::vector<int> selectedPlanes;
};

// Final resampling recorded by the run that produced these ROI results.
bool resultInterpolation(const nlohmann::json& ops, neo2p::core::motion::Interpolation& mode, std::string& err);

// What opening found, before anything is run.
struct Info {
    // Planes by frame (chosen in the extraction window too): whether it can be chosen (a TIFF / ND2 time
    // series of one plane) and how many planes the frames are split into now (1 = not split).
    bool splittable = false;
    int planesByFrame = 1;
    std::string name, label;           // the recording's name and its label as the view lists it
    std::filesystem::path folder;      // where it is (the default output: <folder>\<outName>)
    // The default output's folder name: neo2p (suite2pf before 2026-11-30); for an ND2 (many in one folder) neo2p_<name>, and a split by Planes by
    // frame adds _planes_by_frame_<n> (one split's planes are not another's), a recording whose pages are taken otherwise
    // than before 2026-12-22 _slices_<n> (Recording::pageOrder: an earlier result's planes are not these).
    std::string outName = "neo2p";
    int W = 0, H = 0, T = 0, Z = 0;
    double fs = 0;
    std::string fsFrom;
    std::string ratesDiffer;  // a session whose recordings' frame rates are not within 1 %: which (fs is 0: to be given for Run)
    std::string rateNames[2];  // its first recording and the first that differs from it, and their rates (the window's words)
    double rates[2] = {0, 0};
    std::string ratesFrom[2];  // where those come from, if not from the same place
    std::vector<s2p::PlaneSpec> planes;  // every path x AD channel (crops not known yet)
    bool motionFile = false;           // _cached\<name>_motion.json there for this recording (a session: its own file)
    double umPerPxX = 1, umPerPxY = 1;
    bool scaleKnown = false;  // the recording gives its pixel size (else 1 x 1)
    bool scaleGiven = false;  // by hand, in the main window
    double objectiveResolution = 0;  // Recording::objectiveResolution
    bool timeGatedChannels = false;  // Recording::timeGatedChannels
    std::vector<int> framesPerFile;    // a session's: each recording's frames (one recording: empty)
    std::vector<std::string> pageOrders;  // each recording's Recording::pageOrder
};
bool inspect(const std::filesystem::path& path, Info& info, std::string& err);
// The window's "Each channel as a plane": on, every channel of every path detected and extracted as a
// plane; off, the first channel and its own delayed copy. On opening it is Info::timeGatedChannels (channels that are one
// input split by time are usually other depths). Not the motion correction: a path's channels are registered together.
std::vector<char> channelPlanes(const Info& info, bool everyChannel);

// A session ("choose recordings of one folder, join them, and extract them as one session", as suite2p reads a
// folder): recordings joined in time into one movie, motion-corrected against one reference, one set of ROIs; ops.json
// has filelist and frames_per_file as suite2p's. The recordings must have the same size, paths, channels and
// time-multiplex lanes, and frame rates within 1 %.
struct Found {
    std::filesystem::path path;  // the file that names it (its Config, first TIFF or ND2)
    std::string name;
    int level = 1;  // folders down from where the search began: 1 directly there (a recording folder, or a file in it)
};
// The recordings under folder down to maxLevel, in path order.
std::vector<Found> findRecordings(const std::filesystem::path& folder, int maxLevel);
// True if path is one recording (a file, or a folder of one recording), false if a folder of recordings.
bool isRecording(const std::filesystem::path& path);
// The recording path opens to: the file that names it, and the folder its fellow recordings are in.
bool memberPath(const std::filesystem::path& path, std::filesystem::path& member, std::filesystem::path& container, std::string& err);
// A session's Info (one path: inspect): the first recording's, T all of theirs, the output beside them in the
// container folder (neo2p_<first>+<n - 1>_<digest>: every recording in its digest), or the result already
// made of exactly these recordings there (whatever its name).
bool inspectSession(const std::vector<std::filesystem::path>& paths, Info& info, std::string& err);
// The recordings an extraction result was made of (plane<k>\ops.json's filelist; one recording: empty).
std::vector<std::filesystem::path> sessionFiles(const std::filesystem::path& results);
// dir's session results (its neo2p_..._<digest> (or suite2pf_...) folders, by their filelist), the newest first: those that
// joined member (a recording's memberPath), or the one made of exactly members in this order (none: empty).
std::vector<std::filesystem::path> sessionResultsWith(const std::filesystem::path& dir, const std::filesystem::path& member);
// The recordings kept open for sessions (memberOf) other than these are let go (their files, and what they hold of them
// in memory); the window calls it when the recordings ticked change.
void keepOnlyMembers(const std::vector<std::filesystem::path>& paths);
// Whether the run that made this plane (its ops.json) took its recordings' pages as they are taken now (orders:
// Info::pageOrders). A run that kept no order read them as before 2026-12-22. suite2p's own results: true.
bool samePageOrders(const std::filesystem::path& results, const nlohmann::json& ops, const std::vector<std::string>& orders);
// (frames, orders: each recording's frames and pageOrder as the session has them; given, a result with others is not it)
std::filesystem::path sessionResultOf(const std::filesystem::path& dir, const std::vector<std::filesystem::path>& members,
                                      const std::vector<int>& frames = {}, const std::vector<std::string>& orders = {});
// A session result's time axis (frame / fs, its first frame 0; "post-process the joined recordings too"): each
// recording's file, frames and start [s] (events: none in neo2p, which
// does not read the acquisition's events.log; kept for the files' layout). False: not a session.
struct SessionAxis {
    std::vector<std::string> files;
    std::vector<int> frames;
    std::vector<double> startS;
    std::vector<std::pair<double, double>> events;
};
bool sessionAxis(const std::filesystem::path& results, double fs, SessionAxis& out);
bool sessionAxisForOps(const nlohmann::json& ops, double fs, SessionAxis& out);

// The recording opened and its motion correction ready (loaded or measured, the measurement kept in _cached as the
// view keeps it): src serves the corrected frames (and keeps the recording open while it lives); xbin 2: each pair of columns
// averaged after the correction (square pixels when x is sampled twice as finely, as the RCaMP3 settings did).
// Planes by frame chosen for each of these recordings (n planes, 1 = none): written to each one's _cached as the view's
// window writes it, so that every later open (the view, the extraction, its results) splits them the same.
bool setPlanesByFrame(const std::vector<std::filesystem::path>& paths, int n, std::string& err);
// runSplit >= 1: the Planes by frame of the run whose result is replayed (1: not split), whatever the recording's own
// choice says now (a run of the command line with --planes-by-frame leaves none beside it); 0: its own choice.
bool prepare(const std::filesystem::path& path, const Motion& m, s2p::Source& src, std::string& report, std::string& err,
             const std::atomic<bool>& cancel, s2p::Progress* progress, int xbin = 1, bool* motionFileError = nullptr, int runSplit = 0);
// The same for a session (one path: prepare). The correction is measured over every recording's frames against one
// reference and kept as _cached\<first>-<last>_<n>_<digest>_session_motion.json beside the first (their own files untouched).
bool prepareSession(const std::vector<std::filesystem::path>& paths, const Motion& m, s2p::Source& src, std::string& report, std::string& err,
                    const std::atomic<bool>& cancel, s2p::Progress* progress, int xbin = 1, bool* motionFileError = nullptr, int runSplit = 0);
// Read-only replay of a result's corrected, unfiltered movie. When the recording is offline,
// correlation requires contiguous planes while playback needs only the selected plane.
enum class ResultView { Correlation, Movie };
bool prepareCorrelationSource(const std::vector<std::filesystem::path>& paths,const std::filesystem::path& results,
    const nlohmann::json& ops,int seedPlane,s2p::Source& src,std::string& report,std::string& err,
    const std::atomic<bool>& cancel,s2p::Progress* progress=nullptr,bool preferBinary=true,ResultView view=ResultView::Correlation);
// The result's recording replayed with its Run's scan -> motion -> xbin -> alignment (no filters; never data.bin), for a
// ROI added to a scan-corrected or aligned result (Magic wand / Ellipse could not add there).
// src.replayedRun is the result's run_id.
bool prepareResultSource(const std::vector<std::filesystem::path>& paths,const std::filesystem::path& results,
    const nlohmann::json& ops,int seedPlane,s2p::Source& src,std::string& report,std::string& err,
    const std::atomic<bool>& cancel,s2p::Progress* progress=nullptr);

// The window (neo2p-view --extract PATH); also opened from the view's 「Signal extraction」.
int runWindow(void* inst, const std::filesystem::path& path, const std::vector<std::filesystem::path>& more = {});  // more: joined
// Without a window (s2p_headless.cpp; for a program operated from its own screen only, the processing alone).
// The extraction results of path: the results folder itself (a plane<k>\ops.json in it), or a recording's Info.outName
// (else the same in suite2pf..., the name before 2026-11-30; else suite2p when that is neo2p), else the newest session result it was joined into (in the folder of
// its fellow recordings); folder the recording's folder, name the recording's name (for <name>_frames.csv and events.log).
// importSuite2p false: a suite2p project is not read in (nothing is written into it: neo2p --post-run, which only reads).
bool resolveResults(const std::filesystem::path& path, std::filesystem::path& results, std::filesystem::path& folder, std::string& name,
                    std::string& err, bool importSuite2p = true);
struct LoadedPlane {
    std::filesystem::path dir;
    int number = 0;  // its plane<k>
    s2p::PlaneData d;
};
bool loadResults(const std::filesystem::path& results, std::vector<LoadedPlane>& planes, std::string& err);
// Reserve a new automatic Post-process export directory. A timestamp that
// already exists (directory or file) is followed by _1, _2, ... .
bool createPostExportDirectory(const std::filesystem::path& results, const std::string& stamp,
                               std::filesystem::path& dir, std::string& err);
bool reservePostExport(const std::filesystem::path& parent, const std::string& stamp,
                       std::filesystem::path& dir, std::string& err);
// traces.npy (rows x T float32) + rows.csv (row, plane, plane_name, roi, cell, n, cluster, dff_floor, type) when npy, traces.csv (time [s]
// and a column per row) when csv.
bool writePostTable(const std::filesystem::path& dir, const s2p::post::Table& t, const std::vector<LoadedPlane>& planes, double fs,
                    bool npy, bool csv, std::string& err);
// settings.json: the spec (s2p::post::toJson), fs, frames, rows, the planes, the groups and the events on the axis; a
// session's recordings (file, frames, start_s) when session is given.
nlohmann::json postSettings(const s2p::post::Options& o, const s2p::post::Selection& s, const s2p::post::Table& t,
                            const std::vector<LoadedPlane>& planes, const std::vector<std::pair<double, double>>& events,
                            const std::filesystem::path& results, const SessionAxis* session = nullptr);
// neo2p-view --post-run PATH SPEC.json OUT: the table as the post-process window makes it, from the spec (s2p::post::fromJson;
// "csv": true for traces.csv too), into OUT (traces.npy, rows.csv, settings.json; error.txt and exit 1 on failure).
// readOnly: nothing is written into the results (a suite2p project among them is read as it was last read in).
int postHeadless(const std::filesystem::path& path, const std::filesystem::path& spec, const std::filesystem::path& out,
                 bool readOnly = false);
// neo2p-view --curate PATH SPEC.json [REPORT.json]: the curation's changes, in order: {"ops": [{"op": "label", "plane": K,
// "rois": [...], "cell": true|false}, {"op": "remove", "plane": K, "rois": [...]}, {"op": "stats", "plane": K}]}
// (label: iscell.npy; remove: out of every file, the run's files kept in plane<k>\detected\ the first time, later ROI
// numbers move down; stats: roughness / solidity again, every file written). A JSON report to stdout and REPORT.
int curateHeadless(const std::filesystem::path& path, const std::filesystem::path& spec, const std::filesystem::path& report);

// The post-process window (neo2p-view --post PATH, s2p_post_gui.cpp): the extraction's traces of every
// plane stacked, with a baseline, smoothing and scale, exported on request. Also from the view's 「Post-process」.
// args: --lines, --csv, --corr / --rastermap / --kmeans, --mix, --gray, --gray_r, --export (written once the traces are shown).
int runPostWindow(void* inst, const std::filesystem::path& path, const std::vector<std::wstring>& args = {});
int runPreprocessWindow(void* inst, const std::filesystem::path& path, const std::vector<std::wstring>& args = {});

}  // namespace s2pview
