// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// A recording read for processing (the viewer and the neo2p tool): the existing software's format, .dat +
// Config_*.txt (the acquisition software's and System.exe's own), and TIFFs (the acquisition software's: ScanImage's
// layout for XYT, ImageJ hyperstacks for XYZ / tiles, Snap's; ImageJ's and other 16-bit greyscale ones). Read only:
// the files are mapped with every kind of sharing allowed, so a recording still being written is not disturbed
// (what was there when it was opened is read).
//
// A folder lists its recordings (or, if it has none, those of the folders in it, newest first:
// the acquisition software's data folder). A time series in parts (<name>_0, <name>_1, ...) is one recording. The axes
// come from the Config: x, y, signal channels, Z (axis 3) and repeats (T) in the order of
// FileDataOrderNum. Signal channels = planes (paths) x AD channels (the rows of the Config's CH
// table); <name>_session.json, when there (the acquisition software's), names the paths. A TIFF without a .dat of
// the same name is listed by itself (parts <name>_0, _1, ... together; a Snap's files, one per path
// and channel, together); its axes come from its ImageJ or ScanImage description. A Nikon ND2 (nd2.h)
// is listed by itself too: its time and Z loops, its components as channels; so is a Hamamatsu DCIMG (dcimg.h):
// a time series of one channel, each frame's time from its footer. A time series whose frames
// cycle through n focuses can be read as n planes (Planes by frame: <name>_planes_by_frame.json in _cached,
// or openEntry's `planesByFrame`).
#pragma once

#include <windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include "dcimg.h"
#include "frame.h"

namespace neo2p::scan {class ScanCorrection;}
namespace neo2p::core::vproc {

constexpr int kMaxPlanes = 16, kMaxChannels = 4;

// ------------------------------------------------------------------ Config_<name>.txt
// The axis codes of FileDataOrderNum (innermost first).
enum Code { kC = 0, kX = 1, kY = 2, kZ = 3, kT = 6 };

struct ConfigInfo {
    int signalCh = 0, axisNum = 0, repeat = 1, average = 1;
    int size[4] = {0, 0, 0, 0};  // axes 1 (x), 2 (y), 3 (z)
    double range[4] = {}, step[4] = {};
    std::vector<int> order;
    double adZero = 8192;
    int adChannels = 0;  // rows of the CH table
    std::vector<int> chIndex;  // their channel numbers (0 = CH0)
    double recordS = -1;
    bool hasStage = false;
    double stage[3] = {};
    std::string objective;  // "Objective lens:" ("LWD16X, 16x, Water, NA:0.80, WD:3.0")
    int sizeOf(int code) const {
        switch (code) {
        case kX: return size[1];
        case kY: return size[2];
        case kC: return signalCh;
        case kZ: return axisNum >= 3 ? size[3] : 1;
        case kT: return repeat;
        }
        return 1;
    }
};

bool parseConfig(const std::filesystem::path& file, ConfigInfo& c, std::string& err);

// ------------------------------------------------------------------ TIFF
// Classic and BigTIFF, little-endian (II) or big-endian (MM, as ImageJ writes them by default; 2026-11-28); pages of
// 16-bit greyscale (one sample a pixel), uncompressed (each page in one strip or in strips back to back: the acquisition
// software's TIFFs and most others of the kind) or PackBits (compression 32773, as CaImAn's demo movie is written
//): its strips decoded into a temporary file on reading (Recording::openTiff).
struct TiffInfo {
    int W = 0, H = 0;
    std::vector<uint64_t> pages;        // where each page's pixels start (bytes into the file)
    std::vector<uint64_t> ifds;         // and its IFD (the acquisition software's frames.csv points at one or the other)
    std::string description, software;  // the first page's ImageDescription / Software
    double res[2] = {0, 0};             // X / Y resolution: pixels per unit
    int resUnit = 2;                    // 1 none (ImageJ: its unit=), 2 inch, 3 cm
    int sampleFormat = 1;               // 1 unsigned, 2 signed
    int bits = 16;
    bool bigEndian = false;             // MM: the pixels' bytes swapped on reading (Recording::openTiff)
    bool oddPages = false;              // a page's pixels at an odd byte (ImageJ's after a long description): copied on reading
    int compression = 1;                // 1 none, 32773 PackBits (every page of the file the same)
    // PackBits: each page's strips (offset, bytes) in order, pages[k] its first strip's offset. Empty when uncompressed.
    std::vector<std::vector<std::pair<uint64_t, uint64_t>>> strips;
    std::vector<int> rowsPerStrip;      // PackBits: each page's rows a strip (the last strip's what is left)
    // ScanImage's fields that change frame by frame, from each page's ImageDescription (its documentation, "Acquisition
    // Metadata"), as `pages`; empty: not ScanImage's. -1: not there. frame counts from the start of the acquisition mode,
    // inAcquisition from the start of that acquisition; the pages of a frame's channels have the same.
    struct PageStamp { double frame = -1, inAcquisition = -1, acquisition = -1, seconds = -1; };
    std::vector<PageStamp> stamps;
    std::string cut;                    // a page of the same size stored otherwise, where the stack ends (said in the note)
    std::string ended;                  // the file cut short or going on with another image (a ScanImage TIFF's note)
    bool stopped = false;               // the stack ended before a later IFD (its pages: not the single-IFD ImageJ layout)
};

// PackBits (TIFF compression 32773) of src[0, n) decoded into dst, at most room bytes; returns the bytes written.
size_t unpackBits(const uint8_t* src, size_t n, uint8_t* dst, size_t room);

bool readTiff(const uint8_t* b, uint64_t n, TiffInfo& t, std::string& err, bool previewFloat = false);

// "key=value" (ImageJ) or "key = value" (ScanImage) at the start of a line of a TIFF's text; "".
std::string tiffValue(const std::string& text, const std::string& key);

// ------------------------------------------------------------------ a recording
// Its .dat files mapped read-only. Parts follow one another along T (time series) or Z (stacks).
struct OpenProgress;  // how far an open is (below)
class Recording {
public:
    struct Part {
        std::filesystem::path dat, config;
        HANDLE file = INVALID_HANDLE_VALUE, map = nullptr;
        const uint16_t* data = nullptr;
        uint64_t values = 0;  // in the file
        int count = 0;        // along the axis the parts follow one another
        uint64_t stride[7] = {};
    };
    ConfigInfo cfg;  // the first part's
    std::vector<Part> parts;
    int W = 0, H = 0, C = 0, Z = 1, T = 1;
    int joinCode = kT;      // the axis the parts follow one another along
    int adCh = 1, planes = 1;
    std::string note;       // e.g. a file shorter than its Config says
    std::vector<std::string> planeNames;  // from <name>_session.json
    nlohmann::json session;
    std::vector<int> chNo;  // each AD channel's number (1 = ch1): which detector it is
    // The acquisition software's names and colour places of the detector numbers (session.json extra.detectors;
    // time-multiplex, 2026-10-23): Ch0 = PMT0, Ch0 delayed, Ch1 = PMT1, ...; empty: Ch0, Ch1, ... by number.
    std::map<int, std::string> chLabel;
    std::map<int, int> chPlace;
    // Time-multiplex (session.json extra.detectors): each detector number's PMT and whether it is the PMT's
    // delayed copy; lanesAsPlanes: the acquisition software's TIFF with them as slices (data.tiff.time_multiplex),
    // the planes being each path direct then delayed and the channels the PMTs (2026-10-25).
    std::map<int, int> chPmt;
    std::map<int, bool> chDelayed;
    bool lanesAsPlanes = false;
    // TIFF: the pages by (t, z, signal channel), [(t * Z + z) * C + c], null where missing.
    bool tiff = false;
    bool assumeRig = false;  // set before openTiff: the acquisition software's though no session.json given (tiffOwner)
    bool scaleKnown = true;  // false: a TIFF / ND2 without its pixel size (cfg.step 1 x 1 stands in, or y taken as x)
    // The pixel size as the file gives it (fileStep 0: not given), kept when one is given by hand (scaleGiven:
    // <name>_pixel_size.json in cacheBase, openEntry)
    double fileStep[2] = {0, 0};
    bool scaleGiven = false;
    // The um per degree of scan angle that a ScanImage TIFF's pixel size was worked out from (SI.objectiveResolution, as
    // typed into its settings; doubtfulPixelSize). 0: not a ScanImage TIFF, or the acquisition software's.
    double objectiveResolution = 0;
    // A ScanImage TIFF whose saved channels are one input split by time after the laser pulse (temporal multiplexing):
    // virtual channels of the same source with laserGate and windows that do not overlap. The header does not say whether
    // they are other depths or other excitations; only the window's "Each channel as a plane" starts from this.
    bool timeGatedChannels = false;
    // T's steps per second as a ScanImage TIFF gives them, and which of its fields (frameRate, session.h): scanFrameRate, or
    // scanVolumeRate in fast Z, where every frame is there as it was scanned; else from the frames' own times
    // (frameTimestamps_sec). 0: neither can be told, or not a ScanImage TIFF. Not in frameSeconds: only the rate is taken.
    double headerRate = 0;
    std::string headerRateFrom;
    // The two it is chosen from: the header's own (statedRate; 0: it does not hold for these frames) and by the frames' times
    // (timedRate). Two recordings are compared by the same one of them (sameFrameRate, session.h).
    double statedRate = 0, timedRate = 0;
    std::vector<const uint16_t*> pagePtr;
    // A ScanImage TIFF whose slices are not numSlices, or whose fast-Z volumes have other frames too (flyback, several
    // at a slice), or that starts within a volume (start=, 2026-12-23): how pagePtr took its pages, so that what was made
    // from them before (numSlices slices, a frame at each, from the first page) is not used for it (recordingStamp,
    // recordingIdentity). "" for any other recording.
    std::string pageOrder;
    std::string source;  // TIFF: what was read and how (shown on hover)
    // ScanImage 4: each file's first ImageDescription, for experimental scan geometry.
    // Not used by the existing recording / processing paths.
    std::vector<std::string> scanImage4Descriptions;
    std::string nd2Scanner, nd2ScanDirection, nd2LineAverage;  // only explicit metadata, for scan diagnostics
    // An ND2 (openNd2), read through pagePtr as a TIFF. frameSeconds: each t's time [s] from the first (from
    // the file; empty: Timestamp.csv's). displayMax: the top of the range it opens with when the pixels are not AD
    // values (no 0 V offset), else 0.
    bool nd2 = false;
    // A Hamamatsu DCIMG (openDcimg, 2026-11-19), read through pagePtr as an ND2: frameSeconds from its frames' footers,
    // displayMax as an ND2's.
    bool dcimg = false;
    std::vector<double> frameSeconds;
    // A DCIMG on a hard disk opened with footersLater set (the window, 2026-11-27; every footer read first took
    // 47 s for 6300 frames on the lab's HDD, a seek each): frameSeconds evenly spread between its first and last
    // frames' times at first, the footers read in a thread meanwhile. takeFrameSeconds, on the thread that uses the
    // recording, puts their times in (and notes frames dropped) once they are read: true then. On an SSD, or without
    // footersLater, read while opening as before.
    bool footersLater = false;
    bool takeFrameSeconds();
    bool frameSecondsPending() const {
        for (const auto& k : kids_)
            if (k->frameSecondsPending()) return true;
        return bool(footers_);
    }
    // frameSeconds the frames' own (not evenly spread for now, or because the footers could not be read)
    bool frameSecondsExact() const {
        for (const auto& k : kids_)
            if (!k->frameSecondsExact()) return false;
        return !frameSecondsEven_;
    }
    int displayMax = 0;
    // The file's values handed on halved: v >> valueShift (a DCIMG, the ORCA's 16-bit counts up to 65535
    // looked saturated, cut at the viewer's int16 top 32767). planeFrame applies it; whoever reads plane()'s values
    // itself applies it too (valueOf).
    int valueShift = 0;
    // This rig's recording (.dat + Config, a TIFF with its session.json, a Snap): its channels are this rig's detectors
    // and gui.yaml's colours are theirs. Else (DCIMG, ND2, other TIFFs) the window opens it in Grey .
    bool rigColours = false;
    // The camera's offset (dark level) in the file's own values, from its metadata (a DCIMG's eOffset1); -1 not known.
    // The ratio's default Offset (as shown: >> valueShift).
    double cameraOffset = -1;
    int framesPerCycle = 1;  // splitFrames: the planes the frames cycle through
    // The pixels interpolated in the recording ([y][x] bits, as Frame::gaps; empty: not known), from
    // session.json scan.samples_per_pixel or snap.json snap.sampling.
    std::vector<uint64_t> gapMask;
    int gapsPerFrame = 0;
    // The blocks (a path's AD channels at one t / step) the acquisition filled with zeros because their frame never came
    // (<name>_frames.csv's filled): left out of projections, ROI traces and the motion correction, exported as the zeros
    // they are. filledBlocks: how many (session.json's result, else the CSV's); -1 not known (neither there: another
    // software's recording). filledFound: those the CSV placed in the files.
    int filledBlocks = -1, filledFound = 0;

    ~Recording();
    std::string fileName() const {
        if (!kids_.empty()) return kids_.front()->fileName();
        if (tiff) return mapped_.empty() ? "" : mapped_.front().path.filename().u8string();
        return parts.empty() ? "" : parts.front().dat.filename().u8string();
    }
    std::filesystem::path firstFile() const {  // the first .dat or TIFF: its folder holds the recording
        if (!kids_.empty()) return kids_.front()->firstFile();
        if (tiff) return mapped_.empty() ? std::filesystem::path() : mapped_.front().path;
        return parts.empty() ? std::filesystem::path() : parts.front().dat;
    }
    std::vector<std::filesystem::path> dataFiles() const {  // its .dat files or TIFFs
        std::vector<std::filesystem::path> v;
        for (const auto& k : kids_)
            for (const auto& f : k->dataFiles()) v.push_back(f);
        for (const Part& p : parts) v.push_back(p.dat);
        for (const Mapped& m : mapped_) v.push_back(m.path);
        return v;
    }

    // ---- recordings joined in time (a session, as Signal Extraction joins them: session.h's openSession; the window
    // opens one as one recording, ). Its frames are its members' one after another, each read by its own
    // Recording (their files, ND2 checks, DCIMG marks and fixed TIFF pages stay theirs); its axes, channels and scale the
    // first's; frameSeconds theirs one after another, each moved on to follow the one before. False + err when they are
    // not of one kind (size, planes, channels, values halved, the rig's colours). sessionName: the session's stem
    // (<first>+<n-1>_<8 hex>) + "_session": its files' names in the first member's _cached (cacheName), its motion file
    // <sessionName>_motion.json being Signal Extraction's <stem>_session_motion.json.
    bool join(std::vector<std::shared_ptr<Recording>> members, const std::string& stem, std::string& err);
    bool joined() const { return !kids_.empty(); }
    const std::vector<std::shared_ptr<Recording>>& members() const { return kids_; }
    const std::vector<int>& memberStarts() const { return kidT0_; }
    std::string sessionName;
    // The name its cache files begin with: a session's sessionName, else its first file's stem.
    std::string cacheName() const { return joined() ? sessionName : firstFile().stem().u8string(); }

    bool open(const std::vector<std::filesystem::path>& configs, const std::filesystem::path& sessionFile, std::string& err);
    // TIFF files: the parts of one recording one after another (time), or with `roles` (a Snap's)
    // a file per (path pattern, channel number); the axes from its ImageJ or ScanImage description.
    bool openTiff(const std::vector<std::filesystem::path>& paths, const std::vector<std::array<int, 2>>& roles,
                  const std::filesystem::path& sessionFile, std::string& err, OpenProgress* prog = nullptr);
    // A Nikon ND2 (nd2.h): the frames as pages, (t, z) from its time and Z loops (Z outside time too), its components as
    // the channels, 0 = no light (not AD values). One 16-bit component without row padding is read in place; else each
    // frame's components are put apart into a temporary file the first time it is read (plane()).
    bool openNd2(const std::filesystem::path& path, std::string& err);

    // A Hamamatsu DCIMG (dcimg.h): its frames as pages, a time series of one channel, each frame's
    // time from its footer. Read in place, mapped read-only as the other files: the camera's 4 marked pixels of a frame
    // stay in the mapping and are put back by whoever reads its values (marks(): planeFrame, the projections, the ROI
    // traces, the minima; readAt's reads here). A copy-on-write view of the whole file was charged its
    // whole size to the system's commit (an 8 GB file, 8 GB), for 8 bytes a frame.
    bool openDcimg(const std::filesystem::path& path, std::string& err);

    // p: a plane as plane() gives it. When it is a DCIMG frame in the file and has the camera's mark: where the mark is
    // in the plane (at, pixels) and the 4 values it stands for (the footer's, as in the file: valueOf still to go on).
    bool marks(const uint16_t* p, size_t& at, uint16_t v[4]) const;

    // Frames that cycle through n focuses: frame t * n + k becomes plane k of t (n = 2: even and odd frames). A time
    // series of one plane read through pages (TIFF, ND2, DCIMG); the last frames short of a whole cycle left out.
    bool splitFrames(int n, std::string& err);

    // Signal channel c of (t, z): H x W values, or null if not in the file. The frames handed out before the last
    // kTrimBytes are taken out of the working set (a pass over a large recording no longer takes the free RAM down).
    const uint16_t* plane(int t, int z, int c) const {
        if (!kids_.empty()) {
            const Recording* k = memberAt(t);
            return k ? k->plane(t, z, c) : nullptr;
        }
        const uint16_t* p = planeAt(t, z, c);
        if (p) handedOut(p);
        return p;
    }
    // plane() without the working-set bookkeeping. Only a real pixel
    // read may verify an unchecked ND2 header or materialize converted pages.
    const uint16_t* planeAt(int t, int z, int c) const {
        if (!kids_.empty()) {
            const Recording* k = memberAt(t);
            return k ? k->planeAt(t, z, c) : nullptr;
        }
        const uint16_t* p = pageAddress(t, z, c);
        if (p && nd2Check_ && !nd2Checked(p)) return nullptr;
        if (p && unpack_) p = unpack_->inPlace ? inPlaceFor(p) : (unpackFor(p), p);
        return p;
    }
    // The bytes [p, p + bytes) of the mapped data read into dst (resized to bytes) with ReadFile from the same file:
    // for a pass over many frames, one read of a run of them is faster than the mapping's page faults (2026-11-07, as
    // Kilosort's fastest branch found on Windows). False when the run is not all in one data file, the planes are
    // unpacked into a temporary file, there is no memory for dst, the read fails, or not on Windows: the mapping then.
    bool readRun(const void* p, size_t bytes, std::vector<uint8_t>& dst) const;
    // The same into bytes the caller has. own: a handle of the caller's own on the file (opened here at the first read,
    // closed by release): reads through the recording's one handle wait for one another (a file opened for synchronous
    // reads takes one at a time), so threads that read at once each bring an OwnFile.
    struct OwnFile {
        const void* base = nullptr;  // the mapped file it is on
        void* handle = nullptr;
        std::vector<uint8_t> buf;     // readPlane's: an ND2 frame with its header
    };
    bool readAt(const void* p, size_t bytes, uint8_t* dst, OwnFile* own = nullptr) const;
    static void release(OwnFile& own);
    // Plane (t, z, c), as plane() hands it out, read with ReadFile into dst (W x H values) through the caller's own handle
    // instead of the mapping (2026-11-22: a 4.8 GB ND2 on a NAS, the motion measuring 75 -> 64 s and
    // the bins 14.4 -> 8.3 s); on macOS with pread (2026-11-28: a TIFF whose pages are fixed, fixed here in dst, not in
    // the mapping's copy-on-write pages). An unverified ND2 frame's header is read with it (through the mapping, one more
    // read a frame). 1 read, -1 not there (plane() null), 0 not read this way (as readAt: the planes unpacked into a
    // temporary file, the read failed): the mapping then. Not counted as handed out: its pages are not touched.
    int readPlane(int t, int z, int c, uint16_t* dst, OwnFile& own) const;
    // Scan experiment only: original values as floats, AD zero taken off, without
    // the int16 range used by the existing viewer/pipeline (including signed SI4).
    // The caller owns scratch and the read handle, as in readPlane.
    struct ScanReadTiming { double read=0, convert=0, fused=0; };
    // Success means a complete, fully observed lane page (gapMask is separate).
    // Readers with partial observations must also propagate source support to Scan/Align.
    bool readScanPlane(int t, int z, int c, float* dst, std::vector<uint16_t>& scratch, OwnFile& own, ScanReadTiming* timing=nullptr,
                       const scan::ScanCorrection* shortPhase=nullptr,int64_t ordinal=0) const;
    // readPlane can read at all (Windows, the planes not unpacked): otherwise no buffer for it.
    bool canReadPlanes() const {
        for (const auto& k : kids_)
            if (!k->canReadPlanes()) return false;
        return !unpack_ || unpack_->inPlace;  // (a TIFF's pages fixed in place: fixed again after the read)
    }
    size_t planeVerificationHeaderBytes() const;
    // A Snap's TIFFs: a file per path pattern and channel (a read handle per channel then, not one reopened at each
    // channel; TIFFs joined in time share one).
    bool channelFiles() const { return kids_.empty() ? channelFiles_ : kids_.front()->channelFiles(); }
    // An ND2 whose channels are copied apart into a temporary file as large as the recording, or a TIFF whose pages are
    // fixed (in a temporary file, or in place: copy-on-write pages as large as what is read).
    bool hasTemporaryFile() const {
        for (const auto& k : kids_)
            if (k->hasTemporaryFile()) return true;
        return bool(unpack_);
    }
    // Per-signal filled metadata in original-file coordinates. No pixel
    // unpacking, copy-on-write conversion or header verification is needed.
    bool signalFilled(int t, int z, int c) const {
        if (!kids_.empty()) {
            const Recording* k = memberAt(t);
            return k && k->signalFilled(t, z, c);
        }
        if (unpack_ && unpack_->packedState && packedBroken(pageAddress(t, z, c))) return true;
        if (filled_.empty()) return false;
        const uint16_t* p = sourceAddress(t, z, c);
        if (!p) return false;
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        const auto it = std::upper_bound(filled_.begin(), filled_.end(), a, [](uintptr_t v, const auto& r) { return v < r.first; });
        return it != filled_.begin() && a < std::prev(it)->second;
    }
    // Plane s of (t, z) a filled block.
    bool missing(int t, int z, int s) const {
        if (!kids_.empty()) {
            const Recording* k = memberAt(t);
            return k && k->missing(t, z, s);
        }
        // (a PackBits page whose strips do not give the whole page: filled without a frames.csv too)
        if (filled_.empty() && !(unpack_ && unpack_->packedState)) return false;
        for (int c = 0; c < adCh; ++c)
            if (signalFilled(t, z, s * adCh + c)) return true;
        return false;
    }

    // Metadata-only acquisition availability. An unchecked quick-open ND2
    // page is a candidate; the real reader checks its header and may reject
    // it. No unpack/COW materialization or header verification here.
    // Keep the path-wide filled-block rule, independent of lane absence.
    bool laneAcquired(int t,int z,int s,int c)const{
        if(t<0||t>=T||z<0||z>=Z||s<0||s>=planes||c<0||c>=adCh||s*adCh+c>=C)return false;
        if(!kids_.empty()){
            const auto* k=memberAt(t);return k&&k->laneAcquired(t,z,s,c);
        }
        const uint16_t* p=pageAddress(t,z,s*adCh+c);
        if(!p||missing(t,z,s))return false;
        if(nd2Check_){
            const auto it=nd2Check_->index.find(p);
            if(it!=nd2Check_->index.end()&&nd2Check_->state[it->second].load(std::memory_order_relaxed)==2)return false;
        }
        return true;
    }

    std::string planeName(int s) const;

    uint64_t bytes() const {
        uint64_t b = 0;
        for (const auto& k : kids_) b += k->bytes();
        for (const Part& p : parts) b += p.values * 2;
        for (const Mapped& m : mapped_) b += m.size;
        return b;
    }
    // The files its frames are in (a session's: every member's), as named, wherever they are read from (local_cache.h)
    std::vector<std::filesystem::path> rawFiles() const {
        std::vector<std::filesystem::path> f;
        for (const auto& k : kids_)
            for (const std::filesystem::path& p : k->rawFiles()) f.push_back(p);
        for (const Part& p : parts) f.push_back(p.dat);
        for (const Mapped& m : mapped_) f.push_back(m.path);
        return f;
    }

private:
    friend struct RecordingReadStateProbe;
    // Address before any conversion (may be in the unpack buffer for odd TIFF pages).
    const uint16_t* pageAddress(int t, int z, int c) const {
        if (t < 0 || t >= T || z < 0 || z >= Z || c < 0 || c >= C) return nullptr;
        if (tiff) {
            const size_t k = (size_t(t) * Z + z) * C + c;
            return k < pagePtr.size() ? pagePtr[k] : nullptr;
        }
        int j = joinCode == kZ ? z : t;
        for (const Part& p : parts) {
            if (j >= p.count) {
                j -= p.count;
                continue;
            }
            const int tt = joinCode == kT ? j : t, zz = joinCode == kZ ? j : z;
            const uint64_t off = uint64_t(c) * p.stride[kC] + uint64_t(zz) * p.stride[kZ] + uint64_t(tt) * p.stride[kT];
            if (off + uint64_t(W) * H > p.values) return nullptr;
            return p.data + off;
        }
        return nullptr;
    }
    const uint16_t* sourceAddress(int t, int z, int c) const {
        const auto* p = pageAddress(t, z, c);
        // TIFF pages at odd offsets (or without a COW view) point into the
        // unpack buffer; from[] records the original mapped page addresses.
        if (p && unpack_ && !unpack_->inPlace && !unpack_->from.empty()) {
            const size_t k = size_t(p - unpack_->data) / (size_t(W) * H);
            if (k < unpack_->from.size()) return reinterpret_cast<const uint16_t*>(unpack_->from[k]);
        }
        return p;
    }
    std::vector<std::shared_ptr<Recording>> kids_;  // join(): the members, kidT0_ each one's first frame here
    std::vector<int> kidT0_;
    // The member that holds frame t, t made its own; null past the end.
    const Recording* memberAt(int& t) const {
        if (t < 0) return nullptr;
        for (size_t i = kids_.size(); i-- > 0;)
            if (t >= kidT0_[i]) {
                t -= kidT0_[i];
                return t < kids_[i]->T ? kids_[i].get() : nullptr;
            }
        return nullptr;
    }
    void joinFrameSeconds();  // frameSeconds from the members' (join, takeFrameSeconds)
    struct Mapped {
        std::filesystem::path path;
        HANDLE file = INVALID_HANDLE_VALUE, map = nullptr;
        const uint8_t* data = nullptr;
        uint8_t* cow = nullptr;  // a copy-on-write view of the same file (a TIFF's pages fixed in place), or none
        uint64_t size = 0;
        std::vector<uint64_t> pages, ifds;  // TiffInfo's
    };
    std::vector<Mapped> mapped_;  // TIFF files
    // An ND2's frames with their components put apart (openNd2): data holds frame k's component c at (k * comp + c) * W * H,
    // filled from src the first time plane() hands it out (any thread). A big-endian TIFF's pages (openTiff, 2026-11-28):
    // comp 1, each from its own place in whichever file (from[k]; src and offset unused), its bytes swapped (swap).
    // A PackBits page: its strips (where in the mapped file, bytes) and each strip's decoded bytes.
    struct PackedPage {
        std::vector<std::pair<const uint8_t*, uint64_t>> strips;
        uint64_t stripBytes = 0;
    };
    struct Unpack {
        HANDLE file = INVALID_HANDLE_VALUE, map = nullptr;
        uint16_t* data = nullptr;
        ~Unpack();
        const uint8_t* src = nullptr;
        std::vector<uint64_t> offset;
        std::vector<const uint8_t*> from;
        // A PackBits TIFF's pages: page k's strips in its file, decoded into data instead of copied from from[k] (its first
        // strip). Empty otherwise.
        std::vector<PackedPage> packed;
        // Whether page k's strips decode to the whole page (0 not yet looked at, 1 yes, 2 no: a short or broken strip, the
        // page then taken as filled, not as measured values).
        std::unique_ptr<std::atomic<uint8_t>[]> packedState;
        bool swap = false;
        uint16_t sub = 0;  // taken off each value of a TIFF's page (ImageJ's signed 16-bit: 32768), what is below 0 as 0
        bool signed16 = false;  // a signed page (ScanImage 4, or ScanImage with the offset subtracted): each int16 value + 16384, clamped to 0 .. 32767
        // A TIFF's pages fixed in place (no temporary file; 2026-11-28, a 9 GB recording took 1.7 times as long through
        // the temporary file): pagePtr keeps the read-only pages; each is handed out from the file's copy-on-write view
        // (cowPage), fixed (swap, sub, signed16) the first time. readPlane's reads are fixed after the read.
        bool inPlace = false;
        std::unordered_map<const uint16_t*, uint32_t> index;  // a read-only page -> its number
        std::vector<uint16_t*> cowPage;
        int comp = 1, widthBytes = 0, bytes = 2, W = 0, H = 0;
        std::unique_ptr<std::atomic<uint8_t>[]> ready;
        std::mutex lock[16];
        size_t frames() const { return inPlace ? cowPage.size() : from.empty() ? offset.size() : from.size(); }
        // A page's values as the TIFF's are taken (the bytes swapped, sub taken off, signed ones moved up).
        void fix(uint16_t* d, size_t px) const;
        const uint8_t* source(size_t k) const { return from.empty() ? src + offset[k] : from[k]; }
    };
    std::unique_ptr<Unpack> unpack_;
    // unpack_ made with its temporary file of `bytes` (what: in the error); false and err if it cannot be.
    bool makeUnpack(uint64_t bytes, size_t frames, const char* what, std::string& err);
    // The TIFF's pages (pagePtr) read through unpack_: copied, byte-swapped when swap (a big-endian TIFF), sub taken off.
    // packed (a PackBits TIFF): each page's strips by its pagePtr; the pages then decoded into the temporary file.
    using PackedPages = std::unordered_map<const uint8_t*, PackedPage>;
    // Page k of a PackBits TIFF decoded into out (W * H * 2 bytes, the file's byte order): strip s at s * stripBytes, what a
    // strip does not give (a short or broken one) 0, so the rows after it stay in place.
    void decodePacked(size_t k, uint8_t* out) const;
    bool packedBroken(const uint16_t* page) const;  // a PackBits page whose strips do not give the whole page
    bool copyTiffPages(bool swap, uint16_t sub, std::string& err, bool signed16 = false, const PackedPages* packed = nullptr);
    // An ND2 opened without a read of every frame's header (nd2::parse quick): each frame's header is checked the first
    // time the frame is handed out (planeAt); one that is not a frame's is no frame (as a missing one).
    struct Nd2Check {
        const uint8_t* data = nullptr;
        uint64_t size = 0, dataBytes = 0;
        uint32_t nameBytes = 0;
        std::unordered_map<const uint16_t*, uint32_t> index;  // a frame's pixels -> its state below
        std::unique_ptr<std::atomic<uint8_t>[]> state;        // 0 not checked, 1 a frame, 2 not one
    };
    std::unique_ptr<Nd2Check> nd2Check_;
    bool nd2Checked(const uint16_t* p) const;
    // A DCIMG's layout (openDcimg; its file mapped read-only at data), for marks() and readAt.
    struct DcimgMarks {
        const uint8_t* data = nullptr;
        dcimg::Info info;
    };
    std::unique_ptr<DcimgMarks> dcimgMarks_;
    // A DCIMG's footers being read in a thread (footersLater), through its own view of the file's mapping: their
    // times from the first frame's and the frame-count jumps once done. Stopped when the recording goes before, not
    // waited for (it holds this and its view: the recording goes at once).
    struct FooterRead {
        std::thread th;
        std::atomic<bool> stop{false}, done{false};
        std::vector<double> seconds;
        int jumps = 0;
        bool failed = false;  // its mapping could not be made: the times stay evenly spread
        const uint8_t* data = nullptr;  // the recording's mapping, the layout (splitFrames: a cycle's start read now)
        dcimg::Info info;
    };
    std::shared_ptr<FooterRead> footers_;
    bool frameSecondsEven_ = false;  // frameSeconds evenly spread (footersLater: until takeFrameSeconds puts them in)
    // Frames' marks in [at, at + bytes) of the file read into dst put back (readAt).
    void dcimgFixRead(uint64_t at, size_t bytes, uint8_t* dst) const;
    void unpackFor(const uint16_t* p) const;
    const uint16_t* inPlaceFor(const uint16_t* p) const;  // Unpack::inPlace: p's page in the copy-on-write view, fixed
    // The frames' pages stay in the process's working set after they are read, until Windows trims it: a pass over a
    // large recording took the free RAM down by as much as it read. The frames handed out before the last kTrimBytes are
    // taken out of the working set (VirtualUnlock of pages not locked): they stay in the file cache and come back
    // without reading the disk while RAM allows.
    static constexpr size_t kTrimBytes = size_t(256) << 20;
    mutable std::mutex trimLock_;
    mutable std::deque<const uint16_t*> recent_;
    mutable size_t recentBytes_ = 0;
    void handedOut(const uint16_t* p) const;
    // The filled blocks: their count from session.json, their places from <name>_frames.csv.
    void readFilled(const std::filesystem::path& sessionFile);
    std::vector<std::pair<uintptr_t, uintptr_t>> filled_;  // the filled blocks' bytes in the mapped files, sorted
    static bool mapFile(Mapped& m, std::string& err);
    static bool map(Part& p, std::string& err);
    bool channelFiles_ = false;   // a Snap's: a file per path pattern and channel
    void defaultChannelNumbers();
    // The acquisition software's record (<name>_session.json): the channels saved (their number), the paths' names.
    // channelsKnown: the file said how many channels it has (a TIFF), only their numbers are taken.
    void readSession(const std::filesystem::path& sessionFile, bool channelsKnown);
    void readSnapJson(const std::filesystem::path& file);
    // samples_per_pixel: each pixel's samples in a forward and a backward line (0 = interpolated).
    // Line n of the scan (scanned frame k, row y: n = k * lines_per_frame + y) runs forward when n
    // is even: with lines_per_frame even, row parity gives the direction; odd, the direction of a
    // row changes from frame to frame and only the pixels empty both ways are marked.
    void readSampling(const nlohmann::json& sc);
};

// ------------------------------------------------------------------ recordings in a folder
struct Entry {
    std::string label;
    std::filesystem::path folder;
    std::string name;               // the recording's name (<name>_session.json); a mosaic's: the tiles' base
    std::vector<std::filesystem::path> configs;  // its parts in order (a mosaic: its first tile's)
    bool mosaic = false;            // the tiles below put together
    std::vector<Entry> tiles;
    std::vector<int> row, col;      // each tile's place in the grid (from 1)
    std::vector<std::filesystem::path> tiffs;    // a TIFF recording's files (parts in order, or a Snap's)
    std::vector<std::array<int, 2>> roles;  // a Snap's: each file's path pattern (-1: none) and channel
    // A session: these recordings (each the file that names it) joined in time (openEntry: session.h's
    // openSession, Recording::join); its name is then the session's (Recording::sessionName).
    std::vector<std::filesystem::path> joined;
};

// The recordings in `dir`: Config_<name>.txt with <name>.dat beside it. <base>_0, <base>_1, ...
// (all of them from 0, the same shape) are the parts of one.
std::vector<Entry> recordingsIn(const std::filesystem::path& dir, const std::string& prefix);
std::filesystem::path sessionFileOf(const Entry& e);
// TIFFs opened by themselves (a command's, not through openEntry; 2026-12-10): the recording they belong to in their
// folder (recordingsIn): a Snap's roles; its session.json only when they are all of its files (its sidecars describe
// them all); `rig`: the acquisition software's (its session.json there), to be set as Recording::assumeRig.
struct TiffOwner {
    std::vector<std::array<int, 2>> roles;
    std::filesystem::path session;
    bool rig = false;
    std::string mixed;  // not empty: files of recordings with and without session.json (not to be read as one)
};
TiffOwner tiffOwner(const std::vector<std::filesystem::path>& files);
bool isNd2(const std::filesystem::path& p);
bool isDcimg(const std::filesystem::path& p);
// A recording of one file by itself (ND2, DCIMG): listed each by itself, its file in Entry::tiffs.
inline bool isCameraFile(const std::filesystem::path& p) { return isNd2(p) || isDcimg(p); }

// Where the window keeps what it computes from a recording (its motion correction, alignment to another day, ROIs,
// planes by frame): <its folder>\_cached; a recording split by Planes by frame (n planes) has its own
// _cached\planes_by_frame_<n> (the motion and alignment of one split are not those of another). In the same way a
// recording whose pages are taken otherwise than before 2026-12-22 (Recording::pageOrder) has _cached\slices_<n>: what
// the earlier reading left in _cached is neither used nor overwritten.
std::string pageOrderFolder(const Recording& r);  // "slices_<n>", empty: read as before
std::filesystem::path cacheBase(const Recording& r);
std::filesystem::path cacheDir(const Recording& r);
// The file to read for `file` (e.g. <name>_motion.json): in cacheDir, else beside the recording (written there before
// 2026-10-29; not for a split recording or one with a pageOrder), else in cacheDir (where it is written).
std::filesystem::path cachedOrBeside(const Recording& r, const std::string& file);
// Raw motion keeps the legacy name unless that file is an older
// scan-coordinate table; preserve that table and use a separate raw name.
// Scan measurements always write to their fingerprint-specific name.
std::filesystem::path motionCacheFile(const Recording& r,const std::string& baseName,
                                     const std::string& scanId={},bool forWrite=false);

// Planes by frame (Recording::splitFrames): how many planes the recording's frames cycle through, as chosen in the
// window (<name>_planes_by_frame.json in cacheBase; 1 = none), read from the file by openEntry when no number is given.
std::filesystem::path planesByFrameFile(const Recording& r, const Entry& e);
int planesByFrame(const Recording& r, const Entry& e);
// The pixel size given by hand in the window (Recording section), µm per pixel in x and y, kept as
// <name>_pixel_size.json in cacheBase and put in by openEntry over the file's (every reader: the window, Signal
// Extraction, neo2p). x <= 0: the file's again (the file removed).
std::filesystem::path pixelSizeFile(const Recording& r, const Entry& e);
bool savePixelSize(const Recording& r, const Entry& e, double umX, double umY);

// How far an open is (the window's bar while a folder / file is read), written by the opening thread:
// stage 0 = the folder listed (openRecording), 1 = the recording opened (openEntry / openMosaic); done of total where
// the step counts (the folders of a parent folder, the TIFF files, the tiles), total 0 where it does not.
struct OpenProgress {
    std::atomic<int> stage{0}, done{0}, total{0};
    void step(int s) { done = 0, total = 0, stage = s; }
};

// A recording entry opened: its .dat + Config, its TIFF files, its ND2 or its DCIMG; then split by Planes by frame (TIFF,
// ND2 and DCIMG only): `planesByFrame` 2 .. 8 as given (neo2p's --planes-by-frame), 1 not split, 0 (the default) as the window's
// <name>_planes_by_frame.json says. A split that cannot be made is noted in r.note and the recording is left whole.
bool openEntry(Recording& r, const Entry& e, std::string& err, int planesByFrame = 0, OpenProgress* prog = nullptr);
// The recording `entry` of the folder `path` names (as the viewer opens it). False + err if none.
bool openRecording(const std::filesystem::path& path, std::vector<Entry>& list, int& pick, std::string& err,
                   OpenProgress* prog = nullptr);

// ------------------------------------------------------------------ frames
// The mean (mode 1), the maximum (2) or the standard deviation (3, n - 1) over time (at z) or over Z (at t), every
// signal channel: [signal][y][x] (recording_process.h's projectAll makes several in one pass). Filled blocks are left
// out. Stops early when *cancel is set; *progress counts the frames done.
std::vector<float> project(const Recording& r, bool overT, int t, int z, int mode, const std::atomic<bool>* cancel,
                           std::atomic<int>* progress);
// Each repeat's (t's) start in seconds: <name>_Timestamp.csv's StartTime, else the Config's record length spread over
// the repeats; empty when neither is there (the frames are then counted). Which column counts t: FrameNo when it goes up
// (System.exe: FrameNo, RepeatNo 0; the acquisition software: FrameNo = the volume, RepeatNo = the block (path) within
// it, of which the volume's first is taken), else RepeatNo (FrameNo always 0; with several paths, RepeatNo gave times
// for the first few t only). An ND2's own times (frameSeconds) first; a split recording (Planes by frame) takes the
// times of its frames t * n.
std::vector<double> frameTimes(const Recording& r, const std::filesystem::path& timestampCsv);

// Plane s (a path) of (t, z) as a frame of its AD channels (up to 4), or of a projection (`proj`,
// [signal][y][x], when given). False if none of it is in the files, or if it is a filled block (f then holds its
// zeros: exported as they are, left out of anything measured). A DCIMG's values come halved (Recording::valueShift)
// and with the camera's mark put back (Recording::marks).
// rd: read with ReadFile through it (Recording::readPlane) rather than the mapping, for a pass over many frames from
// several threads (one each at a time: PlaneReaders); the mapping when that cannot be. The same values either way.
struct PlaneReader;
bool planeFrame(const Recording& r, int t, int z, int s, const std::vector<float>* proj, Frame& f, PlaneReader* rd = nullptr);

// One read of the frames at a time (2026-11-22): its handle on the file and the plane read. A
// handle per AD channel when they are in files of their own (a Snap's TIFFs), own[0] otherwise.
struct PlaneReader {
    std::array<Recording::OwnFile, 4> own;
    std::vector<uint16_t> buf;
    std::thread::id last;  // the thread that read through it last
    PlaneReader() = default;
    PlaneReader(const PlaneReader&) = delete;
    PlaneReader& operator=(const PlaneReader&) = delete;
    ~PlaneReader() {
        for (Recording::OwnFile& o : own) Recording::release(o);
    }
};
// PlaneReaders lent a frame at a time (planeFrame): as many as frames read at once, whichever threads read them, a
// thread given back the one it read through last when that one is free (its reads following one another in the file).
// Kept by whoever keeps the recordings they read (the handles are on their files: one that outlived its recording could
// read another file mapped where it was), closed when it goes.
class PlaneReaders {
public:
    bool planeFrame(const Recording& r, int t, int z, int s, Frame& f);

private:
    std::unique_ptr<PlaneReader> take();
    void give(std::unique_ptr<PlaneReader> rd);
    std::mutex mu_;
    std::vector<std::unique_ptr<PlaneReader>> free_;
};

// Whether AD channel c is a PMT's delayed copy (time-multiplex): session.json's detectors, else its name.
bool channelDelayed(const Recording& r, int c);

// A value of plane() as neo2p takes it (Recording::valueShift).
inline uint16_t valueOf(const Recording& r, uint16_t v) { return uint16_t(v >> r.valueShift); }

}  // namespace neo2p::core::vproc
