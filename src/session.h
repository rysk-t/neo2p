// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// A session (the earlier viewer's signal extraction, --s2p --join / --depth, 2026-11-06; here 2026-11-10):
// recordings joined in time into one movie, as suite2p reads a folder. One motion correction over every frame against
// one reference, one ROI set, ops.json's filelist and frames_per_file. Joined only what can be one movie: the same
// width and height, the same planes (paths and channels by name), the same time-multiplex lanes, frame rates within 1 % (or
// one given for all).
// Each recording keeps its own AD zero. From the window's s2p_view.cpp (findRecordings, isRecording,
// openMembers, sessionStem), so that a session's motion file is named as the window names it.
#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "recording.h"

namespace neo2p {

// One recording of a session.
struct Member {
    std::shared_ptr<neo2p::core::vproc::Recording> r;
    neo2p::core::vproc::Entry e;
    std::string name;           // its name in the session: its folder's for a recording folder (one Config), else its own
    std::filesystem::path file;  // the file that names it (its Config, first TIFF or ND2): ops.json's filelist
    int t0 = 0;                 // its first frame in the session
    std::string rateNote;       // openSession with fsGiven: its frame rate is not the first's, said
};

// A recording found under a folder.
struct Found {
    std::filesystem::path path;  // the file that names it
    std::string name;
    int level = 1;  // folders down from where the search began: 1 directly there (a recording folder, or a file in it)
};
// The recordings under folder down to maxLevel folders, in path order (the view's caches and suite2p* outputs left out).
std::vector<Found> findRecordings(const std::filesystem::path& folder, int maxLevel);
// path names one recording (a file, or a folder with one Config), not a folder of several.
bool isRecording(const std::filesystem::path& path);

// The recordings opened in order and each checked against the first. False + err. planesByFrame as openEntry's: N >= 1
// for every recording; 0: each as its <name>_planes_by_frame.json says (the window), and one without a choice
// of its own split as the first of the session that has one (2026-11-13). Recordings split differently are not
// joined. fsGiven: the frame rate is given by hand (--fs) or not needed, so a recording of another rate than the first's is
// joined and Member::rateNote says so; else it is refused.
bool openSession(const std::vector<std::filesystem::path>& paths, int planesByFrame, std::vector<Member>& out, std::string& err,
                 bool footersLater = false,  // each recording's (Recording::footersLater: the window's)
                 bool fsGiven = false);
// One recording opened by itself to read what is in it (--info, --frames): a Z stack or a single image too, which a
// session does not take; not a tiling. planesByFrame as openSession's.
bool openOne(const std::filesystem::path& path, int planesByFrame, Member& out, std::string& err);
// A recording's frame rate: its frame times (<name>_Timestamp.csv), else the acquisition's session.json volume_rate_hz,
// else a ScanImage TIFF's own (Recording::headerRate); 0 if none. from: which.
double frameRate(const neo2p::core::vproc::Recording& r, const std::string& name, std::string& from);
// Whether two recordings' frame rates (ra from fa and rb from fb, as frameRate gives them) are within 1 %. Where they come
// from different places and one is a ScanImage TIFF's own, both are taken from one place (the frames' times, else the
// header), and ra, rb, fa, fb become those: two recordings of one setting are otherwise told apart by the choice alone (a
// review, 2026-12-23). Without such a place the rates each recording uses are compared as they are , and
// fa, fb stay different: to be said where they differ. True where one has no rate.
bool sameFrameRate(const neo2p::core::vproc::Recording& a, double& ra, std::string& fa, const neo2p::core::vproc::Recording& b, double& rb,
                   std::string& fb);

// A session's name (the window's sessionStem): its first recording, how many more, and a digest of every recording's
// file and frames in order: <first>+<n-1>_<8 hex digits>. Its motion file: <stem>_session_motion.json (the window's in
// the first recording's _cached; neo2p's in OUTDIR).
std::string sessionStem(const std::vector<Member>& m);

}  // namespace neo2p
