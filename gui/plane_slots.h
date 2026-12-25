// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
//
// All planes in the signal extraction window (s2p_gui.cpp): the planes of a result beside the one being curated, and where
// their tiles are on the screen. The framed plane is the window's own s2p::PlaneData, curated by the same functions as when it
// is shown alone. The others wait here, each in one Slot. A plane is moved out of its slot when it is framed and moved back
// after it (never two copies: a save writes a plane's whole iscell.npy, so a second copy would write older labels over
// newer ones). The ROI table and the Multi-D feature view label ROIs of several planes at once: edit does it in the slot, a
// plane at a time, with those same functions, so what is written is that plane's folder only. A plane's files are checked
// before either: what is on the disk is what is edited. No window here: neo2p_plane_slots_test checks it.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "npy.h"
#include "plane_grid.h"
#include "plane_rois.h"
#include "run_path.h"
#include "s2p_run.h"

namespace planeslots {

struct FileStamp {
    bool there = false;
    std::filesystem::file_time_type time{};
    std::uintmax_t size = 0;
    bool operator==(const FileStamp& o) const { return there == o.there && time == o.time && size == o.size; }
};
// The files s2p::loadPlane reads that an edit writes: the labels apart (most edits write only them).
struct Stamp {
    FileStamp labels;
    std::array<FileStamp, 7> rest;
    bool operator==(const Stamp& o) const { return labels == o.labels && rest == o.rest; }
};
inline FileStamp stampOfFile(const std::filesystem::path& file) {
    FileStamp s;
    const auto f = neo2p::ioPath(file);
    std::error_code a, b;
    s.time = std::filesystem::last_write_time(f, a);
    s.size = std::filesystem::file_size(f, b);
    s.there = !a && !b;
    if (!s.there) s = FileStamp{};
    return s;
}
inline Stamp stampOf(const std::filesystem::path& dir) {
    const char* names[] = {"ops.json", "stat.json", "F.npy", "Fneu.npy", "spks.npy", "junk/stat.json", "junk/junk.json"};
    Stamp s;
    s.labels = stampOfFile(dir / "iscell.npy");
    for (size_t i = 0; i < s.rest.size(); ++i) s.rest[i] = stampOfFile(dir / names[i]);
    return s;
}

struct Slot {
    enum State { Empty, Loaded, Failed };  // Empty: not read yet, or the plane being edited (moved out)
    State state = Empty;
    s2p::PlaneData pd;
    Stamp stamp;  // of the files when pd was read
    std::string err;
};
// The plane read into its slot.
inline bool load(Slot& s, const std::filesystem::path& dir) {
    s = Slot{};
    s.stamp = stampOf(dir);  // (before reading: a file written meanwhile is read again)
    bool ok = s2p::loadPlane(dir, s.pd, s.err);
    if (ok && s.pd.iscell.size() != s.pd.stat.size() * 2) ok = false, s.err = "Invalid iscell.npy shape.";
    s.state = ok ? Slot::Loaded : Slot::Failed;
    if (!ok) s.pd = s2p::PlaneData{};
    return ok;
}
// The plane edited goes back. stamp: the one take gave, not a new one, so the files its edits wrote are seen as changed.
inline void put(Slot& s, s2p::PlaneData&& pd, const Stamp& stamp) {
    s.pd = std::move(pd), s.stamp = stamp, s.err.clear(), s.state = Slot::Loaded;
    pd = s2p::PlaneData{};
}
// A waiting plane as its files are now: kept as it is when none has changed, its labels read again when only iscell.npy
// has, else read again whole.
enum Fresh { Kept, SameRois, OtherRois, Unreadable };  // SameRois: read again whole, the ROIs it had; OtherRois: not those
inline Fresh refresh(Slot& s, const std::filesystem::path& dir) {
    if (s.state == Slot::Loaded) {
        const Stamp now = stampOf(dir);
        bool same = now.rest == s.stamp.rest && now.labels.there == s.stamp.labels.there;
        if (same && !(now.labels == s.stamp.labels)) {
            std::vector<int64_t> shape;
            std::vector<double> labels;
            same = neo2p::readNpyAs(neo2p::ioPath(dir / "iscell.npy"), "<f8", shape, labels) && shape.size() == 2 &&
                   shape[0] == int64_t(s.pd.stat.size()) && shape[1] == 2;
            if (same) s.pd.iscell = std::move(labels);
        }
        if (same) return s.stamp = now, Kept;
    }
    const std::vector<s2p::RoiStat> before = std::move(s.pd.stat);
    if (!load(s, dir)) return Unreadable;
    return planerois::sameRois(before, s.pd.stat) ? SameRois : OtherRois;
}
// The plane moved out to be framed, as its files are now. The slot is empty after it. False + err: it could not be read.
inline bool take(Slot& s, const std::filesystem::path& dir, s2p::PlaneData& pd, Stamp& stamp, std::string& err, Fresh* fresh = nullptr) {
    const Fresh f = refresh(s, dir);
    if (fresh) *fresh = f;
    pd = std::move(s.pd), stamp = s.stamp, err = s.err;
    s = Slot{};
    return f != Unreadable;
}
// The plane waiting in a slot edited there (refreshed before): write(pd, err) saves it. The files it wrote are then the
// ones pd is of.
template <class Write> bool edit(Slot& s, const std::filesystem::path& dir, Write&& write, std::string& err) {
    if (s.state != Slot::Loaded) return err = s.err.empty() ? "The plane has not been read" : s.err, false;
    const bool ok = write(s.pd, err);
    s.stamp = stampOf(dir);
    return ok;
}

// The tiles: the grid (planegrid::layout) in an area at (0, 0), every tile its label above its picture.
struct Tiles {
    planegrid::Grid grid;
    float gapX = 0, gapY = 0, labelH = 0;
    int n = 0;
    float x(int k) const { return float(k % grid.cols) * (grid.w + gapX); }
    float y(int k) const { return float(k / grid.cols) * (grid.h + labelH + gapY); }  // the label's top; the picture labelH under it
    float width() const { return float(grid.cols) * (grid.w + gapX) - gapX; }
    float height() const { return float(grid.rows) * (grid.h + labelH + gapY) - gapY; }
    // The tile at (px, py), its label included; -1 between them.
    int at(float px, float py) const {
        for (int k = 0; k < n; ++k)
            if (px >= x(k) && px < x(k) + grid.w && py >= y(k) && py < y(k) + labelH + grid.h) return k;
        return -1;
    }
};
inline Tiles tiles(int n, float w, float h, double aspect, float gapX, float gapY, float labelH) {
    Tiles t;
    t.n = std::max(0, n), t.gapX = gapX, t.gapY = gapY, t.labelH = labelH;
    t.grid = planegrid::layout(n, w, h, aspect, gapX, gapY, labelH);
    return t;
}

}  // namespace planeslots
