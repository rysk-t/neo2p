// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
//
// plane_slots.h: the planes All planes shows in the signal extraction window. Results of 1, 2, 4 and 9 planes (one with a
// number missing) are read; an edit goes to the files of the plane edited only and is the one made with that plane alone;
// a plane whose files changed meanwhile is edited as they are now; the tile under the mouse. plane_rois.h: the planes' ROIs
// in one list, the selection over them, and the ROIs of several planes edited at once.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "plane_slots.h"
#include "stat_io.h"

namespace fs = std::filesystem;

static void check(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("  FAILED %s\n", what.c_str());
    std::exit(1);
}
static void writePlane(const fs::path& dir, int number) {
    fs::create_directories(dir);
    std::ofstream(dir / "ops.json") << nlohmann::json{{"Ly", 8}, {"Lx", 8}, {"nframes", 4}, {"fs", 10.0}, {"name", "p" + std::to_string(number)},
                                                      {"um_per_px", {1.0, 1.0}}, {"run_id", "run-1"}};
    std::vector<s2p::RoiStat> stat(3);
    for (int i = 0; i < 3; ++i) stat[size_t(i)].xpix = {1 + 2 * i}, stat[size_t(i)].ypix = {1 + number % 6}, stat[size_t(i)].lam = {1.f};
    std::string err;
    check(neo2p::writeStatJson(dir / "stat.json", stat, err), err);
    std::vector<float> trace(12);
    for (size_t i = 0; i < trace.size(); ++i) trace[i] = float(number * 100 + int(i));
    check(neo2p::writeNpy(dir / "F.npy", "<f4", {3, 4}, trace) && neo2p::writeNpy(dir / "Fneu.npy", "<f4", {3, 4}, trace) &&
              neo2p::writeNpy(dir / "spks.npy", "<f4", {3, 4}, trace) &&
              neo2p::writeNpy(dir / "iscell.npy", "<f8", {3, 2}, std::vector<double>{1, .9, 0, .2, 1, .7}),
          "write a plane");
}
static std::map<std::string, std::string> files(const fs::path& dir) {
    std::map<std::string, std::string> m;
    for (const auto& e : fs::recursive_directory_iterator(dir))
        if (e.is_regular_file()) {
            std::ifstream in(e.path(), std::ios::binary);
            m[fs::relative(e.path(), dir).generic_string()] = std::string(std::istreambuf_iterator<char>(in), {});
        }
    return m;
}
// The window's openPlane between two tiles
struct Curated {
    std::vector<fs::path> dirs;
    std::vector<planeslots::Slot> slots;
    int plane = -1;
    s2p::PlaneData pd;
    planeslots::Stamp stamp;
    explicit Curated(std::vector<fs::path> d) : dirs(std::move(d)), slots(dirs.size()) { open(0); }
    void open(int k) {
        if (plane >= 0) planeslots::put(slots[size_t(plane)], std::move(pd), stamp);
        plane = k;
        std::string err;
        check(planeslots::take(slots[size_t(k)], dirs[size_t(k)], pd, stamp, err), "take: " + err);
        check(slots[size_t(k)].state == planeslots::Slot::Empty && slots[size_t(k)].pd.stat.empty(), "one copy of the plane edited");
    }
    void readOthers() {
        for (size_t k = 0; k < slots.size(); ++k)
            if (int(k) != plane && slots[k].state == planeslots::Slot::Empty) check(planeslots::load(slots[k], dirs[k]), slots[k].err);
    }
};

static void testEdits(const fs::path& root, const std::vector<int>& numbers) {
    std::vector<fs::path> dirs, alone;
    for (int number : numbers) {
        dirs.push_back(root / "tiles" / ("plane" + std::to_string(number))), writePlane(dirs.back(), number);
        alone.push_back(root / "alone" / ("plane" + std::to_string(number))), writePlane(alone.back(), number);
    }
    const auto before = files(root / "tiles");
    Curated c(dirs);
    c.readOthers();
    for (size_t k = 0; k < dirs.size(); ++k) {
        const s2p::PlaneData& p = int(k) == c.plane ? c.pd : c.slots[k].pd;
        check(p.name == "p" + std::to_string(numbers[k]) && p.F.size() == 12 && p.F[0] == float(numbers[k] * 100), "each slot its own plane");
    }
    check(files(root / "tiles") == before, "reading writes nothing");
    const int target = int(dirs.size()) - 1;
    if (c.plane != target) c.open(target);
    std::string err;
    int changed = 0;
    check(s2p::setCellLabel(c.pd, 0, false, err) && s2p::setCellLabels(c.pd, {1, 2}, true, changed, err), err);
    const std::string name = dirs.back().filename().string() + "/";
    for (const auto& [file, bytes] : files(root / "tiles")) {
        const auto old = before.find(file);
        if (old != before.end() && old->second == bytes) continue;
        check(file == name + "iscell.npy" || file == name + "iscell_classifier.npy", "only the edited plane's labels written: " + file);
    }
    // the same edits with the plane alone: the same files, byte for byte
    s2p::PlaneData p;
    check(s2p::loadPlane(alone.back(), p, err) && s2p::setCellLabel(p, 0, false, err) && s2p::setCellLabels(p, {1, 2}, true, changed, err), err);
    check(files(root / "tiles") == files(root / "alone"), "the files a plane alone gives");
    if (dirs.size() > 1) {  // to another tile and back: the labels kept, in memory and read again
        c.open(0);
        check(c.pd.iscell == std::vector<double>{1, .9, 0, .2, 1, .7}, "the other plane's labels are its own");
        check(c.slots[size_t(target)].pd.iscell == std::vector<double>{0, .9, 1, .2, 1, .7}, "the tile left shows its edits");
        c.open(target);
    }
    check(c.pd.iscell == std::vector<double>{0, .9, 1, .2, 1, .7}, "the edits there on the way back");
    s2p::PlaneData again;
    check(s2p::loadPlane(dirs.back(), again, err) && again.iscell == c.pd.iscell, "the edits read again from the files");
}

// Files changed while the plane waited in its slot (another window, a ROI removed, a Run): what is there now is edited.
static void testChangedMeanwhile(const fs::path& root) {
    const std::vector<fs::path> dirs = {root / "plane0", root / "plane1"};
    writePlane(dirs[0], 0), writePlane(dirs[1], 1);
    Curated c(dirs);
    c.readOthers();
    c.slots[1].pd.stat[0].measured = true;  // (a measure made here: kept when the plane is not read again)
    std::string err;
    s2p::PlaneData other;
    check(s2p::loadPlane(dirs[1], other, err) && s2p::setCellLabel(other, 2, false, err), err);
    c.open(1);
    check(c.pd.iscell == std::vector<double>{1, .9, 0, .2, 0, .7}, "labels written by another window are not lost");
    check(c.pd.stat[0].measured, "labels alone changed: the rest is kept");
    check(s2p::setCellLabel(c.pd, 0, false, err), err);
    check(s2p::loadPlane(dirs[1], other, err) && other.iscell == std::vector<double>{0, .9, 0, .2, 0, .7}, "both edits in the file");
    c.open(0);
    check(s2p::removeRois(other, {1}, err), err);
    c.open(1);
    check(c.pd.stat.size() == 2 && c.pd.F.size() == 8 && c.pd.junk.stat.size() == 1, "a ROI removed meanwhile: the plane read again");
    c.open(0);
    fs::remove(dirs[1] / "ops.json");
    planeslots::put(c.slots[0], std::move(c.pd), c.stamp);
    check(!planeslots::take(c.slots[1], dirs[1], c.pd, c.stamp, err) && !err.empty() && c.pd.stat.empty(), "a plane that cannot be read any more is not edited");
}

// The ROIs of several planes selected in the table and labelled, typed or removed at once (the window's editPlanes)
static void testSeveralPlanes(const fs::path& root) {
    std::vector<fs::path> dirs, alone;
    for (int k = 0; k < 4; ++k) {
        dirs.push_back(root / "tiles" / ("plane" + std::to_string(k))), writePlane(dirs.back(), k);
        alone.push_back(root / "alone" / ("plane" + std::to_string(k))), writePlane(alone.back(), k);
    }
    const auto before = files(root / "tiles");
    Curated c(dirs);  // (plane0 framed)
    c.readOthers();
    planerois::List list;
    list.reset({3, 3, 3, 3});
    const auto rois = planerois::byPlane(list, {list.index(1, 0), list.index(3, 1), list.index(3, 2)});
    check(rois.size() == 2 && rois.at(1) == std::vector<int>{0} && rois.at(3) == std::vector<int>{1, 2}, "the selection a plane at a time");
    std::string err;
    int changed = 0;
    const auto label = [&](const std::vector<int>& which) { return [&, which](s2p::PlaneData& p, std::string& e) { return s2p::setCellLabels(p, which, false, changed, e); }; };
    const auto type = [&](const std::vector<int>& which) { return [&, which](s2p::PlaneData& p, std::string& e) { return s2p::setCellTypes(p, which, "PV", e); }; };
    for (const auto& [k, which] : rois) {
        check(planeslots::refresh(c.slots[size_t(k)], dirs[size_t(k)]) == planeslots::Kept, "nothing changed on the disk");
        check(planeslots::edit(c.slots[size_t(k)], dirs[size_t(k)], label(which), err), err);
        check(planeslots::edit(c.slots[size_t(k)], dirs[size_t(k)], type(which), err), err);
        check(planeslots::refresh(c.slots[size_t(k)], dirs[size_t(k)]) == planeslots::Kept, "its own edits are not another's");
        s2p::PlaneData p;
        check(s2p::loadPlane(alone[size_t(k)], p, err) && label(which)(p, err) && type(which)(p, err), err);
    }
    const auto after = files(root / "tiles");
    check(after == files(root / "alone"), "the files each plane alone gives");
    for (const auto& [file, bytes] : after)
        if (const auto old = before.find(file); old == before.end() || old->second != bytes)
            check(file.rfind("plane1/", 0) == 0 || file.rfind("plane3/", 0) == 0, "only the planes selected in are written: " + file);
    // one of them changed by another window: seen before anything is written
    s2p::PlaneData other;
    check(s2p::loadPlane(dirs[3], other, err) && s2p::setCellLabel(other, 0, false, err), err);
    check(planeslots::refresh(c.slots[3], dirs[3]) == planeslots::Kept && c.slots[3].pd.iscell[0] == 0, "another window's label read");
    check(s2p::setCellTypes(other, {0}, "SST", err), err);
    check(planeslots::refresh(c.slots[3], dirs[3]) == planeslots::SameRois && c.slots[3].pd.stat[0].type == "SST", "read again, the ROIs it had");
    check(s2p::removeRois(other, {0}, err), err);
    check(planeslots::refresh(c.slots[3], dirs[3]) == planeslots::OtherRois && c.slots[3].pd.stat.size() == 2, "other ROIs under the same numbers");
    fs::remove(dirs[3] / "ops.json");
    check(planeslots::refresh(c.slots[3], dirs[3]) == planeslots::Unreadable && !planeslots::edit(c.slots[3], dirs[3], label({0}), err) && !err.empty(),
          "a plane that cannot be read is not written");
}

static void testList() {
    using s2p::curation::Selection;
    planerois::List list;
    check(list.size() == 0 && list.at(0).plane == -1, "an empty list");
    list.reset({0, 5, 0});  // one plane alone: the place is the number
    check(list.size() == 5 && list.index(1, 3) == 3 && list.at(3) == planerois::Roi{1, 3} && list.index(0, 0) == -1, "one plane");
    list.reset({3, 0, 2, 4});
    check(list.size() == 9 && list.index(2, 1) == 4 && list.index(1, 0) == -1 && list.index(3, 4) == -1 && list.index(3, -1) == -1, "places");
    for (int i = 0; i < 9; ++i) check(list.index(list.at(i).plane, list.at(i).roi) == i, "a place and back");
    check(list.at(9).plane == -1 && list.at(-1).plane == -1, "outside");
    std::vector<Selection> planes(4);
    planes[0].chosen = {1}, planes[2].chosen = {0, 1}, planes[2].active = 1, planes[0].anchor = 1;
    Selection all = planerois::join(list, {&planes[0], &planes[1], &planes[2], &planes[3]});
    check(all.chosen == std::set<int>{1, 3, 4} && all.active == 4 && all.anchor == 1, "the selection joined");
    std::vector<int> rows = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    all.click(6, rows, false, true);  // Shift: from plane0's ROI 1 to plane3's ROI 1
    const auto back = planerois::split(list, all);
    check(back[0].chosen == std::set<int>{1, 2} && back[1].chosen.empty() && back[2].chosen == std::set<int>{0, 1} && back[3].chosen == std::set<int>{0, 1} &&
              back[3].active == 1 && back[2].active == -1 && back[0].anchor == 1, "a range of rows over the planes");
    const double nan = std::nan("");
    const std::vector<double> v = {5, nan, 1, 5, 2, 9, nan, 0, 2};
    planerois::sortRows(rows, list, [&](int i) { return v[size_t(i)]; }, true);
    check(rows == std::vector<int>{7, 2, 4, 8, 0, 3, 5, 1, 6}, "sorted, ties by the plane then the number, missing last");
    planerois::sortRows(rows, list, [&](int i) { return v[size_t(i)]; }, false);
    check(rows == std::vector<int>{5, 0, 3, 4, 8, 2, 7, 1, 6}, "descending");
    std::vector<s2p::RoiStat> a(4), b(3), both(7);
    for (int i = 0; i < 7; ++i) {
        s2p::RoiStat& st = both[size_t(i)];
        st.snr = .1 * i * i, st.npix = 20 + 7 * i, st.skew = i == 3 ? nan : 1.0 / (1 + i);
        (i < 4 ? a[size_t(i)] : b[size_t(i - 4)]) = st;
    }
    const auto mask = s2p::curation::featureBit(s2p::curation::Snr) | s2p::curation::featureBit(s2p::curation::Npix) | s2p::curation::featureBit(s2p::curation::Skew);
    check(s2p::curation::scatterFeatures(std::vector<const std::vector<s2p::RoiStat>*>{&a, &b}, mask) == s2p::curation::scatterFeatures(both, mask), "features scaled over the planes together");
}

static void testTiles() {
    for (int n : {1, 2, 3, 4, 9, 30})
        for (double aspect : {0.0, 0.5, 1.0, 2.0}) {
            const auto t = planeslots::tiles(n, 640, 480, aspect, 6, 6, 18);
            check(t.at(-1, 5) == -1 && t.at(5, -1) == -1, "outside the tiles");
            for (int k = 0; k < n; ++k) {
                check(t.at(t.x(k) + 1, t.y(k) + 1) == k && t.at(t.x(k) + t.grid.w - 1, t.y(k) + t.labelH + t.grid.h - 1) == k, "a tile's corners");
                if (n <= 9) check(t.x(k) + t.grid.w <= 640.5f && t.y(k) + t.labelH + t.grid.h <= 480.5f, "within the area");
                if (k % t.grid.cols + 1 < t.grid.cols && k + 1 < n) check(t.at(t.x(k) + t.grid.w + 3, t.y(k) + 1) == -1, "between two tiles");
            }
        }
    check(planeslots::tiles(4, 600, 600, 1, 6, 6, 18).grid.cols == 2, "4 planes: 2 x 2");
    check(planeslots::tiles(0, 600, 600, 1, 6, 6, 18).at(5, 5) == -1, "no plane");
}

int main() {
    const fs::path root = fs::temp_directory_path() / ("neo2p_plane_slots_test_" + std::to_string(std::hash<std::string>{}(fs::current_path().string())));
    fs::remove_all(root);
    int k = 0;
    for (const std::vector<int>& numbers : {std::vector<int>{0}, {0, 1}, {0, 1, 2, 3}, {1, 3}, {0, 1, 2, 3, 4, 5, 6, 7, 8}})
        testEdits(root / std::to_string(k++), numbers);
    testChangedMeanwhile(root / "changed");
    testSeveralPlanes(root / "several");
    testList();
    testTiles();
    fs::remove_all(root);
    std::printf("plane slots: ok\n");
    return 0;
}
