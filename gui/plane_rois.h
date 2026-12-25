// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
//
// All planes in the signal extraction window (s2p_gui.cpp): the ROIs of every plane in one list, for the ROI table and the
// Multi-D feature view, and the selection over them. An ROI is its plane and its number there; the selection is kept a
// plane at a time by those numbers. The place in the list is only for drawing and sorting: it changes when a plane before
// it gains or loses ROIs, so it is made again from the counts and never saved. One plane alone: the place is the number.
// No window here: neo2p_plane_slots_test checks it.
#pragma once

#include <algorithm>
#include <cmath>
#include <map>
#include <vector>

#include "s2p_run.h"
#include "s2p_select.h"

namespace planerois {

struct Roi {
    int plane = -1, roi = -1;
    bool operator==(const Roi& o) const { return plane == o.plane && roi == o.roi; }
};
class List {
public:
    // counts: the ROIs of each plane (0: not in the list)
    void reset(const std::vector<int>& counts) {
        first_.assign(1, 0);
        for (int n : counts) first_.push_back(first_.back() + std::max(0, n));
    }
    int planes() const { return int(first_.size()) - 1; }
    int size() const { return first_.back(); }
    int count(int plane) const { return plane >= 0 && plane < planes() ? first_[size_t(plane) + 1] - first_[size_t(plane)] : 0; }
    Roi at(int i) const {
        if (i < 0 || i >= size()) return {};
        const int k = int(std::upper_bound(first_.begin(), first_.end(), i) - first_.begin()) - 1;
        return {k, i - first_[size_t(k)]};
    }
    int index(int plane, int roi) const { return roi >= 0 && roi < count(plane) ? first_[size_t(plane)] + roi : -1; }

private:
    std::vector<int> first_{0};
};

using s2p::curation::Selection;
// The planes' selections as one over the list, for a click, a range of rows or the next row; split puts it back. The active
// ROI and the one a range starts from are in one plane each.
inline Selection join(const List& list, const std::vector<const Selection*>& planes) {
    Selection all;
    for (int k = 0; k < int(planes.size()); ++k) {
        for (int r : planes[size_t(k)]->chosen)
            if (const int i = list.index(k, r); i >= 0) all.chosen.insert(all.chosen.end(), i);
        if (const int a = list.index(k, planes[size_t(k)]->active); a >= 0) all.active = a;
        if (const int a = list.index(k, planes[size_t(k)]->anchor); a >= 0) all.anchor = a;
    }
    return all;
}
inline std::vector<Selection> split(const List& list, const Selection& all) {
    std::vector<Selection> planes(size_t(list.planes()));
    for (int i : all.chosen)
        if (const Roi r = list.at(i); r.plane >= 0) planes[size_t(r.plane)].chosen.insert(r.roi);
    if (const Roi r = list.at(all.active); r.plane >= 0) planes[size_t(r.plane)].active = r.roi;
    if (const Roi r = list.at(all.anchor); r.plane >= 0) planes[size_t(r.plane)].anchor = r.roi;
    return planes;
}
// These places in the list as each plane's ROI numbers (planes with none left out)
inline std::map<int, std::vector<int>> byPlane(const List& list, const std::set<int>& places) {
    std::map<int, std::vector<int>> m;
    for (int i : places)
        if (const Roi r = list.at(i); r.plane >= 0) m[r.plane].push_back(r.roi);
    return m;
}

// As s2p::curation::sortRows, over the list: value(i) of place i; missing values last in either direction; ties by the
// place (the plane, then the ROI number).
template <class Value> void sortRows(std::vector<int>& rows, const List& list, Value&& value, bool ascending) {
    std::vector<double> v(size_t(list.size()));
    for (int i : rows) v[size_t(i)] = value(i);
    std::sort(rows.begin(), rows.end(), [&](int a, int b) {
        const double x = v[size_t(a)], y = v[size_t(b)];
        const bool fx = std::isfinite(x), fy = std::isfinite(y);
        if (fx != fy) return fx;
        if (!fx || x == y) return a < b;
        return ascending ? x < y : x > y;
    });
}

// Whether a plane read again has the ROIs it had (a selection by their numbers then still holds)
inline bool sameRois(const std::vector<s2p::RoiStat>& a, const std::vector<s2p::RoiStat>& b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](const s2p::RoiStat& x, const s2p::RoiStat& y) {
               return x.xpix == y.xpix && x.ypix == y.ypix;
           });
}

}  // namespace planerois
