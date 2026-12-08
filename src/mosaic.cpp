// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "mosaic.h"

#include <algorithm>
#include <fstream>
#include <map>
#include <sstream>

namespace neo2p::core::vproc {

namespace fs = std::filesystem;

int flatEdge(const Recording& r, bool left) {
    if (!r.gapMask.empty()) {  // known: the columns interpolated in every row
        auto gap = [&](int x, int y) {
            const size_t i = size_t(y) * r.W + x;
            return (r.gapMask[i >> 6] >> (i & 63)) & 1;
        };
        int k = 0;
        for (; k < r.W / 2; ++k) {
            const int x = left ? k : r.W - 1 - k;
            int y = 0;
            while (y < r.H && gap(x, y)) ++y;
            if (y < r.H) break;
        }
        return k;
    }
    int t = 0;
    while (t < r.T && r.signalFilled(t, 0, 0)) ++t;  // the first frame that came
    const uint16_t* p = t < r.T ? r.plane(t, 0, 0) : nullptr;
    if (!p || r.W < 16 || r.H < 16) return 0;
    int k = 0;
    for (; k < r.W / 8; ++k) {
        const int x = left ? k : r.W - 1 - k, inner = left ? x + 1 : x - 1;
        int same = 0;
        for (int y = 0; y < r.H; ++y) same += p[size_t(y) * r.W + x] == p[size_t(y) * r.W + inner] ? 1 : 0;
        if (same < r.H * 9 / 10) break;
    }
    return k;
}

bool openMosaic(const Entry& e, ImageAxes axes, std::unique_ptr<Mosaic>& out, std::string& err, OpenProgress* prog) {
    auto m = std::make_unique<Mosaic>();
    bool allStage = true;
    if (prog) prog->total = int(e.tiles.size());
    for (size_t k = 0; k < e.tiles.size(); ++k) {
        if (prog) prog->done = int(k);
        auto r = std::make_unique<Recording>();
        const Entry& t = e.tiles[k];
        if (!openEntry(*r, t, err)) return false;
        if (k && (r->W != m->tiles[0]->W || r->H != m->tiles[0]->H || r->C != m->tiles[0]->C))
            return err = "Tiles differ in size: " + t.name, false;
        allStage = allStage && r->cfg.hasStage;
        m->stage.push_back({r->cfg.stage[0], r->cfg.stage[1]});
        m->skipL.push_back(flatEdge(*r, true));
        m->skipR.push_back(flatEdge(*r, false));
        m->names.push_back(t.name);
        m->row.push_back(e.row[k]);
        m->col.push_back(e.col[k]);
        m->tiles.push_back(std::move(r));
    }
    if (allStage) {
        m->stageFrom = "Config";
    } else {  // the acquisition software's list of the tiles: tile,row,col,files,x_raw_um,y_raw_um,...
        std::ifstream csv(e.folder / fs::u8path(e.name + "_tiles.csv"));
        std::map<std::string, std::array<double, 2>> at;
        std::string line;
        std::getline(csv, line);
        while (std::getline(csv, line)) {
            std::stringstream ss(line);
            std::vector<std::string> v;
            for (std::string f; std::getline(ss, f, ',');) v.push_back(f);
            if (v.size() >= 6) at[v[3]] = {std::atof(v[4].c_str()), std::atof(v[5].c_str())};
        }
        bool found = !at.empty();
        for (size_t k = 0; k < m->names.size() && found; ++k)
            if (at.count(m->names[k])) m->stage[k] = at[m->names[k]];
            else found = false;
        if (found) m->stageFrom = e.name + "_tiles.csv";
    }
    // The scale and rotation the acquisition planned with (the acquisition software since 2026-10-22).
    const nlohmann::json& ses = m->tiles[0]->session;
    if (ses.is_object() && ses.contains("extra") && ses["extra"].contains("tiling")) {
        const nlohmann::json& tl = ses["extra"]["tiling"];
        if (tl.contains("image_scale") && tl["image_scale"].size() == 2)
            axes.scale[0] = tl["image_scale"][0].get<double>(), axes.scale[1] = tl["image_scale"][1].get<double>();
        if (tl.contains("image_rotation_deg")) axes.rotDeg = tl["image_rotation_deg"].get<double>();
    }
    m->registerTiles(0, m->tiles[0]->Z > 1 ? -1 : 0, axes);
    out = std::move(m);
    return true;
}

}  // namespace neo2p::core::vproc
