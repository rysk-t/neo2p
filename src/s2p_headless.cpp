// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The viewer's processing without a window, for other programs' screens (for a program operated
// from its own screen only, the processing alone): the post-process table (--post-run) and the curation's
// changes (--curate), each a JSON spec in and files / a JSON report out. The post-process window (s2p_post_gui.cpp) uses
// the same loading, event placing and table writing, so a window's export and a --post-run of the same settings agree.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "npy.h"
#include "post_run.h"
#include "roi_wand.h"
#include "s2p_post.h"
#include "s2p_select.h"
#include "s2p_view.h"
#include "run_path.h"
#include "suite2p_project.h"

namespace fs = std::filesystem;
using nlohmann::json;

namespace s2pview {

// A results folder: any plane<k>\ops.json (2026-11-01: a run of some planes, e.g. --planes 2,6, has no plane0).
static bool hasPlanes(const fs::path& dir) {
    std::error_code ec;
    for (int k = 0; k < 64; ++k)
        if (fs::exists(neo2p::ioPath(dir / fs::u8path("plane" + std::to_string(k)) / "ops.json"), ec)) return true;
    return false;
}

bool resolveResults(const fs::path& given, fs::path& results, fs::path& folder, std::string& name, std::string& err,
                    bool importSuite2p) {
    std::error_code ec;
    fs::path path = given;
    // A suite2p project (suite2p_project.h): its folder, a plane folder of it or a file of one. neo2p's
    // files are put beside suite2p's (made again where suite2p changed its own since), then it is a results folder.
    const auto suite2pProject = [&](const fs::path& p, fs::path& root) {
        std::string report;
        return importSuite2p && neo2p::suite2p::findProject(p, root) && neo2p::suite2p::refresh(root, report, err);
    };
    if (fs::path root; suite2pProject(given, root)) path = root;
    else if (!err.empty()) return false;
    if (hasPlanes(path)) {  // the results folder itself
        results = neo2p::ioPath(path,48), folder = path.parent_path(), name = folder.filename().u8string();
        // the recording's name beside it (its <name>_frames.csv), for the events
        for (const auto& e : fs::directory_iterator(folder, ec)) {
            const std::string f = e.path().filename().u8string();
            if (f.size() > 11 && f.compare(f.size() - 11, 11, "_frames.csv") == 0) {
                name = f.substr(0, f.size() - 11);
                break;
            }
        }
        return true;
    }
    Info info;
    if (!inspect(path, info, err)) return false;
    folder = info.folder, name = info.name;
    results = folder / fs::u8path(info.outName);
    // Results made before 2026-11-30, in suite2pf... (the same name after it); suite2p's own beside a recording
    if (!hasPlanes(results) && info.outName.rfind("neo2p", 0) == 0 && hasPlanes(folder / fs::u8path("suite2pf" + info.outName.substr(5))))
        results = folder / fs::u8path("suite2pf" + info.outName.substr(5));
    if (!hasPlanes(results) && info.outName == "neo2p") {  // (suite2p's own there: read first)
        fs::path root;
        if (!suite2pProject(folder / "suite2p", root) && !err.empty()) return false;
    }
    if (!hasPlanes(results) && info.outName == "neo2p" && hasPlanes(folder / "suite2p")) results = folder / "suite2p";
    if (hasPlanes(results)){results=neo2p::ioPath(results,48);return true;}
    // Else the newest session it was joined into, in the folder a session's result goes to (its container)
    fs::path member, container;
    std::string why;
    if (memberPath(path, member, container, why)) {
        const std::vector<fs::path> joined = sessionResultsWith(container, member);
        if (!joined.empty()) return results = neo2p::ioPath(joined[0],48), true;
    }
    return err = "no extraction results (" + results.u8string() + ")", false;
}

bool loadResults(const fs::path& results, std::vector<LoadedPlane>& planes, std::string& err) {
    planes.clear();
    std::error_code ec;
    for (int k = 0; k < 64; ++k) {
        const fs::path dir = results / fs::u8path("plane" + std::to_string(k));
        if (!fs::exists(dir / "ops.json", ec)) continue;
        LoadedPlane p;
        p.dir = dir, p.number = k;
        std::string e;
        if (!s2p::loadPlane(dir, p.d, e)) {
            err += "plane" + std::to_string(k) + ": " + e + "\n";
            continue;
        }
        planes.push_back(std::move(p));
    }
    if (planes.empty() && err.empty()) err = "no planes in " + results.u8string();
    return !planes.empty();
}

bool createPostExportDirectory(const fs::path& results,const std::string& stamp,fs::path& dir,std::string& err){
    return reservePostExport(results/"post",stamp,dir,err);
}

bool reservePostExport(const fs::path& folder,const std::string& stamp,fs::path& dir,std::string& err){
    dir.clear();err.clear();
    const auto parent=neo2p::ioPath(folder,64);
    std::error_code ec;fs::create_directories(parent,ec);
    if(ec)return err="Cannot create: "+parent.u8string(),false;
    // Only the creator owns a timestamp directory. A successful exists
    // check is not enough: another export may create it before this one.
    for(unsigned k=0;k<10000;++k){
        const auto candidate=neo2p::ioPath(parent/fs::u8path(stamp+(k?"_"+std::to_string(k):std::string())),48);
        if(fs::create_directory(candidate,ec)){dir=candidate;return true;}
        if(ec&&ec!=std::errc::file_exists)return err="Cannot create export directory: "+candidate.u8string(),false;
    }
    return err="Cannot reserve a new Post-process export directory: "+parent.u8string(),false;
}

bool writePostTable(const fs::path& dir, const s2p::post::Table& t, const std::vector<LoadedPlane>& planes, double fs, bool npy,
                    bool csv, std::string& err) {
    const int R = int(t.rows.size()), T = t.T;
    auto planeNo = [&](int pi) { return pi >= 0 && pi < int(planes.size()) ? planes[size_t(pi)].number : pi; };
    if (npy) {
        if (!s2p::writeNpy(dir / "traces.npy", "<f4", {int64_t(R), int64_t(T)}, t.values)) return err = "cannot write traces.npy", false;
        std::ofstream f(dir / "rows.csv", std::ios::binary);
        // dff_floor: its ROIs whose dF/F was divided by the noise floor; type: the ROI's (curation), a mean's empty
        // coupling (2026-11-30, the last column): the ROI's population coupling (s2p_post.h), empty where there is none
        f << "row,plane,plane_name,roi,cell,n,cluster,dff_floor,type,coupling\n";
        auto quoted = [](const std::string& v) {  // a CSV field: quoted when it has a comma, a quote or a line break
            if (v.find_first_of(",\"\r\n") == std::string::npos) return v;
            std::string q = "\"";
            for (char ch : v) q += ch == '"' ? std::string("\"\"") : std::string(1, ch);
            return q + "\"";
        };
        for (int r = 0; r < R; ++r) {
            const s2p::post::TableRow& w = t.rows[size_t(r)];
            const auto& st = planes[size_t(w.plane)].d.stat;
            const std::string type = w.roi >= 0 && w.roi < int(st.size()) ? st[size_t(w.roi)].type : std::string();
            f << r << "," << planeNo(w.plane) << "," << quoted(planes[size_t(w.plane)].d.name) << "," << w.roi << "," << (w.cell ? 1 : 0) << ","
              << w.n << "," << w.cluster << "," << w.floored << "," << quoted(type) << ",";
            if (std::isfinite(w.coupling)) f << w.coupling;
            f << "\n";
        }
        f.close();if (!f) return err = "cannot write rows.csv", false;
    }
    if (csv) {
        std::ofstream f(dir / "traces.csv", std::ios::binary);
        f << "time_s";
        for (const s2p::post::TableRow& w : t.rows)
            f << ",plane" << planeNo(w.plane) << (w.roi < 0 ? std::string("_mean") : "_roi" + std::to_string(w.roi));
        f << "\n";
        char b[32];
        for (int k = 0; k < T; ++k) {
            std::snprintf(b, sizeof(b), "%.6g", double(k) / fs);
            f << b;
            for (int r = 0; r < R; ++r) {
                std::snprintf(b, sizeof(b), ",%.6g", double(t.values[size_t(r) * T + size_t(k)]));
                f << b;
            }
            f << "\n";
        }
        f.close();if (!f) return err = "cannot write traces.csv", false;
    }
    return true;
}

json postSettings(const s2p::post::Options& o, const s2p::post::Selection& s, const s2p::post::Table& t, const std::vector<LoadedPlane>& planes,
                  const std::vector<std::pair<double, double>>& events, const fs::path& results, const SessionAxis* session) {
    json j = s2p::post::toJson(o, s);
    j["format"] = "neo2p post-process 2";
    j["results"] = results.u8string();
    j["fs"] = o.fs, j["frames"] = t.T, j["rows"] = t.rows.size();
    if (t.truncated) j["rows_truncated"] = true;  // (more rows chosen than Selection::maxRows: the rest are not in the table)
    json planesJ = json::array(), groups = json::array(), ev = json::array();
    for (const LoadedPlane& p : planes) planesJ.push_back({{"index", int(&p - planes.data())}, {"plane", p.number}, {"name", p.d.name}, {"rois", p.d.stat.size()}});
    for (const auto& [row, pi] : t.groups) groups.push_back({{"first_row", row}, {"plane", pi >= 0 ? planes[size_t(pi)].number : -1}});
    for (const auto& [a, b] : events) ev.push_back({a, b});
    j["planes"] = planesJ, j["groups"] = groups, j["events_s"] = ev;
    j["time_axis"] = "frame / fs, the first frame 0 [s]; events_s on it (from events.log and <name>_frames.csv)";
    if (session) {  // the recordings joined, in order, each from start_s (its events within its own span)
        json rec = json::array();
        for (size_t k = 0; k < session->files.size(); ++k)
            rec.push_back({{"file", session->files[k]}, {"frames", session->frames[k]}, {"start_s", session->startS[k]}});
        j["recordings"] = rec;
    }
    return j;
}

namespace {
bool readJson(const fs::path& file, json& j, std::string& err) {
    try {
        std::ifstream in(file, std::ios::binary);
        if (!in) return err = "cannot read " + file.u8string(), false;
        j = json::parse(in);
        return true;
    } catch (const std::exception& e) {
        return err = file.u8string() + ": " + e.what(), false;
    }
}
int fail(const fs::path& out, const std::string& err) {
    std::fprintf(stderr, "%s\n", err.c_str());
    std::error_code ec;
    if (!out.empty()) {
        fs::create_directories(out, ec);
        std::ofstream(out / "error.txt", std::ios::binary) << err << "\n";
    }
    return 1;
}
}  // namespace

int postHeadless(const fs::path& path, const fs::path& specFile, const fs::path& out, bool readOnly) {
    fs::path results, folder;
    std::string name, err;
    json spec = json::object();
    if (!specFile.empty() && !readJson(specFile, spec, err)) return fail(out, err);
    if (!resolveResults(path, results, folder, name, err, !readOnly && postOutput(path) == path)) return fail(out, err);
    std::vector<LoadedPlane> planes;
    const bool replay = savedPostRun(spec, results);
    if (replay) {
        // A partial rerun may have left unrelated planes in the very same folder.
        const auto dir = neo2p::normalizedLogicalPath(results);
        std::string note;
        const auto runs = postRuns(postOutput(dir), note);
        const auto run = std::find_if(runs.begin(), runs.end(), [&](const PostRun& r) {
            return samePostPath(r.results, dir) && r.matches(spec);
        });
        if (run == runs.end()) return fail(out, "Saved run changed or missing: " + dir.u8string() + "\n" + note);
        if (!run->load(planes, err)) return fail(out, err);
    } else if (!loadResults(results, planes, err) || !err.empty()) return fail(out, err);
    s2p::post::Options o;
    s2p::post::Selection s;
    const json& ops = planes[0].d.ops;  // the extraction's own neuropil coefficient and maximin as defaults
    o.neucoeff = ops.value("neucoeff", 0.7), o.winS = ops.value("win_baseline", 60.0), o.sigFrames = ops.value("sig_baseline", 10.0);
    if (!s2p::post::fromJson(spec, o, s, err)) return fail(out, err);
    if (s.plane >= int(planes.size())) return fail(out, "plane index out of range");
    o.fs = planes[0].d.fs > 0 ? planes[0].d.fs : 1.0;
    std::vector<const s2p::PlaneData*> ps;
    for (const LoadedPlane& p : planes) ps.push_back(&p.d);
    const s2p::post::Table t = s2p::post::buildTable(ps, o, s);
    std::error_code ec;
    fs::create_directories(out, ec);
    if (ec) return fail(out, "cannot make " + out.u8string());
    if (!writePostTable(out, t, planes, o.fs, true, spec.value("csv", false), err)) return fail(out, err);
    SessionAxis axis;
    const bool session = sessionAxisForOps(ops, o.fs, axis);
    json settings = postSettings(o, s, t, planes, axis.events, results, session ? &axis : nullptr);
    if (replay) settings["run_id"] = spec["run_id"];
    {  // (checked: one left from an earlier table would be read with this table's traces)
        std::ofstream f(out / "settings.json", std::ios::binary);
        f << settings.dump(2) << "\n";
        f.close();
        if (!f) return fail(out, "Cannot write: " + (out / "settings.json").u8string());
    }
    std::printf("%zu rows, %d frames -> %s%s\n", t.rows.size(), t.T, out.u8string().c_str(),
                t.truncated ? " (more rows were chosen: the rest left out)" : "");
    return 0;
}

int curateHeadless(const fs::path& path, const fs::path& specFile, const fs::path& report) {
    fs::path results, folder;
    std::string name, err;
    json rep = {{"ok", false}, {"done", json::array()}};
    auto finish = [&](bool ok, const std::string& e) {
        rep["ok"] = ok;
        if (!e.empty()) rep["error"] = e;
        const std::string text = rep.dump(2,' ',false,json::error_handler_t::replace);
        if (!report.empty()) std::ofstream(report, std::ios::binary) << text << "\n";
        std::printf("%s\n", text.c_str());
        return ok ? 0 : 1;
    };
    if (!resolveResults(path, results, folder, name, err)) return finish(false, err);
    json spec;
    if (!readJson(specFile, spec, err)) return finish(false, err);
    const json& ops = spec.is_object() && spec.contains("ops") ? spec["ops"] : spec;
    if (!ops.is_array()) return finish(false, "the spec is not a list of operations ({\"ops\": [...]} or [...])");
    std::map<int, s2p::PlaneData> loaded;  // by plane number, loaded when first used
    auto plane = [&](int k, s2p::PlaneData*& p) {
        auto it = loaded.find(k);
        if (it == loaded.end()) {
            s2p::PlaneData d;
            if (!s2p::loadPlane(results / fs::u8path("plane" + std::to_string(k)), d, err)) return false;
            it = loaded.emplace(k, std::move(d)).first;
        }
        p = &it->second;
        return true;
    };
    for (const json& op : ops) {
        try {
            const std::string what = op.at("op").get<std::string>();
            const int k = op.at("plane").get<int>();
            s2p::PlaneData* p = nullptr;
            if (!plane(k, p)) return finish(false, "plane" + std::to_string(k) + ": " + err);
            std::vector<int> rois = op.value("rois", std::vector<int>());
            // Or the ROIs by a range of a column (the histogram's, ): "where": {"column": "npix", "min": 0,
            // "max": 40, "among": "cells" | "not_cells" | "all"}.
            if (op.contains("where")) {
                const json& w = op["where"];
                const int col = s2p::curation::columnByName(w.at("column").get<std::string>());
                if (col < 0) return finish(false, "unknown column: " + w.at("column").get<std::string>());
                if (col == s2p::curation::NeoProb || col >= s2p::curation::PeakZ)
                    s2p::roiMeasures(*p, nullptr, col >= s2p::curation::MeanRingZ);
                const std::string among = w.value("among", std::string("all"));
                if (among != "cells" && among != "not_cells" && among != "all") return finish(false, "among: cells, not_cells or all");
                rois = s2p::curation::inRange(p->stat, p->iscell, s2p::curation::Column(col), w.value("min", -1e300), w.value("max", 1e300),
                                              among == "cells" ? 0 : among == "not_cells" ? 1 : 2);
            }
            for (int r : rois)
                if (r < 0 || r >= int(p->stat.size())) return finish(false, "ROI " + std::to_string(r) + " out of range in plane" + std::to_string(k));
            if (what == "label") {  // cell (true) or not (false), iscell.npy (the classifier's first kept)
                const bool cell = op.at("cell").get<bool>();
                int changed = 0;
                if (!s2p::setCellLabels(*p, rois, cell, changed, err)) return finish(false, err);
                rep["done"].push_back({{"op", what}, {"plane", k}, {"rois", rois.size()}, {"changed", changed}});
            } else if (what == "remove") {  // out of every file (the run's files kept in plane<k>\detected\ the first time)
                const size_t before = p->stat.size();
                if (!s2p::removeRois(*p, rois, err)) return finish(false, err);
                rep["done"].push_back({{"op", what}, {"plane", k}, {"removed", before - p->stat.size()}, {"rois_left", p->stat.size()},
                                       {"junk", p->junk.stat.size()}, {"note", "ROI numbers after the removed ones moved down; the removed in junk\\"}});
            } else if (what == "restore") {  // junk ROIs (plane<k>\junk\, indices there) back at the end 
                const std::vector<int> junk = op.at("junk").get<std::vector<int>>();
                const size_t before = p->stat.size();
                if (!s2p::restoreJunk(*p, junk, err)) return finish(false, err);
                rep["done"].push_back({{"op", what}, {"plane", k}, {"restored", p->stat.size() - before}, {"first_roi", before},
                                       {"junk_left", p->junk.stat.size()}});
            } else if (what == "min_size") {  // cells smaller than min_um [um] across made not cells 
                double umY = 1, umX = 1;
                if (p->ops.contains("um_per_px") && p->ops["um_per_px"].is_array() && p->ops["um_per_px"].size() == 2)
                    umY = p->ops["um_per_px"][0].get<double>(), umX = p->ops["um_per_px"][1].get<double>();
                const double minUm = op.at("min_um").get<double>();
                int changed = 0;
                if (!s2p::applyMinSizeLabels(*p, minUm, umX, umY, changed, err)) return finish(false, err);
                rep["done"].push_back({{"op", what}, {"plane", k}, {"min_um", minUm}, {"changed", changed}});
            } else if (what == "stats") {  // roughness / solidity computed again and every file written
                double umY = 1, umX = 1;
                if (p->ops.contains("um_per_px") && p->ops["um_per_px"].is_array() && p->ops["um_per_px"].size() == 2)
                    umY = p->ops["um_per_px"][0].get<double>(), umX = p->ops["um_per_px"][1].get<double>();
                s2p::shapeStats(p->stat, umY, umX, true);
                if (!s2p::saveAll(*p, err)) return finish(false, err);
                rep["done"].push_back({{"op", what}, {"plane", k}, {"rois", p->stat.size()}});
            } else if (what == "wand_preview") {  // read-only Cell Magic Wand contour around (x, y); writes no files
                double umY = 1, umX = 1;
                if (p->ops.contains("um_per_px") && p->ops["um_per_px"].is_array() && p->ops["um_per_px"].size() == 2)
                    umY = p->ops["um_per_px"][0].get<double>(), umX = p->ops["um_per_px"][1].get<double>();
                if (!(umX > 0) || !std::isfinite(umX)) umX = 1;
                if (!(umY > 0) || !std::isfinite(umY)) umY = 1;
                double baseUm = 10.0;
                if (p->ops.contains("detect") && p->ops["detect"].contains("diameter") && p->ops["detect"]["diameter"].is_array() &&
                    p->ops["detect"]["diameter"].size() == 2) {
                    const double dy = p->ops["detect"]["diameter"][0].get<double>();
                    const double dx = p->ops["detect"]["diameter"][1].get<double>();
                    if (dx > 0 && dy > 0) baseUm = 0.5 * (dy * umY + dx * umX);
                }
                const std::string imgName = op.value("image", std::string("mean"));
                const std::vector<float>* srcImg = &p->meanImg;
                if (imgName == "enhanced" && !p->meanImgE.empty()) srcImg = &p->meanImgE;
                else if (imgName == "max" && !p->maxImg.empty()) srcImg = &p->maxImg;
                else if (imgName == "std" && !p->stdImg.empty()) srcImg = &p->stdImg;
                else if (imgName == "vcorr" && !p->vcorr.empty()) srcImg = &p->vcorr;
                else if (imgName == "max_proj" && !p->maxProj.empty()) srcImg = &p->maxProj;
                else if (imgName != "mean") return finish(false, "wand_preview: unavailable or unknown image: " + imgName);

                s2p::MagicWandOptions wopt;
                wopt.minDiameterUm = op.value("min_um", 0.5 * baseUm);
                wopt.maxDiameterUm = op.value("max_um", 2.0 * baseUm);
                wopt.smoothness = op.value("smoothness", 0.5);
                wopt.darkNucleus = op.value("dark_nucleus", false);
                wopt.umPerPxX = umX;
                wopt.umPerPxY = umY;
                const double wx = op.at("x").get<double>(), wy = op.at("y").get<double>();
                const s2p::MagicWandResult wr = s2p::magicWand(*srcImg, p->W, p->H, wx, wy, wopt);
                if (!wr.ok) return finish(false, "wand_preview: " + wr.error);
                rep["done"].push_back({{"op", what}, {"plane", k}, {"image", imgName}, {"seed", {wr.seedX, wr.seedY}},
                                       {"npix", wr.xpix.size()}, {"mean_radius_px", wr.meanRadiusPx},
                                       {"diameter_um", wr.equivDiameterUm}, {"contour_x", wr.contourX}, {"contour_y", wr.contourY}});
            } else {
                return finish(false, "unknown op: " + what);
            }
        } catch (const std::exception& e) {
            return finish(false, std::string("op: ") + e.what());
        }
    }
    return finish(true, "");
}

}  // namespace s2pview
