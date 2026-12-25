// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "finite_bits.h"
#include "commands.h"
#include "run_path.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cwchar>
#include <fstream>
#include <limits>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>
#include <type_traits>
#ifndef _WIN32
#include <unistd.h>
#endif

#include <nlohmann/json.hpp>

#include "cells.h"
#include "cnn/max11.h"
#include "cnn/residual.h"
#include "cellpose/detector.h"
#include "detect.h"
#include "lccd.h"
#include "npy.h"
#include "pipeline.h"
#include "preprocess_preview.h"
#include "recording_read.h"
#include "s2p_view.h"
#include "plain_tiff.h"
#include "stat_io.h"
#include "text.h"

namespace neo2p::core::vproc {

namespace fs = std::filesystem;
using namespace detail;

static bool interpolationArg(const std::wstring& v, std::optional<motion::Interpolation>& mode) {
    if (v == L"bilinear") mode = motion::Interpolation::Bilinear;
    else if (v == L"bicubic") mode = motion::Interpolation::Bicubic;
    else return false;
    return true;
}

static bool motionFileArg(const std::wstring& v) {
    const auto ext = fs::path(v).extension();
    return ext == L".json" || ext == L".f32";
}

ExportArgs parseExportArgs(int argc, wchar_t** argv, int first) {
    ExportArgs x;
    auto three = [&](const std::wstring& v, auto& out3) {
        double a[3] = {0, 0, 0};
        if (std::swscanf(v.c_str(), L"%lf,%lf,%lf", &a[0], &a[1], &a[2]) != 3) return false;
        for (int k = 0; k < 3; ++k) out3[k] = static_cast<std::remove_reference_t<decltype(out3[0])>>(a[k]);
        return true;
    };
    for (int i = first; i < argc && x.bad.empty(); ++i) {
        const std::wstring a = argv[i], v = i + 1 < argc ? argv[i + 1] : L"";
        const std::string bad = "bad option " + fs::path(a).u8string() + (v.empty() ? "" : " " + fs::path(v).u8string());
        bool ok = true;
        if (a == L"--mc-block-um") {
            x.mcBlockUm = true;
            continue;
        }
        if (a == L"--subtract-offset") {
            x.subtractOffset = true;
            continue;
        }
        if (a == L"--subtract-pixel-min") {
            x.subtractPixelMin = true;
            continue;
        }
        if (v.empty()) ok = false;
        else if (a == L"--paths") {
            std::wstringstream ss(v);
            for (std::wstring p; std::getline(ss, p, L',');) {
                wchar_t* end = nullptr;
                const long n = std::wcstol(p.c_str(), &end, 10);
                ok = ok && !p.empty() && *end == 0;
                x.paths.push_back(int(n));
            }
        } else if (a == L"--mc") {
            x.mcFile.clear();
            x.mc = v == L"rigid" ? 1 : v == L"nonrigid" ? 2 : v == L"file" ? 3 : 0;
            if (motionFileArg(v)) x.mcFile = v, x.mc = 3;
            ok = x.mc != 0 || v == L"none";
        } else if (a == L"--mc-interpolation") {
            ok = interpolationArg(v, x.interpolation);
        } else if (a == L"--mc-block") {
            x.mcBlock = int(std::wcstol(v.c_str(), nullptr, 10));
            ok = x.mcBlock > 0;
        } else if (a == L"--mc-channel") {
            x.mcChannel = int(std::wcstol(v.c_str(), nullptr, 10));
            ok = x.mcChannel >= 0;
        } else if (a == L"--mc-passes") {
            x.mcPasses = int(std::wcstol(v.c_str(), nullptr, 10));
            ok = x.mcPasses >= 1 && x.mcPasses <= 8;
        } else if (a == L"--mc-max-rigid" || a == L"--mc-max-block") {
            wchar_t* end = nullptr;
            const long n = std::wcstol(v.c_str(), &end, 10);
            const bool rigid = a == L"--mc-max-rigid";
            ok = *end == 0 && n >= 1 && n <= (rigid ? MotionOptions::kMaxRigidLimit : MotionOptions::kMaxBlockLimit);
            (rigid ? x.mcMaxRigid : x.mcMaxBlock) = int(n);
        } else if (a == L"--planes-by-frame") {
            wchar_t* end = nullptr;
            x.planesByFrame = int(std::wcstol(v.c_str(), &end, 10));
            ok = *end == 0 && x.planesByFrame >= 1 && x.planesByFrame <= 8;
        } else if (a == L"--mc-method") {
            x.mcMethod = v == L"neo2p" ? 0 : v == L"suite2p" ? 1 : -1;
            ok = x.mcMethod >= 0;
        } else if (a == L"--mc-ref") {
            x.mcRef = v == L"first" ? 0 : v == L"spread" ? 1 : -1;
            ok = x.mcRef >= 0;
        } else if (a == L"--align") {
            x.align = v == L"file", ok = x.align;
        } else if (a == L"--mc-whiten" || a == L"--mc-sigma") {
            wchar_t* end = nullptr;
            const double d = std::wcstod(v.c_str(), &end);
            ok = *end == 0 && d >= 0 && d <= (a == L"--mc-whiten" ? 1 : 10);
            (a == L"--mc-whiten" ? x.mcWhiten : x.mcSigma) = d;
        } else if (a == L"--median") {
            x.filters.median = true, ok = three(v, x.filters.size);
            for (int& s : x.filters.size) s = std::clamp(s | 1, 1, 15);
        } else if (a == L"--gauss") {
            x.filters.gauss = true, ok = three(v, x.filters.sigma);
            for (float& s : x.filters.sigma) s = std::clamp(s, 0.f, 10.f);
        } else if (a == L"--proj") {  // one or several (mean,std,max)
            std::wstringstream ss(v);
            for (std::wstring w; std::getline(ss, w, L',');) {
                const int m = w == L"mean" ? 1 : w == L"max" ? 2 : w == L"std" ? 3 : 0;
                if (!m) ok = false;
                else if (std::find(x.projs.begin(), x.projs.end(), m) == x.projs.end()) x.projs.push_back(m);
            }
            ok = ok && !x.projs.empty();
        } else if (a == L"--proj-axis") {
            x.axis = v == L"t" ? 0 : v == L"z" ? 1 : -2;
            ok = x.axis >= 0;
        } else if (a == L"--interp") {  // square pixels
            x.aspect = v == L"x" ? 1 : v == L"y" ? 2 : 0;
            ok = x.aspect != 0;
        } else {
            ok = false;
        }
        if (!ok) x.bad = bad;
        ++i;
    }
    if (x.bad.empty() && x.interpolation && !x.mc) x.bad = "--mc-interpolation requires motion correction";
    if (x.bad.empty() && x.axis >= 0 && x.projs.empty()) x.bad = "--proj-axis without --proj";
    if (x.bad.empty() && x.mcBlock > 0 && x.mc != 2) x.bad = "--mc-block without --mc nonrigid";
    if (x.bad.empty() && x.mcBlockUm && x.mc != 2) x.bad = "--mc-block-um without --mc nonrigid";
    if (x.bad.empty() && x.mcPasses > 0 && x.mc != 1 && x.mc != 2) x.bad = "--mc-passes without --mc rigid|nonrigid";
    if (x.bad.empty() && x.mcChannel >= 0 && x.mc != 1 && x.mc != 2) x.bad = "--mc-channel without --mc rigid|nonrigid";
    if (x.bad.empty() && x.mcMethod >= 0 && x.mc != 1 && x.mc != 2) x.bad = "--mc-method without --mc rigid|nonrigid";
    if (x.bad.empty() && (x.mcWhiten >= 0 || x.mcSigma >= 0 || x.mcRef >= 0) && x.mc != 1 && x.mc != 2)
        x.bad = "--mc-whiten / --mc-sigma / --mc-ref without --mc rigid|nonrigid";
    if (x.bad.empty() && x.mcMaxRigid > 0 && x.mc != 1 && x.mc != 2) x.bad = "--mc-max-rigid without --mc rigid|nonrigid";
    if (x.bad.empty() && x.mcMaxBlock > 0 && x.mc != 2) x.bad = "--mc-max-block without --mc nonrigid";
    if (x.bad.empty() && (x.mcMaxRigid > 0 || x.mcMaxBlock > 0) && x.mcMethod == 1)
        x.bad = "--mc-max-rigid / --mc-max-block with --mc-method suite2p (it searches its own range)";
    return x;
}

int exportCheck(const fs::path& path, const fs::path& out, const ExportArgs& a, const RigAxes& rigAxes) {
    std::ofstream o(fs::path(out.wstring() + L".txt"));
    if (!a.bad.empty()) return o << a.bad << "\n", 1;
    std::vector<Entry> list;
    int pick = 0;
    std::string err;
    if (!openRecording(path, list, pick, err)) return o << err << "\n", 1;
    const Entry& e = list[size_t(pick)];
    Recording one;
    std::unique_ptr<Mosaic> mosaic;
    if (e.mosaic) {
        const ImageAxes ax = rigAxes ? rigAxes() : ImageAxes();
        if (!openMosaic(e, ax, mosaic, err)) return o << err << "\n", 1;
    } else if (!openEntry(one, e, err, a.planesByFrame)) {
        return o << err << "\n", 1;
    }
    if (mosaic && a.planesByFrame > 1) return o << "--planes-by-frame: not on the tiles' canvas\n", 1;
    const Recording& r = mosaic ? *mosaic->tiles[0] : one;
    ExportOptions x;
    for (int s : a.paths) {
        if (s < 0 || s >= std::min(r.planes, kMaxPlanes)) return o << fmt("--paths: no path %d (the recording has %d)\n", s, r.planes), 1;
        if (std::find(x.planes.begin(), x.planes.end(), s) == x.planes.end()) x.planes.push_back(s);
    }
    if (a.paths.empty())
        for (int s = 0; s < std::min(r.planes, kMaxPlanes); ++s) x.planes.push_back(s);
    if (!a.projs.empty()) {
        x.projMode = a.projs[0], x.projOverZ = a.axis == 1 || (a.axis < 0 && r.T == 1), x.projBatch = a.projs;
        if ((x.projOverZ ? r.Z : r.T) < 2) return o << "--proj: the recording has one " << (x.projOverZ ? "Z step" : "time") << "\n", 1;
        if (a.projs.size() > 1) x.projShare = std::make_shared<ProjectionShare>();
    }
    if (a.filters.filters()) {
        if (r.Z < 2) return o << "--median / --gauss: Z stacks only\n", 1;
        if (x.projMode && !x.projOverZ) return o << "--median / --gauss: not on a projection over time\n", 1;
        x.proc.median = a.filters.median, x.proc.gauss = a.filters.gauss;
        for (int k = 0; k < 3; ++k) x.proc.size[k] = a.filters.size[k], x.proc.sigma[k] = a.filters.sigma[k];
    }
    x.subtractOffset = a.subtractOffset;
    x.aspect = a.aspect;
    if (a.mc && mosaic) return o << "--mc: not on the tiles' canvas\n", 1;
    std::atomic<bool> cancel{false};
    if (a.mc == 3) {  // as the window reads it on opening
        const fs::path f = a.mcFile.empty() ? motionCacheFile(one,e.name) : a.mcFile;
        auto m = std::make_shared<MotionTable>();
        if (!m->load(f, err)) return o << "--mc file: " << u8(f) << ": " << err << "\n", 1;
        if (!m->validateGeometry(r.T,r.Z,err)) return o << "--mc file: " << u8(f) << ": " << err << "\n", 1;
        if(!m->scanFingerprint.empty())return o<<"--mc file: scan-coordinate motion table requires matching scan preprocessing\n",1;
        for (int path : x.planes)
            for (int c = 0; c < std::min(r.adCh, kMaxChannels); ++c)
                if (!m->validateChannel(path, c, r.W, r.H, err)) return o << err << "\n", 1;
        if (a.interpolation) m->opt.interpolation = *a.interpolation;
        x.proc.motion = m;
    } else if (a.mc) {  // as the window's motion correction
        auto m = std::make_shared<MotionTable>();
        m->alongZ = r.T == 1 && r.Z > 1, m->opt.nonrigid = a.mc == 2, m->opt.adZero = r.cfg.adZero, m->T = r.T, m->Z = r.Z;
        if (a.interpolation) m->opt.interpolation = *a.interpolation;
        if (a.mcBlock > 0) m->opt.block = a.mcBlock;
        if (a.mcBlockUm) {
            if (!r.scaleKnown) return o << "--mc-block-um: the recording does not give its pixel size\n", 1;
            m->opt.setBlock(m->opt.block, true, r.cfg.step[1], r.cfg.step[2]);
        }
        if (a.mcPasses > 0) m->opt.passes = a.mcPasses;
        if (a.mcChannel >= 0) m->opt.channel = a.mcChannel;
        m->opt.suite2p = a.mcMethod == 1;
        if (a.mcWhiten >= 0) m->opt.whiten = a.mcWhiten;
        if (a.mcSigma >= 0) m->opt.smoothSigma = a.mcSigma;
        if (a.mcRef >= 0) m->opt.spreadRef = a.mcRef == 1;
        if (a.mcMaxRigid > 0) m->opt.maxRigid = a.mcMaxRigid;
        if (a.mcMaxBlock > 0) m->opt.maxBlock = a.mcMaxBlock;
        motion::ThreadPool pool(0);
        // As the window: time-multiplex's lanes apart, unless --mc-channel says the channel to register.
        const std::vector<std::vector<int>> lanes = a.mcChannel >= 0 ? std::vector<std::vector<int>>{{}} : motionLanes(one);
        auto warnUnmeasured=[&](int s,int ch){
            if(r.T>1&&r.Z==1){
                const auto warning=noMeasuredMotionWarning(s,ch);
                o<<warning<<"\n";std::cerr<<warning<<std::endl;
            }
        };
        for (int s : x.planes) {
            const auto t1 = std::chrono::steady_clock::now();
            std::vector<PlaneMotion> pms;
            std::atomic<int> done{0};
            // ReadFile reads, a reader lent each frame (through the mapping, a DCIMG on an HDD read at ~11 MB/s the first
            // time), the readers gone with this getter, before the recording.
            const auto readers = std::make_shared<PlaneReaders>();
            auto get = [&one, s, readers](int t, int z, Frame& f) { return readers->planeFrame(one, t, z, s, f); };
            bool measured = false;
            try {  // (memory for the frames, which the pool's workers now pass on): no export, written here, status 1
                measured = measureLanes(s, r.T, r.Z, m->alongZ, m->opt, lanes, get, pool, pms, cancel, done, err);
            } catch (const std::exception& e) {
                return o << "path " << s << ": motion correction failed: " << e.what() << "\n", 1;
            }
            if (!measured) {
                o << "path " << s << ": " << err << "\n";
                warnUnmeasured(s,-1);
                continue;
            }
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            for (PlaneMotion& pm : pms) {
                int ok = 0;
                double maxR = 0, maxB = 0;
                for (const auto& f : pm.frames) {
                    if (!f.ok) continue;
                    ++ok;
                    maxR = std::max(maxR, std::hypot(double(f.rigid[0]), double(f.rigid[1])));
                    for (size_t i = 0; i < f.dx.size(); ++i)
                        maxB = std::max(maxB, std::hypot(double(f.dx[i] - f.rigid[0]), double(f.dy[i] - f.rigid[1])));
                }
                std::string lane = pm.lane < 0 ? "" : pm.lane == 1 ? " delayed (ch" : " direct (ch";
                for (size_t k = 0; pm.lane >= 0 && k < pm.channels.size(); ++k) lane += fmt("%s%d", k ? "," : " ", pm.channels[k]);
                if (pm.lane >= 0) lane += ")";
                const bool s2pMeasure = m->opt.suite2p && !m->alongZ;
                const std::string search = s2pMeasure ? "" : a.mc == 2 ? fmt(", search +-%d / +-%d px", m->opt.maxRigid, m->opt.maxBlock)
                                                                       : fmt(", search +-%d px", m->opt.maxRigid);
                o << fmt("path %d%s: %s %s%s (whiten %.2f, sigma %.2f px%s%s), %d / %zu frames corrected, rigid up to %.2f px, blocks (%d x %d, %d x %d px) up to %.2f px beyond it, %.1f s (reference %.1f s)\n", s,
                         lane.c_str(), m->alongZ ? "along Z" : "over time", a.mc == 2 ? "nonrigid" : "rigid", s2pMeasure ? " (suite2p)" : "",
                         m->opt.whiten, m->opt.smoothSigma, m->alongZ ? "" : m->spreadReference() ? ", reference spread" : ", reference first",
                         search.c_str(), ok, pm.frames.size(), maxR, pm.bx, pm.by, pm.block, pm.blockH > 0 ? pm.blockH : pm.block, maxB, secs, pm.refSeconds);
                for (size_t k = 0; k < pm.passes.size(); ++k)
                    o << fmt("  pass %zu: %d frames, mean shift %.3f px rigid, %.3f px blocks beyond it%s\n", k + 1, pm.passes[k].frames, pm.passes[k].rigidPx,
                             pm.passes[k].blockPx, k ? " (what was left)" : "");
                if(!pm.hasMeasuredShift()){
                    if(pm.channels.empty())warnUnmeasured(s,-1);
                    else for(int ch:pm.channels)warnUnmeasured(s,ch);
                }
                m->planes.push_back(std::move(pm));
            }
        }
        if (!m->save(fs::path(out.wstring() + L"_motion.json"), err)) o << err << "\n";
        x.proc.motion = m;
    }
    if (a.subtractPixelMin) {  // measured now (neo2p keeps no cache of it)
        if (mosaic) return o << "--subtract-pixel-min: not on the tiles' canvas\n", 1;
        PixelMin m = recordingPixelMin(one, nullptr, nullptr);
        if (m.empty()) return o << "--subtract-pixel-min: no minimum\n", 1;
        x.pixelMin = std::make_shared<const PixelMin>(std::move(m));
    }
    if (a.align) {  // as the window reads it on opening
        if (mosaic || r.Z > 1) return o << "--align: time series and single images only\n", 1;
        const fs::path f = cachedOrBeside(one, e.name + "_align.json");
        auto t = std::make_shared<AlignTable>();
        if (!t->load(f, err)) return o << "--align file: " << u8(f) << ": " << err << "\n", 1;
        for (const PlaneAlign& pa : t->planes)
            if (pa.r.W != r.W || pa.r.H != r.H)
                return o << "--align file: " << u8(f) << ": for a recording of another size\n", 1;
        x.align = t;
    }
    o << e.label << "\n";
    // Several projections: each to OUT_<mode>.tif, made together (ProjectionShare).
    const std::vector<int> modes = a.projs.size() > 1 ? a.projs : std::vector<int>{x.projMode};
    for (int mode : modes) {
        ExportOptions y = x;
        y.projMode = mode;
        fs::path file = out;
        if (modes.size() > 1) file.replace_extension(), file += fs::u8path(std::string("_") + projName(mode) + ".tif");
        ExportProgress prog;
        const int work = exportWork(one, mosaic.get(), y);
        const auto t0 = std::chrono::steady_clock::now();
        if (!exportTiff(one, mosaic.get(), y, file, cancel, prog, err)) return o << err << "\n", 1;
        o << (modes.size() > 1 ? u8(file.filename()) + ": " : "") << "applied: " << y.describe(r) << "\n"
          << fmt("%d pages in %.1f s (work %d / %d)", prog.pages.load(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                 prog.pages.load() + prog.read.load(), work)
          << "\n";
        if (prog.missing) o << fmt("%d frames written as zeros (filled blocks), listed in %s_missing.csv\n", prog.missing, u8(file.stem()).c_str());
    }
    return 0;
}

int alignCheck(const fs::path& path, const fs::path& refPath, const fs::path& out) {
    std::ofstream o(fs::path(out.wstring() + L".txt"));
    std::vector<Entry> list;
    int pick = 0;
    std::string err;
    if (!openRecording(path, list, pick, err)) return o << err << "\n", 1;
    const Entry& e = list[size_t(pick)];
    if (e.mosaic) return o << "a tiling: time series and single images only\n", 1;
    Recording rec;
    if (!openEntry(rec, e, err)) return o << err << "\n", 1;
    std::shared_ptr<MotionTable> m;
    {
        const fs::path f = motionCacheFile(rec,e.name);
        std::error_code ec;
        auto t = std::make_shared<MotionTable>();
        if (fs::exists(f, ec) && t->load(f, err) && t->T == rec.T && t->Z == rec.Z) m = t;
        err.clear();
    }
    if(m&&!m->scanFingerprint.empty())return o<<"Reference alignment of raw frames cannot use a scan-coordinate motion table\n",1;
    AlignTable t;
    std::vector<std::vector<std::vector<double>>> mine, theirs;
    std::string note;
    const auto t0 = std::chrono::steady_clock::now();
    if (!alignToReference(rec, m.get(), refPath, t, mine, theirs, note, err, nullptr, nullptr)) return o << err << "\n", 1;
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!t.save(fs::path(out.wstring() + L"_align.json"), err)) o << err << "\n";
    o << e.label << " -> " << u8(refPath) << (m ? " (this day motion-corrected)" : "") << "; summary images:";
    for (const std::string& s : t.types) o << " " << s;
    o << "\n";
    if (!note.empty()) o << "not aligned: " << note << "\n";
    auto corr = [](const std::vector<double>& a, const std::vector<float>& b) {
        double sa = 0, sb = 0, ab = 0, aa = 0, bb = 0;
        int n = 0;
        for (size_t i = 0; i < a.size(); ++i)
            if (neo2p::core::finiteBits(a[i]) && neo2p::core::finiteBits(b[i])) sa += a[i], sb += b[i], ++n;
        sa /= std::max(1, n), sb /= std::max(1, n);
        for (size_t i = 0; i < a.size(); ++i)
            if (neo2p::core::finiteBits(a[i]) && neo2p::core::finiteBits(b[i]))
                ab += (a[i] - sa) * (b[i] - sb), aa += (a[i] - sa) * (a[i] - sa), bb += (b[i] - sb) * (b[i] - sb);
        return ab / std::sqrt(aa * bb);
    };
    PlainTiffWriter w;
    PlainTiffWriter::Layout l;
    l.width = rec.W, l.height = rec.H, l.channels = 3, l.slices = int(t.planes.size()), l.frames = 1;
    const bool tif = w.open(fs::path(out.wstring() + L".tif"), l, err);
    if (!tif) o << "TIFF: " << err << "\n";
    std::vector<uint16_t> page(size_t(rec.W) * rec.H);
    auto put = [&](const std::vector<float>& v, int c, int z) {
        std::vector<float> s;
        for (float x : v)
            if (neo2p::core::finiteBits(x)) s.push_back(x);
        std::sort(s.begin(), s.end());
        const float lo = s.empty() ? 0.f : s[size_t(0.001 * double(s.size() - 1))], hi = s.empty() ? 1.f : s[size_t(0.999 * double(s.size() - 1))];
        for (size_t i = 0; i < page.size(); ++i)
            page[i] = !neo2p::core::finiteBits(v[i]) ? 0 : uint16_t(std::clamp((v[i] - lo) / std::max(1e-6f, hi - lo) * 60000.f, 0.f, 65535.f));
        if (tif) w.writePage(w.pageIndex(c, z, 0), page.data(), err);
    };
    for (size_t k = 0; k < t.planes.size(); ++k) {
        const PlaneAlign& pa = t.planes[k];
        const dayalign::Result& r = pa.r;
        const std::vector<double>& ref = theirs[size_t(pa.plane)][0];
        const std::vector<float> src(mine[size_t(pa.plane)][0].begin(), mine[size_t(pa.plane)][0].end());
        std::vector<float> al(src.size());
        dayalign::applyMap(pa.map, src.data(), std::nanf(""), al.data());
        int kept = 0;
        double most = 0;
        for (size_t b = 0; b < r.ok.size(); ++b) kept += r.ok[b], most = std::max(most, std::hypot(double(r.dx[b]), double(r.dy[b])));
        const auto c = r.centreShift();
        const auto sc = r.scale();
        o << fmt("path %d: rotation %.3f deg, scale %.4f x %.4f, centre moved %.2f, %.2f px (%d blocks fitted); blocks of %d px, %d x %d, "
                 "%d measured, up to %.2f px, %s; the means' correlation %.3f -> %.3f (rotation and shift %.3f, affine %.3f)\n",
                 pa.plane, r.rotationDeg(), sc[0], sc[1], c[0], c[1], r.fitted, r.block, r.gx, r.gy, kept, most, r.used ? "used" : "not used",
                 corr(ref, src), corr(ref, al), r.corr[1], r.corr[2]);
        put(std::vector<float>(ref.begin(), ref.end()), 0, int(k));
        put(src, 1, int(k));
        put(al, 2, int(k));
    }
    if (tif) w.close(l.slices, err);
    o << fmt("%.1f s\n", secs);
    return 0;
}

int roiCheck(const fs::path& path, const fs::path& out, const std::vector<std::array<float, 2>>& points, double um, int plane, int planesByFrame) {
    std::ofstream o(fs::path(out.wstring() + L".txt"));
    std::vector<Entry> list;
    int pick = 0;
    std::string err;
    if (!openRecording(path, list, pick, err)) return o << err << "\n", 1;
    const Entry& e = list[size_t(pick)];
    if (e.mosaic) return o << "a tiling: ROIs are on single recordings only\n", 1;
    Recording r;
    if (!openEntry(r, e, err, planesByFrame)) return o << err << "\n", 1;
    RoiMasks masks;
    for (size_t k = 0; k < points.size(); ++k) {
        Roi roi;
        roi.id = int(k) + 1, roi.plane = std::clamp(plane, 0, r.planes - 1), roi.x = points[k][0], roi.y = points[k][1];
        masks.emplace_back(roi, roiMask(roi, um / 2 / std::max(1e-6, r.cfg.step[1]), um / 2 / std::max(1e-6, r.cfg.step[2]), r.W, r.H));
    }
    const bool alongT = r.T > 1;
    const int N = alongT ? r.T : r.Z, C = std::min(r.adCh, kMaxChannels);
    std::atomic<bool> cancel{false};
    std::map<int, RoiTrace> traces;
    const auto t0 = std::chrono::steady_clock::now();
    roiTraces(r, alongT, 0, masks, nullptr, nullptr, cancel, nullptr, traces);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const std::vector<double> times = alongT ? frameTimes(r, r.firstFile().parent_path() / fs::u8path(e.name + "_Timestamp.csv")) : std::vector<double>();
    const double dz = r.cfg.step[3];
    std::ofstream csv(fs::path(out.wstring() + L".csv"));
    csv << (alongT ? (times.empty() ? "frame" : "t_s") : (dz > 0 ? "z_um" : "step"));
    for (const auto& [roi, idx] : masks)
        for (int c = 0; c < C; ++c) csv << fmt(",roi%d_ch%d", roi.id, (c < int(r.chNo.size()) ? r.chNo[size_t(c)] : c + 1) - 1);  // ch0, ch1
    csv << "\n";
    for (int k = 0; k < N; ++k) {
        csv << fmt("%.6f", alongT ? (times.empty() ? k : times[size_t(k)]) : (dz > 0 ? k * dz : k));
        for (const auto& [roi, idx] : masks)
            for (int c = 0; c < C; ++c) {
                const auto& v = traces[roi.id].v[c];
                csv << fmt(",%.3f", k < int(v.size()) ? double(v[size_t(k)]) : std::nan(""));
            }
        csv << "\n";
    }
    o << fmt("%s: %d x %d px, %d channels, %d planes, T %d, Z %d; along %s, %d %s in %.2f s; axis %s\n", u8(r.firstFile()).c_str(), r.W, r.H, C,
             r.planes, r.T, r.Z, alongT ? "time" : "Z", N, alongT ? "frames" : "steps", secs,
             alongT ? (times.empty() ? "frames (no Timestamp.csv, no record length)" : "seconds") : "Z");
    for (const auto& [roi, idx] : masks)
        for (int c = 0; c < C; ++c) {
            const auto& v = traces[roi.id].v[c];
            double lo = 1e30, hi = -1e30, s = 0;
            int n = 0;
            for (float x : v)
                if (neo2p::core::finiteBits(x)) lo = std::min(lo, double(x)), hi = std::max(hi, double(x)), s += x, ++n;
            o << fmt("ROI %d (plane %d, x %.1f, y %.1f, %zu px) ch%d: %d values, mean %.1f, %.1f .. %.1f\n", roi.id, roi.plane, roi.x, roi.y,
                     idx.size(), (c < int(r.chNo.size()) ? r.chNo[size_t(c)] : c + 1) - 1, n, n ? s / n : 0.0, n ? lo : 0.0, n ? hi : 0.0);
        }
    return 0;
}

namespace {

bool parseDetector(const std::wstring& name, bool fullRun, DetectMethod& method) {
    if (name == L"neosoma-cnn") method = DetectMethod::NeoSomaCnn;
    else if (name == L"neosoma-residual-cnn") method = DetectMethod::NeoSomaResidualCnn;
    else if (name == L"neosoma" || name == L"soma") method = DetectMethod::NeoSoma;
    else if (name == L"suite2p") method = DetectMethod::Suite2p;
    else if (fullRun && name == L"lccd") method = DetectMethod::Lccd;
    else if (fullRun && name == L"hybrid") method = DetectMethod::Hybrid, std::cerr << neo2p::hybridRetired << "\n";
    else if (name == L"cellpose-sam") method = DetectMethod::CellposeSam;
    else if (name == L"max-cellpose-sam") method = DetectMethod::MaxCellposeSam;
    else if (name == L"suite2p-cellpose-sam") method = DetectMethod::Suite2pCellposeSam;
    else return false;
    return true;
}

// --cellpose-image, --cellpose-model, --cellpose-download of --run and --detect, which name them (the Python
// package's test reads the options there). given: one of them was.
bool cellposeOption(const std::wstring& a, const std::wstring& v, DetectOptions& d, bool& ok, bool& given) {
    if (a == L"--cellpose-image") ok = neo2p::parseCellposeImage(fs::path(v).u8string(), d.cellposeImage);
    else if (a == L"--cellpose-model") {
        ok = !v.empty();
        if (ok) d.cellposeModel = normalizedLogicalPath(v).u8string();
    } else if (a == L"--cellpose-download") {
        ok = v == L"yes" || v == L"no";
        d.cellposeDownload = v == L"yes";
    } else return false;
    given = true;
    return true;
}

// The model of a detection with Cellpose-SAM, before anything is read: the local file, the downloaded one, or the
// download (told on stderr, with its progress).
bool prepareCellpose(DetectOptions& d, std::string& err) {
    int shown = -1;
    return neo2p::cellpose::prepare(d, d.cellposeDownload, err, [&](std::uint64_t done, std::uint64_t total) {
        const int tenth = total ? int(done * 10 / total) : 0;
        if (tenth != shown) shown = tenth, std::cerr << "  " << done / 1000000 << " / " << total / 1000000 << " MB" << std::endl;
    }, nullptr, [](const std::string& text) { std::cerr << text << std::endl; });
}

bool fixedByCnn(const std::wstring& arg) {
    return arg == L"--soma-threshold" || arg == L"--soma-tau-bins" || arg == L"--lccd-threshold" ||
           arg == L"--threshold" || arg == L"--high-pass" || arg == L"--spatial-scale" || arg == L"--connected";
}

bool isInput(const fs::path& file, const fs::path& input) {
    std::error_code ec;
    return !input.empty() && fs::equivalent(neo2p::ioPath(file), neo2p::ioPath(input), ec) && !ec;
}

// An earlier bad option can stop normal parsing before it reaches the model.
// Protect it even when opening the log to report that error. A second path
// would also hide the first one from the subsequent output checks.
const char* weightsArgumentError(const fs::path& log, int argc, wchar_t** argv, int first) {
    bool seen = false;
    for (int i = first; i + 1 < argc; ++i) {
        if (std::wcscmp(argv[i], L"--cnn-weights") != 0) continue;
        if (isInput(log, argv[i + 1])) return "run.txt would overwrite CNN weights";
        if (seen) return "Specify --cnn-weights only once";
        seen = true;
    }
    return nullptr;
}

// What the chosen Max model does not take, before any file is opened.
const char* maxModelError(const neo2p::DetectOptions& d) {
    if (d.cnnModel == neo2p::CnnModel::Max10N && !d.cnnWeights.empty())
        return "--max-model max-1.0n uses its built-in weights: --cnn-weights is for max-1.0 and max-1.1ribo-beta";
    if (d.cnnModel == neo2p::CnnModel::Max11RiboBeta && d.cnnMatchDiameter)
        return "--max-model max-1.1ribo-beta chooses its own magnification: --cnn-match-diameter does not apply";
    return nullptr;
}

bool parseWeightsDigest(const std::wstring& text, std::string& digest) {
    if (text.size() != 64) return false;
    digest.clear();
    for (wchar_t c : text) {
        if (c >= L'A' && c <= L'F') c += L'a' - L'A';
        if (!(c >= L'a' && c <= L'f') && !(c >= L'0' && c <= L'9')) return false;
        digest.push_back(char(c));
    }
    return true;
}

// --run's --progress, for a program that drives neo2p (the Python package): the stage and its count as lines on stderr,
//
//   @neo2p-progress {"done":120,"stage":"Motion correction","total":400}
//
// when a stage begins and, while its count moves, five times a second (total 0: not known; the stages and counts are
// RunOptions::stage's, as the window shows them).
struct ProgressLines {
    std::mutex mu;
    std::string stage;
    int total = 0, last = -1;
    std::atomic<int> done{0};
    std::condition_variable wake;  // the ticker's wait, ended at once when the command is done (--frames: a short read)
    bool stop = false;             // mu held
    std::thread ticker;

    void print(int n) {  // mu held
        const nlohmann::json line = {{"stage", stage}, {"done", n}, {"total", total}};
        std::fputs(("@neo2p-progress " + line.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n").c_str(), stderr);
        std::fflush(stderr);
        last = n;
    }
    void begin(const std::string& s, int n, int initial) {
        std::lock_guard<std::mutex> lk(mu);
        stage = s, total = n, done = initial;
        print(initial);
    }
    // The lines while the count moves; none once `cancel` is set (the reader may have stopped reading).
    void start(const std::atomic<bool>& cancel) {
        ticker = std::thread([this, &cancel] {
            std::unique_lock<std::mutex> lk(mu);
            while (!wake.wait_for(lk, std::chrono::milliseconds(200), [this] { return stop; })) {
                const int n = done;
                if (n != last && !stage.empty() && !cancel) print(n);
            }
        });
    }
    ~ProgressLines() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        wake.notify_all();
        if (ticker.joinable()) ticker.join();
    }
};

// With --progress: the line "cancel" on stdin sets `cancel`, and the run stops as the window's Cancel stops it. Read
// with the system's own calls: a thread waiting in stdio holds the stream's lock, which exit() waits for. The thread is
// left to itself (it ends with stdin, or the process), so `cancel` must outlive the caller.
void cancelOnInput(std::atomic<bool>& cancel) {
    std::thread([&cancel] {
        std::string line;
        for (;;) {
            char c = 0;
#ifdef _WIN32
            DWORD n = 0;
            if (!ReadFile(GetStdHandle(STD_INPUT_HANDLE), &c, 1, &n, nullptr) || n != 1) return;
#else
            if (::read(0, &c, 1) != 1) return;
#endif
            if (c == '\n') {
                if (line == "cancel") { cancel = true; return; }
                line.clear();
            } else if (c != '\r' && line.size() < 16) {
                line += c;
            }
        }
    }).detach();
}

}  // namespace

int runCheck(const fs::path& path, const fs::path& output, int argc, wchar_t** argv, int first) {
    const auto outDir=neo2p::ioPath(output,48);
    if (const auto* why = weightsArgumentError(outDir / L"run.txt", argc, argv, first))
        return std::cerr << why << "\n", 1;
    std::string safeReason;
    if(!neo2p::checkRunFile(outDir/L"run.txt",safeReason)){std::cerr<<safeReason<<"\n";return 1;}
    std::error_code ec;
    fs::create_directories(outDir, ec);
    std::ofstream o(outDir / L"run.txt");
    if(ec||!o){std::cerr<<"Cannot create run output directory or run.txt: "<<output.u8string()<<" ("<<ec.message()<<")\n";return 1;}
    // Keep run.txt byte-for-byte compatible; report the same reason to the caller.
    const auto fail = [&](const std::string& reason) {
        o << reason << "\n";
        std::cerr << reason << "\n";
        return 1;
    };
    neo2p::RunOptions ro;
    bool maxGiven = false;  // --mc-max-rigid / --mc-max-block
    bool methodGiven=false,filterGiven=false,scanGiven=false,scopeGiven=false,presetGiven=false;
    fs::path preprocessFile;
    neo2p::preprocess::DeepCadSettings deepcad;bool deepcadGiven=false,deepcadCheckpointGiven=false,deepcadBestFile=false;
    bool explicitPreprocess=false,motionGiven=false;
    std::string err;
    int planesByFrame = 0;  // --planes-by-frame: openEntry's
    std::vector<fs::path> joins;  // a session: the recordings after PATH (--join), or a folder's (--depth)
    int depth = 1;
    bool cnnDeviceGiven = false, cnnWandGiven = false, somaWandGiven = false, scalesGiven = false, cnnMatchGiven = false, cellposeGiven = false;
    bool maxModelGiven = false;
    std::wstring fixedOption;
    bool polarityGiven = false;  // --soma-polarity / --soma-dark-cores (the default is Both, not Auto)
    bool driven = false;  // --progress: progress lines on stderr, "cancel" on stdin (ProgressLines, cancelOnInput)
    for (int i = first; i < argc; ++i) {
        const std::wstring a = argv[i], v = i + 1 < argc ? argv[i + 1] : L"";
        if (fixedByCnn(a)) fixedOption = a;
        explicitPreprocess|=a==L"--scan"||a==L"--scan-file"||a==L"--scan-kernel"||a==L"--scan-bidirectional"||
            a==L"--scan-forward"||a==L"--scan-fill"||a==L"--scan-frames"||a==L"--first-scan-ordinal"||
            a==L"--denoise"||a==L"--denoise-method"||a==L"--denoise-scope"||a==L"--filter-scope"||
            a==L"--xy-gaussian"||a==L"--xy-median"||a==L"--spatial-gauss"||a==L"--spatial-median"||
            a==L"--time-gaussian"||a==L"--time-gauss"||a==L"--time-mean"||a==L"--time-median"||a==L"--motion-file";
        if(a==L"--mc"){if(motionGiven)return fail("Repeated --mc option; specify one motion source");motionGiven=true;}
        auto number = [&](double lo, double hi, double& d) {
            wchar_t* end = nullptr;
            d = std::wcstod(v.c_str(), &end);
            return !v.empty() && *end == 0 && d >= lo && d <= hi;
        };
        double d = 0;
        bool ok = true, flag = false;
        if (a == L"--soma-multiscale" || a == L"--no-soma-multiscale") {
            ro.detect.somaMultiScale = a == L"--soma-multiscale";
            scalesGiven = flag = true;
        } else if (a == L"--soma-wand" || a == L"--no-soma-wand") {
            ro.detect.somaWand = a == L"--soma-wand";
            somaWandGiven = flag = true;
        } else if (a == L"--soma-wand-grow") {
            ro.detect.somaWandGrow = flag = true;
        } else if (a == L"--cnn-wand" || a == L"--no-cnn-wand") {
            ro.detect.cnnWand = a == L"--cnn-wand";
            cnnWandGiven = flag = true;
        } else if (a == L"--cnn-match-diameter" || a == L"--no-cnn-match-diameter") {
            ro.detect.cnnMatchDiameter = a == L"--cnn-match-diameter";
            cnnMatchGiven = flag = true;
        } else if (a == L"--keep-binned") ro.keepBinned = true, flag = true;
        else if (a == L"--progress") driven = true, flag = true;
        else if (a == L"--mc-block-um") ro.mc.blockUm = true, flag = true;  // the blocks about square on the sample (as --export)
        else if (a == L"--movie") ro.movie = true, flag = true;
        else if (a == L"--data-bin") ro.dataBin = true, flag = true;  // the earlier viewer's --bin (neo2p's --bin N: the bin)
        else if (a == L"--join") ok = !v.empty(), joins.push_back(fs::path(v));  // another recording after the ones before
        else if (a == L"--depth") ok = number(1, 64, d) && d == std::floor(d), depth = int(d);  // PATH a folder: its recordings this far down
        else if (a == L"--no-cells") ro.cells = false, flag = true;
        else if (a == L"--soma-dark-cores") ro.detect.somaPolarity = neo2p::SomaPolarity::Both, polarityGiven = true, flag = true;
        else if (a == L"--denoise") ro.denoise = true, flag = true;
        else if (a == L"--no-denoise") ro.denoise = false, flag = true;
        else if(a==L"--extract-raw") {
            ro.extract.rawMode=neo2p::RawExtractMode::Adjoint;flag=true;
            if(v==L"nearest"||v==L"adjoint"||v==L"none"){
                ro.extract.rawMode=v==L"nearest"?neo2p::RawExtractMode::Nearest:v==L"none"?neo2p::RawExtractMode::None:neo2p::RawExtractMode::Adjoint;flag=false;
            }
        }
        else if (a == L"--scan") {
            scanGiven=true;ok=v==L"none"||v==L"auto"||v==L"file";
            ro.preprocessing.scan=v==L"auto"?neo2p::preprocess::ScanMode::Auto:
                v==L"file"?neo2p::preprocess::ScanMode::File:neo2p::preprocess::ScanMode::None;
        } else if(a==L"--scan-file") {
            ok=!v.empty();ro.preprocessing.scanFile=v;
        } else if(a==L"--scan-kernel") {
            ok=v==L"short"||v==L"long";
            ro.preprocessing.scanKernel=v==L"long"?neo2p::scan::PhaseKernel::Long:neo2p::scan::PhaseKernel::Short;
        } else if(a==L"--scan-bidirectional") {
            flag=true;
            if(v==L"no"||v==L"off"){ro.preprocessing.manualScan.explicitUnidirectional=true;flag=false;}
            else {ro.preprocessing.manualScan.bidirectional=true;
                if(v==L"auto"){ro.preprocessing.manualScan.detectBidirectional=true;flag=false;}}
        } else if(a==L"--scan-forward") {
            ok=v==L"even"||v==L"odd";ro.preprocessing.manualScan.forwardParity=v==L"odd"?1:0;
        } else if(a==L"--scan-fill") {
            if(v==L"auto")ro.preprocessing.manualScan.estimateFill=true;
            else {ok=number(0,1,d);ro.preprocessing.manualScan.fillTime=d;}
        } else if(a==L"--motion-file") {
            ok=!v.empty();ro.preprocessing.motionFile=v;
        } else if(a==L"--align-file") {
            ok=!v.empty();ro.preprocessing.alignFile=v;
        } else if(a==L"--align-ref") {
            ok=!v.empty();ro.preprocessing.alignReference=v;
        } else if(a==L"--scan-frames") {
            ok=number(12,1000000,d)&&d==std::floor(d);ro.preprocessing.scanFrames=int(d);
        } else if(a==L"--first-scan-ordinal") {
            ok=number(0,INT32_MAX,d)&&d==std::floor(d);ro.preprocessing.firstOrdinal=int(d);
        } else if(a==L"--noise-diagnostics") {
            ro.preprocessing.noisePairs=64;flag=true;
            if(number(1,100000,d)&&d==std::floor(d)){ro.preprocessing.noisePairs=int(d);flag=false;}
        } else if(a==L"--noise-pairs") {
            ok=number(1,100000,d)&&d==std::floor(d);ro.preprocessing.noisePairs=int(d);
        } else if(a==L"--preprocess") {
            ok=!presetGiven&&(v==L"recommended"||v==L"none"||v==L"file");
            if(v==L"file"){if(i+2>=argc||!argv[i+2][0])return fail("--preprocess file requires SETTINGS.json");preprocessFile=argv[i+2];++i;}
            presetGiven=true;ro.preprocessing.recommended=v==L"recommended";
        } else if(a==L"--denoise-method") {
            if(v==L"deepcad-rt"&&!neo2p::preprocess::deepCadAvailableInBuild)return fail(neo2p::preprocess::deepCadBuildReason);
            if(methodGiven||filterGiven)return fail("choose --denoise-method or explicit XY/T filters, not both");
            methodGiven=true;
            if(!neo2p::preprocess::setDenoiseMethod(ro.preprocessing.filters,u8(fs::path(v)),err))return fail(err);
        } else if(a.rfind(L"--deepcad-",0)==0) {
            if(!neo2p::preprocess::deepCadAvailableInBuild)return fail(neo2p::preprocess::deepCadBuildReason);
            deepcadGiven=true;
            if(a==L"--deepcad-profile"){ok=v==L"eval"||v==L"official";deepcad.profile=u8(fs::path(v));}
            else if(a==L"--deepcad-device"){ok=v==L"cuda"||v==L"cpu";deepcad.device=u8(fs::path(v));}
            else if(a==L"--deepcad-checkpoint"){ok=v==L"last"||v==L"best";deepcad.checkpoint=u8(fs::path(v));deepcadCheckpointGiven=true;}
            else if(a==L"--deepcad-model"){ok=!v.empty();deepcad.model=v;deepcadBestFile=deepcad.model.filename()=="weights_best.pt";
                if(deepcad.model.filename()=="weights.pt"||deepcadBestFile||deepcad.model.filename()=="meta.json")deepcad.model=fs::absolute(deepcad.model).parent_path();ok=ok&&!deepcad.model.empty();}
            else if(a==L"--deepcad-patch-t"){ok=number(8,512,d)&&d==std::floor(d);deepcad.patchT=int(d);}
            else if(a==L"--deepcad-patch-xy"){ok=number(8,512,d)&&d==std::floor(d);deepcad.patchXY=int(d);}
            else if(a==L"--deepcad-batch-size"){ok=number(1,64,d)&&d==std::floor(d);deepcad.batch=int(d);}
            else if(a==L"--deepcad-epochs"){ok=number(1,100000,d)&&d==std::floor(d);deepcad.epochs=int(d);}
            else if(a==L"--deepcad-steps-per-epoch"){ok=number(1,1000000,d)&&d==std::floor(d);deepcad.steps=int(d);}
            else if(a==L"--deepcad-val-batches"){ok=number(1,100000,d)&&d==std::floor(d);deepcad.valBatches=int(d);}
            else if(a==L"--deepcad-val-frac"){ok=number(.001,.999,d);deepcad.valFraction=d;}
            else if(a==L"--deepcad-lr"){ok=number(1e-12,1,d);deepcad.lr=d;}
            else if(a==L"--deepcad-seed"){ok=number(0,2147482648,d)&&d==std::floor(d);deepcad.seed=int(d);}
            else if(a==L"--deepcad-ram-gb"){ok=number(0,1024,d)&&d>0;deepcad.ramGb=d;}
            else ok=false;
        } else if(a==L"--filter-scope"||a==L"--denoise-scope") {
            ok=!scopeGiven&&neo2p::preprocess::parseFilterScope(fs::path(v).u8string(),ro.preprocessing.filters.scope);
            scopeGiven=true;
        } else if(a==L"--xy-gaussian"||a==L"--spatial-gauss"||a==L"--xy-median"||a==L"--spatial-median") {
            if(methodGiven)return fail("choose --denoise-method or explicit XY/T filters, not both");
            filterGiven=true;
            double x=0,y=0;wchar_t extra=0;
            ok=ro.preprocessing.filters.xy==neo2p::preprocess::FilterKind::None&&std::swscanf(v.c_str(),L"%lf,%lf%c",&x,&y,&extra)==2;
            ro.preprocessing.filters.xy=(a==L"--xy-median"||a==L"--spatial-median")?neo2p::preprocess::FilterKind::Median:neo2p::preprocess::FilterKind::Gaussian;
            ro.preprocessing.filters.x=x;ro.preprocessing.filters.y=y;
        } else if(a==L"--time-gaussian"||a==L"--time-gauss"||a==L"--time-mean"||a==L"--time-median") {
            if(methodGiven)return fail("choose --denoise-method or explicit XY/T filters, not both");
            filterGiven=true;
            ok=ro.preprocessing.filters.time==neo2p::preprocess::FilterKind::None&&number(0,129,d);
            ro.preprocessing.filters.time=a==L"--time-median"?neo2p::preprocess::FilterKind::Median:
                a==L"--time-mean"?neo2p::preprocess::FilterKind::Mean:neo2p::preprocess::FilterKind::Gaussian;
            ro.preprocessing.filters.t=d;
        }
        else if (a == L"--connected") ro.detect.connected = true, flag = true;
        else if (a == L"--auto") ro.autoSettings = true, flag = true;
        else if (a == L"--optimize") ro.optimize = true, flag = true;
        else if (a == L"--paths" || a == L"--planes") {
            std::vector<int>& dst = a == L"--paths" ? ro.paths : ro.planes;
            std::wstringstream ss(v);
            for (std::wstring p; std::getline(ss, p, L',');) {
                wchar_t* end = nullptr;
                const long n = std::wcstol(p.c_str(), &end, 10);
                ok = ok && !p.empty() && *end == 0;
                dst.push_back(int(n));
            }
            ok = ok && !dst.empty();
        } else if (a == L"--mc") {
            ok = v == L"none" || v == L"rigid" || v == L"nonrigid" || v == L"file";
            ro.mcFile.clear();
            ro.motion = v == L"none" ? neo2p::RunOptions::kNone : v == L"file" ? neo2p::RunOptions::kFile : neo2p::RunOptions::kMeasure;
            if (motionFileArg(v)) ro.mcFile = v, ro.motion = neo2p::RunOptions::kFile, ok = true;
            if (v == L"rigid" || v == L"nonrigid") ro.mc.nonrigid = v == L"nonrigid";
        } else if (a == L"--mc-interpolation") {
            ok = interpolationArg(v, ro.interpolation);
        } else if (a == L"--mc-passes") {
            ok = number(1, 8, d) && d == std::floor(d), ro.mc.passes = int(d);
        } else if (a == L"--mc-max-rigid") {  // as --export's (2026-11-09)
            ok = number(1, MotionOptions::kMaxRigidLimit, d) && d == std::floor(d), ro.mc.maxRigid = int(d), maxGiven = true;
        } else if (a == L"--mc-max-block") {
            ok = number(1, MotionOptions::kMaxBlockLimit, d) && d == std::floor(d), ro.mc.maxBlock = int(d), maxGiven = true;
        } else if (a == L"--mc-channel") {
            ok = number(0, kMaxChannels - 1, d) && d == std::floor(d), ro.mc.channel = int(d);
        } else if (a == L"--xbin") {
            ok = number(1, 4, d) && d == std::floor(d), ro.xbin = int(d);
        } else if (a == L"--margins") {  // top, bottom, left, right [px]; auto: from the motion correction
            int m[4] = {};
            ro.marginAuto = v == L"auto";
            ok = ro.marginAuto || (std::swscanf(v.c_str(), L"%d,%d,%d,%d", &m[0], &m[1], &m[2], &m[3]) == 4 && std::min({m[0], m[1], m[2], m[3]}) >= 0);
            for (int k = 0; k < 4; ++k) ro.margin[k] = m[k];
        } else if (a == L"--detect-area") {  // a polygon ROIs are looked for in: x,y,x,y,... as fractions of the image (again: one more)
            std::vector<std::array<double, 2>> polygon;
            ok = parseDetectPolygon(u8(v), polygon);
            if (ok) ro.detectArea.polygons.push_back(std::move(polygon));
        } else if (a == L"--high-pass") {
            ok = number(1, 1e6, d) && d == std::floor(d), ro.detect.highpassTime = int(d);
        } else if (a == L"--min-size") {  // [um]
            ok = number(0, 1e3, d), ro.minDiameterUm = d;
        } else if (a == L"--preset") {  // the RCaMP3 or jGCaMP7f settings: the options before it reset
            ok = v == L"rcamp3" || v == L"jgcamp7f";
            if (ok) v == L"rcamp3" ? neo2p::rcamp3Preset(ro) : neo2p::jgcamp7fPreset(ro);
            fixedOption.clear();
            cnnDeviceGiven = cnnWandGiven = somaWandGiven = scalesGiven = cnnMatchGiven = false;
            ro.detect.somaMultiScale = DetectOptions{}.somaMultiScale;
            ro.detect.somaWand = DetectOptions{}.somaWand;
            ro.detect.cnnWand = DetectOptions{}.cnnWand;
            ro.detect.cnnMatchDiameter = DetectOptions{}.cnnMatchDiameter;
        } else if (a == L"--mc-block") {
            ok = number(8, 1024, d), ro.mc.block = int(d);
        } else if (a == L"--mc-method") {
            ok = v == L"neo2p" || v == L"suite2p", ro.mc.suite2p = v == L"suite2p";
        } else if (a == L"--mc-ref") {
            ok = v == L"first" || v == L"spread", ro.mc.spreadRef = v == L"spread";
        } else if (a == L"--mc-whiten") {
            ok = number(0, 1, d), ro.mc.whiten = d;
        } else if (a == L"--mc-sigma") {
            ok = number(0, 10, d), ro.mc.smoothSigma = d;
        } else if (a == L"--channel") {
            ok = number(-1, kMaxChannels - 1, d) && d == std::floor(d), ro.channel = int(d);
        } else if (a == L"--tau") {
            ok = number(0, 1e4, d), ro.tau = d;
        } else if (a == L"--fs") {
            ok = number(1e-3, 1e6, d), ro.fs = d;
        } else if (a == L"--nbins") {
            ok = number(1, 1e7, d), ro.nbins = int(d);
        } else if (a == L"--bin") {
            ok = number(1, 1e7, d), ro.binSize = int(d);
        } else if (a == L"--threads") {
            ok = number(0, 1024, d), ro.threads = int(d);
        } else if (a == L"--optimize-trials") {
            ok = number(0, 1000, d) && d == std::floor(d), ro.optimizeTrials = int(d);
        } else if (a == L"--optimize-bins") {
            ok = number(0, 1e7, d) && d == std::floor(d) && (d == 0 || d >= 2), ro.optimizeBins = int(d);
        } else if (a == L"--diameter") {
            ok = number(2, 200, d), ro.detect.diameter[0] = ro.detect.diameter[1] = d;
        } else if (a == L"--detector") {
            ok = parseDetector(v, true, ro.detect.method);
        } else if (a == L"--cellpose-image" || a == L"--cellpose-model" || a == L"--cellpose-download") {
            cellposeOption(a, v, ro.detect, ok, cellposeGiven);
        } else if (a == L"--cnn-weights") {
            ok = !v.empty();
            if (ok) ro.detect.cnnWeights = normalizedLogicalPath(v).u8string();
        } else if (a == L"--cnn-weights-sha256") {
            ok = parseWeightsDigest(v, ro.detect.cnnWeightsSha256);
        } else if (a == L"--max-model") {
            ok = neo2p::parseCnnModel(u8(fs::path(v)), ro.detect.cnnModel), maxModelGiven = true;
        } else if (a == L"--cnn-device") {
            ok = parseCnnDevice(u8(fs::path(v)), ro.detect.cnnDevice);
            cnnDeviceGiven = true;
        } else if (a == L"--lccd-threshold") {
            ok = number(0, std::numeric_limits<double>::max(), d) && d > 0;
            ro.detect.lccdThreshold = d;
        } else if (a == L"--soma-polarity") {
            ok = neo2p::parseSomaPolarity(u8(fs::path(v)), ro.detect.somaPolarity), polarityGiven = true;
        } else if (a == L"--soma-threshold") {
            ok = number(0, std::numeric_limits<double>::max(), d) && d > 0;
            ro.detect.somaThreshold = d;
        } else if (a == L"--spatial-scale") {
            ok = number(0, 4, d) && d == std::floor(d), ro.detect.spatialScale = int(d);
        } else if (a == L"--threshold") {
            ok = number(0.01, 100, d), ro.detect.thresholdScaling = d;
        } else if (a == L"--max-iterations") {
            ok = number(1, 1000000, d) && d == std::floor(d); if(ok)ro.detect.maxRois = int(d);
        } else if (a == L"--planes-by-frame") {
            ok = number(1, 8, d) && d == std::floor(d), planesByFrame = int(d);
        } else if (a == L"--classifier") {
            ok = !v.empty(), ro.classifier = u8(fs::path(v));
        } else if (a == L"--rois") {
            ok = !v.empty();
            if (ok && !neo2p::loadRois(v, ro.rois, err)) return fail("--rois: " + err);
        } else {
            ok = false;
        }
        if (!ok) return fail("bad option " + u8(fs::path(a)) + (flag || v.empty() ? "" : " " + u8(fs::path(v))));
        if (!flag) ++i;
    }
    if (scalesGiven && (!neo2p::supportsSomaScales(ro.detect.method) || !ro.rois.empty() || !ro.cells))
        return fail("--soma-multiscale / --no-soma-multiscale requires --detector neosoma or neosoma-cnn without --rois or --no-cells");
    if (somaWandGiven && (ro.detect.method != DetectMethod::NeoSoma || !ro.rois.empty() || !ro.cells))
        return fail("--soma-wand / --no-soma-wand requires --detector neosoma without --rois or --no-cells");
    if (ro.detect.somaWandGrow && (ro.detect.method != DetectMethod::NeoSoma || !ro.detect.somaWand || !ro.rois.empty() || !ro.cells))
        return fail("--soma-wand-grow requires --detector neosoma with Magic wand on and without --rois or --no-cells");
    if (cnnWandGiven && (ro.detect.method != DetectMethod::NeoSomaCnn || !ro.rois.empty() || !ro.cells))
        return fail("--cnn-wand / --no-cnn-wand requires --detector neosoma-cnn without --rois or --no-cells");
    if (cnnMatchGiven && (!usesCnn(ro.detect.method) || !ro.rois.empty() || !ro.cells))
        return fail("--cnn-match-diameter / --no-cnn-match-diameter requires --detector neosoma-cnn or neosoma-residual-cnn without --rois or --no-cells");
    if (ro.detect.cnnMatchDiameter && ro.autoSettings)
        return fail("--cnn-match-diameter needs the diameter given with --diameter, not estimated by --auto");
    if (cnnDeviceGiven && !usesCnn(ro.detect.method))
        return fail("--cnn-device requires --detector neosoma-cnn or neosoma-residual-cnn");
    if (usesMax(ro.detect.method)) {
        if (!ro.cells || !ro.rois.empty())
            return fail(std::string(neo2p::cnnModelName(ro.detect.cnnModel)) + " requires detection without --rois or --no-cells");
        if (!cnnDeviceGiven) ro.detect.cnnDevice = CnnDevice::Cpu;
        if (const char* bad = maxModelError(ro.detect)) return fail(bad);
    } else if (!ro.detect.cnnWeights.empty() || !ro.detect.cnnWeightsSha256.empty() || maxModelGiven)
        return fail("--cnn-weights, --cnn-weights-sha256 and --max-model require --detector neosoma-residual-cnn or max-cellpose-sam");
    if (usesCellpose(ro.detect.method) ? !ro.cells || !ro.rois.empty() : cellposeGiven)
        return fail(usesCellpose(ro.detect.method) ? "Cellpose-SAM requires detection without --rois or --no-cells" :
                    "--cellpose-image, --cellpose-model and --cellpose-download require --detector cellpose-sam, max-cellpose-sam or suite2p-cellpose-sam");
    if (ro.optimize && usesCellpose(ro.detect.method)) return fail(neo2p::cnnOptimizeError(ro.detect.method));
    if ((usesCnn(ro.detect.method) || ro.detect.method == DetectMethod::CellposeSam) && !fixedOption.empty())
        return fail(u8(fs::path(fixedOption)) + " does not apply to " +
                    (ro.detect.method == DetectMethod::NeoSomaCnn ? "neoSoma CNN 1.0 Light" :
                     ro.detect.method == DetectMethod::CellposeSam ? neo2p::cellpose::name : neo2p::cnnModelName(ro.detect.cnnModel)));
    if (polarityGiven && ro.detect.method != neo2p::DetectMethod::NeoSoma)
        return fail("--soma-polarity / --soma-dark-cores requires --detector neosoma");
    if (ro.classifier == neo2p::kCnnClassifier && (!ro.cells || !ro.rois.empty() || ro.detect.method != DetectMethod::NeoSomaCnn))
        return fail("builtin:neosoma-cnn requires --detector neosoma-cnn without --no-cells or --rois");
    if (ro.classifier == neo2p::kSomaClassifier && ro.detect.method != neo2p::DetectMethod::NeoSoma && ro.rois.empty())
        return fail("builtin:neosoma requires --detector neosoma");
    if (ro.optimize && (!ro.cells || !ro.rois.empty()))
        return fail("--optimize requires ROI detection (use without --no-cells or --rois)");
    if (ro.interpolation && ro.motion == neo2p::RunOptions::kNone) return fail("--mc-interpolation requires motion correction");
    if (maxGiven && (ro.motion != neo2p::RunOptions::kMeasure || ro.mc.suite2p))
        return fail("--mc-max-rigid / --mc-max-block only with the motion measured by neo2p's own method (not --mc none|file, --mc-method suite2p)");
    if(presetGiven&&(scanGiven||methodGiven||filterGiven||
       (scopeGiven&&ro.preprocessing.filters.scope!=neo2p::preprocess::FilterScope::Detect)))
        return fail("--preprocess selects scan and denoise settings; do not combine with explicit scan/method/filter or signal scope");
    if(ro.preprocessing.recommended){
        ro.preprocessing.scan=neo2p::preprocess::ScanMode::Auto;
        if(!ro.preprocessing.manualScan.bidirectional&&!ro.preprocessing.manualScan.explicitUnidirectional){
            ro.preprocessing.manualScan.bidirectional=true;ro.preprocessing.manualScan.detectBidirectional=true;
        }
        if(!neo2p::preprocess::setDenoiseMethod(ro.preprocessing.filters,"time-gaussian",err))return fail(err);
    }
    if(ro.preprocessing.manualScan.detectBidirectional&&!scanGiven&&!presetGiven)
        ro.preprocessing.scan=neo2p::preprocess::ScanMode::Auto;
    if(deepcadGiven){
        if(!ro.preprocessing.filters.deepcad.enabled||presetGiven)return fail("--deepcad-* requires --denoise-method deepcad-rt (or settings file alone)");
        if(deepcadBestFile&&!deepcadCheckpointGiven)deepcad.checkpoint="best";
        deepcad.enabled=true;ro.preprocessing.filters.deepcad=deepcad;
    }
    if(ro.preprocessing.filters.active()&&!ro.preprocessing.filters.valid(err))return fail(err);
    if(!neo2p::preprocess::validateDeepCadSelection(ro.preprocessing.filters.deepcad,ro.preprocessing.filters.active(),err))return fail(err);
    if(ro.preprocessing.filters.active()&&ro.denoise)return fail("filters and denoise are mutually exclusive");
    if(!ro.preprocessing.scanFile.empty()&&ro.preprocessing.scan!=neo2p::preprocess::ScanMode::File)return fail("--scan-file requires --scan file");
    if(!ro.mcFile.empty()&&!ro.preprocessing.motionFile.empty()&&ro.mcFile!=ro.preprocessing.motionFile)return fail("Conflicting explicit motion files");
    if(!ro.preprocessing.motionFile.empty()&&ro.motion!=neo2p::RunOptions::kFile)return fail("--motion-file requires --mc file");
    if(!ro.preprocessing.alignFile.empty()&&!ro.preprocessing.alignReference.empty())return fail("--align-file and --align-ref are mutually exclusive");
    if (ro.cells && ro.classifier.empty() && ro.detect.method == neo2p::DetectMethod::NeoSoma && ro.rois.empty())
        ro.classifier = neo2p::kSomaClassifier;  // neoSoma's own classifier by default (v0.9.5)
    // The CNN has already selected its masks. Only apply a second classifier if explicitly requested.
    if (ro.cells && ro.classifier.empty() && (!neo2p::choosesCells(ro.detect.method) || !ro.rois.empty())) {
        wchar_t exe[MAX_PATH] = {};
        GetModuleFileNameW(nullptr, exe, MAX_PATH);
        const fs::path c = neo2p::defaultClassifier(fs::path(exe).parent_path());  // neo2p_classifier.json first
        if (!c.empty()) ro.classifier = u8(c);
    }
    // The recordings: PATH (a recording), or a folder's down to --depth (1) in path order; then those of --join
    std::vector<fs::path> paths;
    if (!neo2p::isRecording(path)) {
        for (const neo2p::Found& f : neo2p::findRecordings(path, depth)) paths.push_back(f.path);
        if (paths.empty()) return fail("no recordings in " + u8(path));
    } else {
        paths.push_back(path);
    }
    paths.insert(paths.end(), joins.begin(), joins.end());
    std::vector<neo2p::Member> session;
    if (!neo2p::openSession(paths, planesByFrame, session, err, false, ro.fs > 0)) return fail(err);
    if(!preprocessFile.empty()){
        if(explicitPreprocess||motionGiven)return fail("--preprocess file cannot be combined with explicit scan/filter/motion settings");
        nlohmann::json identity;neo2p::preprocess::Options saved;
        if(!neo2p::preprocess::readPreviewPreset(preprocessFile,saved,identity,err))return fail(err);
        try{if(identity!=neo2p::preprocess::previewPresetIdentity(session))return fail("Preprocessing settings recording identity differs");}
        catch(const std::exception& e){return fail(e.what());}
        if(!neo2p::preprocess::validateDeepCadSelection(saved.filters.deepcad,saved.filters.active(),err))return fail(err);
        saved.alignFile=ro.preprocessing.alignFile;saved.alignReference=ro.preprocessing.alignReference;saved.noisePairs=ro.preprocessing.noisePairs;
        ro.preprocessing=std::move(saved);ro.motion=ro.preprocessing.sessionPreset&&ro.preprocessing.sessionMotionMeasure?neo2p::RunOptions::kMeasure:ro.preprocessing.motionFile.empty()?neo2p::RunOptions::kNone:neo2p::RunOptions::kFile;
        ro.denoise=false;
    }
    ro.preprocessing.emitScanWarnings=true;
    const std::string label = session.size() == 1 ? session[0].e.label
                                                   : fmt("%zu recordings: %s - %s", session.size(), session.front().name.c_str(), session.back().name.c_str());
    static std::atomic<bool> cancel{false};  // static: cancelOnInput's thread can outlive this call
    ProgressLines lines;
    if (driven) {
        ro.stage = [&lines](const std::string& stage, int total, int initial) { lines.begin(stage, total, initial); };
        lines.start(cancel);
        cancelOnInput(cancel);
    }
    std::vector<neo2p::PlaneOutput> res;
    std::string report;
    if (!neo2p::runPipeline(session, ro, outDir, res, report, err, cancel, &lines.done)) { o << label << "\n" << report; return fail(err); }
    o << label << "\n" << report;
    return 0;
}

namespace {

// --detect / --extract's options
struct CellArgs {
    int Ly = 0, Lx = 0, y0 = 0, x0 = 0;
    neo2p::DetectOptions det;
    fs::path noiseReference;
    bool rawSelectedScale=false;
    neo2p::ExtractOptions ext;
    fs::path valid;
    std::string classifier, bad;
};
CellArgs parseCellArgs(int argc, wchar_t** argv, int first, bool detecting = false) {
    CellArgs c;
    bool cnnDeviceGiven = false, cnnWandGiven = false, somaWandGiven = false, scalesGiven = false, cnnMatchGiven = false, cellposeGiven = false;
    bool maxModelGiven = false;
    std::wstring fixedOption;
    bool polarityGiven = false;  // --soma-polarity / --soma-dark-cores (the default is Both, not Auto)
    for (int i = first; i < argc && c.bad.empty(); ++i) {
        const std::wstring a = argv[i], v = i + 1 < argc ? argv[i + 1] : L"";
        if (fixedByCnn(a)) fixedOption = a;
        double p = 0, q = 0;
        bool ok = !v.empty();
        if (detecting && (a == L"--soma-multiscale" || a == L"--no-soma-multiscale")) {
            c.det.somaMultiScale = a == L"--soma-multiscale";
            scalesGiven = true;
            continue;
        }
        if (detecting && a == L"--cnn-extra-candidates") {
            c.det.cnnExtraCandidates = true;
            continue;
        }
        if (detecting && a == L"--cnn-diagnostics") {
            c.det.cnnDiagnostics = true;
            continue;
        }
        if (detecting && (a == L"--soma-wand" || a == L"--no-soma-wand")) {
            c.det.somaWand = a == L"--soma-wand";
            somaWandGiven = true;
            continue;
        }
        if (detecting && a == L"--soma-wand-grow") {
            c.det.somaWandGrow = true;
            continue;
        }
        if (detecting && (a == L"--cnn-wand" || a == L"--no-cnn-wand")) {
            c.det.cnnWand = a == L"--cnn-wand";
            cnnWandGiven = true;
            continue;
        }
        if (detecting && (a == L"--cnn-match-diameter" || a == L"--no-cnn-match-diameter")) {
            c.det.cnnMatchDiameter = a == L"--cnn-match-diameter";
            cnnMatchGiven = true;
            continue;
        }
        if (detecting && a == L"--soma-dark-cores") {
            c.det.somaPolarity = neo2p::SomaPolarity::Both, polarityGiven = true;
            continue;
        }
        if (a == L"--image" || a == L"--crop") {
            const int minimum = a == L"--image" ? 1 : 0;
            wchar_t trailing;
            ok = ok && std::swscanf(v.c_str(), L"%lf,%lf %lc", &p, &q, &trailing) == 2 &&
                 p >= minimum && p <= INT_MAX && q >= minimum && q <= INT_MAX &&
                 p == std::floor(p) && q == std::floor(q);
            if (ok) {
                (a == L"--image" ? c.Ly : c.y0) = int(p);
                (a == L"--image" ? c.Lx : c.x0) = int(q);
            }
        } else if (a == L"--classifier") {
            c.classifier = fs::path(v).u8string();
        } else if (detecting && a == L"--soma-polarity") {
            ok = neo2p::parseSomaPolarity(fs::path(v).u8string(), c.det.somaPolarity), polarityGiven = true;
        } else if (detecting && a == L"--detector") {
            ok = parseDetector(v, false, c.det.method);
        } else if (detecting && (a == L"--cellpose-image" || a == L"--cellpose-model" || a == L"--cellpose-download")) {
            cellposeOption(a, v, c.det, ok, cellposeGiven);
        } else if (detecting && a == L"--cnn-weights") {
            ok = ok && !v.empty();
            if (ok) c.det.cnnWeights = normalizedLogicalPath(v).u8string();
        } else if (detecting && a == L"--cnn-weights-sha256") {
            ok = parseWeightsDigest(v, c.det.cnnWeightsSha256);
        } else if (detecting && a == L"--max-model") {
            ok = neo2p::parseCnnModel(fs::path(v).u8string(), c.det.cnnModel), maxModelGiven = true;
        } else if (detecting && a == L"--cnn-device") {
            ok = parseCnnDevice(fs::path(v).u8string(), c.det.cnnDevice);
            cnnDeviceGiven = true;
        } else if (a == L"--valid") {
            c.valid = v;
        } else if (a == L"--noise-reference") {
            c.noiseReference = v;
        } else {
            wchar_t* end = nullptr;
            p = std::wcstod(v.c_str(), &end);
            ok = ok && *end == 0;
            if (a == L"--diameter") c.det.diameter[0] = c.det.diameter[1] = p;
            else if (a == L"--threshold") c.det.thresholdScaling = p;
            else if (detecting && a == L"--soma-threshold") c.det.somaThreshold = p, ok = ok && core::finiteBits(p) && p > 0;
            else if (detecting && a == L"--soma-tau-bins") c.det.somaTauBins = p, ok = ok && core::finiteBits(p) && p >= 0;
            else if (a == L"--max-iterations") {ok=ok&&std::isfinite(p)&&p>=1&&p<=1000000&&p==std::floor(p);if(ok)c.det.maxRois=int(p);}
            else if (a == L"--noise-floor") { c.det.rawNoiseFloorRatio = p; ok = ok && std::isfinite(p) && p >= 0 && p <= 1; }
            else if (a == L"--noise-floor-quantile") { c.det.rawNoiseFloorQuantile = p; ok = ok && std::isfinite(p) && p >= 0 && p <= 1; }
            else if (a == L"--noise-diagnostics") { c.det.retainNoiseMaps = p != 0; ok = ok && (p == 0 || p == 1); }
            else if (a == L"--spatial-scale") {
                ok = ok && p >= INT_MIN && p <= INT_MAX && p == std::floor(p);
                if (ok) c.det.spatialScale = int(p);
            }
            else if (a == L"--raw-selected-scale") {ok=ok&&(p==0||p==1);c.rawSelectedScale=p!=0;}
            else if (a == L"--fs") c.ext.fs = p;
            else if (a == L"--tau") c.ext.tau = p;
            else if (a == L"--threads") {
                ok = ok && p >= 0 && p <= 1024 && p == std::floor(p);
                if (ok) c.det.threads = c.ext.threads = int(p);
            }
            else ok = false;
        }
        if (!ok) c.bad = "bad option " + fs::path(a).u8string() + (v.empty() ? "" : " " + fs::path(v).u8string());
        ++i;
    }
    if (c.bad.empty() && scalesGiven && !neo2p::supportsSomaScales(c.det.method))
        c.bad = "--soma-multiscale / --no-soma-multiscale requires --detector neosoma or neosoma-cnn";
    if (c.bad.empty() && c.det.cnnExtraCandidates && c.det.method != DetectMethod::NeoSomaCnn)
        c.bad = "--cnn-extra-candidates requires --detector neosoma-cnn";
    if (c.bad.empty() && detecting && c.classifier == neo2p::kCnnClassifier)
        c.bad = "Use --cnn-extra-candidates for --detect, then --extract with --classifier builtin:neosoma-cnn";
    if (c.bad.empty() && somaWandGiven && c.det.method != DetectMethod::NeoSoma)
        c.bad = "--soma-wand / --no-soma-wand requires --detector neosoma";
    if (c.bad.empty() && c.det.somaWandGrow && (c.det.method != DetectMethod::NeoSoma || !c.det.somaWand))
        c.bad = "--soma-wand-grow requires --detector neosoma with Magic wand on";
    if (c.bad.empty() && cnnWandGiven && c.det.method != DetectMethod::NeoSomaCnn)
        c.bad = "--cnn-wand / --no-cnn-wand requires --detector neosoma-cnn";
    if (c.bad.empty() && cnnMatchGiven && !usesCnn(c.det.method))
        c.bad = "--cnn-match-diameter / --no-cnn-match-diameter requires --detector neosoma-cnn or neosoma-residual-cnn";
    if (c.bad.empty() && cnnDeviceGiven && !usesCnn(c.det.method))
        c.bad = "--cnn-device requires --detector neosoma-cnn or neosoma-residual-cnn";
    if (c.bad.empty() && usesMax(c.det.method)) {
        if (!cnnDeviceGiven) c.det.cnnDevice = CnnDevice::Cpu;
        if (const char* bad = maxModelError(c.det)) c.bad = bad;
    } else if (c.bad.empty() && (!c.det.cnnWeights.empty() || !c.det.cnnWeightsSha256.empty() || c.det.cnnDiagnostics || maxModelGiven))
        c.bad = "--cnn-weights, --cnn-weights-sha256, --cnn-diagnostics and --max-model require --detector neosoma-residual-cnn or max-cellpose-sam";
    if (c.bad.empty() && cellposeGiven && !usesCellpose(c.det.method))
        c.bad = "--cellpose-image, --cellpose-model and --cellpose-download require --detector cellpose-sam, max-cellpose-sam or suite2p-cellpose-sam";
    if (c.bad.empty() && (usesCnn(c.det.method) || c.det.method == DetectMethod::CellposeSam) && !fixedOption.empty())
        c.bad = fs::path(fixedOption).u8string() + " does not apply to " +
                (c.det.method == DetectMethod::NeoSomaCnn ? "neoSoma CNN 1.0 Light" :
                 c.det.method == DetectMethod::CellposeSam ? neo2p::cellpose::name : neo2p::cnnModelName(c.det.cnnModel));
    if (c.bad.empty() && polarityGiven && c.det.method != neo2p::DetectMethod::NeoSoma)
        c.bad = "--soma-polarity / --soma-dark-cores requires --detector neosoma";
    return c;
}

// A file mapped read-only (a registered movie: frames of int16 or float32 one after another from `offset`).
struct MappedMovie {
    HANDLE file = INVALID_HANDLE_VALUE, map = nullptr;
    const uint8_t* data = nullptr;
    uint64_t size = 0, offset = 0;
    bool f32 = false;
    ~MappedMovie() {
        if (data) UnmapViewOfFile(data);
        if (map) CloseHandle(map);
        if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
    }
    bool open(const fs::path& p) {
        file = CreateFileW(neo2p::ioPath(p).wstring().c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
        if (file == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER s;
        if (!GetFileSizeEx(file, &s) || s.QuadPart == 0) return false;
        size = uint64_t(s.QuadPart);
        map = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!map) return false;
        data = static_cast<const uint8_t*>(MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0));
        return data != nullptr;
    }
};

}  // namespace

int detectCheck(const fs::path& binned, const fs::path& givenOut, int argc, wchar_t** argv, int first) {
    const auto outDir=neo2p::ioPath(givenOut,64);
    if (const auto* why = weightsArgumentError(outDir / L"run.txt", argc, argv, first))
        return std::cerr << why << "\n", 1;
    CellArgs c = parseCellArgs(argc, argv, first, true);
    std::string safe;
    std::vector<fs::path> files = {"run.txt", "stat.json", "stat.npy", "detect.json", "noise_self.npy", "noise_used.npy", "noise_raw.npy"};
    if (c.det.cnnDiagnostics) {
        for (auto f : {"features.npy", "smoothed.npy", "centers_by_view.npy", "center_mean.npy", "grid_yx.npy", "regions.npy",
                       "maps.npy", "center.npy"})
            files.emplace_back(f);
    }
    for (const auto& f : files) {
        const auto file = outDir / f;
        if (!neo2p::checkRunFile(file, safe)) return std::cerr << safe << "\n", 1;
        if (isInput(file, binned) || isInput(file, fs::u8path(c.det.cnnWeights)))
            return std::cerr << "Detection output would overwrite an input: " << f.u8string() << "\n", 1;
    }
    std::error_code ec;
    fs::create_directories(outDir, ec);
    std::ofstream o(outDir / L"run.txt");
    if(ec||!o)return std::cerr<<"Cannot create detection output: "<<givenOut.u8string()<<"\n",1;
    if (!c.bad.empty()) return o << c.bad << "\n", std::cerr << c.bad << "\n", 1;
    if (!c.valid.empty()) return o << "--valid is for --extract; detection bins must already exclude missing frames\n", 1;
    std::string err;
    if (usesMax(c.det.method) && !cnn::residual::prepare(c.det, err))
        return o << err << "\n", std::cerr << err << "\n", 1;
    if (usesCellpose(c.det.method) && !prepareCellpose(c.det, err))
        return o << err << "\n", std::cerr << err << "\n", 1;
    std::vector<int64_t> sh;
    std::vector<float> mov;
    if (!neo2p::readNpyAs(binned, "<f4", sh, mov) || sh.size() != 3) return o << "not a float32 nb x Ly x Lx .npy: " << u8(binned) << "\n", 1;
    if (std::any_of(sh.begin(), sh.end(), [](int64_t v) { return v <= 0 || v > INT_MAX; }) ||
        sh[1] * sh[2] > INT_MAX) return o << "invalid detection dimensions\n", 1;
    const int nb = int(sh[0]), Lyc = int(sh[1]), Lxc = int(sh[2]);
    if (int64_t(c.y0) + Lyc > INT_MAX || int64_t(c.x0) + Lxc > INT_MAX)
        return o << "invalid image or crop\n", 1;
    if (!c.Ly) c.Ly = c.y0 + Lyc, c.Lx = c.x0 + Lxc;
    neo2p::DetectOutput d;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> rawNoise;
    neo2p::DetectionScale rawScale;
    const bool rawSelected=c.rawSelectedScale&&c.det.spatialScale==0;
    if(!neo2p::usesSuite2p(c.det.method)&&(!c.noiseReference.empty()||c.det.retainNoiseMaps||c.rawSelectedScale))
        return o<<"raw scale/noise reference diagnostics require Suite2p detection\n",1;
    if(rawSelected&&c.noiseReference.empty())return o<<"--raw-selected-scale requires --noise-reference\n",1;
    if (!c.noiseReference.empty()) {
        std::vector<float> ref;
        std::vector<int64_t> rsh;
        if (!neo2p::readNpyAs(c.noiseReference, "<f4", rsh, ref) || rsh != sh)
            return o << "--noise-reference must be float32 binned movie of identical shape/crop/units\n", 1;
        if(rawSelected){
            auto copy=ref;
            if(!neo2p::estimateDetectionScale(copy,nb,Lyc,Lxc,c.det,rawScale,err))return o<<err<<"\n",1;
            c.det.spatialScale=rawScale.index;
        }
        if (!neo2p::detectionNoiseMap(ref, nb, Lyc, Lxc, c.det, rawNoise, err)) return o << err << "\n", 1;
    } else if (c.det.rawNoiseFloorRatio > 0 || c.det.rawNoiseFloorQuantile >= 0) return o << "noise floor requires --noise-reference\n", 1;
    if (!neo2p::detectWithMethod(mov, nb, Lyc, Lxc, c.y0, c.x0, c.Ly, c.Lx, c.det, d, err, nullptr, nullptr,
                      rawNoise.empty() ? nullptr : &rawNoise)) return o << err << "\n", std::cerr << err << "\n", 1;
    if(rawSelected)neo2p::useDetectionScale(d,rawScale);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!neo2p::writeStatJson(outDir / L"stat.json", d.stat, err) || !neo2p::writeStatNpy(outDir / L"stat.npy", d.stat, err)) return o << err << "\n", 1;
    nlohmann::json j = {{"Vmax", d.Vmax}, {"ihop", d.ihop}, {"Vsplit", d.Vsplit}, {"spatscale_pix", d.spatscalePix}, {"estimated", d.scaleEstimated}, {"found", d.found}, {"scale_votes", d.scaleVotes}};
    j["detection_limit_reached"]=d.limitReached;j["max_iterations"]=c.det.maxRois;
    if(d.limitReached){const auto warning=neo2p::detectionLimitWarning(c.det,d);j["detection_warning"]=warning;o<<warning<<"\n";std::cerr<<warning<<std::endl;}
    if(d.limitReached&&d.nextScore>0)j["detection_next_score"]=d.nextScore,j["detection_score_threshold"]=d.energyThreshold;
    if(rawSelected)j["scale_source"]="raw";
    if (c.det.retainNoiseMaps || !c.noiseReference.empty()) {
        j["activity_threshold"] = d.activityThreshold;
        j["energy_threshold"] = d.energyThreshold;
        j["noise_reference"] = c.noiseReference.empty() ? "self" : c.det.rawNoiseFloorQuantile >= 0 ? "adaptive_raw_floor" : c.det.rawNoiseFloorRatio > 0 ? "raw_floor" : "raw";
        j["raw_noise_floor_ratio"] = d.noiseFloorRatioUsed;
        if (c.det.rawNoiseFloorQuantile >= 0) j["raw_noise_floor_quantile"] = c.det.rawNoiseFloorQuantile;
    }
    if (c.det.retainNoiseMaps) {
        const std::vector<int64_t> shape{Lyc,Lxc};
        if (!neo2p::writeNpy(outDir / L"noise_self.npy", "<f4", shape, d.noiseSelf) ||
            !neo2p::writeNpy(outDir / L"noise_used.npy", "<f4", shape, d.noiseUsed) ||
            (!rawNoise.empty() && !neo2p::writeNpy(outDir / L"noise_raw.npy", "<f4", shape, rawNoise)))
            return o << "cannot write detection noise maps\n", 1;
    }
    if (usesCnn(c.det.method)) {
        addCnnMetadata(j, c.det, d);
        o << cnnReport(d.cnn) << "\n";
        if (!d.cnn.fallback.empty()) std::cerr << cnnReport(d.cnn) << "\n";
    }
    if (usesCellpose(c.det.method)) {
        neo2p::addCellposeMetadata(j, c.det, d);
        j.update({{"Ly", c.Ly}, {"Lx", c.Lx}, {"crop", {c.y0, c.y0 + Lyc, c.x0, c.x0 + Lxc}}, {"nbinned", nb}, {"threads", c.det.threads}});
        o << neo2p::cellposeReport(c.det, d.cellpose) << "\n";
    }
    if (usesMax(c.det.method)) {
        j.update({{"Ly", c.Ly}, {"Lx", c.Lx}, {"crop", {c.y0, c.y0 + Lyc, c.x0, c.x0 + Lxc}},
                  {"nbinned", nb}, {"threads", c.det.threads}});
        if (const auto& diag = d.cnn.max11Diagnostics) {
            // Max 1.1ribo-beta: the 26 summary images and the centre probability, on the grid of the chosen magnification.
            const int gh = diag->grid[0], gw = diag->grid[1];
            if (!writeNpy(outDir / L"maps.npy", "<f4", {cnn::max11::channels, gh, gw}, diag->maps) ||
                !writeNpy(outDir / L"center.npy", "<f4", {gh, gw}, diag->center))
                return o << "cannot write Max diagnostics\n", 1;
        }
        if (const auto& diag = d.cnn.diagnostics) {
            // The network's own grid: another than the crop when the diameter is matched (cnn_match in detect.json).
            const int gh = d.cnn.matched ? d.cnn.match.grid[0] : Lyc, gw = d.cnn.matched ? d.cnn.match.grid[1] : Lxc;
            const int rows = (gh + 1) / 2, cols = (gw + 1) / 2;
            if (!writeNpy(outDir / L"features.npy", "<f4", {32, gh, gw}, diag->features) ||
                !writeNpy(outDir / L"smoothed.npy", "<f4", {32, gh, gw}, diag->smoothed) ||
                !writeNpy(outDir / L"centers_by_view.npy", "<f4", {8, rows, cols}, diag->centersByView) ||
                !writeNpy(outDir / L"center_mean.npy", "<f4", {rows, cols}, diag->centerMean) ||
                !writeNpy(outDir / L"grid_yx.npy", "<i8", {d.cnn.peaks, 2}, diag->grid) ||
                !writeNpy(outDir / L"regions.npy", "<f4", {d.cnn.peaks, 30, 30}, diag->regions))
                return o << "cannot write Max diagnostics\n", 1;
        }
    }
    if (c.det.method == neo2p::DetectMethod::NeoSoma) {
        j.update({{"detector", "neosoma"}, {"soma_threshold", c.det.somaThreshold}, {"soma_tau_bins", c.det.somaTauBins},
                  {"soma_polarity", neo2p::somaPolarityName(c.det.somaPolarity)},
                  {"soma_dark_cores", c.det.somaPolarity == neo2p::SomaPolarity::Both}});
        neo2p::addSomaMetadata(j, c.det, d);
    }
    std::ofstream metadata(outDir / L"detect.json");
    metadata << j.dump() << "\n";
    metadata.close();
    if (!metadata) return o << "cannot write detect.json\n", 1;
    o << fmt("%d bins of %d x %d (at %d, %d of %d x %d): %d ROIs found, %zu after roi_stats, scale %d px%s%s, %.1f s\n", nb, Lyc, Lxc, c.y0, c.x0, c.Ly, c.Lx, d.found,
             d.stat.size(), d.spatscalePix, d.scaleEstimated ? " (estimated)" : "",
             c.det.method == neo2p::DetectMethod::NeoSoma ? (", neoSoma polarity " + neo2p::somaPolarityReport(c.det.somaPolarity, d.somaPolarityUsed)).c_str() : "", secs);
    return 0;
}

int extractCheck(const fs::path& statFile, const fs::path& movie, const fs::path& givenOut, int argc, wchar_t** argv, int first) {
    const auto outDir=neo2p::ioPath(givenOut,64);
    std::string safe;
    for(const auto* f:{L"run.txt",L"F.npy",L"Fneu.npy",L"spks.npy",L"stat.npy",L"stat.json",L"iscell.npy"})
        if(!neo2p::checkRunFile(outDir/f,safe))return std::cerr<<safe<<"\n",1;
    std::error_code ec;
    fs::create_directories(outDir, ec);
    std::ofstream o(outDir / L"run.txt");
    if(ec||!o)return std::cerr<<"Cannot create extraction output: "<<givenOut.u8string()<<"\n",1;
    CellArgs c = parseCellArgs(argc, argv, first);
    if (!c.bad.empty()) return o << c.bad << "\n", 1;
    if (!c.noiseReference.empty() || c.det.rawNoiseFloorRatio > 0 || c.det.rawNoiseFloorQuantile >= 0 || c.det.retainNoiseMaps || c.rawSelectedScale)
        return o << "--noise-reference/--noise-floor/--noise-floor-quantile/--noise-diagnostics/--raw-selected-scale are for --detect only\n", 1;
    std::vector<neo2p::RoiStat> stat;
    std::string err;
    if (!neo2p::readStatJson(statFile, stat, err)) return o << err << "\n", 1;
    MappedMovie mm;
    if (!mm.open(movie)) return o << "cannot read " << u8(movie) << "\n", 1;
    if (movie.extension() == L".npy") {
        std::string d;
        std::vector<int64_t> sh;
        std::vector<char> none;
        // the header only: read it from the mapping
        const uint16_t hl = mm.size > 10 ? *reinterpret_cast<const uint16_t*>(mm.data + 8) : 0;
        const std::string h(reinterpret_cast<const char*>(mm.data + 10), hl);
        mm.offset = 10 + hl;
        mm.f32 = h.find("<f4") != std::string::npos;
        if (!mm.f32 && h.find("<i2") == std::string::npos) return o << "the .npy is not int16 or float32\n", 1;
        int t = 0, y = 0, x = 0;
        const size_t k = h.find("'shape': (");
        if (k == std::string::npos || std::sscanf(h.c_str() + k + 10, "%d, %d, %d", &t, &y, &x) != 3) return o << "the .npy is not T x Ly x Lx\n", 1;
        c.Ly = y, c.Lx = x;
    }
    if (c.Ly <= 0 || c.Lx <= 0) return o << "--image Ly,Lx needed\n", 1;
    const size_t px = size_t(c.Ly) * c.Lx, fb = px * (mm.f32 ? 4 : 2);
    const int T = int((mm.size - mm.offset) / fb);
    std::vector<char> valid;
    if (!c.valid.empty()) {
        std::string dtype; std::vector<int64_t> sh;
        if (!neo2p::readNpy(c.valid, dtype, sh, valid) || sh != std::vector<int64_t>{T} ||
            valid.size() != size_t(T) || (dtype != "|u1" && dtype != "|b1") ||
            std::any_of(valid.begin(), valid.end(), [](char v) { return v != 0 && v != 1; }))
            return o << "--valid needs a uint8/bool vector of T values (0/1)\n", 1;
    }
    for (const neo2p::RoiStat& s : stat)
        for (size_t i = 0; i < s.ypix.size(); ++i)
            if (s.ypix[i] < 0 || s.ypix[i] >= c.Ly || s.xpix[i] < 0 || s.xpix[i] >= c.Lx) return o << "a ROI is outside the image\n", 1;
    auto frame = [&](int t, float* buf) {
        if (!valid.empty() && !valid[size_t(t)]) return false;
        const uint8_t* p = mm.data + mm.offset + uint64_t(t) * fb;
        if (mm.f32) std::memcpy(buf, p, px * 4);
        else
            for (size_t i = 0; i < px; ++i) buf[i] = float(reinterpret_cast<const int16_t*>(p)[i]);
        return true;
    };
    neo2p::CellsOutput co;
    std::string report;
    if (!neo2p::cellsAndSave(stat, c.Ly, c.Lx, T, frame, c.ext, c.classifier, outDir, co, report, err)) return o << err << "\n", 1;
    o << fmt("%s: %d frames of %d x %d, fs %.3f, tau %.3f\n", u8(movie).c_str(), T, c.Ly, c.Lx, c.ext.fs, c.ext.tau) << report;
    return 0;
}

namespace {

// What --info and --frames read: PATH (a recording, or a folder's recordings down to --depth, as --run takes it), then
// those of --join; --planes-by-frame as --run's.
struct ReadArgs {
    int planesByFrame = 0, depth = 1;
    std::vector<fs::path> joins;
};

bool wholeNumber(const std::wstring& v, long lo, long hi, int& out) {
    wchar_t* end = nullptr;
    const long n = std::wcstol(v.c_str(), &end, 10);
    if (v.empty() || *end != 0 || n < lo || n > hi) return false;
    return out = int(n), true;
}

// argv[i] one of ReadArgs' options with a good value: taken (i on its value), true.
bool readArg(int argc, wchar_t** argv, int& i, ReadArgs& a) {
    const std::wstring k = argv[i], v = i + 1 < argc ? argv[i + 1] : L"";
    if (k == L"--join" && !v.empty()) a.joins.push_back(fs::path(v));
    else if (k == L"--planes-by-frame" && wholeNumber(v, 1, 64, a.planesByFrame)) {}
    else if (k == L"--depth" && wholeNumber(v, 1, 64, a.depth)) {}
    else return false;
    return ++i, true;
}

bool readPaths(const fs::path& path, const ReadArgs& a, std::vector<fs::path>& paths, std::string& err) {
    paths.clear();
    if (!neo2p::isRecording(path)) {
        for (const neo2p::Found& f : neo2p::findRecordings(path, a.depth)) paths.push_back(f.path);
        if (paths.empty()) return err = "no recordings in " + u8(path), false;
    } else {
        paths.push_back(path);
    }
    paths.insert(paths.end(), a.joins.begin(), a.joins.end());
    return true;
}

bool openRead(const fs::path& path, const ReadArgs& a, std::vector<neo2p::Member>& session, std::string& err) {
    std::vector<fs::path> paths;
    return readPaths(path, a, paths, err) && neo2p::openToRead(paths, a.planesByFrame, session, err);
}

int badOption(const char* command, const wchar_t* arg) {
    std::cerr << command << ": unknown option, or a value it cannot take: " << u8(fs::path(arg)) << "\n";
    return 1;
}

}  // namespace

int infoCheck(const fs::path& path, int argc, wchar_t** argv, int first) {
    int i = first;
    fs::path out;
    if (i < argc && std::wstring(argv[i]).rfind(L"--", 0) != 0) out = argv[i++];
    ReadArgs a;
    for (; i < argc; ++i)
        if (!readArg(argc, argv, i, a)) return badOption("--info", argv[i]);
    std::vector<neo2p::Member> session;
    std::string err;
    if (!openRead(path, a, session, err)) return std::cerr << err << "\n", 1;
    const std::string text = neo2p::recordingInfo(session).dump(1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n";
    if (out.empty()) return std::fputs(text.c_str(), stdout), 0;
    std::string safe;
    if (!neo2p::checkRunFile(out, safe)) return std::cerr << safe << "\n", 1;
    std::ofstream o(neo2p::ioPath(out), std::ios::binary);
    o << text;
    o.close();
    if (!o) return std::cerr << "Cannot write: " << u8(out) << "\n", 1;
    return 0;
}

int postCheck(const fs::path& results, int argc, wchar_t** argv, int first) {
    const int n = argc - first;
    if (n < 1 || n > 2) return std::cerr << "--post-run RESULTS [SPEC.json] OUT\n", 1;
    const fs::path spec = n == 2 ? fs::path(argv[first]) : fs::path(), out = argv[argc - 1];
    // The results folder itself, and read only: given another path postHeadless looks for a recording's results, and
    // without readOnly it reads a suite2p project in (files written beside suite2p's).
    std::error_code ec;
    bool planes = false;
    for (int k = 0; k < 64 && !planes; ++k)
        planes = fs::exists(neo2p::ioPath(results / fs::u8path("plane" + std::to_string(k)) / "ops.json"), ec);
    if (!planes) return std::cerr << "no extraction results in " << u8(results) << " (a folder holding plane<k>/ops.json)\n", 1;
    try {
        return s2pview::postHeadless(results, spec, neo2p::ioPath(out, 48), true);
    } catch (const std::exception& e) {
        return std::cerr << "--post-run: " << e.what() << "\n", 1;
    }
}

int framesCheck(const fs::path& path, const fs::path& out, int argc, wchar_t** argv, int first) {
    ReadArgs a;
    neo2p::FrameSlice s;
    fs::path validOut, from;  // --from OUTDIR: a finished run's frames (writeResultFrames)
    bool driven = false;  // --progress, as --run's
    bool zGiven = false;
    for (int i = first; i < argc; ++i) {
        const std::wstring k = argv[i], v = i + 1 < argc ? argv[i + 1] : L"";
        if (k == L"--progress") driven = true;
        else if (k == L"--plane" && wholeNumber(v, 0, 4096, s.plane)) ++i;
        else if (k == L"--z" && wholeNumber(v, 0, 1 << 24, s.z)) zGiven = true, ++i;
        else if (k == L"--valid" && !v.empty()) validOut = v, ++i;
        else if (k == L"--from" && !v.empty()) from = v, ++i;
        else if (k == L"--t") {  // A:B or A:B:STEP, A and B may be left out (the start, the end)
            std::vector<std::wstring> part(1);
            for (wchar_t c : v)
                if (c == L':') part.emplace_back();
                else part.back() += c;
            const int top = std::numeric_limits<int>::max();
            bool ok = part.size() == 2 || part.size() == 3;
            ok = ok && (part[0].empty() || wholeNumber(part[0], 0, top, s.start));
            ok = ok && (part[1].empty() || wholeNumber(part[1], 0, top, s.stop));
            ok = ok && (part.size() < 3 || wholeNumber(part[2], 1, top, s.step));
            if (!ok) return badOption("--frames", argv[i]);
            ++i;
        } else if (!readArg(argc, argv, i, a)) return badOption("--frames", argv[i]);
    }
    std::vector<neo2p::Member> session;
    std::vector<fs::path> paths;
    std::string err, report;
    if (!from.empty()) {  // the run's own way of opening them: the planes its frames were split into are its, not an option
        if (zGiven || a.planesByFrame > 0) return std::cerr << "--frames --from: --z and --planes-by-frame are not for a run's frames\n", 1;
        if (!readPaths(path, a, paths, err)) return std::cerr << err << "\n", 1;
    } else if (!openRead(path, a, session, err)) {
        return std::cerr << err << "\n", 1;
    }
    static std::atomic<bool> cancel{false};  // static: cancelOnInput's thread can outlive this call
    ProgressLines lines;
    if (driven) {
        int T = from.empty() ? 0 : neo2p::resultFrames(from, s.plane);
        for (const neo2p::Member& m : session) T += m.r->T;
        lines.begin("Frames", neo2p::frameCount(s, T), 0);
        lines.start(cancel);
        cancelOnInput(cancel);
    }
    const bool ok = from.empty() ? neo2p::writeFrames(session, s, out, validOut, report, err, cancel, &lines.done)
                                 : neo2p::writeResultFrames(paths, from, s, out, validOut, report, err, cancel, &lines.done);
    if (!ok) return std::cerr << err << "\n", 1;
    std::fputs(report.c_str(), stdout);
    return 0;
}

int extractRunCheck(const fs::path& statFile, const fs::path& path, const fs::path& givenOut, int argc, wchar_t** argv, int first) {
    // the run's plane and recordings here; what is left is --extract's own
    ReadArgs a;
    fs::path from;
    int plane = 0;
    std::vector<wchar_t*> rest(argv, argv + first);
    for (int i = first; i < argc; ++i) {
        const std::wstring k = argv[i], v = i + 1 < argc ? argv[i + 1] : L"";
        if (k == L"--from" && !v.empty()) from = v, ++i;
        else if (k == L"--plane" && wholeNumber(v, 0, 4096, plane)) ++i;
        else if (!readArg(argc, argv, i, a)) rest.push_back(argv[i]);
    }
    const auto outDir = neo2p::ioPath(givenOut, 64);
    std::error_code ec;
    if (from.empty()) return std::cerr << "--from RUNDIR needed\n", 1;
    // (before anything is written: OUTDIR's run.txt is this command's, the run's plane folder has the run's files)
    for (int k = 0; k < 64; ++k) {
        const fs::path planeDir = neo2p::ioPath(from / fs::u8path(fmt("plane%d", k)), 64);
        if (fs::exists(planeDir, ec) && fs::exists(outDir, ec) && fs::equivalent(outDir, planeDir, ec))
            return std::cerr << "--extract --from: OUTDIR is the run's own plane folder (its files would be written over): " << u8(givenOut) << "\n", 1;
    }
    std::string safe;
    for (const auto* f : {L"run.txt", L"F.npy", L"Fneu.npy", L"spks.npy", L"stat.npy", L"stat.json", L"iscell.npy"})
        if (!neo2p::checkRunFile(outDir / f, safe)) return std::cerr << safe << "\n", 1;
    fs::create_directories(outDir, ec);
    std::ofstream o(outDir / L"run.txt");
    if (ec || !o) return std::cerr << "Cannot create extraction output: " << givenOut.u8string() << "\n", 1;
    CellArgs c = parseCellArgs(int(rest.size()), rest.data(), first);
    if (!c.bad.empty()) return o << c.bad << "\n", 1;
    if (!c.noiseReference.empty() || c.det.rawNoiseFloorRatio > 0 || c.det.rawNoiseFloorQuantile >= 0 || c.det.retainNoiseMaps || c.rawSelectedScale)
        return o << "--noise-reference/--noise-floor/--noise-floor-quantile/--noise-diagnostics/--raw-selected-scale are for --detect only\n", 1;
    if (c.Ly || c.Lx || !c.valid.empty() || a.planesByFrame > 0)
        return o << "--extract --from: --image, --valid and --planes-by-frame are not for a run's frames\n", 1;
    std::vector<neo2p::RoiStat> stat;
    std::string err, how, report;
    if (!neo2p::readStatJson(statFile, stat, err)) return o << err << "\n", 1;
    std::vector<fs::path> paths;
    if (!readPaths(path, a, paths, err)) return o << err << "\n", 1;
    static std::atomic<bool> cancel{false};
    neo2p::ResultSignal sig;
    if (!neo2p::openResultSignal(paths, from, plane, sig, how, err, cancel)) return o << err << "\n", 1;
    for (const neo2p::RoiStat& s : stat)
        for (size_t i = 0; i < s.ypix.size(); ++i)
            if (s.ypix[i] < 0 || s.ypix[i] >= sig.H || s.xpix[i] < 0 || s.xpix[i] >= sig.W) return o << "a ROI is outside the image\n", 1;
    neo2p::CellsOutput co;
    if (!neo2p::cellsAndSave(stat, sig.H, sig.W, sig.T, sig.frame, c.ext, c.classifier, outDir, co, report, err)) return o << err << "\n", 1;
    o << fmt("plane %d of the run in %s: %d frames of %d x %d, fs %.3f, tau %.3f\n", plane, u8(from).c_str(), sig.T, sig.H, sig.W, c.ext.fs,
             c.ext.tau)
      << how << report;
    return 0;
}

int deconvolveCheck(const fs::path& F, const fs::path& Fneu, const fs::path& outDir, int argc, wchar_t** argv, int first) {
    neo2p::ExtractOptions o;
    o.fs = 0, o.tau = 0;  // both to be given
    for (int i = first; i < argc; ++i) {
        const std::wstring k = argv[i], v = i + 1 < argc ? argv[i + 1] : L"";
        wchar_t* end = nullptr;
        const double d = std::wcstod(v.c_str(), &end);
        const bool number = !v.empty() && *end == 0 && std::isfinite(d);
        if (k == L"--fs" && number) o.fs = d;
        else if (k == L"--tau" && number) o.tau = d;
        else if (k == L"--neucoeff" && number) o.neuropilCoefficient = d;
        else if (k == L"--win-baseline" && number) o.winBaseline = d;
        else if (k == L"--sig-baseline" && number) o.sigBaseline = d;
        else if (k == L"--threads" && wholeNumber(v, 0, 4096, o.threads)) {}
        else return badOption("--deconvolve", argv[i]);
        ++i;
    }
    std::string err, report;
    if (!neo2p::deconvolveFiles(F, Fneu, outDir, o, report, err)) return std::cerr << err << "\n", 1;
    std::fputs(report.c_str(), stdout);
    return 0;
}

int corrMapCheck(const fs::path& path, const fs::path& out, int argc, wchar_t** argv, int first) {
    ReadArgs a;
    fs::path from, statFile, infoOut;
    int plane = 0, roi = -1, threads = 0;
    bool driven = false, dataBin = false;
    for (int i = first; i < argc; ++i) {
        const std::wstring k = argv[i], v = i + 1 < argc ? argv[i + 1] : L"";
        if (k == L"--progress") driven = true;
        else if (k == L"--data-bin") dataBin = true;
        else if (k == L"--from" && !v.empty()) from = v, ++i;
        else if (k == L"--plane" && wholeNumber(v, 0, 4096, plane)) ++i;
        else if (k == L"--roi" && wholeNumber(v, 0, std::numeric_limits<int>::max(), roi)) ++i;
        else if (k == L"--stat" && !v.empty()) statFile = v, ++i;
        else if (k == L"--info" && !v.empty()) infoOut = v, ++i;
        else if (k == L"--threads" && wholeNumber(v, 0, 1024, threads)) ++i;
        else if (!readArg(argc, argv, i, a)) return badOption("--corr-map", argv[i]);
    }
    if (from.empty()) return std::cerr << "--from RUNDIR needed\n", 1;
    if (roi < 0) return std::cerr << "--roi I needed\n", 1;
    if (a.planesByFrame > 0) return std::cerr << "--corr-map: --planes-by-frame is not for a run's frames\n", 1;
    std::string err, report;
    std::vector<neo2p::RoiStat> stat;
    if (statFile.empty()) statFile = from / fs::u8path(fmt("plane%d", plane)) / L"stat.json";
    if (!neo2p::readStatJson(statFile, stat, err)) return std::cerr << err << "\n", 1;
    if (roi >= int(stat.size())) return std::cerr << fmt("--roi %d: %s has %zu ROIs\n", roi, u8(statFile).c_str(), stat.size()), 1;
    std::vector<fs::path> paths;
    if (!readPaths(path, a, paths, err)) {
        if (!dataBin) return std::cerr << err << "\n", 1;
        paths = {path};  // (not there: writeCorrelationMap says so, or reads the run's data.bin)
        paths.insert(paths.end(), a.joins.begin(), a.joins.end());
    }
    static std::atomic<bool> cancel{false};  // static: cancelOnInput's thread can outlive this call
    ::s2p::Progress progress;
    ProgressLines lines;
    std::atomic<bool> over{false};
    std::thread stages;
    if (driven) {  // (the stages the map goes through, as lines: opening the recording, reading its frames)
        lines.start(cancel);
        cancelOnInput(cancel);
        stages = std::thread([&] {
            std::string last;
            for (bool more = true; more;) {  // (once more when the map is done: a short one's stage is still said)
                more = !over;
                const auto now = progress.snapshot();
                if (now.stage != last) lines.begin(last = now.stage, now.total, now.done);
                else lines.done = now.done;
                if (more) std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        });
    }
    const bool ok = neo2p::writeCorrelationMap(paths, from, plane, stat[size_t(roi)], dataBin, threads, out, infoOut, report, err, cancel, &progress);
    over = true;
    if (stages.joinable()) stages.join();
    if (!ok) return std::cerr << err << "\n", 1;
    std::fputs(report.c_str(), stdout);
    return 0;
}

int clusterMapCheck(const fs::path& traces, const fs::path& out, int argc, wchar_t** argv, int first) {
    std::string method = "kmeans";
    int clusters = 0;
    for (int i = first; i < argc; ++i) {
        const std::wstring k = argv[i], v = i + 1 < argc ? argv[i + 1] : L"";
        if (k == L"--method" && (v == L"kmeans" || v == L"rastermap")) method = u8(v), ++i;
        else if (k == L"--clusters" && wholeNumber(v, 2, 1000000, clusters)) ++i;
        else return badOption("--cluster-map", argv[i]);
    }
    std::string err, report;
    if (!neo2p::clusterMapFile(traces, out, method, clusters, report, err)) return std::cerr << err << "\n", 1;
    std::fputs(report.c_str(), stdout);
    return 0;
}

bool runCommand(int argc, wchar_t** argv, const RigAxes& rigAxes, int& code) {
    if (argc > 1 && std::wstring(argv[1]) == L"--denoise-test") {
        if (argc < 4) {
            std::fputs("neo2p --denoise-test IN OUTDIR [--method none|wiener|mp-hard|optimal] [--image H,W] [--patch N] [--chunk N] [--overlap N] [--valid mask.npy]\n", stderr);
            code = 2;
        } else code = denoiseTestCheck(argv[2], argv[3], argc, argv, 4);
        return true;
    }
    if (argc > 1 && std::wstring(argv[1]) == L"--scan-estimate") {
        if (argc < 4) {
            std::fputs("neo2p --scan-estimate PATH OUTDIR [--frames N] [--tiff-count N] [--uniform] [--z N] [--first-scan-ordinal N] [--scan-kernel short|long]\n", stderr);
            code = 2;
        } else code = scanEstimateCheck(argv[2], argv[3], argc, argv, 4);
        return true;
    }
    if (argc > 3 && std::wstring(argv[1]) == L"--detect") {
        code = detectCheck(argv[2], argv[3], argc, argv, 4);
        return true;
    }
    if (argc > 4 && std::wstring(argv[1]) == L"--extract") {
        bool ofRun = false;  // --from RUNDIR: a finished run's frames, read from its recording
        for (int i = 5; i < argc; ++i) ofRun = ofRun || std::wstring(argv[i]) == L"--from";
        code = ofRun ? extractRunCheck(argv[2], argv[3], argv[4], argc, argv, 5) : extractCheck(argv[2], argv[3], argv[4], argc, argv, 5);
        return true;
    }
    if (argc > 3 && std::wstring(argv[1]) == L"--run") {
        code = runCheck(argv[2], argv[3], argc, argv, 4);
        return true;
    }
    if (argc > 2 && std::wstring(argv[1]) == L"--info") {
        code = infoCheck(argv[2], argc, argv, 3);
        return true;
    }
    if (argc > 3 && std::wstring(argv[1]) == L"--frames") {
        code = framesCheck(argv[2], argv[3], argc, argv, 4);
        return true;
    }
    if (argc > 4 && std::wstring(argv[1]) == L"--deconvolve") {
        code = deconvolveCheck(argv[2], argv[3], argv[4], argc, argv, 5);
        return true;
    }
    if (argc > 3 && std::wstring(argv[1]) == L"--post-run") {
        code = postCheck(argv[2], argc, argv, 3);
        return true;
    }
    if (argc > 3 && std::wstring(argv[1]) == L"--corr-map") {
        code = corrMapCheck(argv[2], argv[3], argc, argv, 4);
        return true;
    }
    if (argc > 3 && std::wstring(argv[1]) == L"--cluster-map") {
        code = clusterMapCheck(argv[2], argv[3], argc, argv, 4);
        return true;
    }
    if (argc > 3 && std::wstring(argv[1]) == L"--export") {
        code = exportCheck(argv[2], argv[3], parseExportArgs(argc, argv, 4), rigAxes);
        return true;
    }
    if (argc > 4 && std::wstring(argv[1]) == L"--align") {
        code = alignCheck(argv[2], argv[3], argv[4]);
        return true;
    }
    if (argc > 4 && std::wstring(argv[1]) == L"--roi") {
        std::vector<std::array<float, 2>> pts;
        std::wstringstream ss(argv[4]);
        for (std::wstring p; std::getline(ss, p, L';');) {
            float x = 0, y = 0;
            if (std::swscanf(p.c_str(), L"%f,%f", &x, &y) == 2) pts.push_back({x, y});
        }
        double um = 10;
        int plane = 0, planesByFrame = 0;
        for (int i = 5; i + 1 < argc; ++i) {
            if (std::wstring(argv[i]) == L"--um") um = std::wcstod(argv[++i], nullptr);
            else if (std::wstring(argv[i]) == L"--plane") plane = int(std::wcstol(argv[++i], nullptr, 10));
            else if (std::wstring(argv[i]) == L"--planes-by-frame") planesByFrame = int(std::wcstol(argv[++i], nullptr, 10));
        }
        code = roiCheck(argv[2], argv[3], pts, um, plane, planesByFrame);
        return true;
    }
    return false;
}

}  // namespace neo2p::core::vproc
