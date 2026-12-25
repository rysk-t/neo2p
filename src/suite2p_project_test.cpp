// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
//
// A suite2p project opened, edited and given back (suite2p_project.h, pickle_tree.h). Without arguments: a plane folder
// made here as suite2p writes one (numpy's pickles), read, edited and checked. With --real ROOT: a copy of a folder
// suite2p itself wrote is read and edited the same way, for tools/check_suite2p_roundtrip.py to open in suite2p after.

#include "npy.h"
#include "pickle_tree.h"
#include "run_path.h"
#include "s2p_run.h"
#include "s2p_view.h"
#include "stat_io.h"
#include "suite2p_project.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>

namespace fs = std::filesystem;
namespace pk = neo2p::pickle;
namespace sp = neo2p::suite2p;
using nlohmann::json;

namespace {
struct TempFolder {
    fs::path path;
    TempFolder() {
        const fs::path parent = fs::temp_directory_path();
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        for (int i = 0; i < 100; ++i) {
            path = parent / ("neo2p-suite2p-project-test-" + std::to_string(stamp) + "-" + std::to_string(i));
            if (fs::create_directory(path)) return;
        }
        throw std::runtime_error("Cannot create test folder");
    }
    ~TempFolder() {
        std::error_code ec;
        neo2p::removeRunTree(path, ec);
    }
};

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
std::string bytes(const fs::path& file) {
    std::ifstream in(file, std::ios::binary);
    require(bool(in), "Cannot read " + file.u8string());
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}
json readJson(const fs::path& file) {
    std::ifstream in(file, std::ios::binary);
    require(bool(in), "Cannot read " + file.u8string());
    return json::parse(in);
}

const int kH = 32, kW = 32, kT = 40;

// The pixels of a block (h x w from y0, x0).
void block(neo2p::RoiStat& s, int y0, int x0, int h, int w) {
    for (int y = y0; y < y0 + h; ++y)
        for (int x = x0; x < x0 + w; ++x) s.ypix.push_back(y), s.xpix.push_back(x), s.lam.push_back(1.f / float(h * w));
    s.med[0] = y0 + h / 2, s.med[1] = x0 + w / 2;
}
// A ROI as suite2p's stat.npy holds one, with keys neo2p does not know (neuropil_mask, inmerge).
pk::Ref suite2pEntry(const pk::Numpy& np, int y0, int x0, int h, int w, double mark) {
    neo2p::RoiStat s;
    block(s, y0, x0, h, w);
    const int64_t n = int64_t(s.ypix.size());
    const std::vector<int64_t> y(s.ypix.begin(), s.ypix.end()), x(s.xpix.begin(), s.xpix.end());
    pk::Ref d = pk::make(pk::Value::Dict);
    pk::set(*d, "ypix", np.array("i8", {n}, pk::bytesOf(y)));
    pk::set(*d, "xpix", np.array("i8", {n}, pk::bytesOf(x)));
    pk::set(*d, "lam", np.array("f4", {n}, pk::bytesOf(s.lam)));
    pk::set(*d, "med", pk::makeList({pk::makeInt(s.med[0]), pk::makeInt(s.med[1])}));
    pk::set(*d, "footprint", np.scalar("f8", pk::bytesOf(2.0)));
    pk::set(*d, "npix", pk::makeInt(n));
    pk::set(*d, "radius", np.scalar("f8", pk::bytesOf(3.5)));
    pk::set(*d, "npix_norm", np.scalar("f4", pk::bytesOf(1.25f)));
    pk::set(*d, "skew", np.scalar("f4", pk::bytesOf(float(mark))));
    const std::vector<int64_t> mask = {1, 2, 3, int64_t(mark)};
    pk::set(*d, "neuropil_mask", np.array("i8", {4}, pk::bytesOf(mask)));
    pk::set(*d, "inmerge", pk::makeFloat(mark));
    return d;
}

template <class T>
void writeRows(const fs::path& file, const char* descr, int rows, int width, T first) {
    std::vector<T> v(size_t(rows) * width);
    for (int r = 0; r < rows; ++r)
        for (int k = 0; k < width; ++k) v[size_t(r) * width + k] = T(first + T(100 * r) + T(k));
    require(neo2p::writeNpy(file, descr, {int64_t(rows), int64_t(width)}, v), "Cannot write " + file.u8string());
}

// A plane folder as suite2p leaves it: three ROIs, a registered movie, a second channel's tables.
void makePlane(const fs::path& plane, const std::string& module) {
    fs::create_directories(plane);
    pk::Numpy np;
    np.module = module;
    std::string err;
    std::vector<pk::Ref> entries = {suite2pEntry(np, 4, 4, 4, 4, 11), suite2pEntry(np, 12, 10, 5, 4, 22), suite2pEntry(np, 20, 18, 4, 6, 33)};
    require(pk::writeObjectNpy(plane / "stat.npy", {3}, np.objects(entries), err), err);

    pk::Ref ops = pk::make(pk::Value::Dict);
    pk::set(*ops, "Lx", pk::makeInt(kW)), pk::set(*ops, "Ly", pk::makeInt(kH)), pk::set(*ops, "nframes", pk::makeInt(kT));
    pk::set(*ops, "fs", pk::makeFloat(30.0)), pk::set(*ops, "tau", pk::makeFloat(1.5)), pk::set(*ops, "neucoeff", pk::makeFloat(0.6));
    pk::set(*ops, "suite2p_version", pk::makeStr("0.14.4"));
    pk::set(*ops, "yrange", pk::makeList({pk::makeInt(2), pk::makeInt(30)})), pk::set(*ops, "xrange", pk::makeList({pk::makeInt(1), pk::makeInt(31)}));
    pk::set(*ops, "rmin", np.scalar("i2", pk::bytesOf(int16_t(7))));
    std::vector<float> mean(size_t(kH) * kW);
    for (size_t k = 0; k < mean.size(); ++k) mean[k] = float(k);
    pk::set(*ops, "meanImg", np.array("f4", {kH, kW}, pk::bytesOf(mean)));
    std::vector<float> maxProj(28 * 30, 5.f);
    pk::set(*ops, "max_proj", np.array("f4", {28, 30}, pk::bytesOf(maxProj)));
    std::vector<double> vcorr(28 * 30, 0.25);
    pk::set(*ops, "Vcorr", np.array("f8", {28, 30}, pk::bytesOf(vcorr)));
    {  // a value that is not understood (a datetime) is carried as it is
        pk::Ref g = pk::make(pk::Value::Global);
        g->s = "datetime", g->s2 = "datetime";
        pk::Ref when = pk::make(pk::Value::Reduce);
        when->items = {g, pk::makeTuple({pk::makeBytes(std::string("\x07\xea\x0c\x0a\x09\x11\x2c\x04\xc8\xdb", 10))})};
        pk::set(*ops, "date_proc", when);
    }
    pk::Ref root = np.objects({ops});
    root->state->items[1] = pk::makeTuple({});  // (a 0-d array, as np.save(file, dict) writes)
    require(pk::writeObjectNpy(plane / "ops.npy", {}, root, err), err);

    writeRows<float>(plane / "F.npy", "<f4", 3, kT, 1000.f);
    writeRows<float>(plane / "Fneu.npy", "<f4", 3, kT, 500.f);
    writeRows<float>(plane / "spks.npy", "<f4", 3, kT, 0.f);
    writeRows<double>(plane / "iscell.npy", "<f8", 3, 2, 1.0);
    writeRows<double>(plane / "redcell.npy", "<f8", 3, 2, 0.5);
    writeRows<float>(plane / "F_chan2.npy", "<f4", 3, kT, 70.f);
    std::vector<int16_t> movie(size_t(kT) * kH * kW);
    for (int t = 0; t < kT; ++t)
        for (int k = 0; k < kH * kW; ++k) movie[size_t(t) * kH * kW + k] = int16_t(100 + t + (k % 7));
    std::ofstream out(plane / "data.bin", std::ios::binary);
    out.write(reinterpret_cast<const char*>(movie.data()), std::streamsize(movie.size() * 2));
    require(bool(out), "Cannot write data.bin");
}

std::vector<pk::Ref> entriesOf(const fs::path& file) {
    std::vector<int64_t> shape;
    pk::Ref root;
    std::string err;
    require(pk::readObjectNpy(file, shape, root, err), err);
    pk::Array a;
    require(pk::asArray(*root, a) && a.objects && shape.size() == 1 && size_t(shape[0]) == a.objects->size(), "stat.npy is not an array of entries");
    return *a.objects;
}
double inmerge(const pk::Ref& entry) {
    const pk::Ref v = pk::get(*entry, "inmerge");
    double d = -1;
    return v && pk::asNumber(*v, d) ? d : -1;
}
template <class T>
std::vector<T> rows(const fs::path& file, const char* descr, int64_t& n) {
    std::vector<int64_t> shape;
    std::vector<T> v;
    require(neo2p::readNpyAs(file, descr, shape, v) && shape.size() == 2, "Cannot read " + file.u8string());
    n = shape[0];
    return v;
}

void pickleRoundTrip() {
    // Protocol 4 as Python writes it: a frame, MEMOIZE, STACK_GLOBAL, short strings, a memo read back.
    std::string p("\x80\x04\x95\x00\x00\x00\x00\x00\x00\x00\x00", 11);
    const auto s = [&](const std::string& text) { p += '\x8c', p += char(text.size()), p += text, p += '\x94'; };
    p += "}\x94(";
    s("a"), p += "K\x01";
    s("b"), s("numpy"), s("dtype"), p += "\x93\x94";            // memo 5: numpy.dtype
    s("f4"), p += "\x89\x88\x87\x94R\x94";                      // memo 8: dtype('f4', False, True)
    p += "(K\x03", s("<"), p += "NNNJ\xff\xff\xff\xffJ\xff\xff\xff\xffK", p += '\0', p += "t\x94" "b";
    s("c"), p += "h\x08";                                       // the same dtype again
    s("d"), p += "G@\x04", p += std::string(6, '\0');           // 2.5
    s("e"), p += "\x88N\x86\x94";
    p += "u.";
    pk::Ref root;
    std::string err;
    require(pk::load(reinterpret_cast<const uint8_t*>(p.data()), p.size(), root, err), "protocol 4 pickle: " + err);
    require(root->kind == pk::Value::Dict && root->items.size() == 10, "protocol 4 pickle: not the dict");
    const pk::Ref b = pk::get(*root, "b"), c = pk::get(*root, "c"), d = pk::get(*root, "d"), e = pk::get(*root, "e");
    require(b && b == c && b->kind == pk::Value::Reduce && b->state && b->state->items.size() == 8, "a memoized object is not shared or not built");
    require(b->items[0]->s == "numpy" && b->items[0]->s2 == "dtype" && b->state->items[1]->s == "<" && b->state->items[5]->i == -1, "dtype not read");
    require(d && d->kind == pk::Value::Float && d->f == 2.5 && e && e->kind == pk::Value::Tuple && e->items[0]->b && e->items[1]->kind == pk::Value::None,
            "float or tuple not read");
    const std::string again = pk::dump(root);
    pk::Ref second;
    require(pk::load(reinterpret_cast<const uint8_t*>(again.data()), again.size(), second, err), "written pickle not read: " + err);
    require(pk::get(*second, "b") == pk::get(*second, "c") && pk::get(*second, "b")->state, "sharing lost when written");
    require(pk::dump(second) == again, "writing is not stable");
    size_t count = 0;
    for (size_t at = again.find("dtype"); at != std::string::npos; at = again.find("dtype", at + 1)) ++count;
    require(count == 1, "a shared value written twice");

    // numpy's values made here are understood when read back.
    pk::Numpy np;
    const std::vector<float> v = {1.5f, -2.f, 3.f, 4.f, 5.f, 6.f};
    const pk::Ref arr = np.array("f4", {2, 3}, pk::bytesOf(v));
    const std::string a2 = pk::dump(arr);
    pk::Ref back;
    require(pk::load(reinterpret_cast<const uint8_t*>(a2.data()), a2.size(), back, err), err);
    pk::Array a;
    std::vector<double> dv;
    require(pk::asArray(*back, a) && a.code == "f4" && a.shape == std::vector<int64_t>{2, 3} && pk::toDoubles(a, dv) && dv[1] == -2 && dv[5] == 6, "array");
    double one = 0;
    require(pk::asNumber(*np.scalar("i2", pk::bytesOf(int16_t(-7))), one) && one == -7, "scalar");
    // Cut short or an opcode not handled: refused with a reason.
    require(!pk::load(reinterpret_cast<const uint8_t*>(again.data()), again.size() / 2, back, err) && !err.empty(), "a cut pickle read");
    const std::string persistent = "\x80\x04Q.";
    require(!pk::load(reinterpret_cast<const uint8_t*>(persistent.data()), persistent.size(), back, err), "BINPERSID read");
}

void project(const std::string& module) {
    TempFolder tmp;
    const fs::path root = tmp.path / "suite2p", plane = root / "plane0";
    makePlane(plane, module);
    const std::string ops0 = bytes(plane / "ops.npy"), stat0 = bytes(plane / "stat.npy"), iscell0 = bytes(plane / "iscell.npy");
    const std::vector<pk::Ref> entries0 = entriesOf(plane / "stat.npy");
    const std::string e0 = pk::dump(entries0[0]), e1 = pk::dump(entries0[1]), e2 = pk::dump(entries0[2]);

    fs::path found;
    require(sp::findProject(plane / "stat.npy", found) && found == root, "the project of a plane's file");
    require(sp::findProject(plane, found) && found == root && sp::findProject(root, found) && found == root, "the project of its folders");
    require(!sp::findProject(tmp.path, found), "a folder above is not the project");
    {  // the plane named, for the window to show (and edit) that one and no other
        fs::path named = "x";
        require(sp::findProject(root, found, &named) && named.empty(), "the project's folder names no plane");
        require(sp::findProject(plane, found, &named) && named == plane, "a plane folder names itself");
        require(sp::findProject(plane / "stat.npy", found, &named) && named == plane && found == root, "a plane's file names its plane");
    }

    std::string report, err;
    require(sp::refresh(root, report, err), err);
    require(report.find("plane0") != std::string::npos && report.find("3 ROIs") != std::string::npos, "first reading not reported: " + report);
    require(bytes(plane / "ops.npy") == ops0 && bytes(plane / "stat.npy") == stat0, "reading changed suite2p's files");
    json ops = readJson(plane / "ops.json");
    require(sp::imported(ops) && ops["Lx"] == kW && ops["Ly"] == kH && ops["nframes"] == kT && ops["fs"] == 30.0 && ops["tau"] == 1.5, "ops.json");
    require(ops["extract"]["neucoeff"] == 0.6 && ops[sp::kMark]["version"] == "0.14.4" && ops["suite2p_ops"]["rmin"] == 7 &&
                !ops["suite2p_ops"].contains("meanImg") && !ops.contains("filelist"),
            "ops.json's suite2p values");
    const auto opsTime = fs::last_write_time(plane / "ops.json");
    report.clear();
    require(sp::refresh(root, report, err) && report.empty() && fs::last_write_time(plane / "ops.json") == opsTime, "read again without a change");

    s2p::PlaneData p;
    require(s2p::loadPlane(plane, p, err), err);
    require(p.stat.size() == 3 && p.W == kW && p.H == kH && p.T == kT && p.stat[1].ypix.size() == 20 && p.stat[1].med[0] == 14, "plane not read");
    require(p.meanImg[33] == 33.f && p.maxProj.size() == size_t(kH) * kW && std::isnan(p.maxProj[0]) && p.maxProj[size_t(2) * kW + 1] == 5.f &&
                p.vcorr[size_t(29) * kW + 30] == 0.25f && std::isnan(p.vcorr[size_t(30) * kW + 30]),
            "images not at their place");
    require(p.stat[2].skew == 33.f && p.stat[0].radius == 3.5, "ROI statistics not read");

    // A label: iscell.npy alone, suite2p's kept once.
    require(s2p::setCellLabel(p, 1, false, err), err);
    require(bytes(plane / sp::kOriginals / "iscell.npy") == iscell0 && bytes(plane / "iscell.npy") != iscell0, "iscell.npy not kept");
    require(bytes(plane / "stat.npy") == stat0 && bytes(plane / "ops.npy") == ops0, "a label changed stat.npy or ops.npy");

    // A ROI taken out: the others keep suite2p's entries, the second channel's rows follow.
    require(p.stat[0].type.empty(), "type");
    p.stat[2].type = "pyr";
    require(s2p::saveTypes(p, err), err);
    require(s2p::removeRois(p, {0}, err), err);
    std::vector<pk::Ref> now = entriesOf(plane / "stat.npy");
    require(now.size() == 2 && pk::dump(now[0]) == e1 && pk::dump(now[1]) == e2, "entries not kept as suite2p wrote them");
    require(bytes(plane / "ops.npy") == ops0 && bytes(plane / sp::kOriginals / "stat.npy") == stat0, "ops.npy written or stat.npy not kept");
    int64_t n = 0;
    std::vector<double> red = rows<double>(plane / "redcell.npy", "<f8", n);
    require(n == 2 && red[0] == 100.5 && red[2] == 200.5, "redcell.npy does not follow");
    red = rows<double>(plane / "junk" / "redcell.npy", "<f8", n);
    require(n == 1 && red[0] == 0.5, "the junk's redcell.npy");
    std::vector<float> chan2 = rows<float>(plane / "F_chan2.npy", "<f4", n);
    require(n == 2 && chan2[0] == 170.f && chan2[size_t(kT)] == 270.f, "F_chan2.npy does not follow");
    require(pk::dump(entriesOf(plane / "junk" / "stat.npy")[0]) == e0, "the junk's entry is not suite2p's");
    report.clear();
    require(sp::refresh(root, report, err) && report.empty(), "neo2p's own edit taken for suite2p's: " + report + err);
    s2p::PlaneData again;
    require(s2p::loadPlane(plane, again, err) && again.stat.size() == 2 && again.junk.stat.size() == 1 && again.stat[1].type == "pyr", "edit not read back: " + err);

    // Put back: suite2p's entry again, at the end.
    require(s2p::restoreJunk(p, {0}, err), err);
    now = entriesOf(plane / "stat.npy");
    require(now.size() == 3 && pk::dump(now[2]) == e0 && inmerge(now[2]) == 11 && inmerge(now[0]) == 22, "restored entry is not suite2p's");
    red = rows<double>(plane / "redcell.npy", "<f8", n);
    require(n == 3 && red[4] == 0.5 && red[0] == 100.5 && !fs::exists(plane / "junk"), "redcell.npy after the restore");

    // A ROI added from suite2p's registered movie.
    s2p::Source src;
    const s2p::ProjectMovie movie(p);
    require(s2p::projectSource(movie, 0, src, err) && src.W == kW && src.H == kH && src.T == kT && src.fs == p.fs, err);
    neo2p::RoiStat roi;
    block(roi, 26, 3, 3, 3);
    for (float& l : roi.lam) l = 1.f;
    std::atomic<bool> cancel{false};
    require(s2p::addRoi(p, roi, src, 0, err, cancel), err);
    now = entriesOf(plane / "stat.npy");
    require(now.size() == 4 && pk::dump(now[0]) == e1 && inmerge(now[3]) == -1 && !pk::get(*now[3], "neuropil_mask"), "the added entry");
    {
        std::vector<double> y;
        double d = 0;
        const pk::Ref np = pk::get(*now[3], "npix_norm"), skew = pk::get(*now[3], "skew");
        require(pk::asNumbers(*pk::get(*now[3], "ypix"), y) && y.size() == 9 && y[0] == 26, "the added entry's pixels");
        require(np && skew && np->kind == pk::Value::Reduce && pk::asNumber(*np, d) && pk::asNumber(*skew, d), "the added entry's numbers are not numpy's");
        require(pk::get(*now[3], "npix")->kind == pk::Value::Int && pk::get(*now[3], "npix")->i == 9, "npix as the file's");
    }
    std::vector<float> F = rows<float>(plane / "F.npy", "<f4", n);
    require(n == 4, "F.npy rows");
    {
        double want = 0;  // the mean of its nine pixels in frame 5
        for (int k = 0; k < 9; ++k) want += 100 + 5 + ((roi.ypix[size_t(k)] * kW + roi.xpix[size_t(k)]) % 7);
        require(std::abs(F[size_t(3) * kT + 5] - want / 9) < 1e-3, "the added ROI's trace is not data.bin's");
    }
    red = rows<double>(plane / "redcell.npy", "<f8", n);
    chan2 = rows<float>(plane / "F_chan2.npy", "<f4", n);
    require(n == 4 && red[6] == 0 && red[7] == 0 && std::isnan(chan2[size_t(3) * kT]) && chan2[0] == 170.f, "an added ROI's second channel");
    require(bytes(plane / "ops.npy") == ops0 && bytes(plane / sp::kOriginals / "F.npy").size() == 128 + size_t(3) * kT * 4, "originals after the addition");
    require(s2p::redeconvolve(p, 0.7, err), err);
    require(bytes(plane / "ops.npy") == ops0 && readJson(plane / "ops.json")["tau"] == 0.7, "deconvolved again");

    // suite2p writes the plane again (two ROIs): read again, a type kept where the pixels are the same.
    {
        pk::Numpy np;
        np.module = module;
        require(pk::writeObjectNpy(plane / "stat.npy", {2}, np.objects({entries0[2], entries0[0]}), err), err);
        writeRows<float>(plane / "F.npy", "<f4", 2, kT, 1.f), writeRows<float>(plane / "Fneu.npy", "<f4", 2, kT, 2.f);
        writeRows<float>(plane / "spks.npy", "<f4", 2, kT, 0.f), writeRows<double>(plane / "iscell.npy", "<f8", 2, 2, 1.0);
    }
    report.clear();
    require(sp::refresh(root, report, err) && report.find("2 ROIs") != std::string::npos, "suite2p's change not read: " + report + err);
    require(s2p::loadPlane(plane, again, err) && again.stat.size() == 2 && again.stat[0].type == "pyr" && again.stat[1].type.empty() &&
                again.stat[0].med[0] == 22 && readJson(plane / "ops.json")["tau"] == 0.7,
            "after suite2p's change: " + err);

    // A plane of neo2p's own (ops.json without the mark) is never taken for suite2p's.
    const fs::path own = root / "plane1";
    makePlane(own, module);
    { std::ofstream out(own / "ops.json"); out << "{\"Lx\": 32}\n"; }
    report.clear();
    require(sp::refresh(root, report, err) && report.empty() && !fs::exists(own / "stat.json"), "a plane of neo2p's own was read as suite2p's");
}

void playback() {
    // 24 fps on a 60 Hz UI needs to alternate two and three display intervals.
    double last = -1;
    int frame = 19;
    for (int i = 0; i <= 600; ++i) {
        frame = s2pview::advanceMovieFrame(frame, 101, 24., 45. + i / 60., last);
        require(frame == (19 + i * 24 / 60) % 101, "movie drift or incorrect wraparound");
    }
    last = 200.;
    require(s2pview::advanceMovieFrame(95, 100, 30., 200.5, last) == 10, "skip missed display frames");
    require(s2pview::advanceMovieFrame(7, 100, 24., 199., last) == 7 && last == 199., "reset the clock");
    require(s2pview::advanceMovieFrame(0, 1, 120., 201., last) == 0, "single-frame playback");
    require(s2pview::advanceMovieFrame(2, 100, 240., 201.25, last) == 62, "240 fps playback");

    s2pview::MoviePlayback play;
    play.playing = true;
    play.advance(100, 20, 0);
    play.seek(40);
    play.advance(100, 20, 1);
    require(play.playing && play.frame == 40 && !play.accept(19, 1), "seek accepted a late pre-seek frame");
    play.seek(90);
    require(!play.accept(40, 2) && play.accept(90, 3), "consecutive seeks did not wait for the latest frame");
    play.advance(100, 20, 3.04);
    require(play.frame == 90, "seek reused time before the requested frame arrived");
    play.advance(100, 20, 3.55);
    require(play.frame == 1, "playback speed or wraparound changed after seek");
    require(play.accept(0, 3.55) && play.shown() == 0 && play.sliderFrame() == 0, "cursor led the displayed image");
    play.toggle(3.55);
    require(!play.playing && play.frame == 0 && !play.accept(1, 3.56), "pause advanced to a queued frame");
    play.toggle(3.6);
    play.holdSlider(true, 4);
    play.seek(25);
    require(play.accept(25, 4.1), "slider target rejected");
    play.advance(100, 20, 5);
    require(play.frame == 25, "clock ran while dragging");
    play.holdSlider(false, 5);
    play.advance(100, 20, 5.1);
    require(play.playing && play.frame == 27, "slider release did not resume at the original rate");
    play.seek(61);
    play.toggle(5.2);  // manual pause while the seek is in flight
    require(play.accept(61, 6) && !play.playing, "seek overrode a manual pause");
    play.seek(70);
    require(play.accept(70, 7), "paused seek failed");
    play.advance(100, 20, 8);
    require(!play.playing && play.frame == 70 && !play.accept(71, 8), "a paused seek started playback");
    play.seek(30);
    play.stop();
    play.playing = true;
    play.advance(100, 20, 20);
    play.advance(100, 20, 20.1);
    require(play.frame == 32, "a stopped movie kept a pending seek");

    s2p::Source src;
    src.W=3;src.H=1;src.T=9;src.framesPerFile={6,3};
    int reads=0;
    src.acquired=[](int t,int){return t!=5;};
    src.frame=[&](int t,const std::vector<int>& which,const std::vector<float*>& out){
        ++reads;
        if(t==2||which.size()!=1||which.front()!=2)return false;
        const float missing=std::numeric_limits<float>::quiet_NaN();
        out[0][0]=float(t);out[0][1]=t%2?missing:float(10*t);out[0][2]=missing;
        return true;
    };
    s2pview::MovieFrameReader reader(src,2);
    std::atomic<bool> cancel{false};std::vector<float> img;
    auto show=[&](int t,int n){return reader.read(t,n,img,cancel);};
    require(show(1,3)&&img[0]==.5f&&img[1]==0&&std::isnan(img[2])&&reads==2,"short initial average and per-pixel masks");
    require(show(2,3)&&img[0]==.5f&&reads==3,"missing movie frame and one new read per step");
    require(show(3,3)&&img[0]==2&&std::isnan(img[1])&&reads==4,"expired observations leave the running mean");
    require(show(4,3)&&img[0]==3.5f&&img[1]==40&&reads==5,"new observations after missing frames");
    require(show(4,1)&&img[0]==4&&show(4,4)&&img[0]==8.f/3,"changing average on a paused frame");
    require(show(5,4)&&img[0]==3.5f,"skip unacquired movie lanes");
    require(show(6,4)&&img[0]==6,"average stops at recording boundaries");
    require(show(8,4)&&img[0]==7&&show(7,4)&&img[0]==6.5f,"skipped frames and backward scrubbing");
    require(show(0,4)&&img[0]==0,"average resets at wraparound");
    cancel=true;require(!show(3,4),"cancel a movie average");
}

// A copy of a folder suite2p wrote: read, a label changed, a ROI taken out and another put back, one added.
void real(const fs::path& root) {
    std::string report, err;
    fs::path found;
    require(sp::findProject(root, found), "Not a suite2p folder: " + root.u8string());
    require(sp::refresh(found, report, err), err);
    const fs::path plane = found / "plane0";
    s2p::PlaneData p;
    require(s2p::loadPlane(plane, p, err), err);
    const size_t n0 = p.stat.size();
    require(n0 >= 4, "too few ROIs for this check");
    require(s2p::setCellLabel(p, 0, p.iscell[0] <= 0.5, err), err);
    require(s2p::removeRois(p, {1, 2}, err), err);
    require(s2p::restoreJunk(p, {1}, err), err);
    s2p::Source src;
    require(s2p::projectSource(p, 0, src, err), err);
    neo2p::RoiStat roi;
    block(roi, p.H / 2 - 4, p.W / 2 - 4, 9, 9);
    for (float& l : roi.lam) l = 1.f;
    std::atomic<bool> cancel{false};
    require(s2p::addRoi(p, roi, src, 0, err, cancel), err);
    require(s2p::redeconvolve(p, p.ops.value("tau", 1.0), err), err);
    s2p::PlaneData again;
    require(s2p::loadPlane(plane, again, err) && again.stat.size() == n0, "edited plane not read back: " + err);
    std::cout << json{{"plane", plane.u8string()}, {"rois_before", n0}, {"rois_after", again.stat.size()}, {"junk", again.junk.stat.size()},
                      {"report", report}, {"version", again.ops[sp::kMark].value("version", std::string())}}.dump()
              << "\n";
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 2 && std::string(argv[1]) == "--real") return real(fs::u8path(argv[2])), 0;
        pickleRoundTrip();
        playback();
        project("numpy.core.multiarray");
        project("numpy._core.multiarray");
        std::puts("suite2p_project_test: ok");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "suite2p_project_test FAILED: %s\n", e.what());
        return 1;
    }
}
