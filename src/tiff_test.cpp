// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// TIFFs written here byte by byte and read back through Recording::openTiff (2026-11-28): the same 16-bit movie as a
// little-endian (II) and a big-endian (MM) file, each with a page per IFD and as ImageJ writes one past 4 GB (one IFD,
// images=N, the pages back to back), with the pixels at an even and at an odd byte. Every value of every page must come
// back as written; the II and MM files the same. No data needed.
//
//   neo2p_tiff_test        exit code 0 if every check passes
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <functional>
#include <string>
#include <vector>

#include "recording.h"
#include "recording_process.h"
#include "recording_cache.h"
#include "view_scan.h"
#include "frame_batch.h"
#include "nd2_test_fixture.h"
#include "dcimg.h"
#include "roi_traces.h"
#include "finite_bits.h"
#include "export_file.h"
#include "plain_tiff.h"
#include "preprocess_preview.h"
#include "result_recording.h"
#include "s2p_view.h"
#include "text.h"
#include <chrono>

namespace fs = std::filesystem;
using neo2p::core::vproc::Recording;

static int g_fail = 0;
static void check(const std::string& name, bool ok, const std::string& detail = "") {
    std::printf("  %s  %s  %s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.c_str());
    if (!ok) ++g_fail;
}

static const int kW = 13, kH = 7, kT = 9;
// Two bytes that differ in every value (a swapped read gives another number), below 32768 (the AD range).
static uint16_t pixel(int t, int y, int x) { return uint16_t(0x0100 * (t + 1) + 0x10 * y + x + 0x1000); }
static int signedPixel(int t, int y, int x) { return (int(pixel(t,y,x))-5500)*20; }

struct Writer {
    bool be;
    std::vector<uint8_t> b;
    void u16(uint16_t v) { be ? (b.push_back(uint8_t(v >> 8)), b.push_back(uint8_t(v))) : (b.push_back(uint8_t(v)), b.push_back(uint8_t(v >> 8))); }
    void u32(uint32_t v) { be ? (u16(uint16_t(v >> 16)), u16(uint16_t(v))) : (u16(uint16_t(v)), u16(uint16_t(v >> 16))); }
    void put16At(size_t at, uint16_t v) {
        if (be) b[at] = uint8_t(v >> 8), b[at + 1] = uint8_t(v);
        else b[at] = uint8_t(v), b[at + 1] = uint8_t(v >> 8);
    }
    void put32At(size_t at, uint32_t v) {
        be ? (put16At(at, uint16_t(v >> 16)), put16At(at + 2, uint16_t(v))) : (put16At(at, uint16_t(v)), put16At(at + 2, uint16_t(v >> 16)));
    }
    // An IFD of a page at pixels (bytes into the file), its next IFD 0 (patched by the caller); returns where "next" is.
    size_t ifd(uint32_t pixels, uint32_t descAt, uint32_t descLen, bool signedSample = false) {
        const int n = (descLen ? 9 : 8) + (signedSample ? 1 : 0);
        u16(uint16_t(n));
        auto entry = [&](uint16_t tag, uint16_t type, uint32_t count, uint32_t value) {
            u16(tag), u16(type), u32(count);
            if (type == 3 && count == 1) u16(uint16_t(value)), u16(0);  // a SHORT sits in the field's first 2 bytes
            else u32(value);
        };
        entry(256, 3, 1, kW), entry(257, 3, 1, kH), entry(258, 3, 1, 16), entry(259, 3, 1, 1), entry(262, 3, 1, 1);
        if (descLen) entry(270, 2, descLen, descAt);
        entry(273, 4, 1, pixels), entry(278, 3, 1, kH), entry(279, 4, 1, uint32_t(kW * kH * 2));
        if (signedSample) entry(339, 3, 1, 2);
        const size_t next = b.size();
        u32(0);
        return next;
    }
    void page(int t) {
        for (int y = 0; y < kH; ++y)
            for (int x = 0; x < kW; ++x) u16(pixel(t, y, x));
    }
};

// oneIfd: ImageJ's layout past 4 GB (one IFD, the description's images=, the pages back to back). odd: the pixels start
// at an odd byte (a description of odd length before them).
static std::vector<uint8_t> makeTiff(bool be, bool oneIfd, bool odd, bool signed16 = false, bool si4 = false, bool partialPair = false, int channels = 1) {
    Writer w{be, {}};
    w.b.push_back(be ? 'M' : 'I'), w.b.push_back(be ? 'M' : 'I');
    w.u16(42);
    w.u32(0);  // the first IFD (patched)
    const int pages = kT * channels;
    std::string desc = "ImageJ=1.54f\nimages=" + std::to_string(pages) + "\nframes=" + std::to_string(kT) + "\nloop=false\n";
    if (channels != 1) desc += "channels=" + std::to_string(channels) + "\n";
    if (partialPair) desc = "ImageJ=1.54f\nimages=10\nchannels=2\nframes=5\n";
    if (signed16) desc += "cf=0\nc0=-32768.0\nc1=1.0\nvunit=Gray Value\n";  // ImageJ's signed 16-bit: stored + 32768
    if (si4) desc = "scanimage.SI4.scanMode = 'bidirectional'\nscanimage.SI4.scanFillFraction = 0.1\n";
    if ((desc.size() + 1 + 8) % 2 != (odd ? 1u : 0u)) desc += " ";  // its length (with the 0) sets the pixels' parity
    const uint32_t descAt = uint32_t(w.b.size());
    w.b.insert(w.b.end(), desc.begin(), desc.end());
    w.b.push_back(0);
    const uint32_t pixels0 = uint32_t(w.b.size());
    for (int t = 0; t < pages; ++t)
        if (si4)
            for (int y = 0; y < kH; ++y)
                for (int x = 0; x < kW; ++x) w.u16(uint16_t(signedPixel(t,y,x)));
        else if (signed16)
            for (int y = 0; y < kH; ++y)
                for (int x = 0; x < kW; ++x) w.u16(uint16_t(pixel(t, y, x) + 32768));
        else
            w.page(t);
    const size_t pageBytes = size_t(kW) * kH * 2;
    size_t prevNext = 4;  // the header's field
    for (int t = 0; t < (oneIfd ? 1 : pages); ++t) {
        if (w.b.size() % 2) w.b.push_back(0);  // (IFDs at even bytes)
        const uint32_t ifdAt = uint32_t(w.b.size());
        w.put32At(prevNext, ifdAt);
        prevNext = w.ifd(uint32_t(pixels0 + t * pageBytes), t == 0 ? descAt : 0, t == 0 ? uint32_t(desc.size() + 1) : 0, si4);
    }
    return w.b;
}

// PackBits (compression 32773): row 2 of each page one value whose two bytes are the same (runs), the
// rest pixel() (literals); strips of 3 rows (3, 3, 1), each strip encoded on its own and its first byte -128 (a no-op).
static uint16_t packedPixel(int t, int y, int x) { return y == 2 ? uint16_t(0x0101 * (t + 0x12)) : pixel(t, y, x); }
static std::vector<uint8_t> packBits(const std::vector<uint8_t>& s) {
    std::vector<uint8_t> d{0x80};
    for (size_t i = 0; i < s.size();) {
        size_t r = 1;
        while (i + r < s.size() && r < 128 && s[i + r] == s[i]) ++r;
        if (r >= 3) {
            d.push_back(uint8_t(int8_t(1 - int(r)))), d.push_back(s[i]), i += r;
            continue;
        }
        size_t n = 0;  // a literal up to the next run of 3
        while (i + n < s.size() && n < 128 && !(i + n + 2 < s.size() && s[i + n] == s[i + n + 1] && s[i + n] == s[i + n + 2])) ++n;
        if (n == 0) n = 1;
        d.push_back(uint8_t(n - 1));
        d.insert(d.end(), s.begin() + long(i), s.begin() + long(i + n));
        i += n;
    }
    return d;
}
static std::vector<uint8_t> makePackBitsTiff(bool be, bool shortFirst = false, uint16_t compressionOfLast = 32773, bool varyRows = false) {
    Writer w{be, {}};
    w.b.push_back(be ? 'M' : 'I'), w.b.push_back(be ? 'M' : 'I');
    w.u16(42);
    w.u32(0);
    size_t prevNext = 4;
    for (int t = 0; t < kT; ++t) {
        const int rowsPerStrip = varyRows && t % 2 ? 2 : 3, strips = (kH + rowsPerStrip - 1) / rowsPerStrip;
        std::vector<uint32_t> offs, lens;
        for (int s = 0; s < strips; ++s) {
            Writer raw{be, {}};
            for (int y = s * rowsPerStrip; y < std::min(kH, (s + 1) * rowsPerStrip); ++y)
                for (int x = 0; x < kW; ++x) raw.u16(packedPixel(t, y, x));
            std::vector<uint8_t> enc = packBits(raw.b);
            if (shortFirst && t == 0 && s == 0) enc.resize(enc.size() / 2);  // a strip cut short: the rows after it in place
            offs.push_back(uint32_t(w.b.size())), lens.push_back(uint32_t(enc.size()));
            w.b.insert(w.b.end(), enc.begin(), enc.end());
        }
        if (w.b.size() % 2) w.b.push_back(0);
        const uint32_t offsAt = uint32_t(w.b.size());
        for (uint32_t v : offs) w.u32(v);
        const uint32_t lensAt = uint32_t(w.b.size());
        for (uint32_t v : lens) w.u32(v);
        const uint32_t ifdAt = uint32_t(w.b.size());
        w.put32At(prevNext, ifdAt);
        w.u16(8);
        auto entry = [&](uint16_t tag, uint16_t type, uint32_t count, uint32_t value) {
            w.u16(tag), w.u16(type), w.u32(count);
            if (type == 3 && count == 1) w.u16(uint16_t(value)), w.u16(0);
            else w.u32(value);
        };
        entry(256, 3, 1, kW), entry(257, 3, 1, kH), entry(258, 3, 1, 16), entry(259, 3, 1, t == kT - 1 ? compressionOfLast : 32773), entry(262, 3, 1, 1);
        entry(273, 4, uint32_t(strips), offsAt), entry(278, 3, 1, uint32_t(rowsPerStrip)), entry(279, 4, uint32_t(strips), lensAt);
        prevNext = w.b.size();
        w.u32(0);
    }
    return w.b;
}

// Use fresh recordings for each route so a mapping read cannot warm the
// header-validation state used by the explicit reader (and vice versa).
template<class Open>
static void projectionFile(const fs::path& dir, const std::string& name, Open open, bool direct, int badHeader = -1, int filled = -1) {
    using namespace neo2p::core;
    using namespace vproc;
    Recording mapped, buffered;
    std::string err;
    if (!open(mapped, err) || !open(buffered, err)) return check(name + " opens", false, err);
    const bool modes[] = {true, true, true};
    MotionTable identity;
    ProjectionTestOptions serial, batch;
    serial.batchLimit = 1;
    batch.batchLimit = 3;
    auto ref = projectAllForTest(mapped, true, 0, 0, modes, identity, nullptr, nullptr, 0, serial);
    auto result = projectAllForTest(buffered, true, 0, 0, modes, identity, nullptr, nullptr, 0, batch);
    check(name + " projection", ref.mean == result.mean && ref.std == result.std && ref.max == result.max && ref.invalid == result.invalid);
    PlaneReader reader;
    std::vector<uint16_t> data(size_t(mapped.W) * mapped.H);
    bool ok = buffered.canReadPlanes() == direct;
    for (int t = 0; t < mapped.T; ++t) {
        const int status = buffered.readPlane(t, 0, 0, data.data(), reader.own[0]);
        ok &= status == (direct ? (t == badHeader ? -1 : 1) : 0);
        Frame a, b;
        const bool got = planeFrame(mapped, t, 0, 0, nullptr, a);
        ok &= got == (t != badHeader && t != filled);
        ok &= planeFrame(buffered, t, 0, 0, nullptr, b, &reader) == got;
        ok &= a.pixels == b.pixels && a.invalid == b.invalid;
    }
    check(name + " reader and mapping", ok);
    auto readBytes = [](const fs::path& p) {
        std::ifstream f(p,std::ios::binary);
        return std::vector<char>(std::istreambuf_iterator<char>(f), {});
    };
    auto motion = std::make_shared<MotionTable>();
    motion->T = mapped.T; motion->Z = mapped.Z;
    auto& pm = motion->planes.emplace_back();
    pm.width = mapped.W; pm.height = mapped.H; pm.frames.resize(size_t(mapped.T)*mapped.Z);
    for (auto& f : pm.frames) { f.ok = true; f.rigid[0] = .75f; }
    auto minimum = std::make_shared<PixelMin>(mapped.C,std::vector<uint16_t>(size_t(mapped.W)*mapped.H));
    for (auto& channel : *minimum)
        for (size_t x = 0; x < channel.size(); ++x) channel[x] = uint16_t(x%31);
    auto align = std::make_shared<AlignTable>();
    auto& map = align->planes.emplace_back().map;
    map = {mapped.H, mapped.W, {}, {}};
    for (int y = 0; y < mapped.H; ++y)
        for (int x = 0; x < mapped.W; ++x) {
            map.sx.push_back(float(x)-.25f); map.sy.push_back(float(y)+.25f);
        }
    if (mapped.adCh==2)
        for (auto* r : {&mapped,&buffered}) {
            r->chNo = {1,2}; r->chPmt[1] = r->chPmt[2] = 0;
            r->chDelayed[1] = false; r->chDelayed[2] = true;
        }
    mapped.cfg.step[1] = buffered.cfg.step[1] = 1.5;
    mapped.cfg.step[2] = buffered.cfg.step[2] = 1;
    const auto refFile = dir/"reference_export.tif", batFile = dir/"batch_export.tif";
    const auto refCsv = dir/"reference_export_missing.csv", batCsv = dir/"batch_export_missing.csv";
    for (int aspect : {1,2}) {
        ExportOptions ex;
        ex.planes = {0,0}; ex.proc.motion = motion; ex.align = align; ex.subtractOffset = true;
        ex.aspect = aspect;
        if (aspect == 2) ex.pixelMin = minimum;
        mapped.lanesAsPlanes = buffered.lanesAsPlanes = aspect == 2;
        std::atomic<bool> cancel{false};
        ExportProgress x, y;
        neo2p::core::vproc::batch::TestOptions mode;
        auto*& control = neo2p::core::vproc::batch::testOptions();
        auto* saved = control; control = &mode;
        mode.limit = 1;
        bool ok = exportTiff(mapped,nullptr,ex,refFile,cancel,x,err);
        mode.limit = 3;
        ok = ok && exportTiff(buffered,nullptr,ex,batFile,cancel,y,err);
        control = saved;
        check(name + " nonprojected TIFF", ok && readBytes(refFile)==readBytes(batFile)
              && fs::exists(refCsv)==fs::exists(batCsv) && readBytes(refCsv)==readBytes(batCsv)
              && x.pages==y.pages && x.read==y.read && x.missing==y.missing,err);
    }

}

namespace neo2p::core::vproc {
struct RecordingReadStateProbe {
    static size_t unpacked(const Recording& r){
        size_t n=0;
        if(r.unpack_)for(size_t k=0;k<r.unpack_->frames();++k)n+=r.unpack_->ready[k].load()!=0;
        return n;
    }
    static size_t verified(const Recording& r){
        size_t n=0;
        if(r.nd2Check_)for(const auto& e:r.nd2Check_->index)n+=r.nd2Check_->state[e.second].load()!=0;
        return n;
    }
};
}
using neo2p::core::vproc::RecordingReadStateProbe;
static void otherProjectionFiles(const fs::path& dir) {
    auto save = [&](const char* name, const std::vector<uint8_t>& bytes) {
        auto file = dir / name;
        std::ofstream(file, std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        return file;
    };
    auto file = save("marks.dcimg", dcimg::writeFile(13, 7, 9, pixel, 1234567890, 0.025, ""));
    projectionFile(dir, "DCIMG marks", [&](Recording& r, std::string& e) { return r.openDcimg(file, e); }, true);
    const auto loop = nd2_fixture::loop(1, nlohmann::json{{"uiCount", 40}});
    for (int kind : {0, 1, 2}) {
        auto bytes = nd2_fixture::make(6, 4, kind == 2 ? 2 : 1, 0, 40, loop, 2, true, nullptr, 1);
        if (kind == 1) {
            nd2::Info info;
            std::string err;
            if (!nd2::parse(bytes.data(), bytes.size(), info, err, true) || !info.unverified)
                return check("ND2 fixture headers", false, err);
            bytes[size_t(info.frameOffset[9]) - 8 - info.frameNameBytes - 16] ^= 0xff;
        }
        file = save("planes.nd2", bytes);
        if(kind<2){
            Recording checkR;std::string err;
            bool ok=checkR.openNd2(file,err);
            const auto before=RecordingReadStateProbe::verified(checkR);
            bool every=true;
            for(int t=0;t<checkR.T;++t)every&=checkR.laneAcquired(t,0,0,0);
            const auto after=RecordingReadStateProbe::verified(checkR);
            std::printf("  ND2 availability before actual reads: verified %zu -> %zu\n",before,after);
            check("ND2 acquisition check does not read headers",ok&&every&&before==after,err);
            std::vector<uint16_t> v(size_t(checkR.W)*checkR.H);Recording::OwnFile own;
            const int got=checkR.readPlane(9,0,0,v.data(),own);
            Recording::release(own);
            check("ND2 real read validates header and updates availability",got==(kind==1?-1:1)&&
                checkR.laneAcquired(9,0,0,0)==(kind==0)&&RecordingReadStateProbe::verified(checkR)==after+1,err);
        }else{
            Recording checkR;std::string err;bool ok=checkR.openNd2(file,err);
            const auto before=RecordingReadStateProbe::unpacked(checkR);
            bool every=true;
            for(int t=0;t<checkR.T;++t)for(int c=0;c<checkR.adCh;++c)every&=checkR.laneAcquired(t,0,0,c);
            const auto after=RecordingReadStateProbe::unpacked(checkR);
            std::printf("  packed ND2 availability: prepared frames %zu -> %zu\n",before,after);
            check("packed ND2 acquisition check does not unpack channels",ok&&every&&before==after,err);
            check("packed ND2 real mapping read unpacks one frame",checkR.plane(0,0,0)!=nullptr&&
                RecordingReadStateProbe::unpacked(checkR)==after+1,err);
        }
        projectionFile(dir, "ND2 " + std::to_string(kind), [&](Recording& r, std::string& e) { return r.openNd2(file, e); },
                       kind != 2, kind == 1 ? 9 : -1);
    }
    const auto config = dir / "Config_movie.txt", session = dir / "movie_session.json";
    std::ofstream(config) << "SignalChNum=2\nAxisNum=2\nRepeatNum=5\nAxis, Size\n1, 13, 1, 1\n2, 7, 1, 1\nFileDataOrderNum=4\n1,2,0,6\n";
    std::ofstream(session) << R"({"result":{"blocks_filled":1}})";
    std::ofstream(dir / "movie_frames.csv") << "file,offset_bytes,filled\nmovie.dat,364,1\n";
    std::vector<uint16_t> raw(5 * 2 * 7 * 13);
    for (size_t i = 0; i < raw.size(); ++i) raw[i] = uint16_t(27*i);
    std::ofstream(dir / "movie.dat", std::ios::binary).write(reinterpret_cast<const char*>(raw.data()), raw.size()*2);
    projectionFile(dir, "DAT filled block", [&](Recording& r, std::string& e) { return r.open({config}, session, e); }, true, -1, 1);
}

static void partialChannel(const fs::path& file) {
    using namespace neo2p::core;
    using namespace vproc;
    const auto bytes = makeTiff(false, false, false, false, false, true);
    std::ofstream(file, std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    Recording r;
    std::string err;
    if (!r.openTiff({file}, {}, {}, err)) return check("partial TIFF opens", false, err);
    Frame f;
    PlaneReaders readers;
    for (bool pooled : {false, true}) {
        bool ok = pooled ? readers.planeFrame(r, 4, 0, 0, f) : planeFrame(r, 4, 0, 0, nullptr, f);
        for (int i = 0; ok && i < kH * kW; ++i) ok = f.isValidIdx(i, 0) && !f.isValidIdx(i, 1);
        check("only the missing page is invalid", ok);
        check("complete frame clears the mask", planeFrame(r, 0, 0, 0, nullptr, f) && !f.hasInvalid());
    }
    MotionTable identity;
    auto mean = projectCorrected(r, true, 0, 0, 1, identity, nullptr, nullptr);
    check("partial TIFF mean", mean.size() == 2 * kW * kH && mean[0] == pixel(4, 0, 0) && mean[kW * kH] == pixel(4, 0, 0));
    RoiTracer tracer(r, true, 0, nullptr, nullptr);
    RoiTraceItem item;
    item.idx = item.np = {0};
    tracer.add(item);
    auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (tracer.busy() && std::chrono::steady_clock::now() < until) std::this_thread::yield();
    auto results = tracer.take();
    check("partial TIFF ROI and neuropil", results.size() == 1 && finiteBits(results[0].trace.v[0].at(4)) &&
          !finiteBits(results[0].trace.v[1].at(4)) && !finiteBits(results[0].trace.np[1].at(4)));
}

// Seed the GUI's old measurement cache (including a finite filled sample).
static void filledTraceCache(const Recording& r, const std::string& name, bool all,
                             const std::shared_ptr<const neo2p::core::vproc::ViewScan>& scan = {}) {
    using namespace neo2p::core;
    using namespace vproc;
    const std::string ctx = std::string("1 0 mc - al -")+(scan?" scan "+scan->id():""), key = "filled-fixture";
    const auto cacheName = r.cacheName()+(scan?"_scan_"+scan->id():"");
    const auto cache = cacheDir(r);
    const auto old = cache / fs::u8path(cacheName + "_traces.f32");
    const auto obs4 = cache / fs::u8path(cacheName + "_traces_obs4.f32");
    const auto current = roiTraceCacheFile(r, cacheName);
    const auto want = roiTraceCacheWant(r, ctx);
    const nlohmann::json oldHead = {{"what", "roi traces 3"}, {"stamp", recordingStamp(r)}, {"ctx", ctx}};
    const auto roisFile = cache / fs::u8path(r.cacheName() + "_rois.json");
    Roi roi;
    roi.id = 1; roi.x = roi.y = 2; roi.um = 1;
    const auto bytes = [](const fs::path& f) {
        std::ifstream in(f, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), {});
    };
    bool ok = saveRoisFile(roisFile, {roi}, 1);
    const auto definitions = bytes(roisFile);
    RoiTrace stale;
    for (int t = 0; t < r.T; ++t) {
        stale.v[0].push_back(float((t == 4 ? 30000 : pixel(t, 0, 0)) - r.cfg.adZero));
        stale.np[0].push_back(float((t == 4 ? 30000 : pixel(t, 0, 1)) - r.cfg.adZero));
    }
    ok &= saveTraces(old, oldHead, 1, r.T, {{key, &stale}});
    const auto legacy = bytes(old);
    auto v4 = oldHead; v4["observation_version"] = 4;
    ok &= saveTraces(obs4, v4, 1, r.T, {{key, &stale}});
    const auto previous = bytes(obs4);
    std::map<std::string, RoiTrace> disk;
    ok &= current != old && loadTraces(old, oldHead, 1, r.T, disk) && disk.count(key) && disk[key].v[0][4] == stale.v[0][4];
    ok &= !loadTraces(old, want, 1, r.T, disk) && disk.empty();
    ok &= !loadTraces(obs4, want, 1, r.T, disk) && disk.empty();
    // Even a stale header at the current filename must be rejected.
    ok &= saveTraces(current, v4, 1, r.T, {{key, &stale}});
    const bool oldHit = loadTraces(current, want, 1, r.T, disk);
    ok &= !oldHit && disk.empty();
    check(name + " old ROI cache miss", ok);
    RoiTracer tracer(r, true, 0, nullptr, nullptr, scan);
    RoiTraceItem item;
    item.id = 1; item.key = key; item.idx = {0}; item.np = {1};
    tracer.add(item);
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (tracer.busy() && std::chrono::steady_clock::now() < until) std::this_thread::yield();
    auto done = tracer.take();
    if (done.size() != 1) return check(name + " fresh ROI trace", false);
    const auto& trace = done[0].trace;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    ok = trace.v[0].size() == size_t(r.T) && trace.np[0].size() == size_t(r.T);
    for (int t = 0; ok && t < r.T; ++t) {
        if (all || t == 4)
            ok &= std::memcmp(&trace.v[0][t], &nan, sizeof(float)) == 0 && std::memcmp(&trace.np[0][t], &nan, sizeof(float)) == 0;
        else
            ok &= trace.v[0][t] == stale.v[0][t] && trace.np[0][t] == stale.np[0][t];
    }
    check(name + " fresh ROI trace (filled F/Fneu NaN)", ok);
    if (!ok) return;
    ok = saveTraces(current, want, 1, r.T, {{key, &trace}});
    const bool hit = loadTraces(current, want, 1, r.T, disk) && disk.count(key);
    std::printf("  ROI %s: old hit=%d old F %.6f Fneu %.6f; new hit=%d F %.6f Fneu %.6f\n",
                name.c_str(), oldHit, stale.v[0][4], stale.np[0][4], hit, trace.v[0][4], trace.np[0][4]);
    ok &= hit && disk[key].v[0].size() == size_t(r.T) && disk[key].np[0].size() == size_t(r.T) &&
          std::memcmp(disk[key].v[0].data(), trace.v[0].data(), size_t(r.T) * sizeof(float)) == 0 &&
          std::memcmp(disk[key].np[0].data(), trace.np[0].data(), size_t(r.T) * sizeof(float)) == 0;
    check(name + " new ROI cache hit, legacy and definitions retained", ok && bytes(old) == legacy && bytes(obs4) == previous && bytes(roisFile) == definitions);
}

// A filled page has a high synthetic value that contaminates mean,
// temporal-median max and variance if the original-file test is bypassed.
static void filledProjectionStats(const fs::path& dir){
    using namespace neo2p::core::vproc;
    const size_t px=kW*kH;
    const bool modes[]={true,true,true};
    const std::vector<int> kinds={1,2,3};
    auto write=[&](const fs::path& file,bool oneIfd,bool odd,bool all,bool pair){
        auto data=makeTiff(false,oneIfd,odd,true,false,pair);
        TiffInfo info;std::string err;
        if(!readTiff(data.data(),data.size(),info,err)||info.pages.size()!=(oneIfd ? 1 : ::kT)){
            check("filled projection fixture",false,err);return false;
        }
        const auto at=[&](int t){return oneIfd?info.pages[0]+size_t(t)*px*2:info.pages[t];};
        const int bad=pair?3:4;
        const uint16_t high=uint16_t(32768+30000);
        for(size_t i=0;i<px;++i){const auto offset=at(bad)+2*i;data[offset]=uint8_t(high);data[offset+1]=uint8_t(high>>8);}
        std::ofstream(file,std::ios::binary).write(reinterpret_cast<const char*>(data.data()),data.size());
        std::ofstream(dir/(file.stem().wstring()+L"_session.json"))<<nlohmann::json{{"result",{{"blocks_filled",all?::kT:1}}}}.dump();
        std::ofstream rows(dir/(file.stem().wstring()+L"_frames.csv"));rows<<"file,offset_bytes,filled\n";
        // The first page may be named by its real IFD; subsequent single-IFD pages only have pixel offsets.
        for(int t=0;t<::kT;++t)rows<<file.filename().u8string()<<","<<(t==0?info.ifds[0]:at(t))<<","<<(all||t==bad?1:0)<<"\n";
        return true;
    };
    for(bool oneIfd:{false,true})for(bool odd:{false,true})for(bool all:{false,true}){
        const std::string name=std::string(oneIfd?"single-IFD ":"multi-IFD ")+(odd?"odd":"even")+(all?" all filled":" one filled");
        const auto file=dir/("projection-filled-"+std::string(oneIfd?"single-":"multi-")+(odd?"odd":"even")+(all?"-all":"")+".tif");
        if(!write(file,oneIfd,odd,all,false))continue;
        const auto session=dir/(file.stem().wstring()+L"_session.json");
        Recording r,serialR;std::string err;
        if(!r.openTiff({file},{},session,err)||r.filledFound!=(all?::kT:1)||!serialR.openTiff({file},{},session,err)){
            check(name+" fixture",false,err);continue;
        }
        bool metadata=true;
        for(int t=0;t<::kT;++t)metadata&=r.signalFilled(t,0,0)==(all||t==4);
        check(name+" per-signal metadata requires no pixel conversion",metadata&&RecordingReadStateProbe::unpacked(r)==0);
        auto raw=projectAll(r,true,0,0,modes,nullptr,nullptr,nullptr);
        ProjectionTestOptions seq;seq.batchLimit=1;
        auto serial=projectAllForTest(serialR,true,0,0,modes,nullptr,nullptr,nullptr,0,seq);
        check(name+" raw skips converting filled pages",RecordingReadStateProbe::unpacked(r)==(all?0:8)&&
              RecordingReadStateProbe::unpacked(serialR)==(all?0:8));
        MotionTable identity;
        auto mc=projectAll(r,true,0,0,modes,&identity,nullptr,nullptr);
        std::vector<std::vector<float>> expected(3,std::vector<float>(px,std::numeric_limits<float>::quiet_NaN()));
        if(!all)for(int y=0;y<kH;++y)for(int x=0;x<kW;++x){
            double sum=0,sq=0;
            for(int t=0;t<::kT;++t)if(t!=4){const auto v=pixel(t,y,x);sum+=v;sq+=double(v)*v;}
            size_t i=size_t(y)*kW+x;
            expected[0][i]=float(sum/8);expected[1][i]=float(pixel(6,y,x));expected[2][i]=float(std::sqrt((sq-sum*sum/8)/7));
        }
        auto same=[&](const std::vector<float>& v,size_t kind){
            if(v.size()!=px)return false;
            for(size_t i=0;i<px;++i)
                if(all?std::memcmp(&v[i],&expected[kind][i],sizeof(float))!=0:v[i]!=expected[kind][i])return false;
            return true;
        };
        auto correct=[&](Projections p){
            bool ok=true;
            for(size_t k=0;k<kinds.size();++k)ok&=same(p.takeForDisplay(kinds[k]),k);
            return ok;
        };
        std::printf("  signed %s: raw mean %.6f std %.6f max %.6f; identity %.6f %.6f %.6f\n",
            name.c_str(),Projections(raw).takeForDisplay(1)[0],Projections(raw).takeForDisplay(3)[0],Projections(raw).takeForDisplay(2)[0],
            Projections(mc).takeForDisplay(1)[0],Projections(mc).takeForDisplay(3)[0],Projections(mc).takeForDisplay(2)[0]);
        check(name+" raw parallel statistics",correct(raw));
        check(name+" raw serial statistics",correct(serial));
        check(name+" identity motion statistics",correct(mc));
        // An explicit unidirectional calibration is a pass-through: its cache
        // must also be rebuilt even when no scan resampling is necessary.
        std::atomic<bool> cancel{false};neo2p::scan::GeometryOverride manual;manual.explicitUnidirectional=true;
        auto scan=all?nullptr:ViewScan::estimate(r,manual,r.T,cancel,err);
        check(name+" scan calibration",all||(scan&&!scan->applied()),err);
        MotionTable scanIdentity=identity;
        if(scan)scanIdentity.scanFingerprint=scan->id();
        for(bool withScan:{false,true})for(bool withMotion:{false,true}){
            if(withScan&&!scan)continue;
            const auto* sc=withScan?scan.get():nullptr;
            const MotionTable* mt=withMotion?(withScan?&scanIdentity:&identity):nullptr;
            const std::string stamp=mt?"fixture":"";
            const std::string route=std::string(withScan?" scan":" raw")+(withMotion?" motion":"");
            const std::vector<float> wrong(px,30000.f);
            const fs::path cache=cacheDir(r);
            bool seeded=true;
            for(int mode:kinds){
                const std::string prefix=r.cacheName()+(sc?"_scan_"+sc->id():"")+"_proj_"+projName(mode)+"_overT_at0";
                nlohmann::json oldHead={{"what","projection"},{"mode",projName(mode)},{"stamp",recordingStamp(r)},{"over","T"},
                    {"at",0},{"motion",mt?stamp:"-"},{"values",px},{"median",mode==2?maxMedian(r.T,true):1}};
                if(mt)oldHead["interpolation"]=interpolationName(mt->opt.interpolation);
                if(sc)oldHead["scan_fingerprint"]=sc->id();
                if(!mt&&!sc)oldHead["observation_version"]=2;
                const auto suffix=mt?"_mc2":sc?"":"_obs2";
                seeded&=saveCache(cache/fs::u8path(prefix+suffix+".f32"),oldHead,wrong.data(),px*sizeof(float));
                // Old observation versions, including a stale header at the new name.
                oldHead["observation_version"]=3;
                seeded&=saveCache(cache/fs::u8path(prefix+(mt?"_mc2":"")+"_obs3.f32"),oldHead,wrong.data(),px*sizeof(float));
                oldHead["observation_version"]=4;
                seeded&=saveCache(cache/fs::u8path(prefix+(mt?"_mc2":"")+"_obs4.f32"),oldHead,wrong.data(),px*sizeof(float));
                seeded&=saveCache(cache/fs::u8path(prefix+(mt?"_mc2":"")+"_obs5.f32"),oldHead,wrong.data(),px*sizeof(float));
            }
            int hits=-1;auto first=cachedProjections(r,true,0,kinds,mt,stamp,nullptr,nullptr,&hits,0,sc);
            bool ok=seeded&&hits==0;
            for(size_t k=0;k<kinds.size();++k)ok&=same(first[k],k);
            check(name+route+" obsolete cache miss",ok);
            auto second=cachedProjections(r,true,0,kinds,mt,stamp,nullptr,nullptr,&hits,0,sc);
            ok=hits==3;
            for(size_t k=0;k<kinds.size();++k)ok&=same(second[k],k)&&
                first[k].size()==second[k].size()&&std::memcmp(first[k].data(),second[k].data(),first[k].size()*sizeof(float))==0;
            check(name+route+" new cache hit",ok);
            for(int mode:kinds){
                for(int version:{3,4}){
                    const auto legacy=cache/fs::u8path(r.cacheName()+(sc?"_scan_"+sc->id():"")+"_proj_"+projName(mode)+"_overT_at0"+(mt?"_mc2":"")+"_obs"+std::to_string(version)+".f32");
                    nlohmann::json head; std::vector<char> stored;
                    ok&=loadCache(legacy,{{"observation_version",version}},head,stored)&&stored.size()==px*sizeof(float)&&
                        std::memcmp(stored.data(),wrong.data(),px*sizeof(float))==0;
                }
            }
            check(name+route+" old obs3/obs4 caches retained",ok);
        }
        if(all){
            const auto cache=cacheDir(r);
            nlohmann::json old={{"what","min"},{"stamp",recordingStamp(r)},{"min",{{30000}}},{"observation_version",4}};
            bool ok=saveCache(cache/fs::u8path(r.cacheName()+"_min.json"),old,nullptr,0),hit=true;
            auto lo=cachedMin(r,nullptr,nullptr,&hit);
            ok&=!hit&&lo==std::vector<std::vector<int>>{{0}};
            ok&=cachedMin(r,nullptr,nullptr,&hit)==lo&&hit;
            check(name+" minimum cache",ok);
            const std::vector<uint16_t> wrong(px,30000);
            old={{"what","pixel min 2"},{"stamp",recordingStamp(r)},{"W",r.W},{"H",r.H},{"signals",1},{"zero",r.rigColours?"no data":"a value"},{"observation_version",4}};
            ok=saveCache(cache/fs::u8path(r.cacheName()+"_pxmin.u16"),old,wrong.data(),px*2);
            auto minima=cachedPixelMin(r,nullptr,nullptr,&hit);
            ok&=!hit&&minima==PixelMin(1,std::vector<uint16_t>(px,0));
            ok&=cachedPixelMin(r,nullptr,nullptr,&hit)==minima&&hit;
            check(name+" pixel minimum cache",ok);
        }
        filledTraceCache(r, name, all);
        if(scan)filledTraceCache(r,name+" scan",all,scan);
    }
    // Raw projections have always selected observations per signal; do not
    // change them to registration's path-wide filled-block rule.
    const auto file=dir/"projection-filled-pair.tif";
    if(!write(file,false,true,false,true))return;
    Recording r;std::string err;
    if(!r.openTiff({file},{},dir/"projection-filled-pair_session.json",err)){
        check("two signal filled fixture",false,err);return;
    }
    check("only filled signal selected by raw metadata",r.C==2&&r.T==5&&!r.signalFilled(1,0,0)&&
          r.signalFilled(1,0,1)&&r.missing(1,0,0));
    const auto mean=projectAll(r,true,0,0,modes,nullptr,nullptr,nullptr).mean;
    check("filled sibling does not erase raw observations",mean.size()==2*px&&mean[0]==pixel(4,0,0)&&
          mean[px]==float((pixel(1,0,0)+pixel(5,0,0)+pixel(7,0,0))/3.0));
}

// A cut-short CSV is not evidence that one row describes the whole stack.
// Exercise both possible complete layouts (a row per page or channel group),
// and a partial CSV whose row count coincides with the number of groups.
static void partialFilledCsv(const fs::path& dir) {
    using namespace neo2p::core;
    using namespace vproc;
    enum Layout { PartialFirst, PartialOther, PartialCount, FullPages, FullBlocks };
    const char* layoutName[] = {"partial-first", "partial-other", "partial-count", "full-pages", "full-blocks"};
    const size_t px = kW * kH;
    const bool modes[] = {true, true, true};
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const auto same = [](const std::vector<float>& a, const std::vector<float>& b) {
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    };
    for (bool oneIfd : {false, true}) for (bool odd : {false, true}) for (int C : {1, 2})
        for (auto layout : {PartialFirst, PartialOther, PartialCount, FullPages, FullBlocks}) {
            if ((layout == PartialOther || layout == PartialCount) && (!oneIfd || C == 1)) continue;
            if (layout == FullBlocks && C == 1) continue;
            const int pages = ::kT * C, first = layout == PartialOther ? 1 : 0;
            const int physical = layout == FullBlocks ? C : 1;
            const int rows = layout == FullPages ? pages : layout == FullBlocks || layout == PartialCount ? ::kT : 1;
            // The old multi-IFD convention is intentionally unchanged; in an
            // expanded single-IFD stack, only a full channel-group CSV widens a row.
            const int excluded = !oneIfd && layout == PartialFirst ? pages : physical;
            const std::string name = std::string(oneIfd ? "single-IFD" : "multi-IFD") + (odd ? " odd" : " even") +
                                     " C" + std::to_string(C) + " CSV " + layoutName[layout];
            const auto file = dir / (name + ".tif"), session = dir / (name + "_session.json");
            auto data = makeTiff(false, oneIfd, odd, true, false, false, C);
            TiffInfo info; std::string err;
            if (!readTiff(data.data(), data.size(), info, err) || info.pages.size() != size_t(oneIfd ? 1 : pages)) {
                check(name + " fixture", false, err); continue;
            }
            const auto at = [&](int k) { return oneIfd ? info.pages[0] + size_t(k) * px * 2 : info.pages[k]; };
            for (int k = first; k < first + physical; ++k)
                for (size_t i = 0; i < px; ++i) {
                    const auto offset = at(k) + 2 * i;
                    const uint16_t high = 32768 + 30000;
                    data[offset] = uint8_t(high); data[offset + 1] = uint8_t(high >> 8);
                }
            std::ofstream(file, std::ios::binary).write(reinterpret_cast<const char*>(data.data()), data.size());
            std::ofstream(session) << (odd ? R"({})" : R"({"result":{"blocks_filled":1}})");
            {
                std::ofstream csv(dir / (name + "_frames.csv")); csv << "file,offset_bytes,filled\n";
                for (int j = 0; j < rows; ++j) {
                    const int k = first + j * (layout == FullBlocks ? C : 1);
                    csv << file.filename().u8string() << ',' << (k == 0 && !odd ? info.ifds[0] : at(k)) << ',' << (j == 0 ? 1 : 0) << '\n';
                }
            }
            Recording r;
            if (!r.openTiff({file}, {}, session, err) || r.T != ::kT || r.C != C || r.filledFound != 1) {
                check(name + " opened", false, err); continue;
            }
            const auto filled = [&](int t, int c) { const int k = t * C + c; return k >= first && k < first + excluded; };
            const auto missing = [&](int t) { for (int c = 0; c < C; ++c) if (filled(t, c)) return true; return false; };
            bool ok = true;
            for (int t = 0; t < r.T; ++t) {
                ok &= r.missing(t, 0, 0) == missing(t);
                for (int c = 0; c < C; ++c) {
                    ok &= r.signalFilled(t, 0, c) == filled(t, c);
                    // Registration/Step 8 keep the path-wide filled-block rule.
                    ok &= r.laneAcquired(t, 0, 0, c) == !missing(t);
                }
            }
            const bool warning = oneIfd && C > 1 && layout != FullPages && layout != FullBlocks;
            check(name + " filled scope and warning", ok && (r.note.find("ambiguous single-IFD frames.csv") != std::string::npos) == warning);
            MotionTable identity;
            const auto value = [&](int t, int c, size_t i) { return float(pixel(t * C + c, int(i / kW), int(i % kW))); };
            const auto expected = [&](bool motion) {
                std::vector<std::vector<float>> out(3, std::vector<float>(size_t(C) * px, nan));
                for (int c = 0; c < C; ++c) for (size_t i = 0; i < px; ++i) {
                    std::vector<float> v;
                    for (int t = 0; t < r.T; ++t) if (!(motion ? missing(t) : filled(t, c))) v.push_back(value(t, c, i));
                    if (v.empty()) continue;
                    double sum = 0, sq = 0;
                    for (float a : v) { sum += a; sq += double(a) * a; }
                    const size_t p = size_t(c) * px + i, n = v.size();
                    out[0][p] = float(sum / n);
                    out[2][p] = n > 1 ? float(std::sqrt((sq - sum * sum / n) / (n - 1))) : 0.f;
                    const int k = maxMedian(r.T, true);
                    // The fixture's observations increase monotonically.
                    out[1][p] = v[n < size_t(k) ? n - 1 : n - 1 - k / 2];
                }
                return out;
            };
            for (bool motion : {false, true}) {
                const auto* mt = motion ? &identity : nullptr;
                auto p = projectAll(r, true, 0, 0, modes, mt, nullptr, nullptr);
                const auto exp = expected(motion);
                ok = true;
                for (int k = 0; k < 3; ++k) ok &= same(p.takeForDisplay(k + 1), exp[k]);
                check(name + (motion ? " identity statistics" : " raw statistics"), ok);
                if (!motion) {
                    ProjectionTestOptions seq; seq.batchLimit = 1;
                    auto serial = projectAllForTest(r, true, 0, 0, modes, nullptr, nullptr, nullptr, 0, seq);
                    ok = true;
                    for (int k = 0; k < 3; ++k) ok &= same(serial.takeForDisplay(k + 1), exp[k]);
                    check(name + " raw serial statistics", ok);
                }
                if (oneIfd && layout == PartialFirst && C == 1) {
                    // A real obs4 cache from the regression would contain all NaNs.
                    const auto cache = cacheDir(r);
                    const std::vector<float> stale(px, nan);
                    const std::string stamp = motion ? "fixture" : "";
                    ok = true;
                    std::vector<fs::path> oldFiles;
                    for (int mode : {1, 2, 3}) {
                        nlohmann::json head = {{"what", "projection"}, {"mode", projName(mode)}, {"stamp", recordingStamp(r)},
                            {"over", "T"}, {"at", 0}, {"motion", motion ? stamp : "-"}, {"values", px},
                            {"median", mode == 2 ? maxMedian(r.T, true) : 1}, {"observation_version", 4}};
                        if (mt) head["interpolation"] = interpolationName(mt->opt.interpolation);
                        const auto old = cache / fs::u8path(r.cacheName() + "_proj_" + projName(mode) + "_overT_at0" + (motion ? "_mc2" : "") + "_obs4.f32");
                        ok &= saveCache(old, head, stale.data(), px * sizeof(float));
                        oldFiles.push_back(old);
                    }
                    int hits = -1;
                    auto firstRead = cachedProjections(r, true, 0, {1, 2, 3}, mt, stamp, nullptr, nullptr, &hits);
                    ok &= hits == 0;
                    auto secondRead = cachedProjections(r, true, 0, {1, 2, 3}, mt, stamp, nullptr, nullptr, &hits);
                    ok &= hits == 3;
                    for (int k = 0; k < 3; ++k) ok &= same(firstRead[k], exp[k]) && same(secondRead[k], exp[k]);
                    for (const auto& old : oldFiles) {
                        nlohmann::json head; std::vector<char> stored;
                        ok &= loadCache(old, {{"observation_version", 4}}, head, stored) && stored.size() == px * sizeof(float) &&
                              std::memcmp(stored.data(), stale.data(), stored.size()) == 0;
                    }
                    check(name + (motion ? " identity obs4 miss/obs5 hit" : " raw obs4 miss/obs5 hit"), ok);
                }
            }
            RoiTracer tracer(r, true, 0, nullptr, nullptr);
            RoiTraceItem item; item.id = 1; item.key = "partial-csv"; item.idx = {0}; item.np = {1}; tracer.add(item);
            auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (tracer.busy() && std::chrono::steady_clock::now() < until) std::this_thread::yield();
            auto done = tracer.take();
            if (done.size() != 1) { check(name + " ROI trace", false); continue; }
            ok = true;
            const auto& trace = done[0].trace;
            for (int c = 0; c < C; ++c) {
                std::vector<float> v(r.T, nan), np(r.T, nan);
                for (int t = 0; t < r.T; ++t) if (!missing(t)) { v[t] = value(t, c, 0); np[t] = value(t, c, 1); }
                ok &= same(trace.v[c], v) && same(trace.np[c], np);
            }
            check(name + " ROI and neuropil", ok);
            if (oneIfd && layout == PartialFirst && C == 1) {
                const auto cache = cacheDir(r), old = cache / fs::u8path(r.cacheName() + "_traces_obs4.f32");
                const auto current = roiTraceCacheFile(r, r.cacheName());
                const auto want = roiTraceCacheWant(r, "fixture");
                auto oldHead = want; oldHead["observation_version"] = 4;
                RoiTrace stale; stale.v[0].assign(r.T, nan); stale.np[0].assign(r.T, nan);
                ok = saveTraces(old, oldHead, 1, r.T, {{item.key, &stale}});
                std::map<std::string, RoiTrace> disk;
                ok &= !loadTraces(current, want, 1, r.T, disk) && !loadTraces(old, want, 1, r.T, disk);
                ok &= saveTraces(current, want, 1, r.T, {{item.key, &trace}}) && loadTraces(current, want, 1, r.T, disk) &&
                      disk.count(item.key) && same(disk[item.key].v[0], trace.v[0]) && same(disk[item.key].np[0], trace.np[0]);
                ok &= loadTraces(old, oldHead, 1, r.T, disk) && disk.count(item.key) && same(disk[item.key].v[0], stale.v[0]);
                check(name + " old ROI obs4 miss/new obs5 hit and old retained", ok);
                nlohmann::json oldMin = {{"what", "min"}, {"stamp", recordingStamp(r)}, {"min", {{0}}}, {"observation_version", 4}};
                bool hit = true;
                ok = saveCache(cache / fs::u8path(r.cacheName() + "_min.json"), oldMin, nullptr, 0);
                auto lo = cachedMin(r, nullptr, nullptr, &hit);
                ok &= !hit && lo == std::vector<std::vector<int>>{{int(pixel(1, 0, 0))}};
                ok &= cachedMin(r, nullptr, nullptr, &hit) == lo && hit;
                const std::vector<uint16_t> wrong(px, 0);
                nlohmann::json oldPx = {{"what", "pixel min 2"}, {"stamp", recordingStamp(r)}, {"W", r.W}, {"H", r.H},
                    {"signals", 1}, {"zero", r.rigColours ? "no data" : "a value"}, {"observation_version", 4}};
                ok &= saveCache(cache / fs::u8path(r.cacheName() + "_pxmin.u16"), oldPx, wrong.data(), px * sizeof(uint16_t));
                auto minima = cachedPixelMin(r, nullptr, nullptr, &hit);
                ok &= !hit && minima.size() == 1 && minima[0].size() == px;
                for (size_t i = 0; ok && i < px; ++i) ok &= minima[0][i] == pixel(1, int(i / kW), int(i % kW));
                ok &= cachedPixelMin(r, nullptr, nullptr, &hit) == minima && hit;
                check(name + " obs4 minimum caches miss and rebuild", ok);
            }
        }
}

static void longCacheLeaf(const fs::path& dir) {
    using namespace neo2p::core;
    using namespace neo2p::core::vproc;
    const std::string name(232,'a');
    const auto file=neo2p::ioPath(dir/(name+".tif"));
    const auto bytes=makeTiff(false,false,false);
    std::ofstream(file,std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()),bytes.size());
    Entry e;e.folder=dir;e.name=name;e.tiffs={file};
    Recording r;std::string err;
    if(!openEntry(r,e,err,1))return check("long cache leaf recording opens",false,err);
    check("long leaf planes-by-frame",savePlanesByFrame(r,e,2)&&planesByFrame(r,e)==2&&planesByFrameFile(r,e).filename().u8string()==name+"_planes_by_frame.json");
    Recording reload;
    check("long leaf pixel size",savePixelSize(r,e,.8,1.2)&&pixelSizeFile(r,e).filename().u8string()==name+"_pixel_size.json"&&openEntry(reload,e,err,1)&&reload.scaleGiven&&reload.cfg.step[1]==.8&&reload.cfg.step[2]==1.2,err);
    const auto rois=cacheDir(r)/(name+"_rois.json");Roi roi;roi.id=1;roi.x=roi.y=2;roi.um=4;
    std::vector<Roi> loaded;float um=0;int nextId=1;
    check("long leaf manual ROI",saveRoisFile(rois,{roi},4)&&loadRoisFile(rois,r.planes,loaded,um,nextId)&&loaded.size()==1&&loaded[0].id==1&&loaded[0].um==4&&um==4);
    const auto maxLeaf=cacheDir(r)/std::string(255,'b');
    const nlohmann::json head={{"what","long leaf"}};const char data[]="second";
    nlohmann::json readHead;std::vector<char> got;
    bool ok=saveCache(maxLeaf,head,"first",5)&&saveCache(maxLeaf,head,data,6)&&loadCache(maxLeaf,head,readHead,got)&&got==std::vector<char>(data,data+6);
    {
        ExportFile a,b;
        ok &= a.create(maxLeaf,err)&&b.create(maxLeaf,err)&&a.path!=b.path&&a.path.filename().u8string().size()<64&&b.path.filename().u8string().size()<64;
    }
    std::vector<fs::path> names;
    ok &= neo2p::runChildren(cacheDir(r),names,err,false,true);
    for(const auto& n:names)ok &= n.filename().u8string().find(".part.")==std::string::npos;
    check("255-character cache replacement and short distinct temporary leaves",ok,err);
}

// ScanImage's TIFFs of 2015 and later (SI.* in the Software tag; SI.TIFF_FORMAT_VERSION = 4 is not ScanImage 4, whose
// metadata are scanimage.SI4.*), after a public recording of ScanImage 2019b: int16, the offset subtracted.
static int siValue(int k, int y, int x) {
    static const int edge[] = {-672, 8496, 0, -1, 1, -16384, -16385, 16383, 16384, -32768, 32767};
    return y == 0 && x < 11 ? edge[(x + k) % 11] : (k * 1777 + y * 5231 + x * 2609) % 50000 - 25000;
}
static std::string siText(const std::string& save, const std::string& subtract, const std::string& more = "SI.hStackManager.numSlices = 1\n") {
    return "SI.LINE_FORMAT_VERSION = 1\nSI.TIFF_FORMAT_VERSION = 4\nSI.VERSION_MAJOR = '2019b'\nSI.hChannels.channelOffset = [-736 153 1243 2641]\n" +
           (save.empty() ? "" : "SI.hChannels.channelSave = " + save + "\n") + "SI.hChannels.channelSubtractOffset = " + subtract +
           "\nSI.hFastZ.enable = false\n" + more;
}
struct SiFile {
    std::string software;
    bool be = false, odd = false, signedPages = true, packed = false;
    int pages = kT, first = 0;  // page k holds siValue(first + k, ..)
    std::string description = "";  // every page's; empty: each frame's own fields, from numbers and interval
    std::vector<double> numbers = {};   // each frame's frameNumbers; empty: going on from the page before `first`
    double interval = 1 / 30., from = 0;  // the time from one frame number to the next, and the first one's [s]
    std::vector<double> pageNumbers = {};  // each page's frameNumbers instead (a page of a frame lost)
    bool json = false;             // each frame's fields in JSON
    int otherSize = -1;            // this page a row less high
    int perAcquisition = 0;        // a new acquisition every so many frames (0: `restart`'s one)
    double restart = 0;            // the frame numbers before this acquisition (frameNumberAcquisition counts from it)
    bool noInAcquisition = false;  // frameNumberAcquisition left out
};
// The channels saved: how many pages a frame has (channelSave's numbers)
static int siChannels(const std::string& software) {
    std::string list = neo2p::core::vproc::tiffValue(software, "SI.hChannels.channelSave");
    for (char& c : list)
        if (c < '0' || c > '9') c = ' ';
    std::stringstream ss(list);
    int n = 0;
    for (int v; ss >> v;) ++n;
    return std::max(1, n);
}
static std::string siFrame(const SiFile& o, int page) {
    if (!o.description.empty()) return o.description;
    const int channels = siChannels(o.software), k = page / channels;
    const double number = size_t(page) < o.pageNumbers.size() ? o.pageNumbers[size_t(page)] : size_t(k) < o.numbers.size() ? o.numbers[size_t(k)] : o.first / channels + k + 1;
    if (number < 0) return "acquisitionNumbers = 1\n";
    if (o.noInAcquisition)
        return neo2p::core::vproc::detail::fmt("frameNumbers = %.0f\nacquisitionNumbers = %d\nframeTimestamps_sec = %.9f\n", number, o.restart > 0 ? 2 : 1, o.from + (number - 1) * o.interval);
    if (o.perAcquisition)
        return neo2p::core::vproc::detail::fmt("frameNumbers = %.0f\nacquisitionNumbers = %d\nframeNumberAcquisition = %d\nframeTimestamps_sec = %.9f\n", number, (int(number) - 1) / o.perAcquisition + 1,
                                               (int(number) - 1) % o.perAcquisition + 1, o.from + (number - 1) * o.interval);
    if (o.json)
        return neo2p::core::vproc::detail::fmt("{\n  \"frameNumbers\": %.0f,\n  \"acquisitionNumbers\": 1,\n  \"frameNumberAcquisition\": %.0f,\n  \"frameTimestamps_sec\": %.9f\n}",
                                               number, number, o.from + (number - 1) * o.interval);
    return neo2p::core::vproc::detail::fmt("frameNumbers = %.0f\nacquisitionNumbers = %d\nframeNumberAcquisition = %.0f\nframeTimestamps_sec = %.9f\nauxTrigger0 = []\n",
                                           number, o.restart > 0 ? 2 : 1, number - o.restart, o.from + (number - 1) * o.interval);
}
static fs::path siFile(const fs::path& file, const SiFile& o) {
    Writer w{o.be, {}};
    w.b.push_back(o.be ? 'M' : 'I'), w.b.push_back(o.be ? 'M' : 'I');
    w.u16(42), w.u32(0);
    const auto text = [&](const std::string& s) {
        const uint32_t at = uint32_t(w.b.size());
        w.b.insert(w.b.end(), s.begin(), s.end()), w.b.push_back(0);
        return at;
    };
    const uint32_t softAt = text(o.software);
    size_t prevNext = 4;
    for (int k = 0; k < o.pages; ++k) {
        Writer raw{o.be, {}};
        for (int y = 0; y < kH; ++y)
            for (int x = 0; x < kW; ++x) raw.u16(uint16_t(int16_t(siValue(o.first + k, y, x))));
        const std::vector<uint8_t> data = o.packed ? packBits(raw.b) : raw.b;
        const std::string description = siFrame(o, k);
        const uint32_t descAt = text(description);
        if ((w.b.size() % 2 != 0) != o.odd) w.b.push_back(0);
        const uint32_t at = uint32_t(w.b.size());
        w.b.insert(w.b.end(), data.begin(), data.end());
        if (w.b.size() % 2) w.b.push_back(0);
        const uint32_t ifdAt = uint32_t(w.b.size());
        w.put32At(prevNext, ifdAt);
        const auto entry = [&](uint16_t tag, uint16_t type, uint32_t count, uint32_t value) {
            w.u16(tag), w.u16(type), w.u32(count);
            if (type == 3) w.u16(uint16_t(value)), w.u16(0);
            else w.u32(value);
        };
        w.u16(11);
        entry(256, 3, 1, kW), entry(257, 3, 1, k == o.otherSize ? kH - 1 : kH), entry(258, 3, 1, 16), entry(259, 3, 1, o.packed ? 32773 : 1), entry(262, 3, 1, 1);
        entry(270, 2, uint32_t(description.size() + 1), descAt), entry(273, 4, 1, at), entry(278, 3, 1, kH), entry(279, 4, 1, uint32_t(data.size()));
        entry(305, 2, uint32_t(o.software.size() + 1), softAt), entry(339, 3, 1, o.signedPages ? 2 : 1);
        prevNext = w.b.size();
        w.u32(0);
    }
    std::ofstream(file, std::ios::binary).write(reinterpret_cast<const char*>(w.b.data()), std::streamsize(w.b.size()));
    return file;
}
// Every page of r (a signed one) by plane(), readPlane and the scan reader: page k at pagePtr[k] unless `page` says otherwise.
template <class Page>
static int siWrong(const Recording& r, Page page) {
    int bad = 0;
    Recording::OwnFile own;
    std::vector<uint16_t> buf(size_t(kW) * kH), scratch;
    std::vector<float> raw(size_t(kW) * kH);
    for (int t = 0; t < r.T; ++t)
        for (int z = 0; z < r.Z; ++z)
            for (int c = 0; c < r.C; ++c) {
                const int got = r.readPlane(t, z, c, buf.data(), own);
                const uint16_t* p = r.plane(t, z, c);
                const bool scan = r.readScanPlane(t, z, c, raw.data(), scratch, own);
                bad += got != (r.canReadPlanes() ? 1 : 0);
                for (int y = 0; y < kH; ++y)
                    for (int x = 0; x < kW; ++x) {
                        const int v = siValue(page(t, z, c), y, x), want = std::clamp(v + 16384, 0, 32767);
                        const size_t i = size_t(y) * kW + x;
                        bad += !p || p[i] != want || (got == 1 && buf[i] != want) || !scan || raw[i] != float(v);
                    }
            }
    Recording::release(own);
    return bad;
}
static void scanImageSubtracted(const fs::path& dir) {
    const std::string all4 = "[true true true true]", none4 = "[false false false false]", one = siText("1", all4);
    const auto bytesOf = [](const fs::path& p) {
        std::ifstream f(p, std::ios::binary);
        return std::vector<char>(std::istreambuf_iterator<char>(f), {});
    };
    for (int packed = 0; packed < 2; ++packed)
        for (int be = 0; be < 2; ++be)
            for (int odd = 0; odd < 2; ++odd) {
                const std::string name = std::string(be ? "MM" : "II") + "_SI2019b" + (packed ? "_packbits" : "") + (odd ? "_odd" : "_even");
                SiFile o;
                o.software = one, o.be = be, o.odd = odd, o.packed = packed;
                const fs::path file = siFile(dir / (name + ".tif"), o);
                const auto before = bytesOf(file);
                {
                    Recording r;
                    std::string err;
                    const bool opened = r.openTiff({file}, {}, dir / (name + "_session.json"), err);
                    check(name + ": opened", opened, err);
                    if (!opened) continue;
                    check(name + ": one channel over time, 0 V at 16384, not taken for ScanImage 4",
                          r.T == kT && r.Z == 1 && r.C == 1 && r.chNo == std::vector<int>{1} && r.cfg.adZero == 16384 && r.scanImage4Descriptions.empty() &&
                              r.valueShift == 0 && r.displayMax == 0 && r.note.find("ScanImage int16 with the offset subtracted") != std::string::npos,
                          r.note);
                    check(name + ": a temporary file only when it must be", r.canReadPlanes() == !(odd || packed));
                    const int bad = siWrong(r, [](int t, int, int) { return t; });
                    check(name + ": every value below and above 0, clamped and not wrapped", bad == 0, std::to_string(bad) + " wrong");
                }
                if (!packed) projectionFile(dir, name, [&](Recording& copy, std::string& e) { return copy.openTiff({file}, {}, {}, e); }, !odd);
                check(name + ": the file as it was", bytesOf(file) == before);
            }
    const auto opens = [&](const std::string& name, const std::vector<fs::path>& files, auto look) {
        Recording r;
        std::string err;
        const bool ok = r.openTiff(files, {}, {}, err);
        check(name, ok && look(r), err + " " + r.note);
    };
    const auto file = [&](const std::string& leaf, const std::string& software, int pages = kT, int first = 0, bool signedPages = true) {
        SiFile o;
        o.software = software, o.pages = pages, o.first = first, o.signedPages = signedPages;
        return siFile(dir / (leaf + ".tif"), o);
    };
    opens("two channels saved of four, the offset subtracted from both", {file("si-two", siText("[1;3]", "[true false true false]"), 8)}, [](Recording& r) {
        return r.C == 2 && r.T == 4 && r.chNo == std::vector<int>{1, 3} && r.cfg.adZero == 16384 && siWrong(r, [](int t, int, int c) { return t * 2 + c; }) == 0;
    });
    opens("one channel available, a flag without brackets", {file("si-single", siText("1", "true"))},
          [](Recording& r) { return r.T == kT && siWrong(r, [](int t, int, int) { return t; }) == 0; });
    std::string fast = siText("[1 2]", all4, "SI.hStackManager.numSlices = 3\n");
    fast.replace(fast.find("enable = false"), 14, "enable = true");
    opens("fast Z, two channels", {file("si-fast", fast, 12)}, [](Recording& r) {
        return r.planes == 3 && r.adCh == 2 && r.T == 2 && siWrong(r, [](int t, int, int c) { return t * 6 + c; }) == 0;
    });
    opens("a stage Z stack, two channels", {file("si-stack", siText("[1 2]", all4, "SI.hStackManager.numSlices = 3\nSI.hStackManager.framesPerSlice = 2\n"), 12)},
          [](Recording& r) { return r.Z == 3 && r.C == 2 && r.T == 2 && siWrong(r, [](int t, int z, int c) { return (z * 2 + t) * 2 + c; }) == 0; });
    for (const auto& [text, um] : {std::pair<std::string, double>{"15", 15}, {"157.5", 157.5}, {"[]", 0}, {"-3", 0}, {"NaN", 0}, {"", 0}})
        opens("objectiveResolution = " + text, {file("si-objective", siText("1", all4) + (text.empty() ? "" : "SI.objectiveResolution = " + text + "\n"))},
              [&, um = um](Recording& r) { return r.T == kT && r.objectiveResolution == um; });
    const fs::path a = file("si-part_00001", one, 4), b = file("si-part_00002", one, 5, 4);
    opens("two parts, both with the offset subtracted", {a, b}, [](Recording& r) { return r.T == 9 && siWrong(r, [](int t, int, int) { return t; }) == 0; });

    const auto refused = [&](const std::string& name, const std::vector<fs::path>& files, const std::string& why, const fs::path& session = {}, bool rig = false) {
        Recording r;
        std::string err;
        r.assumeRig = rig;
        const bool opened = r.openTiff(files, {}, session, err);
        check("refused: " + name, !opened && err.find(why) != std::string::npos, opened ? "opened" : err);
    };
    refused("the offset subtracted, pages unsigned", {file("si-unsigned", one, kT, 0, false)}, "not signed");
    refused("subtracted from one of the two channels saved", {file("si-mixed", siText("[1 2]", "[true false false false]"))}, "not subtracted from every channel saved");
    refused("subtracted from a channel not saved only", {file("si-other", siText("1", "[false true true true]"))}, "not subtracted from every channel saved");
    refused("a channel saved past the end of the list", {file("si-past", siText("5", all4))}, "not subtracted from every channel saved");
    refused("no channelSave, not every channel subtracted", {file("si-nosave", siText("", "[true false]"))}, "not subtracted from every channel saved");
    const fs::path session = dir / "si-rig_session.json", rig = file("si-rig", one);
    std::ofstream(session) << R"({"scan":{"channels":1}})";
    refused("the acquisition software's (its session.json)", {rig}, "the acquisition software's", session);
    refused("the acquisition software's (a part of its series)", {rig}, "the acquisition software's", {}, true);
    const std::string parts = "not read as one recording";
    const fs::path kept = file("si-kept", siText("1", none4)), keptUnsigned = file("si-kept-unsigned", siText("1", none4), kT, 0, false);
    refused("parts: subtracted, then not", {a, kept}, parts);
    refused("parts: not, then subtracted", {kept, a}, parts);
    refused("parts: subtracted, then unsigned", {a, dir / "si-unsigned.tif"}, parts);
    refused("parts: subtracted, then without metadata", {a, file("si-none", "another program")}, parts);
    refused("parts: subtracted, then other channels", {a, file("si-ch2", siText("2", all4))}, parts);
    refused("signed, not ScanImage", {dir / "si-none.tif"}, "Cannot read a signed TIFF");
    {
        SiFile o;
        o.software = "", o.description = "scanimage.SI4.channelsSave = 1\nscanimage.SI4.channelsSubtractOffset = true\n";
        refused("ScanImage 4 with the offset subtracted", {siFile(dir / "si4-subtracted.tif", o)}, "offset subtracted");
        o.description = "scanimage.SI4.channelsSave = 1\nscanimage.SI4.channelsSubtractOffset = [1;0]\n";
        refused("the same, written 1", {siFile(dir / "si4-subtracted-1.tif", o)}, "offset subtracted");
        neo2p::core::PlainTiffWriter w;
        neo2p::core::PlainTiffWriter::Layout l;
        l.width = 4, l.height = 3, l.frames = 1, l.signedValues = true;
        const std::vector<uint16_t> page(12, uint16_t(-5));
        std::string err;
        const bool ok = w.open(dir / "own-signed.tif", l, err) && w.writePage(0, page.data(), err) && w.close(1, err);
        check("neo2p's own signed TIFF written", ok, err);
        refused("neo2p's own TIFF with Subtract offset", {dir / "own-signed.tif"}, "Cannot read a signed TIFF");
    }
    // The offset not subtracted: read as before, the stored 16 bits with 0 V at 8192 (the acquisition software's convention)
    for (const auto& files : {std::vector<fs::path>{kept}, std::vector<fs::path>{keptUnsigned}, std::vector<fs::path>{kept, keptUnsigned}})
        opens("the offset not subtracted, " + files.back().stem().u8string() + (files.size() > 1 ? " and another" : "") + ": as before", files, [&](Recording& r) {
            bool same = r.T == kT * int(files.size()) && r.cfg.adZero == 8192 && !r.hasTemporaryFile();
            for (int t = 0; t < r.T; ++t)
                for (int y = 0; y < kH; ++y)
                    for (int x = 0; x < kW; ++x) same &= r.plane(t, 0, 0)[y * kW + x] == uint16_t(siValue(t % kT, y, x));
            return same;
        });
}

// The slices of ScanImage's stacks (2 positions given one by one were read as the 15 left in numSlices).
// The page order and the counts are ScanImage's documentation's ("Opening ScanImage Tiffs in ImageJ and Fiji").
static void scanImageSlices(const fs::path& dir) {
    using neo2p::core::vproc::detail::fmt;
    using Tags = std::vector<std::pair<std::string, std::string>>;
    // Every slice tag of the user's recording, its values changed or taken out ("") by `change`
    const auto text = [](bool fast, const Tags& change, const std::string& subtract = "[true true]") {
        Tags tags = {{"actualNumSlices", "2"}, {"actualStackZStepSize", "30"}, {"arbitraryZs", "[560 500;590 530]"}, {"enable", "true"},
                     {"framesPerSlice", "1"}, {"numFastZActuators", "2"}, {"numFramesPerVolume", "2"}, {"numFramesPerVolumeWithFlyback", "2"},
                     {"numSlices", "15"}, {"numVolumes", "1e+06"}, {"stackDefinition", "'arbitrary'"}, {"stackMode", fast ? "'fast'" : "'slow'"},
                     {"stackZStepSize", "4"}, {"zs", "[560 590]"}, {"zsAllActuators", "[560 500;590 530]"}};
        for (const auto& [key, value] : change)
            for (auto& t : tags)
                if (t.first == key) t.second = value;
        std::string more;
        for (const auto& [key, value] : tags)
            if (!value.empty()) more += "SI.hStackManager." + key + " = " + value + "\n";
        std::string s = siText("[1 2]", subtract, more);
        if (fast) s.replace(s.find("enable = false"), 14, "enable = true");
        return s;
    };
    int made = 0;
    const auto file = [&](const std::string& software, int pages, int first = 0) {
        SiFile o;
        o.software = software, o.pages = pages, o.first = first;
        return siFile(dir / ("si-slices-" + std::to_string(made++) + ".tif"), o);
    };
    const auto opens = [&](const std::string& name, const fs::path& path, auto look) {
        Recording r;
        std::string err;
        const bool ok = r.openTiff({path}, {}, {}, err);
        check(name, ok && look(r), err + " " + r.note + fmt(" planes %d C %d Z %d T %d %s", r.planes, r.C, r.Z, r.T, r.pageOrder.c_str()));
    };
    const auto noted = [](const Recording& r, const char* s) { return r.note.find(s) != std::string::npos; };
    const auto fastSeries = [&](int planes, int T) {  // one frame at each slice, no flyback
        return [=](Recording& r) {
            return r.planes == planes && r.adCh == 2 && r.C == 2 * planes && r.Z == 1 && r.T == T &&
                   siWrong(r, [=](int t, int, int c) { return t * 2 * planes + c; }) == 0;
        };
    };
    const fs::path two = file(text(true, {}), 20);
    opens("two positions given one by one, numSlices left at 15: 2 slices x 2 channels, every frame in order", two, [&](Recording& r) {
        return fastSeries(2, 5)(r) && noted(r, "2 slices (numSlices = 15 not used)") && !noted(r, "multiple") && r.pageOrder == "slices=2,frames=1,volume=2";
    });
    opens("the same without the offset subtracted", file(text(true, {}, "[false false]"), 20), [](Recording& r) {
        bool same = r.planes == 2 && r.adCh == 2 && r.T == 5 && r.cfg.adZero == 8192;
        for (int t = 0; t < r.T && same; ++t)
            for (int c = 0; c < r.C; ++c)
                for (int i = 0; i < kW * kH; ++i) same = same && r.plane(t, 0, c)[i] == uint16_t(siValue(t * 4 + c, i / kW, i % kW));
        return same;
    });
    opens("a file stopped within a volume: the whole volumes, said", file(text(true, {}), 23),
          [&](Recording& r) { return fastSeries(2, 5)(r) && noted(r, "Page count not a multiple"); });
    opens("without actualNumSlices: the positions in zs", file(text(true, {{"actualNumSlices", ""}, {"zs", "[0 -12.5 30]"}, {"numFramesPerVolume", ""}, {"numFramesPerVolumeWithFlyback", ""}}), 12),
          fastSeries(3, 2));
    opens("zs as a column", file(text(true, {{"actualNumSlices", ""}, {"zs", "[0;12.5;30]"}, {"numFramesPerVolume", "3"}, {"numFramesPerVolumeWithFlyback", "3"}}), 12), fastSeries(3, 2));
    opens("without a readable zs: actualNumSlices", file(text(true, {{"zs", "[560 5"}}), 20), fastSeries(2, 5));
    opens("one position given: a time series", file(text(true, {{"actualNumSlices", "1"}, {"zs", "560"}, {"numFramesPerVolume", "1"}, {"numFramesPerVolumeWithFlyback", "1"}}), 20),
          fastSeries(1, 10));
    opens("framesPerSlice left from a time series: one frame at each slice", file(text(true, {{"framesPerSlice", "5824"}}), 20), fastSeries(2, 5));
    // Flyback frames are saved after each volume's slices
    const Tags flyback = {{"numFramesPerVolumeWithFlyback", "5"}};
    const fs::path back = file(text(true, flyback), 20);
    opens("flyback frames left out", back, [&](Recording& r) {
        return r.planes == 2 && r.C == 4 && r.T == 2 && noted(r, "the last 3 of each volume's 5 frames are the flyback") &&
               siWrong(r, [](int t, int, int c) { return t * 10 + c; }) == 0;
    });
    // Two frames at each slice before the next
    opens("several frames at each slice, and flyback", file(text(true, {{"framesPerSlice", "2"}, {"numFramesPerVolume", "4"}, {"numFramesPerVolumeWithFlyback", "5"}}), 20), [&](Recording& r) {
        return r.planes == 2 && r.C == 4 && r.T == 4 && noted(r, "2 frames at each slice") &&
               siWrong(r, [](int t, int, int c) { return t / 2 * 10 + (c / 2 * 2 + t % 2) * 2 + c % 2; }) == 0;
    });
    // Evenly spaced stacks: as before, by the counts too
    const Tags even = {{"stackDefinition", "'uniform'"}, {"numSlices", "3"}, {"actualNumSlices", "3"}, {"zs", "[0 4 8]"}, {"arbitraryZs", "[0 1]"}, {"numFramesPerVolume", "3"}, {"numFramesPerVolumeWithFlyback", "3"}};
    const auto with = [](Tags a, const Tags& b) { return a.insert(a.end(), b.begin(), b.end()), a; };
    opens("an evenly spaced fast-Z stack: as before", file(text(true, even), 12),
          [&](Recording& r) { return fastSeries(3, 2)(r) && r.pageOrder.empty() && !noted(r, "slices"); });
    for (const char* bad : {"", "[]", "NaN", "-3", "0", "2.5", "1e9", "'3'", "[3 3]"})
        opens(std::string("an evenly spaced stack, actualNumSlices = ") + (*bad ? bad : "(none)") + ": numSlices", file(text(true, with(even, {{"actualNumSlices", bad}, {"zs", bad}})), 12),
              [&](Recording& r) { return fastSeries(3, 2)(r) && r.pageOrder.empty(); });
    opens("an evenly spaced stack, tags that do not agree: numSlices, said", file(text(true, with(even, {{"actualNumSlices", "5"}})), 12),
          [&](Recording& r) { return fastSeries(3, 2)(r) && noted(r, "actualNumSlices = 5"); });
    opens("an evenly spaced stack, volume counts that do not agree: a frame at each slice, said", file(text(true, with(even, {{"numFramesPerVolume", "7"}, {"numFramesPerVolumeWithFlyback", "9"}})), 12),
          [&](Recording& r) { return fastSeries(3, 2)(r) && noted(r, "do not agree"); });
    opens("a stack set but not recorded: a time series", file(text(true, with(even, {{"actualNumSlices", "1"}, {"zs", "0"}})), 12), [&](Recording& r) { return fastSeries(1, 6)(r); });
    // A stage Z stack
    const Tags stage = {{"numSlices", "15"}, {"actualNumSlices", "3"}, {"zs", "[0 5 10]"}, {"framesPerSlice", "2"}, {"numFramesPerVolume", "6"}, {"numFramesPerVolumeWithFlyback", "6"}};
    const auto stack = [](Recording& r) {
        return r.Z == 3 && r.C == 2 && r.T == 2 && r.planes == 1 && siWrong(r, [](int t, int z, int c) { return (z * 2 + t) * 2 + c; }) == 0;
    };
    opens("a stage Z stack, positions given one by one", file(text(false, stage), 12), [&](Recording& r) { return stack(r) && r.cfg.step[3] == 5 && !r.pageOrder.empty(); });
    opens("a stage Z stack, positions not evenly spaced", file(text(false, with(stage, {{"zs", "[0 5 30]"}})), 12), [&](Recording& r) { return stack(r) && r.cfg.step[3] == 0; });
    opens("a stage Z stack, evenly spaced: as before", file(text(false, with(stage, {{"stackDefinition", "'uniform'"}, {"numSlices", "3"}})), 12),
          [&](Recording& r) { return stack(r) && r.cfg.step[3] == 4 && r.pageOrder.empty(); });

    const auto refused = [&](const std::string& name, const Tags& change, const std::string& why) {
        Recording r;
        std::string err;
        const bool opened = r.openTiff({file(text(true, change), 20)}, {}, {}, err);
        check("refused: " + name, !opened && err.find(why) != std::string::npos, opened ? "opened" : err);
    };
    refused("positions given one by one, tags that do not agree", {{"zs", "[560 590 620]"}}, "slices are not known");
    refused("positions given one by one, no count", {{"actualNumSlices", ""}, {"zs", ""}}, "slices are not known");
    for (const char* bad : {"[]", "NaN", "-2", "0", "2.5", "1e9", "two"})
        refused(std::string("positions given one by one, actualNumSlices = ") + bad + ", zs not numbers", {{"actualNumSlices", bad}, {"zs", "[560 x]"}}, "slices are not known");
    refused("zs of rows of different lengths", {{"actualNumSlices", ""}, {"zs", "[560 500;590]"}}, "slices are not known");
    refused("a volume of fewer frames than slices", {{"numFramesPerVolume", "1"}, {"numFramesPerVolumeWithFlyback", "1"}}, "volumes are not known");
    refused("a volume of neither one frame nor framesPerSlice at each slice", {{"framesPerSlice", "2"}, {"numFramesPerVolume", "3"}}, "volumes are not known");

    {
        // Its own folders, so that what the earlier reading left is neither used nor overwritten
        Recording now, before;
        std::string err;
        bool ok = now.openTiff({two}, {}, {}, err) && before.openTiff({two}, {}, {}, err);
        before.pageOrder.clear();
        const fs::path beside = dir / "si-slices-beside_motion.json", cached = dir / "_cached" / "si-slices-beside_motion.json";
        fs::create_directories(cached.parent_path());
        std::ofstream(beside) << "{}", std::ofstream(cached) << "{}";
        const fs::path own = dir / "_cached" / "slices_2";
        ok = ok && cacheDir(before) == dir / "_cached" && cacheDir(now) == own && motionCacheFile(before, "si-slices-beside") == cached && motionCacheFile(now, "si-slices-beside") == own / "si-slices-beside_motion.json";
        fs::remove(cached);
        ok = ok && cachedOrBeside(before, "si-slices-beside_motion.json") == beside && cachedOrBeside(now, "si-slices-beside_motion.json") == own / "si-slices-beside_motion.json";
        fs::remove(beside);
        s2pview::Info info;
        ok = ok && s2pview::inspect(two, info, err) && info.outName == "neo2p_slices_2" && info.planes.size() == 4 && info.T == 5 && info.pageOrders == std::vector<std::string>{now.pageOrder};
        check("slices given one by one: a folder of their own in _cached and for the results", ok, err + " " + info.outName);
        // A result of the earlier reading: known as such, and its movie not replayed from this reading
        std::vector<neo2p::Member> members;
        auto ops = nlohmann::json{{"recording", two.u8string()}, {"recording_index", nlohmann::json::array({{{"identity", neo2p::preprocess::recordingIdentity(before)}}})}};
        ok = neo2p::openSession({two}, 1, members, err);
        std::string why;
        const bool refused = ok && !neo2p::resultRecordingMatches(members, dir, ops, why) && why.find("other slices and frames") != std::string::npos;
        const bool other = !s2pview::samePageOrders(dir, ops, info.pageOrders) && !s2pview::samePageOrders(dir, nlohmann::json::object(), info.pageOrders);
        ops["recording_index"][0]["identity"] = neo2p::preprocess::recordingIdentity(now);
        check("a result of the earlier reading is told from one of this reading",
              refused && other && s2pview::samePageOrders(dir, ops, info.pageOrders) && neo2p::resultRecordingMatches(members, dir, ops, why) && s2pview::samePageOrders(dir, nlohmann::json::object(), {""}), err + why);
    }
    // What was cached of the file read as 15 slices is not used for the 2, whatever the cache checks
    for (const auto& [name, path] : {std::pair<std::string, fs::path>{"the 15 slices read before", two}, {"the flyback read as slices before", back}}) {
        Recording now, before;
        std::string err;
        bool ok = now.openTiff({path}, {}, {}, err) && before.openTiff({path}, {}, {}, err);
        if (ok && path == two) before.planes = 15, before.C = 30, before.T = 1, before.pagePtr.resize(30, nullptr);  // as it was read
        before.pageOrder.clear();
        ok = ok && !now.pageOrder.empty() && recordingStamp(now) != recordingStamp(before) &&
             neo2p::preprocess::recordingIdentity(now) != neo2p::preprocess::recordingIdentity(before);
        int from = -1;
        cachedProjections(before, true, 0, {0}, nullptr, "", nullptr, nullptr, &from);
        bool minBefore = true, minNow = true, pixelsNow = true;
        cachedMin(before, nullptr, nullptr, &minBefore), cachedPixelMin(before, nullptr, nullptr, nullptr);
        int fromNow = -1, again = -1;
        const auto image = cachedProjections(now, true, 0, {0}, nullptr, "", nullptr, nullptr, &fromNow);
        const auto low = cachedMin(now, nullptr, nullptr, &minNow);
        cachedPixelMin(now, nullptr, nullptr, &pixelsNow);
        cachedProjections(now, true, 0, {0}, nullptr, "", nullptr, nullptr, &again);
        check("caches: " + name + " not used, then this reading's own used", ok && from == 0 && fromNow == 0 && again == 1 && !minNow && !pixelsNow && low.size() == 2 && image.size() == 1 && image[0].size() == size_t(4) * kW * kH,
              fmt("from %d, now %d, again %d, min %d, pixels %d", from, fromNow, again, int(minNow), int(pixelsNow)));
    }
}

// A recording that ScanImage split into files, cut within a volume: the slices by the frames' numbers.
static std::string siStack(bool fast, int slices, const std::string& channels = "1", int framesPerSlice = 1, const std::string& more = "") {
    const std::string n = std::to_string(slices), volume = std::to_string(slices * framesPerSlice), h = "SI.hStackManager.";
    std::string s = siText(channels, "[true true]", h + "numSlices = " + n + "\n" + h + "actualNumSlices = " + n + "\n" + h + "framesPerSlice = " + std::to_string(framesPerSlice) +
                                                        "\n" + h + "numFramesPerVolume = " + volume + "\n" + h + "numFramesPerVolumeWithFlyback = " + volume + "\n" + more);
    if (fast) s.replace(s.find("enable = false"), 14, "enable = true");
    return s;
}
static bool siNoted(const Recording& r, const std::string& s) { return r.note.find(s) != std::string::npos; }
static void scanImageSplit(const fs::path& dir) {
    using neo2p::core::vproc::detail::fmt;
    const fs::path in = dir / "split";
    fs::create_directories(in);
    const auto file = [&](const char* leaf, const std::string& software, int first, int pages, double restart = 0) {
        SiFile o;
        o.software = software, o.first = first, o.pages = pages, o.restart = restart;
        return siFile(in / leaf, o);
    };
    const auto refused = [&](const std::string& name, const std::vector<fs::path>& files, const std::string& why) {
        Recording r;
        std::string err;
        const bool opened = r.openTiff(files, {}, {}, err);
        check("refused: " + name, !opened && err.find(why) != std::string::npos, opened ? "opened: " + r.note : err);
    };
    for (int channels = 1; channels <= 2; ++channels) {
        const std::string software = siStack(true, 3, channels == 1 ? "1" : "[1 2]"), name = fmt("%d channel(s), 10 + 14 frames of 3 slices", channels);
        const fs::path a = file("scan_00001.tif", software, 0, 10 * channels), b = file("scan_00002.tif", software, 10 * channels, 14 * channels);
        std::vector<neo2p::Member> m;
        std::string err;
        const bool ok = neo2p::openSession({a, b}, 1, m, err);
        // (frames from 0: the second file has 10 .. 23, its first whole volume starts at 12)
        const auto page = [&](int from) { return [=](int t, int, int c) { return (from + t * 3 + c / channels) * channels + c % channels; }; };
        check(name + ": each file's slices", ok && m.size() == 2 && m[0].r->T == 3 && m[1].r->T == 4 && siWrong(*m[0].r, page(0)) == 0 && siWrong(*m[1].r, page(12)) == 0,
              err + (m.size() == 2 ? m[1].r->note : ""));
        if (m.size() != 2) continue;
        check("  what is left out is said, once", siNoted(*m[1].r, "its first 2 frames") && !siNoted(*m[1].r, "multiple") && !siNoted(*m[0].r, "left out"), m[1].r->note);
        check("  only the second's pages are taken otherwise", m[0].r->pageOrder.empty() && m[1].r->pageOrder == "slices=3,frames=1,volume=3,start=1", m[1].r->pageOrder);
        Recording joined, before;
        ok && joined.join({m[0].r, m[1].r}, "scan", err);
        const std::string now = recordingStamp(joined);
        m[1].r->pageOrder.clear();
        check("  the caches of the two joined know it", joined.T == 7 && now != recordingStamp(joined), now);
        Recording whole;
        check("  opened as one: every frame", whole.openTiff({a, b}, {}, {}, err) && whole.T == 8 && whole.pageOrder.empty() && siWrong(whole, page(0)) == 0, err + whole.note);
        refused("opened as one in the other order", {b, a}, "do not go on");
    }
    const std::string fast = siStack(true, 3);
    refused("no whole volume after a start within one", {file("few.tif", fast, 1, 2)}, "without a whole volume");
    {
        Recording r;
        std::string err;
        check("a later acquisition starts a volume of its own", r.openTiff({file("again.tif", fast, 10, 6, 10)}, {}, {}, err) && r.T == 2 && r.pageOrder.empty() &&
              siWrong(r, [](int t, int, int c) { return 10 + t * 3 + c; }) == 0, err + r.note);
    }
    {
        Recording r;
        std::string err;
        const std::string slow = siStack(false, 3, "1", 2);
        const bool ok = r.openTiff({file("stack.tif", slow, 3, 3)}, {}, {}, err);
        bool at = ok && r.Z == 3 && r.T == 2 && !r.plane(0, 0, 0) && !r.plane(1, 0, 0) && !r.plane(0, 1, 0);
        for (int k = 3; at && k < 6; ++k) at = r.plane(k % 2, k / 2, 0) && r.plane(k % 2, k / 2, 0)[kW * kH - 1] == std::clamp(siValue(k, kH - 1, kW - 1) + 16384, 0, 32767);
        check("the second file of a stage Z stack: at its own slices", at && siNoted(r, "slices before it are empty"), err + r.note);
    }
    SiFile o;
    o.software = fast, o.pages = 6, o.description = "auxTrigger0 = []\n";
    {
        Recording r;
        std::string err;
        r.assumeRig = true;
        o.software.replace(o.software.find("[true true]"), 11, "[false false]");
        check("the acquisition software's, no frame numbers: as before", r.openTiff({siFile(in / "rig.tif", o)}, {}, {}, err) && r.T == 2 && r.planes == 3, err);
    }
}

// A ScanImage file whose end or some of whose frames are not there: said (2026-12-23).
static void scanImageMissing(const fs::path& dir) {
    const std::string plain = siText("1", "[true true]"), two = siText("[1 2]", "[true true]");
    const auto noted = [&](const std::string& name, const SiFile& o, const std::string& want, int T, int64_t cut = 0, bool rig = false) {
        const fs::path path = siFile(dir / "si-missing.tif", o);
        if (cut) fs::resize_file(path, fs::file_size(path) - uint64_t(cut));
        Recording r;
        std::string err;
        r.assumeRig = rig;
        const bool ok = r.openTiff({path}, {}, {}, err);
        const bool said = siNoted(r, "cut short") || siNoted(r, "another size") || siNoted(r, "missing");
        check(name, ok && r.T == T && (want.empty() ? !said : siNoted(r, want)), err + r.note);
    };
    SiFile o;
    o.software = plain, o.pages = 6;
    const int64_t ifd = 2 + 11 * 12 + 4;
    noted("a whole file: nothing said", o, "", 6);
    noted("cut within the last page's directory", o, "cut short: 5 pages are whole", 5, 40);
    noted("cut before the last page's directory", o, "cut short: 5 pages are whole", 5, ifd + 6);
    noted("cut far before it", o, "cut short: 2 pages are whole", 2, int64_t(fs::file_size(siFile(dir / "si-missing.tif", o))) / 2);
    o.otherSize = 3;
    noted("a page of another size", o, "Page 4 is of another size (13 x 6 px, not 13 x 7)", 3);
    o.otherSize = -1, o.numbers = {1, 2, 5, 6, 8, 9};
    noted("frames missing", o, "3 frames are missing by their numbers (frameNumbers), in 2 place(s), first between 2 and 5", 6);
    o.numbers = {4, 8, 12, 16, 24, 28}, o.software = siText("1", "[true true]", "SI.hStackManager.numSlices = 1\nSI.hScan2D.logAverageFactor = 4\n");
    noted("4 frames averaged into one, one of these missing", o, "1 frames are missing", 6);
    o.numbers.clear();
    noted("the same, numbered one by one", o, "", 6);
    o.software = siText("1", "[false false]"), o.numbers = {1, 2, 5, 6, 8, 9};
    noted("the acquisition software's: nothing said", o, "", 6, 0, true);
    o.numbers.clear(), o.software = two, o.pages = 8, o.pageNumbers = {1, 1, 2, 3, 3, 4, 4, 5};
    Recording r;
    std::string err;
    const bool opened = r.openTiff({siFile(dir / "si-missing.tif", o)}, {}, {}, err);
    check("refused: a channel's page lost, the channels swapped after it", !opened && err.find("page 4: frameNumbers = 3") != std::string::npos, opened ? "opened" : err);
}

// Only some of a ScanImage acquisition's frames saved (its frame selection, or lost; 2026-12-23).
static void scanImageSomeFrames(const fs::path& dir) {
    const auto open = [&](Recording& r, const std::string& software, const std::vector<double>& numbers, std::string& err) {
        SiFile o;
        o.software = software, o.numbers = numbers, o.pages = int(numbers.size()) * siChannels(software);
        return r.openTiff({siFile(dir / "si-some.tif", o)}, {}, {}, err);
    };
    const auto refused = [&](const std::string& name, const std::string& software, const std::vector<double>& numbers, const std::string& why = "only some of its frames") {
        Recording r;
        std::string err;
        const bool opened = open(r, software, numbers, err);
        check("refused: " + name, !opened && err.find(why) != std::string::npos, opened ? "opened: " + r.note : err);
    };
    refused("the odd frames of 4 slices of 2 frames", siStack(true, 4, "1", 2), {1, 3, 5, 7, 9, 11, 13, 15});
    refused("a frame of a volume lost", siStack(true, 3), {1, 2, 3, 4, 6, 7, 8, 9}, "frame 5 in the file is frameNumbers = 6 after 4");
    refused("the same, two channels", siStack(true, 3, "[1 2]"), {1, 2, 3, 4, 6, 7, 8, 9});
    std::string back = siStack(true, 3);
    back.replace(back.find("WithFlyback = 3"), 15, "WithFlyback = 5");
    refused("flyback frames counted and not saved", back, {1, 2, 3, 6, 7, 8, 11, 12, 13, 16});
    {
        Recording r;
        std::string err;
        check("a whole volume lost: the slices as they are, said", open(r, siStack(true, 3), {1, 2, 3, 7, 8, 9}, err) && r.T == 2 && siNoted(r, "3 frames are missing") &&
              siWrong(r, [](int t, int, int c) { return t * 3 + c; }) == 0, err + r.note);
    }
    {
        Recording r;
        std::string err;
        check("a time series of every second frame: opened, said", open(r, siText("1", "[true true]"), {1, 3, 5, 7, 9}, err) && r.T == 5 && siNoted(r, "Only one of every 2 frames"), err + r.note);
    }
}

// Frames whose numbers cannot tell their slices: a stage Z stack's that do not go on, and none at all. Read
// in the pages' order as before the numbers were looked at, and said. The acquisition software's reading (assumeRig) looks at
// no numbers: the same pages at the same places.
static void scanImageUnchecked(const fs::path& dir) {
    using neo2p::core::vproc::detail::fmt;
    const auto same = [&](const std::string& name, SiFile o, bool fast, int slices, int F, const std::string& want, int files = 1, bool leftOut = false) {
        for (int c = 1; c <= 2; ++c) {
            if (!o.pageNumbers.empty() && c == 1) continue;
            std::vector<fs::path> paths, kept;
            const int frames = o.pages;
            for (int offset = 0; offset < 2; ++offset)
                for (int f = 0; f < files; ++f) {
                    SiFile s = o;
                    s.software = siStack(fast, slices, c == 1 ? "1" : "[1 2]", F), s.pages = frames * c, s.first = f * frames * c;
                    if (files > 1) s.numbers.assign(o.numbers.begin() + f * frames, o.numbers.begin() + (f + 1) * frames);
                    if (offset) s.software.replace(s.software.find("[true true]"), 11, "[false false]");
                    (offset ? kept : paths).push_back(siFile(dir / fmt("si-unchecked-%d-%d.tif", offset, f), s));
                }
            Recording r, now, before;
            std::string err;
            before.assumeRig = true;
            const bool ok = r.openTiff(paths, {}, {}, err) && now.openTiff(kept, {}, {}, err) && before.openTiff(kept, {}, {}, err);
            const int total = frames * files, volumes = fast ? total / (slices * F) : 1;
            bool as = ok && r.pageOrder == before.pageOrder && r.pageOrder.find("start") == std::string::npos && now.pageOrder == before.pageOrder && r.C == (fast ? slices * c : c) && r.Z == (fast ? 1 : slices) && r.T == volumes * F && r.planes == (fast ? slices : 1);
            as = as && now.T == before.T && now.Z == before.Z && now.C == before.C && now.planes == before.planes && now.pagePtr.size() == before.pagePtr.size() && r.pagePtr.size() == now.pagePtr.size();
            int bad = 0;
            for (int t = 0; as && t < r.T; ++t)
                for (int z = 0; z < r.Z; ++z)
                    for (int k = 0; k < r.C; ++k) {
                        const int slice = fast ? k / c : z, page = ((t / F * slices + slice) * F + t % F) * c + k % c;
                        const uint16_t *p = r.plane(t, z, k), *a = now.plane(t, z, k), *b = before.plane(t, z, k);
                        const bool there = page < total * c;
                        if (!p != !there || !a != !there || !b != !there) { ++bad; continue; }
                        for (int i = 0; there && i < kW * kH; ++i) {
                            const int v = siValue(page, i / kW, i % kW);
                            bad += p[i] != std::clamp(v + 16384, 0, 32767) || a[i] != uint16_t(v) || b[i] != uint16_t(v);
                        }
                    }
            check(name + (c == 1 ? "" : ", two channels") + ": as before, said", as && !bad && siNoted(r, want) && siNoted(now, want) && !siNoted(before, "could not be checked") && siNoted(r, "missing") == leftOut, err + r.note + fmt(" %d wrong", bad));
        }
    };
    const std::string stack = "do not go on through the Z stack: ", none = "The frames have no numbers (frameNumbers)";
    SiFile o;
    o.pages = 6, o.numbers = {1, 2, 1, 2, 1, 2};
    same("a stage Z stack numbered from 1 at each slice", o, false, 3, 2, stack + "they start again at frame 3 in the file, 1 after 2");
    o.pages = 4, o.numbers = {1, 1, 1, 1};
    same("the same, one frame a slice", o, false, 4, 1, stack + "they start again at frame 2");
    o.pages = 12, o.numbers = {1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2};
    same("the same, recorded twice", o, false, 3, 2, stack);
    o.pages = 6, o.numbers.clear(), o.perAcquisition = 2;
    same("a stage Z stack, each slice an acquisition", o, false, 3, 2, stack + "they start again at frame 3 in the file, 1 after 2");
    o.perAcquisition = 0, o.pages = 5, o.numbers = {1, 2, 4, 5, 6};
    same("a stage Z stack, a number left out", o, false, 3, 2, stack + "frame 3 in the file is 4 after 2", 1, true);
    o.pages = 3, o.numbers = {4, 5, 6, 1, 2, 3};
    same("a stage Z stack, its files in the other order", o, false, 3, 2, stack, 2);
    o.pages = 6, o.numbers.clear(), o.pageNumbers = {1, 1, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7};
    same("a stage Z stack, the channels' pages with other numbers", o, false, 3, 2, stack + "the channels' pages of frame 2 have 2 and 3");
    o.pageNumbers.clear(), o.description = "auxTrigger0 = []\n", o.pages = 12;
    same("fast Z without frame numbers", o, true, 3, 1, none);
    same("the same, 2 frames a slice", o, true, 3, 2, none);
    o.pages = 14;
    same("the same, stopped within a volume", o, true, 3, 1, none);
    o.pages = 6;
    same("a stage Z stack without frame numbers", o, false, 3, 2, none);
    o.description.clear(), o.pages = 9, o.numbers = {-1, 2, 3, 4, -1, 6, 7, 8, 9};  // (-1: the field left out)
    same("fast Z, some frames without a number", o, true, 3, 1, "2 of the 9 frames have no number");
    // Numbers that say nothing against the pages' order (a review, 2026-12-23): opened as before
    o.pages = 12, o.numbers.assign(12, 1);
    same("fast Z, every page with the same number", o, true, 3, 1, "Every frame has the same number (frameNumbers = 1)");
    o.numbers.assign(12, 0);
    same("the same, all 0", o, true, 3, 1, "Every frame has the same number (frameNumbers = 0)");
    o.numbers = {1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6}, o.pages = 6;
    same("fast Z, two files of whole volumes numbered each from 1", o, true, 3, 1, "start again in 1 of the 2 files", 2);
    o.numbers = {0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5};
    same("the same, from 0", o, true, 3, 1, "start again in 1 of the 2 files", 2);
    o.numbers = {0, 1, 2, 3, 4, 5};
    same("fast Z numbered from 0", o, true, 3, 1, "");
    same("a stage Z stack numbered from 0", o, false, 3, 2, "");
    o.numbers = {11, 12, 13, 14, 15, 16}, o.restart = 10, o.noInAcquisition = true;
    same("fast Z, a later acquisition without frameNumberAcquisition", o, true, 3, 1, "6 of the 6 frames are of a later acquisition");
    same("a stage Z stack, the same", o, false, 3, 2, "6 of the 6 frames are of a later acquisition");
    o.numbers.clear(), o.restart = 0, o.noInAcquisition = false;
    // Numbers that do: refused still
    const auto stays = [&](const std::string& name, const std::vector<std::vector<double>>& files, const std::string& why, bool later = false) {
        std::vector<fs::path> paths;
        for (size_t f = 0; f < files.size(); ++f) {
            SiFile s;
            s.software = siStack(true, 3), s.numbers = files[f], s.pages = int(files[f].size());
            if (later) s.restart = 10, s.noInAcquisition = true;
            paths.push_back(siFile(dir / fmt("si-stays-%zu.tif", f), s));
        }
        Recording r;
        std::string err;
        const bool opened = r.openTiff(paths, {}, {}, err);
        check("refused: " + name, !opened && err.find(why) != std::string::npos, opened ? "opened: " + r.note : err);
    };
    stays("files numbered each from 1, the first ending within a volume", {{1, 2, 3, 4}, {1, 2, 3}}, "do not go on from one file to the next");
    stays("files of whole volumes in the other order", {{7, 8, 9, 10, 11, 12}, {1, 2, 3, 4, 5, 6}}, "do not go on from one file to the next");
    stays("numbers that start again within a file", {{1, 2, 3, 1, 2, 3}}, "only some of its frames");
    stays("numbered from 0, a frame lost", {{0, 1, 2, 4, 5, 6}}, "only some of its frames");
    stays("a later acquisition without frameNumberAcquisition, a frame lost", {{11, 12, 14, 15, 16, 17}}, "only some of its frames", true);
    // Averaged when saved: refused as they were
    const auto refused = [&](const std::string& name, bool fast, int F, SiFile s, const std::string& why) {
        s.software = siStack(fast, 3, "1", F, "SI.hScan2D.logAverageFactor = 2\n"), s.pages = 3 * F;
        Recording r;
        std::string err;
        const bool opened = r.openTiff({siFile(dir / "si-unchecked.tif", s)}, {}, {}, err);
        check("refused: " + name, !opened && err.find(why) != std::string::npos, opened ? "opened: " + r.note : err);
    };
    SiFile s;
    s.numbers = {1, 1, 1};
    refused("averaged, numbered from 1 at each slice", false, 1, s, "only some of its frames");
    s.numbers = {1, 2, 1, 2, 1, 2};
    refused("the same, 2 frames a slice", false, 2, s, "only some of its frames");
    s.numbers.clear(), s.description = "auxTrigger0 = []\n";
    refused("averaged, without frame numbers", false, 2, s, "averaged when saved without its frames' numbers");
    refused("the same in fast Z", true, 1, s, "averaged when saved without its frames' numbers");
}

// ScanImage stacks whose frames were averaged when saved (logAverageFactor; 2026-12-23).
static void scanImageAveraged(const fs::path& dir) {
    const auto stack = [&](const std::string& name, bool fast, int slices, int framesPerSlice, int average, int volumes, int pages, const std::string& why, double every = 1) {
        SiFile o;
        o.software = siStack(fast, slices, "1", framesPerSlice, "SI.hStackManager.actualNumVolumes = " + std::to_string(volumes) + "\nSI.hScan2D.logAverageFactor = " + std::to_string(average) + "\n");
        o.pages = pages;
        for (int k = 0; k < pages; ++k) o.numbers.push_back((k + 1) * every);
        Recording r;
        std::string err;
        const bool opened = r.openTiff({siFile(dir / "si-averaged.tif", o)}, {}, {}, err);
        check((why.empty() ? "" : "refused: ") + name, why.empty() ? opened && (fast ? r.planes : r.Z) == slices && r.T == (fast ? pages / slices : framesPerSlice) &&
                                                                       siWrong(r, [&](int t, int z, int c) { return fast ? t * slices + c : z * framesPerSlice + t; }) == 0  // (fast: a frame a slice)
                                                                 : !opened && err.find(why) != std::string::npos, opened ? "opened: " + r.note : err);
    };
    const std::string why = "averaged when saved (logAverageFactor = ";
    stack("a stage Z stack, 10 frames a slice averaged into one", false, 4, 10, 10, 1, 4, why + "10): it has 4 frames, the header counts 40");
    stack("the same, numbered by the scanned frames", false, 4, 10, 10, 1, 4, why, 10);
    stack("fast Z, 2 frames a slice averaged into one", true, 3, 2, 2, 4, 12, why + "2): it has 12 frames, the header counts 24");
    stack("a stage Z stack not averaged: opened", false, 4, 10, 1, 1, 40, "");
    stack("fast Z, 1 frame a slice, numbered one by one, stopped by hand: opened", true, 3, 1, 2, 1000000, 12, "");
    stack("the same, numbered by the scanned frames", true, 3, 1, 2, 1000000, 12, why + "2)", 2);
    stack("averaged, the header's counts being the saved ones: opened", false, 4, 2, 10, 1, 8, "");
    stack("the same, numbered by the scanned frames", false, 4, 2, 10, 1, 8, "", 10);
}

// Fast Z whose header has no frame count of a volume (2026-12-23).
static void scanImageNoVolumeCount(const fs::path& dir) {
    const auto open = [&](const std::string& name, const std::string& flyback, const std::string& refusal, bool counted = false, bool rig = false) {
        SiFile o;
        o.software = siStack(true, 3, "1", 1, flyback), o.pages = 15;
        for (const char* key : {"SI.hStackManager.numFramesPerVolume = 3\n", "SI.hStackManager.numFramesPerVolumeWithFlyback = 3\n"})
            if (!counted) o.software.erase(o.software.find(key), std::string(key).size());
        if (rig) o.software.replace(o.software.find("[true true]"), 11, "[false false]");
        Recording r;
        std::string err;
        r.assumeRig = rig;
        const bool opened = r.openTiff({siFile(dir / "si-nocount.tif", o)}, {}, {}, err);
        check((refusal.empty() ? "" : "refused: ") + name, refusal.empty() ? opened && r.planes == 3 && r.T == 5 && siNoted(r, "how many flyback frames") == !(counted || rig) : !opened && err.find(refusal) != std::string::npos,
              opened ? "opened: " + r.note : err);
    };
    const std::string two = "SI.hFastZ.numDiscardFlybackFrames = 2\n";
    open("no volume count, 2 flyback frames", "SI.hFastZ.discardFlybackFrames = true\n" + two, "flyback frames (numDiscardFlybackFrames = 2)");
    open("no volume count: read as without flyback, said", "", "");
    open("no volume count, flyback off, its number left there: said", "SI.hFastZ.discardFlybackFrames = false\n" + two, "");
    open("the volume counted: nothing said", "", "", true);
    open("the acquisition software's: nothing said", "", "", false, true);
}

// A stage Z stack recorded several times (2026-12-23): the first, and what is left out said.
static void scanImageRepeated(const fs::path& dir) {
    const auto open = [&](const std::string& name, const std::string& channels, int F, int first, int frames, const std::string& want) {
        const int c = channels == "1" ? 1 : 2;
        SiFile o;
        o.software = siStack(false, 4, channels, F, "SI.hStackManager.actualNumVolumes = 3\n"), o.pages = frames * c, o.first = first * c;
        Recording r;
        std::string err;
        const bool ok = r.openTiff({siFile(dir / "si-repeated.tif", o)}, {}, {}, err) && r.Z == 4 && r.T == F && r.C == c;
        int bad = ok ? 0 : 1;
        for (int z = 0; ok && z < 4; ++z)
            for (int t = 0; t < F; ++t)
                for (int k = 0; k < c; ++k) {  // each frame at its own slice, none before the first
                    const uint16_t* p = r.plane(t, z, k);
                    const int frame = z * F + t;
                    if (!p != (frame < first)) ++bad;
                    for (int i = 0; p && i < kW * kH; ++i) bad += p[i] != std::clamp(siValue(frame * c + k, i / kW, i % kW) + 16384, 0, 32767);
                }
        check(name, !bad && (want.empty() ? !siNoted(r, "repeated") : siNoted(r, want)), err + r.note);
    };
    open("a stage Z stack recorded 3 times", "1", 1, 0, 12, "(4 slices of 1 frames), the 8 frames after it are left out");
    open("the same, 2 frames a slice, two channels", "[1 2]", 2, 0, 24, "the 16 frames after it are left out");
    open("recorded once: nothing said", "1", 2, 0, 8, "");
    open("a file that starts within the first", "1", 1, 2, 6, "the 4 frames after it are left out");
    open("the same, within a slice, two channels", "[1 2]", 2, 3, 9, "the 4 frames after it are left out");
}

// ScanImage's header written in JSON (2026-12-23; the layout after its documentation, no recording at hand has one).
static void scanImageInJson(const fs::path& dir) {
    const auto open = [&](Recording& r, const std::string& software, std::string& err, int first = 0, bool signedPages = true) {
        SiFile o;
        o.software = software, o.pages = 24, o.json = true, o.signedPages = signedPages;
        for (int k = 0; k < 24; ++k) o.pageNumbers.push_back(first + k / 2 + 1);
        return r.openTiff({siFile(dir / "si-json.tif", o)}, {}, {}, err);
    };
    const std::string inner = R"("TIFF_FORMAT_VERSION": 4, "objectiveResolution": 15, "hFastZ": {"enable": true},
      "hChannels": {"channelSave": [1, 2], "channelSubtractOffset": [true, true, true, true], "channelName": ["Channel 1", "Channel 2"]},
      "hRoiManager": {"scanFrameRate": 30, "scanVolumeRate": 10}, "hScan2D": {"logAverageFactor": 1, "virtualChannelSettings__1":
      {"source": "AI0", "laserGate": true, "laserFilterWindow": [8, 28]}, "virtualChannelSettings__2": {"source": "AI0", "laserGate": true, "laserFilterWindow": [43, 63]}},
      "hStackManager": {"stackDefinition": "arbitrary", "numSlices": 15, "actualNumSlices": 3, "arbitraryZs": [[560, 500], [590, 530]], "zs": [560, 590, 620],
      "framesPerSlice": 1, "numFramesPerVolume": 3, "numFramesPerVolumeWithFlyback": 3, "stackZStartPos": null})";
    for (const std::string& text : {"{\"SI\": {" + inner + "}}", "{" + inner + "}"}) {
        Recording r;
        std::string err;
        const bool ok = open(r, text, err);
        check("a header in JSON: channels, slices, rate and offset as from its lines",
              ok && r.planes == 3 && r.adCh == 2 && r.T == 4 && r.chNo == std::vector<int>{1, 2} && r.cfg.adZero == 16384 && r.headerRate == 10 && r.timeGatedChannels &&
                  r.objectiveResolution == 15 && siNoted(r, "3 slices (numSlices = 15 not used)") && siWrong(r, [](int t, int, int c) { return t * 6 + c; }) == 0,
              err + r.note);
    }
    {
        Recording r;
        std::string err;
        check("  and its frames' numbers, in JSON too", open(r, "{\"SI\": {" + inner + "}}", err, 1) && r.T == 3 && siNoted(r, "its first 2 frames"), err + r.note);
    }
    const auto refused = [&](const std::string& name, const std::string& software, const std::string& why) {
        Recording r;
        std::string err;
        const bool opened = open(r, software, err);
        check("refused: " + name, !opened && err.find(why) != std::string::npos, opened ? "opened: " + r.note : err);
    };
    refused("a header in JSON that ends before it should", ("{\"SI\": {" + inner + "}}").substr(0, 300), "written in JSON");
    refused("a header in JSON without the channels saved", R"({"SI": {"hFastZ": {"enable": false}, "note": "SI.x"}})", "channelSave");
    refused("another program's JSON with SI. in it, signed", R"({"program": "other", "note": "made from SI.x"})", "Cannot read a signed TIFF");
    Recording r;
    std::string err;
    check("another program's JSON with SI. in it: pages as time", open(r, R"({"program": "other", "note": "made from SI.x"})", err, 0, false) && r.T == 24 && r.C == 1 && r.cfg.adZero == 0, err + r.note);
}

// channelSave that cannot be read in the header's lines (a review, 2026-12-23): opened as before, and said.
static void scanImageNoChannels(const fs::path& dir) {
    const auto open = [&](const std::string& name, const std::string& software, bool said, bool rig = false) {
        SiFile o;
        o.software = software, o.pages = 8, o.signedPages = false;
        for (int k = 0; k < 8; ++k) o.pageNumbers.push_back(k + 1);
        Recording r;
        std::string err;
        r.assumeRig = rig;
        const bool ok = r.openTiff({siFile(dir / "si-nochannels.tif", o)}, {}, {}, err) && r.T == 8 && r.C == 1 && r.Z == 1;
        int bad = 0;
        for (int t = 0; ok && t < 8; ++t)
            for (int i = 0; i < kW * kH; ++i) bad += r.plane(t, 0, 0)[i] != uint16_t(siValue(t, i / kW, i % kW));
        check("channels saved: " + name + (said ? ": one channel, said" : ": nothing said"), ok && !bad && siNoted(r, "channels saved are not in the header") == said, err + r.note);
    };
    const std::string plain = siText("1", "[false false]");
    std::string prefixed = "\n" + plain;
    for (size_t p = 0; (p = prefixed.find("\nSI.", p)) != std::string::npos; p += 5) prefixed.insert(p + 1, "scanimage.");
    open("no channelSave", siText("", "[false false]"), true);
    open("channelSave = []", siText("[]", "[false false]"), true);
    open("not a list of numbers", siText("[1:2]", "[false false]"), true);
    open("lines that start with scanimage.SI.", prefixed.substr(1), true);
    open("one channel", plain, false);
    open("the acquisition software's", siText("", "[false false]"), false, true);
}

// The true and false of a ScanImage header written 1 and 0 (a review, 2026-12-23): read alike, in its lines and in its JSON.
static void scanImageFlags(const fs::path& dir) {
    using neo2p::core::vproc::detail::fmt;
    const std::string h = "SI.hStackManager.";
    for (int json = 0; json < 2; ++json)
        for (int digits = 0; digits < 2; ++digits) {
            const std::string yes = digits ? "1" : "true", no = digits ? "0" : "false", how = (json ? "JSON, " : "lines, ") + yes + " / " + no + ": ";
            const auto flags = [&](const std::string& a, const std::string& b) { return "[" + a + (json ? ", " : " ") + b + "]"; };
            const auto text = [&](bool fast, const std::string& subtract, const std::string& discard) {
                if (json)
                    return R"({"SI": {"hFastZ": {"enable": )" + (fast ? yes : no) + R"(, "discardFlybackFrames": )" + discard + R"(, "numDiscardFlybackFrames": 2}, "hChannels": {"channelSave": [1, 2], "channelSubtractOffset": )" + subtract +
                           R"(}, "hRoiManager": {"scanFrameRate": 30, "scanVolumeRate": 10}, "hScan2D": {"virtualChannelSettings__1": {"source": "AI0", "laserGate": )" + yes + R"(, "laserFilterWindow": [8, 28]},
                           "virtualChannelSettings__2": {"source": "AI0", "laserGate": )" + yes + R"(, "laserFilterWindow": [43, 63]}}, "hStackManager": {"numSlices": )" + (fast ? "3" : "1") + R"(, "actualNumSlices": )" + (fast ? "3" : "1") + "}}}";
                std::string s = siText("[1 2]", subtract, h + (fast ? "numSlices = 3\n" : "numSlices = 1\n") + h + (fast ? "actualNumSlices = 3\n" : "actualNumSlices = 1\n") + "SI.hFastZ.discardFlybackFrames = " + discard +
                                                              "\nSI.hFastZ.numDiscardFlybackFrames = 2\nSI.hRoiManager.scanFrameRate = 30\nSI.hRoiManager.scanVolumeRate = 10\n");
                s.replace(s.find("enable = false"), 14, "enable = " + (fast ? yes : no));
                for (int c = 1; c <= 2; ++c)
                    s += fmt("SI.hScan2D.virtualChannelSettings__%d.source = 'AI0'\nSI.hScan2D.virtualChannelSettings__%d.laserGate = %s\nSI.hScan2D.virtualChannelSettings__%d.laserFilterWindow = %s\n", c, c, yes.c_str(), c, c == 1 ? "[8 28]" : "[43 63]");
                return s;
            };
            const auto open = [&](Recording& r, const std::string& software, std::string& err) {
                SiFile o;
                o.software = software, o.pages = 24, o.json = json != 0;
                for (int k = 0; k < 24; ++k) o.pageNumbers.push_back(k / 2 + 1);
                return r.openTiff({siFile(dir / "si-flags.tif", o)}, {}, {}, err);
            };
            {
                Recording r;
                std::string err;
                const bool ok = open(r, text(true, flags(yes, yes), no), err);
                check(how + "fast Z, the offset subtracted, no flyback discarded, laserGate", ok && r.planes == 3 && r.Z == 1 && r.T == 4 && r.adCh == 2 && r.cfg.adZero == 16384 && r.timeGatedChannels && r.headerRate == 10 &&
                      siWrong(r, [](int t, int, int c) { return t * 6 + c; }) == 0, err + r.note);
            }
            {
                Recording r;
                std::string err;
                const bool ok = open(r, text(false, flags(yes, yes), no), err);
                check(how + "a time series, the offset subtracted", ok && r.planes == 1 && r.T == 12 && r.cfg.adZero == 16384 && r.headerRate == 30 && siWrong(r, [](int t, int, int c) { return t * 2 + c; }) == 0, err + r.note);
            }
            {
                Recording r;
                std::string err;
                const bool ok = open(r, text(false, flags(no, no), no), err);
                check(how + "the offset not subtracted", ok && r.T == 12 && r.cfg.adZero != 16384 && !siNoted(r, "16384"), err + r.note);
            }
            const auto refused = [&](const std::string& name, const std::string& software, const std::string& why) {
                Recording r;
                std::string err;
                const bool opened = open(r, software, err);
                check("refused: " + how + name, !opened && err.find(why) != std::string::npos, opened ? "opened: " + r.note : err);
            };
            refused("the offset subtracted from one channel of two", text(false, flags(yes, no), no), "not subtracted from every channel");
            refused("flyback frames discarded, no volume count", text(true, flags(yes, yes), yes), "numDiscardFlybackFrames = 2");
        }
}

// Channels that are one input split by time after the laser pulse (temporal multiplexing; the tags as
// ScanImage 2023 writes them), and two inputs: which planes the window has chosen on opening.
static void scanImageTimeGated(const fs::path& dir) {
    struct Channel { std::string source, gate, window; };
    const Channel first = {"'AI0'", "true", "[8 28]"}, second = {"'AI0'", "true", "[43 63]"};
    const auto check4 = [&](const std::string& name, const std::vector<Channel>& channels, bool gated, const std::string& save = "[1 2]", bool fast = true) {
        std::string more = "SI.hStackManager.numSlices = 2\nSI.hStackManager.actualNumSlices = 2\nSI.hStackManager.numFramesPerVolume = 2\nSI.hStackManager.numFramesPerVolumeWithFlyback = 2\n";
        if (!fast) more = "SI.hStackManager.numSlices = 1\n";
        for (size_t i = 0; i < channels.size(); ++i) {
            const std::string key = "SI.hScan2D.virtualChannelSettings__" + std::to_string(i + 1) + ".";
            if (!channels[i].source.empty())
                more += key + "source = " + channels[i].source + "\n" + key + "laserGate = " + channels[i].gate + "\n" + key + "laserFilterWindow = " + channels[i].window + "\n";
        }
        SiFile o;
        o.software = siText(save, "[true true true true]", more), o.pages = 8;
        if (fast) o.software.replace(o.software.find("enable = false"), 14, "enable = true");
        s2pview::Info info;
        std::string err;
        const bool ok = s2pview::inspect(siFile(dir / "si-gated.tif", o), info, err);
        std::string on;
        for (char c : s2pview::channelPlanes(info, info.timeGatedChannels)) on += c ? '1' : '0';
        const std::string want = fast ? (gated ? "1111" : "1010") : gated ? "11" : "10";
        check("planes chosen on opening: " + name, ok && info.timeGatedChannels == gated && on == want, err + " " + on);
        std::string off;
        for (char c : s2pview::channelPlanes(info, false)) off += c ? '1' : '0';
        check("  switched off: the first channel", ok && off == (fast ? "1010" : "10"), off);
    };
    check4("one input, windows apart: all", {first, second}, true);
    check4("the same in a time series: both channels", {first, second}, true, "[1 2]", false);
    check4("laserGate = 1, the windows in the other order", {{"'AI0'", "1", "[43 63]"}, {"'AI0'", "1", "[8 28]"}}, true);
    check4("the channels saved are looked at, not the first two", {first, {"'AI1'", "true", "[8 28]"}, second}, true, "[1 3]");
    check4("two inputs: the first channel", {first, {"'AI1'", "true", "[43 63]"}}, false);
    check4("windows that overlap: the first channel", {first, {"'AI0'", "true", "[20 40]"}}, false);
    check4("one not gated: the first channel", {first, {"'AI0'", "false", "[43 63]"}}, false);
    check4("a window that is not one: the first channel", {first, {"'AI0'", "true", "[0 0]"}}, false);
    check4("no virtual channels in the header: the first channel", {}, false);
}

// The frame rate from a ScanImage TIFF's own fields (7.0 was typed for a recording of 15.4916 volumes/s).
static void scanImageRates(const fs::path& dir) {
    const std::string rates = "SI.hRoiManager.scanFrameRate = 30.9832\nSI.hRoiManager.scanVolumeRate = 15.4916\n";
    const std::string two = "SI.hStackManager.numSlices = 2\nSI.hStackManager.actualNumSlices = 2\nSI.hStackManager.numFramesPerVolume = 2\nSI.hStackManager.numFramesPerVolumeWithFlyback = 2\n";
    const double interval = 1 / 30.979;  // (the frames' own times, as in that recording a little off the header's)
    const auto text = [&](bool fast, const std::string& more) {
        std::string s = siText("1", "[true true]", (fast ? two : "SI.hStackManager.numSlices = 1\n") + more);
        if (fast) s.replace(s.find("enable = false"), 14, "enable = true");
        return s;
    };
    const auto rate = [&](const std::string& name, SiFile o, double want, const std::string& from, int split = 1) {
        const fs::path file = siFile(dir / "si-rate.tif", o);
        std::vector<neo2p::Member> m;
        std::string err, cli, gui;
        s2pview::Info info;
        const bool ok = neo2p::openSession({file}, split, m, err);
        const double a = ok ? neo2p::frameRate(*m[0].r, m[0].name, cli) : -1;
        check("frame rate: " + name, ok && std::fabs(a - want) < 1e-4 && cli == from && (split > 1 || (s2pview::inspect(file, info, err) && info.fs == a && info.fsFrom == cli)),
              err + " " + std::to_string(a) + " " + cli + " / " + info.fsFrom);
    };
    const std::string frame = "ScanImage SI.hRoiManager.scanFrameRate", volume = "ScanImage SI.hRoiManager.scanVolumeRate", timed = "ScanImage frameTimestamps_sec";
    SiFile o;
    o.interval = interval, o.pages = 40;
    o.software = text(false, rates);
    rate("a time series: scanFrameRate", o, 30.9832, frame);
    rate("its frames split into 2 planes: half", o, 30.9832 / 2, frame + " / 2", 2);
    o.software = text(true, rates);
    rate("fast Z: scanVolumeRate", o, 15.4916, volume);
    o.software = text(false, rates + "SI.hScan2D.logAverageFactor = 4\n"), o.interval = 4 * interval;
    rate("4 frames averaged into one when saved: the frames' times", o, 30.979 / 4, timed);
    o.software = text(false, rates), o.interval = interval;
    for (int k = 0; k < 40; ++k) o.numbers.push_back(2 * k + 1);
    rate("every second frame saved: the frames' times", o, 30.979 / 2, timed);
    o.numbers.clear();
    for (int k = 0; k < 40; ++k) o.numbers.push_back(k < 20 ? k + 1 : k + 4);
    rate("some frames missing: the usual interval", o, 30.979, timed);
    o.numbers.clear();
    for (int k = 0; k < 40; ++k) o.numbers.push_back(k * k + 1);
    rate("frames at no steady interval: not told", o, 0, "unknown");
    o.numbers.clear(), o.interval = 1 / 10.;
    rate("a header the frames' times do not bear out: the times", o, 10, timed);
    o.interval = interval, o.software = text(false, "");
    rate("no rate in the header: the times", o, 30.979, timed);
    o.description = "auxTrigger0 = []\n", o.software = text(false, rates);
    rate("no times: the header's", o, 30.9832, frame);
    o.software = text(false, rates + "SI.hScan2D.logAverageFactor = 4\n");
    rate("averaged and no times: not told", o, 0, "unknown");
    // Several acquisitions (a review, 2026-12-23: a frame every 5 s was given the header's 30 Hz)
    o.description.clear(), o.numbers.clear(), o.interval = 5, o.perAcquisition = 1, o.software = text(false, rates);
    rate("a frame per trigger, every 5 s: not told", o, 0, "unknown");
    o.software = text(true, rates), o.perAcquisition = 2;
    rate("fast Z, a volume per trigger: not told", o, 0, "unknown");
    o.perAcquisition = 10, o.interval = interval;
    rate("fast Z, 5 volumes per trigger: scanVolumeRate", o, 15.4916, volume);
    o.software = text(false, rates), o.from = -1000;
    rate("10 frames per trigger, no times: not told", o, 0, "unknown");
    o.perAcquisition = 0;
    rate("one acquisition, no times: the header's", o, 30.9832, frame);
    check("a rate given more than 5 % off is said", neo2p::frameRateNote(7, 15.4916, volume).find("15.4916") != std::string::npos &&
          neo2p::frameRateNote(15.5, 15.4916, volume).empty() && neo2p::frameRateNote(0, 15.4916, volume).empty() && neo2p::frameRateNote(7, 15.4916, "the frame times").empty());
}

// Recordings joined: their frame rates compared by the same place's values (a review, 2026-12-23: the header's of one was
// compared with the frames' times of the other), and joined when fs is given.
static void scanImageJoinedRates(const fs::path& dir) {
    using neo2p::core::vproc::detail::fmt;
    struct One { double header, times; bool lost = false; int averaged = 1; double csv = 0; };  // header 0: no scanFrameRate; times 0: no frameTimestamps_sec; csv: <name>_Timestamp.csv at that rate
    const auto file = [&](const char* leaf, const One& w) {
        SiFile o;
        o.software = siText("1", "[true true]", "SI.hStackManager.numSlices = 1\n" + (w.header > 0 ? fmt("SI.hRoiManager.scanFrameRate = %.4f\n", w.header) : std::string()) +
                                                     fmt("SI.hScan2D.logAverageFactor = %d\n", w.averaged));
        o.pages = 40, o.interval = w.times > 0 ? 1 / w.times : 0, o.from = w.times > 0 ? 0 : -1;
        if (w.lost)
            for (int k = 0; k < 40; ++k) o.numbers.push_back(k < 20 ? k + 1 : k + 2);
        const fs::path csv = dir / (fs::path(leaf).stem().string() + "_Timestamp.csv");
        std::error_code ec;
        fs::remove(csv, ec);
        if (w.csv > 0) {
            std::ofstream out(csv);
            out << "FrameNo, RepeatNo, AverageNo, StartTime[sec]\n";
            for (int k = 0; k < 40; ++k) out << fmt("%d, 0, 0, %.6f\n", k, k / w.csv);
        }
        return siFile(dir / leaf, o);
    };
    // from: where the two rates come from, said if they differ and are not from the same place
    const auto join = [&](const std::string& name, const One& a, const One& b, bool same, int split = 1, const std::array<std::string, 2>& from = {}) {
        const auto places = [&](const std::string& s) { return (s.find("not from the same place") != std::string::npos) == !from[0].empty() && s.find(from[0]) != std::string::npos && s.find(from[1]) != std::string::npos; };
        const std::vector<fs::path> files = {file("si-join-a.tif", a), file("si-join-b.tif", b)};
        std::vector<neo2p::Member> m;
        std::string err, given;
        const bool plain = neo2p::openSession(files, split, m, err);
        check("joined, " + name + (same ? ": opened" : ": refused"), plain == same && (same || (err.find("another frame rate") != std::string::npos && err.find("--fs") != std::string::npos && places(err))), err);
        const bool ok = neo2p::openSession(files, split, m, given, false, true);
        check("  with fs given: opened" + std::string(same ? "" : ", said"), ok && m.size() == 2 && m[0].rateNote.empty() && m[1].rateNote.empty() == same, given + (m.size() == 2 ? m[1].rateNote : ""));
        if (split > 1) return;
        s2pview::Info info;
        std::string e;
        const bool window = s2pview::inspectSession(files, info, e);
        check("  the window: " + std::string(same ? "the first's rate" : "opened, fs to be given"), window && info.ratesDiffer.empty() == same && (info.fs > 0) == same &&
                  (same || (info.rateNames[0] == m[0].name && info.rateNames[1] == m[1].name && places(info.ratesDiffer) && info.ratesFrom[0] == from[0] && info.ratesFrom[1] == from[1] && std::fabs(info.rates[1] - info.rates[0]) > .01 * info.rates[0])), e + info.ratesDiffer);
        s2p::Source src;
        std::string report;
        e.clear();
        const bool ready = s2pview::prepareSession(files, s2pview::Motion{s2pview::Motion::kNone, true, 128, {}}, src, report, e, std::atomic<bool>{false}, nullptr);
        check("  its Run: prepared" + std::string(same ? "" : ", said"), ready && src.T == 80 && (report.find("frame rate differs") == std::string::npos) == same, e + report);
    };
    const One set = {30.0169, 29.73};
    join("one setting, times 0.96 % and 1.06 % off the header", set, {30.0169, 29.70}, true);
    join("the same, a frame of the second missing", {30.0169, 29.75}, {30.0169, 29.75, true}, true);
    join("the same, the second without times", {30.0169, 29.70}, {30.0169, 0}, true);
    join("the same, split into 2 planes", set, {30.0169, 29.70}, true, 2);
    // No place both have a rate from: the rates each uses 
    const std::string header = "ScanImage SI.hRoiManager.scanFrameRate", timed = "ScanImage frameTimestamps_sec", csv = "the frame times";
    join("one averaged when saved, the other without times", {30.0169, 7.5, false, 4}, {30.0169, 0}, false, 1, {timed, header});
    join("one by times only, the other by its header only, 0.4 % apart", {0, 29.9}, {30.0169, 0}, true);
    join("one by its header, the other by its _Timestamp.csv: other rates", {30.0169, 0}, {0, 0, false, 1, 7.5}, false, 1, {header, csv});
    join("the same, 0.4 % apart", {30.0169, 0}, {0, 0, false, 1, 29.9}, true);
    join("other rates", {30.0169, 30.0169}, {29.5, 29.5}, false);
    join("other rates by the times, one header not borne out", {30.0169, 30.0169}, {30.0169, 15}, false);
    join("other headers, the first without times, the second's not borne out", {30.0169, 0}, {15, 14.8}, false);
    join("other rates, split into 2 planes", {30.0169, 30.0169}, {29.5, 29.5}, false, 2);
}

int main() {
    std::printf("TIFF byte orders, layouts and odd offsets read back:\n");
    std::error_code ec;
    const fs::path dir = fs::temp_directory_path() / ("neo2p_tiff_test_" + std::to_string(uint64_t(std::hash<std::string>()(fs::current_path().string()) % 100000)));
    fs::create_directories(dir, ec);
    otherProjectionFiles(dir);
    filledProjectionStats(dir);
    partialFilledCsv(dir);
    partialChannel(dir / "partial.tif");
    longCacheLeaf(dir);
    scanImageSubtracted(dir);
    scanImageTimeGated(dir);
    scanImageRates(dir);
    scanImageJoinedRates(dir);
    scanImageSlices(dir);
    scanImageSplit(dir);
    scanImageMissing(dir);
    scanImageSomeFrames(dir);
    scanImageAveraged(dir);
    scanImageUnchecked(dir);
    scanImageNoVolumeCount(dir);
    scanImageRepeated(dir);
    scanImageInJson(dir);
    scanImageFlags(dir);
    scanImageNoChannels(dir);
    {  // unpackBits alone: a literal, a run, the no-op -128, and a run cut by the room
        const uint8_t s[] = {0x02, 1, 2, 3, 0xFE, 7, 0x80, 0x00, 9, 0xFD, 5};
        uint8_t d[16] = {};
        const size_t got = neo2p::core::vproc::unpackBits(s, sizeof s, d, 9);
        const uint8_t want[9] = {1, 2, 3, 7, 7, 7, 9, 5, 5};
        check("PackBits decoder", got == 9 && std::equal(want, want + 9, d), std::to_string(got) + " bytes");
    }
    for (int be = 0; be < 2; ++be) {  // PackBits TIFFs (II and MM), strips of 3 rows: every value back as written
        const std::string name = std::string(be ? "MM" : "II") + "_packbits";
        const fs::path file = dir / (name + ".tif");
        {
            const std::vector<uint8_t> bytes = makePackBitsTiff(be);
            std::ofstream f(file, std::ios::binary);
            f.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
        }
        Recording r;
        std::string err;
        const bool opened = r.openTiff({file}, {}, fs::path(), err);
        check(name + ": opened", opened, err);
        if (!opened) continue;
        check(name + ": size", r.W == kW && r.H == kH && r.T == kT && r.C == 1);
        int bad = 0, missing = 0;
        for (int t = kT; t-- > 0;) {  // (backwards: each page decoded on its own)
            const uint16_t* p = r.plane(t, 0, 0);
            if (!p) {
                ++missing;
                continue;
            }
            for (int y = 0; y < kH; ++y)
                for (int x = 0; x < kW; ++x) bad += p[y * kW + x] != packedPixel(t, y, x);
        }
        check(name + ": every value", bad == 0 && missing == 0, std::to_string(bad) + " wrong, " + std::to_string(missing) + " pages missing");
        check(name + ": decoded into a temporary file", r.hasTemporaryFile() && !r.canReadPlanes());
        std::vector<uint16_t> row(size_t(kW) * kH);
        Recording::OwnFile own;
        check(name + ": not read raw from the file", r.readPlane(0, 0, 0, row.data(), own) == 0);
        Recording::release(own);
    }
    {  // a short strip leaves the later strips' rows in place; a page compressed otherwise is said
        const auto write = [&](const fs::path& f, const std::vector<uint8_t>& bytes) {
            std::ofstream o(f, std::ios::binary);
            o.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
        };
        write(dir / "short_strip.tif", makePackBitsTiff(false, true));
        Recording r;
        std::string err;
        bool ok = r.openTiff({dir / "short_strip.tif"}, {}, fs::path(), err);
        const uint16_t* p = ok ? r.plane(0, 0, 0) : nullptr;
        int bad = 0;
        for (int y = 3; p && y < kH; ++y)
            for (int x = 0; x < kW; ++x) bad += p[y * kW + x] != packedPixel(0, y, x);
        check("PackBits: a short strip, the later strips' rows in place", ok && p && bad == 0, err + " " + std::to_string(bad) + " wrong");
        check("PackBits: a page with a short strip taken as filled, the others not", ok && r.signalFilled(0, 0, 0) && !r.signalFilled(1, 0, 0) &&
              r.missing(0, 0, 0) && !r.missing(1, 0, 0) && !r.laneAcquired(0, 0, 0, 0) && r.laneAcquired(1, 0, 0, 0));
        {
            std::vector<uint16_t> scratch;
            std::vector<float> f(size_t(kW) * kH);
            Recording::OwnFile own;
            check("PackBits: a page with a short strip not read by the scan reader", ok && !r.readScanPlane(0, 0, 0, f.data(), scratch, own) &&
                  r.readScanPlane(1, 0, 0, f.data(), scratch, own));
        }
        write(dir / "mixed_pages.tif", makePackBitsTiff(false, false, 1));
        Recording m;
        err.clear();
        const bool mixed = m.openTiff({dir / "mixed_pages.tif"}, {}, fs::path(), err);
        check("PackBits: the stack ends before a page compressed otherwise, said in the note",
              mixed && m.T == kT - 1 && m.note.find("stack ends") != std::string::npos, err + " " + m.note);
        write(dir / "vary_rows.tif", makePackBitsTiff(false, false, 32773, true));
        Recording v;
        err.clear();
        bad = 0;
        const bool vok = v.openTiff({dir / "vary_rows.tif"}, {}, fs::path(), err) && v.T == kT;
        for (int f = 0; vok && f < kT; ++f) {
            const uint16_t* q = v.plane(f, 0, 0);
            for (int i = 0; i < kW * kH; ++i) bad += !q || q[i] != packedPixel(f, i / kW, i % kW);
        }
        check("PackBits: pages with other rows per strip, every value", vok && bad == 0, err + " " + std::to_string(bad) + " wrong");
    }
    for (int oneIfd = 0; oneIfd < 2; ++oneIfd)
        for (int odd = 0; odd < 2; ++odd)
            for (int be = 0; be < 2; ++be) {
                const std::string name = std::string(be ? "MM" : "II") + (oneIfd ? "_oneIFD" : "_pages") + (odd ? "_odd" : "_even");
                const fs::path file = dir / (name + ".tif");
                {
                    const std::vector<uint8_t> bytes = makeTiff(be, oneIfd, odd);
                    std::ofstream f(file, std::ios::binary);
                    f.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
                }
                Recording r;
                std::string err;
                const bool opened = r.openTiff({file}, {}, fs::path(), err);
                check(name + ": opened", opened, err);
                if (!opened) continue;
                projectionFile(dir, name, [&](Recording& copy, std::string& e) { return copy.openTiff({file}, {}, {}, e); }, !odd);
                check(name + ": size", r.W == kW && r.H == kH && r.T == kT && r.Z == 1 && r.C == 1,
                      std::to_string(r.W) + " x " + std::to_string(r.H) + ", T " + std::to_string(r.T));
                int bad = 0, missing = 0;
                for (int t = 0; t < kT && t < r.T; ++t) {
                    const uint16_t* p = r.plane(t, 0, 0);
                    if (!p) {
                        ++missing;
                        continue;
                    }
                    for (int y = 0; y < kH; ++y)
                        for (int x = 0; x < kW; ++x) bad += p[y * kW + x] != pixel(t, y, x);
                }
                check(name + ": every value", bad == 0 && missing == 0, std::to_string(bad) + " wrong, " + std::to_string(missing) + " pages missing");
                check(name + ": read through a copy only when it must be", r.hasTemporaryFile() == (be || odd));
            }
    for (int be = 0; be < 2; ++be) {  // ImageJ's signed 16-bit (c0=-32768): the values back as they were
        const std::string name = std::string(be ? "MM" : "II") + "_signed16";
        const fs::path file = dir / (name + ".tif");
        {
            const std::vector<uint8_t> bytes = makeTiff(be, false, false, true);
            std::ofstream f(file, std::ios::binary);
            f.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
        }
        Recording r;
        std::string err;
        const bool opened = r.openTiff({file}, {}, fs::path(), err);
        check(name + ": opened", opened, err);
        if (opened) {
            const auto before=RecordingReadStateProbe::unpacked(r);
            bool every=true;for(int t=0;t<r.T;++t)every&=r.laneAcquired(t,0,0,0);
            const auto after=RecordingReadStateProbe::unpacked(r);
            std::printf("  signed TIFF availability: prepared pages %zu -> %zu\n",before,after);
            check(name + ": availability does not unpack pages",every&&before==after);
            std::vector<uint16_t> row(size_t(r.W)*r.H);Recording::OwnFile direct;
            const auto got=r.readPlane(0,0,0,row.data(),direct);Recording::release(direct);
            check(name + ": direct buffer read does not unpack a COW page",got==1&&row[0]==pixel(0,0,0)&&
                RecordingReadStateProbe::unpacked(r)==after);
            int bad = 0;
            for (int t = 0; t < kT && t < r.T; ++t) {
                const uint16_t* p = r.plane(t, 0, 0);
                for (int y = 0; y < kH; ++y)
                    for (int x = 0; x < kW; ++x) bad += !p || p[y * kW + x] != pixel(t, y, x);
            }
            check(name + ": 32768 taken off every value", bad == 0, std::to_string(bad) + " wrong");
            check(name + ": 0 V at 0", r.cfg.adZero == 0);
        }
    }
    // The filled CSV describes original file ranges, even for a page
    // whose pixels would be converted into another mapping or COW address.
    for(bool odd:{false,true}){
        const auto file=dir/(odd?"filled-signed-odd.tif":"filled-signed-even.tif");
        const auto session=file.parent_path()/(file.stem().wstring()+L"_session.json");
        const auto csv=file.parent_path()/(file.stem().wstring()+L"_frames.csv");
        const auto data=makeTiff(false,false,odd,true);
        std::ofstream(file,std::ios::binary).write(reinterpret_cast<const char*>(data.data()),data.size());
        neo2p::core::vproc::TiffInfo info;std::string err;
        bool ok=neo2p::core::vproc::readTiff(data.data(),data.size(),info,err,true)&&info.pages.size()==kT;
        std::ofstream(session)<<nlohmann::json{{"result",{{"blocks_filled",1}}}}.dump();
        if(ok){std::ofstream rows(csv);rows<<"file,offset_bytes,filled\n";
            for(int t=0;t<kT;++t)rows<<file.filename().u8string()<<","<<info.pages[t]<<","<<(t==4?1:0)<<"\n";}
        Recording r;ok=ok&&r.openTiff({file},{},session,err);
        const auto before=RecordingReadStateProbe::unpacked(r);
        for(int t=0;t<r.T;++t)ok&=r.laneAcquired(t,0,0,0)==(t!=4);
        check("filled signed TIFF availability uses original file addresses",ok&&r.filledFound==1&&
            RecordingReadStateProbe::unpacked(r)==before,err);
    }
    {  // two recordings joined in time (Recording::join, a session in the window): one plain, one signed (its pages fixed
        // in place), each frame from its own; across the boundary by plane() and by readPlane
        auto a = std::make_shared<Recording>(), b = std::make_shared<Recording>();
        std::string err;
        const bool opened = a->openTiff({dir / "II_pages_even.tif"}, {}, fs::path(), err) && b->openTiff({dir / "MM_signed16.tif"}, {}, fs::path(), err);
        check("joined: members opened", opened, err);
        Recording j;
        if (opened && j.join({a, b}, "II_pages_even+1_00000000", err)) {
            check("joined: frames", j.T == 2 * kT && j.W == kW && j.H == kH, std::to_string(j.T));
            int bad = 0, badRead = 0;
            Recording::OwnFile own;
            std::vector<uint16_t> buf(size_t(kW) * kH);
            for (int t = 0; t < j.T; ++t) {
                const uint16_t* p = j.plane(t, 0, 0);
                const int read = j.readPlane(t, 0, 0, buf.data(), own);
                for (int y = 0; y < kH; ++y)
                    for (int x = 0; x < kW; ++x) {
                        bad += !p || p[y * kW + x] != pixel(t % kT, y, x);
                        badRead += read == 1 && buf[size_t(y * kW + x)] != pixel(t % kT, y, x);
                    }
            }
            Recording::release(own);
            check("joined: every value, by plane()", bad == 0, std::to_string(bad) + " wrong");
            check("joined: every value, by readPlane", badRead == 0, std::to_string(badRead) + " wrong");
            check("joined: past the end none", !j.plane(j.T, 0, 0));
            check("joined: its cache name", j.cacheName() == "II_pages_even+1_00000000_session", j.cacheName());
            check("joined: its files", j.dataFiles().size() == 2 && j.firstFile() == a->firstFile());
        } else {
            check("joined: joined", false, err);
        }
    }
    for (int be = 0; be < 2; ++be) for (int odd = 0; odd < 2; ++odd) {  // SI4's int16, negative as well as positive
        const std::string name = std::string(be ? "MM" : "II") + "_SI4" + (odd ? "_odd" : "_even");
        const fs::path file = dir / (name + ".tif");
        {
            const auto bytes = makeTiff(be, false, odd, false, true);
            std::ofstream f(file,std::ios::binary);
            f.write(reinterpret_cast<const char*>(bytes.data()),std::streamsize(bytes.size()));
        }
        Recording r;
        std::string err;
        const bool opened = r.openTiff({file},{},fs::path(),err);
        check(name + ": opened",opened,err);
        if (opened) {
            check(name + ": offset preserved",r.cfg.adZero == 16384);
            check(name + ": scan metadata retained",r.scanImage4Descriptions.size() == 1 &&
                  neo2p::core::vproc::tiffValue(r.scanImage4Descriptions[0],"scanimage.SI4.scanFillFraction") == "0.1");
            int bad = 0;
            Recording::OwnFile own;
            std::vector<uint16_t> buf(kW*kH);
            std::vector<float> raw(kW*kH);
            int badRaw = 0;
            for (int t = 0; t < kT; ++t) {
                const int got = r.readPlane(t,0,0,buf.data(),own);
                const uint16_t* p = r.plane(t,0,0);
                for (int y = 0; y < kH; ++y)
                    for (int x = 0; x < kW; ++x) {
                        const int expect = std::clamp(signedPixel(t,y,x)+16384,0,32767);
                        bad += !p || p[y*kW+x] != expect ||
                               (r.canReadPlanes() ? got != 1 || buf[y*kW+x] != expect : got != 0);
                    }
                const bool read = r.readScanPlane(t,0,0,raw.data(),buf,own);
                for (int y = 0; y < kH; ++y)
                    for (int x = 0; x < kW; ++x) badRaw += !read || raw[y*kW+x] != signedPixel(t,y,x);
            }
            Recording::release(own);
            check(name + ": signed read through mapping and reader",bad == 0,std::to_string(bad) + " wrong");
            check(name + ": scan float read preserves full signed range",badRaw == 0,std::to_string(badRaw) + " wrong");
        }
    }
    // The AD zero: 8192 only for the acquisition software's TIFF (its session.json); another TIFF's
    // values as stored (0 V at 0), unless it says where its 0 V is (ad_zero=, as neo2p's export writes).
    for (int kind = 0; kind < 3; ++kind) {
        const char* names[] = {"adzero-foreign", "adzero-marked", "adzero-rig"};
        const fs::path file = dir / (std::string(names[kind]) + ".tif");
        const fs::path session = dir / (std::string(names[kind]) + "_session.json");
        std::string err;
        neo2p::core::PlainTiffWriter w;
        neo2p::core::PlainTiffWriter::Layout l;
        l.width = 4, l.height = 3, l.frames = 2;
        if (kind == 1) l.adZero = 8192;
        std::vector<uint16_t> page(12, 9000);
        bool ok = w.open(file, l, err) && w.writePage(0, page.data(), err) && w.writePage(1, page.data(), err) && w.close(1, err);
        if (kind == 2) std::ofstream(session) << R"({"scan":{"channels":1}})";
        Recording r;
        ok = ok && r.openTiff({file}, {}, kind == 2 ? session : fs::path(), err);
        const double want = kind == 0 ? 0 : 8192;
        std::vector<float> v(12);
        std::vector<uint16_t> scratch;
        Recording::OwnFile own;
        ok = ok && r.readScanPlane(0, 0, 0, v.data(), scratch, own);
        Recording::release(own);
        check(std::string(names[kind]) + ": AD zero " + std::to_string(int(want)) + ", the values less it",
              ok && r.cfg.adZero == want && v[0] == float(9000 - want), err + " zero " + std::to_string(r.cfg.adZero) + ", " + r.note);
    }
    {  // TIFFs opened by themselves: the recording they belong to (a series' part: the acquisition software's)
        const fs::path sd = dir / "owner";
        fs::create_directories(sd);
        for (const char* n : {"run_0.tif", "run_1.tif", "lone_7.tif"}) fs::copy_file(dir / "adzero-foreign.tif", sd / n, fs::copy_options::overwrite_existing);
        std::ofstream(sd / "run_session.json") << "{}";
        std::ofstream(sd / "lone_session.json") << "{}";
        using neo2p::core::vproc::tiffOwner;
        const auto part = tiffOwner({sd / "run_1.tif"}), all = tiffOwner({sd / "run_0.tif", sd / "run_1.tif"}), lone = tiffOwner({sd / "lone_7.tif"});
        check("a series' part: the acquisition software's, no sidecar", part.rig && part.session.empty());
        check("a series' files: its session.json", !all.rig && all.session == sd / "run_session.json");
        check("a TIFF by itself, its name ending in a number: not another's session.json",
              !lone.rig && lone.session == sd / "lone_7_session.json");
        Recording r;
        std::string err;
        r.assumeRig = part.rig;
        check("a series' part opened by itself: AD zero 8192", r.openTiff({sd / "run_1.tif"}, part.roles, part.session, err) && r.cfg.adZero == 8192, err);
    }
    {  // a file that is neither II nor MM
        const fs::path file = dir / "not.tif";
        std::ofstream(file, std::ios::binary) << "XX*\0garbage garbage garbage";
        Recording r;
        std::string err;
        check("neither II nor MM: refused", !r.openTiff({file}, {}, fs::path(), err), err);
    }
    neo2p::removeRunTree(dir, ec);
    std::printf(g_fail ? "%d failed\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
