// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// TIFFs written here byte by byte and read back through Recording::openTiff (2026-11-28): the same 16-bit movie as a
// little-endian (II) and a big-endian (MM) file, each with a page per IFD and as ImageJ writes one past 4 GB (one IFD,
// images=N, the pages back to back), with the pixels at an even and at an odd byte. Every value of every page must come
// back as written; the II and MM files the same. No data needed.
//
//   neo2p_tiff_test        exit code 0 if every check passes
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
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
