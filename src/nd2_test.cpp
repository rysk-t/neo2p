// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// ND2 files (nd2.h, 2026-11-02): files made here the way NIS-Elements writes them (signature, LV metadata, frames on 4 KB,
// chunk map at the end) read back: the metadata tree, the size, components and their names, calibration, the loops (time
// with Z inside, Z alone), each frame's time and pixels; refused: compressed frames, multipoint, no chunk map, JPEG 2000.
// With a path, also writes that file (a 2-channel time series, 6 frames of 5 x 3 with padded rows) for the earlier
// viewer's --check.
//
//   neo2p_nd2_test [OUT.nd2]         exit code 0 if every check passes
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "nd2_test_fixture.h"

#ifdef _WIN32
#include <windows.h>
#endif

static int g_fail = 0;
static void check(const std::string& name, bool ok, const std::string& detail = "") {
    std::printf("  %s  %s  %s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.c_str());
    if (!ok) ++g_fail;
}

using namespace nd2_fixture;

#ifdef _WIN32
// --parse FILE quick|full|both: a real file mapped (read only) and parsed, timed; both: the quick open's frames and
// times against those read from every header (every frame's header checked too).
static int parseFile(const char* path, const std::string& how) {
    const HANDLE f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (f == INVALID_HANDLE_VALUE) return std::printf("cannot open %s\n", path), 1;
    LARGE_INTEGER size;
    GetFileSizeEx(f, &size);
    const HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    const auto* data = m ? static_cast<const uint8_t*>(MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0)) : nullptr;
    if (!data) return std::printf("cannot map %s\n", path), 1;
    const auto timed = [&](bool quick, nd2::Info& in) {
        std::string err;
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = nd2::parse(data, uint64_t(size.QuadPart), in, err, quick);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("  %-5s %.3f s: %s, %zu frames%s %s\n", quick ? "quick" : "full", s, ok ? "ok" : "FAILED", in.frameOffset.size(),
                    in.unverified ? " (headers not read)" : "", err.c_str());
        return ok;
    };
    nd2::Info q, a;
    bool ok = true;
    if (how != "full") ok = timed(true, q);
    if (how != "quick") ok = timed(false, a) && ok;
    if (how == "both" && ok) {
        bool heads = true;
        for (size_t k = 0; heads && q.unverified && k < q.frameOffset.size(); ++k)
            heads = nd2::frameHeaderOk(data, uint64_t(size.QuadPart), q.frameOffset[k], q.frameNameBytes, q.frameDataBytes);
        ok = q.frameOffset == a.frameOffset && q.frameMs == a.frameMs && heads;
        std::printf("  quick against full: places %s, times %s, every header %s\n", q.frameOffset == a.frameOffset ? "the same" : "DIFFERENT",
                    q.frameMs == a.frameMs ? "the same" : "DIFFERENT", heads ? "ok" : "NOT a frame's");
    }
    return ok ? 0 : 1;
}
#endif

int main(int argc, char** argv) {
#ifdef _WIN32
    if (argc > 3 && std::string(argv[1]) == "--parse") return parseFile(argv[2], argv[3]);
#endif
    std::printf("ND2 files\n");
    {  // Explicit scan settings, independently of any numeric Nikon enum.
        const auto f = make(16,12,1,0,1,json(),2,true,nullptr,0,
                            "{Scanner Selection}: Resonant\r\n{Scan Direction}: Bi-Direction\n{Line Average Mode}: None\n");
        nd2::Info info;
        std::string err;
        check("explicit resonant bidirectional scan metadata",nd2::parse(f.data(),f.size(),info,err) &&
            info.scanner=="Resonant" && info.scanDirection=="Bi-Direction" && info.lineAverage=="None",err);
    }
    {  // the quick open: the frames from the chunk map and the times' table, the same as from every header
        const json tl = loop(1, json{{"uiCount", 40}});
        std::string err;
        nd2::Info full, quick, none, wrong;
        auto f = make(6, 4, 1, 0, 40, tl, 2, true, nullptr, 1);
        const bool a = nd2::parse(f.data(), f.size(), full, err), b = nd2::parse(f.data(), f.size(), quick, err, true);
        check("quick open: taken, the same frames and times", a && b && !full.unverified && quick.unverified && quick.frameOffset == full.frameOffset &&
                                                              quick.frameMs == full.frameMs && quick.frameOffset.size() == 40,
              err);
        bool ok = b;
        for (size_t k = 0; ok && k < quick.frameOffset.size(); ++k)
            ok = nd2::frameHeaderOk(f.data(), f.size(), quick.frameOffset[k], quick.frameNameBytes, quick.frameDataBytes);
        check("quick open: every frame's header passes", ok);
        if (b) {
            auto g = f;
            g[size_t(quick.frameOffset[9]) - 8 - quick.frameNameBytes - 16] ^= 0xFF;  // frame 9: its magic (not one of the 16 read: 0, 2, 5, 7, 10, ...)
            nd2::Info q2;
            const bool c = nd2::parse(g.data(), g.size(), q2, err, true);
            check("quick open: a broken header between those read is found when the frame is", c && q2.unverified &&
                                                                                                  !nd2::frameHeaderOk(g.data(), g.size(), q2.frameOffset[9], q2.frameNameBytes, q2.frameDataBytes) &&
                                                                                                  nd2::frameHeaderOk(g.data(), g.size(), q2.frameOffset[8], q2.frameNameBytes, q2.frameDataBytes));
        }
        f = make(6, 4, 1, 0, 40, tl);
        check("no table of times: every header read", nd2::parse(f.data(), f.size(), none, err, true) && !none.unverified && none.frameOffset.size() == 40, err);
        f = make(6, 4, 1, 0, 40, tl, 2, true, nullptr, 2);
        check("a time that is not the frame's: every header read", nd2::parse(f.data(), f.size(), wrong, err, true) && !wrong.unverified &&
                                                                    wrong.frameMs.size() == 40 && wrong.frameMs[39] == 33.3 * 39 + 5,
              err);
    }
    {  // the metadata tree, round trip
        const json v{{"uiA", 7}, {"dB", 2.5}, {"sC", "text"}, {"bD", true}, {"iE", -3}, {"sub", json{{"uiF", 1}}}, {"", json::array({json{{"x", 1}}, json{{"x", 2}}})}};
        const auto b = nd2::encodeLv("Top", v);
        json out;
        std::string err;
        const bool ok = nd2::decodeLv(b.data(), b.size(), out, err);
        const json& t = out["Top"];
        check("LV tree read back", ok && t["uiA"] == 7 && t["dB"] == 2.5 && t["sC"] == "text" && t["bD"] == true && t["iE"] == -3 &&
                                       t["sub"]["uiF"] == 1 && t[""].size() == 2 && t[""][1]["x"] == 2,
              ok ? out.dump() : err);
        json bad;
        check("LV tree cut short refused", !nd2::decodeLv(b.data(), b.size() / 2, bad, err), err);
    }
    {  // time with Z inside: 2 t x 3 z, 2 channels, rows padded
        const json exp = loop(1, json{{"uiCount", 2}}, loop(4, json{{"uiCount", 3}, {"dZStep", -2.0}}));
        const auto f = make(5, 3, 2, 4, 6, exp);
        nd2::Info in;
        std::string err;
        const bool ok = nd2::parse(f.data(), f.size(), in, err);
        check("T > Z file read", ok, err);
        if (ok) {
            check("size, components, rows", in.W == 5 && in.H == 3 && in.comp == 2 && in.widthBytes == 24 && in.bitsSignificant == 12 && in.sequenceCount == 6);
            check("channel names", in.channels.size() == 2 && in.channels[0] == "GCaMP" && in.channels[1] == "DsRed2");
            check("calibration and objective", in.umPerPx == 0.75 && in.objective == "LWD 16x 0.80W DIC N2");
            check("loops T > Z, Z step", in.loops == "TZ" && in.loopCounts.size() == 2 && in.loopCounts[1] == 3 && in.zStepUm == 2.0, in.loops);
            bool px = in.frameOffset.size() == 6 && in.frameMs.size() == 6;
            for (int k = 0; px && k < 6; ++k) {
                const uint8_t* p = f.data() + in.frameOffset[size_t(k)];
                uint16_t v = 0;
                std::memcpy(&v, p + 2 * 24 + (4 * 2 + 1) * 2, 2);  // y 2, x 4, component 1
                px = v == 1000 * k + 100 + 24 && std::abs(in.frameMs[size_t(k)] - (33.3 * k + 5)) < 1e-9 && in.frameOffset[size_t(k)] % 4096 == 0;
            }
            check("frames: times, pixels, 4 KB aligned", px);
        }
    }
    {  // Z alone, 1 channel, NE time loop alone, no experiment
        nd2::Info in;
        std::string err;
        auto f = make(4, 4, 1, 0, 5, loop(4, json{{"uiCount", 5}, {"dZStep", 1.5}}));
        check("Z stack", nd2::parse(f.data(), f.size(), in, err) && in.loops == "Z" && in.loopCounts[0] == 5 && in.zStepUm == 1.5, err);
        f = make(4, 4, 1, 0, 7, loop(8, json{{"uiCount", 61}}));
        check("NE time loop: T from the frames", nd2::parse(f.data(), f.size(), in, err) && in.loops == "T" && in.loopCounts[0] == 0 && in.frameOffset.size() == 7, err);
        f = make(4, 4, 1, 0, 1, json());
        check("one image, no experiment", nd2::parse(f.data(), f.size(), in, err) && in.loops.empty() && in.frameOffset.size() == 1, err);
        f = make(4, 4, 1, 0, 2, json(), 2, false);
        check("not calibrated: no pixel size", nd2::parse(f.data(), f.size(), in, err) && in.umPerPx == 0, err);
    }
    {  // An NE time loop with a Z loop in its phases, a width that overflowed the row check,
       // experiment metadata there but not readable
        nd2::Info in;
        std::string err;
        const json z3 = loop(4, json{{"uiCount", 3}, {"dZStep", 2.0}});
        json phase = json::object(), next = json::object(), sub = json::object();
        next[""] = json::array({z3});
        phase["ppNextLevelEx"] = next;
        sub[""] = json::array({phase});
        json ne = json::object();
        ne["eType"] = 8;
        ne["uLoopPars"] = json{{"uiCount", 2}};
        ne["uLoopPars"]["pSubLoops"] = sub;
        ne["uiNextLevelCount"] = 0;
        auto f = make(4, 4, 1, 0, 6, ne);
        check("NE time loop's phase with Z (pSubLoops)", nd2::parse(f.data(), f.size(), in, err) && in.loops == "TZ" && in.loopCounts[1] == 3, err + " " + in.loops);
        json phaseNamed = json::object(), subNamed = json::object(), nextNamed = json::object();
        nextNamed["i0000000000"] = z3;
        phaseNamed["ppNextLevelEx"] = nextNamed;
        subNamed["i0000000000"] = phaseNamed;
        json neNamed = json::object();
        neNamed["eType"] = 8;
        neNamed["uLoopPars"] = json{{"uiCount", 2}};
        neNamed["uLoopPars"]["pSubLoops"] = subNamed;
        f = make(4, 4, 1, 0, 6, neNamed);
        check("the same with named members", nd2::parse(f.data(), f.size(), in, err) && in.loops == "TZ", err + " " + in.loops);
        {
            std::vector<nd2::Chunk> ch;
            ch.push_back({"ImageAttributesLV!", nd2::encodeLv("SLxImageAttributes", json{{"uiWidth", 268435457}, {"uiWidthBytes", 2}, {"uiHeight", 4},
                                                                                         {"uiComp", 1}, {"uiBpcInMemory", 16}, {"uiSequenceCount", 1},
                                                                                         {"eCompression", 2}, {"ePixelType", 1}})});
            ch.push_back({"ImageDataSeq|0!", std::vector<uint8_t>(8 + 8, 0)});
            f = nd2::writeFile(ch);
            check("width out of range refused", !nd2::parse(f.data(), f.size(), in, err), err);
        }
        const std::vector<uint8_t> compressed{76, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        f = make(4, 4, 1, 0, 2, json(), 2, true, &compressed);
        check("compressed experiment refused", !nd2::parse(f.data(), f.size(), in, err), err);
        auto cut = nd2::encodeLv("SLxExperiment", loop(4, json{{"uiCount", 2}}));
        cut.resize(cut.size() / 2);
        f = make(4, 4, 1, 0, 2, json(), 2, true, &cut);
        check("experiment cut short refused", !nd2::parse(f.data(), f.size(), in, err), err);
        // Refused: one byte of an element, an empty chunk, phases with different loops, a count out of range
        const std::vector<uint8_t> oneByte{11}, empty;
        f = make(4, 4, 1, 0, 2, json(), 2, true, &oneByte);
        check("experiment of one byte refused", !nd2::parse(f.data(), f.size(), in, err), err);
        f = make(4, 4, 1, 0, 2, json(), 2, true, &empty);
        check("empty experiment refused", !nd2::parse(f.data(), f.size(), in, err), err);
        json pz = json::object(), pp = json::object(), nz = json::object(), np = json::object(), mixed = json::object();
        nz["i0000000000"] = z3, pz["ppNextLevelEx"] = nz;
        np["i0000000000"] = loop(2, json{{"uiCount", 2}}), pp["ppNextLevelEx"] = np;
        mixed["eType"] = 8;
        mixed["uLoopPars"] = json{{"uiCount", 2}};
        mixed["uLoopPars"]["pSubLoops"] = json{{"i0000000000", pz}, {"i0000000001", pp}};
        f = make(4, 4, 1, 0, 6, mixed);
        check("NE phases with different loops refused", !nd2::parse(f.data(), f.size(), in, err), err);
        json same = mixed;
        same["uLoopPars"]["pSubLoops"]["i0000000001"] = pz;
        f = make(4, 4, 1, 0, 6, same);
        check("NE phases with the same loops read", nd2::parse(f.data(), f.size(), in, err) && in.loops == "TZ", err);
        json pz2 = json::object(), nz2 = json::object();
        nz2["i0000000000"] = loop(4, json{{"uiCount", 3}, {"dZStep", 1.0}}), pz2["ppNextLevelEx"] = nz2;
        json steps = same;
        steps["uLoopPars"]["pSubLoops"]["i0000000001"] = pz2;
        f = make(4, 4, 1, 0, 6, steps);
        check("NE phases with other Z steps refused", !nd2::parse(f.data(), f.size(), in, err), err);
        f = make(4, 4, 1, 0, 2, loop(4, json{{"uiCount", 4000000000u}}));
        check("loop count out of range refused", !nd2::parse(f.data(), f.size(), in, err), err);
    }
    {  // refused
        nd2::Info in;
        std::string err;
        auto f = make(4, 4, 1, 0, 2, json(), 0);
        check("compressed frames refused", !nd2::parse(f.data(), f.size(), in, err), err);
        f = make(4, 4, 1, 0, 2, loop(2, json{{"uiCount", 2}}));
        check("multipoint refused", !nd2::parse(f.data(), f.size(), in, err), err);
        f = make(4, 4, 1, 0, 2, json());
        f.resize(f.size() - 40);
        check("no chunk map refused", !nd2::parse(f.data(), f.size(), in, err), err);
        std::vector<uint8_t> jp2(200, 0);
        const uint32_t m = 0x0C000000;
        std::memcpy(jp2.data(), &m, 4);
        check("JPEG 2000 kind refused", !nd2::parse(jp2.data(), jp2.size(), in, err), err);
    }
    if (argc > 1) {
        const auto f = make(5, 3, 2, 4, 6, loop(8, json{{"uiCount", 6}}));
        std::ofstream(argv[1], std::ios::binary).write(reinterpret_cast<const char*>(f.data()), std::streamsize(f.size()));
        std::printf("  wrote %s\n", argv[1]);
    }
    std::printf(g_fail ? "%d FAILED\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
