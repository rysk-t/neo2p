// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// DCIMG files (dcimg.h, 2026-11-19): files made here in the layout of the lab's ORCA-Fusion recordings read back: size,
// frames, each frame's pixels, count and time, the camera's 4 marked pixels put back from the footer (only where they
// are the mark), the HCImage text's values; a file cut short read to its last whole frame; refused: another version,
// another pixel type, padded rows, not a DCIMG.
// With a path, also writes that file (12 frames of 7 x 5) for the earlier viewer's --check. With --real FILE, reads a real
// recording: its layout, its frames' counts one after another, and the 4 pixels put back against their row's next 4.
//
//   neo2p_dcimg_test [OUT.dcimg]          exit code 0 if every check passes
//   neo2p_dcimg_test --write OUT.dcimg W H FRAMES   only that file (pixel (k, y, x) = 1000 k + 10 y + x + 1)
//   neo2p_dcimg_test --real FILE.dcimg
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "dcimg.h"

#ifdef _WIN32
#include <windows.h>
#endif

static int g_fail = 0;
static void check(const std::string& name, bool ok, const std::string& detail = "") {
    std::printf("  %s  %s  %s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.c_str());
    if (!ok) ++g_fail;
}

static uint16_t pixel(int k, int y, int x) { return uint16_t(1000 * k + 10 * y + x + 1); }

static const char* kText =
    "Created by Hamamatsu Inc.\r\n\r\n[ CALIBRATION ]\r\ntitle = Default\r\n\r\n[ CAPTURE DEVICE ]\r\n Camera Type = D_CAM\r\n"
    " Camera Name = C14440-20UP S/N: 000000\r\n Binning = 4\r\n\r\n[ CAPTURE SETTINGS ]\r\n Exposure1 = 0.025003 s\r\n"
    "Created by Hamamatsu Inc.\r\n";

static int real(const char* path) {
#ifdef _WIN32
    HANDLE f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (f == INVALID_HANDLE_VALUE) return std::printf("cannot open %s\n", path), 2;
    LARGE_INTEGER size{};
    GetFileSizeEx(f, &size);
    HANDLE m = CreateFileMappingW(f, nullptr, PAGE_WRITECOPY, 0, 0, nullptr);
    auto* data = m ? static_cast<uint8_t*>(MapViewOfFile(m, FILE_MAP_COPY, 0, 0, 0)) : nullptr;
    if (!data) return std::printf("cannot map %s\n", path), 2;
    dcimg::Info in;
    std::string err;
    check("parse", dcimg::parse(data, uint64_t(size.QuadPart), in, err), err);
    std::printf("  %d x %d, %d / %d frames, stride %llu, footer %llu, mark at %lld\n", in.W, in.H, in.frames, in.declared,
                (unsigned long long)in.stride, (unsigned long long)in.footerBytes, (long long)in.markAt);
    int jumps = 0;
    for (int k = 1; k < in.frames; ++k) jumps += dcimg::frameCount(data, in, k) != dcimg::frameCount(data, in, k - 1) + 1;
    std::printf("  frame counts jump %d time(s)%s\n", jumps, jumps ? " (frames the camera dropped)" : "");
    const double t0 = dcimg::frameSeconds(data, in, 0), t1 = dcimg::frameSeconds(data, in, in.frames - 1);
    std::printf("  %.3f s, %.3f frames/s\n", t1 - t0, in.frames > 1 ? (in.frames - 1) / (t1 - t0) : 0.0);
    // The 4 put back against the next 4 of their row: the mean differences over up to 2000 frames, as against the
    // difference of those next 4 with the 4 after them (pixels side by side differ about as much).
    double dFix = 0, dNext = 0;
    int n = 0, marked = 0;
    for (int k = 0; k < in.frames && n < 2000; k += std::max(1, in.frames / 2000), ++n) {
        uint8_t* mark = data + dcimg::markAt(in, k);
        marked += dcimg::fix(mark, data + dcimg::footerAt(in, k));
        const auto* p = reinterpret_cast<const uint16_t*>(mark);
        for (int i = 0; i < 4; ++i) dFix += std::fabs(double(p[i]) - p[i + 4]), dNext += std::fabs(double(p[i + 4]) - p[i + 8]);
    }
    check("every frame marked", marked == n, std::to_string(marked) + " / " + std::to_string(n));
    check("the 4 put back are like their neighbours", dFix < 2 * dNext + 4 * n,
          "mean |put back - next| " + std::to_string(dFix / (4 * n)) + ", |next - after| " + std::to_string(dNext / (4 * n)));
    const std::string t = dcimg::text(data, uint64_t(size.QuadPart), in);
    std::printf("  camera %s, binning %s, exposure %s\n", dcimg::value(t, "Camera Name").c_str(), dcimg::value(t, "Binning").c_str(),
                dcimg::value(t, "Exposure1").c_str());
    std::printf(g_fail ? "FAILED: %d\n" : "ALL PASS\n", g_fail);
    return g_fail ? 1 : 0;
#else
    (void)path;
    return std::printf("--real: Windows only\n"), 2;
#endif
}

int main(int argc, char** argv) {
    if (argc > 2 && std::string(argv[1]) == "--real") return real(argv[2]);
    if (argc > 5 && std::string(argv[1]) == "--write") {  // a file of W x H, F frames only (for the earlier viewer's checks)
        const std::vector<uint8_t> b = dcimg::writeFile(std::atoi(argv[3]), std::atoi(argv[4]), std::atoi(argv[5]), pixel, 1766036000u, 0.025, kText);
        std::ofstream o(argv[2], std::ios::binary);
        o.write(reinterpret_cast<const char*>(b.data()), std::streamsize(b.size()));
        return o.flush() ? 0 : 1;
    }
    const int W = 7, H = 5, F = 12;
    const std::vector<uint8_t> file = dcimg::writeFile(W, H, F, pixel, 1766036000u, 0.025, kText);
    dcimg::Info in;
    std::string err;
    check("parse", dcimg::parse(file.data(), file.size(), in, err), err);
    check("size", in.W == W && in.H == H && in.frames == F && in.declared == F && in.sessions == 1);
    check("mark found at the first pixel", in.markAt == 0, std::to_string(in.markAt));
    bool counts = true, times = true, pixels = true, unmarked = true;
    std::vector<uint8_t> copy = file;
    for (int k = 0; k < F; ++k) {
        counts = counts && dcimg::frameCount(file.data(), in, k) == uint32_t(k);
        times = times && std::fabs(dcimg::frameSeconds(file.data(), in, k) - (1766036000.0 + 0.025 * k)) < 2e-6;
        uint8_t* mark = copy.data() + dcimg::markAt(in, k);
        unmarked = unmarked && dcimg::fix(mark, copy.data() + dcimg::footerAt(in, k));
        const auto* p = reinterpret_cast<const uint16_t*>(copy.data() + in.first + uint64_t(k) * in.stride);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) pixels = pixels && p[y * W + x] == pixel(k, y, x);
    }
    check("frame counts", counts);
    check("frame times", times);
    check("marks put back", unmarked);
    check("pixels (with the 4 put back)", pixels);
    check("put back once only", !dcimg::fix(copy.data() + dcimg::markAt(in, 0), copy.data() + dcimg::footerAt(in, 0)));
    const std::string t = dcimg::text(file.data(), file.size(), in);
    check("text", dcimg::value(t, "Camera Name") == "C14440-20UP S/N: 000000" && dcimg::value(t, "Binning") == "4" &&
                      dcimg::value(t, "Exposure1") == "0.025003 s" && dcimg::value(t, "Camera") == "",
          dcimg::value(t, "Camera Name"));

    // Frame 0 without the mark (its 4 pixels as they are): the mark found in frame 1.
    {
        std::vector<uint8_t> b = file;
        dcimg::fix(b.data() + dcimg::markAt(in, 0), b.data() + dcimg::footerAt(in, 0));
        dcimg::Info c;
        const bool ok = dcimg::parse(b.data(), b.size(), c, err);
        check("mark found past an unmarked frame 0", ok && c.markAt == 0, std::to_string(c.markAt));
    }
    // No marks, and 0, 65535, 0, 65535 at row 2's start of frame 0 only: not taken for a mark.
    {
        std::vector<uint8_t> b = file;
        for (int k = 0; k < F; ++k) dcimg::fix(b.data() + dcimg::markAt(in, k), b.data() + dcimg::footerAt(in, k));
        const uint16_t pattern[4] = {0, 65535, 0, 65535};
        std::memcpy(b.data() + in.first + 2 * W * 2, pattern, 8);
        dcimg::Info c;
        const bool ok = dcimg::parse(b.data(), b.size(), c, err);
        check("pixels like the mark in one frame: no mark", ok && c.markAt < 0, std::to_string(c.markAt));
    }
    // Cut short in frame 9's pixels: frames 0 .. 8.
    {
        dcimg::Info c;
        const uint64_t cut = in.first + 9 * in.stride + 10;
        const bool ok = dcimg::parse(file.data(), cut, c, err);
        check("cut short: whole frames", ok && c.frames == 9 && c.declared == F, std::to_string(c.frames));
    }
    // Refused.
    const auto refused = [&](const std::string& name, size_t at, uint32_t v) {
        std::vector<uint8_t> b = file;
        std::memcpy(b.data() + at, &v, 4);
        dcimg::Info c;
        std::string e;
        check(name, !dcimg::parse(b.data(), b.size(), c, e), e);
    };
    refused("version 7 refused", 8, 7);
    refused("pixel type 1 refused", 0x200 + 0x40, 1);
    refused("padded rows refused", 0x200 + 0x50, W * 2 + 2);
    refused("bytes between pixels and footer refused", 0x200 + 0x74, uint32_t(in.stride + 16));
    refused("not a DCIMG", 0, 0x12345678);
    {
        dcimg::Info c;
        check("too short refused", !dcimg::parse(file.data(), in.first + 4, c, err), err);
    }

    if (argc > 1) {
        std::ofstream o(argv[1], std::ios::binary);
        o.write(reinterpret_cast<const char*>(file.data()), std::streamsize(file.size()));
        check("written", bool(o.flush()), argv[1]);
    }
    std::printf(g_fail ? "FAILED: %d\n" : "ALL PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
