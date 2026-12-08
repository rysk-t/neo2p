// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// neo2p-view: the window for the recordings neo2p reads (recording.h: .dat + Config_*.txt, TIFFs, uncompressed Nikon
// ND2, Hamamatsu DCIMG). The earlier viewer brought over, on neo2p's library: what it computes
// (motion correction, the alignment to another day, projections, ROI traces, the TIFF export, the extraction) is the
// library's, and its files (_cached\, neo2p*\) are the ones neo2p.exe and the earlier viewer read and write.
// Read only: the recording's files are mapped with every kind of sharing allowed.
//
//   neo2p-view [PATH]            PATH = a .dat, a Config_*.txt, a .tif, a .nd2, a .dcimg or a folder; also dropped on
//                                the window
//   neo2p-view --extract PATH    the signal extraction window (s2p_gui.cpp); the main window opens it as its own process
//   neo2p-view --post PATH ...   the post-process window (s2p_post_gui.cpp)
//   neo2p-view --post-run RESULTS [SPEC.json] OUT    the post-process table without a window (s2p_headless.cpp)
//   neo2p-view --curate RESULTS SPEC.json [REPORT]   the curation's changes without a window (s2p_headless.cpp)
//   ... --screenshot OUT.png [SECONDS]   with any of the windows: the window as drawn SECONDS (3) after it started is
//                                written to OUT.png and the program ends (tests, the manual's pictures)
// The processing without a window (--run, --export, --align, --roi, --detect, --extract's files) is neo2p.exe's.
//
// A folder lists its recordings (or, if it has none, those of the folders in it, newest first). Shown: each plane
// (path) side by side, the channels merged or split; a slider (and play) for time and Z; the mean, SD or maximum over
// time or Z; the tiles of an XYZ-tiling put together on one canvas; a Z stack in 3D (volume3d.h).
#include <windows.h>  // macOS: mac/compat/windows.h
#ifdef _WIN32
#include <shellapi.h>
#endif

#include <cstdlib>
#include <cwchar>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "app_version.h"
#include "viewer_app.h"

#ifndef NEO2P_VIEW_VERSION  // CMakeLists.txt: the release's version and the commit's hash at configure time
#define NEO2P_VIEW_VERSION "v0"
#define NEO2P_VIEW_COMMIT "unknown"
#define NEO2P_VIEW_DIRTY 0
#endif
#ifndef NEO2P_BUILD_NOTE  // CMakeLists.txt: how it was built ("own build", "internal, MKL", ...)
#define NEO2P_BUILD_NOTE "own build"
#endif

using namespace neo2p::core;
using namespace viewer;

// The command line (argv, wide; freed with LocalFree) and the window's instance.
static int viewerMain(HINSTANCE hInst, int argc, LPWSTR* argv) {
    std::vector<std::wstring> a;  // the arguments, --screenshot taken out
    for (int i = 1; i < argc; ++i) {
        if (std::wstring(argv[i]) == L"--screenshot" && i + 1 < argc) {
            const std::wstring file = argv[++i];
            double after = 3;
            if (i + 1 < argc) {
                wchar_t* end = nullptr;
                const double s = std::wcstod(argv[i + 1], &end);
                if (end != argv[i + 1] && *end == 0 && s >= 0) after = s, ++i;
            }
            gui::screenshotAndExit(file, after);
            continue;
        }
        a.push_back(argv[i]);
    }
    LocalFree(argv);
    gui::setAppVersion("neo2p-view", NEO2P_VIEW_VERSION, NEO2P_VIEW_COMMIT, NEO2P_VIEW_DIRTY != 0, nullptr, NEO2P_BUILD_NOTE);  // title, log, versionLabel
    const size_t n = a.size();
    if (n > 1 && a[0] == L"--extract") return s2pview::runWindow(hInst, a[1], std::vector<fs::path>(a.begin() + 2, a.end()));
    if (n > 1 && a[0] == L"--preprocess") return s2pview::runPreprocessWindow(hInst, a[1], std::vector<std::wstring>(a.begin() + 2, a.end()));
    if (n > 1 && a[0] == L"--post") return s2pview::runPostWindow(hInst, a[1], std::vector<std::wstring>(a.begin() + 2, a.end()));
    if (n > 2 && a[0] == L"--post-run")
        return s2pview::postHeadless(a[1], n > 3 ? fs::path(a[2]) : fs::path(), n > 3 ? fs::path(a[3]) : fs::path(a[2]));
    if (n > 2 && a[0] == L"--curate") return s2pview::curateHeadless(a[1], a[2], n > 3 ? fs::path(a[3]) : fs::path());
    fs::path start;
    std::vector<fs::path> more;  // neo2p-view A B ...: joined in time
    if (n > 0) start = a[0];
    for (size_t k = 1; k < n; ++k) more.push_back(fs::path(a[k]));
    gui::AppOptions opt;
    opt.className = L"neo2p_view";
    opt.title = L"neo2p-view: viewer for recordings";
    opt.width = 1400;
    opt.japanese = true;
    opt.acceptFiles = true;
    std::unique_ptr<ViewerApp> app;
    return gui::run(
        hInst, opt, [&](float) { app = std::make_unique<ViewerApp>(start, more); }, [&](float s) { app->frame(s); },
        [&] { app.reset(); });
}

#ifdef _WIN32
int WINAPI wWinMain(HINSTANCE hInst, HINSTANCE, PWSTR, int) {
    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    return viewerMain(hInst, argc, argv);
}
#else
// macOS: the arguments as UTF-8 (the shell's command line), made wide as on Windows. LocalFree (mac/
// compat: free) frees the array; the strings stay for the program's life.
int main(int argc, char** argv) {
    LPWSTR* wargv = static_cast<LPWSTR*>(std::malloc(sizeof(LPWSTR) * size_t(argc > 0 ? argc : 1)));
    for (int i = 0; i < argc; ++i) {
        const std::wstring w = wideFromUtf8(argv[i]);
        wargv[i] = static_cast<LPWSTR>(std::malloc((w.size() + 1) * sizeof(wchar_t)));
        std::wmemcpy(wargv[i], w.c_str(), w.size() + 1);
    }
    return viewerMain(nullptr, argc, wargv);
}
#endif
