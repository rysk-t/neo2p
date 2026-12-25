// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// neo2p: two-photon offline processing on the command line (commands.h): the earlier viewer's console
// commands without its window, and the pipeline (stages 2 and 3):
//
//   neo2p --export PATH OUT.tif [options]   the window's Export to TIFF, with the Export block's items given explicitly
//   neo2p --align PATH REF OUT              aligned to the reference day REF
//   neo2p --roi PATH OUT X,Y[;X,Y...] [--um D] [--plane P]   ROIs' traces
//   neo2p --run PATH OUTDIR [options]       the pipeline (pipeline.h): motion correction, mean / max images, the binned
//                                          movie in one read; the cells (detection, F / Fneu, spks, iscell)
//   neo2p --detect BINNED.npy OUTDIR [options]          the detection alone
//   neo2p --extract STAT.json MOVIE OUTDIR [options]    the cells' traces from given ROIs on a registered movie
//   neo2p --info PATH [OUT.json]            what a recording is, as JSON
//   neo2p --frames PATH OUT.npy [options]   its frames as a .npy
//   neo2p --deconvolve F.npy FNEU.npy OUTDIR --fs HZ --tau S    the spikes of traces
//   neo2p --post-run RESULTS [SPEC.json] OUT    a finished run's post-process table
//   neo2p --corr-map PATH OUT.npy --from RUNDIR --roi I    a ROI's correlation map over a finished run's frames
//   neo2p --cluster-map TRACES.npy OUT.json [options]       traces' rows grouped, as the post-process window's Cluster map
//
// Results and errors go to OUT.txt (--run: OUTDIR/run.txt); the exit code is 0 on success.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "commands.h"
#include "deepcad_process.h"

#ifndef NEO2P_VIEW_VERSION  // CMakeLists.txt: the release's version and the commit's hash, and how it was built
#define NEO2P_VIEW_VERSION "v0"
#define NEO2P_VIEW_COMMIT "unknown"
#endif
#ifndef NEO2P_BUILD_NOTE
#define NEO2P_BUILD_NOTE "own build"
#endif

namespace fs = std::filesystem;
using namespace neo2p::core::vproc;

namespace {

// Where a tiling's tiles go: the defaults (+X, +Y, no scale or rotation).
ImageAxes rigImageAxes() { return ImageAxes{}; }

}  // namespace

static int neo2pMain(int argc, wchar_t** argv) {
    if (argc == 2 && (std::wstring(argv[1]) == L"--version" || std::wstring(argv[1]) == L"-v")) {  // (2026-11-30)
        const std::string note = NEO2P_BUILD_NOTE;
        const auto child=neo2p::preprocess::deepCadExe();
        const char* optional=child.empty()?"":" (DeepCAD child found; CUDA runtime not checked)";
        std::printf("neo2p %s (%s)%s%s\n", NEO2P_VIEW_VERSION, NEO2P_VIEW_COMMIT, note.empty() ? "" : (" (" + note + ")").c_str(),optional);
        return 0;
    }
    int code = 0;
    if (runCommand(argc, argv, rigImageAxes, code)) return code;
    std::fputs("neo2p --export PATH OUT.tif [options] | --align PATH REF OUT | --roi PATH OUT X,Y[;X,Y...] [--um D] [--plane P]\n"
               "     | --run PATH OUTDIR [options] | --detect BINNED.npy OUTDIR [options] | --extract STAT.json MOVIE OUTDIR [--valid mask.npy] [options]\n"
               "       --run preprocessing: [--scan none|auto|file] [--scan-kernel short|long] [--preprocess none|recommended|file SETTINGS.json] [--denoise-method none|wiener|mp-hard|optimal|xy-gaussian|xy-median|time-gaussian|time-median|gat-<method>|deepcad-rt] [--denoise-scope detect|extract|both|none (signal = both)] [--deepcad-profile eval|official] [--deepcad-model DIR] [--deepcad-device cuda|cpu]\n"
               "       CPU requires allow_cpu: true in neo2p_deepcad.yaml beside the child; CPU training is extremely slow, no fallback.\n"
               "       --run DeepCAD training: [--deepcad-patch-t N] [--deepcad-patch-xy N] [--deepcad-batch-size N] [--deepcad-epochs N] [--deepcad-steps-per-epoch N] [--deepcad-val-frac R] [--deepcad-val-batches N] [--deepcad-lr R] [--deepcad-seed N] [--deepcad-ram-gb GiB] [--deepcad-checkpoint last|best]\n"
               "       --run: [--progress] (for a program driving neo2p: progress lines on stderr; the line cancel on stdin stops the run)\n"
               "       --run / --detect: [--max-iterations N] (default 20000)\n"
               "       --run / --detect: [--detector neosoma|suite2p|neosoma-cnn|neosoma-residual-cnn] (default neoSoma, beta) [--soma-threshold Z] [--soma-polarity auto|bright|dark|both] [--soma-wand|--no-soma-wand] (wand on by default)\n"
               "       --run / --detect: [--soma-wand-grow] (neoSoma only, allow Magic wand to expand masks at supported outer edges)\n"
               "       --run / --detect: neoSoma CNN 1.0 Light (--detector neosoma-cnn) [--cnn-device auto|cpu|gpu] [--cnn-wand|--no-cnn-wand] (wand on by default, auto tries OpenCL then CPU)\n"
               "       --run / --detect: [--cnn-match-diameter|--no-cnn-match-diameter] (neoSoma CNN 1.0 Light and Max, off by default: resample the bins so that --diameter becomes the 12 px reference diameter (the product default), factor 12/diameter limited to 0.5-3, none within 5% of 1; not with --auto)\n"
               "       --run / --detect: neoSoma CNN 1.0 Max --detector neosoma-residual-cnn [--cnn-weights FILE.n2pm] [--cnn-device cpu|gpu|auto] (default cpu, GPU uses OpenCL encoder, auto allows CPU fallback)\n"
               "       --run / --detect: --cnn-weights-sha256 HEX checks the expected Max file digest\n"
               "       --run / --detect: [--max-model max-1.0|max-1.0n|max-1.1ribo-beta] (neoSoma CNN 1.0 Max, default max-1.0; max-1.0n: the same network, weights trained with added noise, built-in only; max-1.1ribo-beta: experimental, chooses its own magnification, no --cnn-match-diameter)\n"
               "       --run / --detect: Cellpose-SAM --detector cellpose-sam (alone) | max-cellpose-sam (neoSoma CNN 1.0 Max's ROIs, then the masks of Cellpose-SAM that are not the same cells) | suite2p-cellpose-sam (the same after Suite2p)\n"
               "       --run / --detect: [--cellpose-image mean|enhanced|max] (the image Cellpose-SAM reads: mean image, enhanced mean image or maximum projection; default mean) [--cellpose-model FILE] (a copy of cpsam_v2 on this PC) [--cellpose-download yes|no] (default yes: the model file, 1.23 GB, is downloaded once into the user's folder; no image is sent)\n"
               "       --detect: --cnn-diagnostics saves Max input planes and standard-grid stages as .npy files\n"
               "       --run / --detect: [--soma-multiscale|--no-soma-multiscale] (neoSoma and neoSoma CNN 1.0 Light, on by default, review candidates at +/-15% diameter)\n"
               "       --run / --extract: --classifier FILE|builtin:suite2p|builtin:neosoma|builtin:neosoma-cnn\n"
               "       --detect: --cnn-extra-candidates keeps a wider set for --extract --classifier builtin:neosoma-cnn\n"
               "     | --info PATH [OUT.json] | --frames PATH OUT.npy [--plane K] [--z Z] [--t A:B[:STEP]] [--valid VALID.npy] [--from OUTDIR] [--progress]\n"
               "       --info / --frames: [--join PATH]... [--depth N] [--planes-by-frame N] (as --run's); the frames as neo2p reads them (int16), not motion-corrected\n"
               "       --frames --from OUTDIR: a finished run's frames of its plane K instead, motion-corrected as that run read them (PATH: its recording)\n"
               "       --extract STAT.json PATH OUTDIR --from RUNDIR [--plane K] [--join PATH]: the traces over a finished run's frames, as --run extracts them (PATH: its recording)\n"
               "     | --deconvolve F.npy FNEU.npy OUTDIR --fs HZ --tau S [--neucoeff C] [--win-baseline S] [--sig-baseline N] [--threads N]\n"
               "     | --post-run RESULTS [SPEC.json] OUT (a finished run's post-process table: OUT/traces.npy, rows.csv, settings.json)\n"
               "     | --corr-map PATH OUT.npy --from RUNDIR --roi I [--plane K] [--stat STAT.json] [--info INFO.json] [--data-bin] [--join PATH]... [--threads N] [--progress]\n"
               "       (a ROI's correlation map over a finished run's frames, every plane of its recording PATH; --data-bin: the run's data.bin when PATH is not there)\n"
               "     | --cluster-map TRACES.npy OUT.json [--method kmeans|rastermap] [--clusters K]\n"
               "       (the rows of TRACES (float32, rows x frames) grouped as the post-process window's Cluster map: each row's label and position in OUT.json)\n"
               "     | --scan-estimate PATH OUTDIR [--frames N] [--tiff-count N] [--uniform] [--z N] [--first-scan-ordinal N]\n"
               "       [--scan-bidirectional [auto|no] [--scan-forward even|odd] [--scan-fill F|auto]] [--scan-kernel short|long] [--phase-only] [--suite2p-bidiphase N]\n"
               "     | --denoise-test IN OUTDIR [--method none|wiener|mp-hard|optimal] [--image H,W] [--patch N] [--chunk N] [--overlap N] [--valid mask.npy]\n"
               "     | --version\n"
               "  (neo2p/src/commands.h; results in OUT.txt, OUTDIR/run.txt)\n",
               stderr);
    return 2;
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) { return neo2pMain(argc, argv); }
#else
// macOS: the arguments as UTF-8 (the shell's command line), made wide as on Windows (as the window's main.cpp).
int main(int argc, char** argv) {
    std::vector<std::wstring> w(size_t(argc > 0 ? argc : 0));
    std::vector<wchar_t*> wargv(size_t(argc > 0 ? argc : 0) + 1, nullptr);
    for (int i = 0; i < argc; ++i) w[size_t(i)] = wideFromUtf8(argv[i]), wargv[size_t(i)] = w[size_t(i)].data();
    return neo2pMain(argc, wargv.data());
}
#endif
