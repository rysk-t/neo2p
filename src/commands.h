// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The neo2p tool's console commands on a recording:
//
//   --export PATH OUT.tif [--paths N,N..] [--mc none|rigid|nonrigid|file|PATH] [--mc-interpolation bilinear|bicubic] [--mc-block N] [--mc-block-um] [--mc-method neo2p|suite2p]
//       [--mc-whiten P] [--mc-sigma S] [--mc-ref first|spread] [--mc-channel C] [--mc-passes N] [--align file]
//       [--median X,Y,Z] [--gauss X,Y,Z] [--proj mean,std,max] [--proj-axis t|z] [--interp x|y] [--subtract-offset]
//       [--subtract-pixel-min] [--planes-by-frame N]   the window's Export to TIFF, with the Export block's items given explicitly (nothing applied unless
//       asked; exportCheck)
//   --align PATH REF OUT   aligned to the reference day REF as the window's Align does (alignCheck)
//   --roi PATH OUT X,Y[;X,Y...] [--um D] [--plane P] [--planes-by-frame N]   ROIs' traces (roiCheck)
//   --run PATH OUTDIR [options]   neo2p's pipeline (runCheck, pipeline.h): one read, then the cells
//   --detect BINNED.npy OUTDIR [options]          the detection alone (detectCheck)
//   --extract STAT.json MOVIE OUTDIR [options]    stage 3 from the ROIs on, over a registered movie (extractCheck)
//   --scan-estimate PATH OUTDIR [--frames N] [--tiff-count N] [--uniform] [--z N] [--scan-kernel short|long]   experimental raw scan diagnostics only
//   --denoise-test IN OUTDIR [--method none|wiener|mp-hard|optimal] [--image H,W] [--valid mask.npy]
//       [--patch N] [--stride N] [--chunk N] [--overlap N] [--pairs N] [--threads N] [--bin N]
//       [--z N] [--channel N] [--subtract-ad-zero] [--zero-filled] [--own]  independent Step 8 experiment
//       [--whiten global|parity|motion-analytic|motion-grouped|patch-analytic|patch-grouped]
//       [--motion-shifts T_YX.npy | --motion-table motion.json] [--motion-plane N] [--motion-lane N]
//       [--motion-bins N] [--min-group-pairs N]  experimental local noise models (LLR only)
//       [--motion-rigid-only]  patch model ablation: use the rigid shift, not the interpolated nonrigid field
#pragma once

#include <array>
#include <filesystem>
#include <optional>
#include <functional>
#include <string>
#include <vector>

#include "mosaic.h"
#include "recording_process.h"

namespace neo2p::core::vproc {

// Where a tiling's tiles go (rig.yaml's stage image axes, read by the program; the library does not read rig.yaml).
using RigAxes = std::function<ImageAxes()>;

int scanEstimateCheck(const std::filesystem::path& path, const std::filesystem::path& out, int argc, wchar_t** argv, int first);
int denoiseTestCheck(const std::filesystem::path& input, const std::filesystem::path& out, int argc, wchar_t** argv, int first);

// --export's options, the Export block's: nothing applied unless asked.
struct ExportArgs {
    std::vector<int> paths;  // empty = every path
    int mc = 0, mcBlock = 0;  // the motion correction: 0 none, 1 rigid, 2 nonrigid (measured), 3 <name>_motion.json
    std::optional<motion::Interpolation> interpolation;
    std::filesystem::path mcFile;
    bool mcBlockUm = false;   // --mc-block-um: the nonrigid blocks about square on the sample (MotionOptions::setBlock)
    int mcMethod = -1;        // --mc-method: 0 neo2p, 1 suite2p (MotionOptions::suite2p); -1 not given
    double mcWhiten = -1, mcSigma = -1;  // --mc-whiten / --mc-sigma (MotionOptions); -1 not given
    int mcRef = -1;                      // --mc-ref: 0 first, 1 spread (MotionOptions::spreadRef); -1 not given
    int mcPasses = 0;                    // --mc-passes (MotionOptions::passes); 0 not given
    int mcChannel = -1;                  // --mc-channel: the channel registered (MotionOptions::channel); -1 all summed
    int mcMaxRigid = 0, mcMaxBlock = 0;  // --mc-max-rigid / --mc-max-block px (MotionOptions::maxRigid / maxBlock); 0 not given
    bool align = false;                  // --align file: <name>_align.json applied
    ViewProc filters;         // median / gauss and their sizes
    std::vector<int> projs;   // --proj mean,std,max: 1 mean, 3 std, 2 max (none: the frames)
    int axis = -1;            // over 0 time, 1 Z, -1 the recording's (time if it has one)
    int aspect = 0;           // --interp x|y: square pixels (ExportOptions::aspect)
    bool subtractPixelMin = false;  // --subtract-pixel-min: F - Fmin per pixel (ExportOptions::pixelMin)
    int planesByFrame = 0;    // --planes-by-frame N: the frames cycle through N planes (openEntry); 0 as <name>_planes_by_frame.json says
    bool subtractOffset = false;
    std::string bad;          // what could not be read
};
// --export's options from argv[first] on.
ExportArgs parseExportArgs(int argc, wchar_t** argv, int first);

// --export PATH OUT.tif [options]: the window's Export to TIFF without a window, with the Export block's items given explicitly
// (2026-10-25: nothing applied unless asked; an option that cannot go on the recording is an error). --paths: the paths
// (from 0; all if not given); the tiles put together for a tiling. --mc: the motion correction measured (every path; its
// shifts to OUT_motion.json, what was measured to OUT.txt; --mc-block: the nonrigid blocks' side, px, 128 if not given;
// --mc-block-um: that side the longer one, the other made so that the blocks are about square on the sample (from the
// recording's pixel size; an error when it does not give one);
// --mc-method: neo2p's own measurement (the default) or suite2p's, for comparing, 2026-10-25; --mc-whiten 0 .. 1 /
// --mc-sigma px: the correlation's whitening and smoothing, 1 / 3 if not given (1.15 before 2026-10-26); --mc-ref
// first|spread: a time series' reference from its first 50 frames (as before 2026-10-26) or from frames spread over it
// (the default); --mc-max-rigid N (1 .. 250) / --mc-max-block N (1 .. 60, nonrigid): how far the rigid shift and each
// block's beyond it are searched, px, 40 / 6 if not given, not with --mc-method suite2p (2026-11-09)); or read
// from the recording's <name>_motion.json (file), and applied. --align file: aligned to the
// reference day by the recording's <name>_align.json (after the motion correction). --mc-channel C: the channel (from 0)
// registered, else every one summed and, with time-multiplex, the direct and the delayed lanes each by itself (as the
// window); --mc-passes N: the measurement repeated on what was left (1 .. 8). --median / --gauss: the 3D filters on a Z
// stack; --proj: the mean / std (n - 1) / max (one or several, comma-separated: several each to OUT_<mean|std|max>.tif,
// made in one pass; max over time from each pixel's median of 5 frames) over time (at every Z) or over Z (at every t;
// --proj-axis, time if the recording has it); --interp x|y: square pixels (x or y resampled); --subtract-offset: int16
// with the AD zero taken off; --subtract-pixel-min: each pixel's least value over the recording taken off it (F - Fmin,
// uint16; measured first, one more pass over the recording; not on a Std, not with --subtract-offset's int16, not on
// tilings). A DCIMG's values are the camera's counts halved (OUT.txt says so). --planes-by-frame N: a time series (TIFF, ND2) whose frames cycle through N focuses read as
// N planes (frame t * N + k is plane k of t; 2 .. 8), else what <name>_planes_by_frame.json in _cached says (1: not split
// even then). Frames the acquisition software filled with zeros (frames.csv) are written as zeros and listed in
// OUT_missing.csv; anything measured leaves them out. OUT.txt says what was applied.
int exportCheck(const std::filesystem::path& path, const std::filesystem::path& out, const ExportArgs& a, const RigAxes& rigAxes);

// --align PATH REF OUT: the recording PATH opens to aligned to the reference day's recording or
// image REF as the window's Align does (each with its own <name>_motion.json when there): OUT_align.json (what the
// window keeps as <name>_align.json), OUT.txt (per path: the rotation, the centre's shift, the patches kept, the means'
// correlation before / after) and OUT.tif (per path: the reference's mean, this day's, this day's aligned, each
// scaled to its 0.1 .. 99.9 percentiles, for looking at).
int alignCheck(const std::filesystem::path& path, const std::filesystem::path& refPath, const std::filesystem::path& out);

// --roi PATH OUT X,Y[;X,Y...] [--um D] [--plane P]: ROIs at those image pixels (D µm across, 10 by
// default) on plane P of the recording PATH opens to, traced as the window traces them (along time, or
// along Z for a Z stack; no motion correction): OUT.csv (the axis - seconds, frames or µm - then every
// ROI's channels) and OUT.txt (what was read, each trace's range). planesByFrame: as --export's. For tests and for
// traces where no screen is (ssh).
int roiCheck(const std::filesystem::path& path, const std::filesystem::path& out, const std::vector<std::array<float, 2>>& points,
             double um, int plane, int planesByFrame = 0);

// --run PATH OUTDIR [--planes K,K..] [--paths N,N..] [--channel C] [--mc none|rigid|nonrigid|file|PATH] [--mc-interpolation bilinear|bicubic] [--mc-block N] [--mc-block-um]
//     [--mc-method neo2p|suite2p] [--mc-whiten P] [--mc-sigma S] [--mc-ref first|spread] [--mc-passes N]
//     [--mc-channel C] [--mc-max-rigid N] [--mc-max-block N] [--xbin N] [--margins T,B,L,R] [--detect-area X,Y,X,Y,...] [--tau S] [--fs HZ] [--nbins N] [--bin N] [--keep-binned] [--movie]
//     [--data-bin] [--rois FILE] [--threads N] [--no-cells] [--denoise|--no-denoise] [--high-pass N] [--diameter D] [--spatial-scale N] [--optimize]
//     [--threshold S] [--connected] [--classifier FILE] [--preset rcamp3|jgcamp7f] [--min-size UM] [--auto] [--planes-by-frame N]
//     [--detector suite2p|lccd|hybrid|neosoma] [--lccd-threshold Z] [--soma-threshold Z] [--soma-polarity auto|bright|dark|both]
// neoSoma is the default. LCCD finds active somas in time blocks, and Hybrid adds distinct LCCD masks to the Suite2p results.
// neoSoma uses anatomy, pooled activity and coherent rings. Auto switches to radial contours on dark-dominant images.
// LCCD and neoSoma thresholds default to 3.5. neoSoma uses diameter (outer size) and tau/bin duration.
// --classifier builtin:neosoma selects the default Neurofinder model for neoSoma detections.
// --optimize searches the selected detector:
// --optimize-trials N (at most N trials per detector, the current settings first; 0, the default: all), --optimize-bins N
// (at most N bins searched, 2 or more, a contiguous run from the middle; 1000 by default, 0: all).
//     [--join PATH2 [--join PATH3 ...]] [--depth N]
//     [--scan none|auto|file] [--scan-file FILE] [--scan-frames N] [--scan-kernel short|long] [--first-scan-ordinal N] [--motion-file FILE]
//     [--scan-bidirectional [auto] [--scan-forward even|odd] [--scan-fill F|auto]]
//     [--align-file FILE | --align-ref OUTDIR] [--noise-diagnostics [N]]
//     [--xy-gaussian SX,SY | --xy-median NX,NY] [--time-gaussian S | --time-mean N | --time-median N]
//     [--denoise-method none|wiener|mp-hard|optimal|xy-gaussian|xy-median|time-gaussian|time-median|gat-<method>|deepcad-rt]
//     [--denoise-scope detect|extract|both|none (signal = both)] (--filter-scope alias; methods/explicit filters/PCA denoise are mutually exclusive)
//     [--preprocess none|recommended] (phase-only auto + time Gaussian sigma=1, detect scope)
//     [--extract-raw [adjoint|nearest|none]] (adjoint when specified alone; off by default)
//     (; 2026-11-03 as the earlier viewer's --s2p; 2026-11-10 its sessions and data.bin): the recording PATH opens
// to (--planes-by-frame: as --export's), its planes read once (neo2p::runPipeline). PATH a folder of recordings (not one
// recording folder): those down to --depth N folders (1), in path order, joined into one session (session.h), as
// --join PATH2 ... adds recordings after PATH; --data-bin: plane<k>/data.bin, suite2p's registered binary. A plane is a path's AD channel (the time-multiplex delayed
// channel its own); --planes K picks them by index (path * AD channels + channel), --paths N all of a path's, --channel C
// those of one channel. The motion correction (nonrigid by default; --mc file: the recording's _motion.json) measured a
// path at a time with the time-multiplex lanes apart, as the window's motion correction; --xbin N: x binned by N after
// it; then the mean / std / max images, the binned movie (suite2p's bin from --tau, 1 s, and the frame rate, from the
// recording or --fs; --bin N frames instead; --keep-binned: kept), the corrected movie (--movie); then the cells
// (--no-cells: not): detection on the binned movie (--diameter px, 12; Suite2p: --spatial-scale 1 .. 4, estimated
// when not given; --threshold, threshold_scaling 1; --high-pass; --denoise, PCA blocks of 64 px; --margins left out
// besides the motion's crop; --detect-area, a polygon as fractions of the image, more than one: their union, ROIs looked
// for inside it only), or the ROIs given (--rois, neo2p::loadRois), their F / Fneu from the recording read again,
// spks (OASIS, tau), iscell (--classifier FILE, builtin:suite2p or builtin:neosoma).
// --preset rcamp3|jgcamp7f: the RCaMP3 or jGCaMP7f settings (rcamp3Preset, jgcamp7fPreset; later options override it);
// --min-size UM: smaller ROIs made not cells (markSmall); --auto: diameter, spatial_scale and min_size from the cells'
// size in the mean of 200 frames. OUTDIR/run.txt says what was done (or the error).
int runCheck(const std::filesystem::path& path, const std::filesystem::path& outDir, int argc, wchar_t** argv, int first);

// --detect BINNED.npy OUTDIR [--image Ly,Lx] [--crop y0,x0] [--diameter D] [--spatial-scale N] [--threshold S]
//     [--detector suite2p|neosoma] [--soma-threshold Z] [--soma-tau-bins B (default 1)] [--soma-polarity auto|bright|dark|both]
// [--noise-reference RAW_BINNED.npy [--noise-floor R | --noise-floor-quantile Q]] [--noise-diagnostics 1]
// [--threads N]: detection alone on a binned movie (nb x Lyc x Lxc float32, cropped at y0, x0 of an Ly x Lx
// image): OUTDIR/stat.json, stat.npy, detect.json (sparsery's Vmax, ihop, Vsplit, the scale and its vote), run.txt.
int detectCheck(const std::filesystem::path& binned, const std::filesystem::path& outDir, int argc, wchar_t** argv, int first);

// --extract STAT.json MOVIE OUTDIR --fs HZ --tau S [--image Ly,Lx] [--classifier FILE|builtin:suite2p|builtin:neosoma] [--threads N]
// builtin:neosoma requires scored stat.json. Stage 3 from the
// ROIs on (cells.h) over a registered movie: a .npy (T x Ly x Lx, int16 or float32) or a raw int16 file (suite2p's
// data.bin; --image needed): OUTDIR/F, Fneu, spks, iscell, stat (.npy; stat.json), run.txt.
int extractCheck(const std::filesystem::path& statFile, const std::filesystem::path& movie, const std::filesystem::path& outDir,
                 int argc, wchar_t** argv, int first);

// argv[1] one of the commands above: runs it, its exit code in code, true; else false (nothing done).
bool runCommand(int argc, wchar_t** argv, const RigAxes& rigAxes, int& code);

}  // namespace neo2p::core::vproc
