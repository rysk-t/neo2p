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
//   --info PATH [OUT.json] [options]              what a recording is, as JSON (infoCheck)
//   --frames PATH OUT.npy [options]               a recording's frames as a .npy (framesCheck)
//   --deconvolve F.npy FNEU.npy OUTDIR [options]  the spikes of traces (deconvolveCheck)
//   --post-run RESULTS [SPEC.json] OUT            a finished run's post-process table (postCheck)
//   --corr-map PATH OUT.npy --from RUNDIR --roi I a ROI's correlation map over a finished run's frames (corrMapCheck)
//   --cluster-map TRACES.npy OUT.json [options]   traces' rows grouped, as the Cluster map groups them (clusterMapCheck)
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
//     [--mc-channel C] [--mc-max-rigid N] [--mc-max-block N] [--xbin N] [--margins T,B,L,R|auto] [--detect-area X,Y,X,Y,...] [--tau S] [--fs HZ] [--nbins N] [--bin N] [--keep-binned] [--movie]
//     [--data-bin] [--rois FILE] [--threads N] [--no-cells] [--denoise|--no-denoise] [--high-pass N] [--diameter D] [--spatial-scale N] [--optimize]
//     [--threshold S] [--connected] [--classifier FILE] [--preset rcamp3|jgcamp7f] [--min-size UM] [--auto] [--planes-by-frame N]
//     [--detector suite2p|lccd|neosoma|neosoma-cnn|neosoma-residual-cnn|cellpose-sam|max-cellpose-sam|suite2p-cellpose-sam] [--cellpose-image mean|enhanced|max] [--cellpose-model FILE] [--cellpose-download yes|no] [--cnn-weights FILE.n2pm] [--cnn-weights-sha256 HEX] [--max-model max-1.0|max-1.0n|max-1.1ribo-beta] [--cnn-device auto|cpu|gpu] [--cnn-wand|--no-cnn-wand] [--cnn-match-diameter|--no-cnn-match-diameter] [--lccd-threshold Z] [--soma-threshold Z] [--soma-polarity auto|bright|dark|both] [--soma-wand|--no-soma-wand]
// neoSoma is the default. LCCD finds active somas in time blocks. The retired hybrid (distinct LCCD masks added to the Suite2p results) is still
// accepted for earlier scripts, with a notice. Cellpose-SAM reads one image of the bins (cellpose/detector.h: alone, or joined to Max's or Suite2p's ROIs).
// neoSoma uses anatomy, pooled activity and coherent rings. Auto switches to radial contours on dark-dominant images.
// LCCD and neoSoma thresholds default to 3.5. neoSoma uses diameter (outer size) and tau/bin duration.
// --classifier builtin:neosoma-cnn includes extra candidates for trace classification on CNN runs.
// --[no-]soma-multiscale for --run and --detect: search +/-15% soma diameter for additional
// review candidates with neoSoma or neoSoma CNN 1.0 Light (on by default).
// --classifier builtin:neosoma selects the default Neurofinder model for neoSoma detections.
// neoSoma CNN 1.0 Light refines near-circular masks by default. Auto tries OpenCL and falls back to CPU.
// neoSoma CNN 1.0 Max requires external weights, uses the standard grid and defaults to CPU.
// --optimize searches the selected detector (except the two CNNs):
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
//     [--progress] for a program that drives neo2p (the Python package): the stage and its count as lines on stderr,
//     @neo2p-progress {"done":N,"stage":"...","total":N} (total 0: not known), and the line "cancel" on stdin stops
//     the run as the window's Cancel does (run.txt ends with Canceled, exit code 1)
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
// besides the motion's crop, auto: found from it, s2p_shared.h's motionMargins; --detect-area, a polygon as fractions of the image, more than one: their union, ROIs looked
// for inside it only), or the ROIs given (--rois, neo2p::loadRois), their F / Fneu from the recording read again,
// spks (OASIS, tau), iscell (--classifier FILE, builtin:suite2p, builtin:neosoma or builtin:neosoma-cnn).
// --preset rcamp3|jgcamp7f: the RCaMP3 or jGCaMP7f settings (rcamp3Preset, jgcamp7fPreset; later options override it);
// --min-size UM: smaller ROIs made not cells (markSmall); --auto: diameter, spatial_scale and min_size from the cells'
// size in the mean of 200 frames. OUTDIR/run.txt says what was done (or the error).
int runCheck(const std::filesystem::path& path, const std::filesystem::path& outDir, int argc, wchar_t** argv, int first);

// --detect BINNED.npy OUTDIR [--image Ly,Lx] [--crop y0,x0] [--diameter D] [--spatial-scale N] [--threshold S]
//     [--detector suite2p|neosoma|neosoma-cnn|neosoma-residual-cnn|cellpose-sam|max-cellpose-sam|suite2p-cellpose-sam] [--cellpose-image mean|enhanced|max] [--cellpose-model FILE] [--cellpose-download yes|no] [--cnn-weights FILE.n2pm] [--cnn-weights-sha256 HEX] [--max-model max-1.0|max-1.0n|max-1.1ribo-beta] [--cnn-diagnostics] [--cnn-device auto|cpu|gpu] [--cnn-wand|--no-cnn-wand] [--cnn-match-diameter|--no-cnn-match-diameter] [--cnn-extra-candidates] [--soma-threshold Z] [--soma-tau-bins B (default 1)] [--soma-polarity auto|bright|dark|both] [--soma-wand|--no-soma-wand]
// [--noise-reference RAW_BINNED.npy [--noise-floor R | --noise-floor-quantile Q]] [--noise-diagnostics 1]
// --cnn-match-diameter (both CNN detectors) resamples the bins so that --diameter becomes 12 px. With --cnn-diagnostics
// the Max stages are then on that grid (cnn_match in detect.json), the masks of stat.json on the image itself.
// [--threads N]: detection alone on a binned movie (nb x Lyc x Lxc float32, cropped at y0, x0 of an Ly x Lx
// image): OUTDIR/stat.json, stat.npy, detect.json (sparsery's Vmax, ihop, Vsplit, the scale and its vote), run.txt.
int detectCheck(const std::filesystem::path& binned, const std::filesystem::path& outDir, int argc, wchar_t** argv, int first);

// --extract STAT.json MOVIE OUTDIR --fs HZ --tau S [--image Ly,Lx] [--classifier FILE|builtin:suite2p|builtin:neosoma|builtin:neosoma-cnn] [--threads N]
// The two neoSoma classifiers require the corresponding scores in stat.json. Stage 3 from the
// ROIs on (cells.h) over a registered movie: a .npy (T x Ly x Lx, int16 or float32) or a raw int16 file (suite2p's
// data.bin; --image needed): OUTDIR/F, Fneu, spks, iscell, stat (.npy; stat.json), run.txt.
int extractCheck(const std::filesystem::path& statFile, const std::filesystem::path& movie, const std::filesystem::path& outDir,
                 int argc, wchar_t** argv, int first);
// --extract STAT.json PATH OUTDIR --from RUNDIR [--plane K] [--join PATH ...] --fs HZ --tau S [--classifier ...] [--threads N]
// The same from the frames a finished run read of its plane K (RUNDIR/plane<K>/), read again from PATH - the run's
// recording(s) - as that run's own extraction read them (openResultSignal): the traces --run gives those ROIs. A movie
// file (data.bin, mov.npy) holds a value at the pixels the motion correction brought in from outside the frame, which
// --run leaves out, so that over such a file the ROIs near the frame's edge get another Fneu.
int extractRunCheck(const std::filesystem::path& statFile, const std::filesystem::path& path, const std::filesystem::path& outDir,
                    int argc, wchar_t** argv, int first);

// For a program that reads a recording itself (the Python package; recording_read.h). Their errors go to stderr, a
// line saying what was written to stdout; PATH is --run's (a recording, or a folder's recordings down to --depth N),
// with --join PATH and --planes-by-frame N as --run's. One recording by itself may be a Z stack or a single image.
//
// --info PATH [OUT.json]: the recording's description as JSON, to OUT.json or stdout (recordingInfo: T, Z, H, W, the
//     planes, the recordings joined, fs, the pixel size, value_shift, the filled blocks).
int infoCheck(const std::filesystem::path& path, int argc, wchar_t** argv, int first);
// --frames PATH OUT.npy [--plane K] [--z Z] [--t A:B[:STEP]] [--valid VALID.npy] [--from OUTDIR] [--progress]: the frames A up to B
//     (all without --t; A or B left out: the start, the end) of plane K (--info's index; 0) at Z step Z (0) as int16,
//     n x H x W: the values neo2p reads, not motion-corrected (writeFrames). A frame that is not there is zeros;
//     --valid: a uint8 vector saying which are there. --progress as --run's (the stage is "Frames").
//     --from OUTDIR: instead the frames a finished run read of its plane K (OUTDIR/plane<K>/), motion-corrected: read
//     again from PATH - the run's recording(s), with --join as the run had them - with the scan correction, motion
//     table, x binning and alignment the run kept, no filters (writeResultFrames): Ly x Lx, as mov.npy has them.
int framesCheck(const std::filesystem::path& path, const std::filesystem::path& out, int argc, wchar_t** argv, int first);
// --deconvolve F.npy FNEU.npy OUTDIR --fs HZ --tau S [--neucoeff C (0.7)] [--win-baseline S (60)] [--sig-baseline N (10)]
//     [--threads N]: OUTDIR/spks.npy from traces (float32, ROIs x frames), as --run and --extract make it from theirs
//     (deconvolveFiles).
int deconvolveCheck(const std::filesystem::path& F, const std::filesystem::path& Fneu, const std::filesystem::path& outDir,
                    int argc, wchar_t** argv, int first);
// --post-run RESULTS [SPEC.json] OUT: the post-process table of the run in RESULTS (the folder holding plane<k>/), as
//     neo2p-view --post-run and the post-process window's export make it (s2pview::postHeadless, the spec's keys:
//     s2p::post::fromJson): OUT/traces.npy (float32, rows x frames), rows.csv, settings.json; "csv": true in the spec
//     for traces.csv too. RESULTS is read only. In the spec "plane" is an index into the planes there in order, not
//     a plane's number; settings.json says "rows_truncated": true when rows were left out at the table's limit.
int postCheck(const std::filesystem::path& results, int argc, wchar_t** argv, int first);
// --corr-map PATH OUT.npy --from RUNDIR --roi I [--plane K] [--stat STAT.json] [--info INFO.json] [--data-bin]
//     [--join PATH]... [--depth N] [--threads N] [--progress]: the correlation map of ROI I of plane K (0) of the run in
//     RUNDIR, every plane of the recording PATH (the run's) against the ROI's trace (writeCorrelationMap). The ROI is
//     the I-th of STAT.json (the run's plane<K>/stat.json when not given). --data-bin: read the run's data.bin when the
//     recording is not there. --progress as --frames'.
int corrMapCheck(const std::filesystem::path& path, const std::filesystem::path& out, int argc, wchar_t** argv, int first);
// --cluster-map TRACES.npy OUT.json [--method kmeans|rastermap] [--clusters K]: the rows of TRACES (float32, rows x
//     frames) grouped as the post-process window's Cluster map groups them: OUT.json with each row's label and
//     position (clusterMapFile).
int clusterMapCheck(const std::filesystem::path& traces, const std::filesystem::path& out, int argc, wchar_t** argv, int first);

// argv[1] one of the commands above: runs it, its exit code in code, true; else false (nothing done).
bool runCommand(int argc, wchar_t** argv, const RigAxes& rigAxes, int& code);

}  // namespace neo2p::core::vproc
