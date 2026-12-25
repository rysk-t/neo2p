// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
// Parts ported from suite2p 1.1 (https://github.com/MouseLand/suite2p), Copyright (C) 2023 Howard Hughes Medical Institute, Authored by Carsen Stringer and Marius Pachitariu; GPL-3.0: detection/denoise.py (pcaDenoise), and suite2p's bin size,
// enhanced mean image and registered binary. Modified: translated to C++ for neo2p (2026).

#include "finite_bits.h"
#include "local_cache.h"  // localcache::tempDir: the run's temporary files
#include "pipeline.h"
#include "preprocess_preview.h"
#include "signal_settings.h"
#include "detection_history.h"
#include "run_artifacts.h"
#include "run_folders.h"
#include "run_path.h"
#include <optional>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>
#include <functional>
#include <future>
#include <thread>
#include <map>
#include <limits>
#include <memory>

#include <nlohmann/json.hpp>
#ifdef _WIN32
#include <psapi.h>
#endif

#if defined(NEO2P_HAVE_MKL) || defined(NEO2P_ACCELERATE)  // macOS: Accelerate under the MKL names (mac/compat)
#include <mkl_cblas.h>
#include <mkl_lapacke.h>
#endif

#include "cell_size.h"
#include "cells.h"
#include "lccd.h"
#include "cnn/project.h"
#include "cnn/residual.h"
#include "cellpose/detector.h"
#include "raw_extract.h"
#include "linalg.h"
#include "npy.h"
#include "per_thread.h"
#include "recording_process.h"
#include "roi.h"
#include "s2p_opt.h"
#include "s2p_math.h"
#include "stat_io.h"
#include "text.h"

namespace neo2p {

namespace fs = std::filesystem;
using namespace neo2p::core;
using namespace neo2p::core::vproc;
using detail::fmt;
using detail::u8;
using nlohmann::json;
using Clock = std::chrono::steady_clock;
using run_detail::BinnedSwap;
using run_detail::ownRunFile;

static double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

bool loadRois(const fs::path& file, std::vector<RoiInput>& out, std::string& err) {
    std::ifstream in(file, std::ios::binary);
    if (!in) return err = "Cannot read:" + u8(file), false;
    try {
        const json j = json::parse(in);
        const double um = j.value("um", 10.0);
        out.clear();
        for (const json& q : j.at("rois")) {
            RoiInput r;
            r.plane = q.value("plane", -1), r.path = q.value("path", -1), r.channel = q.value("channel", 0);
            if (r.plane < 0 && r.path < 0) r.plane = 0;
            if (q.contains("xpix")) {
                r.xpix = q.at("xpix").get<std::vector<int>>(), r.ypix = q.at("ypix").get<std::vector<int>>();
                if (r.xpix.size() != r.ypix.size() || r.xpix.empty()) return err = fmt("ROI %zu: xpix and ypix differ or are empty", out.size() + 1), false;
            } else {
                r.x = q.at("x").get<float>(), r.y = q.at("y").get<float>(), r.um = q.value("um", float(um));
            }
            out.push_back(std::move(r));
        }
        return true;
    } catch (const std::exception& e) {
        return err = "Cannot read:" + u8(file) + ": " + e.what(), false;
    }
}

namespace {

std::string channelLabel(const Recording& r, int c) {
    const int n = c < int(r.chNo.size()) ? r.chNo[size_t(c)] : c + 1;
    const auto it = r.chLabel.find(n);
    return it != r.chLabel.end() && !it->second.empty() ? it->second : fmt("Ch%d", n - 1);
}

// median2d, enhancedMean: s2p_shared.h (shared with the window's extraction, 2026-11-28).

json extractJson(const ExtractOptions& e) {
    return {{"neucoeff", e.neuropilCoefficient},
            {"inner_neuropil_radius", e.innerNeuropilRadius},
            {"min_neuropil_pixels", e.minNeuropilPixels},
            {"lam_percentile", e.lamPercentile},
            {"allow_overlap", e.allowOverlap},
            {"win_baseline", e.winBaseline},
            {"sig_baseline", e.sigBaseline},
            {"tau", e.tau},
            {"fs", e.fs}};
}

// The planes' signal as the window's signal extraction reads it (s2pview::prepare's Source::frame): frame t of the
// planes `which`, each path read once, motion-corrected (mt; none: as it is), x binned, less the AD zero, as floats.
// The recording of a session that frame t is in.
const Member& memberAt(const std::vector<Member>& m, int t) {
    size_t k = 0;
    while (k + 1 < m.size() && t >= m[k + 1].t0) ++k;
    return m[k];
}

struct Signal {
    const std::vector<Member>* session = nullptr;  // the recordings, one after another (one: a recording)
    const MotionTable* mt = nullptr;
    std::vector<PlaneSpec> planes;
    // The frames read with ReadFile, a reader lent each frame (2026-11-22: the motion, the pass and
    // the traces read every frame, from several threads); the run's, which goes before the recordings do.
    PlaneReaders* readers = nullptr;
    const preprocess::Chain* chain = nullptr;  // the opt-in float geometry path
    int W = 0, H = 0, Wo = 0, xbin = 1;
    bool strictAcquisition=false; // Step 8 works lane by lane, unlike the unfiltered legacy grouped pass
    // False if the frame is not there (a missing / filled block). Called from several threads at once.
    bool frame(int t, const std::vector<int>& which, const std::vector<float*>& bufs,
               const std::vector<std::vector<uint64_t>*>& invalid = {}, bool maskInvalidToNaN = false) const {
        const Member& m=memberAt(*session,t);
        if(strictAcquisition)for(int k:which){
            const auto& p=planes[size_t(k)];
            if(!m.r->laneAcquired(t-m.t0,0,p.path,p.channel))return false;
        }
        if(chain){
            for(size_t j=0;j<which.size();++j){
                const auto& p=planes[size_t(which[j])];
                std::vector<uint64_t> scratch;
                auto* bits=invalid.empty()?(maskInvalidToNaN?&scratch:nullptr):invalid[j];
                if(!chain->read(t,{p.path,p.channel},preprocess::Stage::Align,bufs[j],bits))return false;
                if(!invalid.empty()||maskInvalidToNaN){
                    if(maskInvalidToNaN&&!bits->empty())for(size_t i=0;i<size_t(Wo)*H;++i)
                        if((*bits)[i/Wo*((Wo+63)/64)+(i%Wo)/64]>>(i%Wo%64)&1ULL)bufs[j][i]=std::numeric_limits<float>::quiet_NaN();
                }
            }
            return true;
        }
        const float zero = float(m.r->cfg.adZero);  // each recording's own
        NEO2P_THREAD_LOCAL(motion::ThreadPool, one, 1);
        NEO2P_THREAD_LOCAL(std::vector<int>, paths);
        NEO2P_THREAD_LOCAL(Frame, f);
        NEO2P_THREAD_LOCAL(Frame, g);
        paths.clear();
        for (int k : which)
            if (std::find(paths.begin(), paths.end(), planes[size_t(k)].path) == paths.end()) paths.push_back(planes[size_t(k)].path);
        for (int s : paths) {
            if (!readers->planeFrame(*m.r, t - m.t0, 0, s, f)) return false;
            uint64_t mask = 0;
            for (int k : which) {
                const PlaneSpec& p = planes[size_t(k)];
                if (p.path == s) {
                    if (p.channel >= 64) { mask = ~uint64_t(0); break; }
                    mask |= uint64_t(1) << p.channel;
                }
            }
            const Frame& use = mt && mt->applyMask(s, t, 0, f, g, mask, one) ? g : f;
            for (size_t j = 0; j < which.size(); ++j) {
                const PlaneSpec& p = planes[size_t(which[j])];
                if (p.path != s) continue;
                // A quick-open ND2 header is verified by the actual read,
                // not by the metadata-only acquisition predicate.
                if(strictAcquisition&&!m.r->laneAcquired(t-m.t0,0,s,p.channel))return false;
                if (p.channel >= use.channels) return false;
                extractChannelToFloat(use.channel(p.channel), bufs[j], W, H, Wo, xbin, false, zero,
                                      use.invalidPlane(p.channel), use.invalidRowWords(), nullptr, maskInvalidToNaN,
                                      invalid.empty() ? nullptr : invalid[j]);
            }
        }
        return true;
    }
};

// suite2p's registered binary (RunOptions::dataBin): int16 frames one after another, rounded to the nearest (halves to
// even), clamped, a value that is not a number 0 (as the window's BinFile). Written as data.bin.new; place() puts it in
// place; one not put in place is removed when this goes (a run that stops leaves none behind).
class BinFile {
public:
    BinFile() = default;
    BinFile(const BinFile&) = delete;
    BinFile& operator=(const BinFile&) = delete;
    ~BinFile() {
        close();
        std::error_code e;
        if (!path_.empty()) neo2p::removeRunEntry(path_, e);
    }
    bool open(const fs::path& p) {
        std::string err;if(!checkRunFile(p,err))return false;
        path_ = ioPath(p);
        f_.open(path_, std::ios::binary | std::ios::trunc);
        return f_.is_open();
    }
    // One quantized frame in acquisition order.
    bool put(const int16_t* v, size_t px) {
        f_.write(reinterpret_cast<const char*>(v), std::streamsize(px * sizeof(int16_t)));
        return f_.good();
    }
    bool close() {
        if (!f_.is_open()) return true;
        f_.flush();
        const bool ok = f_.good();
        f_.close();
        return ok && !f_.fail();
    }
    // Put in place as `to` (an earlier one replaced).
    bool place(const fs::path& to, const std::string& runId, int plane, const std::atomic<bool>& cancel, std::string& err) {
        if (!close()) return err = "Cannot close data.bin", false;
        if (!publishRunMovie(path_, to, runId, plane, cancel, err)) return false;
        path_.clear();
        return true;
    }

private:
    std::ofstream f_;
    fs::path path_;
};

// One plane's state in the pass.
struct PlaneRun {
    int k = 0;  // into the planes
    fs::path dir;
    fs::path binnedPath;                     // the bins being made, under a name of this run's own (binned.npy: BinnedSwap)
    int frames = 0;
    std::vector<uint8_t> there;              // each frame read (not a missing one): the corrected frames are counted of these
    std::vector<double> sum, sq;             // the signal's sum and sum of squares over the frames read
    std::map<int,std::vector<float>> detectOpen; // detection-only filtered sums, separate from signal max
    std::map<int, std::vector<float>> open;  // the bins being made (sums), by index
    std::map<int, std::vector<float>> rawOpen; // only signal-filtered runs need separate raw bin sums
    std::unique_ptr<BinnedDetectionNoise> rawNoise;
    std::map<int, std::vector<int>> binInvalidCount;
    std::vector<int> invalidCount;
    std::vector<float> mx, mn;               // the maximum, the minimum over the bins done (mn: minImg, )
    std::vector<int> binCount;               // each bin's frames in the files
    int flushed = 0;                         // the bins done (written to binnedPath, in order)
    MissingBins missing;                     // (neoSoma CNN 1.0 Max)
    NpyWriter binned, movie, rawScaleBinned;
    fs::path rawScalePath;
    double rawScaleIo=0;
    BinFile bin;                             // data.bin.new (--data-bin)
    std::vector<RoiStat> given;              // the ROIs given (--rois): traced instead of the detected ones
};

}  // namespace

std::vector<PlaneSpec> planeSpecs(const Recording& r) {
    std::vector<PlaneSpec> v;
    for (int s = 0; s < std::min(r.planes, kMaxPlanes); ++s)
        for (int c = 0; c < std::min(r.adCh, kMaxChannels); ++c) {
            PlaneSpec p;
            const std::string pn = r.planeName(s);
            p.name = (pn.empty() ? fmt("Path %d", s) : pn) + " \xC2\xB7 " + channelLabel(r, c);
            p.path = s, p.channel = c, p.delayed = channelDelayed(r, c);
            v.push_back(p);
        }
    return v;
}

// The presets' settings are s2p_shared.cpp's (the window's extraction takes the same); fs, the bin size given: the
// recording's, suite2p's.
static void applyPreset(RunOptions& o, const PresetSettings& p) {
    o.xbin = p.xbin;
    o.tau = p.tau, o.fs = 0, o.nbins = p.nbins, o.binSize = 0;
    o.detect = p.detect;
    o.denoise = p.denoise, o.denoiseBlock = p.denoiseBlock;
    std::copy(std::begin(p.margin), std::end(p.margin), std::begin(o.margin)), o.marginAuto = false;
    o.extract = p.extract;
}

void rcamp3Preset(RunOptions& o) { applyPreset(o, rcamp3Settings()); }

void jgcamp7fPreset(RunOptions& o) { applyPreset(o, jgcamp7fSettings()); }

std::vector<fs::path> classifierFolders(const fs::path& dir) {
    std::vector<fs::path> dirs{dir};
    if (const wchar_t* home = _wgetenv(L"USERPROFILE"); home && *home) dirs.push_back(fs::path(home) / ".neo2p");  // as errorlog::directory()
    return dirs;
}

fs::path defaultClassifier(const fs::path& dir) {
    std::error_code ec;
    for (const fs::path& d : classifierFolders(dir))
        for (const char* n : {"neo2p_classifier.json", "rcamp3_classifier.json", "s2p_classifier.json"})
            if (fs::exists(d / n, ec)) return d / n;
    return fs::u8path(kBuiltinClassifier);  // suite2p's, built in 
}

// suite2p's pca_denoise (detection/denoise.py, 0.14.6 = 1.1): the binned movie (nb x Ly x Lx, in place) less its mean, cut
// into overlapping blocks (registration.nonrigid.make_blocks of block x block px), each block projected onto its first
// n_comps principal components (min(Lyb x Lxb, nb, min(Lyb, Lxb) x 0.5)), the blocks weighted by spatial_taper(Lyb / 4) and
// put back together, the mean added again. The components come from the frames' Gram matrix (nb x nb): the block's mean over
// frames is 0 after the movie's mean is taken off, so its projection onto the top right singular vectors equals U_k U_k^T X,
// as sklearn's PCA projects it (to rounding).
bool pcaDenoise(std::vector<float>& mov, int nb, int Ly, int Lx, int block, int threads, bool ownOnly,
                motion::ThreadPool* borrowed, size_t workspaceBytes, bool failWorker,
                const std::atomic<bool>* cancel = nullptr) {
    if (cancel && cancel->load()) return false;
#if defined(NEO2P_HAVE_MKL) || defined(NEO2P_ACCELERATE)
    const bool lib = !ownOnly;
#else
    const bool lib = false;
    (void)ownOnly;
#endif
    if (nb < 2) return true;
    const size_t px = size_t(Ly) * Lx;
    std::vector<double> mean(px, 0.0);
    for (int t = 0; t < nb; ++t)
        for (size_t i = 0; i < px; ++i) mean[i] += mov[size_t(t) * px + i];
    for (double& v : mean) v /= nb;
    for (int t = 0; t < nb; ++t)
        for (size_t i = 0; i < px; ++i) mov[size_t(t) * px + i] = float(mov[size_t(t) * px + i] - mean[i]);
    const auto blocks = [](int L, int b, int& size, int& n) { size = b >= L ? L : b, n = b >= L ? 1 : int(std::ceil(1.5 * L / b)); };
    int Lyb, ny, Lxb, nx;
    blocks(Ly, block, Lyb, ny), blocks(Lx, block, Lxb, nx);
    auto starts = [](int L, int b, int n) {  // np.linspace(0, L - b, n).astype(int)
        std::vector<int> s;
        const double step = n > 1 ? double(L - b) / (n - 1) : 0;  // as numpy: i * step, the last exactly L - b
        for (int i = 0; i < n; ++i) s.push_back(n == 1 ? 0 : i == n - 1 ? L - b : int(i * step));
        return s;
    };
    const std::vector<int> ys = starts(Ly, Lyb, ny), xs = starts(Lx, Lxb, nx);
    const int ncomp = int(std::min(double(std::min(Lyb * Lxb, nb)), std::min(Lyb, Lxb) * 0.5));
    const double sig = Lyb / 4;  // spatial_taper(Lyb // 4, Lyb, Lxb): the mean-centred distance's sigmoid
    std::vector<double> mask(size_t(Lyb) * Lxb);
    for (int y = 0; y < Lyb; ++y)
        for (int x = 0; x < Lxb; ++x) {
            const double cy = std::fabs(y - (Lyb - 1) / 2.0), cx = std::fabs(x - (Lxb - 1) / 2.0);
            const double my = (Lyb - 1) / 2.0 - 2 * sig, mx = (Lxb - 1) / 2.0 - 2 * sig;
            mask[size_t(y) * Lxb + x] = 1 / (1 + std::exp((cy - my) / sig)) * (1 / (1 + std::exp((cx - mx) / sig)));
        }
    // Blocks arrive in y order. Only one block height of partially reconstructed
    // rows is live, even when a wave of workers crosses a block-row boundary.
    const int n = Lyb * Lxb, nblk = ny * nx;
    const size_t stripe = nblk == 1 ? 0 : size_t(Lyb) * Lx;
    std::vector<double> rec(size_t(nb) * stripe, 0.0), norm(px, 0.0);
    for (int y0 : ys)
        for (int x0 : xs)
            for (int y = 0; y < Lyb; ++y)
                for (int x = 0; x < Lxb; ++x)
                    norm[size_t(y0 + y) * Lx + x0 + x] += mask[size_t(y) * Lxb + x];
    // The blocks in waves of one per thread (2026-11-14), each with its own buffers, put back together in the blocks'
    // order: the same result as one block after another, whatever the threads. The buffers' size bounds the threads.
    struct Work {
        std::vector<double> X, G, U, R, C, w;
    };
    const double perWorker = 8.0 * (2.0 * nb * n + double(nb) * nb + double(nb) * ncomp + double(ncomp) * n + nb);
    int W = threads > 0 ? threads : int(std::max(1u, std::thread::hardware_concurrency()));
    const double sharedBytes = double(rec.size() + norm.size() + mean.size() + mask.size()) * sizeof(double);
    const double available = std::max(0.0, double(workspaceBytes) - sharedBytes);
    W = std::clamp(std::min(W, int(std::min(double(W), available / perWorker))), 1, std::max(1, nblk));
    std::optional<motion::ThreadPool> local;
    if (!borrowed) local.emplace(W);
    auto& pool = borrowed ? *borrowed : *local;
    W = std::min(W, pool.size());
    std::vector<Work> work(static_cast<size_t>(W));
    std::atomic<bool> failed{false};  // a buffer not allocated
    auto compute = [&](int b, Work& wk) {
        std::vector<double>&X = wk.X, &G = wk.G, &U = wk.U, &R = wk.R, &C = wk.C, &w = wk.w;
        X.resize(size_t(nb) * n), G.resize(size_t(nb) * nb), R.resize(size_t(nb) * n), w.resize(static_cast<size_t>(nb));
        {
            const int y0 = ys[size_t(b / nx)], x0 = xs[size_t(b % nx)];
            for (int t = 0; t < nb; ++t)
                for (int y = 0; y < Lyb; ++y)
                    for (int x = 0; x < Lxb; ++x) X[size_t(t) * n + size_t(y) * Lxb + x] = mov[size_t(t) * px + size_t(y0 + y) * Lx + size_t(x0 + x)];
            bool useLibrary = lib;
#ifdef NEO2P_ACCELERATE
            // Accelerate stores its BLAS/LAPACK threading mode on the calling thread.
            // Restore it even if a block allocation throws on a borrowed worker.
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
            struct ThreadingMode {
                BLAS_THREADING previous{};
                bool changed = false;
                ~ThreadingMode() {
                    if (__builtin_available(macOS 15.0, *)) {
                        if (changed) BLASSetThreading(previous);
                    }
                }
            } mode;
            if (__builtin_available(macOS 15.0, *)) {
                if (useLibrary) {
                    mode.previous = BLASGetThreading();
                    useLibrary = BLASSetThreading(BLAS_THREADING_SINGLE_THREADED) == 0;
                    mode.changed = useLibrary;
                }
            } else useLibrary = false;
#else
            useLibrary = false;
#endif
#endif
            if (!useLibrary) {  // linalg.h: G = X X^T, its top ncomp eigenvectors U, R = U (U^T X)
                la::gram(X.data(), nb, n, G.data());
                U.assign(size_t(nb) * size_t(ncomp), 0.0);
                const int found = la::topEigen(G.data(), nb, ncomp, U.data(), w.data(), cancel);
                C.resize(size_t(found) * n);
                la::project(U.data(), nb, found, X.data(), n, C.data(), R.data());
            } else {
#if defined(NEO2P_HAVE_MKL) || defined(NEO2P_ACCELERATE)
                // G = X X^T, its top ncomp eigenvectors U (nb x k), R = U (U^T X). Until 2026-11-14 R = (U U^T) X
                // (the same to rounding; nb^2 n multiplications against 2 nb k n, k <= 32).
                cblas_dsyrk(CblasRowMajor, CblasUpper, CblasNoTrans, nb, n, 1.0, X.data(), n, 0.0, G.data(), nb);
                lapack_int found = 0;
                U.assign(size_t(nb) * size_t(ncomp), 0.0);
                std::vector<lapack_int> isuppz(size_t(2 * ncomp));
                LAPACKE_dsyevr(LAPACK_ROW_MAJOR, 'V', 'I', 'U', nb, G.data(), nb, 0, 0, nb - ncomp + 1, nb, 0.0, &found, w.data(), U.data(),
                               ncomp, isuppz.data());
                C.resize(size_t(std::max<lapack_int>(found, 1)) * n);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, int(found), n, nb, 1.0, U.data(), ncomp, X.data(), n, 0.0, C.data(), n);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nb, n, int(found), 1.0, U.data(), ncomp, C.data(), n, 0.0, R.data(), n);
#endif
            }
        }
    };
    for (int b0 = 0; b0 < nblk; b0 += W) {
        if (cancel && cancel->load()) return false;
        const int cnt = std::min(W, nblk - b0);
        pool.run(cnt, [&](int i) {
            try {
                if (failWorker && i == 0) throw std::bad_alloc();
                compute(b0 + i, work[size_t(i)]);
            } catch (const std::bad_alloc&) {
                failed = true;
            }
        });
        if (failed) throw std::bad_alloc();
        if (cancel && cancel->load()) return false;
        if (nblk == 1) {
            // No overlap or accumulation buffer. Keep the taper arithmetic for identical rounding.
            const auto& R = work.front().R;
            for (int t = 0; t < nb; ++t)
                for (size_t p = 0; p < px; ++p)
                    mov[size_t(t) * px + p] = float(R[size_t(t) * px + p] * mask[p] / norm[p] + mean[p]);
            break;
        }
        // Reassemble independent frames in parallel, preserving block order within each.
        const int lanes = std::min(W, nb);
        pool.run(lanes, [&](int lane) {
            for (int t = lane; t < nb; t += lanes) {
                double* rows = rec.data() + size_t(t) * stripe;
                for (int i = 0; i < cnt; ++i) {
                    const int by = (b0 + i) / nx, bx = (b0 + i) % nx;
                    const int y0 = ys[size_t(by)], x0 = xs[size_t(bx)];
                    const double* blockData = work[size_t(i)].R.data() + size_t(t) * n;
                    for (int y = 0; y < Lyb; ++y) {
                        double* dst = rows + size_t((y0 + y) % Lyb) * Lx + x0;
                        const double* src = blockData + size_t(y) * Lxb;
                        for (int x = 0; x < Lxb; ++x) dst[x] += src[x] * mask[size_t(y) * Lxb + x];
                    }
                    if (bx + 1 != nx) continue;
                    // Future blocks cannot read or contribute to rows before the next start.
                    const int end = by + 1 < ny ? ys[size_t(by + 1)] : Ly;
                    for (int y = y0; y < end; ++y) {
                        double* row = rows + size_t(y % Lyb) * Lx;
                        const size_t p = size_t(y) * Lx;
                        float* dst = mov.data() + size_t(t) * px + p;
                        for (int x = 0; x < Lx; ++x) dst[x] = float(row[x] / norm[p + x] + mean[p + x]);
                        if (y < Ly - Lyb) std::fill_n(row, Lx, 0.0);  // only if the row will be reused
                    }
                }
            }
        });
    }
    return !cancel || !cancel->load();
}

bool pcaDenoise(std::vector<float>& mov, int nb, int Ly, int Lx, int block, int threads, bool ownOnly,
                const std::atomic<bool>* cancel) {
    try {
        return pcaDenoise(mov, nb, Ly, Lx, block, threads, ownOnly, nullptr, pcaWorkspaceBudget(), false, cancel);
    } catch (const std::bad_alloc&) {
        return false;
    }
}

static bool runSession(const std::vector<Member>& session, const RunOptions& opt, const fs::path& outDir, std::vector<PlaneOutput>& out,
                       std::string& report, std::string& err, const std::atomic<bool>& cancel, std::atomic<int>* progress,RunArtifacts& artifacts,
                       json& history,bool gui);

bool runPipeline(const std::vector<Member>& session, const RunOptions& opt, const fs::path& output, std::vector<PlaneOutput>& out,
                 std::string& report, std::string& err, const std::atomic<bool>& cancel, std::atomic<int>* progress,RunArtifacts* transaction,
                 json* pendingHistory) {
    if (opt.optimize && fixedDetection(opt.detect.method)) return err = cnnOptimizeError(opt.detect.method), false;
    if (opt.classifier == kCnnClassifier && (!opt.cells || !opt.rois.empty() || opt.detect.method != DetectMethod::NeoSomaCnn))
        return err = "The neoSoma CNN 1.0 Light classifier requires a new neoSoma CNN 1.0 Light detection", false;
    if (opt.classifier == kSomaClassifier && opt.detect.method != DetectMethod::NeoSoma && opt.rois.empty())
        return err = "Select the neoSoma detector to use its classifier", false;
    // A failure on the way (memory for the frames, which the motion pass's workers pass on; 2026-11-26) as the
    // run's error.
    try {
        const auto outDir=ioPath(output,48);
        json history;
        if(transaction){
            if(!runSession(session,opt,outDir,out,report,err,cancel,progress,*transaction,history,true))return false;
            if(pendingHistory)*pendingHistory=std::move(history);
            else if(!history.empty())saveDetectionHistory(outDir,std::move(history),report);
            return true;
        }
        RunArtifacts artifacts(outDir);
        if(!runSession(session,opt,outDir,out,report,err,cancel,progress,artifacts,history,false))return false;
        artifacts.publishFirstAliases(report);
        if(!history.empty())saveDetectionHistory(outDir,std::move(history),report);
        return true;
    } catch (const std::exception& e) {
        err = std::string("The run failed: ") + e.what();
        return false;
    }
}

static bool runSession(const std::vector<Member>& session, const RunOptions& opt, const fs::path& outDir, std::vector<PlaneOutput>& out,
                       std::string& report, std::string& err, const std::atomic<bool>& cancel, std::atomic<int>* progress,RunArtifacts& artifacts,
                       json& history,bool gui) {
    out.clear();
    report.clear();
    RunOptions o = opt;  // Auto changes some of them
    if (o.cells && o.rois.empty() && usesMax(o.detect.method) &&
        !cnn::residual::prepare(o.detect, err)) return false;
    // Cellpose-SAM's model before anything is read: the local file, the downloaded one, or its download.
    if (o.cells && o.rois.empty() && usesCellpose(o.detect.method)) {
        int shown = -1;
        if (!cellpose::prepare(o.detect, o.detect.cellposeDownload, err, [&](std::uint64_t done, std::uint64_t total) {
                const int tenth = total ? int(done * 10 / total) : 0;
                if (tenth != shown) shown = tenth, std::cerr << "  " << done / 1000000 << " / " << total / 1000000 << " MB" << std::endl;
            }, &cancel, [](const std::string& text) { std::cerr << text << std::endl; })) return false;
    }
    o.detect.cnnExtraCandidates = o.classifier == kCnnClassifier;
    json historyPlanes = json::array();
    if (session.empty()) return err = "no recording", false;
    if(!validatePreprocessing(o.preprocessing,o.denoise,err))return false;
    if(o.optimize&&o.preprocessing.filters.active())return err="Auto-optimize v2 searches PCA and detection settings on unfiltered bins; turn off the preprocessing filter or --optimize",false;
    if(o.preprocessing.filters.active()&&o.preprocessing.filters.deepcad.enabled&&preprocess::deepCadExe().empty())
        return err="DeepCAD-RT requires neo2p_deepcad.exe beside neo2p.exe or NEO2P_DEEPCAD_EXE; build CUDA DeepCAD first",false;
    if(o.preprocessing.filters.active()&&o.preprocessing.filters.deepcad.enabled)for(const auto& member:session)
        if(member.r->filledBlocks>member.r->filledFound)
            return err="DeepCAD cannot locate all reported missing/filled frames in "+member.name+"; repair the frame metadata before training",false;
    const bool rawExtract=o.extract.rawMode!=RawExtractMode::None;
    if(rawExtract&&o.preprocessing.filters.extract())
        return err="raw extraction and ROI extraction filters are incompatible; use detect or none scope",false;
    if(rawExtract&&!o.cells)return err="raw extraction requires cell extraction",false;
    if(!o.mcFile.empty()&&!o.preprocessing.motionFile.empty()&&o.mcFile!=o.preprocessing.motionFile)return err="conflicting explicit motion files",false;
    if((!o.mcFile.empty()||!o.preprocessing.motionFile.empty())&&o.motion!=RunOptions::kFile)return err="motion_file requires motion=file",false;
    // The first recording gives the size, the planes, the settings and the frame rate (a session's others were checked
    // against it: openSession); T: every recording's frames, one after another.
    const Recording& r = *session[0].r;
    const std::string& name = session[0].e.name;
    const bool joined = session.size() > 1;
    for (const Member& m : session)
        if (m.r->Z != 1) return err = fmt("time series only (%s has %d Z steps)", m.name.c_str(), m.r->Z), false;
    const int T = session.back().t0 + session.back().r->T, W = r.W, H = r.H;
    if (joined) {
        report += fmt("session: %zu recordings, %d frames (", session.size(), T);
        for (size_t k = 0; k < session.size(); ++k) report += fmt("%s%s %d", k ? ", " : "", session[k].name.c_str(), session[k].r->T);
        report += ")\n";
    }
    if (T < 2 || W < 8 || H < 8) return err = "a time series (2 frames or more) is needed", false;
    static constexpr int noMargin[4] = {0, 0, 0, 0};
    if (o.cells && o.rois.empty() && o.xbin > 0 && !checkDetectRegion(H, W / o.xbin, o.marginAuto ? noMargin : o.margin, o.detectArea, o.detect.method, err)) return false;
    if (o.channel >= r.adCh) return err = fmt("--channel %d: the recording has %d AD channels", o.channel, r.adCh), false;
    const int xbin = o.xbin;
    if (xbin < 1 || xbin > 4 || W / xbin < 8) return err = "--xbin: 1 .. 4", false;
    const int Wo = W / xbin;  // the run's pixels
    const size_t px = size_t(Wo) * H;
    std::vector<PlaneSpec> specs = planeSpecs(r);
    const double umX = (r.cfg.step[1] > 0 ? r.cfg.step[1] : 1) * xbin, umY = r.cfg.step[2] > 0 ? r.cfg.step[2] : 1;

    // The planes run
    std::vector<int> which;
    for (int k : o.planes)
        if (k < 0 || k >= int(specs.size())) return err = fmt("--planes: no plane %d (the recording has %zu: path x AD channel)", k, specs.size()), false;
    for (int s : o.paths)
        if (s < 0 || s >= std::min(r.planes, kMaxPlanes)) return err = fmt("--paths: no path %d (the recording has %d)", s, r.planes), false;
    for (int k = 0; k < int(specs.size()); ++k) {
        const PlaneSpec& p = specs[size_t(k)];
        const bool chosen = !o.planes.empty() ? std::find(o.planes.begin(), o.planes.end(), k) != o.planes.end()
                            : o.paths.empty() || std::find(o.paths.begin(), o.paths.end(), p.path) != o.paths.end();
        if (chosen && (o.channel < 0 || p.channel == o.channel)) which.push_back(k);
    }
    if (which.empty()) return err = "no plane to run", false;
    if(!checkRunOutput(outDir,which,err,o.preprocessing.noisePairs>0))return false;
    if (!cnn::residual::safeForRun(o.detect, outDir, which, err)) return false;
    const int P = int(which.size());
    std::vector<int> need;  // their paths
    for (int k : which)
        if (std::find(need.begin(), need.end(), specs[size_t(k)].path) == need.end()) need.push_back(specs[size_t(k)].path);

    // The frame rate: --fs, else the frame times, else the acquisition's session.json (the volume rate), else a ScanImage
    // TIFF's own; a session's: its first recording's
    double fs = o.fs;
    std::string fsFrom = "given";
    if (fs <= 0) fs = frameRate(r, name, fsFrom);
    else {
        std::string from;
        const double recorded = frameRate(r, name, from);
        if (const std::string note = frameRateNote(fs, recorded, from); !note.empty()) report += "warning: " + note + "\n", std::cerr << "warning: " << note << std::endl;
    }
    if (o.fs > 0)
        for (const Member& m : session)
            if (!m.rateNote.empty()) {
                const std::string note = m.rateNote + fmt(": joined, fs %.4f Hz is used for all", fs);
                report += "warning: " + note + "\n", std::cerr << "warning: " << note << std::endl;
            }
    if (fs <= 0) return err = "the frame rate is not in the recording (no Timestamp.csv, no session.json, no ScanImage rate that holds): give --fs", false;
    // Before the scan calibration and the motion correction, not after them
    if (o.cells && o.rois.empty() && !validateCnnBins(o.detect.method, T, o.nbins, o.tau, fs, o.binSize, err)) return false;

    // The motion correction, measured a path at a time as the window measures it (the time-multiplex lanes apart; the
    // measurement before the pass: a second read of the recording, as --export --mc does), or the recording's own file.
    std::error_code ec;
    fs::create_directories(outDir, ec);
    std::vector<std::string> artifactNames;
    if(o.preprocessing.scan!=preprocess::ScanMode::None)artifactNames.push_back("scan_calibration.json");
    if(o.motion!=RunOptions::kNone)artifactNames.push_back("motion.json");
    if(!o.preprocessing.alignFile.empty()||!o.preprocessing.alignReference.empty())artifactNames.push_back("align.json");
    if(!artifacts.prepare(artifactNames,err))return false;
    preprocess::Chain chain(session,xbin);
    auto scanOptions=o.preprocessing;
    if(scanOptions.scan==preprocess::ScanMode::File&&scanOptions.scanFile.empty())
        if(!artifacts.previous.scan(session,which,scanOptions.scanFile,err))return false;
    fs::path scanUsed;
    if(scanOptions.scan!=preprocess::ScanMode::None){
        scanUsed=artifacts.file("scan_calibration.json",err);
        if(scanUsed.empty())return false;
    }
    const auto scanStart=Clock::now();
    // The stages before the frame pass named for the window (each stage's time in the log's summary)
    if(o.stage&&scanOptions.scan!=preprocess::ScanMode::None)o.stage("Scan calibration",0,0);
    if(!chain.calibrate(scanOptions,outDir,report,err,cancel,o.threads,scanUsed))return false;
    if(!scanUsed.empty())artifacts.firstAlias(scanUsed,"scan_calibration.json");
    if(o.preprocessing.scan!=preprocess::ScanMode::None)
        report+=fmt("scan calibration: %.3f s\n",since(scanStart));
    const bool floatScan=chain.floatPath();
    const std::string scanId=chain.id();
    auto prep=preprocess::settings(o.preprocessing,scanId);
    prep["scan_direction"]=chain.scanDirections();
    if(o.preprocessing.scanPreview.is_array())prep["scan_preview"]=o.preprocessing.scanPreview;
    report+="preprocessing: "+prep.dump()+"\n";
    if(o.preprocessing.filters.extract())
        report+=std::string(preprocess::signalDenoiseWarning())+"\n";
    // Estimate GAT parameters before measuring or applying motion. Work in the
    // unclipped AD-zero-subtracted raw grid, with a separate fit for each
    // selected lane and member; never fit on the registered frames.
    std::map<int,std::vector<preprocess::ShotNoise>> shot;
    if(o.preprocessing.filters.active()&&o.preprocessing.filters.gat){
        const auto shotStart=Clock::now();
        if(o.stage)o.stage("GAT raw calibration",0,0);
        prep["shot_noise"]=json::array();
        const auto cuts=chain.boundaries();
        for(int k:which){
            const auto p=specs[size_t(k)];
            auto& models=shot[k];models.resize(cuts.size()-1);
            for(size_t m=0;m<models.size();++m){
                json j;
                if(!preprocess::calibrateShotNoise(W,H,cuts[m],cuts[m+1],k,
                    [&](int t,int,float* v){return chain.read(t,{p.path,p.channel},preprocess::Stage::Raw,v);},
                    [&](int t,int x,int y){return chain.measured(t,x,y);},models[m],j,cancel,err))
                    return err=fmt("plane %d member %zu: ",k,m)+err,false;
                j["plane"]=k;j["member"]=m;
                prep["shot_noise"].push_back(j);
                report+="GAT raw calibration: "+j.dump()+"\n";
            }
        }
        report+=fmt("GAT raw calibration elapsed: %.3f s\n",since(shotStart));
    }
    if(rawExtract)report+=std::string("F/Fneu extraction: raw ")+rawExtractName(o.extract.rawMode)+
        "; motion weights on raw pixels, xbin and optional day map transposed, repeated motion edges, zero day fill\n";
    std::shared_ptr<MotionTable> mt;
    std::vector<double> refSeconds(size_t(std::max(1, r.planes)), 0.0);
    const std::vector<std::vector<int>> lanes = o.mc.channel >= 0 ? std::vector<std::vector<int>>{{}} : motionLanes(r);
    const auto m0 = Clock::now();
    if (o.stage) o.stage("Motion correction", 0, 0);
    // A recording's motion file: <name>_motion.json (--mc file: the recording's, in its _cached or beside it; measured:
    // OUTDIR's). A session's: <stem>_session_motion.json (--mc file: the window's, in the first recording's _cached).
    const std::string baseName = joined ? sessionStem(session) + "_session" : name;
    const std::string motionName = baseName+(scanId.empty()?"":"_scan-"+scanId)+"_motion.json";
    fs::path motionUsed;  // the file the frames are corrected by (ops.json's motion_file)
    PlaneReaders readers;  // (after the session's recordings, so before them it goes)
    // The settings Measure measures with now (also what Auto's saved table must have been measured with)
    auto measuring = o.mc;
    if(o.interpolation)measuring.interpolation=*o.interpolation;
    measuring.adZero = floatScan?0:r.cfg.adZero;
    if (o.motion == RunOptions::kMeasure || o.motion == RunOptions::kAuto) {
        if (o.mc.blockUm && !r.scaleKnown) return err = "--mc-block-um: the recording does not give its pixel size", false;
        if (o.mc.blockUm) measuring.setBlock(o.mc.side(), true, r.cfg.step[1], r.cfg.step[2]);
    }
    const bool needFullPrecision=rawExtract||(o.preprocessing.filters.detect()&&o.preprocessing.filters.deepcad.enabled);
    int motionMode = o.motion;  // Auto: File with the table found, or Measure
    MotionSelection autoSelected;
    if (o.motion == RunOptions::kAuto) {
        std::string why;
        const auto reusable=[&](bool cacheOnly,std::string& reason){
            if(!artifacts.previous.motion(session,which,scanId,{},autoSelected,reason,o.interpolation,cacheOnly))return false;
            if(!sameMotionMeasurement(autoSelected.table->opt,measuring,T))
                return reason="measured with other settings: "+u8(autoSelected.file),false;
            if(needFullPrecision&&!autoSelected.table->fullPrecision)
                return reason="not saved at full precision: "+u8(autoSelected.file),false;
            return true;
        };
        // Old result references can disagree with the current scan or settings.
        // Auto can still use a matching Compute, while File stays authoritative.
        std::string cacheWhy;
        if(reusable(false,why)||(gui&&autoSelected.source!=MotionFileSource::RecordingCache&&reusable(true,cacheWhy)))
            motionMode=RunOptions::kFile;
        else {
            report+="motion Auto: measuring ("+why+")\n";
            motionMode=RunOptions::kMeasure,autoSelected={};
        }
    }
    if (motionMode == RunOptions::kFile || motionMode == RunOptions::kCache) {
        MotionSelection selected=std::move(autoSelected);
        if(!selected.table&&!artifacts.previous.motion(session,which,scanId,o.preprocessing.motionFile.empty()?o.mcFile:o.preprocessing.motionFile,
                                                       selected,err,o.interpolation,motionMode==RunOptions::kCache))return false;
        if(o.motion==RunOptions::kAuto)report+="motion Auto: the saved table measured with the same settings and scan values reused\n";
        const auto& f=selected.file;
        mt=std::move(selected.table);
        report+="motion File selected: "+u8(f)+" ("+motionFileSourceName(selected.source)+")\n";
        if(rawExtract&&!mt->fullPrecision&&mt->scanFingerprint.empty())
            report+="raw extraction: the supplied legacy motion table may have been rounded to 0.01 px\n";
        if(o.interpolation && mt->opt.interpolation!=*o.interpolation){report+="motion File interpolation explicitly overridden: "+std::string(interpolationName(mt->opt.interpolation))+" -> "+interpolationName(*o.interpolation)+"\n";mt->opt.interpolation=*o.interpolation;}
        mt->alongZ = false;
        // The loaded table can live in a mutable recording cache or be
        // supplied explicitly. The result must name the frozen table used.
        motionUsed=artifacts.file("motion.json",err);
        mt->recordingFingerprint=motionRecordingFingerprint(session);
        if(motionUsed.empty()||!mt->save(motionUsed,err,true))return false;
        if(gui&&o.motion==RunOptions::kAuto&&selected.source!=MotionFileSource::RecordingCache){
            artifacts.motionForViewer=mt;
            artifacts.fillMissingCacheOnly=true;
        }
        report += "motion correction: " + u8(f.filename()) + fmt(" (%s%s)\n", mt->opt.nonrigid ? "nonrigid" : "rigid",
                                                                  mt->planes.size() > size_t(r.planes) ? ", lanes apart" : "");
    } else if (motionMode == RunOptions::kMeasure) {
        mt = std::make_shared<MotionTable>();
        mt->alongZ = false, mt->T = T, mt->Z = r.Z;
        // (the blocks about square on the sample when asked, 2026-11-11, from the pixel size as recorded: `measuring`)
        mt->opt = measuring;
        mt->scanFingerprint=scanId;
        // Preserve existing in-memory flags; result provenance below
        // always records the exact applied shifts, irrespective of mode.
        mt->fullPrecision=needFullPrecision;
        motion::ThreadPool mpool(o.threads);
        // measureLanes processes all lanes together per (t,z). The scan-corrected
        // chain visits each lane separately, once per frame and pass.
        const int64_t perPath = int64_t(T) * std::max(1, measuring.passes) * (floatScan ? std::max(1, int(lanes.size())) : r.Z);
        const bool countable = perPath <= std::numeric_limits<int>::max() / int(need.size());
        if (o.stage) o.stage("Motion correction", countable ? int(perPath) * int(need.size()) : 0, 0);
        std::atomic<int> localDone{0};
        auto& done = progress && o.stage && countable ? *progress : localDone;
        done = 0;
        int pathIndex = 0;
        for (int s : need) {
            const auto t1 = Clock::now();
            std::vector<PlaneMotion> pm;
            std::string e2;
            auto get = [&session, &readers, s](int t, int z, Frame& f) {
                const Member& m = memberAt(session, t);
                return readers.planeFrame(*m.r, t - m.t0, z, s, f);
            };
            const bool measured=floatScan?chain.measure(s,mt->opt,lanes,mpool,pm,cancel,e2,&done):
                measureLanes(s,T,r.Z,false,mt->opt,lanes,get,mpool,pm,cancel,done,e2);
            if (!cancel && countable) done = ++pathIndex * int(perPath);  // include a skipped path
            if (!measured) {
                if (cancel) return err = "Canceled", false;
                report += fmt("path %d: motion not measured (%s)\n", s, e2.c_str());
                continue;
            }
            for (PlaneMotion& p : pm) mt->planes.push_back(std::move(p));
            refSeconds[size_t(s)] = since(t1);
        }
        if (cancel) return err = "Canceled", false;
        report += fmt("motion correction measured for %zu paths (%s%s, block %s px%s) in %.1f s\n", need.size(), mt->opt.nonrigid ? "nonrigid" : "rigid",
                      lanes.size() > 1 ? ", lanes apart" : "", mt->opt.blockPx().c_str(), joined ? ", one reference for every recording" : "", since(m0));
        motionUsed=artifacts.file("motion.json",err);
        mt->recordingFingerprint=motionRecordingFingerprint(session);
        if(motionUsed.empty()||!mt->save(motionUsed,err,true))return false;
        artifacts.firstAlias(motionUsed,motionName,true);
    } else {
        report += "motion correction: none (skipped: Registration None, the frames used as recorded)\n";  // 
    }
    // Measure can succeed with a correctly sized but entirely null lane,
    // or without a table for one path. Keep the historical output values,
    // but do not silently label these channels as motion-corrected.
    std::map<int,std::string> motionWarnings;
    if(motionMode==RunOptions::kMeasure&&mt)for(int k:which){
        const auto& p=specs[size_t(k)];
        if(!mt->hasMeasuredShift(p.path,p.channel)){
            const auto warning=noMeasuredMotionWarning(p.path,p.channel);
            motionWarnings.emplace(k,warning);report+=warning+"\n";std::cerr<<warning<<std::endl;
        }
    }
    if(gui&&motionMode==RunOptions::kMeasure&&motionWarnings.empty())artifacts.motionForViewer=mt;
    const double motionS = since(m0);
    if(rawExtract&&mt&&mt->opt.interpolation==motion::Interpolation::Bicubic)return err="Raw-coordinate extraction is not supported with bicubic motion; use registered extraction",false;
    if(floatScan)report+="motion "+chain.takeReadTiming();
    chain.motion(mt.get());
    std::shared_ptr<AlignTable> alignment;
    fs::path alignUsed;
    if(o.stage&&(!o.preprocessing.alignFile.empty()||!o.preprocessing.alignReference.empty()))o.stage("Day alignment",0,0);
    if(!o.preprocessing.alignFile.empty()){
        alignment=std::make_shared<AlignTable>();
        if(!alignment->load(o.preprocessing.alignFile,err))return false;
        if(alignment->scanFingerprint!=scanId)return err="alignment scan fingerprint differs; measure alignment again",false;
        for(int s:need){const auto* a=alignment->plane(s);if(!a||a->map.W!=Wo||a->map.H!=H)return err="alignment plane or binned dimensions differ",false;}
        // A reference output may since have been rerun with new scan settings.
        // Check its fingerprint when present; a moved/offline reference can still
        // be used as a frozen transform with its stored fingerprint.
        for(int k:which){
            const auto p=fs::u8path(alignment->reference)/fs::u8path("plane"+std::to_string(k))/"ops.json";
            if(alignment->reference.empty())break;
            std::ifstream f(p);if(!f)continue;
            json j;f>>j;
            if(j.value("preprocessing",json::object()).value("scan_fingerprint",std::string())!=alignment->referenceFingerprint)
                return err="alignment reference scan fingerprint differs; measure alignment again",false;
        }
        alignUsed=artifacts.file("align.json",err);
        if(alignUsed.empty()||!alignment->save(alignUsed,err))return false;
    } else if(!o.preprocessing.alignReference.empty()){
        // The reference is an earlier --run output, on the same post-xbin grid.
        // It must be the unaligned signal, not a signal-filtered result.
        alignment=std::make_shared<AlignTable>();alignment->scanFingerprint=scanId;
        alignment->reference=absolutePath(o.preprocessing.alignReference).u8string();alignment->types={"mean"};
        bool firstRef=true;
        for(int s:need){
            int k=-1;for(int p:which)if(specs[size_t(p)].path==s){k=p;break;}
            if(k<0)continue;
            const auto dir=o.preprocessing.alignReference/fs::u8path("plane"+std::to_string(k));
            json rops;std::ifstream rf(dir/"ops.json");
            if(!rf)return err="alignment reference ops.json missing",false;
            rf>>rops;
            if(rops.value("Lx",0)!=Wo||rops.value("Ly",0)!=H||rops.value("xbin",1)!=xbin)return err="alignment reference grid differs",false;
            const auto rp=rops.value("preprocessing",json::object());
            if(!rp.value("align_file",std::string()).empty()||!rp.value("align_reference",std::string()).empty()||
               preprocess::summaryFiltered(rp))
                return err="alignment reference must precede alignment and use an unfiltered summary",false;
            const auto fp=rp.value("scan_fingerprint",std::string());
            if(firstRef){alignment->referenceFingerprint=fp;firstRef=false;}
            else if(fp!=alignment->referenceFingerprint)return err="alignment reference fingerprints differ",false;
            std::vector<int64_t> sh;std::vector<float> ref;
            if(!readNpyAs(dir/"meanImg.npy","<f4",sh,ref)||sh!=std::vector<int64_t>{H,Wo})return err="alignment reference mean is missing or wrong size",false;
            std::vector<double> mean(px,0);std::vector<float> v(px);int n=0;
            const int samples=std::min(200,T);
            for(int j=0;j<samples&&!cancel;++j)if(chain.read(int(int64_t(j)*T/samples),{s,specs[size_t(k)].channel},preprocess::Stage::Xbin,v.data())){
                for(size_t i=0;i<px;++i)mean[i]+=v[i];++n;
            }
            if(cancel)return err="Canceled",false;
            if(!n)return err="no frames for alignment",false;
            for(double& x:mean)x/=n;
            PlaneAlign a;a.plane=s;
            if(!dayalign::align({std::vector<double>(ref.begin(),ref.end())},{mean},H,Wo,dayalign::Options{},a.r,err))return false;
            a.map=dayalign::makeMap(a.r);alignment->planes.push_back(std::move(a));
        }
        alignUsed=artifacts.file("align.json",err);
        if(alignUsed.empty()||!alignment->save(alignUsed,err))return false;
        artifacts.firstAlias(alignUsed,baseName+(scanId.empty()?"":"_scan-"+scanId)+"_align.json");
    }
    json inputRecords=json::array();
    for(const auto& m:session){
        json paths=json::array();for(const auto& p:m.r->dataFiles())paths.push_back(absolutePath(p).u8string());
        inputRecords.push_back({{"name",m.name},{"path",absolutePath(m.file).u8string()},{"frames",m.r->T},{"data_files",paths},
                               {"identity",preprocess::recordingIdentity(*m.r)}});
    }
    if(!artifacts.record(inputRecords,motionRecordingFingerprint(session),scanId,which,err))return false;
    chain.align(alignment.get());
    if(alignment)report+="day alignment: "+u8(alignUsed)+"\n";
    // Each plane's lane (its motion)
    auto planeMotion = [&](const PlaneSpec& p) -> const PlaneMotion* {
        if (!mt) return nullptr;
        int lane = -1;
        for (size_t l = 0; lanes.size() > 1 && l < lanes.size(); ++l)
            if (std::find(lanes[l].begin(), lanes[l].end(), p.channel) != lanes[l].end()) lane = int(l);
        return mt->plane(p.path, lane);
    };
    // The detection's crop, known with the motion: whether it leaves the detector its region, before the recording is read
    if (mt) planeCrops(specs, *mt, lanes, W, H, xbin);
    if (o.cells && o.rois.empty())
        for (int k : which) {
            const PlaneSpec& ps = specs[size_t(k)];
            const auto margins = detectMargins(ps, o.marginAuto, o.margin, Wo, H, xbin);
            report += marginsLine(ps, o.marginAuto, margins);
            if (!checkDetectRegion(H, Wo, margins.data(), o.detectArea, o.detect.method, err))
                return err = ps.name + ": " + err + (o.marginAuto ? " (margins from the motion correction: check it, or give the margins by hand)" : ""), false;
        }
    Signal sig;
    sig.session = &session, sig.mt = mt.get(), sig.planes = specs, sig.readers = &readers, sig.W = W, sig.H = H, sig.Wo = Wo, sig.xbin = xbin;
    sig.strictAcquisition=o.preprocessing.filters.detect();
    if(floatScan||alignment)sig.chain=&chain;
    Signal filterSig=sig;filterSig.strictAcquisition=true;
    preprocess::Reader baseRead=[&](int t,int p,float* v){
        return sig.frame(t,{p},{v});
    };
    // The bin is fixed before Step 8. --auto only changes detector settings.
    const int bin = detectionBinSize(o.detect.method, T, o.nbins, o.tau, fs, o.binSize);
    const int nb = binCount(T, o.nbins, bin);
    preprocess::Reader signalRead=baseRead,detectRead=baseRead;
    struct FilterScratch {
        fs::path dir;
        ~FilterScratch(){if(!dir.empty()){std::error_code ec;neo2p::removeRunEntry(dir,ec);}}
    } filterScratch; // after FilteredMovie has closed/removed its files
    preprocess::FilteredMovie filtered;
    preprocess::FiniteFilter finite;
    const bool detectOnly=o.preprocessing.filters.detect()&&!o.preprocessing.filters.extract();
    const bool extractOnly=o.preprocessing.filters.extract()&&!o.preprocessing.filters.detect();
    const bool both=o.preprocessing.filters.detect()&&o.preprocessing.filters.extract();
    bool directBins=false;
    if(detectOnly&&o.preprocessing.filters.deepcad.enabled){
        const auto cuts=chain.boundaries();
        std::string why;
        if(o.autoSettings||o.preprocessing.noisePairs>0)why="frame-wise size/noise diagnostics requested";
        for(size_t i=1;i<cuts.size()&&why.empty();++i){
            const int begin=cuts[i-1],end=cuts[i];
            if(begin%bin||(i+1<cuts.size()&&end%bin)||begin/bin>=nb||end-begin<bin)
                why="a detection bin crosses a member boundary or a member has no complete bin";
            else if(!preprocess::deepCadBinFits(o.preprocessing.filters.deepcad,Wo,H,end-begin,bin))
                why="bin sum buffers exceed DeepCAD RAM budget";
        }
        if(why.empty()&&!preprocess::deepCadBinSupported(outDir,cancel,true))why="child does not support direct bin sums";
        if(cancel)return err="Canceled",false;
        directBins=why.empty();
        if(!directBins)report+="DeepCAD detection: full float backing file fallback ("+why+")\n";
    }
    const bool rawNoiseGuard=o.cells&&usesSuite2p(o.detect.method)&&o.preprocessing.filters.detect(); // never change none or legacy PCA detection
    const bool streamFilter=detectOnly&&o.preprocessing.filters.llr==denoise::Method::None&&!o.preprocessing.filters.deepcad.enabled;
    const preprocess::ShotModel shotModel=[&](int k,int m)->const preprocess::ShotNoise*{
        const auto it=shot.find(k);
        return it==shot.end()||m<0||size_t(m)>=it->second.size()?nullptr:&it->second[size_t(m)];
    };
    if(streamFilter){
        const auto t0=Clock::now();
        if(o.stage)o.stage("Filter preparation",0,0);
        if(!finite.init(Wo,H,T,which,chain.boundaries(),o.preprocessing.filters,shotModel,err))return false;
        // Only optional diagnostic reads use this random window. The main pass
        // reuses its own registered frames with a shared left/right halo.
        detectRead=[&](int t,int p,float* v){
            return finite.read(t,p,baseRead,v,[&](int j,int k,std::vector<uint64_t>& bits){
                std::vector<float> raw(px);return sig.frame(j,{k},{raw.data()},{&bits});
            });
        };
        prep["filter_storage"]="stream";
        report+=fmt("finite detection filter: bounded ring (radius %d), no temporary float movie; setup %.3f s\n",finite.radius(),since(t0));
    }else if(o.preprocessing.filters.active()){
        const auto t0=Clock::now();
        if(o.stage)o.stage("Filter preparation",0,0);
        json diagnostics=json::array();
        preprocess::FilterTiming timing;
        std::vector<fs::path> caches;
        if(o.preprocessing.filters.deepcad.enabled){
            prep["filter_storage"]=directBins?"streamed DeepCAD detection bin sums":"streamed DeepCAD member/lane NPY backing files";
            for(const auto& member:session)caches.push_back(cacheDir(*member.r));
        }
        preprocess::DeepCadLaneSupport support;
        if(o.preprocessing.filters.deepcad.enabled&&(mt||alignment))support=[&](int t,int p,int32_t* rows){
            const auto& s=specs[size_t(p)];return preprocess::deepCadMotionSupport(mt.get(),alignment.get(),s.path,s.channel,t,0,W,H,xbin,rows);
        };
        // Same policy as release-prep's detection bins: prefer local temp
        // storage with sufficient headroom, fall back to OUTDIR (not _cached).
        const auto cuts=chain.boundaries();
        // Both TEMP selection and the final scratch check use the exact
        // same liveness plan, including the observation callback's support.
        const uint64_t bytes=preprocess::filterScratchBytes(Wo,H,T,size_t(P),cuts,o.preprocessing.filters.deepcad.enabled,
            bool(support),true,directBins?bin:0,directBins?nb:0);
        std::error_code te;
        const auto local=ioPath(core::localcache::tempDir(te),112);  // the local cache's _temp, else TEMP
        const auto room=te?fs::space_info{}:neo2p::diskSpace(local,te);
        if(!te&&preprocess::filterScratchFits(room.available,bytes,uint64_t(256)<<20)){
            filterScratch.dir=createRunScratch(local,"neo2p-filter-",112,te);
        }
        const auto scratch=filterScratch.dir.empty()?outDir:filterScratch.dir;
        report+="filter temporary storage: "+u8(scratch)+(filterScratch.dir.empty()?" (output directory)":" (local temporary directory)")+"\n";
        // DeepCAD exports member/lane frames serially; retain the exact
        // registered observation bits from that very read for both sidecars.
        preprocess::Reader filterRead=baseRead;
        std::function<bool(int,int,std::vector<uint64_t>&)> exportInvalid;
        std::vector<uint64_t> exportBits;int exportT=-1,exportPlane=-1;
        filterRead=[&](int t,int p,float* v){
            exportBits.clear();exportT=t;exportPlane=p;
            return filterSig.frame(t,{p},{v},{&exportBits});
        };
        exportInvalid=[&](int t,int p,std::vector<uint64_t>& bits){
            if(t!=exportT||p!=exportPlane)return false;
            bits=exportBits;return true;
        };
        const bool ready=filtered.build(Wo,H,T,which,cuts,o.preprocessing.filters,filterRead,scratch,cancel,err,
            shotModel,o.threads,&diagnostics,&timing,caches,[&](const std::string& s){std::cout<<s<<std::endl;if(o.deepCadProgress)o.deepCadProgress(s);},support,
            directBins?bin:0,directBins?nb:0,exportInvalid);
        if(!diagnostics.empty()){
            prep["denoise_diagnostics"]=diagnostics;
            for(const auto& e:diagnostics)if(e.contains("deepcad")){
                const auto warning=e["deepcad"].value("device_warning",std::string());if(!warning.empty())report+=warning+"\n";
                const auto noise=e["deepcad"].value("temporal_noise",json::object());
                if(noise.value("warning",false))report+=noise.at("message").get<std::string>()+" (lag1="+noise.at("lag1").dump()+") ["+noise.value("diagnostic_source",std::string("registered"))+"]\n";
            }
            report+="Step 8 denoise: "+diagnostics.dump()+"\n";
        }
        if(!ready)return false;
        preprocess::Reader denoised=[&](int t,int p,float* v){return filtered.read(t,p,v);};
        if(o.preprocessing.filters.detect())detectRead=denoised;
        if(o.preprocessing.filters.extract())signalRead=denoised;
        report+=fmt("float filter preparation: %.3f s (%s)\n",since(t0),preprocess::filterScopeName(o.preprocessing.filters.scope));
        report+=fmt("materialized filter stages: registered read %.3f s, spatial/GAT %.3f s, temporal/core %.3f s, file write %.3f s\n",
            timing.read,timing.spatial,timing.temporal,timing.write);
    }
    std::map<int,json> noiseInfo;
    if(o.preprocessing.noisePairs>0){
        const auto noiseStart=Clock::now();
        if(o.stage)o.stage("Noise diagnostics",0,0);
        const auto dir=ioPath(outDir/"noise",80);
        fs::create_directories(dir,ec);if(ec)return err="cannot create noise diagnostics directory",false;
        int step=1;for(const auto& m:session)if(chain.geometry(m.t0).linesPerFrame%2)step=2;
        for(int k:which){
            const auto p=specs[size_t(k)];
            const auto cut=chain.boundaries();
            preprocess::Support support=[&](int t,int x,int y){return chain.measured(t,x,y);};
            auto measure=[&](const std::string& name,preprocess::Stage stage,const preprocess::Support& mask,preprocess::Reader read={}){
                const int sw=chain.width(stage);
                if(!read)read=[&](int t,int,float* v){return chain.read(t,{p.path,p.channel},stage,v);};
                json j;
                if(!preprocess::noiseDiagnostic(sw,H,cut,o.preprocessing.noisePairs,read,k,mask,step,
                    dir/fs::u8path("plane"+std::to_string(k)+"_"+name),j,cancel,err))return false;
                noiseInfo[k][name]=j;report+="noise plane "+std::to_string(k)+" "+name+" "+j.dump()+"\n";return true;
            };
            if(!measure("raw_measured",preprocess::Stage::Raw,support)||
               !measure("scan_measured",preprocess::Stage::Scan,support)||
               !measure("gap_filled",preprocess::Stage::Scan,{})||
               !measure("motion",preprocess::Stage::Motion,{})||
               !measure("xbin",preprocess::Stage::Xbin,{})||
               !measure("align",preprocess::Stage::Align,{}))return false;
            if(o.preprocessing.filters.active()){
                if(!measure(detectOnly?"filter_detect":extractOnly?"filter_extract":"filter_signal",preprocess::Stage::Align,{},extractOnly?signalRead:detectRead))return false;
            } else noiseInfo[k]["filter_off"]=noiseInfo[k]["align"];
        }
        report+=fmt("noise diagnostics: %.3f s\n",since(noiseStart));
    }

    // Auto: the cells' size from 200 frames spread over the recording of every plane run
    if (o.autoSettings) {
        // Matching the CNN input follows a diameter the user gives, never the estimate alone.
        if (o.detect.cnnMatchDiameter) return err = "cnnMatchDiameter needs a given diameter, not the automatic estimate", false;
        const auto autoStart=Clock::now();
        if(o.stage)o.stage("Auto size",0,0);
        std::vector<SizeEstimate> per(static_cast<size_t>(P));
        auto estimate=[&](int q,const std::vector<float>& mean){
            if(estimateDiameter(mean,Wo,H,umX,umY,per[size_t(q)]))
                report += fmt("auto: plane %d cells %.1f um (%.1f .. %.1f, %d blobs)%s\n", which[size_t(q)], per[size_t(q)].diameterUm, per[size_t(q)].q25Um,
                              per[size_t(q)].q75Um, per[size_t(q)].blobs, sizeTrusted(per[size_t(q)]) ? "" : " - noise's size, not used");
        };
        if(o.preprocessing.filters.detect()){
            prep["auto_size"]=json::array();
            std::vector<float> scratch(px);
            for(int q=0;q<P&&!cancel;++q){
                preprocess::AutoMean sample;
                const int plane=which[size_t(q)];
                if(!preprocess::sampleAutoMean(Wo,H,T,plane,detectRead,[&](int t,int k,std::vector<uint64_t>& bits){
                    return sig.frame(t,{k},{scratch.data()},{&bits});
                },cancel,sample,err))return false;
                const auto range=std::minmax_element(sample.counts.begin(),sample.counts.end());
                const size_t observed=std::count_if(sample.counts.begin(),sample.counts.end(),[](int n){return n>0;});
                report+=fmt("auto: plane %d acquired %d/%d sampled centers, observed pixels %zu/%zu, counts %d..%d\n",
                    plane,sample.acquired,std::min(200,T),observed,px,*range.first,*range.second);
                if(observed)estimate(q,sample.mean);
                prep["auto_size"].push_back({{"plane",plane},{"sampled_centers",std::min(200,T)},{"acquired_centers",sample.acquired},
                    {"observed_pixels",observed},{"count_min",*range.first},{"count_max",*range.second},
                    {"diameter_um",per[size_t(q)].diameterUm},{"blobs",per[size_t(q)].blobs},{"trusted",sizeTrusted(per[size_t(q)])}});
            }
        }else{
            // The ordinary, unfiltered grouped sampling contract is unchanged.
            const size_t nP = size_t(P);
            std::vector<std::vector<double>> sum(nP, std::vector<double>(px, 0.0));
            std::vector<std::vector<int>> counts(nP, std::vector<int>(px));
            std::vector<std::vector<float>> buf(nP, std::vector<float>(px));
            std::vector<float*> ptr;
            for (auto& b : buf) ptr.push_back(b.data());
            const int n = std::min(200, T);
            int got = 0;
            for (int j = 0; j < n && !cancel; ++j)
                if(sig.frame(int(int64_t(j)*T/n),which,ptr,{},true)){
                    ++got;
                    for(int q=0;q<P;++q)
                        for(size_t i=0;i<px;++i)if(neo2p::core::finiteBits(buf[size_t(q)][i]))sum[size_t(q)][i]+=buf[size_t(q)][i],++counts[size_t(q)][i];
                }
            for(int q=0;q<P&&got;++q){
                std::vector<float> mean(px);
                for(size_t i=0;i<px;++i)mean[i]=counts[size_t(q)][i]?float(sum[size_t(q)][i]/counts[size_t(q)][i]):std::numeric_limits<float>::quiet_NaN();
                estimate(q,mean);
            }
        }
        if (cancel) return err = "Canceled", false;
        const double um = medianTrusted(per);
        if (!(um > 0)) return err = "auto: no cell size found", false;
        const AutoSettings as = autoSettings(um, umY, umX);
        o.detect.diameter[0] = as.diameterPx[0], o.detect.diameter[1] = as.diameterPx[1];
        o.detect.spatialScale = as.spatialScale, o.minDiameterUm = as.minDiameterUm;
        o.detect.highpassNeuropil = as.spatialHpDetect, o.detect.lccdRadius = 0;  // (the LCCD radius: diameter / 2)
        report += fmt("auto: cells %.1f um -> diameter %.0f x %.0f px, spatial_scale %d, spatial_hp_detect %d px, min_size %.1f um\n", um,
                      as.diameterPx[0], as.diameterPx[1], as.spatialScale, as.spatialHpDetect, as.minDiameterUm);
        if(streamFilter)report+=fmt("auto size (finite diagnostic windows): %.3f s\n",since(autoStart));
    }

    if (o.detect.method == DetectMethod::NeoSoma) o.detect.somaTauBins = o.tau * fs / bin;

    // GUI runs already own the plane rollback. Keep CLI movie rollback alive until every
    // writer below has closed, including on errors after some planes have finished.
    std::optional<run_detail::RunFolders> movieFolders;
    // The ROIs given, per plane
    std::vector<PlaneRun> runs(static_cast<size_t>(P));
    for (int q = 0; q < P; ++q) runs[size_t(q)].k = which[size_t(q)];
    for (size_t i = 0; i < o.rois.size(); ++i) {
        const RoiInput& q = o.rois[i];
        int plane=q.plane;
        if(plane<0){
            const auto spec=std::find_if(specs.begin(),specs.end(),[&](const PlaneSpec& s){return s.path==q.path&&s.channel==q.channel;});
            if(spec==specs.end())return err=fmt("ROI %zu: path %d channel %d is not processed",i+1,q.path,q.channel),false;
            plane=int(spec-specs.begin());
        }
        auto it = std::find(which.begin(), which.end(), plane);
        if (it == which.end()) return err = fmt("ROI %zu: plane %d is not processed", i + 1, plane), false;
        std::vector<uint32_t> idx;
        if (!q.xpix.empty()) {
            for (size_t k = 0; k < q.xpix.size(); ++k) {
                if (q.xpix[k] < 0 || q.xpix[k] >= Wo || q.ypix[k] < 0 || q.ypix[k] >= H)
                    return err = fmt("ROI %zu: pixel (%d, %d) outside the %d x %d image", i + 1, q.xpix[k], q.ypix[k], Wo, H), false;
                idx.push_back(uint32_t(q.ypix[k]) * uint32_t(Wo) + uint32_t(q.xpix[k]));
            }
        } else {
            Roi roi;
            roi.plane = specs[size_t(plane)].path, roi.x = q.x, roi.y = q.y;
            idx = roiMask(roi, q.um / 2 / std::max(1e-6, umX), q.um / 2 / std::max(1e-6, umY), Wo, H);
            if (idx.empty()) return err = fmt("ROI %zu: no pixel at (%.1f, %.1f)", i + 1, q.x, q.y), false;
        }
        PlaneRun& p = runs[size_t(it - which.begin())];
        RoiStat s;
        for (uint32_t k : idx) s.ypix.push_back(int(k / uint32_t(Wo))), s.xpix.push_back(int(k % uint32_t(Wo)));
        s.lam.assign(idx.size(), 1.f);
        if (q.xpix.empty()) s.med[0] = int(std::lround(q.y)), s.med[1] = int(std::lround(q.x));
        else s.med[0] = int(s2p::median(s.ypix)), s.med[1] = int(s2p::median(s.xpix));
        p.given.push_back(std::move(s));
    }

    // Decide and allocate scratch before opening or removing any prior output.
    auto passPool = std::make_unique<motion::ThreadPool>(o.threads);
    const int K = passPool->size();
    struct Slot {
        std::vector<std::vector<uint64_t>> invalid;
        bool have = false;
        std::vector<std::vector<float>> v;  // per plane run
        std::vector<std::vector<float>> detect;
        std::vector<std::vector<float>> prepared;
        std::vector<std::vector<float>> raw;
        std::vector<preprocess::FilterCounts> counts;
        std::vector<uint8_t> valid;
    };
    const bool needRawFrames=!detectOnly&&rawNoiseGuard&&std::any_of(runs.begin(),runs.end(),[](const PlaneRun& p){return p.given.empty();});
    if(rawNoiseGuard&&o.detect.highpassTime<10){
        // The Gaussian's pre-denoise noise reference holds (2 radius + 1) bins a plane detected (high_pass below 10): said
        // before any file is opened, the planes with given ROIs not counted.
        const size_t detected=size_t(std::count_if(runs.begin(),runs.end(),[](const PlaneRun& p){return p.given.empty();}));
        const uint64_t need=BinnedDetectionNoise::bytes(px,o.detect.highpassTime)*uint64_t(detected),
            room=2*binningMemoryBudget(o.binningTestHooks?o.binningTestHooks->availableBytes:UINT64_MAX);
        if(need>room)
            return err=fmt("high_pass %d: the pre-denoise noise reference needs %.1f GB for %zu planes, more than the memory free for it (%.1f GB); "
                           "set high_pass to 10 or more, or run without denoise",o.detect.highpassTime,need/1e9,detected,room/1e9),false;
    }
    const int floatArrays=1+int(detectOnly&&!directBins)+int(needRawFrames)+int(streamFilter&&finite.needsPrepared());
    const size_t overhead=floatArrays*sizeof(std::vector<float>)+sizeof(std::vector<uint64_t>)+sizeof(uint8_t)+
        (streamFilter?sizeof(preprocess::FilterCounts):0);
    const uint64_t slotBytes=binningSlotBytes(P,px,size_t(floatArrays)*sizeof(float),size_t(H)*((size_t(Wo)+63)/64),overhead,sizeof(Slot));
    const int batch=boundedBinningSlots(2*K,T,slotBytes,
        binningMemoryBudget(o.binningTestHooks?o.binningTestHooks->availableBytes:UINT64_MAX),
        streamFilter?std::min(T-1,2*finite.radius()):0);
    if(!batch)return err="Invalid binning scratch dimensions",false;
    // A batch of output centres plus the left/right halo. Retain the halo
    // across batches; the next read never overwrites a frame in use. No
    // repeated registration or T*H*W intermediate movie for finite detect.
    const int ringSize=streamFilter?std::min(T,batch+2*finite.radius()):batch;
    if(o.binningTestHooks){o.binningTestHooks->slotBytes=slotBytes;o.binningTestHooks->slots=batch;o.binningTestHooks->ringSize=ringSize;}
    std::vector<Slot> slots;
    try {
        if(o.binningTestHooks&&o.binningTestHooks->failAllocation)throw std::bad_alloc();
        slots.resize(static_cast<size_t>(ringSize));
        for (Slot& s : slots) {
            s.v.assign(size_t(P),std::vector<float>(px));s.valid.resize(size_t(P));s.invalid.resize(size_t(P));
            if(detectOnly&&!directBins)s.detect.assign(size_t(P),std::vector<float>(px));
            if(needRawFrames)s.raw.assign(size_t(P),std::vector<float>(px));
            if(streamFilter&&finite.needsPrepared())s.prepared.assign(size_t(P),std::vector<float>(px));
            if(streamFilter)s.counts.resize(size_t(P));
        }
    } catch(const std::bad_alloc&) {return err="Binning scratch: out of memory",false;}
    auto slotAt=[&](int t)->Slot&{return slots[size_t(t%ringSize)];};
    const bool individual=floatScan||alignment||o.preprocessing.filters.detect();

    const bool selectRawScale=o.cells&&usesSuite2p(o.detect.method)&&o.preprocessing.filters.detect()&&o.preprocessing.filters.deepcad.enabled&&o.detect.spatialScale==0;
    // The bins the detection reads (a file a plane): kept (keepBinned) in each plane's folder; else written to a
    // folder of the local temporary directory, read back once and removed (2026-11-22: the output
    // folder is often on a NAS, and reading the bins back from there took the detection from 2.5 to 6.2 s a plane), or in
    // the plane's folder as before when the temporary directory has not the room. In the plane's folder they have a name
    // of their own until they become binned.npy with the plane's ops: a run that stops leaves an earlier run's
    // binned.npy with its ops. Whatever is left of them goes when this goes (the planes' writers, in `runs` made before
    // it, closed first).
    struct TempBins {
        fs::path dir;
        std::vector<fs::path> files;
        std::vector<PlaneRun>* runs = nullptr;
        bool clear() {
            std::error_code e;
            for (PlaneRun& p : *runs) {p.binned.close();p.rawScaleBinned.close();}
            for (const fs::path& f : files) neo2p::removeRunEntry(f, e);
            if (!dir.empty()) {neo2p::removeRunTree(dir, e);if(e)return false;}
            files.clear();dir.clear();
            return true;
        }
        ~TempBins() {clear();}
    } temp;
    temp.runs = &runs;
    const auto makesBins = [&](const PlaneRun& p) { return o.keepBinned || (o.cells && p.given.empty()); };
    uint64_t binnedBytes = 0;
    for (const PlaneRun& p : runs){
        if (makesBins(p)) binnedBytes += uint64_t(nb) * px * 4;
        if(selectRawScale&&p.given.empty())binnedBytes+=uint64_t(nb)*px*4;
    }
    if (!o.keepBinned && binnedBytes) {
        std::error_code te;
        const fs::path base = core::localcache::tempDir(te);  // the local cache's _temp, else TEMP 
        fs::space_info room = te ? fs::space_info{} : neo2p::diskSpace(base, te);
        if (o.binningTestHooks) room.available = std::min<uintmax_t>(room.available, o.binningTestHooks->tempBytes);
        if (!te && room.available >= binnedBytes + (uint64_t(256) << 20)) {
            temp.dir=createRunScratch(base,"neo2p-binned-",64,te);
        }
    }
    for(auto& p:runs)p.dir=ioPath(outDir/fs::u8path(fmt("plane%d",p.k)),80);
    auto openBins=[&](PlaneRun& p){
        if(makesBins(p)){
            p.binnedPath=temp.dir.empty()?ownRunFile(p.dir,"binned"):ioPath(temp.dir/fs::u8path(fmt("plane%d_binned.npy",p.k)));
            temp.files.push_back(p.binnedPath);
            if(!p.binned.open(p.binnedPath,"<f4",{nb,H,Wo}))return err="Cannot write: "+u8(p.binnedPath),false;
        }
        if(selectRawScale&&p.given.empty()){
            const auto t0=Clock::now();
            p.rawScalePath=ownRunFile(temp.dir.empty()?p.dir:temp.dir,"raw-scale");
            temp.files.push_back(p.rawScalePath);
            if(!p.rawScaleBinned.open(p.rawScalePath,"<f4",{nb,H,Wo}))return err="Cannot create raw scale bins",false;
            p.rawScaleIo+=since(t0);
        }
        return true;
    };
    // Directory creation alone is not enough: open every required local
    // bin leaf before committing to TEMP. On failure release them all and
    // account for the output-directory fallback in the space check below.
    if(!temp.dir.empty()){
        for(auto& p:runs)if(!openBins(p)){
            report+="Local detection bins unavailable; using output directory\n";
            if(!temp.clear())return err="Cannot clean failed local detection-bin directory: "+u8(temp.dir),false;
            err.clear();break;
        }
    }
    if (!temp.dir.empty()) report += "binned.npy: " + u8(temp.dir) + " (local, removed after the detection)\n";

    // What will be written, against the space there
    uint64_t needBytes = 0;
    for (const PlaneRun& p : runs) {
        const bool binnedFile = temp.dir.empty() && makesBins(p);  // (beside an earlier binned.npy, there until the plane is done)
        if(selectRawScale&&p.given.empty()&&temp.dir.empty())needBytes+=uint64_t(nb)*px*4;
        needBytes += px * 4 * 4 + (binnedFile ? uint64_t(nb) * px * 4 : 0) + (o.movie ? uint64_t(T) * px * 2 : 0) + (o.dataBin ? uint64_t(T) * px * 2 : 0) +
                     (o.cells ? uint64_t(p.given.empty() ? 2000 : p.given.size()) * uint64_t(T) * (rawExtract?28:12) : 0);  // traces and optional weight diagnostics
    }
    const fs::space_info sp = neo2p::diskSpace(outDir, ec);
    if (!ec && needBytes > sp.available)
        return err = fmt("not enough space: %.1f GB to write, %.1f GB free on %s", needBytes / 1e9, sp.available / 1e9, u8(outDir).c_str()), false;
    const double freeAfter = ec ? -1 : (double(sp.available) - double(needBytes)) / 1e9;

    // The pre-denoise noise references, allocated before any file is opened or emptied
    for (PlaneRun& p : runs)
        if(rawNoiseGuard&&p.given.empty())p.rawNoise=std::make_unique<BinnedDetectionNoise>(nb,px,o.detect.highpassTime);
    // An earlier binned.npy that cannot give way when its plane is done: said before the pass
    for (const PlaneRun& p : runs) {
        if (!makesBins(p)) continue;
        neo2p::RunEntry earlier;
        if (!neo2p::inspectRunEntry(p.dir / L"binned.npy", earlier, err)) return false;
        if ((o.keepBinned || earlier == neo2p::RunEntry::File) && !neo2p::checkRunFileReplaceable(p.dir / L"binned.npy", err)) return false;
    }
    // A locked data.bin must fail before any old image, trace or ROI is overwritten.
    if (!gui && o.dataBin) {
        movieFolders.emplace(report,err,true);
        if (!movieFolders->output(outDir)) return false;
        for (int k : which) {
            fs::path dir;
            if (!movieFolders->plane(k,dir)) return false;
        }
    }
    // The files, opened before the pass
    for (PlaneRun& p : runs) {
        fs::create_directories(p.dir, ec);
        if(ec)return err="Cannot create plane output: "+u8(p.dir),false;
        if (o.movie && !p.movie.open(p.dir / L"mov.npy", "<i2", {T, H, Wo})) return err = "Cannot write:" + u8(p.dir / L"mov.npy"), false;
        // the bins go to the file as they are done (the detection reads them back one plane at a time: RAM stays one
        // plane's binned movie, not all of them)
        if(temp.dir.empty()&&!openBins(p))return false;
        if (o.dataBin && !p.bin.open(p.dir / L"data.bin.new")) return err = "Cannot write:" + u8(p.dir / L"data.bin.new"), false;
        p.sum.assign(px, 0.0), p.sq.assign(px, 0.0), p.binCount.assign(size_t(nb), 0), p.there.assign(size_t(T), 0);
        p.invalidCount.assign(px, 0);
        p.mx.assign(px, -std::numeric_limits<float>::infinity());
        p.mn.assign(px, std::numeric_limits<float>::infinity());
    }

    // The pass, a batch of frames at a time.
    //   A: every frame of the batch on whichever thread is free: read, corrected, the planes' signal (Signal::frame).
    //   B: the sums and the bins, the pixels split among the threads, each pixel's frames in time order (so every
    //      value is added in the same order as frame by frame, and the results do not depend on the threads).
    //   Then the movie's rows written in order.
    std::vector<preprocess::FilterCounts> filterCounts(streamFilter?size_t(P)*finite.members():0);
    auto collectCounts=[&](int begin,int end){
        if(!o.preprocessing.filters.gat)return;
        for(int t=begin;t<end;++t)for(int pi=0;pi<P;++pi)
            filterCounts[size_t(pi)*finite.members()+finite.segment(t)].add(slotAt(t).counts[size_t(pi)]);
    };
    int loaded=0;
    double passRead=0,passSpatial=0,passTemporal=0,passAggregate=0,passWrite=0;
    std::vector<int16_t> mrow(px);

    // Two bounded batches let the writer consume the preceding batch during quantization.
    const size_t writeBatch = o.dataBin ? std::max<size_t>(1, std::min<size_t>(batch, (32u << 20) / sizeof(int16_t) / px)) : 0;
    std::vector<int16_t> quantized[2];
    int nextBuffer = 0;
    std::future<bool> writing;
    auto finishWrite = [&] { return !writing.valid() || writing.get(); };
    const int stripes = 4 * K;
    if (o.stage) o.stage("Reading (binning)", T, 0);  // the pass (as the registered path's stage)
    const auto p0 = Clock::now();
    for (int tb = 0; tb < T && !cancel; tb += batch) {
        const int n = std::min(batch, T - tb);
        const int firstInput=streamFilter?loaded:tb;
        const int endInput=streamFilter?std::min(T,tb+n+finite.radius()):tb+n;
        auto stageStart=Clock::now();
        std::atomic<int> next{0};
        passPool->run(K, [&](int) {
            for (int j; (j = firstInput+next++) < endInput && !cancel;) {
                Slot& sl = slotAt(j);
                if(!individual){
                    std::vector<float*> ptr;
                    for(auto& b:sl.v)ptr.push_back(b.data());
                    std::vector<std::vector<uint64_t>*> invalid;for(auto& b:sl.invalid)invalid.push_back(&b);
                    sl.have=sig.frame(j,which,ptr,invalid);
                    std::fill(sl.valid.begin(),sl.valid.end(),sl.have?1:0);
                }else{
                    sl.have=true;
                    for(int pi=0;pi<P;++pi){
                        sl.invalid[size_t(pi)].clear();
                        const int plane=which[size_t(pi)];
                        bool ok=!both?sig.frame(j,{plane},{sl.v[size_t(pi)].data()},{&sl.invalid[size_t(pi)]}):signalRead(j,plane,sl.v[size_t(pi)].data());
                        if(ok&&both){
                            // Read the measured support on the same registered grid.
                            // In a filtered signal run, raw samples remain the mask source.
                            NEO2P_THREAD_LOCAL(std::vector<float>, validityScratch);validityScratch.resize(px);
                            if(!sig.frame(j,{plane},{validityScratch.data()},{&sl.invalid[size_t(pi)]}))ok=false;
                        }
                        if(directBins&&ok!=filtered.valid(j,which[size_t(pi)]))
                            throw std::runtime_error("DeepCAD bin acquisition availability differs from signal");
                        if(detectOnly&&!streamFilter&&!directBins&&ok&&!detectRead(j,which[size_t(pi)],sl.detect[size_t(pi)].data()))
                            throw std::runtime_error("filtered frame availability differs from signal");
                        if(needRawFrames&&runs[size_t(pi)].rawNoise&&ok&&!baseRead(j,which[size_t(pi)],sl.raw[size_t(pi)].data()))
                            throw std::runtime_error("raw noise reference frame availability differs from filtered signal");
                        sl.valid[size_t(pi)]=ok;sl.have=sl.have&&ok;
                    }
                }
            }
        });
        if(passPool->failed())return err="preprocessing frame worker failed",false;
        if (cancel) break;
        if(streamFilter){
            passRead+=since(stageStart);
            loaded=endInput;
            stageStart=Clock::now();
            if(finite.needsPrepared()){
                passPool->run((endInput-firstInput)*P,[&](int job){
                    const int t=firstInput+job/P,pi=job%P;
                    Slot& s=slotAt(t);auto& c=s.counts[size_t(pi)];c={};
                    if(s.valid[size_t(pi)])
                        finite.prepare(t,pi,s.v[size_t(pi)].data(),s.prepared[size_t(pi)].data(),c,&s.invalid[size_t(pi)]);
                });
                if(passPool->failed())return err="spatial filter worker failed",false;
                collectCounts(firstInput,endInput);
            }
            passSpatial+=since(stageStart);
            stageStart=Clock::now();
            passPool->run(n*P,[&](int job){
                const int t=tb+job/P,pi=job%P;
                Slot& s=slotAt(t);auto& c=s.counts[size_t(pi)];c={};
                if(!s.valid[size_t(pi)])return;
                // Non-GAT tail frames need no detection result; GAT counts
                // include every valid centre, just as the old materialization.
                if(t>=nb*bin&&!o.preprocessing.filters.gat)return;
                const int begin=finite.first(t),end=finite.last(t);
                std::vector<const float*> taps; taps.reserve(size_t(end-begin+1));
                std::vector<const std::vector<uint64_t>*> masks; masks.reserve(taps.capacity());
                for(int j=begin;j<=end;++j){
                    const Slot& tap=slotAt(j);
                    taps.push_back(tap.valid[size_t(pi)]?
                        (finite.needsPrepared()?tap.prepared[size_t(pi)].data():tap.v[size_t(pi)].data()):nullptr);
                    masks.push_back(&tap.invalid[size_t(pi)]);
                }
                finite.reduce(t,pi,taps,s.detect[size_t(pi)].data(),c,masks);
            });
            if(passPool->failed())return err="temporal filter worker failed",false;
            collectCounts(tb,tb+n);
            passTemporal+=since(stageStart);
        }
        stageStart=Clock::now();
        for (int k = 0; k < n; ++k)  // the counts, in time order
            for (int pi=0;pi<P;++pi) {
                PlaneRun& p=runs[size_t(pi)];
                if (!slotAt(tb+k).valid[size_t(pi)]) continue;
                ++p.frames;
                p.there[size_t(tb + k)] = 1;
                const int bi = (tb + k) / bin;
                if (bi < nb) {
                    ++p.binCount[size_t(bi)];
                    if (!p.open.count(bi)) p.open[bi].assign(px, 0.f);
                    if(detectOnly&&!directBins&&!p.detectOpen.count(bi))p.detectOpen[bi].assign(px,0.f);
                    if(p.rawNoise&&!detectOnly&&!p.rawOpen.count(bi))p.rawOpen[bi].assign(px,0.f);
                    if (!slotAt(tb+k).invalid[pi].empty() && !p.binInvalidCount.count(bi))
                        p.binInvalidCount[bi].assign(px, 0);
                }
            }
        passPool->run(P * stripes, [&](int job) {
            const int pi = job / stripes, st = job % stripes;
            PlaneRun& p = runs[size_t(pi)];
            const int y0 = int(int64_t(H) * st / stripes), y1 = int(int64_t(H) * (st + 1) / stripes);
            double* a = p.sum.data();
            double* a2 = p.sq.data();
            for (int k = 0; k < n; ++k) {
                const Slot& sl = slotAt(tb+k);
                if (!sl.valid[size_t(pi)]) continue;
                const float* v = sl.v[size_t(pi)].data();
                const auto& bits = sl.invalid[pi];
                const int bi = (tb + k) / bin;
                float* b = bi < nb ? p.open.find(bi)->second.data() : nullptr;
                int* counts = b && !bits.empty() ? p.binInvalidCount.find(bi)->second.data() : nullptr;
                accumulateRows(Wo, y0, y1, v, bits, a, a2, b, p.invalidCount.data(), counts);
                if(bi<nb){
                    auto addMasked=[&](float* dst,const float* src){
                        const size_t i0=size_t(y0)*Wo,i1=size_t(y1)*Wo;
                        const size_t rw=(size_t(Wo)+63)/64;
                        for(size_t i=i0;i<i1;++i)if(bits.empty()||!(bits[i/Wo*rw+(i%Wo)/64]>>(i%Wo%64)&1ULL))dst[i]+=src[i];
                    };
                    if(detectOnly&&!directBins)addMasked(p.detectOpen.find(bi)->second.data(),sl.detect[size_t(pi)].data());
                    if(p.rawNoise&&!detectOnly)addMasked(p.rawOpen.find(bi)->second.data(),sl.raw[size_t(pi)].data());
                }
            }
        });
        if(streamFilter)passAggregate+=since(stageStart);
        stageStart=Clock::now();
        if (o.movie)
            for (int k = 0; k < n; ++k)
                for (int pi = 0; pi < P; ++pi) {
                    const Slot& sl = slotAt(tb+k);
                    const float* v=sl.valid[size_t(pi)]?sl.v[size_t(pi)].data():nullptr;
                    std::vector<float> extraction;
                    if(extractOnly){extraction.resize(px);v=signalRead(tb+k,which[size_t(pi)],extraction.data())?extraction.data():nullptr;}
                    for (size_t i = 0; i < px; ++i) mrow[i] = v ? int16_t(std::clamp<long>(std::lround(v[i]), -32768, 32767)) : int16_t(0);
                    if (!runs[size_t(pi)].movie.write(mrow.data(), px * 2)) return err = "Cannot write:mov.npy (disk full?)", false;
                }
        if (o.dataBin) {
            const size_t count = size_t(n) * P;
            for (size_t first = 0; first < count; first += writeBatch) {
                const int length = int(std::min(writeBatch, count - first));
                auto& buffer = quantized[nextBuffer];
                buffer.resize(size_t(length) * px);
                passPool->run(length, [&](int j) {
                    const size_t ordinal = first + j;
                    const int k = int(ordinal / P), pi = int(ordinal % P);
                    Slot& slot = slotAt(tb+k);
                    auto& values = slot.v[size_t(pi)];
                    int16_t* dst = buffer.data() + size_t(j) * px;
                    if (extractOnly?signalRead(tb+k,which[size_t(pi)],values.data()):
                        (slot.valid[size_t(pi)] || (!individual && sig.frame(tb + k, {which[size_t(pi)]}, {values.data()}))))
                        floatToInt16RoundEven(values.data(), dst, px);
                    else std::fill_n(dst, px, int16_t(0));
                });
                if (!finishWrite()) return err = "Cannot write data.bin (disk full?): " + u8(outDir), false;
                writing = std::async(std::launch::async, [&, first, length, data = buffer.data()] {
                    for (int j = 0; j < length; ++j)
                        if (!runs[(first + j) % P].bin.put(data + size_t(j) * px, px)) return false;
                    return true;
                });
                nextBuffer ^= 1;
            }
        }
        // the bins done: their means (NaN where none of a bin's frames was in the files), the maximum, to the file
        for (PlaneRun& p : runs)
            while (p.flushed < nb && (p.flushed + 1) * bin <= tb + n) {
                auto it = p.open.find(p.flushed);
                std::vector<float> b;
                if (it != p.open.end()) b = std::move(it->second), p.open.erase(it);
                else b.assign(px, 0.f);
                const auto counts = p.binInvalidCount.extract(p.flushed);
                const int frames = p.binCount[p.flushed];
                const bool cnnBins = o.cells && p.given.empty() && usesCnn(o.detect.method);
                const int* invalid = counts.empty() ? nullptr : counts.mapped().data();
                const int chunks = int(std::min<size_t>(stripes, (px + 65535) / 65536));
                passPool->run(chunks, [&](int chunk) {
                    const size_t begin = px * chunk / chunks, end = px * (chunk + 1) / chunks;
                    if (cnnBins && !detectOnly)
                        cnn::binMean(b.data() + begin, end - begin, frames, invalid ? invalid + begin : nullptr);
                    for (size_t i = begin; i < end; ++i) {
                        const int c = frames - (invalid ? invalid[i] : 0);
                        if (!cnnBins || detectOnly) b[i] = c ? b[i] / float(c) : std::numeric_limits<float>::quiet_NaN();
                        if (c) p.mx[i] = std::max(p.mx[i], b[i]), p.mn[i] = std::min(p.mn[i], b[i]);
                    }
                });
                if(p.rawNoise){
                    auto raw=b;
                    if(!detectOnly){
                        auto jt=p.rawOpen.find(p.flushed);raw.assign(px,0.f);
                        if(jt!=p.rawOpen.end()){raw=std::move(jt->second);p.rawOpen.erase(jt);}
                        for(size_t i=0;i<px;++i){const int n=frames-(invalid?invalid[i]:0);raw[i]=n?raw[i]/float(n):std::numeric_limits<float>::quiet_NaN();}
                    }
                    if(p.rawScaleBinned.isOpen()){
                        auto t0=Clock::now();if(!p.rawScaleBinned.write(raw.data(),px*4))return err="Cannot write raw scale bins",false;p.rawScaleIo+=since(t0);
                    }
                    // In pixels with no measured observation this bin, raw noise
                    // is not estimable. Filled bins for detection are handled below.
                    if(!p.rawNoise->add(raw.data()))return err="Cannot accumulate raw detection noise",false;
                }
                if(detectOnly){
                    if(directBins){if(!filtered.readBinSum(p.flushed,p.k,b.data()))return err="Cannot read DeepCAD detection bin sums",false;}
                    else {auto jt=p.detectOpen.find(p.flushed);if(jt!=p.detectOpen.end()){b=std::move(jt->second);p.detectOpen.erase(jt);}else b.assign(px,0.f);}
                    if (cnnBins) cnn::binMean(b.data(), px, frames, invalid);
                    else for(size_t i=0;i<px;++i){const int n=frames-(invalid?invalid[i]:0);b[i]=n?b[i]/float(n):std::numeric_limits<float>::quiet_NaN();}
                }
                if (cnnBins && usesMax(o.detect.method)) p.missing.add(b.data(), px);
                if (p.binned.isOpen() && !p.binned.write(b.data(), px * 4)) return err = "Cannot write: " + u8(p.binnedPath) + " (disk full?)", false;
                ++p.flushed;
            }
        if(streamFilter)passWrite+=since(stageStart);
        if (progress) *progress = tb + n;
    }
    if (cancel) return err = "Canceled", false;
    if (!finishWrite()) return err = "Cannot write data.bin (disk full?): " + u8(outDir), false;
    const double passS = since(p0);
    if(floatScan)report+="pass "+chain.takeReadTiming();
    if(streamFilter){
        const auto diagnostics=finite.diagnostics(filterCounts);
        if(!diagnostics.empty()){
            prep["denoise_diagnostics"]=diagnostics;
            report+="Step 8 denoise: "+diagnostics.dump()+"\n";
        }
        report+=fmt("stream pass stages (wall): registered read/warp %.3f s, spatial/GAT forward %.3f s, temporal/GAT inverse %.3f s, signal/bin accumulation %.3f s, bin/output write %.3f s; ring %d frames, each input read once\n",
            passRead,passSpatial,passTemporal,passAggregate,passWrite,ringSize);
    }

    passPool.reset();
    slots.clear();

    // The detection's region of plane p (yrange / xrange): the image less the margins (detectMargins), with an area its
    // bounding box inside that and its mask; for Max where enough bins have a value.
    const auto planeRegion = [&](const PlaneRun& p, const std::array<int, 4>& margins, DetectRegion& region, MaxRegionUse& use) {
        if (detectRegion(H, Wo, 0, 0, margins.data(), o.detectArea, region, err) &&
            (!usesMax(o.detect.method) || maxDetectRegion(p.missing, H, Wo, o.detect, region, use, err))) return true;
        return err = specs[size_t(p.k)].name + ": " + err, false;
    };
    // Whether every plane leaves Max its region, before an earlier run's images are replaced beside its ROIs and traces
    if (o.cells && usesMax(o.detect.method))
        for (const PlaneRun& p : runs) {
            DetectRegion region;
            MaxRegionUse use;
            if (p.given.empty() && !planeRegion(p, detectMargins(specs[size_t(p.k)], o.marginAuto, o.margin, Wo, H, xbin), region, use)) return false;
        }

    // The images, the detection, the traces, the settings
    const int optimizeQ = o.optimize && o.optimizePlane >= 0 ? int(std::find(which.begin(),which.end(),o.optimizePlane)-which.begin()) : 0;
    if (optimizeQ >= P) return err="Auto-optimize plane is not selected",false;
    for (int qi = 0; qi < P && !cancel; ++qi) {
        const int q = (qi + optimizeQ) % P;
        PlaneRun& p = runs[size_t(q)];
        const int k = p.k;
        const PlaneSpec& ps = specs[size_t(k)];
        // The bar after the frame pass (it stood full from the pass to the end): one step a plane.
        if (o.stage) o.stage(fmt("Detection and traces: %s (%d of %d)", ps.name.c_str(), qi + 1, P), P, qi);
        else if (progress) *progress = qi;
        const fs::path& dir = p.dir;
        if (!p.movie.close() || !p.binned.close() || !p.bin.close()) return err = "Cannot write:" + u8(dir), false;
        if(p.rawScaleBinned.isOpen()){
            auto t0=Clock::now();if(!p.rawScaleBinned.close())return err="Cannot close raw scale bins",false;
            p.rawScaleIo+=since(t0);
        }
        // data.bin: the new one put in place right before the plane's ops are written (an earlier run's stays with its ops
        // until then); a failure writing them takes it away again
        const fs::path binPath = dir / L"data.bin";
        bool placed = false;
        auto placeBin = [&] {
            if (!o.dataBin || placed) return true;
            placed = p.bin.place(binPath, artifacts.id(), k, cancel, err);
            return placed;
        };
        auto unplaceBin = [&] {
            std::error_code e;
            if (placed) neo2p::removeRunMovie(binPath, e), err += e ? " (could not remove data.bin: mismatched with previous ops; delete it before extracting again)" : " (data.bin was removed: run extraction again)";
        };
        std::vector<float> mean(px, 0.f);

        for (std::vector<float>* m : {&p.mx, &p.mn})
            for (float& v : *m)
                if (!neo2p::core::finiteBits(v)) v = 0;
        std::vector<float> sdi(px, 0.f);  // the Std image (n - 1) over every frame read
        for (size_t i = 0; i < px; ++i) {
            const double nu = p.frames - p.invalidCount[i];
            if (nu) mean[i] = float(p.sum[i] / nu);
            if (nu < 2) continue;
            const double m = p.sum[i] / nu;
            sdi[i] = float(std::sqrt(std::max(0.0, (p.sq[i] - nu * m * m) / (nu - 1))));
        }
        if (!writeNpy(dir / L"stdImg.npy", "<f4", {H, Wo}, sdi) || !writeNpy(dir / L"meanImg.npy", "<f4", {H, Wo}, mean) ||
            !writeNpy(dir / L"maxImg.npy", "<f4", {H, Wo}, p.mx) || !writeNpy(dir / L"minImg.npy", "<f4", {H, Wo}, p.mn))
            return err = "Cannot write:" + u8(dir), false;
        PlaneOutput po;
        po.plane = k, po.path = ps.path, po.channel = ps.channel, po.name = ps.name, po.bins = nb, po.referenceSeconds = refSeconds[size_t(ps.path)];
        const PlaneMotion* pm = planeMotion(ps);
        if (pm) {
            PlaneMotion::Shift sh;
            for (int t = 0; t < mt->T; ++t)
                for (int z = 0; z < mt->Z; ++z) {
                    if (t < int(p.there.size()) && !p.there[size_t(t)]) continue;  // a missing frame: not counted (Windows check 2026-11-28)
                    bool put = false;
                    if (pm->shiftAt(t, z, mt->T, mt->Z, mt->alongZ, sh, &put)) ++po.corrected, po.interpolated += put;
                }
        }
        json ops = {{"recording", u8(r.firstFile())},
                    {"recording_name", name},
                    {"name", ps.name},
                    {"path", ps.path},
                    {"channel", ps.channel},
                    {"delayed", ps.delayed},
                    {"Lx", Wo},
                    {"Ly", H},
                    {"nframes", T},
                    {"frames_read", p.frames},
                    {"fs", fs},
                    {"fs_from", fsFrom},
                    {"tau", o.tau},
                    {"bin", bin},
                    {"nbinned", nb},
                    {"denoise", o.denoise && usesSuite2p(o.detect.method)},
                    {"um_per_px", {umY, umX}},
                    {"xbin", xbin},
                    {"classifier", o.classifier},
                    {"ad_zero", r.cfg.adZero},
                    {"signal", fmt("AD channel %d, motion-corrected, x binned by %d, less the AD zero", ps.channel, xbin)},
                    {"ad_zero_subtracted", true},
                    {"baseline", "maximin"},
                    {"date_proc", int64_t(std::time(nullptr))},
                    {"pass_s", passS},
                    {"read_s", passS},
                    {"made_by", "neo2p --run (suite2p 1.1)"}};
        ops["preprocessing"]=prep;
        if(motionWarnings.count(k)){
            ops["motion_unmeasured"]=true;
            ops["motion_warning"]=motionWarnings.at(k);
        }
        if(neo2p::runPathExists(dir/"Valid.npy",ec)){
            // Ordinary --run does not publish Valid.npy. Do not leave an old
            // DeepCAD-only motion mask beside either kind of new result.
            try{std::ifstream old(dir/"ops.json");json j;if(old&&(old>>j)&&j.value("validity_mask",std::string())=="Valid.npy")neo2p::removeRunEntry(dir/"Valid.npy",ec);}catch(...){/* not ours */}
        }
        if(!scanId.empty()){
            ops["scan_calibration_file"]=u8(absolutePath(scanUsed));
            // Approximate *applied* low-frequency shift of odd rows relative to even
            // rows at the center (raw pixels). It is not another shift to apply.
            double shift=0,weight=0;bool fixed=true;json per=json::array();
            for(const auto& m:chain.calibration().at("members"))for(const auto& l:m.at("lanes")){
                if(l.at("plane")!=ps.path||l.at("lane")!=ps.channel)continue;
                const auto& e=l.at("estimate");const bool applied=e.at("applied").get<bool>();
                const auto& g=m.at("geometry");double v=0;
                if(applied){v=2*(e.at("phase_only").get<bool>()?e.at("applied_effective_phase").get<double>():
                        e.at("applied_delta").get<double>()+e.at("applied_tau").get<double>());
                    if(g.value("first_direction",0))v=-v;}
                const int n=m.at("frames");shift+=n*v;weight+=n;
                const bool memberFixed=g.at("lines_per_frame").get<int>()%2==0;
                fixed&=memberFixed;
                per.push_back({{"frames",n},{"bidiphase_subpixel",v},{"applied",applied},
                    {"fixed_row_parity",memberFixed}});
            }
            shift=weight?shift/weight:0;
            ops["bidiphase"]=std::lround(shift);ops["bidiphase_subpixel"]=shift;
            ops["bidiphase_members"]=per;ops["bidiphase_already_applied"]=true;
            ops["bidiphase_fixed_row_parity"]=fixed;
            ops["bidiphase_note"]="central raw-pixel low-frequency odd-row shift equivalent at even physical frame ordinal, frame-weighted; do not reapply";
        }
        if(alignment)ops["alignment_file"]=u8(absolutePath(alignUsed));
        if(noiseInfo.count(k))ops["noise_diagnostics"]=noiseInfo[k];
        if (o.motion != RunOptions::kNone && mt)
            ops["motion"] = {{"interpolation", interpolationName(mt->opt.interpolation)}, {"nonrigid", mt->opt.nonrigid},
                             {"block", mt->opt.block},
                             {"method", mt->opt.suite2p ? "suite2p" : "neo2p"},
                             {"whiten", mt->opt.whiten},
                             {"sigma", mt->opt.smoothSigma},
                             {"passes", mt->opt.passes},
                             {"max_rigid", mt->opt.maxRigid},
                             {"max_block", mt->opt.maxBlock},
                             {"reference", spreadReference(mt->opt, T, false) ? "spread" : "first"},
                             {"corrected", po.corrected},
                             {"interpolated", po.interpolated},
                             {"reference_s", po.referenceSeconds},
                             {"source", motionMode == RunOptions::kFile ? "file" : "measured"},
                             {"file", u8(fs::path("_run_artifacts")/motionUsed.parent_path().filename()/motionUsed.filename())}};
        if (o.motion != RunOptions::kNone && mt && mt->opt.blockH > 0)  // blocks not square (as the motion file's keys)
            ops["motion"]["block_h"] = mt->opt.blockH, ops["motion"]["block_um"] = mt->opt.blockUm;
        if (joined) {  // suite2p's names for the recordings of a session
            std::vector<std::string> files;
            std::vector<int> frames;
            for (const Member& m : session) files.push_back(u8(m.file)), frames.push_back(m.r->T);
            ops.update({{"filelist", files}, {"frames_per_file", frames}});
        }
        ops["run_id"]=artifacts.id();
        ops["recording_index"]=inputRecords;
        ops["motion_file"] = motionUsed.empty() ? std::string() : u8(absolutePath(motionUsed, ec));  // as the window's (a ROI added there reads it)
        if (o.dataBin) {
            ops["reg_file"] = u8(absolutePath(binPath, ec));  // suite2p's registered binary (int16)
            // What suite2p's manual ROIs read besides it: 0.14's batch_size and prctile_baseline at the top, 1.x's extraction /
            // dcnv_preprocess (every key of theirs), with this run's settings
            const ExtractOptions& ex = o.extract;
            ops["batch_size"] = 500;
            ops["prctile_baseline"] = 8.0;
            ops["extraction"] = {{"snr_threshold", 0.0},
                                 {"batch_size", 500},
                                 {"neuropil_extract", true},
                                 {"neuropil_coefficient", ex.neuropilCoefficient},
                                 {"inner_neuropil_radius", ex.innerNeuropilRadius},
                                 {"min_neuropil_pixels", ex.minNeuropilPixels},
                                 {"lam_percentile", ex.lamPercentile},
                                 {"allow_overlap", ex.allowOverlap},
                                 {"circular_neuropil", false}};
            ops["dcnv_preprocess"] = {{"baseline", "maximin"}, {"win_baseline", ex.winBaseline}, {"sig_baseline", ex.sigBaseline}, {"prctile_baseline", 8.0}};
        } else if (neo2p::runPathExists(binPath, ec)) {
            neo2p::removeRunMovie(binPath, ec);
            if (ec) report += fmt("plane%d: an earlier data.bin could not be removed (in use?): %s\n", k, u8(binPath).c_str());
        }
        // mov.npy of an earlier run is not this run's signal either (as data.bin above): removed when this run writes none.
        // A folder of that name is not the program's and stays.
        if (!o.movie) {
            const fs::path movPath = dir / L"mov.npy";
            neo2p::RunEntry kind;
            std::string why;
            if (neo2p::inspectRunEntry(movPath, kind, why) && kind == neo2p::RunEntry::File) {
                neo2p::removeRunEntry(movPath, ec);
                if (ec) report += fmt("plane%d: an earlier mov.npy could not be removed (in use?): %s\n", k, u8(movPath).c_str());
            }
        }
        bool classifierWritten=false;
        if (o.cells) {
            // Stage 3: the ROIs (detected on the binned movie cropped by the motion and the margins, or given), their traces
            // from the recording read again with the shifts applied, OASIS, the classifier (cells.h)
            const auto c0 = Clock::now();
            std::vector<RoiStat> stat;
            DetectOutput det;
            int y0 = 0, y1 = H, x0 = 0, x1 = Wo, Lyc = H, Lxc = Wo;
            if (p.given.empty()) {
                const auto margins = detectMargins(ps, o.marginAuto, o.margin, Wo, H, xbin);
                DetectRegion region;
                MaxRegionUse maxUse;
                if (!planeRegion(p, margins, region, maxUse)) return false;
                ops["margins"] = marginsJson(ps, o.marginAuto, o.margin, margins);
                if (maxUse.missing) ops["detect_missing"] = maxRegionJson(maxUse), report += maxRegionLine(ps.name, maxUse);
                y0 = region.y0, y1 = region.y1, x0 = region.x0, x1 = region.x1;
                Lyc = y1 - y0, Lxc = x1 - x0;
                ops["detect_region"] = {y0, y1, x0, x1};
                if (!o.detectArea.empty()) {
                    ops["detect_area"] = o.detectArea.polygons;
                    ops["detect_area_fraction"] = region.fraction;
                    report += fmt("%s: detection area %.1f%% of the image, rows %d .. %d, columns %d .. %d\n", ps.name.c_str(), 100 * region.fraction, y0, y1, x0, x1);
                }
                DetectOptions dop = o.detect;
                dop.threads = o.threads;
                dop.area = region.mask;
                DetectionScale rawScale;
                const bool rawSelected=!p.rawScalePath.empty();
                if(rawSelected){
                    auto t0=Clock::now();
                    std::vector<float> rawBins;std::vector<int64_t> rsh;
                    if(!readNpyAs(p.rawScalePath,"<f4",rsh,rawBins)||rsh!=std::vector<int64_t>{nb,H,Wo})
                        return err="Cannot read raw scale bins",false;
                    for(int b=0;b<nb;++b)for(int y=0;y<Lyc;++y)
                        std::memmove(&rawBins[(size_t(b)*Lyc+y)*Lxc],&rawBins[(size_t(b)*H+y+y0)*Wo+x0],size_t(Lxc)*4);
                    rawBins.resize(size_t(nb)*Lyc*Lxc);
                    neo2p::removeRunEntry(p.rawScalePath,ec);
                    p.rawScaleIo+=since(t0);
                    t0=Clock::now();
                    fillNonFiniteBins(rawBins,nb,Lyc,Lxc);
                    if(!estimateDetectionScale(rawBins,nb,Lyc,Lxc,dop,rawScale,err))return false;
                    const double voteS=since(t0);
                    dop.spatialScale=rawScale.index;
                    ops["deepcad_scale_selection"]={{"source","raw"},{"scale_index",rawScale.index},
                        {"scale_votes",std::vector<int>(rawScale.votes,rawScale.votes+5)},
                        {"estimate_s",voteS},{"raw_bins_io_s",p.rawScaleIo}};
                    report+=fmt("%s: DeepCAD raw-selected scale %d px, vote %.4f s, raw bins I/O %.4f s\n",
                        ps.name.c_str(),3<<rawScale.index,voteS,p.rawScaleIo);
                }else if(o.preprocessing.filters.detect()&&o.preprocessing.filters.deepcad.enabled){
                    ops["deepcad_scale_selection"]=usesSuite2p(dop.method)?json{{"source","fixed"},{"scale_index",dop.spatialScale}}:json{{"source","not_applicable"},{"reason","detector does not use Suite2p spatial scale"}};
                }
                std::vector<float> cm;  // the bins read back, cropped in place
                std::vector<int64_t> sh;
                if (!readNpyAs(p.binnedPath, "<f4", sh, cm) || sh.size() != 3 || sh[0] != nb || sh[1] != H || sh[2] != Wo)
                    return err = "Cannot read: " + u8(p.binnedPath), false;
                for (int b = 0; b < nb; ++b)
                    for (int y = 0; y < Lyc; ++y)
                        std::memmove(&cm[(size_t(b) * Lyc + size_t(y)) * Lxc], &cm[(size_t(b) * H + size_t(y + y0)) * Wo + size_t(x0)], size_t(Lxc) * 4);
                cm.resize(size_t(nb) * size_t(Lyc) * size_t(Lxc));
                // Cellpose-SAM's images from the bins as they were read, whatever is done to them for the other detector.
                std::shared_ptr<const cellpose::Projections> cellposeKept;
                if (usesCellpose(o.detect.method)) cellposeKept = cellpose::keep(cm, nb, Lyc, Lxc, o.threads);
                if (!o.keepBinned) neo2p::removeRunEntry(p.binnedPath, ec);  // only made for the detection
                auto denoiseDiag=[&](const char* label){
                    if(!o.denoise||o.preprocessing.noisePairs<=0)return true;
                    const auto rawCuts=chain.boundaries();std::vector<int> cuts{0};
                    std::vector<uint8_t> valid(size_t(nb),1);
                    for(int t=0;t<nb;++t)if(p.binCount[size_t(t)]!=bin)valid[size_t(t)]=0;
                    for(int c:rawCuts)if(c>0&&c<nb*bin){
                        if(c%bin)valid[size_t(c/bin)]=0; // mixed-recording bin is not a measurement here
                        const int next=(c+bin-1)/bin;
                        if(next>cuts.back()&&next<nb)cuts.push_back(next);
                    }
                    cuts.push_back(nb);const size_t pixels=size_t(Lyc)*Lxc;
                    preprocess::Reader get=[&](int b,int,float* dst){if(!valid[size_t(b)])return false;std::copy_n(cm.data()+size_t(b)*pixels,pixels,dst);return true;};
                    json d;
                    if(!preprocess::noiseDiagnostic(Lxc,Lyc,cuts,o.preprocessing.noisePairs,get,k,{},1,
                        outDir/"noise"/fs::u8path("plane"+std::to_string(k)+"_"+label),d,cancel,err))return false;
                    d["unit"]="cropped detection bins";d["frames_per_bin"]=bin;d["crop"]={y0,y1,x0,x1};
                    ops["noise_diagnostics"][label]=d;report+="noise plane "+std::to_string(k)+" "+label+" "+d.dump()+"\n";
                    return true;
                };
                if (o.optimize && qi == 0) {
                    const ::s2p::OptimizeOptions base{o.detect, o.denoise, o.denoiseBlock, o.threads, o.extract.neuropilCoefficient, o.classifier,
                                                      o.optimizeTrials, o.optimizeBins};
                    ::s2p::OptimizeResult search;
                    if (!::s2p::optimizeDetectBinned(cm, nb, Lyc, Lxc, umY, umX, base, search, err, cancel)) return false;
                    ops["optimize_s"] = search.totalSeconds;
                    ops["optimize_best"] = {search.bestIndex, search.lccdBestIndex};
                    for (const auto& trial : search.trials)
                        ops["optimize_trials"].push_back({{"denoise", trial.denoise}, {"scale", trial.spatialScale},
                            {"threshold", trial.thresholdScaling}, {"radius", trial.lccdRadius}, {"z", trial.lccdThreshold},
                            {"soma_z", trial.somaThreshold},
                            {"rois", trial.rois}, {"good", trial.goodRois}, {"tp_hat", trial.tpHat}, {"score", trial.score}});
                    search.cropY0 += y0, search.cropY1 += y0, search.cropX0 += x0, search.cropX1 += x0;
                    report += fmt("Auto-optimize on plane%d\n", k) + ::s2p::optimizeReport(search);
                    ::s2p::applyOptimizeResult(search, o.detect, o.denoise);
                    if(o.optimized)*o.optimized=search;
                }
                if (o.detect.method != DetectMethod::NeoSoma && !usesCnn(o.detect.method))
                    fillNonFiniteBins(cm, nb, Lyc, Lxc);
                if (maxUse.missing) interpolateMissingBins(cm, nb, Lyc, Lxc);
                if (!rawSelected) { dop = o.detect; dop.threads = o.threads; dop.area = region.mask; }
                dop.cellposeProjections = cellposeKept;
                const bool appliedDenoise = o.denoise && usesSuite2p(o.detect.method);
                ops["denoise"] = appliedDenoise;
                LccdBlocks originalBlocks;
                if(!denoiseDiag("denoise_before"))return false;
                if (appliedDenoise) {
                    if (o.detect.method == DetectMethod::Hybrid &&
                        !makeLccdBlocks(cm, nb, Lyc, Lxc, o.threads, originalBlocks, err, &cancel)) return false;
                    if (!pcaDenoise(cm, nb, Lyc, Lxc, o.denoiseBlock, o.threads, false, &cancel))
                        return err = cancel ? "Canceled" : "denoise failed", false;
                }
                if(!denoiseDiag("denoise_after"))return false;
                std::vector<float> rawNoise;
                if(p.rawNoise){
                    std::vector<float> full;
                    if(!p.rawNoise->finish(full))return err=ps.name+": incomplete raw detection noise",false;
                    p.rawNoise.reset();rawNoise.resize(size_t(Lyc)*Lxc);
                    for(int y=0;y<Lyc;++y)std::copy_n(full.data()+size_t(y+y0)*Wo+x0,Lxc,rawNoise.data()+size_t(y)*Lxc);
                    dop.rawNoiseFloorRatio=kDenoiseNoiseFloorRatio;dop.rawNoiseFloorQuantile=-1;
                }
                const auto* blocks = originalBlocks.maps.empty() ? nullptr : &originalBlocks;
                if (!detectWithMethod(cm, nb, Lyc, Lxc, y0, x0, H, Wo, dop, det, err, &cancel, blocks, rawNoise.empty()?nullptr:&rawNoise)) return err = ps.name + ": " + err, false;
                if(det.limitReached){const auto warning=ps.name+": "+detectionLimitWarning(dop,det);report+=warning+"\n";std::cerr<<warning<<std::endl;}
                ops["detection_limit_reached"]=det.limitReached;
                if (usesCnn(dop.method)) addCnnMetadata(ops, dop, det);
                if (usesCellpose(dop.method)) addCellposeMetadata(ops, dop, det);
                if (dop.method == DetectMethod::NeoSoma) addSomaMetadata(ops, dop, det, p.there);
                if(det.limitReached)ops["detection_warning"]=detectionLimitWarning(dop,det);
                if(det.limitReached&&det.nextScore>0)ops["detection_next_score"]=det.nextScore,ops["detection_score_threshold"]=det.energyThreshold;
                if(rawSelected)useDetectionScale(det,rawScale);
                if(!rawNoise.empty()){
                    ops["detect_noise_reference"]={{"mode","raw_floor"},{"ratio_used",det.noiseFloorRatioUsed},{"activity_threshold",det.activityThreshold}};
                    report+=fmt("%s: raw detection noise floor %.3f, activity threshold %.2f\n",ps.name.c_str(),det.noiseFloorRatioUsed,det.activityThreshold);
                }
                stat = std::move(det.stat);
            } else {
                stat = p.given;
                DetectOptions dop = o.detect;
                dop.somaCrop = false, dop.maxOverlap = 1, dop.npixNormMin = -1e30, dop.npixNormMax = 1e30;
                roiStats(stat, H, Wo, dop);
            }
            const double detS = since(c0);
            ExtractOptions eo = o.extract;
            eo.fs = fs, eo.tau = o.tau, eo.threads = o.threads;
            const std::vector<int> one = {k};
            auto frame = [&](int t,float* buf){
                if (cancel) return false;
                if(!o.preprocessing.filters.extract())return sig.frame(t,one,{buf},{},true);
                if(!signalRead(t,k,buf))return false;
                std::vector<uint64_t> invalid;std::vector<float> scratch(px);
                if(!filterSig.frame(t,one,{scratch.data()},{&invalid}))return false;
                if(!invalid.empty())for(size_t i=0;i<px;++i)if(invalid[i/Wo*((Wo+63)/64)+(i%Wo)/64]>>(i%Wo%64)&1ULL)buf[i]=std::numeric_limits<float>::quiet_NaN();
                return true;
            };
            CellsOutput co;
            std::string cellsLine;
            const auto c1 = Clock::now();
            shapeStats(stat, umY, umX, true);  // roughness, solidity into stat
            TraceExtractor alternate;
            auto writeWeights=[&](const RawTraceDiagnostics& d,size_t n){
                const std::vector<int64_t> sh{int64_t(n),T};
                return writeNpy(dir/"F_weight_sq.npy","<f4",sh,d.cellSq)&&writeNpy(dir/"Fneu_weight_sq.npy","<f4",sh,d.neuSq)&&
                    writeNpy(dir/"F_weight_mass.npy","<f4",sh,d.cellMass)&&writeNpy(dir/"Fneu_weight_mass.npy","<f4",sh,d.neuMass);
            };
            if(rawExtract){
                alternate=[&](const Masks& masks,std::vector<float>& F,std::vector<float>& Fn,std::string& e){
                    RawTraceDiagnostics d;
                    RawTraceFrame get=[&](int t,float* v,float*,motion::Result& shift){
                        if(o.traces)++o.traces->frames;
                        if(!chain.read(t,{ps.path,ps.channel},preprocess::Stage::Scan,v))return false;
                        if(mt)mt->shiftForLane(ps.path,ps.channel,t,0,W,H,shift);
                        return true;
                    };
                    const auto* a=alignment?alignment->plane(ps.path):nullptr;
                    if(!extractRawTraces(masks,T,W,H,xbin,a?&a->map:nullptr,eo.rawMode,get,eo.threads,cancel,F,Fn,d,false,e))return false;
                    return writeWeights(d,masks.cell.size())||(e="cannot write raw extraction weight diagnostics",false);
                };
                ops["raw_extraction"]={{"mode",rawExtractName(eo.rawMode)},{"grid","pre-motion float, after scan if requested"},
                    {"weight_sum","preserved; motion edge repeat, day alignment zero fill"},{"xbin",xbin},
                    {"weight_sq","F_weight_sq.npy, Fneu_weight_sq.npy; independent input noise variance factor"},
                    {"weight_mass","F_weight_mass.npy, Fneu_weight_mass.npy"},
                    {"diagnostic_limit","scan correction/stored gaps can correlate raw samples; neuropil subtraction also has covariance"}};
            } else for(const auto* f:{"F_weight_sq.npy","Fneu_weight_sq.npy","F_weight_mass.npy","Fneu_weight_mass.npy"})neo2p::removeRunEntry(dir/f,ec);
            if (!stat.empty() && !cellsAndSave(stat, H, Wo, T, frame, eo, o.classifier, dir, co, cellsLine, err,&cancel,alternate,o.traces)) return cancel ? (err = "Canceled", false) : (err = ps.name + ": " + err, false);
            if (stat.empty()) {  // the files still there (empty)
                if(rawExtract&&!writeWeights({},0))return err="cannot write empty raw extraction weight diagnostics",false;
                for (const wchar_t* f : {L"F.npy", L"Fneu.npy", L"spks.npy"}) writeNpy(dir / f, "<f4", {0, T}, std::vector<float>());
                writeStatNpy(dir / L"stat.npy", stat, err), writeStatJson(dir / L"stat.json", stat, err);
                cellsLine = "no ROIs\n";
            }
            if (co.iscell.empty()) {  // no classifier: every ROI a cell, its probability unknown (NaN)
                for (size_t i = 0; i < stat.size(); ++i) co.iscell.push_back(1), co.iscell.push_back(std::numeric_limits<double>::quiet_NaN());
                writeNpy(dir / L"iscell.npy", "<f8", {int64_t(stat.size()), 2}, co.iscell);
            }
            int small = 0;
            if (o.minDiameterUm > 0 && !stat.empty()) {  // the small ones not cells (the classifier's labels kept)
                small = markSmall(stat, co.iscell, o.minDiameterUm, umX, umY);
                if (small && !neo2p::runPathExists(dir / L"iscell_classifier.npy", ec)) classifierWritten=fs::copy_file(dir / L"iscell.npy", dir / L"iscell_classifier.npy", ec);
                if (small) writeNpy(dir / L"iscell.npy", "<f8", {int64_t(stat.size()), 2}, co.iscell);
            }
            const double extS = since(c1);
            po.rois = int(stat.size());
            for (size_t i = 0; i < co.iscell.size(); i += 2) po.cells += co.iscell[i] > 0;
            const double aspect = o.detect.diameter[1] > 0 ? o.detect.diameter[0] / o.detect.diameter[1] : 1.0;
            ops.update({{"crop", {y0, y1, x0, x1}},
                        {"detect", detectJson(o.detect)},
                        {"extract", extractJson(eo)},
                        {"spatscale_pix", det.spatscalePix},
                        {"scale_estimated", det.scaleEstimated},
                        {"scale_votes", std::vector<int>(det.scaleVotes, det.scaleVotes + 5)},
                        {"found", det.found},
                        {"rois", po.rois},
                        {"cells", po.cells},
                        {"source", !p.given.empty() ? "given (--rois)" :
                                   o.detect.method == DetectMethod::CellposeSam ? "detected (Cellpose-SAM)" :
                                   o.detect.method == DetectMethod::MaxCellposeSam ? std::string("detected (") + cnnModelName(o.detect.cnnModel) + " x Cellpose-SAM)" :
                                   o.detect.method == DetectMethod::Suite2pCellposeSam ? "detected (suite2p 1.1 sparsery x Cellpose-SAM)" :
                                   o.detect.method == DetectMethod::NeoSomaResidualCnn ? std::string("detected (") + cnnModelName(o.detect.cnnModel) + ")" :
                                   o.detect.method == DetectMethod::NeoSomaCnn ? "detected (neoSoma CNN 1.0 Light)" :
                                   o.detect.method == DetectMethod::NeoSoma ? "detected (neoSoma)" :
                                   o.detect.method == DetectMethod::Lccd ? "detected (LCCD)" :
                                   o.detect.method == DetectMethod::Hybrid ? "detected (Suite2p + LCCD)" :
                                   "detected (suite2p 1.1 sparsery)"},
                        {"min_diameter_um", o.minDiameterUm},
                        {"too_small", small},
                        {"detect_s", detS},
                        {"extract_s", extS},
                        {"mask_trace_s", co.extractSeconds},
                        {"dcnv_s", co.deconvSeconds},
                        {"yrange", {y0, y1}},
                        {"xrange", {x0, x1}},
                        {"Lyc", Lyc},
                        {"Lxc", Lxc},
                        {"diameter", {o.detect.diameter[0], o.detect.diameter[1]}},
                        {"aspect", aspect},
                        {"nchannels", 1},
                        {"functional_chan", 1},
                        {"chan2_thres", 0.6},
                        {"save_path", absolutePath(dir).u8string()}});
            ops.update(detectJson(o.detect));
            ops.update(extractJson(eo));
            if (p.given.empty()) {
                motion::ThreadPool epool(o.threads);
                const auto enhanced = enhancedMean(mean, H, Wo, det.spatscalePix, aspect, epool);
                if (!placeBin()) return false;
                if (!writeNpy(dir / L"meanImgE.npy", "<f4", {H, Wo}, enhanced) || !writeNpy(dir / L"Vcorr.npy", "<f4", {Lyc, Lxc}, det.Vcorr) ||
                    !writeNpy(dir / L"max_proj.npy", "<f4", {Lyc, Lxc}, det.maxProj))
                    return err = "Cannot write suite2p images: " + u8(dir), unplaceBin(), false;
                if (!writeOpsNpy(dir, ops, err)) return unplaceBin(), false;  // suite2p's ops.npy (needs its images)
            }
            std::string sc;
            if (p.given.empty()) {  // suite2p's scale: the 50 strongest peaks' vote
                sc = fmt(", spatial scale %d px", det.spatscalePix);
                if (usesCnn(o.detect.method)) {
                    sc += " (native), " + cnnReport(det.cnn);
                    if (!det.cnn.fallback.empty()) std::cerr << cnnReport(det.cnn) << "\n";
                } else if (o.detect.method == DetectMethod::CellposeSam) {
                    sc += " (the diameter given)";
                } else if (o.detect.method == DetectMethod::NeoSoma) {
                    sc += " (NeoSoma diameter), polarity " + somaPolarityReport(o.detect.somaPolarity, det.somaPolarityUsed);
                } else if (o.detect.method == DetectMethod::Lccd) {
                    sc += " (LCCD diameter)";
                } else if (o.detect.method == DetectMethod::Hybrid) {
                    sc += " (Hybrid)";
                } else if (o.detect.spatialScale == 0) {
                    const int* v = det.scaleVotes;
                    std::vector<int> w(v, v + 5);
                    std::sort(w.rbegin(), w.rend());
                    sc += fmt(" (votes %d / %d / %d / %d / %d)", v[0], v[1], v[2], v[3], v[4]);
                    if (w[0] - w[1] <= 5) sc += " -- a close vote: --spatial-scale N (1 .. 4) fixes it";
                } else {
                    sc += " (given)";
                }
                if (usesCellpose(o.detect.method)) sc += ", " + cellposeReport(o.detect, det.cellpose);
            }
            report += fmt("plane%d %s: cells %s (detection %.1f s%s), ", k, ps.name.c_str(), p.given.empty() ? "detected" : "given", detS, sc.c_str()) + cellsLine;
            if (small) report += fmt("  %d not cells: under %.1f um\n", small, o.minDiameterUm);
        }
        BinnedSwap bins(dir, err);
        if (makesBins(p) && !bins.place(o.keepBinned ? p.binnedPath : fs::path(), ownRunFile(dir, "earlier-binned"))) return unplaceBin(), false;
        if (!placeBin()) return false;
        {
            std::ofstream f(dir / L"ops.json", std::ios::binary | std::ios::trunc);
            f << ops.dump(1) << "\n";
            f.close();
            if (f.fail()) return err = "Cannot write:" + u8(dir / L"ops.json"), unplaceBin(), false;
        }
        bins.keep(report);
        out.push_back(po);
        if (progress) *progress = qi + 1;
        if (o.cells && p.given.empty())
            historyPlanes.push_back({{"plane", k}, {"detector", detectMethodName(o.detect.method)},
                                     {"written_files", neo2p::runResultFiles(dir,classifierWritten)}, {"vmult_bins", o.detect.vmultBins > 0 ? o.detect.vmultBins : nb}, {"ops", std::move(ops)}});
        report += fmt("plane%d %s: %d / %d frames read, %s, %d bins of %d frames\n", k, ps.name.c_str(), p.frames, T,
                      o.motion == RunOptions::kNone ? "no motion correction" : pm ? (po.interpolated ? fmt("%d corrected (%d of them by the shifts of the frames beside them)", po.corrected, po.interpolated) : fmt("%d corrected", po.corrected)).c_str() : "not corrected (no shifts)", nb, bin);
    }
    if (cancel) return err = "Canceled", false;
    // The lines about the whole run (the window's log: not under the last plane)
    if (o.stage) o.stage("Run summary", P, P);  // the bar left full
    report += fmt("%d x %d px (x binned by %d), T %d, fs %.3f Hz (%s), bin %d frames (tau %.2f s, nbins %d), %d planes\n", Wo, H, xbin, T, fs, fsFrom.c_str(), bin,
                  o.tau, o.nbins, P);
    report += fmt("motion %.1f s, the pass %.1f s (%.1f frames/s, %d threads)\n", motionS, passS, passS > 0 ? T / passS : 0.0, K);
    if(floatScan)report+="extraction "+chain.takeReadTiming();
#ifdef _WIN32
    if(o.preprocessing.filters.active()&&o.preprocessing.filters.deepcad.enabled){
        PROCESS_MEMORY_COUNTERS_EX m{};m.cb=sizeof(m);
        if(K32GetProcessMemoryInfo(GetCurrentProcess(),reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&m),sizeof(m)))
            report+=fmt("DeepCAD parent process peak working set %.1f MiB, peak commit %.1f MiB (includes detection/extraction, excludes child)\n",
                double(m.PeakWorkingSetSize)/(1024*1024),double(m.PeakPagefileUsage)/(1024*1024));
    }
#endif
    if (freeAfter >= 0 && freeAfter < 20) report += fmt("warning: %.1f GB left on the disk\n", freeAfter);
    if (!historyPlanes.empty()) {
        std::vector<std::string> files;
        std::vector<int> frames;
        for (const Member& member : session) {
            files.push_back(u8(member.file));
            frames.push_back(member.r->T);
        }
        history={{"program", gui?"neo2p-view":"neo2p"},
                                      {"settings", [&]{auto s=signalSettings(o,o.nbins,o.xbin);
                                          s["fs"]=o.fs;s["keepBinned"]=o.keepBinned;s["writeBin"]=o.dataBin;
                                          s["registration"]={{"mode",o.motion==RunOptions::kNone?3:o.motion==RunOptions::kFile?2:o.motion==RunOptions::kAuto?0:o.motion==RunOptions::kCache?4:1},
                                              {"nonrigid",o.mc.nonrigid},{"block",o.mc.side()},{"blockUm",o.mc.blockUm},
                                              {"interpolation",o.interpolation?int(*o.interpolation):-1}};
                                          return s;}()},

                                      {"mode", o.optimize ? "auto-optimize" : "run"},
                                      {"recordings", files},
                                      {"frames_per_recording", frames},
                                      {"decimate_x", o.xbin < 0},
                                      {"margins_px", o.marginAuto ? json("auto") : json(o.margin)},
                                      {"detect_area", o.detectArea.polygons},
                                      {"max_bins", o.nbins},
                                      {"denoise_block_px", o.denoiseBlock},
                                      {"threads", o.threads},
                                      {"planes", std::move(historyPlanes)}};
    }
    return !movieFolders || movieFolders->keep();
}

}  // namespace neo2p
