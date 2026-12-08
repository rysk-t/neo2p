// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
// The suite2p method (Options::suite2p) follows suite2p 1.1 (https://github.com/MouseLand/suite2p), Copyright (C) 2023 Howard Hughes Medical Institute, Authored by Carsen Stringer and Marius Pachitariu; GPL-3.0: registration/rigid.py,
// nonrigid.py, register.py. Modified: translated to C++ for neo2p (2026).

// Online non-rigid motion correction for the acquisition software (on the PC that receives the
// live frames, not on the acquisition PC). Block phase correlation, as Suite2p / NoRMCorre do it:
//
//   1. rigid    phase correlation of the frame against the plane's reference over the central part
//               (a power of two, at most 512 x 512), searched within maxRigid px; parabola subpixel.
//   2. blocks   B x B blocks (B a power of two, 128 by default) overlapping by about half, each taken
//               from the frame where the rigid shift puts it and phase-correlated against the same
//               block of the reference, within maxBlock px of the rigid shift. A block whose peak does
//               not stand out (peak / the highest value away from it < minRatioBlock) takes its
//               neighbours' correlations pooled, as suite2p does (2026-10-25; before: the median of the
//               good blocks).
//   3. apply    each pixel's shift interpolated bilinearly between the block centres, every channel
//               resampled bilinearly (edges: the nearest pixel).
// Phase correlation: both spectra whitened (divided by their magnitude), the reference's smoothed by
// a Gaussian (smoothSigma px) so that pixel noise does not decide the peak; the blocks mean-subtracted
// and tapered at their edges.
//
// Shifts are where the frame's content is against the reference: corrected(x, y) = frame(x + dx, y + dy).
//
// The reference of a plane: the first refFrames frames, averaged, then rigidly aligned to that mean
// and averaged again (twice); every channel is kept (it can be shown), the registration image is the
// chosen channel (or the sum of all). The viewer, which has the whole recording, makes it from frames
// spread over it instead (buildReferenceSuite2p).
//
// FFT: Intel MKL (DFTI, single precision) when the build has it, else a plain radix-2 FFT (the GCC
// build; slower). The blocks and the resampling are spread over a thread pool.
#pragma once
#include "interpolation.h"

#include <atomic>
#include <complex>
#include <exception>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "frame.h"

namespace neo2p::core::motion {

// Runs fn(0 .. count-1) on its workers and the calling thread; returns when all are done. Fewer workers than asked
// when some cannot be started (size() is how many there are, the calling thread included). An exception from fn: the
// rest of the batch skipped, the first one thrown by run once all have stopped (review 2026-11-26: on a worker it had
// ended the process).
class ThreadPool {
public:
    explicit ThreadPool(int threads = 0);  // 0: one per logical processor
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    int size() const { return int(workers_.size()) + 1; }
    void run(int count, const std::function<void(int)>& fn);
    // fn has thrown in this batch: a callback that takes several items in turn stops taking more.
    bool failed() const { return failed_; }

private:
    void work();
    void call(const std::function<void(int)>& fn, int i);  // fn(i), its exception kept in error_
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_, doneCv_;
    const std::function<void(int)>* fn_ = nullptr;
    int count_ = 0, active_ = 0;
    std::atomic<int> next_{0};
    uint64_t generation_ = 0;
    bool quit_ = false;
    std::exception_ptr error_;
    std::atomic<bool> failed_{false};
};

// 2-D complex FFT (single precision) of nx x ny (powers of two), in place, row-major; inverse scaled
// by 1 / (nx ny). One per thread. MKL's DFT when built with it; otherwise our own (no library): radix 2 over
// strips of kLanes columns (then of kLanes rows), each strip copied into split re / im rows so that every
// butterfly is a loop over the lanes the compiler vectorises (2026-11-14, in place of a radix 2 per row and
// per column, about 2x slower than MKL in the motion correction).
class Fft2 {
public:
    using cf = std::complex<float>;
    Fft2() = default;
    ~Fft2();
    Fft2(const Fft2&) = delete;
    Fft2& operator=(const Fft2&) = delete;
    enum class Backend { Auto, Scalar, Avx2 };
    bool init(int nx, int ny, bool ownOnly = false, Backend backend = Backend::Auto);  // ownOnly: our own FFT even in the MKL build (the tests)
    void forward(cf* data);
    void inverse(cf* data);
    // A real nx x ny image to its half spectrum (ny rows of halfWidth() = nx / 2 + 1 values: the other half is their
    // conjugate), and a half spectrum back to the real image, scaled by 1 / (nx ny) as inverse() (2026-11-26: the motion's
    // correlations are of real images; MKL's real transforms do about half the complex ones' work). Without MKL or vDSP:
    // through the complex transform. half and out may not be in or each other.
    void forwardReal(const float* in, cf* half);
    void inverseReal(const cf* half, float* out);
#ifdef NEO2P_HAVE_MKL
    // On success, each real row occupies 2 * halfWidth() floats in the complex buffer.
    bool prepareRealInPlace() { return mkl_ && realPlans(true); }
    void forwardRealInPlace(cf* buffer);
    void inverseRealInPlace(cf* buffer);
#endif
    bool hasOwnReal() const { return !mkl_ && !vdsp_ && ax_.n == nx_ && ay_.n == ny_; }
    // Input and output may alias. A nonnegative radius requests only wrapped rows -radius .. +radius.
    void correlateOwnReal(const float* in, const cf* ref, float whiten, float* out, int rowRadius = -1);
    int halfWidth() const { return nx_ / 2 + 1; }
    int nx() const { return nx_; }
    int ny() const { return ny_; }
    static bool usesMkl();
    // Apple's Accelerate (vDSP) where it is built in (NEO2P_HAVE_VDSP, the macOS build), and for the sizes
    // it takes: powers of two, 8 or more on both sides (the others, and a build without it, use the built-in radix-2).
    static bool usesVdsp();
    bool hasVdsp() const { return vdsp_ != nullptr; }
    // Fused real phase correlation on vDSP (NEO2P_HAVE_VDSP; only where hasVdsp()). The image goes in as
    // vDSP's split-complex planes, its even columns as the real plane and its odd ones as the imaginary (nx / 2 * ny
    // each, row by row): vdspInputPlanes() gives the thread's scratch to fill. correlateVdspLoaded() then stays in
    // transposed split-complex layout across forward FFT -> whiten + multiply with refRe / refIm ((nx / 2 + 1) columns of
    // ny, the conjugated whitened reference's half spectrum, each column x at offset x * ny, pre-scaled by 1 / (nx ny))
    // -> inverse FFT into out (the nx x ny correlation map, row-major).
#ifdef NEO2P_HAVE_VDSP  // (defined with vDSP only: a caller that tests hasVdsp() alone fails to compile without it, not to link)
    void vdspInputPlanes(float*& re, float*& im);
    void correlateVdspLoaded(const float* refRe, const float* refIm, float whiten, float* out);
#endif

private:
    static constexpr int kLanes = 8;
    void (*stages8_)(float*, float*, int, int, const float*, const float*, int) = nullptr;
    struct Axis {  // one length: its bit reversal and twiddles exp(-2 pi i k / n), k < n / 2
        int n = 0;
        std::vector<int> rev;
        std::vector<float> wr, wi;
        void init(int n);
    };
    bool tiles_ = false;
    void plain(cf* data, bool inverse);
    int nx_ = 0, ny_ = 0;
    void* mkl_ = nullptr;
    Axis ax_, axHalf_, ay_;
    std::vector<float> re_, im_;  // one strip
    void* mklRf_ = nullptr;  // MKL's real forward (nx x ny -> its half spectrum), and backward
    void* mklRb_ = nullptr;
    bool realTried_ = false;  // the real plans tried (made at their first use)
    void* mklInF_ = nullptr;
    void* mklInB_ = nullptr;
    bool inPlaceTried_ = false;
    bool realPlans(bool inPlace = false);
    void* vdsp_ = nullptr;  // vDSP's FFTSetup for nx x ny (NEO2P_HAVE_VDSP); null: not used for this size
    int log2x_ = 0, log2y_ = 0;
    void vdspComplex(cf* data, bool inverse);  // (defined with NEO2P_HAVE_VDSP only)
    void release();  // frees what init() made (the destructor's, and init()'s own first step)
};

struct Options {
    bool nonrigid = true;
    int block = 128;           // block side (px, a power of two)
    // The blocks' side along y when it differs (a recording with lines skipped, 0.70 x 2.78 um/px,
    // had blocks of 89 x 356 um and 3 rows of them; blockShape). 0: square, block along both.
    int blockH = 0;
    int maxRigid = 40;         // rigid search range (px)
    int maxBlock = 6;          // each block's search range around the rigid shift (px)
    // Gaussian on the reference's spectrum (px). 3 since 2026-10-26 (chosen for nonrigid; 1.15 before,
    // suite2p's): the lowest block error on every synthetic movie (512 x 512: 0.55 -> 0.30 px with the first
    // frames' reference, 0.29 with the spread one); above 3 the blocks' peaks widen and most are pooled.
    // A real recording's rigid shift is noisier with it (README).
    double smoothSigma = 3;
    // Both spectra divided by their magnitude to this power: 1 the phase correlation (as suite2p), 0 the
    // plain cross-correlation, between them partly whitened (swept to compare; whitening
    // lifts the noisy high frequencies, 2x the plain correlation's rigid error on synthetic frames).
    double whiten = 1;
    // How far a peak must stand out ((peak - mean) / SD of the rest of the search window) to be
    // trusted (the rigid peak; the blocks use a ratio). A frame whose rigid peak is weaker (no structure:
    // shutter closed, laser off; noise alone gives 2 - 4, structured frames 25 - 40) is left
    // as it is.
    double minZRigid = 8;
    double minRatioBlock = 1.2;  // a block: its peak / the highest value away from it
    int refFrames = 50;        // frames averaged into the reference
    int channel = -1;          // registration channel (0-based); -1 = the sum of all
    std::vector<int> channels;  // several summed instead (the viewer: a time-multiplex lane's, 2026-10-30); empty: as channel says
    double adZero = 8192;      // taken off before correlating
    // The measurement as suite2p 1.1 makes it (to compare like with like), instead of the
    // above: frames clipped to the reference's 1st .. 99th percentiles and faded at the edges by a sigmoid
    // (slope 3.45 px) towards the reference's mean, the reference spectrum not tapered; the rigid search over
    // the largest power-of-two part of the frame within 10 % of its smaller side; blocks searched within
    // +-5 px, their strength as suite2p's SNR (peak / the highest value left after blanking 6 x 6 around it,
    // minRatioBlock the threshold; a weak block pooled as above), and each block's peak placed to 0.1 px by
    // Gaussian-kernel interpolation of its 7 x 7 neighbourhood. Kept from above: the rigid peak's subpixel parabola
    // (suite2p rounds it to whole pixels) and minZRigid. The reference: buildReferenceSuite2p.
    bool suite2p = false;
};

struct Result {
    bool ok = false;
    double rigid[2] = {0, 0};  // px (dx, dy)
    double rigidPeak = 0;      // the rigid phase-correlation peak (0 .. 1)
    double rigidZ = 0;         // how far it stands out (Options::minZRigid)
    bool trusted = false;      // false: no clear peak, the frame left uncorrected
    // Blocks (nonrigid): their centres (px) and total shifts (rigid + their own), whether each was
    // trusted, and the largest distance of a block's shift from the rigid one.
    int bx = 0, by = 0, block = 0, blockH = 0;  // block: the side along x; blockH: along y
    std::vector<float> cx, cy;    // bx centres along x, by along y
    std::vector<float> dx, dy;    // by x bx, row-major
    std::vector<uint8_t> good;
    std::vector<float> z;         // each block's peak ratio (Options::minRatioBlock)
    int goodBlocks = 0;
    double maxNonrigid = 0;
    double ms = 0;                // time taken
};

// The nonrigid blocks of a W x H image, as PlaneCorrector lays them out: the side (Options::block
// rounded down to a power of two, at least 16, at most the image) and each block's first pixel and
// centre along x and y, overlapping by about half. The viewer previews them (2026-10-25).
// blockH > 0: the side along y given apart (Options::blockH), each side cut to its own length of the image;
// 0: square, as before (one side, at most the image's smaller one).
struct BlockGrid {
    int block = 0, blockH = 0;  // the sides along x and y
    std::vector<int> px, py;
    std::vector<float> cx, cy;
};
BlockGrid blockGrid(int W, int H, int block, int blockH = 0);
// A block of about the same length along x and y on the sample, from pixels of umX x umY: the side along the
// axis with the larger pixels halved as often as the pixels' ratio says (rounded to a power of two), not below 16.
// bw x bh = block x block when the pixels are square within that rounding (a ratio under 1.41) or not known (<= 0).
void blockShape(int block, double umX, double umY, int& bw, int& bh);

// One plane's correction: its reference and the precomputed spectra.
class PlaneCorrector {
public:
    explicit PlaneCorrector(ThreadPool& pool) : pool_(&pool) {}
    // A copy of o (its reference and options) that runs on `pool`: one plane's frames measured on several threads
    // at once, a copy each (process() keeps nothing from one frame to the next once the reference is made).
    PlaneCorrector(const PlaneCorrector& o, ThreadPool& pool) : PlaneCorrector(o) { pool_ = &pool; }
    void reset(const Options& o);
    const Options& options() const { return opt_; }

    // The frame corrected into out (same size and metadata) and r filled; false while the reference
    // is being collected (r.ok false, out untouched) or if the frame does not fit (size changed: the
    // caller resets).
    bool process(const FramePtr& f, Frame& out, Result& r);
    // The same without the corrected frame (2026-10-28): r only, as process() fills it, for callers that
    // keep the shifts (the viewer's measurement against a fixed reference); r.ms then has no apply.
    bool measure(const FramePtr& f, Result& r);
    // measure() from several threads at once against the reference as it is (faster motion
    // correction; the viewer measures a frame per thread): its work on `pool` (the caller's), nothing kept here.
    // false (r.ok false) without a reference or for a frame of another size.
    bool measureShared(const Frame& f, Result& r, ThreadPool& pool) const;

    // The reference made now from the frames collected so far (fewer than refFrames); false if none.
    bool buildReferenceNow();
    // A given image as the reference (every channel), instead of collecting one.
    void setReference(const Frame& ref);
    // Options::suite2p: the frame's registration image (as process() correlates it), rounded, for
    // buildReferenceSuite2p.
    void registrationImage(const Frame& f, std::vector<int16_t>& out) const;
    // Options::suite2p: suite2p 1.1's reference (compute_reference) from these registration images of
    // frames spread over the recording (W x H; C channels in the frames to come): the 20 most like the
    // frame most like the others averaged, then 8 rounds of rigid alignment (whole pixels, accumulated),
    // each averaging the best-matching n (1 + round) / 16 of them and moving the mean back by their mean
    // shift. Becomes the reference (no Frame of it is kept: reference() stays empty). Without Options::suite2p
    // (the viewer's reference since 2026-10-26) a frame moves in a round only if its peak is trusted (minZRigid).
    void buildReferenceSuite2p(const std::vector<std::vector<int16_t>>& imgs, int W, int H, int C);
    // Registration-only images after the experimental raw float preprocessing.
    // The legacy int16 reference and measurement entry points are unchanged.
    void buildReferenceFloat(const std::vector<std::vector<float>>& imgs, int W, int H, bool spread);
    bool measureSharedFloat(const std::vector<float>& image, Result& r, ThreadPool& pool) const;

    bool hasReference() const { return ready_; }
    int collected() const { return int(collect_.size()); }
    const FramePtr& reference() const { return refFrame_; }  // every channel, as int16 values
    int width() const { return W_; }
    int height() const { return H_; }
    std::string error() const { return error_; }

private:
    template<class Pixel> void buildReferenceImages(const std::vector<std::vector<Pixel>>& imgs, int W, int H, int C);
    bool run(const FramePtr& f, Frame* out, Result& r);  // process() / measure(): out null = no corrected frame
    using cf = std::complex<float>;
    struct Spectrum {
        int x0 = 0, y0 = 0, w = 0, h = 0;
        std::vector<float> tx, ty;  // the edge taper along x and y
        std::vector<cf> conj;       // whitened, smoothed, conjugated reference spectrum: its half (h rows of w / 2 + 1)
        // Transposed split-complex copy of conj * 1/(w h) for vDSP fused correlation:
        // (w / 2 + 1) columns of length h each, column x at offset x * h. Empty when vDSP is not used for w x h.
        std::vector<float> vdspRe, vdspIm;
        float refMean = 0;          // Options::suite2p: the reference's mean there (what the taper fades to)
    };
    void regImage(const Frame& f, std::vector<float>& out) const;
    void buildReference();
    void prepare(const std::vector<float>& ref, bool clip = true);  // clip: Options::suite2p's percentiles
    Spectrum spectrum(const std::vector<float>& ref, int x0, int y0, int w, int h, bool block = false) const;
    // The phase correlation of img's w x h block at (x0 + ox, y0 + oy) against s, in map: the value at index
    // ((dy + h) % h) * w + (dx + w) % w is the correlation at shift (dx, dy) for |dy| <= rowRadius.
    template <class T>
    void correlationMapT(const T* imgData, const Spectrum& s, int ox, int oy, int rowRadius, std::vector<float>& map) const;
    // Phase correlation of img's w x h block at (x0 + ox, y0 + oy) against s; t = the block's shift
    // relative to (ox, oy) (whole: ip, if given). Returns false if the peak is on the window's edge.
    // wideRest: the rest the peak is compared with (snr) taken over at least +-(2 sigma + 8), not only the search
    // (a measurement with a range the user chose; see the .cpp).
    bool correlate(const std::vector<float>& img, const Spectrum& s, int ox, int oy, int maxShift, double t[2],
                   double& peak, double& snr, double& ratio, int* ip = nullptr, bool wideRest = false) const;
    template <class T>
    bool correlateT(const T* imgData, const Spectrum& s, int ox, int oy, int maxShift, double t[2],
                    double& peak, double* snrOut, double* ratioOut, int* ip = nullptr, bool wideRest = false) const;
    // Returns z. forReference: aligning the first frames into the reference (buildReference; within +-40 at least).
    double rigidShift(const std::vector<float>& img, double d[2], double& peak, bool forReference = false) const;
    // Every block of img_ around (ox, oy) into r. A weak block (its peak not standing out) takes the
    // correlations of its neighbours pooled (pool1_, then pool2_) instead of its own (2026-10-25: before, the
    // median of the good blocks, which was off where the field bends; the view's largest errors were there).
    void measureBlocks(const std::vector<float>& img, ThreadPool& pool, int ox, int oy, Result& r) const;
    void shiftField(Result& r) const;
    void apply(const Frame& f, const Result& r, Frame& out) const;
    void apply(const Frame& f, const Result& r, Frame& out, Interpolation interpolation) const;

    ThreadPool* pool_;
    Options opt_;
    int W_ = 0, H_ = 0, C_ = 0;
    bool ready_ = false;
    std::string error_;
    std::vector<FramePtr> collect_;
    FramePtr refFrame_;
    Spectrum rigid_;
    std::vector<Spectrum> blocks_;
    int bx_ = 0, by_ = 0, Bw_ = 0, Bh_ = 0;  // the grid and a block's sides (px)
    std::vector<float> cx_, cy_;
    std::vector<float> img_;  // the registration image of the frame being processed
    // Options::suite2p: the clip (the reference's 1st / 99th percentiles; off while its reference is built).
    float clipLo_ = -1e30f, clipHi_ = 1e30f;
    // Sparse CSR pooling weights (entries >= 1e-6) for once and twice pooled grids of size poolNx_ x poolNy_.
    std::vector<int> pool1Off_, pool1Idx_, pool2Off_, pool2Idx_;
    std::vector<float> pool1Val_, pool2Val_;
    int poolNx_ = 0, poolNy_ = 0;
};

// The blocks' pieces, public for the self-test:
// The pooling of block correlations over an nx x ny grid (blocks row-major, y then x), as suite2p's NRsm
// (nonrigid.make_blocks): block b takes sum_a w[b][a] cc[a], w[b][a] = exp(-(grid distance)^2) with each
// column a first divided by its sum. (suite2p builds the weights with x and y swapped, so on a grid that is
// not square its "neighbours" are elsewhere, 2026-10-25; these are by the real grid places.)
std::vector<float> blockPoolingWeights(int nx, int ny);
// suite2p's subpixel peak (nonrigid.phasecorr, mat_upsample): a 7 x 7 neighbourhood (row-major, rows = y)
// of a correlation peak interpolated with a Gaussian kernel (sigma 0.85) on a 0.1 px grid; the best
// point's offset from the centre (dx, dy, px; within +-3).
void kernelPeak(const float* patch7x7, double& dx, double& dy);
// suite2p's SNR of a correlation window (2L + 1 square, L = lcorr + 3, row-major; nonrigid.getSNR): the
// highest value within +-lcorr over the highest left after blanking rows and columns peak - 3 .. peak + 2.
// The peak's place within +-lcorr into px, py.
double suite2pSnr(const float* win, int lcorr, int& px, int& py);

// Frame f moved by a shift field r into out (same size and metadata), as PlaneCorrector::process does:
// the rigid shift and, with blocks, their shifts interpolated between the block centres. The stored
// fields reproduce a correction without measuring it again (2026-10-23).
void applyShifts(ThreadPool& pool, const Frame& f, const Result& r, Frame& out);
// The same displacement field on one float lane, with repeated edges and no rounding.
void applyShiftsFloat(int W, int H, const float* src, const Result& r, float* dst,Interpolation interpolation=Interpolation::Bilinear,
                      uint8_t* support=nullptr,const uint8_t* sourceSupport=nullptr,ThreadPool* pool=nullptr);
// Same inverse sampling coordinates as applyShiftsFloat, including motion's
// repeated spatial edges. Used to transpose registration into ROI weights.
void mapShiftsFloat(int W,int H,const Result& r,std::vector<float>& sx,std::vector<float>& sy);
// True only where the unclamped inverse coordinate is inside the acquired image.
void supportShiftsFloat(int W,int H,const Result& r,uint8_t* support,Interpolation interpolation=Interpolation::Bilinear,
                        const uint8_t* source=nullptr,bool strictCubic=false);
void applyShifts(ThreadPool& pool, const Frame& f, const Result& r, Frame& out, Interpolation interpolation);

// Non-owning shift descriptor and selective-channel warp into a pre-sized out frame.
struct ShiftFieldView {
    double rigid[2] = {0, 0};
    int bx = 0, by = 0, block = 0, blockH = 0;
    const float* cx = nullptr;
    const float* cy = nullptr;
    const float* dx = nullptr;
    const float* dy = nullptr;
    Interpolation interpolation = Interpolation::Bilinear;
};
void applyShiftsChannels(ThreadPool& pool, const Frame& f, const ShiftFieldView& r, const int* srcChannels, const int* dstChannels, int nChannels,
                         Frame& out, uint64_t* dstInvalidBase = nullptr, size_t dstInvalidRowWords = 0, bool* anyInvalidOut = nullptr);

// std::lround (0.5 away from zero) of a float, written so loops of it vectorize (std::lround stayed a call per
// pixel, and std::trunc / std::fabs did too). The same as std::lround for every float whose truncation fits an int: the
// fraction v - int(v) is exact.
inline int roundHalfAway(float v) {
    const int i = int(v);
    const float frac = v - float(i);
    return i + int(frac >= 0.5f) - int(frac <= -0.5f);
}
// Whether applyShifts runs its AVX2 rows (rigid shifts; an x86-64 CPU with AVX2 and FMA). setApplyShiftsSimd(false) runs
// the scalar rows instead, for the self-test's comparison; it returns the setting before.
bool applyShiftsSimd();
bool setApplyShiftsSimd(bool on);

// A smooth, textured test image (cells on a background) and a known warp, for the self-test.
std::vector<float> testImage(int W, int H, unsigned seed);

}  // namespace neo2p::core::motion
