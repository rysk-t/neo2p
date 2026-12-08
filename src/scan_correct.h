// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// Experimental raw-coordinate scan calibration, independent of the registration and extraction pipeline.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace neo2p::scan {

constexpr int kLags = 5;
inline constexpr const char* kCorrectionAlgorithm="local-fir-v2-lanczos3";
enum class PhaseKernel { Short, Long };
inline constexpr const char* correctionAlgorithm(PhaseKernel k){return k==PhaseKernel::Long?"local-fir-v2-long":kCorrectionAlgorithm;}

// Time is in units of one central pixel dwell. A zero dwell is an interpolated, not a measured pixel.
// Direction 0 = increasing x, 1 = decreasing x; arrays are always in image (not acquisition) order.
struct ScanGeometry {
    int width = 0, height = 0, linesPerFrame = 0;
    bool bidirectional = false;
    int firstDirection = 0;  // direction of row 0 in an even physical scan frame
    std::string source = "no scan metadata";
    std::array<std::vector<double>, 2> dwell, center;
    double centerSamples = 0;  // when known, central dwell in ADC sample periods

    static ScanGeometry sampling(int w, int h, int lines, const std::vector<double>& forward,
                                 const std::vector<double>& backward);
    static ScanGeometry sinusoidal(int w, int h, int lines, double fillTime);
    // An explicit bidirectional scan with unknown dwell shape, or a comparison run.
    static ScanGeometry uniform(int w, int h, int lines, bool bidi);
    int direction(int64_t ordinal, int y) const {
        return bidirectional ? int((firstDirection + (ordinal & 1) * (linesPerFrame & 1) + y) & 1) : 0;
    }
    bool measured(int d, int x) const { return dwell[d][x] > 0; }
};

// An explicit user assumption for a recording without trustworthy scan timing.
// Unspecified parity/fill use even forward and uniform dwell. Positive fill
// is the fraction of one resonant half-period spent recording the image.
struct GeometryOverride {
    bool bidirectional=false;
    int forwardParity=-1;   // -1 unspecified, 0 even, 1 odd
    double fillTime=-1;     // -1 unspecified, 0 uniform, (0,1] sinusoidal
    bool detectBidirectional=false, estimateFill=false;
    bool explicitUnidirectional=false;
    bool valid(std::string& err)const;
};

// Block-based approximate 95% uncertainty, not a calibrated instrument confidence interval.
struct Estimate {
    double value = 0, lo = 0, hi = 0, loss = 0;
    int blocks = 0;
    bool valid = false;
    std::string reason;
};

// The independent temporal noise and directional spectral methods must both
// identify tau, and their uncertainty intervals must overlap.
bool tauEvidenceAgrees(const Estimate& noise,const Estimate& joint);

struct ScanEstimate {
    Estimate noiseTau, jointTau, jointDelay, effective, conditionalDelay;
    // Only valid when the decomposition is identifiable; otherwise delay is an effective delay
    // and tau is zero. No correction at all when even the effective delay is not identifiable.
    double delay = 0, tau = 0;
    bool apply = false, phaseOnly = false;
    std::string method, fallback;
};

// Finite, bounded, local inverse of a first-order low-pass, including resampling in time.
// The row convolution is implemented with precomputed sparse weights, with no periodic extension.
// Input gap values are never read, output gaps are interpolated for display, and support is
// still described by the geometry. A disabled calibration copies its input exactly.
class ScanCorrection {
public:
    ScanCorrection(const ScanGeometry& g, const ScanEstimate& e, double regularization = 0.04, double gainCap = 3.0,
                   bool shortPhase=false);
    // Precompute the independent-column SIMD layout for repeatedly used frames.
    void prepareRows();
    bool shortPhase()const{return shortPhase_;}
    // Fused signed/unsigned AD decoding and short phase correction. The raw
    // shift and offset have the same meaning as Recording::readScanPlane.
    void frameRaw(int64_t ordinal,const uint16_t* in,float* out,bool signedRaw,int shift,double offset)const;
    void row(int direction, const float* in, float* out) const;
    void frame(int64_t ordinal, const float* in, float* out, int threads = 1) const;
private:
    struct Weight { int x; float w; };
    struct RowTap { int x; std::array<float,8> w; };
    ScanGeometry g_;
    bool active_ = false;
    std::array<std::vector<std::vector<Weight>>, 2> weights_;
    // Eight adjacent output columns with identical contiguous tap layout.
    // Boundary/gap columns retain the original sparse representation.
    std::array<std::vector<std::vector<RowTap>>, 2> rowTaps_;
    bool shortPhase_=false;
    void rowRaw(int dir,const uint16_t* in,float* out,bool signedRaw,int shift,double offset)const;
    static void rawSixAvx2(const RowTap* taps,const uint16_t* in,float* out,bool signedRaw,int shift,float offset);
};

struct ZoneDiagnostics {
    int begin = 0, end = 0;
    std::array<double, 2> dwell{};
    double residualBefore = 0, residualAfter = 0;  // RMS of paired row means
    std::array<std::array<double, kLags + 1>, 2> acfBefore{}, acfAfter{};
    std::array<std::array<uint64_t, kLags + 1>, 2> counts{};
};

struct Diagnostics {
    // Wall-clock seconds, separated so calibration cost is observable.
    struct Timing { double read=0, mean=0, noise=0, spectra=0, fit=0, filter=0, afterNoise=0, metrics=0; } timing;
    ScanEstimate estimate;
    int frames = 0, pairs = 0;
    // [direction][y][x], NaN where that direction did not scan that row, or at gaps.
    std::array<std::vector<float>, 2> before, after;
    std::vector<ZoneDiagnostics> zones;
    double residualBefore = 0, residualAfter = 0;
    double sharpnessBefore = 0, sharpnessAfter = 0; // RMS x gradient of the mean, on common support
};

// The reader returns a frame of one plane/lane in raw float units, or false for a missing frame.
// The ordinal is the physical scan frame index (only its parity matters). Deterministic passes,
// bounded memory; same result regardless of the calling thread count. For odd line counts the
// caller must know the physical ordinal; do not use a saved-frame index if it is ambiguous.
using Reader = std::function<bool(int, std::vector<float>&)>;
using Ordinal = std::function<int64_t(int)>;
Diagnostics estimate(const ScanGeometry& geometry, int frames, const Reader& read,
                     const Ordinal& ordinal = {},bool phaseOnly=false,bool afterNoise=true,int threads=0,bool reference=false,
                     PhaseKernel kernel=PhaseKernel::Short);

// Image-derived suggestion, not instrument metadata. A near-zero or unstable
// offset cannot distinguish unidirectional from already aligned bidi scanning.
struct GeometryProposal {
    Estimate phase,fill;
    bool bidirectional=false;
    double lossZero=0,lossUniform=0,lossSine=0,residualBefore=0,residualAfter=0;
    int frames=0,consistentBands=0;
    std::string reason;
};
GeometryProposal proposeGeometry(const ScanGeometry& geometry,const Diagnostics& means);
GeometryProposal proposeGeometry(const ScanGeometry& hypothesis,int frames,const Reader& read,const Ordinal& ordinal={});

// Diagnostic comparator: suite2p 1.1's integer translation of odd image rows.
// Only for fixed parity, gap-free images; uses the same means/support for metrics.
struct BidiBaseline {
    bool valid=false;
    int frames=0, shift=0, meanShift=0;
    double residual=0, sharpness=0, meanResidual=0, meanSharpness=0;
    std::string reason;
};
BidiBaseline suite2pBaseline(const ScanGeometry& g, const Diagnostics& d, int frames,
                             int samples, const Reader& read);

}  // namespace neo2p::scan
