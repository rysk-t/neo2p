// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#pragma once
// neoSoma CNN Max 1.1ribo-beta (experimental): 26 summary images of the one-second bins, a network that gives every
// cell centre its own mask filter, and a magnification chosen from the network's own detections. Its weights are not
// those of Max 1.0 (cnn/residual.h) and the two share no arithmetic.
#include "cnn/project.h"
#include "detect.h"

#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace neo2p::cnn::max11 {

inline constexpr char name[] = "neoSoma CNN Max 1.1ribo-beta";
inline constexpr char modelId[] = "dynamic-mask-48x96x160-v1";
// Of the built-in weights, res/neosoma_cnn_max11_ribo_beta.bin (checked when they are embedded).
inline constexpr char weightsSha256[] = "921d77cf33ec24cac9da32a61dd291112d5d9744b3e6ced673647fd388c2aa7b";
inline constexpr int channels = 26, pad = 32, window = 40, views = 8, peakSize = 5;
inline constexpr int minArea = 24, minPixels = 3;  // on the working grid, on the image
inline constexpr float scanCut = .35f, centerCut = .35f, floorCut = .05f, maskCut = .5f;
inline constexpr double share = .90, overlapCut = .4, containCut = .7, referenceDiameter = 12;
inline constexpr double magnifications[] = {.35, .5, .71, 1., 1.41, 2., 2.83, 4.};
inline constexpr int minGridSide = 48;
inline constexpr double maxGridPixels = 1.6e6;
inline constexpr const char* channelNames[channels] = {
    "mean", "mean_ln", "mean_sharp", "max", "max_ln", "max_z", "top_z", "top_ln", "sd_ratio", "skew",
    "corr1", "corr2", "corr3", "corr5", "across_x", "across_y", "across_d", "across_e",
    "event3", "event6", "event12", "peak3", "peak6", "local5", "local9", "surround"
};

using Values = std::vector<float>;

// Round to nearest even at the bfloat16 tensor boundaries of the reference, the values kept as float.
inline float bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u) return x;
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    std::memcpy(&x, &u, sizeof(u));
    return x;
}

// exp(-t) for 0 <= t <= 87, and the functions made of it. Only additions, multiplications, fused multiply-adds and
// a truncating conversion, in one order: the OpenCL kernels (max11.cl.inc) repeat them and give the same bits.
inline float expNeg(float t) {
    const float x = -t;
    const int k = int(std::fma(x, 0x1.715476p+0f, -.5f));  // 1 / ln 2
    const float fk = float(k);
    float r = std::fma(fk, -0x1.62e4p-1f, x);  // ln 2 in two parts
    r = std::fma(fk, -0x1.7f7d1cp-20f, r);
    float p = 0x1.a01a02p-13f;          // 1 / 5040, and 1 / 720, 1 / 120, 1 / 24, 1 / 6
    p = std::fma(p, r, 0x1.6c16c2p-10f);
    p = std::fma(p, r, 0x1.111112p-7f);
    p = std::fma(p, r, 0x1.555556p-5f);
    p = std::fma(p, r, 0x1.555556p-3f);
    p = std::fma(p, r, .5f);
    p = std::fma(p, r, 1.f);
    p = std::fma(p, r, 1.f);
    const uint32_t bits = uint32_t(k + 127) << 23;
    float scale;
    std::memcpy(&scale, &bits, sizeof(scale));
    return p * scale;
}
inline float sigmoid(float z) {
    const float t = std::fabs(z);
    const float e = expNeg(t < 87.f ? t : 87.f), d = 1.f + e;
    float r = std::fma(d, -0x1.e1e1e2p-2f, 0x1.69696ap+0f);  // 24 / 17 - 8 / 17 d, then three Newton steps to 1 / d
    r = std::fma(r, std::fma(-d, r, 1.f), r);
    r = std::fma(r, std::fma(-d, r, 1.f), r);
    r = std::fma(r, std::fma(-d, r, 1.f), r);
    return z >= 0 ? r : e * r;
}
inline float silu(float z) { return z * sigmoid(z); }

// IEEE binary16, round to nearest even: the reference keeps each orientation's feature maps in this type.
uint16_t toHalf(float x);
float fromHalf(uint16_t h);

struct Conv {
    int in = 0, out = 0, out8 = 0, k = 1;  // out8: out rounded up to eight, the extra outputs zero
    Values w;     // [k * k][in][out8], rounded to bfloat16
    Values bias;  // out8 values (bfloat16), or empty
};
struct Norm { Values scale, bias; };  // GroupNorm of eight groups
struct Block {
    Conv first, second;
    Norm firstNorm, secondNorm;
    int dilation = 1;
};
struct Model {
    std::string sourceSha256, fileSha256;
    Conv stem, down1, down2, up2, up1, maps, feat;
    Norm stemNorm, down1Norm, down2Norm;
    std::vector<Block> e1, e2, e3, f2, f1;
    Values control0, control0Bias;  // [144][128], float32
    Values control1, control1Bias;  // [128][234]
};

// An empty path is the built-in model, which passes the same checks.
std::shared_ptr<const Model> load(const std::string& path);
std::vector<unsigned char> builtinWeights();
bool isWeightsFile(const unsigned char* data, size_t size);  // by its signature

// The 26 summary images (channel first, h x w each) of `bins` one-second bins of H x W, resized to h x w first.
void summaries(const float* movie, int bins, int H, int W, int h, int w, Values& out, ThreadPool& pool, Cancel cancel);
// Bytes summaries() needs besides the movie.
uint64_t summaryBytes(int bins, int h, int w, int threads);

// One orientation's outputs on the padded working grid (h x w, both multiples of four), channels last.
struct Maps {
    Values heat;                    // centre logits (bfloat16 values)
    std::vector<uint16_t> feat;     // 16 mask features, binary16
    std::vector<uint16_t> a, b;     // 48 channels at h x w and 96 at h / 2 x w / 2, binary16
};
class Network {
public:
    virtual ~Network() = default;
    virtual const std::string& label() const = 0;
    // input: h x w x 26, channels last.
    virtual void forward(const Values& input, int h, int w, Maps& out, ThreadPool& pool, Cancel cancel) = 0;
};
std::unique_ptr<Network> cpu(const Model& model);
// Steps both backends take on the host, with the same result.
struct Tap { int first, second; float wa, wb; };  // the two source pixels of an upsampled one, and their weights
Tap upTap(int o, int n);
// partial: for each row and group the float32 sums of x and x * x. factors: scale and shift for each channel.
void groupFactors(const float* partial, int h, int w, const Norm& norm, Values& factors);
void finish(const Values& heat, const Values& feat, const Values& a, const Values& b, int h, int w, Maps& out, ThreadPool& pool);
std::unique_ptr<Network> opencl(const Model& model, std::string& reason);

// One detection pass on the summary images of an h x w working grid. Masks are on the H x W image.
struct Pass {
    std::vector<std::array<int, 2>> centre;   // on the working grid
    Values heat, quality;                     // centre probability, mask quality
    Values core;                              // centre probability at every pixel of the working grid
    std::vector<int> soft;                    // mask area on the working grid
    std::vector<std::vector<int>> pixels;     // row * W + column, ascending
    std::vector<Values> prob;                 // of those pixels
};
void pass(Network& net, const Model& model, const Values& maps, int h, int w, int H, int W, int nviews, float cut,
          Pass& out, ThreadPool& pool, Cancel cancel);
// Indices of the masks kept among `candidates` (ascending), best score first.
std::vector<int> suppress(const Pass& p, const Values& score, const std::vector<int>& candidates, int H, int W);
// The magnification from a scan: sums by magnification (the same order), or 0 when nothing was found.
double magnification(const std::vector<double>& scales, const std::vector<double>& sums);
std::array<int, 2> workingGrid(int H, int W, double scale);

struct Diagnostics {
    Values maps;    // 26 summary images on the working grid, channel first
    Values center;  // centre probability on that grid (the mean of the orientations)
    std::array<int, 2> grid{};
};

bool detect(Values& movie, int bins, int h, int w, int y0, int x0, int fullH, int fullW,
            const DetectOptions& options, DetectOutput& out, std::string& err, Cancel cancel);

}  // namespace neo2p::cnn::max11
