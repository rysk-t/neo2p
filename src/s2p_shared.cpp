// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
// Parts ported from suite2p 1.1 (https://github.com/MouseLand/suite2p), Copyright (C) 2023 Howard Hughes Medical Institute,
// Authored by Carsen Stringer and Marius Pachitariu; GPL-3.0: suite2p's bin size and enhanced mean image. Modified:
// translated to C++ for neo2p (2026).

#include "finite_bits.h"
#include "s2p_shared.h"
#include "cnn/residual_match.h"
#include "detection_history.h"
#include "run_path.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <exception>
#include <fstream>
#include <limits>
#include <sstream>
#if defined(__linux__)
#include <sys/sysinfo.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#endif

#include <nlohmann/json.hpp>

#include "motion_correct.h"
#include "view_process.h"

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__))
#define NEO2P_SHARED_AVX2 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#elif defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

#ifndef NEO2P_VIEW_VERSION
#define NEO2P_VIEW_VERSION "v0"
#endif
#ifndef NEO2P_VIEW_COMMIT
#define NEO2P_VIEW_COMMIT "unknown"
#endif
#ifndef NEO2P_BUILD_NOTE
#define NEO2P_BUILD_NOTE "own build"
#endif

namespace neo2p {

std::string frameRateNote(double given, double recorded, const std::string& from) {
    if (!(given > 0) || !(recorded > 0) || from.rfind("ScanImage", 0) != 0 || std::fabs(given - recorded) <= .05 * recorded) return "";
    char b[256];
    std::snprintf(b, sizeof(b), "fs %.4f Hz is used, but the TIFF says %.4f Hz (%s)", given, recorded, from.c_str());
    return b;
}

void saveDetectionHistory(const std::filesystem::path& output, nlohmann::json entry, std::string& report) {
    entry["build"] = {{"version", NEO2P_VIEW_VERSION}, {"commit", NEO2P_VIEW_COMMIT}, {"variant", NEO2P_BUILD_NOTE}};
    std::filesystem::path saved; std::string err;
    if (snapshotDetection(output, std::move(entry), saved, err))
        report += "Detection history: " + logicalPath(saved / "run.json").u8string() + "\n";
    else report += "Warning: could not save detection history: " + err + "\n";
}

// scipy.signal.medfilt2d uses zero padding, and returns the middle element.
// For large windows (>= 5x5, <= 65535 elements) on images without NaN or -0.0f, compress each horizontal band's
// floats to order-preserving uint16 ranks and slide a 2-level histogram across x (O(ky) per pixel instead of
// O(ky*kx), bit-exact to std::nth_element). Falls back to std::nth_element otherwise.
std::vector<float> median2d(const std::vector<float>& in, int H, int W, int ky, int kx, neo2p::core::motion::ThreadPool& pool) {
    std::vector<float> out(in.size());
    if (H <= 0 || W <= 0 || ky <= 0 || kx <= 0) return out;
    const size_t count = size_t(ky) * size_t(kx);
    const size_t mid = count / 2;
    const int ry = ky / 2, rx = kx / 2;
    const int maxRowsInBand = W > 0 ? int(65534 / size_t(W)) - (ky - 1) : 0;
    bool canRank = count >= 25 && count <= 65535 && W >= 8 && maxRowsInBand >= 1;
    if (canRank) {
        for (float v : in) {
            if (!core::finiteBits(v) || (v == 0.f && std::signbit(v))) {
                canRank = false;
                break;
            }
        }
    }
    if (canRank) {
        const int targetBand = std::max(1, (H + pool.size() - 1) / pool.size());
        const int bandH = std::min(maxRowsInBand, targetBand);
        const int nBands = (H + bandH - 1) / bandH;
        auto floatToKey = [](float v) -> uint32_t {
            uint32_t u = 0;
            std::memcpy(&u, &v, 4);
            return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
        };
        auto keyToFloat = [](uint32_t k) -> float {
            const uint32_t u = (k & 0x80000000u) ? (k ^ 0x80000000u) : ~k;
            float v = 0;
            std::memcpy(&v, &u, 4);
            return v;
        };
        const uint32_t zeroKey = floatToKey(0.f);
        pool.run(nBands, [&](int bi) {
            const int y0 = bi * bandH, y1 = std::min(H, y0 + bandH);
            const int srcY0 = std::max(0, y0 - ry), srcY1 = std::min(H, y1 - 1 + ry + 1);
            const int srcRows = srcY1 - srcY0;
            const size_t nSrc = size_t(srcRows) * size_t(W);
            // Sort (key, pixelIndex) pairs once to assign dense uint16 ranks without binary searches.
            std::vector<uint64_t> pairs(nSrc + 1);
            const float* srcBase = in.data() + size_t(srcY0) * size_t(W);
            for (size_t i = 0; i < nSrc; ++i) pairs[i] = (uint64_t(floatToKey(srcBase[i])) << 32) | uint64_t(i);
            pairs[nSrc] = (uint64_t(zeroKey) << 32) | uint64_t(nSrc);
            std::sort(pairs.begin(), pairs.end());
            const int padW = W + 2 * rx;
            std::vector<float> lut;
            lut.reserve(std::min<size_t>(nSrc + 1, 65536));
            std::vector<uint16_t> ranks(size_t(srcRows) * size_t(padW));
            uint16_t zeroRank = 0;
            uint32_t prevKey = 0;
            uint16_t curRank = 0;
            for (size_t p = 0; p < pairs.size(); ++p) {
                const uint32_t key = uint32_t(pairs[p] >> 32);
                const size_t idx = size_t(pairs[p] & 0xFFFFFFFFull);
                if (p == 0 || key != prevKey) {
                    curRank = uint16_t(lut.size());
                    lut.push_back(keyToFloat(key));
                    prevKey = key;
                }
                if (idx == nSrc) zeroRank = curRank;
                else {
                    const size_t r = idx / size_t(W), c = idx % size_t(W);
                    ranks[r * size_t(padW) + size_t(rx) + c] = curRank;
                }
            }
            for (int r = 0; r < srcRows; ++r) {
                uint16_t* row = ranks.data() + size_t(r) * size_t(padW);
                std::fill_n(row, rx, zeroRank);
                std::fill_n(row + rx + W, rx, zeroRank);
            }
            const size_t U = lut.size();
            std::vector<uint16_t> hist(U, 0);
            std::vector<uint16_t> coarse((U + 255) / 256, 0);
            std::vector<const uint16_t*> rptr(static_cast<size_t>(ky));
            for (int y = y0; y < y1; ++y) {
                std::fill(hist.begin(), hist.end(), uint16_t(0));
                std::fill(coarse.begin(), coarse.end(), uint16_t(0));
                int nValid = 0, outRows = 0;
                for (int dy = -ry; dy <= ry; ++dy) {
                    const int yy = y + dy;
                    if (yy >= 0 && yy < H) rptr[size_t(nValid++)] = ranks.data() + size_t(yy - srcY0) * size_t(padW);
                    else ++outRows;
                }
                if (outRows > 0) {
                    const uint16_t addZ = uint16_t(outRows * kx);
                    hist[zeroRank] = uint16_t(hist[zeroRank] + addZ);
                    coarse[zeroRank >> 8] = uint16_t(coarse[zeroRank >> 8] + addZ);
                }
                for (int k = 0; k < nValid; ++k) {
                    const uint16_t* row = rptr[size_t(k)];
                    for (int dx = 0; dx < kx; ++dx) {
                        const uint16_t rk = row[dx];
                        ++hist[rk];
                        ++coarse[rk >> 8];
                    }
                }
                float* dst = out.data() + size_t(y) * size_t(W);
                for (int x = 0; x < W; ++x) {
                    size_t rem = mid;
                    size_t hi = 0;
                    while (rem >= coarse[hi]) rem -= coarse[hi++];
                    size_t r = hi << 8;
                    while (rem >= hist[r]) rem -= hist[r++];
                    dst[x] = lut[r];
                    if (x + 1 == W) break;
                    // Out-of-bounds rows have zeroRank leaving and entering, so net delta is 0.
                    for (int k = 0; k < nValid; ++k) {
                        const uint16_t* row = rptr[size_t(k)];
                        const uint16_t remR = row[x];
                        const uint16_t addR = row[x + kx];
                        if (remR != addR) {
                            --hist[remR];
                            --coarse[remR >> 8];
                            ++hist[addR];
                            ++coarse[addR >> 8];
                        }
                    }
                }
            }
        });
        return out;
    }
    const int workers = std::min(H, pool.size());
    // Allocate before dispatch, so allocation failures propagate on the caller thread.
    std::vector<std::vector<float>> windows(static_cast<size_t>(workers), std::vector<float>(count));
    pool.run(workers, [&](int worker) {
        auto& window = windows[size_t(worker)];
        for (int y = worker; y < H; y += workers) for (int x = 0; x < W; ++x) {
            size_t n = 0;
            for (int dy = -ry; dy <= ry; ++dy) for (int dx = -rx; dx <= rx; ++dx) {
                const int yy = y + dy, xx = x + dx;
                window[n++] = yy >= 0 && yy < H && xx >= 0 && xx < W ? in[size_t(yy) * W + xx] : 0.f;
            }
            std::nth_element(window.begin(), window.begin() + long(mid), window.end());
            out[size_t(y) * W + x] = window[mid];
        }
    });
    return out;
}

std::vector<float> enhancedMean(const std::vector<float>& mean, int H, int W, int scale, double aspect, neo2p::core::motion::ThreadPool& pool) {
    const int ky = 4 * int(std::ceil(scale * aspect)) + 1, kx = 4 * scale + 1;
    const auto med = median2d(mean, H, W, ky, kx, pool);
    std::vector<float> diff(mean.size()), absdiff(mean.size());
    for (size_t i = 0; i < mean.size(); ++i) diff[i] = mean[i] - med[i], absdiff[i] = std::fabs(diff[i]);
    const auto div = median2d(absdiff, H, W, ky, kx, pool);
    for (size_t i = 0; i < mean.size(); ++i) diff[i] = std::clamp((diff[i] / (1e-10f + div[i]) + 6.f) / 12.f, 0.f, 1.f);
    return diff;
}

double roiDiameterUm(const RoiStat& s, double ux, double uy) {
    const double area = double(s.npixSoma > 0 ? s.npixSoma : int(s.xpix.size())) * ux * uy;
    return 2 * std::sqrt(area / 3.14159265358979);
}

int markSmall(const std::vector<RoiStat>& stat, std::vector<double>& iscell, double minUm, double ux, double uy) {
    int changed = 0;
    if (!(minUm > 0)) return 0;
    for (size_t i = 0; i < stat.size() && 2 * i < iscell.size(); ++i)
        if (iscell[2 * i] > 0.5 && roiDiameterUm(stat[i], ux, uy) < minUm) iscell[2 * i] = 0, ++changed;
    return changed;
}

PresetSettings rcamp3Settings() {
    PresetSettings p;
    p.xbin = 2;
    p.tau = 1.5, p.nbins = 5000;
    p.detect.diameter[0] = p.detect.diameter[1] = 10;
    p.detect.spatialScale = 1, p.detect.thresholdScaling = 0.5, p.detect.highpassTime = 50, p.detect.highpassNeuropil = 25, p.detect.maxOverlap = 0.75;
    p.denoise = true, p.denoiseBlock = 64;
    p.margin[0] = 20, p.margin[1] = 4, p.margin[2] = 16, p.margin[3] = 16;
    p.extract = ExtractOptions{};  // neucoeff 0.7, inner_neuropil_radius 2, min_neuropil_pixels 350, maximin 60 s / 10
    return p;
}

PresetSettings jgcamp7fSettings() {
    PresetSettings p;
    p.xbin = 1;
    p.tau = 0.7, p.nbins = 5000;
    p.detect.diameter[0] = p.detect.diameter[1] = 10;
    p.denoise = false, p.denoiseBlock = 64;
    return p;
}

bool doubtfulPixelSize(int W, int H, double umX, double umY, bool known, bool given, double objectiveResolution) {
    if (!known || given || objectiveResolution != 15 || !(umX > 0) || !(umY > 0)) return false;
    const PresetSettings p = rcamp3Settings();
    return p.detect.diameter[0] * kPresetUm > .08 * H * umY || p.detect.diameter[1] * kPresetUm > .08 * W * umX;
}

bool checkDetectRegion(int Ly, int Lx, const int margin[4], const DetectArea& area, DetectMethod method, std::string& err) {
    const bool max = usesMax(method);
    const int need = max ? cnn::residual::minSide : 16;
    int64_t m[4];
    for (int k = 0; k < 4; ++k) m[k] = std::max(0, margin[k]);
    const std::string needs = std::string(max ? "neoSoma CNN 1.0 Max" : "the detection") + " needs " + std::to_string(need) + " x " + std::to_string(need) + " px or more";
    if (Ly - m[0] - m[1] < need || Lx - m[2] - m[3] < need) {
        char b[512];
        std::snprintf(b, sizeof b, "the detection's region is too small: margins %lld / %lld / %lld / %lld px (top / bottom / left / right) take %lld of %d px in x and %lld of %d px in y; ",
                      (long long)m[0], (long long)m[1], (long long)m[2], (long long)m[3], (long long)(m[2] + m[3]), Lx, (long long)(m[0] + m[1]), Ly);
        return err = b + needs, false;
    }
    if (area.empty()) return true;
    DetectRegion r;
    if (!detectRegion(Ly, Lx, 0, 0, margin, area, r, err)) return false;
    if (r.y1 - r.y0 >= need && r.x1 - r.x0 >= need) return true;
    return err = "the detection's region is too small: the area drawn is " + std::to_string(r.x1 - r.x0) + " x " + std::to_string(r.y1 - r.y0) + " px (x, y) inside the margins; " + needs, false;
}

int suite2pBinSize(int T, int nbins, double tau, double fs, int given) {
    const int bin = given > 0 ? given : std::max({1, T / std::max(1, nbins), int(std::nearbyint(tau * fs))});
    return std::min(bin, T);
}

int detectionBinSize(DetectMethod method, int T, int nbins, double tau, double fs, int given) {
    if (usesMax(method)) {
        if (!(fs > 0) || !std::isfinite(fs)) return 1;  // a preview before the rate is entered
        return int(std::clamp(std::nearbyint(fs), 1., double(std::max(1, T))));
    }
    if (method != DetectMethod::NeoSomaCnn || given > 0) return suite2pBinSize(T, nbins, tau, fs, given);
    return std::min(suite2pBinSize(T, nbins, 1., fs, 0), std::max(1, T / 2));
}

std::string maxBinsProblem(int T, int nbins, double fs, bool japanese) {
    if (T <= 0 || !(fs > 0) || !std::isfinite(fs)) return "";
    constexpr int need = cnn::residual::minBins;
    // The width before detectionBinSize limits it to T: a recording shorter than one bin has none.
    const double width = std::max(1., std::nearbyint(fs));
    const int have = int(T / width);
    const bool limited = nbins < need;
    if (have >= need && !limited) return "";
    char b[640];
    if (have >= need) {
        std::snprintf(b, sizeof(b), japanese ?
            "neoSoma CNN 1.0 Max には約 1 秒のビンが %d 個必要ですが、ビン数の上限 (nbinned、--nbins) が %d です。上限を %d 以上にするか、neoSoma CNN 1.0 Light を選んでください。" :
            "neoSoma CNN 1.0 Max needs %d one-second bins; the maximum number of bins (nbinned, --nbins) is %d. Set it to %d or more, or choose neoSoma CNN 1.0 Light.",
            need, nbins, need);
        return b;
    }
    std::snprintf(b, sizeof(b), japanese ?
        "neoSoma CNN 1.0 Max には約 1 秒のビンが %d 個必要です。この記録は %d 個です (%d フレーム、%.6g Hz、1 ビン %.0f フレーム)。続きの記録をつないで合計 %.0f フレーム以上にするか、neoSoma CNN 1.0 Light を選んでください。" :
        "neoSoma CNN 1.0 Max needs %d one-second bins; this recording has %d (%d frames at %.6g Hz, %.0f frames/bin). Join more recordings (%.0f frames or more in total), or choose neoSoma CNN 1.0 Light.",
        need, have, T, fs, width, need * width);
    std::string s = b;
    if (limited) {
        std::snprintf(b, sizeof(b), japanese ? "Max ではビン数の上限 (nbinned、--nbins) も %d 以上にしてください (今は %d)。" :
                                               " For Max, also set the maximum number of bins (nbinned, --nbins) to %d or more (now %d).", need, nbins);
        s += b;
    }
    return s;
}

bool validateCnnBins(DetectMethod method, int T, int nbins, double tau, double fs, int given, std::string& err) {
    if (!usesCnn(method)) return true;
    const int bin = detectionBinSize(method, T, nbins, tau, fs, given), count = binCount(T, nbins, bin);
    if (method == DetectMethod::NeoSomaCnn && count < 2)
        return err = "neoSoma CNN 1.0 Light requires at least two time bins. Check frames per bin and nbins.", false;
    if (usesMax(method)) {
        if (given > 0 && given != bin)
            return err = "neoSoma CNN 1.0 Max needs one-second bins. Set frames per bin to automatic (omit --bin).", false;
        if (std::string problem = maxBinsProblem(T, nbins, fs); !problem.empty()) return err = std::move(problem), false;
    }
    return true;
}

int binCount(int T, int nbins, int bin) { return std::max(1, std::min(std::max(1, nbins), T / bin)); }

bool validatePreprocessing(const preprocess::Options& p,bool denoise,std::string& err) {
    if(p.filters.active()&&!p.filters.valid(err))return false;
    if(!preprocess::validateDeepCadSelection(p.filters.deepcad,p.filters.active(),err))return false;
    if(p.recommended&&(p.scan!=preprocess::ScanMode::Auto||p.filters.xy!=preprocess::FilterKind::None||
       p.filters.time!=preprocess::FilterKind::Gaussian||p.filters.t!=1||p.filters.scope!=preprocess::FilterScope::Detect||
       p.filters.gat||p.filters.llr!=denoise::Method::None))
        return err="inconsistent recommended preprocessing options",false;
    if(!p.manualScan.valid(err))return false;
    if(p.manualScan.bidirectional&&p.scan==preprocess::ScanMode::None)return err="scan-bidirectional requires --scan auto or file",false;
    if(!p.memberScan.empty()&&!p.memberScanEnabled.empty()&&p.memberScan.size()!=p.memberScanEnabled.size())
        return err="member scan consent does not match geometry overrides",false;
    for(size_t i=0;i<p.memberScan.size();++i){
        const auto& g=p.memberScan[i];
        if(!g.valid(err))return false;
        const bool enabled=p.memberScanEnabled.empty()||p.memberScanEnabled[i];
        if(enabled&&g.bidirectional&&p.scan==preprocess::ScanMode::None)return err="member scan correction requires scan auto or file",false;
    }
    if(p.scanKernel==scan::PhaseKernel::Long&&p.scan==preprocess::ScanMode::None)return err="scan-kernel long requires --scan auto or file",false;
    if(p.filters.active()&&denoise)return err="filters and denoise are mutually exclusive",false;
    if(!p.alignFile.empty()&&!p.alignReference.empty())return err="choose an alignment file or reference, not both",false;
    if(!p.scanFile.empty()&&p.scan!=preprocess::ScanMode::File)return err="scan_file requires scan=file",false;
    if(p.scanFrames<12||p.noisePairs<0)return err="invalid scan/noise sample count",false;
    return true;
}

namespace {

#ifdef NEO2P_SHARED_AVX2
__attribute__((target("xsave"))) unsigned long long sharedXcr0() { return _xgetbv(0); }

bool cpuHasAvx2Shared() {
    static const bool has = []() {
        unsigned r[4] = {0, 0, 0, 0};
#if defined(_MSC_VER)
        __cpuid(reinterpret_cast<int*>(r), 1);
#else
        __cpuid(1, r[0], r[1], r[2], r[3]);
#endif
        const bool osxsave = (r[2] >> 27) & 1u;
        if (!osxsave || (sharedXcr0() & 6u) != 6u) return false;
#if defined(_MSC_VER)
        __cpuidex(reinterpret_cast<int*>(r), 7, 0);
#else
        __cpuid_count(7, 0, r[0], r[1], r[2], r[3]);
#endif
        return ((r[1] >> 5) & 1u) != 0;
    }();
    return has;
}

__attribute__((target("avx2"))) void floatToInt16RoundEvenAvx2(const float* __restrict src, int16_t* __restrict dst, size_t n) {
    const __m256i absMask = _mm256_set1_epi32(0x7FFFFFFF);
    const __m256i vInf = _mm256_set1_epi32(0x7f800000);
    const __m256 vMin = _mm256_set1_ps(-32768.f);
    const __m256 vMax = _mm256_set1_ps(32767.f);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 x0 = _mm256_loadu_ps(src + i);
        __m256 x1 = _mm256_loadu_ps(src + i + 8);
        const __m256 fin0 = _mm256_castsi256_ps(_mm256_cmpgt_epi32(vInf, _mm256_and_si256(_mm256_castps_si256(x0), absMask)));
        const __m256 fin1 = _mm256_castsi256_ps(_mm256_cmpgt_epi32(vInf, _mm256_and_si256(_mm256_castps_si256(x1), absMask)));
        x0 = _mm256_min_ps(_mm256_max_ps(_mm256_and_ps(x0, fin0), vMin), vMax);
        x1 = _mm256_min_ps(_mm256_max_ps(_mm256_and_ps(x1, fin1), vMin), vMax);
        const __m256i i0 = _mm256_cvtps_epi32(x0);
        const __m256i i1 = _mm256_cvtps_epi32(x1);
        const __m256i packed = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), packed);
    }
    for (; i < n; ++i) {
        const float v = src[i];
        dst[i] = core::finiteBits(v) ? int16_t(std::clamp(std::nearbyint(v), -32768.f, 32767.f)) : int16_t(0);
    }
}
#endif

}  // namespace

void floatToInt16RoundEven(const float* src, int16_t* dst, size_t n) {
#ifdef NEO2P_SHARED_AVX2
    if (cpuHasAvx2Shared()) {
        floatToInt16RoundEvenAvx2(src, dst, n);
        return;
    }
#endif
    for (size_t i = 0; i < n; ++i) {
        const float v = src[i];
        dst[i] = core::finiteBits(v) ? int16_t(std::clamp(std::nearbyint(v), -32768.f, 32767.f)) : int16_t(0);
    }
}

static void extractValues(const int16_t* __restrict q, float* __restrict b, int W, int H, int Wo, int xbin, bool decimate, float zero) {
    if (xbin == 1) {
        const size_t n = size_t(W) * size_t(H);
        for (size_t i = 0; i < n; ++i) b[i] = float(q[i]) - zero;
        return;
    }
    if (decimate) {
        for (int y = 0; y < H; ++y) {
            const int16_t* __restrict row = q + size_t(y) * W;
            float* __restrict dst = b + size_t(y) * Wo;
            for (int x = 0; x < Wo; ++x) dst[x] = float(row[size_t(x) * size_t(xbin)]) - zero;
        }
        return;
    }
    if (xbin == 2) {
        for (int y = 0; y < H; ++y) {
            const int16_t* __restrict row = q + size_t(y) * W;
            float* __restrict dst = b + size_t(y) * Wo;
            for (int x = 0; x < Wo; ++x) dst[x] = float(int(row[2 * x]) + int(row[2 * x + 1])) * 0.5f - zero;
        }
        return;
    }
    if (xbin == 4) {
        for (int y = 0; y < H; ++y) {
            const int16_t* __restrict row = q + size_t(y) * W;
            float* __restrict dst = b + size_t(y) * Wo;
            for (int x = 0; x < Wo; ++x)
                dst[x] = float(int(row[4 * x]) + int(row[4 * x + 1]) + int(row[4 * x + 2]) + int(row[4 * x + 3])) * 0.25f - zero;
        }
        return;
    }
    for (int y = 0; y < H; ++y) {
        const int16_t* __restrict row = q + size_t(y) * W;
        float* __restrict dst = b + size_t(y) * Wo;
        for (int x = 0; x < Wo; ++x) {
            float s = 0;
            const int x0 = x * xbin;
            for (int k = 0; k < xbin; ++k) s += row[x0 + k];
            dst[x] = s / float(xbin) - zero;
        }
    }
}

// Index of the lowest set bit (word is nonzero).
static unsigned firstSetBit64(uint64_t word) {
#if defined(__clang__) || defined(__GNUC__)
    return unsigned(__builtin_ctzll(word));
#elif defined(_MSC_VER) && defined(_M_X64)
    unsigned long index = 0;
    _BitScanForward64(&index, word);
    return unsigned(index);
#else
    unsigned index = 0;
    while (!(word & 1)) word >>= 1, ++index;
    return index;
#endif
}

void extractChannelToFloat(const int16_t* q, float* b, int W, int H, int Wo, int xbin, bool decimate, float zero,
                           const uint64_t* invalidPlane, size_t invalidRowWords, uint8_t* validOut, bool maskInvalidToNaN, std::vector<uint64_t>* packedInvalid) {
    extractValues(q, b, W, H, Wo, xbin, decimate, zero);
    if (packedInvalid) packedInvalid->clear();
    if (!invalidPlane) {
        if (validOut) std::fill_n(validOut, size_t(H) * Wo, uint8_t(1));
        return;
    }
    const size_t words = (size_t(Wo) + 63) / 64;
    if (packedInvalid && xbin == 1 && invalidRowWords == words) {
        const auto* end = invalidPlane + size_t(H) * words;
        if (std::any_of(invalidPlane, end, [](uint64_t w) { return w != 0; }))
            packedInvalid->assign(invalidPlane, end);
        packedInvalid = nullptr;
    }
    if (!validOut && !maskInvalidToNaN && !packedInvalid) return;
    // Trace extraction (xbin=1) only needs NaNs at unsupported pixels. In the packed mask most words are zero;
    // skip those and visit only set bits, rather than testing every pixel after the value conversion.
    if (maskInvalidToNaN && !validOut && !packedInvalid && xbin == 1 && invalidRowWords == words) {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        for (int y = 0; y < H; ++y) {
            const auto* row = invalidPlane + size_t(y) * words;
            float* dst = b + size_t(y) * Wo;
            for (size_t w = 0; w < words; ++w) {
                uint64_t word = row[w];
                while (word) {
                    const size_t x = 64 * w + firstSetBit64(word);
                    if (x < size_t(Wo)) dst[x] = nan;  // ignore padding bits in the last word of a row
                    word &= word - 1;
                }
            }
        }
        return;
    }
    for (int y = 0; y < H; ++y) {
        const auto* row = invalidPlane + size_t(y) * invalidRowWords;
        for (int x = 0; x < Wo; ++x) {
            bool valid = true;
            for (int k = 0; k < (decimate ? 1 : xbin); ++k) {
                const int sx = x * xbin + k;
                if ((row[sx / 64] >> (sx % 64)) & 1) { valid = false; break; }
            }
            const size_t i = size_t(y) * Wo + x;
            if (packedInvalid && !valid) {
                if (packedInvalid->empty()) packedInvalid->resize(size_t(H) * words);
                (*packedInvalid)[size_t(y) * words + x / 64] |= uint64_t(1) << (x % 64);
            }
            if (validOut) validOut[i] = valid;
            if (maskInvalidToNaN && !valid) b[i] = std::numeric_limits<float>::quiet_NaN();
        }
    }
}

void accumulateRows(int width, int y0, int y1, const float* values, const std::vector<uint64_t>& bits,
                    double* sum, double* sq, float* bin, int* invalid, int* binInvalid) {
    auto accumulate = [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
            sum[i] += values[i];
            sq[i] += double(values[i]) * values[i];
            if (bin) bin[i] += values[i];
        }
    };
    const size_t words = (size_t(width) + 63) / 64;
    size_t begin = size_t(y0) * width;
    if (!bits.empty()) {
        for (int y = y0; y < y1; ++y) {
            const size_t row = size_t(y) * width;
            for (size_t w = 0; w < words; ++w) {
                uint64_t word = bits[size_t(y) * words + w];
                if (!word) continue;
                const size_t first = row + w * 64, end = std::min(first + 64, row + width);
                accumulate(begin, first);
                for (size_t i = first; i < end; ++i, word >>= 1) {
                    if (word & 1) {
                        ++invalid[i];
                        if (binInvalid) ++binInvalid[i];
                    } else {
                        sum[i] += values[i];
                        sq[i] += double(values[i]) * values[i];
                        if (bin) bin[i] += values[i];
                    }
                }
                begin = end;
            }
        }
    }
    accumulate(begin, size_t(y1) * width);
}

void fillNonFiniteBins(std::vector<float>& mov, int nb, int Ly, int Lx) {
    const size_t px = size_t(Ly) * Lx;
    if(std::all_of(mov.begin(),mov.end(),[](float v){return core::finiteBits(v);}))return;
    constexpr size_t tile=1024;
    for(size_t first=0;first<px;first+=tile){
        const size_t n=std::min(tile,px-first);
        double sum[tile]={};int count[tile]={};float fill[tile];
        for (int t = 0; t < nb; ++t) {
            const float* row=mov.data()+size_t(t)*px+first;
            for(size_t i=0;i<n;++i)if(core::finiteBits(row[i])){sum[i]+=row[i];++count[i];}
        }
        bool missing=false;
        for(size_t i=0;i<n;++i){fill[i]=count[i]?float(sum[i]/count[i]):0.f;missing|=count[i]!=nb;}
        if(!missing)continue;
        for (int t = 0; t < nb; ++t) {
            float* row=mov.data()+size_t(t)*px+first;
            for(size_t i=0;i<n;++i)if(!core::finiteBits(row[i]))row[i]=fill[i];
        }
    }
}

void MissingBins::add(const float* bin, size_t px) {
    ++bins;
    const auto finite = [&](size_t i) { return core::finiteBits(bin[i]); };
    size_t first = 0;
    while (first < px && finite(first)) ++first;
    if (first == px) return;
    size_t any = first ? 0 : 1;
    while (any < px && !finite(any)) ++any;
    if (any == px) { ++empty; return; }
    if (pixels.empty()) pixels.resize(px);
    for (size_t i = first; i < px; ++i) pixels[i] += !finite(i);
}

// The bins a pixel needs a value in, of nb.
static bool enoughBins(int with, int nb) { return 4 * int64_t(with) >= 3 * int64_t(nb); }

bool maxDetectRegion(const MissingBins& b, int Ly, int Lx, const DetectOptions& o, DetectRegion& region, MaxRegionUse& use, std::string& err) {
    using namespace cnn::residual;
    use = {};
    const int need = minNativeSide(o), h = region.y1 - region.y0, w = region.x1 - region.x0;
    const auto size = [](int x, int y) { return std::to_string(x) + " x " + std::to_string(y) + " px"; };
    const std::string needs = "neoSoma CNN 1.0 Max needs " + size(need, need) + " or more" +
        (need > minSide ? " with the diameter matched. Turn diameter matching off, or use a larger area" : "");
    if (h < need || w < need) return err = "the detection's region is too small: " + size(w, h) + " (x, y); " + needs, false;
    const auto absent = [&](int y, int x) { return b.pixels.empty() ? 0 : b.pixels[size_t(y) * Lx + x]; };
    for (int y = region.y0; y < region.y1 && !use.missing; ++y)
        for (int x = region.x0; x < region.x1 && !use.missing; ++x) use.missing = absent(y, x) > 0;
    use.missing |= b.empty > 0;
    if (!use.missing) return true;
    use.empty = b.empty;
    const int recorded = b.bins - b.empty;
    if (recorded < minBins || !enoughBins(recorded, b.bins))
        return err = "only " + std::to_string(recorded) + " of " + std::to_string(b.bins) + " one-second bins have a value at any pixel (the others have no frame, or the "
                     "motion correction or the day alignment moved the whole image out of view); neoSoma CNN 1.0 Max needs " +
                     std::to_string(minBins) + " or more, and 75 % of them", false;
    // The largest rectangle under each row's histogram of such pixels upwards, by a stack of the rising columns
    std::vector<int> height(size_t(w) + 1), stack;
    int64_t best = 0, widest = 0;
    int box[4] = {}, most[2] = {};
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x)
            height[size_t(x)] = enoughBins(recorded - absent(region.y0 + y, region.x0 + x), b.bins) ? height[size_t(x)] + 1 : 0;
        stack.clear();
        for (int x = 0; x <= w; ++x) {
            while (!stack.empty() && height[size_t(stack.back())] >= height[size_t(x)]) {
                const int tall = height[size_t(stack.back())];
                stack.pop_back();
                const int left = stack.empty() ? 0 : stack.back() + 1, wide = x - left;
                const int64_t area = int64_t(tall) * wide;
                if (area > widest) widest = area, most[0] = wide, most[1] = tall;
                if (area > best && tall >= need && wide >= need) best = area, box[0] = y + 1 - tall, box[1] = y + 1, box[2] = left, box[3] = x;
            }
            stack.push_back(x);
        }
    }
    if (!best)
        return err = "the detection's region is too small: only " + size(most[0], most[1]) + " (x, y) of " + size(w, h) +
                     " have a value in 75 % of the one-second bins or more; the motion correction or the day alignment brought the rest in from "
                     "outside the image (check them, or use another detector); " + needs, false;
    use.leftOut = {box[0], h - box[1], box[2], w - box[3]};
    const int bh = box[1] - box[0], bw = box[3] - box[2];
    size_t count = size_t(bh) * bw;
    if (region.mask) {
        auto mask = std::make_shared<std::vector<uint8_t>>(count);
        for (int y = 0; y < bh; ++y) std::copy_n(region.mask->begin() + (size_t(y + box[0]) * w + size_t(box[2])), size_t(bw), mask->begin() + size_t(y) * bw);
        count = size_t(std::count_if(mask->begin(), mask->end(), [](uint8_t v) { return v != 0; }));
        if (!count) return err = "the detection area has no pixel with a value in 75 % of the one-second bins or more", false;
        if (count == mask->size()) region.mask.reset();
        else region.mask = std::move(mask);
    }
    region.y1 = region.y0 + box[1], region.y0 += box[0], region.x1 = region.x0 + box[3], region.x0 += box[2];
    region.fraction = double(count) / (double(Ly) * Lx);
    for (int y = region.y0; y < region.y1; ++y)
        for (int x = region.x0; x < region.x1; ++x) use.interpolated += b.empty || absent(y, x);
    return true;
}

void interpolateMissingBins(std::vector<float>& mov, int nb, int Ly, int Lx) {
    const size_t px = size_t(Ly) * Lx;
    constexpr size_t tile = 1024;
    for (size_t first = 0; first < px; first += tile) {
        const size_t n = std::min(tile, px - first);
        int last[tile];  // the last bin with a value
        std::fill_n(last, n, -1);
        const auto at = [&](int t, size_t i) -> float& { return mov[size_t(t) * px + first + i]; };
        for (int t = 0; t < nb; ++t)
            for (size_t i = 0; i < n; ++i) {
                const float v = at(t, i);
                if (!core::finiteBits(v)) continue;
                const int from = last[i];
                last[i] = t;
                if (from == t - 1) continue;
                const double a = from < 0 ? v : at(from, i), step = (double(v) - a) / (t - from);
                for (int k = from + 1; k < t; ++k) at(k, i) = float(a + step * (k - from));
            }
        for (size_t i = 0; i < n; ++i)
            for (int t = last[i] + 1; t < nb && last[i] >= 0; ++t) at(t, i) = at(last[i], i);
    }
}

nlohmann::json maxRegionJson(const MaxRegionUse& use) {
    return {{"left_out_px", use.leftOut}, {"pixels_interpolated", use.interpolated}, {"empty_bins", use.empty}, {"least_bins_with_value", .75}};
}

std::string maxRegionLine(const std::string& plane, const MaxRegionUse& use) {
    const auto& m = use.leftOut;
    std::string s = plane + ": one-second bins without a value (pixels from outside the image, or no frame): ";
    if (m != std::array<int, 4>{})
        s += "in over 25 % of them, " + std::to_string(m[0]) + " / " + std::to_string(m[1]) + " / " + std::to_string(m[2]) + " / " + std::to_string(m[3]) +
             " px more left out (top / bottom / left / right); ";
    s += std::to_string(use.interpolated) + " pixels filled in between the bins before and after";
    if (use.empty) s += "; " + std::to_string(use.empty) + " bins have no value at any pixel";
    return s + "\n";
}

uint64_t linuxAvailableMemory(uint64_t fallback,const std::filesystem::path& proc,const std::filesystem::path& cgroup){
    uint64_t available=fallback;
    std::ifstream info(proc/"meminfo");std::string line;
    while(std::getline(info,line)){
        std::istringstream row(line);std::string key,unit;uint64_t value;
        if(row>>key>>value>>unit && key=="MemAvailable:" && unit=="kB" && value<=UINT64_MAX/1024){
            available=value*1024;break;
        }
    }
    // Unified cgroup v2: include the leaf and each limiting ancestor. In a
    // cgroup namespace the process may already see its group mounted at root.
    auto constrain=[&](const std::filesystem::path& dir){
        std::ifstream maximum(dir/"memory.max"),current(dir/"memory.current");
        std::string limit;uint64_t used;
        if(!(maximum>>limit)||limit=="max"||!(current>>used))return;
        uint64_t cap;std::istringstream value(limit);
        if(value>>cap)available=std::min(available,used>=cap?uint64_t(0):cap-used);
    };
    constrain(cgroup);
    std::ifstream membership(proc/"self/cgroup");
    while(std::getline(membership,line))if(line.compare(0,3,"0::")==0){
        auto relative=std::filesystem::path(line.substr(3)).relative_path().lexically_normal();
        bool safe=true;for(const auto& part:relative)if(part=="..")safe=false;
        if(safe)while(!relative.empty()&&relative!="."){
            constrain(cgroup/relative);relative=relative.parent_path();
        }
        break;
    }
    return available;
}
uint64_t binningMemoryBudget(uint64_t availableOverride){
    if(availableOverride!=UINT64_MAX)return availableOverride/4;
    uint64_t available=uint64_t(2)<<30;
#ifdef _WIN32
    MEMORYSTATUSEX status{};status.dwLength=sizeof(status);
    if(GlobalMemoryStatusEx(&status))available=status.ullAvailPhys;
#elif defined(__linux__)
    struct sysinfo status{};
    if(sysinfo(&status)==0)available=uint64_t(status.freeram)*status.mem_unit;
    available=linuxAvailableMemory(available);
#elif defined(__APPLE__)
    vm_statistics64_data_t status{};mach_msg_type_number_t count=HOST_VM_INFO64_COUNT;
    vm_size_t page=0;const auto host=mach_host_self();
    if(host_page_size(host,&page)==KERN_SUCCESS&&host_statistics64(host,HOST_VM_INFO64,reinterpret_cast<host_info64_t>(&status),&count)==KERN_SUCCESS)
        available=uint64_t(status.free_count+status.inactive_count)*page;
    mach_port_deallocate(mach_task_self(),host);
#endif
    return available/4;
}
uint64_t binningSlotBytes(size_t planes,size_t pixels,size_t bytesPerPixel,size_t maskWords,size_t planeOverhead,size_t slotOverhead){
    if(!planes||!pixels||!bytesPerPixel||pixels>UINT64_MAX/bytesPerPixel||maskWords>UINT64_MAX/8)return 0;
    uint64_t perPlane=pixels*bytesPerPixel;
    const uint64_t mask=maskWords*8;
    if(perPlane>UINT64_MAX-mask||perPlane+mask>UINT64_MAX-planeOverhead)return 0;
    perPlane+=mask+planeOverhead;
    if(planes>(UINT64_MAX-slotOverhead)/perPlane)return 0;
    return planes*perPlane+slotOverhead;
}
int boundedBinningSlots(int requested,int count,uint64_t slotBytes,uint64_t budget,int halo){
    if(requested<1||count<1||!slotBytes||halo<0)return 0;
    const uint64_t fit=budget/slotBytes;
    // Halo storage is mandatory; even with no headroom run one output centre.
    const uint64_t parallel=fit>uint64_t(halo)?fit-halo:1;
    return int(std::min<uint64_t>(std::min(requested,count),parallel));
}

int motionCrop(int current, float rigid, const std::vector<float>& blocks, int bin, int limit) {
    auto include = [&](float v) {
        if (core::finiteBits(v)) current = std::max(current, int(std::min(double(limit), std::ceil(std::fabs(double(v)) / bin))));
    };
    include(rigid);
    for (float shift : blocks) include(shift);
    return current;
}

// scipy.signal.medfilt of a window of `side` (odd), zeros outside.
static std::vector<double> runningMedian(const std::vector<double>& v, int side) {
    const int n = int(v.size()), half = side / 2;
    std::vector<double> out(v.size()), w(static_cast<size_t>(side));
    for (int t = 0; t < n; ++t) {
        for (int k = 0; k < side; ++k) w[size_t(k)] = t + k - half < 0 || t + k - half >= n ? 0. : v[size_t(t + k - half)];
        std::nth_element(w.begin(), w.begin() + half, w.end());
        out[size_t(t)] = w[size_t(half)];
    }
    return out;
}

MotionMargins motionMargins(const core::vproc::PlaneMotion& m, const core::vproc::MotionOptions& o, int W, int H) {
    MotionMargins r;
    const int n = int(m.frames.size());
    if (n < 2 || !m.hasMeasuredShift()) return r;
    r.corrected = true, r.frames = n;
    std::vector<double> x(static_cast<size_t>(n)), y(static_cast<size_t>(n)), away(static_cast<size_t>(n));
    core::vproc::PlaneMotion::Shift shift;
    for (int t = 0; t < n; ++t) {
        const auto& s = m.frames[size_t(t)];
        const bool moved = s.ok || m.shiftAt(t, 0, n, 1, false, shift);  // (as the correction moves the frame)
        const float* rigid = s.ok ? s.rigid : shift.rigid;
        if (!moved || !core::finiteBits(rigid[0]) || !core::finiteBits(rigid[1])) continue;
        x[size_t(t)] = rigid[0], y[size_t(t)] = rigid[1];
    }
    const int window = std::min(n / 2 * 2 - 1, 101);
    const std::vector<double> mx = runningMedian(x, window), my = runningMedian(y, window);
    double mean = 0;
    for (size_t t = 0; t < away.size(); ++t) mean += away[t] = std::hypot(x[t] - mx[t], y[t] - my[t]);
    mean /= n;
    // The range searched (motion_correct.cpp's rigidShift)
    const auto window2 = [](int side) { int p = 1; while (p * 2 <= std::min(side, 512)) p *= 2; return p; };
    const double searched = std::min(o.maxRigid, std::min(window2(W), window2(H)) / 2 - 2);
    const double limitX = .95 * (o.suite2p ? .1 * W : searched), limitY = .95 * (o.suite2p ? .1 * H : searched);
    int bad = 0;
    double all[2] = {0, 0}, good[2] = {0, 0};
    for (size_t t = 0; t < away.size(); ++t) {
        const double ax = std::fabs(x[t]), ay = std::fabs(y[t]);
        const bool unmeasured = !m.frames[t].ok, outlier = away[t] > 100 * mean, atLimit = ax > limitX || ay > limitY;
        r.unmeasured += unmeasured, r.outliers += outlier, r.atLimit += atLimit;
        all[0] = std::max(all[0], ax), all[1] = std::max(all[1], ay);
        if (unmeasured || outlier || atLimit) ++bad;
        else good[0] = std::max(good[0], ax), good[1] = std::max(good[1], ay);
    }
    r.every = 2 * bad >= n;
    const double* used = r.every ? all : good;
    r.x = int(std::min<double>(W, std::ceil(used[0]))), r.y = int(std::min<double>(H, std::ceil(used[1])));
    return r;
}

void planeCrops(std::vector<PlaneSpec>& planes, const core::vproc::MotionTable& table, const std::vector<std::vector<int>>& lanes, int W, int H, int xbin) {
    for (PlaneSpec& p : planes) {
        int lane = -1;
        for (size_t l = 0; lanes.size() > 1 && l < lanes.size(); ++l)
            if (std::find(lanes[l].begin(), lanes[l].end(), p.channel) != lanes[l].end()) lane = int(l);
        const core::vproc::PlaneMotion* pm = table.plane(p.path, lane);
        if (!pm) continue;
        p.motion = motionMargins(*pm, table.opt, W, H);
        for (const auto& s : pm->frames)
            if (s.ok) {
                p.xcut = motionCrop(p.xcut, s.rigid[0], s.dx, xbin, W / xbin);
                p.ycut = motionCrop(p.ycut, s.rigid[1], s.dy, 1, H);
            }
    }
}

std::array<int, 4> detectMargins(const PlaneSpec& p, bool fromMotion, const int given[4], int W, int H, int xbin) {
    if (fromMotion) {
        const int x = (p.motion.x + xbin - 1) / xbin;
        return {p.motion.y, p.motion.y, x, x};
    }
    const int y = std::min(p.ycut, H / 4), x = std::min(p.xcut, W / 4);
    return {std::max({0, y, given[0]}), std::max({0, y, given[1]}), std::max({0, x, given[2]}), std::max({0, x, given[3]})};
}

nlohmann::json marginsJson(const PlaneSpec& p, bool fromMotion, const int given[4], const std::array<int, 4>& used) {
    nlohmann::json j = {{"mode", fromMotion ? "auto" : "manual"}, {"px", used}};  // top, bottom, left, right; run px
    if (!fromMotion) return j["given_px"] = {given[0], given[1], given[2], given[3]}, j;
    const MotionMargins& m = p.motion;
    j["rule"] = "suite2p 1.1.0 compute_crop";
    j["motion_corrected"] = m.corrected;
    if (m.corrected)
        j.update({{"recording_px", {m.y, m.x}}, {"frames", m.frames}, {"frames_unmeasured", m.unmeasured},
                  {"frames_outlying", m.outliers}, {"frames_at_search_limit", m.atLimit}, {"every_frame_counted", m.every}});
    return j;
}

std::string marginsLine(const PlaneSpec& p, bool fromMotion, const std::array<int, 4>& used) {
    std::string s = p.name + ": margins " + std::to_string(used[0]) + " / " + std::to_string(used[1]) + " / " + std::to_string(used[2]) + " / " + std::to_string(used[3]) +
                    " px (top / bottom / left / right), ";
    const MotionMargins& m = p.motion;
    if (!fromMotion) return s + "manual (the motion's largest shift where that is more)\n";
    if (!m.corrected) return s + "auto: no motion correction applied\n";
    s += "auto, from the motion correction of " + std::to_string(m.frames) + " frames";
    if (m.unmeasured || m.outliers || m.atLimit)
        s += (m.every ? "; half of them or more are bad, every one counted: " : "; not counted: ") + std::to_string(m.unmeasured) + " with no clear peak, " +
             std::to_string(m.outliers) + " outlying, " + std::to_string(m.atLimit) + " at the search limit";
    return s + "\n";
}

}  // namespace neo2p
