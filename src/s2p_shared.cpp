// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
// Parts ported from suite2p 1.1 (https://github.com/MouseLand/suite2p), Copyright (C) 2023 Howard Hughes Medical Institute,
// Authored by Carsen Stringer and Marius Pachitariu; GPL-3.0: suite2p's bin size and enhanced mean image. Modified:
// translated to C++ for neo2p (2026).

#include "finite_bits.h"
#include "s2p_shared.h"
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

int suite2pBinSize(int T, int nbins, double tau, double fs, int given) {
    const int bin = given > 0 ? given : std::max({1, T / std::max(1, nbins), int(std::nearbyint(tau * fs))});
    return std::min(bin, T);
}

int detectionBinSize(DetectMethod method, int T, int nbins, double tau, double fs, int given) {
    if (method != DetectMethod::NeoSomaCnn || given > 0) return suite2pBinSize(T, nbins, tau, fs, given);
    return std::min(suite2pBinSize(T, nbins, 1., fs, 0), std::max(1, T / 2));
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

}  // namespace neo2p
