// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
// Ported from suite2p 1.1 (https://github.com/MouseLand/suite2p), Copyright (C) 2023 Howard Hughes Medical Institute, Authored by Carsen Stringer and Marius Pachitariu; GPL-3.0: extraction/masks.py, extract.py, dcnv.py (OASIS), classification/classifier.py.
// Modified: translated to C++ for neo2p (2026).

#include <array>
#include <type_traits>
#include "finite_bits.h"
#include "extract.h"
#include "export_file.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <deque>
#include <fstream>
#include <limits>

#include <nlohmann/json.hpp>

#include "motion_correct.h"
#include "neo2p_suite2p_classifier.h"  // (CMakeLists.txt: res/suite2p_classifier.json)
#include "s2p_math.h"

namespace neo2p {

using neo2p::core::motion::ThreadPool;
using namespace s2p;

namespace {

// extendROI, niter times: the pixels and their 4 neighbours, unique, sorted by (y, x), inside the image.
void extendRoiN(std::vector<int>& yp, std::vector<int>& xp, int Ly, int Lx, int niter) {
    for (int k = 0; k < niter; ++k) {
        std::vector<std::pair<int, int>> v;
        v.reserve(yp.size() * 5);
        for (size_t i = 0; i < yp.size(); ++i) {
            const int y = yp[i], x = xp[i];
            const std::pair<int, int> c[5] = {{y, x}, {y, x + 1}, {y, x - 1}, {y - 1, x}, {y + 1, x}};
            for (const auto& q : c)
                if (q.first >= 0 && q.first < Ly && q.second >= 0 && q.second < Lx) v.push_back(q);
        }
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        yp.resize(v.size()), xp.resize(v.size());
        for (size_t i = 0; i < v.size(); ++i) yp[i] = v[i].first, xp[i] = v[i].second;
    }
}

// scipy.ndimage's reflect mode (d c b a | a b c d | d c b a)
int reflect(int i, int n) {
    if (n == 1) return 0;
    while (i < 0 || i >= n) i = i < 0 ? -i - 1 : 2 * n - i - 1;
    return i;
}

}  // namespace

void createMasks(const std::vector<RoiStat>& stat, int Ly, int Lx, const ExtractOptions& o, Masks& m) {
    m = Masks{};
    if (stat.empty()) return;
    const size_t px = size_t(Ly) * Lx;
    // cell pixels: lam at least the local lam_percentile of the lam map (scipy percentile_filter, reflect), not 0
    std::vector<double> lammap(px, 0.0), radii;
    for (const RoiStat& s : stat) {
        radii.push_back(s.radius);
        for (size_t i = 0; i < s.ypix.size(); ++i) {
            double& v = lammap[size_t(s.ypix[i]) * Lx + s.xpix[i]];
            v = std::max(v, double(s.lam[i]));
        }
    }
    std::vector<uint8_t> cellPix(px, 0);
    ThreadPool pool(o.threads);
    if (!stat.empty()) {
        std::sort(radii.begin(), radii.end());
        const size_t nr = radii.size();
        const double radius = nr % 2 ? radii[nr / 2] : (radii[nr / 2 - 1] + radii[nr / 2]) / 2;
        const int size = std::max(1, int(radius * 5));
        if (o.lamPercentile > 0) {
            const int fsz = size * size;
            int rank = o.lamPercentile >= 100 ? fsz - 1 : int(double(fsz) * o.lamPercentile / 100.0);
            const int s1 = size / 2;
            pool.run(Ly, [&](int y) {
                std::vector<double> nz;
                nz.reserve(static_cast<size_t>(fsz));
                // Precompute reflected row pointers for this y.
                std::vector<const double*> rowPtrs(static_cast<size_t>(size));
                for (int a = 0; a < size; ++a) rowPtrs[size_t(a)] = lammap.data() + size_t(reflect(y - s1 + a, Ly)) * Lx;
                for (int x = 0; x < Lx; ++x) {
                    const double v = lammap[size_t(y) * Lx + x];
                    if (v == 0) continue;  // not a cell pixel whatever the filter says
                    nz.clear();
                    const bool insideX = x - s1 >= 0 && x - s1 + size <= Lx;
                    if (insideX) {
                        const int xStart = x - s1;
                        for (int a = 0; a < size; ++a) {
                            const double* row = rowPtrs[size_t(a)] + xStart;
                            for (int b = 0; b < size; ++b)
                                if (row[b] != 0.0) nz.push_back(row[b]);
                        }
                    } else {
                        for (int a = 0; a < size; ++a) {
                            const double* row = rowPtrs[size_t(a)];
                            for (int b = 0; b < size; ++b) {
                                const double val = row[reflect(x - s1 + b, Lx)];
                                if (val != 0.0) nz.push_back(val);
                            }
                        }
                    }
                    // lammap values are >= 0: all zeros precede positive values in sorted order.
                    const int zeros = fsz - int(nz.size());
                    if (rank < zeros) {
                        cellPix[size_t(y) * Lx + x] = 1;  // rank-th element is 0 and v > 0
                    } else {
                        const int k = rank - zeros;
                        std::nth_element(nz.begin(), nz.begin() + k, nz.end());
                        cellPix[size_t(y) * Lx + x] = !(v < nz[size_t(k)]);
                    }
                }
            });
        } else {
            for (size_t i = 0; i < px; ++i) cellPix[i] = lammap[i] > 0;
        }
    }
    const size_t nRois = stat.size();
    m.cell.resize(nRois);
    m.lam.resize(nRois);
    m.neuropil.resize(nRois);
    constexpr size_t kStampBudget = size_t(128) << 20;
    const size_t stampBytes = std::max<size_t>(1, px * sizeof(uint32_t));
    const int maxStamps = std::max(1, int(std::min<size_t>(size_t(pool.size()), kStampBudget / stampBytes)));
    int nw = int(std::min<size_t>(nRois, size_t(maxStamps)));
    std::vector<std::vector<uint32_t>> stamps;
    bool useStamps = true;
    try {
        stamps.resize(static_cast<size_t>(nw));
        for (int w = 0; w < nw; ++w) stamps[size_t(w)].assign(px, 0);
    } catch (const std::bad_alloc&) {
        stamps.clear();
        stamps.shrink_to_fit();
        try {
            nw = 1;
            stamps.resize(1);
            stamps[0].assign(px, 0);
        } catch (const std::bad_alloc&) {
            stamps.clear();
            stamps.shrink_to_fit();
            useStamps = false;
            nw = int(std::min<size_t>(nRois, size_t(pool.size())));
        }
    }
    std::vector<uint32_t> curStamp(static_cast<size_t>(nw), 0);
    pool.run(nw, [&](int wid) {
        std::vector<uint32_t>* stampPtr = useStamps ? &stamps[size_t(wid)] : nullptr;
        uint32_t& tag = curStamp[size_t(wid)];
        for (size_t rIdx = size_t(wid); rIdx < nRois; rIdx += size_t(nw)) {
            const RoiStat& s = stat[rIdx];
            std::vector<uint32_t> c;
            std::vector<float> l;
            c.reserve(s.ypix.size()), l.reserve(s.ypix.size());
            for (size_t i = 0; i < s.ypix.size(); ++i)
                if (o.allowOverlap || i >= s.overlap.size() || !s.overlap[i])
                    c.push_back(uint32_t(s.ypix[i]) * uint32_t(Lx) + uint32_t(s.xpix[i])), l.push_back(s.lam[i]);
            const float sum = pairwiseSum(l.data(), l.size());
            for (float& v : l) v = v / sum;
            m.cell[rIdx] = std::move(c), m.lam[rIdx] = std::move(l);
            // the neuropil
            std::vector<int> yp = s.ypix, xp = s.xpix;
            if (yp.empty()) continue;
            extendRoiN(yp, xp, Ly, Lx, o.innerNeuropilRadius);
            size_t nring = 0;
            int ya = Ly, yb = -1, xa = Lx, xb = -1;
            for (size_t i = 0; i < yp.size(); ++i) {
                nring += !cellPix[size_t(yp[i]) * Lx + xp[i]];
                ya = std::min(ya, yp[i]), yb = std::max(yb, yp[i]);
                xa = std::min(xa, xp[i]), xb = std::max(xb, xp[i]);
            }
            // Start from extended ROI pixels; each expansion step turns it into a rectangle [ya, yb) x [xa, xb).
            bool rect = false;
            int rya = ya, ryb = yb + 1, rxa = xa, rxb = xb + 1;
            auto rectValid = [&](int y0, int y1, int x0, int x1) {
                size_t cnt = 0;
                for (int y = y0; y < y1; ++y) {
                    const uint8_t* row = cellPix.data() + size_t(y) * Lx;
                    for (int x = x0; x < x1; ++x) cnt += !row[x];
                }
                return long(cnt);
            };
            long curValid = long(nring);
            for (int rep = 0; rep < 100 && curValid - long(nring) <= o.minNeuropilPixels; ++rep) {
                if (!rect) {
                    rya = std::max(0, ya - 5), ryb = std::min(Ly, yb + 5 + 1);
                    rxa = std::max(0, xa - 5), rxb = std::min(Lx, xb + 5 + 1);
                    rect = true;
                } else {
                    rya = std::max(0, rya - 5), ryb = std::min(Ly, ryb + 5);
                    rxa = std::max(0, rxa - 5), rxb = std::min(Lx, rxb + 5);
                }
                curValid = rectValid(rya, ryb, rxa, rxb);
            }
            std::vector<uint32_t> np;
            if (rect) {
                np.reserve(size_t(std::max<long>(0, curValid - long(nring))));
                if (stampPtr) {
                    auto& stamp = *stampPtr;
                    if (++tag == 0) {
                        std::fill(stamp.begin(), stamp.end(), 0);
                        tag = 1;
                    }
                    for (size_t i = 0; i < yp.size(); ++i) stamp[size_t(yp[i]) * Lx + xp[i]] = tag;
                    for (int y = rya; y < ryb; ++y) {
                        const uint8_t* cp = cellPix.data() + size_t(y) * Lx;
                        const uint32_t* stRow = stamp.data() + size_t(y) * Lx;
                        const uint32_t base = uint32_t(y) * uint32_t(Lx);
                        for (int x = rxa; x < rxb; ++x)
                            if (!cp[x] && stRow[x] != tag) np.push_back(base + uint32_t(x));
                    }
                } else {
                    const int bw = rxb - rxa, bh = ryb - rya;
                    std::vector<uint8_t> inExt(size_t(bh) * size_t(bw), 0);
                    for (size_t i = 0; i < yp.size(); ++i) {
                        const int dy = yp[i] - rya, dx = xp[i] - rxa;
                        if (dy >= 0 && dy < bh && dx >= 0 && dx < bw) inExt[size_t(dy) * size_t(bw) + size_t(dx)] = 1;
                    }
                    for (int y = rya; y < ryb; ++y) {
                        const uint8_t* cp = cellPix.data() + size_t(y) * Lx;
                        const uint8_t* exRow = inExt.data() + size_t(y - rya) * size_t(bw);
                        const uint32_t base = uint32_t(y) * uint32_t(Lx);
                        for (int x = rxa; x < rxb; ++x)
                            if (!cp[x] && !exRow[x - rxa]) np.push_back(base + uint32_t(x));
                    }
                }
            }
            m.neuropil[rIdx] = std::move(np);
        }
    });
}

void extractTraces(const Masks& m, int T, size_t px, const FrameSource& frame, int threads, std::vector<float>& F, std::vector<float>& Fneu) {
    const size_t n = m.cell.size();
    F.assign(n * size_t(T), std::numeric_limits<float>::quiet_NaN());
    Fneu.assign(n * size_t(T), std::numeric_limits<float>::quiet_NaN());
    if (n == 0 || T <= 0) return;
    // Compress neuropil pixel lists into contiguous spans (start, len): preserves exact left-to-right double summation
    // order while turning indirect gathers into sequential SIMD-friendly loads.
    struct Run { uint32_t start, len; };
    std::vector<std::vector<Run>> npRuns(n);
    std::vector<double> lamSum(n);
    std::vector<size_t> npCnt(n);
    std::vector<float> npInv(n, 0.f);
    for (size_t k = 0; k < n; ++k) {
        const auto& np = m.neuropil[k];
        for (float w : m.lam[k]) lamSum[k] += w;
        npCnt[k] = np.size();
        if (np.empty()) continue;
        npInv[k] = float(np.size());
        auto& runs = npRuns[k];
        uint32_t s = np[0], len = 1;
        for (size_t i = 1; i < np.size(); ++i) {
            if (np[i] == s + len) ++len;
            else { runs.push_back({s, len}); s = np[i]; len = 1; }
        }
        runs.push_back({s, len});
    }
    ThreadPool pool(threads);
    const int K = pool.size();
    std::atomic<int> next{0};
    // frames in a row a thread (2026-11-22: its reads follow one another in the file); shorter for a short
    // recording, each worker some
    const int kRun = std::clamp(T / std::max(1, 4 * K), 1, 16);
    // Four frames at once (the same sums per frame, in the same order, as one at a time) only while every worker's four
    // frame buffers fit the memory budget; else one buffer a worker and one frame at a time, as before.
    constexpr size_t kQuadBudget = size_t(128) << 20;
    const bool quad = size_t(K) * 4 * px * sizeof(float) <= kQuadBudget;
    pool.run(K, [&](int) {
        std::vector<float> buf0(px), buf1, buf2, buf3;
        if (quad) buf1.resize(px), buf2.resize(px), buf3.resize(px);
        auto extract = [&](int t, const auto& frames) {
            constexpr size_t lanes = std::tuple_size_v<std::decay_t<decltype(frames)>>;
            for (size_t k = 0; k < n; ++k) {
                double sum[lanes]{}, weights[lanes]{}, neuropil[lanes]{};
                size_t cells[lanes]{}, counts[lanes]{};
                for (size_t i = 0; i < m.cell[k].size(); ++i) {
                    const auto index = m.cell[k][i];
                    const double w = m.lam[k][i];
                    for (size_t j = 0; j < lanes; ++j) {
                        const float v = frames[j][index];
                        if (neo2p::core::finiteBits(v)) {
                            sum[j] += double(v) * w;
                            weights[j] += w;
                            ++cells[j];
                        }
                    }
                }
                for (const Run& r : npRuns[k])
                    for (uint32_t i = 0; i < r.len; ++i)
                        for (size_t j = 0; j < lanes; ++j) {
                            const float v = frames[j][r.start + i];
                            if (neo2p::core::finiteBits(v)) { neuropil[j] += v; ++counts[j]; }
                        }
                for (size_t j = 0; j < lanes; ++j) {
                    const size_t dst = k * size_t(T) + t + j;
                    if (weights[j] > 0)
                        F[dst] = cells[j] == m.cell[k].size() ? float(sum[j]) : float(sum[j] * (lamSum[k] / weights[j]));
                    if (!npCnt[k]) Fneu[dst] = 0.f;
                    else if (counts[j]) Fneu[dst] = float(neuropil[j]) / (counts[j] == npCnt[k] ? npInv[k] : float(counts[j]));
                }
            }
        };
        auto singleFrame = [&](int t, const float* buf) { extract(t, std::array<const float*, 1>{buf}); };
        for (int t0; (t0 = next.fetch_add(kRun)) < T;) {
            const int tEnd = std::min(T, t0 + kRun);
            int t = t0;
            for (; quad && t + 4 <= tEnd; t += 4) {
                const bool ok0 = frame(t, buf0.data());
                const bool ok1 = frame(t + 1, buf1.data());
                const bool ok2 = frame(t + 2, buf2.data());
                const bool ok3 = frame(t + 3, buf3.data());
                if (ok0 && ok1 && ok2 && ok3) {
                    extract(t, std::array<const float*, 4>{buf0.data(), buf1.data(), buf2.data(), buf3.data()});
                } else {
                    if (ok0) singleFrame(t, buf0.data());
                    if (ok1) singleFrame(t + 1, buf1.data());
                    if (ok2) singleFrame(t + 2, buf2.data());
                    if (ok3) singleFrame(t + 3, buf3.data());
                }
            }
            for (; t < tEnd; ++t) {
                if (frame(t, buf0.data())) singleFrame(t, buf0.data());
            }
        }
    });
}

std::vector<uint8_t> fillMissing(float* x, int n, int T) {
    std::vector<uint8_t> mask;
    for (int k = 0; k < n; ++k) {
        float* r = x + size_t(k) * T;
        int last = -1;  // the last frame there
        for (int t = 0; t <= T; ++t) {
            if (t < T && !neo2p::core::finiteBits(r[t])) {
                if (mask.empty()) mask.assign(size_t(n) * size_t(T), 0);
                mask[size_t(k) * T + size_t(t)] = 1;
                continue;
            }
            for (int u = last + 1; u < t; ++u)  // frames last+1 .. t-1 missing
                if (last < 0) r[u] = t < T ? r[t] : 0.f;
                else if (t >= T) r[u] = r[last];
                else r[u] = r[last] + (r[t] - r[last]) * float(u - last) / float(t - last);
            last = t;
        }
    }
    return mask;
}

void restoreMissing(float* x, int n, int T, const std::vector<uint8_t>& mask) {
    if (mask.size() != size_t(n) * size_t(T)) return;
    for (size_t i = 0; i < mask.size(); ++i)
        if (mask[i]) x[i] = std::numeric_limits<float>::quiet_NaN();
}

std::vector<float> traceStats(const std::vector<float>& F, const std::vector<float>& Fneu, int T, double c, std::vector<RoiStat>& stat) {
    const size_t n = stat.size();
    std::vector<float> dF(n * size_t(T));
    if (n == 0 || T <= 0) return dF;
    const float cf = float(c);
    ThreadPool pool(0);
    pool.run(int(n), [&](int ki) {
        const size_t k = size_t(ki);
        const float* fk = &F[k * size_t(T)];
        const float* nk = &Fneu[k * size_t(T)];
        float* d = &dF[k * size_t(T)];
        double mean = 0;
        for (int t = 0; t < T; ++t) {
            const float v = fk[t] - cf * nk[t];
            d[t] = v;
            mean += v;
        }
        mean /= T;
        double m2 = 0, m3 = 0;
        for (int t = 0; t < T; ++t) {
            const double a = d[t] - mean;
            m2 += a * a, m3 += a * a * a;
        }
        m2 /= T, m3 /= T;
        double dm = 0;
        for (int t = 1; t < T; ++t) dm += double(d[t]) - double(d[t - 1]);
        dm /= std::max(1, T - 1);
        double dv = 0;
        for (int t = 1; t < T; ++t) {
            const double a = double(d[t]) - double(d[t - 1]) - dm;
            dv += a * a;
        }
        dv /= std::max(1, T - 1);
        stat[k].snr = float(1 - 0.5 * dv / m2);
        stat[k].skew = float(m3 / std::pow(m2, 1.5));
        stat[k].std = float(std::sqrt(m2));
    });
    return dF;
}

std::vector<float> deconvolveTraces(std::vector<float>& F, std::vector<float>& Fneu, int T, const ExtractOptions& o, std::vector<RoiStat>& stat) {
    const int n = int(stat.size());
    const auto missF = fillMissing(F.data(), n, T);
    const auto missN = fillMissing(Fneu.data(), n, T);
    auto dF = traceStats(F, Fneu, T, o.neuropilCoefficient, stat);
    baselineMaximin(dF, n, T, o);
    auto spks = oasis(dF, n, T, o.tau, o.fs);
    restoreMissing(F.data(), n, T, missF);
    restoreMissing(Fneu.data(), n, T, missN);
    restoreMissing(spks.data(), n, T, missF);
    if (o.neuropilCoefficient != 0) restoreMissing(spks.data(), n, T, missN);
    return spks;
}

void baselineMaximin(std::vector<float>& dF, int n, int T, const ExtractOptions& o) {
    if (n <= 0 || T <= 0) return;
    int win = int(o.winBaseline * o.fs);
    win += win % 2 == 0 ? 1 : 0;
    const int gwid = int(std::nearbyint(o.sigBaseline * 3));
    const int klen = 2 * gwid + 1;
    std::vector<float> g(static_cast<size_t>(klen));
    float gs = 0;
    for (int k = -gwid; k <= gwid; ++k) gs += g[size_t(k + gwid)] = std::exp(-float(k * k) / float(2 * o.sigBaseline * o.sigBaseline));
    for (float& v : g) v /= gs;
    std::vector<double> gd(static_cast<size_t>(klen));
    for (int k = 0; k < klen; ++k) gd[size_t(k)] = double(g[size_t(k)]);
    ThreadPool pool(o.threads);
    const int nw = std::min(n, pool.size());
    pool.run(nw, [&](int wid) {
        std::vector<float> padded(size_t(T) + size_t(2 * gwid));
        std::vector<float> sm(static_cast<size_t>(T)), tmp(static_cast<size_t>(T)), lo(static_cast<size_t>(T));
        const int h = win / 2;
        std::vector<int> q(size_t(T) + size_t(2 * h) + 2);
        auto slide = [&](const std::vector<float>& in, std::vector<float>& out, bool mn) {
            const float* p = in.data();
            int head = 0, tail = 0;
            auto at = [&](int i) { return p[size_t(std::clamp(i, 0, T - 1))]; };
            if (mn) {
                for (int i = -h; i < T + h; ++i) {
                    const float vi = at(i);
                    while (tail > head && vi <= at(q[size_t(tail - 1)])) --tail;
                    q[size_t(tail++)] = i;
                    const int c = i - h;
                    if (c >= 0) {
                        while (q[size_t(head)] < c - h) ++head;
                        out[size_t(c)] = at(q[size_t(head)]);
                    }
                }
            } else {
                for (int i = -h; i < T + h; ++i) {
                    const float vi = at(i);
                    while (tail > head && vi >= at(q[size_t(tail - 1)])) --tail;
                    q[size_t(tail++)] = i;
                    const int c = i - h;
                    if (c >= 0) {
                        while (q[size_t(head)] < c - h) ++head;
                        out[size_t(c)] = at(q[size_t(head)]);
                    }
                }
            }
        };
        for (int k = wid; k < n; k += nw) {
            float* d = &dF[size_t(k) * T];
            // Pad edges once so the Gaussian loop has zero clamping and vectorizes cleanly.
            std::fill_n(padded.data(), gwid, d[0]);
            std::copy_n(d, T, padded.data() + gwid);
            std::fill_n(padded.data() + gwid + T, gwid, d[T - 1]);
            const float* pad = padded.data();
            const double* gdp = gd.data();
            int t = 0;
            for (; t + 4 <= T; t += 4) {
                double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                const float* row = pad + t;
                for (int j = 0; j < klen; ++j) {
                    const double w = gdp[j];
                    s0 += w * double(row[j]);
                    s1 += w * double(row[j + 1]);
                    s2 += w * double(row[j + 2]);
                    s3 += w * double(row[j + 3]);
                }
                sm[size_t(t)] = float(s0);
                sm[size_t(t + 1)] = float(s1);
                sm[size_t(t + 2)] = float(s2);
                sm[size_t(t + 3)] = float(s3);
            }
            for (; t < T; ++t) {
                double s = 0;
                const float* row = pad + t;
                for (int j = 0; j < klen; ++j) s += gdp[j] * double(row[j]);
                sm[size_t(t)] = float(s);
            }
            slide(sm, tmp, true);
            slide(tmp, lo, false);
            for (int t = 0; t < T; ++t) d[t] = d[t] - lo[size_t(t)];
        }
    });
}

std::vector<float> oasis(const std::vector<float>& F, int n, int T, double tau, double fs) {
    std::vector<float> S(static_cast<size_t>(n) * T, 0.f);
    if (n <= 0 || T <= 0) return S;
    const double g = -1. / double(float(float(tau) * float(fs)));
    // Lengths l are integers in 1..T: precompute exp(g * l) and exp(2 * g * l) once instead of calling std::exp in the merge loop.
    std::vector<double> exp1(size_t(T) + 1), exp2(size_t(T) + 1);
    for (int len = 0; len <= T; ++len) {
        exp1[size_t(len)] = std::exp(g * double(len));
        exp2[size_t(len)] = std::exp(2 * g * double(len));
    }
    ThreadPool pool(0);
    const int nw = std::min(n, pool.size());
    pool.run(nw, [&](int wid) {
        std::vector<float> v(static_cast<size_t>(T)), w(static_cast<size_t>(T));
        std::vector<int> l(static_cast<size_t>(T));
        std::vector<int64_t> tt(static_cast<size_t>(T));
        for (int k = wid; k < n; k += nw) {
            const float* f = &F[size_t(k) * T];
            float* s = &S[size_t(k) * T];
            int ip = 0;
            for (int it = 0; it < T; ++it) {
                v[size_t(ip)] = f[it], w[size_t(ip)] = 1, tt[size_t(ip)] = it, l[size_t(ip)] = 1;
                while (ip > 0) {
                    const size_t a = size_t(ip - 1), b = size_t(ip);
                    const double f1 = exp1[size_t(l[a])];
                    if (double(v[a]) * f1 > double(v[b])) {
                        const double f2 = exp2[size_t(l[a])];
                        const double wnew = double(w[a]) + double(w[b]) * f2;
                        v[a] = float((double(v[a] * w[a]) + double(v[b] * w[b]) * f1) / wnew);
                        w[a] = float(wnew);
                        l[a] = l[a] + l[b];
                        --ip;
                    } else {
                        break;
                    }
                }
                ++ip;
            }
            for (int i = 1; i < ip; ++i) s[tt[size_t(i)]] = float(double(v[size_t(i)]) - double(v[size_t(i - 1)]) * exp1[size_t(l[size_t(i - 1)])]);
        }
    });
    return S;
}

namespace {
bool legacyStat(const std::string& k) {
    return k == "skew" || k == "compact" || k == "npix_norm" || k == "snr";
}

bool knownStat(const std::string& k) {
    return legacyStat(k) || k == "solidity" || k == "peak_z" || k == "spks_max_z" || k == "max_f_excess_z" ||
           k == "vcorr_ring" || k == "max_proj_ring" || k == "img_corr";
}

double statOf(const RoiStat& s, const std::string& k) {
    if (k == "skew") return s.skew;
    if (k == "compact") return s.compact;
    if (k == "npix_norm") return s.npixNorm;
    if (k == "snr") return s.snr;
    if (k == "solidity") return s.solidity;
    if (k == "peak_z") return s.peakZ;
    if (k == "spks_max_z") return s.spksMaxZ;
    if (k == "max_f_excess_z") return s.maxFExcessZ;
    if (k == "vcorr_ring") return s.vcorrRing;
    if (k == "max_proj_ring") return s.maxProjRing;
    if (k == "img_corr") return s.imgCorr;
    return std::nan("");
}
}  // namespace

bool Classifier::load(const std::string& file, std::string& err, bool allowExtended) {
    const bool builtin = file == kBuiltinClassifier;
    std::ifstream in;
    if (!builtin) {
        in.open(ioPath(std::filesystem::u8path(file)), std::ios::binary);
        if (!in) return err = "Cannot read: " + file, false;
    }
    try {
        const nlohmann::json j = builtin ? nlohmann::json::parse(std::begin(kSuite2pClassifierJson), std::end(kSuite2pClassifierJson))
                                         : nlohmann::json::parse(in);
        keys = j.at("keys").get<std::vector<std::string>>();
        grid = j.at("grid").get<std::vector<std::vector<double>>>();
        p = j.at("p").get<std::vector<std::vector<double>>>();
        coef = j.at("coef").get<std::vector<double>>();
        intercept = j.at("intercept").get<double>();
        if (grid.size() != keys.size() || p.size() != keys.size() || coef.size() != keys.size()) return err = "classifier: sizes differ", false;
        for (size_t k = 0; k < keys.size(); ++k) {
            if (!(allowExtended ? knownStat(keys[k]) : legacyStat(keys[k])))
                return err = "classifier: unknown statistic " + keys[k], false;
            if (grid[k].empty() || p[k].empty() || !std::is_sorted(grid[k].begin(), grid[k].end()))
                return err = "classifier: invalid grid for " + keys[k], false;
        }
        return true;
    } catch (const std::exception& e) {
        return err = "Cannot read: " + file + ": " + e.what(), false;
    }
}

namespace {
// One statistic's log-odds on its nodes (tools/suite2p_classifier.py's logp_of)
double logOdds(double x, const std::vector<double>& gr, const std::vector<double>& pk) {
    if (!neo2p::core::finiteBits(x) && x != std::numeric_limits<double>::infinity() && x != -std::numeric_limits<double>::infinity()) x = gr.front();
    x = std::clamp(x, gr.front(), gr.back());
    // np.digitize(x, grid, right=True) - 1; -1 wraps to the last row (numpy's negative index)
    long ib = long(std::lower_bound(gr.begin(), gr.end(), x) - gr.begin()) - 1;
    if (ib < 0) ib += long(pk.size());
    const double q = pk[size_t(std::min<long>(ib, long(pk.size()) - 1))];
    return std::log(q + 1e-6) - std::log(1 - q + 1e-6);
}
}  // namespace

bool Classifier::fit(const std::vector<RoiStat>& stat, const std::vector<double>& iscell, const std::vector<std::string>& ks, std::string& err) {
    const size_t n = stat.size(), K = ks.size();
    if (iscell.size() < 2 * n) return err = "classifier: no labels", false;
    size_t cells = 0;
    for (size_t r = 0; r < n; ++r) cells += iscell[2 * r] > 0.5;
    if (n < 200) return err = "A classifier needs 200 ROIs or more (here " + std::to_string(n) + ")", false;
    if (cells < 10 || n - cells < 10)
        return err = "A classifier needs 10 or more of both cells and not cells (here " + std::to_string(cells) + " and " + std::to_string(n - cells) + ")", false;
    for (const std::string& k : ks)
        if (!knownStat(k)) return err = "classifier: unknown statistic " + k, false;
    const int nodes = 100;
    keys = ks, grid.assign(K, {}), p.assign(K, {}), coef.assign(K, 0.0), intercept = 0;
    std::vector<size_t> ix(nodes);  // np.linspace(0, n - 1, nodes).astype(int)
    for (int j = 0; j < nodes; ++j) ix[size_t(j)] = size_t(double(j) * double(n - 1) / double(nodes - 1));
    std::vector<std::vector<double>> X(n, std::vector<double>(K + 1, 1.0));  // the log-odds, and 1 (the intercept)
    for (size_t k = 0; k < K; ++k) {
        std::vector<double> v(n);
        for (size_t r = 0; r < n; ++r) v[r] = statOf(stat[r], ks[k]);
        double missing = 0;
        if (!legacyStat(ks[k]) && std::any_of(v.begin(), v.end(), [](double x) { return !neo2p::core::finiteBits(x); })) {
            std::vector<double> finite;
            for (double x : v)
                if (neo2p::core::finiteBits(x)) finite.push_back(x);
            if (!finite.empty()) {
                auto mid = finite.begin() + finite.size() / 2;
                std::nth_element(finite.begin(), mid, finite.end());
                missing = finite.size() % 2 ? *mid : 0.5 * (*std::max_element(finite.begin(), mid) + *mid);
            }
        }
        for (double& x : v)
            if (!neo2p::core::finiteBits(x)) x = missing;
        std::vector<size_t> order(n);
        for (size_t r = 0; r < n; ++r) order[r] = r;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return v[a] < v[b]; });
        grid[k].resize(nodes);
        for (int j = 0; j < nodes; ++j) grid[k][size_t(j)] = v[order[ix[size_t(j)]]];
        std::vector<double> q(nodes - 1, 0.0);  // the fraction of cells between nodes
        for (int j = 0; j + 1 < nodes; ++j) {
            double sum = 0;
            for (size_t i = ix[size_t(j)]; i < ix[size_t(j) + 1]; ++i) sum += iscell[2 * order[i]] > 0.5;
            q[size_t(j)] = ix[size_t(j) + 1] > ix[size_t(j)] ? sum / double(ix[size_t(j) + 1] - ix[size_t(j)]) : 0.0;
        }
        // scipy's gaussian_filter1d(sigma 2, truncate 4, reflect) along the nodes
        const int lw = 8, m = nodes - 1;
        double w[2 * 8 + 1], ws = 0;
        for (int t = -lw; t <= lw; ++t) ws += w[t + lw] = std::exp(-0.5 * t * t / 4.0);
        p[k].assign(size_t(m), 0.0);
        for (int j = 0; j < m; ++j)
            for (int t = -lw; t <= lw; ++t) {
                int i = j + t;
                while (i < 0 || i >= m) i = i < 0 ? -i - 1 : 2 * m - i - 1;  // d c b a | a b c d | d c b a
                p[k][size_t(j)] += w[t + lw] / ws * q[size_t(i)];
            }
        for (size_t r = 0; r < n; ++r) X[r][k] = logOdds(v[r], grid[k], p[k]);
    }
    // Logistic regression as scikit-learn's liblinear (L2, C 100, the intercept a regularised feature of 1), by Newton's
    // method: min 0.5 |w|^2 + C sum log(1 + exp(-y w.x))
    const size_t D = K + 1;
    const double C = 100;
    std::vector<double> wv(D, 0.0);
    for (int it = 0; it < 100; ++it) {
        std::vector<double> g(wv), H(D * D, 0.0);
        for (size_t d = 0; d < D; ++d) H[d * D + d] = 1;
        for (size_t r = 0; r < n; ++r) {
            const double y = iscell[2 * r] > 0.5 ? 1.0 : -1.0;
            double mg = 0;
            for (size_t d = 0; d < D; ++d) mg += wv[d] * X[r][d];
            const double s = 1 / (1 + std::exp(y * mg)), dd = s * (1 - s);
            for (size_t a = 0; a < D; ++a) {
                g[a] -= C * s * y * X[r][a];
                for (size_t b = 0; b < D; ++b) H[a * D + b] += C * dd * X[r][a] * X[r][b];
            }
        }
        // H step = g (Gaussian elimination, partial pivoting)
        std::vector<double> step(g);
        for (size_t c = 0; c < D; ++c) {
            size_t piv = c;
            for (size_t r = c + 1; r < D; ++r)
                if (std::fabs(H[r * D + c]) > std::fabs(H[piv * D + c])) piv = r;
            if (std::fabs(H[piv * D + c]) < 1e-300) return err = "classifier: the fit did not solve", false;
            if (piv != c) {
                for (size_t b = 0; b < D; ++b) std::swap(H[c * D + b], H[piv * D + b]);
                std::swap(step[c], step[piv]);
            }
            for (size_t r = c + 1; r < D; ++r) {
                const double f = H[r * D + c] / H[c * D + c];
                for (size_t b = c; b < D; ++b) H[r * D + b] -= f * H[c * D + b];
                step[r] -= f * step[c];
            }
        }
        double big = 0;
        for (size_t c = D; c-- > 0;) {
            for (size_t b = c + 1; b < D; ++b) step[c] -= H[c * D + b] * step[b];
            step[c] /= H[c * D + c];
            big = std::max(big, std::fabs(step[c]));
        }
        for (size_t d = 0; d < D; ++d) wv[d] -= step[d];
        if (big < 1e-12) break;
    }
    for (size_t k = 0; k < K; ++k) coef[k] = wv[k];
    intercept = wv[K];
    for (double c : wv)
        if (!neo2p::core::finiteBits(c)) return err = "classifier: the fit did not converge", false;
    return true;
}

bool Classifier::save(const std::string& file, const std::string& source, int rois, std::string& err) const {
    nlohmann::json j;
    j["source"] = source, j["keys"] = keys, j["grid"] = grid, j["p"] = p, j["coef"] = coef, j["intercept"] = intercept, j["training_rois"] = rois;
    const auto dest=std::filesystem::u8path(file);
    if(!checkRunFile(dest,err))return false;
    neo2p::core::vproc::ExportFile tmp;if(!tmp.create(dest,err))return false;
    std::ofstream out(tmp.path, std::ios::binary);
    out << j.dump(1);
    out.close();if (!out) return err = "Cannot write: " + file, false;
    return tmp.publish(dest,err);
}

std::vector<double> Classifier::run(const std::vector<RoiStat>& stat) const {
    std::vector<double> out(stat.size() * 2);
    const bool extended = std::any_of(keys.begin(), keys.end(), [](const std::string& k) { return !legacyStat(k); });
    for (size_t r = 0; r < stat.size(); ++r) {
        double z = intercept;
        for (size_t k = 0; k < keys.size(); ++k) {
            // suite2p's own classifier: skew, compact, npix_norm; snr besides for one fitted to a manual curation
            // 
            const double x = statOf(stat[r], keys[k]);
            if (extended && !neo2p::core::finiteBits(x)) continue;
            z += coef[k] * logOdds(x, grid[k], p[k]);
        }
        const double prob = 1 / (1 + std::exp(-z));
        out[r * 2] = prob > 0.5 ? 1 : 0, out[r * 2 + 1] = prob;
    }
    return out;
}

}  // namespace neo2p
