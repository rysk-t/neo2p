// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// XYZ-tiling's tiles put together on one canvas (the viewer and the neo2p tool), placed by the stage and their overlaps
// (tile_register.h).
#pragma once

#include "finite_bits.h"
#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "frame.h"
#include "recording.h"
#include "tile_register.h"

namespace neo2p::core::vproc {

// ------------------------------------------------------------------ tiles put together
// XYZ-tiling's tiles on one canvas. Each goes where the stage was: its Config's Motor stage
// condition (the raw position of its first plane), else <base>_tiles.csv, else its row and column
// with no overlap. The stage's raw axes go to the image's as rig.yaml's stage.image_x / image_y say
// (changeable in the viewer: the mapping under which the seams line up is the right one).
// Then, optionally, registration: each pair of neighbouring tiles (in the grid) is lined up by the
// normalised cross-correlation of their overlap (structures only: the large-scale brightness
// removed), searched within kRegSearch px of where the stage puts it; pairs that match well enough
// join their tiles, each group of joined tiles keeps the stage position of its first tile. On the
// rig (2026-10-19) the stage put neighbours ~10 % off (scale) and ~25 px apart by direction
// (backlash), which registration takes out.
// The joined tiles are placed by least squares over all their pairs (2026-10-20; before, along one
// tree of pairs, which piled the loops' few px of disagreement onto some seams: up to 13 px on the
// rig); a pair more than kRegMaxResidual px off the solution is dropped and it is solved again.
// Overlaps are averaged, leaving out each tile's edge columns without samples (flatEdge), so a wrong
// placement shows as doubled structures. The canvas is shrunk by a whole factor to at most
// kMaxCanvas pixels a side.
constexpr int kMaxCanvas = 4096, kRegSearch = 96;
constexpr double kRegMinNcc = 0.25;
constexpr double kRegMaxResidual = 6;  // px: a pair this far off the least-squares placement is a wrong match

// Columns at the left / right edge of plane (0, 0) with no samples of their own: interpolated in
// every row by the recording's samples_per_pixel, or for a recording without it, in (nearly) every
// row equal to the next one inwards (the engine fills them from the nearest sample; e.g. at the 7 MHz
// laser clock the record does not reach the image's left end, 2026-10-20). Left out of the overlaps.
int flatEdge(const Recording& r, bool left);

// Which way the tiles go and how far (rig.yaml stage: image_x / image_y, image_scale,
// image_rotation_deg; the recording's session.json extra.tiling has the values it was planned with).
struct ImageAxes {
    std::string x = "+X", y = "+Y";
    double scale[2] = {1, 1};
    double rotDeg = 0;
};

struct Mosaic {
    std::vector<std::unique_ptr<Recording>> tiles;
    std::vector<std::string> names;
    std::vector<int> row, col;
    std::vector<std::array<double, 2>> stage;  // raw X, Y (um) of each tile
    std::vector<int> skipL, skipR;             // each tile's edge columns without samples (flatEdge)
    std::string stageFrom;                     // where the positions came from ("" = the grid)
    std::vector<int> ox, oy;                   // each tile's origin on the full-size canvas (px)
    int fullW = 0, fullH = 0, decim = 1, W = 0, H = 0;
    double stepX = 1, stepY = 1;  // um per canvas pixel
    // Registration (registerTiles): each tile's group (its first tile) and place in the group (px).
    bool useReg = true;
    std::vector<int> group;
    std::vector<std::array<int, 2>> inGroup;
    using Pair = tiles::Pair;
    std::vector<Pair> pairs;
    ImageAxes axes;    // as last placed
    int regZ = -1;     // the step registered on (-1: the mean over Z)

    // Where the stage puts each tile (the image's move for the stage's: ax.scale and ax.rotDeg), then
    // the registered groups' tiles where their pairs put them.
    void place(const ImageAxes& ax) {
        axes = ax;
        const Recording& r0 = *tiles[0];
        const double sx = r0.cfg.step[1] > 0 ? r0.cfg.step[1] : 1, sy = r0.cfg.step[2] > 0 ? r0.cfg.step[2] : 1;
        auto dir = [](const std::string& d, int& axis, double& sign) {
            sign = !d.empty() && d[0] == '-' ? -1 : 1;
            axis = d.size() > 1 && d[1] == 'Y' ? 1 : 0;
        };
        int iax = 0, iay = 1;
        double gx = 1, gy = 1;
        dir(ax.x, iax, gx);
        dir(ax.y, iay, gy);
        const double th = ax.rotDeg * 3.14159265358979 / 180, c = std::cos(th), sn = std::sin(th);
        const size_t n = tiles.size();
        ox.assign(n, 0), oy.assign(n, 0);
        for (size_t i = 0; i < n; ++i) {
            if (!stageFrom.empty()) {
                const double u = ax.scale[0] * gx * (stage[i][size_t(iax)] - stage[0][size_t(iax)]);  // um along the image's x
                const double v = ax.scale[1] * gy * (stage[i][size_t(iay)] - stage[0][size_t(iay)]);
                ox[i] = int(std::lround((c * u - sn * v) / sx));
                oy[i] = int(std::lround((sn * u + c * v) / sy));
            } else {
                ox[i] = (col[i] - 1) * r0.W;
                oy[i] = (row[i] - 1) * r0.H;
            }
        }
        if (useReg && group.size() == n)  // registered groups: their first tile where the stage put it
            for (size_t i = 0; i < n; ++i) {
                const size_t g = size_t(group[i]);
                if (g != i) ox[i] = ox[g] + inGroup[i][0], oy[i] = oy[g] + inGroup[i][1];
            }
        const int mx = *std::min_element(ox.begin(), ox.end()), my = *std::min_element(oy.begin(), oy.end());
        fullW = fullH = 0;
        for (size_t i = 0; i < n; ++i) {
            ox[i] -= mx, oy[i] -= my;
            fullW = std::max(fullW, ox[i] + r0.W);
            fullH = std::max(fullH, oy[i] + r0.H);
        }
        decim = std::max(1, (std::max(fullW, fullH) + kMaxCanvas - 1) / kMaxCanvas);
        W = (fullW + decim - 1) / decim;
        H = (fullH + decim - 1) / decim;
        stepX = sx * decim;
        stepY = sy * decim;
    }

    // Lines up neighbouring tiles by their overlap (tile_register.h) in plane 0 of (t, z), or of the
    // mean over Z at t when z < 0 (the default: a single step can show nothing at a tile's depth),
    // around where the stage puts them; then places them again. Each pair uses the channel that
    // matches best; the columns without samples are left out.
    void registerTiles(int t, int z, const ImageAxes& ax) {
        const bool keep = useReg;
        useReg = false;
        group.clear();
        place(ax);  // where the stage puts them
        useReg = keep;
        const Recording& r0 = *tiles[0];
        const int W0 = r0.W, H0 = r0.H, ch = std::min(r0.adCh, kMaxChannels);
        const size_t n = tiles.size(), px = size_t(W0) * H0;
        regZ = z;
        std::vector<std::vector<std::vector<float>>> hp(n);  // [tile][channel]
        std::vector<float> img(px);
        for (size_t i = 0; i < n; ++i)
            for (int c = 0; c < ch; ++c) {
                const Recording& r = *tiles[i];
                std::fill(img.begin(), img.end(), 0.f);
                int k = 0;
                for (int zz = z < 0 ? 0 : z; zz < (z < 0 ? r.Z : z + 1); ++zz)
                    if (const uint16_t* p = r.signalFilled(t, zz, c) ? nullptr : r.plane(t, zz, c); p) {
                        for (size_t j = 0; j < px; ++j) img[j] += valueOf(r, p[j]);
                        size_t mat = 0;
                        uint16_t mv[4];
                        if (r.marks(p, mat, mv))  // a DCIMG tile's camera mark: the values it stands for
                            for (size_t j = 0; j < 4 && mat + j < px; ++j)
                                img[mat + j] += float(valueOf(r, mv[j])) - float(valueOf(r, p[mat + j]));
                        ++k;
                    }
                if (!k) {
                    hp[i].push_back({});
                    continue;
                }
                for (float& v : img) v /= float(k);
                hp[i].push_back(tiles::highpass(img.data(), W0, H0));
            }
        pairs.clear();
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j) {
                const bool right = row[j] == row[i] && col[j] == col[i] + 1, below = col[j] == col[i] && row[j] == row[i] + 1;
                if (!right && !below) continue;
                const int sx = ox[j] - ox[i], sy = oy[j] - oy[i];
                const int skip[2] = {skipL[i], skipL[j]};
                Pair best;
                best.a = int(i), best.b = int(j), best.dx = sx, best.dy = sy;
                for (int c = 0; c < ch; ++c) {
                    if (hp[i][size_t(c)].empty() || hp[j][size_t(c)].empty()) continue;
                    Pair q = best;
                    tiles::match(hp[i][size_t(c)], hp[j][size_t(c)], W0, H0, sx, sy, kRegSearch, q, skip);
                    if (q.ncc > best.ncc) best = q;
                }
                pairs.push_back(best);
            }
        std::vector<std::array<double, 2>> pos;
        tiles::solve(int(n), pairs, kRegMinNcc, kRegMaxResidual, group, pos);
        inGroup.assign(n, {0, 0});
        for (size_t i = 0; i < n; ++i) inGroup[i] = {int(std::lround(pos[i][0])), int(std::lround(pos[i][1]))};
        place(ax);
    }
    int pairsUsed() const {
        int k = 0;
        for (const Pair& q : pairs) k += q.used ? 1 : 0;
        return k;
    }

    // Plane s of (t, z) of every tile, or of their projections (`proj`, one per tile), on the canvas.
    bool frame(int t, int z, int s, const std::vector<std::vector<float>>* proj, Frame& f) const {
        const Recording& r0 = *tiles[0];
        const int ch = std::min(r0.adCh, kMaxChannels);
        const size_t cpx = size_t(W) * H, px = size_t(r0.W) * r0.H;
        f.width = W, f.height = H, f.channels = ch;
        f.pixels.resize(cpx * size_t(ch));
        f.gaps.clear();
        f.invalid.clear();
        std::vector<float> sum(cpx), wsum(cpx);
        std::vector<int> ux(size_t(r0.W));
        bool any = false;
        for (int c = 0; c < ch; ++c) {
            std::fill(sum.begin(), sum.end(), 0.f);
            std::fill(wsum.begin(), wsum.end(), 0.f);
            for (size_t i = 0; i < tiles.size(); ++i) {
                const Recording& r = *tiles[i];
                const int sig = s * r.adCh + c;
                const float* pf = nullptr;
                const uint16_t* pu = nullptr;
                if (proj) {
                    if (i < proj->size() && (*proj)[i].size() == px * size_t(r.C)) pf = (*proj)[i].data() + size_t(sig) * px;
                } else {
                    if (!r.signalFilled(t, z, sig)) pu = r.plane(t, z, sig);
                }
                if (!pf && !pu) continue;  // a tile with fewer steps (stopped early) or a filled block
                any = true;
                size_t mat = 0;
                uint16_t mv[4];
                const bool marked = pu && r.marks(pu, mat, mv);  // a DCIMG tile's camera mark
                const auto rawAt = [&](size_t i) { return float(valueOf(r, marked && i - mat < 4 ? mv[i - mat] : pu[i])); };
                for (int x = 0; x < r.W; ++x) ux[size_t(x)] = (ox[i] + x) / decim;
                const int x0 = i < skipL.size() ? skipL[i] : 0, x1 = r.W - (i < skipR.size() ? skipR[i] : 0);
                // Overlaps blended by the distance to each tile's own edge (its sampled area), so a
                // tile's edge (the resonant's thin samples) gives way to the other's middle.
                const int ramp = std::max(8, std::min(r.W, r.H) / 8);
                for (int y = 0; y < r.H; ++y) {
                    const size_t row0 = size_t((oy[i] + y) / decim) * size_t(W);
                    for (int x = x0; x < x1; ++x) {
                        const size_t k = row0 + size_t(ux[size_t(x)]);
                        const float w = tiles::feather(x, y, x0, x1, r.H, ramp);
                        const size_t j = size_t(y) * r.W + x;
                        if (pf && !finiteBits(pf[j])) continue;
                        sum[k] += w * (pf ? pf[j] : rawAt(j));
                        wsum[k] += w;
                    }
                }
            }
            int16_t* d = f.channel(c);
            for (size_t k = 0; k < cpx; ++k) {
                if (wsum[k] > 0) d[k] = int16_t(std::clamp(sum[k] / wsum[k] + 0.5f, -32768.f, 32767.f));
                else {
                    if (!f.hasInvalid()) f.initInvalid();
                    f.markInvalid(k, c);
                    d[k] = 0;
                }
            }
        }
        return any;
    }
};

// The tiles of a mosaic entry opened and placed. False + err if a tile cannot be opened or has
// another shape than the first. prog: the tiles opened so far (OpenProgress).
bool openMosaic(const Entry& e, ImageAxes axes, std::unique_ptr<Mosaic>& out, std::string& err, OpenProgress* prog = nullptr);

}  // namespace neo2p::core::vproc
