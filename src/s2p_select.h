// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// Curation without a GUI: sorting, selection in the displayed order, and image coordinates.
#pragma once

#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "s2p_names.h"

namespace s2p::curation {

// PeakZ .. Overlap (2026-11-30): RoiStat's measures from the traces and the images (s2p::roiMeasures fills them: NaN
// until it has). From FirstAdvanced on: "Show advanced features" only, except the appended basic MeanImg column.
enum Column { Id, Cell, Prob, NeoProb, Skew, Snr, Compact, Npix, Std, Aspect, Radius, Roughness, Solidity, PeakZ, FRatio,
              MaxF, NeuCorr, Asym, ImgCorr, Overlap, SpksZ, MaxFExZ, VcorrRing, MaxPRing, MeanImg,
              MeanRingZ, CoreShell, AngularSupport, TimeAsym, TauMatchZ, SecondPeakZ, NeuRegPeakZ, NeuSlope,
              ImgCorrMean, ImgCorrAct, LamEffFrac, DiamRatio, SomaScore, SomaReview, SomaMotionR2, Scale, ColumnCount };
constexpr int FirstAdvanced = MaxF;
constexpr bool columnVisible(int c, bool advanced, bool soma = true) {
    return (advanced && (soma || c < SomaScore)) || c < FirstAdvanced || c == MeanImg || c == Scale;
}
// Keep the stored column IDs stable while bringing the model scores into view beside Cell and Type.
inline std::vector<int> tableColumns(bool advanced, bool soma) {
    std::vector<int> columns;
    columns.reserve(ColumnCount);
    for (int c = 0; c < Scale; ++c)
        if (columnVisible(c, advanced, soma)) columns.push_back(c);
    if (advanced && soma) std::rotate(columns.begin() + Prob, columns.begin() + SomaScore, columns.end());
    columns.insert(columns.begin() + Prob, Scale);
    return columns;
}
// Persisted ImGui user IDs: 24 already belongs to Type. Keep old settings valid when appending measures.
constexpr int TypeTableId = 24;
constexpr int columnTableId(int c) { return c >= TypeTableId ? c + 1 : c; }
constexpr int columnFromTableId(int id) { return id > TypeTableId ? id - 1 : id; }
// A column's heading
inline const char* columnName(int c) {
    static const char* names[] = {"#", "Cell", "Prob", "NeoProb", "Skew", "SNR", "Compact", "Npix", "Std", "Aspect", "Radius", "Roughness",
                                  "Solidity", "PeakZ", "F/Fneu", "MaxF", "NeuCorr", "Asym", "ImgCorr", "Overlap", "SpksZ", "MaxFExZ",
                                  "VcorrRing", "MaxPRing", "MeanImg", "MeanRingZ", "CoreShell", "AngularSupport", "TimeAsym",
                                  "TauMatchZ", "SecondPeakZ", "NeuRegPeakZ", "NeuSlope", "ImgCorrMean", "ImgCorrAct", "LamEffFrac", "DiamRatio",
                                  "SomaScore", "SomaReview", "MotionR2", "Scale"};
    return c >= 0 && c < ColumnCount ? names[c] : "";
}

// Definitions for display-only evidence, shared by table headers and feature/axis menus.
inline const char* columnTip(int c, bool japanese) {
    static const char* text[][2] = {
        {"Uniform mean of finite meanImg ROI pixels; no lam weighting. Missing image/pixels: unavailable. Not a classifier input.",
         "ROI の有限な meanImg 画素値の均等平均。lam は使わない。画像・画素の欠測時は NaN。分類器には使わない。"},
        {"(MeanImg - ring median) / (1.4826 * ring MAD); ring is 3 px outside the bounding box, excluding all ROI pixels; fewer than 8 samples or zero MAD: unavailable.",
         "(MeanImg − リング中央値) / (1.4826 × リング MAD)。外接矩形の外側 3 px から全 ROI 画素を除く。有効画素 8 未満や MAD=0 なら NaN。"},
        {"(shell mean - core mean) / (shell mean - ring median); denominator < background noise sigma = 1.4826 * ring MAD (shell indistinguishable from background), denominator <= epsilon, or circle crossing image border: unavailable. Uniform centroid, R = sqrt(ROI pixels/pi), core <= 0.35R, shell 0.45–1R.",
         "(シェル平均 − 中心平均) / (シェル平均 − 背景中央値)。分母が背景雑音 σ = 1.4826 × リング MAD 未満（シェルが背景と区別できない）、ε 以下、円が画像外なら NaN。均等重心、R = sqrt(ROI 画素数/π)、中心 ≤0.35R、シェル 0.45–1R。"},
        {"Fraction of 8 shell sectors with at least 30% of pixels above ring median + max(1.4826 * ring MAD, epsilon); all sectors need samples and the complete circle must fit inside the image. Both circle measures need >=8 ring pixels; epsilon = 1e-6 * max(1, abs(median)).",
         "シェルの 8 方位のうち、画素の 30% 以上が背景中央値 + max(1.4826 × MAD, ε) を超える方位の割合。全方位に有効画素が必要で、円が画像外なら NaN。円の両指標はリング 8 画素以上が必要。ε = 1e-6 × max(1, |中央値|)。"},
        {"Skewness of consecutive finite first differences of F - neucoeff * Fneu; independent of fs; constant differences: unavailable.",
         "F − neucoeff × Fneu の連続する有限な 1 次差分の歪度。fs に依存しない。一定の差分では NaN。"},
        {"Peak Z of the future-looking exp(-t/(tau*fs)) matched filter on median-centered dF; noise = difference MAD/(0.67449*sqrt(2)), filter normalized by its L2 norm.",
         "中央値を引いた dF に exp(−t/(tau×fs)) を照合したピーク Z。雑音 = 差分 MAD/(0.67449×sqrt(2))、フィルターの L2 ノルムで正規化。"},
        {"Second highest positive local dF peak, at least 2*tau seconds from the highest, above the median in difference-noise units; none: 0; unknown tau/fs/noise: unavailable.",
         "最大ピークから 2×tau 秒以上離れた dF の局所最大の第 2 位を、中央値と差分雑音で Z 化。なければ 0、tau/fs/雑音不明なら NaN。"},
        {"Peak of median-centered F-on-Fneu regression residual / residual difference noise; fitted slope is clipped to [0,2].",
         "F を Fneu に回帰した残差の、中央値からのピーク / 残差の差分雑音。回帰の傾きは [0,2] に制限。"},
        {"Least-squares slope of F on Fneu, clipped to [0,2]; finite pairs only, constant Fneu: unavailable.",
         "F を Fneu に最小二乗回帰した傾き。[0,2] に制限し、有限な組のみ使用。一定の Fneu では NaN。"},
        {"Pearson correlation of lam with meanImgE (else meanImg) over the ROI bounding box + 3 px; lam is zero outside the ROI.",
         "ROI 外接矩形 + 3 px での lam と meanImgE (なければ meanImg) の Pearson 相関。ROI 外の lam は 0。"},
        {"Pearson correlation of lam with max_proj (else Vcorr) over the ROI bounding box + 3 px; lam is zero outside the ROI.",
         "ROI 外接矩形 + 3 px での lam と max_proj (なければ Vcorr) の Pearson 相関。ROI 外の lam は 0。"},
        {"(sum lam)^2 / (ROI pixel count * sum lam^2); 1 for uniform weights, small for concentrated weights.",
         "(Σlam)² / (ROI 画素数 × Σlam²)。均等な重みは 1、少数画素に集中すると小さくなる。"},
        {"2 * sqrt(ROI pixels/pi) / sqrt(diameter_y * diameter_x), using configured pixel diameters; no physical calibration needed; unknown diameter: unavailable.",
         "2 × sqrt(ROI 画素数/π) / sqrt(diameter_y × diameter_x)。直径は px、物理校正は不要。設定直径が不明なら NaN。"},
        {"Built-in neoSoma score at detection or manual addition. Changing the Cell label preserves the score.",
         "検出時または手動追加時の neoSoma 組み込み分類器のスコア。Cell 判定を変えても値は固定です。"},
        {"Review priority within this plane, combining structure (75%) and activity (25%) ranks.",
         "この面の中での確認用スコア。構造の順位を 75%、活動の順位を 25% として合わせます。"},
        {"Fraction of activity explained by residual motion on held-out bins. Review at 0.25 or above.",
         "別の時間区間で残留運動から説明できた活動の割合。0.25 以上は確認を推奨します。"},
        {"Diameter used for detection relative to the reference. 0% also marks manually added ROIs.",
         "基準径に対する検出時の直径の差。手動追加の ROI も 0% です。"},
    };
    return c>=MeanImg && c<ColumnCount ? text[c-MeanImg][japanese?1:0] : "";
}

inline double value(const std::vector<RoiStat>& stat, const std::vector<double>& iscell, int i, Column col) {
    const auto& s = stat[size_t(i)];
    switch (col) {
        case Cell: return iscell[size_t(2 * i)] > 0.5;
        case Prob: return iscell[size_t(2 * i + 1)];
        case NeoProb: return s.neoProb;
        case Skew: return s.skew;
        case Snr: return s.snr;
        case Compact: return s.compact;
        case Npix: return s.npix;
        case Std: return s.std;
        case Aspect: return s.aspectRatio;
        case Radius: return s.radius;
        case Roughness: return s.roughness;
        case Solidity: return s.solidity;
        case PeakZ: return s.peakZ;
        case FRatio: return s.fRatio;
        case MaxF: return s.maxF;
        case NeuCorr: return s.neuCorr;
        case Asym: return s.asym;
        case ImgCorr: return s.imgCorr;
        case Overlap: return s.overlapFrac;
        case SpksZ: return s.spksMaxZ;
        case MaxFExZ: return s.maxFExcessZ;
        case VcorrRing: return s.vcorrRing;
        case MaxPRing: return s.maxProjRing;
        case MeanImg: return s.meanIntensity;
        case MeanRingZ: return s.meanRingZ;
        case CoreShell: return s.coreShell;
        case AngularSupport: return s.angularSupport;
        case TimeAsym: return s.timeAsym;
        case TauMatchZ: return s.tauMatchZ;
        case SecondPeakZ: return s.secondPeakZ;
        case NeuRegPeakZ: return s.neuRegPeakZ;
        case NeuSlope: return s.neuSlope;
        case ImgCorrMean: return s.imgCorrMean;
        case ImgCorrAct: return s.imgCorrAct;
        case LamEffFrac: return s.lamEffFrac;
        case DiamRatio: return s.diamRatio;
        case SomaScore: return s.somaScore;
        case SomaReview: return s.somaReview;
        case SomaMotionR2: return s.somaMotionR2;
        case Scale: return s.somaDiameterOffset;
        default: return i;
    }
}

inline void sortRows(std::vector<int>& rows, const std::vector<RoiStat>& stat, const std::vector<double>& iscell,
                     Column col, bool ascending) {
    std::sort(rows.begin(), rows.end(), [&](int a, int b) {
        const double x = value(stat, iscell, a, col), y = value(stat, iscell, b, col);
        // Unknown statistics stay last in either direction; ties always use the ROI number.
        const bool fx = std::isfinite(x), fy = std::isfinite(y);
        if (fx != fy) return fx;
        if (!fx || x == y) return a < b;
        return ascending ? x < y : x > y;
    });
}

// The image, ROI list, scatter and histogram use the same Cell label.
inline bool inGroup(bool cell, int among) {
    return among == 2 || (among == 0) == cell;
}

// The ROIs whose column falls within [lo, hi] in ROI order. Unknown values are excluded.
inline std::vector<int> inRange(const std::vector<RoiStat>& stat, const std::vector<double>& iscell, Column col, double lo, double hi, int among) {
    std::vector<int> out;
    if (lo > hi) std::swap(lo, hi);
    for (int i = 0; i < int(stat.size()) && size_t(2 * i) < iscell.size(); ++i) {
        const bool cell = iscell[size_t(2 * i)] > 0.5;
        if (!inGroup(cell, among)) continue;
        const double x = value(stat, iscell, i, col);
        if (std::isfinite(x) && x >= lo && x <= hi) out.push_back(i);
    }
    return out;
}
// A column by its heading in the list ("npix", "SNR", "roughness", ...; any case); -1 if none.
inline int columnByName(std::string n) {
    for (char& c : n) c = char(std::tolower(static_cast<unsigned char>(c)));
    for (int k = 0; k < ColumnCount; ++k) {
        std::string name = columnName(k);
        for (char& c : name) c = char(std::tolower(static_cast<unsigned char>(c)));
        if (n == name) return k;
    }
    return -1;
}

enum class Transform { AsIs, Log, AsinhScaled };
enum class FeatureGroup { Function, Structure };
struct Feature {
    Column column;
    Transform transform;
    FeatureGroup group;
    bool core;
};
inline constexpr Feature features[] = {
    {Snr, Transform::AsIs, FeatureGroup::Function, true},
    {Skew, Transform::AsinhScaled, FeatureGroup::Function, true},
    {PeakZ, Transform::AsinhScaled, FeatureGroup::Function, true},
    {SpksZ, Transform::AsinhScaled, FeatureGroup::Function, true},
    {MaxFExZ, Transform::AsinhScaled, FeatureGroup::Function, true},
    {Std, Transform::AsinhScaled, FeatureGroup::Function, false},
    {FRatio, Transform::AsinhScaled, FeatureGroup::Function, false},
    {MaxF, Transform::AsinhScaled, FeatureGroup::Function, false},
    {NeuCorr, Transform::AsIs, FeatureGroup::Function, false},
    {Asym, Transform::AsinhScaled, FeatureGroup::Function, false},
    {VcorrRing, Transform::AsinhScaled, FeatureGroup::Structure, true},
    {MaxPRing, Transform::AsinhScaled, FeatureGroup::Structure, true},
    {Solidity, Transform::AsIs, FeatureGroup::Structure, true},
    {Compact, Transform::Log, FeatureGroup::Structure, true},
    {Npix, Transform::Log, FeatureGroup::Structure, true},
    {ImgCorr, Transform::AsIs, FeatureGroup::Structure, true},
    {Aspect, Transform::Log, FeatureGroup::Structure, false},
    {Roughness, Transform::Log, FeatureGroup::Structure, false},
    {Overlap, Transform::AsIs, FeatureGroup::Structure, false},
    {MeanImg, Transform::AsinhScaled, FeatureGroup::Structure, false},
    {MeanRingZ, Transform::AsinhScaled, FeatureGroup::Structure, false},
    {CoreShell, Transform::AsinhScaled, FeatureGroup::Structure, false},
    {AngularSupport, Transform::AsIs, FeatureGroup::Structure, false},
    {TimeAsym, Transform::AsinhScaled, FeatureGroup::Function, false},
    {TauMatchZ, Transform::AsinhScaled, FeatureGroup::Function, false},
    {SecondPeakZ, Transform::AsinhScaled, FeatureGroup::Function, false},
    {NeuRegPeakZ, Transform::AsinhScaled, FeatureGroup::Function, false},
    {NeuSlope, Transform::AsIs, FeatureGroup::Function, false},
    {ImgCorrMean, Transform::AsIs, FeatureGroup::Structure, false},
    {ImgCorrAct, Transform::AsIs, FeatureGroup::Structure, false},
    {LamEffFrac, Transform::AsIs, FeatureGroup::Structure, false},
    {DiamRatio, Transform::Log, FeatureGroup::Structure, false},
};
using FeatureMask = uint64_t;
static_assert(ColumnCount <= 64);
constexpr FeatureMask featureBit(Column column) { return FeatureMask(1) << column; }
constexpr FeatureMask groupFeatures(FeatureGroup group, bool includeOptional = false) {
    FeatureMask mask = 0;
    for (const Feature& f : features)
        if (f.group == group && (includeOptional || f.column < MeanImg)) mask |= featureBit(f.column);
    return mask;
}
constexpr FeatureMask advancedFeatures() {
    FeatureMask mask = 0;
    // Classifier and review scores are outputs, never inputs to the feature model.
    for (int c = MeanRingZ; c <= DiamRatio; ++c) mask |= featureBit(Column(c));
    return mask;
}
constexpr FeatureMask coreFeatures() {
    FeatureMask mask = 0;
    for (const Feature& f : features)
        if (f.core) mask |= featureBit(f.column);
    return mask;
}
// Rows of the returned matrix are selected features, columns are ROIs.
// Missing values are set to the feature mean for the scatter plots.
std::vector<std::vector<double>> scatterFeatures(const std::vector<RoiStat>& stat, FeatureMask mask);
// The same for the ROIs of several planes, one plane after another: each feature scaled over all of them together.
std::vector<std::vector<double>> scatterFeatures(const std::vector<const std::vector<RoiStat>*>& planes, FeatureMask mask);
bool scatterPca(const std::vector<std::vector<double>>& scores, std::vector<double>& x, std::vector<double>& y,
                double (&variancePercent)[2]);

// The ROI to go on to after labelling `chosen` (not back to the top): in the list as it was, the first
// after the last of them that is not among them; else the nearest before the first of them; -1 if none.
inline int nextAfterLabel(const std::vector<int>& rows, const std::set<int>& chosen) {
    int last = -1, first = int(rows.size());
    for (int k = 0; k < int(rows.size()); ++k)
        if (chosen.count(rows[size_t(k)])) last = std::max(last, k), first = std::min(first, k);
    for (int k = last + 1; k < int(rows.size()); ++k)
        if (!chosen.count(rows[size_t(k)])) return rows[size_t(k)];
    for (int k = std::min(first, int(rows.size())) - 1; k >= 0; --k)
        if (!chosen.count(rows[size_t(k)])) return rows[size_t(k)];
    return -1;
}

struct Selection {
    std::set<int> chosen;
    int active = -1, anchor = -1;

    bool has(int i) const { return chosen.find(i) != chosen.end(); }
    void clear() { chosen.clear(); active = anchor = -1; }

    void click(int i, const std::vector<int>& rows, bool ctrl = false, bool shift = false) {
        if (i < 0) {
            if (!ctrl && !shift) clear();
            return;
        }
        auto a = std::find(rows.begin(), rows.end(), anchor), b = std::find(rows.begin(), rows.end(), i);
        if (shift && a != rows.end() && b != rows.end()) {
            if (!ctrl) chosen.clear();
            if (a > b) std::swap(a, b);
            chosen.insert(a, b + 1);
        } else {
            if (!ctrl) chosen.clear();
            if (ctrl && has(i)) chosen.erase(i);
            else chosen.insert(i);
            anchor = i;
        }
        active = i;
    }

    bool move(const std::vector<int>& rows, int step, bool shift) {
        if (rows.empty()) return false;
        const auto it = std::find(rows.begin(), rows.end(), active);
        int pos = it == rows.end() ? (step > 0 ? 0 : int(rows.size()) - 1)
                                  : std::clamp(int(it - rows.begin()) + step, 0, int(rows.size()) - 1);
        click(rows[size_t(pos)], rows, false, shift);
        return true;
    }

    // Many removed at once (sorted, no repeats): the rest renumbered in one pass (removed(i) for each of
    // thousands was slow).
    void removed(const std::vector<int>& gone) {
        const auto below = [&gone](int k) { return int(std::lower_bound(gone.begin(), gone.end(), k) - gone.begin()); };
        const auto isGone = [&gone](int k) { return std::binary_search(gone.begin(), gone.end(), k); };
        std::set<int> next;
        for (int k : chosen)
            if (!isGone(k)) next.insert(next.end(), k - below(k));
        chosen.swap(next);
        active = active < 0 || isGone(active) ? -1 : active - below(active);
        anchor = anchor < 0 || isGone(anchor) ? -1 : anchor - below(anchor);
    }
    // Called after each removal, highest number first, so remaining ROI identities are preserved.
    void removed(int i) {
        std::set<int> next;
        for (int k : chosen) if (k != i) next.insert(k > i ? k - 1 : k);
        chosen.swap(next);
        active = active == i ? -1 : active > i ? active - 1 : active;
        anchor = anchor == i ? -1 : anchor > i ? anchor - 1 : anchor;
    }
};

// Normalized image coordinates. The viewport keeps the image's physical aspect ratio (including non-square pixels).
struct View {
    struct Point { double x, y; };
    double zoom = 1, x = 0, y = 0;
    static Point fit(int W, int H, double ux, double uy, double width, double height) {
        const double aspect = H * uy / (W * ux);
        if (width * aspect > height) return {height / aspect, height};
        return {width, width * aspect};
    }
    void reset() { zoom = 1; x = y = 0; }
    void clamp() {
        x = std::clamp(x, 0.0, 1.0 - 1.0 / zoom);
        y = std::clamp(y, 0.0, 1.0 - 1.0 / zoom);
    }
    double u(double sx) const { return x + sx / zoom; }
    double v(double sy) const { return y + sy / zoom; }
    Point pixel(double sx, double sy, double width, double height, int W, int H) const {
        return {u(std::clamp(sx / width, 0.0, 1.0)) * W, v(std::clamp(sy / height, 0.0, 1.0)) * H};
    }
    void wheel(double delta, double sx, double sy) {
        const double px = u(sx), py = v(sy);
        zoom = std::clamp(zoom * std::pow(1.2, delta), 1.0, 32.0);
        x = px - sx / zoom; y = py - sy / zoom;
        clamp();
    }
    void pan(double dx, double dy) { x -= dx / zoom; y -= dy / zoom; clamp(); }
};

}  // namespace s2p::curation
