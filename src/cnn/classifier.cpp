// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "cnn/classifier.h"
#include "cnn/cell_fit.h"
#include "cnn/features.h"

#include <algorithm>
#include <iterator>

namespace neo2p::cnn {
namespace {
constexpr size_t dimension = std::tuple_size<CellFeatures>::value;
static_assert(dimension + 1 == std::size(cell_fit::coef) && dimension + 1 == std::size(cell_fit::mean) &&
              dimension + 1 == std::size(cell_fit::scale));

double term(size_t k, double x) {
    return cell_fit::coef[k] * std::clamp((x - cell_fit::mean[k]) / cell_fit::scale[k], -4., 4.);
}
}  // namespace

bool validCandidates(const std::vector<RoiStat>& stat, std::string& err) {
    for (const auto& roi : stat) {
        if (roi.manual) continue;
        if (!core::finiteBits(roi.cnnScore) || roi.cnnScore < 0. || roi.cnnScore > 1.)
            return err = "The neoSoma CNN 1.0 Light classifier requires cnn_score from neoSoma CNN 1.0 Light detection (stat.json)", false;
    }
    return true;
}

bool classifyCells(const std::vector<RoiStat>& stat, const std::vector<float>& f, const std::vector<float>& neuropil,
                   int frames, std::vector<double>& iscell, std::string& err) {
    if (!validCandidates(stat, err)) return false;
    if (frames <= 0 || f.size() != stat.size() * size_t(frames) || neuropil.size() != f.size())
        return err = "neoSoma CNN 1.0 Light classifier: invalid trace dimensions", false;

    // Estimate nuisance scales within this plane. A missing statistic contributes
    // neither to its scale nor to the fitted logit. Retain absolute CNN strength.
    std::vector<CellFeatures> x(stat.size());
    CellFeatures means{}, sq{};
    std::array<size_t, dimension> counts{};
    const bool havePrimary = std::any_of(stat.begin(), stat.end(), [](const RoiStat& r) {
        return !r.manual && !r.somaDiameterOffset;
    });
    for (size_t i = 0; i < stat.size(); ++i) {
        if (stat[i].manual) continue;
        x[i] = cellFeatures(stat[i], f.data() + i * frames, neuropil.data() + i * frames, frames);
        // Score additions against the existing population without shifting its probabilities.
        if (havePrimary && stat[i].somaDiameterOffset) continue;
        for (size_t j = 0; j < dimension; ++j) {
            const double v = x[i][j];
            if (!core::finiteBits(v)) continue;
            const double delta = v - means[j];
            means[j] += delta / double(++counts[j]);
            sq[j] += delta * (v - means[j]);
        }
    }
    CellFeatures scale{};
    for (size_t j = 0; j < dimension; ++j)
        scale[j] = counts[j] ? std::sqrt(std::max(1.e-10, sq[j] / double(counts[j]))) : 1.;

    iscell.resize(2 * stat.size());
    for (size_t i = 0; i < stat.size(); ++i) {
        if (stat[i].manual) {
            iscell[2 * i] = 1.;
            iscell[2 * i + 1] = std::numeric_limits<double>::quiet_NaN();
            continue;
        }
        double logit = cell_fit::intercept + term(0, stat[i].cnnScore);
        for (size_t j = 0; j < dimension; ++j) {
            if (!core::finiteBits(x[i][j])) continue;
            const double relative = std::clamp((x[i][j] - means[j]) / scale[j], -4., 4.);
            logit += term(1 + j, relative);
        }
        const double value = 1. / (1. + std::exp(-logit));
        iscell[2 * i] = value >= cell_fit::threshold ? 1. : 0.;
        iscell[2 * i + 1] = value;
    }
    return true;
}

}  // namespace neo2p::cnn
