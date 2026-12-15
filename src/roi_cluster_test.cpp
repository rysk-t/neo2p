// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
// Cluster map: k-means finds planted groups; the Rastermap-style order keeps a chain of groups in order.

#include <cmath>
#include <cstdio>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

#include "roi_cluster.h"
#include "s2p_post.h"

namespace {
void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
}  // namespace

int main() {
    try {
        using namespace neo2p::cluster;
        std::mt19937 rng(7);
        std::normal_distribution<float> noise(0.f, 0.3f);
        // 3 groups of 20 rows, each following its own random source, T = 1500 (binned to 1000)
        const int G = 3, per = 20, R = G * per, T = 1500;
        std::vector<std::vector<float>> src(G, std::vector<float>(T));
        for (auto& s : src)
            for (float& v : s) v = noise(rng) * 3;
        std::vector<float> values(size_t(R) * T);
        for (int r = 0; r < R; ++r)
            for (int t = 0; t < T; ++t) values[size_t(r) * T + t] = src[size_t(r / per)][size_t(t)] + noise(rng) + 5.f * float(r % 7);
        values[3] = NAN;  // a missing value is ignored
        Result k;
        std::string err;
        require(kmeans(values, R, T, 3, k, err), err.c_str());
        for (int g = 0; g < G; ++g) {
            std::set<int> labels;
            for (int r = g * per; r < (g + 1) * per; ++r) labels.insert(k.label[size_t(r)]);
            require(labels.size() == 1, "k-means: each planted group is one cluster");
        }
        require(k.label[0] != k.label[size_t(per)] && k.label[0] != k.label[size_t(2 * per)] && k.label[size_t(per)] != k.label[size_t(2 * per)],
                "k-means: the groups are apart");
        Result again;
        require(kmeans(values, R, T, 3, again, err) && again.label == k.label, "k-means: the same input gives the same clusters");

        // a chain: 6 groups, group g a mix of sources g and g + 1, so neighbours along the chain are alike
        const int C = 6, cper = 10, CR = C * cper;
        std::vector<std::vector<float>> s7(C + 1, std::vector<float>(T));
        for (auto& s : s7)
            for (float& v : s) v = noise(rng) * 3;
        std::vector<float> chain(size_t(CR) * T);
        std::vector<int> group(static_cast<size_t>(CR));
        std::vector<int> perm(static_cast<size_t>(C));
        for (int g = 0; g < C; ++g) perm[size_t(g)] = (g * 5) % C;  // the groups' rows shuffled
        for (int r = 0; r < CR; ++r) {
            const int g = perm[size_t(r / cper)];
            group[size_t(r)] = g;
            for (int t = 0; t < T; ++t) chain[size_t(r) * T + t] = s7[size_t(g)][size_t(t)] + s7[size_t(g + 1)][size_t(t)] + noise(rng);
        }
        Result m;
        require(rastermapStyle(chain, CR, T, C, m, err), err.c_str());
        std::vector<int> at(size_t(C), -1);
        for (int r = 0; r < CR; ++r) {
            require(at[size_t(group[size_t(r)])] < 0 || at[size_t(group[size_t(r)])] == m.label[size_t(r)], "Rastermap-style: a group is one cluster");
            at[size_t(group[size_t(r)])] = m.label[size_t(r)];
        }
        bool forward = true, backward = true;
        for (int g = 0; g < C; ++g) forward &= at[size_t(g)] == g, backward &= at[size_t(g)] == C - 1 - g;
        require(forward || backward, "Rastermap-style: the chain's groups in order along the line");
        std::puts("  PASS  cluster map: k-means and Rastermap-style order");

        // More ROIs than bins: eigenvectors of X^T X, then X V. Cover both
        // a short basis and the 32-component cap, with an entirely missing row.
        for (int bins : {13, 41}) {
            constexpr int rows = 79;
            std::vector<float> traces(size_t(rows) * bins, NAN);
            for (int r = 0; r < rows - 1; ++r)
                for (int t = 0; t < bins; ++t)
                    traces[size_t(r) * bins + t] = float((r < 41 ? 1 : -1) * (t % 7 - 3)) + noise(rng);
            Result tall;
            require(kmeans(traces, rows, bins, 2, tall, err), "Cluster map: tall input failed");
            require(tall.dims == (bins == 13 ? 12 : 32), "Cluster map: wrong component count");
            require(tall.label.back() == -1 && std::isnan(tall.position.back()), "Cluster map: missing row was clustered");
            for (int r = 0; r < rows - 1; ++r)
                require(tall.label[size_t(r)] == (r < 41 ? 0 : 1), "Cluster map: tall input mixed opposite traces");
        }
        std::puts("  PASS  cluster map: more ROIs than time bins");

        // The post-process window has its own randomized PCA. Exercise both
        // the short and the full 32-component products on rectangular input.
        for (int rows : {12, 48}) {
            constexpr int bins = 53;
            std::vector<float> traces(size_t(rows) * bins);
            for (int i = 0; i < rows; ++i)
                for (int t = 0; t < bins; ++t) traces[size_t(i) * bins + t] = float((i % 2 ? 1 : -1) * (t % 7 - 3));
            std::vector<int> labels;
            ::s2p::post::kmeansOrder(traces.data(), rows, bins, 2, 1, &labels);
            require(labels.size() == size_t(rows) && labels[0] != labels[1], "Post-process PCA separates opposite traces");
            for (int i = 0; i < rows; ++i) require(labels[i] == labels[i % 2], "Identical traces stay together");
        }
        std::puts("  PASS  post-process PCA with short and full component rows");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL  %s\n", e.what());
        return 1;
    }
}
