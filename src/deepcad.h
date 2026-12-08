// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only.
// Adapted from Xinyang Li, Yixin Li, Yiliang Zhou et al. (Nature Biotechnology 2023,
// doi:10.1038/s41587-022-01450-8), cabooster/DeepCAD-RT, GPL-3.0,
// commit 0f53a5e09b4355d03b5ab2d9923b6caa96ddd643:
// network.py, model_3DUnet.py, buildingblocks.py, data_process.py,
// train_collection.py and test_collection.py. C++ API, explicit movie/mask
// and profile options, and temporally held-out validation added.
#pragma once

#include <filesystem>
#include <functional>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

namespace neo2p::deepcad {
inline constexpr const char* upstream = "0f53a5e09b4355d03b5ab2d9923b6caa96ddd643";
using Json = nlohmann::json;
namespace fs = std::filesystem;

struct Movie {
    int t=0, h=0, w=0;
    std::vector<float> data;
    std::vector<uint8_t> valid;
    // Optional bounded, random-access backing store. The reader writes a
    // contiguous rectangle in row-major order; it must preserve invalid pixels.
    using Reader=std::function<void(int,int,int,int,int,float*)>;
    Reader reader;
    // Optional per-frame/per-row measured interval [lo,hi) on registered grid.
    // Metadata is O(T*H), not a T*H*W bitmap; disjoint rows are conservative.
    std::vector<int32_t> support;
    size_t frameSize() const { return size_t(h)*w; }
    size_t offset(int z,int y,int x) const { return size_t(z)*frameSize()+size_t(y)*w+x; }
    void check(bool requireValid=true) const;
    void read(int z,int y,int x,int nh,int nw,float* dest) const;
    std::pair<int,int> span(int t,int y)const {
        if(support.empty())return {0,w};
        const auto i=(size_t(t)*h+y)*2;return {support[i],support[i+1]};
    }
};
struct Stats {float mean=0, std=1;};
enum class Profile {Eval,Official};
struct Tile {int begin,end,keepBegin,keepEnd;};
std::vector<Tile> tiles(int n,int patch,Profile profile);
Stats stats(const Movie&,int begin,int end);
std::string fingerprint(const Movie&);
Json noiseLag1(const Movie&);
struct TrainOptions {
    int patchT=128, patchXY=128, batch=2, epochs=20, steps=1000, valBatches=30, seed=0;
    double lr=5e-5, valFraction=.15;
    bool cpu=false, amp=true;
    double ramGb=1.;
};
struct InferOptions {
    Profile profile=Profile::Eval;
    int patch=0; // standalone default: eval training cube, or official 150
    bool cpu=false, amp=true;
    double ramGb=1.;
};
Json train(const Movie&,const fs::path& modelDir,const TrainOptions&);
Movie infer(const Movie&,const fs::path& weights,Stats, const InferOptions&, Json& report);
// Frame/rectangle sink (same layout as Movie::Reader). Streaming path never
// materializes the full denoised recording, even with a small RAM budget.
using Writer=std::function<void(int,int,int,int,int,const float*)>;
// Optional direct detection-bin sink: same float additions in acquisition
// order, excluding only non-acquired frames. Output indices are bins, and
// values are sums (the parent divides by the acquisition count).
struct BinSums {
    int size=0,count=0;
    std::vector<uint8_t> acquired;
    std::function<const uint64_t*(int)> invalidFrame; // packed rows, separate from network support
};
void inferTo(const Movie&,const fs::path& weights,Stats,const InferOptions&,const Writer&,Json& report,const BinSums& bins={});
uint64_t ramBudget(double gb);
void recordPeakRam(Json&);
void importWeights(const fs::path& input,const fs::path& output);
void golden(const fs::path& weights,const fs::path& input,const fs::path& expected,bool cpu);
void selfTest(bool cpu);
}
