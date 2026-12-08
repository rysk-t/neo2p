// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// roi_traces's definitions (roi_traces.h).
#include "roi_traces.h"
#include "finite_bits.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "recording_cache.h"
#include "text.h"

namespace neo2p::core::vproc {

namespace fs = std::filesystem;
using namespace detail;

void movingMean(std::vector<float>& v, int half) {
    const size_t n = v.size();
    if (half < 1 || n < 2) return;
    std::vector<double> s(n + 1, 0.0);
    std::vector<int> c(n + 1, 0);
    for (size_t i = 0; i < n; ++i) {
        const bool ok = finiteBits(v[i]);
        s[i + 1] = s[i] + (ok ? v[i] : 0.0), c[i + 1] = c[i] + (ok ? 1 : 0);
    }
    for (size_t i = 0; i < n; ++i) {
        const size_t a = i >= size_t(half) ? i - size_t(half) : 0, b = std::min(n, i + size_t(half) + 1);
        const int k = c[b] - c[a];
        v[i] = k ? float((s[b] - s[a]) / k) : std::nanf("");
    }
}

std::vector<float> runningPercentile(const std::vector<float>& v, int half, double pct) {
    const int n = int(v.size());
    std::vector<float> out(v.size(), std::nanf(""));
    if (n == 0) return out;
    half = std::max(1, half);
    const int stride = std::max(1, half / 25);
    std::vector<int> at;
    for (int i = 0; i < n; i += stride) at.push_back(i);
    if (at.back() != n - 1) at.push_back(n - 1);
    std::vector<float> got(at.size(), std::nanf("")), buf;
    for (size_t k = 0; k < at.size(); ++k) {
        buf.clear();
        for (int j = std::max(0, at[k] - half); j <= std::min(n - 1, at[k] + half); ++j)
            if (finiteBits(v[size_t(j)])) buf.push_back(v[size_t(j)]);
        if (buf.empty()) continue;
        const size_t q = std::min(buf.size() - 1, size_t(std::clamp(pct, 0.0, 100.0) / 100 * double(buf.size() - 1) + 0.5));
        std::nth_element(buf.begin(), buf.begin() + long(q), buf.end());
        got[k] = buf[q];
    }
    if (at.size() == 1) out[0] = got[0];
    for (size_t k = 0; k + 1 < at.size(); ++k) {  // between the anchors (a NaN one: the other's value)
        const float a = !finiteBits(got[k]) ? got[k + 1] : got[k], b = !finiteBits(got[k + 1]) ? a : got[k + 1];
        for (int i = at[k]; i <= at[k + 1]; ++i) out[size_t(i)] = float(a + (b - a) * double(i - at[k]) / double(at[k + 1] - at[k]));
    }
    return out;
}

// ------------------------------------------------------------------ RoiTracer
RoiTracer::~RoiTracer() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
}

void RoiTracer::add(Item it) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& w : work_)
        if (w->item.id == it.id) w->gone = true;
    auto w = std::make_unique<Work>();
    w->left = n_;
    const int C = std::min(r_.adCh, kMaxChannels);
    for (int c = 0; c < C; ++c) {
        w->tr.v[c].assign(size_t(n_), std::numeric_limits<float>::quiet_NaN());
        if (!it.np.empty()) w->tr.np[c].assign(size_t(n_), std::numeric_limits<float>::quiet_NaN());
    }
    w->item = std::move(it);
    work_.push_back(std::move(w));
    cv_.notify_all();
}

bool RoiTracer::has(int id, const std::string& key) const {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& w : work_)
        if (!w->gone && w->item.id == id && w->item.key == key) return true;
    return false;
}

double RoiTracer::progress(int id) const {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& w : work_)
        if (!w->gone && w->item.id == id) return 1.0 - double(w->left) / std::max(1, n_);
    return -1;
}

std::vector<RoiTracer::Done> RoiTracer::take() {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<Done> d = std::move(done_);
    done_.clear();
    return d;
}

void RoiTracer::run() {
    motion::ThreadPool pool(0);
    const double zero = r_.cfg.adZero;
    const int C = std::min(r_.adCh, kMaxChannels);
    Frame f, g, h;
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        work_.erase(std::remove_if(work_.begin(), work_.end(), [](const auto& w) { return w->gone; }), work_.end());
        cv_.wait(lk, [&] { return stop_ || !work_.empty(); });
        if (stop_) return;
        const int k = pos_;
        std::vector<Work*> now;
        std::set<int> planes;
        for (auto& w : work_) {
            now.push_back(w.get()), planes.insert(w->item.plane);
            if (w->item.plane2 >= 0) planes.insert(w->item.plane2);
        }
        lk.unlock();  // the frame read and summed without the lock: add / keep / take go on meanwhile
        const int ft = alongT_ ? k : fixed_, fz = alongT_ ? fixed_ : k;
        // Each plane's pixels at this frame, all of them first: a ratio ROI takes two planes at once.
        struct PlaneData {
            bool got = false;
            // Uncorrected planes can be sampled directly. Each absent channel has a null pointer.
            const uint16_t* src[kMaxChannels] = {};
            size_t mat[kMaxChannels] = {};
            uint16_t mv[kMaxChannels][4] = {};
            bool marked[kMaxChannels] = {};
            // Corrected: the frame as shown (motion, alignment).
            bool useFrame = false;
            Frame frame;
            std::vector<float> signal[kMaxChannels];
            std::vector<uint64_t> invalid[kMaxChannels];
        };
        std::map<int, PlaneData> data;
        for (int p : planes) {
            PlaneData& d = data[p];
            if (scan_) {
                for (int c=0;c<C;++c) {
                    if (scan_->read(r_,ft,fz,p,c,d.signal[c],m_.get(),al_.get(),nullptr,&d.invalid[c])) d.got=true;
                    else d.signal[c].clear();
                }
                continue;
            }
            if (!m_ && !al_) {
                bool any = false;
                for (int c = 0; c < C; ++c) any |= (d.src[c] = r_.plane(ft, fz, p * r_.adCh + c)) != nullptr;
                if (!any || r_.missing(ft, fz, p)) continue;
                for (int c = 0; c < C; ++c) d.marked[c] = d.src[c] && r_.marks(d.src[c], d.mat[c], d.mv[c]);
                d.got = true;
                continue;
            }
            const bool got = planeFrame(r_, ft, fz, p, nullptr, f);
            const Frame* cur = got && m_ && m_->apply(p, ft, fz, f, g, pool) ? &g : &f;
            if (got && al_ && al_->apply(p, *cur, h, pool)) cur = &h;
            if (got) d.frame = *cur, d.useFrame = d.got = true;
        }
        // Channel c there (a corrected frame's channels; the recording's: 0 where not there, as before).
        const auto has = [&](const PlaneData& d, int c) { return scan_ ? !d.signal[c].empty() : d.useFrame ? c < d.frame.channels : d.src[c] != nullptr; };
        const auto val = [&](const PlaneData& d, int c, uint32_t i) -> double {
            if (scan_) return double(d.signal[c][i])+zero;
            if (d.useFrame) return d.frame.channel(c)[i];
            const uint16_t* q = d.src[c];
            const uint16_t v = d.marked[c] && i - d.mat[c] < 4 ? d.mv[c][i - d.mat[c]] : q[i];
            return std::min<uint16_t>(valueOf(r_, v), 32767);
        };
        const auto valid=[&](const PlaneData& d,int c,uint32_t i){
            if(scan_){const auto& bits=d.invalid[c];const size_t rw=(size_t(r_.W)+63)/64;
                return bits.empty()||!(bits[i/r_.W*rw+(i%r_.W)/64]>>(i%r_.W%64)&1ULL);}
            return !d.useFrame||d.frame.isValidIdx(i,c);
        };
        const float none = std::numeric_limits<float>::quiet_NaN();
        for (Work* w : now) {
            const Item& it = w->item;
            const PlaneData& a = data[it.plane];
            if (!a.got) continue;
            if (it.plane2 < 0 || it.plane2 == it.plane) {
                const double offset = it.plane2 < 0 ? zero : it.ratioZero;
                for (int c = 0; c < C; ++c) {
                    if (!has(a, c)) continue;
                    const auto mean = [&](const std::vector<uint32_t>& idx) {
                        double sum = 0;
                        size_t count = 0;
                        for (uint32_t i : idx)
                            if (valid(a,c,i)) sum += val(a, c, i), ++count;
                        return count ? float(sum / count - offset) : none;
                    };
                    w->tr.v[c][size_t(k)] = mean(it.idx);
                    if (!w->tr.np[c].empty()) w->tr.np[c][size_t(k)] = mean(it.np);
                }
                continue;
            }
            // A ratio ROI: the mean of its pixels' own ratios (those whose den is above the ratio's zero).
            const PlaneData& b = data[it.plane2];
            if (!b.got) continue;
            for (int c = 0; c < C; ++c) {
                if (!has(a, c) || !has(b, c)) continue;
                const auto mean = [&](const std::vector<uint32_t>& idx) {
                    double s = 0;
                    int n = 0;
                    for (uint32_t i : idx) {
                        if (!valid(a,c,i)||!valid(b,c,i)) continue;
                        const double dn = val(b, c, i) - it.ratioZero;
                        if (dn > 0) s += (val(a, c, i) - it.ratioZero) / dn, ++n;
                    }
                    return n ? float(s / n) : none;
                };
                w->tr.v[c][size_t(k)] = mean(it.idx);
                if (!w->tr.np[c].empty()) w->tr.np[c][size_t(k)] = mean(it.np);
            }
        }
        lk.lock();
        for (Work* w : now)
            if (!w->gone && --w->left <= 0) {
                done_.push_back({w->item.id, w->item.key, std::move(w->tr)});
                w->gone = true;
            }
        pos_ = (k + 1) % std::max(1, n_);
    }
}

bool saveRoisFile(const fs::path& f, const std::vector<Roi>& rois, float um) {
    nlohmann::json j = {{"what", "rois"}, {"roi_um", um}, {"rois", nlohmann::json::array()}};
    for (const Roi& r : rois)
        j["rois"].push_back({{"id", r.id}, {"plane", r.plane}, {"lane", r.lane}, {"ch", r.ch}, {"x", r.x}, {"y", r.y}, {"um", r.um}, {"colour", r.colour}});
    return saveCache(f, j, nullptr, 0);
}

bool loadRoisFile(const fs::path& f, int planes, std::vector<Roi>& rois, float& um, int& nextId) {
    nlohmann::json j;
    std::vector<char> data;
    if (!loadCache(f, {{"what", "rois"}}, j, data) || !j.contains("rois") || !j["rois"].is_array()) return false;
    um = std::clamp(j.value("roi_um", 10.f), 2.f, 50.f);
    for (const auto& e : j["rois"]) {
        Roi r;
        r.id = e.value("id", 0), r.plane = e.value("plane", 0), r.lane = e.value("lane", -1), r.ch = e.value("ch", -1);
        r.x = e.value("x", 0.f), r.y = e.value("y", 0.f), r.um = e.value("um", um), r.colour = e.value("colour", roiColour(r.id));
        if (r.id <= 0 || r.plane < 0 || (r.plane >= planes && !(r.plane == kRatioPlane && planes > 1))) continue;
        if (!(r.um > 0)) r.um = um;
        rois.push_back(r);
        nextId = std::max(nextId, r.id + 1);
    }
    return true;
}

fs::path roiTraceCacheFile(const Recording& r, const std::string& name) {
    const fs::path d = cacheDir(r);
    return d.empty() ? fs::path() : d / fs::u8path(name + "_traces_obs" + std::to_string(kObservationVersion) + ".f32");
}

nlohmann::json roiTraceCacheWant(const Recording& r, const std::string& ctx) {
    return {{"what", "roi traces 3"}, {"stamp", recordingStamp(r)}, {"ctx", ctx}, {"observation_version", kObservationVersion}};
}

bool saveTraces(const fs::path& f, const nlohmann::json& want, int C, int N, const std::vector<std::pair<std::string, const RoiTrace*>>& traces) {
    nlohmann::json head = want;
    head["channels"] = C, head["n"] = N, head["rois"] = nlohmann::json::array();
    std::vector<float> data;
    const auto put = [&](const std::vector<float>& v) {
        const size_t at = data.size();
        data.insert(data.end(), v.begin(), v.end());
        data.resize(at + size_t(N), std::numeric_limits<float>::quiet_NaN());
    };
    for (const auto& [key, t] : traces) {
        const bool np = !t->np[0].empty();
        head["rois"].push_back({{"key", key}, {"np", np}});
        for (int c = 0; c < C; ++c) put(t->v[c]);
        if (np)
            for (int c = 0; c < C; ++c) put(t->np[c]);
    }
    return saveCache(f, head, data.data(), data.size() * sizeof(float));
}

bool loadTraces(const fs::path& f, const nlohmann::json& want, int C, int N, std::map<std::string, RoiTrace>& out) {
    nlohmann::json head;
    std::vector<char> data;
    out.clear();
    if (!loadCache(f, want, head, data) || head.value("channels", 0) != C || head.value("n", 0) != N || !head.contains("rois") ||
        !head["rois"].is_array())
        return false;
    size_t need = 0;
    for (const auto& e : head["rois"]) need += size_t(e.value("np", false) ? 2 : 1) * size_t(C) * size_t(N);
    if (data.size() != need * sizeof(float)) return false;
    const float* p = reinterpret_cast<const float*>(data.data());
    for (const auto& e : head["rois"]) {
        RoiTrace& t = out[e.value("key", std::string())];
        for (int c = 0; c < C; ++c, p += N) t.v[c].assign(p, p + N);
        if (e.value("np", false))
            for (int c = 0; c < C; ++c, p += N) t.np[c].assign(p, p + N);
    }
    return true;
}

}  // namespace neo2p::core::vproc
