// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE).
#pragma once

#include "scan_recording.h"
#include "view_process.h"
#include <memory>

namespace neo2p::core::vproc {

// Immutable once published by the viewer. One static calibration per signal lane,
// in the raw coordinates, before registration. A time series uses the CLI's
// calibration identity and coefficients. A Z stack fits across its saved steps.
class ViewScan {
public:
    static bool hasMetadata(const Recording& r);
    static std::shared_ptr<ViewScan> estimate(const Recording& r, const scan::GeometryOverride& manual,
                                               int frames, const std::atomic<bool>& cancel, std::string& err,
                                               scan::PhaseKernel kernel=scan::PhaseKernel::Short,int begin=0,int previewZ=-1);
    static std::shared_ptr<ViewScan> load(const Recording& r, const std::filesystem::path& file, std::string& err);
    bool save(const std::filesystem::path& file, std::string& err) const;
    const std::string& id() const { return id_; }
    const nlohmann::json& manifest() const { return manifest_; }
    const scan::GeometryOverride& manual() const { return manual_; }
    scan::PhaseKernel kernel() const { return kernel_; }
    bool applied() const { return applied_; }

    // AD-zero-subtracted float signal, including scan correction, then motion,
    // then day alignment. Optionally subtract the raw per-pixel minimum before
    // transforming coordinates (as in the viewer's legacy display path).
    bool read(const Recording& r, int t, int z, int s, int c, std::vector<float>& v,
              const MotionTable* motion = nullptr, const AlignTable* align = nullptr,
              const uint16_t* pixelMin = nullptr,std::vector<uint64_t>* invalid=nullptr,motion::ThreadPool* pool=nullptr,const Frame* sourceForTest=nullptr) const;
    bool frame(const Recording& r, int t, int z, int s, Frame& f,
               const MotionTable* motion = nullptr, const AlignTable* align = nullptr,
               const std::vector<std::vector<uint16_t>>* pixelMin = nullptr,
               bool keepZero = true,motion::ThreadPool* pool=nullptr) const;
    bool projectionFrame(const Recording& r, int s, const std::vector<float>& projection, int mode,
                         Frame& f, const AlignTable* align = nullptr) const;
    // CLI-compatible float reference/registration for a time series. Z stacks
    // have a separate sequential Z registration path in the viewer.
    bool measure(const Recording& r, int s, const MotionOptions& o,
                 const std::vector<std::vector<int>>& lanes, motion::ThreadPool& pool,
                 std::vector<PlaneMotion>& out, const std::atomic<bool>& cancel, std::string& err,
                 std::atomic<int>* done=nullptr) const;
private:
    bool finish(const Recording& r, const nlohmann::json& root, std::string& err);
    std::string id_;
    scan::GeometryOverride manual_;
    scan::PhaseKernel kernel_=scan::PhaseKernel::Short;
    scan::ScanGeometry geometry_;
    int firstOrdinal_ = 0;
    bool applied_ = false;
    nlohmann::json manifest_;
    std::vector<std::unique_ptr<scan::ScanCorrection>> corrections_;
};

// Alignment of a projection, after its float accumulation. The legacy Frame
// path deliberately rejects scan-fingerprinted transforms.
bool applyViewAlign(const AlignTable& table, int s, const Frame& in, Frame& out, motion::ThreadPool& pool, int16_t zero = 0);
// As with CLI alignment reuse, check the reference's current calibration when
// it can be read; an offline reference may still use its frozen transform.
bool viewAlignmentReferenceMatches(const AlignTable& table, std::string& err);

} // namespace neo2p::core::vproc
