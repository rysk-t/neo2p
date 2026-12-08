// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE).
#pragma once
#include "recording.h"
#include "scan_correct.h"

namespace neo2p::core::vproc {
scan::ScanGeometry scanGeometry(const Recording& r,bool uniform,int firstOrdinal,
                               nlohmann::json& metadata,double& nsPerUnit,const scan::GeometryOverride& manual={});
nlohmann::json scanEstimateJson(const scan::ScanEstimate& e,double nsPerUnit);
bool scanTauEvidenceAgrees(const nlohmann::json& estimate);
scan::PhaseKernel scanKernelFromJson(const nlohmann::json& root);
bool hasScanMetadata(const Recording& r);
nlohmann::json scanProposalJson(const scan::GeometryProposal& p);
// Lightweight image inspection, independent of whether scan correction is
// enabled. The signed shift is the relative odd/even row displacement in
// pixels; fill is an image-derived suggestion, not instrument metadata.
nlohmann::json inspectScanDirection(const Recording& r,const std::atomic<bool>* cancel=nullptr);
scan::GeometryOverride suggestedScanOverride(const nlohmann::json& evidence);
std::string scanDirectionSummary(const nlohmann::json& evidence);
scan::GeometryProposal proposeScan(const Recording& r,const scan::ScanGeometry& g,int frames,int z,int sig,int firstOrdinal,
                                 const scan::Diagnostics* means=nullptr,const std::atomic<bool>* cancel=nullptr,int begin=0);
// Resolve auto only on explicit request. A failed proposal returns an empty
// override; metadata records the reason and no coefficients are applied.
scan::GeometryOverride resolveScanOverride(const Recording& r,const scan::GeometryOverride& manual,int frames,int firstOrdinal,
                                        nlohmann::json& proposal,const std::atomic<bool>* cancel=nullptr);
}
