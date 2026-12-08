// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#pragma once
#include "nd2.h"

namespace nd2_fixture {
using nlohmann::json;

// A file of `frames` frames W x H, `comp` 16-bit components, rows padded by `pad` bytes; pixel (frame k, comp c, y, x) =
// 1000 k + 100 c + 10 y + x; frame k's time 33.3 k + 5 ms. loops: the experiment's levels, outermost first.
static std::vector<uint8_t> make(int W, int H, int comp, int pad, int frames, const json& experiment, int compression = 2,
                                 bool calibrated = true, const std::vector<uint8_t>* rawExperiment = nullptr, int timesTable = 0, const std::string& scanText = "") {
    std::vector<nd2::Chunk> ch;
    const int wb = W * comp * 2 + pad;
    ch.push_back({"ImageAttributesLV!", nd2::encodeLv("SLxImageAttributes", json{{"uiWidth", W}, {"uiWidthBytes", wb}, {"uiHeight", H},
                                                                                 {"uiComp", comp}, {"uiBpcInMemory", 16}, {"uiBpcSignificant", 12},
                                                                                 {"uiSequenceCount", frames}, {"uiTileWidth", W}, {"uiTileHeight", H},
                                                                                 {"eCompression", compression}, {"dCompressionParam", -1.0},
                                                                                 {"ePixelType", 1}, {"uiVirtualComponents", comp}})});
    ch.push_back({"ImageCalibrationLV|0!", nd2::encodeLv("SLxCalibration", json{{"dCalibration", 0.75}, {"dAspect", 1.0}, {"bValid", calibrated},
                                                                                {"sObjective", "LWD 16x 0.80W DIC N2"}})});
    json planes = json::object();
    for (int c = 0; c < comp; ++c) planes["a" + std::to_string(c)] = json{{"uiCompCount", 1}, {"sDescription", c == 0 ? "GCaMP" : "DsRed2"}};
    json picture = {{"uiCount",comp},{"uiCompCount",comp},{"sPlaneNew",planes}};
    if (!scanText.empty()) picture["sSampleSetting"]["a0"]["sSpecSettings"] = scanText;
    ch.push_back({"ImageMetadataSeqLV|0!", nd2::encodeLv("SLxPictureMetadata", json{{"dTimeMSec",5.0},{"sPicturePlanes",picture}})});
    if (rawExperiment) ch.push_back({"ImageMetadataLV!", *rawExperiment});
    else if (!experiment.is_null()) ch.push_back({"ImageMetadataLV!", nd2::encodeLv("SLxExperiment", experiment)});
    if (timesTable) {  // the frames' times in one table, as NIS writes them (2: the last one another time)
        std::vector<uint8_t> t(size_t(frames) * 8);
        for (int k = 0; k < frames; ++k) {
            const double ms = 33.3 * k + 5 + (timesTable == 2 && k == frames - 1 ? 1 : 0);
            std::memcpy(t.data() + size_t(k) * 8, &ms, 8);
        }
        ch.push_back({"CustomData|AcqTimesCache!", t});
    }
    for (int k = 0; k < frames; ++k) {
        std::vector<uint8_t> d(8 + size_t(wb) * H, 0xEE);
        const double ms = 33.3 * k + 5;
        std::memcpy(d.data(), &ms, 8);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < comp; ++c) {
                    const uint16_t v = uint16_t(1000 * k + 100 * c + 10 * y + x);
                    std::memcpy(d.data() + 8 + size_t(y) * wb + (size_t(x) * comp + c) * 2, &v, 2);
                }
        ch.push_back({"ImageDataSeq|" + std::to_string(k) + "!", d});
    }
    return nd2::writeFile(ch);
}

static json loop(int type, json pars, json next = json()) {
    json e{{"eType", type}, {"uLoopPars", pars}, {"uiNextLevelCount", next.is_null() ? 0 : 1}};
    if (!next.is_null()) e["ppNextLevelEx"] = json{{"", json::array({next})}};
    return e;
}

} // namespace nd2_fixture
