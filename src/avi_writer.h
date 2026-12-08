// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// A Motion-JPEG AVI (the viewer's movie of every path, ): RGB frames encoded as JPEG by the Windows
// Imaging Component, in OpenDML (AVI 2.0) form so that the file is not held to 1 GB: past ~1 GB the frames go on in
// 'RIFF AVIX' parts, each with its own 'ix00' index under the header's 'indx'; the first part also has the old 'idx1'
// for readers that know only that. Read by VLC, Windows' players, ffmpeg and ImageJ (File > Import > AVI).
#pragma once

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>


namespace neo2p::core {

class MjpegAviWriter {
public:
    ~MjpegAviWriter();
    // quality: the JPEG's, 1 .. 100. fps: frames per second when played.
    bool open(const std::filesystem::path& path, int width, int height, double fps, int quality, std::string& err);
    // width x height pixels, R8G8B8A8 (0xAABBGGRR little-endian, as live_view's).
    bool add(const uint32_t* rgba, std::string& err);
    static bool encode(const uint32_t* rgba, int width, int height, int quality, std::vector<uint8_t>& jpeg, std::string& err,
                       size_t byteLimit = UINT32_MAX);
    bool addEncoded(const std::vector<uint8_t>& jpeg, std::string& err);
    // Writes the indexes and the counts. A file with no frame is removed.
    bool close(std::string& err);
    uint64_t frames() const { return total_; }

private:
    friend struct AviWriterTest;
    uint64_t partBytes_ = 1000000000;
    struct Index {
        uint64_t offset;  // the chunk's data, from the part's movi list
        uint32_t size;
    };
    bool startPart(std::string& err);
    bool endPart(std::string& err);
    bool put(const void* p, size_t n);
    bool put32(uint32_t v) { return put(&v, 4); }
    bool putAt(uint64_t at, const void* p, size_t n);
    uint64_t tell() const;

    std::filesystem::path path_;
    FILE* f_ = nullptr;
    int width_ = 0, height_ = 0, quality_ = 90;
    double fps_ = 10;
    uint64_t total_ = 0, firstPartFrames_ = 0;
    uint32_t maxChunk_ = 0;
    // The part being written: its RIFF and movi list (their size fields), its frames' index.
    uint64_t riffAt_ = 0, moviAt_ = 0;
    int part_ = -1;
    std::vector<Index> index_;
    std::vector<uint8_t> idx1_;  // the first part's old index
    struct Super {
        uint64_t offset;
        uint32_t size, duration;
    };
    std::vector<Super> super_;
    // Fields filled in at close.
    uint64_t avihAt_ = 0, strhAt_ = 0, indxAt_ = 0, dmlhAt_ = 0;
};

}  // namespace neo2p::core
