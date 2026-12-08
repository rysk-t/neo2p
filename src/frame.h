// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// One assembled image (all channels) plus everything the storage engine needs to file it.
// Frames come from a FramePool (a preallocated ring) so the acquisition thread never allocates.
#pragma once

#include <malloc.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

namespace neo2p::core {

// Stage position attached to a frame (from the acquisition software).
struct FrameStage {
    bool valid = false;
    double raw[3] = {0, 0, 0};  // um, controller frame
    bool hasDz = false;
    double dz = 0;              // um below the surface
};

// Page-aligned (4 KB) storage for frame pixels: the storage engine writes them to disk with
// unbuffered I/O, which needs sector-aligned buffers.
template <class T>
struct PageAllocator {
    using value_type = T;
    static constexpr size_t kAlign = 4096;
    PageAllocator() = default;
    template <class U>
    PageAllocator(const PageAllocator<U>&) {}
    T* allocate(size_t n) {
        void* p = _aligned_malloc(n * sizeof(T), kAlign);
        if (!p) throw std::bad_alloc();
        return static_cast<T*>(p);
    }
    void deallocate(T* p, size_t) { _aligned_free(p); }
    template <class U>
    bool operator==(const PageAllocator<U>&) const { return true; }
    template <class U>
    bool operator!=(const PageAllocator<U>&) const { return false; }
};

struct Frame {
    int width = 0, height = 0, channels = 0;
    std::vector<int16_t, PageAllocator<int16_t>> pixels;  // channel-major: [ch][y][x], page-aligned
    // Pixels that got no value in their line and were interpolated from their neighbours (one bit
    // per pixel, row-major; the same for every channel). A live view can show only the measured ones.
    std::vector<uint64_t> gaps;

    // Missing measurement support, one bit per pixel, word-aligned per row and channel.
    std::vector<uint64_t> invalid;
    size_t invalidRowWords() const { return (size_t(width) + 63) >> 6; }
    bool hasInvalid() const { return !invalid.empty(); }
    const uint64_t* invalidPlane(int c) const { return hasInvalid() ? invalid.data() + size_t(c) * height * invalidRowWords() : nullptr; }
    uint64_t* invalidPlane(int c) { return hasInvalid() ? invalid.data() + size_t(c) * height * invalidRowWords() : nullptr; }
    bool isInvalid(int x, int y, int c = 0) const {
        return hasInvalid() && ((invalidPlane(c)[size_t(y) * invalidRowWords() + (x >> 6)] >> (x & 63)) & 1);
    }
    bool isValid(int x, int y, int c = 0) const { return !isInvalid(x, y, c); }
    bool isValidIdx(size_t i, int c = 0) const { return !hasInvalid() || isValid(int(i % width), int(i / width), c); }
    void initInvalid(bool all = false) {
        const size_t rw = invalidRowWords(), rows = size_t(height) * channels;
        invalid.assign(rows * rw, all ? ~uint64_t(0) : 0);
        if (all && (width & 63))
            for (size_t y = 1; y <= rows; ++y) invalid[y * rw - 1] = (uint64_t(1) << (width & 63)) - 1;
    }
    void compactInvalid() {
        if (std::none_of(invalid.begin(), invalid.end(), [](uint64_t w) { return w != 0; })) invalid.clear();
    }
    void markInvalid(size_t i, int c) { invalidPlane(c)[(i / width) * invalidRowWords() + (i % width) / 64] |= uint64_t(1) << (i % width % 64); }

    uint64_t index = 0;      // output frame number since the engine started (also counts unsaved frames)
    uint64_t volume = 0;     // volume number since the engine started
    int volumePlane = 0;     // plane within the volume, = beam * paths + path (ScanConfig)
    int path = 0;            // remote-focus path (switched frame by frame)
    int beam = 0;            // time-multiplexed beam (imaged together with the other beams)
    double planeOffsetUm = 0;  // that plane's focus relative to the stage focus (+ = deeper)
    int64_t qpcStart = 0;    // QPC tick of the frame's first sample (first averaged frame); the same
                             // for all beams of one scanned frame
    int64_t qpcEnd = 0;      // QPC tick after its last active line
    int stackStep = -1;      // tag given to ScanEngine::record (Z-stack step), -1 outside a stack
    int stepVolume = -1;     // volume number within that recording, -1 if not recorded
    FrameStage stage;        // stage pose when the frame's first sample was taken
    double phaseNs = 0;      // the bidirectional phase the frame was assembled with (ScanEngine::setPhaseNs)

    void resetMeta() {
        invalid.clear();
        index = volume = 0;
        volumePlane = path = beam = 0;
        planeOffsetUm = 0;
        phaseNs = 0;
        qpcStart = qpcEnd = 0;
        stackStep = stepVolume = -1;
        stage = FrameStage{};
    }
    bool isGap(int x, int y) const {
        const size_t i = size_t(y) * size_t(width) + size_t(x);
        return !gaps.empty() && (gaps[i >> 6] >> (i & 63)) & 1;
    }
    int16_t* channel(int c) { return pixels.data() + size_t(c) * size_t(width) * size_t(height); }
    const int16_t* channel(int c) const { return pixels.data() + size_t(c) * size_t(width) * size_t(height); }
    size_t bytesPerChannel() const { return size_t(width) * size_t(height) * sizeof(int16_t); }
};

using FramePtr = std::shared_ptr<Frame>;

// Ring of preallocated frames, so the acquisition thread never allocates (or page-faults) on the
// way to the disk. All frames are allocated and touched when the pool is made; a frame is free
// again once only the pool holds it (the storage ring and the preview keep copies while they need
// it). get() returns null when every frame is in use, i.e. the disk has fallen behind by the whole
// ring: the caller drops that frame and counts it.
// get() is for one thread (the acquisition thread); copies may be released on any thread.
class FramePool {
public:
    FramePool(int w, int h, int channels, size_t capacity) {
        frames_.reserve(capacity);
        for (size_t i = 0; i < capacity; ++i) {
            auto f = std::make_shared<Frame>();
            f->width = w;
            f->height = h;
            f->channels = channels;
            f->pixels.resize(size_t(w) * h * channels);
            f->gaps.assign((size_t(w) * h + 63) / 64, 0);
            std::memset(f->pixels.data(), 0, f->pixels.size() * sizeof(int16_t));  // commit the pages now
            frames_.push_back(std::move(f));
        }
    }

    FramePtr get() {
        const size_t n = frames_.size();
        for (size_t i = 0; i < n; ++i) {
            const size_t k = (next_ + i) % n;  // oldest first: frames come back roughly in order
            if (frames_[k].use_count() != 1) continue;
            std::atomic_thread_fence(std::memory_order_acquire);  // the last user's reads are done
            next_ = k + 1;
            frames_[k]->resetMeta();
            return frames_[k];
        }
        return nullptr;
    }
    size_t capacity() const { return frames_.size(); }

private:
    std::vector<FramePtr> frames_;
    size_t next_ = 0;
};

}  // namespace neo2p::core
