// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
#pragma once

#include "recording_process.h"
#include "per_thread.h"
#include <chrono>
#include <future>
#include <condition_variable>

namespace neo2p::core::vproc::batch {
constexpr size_t budget = size_t(128) << 20;

enum class Allocation { none, slot, read, average, render, jpeg, result };
struct TestOptions {
    int limit = 0, stop = -1, failPrepare = -1, failCommit = -1, fallback = -1, width = 1;
    bool reverse = false, stopped = false;
    Allocation failAt = Allocation::none;
    int failUnit = -1;
    std::atomic<bool> injected{false};
    std::function<void()> beforePublish, afterStackRead;
    size_t reserved = 0;
    std::atomic<int64_t> read{0}, process{0}, render{0}, jpeg{0}, write{0};
};

inline void allocation(TestOptions* test, Allocation stage, int unit) {
    if (test && test->failAt == stage && unit == test->failUnit && !test->injected.exchange(true))
        throw std::bad_alloc();
}

inline TestOptions*& testOptions() {
    using Pointer = TestOptions*;
    NEO2P_THREAD_LOCAL(Pointer, current);
    return current;
}

class Timer {
    using Clock = std::chrono::steady_clock;
    std::atomic<int64_t>* value;
    Clock::time_point start;
public:
    explicit Timer(std::atomic<int64_t>* value) : value(value) { if (value) start = Clock::now(); }
    ~Timer() { if (value) *value += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count(); }
};

// Saturation at budget + 1 keeps an oversize logical unit on the serial path.
inline size_t product(size_t n, size_t bytes) {
    return bytes && n > budget / bytes ? budget + 1 : n * bytes;
}
inline size_t frameBytes(int w, int h, int channels, size_t gaps) {
    const size_t rows = product(h, channels);
    return product(rows, product(w, 2)) + product(rows, product((size_t(w) + 63) / 64, 8))
        + product(gaps, 8) + PageAllocator<int16_t>::kAlign + sizeof(Frame);
}
inline size_t correctionBytes(const Recording& r, const MotionTable* motion) {
    if (!motion) return 0;
    size_t blocks = 0;
    for (const auto& lane : motion->planes)
        blocks = std::max(blocks, product(std::max(0,lane.bx), std::max(0,lane.by)));
    // Shift interpolation, X/Y lookup tables, row coordinates, cubic taps and channel selection.
    return product(blocks, 16) + product(size_t(r.W) + r.H, 128) + product(motion->planes.size(), 2*sizeof(void*));
}
inline size_t readerBytes(const Recording& r) {
    if (!r.canReadPlanes()) return 0;
    const size_t bytes = product(product(r.W, r.H), sizeof(uint16_t));
    const size_t header = r.planeVerificationHeaderBytes();
    return sizeof(PlaneReader) + bytes + (header ? product(r.channelFiles() ? std::min(r.adCh, 4) : 1,
        bytes + std::min(header, budget + 1)) : 0);
}
// Reserve before admitting a slot. Charge any allocator capacity above the
// requested size in addition to the phase-by-phase working-set estimate.
template<class V> size_t reserve(V& v, size_t n) {
    v.reserve(n);
    return product(v.capacity() - n, sizeof(typename V::value_type));
}
inline size_t reserveFrame(Frame& f, const Recording& r, int c) {
    return reserve(f.pixels, size_t(r.W)*r.H*c) + reserve(f.invalid, ((size_t(r.W)+63)/64)*r.H*c)
        + reserve(f.gaps, r.gapMask.size());
}
struct Slot {
    motion::ThreadPool one{1};
    std::unique_ptr<PlaneReader> reader;
};

// The writer can retire ready frames while the pool renders later ones.
// Destroying the producer future joins the pool driver on every exit path.
template<class Work, class Consume>
bool writeWhilePreparing(motion::ThreadPool& pool, int count, const Work& work, const Consume& consume) {
    std::mutex mutex;
    std::condition_variable changed;
    std::vector<uint8_t> ready(count);
    bool finished = false;
    auto producer = std::async(std::launch::async, [&] {
        try {
            pool.run(count, [&](int j) {
                work(j);
                { std::lock_guard<std::mutex> guard(mutex); ready[j] = 1; }
                changed.notify_one();
            });
        } catch (...) {
            { std::lock_guard<std::mutex> guard(mutex); finished = true; }
            changed.notify_one();
            throw;
        }
    });
    for (int j = 0; j < count; ++j) {
        {
            std::unique_lock<std::mutex> lock(mutex);
            changed.wait(lock, [&] { return ready[j] || finished; });
            if (!ready[j]) break;
        }
        if (!consume(j)) return false;
    }
    producer.get();
    return true;
}

// Only commit advances next. On allocation failure release all speculative
// data before regenerating the first unpublished unit with the caller's pool.
template<class S, class Reserve, class Prepare, class Commit>
void run(const Recording& r, int count, size_t bytes, motion::ThreadPool& pool,
         const std::atomic<bool>& cancel, const Reserve& reserveSlot, const Prepare& prepare, const Commit& commit, bool readInput = true, bool overlap = false) {
    int next = 0, admitted = 0;
    bytes += (readInput ? readerBytes(r) : 0) + sizeof(S);
    auto* test = testOptions();
    int width = int(std::min<size_t>(std::min(count, pool.size()), budget / bytes));
    if (test && test->limit) width = std::min(width, test->limit);
    auto started = [&](int pos) {
        if (test && readInput && test->stop == pos) test->stopped = true;
        return !cancel && (!test || !readInput || !test->stopped);
    };
    if (count > 2 && width >= 2 && (size_t(r.W) * r.H >= 4096 || (test && test->limit > 1))) {
        try {
            std::vector<std::unique_ptr<S>> slots;
            slots.reserve(width);
            size_t spent = slots.capacity() * sizeof(slots.front());
            for (int j = 0; j < width && bytes <= budget - spent; ++j) {
                allocation(test, Allocation::slot, j);
                auto slot = std::make_unique<S>();
                size_t extra = reserveSlot(*slot);
                if (readInput && r.canReadPlanes()) {
                    slot->reader = std::make_unique<PlaneReader>();
                    const size_t px = size_t(r.W)*r.H, header = r.planeVerificationHeaderBytes();
                    extra += reserve(slot->reader->buf, px);
                    if (header) {
                        const int handles = r.channelFiles() ? std::min(r.adCh, 4) : 1;
                        for (int c = 0; c < handles; ++c)
                            extra += reserve(slot->reader->own[c].buf, header + px*sizeof(uint16_t));
                    }
                }
                if (extra > budget - spent - bytes) break;
                spent += bytes + extra;
                slots.push_back(std::move(slot));
            }
            width = int(slots.size());
            if (width < 2) throw std::bad_alloc();
            if (test) { test->width = width; test->reserved = spent; }
            while (next < count && started(next)) {
                const int first = next;
                while (admitted < count && admitted - first < width && started(admitted)) ++admitted;
                auto work = [&](int j) {
                    if (test && readInput && first + j == test->failPrepare) throw std::bad_alloc();
                    S& s = *slots[j];
                    allocation(test, Allocation::read, first + j);
                    prepare(s, first + j, s.one);
                };
                auto consume = [&](int j) {
                    if (test && readInput && next == test->failCommit) throw std::bad_alloc();
                    if (!commit(*slots[j], next)) return false;
                    ++next;
                    return true;
                };
                const int count = admitted - first;
                if (overlap && count >= 2 && !(test && test->reverse)) {
                    if (!writeWhilePreparing(pool, count, work, consume)) return;
                } else {
                    if (test && test->reverse) for (int j = count; j--;) work(j);
                    else pool.run(count, work);
                    for (int j = 0; j < count; ++j) if (!consume(j)) return;
                }
            }
            return;
        } catch (const std::bad_alloc&) { if (test) test->fallback = next; }
    }
    S serial;
    while (next < count && (next < admitted || started(next))) {
        prepare(serial, next, pool);
        if (!commit(serial, next)) break;
        ++next;
    }
}
}  // namespace neo2p::core::vproc::batch
