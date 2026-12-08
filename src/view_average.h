// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

#include "frame.h"

namespace neo2p::core::vproc {
// The sum of a window of frames, a frame added (sign 1) or taken off (-1); pixels a frame marks invalid are left out
// of the sum and counted in invalidCount, so a pixel's mean is over count - invalidCount of them. The mask is read a
// 64-bit word at a time: a word with no invalid pixel (nearly all of them) is a plain sum of 64 pixels. sum is int32:
// at most 65535 frames in the window.
struct AvgAcc {
    int from = 0, to = -1, count = 0;
    std::vector<int32_t> sum;
    std::vector<uint16_t> invalidCount;
    size_t invalidTotal = 0;  // invalidCount summed: 0 = every pixel has all `count` frames

    void reset(size_t pixels) {
        sum.assign(pixels, 0);
        invalidCount.assign(pixels, 0);
        invalidTotal = 0;
        count = 0;
    }
    void accumulate(const Frame& frame, int sign) {
        const size_t W = size_t(frame.width), H = size_t(frame.height), px = W * H, rw = frame.invalidRowWords();
        for (int c = 0; c < frame.channels; ++c) {
            const int16_t* p = frame.channel(c);
            int32_t* s = sum.data() + size_t(c) * px;
            const uint64_t* inv = frame.invalidPlane(c);  // null: no mask
            if (!inv) {
                for (size_t i = 0; i < px; ++i) s[i] += sign * p[i];
                continue;
            }
            uint16_t* ic = invalidCount.data() + size_t(c) * px;
            for (size_t y = 0; y < H; ++y) {
                const int16_t* pr = p + y * W;
                int32_t* sr = s + y * W;
                uint16_t* icr = ic + y * W;
                const uint64_t* invr = inv + y * rw;
                for (size_t x0 = 0; x0 < W; x0 += 64) {
                    const size_t x1 = std::min(W, x0 + 64);
                    const uint64_t m = invr[x0 >> 6];
                    if (!m) {
                        for (size_t x = x0; x < x1; ++x) sr[x] += sign * pr[x];
                        continue;
                    }
                    for (size_t x = x0; x < x1; ++x) {
                        if ((m >> (x - x0)) & 1) {
                            icr[x] = uint16_t(icr[x] + sign);
                            invalidTotal += size_t(sign);
                        } else {
                            sr[x] += sign * pr[x];
                        }
                    }
                }
            }
        }
        count += sign;
    }
    void write(Frame& out) const {
        const size_t px = size_t(out.width) * out.height;
        if (sum.empty()) {
            out.pixels.clear();
            out.invalid.clear();
            return;
        }
        if (count <= 0) {
            out.pixels.assign(sum.size(), 0);
            out.initInvalid(true);
            return;
        }
        out.pixels.resize(sum.size());
        out.invalid.clear();
        // (sum + n / 2) / n as integer division (truncated toward zero): matches double quotient
        // truncation for n <= 65535 under strict IEEE-754 division and for n <= 16 even under
        // /fp:fast reciprocal multiplication (Display / Movie Average sliders cap at 16).
        if (!invalidTotal) {
            const int n = count, h = n / 2;
            const double dn = double(n);
            for (size_t i = 0; i < sum.size(); ++i) out.pixels[i] = int16_t(int32_t(double(sum[i] + h) / dn));
            return;
        }
        bool none = false;
        for (size_t i = 0; i < sum.size(); ++i) {
            const int n = count - int(invalidCount[i]);
            none |= n == 0;
            out.pixels[i] = int16_t(int32_t(double(sum[i] + n / 2) / double(n ? n : 1)));
        }
        if (!none) return;
        out.initInvalid();
        for (size_t i = 0; i < sum.size(); ++i)
            if (int(invalidCount[i]) == count) out.pixels[i] = 0, out.markInvalid(i % px, int(i / px));
    }
};
}
