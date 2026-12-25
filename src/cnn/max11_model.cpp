// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "cnn/max11.h"
#include "cnn/residual_model.h"
#include "finite_bits.h"
#include "run_path.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace neo2p::cnn::max11 {
namespace {

constexpr std::uint32_t packed[] = {
#include "neo2p_max11_weights.inc"
};

constexpr size_t tensorCount = 99;
constexpr size_t maxBytes = 64u << 20;  // far above the one layout accepted; refuses other files before reading them

// Fixed-length, little-endian records (tools/convert_max11_weights.py). Only the compiled architecture decides how
// many bytes are read. There is no graph or executable payload.
class Reader {
    std::vector<unsigned char> data;
    size_t at = 0;

    void read(void* dst, size_t n) {
        if (n > data.size() - at) throw std::runtime_error("truncated weights");
        std::memcpy(dst, data.data() + at, n);
        at += n;
    }
    template<class T> T value() {
        T v;
        read(&v, sizeof(v));
        return v;
    }

    Values tensor(const std::string& key, std::initializer_list<int> dims, bool half) {
        std::array<char, 64> expected{};
        std::copy(key.begin(), key.end(), expected.begin());
        if (value<decltype(expected)>() != expected) throw std::runtime_error("unexpected tensor key, expected " + key);
        std::array<uint32_t, 6> header{half ? 3u : 1u, uint32_t(dims.size())};
        std::copy(dims.begin(), dims.end(), header.begin() + 2);
        if (value<decltype(header)>() != header) throw std::runtime_error("wrong type or shape for " + key);
        size_t n = 1;
        for (int d : dims) n *= size_t(d);
        Values v(n);
        if (half) {
            std::vector<uint16_t> bits(n);
            read(bits.data(), n * sizeof(uint16_t));
            for (size_t i = 0; i < n; ++i) {
                const uint32_t u = uint32_t(bits[i]) << 16;
                std::memcpy(&v[i], &u, sizeof(u));
            }
        } else read(v.data(), n * sizeof(float));
        for (float x : v)
            if (!core::finiteBits(x)) throw std::runtime_error("nonfinite weight in " + key);
        return v;
    }

    Conv conv(const std::string& key, int out, int in, int k, bool bias) {
        Conv c;
        c.in = in, c.out = out, c.out8 = (out + 7) / 8 * 8, c.k = k;
        const auto w = tensor(key + ".weight", {out, in, k, k}, true);
        c.w.assign(size_t(k) * k * in * c.out8, 0.f);
        for (int o = 0; o < out; ++o)
            for (int i = 0; i < in; ++i)
                for (int t = 0; t < k * k; ++t)
                    c.w[(size_t(t) * in + i) * c.out8 + o] = w[(size_t(o) * in + i) * k * k + t];
        if (bias) {
            const auto b = tensor(key + ".bias", {out}, true);
            c.bias.assign(c.out8, 0.f);
            std::copy(b.begin(), b.end(), c.bias.begin());
        }
        return c;
    }
    Norm norm(const std::string& key, int ch) {
        Norm n;
        n.scale = tensor(key + ".weight", {ch}, false);
        n.bias = tensor(key + ".bias", {ch}, false);
        return n;
    }
    std::vector<Block> blocks(const std::string& key, int ch, std::initializer_list<int> dilations) {
        std::vector<Block> list;
        int i = 0;
        for (int d : dilations) {
            const auto base = key + "." + std::to_string(i++) + ".f.";
            Block b;
            b.dilation = d;
            b.first = conv(base + "0", ch, ch, 3, false);
            b.firstNorm = norm(base + "1", ch);
            b.second = conv(base + "3", ch, ch, 3, false);
            b.secondNorm = norm(base + "4", ch);
            list.push_back(std::move(b));
        }
        return list;
    }
    // [out][in] of a 1 x 1 convolution, as [in][out].
    Values dense(const std::string& key, int out, int in, Values& bias) {
        const auto w = tensor(key + ".weight", {out, in, 1, 1}, false);
        bias = tensor(key + ".bias", {out}, false);
        Values t(w.size());
        for (int o = 0; o < out; ++o)
            for (int i = 0; i < in; ++i) t[size_t(i) * out + o] = w[size_t(o) * in + i];
        return t;
    }

public:
    void load(const std::string& path, Model& m) {
        if (path.empty()) data = builtinWeights();
        else {
            const auto input = ioPath(std::filesystem::u8path(path));
            std::error_code ec;
            if (!std::filesystem::is_regular_file(input, ec)) throw std::runtime_error("cannot open weights: " + path);
            std::ifstream file(input, std::ios::binary | std::ios::ate);
            if (!file) throw std::runtime_error("cannot open weights: " + path);
            const auto size = file.tellg();
            if (size < std::streamoff(80) || size > std::streamoff(maxBytes))
                throw std::runtime_error("wrong weights size (expected a converted Max 1.1 .n2pm file)");
            data.resize(size_t(size));
            file.seekg(0);
            if (!file.read(reinterpret_cast<char*>(data.data()), size)) throw std::runtime_error("cannot read complete weights");
        }
        if (!isWeightsFile(data.data(), data.size())) throw std::runtime_error("invalid weights signature (not a Max 1.1 file)");
        at = 8;
        if (value<uint32_t>() != 1) throw std::runtime_error("unsupported weights version");
        if (value<uint32_t>() != tensorCount) throw std::runtime_error("wrong tensor count");
        m.fileSha256 = residual::sha256Hex(data.data(), data.size());
        const auto body = residual::sha256Raw(data.data(), data.size() - 32);
        if (!std::equal(body.begin(), body.end(), data.end() - 32)) throw std::runtime_error("weights SHA-256 mismatch");
        std::array<unsigned char, 32> source;
        read(source.data(), source.size());
        constexpr char digits[] = "0123456789abcdef";
        for (auto v : source) m.sourceSha256 += {digits[v >> 4], digits[v & 15]};
        constexpr int a = 48, b = 96, c = 160;
        m.stem = conv("stem.0", a, channels, 3, false);
        m.stemNorm = norm("stem.1", a);
        m.e1 = blocks("e1", a, {1, 1});
        m.down1 = conv("d1.0", b, a, 2, false);
        m.down1Norm = norm("d1.1", b);
        m.e2 = blocks("e2", b, {1, 2, 1});
        m.down2 = conv("d2.0", c, b, 2, false);
        m.down2Norm = norm("d2.1", c);
        m.e3 = blocks("e3", c, {1, 2, 3, 1});
        m.up2 = conv("u2", b, c, 1, true);
        m.f2 = blocks("f2", b, {1, 1});
        m.up1 = conv("u1", a, b, 1, true);
        m.f1 = blocks("f1", a, {1, 1});
        m.maps = conv("maps", 2, a, 1, true);
        m.feat = conv("feat", 16, a, 1, true);
        m.control0 = dense("ctrl.0", 128, a + b, m.control0Bias);
        m.control1 = dense("ctrl.2", 234, 128, m.control1Bias);
        if (at != data.size() - 32) throw std::runtime_error("invalid weights layout");
    }
};

}  // namespace

std::vector<unsigned char> builtinWeights() {
    std::vector<unsigned char> bytes(sizeof(packed));
    std::memcpy(bytes.data(), packed, sizeof(packed));
    return bytes;
}

bool isWeightsFile(const unsigned char* data, size_t size) {
    return size >= 80 && std::memcmp(data, "N2PM11\0\0", 8) == 0;
}

std::shared_ptr<const Model> load(const std::string& path) {
    auto model = std::make_shared<Model>();
    Reader{}.load(path, *model);
    return model;
}

uint16_t toHalf(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u, mag = u & 0x7fffffffu;
    if (mag >= 0x7f800000u) return uint16_t(sign | 0x7c00u | (mag > 0x7f800000u ? 0x200u : 0));
    if (mag >= 0x47800000u) return uint16_t(sign | 0x7c00u);  // 65536 and above: beyond the rounding of the largest
    const int e = int(mag >> 23) - 127;
    if (e < -25) return uint16_t(sign);
    uint32_t m = (mag & 0x7fffffu) | 0x800000u;  // 24 bits, the value m * 2^(e - 23)
    // Kept bits: ten below the leading one for a normal number, fewer below 2^-14.
    const int shift = e >= -14 ? 13 : 13 + (-14 - e);
    uint32_t q = m >> shift;
    const uint32_t rest = m & ((1u << shift) - 1), halfway = 1u << (shift - 1);
    if (rest > halfway || (rest == halfway && (q & 1))) ++q;
    // Normal: q has 11 bits (or 12 after a carry) and its leading one is the exponent's unit, so adding does both.
    const uint32_t bits = e >= -14 ? (uint32_t(e + 15 - 1) << 10) + q : q;
    return uint16_t(sign | (bits >= 0x7c00u ? 0x7c00u : bits));
}

float fromHalf(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16, e = (h >> 10) & 31, m = h & 0x3ffu;
    uint32_t u;
    if (e == 31) u = sign | 0x7f800000u | (m << 13);
    else if (e) u = sign | ((e + 112) << 23) | (m << 13);
    else if (!m) u = sign;
    else {
        int k = 0;
        uint32_t f = m;
        while (!(f & 0x400u)) f <<= 1, ++k;
        u = sign | (uint32_t(113 - k) << 23) | ((f & 0x3ffu) << 13);
    }
    float x;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

}  // namespace neo2p::cnn::max11
