// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "cnn/residual_model.h"
#include "cnn/max11.h"
#include "cnn/residual_scalar.h"
#include "finite_bits.h"
#include "run_path.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <stdexcept>
#if defined(_WIN32)
#include <wincrypt.h>
#elif defined(__APPLE__)
#include <CommonCrypto/CommonDigest.h>
#endif

namespace neo2p::cnn::residual {
namespace {

using Digest = std::array<unsigned char, 32>;

Digest sha256(const unsigned char* data, size_t size) {
    Digest digest{};
#ifdef _WIN32
    HCRYPTPROV provider = 0;
    HCRYPTHASH hash = 0;
    DWORD length = DWORD(digest.size());
    const bool ok = CryptAcquireContextW(&provider, nullptr, nullptr, PROV_RSA_AES, CRYPT_VERIFYCONTEXT)
        && CryptCreateHash(provider, CALG_SHA_256, 0, 0, &hash)
        && CryptHashData(hash, data, DWORD(size), 0)
        && CryptGetHashParam(hash, HP_HASHVAL, digest.data(), &length, 0);
    if (hash) CryptDestroyHash(hash);
    if (provider) CryptReleaseContext(provider, 0);
    if (!ok || length != digest.size()) throw std::runtime_error("cannot compute SHA-256");
#elif defined(__APPLE__)
    CC_SHA256(data, CC_LONG(size), digest.data());
#else
#error A system SHA-256 implementation is needed on this platform.
#endif
    return digest;
}

std::string hex(const Digest& digest) {
    constexpr char digits[] = "0123456789abcdef";
    std::string s;
    for (auto v : digest) {
        s.push_back(digits[v >> 4]);
        s.push_back(digits[v & 15]);
    }
    return s;
}

// Fixed-length, little-endian records. Only the compiled architecture decides
// how many bytes to read or allocate. There is no graph or executable payload.
class Reader {
    static constexpr size_t tensors = 150;
    static constexpr size_t bytes = 48 + tensors * 88 + 2825044 + 32;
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

    template<class T> std::vector<T> tensor(const std::string& key, std::initializer_list<int> dims) {
        std::array<char, 64> expected{};
        std::copy(key.begin(), key.end(), expected.begin());
        if (value<decltype(expected)>() != expected)
            throw std::runtime_error("unexpected tensor key, expected " + key);
        std::array<uint32_t, 6> header{sizeof(T) == 4 ? 1u : 2u, uint32_t(dims.size())};
        std::copy(dims.begin(), dims.end(), header.begin() + 2);
        if (value<decltype(header)>() != header)
            throw std::runtime_error("wrong type or shape for " + key);
        size_t n = 1;
        for (int d : dims) n *= d;
        std::vector<T> v(n);
        read(v.data(), n * sizeof(T));
        if constexpr (sizeof(T) == 4) {
            for (float x : v)
                if (!core::finiteBits(x) || !core::finiteBits(bf16(x)))
                    throw std::runtime_error("nonfinite weight in " + key);
        }
        return v;
    }

    Layer layer(const std::string& key, int in, int out, int k = 3, bool norm = true) {
        Layer layer;
        const auto w = tensor<float>(key + (norm ? ".0.weight" : ".weight"), {out, in, k, k});
        layer.weights.resize(w.size());
        for (int o = 0; o < out; ++o)
            for (int c = 0; c < in; ++c)
                for (int i = 0; i < k * k; ++i)
                    layer.weights[((c / 32 * k * k + i) * 32 + c % 32) * out + o] = bf16(w[(o * in + c) * k * k + i]);
        if (!norm) {
            layer.bias = tensor<float>(key + ".bias", {out});
            for (float& v : layer.bias) v = bf16(v);
            return layer;
        }
        layer.scale = tensor<float>(key + ".1.weight", {out});
        layer.bias = tensor<float>(key + ".1.bias", {out});
        layer.mean = tensor<float>(key + ".1.running_mean", {out});
        const auto var = tensor<float>(key + ".1.running_var", {out});
        layer.invStd.resize(out);
        if (tensor<int64_t>(key + ".1.num_batches_tracked", {})[0] < 0)
            throw std::runtime_error("invalid batch counter in " + key);
        for (int i = 0; i < out; ++i) {
            if (var[i] < 0) throw std::runtime_error("negative variance in " + key);
            layer.invStd[i] = inverseRoot(var[i] + 1.e-5f);
            if (!core::finiteBits(layer.scale[i] * layer.invStd[i]))
                throw std::runtime_error("invalid normalization in " + key);
        }
        return layer;
    }

    void geometry(Model& m) {
        const auto off = tensor<int64_t>("off", {patch, patch, 2});
        const auto pos = tensor<float>("pos", {1, 8, patch, patch});
        m.position.resize(pos.size());
        for (int i = 0; i < patch * patch; ++i) {
            const int dy = i / patch - patch / 2, dx = i % patch - patch / 2;
            if (off[2 * i] != dy || off[2 * i + 1] != dx)
                throw std::runtime_error("invalid mask patch offsets");
            const float x = dx / 3.5f, y = dy / 3.5f, r = std::sqrt(x * x + y * y);
            const float values[] = {x, y, r, x * x, y * y, x * y, std::exp(-r * r), 1};
            for (int j = 0; j < 8; ++j) {
                const float p = pos[j * patch * patch + i];
                if (std::abs(p - values[j]) > 1.e-8f + 1.e-5f * std::abs(values[j]))
                    throw std::runtime_error("invalid mask position planes");
                m.position[8 * i + j] = bf16(p);
            }
        }
    }

public:
    // An empty path is the built-in model, which passes the same checks.
    void load(const std::string& path, Model& m, CnnModel which = CnnModel::Max10) {
        if (path.empty()) data = builtinWeights(which);
        else readFile(path);
        if (data.size() != bytes) throw std::runtime_error("wrong weights size");
        parse(m);
    }

private:
    void readFile(const std::string& path) {
        const auto input = ioPath(std::filesystem::u8path(path));
        std::error_code ec;
        if (!std::filesystem::is_regular_file(input, ec)) throw std::runtime_error("cannot open weights: " + path);
        std::ifstream file(input, std::ios::binary | std::ios::ate);
        if (!file) throw std::runtime_error("cannot open weights: " + path);
        if (file.tellg() != std::streamoff(bytes))
            throw std::runtime_error("wrong weights size (expected a converted .n2pm file)");
        data.resize(bytes);
        file.seekg(0);
        if (!file.read(reinterpret_cast<char*>(data.data()), bytes) || file.peek() != EOF)
            throw std::runtime_error("cannot read complete weights");
    }

    void parse(Model& m) {
        if (std::memcmp(data.data(), "N2PMAX\0\0", 8) != 0) throw std::runtime_error("invalid weights signature");
        at = 8;
        if (value<uint32_t>() != 1) throw std::runtime_error("unsupported weights version");
        if (value<uint32_t>() != tensors) throw std::runtime_error("wrong tensor count");
        const auto check = sha256(data.data(), bytes - 32);
        if (!std::equal(check.begin(), check.end(), data.end() - 32))
            throw std::runtime_error("weights SHA-256 mismatch");
        m.sourceSha256 = hex(value<Digest>());
        m.fileSha256 = hex(sha256(data.data(), bytes));
        geometry(m);
        m.stem = layer("encoder.stem", 32, 64, 4);
        for (int i = 0; i < 16; ++i)
            m.blocks[i] = layer("encoder.blocks." + std::to_string(i / 2) + ".body." + std::to_string(i % 2), 64, 64);
        m.maps = layer("maps.0", 64, 48);
        m.heat = layer("maps.1", 48, 5, 1, false);
        m.compress = layer("compress", 64, 24, 1);
        m.mask[0] = layer("mask.0", 32, 32);
        for (int i = 0; i < 4; ++i)
            m.mask[1 + i] = layer("mask." + std::to_string(1 + i / 2) + ".body." + std::to_string(i % 2), 32, 32);
        m.shuffle = layer("mask.3", 32, 4, 1, false);
        if (at != bytes - 32) throw std::runtime_error("invalid weights layout");
    }
};
}  // namespace

std::array<unsigned char, 32> sha256Raw(const unsigned char* data, size_t size) { return sha256(data, size); }
std::string sha256Hex(const unsigned char* data, size_t size) { return hex(sha256(data, size)); }

bool safeForRun(const DetectOptions& options, const std::filesystem::path& output,
                const std::vector<int>& planes, std::string& err) {
    namespace fs = std::filesystem;
    if (!usesMax(options.method) || options.cnnWeights.empty()) return true;
    if (options.cnnModel == CnnModel::Max10N) return true;  // prepare() refuses a file with this model
    const auto input = ioPath(fs::u8path(options.cnnWeights));
    std::error_code ec;
    const auto same = [&](const fs::path& a, const fs::path& b) { return fs::equivalent(a, b, ec) && !ec; };
    const auto refuse = [&]() {
        err = "Run output would move or overwrite CNN weights. Select a file outside the managed output folders.";
        return false;
    };
    for (const auto* file : {"run.txt", "run_index.json", "motion.json", "motion.f32"})
        if (same(output / file, input)) return refuse();
    // Resolve links before checking the directories the run replaces as a unit.
    auto path = fs::canonical(input, ec);
    if (ec) path = normalizedLogicalPath(input);  // prepare() reports missing or unreadable files
    for (auto dir = logicalPath(path).parent_path(); !dir.empty() && dir != dir.root_path(); dir = dir.parent_path()) {
        if (!same(output, ioPath(dir.parent_path()))) continue;
        for (const auto k : planes)
            if (same(output / ("plane" + std::to_string(k)), ioPath(dir))) return refuse();
        if (same(output / "_run_artifacts", ioPath(dir)) || same(output / "noise", ioPath(dir))) return refuse();
        break;
    }
    return true;
}

bool prepare(DetectOptions& options, std::string& err) {
    const char* label = cnnModelName(options.cnnModel);
    try {
        options.residualModel.reset();
        options.max11Model.reset();
        const auto pin = [&](const std::string& fileSha256) {
            if (!options.cnnWeightsSha256.empty() && options.cnnWeightsSha256 != fileSha256)
                throw std::runtime_error(options.cnnWeights.empty() ?
                    "the built-in weights are not those of these settings (SHA-256 mismatch). Select the intended weights again." :
                    "weights changed (SHA-256 mismatch). Select the intended weights again.");
            if (!options.cnnWeights.empty())
                options.cnnWeights = normalizedLogicalPath(std::filesystem::u8path(options.cnnWeights)).u8string();
            options.cnnWeightsSha256 = fileSha256;
        };
        if (options.cnnModel == CnnModel::Max11RiboBeta) {
            if (options.cnnMatchDiameter)
                throw std::runtime_error("chooses its own magnification. Turn diameter matching off.");
            auto model = max11::load(options.cnnWeights);
            pin(model->fileSha256);
            options.max11Model = std::move(model);
            return true;
        }
        if (options.cnnModel == CnnModel::Max10N && !options.cnnWeights.empty())
            throw std::runtime_error("uses its built-in weights. Select Max 1.0 to use a weights file.");
        auto model = std::make_shared<Model>();
        Reader{}.load(options.cnnWeights, *model, options.cnnModel);
        if (!options.cnnWeightsSha256.empty() && options.cnnWeightsSha256 != model->fileSha256)
            throw std::runtime_error(options.cnnWeights.empty() ?
                "the built-in weights are not those of these settings (SHA-256 mismatch). Select the intended weights again." :
                "weights changed (SHA-256 mismatch). Select the intended weights again.");
        if (!options.cnnWeights.empty())
            options.cnnWeights = normalizedLogicalPath(std::filesystem::u8path(options.cnnWeights)).u8string();
        options.cnnWeightsSha256 = model->fileSha256;
        options.residualModel = std::move(model);
        return true;
    } catch (const std::exception& e) {
        err = std::string(label) + ": " + e.what();
        return false;
    }
}

WeightSearch selectAdjacentWeights(const std::filesystem::path& exeDirectory,
                                   std::string& path, std::string& digest) {
    namespace fs = std::filesystem;
    if (!path.empty() || !digest.empty()) return WeightSearch::Unchanged;
    if (!isAbsolutePath(exeDirectory)) return WeightSearch::Invalid;
    try {
        fs::path candidate;
        for (const auto& entry : fs::directory_iterator(ioPath(exeDirectory, 260))) {
            auto ext = entry.path().extension().u8string();
            for (auto& c : ext) c = char(std::tolower(static_cast<unsigned char>(c)));
            if (ext != ".n2pm") continue;
            const auto status = entry.symlink_status();
            if (fs::is_directory(status)) continue;
            if (!fs::is_regular_file(status)) return WeightSearch::Invalid;
            if (!candidate.empty()) return WeightSearch::Multiple;
            candidate = entry.path();
        }
        if (candidate.empty()) return WeightSearch::Missing;
        DetectOptions checked;
        checked.method = DetectMethod::NeoSomaResidualCnn;
        checked.cnnWeights = logicalPath(candidate).u8string();
        std::string error;
        if (!prepare(checked, error)) return WeightSearch::Invalid;
        // Keep only the checked identity. Run reopens the file and verifies the hash.
        path = std::move(checked.cnnWeights);
        digest = std::move(checked.cnnWeightsSha256);
        return WeightSearch::Selected;
    } catch (const std::exception&) {
        return WeightSearch::Invalid;
    }
}

WeightSearch selectWeights(const std::vector<std::filesystem::path>& folders,
                           std::string& path, std::string& digest) {
    if (!path.empty() || !digest.empty()) return WeightSearch::Unchanged;
    auto result = WeightSearch::Missing;
    for (const auto& dir : folders) {
        std::error_code ec;
        if (!isAbsolutePath(dir) || !std::filesystem::is_directory(ioPath(dir, 260), ec)) continue;
        if ((result = selectAdjacentWeights(dir, path, digest)) != WeightSearch::Missing) break;
    }
    return result;
}
}  // namespace neo2p::cnn::residual
