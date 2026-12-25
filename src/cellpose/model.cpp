// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "cellpose/model.h"
#include "finite_bits.h"
#include "run_path.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#if defined(_WIN32)
#include <windows.h>
#include <wincrypt.h>
#elif defined(__APPLE__)
#include <CommonCrypto/CommonDigest.h>
#endif

namespace neo2p::cellpose {
namespace {

using Bytes = std::vector<unsigned char>;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error(what); }

template<class T> T little(const unsigned char* p) {
    T v;
    std::memcpy(&v, p, sizeof(T));  // (the programs run on little-endian processors only)
    return v;
}

class File {
    std::ifstream in;
    std::uint64_t length = 0;

public:
    explicit File(const std::filesystem::path& path) : in(ioPath(path), std::ios::binary | std::ios::ate) {
        if (!in) fail("cannot open " + logicalPath(path).u8string());
        length = std::uint64_t(in.tellg());
    }
    std::uint64_t size() const { return length; }
    void read(std::uint64_t at, void* dst, std::uint64_t n) {
        if (at > length || n > length - at) fail("the file is cut short");
        in.seekg(std::streamoff(at));
        if (!in.read(static_cast<char*>(dst), std::streamsize(n))) fail("cannot read the file");
    }
    Bytes bytes(std::uint64_t at, std::uint64_t n) {
        Bytes b(static_cast<size_t>(n));
        read(at, b.data(), n);
        return b;
    }
};

// ---- the ZIP: stored entries only, ZIP64 where a field overflows ----
struct Entry {
    std::uint64_t at = 0, size = 0;  // of the entry's bytes in the file
};

std::map<std::string, Entry> entries(File& file) {
    const std::uint64_t tail = std::min<std::uint64_t>(file.size(), 65557);
    const Bytes end = file.bytes(file.size() - tail, tail);
    std::int64_t e = std::int64_t(end.size()) - 22;
    while (e >= 0 && little<std::uint32_t>(end.data() + e) != 0x06054b50u) --e;
    if (e < 0) fail("not a torch.save archive (no ZIP directory)");
    std::uint64_t count = little<std::uint16_t>(end.data() + e + 10);
    std::uint64_t bytes = little<std::uint32_t>(end.data() + e + 12), at = little<std::uint32_t>(end.data() + e + 16);
    if (count == 0xffff || bytes == 0xffffffffu || at == 0xffffffffu) {
        if (e < 20 || little<std::uint32_t>(end.data() + e - 20) != 0x07064b50u) fail("invalid ZIP64 directory");
        const Bytes big = file.bytes(little<std::uint64_t>(end.data() + e - 12), 56);
        if (little<std::uint32_t>(big.data()) != 0x06064b50u) fail("invalid ZIP64 directory");
        count = little<std::uint64_t>(big.data() + 32);
        bytes = little<std::uint64_t>(big.data() + 40);
        at = little<std::uint64_t>(big.data() + 48);
    }
    if (count > 100000 || bytes > (64u << 20)) fail("invalid ZIP directory");
    const Bytes dir = file.bytes(at, bytes);
    std::map<std::string, Entry> found;
    size_t p = 0;
    for (std::uint64_t k = 0; k < count; ++k) {
        if (p + 46 > dir.size() || little<std::uint32_t>(dir.data() + p) != 0x02014b50u) fail("invalid ZIP entry");
        const auto method = little<std::uint16_t>(dir.data() + p + 10);
        std::uint64_t packed = little<std::uint32_t>(dir.data() + p + 20), size = little<std::uint32_t>(dir.data() + p + 24);
        const size_t nameLength = little<std::uint16_t>(dir.data() + p + 28), extra = little<std::uint16_t>(dir.data() + p + 30);
        const size_t comment = little<std::uint16_t>(dir.data() + p + 32);
        std::uint64_t local = little<std::uint32_t>(dir.data() + p + 42);
        if (p + 46 + nameLength + extra + comment > dir.size()) fail("invalid ZIP entry");
        const std::string entryName(reinterpret_cast<const char*>(dir.data() + p + 46), nameLength);
        for (size_t x = p + 46 + nameLength, stop = x + extra; x + 4 <= stop;) {
            const auto id = little<std::uint16_t>(dir.data() + x);
            const size_t n = little<std::uint16_t>(dir.data() + x + 2);
            if (x + 4 + n > stop) fail("invalid ZIP entry");
            if (id == 1) {
                size_t q = x + 4;
                const auto take = [&](std::uint64_t& v, std::uint64_t full) {
                    if (v != full) return;
                    if (q + 8 > x + 4 + n) fail("invalid ZIP64 entry");
                    v = little<std::uint64_t>(dir.data() + q), q += 8;
                };
                take(size, 0xffffffffu), take(packed, 0xffffffffu), take(local, 0xffffffffu);
            }
            x += 4 + n;
        }
        if (method != 0 || packed != size) fail("a compressed entry (" + entryName + "): not a torch.save archive");
        const Bytes head = file.bytes(local, 30);
        if (little<std::uint32_t>(head.data()) != 0x04034b50u) fail("invalid ZIP entry");
        Entry entry;
        entry.at = local + 30 + little<std::uint16_t>(head.data() + 26) + little<std::uint16_t>(head.data() + 28);
        entry.size = size;
        if (entry.at > file.size() || size > file.size() - entry.at) fail("the file is cut short");
        found[entryName] = entry;
        p += 46 + nameLength + extra + comment;
    }
    return found;
}

// ---- the pickle: a state dict of tensors, read as a tree ----
struct Value;
using Ref = std::shared_ptr<Value>;
struct Value {
    enum Kind { None, Bool, Int, Float, Str, Tuple, List, Dict, Global, Reduce, Persistent } kind = None;
    std::int64_t i = 0;
    std::string s;
    std::vector<Ref> items;  // Dict: key, value, ...; Reduce: callable, arguments; Persistent: the id
};

Ref make(Value::Kind kind) {
    auto v = std::make_shared<Value>();
    v->kind = kind;
    return v;
}

Ref unpickle(const Bytes& data) {
    std::vector<Ref> stack;
    std::vector<size_t> marks;
    std::map<std::uint32_t, Ref> memo;
    size_t p = 0;
    const auto need = [&](size_t n) {
        if (n > data.size() - p) fail("the pickle is cut short");
    };
    const auto pop = [&]() {
        if (stack.empty()) fail("invalid pickle");
        Ref v = std::move(stack.back());
        stack.pop_back();
        return v;
    };
    const auto sinceMark = [&]() {
        if (marks.empty() || marks.back() > stack.size()) fail("invalid pickle");
        std::vector<Ref> items(stack.begin() + std::ptrdiff_t(marks.back()), stack.end());
        stack.resize(marks.back());
        marks.pop_back();
        return items;
    };
    const auto text = [&](size_t n) {
        need(n);
        auto v = make(Value::Str);
        v->s.assign(reinterpret_cast<const char*>(data.data() + p), n);
        p += n;
        stack.push_back(std::move(v));
    };
    const auto integer = [&](std::int64_t x) {
        auto v = make(Value::Int);
        v->i = x;
        stack.push_back(std::move(v));
    };
    const auto tuple = [&](size_t n) {
        if (stack.size() < n) fail("invalid pickle");
        auto v = make(Value::Tuple);
        v->items.assign(stack.end() - std::ptrdiff_t(n), stack.end());
        stack.resize(stack.size() - n);
        stack.push_back(std::move(v));
    };
    while (p < data.size()) {
        const unsigned char op = data[p++];
        switch (op) {
        case 0x80: need(1), ++p; break;                       // PROTO
        case 0x95: need(8), p += 8; break;                    // FRAME
        case '.': return pop();                               // STOP
        case '(': marks.push_back(stack.size()); break;       // MARK
        case 'N': stack.push_back(make(Value::None)); break;
        case 0x88: case 0x89: {
            auto v = make(Value::Bool);
            v->i = op == 0x88;
            stack.push_back(std::move(v));
            break;
        }
        case 'K': need(1), integer(data[p]), p += 1; break;
        case 'M': need(2), integer(little<std::uint16_t>(data.data() + p)), p += 2; break;
        case 'J': need(4), integer(little<std::int32_t>(data.data() + p)), p += 4; break;
        case 0x8a: {  // LONG1
            need(1);
            const size_t n = data[p++];
            need(n);
            if (n > 8) fail("an integer beyond 64 bits in the pickle");
            std::int64_t x = n && (data[p + n - 1] & 0x80) ? -1 : 0;
            std::memcpy(&x, data.data() + p, n);
            p += n, integer(x);
            break;
        }
        case 'G': need(8), p += 8, stack.push_back(make(Value::Float)); break;
        case 'X': { need(4); const size_t n = little<std::uint32_t>(data.data() + p); p += 4, text(n); break; }
        case 0x8c: { need(1); const size_t n = data[p]; p += 1, text(n); break; }
        case ')': stack.push_back(make(Value::Tuple)); break;
        case ']': stack.push_back(make(Value::List)); break;
        case '}': stack.push_back(make(Value::Dict)); break;
        case 't': { auto v = make(Value::Tuple); v->items = sinceMark(); stack.push_back(std::move(v)); break; }
        case 0x85: tuple(1); break;
        case 0x86: tuple(2); break;
        case 0x87: tuple(3); break;
        case 'a': { Ref item = pop(); if (stack.empty()) fail("invalid pickle"); stack.back()->items.push_back(std::move(item)); break; }
        case 'e': case 'u': {
            auto items = sinceMark();
            if (stack.empty() || (op == 'u' && items.size() % 2)) fail("invalid pickle");
            auto& into = stack.back()->items;
            into.insert(into.end(), items.begin(), items.end());
            break;
        }
        case 's': {
            Ref value = pop(), key = pop();
            if (stack.empty()) fail("invalid pickle");
            stack.back()->items.push_back(std::move(key)), stack.back()->items.push_back(std::move(value));
            break;
        }
        case 'q': need(1), memo[data[p]] = stack.empty() ? nullptr : stack.back(), p += 1; break;
        case 'r': need(4), memo[little<std::uint32_t>(data.data() + p)] = stack.empty() ? nullptr : stack.back(), p += 4; break;
        case 0x94: memo[std::uint32_t(memo.size())] = stack.empty() ? nullptr : stack.back(); break;
        case 'h': case 'j': {
            const size_t n = op == 'h' ? 1 : 4;
            need(n);
            const std::uint32_t key = op == 'h' ? data[p] : little<std::uint32_t>(data.data() + p);
            p += n;
            const auto it = memo.find(key);
            if (it == memo.end() || !it->second) fail("invalid pickle");
            stack.push_back(it->second);
            break;
        }
        case 'c': {  // GLOBAL: module \n name \n
            auto v = make(Value::Global);
            for (int part = 0; part < 2; ++part) {
                size_t stop = p;
                while (stop < data.size() && data[stop] != '\n') ++stop;
                if (stop == data.size()) fail("the pickle is cut short");
                v->s.append(reinterpret_cast<const char*>(data.data() + p), stop - p);
                if (part == 0) v->s.push_back(' ');
                p = stop + 1;
            }
            stack.push_back(std::move(v));
            break;
        }
        case 0x93: {
            Ref second = pop(), first = pop();
            auto v = make(Value::Global);
            v->s = first->s + " " + second->s;
            stack.push_back(std::move(v));
            break;
        }
        case 'R': {
            auto v = make(Value::Reduce);
            Ref arguments = pop();
            v->items = {pop(), std::move(arguments)};
            stack.push_back(std::move(v));
            break;
        }
        case 'Q': { auto v = make(Value::Persistent); v->items = {pop()}; stack.push_back(std::move(v)); break; }
        case 'b': {  // BUILD: an OrderedDict's _metadata; of no use here
            pop();
            if (stack.empty()) fail("invalid pickle");
            break;
        }
        default: fail("the pickle has an operation that a state dict of tensors does not use (" + std::to_string(int(op)) + ")");
        }
    }
    fail("the pickle is cut short");
}

std::int64_t integerOf(const Ref& v) {
    if (!v || v->kind != Value::Int) fail("unexpected value in the state dict");
    return v->i;
}

struct Located {
    Tensor tensor;
    std::string storage;
    std::uint64_t offset = 0, count = 0, span = 0;  // span: the storage's elements from offset that hold the tensor
    std::vector<std::uint64_t> strides;             // empty: contiguous
};

Located locate(const Ref& key, Ref value) {
    Located t;
    if (key->kind != Value::Str) fail("a key of the state dict is not a string");
    t.tensor.key = key->s;
    // A Parameter saved as such wraps the tensor.
    if (value->kind == Value::Reduce && value->items[0]->kind == Value::Global &&
        value->items[0]->s == "torch._utils _rebuild_parameter" && !value->items[1]->items.empty())
        value = value->items[1]->items[0];
    if (value->kind != Value::Reduce || value->items[0]->kind != Value::Global ||
        value->items[0]->s != "torch._utils _rebuild_tensor_v2" || value->items[1]->kind != Value::Tuple ||
        value->items[1]->items.size() < 4)
        fail(t.tensor.key + " is not a tensor");
    const auto& arguments = value->items[1]->items;
    const Ref& persistent = arguments[0];
    if (persistent->kind != Value::Persistent || persistent->items[0]->kind != Value::Tuple ||
        persistent->items[0]->items.size() < 5)
        fail(t.tensor.key + " has no storage");
    const auto& id = persistent->items[0]->items;
    if (id[0]->kind != Value::Str || id[0]->s != "storage" || id[1]->kind != Value::Global ||
        id[1]->s != "torch FloatStorage" || id[2]->kind != Value::Str)
        fail(t.tensor.key + " is not a float32 tensor");
    t.storage = id[2]->s;
    const std::int64_t elements = integerOf(id[4]), offset = integerOf(arguments[1]);
    if (arguments[2]->kind != Value::Tuple || arguments[3]->kind != Value::Tuple ||
        arguments[2]->items.size() != arguments[3]->items.size() || arguments[2]->items.size() > 8)
        fail(t.tensor.key + " has an invalid shape");
    std::uint64_t count = 1;
    for (const auto& d : arguments[2]->items) {
        const std::int64_t n = integerOf(d);
        if (n < 0 || (n && count > (std::uint64_t(1) << 40) / std::uint64_t(n))) fail(t.tensor.key + " has an invalid shape");
        t.tensor.shape.push_back(n), count *= std::uint64_t(n);
    }
    // A view keeps its strides (the official pos_embed is every second row and column of a 64 x 64 table).
    std::uint64_t stride = 1, last = 0;
    bool contiguous = true;
    for (size_t k = t.tensor.shape.size(); k-- > 0;) {
        const std::int64_t given = integerOf(arguments[3]->items[k]);
        if (given < 0 || given > (std::int64_t(1) << 40)) fail(t.tensor.key + " has an invalid stride");
        if (t.tensor.shape[k] > 1 && given != std::int64_t(stride)) contiguous = false;
        if (count) last += std::uint64_t(t.tensor.shape[k] - 1) * std::uint64_t(given);
        stride *= std::uint64_t(t.tensor.shape[k]);
    }
    t.span = count ? last + 1 : 0;
    if (offset < 0 || elements < 0 || std::uint64_t(offset) > std::uint64_t(elements) ||
        t.span > std::uint64_t(elements) - std::uint64_t(offset))
        fail(t.tensor.key + " is larger than its storage");
    if (!contiguous)
        for (const auto& given : arguments[3]->items) t.strides.push_back(std::uint64_t(given->i));
    t.offset = std::uint64_t(offset), t.count = count;
    return t;
}

std::uint32_t crc32(const unsigned char* p, size_t n, std::uint32_t crc = 0) {
    static const auto table = [] {
        std::array<std::uint32_t, 256> t{};
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = c & 1 ? 0xedb88320u ^ (c >> 1) : c >> 1;
            t[i] = c;
        }
        return t;
    }();
    crc = ~crc;
    for (size_t i = 0; i < n; ++i) crc = table[(crc ^ p[i]) & 0xff] ^ (crc >> 8);
    return ~crc;
}

template<class T> void put(std::string& s, T v) { s.append(reinterpret_cast<const char*>(&v), sizeof(T)); }

class Digest {
#if defined(_WIN32)
    HCRYPTPROV provider = 0;
    HCRYPTHASH hash = 0;
#elif defined(__APPLE__)
    CC_SHA256_CTX context;
#endif
public:
    Digest() {
#if defined(_WIN32)
        if (!CryptAcquireContextW(&provider, nullptr, nullptr, PROV_RSA_AES, CRYPT_VERIFYCONTEXT) ||
            !CryptCreateHash(provider, CALG_SHA_256, 0, 0, &hash)) {
            if (provider) CryptReleaseContext(provider, 0);
            fail("cannot compute SHA-256");
        }
#elif defined(__APPLE__)
        CC_SHA256_Init(&context);
#else
#error A system SHA-256 implementation is needed on this platform.
#endif
    }
    Digest(const Digest&) = delete;
    Digest& operator=(const Digest&) = delete;
    ~Digest() {
#if defined(_WIN32)
        if (hash) CryptDestroyHash(hash);
        if (provider) CryptReleaseContext(provider, 0);
#endif
    }
    void add(const unsigned char* data, size_t n) {
#if defined(_WIN32)
        if (!CryptHashData(hash, data, DWORD(n), 0)) fail("cannot compute SHA-256");
#elif defined(__APPLE__)
        CC_SHA256_Update(&context, data, CC_LONG(n));
#endif
    }
    std::string hex() {
        unsigned char digest[32];
#if defined(_WIN32)
        DWORD length = sizeof digest;
        if (!CryptGetHashParam(hash, HP_HASHVAL, digest, &length, 0) || length != sizeof digest) fail("cannot compute SHA-256");
#elif defined(__APPLE__)
        CC_SHA256_Final(digest, &context);
#endif
        constexpr char digits[] = "0123456789abcdef";
        std::string s;
        for (unsigned char v : digest) s.push_back(digits[v >> 4]), s.push_back(digits[v & 15]);
        return s;
    }
};

const Tensor& tensorOf(const std::map<std::string, Tensor*>& byKey, const std::string& key,
                       std::initializer_list<std::int64_t> shape) {
    const auto it = byKey.find(key);
    if (it == byKey.end()) fail("the model has no " + key);
    const Tensor& t = *it->second;
    if (t.shape != std::vector<std::int64_t>(shape)) fail("unexpected shape of " + key);
    std::uint64_t count = 1;
    for (auto n : shape) count *= std::uint64_t(n);
    if (t.values.size() != count) fail(key + " was not read");
    for (float v : t.values)
        if (!core::finiteBits(v)) fail("a value of " + key + " is not finite");
    return t;
}

// torch's [out][in] to [in][out].
Linear linear(const Tensor& weight, const Tensor* bias, int in, int out) {
    Linear l;
    l.in = in, l.out = out;
    l.weight.resize(size_t(in) * out);
    constexpr int step = 64;  // (in blocks: both sides stay in the cache)
    for (int o0 = 0; o0 < out; o0 += step)
        for (int i0 = 0; i0 < in; i0 += step)
            for (int o = o0; o < std::min(out, o0 + step); ++o)
                for (int i = i0; i < std::min(in, i0 + step); ++i)
                    l.weight[size_t(i) * out + o] = weight.values[size_t(o) * in + i];
    if (bias) l.bias = bias->values;
    return l;
}

// segment_anything's get_rel_pos: the rows resampled to 2 * 32 - 1 as torch's F.interpolate(mode="linear") does.
std::vector<float> relativeTable(const Tensor& t, int headWidth) {
    const int rows = int(t.shape[0]);
    std::vector<float> table(size_t(relative) * headWidth);
    if (rows == relative) return t.values;
    const float scale = float(rows) / float(relative);
    for (int r = 0; r < relative; ++r) {
        float source = scale * (float(r) + .5f) - .5f;
        if (source < 0) source = 0;
        const int low = int(source), high = low + (low < rows - 1 ? 1 : 0);
        const float upper = source - float(low), lower = 1.f - upper;
        for (int c = 0; c < headWidth; ++c)
            table[size_t(r) * headWidth + c] =
                lower * t.values[size_t(low) * headWidth + c] + upper * t.values[size_t(high) * headWidth + c];
    }
    return table;
}

}  // namespace

std::uint64_t Model::bytes() const {
    std::uint64_t n = position.size() + embed.weight.size() + neck1.weight.size() + neck2.weight.size() + out.weight.size();
    for (const auto& b : blocks)
        n += b.qkv.weight.size() + b.proj.weight.size() + b.lin1.weight.size() + b.lin2.weight.size() +
             b.relativeH.size() + b.relativeW.size() + 4 * b.norm1Weight.size() + b.qkv.bias.size() +
             b.proj.bias.size() + b.lin1.bias.size() + b.lin2.bias.size();
    return n * sizeof(float);
}

bool sha256File(const std::filesystem::path& file, std::string& hex, std::string& err, Cancel cancel) {
    try {
        std::ifstream in(ioPath(file), std::ios::binary);
        if (!in) fail("cannot open " + logicalPath(file).u8string());
        Digest digest;
        Bytes piece(size_t(4) << 20);
        while (in) {
            if (stopped(cancel)) return err = "Canceled", false;
            in.read(reinterpret_cast<char*>(piece.data()), std::streamsize(piece.size()));
            const auto n = size_t(in.gcount());
            if (n) digest.add(piece.data(), n);
        }
        if (!in.eof()) fail("cannot read " + logicalPath(file).u8string());
        hex = digest.hex();
        return true;
    } catch (const std::exception& e) {
        return err = e.what(), false;
    }
}

bool readArchive(const std::filesystem::path& path, std::vector<Tensor>& tensors, std::string& err, Cancel cancel,
                 bool (*wanted)(const std::string& key)) {
    try {
        tensors.clear();
        File file(path);
        const auto zip = entries(file);
        std::string folder;
        for (const auto& [entryName, entry] : zip) {
            static const std::string pickleName = "/data.pkl";
            if (entryName.size() > pickleName.size() &&
                entryName.compare(entryName.size() - pickleName.size(), pickleName.size(), pickleName) == 0) {
                if (!folder.empty()) fail("more than one pickle in the archive");
                folder = entryName.substr(0, entryName.size() - pickleName.size());
            }
        }
        if (folder.empty()) fail("not a torch.save archive (no data.pkl)");
        const auto& pickled = zip.at(folder + "/data.pkl");
        if (pickled.size > (std::uint64_t(64) << 20)) fail("the pickle is too large for a state dict");
        Ref root = unpickle(file.bytes(pickled.at, pickled.size));
        // An OrderedDict: collections.OrderedDict() with its items set.
        if (root->kind == Value::Reduce) {
            if (root->items[0]->kind != Value::Global || root->items[0]->s != "collections OrderedDict")
                fail("not a state dict");
        } else if (root->kind != Value::Dict) {
            fail("not a state dict");
        }
        const auto& items = root->kind == Value::Reduce ? root->items : root->items;
        const size_t first = root->kind == Value::Reduce ? 2 : 0;
        if ((items.size() - first) % 2) fail("not a state dict");
        for (size_t k = first; k + 1 < items.size(); k += 2) {
            if (stopped(cancel)) return err = "Canceled", false;
            Located t = locate(items[k], items[k + 1]);
            if (!wanted || wanted(t.tensor.key)) {
                const auto it = zip.find(folder + "/data/" + t.storage);
                if (it == zip.end()) fail("the archive has no storage for " + t.tensor.key);
                if ((t.offset + t.span) * 4 > it->second.size) fail(t.tensor.key + " is larger than its storage");
                t.tensor.values.resize(static_cast<size_t>(t.count));
                if (t.strides.empty()) {
                    file.read(it->second.at + t.offset * 4, t.tensor.values.data(), t.count * 4);
                } else {
                    std::vector<float> stored(static_cast<size_t>(t.span));
                    file.read(it->second.at + t.offset * 4, stored.data(), t.span * 4);
                    std::vector<std::int64_t> index(t.tensor.shape.size(), 0);
                    for (size_t k = 0; k < t.tensor.values.size(); ++k) {
                        std::uint64_t from = 0;
                        for (size_t d = 0; d < index.size(); ++d) from += std::uint64_t(index[d]) * t.strides[d];
                        t.tensor.values[k] = stored[static_cast<size_t>(from)];
                        for (size_t d = index.size(); d-- > 0;) {
                            if (++index[d] < t.tensor.shape[d]) break;
                            index[d] = 0;
                        }
                    }
                }
            }
            tensors.push_back(std::move(t.tensor));
        }
        return true;
    } catch (const std::exception& e) {
        tensors.clear();
        return err = e.what(), false;
    }
}

bool writeArchive(const std::filesystem::path& path, const std::vector<Tensor>& tensors, std::string& err) {
    try {
        // The pickle, as torch.save writes a state dict (protocol 2).
        std::string pickle = "\x80\x02" "ccollections\nOrderedDict\n)R(";
        for (size_t k = 0; k < tensors.size(); ++k) {
            const Tensor& t = tensors[k];
            const auto text = [&](const std::string& s) { pickle.push_back('X'), put(pickle, std::uint32_t(s.size())), pickle += s; };
            const auto integer = [&](std::int64_t v) { pickle.push_back('J'), put(pickle, std::int32_t(v)); };
            text(t.key);
            pickle += "ctorch._utils\n_rebuild_tensor_v2\n((";
            text("storage");
            pickle += "ctorch\nFloatStorage\n";
            text(std::to_string(k)), text("cpu"), integer(std::int64_t(t.values.size()));
            pickle += "tQ";
            integer(0);
            pickle.push_back('(');
            for (auto n : t.shape) integer(n);
            pickle += "t(";
            std::int64_t stride = 1;
            std::vector<std::int64_t> strides(t.shape.size());
            for (size_t d = t.shape.size(); d-- > 0;) strides[d] = stride, stride *= t.shape[d];
            for (auto s : strides) integer(s);
            pickle += "t\x89" "ccollections\nOrderedDict\n)RtR";
        }
        pickle += "u.";
        std::ofstream out(ioPath(path), std::ios::binary | std::ios::trunc);
        if (!out) fail("cannot write " + logicalPath(path).u8string());
        std::string directory;
        std::uint64_t at = 0;
        int count = 0;
        const auto add = [&](const std::string& entryName, const unsigned char* data, size_t n) {
            if (n > 0xfffffff0u || at > 0xfffffff0u) fail("too large for the tests' archive writer");
            const std::uint32_t crc = crc32(data, n);
            std::string local;
            put(local, std::uint32_t(0x04034b50u)), put(local, std::uint16_t(20)), put(local, std::uint16_t(0));
            put(local, std::uint16_t(0)), put(local, std::uint32_t(0)), put(local, crc);
            put(local, std::uint32_t(n)), put(local, std::uint32_t(n));
            put(local, std::uint16_t(entryName.size())), put(local, std::uint16_t(0));
            local += entryName;
            put(directory, std::uint32_t(0x02014b50u)), put(directory, std::uint16_t(20)), put(directory, std::uint16_t(20));
            put(directory, std::uint16_t(0)), put(directory, std::uint16_t(0)), put(directory, std::uint32_t(0));
            put(directory, crc), put(directory, std::uint32_t(n)), put(directory, std::uint32_t(n));
            put(directory, std::uint16_t(entryName.size())), put(directory, std::uint16_t(0)), put(directory, std::uint16_t(0));
            put(directory, std::uint16_t(0)), put(directory, std::uint16_t(0)), put(directory, std::uint32_t(0));
            put(directory, std::uint32_t(at));
            directory += entryName;
            out.write(local.data(), std::streamsize(local.size()));
            out.write(reinterpret_cast<const char*>(data), std::streamsize(n));
            at += local.size() + n, ++count;
        };
        add("archive/data.pkl", reinterpret_cast<const unsigned char*>(pickle.data()), pickle.size());
        for (size_t k = 0; k < tensors.size(); ++k)
            add("archive/data/" + std::to_string(k), reinterpret_cast<const unsigned char*>(tensors[k].values.data()),
                tensors[k].values.size() * sizeof(float));
        std::string end;
        put(end, std::uint32_t(0x06054b50u)), put(end, std::uint16_t(0)), put(end, std::uint16_t(0));
        put(end, std::uint16_t(count)), put(end, std::uint16_t(count));
        put(end, std::uint32_t(directory.size())), put(end, std::uint32_t(at)), put(end, std::uint16_t(0));
        out.write(directory.data(), std::streamsize(directory.size()));
        out.write(end.data(), std::streamsize(end.size()));
        out.flush();
        if (!out) fail("cannot write " + logicalPath(path).u8string());
        return true;
    } catch (const std::exception& e) {
        return err = e.what(), false;
    }
}

bool build(std::vector<Tensor>& tensors, Model& m, std::string& err) {
    try {
        std::map<std::string, Tensor*> byKey;
        for (auto& t : tensors) byKey[t.key.rfind("module.", 0) == 0 ? t.key.substr(7) : t.key] = &t;
        const auto shapeOf = [&](const std::string& key) -> const std::vector<std::int64_t>& {
            const auto it = byKey.find(key);
            if (it == byKey.end()) fail("the model has no " + key + " (not a Cellpose-SAM model of cellpose 4)");
            return it->second->shape;
        };
        const auto drop = [&](const std::string& key) {
            auto& values = byKey.at(key)->values;
            std::vector<float>().swap(values);
        };
        const auto& embedShape = shapeOf("encoder.patch_embed.proj.weight");
        if (embedShape.size() != 4 || embedShape[2] != patch || embedShape[3] != patch || embedShape[0] < 1 ||
            embedShape[0] > 4096 || embedShape[1] < 1)
            fail("unexpected shape of encoder.patch_embed.proj.weight");
        const int width = int(embedShape[0]), channels = int(embedShape[1]);
        const auto& relativeShape = shapeOf("encoder.blocks.0.attn.rel_pos_h");
        if (relativeShape.size() != 2 || relativeShape[1] < 1 || width % relativeShape[1])
            fail("unexpected shape of encoder.blocks.0.attn.rel_pos_h");
        const int headWidth = int(relativeShape[1]);
        const auto& neckShape = shapeOf("encoder.neck.0.weight");
        if (neckShape.size() != 4 || neckShape[0] < 1 || neckShape[0] > 4096) fail("unexpected shape of encoder.neck.0.weight");
        const int neck = int(neckShape[0]);
        int depth = 0;
        while (byKey.count("encoder.blocks." + std::to_string(depth) + ".norm1.weight")) ++depth;
        if (!depth) fail("the model has no blocks");
        Model made;
        made.width = width, made.heads = width / headWidth, made.neck = neck;

        // W2 only rearranges the readout into pixels; the network here does that by index.
        {
            const Tensor& w2 = tensorOf(byKey, "W2", {readout, outputs, patch, patch});
            for (int c = 0; c < readout; ++c)
                for (int k = 0; k < outputs * patch * patch; ++k)
                    if (w2.values[size_t(c) * outputs * patch * patch + k] != (k == c ? 1.f : 0.f))
                        fail("W2 is not the identity of the official models");
        }
        {
            const Tensor& w = tensorOf(byKey, "encoder.patch_embed.proj.weight", {width, channels, patch, patch});
            const Tensor& b = tensorOf(byKey, "encoder.patch_embed.proj.bias", {width});
            made.embed.in = patch * patch, made.embed.out = width;
            made.embed.weight.resize(size_t(patch) * patch * width);
            for (int o = 0; o < width; ++o)
                for (int k = 0; k < patch * patch; ++k)
                    made.embed.weight[size_t(k) * width + o] = w.values[(size_t(o) * channels) * patch * patch + k];
            made.embed.bias = b.values;
            made.position = tensorOf(byKey, "encoder.pos_embed", {1, grid, grid, width}).values;
            drop("encoder.patch_embed.proj.weight"), drop("encoder.pos_embed");
        }
        made.blocks.resize(size_t(depth));
        for (int i = 0; i < depth; ++i) {
            const std::string base = "encoder.blocks." + std::to_string(i) + ".";
            Block& block = made.blocks[size_t(i)];
            block.norm1Weight = tensorOf(byKey, base + "norm1.weight", {width}).values;
            block.norm1Bias = tensorOf(byKey, base + "norm1.bias", {width}).values;
            block.norm2Weight = tensorOf(byKey, base + "norm2.weight", {width}).values;
            block.norm2Bias = tensorOf(byKey, base + "norm2.bias", {width}).values;
            for (const char* axis : {"h", "w"}) {
                const std::string key = base + "attn.rel_pos_" + axis;
                const auto& shape = shapeOf(key);
                if (shape.size() != 2 || shape[0] < 1 || shape[0] > 4096 || shape[1] != headWidth) fail("unexpected shape of " + key);
                (axis[0] == 'h' ? block.relativeH : block.relativeW) =
                    relativeTable(tensorOf(byKey, key, {shape[0], headWidth}), headWidth);
            }
            const auto take = [&](const std::string& key, int in, int out) {
                Linear l = linear(tensorOf(byKey, base + key + ".weight", {out, in}),
                                  &tensorOf(byKey, base + key + ".bias", {out}), in, out);
                drop(base + key + ".weight");
                return l;
            };
            block.qkv = take("attn.qkv", width, 3 * width);
            block.proj = take("attn.proj", width, width);
            block.lin1 = take("mlp.lin1", width, 4 * width);
            block.lin2 = take("mlp.lin2", 4 * width, width);
        }
        made.neck1 = linear(tensorOf(byKey, "encoder.neck.0.weight", {neck, width, 1, 1}), nullptr, width, neck);
        made.neckNorm1Weight = tensorOf(byKey, "encoder.neck.1.weight", {neck}).values;
        made.neckNorm1Bias = tensorOf(byKey, "encoder.neck.1.bias", {neck}).values;
        {
            const Tensor& w = tensorOf(byKey, "encoder.neck.2.weight", {neck, neck, 3, 3});
            made.neck2.in = 9 * neck, made.neck2.out = neck;
            made.neck2.weight.resize(size_t(9) * neck * neck);
            for (int o = 0; o < neck; ++o)
                for (int c = 0; c < neck; ++c)
                    for (int k = 0; k < 9; ++k)
                        made.neck2.weight[(size_t(k) * neck + c) * neck + o] = w.values[(size_t(o) * neck + c) * 9 + k];
        }
        made.neckNorm2Weight = tensorOf(byKey, "encoder.neck.3.weight", {neck}).values;
        made.neckNorm2Bias = tensorOf(byKey, "encoder.neck.3.bias", {neck}).values;
        made.out = linear(tensorOf(byKey, "out.weight", {readout, neck, 1, 1}), &tensorOf(byKey, "out.bias", {readout}), neck, readout);
        m = std::move(made);
        return true;
    } catch (const std::exception& e) {
        return err = std::string(name) + ": " + e.what(), false;
    }
}

bool load(const std::filesystem::path& file, Model& model, std::string& err, Cancel cancel, bool verified) {
    std::string digest = modelSha256;
    if (!verified) {
        std::error_code ec;
        const auto size = std::filesystem::file_size(ioPath(file), ec);
        if (ec) return err = std::string(name) + ": cannot open the model file " + logicalPath(file).u8string(), false;
        if (size != modelBytes)
            return err = std::string(name) + ": " + logicalPath(file).u8string() + " is not the official " + modelName +
                         " file (" + std::to_string(size) + " bytes; " + std::to_string(modelBytes) + " expected)", false;
        if (!sha256File(file, digest, err, cancel)) return err == "Canceled" ? false : (err = std::string(name) + ": " + err, false);
        if (digest != modelSha256)
            return err = std::string(name) + ": " + logicalPath(file).u8string() + " is not the official " + modelName +
                         " file (SHA-256 " + digest + "; " + modelSha256 + " expected)", false;
    }
    std::vector<Tensor> tensors;
    if (!readArchive(file, tensors, err, cancel)) return err == "Canceled" ? false : (err = std::string(name) + ": " + err, false);
    if (!build(tensors, model, err)) return false;
    if (model.width != officialWidth || model.heads != officialHeads || int(model.blocks.size()) != officialDepth ||
        model.neck != officialNeck)
        return err = std::string(name) + ": the model file does not have the official architecture", false;
    model.path = logicalPath(file).u8string();
    model.sha256 = digest;
    return true;
}

}  // namespace neo2p::cellpose
