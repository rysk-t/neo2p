// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// NumPy's .npy files (format 1.0, little-endian, C order), written as the data comes: the header first with the
// shape, then the values (a frame or a bin at a time), for np.load.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace neo2p {

// Implemented once in npy_path.cpp with the shared path helpers. Keep the
// Win32 SDK out of this ubiquitous numerical I/O header.
std::filesystem::path npyIoPath(const std::filesystem::path& file,bool writing);

class NpyWriter {
public:
    NpyWriter() = default;
    ~NpyWriter() { close(); }
    NpyWriter(const NpyWriter&) = delete;
    NpyWriter& operator=(const NpyWriter&) = delete;

    // descr: "<f4" (float), "<i2" (int16). False if the file cannot be made.
    bool open(const std::filesystem::path& file, const char* descr, const std::vector<int64_t>& shape) {
        close();
        const auto path=npyIoPath(file,true);if(path.empty())return false;
        f_ = _wfopen(path.wstring().c_str(), L"wb");
        if (!f_) return false;
        std::string dict = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': (";
        for (size_t i = 0; i < shape.size(); ++i) dict += std::to_string(shape[i]) + (shape.size() == 1 ? "," : i + 1 < shape.size() ? ", " : "");
        dict += "), }";
        const size_t pad = 64 - (10 + dict.size() + 1) % 64;  // the header (magic, version, length, dict, '\n') a multiple of 64
        dict += std::string(pad, ' ') + "\n";
        if (dict.size() > 65535) {
            close();
            return false;
        }
        const uint16_t n = uint16_t(dict.size());
        const bool ok = std::fwrite("\x93NUMPY\x01\x00", 1, 8, f_) == 8 &&
                        std::fwrite(&n, 2, 1, f_) == 1 &&
                        std::fwrite(dict.data(), 1, dict.size(), f_) == dict.size();
        if (!ok) {
            close();
            return false;
        }
        dataOffset_ = _ftelli64(f_);
        if (dataOffset_ < 0) { close(); return false; }
        return true;
    }
    bool write(const void* p, size_t bytes) {
        if (!f_) return false;
        return bytes == 0 || std::fwrite(p, 1, bytes, f_) == bytes;
    }
    // Random-access range relative to the data, for tiled streaming output.
    // The caller must cover the declared shape before closing.
    bool writeAt(uint64_t offset, const void* p, size_t bytes) {
        if (!f_ || dataOffset_ < 0 || offset > uint64_t(INT64_MAX-dataOffset_)) return false;
        const int64_t pos=dataOffset_+int64_t(offset);
        return (_ftelli64(f_)==pos || _fseeki64(f_,pos,SEEK_SET)==0) && write(p,bytes);
    }
    bool isOpen() const { return f_ != nullptr; }
    bool close() {
        if (!f_) return true;
        const bool hadErr = std::ferror(f_) != 0;
        const bool closed = std::fclose(f_) == 0;
        f_ = nullptr;
        return !hadErr && closed;
    }

private:
    std::FILE* f_ = nullptr;
    int64_t dataOffset_ = -1;
};

// A .npy file's header read from f: its descr ("<f4", "<i2", "<i8", "<f8", "|b1"...) and shape; f is left at the data.
// False if it is not one. fortran gets its order (suite2p writes iscell.npy in Fortran order); without it, Fortran order
// is refused.
inline bool readNpyHeader(std::FILE* f, std::string& descr, std::vector<int64_t>& shape, bool* fortran = nullptr) {
    char magic[8];
    bool ok = std::fread(magic, 1, 8, f) == 8 && std::memcmp(magic, "\x93NUMPY", 6) == 0;
    uint32_t hl = 0;
    if (ok && magic[6] == 1) {
        uint16_t h16 = 0;
        ok = std::fread(&h16, 2, 1, f) == 1, hl = h16;
    } else if (ok) {
        ok = std::fread(&hl, 4, 1, f) == 1;
    }
    std::string h(hl, ' ');
    ok = ok && std::fread(&h[0], 1, hl, f) == hl;
    if (ok) {
        auto val = [&](const char* key) {
            const size_t k = h.find(key);
            return k == std::string::npos ? std::string() : h.substr(k + std::strlen(key));
        };
        std::string d = val("'descr':");
        const size_t q1 = d.find('\''), q2 = d.find('\'', q1 + 1);
        descr = q1 == std::string::npos || q2 == std::string::npos ? std::string() : d.substr(q1 + 1, q2 - q1 - 1);
        const std::string order = val("'fortran_order':");
        const bool isF = order.find("True") < 3;
        ok = isF ? fortran != nullptr : order.find("False") < 3;
        if (fortran) *fortran = isF;
        std::string sh = val("'shape':");
        shape.clear();
        const size_t p1 = sh.find('('), p2 = sh.find(')');
        if (p1 == std::string::npos || p2 == std::string::npos) ok = false;
        else {
            std::string in = sh.substr(p1 + 1, p2 - p1 - 1);
            for (size_t i = 0; i < in.size();) {
                while (i < in.size() && (in[i] == ' ' || in[i] == ',')) ++i;
                if (i >= in.size()) break;
                shape.push_back(std::strtoll(in.c_str() + i, nullptr, 10));
                while (i < in.size() && in[i] != ',') ++i;
            }
        }
    }
    return ok;
}
// A .npy file's array: descr, shape and the data as bytes.
inline bool readNpy(const std::filesystem::path& file, std::string& descr, std::vector<int64_t>& shape, std::vector<char>& data) {
    std::FILE* f = _wfopen(npyIoPath(file,false).wstring().c_str(), L"rb");
    if (!f) return false;
    bool ok = readNpyHeader(f, descr, shape);
    if (ok) {
        const long long here = _ftelli64(f);
        _fseeki64(f, 0, SEEK_END);
        const long long end = _ftelli64(f);
        _fseeki64(f, here, SEEK_SET);
        data.resize(size_t(end - here));
        ok = std::fread(data.data(), 1, data.size(), f) == data.size();
    }
    std::fclose(f);
    return ok;
}
// v (shape, in Fortran order: the first index fastest) put into C order.
template <class T>
inline void fortranToC(std::vector<T>& v, const std::vector<int64_t>& shape) {
    const size_t nd = shape.size();
    if (nd < 2) return;
    std::vector<size_t> stride(nd, 1);  // C order's
    for (size_t k = nd - 1; k > 0; --k) stride[k - 1] = stride[k] * size_t(shape[k]);
    std::vector<T> c(v.size());
    std::vector<int64_t> at(nd, 0);
    for (size_t i = 0; i < v.size(); ++i) {
        size_t to = 0;
        for (size_t k = 0; k < nd; ++k) to += size_t(at[k]) * stride[k];
        c[to] = v[i];
        for (size_t k = 0; k < nd && ++at[k] == shape[k]; ++k) at[k] = 0;
    }
    v.swap(c);
}
// A .npy file's array of type T (descr `want`), read straight into v (no second copy: binned movies are large); one in
// Fortran order is put into C order.
template <class T>
inline bool readNpyAs(const std::filesystem::path& file, const char* want, std::vector<int64_t>& shape, std::vector<T>& v) {
    std::FILE* f = _wfopen(npyIoPath(file,false).wstring().c_str(), L"rb");
    if (!f) return false;
    std::string d;
    bool fortran = false;
    bool ok = readNpyHeader(f, d, shape, &fortran) && d == want;
    if (ok) {
        size_t n = 1;
        for (int64_t s : shape) n *= size_t(s);
        v.resize(n);
        ok = std::fread(v.data(), sizeof(T), n, f) == n;
        if (ok && fortran) fortranToC(v, shape);
    }
    std::fclose(f);
    return ok;
}

// A whole array at once.
template <class T>
inline bool writeNpy(const std::filesystem::path& file, const char* descr, const std::vector<int64_t>& shape, const std::vector<T>& v) {
    NpyWriter w;
    return w.open(file, descr, shape) && w.write(v.data(), v.size() * sizeof(T)) && w.close();
}

}  // namespace neo2p
