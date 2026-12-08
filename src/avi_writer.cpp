// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "avi_writer.h"
#include "run_path.h"

#ifdef _WIN32  // the JPEG encoder: WIC here, ImageIO on macOS (encode below)
#include <windows.h>
#include <objidl.h>
#include <wincodec.h>
#elif defined(__APPLE__)
#include <ImageIO/ImageIO.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>

namespace neo2p::core {

namespace {

#ifdef _WIN32
template<class T> struct ComRef {
    T* ptr = nullptr;
    ~ComRef() { if (ptr) ptr->Release(); }
    T* operator->() const { return ptr; }
};
#endif

constexpr uint32_t kSuperEntries = 256;            // parts of ~1 GB: up to ~256 GB
constexpr uint32_t kKeyFrame = 0x10;               // AVIIF_KEYFRAME
constexpr uint32_t kHasIndex = 0x10, kTrustCkType = 0x800;

uint32_t fcc(const char* s) { return uint32_t(uint8_t(s[0])) | uint32_t(uint8_t(s[1])) << 8 | uint32_t(uint8_t(s[2])) << 16 | uint32_t(uint8_t(s[3])) << 24; }

template <class T>
void le(std::vector<uint8_t>& b, T v) {
    const size_t n = b.size();
    b.resize(n + sizeof(T));
    std::memcpy(b.data() + n, &v, sizeof(T));
}

}  // namespace

MjpegAviWriter::~MjpegAviWriter() {
    std::string err;
    close(err);
}

uint64_t MjpegAviWriter::tell() const { return uint64_t(_ftelli64(f_)); }
bool MjpegAviWriter::put(const void* p, size_t n) { return std::fwrite(p, 1, n, f_) == n; }
bool MjpegAviWriter::putAt(uint64_t at, const void* p, size_t n) {
    const int64_t here = _ftelli64(f_);
    const bool ok = _fseeki64(f_, int64_t(at), SEEK_SET) == 0 && std::fwrite(p, 1, n, f_) == n;
    return _fseeki64(f_, here, SEEK_SET) == 0 && ok;
}

bool MjpegAviWriter::open(const std::filesystem::path& path, int width, int height, double fps, int quality, std::string& err) {
    if (f_) return err = "AVI already open", false;
    if (width <= 0 || height <= 0 || uint64_t(width)*height > UINT32_MAX/3 || !(fps > 0)) return err = "AVI: empty size or no frame rate", false;
    if(!neo2p::checkRunFile(path,err))return false;
    width_ = width, height_ = height, fps_ = fps, quality_ = std::clamp(quality, 1, 100), path_ = neo2p::ioPath(path);
    total_ = firstPartFrames_ = 0, maxChunk_ = 0, part_ = -1, super_.clear(), idx1_.clear();
    super_.reserve(kSuperEntries);
    riffAt_ = 0;
    f_ = _wfopen(path_.wstring().c_str(), L"wb+");
    if (!f_) return err = "cannot create " + path.u8string(), false;

    const uint32_t scale = 1000, rate = uint32_t(std::lround(fps * scale));
    std::vector<uint8_t> h;
    le(h, fcc("RIFF")), le(h, uint32_t(0)), le(h, fcc("AVI "));
    le(h, fcc("LIST"));
    const size_t hdrlSize = h.size();
    le(h, uint32_t(0)), le(h, fcc("hdrl"));
    le(h, fcc("avih")), le(h, uint32_t(56));
    avihAt_ = h.size();
    le(h, uint32_t(std::lround(1e6 / fps)));  // dwMicroSecPerFrame
    le(h, uint32_t(0));                        // dwMaxBytesPerSec (at close)
    le(h, uint32_t(0));                        // dwPaddingGranularity
    le(h, uint32_t(kHasIndex | kTrustCkType));  // dwFlags
    le(h, uint32_t(0));                        // dwTotalFrames: in the first part (at close)
    le(h, uint32_t(0));                        // dwInitialFrames
    le(h, uint32_t(1));                        // dwStreams
    le(h, uint32_t(0));                        // dwSuggestedBufferSize (at close)
    le(h, uint32_t(width)), le(h, uint32_t(height));
    for (int k = 0; k < 4; ++k) le(h, uint32_t(0));
    le(h, fcc("LIST"));
    const size_t strlSize = h.size();
    le(h, uint32_t(0)), le(h, fcc("strl"));
    le(h, fcc("strh")), le(h, uint32_t(56));
    strhAt_ = h.size();
    le(h, fcc("vids")), le(h, fcc("MJPG")), le(h, uint32_t(0));  // fccType, fccHandler, dwFlags
    le(h, uint16_t(0)), le(h, uint16_t(0));                         // wPriority, wLanguage
    le(h, uint32_t(0)), le(h, scale), le(h, rate), le(h, uint32_t(0));  // dwInitialFrames, dwScale, dwRate, dwStart
    le(h, uint32_t(0)), le(h, uint32_t(0));                         // dwLength, dwSuggestedBufferSize (at close)
    le(h, uint32_t(0xFFFFFFFF)), le(h, uint32_t(0));                // dwQuality: default, dwSampleSize: varies
    le(h, int16_t(0)), le(h, int16_t(0)), le(h, int16_t(width)), le(h, int16_t(height));  // rcFrame
    le(h, fcc("strf")), le(h, uint32_t(40));  // BITMAPINFOHEADER
    le(h, uint32_t(40)), le(h, int32_t(width)), le(h, int32_t(height)), le(h, uint16_t(1)), le(h, uint16_t(24));
    le(h, fcc("MJPG")), le(h, uint32_t(width) * uint32_t(height) * 3);
    for (int k = 0; k < 4; ++k) le(h, uint32_t(0));
    le(h, fcc("indx")), le(h, uint32_t(24 + 16 * kSuperEntries));  // the super index (at close)
    indxAt_ = h.size();
    le(h, uint16_t(4)), le(h, uint8_t(0)), le(h, uint8_t(0));  // wLongsPerEntry, bIndexSubType, bIndexType: of indexes
    le(h, uint32_t(0)), le(h, fcc("00dc"));
    for (int k = 0; k < 3; ++k) le(h, uint32_t(0));
    h.resize(h.size() + 16 * kSuperEntries, 0);
    const uint32_t strl = uint32_t(h.size() - strlSize - 4);
    std::memcpy(h.data() + strlSize, &strl, 4);
    le(h, fcc("LIST")), le(h, uint32_t(4 + 8 + 248)), le(h, fcc("odml"));
    le(h, fcc("dmlh")), le(h, uint32_t(248));
    dmlhAt_ = h.size();
    h.resize(h.size() + 248, 0);  // dwTotalFrames (at close)
    const uint32_t hdrl = uint32_t(h.size() - hdrlSize - 4);
    std::memcpy(h.data() + hdrlSize, &hdrl, 4);
    if (!put(h.data(), h.size())) return err = "cannot write " + path.u8string(), close(err), false;
    return startPart(err);
}

bool MjpegAviWriter::startPart(std::string& err) {
    ++part_;
    if (part_ > 0) {  // RIFF AVIX
        riffAt_ = tell();
        if (!put32(fcc("RIFF")) || !put32(0) || !put32(fcc("AVIX"))) return err = "cannot write " + path_.u8string(), false;
    }
    moviAt_ = tell();
    if (!put32(fcc("LIST")) || !put32(0) || !put32(fcc("movi"))) return err = "cannot write " + path_.u8string(), false;
    index_.clear();
    return true;
}

bool MjpegAviWriter::endPart(std::string& err) {
    if (super_.size() >= kSuperEntries) return err = "AVI: too large (more than 256 parts of 1 GB)", false;
    // Its standard index, at the end of its movi list.
    const uint64_t ixAt = tell();
    const uint32_t payload = uint32_t(24 + 8 * index_.size());
    if (!put32(fcc("ix00")) || !put32(payload) || !put32(0x01000002) || !put32(uint32_t(index_.size())) ||
        !put32(fcc("00dc")) || !put(&moviAt_, 8) || !put32(0))
        return err = "cannot write AVI index", false;
    for (const auto& e : index_)
        if (!put32(uint32_t(e.offset)) || !put32(e.size)) return err = "cannot write AVI index", false;
    super_.push_back({ixAt, payload + 8, uint32_t(index_.size())});
    const uint32_t movi = uint32_t(tell() - moviAt_ - 8);
    bool ok = putAt(moviAt_ + 4, &movi, 4);
    if (part_ == 0) {  // the old index after the first movi list
        ok = ok && put32(fcc("idx1")) && put32(uint32_t(idx1_.size())) && put(idx1_.data(), idx1_.size());
        idx1_.clear();
    }
    const uint32_t riff = uint32_t(tell() - riffAt_ - 8);
    ok = ok && putAt(riffAt_ + 4, &riff, 4);
    if (!ok) err = "cannot write " + path_.u8string();
    return ok;
}

bool MjpegAviWriter::add(const uint32_t* rgba, std::string& err) {
    if (!f_) return err = "AVI not open", false;
    std::vector<uint8_t> jpeg;
    return encode(rgba, width_, height_, quality_, jpeg, err) && addEncoded(jpeg, err);
}

bool MjpegAviWriter::addEncoded(const std::vector<uint8_t>& jpeg, std::string& err) {
    if (!f_ || jpeg.empty() || jpeg.size() > UINT32_MAX) return err = "AVI: invalid frame", false;
    if (index_.size() == index_.capacity()) index_.reserve(index_.size() * 2 + 1);
    if (part_ == 0 && idx1_.capacity() - idx1_.size() < 16) idx1_.reserve(idx1_.size() * 2 + 16);
    const uint64_t chunk = 8 + jpeg.size() + (jpeg.size() & 1);
    // A new part when this one (with its indexes) would pass ~1 GB.
    const uint64_t indexes = 32 + 8 * (index_.size() + 1) + (part_ == 0 ? 8 + 16 * (index_.size() + 1) : 0);
    if (!index_.empty() && tell() + chunk + indexes - riffAt_ > partBytes_) {
        if (part_ + 1 >= int(kSuperEntries)) return err = "AVI: too many parts", false;
        if (!endPart(err) || !startPart(err)) return false;
    }
    const uint64_t at = tell();
    const uint32_t size = uint32_t(jpeg.size());
    const uint8_t pad = 0;
    if (!put32(fcc("00dc")) || !put32(size) || !put(jpeg.data(), jpeg.size()) || ((size & 1) && !put(&pad, 1)))
        return err = "write failed: " + path_.u8string(), false;
    index_.push_back({at + 8 - moviAt_, size});
    if (part_ == 0) {
        le(idx1_, fcc("00dc")), le(idx1_, kKeyFrame);
        le(idx1_, uint32_t(at - (moviAt_ + 8))), le(idx1_, size);  // from the 'movi' code
        ++firstPartFrames_;
    }
    ++total_;
    maxChunk_ = std::max(maxChunk_, size);
    return true;
}

bool MjpegAviWriter::close(std::string& err) {
    bool ok = true;
    if (f_) {
        if (total_ == 0) {
            std::fclose(f_);
            f_ = nullptr;
            std::error_code ec;
            neo2p::removeRunEntry(path_, ec);
        } else {
            ok = endPart(err);
            const uint32_t maxBytes = uint32_t(std::min(4294967295.0, double(maxChunk_) * fps_)), buffer = maxChunk_ + 8;
            const uint32_t first = uint32_t(firstPartFrames_), all = uint32_t(total_), used = uint32_t(super_.size());
            ok = ok && putAt(avihAt_ + 4, &maxBytes, 4) && putAt(avihAt_ + 16, &first, 4) && putAt(avihAt_ + 28, &buffer, 4);
            ok = ok && putAt(strhAt_ + 32, &all, 4) && putAt(strhAt_ + 36, &buffer, 4);
            ok = ok && putAt(indxAt_ + 4, &used, 4);
            for (size_t i = 0; ok && i < super_.size(); ++i) {
                const Super& entry = super_[i];
                const uint64_t at = indxAt_ + 24 + i * 16;
                ok = putAt(at, &entry.offset, 8) && putAt(at + 8, &entry.size, 4) && putAt(at + 12, &entry.duration, 4);
            }
            ok = ok && putAt(dmlhAt_, &all, 4);
            ok = std::fclose(f_) == 0 && ok;
            f_ = nullptr;
            if (!ok && err.empty()) err = "cannot finish " + path_.u8string();
        }
    }
    return ok;
}

bool MjpegAviWriter::encode(const uint32_t* rgba, int width, int height, int quality, std::vector<uint8_t>& jpeg, std::string& err, size_t byteLimit) {
    if (!rgba || width <= 0 || height <= 0 || uint64_t(width) * height > UINT32_MAX / 3)
        return err = "AVI: invalid encoder dimensions", false;
    quality = std::clamp(quality, 1, 100);
#ifdef _WIN32
    struct Apartment {
        HRESULT result = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        ~Apartment() { if (SUCCEEDED(result)) CoUninitialize(); }
    } apartment;
    // An STA caller already has a usable apartment. All interfaces stay on this thread.
    if (FAILED(apartment.result) && apartment.result != RPC_E_CHANGED_MODE)
        return err = "AVI: CoInitializeEx failed (" + std::to_string(apartment.result) + ")", false;
    ComRef<IWICImagingFactory> factory;
    HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory.ptr));
    if (FAILED(hr)) return err = "AVI: WIC factory failed (" + std::to_string(hr) + ")", false;
    std::vector<uint8_t> bgr_;
    const UINT stride = UINT(width) * 3;
    bgr_.resize(size_t(stride) * size_t(height));
    for (size_t i = 0, n = size_t(width) * size_t(height); i < n; ++i) {
        const uint32_t v = rgba[i];
        bgr_[3 * i] = uint8_t(v >> 16), bgr_[3 * i + 1] = uint8_t(v >> 8), bgr_[3 * i + 2] = uint8_t(v);
    }
    ComRef<IStream> st;
    ComRef<IWICBitmapEncoder> enc;
    ComRef<IWICBitmapFrameEncode> fr;
    ComRef<IPropertyBag2> props;
    auto check = [&](HRESULT code, const char* stage) {
        if (SUCCEEDED(code)) return true;
        err = std::string("AVI: ") + stage + " failed (" + std::to_string(code) + ")";
        return false;
    };
    if (!check(CreateStreamOnHGlobal(nullptr, TRUE, &st.ptr), "stream") ||
        !check(factory->CreateEncoder(GUID_ContainerFormatJpeg, nullptr, &enc.ptr), "encoder") ||
        !check(enc->Initialize(st.ptr, WICBitmapEncoderNoCache), "encoder initialize") ||
        !check(enc->CreateNewFrame(&fr.ptr, &props.ptr), "create frame")) return false;
    PROPBAG2 opt{};
    opt.pstrName = const_cast<LPOLESTR>(L"ImageQuality");
    VARIANT q{};
    q.vt = VT_R4; q.fltVal = float(quality) / 100.f;
    WICPixelFormatGUID pf = GUID_WICPixelFormat24bppBGR;
    if (!props.ptr) return err = "AVI: missing JPEG property bag", false;
    if (!check(props->Write(1, &opt, &q), "quality") || !check(fr->Initialize(props.ptr), "frame initialize") ||
        !check(fr->SetSize(UINT(width), UINT(height)), "frame size") || !check(fr->SetPixelFormat(&pf), "pixel format")) return false;
    if (!IsEqualGUID(pf, GUID_WICPixelFormat24bppBGR)) return err = "AVI: unsupported JPEG pixel format", false;
    STATSTG info{};
    const LARGE_INTEGER zero{};
    if (!check(fr->WritePixels(UINT(height), stride, UINT(bgr_.size()), bgr_.data()), "pixels") ||
        !check(fr->Commit(), "frame commit") || !check(enc->Commit(), "encoder commit") ||
        !check(st->Stat(&info, STATFLAG_NONAME), "stream size") || !check(st->Seek(zero, STREAM_SEEK_SET, nullptr), "rewind")) return false;
    if (info.cbSize.QuadPart > UINT32_MAX) return err = "AVI: JPEG exceeds chunk size", false;
    if (info.cbSize.QuadPart > byteLimit) throw std::bad_alloc();
    jpeg.resize(size_t(info.cbSize.QuadPart));
    ULONG got = 0;
    if (!check(st->Read(jpeg.data(), ULONG(jpeg.size()), &got), "read JPEG")) return false;
    if (got != jpeg.size()) return err = "AVI: incomplete JPEG stream", false;
    return true;
#else
    // macOS: ImageIO's JPEG (the quality as the Windows one's ImageQuality). RGB rows from R8G8B8A8.
    const size_t n = size_t(width) * size_t(height);
    std::vector<uint8_t> rgb(n * 3);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t v = rgba[i];  // 0xAABBGGRR
        rgb[3 * i] = uint8_t(v), rgb[3 * i + 1] = uint8_t(v >> 8), rgb[3 * i + 2] = uint8_t(v >> 16);
    }
    CFDataRef data = CFDataCreate(nullptr, rgb.data(), CFIndex(rgb.size()));
    CGDataProviderRef prov = data ? CGDataProviderCreateWithCFData(data) : nullptr;
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGImageRef img = cs && prov ? CGImageCreate(width, height, 8, 24, size_t(width) * 3, cs, kCGBitmapByteOrderDefault | kCGImageAlphaNone,
                                   prov, nullptr, false, kCGRenderingIntentDefault) : nullptr;
    if (cs) CGColorSpaceRelease(cs);
    if (prov) CGDataProviderRelease(prov);
    if (data) CFRelease(data);
    CFMutableDataRef out = CFDataCreateMutable(nullptr, 0);
    bool ok = false;
    if (img) {
        CGImageDestinationRef dst = out ? CGImageDestinationCreateWithData(out, CFSTR("public.jpeg"), 1, nullptr) : nullptr;
        if (dst) {
            const CGFloat q = CGFloat(quality) / 100.0;
            const void* keys[] = {kCGImageDestinationLossyCompressionQuality};
            const void* vals[] = {CFNumberCreate(nullptr, kCFNumberCGFloatType, &q)};
            CFDictionaryRef opts = vals[0] ? CFDictionaryCreate(nullptr, keys, vals, 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks) : nullptr;
            if (opts) {
                CGImageDestinationAddImage(dst, img, opts);
                ok = CGImageDestinationFinalize(dst);
                CFRelease(opts);
            }
            if (vals[0]) CFRelease(vals[0]);
            CFRelease(dst);
        }
        CGImageRelease(img);
    }
    try {
        if (ok && size_t(CFDataGetLength(out)) > byteLimit) throw std::bad_alloc();
        if (ok) jpeg.assign(reinterpret_cast<const uint8_t*>(CFDataGetBytePtr(out)), reinterpret_cast<const uint8_t*>(CFDataGetBytePtr(out)) + CFDataGetLength(out)); }
    catch (...) { CFRelease(out); throw; }
    if (out) CFRelease(out);
    if (!ok) err = "AVI: the JPEG encoder failed";
    return ok;
#endif
}

}  // namespace neo2p::core
