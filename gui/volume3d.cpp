// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "volume3d.h"

#ifdef _WIN32
#include <d3dcompiler.h>
#include <dxgi1_4.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <thread>

#include "gui_dx11.h"
#include "plain_tiff.h"

namespace neo2p::core::vol {

namespace {

constexpr double kFwhmPerSigma = 2.3548200450309493;  // 2 sqrt(2 ln 2)
constexpr int kMaxTextureSide = 2048;                 // a 3D texture's side (feature level 10 / 11)

template <class F>
void parallelFor(int n, F f) {
    const int threads = std::max(1, std::min(n, int(std::thread::hardware_concurrency())));
    std::atomic<int> next{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([&] {
            for (int i; (i = next++) < n;) f(i);
        });
    for (auto& t : pool) t.join();
}

std::vector<float> gaussKernel(double sigma) {
    const int r = std::max(1, int(std::ceil(3 * sigma)));
    std::vector<float> k(size_t(2 * r + 1));
    double s = 0;
    for (int i = -r; i <= r; ++i) s += k[size_t(i + r)] = float(std::exp(-0.5 * i * i / (sigma * sigma)));
    for (float& v : k) v = float(v / s);
    return k;
}

// One axis of a separable Gaussian blur, src -> dst ([z][y][x]); the edges repeated.
void blurAxis(const float* src, float* dst, int nx, int ny, int nz, int axis, const std::vector<float>& k) {
    const int r = int(k.size() / 2);
    const int len = axis == 0 ? nx : axis == 1 ? ny : nz;
    const size_t stride = axis == 0 ? 1 : axis == 1 ? size_t(nx) : size_t(nx) * ny;
    const int lines = axis == 0 ? ny * nz : axis == 1 ? nx * nz : nx * ny;
    parallelFor(lines, [&](int line) {
        size_t base;
        if (axis == 0) base = size_t(line) * nx;
        else if (axis == 1) base = size_t(line / nx) * nx * ny + size_t(line % nx);
        else base = size_t(line);
        for (int i = 0; i < len; ++i) {
            float s = 0;
            for (int j = -r; j <= r; ++j) s += k[size_t(j + r)] * src[base + size_t(std::clamp(i + j, 0, len - 1)) * stride];
            dst[base + size_t(i) * stride] = s;
        }
    });
}

// The 3D Gaussian (sigma per axis, voxels; an axis under 0.25 voxel is left alone): src -> dst, tmp
// as scratch (src may be dst: the first pass never writes dst).
void blur3(const float* src, float* dst, float* tmp, int nx, int ny, int nz, const double sigma[3]) {
    const size_t n = size_t(nx) * ny * nz;
    const float* from = src;
    for (int axis = 0; axis < 3; ++axis) {
        if (sigma[axis] < 0.25) continue;
        float* to = from == tmp ? dst : tmp;
        blurAxis(from, to, nx, ny, nz, axis, gaussKernel(sigma[axis]));
        from = to;
    }
    if (from != dst) std::memcpy(dst, from, n * sizeof(float));
}

float percentile(const float* d, size_t n, double q) {
    if (n == 0) return 0;
    const size_t step = std::max<size_t>(1, n / (1u << 20));
    std::vector<float> s;
    s.reserve(n / step + 1);
    for (size_t i = 0; i < n; i += step) s.push_back(d[i]);
    const size_t k = std::min(s.size() - 1, size_t(q * double(s.size() - 1)));
    std::nth_element(s.begin(), s.begin() + long(k), s.end());
    return s[k];
}

}  // namespace

#ifdef _WIN32
MemoryInfo memoryInfo(const Renderer* r) {
    MemoryInfo m;
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) m.ramFree = ms.ullAvailPhys;
    ID3D11Device* dev = gui::device();
    if (!dev) return m;
    IDXGIDevice* dd = nullptr;
    IDXGIAdapter* ad = nullptr;
    IDXGIAdapter3* a3 = nullptr;
    if (SUCCEEDED(dev->QueryInterface(__uuidof(IDXGIDevice), reinterpret_cast<void**>(&dd))) && SUCCEEDED(dd->GetAdapter(&ad))) {
        DXGI_QUERY_VIDEO_MEMORY_INFO vi{};
        DXGI_ADAPTER_DESC d{};
        if (SUCCEEDED(ad->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&a3))) &&
            SUCCEEDED(a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vi)))
            m.gpuFree = vi.Budget > vi.CurrentUsage ? vi.Budget - vi.CurrentUsage : 0;
        else if (SUCCEEDED(ad->GetDesc(&d)))
            m.gpuFree = d.DedicatedVideoMemory / 2;  // no budget query (before Windows 10): half of it
    }
    if (a3) a3->Release();
    if (ad) ad->Release();
    if (dd) dd->Release();
    if (r && m.gpuFree) m.gpuFree += r->textureBytes();
    return m;
}

#endif  // _WIN32
size_t maxVoxels(const MemoryInfo& m, int channels, bool deconvolve) {
    const double nch = std::clamp(channels, 1, 2);
    const double cpu = 6 * nch + (deconvolve ? 12 : 0);
    double v = m.ramFree ? 0.5 * double(m.ramFree) / cpu : 64e6;
    if (m.gpuFree) v = std::min(v, 0.6 * double(m.gpuFree) / (2 * nch));
    return size_t(std::clamp(v, 4e6, 8e9));
}

void psfFwhm(const Optics& o, double& lateralUm, double& axialUm) {
    const double s2 = std::sqrt(2.0), na = std::max(0.05, std::min(o.na, o.n * 0.999));
    const double wxy = na > 0.7 ? 0.325 * o.lambdaUm / (s2 * std::pow(na, 0.91)) : 0.320 * o.lambdaUm / (s2 * na);
    const double wz = 0.532 * o.lambdaUm / s2 / (o.n - std::sqrt(o.n * o.n - na * na));
    // exp(-2 r^2 / w^2): sigma = w / 2
    lateralUm = wxy / 2 * kFwhmPerSigma;
    axialUm = wz / 2 * kFwhmPerSigma;
}

bool build(const std::vector<Plane>& planes, double umX, double umY, double umZ, BuildOptions o, Volume& out,
           const std::atomic<bool>& cancel, std::atomic<float>& progress, std::string& err) {
    progress = 0;
    if (planes.size() < 2) return err = "a volume needs 2 Z steps or more", false;
    const int W = planes[0].width, H = planes[0].height, Z = int(planes.size());
    const int nch = std::min(planes[0].channels, 2);
    for (const Plane& p : planes)
        if (p.width != W || p.height != H || p.channels < nch || p.pixels.size() < size_t(W) * H * size_t(nch))
            return err = "the Z steps differ in size", false;
    if (W < 2 || H < 2 || nch < 1) return err = "empty planes", false;
    o.bin = std::max(1, o.bin);
    o.zUp = std::clamp(o.zUp, 1, 16);
    const int askedBin = o.bin, askedUp = o.zUp;
    // Small enough: per channel at most maxVoxels, each side within a 3D texture's.
    auto nzFor = [&](int up) { return (Z - 1) * up + 1; };
    while (nzFor(o.zUp) > kMaxTextureSide && o.zUp > 1) --o.zUp;
    while ((W / o.bin > kMaxTextureSide || H / o.bin > kMaxTextureSide ||
            size_t(W / o.bin) * size_t(H / o.bin) * size_t(nzFor(o.zUp)) > o.maxVoxels) && o.bin < 64)
        o.bin *= 2;
    const int nx = W / o.bin, ny = H / o.bin, nz = nzFor(o.zUp);
    if (nx < 2 || ny < 2) return err = "too small after binning", false;
    out = Volume{};
    out.nx = nx, out.ny = ny, out.nz = nz, out.nch = nch;
    out.vx = umX * o.bin, out.vy = umY * o.bin, out.vz = umZ / o.zUp;
    out.bin = o.bin, out.zUp = o.zUp;
    const size_t vox = size_t(nx) * ny * nz, px = size_t(nx) * ny;
    out.data.assign(vox * size_t(nch), 0.f);

    const int phases = nch * (o.deconvolve ? 2 + o.iterations : 2);
    int phase = 0;
    auto step = [&] { progress = float(++phase) / float(phases); };
    for (int c = 0; c < nch; ++c) {
        // The steps binned (mean), above the AD zero.
        std::vector<float> steps(size_t(Z) * px);
        parallelFor(Z, [&](int z) {
            const int16_t* src = planes[size_t(z)].pixels.data() + size_t(c) * W * H;
            float* dst = steps.data() + size_t(z) * px;
            const float norm = 1.f / float(o.bin * o.bin);
            for (int y = 0; y < ny; ++y)
                for (int x = 0; x < nx; ++x) {
                    float s = 0;
                    for (int j = 0; j < o.bin; ++j)
                        for (int i = 0; i < o.bin; ++i) s += float(src[size_t(y * o.bin + j) * W + size_t(x * o.bin + i)]);
                    dst[size_t(y) * nx + x] = std::max(0.f, s * norm - float(o.adZero));
                }
        });
        if (cancel) return err = "cancelled", false;
        step();
        // Along Z: Catmull-Rom between the steps (zUp planes per step), never below 0.
        float* vol = out.data.data() + size_t(c) * vox;
        parallelFor(nz, [&](int zz) {
            const double s = double(zz) / o.zUp;
            const int i = std::min(int(s), Z - 1);
            const float t = float(s - i);
            auto at = [&](int k) { return steps.data() + size_t(std::clamp(k, 0, Z - 1)) * px; };
            const float *p0 = at(i - 1), *p1 = at(i), *p2 = at(i + 1), *p3 = at(i + 2);
            float* d = vol + size_t(zz) * px;
            if (t == 0.f) {
                std::memcpy(d, p1, px * sizeof(float));
                return;
            }
            const float t2 = t * t, t3 = t2 * t;
            const float a = -0.5f * t3 + t2 - 0.5f * t, b = 1.5f * t3 - 2.5f * t2 + 1, cc = -1.5f * t3 + 2 * t2 + 0.5f * t,
                        e = 0.5f * t3 - 0.5f * t2;
            for (size_t k = 0; k < px; ++k) d[k] = std::max(0.f, a * p0[k] + b * p1[k] + cc * p2[k] + e * p3[k]);
        });
        if (cancel) return err = "cancelled", false;
        step();
        // Richardson-Lucy with the Gaussian PSF (symmetric: its own mirror).
        if (o.deconvolve && o.iterations > 0) {
            const double sigma[3] = {o.fwhmXyUm / kFwhmPerSigma / out.vx, o.fwhmXyUm / kFwhmPerSigma / out.vy,
                                     o.fwhmZUm / kFwhmPerSigma / out.vz};
            std::vector<float> data(vol, vol + vox), b(vox), tmp(vox);
            float* est = vol;
            for (size_t k = 0; k < vox; ++k) est[k] = std::max(est[k], 1e-3f);
            for (int it = 0; it < o.iterations; ++it) {
                blur3(est, b.data(), tmp.data(), nx, ny, nz, sigma);
                parallelFor(nz, [&](int z) {
                    for (size_t k = size_t(z) * px, e = k + px; k < e; ++k) b[k] = data[k] / std::max(b[k], 1e-3f);
                });
                blur3(b.data(), b.data(), tmp.data(), nx, ny, nz, sigma);
                parallelFor(nz, [&](int z) {
                    for (size_t k = size_t(z) * px, e = k + px; k < e; ++k) est[k] *= b[k];
                });
                if (cancel) return err = "cancelled", false;
                step();
            }
        }
        out.top[size_t(c)] = std::max(1.f, percentile(vol, vox, 0.9999));
        out.p95[size_t(c)] = percentile(vol, vox, 0.95);
    }
    char note[256];
    std::snprintf(note, sizeof(note), "%d x %d x %d voxels (%.2f x %.2f x %.2f um), x/y binned %d, Z x%d (Catmull-Rom)%s", nx, ny, nz,
                  out.vx, out.vy, out.vz, o.bin, o.zUp,
                  o.deconvolve ? (", Richardson-Lucy " + std::to_string(o.iterations) + " iterations").c_str() : "");
    out.note = note;
    if (o.deconvolve) {
        char d[96];
        std::snprintf(d, sizeof(d), " (PSF FWHM %.2f / %.2f um)", o.fwhmXyUm, o.fwhmZUm);
        out.note += d;
    }
    out.reduced = o.bin != askedBin || o.zUp != askedUp;
    if (out.reduced) {
        char d[160];
        std::snprintf(d, sizeof(d), "; binned %d instead of %d, Z x%d instead of x%d (memory: at most %.0f M voxels per channel, or a side over %d)",
                      o.bin, askedBin, o.zUp, askedUp, double(o.maxVoxels) / 1e6, kMaxTextureSide);
        out.note += d;
    }
    progress = 1;
    return true;
}

bool saveTiff(const Volume& v, const std::wstring& path, std::string& err) {
    PlainTiffWriter w;
    PlainTiffWriter::Layout l;
    l.width = v.nx, l.height = v.ny, l.channels = v.nch, l.slices = v.nz, l.frames = 1;
    l.umPerPxX = v.vx, l.umPerPxY = v.vy, l.sliceUm = v.vz;
    if (!w.open(std::filesystem::path(path), l, err)) return false;
    const size_t px = size_t(v.nx) * v.ny, vox = px * size_t(v.nz);
    std::vector<uint16_t> page(px);
    for (int c = 0; c < v.nch; ++c)
        for (int z = 0; z < v.nz; ++z) {
            const float* s = v.data.data() + size_t(c) * vox + size_t(z) * px;
            for (size_t k = 0; k < px; ++k) page[k] = uint16_t(std::clamp(std::lround(s[k]), 0l, 65535l));
            if (!w.writePage(w.pageIndex(c, z, 0), page.data(), err)) return false;
        }
    return w.close(v.nz, err);
}

// ------------------------------------------------------------------ the renderer

namespace {

#ifdef _WIN32
// Orthographic rays through the volume (x right, y down, z deeper; the 2D image's axes at 0, 0).
const char* kShader = R"(
cbuffer P : register(b0) {
    float4 r0, r1, r2;  // camera -> volume rotation, by rows
    float4 ext;         // xyz: the volume's extent (um), w: samples per ray
    float4 view;        // x, y: half the view (um); z, w: pan (um)
    float4 lo, hi;      // xy: each channel's window (texture units)
    float4 c0, c1;      // each channel's colour, a: shown
    float4 misc;        // x: mode, y: opacity
};
Texture3D<float2> vol : register(t0);
SamplerState smp : register(s0);
struct V { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
V vs(uint id : SV_VertexID) {
    V o;
    float2 uv = float2((id << 1) & 2, id & 2);
    o.uv = uv;
    o.pos = float4(uv.x * 2 - 1, 1 - uv.y * 2, 0, 1);
    return o;
}
float3 depthColour(float t) {  // shallow blue -> cyan -> green -> yellow -> deep red
    float h = 0.66 * (1 - saturate(t));
    float3 k = saturate(abs(frac(h + float3(1, 2.0 / 3, 1.0 / 3)) * 6 - 3) - 1);
    return k;
}
float4 ps(V i) : SV_Target {
    float3 bg = float3(0.035, 0.04, 0.05);
    float3 o = float3((i.uv.x * 2 - 1) * view.x + view.z, (i.uv.y * 2 - 1) * view.y + view.w, 0);
    float3 ov = float3(dot(r0.xyz, o), dot(r1.xyz, o), dot(r2.xyz, o));
    float3 dv = float3(r0.z, r1.z, r2.z);
    float3 dsafe = float3(abs(dv.x) > 1e-6 ? dv.x : 1e-6, abs(dv.y) > 1e-6 ? dv.y : 1e-6, abs(dv.z) > 1e-6 ? dv.z : 1e-6);
    float3 h = ext.xyz * 0.5;
    float3 ta = (-h - ov) / dsafe, tb = (h - ov) / dsafe;
    float3 t0 = min(ta, tb), t1 = max(ta, tb);
    float tn = max(max(t0.x, t0.y), t0.z), tf = min(min(t1.x, t1.y), t1.z);
    if (tf <= tn) return float4(bg, 1);
    int n = max(1, (int)ext.w);
    float dt = (tf - tn) / n;
    int mode = (int)misc.x;
    float2 range = max(hi.xy - lo.xy, 1e-6);
    float2 m = 0;
    float dep = 0;
    float3 acc = 0;
    float alpha = 0;
    [loop] for (int k = 0; k < n; ++k) {
        float3 p = ov + dv * (tn + (k + 0.5) * dt);
        float3 uvw = p / ext.xyz + 0.5;
        float2 v = vol.SampleLevel(smp, uvw, 0);
        if (mode == 2) {
            float2 c = saturate((v - lo.xy) / range) * float2(c0.a, c1.a);
            float s = max(c.x, c.y);
            if (s > 0) {
                float a = saturate(misc.y * s);
                float3 e = (c0.rgb * c.x + c1.rgb * c.y) / s;
                acc += (1 - alpha) * a * e;
                alpha += (1 - alpha) * a;
                if (alpha > 0.985) break;
            }
        } else {
            if (v.x > m.x) { m.x = v.x; dep = uvw.z; }
            m.y = max(m.y, v.y);
        }
    }
    float3 col;
    if (mode == 2) {
        col = acc + (1 - alpha) * bg;
    } else {
        float2 c = saturate((m - lo.xy) / range) * float2(c0.a, c1.a);
        col = (mode == 1 ? depthColour(dep) : c0.rgb) * c.x + c1.rgb * c.y;
        col += bg * (1 - saturate(max(c.x, c.y)));
    }
    return float4(saturate(col), 1);
}
)";

#endif  // _WIN32
struct Constants {
    float r[3][4];
    float ext[4], view[4], lo[4], hi[4], c0[4], c1[4], misc[4];
};

void rotation(const ViewParams& p, float m[3][3]) {  // volume -> screen
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) m[i][j] = p.rot[size_t(i * 3 + j)];
}

void setRotation(ViewParams& p, const float m[3][3]) {
    // Gram-Schmidt on the rows, so turns never shear it.
    float r[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) r[i][j] = m[i][j];
    auto norm = [](float* v) {
        const float n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        for (int k = 0; k < 3; ++k) v[k] /= std::max(n, 1e-9f);
    };
    norm(r[0]);
    const float d = r[1][0] * r[0][0] + r[1][1] * r[0][1] + r[1][2] * r[0][2];
    for (int k = 0; k < 3; ++k) r[1][k] -= d * r[0][k];
    norm(r[1]);
    r[2][0] = r[0][1] * r[1][2] - r[0][2] * r[1][1];
    r[2][1] = r[0][2] * r[1][0] - r[0][0] * r[1][2];
    r[2][2] = r[0][0] * r[1][1] - r[0][1] * r[1][0];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) p.rot[size_t(i * 3 + j)] = r[i][j];
}

template <class T>
void releaseCom(T*& p) {
    if (p) p->Release(), p = nullptr;
}

}  // namespace

void turn(ViewParams& p, float aboutX, float aboutY) {
    float m[3][3], out[3][3];
    rotation(p, m);
    const float cx = std::cos(aboutX), sx = std::sin(aboutX), cy = std::cos(aboutY), sy = std::sin(aboutY);
    const float rx[3][3] = {{1, 0, 0}, {0, cx, -sx}, {0, sx, cx}};
    const float ry[3][3] = {{cy, 0, sy}, {0, 1, 0}, {-sy, 0, cy}};
    float t[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            t[i][j] = 0;
            for (int k = 0; k < 3; ++k) t[i][j] += rx[i][k] * ry[k][j];
        }
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            out[i][j] = 0;
            for (int k = 0; k < 3; ++k) out[i][j] += t[i][k] * m[k][j];
        }
    setRotation(p, out);
}

void preset(ViewParams& p, Preset which) {
    // Rows: where the volume's x, y, z go on the screen (x right, y down, z into it).
    static const float top[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    static const float front[3][3] = {{1, 0, 0}, {0, 0, 1}, {0, -1, 0}};  // x across, depth down (seen from -y)
    static const float side[3][3] = {{0, 1, 0}, {0, 0, 1}, {1, 0, 0}};    // y across, depth down (seen from +x)
    switch (which) {
    case Preset::top: setRotation(p, top); break;
    case Preset::front: setRotation(p, front); break;
    case Preset::side: setRotation(p, side); break;
    case Preset::oblique:
        setRotation(p, front);
        turn(p, 0.45f, 0);
        turn(p, 0, -0.6f);
        break;
    }
    p.panX = p.panY = 0;
}

void Renderer::extents(const ViewParams& p, float e[3]) const {
    e[0] = float(nx_ * vx_), e[1] = float(ny_ * vy_), e[2] = float(std::max(1, nz_ - 1) * vz_ * p.zScale);
}

float Renderer::pxPerUm(int w, int h, const ViewParams& p) const {
    float e[3];
    extents(p, e);
    const float d = std::sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
    return std::max(1e-6f, p.zoom * float(std::min(w, h)) / std::max(d, 1e-3f));
}

std::array<std::array<float, 2>, 8> Renderer::corners(int w, int h, const ViewParams& p) const {
    float m[3][3], e[3];
    rotation(p, m);
    extents(p, e);
    const float k = pxPerUm(w, h, p);
    std::array<std::array<float, 2>, 8> out{};
    for (int i = 0; i < 8; ++i) {
        const float c[3] = {(i & 1 ? 0.5f : -0.5f) * e[0], (i & 2 ? 0.5f : -0.5f) * e[1], (i & 4 ? 0.5f : -0.5f) * e[2]};
        const float x = m[0][0] * c[0] + m[0][1] * c[1] + m[0][2] * c[2], y = m[1][0] * c[0] + m[1][1] * c[1] + m[1][2] * c[2];
        out[size_t(i)] = {float(w) / 2 + (x - p.panX) * k, float(h) / 2 + (y - p.panY) * k};
    }
    return out;
}

#ifdef _WIN32
Renderer::~Renderer() { release(); }

void Renderer::release() {
    releaseCom(vs_), releaseCom(ps_), releaseCom(cb_), releaseCom(samp_), releaseCom(rs_);
    releaseCom(srv3_), releaseCom(tex3_), releaseCom(srv2_), releaseCom(rtv_), releaseCom(target_);
    tw_ = th_ = 0;
    lastKey_.clear();
}

bool Renderer::init(std::string& err) {
    if (vs_) return true;
    if (initFailed_) return err = "3D drawing is not available (shaders)", false;
    ID3D11Device* dev = gui::device();
    if (!dev) return err = "no Direct3D device", false;
    auto compile = [&](const char* entry, const char* target, ID3DBlob** out) {
        ID3DBlob* errors = nullptr;
        const HRESULT hr = D3DCompile(kShader, std::strlen(kShader), "volume3d", nullptr, nullptr, entry, target,
                                      D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, out, &errors);
        if (FAILED(hr)) {
            err = std::string("shader ") + entry + ": " + (errors ? static_cast<const char*>(errors->GetBufferPointer()) : "compile failed");
            if (errors) errors->Release();
            return false;
        }
        if (errors) errors->Release();
        return true;
    };
    ID3DBlob *vb = nullptr, *pb = nullptr;
    bool ok = compile("vs", "vs_4_0", &vb) && compile("ps", "ps_4_0", &pb);
    ok = ok && SUCCEEDED(dev->CreateVertexShader(vb->GetBufferPointer(), vb->GetBufferSize(), nullptr, &vs_)) &&
         SUCCEEDED(dev->CreatePixelShader(pb->GetBufferPointer(), pb->GetBufferSize(), nullptr, &ps_));
    if (vb) vb->Release();
    if (pb) pb->Release();
    if (ok) {
        D3D11_BUFFER_DESC bd{};
        bd.ByteWidth = sizeof(Constants);
        bd.Usage = D3D11_USAGE_DYNAMIC;
        bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        D3D11_SAMPLER_DESC sd{};
        sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        sd.MaxLOD = D3D11_FLOAT32_MAX;
        D3D11_RASTERIZER_DESC rd{};
        rd.FillMode = D3D11_FILL_SOLID;
        rd.CullMode = D3D11_CULL_NONE;
        rd.DepthClipEnable = TRUE;
        ok = SUCCEEDED(dev->CreateBuffer(&bd, nullptr, &cb_)) && SUCCEEDED(dev->CreateSamplerState(&sd, &samp_)) &&
             SUCCEEDED(dev->CreateRasterizerState(&rd, &rs_));
        if (!ok) err = "Direct3D states";
    }
    if (!ok) {
        initFailed_ = true;
        releaseCom(vs_), releaseCom(ps_), releaseCom(cb_), releaseCom(samp_), releaseCom(rs_);
    }
    return ok;
}

bool Renderer::upload(const Volume& v, std::string& err) {
    if (!init(err)) return false;
    releaseCom(srv3_), releaseCom(tex3_);
    lastKey_.clear();
    const int nch = std::min(v.nch, 2);
    const size_t vox = size_t(v.nx) * v.ny * v.nz;
    std::vector<uint16_t> texels(vox * size_t(nch));
    for (int c = 0; c < nch; ++c) {
        const float* s = v.data.data() + size_t(c) * vox;
        const float k = 65535.f / v.top[size_t(c)];
        for (size_t i = 0; i < vox; ++i) texels[i * size_t(nch) + size_t(c)] = uint16_t(std::min(65535.f, s[i] * k + 0.5f));
        scale_[c] = v.top[size_t(c)];
    }
    D3D11_TEXTURE3D_DESC td{};
    td.Width = UINT(v.nx), td.Height = UINT(v.ny), td.Depth = UINT(v.nz);
    td.MipLevels = 1;
    td.Format = nch == 2 ? DXGI_FORMAT_R16G16_UNORM : DXGI_FORMAT_R16_UNORM;
    td.Usage = D3D11_USAGE_IMMUTABLE;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    D3D11_SUBRESOURCE_DATA init{};
    init.pSysMem = texels.data();
    init.SysMemPitch = UINT(v.nx * nch * 2);
    init.SysMemSlicePitch = UINT(size_t(v.nx) * v.ny * size_t(nch) * 2);
    ID3D11Device* dev = gui::device();
    if (FAILED(dev->CreateTexture3D(&td, &init, &tex3_)) || FAILED(dev->CreateShaderResourceView(tex3_, nullptr, &srv3_))) {
        releaseCom(srv3_), releaseCom(tex3_);
        return err = "the volume does not fit on the GPU (bin more)", false;
    }
    nx_ = v.nx, ny_ = v.ny, nz_ = v.nz, nch_ = nch;
    vx_ = v.vx, vy_ = v.vy, vz_ = v.vz;
    return true;
}

void* Renderer::render(int w, int h, const ViewParams& p, std::string& err) {
    if (!srv3_ || w < 2 || h < 2) return nullptr;
    ID3D11Device* dev = gui::device();
    ID3D11DeviceContext* ctx = gui::context();
    if (w != tw_ || h != th_ || !target_) {
        releaseCom(srv2_), releaseCom(rtv_), releaseCom(target_);
        D3D11_TEXTURE2D_DESC td{};
        td.Width = UINT(w), td.Height = UINT(h), td.MipLevels = 1, td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
        if (FAILED(dev->CreateTexture2D(&td, nullptr, &target_)) || FAILED(dev->CreateRenderTargetView(target_, nullptr, &rtv_)) ||
            FAILED(dev->CreateShaderResourceView(target_, nullptr, &srv2_))) {
            releaseCom(srv2_), releaseCom(rtv_), releaseCom(target_);
            err = "render target";
            return nullptr;
        }
        tw_ = w, th_ = h;
        lastKey_.clear();
    }
    char key[512];
    std::snprintf(key, sizeof(key), "%d %d %g %g %g %g %g %g %g %g %g %g %g %g %g %d %g %g %g %g %g %d %d %g %g %g %g %g %g %g", w, h,
                  p.rot[0], p.rot[1], p.rot[2], p.rot[3], p.rot[4], p.rot[5], p.rot[6], p.rot[7], p.rot[8], p.zoom, p.panX, p.panY,
                  p.zScale, p.mode, p.opacity, p.lo[0], p.lo[1], p.hi[0], p.hi[1], int(p.on[0]), int(p.on[1]), p.colour[0][0],
                  p.colour[0][1], p.colour[0][2], p.colour[1][0], p.colour[1][1], p.colour[1][2], p.quality);
    if (lastKey_ == key) return srv2_;
    lastKey_ = key;

    float m[3][3], e[3];
    rotation(p, m);
    extents(p, e);
    const float k = pxPerUm(w, h, p);
    Constants c{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) c.r[i][j] = m[j][i];  // the inverse: the transpose
    const float vmax = float(std::max({nx_, ny_, int(nz_ * std::max(1.f, p.zScale))}));
    c.ext[0] = e[0], c.ext[1] = e[1], c.ext[2] = std::max(e[2], 1e-3f), c.ext[3] = std::clamp(vmax * p.quality, 32.f, 2048.f);
    c.view[0] = float(w) / 2 / k, c.view[1] = float(h) / 2 / k, c.view[2] = p.panX, c.view[3] = p.panY;
    for (int ch = 0; ch < 2; ++ch) {
        const float s = ch < nch_ ? scale_[ch] : 1.f;
        c.lo[ch] = p.lo[size_t(ch)] / s, c.hi[ch] = p.hi[size_t(ch)] / s;
    }
    c.c0[0] = p.colour[0][0], c.c0[1] = p.colour[0][1], c.c0[2] = p.colour[0][2], c.c0[3] = p.on[0] ? 1.f : 0.f;
    c.c1[0] = p.colour[1][0], c.c1[1] = p.colour[1][1], c.c1[2] = p.colour[1][2], c.c1[3] = p.on[1] && nch_ > 1 ? 1.f : 0.f;
    c.misc[0] = float(p.mode), c.misc[1] = p.opacity;
    D3D11_MAPPED_SUBRESOURCE ms;
    if (FAILED(ctx->Map(cb_, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) {
        err = "constants";
        return nullptr;
    }
    std::memcpy(ms.pData, &c, sizeof(c));
    ctx->Unmap(cb_, 0);

    D3D11_VIEWPORT vp{0, 0, float(w), float(h), 0, 1};
    ctx->OMSetRenderTargets(1, &rtv_, nullptr);
    ctx->OMSetBlendState(nullptr, nullptr, 0xffffffff);
    ctx->OMSetDepthStencilState(nullptr, 0);
    ctx->RSSetViewports(1, &vp);
    ctx->RSSetState(rs_);
    ctx->IASetInputLayout(nullptr);
    ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx->VSSetShader(vs_, nullptr, 0);
    ctx->GSSetShader(nullptr, nullptr, 0);
    ctx->PSSetShader(ps_, nullptr, 0);
    ctx->PSSetConstantBuffers(0, 1, &cb_);
    ctx->PSSetShaderResources(0, 1, &srv3_);
    ctx->PSSetSamplers(0, 1, &samp_);
    ctx->Draw(3, 0);
    ID3D11ShaderResourceView* none = nullptr;
    ctx->PSSetShaderResources(0, 1, &none);
    ctx->OMSetRenderTargets(0, nullptr, nullptr);
    return srv2_;
}

#endif  // _WIN32
}  // namespace neo2p::core::vol
