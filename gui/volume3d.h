// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// 3D volume reconstruction for the viewer: a Z stack (or a tiling's mosaic, step
// by step) made into a volume on the CPU and drawn by ray marching on the GPU (Direct3D 11).
//
// Building (build(), on a worker thread): the planes' values above the AD zero, binned in x / y, the
// steps resampled finer along Z (Catmull-Rom; Z is sampled far more coarsely than x / y), and
// optionally deconvolved (Richardson-Lucy with a Gaussian PSF: by default the two-photon PSF of the
// objective, psfFwhm()). Drawing (Renderer): maximum intensity projection, the projection coloured by
// depth, or front-to-back compositing, orthographic, from any angle.
#pragma once

#ifdef _WIN32
#include <d3d11.h>
#endif

#include <array>
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace neo2p::core::vol {

// The objective and the excitation (rig.yaml objective.na; water n = 1.333; the laser's wavelength).
struct Optics {
    double na = 0.8, n = 1.333, lambdaUm = 1.04;
};
// The two-photon excitation PSF as a Gaussian (Zipfel, Williams & Webb 2003, Nat Biotechnol 21:1369):
// 1/e radii w_xy = 0.325 lambda / (sqrt(2) NA^0.91) (NA > 0.7; 0.320 lambda / (sqrt(2) NA) below),
// w_z = 0.532 lambda / sqrt(2) / (n - sqrt(n^2 - NA^2)); full widths at half maximum, um. A
// diffraction-limited focus: in tissue (aberrations, an underfilled back aperture) it is wider.
void psfFwhm(const Optics& o, double& lateralUm, double& axialUm);

// One step's image: [channel][y][x] raw AD values.
struct Plane {
    int width = 0, height = 0, channels = 0;
    std::vector<int16_t> pixels;
};

struct BuildOptions {
    int bin = 1;           // x / y binning (1, 2, 4, ...); raised if the volume would be too large
    int zUp = 4;           // planes per recorded step after resampling (1 = as recorded)
    bool deconvolve = false;
    int iterations = 10;   // Richardson-Lucy
    double fwhmXyUm = 0.6, fwhmZUm = 2.0;  // the PSF
    double adZero = 8192;  // subtracted (values below it count as 0)
    size_t maxVoxels = 64u << 20;  // per channel
};

struct Volume {
    int nx = 0, ny = 0, nz = 0, nch = 0;
    double vx = 1, vy = 1, vz = 1;  // voxel size, um
    std::vector<float> data;        // [ch][z][y][x], AD above the zero
    std::array<float, 4> top{};     // each channel's 99.99th percentile (the texture's full scale)
    std::array<float, 4> p95{};     // and 95th (a starting window's bottom)
    int bin = 1, zUp = 1;           // as built (bin raised from the asked one when the memory was short)
    bool reduced = false;           // bin or zUp not as asked
    std::string note;               // what was done
};

// planes[z]: the recording's steps; umX / umY / umZ: the pixel size and the step. False + err when
// cancelled or nothing to build. progress: 0 .. 1.
bool build(const std::vector<Plane>& planes, double umX, double umY, double umZ, BuildOptions o, Volume& out,
           const std::atomic<bool>& cancel, std::atomic<float>& progress, std::string& err);

// The volume as an ImageJ hyperstack TIFF (uint16, the values above the AD zero, um spacing).
bool saveTiff(const Volume& v, const std::wstring& path, std::string& err);

class Renderer;
// The memory a volume may take (from what is free, not a fixed number): the free
// physical memory, and the GPU's free local memory (its DXGI budget less what is in use; with a
// renderer, its current volume counts as free: it is replaced). 0 = not known.
struct MemoryInfo {
    uint64_t ramFree = 0, gpuFree = 0;  // bytes
};
MemoryInfo memoryInfo(const Renderer* r);
// The most voxels per channel a build may make: half the free memory for building (4 bytes per voxel
// and channel, 2 more while the texture is made, and 12 for Richardson-Lucy's working copies), and
// 60 % of the GPU's for the texture (2 bytes per voxel and channel). At least 4 M.
size_t maxVoxels(const MemoryInfo& m, int channels, bool deconvolve);

struct ViewParams {
    // Volume -> screen rotation, by rows (screen x right, y down, z into the screen); the identity
    // looks down Z as the 2D image is seen.
    std::array<float, 9> rot{1, 0, 0, 0, 1, 0, 0, 0, 1};
    float zoom = 1;                 // 1 = the whole volume fits
    float panX = 0, panY = 0;       // um, on screen
    float zScale = 1;               // Z drawn this many times longer (1 = true proportions)
    int mode = 0;                   // 0 maximum intensity, 1 maximum coloured by depth, 2 compositing
    float opacity = 0.05f;          // compositing: per unit of the window, per voxel
    std::array<float, 2> lo{0, 0}, hi{1, 1};  // each channel's window, in the volume's values (AD above zero)
    std::array<std::array<float, 3>, 2> colour{{{1, 0.3f, 1}, {0.2f, 1, 0.5f}}};
    std::array<bool, 2> on{true, true};
    float quality = 1.5f;           // samples per voxel along a ray
};

// The view turned about the screen's x and y axes (radians; a drag), and the standard views.
void turn(ViewParams& p, float aboutX, float aboutY);
enum class Preset { top, front, side, oblique };
void preset(ViewParams& p, Preset which);

class Renderer {
public:
    ~Renderer();
    bool upload(const Volume& v, std::string& err);  // the texture (the first two channels)
#ifdef _WIN32
    bool ready() const { return srv3_ != nullptr; }
#else
    bool ready() const;  // volume3d_metal.mm: a volume is on the GPU
#endif
    uint64_t textureBytes() const { return ready() ? uint64_t(nx_) * ny_ * nz_ * nch_ * 2 : 0; }
    // Draws into a w x h texture (when the view or size changed); the SRV for ImGui::Image.
    void* render(int w, int h, const ViewParams& p, std::string& err);
    // The volume's corners on that w x h image (pixels), for the box drawn over it, and the scale (px per um).
    std::array<std::array<float, 2>, 8> corners(int w, int h, const ViewParams& p) const;
    float pxPerUm(int w, int h, const ViewParams& p) const;
    void release();

private:
    bool init(std::string& err);
    void extents(const ViewParams& p, float e[3]) const;
#ifdef _WIN32
    ID3D11VertexShader* vs_ = nullptr;
    ID3D11PixelShader* ps_ = nullptr;
    ID3D11Buffer* cb_ = nullptr;
    ID3D11SamplerState* samp_ = nullptr;
    ID3D11RasterizerState* rs_ = nullptr;
    ID3D11Texture3D* tex3_ = nullptr;
    ID3D11ShaderResourceView* srv3_ = nullptr;
    ID3D11Texture2D* target_ = nullptr;
    ID3D11RenderTargetView* rtv_ = nullptr;
    ID3D11ShaderResourceView* srv2_ = nullptr;
#else
public:
    struct MetalState;              // volume3d_metal.mm: the device, the textures, the pipeline
private:
    MetalState* mtl_ = nullptr;
#endif
    int tw_ = 0, th_ = 0;
    int nx_ = 0, ny_ = 0, nz_ = 0, nch_ = 0;
    double vx_ = 1, vy_ = 1, vz_ = 1;
    float scale_[2] = {1, 1};  // texture value -> volume value, per channel
    bool initFailed_ = false;
    std::string lastKey_;
};

}  // namespace neo2p::core::vol
