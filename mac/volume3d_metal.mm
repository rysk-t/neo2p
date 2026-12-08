// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The 3D view's renderer on macOS: the same orthographic ray marching as the Windows renderer (volume3d.cpp, Direct3D 11),
// written in Metal Shading Language. The volume (values as the Windows side makes them, R16 or RG16 unorm) is a 3D texture;
// each frame of the view is a 2D target (R8G8B8A8, as there) that the window shows with ImGui::Image. The geometry
// (extents, pxPerUm, corners) and the building of the volume are the shared code in volume3d.cpp.
//
// Keep kMSL and the fragment shader of volume3d.cpp in step: the same maths, the same parameters (Consts below is
// Constants of volume3d.cpp, same layout).
#import <Metal/Metal.h>
#import <AppKit/AppKit.h>
#import <mach/mach.h>

#include "volume3d.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace neo2p::core::vol {

namespace {

const char* kMSL = R"(
#include <metal_stdlib>
using namespace metal;

struct Params {
    float4 r0, r1, r2;  // camera -> volume rotation, by rows
    float4 ext;         // xyz: the volume's extent (um), w: samples per ray
    float4 view;        // x, y: half the view (um); z, w: pan (um)
    float4 lo, hi;      // xy: each channel's window (texture units)
    float4 c0, c1;      // each channel's colour, a: shown
    float4 misc;        // x: mode, y: opacity
};
struct VOut {
    float4 position [[position]];
    float2 uv;
};

vertex VOut vs_main(uint id [[vertex_id]]) {
    VOut o;
    float2 uv = float2(float((id << 1) & 2), float(id & 2));
    o.uv = uv;
    o.position = float4(uv.x * 2 - 1, 1 - uv.y * 2, 0, 1);
    return o;
}

float3 depthColour(float t) {  // shallow blue -> cyan -> green -> yellow -> deep red
    float h = 0.66 * (1 - saturate(t));
    return saturate(abs(fract(h + float3(1, 2.0 / 3, 1.0 / 3)) * 6 - 3) - 1);
}

fragment float4 ps_main(VOut i [[stage_in]],
                        constant Params& P [[buffer(0)]],
                        texture3d<float> vol [[texture(0)]],
                        sampler smp [[sampler(0)]]) {
    float3 bg = float3(0.035, 0.04, 0.05);
    float3 o = float3((i.uv.x * 2 - 1) * P.view.x + P.view.z, (i.uv.y * 2 - 1) * P.view.y + P.view.w, 0);
    float3 ov = float3(dot(P.r0.xyz, o), dot(P.r1.xyz, o), dot(P.r2.xyz, o));
    float3 dv = float3(P.r0.z, P.r1.z, P.r2.z);
    float3 dsafe = float3(abs(dv.x) > 1e-6 ? dv.x : 1e-6, abs(dv.y) > 1e-6 ? dv.y : 1e-6, abs(dv.z) > 1e-6 ? dv.z : 1e-6);
    float3 h = P.ext.xyz * 0.5;
    float3 ta = (-h - ov) / dsafe, tb = (h - ov) / dsafe;
    float3 t0 = min(ta, tb), t1 = max(ta, tb);
    float tn = max(max(t0.x, t0.y), t0.z), tf = min(min(t1.x, t1.y), t1.z);
    if (tf <= tn) return float4(bg, 1);
    int n = max(1, int(P.ext.w));
    float dt = (tf - tn) / float(n);
    int mode = int(P.misc.x);
    float2 range = max(P.hi.xy - P.lo.xy, float2(1e-6));
    float2 m = 0;
    float dep = 0;
    float3 acc = 0;
    float alpha = 0;
    for (int k = 0; k < n; ++k) {
        float3 p = ov + dv * (tn + (float(k) + 0.5) * dt);
        float3 uvw = p / P.ext.xyz + 0.5;
        float2 v = vol.sample(smp, uvw, level(0)).xy;
        if (mode == 2) {
            float2 c = saturate((v - P.lo.xy) / range) * float2(P.c0.a, P.c1.a);
            float s = max(c.x, c.y);
            if (s > 0) {
                float a = saturate(P.misc.y * s);
                float3 e = (P.c0.rgb * c.x + P.c1.rgb * c.y) / s;
                acc += (1 - alpha) * a * e;
                alpha += (1 - alpha) * a;
                if (alpha > 0.985) break;
            }
        } else {
            if (v.x > m.x) {
                m.x = v.x;
                dep = uvw.z;
            }
            m.y = max(m.y, v.y);
        }
    }
    float3 col;
    if (mode == 2) {
        col = acc + (1 - alpha) * bg;
    } else {
        float2 c = saturate((m - P.lo.xy) / range) * float2(P.c0.a, P.c1.a);
        col = (mode == 1 ? depthColour(dep) : P.c0.rgb) * c.x + P.c1.rgb * c.y;
        col += bg * (1 - saturate(max(c.x, c.y)));
    }
    return float4(saturate(col), 1);
}
)";

// The shader's parameters (volume3d.cpp's Constants: the same layout).
struct Consts {
    float r[3][4];
    float ext[4], view[4], lo[4], hi[4], c0[4], c1[4], misc[4];
};

}  // namespace

// The Metal objects of one renderer: the pipeline and sampler (built once), the volume and the target (per size).
struct Renderer::MetalState {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLRenderPipelineState> pipeline;
    id<MTLSamplerState> sampler;
    id<MTLTexture> volume;   // 3D, R16Unorm or RG16Unorm
    id<MTLTexture> target;   // 2D, RGBA8Unorm: the last frame
};

namespace {

// The texture size of a frame: the view's points times the screen's scale (as the window draws it sharp).
int scaled(int v) {
    const CGFloat s = [NSScreen mainScreen].backingScaleFactor;
    return std::max(2, int(std::lround(double(v) * double(s > 0 ? s : 1))));
}

bool buildState(Renderer::MetalState*& out, std::string& err) {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) return err = "no Metal device", false;
    NSError* error = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMSL] options:nil error:&error];
    if (!lib) return err = std::string("shader: ") + (error ? error.localizedDescription.UTF8String : "compile failed"), false;
    MTLRenderPipelineDescriptor* pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = [lib newFunctionWithName:@"vs_main"];
    pd.fragmentFunction = [lib newFunctionWithName:@"ps_main"];
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    id<MTLRenderPipelineState> pipe = [dev newRenderPipelineStateWithDescriptor:pd error:&error];
    if (!pipe) return err = std::string("pipeline: ") + (error ? error.localizedDescription.UTF8String : "failed"), false;
    MTLSamplerDescriptor* sd = [[MTLSamplerDescriptor alloc] init];
    sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear;
    sd.mipFilter = MTLSamplerMipFilterNotMipmapped;
    sd.sAddressMode = sd.tAddressMode = sd.rAddressMode = MTLSamplerAddressModeClampToEdge;
    sd.normalizedCoordinates = YES;
    auto* st = new Renderer::MetalState();
    st->device = dev;
    st->queue = [dev newCommandQueue];
    st->pipeline = pipe;
    st->sampler = [dev newSamplerStateWithDescriptor:sd];
    out = st;
    return st->queue && st->sampler;
}

}  // namespace

Renderer::~Renderer() { release(); }

void Renderer::release() {
    delete mtl_;
    mtl_ = nullptr;
    nx_ = ny_ = nz_ = nch_ = 0;
    tw_ = th_ = 0;
    lastKey_.clear();
}

bool Renderer::ready() const { return mtl_ && mtl_->volume; }

bool Renderer::upload(const Volume& v, std::string& err) {
    if (!mtl_ && !buildState(mtl_, err)) return false;
    mtl_->volume = nil;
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
    MTLTextureDescriptor* td = [[MTLTextureDescriptor alloc] init];
    td.textureType = MTLTextureType3D;
    td.pixelFormat = nch == 2 ? MTLPixelFormatRG16Unorm : MTLPixelFormatR16Unorm;
    td.width = NSUInteger(v.nx), td.height = NSUInteger(v.ny), td.depth = NSUInteger(v.nz);
    td.mipmapLevelCount = 1;
    td.usage = MTLTextureUsageShaderRead;
    td.storageMode = mtl_->device.hasUnifiedMemory ? MTLStorageModeShared : MTLStorageModeManaged;
    id<MTLTexture> tex = [mtl_->device newTextureWithDescriptor:td];
    if (!tex) return err = "the volume does not fit on the GPU (bin more)", false;
    [tex replaceRegion:MTLRegionMake3D(0, 0, 0, NSUInteger(v.nx), NSUInteger(v.ny), NSUInteger(v.nz))
           mipmapLevel:0
                 slice:0
             withBytes:texels.data()
           bytesPerRow:size_t(v.nx) * size_t(nch) * 2
         bytesPerImage:size_t(v.nx) * size_t(v.ny) * size_t(nch) * 2];
    mtl_->volume = tex;
    nx_ = v.nx, ny_ = v.ny, nz_ = v.nz, nch_ = nch;
    vx_ = v.vx, vy_ = v.vy, vz_ = v.vz;
    return true;
}

void* Renderer::render(int w, int h, const ViewParams& p, std::string& err) {
    if (!ready() || w < 2 || h < 2) return nullptr;
    const int W = scaled(w), H = scaled(h);
    if (W != tw_ || H != th_ || !mtl_->target) {
        MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                      width:NSUInteger(W)
                                                                                     height:NSUInteger(H)
                                                                                  mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModePrivate;
        mtl_->target = [mtl_->device newTextureWithDescriptor:td];
        if (!mtl_->target) {
            err = "render target";
            return nullptr;
        }
        tw_ = W, th_ = H;
        lastKey_.clear();
    }
    char key[512];
    std::snprintf(key, sizeof(key), "%d %d %g %g %g %g %g %g %g %g %g %g %g %g %g %d %g %g %g %g %g %d %d %g %g %g %g %g %g %g", w, h,
                  p.rot[0], p.rot[1], p.rot[2], p.rot[3], p.rot[4], p.rot[5], p.rot[6], p.rot[7], p.rot[8], p.zoom, p.panX, p.panY,
                  p.zScale, p.mode, p.opacity, p.lo[0], p.lo[1], p.hi[0], p.hi[1], int(p.on[0]), int(p.on[1]), p.colour[0][0],
                  p.colour[0][1], p.colour[0][2], p.colour[1][0], p.colour[1][1], p.colour[1][2], p.quality);
    if (lastKey_ == key) return (__bridge void*)mtl_->target;
    lastKey_ = key;

    float m[3][3], e[3];
    for (int i = 0; i < 3; ++i)  // volume -> screen, by rows (volume3d.cpp's rotation)
        for (int j = 0; j < 3; ++j) m[i][j] = p.rot[size_t(i * 3 + j)];
    extents(p, e);
    const float k = pxPerUm(w, h, p);
    Consts c{};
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

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = mtl_->target;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.035, 0.04, 0.05, 1);
    id<MTLCommandBuffer> cb = [mtl_->queue commandBuffer];
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    [enc setRenderPipelineState:mtl_->pipeline];
    [enc setFragmentBytes:&c length:sizeof(c) atIndex:0];
    [enc setFragmentTexture:mtl_->volume atIndex:0];
    [enc setFragmentSamplerState:mtl_->sampler atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];  // the window draws the target in this frame: it must be done
    if (cb.status == MTLCommandBufferStatusError) {
        err = "the 3D frame failed on the GPU";
        lastKey_.clear();
        return nullptr;
    }
    return (__bridge void*)mtl_->target;
}

MemoryInfo memoryInfo(const Renderer* r) {
    MemoryInfo m;
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    vm_size_t page = 0;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) == KERN_SUCCESS &&
        host_page_size(mach_host_self(), &page) == KERN_SUCCESS)
        m.ramFree = uint64_t(vm.free_count + vm.inactive_count) * uint64_t(page);
    if (id<MTLDevice> dev = MTLCreateSystemDefaultDevice()) {
        const uint64_t budget = dev.recommendedMaxWorkingSetSize, used = dev.currentAllocatedSize;
        m.gpuFree = budget > used ? budget - used : 0;
    }
    if (r && m.gpuFree) m.gpuFree += r->textureBytes();  // a renderer's own volume is replaced: it counts as free
    return m;
}

}  // namespace neo2p::core::vol
