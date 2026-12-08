// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The macOS window of neo2p-view (the earlier viewer's gui_metal.mm, brought over 2026-11-28): AppKit's window
// and an MTKView, drawn with Metal by Dear ImGui's osx and metal backends (mac/imgui/imgui_impl_metal_sampler.mm: the
// upstream backend with the sampler passed in). The same interface as gui_dx11.cpp (gui_dx11.h); the drawing helpers
// below are that file's code, verbatim, as they only use ImGui and ImPlot. What neo2p's gui_dx11.cpp adds to its original
// is here too: the window's place and state() kept from one run to the next, screenshotAndExit, and on closing the
// window taken from the screen before the tool's teardown.
//
// Layout is in points (scale 1). Fonts are rasterized at the screen's pixel size and drawn at 1/backing scale
// (io.FontGlobalScale), so Retina text is sharp. Not on macOS: the offscreen tests' posted snapshots and the window
// handle file (NEO2P_GUI_OFFSCREEN=<prefix> writes <prefix>_0.png 3 s after the start); the screenshot is the same PNG
// as Windows writes (the drawn frame, read back from the drawable).

#import <Cocoa/Cocoa.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
#import <MetalKit/MetalKit.h>

#include "gui_dx11.h"
#include "ui_language.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <cwchar>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "app_version.h"
#include "credit_footer.h"
#include "gui_settings.h"  // guiTheme: slate, or ~/.neo2p/neo2p-view.json's
#include "ui_theme.h"

#include "imgui.h"
#include "imgui_impl_metal.h"
#include "imgui_impl_osx.h"
#include "imgui_internal.h"
#include "implot.h"

// The Cocoa classes (global, as Cocoa needs; implemented at the end of this file).
@interface ScanView : MTKView
@end
@interface ScanDelegate : NSObject <MTKViewDelegate, NSApplicationDelegate, NSWindowDelegate>
@end

namespace neo2p::core::gui {

namespace mac {

// The GUI's state (one window per process, as on Windows).
id<MTLDevice> g_device;
id<MTLCommandQueue> g_queue;
id<MTLCommandBuffer> g_lastCB;          // the last frame's: uploads wait for it (its GPU work may still read a texture)
id<MTLRenderCommandEncoder> g_encoder;  // while ImGui_ImplMetal_RenderDrawData runs: the draw callbacks set samplers
id<MTLSamplerState> g_point, g_linear;
ImFont* g_large = nullptr;
std::vector<std::wstring> g_dropped;
bool g_acceptFiles = false;
bool g_quit = false;  // quit(): the loop ends after this frame
std::function<void()> g_onClose, g_onEndSession;
std::function<void(float)> g_frame;
std::string g_shotFile;  // requestScreenshot: written after this frame is drawn
std::function<void(bool, const std::string&)> g_shotDone;
MTKView* g_view = nil;
NSWindow* g_window = nil;

std::wstring toWide(const std::string& s) { return wideFromUtf8(s.c_str()); }  // UTF-8 to wide (as the Windows paths)

bool exists(const char* path) { return ::access(path, F_OK) == 0; }

// NEO2P_GUI_OFFSCREEN=<prefix> (the tests, as on Windows): <prefix>_0.png is the frame drawn 3 s after the start,
// and the window stays as it is. Used to look at the window without a screen recording permission.
std::string g_testPrefix;
bool g_testShotDone = false;
std::chrono::steady_clock::time_point g_started;

// screenshotAndExit: the frame drawn g_autoShotAfterS after the start to g_autoShot, then the program ends.
std::wstring g_autoShot;
double g_autoShotAfterS = 3;
bool g_autoShotAsked = false, g_autoShotOk = true;

// NSApp's run loop ends at its next event once stopped; the frames come from the display link, not as events, so one is
// posted (otherwise run() waited for the mouse to move after quit()).
void stopApp() {
    [NSApp stop:nil];
    NSEvent* wake = [NSEvent otherEventWithType:NSEventTypeApplicationDefined
                                       location:NSZeroPoint
                                  modifierFlags:0
                                      timestamp:0
                                   windowNumber:0
                                        context:nil
                                        subtype:0
                                          data1:0
                                          data2:0];
    [NSApp postEvent:wake atStart:YES];
}

// The draw callbacks: the nearest-neighbour sampler for the images (gui::image), linear again after them.
void usePointSampler(const ImDrawList*, const ImDrawCmd*) {
    if (g_encoder && g_point) [g_encoder setFragmentSamplerState:g_point atIndex:0];
}
void useLinearSampler(const ImDrawList*, const ImDrawCmd*) {
    if (g_encoder && g_linear) [g_encoder setFragmentSamplerState:g_linear atIndex:0];
}

}  // namespace mac

void revealInFileManager(const std::wstring& path) {
    @autoreleasepool {
        std::string u;
        for (wchar_t c : path) {  // (UTF-8 from the wide path: as win_dialogs' utf8FromWide)
            const uint32_t v = uint32_t(c);
            if (v < 0x80) u += char(v);
            else if (v < 0x800) u += char(0xC0 | (v >> 6)), u += char(0x80 | (v & 0x3F));
            else if (v < 0x10000) u += char(0xE0 | (v >> 12)), u += char(0x80 | ((v >> 6) & 0x3F)), u += char(0x80 | (v & 0x3F));
            else u += char(0xF0 | (v >> 18)), u += char(0x80 | ((v >> 12) & 0x3F)), u += char(0x80 | ((v >> 6) & 0x3F)), u += char(0x80 | (v & 0x3F));
        }
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:u.c_str()]];
        if (url) [[NSWorkspace sharedWorkspace] activateFileViewerSelectingURLs:@[ url ]];
    }
}
const char* fileManagerName() { return "Finder"; }

bool decodePng(const uint8_t* data, size_t size, std::vector<uint32_t>& rgba, int& W, int& H) {
    CFDataRef cf = CFDataCreate(nullptr, data, CFIndex(size));
    CGImageSourceRef src = cf ? CGImageSourceCreateWithData(cf, nullptr) : nullptr;
    CGImageRef img = src ? CGImageSourceCreateImageAtIndex(src, 0, nullptr) : nullptr;
    bool ok = false;
    if (img) {
        W = int(CGImageGetWidth(img)), H = int(CGImageGetHeight(img));
        rgba.assign(size_t(W) * size_t(H), 0);
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        // R G B A in memory, premultiplied (what CoreGraphics draws into), then made straight for ImGui's blending
        CGContextRef ctx = CGBitmapContextCreate(rgba.data(), W, H, 8, size_t(W) * 4, cs,
                                                 kCGBitmapByteOrder32Big | kCGImageAlphaPremultipliedLast);
        CGColorSpaceRelease(cs);
        if (ctx) {
            CGContextDrawImage(ctx, CGRectMake(0, 0, W, H), img);
            CGContextRelease(ctx);
            auto* px = reinterpret_cast<uint8_t*>(rgba.data());
            for (size_t i = 0; i < rgba.size(); ++i, px += 4) {
                const int a = px[3];
                if (a > 0 && a < 255)
                    for (int c = 0; c < 3; ++c) px[c] = uint8_t(std::min(255, (px[c] * 255 + a / 2) / a));
            }
            ok = true;
        }
        CGImageRelease(img);
    }
    if (src) CFRelease(src);
    if (cf) CFRelease(cf);
    return ok;
}

namespace mac {

// The back buffer (BGRA, as the drawable) as a PNG without alpha (ImageIO; the Windows PNG's content).
bool writePng(const std::string& file, const uint8_t* bgra, int w, int h, std::string& err) {
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CFDataRef data = CFDataCreate(nullptr, bgra, CFIndex(size_t(w) * size_t(h) * 4));
    CGDataProviderRef prov = CGDataProviderCreateWithCFData(data);
    CGImageRef img = CGImageCreate(w, h, 8, 32, size_t(w) * 4, cs,
                                   kCGBitmapByteOrder32Little | kCGImageAlphaNoneSkipFirst, prov, nullptr, false,
                                   kCGRenderingIntentDefault);
    CGColorSpaceRelease(cs);
    CGDataProviderRelease(prov);
    CFRelease(data);
    if (!img) {
        err = "the image could not be made";
        return false;
    }
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:file.c_str()]];
    CGImageDestinationRef dst = CGImageDestinationCreateWithURL((__bridge CFURLRef)url, CFSTR("public.png"), 1, nullptr);
    bool ok = false;
    if (dst) {
        CGImageDestinationAddImage(dst, img, nullptr);
        ok = CGImageDestinationFinalize(dst);
        CFRelease(dst);
    }
    CGImageRelease(img);
    if (!ok) err = "could not write " + file;
    return ok;
}

// The keys go to ImGui's key responder (the subview ImGui_ImplOSX_Init adds). After a modal dialog, an app switch or a
// click that took the focus, the window may have another first responder: its keys would beep. Put it back.
void restoreKeyFocus(NSWindow* w) {
    Class key = NSClassFromString(@"KeyEventResponder");
    if (!w || !g_view || !key) return;
    for (NSView* v in g_view.subviews)
        if ([v isKindOfClass:key]) {
            if (w.firstResponder != v) [w makeFirstResponder:v];
            if (getenv("NEO2P_DEBUG_FOCUS")) fprintf(stderr, "focus: key responder %s\n", w.firstResponder == v ? "ok" : "NOT set");
            return;
        }
}

// Close: the tool's onClose (it quits when ready), or quit() at once.
void requestClose() {
    if (g_onClose) g_onClose();
    else g_quit = true;
}

// One frame: the tool's frame inside ImGui's frame, then drawn into the drawable.
void drawFrame() {
    if (g_quit) {
        stopApp();  // run() returns; teardown follows
        return;
    }
    if (!g_autoShot.empty() && !g_autoShotAsked &&
        std::chrono::steady_clock::now() - g_started > std::chrono::duration<double>(g_autoShotAfterS)) {
        g_autoShotAsked = true;  // this frame, as drawn; then the program ends
        requestScreenshot(g_autoShot, [](bool ok, const std::string& err) {
            if (!ok) std::fprintf(stderr, "screenshot: %s\n", err.c_str());
            g_autoShotOk = ok, g_quit = true;
        });
    }
    [g_lastCB waitUntilCompleted];
    g_lastCB = nil;
    MTLRenderPassDescriptor* rp = g_view.currentRenderPassDescriptor;
    id<CAMetalDrawable> drawable = g_view.currentDrawable;
    if (!rp || !drawable) return;
    ImGui_ImplMetal_NewFrame(rp);
    ImGui_ImplOSX_NewFrame(g_view);
    ImGui::NewFrame();
    neo2p::ui::creditFooter(1.0f);  // before the tool's windows, which fit above it
    g_frame(1.0f);
    ImGui::Render();
    const ImVec4 bg = ImGui::GetStyle().Colors[ImGuiCol_WindowBg];  // the theme's
    rp.colorAttachments[0].clearColor = MTLClearColorMake(bg.x, bg.y, bg.z, 1.0);

    id<MTLCommandBuffer> cb = [g_queue commandBuffer];
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    [enc setFragmentSamplerState:g_linear atIndex:0];
    g_encoder = enc;
    ImGui_ImplMetal_RenderDrawData(ImGui::GetDrawData(), cb, enc);
    g_encoder = nil;
    [enc endEncoding];

    // A screenshot (requestScreenshot): this frame's drawable copied into a buffer, before it is presented.
    const bool wantShot = !g_shotFile.empty();
    const int shotW = int(drawable.texture.width), shotH = int(drawable.texture.height);
    id<MTLBuffer> shot = nil;
    if (wantShot) {
        shot = [g_device newBufferWithLength:size_t(shotW) * size_t(shotH) * 4 options:MTLResourceStorageModeShared];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromTexture:drawable.texture
                  sourceSlice:0
                  sourceLevel:0
                 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(shotW, shotH, 1)
                     toBuffer:shot
            destinationOffset:0
       destinationBytesPerRow:size_t(shotW) * 4
     destinationBytesPerImage:size_t(shotW) * size_t(shotH) * 4];
        [blit endEncoding];
    }
    [cb presentDrawable:drawable];
    [cb commit];
    g_lastCB = cb;

    if (!g_testPrefix.empty() && !g_testShotDone && !wantShot &&
        std::chrono::steady_clock::now() - g_started > std::chrono::seconds(3)) {
        g_testShotDone = true;
        g_shotFile = g_testPrefix + "_0.png";
        g_shotDone = [](bool ok, const std::string& err) {
            if (!ok) std::fprintf(stderr, "snapshot: %s\n", err.c_str());
        };
        // (the next frame reads it back: the blit is encoded there)
    }
    if (wantShot) {
        [cb waitUntilCompleted];
        std::string err;
        const bool ok = writePng(g_shotFile, static_cast<const uint8_t*>(shot.contents), shotW, shotH, err);
        g_shotFile.clear();
        if (auto done = std::move(g_shotDone)) {
            g_shotDone = nullptr;
            done(ok, err);
        }
    }
}

}  // namespace mac

using namespace mac;

// ---------------------------------------------------------------- the textures and the images

void image(void* srv, float w, float h, bool nearest) {
    nearest = nearest && g_point;
    if (nearest) ImGui::GetWindowDrawList()->AddCallback(usePointSampler, nullptr);
    ImGui::Image(ImTextureID(srv), ImVec2(w, h));
    if (nearest) ImGui::GetWindowDrawList()->AddCallback(useLinearSampler, nullptr);
}

void image(void* srv, float w, float h, bool nearest, int quarterTurns) {
    const int q = ((quarterTurns % 4) + 4) % 4;
    if (q == 0) {
        image(srv, w, h, nearest);
        return;
    }
    nearest = nearest && g_point;
    const ImVec2 p = ImGui::GetCursorScreenPos();
    ImGui::Dummy(ImVec2(w, h));
    ImDrawList* dl = ImGui::GetWindowDrawList();
    if (nearest) dl->AddCallback(usePointSampler, nullptr);
    // The texture's corners at the screen's top left, top right, bottom right, bottom left.
    static const ImVec2 uv[4][4] = {{{0, 0}, {1, 0}, {1, 1}, {0, 1}},
                                    {{0, 1}, {0, 0}, {1, 0}, {1, 1}},
                                    {{1, 1}, {0, 1}, {0, 0}, {1, 0}},
                                    {{1, 0}, {1, 1}, {0, 1}, {0, 0}}};
    dl->AddImageQuad(ImTextureID(srv), p, ImVec2(p.x + w, p.y), ImVec2(p.x + w, p.y + h), ImVec2(p.x, p.y + h), uv[q][0], uv[q][1], uv[q][2],
                     uv[q][3]);
    if (nearest) dl->AddCallback(useLinearSampler, nullptr);
}

void reticle(float x, float y, float w, float h, float scale) {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float cx = x + w * 0.5f, cy = y + h * 0.5f, open = 6 * scale;
    auto line = [&](ImVec2 a, ImVec2 b) {
        dl->AddLine(a, b, IM_COL32(0, 0, 0, 120), 3 * scale);
        dl->AddLine(a, b, IM_COL32(0, 255, 255, 210), scale);
    };
    line(ImVec2(x, cy), ImVec2(cx - open, cy));
    line(ImVec2(cx + open, cy), ImVec2(x + w, cy));
    line(ImVec2(cx, y), ImVec2(cx, cy - open));
    line(ImVec2(cx, cy + open), ImVec2(cx, y + h));
}

float badgeWidth(const char* text, float height, Mark mark) {
    const float pad = height * 0.35f, m = mark == Mark::none ? 0.f : height * 0.3f, gap = m > 0 ? pad * 0.6f : 0.f;
    return ImGui::CalcTextSize(text).x + 2 * pad + m + gap;
}

void badge(const char* text, uint32_t bg, uint32_t fg, float height, Mark mark) {
    const ImVec2 ts = ImGui::CalcTextSize(text);
    const float pad = height * 0.35f, m = mark == Mark::none ? 0.f : height * 0.3f, gap = m > 0 ? pad * 0.6f : 0.f;
    const ImVec2 p = ImGui::GetCursorScreenPos(), size(ts.x + 2 * pad + m + gap, height);
    ImGui::Dummy(size);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(p, ImVec2(p.x + size.x, p.y + size.y), bg, height * 0.2f);
    const float x = p.x + pad, cy = p.y + height * 0.5f;
    if (mark == Mark::dot) dl->AddCircleFilled(ImVec2(x + m * 0.5f, cy), m * 0.5f, fg);
    if (mark == Mark::square) dl->AddRectFilled(ImVec2(x, cy - m * 0.5f), ImVec2(x + m, cy + m * 0.5f), fg);
    dl->AddText(ImVec2(x + m + gap, cy - ts.y * 0.5f), fg, text);
}


void Texture::release() {
    if (srv) {
        (void)CFBridgingRelease(srv);  // the MTLTexture
        srv = nullptr;
    }
    tex = nullptr;
    w = h = 0;
}

void Texture::upload(const std::vector<uint32_t>& rgba, int W, int H) {
    if (W <= 0 || H <= 0 || rgba.size() < size_t(W) * size_t(H)) return;
    if (W != w || H != h) {
        release();
        MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                     width:W
                                                                                    height:H
                                                                                 mipmapped:NO];
        d.usage = MTLTextureUsageShaderRead;
        d.storageMode = g_device.hasUnifiedMemory ? MTLStorageModeShared : MTLStorageModeManaged;
        id<MTLTexture> t = [g_device newTextureWithDescriptor:d];
        if (!t) return;
        srv = (void*)CFBridgingRetain(t);
        w = W;
        h = H;
    }
    [(__bridge id<MTLTexture>)srv replaceRegion:MTLRegionMake2D(0, 0, W, H)
                                    mipmapLevel:0
                                      withBytes:rgba.data()
                                    bytesPerRow:size_t(W) * 4];
}

ImFont* largeFont() { return g_large; }

void quit() { g_quit = true; }

void requestScreenshot(const std::wstring& file, std::function<void(bool, const std::string&)> done) {
    g_shotFile = utf8FromWide(file.c_str());
    g_shotDone = std::move(done);
}

// The camera button: a file named like Windows's (Pictures, else the app's folder; _2, _3 for a name taken), the
// frame after the click, written with O_EXCL so an earlier one is never written over.
void ScreenshotButton::draw(const char* prefix, float h,
                            const std::function<void(const std::string&, const std::string&)>& done) {
    const ImVec2 p0 = ImGui::GetCursorScreenPos(), size(width(h), h);
    const bool clicked = ImGui::InvisibleButton("##screenshot", size);
    const bool hovered = ImGui::IsItemHovered();
    if (armed_) {  // the frame after the click: this one is saved, as drawn
        armed_ = false;
        std::string dir;
        if (NSString* p = [NSSearchPathForDirectoriesInDomains(NSPicturesDirectory, NSUserDomainMask, YES) firstObject])
            dir = p.UTF8String;
        if (dir.empty()) dir = [[[NSBundle mainBundle] bundlePath] stringByDeletingLastPathComponent].UTF8String;
        const std::time_t now = std::time(nullptr);
        std::tm tm{};
        localtime_r(&now, &tm);
        char stamp[32];
        std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", &tm);
        const std::string base = dir + "/" + std::string(prefix) + "_" + stamp;
        std::string file = base + ".png", why;
        for (int n = 2;; ++n) {
            const int fd = ::open(file.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
            if (fd >= 0) {
                ::close(fd);
                break;
            }
            if (errno != EEXIST || n >= 1000) {
                char b[96];
                std::snprintf(b, sizeof(b), "no new file name could be made (error %d)", errno);
                why = b;
                break;
            }
            file = base + "_" + std::to_string(n) + ".png";
        }
        if (!why.empty()) {  // nothing written, nothing taken over
            at_ = ImGui::GetTime(), ok_ = false;
            if (done) done(file, why);
        } else requestScreenshot(toWide(file), [this, file, done](bool ok, const std::string& err) {
            at_ = ImGui::GetTime(), ok_ = ok;
            if (ok) last_ = file;
            else ::unlink(file.c_str());  // the name taken above, nothing (or part) written
            if (done) done(file, ok ? std::string() : err);
        });
    } else if (hovered) {
        const std::string text =
            std::string(pickText(japaneseTooltips(), "Save a PNG screenshot of this window to Pictures",
                                 "この画面を PNG でピクチャに保存")) +
            (last_.empty() ? std::string()
                           : std::string(pickText(japaneseTooltips(), "\nLast: ", "\n前回: ")) + last_);
        ImGui::SetTooltip("%s", text.c_str());
    }
    if (clicked) armed_ = true;
    // A camera: a body, the viewfinder's bump and the lens.
    const bool flash = ImGui::GetTime() - at_ < 1.5;
    const ImU32 bg = flash ? (ok_ ? IM_COL32(36, 104, 68, 255) : IM_COL32(170, 40, 40, 255))
                     : hovered ? IM_COL32(80, 84, 92, 255) : IM_COL32(56, 58, 64, 255);
    const ImU32 fg = IM_COL32(230, 230, 230, 255);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(p0, ImVec2(p0.x + size.x, p0.y + size.y), bg, h * 0.15f);
    const float cx = p0.x + size.x / 2, cy = p0.y + size.y / 2 + h * 0.04f, bw = h * 0.62f, bh = h * 0.42f;
    dl->AddRectFilled(ImVec2(cx - bw / 2, cy - bh / 2), ImVec2(cx + bw / 2, cy + bh / 2), fg, h * 0.09f);
    dl->AddRectFilled(ImVec2(cx - bw * 0.2f, cy - bh / 2 - h * 0.09f), ImVec2(cx + bw * 0.12f, cy - bh / 2 + 1), fg, h * 0.05f);
    dl->AddCircleFilled(ImVec2(cx, cy), bh * 0.36f, bg);
    dl->AddCircleFilled(ImVec2(cx, cy), bh * 0.22f, fg);
}

// ---------------------------------------------------------------- the helpers (verbatim from gui_dx11.cpp)

bool zoomCombo(const char* id, double& zoom, float scale) {
    static const double zooms[] = {0, 0.5, 0.75, 1, 1.5, 2, 3, 4};
    auto label = [](double z) {
        char b[16];
        if (z > 0) std::snprintf(b, sizeof(b), "%.0f %%", z * 100);
        else std::snprintf(b, sizeof(b), "Fit");
        return std::string(b);
    };
    const float w = 90 * scale;
    const ImVec2 wp = ImGui::GetWindowPos(), ws = ImGui::GetWindowSize();
    const float bar = ImGui::GetScrollMaxY() > 0 ? ImGui::GetStyle().ScrollbarSize : 0.f;
    ImGui::SetCursorScreenPos(ImVec2(wp.x + ws.x - w - bar - 4 * scale, wp.y + 2 * scale));  // screen: stays put when scrolled
    ImGui::SetNextItemWidth(w);
    bool changed = false;
    if (ImGui::BeginCombo(id, label(zoom).c_str())) {
        for (double z : zooms)
            if (ImGui::Selectable(label(z).c_str(), zoom == z)) zoom = z, changed = true;
        ImGui::EndCombo();
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
        ImGui::SetTooltip("%s",
                          pickText(japaneseTooltips(),
                                   "Display size: Fit = fit image area, % = screen px per image X px (Y scales by FOV aspect ratio). Scrolls when larger",
                                   "表示の大きさ: Fit = 画像エリアに合わせる、% = 像の x の 1 画素を画面の何画素にするか (縦は視野の縦横比で)。"
                                   "大きいときはスクロール"));
    return changed;
}

void setTheme(const std::string& name) {
    ImGuiStyle fresh;
    neo2p::ui::applyTheme(fresh, name);
    std::copy(std::begin(fresh.Colors), std::end(fresh.Colors), std::begin(ImGui::GetStyle().Colors));
}

float checkboxWidth(const char* label) {
    return ImGui::GetFrameHeight() + ImGui::GetStyle().ItemInnerSpacing.x + ImGui::CalcTextSize(label, nullptr, true).x;
}

float afterCheckboxes(const std::vector<std::string>& labels, float atLeast) {
    float at = atLeast;
    for (const std::string& l : labels)
        at = std::max(at, ImGui::GetCursorPosX() + checkboxWidth(l.c_str()) + ImGui::GetStyle().ItemSpacing.x);
    return at;
}

void sameLineIfFits(float width) {
    ImGui::SameLine();
    if (ImGui::GetContentRegionAvail().x < width) ImGui::NewLine();
}

std::vector<std::wstring> takeDroppedFiles() {
    std::vector<std::wstring> v;
    v.swap(g_dropped);
    return v;
}

void screenshotAndExit(const std::wstring& file, double afterS) { g_autoShot = file, g_autoShotAfterS = afterS; }

// ---------------------------------------------------------------- kept from the last run (gui_dx11.h: state())
// As gui_dx11.cpp, in the same file (~/.neo2p/neo2p-view_state.json), an entry per kind of window. The window's place is
// AppKit's frame in screen points (left, right; bottom, top with y up, as AppKit counts), not Windows's pixels: the file is
// each computer's own.
nlohmann::json g_state = nlohmann::json::object();
nlohmann::json& state() { return g_state; }

namespace mac {

std::filesystem::path stateFile() { return errorlog::directory() / "neo2p-view_state.json"; }

nlohmann::json readStateFile() {
    try {
        std::ifstream in(stateFile(), std::ios::binary);
        if (in) {
            nlohmann::json j = nlohmann::json::parse(in);
            if (j.is_object()) return j;
        }
    } catch (const std::exception&) {
    }
    return nlohmann::json::object();
}

std::string narrow(const wchar_t* w) {
    std::string s;
    for (; w && *w; ++w) s += char(*w < 128 ? *w : '_');
    return s;
}

// This kind of window's entry: its state taken, its frame into r (and zoomed) when its title bar is still on a screen;
// false: no place kept (or none usable), the default one stays.
bool loadKept(const std::string& kind, NSRect& r, bool& zoomed) {
    const nlohmann::json all = readStateFile();
    const auto it = all.find(kind);
    if (it == all.end() || !it->is_object()) return false;
    if (it->contains("state") && (*it)["state"].is_object()) g_state = (*it)["state"];
    try {
        const nlohmann::json& w = it->at("window");
        const double left = w.at("left").get<double>(), right = w.at("right").get<double>();
        const double bottom = w.at("bottom").get<double>(), top = w.at("top").get<double>();
        if (right - left < 200 || top - bottom < 150) return false;
        // On a screen that is there now (a display taken away since: the default place), with its title bar within reach.
        const NSRect title = NSMakeRect(left + 40, top - 30, right - left - 80, 30);
        bool on = false;
        for (NSScreen* sc in [NSScreen screens]) on = on || NSIntersectsRect(sc.visibleFrame, title);
        if (!on) return false;
        r = NSMakeRect(left, bottom, right - left, top - bottom);
        zoomed = w.value("maximized", false);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

// The entry written: the window's frame as it is (zoomed: the zoomed frame, as AppKit gives no other) and state(); the
// other kinds' entries kept.
void saveKept(const std::string& kind, NSRect r, bool zoomed) {
    if (r.size.width <= 0 || r.size.height <= 0) return;
    nlohmann::json all = readStateFile();
    all[kind] = {{"window",
                  {{"left", NSMinX(r)}, {"top", NSMaxY(r)}, {"right", NSMaxX(r)}, {"bottom", NSMinY(r)}, {"maximized", zoomed}}},
                 {"state", g_state.is_object() ? g_state : nlohmann::json::object()}};
    std::error_code ec;
    std::filesystem::create_directories(stateFile().parent_path(), ec);
    std::filesystem::path tmp = stateFile();
    tmp += ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary);
        out << all.dump(1) << "\n";
        if (!out.flush()) return;
    }
    std::filesystem::rename(tmp, stateFile(), ec);
}

}  // namespace mac

// ---------------------------------------------------------------- the window

int run(HINSTANCE, const AppOptions& opt, const std::function<void(float)>& setup,
        const std::function<void(float)>& frame, const std::function<void()>& teardown) {
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
        g_device = MTLCreateSystemDefaultDevice();
        if (!g_device) {
            std::fprintf(stderr, "%s: no Metal device\n", "neo2p");
            return 1;
        }
        g_queue = [g_device newCommandQueue];
        g_onClose = opt.onClose;
        g_onEndSession = opt.onEndSession;
        g_acceptFiles = opt.acceptFiles;
        g_quit = false;
        g_frame = frame;
        if (const char* t = std::getenv("NEO2P_GUI_OFFSCREEN"); t && *t) g_testPrefix = t;
        const std::string kind = narrow(opt.className);  // its entry in the kept state
        const bool keeps = g_testPrefix.empty();         // not in the offscreen tests
        g_autoShotAsked = false, g_autoShotOk = true;

        // The window: opt.width points wide (the height opt.height, else as tall as fits), inside the screen.
        const NSRect vis = [NSScreen mainScreen].visibleFrame;
        const CGFloat w = std::min<CGFloat>(opt.width, vis.size.width - 40);
        const CGFloat h = std::min<CGFloat>(opt.height > 0 ? CGFloat(opt.height) : 900, vis.size.height - 40);
        const NSRect rect = NSMakeRect(NSMinX(vis) + 20, NSMaxY(vis) - h - 20, w, h);
        NSRect keptFrame = NSZeroRect;
        bool zoomed = false;
        const bool kept = keeps && loadKept(kind, keptFrame, zoomed);  // where it was last time (its frame)
        const NSWindowStyleMask style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                        NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable;
        g_window = [[NSWindow alloc] initWithContentRect:rect styleMask:style backing:NSBackingStoreBuffered defer:NO];
        // The title with the build (app_version.h), when the program set it, as on Windows.
        std::string title = utf8FromWide(opt.title);
        if (const std::string v = appVersion().text(); !v.empty()) title += "  -  " + v;
        g_window.title = [NSString stringWithUTF8String:title.c_str()];
        g_window.releasedWhenClosed = NO;
        g_window.minSize = NSMakeSize(640, 420);
        if (kept) [g_window setFrame:keptFrame display:NO];

        g_view = [[ScanView alloc] initWithFrame:rect device:g_device];
        g_view.colorPixelFormat = MTLPixelFormatBGRA8Unorm;
        g_view.framebufferOnly = NO;  // the screenshot reads the drawable back
        g_view.preferredFramesPerSecond = 60;
        g_view.enableSetNeedsDisplay = NO;
        g_view.paused = NO;
        ScanDelegate* appDelegate = [[ScanDelegate alloc] init];  // held by this scope: the delegates are weak
        g_view.delegate = appDelegate;
        g_window.delegate = appDelegate;
        if (opt.acceptFiles) [g_view registerForDraggedTypes:@[NSPasteboardTypeFileURL]];
        g_window.contentView = g_view;
        // The keyboard goes to ImGui's key responder (a subview the backend adds in ImGui_ImplOSX_Init, first responder
        // of the window). The view must not take that focus: a click on the image would make it first, and its keys
        // would beep (no keyDown there). See ScanView below.

        {  // the samplers of the images: linear (ImGui's own) and nearest (pixels as blocks)
            MTLSamplerDescriptor* sd = [[MTLSamplerDescriptor alloc] init];
            sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear;
            sd.sAddressMode = sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
            g_linear = [g_device newSamplerStateWithDescriptor:sd];
            sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterNearest;
            g_point = [g_device newSamplerStateWithDescriptor:sd];
        }

        // ImGui. The layout is in points; the fonts are rasterized at the pixel size.
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImPlot::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        if (opt.docking) io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
        const CGFloat backing = [NSScreen mainScreen].backingScaleFactor;
        io.FontGlobalScale = float(1.0 / backing);
        neo2p::ui::applyTheme(ImGui::GetStyle(), neo2p::core::guiTheme());  // the colours: slate, or the settings file's (ui_theme.h)
        {  // ImPlot's sizes (points)
            ImPlotStyle& ps = ImPlot::GetStyle();
            ps.PlotMinSize = ImVec2(60, 30);
        }
        const float size = float(15.0 * backing);  // the UI font's pixel size; drawn at 15 points
        static const ImWchar baseRanges[] = {0x20, 0xff, 0x370, 0x3ff, 0x2264, 0x2265, 0};  // + Greek (π, Δ: tooltips, ΔF/F)
        if (exists("/System/Library/Fonts/Supplemental/Arial.ttf"))
            io.Fonts->AddFontFromFileTTF("/System/Library/Fonts/Supplemental/Arial.ttf", size, nullptr, baseRanges);
        else
            io.Fonts->AddFontDefault();
        if (opt.japanese) {  // the kana and kanji from a Japanese system font, merged into the UI font
            // The Japanese Hiragino first (2026-11-28): Hiragino Sans GB, used before, draws the kanji in their Chinese forms.
            const char* fonts[] = {"/System/Library/Fonts/\u30d2\u30e9\u30ae\u30ce\u89d2\u30b4\u30b7\u30c3\u30af W3.ttc",
                                   "/System/Library/Fonts/Hiragino Sans GB.ttc", "/System/Library/Fonts/AppleSDGothicNeo.ttc"};
            static ImVector<ImWchar> ranges;
            if (ranges.empty()) {
                ImFontGlyphRangesBuilder b;
                b.AddRanges(io.Fonts->GetGlyphRangesJapanese());
                b.AddText("\xE2\x86\x92\xE2\x86\x90\xE2\x86\x91\xE2\x86\x93\xE2\x80\x93\xE2\x80\x94\xE2\x80\xA6\xE2\x88\x92\xE2\x89\x88");
                b.AddChar(0x2264);
                b.AddChar(0x2265);
                b.BuildRanges(&ranges);
            }
            for (const char* f : fonts) {
                if (!exists(f)) continue;
                ImFontConfig cfg;
                cfg.MergeMode = true;
                io.Fonts->AddFontFromFileTTF(f, size, &cfg, ranges.Data);
                break;
            }
        }
        if (exists("/System/Library/Fonts/Supplemental/Arial Bold.ttf"))  // the large font (largeFont())
            g_large = io.Fonts->AddFontFromFileTTF("/System/Library/Fonts/Supplemental/Arial Bold.ttf", std::round(size * 1.3f));

        ImGui_ImplOSX_Init(g_view);
        ImGui_ImplMetal_Init(g_device);

        // The menu bar: the application's Quit (Cmd+Q) is the window's close.
        NSApp.delegate = appDelegate;
        NSMenu* bar = [[NSMenu alloc] init];
        NSMenuItem* appItem = [[NSMenuItem alloc] init];
        [bar addItem:appItem];
        NSMenu* appMenu = [[NSMenu alloc] init];
        NSString* quitTitle = [@"Quit " stringByAppendingString:[[NSProcessInfo processInfo] processName]];
        [appMenu addItemWithTitle:quitTitle action:@selector(requestQuit:) keyEquivalent:@"q"].target = appDelegate;
        appItem.submenu = appMenu;
        [NSApp setMainMenu:bar];

        if (setup) setup(1.0f);
        g_started = std::chrono::steady_clock::now();  // (NEO2P_GUI_OFFSCREEN, screenshotAndExit: from the window shown)
        [g_window makeKeyAndOrderFront:nil];
        if (kept && zoomed && !g_window.isZoomed) [g_window zoom:nil];
        neo2p::core::gui::mac::restoreKeyFocus(g_window);
        [NSApp activateIgnoringOtherApps:YES];
        [NSApp run];  // until drawFrame stops it (quit())

        // Closing (as gui_dx11.cpp, 2026-11-27): the window goes from the screen at once, then the tool is taken down.
        // Its teardown waits for the jobs still running to stop; with the window still shown meanwhile it looked hung.
        const bool wasZoomed = g_window.isZoomed;
        const NSRect placed = g_window.frame;
        g_view.paused = YES;
        [g_window orderOut:nil];
        if (teardown) teardown();  // the textures etc. while the device is still there
        if (keeps) saveKept(kind, placed, wasZoomed);  // after the teardown: the tool has filled state()
        ImGui_ImplMetal_Shutdown();
        ImGui_ImplOSX_Shutdown();
        ImPlot::DestroyContext();
        ImGui::DestroyContext();
        g_lastCB = nil;
        g_encoder = nil;
        g_view.delegate = nil;
        [g_window orderOut:nil];
        g_window = nil;
        g_view = nil;
        g_frame = nullptr;
        g_onClose = nullptr;
        g_onEndSession = nullptr;
        return g_autoShotOk ? 0 : 1;
    }
}

}  // namespace neo2p::core::gui

// ---------------------------------------------------------------- the Cocoa classes (global, as Cocoa needs)

@implementation ScanView
- (BOOL)acceptsFirstResponder {
    return NO;  // the keys stay with ImGui's responder (see run())
}
- (NSDragOperation)draggingEntered:(id<NSDraggingInfo>)sender {
    return neo2p::core::gui::mac::g_acceptFiles ? NSDragOperationCopy : NSDragOperationNone;
}
- (BOOL)performDragOperation:(id<NSDraggingInfo>)sender {
    NSArray<NSURL*>* urls = [sender.draggingPasteboard readObjectsForClasses:@[[NSURL class]]
                                                                     options:@{NSPasteboardURLReadingFileURLsOnlyKey : @YES}];
    for (NSURL* u in urls) neo2p::core::gui::mac::g_dropped.push_back(neo2p::core::gui::mac::toWide(u.path.UTF8String));
    return YES;
}
@end

@implementation ScanDelegate
- (void)mtkView:(MTKView*)view drawableSizeWillChange:(CGSize)size {
}
- (void)drawInMTKView:(MTKView*)view {
    neo2p::core::gui::mac::drawFrame();
}
- (void)requestQuit:(id)sender {
    neo2p::core::gui::mac::requestClose();
}
- (void)windowDidBecomeKey:(NSNotification*)note {
    neo2p::core::gui::mac::restoreKeyFocus([note.object isKindOfClass:[NSWindow class]] ? (NSWindow*)note.object : nil);
}
- (BOOL)windowShouldClose:(NSWindow*)sender {
    neo2p::core::gui::mac::requestClose();  // the window stays until the loop ends (teardown runs first)
    return NO;
}
- (NSApplicationTerminateReply)applicationShouldTerminate:(NSApplication*)sender {
    neo2p::core::gui::mac::requestClose();
    return NSTerminateCancel;
}
@end
