// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "gui_dx11.h"
#include "ui_language.h"

#include <shellapi.h>
#include <shlobj.h>
#include <wincodec.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <cwchar>
#include <iterator>
#include <thread>
#include <vector>

#include <fstream>

#include "app_version.h"
#include "bmp_writer.h"
#include "credit_footer.h"
#include "gui_settings.h"  // guiTheme: slate, or ~/.neo2p/neo2p-view.json's
#include "ui_theme.h"
#include "window_placement.h"

#include "imgui.h"
#include "imgui_internal.h"  // the hovered-ID conflict count, for the offscreen tests
#include "imgui_impl_dx11.h"
#include "imgui_impl_win32.h"
#include "implot.h"

namespace neo2p::core::gui {

static ID3D11Device* g_device = nullptr;
static ID3D11DeviceContext* g_context = nullptr;
static IDXGISwapChain* g_swapChain = nullptr;
static ID3D11RenderTargetView* g_rtv = nullptr;
static UINT g_resizeW = 0, g_resizeH = 0;
static ID3D11SamplerState* g_point = nullptr;

ID3D11Device* device() { return g_device; }
ID3D11DeviceContext* context() { return g_context; }

static void createRenderTarget() {
    ID3D11Texture2D* back = nullptr;
    g_swapChain->GetBuffer(0, IID_PPV_ARGS(&back));
    g_device->CreateRenderTargetView(back, nullptr, &g_rtv);
    back->Release();
}
static void cleanupRenderTarget() {
    if (g_rtv) g_rtv->Release(), g_rtv = nullptr;
}
static bool createDevice(HWND hwnd) {
    DXGI_SWAP_CHAIN_DESC sd = {};
    sd.BufferCount = 2;
    sd.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.OutputWindow = hwnd;
    sd.SampleDesc.Count = 1;
    sd.Windowed = TRUE;
    sd.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;
    const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_0};
    D3D_FEATURE_LEVEL got;
    HRESULT hr = D3D11CreateDeviceAndSwapChain(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, levels, 2,
                                               D3D11_SDK_VERSION, &sd, &g_swapChain, &g_device, &got, &g_context);
    if (hr == DXGI_ERROR_UNSUPPORTED)
        hr = D3D11CreateDeviceAndSwapChain(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, levels, 2, D3D11_SDK_VERSION, &sd,
                                           &g_swapChain, &g_device, &got, &g_context);
    if (FAILED(hr)) return false;
    createRenderTarget();
    return true;
}
static void cleanupDevice() {
    cleanupRenderTarget();
    if (g_point) g_point->Release(), g_point = nullptr;
    if (g_swapChain) g_swapChain->Release(), g_swapChain = nullptr;
    if (g_context) g_context->Release(), g_context = nullptr;
    if (g_device) g_device->Release(), g_device = nullptr;
}

static void usePointSampler(const ImDrawList*, const ImDrawCmd*) { g_context->PSSetSamplers(0, 1, &g_point); }

void image(void* srv, float w, float h, bool nearest) {
    if (nearest && !g_point) {
        D3D11_SAMPLER_DESC d = {};
        d.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
        d.AddressU = d.AddressV = d.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        d.ComparisonFunc = D3D11_COMPARISON_ALWAYS;
        g_device->CreateSamplerState(&d, &g_point);
    }
    nearest = nearest && g_point;
    if (nearest) ImGui::GetWindowDrawList()->AddCallback(usePointSampler, nullptr);
    ImGui::Image(ImTextureID(srv), ImVec2(w, h));
    if (nearest) ImGui::GetWindowDrawList()->AddCallback(ImDrawCallback_ResetRenderState, nullptr);
}

void image(void* srv, float w, float h, bool nearest, int quarterTurns) {
    const int q = ((quarterTurns % 4) + 4) % 4;
    if (q == 0) {
        image(srv, w, h, nearest);
        return;
    }
    if (nearest && !g_point) {
        D3D11_SAMPLER_DESC d = {};
        d.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
        d.AddressU = d.AddressV = d.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        d.ComparisonFunc = D3D11_COMPARISON_ALWAYS;
        g_device->CreateSamplerState(&d, &g_point);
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
    if (nearest) dl->AddCallback(ImDrawCallback_ResetRenderState, nullptr);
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
    if (srv) srv->Release(), srv = nullptr;
    if (tex) tex->Release(), tex = nullptr;
    w = h = 0;
}

void Texture::upload(const std::vector<uint32_t>& rgba, int W, int H) {
    if (W <= 0 || H <= 0 || rgba.size() < size_t(W) * size_t(H)) return;
    if (W != w || H != h) {
        release();
        D3D11_TEXTURE2D_DESC d = {};
        d.Width = UINT(W);
        d.Height = UINT(H);
        d.MipLevels = 1;
        d.ArraySize = 1;
        d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        d.SampleDesc.Count = 1;
        d.Usage = D3D11_USAGE_DEFAULT;
        d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        if (FAILED(g_device->CreateTexture2D(&d, nullptr, &tex))) return;
        g_device->CreateShaderResourceView(tex, nullptr, &srv);
        w = W;
        h = H;
    }
    g_context->UpdateSubresource(tex, 0, nullptr, rgba.data(), UINT(W * 4), 0);
}

}  // namespace neo2p::core::gui

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND, UINT, WPARAM, LPARAM);

namespace neo2p::core::gui {

static std::vector<std::wstring> g_dropped;
static bool g_snapshotWanted = false;
static bool g_offscreen = false;  // NEO2P_GUI_OFFSCREEN: the mouse is what the test script posts
static ImFont* g_large = nullptr;
static std::wstring g_shotFile;  // requestScreenshot: written after this frame is drawn
static std::function<void(bool, const std::string&)> g_shotDone;
static std::function<void()> g_onClose, g_onEndSession;  // AppOptions'
static std::wstring g_endSessionReason;
static bool g_quit = false;  // quit(): the loop ends after this frame

void quit() { g_quit = true; }

// ------------------------------------------------------------------ kept from the last run (gui_dx11.h: state())
static nlohmann::json g_state = nlohmann::json::object();
nlohmann::json& state() { return g_state; }

static std::filesystem::path stateFile() { return errorlog::directory() / "neo2p-view_state.json"; }

static nlohmann::json readStateFile() {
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

// This kind of window's entry: its state taken, its place (GetWindowPlacement's normal rectangle) into wp when it is
// still on a display; false: no place kept (or none usable), the default one stays.
static bool loadKept(const std::string& kind, WINDOWPLACEMENT& wp) {
    const nlohmann::json all = readStateFile();
    const auto it = all.find(kind);
    if (it == all.end() || !it->is_object()) return false;
    if (it->contains("state") && (*it)["state"].is_object()) g_state = (*it)["state"];
    try {
        const nlohmann::json& w = it->at("window");
        RECT r{w.at("left").get<LONG>(), w.at("top").get<LONG>(), w.at("right").get<LONG>(), w.at("bottom").get<LONG>()};
        if (r.right - r.left < 200 || r.bottom - r.top < 150) return false;
        // On a display that is there now (a monitor taken away since: the default place), with its title bar within reach.
        const RECT title{r.left + 40, r.top, r.right - 40, r.top + 30};
        if (!MonitorFromRect(&title, MONITOR_DEFAULTTONULL)) return false;
        wp = WINDOWPLACEMENT{};
        wp.length = sizeof(wp);
        wp.rcNormalPosition = r;
        wp.showCmd = w.value("maximized", false) ? SW_SHOWMAXIMIZED : SW_SHOWNORMAL;
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

// The entry written: the window's place as it is now and state(); the other kinds' entries kept.
static void saveKept(const std::string& kind, const WINDOWPLACEMENT& wp) {
    if (!wp.length) return;  // its place could not be read
    const bool maximized = wp.showCmd == SW_SHOWMAXIMIZED || (wp.showCmd == SW_SHOWMINIMIZED && (wp.flags & WPF_RESTORETOMAXIMIZED));
    nlohmann::json all = readStateFile();
    all[kind] = {{"window",
                  {{"left", wp.rcNormalPosition.left}, {"top", wp.rcNormalPosition.top}, {"right", wp.rcNormalPosition.right},
                   {"bottom", wp.rcNormalPosition.bottom}, {"maximized", maximized}}},
                 {"state", g_state.is_object() ? g_state : nlohmann::json::object()}};
    std::error_code ec;
    std::filesystem::path tmp = stateFile();
    tmp += ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary);
        out << all.dump(1) << "\n";
        if (!out.flush()) return;
    }
    std::filesystem::rename(tmp, stateFile(), ec);
}

static std::string narrow(const wchar_t* w) {
    std::string s;
    for (; w && *w; ++w) s += char(*w < 128 ? *w : '_');
    return s;
}

static std::wstring g_autoShot;  // screenshotAndExit
static double g_autoShotAfterS = 3;
void screenshotAndExit(const std::wstring& file, double afterS) { g_autoShot = file, g_autoShotAfterS = afterS; }

void requestScreenshot(const std::wstring& file, std::function<void(bool, const std::string&)> done) {
    g_shotFile = file;
    g_shotDone = std::move(done);
}

static bool writeBackBufferPng(const std::wstring& file, std::string& err);

void adoptDevice(ID3D11Device* device, ID3D11DeviceContext* context, IDXGISwapChain* swapChain) {
    g_device = device, g_context = context, g_swapChain = swapChain;
}

void screenshotAfterRender() {
    if (g_shotFile.empty()) return;  // requestScreenshot: this frame, as drawn
    std::string err;
    const bool ok = writeBackBufferPng(g_shotFile, err);
    g_shotFile.clear();
    if (auto done = std::move(g_shotDone)) done(ok, err);
    g_shotDone = nullptr;
}

ImFont* largeFont() { return g_large; }

static std::string utf8(const std::wstring& w) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), int(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(size_t(std::max(n, 0)), '\0');
    if (n > 0) WideCharToMultiByte(CP_UTF8, 0, w.c_str(), int(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}

void ScreenshotButton::draw(const char* prefix, float h,
                            const std::function<void(const std::string&, const std::string&)>& done) {
    const ImVec2 p0 = ImGui::GetCursorScreenPos(), size(width(h), h);
    const bool clicked = ImGui::InvisibleButton("##screenshot", size);
    const bool hovered = ImGui::IsItemHovered();
    if (armed_) {  // the frame after the click: this one is saved, as drawn
        armed_ = false;
        std::wstring dir;
        PWSTR pics = nullptr;
        if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_Pictures, 0, nullptr, &pics))) dir = pics;
        if (pics) CoTaskMemFree(pics);
        if (dir.empty()) {
            wchar_t buf[MAX_PATH];
            const DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
            dir.assign(buf, n);
            dir.resize(dir.find_last_of(L'\\') == std::wstring::npos ? 0 : dir.find_last_of(L'\\'));
        }
        const std::time_t now = std::time(nullptr);
        std::tm tm{};
        localtime_s(&tm, &now);
        wchar_t stamp[32];
        std::wcsftime(stamp, 32, L"%Y%m%d_%H%M%S", &tm);
        // Two in one second (or from two windows): _2, _3, ...; the name is taken by creating the file
        // (CREATE_NEW), so an earlier one is never written over.
        const std::wstring base = dir + L"\\" + std::wstring(prefix, prefix + std::strlen(prefix)) + L"_" + stamp;
        std::wstring file = base + L".png";
        std::string why;
        for (int n = 2;; ++n) {
            const HANDLE h = CreateFileW(file.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (h != INVALID_HANDLE_VALUE) {
                CloseHandle(h);
                break;
            }
            const DWORD e = GetLastError();
            if (e != ERROR_FILE_EXISTS || n >= 1000) {
                char b[96];
                std::snprintf(b, sizeof(b), "no new file name could be made (error %lu)", static_cast<unsigned long>(e));
                why = b;
                break;
            }
            file = base + L"_" + std::to_wstring(n) + L".png";
        }
        if (!why.empty()) {  // nothing written, nothing taken over
            at_ = ImGui::GetTime(), ok_ = false;
            if (done) done(utf8(file), why);
        } else requestScreenshot(file, [this, file, done](bool ok, const std::string& err) {
            at_ = ImGui::GetTime(), ok_ = ok;
            if (ok) last_ = utf8(file);
            else DeleteFileW(file.c_str());  // the name taken above, nothing (or part) written
            if (done) done(utf8(file), ok ? std::string() : err);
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

// The back buffer (R8G8B8A8) as pixels; false if it cannot be read.
static bool readBackBuffer(std::vector<uint32_t>& px, UINT& w, UINT& h) {
    ID3D11Texture2D* back = nullptr;
    if (FAILED(g_swapChain->GetBuffer(0, IID_PPV_ARGS(&back)))) return false;
    D3D11_TEXTURE2D_DESC d;
    back->GetDesc(&d);
    d.Usage = D3D11_USAGE_STAGING;
    d.BindFlags = 0;
    d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    d.MiscFlags = 0;
    ID3D11Texture2D* staging = nullptr;
    bool ok = SUCCEEDED(g_device->CreateTexture2D(&d, nullptr, &staging));
    if (ok) {
        g_context->CopyResource(staging, back);
        D3D11_MAPPED_SUBRESOURCE m;
        ok = SUCCEEDED(g_context->Map(staging, 0, D3D11_MAP_READ, 0, &m));
        if (ok) {
            w = d.Width, h = d.Height;
            px.resize(size_t(w) * h);
            for (UINT y = 0; y < h; ++y)
                std::memcpy(&px[size_t(y) * w], static_cast<const uint8_t*>(m.pData) + size_t(y) * m.RowPitch, size_t(w) * 4);
            g_context->Unmap(staging, 0);
        }
        staging->Release();
    }
    back->Release();
    return ok;
}

// The back buffer as a PNG (Windows Imaging Component; 24-bit BGR, no alpha).
static bool writeBackBufferPng(const std::wstring& file, std::string& err) {
    std::vector<uint32_t> px;
    UINT w = 0, h = 0;
    if (!readBackBuffer(px, w, h)) return err = "the window's image could not be read", false;
    std::vector<uint8_t> bgr(size_t(w) * h * 3);
    for (size_t i = 0; i < px.size(); ++i) {
        const uint32_t v = px[i];  // R, G, B, A in memory order
        bgr[i * 3 + 0] = uint8_t(v >> 16), bgr[i * 3 + 1] = uint8_t(v >> 8), bgr[i * 3 + 2] = uint8_t(v);
    }
    // The GUIDs written out here (CLSID_WICImagingFactory, the PNG container, 24bppBGR), so nothing
    // more than ole32 is linked.
    static const GUID kFactory = {0xcacaf262, 0x9370, 0x4615, {0xa1, 0x3b, 0x9f, 0x55, 0x39, 0xda, 0x4c, 0x0a}};
    static const GUID kPng = {0x1b7cfaf4, 0x713f, 0x473c, {0xbb, 0xcd, 0x61, 0x37, 0x42, 0x5f, 0xae, 0xaf}};
    static const GUID k24Bgr = {0x6fddc324, 0x4e03, 0x4bfe, {0xb1, 0x85, 0x3d, 0x77, 0x76, 0x8d, 0xc9, 0x0c}};
    const HRESULT init = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    IWICImagingFactory* f = nullptr;
    IWICStream* st = nullptr;
    IWICBitmapEncoder* enc = nullptr;
    IWICBitmapFrameEncode* fr = nullptr;
    HRESULT hr = CoCreateInstance(kFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&f));
    if (SUCCEEDED(hr)) hr = f->CreateStream(&st);
    if (SUCCEEDED(hr)) hr = st->InitializeFromFilename(file.c_str(), GENERIC_WRITE);
    if (SUCCEEDED(hr)) hr = f->CreateEncoder(kPng, nullptr, &enc);
    if (SUCCEEDED(hr)) hr = enc->Initialize(st, WICBitmapEncoderNoCache);
    if (SUCCEEDED(hr)) hr = enc->CreateNewFrame(&fr, nullptr);
    if (SUCCEEDED(hr)) hr = fr->Initialize(nullptr);
    if (SUCCEEDED(hr)) hr = fr->SetSize(w, h);
    WICPixelFormatGUID fmt = k24Bgr;
    if (SUCCEEDED(hr)) hr = fr->SetPixelFormat(&fmt);
    if (SUCCEEDED(hr) && fmt != k24Bgr) hr = E_FAIL;
    if (SUCCEEDED(hr)) hr = fr->WritePixels(h, w * 3, UINT(bgr.size()), bgr.data());
    if (SUCCEEDED(hr)) hr = fr->Commit();
    if (SUCCEEDED(hr)) hr = enc->Commit();
    if (fr) fr->Release();
    if (enc) enc->Release();
    if (st) st->Release();
    if (f) f->Release();
    if (SUCCEEDED(init)) CoUninitialize();
    if (FAILED(hr)) {
        char b[64];
        std::snprintf(b, sizeof(b), "PNG not written (HRESULT 0x%08lX)", static_cast<unsigned long>(hr));
        return err = b, false;
    }
    return true;
}

void revealInFileManager(const std::wstring& path) {
    const std::wstring args = L"/select,\"" + path + L"\"";
    ShellExecuteW(nullptr, L"open", L"explorer.exe", args.c_str(), nullptr, SW_SHOWNORMAL);
}
const char* fileManagerName() { return "Explorer"; }

bool decodePng(const uint8_t* data, size_t size, std::vector<uint32_t>& rgba, int& W, int& H) {
    // (the GUIDs written out, as in writePng: CLSID_WICImagingFactory, 32bppRGBA)
    static const GUID kFactory = {0xcacaf262, 0x9370, 0x4615, {0xa1, 0x3b, 0x9f, 0x55, 0x39, 0xda, 0x4c, 0x0a}};
    static const GUID k32Rgba = {0xf5c7ad2d, 0x6a8d, 0x43dd, {0xa7, 0xa8, 0xa2, 0x99, 0x35, 0x26, 0x1a, 0xe9}};
    const HRESULT init = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    IWICImagingFactory* f = nullptr;
    IWICStream* st = nullptr;
    IWICBitmapDecoder* dec = nullptr;
    IWICBitmapFrameDecode* fr = nullptr;
    IWICFormatConverter* conv = nullptr;
    UINT w = 0, h = 0;
    HRESULT hr = CoCreateInstance(kFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&f));
    if (SUCCEEDED(hr)) hr = f->CreateStream(&st);
    if (SUCCEEDED(hr)) hr = st->InitializeFromMemory(const_cast<BYTE*>(data), DWORD(size));
    if (SUCCEEDED(hr)) hr = f->CreateDecoderFromStream(st, nullptr, WICDecodeMetadataCacheOnDemand, &dec);
    if (SUCCEEDED(hr)) hr = dec->GetFrame(0, &fr);
    if (SUCCEEDED(hr)) hr = f->CreateFormatConverter(&conv);
    if (SUCCEEDED(hr)) hr = conv->Initialize(fr, k32Rgba, WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom);
    if (SUCCEEDED(hr)) hr = conv->GetSize(&w, &h);
    if (SUCCEEDED(hr)) {
        rgba.assign(size_t(w) * h, 0);
        hr = conv->CopyPixels(nullptr, w * 4, UINT(rgba.size() * 4), reinterpret_cast<BYTE*>(rgba.data()));
    }
    if (conv) conv->Release();
    if (fr) fr->Release();
    if (dec) dec->Release();
    if (st) st->Release();
    if (f) f->Release();
    if (SUCCEEDED(init)) CoUninitialize();
    W = int(w), H = int(h);
    return SUCCEEDED(hr) && w > 0 && h > 0;
}

static bool writeBackBuffer(const std::wstring& file) {
    ID3D11Texture2D* back = nullptr;
    if (FAILED(g_swapChain->GetBuffer(0, IID_PPV_ARGS(&back)))) return false;
    D3D11_TEXTURE2D_DESC d;
    back->GetDesc(&d);
    d.Usage = D3D11_USAGE_STAGING;
    d.BindFlags = 0;
    d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    d.MiscFlags = 0;
    ID3D11Texture2D* staging = nullptr;
    bool ok = SUCCEEDED(g_device->CreateTexture2D(&d, nullptr, &staging));
    if (ok) {
        g_context->CopyResource(staging, back);
        D3D11_MAPPED_SUBRESOURCE m;
        ok = SUCCEEDED(g_context->Map(staging, 0, D3D11_MAP_READ, 0, &m));
        if (ok) {
            std::vector<uint32_t> px(size_t(d.Width) * d.Height);
            for (UINT y = 0; y < d.Height; ++y)
                std::memcpy(&px[size_t(y) * d.Width], static_cast<const uint8_t*>(m.pData) + size_t(y) * m.RowPitch, size_t(d.Width) * 4);
            g_context->Unmap(staging, 0);
            ok = writeBmp(std::filesystem::path(file), int(d.Width), int(d.Height), px);
        }
        staging->Release();
    }
    back->Release();
    return ok;
}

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

static LRESULT WINAPI wndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    // Offscreen, the real cursor is elsewhere: Windows answers the posted moves with WM_MOUSELEAVE,
    // which would make ImGui drop the posted clicks.
    if (g_offscreen && msg == WM_MOUSELEAVE) return 0;
    if (ImGui_ImplWin32_WndProcHandler(hwnd, msg, wp, lp)) return true;
    switch (msg) {
    case kSnapshotMessage:
        g_snapshotWanted = true;
        return 0;
    case WM_DROPFILES: {
        HDROP drop = reinterpret_cast<HDROP>(wp);
        const UINT n = DragQueryFileW(drop, 0xFFFFFFFF, nullptr, 0);
        for (UINT i = 0; i < n; ++i) {
            const UINT len = DragQueryFileW(drop, i, nullptr, 0);
            std::wstring s(len, L'\0');
            DragQueryFileW(drop, i, s.data(), len + 1);
            g_dropped.push_back(s);
        }
        DragFinish(drop);
        return 0;
    }
    case WM_SIZE:
        if (wp != SIZE_MINIMIZED) g_resizeW = LOWORD(lp), g_resizeH = HIWORD(lp);
        return 0;
    case WM_SYSCOMMAND:
        if ((wp & 0xfff0) == SC_KEYMENU) return 0;
        break;
    case WM_CLOSE:
        // (not DefWindowProc, which destroys the window here: run() takes the tool down with the window still there, hidden,
        // reads its place for the next run, and destroys it last)
        if (!g_onClose) g_quit = true;  // the loop ends after this frame
        else g_onClose();               // the tool quits when it is ready
        return 0;
    case WM_QUERYENDSESSION:
        if (g_onEndSession) ShutdownBlockReasonCreate(hwnd, g_endSessionReason.c_str());
        return TRUE;
    case WM_ENDSESSION:
        if (wp && g_onEndSession) {  // once: the session ends (Windows may end the process when this returns)
            const std::function<void()> f = std::move(g_onEndSession);
            g_onEndSession = nullptr;
            f();
            g_quit = true;
        }
        ShutdownBlockReasonDestroy(hwnd);
        return 0;
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

static bool exists(const wchar_t* path) { return GetFileAttributesW(path) != INVALID_FILE_ATTRIBUTES; }

int run(HINSTANCE inst, const AppOptions& opt, const std::function<void(float)>& setup,
        const std::function<void(float)>& frame, const std::function<void()>& teardown) {
    ImGui_ImplWin32_EnableDpiAwareness();
    const float scale = ImGui_ImplWin32_GetDpiScaleForMonitor(MonitorFromPoint(POINT{0, 0}, MONITOR_DEFAULTTOPRIMARY));
    HICON icon = nullptr, iconSmall = nullptr;
    if (opt.iconResource) {
        icon = static_cast<HICON>(LoadImageW(inst, MAKEINTRESOURCEW(opt.iconResource), IMAGE_ICON, GetSystemMetrics(SM_CXICON),
                                             GetSystemMetrics(SM_CYICON), LR_DEFAULTCOLOR));
        iconSmall = static_cast<HICON>(LoadImageW(inst, MAKEINTRESOURCEW(opt.iconResource), IMAGE_ICON,
                                                  GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON), LR_DEFAULTCOLOR));
    }
    WNDCLASSEXW wc = {sizeof(wc), CS_CLASSDC, wndProc, 0, 0, inst, icon ? icon : LoadIcon(nullptr, IDI_APPLICATION),
                      LoadCursor(nullptr, IDC_ARROW), nullptr, nullptr, opt.className, iconSmall};
    RegisterClassExW(&wc);
    const RECT r = neo2p::ui::defaultWindowRect(int(opt.width * scale), int(opt.height * scale));
    // The title with the build (app_version.h), when the program set it.
    std::wstring title = opt.title;
    if (const std::string v = appVersion().text(); !v.empty()) title += L"  -  " + std::wstring(v.begin(), v.end());
    const std::string kind = narrow(opt.className);  // its entry in the kept state
    const bool keeps = !(_wgetenv(L"NEO2P_GUI_OFFSCREEN") && *_wgetenv(L"NEO2P_GUI_OFFSCREEN"));
    HWND hwnd = CreateWindowW(wc.lpszClassName, title.c_str(), WS_OVERLAPPEDWINDOW, r.left, r.top, r.right - r.left, r.bottom - r.top,
                              nullptr, nullptr, inst, nullptr);
    if (!createDevice(hwnd)) {
        cleanupDevice();
        MessageBoxW(nullptr, L"Failed to initialize Direct3D 11.", opt.title, MB_ICONERROR);
        return 1;
    }
    if (opt.acceptFiles) DragAcceptFiles(hwnd, TRUE);
    g_onClose = opt.onClose, g_onEndSession = opt.onEndSession;
    g_endSessionReason = opt.endSessionReason ? opt.endSessionReason : L"";
    // Offscreen (tests) the window is never shown (tests put no window on the screen); its handle goes
    // to <prefix>_hwnd.txt for the script, which cannot find a hidden window as the process's main window.
    if (const wchar_t* e = _wgetenv(L"NEO2P_GUI_OFFSCREEN"); e && *e) {
        if (FILE* f = _wfopen((std::wstring(e) + L"_hwnd.txt").c_str(), L"w")) {
            std::fprintf(f, "%lld\n", (long long)(intptr_t)hwnd);
            std::fclose(f);
        }
    } else {
        WINDOWPLACEMENT kept;
        if (loadKept(kind, kept)) SetWindowPlacement(hwnd, &kept);  // where it was last time (shown, maximized if it was)
        else ShowWindow(hwnd, SW_SHOWDEFAULT);
        UpdateWindow(hwnd);
    }
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImPlot::CreateContext();  // the series plots
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    if (opt.docking) io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    neo2p::ui::applyTheme(ImGui::GetStyle(), neo2p::core::guiTheme());  // the colours: slate, or the settings file's (ui_theme.h)
    ImGui::GetStyle().ScaleAllSizes(scale);
    {  // ImPlot's sizes with the display scale; plots may be small (a row of traces each)
        ImPlotStyle& ps = ImPlot::GetStyle();
        for (ImVec2* v : {&ps.PlotPadding, &ps.LabelPadding, &ps.LegendPadding, &ps.LegendInnerPadding, &ps.LegendSpacing,
                          &ps.MousePosPadding, &ps.AnnotationPadding, &ps.MajorTickLen, &ps.MinorTickLen, &ps.PlotDefaultSize})
            v->x *= scale, v->y *= scale;
        ps.PlotMinSize = ImVec2(60 * scale, 30 * scale);
    }
    const float size = 15.0f * scale;  // a little smaller than the first versions' 17 
    static const ImWchar baseRanges[] = {0x20, 0xff, 0x370, 0x3ff, 0x2264, 0x2265, 0};  // + Greek (π, Δ: tooltips, ΔF/F)
    if (exists(L"C:\\Windows\\Fonts\\segoeui.ttf"))
        io.Fonts->AddFontFromFileTTF("C:\\Windows\\Fonts\\segoeui.ttf", size, nullptr, baseRanges);
    else
        io.Fonts->AddFontDefault();
    if (opt.japanese) {
        // Kana and the common kanji from a Japanese system font, merged into the UI font.
        const char* fonts[] = {"C:\\Windows\\Fonts\\meiryo.ttc", "C:\\Windows\\Fonts\\YuGothM.ttc",
                               "C:\\Windows\\Fonts\\msgothic.ttc"};
        // Plus a few symbols outside imgui's Japanese ranges (arrows, dashes, minus), kept for the
        // atlas's lifetime.
        static ImVector<ImWchar> ranges;
        if (ranges.empty()) {
            ImFontGlyphRangesBuilder b;
            b.AddRanges(io.Fonts->GetGlyphRangesJapanese());
            b.AddText("\xE2\x86\x92\xE2\x86\x90\xE2\x86\x91\xE2\x86\x93\xE2\x80\x93\xE2\x80\x94\xE2\x80\xA6\xE2\x88\x92\xE2\x89\x88");  // → ← ↑ ↓ – — … − ≈
            b.AddChar(0x2264);  // ≤
            b.AddChar(0x2265);  // ≥
            b.BuildRanges(&ranges);
        }
        for (const char* f : fonts) {
            wchar_t w[MAX_PATH];
            MultiByteToWideChar(CP_ACP, 0, f, -1, w, MAX_PATH);
            if (!exists(w)) continue;
            ImFontConfig cfg;
            cfg.MergeMode = true;
            io.Fonts->AddFontFromFileTTF(f, size, &cfg, ranges.Data);
            break;
        }
    }
    // The large font (largeFont()): Segoe UI Semibold, a third larger than the UI font.
    for (const wchar_t* f : {L"C:\\Windows\\Fonts\\seguisb.ttf", L"C:\\Windows\\Fonts\\segoeuib.ttf"})
        if (exists(f)) {
            char a[MAX_PATH];
            WideCharToMultiByte(CP_ACP, 0, f, -1, a, MAX_PATH, nullptr, nullptr);
            g_large = io.Fonts->AddFontFromFileTTF(a, std::round(size * 1.3f));
            break;
        }
    ImGui_ImplWin32_Init(hwnd);
    ImGui_ImplDX11_Init(g_device, g_context);
    if (setup) setup(scale);
    // NEO2P_GUI_OFFSCREEN (tests, gui_dx11.h): drawn, not presented; snapshots on request.
    std::wstring offscreen;
    if (const wchar_t* e = _wgetenv(L"NEO2P_GUI_OFFSCREEN")) offscreen = e;
    g_offscreen = !offscreen.empty();
    // In a hidden-window regression only, exercise the *real* DXGI
    // background Present path as well as the usual pre-Present snapshots.
    const bool backgroundTest = g_offscreen && _wgetenv(L"NEO2P_GUI_TEST_BACKGROUND_PRESENT");
    bool occluded = false;
    int snapshots = 0;
    const auto started = std::chrono::steady_clock::now();
    bool firstShot = !offscreen.empty();
    bool done = false;
    bool shotAsked = false, shotOk = true;  // screenshotAndExit
    while (!done) {
        const auto frameStart = std::chrono::steady_clock::now();
        MSG msg;
        while (PeekMessageW(&msg, nullptr, 0U, 0U, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
            if (msg.message == WM_QUIT) done = true;
        }
        if (done || g_quit) break;
        if (g_resizeW && g_resizeH) {
            cleanupRenderTarget();
            g_swapChain->ResizeBuffers(0, g_resizeW, g_resizeH, DXGI_FORMAT_UNKNOWN, 0);
            g_resizeW = g_resizeH = 0;
            createRenderTarget();
        }
        if (!g_autoShot.empty() && !shotAsked &&
            std::chrono::steady_clock::now() - started > std::chrono::duration<double>(g_autoShotAfterS)) {
            shotAsked = true;  // this frame, as drawn; then the program ends
            requestScreenshot(g_autoShot, [&shotOk](bool ok, const std::string&) { shotOk = ok, g_quit = true; });
        }
        ImGui_ImplDX11_NewFrame();
        ImGui_ImplWin32_NewFrame();
        ImGui::NewFrame();
        neo2p::ui::creditFooter(scale);  // before the tool's windows, which fit above it
        frame(scale);
        if (!offscreen.empty()) {  // tests: an ID conflict under the mouse (ImGui's popup) into a file, once per ID
            static std::vector<ImGuiID> seen;
            const ImGuiContext& g = *GImGui;
            if (g.HoveredIdPreviousFrameItemCount > 1 &&
                std::find(seen.begin(), seen.end(), g.HoveredIdPreviousFrame) == seen.end()) {
                seen.push_back(g.HoveredIdPreviousFrame);
                if (FILE* f = _wfopen((offscreen + L"_idconflicts.txt").c_str(), L"a")) {
                    std::fprintf(f, "ID 0x%08X: %d items, mouse %.0f %.0f\n", g.HoveredIdPreviousFrame,
                                 g.HoveredIdPreviousFrameItemCount, g.IO.MousePos.x, g.IO.MousePos.y);
                    std::fclose(f);
                }
            }
        }
        ImGui::Render();
        const ImVec4 bg = ImGui::GetStyle().Colors[ImGuiCol_WindowBg];  // the theme's
        const float clear[4] = {bg.x, bg.y, bg.z, 1.0f};
        g_context->OMSetRenderTargets(1, &g_rtv, nullptr);
        g_context->ClearRenderTargetView(g_rtv, clear);
        ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
        screenshotAfterRender();
        if (g_offscreen) {
            if (firstShot && std::chrono::steady_clock::now() - started > std::chrono::seconds(3)) firstShot = false, g_snapshotWanted = true;
            if (g_snapshotWanted) {
                g_snapshotWanted = false;
                writeBackBuffer(offscreen + L"_" + std::to_wstring(snapshots++) + L".bmp");
            }
        }
        if (!g_offscreen || backgroundTest) {
            // Present(1,0) may block/throttle the message/render thread when
            // the window is covered. Never wait for a display dependency:
            // WAS_STILL_DRAWING/STATUS_OCCLUDED can drop this presentation,
            // not the next GUI frame or the polling of background jobs.
            const bool background = backgroundTest || occluded || IsIconic(hwnd) || GetForegroundWindow()!=hwnd;
            const HRESULT hr = g_swapChain->Present(background ? 0 : 1, DXGI_PRESENT_DO_NOT_WAIT);
            occluded = hr == DXGI_STATUS_OCCLUDED;
            if (backgroundTest) {
                if (FILE* f = _wfopen((offscreen + L"_frame_times.txt").c_str(), L"a")) {
                    std::fprintf(f, "%.6f 0x%08lX\n", std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count(), (unsigned long)hr);
                    std::fclose(f);
                }
            }
            // ~2 Hz when hidden/covered/inactive, ~60 Hz when active.
            // Wake promptly on window messages (including restore/input)
            // instead of busy-spinning or waiting on a synchronized Present.
            const auto period = std::chrono::milliseconds(background || occluded ? 500 : 16);
            const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(frameStart + period - std::chrono::steady_clock::now());
            if (remaining.count() > 0)
                MsgWaitForMultipleObjectsEx(0, nullptr, static_cast<DWORD>(remaining.count()), QS_ALLINPUT, MWMO_INPUTAVAILABLE);
            continue;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(16));
    }
    // Closing (2026-11-27): the window goes from the screen at once, then the tool is taken down. Its teardown waits for
    // the jobs still running to stop (they are asked to, and stop at their next check: an extraction after the plane
    // it is on); with the window still shown meanwhile it looked hung, which the user (or the system) then ended by
    // force.
    WINDOWPLACEMENT placed{};
    placed.length = sizeof(placed);
    if (!GetWindowPlacement(hwnd, &placed)) placed.length = 0;
    ShowWindow(hwnd, SW_HIDE);
    if (teardown) teardown();  // release textures etc. while the device is still there
    if (keeps) saveKept(kind, placed);  // after the teardown: the tool has filled state()
    ImGui_ImplDX11_Shutdown();
    ImGui_ImplWin32_Shutdown();
    ImPlot::DestroyContext();
    ImGui::DestroyContext();
    cleanupDevice();
    DestroyWindow(hwnd);
    UnregisterClassW(wc.lpszClassName, wc.hInstance);
    return shotOk ? 0 : 1;
}

}  // namespace neo2p::core::gui
