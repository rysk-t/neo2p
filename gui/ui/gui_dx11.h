// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The window, Direct3D 11 and ImGui set up for neo2p-view's windows.
#pragma once

#ifdef _WIN32
#include <windows.h>
#include <d3d11.h>
#else
// macOS (gui_metal.mm): the same interface over Metal. A texture is an MTLTexture (srv: its pointer, retained,
// the ImTextureID of ImGui::Image); there is no device handle for the callers.
#endif

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

struct ImFont;

#include <nlohmann/json.hpp>

namespace neo2p::core::gui {

#ifdef _WIN32
ID3D11Device* device();
ID3D11DeviceContext* context();
#endif

// RGBA texture for ImGui::Image, recreated when the size changes.
struct Texture {
#ifdef _WIN32
    ID3D11Texture2D* tex = nullptr;
    ID3D11ShaderResourceView* srv = nullptr;
#else
    void* tex = nullptr;  // unused on macOS
    void* srv = nullptr;  // the MTLTexture
#endif
    int w = 0, h = 0;
    void release();
    void upload(const std::vector<uint32_t>& rgba, int W, int H);
    ~Texture() { release(); }
};

// A PNG in memory decoded to RGBA (straight alpha, R G B A in memory order: Texture::upload's), with the system's codec
// (WIC on Windows, ImageIO on macOS). For the logo on the start screen .
bool decodePng(const uint8_t* data, size_t size, std::vector<uint32_t>& rgba, int& W, int& H);

// The file (or folder) shown in the system's file manager, selected: Finder on macOS, Explorer on Windows .
void revealInFileManager(const std::wstring& path);
const char* fileManagerName();  // "Finder" / "Explorer"

// ImGui::Image with the GPU's filtering chosen: nearest = point sampling (pixels as blocks), else
// the backend's linear filtering.
void image(void* srv, float w, float h, bool nearest);
// The same turned clockwise by quarterTurns x 90 degrees (w, h: the turned size on the screen).
void image(void* srv, float w, float h, bool nearest, int quarterTurns);

// A cross through the centre of an image drawn at screen position (x, y), w x h, in the current window
// (the acquisition software's Reticle): open at the centre so the pixels there stay
// visible; a light line over a dark one, to show on any colours. Display only.
void reticle(float x, float y, float w, float h, float scale);

// Text on a box of colour bg, `height` tall, with a mark before it (drawn: the UI font has no ● / ■).
// For states that must stand out (status_bar.h). Colours as ImU32 (IM_COL32).
enum class Mark { none, dot, square };
void badge(const char* text, uint32_t bg, uint32_t fg, float height, Mark mark = Mark::none);
float badgeWidth(const char* text, float height, Mark mark = Mark::none);  // what badge() takes

// A larger, semibold font (Latin only; null if none) for the few buttons that must read at a glance
// (the acquisition software's Live / Snap / Run Acquisition): ImGui::PushFont / PopFont.
ImFont* largeFont();

// The window as drawn in this frame (the back buffer, before it is shown) to a PNG at `file`, once the
// frame is drawn (ScreenshotButton); done(ok, why not) then, on this thread.
void requestScreenshot(const std::wstring& file, std::function<void(bool, const std::string&)> done);

#ifdef _WIN32
// A program with its own window and Direct3D device rather than run(): its device for
// ScreenshotButton (and Texture), and screenshotAfterRender() after ImGui_ImplDX11_RenderDrawData each frame
// writes the screenshot asked for (run() does both itself).
void adoptDevice(ID3D11Device* device, ID3D11DeviceContext* context, IDXGISwapChain* swapChain);
void screenshotAfterRender();
#endif

// The camera button (in a top bar or a footer), width(h) by h:
// clicked, the window as drawn in the next frame (so without the button's tooltip) is saved as
// Pictures\<prefix>_YYYYMMDD_HHMMSS.png (the exe's folder if there is no Pictures; prefix ASCII). The
// camera is green for 1.5 s once it is written, red if not; done(file, why not: empty if written) then.
// A name already taken (two in one second) gets _2, _3, ...
class ScreenshotButton {
public:
    static float width(float h) { return h * 1.3f; }
    void draw(const char* prefix, float h, const std::function<void(const std::string&, const std::string&)>& done);

private:
    bool armed_ = false, ok_ = false;
    double at_ = -10;
    std::string last_;
};

#ifndef _WIN32
typedef void* HINSTANCE;  // macOS: no instance handle (null)
#endif

struct AppOptions {
    const wchar_t* className = L"neo2p_gui";
    const wchar_t* title = L"neo2p";
    int width = 1300;                // at 100 % scaling
    int height = 0;                  // the same; 0 = the display less the taskbar (window_placement.h)
    bool japanese = false;           // merge a Japanese font (Meiryo / Yu Gothic) into the UI font
    int iconResource = 1;            // the exe's ICON resource for the window (res/neo2p.rc; 0 or not there: Windows' default)
    bool acceptFiles = false;        // files and folders can be dropped on the window (takeDroppedFiles)
    bool docking = false;            // ImGui windows can be docked (as tabs, or side by side) in a DockSpace
    // The window's close (its X button, Alt+F4, WM_CLOSE): unset, the window closes at once; set, this
    // is called instead and the tool ends the program itself with quit() (the acquisition software, 2026-10-25:
    // asks during an acquisition, then stops with the window still up).
    std::function<void()> onClose;
    // Windows logging off or shutting down (WM_ENDSESSION; the process may be ended right after it):
    // called first, to leave the hardware safe. Windows shows endSessionReason while it runs.
    std::function<void()> onEndSession;
    const wchar_t* endSessionReason = L"Stopping the hardware";
};

// --screenshot (tests, the manual's pictures): the window run() opens next is written to the PNG `file` as drawn afterS
// seconds after it started, then run() ends (returning 0 if it was written).
void screenshotAndExit(const std::wstring& file, double afterS);

// What a window keeps from one run to the next (the owner, 2026-11-27: the size etc. as they were last time), in
// ~/.neo2p/neo2p-view_state.json, an entry per kind of window (AppOptions::className): its place, size and whether it was
// maximized (run() puts the window back there, unless that place is on no display now), and state(), a JSON object the
// tool reads in its setup and fills before it goes (its teardown): read when run() starts, written when it ends. No file
// is needed beforehand; one that cannot be read is as none. Not read or written in the offscreen tests.
nlohmann::json& state();

// Ends run()'s loop after this frame (AppOptions::onClose); teardown runs with the window still shown.
void quit();

// The colours of the theme `name` (ui_theme.h) from now on; the sizes stay (a program taking the acquisition
// software's theme from the frame stream, 2026-10-24).
void setTheme(const std::string& name);

// The images' size (2026-10-20, 2026-10-22): a combo at the
// current window's top right, over the images: Fit (0: as large as the area allows) or 50 .. 400 %
// (screen pixels per image pixel along x). True if it changed.
bool zoomCombo(const char* id, double& zoom, float scale);

// A checkbox's width with its label (the part before ##).
float checkboxWidth(const char* label);

// Where to put what follows a column of checkboxes labelled `labels` on their lines (ImGui::SameLine's
// x, from the current line's start): past the widest label, and at least atLeast (2026-10-24: the
// Display ranges cut "Ch0 delayed" to "Ch0 delay" at 70 px).
float afterCheckboxes(const std::vector<std::string>& labels, float atLeast);

// Before the second and later items of a row, `width` wide: on the same line while it fits, else on the
// next (2026-10-24: a fixed 4 a line cut "Path 3 pass-through" in the earlier viewer).
void sameLineIfFits(float width);

// The paths dropped on the window since the last call (AppOptions::acceptFiles).
std::vector<std::wstring> takeDroppedFiles();

// Tests where nothing is shown (the display asleep, which blocks presenting; no screen at all):
// with the environment variable NEO2P_GUI_OFFSCREEN=<prefix>, frames are drawn about 60 times
// a second but not presented, and the window message kSnapshotMessage (posted by a test script)
// writes the next one to <prefix>_<n>.bmp (n = 0, 1, ...). One is also written 3 s after start.
// The mouse is then only what the script posts (WM_MOUSELEAVE is ignored). The window is not shown (2026-10-31: tests put
// nothing on the screen); its handle (decimal) is written to <prefix>_hwnd.txt for the script to post to. Client
// coordinates are the snapshot's pixels / the display scaling (1.25 at 125 %).
#ifdef _WIN32
constexpr unsigned kSnapshotMessage = WM_APP + 0x51;
#else
constexpr unsigned kSnapshotMessage = 0;  // no posted snapshots on macOS (the offscreen tests are Windows's)
#endif

// Creates the window and the device, then calls frame(dpiScale) once per displayed frame until
// the window closes. setup runs after ImGui is initialised (make the tool, open files, ...),
// teardown before the device goes (destroy the tool and its textures). Returns the exit code.
int run(HINSTANCE inst, const AppOptions& opt, const std::function<void(float)>& setup,
        const std::function<void(float)>& frame, const std::function<void()>& teardown);

}  // namespace neo2p::core::gui
