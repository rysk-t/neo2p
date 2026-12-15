// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The common dialogs and the shell calls of the viewer (windows.h shim, mac/compat/windows.h), over AppKit:
// GetOpenFileNameW / GetSaveFileNameW are NSOpenPanel / NSSavePanel, the filter's first pattern gives the types
// (*.dat -> dat; *.* = any), lpstrInitialDir the folder, lpstrFile the name (in, for a save) and the path (out).
// SHBrowseForFolderW is an open panel for folders, returning a heap copy of the path that SHGetPathFromIDListW
// reads and CoTaskMemFree frees. ShellExecuteW "open" opens the file or folder with its app (NSWorkspace).
#import <Cocoa/Cocoa.h>

#include "windows.h"
#include "win_crt_compat.h"
#include "imgui.h"

#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

std::wstring wideOf(const std::string& u8) { return wideFromUtf8(u8.c_str()); }

// A panel run modally, then what it was given dropped from ImGui: the backend's local event monitor
// (imgui_impl_osx.mm) sees every event of the app, the panel's too, and they were queued while it was open. Kept, its
// Open click or Return acted on the window when it closed (Open folder... went straight on to the
// first recording of the folder's list).
NSModalResponse runPanel(NSSavePanel* panel) {
    const NSModalResponse r = [panel runModal];
    if (ImGui::GetCurrentContext()) {
        ImGuiIO& io = ImGui::GetIO();
        io.ClearEventsQueue(), io.ClearInputKeys(), io.ClearInputMouse();
    }
    return r;
}

// The types of a filter "description\0pattern;pattern\0...": the extensions of the first pattern (empty = any).
NSArray<NSString*>* typesOf(LPCWSTR filter) {
    if (!filter) return nil;
    const wchar_t* p = filter;
    p += std::wcslen(p) + 1;  // past the description: the first pattern
    const std::string pats = utf8FromWide(p);
    NSMutableArray<NSString*>* types = [NSMutableArray array];
    size_t pos = 0;
    while (pos <= pats.size()) {
        const size_t semi = std::min(pats.find(';', pos), pats.size());
        const std::string pat = pats.substr(pos, semi - pos);
        pos = semi + 1;
        const size_t dot = pat.rfind('.');
        if (dot == std::string::npos) continue;
        const std::string ext = pat.substr(dot + 1);
        if (ext == "*" || ext.empty()) return nil;  // *.*: any file
        [types addObject:[NSString stringWithUTF8String:ext.c_str()]];
    }
    return types.count ? types : nil;
}

// The path into the caller's buffer; false (nothing copied) when it does not fit, as Windows's dialogs fail then.
bool copyPath(NSURL* url, LPWSTR buf, DWORD size) {
    const std::wstring w = wideOf(url.path.UTF8String);
    if (w.size() + 1 > size_t(size)) return false;
    std::wmemcpy(buf, w.c_str(), w.size() + 1);
    return true;
}

NSURL* urlOf(LPCWSTR path) { return [NSURL fileURLWithPath:[NSString stringWithUTF8String:utf8FromWide(path).c_str()]]; }

}  // namespace

BOOL GetOpenFileNameW(OPENFILENAMEW* ofn) {
    @autoreleasepool {
        NSOpenPanel* panel = [NSOpenPanel openPanel];
        panel.canChooseFiles = YES;
        panel.canChooseDirectories = NO;
        panel.allowsMultipleSelection = NO;
        if (ofn->lpstrInitialDir && *ofn->lpstrInitialDir) panel.directoryURL = urlOf(ofn->lpstrInitialDir);
        if (NSArray* types = typesOf(ofn->lpstrFilter)) panel.allowedFileTypes = types;
        if (runPanel(panel) != NSModalResponseOK || !panel.URL) return FALSE;
        return copyPath(panel.URL, ofn->lpstrFile, ofn->nMaxFile) ? TRUE : FALSE;
    }
}

BOOL GetSaveFileNameW(OPENFILENAMEW* ofn) {
    @autoreleasepool {
        NSSavePanel* panel = [NSSavePanel savePanel];
        panel.canCreateDirectories = YES;
        panel.extensionHidden = NO;
        if (ofn->lpstrInitialDir && *ofn->lpstrInitialDir) panel.directoryURL = urlOf(ofn->lpstrInitialDir);
        if (ofn->lpstrFile && *ofn->lpstrFile)
            panel.nameFieldStringValue = [NSString stringWithUTF8String:utf8FromWide(ofn->lpstrFile).c_str()];
        if (ofn->lpstrDefExt && *ofn->lpstrDefExt)
            panel.allowedFileTypes = @[[NSString stringWithUTF8String:utf8FromWide(ofn->lpstrDefExt).c_str()]];
        if (runPanel(panel) != NSModalResponseOK || !panel.URL) return FALSE;
        return copyPath(panel.URL, ofn->lpstrFile, ofn->nMaxFile) ? TRUE : FALSE;
    }
}

PIDLIST_ABSOLUTE SHBrowseForFolderW(BROWSEINFOW* bi) {
    @autoreleasepool {
        NSOpenPanel* panel = [NSOpenPanel openPanel];
        panel.canChooseFiles = NO;
        panel.canChooseDirectories = YES;
        panel.allowsMultipleSelection = NO;
        panel.canCreateDirectories = YES;
        panel.message = bi && bi->lpszTitle ? [NSString stringWithUTF8String:utf8FromWide(bi->lpszTitle).c_str()] : nil;
        if (runPanel(panel) != NSModalResponseOK || !panel.URL) return nullptr;
        const std::wstring w = wideOf(panel.URL.path.UTF8String);
        auto* holder = static_cast<wchar_t*>(std::malloc((w.size() + 1) * sizeof(wchar_t)));
        std::wmemcpy(holder, w.c_str(), w.size() + 1);
        return holder;
    }
}

BOOL SHGetPathFromIDListW(PIDLIST_ABSOLUTE pidl, LPWSTR path) {
    if (!pidl || !path) return FALSE;
    const wchar_t* src = static_cast<const wchar_t*>(pidl);
    if (std::wcslen(src) >= MAX_PATH) return FALSE;  // the caller's buffer is MAX_PATH wide: no overrun
    std::wcscpy(path, src);
    return TRUE;
}

HINSTANCE ShellExecuteW(HWND, LPCWSTR verb, LPCWSTR file, LPCWSTR, LPCWSTR, int) {
    (void)verb;  // "open" (the viewer's only use)
    @autoreleasepool {
        const bool ok = [[NSWorkspace sharedWorkspace] openURL:urlOf(file)];
        return reinterpret_cast<HINSTANCE>(ok ? intptr_t(33) : intptr_t(2));  // > 32: success, as Windows
    }
}
