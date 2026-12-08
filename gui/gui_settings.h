// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// neo2p-view's settings: what the window starts with. All of it has built-in defaults (the slate theme, the colour
// sets below, English tooltips); ~/.neo2p/neo2p-view.json, when there, changes them (the window
// itself writes "language" there when the EN / JP button is clicked, keeping the rest):
//   {"theme": "slate", "language": "en", "lut": 0,
//    "luts": [{"name": "Ch0 magenta / Ch1 green", "channels": ["magenta", "green", "red", "cyan"]}]}
// theme: grey_red, light, classic, slate, night (ui/ui_theme.h). language: the hover tooltips', "en" or "ja" (the
// labels are always English; ui/ui_language.h). luts: the colour sets Display offers, a colour per channel (grey, green, magenta, red, blue,
// cyan, yellow, #RRGGBB, or a colormap: hot, viridis, turbo, jet); hot / viridis / turbo / jet on every channel are
// always added. (The earlier viewer reads the same from the rig's gui.yaml; neo2p has no rig files.)
#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace neo2p::core {

struct GuiSettings {
    struct Lut {
        std::string name;
        std::vector<std::string> colours;
    };
    struct {
        std::vector<Lut> luts;  // empty: the built-in ones (lutsOrDefault)
        int lut = 0;            // the one at start
        std::string theme = "slate";
    } display;
    int japaneseTooltips = -1;   // 1 Japanese, 0 English, -1 not said (English)
    double previewMemoryGiB=4.;
    bool previewOnDemand=true;
    bool autoBidirectionalScan = false; // ask before applying image-derived geometry
    std::filesystem::path file;  // what was loaded ("" = built-in defaults)
};

// ~/.neo2p/neo2p-view.json
std::filesystem::path guiSettingsFile();
// The file read into `out` (the defaults where it does not say); true also when there is no file. False + err when it
// cannot be read (out: the defaults).
bool loadGuiSettings(const std::filesystem::path& file, GuiSettings& out, std::string& err);
// The settings as read once from guiSettingsFile() (a file that cannot be read: the defaults, and a line in the log).
const GuiSettings& guiSettings();
// The theme's name (guiSettings; "slate" unless the file names one of ui_theme_names.h's).
std::string guiTheme();
// "language" written into guiSettingsFile() (made when not there; what else it says kept, its comments not). False + err
// when it cannot be written, or when the file there cannot be read as JSON (it is then left as it is).
bool saveGuiLanguage(bool japanese, std::string& err);
bool saveGuiAutoScan(bool automatic,std::string& err);
bool saveGuiPreviewMemory(double gib,std::string& err);
bool saveGuiPreviewOnDemand(bool enabled,std::string& err);

std::vector<GuiSettings::Lut> lutsOrDefault(const GuiSettings& g);

}  // namespace neo2p::core
