// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "gui_settings.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>

#include <nlohmann/json.hpp>

#include "error_log.h"
#include "ui/ui_theme_names.h"

namespace neo2p::core {

std::filesystem::path guiSettingsFile() {
    // Offscreen tests must exercise actual persistence without changing the
    // user's normal settings or another running window's preferences.
    if(const wchar_t* off=_wgetenv(L"NEO2P_GUI_OFFSCREEN");off&&*off)
        if(const wchar_t* test=_wgetenv(L"NEO2P_GUI_TEST_SETTINGS");test&&*test)return test;
    return errorlog::directory() / "neo2p-view.json";
}

bool loadGuiSettings(const std::filesystem::path& file, GuiSettings& out, std::string& err) {
    out = GuiSettings{};
    std::error_code ec;
    if (!std::filesystem::exists(file, ec)) return true;
    try {
        std::ifstream in(file);
        if (!in) return err = "cannot open " + file.u8string(), false;
        const nlohmann::json j = nlohmann::json::parse(in, nullptr, true, true);  // comments allowed
        GuiSettings g;
        if (j.contains("theme")) {
            const std::string t = j.at("theme").get<std::string>();
            if (std::none_of(std::begin(neo2p::ui::kThemes), std::end(neo2p::ui::kThemes), [&](const char* k) { return t == k; }))
                return err = file.u8string() + ": unknown theme \"" + t + "\"", false;
            g.display.theme = t;
        }
        if (j.contains("language")) {
            const std::string l = j.at("language").get<std::string>();
            if (l != "ja" && l != "en") return err = file.u8string() + ": language is \"en\" or \"ja\"", false;
            g.japaneseTooltips = l == "ja" ? 1 : 0;
        }
        if (j.contains("luts"))
            for (const auto& l : j.at("luts")) {
                GuiSettings::Lut lut;
                lut.name = l.at("name").get<std::string>();
                lut.colours = l.at("channels").get<std::vector<std::string>>();
                if (!lut.colours.empty()) g.display.luts.push_back(std::move(lut));
            }
        g.display.lut = j.value("lut", 0);
        g.autoBidirectionalScan=j.value("auto_bidirectional_scan",false);
        g.previewMemoryGiB=j.value("preview_memory_gib",4.);
        g.previewOnDemand=j.value("preview_on_demand",true);
        if(!(g.previewMemoryGiB>=1&&g.previewMemoryGiB<=8))g.previewMemoryGiB=4.;
        g.file = file;
        out = std::move(g);
        return true;
    } catch (const std::exception& e) {
        return err = file.u8string() + ": " + e.what(), false;
    }
}

const GuiSettings& guiSettings() {
    static const GuiSettings g = [] {
        GuiSettings s;
        std::string err;
        if (!loadGuiSettings(guiSettingsFile(), s, err)) errorlog::write("neo2p-view", "settings: " + err + " (the defaults used)");
        return s;
    }();
    return g;
}

std::string guiTheme() { return guiSettings().display.theme; }

static bool saveGuiValue(const char* key,const nlohmann::json& value,std::string& err) {
    const std::filesystem::path file = guiSettingsFile();
    nlohmann::json j = nlohmann::json::object();
    std::error_code ec;
    try {
        if (std::filesystem::exists(file, ec)) {
            std::ifstream in(file);
            j = nlohmann::json::parse(in, nullptr, true, true);
            if (!j.is_object()) return err = file.u8string() + ": not a JSON object", false;
        }
        j[key] = value;
        std::filesystem::create_directories(file.parent_path());
        std::filesystem::path tmp = file;
        tmp += ".tmp";
        {
            std::ofstream out(tmp, std::ios::binary);
            out << j.dump(2) << "\n";
            if (!out.flush()) return err = "cannot write " + tmp.u8string(), false;
        }
        std::filesystem::rename(tmp, file, ec);
        if (ec) return err = "cannot write " + file.u8string(), false;
        return true;
    } catch (const std::exception& e) {
        return err = file.u8string() + ": " + e.what(), false;
    }
}
bool saveGuiLanguage(bool japanese,std::string& err){return saveGuiValue("language",japanese?"ja":"en",err);}
bool saveGuiAutoScan(bool automatic,std::string& err){return saveGuiValue("auto_bidirectional_scan",automatic,err);}
bool saveGuiPreviewMemory(double gib,std::string& err){return saveGuiValue("preview_memory_gib",gib,err);}
bool saveGuiPreviewOnDemand(bool enabled,std::string& err){return saveGuiValue("preview_on_demand",enabled,err);}

std::vector<GuiSettings::Lut> lutsOrDefault(const GuiSettings& g) {
    // In channel order: Ch0, Ch1, then their delayed copies (time-multiplex).
    std::vector<GuiSettings::Lut> v = !g.display.luts.empty()
                                          ? g.display.luts
                                          : std::vector<GuiSettings::Lut>{{"Ch0 magenta / Ch1 green", {"magenta", "green", "red", "cyan"}},
                                                                          {"Ch0 red / Ch1 green", {"red", "green", "magenta", "cyan"}},
                                                                          {"Grey", {"grey", "grey", "grey", "grey"}},
                                                                          {"Ch0 green / Ch1 magenta", {"green", "magenta", "cyan", "red"}}};
    // The colormaps on every channel, after the file's own, unless it names them.
    for (const char* m : {"hot", "viridis", "turbo", "jet"})
        if (std::none_of(v.begin(), v.end(), [&](const GuiSettings::Lut& l) { return l.name == m; }))
            v.push_back({m, {m, m, m, m}});
    return v;
}

}  // namespace neo2p::core
