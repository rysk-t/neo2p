#pragma once
// Test-only temporary-directory override. Restore both variables on all exits.
#ifdef _WIN32
#include <cstdlib>
#include <string>
#include <filesystem>
struct TestTempEnv {
    std::wstring temp,tmp;
    static std::wstring value(const wchar_t* name){const wchar_t* v=_wgetenv(name);return v?v:L"";}
    explicit TestTempEnv(const std::filesystem::path& p):temp(value(L"TEMP")),tmp(value(L"TMP")){
        _wputenv_s(L"TEMP",p.c_str());_wputenv_s(L"TMP",p.c_str());
    }
    ~TestTempEnv(){_wputenv_s(L"TEMP",temp.c_str());_wputenv_s(L"TMP",tmp.c_str());}
};
#endif
