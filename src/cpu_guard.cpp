// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The PE entry point of the AVX2 builds (CMakeLists.txt). No CRT calls, static C++ objects or AVX instructions:
// the CPU must be checked before running the CRT startup and the rest of the application's initializers.
#include <windows.h>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif

#if defined(_MSC_VER) && !defined(__clang__)
// In a Debug build, /RTC would call the (not yet initialized) CRT from these functions.
#pragma runtime_checks("scu", off)
#endif

namespace {

void cpuid(unsigned leaf, unsigned (&r)[4]) {
#ifdef _MSC_VER
    int regs[4];
    __cpuidex(regs, static_cast<int>(leaf), 0);
    for (int i = 0; i < 4; ++i) r[i] = static_cast<unsigned>(regs[i]);
#else
    __cpuid_count(leaf, 0, r[0], r[1], r[2], r[3]);
#endif
}

unsigned long long xcr0() {
#ifdef _MSC_VER
    return _xgetbv(0);
#else
    unsigned lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (static_cast<unsigned long long>(hi) << 32) | lo;
#endif
}

bool supportedCpu() {
    unsigned r[4];
    cpuid(0, r);
    if (r[0] < 7) return false;
    cpuid(1, r);
    // FMA, XSAVE, OSXSAVE and AVX. Only query XCR0 when XSAVE is enabled by the OS.
    constexpr unsigned required = (1u << 12) | (1u << 26) | (1u << 27) | (1u << 28);
    if ((r[2] & required) != required || (xcr0() & 6u) != 6u) return false;  // XMM and YMM state
    cpuid(7, r);
    return (r[1] & (1u << 5)) != 0;  // AVX2
}

}  // namespace

// The ordinary CRT entry point, which initializes the security cookie, then the CRT and C++ statics, then main.
#ifdef _MSC_VER
#ifdef NEO2P_CPU_GUARD_GUI
extern "C" int wWinMainCRTStartup();
#define NEO2P_CRT_STARTUP wWinMainCRTStartup
#else
extern "C" int wmainCRTStartup();
#define NEO2P_CRT_STARTUP wmainCRTStartup
#endif
#else  // MinGW-w64: -municode uses the wide main with these same startup symbols.
#ifdef NEO2P_CPU_GUARD_GUI
extern "C" int WinMainCRTStartup();
#define NEO2P_CRT_STARTUP WinMainCRTStartup
#else
extern "C" int mainCRTStartup();
#define NEO2P_CRT_STARTUP mainCRTStartup
#endif
#endif

extern "C" void WINAPI neo2pCpuGuardEntry() {
    // A test on a modern PC can force the rejection path, but cannot bypass the real CPU check.
    wchar_t forceFailure[2];
    if (!supportedCpu() || GetEnvironmentVariableW(L"NEO2P_TEST_NO_AVX2", forceFailure, 2) != 0) {
#ifdef NEO2P_CPU_GUARD_GUI
        MessageBoxW(nullptr, L"This build requires an AVX2- and FMA-capable CPU and OS support for AVX.\n"
                             L"Build neo2p with -DNEO2P_REQUIRE_AVX2=OFF to use an older CPU.",
                    L"neo2p-view: unsupported CPU", MB_OK | MB_ICONERROR);
#else
        static constexpr char message[] = "neo2p: This build requires an AVX2- and FMA-capable CPU and OS support for AVX.\r\n"
                                          "Build neo2p with -DNEO2P_REQUIRE_AVX2=OFF to use an older CPU.\r\n";
        DWORD written;
        WriteFile(GetStdHandle(STD_ERROR_HANDLE), message, sizeof(message) - 1, &written, nullptr);
#endif
        ExitProcess(1);
    }
    ExitProcess(NEO2P_CRT_STARTUP());
}
