// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64)
#define NEO2P_X86_64_SIMD 1
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#include <immintrin.h>
#endif
#endif

namespace neo2p::core {
#ifdef NEO2P_X86_64_SIMD
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("xsave")))
#endif
inline unsigned long long readXcr0() {
    return _xgetbv(0);
}

inline bool cpuHasAvx2Fma() {
    static const bool available = [] {
        unsigned ebx, ecx;
#if defined(_MSC_VER)
        int regs[4];
        __cpuid(regs, 0);
        if (regs[0] < 7) return false;
        __cpuidex(regs, 1, 0);
        ecx = unsigned(regs[2]);
#else
        unsigned eax, edx;
        if (__get_cpuid_max(0, nullptr) < 7) return false;
        __cpuid(1, eax, ebx, ecx, edx);
#endif
        constexpr unsigned required = (1u << 28) | (1u << 27) | (1u << 26) | (1u << 12);
        if ((ecx & required) != required || (readXcr0() & 6) != 6) return false;
#if defined(_MSC_VER)
        __cpuidex(regs, 7, 0);
        ebx = unsigned(regs[1]);
#else
        __cpuid_count(7, 0, eax, ebx, ecx, edx);
#endif
        return (ebx & (1u << 5)) != 0;
    }();
    return available;
}

void cubic8(const int16_t*, int, const float*, const float*, int16_t*);
void packRows8(const float*, int, const int*, float*, float*);
void unpackRows8(float*, int, const float*, const float*, const float*);
void packCols8(const float*, int, int, const int*, float*, float*);
void unpackCols8(float*, int, int, const float*, const float*);
void stripStagesAvx2(float*, float*, int, int, const float*, const float*, int);
// Unscaled MAD for eight adjacent columns. Leaves out untouched for non-finite samples or row counts outside 2..256.
void mad8(const float* samples, std::size_t stride, int rows, float* out);
unsigned map8(const float*, const float*, int, int, const int16_t*, const int16_t*, int16_t*, const uint64_t*, uint64_t*, int);
unsigned map8(const float*, const float*, int, int, const float*, const float*, float*, const uint64_t*, uint64_t*, int);
#else
inline bool cpuHasAvx2Fma() {
    return false;
}
#endif
} // namespace neo2p::core
