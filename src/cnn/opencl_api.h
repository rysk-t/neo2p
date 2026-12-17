// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#pragma once
// Small, private binding to the OpenCL 1.2 C ABI. Load the OS runtime on
// demand so the normal CLI/GUI distribution has no additional SDK or DLL.
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
#include <windows.h>
#define NEO2P_CL_CALL __stdcall
#else
#include <dlfcn.h>
#define NEO2P_CL_CALL
#endif

namespace neo2p::cnn::cl {

using Int = std::int32_t;
using UInt = std::uint32_t;
using Bits = std::uint64_t;
using Platform = struct PlatformTag*;
using Device = struct DeviceTag*;
using Context = struct ContextTag*;
using Queue = struct QueueTag*;
using Program = struct ProgramTag*;
using Kernel = struct KernelTag*;
using Mem = struct MemTag*;
using Event = struct EventTag*;
using Notice = void (NEO2P_CL_CALL *)(const char*, const void*, size_t, void*);
using Built = void (NEO2P_CL_CALL *)(Program, void*);

inline void check(Int code, const char* step) {
    if (code != 0) throw std::runtime_error(std::string("OpenCL ") + step + " failed (" + std::to_string(code) + ")");
}

class Library {
#if defined(_WIN32)
    HMODULE handle = LoadLibraryExW(L"OpenCL.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
#elif defined(__APPLE__)
    void* handle = dlopen("/System/Library/Frameworks/OpenCL.framework/OpenCL", RTLD_NOW | RTLD_LOCAL);
#else
    void* handle = dlopen("libOpenCL.so.1", RTLD_NOW | RTLD_LOCAL);
#endif
public:
    Library() {
        if (!handle) throw std::runtime_error("OpenCL runtime unavailable");
    }
    Library(const Library&) = delete;
    Library& operator=(const Library&) = delete;
    ~Library() {
#if defined(_WIN32)
        FreeLibrary(handle);
#else
        dlclose(handle);
#endif
    }
    template<class T> T symbol(const char* name) const {
#if defined(_WIN32)
        auto fn = GetProcAddress(handle, name);
#else
        auto fn = dlsym(handle, name);
#endif
        if (!fn) throw std::runtime_error(std::string("OpenCL entry point unavailable: ") + name);
        return reinterpret_cast<T>(fn);
    }
};

// Core entry points only. Keep the loader alive until all queues and objects have been released.
struct Api {
    Library lib;
#define NEO2P_CL_FN(type, name, ...) \
    type (NEO2P_CL_CALL *name)(__VA_ARGS__) = lib.symbol<decltype(name)>("cl" #name)
    NEO2P_CL_FN(Int, GetPlatformIDs, UInt, Platform*, UInt*);
    NEO2P_CL_FN(Int, GetDeviceIDs, Platform, Bits, UInt, Device*, UInt*);
    NEO2P_CL_FN(Int, GetDeviceInfo, Device, UInt, size_t, void*, size_t*);
    NEO2P_CL_FN(Context, CreateContext, const std::intptr_t*, UInt, const Device*, Notice, void*, Int*);
    NEO2P_CL_FN(Queue, CreateCommandQueue, Context, Device, Bits, Int*);
    NEO2P_CL_FN(Program, CreateProgramWithSource, Context, UInt, const char**, const size_t*, Int*);
    NEO2P_CL_FN(Int, BuildProgram, Program, UInt, const Device*, const char*, Built, void*);
    NEO2P_CL_FN(Int, GetProgramBuildInfo, Program, Device, UInt, size_t, void*, size_t*);
    NEO2P_CL_FN(Kernel, CreateKernel, Program, const char*, Int*);
    NEO2P_CL_FN(Mem, CreateBuffer, Context, Bits, size_t, void*, Int*);
    NEO2P_CL_FN(Int, SetKernelArg, Kernel, UInt, size_t, const void*);
    NEO2P_CL_FN(Int, EnqueueWriteBuffer, Queue, Mem, UInt, size_t, size_t, const void*, UInt, const Event*, Event*);
    NEO2P_CL_FN(Int, EnqueueReadBuffer, Queue, Mem, UInt, size_t, size_t, void*, UInt, const Event*, Event*);
    NEO2P_CL_FN(Int, EnqueueNDRangeKernel, Queue, Kernel, UInt, const size_t*, const size_t*, const size_t*,
                UInt, const Event*, Event*);
    NEO2P_CL_FN(Int, Finish, Queue);
    NEO2P_CL_FN(Int, ReleaseMemObject, Mem);
    NEO2P_CL_FN(Int, ReleaseKernel, Kernel);
    NEO2P_CL_FN(Int, ReleaseProgram, Program);
    NEO2P_CL_FN(Int, ReleaseCommandQueue, Queue);
    NEO2P_CL_FN(Int, ReleaseContext, Context);
#undef NEO2P_CL_FN
};

#undef NEO2P_CL_CALL
}  // namespace neo2p::cnn::cl
