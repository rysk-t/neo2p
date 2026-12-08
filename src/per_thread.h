// A thread's own object that lasts as long as the thread: NEO2P_THREAD_LOCAL(T, name, args...) in place of
// `thread_local T name(args...);` for a T with a destructor (2026-11-28).
//
// MinGW-w64 g++ with the posix thread model (WinLibs, GCC 16.2) keeps thread_local objects in emulated TLS, and when a
// thread ends it frees that storage before it runs their destructors: ~vector then reads freed memory. neo2p-view built
// with it ended with a heap corruption (0xC0000374) after an extraction, when the pool's threads ended (Windows check
// 2026-11-28; a 20-line program with one thread_local std::vector shows it too). There, the object is made on the
// heap, only its pointer is thread_local (nothing to destroy), and its deletion is registered for the thread's end with
// the pointer itself, so the freed storage is not read. Everywhere else this is the plain thread_local.
#pragma once

#if defined(__MINGW32__) && defined(__GNUC__)
#include <cxxabi.h>
#include <utility>

extern "C" void* __dso_handle;

namespace neo2p::per_thread {
template <class T, class... A>
T* perThreadNew(A&&... a) {
    T* p = new T(std::forward<A>(a)...);
    abi::__cxa_thread_atexit([](void* q) { delete static_cast<T*>(q); }, p, &__dso_handle);
    return p;
}
}  // namespace neo2p::per_thread

#define NEO2P_THREAD_LOCAL(T, name, ...)                                                          \
    thread_local T* name##_ofThread = nullptr;                                                    \
    if (!name##_ofThread) name##_ofThread = ::neo2p::per_thread::perThreadNew<T>(__VA_ARGS__);        \
    T& name = *name##_ofThread
#else
#define NEO2P_THREAD_LOCAL(T, name, ...) thread_local T name{__VA_ARGS__}
#endif
