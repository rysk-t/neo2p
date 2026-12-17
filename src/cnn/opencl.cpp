// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "cnn/gpu.h"

#if defined(NEO2P_DISABLE_OPENCL)
namespace neo2p::cnn {
std::unique_ptr<Backend> gpu(std::string& reason, const std::string&) {
    reason = "OpenCL disabled in this build";
    return {};
}
}  // namespace neo2p::cnn
#else

#include "cnn/opencl_api.h"
#include <algorithm>
#include <array>
#include <utility>

namespace neo2p::cnn {
namespace {
using namespace cl;

constexpr const char source[] =
#include "cnn/convolution.cl.inc"
;

struct Candidate {
    Device device;
    UInt units;
    bool discrete;
    std::string name;
};

template<class T>
T info(const Api& api, Device device, UInt key) {
    T value{};
    check(api.GetDeviceInfo(device, key, sizeof(value), &value, nullptr), "device query");
    return value;
}

std::vector<Candidate> devices(const Api& api) {
    std::vector<Candidate> list;
    UInt n = 0;
    check(api.GetPlatformIDs(0, nullptr, &n), "platform list");
    std::vector<Platform> platforms(n);
    if (n) check(api.GetPlatformIDs(n, platforms.data(), nullptr), "platforms");
    for (auto platform : platforms) {
        constexpr Bits gpuOnly = 4;
        UInt count = 0;
        if (api.GetDeviceIDs(platform, gpuOnly, 0, nullptr, &count) || !count) continue;
        std::vector<Device> found(count);
        if (api.GetDeviceIDs(platform, gpuOnly, count, found.data(), nullptr)) continue;
        for (auto device : found) {
            try {
                if (!info<UInt>(api, device, 0x1027) || !info<UInt>(api, device, 0x1028) ||  // available, compiler
                    info<size_t>(api, device, 0x1004) < 256 || info<Bits>(api, device, 0x1023) < 8192)
                    continue;
                std::array<char, 512> name{};
                check(api.GetDeviceInfo(device, 0x102B, name.size() - 1, name.data(), nullptr), "name");
                const bool unified = info<UInt>(api, device, 0x1035) != 0;
                list.push_back({device, info<UInt>(api, device, 0x1002), !unified, name.data()});
            } catch (const std::runtime_error&) {
                continue;  // other ICDs may still have a usable GPU
            }
        }
    }
    std::stable_sort(list.begin(), list.end(), [](const Candidate& a, const Candidate& b) {
        if (a.discrete != b.discrete) return a.discrete;
        return a.units > b.units;
    });
    return list;
}

class OpenCL final : public Backend {
    const Api& api;
    std::string label;
    Context context = nullptr;
    Queue queue = nullptr;
    Program program = nullptr;
    Kernel kernel = nullptr;
    Mem input = nullptr, a = nullptr, b = nullptr, c = nullptr, params = nullptr;
    size_t capacity = 0;

    void release(Mem& m) {
        if (m) api.ReleaseMemObject(std::exchange(m, nullptr));
    }

    void allocate(Mem& m, size_t bytes, bool readOnly = false) {
        release(m);
        Int code = 0;
        m = api.CreateBuffer(context, readOnly ? 4 : 1, bytes, nullptr, &code);
        check(code, "buffer allocation");
    }

    void layer(Mem src, Mem dest, Mem skip, Int h, Int w, Int channels, Int d, Int view, Int& offset) {
        const Int residual = skip ? 1 : 0;
        UInt index = 0;
        auto arg = [&](auto v) {
            check(api.SetKernelArg(kernel, index++, sizeof(v), &v), "kernel argument");
        };
        arg(src);
        arg(dest);
        arg(skip ? skip : src);
        arg(params);
        arg(offset);
        arg(channels);
        arg(d);
        arg(residual);
        arg(h);
        arg(w);
        arg(view);
        const size_t local[] = {16, 16};
        const size_t global[] = {size_t((w + 63) / 64) * local[0], size_t(h) * local[1]};
        check(api.EnqueueNDRangeKernel(queue, kernel, 2, nullptr, global, local, 0, nullptr, nullptr), "convolution");
        offset += (9 * channels + 1) * width;
    }

public:
    explicit OpenCL(const Api& loaded) : api(loaded) {}
    OpenCL(const OpenCL&) = delete;
    OpenCL& operator=(const OpenCL&) = delete;
    ~OpenCL() override {
        if (queue) api.Finish(queue);
        release(params);
        release(c);
        release(b);
        release(a);
        release(input);
        if (kernel) api.ReleaseKernel(kernel);
        if (program) api.ReleaseProgram(program);
        if (queue) api.ReleaseCommandQueue(queue);
        if (context) api.ReleaseContext(context);
    }

    const std::string& name() const override { return label; }

    void init(const Candidate& selected) {
        label = "OpenCL GPU (" + selected.name + ")";
        Int code = 0;
        context = api.CreateContext(nullptr, 1, &selected.device, nullptr, nullptr, &code);
        check(code, "context");
        queue = api.CreateCommandQueue(context, selected.device, 0, &code);
        check(code, "queue");
        const char* text = source;
        program = api.CreateProgramWithSource(context, 1, &text, nullptr, &code);
        check(code, "program");
        code = api.BuildProgram(program, 1, &selected.device, "-cl-std=CL1.2", nullptr, nullptr);
        if (code) {
            std::array<char, 2048> log{};
            api.GetProgramBuildInfo(program, selected.device, 0x1183, log.size() - 1, log.data(), nullptr);
            throw std::runtime_error("OpenCL kernel build failed (" + std::to_string(code) + ") " + log.data());
        }
        kernel = api.CreateKernel(program, "conv", &code);
        check(code, "kernel");
        allocate(params, sizeof(Member), true);
    }

    bool forward(const float* data, int h, int w, const Member& net, int view, float* output,
                 ThreadPool&, Cancel cancel, std::string& err) override {
        const size_t n = size_t(h) * w;
        if (capacity < n) {
            allocate(input, n * inputs * sizeof(float), true);
            allocate(a, n * width * sizeof(float));
            allocate(b, n * width * sizeof(float));
            allocate(c, n * width * sizeof(float));
            capacity = n;
        }
        // Blocking host transfers keep the buffers safe even on cancellation or an error.
        check(api.EnqueueWriteBuffer(queue, input, 1, 0, n * inputs * sizeof(float), data, 0, nullptr, nullptr),
              "upload");
        check(api.EnqueueWriteBuffer(queue, params, 1, 0, sizeof(Member), &net, 0, nullptr, nullptr), "weights");
        Int offset = 0;
        layer(input, a, nullptr, h, w, inputs, 1, view, offset);
        for (int i = 0; i < 5; ++i) {
            if (stopped(cancel)) return err = "Canceled", false;
            layer(a, b, nullptr, h, w, width, dilation[i], view, offset);
            layer(b, c, a, h, w, width, 1, view, offset);
            std::swap(a, c);
        }
        check(api.EnqueueReadBuffer(queue, a, 1, 0, n * width * sizeof(float), output, 0, nullptr, nullptr),
              "readback");
        return true;
    }
};

}  // namespace

std::unique_ptr<Backend> gpu(std::string& reason, const std::string& deviceFilter) {
    reason.clear();
    try {
        static const Api api;
        for (const auto& candidate : devices(api)) {
            if (candidate.name.find(deviceFilter) == std::string::npos) continue;
            try {
                auto result = std::make_unique<OpenCL>(api);
                result->init(candidate);
                reason.clear();
                return result;
            } catch (const std::runtime_error& e) {
                reason = candidate.name + ": " + e.what();
            }
        }
        if (reason.empty()) reason = "No compatible OpenCL GPU found";
    } catch (const std::exception& e) {
        reason = e.what();
    }
    return {};
}
}  // namespace neo2p::cnn
#endif
