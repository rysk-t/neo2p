// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "cnn/gpu.h"
#include "cnn/max11.h"
#include "cnn/residual_model.h"

#if defined(NEO2P_DISABLE_OPENCL)
namespace neo2p::cnn {
std::unique_ptr<Backend> gpu(std::string& reason, const std::string&) {
    reason = "OpenCL disabled in this build";
    return {};
}
std::unique_ptr<residual::Encoder> residual::opencl(const residual::Model&, std::string& reason) {
    reason = "OpenCL disabled in this build";
    return {};
}
std::unique_ptr<max11::Network> max11::opencl(const max11::Model&, std::string& reason) {
    reason = "OpenCL disabled in this build";
    return {};
}
}  // namespace neo2p::cnn
#else

#include "cnn/opencl_api.h"
#include "finite_bits.h"
#include <algorithm>
#include <array>
#include <utility>

namespace neo2p::cnn {
namespace {
using namespace cl;

constexpr const char source[] =
#include "cnn/convolution.cl.inc"
;

constexpr const char residualSource[] =
#include "cnn/residual.cl.inc"
;

constexpr const char max11Source[] =
#include "cnn/max11.cl.inc"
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

// Shared device, memory and program lifetime for both native CNNs.
class Session {
protected:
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

public:
    explicit Session(const Api& loaded) : api(loaded) {}
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    ~Session() {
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

    void init(const Candidate& selected, const char* text, size_t paramBytes) {
        label = "OpenCL GPU (" + selected.name + ")";
        Int code = 0;
        context = api.CreateContext(nullptr, 1, &selected.device, nullptr, nullptr, &code);
        check(code, "context");
        queue = api.CreateCommandQueue(context, selected.device, 0, &code);
        check(code, "queue");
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
        allocate(params, paramBytes, true);
    }
};

class OpenCL final : public Backend, private Session {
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
    explicit OpenCL(const Api& api) : Session(api) {}
    const std::string& name() const override { return label; }
    void init(const Candidate& selected) { Session::init(selected, source, sizeof(Member)); }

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

class MaxEncoder final : public residual::Encoder, private Session {
    const residual::Model& model;
    std::array<Int, 17> offsets{};

    void layer(Mem src, Mem dest, Mem skip, Int h, Int w, Int index, Int d) {
        UInt argIndex = 0;
        auto arg = [&](auto v) {
            check(api.SetKernelArg(kernel, argIndex++, sizeof(v), &v), "Max kernel argument");
        };
        arg(src);
        arg(dest);
        arg(skip ? skip : src);
        arg(params);
        arg(offsets[index]);
        arg(Int(index == 0));
        arg(d);
        arg(Int(skip != nullptr));
        arg(h);
        arg(w);
        const size_t local[] = {16, 16};
        const size_t global[] = {size_t((w + 63) / 64) * 16, size_t(h) * 16};
        check(api.EnqueueNDRangeKernel(queue, kernel, 2, nullptr, global, local, 0, nullptr, nullptr), "Max convolution");
    }

public:
    MaxEncoder(const Api& api, const residual::Model& m) : Session(api), model(m) {}
    const std::string& label() const override { return Session::label; }

    void init(const Candidate& selected) {
        residual::Values weights;
        for (int i = 0; i < 17; ++i) {
            offsets[i] = Int(weights.size());
            const auto& k = i ? model.blocks[i - 1] : model.stem;
            for (const auto* v : {&k.weights, &k.scale, &k.bias, &k.mean, &k.invStd})
                weights.insert(weights.end(), v->begin(), v->end());
        }
        Session::init(selected, residualSource, weights.size() * sizeof(float));
        check(api.EnqueueWriteBuffer(queue, params, 1, 0, weights.size() * sizeof(float), weights.data(),
                                     0, nullptr, nullptr), "Max weights");
        Session::label += " encoder, CPU heads";
    }

    void encode(const residual::Values& image, int h, int w, residual::Values& encoded, ThreadPool&, Cancel cancel) override {
        const size_t n = size_t(h) * w;
        if (capacity < n) {
            allocate(input, n * 4 * residual::channels * sizeof(float), true);
            allocate(a, n * 64 * sizeof(float));
            allocate(b, n * 64 * sizeof(float));
            allocate(c, n * 64 * sizeof(float));
            capacity = n;
        }
        encoded.resize(n * 64);
        check(api.EnqueueWriteBuffer(queue, input, 1, 0, image.size() * sizeof(float), image.data(),
                                     0, nullptr, nullptr), "Max input");
        layer(input, a, nullptr, h, w, 0, 1);
        for (int i = 0; i < 8; ++i) {
            if (stopped(cancel)) throw std::runtime_error("Canceled");
            layer(a, b, nullptr, h, w, i * 2 + 1, residual::dilation[i]);
            layer(b, c, a, h, w, i * 2 + 2, 1);
            std::swap(a, c);
        }
        check(api.EnqueueReadBuffer(queue, a, 1, 0, encoded.size() * sizeof(float), encoded.data(),
                                    0, nullptr, nullptr), "Max readback");
        if (std::any_of(encoded.begin(), encoded.end(), [](float x) { return !core::finiteBits(x); }))
            throw std::runtime_error("nonfinite Max OpenCL activation");
    }
};

// Max 1.1ribo-beta: the whole network on the GPU. The normalisation's factors are made on the host from the rows' sums
// (max11::groupFactors), as on the CPU, and every kernel repeats its CPU counterpart's operations in their order.
class Max11Gpu final : public max11::Network, private Session {
    const max11::Model& model;
    Kernel sums = nullptr, act = nullptr, up = nullptr;
    Mem t1 = nullptr, t2 = nullptr, low = nullptr, partial = nullptr, factors = nullptr;
    std::vector<std::pair<const max11::Conv*, std::array<Int, 2>>> offsets;
    size_t rowCapacity = 0;
    max11::Values rowSums, scaled;

    template<class... Args> void set(Kernel k, const Args&... args) {
        UInt index = 0;
        (check(api.SetKernelArg(k, index++, sizeof(args), &args), "Max 1.1 kernel argument"), ...);
    }
    void run(Kernel k, size_t x, size_t y, size_t z, const char* step) {
        const size_t global[] = {x, y, z};
        check(api.EnqueueNDRangeKernel(queue, k, 3, nullptr, global, nullptr, 0, nullptr, nullptr), step);
    }
    // h, w: of the input.
    void convolve(Mem src, Mem dst, const max11::Conv& c, Int dilation, Int h, Int w) {
        const auto at = std::find_if(offsets.begin(), offsets.end(), [&](const auto& o) { return o.first == &c; });
        const Int stride = c.k == 2 ? 2 : 1;
        set(kernel, src, dst, params, at->second[0], at->second[1], Int(c.in), Int(c.out8), Int(c.k), dilation, h, w);
        run(kernel, size_t(w / stride), size_t(h / stride), size_t(c.out8 / 8), "Max 1.1 convolution");
    }
    // dst = SiLU(normalised x), or SiLU(dst + normalised x).
    void normalise(Mem x, Mem dst, const max11::Norm& norm, bool add, Int h, Int w) {
        const Int channels = Int(norm.scale.size());
        set(sums, x, partial, w, channels);
        run(sums, 8, size_t(h), 1, "Max 1.1 normalisation");
        rowSums.resize(size_t(h) * 16);
        check(api.EnqueueReadBuffer(queue, partial, 1, 0, rowSums.size() * sizeof(float), rowSums.data(), 0, nullptr, nullptr),
              "Max 1.1 normalisation readback");
        max11::groupFactors(rowSums.data(), h, w, norm, scaled);
        check(api.EnqueueWriteBuffer(queue, factors, 1, 0, scaled.size() * sizeof(float), scaled.data(), 0, nullptr, nullptr),
              "Max 1.1 normalisation factors");
        set(act, x, dst, factors, channels, Int(add));
        run(act, size_t(h) * w * channels, 1, 1, "Max 1.1 activation");
    }
    void blocks(Mem x, const std::vector<max11::Block>& list, Int h, Int w, Cancel cancel) {
        for (const auto& b : list) {
            if (stopped(cancel)) throw std::runtime_error("Canceled");
            convolve(x, t1, b.first, b.dilation, h, w);
            normalise(t1, t2, b.firstNorm, false, h, w);
            convolve(t2, t1, b.second, 1, h, w);
            normalise(t1, x, b.secondNorm, true, h, w);
        }
    }
    void upsample(Mem dst, Int h, Int w, Int channels) {
        set(up, low, dst, h, w, channels);
        run(up, size_t(w), size_t(h), 1, "Max 1.1 upsampling");
    }
    void read(Mem m, max11::Values& out, size_t count) {
        out.resize(count);
        check(api.EnqueueReadBuffer(queue, m, 1, 0, count * sizeof(float), out.data(), 0, nullptr, nullptr), "Max 1.1 readback");
    }

public:
    Max11Gpu(const Api& api, const max11::Model& m) : Session(api), model(m) {}
    ~Max11Gpu() override {
        if (queue) api.Finish(queue);
        for (Mem* m : {&t1, &t2, &low, &partial, &factors}) release(*m);
        for (Kernel k : {sums, act, up})
            if (k) api.ReleaseKernel(k);
    }
    const std::string& label() const override { return Session::label; }

    void init(const Candidate& selected) {
        max11::Values weights;
        const auto add = [&](const max11::Conv& c) {
            std::array<Int, 2> at{Int(weights.size()), -1};
            weights.insert(weights.end(), c.w.begin(), c.w.end());
            if (!c.bias.empty()) {
                at[1] = Int(weights.size());
                weights.insert(weights.end(), c.bias.begin(), c.bias.end());
            }
            offsets.push_back({&c, at});
        };
        for (const auto* c : {&model.stem, &model.down1, &model.down2, &model.up2, &model.up1, &model.maps, &model.feat}) add(*c);
        for (const auto* list : {&model.e1, &model.e2, &model.e3, &model.f2, &model.f1})
            for (const auto& b : *list) add(b.first), add(b.second);
        Session::init(selected, max11Source, weights.size() * sizeof(float));
        check(api.EnqueueWriteBuffer(queue, params, 1, 0, weights.size() * sizeof(float), weights.data(), 0, nullptr, nullptr),
              "Max 1.1 weights");
        Int code = 0;
        sums = api.CreateKernel(program, "sums", &code);
        check(code, "kernel");
        act = api.CreateKernel(program, "act", &code);
        check(code, "kernel");
        up = api.CreateKernel(program, "up", &code);
        check(code, "kernel");
        allocate(factors, 2 * 160 * sizeof(float), true);
    }

    void forward(const max11::Values& image, int h, int w, max11::Maps& out, ThreadPool& pool, Cancel cancel) override {
        const size_t n = size_t(h) * w;
        if (capacity < n) {
            capacity = 0;
            allocate(input, n * max11::channels * sizeof(float), true);
            allocate(a, n * 48 * sizeof(float));
            allocate(b, n / 4 * 96 * sizeof(float));
            allocate(c, n / 16 * 160 * sizeof(float));
            allocate(t1, n * 48 * sizeof(float));
            allocate(t2, n * 48 * sizeof(float));
            allocate(low, n / 4 * 48 * sizeof(float));
            capacity = n;
        }
        if (rowCapacity < size_t(h)) {
            rowCapacity = 0;
            allocate(partial, size_t(h) * 16 * sizeof(float));
            rowCapacity = size_t(h);
        }
        check(api.EnqueueWriteBuffer(queue, input, 1, 0, image.size() * sizeof(float), image.data(), 0, nullptr, nullptr),
              "Max 1.1 input");
        convolve(input, t1, model.stem, 1, h, w);
        normalise(t1, a, model.stemNorm, false, h, w);
        blocks(a, model.e1, h, w, cancel);
        convolve(a, t1, model.down1, 1, h, w);
        normalise(t1, b, model.down1Norm, false, h / 2, w / 2);
        blocks(b, model.e2, h / 2, w / 2, cancel);
        convolve(b, t1, model.down2, 1, h / 2, w / 2);
        normalise(t1, c, model.down2Norm, false, h / 4, w / 4);
        blocks(c, model.e3, h / 4, w / 4, cancel);
        convolve(c, low, model.up2, 1, h / 4, w / 4);
        upsample(b, h / 2, w / 2, 96);
        blocks(b, model.f2, h / 2, w / 2, cancel);
        convolve(b, low, model.up1, 1, h / 2, w / 2);
        upsample(a, h, w, 48);
        blocks(a, model.f1, h, w, cancel);
        max11::Values heat, feat, full, half;
        convolve(a, t1, model.maps, 1, h, w);
        convolve(a, t2, model.feat, 1, h, w);
        read(t1, heat, n * 8);
        read(t2, feat, n * 16);
        read(a, full, n * 48);
        read(b, half, n / 4 * 96);
        max11::finish(heat, feat, full, half, h, w, out, pool);
    }
};

template<class T, class... Args>
std::unique_ptr<T> selectGpu(std::string& reason, const std::string& deviceFilter, const Args&... args) {
    reason.clear();
    try {
        static const Api api;
        for (const auto& candidate : devices(api)) {
            if (candidate.name.find(deviceFilter) == std::string::npos) continue;
            try {
                auto result = std::make_unique<T>(api, args...);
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
}  // namespace

std::unique_ptr<Backend> gpu(std::string& reason, const std::string& deviceFilter) {
    return selectGpu<OpenCL>(reason, deviceFilter);
}

std::unique_ptr<residual::Encoder> residual::opencl(const residual::Model& model, std::string& reason) {
    return selectGpu<MaxEncoder>(reason, {}, model);
}

std::unique_ptr<max11::Network> max11::opencl(const max11::Model& model, std::string& reason) {
    return selectGpu<Max11Gpu>(reason, {}, model);
}
}  // namespace neo2p::cnn
#endif
