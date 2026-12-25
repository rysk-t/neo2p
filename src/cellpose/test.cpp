// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
//
// Cellpose-SAM's native implementation: neo2p_cellpose_test, no data needed.
//   neo2p_cellpose_test --run MODEL IMAGE.npy NEW_DIR [--gpu]   one image (h x w float32) through the official model:
//       normalized.npy, fields.npy (3 x h x w), ends.npy (n x 3: pixel, end y, end x), labels.npy (int32), for the
//       comparison with the official implementation (tools/compare_cellpose_native.py)
//   neo2p_cellpose_test --image BINS.npy mean|enhanced|max DIAMETER OUT.npy   the image the detector gives the network
//       for a movie of bins (t x h x w float32), as --detect computes it: the input of the comparison
//   neo2p_cellpose_test --fetch NEW_DIR [BYTES]   the official model downloaded into NEW_DIR by the system's HTTPS
//       (1.23 GB; with BYTES, stopped after that many, then continued once: the test of the real connection)

#include "cellpose/detector.h"
#include "cells.h"
#include "lccd.h"
#include "quick_config.h"
#include "s2p_shared.h"
#include "stat_io.h"
#include "motion_correct.h"
#include "npy.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>

namespace {
namespace fs = std::filesystem;
using namespace neo2p;
using namespace neo2p::cellpose;

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("FAILED: ") + what);
}

double seconds(std::chrono::steady_clock::time_point since) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
}

void run(const fs::path& modelFile, const fs::path& imageFile, const fs::path& dest, bool gpu) {
    std::string err;
    std::vector<int64_t> shape;
    std::vector<float> image;
    require(readNpyAs(imageFile, "<f4", shape, image) && shape.size() == 2, "IMAGE.npy is a 2-D float32 array");
    const int h = int(shape[0]), w = int(shape[1]);
    require(fs::create_directory(dest), "NEW_DIR is new");
    auto start = std::chrono::steady_clock::now();
    Model model;
    if (!load(modelFile, model, err)) throw std::runtime_error(err);
    std::printf("model: %.1f s, %.2f GiB\n", seconds(start), double(model.bytes()) / (1 << 30));
    core::motion::ThreadPool pool(0);
    std::unique_ptr<Engine> engine;
    if (gpu) {
        std::string reason;
        engine = graphics(model, reason);
        if (!engine) throw std::runtime_error("no GPU: " + reason);
    } else {
        engine = processor(pool);
    }
    std::printf("engine: %s, %d threads\n", engine->label().c_str(), pool.size());
    normalize(image);
    require(writeNpy(dest / "normalized.npy", "<f4", {h, w}, image), "save the normalized image");
    start = std::chrono::steady_clock::now();
    Fields f;
    if (!fields(model, *engine, image, h, w, f, pool, nullptr, err)) throw std::runtime_error(err);
    std::printf("network: %.1f s for %d tiles\n", seconds(start), tileCount(h, w));
    std::vector<float> all;
    all.insert(all.end(), f.flowY.begin(), f.flowY.end());
    all.insert(all.end(), f.flowX.begin(), f.flowX.end());
    all.insert(all.end(), f.probability.begin(), f.probability.end());
    require(writeNpy(dest / "fields.npy", "<f4", {3, h, w}, all), "save the fields");
    start = std::chrono::steady_clock::now();
    std::vector<int> pixels, endY, endX, ends;
    follow(f, pixels, endY, endX);
    for (size_t k = 0; k < pixels.size(); ++k) ends.insert(ends.end(), {pixels[k], endY[k], endX[k]});
    require(writeNpy(dest / "ends.npy", "<i4", {int64_t(pixels.size()), 3}, ends), "save the end points");
    std::vector<int> labels;
    int count = 0;
    if (!masks(f, labels, count, err)) throw std::runtime_error(err);
    std::printf("masks: %.2f s, %d masks\n", seconds(start), count);
    require(writeNpy(dest / "labels.npy", "<i4", {h, w}, labels), "save the labels");
}

void image(const fs::path& binsFile, const std::string& which, double diameter, const fs::path& out) {
    std::vector<int64_t> shape;
    std::vector<float> movie;
    require(readNpyAs(binsFile, "<f4", shape, movie) && shape.size() == 3, "BINS.npy is a 3-D float32 array");
    DetectOptions options;
    require(parseCellposeImage(which, options.cellposeImage), "the image is mean, enhanced or max");
    require(diameter > 0, "DIAMETER is positive");
    options.diameter[0] = options.diameter[1] = diameter;
    core::motion::ThreadPool pool(0);
    const int h = int(shape[1]), w = int(shape[2]);
    const std::vector<float> picture = inputImage(projections(movie, int(shape[0]), h, w, pool), options, pool);
    require(writeNpy(out, "<f4", {h, w}, picture), "save the image");
}

void arithmetic() {
    // exp and GELU against the double functions.
    std::vector<float> x, e, g;
    for (float v = -30; v <= 30; v += .00137f) x.push_back(v);
    e = x, g = x;
    exponential(e.data(), e.size());
    gelu(g.data(), g.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const double exact = std::exp(double(x[i]));
        require(std::fabs(e[i] - exact) <= 3e-7 * exact, "exp within 3e-7 of the exact value");
        const double gaussian = .5 * double(x[i]) * std::erfc(-double(x[i]) / std::sqrt(2.));
        require(std::fabs(g[i] - gaussian) <= 4e-7 * std::fabs(gaussian) + 2e-7, "GELU within 4e-7 of the exact value, or 2e-7");
    }
    // The blocked product against the plain sum, at sizes around the blocks' edges and with both layouts of B.
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> uniform(-1, 1);
    for (const auto& size : {std::array<int, 3>{1, 1, 1}, {5, 17, 3}, {6, 16, 256}, {7, 33, 257}, {97, 15, 300}, {13, 2050, 70}}) {
        const int m = size[0], n = size[1], k = size[2];
        for (const bool transposed : {false, true}) {
            const int lda = k + 3, ldb = (transposed ? k : n) + 2, ldc = n + 1;
            std::vector<float> a(size_t(m) * lda), b(size_t(transposed ? n : k) * ldb), c(size_t(m) * ldc, 9.f);
            for (float& v : a) v = uniform(rng);
            for (float& v : b) v = uniform(rng);
            multiply(m, n, k, a.data(), lda, b.data(), ldb, transposed, c.data(), ldc);
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < n; ++j) {
                    double sum = 0;
                    for (int p = 0; p < k; ++p)
                        sum += double(a[size_t(i) * lda + p]) * (transposed ? b[size_t(j) * ldb + p] : b[size_t(p) * ldb + j]);
                    require(std::fabs(c[size_t(i) * ldc + j] - sum) <= 1e-4 * (1 + std::fabs(sum)), "the blocked product");
                }
                require(c[size_t(i) * ldc + n] == 9.f, "the product stays inside its rows");
            }
        }
    }
    std::puts("  PASS  exp, GELU and the blocked product");
}

// A folder of its own under the temporary folder, removed at the end.
struct Scratch {
    fs::path dir;
    Scratch() {
        dir = fs::temp_directory_path() / fs::u8path("neo2p-cellpose-test-" + std::to_string(std::random_device{}()));
        fs::create_directories(dir);
    }
    ~Scratch() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

std::string bytesOf(const fs::path& file) {
    std::ifstream in(file, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// The model's store with a made-up file and a made-up server: no network.
void store() {
    Scratch scratch;
    std::string content(300000, '\0'), err;
    std::mt19937 random(7);
    for (auto& c : content) c = char(random());
    {
        std::ofstream(scratch.dir / "original", std::ios::binary).write(content.data(), std::streamsize(content.size()));
    }
    Source source{"model_x", "https://example.invalid/model_x", "", content.size()};
    require(sha256File(scratch.dir / "original", source.sha256, err), "SHA-256 of a file");
    {  // a known value: SHA-256 of "abc"
        std::ofstream(scratch.dir / "abc", std::ios::binary) << "abc";
        std::string hex;
        require(sha256File(scratch.dir / "abc", hex, err) &&
                hex == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "SHA-256 of abc");
    }
    // The server: sends `served` from the asked start (or from 0 when it does not know ranges), in pieces, at most
    // `limit` bytes for one request, then fails as a dropped connection does.
    std::string served = content;
    size_t limit = std::string::npos;
    bool ranges = true, online = true;
    std::vector<std::uint64_t> asked;
    const Transport server = [&](const std::string& url, std::uint64_t from, bool& restarted, const Sink& sink, std::string& problem) {
        require(url == source.url, "the address asked is the source's");
        asked.push_back(from);
        if (!online) return problem = "the server cannot be reached", false;
        if (!ranges && from) restarted = true, from = 0;
        size_t sent = 0;
        for (size_t at = size_t(from); at < served.size();) {
            const size_t count = std::min<size_t>({size_t(40000), served.size() - at, limit - sent});
            if (!count) return problem = "the connection was closed", false;
            if (!sink(reinterpret_cast<const unsigned char*>(served.data()) + at, count)) return problem = "stopped", false;
            at += count, sent += count;
        }
        return true;
    };
    const fs::path folder = scratch.dir / "cache", final = folder / "model_x", part = folder / "model_x.part";
    fs::path file;
    require(inspect(source, folder).found == Found::Missing, "nothing in a new folder");

    // Offline: nothing arrives, and the message says how to get the file by hand.
    online = false;
    require(!fetch(source, folder, server, file, err) && err.find("cannot be reached") != std::string::npos &&
            err.find(source.url) != std::string::npos && err.find("--cellpose-model") != std::string::npos, "offline is told with the way out");
    require(!fs::exists(final), "offline leaves no model file");
    online = true;

    // A connection that drops and gives nothing more: the part is kept, and the next call continues from it.
    limit = 100000;
    asked.clear();
    std::uint64_t last = 0, total = 0;
    require(!fetch(source, folder, [&](const std::string& url, std::uint64_t from, bool& restarted, const Sink& sink, std::string& problem) {
                if (from) return problem = "the connection was closed", false;
                return server(url, from, restarted, sink, problem);
            }, file, err, [&](std::uint64_t done, std::uint64_t all) { last = done, total = all; }),
            "an interrupted download fails");
    require(err.find("run again to continue") != std::string::npos && last == 100000 && total == content.size(), "and says that it can be continued");
    require(inspect(source, folder).found == Found::Partial && inspect(source, folder).arrived == 100000 && !fs::exists(final),
            "the part that arrived is kept");
    // The drops go on (100 kB for a request), and the attempts of one call take them up: 100, 200, 300 kB.
    asked.clear();
    require(fetch(source, folder, server, file, err) && file == final, "the download is continued");
    require(asked == std::vector<std::uint64_t>({100000, 200000}), "from where each connection stopped");
    require(bytesOf(final) == content && !fs::exists(part) && inspect(source, folder).found == Found::Ready, "and the file is the original");
    asked.clear();
    require(fetch(source, folder, server, file, err) && asked.empty(), "a model that is there is not downloaded again");

    // A server that does not continue sends the file from its start: the part is replaced, not appended to.
    fs::remove(final);
    limit = std::string::npos;
    {
        std::ofstream(part, std::ios::binary).write(content.data(), 50000);
    }
    ranges = false;
    require(fetch(source, folder, server, file, err) && bytesOf(final) == content, "a restarted download gives the original");
    ranges = true;

    // Bytes that are not the official ones (here one changed in the part that was kept) are never used.
    fs::remove(final);
    {
        std::string damaged = content.substr(0, 50000);
        damaged[123] ^= 1;
        std::ofstream(part, std::ios::binary).write(damaged.data(), std::streamsize(damaged.size()));
    }
    require(!fetch(source, folder, server, file, err) && err.find("not the official one") != std::string::npos, "a damaged download is refused");
    require(!fs::exists(final) && !fs::exists(part) && inspect(source, folder).found == Found::Missing, "and removed");
    require(fetch(source, folder, server, file, err) && bytesOf(final) == content, "the next download is whole");
    // A file of the right size and other bytes in the model's place is replaced.
    {
        std::string damaged = content;
        damaged[content.size() - 1] ^= 1;
        std::ofstream(final, std::ios::binary).write(damaged.data(), std::streamsize(damaged.size()));
    }
    require(inspect(source, folder).found == Found::Ready, "the size alone does not tell");
    require(fetch(source, folder, server, file, err) && bytesOf(final) == content, "a damaged model file is replaced");
    {
        std::ofstream(final, std::ios::binary) << "short";
    }
    require(inspect(source, folder).found == Found::Invalid, "a file of another size is not the model");
    // A longer file than the official one is not kept.
    fs::remove(final);
    served = content + "more";
    require(!fetch(source, folder, server, file, err) && err.find("more than") != std::string::npos && !fs::exists(part) && !fs::exists(final),
            "too many bytes are refused");
    served = content;
    // Canceled: the part stays for the next time.
    std::atomic<bool> cancel{false};
    require(!fetch(source, folder, server, file, err, [&](std::uint64_t done, std::uint64_t) { if (done >= 80000) cancel = true; }, &cancel) &&
            err == "Canceled" && inspect(source, folder).found == Found::Partial, "a canceled download keeps its part");
    require(fetch(source, folder, server, file, err) && bytesOf(final) == content, "and is continued");

    // curl's output: the heads of a redirection and of the answer, cut anywhere, then the file's bytes.
    const std::string stream = "HTTP/1.1 302 Found\r\nLocation: https://example.invalid/b\r\n\r\n"
                               "HTTP/2 206 \r\ncontent-range: bytes 5-9/10\r\n\r\nBODY\r\n\r\nX";
    for (size_t cut = 1; cut < stream.size(); ++cut) {
        Head head;
        std::string body;
        size_t at = 0;
        for (size_t count : {cut, stream.size() - cut}) {
            const unsigned char* data = nullptr;
            size_t n = 0;
            require(head.take(reinterpret_cast<const unsigned char*>(stream.data()) + at, count, data, n), "an HTTP answer is read");
            body.append(reinterpret_cast<const char*>(data), n);
            at += count;
        }
        require(head.done() && head.status() == 206 && body == "BODY\r\n\r\nX", "the head is taken off wherever the stream is cut");
    }
    {
        Head head;
        const unsigned char* data = nullptr;
        size_t n = 0;
        const std::string other = "<html>not found</html>\r\n\r\n";
        require(!head.take(reinterpret_cast<const unsigned char*>(other.data()), other.size(), data, n), "another answer is refused");
    }
    require(officialSource().url == "https://huggingface.co/mouseland/cellpose-sam/resolve/7c61431b5fbb078f3296754bd15d9f51b320f837/cpsam_v2",
            "the official address names the revision");
    std::puts("  PASS  the model's store: offline, interrupted, restarted, damaged, canceled");
}

// The real connection (not part of the tests that run by themselves: 1.23 GB).
void fetchOfficial(const fs::path& dest, std::uint64_t stopAt) {
    require(fs::create_directory(dest), "NEW_DIR is new");
    const Source source = officialSource();
    std::string err;
    fs::path file;
    std::atomic<bool> cancel{false};
    auto start = std::chrono::steady_clock::now();
    std::uint64_t shown = 0;
    const Progress progress = [&](std::uint64_t done, std::uint64_t total) {
        if (stopAt && done >= stopAt) cancel = true;
        if (done - shown >= (64u << 20) || done == total) std::printf("  %.0f / %.0f MB, %.0f s\n", done / 1e6, total / 1e6, seconds(start)), shown = done;
    };
    if (stopAt) {
        require(!fetch(source, dest, systemTransport(&cancel), file, err, progress, &cancel) && err == "Canceled", "stopped where asked");
        const auto status = inspect(source, dest);
        std::printf("stopped with %llu bytes; continuing for as many\n", (unsigned long long)status.arrived);
        const std::uint64_t first = status.arrived;
        stopAt = 2 * first, cancel = false;
        require(!fetch(source, dest, systemTransport(&cancel), file, err, progress, &cancel) && err == "Canceled", "stopped again");
        const std::uint64_t second = inspect(source, dest).arrived;
        std::printf("now %llu bytes\n", (unsigned long long)second);
        require(second > first, "the second request continued the first");
        return;
    }
    if (!fetch(source, dest, systemTransport(nullptr), file, err, progress)) throw std::runtime_error(err);
    std::printf("%s in %.0f s\n", file.u8string().c_str(), seconds(start));
}

// A small network of Cellpose-SAM's form with random weights (the official one is 1.2 GB and is not in the tests).
// probabilityBias: added to the bias of the cell probability's outputs (very negative: no pixel is a cell).
std::vector<Tensor> smallTensors(int width, int headWidth, int depth, int neck, float probabilityBias, unsigned seed) {
    std::mt19937 random(seed);
    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<Tensor> out;
    const auto add = [&](const std::string& key, std::vector<std::int64_t> shape, float scale, float offset = 0.f) -> Tensor& {
        Tensor t;
        t.key = key, t.shape = std::move(shape);
        size_t n = 1;
        for (auto d : t.shape) n *= size_t(d);
        t.values.resize(n);
        for (auto& v : t.values) v = offset + scale * normal(random);
        out.push_back(std::move(t));
        return out.back();
    };
    add("encoder.patch_embed.proj.weight", {width, 3, patch, patch}, .2f);
    add("encoder.patch_embed.proj.bias", {width}, .1f);
    add("encoder.pos_embed", {1, grid, grid, width}, .2f);
    for (int i = 0; i < depth; ++i) {
        const std::string base = "encoder.blocks." + std::to_string(i) + ".";
        add(base + "norm1.weight", {width}, .1f, 1.f), add(base + "norm1.bias", {width}, .1f);
        add(base + "norm2.weight", {width}, .1f, 1.f), add(base + "norm2.bias", {width}, .1f);
        add(base + "attn.rel_pos_h", {27, headWidth}, .2f), add(base + "attn.rel_pos_w", {27, headWidth}, .2f);
        add(base + "attn.qkv.weight", {3 * width, width}, .2f), add(base + "attn.qkv.bias", {3 * width}, .1f);
        add(base + "attn.proj.weight", {width, width}, .2f), add(base + "attn.proj.bias", {width}, .1f);
        add(base + "mlp.lin1.weight", {4 * width, width}, .2f), add(base + "mlp.lin1.bias", {4 * width}, .1f);
        add(base + "mlp.lin2.weight", {width, 4 * width}, .2f), add(base + "mlp.lin2.bias", {width}, .1f);
    }
    add("encoder.neck.0.weight", {neck, width, 1, 1}, .3f);
    add("encoder.neck.1.weight", {neck}, .1f, 1.f), add("encoder.neck.1.bias", {neck}, .1f);
    add("encoder.neck.2.weight", {neck, neck, 3, 3}, .2f);
    add("encoder.neck.3.weight", {neck}, .1f, 1.f), add("encoder.neck.3.bias", {neck}, .1f);
    add("out.weight", {readout, neck, 1, 1}, .3f);
    Tensor& bias = add("out.bias", {readout}, .1f);
    for (int c = 2 * patch * patch; c < readout; ++c) bias.values[size_t(c)] += probabilityBias;  // the third plane
    Tensor& w2 = add("W2", {readout, outputs, patch, patch}, 0.f);
    for (int c = 0; c < readout; ++c) w2.values[size_t(c) * readout + size_t(c)] = 1.f;
    return out;
}

std::shared_ptr<const Model> smallModel(float probabilityBias, unsigned seed = 5) {
    auto tensors = smallTensors(16, 8, 2, 8, probabilityBias, seed);
    auto model = std::make_shared<Model>();
    std::string err;
    if (!build(tensors, *model, err)) throw std::runtime_error(err);
    return model;
}

// The file of a model: written as torch.save writes it, read back, and the same network.
void archive() {
    Scratch scratch;
    std::string err;
    const auto original = smallTensors(16, 8, 2, 8, 0.f, 11);
    require(writeArchive(scratch.dir / "small", original, err), "write a model file");
    std::vector<Tensor> read;
    require(readArchive(scratch.dir / "small", read, err), "read it back");
    require(read.size() == original.size(), "every tensor is read");
    for (size_t i = 0; i < read.size(); ++i)
        require(read[i].key == original[i].key && read[i].shape == original[i].shape && read[i].values == original[i].values, "as it was written");
    auto first = original;
    Model a, b;
    require(build(first, a, err) && build(read, b, err), "both give a model");
    require(a.width == 16 && a.heads == 2 && a.blocks.size() == 2 && a.neck == 8, "of the sizes written");
    core::motion::ThreadPool pool(2);
    std::vector<float> tileIn(size_t(tile) * tile), outA(size_t(outputs) * tile * tile), outB(outA.size());
    std::mt19937 random(3);
    for (auto& v : tileIn) v = float(random() % 1000) / 1000.f;
    require(forward(a, *processor(pool), tileIn.data(), outA.data(), pool, nullptr, err) &&
            forward(b, *processor(pool), tileIn.data(), outB.data(), pool, nullptr, err) && outA == outB, "and the same output");
    bool finite = true, varied = false;
    for (float v : outA) finite = finite && std::isfinite(v), varied = varied || v != outA[0];
    require(finite && varied, "the output is finite and not constant");
    // A file that is not the official one is never used as the model, wherever it comes from.
    Model refused;
    require(!load(scratch.dir / "small", refused, err) && err.find("not the official") != std::string::npos, "another file is not the official model");
    std::shared_ptr<const Model> none;
    require(!obtain((scratch.dir / "small").u8string(), false, none, err) && !none && err.find("not the official") != std::string::npos,
            "nor when it is given as the local copy");
    require(!obtain((scratch.dir / "absent").u8string(), false, none, err) && err.find("no model file") != std::string::npos, "a missing local copy is said");
    // The terms told when a download starts: the three statements and where to read more, in one line that starts
    // with the detector's name (the Python package shows such a line whatever its verbose is). A local copy is
    // read without them.
    {
        const std::string terms = downloadTerms();
        for (const char* part : {"BSD-3-Clause", "Segment Anything", "Apache-2.0", "CC-BY-NC", "NOTICE.md"})
            require(terms.find(part) != std::string::npos, (std::string("the download's terms name ") + part).c_str());
        require(terms.rfind("Cellpose-SAM: the model is published as ", 0) == 0 && terms.find('\n') == std::string::npos, "in one line, with the detector's name first");
        std::vector<std::string> told;
        require(!obtain((scratch.dir / "absent").u8string(), true, none, err, {}, nullptr, [&](const std::string& text) { told.push_back(text); }) && told.empty(),
                "nothing is told for a local copy");
    }
    // A damaged file (cut short) is an error, not a crash.
    {
        const std::string bytes = bytesOf(scratch.dir / "small");
        std::ofstream(scratch.dir / "cut", std::ios::binary).write(bytes.data(), std::streamsize(bytes.size() / 2));
        std::vector<Tensor> cut;
        require(!readArchive(scratch.dir / "cut", cut, err) && !err.empty(), "a file cut short is refused");
    }
    std::puts("  PASS  a model file written, read back and run; other files refused as the official model");
}

RoiStat box(int top, int left, int rows, int columns, int skipRow = -1) {
    RoiStat roi;
    for (int y = top; y < top + rows; ++y)
        for (int x = left; x < left + columns; ++x)
            if (y != skipRow) roi.ypix.push_back(y), roi.xpix.push_back(x);
    roi.lam.assign(roi.ypix.size(), 1.f / float(roi.ypix.size()));
    roi.med[0] = top + rows / 2, roi.med[1] = left + columns / 2;
    return roi;
}

bool samePixels(const RoiStat& a, const RoiStat& b) { return a.ypix == b.ypix && a.xpix == b.xpix && a.lam == b.lam; }

Candidates candidatesOf(std::vector<RoiStat> stat) {
    Candidates c;
    for (auto& roi : stat) roi.detectedBy = detectorName;
    c.run.masks = int(stat.size());
    c.stat = std::move(stat);
    return c;
}

// Joining Cellpose-SAM's masks to another detector's ROIs: the rule of detector.h, case by case.
void joining() {
    const int h = 40, w = 40;
    DetectOptions options;
    const auto firstOf = [](std::vector<RoiStat> stat) {
        DetectOutput out;
        out.found = int(stat.size());
        out.stat = std::move(stat);
        return out;
    };
    {  // no candidate: the first detector's result as it was
        const std::vector<RoiStat> given = {box(2, 2, 6, 6), box(2, 20, 6, 6)};
        DetectOutput out = firstOf(given);
        join(out, candidatesOf({}), "suite2p", h, w, options);
        require(out.stat.size() == 2 && samePixels(out.stat[0], given[0]) && samePixels(out.stat[1], given[1]) && out.found == 2, "no candidate changes nothing");
        require(out.stat[0].detectedBy == "suite2p" && out.stat[1].detectedBy == "suite2p", "and the ROIs are the first detector's");
        require(out.cellpose.first == 2 && out.cellpose.added == 0 && out.cellpose.duplicates == 0 && !out.limitReached, "nothing is counted");
    }
    {  // only Cellpose-SAM finds something
        const std::vector<RoiStat> masks = {box(0, 36, 4, 4), box(30, 0, 5, 5)};  // the first in the image's corner
        DetectOutput out = firstOf({});
        join(out, candidatesOf(masks), "neosoma-residual-cnn", h, w, options);
        require(out.stat.size() == 2 && samePixels(out.stat[0], masks[0]) && samePixels(out.stat[1], masks[1]), "all masks are added, in their order");
        require(out.stat[0].detectedBy == detectorName && out.cellpose.added == 2 && out.found == 2, "as Cellpose-SAM's");
        require(out.stat[0].overlap.size() == 16 && std::count(out.stat[0].overlap.begin(), out.stat[0].overlap.end(), 1) == 0, "a mask at the edge is whole and overlaps nothing");
    }
    {  // neither finds anything
        DetectOutput out = firstOf({});
        join(out, candidatesOf({}), "suite2p", h, w, options);
        require(out.stat.empty() && out.found == 0 && !out.limitReached, "nothing from nothing");
    }
    {  // the same cell, another cell, and the order
        const std::vector<RoiStat> given = {box(2, 2, 6, 6), box(2, 20, 6, 6)};
        const RoiStat half = box(2, 5, 6, 6);     // 18 of its 36 pixels in the first ROI: exactly half
        const RoiStat apart = box(12, 2, 6, 6);   // no pixel shared
        const RoiStat under = box(3, 23, 6, 6);   // 15 of 36 in the second ROI: under half
        DetectOutput out = firstOf(given);
        join(out, candidatesOf({half, apart, under}), "suite2p", h, w, options);
        require(out.stat.size() == 4 && samePixels(out.stat[0], given[0]) && samePixels(out.stat[1], given[1]), "the first detector's ROIs stay first, with their masks");
        require(samePixels(out.stat[2], apart) && samePixels(out.stat[3], under), "then the masks that are other cells, by label");
        require(out.stat[0].detectedBy == std::string("suite2p+") + detectorName && out.stat[1].detectedBy == "suite2p", "a ROI that Cellpose-SAM found too says so");
        require(out.stat[2].detectedBy == detectorName && out.stat[3].detectedBy == detectorName, "the added masks are Cellpose-SAM's");
        require(out.cellpose.duplicates == 1 && out.cellpose.added == 2 && out.cellpose.covered == 0 && out.found == 4, "the counts");
        require(foundByCellpose(out.stat[0]) && !foundByCellpose(out.stat[1]) && foundByCellpose(out.stat[2]), "what Cellpose-SAM found");
        // The pixels in two ROIs are marked in both, for the extraction.
        const auto marked = [](const RoiStat& roi) { return int(std::count(roi.overlap.begin(), roi.overlap.end(), 1)); };
        require(marked(out.stat[1]) == 15 && marked(out.stat[3]) == 15 && marked(out.stat[0]) == 0 && marked(out.stat[2]) == 0, "shared pixels are marked in both ROIs");
        // The smaller mask decides: a small mask inside a large ROI is that cell.
        DetectOutput large = firstOf({box(10, 10, 20, 20)});
        join(large, candidatesOf({box(12, 12, 4, 4)}), "suite2p", h, w, options);
        require(large.stat.size() == 1 && large.cellpose.duplicates == 1, "a mask inside a ROI is the same cell");
        // A limit on the ROIs is the first detector's limit too.
        DetectOutput limited = firstOf(given);
        DetectOptions few = options;
        few.maxRois = 3;
        join(limited, candidatesOf({half, apart, under}), "suite2p", h, w, few);
        require(limited.stat.size() == 3 && limited.limitReached && limited.cellpose.added == 1, "max_iterations stops the adding");
    }
    {  // a mask over two ROIs that are there
        const std::vector<RoiStat> given = {box(20, 0, 4, 20), box(26, 0, 4, 20)};
        const RoiStat threeQuarters = box(21, 5, 8, 10);     // 30 + 30 of its 80 pixels: exactly three quarters
        const RoiStat more = box(21, 5, 8, 10, 24);          // 30 + 30 of 70
        DetectOutput out = firstOf(given);
        join(out, candidatesOf({threeQuarters}), "suite2p", h, w, options);
        require(out.stat.size() == 3 && out.cellpose.covered == 0, "three quarters inside the ROIs is still added");
        DetectOutput other = firstOf(given);
        join(other, candidatesOf({more}), "suite2p", h, w, options);
        require(other.stat.size() == 2 && other.cellpose.covered == 1 && other.cellpose.duplicates == 0, "more than three quarters is left out");
        require(other.stat[0].detectedBy == "suite2p" && other.stat[1].detectedBy == "suite2p", "and no ROI is marked for it");
    }
    std::puts("  PASS  joining: no candidate, one detector only, the same cell, covered masks, the edge, the limit");
}

// Projections, the input image, the masks as ROIs and the detection area.
void images() {
    core::motion::ThreadPool pool(3);
    const int bins = 4, h = 5, w = 6;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> movie(size_t(bins) * h * w);
    for (int b = 0; b < bins; ++b)
        for (int i = 0; i < h * w; ++i) movie[size_t(b) * h * w + i] = float(10 * i + (b == 2 ? 7 : b));
    movie[size_t(1) * h * w + 3] = nan;                               // one sample missing
    for (int b = 0; b < bins; ++b) movie[size_t(b) * h * w + 8] = nan;  // a pixel never sampled
    const Projections p = projections(movie, bins, h, w, pool);
    require(p.h == h && p.w == w && p.mean[0] == 2.75f && p.maximum[0] == 7.f, "mean and maximum over the bins");
    require(p.mean[3] == float((30 + 37 + 33) / 3.) && p.maximum[3] == 37.f, "a missing sample is left out");
    require(std::isnan(p.mean[8]) && std::isnan(p.maximum[8]), "a pixel never sampled has no value");
    DetectOptions options;
    options.diameter[0] = options.diameter[1] = 2;
    options.cellposeImage = CellposeImage::Mean;
    const auto mean = inputImage(p, options, pool);
    options.cellposeImage = CellposeImage::Max;
    const auto maximum = inputImage(p, options, pool);
    options.cellposeImage = CellposeImage::Enhanced;
    const auto enhanced = inputImage(p, options, pool);
    require(mean[0] == 2.75f && maximum[0] == 7.f && mean[8] == 2.75f && maximum[8] == 7.f, "the image asked for, the missing pixel as the darkest");
    require(enhanced == enhancedMean(mean, h, w, 2, 1., pool) && enhanced != mean && mean != maximum, "the enhanced mean is Suite2p's");
    CellposeImage parsed = CellposeImage::Mean;
    require(parseCellposeImage("max", parsed) && parsed == CellposeImage::Max && parseCellposeImage("enhanced", parsed) &&
            parsed == CellposeImage::Enhanced && parseCellposeImage("mean", parsed) && !parseCellposeImage("maximum", parsed), "the images' names");

    // Labels to ROIs: a crop at (10, 20) of a 60 x 70 image; a mask in the crop's corner, a ring, an unused label.
    const int ch = 12, cw = 12, y0 = 10, x0 = 20;
    std::vector<int> labels(size_t(ch) * cw, 0);
    for (int y = 0; y < 3; ++y)
        for (int x = 9; x < 12; ++x) labels[size_t(y) * cw + x] = 1;  // the upper right corner
    for (int y = 5; y < 10; ++y)
        for (int x = 2; x < 7; ++x)
            if (y == 5 || y == 9 || x == 2 || x == 6) labels[size_t(y) * cw + x] = 3;  // a ring: its centre is not in it
    auto stat = rois(labels, 3, ch, cw, y0, x0);
    require(stat.size() == 2 && stat[0].ypix.size() == 9 && stat[1].ypix.size() == 16, "one ROI for each label with pixels");
    require(stat[0].ypix.front() == 10 && stat[0].xpix.front() == 29 && stat[0].ypix.back() == 12 && stat[0].xpix.back() == 31, "in the full image's coordinates");
    require(stat[0].med[0] == 11 && stat[0].med[1] == 30, "the middle of a square");
    bool inside = false;
    for (size_t i = 0; i < stat[1].ypix.size(); ++i) inside = inside || (stat[1].ypix[i] == stat[1].med[0] && stat[1].xpix[i] == stat[1].med[1]);
    require(inside, "the middle of a ring is one of its pixels");
    float sum = 0;
    for (float v : stat[1].lam) sum += v;
    require(std::fabs(sum - 1.f) < 1e-6f && stat[1].detectedBy == detectorName, "equal weights that sum to 1");
    // The detection area: a mask whose middle is outside is left out.
    auto area = std::make_shared<std::vector<uint8_t>>(size_t(ch) * cw, uint8_t(0));
    for (int y = 4; y < ch; ++y)
        for (int x = 0; x < cw; ++x) (*area)[size_t(y) * cw + x] = 1;  // the lower part
    options.area = area;
    Candidates in;
    admit(stat, ch, cw, y0, x0, 60, 70, options, in);
    require(in.stat.size() == 1 && in.run.outside == 1 && in.stat[0].ypix.size() == 16 && in.stat[0].npix == 16, "the area leaves out the mask outside it");
    options.area.reset();
    Candidates all;
    admit(stat, ch, cw, y0, x0, 60, 70, options, all);
    require(all.stat.size() == 2 && all.run.outside == 0 && all.stat[0].npix == 9 && all.stat[0].somaCrop.size() == 9, "without an area every mask is kept, with its statistics");
    std::puts("  PASS  projections, the input image, masks as ROIs, the detection area");
}

// The detectors as the programs call them, with a small network in place of the official one.
void detectors() {
    const int bins = 40, h = 96, w = 96;
    std::mt19937 random(1567);
    std::vector<float> movie(size_t(bins) * h * w);
    const int centers[3][2] = {{24, 26}, {50, 62}, {72, 30}};  // three cells active at different times (as lccd_test's movie)
    for (int t = 0; t < bins; ++t)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                float value = 100.f + float(random() % 2048) / 512.f;
                for (int i = 0; i < 3; ++i) {
                    if (t % 6 != i + 1 && t % 6 != i + 2) continue;
                    const int dy = y - centers[i][0], dx = x - centers[i][1], r2 = dy * dy + dx * dx;
                    if (r2 <= 36) value += float(42 * std::exp(-r2 / 18.0));
                }
                movie[(size_t(t) * h + size_t(y)) * w + size_t(x)] = value;
            }
    std::string err;
    DetectOptions options;
    options.threads = 2;
    options.cellposeLoaded = smallModel(-50.f);  // no pixel is a cell: Cellpose-SAM finds nothing
    const auto run = [&](DetectMethod method, DetectOutput& out, const DetectOptions& given) {
        DetectOptions o = given;
        o.method = method;
        if (usesMax(method)) o.cnnDevice = CnnDevice::Cpu;
        auto copy = movie;
        return neo2p::detectWithMethod(copy, bins, h, w, 0, 0, h, w, o, out, err);
    };
    DetectOutput alone;
    require(run(DetectMethod::CellposeSam, alone, options), err.c_str());
    require(alone.stat.empty() && alone.found == 0 && alone.cellpose.masks == 0 && !alone.limitReached, "no cell: no ROI, no error");
    require(alone.meanImg.size() == size_t(h) * w && alone.maxProj.size() == size_t(h) * w && alone.Vcorr.size() == size_t(h) * w &&
            alone.cellpose.backend == "CPU" && alone.spatscalePix == 12, "with the images and what ran");
    for (const auto [combined, single] : {std::pair{DetectMethod::Suite2pCellposeSam, DetectMethod::Suite2p},
                                         std::pair{DetectMethod::MaxCellposeSam, DetectMethod::NeoSomaResidualCnn}}) {
        DetectOutput both, one;
        require(run(single, one, options), err.c_str());
        require(run(combined, both, options), err.c_str());
        require(both.stat.size() == one.stat.size() && both.found == one.found && both.cellpose.first == int(one.stat.size()) && both.cellpose.added == 0,
                "without Cellpose-SAM masks the result is the first detector's");
        for (size_t i = 0; i < one.stat.size(); ++i)
            require(samePixels(both.stat[i], one.stat[i]) && both.stat[i].overlap == one.stat[i].overlap && both.stat[i].npixNorm == one.stat[i].npixNorm &&
                    both.stat[i].detectedBy == detectMethodName(single) && one.stat[i].detectedBy.empty(), "ROI by ROI, with its detector's name");
        if (single == DetectMethod::Suite2p) require(!one.stat.empty(), "(Suite2p finds the discs of the test)");
    }
    // Max's other models: the joined run has the model of its settings, as Max alone.
    for (const auto model : {CnnModel::Max10N, CnnModel::Max11RiboBeta}) {
        DetectOptions chosen = options;
        chosen.cnnModel = model;
        DetectOutput both, one;
        require(run(DetectMethod::NeoSomaResidualCnn, one, chosen), err.c_str());
        require(run(DetectMethod::MaxCellposeSam, both, chosen), err.c_str());
        require(one.cnn.model == model && both.cnn.model == model && both.cnn.weightsSha256 == one.cnn.weightsSha256 && !one.cnn.weightsSha256.empty(),
                "the model that ran, alone and joined");
        require(both.stat.size() == one.stat.size() && both.cellpose.first == int(one.stat.size()) && both.cellpose.added == 0, "the same ROIs with another Max model");
        for (size_t i = 0; i < one.stat.size(); ++i)
            require(samePixels(both.stat[i], one.stat[i]) && both.stat[i].detectedBy == detectMethodName(DetectMethod::NeoSomaResidualCnn), "ROI by ROI");
    }
    // The same image whatever was done to the movie afterwards: the projections kept by a runner (the window and the
    // command line both do) give what the untouched movie gives, for each input image.
    options.cellposeLoaded = smallModel(0.f);
    std::vector<float> previous;
    for (const auto image : {CellposeImage::Mean, CellposeImage::Enhanced, CellposeImage::Max}) {
        options.cellposeImage = image;
        Candidates direct, kept;
        require(find(movie, bins, h, w, 0, 0, h, w, options, direct, err), err.c_str());
        DetectOptions later = options;
        later.cellposeProjections = keep(movie, bins, h, w, 2);
        std::vector<float> changed(movie.size(), 1.f);  // (as after a denoising: another movie)
        require(find(changed, bins, h, w, 0, 0, h, w, later, kept, err), err.c_str());
        require(direct.probability == kept.probability && direct.stat.size() == kept.stat.size() && direct.run.masks == kept.run.masks, "the kept projections decide");
        Candidates again;
        require(find(movie, bins, h, w, 0, 0, h, w, options, again, err) && again.probability == direct.probability, "the same input gives the same output");
        require(direct.probability != previous, "another input image gives another output");
        previous = direct.probability;
    }
    // Wrong sizes are errors.
    Candidates none;
    require(!find(movie, bins, h, w, 0, 0, h - 1, w, options, none, err) && err.find("invalid") != std::string::npos, "a crop larger than the image is refused");
    DetectOptions wrong = options;
    wrong.cellposeProjections = keep(movie, bins, h / 2, w, 1);
    require(!find(movie, bins, h, w, 0, 0, h, w, wrong, none, err), "projections of another crop are refused");
    std::atomic<bool> cancel{true};
    require(!find(movie, bins, h, w, 0, 0, h, w, options, none, err, &cancel) && err == "Canceled", "a canceled detection says so");
    std::puts("  PASS  the detectors: no candidate, one detector only, the input images, the kept projections");
}

// Settings, presets and names: the new methods, and Hybrid of earlier settings kept as it is.
void settings() {
    using nlohmann::json;
    require(std::string(detectMethodName(DetectMethod::CellposeSam)) == "cellpose-sam" && std::string(detectMethodName(DetectMethod::MaxCellposeSam)) == "max-cellpose-sam" &&
            std::string(detectMethodName(DetectMethod::Suite2pCellposeSam)) == "suite2p-cellpose-sam" && std::string(detectMethodName(DetectMethod::Hybrid)) == "hybrid", "the detectors' names");
    require(int(DetectMethod::Suite2p) == 0 && int(DetectMethod::Lccd) == 1 && int(DetectMethod::Hybrid) == 2 && int(DetectMethod::NeoSoma) == 3 &&
            int(DetectMethod::NeoSomaCnn) == 4 && int(DetectMethod::NeoSomaResidualCnn) == 5 && int(DetectMethod::CellposeSam) == 6 &&
            int(DetectMethod::MaxCellposeSam) == 7 && int(DetectMethod::Suite2pCellposeSam) == 8, "the numbers saved in presets do not move");
    require(usesMax(DetectMethod::MaxCellposeSam) && usesCnn(DetectMethod::MaxCellposeSam) && !usesSuite2p(DetectMethod::MaxCellposeSam) &&
            usesSuite2p(DetectMethod::Suite2pCellposeSam) && !usesCnn(DetectMethod::Suite2pCellposeSam) && !usesLccd(DetectMethod::Suite2pCellposeSam) &&
            usesCellpose(DetectMethod::CellposeSam) && !usesCnn(DetectMethod::CellposeSam) && !usesSuite2p(DetectMethod::CellposeSam) &&
            !usesCellpose(DetectMethod::Hybrid) && usesLccd(DetectMethod::Hybrid) && usesSuite2p(DetectMethod::Hybrid), "what each method uses");
    require(firstDetector(DetectMethod::MaxCellposeSam) == DetectMethod::NeoSomaResidualCnn && firstDetector(DetectMethod::Suite2pCellposeSam) == DetectMethod::Suite2p &&
            firstDetector(DetectMethod::CellposeSam) == DetectMethod::CellposeSam && firstDetector(DetectMethod::Hybrid) == DetectMethod::Hybrid, "the first detector of two");
    // Max with Cellpose-SAM has Max's one-second bins; the others the usual ones.
    require(detectionBinSize(DetectMethod::MaxCellposeSam, 9000, 5000, .7, 30, 0) == detectionBinSize(DetectMethod::NeoSomaResidualCnn, 9000, 5000, .7, 30, 0) &&
            detectionBinSize(DetectMethod::Suite2pCellposeSam, 9000, 5000, .7, 30, 0) == detectionBinSize(DetectMethod::Suite2p, 9000, 5000, .7, 30, 0) &&
            detectionBinSize(DetectMethod::CellposeSam, 9000, 5000, .7, 30, 0) == detectionBinSize(DetectMethod::Suite2p, 9000, 5000, .7, 30, 0), "the bins");
    std::string err;
    require(!validateCnnBins(DetectMethod::MaxCellposeSam, 300, 5000, .7, 30, 0, err) && validateCnnBins(DetectMethod::CellposeSam, 300, 5000, .7, 30, 0, err),
            "Max's need of 32 one-second bins holds with Cellpose-SAM");
    // Settings written and read.
    for (const auto method : {DetectMethod::CellposeSam, DetectMethod::MaxCellposeSam, DetectMethod::Suite2pCellposeSam}) {
        DetectOptions o;
        o.method = method, o.cellposeImage = CellposeImage::Max, o.cellposeModel = "D:/models/cpsam_v2";
        o.cellposeLoaded = smallModel(0.f);
        const json j = detectionSettings(o);
        require(j.at("method") == int(method) && j.at("cellposeImage") == "max" && j.at("cellposeModel") == "D:/models/cpsam_v2", "the settings of a method with Cellpose-SAM");
        require(j.contains("cnnWeights") == usesMax(method), "Max's weights only with Max");
        DetectOptions back;
        back.cellposeLoaded = o.cellposeLoaded;
        readDetectionSettings(j, back);
        require(back.method == method && back.cellposeImage == CellposeImage::Max && back.cellposeModel == o.cellposeModel && !back.cellposeLoaded, "read back; the loaded model is not kept");
        require(detectJson(o).at("detector") == detectMethodName(method) && detectJson(o).at("cellpose_image") == "max", "and in the run's record");
    }
    // Max's model (max-1.0, max-1.0n, max-1.1ribo-beta) with Cellpose-SAM: kept as for Max alone, and only with Max.
    for (const auto model : cnnModels) {
        DetectOptions o;
        o.method = DetectMethod::MaxCellposeSam, o.cnnModel = model, o.cnnDevice = CnnDevice::Cpu;
        const json j = detectionSettings(o);
        require(j.contains("maxModel") == (model != CnnModel::Max10) && j.value("maxModel", std::string("max-1.0")) == cnnModelId(model), "the Max model in the joined settings");
        DetectOptions back;
        back.cnnModel = CnnModel::Max11RiboBeta;
        readDetectionSettings(j, back);
        require(back.method == DetectMethod::MaxCellposeSam && back.cnnModel == model, "and read back");
        require(detectJson(o).contains("max_model") == (model != CnnModel::Max10) && detectJson(o).value("max_model", std::string("max-1.0")) == cnnModelId(model) &&
                detectJson(o).at("detector") == "max-cellpose-sam", "and in the run's record");
        const json base = {{"detection", j}, {"classifier", ""}, {"binSize", 0}};
        const auto to = [&](DetectMethod method) { return quick::settings(base, 12, false, 1, 1, 1., 30., quick::Target::Normal, method).at("detection"); };
        require(to(DetectMethod::MaxCellposeSam).value("maxModel", std::string("max-1.0")) == cnnModelId(model) &&
                to(DetectMethod::NeoSomaResidualCnn).value("maxModel", std::string("max-1.0")) == cnnModelId(model), "Quick config keeps the model between Max alone and joined");
        require(!to(DetectMethod::Suite2pCellposeSam).contains("maxModel") && !to(DetectMethod::CellposeSam).contains("maxModel"), "and drops it without Max");
        DetectOptions other = o;
        other.method = DetectMethod::Suite2pCellposeSam;
        require(!detectionSettings(other).contains("maxModel") && !detectJson(other).contains("max_model"), "no Max model in the settings of Suite2p with Cellpose-SAM");
        json wrong = detectionSettings(other);
        wrong["maxModel"] = "max-1.0n";
        DetectOptions read;
        read.cnnModel = CnnModel::Max10N;
        readDetectionSettings(wrong, read);
        require(read.cnnModel == CnnModel::Max10, "a model named in other settings is not taken");
    }
    {  // settings from before Cellpose-SAM
        DetectOptions before;
        before.method = DetectMethod::Suite2p;
        json j = detectionSettings(before);
        require(!j.contains("cellposeImage") && !j.contains("cellposeModel"), "the other detectors' settings are as before");
        DetectOptions o;
        o.cellposeImage = CellposeImage::Max, o.cellposeModel = "x";
        readDetectionSettings(j, o);
        require(o.method == DetectMethod::Suite2p && o.cellposeImage == CellposeImage::Mean && o.cellposeModel.empty(), "and read with the defaults");
        j["method"] = int(DetectMethod::Suite2pCellposeSam), j["cellposeImage"] = "brightest";
        bool refused = false;
        try { readDetectionSettings(j, o); } catch (const std::runtime_error&) { refused = true; }
        require(refused, "an unknown image is refused");
    }
    {  // Hybrid of an earlier preset: read as Hybrid, written as Hybrid, never another method
        DetectOptions old;
        old.method = DetectMethod::Hybrid, old.lccdThreshold = 4.25, old.lccdRadius = 5;
        const json saved = detectionSettings(old);
        require(saved.at("method") == 2, "Hybrid's number");
        DetectOptions read;
        readDetectionSettings(saved, read);
        require(read.method == DetectMethod::Hybrid && read.lccdThreshold == 4.25 && read.lccdRadius == 5 && detectionSettings(read) == saved, "an earlier Hybrid preset stays Hybrid");
        require(detectJson(read).at("detector") == "hybrid" && !detectJson(read).contains("cellpose_image"), "and its record has nothing of Cellpose-SAM");
        const json base = {{"detection", saved}, {"classifier", kBuiltinClassifier}};
        const json quick = quick::settings(base, 12, false, 1, 1, 1., 30., quick::Target::Normal, DetectMethod::Hybrid);
        require(quick.at("detection").at("method") == 2 && !quick.at("detection").contains("cellposeImage") && quick.at("classifier") == kBuiltinClassifier,
                "Quick config keeps it when it is not changed");
    }
    {  // Quick config: switching to and from the methods with Cellpose-SAM
        DetectOptions suite;
        suite.method = DetectMethod::Suite2p;
        const json base = {{"detection", detectionSettings(suite)}, {"classifier", kBuiltinClassifier}, {"binSize", 7}};
        const auto to = [&](const json& from, DetectMethod method) { return quick::settings(from, 12, false, 1, 1, 1., 30., quick::Target::Normal, method); };
        const json alone = to(base, DetectMethod::CellposeSam);
        require(alone.at("detection").at("method") == 6 && alone.at("detection").at("cellposeImage") == "mean" && alone.at("detection").at("cellposeModel") == "" &&
                alone.at("classifier") == "" && alone.at("binSize") == 7, "Cellpose-SAM alone: the mean image, no classifier");
        const json withSuite = to(base, DetectMethod::Suite2pCellposeSam);
        require(withSuite.at("detection").at("method") == 8 && withSuite.at("classifier") == kBuiltinClassifier && withSuite.at("detection").at("cellposeImage") == "mean",
                "with Suite2p: Suite2p's classifier stays");
        const json withMax = to(base, DetectMethod::MaxCellposeSam);
        require(withMax.at("detection").at("method") == 7 && withMax.at("classifier") == "" && withMax.at("detection").at("cnnDevice") == "cpu" &&
                withMax.at("binSize") == 0 && withMax.at("detection").contains("cnnWeights"), "with Max: Max's settings");
        json chosen = withMax;
        chosen["detection"]["cellposeImage"] = "max", chosen["detection"]["cnnDevice"] = "gpu";
        const json same = to(chosen, DetectMethod::MaxCellposeSam);
        require(same.at("detection").at("cellposeImage") == "max" && same.at("detection").at("cnnDevice") == "gpu", "a choice made is kept");
        const json onlyMax = to(chosen, DetectMethod::NeoSomaResidualCnn);
        require(!onlyMax.at("detection").contains("cellposeImage") && !onlyMax.at("detection").contains("cellposeModel") && onlyMax.at("detection").at("cnnDevice") == "gpu",
                "to Max alone: Cellpose-SAM's settings go, Max's stay");
        const json back = to(alone, DetectMethod::Suite2p);
        require(!back.at("detection").contains("cellposeImage") && back.at("classifier") == kBuiltinClassifier, "back to Suite2p: its classifier again");
        DetectOptions read;
        readDetectionSettings(withMax.at("detection"), read);
        require(read.method == DetectMethod::MaxCellposeSam && read.cnnDevice == CnnDevice::Cpu, "and the settings made are read");
    }
    require(switchedClassifier(DetectMethod::Suite2p, DetectMethod::CellposeSam, kBuiltinClassifier, kBuiltinClassifier).empty() &&
            switchedClassifier(DetectMethod::CellposeSam, DetectMethod::Suite2pCellposeSam, "", kBuiltinClassifier) == kBuiltinClassifier &&
            switchedClassifier(DetectMethod::Suite2p, DetectMethod::Suite2pCellposeSam, kBuiltinClassifier, kBuiltinClassifier) == kBuiltinClassifier, "the classifier on a switch");
    require(fixedDetection(DetectMethod::CellposeSam) && fixedDetection(DetectMethod::Suite2pCellposeSam) && !fixedDetection(DetectMethod::Suite2p) &&
            !fixedDetection(DetectMethod::Hybrid), "Auto-optimize is for the other detectors");

    // Who found a ROI is written and read (stat.json), and Cellpose-SAM's ROIs stay cells whatever the classifier says.
    Scratch scratch;
    std::vector<RoiStat> stat = {box(4, 4, 5, 5), box(4, 14, 5, 5), box(14, 4, 5, 5), box(14, 14, 5, 5)};
    stat[0].detectedBy = "suite2p", stat[1].detectedBy = std::string("suite2p+") + detectorName, stat[2].detectedBy = detectorName;
    DetectOptions plain;
    plain.somaCrop = false, plain.maxOverlap = 1;
    roiStats(stat, 24, 24, plain);
    const int frames = 60;
    std::mt19937 random(8);
    std::normal_distribution<float> noise(50.f, 3.f);
    const FrameSource frame = [&](int, float* buffer) {
        for (int i = 0; i < 24 * 24; ++i) buffer[i] = noise(random);
        return true;
    };
    ExtractOptions extract;
    extract.fs = 30, extract.tau = 1, extract.threads = 1;
    CellsOutput cells;
    std::string report;
    require(cellsAndSave(stat, 24, 24, frames, frame, extract, kBuiltinClassifier, scratch.dir, cells, report, err), err.c_str());
    require(cells.iscell.size() == 8 && cells.iscell[2] == 1. && std::isfinite(cells.iscell[3]), "found by both: a cell, with the classifier's probability");
    require(cells.iscell[4] == 1. && std::isnan(cells.iscell[5]), "found by Cellpose-SAM: a cell, its probability unknown");
    require(std::isfinite(cells.iscell[1]) && std::isfinite(cells.iscell[7]) && cells.iscell[0] == (cells.iscell[1] > .5 ? 1. : 0.), "the others as the classifier says");
    std::vector<RoiStat> read;
    require(readStatJson(scratch.dir / "stat.json", read, err) && read.size() == 4, err.c_str());
    require(read[0].detectedBy == "suite2p" && read[1].detectedBy == stat[1].detectedBy && read[2].detectedBy == detectorName && read[3].detectedBy.empty(), "who found a ROI is saved and read");
    require(bytesOf(scratch.dir / "stat.npy").find("detected_by") != std::string::npos, "and is in stat.npy");
    std::puts("  PASS  settings and presets (Hybrid kept as it is), names, bins, who found a ROI, the classifier");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if ((argc == 5 || argc == 6) && std::string(argv[1]) == "--run")
            run(fs::u8path(argv[2]), fs::u8path(argv[3]), fs::u8path(argv[4]), argc == 6 && std::string(argv[5]) == "--gpu");
        else if (argc == 6 && std::string(argv[1]) == "--image")
            image(fs::u8path(argv[2]), argv[3], std::atof(argv[4]), fs::u8path(argv[5]));
        else if ((argc == 3 || argc == 4) && std::string(argv[1]) == "--fetch")
            fetchOfficial(fs::u8path(argv[2]), argc == 4 ? std::strtoull(argv[3], nullptr, 10) : 0);
        else if (argc == 1) {
            arithmetic();
            store();
            archive();
            images();
            joining();
            detectors();
            settings();
        } else {
            throw std::runtime_error("expected no arguments, --run MODEL IMAGE.npy NEW_DIR [--gpu], --image BINS.npy mean|enhanced|max DIAMETER OUT.npy or --fetch NEW_DIR [BYTES]");
        }
        if (argc == 1) std::puts("Cellpose-SAM tests passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
