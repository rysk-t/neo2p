// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
//
// Cellpose-SAM (cellpose 4.2.1, https://github.com/MouseLand/cellpose, BSD-3-Clause; Copyright (c) 2025 Howard Hughes
// Medical Institute, authored by Carsen Stringer, Michael Rariden and Marius Pachitariu): the network of its vit.py
// (CPSAM: the image encoder of Segment Anything's ViT-L with 8 px patches, global attention in every block and a
// readout of two flows and the cell probability) run from the official weights file as it is distributed. neo2p holds
// no copy of the weights: store.h gets the one file whose SHA-256 is below.
#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace neo2p::cellpose {

inline constexpr char name[] = "Cellpose-SAM";
// The one model. https://huggingface.co/mouseland/cellpose-sam, the file cpsam_v2 at this revision of the repository.
inline constexpr char modelName[] = "cpsam_v2";
inline constexpr char modelRevision[] = "7c61431b5fbb078f3296754bd15d9f51b320f837";
inline constexpr char modelSha256[] = "0f1cc3f7ecdd8a037a57c6c48d9d8921391be4cbce3fa9f13c3e3a2e1253c667";
inline constexpr std::uint64_t modelBytes = 1233586851ull;

// Fixed by the method: 256 px tiles of 8 px patches, so 32 x 32 tokens, and three output planes (flow Y, flow X, cell
// probability). The widths below are the official model's; a Model carries its own, so the tests run a small one.
inline constexpr int tile = 256, patch = 8, grid = tile / patch, tokens = grid * grid;
inline constexpr int outputs = 3, readout = outputs * patch * patch, relative = 2 * grid - 1;
inline constexpr int officialWidth = 1024, officialHeads = 16, officialDepth = 24, officialNeck = 256;

using Cancel = const std::atomic<bool>*;
inline bool stopped(Cancel cancel) { return cancel && cancel->load(std::memory_order_relaxed); }

// y = x W^T + b of torch.nn.Linear, the weights kept as [in][out] (transposed) for the product.
struct Linear {
    int in = 0, out = 0;
    std::vector<float> weight, bias;  // no bias: empty
};

struct Block {
    std::vector<float> norm1Weight, norm1Bias, norm2Weight, norm2Bias;
    Linear qkv, proj, lin1, lin2;
    // The relative position tables as the network uses them at 32 x 32 tokens: [relative][width / heads], resampled
    // from the file's rows (27 or 127 in the official model) as segment_anything's get_rel_pos does.
    std::vector<float> relativeH, relativeW;
};

struct Model {
    int width = 0, heads = 0, neck = 0;
    Linear embed;                 // the first input channel's 8 x 8 kernel: 64 -> width
    std::vector<float> position;  // tokens x width
    std::vector<Block> blocks;
    Linear neck1;                 // 1 x 1, width -> neck
    std::vector<float> neckNorm1Weight, neckNorm1Bias;
    Linear neck2;                 // 3 x 3 as [ky][kx][in] -> neck
    std::vector<float> neckNorm2Weight, neckNorm2Bias;
    Linear out;                   // neck -> readout
    std::string path, sha256;
    std::uint64_t bytes() const;  // of the weights held
};

// A tensor of a torch.save archive (float32 only).
struct Tensor {
    std::string key;
    std::vector<std::int64_t> shape;
    std::vector<float> values;
};

// A torch.save archive (an uncompressed ZIP of one pickle and the tensors' bytes) read as data: only the few
// constructors of a state dict of float tensors are accepted and nothing is executed. `wanted` (may be null) says
// which tensors to read; the others are returned with their shape and no values.
bool readArchive(const std::filesystem::path& file, std::vector<Tensor>& tensors, std::string& err,
                 Cancel cancel = nullptr, bool (*wanted)(const std::string& key) = nullptr);
// The same form written, for the tests (protocol 2, entries stored, as torch.save writes them).
bool writeArchive(const std::filesystem::path& file, const std::vector<Tensor>& tensors, std::string& err);

// A model from the tensors of a CPSAM state dict. The tensors' values are moved out.
bool build(std::vector<Tensor>& tensors, Model& model, std::string& err);

// The official file: its size and SHA-256 have to be modelBytes and modelSha256 (`verified`: store.h has just checked
// them), and its widths the official ones.
bool load(const std::filesystem::path& file, Model& model, std::string& err, Cancel cancel = nullptr,
          bool verified = false);

// SHA-256 of a file as lower-case hex, read in pieces. False: cannot read, or canceled.
bool sha256File(const std::filesystem::path& file, std::string& hex, std::string& err, Cancel cancel = nullptr);

}  // namespace neo2p::cellpose
