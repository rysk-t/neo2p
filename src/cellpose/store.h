// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
//
// Where the Cellpose-SAM weights come from. They are not part of neo2p: the official file (model.h: its name, the
// repository's revision, its size and SHA-256) is downloaded from Hugging Face the first time a Cellpose-SAM detector
// runs, and kept in the user's .neo2p folder. Only that request is made: nothing of the user's data is sent.
// A download that stops is continued the next time from the part that arrived; a file that is not byte for byte the
// official one is never used. A copy of the official file given by its path is used where it is, for a PC without
// the network.
#pragma once

#include "cellpose/model.h"

#include <functional>

namespace neo2p::cellpose {

// One file to get: the official model in the programs, a small made-up one in the tests.
struct Source {
    std::string name, url, sha256;
    std::uint64_t bytes = 0;
};
Source officialSource();

// Bytes of the file from `from` on, given to `sink` as they arrive (sink false: stop). `restarted` is set when the
// server sends the whole file although a later start was asked. False with err: no network, an HTTP error, canceled.
using Sink = std::function<bool(const unsigned char* data, size_t count)>;
using Transport = std::function<bool(const std::string& url, std::uint64_t from, bool& restarted, const Sink& sink,
                                     std::string& err)>;
// HTTPS by the system (WinHTTP on Windows, /usr/bin/curl on macOS).
Transport systemTransport(Cancel cancel);

// What `curl -i -L` writes, read as it comes: the heads of the answers (one for each redirection, then the last
// one's) are taken off and the bytes after them are the file's. macOS's transport uses it; here for the tests.
class Head {
    std::string held;
    int status_ = 0;
    bool done_ = false;

public:
    // The next bytes of the stream. body/bodyCount: the file's bytes among them (valid until the next call).
    // False: not an HTTP answer.
    bool take(const unsigned char* data, size_t count, const unsigned char*& body, size_t& bodyCount);
    bool done() const { return done_; }    // the last answer's head has been read
    int status() const { return status_; }  // its status (200, 206, 404, ...)
};

// <the user's .neo2p folder>/models/cellpose-sam, or the folder NEO2P_CELLPOSE_MODEL_DIR names.
std::filesystem::path cacheFolder();

enum class Found { Ready, Missing, Partial, Invalid };
struct Status {
    Found found = Found::Missing;
    std::filesystem::path file;   // where the model is, or will be
    std::uint64_t arrived = 0;    // bytes of an unfinished download
};
// What is in the folder, by size only (the SHA-256 is checked when the model is loaded or a download ends).
Status inspect(const Source& source, const std::filesystem::path& folder);

using Progress = std::function<void(std::uint64_t done, std::uint64_t total)>;
// The file brought into the folder: continued from its .part when there is one, checked by size and SHA-256, then
// given its name. A file that does not match is removed and the error says so. Returns the path in `file`.
bool fetch(const Source& source, const std::filesystem::path& folder, const Transport& transport,
           std::filesystem::path& file, std::string& err, const Progress& progress = {}, Cancel cancel = nullptr);

// What to tell a user whose download did not work: the address, the folder and the option for a local copy.
std::string manualInstructions(const Source& source, const std::filesystem::path& folder);

// The terms of what is about to be downloaded, in one line: told whenever a download starts (obtain), which is when
// the window asks its question (the same terms are in that question, README and NOTICE.md). Not a question: a
// command line or a script goes on.
std::string downloadTerms();

// The model for a run. given (UTF-8, may be empty): a local copy of the official file. Else the cached file; when it
// is not there and download is true, it is downloaded first (note, may be empty, is told what is going on: the
// download, then downloadTerms()). A local copy or the cached file is read without the terms, as the window does not ask.
// download false and no file: err says how to get it.
bool obtain(const std::string& given, bool download, std::shared_ptr<const Model>& model, std::string& err,
            const Progress& progress = {}, Cancel cancel = nullptr,
            const std::function<void(const std::string&)>& note = {});

}  // namespace neo2p::cellpose
