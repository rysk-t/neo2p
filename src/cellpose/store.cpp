// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "cellpose/store.h"
#include "error_log.h"
#include "run_path.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#if defined(_WIN32)
#include <windows.h>
#include <winhttp.h>
#endif

namespace neo2p::cellpose {
namespace fs = std::filesystem;
namespace {

std::string megabytes(std::uint64_t bytes) {
    char text[32];
    std::snprintf(text, sizeof text, "%.1f MB", double(bytes) / 1e6);
    return text;
}

fs::path partOf(const fs::path& file) { return fs::path(file).concat(".part"); }

std::uint64_t sizeOf(const fs::path& file) {
    std::error_code ec;
    const auto size = fs::file_size(ioPath(file), ec);
    return ec ? 0 : std::uint64_t(size);
}

bool present(const fs::path& file) {
    std::error_code ec;
    return fs::is_regular_file(ioPath(file), ec);
}

void discard(const fs::path& file) {
    std::error_code ec;
    fs::remove(ioPath(file), ec);
}

#if defined(_WIN32)
struct Internet {
    HINTERNET handle = nullptr;
    ~Internet() {
        if (handle) WinHttpCloseHandle(handle);
    }
    explicit operator bool() const { return handle != nullptr; }
};

std::wstring wide(const std::string& text) {
    if (text.empty()) return {};
    std::wstring out(size_t(MultiByteToWideChar(CP_UTF8, 0, text.data(), int(text.size()), nullptr, 0)), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.data(), int(text.size()), out.data(), int(out.size()));
    return out;
}

std::string reason(const char* step) {
    const DWORD code = GetLastError();
    const char* meaning = code == ERROR_WINHTTP_NAME_NOT_RESOLVED || code == ERROR_WINHTTP_CANNOT_CONNECT
                              ? "the server cannot be reached (is this PC on the network?)"
                          : code == ERROR_WINHTTP_TIMEOUT             ? "the connection timed out"
                          : code == ERROR_WINHTTP_CONNECTION_ERROR    ? "the connection was closed"
                          : code == ERROR_WINHTTP_SECURE_FAILURE      ? "the server's certificate was not accepted"
                                                                      : "the request failed";
    return std::string(meaning) + " (" + step + ", WinHTTP error " + std::to_string(code) + ")";
}

bool download(const std::string& url, std::uint64_t from, bool& restarted, const Sink& sink, std::string& err,
              Cancel cancel) {
    const std::wstring address = wide(url);
    URL_COMPONENTS parts{};
    parts.dwStructSize = sizeof parts;
    wchar_t host[256], path[2048];
    parts.lpszHostName = host, parts.dwHostNameLength = DWORD(std::size(host));
    parts.lpszUrlPath = path, parts.dwUrlPathLength = DWORD(std::size(path));
    if (!WinHttpCrackUrl(address.c_str(), 0, 0, &parts) || parts.nScheme != INTERNET_SCHEME_HTTPS)
        return err = "not an https address: " + url, false;
#ifndef WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY
#define WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY 4
#endif
    // The name of the program only: nothing about the PC, the user or the data goes with the request.
    Internet session{WinHttpOpen(L"neo2p", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME,
                                 WINHTTP_NO_PROXY_BYPASS, 0)};
    if (!session) return err = reason("open"), false;
    WinHttpSetTimeouts(session.handle, 30000, 30000, 30000, 60000);
    Internet connection{WinHttpConnect(session.handle, host, parts.nPort, 0)};
    if (!connection) return err = reason("connect"), false;
    Internet request{WinHttpOpenRequest(connection.handle, L"GET", path, nullptr, WINHTTP_NO_REFERER,
                                        WINHTTP_DEFAULT_ACCEPT_TYPES, WINHTTP_FLAG_SECURE)};
    if (!request) return err = reason("request"), false;
    if (from) {
        const std::wstring range = L"Range: bytes=" + std::to_wstring(from) + L"-";
        if (!WinHttpAddRequestHeaders(request.handle, range.c_str(), DWORD(-1), WINHTTP_ADDREQ_FLAG_ADD))
            return err = reason("range"), false;
    }
    if (stopped(cancel)) return err = "Canceled", false;
    if (!WinHttpSendRequest(request.handle, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0))
        return err = reason("send"), false;
    if (!WinHttpReceiveResponse(request.handle, nullptr)) return err = reason("response"), false;
    DWORD status = 0, size = sizeof status;
    if (!WinHttpQueryHeaders(request.handle, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                             WINHTTP_HEADER_NAME_BY_INDEX, &status, &size, WINHTTP_NO_HEADER_INDEX))
        return err = reason("status"), false;
    if (status == 200) restarted = from != 0;
    else if (status == 206 && from) {
        wchar_t range[128];
        DWORD length = sizeof range;
        if (!WinHttpQueryHeaders(request.handle, WINHTTP_QUERY_CONTENT_RANGE, WINHTTP_HEADER_NAME_BY_INDEX, range,
                                 &length, WINHTTP_NO_HEADER_INDEX) ||
            std::wstring(range).rfind(L"bytes " + std::to_wstring(from) + L"-", 0) != 0)
            return err = "the server answered with another part of the file than the one asked", false;
    } else
        return err = "the server answered HTTP " + std::to_string(status), false;
    std::vector<unsigned char> piece(size_t(256) << 10);
    for (;;) {
        if (stopped(cancel)) return err = "Canceled", false;
        DWORD got = 0;
        if (!WinHttpReadData(request.handle, piece.data(), DWORD(piece.size()), &got)) return err = reason("read"), false;
        if (!got) return true;
        if (!sink(piece.data(), got)) return err = "stopped", false;
    }
}
#else
std::string quoted(const std::string& text) {
    std::string out = "'";
    for (char c : text)
        if (c == '\'') out += "'\\''";
        else out += c;
    return out + "'";
}

bool download(const std::string& url, std::uint64_t from, bool& restarted, const Sink& sink, std::string& err,
              Cancel cancel) {
    // macOS's own curl. -q: no settings file; -i: the heads come with the bytes, so the status is known (Head);
    // -A: the name of the program only.
    std::string command = "/usr/bin/curl -q -sS -i -L --proto =https --proto-redir =https -A neo2p"
                          " --connect-timeout 30 --speed-limit 1 --speed-time 60";
    if (from) command += " -r " + std::to_string(from) + "-";
    command += " " + quoted(url) + " 2>/dev/null";
    FILE* pipe = popen(command.c_str(), "r");
    if (!pipe) return err = "cannot start /usr/bin/curl", false;
    Head head;
    std::vector<unsigned char> piece(size_t(256) << 10);
    bool ok = true, told = false;
    while (ok) {
        if (stopped(cancel)) {
            err = "Canceled", ok = false;
            break;
        }
        const size_t got = fread(piece.data(), 1, piece.size(), pipe);
        if (!got) break;
        const unsigned char* body = nullptr;
        size_t count = 0;
        if (!head.take(piece.data(), got, body, count)) {
            err = "the server's answer was not understood", ok = false;
            break;
        }
        if (!head.done()) continue;
        if (!told) {
            told = true;
            if (head.status() == 200) restarted = from != 0;
            else if (head.status() != 206) {
                err = "the server answered HTTP " + std::to_string(head.status()), ok = false;
                break;
            }
        }
        if (count && !sink(body, count)) err = "stopped", ok = false;
    }
    const int ended = pclose(pipe);
    if (!ok) return false;
    if (ended != 0 || !head.done()) {
        const int code = ended == -1 ? -1 : (ended >> 8) & 0xff;
        return err = (code == 6 || code == 7 ? "the server cannot be reached (is this Mac on the network?)"
                      : code == 28           ? "the connection timed out"
                                             : std::string("the request failed")) +
                     " (curl exit " + std::to_string(code) + ")", false;
    }
    return true;
}
#endif

}  // namespace

bool Head::take(const unsigned char* data, size_t count, const unsigned char*& body, size_t& bodyCount) {
    body = nullptr, bodyCount = 0;
    if (done_) return body = data, bodyCount = count, true;
    held.append(reinterpret_cast<const char*>(data), count);
    for (;;) {
        const size_t end = held.find("\r\n\r\n");
        if (end == std::string::npos) return held.size() <= (size_t(64) << 10);
        // "HTTP/1.1 206 Partial Content" or "HTTP/2 206"
        int code = 0;
        const size_t space = held.find(' ');
        if (held.compare(0, 5, "HTTP/") != 0 || space == std::string::npos || space + 4 > end) return false;
        for (size_t i = space + 1; i < space + 4; ++i) {
            if (held[i] < '0' || held[i] > '9') return false;
            code = code * 10 + (held[i] - '0');
        }
        held.erase(0, end + 4);
        // 1xx: more follows; 3xx with a Location: curl -L asks again and the next answer's head follows.
        if (code < 200 || (code >= 300 && code < 400 && code != 304)) continue;
        status_ = code, done_ = true;
        // The rest of what was held is the body's start: it stays in `held` while the caller uses it.
        body = reinterpret_cast<const unsigned char*>(held.data()), bodyCount = held.size();
        return true;
    }
}

Source officialSource() {
    return {modelName,
            std::string("https://huggingface.co/mouseland/cellpose-sam/resolve/") + modelRevision + "/" + modelName,
            modelSha256, modelBytes};
}

Transport systemTransport(Cancel cancel) {
    return [cancel](const std::string& url, std::uint64_t from, bool& restarted, const Sink& sink, std::string& err) {
        return download(url, from, restarted, sink, err, cancel);
    };
}

fs::path cacheFolder() {
#if defined(_WIN32)
    if (const wchar_t* given = _wgetenv(L"NEO2P_CELLPOSE_MODEL_DIR"); given && *given) return fs::path(given);
#else
    if (const char* given = std::getenv("NEO2P_CELLPOSE_MODEL_DIR"); given && *given) return fs::u8path(given);
#endif
    return errorlog::directory() / "models" / "cellpose-sam";
}

Status inspect(const Source& source, const fs::path& folder) {
    Status status;
    status.file = folder / fs::u8path(source.name);
    if (present(status.file)) {
        status.found = sizeOf(status.file) == source.bytes ? Found::Ready : Found::Invalid;
    } else if (const auto part = partOf(status.file); present(part)) {
        status.arrived = sizeOf(part);
        status.found = status.arrived <= source.bytes ? Found::Partial : Found::Invalid;
    }
    return status;
}

std::string manualInstructions(const Source& source, const fs::path& folder) {
    return "To get the file by hand, download " + source.url + " (" + std::to_string(source.bytes) + " bytes, SHA-256 " +
           source.sha256 + ") on a PC that has the network, then either put it in " + logicalPath(folder).u8string() +
           " under the name " + source.name +
           ", or give its path with --cellpose-model (neo2p-view: Detection > Cellpose-SAM > Model file).";
}

bool fetch(const Source& source, const fs::path& folder, const Transport& transport, fs::path& file, std::string& err,
           const Progress& progress, Cancel cancel) {
    const std::string what = "Downloading " + source.name + ": ";
    try {
        std::error_code ec;
        fs::create_directories(ioPath(folder), ec);
        if (ec) return err = what + "cannot make the folder " + logicalPath(folder).u8string(), false;
        file = folder / fs::u8path(source.name);
        const fs::path part = partOf(file);
        std::string digest;
        if (present(file)) {  // there already: use it when it is the right one, else get it again
            if (sizeOf(file) == source.bytes) {
                if (!sha256File(file, digest, err, cancel)) return err == "Canceled" ? false : (err = what + err, false);
                if (digest == source.sha256) return true;
            }
            discard(file);
            if (present(file)) return err = what + "cannot replace " + logicalPath(file).u8string(), false;
        }
        std::uint64_t arrived = present(part) ? sizeOf(part) : 0;
        if (arrived > source.bytes) discard(part), arrived = 0;
        if (const auto space = fs::space(ioPath(folder), ec); !ec && space.available < source.bytes - arrived + (16u << 20))
            return err = what + "not enough room in " + logicalPath(folder).u8string() + " (" +
                         megabytes(source.bytes - arrived) + " needed, " + megabytes(space.available) + " free)", false;
        const int attempts = 4;  // a connection that drops is taken up again from where it stopped
        for (int attempt = 0; arrived < source.bytes; ++attempt) {
            std::ofstream out(ioPath(part), std::ios::binary | (arrived ? std::ios::app : std::ios::trunc));
            if (!out) return err = what + "cannot write " + logicalPath(part).u8string(), false;
            bool restarted = false, again = false, tooMuch = false, written = true;
            std::uint64_t received = 0;
            if (progress) progress(arrived, source.bytes);
            const Sink sink = [&](const unsigned char* data, size_t count) {
                if (restarted && !again) {  // the server sends the file from its start
                    again = true;
                    out.close();
                    out.open(ioPath(part), std::ios::binary | std::ios::trunc);
                    arrived = 0;
                }
                if (arrived + count > source.bytes) return tooMuch = true, false;
                out.write(reinterpret_cast<const char*>(data), std::streamsize(count));
                if (!out) return written = false, false;
                arrived += count, received += count;
                if (progress) progress(arrived, source.bytes);
                return !stopped(cancel);
            };
            std::string problem;
            const bool ok = transport(source.url, arrived, restarted, sink, problem);
            out.close();
            if (!out) written = false;
            if (stopped(cancel) || problem == "Canceled") return err = "Canceled", false;  // the part stays for the next time
            if (!written) return err = what + "cannot write " + logicalPath(part).u8string() + " (is the disk full?)", false;
            if (tooMuch) {
                discard(part);
                return err = what + "the server sent more than the " + std::to_string(source.bytes) +
                             " bytes of the official file. Nothing was kept.", false;
            }
            if (arrived >= source.bytes) break;
            if (received && attempt + 1 < attempts) continue;
            return err = what + "stopped at " + megabytes(arrived) + " of " + megabytes(source.bytes) + ": " +
                         (ok || problem.empty() ? "the connection ended early" : problem) +
                         ". What arrived is kept: run again to continue. " + manualInstructions(source, folder), false;
        }
        if (!sha256File(part, digest, err, cancel)) return err == "Canceled" ? false : (err = what + err, false);
        if (digest != source.sha256) {
            discard(part);
            return err = what + "the file that arrived is not the official one (SHA-256 " + digest + "; " +
                         source.sha256 + " expected). It was removed: run again to download it once more. " +
                         manualInstructions(source, folder), false;
        }
        fs::rename(ioPath(part), ioPath(file), ec);
        if (ec) return err = what + "cannot name the file " + logicalPath(file).u8string(), false;
        return true;
    } catch (const std::exception& e) {
        return err = what + e.what(), false;
    }
}

std::string downloadTerms() {
    return std::string(name) + ": the model is published as BSD-3-Clause; the code of Segment Anything, which " + name +
           " is built on, is Apache-2.0; the authors of Cellpose state that all Cellpose models are trained on data "
           "licensed under CC-BY-NC. See NOTICE.md before a commercial use.";
}

bool obtain(const std::string& given, bool download, std::shared_ptr<const Model>& model, std::string& err,
            const Progress& progress, Cancel cancel, const std::function<void(const std::string&)>& note) {
    // One at a time, and one copy of the 1.1 GB of weights for the runs that overlap.
    static std::mutex mutex;
    static std::weak_ptr<const Model> held;
    std::lock_guard<std::mutex> lock(mutex);
    const auto tell = [&](const std::string& text) {
        if (note) note(text);
    };
    fs::path file;
    bool verified = false;
    if (!given.empty()) {
        file = fs::u8path(given);
        if (!present(file)) return err = std::string(name) + ": there is no model file " + given, false;
    } else {
        const Source source = officialSource();
        const fs::path folder = cacheFolder();
        Status status = inspect(source, folder);
        file = status.file;
        std::string digest;
        if (status.found == Found::Ready) {
            if (!sha256File(file, digest, err, cancel)) return err == "Canceled" ? false : (err = std::string(name) + ": " + err, false);
            if (digest == source.sha256) verified = true;
            else status.found = Found::Invalid;
        }
        if (!verified) {
            if (!download)
                return err = std::string(name) + ": " +
                             (status.found == Found::Invalid ? logicalPath(file).u8string() + " is not the official model file (damaged?)"
                              : status.found == Found::Partial ? "the download of the model file (" + megabytes(source.bytes) + ") is not finished"
                                                               : "the model file (" + megabytes(source.bytes) + ") is not on this PC yet") +
                             ". Allow the download and run again. " + manualInstructions(source, folder), false;
            tell(std::string(name) + ": downloading the model " + source.name + " (" + megabytes(source.bytes) + ") from " +
                 source.url + " to " + logicalPath(folder).u8string() +
                 (status.found == Found::Partial ? ", continuing at " + megabytes(status.arrived) : std::string()));
            tell(downloadTerms());
            if (!fetch(source, folder, systemTransport(cancel), file, err, progress, cancel))
                return err == "Canceled" ? false : (err = std::string(name) + ": " + err, false);
            verified = true;
        }
    }
    const std::string path = logicalPath(file).u8string();
    if (auto loaded = held.lock(); loaded && loaded->path == path) return model = loaded, true;
    tell(std::string(name) + ": reading the model " + path);
    auto loaded = std::make_shared<Model>();
    if (!load(file, *loaded, err, cancel, verified)) return false;
    held = loaded;
    model = loaded;
    return true;
}

}  // namespace neo2p::cellpose
