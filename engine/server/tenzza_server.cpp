// SPDX-License-Identifier: Apache-2.0
// The JSON serialization and Unicode decoding changes are licensed under LicenseRef-MITNAR-1.0.
// Zero-GIL, multi-threaded POSIX HTTP/1.1 server hosting one shared DuckDB
// DatabaseInstance and a reusable Connection pool for concurrent GPU queries.

#include "duckdb.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/common/types/uhugeint.hpp"
#include "duckdb/main/client_context.hpp"

#include <arpa/inet.h>
#include <dlfcn.h>
#include <fcntl.h>
#if defined(__linux__)
#include <link.h>
#endif
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tenzza_server {
namespace fs = std::filesystem;

constexpr size_t kMaxHeaderBytes = 64 * 1024;
constexpr size_t kMaxBodyBytes = 64 * 1024 * 1024;
constexpr uint64_t kViewCatalogSizeThreshold = 10ULL * 1024ULL * 1024ULL;
constexpr int kMinCpuThreads = 1;
inline int HostMaxCpuThreads() {
    const unsigned hw = std::thread::hardware_concurrency();
    return static_cast<int>(hw > 0u ? hw : 1u);
}
constexpr int kMinWorkers = 16, kMaxWorkers = 128;

int g_wakeup_pipe[2] = {-1, -1};
std::atomic<bool> g_stop_requested{false};

void SignalHandler(int) {
    g_stop_requested.store(true, std::memory_order_release);
    if (g_wakeup_pipe[1] >= 0) { const char b = 1; const ssize_t n = ::write(g_wakeup_pipe[1], &b, 1); (void)n; }
}

std::string GetEnvFirst(std::initializer_list<const char *> names, const std::string &fallback = "") {
    for (const char *n : names) {
        if (const char *v = std::getenv(n); v && *v) return std::string(v);
    }
    return fallback;
}

std::string Trim(std::string_view sv) {
    size_t s = 0, e = sv.size();
    while (s < e && std::isspace(static_cast<unsigned char>(sv[s]))) ++s;
    while (e > s && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
    return std::string(sv.substr(s, e - s));
}

std::string AsciiCase(std::string_view sv, bool upper) {
    std::string out(sv.size(), '\0');
    for (size_t i = 0; i < sv.size(); ++i) {
        const auto ch = static_cast<unsigned char>(sv[i]);
        out[i] = static_cast<char>(upper ? std::toupper(ch) : std::tolower(ch));
    }
    return out;
}
std::string ToLowerAscii(std::string_view sv) { return AsciiCase(sv, false); }
std::string ToUpperAscii(std::string_view sv) { return AsciiCase(sv, true); }

bool ParseBoolFlag(const std::string &raw, bool def) {
    const std::string l = ToLowerAscii(Trim(raw));
    if (l == "1" || l == "true" || l == "yes" || l == "on") return true;
    if (l == "0" || l == "false" || l == "no" || l == "off") return false;
    return def;
}

int ParseIntBounded(const std::string &raw, int fb, int lo, int hi) {
    const std::string t = Trim(raw);
    if (t.empty()) return fb;
    int v = fb;
    const auto r = std::from_chars(t.data(), t.data() + t.size(), v);
    return (r.ec == std::errc{} && r.ptr == t.data() + t.size()) ? std::clamp(v, lo, hi) : fb;
}

std::string ComputeDefaultMemoryLimit() {
    const std::string ov = ToUpperAscii(Trim(GetEnvFirst({"BENCH_TENZZA_MEMORY_LIMIT", "TENZZA_SERVER_MEMORY_LIMIT"})));
    if (ov.size() >= 3) {
        const std::string_view u = std::string_view(ov).substr(ov.size() - 2);
        const std::string_view d = std::string_view(ov).substr(0, ov.size() - 2);
        if ((u == "KB" || u == "MB" || u == "GB" || u == "TB") && !d.empty() && d[0] >= '1' && d[0] <= '9' &&
            std::all_of(d.begin(), d.end(), [](char c) { return c >= '0' && c <= '9'; })) {
            return ov;
        }
    }
    uint64_t bytes = 0;
    const long ps = ::sysconf(_SC_PAGESIZE), pp = ::sysconf(_SC_PHYS_PAGES);
    if (ps > 0 && pp > 0) {
        bytes = static_cast<uint64_t>(ps) * static_cast<uint64_t>(pp);
    } else {
        std::ifstream f("/proc/meminfo");
        for (std::string line; std::getline(f, line);) {
            if (line.rfind("MemTotal:", 0) == 0) {
                std::istringstream iss(line.substr(9));
                uint64_t kb = 0;
                if (iss >> kb) bytes = kb * 1024ULL;
                break;
            }
        }
    }
    const uint64_t gb = bytes > 0 ? std::max<uint64_t>(6ULL, (bytes * 3ULL / 4ULL) >> 30) : 6ULL;
    return std::to_string(gb) + "GB";
}

std::string DetectRuntimeMode() {
    bool found = false;
#if defined(__linux__)
    ::dl_iterate_phdr(
        [](struct dl_phdr_info *info, size_t, void *data) -> int {
            if (info && info->dlpi_name && std::strstr(info->dlpi_name, "libtenzza_engine") != nullptr) {
                *static_cast<bool *>(data) = true;
                return 1;
            }
            return 0;
        },
        &found);
#endif
    return found ? "NATIVE_ONLY" : "CPU_ONLY";
}

bool HasGpuDeviceNode() {
    // Fast zero-driver device-node check (~0.003 ms, avoids dlopen + CUDA/ROCm HSA init on startup).
    for (const char *dev : {"/dev/kfd", "/dev/nvidiactl", "/dev/nvidia0", "/dev/dxg"}) {
        if (::access(dev, F_OK) == 0) return true;
    }
    return false;
}

bool DetectGpuAvailable() {
    for (const char *name : {"libcuda.so.1", "libcuda.so"}) {
        if (void *h = ::dlopen(name, RTLD_LAZY | RTLD_LOCAL)) {
            auto init_fn = reinterpret_cast<int (*)(unsigned int)>(::dlsym(h, "cuInit"));
            auto cnt_fn = reinterpret_cast<int (*)(int *)>(::dlsym(h, "cuDeviceGetCount"));
            int cnt = 0;
            const bool ok = init_fn && cnt_fn && init_fn(0) == 0 && cnt_fn(&cnt) == 0 && cnt > 0;
            ::dlclose(h);
            return ok;
        }
    }
    for (const char *name : {"libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"}) {
        if (void *h = ::dlopen(name, RTLD_LAZY | RTLD_LOCAL)) {
            auto cnt_fn = reinterpret_cast<int (*)(int *)>(::dlsym(h, "hipGetDeviceCount"));
            int cnt = 0;
            const bool ok = cnt_fn && cnt_fn(&cnt) == 0 && cnt > 0;
            ::dlclose(h);
            return ok;
        }
    }
    return false;
}

fs::path ExeDir() {
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    return n > 0 ? fs::path(std::string(buf, static_cast<size_t>(n))).parent_path() : fs::current_path();
}

fs::path CanonFile(const fs::path &p) {
    std::error_code ec;
    if (!fs::is_regular_file(p, ec)) return {};
    fs::path c = fs::canonical(p, ec);
    return ec ? p : c;
}

const char *EngineLibraryFilename() {
#if defined(__APPLE__)
    return "libtenzza_engine.dylib";
#else
    return "libtenzza_engine.so";
#endif
}

fs::path FindFastGpuLibrary() {
    auto try_cand = [](const fs::path &p) -> fs::path { return CanonFile(p); };
    const char *lib_name = EngineLibraryFilename();
    if (const std::string ov = Trim(GetEnvFirst({"TENZZA_ENGINE_LIBRARY"})); !ov.empty()) {
        if (fs::path f = try_cand(fs::path(ov)); !f.empty()) return f;
    }
    if (const std::string root = Trim(GetEnvFirst({"TENZZA_PROJECT_ROOT"})); !root.empty()) {
        if (fs::path f = try_cand(fs::path(root) / "engine/build" / lib_name); !f.empty()) return f;
    }
    if (const std::string ext = Trim(GetEnvFirst({"TENZZA_EXTENSION_PATH"})); !ext.empty()) {
        std::error_code ec;
        fs::path d = fs::weakly_canonical(fs::path(ext), ec).parent_path();
        for (const fs::path &c : {d / lib_name,
                                  d / "../../../../../engine/build" / lib_name,
                                  d / "../../../engine/build" / lib_name}) {
            if (fs::path f = try_cand(c); !f.empty()) return f;
        }
    }
    const fs::path ed = ExeDir();
    for (const fs::path &c : {ed / "../../build" / lib_name,
                              ed / "../../../engine/build" / lib_name}) {
        if (fs::path f = try_cand(c); !f.empty()) return f;
    }
    if (fs::path f = try_cand(fs::current_path() / "engine/build" / lib_name); !f.empty()) return f;
    return {};
}

void ConfigureFastGpuEnvOnly() {
    // Enable lazy HIP module loading before any GPU library is ever dlopen'd
    // (respects explicit user override via overwrite=0).
    ::setenv("HIP_MODULE_LAZY_LOADING", "1", 0);
    const char *eng_ov = std::getenv("TENZZA_ENGINE_LIBRARY");
    if (eng_ov && eng_ov[0]) {
        return;
    }
    const fs::path lib = FindFastGpuLibrary();
    if (!lib.empty()) {
        ::setenv("TENZZA_ENGINE_LIBRARY", lib.c_str(), 0);
    }
}

void *WarmFastGpuRuntime(const std::string &device) {
    ConfigureFastGpuEnvOnly();
    const fs::path lib = FindFastGpuLibrary();
    int dev_idx = -1;
    if (device.rfind("cuda:", 0) == 0) {
        dev_idx = ParseIntBounded(device.substr(5), -1, 0, 128);
    } else if (device.rfind("gpu:", 0) == 0) {
        dev_idx = ParseIntBounded(device.substr(4), -1, 0, 128);
    } else if ((device == "auto" || device == "gpu") && DetectGpuAvailable()) {
        dev_idx = 0;
    }
    if (dev_idx < 0 || lib.empty()) return nullptr;
    void *h = ::dlopen(lib.c_str(), RTLD_LAZY | RTLD_LOCAL);
    if (!h) return nullptr;
    if (auto probe = reinterpret_cast<int32_t (*)(int32_t, char *, size_t)>(::dlsym(h, "tenzza_device_available"))) {
        char err[256] = {}; (void)probe(dev_idx, err, sizeof(err));
    }
    if (auto store = reinterpret_cast<const void *(*)(void)>(::dlsym(h, "tenzza_storage_column_store_api"))) (void)store();
    if (auto warmup = reinterpret_cast<int32_t (*)(void)>(::dlsym(h, "tenzza_warmup_runtime"))) (void)warmup();
    return h;
}

fs::path FindExtensionPath() {
    if (const std::string cfg = Trim(GetEnvFirst({"TENZZA_EXTENSION_PATH"})); !cfg.empty()) {
        return CanonFile(fs::path(cfg));
    }
    const fs::path rel("extension/build/release/extension/tenzza/tenzza.duckdb_extension");
    if (const std::string root = Trim(GetEnvFirst({"TENZZA_PROJECT_ROOT"})); !root.empty()) {
        if (fs::path f = CanonFile(fs::path(root) / rel); !f.empty()) return f;
    }
    if (fs::path f = CanonFile(ExeDir() / "../../.." / rel); !f.empty()) return f;
    if (fs::path f = CanonFile(fs::current_path() / rel); !f.empty()) return f;
    return {};
}

std::string SqlQuote(std::string_view sv) {
    std::string out; out.reserve(sv.size() + 4);
    for (char c : sv) { if (c == '\'') out.push_back('\''); out.push_back(c); }
    return out;
}

uint64_t FileSizeOrZero(const std::string &path) {
    if (path.empty() || path == ":memory:") return 0;
    std::error_code ec;
    const auto sz = fs::file_size(fs::path(path), ec);
    return ec ? 0ULL : static_cast<uint64_t>(sz);
}

bool IsNonEmptyRegularFile(const std::string &path) {
    if (path.empty() || path == ":memory:") return false;
    std::error_code ec;
    const fs::path p(path);
    if (!fs::is_regular_file(p, ec) || ec) return false;
    const auto sz = fs::file_size(p, ec);
    return !ec && sz > 0;
}

// ---------------------------------------------------------------------------
// TSV / JSON cell formatting & minimal JSON {"sql": "..."} extractor
// ---------------------------------------------------------------------------

size_t ValidUtf8Len(std::string_view sv, size_t i) {
    const unsigned char c0 = static_cast<unsigned char>(sv[i]);
    size_t n = ((c0 & 0xE0) == 0xC0 && c0 >= 0xC2) ? 2 : ((c0 & 0xF0) == 0xE0) ? 3
             : ((c0 & 0xF8) == 0xF0 && c0 <= 0xF4) ? 4 : 0;
    if (n == 0 || i + n > sv.size()) return 0;
    for (size_t k = 1; k < n; ++k) if ((static_cast<unsigned char>(sv[i + k]) & 0xC0) != 0x80) return 0;
    return n;
}

void AppendTsvText(std::string &out, std::string_view sv, bool sanitize_utf8) {
    for (size_t i = 0; i < sv.size();) {
        const unsigned char c = static_cast<unsigned char>(sv[i]);
        if (c == '\\') { out.append("\\\\"); ++i; }
        else if (c == '\t') { out.append("\\t"); ++i; }
        else if (c == '\n') { out.append("\\n"); ++i; }
        else if (c == '\r') { out.append("\\r"); ++i; }
        else if (!sanitize_utf8 || c < 0x80) { out.push_back(static_cast<char>(c)); ++i; }
        else if (const size_t n = ValidUtf8Len(sv, i); n > 0) { out.append(sv.data() + i, n); i += n; }
        else { out.append("\xEF\xBF\xBD", 3); ++i; }
    }
}

void AppendJsonString(std::string &out, std::string_view sv) {
    static constexpr char kHex[] = "0123456789abcdef";
    out.push_back('"');
    for (size_t i = 0; i < sv.size();) {
        const unsigned char c = static_cast<unsigned char>(sv[i]);
        if (c == '"') { out.append("\\\""); ++i; }
        else if (c == '\\') { out.append("\\\\"); ++i; }
        else if (c == '\b') { out.append("\\b"); ++i; }
        else if (c == '\f') { out.append("\\f"); ++i; }
        else if (c == '\n') { out.append("\\n"); ++i; }
        else if (c == '\r') { out.append("\\r"); ++i; }
        else if (c == '\t') { out.append("\\t"); ++i; }
        else if (c < 0x20) { out.append("\\u00"); out.push_back(kHex[c >> 4]); out.push_back(kHex[c & 15]); ++i; }
        else if (c < 0x80) { out.push_back(static_cast<char>(c)); ++i; }
        else if (const size_t n = ValidUtf8Len(sv, i); n > 0) { out.append(sv.data() + i, n); i += n; }
        else { out.append("\xEF\xBF\xBD", 3); ++i; }
    }
    out.push_back('"');
}

template <typename IntT>
void AppendInteger(std::string &out, IntT val) {
    char buf[64];
    const auto r = std::to_chars(buf, buf + sizeof(buf), val);
    out.append(buf, static_cast<size_t>(r.ptr - buf));
}

template <typename FloatT>
void AppendFloat(std::string &out, FloatT val, bool for_json) {
    if (std::isnan(val)) { out.append(for_json ? "\"NaN\"" : "NaN"); return; }
    if (std::isinf(val)) { out.append(val > 0 ? (for_json ? "\"inf\"" : "inf") : (for_json ? "\"-inf\"" : "-inf")); return; }
    char buf[64];
    const auto r = std::to_chars(buf, buf + sizeof(buf), val);
    const std::string_view sv(buf, static_cast<size_t>(r.ptr - buf));
    out.append(sv);
    if (sv.find_first_of(".eE") == std::string_view::npos) out.append(".0");
}

std::string FormatDecimalCell(const duckdb::Vector &vec, const duckdb::LogicalType &type, duckdb::idx_t row) {
    const uint8_t w = duckdb::DecimalType::GetWidth(type), s = duckdb::DecimalType::GetScale(type);
    switch (type.InternalType()) {
    case duckdb::PhysicalType::INT16:  return duckdb::Decimal::ToString(duckdb::FlatVector::GetData<int16_t>(vec)[row], w, s);
    case duckdb::PhysicalType::INT32:  return duckdb::Decimal::ToString(duckdb::FlatVector::GetData<int32_t>(vec)[row], w, s);
    case duckdb::PhysicalType::INT64:  return duckdb::Decimal::ToString(duckdb::FlatVector::GetData<int64_t>(vec)[row], w, s);
    case duckdb::PhysicalType::INT128: return duckdb::Decimal::ToString(duckdb::FlatVector::GetData<duckdb::hugeint_t>(vec)[row], w, s);
    default: return vec.GetValue(row).ToString();
    }
}

void FormatCell(std::string &out, const duckdb::Vector &vec, const duckdb::LogicalType &type,
                duckdb::idx_t row, bool for_json) {
    auto emit_s = [&](std::string_view sv, bool san) { if (for_json) AppendJsonString(out, sv); else AppendTsvText(out, sv, san); };
    if (!duckdb::FlatVector::Validity(vec).RowIsValid(row)) { out.append(for_json ? "null" : "NULL"); return; }
    switch (type.id()) {
    case duckdb::LogicalTypeId::SQLNULL:   out.append(for_json ? "null" : "NULL"); return;
    case duckdb::LogicalTypeId::BOOLEAN:   out.append(duckdb::FlatVector::GetData<bool>(vec)[row] ? "true" : "false"); return;
    case duckdb::LogicalTypeId::TINYINT:   AppendInteger(out, duckdb::FlatVector::GetData<int8_t>(vec)[row]); return;
    case duckdb::LogicalTypeId::SMALLINT:  AppendInteger(out, duckdb::FlatVector::GetData<int16_t>(vec)[row]); return;
    case duckdb::LogicalTypeId::INTEGER:   AppendInteger(out, duckdb::FlatVector::GetData<int32_t>(vec)[row]); return;
    case duckdb::LogicalTypeId::BIGINT:    AppendInteger(out, duckdb::FlatVector::GetData<int64_t>(vec)[row]); return;
    case duckdb::LogicalTypeId::UTINYINT:  AppendInteger(out, duckdb::FlatVector::GetData<uint8_t>(vec)[row]); return;
    case duckdb::LogicalTypeId::USMALLINT: AppendInteger(out, duckdb::FlatVector::GetData<uint16_t>(vec)[row]); return;
    case duckdb::LogicalTypeId::UINTEGER:  AppendInteger(out, duckdb::FlatVector::GetData<uint32_t>(vec)[row]); return;
    case duckdb::LogicalTypeId::UBIGINT:   AppendInteger(out, duckdb::FlatVector::GetData<uint64_t>(vec)[row]); return;
    case duckdb::LogicalTypeId::HUGEINT:   out.append(duckdb::Hugeint::ToString(duckdb::FlatVector::GetData<duckdb::hugeint_t>(vec)[row])); return;
    case duckdb::LogicalTypeId::UHUGEINT:  out.append(duckdb::Uhugeint::ToString(duckdb::FlatVector::GetData<duckdb::uhugeint_t>(vec)[row])); return;
    case duckdb::LogicalTypeId::FLOAT:     AppendFloat(out, duckdb::FlatVector::GetData<float>(vec)[row], for_json); return;
    case duckdb::LogicalTypeId::DOUBLE:    AppendFloat(out, duckdb::FlatVector::GetData<double>(vec)[row], for_json); return;
    case duckdb::LogicalTypeId::DECIMAL: {
        const std::string dec = FormatDecimalCell(vec, type, row);
        if (for_json) AppendJsonString(out, dec); else out.append(dec);
        return;
    }
    case duckdb::LogicalTypeId::DATE:      emit_s(duckdb::Date::ToString(duckdb::FlatVector::GetData<duckdb::date_t>(vec)[row]), false); return;
    case duckdb::LogicalTypeId::TIMESTAMP: emit_s(duckdb::Timestamp::ToString(duckdb::FlatVector::GetData<duckdb::timestamp_t>(vec)[row]), false); return;
    case duckdb::LogicalTypeId::TIMESTAMP_SEC: {
        const auto v = duckdb::FlatVector::GetData<duckdb::timestamp_sec_t>(vec)[row];
        emit_s(duckdb::Timestamp::ToString(duckdb::Timestamp::FromEpochSecondsPossiblyInfinite(v.value)), false); return;
    }
    case duckdb::LogicalTypeId::TIMESTAMP_MS: {
        const auto v = duckdb::FlatVector::GetData<duckdb::timestamp_ms_t>(vec)[row];
        emit_s(duckdb::Timestamp::ToString(duckdb::Timestamp::FromEpochMsPossiblyInfinite(v.value)), false); return;
    }
    case duckdb::LogicalTypeId::VARCHAR:
    case duckdb::LogicalTypeId::CHAR: {
        const auto &s = duckdb::FlatVector::GetData<duckdb::string_t>(vec)[row];
        emit_s(std::string_view(s.GetData(), s.GetSize()), false); return;
    }
    case duckdb::LogicalTypeId::BLOB: {
        const auto &s = duckdb::FlatVector::GetData<duckdb::string_t>(vec)[row];
        emit_s(std::string_view(s.GetData(), s.GetSize()), true); return;
    }
    default: emit_s(vec.GetValue(row).ToString(), false); return;
    }
}

bool ParseHex4(std::string_view s, size_t pos, uint32_t &out) {
    if (pos + 4 > s.size()) return false;
    uint32_t v = 0;
    for (size_t i = 0; i < 4; ++i) {
        const char c = s[pos + i]; v <<= 4;
        if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(10 + c - 'a');
        else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(10 + c - 'A');
        else return false;
    }
    out = v; return true;
}

bool ParseJsonString(std::string_view s, size_t &pos, std::string &out) {
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos; out.clear();
    while (pos < s.size()) {
        const char c = s[pos++];
        if (c == '"') return true;
        if (c != '\\') { out.push_back(c); continue; }
        if (pos >= s.size()) return false;
        const char e = s[pos++];
        if (e == '"' || e == '\\' || e == '/') out.push_back(e);
        else if (e == 'b') out.push_back('\b');
        else if (e == 'f') out.push_back('\f');
        else if (e == 'n') out.push_back('\n');
        else if (e == 'r') out.push_back('\r');
        else if (e == 't') out.push_back('\t');
        else if (e == 'u') {
            uint32_t cp = 0;
            if (!ParseHex4(s, pos, cp)) return false;
            pos += 4;
            // JSON escapes carry UTF-16 code units. Supplementary code points
            // require a high/low pair, never two independent UTF-8 sequences.
            if (cp >= 0xD800 && cp <= 0xDBFF) {
                uint32_t low = 0;
                if (s.substr(pos, 2) != "\\u" || !ParseHex4(s, pos + 2, low) ||
                    low < 0xDC00 || low > 0xDFFF) return false;
                pos += 6;
                cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
            } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                return false;
            }
            if (cp <= 0x7F) {
                out.push_back(static_cast<char>(cp));
                continue;
            }
            if (cp <= 0x7FF) {
                out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            } else {
                if (cp <= 0xFFFF) {
                    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                } else {
                    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
                }
                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            }
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else return false;
    }
    return false;
}

bool SkipJsonVal(std::string_view s, size_t &p) {
    while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
    if (p >= s.size()) return false;
    if (s[p] == '"') { std::string t; return ParseJsonString(s, p, t); }
    if (s[p] == '{' || s[p] == '[') {
        const char o = s[p++], cl = (o == '{') ? '}' : ']';
        while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
        if (p < s.size() && s[p] == cl) { ++p; return true; }
        while (p < s.size()) {
            while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
            if (o == '{') {
                std::string k; if (!ParseJsonString(s, p, k)) return false;
                while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
                if (p >= s.size() || s[p++] != ':') return false;
            }
            if (!SkipJsonVal(s, p)) return false;
            while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
            if (p >= s.size()) return false;
            if (s[p] == cl) { ++p; return true; }
            if (s[p++] != ',') return false;
        }
        return false;
    }
    const size_t st = p;
    while (p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']' && !std::isspace(static_cast<unsigned char>(s[p]))) ++p;
    return p > st;
}

bool ExtractSqlFromJson(std::string_view body, std::string &sql, std::string &err) {
    size_t p = 0;
    auto ws = [&]() { while (p < body.size() && std::isspace(static_cast<unsigned char>(body[p]))) ++p; };
    ws();
    if (p >= body.size() || body[p++] != '{') { err = "JSON body must be an object"; return false; }
    ws();
    if (p < body.size() && body[p] == '}') { err = "JSON body missing 'sql' field"; return false; }
    bool found = false;
    while (p < body.size()) {
        ws();
        std::string key;
        if (!ParseJsonString(body, p, key)) { err = "malformed JSON key"; return false; }
        ws();
        if (p >= body.size() || body[p++] != ':') { err = "expected ':' in JSON"; return false; }
        ws();
        if (key == "sql") {
            if (!ParseJsonString(body, p, sql)) { err = "'sql' must be a JSON string"; return false; }
            found = true;
        } else if (!SkipJsonVal(body, p)) { err = "malformed JSON value"; return false; }
        ws();
        if (p >= body.size()) { err = "unterminated JSON object"; return false; }
        if (body[p] == '}') { ++p; break; }
        if (body[p++] != ',') { err = "expected ',' or '}' in JSON"; return false; }
    }
    if (!found) { err = "JSON body missing 'sql' field"; return false; }
    return true;
}

// ---------------------------------------------------------------------------
// Shared DuckDB DatabaseInstance + Thread-Safe Reusable Connection Pool
// ---------------------------------------------------------------------------

struct ServerConfig {
    std::string host = "127.0.0.1", db_path = "database.duckdb", parquet_path, storage_mode;
    std::string mode = "auto", device, memory_limit, temp_dir;
    int port = 8000, threads = 8, workers = 16, query_timeout_ms = 0;
    bool zero_ingest_parquet = false, explicit_device = false, explicit_temp_dir = false, require_native = false;
    bool read_only = true, trace_status = false;
};

struct QueryResult {
    bool ok = false;
    int http_status = 200;
    double elapsed_sec = 0.0;
    std::string tsv_output, json_columns, json_rows, status_json, runtime_mode, error_message;
};

class DatabasePool {
public:
    explicit DatabasePool(ServerConfig cfg) : cfg_(std::move(cfg)) {
        if (cfg_.mode != "duckdb" && cfg_.device != "cpu") {
            if (ParseBoolFlag(GetEnvFirst({"BENCH_TENZZA_EAGER_WARMUP", "TENZZA_EAGER_GPU_WARMUP"}), false)) {
                fast_gpu_handle_ = WarmFastGpuRuntime(cfg_.device);
            } else {
                // Keep startup fast and strictly on-demand: only locate sibling library env path;
                // GPU runtime initializes lazily on the first query that actually uses the GPU.
                ConfigureFastGpuEnvOnly();
            }
        }
    }
    ~DatabasePool() { Close(); }
    DatabasePool(const DatabasePool &) = delete;
    DatabasePool &operator=(const DatabasePool &) = delete;

    void EnsureReadyForHealth() {
        if (db_open_.load(std::memory_order_acquire)) return;
        if (!IsNonEmptyRegularFile(cfg_.db_path)) return;
        EnsureOpen();
    }

    double Load() {
        const auto t0 = std::chrono::steady_clock::now();
        auto conn = AcquireConnection();
        try {
            auto res = conn->Query("SELECT 1");
            if (!res || res->HasError()) throw std::runtime_error(res ? res->GetError() : "null result");
            while (auto ch = res->Fetch()) { (void)ch; }
        } catch (...) { ReleaseConnection(std::move(conn), false); throw; }
        ReleaseConnection(std::move(conn), true);
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    QueryResult ExecuteQuery(const std::string &sql, bool include_json, bool include_trace,
                             int timeout_ms = 0) {
        QueryResult out;
        std::unique_ptr<duckdb::Connection> conn;
        try { conn = AcquireConnection(); }
        catch (const std::exception &ex) { out.http_status = 500; out.error_message = ex.what(); return out; }

        const int effective_timeout_ms = (timeout_ms > 0) ? timeout_ms : cfg_.query_timeout_ms;
        std::atomic<bool> timed_out{false};
        struct ScopedWatchdog {
            std::mutex mu;
            std::condition_variable cv;
            bool done = false;
            std::thread worker;
            void Start(duckdb::Connection *raw_conn, int ms, std::atomic<bool> &flag) {
                if (ms <= 0) return;
                worker = std::thread([this, raw_conn, ms, &flag]() {
                    std::unique_lock<std::mutex> lk(mu);
                    if (!cv.wait_for(lk, std::chrono::milliseconds(ms), [this]() { return done; })) {
                        flag.store(true, std::memory_order_release);
                        raw_conn->Interrupt();
                    }
                });
            }
            void Stop() {
                if (worker.joinable()) {
                    { std::lock_guard<std::mutex> lk(mu); done = true; }
                    cv.notify_one();
                    worker.join();
                }
            }
            ~ScopedWatchdog() { Stop(); }
        } watchdog;
        watchdog.Start(conn.get(), effective_timeout_ms, timed_out);
        auto stop_watchdog = [&]() { watchdog.Stop(); };

        bool healthy = true;
        try {
            const auto t0 = std::chrono::steady_clock::now();
            auto res = conn->Query(sql);
            if (!res || res->HasError()) {
                stop_watchdog();
                healthy = false;
                const auto et = res ? res->GetErrorType() : duckdb::ExceptionType::INTERNAL;
                if (timed_out.load(std::memory_order_acquire) || et == duckdb::ExceptionType::INTERRUPT) {
                    out.http_status = 408;
                    out.error_message = timed_out.load(std::memory_order_acquire)
                        ? ("query timed out after " + std::to_string(effective_timeout_ms) + "ms")
                        : (res ? res->GetError() : "query interrupted");
                } else {
                    out.http_status = (et == duckdb::ExceptionType::PARSER || et == duckdb::ExceptionType::SYNTAX) ? 400 : 500;
                    out.error_message = res ? res->GetError() : "query returned null result";
                }
                ReleaseConnection(std::move(conn), false);
                return out;
            }
            const size_t ncols = res->types.size();
            if (include_json) {
                out.json_columns.push_back('[');
                for (size_t c = 0; c < ncols; ++c) { if (c) out.json_columns.push_back(','); AppendJsonString(out.json_columns, res->names[c]); }
                out.json_columns.push_back(']');
                out.json_rows.push_back('[');
            }
            bool first_row = true;
            while (auto chunk = res->Fetch()) {
                const duckdb::idx_t cnt = chunk->size();
                if (cnt == 0) continue;
                chunk->Flatten();
                for (duckdb::idx_t r = 0; r < cnt; ++r) {
                    if (!first_row) { out.tsv_output.push_back('\n'); if (include_json) out.json_rows.push_back(','); }
                    first_row = false;
                    if (include_json) out.json_rows.push_back('[');
                    for (size_t c = 0; c < ncols; ++c) {
                        if (c) { out.tsv_output.push_back('\t'); if (include_json) out.json_rows.push_back(','); }
                        FormatCell(out.tsv_output, chunk->data[c], res->types[c], r, false);
                        if (include_json) FormatCell(out.json_rows, chunk->data[c], res->types[c], r, true);
                    }
                    if (include_json) out.json_rows.push_back(']');
                }
            }
            stop_watchdog();
            if (timed_out.load(std::memory_order_acquire)) {
                healthy = false;
                out.ok = false;
                out.http_status = 408;
                out.error_message = "query timed out after " + std::to_string(effective_timeout_ms) + "ms";
                ReleaseConnection(std::move(conn), false);
                return out;
            }
            if (include_json) out.json_rows.push_back(']');
            out.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            out.ok = true;
            out.http_status = 200;
            if (include_trace) {
                out.runtime_mode = DetectRuntimeMode();
                out.status_json = QueryHookStatusJson(*conn);
            }
        } catch (const std::exception &ex) {
            stop_watchdog();
            healthy = false; out.ok = false;
            if (timed_out.load(std::memory_order_acquire)) {
                out.http_status = 408;
                out.error_message = "query timed out after " + std::to_string(effective_timeout_ms) + "ms";
            } else {
                out.http_status = 500; out.error_message = ex.what();
            }
        } catch (...) {
            stop_watchdog();
            healthy = false; out.ok = false; out.http_status = 500; out.error_message = "unknown internal error";
        }
        ReleaseConnection(std::move(conn), healthy);
        return out;
    }

    static uint64_t CompanionTzdbSizeBytes(const std::string &db_path) {
        if (db_path.empty() || db_path == ":memory:") return 0;
        std::error_code ec;
        const fs::path dbp(db_path);
        const fs::path parent = dbp.has_parent_path() ? dbp.parent_path() : fs::path(".");
        if (!fs::is_directory(parent, ec)) return 0;
        const std::string stem = dbp.stem().string();
        std::vector<fs::path> candidates;
        candidates.push_back(parent / (stem + ".tzdb"));
        candidates.push_back(fs::path(db_path + ".tzdb"));
        const std::string prefix = stem + ".";
        for (fs::directory_iterator it(parent, ec); !ec && it != fs::directory_iterator();
             it.increment(ec)) {
            const std::string fname = it->path().filename().string();
            if (fname.size() > prefix.size() + 5 &&
                fname.compare(0, prefix.size(), prefix) == 0 &&
                fname.compare(fname.size() - 5, 5, ".tzdb") == 0) {
                candidates.push_back(it->path());
            }
        }
        std::set<std::pair<uint64_t, uint64_t>> seen;
        uint64_t total = 0;
        for (const fs::path &cand : candidates) {
            struct stat st {};
            if (::stat(cand.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
            const std::pair<uint64_t, uint64_t> key(static_cast<uint64_t>(st.st_dev),
                                                    static_cast<uint64_t>(st.st_ino));
            if (seen.insert(key).second) {
                total += static_cast<uint64_t>(st.st_size);
            }
        }
        return total;
    }

    uint64_t DataSizeBytes() {
        const uint64_t db_b = FileSizeOrZero(cfg_.db_path), pq_b = FileSizeOrZero(cfg_.parquet_path);
        const uint64_t tzdb_b = CompanionTzdbSizeBytes(cfg_.db_path);
        if (tzdb_b > 0) return db_b + tzdb_b;
        if (((ToLowerAscii(cfg_.storage_mode) == "parquet") || cfg_.zero_ingest_parquet) && pq_b > 0) return db_b + pq_b;
        if (pq_b > 0 && db_b > 0 && db_b < kViewCatalogSizeThreshold && IsViewCatalog()) return db_b + pq_b;
        return db_b;
    }

    std::string StatusJson() const {
        std::string out = "{\"server\":\"cpp\",\"db_path\":";
        AppendJsonString(out, cfg_.db_path);
        out.append(",\"db_open\":").append(db_open_.load(std::memory_order_acquire) ? "true" : "false");
        out.append(",\"device\":");
        { std::lock_guard<std::mutex> lk(meta_mu_); AppendJsonString(out, active_device_.empty() ? cfg_.device : active_device_); }
        out.append(",\"mode\":"); AppendJsonString(out, cfg_.mode);
        out.append(",\"require_native\":").append(cfg_.require_native ? "true" : "false");
        out.append(",\"read_only\":").append(cfg_.read_only ? "true" : "false");
        out.append(",\"threads\":"); AppendInteger(out, cfg_.threads);
        out.append(",\"memory_limit\":"); AppendJsonString(out, cfg_.memory_limit);
        out.append(",\"runtime_mode\":"); AppendJsonString(out, DetectRuntimeMode());
        out.append(",\"active_connections\":"); AppendInteger(out, active_conns_.load(std::memory_order_relaxed));
        out.push_back('}');
        return out;
    }

    bool TraceStatusEnabled() const { return cfg_.trace_status; }

    void Close() {
        std::lock_guard<std::mutex> lk(init_mu_);
        closed_.store(true, std::memory_order_release);
        { std::lock_guard<std::mutex> plk(pool_mu_); idle_conns_.clear(); }
        db_.reset();
        db_is_view_catalog_checked_.store(false, std::memory_order_release);
        db_open_.store(false, std::memory_order_release);
    }

private:
    static bool HasLocalDuckDbSuffix(const std::string &path) {
        if (path.empty() || path == ":memory:" || path.find(':') != std::string::npos) return false;
        const std::string low = ToLowerAscii(path);
        return (low.size() > 3 && low.compare(low.size() - 3, 3, ".db") == 0) ||
               (low.size() > 7 && low.compare(low.size() - 7, 7, ".duckdb") == 0);
    }

    // Configure Tenzza extension options directly through DuckDB's C++ DBConfig /
    // ClientConfig API (invoking each option's registered validator & hook opt-in
    // callback) without parsing or executing 4 separate SQL SET statements.
    // Returns false if tenzza options are not registered on this DatabaseInstance.
    static bool ConfigureSessionDirect(duckdb::Connection &conn, const std::string &mode,
                                       const std::string &device, bool req_native) {
        auto &ctx = *conn.context;
        auto &db_cfg = duckdb::DBConfig::GetConfig(ctx);
        {
            duckdb::lock_guard<duckdb::mutex> lk(db_cfg.config_lock);
            if (db_cfg.extension_parameters.find("tenzza_execution_mode") == db_cfg.extension_parameters.end()) {
                return false;
            }
        }
        auto apply = [&](const char *name, duckdb::Value val) {
            duckdb::LogicalType target_type;
            duckdb::set_option_callback_t set_fn = nullptr;
            {
                duckdb::lock_guard<duckdb::mutex> lk(db_cfg.config_lock);
                auto it = db_cfg.extension_parameters.find(name);
                if (it == db_cfg.extension_parameters.end()) {
                    throw std::runtime_error(std::string("missing extension option: ") + name);
                }
                target_type = it->second.type;
                set_fn = it->second.set_function;
            }
            duckdb::Value target = val.DefaultCastAs(target_type);
            if (set_fn) {
                set_fn(ctx, duckdb::SetScope::SESSION, target);
            }
            ctx.config.set_variables[name] = std::move(target);
        };
        apply("tenzza_execution_mode", duckdb::Value(mode));
        apply("tenzza_device", duckdb::Value(device));
        apply("tenzza_required", duckdb::Value::BOOLEAN(req_native));
        apply("tenzza_expression_fusion", duckdb::Value("auto"));
        return true;
    }

    static std::string QueryHookStatusJson(duckdb::Connection &conn) {
        auto res = conn.Query("SELECT * FROM tenzza_status()");
        if (!res || res->HasError()) return "{}";
        auto ch = res->Fetch();
        if (!ch || ch->size() == 0) return "{}";
        ch->Flatten();
        std::string out = "{";
        for (size_t c = 0; c < res->types.size(); ++c) {
            if (c) out.push_back(',');
            AppendJsonString(out, res->names[c]); out.push_back(':');
            FormatCell(out, ch->data[c], res->types[c], 0, true);
        }
        out.push_back('}');
        return out;
    }

    static bool DetectViewCatalog(duckdb::Connection &conn) {
        auto res = conn.Query(
            "SELECT (SELECT COUNT(*) FROM duckdb_tables() WHERE NOT internal), "
            "(SELECT COUNT(*) FROM duckdb_views() WHERE NOT internal)");
        if (!res || res->HasError()) return false;
        auto ch = res->Fetch();
        if (!ch || ch->size() == 0) return false;
        ch->Flatten();
        return ch->data[0].GetValue(0).GetValue<int64_t>() == 0 && ch->data[1].GetValue(0).GetValue<int64_t>() > 0;
    }

    bool IsViewCatalog() {
        if (db_is_view_catalog_checked_.load(std::memory_order_acquire)) {
            return db_is_view_catalog_.load(std::memory_order_acquire);
        }
        if (cfg_.db_path == ":memory:") {
            db_is_view_catalog_.store(false, std::memory_order_release);
            db_is_view_catalog_checked_.store(true, std::memory_order_release);
            return false;
        }
        try {
            auto conn = AcquireConnection();
            bool is_view = false;
            try { is_view = DetectViewCatalog(*conn); }
            catch (...) { ReleaseConnection(std::move(conn), false); return false; }
            ReleaseConnection(std::move(conn), true);
            db_is_view_catalog_.store(is_view, std::memory_order_release);
            db_is_view_catalog_checked_.store(true, std::memory_order_release);
            return is_view;
        } catch (...) {
            return false;
        }
    }

    void OpenWithDevice(const std::string &chosen_device) {
        duckdb::DBConfig db_cfg;
        db_cfg.options.allow_unsigned_extensions = true;
        db_cfg.options.autoinstall_known_extensions = false;
        db_cfg.options.autoload_known_extensions = false;
        if (cfg_.db_path != ":memory:") {
            db_cfg.options.access_mode = cfg_.read_only ? duckdb::AccessMode::READ_ONLY : duckdb::AccessMode::READ_WRITE;
            if (cfg_.read_only) {
                db_cfg.options.checkpoint_on_shutdown = false;
            }
            if (HasLocalDuckDbSuffix(cfg_.db_path)) {
                db_cfg.options.database_type = "duckdb";
            }
        }
        db_cfg.options.maximum_threads = static_cast<duckdb::idx_t>(cfg_.threads);
        db_cfg.options.maximum_memory = duckdb::DBConfig::ParseMemoryLimit(cfg_.memory_limit);
        if (!cfg_.temp_dir.empty()) {
            if (cfg_.explicit_temp_dir) {
                std::error_code ec;
                fs::create_directories(fs::path(cfg_.temp_dir), ec);
            }
            db_cfg.options.temporary_directory = cfg_.temp_dir;
            db_cfg.options.use_temporary_directory = true;
        }
        const char *open_path = (cfg_.db_path == ":memory:") ? nullptr : cfg_.db_path.c_str();
        auto db = std::make_unique<duckdb::DuckDB>(open_path, &db_cfg);
        auto primary = std::make_unique<duckdb::Connection>(*db);
        // Fast path: libduckdb.so statically links tenzza; configure session
        // options directly without SQL parsing or scanning for an external .duckdb_extension.
        bool loaded_ext = ConfigureSessionDirect(*primary, cfg_.mode, chosen_device, cfg_.require_native);
        if (!loaded_ext) {
            const fs::path ext_path = FindExtensionPath();
            if (!ext_path.empty()) {
                auto r = primary->Query("LOAD '" + SqlQuote(ext_path.string()) + "'");
                if (!r || r->HasError()) throw std::runtime_error("failed loading extension: " + (r ? r->GetError() : "null"));
                if (!ConfigureSessionDirect(*primary, cfg_.mode, chosen_device, cfg_.require_native)) {
                    throw std::runtime_error("tenzza extension options unavailable after LOAD");
                }
                loaded_ext = true;
            } else if (cfg_.mode != "duckdb") {
                throw std::runtime_error("tenzza.duckdb_extension not found");
            }
        }
        if (loaded_ext) {
            auto &live_cfg = duckdb::DBConfig::GetConfig(*primary->context);
            live_cfg.SetOption("tenzza_execution_mode", duckdb::Value(cfg_.mode));
            live_cfg.SetOption("tenzza_device", duckdb::Value(chosen_device));
            live_cfg.SetOption("tenzza_required", duckdb::Value::BOOLEAN(cfg_.require_native));
            live_cfg.SetOption("tenzza_expression_fusion", duckdb::Value("auto"));
        }
        if (loaded_ext && cfg_.mode != "duckdb" && chosen_device != "cpu" &&
            ParseBoolFlag(GetEnvFirst({"BENCH_TENZZA_EAGER_WARMUP", "TENZZA_EAGER_GPU_WARMUP"}), false)) {
            try {
                auto warm = primary->Query("SELECT tenzza_warmup()");
                if (warm && !warm->HasError()) {
                    while (auto ch = warm->Fetch()) { (void)ch; }
                }
            } catch (...) {
                // Best-effort GPU runtime pre-warm when explicitly requested via env.
            }
        }
        extension_loaded_ = loaded_ext;
        { std::lock_guard<std::mutex> mlk(meta_mu_); active_device_ = chosen_device; }
        db_ = std::move(db);
        { std::lock_guard<std::mutex> plk(pool_mu_); idle_conns_.push_back(std::move(primary)); }
        db_is_view_catalog_checked_.store(false, std::memory_order_release);
        db_open_.store(true, std::memory_order_release);
    }

    void EnsureOpen() {
        if (db_open_.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(init_mu_);
        if (db_open_.load(std::memory_order_acquire)) return;
        if (closed_.load(std::memory_order_acquire)) throw std::runtime_error("server is shutting down");
        if (cfg_.db_path != ":memory:" && cfg_.read_only) {
            std::error_code ec;
            if (!fs::is_regular_file(fs::path(cfg_.db_path), ec)) throw std::runtime_error("database not found: " + cfg_.db_path);
        }
        try { OpenWithDevice(cfg_.device); }
        catch (...) {
            if (cfg_.explicit_device || cfg_.device == "cpu") throw;
            OpenWithDevice("cpu");
        }
    }

    std::unique_ptr<duckdb::Connection> AcquireConnection() {
        EnsureOpen();
        {
            std::lock_guard<std::mutex> plk(pool_mu_);
            if (!idle_conns_.empty()) {
                auto conn = std::move(idle_conns_.back()); idle_conns_.pop_back();
                active_conns_.fetch_add(1, std::memory_order_relaxed);
                return conn;
            }
        }
        std::lock_guard<std::mutex> clk(conn_create_mu_);
        if (closed_.load(std::memory_order_acquire) || !db_) throw std::runtime_error("server is shutting down");
        auto conn = std::make_unique<duckdb::Connection>(*db_);
        if (extension_loaded_) {
            std::string dev;
            { std::lock_guard<std::mutex> mlk(meta_mu_); dev = active_device_; }
            if (!ConfigureSessionDirect(*conn, cfg_.mode, dev, cfg_.require_native)) {
                throw std::runtime_error("failed session options: extension options unavailable");
            }
        }
        active_conns_.fetch_add(1, std::memory_order_relaxed);
        return conn;
    }

    void ReleaseConnection(std::unique_ptr<duckdb::Connection> conn, bool healthy) {
        active_conns_.fetch_sub(1, std::memory_order_relaxed);
        if (!conn || !healthy || closed_.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> plk(pool_mu_);
        if (static_cast<int>(idle_conns_.size()) < cfg_.workers) idle_conns_.push_back(std::move(conn));
    }

    ServerConfig cfg_;
    void *fast_gpu_handle_ = nullptr;
    mutable std::mutex meta_mu_;
    std::string active_device_;
    bool extension_loaded_ = false;
    std::atomic<bool> db_open_{false}, db_is_view_catalog_{false}, db_is_view_catalog_checked_{false}, closed_{false};
    std::atomic<int> active_conns_{0};
    std::mutex init_mu_, conn_create_mu_, pool_mu_;
    std::unique_ptr<duckdb::DuckDB> db_;
    std::vector<std::unique_ptr<duckdb::Connection>> idle_conns_;
};

// ---------------------------------------------------------------------------
// Minimal POSIX Socket HTTP/1.1 Server
// ---------------------------------------------------------------------------

struct HttpRequest {
    std::string method, path, query_string, http_version, body;
    std::unordered_map<std::string, std::string> headers;
    bool keep_alive = false;
};

bool SendAll(int fd, const char *data, size_t len) {
    for (size_t sent = 0; sent < len;) {
        #ifdef MSG_NOSIGNAL
        const int send_flags = MSG_NOSIGNAL;
#else
        const int send_flags = 0;
#endif
        const ssize_t n = ::send(fd, data + sent, len - sent, send_flags);
        if (n < 0) { if (errno == EINTR) continue; return false; }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

void SendHttp(int fd, int code, const char *status, const char *ct, std::string_view body,
              std::string_view extra = "", bool keep_alive = false) {
    constexpr size_t kInlineBodyLimit = 16384;
    std::string hdr;
    hdr.reserve(160 + extra.size() + (body.size() <= kInlineBodyLimit ? body.size() : 0));
    hdr.append("HTTP/1.1 ");
    AppendInteger(hdr, code);
    hdr.append(" ").append(status).append("\r\nContent-Type: ").append(ct).append("\r\nContent-Length: ");
    AppendInteger(hdr, body.size());
    if (!extra.empty()) hdr.append(extra);
    hdr.append(keep_alive ? "\r\nConnection: keep-alive\r\n\r\n" : "\r\nConnection: close\r\n\r\n");
    if (body.size() <= kInlineBodyLimit) {
        if (!body.empty()) hdr.append(body);
        (void)SendAll(fd, hdr.data(), hdr.size());
        return;
    }
    if (SendAll(fd, hdr.data(), hdr.size()) && !body.empty()) (void)SendAll(fd, body.data(), body.size());
}

void SendJsonErr(int fd, int code, const char *status, std::string_view msg, bool keep_alive = false) {
    std::string body = "{\"error\":"; AppendJsonString(body, msg); body.push_back('}');
    SendHttp(fd, code, status, "application/json; charset=utf-8", body, "", keep_alive);
}

std::string QueryParam(std::string_view qs, std::string_view key) {
    for (size_t pos = 0; pos < qs.size();) {
        size_t amp = qs.find('&', pos);
        if (amp == std::string_view::npos) amp = qs.size();
        const std::string_view pair = qs.substr(pos, amp - pos);
        if (const size_t eq = pair.find('='); eq != std::string_view::npos && pair.substr(0, eq) == key) {
            return std::string(pair.substr(eq + 1));
        }
        pos = amp + 1;
    }
    return {};
}

bool RecvAppend(int fd, std::string &buf) {
    char tmp[8192];
    while (true) {
        const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0) { if (errno == EINTR) continue; return false; }
        if (n == 0) return false;
        buf.append(tmp, static_cast<size_t>(n));
        return true;
    }
}

bool ReadChunked(int fd, std::string &buf, size_t pos, std::string &out) {
    out.clear();
    while (true) {
        size_t crlf = buf.find("\r\n", pos);
        while (crlf == std::string::npos) {
            if (buf.size() - pos > 1024 || !RecvAppend(fd, buf)) return false;
            crlf = buf.find("\r\n", pos);
        }
        std::string sz = buf.substr(pos, crlf - pos);
        if (const size_t sc = sz.find(';'); sc != std::string::npos) sz.resize(sc);
        sz = Trim(sz);
        size_t len = 0;
        const auto r = std::from_chars(sz.data(), sz.data() + sz.size(), len, 16);
        if (r.ec != std::errc{} || r.ptr != sz.data() + sz.size()) return false;
        pos = crlf + 2;
        if (len == 0) return true;
        if (out.size() + len > kMaxBodyBytes) return false;
        while (buf.size() - pos < len + 2) if (!RecvAppend(fd, buf)) return false;
        out.append(buf, pos, len);
        pos += len + 2;
    }
}

enum class ReadReqStatus { kOk, kEof, kError };

ReadReqStatus ReadHttpReq(int fd, HttpRequest &req, int &ec, std::string &emsg) {
    std::string buf; buf.reserve(4096);
    size_t hend = std::string::npos;
    while ((hend = buf.find("\r\n\r\n")) == std::string::npos) {
        if (buf.size() > kMaxHeaderBytes) { ec = 431; emsg = "HTTP headers too large"; return ReadReqStatus::kError; }
        if (!RecvAppend(fd, buf)) {
            if (buf.empty()) return ReadReqStatus::kEof;
            ec = 400; emsg = "incomplete HTTP request"; return ReadReqStatus::kError;
        }
    }
    const size_t bstart = hend + 4;
    const std::string_view hblk(buf.data(), hend);
    const size_t c0 = hblk.find("\r\n");
    const std::string_view rl = (c0 == std::string_view::npos) ? hblk : hblk.substr(0, c0);
    const size_t sp1 = rl.find(' '), sp2 = (sp1 == std::string_view::npos) ? std::string_view::npos : rl.find(' ', sp1 + 1);
    if (sp1 == std::string_view::npos || sp2 == std::string_view::npos) { ec = 400; emsg = "malformed request line"; return ReadReqStatus::kError; }
    req.method = std::string(rl.substr(0, sp1));
    req.http_version = std::string(rl.substr(sp2 + 1));
    const std::string_view tgt = rl.substr(sp1 + 1, sp2 - sp1 - 1);
    if (const size_t qm = tgt.find('?'); qm == std::string_view::npos) req.path = std::string(tgt);
    else { req.path = std::string(tgt.substr(0, qm)); req.query_string = std::string(tgt.substr(qm + 1)); }

    for (size_t pos = (c0 == std::string_view::npos) ? hblk.size() : c0 + 2; pos < hblk.size();) {
        size_t nxt = hblk.find("\r\n", pos);
        if (nxt == std::string_view::npos) nxt = hblk.size();
        const std::string_view line = hblk.substr(pos, nxt - pos);
        if (const size_t col = line.find(':'); col != std::string_view::npos) {
            req.headers[ToLowerAscii(Trim(line.substr(0, col)))] = Trim(line.substr(col + 1));
        }
        pos = nxt + 2;
    }
    const bool is_http11 = (req.http_version.find("1.1") != std::string::npos);
    if (auto it = req.headers.find("connection"); it != req.headers.end()) {
        const std::string conn_hdr = ToLowerAscii(it->second);
        req.keep_alive = (conn_hdr.find("close") == std::string::npos) &&
                         (is_http11 || conn_hdr.find("keep-alive") != std::string::npos);
    } else {
        req.keep_alive = is_http11;
    }
    if (auto it = req.headers.find("expect"); it != req.headers.end() && ToLowerAscii(it->second).find("100-continue") != std::string::npos) {
        constexpr char kCont[] = "HTTP/1.1 100 Continue\r\n\r\n"; (void)SendAll(fd, kCont, sizeof(kCont) - 1);
    }
    if (auto it = req.headers.find("transfer-encoding"); it != req.headers.end() && ToLowerAscii(it->second).find("chunked") != std::string::npos) {
        if (!ReadChunked(fd, buf, bstart, req.body)) { ec = 400; emsg = "malformed chunked body"; return ReadReqStatus::kError; }
        return ReadReqStatus::kOk;
    }
    if (auto it = req.headers.find("content-length"); it != req.headers.end()) {
        size_t cl = 0;
        const auto r = std::from_chars(it->second.data(), it->second.data() + it->second.size(), cl);
        if (r.ec != std::errc{} || r.ptr != it->second.data() + it->second.size()) { ec = 400; emsg = "invalid Content-Length"; return ReadReqStatus::kError; }
        if (cl > kMaxBodyBytes) { ec = 413; emsg = "request body exceeds limit"; return ReadReqStatus::kError; }
        req.body.reserve(cl);
        if (buf.size() > bstart) req.body.append(buf, bstart, std::min(cl, buf.size() - bstart));
        while (req.body.size() < cl) {
            char tmp[8192];
            const ssize_t n = ::recv(fd, tmp, std::min(sizeof(tmp), cl - req.body.size()), 0);
            if (n < 0) { if (errno == EINTR) continue; ec = 400; emsg = "recv error"; return ReadReqStatus::kError; }
            if (n == 0) { ec = 400; emsg = "unexpected EOF reading body"; return ReadReqStatus::kError; }
            req.body.append(tmp, static_cast<size_t>(n));
        }
    }
    return ReadReqStatus::kOk;
}

std::string FormatElapsed(double sec) {
    char buf[64]; std::snprintf(buf, sizeof(buf), "%.6f", sec); return std::string(buf);
}

class HttpServer {
public:
    HttpServer(ServerConfig cfg, DatabasePool &pool) : cfg_(std::move(cfg)), pool_(pool) {}
    ~HttpServer() { Stop(); }

    int Run() {
        listen_fd_ = Listen(cfg_.host, cfg_.port);
        if (listen_fd_ < 0) return 1;
        max_workers_ = std::clamp(cfg_.workers, kMinWorkers, kMaxWorkers);
        workers_.reserve(static_cast<size_t>(max_workers_));
        // Start with a single ready worker thread so /health is served immediately;
        // additional workers scale up on demand up to max_workers_ under concurrency.
        workers_.emplace_back(&HttpServer::WorkerLoop, this);
        struct pollfd fds[2] = {{listen_fd_, POLLIN, 0}, {g_wakeup_pipe[0], POLLIN, 0}};
        while (!g_stop_requested.load(std::memory_order_acquire)) {
            const int rc = ::poll(fds, 2, 250);
            if (rc < 0) { if (errno == EINTR) continue; break; }
            if (rc == 0) continue;
            if ((fds[1].revents & POLLIN) != 0) break;
            if ((fds[0].revents & POLLIN) != 0) AcceptPending();
        }
        Stop();
        return 0;
    }

    void Stop() {
        if (listen_fd_ >= 0) { ::close(listen_fd_); listen_fd_ = -1; }
        { std::lock_guard<std::mutex> lk(queue_mu_); stopping_ = true; }
        queue_cv_.notify_all();
        for (auto &t : workers_) if (t.joinable()) t.join();
        workers_.clear();
        while (!client_queue_.empty()) { ::close(client_queue_.front()); client_queue_.pop_front(); }
    }

private:
    static int BindAndListen(int family, const struct sockaddr *addr, socklen_t addrlen) {
        #if defined(SOCK_NONBLOCK) && defined(SOCK_CLOEXEC)
        const int fd = ::socket(family, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
#else
        const int fd = ::socket(family, SOCK_STREAM, 0);
        if (fd >= 0) {
            const int fl = ::fcntl(fd, F_GETFL, 0);
            if (fl >= 0) (void)::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
            (void)::fcntl(fd, F_SETFD, FD_CLOEXEC);
#ifdef SO_NOSIGPIPE
            int nosig = 1;
            (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif
        }
#endif
        if (fd < 0) return -1;
        int one = 1;
        (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (::bind(fd, addr, addrlen) == 0 && ::listen(fd, 128) == 0) {
            return fd;
        }
        ::close(fd);
        return -1;
    }

    static int Listen(const std::string &host, int port) {
        if (port < 1 || port > 65535) return -1;
        // Fast path for numeric IPv4/IPv6 addresses (e.g. 127.0.0.1, 0.0.0.0, ::1):
        // avoids getaddrinfo() NSS/resolver config reads on cold page cache.
        if (!host.empty()) {
            struct sockaddr_in sin {};
            sin.sin_family = AF_INET;
            sin.sin_port = htons(static_cast<uint16_t>(port));
            if (::inet_pton(AF_INET, host.c_str(), &sin.sin_addr) == 1) {
                return BindAndListen(AF_INET, reinterpret_cast<const struct sockaddr *>(&sin), sizeof(sin));
            }
            struct sockaddr_in6 sin6 {};
            sin6.sin6_family = AF_INET6;
            sin6.sin6_port = htons(static_cast<uint16_t>(port));
            if (::inet_pton(AF_INET6, host.c_str(), &sin6.sin6_addr) == 1) {
                return BindAndListen(AF_INET6, reinterpret_cast<const struct sockaddr *>(&sin6), sizeof(sin6));
            }
        }
        struct addrinfo hints {}; hints.ai_family = AF_UNSPEC; hints.ai_socktype = SOCK_STREAM; hints.ai_flags = AI_PASSIVE;
        struct addrinfo *res = nullptr;
        if (::getaddrinfo(host.empty() ? nullptr : host.c_str(), std::to_string(port).c_str(), &hints, &res) != 0 || !res) return -1;
        int fd = -1;
        for (auto *rp = res; rp; rp = rp->ai_next) {
            fd = BindAndListen(rp->ai_family, rp->ai_addr, rp->ai_addrlen);
            if (fd >= 0) break;
        }
        ::freeaddrinfo(res);
        return fd;
    }

    void AcceptPending() {
        while (true) {
            struct sockaddr_storage addr {}; socklen_t len = sizeof(addr);
            const int cfd = ::accept(listen_fd_, reinterpret_cast<struct sockaddr *>(&addr), &len);
            if (cfd < 0) { if (errno == EINTR) continue; break; }
            int one = 1; (void)::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            struct timeval tv {30, 0}; (void)::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            bool spawn_worker = false;
            {
                std::lock_guard<std::mutex> lk(queue_mu_);
                client_queue_.push_back(cfd);
                if (!stopping_ && idle_workers_ < client_queue_.size() &&
                    static_cast<int>(workers_.size()) < max_workers_) {
                    spawn_worker = true;
                }
            }
            if (spawn_worker) {
                workers_.emplace_back(&HttpServer::WorkerLoop, this);
            }
            queue_cv_.notify_one();
        }
    }

    void WorkerLoop() {
        while (true) {
            int cfd = -1;
            {
                std::unique_lock<std::mutex> lk(queue_mu_);
                ++idle_workers_;
                queue_cv_.wait(lk, [this] { return stopping_ || !client_queue_.empty(); });
                --idle_workers_;
                if (stopping_ && client_queue_.empty()) return;
                cfd = client_queue_.front(); client_queue_.pop_front();
            }
            HandleClient(cfd);
            ::close(cfd);
        }
    }

    void HandleClient(int fd) {
        for (int req_num = 0; !g_stop_requested.load(std::memory_order_acquire); ++req_num) {
            if (req_num > 0) {
                // Idle keep-alive timeout (5s) checked in 250ms slices so SIGTERM stops promptly.
                bool ready = false;
                for (int slice = 0; slice < 20 && !g_stop_requested.load(std::memory_order_acquire); ++slice) {
                    struct pollfd pfd {fd, POLLIN, 0};
                    const int rc = ::poll(&pfd, 1, 250);
                    if (rc < 0) { if (errno == EINTR) continue; return; }
                    if (rc > 0) {
                        if ((pfd.revents & (POLLERR | POLLNVAL)) != 0) return;
                        ready = true;
                        break;
                    }
                }
                if (!ready) return;
            }
            HttpRequest req; int ec = 400; std::string emsg;
            const ReadReqStatus st = ReadHttpReq(fd, req, ec, emsg);
            if (st == ReadReqStatus::kEof) return;
            if (st == ReadReqStatus::kError) {
                SendJsonErr(fd, ec, ec == 431 ? "Request Header Fields Too Large" : ec == 413 ? "Payload Too Large" : "Bad Request", emsg, false);
                return;
            }
            const bool ka = req.keep_alive && !g_stop_requested.load(std::memory_order_acquire);
            if (req.method == "GET") {
                if (req.path == "/health") {
                    try {
                        pool_.EnsureReadyForHealth();
                        std::string b = "{\"status\":\"ok\",\"server\":\"cpp\",\"runtime_mode\":";
                        AppendJsonString(b, DetectRuntimeMode()); b.push_back('}');
                        SendHttp(fd, 200, "OK", "application/json; charset=utf-8", b, "", ka);
                    } catch (const std::exception &ex) {
                        SendJsonErr(fd, 503, "Service Unavailable", std::string("health check failed: ") + ex.what(), ka);
                    } catch (...) {
                        SendJsonErr(fd, 503, "Service Unavailable", "health check failed: unknown error", ka);
                    }
                } else if (req.path == "/data-size") {
                    std::string b = "{\"bytes\":"; AppendInteger(b, pool_.DataSizeBytes()); b.push_back('}');
                    SendHttp(fd, 200, "OK", "application/json; charset=utf-8", b, "", ka);
                } else if (req.path == "/status") {
                    SendHttp(fd, 200, "OK", "application/json; charset=utf-8", pool_.StatusJson(), "", ka);
                } else SendJsonErr(fd, 404, "Not Found", "unknown endpoint: " + req.path, ka);
            } else if (req.method == "POST") {
                if (req.path == "/load") {
                    try {
                        SendHttp(fd, 200, "OK", "application/json; charset=utf-8",
                                 "{\"status\":\"ok\",\"elapsed\":" + FormatElapsed(pool_.Load()) + "}", "", ka);
                    } catch (const std::exception &ex) {
                        SendJsonErr(fd, 500, "Internal Server Error", std::string("load failed: ") + ex.what(), ka);
                    }
                } else if (req.path == "/query") HandleQuery(fd, req, ka);
                else SendJsonErr(fd, 404, "Not Found", "unknown endpoint: " + req.path, ka);
            } else {
                SendJsonErr(fd, 405, "Method Not Allowed", "unsupported method: " + req.method, ka);
            }
            if (!ka) return;
        }
    }

    void HandleQuery(int fd, const HttpRequest &req, bool keep_alive) {
        std::string sql;
        if (auto it = req.headers.find("content-type");
            it != req.headers.end() && ToLowerAscii(it->second).find("application/json") != std::string::npos) {
            std::string perr;
            if (!ExtractSqlFromJson(req.body, sql, perr)) { SendJsonErr(fd, 400, "Bad Request", perr, keep_alive); return; }
            sql = Trim(sql);
        } else {
            sql = Trim(req.body);
        }
        if (sql.empty()) { SendJsonErr(fd, 400, "Bad Request", "empty SQL query", keep_alive); return; }

        const std::string fmt = ToLowerAscii(QueryParam(req.query_string, "format"));
        const auto acc_it = req.headers.find("accept");
        const std::string accept = (acc_it != req.headers.end()) ? ToLowerAscii(acc_it->second) : "";
        const bool trace = pool_.TraceStatusEnabled();
        const bool want_tsv = (fmt == "tsv") ? true
                            : (fmt == "json") ? false
                            : (!trace && accept.find("text/tab-separated-values") != std::string::npos);

        int req_timeout_ms = 0;
        if (auto tit = req.headers.find("x-query-timeout-ms"); tit != req.headers.end()) {
            req_timeout_ms = ParseIntBounded(tit->second, 0, 0, 3600000);
        }
        QueryResult res = pool_.ExecuteQuery(sql, !want_tsv, trace, req_timeout_ms);
        if (!res.ok) {
            const char *status_text = (res.http_status == 400) ? "Bad Request"
                                    : (res.http_status == 408) ? "Request Timeout"
                                                               : "Internal Server Error";
            SendJsonErr(fd, res.http_status, status_text, res.error_message, keep_alive);
            return;
        }
        const std::string el = FormatElapsed(res.elapsed_sec);
        std::string extra = "\r\nX-Tenzza-Elapsed: " + el;
        if (trace) {
            extra.append("\r\nX-Tenzza-Runtime-Mode: " + res.runtime_mode);
            std::fprintf(stderr, "[tenzza_server] elapsed=%ss runtime_mode=%s status=%s\n",
                         el.c_str(), res.runtime_mode.c_str(), res.status_json.c_str());
            std::fflush(stderr);
        }
        if (want_tsv) {
            if (!res.tsv_output.empty() && res.tsv_output.back() != '\n') res.tsv_output.push_back('\n');
            SendHttp(fd, 200, "OK", "text/tab-separated-values; charset=utf-8", res.tsv_output, extra, keep_alive);
            return;
        }
        std::string jb;
        jb.reserve(res.tsv_output.size() + res.json_rows.size() + res.status_json.size() + 128);
        jb.append("{\"elapsed\":").append(el).append(",\"output\":");
        AppendJsonString(jb, res.tsv_output);
        jb.append(",\"columns\":").append(res.json_columns.empty() ? "[]" : res.json_columns);
        jb.append(",\"rows\":").append(res.json_rows.empty() ? "[]" : res.json_rows);
        if (trace) {
            jb.append(",\"status\":").append(res.status_json.empty() ? "{}" : res.status_json);
            jb.append(",\"runtime_mode\":"); AppendJsonString(jb, res.runtime_mode);
        }
        jb.push_back('}');
        SendHttp(fd, 200, "OK", "application/json; charset=utf-8", jb, extra, keep_alive);
    }

    ServerConfig cfg_;
    DatabasePool &pool_;
    int listen_fd_ = -1;
    int max_workers_ = kMinWorkers;
    std::vector<std::thread> workers_;
    std::mutex queue_mu_;
    std::condition_variable queue_cv_;
    std::deque<int> client_queue_;
    size_t idle_workers_ = 0;
    bool stopping_ = false;
};

ServerConfig LoadServerConfig() {
    ServerConfig cfg;
    cfg.host = GetEnvFirst({"BENCH_TENZZA_HOST", "TENZZA_SERVER_HOST"}, "127.0.0.1");
    cfg.port = ParseIntBounded(GetEnvFirst({"BENCH_TENZZA_PORT", "TENZZA_SERVER_PORT"}, "8000"), 8000, 1, 65535);
    cfg.db_path = GetEnvFirst({"BENCH_TENZZA_DB", "TENZZA_SERVER_DB"}, "database.duckdb");
    cfg.parquet_path = GetEnvFirst({"BENCH_TENZZA_PARQUET", "TENZZA_SERVER_PARQUET"}, "");
    cfg.storage_mode = GetEnvFirst({"BENCH_TENZZA_STORAGE_MODE", "TENZZA_STORAGE_MODE"}, "");
    cfg.zero_ingest_parquet = ParseBoolFlag(GetEnvFirst({"BENCH_TENZZA_ZERO_INGEST_PARQUET"}), false);
    cfg.mode = ToLowerAscii(Trim(GetEnvFirst({"BENCH_TENZZA_MODE", "TENZZA_SERVER_MODE"}, "auto")));
    if (const std::string dev = Trim(GetEnvFirst({"BENCH_TENZZA_DEVICE", "TENZZA_SERVER_DEVICE"})); !dev.empty()) {
        cfg.explicit_device = true; cfg.device = ToLowerAscii(dev);
    } else cfg.device = HasGpuDeviceNode() ? "cuda:0" : "cpu";
    cfg.require_native = ParseBoolFlag(GetEnvFirst({"TENZZA_REQUIRE_NATIVE", "BENCH_TENZZA_REQUIRE_NATIVE"}), false);
    cfg.read_only = ParseBoolFlag(GetEnvFirst({"BENCH_TENZZA_READ_ONLY", "TENZZA_SERVER_READ_ONLY"}, "1"), true);
    const int max_cpu_threads = std::max(kMinCpuThreads, HostMaxCpuThreads());
    cfg.threads = ParseIntBounded(
        GetEnvFirst({"BENCH_TENZZA_THREADS", "TENZZA_MAX_CPU_THREADS", "TENZZA_SERVER_THREADS"}),
        max_cpu_threads, kMinCpuThreads, max_cpu_threads);
    cfg.memory_limit = ComputeDefaultMemoryLimit();
    cfg.temp_dir = Trim(GetEnvFirst({"BENCH_TENZZA_TEMP_DIR", "TENZZA_SERVER_TEMP_DIR"}));
    if (!cfg.temp_dir.empty()) {
        cfg.explicit_temp_dir = true;
    } else if (cfg.db_path != ":memory:") {
        const fs::path dbp(cfg.db_path);
        if (dbp.is_absolute()) {
            cfg.temp_dir = (dbp.parent_path() / ".tenzza-tmp").string();
        } else if (dbp.parent_path().empty()) {
            cfg.temp_dir = (fs::current_path() / ".tenzza-tmp").string();
        } else {
            std::error_code ec;
            const fs::path db_abs = fs::weakly_canonical(dbp, ec);
            const fs::path parent = ec ? dbp.parent_path() : db_abs.parent_path();
            cfg.temp_dir = ((parent.empty() ? fs::current_path() : parent) / ".tenzza-tmp").string();
        }
    }
    cfg.trace_status = ParseBoolFlag(GetEnvFirst({"TENZZA_TRACE_STATUS", "BENCH_TENZZA_TRACE_STATUS"}), false);
    cfg.workers = ParseIntBounded(GetEnvFirst({"BENCH_TENZZA_WORKERS", "TENZZA_SERVER_WORKERS"}, "16"), 16, kMinWorkers, kMaxWorkers);
    cfg.query_timeout_ms = ParseIntBounded(GetEnvFirst({"BENCH_TENZZA_QUERY_TIMEOUT_MS", "TENZZA_SERVER_QUERY_TIMEOUT_MS"}, "0"), 0, 0, 3600000);
    return cfg;
}

} // namespace tenzza_server

int main() {
    using namespace tenzza_server;
    ::signal(SIGPIPE, SIG_IGN);
    ::signal(SIGHUP, SIG_IGN);
    if (::pipe(g_wakeup_pipe) == 0) {
        for (int fd : g_wakeup_pipe) {
            if (const int fl = ::fcntl(fd, F_GETFL, 0); fl >= 0) (void)::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
        }
    }
    struct sigaction sa {}; sa.sa_handler = SignalHandler; sigemptyset(&sa.sa_mask);
    ::sigaction(SIGTERM, &sa, nullptr); ::sigaction(SIGINT, &sa, nullptr);

    ServerConfig cfg = LoadServerConfig();
    const std::string tstr = std::to_string(cfg.threads);
    ::setenv("OMP_NUM_THREADS", tstr.c_str(), 1);
    ::setenv("MKL_NUM_THREADS", tstr.c_str(), 1);
    ::setenv("TENZZA_MAX_CPU_THREADS", tstr.c_str(), 1);

    DatabasePool pool(cfg);
    HttpServer server(cfg, pool);
    const int rc = server.Run();
    pool.Close();
    for (int &fd : g_wakeup_pipe) if (fd >= 0) { ::close(fd); fd = -1; }
    return rc;
}
