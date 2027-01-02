// SPDX-License-Identifier: Apache-2.0
// Verified remote GPU engine auto-fetcher, hardware/driver prober, explicit SQL installer
// (CALL tenzza_install_engine), and strictly observer-safe diagnostic view (tenzza_engine_info)
// (strict -std=c++11; pure abi/ layer with zero executor/ or GPU SDK header dependencies).
#include "abi/engine_installer.hpp"

#include "abi/engine_loader.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "mbedtls_wrapper.hpp"
#include "tenzza_execution_mode.hpp"
#include "tenzza_version.h"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/file_system.hpp"
#include "duckdb/common/gzip_file_system.hpp"
#include "duckdb/common/http_util.hpp"
#include "duckdb/common/local_file_system.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/client_context_state.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/main/extension_helper.hpp"
#include "duckdb/parser/parsed_data/create_table_function_info.hpp"

#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifndef TENZZA_ENGINE_RELEASE_VERSION
#define TENZZA_ENGINE_RELEASE_VERSION "0.1.0"
#endif

namespace duckdb {
namespace tenzza {

namespace {

#ifndef TENZZA_EMBEDDED_ENGINE
// Default TenzzaDB release RSA-2048 public key (SubjectPublicKeyInfo PEM).
// Test fixtures may override via TENZZA_ENGINE_PUBKEY_PATH; remote verification is always enforced.
static const char kTenzzaReleasePublicKeyPem[] =
    "-----BEGIN PUBLIC KEY-----\n"
    "MIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEAljwKjN1hSnSxrEeRELrP\n"
    "SsXjoECIQcsVJfdPQRAwLRX/Sp4v9h6/v7io5f5SB4s2ozySf20b7tFBxUNkjygD\n"
    "/QTrd+dOQgJ2DX+e9tcLal23aMAAs9PU6DgOZm+1XPiKko+gMWSdM3+LM1eIZryX\n"
    "XJ8CapjMT9qNX7cNSl0xxCDrNt3UwEPODUo5MzASZMAlkYAMZn4ZLf+xz3WTvxuK\n"
    "GFLwWTFW5hmYu4Inr+xx+gcVtT4zE58BdbOAg/Zz3SMZH/80tFdFRI+qZdTA8zK+\n"
    "d0nmvhECe23AkwuYCrUM6IrHN/4dw74tTTAfgFdeursHFIGfXC94MnUMSCW+RnTQ\n"
    "BwIDAQAB\n"
    "-----END PUBLIC KEY-----\n";

static const char kDefaultEngineRepoUrl[] = "https://extensions.tenzza.io";
static const size_t kSignatureSizeBytes = 256u;
static const size_t kSha256RawSizeBytes = 32u;
static const size_t kSha256HexSizeChars = 64u;
static const size_t kStreamChunkBytes = 65536u;
static const size_t kMaxSmallHttpResponseBytes = 65536u;
static const uint64_t kDefaultMaxCompressedEngineBytes = 512ULL << 20;
static const uint64_t kDefaultMaxDecompressedEngineBytes = 2ULL << 30;
static const uint64_t kDefaultDownloadTimeoutSec = 120u;
#endif

thread_local bool t_in_engine_installer = false;

#ifndef TENZZA_EMBEDDED_ENGINE
struct ScopedInstallerReentrancyGuard {
    bool prev;
    ScopedInstallerReentrancyGuard() : prev(t_in_engine_installer) {
        t_in_engine_installer = true;
    }
    ~ScopedInstallerReentrancyGuard() {
        t_in_engine_installer = prev;
    }
    ScopedInstallerReentrancyGuard(const ScopedInstallerReentrancyGuard &) = delete;
    ScopedInstallerReentrancyGuard &operator=(const ScopedInstallerReentrancyGuard &) = delete;
};
#endif

static const char kInstallerContextStateKey[] = "tenzza_engine_installer_state";

class TenzzaInstallerContextState : public ClientContextState {
public:
    TenzzaInstallerContextState() : download_failed_(false) {}

    bool TryGetDownloadLatch(std::string &message_out) const {
        std::lock_guard<std::mutex> guard(mu_);
        if (!download_failed_) {
            return false;
        }
        message_out = download_error_;
        return true;
    }

    void SetDownloadLatch(const std::string &message) {
        std::lock_guard<std::mutex> guard(mu_);
        download_failed_ = true;
        download_error_ = message;
    }

    void ClearDownloadLatch() {
        std::lock_guard<std::mutex> guard(mu_);
        download_failed_ = false;
        download_error_.clear();
    }

private:
    mutable std::mutex mu_;
    bool download_failed_;
    std::string download_error_;
};

struct InstallerRuntimeState {
    // Single-flight mutex serializing httpfs autoload + download + install.
    // ALWAYS check t_in_engine_installer BEFORE locking flight_mu.
    std::mutex flight_mu;
    std::mutex info_mu;
    bool has_last_readiness;
    TenzzaSupportCode last_readiness_code;
    std::string last_readiness_backend;
    std::string last_readiness_message;

    InstallerRuntimeState()
        : has_last_readiness(false),
          last_readiness_code(TenzzaSupportCode::NOT_EVALUATED) {}
};

InstallerRuntimeState &GetInstallerState() {
    static InstallerRuntimeState state;
    return state;
}

std::string ToLowerAscii(const std::string &in) {
    std::string out = in;
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(out[i])));
    }
    return out;
}

std::string TrimAscii(const std::string &in) {
    size_t start = 0u;
    while (start < in.size() && std::isspace(static_cast<unsigned char>(in[start]))) {
        ++start;
    }
    size_t end = in.size();
    while (end > start && std::isspace(static_cast<unsigned char>(in[end - 1u]))) {
        --end;
    }
    return in.substr(start, end - start);
}

std::string ExpectedAbiVersionString() {
    return std::to_string(TENZZA_ABI_VERSION) + "." + std::to_string(TENZZA_ABI_MINOR);
}

#if defined(__linux__)
bool IsVisibleDevicesDisabled(const char *env_name) {
    const char *raw = std::getenv(env_name);
    if (raw == nullptr) {
        return false;
    }
    const std::string low = ToLowerAscii(TrimAscii(std::string(raw)));
    return low.empty() || low == "-1" || low == "nodevfiles" || low == "none";
}

bool HasPassiveNvidiaDeviceNode() {
    return (::access("/dev/nvidiactl", F_OK) == 0) ||
           (::access("/dev/nvidia0", F_OK) == 0) ||
           (::access("/dev/dxg", F_OK) == 0);
}

bool HasPassiveRocmDeviceNode() {
    return ::access("/dev/kfd", F_OK) == 0;
}
#endif

std::string PassivePlatformBackendGuess() {
#if defined(__APPLE__) && (defined(__aarch64__) || defined(__arm64__))
    return "metal";
#elif defined(__linux__)
    if (HasPassiveNvidiaDeviceNode()) {
        return "cuda";
    }
    if (HasPassiveRocmDeviceNode()) {
        return "rocm";
    }
    return "none";
#else
    return "none";
#endif
}

std::string BackendKindToName(int32_t backend_kind) {
    switch (backend_kind) {
    case TENZZA_BACKEND_CUDA: return "cuda";
    case TENZZA_BACKEND_ROCM: return "rocm";
    case TENZZA_BACKEND_METAL: return "metal";
    default: return std::string();
    }
}

void RecordReadinessSnapshot(TenzzaSupportCode code,
                             const std::string &backend,
                             const std::string &message) {
    auto &st = GetInstallerState();
    std::lock_guard<std::mutex> guard(st.info_mu);
    st.has_last_readiness = true;
    st.last_readiness_code = code;
    if (!backend.empty()) {
        st.last_readiness_backend = backend;
    }
    st.last_readiness_message = message;
}

void ClearSessionDownloadLatch(ClientContext &context) {
    auto state =
        context.registered_state->Get<TenzzaInstallerContextState>(kInstallerContextStateKey);
    if (state) {
        state->ClearDownloadLatch();
    }
}

#if defined(__linux__) || defined(__APPLE__)

#if defined(__linux__)

bool IsSupportedRocmGfxArch(const std::string &gfx) {
    return gfx == "gfx90a" || gfx == "gfx942" || gfx == "gfx1100";
}

std::string ExtractGfxTokenFromBuffer(const char *buf, size_t len) {
    for (size_t i = 0; i + 5u < len; ++i) {
        if (buf[i] == 'g' && buf[i + 1u] == 'f' && buf[i + 2u] == 'x' &&
            std::isdigit(static_cast<unsigned char>(buf[i + 3u]))) {
            size_t j = i + 3u;
            while (j < len && std::isxdigit(static_cast<unsigned char>(buf[j])) && (j - i) < 10u) {
                ++j;
            }
            if ((j - i) >= 6u && (j == len || buf[j] == '\0' || buf[j] == ':' ||
                                  std::isspace(static_cast<unsigned char>(buf[j])))) {
                return ToLowerAscii(std::string(buf + i, j - i));
            }
        }
    }
    return std::string();
}

void *GetLoadedCudaDriverHandle() {
    static std::mutex mu;
    static bool attempted = false;
    static void *handle = nullptr;
    std::lock_guard<std::mutex> guard(mu);
    if (!attempted) {
        attempted = true;
        handle = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (handle == nullptr) {
            handle = ::dlopen("/usr/lib/wsl/lib/libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        }
    }
    return handle;
}

void *GetLoadedHipRuntimeHandle() {
    static std::mutex mu;
    static bool attempted = false;
    static void *handle = nullptr;
    std::lock_guard<std::mutex> guard(mu);
    if (!attempted) {
        attempted = true;
        static const char *const kHipLibs[] = {
            "libamdhip64.so", "libamdhip64.so.6", "libamdhip64.so.5", "/opt/rocm/lib/libamdhip64.so"
        };
        for (size_t i = 0; i < 4u && handle == nullptr; ++i) {
            handle = ::dlopen(kHipLibs[i], RTLD_LAZY | RTLD_LOCAL);
        }
    }
    return handle;
}

template <typename FnPtr>
FnPtr LoadDriverSym(void *handle, const char *name) {
    if (handle == nullptr || name == nullptr) {
        return nullptr;
    }
    void *raw = ::dlsym(handle, name);
    FnPtr out = nullptr;
    if (raw != nullptr) {
        std::memcpy(&out, &raw, sizeof(out));
    }
    return out;
}

bool TryProbeNvidiaCuda(GpuHardwareProbeResult &out) {
    if (IsVisibleDevicesDisabled("CUDA_VISIBLE_DEVICES")) {
        return false;
    }
    void *libcuda = GetLoadedCudaDriverHandle();
    if (libcuda == nullptr) {
        return false;
    }
    typedef int (*CuInitFn)(unsigned int);
    typedef int (*CuDeviceGetCountFn)(int *);
    typedef int (*CuDriverGetVersionFn)(int *);
    typedef int (*CuDeviceGetFn)(int *, int);
    typedef int (*CuDeviceGetAttributeFn)(int *, int, int);

    CuInitFn cu_init = LoadDriverSym<CuInitFn>(libcuda, "cuInit");
    CuDeviceGetCountFn cu_count = LoadDriverSym<CuDeviceGetCountFn>(libcuda, "cuDeviceGetCount");
    CuDriverGetVersionFn cu_drv = LoadDriverSym<CuDriverGetVersionFn>(libcuda, "cuDriverGetVersion");
    CuDeviceGetFn cu_dev_get = LoadDriverSym<CuDeviceGetFn>(libcuda, "cuDeviceGet");
    CuDeviceGetAttributeFn cu_attr =
        LoadDriverSym<CuDeviceGetAttributeFn>(libcuda, "cuDeviceGetAttribute");
    if (cu_init == nullptr || cu_count == nullptr || cu_drv == nullptr) {
        return false;
    }
    const int init_rc = cu_init(0u);
    if (init_rc != 0) {
        // CUDA Driver API insufficient/mismatched driver codes:
        // 36 = CUDA_ERROR_CALL_REQUIRES_NEWER_DRIVER, 803 = CUDA_ERROR_SYSTEM_DRIVER_MISMATCH.
        if (init_rc == 36 || init_rc == 803) {
            out.status = GpuProbeStatus::DRIVER_UNSUPPORTED;
            out.canonical_backend = "cuda";
            out.detail = "NVIDIA driver is insufficient for CUDA 12+";
            return true;
        }
        return false;
    }
    int dev_count = 0;
    if (cu_count(&dev_count) != 0 || dev_count <= 0) {
        return false;
    }
    int driver_ver = 0;
    if (cu_drv(&driver_ver) != 0 || driver_ver < 12000) {
        out.status = GpuProbeStatus::DRIVER_UNSUPPORTED;
        out.canonical_backend = "cuda";
        out.driver_version = driver_ver;
        out.detail = "NVIDIA CUDA driver " + std::to_string(driver_ver / 1000) + "." +
                     std::to_string((driver_ver % 1000) / 10) +
                     " is below minimum required CUDA 12.0 driver";
        return true;
    }
    int cc_maj = 0;
    int cc_min = 0;
    if (cu_dev_get != nullptr && cu_attr != nullptr) {
        int dev = 0;
        if (cu_dev_get(&dev, 0) == 0) {
            (void)cu_attr(&cc_maj, 75, dev); // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
            (void)cu_attr(&cc_min, 76, dev); // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR
        }
    }
    out.status = GpuProbeStatus::READY;
    out.canonical_backend = "cuda";
    out.driver_version = driver_ver;
    out.cc_major = cc_maj;
    out.cc_minor = cc_min;
    out.remote_variants.clear();
    std::string sm_tag;
    if (cc_maj >= 7 && cc_maj <= 20 && cc_min >= 0 && cc_min <= 9) {
        sm_tag = "sm_" + std::to_string(cc_maj) + std::to_string(cc_min);
        out.arch_tag = sm_tag;
    }
    if (driver_ver >= 13000) {
        if (!sm_tag.empty()) {
            out.remote_variants.push_back("cuda13-" + sm_tag);
        }
        out.remote_variants.push_back("cuda13-fatbin");
    }
    if (!sm_tag.empty()) {
        out.remote_variants.push_back("cuda12-" + sm_tag);
    }
    out.remote_variants.push_back("cuda12-fatbin");
    return true;
}

bool TryProbeAmdRocm(GpuHardwareProbeResult &out) {
    if (IsVisibleDevicesDisabled("HIP_VISIBLE_DEVICES") ||
        IsVisibleDevicesDisabled("ROCR_VISIBLE_DEVICES") ||
        ::access("/dev/kfd", R_OK) != 0) {
        return false;
    }
    void *libhip = GetLoadedHipRuntimeHandle();
    if (libhip == nullptr) {
        return false;
    }
    typedef int (*HipGetDeviceCountFn)(int *);
    typedef int (*HipGetDevicePropsFn)(void *, int);
    HipGetDeviceCountFn hip_count = LoadDriverSym<HipGetDeviceCountFn>(libhip, "hipGetDeviceCount");
    int dev_count = 0;
    if (hip_count == nullptr || hip_count(&dev_count) != 0 || dev_count <= 0) {
        return false;
    }
    HipGetDevicePropsFn hip_props =
        LoadDriverSym<HipGetDevicePropsFn>(libhip, "hipGetDevicePropertiesR0600");
    if (hip_props == nullptr) {
        hip_props = LoadDriverSym<HipGetDevicePropsFn>(libhip, "hipGetDeviceProperties");
    }
    std::string gfx_arch;
    if (hip_props != nullptr) {
        std::vector<char> prop_buf(4096u, '\0');
        if (hip_props(&prop_buf[0], 0) == 0) {
            gfx_arch = ExtractGfxTokenFromBuffer(&prop_buf[0], prop_buf.size());
        }
    }
    if (!IsSupportedRocmGfxArch(gfx_arch)) {
        out.status = GpuProbeStatus::DRIVER_UNSUPPORTED;
        out.canonical_backend = "rocm";
        out.arch_tag = gfx_arch;
        out.detail = "AMD ROCm GPU architecture '" +
                     (gfx_arch.empty() ? std::string("unknown") : gfx_arch) +
                     "' is not in supported architectures {gfx90a, gfx942, gfx1100}";
        return true;
    }
    out.status = GpuProbeStatus::READY;
    out.canonical_backend = "rocm";
    out.arch_tag = gfx_arch;
    out.remote_variants.clear();
    out.remote_variants.push_back("rocm");
    return true;
}

#endif // defined(__linux__)

#ifndef TENZZA_EMBEDDED_ENGINE

std::atomic<uint64_t> g_temp_file_seq(1u);

bool IsQuietEnvEnabled() {
    const char *raw = std::getenv("TENZZA_QUIET");
    if (raw == nullptr || raw[0] == '\0') {
        return false;
    }
    const std::string low = ToLowerAscii(TrimAscii(std::string(raw)));
    return low == "1" || low == "true" || low == "yes" || low == "on";
}

void PrintProgressSuffix(bool announced, const char *suffix) {
    if (announced && !IsQuietEnvEnabled()) {
        std::fprintf(stderr, "%s\n", suffix);
        std::fflush(stderr);
    }
}

std::string ExpectedAbiDirSegment() {
    return "v" + ExpectedAbiVersionString();
}

std::string CurrentPlatformSegment() {
#if defined(__APPLE__) && (defined(__aarch64__) || defined(__arm64__))
    return "osx_arm64";
#elif defined(__APPLE__)
    return "osx_amd64";
#elif defined(__linux__) && (defined(__aarch64__) || defined(__arm64__))
    return "linux_arm64";
#else
    return "linux_amd64";
#endif
}

std::string ResolveEngineRepoBaseUrl() {
    const char *override_url = std::getenv("TENZZA_ENGINE_REPO_URL");
    std::string url = (override_url != nullptr && override_url[0] != '\0')
                          ? TrimAscii(std::string(override_url))
                          : std::string(kDefaultEngineRepoUrl);
    while (!url.empty() && url.back() == '/') {
        url.pop_back();
    }
    return url;
}

uint64_t ResolveCappedByteLimit(const char *env_name, uint64_t default_cap) {
    const char *raw = std::getenv(env_name);
    if (raw == nullptr || raw[0] == '\0') {
        return default_cap;
    }
    const std::string trimmed = TrimAscii(std::string(raw));
    if (trimmed.empty() || !std::isdigit(static_cast<unsigned char>(trimmed[0]))) {
        return default_cap;
    }
    errno = 0;
    char *end = nullptr;
    const unsigned long long parsed = std::strtoull(trimmed.c_str(), &end, 10);
    if (errno == ERANGE || end == nullptr || *end != '\0' || parsed == 0ULL) {
        return default_cap;
    }
    const uint64_t val = static_cast<uint64_t>(parsed);
    return (val < default_cap) ? val : default_cap;
}

bool ResolveEngineReleaseSegment(std::string &rel_out, std::string &error_out) {
    const char *override_rel = std::getenv("TENZZA_ENGINE_RELEASE");
    if (override_rel != nullptr) {
        const std::string raw(override_rel);
        bool valid = !raw.empty() && raw.size() <= 64u && raw[0] != '.' && raw[0] != '-' &&
                     raw.find("..") == std::string::npos;
        for (size_t i = 0; valid && i < raw.size(); ++i) {
            const unsigned char c = static_cast<unsigned char>(raw[i]);
            valid = std::isalnum(c) != 0 || c == '.' || c == '_' || c == '-';
        }
        if (!valid) {
            error_out = "Invalid TENZZA_ENGINE_RELEASE '" + raw +
                        "'; expected [A-Za-z0-9._-]+ without path traversal";
            return false;
        }
        rel_out = (raw[0] == 'v') ? raw : ("v" + raw);
        return true;
    }
    const std::string def_rel(TENZZA_ENGINE_RELEASE_VERSION);
    rel_out = (!def_rel.empty() && def_rel[0] == 'v') ? def_rel : ("v" + def_rel);
    return true;
}

bool LoadTrustedPublicKeyPem(std::string &pem_out, std::string &error_out) {
    const char *override_path = std::getenv("TENZZA_ENGINE_PUBKEY_PATH");
    if (override_path == nullptr || override_path[0] == '\0') {
        pem_out = std::string(kTenzzaReleasePublicKeyPem);
        return true;
    }
    std::ifstream ifs(override_path, std::ios::in | std::ios::binary);
    if (!ifs.is_open()) {
        error_out = "Failed to open TENZZA_ENGINE_PUBKEY_PATH '" + std::string(override_path) + "'";
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string content = oss.str();
    if (content.find("-----BEGIN PUBLIC KEY-----") == std::string::npos ||
        content.find("-----END PUBLIC KEY-----") == std::string::npos) {
        error_out = "Invalid PEM public key in TENZZA_ENGINE_PUBKEY_PATH";
        return false;
    }
    pem_out = std::move(content);
    return true;
}

std::string BytesToHexLower(const std::string &raw) {
    if (raw.empty()) {
        return std::string();
    }
    std::string hex(raw.size() * 2u, '\0');
    duckdb_mbedtls::MbedTlsWrapper::ToBase16(const_cast<char *>(raw.data()), &hex[0], raw.size());
    return hex;
}

bool ParseExpectedSha256Hex(const std::string &text, std::string &hex_out) {
    const std::string trimmed = TrimAscii(text);
    if (trimmed.size() < kSha256HexSizeChars) {
        return false;
    }
    if (trimmed.size() > kSha256HexSizeChars &&
        !std::isspace(static_cast<unsigned char>(trimmed[kSha256HexSizeChars]))) {
        return false;
    }
    std::string token = trimmed.substr(0, kSha256HexSizeChars);
    for (size_t i = 0; i < token.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(token[i]);
        if (!std::isxdigit(c)) {
            return false;
        }
        token[i] = static_cast<char>(std::tolower(c));
    }
    hex_out = std::move(token);
    return true;
}

bool HasAnyPassiveGpuDeviceNode() {
#if defined(__linux__)
    return HasPassiveNvidiaDeviceNode() || HasPassiveRocmDeviceNode();
#elif defined(__APPLE__) && (defined(__aarch64__) || defined(__arm64__))
    return true;
#else
    return false;
#endif
}

bool TryGetSessionDownloadLatch(ClientContext &context, std::string &message_out) {
    auto state =
        context.registered_state->Get<TenzzaInstallerContextState>(kInstallerContextStateKey);
    return state ? state->TryGetDownloadLatch(message_out) : false;
}

void SetSessionDownloadLatch(ClientContext &context, const std::string &message) {
    auto state = context.registered_state->GetOrCreate<TenzzaInstallerContextState>(
        kInstallerContextStateKey);
    state->SetDownloadLatch(message);
}

bool ValidatePrivateTmpDirectory(const std::string &path, std::string &error_out) {
    struct stat lst;
    if (::lstat(path.c_str(), &lst) != 0) {
        error_out = "Failed to inspect cache directory '" + path + "': " +
                    std::string(std::strerror(errno));
        return false;
    }
    if (!S_ISDIR(lst.st_mode) || lst.st_uid != ::geteuid() || (lst.st_mode & 0022) != 0) {
        error_out = "Refusing unsafe /tmp cache directory '" + path +
                    "' (must be a non-symlink directory owned by current user without "
                    "group/world write bits)";
        return false;
    }
    return true;
}

bool EnsureDirectoryRecursive(const std::string &dir_path, std::string &error_out) {
    if (dir_path.empty()) {
        error_out = "Empty directory path";
        return false;
    }
    const std::string tmp_root =
        "/tmp/tenzza-" + std::to_string(static_cast<unsigned long>(::geteuid()));
    const bool under_tmp_root =
        (dir_path == tmp_root) || StringUtil::StartsWith(dir_path, tmp_root + "/");
    std::string cur;
    size_t pos = 0u;
    if (dir_path[0] == '/') {
        cur = "/";
        pos = 1u;
    }
    while (pos <= dir_path.size()) {
        const size_t next = dir_path.find('/', pos);
        const std::string seg = (next == std::string::npos) ? dir_path.substr(pos)
                                                            : dir_path.substr(pos, next - pos);
        if (!seg.empty()) {
            if (!cur.empty() && cur.back() != '/') {
                cur += '/';
            }
            cur += seg;
            const bool is_private_tmp_seg =
                under_tmp_root && (cur == tmp_root || StringUtil::StartsWith(cur, tmp_root + "/"));
            if (is_private_tmp_seg) {
                struct stat lst;
                if (::lstat(cur.c_str(), &lst) == 0) {
                    if (!ValidatePrivateTmpDirectory(cur, error_out)) {
                        return false;
                    }
                } else if (errno == ENOENT) {
                    if (::mkdir(cur.c_str(), 0700) != 0 && errno != EEXIST) {
                        error_out = "Failed to create directory '" + cur + "': " +
                                    std::string(std::strerror(errno));
                        return false;
                    }
                    if (!ValidatePrivateTmpDirectory(cur, error_out)) {
                        return false;
                    }
                } else {
                    error_out = "Failed to inspect directory '" + cur + "': " +
                                std::string(std::strerror(errno));
                    return false;
                }
            } else {
                struct stat st;
                if (::stat(cur.c_str(), &st) == 0) {
                    if (!S_ISDIR(st.st_mode)) {
                        error_out = "Path exists and is not a directory: " + cur;
                        return false;
                    }
                } else if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) {
                    error_out = "Failed to create directory '" + cur + "': " +
                                std::string(std::strerror(errno));
                    return false;
                }
            }
        }
        if (next == std::string::npos) {
            break;
        }
        pos = next + 1u;
    }
    return true;
}

class ScopedPosixFlock {
public:
    ScopedPosixFlock() : fd_(-1) {}
    ~ScopedPosixFlock() { Unlock(); }
    bool Acquire(const std::string &lock_path, ClientContext *context, std::string &error_out,
                 bool &interrupted_out) {
        interrupted_out = false;
        fd_ = ::open(lock_path.c_str(), O_CREAT | O_RDWR | O_NOFOLLOW, 0600);
        if (fd_ < 0) {
            error_out = "Failed to open install lock '" + lock_path + "': " +
                        std::string(std::strerror(errno));
            return false;
        }
        while (::flock(fd_, LOCK_EX | LOCK_NB) != 0) {
            if (errno != EWOULDBLOCK && errno != EINTR) {
                error_out = "flock failed on '" + lock_path + "': " +
                            std::string(std::strerror(errno));
                ::close(fd_);
                fd_ = -1;
                return false;
            }
            if (context != nullptr && context->interrupted) {
                interrupted_out = true;
                ::close(fd_);
                fd_ = -1;
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        return true;
    }
    void Unlock() {
        if (fd_ >= 0) {
            (void)::flock(fd_, LOCK_UN);
            ::close(fd_);
            fd_ = -1;
        }
    }
    ScopedPosixFlock(const ScopedPosixFlock &) = delete;
    ScopedPosixFlock &operator=(const ScopedPosixFlock &) = delete;

private:
    int fd_;
};

class ScopedTempFile {
public:
    ScopedTempFile() : fd_(-1), keep_(false) {}
    ~ScopedTempFile() {
        CloseFd();
        if (!keep_ && !path_.empty()) {
            (void)::unlink(path_.c_str());
        }
    }
    bool Create(const std::string &dir_path, const std::string &suffix, std::string &error_out) {
        const std::string pid_str = std::to_string(static_cast<unsigned long>(::getpid()));
        for (int attempt = 0; attempt < 64; ++attempt) {
            const uint64_t seq = g_temp_file_seq.fetch_add(1u, std::memory_order_relaxed);
            const std::string candidate =
                dir_path + "/.tmp." + pid_str + "." + std::to_string(seq) + suffix;
            const int fd =
                ::open(candidate.c_str(), O_CREAT | O_EXCL | O_RDWR | O_NOFOLLOW, 0600);
            if (fd >= 0) {
                fd_ = fd;
                path_ = candidate;
                return true;
            }
            if (errno != EEXIST) {
                error_out = "Failed to create temp file '" + candidate + "': " +
                            std::string(std::strerror(errno));
                return false;
            }
        }
        error_out = "Failed to allocate unique temp file in '" + dir_path + "'";
        return false;
    }
    int Fd() const { return fd_; }
    const std::string &Path() const { return path_; }
    void CloseFd() {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }
    void Release() {
        CloseFd();
        keep_ = true;
    }
    void RemoveNow() {
        CloseFd();
        if (!path_.empty()) {
            (void)::unlink(path_.c_str());
            path_.clear();
        }
        keep_ = true;
    }
    ScopedTempFile(const ScopedTempFile &) = delete;
    ScopedTempFile &operator=(const ScopedTempFile &) = delete;

private:
    int fd_;
    std::string path_;
    bool keep_;
};

bool WriteAllFd(int fd, const void *data, size_t len, std::string &error_out) {
    const uint8_t *ptr = reinterpret_cast<const uint8_t *>(data);
    size_t rem = len;
    while (rem > 0u) {
        const ssize_t n = ::write(fd, ptr, rem);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            error_out = "Write error: " + std::string(std::strerror(errno));
            return false;
        }
        ptr += static_cast<size_t>(n);
        rem -= static_cast<size_t>(n);
    }
    return true;
}

bool FileExistsNonEmpty(const std::string &path) {
    struct stat st;
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0 &&
           ::access(path.c_str(), R_OK) == 0;
}

bool ComputeFileSha256Streaming(const std::string &path, std::string &raw_32_out,
                                std::string &hex_out, std::string &error_out) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        error_out = "Failed to open '" + path + "' for hashing: " +
                    std::string(std::strerror(errno));
        return false;
    }
    try {
        duckdb_mbedtls::MbedTlsWrapper::SHA256State sha;
        std::vector<char> buf(kStreamChunkBytes);
        while (true) {
            const ssize_t n = ::read(fd, &buf[0], buf.size());
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                error_out = "Read error hashing '" + path + "': " +
                            std::string(std::strerror(errno));
                ::close(fd);
                return false;
            }
            if (n == 0) {
                break;
            }
            sha.AddString(std::string(&buf[0], static_cast<size_t>(n)));
        }
        ::close(fd);
        raw_32_out = sha.Finalize();
        hex_out = BytesToHexLower(raw_32_out);
        return raw_32_out.size() == kSha256RawSizeBytes;
    } catch (const std::exception &ex) {
        ::close(fd);
        error_out = "SHA-256 error: " + std::string(ex.what());
        return false;
    }
}

bool VerifySha256RsaSignature(const std::string &pubkey_pem, const std::string &sig_bytes,
                              const std::string &raw_sha256, std::string &error_out) {
    if (sig_bytes.size() != kSignatureSizeBytes || raw_sha256.size() != kSha256RawSizeBytes) {
        error_out = "Invalid RSA-2048 signature or SHA-256 digest length";
        return false;
    }
    try {
        if (!duckdb_mbedtls::MbedTlsWrapper::IsValidSha256Signature(
                pubkey_pem, sig_bytes, raw_sha256)) {
            error_out = "RSA-2048 signature verification failed for engine archive";
            return false;
        }
        return true;
    } catch (const std::exception &ex) {
        error_out = "RSA-2048 signature verification error: " + std::string(ex.what());
        return false;
    }
}

bool HasValidNativeSharedLibMagic(const uint8_t hdr[4]) {
#if defined(__linux__)
    return hdr[0] == 0x7fu && hdr[1] == 'E' && hdr[2] == 'L' && hdr[3] == 'F';
#elif defined(__APPLE__)
    return (hdr[0] == 0xcfu && hdr[1] == 0xfau && hdr[2] == 0xedu && hdr[3] == 0xfeu) ||
           (hdr[0] == 0xfeu && hdr[1] == 0xedu && hdr[2] == 0xfau && hdr[3] == 0xcfu) ||
           (hdr[0] == 0xcau && hdr[1] == 0xfeu && hdr[2] == 0xbau && hdr[3] == 0xbeu) ||
           (hdr[0] == 0xbeu && hdr[1] == 0xbau && hdr[2] == 0xfeu && hdr[3] == 0xcau);
#else
    (void)hdr;
    return true;
#endif
}

bool FinalizeTempFileInstall(ScopedTempFile &tmp_out, const std::string &target_path,
                             std::string &error_out) {
    if (::fsync(tmp_out.Fd()) != 0) {
        error_out = "fsync failed on staged engine file: " + std::string(std::strerror(errno));
        return false;
    }
    if (::fchmod(tmp_out.Fd(), 0644) != 0) {
        error_out = "fchmod failed on staged engine file: " + std::string(std::strerror(errno));
        return false;
    }
    tmp_out.CloseFd();
    if (::rename(tmp_out.Path().c_str(), target_path.c_str()) != 0) {
        error_out = "Failed to atomically install engine into '" + target_path + "': " +
                    std::string(std::strerror(errno));
        return false;
    }
    tmp_out.Release();
    return true;
}

bool StreamDecompressGzipFile(const std::string &src_gz_path, const std::string &dest_dir,
                              const std::string &target_path, ClientContext *context,
                              std::string &error_out, bool &interrupted_out) {
    interrupted_out = false;
    const uint64_t max_decompressed = ResolveCappedByteLimit(
        "TENZZA_MAX_DECOMPRESSED_ENGINE_BYTES", kDefaultMaxDecompressedEngineBytes);
    ScopedTempFile tmp_out;
    if (!tmp_out.Create(dest_dir, ".engine.tmp", error_out)) {
        return false;
    }
    try {
        LocalFileSystem local_fs;
        unique_ptr<FileHandle> raw_fh =
            local_fs.OpenFile(src_gz_path, FileOpenFlags::FILE_FLAGS_READ);
        GZipFileSystem gzip_fs;
        unique_ptr<FileHandle> gz_fh = gzip_fs.OpenCompressedFile(std::move(raw_fh), false);

        std::vector<uint8_t> buf(kStreamChunkBytes);
        uint8_t magic_hdr[4] = {0, 0, 0, 0};
        size_t magic_len = 0u;
        uint64_t total_out = 0u;
        while (true) {
            if (context != nullptr && context->interrupted) {
                interrupted_out = true;
                return false;
            }
            const int64_t n = gz_fh->Read(&buf[0], static_cast<idx_t>(buf.size()));
            if (n < 0) {
                error_out = "GZip decompression failed with negative read length";
                return false;
            }
            if (n == 0) {
                break;
            }
            const uint64_t chunk_len = static_cast<uint64_t>(n);
            if (chunk_len > max_decompressed || total_out > max_decompressed - chunk_len) {
                error_out = "Decompressed engine library exceeds maximum allowed size (" +
                            std::to_string(max_decompressed) + " bytes)";
                return false;
            }
            if (magic_len < 4u) {
                const size_t need = 4u - magic_len;
                const size_t take = (static_cast<size_t>(n) < need) ? static_cast<size_t>(n) : need;
                std::memcpy(magic_hdr + magic_len, &buf[0], take);
                magic_len += take;
                if (magic_len == 4u && !HasValidNativeSharedLibMagic(magic_hdr)) {
                    error_out = "Decompressed engine archive is not a valid native shared library";
                    return false;
                }
            }
            if (!WriteAllFd(tmp_out.Fd(), &buf[0], static_cast<size_t>(n), error_out)) {
                return false;
            }
            total_out += chunk_len;
        }
        gz_fh->Close();
        if (total_out < 4u || !HasValidNativeSharedLibMagic(magic_hdr)) {
            error_out = "Decompressed engine archive is empty or truncated";
            return false;
        }
    } catch (const std::exception &ex) {
        error_out = "Failed to decompress engine archive: " + std::string(ex.what());
        return false;
    }
    return FinalizeTempFileInstall(tmp_out, target_path, error_out);
}

bool AtomicCopyFile(const std::string &src_path, const std::string &dest_dir,
                    const std::string &target_path, std::string &error_out) {
    const int in_fd = ::open(src_path.c_str(), O_RDONLY);
    if (in_fd < 0) {
        error_out = "Failed to open local engine file '" + src_path + "': " +
                    std::string(std::strerror(errno));
        return false;
    }
    ScopedTempFile tmp_out;
    if (!tmp_out.Create(dest_dir, ".engine.tmp", error_out)) {
        ::close(in_fd);
        return false;
    }
    std::vector<uint8_t> buf(kStreamChunkBytes);
    uint64_t total = 0u;
    while (true) {
        const ssize_t n = ::read(in_fd, &buf[0], buf.size());
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            error_out = "Read error copying '" + src_path + "': " +
                        std::string(std::strerror(errno));
            ::close(in_fd);
            return false;
        }
        if (n == 0) {
            break;
        }
        if (!WriteAllFd(tmp_out.Fd(), &buf[0], static_cast<size_t>(n), error_out)) {
            ::close(in_fd);
            return false;
        }
        total += static_cast<uint64_t>(n);
    }
    ::close(in_fd);
    if (total == 0u) {
        error_out = "Local engine file '" + src_path + "' is empty";
        return false;
    }
    return FinalizeTempFileInstall(tmp_out, target_path, error_out);
}

bool ValidateBinaryMagicHeader(const std::string &path, bool &is_gzip_out, std::string &error_out) {
    is_gzip_out = false;
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        error_out = "Cannot open file '" + path + "': " + std::string(std::strerror(errno));
        return false;
    }
    uint8_t hdr[4] = {0, 0, 0, 0};
    const ssize_t n = ::read(fd, hdr, sizeof(hdr));
    ::close(fd);
    if (n < 4) {
        error_out = "Local engine file '" + path + "' is too small to be valid";
        return false;
    }
    if (hdr[0] == 0x1fu && hdr[1] == 0x8bu) {
        is_gzip_out = true;
        return true;
    }
    if (!HasValidNativeSharedLibMagic(hdr)) {
        error_out = "Local engine file '" + path + "' is not a valid native shared library or .gz";
        return false;
    }
    return true;
}

bool ProbeOptionalLocalSidecar(const std::string &sidecar_path, size_t expected_exact_size,
                               bool &present_out, std::string &error_out) {
    present_out = false;
    struct stat st;
    if (::lstat(sidecar_path.c_str(), &st) != 0) {
        if (errno == ENOENT) {
            return true;
        }
        error_out = "Failed to inspect sidecar '" + sidecar_path + "': " +
                    std::string(std::strerror(errno));
        return false;
    }
    present_out = true;
    if (!S_ISREG(st.st_mode)) {
        error_out = "Sidecar '" + sidecar_path + "' must be a regular file";
        return false;
    }
    if (st.st_size <= 0) {
        error_out = "Sidecar '" + sidecar_path + "' is empty or truncated";
        return false;
    }
    if (expected_exact_size > 0u &&
        static_cast<uint64_t>(st.st_size) != static_cast<uint64_t>(expected_exact_size)) {
        error_out = "Sidecar '" + sidecar_path + "' has invalid size (" +
                    std::to_string(static_cast<long long>(st.st_size)) + " bytes, expected " +
                    std::to_string(expected_exact_size) + ")";
        return false;
    }
    if (::access(sidecar_path.c_str(), R_OK) != 0) {
        error_out = "Sidecar '" + sidecar_path + "' is unreadable: " +
                    std::string(std::strerror(errno));
        return false;
    }
    return true;
}

bool VerifyOptionalLocalSidecars(const std::string &local_path, std::string &error_out) {
    const std::string sha_path = local_path + ".sha256";
    const std::string sig_path = local_path + ".sig";
    bool has_sha = false;
    bool has_sig = false;
    if (!ProbeOptionalLocalSidecar(sha_path, 0u, has_sha, error_out) ||
        !ProbeOptionalLocalSidecar(sig_path, kSignatureSizeBytes, has_sig, error_out)) {
        return false;
    }
    if (!has_sha && !has_sig) {
        return true;
    }
    std::string raw_sha32;
    std::string hex_sha;
    if (!ComputeFileSha256Streaming(local_path, raw_sha32, hex_sha, error_out)) {
        return false;
    }
    if (has_sha) {
        std::ifstream sfs(sha_path.c_str(), std::ios::in | std::ios::binary);
        if (!sfs.is_open()) {
            error_out = "Failed to open checksum sidecar '" + sha_path + "'";
            return false;
        }
        std::ostringstream soss;
        soss << sfs.rdbuf();
        std::string expected_hex;
        if (!ParseExpectedSha256Hex(soss.str(), expected_hex)) {
            error_out = "Malformed checksum sidecar '" + sha_path + "'";
            return false;
        }
        if (hex_sha != expected_hex) {
            error_out = "SHA-256 mismatch for '" + local_path + "' (expected " + expected_hex +
                        ", got " + hex_sha + ")";
            return false;
        }
    }
    if (has_sig) {
        std::string pubkey_pem;
        if (!LoadTrustedPublicKeyPem(pubkey_pem, error_out)) {
            return false;
        }
        std::ifstream gfs(sig_path.c_str(), std::ios::in | std::ios::binary);
        if (!gfs.is_open()) {
            error_out = "Failed to open signature sidecar '" + sig_path + "'";
            return false;
        }
        std::ostringstream goss;
        goss << gfs.rdbuf();
        if (!VerifySha256RsaSignature(pubkey_pem, goss.str(), raw_sha32, error_out)) {
            return false;
        }
    }
    return true;
}

bool EnsureHttpTransportReady(ClientContext &context, const std::string &url,
                              std::string &error_out) {
    DatabaseInstance &db = DatabaseInstance::GetDatabase(context);
    const DBConfigOptions &opts = db.config.options;
    const std::string offline_hint =
        "CALL tenzza_install_engine(local_path := '/path/to/" +
        std::string(TenzzaEngineLibraryFileName()) + "').";

    if (!opts.enable_external_access) {
        error_out = "External network access is disabled (enable_external_access = false). "
                    "Enable external access or install offline via " + offline_hint;
        return false;
    }
    const std::string lower_url = ToLowerAscii(url);
    const bool is_https = StringUtil::StartsWith(lower_url, "https://");
    const bool is_http = StringUtil::StartsWith(lower_url, "http://");
    if (!is_https && !is_http) {
        error_out = "Unsupported engine repository URL scheme (expected https:// or http://): " +
                    url;
        return false;
    }
    if (is_https && !db.ExtensionIsLoaded("httpfs")) {
        if (!opts.autoload_known_extensions) {
            error_out = "HTTPS engine download requires DuckDB's 'httpfs' extension, but "
                        "autoload_known_extensions is disabled. Run 'INSTALL httpfs; LOAD httpfs;' "
                        "or install offline via " + offline_hint;
            return false;
        }
        try {
            ExtensionHelper::AutoLoadExtension(context, "httpfs");
        } catch (const std::exception &ex) {
            error_out = "HTTPS engine download could not load DuckDB's 'httpfs' extension (" +
                        std::string(ex.what()) +
                        "). Run 'INSTALL httpfs; LOAD httpfs;' or install offline via " +
                        offline_hint;
            return false;
        }
        if (!db.ExtensionIsLoaded("httpfs")) {
            error_out = "HTTPS engine download requires DuckDB's 'httpfs' extension. "
                        "Run 'INSTALL httpfs; LOAD httpfs;' or install offline via " + offline_hint;
            return false;
        }
    }
    return true;
}

unique_ptr<HTTPParams> InitInstallerHttpParams(ClientContext &context, const std::string &url) {
    DatabaseInstance &db = DatabaseInstance::GetDatabase(context);
    HTTPUtil &http_util = HTTPUtil::Get(db);
    unique_ptr<HTTPParams> params = http_util.InitializeParameters(context, url);
    // Zero retries so Ctrl-C / context.interrupted cancels immediately without backoff stalls.
    params->retries = 0u;
    params->follow_location = true;
    const char *env_to = std::getenv("TENZZA_DOWNLOAD_TIMEOUT_SEC");
    if (env_to != nullptr && env_to[0] != '\0') {
        char *end = nullptr;
        const unsigned long long parsed = std::strtoull(env_to, &end, 10);
        if (end != nullptr && *end == '\0' && parsed > 0ULL && parsed <= 3600ULL) {
            params->timeout = static_cast<uint64_t>(parsed);
            return params;
        }
    }
    if (params->timeout == 0u || params->timeout > kDefaultDownloadTimeoutSec) {
        params->timeout = kDefaultDownloadTimeoutSec;
    }
    return params;
}

std::string FormatHttpFailureDetail(HTTPStatusCode status, const HTTPResponse *resp) {
    if (status != HTTPStatusCode::INVALID && status != HTTPStatusCode::OK_200) {
        return "HTTP " + std::to_string(static_cast<int>(status));
    }
    if (resp != nullptr && !resp->GetError().empty()) {
        return resp->GetError();
    }
    return "HTTP " + std::to_string(static_cast<int>(status));
}

struct SmallHttpResult {
    bool ok;
    bool not_found;
    bool interrupted;
    std::string body;
    std::string error;
    SmallHttpResult() : ok(false), not_found(false), interrupted(false) {}
};

SmallHttpResult HttpGetSmallBuffer(ClientContext &context, const std::string &url) {
    SmallHttpResult out;
    if (context.interrupted) {
        out.interrupted = true;
        out.error = "Download interrupted";
        return out;
    }
    DatabaseInstance &db = DatabaseInstance::GetDatabase(context);
    HTTPUtil &http_util = HTTPUtil::Get(db);
    unique_ptr<HTTPParams> params = InitInstallerHttpParams(context, url);
    HTTPHeaders headers(db);

    HTTPStatusCode captured_status = HTTPStatusCode::INVALID;
    bool aborted_interrupt = false;
    bool size_exceeded = false;
    std::string body;

    GetRequestInfo req(
        url, headers, *params,
        [&](const HTTPResponse &resp) -> bool {
            captured_status = resp.status;
            if (context.interrupted) {
                aborted_interrupt = true;
                return false;
            }
            if (resp.status != HTTPStatusCode::OK_200) {
                return false;
            }
            body.clear();
            return true;
        },
        [&](const_data_ptr_t data, idx_t len) -> bool {
            if (context.interrupted) {
                aborted_interrupt = true;
                return false;
            }
            if (body.size() + static_cast<size_t>(len) > kMaxSmallHttpResponseBytes) {
                size_exceeded = true;
                return false;
            }
            body.append(reinterpret_cast<const char *>(data), static_cast<size_t>(len));
            return true;
        });
    req.try_request = true;

    try {
        unique_ptr<HTTPResponse> resp = http_util.Request(req);
        if (aborted_interrupt || context.interrupted) {
            out.interrupted = true;
            out.error = "Download interrupted";
            return out;
        }
        const HTTPStatusCode status = (captured_status != HTTPStatusCode::INVALID)
                                          ? captured_status
                                          : (resp ? resp->status : HTTPStatusCode::INVALID);
        if (status == HTTPStatusCode::NotFound_404) {
            out.not_found = true;
            out.error = "HTTP 404 Not Found for " + url;
            return out;
        }
        if (size_exceeded) {
            out.error = "Metadata response exceeded size limit for " + url;
            return out;
        }
        if (!resp || !resp->Success() || status != HTTPStatusCode::OK_200) {
            out.error = "HTTP GET failed for '" + url + "': " +
                        FormatHttpFailureDetail(status, resp.get());
            return out;
        }
        out.ok = true;
        out.body = std::move(body);
        return out;
    } catch (const std::exception &ex) {
        if (aborted_interrupt || context.interrupted) {
            out.interrupted = true;
            out.error = "Download interrupted";
            return out;
        }
        out.error = "HTTP GET exception for '" + url + "': " + std::string(ex.what());
        return out;
    }
}

struct StreamDownloadResult {
    bool ok;
    bool not_found;
    bool interrupted;
    bool announced;
    std::string raw_sha256_32;
    std::string hex_sha256;
    std::string error;
    StreamDownloadResult() : ok(false), not_found(false), interrupted(false), announced(false) {}
};

StreamDownloadResult HttpStreamDownloadToTempFile(ClientContext &context, const std::string &url,
                                                  const std::string &variant_label,
                                                  ScopedTempFile &tmp_gz) {
    StreamDownloadResult out;
    if (context.interrupted) {
        out.interrupted = true;
        out.error = "Download interrupted";
        return out;
    }
    DatabaseInstance &db = DatabaseInstance::GetDatabase(context);
    HTTPUtil &http_util = HTTPUtil::Get(db);
    unique_ptr<HTTPParams> params = InitInstallerHttpParams(context, url);
    HTTPHeaders headers(db);

    const bool quiet = IsQuietEnvEnabled();
    const uint64_t max_compressed = ResolveCappedByteLimit(
        "TENZZA_MAX_COMPRESSED_ENGINE_BYTES", kDefaultMaxCompressedEngineBytes);
    HTTPStatusCode captured_status = HTTPStatusCode::INVALID;
    bool aborted_interrupt = false;
    bool io_failed = false;
    std::string io_err;
    uint64_t received = 0u;
    std::unique_ptr<duckdb_mbedtls::MbedTlsWrapper::SHA256State> sha_state;

    GetRequestInfo req(
        url, headers, *params,
        [&](const HTTPResponse &resp) -> bool {
            captured_status = resp.status;
            if (context.interrupted) {
                aborted_interrupt = true;
                return false;
            }
            if (resp.status != HTTPStatusCode::OK_200) {
                return false;
            }
            uint64_t content_len = 0u;
            if (resp.HasHeader("Content-Length")) {
                const std::string cl = TrimAscii(resp.GetHeaderValue("Content-Length"));
                if (!cl.empty()) {
                    errno = 0;
                    char *end = nullptr;
                    const unsigned long long parsed = std::strtoull(cl.c_str(), &end, 10);
                    if (errno == ERANGE || end == nullptr || *end != '\0' ||
                        !std::isdigit(static_cast<unsigned char>(cl[0]))) {
                        io_failed = true;
                        io_err = "Invalid Content-Length header '" + cl + "'";
                        return false;
                    }
                    content_len = static_cast<uint64_t>(parsed);
                    if (content_len > max_compressed) {
                        io_failed = true;
                        io_err = "Engine archive Content-Length (" + std::to_string(content_len) +
                                 " bytes) exceeds maximum allowed size (" +
                                 std::to_string(max_compressed) + " bytes)";
                        return false;
                    }
                }
            }
            if (::ftruncate(tmp_gz.Fd(), 0) != 0 || ::lseek(tmp_gz.Fd(), 0, SEEK_SET) != 0) {
                io_failed = true;
                io_err = "Failed to reset temp file: " + std::string(std::strerror(errno));
                return false;
            }
            sha_state.reset(new duckdb_mbedtls::MbedTlsWrapper::SHA256State());
            received = 0u;
            if (!quiet && !out.announced) {
                out.announced = true;
                if (content_len > 0u) {
                    std::fprintf(stderr, "[tenzza] Downloading GPU engine (%s, %.1f MB) ... ",
                                 variant_label.c_str(),
                                 static_cast<double>(content_len) / (1024.0 * 1024.0));
                } else {
                    std::fprintf(stderr, "[tenzza] Downloading GPU engine (%s) ... ",
                                 variant_label.c_str());
                }
                std::fflush(stderr);
            }
            return true;
        },
        [&](const_data_ptr_t data, idx_t len) -> bool {
            if (context.interrupted) {
                aborted_interrupt = true;
                return false;
            }
            if (len == 0u) {
                return true;
            }
            const uint64_t chunk_len = static_cast<uint64_t>(len);
            if (chunk_len > max_compressed || received > max_compressed - chunk_len) {
                io_failed = true;
                io_err = "Downloaded engine archive exceeds maximum allowed size (" +
                         std::to_string(max_compressed) + " bytes)";
                return false;
            }
            if (!sha_state) {
                sha_state.reset(new duckdb_mbedtls::MbedTlsWrapper::SHA256State());
            }
            if (!WriteAllFd(tmp_gz.Fd(), data, static_cast<size_t>(len), io_err)) {
                io_failed = true;
                return false;
            }
            sha_state->AddString(
                std::string(reinterpret_cast<const char *>(data), static_cast<size_t>(len)));
            received += chunk_len;
            return true;
        });
    req.try_request = true;

    try {
        unique_ptr<HTTPResponse> resp = http_util.Request(req);
        if (aborted_interrupt || context.interrupted) {
            PrintProgressSuffix(out.announced, "cancelled");
            out.interrupted = true;
            out.error = "Engine download interrupted";
            return out;
        }
        const HTTPStatusCode status = (captured_status != HTTPStatusCode::INVALID)
                                          ? captured_status
                                          : (resp ? resp->status : HTTPStatusCode::INVALID);
        if (status == HTTPStatusCode::NotFound_404) {
            PrintProgressSuffix(out.announced, "not found");
            out.not_found = true;
            out.error = "HTTP 404 Not Found for " + url;
            return out;
        }
        if (io_failed) {
            PrintProgressSuffix(out.announced, "failed");
            out.error = io_err;
            return out;
        }
        if (!resp || !resp->Success() || status != HTTPStatusCode::OK_200 || received == 0u) {
            PrintProgressSuffix(out.announced, "failed");
            out.error = "Failed to download engine archive '" + url + "': " +
                        FormatHttpFailureDetail(status, resp.get());
            return out;
        }
        if (::fsync(tmp_gz.Fd()) != 0) {
            PrintProgressSuffix(out.announced, "failed");
            out.error = "fsync failed on downloaded archive: " + std::string(std::strerror(errno));
            return out;
        }
        tmp_gz.CloseFd();
        if (!sha_state) {
            out.error = "Missing streaming SHA-256 state for downloaded archive";
            return out;
        }
        out.raw_sha256_32 = sha_state->Finalize();
        out.hex_sha256 = BytesToHexLower(out.raw_sha256_32);
        out.ok = true;
        return out;
    } catch (const std::exception &ex) {
        if (aborted_interrupt || context.interrupted) {
            PrintProgressSuffix(out.announced, "cancelled");
            out.interrupted = true;
            out.error = "Engine download interrupted";
            return out;
        }
        PrintProgressSuffix(out.announced, "failed");
        out.error = "Engine download exception for '" + url + "': " + std::string(ex.what());
        return out;
    }
}

bool DownloadAndInstallEngineRemote(ClientContext &context, const GpuHardwareProbeResult &probe,
                                    bool force, std::string &installed_path_out,
                                    std::string &error_out, bool &interrupted_out) {
    interrupted_out = false;
    if (t_in_engine_installer) {
        error_out = "Re-entrant engine installer call skipped";
        return false;
    }
    auto &st = GetInstallerState();
    std::lock_guard<std::mutex> flight_guard(st.flight_mu);
    ScopedInstallerReentrancyGuard reentrancy_guard;

    const std::string cache_dir = ResolveTenzzaEngineCacheDir();
    if (cache_dir.empty() || !EnsureDirectoryRecursive(cache_dir, error_out)) {
        if (error_out.empty()) {
            error_out = "Unable to resolve writable Tenzza engine cache directory";
        }
        return false;
    }
    const std::string target_dir =
        cache_dir + "/" + ExpectedAbiDirSegment() + "/" + probe.canonical_backend;
    if (!EnsureDirectoryRecursive(target_dir, error_out)) {
        return false;
    }
    const std::string target_path = target_dir + "/" + std::string(TenzzaEngineLibraryFileName());

    ScopedPosixFlock flock_guard;
    if (!flock_guard.Acquire(cache_dir + "/.install.lock", &context, error_out, interrupted_out)) {
        return false;
    }
    if (!force && FileExistsNonEmpty(target_path)) {
        installed_path_out = target_path;
        return true;
    }

    std::string release_seg;
    if (!ResolveEngineReleaseSegment(release_seg, error_out)) {
        return false;
    }
    std::string pubkey_pem;
    if (!LoadTrustedPublicKeyPem(pubkey_pem, error_out)) {
        return false;
    }
    const std::string base_url = ResolveEngineRepoBaseUrl();
    if (!EnsureHttpTransportReady(context, base_url, error_out)) {
        return false;
    }

    const std::string abi_seg = ExpectedAbiDirSegment();
    const std::string platform_seg = CurrentPlatformSegment();
    const std::string gz_name = std::string(TenzzaEngineLibraryFileName()) + ".gz";

    std::vector<std::string> variants = probe.remote_variants;
    if (variants.empty()) {
        variants.push_back(probe.canonical_backend == "cuda" ? "cuda12-fatbin"
                                                             : probe.canonical_backend);
    }

    std::string last_error;
    for (size_t i = 0; i < variants.size(); ++i) {
        const std::string &variant = variants[i];
        const std::string prefix = base_url + "/engines/" + release_seg + "/" + abi_seg + "/" +
                                   platform_seg + "/" + variant + "/";

        // 1. Fetch 256-byte RSA-2048 signature first (avoids downloading payload on 404 variant miss).
        const SmallHttpResult sig_res = HttpGetSmallBuffer(context, prefix + gz_name + ".sig");
        if (sig_res.interrupted) {
            interrupted_out = true;
            error_out = sig_res.error;
            return false;
        }
        if (sig_res.not_found) {
            last_error = sig_res.error;
            continue;
        }
        if (!sig_res.ok) {
            error_out = sig_res.error;
            return false;
        }
        if (sig_res.body.size() != kSignatureSizeBytes) {
            error_out = "Invalid RSA-2048 signature size: expected 256, got " +
                        std::to_string(sig_res.body.size());
            return false;
        }

        // 2. Fetch .gz.sha256 sidecar.
        const SmallHttpResult sha_res = HttpGetSmallBuffer(context, prefix + gz_name + ".sha256");
        if (sha_res.interrupted) {
            interrupted_out = true;
            error_out = sha_res.error;
            return false;
        }
        if (!sha_res.ok) {
            error_out = sha_res.error;
            return false;
        }
        std::string expected_sha_hex;
        if (!ParseExpectedSha256Hex(sha_res.body, expected_sha_hex)) {
            error_out = "Malformed SHA-256 checksum sidecar";
            return false;
        }

        // 3. Stream-download .gz wire bytes while hashing SHA-256.
        ScopedTempFile tmp_gz;
        if (!tmp_gz.Create(target_dir, ".gz.tmp", error_out)) {
            return false;
        }
        const StreamDownloadResult dl_res =
            HttpStreamDownloadToTempFile(context, prefix + gz_name, variant, tmp_gz);
        if (dl_res.interrupted) {
            interrupted_out = true;
            error_out = dl_res.error;
            return false;
        }
        if (!dl_res.ok) {
            error_out = dl_res.error;
            return false;
        }

        // 4. Verify SHA-256 AND RSA-2048 signature BEFORE decompression or dlopen()!
        if (dl_res.hex_sha256 != expected_sha_hex) {
            PrintProgressSuffix(dl_res.announced, "checksum mismatch");
            error_out = "SHA-256 checksum mismatch: expected " + expected_sha_hex + ", got " +
                        dl_res.hex_sha256;
            return false;
        }
        if (!VerifySha256RsaSignature(pubkey_pem, sig_res.body, dl_res.raw_sha256_32, error_out)) {
            PrintProgressSuffix(dl_res.announced, "signature verification failed");
            return false;
        }

        // 5. Stream-decompress verified .gz and atomically rename into cache target.
        if (!StreamDecompressGzipFile(tmp_gz.Path(), target_dir, target_path, &context, error_out,
                                      interrupted_out)) {
            PrintProgressSuffix(dl_res.announced, interrupted_out ? "cancelled" : "decompress failed");
            return false;
        }
        tmp_gz.RemoveNow();
        PrintProgressSuffix(dl_res.announced, "done");
        installed_path_out = target_path;
        return true;
    }

    error_out = last_error.empty()
                    ? ("No matching GPU engine artifact found for backend '" +
                       probe.canonical_backend + "'")
                    : last_error;
    return false;
}

bool TryActivateInstalledEngineInSession() {
    ResetFailedEngineLoaders();
    if (!IsEngineRuntimeReady()) {
        return false;
    }
    CacheEngineDeviceInfoIfLoaded(0);
    string warm_err;
    (void)NativeEngineBackend::WarmFastScan(0, warm_err);
    return true;
}

#endif // !TENZZA_EMBEDDED_ENGINE

bool TryResolveRequestedDeviceId(const string &norm_device, int32_t &dev_id_out) {
    dev_id_out = 0;
    if (norm_device == "cpu") {
        return false;
    }
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    int32_t count = 0;
    if (api.device_count == nullptr || api.device_count(&count) != 0 || count <= 0) {
        return false;
    }
    if (norm_device == "auto" || norm_device == "gpu") {
        dev_id_out = 0;
        return true;
    }
    const size_t colon = norm_device.find(':');
    if (colon == string::npos || colon + 1u >= norm_device.size()) {
        return false;
    }
    char *end = nullptr;
    const long parsed = std::strtol(norm_device.c_str() + colon + 1u, &end, 10);
    if (end == nullptr || *end != '\0' || parsed < 0 || parsed >= count) {
        return false;
    }
    dev_id_out = static_cast<int32_t>(parsed);
    return true;
}

std::string FormatSupportCodeForEngineInfo(TenzzaSupportCode code) {
    switch (code) {
    case TenzzaSupportCode::SUPPORTED: return "READY";
    case TenzzaSupportCode::NO_GPU_DEVICE: return "NO_GPU_DEVICE";
    case TenzzaSupportCode::ENGINE_NOT_INSTALLED: return "ENGINE_NOT_INSTALLED";
    case TenzzaSupportCode::ENGINE_DOWNLOAD_FAILED: return "ENGINE_DOWNLOAD_FAILED";
    case TenzzaSupportCode::ENGINE_ABI_MISMATCH: return "ENGINE_ABI_MISMATCH";
    case TenzzaSupportCode::DRIVER_UNSUPPORTED: return "DRIVER_UNSUPPORTED";
    default: return "UNPROBED";
    }
}

std::string FormatLoadStateForEngineInfo(EngineLoadState state) {
    switch (state) {
    case EngineLoadState::LOADED: return "READY";
    case EngineLoadState::NO_GPU_DEVICE: return "NO_GPU_DEVICE";
    case EngineLoadState::ENGINE_NOT_INSTALLED: return "ENGINE_NOT_INSTALLED";
    case EngineLoadState::ENGINE_ABI_MISMATCH: return "ENGINE_ABI_MISMATCH";
    case EngineLoadState::DRIVER_UNSUPPORTED: return "DRIVER_UNSUPPORTED";
    case EngineLoadState::ENGINE_DOWNLOAD_FAILED: return "ENGINE_DOWNLOAD_FAILED";
    default: return "UNPROBED";
    }
}

std::string BuildInstallHint(const std::string &engine_mode, const std::string &readiness_code,
                             const std::string &last_message) {
    if (readiness_code == "READY" || (engine_mode == "embedded" && readiness_code == "UNPROBED")) {
        return std::string();
    }
    if (readiness_code == "NO_GPU_DEVICE") {
        return "No compatible GPU detected; running on DuckDB CPU.";
    }
    if (readiness_code == "DRIVER_UNSUPPORTED") {
        return !last_message.empty()
                   ? last_message
                   : "Upgrade GPU driver (NVIDIA CUDA >= 12.0 or AMD ROCm gfx90a/gfx942/gfx1100).";
    }
    if (readiness_code == "ENGINE_ABI_MISMATCH") {
        return "Reinstall matching v" + ExpectedAbiVersionString() +
               " engine via CALL tenzza_install_engine(force := true).";
    }
    if (readiness_code == "ENGINE_DOWNLOAD_FAILED") {
        return !last_message.empty()
                   ? last_message
                   : ("Retry CALL tenzza_install_engine() or install offline via "
                      "CALL tenzza_install_engine(local_path := '/path/to/" +
                      std::string(TenzzaEngineLibraryFileName()) + "').");
    }
    if (readiness_code == "ENGINE_NOT_INSTALLED" || engine_mode == "not_installed") {
        return "Run CALL tenzza_install_engine() or CALL tenzza_install_engine(local_path := '/path/to/" +
               std::string(TenzzaEngineLibraryFileName()) + "'), or set TENZZA_ENGINE_LIBRARY.";
    }
    return std::string();
}

// =========================================================================
// SQL Table Function: CALL tenzza_install_engine(...)
// =========================================================================

struct TenzzaInstallEngineBindData : public TableFunctionData {
    std::string backend;
    std::string local_path;
    bool has_local_path;
    bool force;
    bool verify_checksum;
    TenzzaInstallEngineBindData()
        : backend("auto"), has_local_path(false), force(false), verify_checksum(true) {}
};

struct TenzzaInstallEngineGlobalState : public GlobalTableFunctionState {
    bool finished;
    TenzzaInstallEngineGlobalState() : finished(false) {}
};

unique_ptr<FunctionData> TenzzaInstallEngineBind(ClientContext & /*context*/,
                                                 TableFunctionBindInput &input,
                                                 vector<LogicalType> &return_types,
                                                 vector<string> &names) {
    auto bind = make_uniq<TenzzaInstallEngineBindData>();
    auto it_backend = input.named_parameters.find("backend");
    if (it_backend != input.named_parameters.end() && !it_backend->second.IsNull()) {
        bind->backend = ToLowerAscii(TrimAscii(it_backend->second.ToString()));
    }
    if (bind->backend != "auto" && bind->backend != "cuda" && bind->backend != "rocm" &&
        bind->backend != "metal") {
        throw InvalidInputException(
            "invalid backend '%s' for tenzza_install_engine; expected auto, cuda, rocm, or metal",
            bind->backend);
    }
    auto it_local = input.named_parameters.find("local_path");
    if (it_local != input.named_parameters.end() && !it_local->second.IsNull()) {
        bind->local_path = TrimAscii(it_local->second.ToString());
        bind->has_local_path = !bind->local_path.empty();
    }
    auto it_force = input.named_parameters.find("force");
    if (it_force != input.named_parameters.end() && !it_force->second.IsNull()) {
        bind->force = BooleanValue::Get(it_force->second);
    }
    auto it_verify = input.named_parameters.find("verify_checksum");
    if (it_verify != input.named_parameters.end() && !it_verify->second.IsNull()) {
        bind->verify_checksum = BooleanValue::Get(it_verify->second);
    }
    if (!bind->has_local_path && !bind->verify_checksum) {
        throw InvalidInputException(
            "tenzza_install_engine: verify_checksum := false is only permitted with local_path; "
            "remote downloads always enforce SHA-256 and RSA-2048 signature verification");
    }
    return_types = {LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR,
                    LogicalType::VARCHAR, LogicalType::BOOLEAN};
    names = {"status", "backend", "abi_version", "installed_path", "active_in_session"};
    return unique_ptr<FunctionData>(bind.release());
}

unique_ptr<GlobalTableFunctionState> TenzzaInstallEngineInit(ClientContext & /*context*/,
                                                             TableFunctionInitInput & /*input*/) {
    return make_uniq<TenzzaInstallEngineGlobalState>();
}

void EmitInstallRow(DataChunk &output, const std::string &status, const std::string &backend,
                    const std::string &abi_ver, const std::string &installed_path,
                    bool active_in_session) {
    output.SetCardinality(1);
    output.SetValue(0, 0, Value(status));
    output.SetValue(1, 0, Value(backend));
    output.SetValue(2, 0, Value(abi_ver));
    output.SetValue(3, 0, Value(installed_path));
    output.SetValue(4, 0, Value::BOOLEAN(active_in_session));
}

void TenzzaInstallEngineFunction(ClientContext &context, TableFunctionInput &input,
                                 DataChunk &output) {
    auto &gstate = input.global_state->Cast<TenzzaInstallEngineGlobalState>();
    if (gstate.finished) {
        return;
    }
    gstate.finished = true;

    const auto &bind = input.bind_data->Cast<TenzzaInstallEngineBindData>();
    const std::string abi_ver = ExpectedAbiVersionString();
    ClearSessionDownloadLatch(context);

#ifdef TENZZA_EMBEDDED_ENGINE
    std::string emb_backend = (bind.backend == "auto") ? PassivePlatformBackendGuess() : bind.backend;
    if (emb_backend == "none") {
        emb_backend = "embedded";
    }
    EmitInstallRow(output, "ALREADY_EMBEDDED", emb_backend, abi_ver, "<embedded>", true);
    return;
#else
    const bool already_loaded =
        NativeEngineBackend::IsEngineLoadedNow() || IsAnalyticalEngineLoadedNow();

    GpuHardwareProbeResult probe;
    if (bind.backend == "auto") {
        probe = ProbeGpuHardware();
        if (!bind.has_local_path) {
            if (probe.status == GpuProbeStatus::NO_GPU_DEVICE) {
                RecordReadinessSnapshot(TenzzaSupportCode::NO_GPU_DEVICE, "none", probe.detail);
                EmitInstallRow(output, "NO_GPU_DEVICE", "", abi_ver, "", false);
                return;
            }
            if (probe.status == GpuProbeStatus::DRIVER_UNSUPPORTED) {
                RecordReadinessSnapshot(TenzzaSupportCode::DRIVER_UNSUPPORTED,
                                        probe.canonical_backend, probe.detail);
                throw IOException("tenzza_install_engine: %s", probe.detail);
            }
        } else if (probe.canonical_backend.empty()) {
            const std::string guess = PassivePlatformBackendGuess();
            probe.canonical_backend = (guess != "none") ? guess : "cuda";
        }
    } else {
        probe.canonical_backend = bind.backend;
        if (!bind.has_local_path) {
            const GpuHardwareProbeResult live = ProbeGpuHardware();
            if (live.status == GpuProbeStatus::READY && live.canonical_backend == bind.backend) {
                probe = live;
            } else {
                probe.status = GpuProbeStatus::READY;
                probe.remote_variants.push_back(bind.backend == "cuda" ? "cuda12-fatbin"
                                                                       : bind.backend);
            }
        }
    }

    const std::string cache_dir = ResolveTenzzaEngineCacheDir();
    std::string err;
    if (cache_dir.empty()) {
        throw IOException("tenzza_install_engine: unable to resolve safe writable cache directory");
    }
    if (!EnsureDirectoryRecursive(cache_dir, err)) {
        throw IOException("tenzza_install_engine: %s", err);
    }
    const std::string target_dir =
        cache_dir + "/" + ExpectedAbiDirSegment() + "/" + probe.canonical_backend;
    if (!EnsureDirectoryRecursive(target_dir, err)) {
        throw IOException("tenzza_install_engine: %s", err);
    }
    const std::string target_path = target_dir + "/" + std::string(TenzzaEngineLibraryFileName());

    if (!bind.force) {
        if (already_loaded) {
            const std::string loaded_path = GetLoadedEngineLibraryPath();
            EmitInstallRow(output, "ALREADY_INSTALLED", probe.canonical_backend, abi_ver,
                           loaded_path.empty() ? target_path : loaded_path, true);
            return;
        }
        if (FileExistsNonEmpty(target_path)) {
            const bool active = TryActivateInstalledEngineInSession();
            if (active) {
                RecordReadinessSnapshot(TenzzaSupportCode::SUPPORTED, probe.canonical_backend,
                                        "engine ready");
            }
            EmitInstallRow(output, "ALREADY_INSTALLED", probe.canonical_backend, abi_ver,
                           target_path, active);
            return;
        }
    }

    std::string installed_path;
    if (bind.has_local_path) {
        // Offline local_path install: ZERO network I/O.
        if (!FileExistsNonEmpty(bind.local_path)) {
            throw IOException("tenzza_install_engine: local_path missing or unreadable: %s",
                              bind.local_path);
        }
        bool is_gzip = false;
        if (!ValidateBinaryMagicHeader(bind.local_path, is_gzip, err)) {
            throw IOException("tenzza_install_engine: %s", err);
        }
        if (bind.verify_checksum && !VerifyOptionalLocalSidecars(bind.local_path, err)) {
            throw IOException("tenzza_install_engine: %s", err);
        }
        if (t_in_engine_installer) {
            throw IOException("tenzza_install_engine: re-entrant installer invocation");
        }
        auto &st = GetInstallerState();
        std::lock_guard<std::mutex> flight_guard(st.flight_mu);
        ScopedInstallerReentrancyGuard reentrancy_guard;
        ScopedPosixFlock flock_guard;
        bool interrupted = false;
        if (!flock_guard.Acquire(cache_dir + "/.install.lock", &context, err, interrupted)) {
            if (interrupted) {
                throw InterruptException();
            }
            throw IOException("tenzza_install_engine: %s", err);
        }
        const bool ok = is_gzip
                            ? StreamDecompressGzipFile(bind.local_path, target_dir, target_path,
                                                       &context, err, interrupted)
                            : AtomicCopyFile(bind.local_path, target_dir, target_path, err);
        if (!ok) {
            if (interrupted) {
                throw InterruptException();
            }
            throw IOException("tenzza_install_engine: %s", err);
        }
        installed_path = target_path;
    } else {
        bool interrupted = false;
        if (!DownloadAndInstallEngineRemote(context, probe, bind.force, installed_path, err,
                                            interrupted)) {
            if (interrupted) {
                throw InterruptException();
            }
            RecordReadinessSnapshot(TenzzaSupportCode::ENGINE_DOWNLOAD_FAILED,
                                    probe.canonical_backend, err);
            throw IOException("tenzza_install_engine: %s", err);
        }
    }

    if (already_loaded) {
        // NEVER call dlclose() on an already-loaded CUDA/HIP shared library!
        RecordReadinessSnapshot(TenzzaSupportCode::SUPPORTED, probe.canonical_backend,
                                "new engine installed; restart required to activate");
        EmitInstallRow(output, "INSTALLED_RESTART_REQUIRED", probe.canonical_backend, abi_ver,
                       installed_path, false);
        return;
    }

    const bool active = TryActivateInstalledEngineInSession();
    const EngineLoadDiagnostics diag = GetEngineLoadDiagnostics();
    if (!active && diag.state == EngineLoadState::ENGINE_ABI_MISMATCH) {
        RecordReadinessSnapshot(TenzzaSupportCode::ENGINE_ABI_MISMATCH, probe.canonical_backend,
                                diag.error_message);
        throw IOException("tenzza_install_engine: %s", diag.error_message);
    }
    if (active) {
        RecordReadinessSnapshot(TenzzaSupportCode::SUPPORTED, probe.canonical_backend,
                                "engine installed and active in session");
    }
    EmitInstallRow(output, "INSTALLED", probe.canonical_backend, abi_ver, installed_path, active);
#endif
}

// =========================================================================
// SQL Table Function: SELECT * FROM tenzza_engine_info() (10 columns, observer-safe)
// =========================================================================

struct TenzzaEngineInfoBindData : public TableFunctionData {};
struct TenzzaEngineInfoGlobalState : public GlobalTableFunctionState {
    bool finished;
    TenzzaEngineInfoGlobalState() : finished(false) {}
};

unique_ptr<FunctionData> TenzzaEngineInfoBind(ClientContext & /*context*/,
                                              TableFunctionBindInput & /*input*/,
                                              vector<LogicalType> &return_types,
                                              vector<string> &names) {
    return_types = {
        LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::BOOLEAN,
        LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR,
        LogicalType::UBIGINT, LogicalType::VARCHAR,
    };
    names = {
        "engine_mode", "backend", "readiness_code", "engine_loaded", "engine_path",
        "expected_abi", "loaded_abi", "device_name", "total_vram_bytes", "install_hint",
    };
    return make_uniq<TenzzaEngineInfoBindData>();
}

unique_ptr<GlobalTableFunctionState> TenzzaEngineInfoInit(ClientContext & /*context*/,
                                                          TableFunctionInitInput & /*input*/) {
    return make_uniq<TenzzaEngineInfoGlobalState>();
}

void TenzzaEngineInfoFunction(ClientContext & /*context*/, TableFunctionInput &input,
                              DataChunk &output) {
    auto &gstate = input.global_state->Cast<TenzzaEngineInfoGlobalState>();
    if (gstate.finished) {
        return;
    }
    gstate.finished = true;

    const bool embedded = IsEmbeddedEngineBuild();
    const bool engine_loaded = NativeEngineBackend::IsEngineLoadedNow() ||
                               IsAnalyticalEngineLoadedNow() ||
                               IsPrimitivesEngineLoadedNow() ||
                               IsStringExprEngineLoadedNow();
    const bool gpu_ready_now =
        NativeEngineBackend::IsFastScanReadyNow() || IsAnalyticalGpuAvailableNow();
    const EngineLoadDiagnostics diag = GetEngineLoadDiagnostics();

    bool has_last_readiness = false;
    TenzzaSupportCode last_code = TenzzaSupportCode::NOT_EVALUATED;
    std::string last_backend;
    std::string last_message;
    {
        auto &st = GetInstallerState();
        std::lock_guard<std::mutex> guard(st.info_mu);
        has_last_readiness = st.has_last_readiness;
        last_code = st.last_readiness_code;
        last_backend = st.last_readiness_backend;
        last_message = st.last_readiness_message;
    }

    std::string engine_mode;
    std::string engine_path;
    if (embedded) {
        engine_mode = "embedded";
        engine_path = "<embedded>";
    } else if (engine_loaded) {
        engine_mode = "sidecar";
        engine_path = diag.loaded_path;
    } else {
        const std::string local_found = FindExistingLocalEngineLibrary();
        engine_mode = local_found.empty() ? "not_installed" : "sidecar";
        engine_path = local_found;
    }

    std::string backend = diag.has_device_info ? BackendKindToName(diag.backend_kind) : std::string();
    if (backend.empty()) {
        backend = !last_backend.empty() ? last_backend : PassivePlatformBackendGuess();
    }

    std::string readiness_code;
    if (engine_loaded && gpu_ready_now) {
        readiness_code = "READY";
    } else if (has_last_readiness && last_code != TenzzaSupportCode::NOT_EVALUATED) {
        readiness_code = FormatSupportCodeForEngineInfo(last_code);
    } else if (diag.state != EngineLoadState::UNPROBED) {
        readiness_code = FormatLoadStateForEngineInfo(diag.state);
    } else {
        readiness_code = "UNPROBED";
    }

    const std::string expected_abi = ExpectedAbiVersionString();
    std::string loaded_abi;
    if (diag.loaded_abi_major != 0u) {
        loaded_abi = std::to_string(diag.loaded_abi_major) + "." +
                     std::to_string(diag.loaded_abi_minor);
    }

    const std::string effective_msg = !last_message.empty() ? last_message : diag.error_message;
    output.SetCardinality(1);
    output.SetValue(0, 0, Value(engine_mode));
    output.SetValue(1, 0, Value(backend));
    output.SetValue(2, 0, Value(readiness_code));
    output.SetValue(3, 0, Value::BOOLEAN(engine_loaded));
    output.SetValue(4, 0, Value(engine_path));
    output.SetValue(5, 0, Value(expected_abi));
    output.SetValue(6, 0, Value(loaded_abi));
    output.SetValue(7, 0, Value(diag.has_device_info ? diag.device_name : std::string()));
    output.SetValue(8, 0, Value::UBIGINT(diag.has_device_info ? diag.total_vram_bytes : 0u));
    output.SetValue(9, 0, Value(BuildInstallHint(engine_mode, readiness_code, effective_msg)));
}

#endif // defined(__linux__) || defined(__APPLE__)

} // namespace

bool IsEngineInstallerActiveOnCurrentThread() {
    return t_in_engine_installer;
}

GpuHardwareProbeResult ProbeGpuHardware() {
    GpuHardwareProbeResult out;
    const char *sim_env = std::getenv("TENZZA_SIMULATE_GPU_PROBE");
    if (sim_env != nullptr && sim_env[0] != '\0') {
        const std::string sim = ToLowerAscii(TrimAscii(std::string(sim_env)));
        if (sim == "none" || sim == "cpu") {
            out.status = GpuProbeStatus::NO_GPU_DEVICE;
            out.detail = "No compatible GPU hardware detected";
            return out;
        }
        if (sim == "old_driver") {
            out.status = GpuProbeStatus::DRIVER_UNSUPPORTED;
            out.canonical_backend = "cuda";
            out.driver_version = 11040;
            out.detail = "NVIDIA CUDA driver 11.4 is below minimum required CUDA 12.0 driver";
            return out;
        }
        if (sim == "unsupported_rocm_igpu") {
            out.status = GpuProbeStatus::DRIVER_UNSUPPORTED;
            out.canonical_backend = "rocm";
            out.arch_tag = "gfx1035";
            out.detail = "AMD ROCm GPU architecture 'gfx1035' is not in supported architectures "
                         "{gfx90a, gfx942, gfx1100}";
            return out;
        }
    }
#if defined(__APPLE__)
#if defined(__aarch64__) || defined(__arm64__)
    out.status = GpuProbeStatus::READY;
    out.canonical_backend = "metal";
    out.arch_tag = "metal";
    out.remote_variants.push_back("metal");
    return out;
#else
    out.status = GpuProbeStatus::NO_GPU_DEVICE;
    out.detail = "Apple Metal GPU acceleration requires Apple Silicon (arm64)";
    return out;
#endif
#elif defined(__linux__)
    if (TryProbeNvidiaCuda(out) || TryProbeAmdRocm(out)) {
        return out;
    }
    out.status = GpuProbeStatus::NO_GPU_DEVICE;
    out.detail = "No compatible NVIDIA CUDA 12+ or AMD ROCm GPU detected";
    return out;
#else
    out.status = GpuProbeStatus::NO_GPU_DEVICE;
    out.detail = "GPU acceleration is unavailable on this operating system";
    return out;
#endif
}

bool EnsureEngineReady(ClientContext &context, const string &norm_device, bool allow_auto_download,
                       int32_t &gpu_dev_id_out, EngineReadinessResult &readiness_out) {
    gpu_dev_id_out = 0;
    readiness_out = EngineReadinessResult();

    if (norm_device == "cpu") {
        readiness_out.code = TenzzaSupportCode::BACKEND_UNAVAILABLE;
        readiness_out.message = "requested GPU device is unavailable (cpu)";
        return false;
    }
    if (t_in_engine_installer) {
        readiness_out.code = TenzzaSupportCode::ENGINE_NOT_INSTALLED;
        readiness_out.message = "engine installer active on current thread";
        return false;
    }

#if defined(__linux__) || defined(__APPLE__)
    const char *sim_env = std::getenv("TENZZA_SIMULATE_GPU_PROBE");
    if (sim_env != nullptr && sim_env[0] != '\0') {
        const GpuHardwareProbeResult sim_probe = ProbeGpuHardware();
        if (sim_probe.status != GpuProbeStatus::READY) {
            readiness_out.code = (sim_probe.status == GpuProbeStatus::DRIVER_UNSUPPORTED)
                                     ? TenzzaSupportCode::DRIVER_UNSUPPORTED
                                     : TenzzaSupportCode::NO_GPU_DEVICE;
            readiness_out.backend =
                sim_probe.canonical_backend.empty() ? "none" : sim_probe.canonical_backend;
            readiness_out.message = sim_probe.detail;
            RecordReadinessSnapshot(readiness_out.code, readiness_out.backend,
                                    readiness_out.message);
            return false;
        }
    }

    if (IsAnalyticalEngineLoadedNow() && IsAnalyticalGpuAvailableNow()) {
        if (TryResolveRequestedDeviceId(norm_device, gpu_dev_id_out)) {
            CacheEngineDeviceInfoIfLoaded(gpu_dev_id_out);
            readiness_out.ready = true;
            readiness_out.code = TenzzaSupportCode::SUPPORTED;
            readiness_out.installed_path = GetLoadedEngineLibraryPath();
            return true;
        }
        readiness_out.code = TenzzaSupportCode::NO_GPU_DEVICE;
        readiness_out.message = "requested GPU device index is out of range (" + norm_device + ")";
        return false;
    }

#ifdef TENZZA_EMBEDDED_ENGINE
    (void)context;
    (void)allow_auto_download;
    if (IsEngineRuntimeReady()) {
        if (TryResolveRequestedDeviceId(norm_device, gpu_dev_id_out)) {
            CacheEngineDeviceInfoIfLoaded(gpu_dev_id_out);
            readiness_out.ready = true;
            readiness_out.code = TenzzaSupportCode::SUPPORTED;
            readiness_out.installed_path = "<embedded>";
            RecordReadinessSnapshot(TenzzaSupportCode::SUPPORTED, PassivePlatformBackendGuess(),
                                    "embedded engine ready");
            return true;
        }
        readiness_out.code = TenzzaSupportCode::NO_GPU_DEVICE;
        readiness_out.message = "requested GPU device index is out of range (" + norm_device + ")";
        RecordReadinessSnapshot(readiness_out.code, PassivePlatformBackendGuess(),
                                readiness_out.message);
        return false;
    }
    const EngineLoadDiagnostics emb_diag = GetEngineLoadDiagnostics();
    if (emb_diag.state == EngineLoadState::ENGINE_ABI_MISMATCH) {
        readiness_out.code = TenzzaSupportCode::ENGINE_ABI_MISMATCH;
        readiness_out.message = emb_diag.error_message;
    } else {
        const GpuHardwareProbeResult hw_probe = ProbeGpuHardware();
        readiness_out.code = (hw_probe.status == GpuProbeStatus::DRIVER_UNSUPPORTED)
                                 ? TenzzaSupportCode::DRIVER_UNSUPPORTED
                                 : TenzzaSupportCode::NO_GPU_DEVICE;
        readiness_out.message = !hw_probe.detail.empty()
                                    ? hw_probe.detail
                                    : ("no GPU hardware device detected (" + norm_device + ")");
    }
    RecordReadinessSnapshot(readiness_out.code, PassivePlatformBackendGuess(), readiness_out.message);
    return false;
#else
    const char *explicit_env = std::getenv("TENZZA_ENGINE_LIBRARY");
    const bool has_explicit_env = (explicit_env != nullptr && explicit_env[0] != '\0');
    const std::string existing_local =
        has_explicit_env ? std::string(explicit_env) : FindExistingLocalEngineLibrary();

    if (has_explicit_env || !existing_local.empty()) {
        if (IsEngineRuntimeReady()) {
            if (TryResolveRequestedDeviceId(norm_device, gpu_dev_id_out)) {
                CacheEngineDeviceInfoIfLoaded(gpu_dev_id_out);
                readiness_out.ready = true;
                readiness_out.code = TenzzaSupportCode::SUPPORTED;
                readiness_out.installed_path = GetLoadedEngineLibraryPath();
                RecordReadinessSnapshot(TenzzaSupportCode::SUPPORTED, PassivePlatformBackendGuess(),
                                        "engine ready");
                return true;
            }
            readiness_out.code = TenzzaSupportCode::NO_GPU_DEVICE;
            readiness_out.message =
                "requested GPU device index is out of range (" + norm_device + ")";
            RecordReadinessSnapshot(readiness_out.code, PassivePlatformBackendGuess(),
                                    readiness_out.message);
            return false;
        }
        const EngineLoadDiagnostics diag = GetEngineLoadDiagnostics();
        if (diag.state == EngineLoadState::ENGINE_ABI_MISMATCH) {
            readiness_out.code = TenzzaSupportCode::ENGINE_ABI_MISMATCH;
            readiness_out.message = diag.error_message;
        } else if (diag.library_loaded) {
            if (!GetNativeAnalyticalApi().HasAllNativeAnalyticalSymbols()) {
                readiness_out.code = TenzzaSupportCode::ENGINE_ABI_MISMATCH;
                readiness_out.message =
                    "loaded engine library is missing required analytical ABI symbols";
            } else if (!has_explicit_env &&
                       ProbeGpuHardware().status == GpuProbeStatus::NO_GPU_DEVICE) {
                // Keep !has_explicit_env because S1's test_native_load_defaults.py explicitly
                // sets TENZZA_ENGINE_LIBRARY + CUDA_VISIBLE_DEVICES="" and asserts DRIVER_UNSUPPORTED.
                readiness_out.code = TenzzaSupportCode::NO_GPU_DEVICE;
                readiness_out.message = "no compatible GPU hardware detected (" + norm_device + ")";
            } else {
                readiness_out.code = TenzzaSupportCode::DRIVER_UNSUPPORTED;
                readiness_out.message = !diag.error_message.empty()
                                            ? diag.error_message
                                            : ("GPU driver or device probe failed (" + norm_device +
                                               ")");
            }
        } else if (!HasAnyPassiveGpuDeviceNode()) {
            readiness_out.code = TenzzaSupportCode::NO_GPU_DEVICE;
            readiness_out.message = "no GPU hardware device detected (" + norm_device + ")";
        } else {
            readiness_out.code = TenzzaSupportCode::ENGINE_NOT_INSTALLED;
            if (has_explicit_env && !diag.error_message.empty()) {
                readiness_out.message = diag.error_message;
            } else {
                readiness_out.message = string("GPU device detected, but ") +
                                        TenzzaEngineLibraryFileName() + " is not installed (" +
                                        norm_device + ")";
            }
            if (!allow_auto_download) {
                readiness_out.message += " (auto-download disabled)";
            }
        }
        RecordReadinessSnapshot(readiness_out.code, PassivePlatformBackendGuess(),
                                readiness_out.message);
        return false;
    }

    // Cold cache (no local sidecar library): probe GPU hardware strictly BEFORE any network I/O.
    const GpuHardwareProbeResult probe = ProbeGpuHardware();
    if (probe.status != GpuProbeStatus::READY) {
        readiness_out.code = (probe.status == GpuProbeStatus::DRIVER_UNSUPPORTED)
                                 ? TenzzaSupportCode::DRIVER_UNSUPPORTED
                                 : TenzzaSupportCode::NO_GPU_DEVICE;
        readiness_out.backend = probe.canonical_backend.empty() ? "none" : probe.canonical_backend;
        readiness_out.message = probe.detail;
        RecordReadinessSnapshot(readiness_out.code, readiness_out.backend, readiness_out.message);
        return false;
    }
    if (!allow_auto_download) {
        readiness_out.code = TenzzaSupportCode::ENGINE_NOT_INSTALLED;
        readiness_out.backend = probe.canonical_backend;
        readiness_out.message = "GPU detected (" + probe.canonical_backend + "), but " +
                                std::string(TenzzaEngineLibraryFileName()) +
                                " is missing (auto-download disabled). Run "
                                "CALL tenzza_install_engine(local_path := ...) or set "
                                "TENZZA_ENGINE_LIBRARY.";
        RecordReadinessSnapshot(readiness_out.code, probe.canonical_backend, readiness_out.message);
        return false;
    }

    std::string latched_error;
    if (TryGetSessionDownloadLatch(context, latched_error)) {
        readiness_out.code = TenzzaSupportCode::ENGINE_DOWNLOAD_FAILED;
        readiness_out.backend = probe.canonical_backend;
        readiness_out.message = latched_error;
        RecordReadinessSnapshot(readiness_out.code, probe.canonical_backend, readiness_out.message);
        return false;
    }

    std::string installed_path;
    std::string download_error;
    bool interrupted = false;
    if (!DownloadAndInstallEngineRemote(context, probe, false, installed_path, download_error,
                                        interrupted)) {
        if (interrupted) {
            throw InterruptException();
        }
        SetSessionDownloadLatch(context, download_error);
        readiness_out.code = TenzzaSupportCode::ENGINE_DOWNLOAD_FAILED;
        readiness_out.backend = probe.canonical_backend;
        readiness_out.message = download_error;
        RecordReadinessSnapshot(readiness_out.code, probe.canonical_backend, readiness_out.message);
        return false;
    }

    ResetFailedEngineLoaders();
    if (IsEngineRuntimeReady()) {
        if (TryResolveRequestedDeviceId(norm_device, gpu_dev_id_out)) {
            CacheEngineDeviceInfoIfLoaded(gpu_dev_id_out);
            string warm_err;
            (void)NativeEngineBackend::WarmFastScan(gpu_dev_id_out, warm_err);
            readiness_out.ready = true;
            readiness_out.code = TenzzaSupportCode::SUPPORTED;
            readiness_out.backend = probe.canonical_backend;
            readiness_out.installed_path = installed_path;
            RecordReadinessSnapshot(TenzzaSupportCode::SUPPORTED, probe.canonical_backend,
                                    "engine ready");
            return true;
        }
        readiness_out.code = TenzzaSupportCode::NO_GPU_DEVICE;
        readiness_out.backend = probe.canonical_backend;
        readiness_out.message = "requested GPU device index is out of range (" + norm_device + ")";
        RecordReadinessSnapshot(readiness_out.code, probe.canonical_backend, readiness_out.message);
        return false;
    }

    const EngineLoadDiagnostics post_diag = GetEngineLoadDiagnostics();
    if (post_diag.state == EngineLoadState::ENGINE_ABI_MISMATCH) {
        readiness_out.code = TenzzaSupportCode::ENGINE_ABI_MISMATCH;
        readiness_out.message = post_diag.error_message;
    } else if (post_diag.library_loaded) {
        readiness_out.code = TenzzaSupportCode::DRIVER_UNSUPPORTED;
        readiness_out.message = !post_diag.error_message.empty()
                                    ? post_diag.error_message
                                    : "installed engine failed GPU device probe";
    } else {
        readiness_out.code = TenzzaSupportCode::ENGINE_DOWNLOAD_FAILED;
        readiness_out.message = !post_diag.error_message.empty()
                                    ? post_diag.error_message
                                    : "installed engine library could not be loaded";
        SetSessionDownloadLatch(context, readiness_out.message);
    }
    readiness_out.backend = probe.canonical_backend;
    RecordReadinessSnapshot(readiness_out.code, probe.canonical_backend, readiness_out.message);
    return false;
#endif
#else
    (void)context;
    (void)allow_auto_download;
    readiness_out.code = TenzzaSupportCode::NO_GPU_DEVICE;
    readiness_out.message = "GPU engine is unavailable on this platform";
    return false;
#endif
}

void RegisterTenzzaEngineInstallerFunctions(const Connection &connection) {
#if defined(__linux__) || defined(__APPLE__)
    auto &catalog = Catalog::GetSystemCatalog(*connection.context);

    TableFunction install_fn("tenzza_install_engine", {}, TenzzaInstallEngineFunction,
                             TenzzaInstallEngineBind, TenzzaInstallEngineInit);
    install_fn.named_parameters["backend"] = LogicalType::VARCHAR;
    install_fn.named_parameters["local_path"] = LogicalType::VARCHAR;
    install_fn.named_parameters["force"] = LogicalType::BOOLEAN;
    install_fn.named_parameters["verify_checksum"] = LogicalType::BOOLEAN;
    CreateTableFunctionInfo install_info(install_fn);
    catalog.CreateTableFunction(*connection.context, install_info);

    TableFunction info_fn("tenzza_engine_info", {}, TenzzaEngineInfoFunction,
                          TenzzaEngineInfoBind, TenzzaEngineInfoInit);
    CreateTableFunctionInfo info_reg(info_fn);
    catalog.CreateTableFunction(*connection.context, info_reg);
#else
    (void)connection;
#endif
}

} // namespace tenzza
} // namespace duckdb
