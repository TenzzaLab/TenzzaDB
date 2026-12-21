// SPDX-License-Identifier: Apache-2.0
// Persistent on-disk cubin/ptx/hsaco binary cache implementation.
// Layout: <cache_root>/<gpu_arch>/<abi_ver>/<ir_hash>.bin
// Concurrency safety: writes to <ir_hash>.<pid>.<tid>.<seq>.tmp then POSIX atomic rename().

#include "jit_disk_cache.hpp"

#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <functional>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace tenzza::jit {
namespace {

constexpr char kMagic[4] = {'T', 'Z', 'J', 'C'};
constexpr uint32_t kFormatVersion = 1u;
constexpr size_t kHeaderFixedBytes = 48u;
constexpr size_t kMaxCachedBinaryBytes = 64u << 20; // 64 MiB safety bound

uint64_t Fnv1a64Update(uint64_t state, const uint8_t *data, size_t len) noexcept {
    for (size_t i = 0u; i < len; ++i) {
        state ^= static_cast<uint64_t>(data[i]);
        state *= 0x100000001B3ULL;
    }
    return state;
}

uint64_t Fnv1a64(const uint8_t *data, size_t len) noexcept {
    return Fnv1a64Update(0xCBF29CE484222325ULL, data, len);
}

void PutLe32(uint8_t *dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

void PutLe64(uint8_t *dst, uint64_t v) noexcept {
    for (unsigned i = 0u; i < 8u; ++i) {
        dst[i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
    }
}

uint32_t GetLe32(const uint8_t *src) noexcept {
    return static_cast<uint32_t>(src[0]) | (static_cast<uint32_t>(src[1]) << 8u) |
           (static_cast<uint32_t>(src[2]) << 16u) | (static_cast<uint32_t>(src[3]) << 24u);
}

uint64_t GetLe64(const uint8_t *src) noexcept {
    uint64_t v = 0ULL;
    for (unsigned i = 0u; i < 8u; ++i) {
        v |= static_cast<uint64_t>(src[i]) << (i * 8u);
    }
    return v;
}

std::string LowerTrim(const char *raw) {
    if (!raw) return {};
    std::string out;
    for (const char *p = raw; *p && out.size() < 16u; ++p) {
        const unsigned char ch = static_cast<unsigned char>(*p);
        if (!std::isspace(ch)) out.push_back(static_cast<char>(std::tolower(ch)));
    }
    return out;
}

std::string SanitizeComponent(const std::string &raw) {
    std::string out;
    out.reserve(raw.size());
    for (char ch : raw) {
        const unsigned char u = static_cast<unsigned char>(ch);
        if (std::isalnum(u) || ch == '_' || ch == '-') {
            out.push_back(ch);
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) return "unknown";
    if (out.size() > 128u) out.resize(128u);
    return out;
}

bool WriteAll(int fd, const uint8_t *data, size_t len) noexcept {
    size_t written = 0u;
    while (written < len) {
        const ssize_t n = ::write(fd, data + written, len - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        written += static_cast<size_t>(n);
    }
    return true;
}

bool ReadAll(int fd, uint8_t *data, size_t len) noexcept {
    size_t got = 0u;
    while (got < len) {
        const ssize_t n = ::read(fd, data + got, len - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        got += static_cast<size_t>(n);
    }
    return true;
}

std::filesystem::path ResolveEntryDir(const std::string &gpu_arch, const std::string &abi_ver) {
    return std::filesystem::path(GetJitDiskCacheRootDir()) / SanitizeComponent(gpu_arch) /
           SanitizeComponent(abi_ver);
}

std::atomic<uint64_t> g_tmp_seq{0ULL};

} // namespace

bool IsJitDiskCacheEnabled() {
    const char *env = std::getenv("TENZZA_JIT_DISK_CACHE");
    if (!env || !*env) return true;
    const std::string low = LowerTrim(env);
    return !(low == "0" || low == "false" || low == "no" || low == "off");
}

bool ShouldClearJitDiskCacheOnClearCall() {
    const char *env = std::getenv("TENZZA_JIT_DISK_CACHE_CLEAR");
    if (!env || !*env) return false;
    const std::string low = LowerTrim(env);
    return low == "1" || low == "true" || low == "yes" || low == "on";
}

std::string GetJitDiskCacheRootDir() {
    const char *override_dir = std::getenv("TENZZA_JIT_DISK_CACHE_DIR");
    if (override_dir && *override_dir) {
        return std::string(override_dir);
    }
    const char *home = std::getenv("HOME");
    if (home && *home) {
        return (std::filesystem::path(home) / ".cache" / "tenzza" / "jit_cache").string();
    }
    return "/tmp/tenzza_jit_cache";
}

bool LoadJitBinaryFromDisk(const std::string &gpu_arch,
                           const std::string &abi_ver,
                           const std::string &ir_hash,
                           const std::string &kernel_name,
                           std::vector<uint8_t> &bytes_out) {
    bytes_out.clear();
    if (!IsJitDiskCacheEnabled() || gpu_arch.empty() || abi_ver.empty() || ir_hash.empty() ||
        kernel_name.empty()) {
        return false;
    }
    try {
        const std::filesystem::path file_path =
            ResolveEntryDir(gpu_arch, abi_ver) / (SanitizeComponent(ir_hash) + ".bin");
        int open_flags = O_RDONLY;
#ifdef O_CLOEXEC
        open_flags |= O_CLOEXEC;
#endif
#ifdef O_NOFOLLOW
        open_flags |= O_NOFOLLOW;
#endif
        const int fd = ::open(file_path.c_str(), open_flags);
        if (fd < 0) return false;

        struct FdGuard {
            int f;
            ~FdGuard() { if (f >= 0) (void)::close(f); }
        } guard{fd};

        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) return false;
        if (st.st_size < static_cast<off_t>(kHeaderFixedBytes) ||
            static_cast<uint64_t>(st.st_size) > kMaxCachedBinaryBytes + 4096u) {
            return false;
        }

        const size_t total_size = static_cast<size_t>(st.st_size);
        std::vector<uint8_t> raw(total_size);
        if (!ReadAll(fd, raw.data(), total_size)) return false;

        if (std::memcmp(raw.data(), kMagic, 4u) != 0) return false;
        const uint32_t version = GetLe32(raw.data() + 4u);
        const uint32_t arch_len = GetLe32(raw.data() + 8u);
        const uint32_t kname_len = GetLe32(raw.data() + 12u);
        const uint64_t payload_size = GetLe64(raw.data() + 16u);
        const uint64_t payload_hash = GetLe64(raw.data() + 24u);
        const uint64_t header_hash = GetLe64(raw.data() + 32u);
        if (version != kFormatVersion || payload_size == 0ULL ||
            payload_size > kMaxCachedBinaryBytes || arch_len != gpu_arch.size() ||
            kname_len != kernel_name.size()) {
            return false;
        }
        const uint64_t expected_total =
            static_cast<uint64_t>(kHeaderFixedBytes) + arch_len + kname_len + payload_size;
        if (expected_total != static_cast<uint64_t>(total_size)) return false;

        const uint8_t *arch_ptr = raw.data() + kHeaderFixedBytes;
        const uint8_t *kname_ptr = arch_ptr + arch_len;
        const uint8_t *payload_ptr = kname_ptr + kname_len;

        uint64_t calc_hdr = Fnv1a64Update(0xCBF29CE484222325ULL, raw.data(), 32u);
        calc_hdr = Fnv1a64Update(calc_hdr, arch_ptr, arch_len);
        calc_hdr = Fnv1a64Update(calc_hdr, kname_ptr, kname_len);
        if (calc_hdr != header_hash) return false;

        if (std::memcmp(arch_ptr, gpu_arch.data(), arch_len) != 0 ||
            std::memcmp(kname_ptr, kernel_name.data(), kname_len) != 0) {
            return false;
        }
        if (Fnv1a64(payload_ptr, static_cast<size_t>(payload_size)) != payload_hash) {
            return false;
        }

        bytes_out.assign(payload_ptr, payload_ptr + static_cast<size_t>(payload_size));
        return true;
    } catch (...) {
        bytes_out.clear();
        return false;
    }
}

bool StoreJitBinaryToDisk(const std::string &gpu_arch,
                          const std::string &abi_ver,
                          const std::string &ir_hash,
                          const std::string &kernel_name,
                          const std::vector<uint8_t> &bytes) {
    if (!IsJitDiskCacheEnabled() || gpu_arch.empty() || abi_ver.empty() || ir_hash.empty() ||
        kernel_name.empty() || bytes.empty() || bytes.size() > kMaxCachedBinaryBytes) {
        return false;
    }
    try {
        const std::filesystem::path dir = ResolveEntryDir(gpu_arch, abi_ver);
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (ec) return false;

        const std::string safe_hash = SanitizeComponent(ir_hash);
        const unsigned long pid = static_cast<unsigned long>(::getpid());
        const size_t tid = std::hash<std::thread::id>{}(std::this_thread::get_id());
        const uint64_t seq = g_tmp_seq.fetch_add(1ULL, std::memory_order_relaxed);

        char tmp_name[256];
        std::snprintf(tmp_name, sizeof(tmp_name), "%s.%lu.%zx.%llu.tmp", safe_hash.c_str(), pid,
                      tid, static_cast<unsigned long long>(seq));
        const std::filesystem::path tmp_path = dir / tmp_name;
        const std::filesystem::path final_path = dir / (safe_hash + ".bin");

        uint8_t hdr[kHeaderFixedBytes]{};
        std::memcpy(hdr, kMagic, 4u);
        PutLe32(hdr + 4u, kFormatVersion);
        PutLe32(hdr + 8u, static_cast<uint32_t>(gpu_arch.size()));
        PutLe32(hdr + 12u, static_cast<uint32_t>(kernel_name.size()));
        PutLe64(hdr + 16u, static_cast<uint64_t>(bytes.size()));
        PutLe64(hdr + 24u, Fnv1a64(bytes.data(), bytes.size()));
        uint64_t hdr_hash = Fnv1a64Update(0xCBF29CE484222325ULL, hdr, 32u);
        hdr_hash = Fnv1a64Update(hdr_hash, reinterpret_cast<const uint8_t *>(gpu_arch.data()),
                                 gpu_arch.size());
        hdr_hash = Fnv1a64Update(hdr_hash, reinterpret_cast<const uint8_t *>(kernel_name.data()),
                                 kernel_name.size());
        PutLe64(hdr + 32u, hdr_hash);
        PutLe64(hdr + 40u, 0ULL);

        int flags = O_WRONLY | O_CREAT | O_EXCL;
#ifdef O_CLOEXEC
        flags |= O_CLOEXEC;
#endif
        const int fd = ::open(tmp_path.c_str(), flags, 0644);
        if (fd < 0) return false;

        const bool ok =
            WriteAll(fd, hdr, kHeaderFixedBytes) &&
            WriteAll(fd, reinterpret_cast<const uint8_t *>(gpu_arch.data()), gpu_arch.size()) &&
            WriteAll(fd, reinterpret_cast<const uint8_t *>(kernel_name.data()),
                     kernel_name.size()) &&
            WriteAll(fd, bytes.data(), bytes.size());
        const bool closed = (::close(fd) == 0);
        if (!ok || !closed) {
            (void)::unlink(tmp_path.c_str());
            return false;
        }
        if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
            (void)::unlink(tmp_path.c_str());
            return false;
        }
        return true;
    } catch (...) {
        return false;
    }
}

void ClearDiskCache() {
    try {
        const std::filesystem::path root(GetJitDiskCacheRootDir());
        std::error_code ec;
        const auto st = std::filesystem::symlink_status(root, ec);
        if (ec || !std::filesystem::is_directory(st) || std::filesystem::is_symlink(st)) {
            return;
        }
        std::filesystem::recursive_directory_iterator it(
            root, std::filesystem::directory_options::skip_permission_denied, ec);
        std::filesystem::recursive_directory_iterator end;
        for (; !ec && it != end; it.increment(ec)) {
            std::error_code entry_ec;
            const auto est = it->symlink_status(entry_ec);
            if (entry_ec || std::filesystem::is_symlink(est) || !std::filesystem::is_regular_file(est)) {
                continue;
            }
            const std::string ext = it->path().extension().string();
            if (ext == ".bin" || ext == ".tmp") {
                std::filesystem::remove(it->path(), entry_ec);
            }
        }
    } catch (...) {
        return;
    }
}

} // namespace tenzza::jit
