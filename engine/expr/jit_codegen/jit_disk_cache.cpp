// SPDX-License-Identifier: Apache-2.0
// Persistent on-disk cubin/ptx/hsaco binary cache implementation with read-only seed fallback.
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

#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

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

bool IsExplicitFalseEnv(const char *env_name) {
    const char *env = std::getenv(env_name);
    if (!env || !*env) return false;
    const std::string low = LowerTrim(env);
    return low == "0" || low == "false" || low == "no" || low == "off";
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

std::filesystem::path ResolveEntryDir(const std::filesystem::path &root_dir,
                                      const std::string &gpu_arch,
                                      const std::string &abi_ver) {
    return root_dir / SanitizeComponent(gpu_arch) / SanitizeComponent(abi_ver);
}

bool LoadJitBinaryFromRootDir(const std::filesystem::path &root_dir,
                              const std::string &gpu_arch,
                              const std::string &abi_ver,
                              const std::string &ir_hash,
                              const std::string &kernel_name,
                              std::vector<uint8_t> &bytes_out) {
    bytes_out.clear();
    if (root_dir.empty() || gpu_arch.empty() || abi_ver.empty() || ir_hash.empty() ||
        kernel_name.empty()) {
        return false;
    }
    try {
        const std::filesystem::path file_path =
            ResolveEntryDir(root_dir, gpu_arch, abi_ver) / (SanitizeComponent(ir_hash) + ".bin");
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

std::atomic<uint64_t> g_tmp_seq{0ULL};

} // namespace

bool IsJitDiskCacheEnabled() {
    return !IsExplicitFalseEnv("TENZZA_JIT_DISK_CACHE");
}

bool IsJitSeedCacheEnabled() {
    if (!IsJitDiskCacheEnabled()) return false;
    return !IsExplicitFalseEnv("TENZZA_JIT_SEED_CACHE");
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

namespace {

// Discovers all existing installed/default read-only seed cache directories without consulting
// TENZZA_JIT_DISK_CACHE_DIR so ClearDiskCache() always protects them regardless of overrides.
std::vector<std::filesystem::path> DiscoverInstalledSeedCacheDirs() {
    std::vector<std::filesystem::path> dirs;
    try {
#if defined(__linux__) || defined(__APPLE__)
        Dl_info info{};
        if (dladdr(reinterpret_cast<const void *>(&GetJitSeedCacheRootDir), &info) != 0 &&
            info.dli_fname && *info.dli_fname) {
            std::error_code ec;
            std::filesystem::path base = std::filesystem::weakly_canonical(info.dli_fname, ec);
            if (ec) base = std::filesystem::path(info.dli_fname);
            base = base.parent_path();
            for (int depth = 0; depth < 6 && !base.empty(); ++depth) {
                const std::filesystem::path cand = base / "share" / "tenzza" / "jit_seed";
                std::error_code st_ec;
                if (std::filesystem::is_directory(cand, st_ec) && !st_ec) {
                    dirs.push_back(cand);
                }
                const std::filesystem::path parent = base.parent_path();
                if (parent == base) break;
                base = parent;
            }
        }
#endif
        const char *home = std::getenv("HOME");
        if (home && *home) {
            std::error_code ec;
            const std::filesystem::path home_seed =
                std::filesystem::path(home) / ".cache" / "tenzza" / "jit_seed";
            if (std::filesystem::is_directory(home_seed, ec) && !ec) {
                dirs.push_back(home_seed);
            }
        }
    } catch (...) {
        return dirs;
    }
    return dirs;
}

// Component-wise path prefix check on canonicalized paths (immune to partial-name prefix bugs).
bool IsSameOrDescendantPath(const std::filesystem::path &canon_path,
                            const std::filesystem::path &canon_prefix) {
    auto pit = canon_prefix.begin();
    auto cit = canon_path.begin();
    for (; pit != canon_prefix.end(); ++pit, ++cit) {
        if (cit == canon_path.end() || *cit != *pit) {
            return false;
        }
    }
    return true;
}

} // namespace

std::string GetJitSeedCacheRootDir() {
    const char *explicit_seed = std::getenv("TENZZA_JIT_SEED_DIR");
    if (explicit_seed && *explicit_seed) {
        return std::string(explicit_seed);
    }
    // Strict B5 isolation: when an isolated user disk cache directory is configured without
    // an explicit TENZZA_JIT_SEED_DIR, disable default installed seed fallback so isolated
    // temp-dir tests observe real compilation and .bin creation.
    const char *override_disk_dir = std::getenv("TENZZA_JIT_DISK_CACHE_DIR");
    if (override_disk_dir && *override_disk_dir) {
        return {};
    }
    const auto dirs = DiscoverInstalledSeedCacheDirs();
    return dirs.empty() ? std::string{} : dirs.front().string();
}

bool LoadJitBinaryFromDisk(const std::string &gpu_arch,
                           const std::string &abi_ver,
                           const std::string &ir_hash,
                           const std::string &kernel_name,
                           std::vector<uint8_t> &bytes_out) {
    bytes_out.clear();
    if (!IsJitDiskCacheEnabled()) return false;
    return LoadJitBinaryFromRootDir(GetJitDiskCacheRootDir(), gpu_arch, abi_ver, ir_hash,
                                    kernel_name, bytes_out);
}

bool LoadJitBinaryFromDiskOrSeed(const std::string &gpu_arch,
                                 const std::string &abi_ver,
                                 const std::string &ir_hash,
                                 const std::string &kernel_name,
                                 std::vector<uint8_t> &bytes_out,
                                 bool *from_seed_out) {
    bytes_out.clear();
    if (from_seed_out) *from_seed_out = false;
    if (LoadJitBinaryFromDisk(gpu_arch, abi_ver, ir_hash, kernel_name, bytes_out)) {
        return true;
    }
    if (!IsJitSeedCacheEnabled()) return false;
    const std::string seed_root = GetJitSeedCacheRootDir();
    if (seed_root.empty()) return false;
    if (LoadJitBinaryFromRootDir(seed_root, gpu_arch, abi_ver, ir_hash, kernel_name, bytes_out)) {
        if (from_seed_out) *from_seed_out = true;
        return true;
    }
    return false;
}

bool StoreJitBinaryToDir(const std::string &root_dir,
                         const std::string &gpu_arch,
                         const std::string &abi_ver,
                         const std::string &ir_hash,
                         const std::string &kernel_name,
                         const std::vector<uint8_t> &bytes) {
    if (root_dir.empty() || gpu_arch.empty() || abi_ver.empty() || ir_hash.empty() ||
        kernel_name.empty() || bytes.empty() || bytes.size() > kMaxCachedBinaryBytes) {
        return false;
    }
    try {
        const std::filesystem::path dir =
            ResolveEntryDir(std::filesystem::path(root_dir), gpu_arch, abi_ver);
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

bool StoreJitBinaryToDisk(const std::string &gpu_arch,
                          const std::string &abi_ver,
                          const std::string &ir_hash,
                          const std::string &kernel_name,
                          const std::vector<uint8_t> &bytes) {
    if (!IsJitDiskCacheEnabled()) return false;
    return StoreJitBinaryToDir(GetJitDiskCacheRootDir(), gpu_arch, abi_ver, ir_hash, kernel_name,
                               bytes);
}

void ClearDiskCache() {
    try {
        const std::filesystem::path root(GetJitDiskCacheRootDir());
        std::error_code ec;
        const auto st = std::filesystem::symlink_status(root, ec);
        if (ec || !std::filesystem::is_directory(st) || std::filesystem::is_symlink(st)) {
            return;
        }
        std::error_code canon_root_ec;
        const std::filesystem::path canon_root = std::filesystem::canonical(root, canon_root_ec);
        if (canon_root_ec || canon_root.empty()) {
            return;
        }

        // Airtight read-only seed protection: collect all configured and installed seed roots
        // independent of TENZZA_JIT_DISK_CACHE_DIR, refuse to clear any seed dir or descendant,
        // and prune traversal if an ancestor directory contains a protected seed dir.
        std::vector<std::filesystem::path> protected_seeds;
        auto add_protected = [&](const std::filesystem::path &cand) {
            if (cand.empty()) return;
            std::error_code s_ec;
            if (!std::filesystem::is_directory(cand, s_ec) || s_ec) return;
            const std::filesystem::path canon = std::filesystem::canonical(cand, s_ec);
            if (!s_ec && !canon.empty()) {
                protected_seeds.push_back(canon);
            }
        };
        if (const char *env_seed = std::getenv("TENZZA_JIT_SEED_DIR")) {
            if (*env_seed) add_protected(std::filesystem::path(env_seed));
        }
        for (const auto &installed : DiscoverInstalledSeedCacheDirs()) {
            add_protected(installed);
        }

        for (const auto &seed_canon : protected_seeds) {
            std::error_code eq_ec;
            const bool is_eq =
                std::filesystem::equivalent(canon_root, seed_canon, eq_ec) && !eq_ec;
            if (is_eq || IsSameOrDescendantPath(canon_root, seed_canon)) {
                return;
            }
        }

        std::filesystem::recursive_directory_iterator it(
            root, std::filesystem::directory_options::skip_permission_denied, ec);
        std::filesystem::recursive_directory_iterator end;
        for (; !ec && it != end; it.increment(ec)) {
            std::error_code entry_ec;
            const auto est = it->symlink_status(entry_ec);
            if (entry_ec || std::filesystem::is_symlink(est)) {
                continue;
            }
            if (std::filesystem::is_directory(est)) {
                bool is_protected = false;
                for (const auto &seed_canon : protected_seeds) {
                    std::error_code eq_ec;
                    if (std::filesystem::equivalent(it->path(), seed_canon, eq_ec) && !eq_ec) {
                        is_protected = true;
                        break;
                    }
                }
                if (is_protected) {
                    it.disable_recursion_pending();
                }
                continue;
            }
            if (!std::filesystem::is_regular_file(est)) {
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
