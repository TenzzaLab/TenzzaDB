// SPDX-License-Identifier: Apache-2.0
// Durable `.tzdb` v1 columnar storage container, fast O_DIRECT / io_uring / multi-thread
// column chunk reader, point-row fetcher, companion-file registry, and GPU-accelerated
// streaming parallel writer & atomic append.
// Strict -std=c++11; zero patches to third_party/duckdb.

#include "storage/tzdb_store.hpp"
#include "tqex/native_aggregate_backend.hpp"
#include "runtime/tcr_primitives_api.hpp"
#include "lz4.hpp"
#include "zstd.h"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/catalog/catalog_entry/schema_catalog_entry.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/common/vector_operations/vector_operations.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/common/file_system.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/storage_manager.hpp"
#include "duckdb/storage/table_storage_info.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "duckdb/transaction/local_storage.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <limits.h>
#if defined(__linux__)
#include <sched.h>
#endif
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace duckdb {
namespace tqex {

namespace {

static_assert(offsetof(TzdbSuperblock, superblock_crc64) == 64u,
              "TzdbSuperblock::superblock_crc64 must be at byte offset 64");
static_assert(offsetof(TzdbColFooterEntry, col_compressed_bytes) == 16u,
              "TzdbColFooterEntry::col_compressed_bytes must be at byte offset 16");
static_assert(offsetof(TzdbColFooterEntry, agg_file_offset) == 24u,
              "TzdbColFooterEntry::agg_file_offset must be at byte offset 24");
static_assert(offsetof(TzdbColFooterEntry, num_rgs) == 40u,
              "TzdbColFooterEntry::num_rgs must be at byte offset 40");
static_assert(sizeof(hugeint_t) == 16u, "DuckDB hugeint_t must be 16 bytes");

static const uint64_t kMaxSubReadBytes = 8ULL * 1024ULL * 1024ULL;
static const uint64_t kMaxBufferedSubReadBytes = 2ULL * 1024ULL * 1024ULL;
static const uint64_t kMaxSinglePosixIoBytes = 0x7ffff000ULL;

uint64_t DetectHostTotalRamBytes() {
    static const uint64_t bytes = []() -> uint64_t {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
        const long pages = ::sysconf(_SC_PHYS_PAGES);
        const long psize = ::sysconf(_SC_PAGESIZE);
        if (pages > 0L && psize > 0L) {
            return static_cast<uint64_t>(pages) * static_cast<uint64_t>(psize);
        }
#endif
        return 0ULL;
    }();
    return bytes;
}

bool TzdbShouldUseDirectIo(uint64_t file_size) {
    const char *env = std::getenv("TQEX_TZDB_DIRECT_IO");
    if (env && env[0] != '\0') {
        if (env[0] == '1' && env[1] == '\0') return true;
        if (env[0] == '0' && env[1] == '\0') return false;
    }
    // Use buffered OS page-cache I/O when the container fits comfortably within half of host
    // physical RAM (enabling multi-core page-cache bandwidth and kernel readahead), and switch
    // automatically to O_DIRECT for larger-than-RAM containers to avoid page-cache thrashing.
    const uint64_t total_ram = DetectHostTotalRamBytes();
    if (total_ram > 0ULL && file_size <= (total_ram >> 1u)) {
        return false;
    }
    return true;
}
static const size_t kMaxPreadThreads = 16u;
static const size_t kMaxPwriteThreads = 16u;
static const size_t kDefaultMaxGpuEncoders = 4u;
static const size_t kMaxIntraRgHelperPermits = 3u;
static const uint32_t kDefaultRgRows = 122880u;
static const size_t kMaxLocalVarcharRgBytes = 512u * 1024u * 1024u;

inline uint32_t TzdbPopcount64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_popcountll(x));
#else
    x = x - ((x >> 1u) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2u) & 0x3333333333333333ULL);
    return static_cast<uint32_t>((((x + (x >> 4u)) & 0x0F0F0F0F0F0F0F0FULL) *
                                  0x0101010101010101ULL) >>
                                 56u);
#endif
}

inline uint32_t TzdbCtz64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_ctzll(x));
#else
    uint32_t c = 0u;
    while ((x & 1ULL) == 0ULL) {
        x >>= 1u;
        ++c;
    }
    return c;
#endif
}

inline uint64_t AccumAsciiMaskBytes(const uint8_t *p, uint32_t len) {
    uint64_t acc = 0ULL;
    uint32_t i = 0u;
    while (i + 8u <= len) {
        uint64_t w = 0ULL;
        std::memcpy(&w, p + i, 8u);
        acc |= w;
        i += 8u;
    }
    while (i < len) {
        acc |= static_cast<uint64_t>(p[i]);
        ++i;
    }
    return acc;
}

inline bool BytesAreAllAscii(const uint8_t *p, uint32_t len) {
    if (len == 0u || p == nullptr) return true;
    return (AccumAsciiMaskBytes(p, len) & 0x8080808080808080ULL) == 0ULL;
}

inline uint64_t TzdbStrPrefix8At(const uint8_t *bytes, uint32_t len, uint32_t off) {
    if (off >= len) return 0ULL;
    const uint32_t rem = len - off;
    const uint8_t *p = bytes + off;
    if (rem >= 8u) {
        uint64_t w = 0ULL;
        std::memcpy(&w, p, 8u);
#if defined(__GNUC__) || defined(__clang__)
        return __builtin_bswap64(w);
#else
        return tzdb_str_prefix8_be(p, 8u);
#endif
    }
    return tzdb_str_prefix8_be(p, rem);
}

std::string ToLowerAscii(const std::string &s) {
    std::string out(s.size(), '\0');
    for (size_t i = 0; i < s.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
    }
    return out;
}

bool EqualsIgnoreCaseAscii(const std::string &a, const std::string &b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0u; i < a.size(); ++i) {
        const unsigned char ca = static_cast<unsigned char>(a[i]);
        const unsigned char cb = static_cast<unsigned char>(b[i]);
        if (ca != cb && std::tolower(ca) != std::tolower(cb)) {
            return false;
        }
    }
    return true;
}

std::string TrimAscii(const std::string &s) {
    size_t b = 0u;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) {
        ++b;
    }
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1u]))) {
        --e;
    }
    return s.substr(b, e - b);
}

std::string StripTrailingSemicolons(const std::string &sql) {
    std::string s = TrimAscii(sql);
    while (!s.empty() && s.back() == ';') {
        s.pop_back();
        s = TrimAscii(s);
    }
    return s;
}

std::string FormatErrno(const char *op, int err_num) {
    std::string msg(op ? op : "io");
    msg += " failed: ";
    const char *desc = std::strerror(err_num);
    msg += (desc ? desc : "unknown error");
    return msg;
}

bool PreadAll(int fd, void *dst, size_t len, uint64_t file_offset, std::string &err) {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    uint8_t *p = static_cast<uint8_t *>(dst);
    size_t done = 0u;
    while (done < len) {
        const size_t want = static_cast<size_t>(
            std::min<uint64_t>(static_cast<uint64_t>(len - done), kMaxSinglePosixIoBytes));
        const ssize_t n =
            ::pread(fd, p + done, want, static_cast<off_t>(file_offset + static_cast<uint64_t>(done)));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            err = FormatErrno("pread", errno);
            return false;
        }
        if (n == 0) {
            err = "pread reached unexpected EOF";
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
#else
    (void)fd;
    (void)dst;
    (void)len;
    (void)file_offset;
    err = "POSIX pread unsupported on this platform";
    return false;
#endif
}

bool PwriteAll(int fd, const void *src, size_t len, uint64_t file_offset, std::string &err) {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    const uint8_t *p = static_cast<const uint8_t *>(src);
    size_t done = 0u;
    while (done < len) {
        const size_t want = static_cast<size_t>(
            std::min<uint64_t>(static_cast<uint64_t>(len - done), kMaxSinglePosixIoBytes));
        const ssize_t n =
            ::pwrite(fd, p + done, want, static_cast<off_t>(file_offset + static_cast<uint64_t>(done)));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            err = FormatErrno("pwrite", errno);
            return false;
        }
        if (n == 0) {
            err = "pwrite made zero progress";
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
#else
    (void)fd;
    (void)src;
    (void)len;
    (void)file_offset;
    err = "POSIX pwrite unsupported on this platform";
    return false;
#endif
}

struct AlignedBuffer {
    uint8_t *ptr;
    size_t size;

    AlignedBuffer() : ptr(nullptr), size(0u) {}
    ~AlignedBuffer() { Free(); }

    AlignedBuffer(const AlignedBuffer &) = delete;
    AlignedBuffer &operator=(const AlignedBuffer &) = delete;
    AlignedBuffer(AlignedBuffer &&o) noexcept : ptr(o.ptr), size(o.size) {
        o.ptr = nullptr;
        o.size = 0u;
    }
    AlignedBuffer &operator=(AlignedBuffer &&o) noexcept {
        if (this != &o) {
            Free();
            ptr = o.ptr;
            size = o.size;
            o.ptr = nullptr;
            o.size = 0u;
        }
        return *this;
    }

    bool Allocate(size_t bytes, size_t align = TZDB_BLOCK_ALIGN) {
        Free();
        if (bytes == 0u) {
            return true;
        }
        void *raw = nullptr;
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
        if (::posix_memalign(&raw, align, bytes) != 0 || raw == nullptr) {
            return false;
        }
#else
        (void)align;
        raw = std::malloc(bytes);
        if (!raw) {
            return false;
        }
#endif
        ptr = static_cast<uint8_t *>(raw);
        size = bytes;
        return true;
    }

    bool EnsureCapacity(size_t bytes, size_t align = TZDB_BLOCK_ALIGN) {
        if (bytes <= size && (bytes == 0u || ptr != nullptr)) {
            return true;
        }
        return Allocate(bytes, align);
    }

    void Free() {
        if (ptr) {
            std::free(ptr);
            ptr = nullptr;
            size = 0u;
        }
    }
};

// Lightweight uninitialized-resize POD buffer (strict C++11) avoiding gigabytes of redundant
// std::vector::resize() zero-fills immediately overwritten by memcpy/decoders/encoders.
template <typename T>
class RawPodBuf {
public:
    RawPodBuf() : ptr_(nullptr), size_(0u), cap_(0u) {}
    ~RawPodBuf() { Release(); }

    RawPodBuf(const RawPodBuf &o) : ptr_(nullptr), size_(0u), cap_(0u) {
        if (o.size_ > 0u) {
            reserve(o.size_);
            std::memcpy(ptr_, o.ptr_, o.size_ * sizeof(T));
            size_ = o.size_;
        }
    }

    RawPodBuf &operator=(const RawPodBuf &o) {
        if (this != &o) {
            size_ = 0u;
            if (o.size_ > 0u) {
                reserve(o.size_);
                std::memcpy(ptr_, o.ptr_, o.size_ * sizeof(T));
                size_ = o.size_;
            }
        }
        return *this;
    }

    RawPodBuf(RawPodBuf &&o) noexcept : ptr_(o.ptr_), size_(o.size_), cap_(o.cap_) {
        o.ptr_ = nullptr;
        o.size_ = 0u;
        o.cap_ = 0u;
    }

    RawPodBuf &operator=(RawPodBuf &&o) noexcept {
        if (this != &o) {
            Release();
            ptr_ = o.ptr_;
            size_ = o.size_;
            cap_ = o.cap_;
            o.ptr_ = nullptr;
            o.size_ = 0u;
            o.cap_ = 0u;
        }
        return *this;
    }

    T *data() { return ptr_; }
    const T *data() const { return ptr_; }
    size_t size() const { return size_; }
    size_t capacity() const { return cap_; }
    bool empty() const { return size_ == 0u; }
    T &operator[](size_t i) { return ptr_[i]; }
    const T &operator[](size_t i) const { return ptr_[i]; }

    void clear() { size_ = 0u; }

    void Release() {
        if (ptr_) {
            std::free(ptr_);
            ptr_ = nullptr;
        }
        size_ = 0u;
        cap_ = 0u;
    }

    void reserve(size_t new_cap) {
        if (new_cap <= cap_) return;
        const size_t grown =
            (cap_ > 0u) ? std::max<size_t>(new_cap, cap_ + (cap_ >> 1u)) : new_cap;
        if (grown > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw std::bad_alloc();
        }
        T *p = static_cast<T *>(std::realloc(ptr_, grown * sizeof(T)));
        if (!p) {
            throw std::bad_alloc();
        }
        ptr_ = p;
        cap_ = grown;
    }

    void resize_uninit(size_t n) {
        if (n > cap_) reserve(n);
        size_ = n;
    }

    void resize(size_t n) { resize_uninit(n); }

    void assign_zero(size_t n) {
        resize_uninit(n);
        if (n > 0u) {
            std::memset(ptr_, 0, n * sizeof(T));
        }
    }

    void append_raw(const T *src, size_t count) {
        if (count == 0u) return;
        const size_t old_sz = size_;
        resize_uninit(old_sz + count);
        std::memcpy(ptr_ + old_sz, src, count * sizeof(T));
    }

private:
    T *ptr_;
    size_t size_;
    size_t cap_;
};

bool StatFileInfo(const std::string &path, uint64_t &dev_out, uint64_t &ino_out,
                  uint64_t &size_out, int64_t &mtime_sec_out, int64_t &mtime_nsec_out) {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    struct stat st;
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
        return false;
    }
    dev_out = static_cast<uint64_t>(st.st_dev);
    ino_out = static_cast<uint64_t>(st.st_ino);
    size_out = static_cast<uint64_t>(st.st_size);
#if defined(__APPLE__)
    mtime_sec_out = static_cast<int64_t>(st.st_mtimespec.tv_sec);
    mtime_nsec_out = static_cast<int64_t>(st.st_mtimespec.tv_nsec);
#else
    mtime_sec_out = static_cast<int64_t>(st.st_mtim.tv_sec);
    mtime_nsec_out = static_cast<int64_t>(st.st_mtim.tv_nsec);
#endif
    return true;
#else
    (void)path;
    (void)dev_out;
    (void)ino_out;
    (void)size_out;
    (void)mtime_sec_out;
    (void)mtime_nsec_out;
    return false;
#endif
}

std::string CanonicalizePath(const std::string &path) {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    if (path.empty()) {
        return path;
    }
    char resolved[PATH_MAX];
    if (::realpath(path.c_str(), resolved) != nullptr) {
        return std::string(resolved);
    }
    const size_t sep = path.find_last_of('/');
    if (sep != std::string::npos) {
        const std::string dir = (sep == 0u) ? "/" : path.substr(0u, sep);
        const std::string base = path.substr(sep + 1u);
        if (::realpath(dir.c_str(), resolved) != nullptr) {
            std::string out(resolved);
            if (!out.empty() && out.back() != '/') {
                out.push_back('/');
            }
            out += base;
            return out;
        }
    }
#endif
    return path;
}

void FsyncParentDirBestEffort(const std::string &path) {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    const size_t sep = path.find_last_of('/');
    const std::string dir =
        (sep == std::string::npos) ? std::string(".") : ((sep == 0u) ? std::string("/") : path.substr(0u, sep));
    int flags = O_RDONLY;
#ifdef O_DIRECTORY
    flags |= O_DIRECTORY;
#endif
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    const int dfd = ::open(dir.c_str(), flags);
    if (dfd >= 0) {
        (void)::fsync(dfd);
        ::close(dfd);
    }
#else
    (void)path;
#endif
}

void SplitPathDirStem(const std::string &path, std::string &dir_out, std::string &stem_out) {
    const size_t sep = path.find_last_of('/');
    std::string fname;
    if (sep == std::string::npos) {
        dir_out = ".";
        fname = path;
    } else {
        dir_out = (sep == 0u) ? "/" : path.substr(0u, sep);
        fname = path.substr(sep + 1u);
    }
    const size_t dot = fname.find_last_of('.');
    if (dot != std::string::npos && dot > 0u) {
        stem_out = fname.substr(0u, dot);
    } else {
        stem_out = fname;
    }
}

uint64_t GetStripeFlushThresholdBytes() {
    const char *env = std::getenv("TQEX_TZDB_STRIPE_FLUSH_MB");
    if (env && env[0]) {
        const long long mb = std::atoll(env);
        if (mb >= 1LL) {
            return static_cast<uint64_t>(mb) * 1024ULL * 1024ULL;
        }
    }
    uint64_t host_ram = 16ULL * 1024ULL * 1024ULL * 1024ULL;
#if defined(__linux__) && defined(_SC_PHYS_PAGES) && defined(_SC_PAGESIZE)
    const long pages = ::sysconf(_SC_PHYS_PAGES);
    const long page_sz = ::sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_sz > 0) {
        host_ram = static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_sz);
    }
#endif
    const uint64_t min_bytes = 256ULL * 1024ULL * 1024ULL;
    // Cap active in-memory stripe to <= 384 MiB (100% column-contiguous per stripe) so background
    // pwrite + sync_file_range overlaps writeback with encoding without fragmenting into tiny
    // stripes or stalling encode workers on depth-1 stripe flushes.
    const uint64_t cap = 384ULL * 1024ULL * 1024ULL;
    const uint64_t frac = host_ram / 8ULL;
    return std::max<uint64_t>(min_bytes, std::min<uint64_t>(cap, frac));
}

size_t GetEffectiveCpuBudget() {
    size_t hw = static_cast<size_t>(std::thread::hardware_concurrency());
    if (hw == 0u) hw = 8u;
#if defined(__linux__)
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (::sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        const int aff = CPU_COUNT(&mask);
        if (aff > 0) {
            hw = std::min<size_t>(hw, static_cast<size_t>(aff));
        }
    }
#endif
    const char *env_cores = std::getenv("TQEX_MAX_CPU_CORES");
    if (env_cores && env_cores[0]) {
        const long long n = std::atoll(env_cores);
        if (n >= 1LL) {
            hw = std::min<size_t>(hw, static_cast<size_t>(n));
        }
    }
    const char *env_thr = std::getenv("TQEX_MAX_CPU_THREADS");
    if (env_thr && env_thr[0]) {
        const long long n = std::atoll(env_thr);
        if (n >= 1LL) {
            hw = std::min<size_t>(hw, static_cast<size_t>(n));
        }
    }
    return std::max<size_t>(1u, hw);
}

bool HasExplicitTzdbLoadThreadsEnv() {
    const char *env = std::getenv("TQEX_TZDB_LOAD_THREADS");
    if (!env || !env[0]) {
        env = std::getenv("BENCH_TQEX_LOAD_THREADS");
    }
    return (env && env[0] && std::atoll(env) >= 1LL);
}

size_t GetTzdbLoadThreads() {
    const size_t cpu_cap = std::min<size_t>(32u, GetEffectiveCpuBudget());
    const char *env = std::getenv("TQEX_TZDB_LOAD_THREADS");
    if (!env || !env[0]) {
        env = std::getenv("BENCH_TQEX_LOAD_THREADS");
    }
    if (env && env[0]) {
        const long long n = std::atoll(env);
        if (n >= 1LL) {
            return std::min<size_t>(cpu_cap, static_cast<size_t>(n));
        }
    }
    return cpu_cap;
}

thread_local size_t g_scoped_write_threads_cap = 0u;

struct ScopedWriteThreadsCap {
    size_t prev;
    explicit ScopedWriteThreadsCap(size_t cap) : prev(g_scoped_write_threads_cap) {
        g_scoped_write_threads_cap = cap;
    }
    ~ScopedWriteThreadsCap() { g_scoped_write_threads_cap = prev; }
};

size_t GetMaxConcurrentGpuEncoders() {
    const char *env = std::getenv("TQEX_TZDB_MAX_GPU_ENCODERS");
    if (env && env[0]) {
        const long long n = std::atoll(env);
        if (n >= 1LL) {
            return static_cast<size_t>(std::min<long long>(16LL, n));
        }
    }
    return kDefaultMaxGpuEncoders;
}

std::string EscapeSqlSingleQuoted(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\'') {
            out.push_back('\'');
            out.push_back('\'');
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

// Strict C++11 bounded concurrency semaphore with non-blocking TryAcquire for deadlock-free
// opportunistic intra-RG GPU parallelism when only 1-2 worker threads are active.
class CountingSemaphore {
public:
    explicit CountingSemaphore(size_t permits) : permits_(permits) {}

    void Acquire() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this]() { return permits_ > 0u; });
        --permits_;
    }

    bool TryAcquire() {
        std::lock_guard<std::mutex> lk(mu_);
        if (permits_ == 0u) {
            return false;
        }
        --permits_;
        return true;
    }

    void Release(size_t count = 1u) {
        if (count == 0u) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            permits_ += count;
        }
        if (count == 1u) {
            cv_.notify_one();
        } else {
            cv_.notify_all();
        }
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    size_t permits_;
};

struct SemaphorePermitGuard {
    CountingSemaphore &sem;
    size_t count;

    explicit SemaphorePermitGuard(CountingSemaphore &s, size_t n = 1u) : sem(s), count(n) {
        for (size_t i = 0; i < n; ++i) {
            sem.Acquire();
        }
    }

    ~SemaphorePermitGuard() {
        if (count > 0u) {
            sem.Release(count);
        }
    }

    SemaphorePermitGuard(const SemaphorePermitGuard &) = delete;
    SemaphorePermitGuard &operator=(const SemaphorePermitGuard &) = delete;
};

struct ExtraPermitsGuard {
    CountingSemaphore &sem;
    size_t count;

    explicit ExtraPermitsGuard(CountingSemaphore &s, size_t max_extra) : sem(s), count(0u) {
        for (size_t i = 0; i < max_extra; ++i) {
            if (!sem.TryAcquire()) {
                break;
            }
            ++count;
        }
    }

    ~ExtraPermitsGuard() {
        if (count > 0u) {
            sem.Release(count);
        }
    }

    ExtraPermitsGuard(const ExtraPermitsGuard &) = delete;
    ExtraPermitsGuard &operator=(const ExtraPermitsGuard &) = delete;
};

struct ScopedAtomicCounter {
    std::atomic<uint32_t> &counter;
    uint32_t value_after_inc;

    explicit ScopedAtomicCounter(std::atomic<uint32_t> &c)
        : counter(c), value_after_inc(c.fetch_add(1u, std::memory_order_relaxed) + 1u) {}

    ~ScopedAtomicCounter() { counter.fetch_sub(1u, std::memory_order_relaxed); }

    ScopedAtomicCounter(const ScopedAtomicCounter &) = delete;
    ScopedAtomicCounter &operator=(const ScopedAtomicCounter &) = delete;
};

struct ScopedPreserveInsertionOrderGuard {
    DBConfig &cfg;
    bool prev;

    explicit ScopedPreserveInsertionOrderGuard(DatabaseInstance &db)
        : cfg(DBConfig::GetConfig(db)), prev(cfg.options.preserve_insertion_order) {}

    ~ScopedPreserveInsertionOrderGuard() { cfg.options.preserve_insertion_order = prev; }

    ScopedPreserveInsertionOrderGuard(const ScopedPreserveInsertionOrderGuard &) = delete;
    ScopedPreserveInsertionOrderGuard &operator=(const ScopedPreserveInsertionOrderGuard &) = delete;
};

// ============================================================================
// Built-in Zero-Dependency CPU Reference Fallback Decoders
// (Used only when libtqex_rocm_fast.so is unavailable; prefers TzdbCodecAPI() first)
// ============================================================================

inline uint16_t ReadU16Le(const uint8_t *p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 (static_cast<uint16_t>(p[1]) << 8u));
}

int32_t FallbackCpuLz4Raw(const uint8_t *src, uint32_t src_len, uint8_t *dst, uint32_t dst_len) {
    uint32_t sp = 0u;
    uint32_t dp = 0u;
    while (sp < src_len) {
        const uint8_t tok = src[sp++];
        uint64_t lit = tok >> 4u;
        if (lit == 15u) {
            for (;;) {
                if (sp >= src_len) return TQEX_CODEC_ERR_CORRUPT_INPUT;
                const uint8_t ex = src[sp++];
                lit += ex;
                if (lit > static_cast<uint64_t>(src_len - sp)) return TQEX_CODEC_ERR_CORRUPT_INPUT;
                if (ex != 255u) break;
            }
        }
        if (lit > static_cast<uint64_t>(src_len - sp)) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        if (lit > static_cast<uint64_t>(dst_len - dp)) return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
        if (lit > 0u) {
            std::memcpy(dst + dp, src + sp, static_cast<size_t>(lit));
            sp += static_cast<uint32_t>(lit);
            dp += static_cast<uint32_t>(lit);
        }
        if (sp == src_len) break;
        if (src_len - sp < 2u) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        const uint32_t off = ReadU16Le(src + sp);
        sp += 2u;
        if (off == 0u || off > dp) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        uint64_t mlen = static_cast<uint64_t>(tok & 0x0Fu) + 4u;
        if ((tok & 0x0Fu) == 15u) {
            for (;;) {
                if (sp >= src_len) return TQEX_CODEC_ERR_CORRUPT_INPUT;
                const uint8_t ex = src[sp++];
                mlen += ex;
                if (mlen > static_cast<uint64_t>(dst_len - dp)) return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
                if (ex != 255u) break;
            }
        }
        if (mlen > static_cast<uint64_t>(dst_len - dp)) return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
        const uint32_t msrc = dp - off;
        for (uint32_t k = 0u; k < static_cast<uint32_t>(mlen); ++k) {
            dst[dp + k] = dst[msrc + k];
        }
        dp += static_cast<uint32_t>(mlen);
    }
    return (sp == src_len && dp == dst_len) ? TQEX_CODEC_OK : TQEX_CODEC_ERR_CORRUPT_INPUT;
}

int32_t FallbackCpuRans32(const uint8_t *src, uint32_t src_len, uint8_t *dst, uint32_t dst_len) {
    if (dst_len == 0u) {
        return (src_len == 0u) ? TQEX_CODEC_OK : TQEX_CODEC_ERR_CORRUPT_INPUT;
    }
    if (src_len < TZDB_RANS32_HEADER_BYTES) return TQEX_CODEC_ERR_CORRUPT_INPUT;
    const uint32_t raw_size = tzdb_read_u32_le(src);
    if (raw_size != dst_len) {
        return (raw_size > dst_len) ? TQEX_CODEC_ERR_OUTPUT_OVERFLOW : TQEX_CODEC_ERR_CORRUPT_INPUT;
    }
    uint16_t freq[256];
    uint16_t cdf[257];
    uint8_t sym_lut[TZDB_RANS32_M];
    uint32_t acc = 0u;
    for (uint32_t s = 0u; s < 256u; ++s) {
        freq[s] = ReadU16Le(src + 4u + (s << 1u));
        cdf[s] = static_cast<uint16_t>(acc);
        for (uint32_t k = 0u; k < freq[s] && (acc + k) < TZDB_RANS32_M; ++k) {
            sym_lut[acc + k] = static_cast<uint8_t>(s);
        }
        acc += freq[s];
    }
    cdf[256] = static_cast<uint16_t>(acc);
    if (acc != TZDB_RANS32_M) return TQEX_CODEC_ERR_CORRUPT_INPUT;

    uint32_t states[TZDB_RANS32_LANES];
    uint32_t lane_off[TZDB_RANS32_LANES + 1u];
    uint64_t total_words = 0ULL;
    for (uint32_t k = 0u; k < TZDB_RANS32_LANES; ++k) {
        states[k] = tzdb_read_u32_le(src + 516u + (k << 2u));
        if (states[k] < TZDB_RANS32_L) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        const uint32_t cnt = tzdb_read_u32_le(src + 644u + (k << 2u));
        if (total_words > 0xFFFFFFFFULL - cnt) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        lane_off[k] = static_cast<uint32_t>(total_words);
        total_words += cnt;
    }
    lane_off[TZDB_RANS32_LANES] = static_cast<uint32_t>(total_words);
    if (static_cast<uint64_t>(TZDB_RANS32_HEADER_BYTES) + (total_words << 1u) !=
        static_cast<uint64_t>(src_len)) {
        return TQEX_CODEC_ERR_CORRUPT_INPUT;
    }
    const uint8_t *words_base = src + TZDB_RANS32_HEADER_BYTES;
    for (uint32_t lane = 0u; lane < TZDB_RANS32_LANES; ++lane) {
        uint32_t st = states[lane];
        uint32_t wpos = lane_off[lane];
        const uint32_t wend = lane_off[lane + 1u];
        for (uint32_t pos = lane; pos < dst_len; pos += TZDB_RANS32_LANES) {
            const uint32_t slot = st & (TZDB_RANS32_M - 1u);
            const uint8_t sym = sym_lut[slot];
            dst[pos] = sym;
            st = static_cast<uint32_t>(freq[sym]) * (st >> TZDB_RANS32_LOG_M) +
                 (slot - static_cast<uint32_t>(cdf[sym]));
            if (st < TZDB_RANS32_L) {
                if (wpos >= wend) return TQEX_CODEC_ERR_CORRUPT_INPUT;
                const uint32_t w = ReadU16Le(words_base + (wpos << 1u));
                ++wpos;
                st = (st << 16u) | w;
            }
        }
        if (st != TZDB_RANS32_L || wpos != wend) return TQEX_CODEC_ERR_CORRUPT_INPUT;
    }
    return TQEX_CODEC_OK;
}

struct UniqueStrRef {
    uint64_t prefix8;
    uint32_t off;
    uint32_t len;
    uint32_t uniq_idx;
};

struct FixedHtSlot {
    uint64_t key;
    uint32_t code;
    uint32_t gen;
};

struct ThreadLocalZstdCtx {
    duckdb_zstd::ZSTD_CCtx *cctx;
    duckdb_zstd::ZSTD_CCtx *cctx_small;
    duckdb_zstd::ZSTD_CCtx *probe_cctx;
    duckdb_zstd::ZSTD_DCtx *dctx;
    int cctx_lvl;
    int cctx_wlog;
    int cctx_small_lvl;

    // Generation-stamped VARCHAR dedup & sort scratch (O(1) reset, zero per-RG memset/page-fault).
    // Packed (gen16<<48)|(tag16<<32)|uid32 filters 99.998% of hash collisions without touching
    // `uniques[]` or string payloads!
    std::vector<uint64_t> str_ht_packed;
    std::vector<uint64_t> str_uniq_hashes;
    uint16_t str_gen;
    RawPodBuf<uint32_t> row_reps;
    std::vector<UniqueStrRef> uniques;
    std::vector<UniqueStrRef> uniques_tmp;
    RawPodBuf<uint32_t> uid_to_code;

    // Generation-stamped fixed dict scratch (single cache line per probe)
    std::vector<FixedHtSlot> fixed_ht;
    uint32_t fixed_gen;
    std::vector<uint64_t> fixed_dict_vals;
    RawPodBuf<uint16_t> fixed_codes;
    RawPodBuf<uint64_t> fixed_deltas;

    // Reusable inner / Front-Coding / outer compression, write staging & L1/L2 decompression scratch
    RawPodBuf<uint8_t> inner_buf;
    std::vector<uint8_t> fc_buf;
    std::vector<uint32_t> fc_ro;
    std::vector<uint32_t> fc_roo;
    RawPodBuf<uint8_t> comp_payload;
    RawPodBuf<uint8_t> comp_scratch;
    std::vector<TzdbOuterBlockDesc> comp_bdescs;
    std::vector<std::pair<uint32_t, uint32_t>> comp_ranges;
    RawPodBuf<uint8_t> decomp_cached_buf;
    RawPodBuf<uint8_t> point_comp_scratch;
    RawPodBuf<uint8_t> write_stage_buf;
    RawPodBuf<uint8_t> ref_scratch0;
    RawPodBuf<uint8_t> ref_scratch1;

    ThreadLocalZstdCtx()
        : cctx(nullptr),
          cctx_small(nullptr),
          probe_cctx(nullptr),
          dctx(nullptr),
          cctx_lvl(std::numeric_limits<int>::min()),
          cctx_wlog(-1),
          cctx_small_lvl(std::numeric_limits<int>::min()),
          str_gen(0u),
          fixed_gen(0u) {}
    ~ThreadLocalZstdCtx() {
        if (cctx) {
            duckdb_zstd::ZSTD_freeCCtx(cctx);
            cctx = nullptr;
        }
        if (cctx_small) {
            duckdb_zstd::ZSTD_freeCCtx(cctx_small);
            cctx_small = nullptr;
        }
        if (probe_cctx) {
            duckdb_zstd::ZSTD_freeCCtx(probe_cctx);
            probe_cctx = nullptr;
        }
        if (dctx) {
            duckdb_zstd::ZSTD_freeDCtx(dctx);
            dctx = nullptr;
        }
    }

    duckdb_zstd::ZSTD_CCtx *EnsureCCtx(int lvl, int wlog) {
        if (!cctx) {
            cctx = duckdb_zstd::ZSTD_createCCtx();
            cctx_lvl = std::numeric_limits<int>::min();
            cctx_wlog = -1;
        }
        if (cctx && (cctx_lvl != lvl || cctx_wlog != wlog)) {
            duckdb_zstd::ZSTD_CCtx_reset(cctx, duckdb_zstd::ZSTD_reset_session_and_parameters);
            duckdb_zstd::ZSTD_CCtx_setParameter(cctx, duckdb_zstd::ZSTD_c_compressionLevel, lvl);
            duckdb_zstd::ZSTD_CCtx_setParameter(cctx, duckdb_zstd::ZSTD_c_windowLog, wlog);
            duckdb_zstd::ZSTD_CCtx_setParameter(cctx, duckdb_zstd::ZSTD_c_checksumFlag, 0);
            cctx_lvl = lvl;
            cctx_wlog = wlog;
        }
        return cctx;
    }

    duckdb_zstd::ZSTD_CCtx *EnsureSmallCCtx(int lvl) {
        if (!cctx_small) {
            cctx_small = duckdb_zstd::ZSTD_createCCtx();
            cctx_small_lvl = std::numeric_limits<int>::min();
        }
        if (cctx_small && cctx_small_lvl != lvl) {
            duckdb_zstd::ZSTD_CCtx_reset(cctx_small,
                                         duckdb_zstd::ZSTD_reset_session_and_parameters);
            duckdb_zstd::ZSTD_CCtx_setParameter(cctx_small, duckdb_zstd::ZSTD_c_compressionLevel,
                                                lvl);
            duckdb_zstd::ZSTD_CCtx_setParameter(cctx_small, duckdb_zstd::ZSTD_c_windowLog, 17);
            duckdb_zstd::ZSTD_CCtx_setParameter(cctx_small, duckdb_zstd::ZSTD_c_checksumFlag, 0);
            cctx_small_lvl = lvl;
        }
        return cctx_small;
    }

    duckdb_zstd::ZSTD_CCtx *EnsureProbeCCtx() {
        if (!probe_cctx) {
            probe_cctx = duckdb_zstd::ZSTD_createCCtx();
            if (probe_cctx) {
                duckdb_zstd::ZSTD_CCtx_setParameter(probe_cctx, duckdb_zstd::ZSTD_c_compressionLevel,
                                                    1);
                duckdb_zstd::ZSTD_CCtx_setParameter(probe_cctx, duckdb_zstd::ZSTD_c_windowLog, 12);
                duckdb_zstd::ZSTD_CCtx_setParameter(probe_cctx, duckdb_zstd::ZSTD_c_checksumFlag,
                                                    0);
            }
        }
        return probe_cctx;
    }

    duckdb_zstd::ZSTD_DCtx *EnsureDCtx() {
        if (!dctx) {
            dctx = duckdb_zstd::ZSTD_createDCtx();
        }
        return dctx;
    }
};

inline ThreadLocalZstdCtx &GetThreadLocalZstdCtx() {
    thread_local ThreadLocalZstdCtx ctx;
    return ctx;
}

// Persistent process-wide thread pool eliminating per-wave pthread_create/join overhead
// and keeping per-worker ZSTD_DCtx and L1/L2 cached decompression buffers warm.
class TzdbThreadPool {
public:
    explicit TzdbThreadPool(size_t max_workers) {
        const size_t hw = GetEffectiveCpuBudget();
        num_workers_ = std::min<size_t>(max_workers, hw);
        for (size_t i = 0u; i < num_workers_; ++i) {
            std::thread([this]() { WorkerLoop(); }).detach();
        }
    }

    void ParallelFor(size_t total, const std::function<void(size_t)> &fn,
                     size_t max_concurrency = 0u) {
        if (total == 0u) return;
        const size_t max_bg =
            (max_concurrency == 0u)
                ? num_workers_
                : ((max_concurrency > 1u) ? std::min<size_t>(num_workers_, max_concurrency - 1u)
                                          : 0u);
        if (total <= 1u || max_bg == 0u) {
            for (size_t i = 0u; i < total; ++i) fn(i);
            return;
        }
        Batch batch(total, max_bg, &fn);
        {
            std::lock_guard<std::mutex> lk(mu_);
            batches_.push_back(&batch);
        }
        const size_t wake = std::min<size_t>(total - 1u, max_bg);
        if (wake >= num_workers_) {
            cv_.notify_all();
        } else {
            for (size_t w = 0u; w < wake; ++w) {
                cv_.notify_one();
            }
        }
        for (;;) {
            const size_t idx = batch.next.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= total) break;
            fn(idx);
            batch.done.fetch_add(1u, std::memory_order_release);
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto it = batches_.begin(); it != batches_.end(); ++it) {
                if (*it == &batch) {
                    batches_.erase(it);
                    break;
                }
            }
        }
        {
            std::unique_lock<std::mutex> dlk(batch.wait_mu);
            batch.wait_cv.wait(dlk, [&]() {
                return batch.done.load(std::memory_order_acquire) >= total &&
                       batch.active_workers.load(std::memory_order_acquire) == 0u;
            });
        }
    }

private:
    struct Batch {
        size_t total;
        size_t max_workers;
        std::atomic<size_t> next;
        std::atomic<size_t> done;
        std::atomic<size_t> active_workers;
        const std::function<void(size_t)> *fn;
        std::mutex wait_mu;
        std::condition_variable wait_cv;
        Batch(size_t t, size_t mw, const std::function<void(size_t)> *f)
            : total(t), max_workers(mw), next(0u), done(0u), active_workers(0u), fn(f) {}
    };

    void WorkerLoop() {
        for (;;) {
            Batch *b = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() {
                    for (size_t i = 0u; i < batches_.size(); ++i) {
                        if (batches_[i]->next.load(std::memory_order_relaxed) <
                                batches_[i]->total &&
                            batches_[i]->active_workers.load(std::memory_order_relaxed) <
                                batches_[i]->max_workers) {
                            return true;
                        }
                    }
                    return false;
                });
                for (size_t i = 0u; i < batches_.size(); ++i) {
                    Batch *cand = batches_[i];
                    if (cand->next.load(std::memory_order_relaxed) < cand->total &&
                        cand->active_workers.load(std::memory_order_relaxed) < cand->max_workers) {
                        cand->active_workers.fetch_add(1u, std::memory_order_acq_rel);
                        b = cand;
                        break;
                    }
                }
            }
            if (!b) continue;
            for (;;) {
                const size_t idx = b->next.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= b->total) break;
                (*b->fn)(idx);
                b->done.fetch_add(1u, std::memory_order_release);
            }
            {
                std::lock_guard<std::mutex> dlk(b->wait_mu);
                b->active_workers.fetch_sub(1u, std::memory_order_release);
                b->wait_cv.notify_one();
            }
        }
    }

    size_t num_workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Batch *> batches_;
};

inline TzdbThreadPool &TzdbDecompPool() {
    static TzdbThreadPool *inst = []() {
        const size_t eff = GetEffectiveCpuBudget();
        const size_t n = std::min<size_t>(32u, std::max<size_t>(1u, eff));
        return new TzdbThreadPool(n);
    }();
    return *inst;
}

inline TzdbThreadPool &TzdbIoPool() {
    static TzdbThreadPool *inst = []() {
        const size_t eff = GetEffectiveCpuBudget();
        const size_t n = std::min<size_t>(16u, std::max<size_t>(2u, eff));
        return new TzdbThreadPool(n);
    }();
    return *inst;
}

// Strictly bounded <= 8 concurrent thread pool (calling thread + <= 7 persistent workers) for
// random-access point-row lookups, keeping per-worker ZSTD_DCtx & read scratch warm.
inline TzdbThreadPool &TzdbPointReadPool() {
    static TzdbThreadPool *inst = []() {
        const size_t eff = GetEffectiveCpuBudget();
        const size_t bg = (eff > 1u) ? std::min<size_t>(7u, eff - 1u) : 0u;
        return new TzdbThreadPool(bg);
    }();
    return *inst;
}

// Persistent process-wide async task pool for streaming RG encoding: eliminates per-write
// thread spawn/join and ~1+ GiB ThreadLocalZstdCtx/ZSTD_CCtx page-fault & munmap churn.
class TzdbAsyncWorkPool {
public:
    explicit TzdbAsyncWorkPool(size_t max_workers) : max_workers_(max_workers), spawned_(0u) {}

    bool Submit(std::function<void()> fn) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (idle_ == 0u && spawned_ < max_workers_) {
                try {
                    std::thread([this]() { WorkerLoop(); }).detach();
                    ++spawned_;
                } catch (...) {
                    if (spawned_ == 0u) {
                        return false;
                    }
                }
            }
            tasks_.push_back(std::move(fn));
        }
        cv_.notify_one();
        return true;
    }

private:
    void WorkerLoop() {
        for (;;) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lk(mu_);
                ++idle_;
                cv_.wait(lk, [this]() { return !tasks_.empty(); });
                --idle_;
                task = std::move(tasks_.front());
                tasks_.pop_front();
            }
            task();
        }
    }

    size_t max_workers_;
    size_t spawned_;
    size_t idle_ = 0u;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> tasks_;
};

inline TzdbAsyncWorkPool &TzdbEncodePool() {
    static TzdbAsyncWorkPool *inst = []() {
        const size_t eff = GetEffectiveCpuBudget();
        const size_t n = std::min<size_t>(32u, std::max<size_t>(1u, eff));
        return new TzdbAsyncWorkPool(n);
    }();
    return *inst;
}

inline int GetTzdbZstdLevel() {
    static const int level = []() {
        const char *env = std::getenv("BENCH_TQEX_ZSTD_LEVEL");
        if (env && env[0] != '\0') {
            const int v = std::atoi(env);
            if (v >= -7 && v <= 9 && v != 0) return v;
        }
        return 1;
    }();
    return level;
}

inline void AddSignedTo128(uint64_t &lo, int64_t &hi, int64_t v) {
    const uint64_t uv = static_cast<uint64_t>(v);
    const uint64_t old_lo = lo;
    lo += uv;
    const int64_t carry = (lo < old_lo) ? 1LL : 0LL;
    hi += ((v < 0) ? -1LL : 0LL) + carry;
}

inline void AddUnsignedTo128(uint64_t &lo, int64_t &hi, uint64_t uv) {
    const uint64_t old_lo = lo;
    lo += uv;
    if (lo < old_lo) {
        hi += 1LL;
    }
}

inline void MulUnsigned64xU32To128(uint64_t a, uint32_t b, uint64_t &out_lo, uint64_t &out_hi) {
    const uint64_t a_lo = a & 0xFFFFFFFFULL;
    const uint64_t a_hi = a >> 32u;
    const uint64_t p0 = a_lo * static_cast<uint64_t>(b);
    const uint64_t p1 = a_hi * static_cast<uint64_t>(b);
    const uint64_t mid = (p0 >> 32u) + (p1 & 0xFFFFFFFFULL);
    out_lo = (p0 & 0xFFFFFFFFULL) | (mid << 32u);
    out_hi = (p1 >> 32u) + (mid >> 32u);
}

inline void MulSigned64xU32To128(int64_t a, uint32_t b, uint64_t &out_lo, int64_t &out_hi) {
    if (a == 0LL || b == 0u) {
        out_lo = 0ULL;
        out_hi = 0LL;
        return;
    }
    const bool neg = (a < 0LL);
    const uint64_t mag = neg ? (static_cast<uint64_t>(-(a + 1LL)) + 1ULL) : static_cast<uint64_t>(a);
    uint64_t lo = 0ULL;
    uint64_t hi = 0ULL;
    MulUnsigned64xU32To128(mag, b, lo, hi);
    if (neg) {
        lo = ~lo + 1ULL;
        hi = ~hi + ((lo == 0ULL) ? 1ULL : 0ULL);
    }
    out_lo = lo;
    out_hi = static_cast<int64_t>(hi);
}

bool TzdbGpuSupportsZstd() {
    const char *force_cpu = std::getenv("BENCH_TQEX_TZDB_CPU_ZSTD");
    if (force_cpu && force_cpu[0] == '1') {
        return false;
    }
    // Multi-core host libzstd (BMI2/AVX-512) outpaces the single-lane portable GPU Zstd kernel
    // on large 512 KiB outer blocks; enable GPU Zstd for .tzdb streaming when explicitly opted in.
    const char *force_gpu = std::getenv("BENCH_TQEX_TZDB_GPU_ZSTD");
    if (!force_gpu || force_gpu[0] != '1') {
        return false;
    }
    static std::atomic<int> s_state(-1);
    const int cur = s_state.load(std::memory_order_acquire);
    if (cur >= 0) {
        return cur != 0;
    }
    const auto &papi = GetTcrPrimitivesApi();
    if (papi.HasGpuCodecApi() && papi.gpu_codec_probe) {
        const uint32_t caps = papi.gpu_codec_probe();
        const int sup = ((caps & TQEX_CODEC_CAP_ZSTD) != 0u) ? 1 : 0;
        s_state.store(sup, std::memory_order_release);
        return sup != 0;
    }
    return false;
}

bool UseFastCpuTzdbEncoder(uint32_t outer_codec_pref) {
    const char *env = std::getenv("BENCH_TQEX_TZDB_ENCODER");
    if (env && env[0] != '\0') {
        if (std::strcmp(env, "gpu") == 0 || std::strcmp(env, "GPU") == 0) {
            return false;
        }
        if (std::strcmp(env, "cpu") == 0 || std::strcmp(env, "CPU") == 0) {
            return true;
        }
    }
    return outer_codec_pref == TQEX_TZDB_OUTER_PREF_AUTO ||
           outer_codec_pref == TQEX_TZDB_OUTER_PREF_ZSTD ||
           outer_codec_pref == TQEX_TZDB_OUTER_PREF_LZ4_RAW ||
           outer_codec_pref == TQEX_TZDB_OUTER_PREF_NONE;
}

int32_t FallbackCpuBlockDecompress(int32_t codec, const uint8_t *src, uint32_t src_bytes,
                                   uint8_t *dst, uint32_t expected_dst_bytes) {
    if (codec == TQEX_CODEC_NONE) {
        if (src_bytes != expected_dst_bytes) {
            return (src_bytes > expected_dst_bytes) ? TQEX_CODEC_ERR_OUTPUT_OVERFLOW
                                                    : TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        if (src_bytes > 0u) std::memcpy(dst, src, src_bytes);
        return TQEX_CODEC_OK;
    }
    if (codec == TQEX_CODEC_LZ4_RAW) {
        if (expected_dst_bytes == 0u) {
            return (src_bytes == 0u) ? TQEX_CODEC_OK : TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        const int dec = duckdb_lz4::LZ4_decompress_safe(
            reinterpret_cast<const char *>(src), reinterpret_cast<char *>(dst),
            static_cast<int>(src_bytes), static_cast<int>(expected_dst_bytes));
        if (dec < 0) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        return (static_cast<uint32_t>(dec) == expected_dst_bytes) ? TQEX_CODEC_OK
                                                                  : TQEX_CODEC_ERR_CORRUPT_INPUT;
    }
    if (codec == TQEX_CODEC_ZSTD) {
        if (expected_dst_bytes == 0u) {
            return (src_bytes == 0u) ? TQEX_CODEC_OK : TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        duckdb_zstd::ZSTD_DCtx *dctx = GetThreadLocalZstdCtx().EnsureDCtx();
        const size_t res = dctx ? duckdb_zstd::ZSTD_decompressDCtx(
                                      dctx, dst, expected_dst_bytes, src, src_bytes)
                                : duckdb_zstd::ZSTD_decompress(dst, expected_dst_bytes, src,
                                                               src_bytes);
        if (duckdb_zstd::ZSTD_isError(res)) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        return (static_cast<uint32_t>(res) == expected_dst_bytes) ? TQEX_CODEC_OK
                                                                  : TQEX_CODEC_ERR_CORRUPT_INPUT;
    }
    if (codec == TQEX_CODEC_RANS_32) {
        return FallbackCpuRans32(src, src_bytes, dst, expected_dst_bytes);
    }
    if (codec == TQEX_CODEC_LZ4_RANS) {
        if (expected_dst_bytes == 0u) {
            return (src_bytes == 0u) ? TQEX_CODEC_OK : TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        if (src_bytes < TZDB_RANS32_HEADER_BYTES) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        const uint32_t rans_raw = tzdb_read_u32_le(src);
        const uint64_t max_lz4 =
            static_cast<uint64_t>(expected_dst_bytes) + (expected_dst_bytes / 255u) + 32u;
        if (rans_raw < 4u) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        if (rans_raw > max_lz4) return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
        std::vector<uint8_t> tmp(rans_raw);
        const int32_t rc = FallbackCpuRans32(src, src_bytes, tmp.data(), rans_raw);
        if (rc != TQEX_CODEC_OK) return rc;
        const uint32_t lz4_len = tzdb_read_u32_le(tmp.data());
        if (lz4_len != rans_raw - 4u) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        return FallbackCpuLz4Raw(tmp.data() + 4u, lz4_len, dst, expected_dst_bytes);
    }
    return TQEX_CODEC_ERR_UNSUPPORTED;
}

bool DecompressTzdbOuterCpuSerial(uint8_t outer_codec, const uint8_t *src, uint32_t src_bytes,
                                  uint8_t *dst, uint32_t expected_uncompressed_bytes,
                                  std::string &err) {
    if (expected_uncompressed_bytes == 0u) {
        if (src_bytes != 0u) {
            err = "tzdb outer blob expected 0 bytes but received non-empty payload";
            return false;
        }
        return true;
    }
    if (!src || !dst) {
        err = "tzdb outer decompress received null buffer";
        return false;
    }
    if (outer_codec == TQEX_CODEC_NONE) {
        if (src_bytes != expected_uncompressed_bytes) {
            err = "tzdb raw outer payload size mismatch";
            return false;
        }
        std::memcpy(dst, src, src_bytes);
        return true;
    }
    if (src_bytes < sizeof(TzdbOuterFrameHeader)) {
        err = "tzdb outer frame truncated";
        return false;
    }
    TzdbOuterFrameHeader fhdr;
    std::memcpy(&fhdr, src, sizeof(fhdr));
    if (fhdr.magic != TZDB_OUTER_FRAME_MAGIC || fhdr.num_blocks == 0u ||
        fhdr.uncompressed_bytes != expected_uncompressed_bytes) {
        err = "tzdb outer frame header invalid";
        return false;
    }
    const uint64_t hdr_total =
        sizeof(TzdbOuterFrameHeader) +
        static_cast<uint64_t>(fhdr.num_blocks) * sizeof(TzdbOuterBlockDesc);
    if (hdr_total > src_bytes) {
        err = "tzdb outer frame block table truncated";
        return false;
    }
    const uint8_t *pay_base = src + hdr_total;
    const uint64_t pay_avail = static_cast<uint64_t>(src_bytes) - hdr_total;
    uint32_t dst_pos = 0u;
    for (uint32_t b = 0u; b < fhdr.num_blocks; ++b) {
        TzdbOuterBlockDesc bd;
        std::memcpy(&bd, src + sizeof(fhdr) + static_cast<size_t>(b) * sizeof(bd), sizeof(bd));
        if (static_cast<uint64_t>(bd.payload_offset) > pay_avail ||
            static_cast<uint64_t>(bd.compressed_bytes) > pay_avail - bd.payload_offset ||
            bd.uncompressed_bytes > expected_uncompressed_bytes - dst_pos) {
            err = "tzdb outer micro-block out of bounds";
            return false;
        }
        const int32_t rc = FallbackCpuBlockDecompress(
            static_cast<int32_t>(bd.codec), pay_base + bd.payload_offset, bd.compressed_bytes,
            dst + dst_pos, bd.uncompressed_bytes);
        if (rc != TQEX_CODEC_OK) {
            err = "tzdb CPU outer decompress failed with status " + std::to_string(rc);
            return false;
        }
        dst_pos += bd.uncompressed_bytes;
    }
    if (dst_pos != expected_uncompressed_bytes) {
        err = "tzdb outer decompress byte count mismatch";
        return false;
    }
    return true;
}

void WriteValidMaskFallback(uint64_t *dst_valid_bits, uint32_t row_count, uint8_t validity_mode,
                            const uint8_t *src_valid_bytes) {
    if (!dst_valid_bits || row_count == 0u) return;
    const uint32_t words = (row_count + 63u) / 64u;
    if (validity_mode == TZDB_VAL_ALL_VALID) {
        for (uint32_t w = 0u; w < words; ++w) dst_valid_bits[w] = 0xFFFFFFFFFFFFFFFFULL;
        const uint32_t tail = row_count & 63u;
        if (tail != 0u) dst_valid_bits[words - 1u] = (1ULL << tail) - 1ULL;
    } else if (validity_mode == TZDB_VAL_ALL_NULL) {
        std::memset(dst_valid_bits, 0, static_cast<size_t>(words) * 8u);
    } else if (src_valid_bytes != nullptr) {
        std::memcpy(dst_valid_bits, src_valid_bytes, static_cast<size_t>(words) * 8u);
    }
}

int32_t FallbackCpuDecodeFixedChunk(const TzdbFixedDecodeChunkDesc *desc, const uint8_t *src_chunk,
                                    void *dst_values, uint64_t *dst_valid_bits,
                                    bool allow_parallel_blocks = true) {
    if (!desc) return TQEX_CODEC_ERR_INVALID_ARG;
    const uint32_t eb = desc->elem_bytes;
    if (eb != 1u && eb != 2u && eb != 4u && eb != 8u && eb != 16u) {
        return TQEX_CODEC_ERR_INVALID_ARG;
    }
    if (desc->row_count == 0u) return TQEX_CODEC_OK;
    if (!dst_values) return TQEX_CODEC_ERR_INVALID_ARG;

    uint8_t *out = static_cast<uint8_t *>(dst_values);
    if (desc->validity_mode == TZDB_VAL_ALL_NULL) {
        std::memset(out, 0, static_cast<size_t>(desc->row_count) * eb);
        WriteValidMaskFallback(dst_valid_bits, desc->row_count, TZDB_VAL_ALL_NULL, nullptr);
        return TQEX_CODEC_OK;
    }
    std::vector<uint8_t> inner;
    const uint8_t *in = nullptr;
    if (desc->outer_codec == TQEX_CODEC_NONE) {
        if (desc->compressed_bytes != desc->uncompressed_bytes) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        if (desc->uncompressed_bytes > 0u && !src_chunk) {
            return TQEX_CODEC_ERR_INVALID_ARG;
        }
        in = src_chunk;
    } else {
        inner.resize(desc->uncompressed_bytes);
        std::string outer_err;
        if (!DecompressTzdbOuterCpu(desc->outer_codec, src_chunk, desc->compressed_bytes,
                                    inner.data(), desc->uncompressed_bytes, outer_err,
                                    allow_parallel_blocks)) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        in = inner.data();
    }
    const uint32_t in_len = desc->uncompressed_bytes;
    const uint32_t vbytes =
        (desc->validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(desc->row_count) : 0u;
    if (vbytes > in_len) return TQEX_CODEC_ERR_CORRUPT_INPUT;
    const uint8_t *vptr =
        (desc->validity_mode == TZDB_VAL_BITMASK) ? (in + in_len - vbytes) : nullptr;
    WriteValidMaskFallback(dst_valid_bits, desc->row_count, desc->validity_mode, vptr);
    if (desc->inner_codec == TZDB_INNER_CONSTANT) {
        const uint32_t need = (eb == 16u) ? 16u : 8u;
        if (in_len < need + vbytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            std::memcpy(out + static_cast<size_t>(r) * eb, in, eb);
        }
        return TQEX_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_RAW_FIXED) {
        TzdbInnerRawFixedHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint64_t need = sizeof(hdr) + static_cast<uint64_t>(desc->row_count) * eb;
        if (hdr.num_rows != desc->row_count || hdr.elem_bytes != eb || need + vbytes > in_len) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        std::memcpy(out, in + sizeof(hdr), static_cast<size_t>(desc->row_count) * eb);
        return TQEX_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_RLE) {
        TzdbInnerRleHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t vals_padded = tzdb_align_up_u32(hdr.num_runs * eb, 4u);
        const uint64_t need =
            sizeof(hdr) + vals_padded + static_cast<uint64_t>(hdr.num_runs) * 4ULL;
        if (hdr.num_runs == 0u || hdr.num_rows != desc->row_count || hdr.elem_bytes != eb ||
            need + vbytes > in_len) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint8_t *vals = in + sizeof(hdr);
        const uint8_t *lens = vals + vals_padded;
        uint32_t row = 0u;
        for (uint32_t run = 0u; run < hdr.num_runs; ++run) {
            const uint32_t rlen = tzdb_read_u32_le(lens + static_cast<size_t>(run) * 4u);
            if (rlen > desc->row_count - row) return TQEX_CODEC_ERR_CORRUPT_INPUT;
            const uint8_t *vp = vals + static_cast<size_t>(run) * eb;
            for (uint32_t k = 0u; k < rlen; ++k) {
                std::memcpy(out + static_cast<size_t>(row + k) * eb, vp, eb);
            }
            row += rlen;
        }
        return (row == desc->row_count) ? TQEX_CODEC_OK : TQEX_CODEC_ERR_CORRUPT_INPUT;
    }
    if (desc->inner_codec == TZDB_INNER_FOR_BP) {
        TzdbInnerForBpHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t pbytes = tzdb_bitpack_bytes_u64(desc->row_count, hdr.bit_width);
        if (hdr.num_rows != desc->row_count || hdr.elem_bytes != eb || hdr.bit_width > 64u ||
            sizeof(hdr) + pbytes + vbytes > in_len) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        uint64_t base_u64 = 0ULL;
        std::memcpy(&base_u64, &hdr.base_val, 8u);
        const uint8_t *packed = in + sizeof(hdr);
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const uint64_t val = base_u64 + tzdb_unpack_u64(packed, r, hdr.bit_width);
            std::memcpy(out + static_cast<size_t>(r) * eb, &val, eb);
        }
        return TQEX_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_DELTA_FOR_BP) {
        TzdbInnerDeltaForBpHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t nd = (desc->row_count > 1u) ? (desc->row_count - 1u) : 0u;
        const uint32_t pbytes = tzdb_bitpack_bytes_u64(nd, hdr.bit_width);
        if (hdr.num_rows != desc->row_count || hdr.elem_bytes != eb || hdr.bit_width > 64u ||
            sizeof(hdr) + pbytes + vbytes > in_len) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        uint64_t acc = 0ULL;
        uint64_t min_d = 0ULL;
        std::memcpy(&acc, &hdr.first_val, 8u);
        std::memcpy(&min_d, &hdr.min_delta, 8u);
        std::memcpy(out, &acc, eb);
        const uint8_t *packed = in + sizeof(hdr);
        for (uint32_t r = 1u; r < desc->row_count; ++r) {
            acc += min_d + tzdb_unpack_u64(packed, r - 1u, hdr.bit_width);
            std::memcpy(out + static_cast<size_t>(r) * eb, &acc, eb);
        }
        return TQEX_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_DICT_BP) {
        TzdbInnerDictBpHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t dict_padded = tzdb_align_up_u32(hdr.num_dict * eb, 4u);
        const uint32_t pbytes = tzdb_bitpack_bytes_u32(desc->row_count, hdr.bit_width);
        if (hdr.num_dict == 0u || hdr.num_rows != desc->row_count || hdr.elem_bytes != eb ||
            hdr.bit_width > 32u || sizeof(hdr) + dict_padded + pbytes + vbytes > in_len) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint8_t *dvals = in + sizeof(hdr);
        const uint8_t *packed = dvals + dict_padded;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const uint32_t code = tzdb_unpack_u32(packed, r, hdr.bit_width);
            if (code >= hdr.num_dict) return TQEX_CODEC_ERR_CORRUPT_INPUT;
            std::memcpy(out + static_cast<size_t>(r) * eb,
                        dvals + static_cast<size_t>(code) * eb, eb);
        }
        return TQEX_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_BYTE_SPLIT) {
        TzdbInnerByteSplitHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint64_t planes_bytes =
            static_cast<uint64_t>(hdr.active_bytes) * static_cast<uint64_t>(desc->row_count);
        if (hdr.num_rows != desc->row_count || hdr.elem_bytes != eb || hdr.active_bytes == 0u ||
            hdr.active_bytes > eb || sizeof(hdr) + planes_bytes + vbytes > in_len) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint8_t *planes = in + sizeof(hdr);
        const uint64_t scale_factor =
            ((hdr.flags & TZDB_BS_FLAG_SCALED) != 0u && hdr.scale_factor > 1ULL) ? hdr.scale_factor
                                                                                : 1ULL;
        if ((hdr.flags & TZDB_BS_FLAG_ZIGZAG_DELTA) != 0u) {
            if (eb > 8u) return TQEX_CODEC_ERR_CORRUPT_INPUT;
            uint64_t acc = hdr.base_val;
            std::memcpy(out, &acc, eb);
            for (uint32_t r = 1u; r < desc->row_count; ++r) {
                uint64_t zz = 0ULL;
                for (uint32_t b = 0u; b < hdr.active_bytes; ++b) {
                    zz |= static_cast<uint64_t>(planes[static_cast<size_t>(b) * desc->row_count + r])
                          << (b * 8u);
                }
                const uint64_t sdelta = (zz >> 1u) ^ (0ULL - (zz & 1ULL));
                acc += sdelta * scale_factor;
                std::memcpy(out + static_cast<size_t>(r) * eb, &acc, eb);
            }
        } else if (eb == 16u) {
            std::memset(out, 0, static_cast<size_t>(desc->row_count) * 16u);
            for (uint32_t b = 0u; b < hdr.active_bytes; ++b) {
                const uint8_t *pb = planes + static_cast<size_t>(b) * desc->row_count;
                for (uint32_t r = 0u; r < desc->row_count; ++r) {
                    out[static_cast<size_t>(r) * 16u + b] = pb[r];
                }
            }
        } else {
            for (uint32_t r = 0u; r < desc->row_count; ++r) {
                uint64_t delta = 0ULL;
                for (uint32_t b = 0u; b < hdr.active_bytes; ++b) {
                    delta |= static_cast<uint64_t>(
                                 planes[static_cast<size_t>(b) * desc->row_count + r])
                             << (b * 8u);
                }
                const uint64_t val = hdr.base_val + delta * scale_factor;
                std::memcpy(out + static_cast<size_t>(r) * eb, &val, eb);
            }
        }
        return TQEX_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_DICT_BYTE_SPLIT) {
        TzdbInnerDictBsHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t dict_padded = tzdb_align_up_u32(hdr.num_dict * eb, 8u);
        const uint64_t cbytes =
            static_cast<uint64_t>(hdr.code_bytes) * static_cast<uint64_t>(desc->row_count);
        if (hdr.num_dict == 0u || hdr.num_dict > 65536u || hdr.num_rows != desc->row_count ||
            hdr.elem_bytes != eb || (hdr.code_bytes != 1u && hdr.code_bytes != 2u) ||
            sizeof(hdr) + dict_padded + cbytes + vbytes > in_len) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint8_t *dvals = in + sizeof(hdr);
        const uint8_t *cplanes = dvals + dict_padded;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            uint32_t code = static_cast<uint32_t>(cplanes[r]);
            if (hdr.code_bytes >= 2u) {
                code |= static_cast<uint32_t>(cplanes[static_cast<size_t>(desc->row_count) + r])
                        << 8u;
            }
            if (code >= hdr.num_dict) return TQEX_CODEC_ERR_CORRUPT_INPUT;
            std::memcpy(out + static_cast<size_t>(r) * eb, dvals + static_cast<size_t>(code) * eb,
                        eb);
        }
        return TQEX_CODEC_OK;
    }
    return TQEX_CODEC_ERR_UNSUPPORTED;
}

int32_t FallbackCpuDecodeVarcharChunk(const TzdbVarcharDecodeChunkDesc *desc,
                                      const uint8_t *src_chunk, uint32_t *dst_offsets,
                                      uint8_t *dst_bytes, size_t dst_bytes_cap,
                                      uint64_t *dst_valid_bits, size_t *out_total_bytes,
                                      bool allow_parallel_blocks = true) {
    if (!desc || !dst_offsets || !out_total_bytes) return TQEX_CODEC_ERR_INVALID_ARG;
    *out_total_bytes = 0u;
    if (desc->row_count == 0u) {
        dst_offsets[0] = 0u;
        return TQEX_CODEC_OK;
    }
    if (desc->validity_mode == TZDB_VAL_ALL_NULL) {
        std::memset(dst_offsets, 0, (static_cast<size_t>(desc->row_count) + 1u) * sizeof(uint32_t));
        WriteValidMaskFallback(dst_valid_bits, desc->row_count, TZDB_VAL_ALL_NULL, nullptr);
        return TQEX_CODEC_OK;
    }
    std::vector<uint8_t> inner;
    const uint8_t *in = nullptr;
    if (desc->outer_codec == TQEX_CODEC_NONE) {
        if (desc->compressed_bytes != desc->uncompressed_bytes) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        if (desc->uncompressed_bytes > 0u && !src_chunk) {
            return TQEX_CODEC_ERR_INVALID_ARG;
        }
        in = src_chunk;
    } else {
        inner.resize(desc->uncompressed_bytes);
        std::string outer_err;
        if (!DecompressTzdbOuterCpu(desc->outer_codec, src_chunk, desc->compressed_bytes,
                                    inner.data(), desc->uncompressed_bytes, outer_err,
                                    allow_parallel_blocks)) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        in = inner.data();
    }
    const uint32_t in_len = desc->uncompressed_bytes;
    if (desc->inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
        const uint32_t vbytes =
            (desc->validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(desc->row_count) : 0u;
        if (in_len < sizeof(TzdbInnerVarcharConstHeader) + vbytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        TzdbInnerVarcharConstHeader hdr;
        std::memcpy(&hdr, in, sizeof(hdr));
        if (hdr.num_rows != desc->row_count || sizeof(hdr) + hdr.str_len + vbytes > in_len) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint8_t *vptr =
            (desc->validity_mode == TZDB_VAL_BITMASK) ? (in + in_len - vbytes) : nullptr;
        const uint64_t *vwords = reinterpret_cast<const uint64_t *>(vptr);
        size_t need = 0u;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const bool valid = (desc->validity_mode != TZDB_VAL_BITMASK) ||
                               (((vwords[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL);
            if (valid) need += hdr.str_len;
        }
        *out_total_bytes = need;
        if (need > 0u && (!dst_bytes || dst_bytes_cap < need)) return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
        WriteValidMaskFallback(dst_valid_bits, desc->row_count, desc->validity_mode, vptr);
        uint32_t pos = 0u;
        dst_offsets[0] = 0u;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const bool valid = (desc->validity_mode != TZDB_VAL_BITMASK) ||
                               (((vwords[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL);
            if (valid && hdr.str_len > 0u) {
                std::memcpy(dst_bytes + pos, in + sizeof(hdr), hdr.str_len);
                pos += hdr.str_len;
            }
            dst_offsets[r + 1u] = pos;
        }
        return TQEX_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_VARCHAR_RAW) {
        const uint32_t vbytes =
            (desc->validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(desc->row_count) : 0u;
        if (in_len < sizeof(TzdbInnerVarcharRawHeader) + vbytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        TzdbInnerVarcharRawHeader hdr;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint64_t off_bytes =
            sizeof(hdr) + (static_cast<uint64_t>(desc->row_count) + 1ULL) * 4ULL;
        if (hdr.num_rows != desc->row_count || off_bytes + hdr.total_bytes + vbytes > in_len) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        *out_total_bytes = hdr.total_bytes;
        if (hdr.total_bytes > 0u && (!dst_bytes || dst_bytes_cap < hdr.total_bytes)) {
            return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
        }
        std::memcpy(dst_offsets, in + sizeof(hdr),
                    (static_cast<size_t>(desc->row_count) + 1u) * sizeof(uint32_t));
        if (hdr.total_bytes > 0u) {
            std::memcpy(dst_bytes, in + off_bytes, hdr.total_bytes);
        }
        const uint8_t *vptr =
            (desc->validity_mode == TZDB_VAL_BITMASK) ? (in + in_len - vbytes) : nullptr;
        WriteValidMaskFallback(dst_valid_bits, desc->row_count, desc->validity_mode, vptr);
        return TQEX_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT) {
        if (in_len < sizeof(TzdbInnerVarcharFcDictHeader)) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        TzdbInnerVarcharFcDictHeader fh;
        std::memcpy(&fh, in, sizeof(fh));
        if (fh.dict_entries == 0u || fh.restart_interval == 0u || fh.bit_width > 32u) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint32_t ng = (fh.dict_entries + fh.restart_interval - 1u) / fh.restart_interval;
        const size_t off_ro = sizeof(fh);
        const size_t off_roo = off_ro + static_cast<size_t>(ng) * 4u;
        const size_t off_fc = off_roo + static_cast<size_t>(ng) * 4u;
        const size_t off_codes = off_fc + tzdb_align_up_u32(fh.fc_stream_bytes, 4u);
        if (off_codes + fh.codes_bytes > in_len ||
            fh.codes_bytes < tzdb_bitpack_bytes_u32(desc->row_count, fh.bit_width)) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        std::vector<uint8_t> dict_buf(fh.total_dict_bytes);
        std::vector<uint32_t> dict_off(fh.dict_entries + 1u, 0u);
        const uint8_t *fc = in + off_fc;
        for (uint32_t g = 0u; g < ng; ++g) {
            const uint32_t e_begin = g * fh.restart_interval;
            const uint32_t e_end =
                std::min<uint32_t>(e_begin + fh.restart_interval, fh.dict_entries);
            uint32_t fpos = tzdb_read_u32_le(in + off_ro + static_cast<size_t>(g) * 4u);
            uint32_t opos = tzdb_read_u32_le(in + off_roo + static_cast<size_t>(g) * 4u);
            if (fpos > fh.fc_stream_bytes || opos > fh.total_dict_bytes) {
                return TQEX_CODEC_ERR_CORRUPT_INPUT;
            }
            uint32_t prev_off = 0u;
            uint32_t prev_len = 0u;
            for (uint32_t e = e_begin; e < e_end; ++e) {
                if (fpos + 2u > fh.fc_stream_bytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
                const uint32_t lcp = fc[fpos++];
                uint32_t slen = fc[fpos++];
                if (slen == 255u) {
                    if (fpos + 4u > fh.fc_stream_bytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
                    slen = tzdb_read_u32_le(fc + fpos);
                    fpos += 4u;
                }
                if (lcp > prev_len || slen > fh.fc_stream_bytes - fpos) {
                    return TQEX_CODEC_ERR_CORRUPT_INPUT;
                }
                const uint32_t flen = lcp + slen;
                if (flen > fh.total_dict_bytes - opos) return TQEX_CODEC_ERR_CORRUPT_INPUT;
                dict_off[e] = opos;
                if (lcp > 0u) std::memcpy(dict_buf.data() + opos, dict_buf.data() + prev_off, lcp);
                if (slen > 0u) std::memcpy(dict_buf.data() + opos + lcp, fc + fpos, slen);
                prev_off = opos;
                prev_len = flen;
                fpos += slen;
                opos += flen;
                dict_off[e + 1u] = opos;
            }
        }
        const uint8_t *packed = in + off_codes;
        size_t need = 0u;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const uint32_t code = tzdb_unpack_u32(packed, r, fh.bit_width);
            if (code >= fh.dict_entries) return TQEX_CODEC_ERR_CORRUPT_INPUT;
            if (code != 0u) need += (dict_off[code + 1u] - dict_off[code]);
        }
        *out_total_bytes = need;
        if (need > 0u && (!dst_bytes || dst_bytes_cap < need)) return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
        if (dst_valid_bits) {
            const uint32_t words = (desc->row_count + 63u) / 64u;
            std::memset(dst_valid_bits, 0, static_cast<size_t>(words) * 8u);
        }
        uint32_t pos = 0u;
        dst_offsets[0] = 0u;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const uint32_t code = tzdb_unpack_u32(packed, r, fh.bit_width);
            if (code != 0u) {
                if (dst_valid_bits) dst_valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                const uint32_t d0 = dict_off[code];
                const uint32_t dlen = dict_off[code + 1u] - d0;
                if (dlen > 0u) {
                    std::memcpy(dst_bytes + pos, dict_buf.data() + d0, dlen);
                    pos += dlen;
                }
            }
            dst_offsets[r + 1u] = pos;
        }
        return TQEX_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
        if (in_len < sizeof(TzdbInnerVarcharDictSubstreamHeader)) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        TzdbInnerVarcharDictSubstreamHeader sh;
        std::memcpy(&sh, in, sizeof(sh));
        const uint64_t codes_bytes =
            static_cast<uint64_t>(sh.code_bytes) * static_cast<uint64_t>(desc->row_count);
        if (sh.num_rows != desc->row_count || sh.dict_entries == 0u ||
            (sh.code_bytes < 1u || sh.code_bytes > 3u)) {
            return TQEX_CODEC_ERR_CORRUPT_INPUT;
        }
        const size_t off_ends = sizeof(sh);
        std::vector<uint32_t> dict_ends(sh.dict_entries, 0u);
        std::vector<uint8_t> fc_dict_buf;
        const uint8_t *db = nullptr;
        const uint8_t *cp = nullptr;
        bool is_backwards = (sh.bytes_backwards != 0u);

        if (sh.ends_mode == 2u) {
            const uint32_t ng =
                (sh.dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) / TZDB_FC_RESTART_INTERVAL;
            const uint32_t exp_ends_bytes = ng * 8u;
            const size_t off_ro = off_ends;
            const size_t off_roo = off_ro + static_cast<size_t>(ng) * 4u;
            const size_t off_fc = off_ends + tzdb_align_up_u64(sh.ends_bytes, 8u);
            const size_t off_codes = off_fc + tzdb_align_up_u64(sh.fc_stream_bytes, 8u);
            if (sh.bytes_backwards != 2u || sh.ends_bytes != exp_ends_bytes ||
                off_codes + codes_bytes > in_len) {
                return TQEX_CODEC_ERR_CORRUPT_INPUT;
            }
            fc_dict_buf.resize(sh.total_dict_bytes);
            const uint8_t *fc = in + off_fc;
            for (uint32_t g = 0u; g < ng; ++g) {
                const uint32_t e_begin = g * TZDB_FC_RESTART_INTERVAL;
                const uint32_t e_end =
                    std::min<uint32_t>(e_begin + TZDB_FC_RESTART_INTERVAL, sh.dict_entries);
                uint32_t fpos = tzdb_read_u32_le(in + off_ro + static_cast<size_t>(g) * 4u);
                uint32_t opos = tzdb_read_u32_le(in + off_roo + static_cast<size_t>(g) * 4u);
                if (fpos > sh.fc_stream_bytes || opos > sh.total_dict_bytes) {
                    return TQEX_CODEC_ERR_CORRUPT_INPUT;
                }
                uint32_t prev_off = 0u;
                uint32_t prev_len = 0u;
                for (uint32_t e = e_begin; e < e_end; ++e) {
                    if (fpos + 2u > sh.fc_stream_bytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
                    const uint32_t lcp = fc[fpos++];
                    uint32_t slen = fc[fpos++];
                    if (slen == 255u) {
                        if (fpos + 4u > sh.fc_stream_bytes) return TQEX_CODEC_ERR_CORRUPT_INPUT;
                        slen = tzdb_read_u32_le(fc + fpos);
                        fpos += 4u;
                    }
                    if (lcp > prev_len || slen > sh.fc_stream_bytes - fpos) {
                        return TQEX_CODEC_ERR_CORRUPT_INPUT;
                    }
                    const uint32_t flen = lcp + slen;
                    if (flen > sh.total_dict_bytes - opos) return TQEX_CODEC_ERR_CORRUPT_INPUT;
                    if (lcp > 0u) {
                        std::memcpy(fc_dict_buf.data() + opos, fc_dict_buf.data() + prev_off, lcp);
                    }
                    if (slen > 0u) {
                        std::memcpy(fc_dict_buf.data() + opos + lcp, fc + fpos, slen);
                    }
                    prev_off = opos;
                    prev_len = flen;
                    fpos += slen;
                    opos += flen;
                    dict_ends[e] = opos;
                }
            }
            db = fc_dict_buf.empty() ? nullptr : fc_dict_buf.data();
            cp = in + off_codes;
            is_backwards = false;
        } else {
            const uint32_t exp_ends_bytes =
                (sh.ends_mode == 1u) ? (sh.dict_entries * 2u) : (sh.dict_entries * 4u);
            const size_t off_bytes = off_ends + tzdb_align_up_u64(sh.ends_bytes, 8u);
            const size_t off_codes = off_bytes + tzdb_align_up_u64(sh.total_dict_bytes, 8u);
            if ((sh.ends_mode != 0u && sh.ends_mode != 1u) || sh.ends_bytes != exp_ends_bytes ||
                off_codes + codes_bytes > in_len) {
                return TQEX_CODEC_ERR_CORRUPT_INPUT;
            }
            if (sh.ends_mode == 0u) {
                std::memcpy(dict_ends.data(), in + off_ends,
                            static_cast<size_t>(sh.dict_entries) * sizeof(uint32_t));
            } else {
                uint32_t acc = 0u;
                for (uint32_t e = 0u; e < sh.dict_entries; ++e) {
                    const uint32_t ln = static_cast<uint32_t>(
                        ReadU16Le(in + off_ends + static_cast<size_t>(e) * 2u));
                    if (ln > sh.total_dict_bytes - acc) return TQEX_CODEC_ERR_CORRUPT_INPUT;
                    acc += ln;
                    dict_ends[e] = acc;
                }
            }
            db = in + off_bytes;
            cp = in + off_codes;
        }
        if (dict_ends[0] != 0u) return TQEX_CODEC_ERR_CORRUPT_INPUT;
        auto read_code = [&](uint32_t r) -> uint32_t {
            uint32_t c = static_cast<uint32_t>(cp[r]);
            if (sh.code_bytes >= 2u) {
                c |= static_cast<uint32_t>(cp[static_cast<size_t>(desc->row_count) + r]) << 8u;
            }
            if (sh.code_bytes >= 3u) {
                c |= static_cast<uint32_t>(cp[static_cast<size_t>(desc->row_count) * 2u + r])
                     << 16u;
            }
            return c;
        };
        size_t need = 0u;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const uint32_t code = read_code(r);
            if (code >= sh.dict_entries) return TQEX_CODEC_ERR_CORRUPT_INPUT;
            if (code != 0u) need += (dict_ends[code] - dict_ends[code - 1u]);
        }
        *out_total_bytes = need;
        if (need > 0u && (!dst_bytes || dst_bytes_cap < need)) return TQEX_CODEC_ERR_OUTPUT_OVERFLOW;
        if (dst_valid_bits) {
            const uint32_t words = (desc->row_count + 63u) / 64u;
            std::memset(dst_valid_bits, 0, static_cast<size_t>(words) * 8u);
        }
        uint32_t pos = 0u;
        dst_offsets[0] = 0u;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const uint32_t code = read_code(r);
            if (code != 0u) {
                if (dst_valid_bits) dst_valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                const uint32_t e0 = dict_ends[code - 1u];
                const uint32_t e1 = dict_ends[code];
                const uint32_t dlen = e1 - e0;
                if (dlen > 0u) {
                    const uint8_t *sp =
                        is_backwards ? (db + (sh.total_dict_bytes - e1)) : (db + e0);
                    std::memcpy(dst_bytes + pos, sp, dlen);
                    pos += dlen;
                }
            }
            dst_offsets[r + 1u] = pos;
        }
        return TQEX_CODEC_OK;
    }
    return TQEX_CODEC_ERR_UNSUPPORTED;
}

inline bool BitValid(const uint64_t *valid_bits, uint32_t idx) {
    if (!valid_bits) return true;
    return ((valid_bits[idx >> 6u] >> (idx & 63u)) & 1ULL) != 0ULL;
}

// ============================================================================
// Coalesced Disk Span Planning
// ============================================================================

struct ChunkReadItem {
    uint64_t file_offset;
    uint32_t compressed_bytes;
    uint32_t req_slot;
};

struct CoalescedSpan {
    uint64_t aligned_off;
    uint64_t aligned_len;
    size_t item_begin;
    size_t item_end;
};

bool PlanCoalescedSpans(const TzdbTableHandle &handle, uint32_t col_idx, const uint32_t *rg_ids,
                        uint32_t num_rgs, std::vector<ChunkReadItem> &items_out,
                        std::vector<CoalescedSpan> &spans_out, uint32_t &eff_count_out,
                        std::string &err) {
    if (col_idx >= handle.num_cols()) {
        err = "tzdb column index out of range";
        return false;
    }
    const uint32_t total_rgs = handle.rg_count();
    eff_count_out = (rg_ids == nullptr) ? total_rgs : num_rgs;
    items_out.clear();
    spans_out.clear();
    if (eff_count_out == 0u) {
        return true;
    }
    items_out.reserve(eff_count_out);
    for (uint32_t i = 0u; i < eff_count_out; ++i) {
        const uint32_t rg = (rg_ids == nullptr) ? i : rg_ids[i];
        if (rg >= total_rgs) {
            err = "tzdb row-group index out of range";
            return false;
        }
        const TzdbChunkDesc &cd = handle.chunk(col_idx, rg);
        if (cd.compressed_bytes == 0u) {
            continue;
        }
        if (cd.file_offset > handle.file_size() ||
            static_cast<uint64_t>(cd.compressed_bytes) > handle.file_size() - cd.file_offset) {
            err = "tzdb chunk file range exceeds file size";
            return false;
        }
        ChunkReadItem it;
        it.file_offset = cd.file_offset;
        it.compressed_bytes = cd.compressed_bytes;
        it.req_slot = i;
        items_out.push_back(it);
    }
    if (items_out.empty()) {
        return true;
    }

    std::sort(items_out.begin(), items_out.end(),
              [](const ChunkReadItem &a, const ChunkReadItem &b) {
                  return a.file_offset < b.file_offset;
              });

    size_t i = 0u;
    while (i < items_out.size()) {
        const uint64_t span_start = items_out[i].file_offset;
        uint64_t span_end = span_start + items_out[i].compressed_bytes;
        const size_t begin = i;
        ++i;
        while (i < items_out.size()) {
            const uint64_t next_start = items_out[i].file_offset;
            const uint64_t next_end = next_start + items_out[i].compressed_bytes;
            // Coalesce contiguous chunks or chunks sharing the same 4 KiB O_DIRECT page.
            if (next_start <= tzdb_align_up_u64(span_end, TZDB_BLOCK_ALIGN)) {
                if (next_end > span_end) {
                    span_end = next_end;
                }
                ++i;
            } else {
                break;
            }
        }
        const uint64_t aoff = span_start & ~static_cast<uint64_t>(TZDB_BLOCK_ALIGN - 1u);
        uint64_t aend = tzdb_align_up_u64(span_end, TZDB_BLOCK_ALIGN);
        if (aend > handle.file_size()) {
            aend = handle.file_size();
        }
        CoalescedSpan sp;
        sp.aligned_off = aoff;
        sp.aligned_len = aend - aoff;
        sp.item_begin = begin;
        sp.item_end = i;
        spans_out.push_back(sp);
    }
    return true;
}

// ============================================================================
// CPU Fallback Encoders (Exact ZoneMap + Bloom64 Match With GPU Encoders)
// ============================================================================

inline uint64_t LoadFixedRawU64Host(const uint8_t *data, uint32_t elem_bytes, uint32_t idx,
                                    bool is_signed_int) {
    const uint8_t *p = data + static_cast<size_t>(idx) * elem_bytes;
    if (elem_bytes == 1u) {
        return is_signed_int
                   ? static_cast<uint64_t>(static_cast<int64_t>(*reinterpret_cast<const int8_t *>(p)))
                   : static_cast<uint64_t>(p[0]);
    }
    if (elem_bytes == 2u) {
        uint16_t v = 0u;
        std::memcpy(&v, p, 2u);
        return is_signed_int
                   ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(v)))
                   : static_cast<uint64_t>(v);
    }
    if (elem_bytes == 4u) {
        uint32_t v = 0u;
        std::memcpy(&v, p, 4u);
        return is_signed_int
                   ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v)))
                   : static_cast<uint64_t>(v);
    }
    uint64_t v = 0ULL;
    std::memcpy(&v, p, 8u);
    return v;
}

void EncodeFixedRgCpuFallback(const TzdbFixedEncodeInput &in, std::vector<uint8_t> &out_bytes,
                              TzdbChunkDesc &out_desc, TzdbRgAggStats *out_agg = nullptr) {
    std::memset(&out_desc, 0, sizeof(out_desc));
    if (out_agg) std::memset(out_agg, 0, sizeof(*out_agg));
    out_desc.row_start = in.row_start;
    out_desc.row_count = in.row_count;
    out_desc.outer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
    out_desc.extra_u32_1 = in.elem_bytes;

    const uint8_t *data = static_cast<const uint8_t *>(in.data);
    const uint32_t eb = in.elem_bytes;
    const bool is_signed_int = (in.is_signed != 0u) && (in.is_floating == 0u);

    uint64_t null_count = 0ULL;
    uint64_t bloom = 0ULL;
    bool has_valid = false;
    bool all_same = true;
    uint8_t first_val_bytes[16];
    std::memset(first_val_bytes, 0, sizeof(first_val_bytes));

    int64_t min_i64 = std::numeric_limits<int64_t>::max();
    int64_t max_i64 = std::numeric_limits<int64_t>::min();
    uint64_t min_u64 = std::numeric_limits<uint64_t>::max();
    uint64_t max_u64 = 0ULL;
    double min_f64 = std::numeric_limits<double>::infinity();
    double max_f64 = -std::numeric_limits<double>::infinity();
    bool has_float_mm = false;
    bool hugeint_fits_i64 = (eb == 16u);
    uint64_t sum_lo = 0ULL;
    int64_t sum_hi = 0LL;
    double sum_f64 = 0.0;
    bool float_non_finite = false;
    uint32_t min_count = 0u;
    uint32_t max_count = 0u;
    bool has_num_mm = false;

    for (uint32_t r = 0u; r < in.row_count; ++r) {
        const bool valid = (in.has_null == 0u) || BitValid(in.valid_bits, r);
        if (!valid) {
            ++null_count;
            continue;
        }
        const uint8_t *vp = data + static_cast<size_t>(r) * eb;
        if (!has_valid) {
            std::memcpy(first_val_bytes, vp, eb);
            has_valid = true;
        } else if (all_same && std::memcmp(first_val_bytes, vp, eb) != 0) {
            all_same = false;
        }

        if (eb == 16u) {
            const uint64_t h = tzdb_hash_bytes64(vp, 16u);
            bloom = tzdb_bloom64_add_hash(bloom, h);
            uint64_t lo = 0ULL;
            int64_t hi = 0;
            std::memcpy(&lo, vp, 8u);
            std::memcpy(&hi, vp + 8u, 8u);
            const int64_t expected_hi = (static_cast<int64_t>(lo) < 0) ? -1LL : 0LL;
            if (hi != expected_hi) {
                hugeint_fits_i64 = false;
            } else if (hugeint_fits_i64) {
                const int64_t sv = static_cast<int64_t>(lo);
                if (sv < min_i64) min_i64 = sv;
                if (sv > max_i64) max_i64 = sv;
            }
        } else {
            const uint64_t raw_u64 = LoadFixedRawU64Host(data, eb, r, is_signed_int);
            bloom = tzdb_bloom64_add_hash(bloom, tzdb_mix64(raw_u64));
            if (in.is_floating != 0u) {
                double dv = 0.0;
                if (eb == 4u) {
                    float fv = 0.0f;
                    std::memcpy(&fv, vp, 4u);
                    dv = static_cast<double>(fv);
                } else {
                    std::memcpy(&dv, vp, 8u);
                }
                if (!std::isfinite(dv)) {
                    float_non_finite = true;
                } else {
                    sum_f64 += dv;
                }
                if (!std::isnan(dv)) {
                    if (!has_float_mm) {
                        min_f64 = dv;
                        max_f64 = dv;
                        min_count = 1u;
                        max_count = 1u;
                        has_float_mm = true;
                    } else {
                        if (dv < min_f64) {
                            min_f64 = dv;
                            min_count = 1u;
                        } else if (dv == min_f64) {
                            ++min_count;
                        }
                        if (dv > max_f64) {
                            max_f64 = dv;
                            max_count = 1u;
                        } else if (dv == max_f64) {
                            ++max_count;
                        }
                    }
                }
            } else if (is_signed_int) {
                const int64_t sv = static_cast<int64_t>(raw_u64);
                AddSignedTo128(sum_lo, sum_hi, sv);
                if (!has_num_mm) {
                    min_i64 = sv;
                    max_i64 = sv;
                    min_count = 1u;
                    max_count = 1u;
                    has_num_mm = true;
                } else {
                    if (sv < min_i64) {
                        min_i64 = sv;
                        min_count = 1u;
                    } else if (sv == min_i64) {
                        ++min_count;
                    }
                    if (sv > max_i64) {
                        max_i64 = sv;
                        max_count = 1u;
                    } else if (sv == max_i64) {
                        ++max_count;
                    }
                }
            } else {
                AddUnsignedTo128(sum_lo, sum_hi, raw_u64);
                if (!has_num_mm) {
                    min_u64 = raw_u64;
                    max_u64 = raw_u64;
                    min_count = 1u;
                    max_count = 1u;
                    has_num_mm = true;
                } else {
                    if (raw_u64 < min_u64) {
                        min_u64 = raw_u64;
                        min_count = 1u;
                    } else if (raw_u64 == min_u64) {
                        ++min_count;
                    }
                    if (raw_u64 > max_u64) {
                        max_u64 = raw_u64;
                        max_count = 1u;
                    } else if (raw_u64 == max_u64) {
                        ++max_count;
                    }
                }
            }
        }
    }

    if (out_agg) {
        if (eb <= 8u) {
            if (in.is_floating != 0u) {
                if (!float_non_finite) {
                    std::memcpy(&out_agg->sum_lo, &sum_f64, 8u);
                    out_agg->sum_hi = 0LL;
                    out_agg->flags |= (TZDB_RG_AGG_FLAG_HAS_SUM | TZDB_RG_AGG_FLAG_SUM_F64);
                }
                if (has_float_mm || !has_valid) {
                    out_agg->min_count = min_count;
                    out_agg->max_count = max_count;
                    out_agg->flags |= TZDB_RG_AGG_FLAG_HAS_EXT_CNT;
                }
            } else {
                out_agg->sum_lo = sum_lo;
                out_agg->sum_hi = sum_hi;
                out_agg->min_count = min_count;
                out_agg->max_count = max_count;
                out_agg->flags |= (TZDB_RG_AGG_FLAG_HAS_SUM | TZDB_RG_AGG_FLAG_HAS_EXT_CNT);
            }
        }
    }

    out_desc.zone_map.null_count = null_count;
    out_desc.zone_map.bloom64 = bloom;
    if (!has_valid && in.row_count > 0u) {
        out_desc.validity_mode = TZDB_VAL_ALL_NULL;
        out_desc.inner_codec = TZDB_INNER_CONSTANT;
        out_desc.uncompressed_bytes = 0u;
        out_desc.compressed_bytes = 0u;
        out_bytes.clear();
        return;
    }

    if (has_valid) {
        if (in.is_floating != 0u) {
            out_desc.zone_map.is_floating = 1u;
            if (has_float_mm) {
                out_desc.zone_map.has_min_max = 1u;
                out_desc.zone_map.min_f64 = min_f64;
                out_desc.zone_map.max_f64 = max_f64;
            }
        } else if (eb == 16u) {
            if (hugeint_fits_i64) {
                out_desc.zone_map.has_min_max = 1u;
                out_desc.zone_map.min_i64 = min_i64;
                out_desc.zone_map.max_i64 = max_i64;
            }
        } else if (is_signed_int) {
            out_desc.zone_map.has_min_max = 1u;
            out_desc.zone_map.min_i64 = min_i64;
            out_desc.zone_map.max_i64 = max_i64;
        } else {
            out_desc.zone_map.has_min_max = 1u;
            out_desc.zone_map.is_unsigned = 1u;
            std::memcpy(&out_desc.zone_map.min_i64, &min_u64, 8u);
            std::memcpy(&out_desc.zone_map.max_i64, &max_u64, 8u);
        }
    }

    const bool need_vbits = (null_count > 0ULL);
    out_desc.validity_mode = need_vbits ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
    const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(in.row_count) : 0u;

    if (has_valid && all_same && in.row_count > 0u) {
        out_desc.inner_codec = TZDB_INNER_CONSTANT;
        const uint32_t data_bytes = (eb == 16u) ? 16u : 8u;
        const uint32_t total =
            need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
        out_bytes.assign(total, 0u);
        std::memcpy(out_bytes.data(), first_val_bytes, eb);
        if (need_vbits) {
            std::memcpy(out_bytes.data() + tzdb_align_up_u32(data_bytes, 8u), in.valid_bits, vbytes);
        }
    } else {
        out_desc.inner_codec = TZDB_INNER_RAW_FIXED;
        TzdbInnerRawFixedHeader hdr;
        std::memset(&hdr, 0, sizeof(hdr));
        hdr.num_rows = in.row_count;
        hdr.elem_bytes = eb;
        const uint32_t data_bytes = static_cast<uint32_t>(sizeof(hdr)) + in.row_count * eb;
        const uint32_t total =
            need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
        out_bytes.assign(total, 0u);
        std::memcpy(out_bytes.data(), &hdr, sizeof(hdr));
        if (in.row_count > 0u) {
            std::memcpy(out_bytes.data() + sizeof(hdr), data, static_cast<size_t>(in.row_count) * eb);
        }
        if (need_vbits) {
            std::memcpy(out_bytes.data() + tzdb_align_up_u32(data_bytes, 8u), in.valid_bits, vbytes);
        }
    }
    out_desc.uncompressed_bytes = static_cast<uint32_t>(out_bytes.size());
    out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
}

void EncodeVarcharRgCpuFallback(const TzdbVarcharEncodeInput &in, std::vector<uint8_t> &out_bytes,
                                TzdbChunkDesc &out_desc, TzdbRgAggStats *out_agg = nullptr) {
    std::memset(&out_desc, 0, sizeof(out_desc));
    if (out_agg) std::memset(out_agg, 0, sizeof(*out_agg));
    out_desc.row_start = in.row_start;
    out_desc.row_count = in.row_count;
    out_desc.outer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);

    uint64_t null_count = 0ULL;
    uint64_t bloom = 0ULL;
    bool has_valid = false;
    uint64_t min_p8 = std::numeric_limits<uint64_t>::max();
    uint64_t max_p8 = 0ULL;
    uint32_t empty_cnt = 0u;
    for (uint32_t r = 0u; r < in.row_count; ++r) {
        const bool valid = (in.has_null == 0u) || BitValid(in.valid_bits, r);
        if (!valid) {
            ++null_count;
            continue;
        }
        const uint32_t b0 = in.offsets[r];
        const uint32_t blen = in.offsets[r + 1u] - b0;
        if (blen == 0u) ++empty_cnt;
        const uint8_t *sp = (blen > 0u) ? (in.bytes + b0) : nullptr;
        bloom = tzdb_bloom64_add_hash(bloom, tzdb_hash_bytes64(sp, blen));
        const uint64_t p8 = tzdb_str_prefix8_be(sp, blen);
        if (!has_valid) {
            min_p8 = p8;
            max_p8 = p8;
            has_valid = true;
        } else {
            if (p8 < min_p8) min_p8 = p8;
            if (p8 > max_p8) max_p8 = p8;
        }
    }
    if (out_agg) {
        out_agg->empty_str_count = empty_cnt;
        out_agg->flags |= TZDB_RG_AGG_FLAG_HAS_EXT_CNT;
    }
    out_desc.zone_map.null_count = null_count;
    out_desc.zone_map.bloom64 = bloom;
    if (has_valid) {
        out_desc.zone_map.has_min_max = 1u;
        out_desc.zone_map.min_str8 = min_p8;
        out_desc.zone_map.max_str8 = max_p8;
    }

    if (!has_valid && in.row_count > 0u) {
        out_desc.validity_mode = TZDB_VAL_ALL_NULL;
        out_desc.inner_codec = TZDB_INNER_VARCHAR_CONSTANT;
        out_desc.uncompressed_bytes = 0u;
        out_desc.compressed_bytes = 0u;
        out_bytes.clear();
        return;
    }

    const bool need_vbits = (null_count > 0ULL);
    const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(in.row_count) : 0u;
    TzdbInnerVarcharRawHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.num_rows = in.row_count;
    hdr.total_bytes = in.bytes_len;

    const size_t off_bytes = (static_cast<size_t>(in.row_count) + 1u) * sizeof(uint32_t);
    const uint32_t data_bytes =
        static_cast<uint32_t>(sizeof(hdr) + off_bytes + static_cast<size_t>(in.bytes_len));
    const uint32_t total = need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;

    out_bytes.assign(total, 0u);
    std::memcpy(out_bytes.data(), &hdr, sizeof(hdr));
    std::memcpy(out_bytes.data() + sizeof(hdr), in.offsets, off_bytes);
    if (in.bytes_len > 0u) {
        std::memcpy(out_bytes.data() + sizeof(hdr) + off_bytes, in.bytes, in.bytes_len);
    }
    if (need_vbits) {
        std::memcpy(out_bytes.data() + tzdb_align_up_u32(data_bytes, 8u), in.valid_bits, vbytes);
    }

    out_desc.inner_codec = TZDB_INNER_VARCHAR_RAW;
    out_desc.validity_mode = need_vbits ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
    out_desc.extra_u32_0 = in.row_count + 1u;
    out_desc.extra_u32_1 = in.bytes_len;
    out_desc.uncompressed_bytes = total;
    out_desc.compressed_bytes = total;
}

// ============================================================================
// Fast General CPU Inner + 64 KiB Substream Zstd/LZ4 Outer Encoders (Multi-Core)
// ============================================================================

// Fast ~100 ns 512-byte histogram + 4-byte-repeat compressibility classifier.
// Returns +1 (clearly compressible), -1 (maximally uniform random), or 0 (borderline).
inline int ClassifyWindow512Entropy(const uint8_t *s) {
    uint16_t hist[256];
    std::memset(hist, 0, sizeof(hist));
    uint32_t m4_tab[256];
    std::memset(m4_tab, 0, sizeof(m4_tab));
    uint32_t match4 = 0u;
    for (uint32_t i = 0u; i < 508u; i += 2u) {
        ++hist[s[i]];
        ++hist[s[i + 1u]];
        uint32_t w = 0u;
        std::memcpy(&w, s + i, 4u);
        if (w == 0u) {
            ++match4;
        } else {
            const uint32_t slot = (w * 2654435761u) >> 24u;
            if (m4_tab[slot] == w) {
                ++match4;
            } else {
                m4_tab[slot] = w;
            }
        }
    }
    ++hist[s[508]];
    ++hist[s[509]];
    ++hist[s[510]];
    ++hist[s[511]];
    if (match4 >= 4u) return 1;
    uint32_t distinct = 0u;
    uint32_t sum_sq = 0u;
    for (uint32_t b = 0u; b < 256u; ++b) {
        const uint32_t c = hist[b];
        if (c > 0u) {
            ++distinct;
            sum_sq += c * c;
        }
    }
    if (distinct < 196u || sum_sq >= 1950u) return 1;
    if (distinct >= 216u && sum_sq < 1680u && match4 == 0u) return -1;
    return 0;
}

inline int FastBlockCompressibilityClass(const uint8_t *src_p, uint32_t rlen) {
    const int c1 = ClassifyWindow512Entropy(src_p);
    if (c1 > 0) return 1;
    const int c2 = ClassifyWindow512Entropy(src_p + (rlen >> 1u) - 256u);
    if (c2 > 0) return 1;
    if (c1 < 0 && c2 < 0) return -1;
    return 0;
}

void CompressOuterSubstreamsCpu(const uint8_t *inner, uint32_t inner_len,
                                const std::vector<uint32_t> &substream_ends,
                                uint32_t outer_codec_pref, std::vector<uint8_t> &out_bytes,
                                uint8_t &out_outer_codec) {
    out_outer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
    if (inner_len == 0u) {
        out_bytes.clear();
        return;
    }
    if (outer_codec_pref == TQEX_TZDB_OUTER_PREF_NONE || inner_len < 512u) {
        out_bytes.assign(inner, inner + inner_len);
        return;
    }

    const bool use_zstd = (outer_codec_pref == TQEX_TZDB_OUTER_PREF_AUTO ||
                           outer_codec_pref == TQEX_TZDB_OUTER_PREF_ZSTD);
    const uint8_t target_codec =
        use_zstd ? static_cast<uint8_t>(TQEX_CODEC_ZSTD) : static_cast<uint8_t>(TQEX_CODEC_LZ4_RAW);

    // Split each substream into <= max_blk_bytes: large Zstd chunks (>= 256 KiB) use 512 KiB
    // blocks with windowLog=19 (dedicated CCtx) for strong cross-string LZ77 dictionary sharing,
    // while smaller blocks (<= 128 KiB) stay L2-cache-hot with windowLog=17 (dedicated small CCtx,
    // eliminating per-chunk ZSTD_CCtx hash-table resets/reallocations!).
    constexpr uint32_t kTzdbZstdBlockBytes = 524288u; // 512 KiB (matches windowLog=19)
    const bool large_zstd = use_zstd && (inner_len >= 262144u);
    const uint32_t max_blk_bytes = large_zstd ? kTzdbZstdBlockBytes : TZDB_MICROBLOCK_BYTES;
    ThreadLocalZstdCtx &tl = GetThreadLocalZstdCtx();
    std::vector<std::pair<uint32_t, uint32_t>> &ranges = tl.comp_ranges;
    ranges.clear();
    uint32_t cur = 0u;
    for (size_t si = 0u; si < substream_ends.size(); ++si) {
        uint32_t end = substream_ends[si];
        if (end > inner_len) end = inner_len;
        while (cur < end) {
            const uint32_t blk = std::min<uint32_t>(max_blk_bytes, end - cur);
            ranges.push_back(std::make_pair(cur, blk));
            cur += blk;
        }
    }
    while (cur < inner_len) {
        const uint32_t blk = std::min<uint32_t>(max_blk_bytes, inner_len - cur);
        ranges.push_back(std::make_pair(cur, blk));
        cur += blk;
    }

    const uint32_t num_blocks = static_cast<uint32_t>(ranges.size());
    if (num_blocks == 0u) {
        out_bytes.assign(inner, inner + inner_len);
        return;
    }

    const size_t hdr_total =
        sizeof(TzdbOuterFrameHeader) + static_cast<size_t>(num_blocks) * sizeof(TzdbOuterBlockDesc);
    if (hdr_total + 32u >= inner_len) {
        out_bytes.assign(inner, inner + inner_len);
        return;
    }

    duckdb_zstd::ZSTD_CCtx *cctx_large = nullptr;
    duckdb_zstd::ZSTD_CCtx *cctx_small = nullptr;
    duckdb_zstd::ZSTD_CCtx *probe_cctx = nullptr;
    if (use_zstd) {
        const int base_lvl = GetTzdbZstdLevel();
        if (large_zstd) {
            cctx_large = tl.EnsureCCtx(base_lvl, 19);
        }
        cctx_small = tl.EnsureSmallCCtx(base_lvl < 1 ? base_lvl : 1);
        probe_cctx = tl.EnsureProbeCCtx();
    }

    RawPodBuf<uint8_t> &scratch = tl.comp_scratch;
    const size_t max_blk_comp =
        use_zstd ? duckdb_zstd::ZSTD_compressBound(max_blk_bytes)
                 : static_cast<size_t>(duckdb_lz4::LZ4_compressBound(max_blk_bytes));
    if (scratch.size() < max_blk_comp + 64u) scratch.resize_uninit(max_blk_comp + 64u);

    auto try_compress_block = [&](const uint8_t *src_p, uint32_t rlen, uint8_t *dst_p,
                                  size_t dst_cap, uint32_t &out_clen, uint8_t &out_codec) -> bool {
        out_clen = rlen;
        out_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
        if (rlen < 128u) return false;
        if (use_zstd) {
            duckdb_zstd::ZSTD_CCtx *cctx =
                (large_zstd && rlen > TZDB_MICROBLOCK_BYTES) ? cctx_large : cctx_small;
            if (!cctx) return false;
            if (rlen >= 65536u) {
                // Fast ~100-200 ns 2x512-byte entropy & 4-byte-repeat classifier skips the 4 KiB
                // ZSTD_compress2 probe on both clearly compressible (~85%) and maximally uniform
                // random (~13%) blocks; falls back to probe_cctx only on rare borderline blocks.
                const int cls = FastBlockCompressibilityClass(src_p, rlen);
                if (cls < 0) {
                    return false;
                }
                if (cls == 0 && probe_cctx) {
                    constexpr uint32_t kProbeBytes = 4096u;
                    const size_t p1 = duckdb_zstd::ZSTD_compress2(
                        probe_cctx, scratch.data(), scratch.size(), src_p, kProbeBytes);
                    if (duckdb_zstd::ZSTD_isError(p1) || p1 * 100u > kProbeBytes * 97u) {
                        const uint8_t *mid_p = src_p + (rlen >> 1u) - (kProbeBytes >> 1u);
                        const size_t p2 = duckdb_zstd::ZSTD_compress2(
                            probe_cctx, scratch.data(), scratch.size(), mid_p, kProbeBytes);
                        if (duckdb_zstd::ZSTD_isError(p2) || p2 * 100u > kProbeBytes * 97u) {
                            return false;
                        }
                    }
                }
            }
            const size_t zrc = duckdb_zstd::ZSTD_compress2(cctx, dst_p, dst_cap, src_p, rlen);
            if (!duckdb_zstd::ZSTD_isError(zrc) && zrc + 16u < static_cast<size_t>(rlen) &&
                zrc * 100u <= static_cast<size_t>(rlen) * 92u) {
                out_clen = static_cast<uint32_t>(zrc);
                out_codec = target_codec;
                return true;
            }
            return false;
        }
        if (!use_zstd) {
            const int lrc = duckdb_lz4::LZ4_compress_default(
                reinterpret_cast<const char *>(src_p), reinterpret_cast<char *>(dst_p),
                static_cast<int>(rlen), static_cast<int>(dst_cap));
            if (lrc > 0 && static_cast<uint32_t>(lrc) + 16u < rlen &&
                static_cast<size_t>(lrc) * 100u <= static_cast<size_t>(rlen) * 92u) {
                out_clen = static_cast<uint32_t>(lrc);
                out_codec = target_codec;
                return true;
            }
        }
        return false;
    };

    // Fast 1-block path (most numeric & small VARCHAR chunks): skip intermediate `payload` buffer!
    if (num_blocks == 1u) {
        const uint32_t off = ranges[0].first;
        const uint32_t rlen = ranges[0].second;
        uint32_t clen = rlen;
        uint8_t bcodec = static_cast<uint8_t>(TQEX_CODEC_NONE);
        const bool ok = try_compress_block(inner + off, rlen, scratch.data(), scratch.size(), clen,
                                           bcodec);
        const size_t framed_total = hdr_total + static_cast<size_t>(clen);
        if (!ok || framed_total + 32u >= inner_len ||
            framed_total * 100u > static_cast<size_t>(inner_len) * 90u) {
            out_bytes.assign(inner, inner + inner_len);
            return;
        }
        TzdbOuterFrameHeader fhdr;
        std::memset(&fhdr, 0, sizeof(fhdr));
        fhdr.magic = TZDB_OUTER_FRAME_MAGIC;
        fhdr.num_blocks = 1u;
        fhdr.uncompressed_bytes = inner_len;
        fhdr.block_size = max_blk_bytes;

        TzdbOuterBlockDesc bd;
        std::memset(&bd, 0, sizeof(bd));
        bd.payload_offset = 0u;
        bd.compressed_bytes = clen;
        bd.uncompressed_bytes = rlen;
        bd.codec = bcodec;

        out_bytes.clear();
        out_bytes.reserve(framed_total);
        const uint8_t *fhdr_p = reinterpret_cast<const uint8_t *>(&fhdr);
        const uint8_t *bd_p = reinterpret_cast<const uint8_t *>(&bd);
        out_bytes.insert(out_bytes.end(), fhdr_p, fhdr_p + sizeof(fhdr));
        out_bytes.insert(out_bytes.end(), bd_p, bd_p + sizeof(bd));
        out_bytes.insert(out_bytes.end(), scratch.data(), scratch.data() + clen);
        out_outer_codec = target_codec;
        return;
    }

    // Multi-block path: compress directly into `tl.comp_payload` (zero scratch->payload memcpy!).
    std::vector<TzdbOuterBlockDesc> &bdescs = tl.comp_bdescs;
    bdescs.resize(num_blocks);
    RawPodBuf<uint8_t> &payload = tl.comp_payload;
    payload.clear();
    if (payload.capacity() < static_cast<size_t>(inner_len) + max_blk_comp + 64u) {
        payload.reserve(static_cast<size_t>(inner_len) + max_blk_comp + 64u);
    }

    bool any_compressed = false;
    size_t pay_size = 0u;
    for (uint32_t b = 0u; b < num_blocks; ++b) {
        const uint32_t off = ranges[b].first;
        const uint32_t rlen = ranges[b].second;
        const uint8_t *src_p = inner + off;

        const size_t blk_cap = std::max<size_t>(max_blk_comp, static_cast<size_t>(rlen)) + 64u;
        payload.resize_uninit(pay_size + blk_cap);

        uint32_t clen = rlen;
        uint8_t bcodec = static_cast<uint8_t>(TQEX_CODEC_NONE);
        if (try_compress_block(src_p, rlen, payload.data() + pay_size, blk_cap, clen, bcodec)) {
            any_compressed = true;
        } else {
            std::memcpy(payload.data() + pay_size, src_p, rlen);
            clen = rlen;
        }

        TzdbOuterBlockDesc &bd = bdescs[b];
        std::memset(&bd, 0, sizeof(bd));
        bd.payload_offset = static_cast<uint32_t>(pay_size);
        bd.compressed_bytes = clen;
        bd.uncompressed_bytes = rlen;
        bd.codec = bcodec;
        pay_size += clen;
    }
    payload.resize_uninit(pay_size);

    const size_t framed_total = hdr_total + pay_size;
    if (!any_compressed || framed_total + 32u >= inner_len ||
        framed_total * 100u > static_cast<size_t>(inner_len) * 90u) {
        out_bytes.assign(inner, inner + inner_len);
        return;
    }

    TzdbOuterFrameHeader fhdr;
    std::memset(&fhdr, 0, sizeof(fhdr));
    fhdr.magic = TZDB_OUTER_FRAME_MAGIC;
    fhdr.num_blocks = num_blocks;
    fhdr.uncompressed_bytes = inner_len;
    fhdr.block_size = max_blk_bytes;

    out_bytes.clear();
    out_bytes.reserve(framed_total);
    const uint8_t *fhdr_p = reinterpret_cast<const uint8_t *>(&fhdr);
    const uint8_t *bdescs_p = reinterpret_cast<const uint8_t *>(bdescs.data());
    out_bytes.insert(out_bytes.end(), fhdr_p, fhdr_p + sizeof(fhdr));
    out_bytes.insert(out_bytes.end(), bdescs_p,
                     bdescs_p + static_cast<size_t>(num_blocks) * sizeof(TzdbOuterBlockDesc));
    if (pay_size > 0u) {
        out_bytes.insert(out_bytes.end(), payload.data(), payload.data() + pay_size);
    }
    out_outer_codec = target_codec;
}

inline uint64_t LoadFixedU64Cpu(const uint8_t *vp, uint32_t eb, bool is_signed_int) {
    if (eb == 1u) {
        if (is_signed_int) {
            int8_t v = 0;
            std::memcpy(&v, vp, 1u);
            return static_cast<uint64_t>(static_cast<int64_t>(v));
        }
        return static_cast<uint64_t>(vp[0]);
    }
    if (eb == 2u) {
        if (is_signed_int) {
            int16_t v = 0;
            std::memcpy(&v, vp, 2u);
            return static_cast<uint64_t>(static_cast<int64_t>(v));
        }
        uint16_t v = 0;
        std::memcpy(&v, vp, 2u);
        return static_cast<uint64_t>(v);
    }
    if (eb == 4u) {
        if (is_signed_int) {
            int32_t v = 0;
            std::memcpy(&v, vp, 4u);
            return static_cast<uint64_t>(static_cast<int64_t>(v));
        }
        uint32_t v = 0;
        std::memcpy(&v, vp, 4u);
        return static_cast<uint64_t>(v);
    }
    uint64_t v = 0ULL;
    std::memcpy(&v, vp, 8u);
    return v;
}

inline uint32_t ActiveBytesForMaxU64(uint64_t max_val, uint32_t eb) {
    uint32_t bits = tzdb_bits_required_u64(max_val);
    uint32_t bytes = (bits == 0u) ? 1u : ((bits + 7u) >> 3u);
    return (bytes > eb) ? eb : bytes;
}

inline void PackForBitsU64(const uint64_t *vals, uint32_t n, uint32_t bw, uint8_t *dst) {
    if (bw == 0u || n == 0u) return;
    if (bw <= 32u) {
        const size_t words =
            static_cast<size_t>((static_cast<uint64_t>(n) * static_cast<uint64_t>(bw) + 31ULL) /
                                32ULL);
        uint32_t *w = reinterpret_cast<uint32_t *>(dst);
        std::memset(w, 0, words * 4u);
        for (uint32_t r = 0u; r < n; ++r) {
            const uint64_t bit_pos = static_cast<uint64_t>(r) * bw;
            const size_t wi = static_cast<size_t>(bit_pos >> 5u);
            const uint32_t sh = static_cast<uint32_t>(bit_pos & 31ULL);
            const uint32_t v = static_cast<uint32_t>(vals[r]);
            w[wi] |= (v << sh);
            if (sh + bw > 32u) {
                w[wi + 1u] |= (v >> (32u - sh));
            }
        }
    } else {
        const size_t words =
            static_cast<size_t>((static_cast<uint64_t>(n) * static_cast<uint64_t>(bw) + 63ULL) /
                                64ULL);
        uint64_t *w = reinterpret_cast<uint64_t *>(dst);
        std::memset(w, 0, words * 8u);
        for (uint32_t r = 0u; r < n; ++r) {
            const uint64_t bit_pos = static_cast<uint64_t>(r) * bw;
            const size_t wi = static_cast<size_t>(bit_pos >> 6u);
            const uint32_t sh = static_cast<uint32_t>(bit_pos & 63ULL);
            const uint64_t v = vals[r];
            w[wi] |= (v << sh);
            if (sh + bw > 64u) {
                w[wi + 1u] |= (v >> (64u - sh));
            }
        }
    }
}

// Fast typed zero-division single-pass scanner for non-null integer fixed columns (eliminates
// per-row switch(eb), memcmp, and r % sample_stride hardware divides across all fixed cols).
// When kComputeAgg == false (default), omits 128-bit sum and boundary-count tracking completely.
template <typename T, bool kSigned, bool kComputeAgg>
void ScanNonNullFixedTyped(const uint8_t *data, uint32_t n, uint32_t sample_stride,
                           uint8_t first_val_bytes[16], bool &has_valid, bool &all_same,
                           uint64_t &bloom, uint32_t &scale_mask, int64_t &min_i64,
                           int64_t &max_i64, uint64_t &min_u64, uint64_t &max_u64,
                           uint64_t &sum_lo, int64_t &sum_hi, uint32_t &min_count,
                           uint32_t &max_count, bool &has_num_mm, uint32_t &num_runs,
                           uint64_t &max_zz_delta, bool delta_ok, uint64_t sample_ht[2048],
                           uint8_t sample_used[2048], uint32_t &sample_seen,
                           uint32_t &sample_uniq) {
    if (n == 0u) return;
    const T *vals = reinterpret_cast<const T *>(data);
    const T first_t = vals[0];
    std::memcpy(first_val_bytes, &first_t, sizeof(T));
    has_valid = true;
    has_num_mm = true;
    all_same = true;
    num_runs = 1u;
    min_count = 0u;
    max_count = 0u;

    const uint64_t first_raw =
        kSigned ? static_cast<uint64_t>(static_cast<int64_t>(first_t))
                : static_cast<uint64_t>(first_t);
    int64_t lo_s = kSigned ? static_cast<int64_t>(first_t) : 0LL;
    int64_t hi_s = lo_s;
    uint64_t lo_u = kSigned ? 0ULL : static_cast<uint64_t>(first_t);
    uint64_t hi_u = lo_u;
    uint64_t cur_bloom = 0ULL;
    bool bloom_sat = false;
    uint64_t cur_sum_lo = 0ULL;
    int64_t cur_sum_hi = 0LL;
    uint32_t cur_min_cnt = 0u;
    uint32_t cur_max_cnt = 0u;
    uint32_t cur_runs = 1u;
    uint32_t cur_run_len = 1u;
    uint32_t cur_scale = (sizeof(T) >= 4u) ? 0xFu : 0u;
    uint64_t cur_max_zz = 0ULL;
    T prev_t = first_t;
    uint64_t prev_raw = first_raw;
    const bool do_sample = (sizeof(T) >= 2u);
    uint32_t next_sample = 0u;

    for (uint32_t r = 0u; r < n; ++r) {
        const T v = vals[r];
        if (r > 0u) {
            if (v != prev_t) {
                ++cur_runs;
                cur_run_len = 1u;
                all_same = false;
            } else if (cur_run_len == 65535u) {
                // Cap individual RLE runs to <= 65535 so GPU u16 RLE run lengths never overflow.
                ++cur_runs;
                cur_run_len = 1u;
            } else {
                ++cur_run_len;
            }
        }
        const uint64_t raw =
            kSigned ? static_cast<uint64_t>(static_cast<int64_t>(v))
                    : static_cast<uint64_t>(v);
        if (!bloom_sat) {
            const uint64_t nb = tzdb_bloom64_add_hash(cur_bloom, tzdb_mix64(raw));
            if (nb != cur_bloom) {
                cur_bloom = nb;
                if (TzdbPopcount64(cur_bloom) >= 60u) {
                    cur_bloom = ~0ULL;
                    bloom_sat = true;
                }
            }
        }

        if (sizeof(T) >= 4u && cur_scale != 0u && v != first_t) {
            uint64_t adiff = 0ULL;
            if (kSigned) {
                const int64_t sv = static_cast<int64_t>(v);
                const int64_t fsv = static_cast<int64_t>(first_t);
                adiff = (sv >= fsv)
                            ? (static_cast<uint64_t>(sv) - static_cast<uint64_t>(fsv))
                            : (static_cast<uint64_t>(fsv) - static_cast<uint64_t>(sv));
            } else {
                const uint64_t uv = static_cast<uint64_t>(v);
                const uint64_t fuv = static_cast<uint64_t>(first_t);
                adiff = (uv >= fuv) ? (uv - fuv) : (fuv - uv);
            }
            if ((adiff & 1ULL) != 0ULL) {
                cur_scale = 0u;
            } else if ((cur_scale & 1u) != 0u && (adiff & 63ULL) == 0ULL &&
                       (adiff % 1000000ULL) == 0ULL) {
                // Divisible by 10^6 -> also divisible by 10^3, 10^2, 10.
            } else {
                cur_scale &= ~1u;
                if ((cur_scale & 2u) != 0u && (adiff & 7ULL) == 0ULL &&
                    (adiff % 1000ULL) == 0ULL) {
                    // Divisible by 10^3 -> also divisible by 10^2, 10.
                } else {
                    cur_scale &= ~2u;
                    if ((cur_scale & 4u) != 0u && (adiff & 3ULL) == 0ULL &&
                        (adiff % 100ULL) == 0ULL) {
                        // Divisible by 10^2 -> also divisible by 10.
                    } else {
                        cur_scale &= ~4u;
                        if ((adiff % 10ULL) != 0ULL) {
                            cur_scale = 0u;
                        }
                    }
                }
            }
        }

        if (kSigned) {
            const int64_t sv = static_cast<int64_t>(v);
            if (kComputeAgg) {
                AddSignedTo128(cur_sum_lo, cur_sum_hi, sv);
                if (sv < lo_s) {
                    lo_s = sv;
                    cur_min_cnt = 1u;
                } else if (sv == lo_s) {
                    ++cur_min_cnt;
                }
                if (sv > hi_s) {
                    hi_s = sv;
                    cur_max_cnt = 1u;
                } else if (sv == hi_s) {
                    ++cur_max_cnt;
                }
            } else {
                if (sv < lo_s) lo_s = sv;
                if (sv > hi_s) hi_s = sv;
            }
        } else {
            const uint64_t uv = static_cast<uint64_t>(v);
            if (kComputeAgg) {
                AddUnsignedTo128(cur_sum_lo, cur_sum_hi, uv);
                if (uv < lo_u) {
                    lo_u = uv;
                    cur_min_cnt = 1u;
                } else if (uv == lo_u) {
                    ++cur_min_cnt;
                }
                if (uv > hi_u) {
                    hi_u = uv;
                    cur_max_cnt = 1u;
                } else if (uv == hi_u) {
                    ++cur_max_cnt;
                }
            } else {
                if (uv < lo_u) lo_u = uv;
                if (uv > hi_u) hi_u = uv;
            }
        }

        if (sizeof(T) >= 2u && delta_ok && r > 0u) {
            const int64_t d = static_cast<int64_t>(raw - prev_raw);
            const uint64_t zz =
                (static_cast<uint64_t>(d) << 1u) ^ static_cast<uint64_t>(d >> 63u);
            if (zz > cur_max_zz) cur_max_zz = zz;
        }
        prev_t = v;
        prev_raw = raw;

        if (do_sample && r == next_sample && sample_seen < 1024u) {
            next_sample += sample_stride;
            ++sample_seen;
            uint32_t slot = static_cast<uint32_t>(tzdb_mix64(raw)) & 2047u;
            for (uint32_t p = 0u; p < 64u; ++p) {
                if (!sample_used[slot]) {
                    sample_used[slot] = 1u;
                    sample_ht[slot] = raw;
                    ++sample_uniq;
                    break;
                }
                if (sample_ht[slot] == raw) break;
                slot = (slot + 1u) & 2047u;
            }
        }
    }

    bloom = cur_bloom;
    scale_mask = cur_scale;
    min_i64 = lo_s;
    max_i64 = hi_s;
    min_u64 = lo_u;
    max_u64 = hi_u;
    sum_lo = cur_sum_lo;
    sum_hi = cur_sum_hi;
    min_count = cur_min_cnt;
    max_count = cur_max_cnt;
    num_runs = cur_runs;
    max_zz_delta = cur_max_zz;
}

void EncodeFixedRgFastCpu(const TzdbFixedEncodeInput &in, uint32_t outer_codec_pref,
                          std::vector<uint8_t> &out_bytes, TzdbChunkDesc &out_desc,
                          TzdbRgAggStats *out_agg = nullptr) {
    std::memset(&out_desc, 0, sizeof(out_desc));
    if (out_agg) std::memset(out_agg, 0, sizeof(*out_agg));
    out_desc.row_start = in.row_start;
    out_desc.row_count = in.row_count;
    out_desc.outer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
    out_desc.extra_u32_1 = in.elem_bytes;

    const uint8_t *data = static_cast<const uint8_t *>(in.data);
    const uint32_t n = in.row_count;
    const uint32_t eb = in.elem_bytes;
    const bool is_signed_int = (in.is_signed != 0u) && (in.is_floating == 0u);

    uint64_t null_count = 0ULL;
    uint64_t bloom = 0ULL;
    bool has_valid = false;
    bool all_same = true;
    uint8_t first_val_bytes[16];
    std::memset(first_val_bytes, 0, sizeof(first_val_bytes));

    int64_t min_i64 = std::numeric_limits<int64_t>::max();
    int64_t max_i64 = std::numeric_limits<int64_t>::min();
    uint64_t min_u64 = std::numeric_limits<uint64_t>::max();
    uint64_t max_u64 = 0ULL;
    double min_f64 = std::numeric_limits<double>::infinity();
    double max_f64 = -std::numeric_limits<double>::infinity();
    bool has_float_mm = false;
    bool hugeint_fits_i64 = (eb == 16u);
    uint64_t sum_lo = 0ULL;
    int64_t sum_hi = 0LL;
    double sum_f64 = 0.0;
    bool float_non_finite = false;
    uint32_t min_count = 0u;
    uint32_t max_count = 0u;
    bool has_num_mm = false;

    // General power-of-10 GCD scaling detection for 4B/8B integer & timestamp columns
    // (e.g. microsecond/millisecond timestamps, scaled integer units).
    uint32_t scale_mask = ((eb == 4u || eb == 8u) && in.is_floating == 0u) ? 0xFu : 0u;
    uint64_t first_valid_raw = 0ULL;

    uint32_t num_runs = (n > 0u) ? 1u : 0u;
    uint64_t prev_raw = 0ULL;
    uint64_t max_zz_delta = 0ULL;
    bool delta_ok = (eb >= 2u && eb <= 8u && in.is_floating == 0u && in.has_null == 0u && n > 1u);

    // ~1% lightweight sample hash set (2048 slots) for BtrBlocks-style dict cardinality estimate.
    uint64_t sample_ht[2048];
    uint8_t sample_used[2048];
    if (eb >= 2u && in.is_floating == 0u) {
        std::memset(sample_used, 0, sizeof(sample_used));
    }
    const uint32_t sample_stride = (n >= 1024u) ? (n / 1024u) : 1u;
    uint32_t sample_seen = 0u;
    uint32_t sample_uniq = 0u;

    const bool want_agg = (out_agg != nullptr);
    if (in.has_null == 0u && in.is_floating == 0u &&
        (eb == 1u || eb == 2u || eb == 4u || eb == 8u)) {
#define TQEX_DISPATCH_SCAN_TYPED(T, SGN)                                                      \
    do {                                                                                      \
        if (want_agg) {                                                                       \
            ScanNonNullFixedTyped<T, SGN, true>(                                              \
                data, n, sample_stride, first_val_bytes, has_valid, all_same, bloom,          \
                scale_mask, min_i64, max_i64, min_u64, max_u64, sum_lo, sum_hi, min_count,    \
                max_count, has_num_mm, num_runs, max_zz_delta, delta_ok, sample_ht,           \
                sample_used, sample_seen, sample_uniq);                                       \
        } else {                                                                              \
            ScanNonNullFixedTyped<T, SGN, false>(                                             \
                data, n, sample_stride, first_val_bytes, has_valid, all_same, bloom,          \
                scale_mask, min_i64, max_i64, min_u64, max_u64, sum_lo, sum_hi, min_count,    \
                max_count, has_num_mm, num_runs, max_zz_delta, delta_ok, sample_ht,           \
                sample_used, sample_seen, sample_uniq);                                       \
        }                                                                                     \
    } while (0)
        if (eb == 1u) {
            if (is_signed_int) {
                TQEX_DISPATCH_SCAN_TYPED(int8_t, true);
            } else {
                TQEX_DISPATCH_SCAN_TYPED(uint8_t, false);
            }
        } else if (eb == 2u) {
            if (is_signed_int) {
                TQEX_DISPATCH_SCAN_TYPED(int16_t, true);
            } else {
                TQEX_DISPATCH_SCAN_TYPED(uint16_t, false);
            }
        } else if (eb == 4u) {
            if (is_signed_int) {
                TQEX_DISPATCH_SCAN_TYPED(int32_t, true);
            } else {
                TQEX_DISPATCH_SCAN_TYPED(uint32_t, false);
            }
        } else {
            if (is_signed_int) {
                TQEX_DISPATCH_SCAN_TYPED(int64_t, true);
            } else {
                TQEX_DISPATCH_SCAN_TYPED(uint64_t, false);
            }
        }
#undef TQEX_DISPATCH_SCAN_TYPED
    } else {
    uint32_t next_sample = 0u;
    uint32_t cur_run_len = 1u;
    bool bloom_sat = false;
    auto add_bloom_hash = [&](uint64_t h) {
        const uint64_t nb = tzdb_bloom64_add_hash(bloom, h);
        if (nb != bloom) {
            bloom = nb;
            if (TzdbPopcount64(bloom) >= 60u) {
                bloom = ~0ULL;
                bloom_sat = true;
            }
        }
    };
    for (uint32_t r = 0u; r < n; ++r) {
        const bool valid = (in.has_null == 0u) || BitValid(in.valid_bits, r);
        const uint8_t *vp = data + static_cast<size_t>(r) * eb;
        if (r > 0u) {
            if (std::memcmp(vp, vp - eb, eb) != 0 || cur_run_len == 65535u) {
                ++num_runs;
                cur_run_len = 1u;
            } else {
                ++cur_run_len;
            }
        }
        if (!valid) {
            ++null_count;
            continue;
        }
        const bool was_first = !has_valid;
        if (was_first) {
            std::memcpy(first_val_bytes, vp, eb);
            has_valid = true;
        } else if (all_same && std::memcmp(first_val_bytes, vp, eb) != 0) {
            all_same = false;
        }

        if (eb == 16u) {
            if (!bloom_sat) {
                add_bloom_hash(tzdb_hash_bytes64(vp, 16u));
            }
            uint64_t lo = 0ULL;
            int64_t hi = 0;
            std::memcpy(&lo, vp, 8u);
            std::memcpy(&hi, vp + 8u, 8u);
            const int64_t expected_hi = (static_cast<int64_t>(lo) < 0) ? -1LL : 0LL;
            if (hi != expected_hi) {
                hugeint_fits_i64 = false;
            } else if (hugeint_fits_i64) {
                const int64_t sv = static_cast<int64_t>(lo);
                if (sv < min_i64) min_i64 = sv;
                if (sv > max_i64) max_i64 = sv;
            }
        } else if (in.is_floating != 0u) {
            double dv = 0.0;
            if (eb == 4u) {
                float fv = 0.0f;
                std::memcpy(&fv, vp, 4u);
                dv = static_cast<double>(fv);
            } else {
                std::memcpy(&dv, vp, 8u);
            }
            if (want_agg) {
                if (!std::isfinite(dv)) {
                    float_non_finite = true;
                } else {
                    sum_f64 += dv;
                }
            }
            if (!std::isnan(dv)) {
                if (!has_float_mm) {
                    min_f64 = dv;
                    max_f64 = dv;
                    min_count = 1u;
                    max_count = 1u;
                    has_float_mm = true;
                } else if (want_agg) {
                    if (dv < min_f64) {
                        min_f64 = dv;
                        min_count = 1u;
                    } else if (dv == min_f64) {
                        ++min_count;
                    }
                    if (dv > max_f64) {
                        max_f64 = dv;
                        max_count = 1u;
                    } else if (dv == max_f64) {
                        ++max_count;
                    }
                } else {
                    if (dv < min_f64) min_f64 = dv;
                    if (dv > max_f64) max_f64 = dv;
                }
            }
            if (!bloom_sat) {
                uint64_t bits = 0ULL;
                std::memcpy(&bits, vp, eb);
                add_bloom_hash(tzdb_mix64(bits));
            }
        } else {
            const uint64_t raw = LoadFixedU64Cpu(vp, eb, is_signed_int);
            if (!bloom_sat) {
                add_bloom_hash(tzdb_mix64(raw));
            }
            if (was_first) {
                first_valid_raw = raw;
            } else if (scale_mask != 0u && raw != first_valid_raw) {
                uint64_t adiff = 0ULL;
                if (is_signed_int) {
                    const int64_t sv = static_cast<int64_t>(raw);
                    const int64_t fsv = static_cast<int64_t>(first_valid_raw);
                    adiff = (sv >= fsv)
                                ? (static_cast<uint64_t>(sv) - static_cast<uint64_t>(fsv))
                                : (static_cast<uint64_t>(fsv) - static_cast<uint64_t>(sv));
                } else {
                    adiff = (raw >= first_valid_raw) ? (raw - first_valid_raw)
                                                     : (first_valid_raw - raw);
                }
                if ((adiff % 10ULL) != 0ULL) {
                    scale_mask = 0u;
                } else {
                    if ((scale_mask & 1u) != 0u && (adiff % 1000000ULL) != 0ULL) scale_mask &= ~1u;
                    if ((scale_mask & 2u) != 0u && (adiff % 1000ULL) != 0ULL) scale_mask &= ~2u;
                    if ((scale_mask & 4u) != 0u && (adiff % 100ULL) != 0ULL) scale_mask &= ~4u;
                }
            }
            if (is_signed_int) {
                const int64_t sv = static_cast<int64_t>(raw);
                if (want_agg) AddSignedTo128(sum_lo, sum_hi, sv);
                if (!has_num_mm) {
                    min_i64 = sv;
                    max_i64 = sv;
                    min_count = 1u;
                    max_count = 1u;
                    has_num_mm = true;
                } else if (want_agg) {
                    if (sv < min_i64) {
                        min_i64 = sv;
                        min_count = 1u;
                    } else if (sv == min_i64) {
                        ++min_count;
                    }
                    if (sv > max_i64) {
                        max_i64 = sv;
                        max_count = 1u;
                    } else if (sv == max_i64) {
                        ++max_count;
                    }
                } else {
                    if (sv < min_i64) min_i64 = sv;
                    if (sv > max_i64) max_i64 = sv;
                }
            } else {
                if (want_agg) AddUnsignedTo128(sum_lo, sum_hi, raw);
                if (!has_num_mm) {
                    min_u64 = raw;
                    max_u64 = raw;
                    min_count = 1u;
                    max_count = 1u;
                    has_num_mm = true;
                } else if (want_agg) {
                    if (raw < min_u64) {
                        min_u64 = raw;
                        min_count = 1u;
                    } else if (raw == min_u64) {
                        ++min_count;
                    }
                    if (raw > max_u64) {
                        max_u64 = raw;
                        max_count = 1u;
                    } else if (raw == max_u64) {
                        ++max_count;
                    }
                } else {
                    if (raw < min_u64) min_u64 = raw;
                    if (raw > max_u64) max_u64 = raw;
                }
            }
            if (delta_ok) {
                if (r > 0u) {
                    const int64_t d = static_cast<int64_t>(raw - prev_raw);
                    const uint64_t zz =
                        (static_cast<uint64_t>(d) << 1u) ^ static_cast<uint64_t>(d >> 63u);
                    if (zz > max_zz_delta) max_zz_delta = zz;
                }
                prev_raw = raw;
            }
            if (r == next_sample && sample_seen < 1024u) {
                next_sample += sample_stride;
                ++sample_seen;
                uint32_t slot = static_cast<uint32_t>(tzdb_mix64(raw)) & 2047u;
                for (uint32_t p = 0u; p < 64u; ++p) {
                    if (!sample_used[slot]) {
                        sample_used[slot] = 1u;
                        sample_ht[slot] = raw;
                        ++sample_uniq;
                        break;
                    }
                    if (sample_ht[slot] == raw) break;
                    slot = (slot + 1u) & 2047u;
                }
            }
        }
    }
    }

    if (out_agg) {
        if (eb <= 8u) {
            if (in.is_floating != 0u) {
                if (!float_non_finite) {
                    std::memcpy(&out_agg->sum_lo, &sum_f64, 8u);
                    out_agg->sum_hi = 0LL;
                    out_agg->flags |= (TZDB_RG_AGG_FLAG_HAS_SUM | TZDB_RG_AGG_FLAG_SUM_F64);
                }
                if (has_float_mm || !has_valid) {
                    out_agg->min_count = min_count;
                    out_agg->max_count = max_count;
                    out_agg->flags |= TZDB_RG_AGG_FLAG_HAS_EXT_CNT;
                }
            } else {
                out_agg->sum_lo = sum_lo;
                out_agg->sum_hi = sum_hi;
                out_agg->min_count = min_count;
                out_agg->max_count = max_count;
                out_agg->flags |= (TZDB_RG_AGG_FLAG_HAS_SUM | TZDB_RG_AGG_FLAG_HAS_EXT_CNT);
            }
        }
    }

    out_desc.zone_map.null_count = null_count;
    out_desc.zone_map.bloom64 = bloom;
    if (eb == 16u) {
        if (has_valid && hugeint_fits_i64) {
            out_desc.zone_map.has_min_max = 1u;
            out_desc.zone_map.min_i64 = min_i64;
            out_desc.zone_map.max_i64 = max_i64;
        }
    } else if (in.is_floating != 0u) {
        if (has_float_mm) {
            out_desc.zone_map.has_min_max = 1u;
            out_desc.zone_map.is_floating = 1u;
            out_desc.zone_map.min_f64 = min_f64;
            out_desc.zone_map.max_f64 = max_f64;
        }
    } else if (has_valid) {
        out_desc.zone_map.has_min_max = 1u;
        if (is_signed_int) {
            out_desc.zone_map.min_i64 = min_i64;
            out_desc.zone_map.max_i64 = max_i64;
        } else {
            out_desc.zone_map.is_unsigned = 1u;
            std::memcpy(&out_desc.zone_map.min_i64, &min_u64, 8u);
            std::memcpy(&out_desc.zone_map.max_i64, &max_u64, 8u);
        }
    }

    if (!has_valid && n > 0u) {
        out_desc.validity_mode = TZDB_VAL_ALL_NULL;
        out_desc.inner_codec = TZDB_INNER_CONSTANT;
        out_desc.uncompressed_bytes = 0u;
        out_desc.compressed_bytes = 0u;
        out_bytes.clear();
        return;
    }

    const bool need_vbits = (null_count > 0ULL);
    out_desc.validity_mode = need_vbits ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
    const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(n) : 0u;

    ThreadLocalZstdCtx &tl = GetThreadLocalZstdCtx();
    RawPodBuf<uint8_t> &inner = tl.inner_buf;
    std::vector<uint32_t> sub_ends;

    if (has_valid && all_same && n > 0u) {
        out_desc.inner_codec = TZDB_INNER_CONSTANT;
        const uint32_t data_bytes = (eb == 16u) ? 16u : 8u;
        const uint32_t total =
            need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
        out_bytes.assign(total, 0u);
        std::memcpy(out_bytes.data(), first_val_bytes, eb);
        if (need_vbits) {
            std::memcpy(out_bytes.data() + tzdb_align_up_u32(data_bytes, 8u), in.valid_bits,
                        vbytes);
        }
        out_desc.uncompressed_bytes = total;
        out_desc.compressed_bytes = total;
        return;
    }

    // 1. General cost-based RLE when run payload saves >= 30% over flat width (enables both
    //    smaller disk/VRAM footprint and O(num_runs) GPU RLE run-weight execution).
    if (n > 0u &&
        static_cast<uint64_t>(num_runs) * static_cast<uint64_t>(eb + 4u) * 10ULL <=
            static_cast<uint64_t>(n) * static_cast<uint64_t>(eb) * 7ULL) {
        out_desc.inner_codec = TZDB_INNER_RLE;
        TzdbInnerRleHeader hdr;
        std::memset(&hdr, 0, sizeof(hdr));
        hdr.num_runs = num_runs;
        hdr.elem_bytes = eb;
        hdr.num_rows = n;
        const uint32_t vals_padded = tzdb_align_up_u32(num_runs * eb, 4u);
        const uint32_t lens_bytes = num_runs * 4u;
        const uint32_t data_bytes = static_cast<uint32_t>(sizeof(hdr)) + vals_padded + lens_bytes;
        const uint32_t total =
            need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
        inner.resize(total);
        if (vals_padded > num_runs * eb) {
            std::memset(inner.data() + sizeof(hdr) + num_runs * eb, 0, vals_padded - num_runs * eb);
        }
        if (need_vbits && tzdb_align_up_u32(data_bytes, 8u) > data_bytes) {
            std::memset(inner.data() + data_bytes, 0, tzdb_align_up_u32(data_bytes, 8u) - data_bytes);
        }
        std::memcpy(inner.data(), &hdr, sizeof(hdr));
        uint8_t *rv = inner.data() + sizeof(hdr);
        uint32_t *rl = reinterpret_cast<uint32_t *>(rv + vals_padded);
        if (eb == 1u) {
            uint32_t run_i = 0u, run_start = 0u;
            uint8_t cur_v = data[0];
            for (uint32_t r = 1u; r < n; ++r) {
                if (data[r] != cur_v || (r - run_start) == 65535u) {
                    rv[run_i] = cur_v;
                    rl[run_i] = r - run_start;
                    ++run_i;
                    run_start = r;
                    cur_v = data[r];
                }
            }
            rv[run_i] = cur_v;
            rl[run_i] = n - run_start;
        } else if (eb == 2u) {
            const uint16_t *sv = reinterpret_cast<const uint16_t *>(data);
            uint16_t *dv = reinterpret_cast<uint16_t *>(rv);
            uint32_t run_i = 0u, run_start = 0u;
            uint16_t cur_v = sv[0];
            for (uint32_t r = 1u; r < n; ++r) {
                if (sv[r] != cur_v || (r - run_start) == 65535u) {
                    dv[run_i] = cur_v;
                    rl[run_i] = r - run_start;
                    ++run_i;
                    run_start = r;
                    cur_v = sv[r];
                }
            }
            dv[run_i] = cur_v;
            rl[run_i] = n - run_start;
        } else if (eb == 4u) {
            const uint32_t *sv = reinterpret_cast<const uint32_t *>(data);
            uint32_t *dv = reinterpret_cast<uint32_t *>(rv);
            uint32_t run_i = 0u, run_start = 0u;
            uint32_t cur_v = sv[0];
            for (uint32_t r = 1u; r < n; ++r) {
                if (sv[r] != cur_v || (r - run_start) == 65535u) {
                    dv[run_i] = cur_v;
                    rl[run_i] = r - run_start;
                    ++run_i;
                    run_start = r;
                    cur_v = sv[r];
                }
            }
            dv[run_i] = cur_v;
            rl[run_i] = n - run_start;
        } else if (eb == 8u) {
            const uint64_t *sv = reinterpret_cast<const uint64_t *>(data);
            uint64_t *dv = reinterpret_cast<uint64_t *>(rv);
            uint32_t run_i = 0u, run_start = 0u;
            uint64_t cur_v = sv[0];
            for (uint32_t r = 1u; r < n; ++r) {
                if (sv[r] != cur_v || (r - run_start) == 65535u) {
                    dv[run_i] = cur_v;
                    rl[run_i] = r - run_start;
                    ++run_i;
                    run_start = r;
                    cur_v = sv[r];
                }
            }
            dv[run_i] = cur_v;
            rl[run_i] = n - run_start;
        } else {
            uint32_t run_i = 0u;
            uint32_t run_start = 0u;
            for (uint32_t r = 1u; r <= n; ++r) {
                if (r == n || (r - run_start) == 65535u ||
                    std::memcmp(data + static_cast<size_t>(r) * eb,
                                data + static_cast<size_t>(run_start) * eb, eb) != 0) {
                    std::memcpy(rv + static_cast<size_t>(run_i) * eb,
                                data + static_cast<size_t>(run_start) * eb, eb);
                    rl[run_i] = r - run_start;
                    ++run_i;
                    run_start = r;
                }
            }
        }
        if (need_vbits) {
            std::memcpy(inner.data() + tzdb_align_up_u32(data_bytes, 8u), in.valid_bits, vbytes);
        }
        sub_ends.push_back(static_cast<uint32_t>(sizeof(hdr)) + vals_padded);
        sub_ends.push_back(total);
        out_desc.uncompressed_bytes = total;
        CompressOuterSubstreamsCpu(inner.data(), total, sub_ends, outer_codec_pref, out_bytes,
                                   out_desc.outer_codec);
        out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
        return;
    }

    // 2. General integer codecs (FOR_BP, DICT_BYTE_SPLIT up to 64K, scaled/unscaled BYTE_SPLIT)
    if (eb <= 8u && in.is_floating == 0u && n > 0u) {
        const uint64_t base_u = is_signed_int ? static_cast<uint64_t>(min_i64) : min_u64;
        const uint64_t range_u =
            is_signed_int ? (static_cast<uint64_t>(max_i64) - static_cast<uint64_t>(min_i64))
                          : (max_u64 - min_u64);
        const uint32_t for_bits = tzdb_bits_required_u64(range_u);
        const uint32_t for_bytes = ActiveBytesForMaxU64(range_u, eb);

        uint64_t scale_factor = 1ULL;
        if ((scale_mask & 1u) != 0u) scale_factor = 1000000ULL;
        else if ((scale_mask & 2u) != 0u) scale_factor = 1000ULL;
        else if ((scale_mask & 4u) != 0u) scale_factor = 100ULL;
        else if ((scale_mask & 8u) != 0u) scale_factor = 10ULL;

        const uint64_t scaled_range_u =
            (scale_factor > 1ULL) ? (range_u / scale_factor) : range_u;
        const uint32_t eff_for_bytes = ActiveBytesForMaxU64(scaled_range_u, eb);
        const bool use_scale = (scale_factor > 1ULL && eff_for_bytes < for_bytes);
        const uint64_t chosen_scale = use_scale ? scale_factor : 1ULL;

        // 2a. Narrow bit-widths (<= 6 bits) or 1-byte columns -> compact FOR_BP.
        if (eb == 1u || for_bits <= 6u) {
            out_desc.inner_codec = TZDB_INNER_FOR_BP;
            TzdbInnerForBpHeader hdr;
            std::memset(&hdr, 0, sizeof(hdr));
            std::memcpy(&hdr.base_val, &base_u, 8u);
            hdr.bit_width = for_bits;
            hdr.num_rows = n;
            hdr.elem_bytes = eb;
            hdr.flags = is_signed_int ? 0u : 1u;
            const uint32_t pbytes = tzdb_bitpack_bytes_u64(n, for_bits);
            const uint32_t data_bytes = static_cast<uint32_t>(sizeof(hdr)) + pbytes;
            const uint32_t total =
                need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
            inner.resize(total);
            if (need_vbits && tzdb_align_up_u32(data_bytes, 8u) > data_bytes) {
                std::memset(inner.data() + data_bytes, 0,
                            tzdb_align_up_u32(data_bytes, 8u) - data_bytes);
            }
            std::memcpy(inner.data(), &hdr, sizeof(hdr));
            if (for_bits > 0u) {
                tl.fixed_deltas.resize(n);
                uint64_t *deltas = tl.fixed_deltas.data();
                for (uint32_t r = 0u; r < n; ++r) {
                    if (!need_vbits || BitValid(in.valid_bits, r)) {
                        const uint64_t v =
                            LoadFixedU64Cpu(data + static_cast<size_t>(r) * eb, eb, is_signed_int);
                        deltas[r] = v - base_u;
                    } else {
                        deltas[r] = 0ULL;
                    }
                }
                PackForBitsU64(deltas, n, for_bits, inner.data() + sizeof(hdr));
            }
            if (need_vbits) {
                std::memcpy(inner.data() + tzdb_align_up_u32(data_bytes, 8u), in.valid_bits,
                            vbytes);
            }
            sub_ends.push_back(total);
            out_desc.uncompressed_bytes = total;
            CompressOuterSubstreamsCpu(inner.data(), total, sub_ends, outer_codec_pref, out_bytes,
                                       out_desc.outer_codec);
            out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
            return;
        }

        // 2b. High-skew columns -> DICT_BYTE_SPLIT up to exact mathematical cost ceiling:
        //     `100 * (nd * eb + cbytes * n) < 90 * eff_for_bytes * n`.
        //     Since `sample_uniq <= nd` strictly, we skip impossible candidates up-front with 0%
        //     ratio loss, abort immediately if `nd > max_win_nd`, and size the generation-stamped
        //     hash table to fit L1/L2 cache instead of always scattering across 2.5 MiB L3!
        uint32_t max_win_nd = 0u;
        if (eff_for_bytes == 2u) {
            const uint64_t num = static_cast<uint64_t>(n) * 80ULL;
            const uint64_t lim = (num > 0ULL) ? ((num - 1ULL) / (100ULL * eb)) : 0ULL;
            max_win_nd = static_cast<uint32_t>(std::min<uint64_t>(256ULL, lim));
        } else if (eff_for_bytes >= 3u) {
            const uint64_t coeff = static_cast<uint64_t>(eff_for_bytes) * 90ULL - 200ULL;
            const uint64_t num = static_cast<uint64_t>(n) * coeff;
            const uint64_t lim = (num > 0ULL) ? ((num - 1ULL) / (100ULL * eb)) : 0ULL;
            max_win_nd = static_cast<uint32_t>(std::min<uint64_t>(65536ULL, lim));
            if (max_win_nd < 256u) {
                const uint64_t num1 =
                    static_cast<uint64_t>(n) * (static_cast<uint64_t>(eff_for_bytes) * 90ULL - 100ULL);
                const uint64_t lim1 = (num1 > 0ULL) ? ((num1 - 1ULL) / (100ULL * eb)) : 0ULL;
                max_win_nd = static_cast<uint32_t>(std::min<uint64_t>(256ULL, lim1));
            }
        }
        const bool try_dict =
            (max_win_nd > 0u && sample_seen > 0u && sample_uniq <= max_win_nd &&
             sample_uniq * 10u < sample_seen * 9u);
        if (try_dict) {
            uint32_t max_ht_cap = 1024u;
            while (max_ht_cap < max_win_nd * 2u && max_ht_cap < 131072u) max_ht_cap <<= 1u;
            uint32_t ht_cap = 2048u;
            while (ht_cap < sample_uniq * 4u && ht_cap < max_ht_cap) ht_cap <<= 1u;
            if (ht_cap > max_ht_cap) ht_cap = max_ht_cap;

            if (tl.fixed_ht.size() < max_ht_cap) {
                tl.fixed_ht.assign(max_ht_cap, FixedHtSlot{0ULL, 0u, 0u});
                tl.fixed_gen = 0u;
            }
            auto bump_fgen = [&]() -> uint32_t {
                ++tl.fixed_gen;
                if (tl.fixed_gen == 0u) {
                    std::memset(tl.fixed_ht.data(), 0, tl.fixed_ht.size() * sizeof(FixedHtSlot));
                    tl.fixed_gen = 1u;
                }
                return tl.fixed_gen;
            };
            uint32_t gen = bump_fgen();
            FixedHtSlot *ht = tl.fixed_ht.data();

            std::vector<uint64_t> &dict_vals = tl.fixed_dict_vals;
            dict_vals.clear();
            tl.fixed_codes.resize_uninit(n);
            uint16_t *codes = tl.fixed_codes.data();
            bool dict_ok = true;
            uint64_t prev_v = 0ULL;
            uint16_t prev_code = 0u;
            bool has_prev = false;

            auto rehash_fixed_ht = [&](uint32_t new_cap) {
                ht_cap = new_cap;
                gen = bump_fgen();
                const uint32_t mask = ht_cap - 1u;
                for (uint32_t d = 0u; d < static_cast<uint32_t>(dict_vals.size()); ++d) {
                    const uint64_t dv = dict_vals[d];
                    uint32_t sl = static_cast<uint32_t>(tzdb_mix64(dv)) & mask;
                    while (ht[sl].gen == gen) sl = (sl + 1u) & mask;
                    ht[sl].gen = gen;
                    ht[sl].key = dv;
                    ht[sl].code = d;
                }
            };

            for (uint32_t r = 0u; r < n; ++r) {
                uint64_t v = base_u;
                if (!need_vbits || BitValid(in.valid_bits, r)) {
                    if (eb == 4u) {
                        if (is_signed_int) {
                            v = static_cast<uint64_t>(
                                static_cast<int64_t>(reinterpret_cast<const int32_t *>(data)[r]));
                        } else {
                            v = static_cast<uint64_t>(reinterpret_cast<const uint32_t *>(data)[r]);
                        }
                    } else if (eb == 8u) {
                        v = reinterpret_cast<const uint64_t *>(data)[r];
                    } else if (eb == 2u) {
                        if (is_signed_int) {
                            v = static_cast<uint64_t>(
                                static_cast<int64_t>(reinterpret_cast<const int16_t *>(data)[r]));
                        } else {
                            v = static_cast<uint64_t>(reinterpret_cast<const uint16_t *>(data)[r]);
                        }
                    } else {
                        v = LoadFixedU64Cpu(data + static_cast<size_t>(r) * eb, eb, is_signed_int);
                    }
                }
                if (has_prev && v == prev_v) {
                    codes[r] = prev_code;
                    continue;
                }
                const uint32_t mask = ht_cap - 1u;
                uint32_t slot = static_cast<uint32_t>(tzdb_mix64(v)) & mask;
                uint32_t found = 0xFFFFFFFFu;
                for (uint32_t p = 0u; p < 512u; ++p) {
                    FixedHtSlot &e = ht[slot];
                    if (e.gen != gen) {
                        if (dict_vals.size() >= max_win_nd) {
                            dict_ok = false;
                            break;
                        }
                        found = static_cast<uint32_t>(dict_vals.size());
                        dict_vals.push_back(v);
                        e.gen = gen;
                        e.key = v;
                        e.code = found;
                        if (ht_cap < max_ht_cap && dict_vals.size() * 2u >= ht_cap) {
                            uint32_t ncap = ht_cap << ((r < (n >> 2u)) ? 2u : 1u);
                            if (ncap > max_ht_cap) ncap = max_ht_cap;
                            rehash_fixed_ht(ncap);
                        }
                        break;
                    }
                    if (e.key == v) {
                        found = e.code;
                        break;
                    }
                    slot = (slot + 1u) & mask;
                }
                if (!dict_ok || found == 0xFFFFFFFFu) {
                    dict_ok = false;
                    break;
                }
                codes[r] = static_cast<uint16_t>(found);
                prev_v = v;
                prev_code = static_cast<uint16_t>(found);
                has_prev = true;
            }
            if (dict_ok && !dict_vals.empty()) {
                const uint32_t nd = static_cast<uint32_t>(dict_vals.size());
                const uint32_t cbytes_per_row = (nd <= 256u) ? 1u : 2u;
                const uint64_t dict_cost = static_cast<uint64_t>(nd) * eb +
                                           static_cast<uint64_t>(cbytes_per_row) * n;
                const uint64_t for_cost = static_cast<uint64_t>(eff_for_bytes) * n;
                if (dict_cost * 100ULL < for_cost * 90ULL) {
                    out_desc.inner_codec = TZDB_INNER_DICT_BYTE_SPLIT;
                    out_desc.zone_map.distinct_count = nd;
                    TzdbInnerDictBsHeader hdr;
                    std::memset(&hdr, 0, sizeof(hdr));
                    hdr.num_dict = nd;
                    hdr.elem_bytes = eb;
                    hdr.code_bytes = cbytes_per_row;
                    hdr.num_rows = n;
                    const uint32_t dict_padded = tzdb_align_up_u32(nd * eb, 8u);
                    const uint32_t code_total = cbytes_per_row * n;
                    const uint32_t data_bytes =
                        static_cast<uint32_t>(sizeof(hdr)) + dict_padded + code_total;
                    const uint32_t total =
                        need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
                    inner.resize(total);
                    if (dict_padded > nd * eb) {
                        std::memset(inner.data() + sizeof(hdr) + nd * eb, 0, dict_padded - nd * eb);
                    }
                    if (need_vbits && tzdb_align_up_u32(data_bytes, 8u) > data_bytes) {
                        std::memset(inner.data() + data_bytes, 0,
                                    tzdb_align_up_u32(data_bytes, 8u) - data_bytes);
                    }
                    std::memcpy(inner.data(), &hdr, sizeof(hdr));
                    uint8_t *dv_out = inner.data() + sizeof(hdr);
                    for (uint32_t d = 0u; d < nd; ++d) {
                        std::memcpy(dv_out + static_cast<size_t>(d) * eb, &dict_vals[d], eb);
                    }
                    uint8_t *cp0 = dv_out + dict_padded;
                    if (cbytes_per_row == 1u) {
                        for (uint32_t r = 0u; r < n; ++r) cp0[r] = static_cast<uint8_t>(codes[r]);
                        sub_ends.push_back(static_cast<uint32_t>(sizeof(hdr)) + dict_padded);
                        sub_ends.push_back(total);
                    } else {
                        uint8_t *cp1 = cp0 + n;
                        for (uint32_t r = 0u; r < n; ++r) {
                            cp0[r] = static_cast<uint8_t>(codes[r] & 0xFFu);
                            cp1[r] = static_cast<uint8_t>((codes[r] >> 8u) & 0xFFu);
                        }
                        sub_ends.push_back(static_cast<uint32_t>(sizeof(hdr)) + dict_padded);
                        sub_ends.push_back(static_cast<uint32_t>(sizeof(hdr)) + dict_padded + n);
                        sub_ends.push_back(total);
                    }
                    if (need_vbits) {
                        std::memcpy(inner.data() + tzdb_align_up_u32(data_bytes, 8u),
                                    in.valid_bits, vbytes);
                    }
                    out_desc.uncompressed_bytes = total;
                    CompressOuterSubstreamsCpu(inner.data(), total, sub_ends, outer_codec_pref,
                                               out_bytes, out_desc.outer_codec);
                    out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
                    return;
                }
            }
        }

        // 2c. ZigZag-Delta + Byte-Split (with optional GCD scaling) when adjacent deltas fit in
        //     fewer byte planes than FOR range.
        const bool scaled_delta_ok =
            delta_ok &&
            (!use_scale || range_u <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()));
        uint64_t eff_max_zz = max_zz_delta;
        if (scaled_delta_ok && use_scale) {
            const uint64_t max_d_abs = (max_zz_delta + 1ULL) >> 1u;
            const uint64_t max_sd_abs = max_d_abs / chosen_scale;
            eff_max_zz = max_sd_abs << 1u;
        }
        const uint32_t zz_bytes =
            scaled_delta_ok ? ActiveBytesForMaxU64(eff_max_zz, eb) : eb;
        if (scaled_delta_ok && zz_bytes < eff_for_bytes) {
            out_desc.inner_codec = TZDB_INNER_BYTE_SPLIT;
            TzdbInnerByteSplitHeader hdr;
            std::memset(&hdr, 0, sizeof(hdr));
            hdr.base_val = LoadFixedU64Cpu(data, eb, is_signed_int);
            hdr.num_rows = n;
            hdr.elem_bytes = eb;
            hdr.active_bytes = zz_bytes;
            hdr.flags = TZDB_BS_FLAG_ZIGZAG_DELTA | (use_scale ? TZDB_BS_FLAG_SCALED : 0u);
            hdr.scale_factor = use_scale ? chosen_scale : 0ULL;
            const uint32_t pbytes = zz_bytes * n;
            const uint32_t data_bytes = static_cast<uint32_t>(sizeof(hdr)) + pbytes;
            inner.resize(data_bytes);
            std::memcpy(inner.data(), &hdr, sizeof(hdr));
            uint8_t *planes = inner.data() + sizeof(hdr);
            for (uint32_t b = 0u; b < zz_bytes; ++b) {
                planes[static_cast<size_t>(b) * n] = 0u;
            }
            uint64_t prev = hdr.base_val;
            const int64_t s_div = static_cast<int64_t>(chosen_scale);
            for (uint32_t r = 1u; r < n; ++r) {
                const uint64_t cur =
                    LoadFixedU64Cpu(data + static_cast<size_t>(r) * eb, eb, is_signed_int);
                int64_t d = static_cast<int64_t>(cur - prev);
                if (use_scale) d /= s_div;
                const uint64_t zz =
                    (static_cast<uint64_t>(d) << 1u) ^ static_cast<uint64_t>(d >> 63u);
                for (uint32_t b = 0u; b < zz_bytes; ++b) {
                    planes[static_cast<size_t>(b) * n + r] =
                        static_cast<uint8_t>((zz >> (b * 8u)) & 0xFFu);
                }
                prev = cur;
            }
            for (uint32_t b = 0u; b < zz_bytes; ++b) {
                sub_ends.push_back(static_cast<uint32_t>(sizeof(hdr)) + (b + 1u) * n);
            }
            out_desc.uncompressed_bytes = data_bytes;
            CompressOuterSubstreamsCpu(inner.data(), data_bytes, sub_ends, outer_codec_pref,
                                       out_bytes, out_desc.outer_codec);
            out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
            return;
        }

        // 2d. General FOR + Byte-Split (with optional GCD scaling).
        out_desc.inner_codec = TZDB_INNER_BYTE_SPLIT;
        TzdbInnerByteSplitHeader hdr;
        std::memset(&hdr, 0, sizeof(hdr));
        hdr.base_val = base_u;
        hdr.num_rows = n;
        hdr.elem_bytes = eb;
        hdr.active_bytes = eff_for_bytes;
        hdr.flags = use_scale ? TZDB_BS_FLAG_SCALED : 0u;
        hdr.scale_factor = use_scale ? chosen_scale : 0ULL;
        const uint32_t pbytes = eff_for_bytes * n;
        const uint32_t data_bytes = static_cast<uint32_t>(sizeof(hdr)) + pbytes;
        const uint32_t total =
            need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
        inner.resize(total);
        if (need_vbits && tzdb_align_up_u32(data_bytes, 8u) > data_bytes) {
            std::memset(inner.data() + data_bytes, 0,
                        tzdb_align_up_u32(data_bytes, 8u) - data_bytes);
        }
        std::memcpy(inner.data(), &hdr, sizeof(hdr));
        uint8_t *planes = inner.data() + sizeof(hdr);
        if (use_scale) {
            for (uint32_t r = 0u; r < n; ++r) {
                const uint64_t delta =
                    (!need_vbits || BitValid(in.valid_bits, r))
                        ? ((LoadFixedU64Cpu(data + static_cast<size_t>(r) * eb, eb, is_signed_int) -
                            base_u) /
                           chosen_scale)
                        : 0ULL;
                for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
                    planes[static_cast<size_t>(b) * n + r] =
                        static_cast<uint8_t>((delta >> (b * 8u)) & 0xFFu);
                }
            }
        } else if (!need_vbits && (eb == 2u || eb == 4u || eb == 8u)) {
            // 64-row L1 stack-tiled transpose avoids 4 KiB set-aliasing stalls when n is a
            // multiple of 4096 (e.g. 122,880 = 30 * 4096) and enables sequential cache-line stores.
            uint8_t tile[8][64];
            if (eb == 4u) {
                if (is_signed_int) {
                    const int32_t *sv = reinterpret_cast<const int32_t *>(data);
                    for (uint32_t r0 = 0u; r0 < n; r0 += 64u) {
                        const uint32_t take = std::min<uint32_t>(64u, n - r0);
                        for (uint32_t i = 0u; i < take; ++i) {
                            const uint64_t delta =
                                static_cast<uint64_t>(static_cast<int64_t>(sv[r0 + i])) - base_u;
                            for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
                                tile[b][i] = static_cast<uint8_t>((delta >> (b * 8u)) & 0xFFu);
                            }
                        }
                        for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
                            std::memcpy(planes + static_cast<size_t>(b) * n + r0, tile[b], take);
                        }
                    }
                } else {
                    const uint32_t *uv = reinterpret_cast<const uint32_t *>(data);
                    for (uint32_t r0 = 0u; r0 < n; r0 += 64u) {
                        const uint32_t take = std::min<uint32_t>(64u, n - r0);
                        for (uint32_t i = 0u; i < take; ++i) {
                            const uint64_t delta = static_cast<uint64_t>(uv[r0 + i]) - base_u;
                            for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
                                tile[b][i] = static_cast<uint8_t>((delta >> (b * 8u)) & 0xFFu);
                            }
                        }
                        for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
                            std::memcpy(planes + static_cast<size_t>(b) * n + r0, tile[b], take);
                        }
                    }
                }
            } else if (eb == 8u) {
                const uint64_t *uv = reinterpret_cast<const uint64_t *>(data);
                for (uint32_t r0 = 0u; r0 < n; r0 += 64u) {
                    const uint32_t take = std::min<uint32_t>(64u, n - r0);
                    for (uint32_t i = 0u; i < take; ++i) {
                        const uint64_t delta = uv[r0 + i] - base_u;
                        for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
                            tile[b][i] = static_cast<uint8_t>((delta >> (b * 8u)) & 0xFFu);
                        }
                    }
                    for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
                        std::memcpy(planes + static_cast<size_t>(b) * n + r0, tile[b], take);
                    }
                }
            } else {
                if (is_signed_int) {
                    const int16_t *sv = reinterpret_cast<const int16_t *>(data);
                    for (uint32_t r0 = 0u; r0 < n; r0 += 64u) {
                        const uint32_t take = std::min<uint32_t>(64u, n - r0);
                        for (uint32_t i = 0u; i < take; ++i) {
                            const uint64_t delta =
                                static_cast<uint64_t>(static_cast<int64_t>(sv[r0 + i])) - base_u;
                            for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
                                tile[b][i] = static_cast<uint8_t>((delta >> (b * 8u)) & 0xFFu);
                            }
                        }
                        for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
                            std::memcpy(planes + static_cast<size_t>(b) * n + r0, tile[b], take);
                        }
                    }
                } else {
                    const uint16_t *uv = reinterpret_cast<const uint16_t *>(data);
                    for (uint32_t r0 = 0u; r0 < n; r0 += 64u) {
                        const uint32_t take = std::min<uint32_t>(64u, n - r0);
                        for (uint32_t i = 0u; i < take; ++i) {
                            const uint64_t delta = static_cast<uint64_t>(uv[r0 + i]) - base_u;
                            for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
                                tile[b][i] = static_cast<uint8_t>((delta >> (b * 8u)) & 0xFFu);
                            }
                        }
                        for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
                            std::memcpy(planes + static_cast<size_t>(b) * n + r0, tile[b], take);
                        }
                    }
                }
            }
        } else {
            for (uint32_t r = 0u; r < n; ++r) {
                const uint64_t delta =
                    (!need_vbits || BitValid(in.valid_bits, r))
                        ? (LoadFixedU64Cpu(data + static_cast<size_t>(r) * eb, eb, is_signed_int) -
                           base_u)
                        : 0ULL;
                for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
                    planes[static_cast<size_t>(b) * n + r] =
                        static_cast<uint8_t>((delta >> (b * 8u)) & 0xFFu);
                }
            }
        }
        if (need_vbits) {
            std::memcpy(inner.data() + tzdb_align_up_u32(data_bytes, 8u), in.valid_bits, vbytes);
        }
        for (uint32_t b = 0u; b < eff_for_bytes; ++b) {
            sub_ends.push_back(static_cast<uint32_t>(sizeof(hdr)) + (b + 1u) * n);
        }
        if (need_vbits) sub_ends.push_back(total);
        out_desc.uncompressed_bytes = total;
        CompressOuterSubstreamsCpu(inner.data(), total, sub_ends, outer_codec_pref, out_bytes,
                                   out_desc.outer_codec);
        out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());

        // 2e. Wide incompressible 64-bit integers with exact span <= 62 bits -> exact-width FOR_BP
        //     (saves >= 2 bits/row vs 8-byte uncompressed BYTE_SPLIT; GPU & CPU support <= 64b).
        if (out_desc.outer_codec == TQEX_CODEC_NONE && !use_scale && eb == 8u &&
            for_bits >= 33u && for_bits <= 62u && (eff_for_bytes * 8u - for_bits) >= 2u) {
            const uint32_t fpbytes = tzdb_bitpack_bytes_u64(n, for_bits);
            const uint32_t fdata_bytes =
                static_cast<uint32_t>(sizeof(TzdbInnerForBpHeader)) + fpbytes;
            const uint32_t ftotal =
                need_vbits ? (tzdb_align_up_u32(fdata_bytes, 8u) + vbytes) : fdata_bytes;
            if (ftotal < out_bytes.size()) {
                TzdbInnerForBpHeader fhdr;
                std::memset(&fhdr, 0, sizeof(fhdr));
                std::memcpy(&fhdr.base_val, &base_u, 8u);
                fhdr.bit_width = for_bits;
                fhdr.num_rows = n;
                fhdr.elem_bytes = eb;
                fhdr.flags = is_signed_int ? 0u : 1u;
                out_bytes.resize(ftotal);
                if (need_vbits && tzdb_align_up_u32(fdata_bytes, 8u) > fdata_bytes) {
                    std::memset(out_bytes.data() + fdata_bytes, 0,
                                tzdb_align_up_u32(fdata_bytes, 8u) - fdata_bytes);
                }
                std::memcpy(out_bytes.data(), &fhdr, sizeof(fhdr));
                tl.fixed_deltas.resize(n);
                uint64_t *deltas = tl.fixed_deltas.data();
                for (uint32_t r = 0u; r < n; ++r) {
                    if (!need_vbits || BitValid(in.valid_bits, r)) {
                        const uint64_t v =
                            LoadFixedU64Cpu(data + static_cast<size_t>(r) * eb, eb, is_signed_int);
                        deltas[r] = v - base_u;
                    } else {
                        deltas[r] = 0ULL;
                    }
                }
                PackForBitsU64(deltas, n, for_bits, out_bytes.data() + sizeof(fhdr));
                if (need_vbits) {
                    std::memcpy(out_bytes.data() + tzdb_align_up_u32(fdata_bytes, 8u),
                                in.valid_bits, vbytes);
                }
                out_desc.inner_codec = TZDB_INNER_FOR_BP;
                out_desc.outer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
                out_desc.uncompressed_bytes = ftotal;
                out_desc.compressed_bytes = ftotal;
            }
        }
        return;
    }

    // 3. Floats, Doubles, Hugeints -> General BYTE_STREAM_SPLIT + 128 KiB Zstd/LZ4.
    if (eb >= 2u && n > 0u) {
        out_desc.inner_codec = TZDB_INNER_BYTE_SPLIT;
        TzdbInnerByteSplitHeader hdr;
        std::memset(&hdr, 0, sizeof(hdr));
        hdr.base_val = 0ULL;
        hdr.num_rows = n;
        hdr.elem_bytes = eb;
        hdr.active_bytes = eb;
        hdr.flags = 0u;
        const uint32_t pbytes = eb * n;
        const uint32_t data_bytes = static_cast<uint32_t>(sizeof(hdr)) + pbytes;
        const uint32_t total =
            need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
        inner.resize(total);
        if (need_vbits && tzdb_align_up_u32(data_bytes, 8u) > data_bytes) {
            std::memset(inner.data() + data_bytes, 0,
                        tzdb_align_up_u32(data_bytes, 8u) - data_bytes);
        }
        std::memcpy(inner.data(), &hdr, sizeof(hdr));
        uint8_t *planes = inner.data() + sizeof(hdr);
        for (uint32_t r = 0u; r < n; ++r) {
            const uint8_t *vp = data + static_cast<size_t>(r) * eb;
            for (uint32_t b = 0u; b < eb; ++b) {
                planes[static_cast<size_t>(b) * n + r] = vp[b];
            }
        }
        if (need_vbits) {
            std::memcpy(inner.data() + tzdb_align_up_u32(data_bytes, 8u), in.valid_bits, vbytes);
        }
        for (uint32_t b = 0u; b < eb; ++b) {
            sub_ends.push_back(static_cast<uint32_t>(sizeof(hdr)) + (b + 1u) * n);
        }
        if (need_vbits) sub_ends.push_back(total);
        out_desc.uncompressed_bytes = total;
        CompressOuterSubstreamsCpu(inner.data(), total, sub_ends, outer_codec_pref, out_bytes,
                                   out_desc.outer_codec);
        out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
        return;
    }

    EncodeFixedRgCpuFallback(in, out_bytes, out_desc, out_agg);
}

// Fast 8-byte chunked hash for intra-RG dictionary deduplication only (bloom64 uses exact
// tzdb_hash_bytes64 once per unique entry so ZoneMap bloom bits are 100% bit-identical).
inline uint64_t FastDedupHashBytes64(const uint8_t *p, uint32_t len) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(len) * 0xBF58476D1CE4E5B9ULL);
    uint32_t i = 0u;
    while (i + 8u <= len) {
        uint64_t w = 0ULL;
        std::memcpy(&w, p + i, 8u);
        h = (h ^ w) * 0x9E3779B185EBCA87ULL;
        i += 8u;
    }
    if (i < len) {
        uint64_t tail = 0ULL;
        std::memcpy(&tail, p + i, len - i);
        h = (h ^ tail) * 0x9E3779B185EBCA87ULL;
    }
    return tzdb_mix64(h);
}

// Single-pass fused dedup hash + big-endian prefix8 + ASCII high-bit accumulator: eliminates
// redundant second scan over string bytes on every unique dictionary entry.
inline uint64_t FastDedupHashPrefixAscii64(const uint8_t *p, uint32_t len, uint64_t &out_p8,
                                           uint64_t &io_ascii_or) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(len) * 0xBF58476D1CE4E5B9ULL);
    if (len >= 8u) {
        uint64_t w0 = 0ULL;
        std::memcpy(&w0, p, 8u);
#if defined(__GNUC__) || defined(__clang__)
        out_p8 = __builtin_bswap64(w0);
#else
        out_p8 = tzdb_str_prefix8_be(p, 8u);
#endif
        uint64_t asc = w0;
        h = (h ^ w0) * 0x9E3779B185EBCA87ULL;
        uint32_t i = 8u;
        while (i + 8u <= len) {
            uint64_t w = 0ULL;
            std::memcpy(&w, p + i, 8u);
            asc |= w;
            h = (h ^ w) * 0x9E3779B185EBCA87ULL;
            i += 8u;
        }
        if (i < len) {
            uint64_t tail = 0ULL;
            std::memcpy(&tail, p + i, len - i);
            asc |= tail;
            h = (h ^ tail) * 0x9E3779B185EBCA87ULL;
        }
        io_ascii_or |= asc;
    } else {
        uint64_t tail = 0ULL;
        std::memcpy(&tail, p, len);
#if defined(__GNUC__) || defined(__clang__)
        out_p8 = __builtin_bswap64(tail);
#else
        out_p8 = tzdb_str_prefix8_be(p, len);
#endif
        io_ascii_or |= tail;
        h = (h ^ tail) * 0x9E3779B185EBCA87ULL;
    }
    return tzdb_mix64(h);
}

inline bool UniqueStrRefLessAt(const UniqueStrRef &a, const UniqueStrRef &b, const uint8_t *bytes,
                               uint32_t cmp_off) {
    if (a.prefix8 != b.prefix8) return a.prefix8 < b.prefix8;
    const uint32_t common = (a.len < b.len) ? a.len : b.len;
    if (common > cmp_off) {
        const int cmp =
            std::memcmp(bytes + a.off + cmp_off, bytes + b.off + cmp_off, common - cmp_off);
        if (cmp != 0) return cmp < 0;
    }
    return a.len < b.len;
}

void SortUniqueStrRangeAt(UniqueStrRef *arr, uint32_t b0, uint32_t b1, const uint8_t *bytes,
                          uint32_t base_off) {
    const uint32_t cnt = b1 - b0;
    if (cnt <= 1u) return;
    const uint32_t cmp_off = base_off + 8u;
    if (cnt <= 24u) {
        for (uint32_t i = b0 + 1u; i < b1; ++i) {
            UniqueStrRef key = arr[i];
            uint32_t j = i;
            while (j > b0 && UniqueStrRefLessAt(key, arr[j - 1u], bytes, cmp_off)) {
                arr[j] = arr[j - 1u];
                --j;
            }
            arr[j] = key;
        }
        return;
    }
    std::sort(arr + b0, arr + b1, [&](const UniqueStrRef &a, const UniqueStrRef &b) {
        return UniqueStrRefLessAt(a, b, bytes, cmp_off);
    });
}

void RadixSortUniqueStrRefsRange(UniqueStrRef *uniques, UniqueStrRef *dst_u, const uint8_t *bytes,
                                 uint32_t s0, uint32_t s1, uint32_t base_off, uint32_t depth,
                                 bool need_reload) {
    const uint32_t cnt = s1 - s0;
    if (cnt <= 1u) return;

    uint64_t bmin = std::numeric_limits<uint64_t>::max();
    uint64_t bmax = 0ULL;
    uint32_t min_len = std::numeric_limits<uint32_t>::max();
    for (uint32_t i = s0; i < s1; ++i) {
        UniqueStrRef &u = uniques[i];
        if (need_reload) {
            u.prefix8 = TzdbStrPrefix8At(bytes + u.off, u.len, base_off);
        }
        if (u.prefix8 < bmin) bmin = u.prefix8;
        if (u.prefix8 > bmax) bmax = u.prefix8;
        if (u.len < min_len) min_len = u.len;
    }

    // Skip shared 8-byte common prefix hops (exact across all entries in [s0, s1)).
    uint32_t hops = 0u;
    while (bmin == bmax && min_len >= base_off + 8u && hops < 6u) {
        base_off += 8u;
        ++hops;
        bmin = std::numeric_limits<uint64_t>::max();
        bmax = 0ULL;
        for (uint32_t i = s0; i < s1; ++i) {
            UniqueStrRef &u = uniques[i];
            u.prefix8 = TzdbStrPrefix8At(bytes + u.off, u.len, base_off);
            if (u.prefix8 < bmin) bmin = u.prefix8;
            if (u.prefix8 > bmax) bmax = u.prefix8;
        }
    }

    const uint64_t diff = bmin ^ bmax;
    if (diff == 0ULL || cnt <= 64u || depth >= 6u) {
        SortUniqueStrRangeAt(uniques, s0, s1, bytes, base_off);
        return;
    }

    uint32_t shift = 56u;
    while (shift > 0u && ((diff >> shift) & 0xFFu) == 0u) {
        shift -= 8u;
    }
    const uint32_t byte_in_word = (56u - shift) / 8u;

    uint32_t curs[256];
    std::memset(curs, 0, sizeof(curs));
    for (uint32_t i = s0; i < s1; ++i) {
        ++curs[(uniques[i].prefix8 >> shift) & 0xFFu];
    }
    uint32_t offsets[257];
    offsets[0] = s0;
    for (uint32_t b = 0u; b < 256u; ++b) {
        offsets[b + 1u] = offsets[b] + curs[b];
        curs[b] = offsets[b];
    }
    for (uint32_t i = s0; i < s1; ++i) {
        const uint32_t b = static_cast<uint32_t>((uniques[i].prefix8 >> shift) & 0xFFu);
        dst_u[curs[b]++] = uniques[i];
    }
    std::memcpy(uniques + s0, dst_u + s0, static_cast<size_t>(cnt) * sizeof(UniqueStrRef));

    const uint32_t next_base = base_off + byte_in_word + 1u;
    for (uint32_t b = 0u; b < 256u; ++b) {
        const uint32_t b0 = offsets[b];
        const uint32_t b1 = offsets[b + 1u];
        const uint32_t bcnt = b1 - b0;
        if (bcnt <= 1u) continue;
        if (b > 0u) {
            // Non-zero byte guarantees every entry in [b0, b1) has len >= next_base.
            if (bcnt > 64u && depth + 1u < 6u) {
                RadixSortUniqueStrRefsRange(uniques, dst_u, bytes, b0, b1, next_base, depth + 1u,
                                            true);
            } else if (bcnt > 16u) {
                for (uint32_t i = b0; i < b1; ++i) {
                    uniques[i].prefix8 =
                        TzdbStrPrefix8At(bytes + uniques[i].off, uniques[i].len, next_base);
                }
                SortUniqueStrRangeAt(uniques, b0, b1, bytes, next_base);
            } else {
                SortUniqueStrRangeAt(uniques, b0, b1, bytes, base_off);
            }
        } else {
            SortUniqueStrRangeAt(uniques, b0, b1, bytes, base_off);
        }
    }
}

// Exact depth-6 MSB radix + shifted inline uint64_t prefix8 string sort for dictionary entries.
// Advances past shared prefixes in 8-byte hops so cache-local sorting compares inline uint64_t
// words in 1 CPU cycle instead of chasing pointers into `bytes` with memcmp.
void SortUniqueStrRefsRadix(std::vector<UniqueStrRef> &uniques,
                            std::vector<UniqueStrRef> &tmp, const uint8_t *bytes,
                            bool has_non_empty) {
    const uint32_t num_u = static_cast<uint32_t>(uniques.size());
    if (num_u <= 1u) return;

    if (num_u < 256u || !has_non_empty) {
        SortUniqueStrRangeAt(uniques.data(), 0u, num_u, bytes, 0u);
        return;
    }

    // Move empty string (len == 0, at most one unique) to slot 0 so [start..num_u) are all non-empty.
    uint32_t start = 0u;
    for (uint32_t i = 0u; i < num_u; ++i) {
        if (uniques[i].len == 0u) {
            if (i != 0u) std::swap(uniques[0], uniques[i]);
            start = 1u;
            break;
        }
    }
    if (num_u - start <= 1u) return;

    tmp.resize(num_u);
    RadixSortUniqueStrRefsRange(uniques.data(), tmp.data(), bytes, start, num_u, 0u, 0u, false);
}

void EncodeVarcharRgFastCpu(const TzdbVarcharEncodeInput &in, uint32_t outer_codec_pref,
                            std::vector<uint8_t> &out_bytes, TzdbChunkDesc &out_desc,
                            TzdbRgAggStats *out_agg = nullptr) {
    std::memset(&out_desc, 0, sizeof(out_desc));
    if (out_agg) std::memset(out_agg, 0, sizeof(*out_agg));
    out_desc.row_start = in.row_start;
    out_desc.row_count = in.row_count;
    out_desc.outer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);

    const uint32_t n = in.row_count;
    if (n == 0u) {
        out_desc.validity_mode = TZDB_VAL_ALL_VALID;
        out_desc.inner_codec = TZDB_INNER_VARCHAR_CONSTANT;
        out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_ALL_ASCII;
        out_bytes.clear();
        if (out_agg) out_agg->flags |= TZDB_RG_AGG_FLAG_HAS_EXT_CNT;
        return;
    }

    // Upfront 256-row cardinality pre-sample sizes the open-addressing hash table accurately:
    // low-cardinality columns stay L1d-hot (4096 slots = 32 KiB) while high-cardinality wide
    // string columns allocate directly at target capacity with ZERO rehash passes!
    uint32_t max_ht_cap = 256u;
    while (max_ht_cap < n * 2u) max_ht_cap <<= 1u;
    uint32_t ht_cap = std::min<uint32_t>(max_ht_cap, 4096u);
    if (n >= 2048u && in.bytes_len >= 65536u) {
        uint64_t samp_ht[512];
        uint8_t samp_used[512];
        std::memset(samp_used, 0, sizeof(samp_used));
        const uint32_t stride = n / 256u;
        uint32_t s_seen = 0u;
        uint32_t s_uniq = 0u;
        for (uint32_t k = 0u; k < 256u; ++k) {
            const uint32_t r = k * stride;
            if (in.has_null != 0u && !BitValid(in.valid_bits, r)) continue;
            const uint32_t b0 = in.offsets[r];
            const uint32_t blen = in.offsets[r + 1u] - b0;
            const uint64_t sh =
                (blen > 0u) ? FastDedupHashBytes64(in.bytes + b0, blen) : 0x517CC1B727220A95ULL;
            ++s_seen;
            uint32_t sl = static_cast<uint32_t>(sh) & 511u;
            for (uint32_t p = 0u; p < 32u; ++p) {
                if (!samp_used[sl]) {
                    samp_used[sl] = 1u;
                    samp_ht[sl] = sh;
                    ++s_uniq;
                    break;
                }
                if (samp_ht[sl] == sh) break;
                sl = (sl + 1u) & 511u;
            }
        }
        if (s_seen > 0u && s_uniq > 8u) {
            // Smooth estimate for distinct count -> size directly to avoid multi-pass rehashes.
            const uint64_t est_u =
                (s_uniq * 2u >= s_seen)
                    ? static_cast<uint64_t>(n)
                    : (static_cast<uint64_t>(s_uniq) * static_cast<uint64_t>(n)) /
                          static_cast<uint64_t>(s_seen);
            uint32_t want = 4096u;
            while (want < max_ht_cap && static_cast<uint64_t>(want) * 2ULL < est_u * 3ULL) {
                want <<= 1u;
            }
            ht_cap = std::min<uint32_t>(max_ht_cap, want);
        }
    }

    ThreadLocalZstdCtx &tl = GetThreadLocalZstdCtx();
    if (tl.str_ht_packed.size() < max_ht_cap) {
        tl.str_ht_packed.assign(max_ht_cap, 0ULL);
        tl.str_gen = 0u;
    }
    auto bump_gen = [&]() -> uint64_t {
        ++tl.str_gen;
        if (tl.str_gen == 0u) {
            std::memset(tl.str_ht_packed.data(), 0, tl.str_ht_packed.size() * sizeof(uint64_t));
            tl.str_gen = 1u;
        }
        return static_cast<uint64_t>(tl.str_gen) << 48u;
    };
    uint64_t gen_hi = bump_gen();
    uint64_t *ht_packed = tl.str_ht_packed.data();
    tl.row_reps.resize(n);
    uint32_t *row_rep = tl.row_reps.data();

    std::vector<UniqueStrRef> &uniques = tl.uniques;
    uniques.clear();
    std::vector<uint64_t> &uniq_hashes = tl.str_uniq_hashes;
    uniq_hashes.clear();
    if (uniques.capacity() < ht_cap / 2u) {
        uniques.reserve(ht_cap / 2u);
        uniq_hashes.reserve(ht_cap / 2u);
    }

    uint64_t null_count = 0ULL;
    uint64_t bloom = 0ULL;
    bool bloom_sat = false;
    uint64_t ascii_or = 0ULL;
    bool has_valid = false;
    uint64_t min_p8 = std::numeric_limits<uint64_t>::max();
    uint64_t max_p8 = 0ULL;
    bool has_non_empty = false;
    uint64_t total_dict_bytes = 0ULL;
    uint32_t max_str_len = 0u;
    uint32_t empty_cnt = 0u;
    uint32_t empty_uid = 0xFFFFFFFFu;
    bool dict_aborted = false;
    const uint32_t abort_limit =
        (n >= 1024u) ? static_cast<uint32_t>((static_cast<uint64_t>(n) * 85ULL) / 100ULL) : n;

    auto add_bloom_str = [&](const uint8_t *sp, uint32_t slen) {
        if (bloom_sat) return;
        const uint64_t nb = tzdb_bloom64_add_hash(bloom, tzdb_hash_bytes64(sp, slen));
        if (nb != bloom) {
            bloom = nb;
            if (TzdbPopcount64(bloom) >= 60u) {
                bloom = ~0ULL;
                bloom_sat = true;
            }
        }
    };

    auto grow_ht_if_needed = [&](uint32_t cur_r) {
        if (ht_cap < max_ht_cap && uniques.size() * 3u >= ht_cap * 2u) {
            // Grow 4x when filling early (<25% of rows) to eliminate repeated rehash passes.
            ht_cap <<= ((cur_r < (n >> 2u)) ? 2u : 1u);
            if (ht_cap > max_ht_cap) ht_cap = max_ht_cap;
            gen_hi = bump_gen();
            const uint32_t mask = ht_cap - 1u;
            for (uint32_t uid = 0u; uid < static_cast<uint32_t>(uniques.size()); ++uid) {
                if (uniques[uid].len == 0u) continue;
                const uint64_t uh = uniq_hashes[uid];
                const uint64_t gen_tag = gen_hi | ((uh >> 32u) & 0xFFFFULL) << 32u;
                uint32_t slot = static_cast<uint32_t>(uh) & mask;
                while ((ht_packed[slot] & 0xFFFF000000000000ULL) == gen_hi) {
                    slot = (slot + 1u) & mask;
                }
                ht_packed[slot] = gen_tag | static_cast<uint64_t>(uid);
            }
        }
    };

    uint32_t prev_uid = 0xFFFFFFFFu;
    uint32_t prev_off = 0u;
    uint32_t prev_len = 0u;

    for (uint32_t r = 0u; r < n; ++r) {
        const bool valid = (in.has_null == 0u) || BitValid(in.valid_bits, r);
        if (!valid) {
            ++null_count;
            row_rep[r] = 0xFFFFFFFFu;
            continue;
        }
        const uint32_t b0 = in.offsets[r];
        const uint32_t blen = in.offsets[r + 1u] - b0;
        if (blen == 0u) {
            if (out_agg) ++empty_cnt;
            if (!has_valid) {
                min_p8 = 0ULL;
                max_p8 = 0ULL;
                has_valid = true;
            } else {
                min_p8 = 0ULL;
            }
            if (!dict_aborted) {
                if (empty_uid == 0xFFFFFFFFu) {
                    const uint32_t new_id = static_cast<uint32_t>(uniques.size());
                    if (new_id >= abort_limit) {
                        dict_aborted = true;
                        add_bloom_str(nullptr, 0u);
                    } else {
                        empty_uid = new_id;
                        uniques.push_back(UniqueStrRef{0ULL, b0, 0u, new_id});
                        uniq_hashes.push_back(0ULL);
                        row_rep[r] = new_id;
                    }
                } else {
                    row_rep[r] = empty_uid;
                }
            } else {
                add_bloom_str(nullptr, 0u);
            }
            continue;
        }

        const uint8_t *sp = in.bytes + b0;
        // Adjacent-duplicate fast path: skips prefix8, hashing, and hash-table probe completely!
        if (!dict_aborted && prev_uid != 0xFFFFFFFFu && blen == prev_len &&
            std::memcmp(sp, in.bytes + prev_off, blen) == 0) {
            row_rep[r] = prev_uid;
            continue;
        }

        if (!dict_aborted) {
            uint64_t p8 = 0ULL;
            uint64_t local_asc = 0ULL;
            const uint64_t h = FastDedupHashPrefixAscii64(sp, blen, p8, local_asc);
            if (!has_valid) {
                min_p8 = p8;
                max_p8 = p8;
                has_valid = true;
            } else {
                if (p8 < min_p8) min_p8 = p8;
                if (p8 > max_p8) max_p8 = p8;
            }
            has_non_empty = true;

            const uint64_t gen_tag = gen_hi | (((h >> 32u) & 0xFFFFULL) << 32u);
            const uint64_t gen_tag_hi = gen_tag >> 32u;
            const uint32_t mask = ht_cap - 1u;
            uint32_t slot = static_cast<uint32_t>(h) & mask;
            for (;;) {
                const uint64_t entry = ht_packed[slot];
                if ((entry & 0xFFFF000000000000ULL) != gen_hi) {
                    const uint32_t new_id = static_cast<uint32_t>(uniques.size());
                    if (new_id >= abort_limit) {
                        dict_aborted = true;
                        prev_uid = 0xFFFFFFFFu;
                        add_bloom_str(sp, blen);
                        ascii_or |= local_asc;
                        break;
                    }
                    ht_packed[slot] = gen_tag | static_cast<uint64_t>(new_id);
                    uniques.push_back(UniqueStrRef{p8, b0, blen, new_id});
                    uniq_hashes.push_back(h);
                    row_rep[r] = new_id;
                    prev_uid = new_id;
                    prev_off = b0;
                    prev_len = blen;
                    total_dict_bytes += blen;
                    if (blen > max_str_len) max_str_len = blen;
                    ascii_or |= local_asc;
                    grow_ht_if_needed(r);
                    break;
                }
                if ((entry >> 32u) == gen_tag_hi) {
                    const uint32_t uid = static_cast<uint32_t>(entry & 0xFFFFFFFFULL);
                    const UniqueStrRef &u = uniques[uid];
                    if (u.len == blen && u.prefix8 == p8 &&
                        (blen <= 8u ||
                         std::memcmp(in.bytes + u.off + 8u, sp + 8u, blen - 8u) == 0)) {
                        row_rep[r] = uid;
                        prev_uid = uid;
                        prev_off = u.off;
                        prev_len = blen;
                        break;
                    }
                }
                slot = (slot + 1u) & mask;
            }
        } else {
            const uint64_t p8 = TzdbStrPrefix8At(sp, blen, 0u);
            if (!has_valid) {
                min_p8 = p8;
                max_p8 = p8;
                has_valid = true;
            } else {
                if (p8 < min_p8) min_p8 = p8;
                if (p8 > max_p8) max_p8 = p8;
            }
            has_non_empty = true;
            add_bloom_str(sp, blen);
            if ((ascii_or & 0x8080808080808080ULL) == 0ULL) {
                ascii_or |= AccumAsciiMaskBytes(sp, blen);
            }
        }
    }

    // Add collected unique entries into ZoneMap bloom64 (stops early once saturated).
    for (size_t ui = 0u; ui < uniques.size() && !bloom_sat; ++ui) {
        const UniqueStrRef &u = uniques[ui];
        const uint8_t *sp = (u.len > 0u) ? (in.bytes + u.off) : nullptr;
        add_bloom_str(sp, u.len);
    }

    if (out_agg) {
        out_agg->empty_str_count = empty_cnt;
        out_agg->flags |= TZDB_RG_AGG_FLAG_HAS_EXT_CNT;
    }

    out_desc.zone_map.null_count = null_count;
    out_desc.zone_map.bloom64 = bloom;
    if ((ascii_or & 0x8080808080808080ULL) == 0ULL) {
        out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_ALL_ASCII;
    }
    if (has_valid) {
        out_desc.zone_map.has_min_max = 1u;
        out_desc.zone_map.min_str8 = min_p8;
        out_desc.zone_map.max_str8 = max_p8;
    }

    if (!has_valid) {
        out_desc.validity_mode = TZDB_VAL_ALL_NULL;
        out_desc.inner_codec = TZDB_INNER_VARCHAR_CONSTANT;
        out_desc.uncompressed_bytes = 0u;
        out_desc.compressed_bytes = 0u;
        out_bytes.clear();
        return;
    }

    RawPodBuf<uint8_t> &inner = tl.inner_buf;

    // Single unique string -> TZDB_INNER_VARCHAR_CONSTANT.
    if (!dict_aborted && uniques.size() == 1u) {
        const bool need_vbits = (null_count > 0ULL);
        const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(n) : 0u;
        const UniqueStrRef &u = uniques[0];
        TzdbInnerVarcharConstHeader hdr;
        std::memset(&hdr, 0, sizeof(hdr));
        hdr.num_rows = n;
        hdr.str_len = u.len;
        const uint32_t data_bytes = static_cast<uint32_t>(sizeof(hdr)) + u.len;
        const uint32_t total =
            need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
        inner.resize(total);
        if (need_vbits && tzdb_align_up_u32(data_bytes, 8u) > data_bytes) {
            std::memset(inner.data() + data_bytes, 0,
                        tzdb_align_up_u32(data_bytes, 8u) - data_bytes);
        }
        std::memcpy(inner.data(), &hdr, sizeof(hdr));
        if (u.len > 0u) std::memcpy(inner.data() + sizeof(hdr), in.bytes + u.off, u.len);
        if (need_vbits) {
            std::memcpy(inner.data() + tzdb_align_up_u32(data_bytes, 8u), in.valid_bits, vbytes);
        }
        out_desc.inner_codec = TZDB_INNER_VARCHAR_CONSTANT;
        out_desc.validity_mode = need_vbits ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
        out_desc.extra_u32_0 = 2u;
        out_desc.extra_u32_1 = u.len;
        out_desc.zone_map.distinct_count = 1u;
        out_desc.uncompressed_bytes = total;
        std::vector<uint32_t> sub_ends(1u, total);
        CompressOuterSubstreamsCpu(inner.data(), total, sub_ends, outer_codec_pref, out_bytes,
                                   out_desc.outer_codec);
        out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
        return;
    }

    // High-uniqueness columns (>85% unique) -> VARCHAR_RAW with substream-aligned Zstd/LZ4.
    if (dict_aborted || total_dict_bytes > 0x7FFFFFFFULL) {
        const bool need_vbits = (null_count > 0ULL);
        const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(n) : 0u;
        TzdbInnerVarcharRawHeader hdr;
        std::memset(&hdr, 0, sizeof(hdr));
        hdr.num_rows = n;
        hdr.total_bytes = in.bytes_len;
        const size_t off_bytes = (static_cast<size_t>(n) + 1u) * sizeof(uint32_t);
        const uint32_t data_bytes =
            static_cast<uint32_t>(sizeof(hdr) + off_bytes + static_cast<size_t>(in.bytes_len));
        const uint32_t total =
            need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
        inner.resize(total);
        if (need_vbits && tzdb_align_up_u32(data_bytes, 8u) > data_bytes) {
            std::memset(inner.data() + data_bytes, 0,
                        tzdb_align_up_u32(data_bytes, 8u) - data_bytes);
        }
        std::memcpy(inner.data(), &hdr, sizeof(hdr));
        std::memcpy(inner.data() + sizeof(hdr), in.offsets, off_bytes);
        if (in.bytes_len > 0u) {
            std::memcpy(inner.data() + sizeof(hdr) + off_bytes, in.bytes, in.bytes_len);
        }
        if (need_vbits) {
            std::memcpy(inner.data() + tzdb_align_up_u32(data_bytes, 8u), in.valid_bits, vbytes);
        }
        std::vector<uint32_t> sub_ends;
        sub_ends.push_back(static_cast<uint32_t>(sizeof(hdr) + off_bytes));
        sub_ends.push_back(total);
        out_desc.inner_codec = TZDB_INNER_VARCHAR_RAW;
        out_desc.validity_mode = need_vbits ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
        out_desc.extra_u32_0 = n + 1u;
        out_desc.extra_u32_1 = in.bytes_len;
        out_desc.uncompressed_bytes = total;
        CompressOuterSubstreamsCpu(inner.data(), total, sub_ends, outer_codec_pref, out_bytes,
                                   out_desc.outer_codec);
        out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
        return;
    }

    // Sorted Dictionary: exact 2-level MSB radix + shifted inline uint64_t prefix8 sort.
    const uint32_t num_u = static_cast<uint32_t>(uniques.size());
    SortUniqueStrRefsRadix(uniques, tl.uniques_tmp, in.bytes, has_non_empty);

    tl.uid_to_code.resize(num_u);
    uint32_t *uid_to_code = tl.uid_to_code.data();
    uint32_t empty_code = TZDB_NO_EMPTY_CODE;
    for (uint32_t i = 0u; i < num_u; ++i) {
        const uint32_t code = i + 1u;
        uid_to_code[uniques[i].uniq_idx] = code;
        if (uniques[i].len == 0u) empty_code = code;
    }

    const uint32_t dict_entries = num_u + 1u;
    const uint32_t code_bytes = (dict_entries <= 256u) ? 1u : ((dict_entries <= 65536u) ? 2u : 3u);
    const uint32_t dict_bytes_u32 = static_cast<uint32_t>(total_dict_bytes);
    const uint32_t codes_total = code_bytes * n;

    // Emit sorted raw backwards dictionary (ends_mode = 1 for uint16 lens, bytes_backwards = 1):
    // sorting puts shared prefixes adjacent so 512 KiB Zstd LZ77 achieves within ~2-4% of
    // Front-Coding compression while GPU decode stays pure D2D memcpy + parallel hash (no serial
    // per-group Front-Coded string reconstruction kernel on GPU). Reader retains full ends_mode==2
    // backwards compatibility.
    const bool use_fc_dict = false;
    const uint32_t fc_num_groups = 0u;
    const uint32_t fc_stream_bytes = 0u;

    uint32_t ends_bytes = 0u;
    uint32_t ends_padded = 0u;
    uint32_t dict_payload_padded = 0u;
    TzdbInnerVarcharDictSubstreamHeader sh;
    std::memset(&sh, 0, sizeof(sh));
    sh.num_rows = n;
    sh.dict_entries = dict_entries;
    sh.total_dict_bytes = dict_bytes_u32;
    sh.empty_code = empty_code;
    sh.code_bytes = code_bytes;
    sh.has_null = (null_count > 0ULL) ? 1u : 0u;

    if (use_fc_dict) {
        ends_bytes = fc_num_groups * 8u;
        ends_padded = tzdb_align_up_u32(ends_bytes, 8u);
        dict_payload_padded = tzdb_align_up_u32(fc_stream_bytes, 8u);
        sh.ends_bytes = ends_bytes;
        sh.bytes_backwards = 2u;
        sh.ends_mode = 2u;
        sh.fc_stream_bytes = fc_stream_bytes;
    } else {
        const uint8_t ends_mode = (max_str_len <= 65535u) ? 1u : 0u;
        ends_bytes = (ends_mode == 1u) ? (dict_entries * 2u) : (dict_entries * 4u);
        ends_padded = tzdb_align_up_u32(ends_bytes, 8u);
        dict_payload_padded = tzdb_align_up_u32(dict_bytes_u32, 8u);
        sh.ends_bytes = ends_bytes;
        sh.bytes_backwards = 1u;
        sh.ends_mode = ends_mode;
        sh.fc_stream_bytes = 0u;
    }

    const uint32_t total = static_cast<uint32_t>(sizeof(TzdbInnerVarcharDictSubstreamHeader)) +
                           ends_padded + dict_payload_padded + codes_total;
    inner.resize(total);
    std::memcpy(inner.data(), &sh, sizeof(sh));
    uint8_t *ends_ptr = inner.data() + sizeof(sh);
    uint8_t *dict_ptr = ends_ptr + ends_padded;
    uint8_t *codes_ptr = dict_ptr + dict_payload_padded;

    if (ends_padded > ends_bytes) {
        std::memset(ends_ptr + ends_bytes, 0, ends_padded - ends_bytes);
    }

    if (use_fc_dict) {
        const size_t ro_bytes = static_cast<size_t>(fc_num_groups) * 4u;
        std::memcpy(ends_ptr, tl.fc_ro.data(), ro_bytes);
        std::memcpy(ends_ptr + ro_bytes, tl.fc_roo.data(), ro_bytes);
        if (fc_stream_bytes > 0u) {
            std::memcpy(dict_ptr, tl.fc_buf.data(), fc_stream_bytes);
        }
        if (dict_payload_padded > fc_stream_bytes) {
            std::memset(dict_ptr + fc_stream_bytes, 0, dict_payload_padded - fc_stream_bytes);
        }
    } else {
        if (dict_payload_padded > dict_bytes_u32) {
            std::memset(dict_ptr + dict_bytes_u32, 0, dict_payload_padded - dict_bytes_u32);
        }
        uint32_t cum = 0u;
        if (sh.ends_mode == 1u) {
            uint16_t *lens = reinterpret_cast<uint16_t *>(ends_ptr);
            lens[0] = 0u;
            for (uint32_t i = 0u; i < num_u; ++i) {
#if defined(__GNUC__) || defined(__clang__)
                if (i + 4u < num_u) {
                    __builtin_prefetch(in.bytes + uniques[i + 4u].off, 0, 0);
                }
#endif
                const uint32_t len = uniques[i].len;
                lens[i + 1u] = static_cast<uint16_t>(len);
                cum += len;
                if (len > 0u) {
                    std::memcpy(dict_ptr + (dict_bytes_u32 - cum), in.bytes + uniques[i].off, len);
                }
            }
        } else {
            uint32_t *ends = reinterpret_cast<uint32_t *>(ends_ptr);
            ends[0] = 0u;
            for (uint32_t i = 0u; i < num_u; ++i) {
#if defined(__GNUC__) || defined(__clang__)
                if (i + 4u < num_u) {
                    __builtin_prefetch(in.bytes + uniques[i + 4u].off, 0, 0);
                }
#endif
                const uint32_t len = uniques[i].len;
                cum += len;
                ends[i + 1u] = cum;
                if (len > 0u) {
                    std::memcpy(dict_ptr + (dict_bytes_u32 - cum), in.bytes + uniques[i].off, len);
                }
            }
        }
    }

    if (null_count == 0ULL) {
        if (code_bytes == 1u) {
            for (uint32_t r = 0u; r < n; ++r) {
                codes_ptr[r] = static_cast<uint8_t>(uid_to_code[row_rep[r]]);
            }
        } else if (code_bytes == 2u) {
            uint8_t *p0 = codes_ptr;
            uint8_t *p1 = codes_ptr + n;
            uint8_t tile0[64];
            uint8_t tile1[64];
            for (uint32_t r0 = 0u; r0 < n; r0 += 64u) {
                const uint32_t take = std::min<uint32_t>(64u, n - r0);
                for (uint32_t i = 0u; i < take; ++i) {
                    const uint32_t c = uid_to_code[row_rep[r0 + i]];
                    tile0[i] = static_cast<uint8_t>(c & 0xFFu);
                    tile1[i] = static_cast<uint8_t>((c >> 8u) & 0xFFu);
                }
                std::memcpy(p0 + r0, tile0, take);
                std::memcpy(p1 + r0, tile1, take);
            }
        } else {
            uint8_t *p0 = codes_ptr;
            uint8_t *p1 = codes_ptr + n;
            uint8_t *p2 = codes_ptr + static_cast<size_t>(n) * 2u;
            uint8_t tile0[64];
            uint8_t tile1[64];
            uint8_t tile2[64];
            for (uint32_t r0 = 0u; r0 < n; r0 += 64u) {
                const uint32_t take = std::min<uint32_t>(64u, n - r0);
                for (uint32_t i = 0u; i < take; ++i) {
                    const uint32_t c = uid_to_code[row_rep[r0 + i]];
                    tile0[i] = static_cast<uint8_t>(c & 0xFFu);
                    tile1[i] = static_cast<uint8_t>((c >> 8u) & 0xFFu);
                    tile2[i] = static_cast<uint8_t>((c >> 16u) & 0xFFu);
                }
                std::memcpy(p0 + r0, tile0, take);
                std::memcpy(p1 + r0, tile1, take);
                std::memcpy(p2 + r0, tile2, take);
            }
        }
    } else if (code_bytes == 1u) {
        for (uint32_t r = 0u; r < n; ++r) {
            const uint32_t uid = row_rep[r];
            codes_ptr[r] = (uid == 0xFFFFFFFFu) ? 0u : static_cast<uint8_t>(uid_to_code[uid]);
        }
    } else if (code_bytes == 2u) {
        uint8_t *p0 = codes_ptr;
        uint8_t *p1 = codes_ptr + n;
        for (uint32_t r = 0u; r < n; ++r) {
            const uint32_t uid = row_rep[r];
            const uint32_t c = (uid == 0xFFFFFFFFu) ? 0u : uid_to_code[uid];
            p0[r] = static_cast<uint8_t>(c & 0xFFu);
            p1[r] = static_cast<uint8_t>((c >> 8u) & 0xFFu);
        }
    } else {
        uint8_t *p0 = codes_ptr;
        uint8_t *p1 = codes_ptr + n;
        uint8_t *p2 = codes_ptr + static_cast<size_t>(n) * 2u;
        for (uint32_t r = 0u; r < n; ++r) {
            const uint32_t uid = row_rep[r];
            const uint32_t c = (uid == 0xFFFFFFFFu) ? 0u : uid_to_code[uid];
            p0[r] = static_cast<uint8_t>(c & 0xFFu);
            p1[r] = static_cast<uint8_t>((c >> 8u) & 0xFFu);
            p2[r] = static_cast<uint8_t>((c >> 16u) & 0xFFu);
        }
    }

    // Substream-aligned 128 KiB outer boundaries: [hdr+ends], [dict/fc_stream], [code planes]
    std::vector<uint32_t> sub_ends;
    const uint32_t off_bytes = static_cast<uint32_t>(sizeof(sh)) + ends_padded;
    const uint32_t off_codes = off_bytes + dict_payload_padded;
    sub_ends.push_back(off_bytes);
    if (dict_payload_padded > 0u) sub_ends.push_back(off_codes);
    for (uint32_t b = 0u; b < code_bytes; ++b) {
        sub_ends.push_back(off_codes + (b + 1u) * n);
    }

    out_desc.inner_codec = TZDB_INNER_VARCHAR_DICT_SUBSTREAM;
    out_desc.validity_mode = (null_count > 0ULL) ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
    out_desc.extra_u32_0 = dict_entries;
    out_desc.extra_u32_1 = dict_bytes_u32;
    out_desc.zone_map.distinct_count = num_u;
    out_desc.uncompressed_bytes = total;
    CompressOuterSubstreamsCpu(inner.data(), total, sub_ends, outer_codec_pref, out_bytes,
                               out_desc.outer_codec);
    out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
}

// ============================================================================
// Incremental Thread-Local RG Flattener & Parallel Writer Helpers
// ============================================================================

struct FlattenedColumn {
    bool is_varchar;
    uint32_t elem_bytes;
    bool materialized;
    bool seen_valid;
    bool has_null;
    bool all_null;
    bool all_constant;
    uint32_t row_cursor;
    uint32_t null_count;
    uint32_t reserve_rows;
    uint8_t const_fixed_val[16];
    std::string const_str_val;
    RawPodBuf<uint8_t> fixed_bytes;
    RawPodBuf<uint32_t> str_offsets;
    RawPodBuf<uint8_t> str_bytes;
    std::vector<uint64_t> valid_bits;

    FlattenedColumn()
        : is_varchar(false),
          elem_bytes(0u),
          materialized(false),
          seen_valid(false),
          has_null(false),
          all_null(false),
          all_constant(false),
          row_cursor(0u),
          null_count(0u),
          reserve_rows(kDefaultRgRows) {
        std::memset(const_fixed_val, 0, sizeof(const_fixed_val));
    }
};

inline void ClearValidRange(std::vector<uint64_t> &valid_bits, uint32_t start, uint32_t count) {
    if (count == 0u) return;
    uint32_t pos = start;
    const uint32_t end = start + count;
    const uint32_t head_bit = pos & 63u;
    if (head_bit != 0u) {
        const uint32_t rem = 64u - head_bit;
        const uint32_t take = (count < rem) ? count : rem;
        const uint64_t mask = (take == 64u) ? ~0ULL : (((1ULL << take) - 1ULL) << head_bit);
        valid_bits[pos >> 6u] &= ~mask;
        pos += take;
    }
    while (pos + 64u <= end) {
        valid_bits[pos >> 6u] = 0ULL;
        pos += 64u;
    }
    if (pos < end) {
        const uint32_t tail = end - pos;
        const uint64_t mask = (1ULL << tail) - 1ULL;
        valid_bits[pos >> 6u] &= ~mask;
    }
}

inline void FillFixedValue(uint8_t *dst, uint32_t count, uint32_t eb, const uint8_t *val) {
    if (count == 0u) return;
    if (eb == 1u) {
        std::memset(dst, val[0], count);
    } else if (eb == 2u) {
        uint16_t v = 0u;
        std::memcpy(&v, val, 2u);
        for (uint32_t r = 0u; r < count; ++r) {
            std::memcpy(dst + static_cast<size_t>(r) * 2u, &v, 2u);
        }
    } else if (eb == 4u) {
        uint32_t v = 0u;
        std::memcpy(&v, val, 4u);
        for (uint32_t r = 0u; r < count; ++r) {
            std::memcpy(dst + static_cast<size_t>(r) * 4u, &v, 4u);
        }
    } else if (eb == 8u) {
        uint64_t v = 0ULL;
        std::memcpy(&v, val, 8u);
        for (uint32_t r = 0u; r < count; ++r) {
            std::memcpy(dst + static_cast<size_t>(r) * 8u, &v, 8u);
        }
    } else {
        for (uint32_t r = 0u; r < count; ++r) {
            std::memcpy(dst + static_cast<size_t>(r) * eb, val, eb);
        }
    }
}

inline bool FixedBytesEqualAll(const uint8_t *src, idx_t cnt, uint32_t eb, const uint8_t *ref) {
    if (eb == 1u) {
        const uint8_t v = ref[0];
        for (idx_t r = 0; r < cnt; ++r) {
            if (src[r] != v) return false;
        }
        return true;
    }
    if (eb == 2u) {
        uint16_t v = 0u;
        std::memcpy(&v, ref, 2u);
        for (idx_t r = 0; r < cnt; ++r) {
            uint16_t cur = 0u;
            std::memcpy(&cur, src + static_cast<size_t>(r) * 2u, 2u);
            if (cur != v) return false;
        }
        return true;
    }
    if (eb == 4u) {
        uint32_t v = 0u;
        std::memcpy(&v, ref, 4u);
        for (idx_t r = 0; r < cnt; ++r) {
            uint32_t cur = 0u;
            std::memcpy(&cur, src + static_cast<size_t>(r) * 4u, 4u);
            if (cur != v) return false;
        }
        return true;
    }
    if (eb == 8u) {
        uint64_t v = 0ULL;
        std::memcpy(&v, ref, 8u);
        for (idx_t r = 0; r < cnt; ++r) {
            uint64_t cur = 0ULL;
            std::memcpy(&cur, src + static_cast<size_t>(r) * 8u, 8u);
            if (cur != v) return false;
        }
        return true;
    }
    if (eb == 16u) {
        uint64_t lo = 0ULL;
        uint64_t hi = 0ULL;
        std::memcpy(&lo, ref, 8u);
        std::memcpy(&hi, ref + 8u, 8u);
        for (idx_t r = 0; r < cnt; ++r) {
            uint64_t clo = 0ULL;
            uint64_t chi = 0ULL;
            std::memcpy(&clo, src + static_cast<size_t>(r) * 16u, 8u);
            std::memcpy(&chi, src + static_cast<size_t>(r) * 16u + 8u, 8u);
            if (clo != lo || chi != hi) return false;
        }
        return true;
    }
    for (idx_t r = 0; r < cnt; ++r) {
        if (std::memcmp(src + static_cast<size_t>(r) * eb, ref, eb) != 0) return false;
    }
    return true;
}

// Zero-GPU O(1) emitter for all-NULL or all-valid constant fixed-width RG chunks.
// Bit-exact match with GPU encoder wire format, ZoneMap, and Bloom64.
void EmitConstantFixedChunk(const FlattenedColumn &fc, const TzdbColSchema &schema,
                            uint64_t row_start, uint32_t row_count,
                            std::vector<uint8_t> &out_bytes, TzdbChunkDesc &out_desc,
                            TzdbRgAggStats *out_agg = nullptr) {
    std::memset(&out_desc, 0, sizeof(out_desc));
    if (out_agg) std::memset(out_agg, 0, sizeof(*out_agg));
    out_desc.row_start = row_start;
    out_desc.row_count = row_count;
    out_desc.inner_codec = TZDB_INNER_CONSTANT;
    out_desc.outer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
    out_desc.extra_u32_0 = 0u;
    const uint32_t eb = schema.type_width;
    out_desc.extra_u32_1 = eb;

    const bool is_signed = IsTzdbFixedSigned(schema.logical_type);
    const bool is_floating = IsTzdbFixedFloating(schema.logical_type);
    const bool is_signed_int = is_signed && !is_floating;
    out_desc.zone_map.is_floating = is_floating ? 1u : 0u;
    out_desc.zone_map.is_unsigned = (!is_signed && !is_floating && eb <= 8u) ? 1u : 0u;

    if (fc.all_null) {
        out_desc.validity_mode = TZDB_VAL_ALL_NULL;
        out_desc.uncompressed_bytes = 0u;
        out_desc.compressed_bytes = 0u;
        out_desc.zone_map.null_count = static_cast<uint64_t>(row_count);
        out_desc.zone_map.distinct_count = 0ULL;
        out_desc.zone_map.bloom64 = 0ULL;
        out_desc.zone_map.has_min_max = 0u;
        if (out_agg && eb <= 8u) {
            out_agg->flags |= TZDB_RG_AGG_FLAG_HAS_SUM | TZDB_RG_AGG_FLAG_HAS_EXT_CNT;
            if (is_floating) out_agg->flags |= TZDB_RG_AGG_FLAG_SUM_F64;
        }
        out_bytes.clear();
        return;
    }

    out_desc.validity_mode = TZDB_VAL_ALL_VALID;
    out_desc.zone_map.null_count = 0ULL;
    out_desc.zone_map.distinct_count = 1ULL;

    if (eb == 16u) {
        const uint64_t h = tzdb_hash_bytes64(fc.const_fixed_val, 16u);
        out_desc.zone_map.bloom64 = tzdb_bloom64_mask(h);
        uint64_t lo = 0ULL;
        int64_t hi = 0;
        std::memcpy(&lo, fc.const_fixed_val, 8u);
        std::memcpy(&hi, fc.const_fixed_val + 8u, 8u);
        const int64_t expected_hi = (static_cast<int64_t>(lo) < 0) ? -1LL : 0LL;
        if (hi == expected_hi) {
            out_desc.zone_map.has_min_max = 1u;
            out_desc.zone_map.min_i64 = static_cast<int64_t>(lo);
            out_desc.zone_map.max_i64 = static_cast<int64_t>(lo);
        }
    } else {
        const uint64_t raw_u64 = LoadFixedRawU64Host(fc.const_fixed_val, eb, 0u, is_signed_int);
        out_desc.zone_map.bloom64 = tzdb_bloom64_mask(tzdb_mix64(raw_u64));
        if (is_floating) {
            double dv = 0.0;
            if (eb == 4u) {
                float fv = 0.0f;
                std::memcpy(&fv, fc.const_fixed_val, 4u);
                dv = static_cast<double>(fv);
            } else {
                std::memcpy(&dv, fc.const_fixed_val, 8u);
            }
            if (!std::isnan(dv)) {
                out_desc.zone_map.has_min_max = 1u;
                out_desc.zone_map.min_f64 = dv;
                out_desc.zone_map.max_f64 = dv;
                if (out_agg) {
                    out_agg->min_count = row_count;
                    out_agg->max_count = row_count;
                    out_agg->flags |= TZDB_RG_AGG_FLAG_HAS_EXT_CNT;
                    if (std::isfinite(dv)) {
                        const double total_f64 = dv * static_cast<double>(row_count);
                        std::memcpy(&out_agg->sum_lo, &total_f64, 8u);
                        out_agg->sum_hi = 0LL;
                        out_agg->flags |= (TZDB_RG_AGG_FLAG_HAS_SUM | TZDB_RG_AGG_FLAG_SUM_F64);
                    }
                }
            }
        } else if (is_signed_int) {
            const int64_t sv = static_cast<int64_t>(raw_u64);
            out_desc.zone_map.has_min_max = 1u;
            out_desc.zone_map.min_i64 = sv;
            out_desc.zone_map.max_i64 = sv;
            if (out_agg) {
                MulSigned64xU32To128(sv, row_count, out_agg->sum_lo, out_agg->sum_hi);
                out_agg->min_count = row_count;
                out_agg->max_count = row_count;
                out_agg->flags |= (TZDB_RG_AGG_FLAG_HAS_SUM | TZDB_RG_AGG_FLAG_HAS_EXT_CNT);
            }
        } else {
            out_desc.zone_map.has_min_max = 1u;
            std::memcpy(&out_desc.zone_map.min_i64, &raw_u64, 8u);
            std::memcpy(&out_desc.zone_map.max_i64, &raw_u64, 8u);
            if (out_agg) {
                uint64_t lo = 0ULL, hi = 0ULL;
                MulUnsigned64xU32To128(raw_u64, row_count, lo, hi);
                out_agg->sum_lo = lo;
                out_agg->sum_hi = static_cast<int64_t>(hi);
                out_agg->min_count = row_count;
                out_agg->max_count = row_count;
                out_agg->flags |= (TZDB_RG_AGG_FLAG_HAS_SUM | TZDB_RG_AGG_FLAG_HAS_EXT_CNT);
            }
        }
    }

    const uint32_t data_bytes = (eb == 16u) ? 16u : 8u;
    out_bytes.assign(data_bytes, 0u);
    std::memcpy(out_bytes.data(), fc.const_fixed_val, eb);
    out_desc.uncompressed_bytes = data_bytes;
    out_desc.compressed_bytes = data_bytes;
}

// Zero-GPU O(1) emitter for all-NULL or all-valid constant VARCHAR RG chunks (including all-"").
// Bit-exact match with GPU encoder wire format, ZoneMap, and Bloom64.
void EmitConstantVarcharChunk(const FlattenedColumn &fc, uint64_t row_start, uint32_t row_count,
                              std::vector<uint8_t> &out_bytes, TzdbChunkDesc &out_desc,
                              TzdbRgAggStats *out_agg = nullptr) {
    std::memset(&out_desc, 0, sizeof(out_desc));
    if (out_agg) std::memset(out_agg, 0, sizeof(*out_agg));
    out_desc.row_start = row_start;
    out_desc.row_count = row_count;
    out_desc.inner_codec = TZDB_INNER_VARCHAR_CONSTANT;
    out_desc.outer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);

    if (fc.all_null) {
        out_desc.validity_mode = TZDB_VAL_ALL_NULL;
        out_desc.uncompressed_bytes = 0u;
        out_desc.compressed_bytes = 0u;
        out_desc.extra_u32_0 = 1u;
        out_desc.extra_u32_1 = 0u;
        out_desc.zone_map.null_count = static_cast<uint64_t>(row_count);
        out_desc.zone_map.distinct_count = 0ULL;
        out_desc.zone_map.bloom64 = 0ULL;
        out_desc.zone_map.has_min_max = 0u;
        out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_ALL_ASCII;
        if (out_agg) out_agg->flags |= TZDB_RG_AGG_FLAG_HAS_EXT_CNT;
        out_bytes.clear();
        return;
    }

    const uint32_t slen = static_cast<uint32_t>(fc.const_str_val.size());
    const uint8_t *sp =
        (slen > 0u) ? reinterpret_cast<const uint8_t *>(fc.const_str_val.data()) : nullptr;
    const uint64_t h = tzdb_hash_bytes64(sp, slen);
    const uint64_t p8 = tzdb_str_prefix8_be(sp, slen);

    out_desc.validity_mode = TZDB_VAL_ALL_VALID;
    out_desc.extra_u32_0 = 2u;
    out_desc.extra_u32_1 = slen;
    out_desc.zone_map.null_count = 0ULL;
    out_desc.zone_map.distinct_count = 1ULL;
    out_desc.zone_map.bloom64 = tzdb_bloom64_mask(h);
    out_desc.zone_map.has_min_max = 1u;
    out_desc.zone_map.min_str8 = p8;
    out_desc.zone_map.max_str8 = p8;
    if (BytesAreAllAscii(sp, slen)) {
        out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_ALL_ASCII;
    }
    if (out_agg) {
        out_agg->min_count = row_count;
        out_agg->max_count = row_count;
        out_agg->empty_str_count = (slen == 0u) ? row_count : 0u;
        out_agg->flags |= TZDB_RG_AGG_FLAG_HAS_EXT_CNT;
    }

    TzdbInnerVarcharConstHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.num_rows = row_count;
    hdr.str_len = slen;
    hdr.flags = 0u;
    hdr.reserved = 0u;

    const uint32_t data_sz = static_cast<uint32_t>(sizeof(hdr)) + slen;
    out_bytes.resize(data_sz);
    std::memcpy(out_bytes.data(), &hdr, sizeof(hdr));
    if (slen > 0u) {
        std::memcpy(out_bytes.data() + sizeof(hdr), sp, slen);
    }
    out_desc.uncompressed_bytes = data_sz;
    out_desc.compressed_bytes = data_sz;
}

void InitFlattenedColumn(FlattenedColumn &col, const TzdbColSchema &schema,
                         uint32_t rg_target_rows) {
    col.is_varchar = (schema.logical_type == TZDB_TYPE_VARCHAR);
    col.elem_bytes = schema.type_width;
    col.reserve_rows = (rg_target_rows > 0u) ? rg_target_rows : kDefaultRgRows;
    col.materialized = false;
    col.seen_valid = false;
    col.has_null = false;
    col.all_null = false;
    col.all_constant = false;
    col.row_cursor = 0u;
    col.null_count = 0u;
    std::memset(col.const_fixed_val, 0, sizeof(col.const_fixed_val));
    col.const_str_val.clear();
    col.fixed_bytes.clear();
    col.str_offsets.clear();
    col.str_bytes.clear();
    col.valid_bits.clear();
}

void ResetFlattenedColumnKeepingCapacity(FlattenedColumn &col) {
    col.materialized = false;
    col.seen_valid = false;
    col.has_null = false;
    col.all_null = false;
    col.all_constant = false;
    col.row_cursor = 0u;
    col.null_count = 0u;
    std::memset(col.const_fixed_val, 0, sizeof(col.const_fixed_val));
    col.const_str_val.clear();
    col.fixed_bytes.clear();
    col.str_offsets.clear();
    col.str_bytes.clear();
    col.valid_bits.clear();
}

inline void EnsureColValidBits(FlattenedColumn &col, uint32_t total_rows_needed) {
    const uint32_t need_words = (total_rows_needed + 63u) / 64u;
    if (!col.has_null) {
        col.has_null = true;
        col.valid_bits.assign(need_words, 0xFFFFFFFFFFFFFFFFULL);
    } else if (col.valid_bits.size() < need_words) {
        col.valid_bits.resize(need_words, 0xFFFFFFFFFFFFFFFFULL);
    }
}

inline void EnsureColStrBytesCap(FlattenedColumn &col, size_t need_bytes) {
    if (need_bytes > col.str_bytes.capacity()) {
        const size_t cap = col.str_bytes.capacity();
        const size_t grown = (cap == 0u)
                                 ? std::max<size_t>(need_bytes, static_cast<size_t>(65536u))
                                 : std::max<size_t>(need_bytes, cap + (cap >> 1u) + 65536u);
        col.str_bytes.reserve(grown);
    }
}

inline bool StrEqualsRef(const string_t &s, const char *ref_ptr, uint32_t ref_len) {
    const uint32_t slen = static_cast<uint32_t>(s.GetSize());
    return slen == ref_len && (slen == 0u || std::memcmp(s.GetData(), ref_ptr, slen) == 0);
}

void MaterializeFixedCol(FlattenedColumn &col, uint32_t new_total_rows) {
    if (col.materialized) return;
    col.materialized = true;
    const size_t eb = static_cast<size_t>(col.elem_bytes);
    const size_t cap_rows = std::max<size_t>(col.reserve_rows, new_total_rows);
    if (col.fixed_bytes.capacity() < cap_rows * eb) {
        col.fixed_bytes.reserve(cap_rows * eb);
    }
    col.fixed_bytes.resize(static_cast<size_t>(col.row_cursor) * eb);
    if (col.row_cursor == 0u) {
        return;
    }
    if (!col.seen_valid) {
        std::memset(col.fixed_bytes.data(), 0, static_cast<size_t>(col.row_cursor) * eb);
        EnsureColValidBits(col, new_total_rows);
        ClearValidRange(col.valid_bits, 0u, col.row_cursor);
    } else {
        FillFixedValue(col.fixed_bytes.data(), col.row_cursor, col.elem_bytes, col.const_fixed_val);
    }
}

void MaterializeVarcharCol(FlattenedColumn &col, uint32_t new_total_rows, size_t extra_bytes_hint) {
    if (col.materialized) return;
    col.materialized = true;
    const size_t cap_offs = std::max<size_t>(col.reserve_rows, new_total_rows) + 1u;
    if (col.str_offsets.capacity() < cap_offs) {
        col.str_offsets.reserve(cap_offs);
    }
    if (col.row_cursor == 0u) {
        col.str_offsets.assign_zero(1u);
        col.str_bytes.clear();
        if (extra_bytes_hint > 0u) {
            EnsureColStrBytesCap(col, extra_bytes_hint);
        }
        col.const_str_val.clear();
        return;
    }
    if (!col.seen_valid) {
        col.str_offsets.assign_zero(static_cast<size_t>(col.row_cursor) + 1u);
        col.str_bytes.clear();
        if (extra_bytes_hint > 0u) {
            EnsureColStrBytesCap(col, extra_bytes_hint);
        }
        EnsureColValidBits(col, new_total_rows);
        ClearValidRange(col.valid_bits, 0u, col.row_cursor);
        col.const_str_val.clear();
        return;
    }
    const uint32_t clen = static_cast<uint32_t>(col.const_str_val.size());
    if (clen == 0u) {
        col.str_offsets.assign_zero(static_cast<size_t>(col.row_cursor) + 1u);
        col.str_bytes.clear();
        if (extra_bytes_hint > 0u) {
            EnsureColStrBytesCap(col, extra_bytes_hint);
        }
    } else {
        const size_t prev_bytes = static_cast<size_t>(col.row_cursor) * static_cast<size_t>(clen);
        EnsureColStrBytesCap(col, prev_bytes + extra_bytes_hint);
        col.str_bytes.resize(prev_bytes);
        col.str_offsets.resize(static_cast<size_t>(col.row_cursor) + 1u);
        col.str_offsets[0] = 0u;
        const char *cptr = col.const_str_val.data();
        uint32_t bpos = 0u;
        for (uint32_t r = 0u; r < col.row_cursor; ++r) {
            std::memcpy(col.str_bytes.data() + bpos, cptr, clen);
            bpos += clen;
            col.str_offsets[r + 1u] = bpos;
        }
    }
    col.const_str_val.clear();
}

inline void GatherFixedSelectedAllValid(uint8_t *dst, const uint8_t *src, const SelectionVector *sel,
                                        idx_t cnt, uint32_t eb) {
    const sel_t *sd = sel ? sel->data() : nullptr;
    if (!sd) {
        std::memcpy(dst, src, static_cast<size_t>(cnt) * eb);
        return;
    }
    if (eb == 1u) {
        for (idx_t r = 0; r < cnt; ++r) {
            dst[r] = src[sd[r]];
        }
    } else if (eb == 2u) {
        uint16_t *d = reinterpret_cast<uint16_t *>(dst);
        const uint16_t *s = reinterpret_cast<const uint16_t *>(src);
        for (idx_t r = 0; r < cnt; ++r) {
            d[r] = s[sd[r]];
        }
    } else if (eb == 4u) {
        uint32_t *d = reinterpret_cast<uint32_t *>(dst);
        const uint32_t *s = reinterpret_cast<const uint32_t *>(src);
        for (idx_t r = 0; r < cnt; ++r) {
            d[r] = s[sd[r]];
        }
    } else if (eb == 8u) {
        uint64_t *d = reinterpret_cast<uint64_t *>(dst);
        const uint64_t *s = reinterpret_cast<const uint64_t *>(src);
        for (idx_t r = 0; r < cnt; ++r) {
            d[r] = s[sd[r]];
        }
    } else {
        for (idx_t r = 0; r < cnt; ++r) {
            std::memcpy(dst + static_cast<size_t>(r) * eb,
                        src + static_cast<size_t>(sd[r]) * eb, eb);
        }
    }
}

inline void AppendFlatNullBitsFast(FlattenedColumn &col, const ValidityMask &val, idx_t cnt,
                                   uint32_t new_total) {
    if (val.AllValid()) return;
    const uint64_t *vwords = reinterpret_cast<const uint64_t *>(val.GetData());
    if (!vwords) return;
    const idx_t n_full = cnt >> 6u;
    for (idx_t w = 0; w < n_full; ++w) {
        uint64_t inv = ~vwords[w];
        if (inv == 0ULL) continue;
        EnsureColValidBits(col, new_total);
        const uint32_t base = col.row_cursor + static_cast<uint32_t>(w << 6u);
        while (inv != 0ULL) {
            const uint32_t b = TzdbCtz64(inv);
            const uint32_t gr = base + b;
            col.valid_bits[gr >> 6u] &= ~(1ULL << (gr & 63u));
            ++col.null_count;
            inv &= (inv - 1ULL);
        }
    }
    const idx_t tail_start = n_full << 6u;
    if (tail_start < cnt) {
        const idx_t rem = cnt - tail_start;
        const uint64_t tail_mask = (1ULL << rem) - 1ULL;
        uint64_t inv = (~vwords[n_full]) & tail_mask;
        if (inv != 0ULL) {
            EnsureColValidBits(col, new_total);
            const uint32_t base = col.row_cursor + static_cast<uint32_t>(tail_start);
            while (inv != 0ULL) {
                const uint32_t b = TzdbCtz64(inv);
                const uint32_t gr = base + b;
                col.valid_bits[gr >> 6u] &= ~(1ULL << (gr & 63u));
                ++col.null_count;
                inv &= (inv - 1ULL);
            }
        }
    }
}

void AppendFixedVectorToCol(FlattenedColumn &col, Vector &vec, idx_t cnt) {
    if (cnt == 0u) return;
    const uint32_t cnt32 = static_cast<uint32_t>(cnt);
    const uint32_t new_total = col.row_cursor + cnt32;
    const uint32_t eb = col.elem_bytes;
    const VectorType vtype = vec.GetVectorType();

    if (vtype == VectorType::FLAT_VECTOR) {
        const uint8_t *src = FlatVector::GetData<uint8_t>(vec);
        auto &val = FlatVector::Validity(vec);
        const bool all_valid = val.AllValid();
        if (!col.materialized) {
            if (all_valid) {
                if (col.row_cursor == 0u) {
                    if (FixedBytesEqualAll(src, cnt, eb, src)) {
                        std::memcpy(col.const_fixed_val, src, eb);
                        col.seen_valid = true;
                        col.row_cursor = new_total;
                        return;
                    }
                } else if (col.seen_valid &&
                           FixedBytesEqualAll(src, cnt, eb, col.const_fixed_val)) {
                    col.row_cursor = new_total;
                    return;
                }
            } else {
                const idx_t valid_cnt = val.CountValid(cnt);
                if (valid_cnt == 0u) {
                    if (!col.seen_valid) {
                        col.null_count += cnt32;
                        col.row_cursor = new_total;
                        return;
                    }
                } else if (valid_cnt == cnt) {
                    if (col.row_cursor == 0u) {
                        if (FixedBytesEqualAll(src, cnt, eb, src)) {
                            std::memcpy(col.const_fixed_val, src, eb);
                            col.seen_valid = true;
                            col.row_cursor = new_total;
                            return;
                        }
                    } else if (col.seen_valid &&
                               FixedBytesEqualAll(src, cnt, eb, col.const_fixed_val)) {
                        col.row_cursor = new_total;
                        return;
                    }
                }
            }
            MaterializeFixedCol(col, new_total);
        }

        // Direct uninitialized append avoids vector::resize() zero-initialization before memcpy.
        col.fixed_bytes.append_raw(src, static_cast<size_t>(cnt32) * eb);
        if (col.has_null) {
            EnsureColValidBits(col, new_total);
        }
        if (!all_valid) {
            AppendFlatNullBitsFast(col, val, cnt, new_total);
        }
        col.row_cursor = new_total;
        return;
    }

    if (vtype == VectorType::CONSTANT_VECTOR) {
        if (ConstantVector::IsNull(vec)) {
            if (!col.materialized && !col.seen_valid) {
                col.null_count += cnt32;
                col.row_cursor = new_total;
                return;
            }
            MaterializeFixedCol(col, new_total);
            const size_t old_bytes = static_cast<size_t>(col.row_cursor) * eb;
            col.fixed_bytes.resize(static_cast<size_t>(new_total) * eb);
            std::memset(col.fixed_bytes.data() + old_bytes, 0, static_cast<size_t>(cnt32) * eb);
            EnsureColValidBits(col, new_total);
            ClearValidRange(col.valid_bits, col.row_cursor, cnt32);
            col.null_count += cnt32;
            col.row_cursor = new_total;
            return;
        }
        const uint8_t *src = ConstantVector::GetData<uint8_t>(vec);
        if (!col.materialized) {
            if (col.row_cursor == 0u) {
                std::memcpy(col.const_fixed_val, src, eb);
                col.seen_valid = true;
                col.row_cursor = new_total;
                return;
            }
            if (col.seen_valid && std::memcmp(col.const_fixed_val, src, eb) == 0) {
                col.row_cursor = new_total;
                return;
            }
            MaterializeFixedCol(col, new_total);
        }
        const size_t old_bytes = static_cast<size_t>(col.row_cursor) * eb;
        col.fixed_bytes.resize(static_cast<size_t>(new_total) * eb);
        if (col.has_null) {
            EnsureColValidBits(col, new_total);
        }
        FillFixedValue(col.fixed_bytes.data() + old_bytes, cnt32, eb, src);
        col.row_cursor = new_total;
        return;
    }

    // Fast path for flat-backed DICTIONARY_VECTOR (common from Parquet dictionary pages):
    // skips ToUnifiedFormat overhead and uses typed gather when all_valid.
    if (vtype == VectorType::DICTIONARY_VECTOR &&
        DictionaryVector::Child(vec).GetVectorType() == VectorType::FLAT_VECTOR &&
        col.materialized) {
        Vector &child = DictionaryVector::Child(vec);
        const auto &sel = DictionaryVector::SelVector(vec);
        const uint8_t *src = FlatVector::GetData<uint8_t>(child);
        auto &val = FlatVector::Validity(child);
        const bool all_valid = val.AllValid();
        const size_t old_bytes = static_cast<size_t>(col.row_cursor) * eb;
        col.fixed_bytes.resize(static_cast<size_t>(new_total) * eb);
        if (col.has_null) {
            EnsureColValidBits(col, new_total);
        }
        uint8_t *dst = col.fixed_bytes.data() + old_bytes;
        if (all_valid) {
            GatherFixedSelectedAllValid(dst, src, &sel, cnt, eb);
        } else {
            for (idx_t r = 0; r < cnt; ++r) {
                const idx_t sidx = sel.get_index(r);
                if (!val.RowIsValid(sidx)) {
                    EnsureColValidBits(col, new_total);
                    const uint32_t gr = col.row_cursor + static_cast<uint32_t>(r);
                    col.valid_bits[gr >> 6u] &= ~(1ULL << (gr & 63u));
                    std::memset(dst + static_cast<size_t>(r) * eb, 0, eb);
                    ++col.null_count;
                } else {
                    std::memcpy(dst + static_cast<size_t>(r) * eb,
                                src + static_cast<size_t>(sidx) * eb, eb);
                }
            }
        }
        col.row_cursor = new_total;
        return;
    }

    UnifiedVectorFormat vdata;
    vec.ToUnifiedFormat(cnt, vdata);
    const uint8_t *src = UnifiedVectorFormat::GetData<uint8_t>(vdata);
    const bool all_valid = vdata.validity.AllValid();
    if (!col.materialized) {
        bool chunk_any_valid = false;
        bool chunk_any_null = false;
        bool chunk_all_same = true;
        const uint8_t *chunk_first_ptr = nullptr;
        for (idx_t r = 0; r < cnt; ++r) {
            const idx_t sidx = vdata.sel->get_index(r);
            if (!all_valid && !vdata.validity.RowIsValid(sidx)) {
                chunk_any_null = true;
                if (chunk_any_valid) break;
            } else {
                if (chunk_any_null) {
                    chunk_any_valid = true;
                    break;
                }
                const uint8_t *vp = src + static_cast<size_t>(sidx) * eb;
                if (!chunk_any_valid) {
                    chunk_any_valid = true;
                    chunk_first_ptr = vp;
                    if (col.row_cursor > 0u &&
                        (!col.seen_valid || std::memcmp(col.const_fixed_val, vp, eb) != 0)) {
                        chunk_all_same = false;
                        break;
                    }
                } else if (std::memcmp(chunk_first_ptr, vp, eb) != 0) {
                    chunk_all_same = false;
                    break;
                }
            }
        }
        if (!chunk_any_valid) {
            if (!col.seen_valid) {
                col.null_count += cnt32;
                col.row_cursor = new_total;
                return;
            }
        } else if (!chunk_any_null && chunk_all_same) {
            if (col.row_cursor == 0u) {
                std::memcpy(col.const_fixed_val, chunk_first_ptr, eb);
                col.seen_valid = true;
            }
            col.row_cursor = new_total;
            return;
        }
        MaterializeFixedCol(col, new_total);
    }

    const size_t old_bytes = static_cast<size_t>(col.row_cursor) * eb;
    col.fixed_bytes.resize(static_cast<size_t>(new_total) * eb);
    if (col.has_null) {
        EnsureColValidBits(col, new_total);
    }
    uint8_t *dst = col.fixed_bytes.data() + old_bytes;
    if (all_valid) {
        GatherFixedSelectedAllValid(dst, src, vdata.sel, cnt, eb);
    } else {
        for (idx_t r = 0; r < cnt; ++r) {
            const idx_t sidx = vdata.sel->get_index(r);
            if (!vdata.validity.RowIsValid(sidx)) {
                EnsureColValidBits(col, new_total);
                const uint32_t gr = col.row_cursor + static_cast<uint32_t>(r);
                col.valid_bits[gr >> 6u] &= ~(1ULL << (gr & 63u));
                std::memset(dst + static_cast<size_t>(r) * eb, 0, eb);
                ++col.null_count;
            } else {
                std::memcpy(dst + static_cast<size_t>(r) * eb,
                            src + static_cast<size_t>(sidx) * eb, eb);
            }
        }
    }
    col.row_cursor = new_total;
}

void AppendVarcharVectorToCol(FlattenedColumn &col, Vector &vec, idx_t cnt) {
    if (cnt == 0u) return;
    const uint32_t cnt32 = static_cast<uint32_t>(cnt);
    const uint32_t new_total = col.row_cursor + cnt32;
    const VectorType vtype = vec.GetVectorType();

    if (vtype == VectorType::FLAT_VECTOR) {
        const string_t *strs = FlatVector::GetData<string_t>(vec);
        auto &val = FlatVector::Validity(vec);
        const bool all_valid = val.AllValid();
        if (!col.materialized) {
            if (all_valid) {
                if (col.row_cursor == 0u) {
                    const uint32_t rlen = static_cast<uint32_t>(strs[0].GetSize());
                    const char *rptr = strs[0].GetData();
                    if (rlen <= 0xFFFFFFE0u &&
                        static_cast<uint64_t>(new_total) * rlen <= kMaxLocalVarcharRgBytes) {
                        bool all_eq = true;
                        for (idx_t r = 1; r < cnt; ++r) {
                            if (!StrEqualsRef(strs[r], rptr, rlen)) {
                                all_eq = false;
                                break;
                            }
                        }
                        if (all_eq) {
                            if (rlen > 0u) {
                                col.const_str_val.assign(rptr, rlen);
                            }
                            col.seen_valid = true;
                            col.row_cursor = new_total;
                            return;
                        }
                    }
                } else if (col.seen_valid) {
                    const uint32_t rlen = static_cast<uint32_t>(col.const_str_val.size());
                    const char *rptr = col.const_str_val.data();
                    if (static_cast<uint64_t>(new_total) * rlen <= kMaxLocalVarcharRgBytes) {
                        bool all_eq = true;
                        for (idx_t r = 0; r < cnt; ++r) {
                            if (!StrEqualsRef(strs[r], rptr, rlen)) {
                                all_eq = false;
                                break;
                            }
                        }
                        if (all_eq) {
                            col.row_cursor = new_total;
                            return;
                        }
                    }
                }
            } else {
                bool chunk_any_valid = false;
                bool chunk_any_null = false;
                bool chunk_all_same = true;
                const char *first_ptr = nullptr;
                uint32_t first_len = 0u;
                for (idx_t r = 0; r < cnt; ++r) {
                    if (!val.RowIsValid(r)) {
                        chunk_any_null = true;
                        if (chunk_any_valid) break;
                    } else {
                        if (chunk_any_null) {
                            chunk_any_valid = true;
                            break;
                        }
                        const uint32_t slen = static_cast<uint32_t>(strs[r].GetSize());
                        const char *sptr = strs[r].GetData();
                        if (!chunk_any_valid) {
                            chunk_any_valid = true;
                            first_ptr = sptr;
                            first_len = slen;
                            if (first_len > 0xFFFFFFE0u ||
                                static_cast<uint64_t>(new_total) * first_len >
                                    kMaxLocalVarcharRgBytes) {
                                chunk_all_same = false;
                                break;
                            }
                            if (col.row_cursor > 0u &&
                                (!col.seen_valid ||
                                 !StrEqualsRef(strs[r], col.const_str_val.data(),
                                               static_cast<uint32_t>(col.const_str_val.size())))) {
                                chunk_all_same = false;
                                break;
                            }
                        } else if (!StrEqualsRef(strs[r], first_ptr, first_len)) {
                            chunk_all_same = false;
                            break;
                        }
                    }
                }
                if (!chunk_any_valid) {
                    if (!col.seen_valid) {
                        col.null_count += cnt32;
                        col.row_cursor = new_total;
                        return;
                    }
                } else if (!chunk_any_null && chunk_all_same) {
                    if (col.row_cursor == 0u) {
                        if (first_len > 0u) {
                            col.const_str_val.assign(first_ptr, first_len);
                        }
                        col.seen_valid = true;
                    }
                    col.row_cursor = new_total;
                    return;
                }
            }
        }

        size_t chunk_bytes = 0u;
        if (all_valid) {
            for (idx_t r = 0; r < cnt; ++r) {
                chunk_bytes += strs[r].GetSize();
            }
        } else {
            for (idx_t r = 0; r < cnt; ++r) {
                if (val.RowIsValid(r)) {
                    chunk_bytes += strs[r].GetSize();
                }
            }
        }
        if (!col.materialized) {
            MaterializeVarcharCol(col, new_total, chunk_bytes);
        }
        if (col.has_null) {
            EnsureColValidBits(col, new_total);
        }
        const size_t old_bytes = col.str_bytes.size();
        EnsureColStrBytesCap(col, old_bytes + chunk_bytes);
        col.str_bytes.resize(old_bytes + chunk_bytes);
        col.str_offsets.resize(static_cast<size_t>(new_total) + 1u);

        uint32_t bcur = static_cast<uint32_t>(old_bytes);
        uint8_t *dst_b = col.str_bytes.empty() ? nullptr : col.str_bytes.data();
        uint32_t *dst_o = col.str_offsets.data();
        if (all_valid) {
            for (idx_t r = 0; r < cnt; ++r) {
                const uint32_t slen = static_cast<uint32_t>(strs[r].GetSize());
                if (slen > 0u) {
                    std::memcpy(dst_b + bcur, strs[r].GetData(), slen);
                    bcur += slen;
                }
                dst_o[col.row_cursor + static_cast<uint32_t>(r) + 1u] = bcur;
            }
        } else {
            for (idx_t r = 0; r < cnt; ++r) {
                const uint32_t gr = col.row_cursor + static_cast<uint32_t>(r);
                if (!val.RowIsValid(r)) {
                    EnsureColValidBits(col, new_total);
                    col.valid_bits[gr >> 6u] &= ~(1ULL << (gr & 63u));
                    ++col.null_count;
                } else {
                    const uint32_t slen = static_cast<uint32_t>(strs[r].GetSize());
                    if (slen > 0u) {
                        std::memcpy(dst_b + bcur, strs[r].GetData(), slen);
                        bcur += slen;
                    }
                }
                dst_o[gr + 1u] = bcur;
            }
        }
        col.row_cursor = new_total;
        return;
    }

    if (vtype == VectorType::CONSTANT_VECTOR) {
        if (ConstantVector::IsNull(vec)) {
            if (!col.materialized && !col.seen_valid) {
                col.null_count += cnt32;
                col.row_cursor = new_total;
                return;
            }
            if (!col.materialized) {
                MaterializeVarcharCol(col, new_total, 0u);
            }
            EnsureColValidBits(col, new_total);
            ClearValidRange(col.valid_bits, col.row_cursor, cnt32);
            const uint32_t bcur = static_cast<uint32_t>(col.str_bytes.size());
            col.str_offsets.resize(static_cast<size_t>(new_total) + 1u);
            for (uint32_t r = 0u; r < cnt32; ++r) {
                col.str_offsets[col.row_cursor + r + 1u] = bcur;
            }
            col.null_count += cnt32;
            col.row_cursor = new_total;
            return;
        }
        const string_t &s = *ConstantVector::GetData<string_t>(vec);
        const uint32_t slen = static_cast<uint32_t>(s.GetSize());
        const char *sptr = s.GetData();
        if (!col.materialized) {
            if (col.row_cursor == 0u) {
                if (slen <= 0xFFFFFFE0u &&
                    static_cast<uint64_t>(new_total) * slen <= kMaxLocalVarcharRgBytes) {
                    if (slen > 0u) {
                        col.const_str_val.assign(sptr, slen);
                    }
                    col.seen_valid = true;
                    col.row_cursor = new_total;
                    return;
                }
            } else if (col.seen_valid && slen == col.const_str_val.size() &&
                       (slen == 0u || std::memcmp(sptr, col.const_str_val.data(), slen) == 0) &&
                       static_cast<uint64_t>(new_total) * slen <= kMaxLocalVarcharRgBytes) {
                col.row_cursor = new_total;
                return;
            }
            MaterializeVarcharCol(col, new_total, static_cast<size_t>(cnt32) * slen);
        }
        if (col.has_null) {
            EnsureColValidBits(col, new_total);
        }
        const size_t old_bytes = col.str_bytes.size();
        const size_t add_bytes = static_cast<size_t>(cnt32) * slen;
        if (add_bytes > 0u) {
            EnsureColStrBytesCap(col, old_bytes + add_bytes);
            col.str_bytes.resize(old_bytes + add_bytes);
        }
        col.str_offsets.resize(static_cast<size_t>(new_total) + 1u);
        uint32_t bcur = static_cast<uint32_t>(old_bytes);
        for (uint32_t r = 0u; r < cnt32; ++r) {
            if (slen > 0u) {
                std::memcpy(col.str_bytes.data() + bcur, sptr, slen);
                bcur += slen;
            }
            col.str_offsets[col.row_cursor + r + 1u] = bcur;
        }
        col.row_cursor = new_total;
        return;
    }

    // Fast path for flat-backed DICTIONARY_VECTOR VARCHAR (avoids ToUnifiedFormat & validity checks
    // on the common all-valid materialized dictionary path).
    if (vtype == VectorType::DICTIONARY_VECTOR &&
        DictionaryVector::Child(vec).GetVectorType() == VectorType::FLAT_VECTOR &&
        col.materialized) {
        Vector &child = DictionaryVector::Child(vec);
        const auto &sel = DictionaryVector::SelVector(vec);
        const sel_t *sd = sel.data();
        const string_t *strs = FlatVector::GetData<string_t>(child);
        auto &val = FlatVector::Validity(child);
        const bool all_valid = val.AllValid();
        size_t chunk_bytes = 0u;
        if (all_valid) {
            if (sd) {
                for (idx_t r = 0; r < cnt; ++r) {
                    chunk_bytes += strs[sd[r]].GetSize();
                }
            } else {
                for (idx_t r = 0; r < cnt; ++r) {
                    chunk_bytes += strs[r].GetSize();
                }
            }
        } else {
            for (idx_t r = 0; r < cnt; ++r) {
                const idx_t sidx = sd ? static_cast<idx_t>(sd[r]) : r;
                if (val.RowIsValid(sidx)) chunk_bytes += strs[sidx].GetSize();
            }
        }
        if (col.has_null) {
            EnsureColValidBits(col, new_total);
        }
        const size_t old_bytes = col.str_bytes.size();
        EnsureColStrBytesCap(col, old_bytes + chunk_bytes);
        col.str_bytes.resize(old_bytes + chunk_bytes);
        col.str_offsets.resize(static_cast<size_t>(new_total) + 1u);

        uint32_t bcur = static_cast<uint32_t>(old_bytes);
        uint8_t *dst_b = col.str_bytes.empty() ? nullptr : col.str_bytes.data();
        uint32_t *dst_o = col.str_offsets.data() + col.row_cursor + 1u;
        if (all_valid) {
            if (sd) {
                for (idx_t r = 0; r < cnt; ++r) {
                    const string_t &s = strs[sd[r]];
                    const uint32_t slen = static_cast<uint32_t>(s.GetSize());
                    if (slen > 0u) {
                        std::memcpy(dst_b + bcur, s.GetData(), slen);
                        bcur += slen;
                    }
                    dst_o[r] = bcur;
                }
            } else {
                for (idx_t r = 0; r < cnt; ++r) {
                    const string_t &s = strs[r];
                    const uint32_t slen = static_cast<uint32_t>(s.GetSize());
                    if (slen > 0u) {
                        std::memcpy(dst_b + bcur, s.GetData(), slen);
                        bcur += slen;
                    }
                    dst_o[r] = bcur;
                }
            }
        } else {
            for (idx_t r = 0; r < cnt; ++r) {
                const uint32_t gr = col.row_cursor + static_cast<uint32_t>(r);
                const idx_t sidx = sd ? static_cast<idx_t>(sd[r]) : r;
                if (!val.RowIsValid(sidx)) {
                    EnsureColValidBits(col, new_total);
                    col.valid_bits[gr >> 6u] &= ~(1ULL << (gr & 63u));
                    ++col.null_count;
                } else {
                    const uint32_t slen = static_cast<uint32_t>(strs[sidx].GetSize());
                    if (slen > 0u) {
                        std::memcpy(dst_b + bcur, strs[sidx].GetData(), slen);
                        bcur += slen;
                    }
                }
                dst_o[r] = bcur;
            }
        }
        col.row_cursor = new_total;
        return;
    }

    UnifiedVectorFormat vdata;
    vec.ToUnifiedFormat(cnt, vdata);
    const string_t *strs = UnifiedVectorFormat::GetData<string_t>(vdata);
    const bool all_valid = vdata.validity.AllValid();
    if (!col.materialized) {
        bool chunk_any_valid = false;
        bool chunk_any_null = false;
        bool chunk_all_same = true;
        const char *first_ptr = nullptr;
        uint32_t first_len = 0u;
        for (idx_t r = 0; r < cnt; ++r) {
            const idx_t sidx = vdata.sel->get_index(r);
            if (!all_valid && !vdata.validity.RowIsValid(sidx)) {
                chunk_any_null = true;
                if (chunk_any_valid) break;
            } else {
                if (chunk_any_null) {
                    chunk_any_valid = true;
                    break;
                }
                const uint32_t slen = static_cast<uint32_t>(strs[sidx].GetSize());
                const char *sptr = strs[sidx].GetData();
                if (!chunk_any_valid) {
                    chunk_any_valid = true;
                    first_ptr = sptr;
                    first_len = slen;
                    if (first_len > 0xFFFFFFE0u ||
                        static_cast<uint64_t>(new_total) * first_len > kMaxLocalVarcharRgBytes) {
                        chunk_all_same = false;
                        break;
                    }
                    if (col.row_cursor > 0u &&
                        (!col.seen_valid ||
                         !StrEqualsRef(strs[sidx], col.const_str_val.data(),
                                       static_cast<uint32_t>(col.const_str_val.size())))) {
                        chunk_all_same = false;
                        break;
                    }
                } else if (!StrEqualsRef(strs[sidx], first_ptr, first_len)) {
                    chunk_all_same = false;
                    break;
                }
            }
        }
        if (!chunk_any_valid) {
            if (!col.seen_valid) {
                col.null_count += cnt32;
                col.row_cursor = new_total;
                return;
            }
        } else if (!chunk_any_null && chunk_all_same) {
            if (col.row_cursor == 0u) {
                if (first_len > 0u) {
                    col.const_str_val.assign(first_ptr, first_len);
                }
                col.seen_valid = true;
            }
            col.row_cursor = new_total;
            return;
        }
    }

    size_t chunk_bytes = 0u;
    for (idx_t r = 0; r < cnt; ++r) {
        const idx_t sidx = vdata.sel->get_index(r);
        if (all_valid || vdata.validity.RowIsValid(sidx)) {
            chunk_bytes += strs[sidx].GetSize();
        }
    }
    if (!col.materialized) {
        MaterializeVarcharCol(col, new_total, chunk_bytes);
    }
    if (col.has_null) {
        EnsureColValidBits(col, new_total);
    }
    const size_t old_bytes = col.str_bytes.size();
    EnsureColStrBytesCap(col, old_bytes + chunk_bytes);
    col.str_bytes.resize(old_bytes + chunk_bytes);
    col.str_offsets.resize(static_cast<size_t>(new_total) + 1u);

    uint32_t bcur = static_cast<uint32_t>(old_bytes);
    uint8_t *dst_b = col.str_bytes.empty() ? nullptr : col.str_bytes.data();
    uint32_t *dst_o = col.str_offsets.data();
    if (all_valid) {
        for (idx_t r = 0; r < cnt; ++r) {
            const string_t &s = strs[vdata.sel->get_index(r)];
            const uint32_t slen = static_cast<uint32_t>(s.GetSize());
            if (slen > 0u) {
                std::memcpy(dst_b + bcur, s.GetData(), slen);
                bcur += slen;
            }
            dst_o[col.row_cursor + static_cast<uint32_t>(r) + 1u] = bcur;
        }
    } else {
        for (idx_t r = 0; r < cnt; ++r) {
            const uint32_t gr = col.row_cursor + static_cast<uint32_t>(r);
            const idx_t sidx = vdata.sel->get_index(r);
            if (!vdata.validity.RowIsValid(sidx)) {
                EnsureColValidBits(col, new_total);
                col.valid_bits[gr >> 6u] &= ~(1ULL << (gr & 63u));
                ++col.null_count;
            } else {
                const uint32_t slen = static_cast<uint32_t>(strs[sidx].GetSize());
                if (slen > 0u) {
                    std::memcpy(dst_b + bcur, strs[sidx].GetData(), slen);
                    bcur += slen;
                }
            }
            dst_o[gr + 1u] = bcur;
        }
    }
    col.row_cursor = new_total;
}

void FinalizeFlattenedColumn(FlattenedColumn &col) {
    if (col.row_cursor == 0u) return;
    if (!col.materialized) {
        if (!col.seen_valid) {
            col.all_null = true;
            col.has_null = true;
        } else {
            col.all_constant = true;
            col.has_null = false;
        }
        return;
    }
    if (col.null_count == col.row_cursor) {
        col.all_null = true;
        col.has_null = true;
        return;
    }
    if (col.has_null) {
        const uint32_t vwords = (col.row_cursor + 63u) / 64u;
        col.valid_bits.resize(vwords);
        const uint32_t tail = col.row_cursor & 63u;
        if (tail != 0u && vwords > 0u) {
            col.valid_bits[vwords - 1u] &= (1ULL << tail) - 1ULL;
        }
    }
}

struct EncodedChunkItem {
    TzdbChunkDesc desc;
    TzdbRgAggStats agg;
    std::vector<uint8_t> bytes;
    EncodedChunkItem() {
        std::memset(&desc, 0, sizeof(desc));
        std::memset(&agg, 0, sizeof(agg));
    }
};

// General depth-1 same-width cross-column fixed residual selector (microsecond sample probe
// with 16-sample early reject and zero-division bitmask precheck).
int SelectFixedRefDeltaTarget(const std::vector<FlattenedColumn> &cols,
                              const std::vector<TzdbColSchema> &schemas, uint32_t c,
                              uint32_t rg_rows, const std::vector<uint8_t> &is_ref_col) {
    if (rg_rows < 256u || c == 0u) return -1;
    const TzdbColSchema &sc = schemas[c];
    const uint32_t eb = sc.type_width;
    if ((eb != 4u && eb != 8u) || IsTzdbFixedFloating(sc.logical_type)) return -1;
    const FlattenedColumn &fc = cols[c];
    if (fc.all_null || fc.all_constant) return -1;

    const bool is_signed = IsTzdbFixedSigned(sc.logical_type);
    const uint8_t *cdata = fc.fixed_bytes.data();
    const bool c_has_null = fc.has_null;
    const uint64_t *c_vbits = c_has_null ? fc.valid_bits.data() : nullptr;

    // 64-row hash-jittered sample to discover the best strictly-earlier non-ref base column of identical width.
    const uint32_t kSamples = 64u;
    const uint32_t stride = rg_rows / kSamples;
    uint32_t s_rows[64];
    uint64_t s_cvals[64];
    uint32_t n_samp = 0u;
    uint64_t c_min_u = std::numeric_limits<uint64_t>::max();
    uint64_t c_max_u = 0ULL;
    int64_t c_min_s = std::numeric_limits<int64_t>::max();
    int64_t c_max_s = std::numeric_limits<int64_t>::min();
    uint32_t c_scale_1e6 = 1u;
    for (uint32_t i = 0u; i < kSamples; ++i) {
        const uint32_t jitter = ((i * 2654435761u) >> 24u) % (stride > 0u ? stride : 1u);
        const uint32_t r = (i * stride + jitter) % rg_rows;
        if (c_has_null && !BitValid(c_vbits, r)) continue;
        const uint64_t cv = LoadFixedU64Cpu(cdata + static_cast<size_t>(r) * eb, eb, is_signed);
        s_rows[n_samp] = r;
        s_cvals[n_samp] = cv;
        if (n_samp > 0u && c_scale_1e6 != 0u) {
            const uint64_t ad = (cv >= s_cvals[0]) ? (cv - s_cvals[0]) : (s_cvals[0] - cv);
            if ((ad & 63ULL) != 0ULL || (ad % 1000000ULL) != 0ULL) c_scale_1e6 = 0u;
        }
        if (is_signed) {
            const int64_t sv = static_cast<int64_t>(cv);
            if (sv < c_min_s) c_min_s = sv;
            if (sv > c_max_s) c_max_s = sv;
        } else {
            if (cv < c_min_u) c_min_u = cv;
            if (cv > c_max_u) c_max_u = cv;
        }
        ++n_samp;
    }
    if (n_samp < 32u) return -1;

    const uint64_t c_range = is_signed ? (static_cast<uint64_t>(c_max_s) - static_cast<uint64_t>(c_min_s))
                                       : (c_max_u - c_min_u);
    const uint64_t c_range_eff = c_scale_1e6 ? (c_range / 1000000ULL) : c_range;
    const uint32_t c_bytes_eff = ActiveBytesForMaxU64(c_range_eff, eb);
    if (c_bytes_eff <= 1u) return -1;

    int best_ref = -1;
    uint32_t best_score = 0u; // higher = better savings
    for (uint32_t ref = 0u; ref < c; ++ref) {
        if (is_ref_col[ref] != 0u) continue;
        const TzdbColSchema &rsc = schemas[ref];
        if (rsc.type_width != eb || IsTzdbFixedFloating(rsc.logical_type)) continue;
        const FlattenedColumn &rfc = cols[ref];
        if (rfc.all_null || rfc.all_constant || rfc.has_null) continue;
        const uint8_t *rdata = rfc.fixed_bytes.data();

        uint32_t eq_cnt = 0u;
        uint32_t const_diff_cnt = 0u;
        int64_t first_d = 0LL;
        int64_t min_d = std::numeric_limits<int64_t>::max();
        int64_t max_d = std::numeric_limits<int64_t>::min();
        uint32_t d_scale_1e6 = 1u;
        bool early_rejected = false;
        for (uint32_t i = 0u; i < n_samp; ++i) {
            const uint32_t r = s_rows[i];
            const uint64_t rv = LoadFixedU64Cpu(rdata + static_cast<size_t>(r) * eb, eb, is_signed);
            uint64_t diff_u = s_cvals[i] - rv;
            int64_t d = (eb == 4u) ? static_cast<int64_t>(static_cast<int32_t>(diff_u & 0xFFFFFFFFULL))
                                   : static_cast<int64_t>(diff_u);
            if (d == 0LL) ++eq_cnt;
            if (i == 0u) {
                first_d = d;
                const_diff_cnt = 1u;
            } else {
                if (d == first_d) ++const_diff_cnt;
                if (d_scale_1e6 != 0u) {
                    const uint64_t ad = (d >= first_d)
                                            ? (static_cast<uint64_t>(d) - static_cast<uint64_t>(first_d))
                                            : (static_cast<uint64_t>(first_d) - static_cast<uint64_t>(d));
                    if ((ad & 63ULL) != 0ULL || (ad % 1000000ULL) != 0ULL) d_scale_1e6 = 0u;
                }
            }
            if (d < min_d) min_d = d;
            if (d > max_d) max_d = d;
            if (i == 15u && n_samp >= 32u) {
                // Fast 16-sample early reject for uncorrelated column pairs (skips 75% of random loads).
                const uint64_t pr = static_cast<uint64_t>(max_d) - static_cast<uint64_t>(min_d);
                const uint32_t pb = ActiveBytesForMaxU64(d_scale_1e6 ? (pr / 1000000ULL) : pr, eb);
                if (const_diff_cnt < 4u && eq_cnt < 2u && pb + 1u >= c_bytes_eff) {
                    early_rejected = true;
                    break;
                }
            }
        }
        if (early_rejected) continue;
        const uint64_t d_range = static_cast<uint64_t>(max_d) - static_cast<uint64_t>(min_d);
        const uint64_t d_range_eff = d_scale_1e6 ? (d_range / 1000000ULL) : d_range;
        const uint32_t d_bytes_eff = ActiveBytesForMaxU64(d_range_eff, eb);

        uint32_t score = 0u;
        if (const_diff_cnt * 100u >= n_samp * 75u) {
            score = 1000u + const_diff_cnt;
        } else if (eq_cnt * 100u >= n_samp * 50u) {
            score = 500u + eq_cnt;
        } else if (d_bytes_eff + 1u < c_bytes_eff) {
            score = 200u + (c_bytes_eff - d_bytes_eff) * 50u;
        }
        if (score > best_score) {
            best_score = score;
            best_ref = static_cast<int>(ref);
        }
    }
    return best_ref;
}

bool EncodeFixedRefDeltaWithTarget(const std::vector<FlattenedColumn> &cols,
                                   const std::vector<TzdbColSchema> &schemas, uint32_t c,
                                   uint32_t ref_idx, uint32_t rg_rows, uint32_t outer_codec_pref,
                                   std::vector<uint8_t> &out_bytes, TzdbChunkDesc &out_desc,
                                   TzdbRgAggStats *out_agg = nullptr) {
    const TzdbColSchema &sc = schemas[c];
    const uint32_t eb = sc.type_width;
    const FlattenedColumn &fc = cols[c];
    const bool is_signed = IsTzdbFixedSigned(sc.logical_type);
    const uint8_t *cdata = fc.fixed_bytes.data();
    const bool c_has_null = fc.has_null;
    const uint64_t *c_vbits = c_has_null ? fc.valid_bits.data() : nullptr;
    const uint8_t *rdata = cols[ref_idx].fixed_bytes.data();

    // Compute exact modular residual array + exact original column ZoneMap (& optional AggStats).
    const bool want_agg = (out_agg != nullptr);
    ThreadLocalZstdCtx &tl = GetThreadLocalZstdCtx();
    RawPodBuf<uint8_t> &res_raw = tl.ref_scratch0;
    if (c_has_null) {
        res_raw.assign_zero(static_cast<size_t>(rg_rows) * eb);
    } else {
        res_raw.resize_uninit(static_cast<size_t>(rg_rows) * eb);
    }
    uint64_t null_count = 0ULL;
    uint64_t bloom = 0ULL;
    bool bloom_sat = false;
    bool has_valid = false;
    int64_t min_i64 = std::numeric_limits<int64_t>::max();
    int64_t max_i64 = std::numeric_limits<int64_t>::min();
    uint64_t min_u64 = std::numeric_limits<uint64_t>::max();
    uint64_t max_u64 = 0ULL;
    uint64_t sum_lo = 0ULL;
    int64_t sum_hi = 0LL;
    uint32_t min_count = 0u;
    uint32_t max_count = 0u;
    uint32_t c_zero_cnt = 0u;
    uint32_t res_zero_cnt = 0u;
    uint32_t res_const_cnt = 0u;
    int64_t res_first_d = 0LL;
    int64_t res_min_d = std::numeric_limits<int64_t>::max();
    int64_t res_max_d = std::numeric_limits<int64_t>::min();
    uint32_t res_d_scale_1e6 = 1u;
    uint32_t c_full_scale_1e6 = 1u;
    uint64_t c_first_val = 0ULL;
    bool res_has_first = false;

    for (uint32_t r = 0u; r < rg_rows; ++r) {
        if (c_has_null && !BitValid(c_vbits, r)) {
            ++null_count;
            continue;
        }
        const uint8_t *cvp = cdata + static_cast<size_t>(r) * eb;
        const uint8_t *rvp = rdata + static_cast<size_t>(r) * eb;
        const uint64_t raw = LoadFixedU64Cpu(cvp, eb, is_signed);
        if (raw == 0ULL) ++c_zero_cnt;
        if (!bloom_sat) {
            const uint64_t nb = tzdb_bloom64_add_hash(bloom, tzdb_mix64(raw));
            if (nb != bloom) {
                bloom = nb;
                if (TzdbPopcount64(bloom) >= 60u) {
                    bloom = ~0ULL;
                    bloom_sat = true;
                }
            }
        }
        if (is_signed) {
            const int64_t sv = static_cast<int64_t>(raw);
            if (want_agg) AddSignedTo128(sum_lo, sum_hi, sv);
            if (!has_valid) {
                min_i64 = max_i64 = sv;
                min_count = max_count = 1u;
                c_first_val = raw;
                has_valid = true;
            } else {
                if (c_full_scale_1e6 != 0u) {
                    const uint64_t ad = (raw >= c_first_val) ? (raw - c_first_val) : (c_first_val - raw);
                    if ((ad & 63ULL) != 0ULL || (ad % 1000000ULL) != 0ULL) c_full_scale_1e6 = 0u;
                }
                if (want_agg) {
                    if (sv < min_i64) { min_i64 = sv; min_count = 1u; }
                    else if (sv == min_i64) { ++min_count; }
                    if (sv > max_i64) { max_i64 = sv; max_count = 1u; }
                    else if (sv == max_i64) { ++max_count; }
                } else {
                    if (sv < min_i64) min_i64 = sv;
                    if (sv > max_i64) max_i64 = sv;
                }
            }
        } else {
            if (want_agg) AddUnsignedTo128(sum_lo, sum_hi, raw);
            if (!has_valid) {
                min_u64 = max_u64 = raw;
                min_count = max_count = 1u;
                c_first_val = raw;
                has_valid = true;
            } else {
                if (c_full_scale_1e6 != 0u) {
                    const uint64_t ad = (raw >= c_first_val) ? (raw - c_first_val) : (c_first_val - raw);
                    if ((ad & 63ULL) != 0ULL || (ad % 1000000ULL) != 0ULL) c_full_scale_1e6 = 0u;
                }
                if (want_agg) {
                    if (raw < min_u64) { min_u64 = raw; min_count = 1u; }
                    else if (raw == min_u64) { ++min_count; }
                    if (raw > max_u64) { max_u64 = raw; max_count = 1u; }
                    else if (raw == max_u64) { ++max_count; }
                } else {
                    if (raw < min_u64) min_u64 = raw;
                    if (raw > max_u64) max_u64 = raw;
                }
            }
        }
        int64_t ds = 0LL;
        if (eb == 4u) {
            uint32_t cv32 = 0u, rv32 = 0u;
            std::memcpy(&cv32, cvp, 4u);
            std::memcpy(&rv32, rvp, 4u);
            const uint32_t diff32 = cv32 - rv32;
            if (diff32 == 0u) ++res_zero_cnt;
            ds = static_cast<int64_t>(static_cast<int32_t>(diff32));
            std::memcpy(res_raw.data() + static_cast<size_t>(r) * 4u, &diff32, 4u);
        } else {
            uint64_t cv64 = 0ULL, rv64 = 0ULL;
            std::memcpy(&cv64, cvp, 8u);
            std::memcpy(&rv64, rvp, 8u);
            const uint64_t diff64 = cv64 - rv64;
            if (diff64 == 0ULL) ++res_zero_cnt;
            ds = static_cast<int64_t>(diff64);
            std::memcpy(res_raw.data() + static_cast<size_t>(r) * 8u, &diff64, 8u);
        }
        if (!res_has_first) {
            res_first_d = ds;
            res_min_d = res_max_d = ds;
            res_const_cnt = 1u;
            res_has_first = true;
        } else {
            if (ds == res_first_d) ++res_const_cnt;
            if (res_d_scale_1e6 != 0u) {
                const uint64_t ad = (ds >= res_first_d)
                                        ? (static_cast<uint64_t>(ds) - static_cast<uint64_t>(res_first_d))
                                        : (static_cast<uint64_t>(res_first_d) - static_cast<uint64_t>(ds));
                if ((ad & 63ULL) != 0ULL || (ad % 1000000ULL) != 0ULL) res_d_scale_1e6 = 0u;
            }
            if (ds < res_min_d) res_min_d = ds;
            if (ds > res_max_d) res_max_d = ds;
        }
    }
    if (!has_valid) return false;

    const uint64_t full_c_range =
        is_signed ? (static_cast<uint64_t>(max_i64) - static_cast<uint64_t>(min_i64))
                  : (max_u64 - min_u64);
    const uint32_t full_c_bytes =
        ActiveBytesForMaxU64(c_full_scale_1e6 ? (full_c_range / 1000000ULL) : full_c_range, eb);
    const uint64_t full_d_range =
        static_cast<uint64_t>(res_max_d) - static_cast<uint64_t>(res_min_d);
    const uint32_t full_d_bytes =
        ActiveBytesForMaxU64(res_d_scale_1e6 ? (full_d_range / 1000000ULL) : full_d_range, eb);
    const bool strong_const_diff =
        (res_const_cnt * 100ULL >= static_cast<uint64_t>(rg_rows) * 75ULL);
    const bool strong_zero_collapse =
        (res_zero_cnt * 100ULL >= static_cast<uint64_t>(rg_rows) * 65ULL) &&
        (res_zero_cnt > c_zero_cnt) &&
        ((res_zero_cnt - c_zero_cnt) * 100ULL >= static_cast<uint64_t>(rg_rows) * 35ULL);
    const bool strong_width_shrink = (full_d_bytes + 1u < full_c_bytes);
    if (!strong_const_diff && !strong_zero_collapse && !strong_width_shrink) {
        return false;
    }

    // Encode residual using standard inner encoders (outer NONE here; single outer pass below).
    TzdbFixedEncodeInput res_in;
    std::memset(&res_in, 0, sizeof(res_in));
    res_in.data = res_raw.data();
    res_in.valid_bits = nullptr;
    res_in.row_start = 0ULL;
    res_in.row_count = rg_rows;
    res_in.elem_bytes = eb;
    res_in.logical_type = (eb == 4u) ? TZDB_TYPE_INT32 : TZDB_TYPE_INT64;
    res_in.is_signed = 1u;
    res_in.is_floating = 0u;
    res_in.has_null = 0u;

    std::vector<uint8_t> res_inner;
    TzdbChunkDesc res_desc;
    EncodeFixedRgFastCpu(res_in, TQEX_TZDB_OUTER_PREF_NONE, res_inner, res_desc, nullptr);
    if (res_desc.inner_codec == TZDB_INNER_RAW_FIXED || res_inner.empty() ||
        (!strong_zero_collapse && !strong_const_diff &&
         static_cast<uint64_t>(res_inner.size()) * 100ULL >=
             static_cast<uint64_t>(rg_rows) * static_cast<uint64_t>(full_c_bytes) * 70ULL)) {
        return false;
    }

    const bool need_vbits = (null_count > 0ULL);
    const uint32_t vbytes = need_vbits ? tzdb_valid_bitmask_bytes(rg_rows) : 0u;
    TzdbInnerFixedRefDeltaHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.num_rows = rg_rows;
    hdr.elem_bytes = eb;
    hdr.ref_col_idx = ref_idx;
    hdr.residual_bytes = static_cast<uint32_t>(res_inner.size());
    hdr.residual_codec = res_desc.inner_codec;
    hdr.residual_val_mode = TZDB_VAL_ALL_VALID;

    const uint32_t data_bytes = static_cast<uint32_t>(sizeof(hdr)) + hdr.residual_bytes;
    const uint32_t total =
        need_vbits ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
    RawPodBuf<uint8_t> &inner = tl.ref_scratch1;
    inner.resize_uninit(total);
    if (need_vbits && tzdb_align_up_u32(data_bytes, 8u) > data_bytes) {
        std::memset(inner.data() + data_bytes, 0, tzdb_align_up_u32(data_bytes, 8u) - data_bytes);
    }
    std::memcpy(inner.data(), &hdr, sizeof(hdr));
    std::memcpy(inner.data() + sizeof(hdr), res_inner.data(), res_inner.size());
    if (need_vbits) {
        std::memcpy(inner.data() + tzdb_align_up_u32(data_bytes, 8u), c_vbits, vbytes);
    }

    std::memset(&out_desc, 0, sizeof(out_desc));
    out_desc.row_start = 0ULL;
    out_desc.row_count = rg_rows;
    out_desc.inner_codec = TZDB_INNER_FIXED_REF_DELTA;
    out_desc.validity_mode = need_vbits ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
    out_desc.extra_u32_0 = ref_idx;
    out_desc.extra_u32_1 = eb;
    out_desc.uncompressed_bytes = total;
    out_desc.zone_map.null_count = null_count;
    out_desc.zone_map.bloom64 = bloom;
    out_desc.zone_map.has_min_max = 1u;
    if (is_signed) {
        out_desc.zone_map.min_i64 = min_i64;
        out_desc.zone_map.max_i64 = max_i64;
    } else {
        out_desc.zone_map.is_unsigned = 1u;
        std::memcpy(&out_desc.zone_map.min_i64, &min_u64, 8u);
        std::memcpy(&out_desc.zone_map.max_i64, &max_u64, 8u);
    }

    if (out_agg) {
        std::memset(out_agg, 0, sizeof(*out_agg));
        out_agg->sum_lo = sum_lo;
        out_agg->sum_hi = sum_hi;
        out_agg->min_count = min_count;
        out_agg->max_count = max_count;
        out_agg->ref_col_idx = ref_idx;
        out_agg->flags =
            TZDB_RG_AGG_FLAG_HAS_SUM | TZDB_RG_AGG_FLAG_HAS_EXT_CNT | TZDB_RG_AGG_FLAG_HAS_REF_COL;
    }

    std::vector<uint32_t> sub_ends;
    sub_ends.push_back(data_bytes);
    if (need_vbits) sub_ends.push_back(total);
    CompressOuterSubstreamsCpu(inner.data(), total, sub_ends, outer_codec_pref, out_bytes,
                               out_desc.outer_codec);
    out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
    return true;
}

bool TryEncodeFixedRefDeltaFastCpu(const std::vector<FlattenedColumn> &cols,
                                   const std::vector<TzdbColSchema> &schemas, uint32_t c,
                                   uint32_t rg_rows, const std::vector<uint8_t> &is_ref_col,
                                   uint32_t outer_codec_pref, std::vector<uint8_t> &out_bytes,
                                   TzdbChunkDesc &out_desc, TzdbRgAggStats *out_agg = nullptr) {
    const int best_ref = SelectFixedRefDeltaTarget(cols, schemas, c, rg_rows, is_ref_col);
    if (best_ref < 0) return false;
    return EncodeFixedRefDeltaWithTarget(cols, schemas, c, static_cast<uint32_t>(best_ref),
                                         rg_rows, outer_codec_pref, out_bytes, out_desc, out_agg);
}

// General depth-1 cross-column VARCHAR equality/empty-mask selector & encoder.
int SelectVarcharRefMaskTarget(const std::vector<FlattenedColumn> &cols,
                               const std::vector<TzdbColSchema> &schemas, uint32_t c,
                               uint32_t rg_rows, const std::vector<uint8_t> &is_ref_col) {
    if (rg_rows < 256u || c == 0u) return -1;
    const FlattenedColumn &fc = cols[c];
    if (fc.all_null || fc.all_constant || fc.str_bytes.size() < 32768u) return -1;

    const bool c_has_null = fc.has_null;
    const uint64_t *c_vbits = c_has_null ? fc.valid_bits.data() : nullptr;
    const uint32_t *c_offs = fc.str_offsets.data();
    const uint8_t *c_bytes = fc.str_bytes.data();

    const uint32_t kSamples = 64u;
    const uint32_t stride = rg_rows / kSamples;
    int best_ref = -1;
    uint64_t best_saved = 0ULL;

    for (uint32_t ref = 0u; ref < c; ++ref) {
        if (is_ref_col[ref] != 0u || schemas[ref].logical_type != TZDB_TYPE_VARCHAR) continue;
        const FlattenedColumn &rfc = cols[ref];
        if (rfc.all_null || rfc.all_constant) continue;
        const bool r_has_null = rfc.has_null;
        const uint64_t *r_vbits = r_has_null ? rfc.valid_bits.data() : nullptr;
        const uint32_t *r_offs = rfc.str_offsets.data();
        const uint8_t *r_bytes = rfc.str_bytes.empty() ? nullptr : rfc.str_bytes.data();

        uint64_t samp_bytes = 0ULL;
        uint64_t eq_ref_bytes = 0ULL;
        uint32_t match_or_empty = 0u;
        bool early_rejected = false;
        for (uint32_t i = 0u; i < kSamples; ++i) {
            const uint32_t r = i * stride;
            if (r >= rg_rows) break;
            const bool vc = !c_has_null || BitValid(c_vbits, r);
            if (!vc) {
                ++match_or_empty;
                continue;
            }
            const uint32_t cl0 = c_offs[r];
            const uint32_t clen = c_offs[r + 1u] - cl0;
            samp_bytes += clen;
            if (clen == 0u) {
                ++match_or_empty;
                continue;
            }
            const bool vr = !r_has_null || BitValid(r_vbits, r);
            if (vr) {
                const uint32_t rl0 = r_offs[r];
                const uint32_t rlen = r_offs[r + 1u] - rl0;
                if (rlen == clen && std::memcmp(c_bytes + cl0, r_bytes + rl0, clen) == 0) {
                    eq_ref_bytes += clen;
                    ++match_or_empty;
                }
            }
            if (i == 31u && eq_ref_bytes == 0ULL && match_or_empty == 0u) {
                // Impossible to reach match_or_empty >= 32 across remaining 32 samples if eq_ref==0
                // and already 0/32 matches; skip remaining half!
                early_rejected = true;
                break;
            }
        }
        if (early_rejected) continue;
        if (samp_bytes > 0ULL && eq_ref_bytes * 100ULL >= samp_bytes * 35ULL &&
            match_or_empty >= 32u && eq_ref_bytes > best_saved) {
            best_saved = eq_ref_bytes;
            best_ref = static_cast<int>(ref);
        }
    }
    return best_ref;
}

bool EncodeVarcharRefMaskWithTarget(const std::vector<FlattenedColumn> &cols, uint32_t c,
                                    uint32_t ref_idx, uint32_t rg_rows, uint32_t outer_codec_pref,
                                    std::vector<uint8_t> &out_bytes, TzdbChunkDesc &out_desc,
                                    TzdbRgAggStats *out_agg = nullptr) {
    const FlattenedColumn &fc = cols[c];
    const bool c_has_null = fc.has_null;
    const uint64_t *c_vbits = c_has_null ? fc.valid_bits.data() : nullptr;
    const uint32_t *c_offs = fc.str_offsets.data();
    const uint8_t *c_bytes = fc.str_bytes.data();

    const FlattenedColumn &rfc = cols[ref_idx];
    const bool r_has_null = rfc.has_null;
    const uint64_t *r_vbits = r_has_null ? rfc.valid_bits.data() : nullptr;
    const uint32_t *r_offs = rfc.str_offsets.data();
    const uint8_t *r_bytes = rfc.str_bytes.empty() ? nullptr : rfc.str_bytes.data();

    const uint32_t sel_bytes = (rg_rows + 3u) / 4u;
    const uint32_t sel_padded = tzdb_align_up_u32(sel_bytes, 8u);
    ThreadLocalZstdCtx &tl = GetThreadLocalZstdCtx();
    RawPodBuf<uint8_t> &sel = tl.ref_scratch0;
    sel.assign_zero(sel_padded);
    std::vector<uint32_t> exc_offs;
    exc_offs.reserve(rg_rows / 4u + 16u);
    exc_offs.push_back(0u);
    RawPodBuf<uint8_t> &exc_bytes = tl.ref_scratch1;
    exc_bytes.clear();
    exc_bytes.reserve(fc.str_bytes.size() / 2u);

    uint64_t null_count = 0ULL;
    uint64_t bloom = 0ULL;
    bool bloom_sat = false;
    uint64_t ascii_or = 0ULL;
    bool has_valid = false;
    uint64_t min_p8 = std::numeric_limits<uint64_t>::max();
    uint64_t max_p8 = 0ULL;
    uint32_t empty_cnt = 0u;

    for (uint32_t r = 0u; r < rg_rows; ++r) {
        const bool vc = !c_has_null || BitValid(c_vbits, r);
        uint8_t code = 0u;
        if (!vc) {
            ++null_count;
            code = 0u;
        } else {
            const uint32_t cl0 = c_offs[r];
            const uint32_t clen = c_offs[r + 1u] - cl0;
            const uint8_t *cp = (clen > 0u) ? (c_bytes + cl0) : nullptr;
            if (clen == 0u && out_agg) ++empty_cnt;
            if (clen > 0u && (ascii_or & 0x8080808080808080ULL) == 0ULL) {
                ascii_or |= AccumAsciiMaskBytes(cp, clen);
            }
            if (!bloom_sat) {
                const uint64_t nb = tzdb_bloom64_add_hash(bloom, tzdb_hash_bytes64(cp, clen));
                if (nb != bloom) {
                    bloom = nb;
                    if (TzdbPopcount64(bloom) >= 60u) {
                        bloom = ~0ULL;
                        bloom_sat = true;
                    }
                }
            }
            const uint64_t p8 = (clen > 0u) ? TzdbStrPrefix8At(cp, clen, 0u) : 0ULL;
            if (!has_valid) {
                min_p8 = max_p8 = p8;
                has_valid = true;
            } else {
                if (p8 < min_p8) min_p8 = p8;
                if (p8 > max_p8) max_p8 = p8;
            }
            const bool vr = !r_has_null || BitValid(r_vbits, r);
            if (vr) {
                const uint32_t rl0 = r_offs[r];
                const uint32_t rlen = r_offs[r + 1u] - rl0;
                if (rlen == clen && (clen == 0u || std::memcmp(cp, r_bytes + rl0, clen) == 0)) {
                    code = 1u;
                }
            }
            if (code == 0u) {
                if (clen == 0u) {
                    code = 2u;
                } else {
                    code = 3u;
                    exc_bytes.append_raw(cp, clen);
                    exc_offs.push_back(static_cast<uint32_t>(exc_bytes.size()));
                }
            }
        }
        sel[r >> 2u] |= static_cast<uint8_t>(code << ((r & 3u) * 2u));
    }

    if (!has_valid || exc_bytes.size() * 100ULL > fc.str_bytes.size() * 68ULL) {
        return false;
    }

    const uint32_t num_exc = static_cast<uint32_t>(exc_offs.size()) - 1u;
    std::vector<uint8_t> exc_inner;
    TzdbChunkDesc exc_desc;
    std::memset(&exc_desc, 0, sizeof(exc_desc));
    exc_desc.inner_codec = TZDB_INNER_VARCHAR_CONSTANT;
    exc_desc.validity_mode = TZDB_VAL_ALL_VALID;
    if (num_exc > 0u) {
        TzdbVarcharEncodeInput ein;
        std::memset(&ein, 0, sizeof(ein));
        ein.offsets = exc_offs.data();
        ein.bytes = exc_bytes.empty() ? nullptr : exc_bytes.data();
        ein.valid_bits = nullptr;
        ein.row_start = 0ULL;
        ein.row_count = num_exc;
        ein.bytes_len = static_cast<uint32_t>(exc_bytes.size());
        ein.has_null = 0u;
        EncodeVarcharRgFastCpu(ein, TQEX_TZDB_OUTER_PREF_NONE, exc_inner, exc_desc, nullptr);
    }

    TzdbInnerVarcharRefMaskHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.num_rows = rg_rows;
    hdr.ref_col_idx = ref_idx;
    hdr.num_exceptions = num_exc;
    hdr.exc_inner_bytes = static_cast<uint32_t>(exc_inner.size());
    hdr.total_raw_bytes = static_cast<uint32_t>(fc.str_bytes.size());
    hdr.exc_inner_codec = exc_desc.inner_codec;
    hdr.exc_val_mode = exc_desc.validity_mode;

    const uint32_t total =
        static_cast<uint32_t>(sizeof(hdr)) + sel_padded + hdr.exc_inner_bytes;
    RawPodBuf<uint8_t> &inner = tl.inner_buf;
    inner.resize_uninit(total);
    std::memcpy(inner.data(), &hdr, sizeof(hdr));
    std::memcpy(inner.data() + sizeof(hdr), sel.data(), sel_padded);
    if (!exc_inner.empty()) {
        std::memcpy(inner.data() + sizeof(hdr) + sel_padded, exc_inner.data(), exc_inner.size());
    }

    std::memset(&out_desc, 0, sizeof(out_desc));
    out_desc.row_start = 0ULL;
    out_desc.row_count = rg_rows;
    out_desc.inner_codec = TZDB_INNER_VARCHAR_REF_MASK;
    out_desc.validity_mode = (null_count > 0ULL) ? TZDB_VAL_BITMASK : TZDB_VAL_ALL_VALID;
    out_desc.extra_u32_0 = rg_rows + 1u;
    out_desc.extra_u32_1 = static_cast<uint32_t>(fc.str_bytes.size());
    out_desc.uncompressed_bytes = total;
    out_desc.zone_map.null_count = null_count;
    out_desc.zone_map.bloom64 = bloom;
    out_desc.zone_map.has_min_max = 1u;
    out_desc.zone_map.min_str8 = min_p8;
    out_desc.zone_map.max_str8 = max_p8;
    if ((ascii_or & 0x8080808080808080ULL) == 0ULL) {
        out_desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_ALL_ASCII;
    }

    if (out_agg) {
        std::memset(out_agg, 0, sizeof(*out_agg));
        out_agg->empty_str_count = empty_cnt;
        out_agg->ref_col_idx = ref_idx;
        out_agg->flags = TZDB_RG_AGG_FLAG_HAS_EXT_CNT | TZDB_RG_AGG_FLAG_HAS_REF_COL;
    }

    std::vector<uint32_t> sub_ends;
    sub_ends.push_back(static_cast<uint32_t>(sizeof(hdr)) + sel_padded);
    if (hdr.exc_inner_bytes > 0u) sub_ends.push_back(total);
    CompressOuterSubstreamsCpu(inner.data(), total, sub_ends, outer_codec_pref, out_bytes,
                               out_desc.outer_codec);
    out_desc.compressed_bytes = static_cast<uint32_t>(out_bytes.size());
    return true;
}

bool TryEncodeVarcharRefMaskFastCpu(const std::vector<FlattenedColumn> &cols,
                                    const std::vector<TzdbColSchema> &schemas, uint32_t c,
                                    uint32_t rg_rows, const std::vector<uint8_t> &is_ref_col,
                                    uint32_t outer_codec_pref, std::vector<uint8_t> &out_bytes,
                                    TzdbChunkDesc &out_desc, TzdbRgAggStats *out_agg = nullptr) {
    const int best_ref = SelectVarcharRefMaskTarget(cols, schemas, c, rg_rows, is_ref_col);
    if (best_ref < 0) return false;
    return EncodeVarcharRefMaskWithTarget(cols, c, static_cast<uint32_t>(best_ref), rg_rows,
                                          outer_codec_pref, out_bytes, out_desc, out_agg);
}

struct ActiveStripeBuffer {
    uint32_t stripe_idx;
    uint64_t row_start;
    uint32_t row_count;
    uint32_t first_rg_idx;
    uint32_t num_rgs;
    uint64_t total_compressed_bytes;
    // col_chunks[col_idx][rg_in_stripe]
    std::vector<std::vector<EncodedChunkItem>> col_chunks;

    ActiveStripeBuffer()
        : stripe_idx(0u),
          row_start(0ULL),
          row_count(0u),
          first_rg_idx(0u),
          num_rgs(0u),
          total_compressed_bytes(0ULL) {}

    void Reset(uint32_t s_idx, uint64_t r_start, uint32_t rg_base, uint32_t num_cols) {
        stripe_idx = s_idx;
        row_start = r_start;
        row_count = 0u;
        first_rg_idx = rg_base;
        num_rgs = 0u;
        total_compressed_bytes = 0ULL;
        col_chunks.clear();
        col_chunks.resize(num_cols);
    }
};

// Flushes one stripe column-contiguously to `fd` using up to 16 parallel pwrite threads.
bool FlushStripeToFile(int fd, ActiveStripeBuffer &stripe, uint64_t &file_cursor,
                       std::vector<TzdbStripeDesc> &all_stripes,
                       std::vector<TzdbChunkDesc> &all_chunks,
                       std::vector<TzdbRgAggStats> &all_agg_stats, bool emit_agg_stats,
                       std::string &err) {
    if (stripe.num_rgs == 0u) {
        return true;
    }
    const uint32_t num_cols = static_cast<uint32_t>(stripe.col_chunks.size());
    const uint64_t stripe_start = tzdb_align_up_u64(file_cursor, TZDB_BLOCK_ALIGN);
    uint64_t cur = stripe_start;

    struct ColWritePlan {
        uint32_t col_idx;
        uint64_t base_offset;
        uint64_t total_bytes;
    };
    std::vector<ColWritePlan> write_plans(num_cols);

    const uint32_t first_chunk_idx = static_cast<uint32_t>(all_chunks.size());
    all_chunks.reserve(all_chunks.size() + static_cast<size_t>(num_cols) * stripe.num_rgs);
    if (emit_agg_stats) {
        all_agg_stats.reserve(all_agg_stats.size() +
                              static_cast<size_t>(num_cols) * stripe.num_rgs);
    }

    for (uint32_t c = 0u; c < num_cols; ++c) {
        cur = tzdb_align_up_u64(cur, TZDB_BLOCK_ALIGN);
        write_plans[c].col_idx = c;
        write_plans[c].base_offset = cur;
        uint64_t col_bytes = 0ULL;
        for (uint32_t r = 0u; r < stripe.num_rgs; ++r) {
            EncodedChunkItem &item = stripe.col_chunks[c][r];
            item.desc.stripe_idx = stripe.stripe_idx;
            item.desc.col_idx = c;
            item.desc.rg_idx = stripe.first_rg_idx + r;
            item.desc.file_offset = cur;
            cur += item.desc.compressed_bytes;
            col_bytes += item.desc.compressed_bytes;
            all_chunks.push_back(item.desc);
            if (emit_agg_stats) {
                all_agg_stats.push_back(item.agg);
            }
        }
        write_plans[c].total_bytes = col_bytes;
    }

    const uint64_t stripe_end = tzdb_align_up_u64(cur, TZDB_BLOCK_ALIGN);

    // Parallel column writes via pwrite (each column writes a disjoint 4 KiB-aligned byte range).
    size_t non_empty_cols = 0u;
    for (uint32_t c = 0u; c < num_cols; ++c) {
        if (write_plans[c].total_bytes > 0ULL) {
            ++non_empty_cols;
        }
    }
    const size_t max_pw = std::min<size_t>(
        4u, std::min<size_t>(kMaxPwriteThreads, GetEffectiveCpuBudget()));
    const size_t n_threads = std::min<size_t>(
        max_pw, std::min<size_t>(static_cast<size_t>(num_cols), non_empty_cols));
    std::atomic<uint32_t> next_col(0u);
    std::atomic<bool> failed(false);
    std::mutex err_mu;
    std::string first_err;

    auto write_worker = [&]() {
        RawPodBuf<uint8_t> &stage = GetThreadLocalZstdCtx().write_stage_buf;
        for (;;) {
            if (failed.load(std::memory_order_acquire)) return;
            const uint32_t c = next_col.fetch_add(1u, std::memory_order_relaxed);
            if (c >= num_cols) return;
            const ColWritePlan &wp = write_plans[c];
            if (wp.total_bytes == 0ULL) continue;

            // Coalesce into <= 8 MiB contiguous pwrite buffers to minimize syscall overhead.
            const uint32_t num_rgs = stripe.num_rgs;
            uint64_t dst_off = wp.base_offset;
            size_t stage_used = 0u;
            static const size_t kStageFlushBytes = 8u * 1024u * 1024u;
            stage.resize_uninit(
                static_cast<size_t>(std::min<uint64_t>(wp.total_bytes, kStageFlushBytes)));

            for (uint32_t r = 0u; r < num_rgs; ++r) {
                const std::vector<uint8_t> &cb = stripe.col_chunks[c][r].bytes;
                if (cb.empty()) continue;
                if (cb.size() >= kStageFlushBytes) {
                    if (stage_used > 0u) {
                        std::string lerr;
                        if (!PwriteAll(fd, stage.data(), stage_used, dst_off, lerr)) {
                            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                                std::lock_guard<std::mutex> lk(err_mu);
                                first_err = lerr;
                            }
                            return;
                        }
                        dst_off += stage_used;
                        stage_used = 0u;
                    }
                    std::string lerr;
                    if (!PwriteAll(fd, cb.data(), cb.size(), dst_off, lerr)) {
                        if (!failed.exchange(true, std::memory_order_acq_rel)) {
                            std::lock_guard<std::mutex> lk(err_mu);
                            first_err = lerr;
                        }
                        return;
                    }
                    dst_off += cb.size();
                } else {
                    if (stage_used + cb.size() > stage.size()) {
                        std::string lerr;
                        if (!PwriteAll(fd, stage.data(), stage_used, dst_off, lerr)) {
                            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                                std::lock_guard<std::mutex> lk(err_mu);
                                first_err = lerr;
                            }
                            return;
                        }
                        dst_off += stage_used;
                        stage_used = 0u;
                        if (cb.size() > stage.size()) {
                            stage.resize(cb.size());
                        }
                    }
                    std::memcpy(stage.data() + stage_used, cb.data(), cb.size());
                    stage_used += cb.size();
                }
            }
            if (stage_used > 0u) {
                std::string lerr;
                if (!PwriteAll(fd, stage.data(), stage_used, dst_off, lerr)) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = lerr;
                    }
                    return;
                }
            }
        }
    };

    if (n_threads > 0u) {
        if (n_threads == 1u) {
            write_worker();
        } else {
            TzdbIoPool().ParallelFor(n_threads, [&](size_t) { write_worker(); });
        }
    }
    if (failed.load(std::memory_order_acquire)) {
        err = first_err;
        return false;
    }

    // Zero-pad alignment gap at end of stripe so O_DIRECT reads never hit sparse tail issues.
    if (stripe_end > cur) {
        const size_t pad = static_cast<size_t>(stripe_end - cur);
        std::vector<uint8_t> zeros(pad, 0u);
        if (!PwriteAll(fd, zeros.data(), pad, cur, err)) {
            return false;
        }
    }

#if defined(__linux__)
    // Start asynchronous NVMe writeback for this finished stripe while next stripe encodes.
    (void)::sync_file_range(fd, static_cast<off64_t>(stripe_start),
                            static_cast<off64_t>(stripe_end - stripe_start),
                            SYNC_FILE_RANGE_WRITE);
#endif

    TzdbStripeDesc sd;
    std::memset(&sd, 0, sizeof(sd));
    sd.row_start = stripe.row_start;
    sd.stripe_file_offset = stripe_start;
    sd.stripe_bytes = stripe_end - stripe_start;
    sd.row_count = stripe.row_count;
    sd.first_chunk_idx = first_chunk_idx;
    sd.num_rgs_in_stripe = stripe.num_rgs;
    all_stripes.push_back(sd);

    file_cursor = stripe_end;
    // Free compressed chunk payload memory immediately after flush.
    stripe.col_chunks.clear();
    stripe.total_compressed_bytes = 0ULL;
    stripe.num_rgs = 0u;
    stripe.row_count = 0u;
    return true;
}

bool SerializeAndWriteFooter(int fd, uint64_t meta_start_offset,
                             const std::vector<TzdbColSchema> &col_schemas,
                             const std::vector<TzdbStripeDesc> &stripes,
                             const std::vector<TzdbChunkDesc> &chunks,
                             const std::vector<TzdbRgAggStats> &agg_stats, uint64_t total_rows,
                             uint32_t outer_codec_pref, uint64_t &out_footer_offset,
                             uint8_t &out_footer_codec, uint64_t &out_footer_comp_bytes,
                             uint64_t &out_footer_uncomp_bytes, std::string &err) {
    const uint32_t num_cols = static_cast<uint32_t>(col_schemas.size());
    const uint32_t num_stripes = static_cast<uint32_t>(stripes.size());
    uint64_t total_rgs_64 = 0ULL;
    for (size_t s = 0u; s < stripes.size(); ++s) {
        total_rgs_64 += stripes[s].num_rgs_in_stripe;
    }
    if (total_rgs_64 > 0xFFFFFFFFULL ||
        static_cast<uint64_t>(num_cols) * total_rgs_64 != static_cast<uint64_t>(chunks.size())) {
        err = "SerializeAndWriteFooter: chunk count does not equal num_cols * total_rgs";
        return false;
    }
    const uint32_t total_rgs = static_cast<uint32_t>(total_rgs_64);
    const bool has_agg = (!chunks.empty() && agg_stats.size() == chunks.size());

    const uint64_t col_chunks_raw_bytes =
        static_cast<uint64_t>(total_rgs) * sizeof(TzdbChunkDesc);
    const uint64_t col_agg_raw_bytes =
        has_agg ? (static_cast<uint64_t>(total_rgs) * sizeof(TzdbRgAggStats)) : 0ULL;
    if (col_chunks_raw_bytes > 0xFFFFFFFFULL || col_agg_raw_bytes > 0xFFFFFFFFULL) {
        err = "SerializeAndWriteFooter: per-column metadata blob exceeds 32-bit size limit";
        return false;
    }

    // Transpose chunk descriptors (and optional RG agg stats) once at write time into
    // column-major RG order so cold readers load only queried columns with zero transpose.
    std::vector<std::vector<TzdbChunkDesc>> col_chunks(num_cols);
    std::vector<std::vector<TzdbRgAggStats>> col_aggs;
    if (has_agg) {
        col_aggs.resize(num_cols);
    }
    for (uint32_t c = 0u; c < num_cols; ++c) {
        col_chunks[c].resize(total_rgs);
        if (has_agg) {
            col_aggs[c].resize(total_rgs);
        }
    }
    std::vector<uint64_t> col_comp_bytes(num_cols, 0ULL);
    std::vector<uint8_t> col_has_ref(num_cols, 0u);
    std::vector<uint32_t> rg_row_counts(total_rgs, 0u);

    uint32_t rg_base = 0u;
    for (size_t s = 0u; s < stripes.size(); ++s) {
        const TzdbStripeDesc &sd = stripes[s];
        const uint64_t expected_end =
            static_cast<uint64_t>(sd.first_chunk_idx) +
            static_cast<uint64_t>(num_cols) * static_cast<uint64_t>(sd.num_rgs_in_stripe);
        if (expected_end > chunks.size()) {
            err = "SerializeAndWriteFooter: stripe chunk index range out of bounds";
            return false;
        }
        for (uint32_t c = 0u; c < num_cols; ++c) {
            for (uint32_t r = 0u; r < sd.num_rgs_in_stripe; ++r) {
                const uint32_t raw_idx = sd.first_chunk_idx + c * sd.num_rgs_in_stripe + r;
                const uint32_t global_rg = rg_base + r;
                const TzdbChunkDesc &cd = chunks[raw_idx];
                col_chunks[c][global_rg] = cd;
                col_comp_bytes[c] += static_cast<uint64_t>(cd.compressed_bytes);
                if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA ||
                    cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK) {
                    col_has_ref[c] = 1u;
                }
                if (c == 0u) {
                    rg_row_counts[global_rg] = cd.row_count;
                }
                if (has_agg) {
                    col_aggs[c][global_rg] = agg_stats[raw_idx];
                }
            }
        }
        rg_base += sd.num_rgs_in_stripe;
    }

    // Compress each column's metadata blob independently with fast LZ4_RAW (or raw NONE when
    // uncompressed output is explicitly requested) so lazy per-column loads decompress in ~25 us
    // with zero Zstd context init and zero GPU library dependency.
    const uint32_t meta_codec_pref =
        (outer_codec_pref == TQEX_TZDB_OUTER_PREF_NONE) ? TQEX_TZDB_OUTER_PREF_NONE
                                                        : TQEX_TZDB_OUTER_PREF_LZ4_RAW;
    std::vector<std::vector<uint8_t>> chunk_blobs(num_cols);
    std::vector<uint8_t> chunk_blob_codecs(num_cols, static_cast<uint8_t>(TQEX_CODEC_NONE));
    std::vector<std::vector<uint8_t>> agg_blobs;
    std::vector<uint8_t> agg_blob_codecs;
    if (has_agg) {
        agg_blobs.resize(num_cols);
        agg_blob_codecs.assign(num_cols, static_cast<uint8_t>(TQEX_CODEC_NONE));
    }

    if (total_rgs > 0u && num_cols > 0u) {
        auto compress_col_meta = [&](size_t c) {
            const uint32_t raw_c_len = static_cast<uint32_t>(col_chunks_raw_bytes);
            const uint8_t *raw_c_ptr = reinterpret_cast<const uint8_t *>(col_chunks[c].data());
            std::vector<uint32_t> sub_ends(1u, raw_c_len);
            CompressOuterSubstreamsCpu(raw_c_ptr, raw_c_len, sub_ends, meta_codec_pref,
                                       chunk_blobs[c], chunk_blob_codecs[c]);
            if (has_agg) {
                const uint32_t raw_a_len = static_cast<uint32_t>(col_agg_raw_bytes);
                const uint8_t *raw_a_ptr = reinterpret_cast<const uint8_t *>(col_aggs[c].data());
                std::vector<uint32_t> agg_ends(1u, raw_a_len);
                CompressOuterSubstreamsCpu(raw_a_ptr, raw_a_len, agg_ends, meta_codec_pref,
                                           agg_blobs[c], agg_blob_codecs[c]);
            }
        };
        if (num_cols >= 8u && total_rgs >= 16u) {
            TzdbDecompPool().ParallelFor(num_cols, compress_col_meta);
        } else {
            for (size_t c = 0u; c < num_cols; ++c) {
                compress_col_meta(c);
            }
        }
    }

    // Write per-column metadata blobs contiguously starting at meta_start_offset, zero-padded to
    // the 4 KiB-aligned Base Footer offset.
    std::vector<TzdbColFooterEntry> col_entries(num_cols);
    uint64_t cur = meta_start_offset;
    for (uint32_t c = 0u; c < num_cols; ++c) {
        TzdbColFooterEntry &ce = col_entries[c];
        std::memset(&ce, 0, sizeof(ce));
        ce.col_compressed_bytes = col_comp_bytes[c];
        ce.num_rgs = total_rgs;
        ce.col_has_ref_chunks = col_has_ref[c];
        ce.chunks_outer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
        ce.agg_outer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);

        if (total_rgs > 0u) {
            cur = tzdb_align_up_u64(cur, 8u);
            if (chunk_blobs[c].size() > 0xFFFFFFFFULL) {
                err = "SerializeAndWriteFooter: compressed column chunk blob exceeds 32-bit size";
                return false;
            }
            ce.chunks_file_offset = cur;
            ce.chunks_compressed_bytes = static_cast<uint32_t>(chunk_blobs[c].size());
            ce.chunks_uncompressed_bytes = static_cast<uint32_t>(col_chunks_raw_bytes);
            ce.chunks_outer_codec = chunk_blob_codecs[c];
            cur += chunk_blobs[c].size();

            if (has_agg) {
                cur = tzdb_align_up_u64(cur, 8u);
                if (agg_blobs[c].size() > 0xFFFFFFFFULL) {
                    err = "SerializeAndWriteFooter: compressed column agg blob exceeds 32-bit size";
                    return false;
                }
                ce.agg_file_offset = cur;
                ce.agg_compressed_bytes = static_cast<uint32_t>(agg_blobs[c].size());
                ce.agg_uncompressed_bytes = static_cast<uint32_t>(col_agg_raw_bytes);
                ce.agg_outer_codec = agg_blob_codecs[c];
                cur += agg_blobs[c].size();
            }
        }
    }

    const uint64_t footer_offset = tzdb_align_up_u64(cur, TZDB_BLOCK_ALIGN);
    if (footer_offset > meta_start_offset) {
        const size_t meta_total_bytes = static_cast<size_t>(footer_offset - meta_start_offset);
        std::vector<uint8_t> meta_buf(meta_total_bytes, 0u);
        for (uint32_t c = 0u; c < num_cols; ++c) {
            const TzdbColFooterEntry &ce = col_entries[c];
            if (ce.chunks_compressed_bytes > 0u) {
                std::memcpy(
                    meta_buf.data() + static_cast<size_t>(ce.chunks_file_offset - meta_start_offset),
                    chunk_blobs[c].data(), ce.chunks_compressed_bytes);
            }
            if (ce.agg_compressed_bytes > 0u) {
                std::memcpy(
                    meta_buf.data() + static_cast<size_t>(ce.agg_file_offset - meta_start_offset),
                    agg_blobs[c].data(), ce.agg_compressed_bytes);
            }
        }
        if (!PwriteAll(fd, meta_buf.data(), meta_buf.size(), meta_start_offset, err)) {
            return false;
        }
    }

    // Build compact column-indexed Base Footer at footer_offset.
    TzdbFooterHeader fh;
    std::memset(&fh, 0, sizeof(fh));
    fh.magic = TZDB_FOOTER_MAGIC;
    fh.version = TZDB_FORMAT_VERSION;
    fh.num_cols = num_cols;
    fh.num_stripes = num_stripes;
    fh.num_chunks = static_cast<uint32_t>(chunks.size());
    fh.flags = TZDB_FOOTER_FLAG_COL_INDEXED | (has_agg ? TZDB_FOOTER_FLAG_RG_AGG_STATS : 0u);
    fh.total_rows = total_rows;

    const size_t cols_bytes = col_schemas.size() * sizeof(TzdbColSchema);
    const size_t stripes_bytes = stripes.size() * sizeof(TzdbStripeDesc);
    const size_t col_entries_bytes = col_entries.size() * sizeof(TzdbColFooterEntry);
    const size_t rg_counts_bytes = rg_row_counts.size() * sizeof(uint32_t);
    const size_t raw_size = sizeof(TzdbFooterHeader) + cols_bytes + stripes_bytes +
                            col_entries_bytes + rg_counts_bytes;

    std::vector<uint8_t> raw_footer(raw_size);
    size_t pos = 0u;
    std::memcpy(raw_footer.data() + pos, &fh, sizeof(fh));
    pos += sizeof(fh);
    if (cols_bytes > 0u) {
        std::memcpy(raw_footer.data() + pos, col_schemas.data(), cols_bytes);
        pos += cols_bytes;
    }
    if (stripes_bytes > 0u) {
        std::memcpy(raw_footer.data() + pos, stripes.data(), stripes_bytes);
        pos += stripes_bytes;
    }
    if (col_entries_bytes > 0u) {
        std::memcpy(raw_footer.data() + pos, col_entries.data(), col_entries_bytes);
        pos += col_entries_bytes;
    }
    if (rg_counts_bytes > 0u) {
        std::memcpy(raw_footer.data() + pos, rg_row_counts.data(), rg_counts_bytes);
        pos += rg_counts_bytes;
    }

    out_footer_offset = footer_offset;
    out_footer_uncomp_bytes = static_cast<uint64_t>(raw_size);
    out_footer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
    out_footer_comp_bytes = static_cast<uint64_t>(raw_size);

    const uint8_t *write_ptr = raw_footer.data();
    size_t write_len = raw_size;
    std::vector<uint8_t> comp_buf;

    // Keep compact Base Footers (<= 64 KiB) uncompressed so cold Open() performs a single small
    // pread with zero decompression and zero secondary allocation; compress larger Base Footers
    // with fast LZ4_RAW.
    if (meta_codec_pref != TQEX_TZDB_OUTER_PREF_NONE && raw_size > 65536u &&
        raw_size <= 0xFFFFFFFFu) {
        uint8_t codec_used = static_cast<uint8_t>(TQEX_CODEC_NONE);
        std::vector<uint32_t> sub_ends(1u, static_cast<uint32_t>(raw_size));
        CompressOuterSubstreamsCpu(raw_footer.data(), static_cast<uint32_t>(raw_size), sub_ends,
                                   meta_codec_pref, comp_buf, codec_used);
        if (codec_used != TQEX_CODEC_NONE && !comp_buf.empty() && comp_buf.size() < raw_size) {
            out_footer_codec = codec_used;
            out_footer_comp_bytes = static_cast<uint64_t>(comp_buf.size());
            write_ptr = comp_buf.data();
            write_len = comp_buf.size();
        }
    }

    return PwriteAll(fd, write_ptr, write_len, footer_offset, err);
}

void PopulateSuperblock(TzdbSuperblock &sb, uint32_t num_cols, uint32_t num_stripes,
                        uint64_t total_rows, uint64_t footer_offset, uint64_t footer_comp_bytes,
                        uint64_t footer_uncomp_bytes, uint32_t footer_outer_codec,
                        uint32_t num_chunks) {
    std::memset(&sb, 0, sizeof(sb));
    std::memcpy(sb.magic, TZDB_MAGIC_STR, TZDB_MAGIC_BYTES);
    sb.version = TZDB_FORMAT_VERSION;
    sb.flags = 0u;
    sb.num_cols = num_cols;
    sb.num_stripes = num_stripes;
    sb.total_rows = total_rows;
    sb.footer_offset = footer_offset;
    sb.footer_compressed_bytes = footer_comp_bytes;
    sb.footer_uncompressed_bytes = footer_uncomp_bytes;
    sb.footer_outer_codec = footer_outer_codec;
    sb.num_chunks = num_chunks;
    sb.superblock_crc64 = tzdb_crc64(&sb, 64u);
}

} // namespace

// ============================================================================
// Public Type, Codec & Formatting Helpers
// ============================================================================

bool LogicalTypeToTzdbSchema(const std::string &col_name, const LogicalType &lt,
                             TzdbColSchema &out, std::string &err) {
    std::memset(&out, 0, sizeof(out));
    if (col_name.size() >= TZDB_COL_NAME_MAX) {
        err = "tzdb column name exceeds 127 bytes: " + col_name;
        return false;
    }
    std::memcpy(out.name, col_name.data(), col_name.size());
    out.name[col_name.size()] = '\0';
    out.nullable = 1u;

    switch (lt.id()) {
    case LogicalTypeId::BOOLEAN:
        out.logical_type = TZDB_TYPE_BOOL;
        out.type_width = 1u;
        return true;
    case LogicalTypeId::TINYINT:
        out.logical_type = TZDB_TYPE_INT8;
        out.type_width = 1u;
        return true;
    case LogicalTypeId::SMALLINT:
        out.logical_type = TZDB_TYPE_INT16;
        out.type_width = 2u;
        return true;
    case LogicalTypeId::INTEGER:
        out.logical_type = TZDB_TYPE_INT32;
        out.type_width = 4u;
        return true;
    case LogicalTypeId::BIGINT:
        out.logical_type = TZDB_TYPE_INT64;
        out.type_width = 8u;
        return true;
    case LogicalTypeId::UTINYINT:
        out.logical_type = TZDB_TYPE_UINT8;
        out.type_width = 1u;
        return true;
    case LogicalTypeId::USMALLINT:
        out.logical_type = TZDB_TYPE_UINT16;
        out.type_width = 2u;
        return true;
    case LogicalTypeId::UINTEGER:
        out.logical_type = TZDB_TYPE_UINT32;
        out.type_width = 4u;
        return true;
    case LogicalTypeId::UBIGINT:
        out.logical_type = TZDB_TYPE_UINT64;
        out.type_width = 8u;
        return true;
    case LogicalTypeId::FLOAT:
        out.logical_type = TZDB_TYPE_FLOAT;
        out.type_width = 4u;
        return true;
    case LogicalTypeId::DOUBLE:
        out.logical_type = TZDB_TYPE_DOUBLE;
        out.type_width = 8u;
        return true;
    case LogicalTypeId::DATE:
        out.logical_type = TZDB_TYPE_DATE;
        out.type_width = 4u;
        return true;
    case LogicalTypeId::TIMESTAMP:
        out.logical_type = TZDB_TYPE_TIMESTAMP;
        out.type_width = 8u;
        return true;
    case LogicalTypeId::TIMESTAMP_SEC:
        out.logical_type = TZDB_TYPE_TIMESTAMP_S;
        out.type_width = 8u;
        return true;
    case LogicalTypeId::TIMESTAMP_MS:
        out.logical_type = TZDB_TYPE_TIMESTAMP_MS;
        out.type_width = 8u;
        return true;
    case LogicalTypeId::TIMESTAMP_NS:
        out.logical_type = TZDB_TYPE_TIMESTAMP_NS;
        out.type_width = 8u;
        return true;
    case LogicalTypeId::VARCHAR:
        out.logical_type = TZDB_TYPE_VARCHAR;
        out.type_width = 0u;
        return true;
    case LogicalTypeId::HUGEINT:
        out.logical_type = TZDB_TYPE_HUGEINT;
        out.type_width = 16u;
        return true;
    case LogicalTypeId::DECIMAL: {
        const uint8_t width = DecimalType::GetWidth(lt);
        const uint8_t scale = DecimalType::GetScale(lt);
        out.type_precision = width;
        out.type_scale = scale;
        switch (lt.InternalType()) {
        case PhysicalType::INT16:
            out.logical_type = TZDB_TYPE_DECIMAL_16;
            out.type_width = 2u;
            return true;
        case PhysicalType::INT32:
            out.logical_type = TZDB_TYPE_DECIMAL_32;
            out.type_width = 4u;
            return true;
        case PhysicalType::INT64:
            out.logical_type = TZDB_TYPE_DECIMAL_64;
            out.type_width = 8u;
            return true;
        case PhysicalType::INT128:
            out.logical_type = TZDB_TYPE_HUGEINT;
            out.type_width = 16u;
            return true;
        default:
            break;
        }
        break;
    }
    default:
        break;
    }
    err = "unsupported DuckDB logical type for .tzdb column '" + col_name + "': " + lt.ToString();
    return false;
}

LogicalType TzdbSchemaToLogicalType(const TzdbColSchema &schema) {
    switch (static_cast<TzdbLogicalType>(schema.logical_type)) {
    case TZDB_TYPE_BOOL:
        return LogicalType::BOOLEAN;
    case TZDB_TYPE_INT8:
        return LogicalType::TINYINT;
    case TZDB_TYPE_INT16:
        return LogicalType::SMALLINT;
    case TZDB_TYPE_INT32:
        return LogicalType::INTEGER;
    case TZDB_TYPE_INT64:
        return LogicalType::BIGINT;
    case TZDB_TYPE_UINT8:
        return LogicalType::UTINYINT;
    case TZDB_TYPE_UINT16:
        return LogicalType::USMALLINT;
    case TZDB_TYPE_UINT32:
        return LogicalType::UINTEGER;
    case TZDB_TYPE_UINT64:
        return LogicalType::UBIGINT;
    case TZDB_TYPE_FLOAT:
        return LogicalType::FLOAT;
    case TZDB_TYPE_DOUBLE:
        return LogicalType::DOUBLE;
    case TZDB_TYPE_DATE:
        return LogicalType::DATE;
    case TZDB_TYPE_TIMESTAMP:
        return LogicalType::TIMESTAMP;
    case TZDB_TYPE_TIMESTAMP_S:
        return LogicalType::TIMESTAMP_S;
    case TZDB_TYPE_TIMESTAMP_MS:
        return LogicalType::TIMESTAMP_MS;
    case TZDB_TYPE_TIMESTAMP_NS:
        return LogicalType::TIMESTAMP_NS;
    case TZDB_TYPE_VARCHAR:
        return LogicalType::VARCHAR;
    case TZDB_TYPE_HUGEINT:
        if (schema.type_precision > 0u) {
            return LogicalType::DECIMAL(schema.type_precision, schema.type_scale);
        }
        return LogicalType::HUGEINT;
    case TZDB_TYPE_DECIMAL_16:
    case TZDB_TYPE_DECIMAL_32:
    case TZDB_TYPE_DECIMAL_64:
        return LogicalType::DECIMAL(schema.type_precision, schema.type_scale);
    default:
        return LogicalType::INVALID;
    }
}

const char *TzdbLogicalTypeName(uint8_t logical_type) {
    switch (static_cast<TzdbLogicalType>(logical_type)) {
    case TZDB_TYPE_BOOL: return "BOOLEAN";
    case TZDB_TYPE_INT8: return "TINYINT";
    case TZDB_TYPE_INT16: return "SMALLINT";
    case TZDB_TYPE_INT32: return "INTEGER";
    case TZDB_TYPE_INT64: return "BIGINT";
    case TZDB_TYPE_UINT8: return "UTINYINT";
    case TZDB_TYPE_UINT16: return "USMALLINT";
    case TZDB_TYPE_UINT32: return "UINTEGER";
    case TZDB_TYPE_UINT64: return "UBIGINT";
    case TZDB_TYPE_FLOAT: return "FLOAT";
    case TZDB_TYPE_DOUBLE: return "DOUBLE";
    case TZDB_TYPE_DATE: return "DATE";
    case TZDB_TYPE_TIMESTAMP: return "TIMESTAMP";
    case TZDB_TYPE_TIMESTAMP_S: return "TIMESTAMP_S";
    case TZDB_TYPE_TIMESTAMP_MS: return "TIMESTAMP_MS";
    case TZDB_TYPE_TIMESTAMP_NS: return "TIMESTAMP_NS";
    case TZDB_TYPE_VARCHAR: return "VARCHAR";
    case TZDB_TYPE_HUGEINT: return "HUGEINT";
    case TZDB_TYPE_DECIMAL_16: return "DECIMAL";
    case TZDB_TYPE_DECIMAL_32: return "DECIMAL";
    case TZDB_TYPE_DECIMAL_64: return "DECIMAL";
    default: return "UNKNOWN";
    }
}

std::string TzdbSchemaLogicalTypeString(const TzdbColSchema &schema) {
    if (schema.logical_type == TZDB_TYPE_DECIMAL_16 ||
        schema.logical_type == TZDB_TYPE_DECIMAL_32 ||
        schema.logical_type == TZDB_TYPE_DECIMAL_64 ||
        (schema.logical_type == TZDB_TYPE_HUGEINT && schema.type_precision > 0u)) {
        std::ostringstream oss;
        oss << "DECIMAL(" << static_cast<unsigned>(schema.type_precision) << ","
            << static_cast<unsigned>(schema.type_scale) << ")";
        return oss.str();
    }
    return std::string(TzdbLogicalTypeName(schema.logical_type));
}

const char *TzdbInnerCodecName(uint8_t inner_codec) {
    switch (static_cast<TzdbInnerCodec>(inner_codec)) {
    case TZDB_INNER_CONSTANT: return "CONSTANT";
    case TZDB_INNER_RLE: return "RLE";
    case TZDB_INNER_FOR_BP: return "FOR_BP";
    case TZDB_INNER_DELTA_FOR_BP: return "DELTA_FOR_BP";
    case TZDB_INNER_DICT_BP: return "DICT_BP";
    case TZDB_INNER_BYTE_SPLIT: return "BYTE_SPLIT";
    case TZDB_INNER_DICT_BYTE_SPLIT: return "DICT_BYTE_SPLIT";
    case TZDB_INNER_FIXED_REF_DELTA: return "FIXED_REF_DELTA";
    case TZDB_INNER_RAW_FIXED: return "RAW_FIXED";
    case TZDB_INNER_VARCHAR_CONSTANT: return "VARCHAR_CONSTANT";
    case TZDB_INNER_VARCHAR_SORTED_FC_DICT: return "VARCHAR_SORTED_FC_DICT";
    case TZDB_INNER_VARCHAR_DICT_SUBSTREAM: return "VARCHAR_DICT_SUBSTREAM";
    case TZDB_INNER_VARCHAR_REF_MASK: return "VARCHAR_REF_MASK";
    case TZDB_INNER_VARCHAR_RAW: return "VARCHAR_RAW";
    default: return "UNKNOWN";
    }
}

const char *TzdbOuterCodecName(uint8_t outer_codec) {
    switch (static_cast<TqexBlockCodecKind>(outer_codec)) {
    case TQEX_CODEC_NONE: return "NONE";
    case TQEX_CODEC_SNAPPY: return "SNAPPY";
    case TQEX_CODEC_LZ4_RAW: return "LZ4_RAW";
    case TQEX_CODEC_ZSTD: return "ZSTD";
    case TQEX_CODEC_GZIP: return "GZIP";
    case TQEX_CODEC_RANS_32: return "RANS_32";
    case TQEX_CODEC_LZ4_RANS: return "LZ4_RANS";
    default: return "UNKNOWN";
    }
}

bool ParseTzdbOuterCodecPref(const std::string &spec, uint32_t &out_pref, std::string &err) {
    const std::string low = ToLowerAscii(TrimAscii(spec));
    if (low.empty() || low == "auto") {
        out_pref = TQEX_TZDB_OUTER_PREF_AUTO;
        return true;
    }
    if (low == "lz4_rans") {
        out_pref = TQEX_TZDB_OUTER_PREF_LZ4_RANS;
        return true;
    }
    if (low == "lz4" || low == "lz4_raw") {
        out_pref = TQEX_TZDB_OUTER_PREF_LZ4_RAW;
        return true;
    }
    if (low == "rans" || low == "rans_32") {
        out_pref = TQEX_TZDB_OUTER_PREF_RANS_32;
        return true;
    }
    if (low == "zstd") {
        out_pref = TQEX_TZDB_OUTER_PREF_ZSTD;
        return true;
    }
    if (low == "none") {
        out_pref = TQEX_TZDB_OUTER_PREF_NONE;
        return true;
    }
    err = "invalid outer_codec '" + spec + "'; expected auto, zstd, lz4_rans, lz4, rans, or none";
    return false;
}

const char *TzdbOuterCodecPrefName(uint32_t outer_codec_pref) {
    switch (outer_codec_pref) {
    case TQEX_TZDB_OUTER_PREF_AUTO:
        return "auto";
    case TQEX_TZDB_OUTER_PREF_LZ4_RANS:
        return "lz4_rans";
    case TQEX_TZDB_OUTER_PREF_LZ4_RAW:
        return "lz4";
    case TQEX_TZDB_OUTER_PREF_RANS_32:
        return "rans";
    case TQEX_TZDB_OUTER_PREF_ZSTD:
        return "zstd";
    case TQEX_TZDB_OUTER_PREF_NONE:
        return "none";
    default:
        return "auto";
    }
}

bool IsTzdbFixedSigned(uint8_t logical_type) {
    switch (static_cast<TzdbLogicalType>(logical_type)) {
    case TZDB_TYPE_INT8:
    case TZDB_TYPE_INT16:
    case TZDB_TYPE_INT32:
    case TZDB_TYPE_INT64:
    case TZDB_TYPE_DATE:
    case TZDB_TYPE_TIMESTAMP:
    case TZDB_TYPE_TIMESTAMP_S:
    case TZDB_TYPE_TIMESTAMP_MS:
    case TZDB_TYPE_TIMESTAMP_NS:
    case TZDB_TYPE_HUGEINT:
    case TZDB_TYPE_DECIMAL_16:
    case TZDB_TYPE_DECIMAL_32:
    case TZDB_TYPE_DECIMAL_64:
        return true;
    default:
        return false;
    }
}

bool IsTzdbFixedFloating(uint8_t logical_type) {
    return logical_type == TZDB_TYPE_FLOAT || logical_type == TZDB_TYPE_DOUBLE;
}

// ============================================================================
// CPU Chunk Decode & Vector Write Helpers
// ============================================================================

bool DecompressTzdbOuterCpu(uint8_t outer_codec, const uint8_t *src, uint32_t src_bytes,
                            uint8_t *dst, uint32_t expected_uncompressed_bytes, std::string &err,
                            bool allow_parallel_blocks) {
    if (expected_uncompressed_bytes == 0u) {
        if (src_bytes != 0u) {
            err = "tzdb outer blob expected 0 bytes but received non-empty payload";
            return false;
        }
        return true;
    }
    if (!src || !dst) {
        err = "tzdb outer decompress received null buffer";
        return false;
    }
    if (outer_codec == TQEX_CODEC_NONE) {
        if (src_bytes != expected_uncompressed_bytes) {
            err = "tzdb raw outer payload size mismatch";
            return false;
        }
        std::memcpy(dst, src, src_bytes);
        return true;
    }

    if (outer_codec != TQEX_CODEC_ZSTD && outer_codec != TQEX_CODEC_LZ4_RAW) {
        const TqexTzdbCodecAPI *api = NativeAggregateBackend::IsFastScanReadyNow()
                                          ? NativeAggregateBackend::TzdbCodecAPI()
                                          : nullptr;
        if (api && api->cpu_decompress_outer) {
            const int32_t rc = api->cpu_decompress_outer(outer_codec, src, src_bytes, dst,
                                                         expected_uncompressed_bytes);
            if (rc != TQEX_CODEC_OK) {
                err = "tqex_cpu_tzdb_decompress_outer_v1 failed with status " + std::to_string(rc);
                return false;
            }
            return true;
        }
    }

    // Self-contained fallback when shared library is absent.
    if (src_bytes < sizeof(TzdbOuterFrameHeader)) {
        err = "tzdb outer frame truncated";
        return false;
    }
    TzdbOuterFrameHeader fhdr;
    std::memcpy(&fhdr, src, sizeof(fhdr));
    if (fhdr.magic != TZDB_OUTER_FRAME_MAGIC || fhdr.num_blocks == 0u ||
        fhdr.uncompressed_bytes != expected_uncompressed_bytes) {
        err = "tzdb outer frame header invalid";
        return false;
    }
    const uint64_t hdr_total =
        sizeof(TzdbOuterFrameHeader) +
        static_cast<uint64_t>(fhdr.num_blocks) * sizeof(TzdbOuterBlockDesc);
    if (hdr_total > src_bytes) {
        err = "tzdb outer frame block table truncated";
        return false;
    }
    const uint8_t *pay_base = src + hdr_total;
    const uint64_t pay_avail = static_cast<uint64_t>(src_bytes) - hdr_total;
    if (allow_parallel_blocks && fhdr.num_blocks >= 4u) {
        struct BlkJob {
            const uint8_t *s;
            uint32_t slen;
            uint8_t *d;
            uint32_t dlen;
            uint8_t codec;
        };
        std::vector<BlkJob> jobs(fhdr.num_blocks);
        uint32_t dst_pos = 0u;
        for (uint32_t b = 0u; b < fhdr.num_blocks; ++b) {
            TzdbOuterBlockDesc bd;
            std::memcpy(&bd, src + sizeof(fhdr) + static_cast<size_t>(b) * sizeof(bd), sizeof(bd));
            if (static_cast<uint64_t>(bd.payload_offset) > pay_avail ||
                static_cast<uint64_t>(bd.compressed_bytes) > pay_avail - bd.payload_offset ||
                bd.uncompressed_bytes > expected_uncompressed_bytes - dst_pos) {
                err = "tzdb outer micro-block out of bounds";
                return false;
            }
            jobs[b] = BlkJob{pay_base + bd.payload_offset, bd.compressed_bytes, dst + dst_pos,
                             bd.uncompressed_bytes, bd.codec};
            dst_pos += bd.uncompressed_bytes;
        }
        if (dst_pos != expected_uncompressed_bytes) {
            err = "tzdb outer decompress byte count mismatch";
            return false;
        }
        std::atomic<int32_t> first_rc(TQEX_CODEC_OK);
        TzdbDecompPool().ParallelFor(jobs.size(), [&](size_t b) {
            if (first_rc.load(std::memory_order_acquire) != TQEX_CODEC_OK) return;
            const int32_t rc = FallbackCpuBlockDecompress(static_cast<int32_t>(jobs[b].codec),
                                                          jobs[b].s, jobs[b].slen, jobs[b].d,
                                                          jobs[b].dlen);
            if (rc != TQEX_CODEC_OK) {
                int32_t exp = TQEX_CODEC_OK;
                (void)first_rc.compare_exchange_strong(exp, rc, std::memory_order_acq_rel);
            }
        });
        const int32_t rc = first_rc.load(std::memory_order_acquire);
        if (rc != TQEX_CODEC_OK) {
            err = "tzdb parallel CPU outer decompress failed with status " + std::to_string(rc);
            return false;
        }
        return true;
    }

    uint32_t dst_pos = 0u;
    for (uint32_t b = 0u; b < fhdr.num_blocks; ++b) {
        TzdbOuterBlockDesc bd;
        std::memcpy(&bd, src + sizeof(fhdr) + static_cast<size_t>(b) * sizeof(bd), sizeof(bd));
        if (static_cast<uint64_t>(bd.payload_offset) > pay_avail ||
            static_cast<uint64_t>(bd.compressed_bytes) > pay_avail - bd.payload_offset ||
            bd.uncompressed_bytes > expected_uncompressed_bytes - dst_pos) {
            err = "tzdb outer micro-block out of bounds";
            return false;
        }
        const int32_t rc = FallbackCpuBlockDecompress(
            static_cast<int32_t>(bd.codec), pay_base + bd.payload_offset, bd.compressed_bytes,
            dst + dst_pos, bd.uncompressed_bytes);
        if (rc != TQEX_CODEC_OK) {
            err = "tzdb fallback CPU outer decompress failed with status " + std::to_string(rc);
            return false;
        }
        dst_pos += bd.uncompressed_bytes;
    }
    if (dst_pos != expected_uncompressed_bytes) {
        err = "tzdb outer decompress byte count mismatch";
        return false;
    }
    return true;
}

bool DecodeTzdbFixedChunkCpu(const TzdbChunkDesc &chunk, const TzdbColSchema &schema,
                             const uint8_t *src_bytes, void *dst_values, uint64_t *dst_valid_bits,
                             std::string &err, bool allow_parallel_blocks,
                             std::vector<uint8_t> *scratch_inner) {
    TzdbFixedDecodeChunkDesc d;
    std::memset(&d, 0, sizeof(d));
    d.src_offset = 0ULL;
    d.dst_row_offset = 0ULL;
    d.row_count = chunk.row_count;
    d.compressed_bytes = chunk.compressed_bytes;
    d.uncompressed_bytes = chunk.uncompressed_bytes;
    d.elem_bytes = schema.type_width;
    d.inner_codec = chunk.inner_codec;
    d.outer_codec = chunk.outer_codec;
    d.validity_mode = chunk.validity_mode;

    std::vector<uint8_t> local_inner;
    std::vector<uint8_t> &zstd_inner = scratch_inner ? *scratch_inner : local_inner;
    const uint8_t *eff_src = src_bytes;
    if (d.outer_codec == TQEX_CODEC_ZSTD && d.validity_mode != TZDB_VAL_ALL_NULL &&
        d.uncompressed_bytes > 0u) {
        if (zstd_inner.size() < d.uncompressed_bytes) {
            zstd_inner.resize(d.uncompressed_bytes);
        }
        if (!DecompressTzdbOuterCpu(d.outer_codec, src_bytes, d.compressed_bytes,
                                    zstd_inner.data(), d.uncompressed_bytes, err,
                                    allow_parallel_blocks)) {
            return false;
        }
        d.outer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
        d.compressed_bytes = d.uncompressed_bytes;
        eff_src = zstd_inner.data();
    }

    const TqexTzdbCodecAPI *api = NativeAggregateBackend::IsFastScanReadyNow()
                                      ? NativeAggregateBackend::TzdbCodecAPI()
                                      : nullptr;
    int32_t rc = TQEX_CODEC_OK;
    if (api && api->cpu_decode_fixed_chunk) {
        rc = api->cpu_decode_fixed_chunk(&d, eff_src, dst_values, dst_valid_bits);
    } else {
        rc = FallbackCpuDecodeFixedChunk(&d, eff_src, dst_values, dst_valid_bits,
                                         allow_parallel_blocks);
    }
    if (rc != TQEX_CODEC_OK) {
        err = "tzdb CPU fixed chunk decode failed with status " + std::to_string(rc);
        return false;
    }
    return true;
}

bool DecodeTzdbVarcharChunkCpu(const TzdbChunkDesc &chunk, const uint8_t *src_bytes,
                               std::vector<uint32_t> &dst_offsets,
                               std::vector<uint8_t> &dst_bytes,
                               std::vector<uint64_t> &dst_valid_bits, std::string &err,
                               bool allow_parallel_blocks, size_t *out_total_bytes,
                               std::vector<uint8_t> *scratch_inner) {
    TzdbVarcharDecodeChunkDesc d;
    std::memset(&d, 0, sizeof(d));
    d.src_offset = 0ULL;
    d.row_start = chunk.row_start;
    d.row_count = chunk.row_count;
    d.compressed_bytes = chunk.compressed_bytes;
    d.uncompressed_bytes = chunk.uncompressed_bytes;
    d.dict_entries = chunk.extra_u32_0;
    d.total_dict_bytes = chunk.extra_u32_1;
    d.inner_codec = chunk.inner_codec;
    d.outer_codec = chunk.outer_codec;
    d.validity_mode = chunk.validity_mode;

    dst_offsets.resize(static_cast<size_t>(chunk.row_count) + 1u, 0u);
    const uint32_t vwords = (chunk.row_count + 63u) / 64u;
    dst_valid_bits.resize(vwords, 0ULL);

    // Heuristic initial capacity to avoid a second pass for most chunks.
    size_t init_cap = std::max<size_t>(chunk.uncompressed_bytes, chunk.extra_u32_1);
    if (init_cap < 4096u) init_cap = 4096u;
    if (dst_bytes.size() < init_cap) {
        dst_bytes.resize(init_cap);
    }

    std::vector<uint8_t> local_inner;
    std::vector<uint8_t> &zstd_inner = scratch_inner ? *scratch_inner : local_inner;
    const uint8_t *eff_src = src_bytes;
    if (d.outer_codec == TQEX_CODEC_ZSTD && d.validity_mode != TZDB_VAL_ALL_NULL &&
        d.uncompressed_bytes > 0u) {
        if (zstd_inner.size() < d.uncompressed_bytes) {
            zstd_inner.resize(d.uncompressed_bytes);
        }
        if (!DecompressTzdbOuterCpu(d.outer_codec, src_bytes, d.compressed_bytes,
                                    zstd_inner.data(), d.uncompressed_bytes, err,
                                    allow_parallel_blocks)) {
            return false;
        }
        d.outer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
        d.compressed_bytes = d.uncompressed_bytes;
        eff_src = zstd_inner.data();
    }

    const TqexTzdbCodecAPI *api = NativeAggregateBackend::IsFastScanReadyNow()
                                      ? NativeAggregateBackend::TzdbCodecAPI()
                                      : nullptr;
    auto call_decode = [&](size_t &total_out) -> int32_t {
        if (api && api->cpu_decode_varchar_chunk) {
            return api->cpu_decode_varchar_chunk(
                &d, eff_src, dst_offsets.data(), dst_bytes.empty() ? nullptr : dst_bytes.data(),
                dst_bytes.size(), dst_valid_bits.empty() ? nullptr : dst_valid_bits.data(),
                &total_out);
        }
        return FallbackCpuDecodeVarcharChunk(
            &d, eff_src, dst_offsets.data(), dst_bytes.empty() ? nullptr : dst_bytes.data(),
            dst_bytes.size(), dst_valid_bits.empty() ? nullptr : dst_valid_bits.data(), &total_out,
            allow_parallel_blocks);
    };

    size_t total_bytes = 0u;
    int32_t rc = call_decode(total_bytes);
    if (rc == TQEX_CODEC_ERR_OUTPUT_OVERFLOW && total_bytes > dst_bytes.size()) {
        size_t grow = total_bytes;
        if (out_total_bytes != nullptr) {
            const size_t headroom = total_bytes >> 2u;
            if (grow <= std::numeric_limits<size_t>::max() - headroom) {
                grow += headroom;
            }
        }
        dst_bytes.resize(grow);
        rc = call_decode(total_bytes);
    }
    if (rc != TQEX_CODEC_OK) {
        err = "tzdb CPU varchar chunk decode failed with status " + std::to_string(rc);
        return false;
    }
    if (out_total_bytes != nullptr) {
        // Preserve high-water buffer size across RGs to prevent shrink/double-decode thrashing.
        *out_total_bytes = total_bytes;
    } else {
        dst_bytes.resize(total_bytes);
    }
    return true;
}

bool DecodeTzdbVarcharDictChunkCpu(const TzdbChunkDesc &chunk, const uint8_t *src_bytes,
                                   TzdbVarcharDictRgDecoded &out_dict, bool &out_used_dict,
                                   std::string &err, bool allow_parallel_blocks,
                                   std::vector<uint8_t> *scratch_inner) {
    static_assert(sizeof(sel_t) == sizeof(uint32_t), "DuckDB sel_t must be 32-bit");
    out_used_dict = false;
    if ((chunk.inner_codec != TZDB_INNER_VARCHAR_DICT_SUBSTREAM &&
         chunk.inner_codec != TZDB_INNER_VARCHAR_SORTED_FC_DICT) ||
        chunk.row_count == 0u || chunk.validity_mode == TZDB_VAL_ALL_NULL) {
        return true;
    }

    std::vector<uint8_t> local_inner;
    const uint8_t *in = nullptr;
    const uint32_t in_len = chunk.uncompressed_bytes;
    if (chunk.outer_codec == TQEX_CODEC_NONE) {
        if (chunk.compressed_bytes != in_len) {
            err = "tzdb raw varchar dict payload size mismatch";
            return false;
        }
        if (in_len > 0u && !src_bytes) {
            err = "tzdb raw varchar dict missing source buffer";
            return false;
        }
        in = src_bytes;
    } else {
        std::vector<uint8_t> &buf = scratch_inner ? *scratch_inner : local_inner;
        if (buf.size() < in_len) {
            buf.resize(in_len);
        }
        if (!DecompressTzdbOuterCpu(chunk.outer_codec, src_bytes, chunk.compressed_bytes,
                                    buf.data(), in_len, err, allow_parallel_blocks)) {
            return false;
        }
        in = buf.data();
    }

    const uint32_t nrows = chunk.row_count;

    if (chunk.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
        if (in_len < sizeof(TzdbInnerVarcharDictSubstreamHeader)) {
            err = "tzdb VARCHAR_DICT_SUBSTREAM header truncated";
            return false;
        }
        TzdbInnerVarcharDictSubstreamHeader sh;
        std::memcpy(&sh, in, sizeof(sh));
        const uint64_t codes_bytes =
            static_cast<uint64_t>(sh.code_bytes) * static_cast<uint64_t>(nrows);
        if (sh.num_rows != nrows || sh.dict_entries == 0u ||
            sh.code_bytes < 1u || sh.code_bytes > 3u) {
            err = "tzdb VARCHAR_DICT_SUBSTREAM header invalid";
            return false;
        }

        const size_t off_ends = sizeof(sh);
        std::vector<uint32_t> &dict_ends = out_dict.dict_ends_scratch;
        dict_ends.resize(sh.dict_entries);

        buffer_ptr<VectorBuffer> str_buf;
        uint8_t *str_dst = nullptr;
        if (sh.total_dict_bytes > 0u) {
            str_buf = make_buffer<VectorBuffer>(static_cast<idx_t>(sh.total_dict_bytes));
            str_dst = reinterpret_cast<uint8_t *>(str_buf->GetData());
        }

        const uint8_t *cp = nullptr;
        bool is_backwards = (sh.bytes_backwards != 0u);

        if (sh.ends_mode == 2u) {
            const uint32_t ng =
                (sh.dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) / TZDB_FC_RESTART_INTERVAL;
            const uint32_t exp_ends_bytes = ng * 8u;
            const size_t off_ro = off_ends;
            const size_t off_roo = off_ro + static_cast<size_t>(ng) * 4u;
            const size_t off_fc = off_ends + tzdb_align_up_u64(sh.ends_bytes, 8u);
            const size_t off_codes = off_fc + tzdb_align_up_u64(sh.fc_stream_bytes, 8u);
            if (sh.bytes_backwards != 2u || sh.ends_bytes != exp_ends_bytes ||
                off_codes + codes_bytes > in_len) {
                err = "tzdb VARCHAR_DICT_SUBSTREAM FC payload truncated";
                return false;
            }
            const uint8_t *fc = in + off_fc;
            for (uint32_t g = 0u; g < ng; ++g) {
                const uint32_t e_begin = g * TZDB_FC_RESTART_INTERVAL;
                const uint32_t e_end =
                    std::min<uint32_t>(e_begin + TZDB_FC_RESTART_INTERVAL, sh.dict_entries);
                uint32_t fpos = tzdb_read_u32_le(in + off_ro + static_cast<size_t>(g) * 4u);
                uint32_t opos = tzdb_read_u32_le(in + off_roo + static_cast<size_t>(g) * 4u);
                if (fpos > sh.fc_stream_bytes || opos > sh.total_dict_bytes) {
                    err = "tzdb VARCHAR_DICT_SUBSTREAM FC restart offset out of range";
                    return false;
                }
                uint32_t prev_off = 0u;
                uint32_t prev_len = 0u;
                for (uint32_t e = e_begin; e < e_end; ++e) {
                    if (fpos + 2u > sh.fc_stream_bytes) {
                        err = "tzdb VARCHAR_DICT_SUBSTREAM FC entry truncated";
                        return false;
                    }
                    const uint32_t lcp = fc[fpos++];
                    uint32_t slen = fc[fpos++];
                    if (slen == 255u) {
                        if (fpos + 4u > sh.fc_stream_bytes) {
                            err = "tzdb VARCHAR_DICT_SUBSTREAM FC ext len truncated";
                            return false;
                        }
                        slen = tzdb_read_u32_le(fc + fpos);
                        fpos += 4u;
                    }
                    if (lcp > prev_len || slen > sh.fc_stream_bytes - fpos) {
                        err = "tzdb VARCHAR_DICT_SUBSTREAM FC suffix out of bounds";
                        return false;
                    }
                    const uint32_t flen = lcp + slen;
                    if (flen > sh.total_dict_bytes - opos) {
                        err = "tzdb VARCHAR_DICT_SUBSTREAM FC dict overflow";
                        return false;
                    }
                    if (lcp > 0u) {
                        std::memcpy(str_dst + opos, str_dst + prev_off, lcp);
                    }
                    if (slen > 0u) {
                        std::memcpy(str_dst + opos + lcp, fc + fpos, slen);
                    }
                    prev_off = opos;
                    prev_len = flen;
                    fpos += slen;
                    opos += flen;
                    dict_ends[e] = opos;
                }
            }
            cp = in + off_codes;
            is_backwards = false;
        } else {
            const uint32_t exp_ends_bytes =
                (sh.ends_mode == 1u) ? (sh.dict_entries * 2u) : (sh.dict_entries * 4u);
            const size_t off_bytes = off_ends + tzdb_align_up_u64(sh.ends_bytes, 8u);
            const size_t off_codes = off_bytes + tzdb_align_up_u64(sh.total_dict_bytes, 8u);
            if ((sh.ends_mode != 0u && sh.ends_mode != 1u) || sh.ends_bytes != exp_ends_bytes ||
                off_codes + codes_bytes > in_len) {
                err = "tzdb VARCHAR_DICT_SUBSTREAM raw payload truncated";
                return false;
            }
            if (sh.ends_mode == 0u) {
                std::memcpy(dict_ends.data(), in + off_ends,
                            static_cast<size_t>(sh.dict_entries) * sizeof(uint32_t));
            } else {
                uint32_t acc = 0u;
                for (uint32_t e = 0u; e < sh.dict_entries; ++e) {
                    const uint32_t ln = static_cast<uint32_t>(
                        ReadU16Le(in + off_ends + static_cast<size_t>(e) * 2u));
                    if (ln > sh.total_dict_bytes - acc) {
                        err = "tzdb VARCHAR_DICT_SUBSTREAM lens overflow";
                        return false;
                    }
                    acc += ln;
                    dict_ends[e] = acc;
                }
            }
            if (sh.total_dict_bytes > 0u) {
                std::memcpy(str_dst, in + off_bytes, sh.total_dict_bytes);
            }
            cp = in + off_codes;
        }

        if (dict_ends[0] != 0u) {
            err = "tzdb VARCHAR_DICT_SUBSTREAM sentinel entry 0 non-zero";
            return false;
        }
        for (uint32_t e = 1u; e < sh.dict_entries; ++e) {
            if (dict_ends[e] < dict_ends[e - 1u] || dict_ends[e] > sh.total_dict_bytes) {
                err = "tzdb VARCHAR_DICT_SUBSTREAM non-monotonic dict_ends";
                return false;
            }
        }

        out_dict.codes.resize(nrows);
        sel_t *dst_codes = out_dict.codes.data();
        uint32_t max_code = 0u;
        bool saw_null = false;
        if (sh.code_bytes == 1u) {
            for (uint32_t r = 0u; r < nrows; ++r) {
                const uint32_t c = static_cast<uint32_t>(cp[r]);
                dst_codes[r] = c;
                if (c > max_code) max_code = c;
                if (c == 0u) saw_null = true;
            }
        } else if (sh.code_bytes == 2u) {
            const uint8_t *cp0 = cp;
            const uint8_t *cp1 = cp + nrows;
            for (uint32_t r = 0u; r < nrows; ++r) {
                const uint32_t c = static_cast<uint32_t>(cp0[r]) |
                                   (static_cast<uint32_t>(cp1[r]) << 8u);
                dst_codes[r] = c;
                if (c > max_code) max_code = c;
                if (c == 0u) saw_null = true;
            }
        } else {
            const uint8_t *cp0 = cp;
            const uint8_t *cp1 = cp + nrows;
            const uint8_t *cp2 = cp + static_cast<size_t>(nrows) * 2u;
            for (uint32_t r = 0u; r < nrows; ++r) {
                const uint32_t c = static_cast<uint32_t>(cp0[r]) |
                                   (static_cast<uint32_t>(cp1[r]) << 8u) |
                                   (static_cast<uint32_t>(cp2[r]) << 16u);
                dst_codes[r] = c;
                if (c > max_code) max_code = c;
                if (c == 0u) saw_null = true;
            }
        }
        if (max_code >= sh.dict_entries) {
            err = "tzdb VARCHAR_DICT_SUBSTREAM row code out of range";
            return false;
        }

        auto dict_vec = make_uniq<Vector>(LogicalType::VARCHAR, static_cast<idx_t>(sh.dict_entries));
        FlatVector::Validity(*dict_vec).Reset(
            std::max<idx_t>(static_cast<idx_t>(sh.dict_entries), STANDARD_VECTOR_SIZE));
        string_t *dict_data = FlatVector::GetData<string_t>(*dict_vec);
        dict_data[0] = string_t("", 0u);
        if (saw_null) {
            FlatVector::SetNull(*dict_vec, 0, true);
        }
        bool any_non_inlined = false;
        for (uint32_t e = 1u; e < sh.dict_entries; ++e) {
            const uint32_t e0 = dict_ends[e - 1u];
            const uint32_t e1 = dict_ends[e];
            const uint32_t dlen = e1 - e0;
            if (dlen == 0u) {
                dict_data[e] = string_t("", 0u);
            } else {
                const uint8_t *sp =
                    is_backwards ? (str_dst + (sh.total_dict_bytes - e1)) : (str_dst + e0);
                dict_data[e] = string_t(reinterpret_cast<const char *>(sp), dlen);
                if (dlen > string_t::INLINE_LENGTH) {
                    any_non_inlined = true;
                }
            }
        }
        if (any_non_inlined && str_buf) {
            StringVector::AddBuffer(*dict_vec, std::move(str_buf));
        }

        out_dict.row_count = nrows;
        out_dict.dict_entries = sh.dict_entries;
        out_dict.has_null = saw_null;
        out_dict.dict_vec = std::move(dict_vec);
        out_used_dict = true;
        return true;
    }

    // TZDB_INNER_VARCHAR_SORTED_FC_DICT
    if (in_len < sizeof(TzdbInnerVarcharFcDictHeader)) {
        err = "tzdb VARCHAR_SORTED_FC_DICT header truncated";
        return false;
    }
    TzdbInnerVarcharFcDictHeader fh;
    std::memcpy(&fh, in, sizeof(fh));
    if (fh.dict_entries == 0u || fh.restart_interval == 0u || fh.bit_width > 32u) {
        err = "tzdb VARCHAR_SORTED_FC_DICT header invalid";
        return false;
    }
    const uint32_t ng = (fh.dict_entries + fh.restart_interval - 1u) / fh.restart_interval;
    const size_t off_ro = sizeof(fh);
    const size_t off_roo = off_ro + static_cast<size_t>(ng) * 4u;
    const size_t off_fc = off_roo + static_cast<size_t>(ng) * 4u;
    const size_t off_codes = off_fc + tzdb_align_up_u32(fh.fc_stream_bytes, 4u);
    if (off_codes + fh.codes_bytes > in_len ||
        fh.codes_bytes < tzdb_bitpack_bytes_u32(nrows, fh.bit_width)) {
        err = "tzdb VARCHAR_SORTED_FC_DICT payload truncated";
        return false;
    }

    std::vector<uint32_t> &dict_off = out_dict.dict_ends_scratch;
    dict_off.assign(static_cast<size_t>(fh.dict_entries) + 1u, 0u);
    buffer_ptr<VectorBuffer> str_buf;
    uint8_t *str_dst = nullptr;
    if (fh.total_dict_bytes > 0u) {
        str_buf = make_buffer<VectorBuffer>(static_cast<idx_t>(fh.total_dict_bytes));
        str_dst = reinterpret_cast<uint8_t *>(str_buf->GetData());
    }
    const uint8_t *fc = in + off_fc;
    for (uint32_t g = 0u; g < ng; ++g) {
        const uint32_t e_begin = g * fh.restart_interval;
        const uint32_t e_end =
            std::min<uint32_t>(e_begin + fh.restart_interval, fh.dict_entries);
        uint32_t fpos = tzdb_read_u32_le(in + off_ro + static_cast<size_t>(g) * 4u);
        uint32_t opos = tzdb_read_u32_le(in + off_roo + static_cast<size_t>(g) * 4u);
        if (fpos > fh.fc_stream_bytes || opos > fh.total_dict_bytes) {
            err = "tzdb VARCHAR_SORTED_FC_DICT restart offset out of range";
            return false;
        }
        uint32_t prev_off = 0u;
        uint32_t prev_len = 0u;
        for (uint32_t e = e_begin; e < e_end; ++e) {
            if (fpos + 2u > fh.fc_stream_bytes) {
                err = "tzdb VARCHAR_SORTED_FC_DICT entry truncated";
                return false;
            }
            const uint32_t lcp = fc[fpos++];
            uint32_t slen = fc[fpos++];
            if (slen == 255u) {
                if (fpos + 4u > fh.fc_stream_bytes) {
                    err = "tzdb VARCHAR_SORTED_FC_DICT ext len truncated";
                    return false;
                }
                slen = tzdb_read_u32_le(fc + fpos);
                fpos += 4u;
            }
            if (lcp > prev_len || slen > fh.fc_stream_bytes - fpos) {
                err = "tzdb VARCHAR_SORTED_FC_DICT suffix out of bounds";
                return false;
            }
            const uint32_t flen = lcp + slen;
            if (flen > fh.total_dict_bytes - opos) {
                err = "tzdb VARCHAR_SORTED_FC_DICT dict overflow";
                return false;
            }
            dict_off[e] = opos;
            if (lcp > 0u) std::memcpy(str_dst + opos, str_dst + prev_off, lcp);
            if (slen > 0u) std::memcpy(str_dst + opos + lcp, fc + fpos, slen);
            prev_off = opos;
            prev_len = flen;
            fpos += slen;
            opos += flen;
            dict_off[e + 1u] = opos;
        }
    }

    const uint8_t *packed = in + off_codes;
    out_dict.codes.resize(nrows);
    sel_t *dst_codes = out_dict.codes.data();
    uint32_t max_code = 0u;
    bool saw_null = false;
    for (uint32_t r = 0u; r < nrows; ++r) {
        const uint32_t c = tzdb_unpack_u32(packed, r, fh.bit_width);
        dst_codes[r] = c;
        if (c > max_code) max_code = c;
        if (c == 0u) saw_null = true;
    }
    if (max_code >= fh.dict_entries) {
        err = "tzdb VARCHAR_SORTED_FC_DICT row code out of range";
        return false;
    }

    auto dict_vec = make_uniq<Vector>(LogicalType::VARCHAR, static_cast<idx_t>(fh.dict_entries));
    FlatVector::Validity(*dict_vec).Reset(
        std::max<idx_t>(static_cast<idx_t>(fh.dict_entries), STANDARD_VECTOR_SIZE));
    string_t *dict_data = FlatVector::GetData<string_t>(*dict_vec);
    dict_data[0] = string_t("", 0u);
    if (saw_null) {
        FlatVector::SetNull(*dict_vec, 0, true);
    }
    bool any_non_inlined = false;
    for (uint32_t e = 1u; e < fh.dict_entries; ++e) {
        const uint32_t d0 = dict_off[e];
        const uint32_t dlen = dict_off[e + 1u] - d0;
        if (dlen == 0u) {
            dict_data[e] = string_t("", 0u);
        } else {
            dict_data[e] = string_t(reinterpret_cast<const char *>(str_dst + d0), dlen);
            if (dlen > string_t::INLINE_LENGTH) {
                any_non_inlined = true;
            }
        }
    }
    if (any_non_inlined && str_buf) {
        StringVector::AddBuffer(*dict_vec, std::move(str_buf));
    }

    out_dict.row_count = nrows;
    out_dict.dict_entries = fh.dict_entries;
    out_dict.has_null = saw_null;
    out_dict.dict_vec = std::move(dict_vec);
    out_used_dict = true;
    return true;
}

void WriteTzdbFixedSliceToVector(const TzdbColSchema &schema, const uint8_t *values,
                                 const uint64_t *valid_bits, uint32_t src_offset, idx_t count,
                                 Vector &vec) {
    auto &validity = FlatVector::Validity(vec);
    validity.Reset(std::max<idx_t>(count, STANDARD_VECTOR_SIZE));
    const uint32_t eb = schema.type_width;

    if (schema.logical_type == TZDB_TYPE_BOOL) {
        bool *dst = FlatVector::GetData<bool>(vec);
        if (valid_bits == nullptr) {
            for (idx_t i = 0; i < count; ++i) {
                dst[i] = (values[src_offset + static_cast<uint32_t>(i)] != 0u);
            }
        } else {
            for (idx_t i = 0; i < count; ++i) {
                const uint32_t s = src_offset + static_cast<uint32_t>(i);
                if (!BitValid(valid_bits, s)) {
                    validity.SetInvalid(i);
                    dst[i] = false;
                } else {
                    dst[i] = (values[s] != 0u);
                }
            }
        }
        return;
    }

    uint8_t *dst = FlatVector::GetData<uint8_t>(vec);
    if (count > 0u) {
        std::memcpy(dst, values + static_cast<size_t>(src_offset) * eb,
                    static_cast<size_t>(count) * eb);
    }
    if (valid_bits != nullptr) {
        for (idx_t i = 0; i < count; ++i) {
            const uint32_t s = src_offset + static_cast<uint32_t>(i);
            if (!BitValid(valid_bits, s)) {
                validity.SetInvalid(i);
            }
        }
    }
}

void WriteTzdbVarcharSliceToVector(const uint32_t *offsets, const uint8_t *bytes,
                                   const uint64_t *valid_bits, uint32_t src_offset, idx_t count,
                                   Vector &vec) {
    auto &validity = FlatVector::Validity(vec);
    validity.Reset(std::max<idx_t>(count, STANDARD_VECTOR_SIZE));
    string_t *dst = FlatVector::GetData<string_t>(vec);
    if (valid_bits == nullptr) {
        for (idx_t i = 0; i < count; ++i) {
            const uint32_t s = src_offset + static_cast<uint32_t>(i);
            const uint32_t b0 = offsets[s];
            const uint32_t b1 = offsets[s + 1u];
            const idx_t slen = static_cast<idx_t>(b1 - b0);
            const char *sptr = (slen > 0u) ? reinterpret_cast<const char *>(bytes + b0) : "";
            dst[i] = StringVector::AddString(vec, sptr, slen);
        }
        return;
    }
    for (idx_t i = 0; i < count; ++i) {
        const uint32_t s = src_offset + static_cast<uint32_t>(i);
        if (!BitValid(valid_bits, s)) {
            validity.SetInvalid(i);
            continue;
        }
        const uint32_t b0 = offsets[s];
        const uint32_t b1 = offsets[s + 1u];
        const idx_t slen = static_cast<idx_t>(b1 - b0);
        const char *sptr = (slen > 0u) ? reinterpret_cast<const char *>(bytes + b0) : "";
        dst[i] = StringVector::AddString(vec, sptr, slen);
    }
}

namespace {

struct TzdbColStatsCacheKey {
    uint64_t table_hash;
    uint64_t file_size;
    int64_t mtime_sec;
    int64_t mtime_nsec;
    uint32_t col_idx;

    bool operator==(const TzdbColStatsCacheKey &o) const {
        return table_hash == o.table_hash && file_size == o.file_size && mtime_sec == o.mtime_sec &&
               mtime_nsec == o.mtime_nsec && col_idx == o.col_idx;
    }
};

struct TzdbColStatsCacheKeyHash {
    size_t operator()(const TzdbColStatsCacheKey &k) const {
        uint64_t h = k.table_hash ^ (k.file_size * 0x9E3779B97F4A7C15ULL) ^
                     (static_cast<uint64_t>(k.mtime_sec) * 0xBF58476D1CE4E5B9ULL) ^
                     (static_cast<uint64_t>(k.mtime_nsec) * 0x94D049BB133111EBULL) ^
                     (static_cast<uint64_t>(k.col_idx) << 32u);
        return static_cast<size_t>(tzdb_mix64(h));
    }
};

struct TzdbColStatsSummary {
    bool any_null;
    bool any_valid;
    bool all_valid_rgs_have_minmax;
    bool all_valid_rgs_have_distinct;
    uint64_t max_rg_distinct;
    uint64_t sum_rg_distinct;
    int64_t min_i64;
    int64_t max_i64;
    uint64_t min_u64;
    uint64_t max_u64;
    double min_f64;
    double max_f64;
    bool all_ascii;
    uint64_t min_str8;
    uint64_t max_str8;
    bool all_const_varchar;
    uint32_t max_const_str_len;
};

class TzdbColStatsSummaryCache {
public:
    static const size_t kMaxEntries = 4096u;

    bool Get(const TzdbColStatsCacheKey &key, TzdbColStatsSummary &out) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key);
        if (it == map_.end()) {
            return false;
        }
        out = it->second;
        return true;
    }

    void Put(const TzdbColStatsCacheKey &key, const TzdbColStatsSummary &val) {
        std::lock_guard<std::mutex> lk(mu_);
        if (map_.size() >= kMaxEntries && map_.find(key) == map_.end()) {
            map_.clear();
        }
        map_[key] = val;
    }

    void Clear() {
        std::lock_guard<std::mutex> lk(mu_);
        map_.clear();
    }

private:
    std::mutex mu_;
    std::unordered_map<TzdbColStatsCacheKey, TzdbColStatsSummary, TzdbColStatsCacheKeyHash> map_;
};

inline TzdbColStatsSummaryCache &ColStatsCacheInstance() {
    static TzdbColStatsSummaryCache *inst = new TzdbColStatsSummaryCache();
    return *inst;
}

} // namespace

unique_ptr<BaseStatistics> BuildTzdbColumnStatistics(const TzdbTableHandle &handle,
                                                     uint32_t col_idx) {
    if (col_idx >= handle.num_cols()) {
        return nullptr;
    }
    const LogicalType &lt = handle.duckdb_types()[col_idx];
    const TzdbColSchema &sc = handle.col_schema(col_idx);
    const uint32_t num_rgs = handle.rg_count();
    if (num_rgs == 0u || handle.total_rows() == 0ULL) {
        return BaseStatistics::CreateUnknown(lt).ToUnique();
    }

    const bool is_varchar = (sc.logical_type == TZDB_TYPE_VARCHAR);
    const bool is_floating = IsTzdbFixedFloating(sc.logical_type);
    const bool is_signed = IsTzdbFixedSigned(sc.logical_type) ||
                           (sc.logical_type == TZDB_TYPE_HUGEINT);

    const TzdbColStatsCacheKey cache_key{handle.table_hash(), handle.file_size(),
                                         handle.mtime_sec(), handle.mtime_nsec(), col_idx};
    TzdbColStatsSummary sum;
    if (!ColStatsCacheInstance().Get(cache_key, sum)) {
        sum.any_null = false;
        sum.any_valid = false;
        sum.all_valid_rgs_have_minmax = true;
        sum.all_valid_rgs_have_distinct = true;
        sum.max_rg_distinct = 0ULL;
        sum.sum_rg_distinct = 0ULL;
        sum.min_i64 = std::numeric_limits<int64_t>::max();
        sum.max_i64 = std::numeric_limits<int64_t>::min();
        sum.min_u64 = std::numeric_limits<uint64_t>::max();
        sum.max_u64 = 0ULL;
        sum.min_f64 = std::numeric_limits<double>::infinity();
        sum.max_f64 = -std::numeric_limits<double>::infinity();
        sum.all_ascii = true;
        sum.min_str8 = std::numeric_limits<uint64_t>::max();
        sum.max_str8 = 0ULL;
        sum.all_const_varchar = true;
        sum.max_const_str_len = 0u;

        for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
            const TzdbChunkDesc &cd = handle.chunk(col_idx, rg);
            if (cd.row_count == 0u) {
                continue;
            }
            const TzdbRgZoneMap &zm = cd.zone_map;
            const bool rg_has_null =
                (zm.null_count > 0ULL || cd.validity_mode == TZDB_VAL_ALL_NULL);
            const bool rg_has_valid =
                (cd.validity_mode != TZDB_VAL_ALL_NULL && zm.null_count < cd.row_count);
            if (rg_has_null) {
                sum.any_null = true;
            }
            if (!rg_has_valid) {
                continue;
            }
            sum.any_valid = true;

            if (zm.distinct_count > 0ULL) {
                if (zm.distinct_count > sum.max_rg_distinct) {
                    sum.max_rg_distinct = zm.distinct_count;
                }
                if (sum.sum_rg_distinct <= std::numeric_limits<uint64_t>::max() - zm.distinct_count) {
                    sum.sum_rg_distinct += zm.distinct_count;
                } else {
                    sum.sum_rg_distinct = std::numeric_limits<uint64_t>::max();
                }
            } else {
                sum.all_valid_rgs_have_distinct = false;
            }

            if (is_varchar) {
                if ((zm.reserved[0] & TZDB_ZM_FLAG_ALL_ASCII) == 0u) {
                    sum.all_ascii = false;
                }
                if (cd.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
                    if (cd.extra_u32_1 > sum.max_const_str_len) {
                        sum.max_const_str_len = cd.extra_u32_1;
                    }
                } else {
                    sum.all_const_varchar = false;
                }
                if (zm.has_min_max) {
                    if (zm.min_str8 < sum.min_str8) sum.min_str8 = zm.min_str8;
                    if (zm.max_str8 > sum.max_str8) sum.max_str8 = zm.max_str8;
                } else {
                    sum.all_valid_rgs_have_minmax = false;
                }
            } else if (is_floating) {
                if (zm.has_min_max && zm.is_floating &&
                    std::isfinite(zm.min_f64) && std::isfinite(zm.max_f64)) {
                    if (zm.min_f64 < sum.min_f64) sum.min_f64 = zm.min_f64;
                    if (zm.max_f64 > sum.max_f64) sum.max_f64 = zm.max_f64;
                } else {
                    sum.all_valid_rgs_have_minmax = false;
                }
            } else if (is_signed) {
                if (zm.has_min_max && !zm.is_floating && !zm.is_unsigned) {
                    if (zm.min_i64 < sum.min_i64) sum.min_i64 = zm.min_i64;
                    if (zm.max_i64 > sum.max_i64) sum.max_i64 = zm.max_i64;
                } else {
                    sum.all_valid_rgs_have_minmax = false;
                }
            } else {
                if (zm.has_min_max && !zm.is_floating && zm.is_unsigned) {
                    uint64_t lo = 0ULL;
                    uint64_t hi = 0ULL;
                    std::memcpy(&lo, &zm.min_i64, 8u);
                    std::memcpy(&hi, &zm.max_i64, 8u);
                    if (lo < sum.min_u64) sum.min_u64 = lo;
                    if (hi > sum.max_u64) sum.max_u64 = hi;
                } else {
                    sum.all_valid_rgs_have_minmax = false;
                }
            }
        }
        ColStatsCacheInstance().Put(cache_key, sum);
    }

    const bool any_null = sum.any_null;
    const bool any_valid = sum.any_valid;
    const bool all_valid_rgs_have_minmax = sum.all_valid_rgs_have_minmax;
    const bool all_valid_rgs_have_distinct = sum.all_valid_rgs_have_distinct;
    const uint64_t max_rg_distinct = sum.max_rg_distinct;
    const uint64_t sum_rg_distinct = sum.sum_rg_distinct;
    const int64_t min_i64 = sum.min_i64;
    const int64_t max_i64 = sum.max_i64;
    const uint64_t min_u64 = sum.min_u64;
    const uint64_t max_u64 = sum.max_u64;
    const double min_f64 = sum.min_f64;
    const double max_f64 = sum.max_f64;
    const bool all_ascii = sum.all_ascii;
    const uint64_t min_str8 = sum.min_str8;
    const uint64_t max_str8 = sum.max_str8;
    const bool all_const_varchar = sum.all_const_varchar;
    const uint32_t max_const_str_len = sum.max_const_str_len;

    if (is_varchar) {
        if (!any_valid) {
            BaseStatistics stats = StringStats::CreateEmpty(lt);
            stats.Set(any_null ? StatsInfo::CAN_HAVE_NULL_VALUES
                               : StatsInfo::CANNOT_HAVE_NULL_VALUES);
            stats.Set(StatsInfo::CANNOT_HAVE_VALID_VALUES);
            stats.SetDistinctCount(any_null ? 1u : 0u);
            return stats.ToUnique();
        }
        BaseStatistics stats = all_valid_rgs_have_minmax
                                   ? StringStats::CreateEmpty(lt)
                                   : StringStats::CreateUnknown(lt);
        if (all_valid_rgs_have_minmax) {
            // Set unicode flag BEFORE StringStats::Update so Utf8Proc::Analyze does not
            // reject an 8-byte truncated multi-byte UTF-8 prefix.
            if (!all_ascii || (((min_str8 | max_str8) & 0x8080808080808080ULL) != 0ULL)) {
                StringStats::SetContainsUnicode(stats);
            }
            char min_buf[8];
            char max_buf[8];
            for (uint32_t k = 0u; k < 8u; ++k) {
                min_buf[k] = static_cast<char>((min_str8 >> (56u - k * 8u)) & 0xFFu);
                max_buf[k] = static_cast<char>((max_str8 >> (56u - k * 8u)) & 0xFFu);
            }
            StringStats::Update(stats, string_t(min_buf, 8u));
            StringStats::Update(stats, string_t(max_buf, 8u));
            if (all_const_varchar) {
                StringStats::SetMaxStringLength(stats, max_const_str_len);
            } else {
                StringStats::ResetMaxStringLength(stats);
            }
        }
        stats.Set(any_null ? StatsInfo::CAN_HAVE_NULL_VALUES : StatsInfo::CANNOT_HAVE_NULL_VALUES);
        stats.Set(StatsInfo::CAN_HAVE_VALID_VALUES);
        if (all_valid_rgs_have_distinct) {
            const uint64_t est =
                (max_rg_distinct == 1ULL && all_valid_rgs_have_minmax && min_str8 == max_str8 &&
                 all_const_varchar)
                    ? 1ULL
                    : std::min<uint64_t>(sum_rg_distinct, handle.total_rows());
            if (est > 0ULL) {
                stats.SetDistinctCount(static_cast<idx_t>(est));
            }
        }
        return stats.ToUnique();
    }

    BaseStatistics stats = NumericStats::CreateUnknown(lt);
    stats.Set(any_null ? StatsInfo::CAN_HAVE_NULL_VALUES : StatsInfo::CANNOT_HAVE_NULL_VALUES);
    stats.Set(any_valid ? StatsInfo::CAN_HAVE_VALID_VALUES : StatsInfo::CANNOT_HAVE_VALID_VALUES);

    bool min_eq_max = false;
    if (any_valid && all_valid_rgs_have_minmax) {
        switch (static_cast<TzdbLogicalType>(sc.logical_type)) {
        case TZDB_TYPE_BOOL:
            NumericStats::SetMin<bool>(stats, min_u64 != 0ULL);
            NumericStats::SetMax<bool>(stats, max_u64 != 0ULL);
            min_eq_max = ((min_u64 != 0ULL) == (max_u64 != 0ULL));
            break;
        case TZDB_TYPE_INT8:
            if (min_i64 >= std::numeric_limits<int8_t>::min() &&
                max_i64 <= std::numeric_limits<int8_t>::max()) {
                NumericStats::SetMin<int8_t>(stats, static_cast<int8_t>(min_i64));
                NumericStats::SetMax<int8_t>(stats, static_cast<int8_t>(max_i64));
                min_eq_max = (min_i64 == max_i64);
            }
            break;
        case TZDB_TYPE_INT16:
        case TZDB_TYPE_DECIMAL_16:
            if (min_i64 >= std::numeric_limits<int16_t>::min() &&
                max_i64 <= std::numeric_limits<int16_t>::max()) {
                NumericStats::SetMin<int16_t>(stats, static_cast<int16_t>(min_i64));
                NumericStats::SetMax<int16_t>(stats, static_cast<int16_t>(max_i64));
                min_eq_max = (min_i64 == max_i64);
            }
            break;
        case TZDB_TYPE_INT32:
        case TZDB_TYPE_DATE:
        case TZDB_TYPE_DECIMAL_32:
            if (min_i64 >= std::numeric_limits<int32_t>::min() &&
                max_i64 <= std::numeric_limits<int32_t>::max()) {
                NumericStats::SetMin<int32_t>(stats, static_cast<int32_t>(min_i64));
                NumericStats::SetMax<int32_t>(stats, static_cast<int32_t>(max_i64));
                min_eq_max = (min_i64 == max_i64);
            }
            break;
        case TZDB_TYPE_INT64:
        case TZDB_TYPE_TIMESTAMP:
        case TZDB_TYPE_TIMESTAMP_S:
        case TZDB_TYPE_TIMESTAMP_MS:
        case TZDB_TYPE_TIMESTAMP_NS:
        case TZDB_TYPE_DECIMAL_64:
            NumericStats::SetMin<int64_t>(stats, min_i64);
            NumericStats::SetMax<int64_t>(stats, max_i64);
            min_eq_max = (min_i64 == max_i64);
            break;
        case TZDB_TYPE_UINT8:
            if (max_u64 <= std::numeric_limits<uint8_t>::max()) {
                NumericStats::SetMin<uint8_t>(stats, static_cast<uint8_t>(min_u64));
                NumericStats::SetMax<uint8_t>(stats, static_cast<uint8_t>(max_u64));
                min_eq_max = (min_u64 == max_u64);
            }
            break;
        case TZDB_TYPE_UINT16:
            if (max_u64 <= std::numeric_limits<uint16_t>::max()) {
                NumericStats::SetMin<uint16_t>(stats, static_cast<uint16_t>(min_u64));
                NumericStats::SetMax<uint16_t>(stats, static_cast<uint16_t>(max_u64));
                min_eq_max = (min_u64 == max_u64);
            }
            break;
        case TZDB_TYPE_UINT32:
            if (max_u64 <= std::numeric_limits<uint32_t>::max()) {
                NumericStats::SetMin<uint32_t>(stats, static_cast<uint32_t>(min_u64));
                NumericStats::SetMax<uint32_t>(stats, static_cast<uint32_t>(max_u64));
                min_eq_max = (min_u64 == max_u64);
            }
            break;
        case TZDB_TYPE_UINT64:
            NumericStats::SetMin<uint64_t>(stats, min_u64);
            NumericStats::SetMax<uint64_t>(stats, max_u64);
            min_eq_max = (min_u64 == max_u64);
            break;
        case TZDB_TYPE_FLOAT: {
            const float lo_f = static_cast<float>(min_f64);
            const float hi_f = static_cast<float>(max_f64);
            if (std::isfinite(lo_f) && std::isfinite(hi_f)) {
                NumericStats::SetMin<float>(stats, lo_f);
                NumericStats::SetMax<float>(stats, hi_f);
                min_eq_max = (lo_f == hi_f);
            }
            break;
        }
        case TZDB_TYPE_DOUBLE:
            if (std::isfinite(min_f64) && std::isfinite(max_f64)) {
                NumericStats::SetMin<double>(stats, min_f64);
                NumericStats::SetMax<double>(stats, max_f64);
                min_eq_max = (min_f64 == max_f64);
            }
            break;
        case TZDB_TYPE_HUGEINT:
            NumericStats::SetMin<hugeint_t>(stats, hugeint_t(min_i64));
            NumericStats::SetMax<hugeint_t>(stats, hugeint_t(max_i64));
            min_eq_max = (min_i64 == max_i64);
            break;
        default:
            break;
        }
    }

    if (!any_valid) {
        stats.SetDistinctCount(any_null ? 1u : 0u);
    } else {
        uint64_t est_distinct = 0ULL;
        if (all_valid_rgs_have_distinct) {
            if (max_rg_distinct == 1ULL && all_valid_rgs_have_minmax && min_eq_max) {
                est_distinct = 1ULL;
            } else {
                est_distinct = std::min<uint64_t>(sum_rg_distinct, handle.total_rows());
            }
        }
        if (!is_floating && all_valid_rgs_have_minmax) {
            uint64_t span = std::numeric_limits<uint64_t>::max();
            if (is_signed && max_i64 >= min_i64) {
                span = static_cast<uint64_t>(max_i64) - static_cast<uint64_t>(min_i64);
            } else if (!is_signed && max_u64 >= min_u64) {
                span = max_u64 - min_u64;
            }
            if (span < handle.total_rows()) {
                const uint64_t range_bound = span + 1ULL;
                if (est_distinct == 0ULL || range_bound < est_distinct) {
                    est_distinct = range_bound;
                }
            }
        }
        if (est_distinct > 0ULL) {
            stats.SetDistinctCount(static_cast<idx_t>(est_distinct));
        }
    }
    return stats.ToUnique();
}

bool TzdbDefaultEmitAggStats() {
    const char *env = std::getenv("TQEX_TZDB_EMIT_AGG_STATS");
    if (!env || env[0] == '\0') {
        return false;
    }
    const std::string v = ToLowerAscii(TrimAscii(std::string(env)));
    return (v == "1" || v == "true" || v == "on" || v == "yes");
}

// ============================================================================
// TzdbTableHandle Implementation
// ============================================================================

TzdbTableHandle::TzdbTableHandle()
    : fd_buffered_(-1),
      fd_direct_(-1),
      direct_disabled_(false),
      file_size_(0ULL),
      stat_dev_(0ULL),
      stat_ino_(0ULL),
      stat_mtime_sec_(0LL),
      stat_mtime_nsec_(0LL),
      table_hash_(0ULL),
      total_rgs_(0u),
      has_agg_stats_(false),
      is_col_indexed_(false) {
    std::memset(&sb_, 0, sizeof(sb_));
}

TzdbTableHandle::~TzdbTableHandle() {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    if (fd_direct_ >= 0) {
        ::close(fd_direct_);
        fd_direct_ = -1;
    }
    if (fd_buffered_ >= 0) {
        ::close(fd_buffered_);
        fd_buffered_ = -1;
    }
#endif
}

std::shared_ptr<TzdbTableHandle> TzdbTableHandle::Open(const std::string &path, std::string &err) {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    if (path.empty()) {
        err = "tzdb path is empty";
        return std::shared_ptr<TzdbTableHandle>();
    }
    int bflags = O_RDONLY;
#ifdef O_CLOEXEC
    bflags |= O_CLOEXEC;
#endif
    const int fd_buf = ::open(path.c_str(), bflags);
    if (fd_buf < 0) {
        err = "failed to open tzdb '" + path + "': " + std::strerror(errno);
        return std::shared_ptr<TzdbTableHandle>();
    }

    struct stat st;
    if (::fstat(fd_buf, &st) != 0 || !S_ISREG(st.st_mode)) {
        err = "tzdb path is not a regular file: " + path;
        ::close(fd_buf);
        return std::shared_ptr<TzdbTableHandle>();
    }
    if (st.st_size < static_cast<off_t>(TZDB_SUPERBLOCK_BYTES)) {
        err = "tzdb file smaller than 4096-byte superblock: " + path;
        ::close(fd_buf);
        return std::shared_ptr<TzdbTableHandle>();
    }

    std::shared_ptr<TzdbTableHandle> h(new TzdbTableHandle());
    h->path_ = CanonicalizePath(path);
    h->fd_buffered_ = fd_buf;
    h->file_size_ = static_cast<uint64_t>(st.st_size);
    h->stat_dev_ = static_cast<uint64_t>(st.st_dev);
    h->stat_ino_ = static_cast<uint64_t>(st.st_ino);
#if defined(__APPLE__)
    h->stat_mtime_sec_ = static_cast<int64_t>(st.st_mtimespec.tv_sec);
    h->stat_mtime_nsec_ = static_cast<int64_t>(st.st_mtimespec.tv_nsec);
#else
    h->stat_mtime_sec_ = static_cast<int64_t>(st.st_mtim.tv_sec);
    h->stat_mtime_nsec_ = static_cast<int64_t>(st.st_mtim.tv_nsec);
#endif

#ifdef O_DIRECT
    int dflags = O_RDONLY | O_DIRECT;
#ifdef O_CLOEXEC
    dflags |= O_CLOEXEC;
#endif
    const int fd_dir = ::open(path.c_str(), dflags);
    h->fd_direct_ = (fd_dir >= 0) ? fd_dir : -1;
#else
    h->fd_direct_ = -1;
#endif

    // pread #1: 4096-byte superblock at offset 0.
    if (!PreadAll(h->fd_buffered_, &h->sb_, TZDB_SUPERBLOCK_BYTES, 0ULL, err)) {
        err = "failed to read tzdb superblock: " + err;
        return std::shared_ptr<TzdbTableHandle>();
    }
    if (std::memcmp(h->sb_.magic, TZDB_MAGIC_STR, TZDB_MAGIC_BYTES) != 0) {
        err = "invalid tzdb superblock magic in '" + path + "'";
        return std::shared_ptr<TzdbTableHandle>();
    }
    if (h->sb_.version != TZDB_FORMAT_VERSION_V1 && h->sb_.version != TZDB_FORMAT_VERSION) {
        err = "unsupported tzdb version " + std::to_string(h->sb_.version);
        return std::shared_ptr<TzdbTableHandle>();
    }
    if (h->sb_.flags != 0u) {
        err = "unsupported tzdb superblock flags " + std::to_string(h->sb_.flags);
        return std::shared_ptr<TzdbTableHandle>();
    }
    const uint64_t expected_crc = tzdb_crc64(&h->sb_, 64u);
    if (expected_crc != h->sb_.superblock_crc64) {
        err = "tzdb superblock CRC64 mismatch in '" + path + "'";
        return std::shared_ptr<TzdbTableHandle>();
    }
    if (h->sb_.footer_offset < TZDB_SUPERBLOCK_BYTES ||
        (h->sb_.footer_offset & (TZDB_BLOCK_ALIGN - 1u)) != 0ULL ||
        h->sb_.footer_offset > h->file_size_ ||
        h->sb_.footer_compressed_bytes > h->file_size_ - h->sb_.footer_offset) {
        err = "tzdb footer byte range invalid in '" + path + "'";
        return std::shared_ptr<TzdbTableHandle>();
    }
    if (h->sb_.footer_uncompressed_bytes < sizeof(TzdbFooterHeader) ||
        h->sb_.footer_uncompressed_bytes > 0xFFFFFFFFULL ||
        h->sb_.footer_compressed_bytes > 0xFFFFFFFFULL) {
        err = "tzdb footer size out of supported range";
        return std::shared_ptr<TzdbTableHandle>();
    }

    // pread #2: compact compressed footer at footer_offset.
    std::vector<uint8_t> comp_footer(static_cast<size_t>(h->sb_.footer_compressed_bytes));
    if (!PreadAll(h->fd_buffered_, comp_footer.data(), comp_footer.size(), h->sb_.footer_offset,
                  err)) {
        err = "failed to read tzdb footer: " + err;
        return std::shared_ptr<TzdbTableHandle>();
    }

    std::vector<uint8_t> raw_footer;
    const uint8_t *fp = nullptr;
    if (h->sb_.footer_outer_codec == TQEX_CODEC_NONE) {
        if (h->sb_.footer_compressed_bytes != h->sb_.footer_uncompressed_bytes) {
            err = "tzdb uncompressed footer size mismatch";
            return std::shared_ptr<TzdbTableHandle>();
        }
        fp = comp_footer.data();
    } else {
        raw_footer.resize(static_cast<size_t>(h->sb_.footer_uncompressed_bytes));
        if (!DecompressTzdbOuterCpu(static_cast<uint8_t>(h->sb_.footer_outer_codec),
                                    comp_footer.data(),
                                    static_cast<uint32_t>(comp_footer.size()), raw_footer.data(),
                                    static_cast<uint32_t>(raw_footer.size()), err)) {
            err = "failed to decompress tzdb footer: " + err;
            return std::shared_ptr<TzdbTableHandle>();
        }
        fp = raw_footer.data();
    }

    TzdbFooterHeader fh;
    std::memcpy(&fh, fp, sizeof(fh));
    if (fh.magic != TZDB_FOOTER_MAGIC || fh.version != h->sb_.version ||
        fh.num_cols != h->sb_.num_cols || fh.num_stripes != h->sb_.num_stripes ||
        fh.num_chunks != h->sb_.num_chunks || fh.total_rows != h->sb_.total_rows) {
        err = "tzdb footer header inconsistent with superblock";
        return std::shared_ptr<TzdbTableHandle>();
    }

    const uint32_t known_footer_flags =
        TZDB_FOOTER_FLAG_RG_AGG_STATS | TZDB_FOOTER_FLAG_COL_INDEXED;
    if ((fh.flags & ~known_footer_flags) != 0u) {
        err = "unsupported tzdb footer flags " + std::to_string(fh.flags);
        return std::shared_ptr<TzdbTableHandle>();
    }

    const bool has_agg_stats = ((fh.flags & TZDB_FOOTER_FLAG_RG_AGG_STATS) != 0u);
    const bool is_col_indexed = ((fh.flags & TZDB_FOOTER_FLAG_COL_INDEXED) != 0u);

    if (is_col_indexed) {
        // Fast column-indexed lazy footer: parse only the compact Base Footer (~20 KiB) with
        // zero per-column chunk descriptor allocation or decompression during Open().
        const uint64_t min_base_bytes =
            sizeof(TzdbFooterHeader) +
            static_cast<uint64_t>(fh.num_cols) * sizeof(TzdbColSchema) +
            static_cast<uint64_t>(fh.num_stripes) * sizeof(TzdbStripeDesc) +
            static_cast<uint64_t>(fh.num_cols) * sizeof(TzdbColFooterEntry);
        if (h->sb_.footer_uncompressed_bytes < min_base_bytes) {
            err = "tzdb column-indexed footer truncated";
            return std::shared_ptr<TzdbTableHandle>();
        }

        size_t pos = sizeof(TzdbFooterHeader);
        h->col_schemas_.resize(fh.num_cols);
        if (fh.num_cols > 0u) {
            std::memcpy(h->col_schemas_.data(), fp + pos,
                        static_cast<size_t>(fh.num_cols) * sizeof(TzdbColSchema));
            pos += static_cast<size_t>(fh.num_cols) * sizeof(TzdbColSchema);
        }

        h->duckdb_types_.reserve(fh.num_cols);
        h->col_names_.reserve(fh.num_cols);
        for (uint32_t c = 0u; c < fh.num_cols; ++c) {
            h->col_schemas_[c].name[TZDB_COL_NAME_MAX - 1u] = '\0';
            const LogicalType lt = TzdbSchemaToLogicalType(h->col_schemas_[c]);
            if (lt.id() == LogicalTypeId::INVALID) {
                err = "tzdb unsupported column logical_type in footer";
                return std::shared_ptr<TzdbTableHandle>();
            }
            h->duckdb_types_.push_back(lt);
            h->col_names_.push_back(std::string(h->col_schemas_[c].name));
        }

        h->stripes_.resize(fh.num_stripes);
        if (fh.num_stripes > 0u) {
            std::memcpy(h->stripes_.data(), fp + pos,
                        static_cast<size_t>(fh.num_stripes) * sizeof(TzdbStripeDesc));
            pos += static_cast<size_t>(fh.num_stripes) * sizeof(TzdbStripeDesc);
        }

        uint64_t total_rgs_64 = 0ULL;
        uint64_t stripe_rows_sum = 0ULL;
        for (uint32_t s = 0u; s < fh.num_stripes; ++s) {
            total_rgs_64 += h->stripes_[s].num_rgs_in_stripe;
            stripe_rows_sum += h->stripes_[s].row_count;
        }
        if (total_rgs_64 > 0xFFFFFFFFULL || stripe_rows_sum != fh.total_rows) {
            err = "tzdb stripe row/RG totals inconsistent with superblock";
            return std::shared_ptr<TzdbTableHandle>();
        }
        if (static_cast<uint64_t>(fh.num_cols) * total_rgs_64 !=
            static_cast<uint64_t>(fh.num_chunks)) {
            err = "tzdb chunk count does not equal num_cols * total_rgs";
            return std::shared_ptr<TzdbTableHandle>();
        }

        h->total_rgs_ = static_cast<uint32_t>(total_rgs_64);
        const uint64_t need_bytes =
            min_base_bytes + static_cast<uint64_t>(h->total_rgs_) * sizeof(uint32_t);
        if (need_bytes != h->sb_.footer_uncompressed_bytes) {
            err = "tzdb column-indexed footer byte length mismatch";
            return std::shared_ptr<TzdbTableHandle>();
        }

        h->col_footer_entries_.resize(fh.num_cols);
        if (fh.num_cols > 0u) {
            std::memcpy(h->col_footer_entries_.data(), fp + pos,
                        static_cast<size_t>(fh.num_cols) * sizeof(TzdbColFooterEntry));
            pos += static_cast<size_t>(fh.num_cols) * sizeof(TzdbColFooterEntry);
        }

        h->rg_row_counts_.resize(h->total_rgs_, 0u);
        if (h->total_rgs_ > 0u) {
            std::memcpy(h->rg_row_counts_.data(), fp + pos,
                        static_cast<size_t>(h->total_rgs_) * sizeof(uint32_t));
            pos += static_cast<size_t>(h->total_rgs_) * sizeof(uint32_t);
        }

        h->rg_row_starts_.resize(h->total_rgs_, 0ULL);
        h->rg_stripe_idx_.resize(h->total_rgs_, 0u);
        uint64_t cur_row = 0ULL;
        uint32_t rg_base = 0u;
        for (uint32_t s = 0u; s < fh.num_stripes; ++s) {
            const TzdbStripeDesc &sd = h->stripes_[s];
            const uint64_t expected_chunk_end =
                static_cast<uint64_t>(sd.first_chunk_idx) +
                static_cast<uint64_t>(fh.num_cols) * static_cast<uint64_t>(sd.num_rgs_in_stripe);
            if (expected_chunk_end > fh.num_chunks || sd.row_start != cur_row) {
                err = "tzdb stripe metadata inconsistent in column-indexed footer";
                return std::shared_ptr<TzdbTableHandle>();
            }
            uint64_t stripe_sum = 0ULL;
            for (uint32_t r = 0u; r < sd.num_rgs_in_stripe; ++r) {
                const uint32_t global_rg = rg_base + r;
                h->rg_row_starts_[global_rg] = cur_row;
                h->rg_stripe_idx_[global_rg] = s;
                const uint64_t rc = static_cast<uint64_t>(h->rg_row_counts_[global_rg]);
                cur_row += rc;
                stripe_sum += rc;
            }
            if (stripe_sum != static_cast<uint64_t>(sd.row_count)) {
                err = "tzdb stripe row_count mismatch with rg_row_counts";
                return std::shared_ptr<TzdbTableHandle>();
            }
            rg_base += sd.num_rgs_in_stripe;
        }
        if (cur_row != fh.total_rows) {
            err = "tzdb total_rows mismatch with rg_row_counts sum";
            return std::shared_ptr<TzdbTableHandle>();
        }

        h->is_col_indexed_ = true;
        h->has_agg_stats_ = (has_agg_stats && fh.num_chunks > 0u);
        h->col_has_ref_chunks_.assign(fh.num_cols, 0u);
        h->col_compressed_bytes_.assign(fh.num_cols, 0ULL);
        h->col_chunks_.resize(fh.num_cols);
        if (fh.num_cols > 0u) {
            h->col_chunks_loaded_.reset(new std::atomic<uint8_t>[fh.num_cols]);
        }
        if (h->has_agg_stats_) {
            h->col_agg_stats_.resize(fh.num_cols);
            if (fh.num_cols > 0u) {
                h->col_agg_loaded_.reset(new std::atomic<uint8_t>[fh.num_cols]);
            }
        }

        const uint64_t exp_chunks_uncomp =
            static_cast<uint64_t>(h->total_rgs_) * sizeof(TzdbChunkDesc);
        const uint64_t exp_agg_uncomp =
            h->has_agg_stats_ ? (static_cast<uint64_t>(h->total_rgs_) * sizeof(TzdbRgAggStats))
                              : 0ULL;
        if (exp_chunks_uncomp > 0xFFFFFFFFULL || exp_agg_uncomp > 0xFFFFFFFFULL) {
            err = "tzdb per-column metadata size exceeds 32-bit limit";
            return std::shared_ptr<TzdbTableHandle>();
        }

        for (uint32_t c = 0u; c < fh.num_cols; ++c) {
            const TzdbColFooterEntry &ce = h->col_footer_entries_[c];
            if (ce.num_rgs != h->total_rgs_ ||
                ce.chunks_uncompressed_bytes != static_cast<uint32_t>(exp_chunks_uncomp) ||
                ce.col_has_ref_chunks > 1u || ce.reserved != 0u) {
                err = "tzdb invalid column footer directory entry for col " + std::to_string(c);
                return std::shared_ptr<TzdbTableHandle>();
            }
            if (h->total_rgs_ == 0u) {
                if (ce.chunks_compressed_bytes != 0u || ce.chunks_file_offset != 0ULL) {
                    err = "tzdb non-empty chunks blob in 0-RG column footer entry";
                    return std::shared_ptr<TzdbTableHandle>();
                }
            } else {
                if (ce.chunks_compressed_bytes == 0u ||
                    ce.chunks_file_offset < TZDB_SUPERBLOCK_BYTES ||
                    ce.chunks_file_offset > h->sb_.footer_offset ||
                    static_cast<uint64_t>(ce.chunks_compressed_bytes) >
                        h->sb_.footer_offset - ce.chunks_file_offset) {
                    err = "tzdb column chunk metadata range out of bounds for col " +
                          std::to_string(c);
                    return std::shared_ptr<TzdbTableHandle>();
                }
                if (ce.chunks_outer_codec == TQEX_CODEC_NONE &&
                    ce.chunks_compressed_bytes != ce.chunks_uncompressed_bytes) {
                    err = "tzdb uncompressed column chunk metadata size mismatch";
                    return std::shared_ptr<TzdbTableHandle>();
                }
            }
            if (h->has_agg_stats_) {
                if (ce.agg_uncompressed_bytes != static_cast<uint32_t>(exp_agg_uncomp) ||
                    ce.agg_compressed_bytes == 0u ||
                    ce.agg_file_offset < TZDB_SUPERBLOCK_BYTES ||
                    ce.agg_file_offset > h->sb_.footer_offset ||
                    static_cast<uint64_t>(ce.agg_compressed_bytes) >
                        h->sb_.footer_offset - ce.agg_file_offset) {
                    err = "tzdb column agg stats metadata range out of bounds for col " +
                          std::to_string(c);
                    return std::shared_ptr<TzdbTableHandle>();
                }
                if (ce.agg_outer_codec == TQEX_CODEC_NONE &&
                    ce.agg_compressed_bytes != ce.agg_uncompressed_bytes) {
                    err = "tzdb uncompressed column agg stats metadata size mismatch";
                    return std::shared_ptr<TzdbTableHandle>();
                }
                h->col_agg_loaded_[c].store(0u, std::memory_order_release);
            } else {
                if (ce.agg_compressed_bytes != 0u || ce.agg_uncompressed_bytes != 0u ||
                    ce.agg_file_offset != 0ULL) {
                    err = "tzdb unexpected agg stats metadata without RG_AGG_STATS flag";
                    return std::shared_ptr<TzdbTableHandle>();
                }
            }
            h->col_compressed_bytes_[c] = ce.col_compressed_bytes;
            h->col_has_ref_chunks_[c] = ce.col_has_ref_chunks;
            h->col_chunks_loaded_[c].store((h->total_rgs_ == 0u) ? 1u : 0u,
                                           std::memory_order_release);
        }
    } else {
        // Legacy v1/v2 flat footer (100% backward compatible): load all chunk descriptors eagerly.
        const uint64_t need_bytes =
            sizeof(TzdbFooterHeader) +
            static_cast<uint64_t>(fh.num_cols) * sizeof(TzdbColSchema) +
            static_cast<uint64_t>(fh.num_stripes) * sizeof(TzdbStripeDesc) +
            static_cast<uint64_t>(fh.num_chunks) * sizeof(TzdbChunkDesc) +
            (has_agg_stats ? (static_cast<uint64_t>(fh.num_chunks) * sizeof(TzdbRgAggStats))
                           : 0ULL);
        if (need_bytes != h->sb_.footer_uncompressed_bytes) {
            err = "tzdb footer byte length mismatch";
            return std::shared_ptr<TzdbTableHandle>();
        }

        size_t pos = sizeof(TzdbFooterHeader);
        h->col_schemas_.resize(fh.num_cols);
        if (fh.num_cols > 0u) {
            std::memcpy(h->col_schemas_.data(), fp + pos,
                        static_cast<size_t>(fh.num_cols) * sizeof(TzdbColSchema));
            pos += static_cast<size_t>(fh.num_cols) * sizeof(TzdbColSchema);
        }

        h->duckdb_types_.reserve(fh.num_cols);
        h->col_names_.reserve(fh.num_cols);
        for (uint32_t c = 0u; c < fh.num_cols; ++c) {
            h->col_schemas_[c].name[TZDB_COL_NAME_MAX - 1u] = '\0';
            const LogicalType lt = TzdbSchemaToLogicalType(h->col_schemas_[c]);
            if (lt.id() == LogicalTypeId::INVALID) {
                err = "tzdb unsupported column logical_type in footer";
                return std::shared_ptr<TzdbTableHandle>();
            }
            h->duckdb_types_.push_back(lt);
            h->col_names_.push_back(std::string(h->col_schemas_[c].name));
        }

        h->stripes_.resize(fh.num_stripes);
        if (fh.num_stripes > 0u) {
            std::memcpy(h->stripes_.data(), fp + pos,
                        static_cast<size_t>(fh.num_stripes) * sizeof(TzdbStripeDesc));
            pos += static_cast<size_t>(fh.num_stripes) * sizeof(TzdbStripeDesc);
        }

        std::vector<TzdbChunkDesc> raw_chunks(fh.num_chunks);
        if (fh.num_chunks > 0u) {
            std::memcpy(raw_chunks.data(), fp + pos,
                        static_cast<size_t>(fh.num_chunks) * sizeof(TzdbChunkDesc));
            pos += static_cast<size_t>(fh.num_chunks) * sizeof(TzdbChunkDesc);
        }
        std::vector<TzdbRgAggStats> raw_agg_stats;
        if (has_agg_stats && fh.num_chunks > 0u) {
            raw_agg_stats.resize(fh.num_chunks);
            std::memcpy(raw_agg_stats.data(), fp + pos,
                        static_cast<size_t>(fh.num_chunks) * sizeof(TzdbRgAggStats));
        }

        uint64_t total_rgs_64 = 0ULL;
        uint64_t stripe_rows_sum = 0ULL;
        for (uint32_t s = 0u; s < fh.num_stripes; ++s) {
            total_rgs_64 += h->stripes_[s].num_rgs_in_stripe;
            stripe_rows_sum += h->stripes_[s].row_count;
        }
        if (total_rgs_64 > 0xFFFFFFFFULL || stripe_rows_sum != fh.total_rows) {
            err = "tzdb stripe row/RG totals inconsistent with superblock";
            return std::shared_ptr<TzdbTableHandle>();
        }
        if (static_cast<uint64_t>(fh.num_cols) * total_rgs_64 !=
            static_cast<uint64_t>(fh.num_chunks)) {
            err = "tzdb chunk count does not equal num_cols * total_rgs";
            return std::shared_ptr<TzdbTableHandle>();
        }

        h->total_rgs_ = static_cast<uint32_t>(total_rgs_64);
        h->is_col_indexed_ = false;
        h->has_agg_stats_ = (has_agg_stats && fh.num_chunks > 0u);
        h->col_chunks_.resize(fh.num_cols);
        if (fh.num_cols > 0u) {
            h->col_chunks_loaded_.reset(new std::atomic<uint8_t>[fh.num_cols]);
        }
        if (h->has_agg_stats_) {
            h->col_agg_stats_.resize(fh.num_cols);
            if (fh.num_cols > 0u) {
                h->col_agg_loaded_.reset(new std::atomic<uint8_t>[fh.num_cols]);
            }
        }
        for (uint32_t c = 0u; c < fh.num_cols; ++c) {
            h->col_chunks_[c].resize(h->total_rgs_);
            if (h->has_agg_stats_) {
                h->col_agg_stats_[c].resize(h->total_rgs_);
            }
        }
        h->col_has_ref_chunks_.assign(fh.num_cols, 0u);
        h->col_compressed_bytes_.assign(fh.num_cols, 0ULL);
        h->rg_row_starts_.resize(h->total_rgs_, 0ULL);
        h->rg_row_counts_.resize(h->total_rgs_, 0u);
        h->rg_stripe_idx_.resize(h->total_rgs_, 0u);

        uint32_t rg_base = 0u;
        for (uint32_t s = 0u; s < fh.num_stripes; ++s) {
            const TzdbStripeDesc &sd = h->stripes_[s];
            const uint64_t expected_chunk_end =
                static_cast<uint64_t>(sd.first_chunk_idx) +
                static_cast<uint64_t>(fh.num_cols) * static_cast<uint64_t>(sd.num_rgs_in_stripe);
            if (expected_chunk_end > fh.num_chunks) {
                err = "tzdb stripe chunk index range out of bounds";
                return std::shared_ptr<TzdbTableHandle>();
            }
            for (uint32_t c = 0u; c < fh.num_cols; ++c) {
                for (uint32_t r = 0u; r < sd.num_rgs_in_stripe; ++r) {
                    const uint32_t raw_idx = sd.first_chunk_idx + c * sd.num_rgs_in_stripe + r;
                    const TzdbChunkDesc &cd = raw_chunks[raw_idx];
                    const uint32_t global_rg = rg_base + r;
                    if (cd.col_idx != c || cd.rg_idx != global_rg) {
                        err = "tzdb chunk descriptor ordering mismatch in footer";
                        return std::shared_ptr<TzdbTableHandle>();
                    }
                    h->col_chunks_[c][global_rg] = cd;
                    h->col_compressed_bytes_[c] += static_cast<uint64_t>(cd.compressed_bytes);
                    if (h->has_agg_stats_) {
                        h->col_agg_stats_[c][global_rg] = raw_agg_stats[raw_idx];
                    }
                    if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA ||
                        cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK) {
                        h->col_has_ref_chunks_[c] = 1u;
                    }
                    if (c == 0u) {
                        h->rg_row_starts_[global_rg] = cd.row_start;
                        h->rg_row_counts_[global_rg] = cd.row_count;
                        h->rg_stripe_idx_[global_rg] = s;
                    }
                }
            }
            rg_base += sd.num_rgs_in_stripe;
        }
        for (uint32_t c = 0u; c < fh.num_cols; ++c) {
            h->col_chunks_loaded_[c].store(1u, std::memory_order_release);
            if (h->has_agg_stats_) {
                h->col_agg_loaded_[c].store(1u, std::memory_order_release);
            }
        }
    }

    // Deterministic 64-bit table identity hash.
    uint64_t th = tzdb_hash_bytes64(reinterpret_cast<const uint8_t *>(h->path_.data()),
                                    static_cast<uint32_t>(h->path_.size()));
    th ^= tzdb_mix64(h->file_size_);
    th ^= tzdb_mix64(static_cast<uint64_t>(h->stat_mtime_sec_) ^
                     (static_cast<uint64_t>(h->stat_mtime_nsec_) << 17u));
    th ^= tzdb_mix64(h->sb_.total_rows);
    th ^= tzdb_mix64(h->sb_.superblock_crc64);
    h->table_hash_ = th ? th : 1ULL;

    return h;
#else
    (void)path;
    err = "tzdb container unsupported on non-POSIX platform";
    return std::shared_ptr<TzdbTableHandle>();
#endif
}

bool TzdbTableHandle::EnsureColumnChunksLoaded(uint32_t col_idx, std::string &err) const {
    if (col_idx >= sb_.num_cols) {
        err = "tzdb column index out of range";
        return false;
    }
    if (col_chunks_loaded_[col_idx].load(std::memory_order_acquire) != 0u) {
        return true;
    }

    std::lock_guard<std::mutex> lk(col_load_mus_[col_idx & (kColLoadLockStripes - 1u)]);
    if (col_chunks_loaded_[col_idx].load(std::memory_order_acquire) != 0u) {
        return true;
    }
    if (total_rgs_ == 0u) {
        col_chunks_[col_idx].clear();
        col_chunks_loaded_[col_idx].store(1u, std::memory_order_release);
        return true;
    }
    if (!is_col_indexed_ || col_idx >= col_footer_entries_.size()) {
        err = "tzdb column chunk metadata unavailable for col " + std::to_string(col_idx);
        return false;
    }

    const TzdbColFooterEntry &ce = col_footer_entries_[col_idx];
    std::vector<TzdbChunkDesc> loaded(total_rgs_);
    if (ce.chunks_outer_codec == TQEX_CODEC_NONE) {
        if (!PreadAll(fd_buffered_, loaded.data(), ce.chunks_compressed_bytes,
                      ce.chunks_file_offset, err)) {
            err = "failed to read tzdb column chunk metadata (col " + std::to_string(col_idx) +
                  "): " + err;
            return false;
        }
    } else {
        std::vector<uint8_t> comp_buf(ce.chunks_compressed_bytes);
        if (!PreadAll(fd_buffered_, comp_buf.data(), comp_buf.size(), ce.chunks_file_offset, err)) {
            err = "failed to read tzdb column chunk metadata (col " + std::to_string(col_idx) +
                  "): " + err;
            return false;
        }
        if (!DecompressTzdbOuterCpuSerial(ce.chunks_outer_codec, comp_buf.data(),
                                          ce.chunks_compressed_bytes,
                                          reinterpret_cast<uint8_t *>(loaded.data()),
                                          ce.chunks_uncompressed_bytes, err)) {
            err = "failed to decompress tzdb column chunk metadata (col " +
                  std::to_string(col_idx) + "): " + err;
            return false;
        }
    }

    for (uint32_t rg = 0u; rg < total_rgs_; ++rg) {
        const TzdbChunkDesc &cd = loaded[rg];
        if (cd.col_idx != col_idx || cd.rg_idx != rg || cd.row_start != rg_row_starts_[rg] ||
            cd.row_count != rg_row_counts_[rg]) {
            err = "tzdb column chunk descriptor invariant mismatch (col " +
                  std::to_string(col_idx) + ", rg " + std::to_string(rg) + ")";
            return false;
        }
    }

    col_chunks_[col_idx].swap(loaded);
    col_chunks_loaded_[col_idx].store(1u, std::memory_order_release);
    return true;
}

void TzdbTableHandle::EnsureColumnChunksLoadedOrThrow(uint32_t col_idx) const {
    std::string err;
    if (!EnsureColumnChunksLoaded(col_idx, err)) {
        throw IOException("%s", err.c_str());
    }
}

bool TzdbTableHandle::EnsureColumnAggStatsLoaded(uint32_t col_idx, std::string &err) const {
    if (!has_agg_stats_) {
        err = "tzdb file does not contain RG aggregate stats";
        return false;
    }
    if (col_idx >= sb_.num_cols) {
        err = "tzdb column index out of range";
        return false;
    }
    if (col_agg_loaded_[col_idx].load(std::memory_order_acquire) != 0u) {
        return true;
    }

    std::lock_guard<std::mutex> lk(col_load_mus_[col_idx & (kColLoadLockStripes - 1u)]);
    if (col_agg_loaded_[col_idx].load(std::memory_order_acquire) != 0u) {
        return true;
    }
    if (total_rgs_ == 0u) {
        col_agg_stats_[col_idx].clear();
        col_agg_loaded_[col_idx].store(1u, std::memory_order_release);
        return true;
    }
    if (!is_col_indexed_ || col_idx >= col_footer_entries_.size()) {
        err = "tzdb column agg stats metadata unavailable for col " + std::to_string(col_idx);
        return false;
    }

    const TzdbColFooterEntry &ce = col_footer_entries_[col_idx];
    std::vector<TzdbRgAggStats> loaded(total_rgs_);
    if (ce.agg_outer_codec == TQEX_CODEC_NONE) {
        if (!PreadAll(fd_buffered_, loaded.data(), ce.agg_compressed_bytes, ce.agg_file_offset,
                      err)) {
            err = "failed to read tzdb column agg stats metadata (col " +
                  std::to_string(col_idx) + "): " + err;
            return false;
        }
    } else {
        std::vector<uint8_t> comp_buf(ce.agg_compressed_bytes);
        if (!PreadAll(fd_buffered_, comp_buf.data(), comp_buf.size(), ce.agg_file_offset, err)) {
            err = "failed to read tzdb column agg stats metadata (col " +
                  std::to_string(col_idx) + "): " + err;
            return false;
        }
        if (!DecompressTzdbOuterCpuSerial(ce.agg_outer_codec, comp_buf.data(),
                                          ce.agg_compressed_bytes,
                                          reinterpret_cast<uint8_t *>(loaded.data()),
                                          ce.agg_uncompressed_bytes, err)) {
            err = "failed to decompress tzdb column agg stats metadata (col " +
                  std::to_string(col_idx) + "): " + err;
            return false;
        }
    }

    col_agg_stats_[col_idx].swap(loaded);
    col_agg_loaded_[col_idx].store(1u, std::memory_order_release);
    return true;
}

void TzdbTableHandle::EnsureColumnAggStatsLoadedOrThrow(uint32_t col_idx) const {
    std::string err;
    if (!EnsureColumnAggStatsLoaded(col_idx, err)) {
        throw IOException("%s", err.c_str());
    }
}

const std::shared_ptr<AsyncIoTransport> &TzdbTableHandle::EnsureTransport() const {
    std::lock_guard<std::mutex> lk(transport_mu_);
    if (!transport_) {
        transport_ = CreateBestAsyncIoTransport(path_);
    }
    return transport_;
}

IoTransportKind TzdbTableHandle::transport_kind() const {
    const std::shared_ptr<AsyncIoTransport> &t = EnsureTransport();
    return t ? t->Kind() : IoTransportKind::PREAD;
}

bool TzdbTableHandle::IsVarcharColumnAllAscii(uint32_t col_idx) const {
    if (col_idx >= num_cols() || col_schemas_[col_idx].logical_type != TZDB_TYPE_VARCHAR) {
        return false;
    }
    for (uint32_t rg = 0u; rg < total_rgs_; ++rg) {
        const TzdbChunkDesc &cd = chunk(col_idx, rg);
        if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL) continue;
        if ((cd.zone_map.reserved[0] & TZDB_ZM_FLAG_ALL_ASCII) == 0u) {
            return false;
        }
    }
    return true;
}

namespace {

// Reads and decompresses ONLY the outer micro-blocks intersecting requested inner byte ranges
// `[start, end)` of a single `.tzdb` chunk (0 format break; works for NONE and framed codecs).
class TzdbOuterChunkSubstreamReader {
public:
    TzdbOuterChunkSubstreamReader()
        : fd_(-1),
          file_size_(0ULL),
          is_framed_(false),
          hdr_total_(0ULL),
          blk0_ready_(false),
          disk_bytes_read_(0ULL) {
        std::memset(&cd_, 0, sizeof(cd_));
    }

    uint64_t disk_bytes_read() const { return disk_bytes_read_; }

    bool Open(int fd_buffered, uint64_t file_size, const TzdbChunkDesc &cd, std::string &err) {
        fd_ = fd_buffered;
        file_size_ = file_size;
        cd_ = cd;
        is_framed_ = false;
        hdr_total_ = 0ULL;
        bdescs_.clear();
        blk_in_start_.clear();
        blk_in_end_.clear();
        probe_buf_.clear();
        blk0_buf_.clear();
        blk0_ready_ = false;
        disk_bytes_read_ = 0ULL;

        if (cd_.compressed_bytes == 0u || cd_.uncompressed_bytes == 0u) {
            return true;
        }
        if (cd_.file_offset > file_size_ ||
            static_cast<uint64_t>(cd_.compressed_bytes) > file_size_ - cd_.file_offset) {
            err = "tzdb substream chunk exceeds file size";
            return false;
        }

        const uint32_t init_probe =
            std::min<uint32_t>(cd_.compressed_bytes,
                               (cd_.outer_codec == TQEX_CODEC_NONE) ? 4096u : 16384u);
        probe_buf_.resize(init_probe);
        if (!PreadAll(fd_, probe_buf_.data(), init_probe, cd_.file_offset, err)) {
            return false;
        }
        disk_bytes_read_ += init_probe;

        if (cd_.outer_codec == TQEX_CODEC_NONE) {
            if (cd_.compressed_bytes != cd_.uncompressed_bytes) {
                err = "tzdb uncompressed chunk size mismatch";
                return false;
            }
            return true;
        }

        is_framed_ = true;
        if (probe_buf_.size() < sizeof(TzdbOuterFrameHeader)) {
            err = "tzdb outer frame header truncated";
            return false;
        }
        TzdbOuterFrameHeader fhdr;
        std::memcpy(&fhdr, probe_buf_.data(), sizeof(fhdr));
        if (fhdr.magic != TZDB_OUTER_FRAME_MAGIC || fhdr.num_blocks == 0u ||
            fhdr.uncompressed_bytes != cd_.uncompressed_bytes) {
            err = "tzdb outer frame header invalid";
            return false;
        }
        hdr_total_ = sizeof(TzdbOuterFrameHeader) +
                     static_cast<uint64_t>(fhdr.num_blocks) * sizeof(TzdbOuterBlockDesc);
        if (hdr_total_ > cd_.compressed_bytes) {
            err = "tzdb outer block descriptor table truncated";
            return false;
        }
        if (probe_buf_.size() < hdr_total_) {
            const size_t prev_sz = probe_buf_.size();
            probe_buf_.resize(static_cast<size_t>(hdr_total_));
            const size_t rem = probe_buf_.size() - prev_sz;
            if (!PreadAll(fd_, probe_buf_.data() + prev_sz, rem, cd_.file_offset + prev_sz, err)) {
                return false;
            }
            disk_bytes_read_ += rem;
        }

        const uint64_t pay_avail = static_cast<uint64_t>(cd_.compressed_bytes) - hdr_total_;
        bdescs_.resize(fhdr.num_blocks);
        blk_in_start_.resize(fhdr.num_blocks);
        blk_in_end_.resize(fhdr.num_blocks);
        uint32_t in_cur = 0u;
        for (uint32_t b = 0u; b < fhdr.num_blocks; ++b) {
            TzdbOuterBlockDesc bd;
            std::memcpy(&bd, probe_buf_.data() + sizeof(fhdr) + static_cast<size_t>(b) * sizeof(bd),
                        sizeof(bd));
            if (static_cast<uint64_t>(bd.payload_offset) > pay_avail ||
                static_cast<uint64_t>(bd.compressed_bytes) > pay_avail - bd.payload_offset ||
                bd.uncompressed_bytes > cd_.uncompressed_bytes - in_cur) {
                err = "tzdb outer block bounds invalid";
                return false;
            }
            bdescs_[b] = bd;
            blk_in_start_[b] = in_cur;
            in_cur += bd.uncompressed_bytes;
            blk_in_end_[b] = in_cur;
        }
        if (in_cur != cd_.uncompressed_bytes) {
            err = "tzdb outer block uncompressed size sum mismatch";
            return false;
        }
        return true;
    }

    bool ReadInnerRange(uint32_t range_start, uint32_t range_end, std::vector<uint8_t> &out,
                        std::string &err) {
        if (range_start > range_end || range_end > cd_.uncompressed_bytes) {
            err = "tzdb substream inner range out of bounds";
            return false;
        }
        const uint32_t want = range_end - range_start;
        out.resize(want);
        if (want == 0u) return true;

        if (!is_framed_) {
            const uint32_t cached = static_cast<uint32_t>(probe_buf_.size());
            uint32_t copied = 0u;
            if (range_start < cached) {
                const uint32_t take = std::min<uint32_t>(range_end, cached) - range_start;
                std::memcpy(out.data(), probe_buf_.data() + range_start, take);
                copied = take;
            }
            if (copied < want) {
                const uint32_t rem = want - copied;
                if (!PreadAll(fd_, out.data() + copied, rem, cd_.file_offset + range_start + copied,
                              err)) {
                    return false;
                }
                disk_bytes_read_ += rem;
            }
            return true;
        }

        // Find contiguous overlapping outer block range [b_lo, b_hi].
        const uint32_t nb = static_cast<uint32_t>(bdescs_.size());
        uint32_t b_lo = nb;
        uint32_t b_hi = 0u;
        for (uint32_t b = 0u; b < nb; ++b) {
            if (blk_in_end_[b] <= range_start) continue;
            if (blk_in_start_[b] >= range_end) break;
            if (b_lo == nb) b_lo = b;
            b_hi = b;
        }
        if (b_lo == nb) {
            err = "tzdb substream range matched zero outer blocks";
            return false;
        }

        // Reuse cached block 0 (header + ends) if already decompressed.
        if (b_lo == 0u && blk0_ready_) {
            const uint32_t is0 = std::max<uint32_t>(range_start, blk_in_start_[0]);
            const uint32_t is1 = std::min<uint32_t>(range_end, blk_in_end_[0]);
            if (is1 > is0) {
                std::memcpy(out.data() + (is0 - range_start),
                            blk0_buf_.data() + (is0 - blk_in_start_[0]), is1 - is0);
            }
            ++b_lo;
            if (b_lo > b_hi) return true;
        }

        // Compute minimal contiguous disk span for blocks [b_lo .. b_hi].
        uint64_t disk_lo = std::numeric_limits<uint64_t>::max();
        uint64_t disk_hi = 0ULL;
        for (uint32_t b = b_lo; b <= b_hi; ++b) {
            const uint64_t lo = hdr_total_ + bdescs_[b].payload_offset;
            const uint64_t hi = lo + bdescs_[b].compressed_bytes;
            if (lo < disk_lo) disk_lo = lo;
            if (hi > disk_hi) disk_hi = hi;
        }

        const uint8_t *comp_base = nullptr;
        uint64_t comp_base_rel = 0ULL;
        std::vector<uint8_t> comp_tmp;
        if (disk_hi <= probe_buf_.size()) {
            comp_base = probe_buf_.data();
            comp_base_rel = 0ULL;
        } else {
            const size_t span_len = static_cast<size_t>(disk_hi - disk_lo);
            comp_tmp.resize(span_len);
            size_t pre = 0u;
            if (disk_lo < probe_buf_.size()) {
                pre = static_cast<size_t>(
                    std::min<uint64_t>(disk_hi, probe_buf_.size()) - disk_lo);
                std::memcpy(comp_tmp.data(), probe_buf_.data() + disk_lo, pre);
            }
            if (pre < span_len) {
                const size_t rem = span_len - pre;
                if (!PreadAll(fd_, comp_tmp.data() + pre, rem, cd_.file_offset + disk_lo + pre,
                              err)) {
                    return false;
                }
                disk_bytes_read_ += rem;
            }
            comp_base = comp_tmp.data();
            comp_base_rel = disk_lo;
        }

        std::vector<uint8_t> blk_tmp;
        for (uint32_t b = b_lo; b <= b_hi; ++b) {
            const TzdbOuterBlockDesc &bd = bdescs_[b];
            const uint8_t *bsrc =
                comp_base + static_cast<size_t>((hdr_total_ + bd.payload_offset) - comp_base_rel);
            const uint8_t *dec_ptr = nullptr;
            if (b == 0u) {
                blk0_buf_.resize(bd.uncompressed_bytes);
                const int32_t rc = FallbackCpuBlockDecompress(
                    static_cast<int32_t>(bd.codec), bsrc, bd.compressed_bytes,
                    blk0_buf_.empty() ? nullptr : blk0_buf_.data(), bd.uncompressed_bytes);
                if (rc != TQEX_CODEC_OK) {
                    err = "tzdb substream block 0 decompress failed (" + std::to_string(rc) + ")";
                    return false;
                }
                blk0_ready_ = true;
                dec_ptr = blk0_buf_.data();
            } else if (bd.codec == TQEX_CODEC_NONE) {
                if (bd.compressed_bytes != bd.uncompressed_bytes) {
                    err = "tzdb substream raw block length mismatch";
                    return false;
                }
                dec_ptr = bsrc;
            } else {
                blk_tmp.resize(bd.uncompressed_bytes);
                const int32_t rc = FallbackCpuBlockDecompress(
                    static_cast<int32_t>(bd.codec), bsrc, bd.compressed_bytes,
                    blk_tmp.empty() ? nullptr : blk_tmp.data(), bd.uncompressed_bytes);
                if (rc != TQEX_CODEC_OK) {
                    err = "tzdb substream block decompress failed (" + std::to_string(rc) + ")";
                    return false;
                }
                dec_ptr = blk_tmp.data();
            }
            const uint32_t is0 = std::max<uint32_t>(range_start, blk_in_start_[b]);
            const uint32_t is1 = std::min<uint32_t>(range_end, blk_in_end_[b]);
            if (is1 > is0) {
                std::memcpy(out.data() + (is0 - range_start), dec_ptr + (is0 - blk_in_start_[b]),
                            is1 - is0);
            }
        }
        return true;
    }

private:
    int fd_;
    uint64_t file_size_;
    TzdbChunkDesc cd_;
    bool is_framed_;
    uint64_t hdr_total_;
    std::vector<TzdbOuterBlockDesc> bdescs_;
    std::vector<uint32_t> blk_in_start_;
    std::vector<uint32_t> blk_in_end_;
    std::vector<uint8_t> probe_buf_;
    std::vector<uint8_t> blk0_buf_;
    bool blk0_ready_;
    uint64_t disk_bytes_read_;
};

} // namespace

bool TzdbTableHandle::ReadVarcharDictEntriesCpu(uint32_t col_idx, const uint32_t *rg_ids,
                                                uint32_t num_rgs,
                                                std::vector<uint32_t> &out_offsets,
                                                std::vector<uint8_t> &out_bytes,
                                                uint64_t &out_non_null_rows,
                                                bool &out_used_dict_only, std::string &err,
                                                uint64_t *out_disk_bytes_read) const {
    out_offsets.assign(1u, 0u);
    out_bytes.clear();
    out_non_null_rows = 0ULL;
    out_used_dict_only = false;
    if (out_disk_bytes_read) *out_disk_bytes_read = 0ULL;

    if (col_idx >= num_cols() || col_schemas_[col_idx].logical_type != TZDB_TYPE_VARCHAR) {
        err = "ReadVarcharDictEntriesCpu: invalid VARCHAR column index";
        return false;
    }
    const uint32_t eff_n = (rg_ids == nullptr) ? total_rgs_ : num_rgs;
    if (eff_n == 0u) {
        out_used_dict_only = true;
        return true;
    }
    if (!EnsureColumnChunksLoaded(col_idx, err)) {
        return false;
    }

    // Zero-I/O metadata pre-check: ensure every requested RG is dictionary/constant/all-null
    // and total dictionary payload fits in 32-bit offsets.
    uint64_t est_bytes = 0ULL;
    uint64_t est_entries = 0ULL;
    for (uint32_t i = 0u; i < eff_n; ++i) {
        const uint32_t rg = rg_ids ? rg_ids[i] : i;
        if (rg >= total_rgs_) {
            err = "ReadVarcharDictEntriesCpu: RG index out of range";
            return false;
        }
        const TzdbChunkDesc &cd = chunk(col_idx, rg);
        if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL) {
            continue;
        }
        if (cd.zone_map.null_count > cd.row_count) {
            return true;
        }
        if (cd.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
            if (cd.zone_map.null_count < cd.row_count) {
                est_entries += 1ULL;
                est_bytes += cd.extra_u32_1;
            }
        } else if (cd.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
            if (cd.extra_u32_0 > 1u) {
                est_entries += static_cast<uint64_t>(cd.extra_u32_0 - 1u);
                est_bytes += cd.extra_u32_1;
            }
        } else {
            return true;
        }
        if (est_bytes > 0xFFFFFFFFULL) {
            return true;
        }
    }

    struct RgDictResult {
        std::vector<uint32_t> lens;
        std::vector<uint8_t> bytes;
        uint64_t non_null_rows;
        uint64_t disk_read;
        RgDictResult() : non_null_rows(0ULL), disk_read(0ULL) {}
    };
    std::vector<RgDictResult> results(eff_n);
    std::atomic<bool> failed(false);
    std::atomic<bool> fallback(false);
    std::mutex err_mu;
    std::string first_err;

    auto worker = [&](size_t i) {
        if (failed.load(std::memory_order_acquire) || fallback.load(std::memory_order_acquire)) {
            return;
        }
        const uint32_t rg = rg_ids ? rg_ids[i] : static_cast<uint32_t>(i);
        const TzdbChunkDesc &cd = chunk(col_idx, rg);
        if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL) {
            return;
        }
        RgDictResult &res = results[i];
        res.non_null_rows = static_cast<uint64_t>(cd.row_count) - cd.zone_map.null_count;
        if (res.non_null_rows == 0ULL) {
            return;
        }

        std::string lerr;
        TzdbOuterChunkSubstreamReader reader;
        if (!reader.Open(fd_buffered_, file_size_, cd, lerr)) {
            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> lk(err_mu);
                first_err = lerr;
            }
            return;
        }

        if (cd.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
            std::vector<uint8_t> hdr_buf;
            if (!reader.ReadInnerRange(0u, static_cast<uint32_t>(sizeof(TzdbInnerVarcharConstHeader)),
                                       hdr_buf, lerr)) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = lerr;
                }
                return;
            }
            TzdbInnerVarcharConstHeader chdr;
            std::memcpy(&chdr, hdr_buf.data(), sizeof(chdr));
            if (chdr.num_rows != cd.row_count ||
                sizeof(chdr) + static_cast<uint64_t>(chdr.str_len) > cd.uncompressed_bytes) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = "ReadVarcharDictEntriesCpu: invalid VARCHAR_CONSTANT header";
                }
                return;
            }
            res.lens.push_back(chdr.str_len);
            if (chdr.str_len > 0u) {
                if (!reader.ReadInnerRange(static_cast<uint32_t>(sizeof(chdr)),
                                           static_cast<uint32_t>(sizeof(chdr)) + chdr.str_len,
                                           res.bytes, lerr)) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = lerr;
                    }
                    return;
                }
            }
            res.disk_read = reader.disk_bytes_read();
            return;
        }

        // TZDB_INNER_VARCHAR_DICT_SUBSTREAM: read ONLY substream 0 + substream 1 (skip codes!).
        std::vector<uint8_t> sh_buf;
        if (!reader.ReadInnerRange(0u,
                                   static_cast<uint32_t>(sizeof(TzdbInnerVarcharDictSubstreamHeader)),
                                   sh_buf, lerr)) {
            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> lk(err_mu);
                first_err = lerr;
            }
            return;
        }
        TzdbInnerVarcharDictSubstreamHeader sh;
        std::memcpy(&sh, sh_buf.data(), sizeof(sh));
        const uint64_t codes_bytes =
            static_cast<uint64_t>(sh.code_bytes) * static_cast<uint64_t>(cd.row_count);
        if (sh.num_rows != cd.row_count || sh.dict_entries == 0u ||
            sh.code_bytes < 1u || sh.code_bytes > 3u) {
            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> lk(err_mu);
                first_err = "ReadVarcharDictEntriesCpu: invalid VARCHAR_DICT_SUBSTREAM header";
            }
            return;
        }
        if (sh.dict_entries <= 1u) {
            res.disk_read = reader.disk_bytes_read();
            return;
        }

        const uint64_t off_bytes =
            sizeof(sh) + tzdb_align_up_u64(sh.ends_bytes, 8u);
        const uint64_t payload_len =
            (sh.ends_mode == 2u) ? static_cast<uint64_t>(sh.fc_stream_bytes)
                                 : static_cast<uint64_t>(sh.total_dict_bytes);
        const uint64_t off_codes = off_bytes + tzdb_align_up_u64(payload_len, 8u);
        if (off_codes + codes_bytes > cd.uncompressed_bytes) {
            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> lk(err_mu);
                first_err = "ReadVarcharDictEntriesCpu: substream offsets out of bounds";
            }
            return;
        }

        std::vector<uint8_t> sub01;
        if (!reader.ReadInnerRange(0u, static_cast<uint32_t>(off_codes), sub01, lerr)) {
            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> lk(err_mu);
                first_err = lerr;
            }
            return;
        }
        res.disk_read = reader.disk_bytes_read();

        const uint8_t *in = sub01.data();
        const size_t off_ends = sizeof(sh);
        const uint32_t num_u = sh.dict_entries - 1u;
        res.lens.resize(num_u);

        if (sh.ends_mode == 2u) {
            const uint32_t ng =
                (sh.dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) / TZDB_FC_RESTART_INTERVAL;
            if (sh.bytes_backwards != 2u || sh.ends_bytes != ng * 8u) {
                fallback.store(true, std::memory_order_release);
                return;
            }
            res.bytes.resize(sh.total_dict_bytes);
            const size_t off_ro = off_ends;
            const size_t off_roo = off_ro + static_cast<size_t>(ng) * 4u;
            const uint8_t *fc = in + off_bytes;
            for (uint32_t g = 0u; g < ng; ++g) {
                const uint32_t e_begin = g * TZDB_FC_RESTART_INTERVAL;
                const uint32_t e_end =
                    std::min<uint32_t>(e_begin + TZDB_FC_RESTART_INTERVAL, sh.dict_entries);
                uint32_t fpos = tzdb_read_u32_le(in + off_ro + static_cast<size_t>(g) * 4u);
                uint32_t opos = tzdb_read_u32_le(in + off_roo + static_cast<size_t>(g) * 4u);
                if (fpos > sh.fc_stream_bytes || opos > sh.total_dict_bytes) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = "ReadVarcharDictEntriesCpu: corrupt FC restart offset";
                    }
                    return;
                }
                uint32_t prev_off = 0u;
                uint32_t prev_len = 0u;
                for (uint32_t e = e_begin; e < e_end; ++e) {
                    if (fpos + 2u > sh.fc_stream_bytes) {
                        if (!failed.exchange(true, std::memory_order_acq_rel)) {
                            std::lock_guard<std::mutex> lk(err_mu);
                            first_err = "ReadVarcharDictEntriesCpu: truncated FC entry";
                        }
                        return;
                    }
                    const uint32_t lcp = fc[fpos++];
                    uint32_t slen = fc[fpos++];
                    if (slen == 255u) {
                        if (fpos + 4u > sh.fc_stream_bytes) {
                            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                                std::lock_guard<std::mutex> lk(err_mu);
                                first_err = "ReadVarcharDictEntriesCpu: truncated FC long len";
                            }
                            return;
                        }
                        slen = tzdb_read_u32_le(fc + fpos);
                        fpos += 4u;
                    }
                    if (lcp > prev_len || slen > sh.fc_stream_bytes - fpos) {
                        if (!failed.exchange(true, std::memory_order_acq_rel)) {
                            std::lock_guard<std::mutex> lk(err_mu);
                            first_err = "ReadVarcharDictEntriesCpu: corrupt FC entry len";
                        }
                        return;
                    }
                    const uint32_t flen = lcp + slen;
                    if (flen > sh.total_dict_bytes - opos) {
                        if (!failed.exchange(true, std::memory_order_acq_rel)) {
                            std::lock_guard<std::mutex> lk(err_mu);
                            first_err = "ReadVarcharDictEntriesCpu: FC output overflow";
                        }
                        return;
                    }
                    if (lcp > 0u) {
                        std::memcpy(res.bytes.data() + opos, res.bytes.data() + prev_off, lcp);
                    }
                    if (slen > 0u) {
                        std::memcpy(res.bytes.data() + opos + lcp, fc + fpos, slen);
                    }
                    if (e >= 1u) res.lens[e - 1u] = flen;
                    prev_off = opos;
                    prev_len = flen;
                    fpos += slen;
                    opos += flen;
                }
            }
            return;
        }

        const uint32_t exp_ends_bytes =
            (sh.ends_mode == 1u) ? (sh.dict_entries * 2u) : (sh.dict_entries * 4u);
        if ((sh.ends_mode != 0u && sh.ends_mode != 1u) || sh.ends_bytes != exp_ends_bytes) {
            fallback.store(true, std::memory_order_release);
            return;
        }
        const uint8_t *db = in + off_bytes;
        res.bytes.resize(sh.total_dict_bytes);
        uint32_t out_pos = 0u;
        uint32_t prev_end = 0u;
        for (uint32_t e = 1u; e < sh.dict_entries; ++e) {
            uint32_t dlen = 0u;
            uint32_t e1 = 0u;
            if (sh.ends_mode == 1u) {
                dlen = static_cast<uint32_t>(ReadU16Le(in + off_ends + static_cast<size_t>(e) * 2u));
                e1 = prev_end + dlen;
            } else {
                e1 = tzdb_read_u32_le(in + off_ends + static_cast<size_t>(e) * 4u);
                if (e1 < prev_end) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = "ReadVarcharDictEntriesCpu: non-monotonic dict_ends";
                    }
                    return;
                }
                dlen = e1 - prev_end;
            }
            if (e1 > sh.total_dict_bytes) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = "ReadVarcharDictEntriesCpu: dict_ends exceeds total_dict_bytes";
                }
                return;
            }
            res.lens[e - 1u] = dlen;
            if (dlen > 0u) {
                const uint8_t *sp =
                    (sh.bytes_backwards != 0u) ? (db + (sh.total_dict_bytes - e1)) : (db + prev_end);
                std::memcpy(res.bytes.data() + out_pos, sp, dlen);
                out_pos += dlen;
            }
            prev_end = e1;
        }
        res.bytes.resize(out_pos);
    };

    if (eff_n < 2u) {
        for (size_t i = 0u; i < eff_n; ++i) worker(i);
    } else {
        TzdbDecompPool().ParallelFor(eff_n, worker);
    }
    if (failed.load(std::memory_order_acquire)) {
        err = first_err;
        return false;
    }
    if (fallback.load(std::memory_order_acquire)) {
        return true;
    }

    uint64_t total_entries = 0ULL;
    uint64_t total_bytes = 0ULL;
    uint64_t total_nn = 0ULL;
    uint64_t total_disk = 0ULL;
    for (uint32_t i = 0u; i < eff_n; ++i) {
        total_entries += results[i].lens.size();
        total_bytes += results[i].bytes.size();
        total_nn += results[i].non_null_rows;
        total_disk += results[i].disk_read;
    }
    if (total_bytes > 0xFFFFFFFFULL) {
        return true;
    }

    out_offsets.resize(static_cast<size_t>(total_entries) + 1u);
    out_bytes.resize(static_cast<size_t>(total_bytes));
    out_offsets[0] = 0u;
    size_t ent_cur = 0u;
    uint32_t byte_cur = 0u;
    for (uint32_t i = 0u; i < eff_n; ++i) {
        const RgDictResult &res = results[i];
        if (!res.bytes.empty()) {
            std::memcpy(out_bytes.data() + byte_cur, res.bytes.data(), res.bytes.size());
        }
        for (size_t k = 0u; k < res.lens.size(); ++k) {
            byte_cur += res.lens[k];
            out_offsets[++ent_cur] = byte_cur;
        }
    }
    out_non_null_rows = total_nn;
    if (out_disk_bytes_read) *out_disk_bytes_read = total_disk;
    out_used_dict_only = true;
    return true;
}

bool TzdbTableHandle::ReadVarcharDictLensAndCodesForRgs(
    uint32_t col_idx, const uint32_t *rg_ids, uint32_t num_rgs,
    std::vector<TzdbVarcharRgLenCodes> &out_rgs, bool &out_used_substream_only, std::string &err,
    uint64_t *out_disk_bytes_read, bool utf8_char_lengths) const {
    out_rgs.clear();
    out_used_substream_only = false;
    if (out_disk_bytes_read) *out_disk_bytes_read = 0ULL;

    if (col_idx >= num_cols() || col_schemas_[col_idx].logical_type != TZDB_TYPE_VARCHAR) {
        err = "ReadVarcharDictLensAndCodesForRgs: invalid VARCHAR column index";
        return false;
    }
    const uint32_t eff_n = (rg_ids == nullptr) ? total_rgs_ : num_rgs;
    if (eff_n == 0u) {
        out_used_substream_only = true;
        return true;
    }
    if (!EnsureColumnChunksLoaded(col_idx, err)) {
        return false;
    }

    // Zero-I/O metadata pre-check.
    for (uint32_t i = 0u; i < eff_n; ++i) {
        const uint32_t rg = rg_ids ? rg_ids[i] : i;
        if (rg >= total_rgs_) {
            err = "ReadVarcharDictLensAndCodesForRgs: RG index out of range";
            return false;
        }
        const TzdbChunkDesc &cd = chunk(col_idx, rg);
        if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL) {
            continue;
        }
        if (cd.inner_codec != TZDB_INNER_VARCHAR_DICT_SUBSTREAM &&
            cd.inner_codec != TZDB_INNER_VARCHAR_CONSTANT) {
            return true;
        }
    }

    out_rgs.resize(eff_n);
    std::vector<uint64_t> disk_reads(eff_n, 0ULL);
    std::atomic<bool> failed(false);
    std::atomic<bool> fallback(false);
    std::mutex err_mu;
    std::string first_err;

    auto worker = [&](size_t i) {
        if (failed.load(std::memory_order_acquire) || fallback.load(std::memory_order_acquire)) {
            return;
        }
        const uint32_t rg = rg_ids ? rg_ids[i] : static_cast<uint32_t>(i);
        const TzdbChunkDesc &cd = chunk(col_idx, rg);
        TzdbVarcharRgLenCodes &out = out_rgs[i];
        out.rg_idx = rg;
        out.row_count = cd.row_count;
        out.all_ascii = IsVarcharRgAllAscii(col_idx, rg) ? 1u : 0u;

        if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL) {
            out.dict_entries = 1u;
            out.empty_code = TZDB_NO_EMPTY_CODE;
            out.has_null = (cd.row_count > 0u) ? 1u : 0u;
            out.code_bytes = 1u;
            out.all_ascii = 1u;
            out.dict_lens.assign(1u, 0u);
            out.codes.assign(cd.row_count, 0u);
            if (cd.row_count > 0u) {
                out.valid_bits.assign((cd.row_count + 63u) / 64u, 0ULL);
            }
            return;
        }

        std::string lerr;
        TzdbOuterChunkSubstreamReader reader;
        if (!reader.Open(fd_buffered_, file_size_, cd, lerr)) {
            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> lk(err_mu);
                first_err = lerr;
            }
            return;
        }

        if (cd.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
            std::vector<uint8_t> hdr_buf;
            if (!reader.ReadInnerRange(0u, static_cast<uint32_t>(sizeof(TzdbInnerVarcharConstHeader)),
                                       hdr_buf, lerr)) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = lerr;
                }
                return;
            }
            TzdbInnerVarcharConstHeader chdr;
            std::memcpy(&chdr, hdr_buf.data(), sizeof(chdr));
            const uint32_t vbytes =
                (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(cd.row_count) : 0u;
            if (chdr.num_rows != cd.row_count ||
                sizeof(chdr) + static_cast<uint64_t>(chdr.str_len) + vbytes >
                    cd.uncompressed_bytes) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = "ReadVarcharDictLensAndCodesForRgs: invalid VARCHAR_CONSTANT header";
                }
                return;
            }
            out.dict_entries = 2u;
            out.dict_lens.resize(2u);
            out.dict_lens[0] = 0u;
            uint32_t const_len = chdr.str_len;
            if (utf8_char_lengths && !out.all_ascii && chdr.str_len > 0u) {
                std::vector<uint8_t> sbuf;
                if (!reader.ReadInnerRange(
                        static_cast<uint32_t>(sizeof(chdr)),
                        static_cast<uint32_t>(sizeof(chdr) + chdr.str_len), sbuf, lerr)) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = lerr;
                    }
                    return;
                }
                uint32_t cp = 0u;
                for (uint32_t k = 0u; k < chdr.str_len; ++k) {
                    cp += ((sbuf[k] & 0xC0u) != 0x80u) ? 1u : 0u;
                }
                const_len = cp;
            }
            out.dict_lens[1] = const_len;
            out.empty_code = (chdr.str_len == 0u) ? 1u : TZDB_NO_EMPTY_CODE;
            out.code_bytes = 1u;
            out.codes.resize(cd.row_count);
            if (vbytes == 0u) {
                out.has_null = 0u;
                std::fill(out.codes.begin(), out.codes.end(), 1u);
            } else {
                std::vector<uint8_t> vbuf;
                if (!reader.ReadInnerRange(cd.uncompressed_bytes - vbytes, cd.uncompressed_bytes,
                                           vbuf, lerr)) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = lerr;
                    }
                    return;
                }
                out.has_null = 1u;
                out.valid_bits.resize((cd.row_count + 63u) / 64u, 0ULL);
                std::memcpy(out.valid_bits.data(), vbuf.data(), vbytes);
                for (uint32_t r = 0u; r < cd.row_count; ++r) {
                    out.codes[r] = BitValid(out.valid_bits.data(), r) ? 1u : 0u;
                }
            }
            disk_reads[i] = reader.disk_bytes_read();
            return;
        }

        // TZDB_INNER_VARCHAR_DICT_SUBSTREAM: read ONLY substream 0 (hdr+ends) + substream 2 (codes),
        // skipping 100% of substream 1 (dict_bytes)!
        std::vector<uint8_t> sh_buf;
        if (!reader.ReadInnerRange(0u,
                                   static_cast<uint32_t>(sizeof(TzdbInnerVarcharDictSubstreamHeader)),
                                   sh_buf, lerr)) {
            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> lk(err_mu);
                first_err = lerr;
            }
            return;
        }
        TzdbInnerVarcharDictSubstreamHeader sh;
        std::memcpy(&sh, sh_buf.data(), sizeof(sh));
        if (sh.num_rows != cd.row_count || sh.dict_entries == 0u ||
            sh.code_bytes < 1u || sh.code_bytes > 3u) {
            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> lk(err_mu);
                first_err = "ReadVarcharDictLensAndCodesForRgs: invalid dict substream header";
            }
            return;
        }
        if (sh.ends_mode != 0u && sh.ends_mode != 1u) {
            // Legacy Front-Coded dict (ends_mode == 2) stores lengths inside fc_stream -> fallback.
            fallback.store(true, std::memory_order_release);
            return;
        }
        const uint32_t exp_ends_bytes =
            (sh.ends_mode == 1u) ? (sh.dict_entries * 2u) : (sh.dict_entries * 4u);
        const uint64_t off_bytes = sizeof(sh) + tzdb_align_up_u64(sh.ends_bytes, 8u);
        const uint64_t off_codes = off_bytes + tzdb_align_up_u64(sh.total_dict_bytes, 8u);
        const uint64_t codes_bytes =
            static_cast<uint64_t>(sh.code_bytes) * static_cast<uint64_t>(cd.row_count);
        if (sh.ends_bytes != exp_ends_bytes || off_codes + codes_bytes > cd.uncompressed_bytes) {
            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> lk(err_mu);
                first_err = "ReadVarcharDictLensAndCodesForRgs: substream offsets out of bounds";
            }
            return;
        }

        // Substream 0: [0 .. off_bytes) (reuses cached block 0 when it fits in block 0!).
        std::vector<uint8_t> sub0;
        if (!reader.ReadInnerRange(0u, static_cast<uint32_t>(off_bytes), sub0, lerr)) {
            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> lk(err_mu);
                first_err = lerr;
            }
            return;
        }

        // Substream 2: [off_codes .. off_codes + codes_bytes) — dict_bytes untouched for ASCII RGs!
        std::vector<uint8_t> sub2;
        if (!reader.ReadInnerRange(static_cast<uint32_t>(off_codes),
                                   static_cast<uint32_t>(off_codes + codes_bytes), sub2, lerr)) {
            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> lk(err_mu);
                first_err = lerr;
            }
            return;
        }

        // For non-ASCII RGs when UTF-8 character lengths are requested, read dict_bytes ONLY for
        // this RG and count non-continuation bytes once per unique dictionary entry.
        std::vector<uint8_t> sub1;
        const bool need_utf8_dict_scan =
            utf8_char_lengths && (out.all_ascii == 0u) && (sh.total_dict_bytes > 0u);
        if (need_utf8_dict_scan) {
            if (!reader.ReadInnerRange(
                    static_cast<uint32_t>(off_bytes),
                    static_cast<uint32_t>(off_bytes + sh.total_dict_bytes), sub1, lerr)) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = lerr;
                }
                return;
            }
        }
        disk_reads[i] = reader.disk_bytes_read();

        out.dict_entries = sh.dict_entries;
        out.empty_code = sh.empty_code;
        out.has_null = sh.has_null;
        out.code_bytes = static_cast<uint8_t>(sh.code_bytes);
        out.dict_lens.resize(sh.dict_entries);
        out.dict_lens[0] = 0u;
        const uint8_t *ends_p = sub0.data() + sizeof(sh);
        if (sh.ends_mode == 1u) {
            uint32_t byte_cursor = 0u;
            for (uint32_t e = 1u; e < sh.dict_entries; ++e) {
                const uint32_t blen =
                    static_cast<uint32_t>(ReadU16Le(ends_p + static_cast<size_t>(e) * 2u));
                if (need_utf8_dict_scan) {
                    const uint32_t e1 = byte_cursor + blen;
                    if (e1 > sh.total_dict_bytes) {
                        if (!failed.exchange(true, std::memory_order_acq_rel)) {
                            std::lock_guard<std::mutex> lk(err_mu);
                            first_err = "ReadVarcharDictLensAndCodesForRgs: dict_lens exceeds dict_bytes";
                        }
                        return;
                    }
                    const uint8_t *sp = (sh.bytes_backwards != 0u)
                                            ? (sub1.data() + (sh.total_dict_bytes - e1))
                                            : (sub1.data() + byte_cursor);
                    uint32_t cp = 0u;
                    for (uint32_t k = 0u; k < blen; ++k) {
                        cp += ((sp[k] & 0xC0u) != 0x80u) ? 1u : 0u;
                    }
                    out.dict_lens[e] = cp;
                    byte_cursor = e1;
                } else {
                    out.dict_lens[e] = blen;
                }
            }
        } else {
            uint32_t prev = tzdb_read_u32_le(ends_p);
            if (prev != 0u) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = "ReadVarcharDictLensAndCodesForRgs: dict_ends[0] != 0";
                }
                return;
            }
            for (uint32_t e = 1u; e < sh.dict_entries; ++e) {
                const uint32_t cur = tzdb_read_u32_le(ends_p + static_cast<size_t>(e) * 4u);
                if (cur < prev || cur > sh.total_dict_bytes) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = "ReadVarcharDictLensAndCodesForRgs: corrupt dict_ends";
                    }
                    return;
                }
                const uint32_t blen = cur - prev;
                if (need_utf8_dict_scan) {
                    const uint8_t *sp = (sh.bytes_backwards != 0u)
                                            ? (sub1.data() + (sh.total_dict_bytes - cur))
                                            : (sub1.data() + prev);
                    uint32_t cp = 0u;
                    for (uint32_t k = 0u; k < blen; ++k) {
                        cp += ((sp[k] & 0xC0u) != 0x80u) ? 1u : 0u;
                    }
                    out.dict_lens[e] = cp;
                } else {
                    out.dict_lens[e] = blen;
                }
                prev = cur;
            }
        }

        const uint32_t n = cd.row_count;
        out.codes.resize(n);
        const uint8_t *cp = sub2.data();
        if (sh.code_bytes == 1u) {
            for (uint32_t r = 0u; r < n; ++r) {
                const uint32_t c = static_cast<uint32_t>(cp[r]);
                if (c >= sh.dict_entries) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = "ReadVarcharDictLensAndCodesForRgs: code out of range";
                    }
                    return;
                }
                out.codes[r] = c;
            }
        } else if (sh.code_bytes == 2u) {
            const uint8_t *p1 = cp + n;
            for (uint32_t r = 0u; r < n; ++r) {
                const uint32_t c =
                    static_cast<uint32_t>(cp[r]) | (static_cast<uint32_t>(p1[r]) << 8u);
                if (c >= sh.dict_entries) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = "ReadVarcharDictLensAndCodesForRgs: code out of range";
                    }
                    return;
                }
                out.codes[r] = c;
            }
        } else {
            const uint8_t *p1 = cp + n;
            const uint8_t *p2 = cp + static_cast<size_t>(n) * 2u;
            for (uint32_t r = 0u; r < n; ++r) {
                const uint32_t c = static_cast<uint32_t>(cp[r]) |
                                   (static_cast<uint32_t>(p1[r]) << 8u) |
                                   (static_cast<uint32_t>(p2[r]) << 16u);
                if (c >= sh.dict_entries) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = "ReadVarcharDictLensAndCodesForRgs: code out of range";
                    }
                    return;
                }
                out.codes[r] = c;
            }
        }

        if (sh.has_null != 0u) {
            out.valid_bits.assign((n + 63u) / 64u, 0ULL);
            for (uint32_t r = 0u; r < n; ++r) {
                if (out.codes[r] != 0u) {
                    out.valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                }
            }
        }
    };

    if (eff_n < 2u) {
        for (size_t i = 0u; i < eff_n; ++i) worker(i);
    } else {
        TzdbDecompPool().ParallelFor(eff_n, worker);
    }
    if (failed.load(std::memory_order_acquire)) {
        out_rgs.clear();
        err = first_err;
        return false;
    }
    if (fallback.load(std::memory_order_acquire)) {
        out_rgs.clear();
        return true;
    }

    if (out_disk_bytes_read) {
        uint64_t sum_disk = 0ULL;
        for (uint32_t i = 0u; i < eff_n; ++i) sum_disk += disk_reads[i];
        *out_disk_bytes_read = sum_disk;
    }
    out_used_substream_only = true;
    return true;
}

bool TzdbTableHandle::ReadVarcharLengthsOnlyCpu(uint32_t col_idx, const uint32_t *rg_ids,
                                                uint32_t num_rgs,
                                                std::vector<uint32_t> &out_lengths,
                                                std::vector<uint64_t> &out_valid_bits,
                                                bool &out_used_len_only, std::string &err,
                                                uint64_t *out_disk_bytes_read) const {
    out_lengths.clear();
    out_valid_bits.clear();
    out_used_len_only = false;

    std::vector<TzdbVarcharRgLenCodes> rgs;
    if (!ReadVarcharDictLensAndCodesForRgs(col_idx, rg_ids, num_rgs, rgs, out_used_len_only, err,
                                           out_disk_bytes_read)) {
        return false;
    }
    if (!out_used_len_only) {
        return true;
    }

    uint64_t total_rows = 0ULL;
    bool any_null = false;
    for (size_t i = 0u; i < rgs.size(); ++i) {
        total_rows += rgs[i].row_count;
        if (rgs[i].has_null != 0u) any_null = true;
    }

    out_lengths.resize(static_cast<size_t>(total_rows), 0u);
    if (any_null && total_rows > 0ULL) {
        out_valid_bits.assign(static_cast<size_t>((total_rows + 63ULL) / 64ULL), 0ULL);
    }

    uint64_t dst_row = 0ULL;
    for (size_t i = 0u; i < rgs.size(); ++i) {
        const TzdbVarcharRgLenCodes &rg = rgs[i];
        const uint32_t n = rg.row_count;
        const uint32_t *dlens = rg.dict_lens.data();
        const uint32_t *codes = rg.codes.data();
        if (!any_null) {
            for (uint32_t r = 0u; r < n; ++r) {
                out_lengths[static_cast<size_t>(dst_row + r)] = dlens[codes[r]];
            }
        } else {
            for (uint32_t r = 0u; r < n; ++r) {
                const uint32_t code = codes[r];
                const uint64_t gr = dst_row + r;
                if (code != 0u) {
                    out_lengths[static_cast<size_t>(gr)] = dlens[code];
                    out_valid_bits[static_cast<size_t>(gr >> 6u)] |= (1ULL << (gr & 63u));
                } else {
                    out_lengths[static_cast<size_t>(gr)] = 0u;
                }
            }
        }
        dst_row += n;
    }
    return true;
}

bool TzdbTableHandle::ReadFixedRleUniqueValuesCpu(uint32_t col_idx, const uint32_t *rg_ids,
                                                  uint32_t num_rgs, std::vector<int64_t> &out_vals,
                                                  bool &out_all_rle, std::string &err) const {
    out_vals.clear();
    out_all_rle = true;
    if (col_idx >= num_cols()) {
        err = "ReadFixedRleUniqueValuesCpu: column index out of range";
        return false;
    }
    const TzdbColSchema &sc = col_schemas_[col_idx];
    const uint32_t eb = sc.type_width;
    if (sc.logical_type == TZDB_TYPE_VARCHAR || IsTzdbFixedFloating(sc.logical_type) ||
        (eb != 1u && eb != 2u && eb != 4u && eb != 8u)) {
        err = "ReadFixedRleUniqueValuesCpu: requires 1/2/4/8-byte non-floating fixed column";
        return false;
    }
    const uint32_t eff_n = (rg_ids == nullptr) ? total_rgs_ : num_rgs;
    if (eff_n == 0u) {
        return true;
    }
    if (!EnsureColumnChunksLoaded(col_idx, err)) {
        return false;
    }
    for (uint32_t i = 0u; i < eff_n; ++i) {
        const uint32_t rg = rg_ids ? rg_ids[i] : i;
        if (rg >= total_rgs_) {
            err = "ReadFixedRleUniqueValuesCpu: RG index out of range";
            return false;
        }
    }

    const bool is_signed = IsTzdbFixedSigned(sc.logical_type);
    std::vector<std::vector<int64_t>> per_rg(eff_n);
    std::atomic<bool> all_rle(true);
    std::atomic<bool> failed(false);
    std::mutex err_mu;
    std::string first_err;

    auto worker = [&](size_t i) {
        if (failed.load(std::memory_order_acquire)) return;
        const uint32_t rg = rg_ids ? rg_ids[i] : static_cast<uint32_t>(i);
        const TzdbChunkDesc &cd = chunk(col_idx, rg);
        if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL) {
            return;
        }
        std::vector<int64_t> &dst = per_rg[i];

        if (cd.inner_codec == TZDB_INNER_CONSTANT && cd.zone_map.has_min_max &&
            cd.zone_map.null_count < cd.row_count) {
            dst.push_back(cd.zone_map.min_i64);
            return;
        }

        std::string lerr;
        if (cd.inner_codec == TZDB_INNER_RLE) {
            TzdbOuterChunkSubstreamReader reader;
            if (!reader.Open(fd_buffered_, file_size_, cd, lerr)) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = lerr;
                }
                return;
            }
            std::vector<uint8_t> hdr_buf;
            if (!reader.ReadInnerRange(0u, static_cast<uint32_t>(sizeof(TzdbInnerRleHeader)),
                                       hdr_buf, lerr)) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = lerr;
                }
                return;
            }
            TzdbInnerRleHeader hdr;
            std::memcpy(&hdr, hdr_buf.data(), sizeof(hdr));
            const uint32_t vals_padded = tzdb_align_up_u32(hdr.num_runs * eb, 4u);
            const uint32_t vbytes =
                (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(cd.row_count) : 0u;
            const uint64_t need =
                sizeof(hdr) + vals_padded + static_cast<uint64_t>(hdr.num_runs) * 4ULL + vbytes;
            if (hdr.num_runs == 0u || hdr.num_rows != cd.row_count || hdr.elem_bytes != eb ||
                need > cd.uncompressed_bytes) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = "ReadFixedRleUniqueValuesCpu: corrupt RLE header";
                }
                return;
            }
            if (cd.validity_mode == TZDB_VAL_ALL_VALID) {
                // Non-null RLE: read ONLY substream 0 (hdr + run_vals), skipping run_lens!
                std::vector<uint8_t> sub0;
                if (!reader.ReadInnerRange(0u, static_cast<uint32_t>(sizeof(hdr)) + vals_padded,
                                           sub0, lerr)) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = lerr;
                    }
                    return;
                }
                const uint8_t *rv = sub0.data() + sizeof(hdr);
                dst.resize(hdr.num_runs);
                for (uint32_t r = 0u; r < hdr.num_runs; ++r) {
                    dst[r] = static_cast<int64_t>(
                        LoadFixedU64Cpu(rv + static_cast<size_t>(r) * eb, eb, is_signed));
                }
                return;
            }
            // Nullable RLE: inspect run_lens + valid_bits to emit only runs with >= 1 valid row.
            std::vector<uint8_t> full;
            if (!reader.ReadInnerRange(0u, cd.uncompressed_bytes, full, lerr)) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = lerr;
                }
                return;
            }
            const uint8_t *rv = full.data() + sizeof(hdr);
            const uint8_t *rl = rv + vals_padded;
            const uint64_t *vbits =
                reinterpret_cast<const uint64_t *>(full.data() + cd.uncompressed_bytes - vbytes);
            dst.reserve(hdr.num_runs);
            uint32_t row = 0u;
            for (uint32_t run = 0u; run < hdr.num_runs; ++run) {
                const uint32_t rlen = tzdb_read_u32_le(rl + static_cast<size_t>(run) * 4u);
                if (rlen > cd.row_count - row) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = "ReadFixedRleUniqueValuesCpu: RLE run_len overflow";
                    }
                    return;
                }
                bool any_valid = false;
                uint32_t r_cur = row;
                const uint32_t r_end = row + rlen;
                while (r_cur < r_end) {
                    const uint32_t widx = r_cur >> 6u;
                    const uint32_t bstart = r_cur & 63u;
                    const uint32_t take = std::min<uint32_t>(64u - bstart, r_end - r_cur);
                    const uint64_t mask =
                        (take == 64u) ? ~0ULL : (((1ULL << take) - 1ULL) << bstart);
                    if ((vbits[widx] & mask) != 0ULL) {
                        any_valid = true;
                        break;
                    }
                    r_cur += take;
                }
                if (any_valid) {
                    dst.push_back(static_cast<int64_t>(
                        LoadFixedU64Cpu(rv + static_cast<size_t>(run) * eb, eb, is_signed)));
                }
                row = r_end;
            }
            return;
        }

        // Non-RLE RG in a mixed column: mark out_all_rle = false, still extract exact values.
        all_rle.store(false, std::memory_order_release);

        if (cd.inner_codec == TZDB_INNER_DICT_BYTE_SPLIT &&
            cd.validity_mode == TZDB_VAL_ALL_VALID) {
            TzdbOuterChunkSubstreamReader reader;
            if (!reader.Open(fd_buffered_, file_size_, cd, lerr)) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = lerr;
                }
                return;
            }
            std::vector<uint8_t> hdr_buf;
            if (!reader.ReadInnerRange(0u, static_cast<uint32_t>(sizeof(TzdbInnerDictBsHeader)),
                                       hdr_buf, lerr)) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = lerr;
                }
                return;
            }
            TzdbInnerDictBsHeader hdr;
            std::memcpy(&hdr, hdr_buf.data(), sizeof(hdr));
            const uint32_t dpadded = tzdb_align_up_u32(hdr.num_dict * eb, 8u);
            if (hdr.num_dict > 0u && hdr.num_rows == cd.row_count && hdr.elem_bytes == eb &&
                sizeof(hdr) + dpadded <= cd.uncompressed_bytes) {
                std::vector<uint8_t> sub0;
                if (!reader.ReadInnerRange(0u, static_cast<uint32_t>(sizeof(hdr)) + dpadded, sub0,
                                           lerr)) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = lerr;
                    }
                    return;
                }
                const uint8_t *dv = sub0.data() + sizeof(hdr);
                dst.resize(hdr.num_dict);
                for (uint32_t d = 0u; d < hdr.num_dict; ++d) {
                    dst[d] = static_cast<int64_t>(
                        LoadFixedU64Cpu(dv + static_cast<size_t>(d) * eb, eb, is_signed));
                }
                return;
            }
        }

        std::vector<uint8_t> raw_vals(static_cast<size_t>(cd.row_count) * eb);
        std::vector<uint64_t> vbits;
        const bool has_null = (cd.validity_mode == TZDB_VAL_BITMASK);
        if (has_null) vbits.assign((cd.row_count + 63u) / 64u, 0ULL);
        if (!DecodeFixedRgCpu(col_idx, rg, raw_vals.data(), has_null ? vbits.data() : nullptr,
                              lerr)) {
            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> lk(err_mu);
                first_err = lerr;
            }
            return;
        }
        dst.reserve(cd.row_count);
        for (uint32_t r = 0u; r < cd.row_count; ++r) {
            if (has_null && !BitValid(vbits.data(), r)) continue;
            dst.push_back(static_cast<int64_t>(
                LoadFixedU64Cpu(raw_vals.data() + static_cast<size_t>(r) * eb, eb, is_signed)));
        }
    };

    if (eff_n < 2u) {
        for (size_t i = 0u; i < eff_n; ++i) worker(i);
    } else {
        TzdbDecompPool().ParallelFor(eff_n, worker);
    }
    if (failed.load(std::memory_order_acquire)) {
        err = first_err;
        return false;
    }

    size_t total = 0u;
    for (uint32_t i = 0u; i < eff_n; ++i) total += per_rg[i].size();
    out_vals.reserve(total);
    for (uint32_t i = 0u; i < eff_n; ++i) {
        out_vals.insert(out_vals.end(), per_rg[i].begin(), per_rg[i].end());
    }
    out_all_rle = all_rle.load(std::memory_order_acquire);
    return true;
}

bool TzdbTableHandle::FindColumnIndex(const std::string &name, uint32_t &out_col_idx) const {
    for (uint32_t c = 0u; c < col_names_.size(); ++c) {
        if (EqualsIgnoreCaseAscii(col_names_[c], name)) {
            out_col_idx = c;
            return true;
        }
    }
    return false;
}

bool TzdbTableHandle::MatchesDuckSchema(const ColumnList &cols) const {
    if (cols.LogicalColumnCount() != num_cols()) {
        return false;
    }
    uint32_t c = 0u;
    for (auto &col : cols.Logical()) {
        if (c >= num_cols()) {
            return false;
        }
        if (!EqualsIgnoreCaseAscii(col.Name(), col_names_[c])) {
            return false;
        }
        if (col.Type() != duckdb_types_[c]) {
            return false;
        }
        ++c;
    }
    return c == num_cols();
}

bool TzdbTableHandle::ExecuteAlignedReadSpans(const std::vector<uint64_t> &file_offsets,
                                              const std::vector<uint64_t> &byte_lengths,
                                              const std::vector<void *> &dst_ptrs,
                                              bool dst_4k_aligned, std::string &err,
                                              bool prefer_direct) const {
    if (file_offsets.empty()) {
        return true;
    }

    const bool eff_direct = prefer_direct && TzdbShouldUseDirectIo(file_size_);
    bool can_direct = eff_direct && (fd_direct_ >= 0) &&
                      !direct_disabled_.load(std::memory_order_relaxed) && dst_4k_aligned;
    if (can_direct) {
        for (size_t i = 0; i < file_offsets.size(); ++i) {
            if ((file_offsets[i] & (TZDB_BLOCK_ALIGN - 1u)) != 0ULL ||
                (byte_lengths[i] & (TZDB_BLOCK_ALIGN - 1u)) != 0ULL ||
                file_offsets[i] + byte_lengths[i] > file_size_) {
                can_direct = false;
                break;
            }
        }
    }

    auto run_reads = [&](int fd, bool use_direct_fd, std::string &local_err) -> bool {
        const uint64_t max_sub = use_direct_fd ? kMaxSubReadBytes : kMaxBufferedSubReadBytes;
        std::vector<IoReadRequest> reqs;
        reqs.reserve(file_offsets.size());
        for (size_t i = 0; i < file_offsets.size(); ++i) {
            uint64_t off = file_offsets[i];
            uint64_t rem = byte_lengths[i];
            uint8_t *dst = static_cast<uint8_t *>(dst_ptrs[i]);
            while (rem > 0ULL) {
                const uint64_t chunk_len = std::min<uint64_t>(rem, max_sub);
                IoReadRequest r;
                r.fd = fd;
                r.file_offset = off;
                r.byte_length = chunk_len;
                r.dst_buffer = dst;
                r.dst_is_device = false;
                reqs.push_back(r);
                off += chunk_len;
                dst += chunk_len;
                rem -= chunk_len;
            }
        }
        if (reqs.empty()) {
            return true;
        }

        if (reqs.size() == 1u) {
            return PreadAll(reqs[0].fd, reqs[0].dst_buffer,
                            static_cast<size_t>(reqs[0].byte_length), reqs[0].file_offset,
                            local_err);
        }

        // For O_DIRECT reads, prefer async io_uring batching when available. For buffered
        // page-cache reads, dispatch directly across lock-free persistent POSIX pread workers
        // so multiple concurrent column loaders and large spans scale across cores without
        // single-ring mutex serialization.
        if (use_direct_fd) {
            const std::shared_ptr<AsyncIoTransport> &transport = EnsureTransport();
            if (transport && transport->Kind() != IoTransportKind::PREAD) {
                return transport->ReadBatch(reqs, &local_err);
            }
        }

        std::atomic<bool> failed(false);
        std::mutex err_mu;
        std::string first_err;
        TzdbIoPool().ParallelFor(reqs.size(), [&](size_t idx) {
            if (failed.load(std::memory_order_acquire)) return;
            std::string lerr;
            if (!PreadAll(reqs[idx].fd, reqs[idx].dst_buffer,
                          static_cast<size_t>(reqs[idx].byte_length), reqs[idx].file_offset,
                          lerr)) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = lerr;
                }
            }
        });
        if (failed.load(std::memory_order_acquire)) {
            local_err = first_err;
            return false;
        }
        return true;
    };

    if (can_direct) {
        std::string direct_err;
        if (run_reads(fd_direct_, true, direct_err)) {
            return true;
        }
        // Gracefully fall back to buffered I/O if the filesystem rejects O_DIRECT at runtime.
        direct_disabled_.store(true, std::memory_order_relaxed);
    }
    return run_reads(fd_buffered_, false, err);
}

bool TzdbTableHandle::ReadColumnChunks(uint32_t col_idx, const uint32_t *rg_ids, uint32_t num_rgs,
                                       std::vector<uint8_t> &out_buf,
                                       std::vector<uint64_t> &out_offsets,
                                       std::string &err, bool prefer_direct) const {
    if (!EnsureColumnChunksLoaded(col_idx, err)) {
        return false;
    }
    std::vector<ChunkReadItem> items;
    std::vector<CoalescedSpan> spans;
    uint32_t eff_count = 0u;
    if (!PlanCoalescedSpans(*this, col_idx, rg_ids, num_rgs, items, spans, eff_count, err)) {
        return false;
    }
    out_offsets.assign(eff_count, 0ULL);
    if (items.empty()) {
        out_buf.clear();
        return true;
    }

    // Fast lock-free buffered single-RG path (uses OS page cache, zero posix_memalign / memcpy).
    if (!prefer_direct && items.size() == 1u && fd_buffered_ >= 0) {
        const ChunkReadItem &it = items[0];
        out_buf.resize(static_cast<size_t>(it.compressed_bytes));
        if (it.compressed_bytes > 0u) {
            if (!PreadAll(fd_buffered_, out_buf.data(), static_cast<size_t>(it.compressed_bytes),
                          it.file_offset, err)) {
                return false;
            }
        }
        out_offsets[it.req_slot] = 0ULL;
        return true;
    }

    size_t total_aligned_bytes = 0u;
    std::vector<size_t> span_buf_offs(spans.size(), 0u);
    for (size_t s = 0; s < spans.size(); ++s) {
        total_aligned_bytes =
            static_cast<size_t>(tzdb_align_up_u64(total_aligned_bytes, TZDB_BLOCK_ALIGN));
        span_buf_offs[s] = total_aligned_bytes;
        total_aligned_bytes += static_cast<size_t>(spans[s].aligned_len);
    }

    const size_t kMaxTlAlignedBytes = 64u * 1024u * 1024u;
    thread_local AlignedBuffer tl_aligned;
    AlignedBuffer local_aligned;
    AlignedBuffer &aligned =
        (total_aligned_bytes <= kMaxTlAlignedBytes) ? tl_aligned : local_aligned;
    if (!aligned.EnsureCapacity(total_aligned_bytes, TZDB_BLOCK_ALIGN)) {
        err = "failed to allocate 4 KiB-aligned O_DIRECT read buffer (" +
              std::to_string(total_aligned_bytes) + " bytes)";
        return false;
    }

    std::vector<uint64_t> foffs(spans.size());
    std::vector<uint64_t> flens(spans.size());
    std::vector<void *> dptrs(spans.size());
    for (size_t s = 0; s < spans.size(); ++s) {
        foffs[s] = spans[s].aligned_off;
        flens[s] = spans[s].aligned_len;
        dptrs[s] = aligned.ptr + span_buf_offs[s];
    }

    if (!ExecuteAlignedReadSpans(foffs, flens, dptrs, true, err, prefer_direct)) {
        return false;
    }

    // Pack requested chunks tightly into `out_buf` (handles both contiguous & sparse/duplicate RGs).
    uint64_t packed_total = 0ULL;
    for (size_t i = 0; i < items.size(); ++i) {
        packed_total += items[i].compressed_bytes;
    }
    out_buf.resize(static_cast<size_t>(packed_total));

    uint64_t dst_pos = 0ULL;
    for (size_t s = 0; s < spans.size(); ++s) {
        const CoalescedSpan &sp = spans[s];
        const uint8_t *span_ptr = aligned.ptr + span_buf_offs[s];
        for (size_t k = sp.item_begin; k < sp.item_end; ++k) {
            const ChunkReadItem &it = items[k];
            const uint64_t rel = it.file_offset - sp.aligned_off;
            std::memcpy(out_buf.data() + dst_pos, span_ptr + rel, it.compressed_bytes);
            out_offsets[it.req_slot] = dst_pos;
            dst_pos += it.compressed_bytes;
        }
    }
    return true;
}

size_t TzdbTableHandle::EstimateColumnContiguousBytes(uint32_t col_idx, const uint32_t *rg_ids,
                                                      uint32_t num_rgs) const {
    std::vector<ChunkReadItem> items;
    std::vector<CoalescedSpan> spans;
    uint32_t eff_count = 0u;
    std::string ignore_err;
    if (!EnsureColumnChunksLoaded(col_idx, ignore_err)) {
        return 0u;
    }
    if (!PlanCoalescedSpans(*this, col_idx, rg_ids, num_rgs, items, spans, eff_count, ignore_err)) {
        return 0u;
    }
    size_t total = 0u;
    for (size_t s = 0; s < spans.size(); ++s) {
        total = static_cast<size_t>(tzdb_align_up_u64(total, TZDB_BLOCK_ALIGN));
        total += static_cast<size_t>(spans[s].aligned_len);
    }
    return total;
}

bool TzdbTableHandle::ReadColumnContiguousInto(uint32_t col_idx, void *aligned_dst, size_t dst_cap,
                                               uint64_t &out_base_offset, size_t &out_total_bytes,
                                               std::vector<uint64_t> &out_rg_offsets,
                                               std::string &err, const uint32_t *rg_ids,
                                               uint32_t num_rgs) const {
    out_base_offset = 0ULL;
    out_total_bytes = 0u;
    if (!EnsureColumnChunksLoaded(col_idx, err)) {
        return false;
    }
    std::vector<ChunkReadItem> items;
    std::vector<CoalescedSpan> spans;
    uint32_t eff_count = 0u;
    if (!PlanCoalescedSpans(*this, col_idx, rg_ids, num_rgs, items, spans, eff_count, err)) {
        return false;
    }
    out_rg_offsets.assign(eff_count, 0ULL);
    if (items.empty()) {
        return true;
    }

    size_t cursor = 0u;
    std::vector<size_t> span_dst_offs(spans.size(), 0u);
    for (size_t s = 0; s < spans.size(); ++s) {
        cursor = static_cast<size_t>(tzdb_align_up_u64(cursor, TZDB_BLOCK_ALIGN));
        span_dst_offs[s] = cursor;
        cursor += static_cast<size_t>(spans[s].aligned_len);
    }
    out_total_bytes = cursor;
    out_base_offset = spans[0].aligned_off;
    if (cursor > dst_cap || aligned_dst == nullptr) {
        err = "ReadColumnContiguousInto buffer capacity " + std::to_string(dst_cap) +
              " smaller than required " + std::to_string(cursor) + " bytes";
        return false;
    }

    uint8_t *dst_base = static_cast<uint8_t *>(aligned_dst);
    const bool is_4k = (reinterpret_cast<uintptr_t>(aligned_dst) & (TZDB_BLOCK_ALIGN - 1u)) == 0u;
    std::vector<uint64_t> foffs(spans.size());
    std::vector<uint64_t> flens(spans.size());
    std::vector<void *> dptrs(spans.size());
    for (size_t s = 0; s < spans.size(); ++s) {
        foffs[s] = spans[s].aligned_off;
        flens[s] = spans[s].aligned_len;
        dptrs[s] = dst_base + span_dst_offs[s];
        for (size_t k = spans[s].item_begin; k < spans[s].item_end; ++k) {
            const ChunkReadItem &it = items[k];
            out_rg_offsets[it.req_slot] =
                static_cast<uint64_t>(span_dst_offs[s]) + (it.file_offset - spans[s].aligned_off);
        }
    }

    return ExecuteAlignedReadSpans(foffs, flens, dptrs, is_4k, err);
}

bool TzdbTableHandle::ReadColumnContiguousInto(uint32_t col_idx, void *aligned_dst, size_t dst_cap,
                                               uint64_t &out_base_offset, size_t &out_total_bytes,
                                               std::string &err) const {
    std::vector<uint64_t> rg_offsets;
    return ReadColumnContiguousInto(col_idx, aligned_dst, dst_cap, out_base_offset, out_total_bytes,
                                    rg_offsets, err, nullptr, 0u);
}

namespace {

struct OuterBlockDecompTask {
    const uint8_t *src;
    uint32_t src_bytes;
    uint8_t *dst;
    uint32_t dst_bytes;
    uint8_t codec;
};

bool DecompressChunksParallelIntoBuffer(const TzdbTableHandle &handle, uint32_t col_idx,
                                        const uint32_t *rg_ids, uint32_t num_rgs,
                                        const uint8_t *comp_base,
                                        const std::vector<uint64_t> &comp_offs,
                                        bool gpu_supports_zstd, uint8_t *dst_buf, size_t dst_cap,
                                        std::vector<uint64_t> &out_offsets,
                                        std::vector<uint8_t> &out_outer_codecs,
                                        std::vector<uint32_t> &out_comp_bytes,
                                        size_t &out_bytes_written, std::string &err,
                                        bool dst_is_uncached_wc = true) {
    out_offsets.assign(num_rgs, 0ULL);
    out_outer_codecs.assign(num_rgs, static_cast<uint8_t>(TQEX_CODEC_NONE));
    out_comp_bytes.assign(num_rgs, 0u);
    out_bytes_written = 0u;

    std::vector<OuterBlockDecompTask> tasks;
    tasks.reserve(static_cast<size_t>(num_rgs) * 4u);

    uint64_t cursor = 0ULL;
    uint64_t total_decomp_bytes = 0ULL;
    uint32_t min_task_bytes = UINT32_MAX;
    uint32_t max_task_bytes = 0u;
    for (uint32_t i = 0u; i < num_rgs; ++i) {
        const uint32_t rg = rg_ids ? rg_ids[i] : i;
        const TzdbChunkDesc &cd = handle.chunk(col_idx, rg);
        if (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.uncompressed_bytes == 0u ||
            cd.compressed_bytes == 0u) {
            out_offsets[i] = 0ULL;
            out_outer_codecs[i] = static_cast<uint8_t>(TQEX_CODEC_NONE);
            out_comp_bytes[i] = 0u;
            continue;
        }
        cursor = tzdb_align_up_u64(cursor, 8u);
        const uint8_t *csrc = comp_base + comp_offs[i];

        if (cd.outer_codec == TQEX_CODEC_ZSTD && !gpu_supports_zstd) {
            if (cursor + cd.uncompressed_bytes > dst_cap) {
                err = "pinned wave buffer capacity exceeded during parallel Zstd decode";
                return false;
            }
            if (cd.compressed_bytes < sizeof(TzdbOuterFrameHeader)) {
                err = "tzdb Zstd outer frame truncated";
                return false;
            }
            TzdbOuterFrameHeader fhdr;
            std::memcpy(&fhdr, csrc, sizeof(fhdr));
            if (fhdr.magic != TZDB_OUTER_FRAME_MAGIC || fhdr.num_blocks == 0u ||
                fhdr.uncompressed_bytes != cd.uncompressed_bytes) {
                err = "tzdb Zstd outer frame header invalid";
                return false;
            }
            const uint64_t hdr_total =
                sizeof(TzdbOuterFrameHeader) +
                static_cast<uint64_t>(fhdr.num_blocks) * sizeof(TzdbOuterBlockDesc);
            if (hdr_total > cd.compressed_bytes) {
                err = "tzdb Zstd outer block table truncated";
                return false;
            }
            const uint8_t *pay_base = csrc + hdr_total;
            const uint64_t pay_avail = static_cast<uint64_t>(cd.compressed_bytes) - hdr_total;
            uint32_t dst_rel = 0u;
            for (uint32_t b = 0u; b < fhdr.num_blocks; ++b) {
                TzdbOuterBlockDesc bd;
                std::memcpy(&bd, csrc + sizeof(fhdr) + static_cast<size_t>(b) * sizeof(bd),
                            sizeof(bd));
                if (static_cast<uint64_t>(bd.payload_offset) > pay_avail ||
                    static_cast<uint64_t>(bd.compressed_bytes) > pay_avail - bd.payload_offset ||
                    bd.uncompressed_bytes > cd.uncompressed_bytes - dst_rel) {
                    err = "tzdb Zstd micro-block out of bounds";
                    return false;
                }
                OuterBlockDecompTask tk;
                tk.src = pay_base + bd.payload_offset;
                tk.src_bytes = bd.compressed_bytes;
                tk.dst = dst_buf + cursor + dst_rel;
                tk.dst_bytes = bd.uncompressed_bytes;
                tk.codec = bd.codec;
                tasks.push_back(tk);
                total_decomp_bytes += bd.uncompressed_bytes;
                if (bd.uncompressed_bytes < min_task_bytes) min_task_bytes = bd.uncompressed_bytes;
                if (bd.uncompressed_bytes > max_task_bytes) max_task_bytes = bd.uncompressed_bytes;
                dst_rel += bd.uncompressed_bytes;
            }
            if (dst_rel != cd.uncompressed_bytes) {
                err = "tzdb Zstd micro-block size sum mismatch";
                return false;
            }
            out_offsets[i] = cursor;
            out_outer_codecs[i] = static_cast<uint8_t>(TQEX_CODEC_NONE);
            out_comp_bytes[i] = cd.uncompressed_bytes;
            cursor += cd.uncompressed_bytes;
        } else {
            if (cursor + cd.compressed_bytes > dst_cap) {
                err = "pinned wave buffer capacity exceeded for passthrough chunk";
                return false;
            }
            OuterBlockDecompTask tk;
            tk.src = csrc;
            tk.src_bytes = cd.compressed_bytes;
            tk.dst = dst_buf + cursor;
            tk.dst_bytes = cd.compressed_bytes;
            tk.codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
            tasks.push_back(tk);
            total_decomp_bytes += cd.compressed_bytes;
            if (cd.compressed_bytes < min_task_bytes) min_task_bytes = cd.compressed_bytes;
            if (cd.compressed_bytes > max_task_bytes) max_task_bytes = cd.compressed_bytes;
            out_offsets[i] = cursor;
            out_outer_codecs[i] = cd.outer_codec;
            out_comp_bytes[i] = cd.compressed_bytes;
            cursor += cd.compressed_bytes;
        }
    }

    if (!tasks.empty()) {
        std::atomic<bool> failed(false);
        std::mutex err_mu;
        std::string first_err;

        auto run_one = [&](size_t idx) {
            if (failed.load(std::memory_order_acquire)) return;
            const OuterBlockDecompTask &tk = tasks[idx];
            if (tk.codec == TQEX_CODEC_NONE) {
                if (tk.src_bytes != tk.dst_bytes) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = "passthrough wave block length mismatch";
                    }
                    return;
                }
                if (tk.dst_bytes > 0u) {
                    std::memcpy(tk.dst, tk.src, tk.dst_bytes);
                }
                return;
            }
            if (!dst_is_uncached_wc) {
                // Destination is regular cacheable host RAM: decompress directly with zero memcpy!
                const int32_t rc = FallbackCpuBlockDecompress(static_cast<int32_t>(tk.codec),
                                                              tk.src, tk.src_bytes, tk.dst,
                                                              tk.dst_bytes);
                if (rc != TQEX_CODEC_OK) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err =
                            "parallel Zstd wave decompress failed with status " + std::to_string(rc);
                    }
                }
                return;
            }
            // Decompress into L1/L2-cached thread_local buffer first so LZ77/Zstd match readbacks
            // NEVER hit uncached write-combining (hipHostMallocNonCoherent) pinned memory, then
            // perform a single sequential streaming memcpy into tk.dst!
            ThreadLocalZstdCtx &tl = GetThreadLocalZstdCtx();
            if (tl.decomp_cached_buf.size() < tk.dst_bytes) {
                tl.decomp_cached_buf.resize(std::max<size_t>(tk.dst_bytes, TZDB_MICROBLOCK_BYTES));
            }
            const int32_t rc = FallbackCpuBlockDecompress(static_cast<int32_t>(tk.codec), tk.src,
                                                          tk.src_bytes,
                                                          tl.decomp_cached_buf.data(),
                                                          tk.dst_bytes);
            if (rc != TQEX_CODEC_OK) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err =
                        "parallel Zstd wave decompress failed with status " + std::to_string(rc);
                }
                return;
            }
            if (tk.dst_bytes > 0u) {
                std::memcpy(tk.dst, tl.decomp_cached_buf.data(), tk.dst_bytes);
            }
        };

        if (tasks.size() < 2u || total_decomp_bytes < 32768ULL) {
            for (size_t i = 0u; i < tasks.size(); ++i) run_one(i);
        } else if (tasks.size() >= 4u && max_task_bytes > min_task_bytes + (min_task_bytes >> 1u)) {
            // Longest-Processing-Time-First dispatch avoids straggler tails on mixed block sizes.
            std::vector<size_t> order(tasks.size());
            for (size_t i = 0u; i < tasks.size(); ++i) order[i] = i;
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return tasks[a].dst_bytes > tasks[b].dst_bytes;
            });
            TzdbDecompPool().ParallelFor(tasks.size(), [&](size_t slot) { run_one(order[slot]); });
        } else {
            TzdbDecompPool().ParallelFor(tasks.size(), run_one);
        }
        if (failed.load(std::memory_order_acquire)) {
            err = first_err;
            return false;
        }
    }

    out_bytes_written = static_cast<size_t>(cursor);
    return true;
}

struct DirectBlockReadDecompTask {
    uint64_t file_off;
    uint32_t src_bytes;
    uint8_t *dst;
    uint32_t dst_bytes;
    uint8_t codec;
};

// Coalesced parallel materialization for waves containing FIXED_REF_DELTA or VARCHAR_REF_MASK
// chunks: issues 1 coalesced bulk read for col_idx + 1 coalesced bulk read per referenced base
// column instead of 2*N uncoalesced per-RG O_DIRECT reads!
bool MaterializeRefColumnWave(const TzdbTableHandle &handle, uint32_t col_idx,
                              const uint32_t *rg_ids, uint32_t num_rgs,
                              const std::function<bool(uint32_t, std::string &)> &ensure_col_loaded,
                              std::vector<std::vector<uint8_t>> &out_mat_chunks,
                              std::string &err) {
    out_mat_chunks.clear();
    out_mat_chunks.resize(num_rgs);
    if (num_rgs == 0u) return true;

    const TzdbColSchema &sc = handle.col_schema(col_idx);

    // Phase 1: Single coalesced O_DIRECT read for all requested RGs of `col_idx`.
    const size_t main_est = handle.EstimateColumnContiguousBytes(col_idx, rg_ids, num_rgs);
    AlignedBuffer main_comp;
    std::vector<uint64_t> main_offs;
    if (main_est > 0u) {
        if (!main_comp.Allocate(main_est, TZDB_BLOCK_ALIGN)) {
            err = "failed to allocate coalesced read buffer for ref column wave";
            return false;
        }
        uint64_t base_off = 0ULL;
        size_t total_read = 0u;
        if (!handle.ReadColumnContiguousInto(col_idx, main_comp.ptr, main_est, base_off, total_read,
                                             main_offs, err, rg_ids, num_rgs)) {
            return false;
        }
    } else {
        main_offs.assign(num_rgs, 0ULL);
    }

    // Phase 2: Parallel outer decompression of all `col_idx` chunks in RAM.
    std::vector<std::vector<uint8_t>> main_inners(num_rgs);
    {
        std::atomic<bool> failed(false);
        std::mutex err_mu;
        std::string first_err;
        const bool allow_inner_par = (num_rgs < 4u);
        auto decomp_one = [&](size_t i) {
            if (failed.load(std::memory_order_acquire)) return;
            const uint32_t rg = rg_ids ? rg_ids[i] : static_cast<uint32_t>(i);
            const TzdbChunkDesc &cd = handle.chunk(col_idx, rg);
            if (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.row_count == 0u ||
                cd.uncompressed_bytes == 0u) {
                return;
            }
            std::vector<uint8_t> inner(cd.uncompressed_bytes);
            const uint8_t *src =
                (cd.compressed_bytes > 0u && main_comp.ptr != nullptr)
                    ? (main_comp.ptr + main_offs[i])
                    : nullptr;
            std::string lerr;
            if (!DecompressTzdbOuterCpu(cd.outer_codec, src, cd.compressed_bytes, inner.data(),
                                        cd.uncompressed_bytes, lerr, allow_inner_par)) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = lerr;
                }
                return;
            }
            main_inners[i].swap(inner);
        };
        if (num_rgs < 2u) {
            for (size_t i = 0u; i < num_rgs; ++i) decomp_one(i);
        } else {
            TzdbDecompPool().ParallelFor(num_rgs, decomp_one);
        }
        if (failed.load(std::memory_order_acquire)) {
            err = first_err;
            return false;
        }
    }
    main_comp.Free();

    // Phase 3: Inspect headers of ref chunks to batch-plan coalesced base-column reads.
    struct RefColGroup {
        uint32_t ref_col_idx;
        std::vector<uint32_t> rg_ids;
        AlignedBuffer comp_buf;
        std::vector<uint64_t> comp_offs;
    };
    std::vector<int32_t> col_to_group(handle.num_cols(), -1);
    std::vector<RefColGroup> ref_groups;
    // >=0: index into ref_groups; -1: non-ref; -2: depth>1 fallback
    std::vector<int32_t> slot_ref_group(num_rgs, -1);
    std::vector<uint32_t> slot_ref_pos(num_rgs, 0u);

    for (uint32_t i = 0u; i < num_rgs; ++i) {
        const uint32_t rg = rg_ids ? rg_ids[i] : i;
        const TzdbChunkDesc &cd = handle.chunk(col_idx, rg);
        if (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.row_count == 0u) continue;
        if (cd.inner_codec != TZDB_INNER_FIXED_REF_DELTA &&
            cd.inner_codec != TZDB_INNER_VARCHAR_REF_MASK) {
            continue;
        }
        uint32_t ref_col = UINT32_MAX;
        if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA) {
            const uint32_t vbytes =
                (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(cd.row_count) : 0u;
            if (main_inners[i].size() < sizeof(TzdbInnerFixedRefDeltaHeader) + vbytes) {
                err = "tzdb FIXED_REF_DELTA chunk truncated";
                return false;
            }
            TzdbInnerFixedRefDeltaHeader hdr;
            std::memcpy(&hdr, main_inners[i].data(), sizeof(hdr));
            if (hdr.num_rows != cd.row_count || hdr.elem_bytes != sc.type_width ||
                hdr.ref_col_idx >= handle.num_cols() || hdr.ref_col_idx == col_idx ||
                handle.col_schema(hdr.ref_col_idx).type_width != sc.type_width ||
                sizeof(hdr) + hdr.residual_bytes + vbytes > main_inners[i].size()) {
                err = "tzdb FIXED_REF_DELTA header invalid";
                return false;
            }
            ref_col = hdr.ref_col_idx;
        } else {
            if (main_inners[i].size() < sizeof(TzdbInnerVarcharRefMaskHeader)) {
                err = "tzdb VARCHAR_REF_MASK chunk truncated";
                return false;
            }
            TzdbInnerVarcharRefMaskHeader hdr;
            std::memcpy(&hdr, main_inners[i].data(), sizeof(hdr));
            const uint32_t sel_padded = tzdb_align_up_u32((cd.row_count + 3u) / 4u, 8u);
            if (hdr.num_rows != cd.row_count || hdr.ref_col_idx >= handle.num_cols() ||
                hdr.ref_col_idx == col_idx ||
                handle.col_schema(hdr.ref_col_idx).logical_type != TZDB_TYPE_VARCHAR ||
                sizeof(hdr) + sel_padded + hdr.exc_inner_bytes > main_inners[i].size()) {
                err = "tzdb VARCHAR_REF_MASK header invalid";
                return false;
            }
            ref_col = hdr.ref_col_idx;
        }

        if (!ensure_col_loaded(ref_col, err)) {
            return false;
        }
        const TzdbChunkDesc &ref_cd = handle.chunk(ref_col, rg);
        if (ref_cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA ||
            ref_cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK) {
            slot_ref_group[i] = -2;
            continue;
        }
        int32_t gidx = col_to_group[ref_col];
        if (gidx < 0) {
            gidx = static_cast<int32_t>(ref_groups.size());
            col_to_group[ref_col] = gidx;
            ref_groups.push_back(RefColGroup());
            ref_groups.back().ref_col_idx = ref_col;
        }
        slot_ref_group[i] = gidx;
        slot_ref_pos[i] = static_cast<uint32_t>(ref_groups[gidx].rg_ids.size());
        ref_groups[gidx].rg_ids.push_back(rg);
    }

    // Phase 4: One coalesced O_DIRECT read per distinct referenced base column.
    for (size_t g = 0u; g < ref_groups.size(); ++g) {
        RefColGroup &grp = ref_groups[g];
        const uint32_t n = static_cast<uint32_t>(grp.rg_ids.size());
        const size_t est = handle.EstimateColumnContiguousBytes(grp.ref_col_idx, grp.rg_ids.data(), n);
        if (est > 0u) {
            if (!grp.comp_buf.Allocate(est, TZDB_BLOCK_ALIGN)) {
                err = "failed to allocate coalesced read buffer for ref base column";
                return false;
            }
            uint64_t base_off = 0ULL;
            size_t total_read = 0u;
            if (!handle.ReadColumnContiguousInto(grp.ref_col_idx, grp.comp_buf.ptr, est, base_off,
                                                 total_read, grp.comp_offs, err, grp.rg_ids.data(),
                                                 n)) {
                return false;
            }
        } else {
            grp.comp_offs.assign(n, 0ULL);
        }
    }

    // Phase 5: Parallel in-RAM reconstruction across all worker cores (0 disk I/O!).
    std::atomic<bool> failed(false);
    std::mutex err_mu;
    std::string first_err;
    const bool allow_inner_par = (num_rgs < 4u);

    auto recon_one = [&](size_t i) {
        if (failed.load(std::memory_order_acquire)) return;
        const uint32_t rg = rg_ids ? rg_ids[i] : static_cast<uint32_t>(i);
        const TzdbChunkDesc &cd = handle.chunk(col_idx, rg);
        if (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.row_count == 0u) return;

        if (slot_ref_group[i] == -1) {
            out_mat_chunks[i].swap(main_inners[i]);
            return;
        }

        std::string lerr;
        if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA) {
            const uint32_t eb = sc.type_width;
            const uint32_t vbytes =
                (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(cd.row_count) : 0u;
            const uint32_t data_bytes =
                static_cast<uint32_t>(sizeof(TzdbInnerRawFixedHeader)) + cd.row_count * eb;
            const uint32_t total =
                (vbytes > 0u) ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
            std::vector<uint8_t> buf(total, 0u);
            TzdbInnerRawFixedHeader rhdr;
            std::memset(&rhdr, 0, sizeof(rhdr));
            rhdr.num_rows = cd.row_count;
            rhdr.elem_bytes = eb;
            std::memcpy(buf.data(), &rhdr, sizeof(rhdr));
            uint64_t *vptr = (vbytes > 0u)
                                 ? reinterpret_cast<uint64_t *>(
                                       buf.data() + tzdb_align_up_u32(data_bytes, 8u))
                                 : nullptr;

            if (slot_ref_group[i] == -2) {
                if (!handle.DecodeFixedRgCpu(col_idx, rg, buf.data() + sizeof(rhdr), vptr, lerr)) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = lerr;
                    }
                    return;
                }
                out_mat_chunks[i].swap(buf);
                return;
            }

            const std::vector<uint8_t> &inner = main_inners[i];
            TzdbInnerFixedRefDeltaHeader hdr;
            std::memcpy(&hdr, inner.data(), sizeof(hdr));
            const RefColGroup &grp = ref_groups[slot_ref_group[i]];
            const TzdbColSchema &ref_sc = handle.col_schema(hdr.ref_col_idx);
            const TzdbChunkDesc &ref_cd = handle.chunk(hdr.ref_col_idx, rg);

            std::vector<uint8_t> base_vals(static_cast<size_t>(cd.row_count) * eb, 0u);
            if (ref_cd.validity_mode != TZDB_VAL_ALL_NULL && ref_cd.row_count > 0u) {
                const uint8_t *rsrc =
                    (ref_cd.compressed_bytes > 0u && grp.comp_buf.ptr != nullptr)
                        ? (grp.comp_buf.ptr + grp.comp_offs[slot_ref_pos[i]])
                        : nullptr;
                if (!DecodeTzdbFixedChunkCpu(ref_cd, ref_sc, rsrc, base_vals.data(), nullptr, lerr,
                                             allow_inner_par)) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = lerr;
                    }
                    return;
                }
            }

            TzdbChunkDesc res_cd;
            std::memset(&res_cd, 0, sizeof(res_cd));
            res_cd.row_count = cd.row_count;
            res_cd.inner_codec = hdr.residual_codec;
            res_cd.outer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
            res_cd.validity_mode = hdr.residual_val_mode;
            res_cd.compressed_bytes = hdr.residual_bytes;
            res_cd.uncompressed_bytes = hdr.residual_bytes;
            TzdbColSchema res_sc = sc;
            res_sc.logical_type = (eb == 4u) ? TZDB_TYPE_INT32 : TZDB_TYPE_INT64;
            uint8_t *out = buf.data() + sizeof(rhdr);
            if (!DecodeTzdbFixedChunkCpu(res_cd, res_sc, inner.data() + sizeof(hdr), out, nullptr,
                                         lerr, allow_inner_par)) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = lerr;
                }
                return;
            }
            if (eb == 4u) {
                for (uint32_t r = 0u; r < cd.row_count; ++r) {
                    uint32_t bv = 0u, rv = 0u;
                    std::memcpy(&bv, base_vals.data() + static_cast<size_t>(r) * 4u, 4u);
                    std::memcpy(&rv, out + static_cast<size_t>(r) * 4u, 4u);
                    const uint32_t v = bv + rv;
                    std::memcpy(out + static_cast<size_t>(r) * 4u, &v, 4u);
                }
            } else if (eb == 8u) {
                for (uint32_t r = 0u; r < cd.row_count; ++r) {
                    uint64_t bv = 0ULL, rv = 0ULL;
                    std::memcpy(&bv, base_vals.data() + static_cast<size_t>(r) * 8u, 8u);
                    std::memcpy(&rv, out + static_cast<size_t>(r) * 8u, 8u);
                    const uint64_t v = bv + rv;
                    std::memcpy(out + static_cast<size_t>(r) * 8u, &v, 8u);
                }
            }
            if (vptr != nullptr) {
                const uint8_t *sv = inner.data() + inner.size() - vbytes;
                WriteValidMaskFallback(vptr, cd.row_count, cd.validity_mode, sv);
            }
            out_mat_chunks[i].swap(buf);
        } else if (cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK) {
            std::vector<uint32_t> offs;
            std::vector<uint8_t> bytes;
            std::vector<uint64_t> vbits;

            if (slot_ref_group[i] == -2) {
                if (!handle.DecodeVarcharRgCpu(col_idx, rg, offs, bytes, vbits, lerr)) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        first_err = lerr;
                    }
                    return;
                }
            } else {
                const std::vector<uint8_t> &inner = main_inners[i];
                TzdbInnerVarcharRefMaskHeader hdr;
                std::memcpy(&hdr, inner.data(), sizeof(hdr));
                const uint32_t sel_padded = tzdb_align_up_u32((cd.row_count + 3u) / 4u, 8u);
                const RefColGroup &grp = ref_groups[slot_ref_group[i]];
                const TzdbChunkDesc &ref_cd = handle.chunk(hdr.ref_col_idx, rg);

                std::vector<uint32_t> ref_offs;
                std::vector<uint8_t> ref_bytes;
                std::vector<uint64_t> ref_valid;
                if (ref_cd.validity_mode == TZDB_VAL_ALL_NULL) {
                    ref_offs.assign(static_cast<size_t>(cd.row_count) + 1u, 0u);
                    ref_valid.assign((cd.row_count + 63u) / 64u, 0ULL);
                } else {
                    const uint8_t *rsrc =
                        (ref_cd.compressed_bytes > 0u && grp.comp_buf.ptr != nullptr)
                            ? (grp.comp_buf.ptr + grp.comp_offs[slot_ref_pos[i]])
                            : nullptr;
                    if (!DecodeTzdbVarcharChunkCpu(ref_cd, rsrc, ref_offs, ref_bytes, ref_valid,
                                                   lerr, allow_inner_par)) {
                        if (!failed.exchange(true, std::memory_order_acq_rel)) {
                            std::lock_guard<std::mutex> lk(err_mu);
                            first_err = lerr;
                        }
                        return;
                    }
                }

                std::vector<uint32_t> exc_offs;
                std::vector<uint8_t> exc_bytes;
                std::vector<uint64_t> exc_valid;
                if (hdr.num_exceptions > 0u) {
                    TzdbChunkDesc exc_cd;
                    std::memset(&exc_cd, 0, sizeof(exc_cd));
                    exc_cd.row_count = hdr.num_exceptions;
                    exc_cd.inner_codec = hdr.exc_inner_codec;
                    exc_cd.outer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
                    exc_cd.validity_mode = hdr.exc_val_mode;
                    exc_cd.compressed_bytes = hdr.exc_inner_bytes;
                    exc_cd.uncompressed_bytes = hdr.exc_inner_bytes;
                    if (!DecodeTzdbVarcharChunkCpu(exc_cd, inner.data() + sizeof(hdr) + sel_padded,
                                                   exc_offs, exc_bytes, exc_valid, lerr,
                                                   allow_inner_par)) {
                        if (!failed.exchange(true, std::memory_order_acq_rel)) {
                            std::lock_guard<std::mutex> lk(err_mu);
                            first_err = lerr;
                        }
                        return;
                    }
                }

                const uint8_t *sel = inner.data() + sizeof(hdr);
                offs.resize(static_cast<size_t>(cd.row_count) + 1u);
                offs[0] = 0u;
                bytes.reserve(hdr.total_raw_bytes);
                vbits.assign((cd.row_count + 63u) / 64u, 0ULL);

                uint32_t exc_cur = 0u;
                for (uint32_t r = 0u; r < cd.row_count; ++r) {
                    const uint8_t code = (sel[r >> 2u] >> ((r & 3u) * 2u)) & 3u;
                    if (code == 1u) {
                        if (BitValid(ref_valid.data(), r)) {
                            vbits[r >> 6u] |= (1ULL << (r & 63u));
                            const uint32_t b0 = ref_offs[r];
                            const uint32_t b1 = ref_offs[r + 1u];
                            if (b1 > b0) {
                                bytes.insert(bytes.end(), ref_bytes.data() + b0,
                                             ref_bytes.data() + b1);
                            }
                        }
                    } else if (code == 2u) {
                        vbits[r >> 6u] |= (1ULL << (r & 63u));
                    } else if (code == 3u) {
                        if (exc_cur >= hdr.num_exceptions) {
                            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                                std::lock_guard<std::mutex> lk(err_mu);
                                first_err = "tzdb VARCHAR_REF_MASK exception cursor overflow";
                            }
                            return;
                        }
                        vbits[r >> 6u] |= (1ULL << (r & 63u));
                        const uint32_t b0 = exc_offs[exc_cur];
                        const uint32_t b1 = exc_offs[exc_cur + 1u];
                        if (b1 > b0) {
                            bytes.insert(bytes.end(), exc_bytes.data() + b0, exc_bytes.data() + b1);
                        }
                        ++exc_cur;
                    }
                    offs[r + 1u] = static_cast<uint32_t>(bytes.size());
                }
            }

            const uint32_t vbytes =
                (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(cd.row_count) : 0u;
            const uint32_t off_bytes = (cd.row_count + 1u) * 4u;
            const uint32_t data_bytes = static_cast<uint32_t>(sizeof(TzdbInnerVarcharRawHeader)) +
                                        off_bytes + static_cast<uint32_t>(bytes.size());
            const uint32_t total =
                (vbytes > 0u) ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
            std::vector<uint8_t> buf(total, 0u);
            TzdbInnerVarcharRawHeader vhdr;
            std::memset(&vhdr, 0, sizeof(vhdr));
            vhdr.num_rows = cd.row_count;
            vhdr.total_bytes = static_cast<uint32_t>(bytes.size());
            std::memcpy(buf.data(), &vhdr, sizeof(vhdr));
            std::memcpy(buf.data() + sizeof(vhdr), offs.data(), off_bytes);
            if (!bytes.empty()) {
                std::memcpy(buf.data() + sizeof(vhdr) + off_bytes, bytes.data(), bytes.size());
            }
            if (vbytes > 0u) {
                std::memcpy(buf.data() + tzdb_align_up_u32(data_bytes, 8u), vbits.data(), vbytes);
            }
            out_mat_chunks[i].swap(buf);
        }
    };

    if (num_rgs < 2u) {
        for (size_t i = 0u; i < num_rgs; ++i) recon_one(i);
    } else {
        TzdbDecompPool().ParallelFor(num_rgs, recon_one);
    }
    if (failed.load(std::memory_order_acquire)) {
        err = first_err;
        return false;
    }
    return true;
}

} // namespace

void TzdbTableHandle::FillGpuFixedChunkDesc(uint32_t col_idx, uint32_t rg_idx,
                                            TzdbFixedDecodeChunkDesc &d, bool sparse_local) const {
    const TzdbColSchema &sc = col_schemas_[col_idx];
    const TzdbChunkDesc &cd = chunk(col_idx, rg_idx);
    std::memset(&d, 0, sizeof(d));
    d.src_offset = 0ULL;
    d.dst_row_offset = sparse_local ? 0ULL : cd.row_start;
    d.row_count = cd.row_count;
    d.elem_bytes = sc.type_width;
    d.validity_mode = cd.validity_mode;
    if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA && cd.validity_mode != TZDB_VAL_ALL_NULL) {
        const uint32_t vbytes =
            (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(cd.row_count) : 0u;
        const uint32_t data_bytes =
            static_cast<uint32_t>(sizeof(TzdbInnerRawFixedHeader)) + cd.row_count * sc.type_width;
        const uint32_t total =
            (vbytes > 0u) ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
        d.inner_codec = TZDB_INNER_RAW_FIXED;
        d.outer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
        d.uncompressed_bytes = total;
        d.compressed_bytes = total;
    } else {
        d.compressed_bytes = cd.compressed_bytes;
        d.uncompressed_bytes = cd.uncompressed_bytes;
        d.inner_codec = cd.inner_codec;
        d.outer_codec = cd.outer_codec;
    }
    if (cd.zone_map.has_min_max != 0u && cd.zone_map.is_floating == 0u &&
        cd.validity_mode != TZDB_VAL_ALL_NULL) {
        const bool u64_ovf =
            (cd.zone_map.is_unsigned != 0u && sc.type_width == 8u &&
             (static_cast<uint64_t>(cd.zone_map.max_i64) >> 63u) != 0ULL);
        if (!u64_ovf && cd.zone_map.min_i64 <= cd.zone_map.max_i64) {
            d.has_minmax = 1u;
            d.min_val = cd.zone_map.min_i64;
            d.max_val = cd.zone_map.max_i64;
        }
    }
}

void TzdbTableHandle::FillGpuVarcharChunkDesc(uint32_t col_idx, uint32_t rg_idx,
                                              TzdbVarcharDecodeChunkDesc &d) const {
    const TzdbChunkDesc &cd = chunk(col_idx, rg_idx);
    std::memset(&d, 0, sizeof(d));
    d.src_offset = 0ULL;
    d.row_start = cd.row_start;
    d.row_count = cd.row_count;
    d.validity_mode = cd.validity_mode;
    if (cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK && cd.validity_mode != TZDB_VAL_ALL_NULL) {
        const uint32_t vbytes =
            (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(cd.row_count) : 0u;
        const uint32_t off_bytes = (cd.row_count + 1u) * 4u;
        const uint32_t raw_str_bytes = cd.extra_u32_1;
        const uint32_t data_bytes =
            static_cast<uint32_t>(sizeof(TzdbInnerVarcharRawHeader)) + off_bytes + raw_str_bytes;
        const uint32_t total =
            (vbytes > 0u) ? (tzdb_align_up_u32(data_bytes, 8u) + vbytes) : data_bytes;
        d.inner_codec = TZDB_INNER_VARCHAR_RAW;
        d.outer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
        d.dict_entries = cd.row_count + 1u;
        d.total_dict_bytes = raw_str_bytes;
        d.uncompressed_bytes = total;
        d.compressed_bytes = total;
    } else {
        d.compressed_bytes = cd.compressed_bytes;
        d.uncompressed_bytes = cd.uncompressed_bytes;
        d.dict_entries = cd.extra_u32_0;
        d.total_dict_bytes = cd.extra_u32_1;
        d.inner_codec = cd.inner_codec;
        d.outer_codec = cd.outer_codec;
    }
}

bool TzdbTableHandle::DecodeFixedRgCpu(uint32_t col_idx, uint32_t rg_idx, void *dst_values,
                                       uint64_t *dst_valid_bits, std::string &err,
                                       bool prefer_direct, bool allow_parallel_blocks) const {
    if (col_idx >= num_cols() || rg_idx >= total_rgs_) {
        err = "DecodeFixedRgCpu out-of-range index";
        return false;
    }
    if (!EnsureColumnChunksLoaded(col_idx, err)) {
        return false;
    }
    const TzdbColSchema &sc = col_schemas_[col_idx];
    const TzdbChunkDesc &cd = chunk(col_idx, rg_idx);
    if (cd.row_count == 0u) return true;
    if (cd.validity_mode == TZDB_VAL_ALL_NULL) {
        std::memset(dst_values, 0, static_cast<size_t>(cd.row_count) * sc.type_width);
        if (dst_valid_bits) {
            std::memset(dst_valid_bits, 0, tzdb_valid_bitmask_bytes(cd.row_count));
        }
        return true;
    }

    std::vector<uint8_t> comp_buf;
    std::vector<uint64_t> comp_offs;
    if (!ReadColumnChunks(col_idx, &rg_idx, 1u, comp_buf, comp_offs, err, prefer_direct)) {
        return false;
    }
    const uint8_t *csrc = (cd.compressed_bytes > 0u) ? (comp_buf.data() + comp_offs[0]) : nullptr;
    if (cd.inner_codec != TZDB_INNER_FIXED_REF_DELTA) {
        return DecodeTzdbFixedChunkCpu(cd, sc, csrc, dst_values, dst_valid_bits, err,
                                       allow_parallel_blocks);
    }

    std::vector<uint8_t> inner(cd.uncompressed_bytes);
    if (!DecompressTzdbOuterCpu(cd.outer_codec, csrc, cd.compressed_bytes, inner.data(),
                                cd.uncompressed_bytes, err, allow_parallel_blocks)) {
        return false;
    }
    const uint32_t vbytes =
        (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(cd.row_count) : 0u;
    if (inner.size() < sizeof(TzdbInnerFixedRefDeltaHeader) + vbytes) {
        err = "tzdb FIXED_REF_DELTA chunk truncated";
        return false;
    }
    TzdbInnerFixedRefDeltaHeader hdr;
    std::memcpy(&hdr, inner.data(), sizeof(hdr));
    if (hdr.num_rows != cd.row_count || hdr.elem_bytes != sc.type_width ||
        hdr.ref_col_idx >= num_cols() || hdr.ref_col_idx == col_idx ||
        col_schemas_[hdr.ref_col_idx].type_width != sc.type_width ||
        sizeof(hdr) + hdr.residual_bytes + vbytes > inner.size()) {
        err = "tzdb FIXED_REF_DELTA header invalid";
        return false;
    }

    // Decode base column (depth-1 guaranteed non-ref).
    std::vector<uint8_t> base_vals(static_cast<size_t>(cd.row_count) * sc.type_width);
    if (!DecodeFixedRgCpu(hdr.ref_col_idx, rg_idx, base_vals.data(), nullptr, err, prefer_direct,
                          allow_parallel_blocks)) {
        return false;
    }

    // Decode nested residual inner payload (outer == NONE, validity == ALL_VALID).
    TzdbChunkDesc res_cd;
    std::memset(&res_cd, 0, sizeof(res_cd));
    res_cd.row_count = cd.row_count;
    res_cd.inner_codec = hdr.residual_codec;
    res_cd.outer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
    res_cd.validity_mode = hdr.residual_val_mode;
    res_cd.compressed_bytes = hdr.residual_bytes;
    res_cd.uncompressed_bytes = hdr.residual_bytes;
    TzdbColSchema res_sc = sc;
    res_sc.logical_type = (sc.type_width == 4u) ? TZDB_TYPE_INT32 : TZDB_TYPE_INT64;
    if (!DecodeTzdbFixedChunkCpu(res_cd, res_sc, inner.data() + sizeof(hdr), dst_values, nullptr,
                                 err, allow_parallel_blocks)) {
        return false;
    }

    // Reconstruct val[r] = base[r] + residual[r] (mod 2^(8*eb)).
    uint8_t *out = static_cast<uint8_t *>(dst_values);
    if (sc.type_width == 4u) {
        for (uint32_t r = 0u; r < cd.row_count; ++r) {
            uint32_t bv = 0u, rv = 0u;
            std::memcpy(&bv, base_vals.data() + static_cast<size_t>(r) * 4u, 4u);
            std::memcpy(&rv, out + static_cast<size_t>(r) * 4u, 4u);
            const uint32_t v = bv + rv;
            std::memcpy(out + static_cast<size_t>(r) * 4u, &v, 4u);
        }
    } else if (sc.type_width == 8u) {
        for (uint32_t r = 0u; r < cd.row_count; ++r) {
            uint64_t bv = 0ULL, rv = 0ULL;
            std::memcpy(&bv, base_vals.data() + static_cast<size_t>(r) * 8u, 8u);
            std::memcpy(&rv, out + static_cast<size_t>(r) * 8u, 8u);
            const uint64_t v = bv + rv;
            std::memcpy(out + static_cast<size_t>(r) * 8u, &v, 8u);
        }
    }

    if (dst_valid_bits) {
        const uint8_t *vptr =
            (cd.validity_mode == TZDB_VAL_BITMASK) ? (inner.data() + inner.size() - vbytes) : nullptr;
        WriteValidMaskFallback(dst_valid_bits, cd.row_count, cd.validity_mode, vptr);
    }
    return true;
}

bool TzdbTableHandle::DecodeVarcharRgCpu(uint32_t col_idx, uint32_t rg_idx,
                                         std::vector<uint32_t> &dst_offsets,
                                         std::vector<uint8_t> &dst_bytes,
                                         std::vector<uint64_t> &dst_valid_bits,
                                         std::string &err, bool prefer_direct,
                                         bool allow_parallel_blocks) const {
    if (col_idx >= num_cols() || rg_idx >= total_rgs_) {
        err = "DecodeVarcharRgCpu out-of-range index";
        return false;
    }
    if (!EnsureColumnChunksLoaded(col_idx, err)) {
        return false;
    }
    const TzdbChunkDesc &cd = chunk(col_idx, rg_idx);
    if (cd.row_count == 0u) {
        dst_offsets.assign(1u, 0u);
        dst_bytes.clear();
        dst_valid_bits.clear();
        return true;
    }
    if (cd.validity_mode == TZDB_VAL_ALL_NULL) {
        dst_offsets.assign(static_cast<size_t>(cd.row_count) + 1u, 0u);
        dst_bytes.clear();
        dst_valid_bits.assign((cd.row_count + 63u) / 64u, 0ULL);
        return true;
    }

    std::vector<uint8_t> comp_buf;
    std::vector<uint64_t> comp_offs;
    if (!ReadColumnChunks(col_idx, &rg_idx, 1u, comp_buf, comp_offs, err, prefer_direct)) {
        return false;
    }
    const uint8_t *csrc = (cd.compressed_bytes > 0u) ? (comp_buf.data() + comp_offs[0]) : nullptr;
    if (cd.inner_codec != TZDB_INNER_VARCHAR_REF_MASK) {
        return DecodeTzdbVarcharChunkCpu(cd, csrc, dst_offsets, dst_bytes, dst_valid_bits, err,
                                         allow_parallel_blocks);
    }

    std::vector<uint8_t> inner(cd.uncompressed_bytes);
    if (!DecompressTzdbOuterCpu(cd.outer_codec, csrc, cd.compressed_bytes, inner.data(),
                                cd.uncompressed_bytes, err, allow_parallel_blocks)) {
        return false;
    }
    if (inner.size() < sizeof(TzdbInnerVarcharRefMaskHeader)) {
        err = "tzdb VARCHAR_REF_MASK chunk truncated";
        return false;
    }
    TzdbInnerVarcharRefMaskHeader hdr;
    std::memcpy(&hdr, inner.data(), sizeof(hdr));
    const uint32_t sel_padded = tzdb_align_up_u32((cd.row_count + 3u) / 4u, 8u);
    if (hdr.num_rows != cd.row_count || hdr.ref_col_idx >= num_cols() ||
        hdr.ref_col_idx == col_idx || col_schemas_[hdr.ref_col_idx].logical_type != TZDB_TYPE_VARCHAR ||
        sizeof(hdr) + sel_padded + hdr.exc_inner_bytes > inner.size()) {
        err = "tzdb VARCHAR_REF_MASK header invalid";
        return false;
    }

    std::vector<uint32_t> ref_offs;
    std::vector<uint8_t> ref_bytes;
    std::vector<uint64_t> ref_valid;
    if (!DecodeVarcharRgCpu(hdr.ref_col_idx, rg_idx, ref_offs, ref_bytes, ref_valid, err,
                            prefer_direct, allow_parallel_blocks)) {
        return false;
    }

    std::vector<uint32_t> exc_offs;
    std::vector<uint8_t> exc_bytes;
    std::vector<uint64_t> exc_valid;
    if (hdr.num_exceptions > 0u) {
        TzdbChunkDesc exc_cd;
        std::memset(&exc_cd, 0, sizeof(exc_cd));
        exc_cd.row_count = hdr.num_exceptions;
        exc_cd.inner_codec = hdr.exc_inner_codec;
        exc_cd.outer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
        exc_cd.validity_mode = hdr.exc_val_mode;
        exc_cd.compressed_bytes = hdr.exc_inner_bytes;
        exc_cd.uncompressed_bytes = hdr.exc_inner_bytes;
        if (!DecodeTzdbVarcharChunkCpu(exc_cd, inner.data() + sizeof(hdr) + sel_padded, exc_offs,
                                       exc_bytes, exc_valid, err, allow_parallel_blocks)) {
            return false;
        }
    }

    const uint8_t *sel = inner.data() + sizeof(hdr);
    dst_offsets.resize(static_cast<size_t>(cd.row_count) + 1u);
    dst_offsets[0] = 0u;
    dst_bytes.clear();
    dst_bytes.reserve(hdr.total_raw_bytes);
    dst_valid_bits.assign((cd.row_count + 63u) / 64u, 0ULL);

    uint32_t exc_cur = 0u;
    for (uint32_t r = 0u; r < cd.row_count; ++r) {
        const uint8_t code = (sel[r >> 2u] >> ((r & 3u) * 2u)) & 3u;
        if (code == 1u) {
            if (BitValid(ref_valid.data(), r)) {
                dst_valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                const uint32_t b0 = ref_offs[r];
                const uint32_t b1 = ref_offs[r + 1u];
                if (b1 > b0) {
                    dst_bytes.insert(dst_bytes.end(), ref_bytes.data() + b0, ref_bytes.data() + b1);
                }
            }
        } else if (code == 2u) {
            dst_valid_bits[r >> 6u] |= (1ULL << (r & 63u));
        } else if (code == 3u) {
            if (exc_cur >= hdr.num_exceptions) {
                err = "tzdb VARCHAR_REF_MASK exception cursor overflow";
                return false;
            }
            dst_valid_bits[r >> 6u] |= (1ULL << (r & 63u));
            const uint32_t b0 = exc_offs[exc_cur];
            const uint32_t b1 = exc_offs[exc_cur + 1u];
            if (b1 > b0) {
                dst_bytes.insert(dst_bytes.end(), exc_bytes.data() + b0, exc_bytes.data() + b1);
            }
            ++exc_cur;
        }
        dst_offsets[r + 1u] = static_cast<uint32_t>(dst_bytes.size());
    }
    return true;
}

bool TzdbTableHandle::ReadColumnWaveIntoPinned(uint32_t col_idx, uint32_t rg_begin, uint32_t rg_end,
                                               uint8_t *dst_pinned_4k, size_t dst_cap,
                                               std::vector<uint64_t> &out_offsets,
                                               std::vector<uint8_t> &out_outer_codecs,
                                               std::vector<uint32_t> &out_comp_bytes,
                                               size_t &out_bytes_written, std::string &err) const {
    out_bytes_written = 0u;
    if (col_idx >= num_cols() || rg_begin > rg_end || rg_end > total_rgs_) {
        err = "ReadColumnWaveIntoPinned out-of-range arguments";
        return false;
    }
    const uint32_t wn = rg_end - rg_begin;
    out_offsets.assign(wn, 0ULL);
    out_outer_codecs.assign(wn, static_cast<uint8_t>(TQEX_CODEC_NONE));
    out_comp_bytes.assign(wn, 0u);
    if (wn == 0u) return true;
    if (!EnsureColumnChunksLoaded(col_idx, err)) {
        return false;
    }

    std::vector<uint32_t> rg_ids(wn);
    const bool gpu_zstd = TzdbGpuSupportsZstd();
    bool need_cpu_zstd = false;
    bool has_ref = false;
    for (uint32_t k = 0u; k < wn; ++k) {
        const uint32_t rg = rg_begin + k;
        rg_ids[k] = rg;
        const TzdbChunkDesc &cd = chunk(col_idx, rg);
        if (cd.validity_mode != TZDB_VAL_ALL_NULL && cd.uncompressed_bytes > 0u) {
            if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA ||
                cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK) {
                has_ref = true;
            }
            if (cd.outer_codec == TQEX_CODEC_ZSTD && !gpu_zstd) {
                need_cpu_zstd = true;
            }
        }
    }

    if (has_ref) {
        std::vector<std::vector<uint8_t>> mat_chunks;
        if (!MaterializeRefColumnWave(
                *this, col_idx, rg_ids.data(), wn,
                [this](uint32_t c, std::string &e) { return EnsureColumnChunksLoaded(c, e); },
                mat_chunks, err)) {
            return false;
        }
        size_t cursor = 0u;
        for (uint32_t k = 0u; k < wn; ++k) {
            if (mat_chunks[k].empty()) continue;
            cursor = static_cast<size_t>(tzdb_align_up_u64(cursor, 8u));
            if (cursor + mat_chunks[k].size() > dst_cap) {
                err = "pinned wave buffer capacity exceeded during ref-chunk materialization";
                return false;
            }
            std::memcpy(dst_pinned_4k + cursor, mat_chunks[k].data(), mat_chunks[k].size());
            out_offsets[k] = cursor;
            out_outer_codecs[k] = static_cast<uint8_t>(TQEX_CODEC_NONE);
            out_comp_bytes[k] = static_cast<uint32_t>(mat_chunks[k].size());
            cursor += mat_chunks[k].size();
        }
        out_bytes_written = cursor;
        return true;
    }

    // Plan coalesced O_DIRECT spans ONCE (eliminates duplicate PlanCoalescedSpans + sort!).
    std::vector<ChunkReadItem> items;
    std::vector<CoalescedSpan> spans;
    uint32_t eff_count = 0u;
    if (!PlanCoalescedSpans(*this, col_idx, rg_ids.data(), wn, items, spans, eff_count, err)) {
        return false;
    }
    if (items.empty()) {
        return true;
    }

    size_t est_comp = 0u;
    std::vector<size_t> span_dst_offs(spans.size(), 0u);
    for (size_t s = 0u; s < spans.size(); ++s) {
        est_comp = static_cast<size_t>(tzdb_align_up_u64(est_comp, TZDB_BLOCK_ALIGN));
        span_dst_offs[s] = est_comp;
        est_comp += static_cast<size_t>(spans[s].aligned_len);
    }

    if (!need_cpu_zstd && est_comp <= dst_cap) {
        // Zero-copy O_DIRECT / io_uring read directly into the 4 KiB-aligned pinned ring!
        const bool is_4k = (reinterpret_cast<uintptr_t>(dst_pinned_4k) & (TZDB_BLOCK_ALIGN - 1u)) == 0u;
        std::vector<uint64_t> foffs(spans.size());
        std::vector<uint64_t> flens(spans.size());
        std::vector<void *> dptrs(spans.size());
        for (size_t s = 0u; s < spans.size(); ++s) {
            foffs[s] = spans[s].aligned_off;
            flens[s] = spans[s].aligned_len;
            dptrs[s] = dst_pinned_4k + span_dst_offs[s];
            for (size_t k = spans[s].item_begin; k < spans[s].item_end; ++k) {
                const ChunkReadItem &it = items[k];
                out_offsets[it.req_slot] =
                    static_cast<uint64_t>(span_dst_offs[s]) + (it.file_offset - spans[s].aligned_off);
            }
        }
        if (!ExecuteAlignedReadSpans(foffs, flens, dptrs, is_4k, err, TzdbShouldUseDirectIo(file_size_))) {
            return false;
        }
        for (uint32_t k = 0u; k < wn; ++k) {
            const TzdbChunkDesc &cd = chunk(col_idx, rg_begin + k);
            out_outer_codecs[k] = cd.outer_codec;
            out_comp_bytes[k] = cd.compressed_bytes;
        }
        out_bytes_written = est_comp;
        return true;
    }

    // Zstd without GPU Zstd (or coalesced read spans wider than dst_cap): O_DIRECT read compressed
    // wave into thread-local reusable aligned staging, then persistent-pool parallel
    // L1/L2-cached ZSTD_decompressDCtx + streaming memcpy into the 4 KiB-aligned pinned ring!
    thread_local AlignedBuffer tl_comp_aligned;
    if (!tl_comp_aligned.EnsureCapacity(est_comp, TZDB_BLOCK_ALIGN)) {
        err = "failed to allocate O_DIRECT compressed wave buffer";
        return false;
    }
    std::vector<uint64_t> comp_offs(wn, 0ULL);
    std::vector<uint64_t> foffs(spans.size());
    std::vector<uint64_t> flens(spans.size());
    std::vector<void *> dptrs(spans.size());
    for (size_t s = 0u; s < spans.size(); ++s) {
        foffs[s] = spans[s].aligned_off;
        flens[s] = spans[s].aligned_len;
        dptrs[s] = tl_comp_aligned.ptr + span_dst_offs[s];
        for (size_t k = spans[s].item_begin; k < spans[s].item_end; ++k) {
            const ChunkReadItem &it = items[k];
            comp_offs[it.req_slot] =
                static_cast<uint64_t>(span_dst_offs[s]) + (it.file_offset - spans[s].aligned_off);
        }
    }
    if (!ExecuteAlignedReadSpans(foffs, flens, dptrs, true, err, TzdbShouldUseDirectIo(file_size_))) {
        return false;
    }

    // Both CUDA (cudaHostAllocDefault) and ROCm (hipHostMallocNonCoherent) pinned ring slabs
    // are CPU write-back cached (not write-combining), so decompress directly into dst_pinned_4k
    // with zero intermediate host memcpy!
    return DecompressChunksParallelIntoBuffer(*this, col_idx, rg_ids.data(), wn, tl_comp_aligned.ptr,
                                              comp_offs, gpu_zstd, dst_pinned_4k, dst_cap,
                                              out_offsets, out_outer_codecs, out_comp_bytes,
                                              out_bytes_written, err,
                                              /*dst_is_uncached_wc=*/false);
}

bool TzdbTableHandle::ReadColumnChunksForGpu(uint32_t col_idx, const uint32_t *rg_ids,
                                             uint32_t num_rgs, std::vector<uint8_t> &out_buf,
                                             std::vector<uint64_t> &out_offsets,
                                             std::vector<uint8_t> &out_outer_codecs,
                                             std::vector<uint32_t> &out_comp_bytes,
                                             std::string &err) const {
    if (col_idx >= num_cols()) {
        err = "ReadColumnChunksForGpu column index out of bounds";
        return false;
    }
    if (!EnsureColumnChunksLoaded(col_idx, err)) {
        return false;
    }
    const uint32_t eff_n = (rg_ids == nullptr) ? total_rgs_ : num_rgs;
    const bool gpu_zstd = TzdbGpuSupportsZstd();
    bool need_cpu_zstd = false;
    bool has_ref = false;
    size_t need_dst = 0u;
    const TzdbColSchema &sc = col_schemas_[col_idx];
    for (uint32_t i = 0u; i < eff_n; ++i) {
        const uint32_t rg = rg_ids ? rg_ids[i] : i;
        if (rg >= total_rgs_) {
            err = "ReadColumnChunksForGpu RG index out of bounds";
            return false;
        }
        const TzdbChunkDesc &cd = chunk(col_idx, rg);
        if (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.uncompressed_bytes == 0u) continue;
        need_dst = static_cast<size_t>(tzdb_align_up_u64(need_dst, 8u));
        if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA) {
            has_ref = true;
            const uint32_t vbytes =
                (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(cd.row_count) : 0u;
            const uint32_t db =
                static_cast<uint32_t>(sizeof(TzdbInnerRawFixedHeader)) + cd.row_count * sc.type_width;
            need_dst += (vbytes > 0u) ? (tzdb_align_up_u32(db, 8u) + vbytes) : db;
        } else if (cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK) {
            has_ref = true;
            const uint32_t vbytes =
                (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(cd.row_count) : 0u;
            const uint32_t db = static_cast<uint32_t>(sizeof(TzdbInnerVarcharRawHeader)) +
                                (cd.row_count + 1u) * 4u + cd.extra_u32_1;
            need_dst += (vbytes > 0u) ? (tzdb_align_up_u32(db, 8u) + vbytes) : db;
        } else if (cd.outer_codec == TQEX_CODEC_ZSTD && !gpu_zstd) {
            need_cpu_zstd = true;
            need_dst += cd.uncompressed_bytes;
        } else {
            need_dst += cd.compressed_bytes;
        }
    }

    if (has_ref) {
        out_offsets.assign(eff_n, 0ULL);
        out_outer_codecs.assign(eff_n, static_cast<uint8_t>(TQEX_CODEC_NONE));
        out_comp_bytes.assign(eff_n, 0u);
        std::vector<std::vector<uint8_t>> mat_chunks;
        if (!MaterializeRefColumnWave(
                *this, col_idx, rg_ids, eff_n,
                [this](uint32_t c, std::string &e) { return EnsureColumnChunksLoaded(c, e); },
                mat_chunks, err)) {
            return false;
        }
        out_buf.clear();
        out_buf.reserve(need_dst);
        for (uint32_t i = 0u; i < eff_n; ++i) {
            if (mat_chunks[i].empty()) continue;
            const size_t aligned = static_cast<size_t>(tzdb_align_up_u64(out_buf.size(), 8u));
            out_buf.resize(aligned, 0u);
            out_offsets[i] = out_buf.size();
            out_outer_codecs[i] = static_cast<uint8_t>(TQEX_CODEC_NONE);
            out_comp_bytes[i] = static_cast<uint32_t>(mat_chunks[i].size());
            out_buf.insert(out_buf.end(), mat_chunks[i].begin(), mat_chunks[i].end());
        }
        return true;
    }

    if (!need_cpu_zstd) {
        if (!ReadColumnChunks(col_idx, rg_ids, num_rgs, out_buf, out_offsets, err)) return false;
        out_outer_codecs.resize(eff_n);
        out_comp_bytes.resize(eff_n);
        for (uint32_t i = 0u; i < eff_n; ++i) {
            const uint32_t rg = rg_ids ? rg_ids[i] : i;
            const TzdbChunkDesc &cd = chunk(col_idx, rg);
            out_outer_codecs[i] = cd.outer_codec;
            out_comp_bytes[i] = cd.compressed_bytes;
        }
        return true;
    }

    // Coalesced O_DIRECT read into reusable aligned buffer -> parallel direct Zstd decompress
    // straight into cacheable `out_buf` (eliminates intermediate `comp_buf` + `decomp_cached_buf` copies!).
    std::vector<ChunkReadItem> items;
    std::vector<CoalescedSpan> spans;
    uint32_t eff_count = 0u;
    if (!PlanCoalescedSpans(*this, col_idx, rg_ids, num_rgs, items, spans, eff_count, err)) {
        return false;
    }
    if (items.empty()) {
        out_buf.clear();
        out_offsets.assign(eff_n, 0ULL);
        out_outer_codecs.assign(eff_n, static_cast<uint8_t>(TQEX_CODEC_NONE));
        out_comp_bytes.assign(eff_n, 0u);
        return true;
    }

    size_t est_comp = 0u;
    std::vector<size_t> span_dst_offs(spans.size(), 0u);
    for (size_t s = 0u; s < spans.size(); ++s) {
        est_comp = static_cast<size_t>(tzdb_align_up_u64(est_comp, TZDB_BLOCK_ALIGN));
        span_dst_offs[s] = est_comp;
        est_comp += static_cast<size_t>(spans[s].aligned_len);
    }

    const size_t kMaxTlCompBytes = 64u * 1024u * 1024u;
    thread_local AlignedBuffer tl_comp_aligned;
    AlignedBuffer local_comp_aligned;
    AlignedBuffer &comp_aligned =
        (est_comp <= kMaxTlCompBytes) ? tl_comp_aligned : local_comp_aligned;
    if (!comp_aligned.EnsureCapacity(est_comp, TZDB_BLOCK_ALIGN)) {
        err = "failed to allocate O_DIRECT compressed column buffer";
        return false;
    }

    std::vector<uint64_t> comp_offs(eff_n, 0ULL);
    std::vector<uint64_t> foffs(spans.size());
    std::vector<uint64_t> flens(spans.size());
    std::vector<void *> dptrs(spans.size());
    for (size_t s = 0u; s < spans.size(); ++s) {
        foffs[s] = spans[s].aligned_off;
        flens[s] = spans[s].aligned_len;
        dptrs[s] = comp_aligned.ptr + span_dst_offs[s];
        for (size_t k = spans[s].item_begin; k < spans[s].item_end; ++k) {
            const ChunkReadItem &it = items[k];
            comp_offs[it.req_slot] =
                static_cast<uint64_t>(span_dst_offs[s]) + (it.file_offset - spans[s].aligned_off);
        }
    }
    if (!ExecuteAlignedReadSpans(foffs, flens, dptrs, true, err)) {
        return false;
    }

    out_buf.resize(need_dst);
    size_t written = 0u;
    if (!DecompressChunksParallelIntoBuffer(*this, col_idx, rg_ids, eff_n, comp_aligned.ptr,
                                            comp_offs, gpu_zstd,
                                            out_buf.empty() ? nullptr : out_buf.data(),
                                            out_buf.size(), out_offsets, out_outer_codecs,
                                            out_comp_bytes, written, err,
                                            /*dst_is_uncached_wc=*/false)) {
        return false;
    }
    out_buf.resize(written);
    return true;
}

bool TzdbTableHandle::FetchRowsByIds(const std::vector<uint32_t> &row_ids,
                                     const std::vector<uint32_t> &col_ids, DataChunk &out_chunk,
                                     std::string &err) const {
    std::vector<uint64_t> ids64(row_ids.size());
    for (size_t i = 0; i < row_ids.size(); ++i) {
        ids64[i] = static_cast<uint64_t>(row_ids[i]);
    }
    return FetchRowsByIds64(ids64, col_ids, out_chunk, err);
}

namespace {

// O(1) point-row extraction from an outer-decompressed inner fixed chunk.
// Returns true if handled directly without full-RG materialization; false to use general decoder.
bool TryPointExtractFixedInner(const TzdbChunkDesc &cd, const TzdbColSchema &sc,
                               const uint8_t *in, size_t in_len, uint32_t ir,
                               uint8_t *out_val, bool &out_valid) {
    const uint32_t eb = sc.type_width;
    const uint32_t n = cd.row_count;
    if (ir >= n) return false;
    if (cd.validity_mode == TZDB_VAL_ALL_NULL) {
        out_valid = false;
        return true;
    }
    const uint32_t vbytes = (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(n) : 0u;
    if (vbytes > in_len) return false;
    if (vbytes > 0u) {
        const uint64_t *vbits = reinterpret_cast<const uint64_t *>(in + (in_len - vbytes));
        if (!BitValid(vbits, ir)) {
            out_valid = false;
            return true;
        }
    }
    out_valid = true;

    if (cd.inner_codec == TZDB_INNER_CONSTANT) {
        const uint32_t dbytes = (eb == 16u) ? 16u : 8u;
        if (in_len < dbytes) return false;
        std::memcpy(out_val, in, eb);
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_RAW_FIXED) {
        const size_t hsz = sizeof(TzdbInnerRawFixedHeader);
        if (hsz + static_cast<size_t>(n) * eb + vbytes > in_len) return false;
        std::memcpy(out_val, in + hsz + static_cast<size_t>(ir) * eb, eb);
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_BYTE_SPLIT) {
        TzdbInnerByteSplitHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return false;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint64_t pbytes = static_cast<uint64_t>(hdr.active_bytes) * n;
        if (hdr.num_rows != n || hdr.elem_bytes != eb || hdr.active_bytes == 0u ||
            hdr.active_bytes > eb || sizeof(hdr) + pbytes + vbytes > in_len) {
            return false;
        }
        const uint8_t *planes = in + sizeof(hdr);
        const uint64_t scale_factor =
            ((hdr.flags & TZDB_BS_FLAG_SCALED) != 0u && hdr.scale_factor > 1ULL) ? hdr.scale_factor
                                                                                : 1ULL;
        if ((hdr.flags & TZDB_BS_FLAG_ZIGZAG_DELTA) != 0u) {
            if (eb > 8u) return false;
            uint64_t ssum = 0ULL;
            if (ir > 0u) {
                if (hdr.active_bytes == 1u) {
                    const uint8_t *p0 = planes;
                    for (uint32_t r = 1u; r <= ir; ++r) {
                        const uint64_t zz = static_cast<uint64_t>(p0[r]);
                        ssum += (zz >> 1u) ^ (0ULL - (zz & 1ULL));
                    }
                } else if (hdr.active_bytes == 2u) {
                    const uint8_t *p0 = planes;
                    const uint8_t *p1 = planes + n;
                    for (uint32_t r = 1u; r <= ir; ++r) {
                        const uint64_t zz = static_cast<uint64_t>(p0[r]) |
                                            (static_cast<uint64_t>(p1[r]) << 8u);
                        ssum += (zz >> 1u) ^ (0ULL - (zz & 1ULL));
                    }
                } else if (hdr.active_bytes == 4u) {
                    const uint8_t *p0 = planes;
                    const uint8_t *p1 = planes + n;
                    const uint8_t *p2 = planes + static_cast<size_t>(n) * 2u;
                    const uint8_t *p3 = planes + static_cast<size_t>(n) * 3u;
                    for (uint32_t r = 1u; r <= ir; ++r) {
                        const uint64_t zz = static_cast<uint64_t>(p0[r]) |
                                            (static_cast<uint64_t>(p1[r]) << 8u) |
                                            (static_cast<uint64_t>(p2[r]) << 16u) |
                                            (static_cast<uint64_t>(p3[r]) << 24u);
                        ssum += (zz >> 1u) ^ (0ULL - (zz & 1ULL));
                    }
                } else {
                    for (uint32_t r = 1u; r <= ir; ++r) {
                        uint64_t zz = 0ULL;
                        for (uint32_t b = 0u; b < hdr.active_bytes; ++b) {
                            zz |= static_cast<uint64_t>(planes[static_cast<size_t>(b) * n + r])
                                  << (b * 8u);
                        }
                        ssum += (zz >> 1u) ^ (0ULL - (zz & 1ULL));
                    }
                }
            }
            const uint64_t val = hdr.base_val + ssum * scale_factor;
            std::memcpy(out_val, &val, eb);
            return true;
        }
        if (eb == 16u) {
            std::memset(out_val, 0, 16u);
            for (uint32_t b = 0u; b < hdr.active_bytes; ++b) {
                out_val[b] = planes[static_cast<size_t>(b) * n + ir];
            }
            return true;
        }
        uint64_t delta = 0ULL;
        for (uint32_t b = 0u; b < hdr.active_bytes; ++b) {
            delta |= static_cast<uint64_t>(planes[static_cast<size_t>(b) * n + ir]) << (b * 8u);
        }
        const uint64_t val = hdr.base_val + delta * scale_factor;
        std::memcpy(out_val, &val, eb);
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_DICT_BYTE_SPLIT) {
        TzdbInnerDictBsHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return false;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t dpadded = tzdb_align_up_u32(hdr.num_dict * eb, 8u);
        const uint64_t cbytes = static_cast<uint64_t>(hdr.code_bytes) * n;
        if (hdr.num_dict == 0u || hdr.num_rows != n || hdr.elem_bytes != eb ||
            (hdr.code_bytes != 1u && hdr.code_bytes != 2u) ||
            sizeof(hdr) + dpadded + cbytes + vbytes > in_len) {
            return false;
        }
        const uint8_t *dvals = in + sizeof(hdr);
        const uint8_t *cp = dvals + dpadded;
        uint32_t code = static_cast<uint32_t>(cp[ir]);
        if (hdr.code_bytes >= 2u) {
            code |= static_cast<uint32_t>(cp[static_cast<size_t>(n) + ir]) << 8u;
        }
        if (code >= hdr.num_dict) return false;
        std::memcpy(out_val, dvals + static_cast<size_t>(code) * eb, eb);
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_FOR_BP) {
        TzdbInnerForBpHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return false;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t pbytes = tzdb_bitpack_bytes_u64(n, hdr.bit_width);
        if (hdr.num_rows != n || hdr.elem_bytes != eb || hdr.bit_width > 64u ||
            sizeof(hdr) + pbytes + vbytes > in_len) {
            return false;
        }
        uint64_t base_u = 0ULL;
        std::memcpy(&base_u, &hdr.base_val, 8u);
        uint64_t delta = 0ULL;
        const uint32_t bw = hdr.bit_width;
        if (bw > 0u) {
            const uint8_t *packed = in + sizeof(hdr);
            const uint64_t bit_pos = static_cast<uint64_t>(ir) * bw;
            if (bw <= 32u) {
                const uint32_t wi = static_cast<uint32_t>(bit_pos >> 5u);
                const uint32_t sh = static_cast<uint32_t>(bit_pos & 31ULL);
                uint32_t w0 = 0u;
                std::memcpy(&w0, packed + static_cast<size_t>(wi) * 4u, 4u);
                uint64_t v = static_cast<uint64_t>(w0 >> sh);
                if (sh + bw > 32u) {
                    uint32_t w1 = 0u;
                    std::memcpy(&w1, packed + static_cast<size_t>(wi + 1u) * 4u, 4u);
                    v |= static_cast<uint64_t>(w1) << (32u - sh);
                }
                const uint64_t mask = (bw == 32u) ? 0xFFFFFFFFULL : ((1ULL << bw) - 1ULL);
                delta = v & mask;
            } else {
                const uint32_t wi = static_cast<uint32_t>(bit_pos >> 6u);
                const uint32_t sh = static_cast<uint32_t>(bit_pos & 63ULL);
                uint64_t w0 = 0ULL;
                std::memcpy(&w0, packed + static_cast<size_t>(wi) * 8u, 8u);
                uint64_t v = (w0 >> sh);
                if (sh + bw > 64u) {
                    uint64_t w1 = 0ULL;
                    std::memcpy(&w1, packed + static_cast<size_t>(wi + 1u) * 8u, 8u);
                    v |= (w1 << (64u - sh));
                }
                const uint64_t mask = (bw == 64u) ? ~0ULL : ((1ULL << bw) - 1ULL);
                delta = v & mask;
            }
        }
        const uint64_t val = base_u + delta;
        std::memcpy(out_val, &val, eb);
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_DELTA_FOR_BP) {
        TzdbInnerDeltaForBpHeader hdr;
        if (in_len < sizeof(hdr) + vbytes || eb > 8u) return false;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t nd = (n > 1u) ? (n - 1u) : 0u;
        const uint32_t pbytes = tzdb_bitpack_bytes_u64(nd, hdr.bit_width);
        if (hdr.num_rows != n || hdr.elem_bytes != eb || hdr.bit_width > 64u ||
            sizeof(hdr) + pbytes + vbytes > in_len) {
            return false;
        }
        uint64_t first_u = 0ULL;
        uint64_t min_d_u = 0ULL;
        std::memcpy(&first_u, &hdr.first_val, 8u);
        std::memcpy(&min_d_u, &hdr.min_delta, 8u);
        uint64_t diff_sum = 0ULL;
        const uint32_t bw = hdr.bit_width;
        if (ir > 0u && bw > 0u) {
            const uint8_t *packed = in + sizeof(hdr);
            if (bw <= 32u) {
                const uint32_t nwords = pbytes / 4u;
                const uint64_t mask = (bw == 32u) ? 0xFFFFFFFFULL : ((1ULL << bw) - 1ULL);
                uint64_t bitbuf = 0ULL;
                uint32_t avail = 0u;
                uint32_t widx = 0u;
                for (uint32_t k = 0u; k < ir; ++k) {
                    if (avail < bw) {
                        uint32_t w = 0u;
                        if (widx < nwords) {
                            std::memcpy(&w, packed + static_cast<size_t>(widx) * 4u, 4u);
                            ++widx;
                        }
                        bitbuf |= static_cast<uint64_t>(w) << avail;
                        avail += 32u;
                    }
                    diff_sum += (bitbuf & mask);
                    bitbuf >>= bw;
                    avail -= bw;
                }
            } else {
                const uint64_t mask = (bw == 64u) ? ~0ULL : ((1ULL << bw) - 1ULL);
                for (uint32_t k = 0u; k < ir; ++k) {
                    const uint64_t bp = static_cast<uint64_t>(k) * bw;
                    const uint32_t wi = static_cast<uint32_t>(bp >> 6u);
                    const uint32_t sh = static_cast<uint32_t>(bp & 63ULL);
                    uint64_t w0 = 0ULL;
                    std::memcpy(&w0, packed + static_cast<size_t>(wi) * 8u, 8u);
                    uint64_t v = w0 >> sh;
                    if (sh + bw > 64u) {
                        uint64_t w1 = 0ULL;
                        std::memcpy(&w1, packed + static_cast<size_t>(wi + 1u) * 8u, 8u);
                        v |= (w1 << (64u - sh));
                    }
                    diff_sum += (v & mask);
                }
            }
        }
        const uint64_t val = first_u + static_cast<uint64_t>(ir) * min_d_u + diff_sum;
        std::memcpy(out_val, &val, eb);
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_RLE) {
        TzdbInnerRleHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return false;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t vpadded = tzdb_align_up_u32(hdr.num_runs * eb, 4u);
        if (hdr.num_rows != n || hdr.elem_bytes != eb || hdr.num_runs == 0u ||
            sizeof(hdr) + vpadded + static_cast<size_t>(hdr.num_runs) * 4u + vbytes > in_len) {
            return false;
        }
        const uint8_t *rv = in + sizeof(hdr);
        const uint32_t *rl = reinterpret_cast<const uint32_t *>(rv + vpadded);
        uint32_t acc = 0u;
        for (uint32_t r = 0u; r < hdr.num_runs; ++r) {
            const uint32_t len = rl[r];
            if (ir < acc + len) {
                std::memcpy(out_val, rv + static_cast<size_t>(r) * eb, eb);
                return true;
            }
            acc += len;
        }
        return false;
    }
    if (cd.inner_codec == TZDB_INNER_DICT_BP) {
        TzdbInnerDictBpHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return false;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t dict_padded = tzdb_align_up_u32(hdr.num_dict * eb, 4u);
        const uint32_t pbytes = tzdb_bitpack_bytes_u32(n, hdr.bit_width);
        if (hdr.num_dict == 0u || hdr.num_rows != n || hdr.elem_bytes != eb ||
            hdr.bit_width > 32u || sizeof(hdr) + dict_padded + pbytes + vbytes > in_len) {
            return false;
        }
        const uint8_t *dvals = in + sizeof(hdr);
        const uint8_t *packed = dvals + dict_padded;
        const uint32_t code = tzdb_unpack_u32(packed, ir, hdr.bit_width);
        if (code >= hdr.num_dict) return false;
        std::memcpy(out_val, dvals + static_cast<size_t>(code) * eb, eb);
        return true;
    }
    return false;
}

// Counts 2-bit selector code == 3 entries preceding row `ir` in VARCHAR_REF_MASK.
uint32_t CountRefMaskExceptionsBefore(const uint8_t *sel, uint32_t ir) {
    uint32_t count = 0u;
    const uint32_t full_words = ir >> 5u;
    for (uint32_t w = 0u; w < full_words; ++w) {
        uint64_t word = 0ULL;
        std::memcpy(&word, sel + static_cast<size_t>(w) * 8u, 8u);
        const uint64_t both_ones = word & (word >> 1u) & 0x5555555555555555ULL;
        count += static_cast<uint32_t>(TzdbPopcount64(both_ones));
    }
    for (uint32_t r = full_words << 5u; r < ir; ++r) {
        if (((sel[r >> 2u] >> ((r & 3u) * 2u)) & 3u) == 3u) {
            ++count;
        }
    }
    return count;
}

// Helper: O(1) (<=16 step) extraction of entry `code` from a Front-Coded restart stream.
bool ExtractFcEntryPoint(const uint8_t *fc, uint32_t fc_bytes, const uint8_t *ro_ptr,
                         uint32_t dict_entries, uint32_t restart_interval, uint32_t code,
                         std::string &scratch_out) {
    if (code == 0u || code >= dict_entries || restart_interval == 0u) return false;
    const uint32_t g = code / restart_interval;
    const uint32_t e_begin = g * restart_interval;
    uint32_t fpos = tzdb_read_u32_le(ro_ptr + static_cast<size_t>(g) * 4u);
    if (fpos > fc_bytes) return false;
    scratch_out.clear();
    for (uint32_t e = e_begin; e <= code; ++e) {
        if (fpos + 2u > fc_bytes) return false;
        const uint32_t lcp = fc[fpos++];
        uint32_t slen = fc[fpos++];
        if (slen == 255u) {
            if (fpos + 4u > fc_bytes) return false;
            slen = tzdb_read_u32_le(fc + fpos);
            fpos += 4u;
        }
        if (lcp > scratch_out.size() || slen > fc_bytes - fpos) return false;
        scratch_out.resize(lcp);
        if (slen > 0u) {
            scratch_out.append(reinterpret_cast<const char *>(fc + fpos), slen);
        }
        fpos += slen;
    }
    return true;
}

// O(1) point-row extraction from an outer-decompressed inner VARCHAR chunk.
bool TryPointExtractVarcharInner(const TzdbChunkDesc &cd, const uint8_t *in, size_t in_len,
                                 uint32_t ir, const uint8_t *&out_ptr, uint32_t &out_len,
                                 bool &out_valid, std::string &scratch_out) {
    const uint32_t n = cd.row_count;
    if (ir >= n) return false;
    out_ptr = nullptr;
    out_len = 0u;
    if (cd.validity_mode == TZDB_VAL_ALL_NULL) {
        out_valid = false;
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
        const uint32_t vbytes =
            (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(n) : 0u;
        if (in_len < sizeof(TzdbInnerVarcharConstHeader) + vbytes) return false;
        TzdbInnerVarcharConstHeader hdr;
        std::memcpy(&hdr, in, sizeof(hdr));
        if (hdr.num_rows != n || sizeof(hdr) + hdr.str_len + vbytes > in_len) return false;
        if (vbytes > 0u) {
            const uint64_t *vbits = reinterpret_cast<const uint64_t *>(in + (in_len - vbytes));
            if (!BitValid(vbits, ir)) {
                out_valid = false;
                return true;
            }
        }
        out_valid = true;
        out_ptr = (hdr.str_len > 0u) ? (in + sizeof(hdr)) : nullptr;
        out_len = hdr.str_len;
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_VARCHAR_RAW) {
        const uint32_t vbytes =
            (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(n) : 0u;
        if (in_len < sizeof(TzdbInnerVarcharRawHeader) + vbytes) return false;
        TzdbInnerVarcharRawHeader hdr;
        std::memcpy(&hdr, in, sizeof(hdr));
        const size_t off_bytes = (static_cast<size_t>(n) + 1u) * 4u;
        if (hdr.num_rows != n || sizeof(hdr) + off_bytes + hdr.total_bytes + vbytes > in_len) {
            return false;
        }
        if (vbytes > 0u) {
            const uint64_t *vbits = reinterpret_cast<const uint64_t *>(in + (in_len - vbytes));
            if (!BitValid(vbits, ir)) {
                out_valid = false;
                return true;
            }
        }
        uint32_t b0 = 0u, b1 = 0u;
        std::memcpy(&b0, in + sizeof(hdr) + static_cast<size_t>(ir) * 4u, 4u);
        std::memcpy(&b1, in + sizeof(hdr) + static_cast<size_t>(ir + 1u) * 4u, 4u);
        if (b0 > b1 || b1 > hdr.total_bytes) return false;
        out_valid = true;
        out_len = b1 - b0;
        out_ptr = (out_len > 0u) ? (in + sizeof(hdr) + off_bytes + b0) : nullptr;
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT) {
        if (in_len < sizeof(TzdbInnerVarcharFcDictHeader)) return false;
        TzdbInnerVarcharFcDictHeader fh;
        std::memcpy(&fh, in, sizeof(fh));
        if (fh.dict_entries == 0u || fh.restart_interval == 0u || fh.bit_width > 32u) return false;
        const uint32_t ng = (fh.dict_entries + fh.restart_interval - 1u) / fh.restart_interval;
        const size_t off_ro = sizeof(fh);
        const size_t off_roo = off_ro + static_cast<size_t>(ng) * 4u;
        const size_t off_fc = off_roo + static_cast<size_t>(ng) * 4u;
        const size_t off_codes = off_fc + tzdb_align_up_u32(fh.fc_stream_bytes, 4u);
        if (off_codes + fh.codes_bytes > in_len ||
            fh.codes_bytes < tzdb_bitpack_bytes_u32(n, fh.bit_width)) {
            return false;
        }
        const uint32_t code = tzdb_unpack_u32(in + off_codes, ir, fh.bit_width);
        if (code >= fh.dict_entries) return false;
        if (code == 0u) {
            out_valid = false;
            return true;
        }
        if (!ExtractFcEntryPoint(in + off_fc, fh.fc_stream_bytes, in + off_ro, fh.dict_entries,
                                 fh.restart_interval, code, scratch_out)) {
            return false;
        }
        out_valid = true;
        out_len = static_cast<uint32_t>(scratch_out.size());
        out_ptr = (out_len > 0u) ? reinterpret_cast<const uint8_t *>(scratch_out.data()) : nullptr;
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
        if (in_len < sizeof(TzdbInnerVarcharDictSubstreamHeader)) return false;
        TzdbInnerVarcharDictSubstreamHeader sh;
        std::memcpy(&sh, in, sizeof(sh));
        const uint64_t codes_bytes = static_cast<uint64_t>(sh.code_bytes) * n;
        if (sh.num_rows != n || sh.dict_entries == 0u || sh.code_bytes < 1u || sh.code_bytes > 3u) {
            return false;
        }
        const size_t off_ends = sizeof(sh);
        if (sh.ends_mode == 2u) {
            const uint32_t ng =
                (sh.dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) / TZDB_FC_RESTART_INTERVAL;
            const size_t off_fc = off_ends + tzdb_align_up_u64(sh.ends_bytes, 8u);
            const size_t off_codes = off_fc + tzdb_align_up_u64(sh.fc_stream_bytes, 8u);
            if (sh.bytes_backwards != 2u || sh.ends_bytes != ng * 8u ||
                off_codes + codes_bytes > in_len) {
                return false;
            }
            const uint8_t *cp = in + off_codes;
            uint32_t code = static_cast<uint32_t>(cp[ir]);
            if (sh.code_bytes >= 2u) {
                code |= static_cast<uint32_t>(cp[static_cast<size_t>(n) + ir]) << 8u;
            }
            if (sh.code_bytes >= 3u) {
                code |= static_cast<uint32_t>(cp[static_cast<size_t>(n) * 2u + ir]) << 16u;
            }
            if (code >= sh.dict_entries) return false;
            if (code == 0u) {
                out_valid = false;
                return true;
            }
            if (!ExtractFcEntryPoint(in + off_fc, sh.fc_stream_bytes, in + off_ends,
                                     sh.dict_entries, TZDB_FC_RESTART_INTERVAL, code,
                                     scratch_out)) {
                return false;
            }
            out_valid = true;
            out_len = static_cast<uint32_t>(scratch_out.size());
            out_ptr =
                (out_len > 0u) ? reinterpret_cast<const uint8_t *>(scratch_out.data()) : nullptr;
            return true;
        }
        const uint32_t exp_ends_bytes =
            (sh.ends_mode == 1u) ? (sh.dict_entries * 2u) : (sh.dict_entries * 4u);
        const size_t off_bytes = off_ends + tzdb_align_up_u64(sh.ends_bytes, 8u);
        const size_t off_codes = off_bytes + tzdb_align_up_u64(sh.total_dict_bytes, 8u);
        if ((sh.ends_mode != 0u && sh.ends_mode != 1u) || sh.ends_bytes != exp_ends_bytes ||
            off_codes + codes_bytes > in_len) {
            return false;
        }
        const uint8_t *cp = in + off_codes;
        uint32_t code = static_cast<uint32_t>(cp[ir]);
        if (sh.code_bytes >= 2u) {
            code |= static_cast<uint32_t>(cp[static_cast<size_t>(n) + ir]) << 8u;
        }
        if (sh.code_bytes >= 3u) {
            code |= static_cast<uint32_t>(cp[static_cast<size_t>(n) * 2u + ir]) << 16u;
        }
        if (code >= sh.dict_entries) return false;
        if (code == 0u) {
            out_valid = false;
            return true;
        }
        uint32_t e0 = 0u, e1 = 0u;
        if (sh.ends_mode == 0u) {
            std::memcpy(&e0, in + off_ends + static_cast<size_t>(code - 1u) * 4u, 4u);
            std::memcpy(&e1, in + off_ends + static_cast<size_t>(code) * 4u, 4u);
        } else {
            const uint16_t *lens = reinterpret_cast<const uint16_t *>(in + off_ends);
            uint32_t acc = 0u;
            for (uint32_t e = 0u; e < code; ++e) acc += static_cast<uint32_t>(lens[e]);
            e0 = acc;
            e1 = acc + static_cast<uint32_t>(lens[code]);
        }
        if (e0 > e1 || e1 > sh.total_dict_bytes) return false;
        out_valid = true;
        out_len = e1 - e0;
        if (out_len > 0u) {
            const uint8_t *db = in + off_bytes;
            out_ptr = (sh.bytes_backwards != 0u) ? (db + (sh.total_dict_bytes - e1)) : (db + e0);
        }
        return true;
    }
    return false;
}

// ============================================================================
// Sharded Bounded Micro-Block Point Cache & Selective Outer-Block Point Reader
// (Reads & decompresses ONLY the exact micro-blocks needed by point lookups,
//  skipping 90-95% of outer decompression & I/O on wide multi-block chunks.)
// ============================================================================

struct PointFrameMeta {
    uint32_t hdr_total;
    uint32_t uncompressed_bytes;
    std::vector<TzdbOuterBlockDesc> bdescs;
    std::vector<uint32_t> blk_dst_offs;

    PointFrameMeta() : hdr_total(0u), uncompressed_bytes(0u) {}
};

struct PointFrameKey {
    uint64_t table_hash;
    uint32_t col_idx;
    uint32_t rg_idx;

    bool operator==(const PointFrameKey &o) const {
        return table_hash == o.table_hash && col_idx == o.col_idx && rg_idx == o.rg_idx;
    }
};

struct PointFrameKeyHash {
    size_t operator()(const PointFrameKey &k) const {
        uint64_t h = k.table_hash ^ (static_cast<uint64_t>(k.col_idx) << 32u) ^
                     static_cast<uint64_t>(k.rg_idx);
        return static_cast<size_t>(tzdb_mix64(h));
    }
};

struct PointBlockKey {
    uint64_t table_hash;
    uint32_t col_idx;
    uint32_t rg_idx;
    uint32_t blk_idx;

    bool operator==(const PointBlockKey &o) const {
        return table_hash == o.table_hash && col_idx == o.col_idx && rg_idx == o.rg_idx &&
               blk_idx == o.blk_idx;
    }
};

struct PointBlockKeyHash {
    size_t operator()(const PointBlockKey &k) const {
        uint64_t h = k.table_hash ^
                     (static_cast<uint64_t>(k.col_idx) * 0x9E3779B97F4A7C15ULL) ^
                     (static_cast<uint64_t>(k.rg_idx) * 0xBF58476D1CE4E5B9ULL) ^
                     (static_cast<uint64_t>(k.blk_idx) * 0x94D049BB133111EBULL);
        return static_cast<size_t>(tzdb_mix64(h));
    }
};

class ShardedPointBlockCache {
public:
    static const size_t kNumShards = 32u;
    static const size_t kMaxBytesPerShard = 16ULL << 20; // 512 MiB total across 32 shards
    static const size_t kMaxFramesPerShard = 4096u;

    std::shared_ptr<const PointFrameMeta> GetFrame(uint64_t th, uint32_t col, uint32_t rg) {
        Shard &sh = shards_[ShardIdx(col, rg)];
        PointFrameKey key{th, col, rg};
        std::lock_guard<std::mutex> lk(sh.mu);
        auto it = sh.frame_map.find(key);
        if (it == sh.frame_map.end()) {
            return std::shared_ptr<const PointFrameMeta>();
        }
        sh.frame_lru.splice(sh.frame_lru.begin(), sh.frame_lru, it->second);
        return it->second->second;
    }

    void PutFrame(uint64_t th, uint32_t col, uint32_t rg,
                  const std::shared_ptr<const PointFrameMeta> &fm) {
        if (!fm) return;
        Shard &sh = shards_[ShardIdx(col, rg)];
        PointFrameKey key{th, col, rg};
        std::lock_guard<std::mutex> lk(sh.mu);
        auto it = sh.frame_map.find(key);
        if (it != sh.frame_map.end()) {
            sh.frame_lru.splice(sh.frame_lru.begin(), sh.frame_lru, it->second);
            return;
        }
        while (sh.frame_lru.size() >= kMaxFramesPerShard && !sh.frame_lru.empty()) {
            sh.frame_map.erase(sh.frame_lru.back().first);
            sh.frame_lru.pop_back();
        }
        sh.frame_lru.push_front(std::make_pair(key, fm));
        sh.frame_map[key] = sh.frame_lru.begin();
    }

    std::shared_ptr<const RawPodBuf<uint8_t>> GetBlock(uint64_t th, uint32_t col, uint32_t rg,
                                                       uint32_t blk) {
        Shard &sh = shards_[ShardIdx(col, rg)];
        PointBlockKey key{th, col, rg, blk};
        std::lock_guard<std::mutex> lk(sh.mu);
        auto it = sh.block_map.find(key);
        if (it == sh.block_map.end()) {
            return std::shared_ptr<const RawPodBuf<uint8_t>>();
        }
        sh.block_lru.splice(sh.block_lru.begin(), sh.block_lru, it->second);
        return it->second->second;
    }

    void PutBlock(uint64_t th, uint32_t col, uint32_t rg, uint32_t blk,
                  const std::shared_ptr<const RawPodBuf<uint8_t>> &buf) {
        if (!buf) return;
        const size_t entry_bytes = buf->size();
        if (entry_bytes > (kMaxBytesPerShard >> 2u)) return;
        Shard &sh = shards_[ShardIdx(col, rg)];
        PointBlockKey key{th, col, rg, blk};
        std::lock_guard<std::mutex> lk(sh.mu);
        auto it = sh.block_map.find(key);
        if (it != sh.block_map.end()) {
            sh.block_lru.splice(sh.block_lru.begin(), sh.block_lru, it->second);
            return;
        }
        while (sh.block_bytes + entry_bytes > kMaxBytesPerShard && !sh.block_lru.empty()) {
            const auto &back = sh.block_lru.back();
            sh.block_bytes -= back.second ? back.second->size() : 0u;
            sh.block_map.erase(back.first);
            sh.block_lru.pop_back();
        }
        sh.block_lru.push_front(std::make_pair(key, buf));
        sh.block_map[key] = sh.block_lru.begin();
        sh.block_bytes += entry_bytes;
    }

    void Clear() {
        for (size_t i = 0u; i < kNumShards; ++i) {
            std::lock_guard<std::mutex> lk(shards_[i].mu);
            shards_[i].frame_map.clear();
            shards_[i].frame_lru.clear();
            shards_[i].block_map.clear();
            shards_[i].block_lru.clear();
            shards_[i].block_bytes = 0u;
        }
    }

private:
    static inline size_t ShardIdx(uint32_t col, uint32_t rg) {
        return static_cast<size_t>(((col * 2654435761u) ^ (rg * 2246822519u)) &
                                   static_cast<uint32_t>(kNumShards - 1u));
    }

    struct Shard {
        std::mutex mu;
        std::list<std::pair<PointFrameKey, std::shared_ptr<const PointFrameMeta>>> frame_lru;
        std::unordered_map<
            PointFrameKey,
            std::list<std::pair<PointFrameKey, std::shared_ptr<const PointFrameMeta>>>::iterator,
            PointFrameKeyHash>
            frame_map;
        std::list<std::pair<PointBlockKey, std::shared_ptr<const RawPodBuf<uint8_t>>>> block_lru;
        std::unordered_map<
            PointBlockKey,
            std::list<std::pair<PointBlockKey,
                                std::shared_ptr<const RawPodBuf<uint8_t>>>>::iterator,
            PointBlockKeyHash>
            block_map;
        size_t block_bytes;

        Shard() : block_bytes(0u) {}
    };

    Shard shards_[kNumShards];
};

inline ShardedPointBlockCache &PointBlockCacheInstance() {
    static ShardedPointBlockCache *inst = new ShardedPointBlockCache();
    return *inst;
}

class PointOuterBlockReader {
public:
    PointOuterBlockReader()
        : fd_(-1), file_size_(0ULL), table_hash_(0ULL), col_idx_(0u), rg_idx_(0u), ready_(false) {
        std::memset(&cd_, 0, sizeof(cd_));
    }

    bool Init(int fd, uint64_t file_size, uint64_t table_hash, uint32_t col_idx, uint32_t rg_idx,
              const TzdbChunkDesc &cd, std::string &err, bool &io_failed) {
        ready_ = false;
        io_failed = false;
        if (fd < 0 || cd.outer_codec == TQEX_CODEC_NONE || cd.uncompressed_bytes == 0u ||
            cd.compressed_bytes < sizeof(TzdbOuterFrameHeader)) {
            return false;
        }
        if (cd.file_offset > file_size ||
            static_cast<uint64_t>(cd.compressed_bytes) > file_size - cd.file_offset) {
            err = "tzdb chunk file offset out of bounds";
            io_failed = true;
            return false;
        }
        fd_ = fd;
        file_size_ = file_size;
        table_hash_ = table_hash;
        col_idx_ = col_idx;
        rg_idx_ = rg_idx;
        cd_ = cd;

        ShardedPointBlockCache &cache = PointBlockCacheInstance();
        fm_ = cache.GetFrame(table_hash_, col_idx_, rg_idx_);
        if (!fm_) {
            uint8_t stack_hdr[4096];
            const uint32_t prefix_len = std::min<uint32_t>(cd.compressed_bytes, 4096u);
            if (!PreadAll(fd_, stack_hdr, prefix_len, cd.file_offset, err)) {
                io_failed = true;
                return false;
            }
            TzdbOuterFrameHeader fhdr;
            std::memcpy(&fhdr, stack_hdr, sizeof(fhdr));
            if (fhdr.magic != TZDB_OUTER_FRAME_MAGIC || fhdr.num_blocks == 0u ||
                fhdr.uncompressed_bytes != cd.uncompressed_bytes) {
                return false;
            }
            const uint64_t hdr_total64 =
                sizeof(TzdbOuterFrameHeader) +
                static_cast<uint64_t>(fhdr.num_blocks) * sizeof(TzdbOuterBlockDesc);
            if (hdr_total64 > cd.compressed_bytes) {
                return false;
            }
            const uint32_t hdr_total = static_cast<uint32_t>(hdr_total64);
            const uint8_t *hdr_ptr = stack_hdr;
            if (hdr_total > prefix_len) {
                RawPodBuf<uint8_t> &scratch = GetThreadLocalZstdCtx().point_comp_scratch;
                scratch.resize_uninit(hdr_total);
                if (!PreadAll(fd_, scratch.data(), hdr_total, cd.file_offset, err)) {
                    io_failed = true;
                    return false;
                }
                hdr_ptr = scratch.data();
            }

            auto meta = std::make_shared<PointFrameMeta>();
            meta->hdr_total = hdr_total;
            meta->uncompressed_bytes = cd.uncompressed_bytes;
            meta->bdescs.resize(fhdr.num_blocks);
            meta->blk_dst_offs.resize(static_cast<size_t>(fhdr.num_blocks) + 1u);
            std::memcpy(meta->bdescs.data(), hdr_ptr + sizeof(fhdr),
                        static_cast<size_t>(fhdr.num_blocks) * sizeof(TzdbOuterBlockDesc));
            const uint64_t pay_avail = static_cast<uint64_t>(cd.compressed_bytes) - hdr_total;
            uint32_t dst_pos = 0u;
            for (uint32_t b = 0u; b < fhdr.num_blocks; ++b) {
                const TzdbOuterBlockDesc &bd = meta->bdescs[b];
                if (static_cast<uint64_t>(bd.payload_offset) > pay_avail ||
                    static_cast<uint64_t>(bd.compressed_bytes) > pay_avail - bd.payload_offset ||
                    bd.uncompressed_bytes > cd.uncompressed_bytes - dst_pos) {
                    return false;
                }
                meta->blk_dst_offs[b] = dst_pos;
                dst_pos += bd.uncompressed_bytes;
            }
            if (dst_pos != cd.uncompressed_bytes) {
                return false;
            }
            meta->blk_dst_offs[fhdr.num_blocks] = dst_pos;
            cache.PutFrame(table_hash_, col_idx_, rg_idx_, meta);
            fm_ = std::move(meta);
        }

        local_blks_.assign(fm_->bdescs.size(), std::shared_ptr<const RawPodBuf<uint8_t>>());
        ready_ = true;
        return true;
    }

    bool ready() const { return ready_; }
    uint32_t uncompressed_bytes() const { return fm_ ? fm_->uncompressed_bytes : 0u; }

    const uint8_t *GetBlock(uint32_t blk_idx, std::string &err, bool &io_failed) {
        if (!ready_ || blk_idx >= fm_->bdescs.size()) return nullptr;
        if (local_blks_[blk_idx]) {
            return local_blks_[blk_idx]->data();
        }
        ShardedPointBlockCache &cache = PointBlockCacheInstance();
        auto cached = cache.GetBlock(table_hash_, col_idx_, rg_idx_, blk_idx);
        if (cached) {
            local_blks_[blk_idx] = cached;
            return cached->data();
        }

        const TzdbOuterBlockDesc &bd = fm_->bdescs[blk_idx];
        const uint64_t blk_file_off =
            cd_.file_offset + static_cast<uint64_t>(fm_->hdr_total) + bd.payload_offset;
        auto blk_buf = std::make_shared<RawPodBuf<uint8_t>>();
        blk_buf->resize_uninit(bd.uncompressed_bytes);
        if (bd.uncompressed_bytes > 0u) {
            if (bd.codec == TQEX_CODEC_NONE) {
                if (bd.compressed_bytes != bd.uncompressed_bytes) {
                    err = "tzdb outer raw micro-block size mismatch";
                    io_failed = true;
                    return nullptr;
                }
                if (!PreadAll(fd_, blk_buf->data(), bd.compressed_bytes, blk_file_off, err)) {
                    io_failed = true;
                    return nullptr;
                }
            } else {
                RawPodBuf<uint8_t> &comp = GetThreadLocalZstdCtx().point_comp_scratch;
                comp.resize_uninit(bd.compressed_bytes);
                if (!PreadAll(fd_, comp.data(), bd.compressed_bytes, blk_file_off, err)) {
                    io_failed = true;
                    return nullptr;
                }
                const int32_t rc = FallbackCpuBlockDecompress(
                    static_cast<int32_t>(bd.codec), comp.data(), bd.compressed_bytes,
                    blk_buf->data(), bd.uncompressed_bytes);
                if (rc != TQEX_CODEC_OK) {
                    err = "tzdb selective block decompress failed with status " +
                          std::to_string(rc);
                    io_failed = true;
                    return nullptr;
                }
            }
        }
        cache.PutBlock(table_hash_, col_idx_, rg_idx_, blk_idx, blk_buf);
        local_blks_[blk_idx] = blk_buf;
        return blk_buf->data();
    }

    uint32_t FindBlockForOffset(uint32_t off) const {
        const auto &offs = fm_->blk_dst_offs;
        auto it = std::upper_bound(offs.begin(), offs.end(), off);
        return static_cast<uint32_t>((it - offs.begin()) - 1);
    }

    bool ReadRange(uint32_t off, uint32_t len, uint8_t *dst, std::string &err, bool &io_failed) {
        if (!ready_ || off > fm_->uncompressed_bytes || len > fm_->uncompressed_bytes - off) {
            return false;
        }
        if (len == 0u) return true;
        uint32_t blk = FindBlockForOffset(off);
        uint32_t rem = len;
        uint32_t cur = off;
        uint8_t *out = dst;
        while (rem > 0u && blk < fm_->bdescs.size()) {
            const uint32_t b_start = fm_->blk_dst_offs[blk];
            const uint32_t b_end = fm_->blk_dst_offs[blk + 1u];
            const uint32_t in_blk = cur - b_start;
            const uint32_t avail = b_end - cur;
            const uint32_t take = (rem < avail) ? rem : avail;
            const uint8_t *bp = GetBlock(blk, err, io_failed);
            if (!bp) return false;
            std::memcpy(out, bp + in_blk, take);
            out += take;
            cur += take;
            rem -= take;
            ++blk;
        }
        return rem == 0u;
    }

    bool ReadByte(uint32_t off, uint8_t &out_b, std::string &err, bool &io_failed) {
        if (!ready_ || off >= fm_->uncompressed_bytes) return false;
        const uint32_t blk = FindBlockForOffset(off);
        const uint8_t *bp = GetBlock(blk, err, io_failed);
        if (!bp) return false;
        out_b = bp[off - fm_->blk_dst_offs[blk]];
        return true;
    }

    bool SumU16LensPrefix(uint32_t off_ends, uint32_t code, uint32_t &out_e0, uint32_t &out_e1,
                          std::string &err, bool &io_failed) {
        const uint64_t need_end64 =
            static_cast<uint64_t>(off_ends) + (static_cast<uint64_t>(code) + 1ULL) * 2ULL;
        if (!ready_ || need_end64 > fm_->uncompressed_bytes) return false;
        const uint32_t need_end = static_cast<uint32_t>(need_end64);
        const uint32_t b0 = FindBlockForOffset(off_ends);
        if (need_end <= fm_->blk_dst_offs[b0 + 1u]) {
            const uint8_t *bp = GetBlock(b0, err, io_failed);
            if (!bp) return false;
            const uint8_t *lp = bp + (off_ends - fm_->blk_dst_offs[b0]);
            uint32_t acc = 0u;
            if ((reinterpret_cast<uintptr_t>(lp) & 1u) == 0u) {
                const uint16_t *lens = reinterpret_cast<const uint16_t *>(lp);
                for (uint32_t e = 0u; e < code; ++e) {
                    acc += static_cast<uint32_t>(lens[e]);
                }
                out_e0 = acc;
                out_e1 = acc + static_cast<uint32_t>(lens[code]);
            } else {
                for (uint32_t e = 0u; e < code; ++e) {
                    uint16_t lv = 0u;
                    std::memcpy(&lv, lp + static_cast<size_t>(e) * 2u, 2u);
                    acc += static_cast<uint32_t>(lv);
                }
                uint16_t cur_lv = 0u;
                std::memcpy(&cur_lv, lp + static_cast<size_t>(code) * 2u, 2u);
                out_e0 = acc;
                out_e1 = acc + static_cast<uint32_t>(cur_lv);
            }
            return true;
        }
        // Multi-block uint16_t prefix sum across only the blocks covering [0..code].
        uint32_t acc = 0u;
        uint32_t e = 0u;
        uint32_t cur_off = off_ends;
        while (e < code) {
            const uint32_t blk = FindBlockForOffset(cur_off);
            const uint32_t b_start = fm_->blk_dst_offs[blk];
            const uint32_t b_end = fm_->blk_dst_offs[blk + 1u];
            const uint32_t avail_bytes = b_end - cur_off;
            if (avail_bytes >= 2u) {
                const uint32_t whole = std::min<uint32_t>(code - e, avail_bytes >> 1u);
                const uint8_t *bp = GetBlock(blk, err, io_failed);
                if (!bp) return false;
                const uint8_t *lp = bp + (cur_off - b_start);
                if ((reinterpret_cast<uintptr_t>(lp) & 1u) == 0u) {
                    const uint16_t *lens = reinterpret_cast<const uint16_t *>(lp);
                    for (uint32_t k = 0u; k < whole; ++k) {
                        acc += static_cast<uint32_t>(lens[k]);
                    }
                } else {
                    for (uint32_t k = 0u; k < whole; ++k) {
                        uint16_t lv = 0u;
                        std::memcpy(&lv, lp + static_cast<size_t>(k) * 2u, 2u);
                        acc += static_cast<uint32_t>(lv);
                    }
                }
                e += whole;
                cur_off += whole * 2u;
            } else {
                uint8_t raw2[2];
                if (!ReadRange(cur_off, 2u, raw2, err, io_failed)) return false;
                uint16_t lv = 0u;
                std::memcpy(&lv, raw2, 2u);
                acc += static_cast<uint32_t>(lv);
                ++e;
                cur_off += 2u;
            }
        }
        uint8_t cur_raw[2];
        if (!ReadRange(cur_off, 2u, cur_raw, err, io_failed)) return false;
        uint16_t cur_lv = 0u;
        std::memcpy(&cur_lv, cur_raw, 2u);
        out_e0 = acc;
        out_e1 = acc + static_cast<uint32_t>(cur_lv);
        return true;
    }

private:
    int fd_;
    uint64_t file_size_;
    uint64_t table_hash_;
    uint32_t col_idx_;
    uint32_t rg_idx_;
    TzdbChunkDesc cd_;
    std::shared_ptr<const PointFrameMeta> fm_;
    std::vector<std::shared_ptr<const RawPodBuf<uint8_t>>> local_blks_;
    bool ready_;
};

bool TryPointExtractFixedBlockWise(PointOuterBlockReader &br, const TzdbChunkDesc &cd,
                                   const TzdbColSchema &sc, uint32_t ir, uint8_t *out_val,
                                   bool &out_valid, std::string &err, bool &io_failed) {
    io_failed = false;
    const uint32_t eb = sc.type_width;
    const uint32_t n = cd.row_count;
    const uint32_t in_len = br.uncompressed_bytes();
    if (!br.ready() || ir >= n) return false;
    if (cd.validity_mode == TZDB_VAL_ALL_NULL) {
        out_valid = false;
        return true;
    }
    const uint32_t vbytes =
        (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(n) : 0u;
    if (vbytes > in_len) return false;
    if (vbytes > 0u) {
        uint8_t vb = 0u;
        if (!br.ReadByte((in_len - vbytes) + (ir >> 3u), vb, err, io_failed)) return false;
        if (((vb >> (ir & 7u)) & 1u) == 0u) {
            out_valid = false;
            return true;
        }
    }
    out_valid = true;

    if (cd.inner_codec == TZDB_INNER_CONSTANT) {
        const uint32_t dbytes = (eb == 16u) ? 16u : 8u;
        if (in_len < dbytes) return false;
        return br.ReadRange(0u, eb, out_val, err, io_failed);
    }
    if (cd.inner_codec == TZDB_INNER_RAW_FIXED) {
        const uint64_t hsz = sizeof(TzdbInnerRawFixedHeader);
        if (hsz + static_cast<uint64_t>(n) * eb + vbytes > in_len) return false;
        return br.ReadRange(static_cast<uint32_t>(hsz + static_cast<uint64_t>(ir) * eb), eb,
                            out_val, err, io_failed);
    }
    if (cd.inner_codec == TZDB_INNER_BYTE_SPLIT) {
        TzdbInnerByteSplitHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return false;
        if (!br.ReadRange(0u, static_cast<uint32_t>(sizeof(hdr)),
                          reinterpret_cast<uint8_t *>(&hdr), err, io_failed)) {
            return false;
        }
        const uint64_t pbytes = static_cast<uint64_t>(hdr.active_bytes) * n;
        if (hdr.num_rows != n || hdr.elem_bytes != eb || hdr.active_bytes == 0u ||
            hdr.active_bytes > eb || sizeof(hdr) + pbytes + vbytes > in_len) {
            return false;
        }
        if ((hdr.flags & TZDB_BS_FLAG_ZIGZAG_DELTA) != 0u) {
            return false;
        }
        const uint32_t pbase = static_cast<uint32_t>(sizeof(hdr));
        if (eb == 16u) {
            std::memset(out_val, 0, 16u);
            for (uint32_t b = 0u; b < hdr.active_bytes; ++b) {
                if (!br.ReadByte(pbase + b * n + ir, out_val[b], err, io_failed)) return false;
            }
            return true;
        }
        const uint64_t scale_factor =
            ((hdr.flags & TZDB_BS_FLAG_SCALED) != 0u && hdr.scale_factor > 1ULL) ? hdr.scale_factor
                                                                                : 1ULL;
        uint64_t delta = 0ULL;
        for (uint32_t b = 0u; b < hdr.active_bytes; ++b) {
            uint8_t byte_v = 0u;
            if (!br.ReadByte(pbase + b * n + ir, byte_v, err, io_failed)) return false;
            delta |= static_cast<uint64_t>(byte_v) << (b * 8u);
        }
        const uint64_t val = hdr.base_val + delta * scale_factor;
        std::memcpy(out_val, &val, eb);
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_DICT_BYTE_SPLIT) {
        TzdbInnerDictBsHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return false;
        if (!br.ReadRange(0u, static_cast<uint32_t>(sizeof(hdr)),
                          reinterpret_cast<uint8_t *>(&hdr), err, io_failed)) {
            return false;
        }
        const uint32_t dpadded = tzdb_align_up_u32(hdr.num_dict * eb, 8u);
        const uint64_t cbytes = static_cast<uint64_t>(hdr.code_bytes) * n;
        if (hdr.num_dict == 0u || hdr.num_rows != n || hdr.elem_bytes != eb ||
            (hdr.code_bytes != 1u && hdr.code_bytes != 2u) ||
            sizeof(hdr) + dpadded + cbytes + vbytes > in_len) {
            return false;
        }
        const uint32_t off_codes = static_cast<uint32_t>(sizeof(hdr)) + dpadded;
        uint8_t c0 = 0u;
        if (!br.ReadByte(off_codes + ir, c0, err, io_failed)) return false;
        uint32_t code = static_cast<uint32_t>(c0);
        if (hdr.code_bytes >= 2u) {
            uint8_t c1 = 0u;
            if (!br.ReadByte(off_codes + n + ir, c1, err, io_failed)) return false;
            code |= static_cast<uint32_t>(c1) << 8u;
        }
        if (code >= hdr.num_dict) return false;
        return br.ReadRange(static_cast<uint32_t>(sizeof(hdr)) + code * eb, eb, out_val, err,
                            io_failed);
    }
    if (cd.inner_codec == TZDB_INNER_FOR_BP) {
        TzdbInnerForBpHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return false;
        if (!br.ReadRange(0u, static_cast<uint32_t>(sizeof(hdr)),
                          reinterpret_cast<uint8_t *>(&hdr), err, io_failed)) {
            return false;
        }
        const uint32_t pbytes = tzdb_bitpack_bytes_u64(n, hdr.bit_width);
        if (hdr.num_rows != n || hdr.elem_bytes != eb || hdr.bit_width > 64u ||
            sizeof(hdr) + pbytes + vbytes > in_len) {
            return false;
        }
        uint64_t base_u = 0ULL;
        std::memcpy(&base_u, &hdr.base_val, 8u);
        uint64_t delta = 0ULL;
        const uint32_t bw = hdr.bit_width;
        if (bw > 0u) {
            const uint32_t off_packed = static_cast<uint32_t>(sizeof(hdr));
            const uint64_t bit_pos = static_cast<uint64_t>(ir) * bw;
            if (bw <= 32u) {
                const uint32_t wi = static_cast<uint32_t>(bit_pos >> 5u);
                const uint32_t sh = static_cast<uint32_t>(bit_pos & 31ULL);
                uint32_t w0 = 0u;
                if (!br.ReadRange(off_packed + wi * 4u, 4u, reinterpret_cast<uint8_t *>(&w0), err,
                                  io_failed)) {
                    return false;
                }
                uint64_t v = static_cast<uint64_t>(w0 >> sh);
                if (sh + bw > 32u) {
                    uint32_t w1 = 0u;
                    if (!br.ReadRange(off_packed + (wi + 1u) * 4u, 4u,
                                      reinterpret_cast<uint8_t *>(&w1), err, io_failed)) {
                        return false;
                    }
                    v |= static_cast<uint64_t>(w1) << (32u - sh);
                }
                const uint64_t mask = (bw == 32u) ? 0xFFFFFFFFULL : ((1ULL << bw) - 1ULL);
                delta = v & mask;
            } else {
                const uint32_t wi = static_cast<uint32_t>(bit_pos >> 6u);
                const uint32_t sh = static_cast<uint32_t>(bit_pos & 63ULL);
                uint64_t w0 = 0ULL;
                if (!br.ReadRange(off_packed + wi * 8u, 8u, reinterpret_cast<uint8_t *>(&w0), err,
                                  io_failed)) {
                    return false;
                }
                uint64_t v = (w0 >> sh);
                if (sh + bw > 64u) {
                    uint64_t w1 = 0ULL;
                    if (!br.ReadRange(off_packed + (wi + 1u) * 8u, 8u,
                                      reinterpret_cast<uint8_t *>(&w1), err, io_failed)) {
                        return false;
                    }
                    v |= (w1 << (64u - sh));
                }
                const uint64_t mask = (bw == 64u) ? ~0ULL : ((1ULL << bw) - 1ULL);
                delta = v & mask;
            }
        }
        const uint64_t val = base_u + delta;
        std::memcpy(out_val, &val, eb);
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_DICT_BP) {
        TzdbInnerDictBpHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return false;
        if (!br.ReadRange(0u, static_cast<uint32_t>(sizeof(hdr)),
                          reinterpret_cast<uint8_t *>(&hdr), err, io_failed)) {
            return false;
        }
        const uint32_t dict_padded = tzdb_align_up_u32(hdr.num_dict * eb, 4u);
        const uint32_t pbytes = tzdb_bitpack_bytes_u32(n, hdr.bit_width);
        if (hdr.num_dict == 0u || hdr.num_rows != n || hdr.elem_bytes != eb ||
            hdr.bit_width > 32u || sizeof(hdr) + dict_padded + pbytes + vbytes > in_len) {
            return false;
        }
        uint32_t code = 0u;
        const uint32_t bw = hdr.bit_width;
        if (bw > 0u) {
            const uint32_t off_packed = static_cast<uint32_t>(sizeof(hdr)) + dict_padded;
            const uint64_t bit_pos = static_cast<uint64_t>(ir) * bw;
            const uint32_t wi = static_cast<uint32_t>(bit_pos >> 5u);
            const uint32_t sh = static_cast<uint32_t>(bit_pos & 31ULL);
            uint32_t w0 = 0u;
            if (!br.ReadRange(off_packed + wi * 4u, 4u, reinterpret_cast<uint8_t *>(&w0), err,
                              io_failed)) {
                return false;
            }
            uint64_t v = static_cast<uint64_t>(w0 >> sh);
            if (sh + bw > 32u) {
                uint32_t w1 = 0u;
                if (!br.ReadRange(off_packed + (wi + 1u) * 4u, 4u,
                                  reinterpret_cast<uint8_t *>(&w1), err, io_failed)) {
                    return false;
                }
                v |= static_cast<uint64_t>(w1) << (32u - sh);
            }
            const uint64_t mask = (bw == 32u) ? 0xFFFFFFFFULL : ((1ULL << bw) - 1ULL);
            code = static_cast<uint32_t>(v & mask);
        }
        if (code >= hdr.num_dict) return false;
        return br.ReadRange(static_cast<uint32_t>(sizeof(hdr)) + code * eb, eb, out_val, err,
                            io_failed);
    }
    return false;
}

bool ExtractFcEntryBlockWise(PointOuterBlockReader &br, uint32_t off_ro, uint32_t off_fc,
                             uint32_t fc_stream_bytes, uint32_t dict_entries,
                             uint32_t restart_interval, uint32_t code,
                             std::vector<uint8_t> &out_str_buf, std::string &err,
                             bool &io_failed) {
    if (code == 0u || code >= dict_entries || restart_interval == 0u) return false;
    const uint32_t g = code / restart_interval;
    const uint32_t e_begin = g * restart_interval;
    uint8_t ro4[4] = {0u, 0u, 0u, 0u};
    if (!br.ReadRange(off_ro + g * 4u, 4u, ro4, err, io_failed)) return false;
    uint32_t fpos = tzdb_read_u32_le(ro4);
    if (fpos > fc_stream_bytes) return false;
    out_str_buf.clear();
    for (uint32_t e = e_begin; e <= code; ++e) {
        if (fpos + 2u > fc_stream_bytes) return false;
        uint8_t hdr2[2] = {0u, 0u};
        if (!br.ReadRange(off_fc + fpos, 2u, hdr2, err, io_failed)) return false;
        fpos += 2u;
        const uint32_t lcp = hdr2[0];
        uint32_t slen = hdr2[1];
        if (slen == 255u) {
            if (fpos + 4u > fc_stream_bytes) return false;
            uint8_t ext4[4] = {0u, 0u, 0u, 0u};
            if (!br.ReadRange(off_fc + fpos, 4u, ext4, err, io_failed)) return false;
            slen = tzdb_read_u32_le(ext4);
            fpos += 4u;
        }
        if (lcp > out_str_buf.size() || slen > fc_stream_bytes - fpos) return false;
        out_str_buf.resize(lcp);
        if (slen > 0u) {
            out_str_buf.resize(lcp + slen);
            if (!br.ReadRange(off_fc + fpos, slen, out_str_buf.data() + lcp, err, io_failed)) {
                return false;
            }
        }
        fpos += slen;
    }
    return true;
}

bool TryPointExtractVarcharBlockWise(PointOuterBlockReader &br, const TzdbChunkDesc &cd,
                                     uint32_t ir, std::vector<uint8_t> &out_str_buf,
                                     uint32_t &out_len, bool &out_valid, std::string &err,
                                     bool &io_failed) {
    io_failed = false;
    out_len = 0u;
    const uint32_t n = cd.row_count;
    const uint32_t in_len = br.uncompressed_bytes();
    if (!br.ready() || ir >= n) return false;
    if (cd.validity_mode == TZDB_VAL_ALL_NULL) {
        out_valid = false;
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
        const uint32_t vbytes =
            (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(n) : 0u;
        if (in_len < sizeof(TzdbInnerVarcharConstHeader) + vbytes) return false;
        TzdbInnerVarcharConstHeader hdr;
        if (!br.ReadRange(0u, static_cast<uint32_t>(sizeof(hdr)),
                          reinterpret_cast<uint8_t *>(&hdr), err, io_failed)) {
            return false;
        }
        if (hdr.num_rows != n || sizeof(hdr) + hdr.str_len + vbytes > in_len) return false;
        if (vbytes > 0u) {
            uint8_t vb = 0u;
            if (!br.ReadByte((in_len - vbytes) + (ir >> 3u), vb, err, io_failed)) return false;
            if (((vb >> (ir & 7u)) & 1u) == 0u) {
                out_valid = false;
                return true;
            }
        }
        out_valid = true;
        out_len = hdr.str_len;
        if (out_len > 0u) {
            if (out_str_buf.size() < out_len) out_str_buf.resize(out_len);
            if (!br.ReadRange(static_cast<uint32_t>(sizeof(hdr)), out_len, out_str_buf.data(), err,
                              io_failed)) {
                return false;
            }
        }
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_VARCHAR_RAW) {
        const uint32_t vbytes =
            (cd.validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(n) : 0u;
        if (in_len < sizeof(TzdbInnerVarcharRawHeader) + vbytes) return false;
        TzdbInnerVarcharRawHeader hdr;
        if (!br.ReadRange(0u, static_cast<uint32_t>(sizeof(hdr)),
                          reinterpret_cast<uint8_t *>(&hdr), err, io_failed)) {
            return false;
        }
        const uint64_t off_bytes = (static_cast<uint64_t>(n) + 1ULL) * 4ULL;
        if (hdr.num_rows != n || sizeof(hdr) + off_bytes + hdr.total_bytes + vbytes > in_len) {
            return false;
        }
        if (vbytes > 0u) {
            uint8_t vb = 0u;
            if (!br.ReadByte((in_len - vbytes) + (ir >> 3u), vb, err, io_failed)) return false;
            if (((vb >> (ir & 7u)) & 1u) == 0u) {
                out_valid = false;
                return true;
            }
        }
        uint32_t offs2[2] = {0u, 0u};
        if (!br.ReadRange(static_cast<uint32_t>(sizeof(hdr)) + ir * 4u, 8u,
                          reinterpret_cast<uint8_t *>(offs2), err, io_failed)) {
            return false;
        }
        if (offs2[0] > offs2[1] || offs2[1] > hdr.total_bytes) return false;
        out_valid = true;
        out_len = offs2[1] - offs2[0];
        if (out_len > 0u) {
            if (out_str_buf.size() < out_len) out_str_buf.resize(out_len);
            const uint32_t data_off =
                static_cast<uint32_t>(sizeof(hdr) + off_bytes) + offs2[0];
            if (!br.ReadRange(data_off, out_len, out_str_buf.data(), err, io_failed)) {
                return false;
            }
        }
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT) {
        if (in_len < sizeof(TzdbInnerVarcharFcDictHeader)) return false;
        TzdbInnerVarcharFcDictHeader fh;
        if (!br.ReadRange(0u, static_cast<uint32_t>(sizeof(fh)),
                          reinterpret_cast<uint8_t *>(&fh), err, io_failed)) {
            return false;
        }
        if (fh.dict_entries == 0u || fh.restart_interval == 0u || fh.bit_width > 32u) return false;
        const uint32_t ng = (fh.dict_entries + fh.restart_interval - 1u) / fh.restart_interval;
        const uint64_t off_ro64 = sizeof(fh);
        const uint64_t off_roo64 = off_ro64 + static_cast<uint64_t>(ng) * 4ULL;
        const uint64_t off_fc64 = off_roo64 + static_cast<uint64_t>(ng) * 4ULL;
        const uint64_t off_codes64 = off_fc64 + tzdb_align_up_u32(fh.fc_stream_bytes, 4u);
        if (off_codes64 + fh.codes_bytes > in_len ||
            fh.codes_bytes < tzdb_bitpack_bytes_u32(n, fh.bit_width)) {
            return false;
        }
        uint32_t code = 0u;
        const uint32_t bw = fh.bit_width;
        if (bw > 0u) {
            const uint32_t off_codes = static_cast<uint32_t>(off_codes64);
            const uint64_t bit_pos = static_cast<uint64_t>(ir) * bw;
            const uint32_t wi = static_cast<uint32_t>(bit_pos >> 5u);
            const uint32_t sh = static_cast<uint32_t>(bit_pos & 31ULL);
            uint32_t w0 = 0u;
            if (!br.ReadRange(off_codes + wi * 4u, 4u, reinterpret_cast<uint8_t *>(&w0), err,
                              io_failed)) {
                return false;
            }
            uint64_t v = static_cast<uint64_t>(w0 >> sh);
            if (sh + bw > 32u) {
                uint32_t w1 = 0u;
                if (!br.ReadRange(off_codes + (wi + 1u) * 4u, 4u, reinterpret_cast<uint8_t *>(&w1),
                                  err, io_failed)) {
                    return false;
                }
                v |= static_cast<uint64_t>(w1) << (32u - sh);
            }
            const uint64_t mask = (bw == 32u) ? 0xFFFFFFFFULL : ((1ULL << bw) - 1ULL);
            code = static_cast<uint32_t>(v & mask);
        }
        if (code >= fh.dict_entries) return false;
        if (code == 0u) {
            out_valid = false;
            return true;
        }
        if (!ExtractFcEntryBlockWise(br, static_cast<uint32_t>(off_ro64),
                                     static_cast<uint32_t>(off_fc64), fh.fc_stream_bytes,
                                     fh.dict_entries, fh.restart_interval, code, out_str_buf, err,
                                     io_failed)) {
            return false;
        }
        out_valid = true;
        out_len = static_cast<uint32_t>(out_str_buf.size());
        return true;
    }
    if (cd.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
        if (in_len < sizeof(TzdbInnerVarcharDictSubstreamHeader)) return false;
        TzdbInnerVarcharDictSubstreamHeader sh;
        if (!br.ReadRange(0u, static_cast<uint32_t>(sizeof(sh)),
                          reinterpret_cast<uint8_t *>(&sh), err, io_failed)) {
            return false;
        }
        if (sh.num_rows != n || sh.dict_entries == 0u || sh.code_bytes < 1u ||
            sh.code_bytes > 3u) {
            return false;
        }
        const uint32_t off_ends = static_cast<uint32_t>(sizeof(sh));
        const uint64_t codes_bytes = static_cast<uint64_t>(sh.code_bytes) * n;
        if (sh.ends_mode == 2u) {
            const uint32_t ng =
                (sh.dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) / TZDB_FC_RESTART_INTERVAL;
            const uint64_t off_fc64 = off_ends + tzdb_align_up_u64(sh.ends_bytes, 8u);
            const uint64_t off_codes64 = off_fc64 + tzdb_align_up_u64(sh.fc_stream_bytes, 8u);
            if (sh.bytes_backwards != 2u || sh.ends_bytes != ng * 8u ||
                off_codes64 + codes_bytes > in_len) {
                return false;
            }
            const uint32_t off_codes = static_cast<uint32_t>(off_codes64);
            uint8_t c0 = 0u;
            if (!br.ReadByte(off_codes + ir, c0, err, io_failed)) return false;
            uint32_t code = static_cast<uint32_t>(c0);
            if (sh.code_bytes >= 2u) {
                uint8_t c1 = 0u;
                if (!br.ReadByte(off_codes + n + ir, c1, err, io_failed)) return false;
                code |= static_cast<uint32_t>(c1) << 8u;
            }
            if (sh.code_bytes >= 3u) {
                uint8_t c2 = 0u;
                if (!br.ReadByte(off_codes + n * 2u + ir, c2, err, io_failed)) return false;
                code |= static_cast<uint32_t>(c2) << 16u;
            }
            if (code >= sh.dict_entries) return false;
            if (code == 0u) {
                out_valid = false;
                return true;
            }
            if (!ExtractFcEntryBlockWise(br, off_ends, static_cast<uint32_t>(off_fc64),
                                         sh.fc_stream_bytes, sh.dict_entries,
                                         TZDB_FC_RESTART_INTERVAL, code, out_str_buf, err,
                                         io_failed)) {
                return false;
            }
            out_valid = true;
            out_len = static_cast<uint32_t>(out_str_buf.size());
            return true;
        }
        if (sh.ends_mode != 0u && sh.ends_mode != 1u) {
            return false;
        }
        const uint32_t exp_ends_bytes =
            (sh.ends_mode == 1u) ? (sh.dict_entries * 2u) : (sh.dict_entries * 4u);
        const uint64_t off_bytes64 = off_ends + tzdb_align_up_u64(sh.ends_bytes, 8u);
        const uint64_t off_codes64 = off_bytes64 + tzdb_align_up_u64(sh.total_dict_bytes, 8u);
        if (sh.ends_bytes != exp_ends_bytes || off_codes64 + codes_bytes > in_len) {
            return false;
        }
        const uint32_t off_bytes = static_cast<uint32_t>(off_bytes64);
        const uint32_t off_codes = static_cast<uint32_t>(off_codes64);
        uint8_t c0 = 0u;
        if (!br.ReadByte(off_codes + ir, c0, err, io_failed)) return false;
        uint32_t code = static_cast<uint32_t>(c0);
        if (sh.code_bytes >= 2u) {
            uint8_t c1 = 0u;
            if (!br.ReadByte(off_codes + n + ir, c1, err, io_failed)) return false;
            code |= static_cast<uint32_t>(c1) << 8u;
        }
        if (sh.code_bytes >= 3u) {
            uint8_t c2 = 0u;
            if (!br.ReadByte(off_codes + n * 2u + ir, c2, err, io_failed)) return false;
            code |= static_cast<uint32_t>(c2) << 16u;
        }
        if (code >= sh.dict_entries) return false;
        if (code == 0u) {
            out_valid = false;
            return true;
        }
        uint32_t e0 = 0u, e1 = 0u;
        if (sh.ends_mode == 0u) {
            uint32_t ends2[2] = {0u, 0u};
            if (!br.ReadRange(off_ends + (code - 1u) * 4u, 8u,
                              reinterpret_cast<uint8_t *>(ends2), err, io_failed)) {
                return false;
            }
            e0 = ends2[0];
            e1 = ends2[1];
        } else {
            if (!br.SumU16LensPrefix(off_ends, code, e0, e1, err, io_failed)) {
                return false;
            }
        }
        if (e0 > e1 || e1 > sh.total_dict_bytes) return false;
        out_valid = true;
        out_len = e1 - e0;
        if (out_len > 0u) {
            if (out_str_buf.size() < out_len) out_str_buf.resize(out_len);
            const uint32_t str_off =
                off_bytes + ((sh.bytes_backwards != 0u) ? (sh.total_dict_bytes - e1) : e0);
            if (!br.ReadRange(str_off, out_len, out_str_buf.data(), err, io_failed)) {
                return false;
            }
        }
        return true;
    }
    return false;
}

} // namespace

std::shared_ptr<const std::vector<uint8_t>> TzdbTableHandle::GetOrLoadInnerChunkCached(
    uint32_t col_idx, uint32_t rg_idx, std::string &err) const {
    const uint64_t key = (static_cast<uint64_t>(col_idx) << 32u) | static_cast<uint64_t>(rg_idx);
    {
        std::lock_guard<std::mutex> lk(point_cache_mu_);
        auto it = point_cache_map_.find(key);
        if (it != point_cache_map_.end()) {
            point_cache_lru_.splice(point_cache_lru_.begin(), point_cache_lru_, it->second);
            return it->second->inner_bytes;
        }
    }

    if (!EnsureColumnChunksLoaded(col_idx, err)) {
        return nullptr;
    }
    const TzdbChunkDesc &cd = chunk(col_idx, rg_idx);
    auto inner = std::make_shared<std::vector<uint8_t>>();
    if (cd.validity_mode != TZDB_VAL_ALL_NULL && cd.uncompressed_bytes > 0u &&
        cd.compressed_bytes > 0u) {
        std::vector<uint8_t> comp_buf;
        std::vector<uint64_t> comp_offs;
        if (!ReadColumnChunks(col_idx, &rg_idx, 1u, comp_buf, comp_offs, err,
                              /*prefer_direct=*/false)) {
            return nullptr;
        }
        const uint8_t *src = comp_buf.data() + comp_offs[0];
        if (cd.outer_codec == TQEX_CODEC_NONE) {
            inner->assign(src, src + cd.compressed_bytes);
        } else {
            inner->resize(cd.uncompressed_bytes);
            if (!DecompressTzdbOuterCpu(cd.outer_codec, src, cd.compressed_bytes, inner->data(),
                                        cd.uncompressed_bytes, err,
                                        /*allow_parallel_blocks=*/false)) {
                return nullptr;
            }
        }
    }

    constexpr size_t kMaxPointCacheBytes = 512ULL << 20;
    const size_t entry_bytes = inner->size();
    if (entry_bytes <= (kMaxPointCacheBytes >> 2u)) {
        std::lock_guard<std::mutex> lk(point_cache_mu_);
        auto it = point_cache_map_.find(key);
        if (it != point_cache_map_.end()) {
            point_cache_lru_.splice(point_cache_lru_.begin(), point_cache_lru_, it->second);
            return it->second->inner_bytes;
        }
        while (point_cache_bytes_ + entry_bytes > kMaxPointCacheBytes && !point_cache_lru_.empty()) {
            const auto &back = point_cache_lru_.back();
            point_cache_bytes_ -= back.inner_bytes ? back.inner_bytes->size() : 0u;
            point_cache_map_.erase(back.key);
            point_cache_lru_.pop_back();
        }
        point_cache_lru_.push_front(PointChunkCacheEntry{key, inner});
        point_cache_map_[key] = point_cache_lru_.begin();
        point_cache_bytes_ += entry_bytes;
    }
    return inner;
}

bool TzdbTableHandle::GatherPointRowsForUniqueCols(const std::vector<uint32_t> &unique_cols,
                                                   const std::vector<uint64_t> &row_ids,
                                                   std::vector<GatheredPointCol> &gathered_out,
                                                   std::string &err) const {
    gathered_out.clear();
    if (row_ids.empty()) {
        gathered_out.resize(unique_cols.size());
        return true;
    }

    // Map each row_id to (rg_idx, row_in_rg) via binary search over rg_row_starts_, and validate
    // every row_id against total_rows() even when unique_cols is empty (e.g. rowid-only reads).
    struct RowLoc {
        uint32_t touched_slot;
        uint32_t row_in_rg;
    };
    std::vector<uint32_t> row_rgs(row_ids.size());
    std::vector<uint32_t> row_in_rgs(row_ids.size());
    std::vector<uint32_t> touched_rgs;
    touched_rgs.reserve(row_ids.size());

    for (size_t i = 0; i < row_ids.size(); ++i) {
        const uint64_t rid = row_ids[i];
        if (rid >= total_rows() || rg_row_starts_.empty()) {
            err = "Tzdb point-lookup row_id " + std::to_string(rid) +
                  " out of range (total_rows=" + std::to_string(total_rows()) + ")";
            return false;
        }
        std::vector<uint64_t>::const_iterator it =
            std::upper_bound(rg_row_starts_.begin(), rg_row_starts_.end(), rid);
        if (it == rg_row_starts_.begin()) {
            err = "Tzdb point-lookup row_id preceded first row-group";
            return false;
        }
        const uint32_t rg = static_cast<uint32_t>((it - rg_row_starts_.begin()) - 1);
        const uint64_t in_rg = rid - rg_row_starts_[rg];
        if (in_rg >= rg_row_counts_[rg]) {
            err = "Tzdb point-lookup row_id fell outside row-group span";
            return false;
        }
        row_rgs[i] = rg;
        row_in_rgs[i] = static_cast<uint32_t>(in_rg);
        touched_rgs.push_back(rg);
    }

    if (unique_cols.empty()) {
        return true;
    }

    // Lazily pre-load chunk descriptors only for the requested physical columns (in parallel
    // across <= 8 bounded point-read threads for wide projections) before launching worker tasks.
    {
        std::vector<uint32_t> unloaded_cols;
        unloaded_cols.reserve(unique_cols.size());
        for (size_t i = 0u; i < unique_cols.size(); ++i) {
            const uint32_t c = unique_cols[i];
            if (col_chunks_loaded_[c].load(std::memory_order_acquire) == 0u) {
                unloaded_cols.push_back(c);
            }
        }
        if (unloaded_cols.size() < 4u) {
            for (size_t i = 0u; i < unloaded_cols.size(); ++i) {
                if (!EnsureColumnChunksLoaded(unloaded_cols[i], err)) {
                    return false;
                }
            }
        } else {
            std::atomic<bool> load_failed(false);
            std::mutex load_err_mu;
            std::string load_first_err;
            TzdbPointReadPool().ParallelFor(unloaded_cols.size(), [&](size_t idx) {
                if (load_failed.load(std::memory_order_acquire)) return;
                std::string lerr;
                if (!EnsureColumnChunksLoaded(unloaded_cols[idx], lerr)) {
                    if (!load_failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(load_err_mu);
                        load_first_err = lerr;
                    }
                }
            });
            if (load_failed.load(std::memory_order_acquire)) {
                err = load_first_err;
                return false;
            }
        }
    }

    std::sort(touched_rgs.begin(), touched_rgs.end());
    touched_rgs.erase(std::unique(touched_rgs.begin(), touched_rgs.end()), touched_rgs.end());

    const size_t n_touched = touched_rgs.size();
    std::vector<RowLoc> locs(row_ids.size());
    std::vector<uint32_t> rg_hit_counts(n_touched, 0u);
    for (size_t i = 0; i < row_ids.size(); ++i) {
        std::vector<uint32_t>::const_iterator it =
            std::lower_bound(touched_rgs.begin(), touched_rgs.end(), row_rgs[i]);
        const uint32_t slot = static_cast<uint32_t>(it - touched_rgs.begin());
        locs[i].touched_slot = slot;
        locs[i].row_in_rg = row_in_rgs[i];
        ++rg_hit_counts[slot];
    }

    const size_t n_ucols = unique_cols.size();
    gathered_out.resize(n_ucols);
    const uint32_t out_vwords = (static_cast<uint32_t>(row_ids.size()) + 63u) / 64u;

    // Single-lock fast cache-hit pre-pass (immutable during parallel execution -> 100% race-free).
    // Hot full-chunk hits resolve with zero disk I/O and zero decompression; large multi-block
    // misses use lock-free selective micro-block reading via sharded PointBlockCache, skipping
    // 90-95% of outer Zstd decompression & I/O on wide columns.
    const size_t total_chunk_tasks = n_ucols * n_touched;
    std::vector<std::shared_ptr<const std::vector<uint8_t>>> cached_inner_chunks(total_chunk_tasks);
    {
        std::lock_guard<std::mutex> lk(point_cache_mu_);
        if (!point_cache_map_.empty()) {
            for (size_t uc = 0u; uc < n_ucols; ++uc) {
                const uint32_t cidx = unique_cols[uc];
                const uint64_t col_hi = static_cast<uint64_t>(cidx) << 32u;
                const size_t row_base = uc * n_touched;
                for (size_t t = 0u; t < n_touched; ++t) {
                    const uint64_t key = col_hi | static_cast<uint64_t>(touched_rgs[t]);
                    auto it = point_cache_map_.find(key);
                    if (it != point_cache_map_.end()) {
                        point_cache_lru_.splice(point_cache_lru_.begin(), point_cache_lru_,
                                                it->second);
                        cached_inner_chunks[row_base + t] = it->second->inner_bytes;
                    }
                }
            }
        }
    }

    // LPT column ordering by descending total compressed bytes across touched RGs so the
    // heaviest wide columns start first on dedicated threads (eliminates straggler skew).
    std::vector<size_t> col_order(n_ucols);
    std::vector<uint64_t> col_work(n_ucols, 0ULL);
    for (size_t uc = 0u; uc < n_ucols; ++uc) {
        col_order[uc] = uc;
        const uint32_t cidx = unique_cols[uc];
        uint64_t w = 0ULL;
        const size_t row_base = uc * n_touched;
        for (size_t t = 0u; t < n_touched; ++t) {
            if (!cached_inner_chunks[row_base + t]) {
                w += static_cast<uint64_t>(chunk(cidx, touched_rgs[t]).compressed_bytes);
            }
        }
        col_work[uc] = w;
    }
    if (n_ucols >= 2u) {
        std::sort(col_order.begin(), col_order.end(), [&](size_t a, size_t b) {
            if (col_work[a] != col_work[b]) return col_work[a] > col_work[b];
            return a < b;
        });
    }

    // Immutable O(1) lookup for base columns already hit in `cached_inner_chunks`.
    std::vector<int32_t> col_to_uc(num_cols(), -1);
    for (size_t uc = 0u; uc < n_ucols; ++uc) {
        col_to_uc[unique_cols[uc]] = static_cast<int32_t>(uc);
    }

    struct NewFullCacheItem {
        uint64_t key;
        std::shared_ptr<const std::vector<uint8_t>> inner;
    };
    std::vector<std::vector<NewFullCacheItem>> per_col_new_cache(n_ucols);

    std::atomic<bool> failed(false);
    std::mutex err_mu;
    std::string first_err;

    auto record_error = [&](const std::string &msg) {
        if (!failed.exchange(true, std::memory_order_acq_rel)) {
            std::lock_guard<std::mutex> lk(err_mu);
            first_err = msg;
        }
    };

    auto load_full_chunk_lockfree = [&](uint32_t cidx, uint32_t rg, std::string &lerr)
        -> std::shared_ptr<const std::vector<uint8_t>> {
        const TzdbChunkDesc &cd = chunk(cidx, rg);
        auto inner = std::make_shared<std::vector<uint8_t>>();
        if (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.uncompressed_bytes == 0u ||
            cd.compressed_bytes == 0u) {
            return inner;
        }
        if (fd_buffered_ >= 0) {
            if (cd.file_offset > file_size_ ||
                static_cast<uint64_t>(cd.compressed_bytes) > file_size_ - cd.file_offset) {
                lerr = "tzdb chunk file offset out of bounds";
                return nullptr;
            }
            if (cd.outer_codec == TQEX_CODEC_NONE) {
                inner->resize(cd.compressed_bytes);
                if (!PreadAll(fd_buffered_, inner->data(), static_cast<size_t>(cd.compressed_bytes),
                              cd.file_offset, lerr)) {
                    return nullptr;
                }
                return inner;
            }
            RawPodBuf<uint8_t> &comp_buf = GetThreadLocalZstdCtx().point_comp_scratch;
            comp_buf.resize_uninit(static_cast<size_t>(cd.compressed_bytes));
            if (!PreadAll(fd_buffered_, comp_buf.data(), static_cast<size_t>(cd.compressed_bytes),
                          cd.file_offset, lerr)) {
                return nullptr;
            }
            inner->resize(cd.uncompressed_bytes);
            if (!DecompressTzdbOuterCpu(cd.outer_codec, comp_buf.data(), cd.compressed_bytes,
                                        inner->data(), cd.uncompressed_bytes, lerr,
                                        /*allow_parallel_blocks=*/false)) {
                return nullptr;
            }
            return inner;
        }
        std::vector<uint8_t> comp_vec;
        std::vector<uint64_t> comp_offs;
        if (!ReadColumnChunks(cidx, &rg, 1u, comp_vec, comp_offs, lerr,
                              /*prefer_direct=*/false)) {
            return nullptr;
        }
        const uint8_t *src = comp_vec.data() + comp_offs[0];
        if (cd.outer_codec == TQEX_CODEC_NONE) {
            inner->assign(src, src + cd.compressed_bytes);
        } else {
            inner->resize(cd.uncompressed_bytes);
            if (!DecompressTzdbOuterCpu(cd.outer_codec, src, cd.compressed_bytes, inner->data(),
                                        cd.uncompressed_bytes, lerr,
                                        /*allow_parallel_blocks=*/false)) {
                return nullptr;
            }
        }
        return inner;
    };

    auto resolve_ref_inner = [&](uint32_t ref_col_idx, uint32_t ts,
                                 std::vector<std::shared_ptr<const std::vector<uint8_t>>> &local_ref)
        -> std::shared_ptr<const std::vector<uint8_t>> {
        const int32_t ruc = col_to_uc[ref_col_idx];
        if (ruc >= 0) {
            const auto &hit = cached_inner_chunks[static_cast<size_t>(ruc) * n_touched + ts];
            if (hit) return hit;
        }
        if (local_ref.empty()) {
            local_ref.resize(n_touched);
        }
        if (!local_ref[ts]) {
            std::string ref_err;
            local_ref[ts] = GetOrLoadInnerChunkCached(ref_col_idx, touched_rgs[ts], ref_err);
        }
        return local_ref[ts];
    };

    auto is_block_selective_eligible = [&](const TzdbChunkDesc &cd, uint32_t hits) -> bool {
        if (fd_buffered_ < 0 || cd.outer_codec == TQEX_CODEC_NONE ||
            cd.uncompressed_bytes <= 131072u || hits > 16u) {
            return false;
        }
        return cd.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM ||
               cd.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT ||
               cd.inner_codec == TZDB_INNER_VARCHAR_RAW ||
               cd.inner_codec == TZDB_INNER_VARCHAR_CONSTANT ||
               cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK ||
               cd.inner_codec == TZDB_INNER_RAW_FIXED || cd.inner_codec == TZDB_INNER_CONSTANT ||
               cd.inner_codec == TZDB_INNER_BYTE_SPLIT ||
               cd.inner_codec == TZDB_INNER_DICT_BYTE_SPLIT ||
               cd.inner_codec == TZDB_INNER_FOR_BP || cd.inner_codec == TZDB_INNER_DICT_BP;
    };

    auto fetch_col_fn = [&](size_t uc) {
        if (failed.load(std::memory_order_acquire)) return;
        const uint32_t col_idx = unique_cols[uc];
        const TzdbColSchema &sc = col_schemas_[col_idx];
        GatheredPointCol &gc = gathered_out[uc];
        gc.is_varchar = (sc.logical_type == TZDB_TYPE_VARCHAR);
        gc.valid_bits.assign(out_vwords, 0ULL);

        std::string lerr;
        const std::shared_ptr<const std::vector<uint8_t>> *pre_chunks =
            cached_inner_chunks.data() + uc * n_touched;
        std::vector<std::shared_ptr<const std::vector<uint8_t>>> local_full(n_touched);
        std::vector<std::unique_ptr<PointOuterBlockReader>> local_br;
        std::vector<uint8_t> br_tried;
        std::vector<NewFullCacheItem> &new_cache = per_col_new_cache[uc];

        auto get_or_init_br = [&](uint32_t ts, const TzdbChunkDesc &cd,
                                  bool &io_failed) -> PointOuterBlockReader * {
            io_failed = false;
            if (local_br.empty()) {
                local_br.resize(n_touched);
                br_tried.assign(n_touched, 0u);
            }
            if (!br_tried[ts]) {
                br_tried[ts] = 1u;
                std::unique_ptr<PointOuterBlockReader> br(new PointOuterBlockReader());
                if (br->Init(fd_buffered_, file_size_, table_hash_, col_idx, touched_rgs[ts], cd,
                             lerr, io_failed)) {
                    local_br[ts] = std::move(br);
                }
            }
            return local_br[ts].get();
        };

        auto ensure_full_chunk = [&](uint32_t ts) -> const std::vector<uint8_t> * {
            if (pre_chunks[ts]) return pre_chunks[ts].get();
            if (!local_full[ts]) {
                auto loaded = load_full_chunk_lockfree(col_idx, touched_rgs[ts], lerr);
                if (!loaded) {
                    record_error(lerr);
                    return nullptr;
                }
                const uint64_t key = (static_cast<uint64_t>(col_idx) << 32u) |
                                     static_cast<uint64_t>(touched_rgs[ts]);
                new_cache.push_back(NewFullCacheItem{key, loaded});
                local_full[ts] = std::move(loaded);
            }
            return local_full[ts].get();
        };

        if (!gc.is_varchar) {
            const uint32_t eb = sc.type_width;
            gc.fixed_vals.assign(row_ids.size() * eb, 0u);
            std::vector<std::vector<uint8_t>> dec_vals;
            std::vector<std::vector<uint64_t>> dec_valids;
            std::vector<uint8_t> decoded_full;
            std::vector<std::shared_ptr<const std::vector<uint8_t>>> ref_inner_cache;
            for (size_t r = 0; r < row_ids.size(); ++r) {
                const uint32_t ts = locs[r].touched_slot;
                const uint32_t ir = locs[r].row_in_rg;
                const TzdbChunkDesc &cd = chunk(col_idx, touched_rgs[ts]);
                if (cd.validity_mode == TZDB_VAL_ALL_NULL) {
                    continue;
                }
                if (decoded_full.empty() || !decoded_full[ts]) {
                    // Fast selective micro-block extraction on cache-missed large multi-block RGs.
                    if (!pre_chunks[ts] && !local_full[ts] &&
                        is_block_selective_eligible(cd, rg_hit_counts[ts])) {
                        bool io_failed = false;
                        PointOuterBlockReader *br = get_or_init_br(ts, cd, io_failed);
                        if (io_failed) {
                            record_error(lerr);
                            return;
                        }
                        if (br != nullptr) {
                            bool is_valid = false;
                            if (TryPointExtractFixedBlockWise(*br, cd, sc, ir,
                                                              gc.fixed_vals.data() + r * eb,
                                                              is_valid, lerr, io_failed)) {
                                if (is_valid) {
                                    gc.valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                                }
                                continue;
                            }
                            if (io_failed) {
                                record_error(lerr);
                                return;
                            }
                        }
                    }

                    const std::vector<uint8_t> *in_ptr = ensure_full_chunk(ts);
                    if (!in_ptr) return;
                    const auto &in_vec = *in_ptr;
                    bool allow_point = true;
                    if (cd.inner_codec == TZDB_INNER_RLE && rg_hit_counts[ts] > 16u) {
                        allow_point = false;
                    } else if (cd.inner_codec == TZDB_INNER_DELTA_FOR_BP &&
                               rg_hit_counts[ts] > 8u) {
                        allow_point = false;
                    } else if (cd.inner_codec == TZDB_INNER_BYTE_SPLIT && rg_hit_counts[ts] > 8u &&
                               in_vec.size() >= sizeof(TzdbInnerByteSplitHeader)) {
                        TzdbInnerByteSplitHeader bsh;
                        std::memcpy(&bsh, in_vec.data(), sizeof(bsh));
                        if ((bsh.flags & TZDB_BS_FLAG_ZIGZAG_DELTA) != 0u) {
                            allow_point = false;
                        }
                    }
                    bool is_valid = false;
                    if (allow_point &&
                        TryPointExtractFixedInner(cd, sc, in_vec.empty() ? nullptr : in_vec.data(),
                                                  in_vec.size(), ir,
                                                  gc.fixed_vals.data() + r * eb, is_valid)) {
                        if (is_valid) {
                            gc.valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                        }
                        continue;
                    }
                    // O(1) / zero-alloc point extraction for FIXED_REF_DELTA using cached inner
                    // chunks or selective micro-block reads on the base column.
                    if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA && rg_hit_counts[ts] <= 64u &&
                        (eb == 1u || eb == 2u || eb == 4u || eb == 8u)) {
                        const uint32_t vbytes = (cd.validity_mode == TZDB_VAL_BITMASK)
                                                    ? tzdb_valid_bitmask_bytes(cd.row_count)
                                                    : 0u;
                        if (in_vec.size() >= sizeof(TzdbInnerFixedRefDeltaHeader) + vbytes) {
                            bool row_valid = true;
                            if (vbytes > 0u) {
                                const uint64_t *vbits = reinterpret_cast<const uint64_t *>(
                                    in_vec.data() + (in_vec.size() - vbytes));
                                row_valid = BitValid(vbits, ir);
                            }
                            if (!row_valid) {
                                continue;
                            }
                            TzdbInnerFixedRefDeltaHeader hdr;
                            std::memcpy(&hdr, in_vec.data(), sizeof(hdr));
                            if (hdr.num_rows == cd.row_count && hdr.elem_bytes == eb &&
                                hdr.ref_col_idx < num_cols() && hdr.ref_col_idx != col_idx &&
                                col_schemas_[hdr.ref_col_idx].type_width == eb &&
                                sizeof(hdr) + hdr.residual_bytes + vbytes <= in_vec.size()) {
                                TzdbChunkDesc res_cd;
                                std::memset(&res_cd, 0, sizeof(res_cd));
                                res_cd.row_count = cd.row_count;
                                res_cd.inner_codec = hdr.residual_codec;
                                res_cd.outer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
                                res_cd.validity_mode = hdr.residual_val_mode;
                                res_cd.compressed_bytes = hdr.residual_bytes;
                                res_cd.uncompressed_bytes = hdr.residual_bytes;
                                TzdbColSchema res_sc = sc;
                                if (eb == 1u) res_sc.logical_type = TZDB_TYPE_INT8;
                                else if (eb == 2u) res_sc.logical_type = TZDB_TYPE_INT16;
                                else if (eb == 4u) res_sc.logical_type = TZDB_TYPE_INT32;
                                else res_sc.logical_type = TZDB_TYPE_INT64;
                                uint8_t res_buf[8] = {0};
                                uint8_t base_buf[8] = {0};
                                bool res_valid = false;
                                bool base_valid = false;
                                bool got_base = false;
                                if (TryPointExtractFixedInner(res_cd, res_sc,
                                                              in_vec.data() + sizeof(hdr),
                                                              hdr.residual_bytes, ir, res_buf,
                                                              res_valid) &&
                                    res_valid) {
                                    std::string rload_err;
                                    if (EnsureColumnChunksLoaded(hdr.ref_col_idx, rload_err)) {
                                        const TzdbChunkDesc &ref_cd =
                                            chunk(hdr.ref_col_idx, touched_rgs[ts]);
                                        const int32_t ruc = col_to_uc[hdr.ref_col_idx];
                                        const bool ref_in_full_cache =
                                            (ruc >= 0 &&
                                             cached_inner_chunks[static_cast<size_t>(ruc) *
                                                                     n_touched +
                                                                 ts] != nullptr);
                                        if (!ref_in_full_cache &&
                                            is_block_selective_eligible(ref_cd,
                                                                        rg_hit_counts[ts])) {
                                            PointOuterBlockReader ref_br;
                                            bool ref_io_fail = false;
                                            if (ref_br.Init(fd_buffered_, file_size_, table_hash_,
                                                            hdr.ref_col_idx, touched_rgs[ts],
                                                            ref_cd, rload_err, ref_io_fail) &&
                                                TryPointExtractFixedBlockWise(
                                                    ref_br, ref_cd, col_schemas_[hdr.ref_col_idx],
                                                    ir, base_buf, base_valid, rload_err,
                                                    ref_io_fail)) {
                                                got_base = true;
                                            }
                                        }
                                        if (!got_base) {
                                            auto ref_ptr = resolve_ref_inner(hdr.ref_col_idx, ts,
                                                                             ref_inner_cache);
                                            if (ref_ptr) {
                                                const auto &ref_vec = *ref_ptr;
                                                if (TryPointExtractFixedInner(
                                                        ref_cd, col_schemas_[hdr.ref_col_idx],
                                                        ref_vec.empty() ? nullptr : ref_vec.data(),
                                                        ref_vec.size(), ir, base_buf, base_valid)) {
                                                    got_base = true;
                                                }
                                            }
                                        }
                                    }
                                    if (got_base && base_valid) {
                                        if (eb == 1u) {
                                            const uint8_t v =
                                                static_cast<uint8_t>(base_buf[0] + res_buf[0]);
                                            gc.fixed_vals[r] = v;
                                        } else if (eb == 2u) {
                                            uint16_t bv = 0u, rv = 0u;
                                            std::memcpy(&bv, base_buf, 2u);
                                            std::memcpy(&rv, res_buf, 2u);
                                            const uint16_t v = static_cast<uint16_t>(bv + rv);
                                            std::memcpy(gc.fixed_vals.data() + r * 2u, &v, 2u);
                                        } else if (eb == 4u) {
                                            uint32_t bv = 0u, rv = 0u;
                                            std::memcpy(&bv, base_buf, 4u);
                                            std::memcpy(&rv, res_buf, 4u);
                                            const uint32_t v = bv + rv;
                                            std::memcpy(gc.fixed_vals.data() + r * 4u, &v, 4u);
                                        } else {
                                            uint64_t bv = 0ULL, rv = 0ULL;
                                            std::memcpy(&bv, base_buf, 8u);
                                            std::memcpy(&rv, res_buf, 8u);
                                            const uint64_t v = bv + rv;
                                            std::memcpy(gc.fixed_vals.data() + r * 8u, &v, 8u);
                                        }
                                        gc.valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                    if (decoded_full.empty()) {
                        dec_vals.resize(n_touched);
                        dec_valids.resize(n_touched);
                        decoded_full.assign(n_touched, 0u);
                    }
                    dec_vals[ts].resize(static_cast<size_t>(cd.row_count) * eb);
                    dec_valids[ts].resize((cd.row_count + 63u) / 64u, 0ULL);
                    bool ok = false;
                    if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA) {
                        ok = DecodeFixedRgCpu(
                            col_idx, touched_rgs[ts], dec_vals[ts].data(),
                            dec_valids[ts].empty() ? nullptr : dec_valids[ts].data(), lerr,
                            /*prefer_direct=*/false, /*allow_parallel_blocks=*/false);
                    } else {
                        TzdbChunkDesc cd_none = cd;
                        cd_none.outer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
                        cd_none.compressed_bytes = static_cast<uint32_t>(in_vec.size());
                        ok = DecodeTzdbFixedChunkCpu(
                            cd_none, sc, in_vec.empty() ? nullptr : in_vec.data(),
                            dec_vals[ts].data(),
                            dec_valids[ts].empty() ? nullptr : dec_valids[ts].data(), lerr,
                            /*allow_parallel_blocks=*/false);
                    }
                    if (!ok) {
                        record_error(lerr);
                        return;
                    }
                    decoded_full[ts] = 1u;
                }
                if (BitValid(dec_valids[ts].data(), ir)) {
                    gc.valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                    std::memcpy(gc.fixed_vals.data() + r * eb,
                                dec_vals[ts].data() + static_cast<size_t>(ir) * eb, eb);
                }
            }
        } else {
            std::vector<std::vector<uint32_t>> dec_offs;
            std::vector<std::vector<uint8_t>> dec_bytes;
            std::vector<std::vector<uint64_t>> dec_valids;
            std::vector<uint8_t> decoded_full;
            std::vector<std::shared_ptr<const std::vector<uint8_t>>> ref_inner_cache;
            std::vector<std::vector<uint32_t>> sub_dict_ends;
            std::string fc_scratch;
            std::vector<uint8_t> blk_str_scratch;
            gc.str_offs.resize(row_ids.size() + 1u, 0u);
            for (size_t r = 0; r < row_ids.size(); ++r) {
                const uint32_t ts = locs[r].touched_slot;
                const uint32_t ir = locs[r].row_in_rg;
                const TzdbChunkDesc &cd = chunk(col_idx, touched_rgs[ts]);
                if (cd.validity_mode == TZDB_VAL_ALL_NULL) {
                    gc.str_offs[r + 1u] = static_cast<uint32_t>(gc.str_bytes.size());
                    continue;
                }
                if (decoded_full.empty() || !decoded_full[ts]) {
                    // Fast selective micro-block extraction on cache-missed large VARCHAR RGs:
                    // reads & decompresses ONLY the touched code/ends/dict micro-blocks!
                    if (!pre_chunks[ts] && !local_full[ts] &&
                        is_block_selective_eligible(cd, rg_hit_counts[ts])) {
                        bool io_failed = false;
                        PointOuterBlockReader *br = get_or_init_br(ts, cd, io_failed);
                        if (io_failed) {
                            record_error(lerr);
                            return;
                        }
                        if (br != nullptr) {
                            if (cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK) {
                                // Fast Block-0 selector probe: skips 100% of exception payload
                                // when the hit row is NULL (0), matches base col (1), or empty (2).
                                TzdbInnerVarcharRefMaskHeader hdr;
                                if (br->uncompressed_bytes() >= sizeof(hdr) &&
                                    br->ReadRange(0u, static_cast<uint32_t>(sizeof(hdr)),
                                                  reinterpret_cast<uint8_t *>(&hdr), lerr,
                                                  io_failed)) {
                                    const uint32_t sel_padded =
                                        tzdb_align_up_u32((cd.row_count + 3u) / 4u, 8u);
                                    if (hdr.num_rows == cd.row_count &&
                                        hdr.ref_col_idx < num_cols() &&
                                        hdr.ref_col_idx != col_idx &&
                                        col_schemas_[hdr.ref_col_idx].logical_type ==
                                            TZDB_TYPE_VARCHAR &&
                                        sizeof(hdr) + sel_padded + hdr.exc_inner_bytes <=
                                            br->uncompressed_bytes()) {
                                        uint8_t sel_byte = 0u;
                                        if (br->ReadByte(static_cast<uint32_t>(sizeof(hdr)) +
                                                             (ir >> 2u),
                                                         sel_byte, lerr, io_failed)) {
                                            const uint8_t code =
                                                (sel_byte >> ((ir & 3u) * 2u)) & 3u;
                                            if (code == 0u) {
                                                gc.str_offs[r + 1u] =
                                                    static_cast<uint32_t>(gc.str_bytes.size());
                                                continue;
                                            }
                                            if (code == 2u) {
                                                gc.valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                                                gc.str_offs[r + 1u] =
                                                    static_cast<uint32_t>(gc.str_bytes.size());
                                                continue;
                                            }
                                            if (code == 1u) {
                                                std::string rload_err;
                                                bool got_ref = false;
                                                bool ref_valid = false;
                                                const uint8_t *ref_p = nullptr;
                                                uint32_t ref_len = 0u;
                                                if (EnsureColumnChunksLoaded(hdr.ref_col_idx,
                                                                             rload_err)) {
                                                    const TzdbChunkDesc &ref_cd =
                                                        chunk(hdr.ref_col_idx, touched_rgs[ts]);
                                                    const int32_t ruc = col_to_uc[hdr.ref_col_idx];
                                                    const bool ref_in_full_cache =
                                                        (ruc >= 0 &&
                                                         cached_inner_chunks
                                                                 [static_cast<size_t>(ruc) *
                                                                      n_touched +
                                                                  ts] != nullptr);
                                                    if (!ref_in_full_cache &&
                                                        is_block_selective_eligible(
                                                            ref_cd, rg_hit_counts[ts])) {
                                                        PointOuterBlockReader ref_br;
                                                        bool ref_io_fail = false;
                                                        if (ref_br.Init(fd_buffered_, file_size_,
                                                                        table_hash_,
                                                                        hdr.ref_col_idx,
                                                                        touched_rgs[ts], ref_cd,
                                                                        rload_err, ref_io_fail) &&
                                                            TryPointExtractVarcharBlockWise(
                                                                ref_br, ref_cd, ir, blk_str_scratch,
                                                                ref_len, ref_valid, rload_err,
                                                                ref_io_fail)) {
                                                            got_ref = true;
                                                            ref_p = (ref_len > 0u)
                                                                        ? blk_str_scratch.data()
                                                                        : nullptr;
                                                        }
                                                    }
                                                    if (!got_ref) {
                                                        auto ref_ptr = resolve_ref_inner(
                                                            hdr.ref_col_idx, ts, ref_inner_cache);
                                                        if (ref_ptr) {
                                                            const auto &ref_vec = *ref_ptr;
                                                            if (TryPointExtractVarcharInner(
                                                                    ref_cd,
                                                                    ref_vec.empty()
                                                                        ? nullptr
                                                                        : ref_vec.data(),
                                                                    ref_vec.size(), ir, ref_p,
                                                                    ref_len, ref_valid,
                                                                    fc_scratch)) {
                                                                got_ref = true;
                                                            }
                                                        }
                                                    }
                                                }
                                                if (got_ref) {
                                                    if (ref_valid) {
                                                        if (static_cast<uint64_t>(
                                                                gc.str_bytes.size()) +
                                                                static_cast<uint64_t>(ref_len) >
                                                            0xFFFFFFFFULL) {
                                                            record_error(
                                                                "Tzdb point-lookup VARCHAR "
                                                                "payload exceeded 4 GiB");
                                                            return;
                                                        }
                                                        gc.valid_bits[r >> 6u] |=
                                                            (1ULL << (r & 63u));
                                                        if (ref_len > 0u) {
                                                            gc.str_bytes.insert(gc.str_bytes.end(),
                                                                                ref_p,
                                                                                ref_p + ref_len);
                                                        }
                                                    }
                                                    gc.str_offs[r + 1u] =
                                                        static_cast<uint32_t>(gc.str_bytes.size());
                                                    continue;
                                                }
                                            }
                                        }
                                    }
                                }
                                if (io_failed) {
                                    record_error(lerr);
                                    return;
                                }
                            } else {
                                uint32_t slen = 0u;
                                bool is_valid = false;
                                if (TryPointExtractVarcharBlockWise(*br, cd, ir, blk_str_scratch,
                                                                    slen, is_valid, lerr,
                                                                    io_failed)) {
                                    if (is_valid) {
                                        if (static_cast<uint64_t>(gc.str_bytes.size()) +
                                                static_cast<uint64_t>(slen) >
                                            0xFFFFFFFFULL) {
                                            record_error(
                                                "Tzdb point-lookup VARCHAR payload exceeded 4 GiB");
                                            return;
                                        }
                                        gc.valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                                        if (slen > 0u) {
                                            gc.str_bytes.insert(gc.str_bytes.end(),
                                                                blk_str_scratch.data(),
                                                                blk_str_scratch.data() + slen);
                                        }
                                    }
                                    gc.str_offs[r + 1u] =
                                        static_cast<uint32_t>(gc.str_bytes.size());
                                    continue;
                                }
                                if (io_failed) {
                                    record_error(lerr);
                                    return;
                                }
                            }
                        }
                    }

                    const std::vector<uint8_t> *in_ptr = ensure_full_chunk(ts);
                    if (!in_ptr) return;
                    const auto &in_vec = *in_ptr;
                    // O(dict_entries) one-time prefix-sum per touched RG for ends_mode == 1
                    // (16-bit lengths) so multi-hit point reads stay O(1)/row without decoding
                    // all 122,880 rows in the chunk.
                    if (cd.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM &&
                        rg_hit_counts[ts] > 2u &&
                        in_vec.size() >= sizeof(TzdbInnerVarcharDictSubstreamHeader)) {
                        TzdbInnerVarcharDictSubstreamHeader sh;
                        std::memcpy(&sh, in_vec.data(), sizeof(sh));
                        if (sh.ends_mode == 1u && sh.num_rows == cd.row_count &&
                            sh.dict_entries > 0u && sh.code_bytes >= 1u && sh.code_bytes <= 3u) {
                            const size_t off_ends = sizeof(sh);
                            const uint32_t exp_ends_bytes = sh.dict_entries * 2u;
                            const size_t off_bytes =
                                off_ends + tzdb_align_up_u64(sh.ends_bytes, 8u);
                            const size_t off_codes =
                                off_bytes + tzdb_align_up_u64(sh.total_dict_bytes, 8u);
                            const uint64_t codes_bytes =
                                static_cast<uint64_t>(sh.code_bytes) * cd.row_count;
                            if (sh.ends_bytes == exp_ends_bytes &&
                                off_codes + codes_bytes <= in_vec.size()) {
                                if (sub_dict_ends.empty()) {
                                    sub_dict_ends.resize(n_touched);
                                }
                                std::vector<uint32_t> &ends_vec = sub_dict_ends[ts];
                                bool ends_ok = !ends_vec.empty();
                                if (!ends_ok) {
                                    ends_vec.resize(sh.dict_entries);
                                    const uint8_t *ep = in_vec.data() + off_ends;
                                    uint32_t acc = 0u;
                                    ends_ok = true;
                                    for (uint32_t e = 0u; e < sh.dict_entries; ++e) {
                                        const uint32_t ln = static_cast<uint32_t>(
                                            ReadU16Le(ep + static_cast<size_t>(e) * 2u));
                                        if (ln > sh.total_dict_bytes - acc) {
                                            ends_ok = false;
                                            ends_vec.clear();
                                            break;
                                        }
                                        acc += ln;
                                        ends_vec[e] = acc;
                                    }
                                }
                                if (ends_ok) {
                                    const uint8_t *cp = in_vec.data() + off_codes;
                                    uint32_t code = static_cast<uint32_t>(cp[ir]);
                                    if (sh.code_bytes >= 2u) {
                                        code |= static_cast<uint32_t>(
                                                    cp[static_cast<size_t>(cd.row_count) + ir])
                                                << 8u;
                                    }
                                    if (sh.code_bytes >= 3u) {
                                        code |= static_cast<uint32_t>(
                                                    cp[static_cast<size_t>(cd.row_count) * 2u + ir])
                                                << 16u;
                                    }
                                    if (code < sh.dict_entries) {
                                        if (code > 0u) {
                                            const uint32_t e0 = ends_vec[code - 1u];
                                            const uint32_t e1 = ends_vec[code];
                                            const uint32_t slen = e1 - e0;
                                            if (static_cast<uint64_t>(gc.str_bytes.size()) +
                                                    static_cast<uint64_t>(slen) >
                                                0xFFFFFFFFULL) {
                                                record_error(
                                                    "Tzdb point-lookup VARCHAR payload exceeded "
                                                    "4 GiB");
                                                return;
                                            }
                                            gc.valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                                            if (slen > 0u) {
                                                const uint8_t *db = in_vec.data() + off_bytes;
                                                const uint8_t *sp_fast =
                                                    (sh.bytes_backwards != 0u)
                                                        ? (db + (sh.total_dict_bytes - e1))
                                                        : (db + e0);
                                                gc.str_bytes.insert(gc.str_bytes.end(), sp_fast,
                                                                    sp_fast + slen);
                                            }
                                        }
                                        gc.str_offs[r + 1u] =
                                            static_cast<uint32_t>(gc.str_bytes.size());
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                    const uint8_t *sp = nullptr;
                    uint32_t slen = 0u;
                    bool is_valid = false;
                    if (TryPointExtractVarcharInner(cd, in_vec.empty() ? nullptr : in_vec.data(),
                                                    in_vec.size(), ir, sp, slen, is_valid,
                                                    fc_scratch)) {
                        if (is_valid) {
                            if (static_cast<uint64_t>(gc.str_bytes.size()) +
                                    static_cast<uint64_t>(slen) >
                                0xFFFFFFFFULL) {
                                record_error("Tzdb point-lookup VARCHAR payload exceeded 4 GiB");
                                return;
                            }
                            gc.valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                            if (slen > 0u) {
                                gc.str_bytes.insert(gc.str_bytes.end(), sp, sp + slen);
                            }
                        }
                        gc.str_offs[r + 1u] = static_cast<uint32_t>(gc.str_bytes.size());
                        continue;
                    }
                    // O(1) point extraction for VARCHAR_REF_MASK using cached inner chunks or
                    // selective block reads on the base column.
                    if (cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK && rg_hit_counts[ts] <= 64u) {
                        if (in_vec.size() >= sizeof(TzdbInnerVarcharRefMaskHeader)) {
                            TzdbInnerVarcharRefMaskHeader hdr;
                            std::memcpy(&hdr, in_vec.data(), sizeof(hdr));
                            const uint32_t sel_padded =
                                tzdb_align_up_u32((cd.row_count + 3u) / 4u, 8u);
                            if (hdr.num_rows == cd.row_count && hdr.ref_col_idx < num_cols() &&
                                hdr.ref_col_idx != col_idx &&
                                col_schemas_[hdr.ref_col_idx].logical_type == TZDB_TYPE_VARCHAR &&
                                sizeof(hdr) + sel_padded + hdr.exc_inner_bytes <= in_vec.size()) {
                                const uint8_t *sel = in_vec.data() + sizeof(hdr);
                                const uint8_t code = (sel[ir >> 2u] >> ((ir & 3u) * 2u)) & 3u;
                                bool rm_handled = false;
                                bool rm_valid = false;
                                const uint8_t *rm_ptr = nullptr;
                                uint32_t rm_len = 0u;
                                if (code == 0u) {
                                    rm_handled = true;
                                    rm_valid = false;
                                } else if (code == 2u) {
                                    rm_handled = true;
                                    rm_valid = true;
                                } else if (code == 1u) {
                                    std::string rload_err;
                                    if (EnsureColumnChunksLoaded(hdr.ref_col_idx, rload_err)) {
                                        const TzdbChunkDesc &ref_cd =
                                            chunk(hdr.ref_col_idx, touched_rgs[ts]);
                                        const int32_t ruc = col_to_uc[hdr.ref_col_idx];
                                        const bool ref_in_full_cache =
                                            (ruc >= 0 &&
                                             cached_inner_chunks[static_cast<size_t>(ruc) *
                                                                     n_touched +
                                                                 ts] != nullptr);
                                        if (!ref_in_full_cache &&
                                            is_block_selective_eligible(ref_cd,
                                                                        rg_hit_counts[ts])) {
                                            PointOuterBlockReader ref_br;
                                            bool ref_io_fail = false;
                                            if (ref_br.Init(fd_buffered_, file_size_, table_hash_,
                                                            hdr.ref_col_idx, touched_rgs[ts],
                                                            ref_cd, rload_err, ref_io_fail) &&
                                                TryPointExtractVarcharBlockWise(
                                                    ref_br, ref_cd, ir, blk_str_scratch, rm_len,
                                                    rm_valid, rload_err, ref_io_fail)) {
                                                rm_handled = true;
                                                rm_ptr =
                                                    (rm_len > 0u) ? blk_str_scratch.data() : nullptr;
                                            }
                                        }
                                        if (!rm_handled) {
                                            auto ref_ptr = resolve_ref_inner(hdr.ref_col_idx, ts,
                                                                             ref_inner_cache);
                                            if (ref_ptr) {
                                                const auto &ref_vec = *ref_ptr;
                                                if (TryPointExtractVarcharInner(
                                                        ref_cd,
                                                        ref_vec.empty() ? nullptr : ref_vec.data(),
                                                        ref_vec.size(), ir, rm_ptr, rm_len,
                                                        rm_valid, fc_scratch)) {
                                                    rm_handled = true;
                                                }
                                            }
                                        }
                                    }
                                } else if (code == 3u && hdr.num_exceptions > 0u) {
                                    const uint32_t exc_idx = CountRefMaskExceptionsBefore(sel, ir);
                                    if (exc_idx < hdr.num_exceptions) {
                                        TzdbChunkDesc exc_cd;
                                        std::memset(&exc_cd, 0, sizeof(exc_cd));
                                        exc_cd.row_count = hdr.num_exceptions;
                                        exc_cd.inner_codec = hdr.exc_inner_codec;
                                        exc_cd.outer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
                                        exc_cd.validity_mode = hdr.exc_val_mode;
                                        exc_cd.compressed_bytes = hdr.exc_inner_bytes;
                                        exc_cd.uncompressed_bytes = hdr.exc_inner_bytes;
                                        bool exc_valid = false;
                                        if (TryPointExtractVarcharInner(
                                                exc_cd, in_vec.data() + sizeof(hdr) + sel_padded,
                                                hdr.exc_inner_bytes, exc_idx, rm_ptr, rm_len,
                                                exc_valid, fc_scratch)) {
                                            rm_handled = true;
                                            rm_valid = true;
                                        }
                                    }
                                }
                                if (rm_handled) {
                                    if (rm_valid) {
                                        if (static_cast<uint64_t>(gc.str_bytes.size()) +
                                                static_cast<uint64_t>(rm_len) >
                                            0xFFFFFFFFULL) {
                                            record_error(
                                                "Tzdb point-lookup VARCHAR payload exceeded 4 GiB");
                                            return;
                                        }
                                        gc.valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                                        if (rm_len > 0u) {
                                            gc.str_bytes.insert(gc.str_bytes.end(), rm_ptr,
                                                                rm_ptr + rm_len);
                                        }
                                    }
                                    gc.str_offs[r + 1u] =
                                        static_cast<uint32_t>(gc.str_bytes.size());
                                    continue;
                                }
                            }
                        }
                    }
                    if (decoded_full.empty()) {
                        dec_offs.resize(n_touched);
                        dec_bytes.resize(n_touched);
                        dec_valids.resize(n_touched);
                        decoded_full.assign(n_touched, 0u);
                    }
                    bool ok = false;
                    if (cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK) {
                        ok = DecodeVarcharRgCpu(col_idx, touched_rgs[ts], dec_offs[ts],
                                                dec_bytes[ts], dec_valids[ts], lerr,
                                                /*prefer_direct=*/false,
                                                /*allow_parallel_blocks=*/false);
                    } else {
                        TzdbChunkDesc cd_none = cd;
                        cd_none.outer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
                        cd_none.compressed_bytes = static_cast<uint32_t>(in_vec.size());
                        ok = DecodeTzdbVarcharChunkCpu(cd_none,
                                                       in_vec.empty() ? nullptr : in_vec.data(),
                                                       dec_offs[ts], dec_bytes[ts], dec_valids[ts],
                                                       lerr, /*allow_parallel_blocks=*/false);
                    }
                    if (!ok) {
                        record_error(lerr);
                        return;
                    }
                    decoded_full[ts] = 1u;
                }
                if (BitValid(dec_valids[ts].data(), ir)) {
                    const uint32_t b0 = dec_offs[ts][ir];
                    const uint32_t b1 = dec_offs[ts][ir + 1u];
                    const uint32_t slen = (b1 >= b0) ? (b1 - b0) : 0u;
                    if (static_cast<uint64_t>(gc.str_bytes.size()) + static_cast<uint64_t>(slen) >
                        0xFFFFFFFFULL) {
                        record_error("Tzdb point-lookup VARCHAR payload exceeded 4 GiB");
                        return;
                    }
                    gc.valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                    if (slen > 0u) {
                        gc.str_bytes.insert(gc.str_bytes.end(), dec_bytes[ts].data() + b0,
                                            dec_bytes[ts].data() + b1);
                    }
                }
                gc.str_offs[r + 1u] = static_cast<uint32_t>(gc.str_bytes.size());
            }
        }
    };

    // Dynamic LPT per-column parallel decode across strictly <= 8 concurrent threads
    // (calling thread + <= 7 persistent TzdbPointReadPool workers).
    if ((n_ucols >= 8u || (n_ucols >= 2u && (n_touched >= 4u || row_ids.size() >= 64u))) &&
        !row_ids.empty()) {
        TzdbPointReadPool().ParallelFor(n_ucols, [&](size_t slot) {
            if (failed.load(std::memory_order_acquire)) return;
            fetch_col_fn(col_order[slot]);
        });
    } else {
        for (size_t slot = 0u; slot < n_ucols && !failed.load(std::memory_order_acquire); ++slot) {
            fetch_col_fn(col_order[slot]);
        }
    }

    if (failed.load(std::memory_order_acquire)) {
        err = first_err;
        return false;
    }

    // Single bulk cache insertion under one lock for any full chunks loaded on miss.
    bool any_new_full = false;
    for (size_t uc = 0u; uc < n_ucols; ++uc) {
        if (!per_col_new_cache[uc].empty()) {
            any_new_full = true;
            break;
        }
    }
    if (any_new_full) {
        constexpr size_t kMaxPointCacheBytes = 512ULL << 20;
        std::lock_guard<std::mutex> lk(point_cache_mu_);
        for (size_t uc = 0u; uc < n_ucols; ++uc) {
            const auto &items = per_col_new_cache[uc];
            for (size_t k = 0u; k < items.size(); ++k) {
                const auto &inner = items[k].inner;
                if (!inner) continue;
                const size_t entry_bytes = inner->size();
                if (entry_bytes > (kMaxPointCacheBytes >> 2u)) continue;
                const uint64_t key = items[k].key;
                auto it = point_cache_map_.find(key);
                if (it != point_cache_map_.end()) {
                    point_cache_lru_.splice(point_cache_lru_.begin(), point_cache_lru_, it->second);
                    continue;
                }
                while (point_cache_bytes_ + entry_bytes > kMaxPointCacheBytes &&
                       !point_cache_lru_.empty()) {
                    const auto &back = point_cache_lru_.back();
                    point_cache_bytes_ -= back.inner_bytes ? back.inner_bytes->size() : 0u;
                    point_cache_map_.erase(back.key);
                    point_cache_lru_.pop_back();
                }
                point_cache_lru_.push_front(PointChunkCacheEntry{key, inner});
                point_cache_map_[key] = point_cache_lru_.begin();
                point_cache_bytes_ += entry_bytes;
            }
        }
    }
    return true;
}

bool TzdbTableHandle::FetchRowsByIds64(const std::vector<uint64_t> &row_ids,
                                       const std::vector<uint32_t> &col_ids, DataChunk &out_chunk,
                                       std::string &err) const {
    const size_t n_cols = col_ids.size();
    vector<LogicalType> out_types;
    out_types.reserve(n_cols);
    std::vector<uint32_t> unique_cols;
    unique_cols.reserve(n_cols);
    std::vector<size_t> out_to_ucol(n_cols, 0u);
    std::unordered_map<uint32_t, size_t> col_to_slot;
    col_to_slot.reserve(n_cols);
    for (size_t i = 0; i < n_cols; ++i) {
        if (col_ids[i] >= num_cols()) {
            err = "FetchRowsByIds column index out of range";
            return false;
        }
        out_types.push_back(duckdb_types_[col_ids[i]]);
        auto ins = col_to_slot.emplace(col_ids[i], unique_cols.size());
        if (ins.second) {
            unique_cols.push_back(col_ids[i]);
        }
        out_to_ucol[i] = ins.first->second;
    }

    const idx_t need_cap =
        std::max<idx_t>(static_cast<idx_t>(STANDARD_VECTOR_SIZE), static_cast<idx_t>(row_ids.size()));
    bool need_init = (out_chunk.ColumnCount() != n_cols);
    if (!need_init) {
        for (size_t i = 0; i < n_cols; ++i) {
            if (out_chunk.data[i].GetType() != out_types[i]) {
                need_init = true;
                break;
            }
        }
    }
    if (need_init || row_ids.size() > STANDARD_VECTOR_SIZE) {
        out_chunk.Initialize(Allocator::DefaultAllocator(), out_types, need_cap);
    } else {
        out_chunk.Reset();
    }

    if (row_ids.empty()) {
        out_chunk.SetCardinality(0);
        return true;
    }

    std::vector<GatheredPointCol> gathered;
    if (!GatherPointRowsForUniqueCols(unique_cols, row_ids, gathered, err)) {
        return false;
    }

    const idx_t out_cnt = static_cast<idx_t>(row_ids.size());
    for (size_t out_c = 0; out_c < n_cols; ++out_c) {
        const GatheredPointCol &gc = gathered[out_to_ucol[out_c]];
        if (!gc.is_varchar) {
            WriteTzdbFixedSliceToVector(col_schemas_[col_ids[out_c]], gc.fixed_vals.data(),
                                        gc.valid_bits.data(), 0u, out_cnt, out_chunk.data[out_c]);
        } else {
            WriteTzdbVarcharSliceToVector(gc.str_offs.data(), gc.str_bytes.data(),
                                          gc.valid_bits.data(), 0u, out_cnt, out_chunk.data[out_c]);
        }
    }
    out_chunk.SetCardinality(out_cnt);
    return true;
}

bool TzdbTableHandle::ReadRowsByRowIds(const std::vector<uint32_t> &col_indices,
                                       const std::vector<LogicalType> &col_types,
                                       const std::vector<uint64_t> &row_ids,
                                       ColumnDataCollection &out_collection,
                                       std::string &error_out) const {
    const size_t n_cols = col_indices.size();
    if (col_types.size() != n_cols) {
        error_out = "ReadRowsByRowIds column index/type count mismatch";
        return false;
    }
    const vector<LogicalType> &coll_types = out_collection.Types();
    if (coll_types.size() != n_cols) {
        error_out = "ReadRowsByRowIds output collection column count mismatch";
        return false;
    }
    for (size_t i = 0; i < n_cols; ++i) {
        if (coll_types[i] != col_types[i]) {
            error_out = "ReadRowsByRowIds output collection column type mismatch";
            return false;
        }
    }

    std::vector<uint32_t> unique_cols;
    unique_cols.reserve(n_cols);
    std::vector<size_t> out_to_ucol(n_cols, 0u);
    std::unordered_map<uint32_t, size_t> col_to_slot;
    col_to_slot.reserve(n_cols);

    for (size_t i = 0; i < n_cols; ++i) {
        const uint32_t cid = col_indices[i];
        if (cid == kRowIdColSentinel) {
            if (col_types[i].id() != LogicalTypeId::BIGINT &&
                col_types[i].id() != LogicalTypeId::UBIGINT) {
                error_out = "ReadRowsByRowIds rowid column requires BIGINT or UBIGINT type";
                return false;
            }
            continue;
        }
        if (cid == kEmptyColSentinel) {
            continue;
        }
        if (cid >= num_cols()) {
            error_out = "ReadRowsByRowIds column index out of range";
            return false;
        }
        if (col_types[i].InternalType() != duckdb_types_[cid].InternalType()) {
            error_out = "ReadRowsByRowIds column physical type mismatch";
            return false;
        }
        auto ins = col_to_slot.emplace(cid, unique_cols.size());
        if (ins.second) {
            unique_cols.push_back(cid);
        }
        out_to_ucol[i] = ins.first->second;
    }

    if (row_ids.empty()) {
        return true;
    }
    if (n_cols == 0u) {
        error_out = "ReadRowsByRowIds cannot emit rows for 0-column projection";
        return false;
    }

    std::vector<GatheredPointCol> gathered;
    if (!GatherPointRowsForUniqueCols(unique_cols, row_ids, gathered, error_out)) {
        return false;
    }

    const size_t total = row_ids.size();
    const idx_t chunk_cap = std::max<idx_t>(
        1u, std::min<idx_t>(static_cast<idx_t>(STANDARD_VECTOR_SIZE), static_cast<idx_t>(total)));
    vector<LogicalType> chunk_types(col_types.begin(), col_types.end());
    DataChunk chunk;
    chunk.Initialize(Allocator::DefaultAllocator(), chunk_types, chunk_cap);
    ColumnDataAppendState append_state;
    out_collection.InitializeAppend(append_state);

    for (size_t offset = 0u; offset < total; offset += static_cast<size_t>(chunk_cap)) {
        const idx_t cnt =
            static_cast<idx_t>(std::min<size_t>(static_cast<size_t>(chunk_cap), total - offset));
        chunk.Reset();
        for (size_t out_c = 0u; out_c < n_cols; ++out_c) {
            const uint32_t cid = col_indices[out_c];
            if (cid == kRowIdColSentinel) {
                Vector &vec = chunk.data[out_c];
                FlatVector::Validity(vec).Reset(chunk_cap);
                if (col_types[out_c].id() == LogicalTypeId::UBIGINT) {
                    uint64_t *dst = FlatVector::GetData<uint64_t>(vec);
                    for (idx_t r = 0; r < cnt; ++r) {
                        dst[r] = row_ids[offset + static_cast<size_t>(r)];
                    }
                } else {
                    int64_t *dst = FlatVector::GetData<int64_t>(vec);
                    for (idx_t r = 0; r < cnt; ++r) {
                        dst[r] = static_cast<int64_t>(row_ids[offset + static_cast<size_t>(r)]);
                    }
                }
            } else if (cid == kEmptyColSentinel) {
                Vector &vec = chunk.data[out_c];
                auto &val = FlatVector::Validity(vec);
                val.Reset(chunk_cap);
                for (idx_t r = 0; r < cnt; ++r) {
                    val.SetInvalid(r);
                }
            } else {
                const GatheredPointCol &gc = gathered[out_to_ucol[out_c]];
                if (!gc.is_varchar) {
                    WriteTzdbFixedSliceToVector(col_schemas_[cid], gc.fixed_vals.data(),
                                                gc.valid_bits.data(),
                                                static_cast<uint32_t>(offset), cnt,
                                                chunk.data[out_c]);
                } else {
                    WriteTzdbVarcharSliceToVector(gc.str_offs.data(), gc.str_bytes.data(),
                                                  gc.valid_bits.data(),
                                                  static_cast<uint32_t>(offset), cnt,
                                                  chunk.data[out_c]);
                }
            }
        }
        chunk.SetCardinality(cnt);
        out_collection.Append(append_state, chunk);
    }
    return true;
}

// ============================================================================
// TzdbRegistry Implementation
// ============================================================================

namespace {

std::atomic<uint64_t> g_tzdb_registry_epoch(1ULL);

inline void BumpTzdbRegistryEpoch() {
    g_tzdb_registry_epoch.fetch_add(1ULL, std::memory_order_acq_rel);
}

struct IntraQueryTzdbMemoSlot {
    const ClientContext *ctx;
    const DuckTableEntry *dt;
    const DuckTransaction *dtx;
    transaction_t tx_id;
    transaction_t qid;
    uint64_t duck_rows;
    uint64_t reg_epoch;
    bool valid;
    bool has_handle;
    std::weak_ptr<TzdbTableHandle> handle;

    IntraQueryTzdbMemoSlot()
        : ctx(nullptr),
          dt(nullptr),
          dtx(nullptr),
          tx_id(0),
          qid(0),
          duck_rows(0ULL),
          reg_epoch(0ULL),
          valid(false),
          has_handle(false) {}
};

struct IntraQueryTzdbMemo {
    static const size_t kSlots = 4u;
    IntraQueryTzdbMemoSlot slots[kSlots];
    size_t next_slot;

    IntraQueryTzdbMemo() : next_slot(0u) {}
};

} // namespace

TzdbRegistry &TzdbRegistry::Instance() {
    static TzdbRegistry *inst = new TzdbRegistry();
    return *inst;
}

bool TzdbRegistry::IsTzdbDiscoveryEnabled(ClientContext *ctx) {
    (void)ctx;
    const char *env = std::getenv("TQEX_STORAGE_FORMAT");
    if (env && env[0]) {
        const std::string val = ToLowerAscii(TrimAscii(std::string(env)));
        if (val == "duckdb") {
            return false;
        }
    }
    return true;
}

std::shared_ptr<TzdbTableHandle> TzdbRegistry::OpenOrGet(const std::string &tzdb_path,
                                                         std::string &err) {
    const std::string canon = CanonicalizePath(tzdb_path);
    uint64_t dev = 0ULL;
    uint64_t ino = 0ULL;
    uint64_t sz = 0ULL;
    int64_t msec = 0LL;
    int64_t mnsec = 0LL;
    if (!StatFileInfo(canon, dev, ino, sz, msec, mnsec)) {
        err = "tzdb file not found or not a regular file: " + tzdb_path;
        return std::shared_ptr<TzdbTableHandle>();
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        std::unordered_map<std::string, CachedHandleEntry>::const_iterator it = handles_.find(canon);
        if (it != handles_.end()) {
            const CachedHandleEntry &e = it->second;
            if (e.handle && e.dev == dev && e.ino == ino && e.size == sz &&
                e.mtime_sec == msec && e.mtime_nsec == mnsec) {
                return e.handle;
            }
        }
    }

    std::shared_ptr<TzdbTableHandle> opened = TzdbTableHandle::Open(canon, err);
    if (!opened) {
        return std::shared_ptr<TzdbTableHandle>();
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        CachedHandleEntry entry;
        entry.dev = dev;
        entry.ino = ino;
        entry.size = sz;
        entry.mtime_sec = msec;
        entry.mtime_nsec = mnsec;
        entry.handle = opened;
        handles_[canon] = entry;
    }
    return opened;
}

void TzdbRegistry::Invalidate(const std::string &tzdb_path) {
    PointBlockCacheInstance().Clear();
    ColStatsCacheInstance().Clear();
    const std::string canon = CanonicalizePath(tzdb_path);
    std::string tz_dir;
    std::string tz_stem;
    SplitPathDirStem(canon, tz_dir, tz_stem);
    const std::string tz_stem_low = ToLowerAscii(tz_stem);

    std::lock_guard<std::mutex> lk(mu_);
    handles_.erase(canon);
    handles_.erase(tzdb_path);
    negative_table_cache_.clear();
    BumpTzdbRegistryEpoch();

    // Re-enable companion discovery only for DB/table invalidations matching this freshly written
    // `.tzdb` path (never un-invalidate unrelated mutated databases in the same directory).
    for (std::unordered_set<std::string>::iterator it = invalidated_tables_.begin();
         it != invalidated_tables_.end();) {
        const size_t sep = it->find('\x1f');
        bool match = false;
        if (sep != std::string::npos) {
            const std::string db_part = it->substr(0u, sep);
            const std::string tbl_part = it->substr(sep + 1u);
            std::string db_dir;
            std::string db_stem;
            SplitPathDirStem(db_part, db_dir, db_stem);
            const std::string db_stem_low = ToLowerAscii(db_stem);
            if (db_dir == tz_dir &&
                (canon == db_part + ".tzdb" || tz_stem_low == db_stem_low ||
                 tz_stem_low == tbl_part || tz_stem_low == db_stem_low + "." + tbl_part)) {
                match = true;
            }
        }
        if (match) {
            it = invalidated_tables_.erase(it);
        } else {
            ++it;
        }
    }
    for (std::unordered_set<std::string>::iterator it = invalidated_dbs_.begin();
         it != invalidated_dbs_.end();) {
        std::string db_dir;
        std::string db_stem;
        SplitPathDirStem(*it, db_dir, db_stem);
        const std::string db_stem_low = ToLowerAscii(db_stem);
        const bool match = (db_dir == tz_dir) &&
                           (canon == *it + ".tzdb" || tz_stem_low == db_stem_low ||
                            (tz_stem_low.size() > db_stem_low.size() + 1u &&
                             tz_stem_low.compare(0u, db_stem_low.size(), db_stem_low) == 0 &&
                             tz_stem_low[db_stem_low.size()] == '.'));
        if (match) {
            it = invalidated_dbs_.erase(it);
        } else {
            ++it;
        }
    }
}

void TzdbRegistry::InvalidateAll() {
    PointBlockCacheInstance().Clear();
    ColStatsCacheInstance().Clear();
    std::lock_guard<std::mutex> lk(mu_);
    handles_.clear();
    discovered_table_paths_.clear();
    table_hashes_.clear();
    negative_table_cache_.clear();
    invalidated_tables_.clear();
    invalidated_dbs_.clear();
    BumpTzdbRegistryEpoch();
}

static std::string MakeTableCacheKey(const std::string &db_path, const std::string &table_name) {
    return CanonicalizePath(db_path) + "\x1f" + ToLowerAscii(table_name);
}

std::vector<uint64_t> TzdbRegistry::InvalidateTable(const std::string &db_path,
                                                    const std::string &table_name) {
    const std::string canon_db = CanonicalizePath(db_path);
    const std::string key = MakeTableCacheKey(db_path, table_name);
    std::vector<uint64_t> evicted_hashes;
    std::unordered_set<uint64_t> seen;
    auto push_hash = [&](uint64_t h) {
        if (h != 0ULL && seen.insert(h).second) {
            evicted_hashes.push_back(h);
        }
    };

    std::lock_guard<std::mutex> lk(mu_);
    std::unordered_map<std::string, uint64_t>::iterator hit = table_hashes_.find(key);
    if (hit != table_hashes_.end()) {
        push_hash(hit->second);
        table_hashes_.erase(hit);
    }
    std::unordered_map<std::string, std::string>::iterator dit = discovered_table_paths_.find(key);
    if (dit != discovered_table_paths_.end()) {
        std::unordered_map<std::string, CachedHandleEntry>::const_iterator ch =
            handles_.find(dit->second);
        if (ch != handles_.end() && ch->second.handle) {
            push_hash(ch->second.handle->table_hash());
        }
        discovered_table_paths_.erase(dit);
    }
    std::unordered_map<std::string, std::string>::iterator eit = explicit_table_paths_.find(key);
    if (eit != explicit_table_paths_.end()) {
        std::unordered_map<std::string, CachedHandleEntry>::const_iterator ch =
            handles_.find(eit->second);
        if (ch != handles_.end() && ch->second.handle) {
            push_hash(ch->second.handle->table_hash());
        }
        explicit_table_paths_.erase(eit);
    }
    negative_table_cache_.erase(key);
    if (!canon_db.empty() && db_path != ":memory:") {
        invalidated_tables_.insert(key);
    }
    ColStatsCacheInstance().Clear();
    BumpTzdbRegistryEpoch();
    return evicted_hashes;
}

std::vector<uint64_t> TzdbRegistry::InvalidateDatabase(const std::string &db_path) {
    const std::string canon_db = CanonicalizePath(db_path);
    std::vector<uint64_t> evicted_hashes;
    std::unordered_set<uint64_t> seen;
    auto push_hash = [&](uint64_t h) {
        if (h != 0ULL && seen.insert(h).second) {
            evicted_hashes.push_back(h);
        }
    };

    std::lock_guard<std::mutex> lk(mu_);
    if (canon_db.empty() || db_path == ":memory:") {
        for (std::unordered_map<std::string, uint64_t>::const_iterator it = table_hashes_.begin();
             it != table_hashes_.end(); ++it) {
            push_hash(it->second);
        }
        for (std::unordered_map<std::string, CachedHandleEntry>::const_iterator it =
                 handles_.begin();
             it != handles_.end(); ++it) {
            if (it->second.handle) {
                push_hash(it->second.handle->table_hash());
            }
        }
        table_hashes_.clear();
        discovered_table_paths_.clear();
        handles_.clear();
        negative_table_cache_.clear();
        ColStatsCacheInstance().Clear();
        BumpTzdbRegistryEpoch();
        return evicted_hashes;
    }

    const std::string prefix = canon_db + "\x1f";
    for (std::unordered_map<std::string, uint64_t>::iterator it = table_hashes_.begin();
         it != table_hashes_.end();) {
        if (it->first.compare(0u, prefix.size(), prefix) == 0) {
            push_hash(it->second);
            it = table_hashes_.erase(it);
        } else {
            ++it;
        }
    }
    for (std::unordered_map<std::string, std::string>::iterator it = discovered_table_paths_.begin();
         it != discovered_table_paths_.end();) {
        if (it->first.compare(0u, prefix.size(), prefix) == 0) {
            std::unordered_map<std::string, CachedHandleEntry>::const_iterator ch =
                handles_.find(it->second);
            if (ch != handles_.end() && ch->second.handle) {
                push_hash(ch->second.handle->table_hash());
            }
            it = discovered_table_paths_.erase(it);
        } else {
            ++it;
        }
    }
    for (std::unordered_map<std::string, std::string>::iterator it = explicit_table_paths_.begin();
         it != explicit_table_paths_.end();) {
        if (it->first.compare(0u, prefix.size(), prefix) == 0) {
            std::unordered_map<std::string, CachedHandleEntry>::const_iterator ch =
                handles_.find(it->second);
            if (ch != handles_.end() && ch->second.handle) {
                push_hash(ch->second.handle->table_hash());
            }
            it = explicit_table_paths_.erase(it);
        } else {
            ++it;
        }
    }
    for (std::unordered_set<std::string>::iterator it = negative_table_cache_.begin();
         it != negative_table_cache_.end();) {
        if (it->compare(0u, prefix.size(), prefix) == 0) {
            it = negative_table_cache_.erase(it);
        } else {
            ++it;
        }
    }
    invalidated_dbs_.insert(canon_db);
    ColStatsCacheInstance().Clear();
    BumpTzdbRegistryEpoch();
    return evicted_hashes;
}

void TzdbRegistry::RegisterTablePath(const std::string &db_path, const std::string &table_name,
                                     const std::string &tzdb_path) {
    const std::string canon_db = CanonicalizePath(db_path);
    const std::string key = canon_db + "\x1f" + ToLowerAscii(table_name);
    const std::string canon = CanonicalizePath(tzdb_path);
    std::lock_guard<std::mutex> lk(mu_);
    explicit_table_paths_[key] = canon;
    discovered_table_paths_.erase(key);
    negative_table_cache_.erase(key);
    invalidated_tables_.erase(key);
    if (!canon_db.empty()) {
        invalidated_dbs_.erase(canon_db);
    }
    BumpTzdbRegistryEpoch();
}

void TzdbRegistry::UnregisterTablePath(const std::string &db_path, const std::string &table_name) {
    const std::string key = MakeTableCacheKey(db_path, table_name);
    std::lock_guard<std::mutex> lk(mu_);
    explicit_table_paths_.erase(key);
    discovered_table_paths_.erase(key);
    table_hashes_.erase(key);
    negative_table_cache_.erase(key);
    BumpTzdbRegistryEpoch();
}

void TzdbRegistry::ClearNegativeCache() {
    std::lock_guard<std::mutex> lk(mu_);
    negative_table_cache_.clear();
    BumpTzdbRegistryEpoch();
}

std::shared_ptr<TzdbTableHandle> TzdbRegistry::FindForDuckTable(ClientContext &ctx,
                                                                DuckTableEntry &dt) {
    return FindForDuckTableImpl(&ctx, dt);
}

std::shared_ptr<TzdbTableHandle> TzdbRegistry::FindForDuckTable(DuckTableEntry &dt) {
    return FindForDuckTableImpl(nullptr, dt);
}

std::shared_ptr<TzdbTableHandle> TzdbRegistry::FindForDuckTableImpl(ClientContext *ctx,
                                                                    DuckTableEntry &dt) {
    if (dt.deleted || !IsTzdbDiscoveryEnabled(ctx)) {
        return std::shared_ptr<TzdbTableHandle>();
    }
    DataTable &storage = dt.GetStorage();
    const uint64_t duck_rows = static_cast<uint64_t>(storage.GetTotalRows());

    // 1. Reject immediately if the active transaction has uncommitted LocalStorage rows, and
    //    check the strictly intra-query verification memo (expires automatically on next query_id
    //    or any registry invalidation) to avoid O(num_cols) repeated realpath/stat/schema checks
    //    during wide-projection optimizer statistics propagation.
    const DuckTransaction *dtx_ptr = nullptr;
    transaction_t dtx_id = 0;
    transaction_t active_qid = MAXIMUM_QUERY_ID;
    const uint64_t reg_epoch = g_tzdb_registry_epoch.load(std::memory_order_acquire);
    if (ctx != nullptr) {
        DuckTransaction &dtx = DuckTransaction::Get(*ctx, dt.catalog);
        if (LocalStorage::Get(dtx).Find(storage)) {
            return std::shared_ptr<TzdbTableHandle>();
        }
        dtx_ptr = &dtx;
        dtx_id = dtx.transaction_id;
        active_qid = dtx.active_query.load(std::memory_order_relaxed);
        if (active_qid != MAXIMUM_QUERY_ID) {
            thread_local IntraQueryTzdbMemo tl_memo;
            for (size_t i = 0u; i < IntraQueryTzdbMemo::kSlots; ++i) {
                const IntraQueryTzdbMemoSlot &s = tl_memo.slots[i];
                if (s.valid && s.ctx == ctx && s.dt == &dt && s.dtx == dtx_ptr &&
                    s.tx_id == dtx_id && s.qid == active_qid && s.duck_rows == duck_rows &&
                    s.reg_epoch == reg_epoch) {
                    if (!s.has_handle) {
                        return std::shared_ptr<TzdbTableHandle>();
                    }
                    std::shared_ptr<TzdbTableHandle> h = s.handle.lock();
                    if (h) {
                        return h;
                    }
                    break;
                }
            }
        }
    }

    auto record_intra_query_memo = [&](const std::shared_ptr<TzdbTableHandle> &h)
        -> std::shared_ptr<TzdbTableHandle> {
        if (ctx != nullptr && dtx_ptr != nullptr && active_qid != MAXIMUM_QUERY_ID &&
            g_tzdb_registry_epoch.load(std::memory_order_acquire) == reg_epoch) {
            thread_local IntraQueryTzdbMemo tl_memo;
            size_t slot_idx = tl_memo.next_slot;
            for (size_t i = 0u; i < IntraQueryTzdbMemo::kSlots; ++i) {
                const IntraQueryTzdbMemoSlot &s = tl_memo.slots[i];
                if (s.valid && s.ctx == ctx && s.dt == &dt && s.qid == active_qid) {
                    slot_idx = i;
                    break;
                }
            }
            if (slot_idx == tl_memo.next_slot) {
                tl_memo.next_slot = (tl_memo.next_slot + 1u) % IntraQueryTzdbMemo::kSlots;
            }
            IntraQueryTzdbMemoSlot &dst = tl_memo.slots[slot_idx];
            dst.ctx = ctx;
            dst.dt = &dt;
            dst.dtx = dtx_ptr;
            dst.tx_id = dtx_id;
            dst.qid = active_qid;
            dst.duck_rows = duck_rows;
            dst.reg_epoch = reg_epoch;
            dst.valid = true;
            dst.has_handle = static_cast<bool>(h);
            dst.handle = h;
        }
        return h;
    };

    auto &attached = dt.ParentCatalog().GetAttached();
    auto &manager = attached.GetStorageManager();
    const bool is_read_only = attached.IsReadOnly();
    const std::string db_path = manager.GetDBPath();
    const std::string canon_db = CanonicalizePath(db_path);
    const std::string table_name = dt.name;
    const std::string key = canon_db + "\x1f" + ToLowerAscii(table_name);
    // Strictly preserve read-only 0-row metadata stubs (e.g. shell.db + shell.tzdb).
    const bool is_ro_zero_stub = (is_read_only && duck_rows == 0ULL);

    // 2. Check in-process invalidation and cached path lookup under registry mutex.
    std::string known_path;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!is_ro_zero_stub &&
            (invalidated_tables_.find(key) != invalidated_tables_.end() ||
             (!canon_db.empty() && invalidated_dbs_.find(canon_db) != invalidated_dbs_.end()))) {
            return record_intra_query_memo(std::shared_ptr<TzdbTableHandle>());
        }
        if (negative_table_cache_.find(key) != negative_table_cache_.end()) {
            return record_intra_query_memo(std::shared_ptr<TzdbTableHandle>());
        }
        std::unordered_map<std::string, std::string>::const_iterator eit =
            explicit_table_paths_.find(key);
        if (eit != explicit_table_paths_.end()) {
            known_path = eit->second;
        } else {
            std::unordered_map<std::string, std::string>::const_iterator dit =
                discovered_table_paths_.find(key);
            if (dit != discovered_table_paths_.end()) {
                known_path = dit->second;
            }
        }
    }

    // 3. Reject non-stub tables when WAL or writable DuckDB storage has uncommitted/committed DML.
    const bool has_wal_mem = (!manager.InMemory() && manager.GetWALSize() > 0);
    bool wal_file_nonempty = false;
    if (!is_ro_zero_stub && !db_path.empty() && db_path != ":memory:") {
        uint64_t wdev = 0ULL, wino = 0ULL, wsz = 0ULL;
        int64_t wmsec = 0LL, wmnsec = 0LL;
        if (StatFileInfo(db_path + ".wal", wdev, wino, wsz, wmsec, wmnsec) && wsz > 0ULL) {
            wal_file_nonempty = true;
        }
    }
    if (!is_ro_zero_stub && (has_wal_mem || wal_file_nonempty)) {
        return record_intra_query_memo(std::shared_ptr<TzdbTableHandle>());
    }
    if (!is_read_only && duck_rows > 0ULL) {
        if (!storage.IsMainTable() || !storage.IsRoot()) {
            return record_intra_query_memo(std::shared_ptr<TzdbTableHandle>());
        }
        const vector<ColumnSegmentInfo> segs = storage.GetColumnSegmentInfo();
        for (size_t i = 0u; i < segs.size(); ++i) {
            if (segs[i].has_updates || !segs[i].persistent) {
                return record_intra_query_memo(std::shared_ptr<TzdbTableHandle>());
            }
        }
        if (ctx != nullptr) {
            const vector<PartitionStatistics> pstats = storage.GetPartitionStats(*ctx);
            uint64_t part_rows = 0ULL;
            for (size_t i = 0u; i < pstats.size(); ++i) {
                if (pstats[i].count_type != CountType::COUNT_EXACT) {
                    return record_intra_query_memo(std::shared_ptr<TzdbTableHandle>());
                }
                part_rows += static_cast<uint64_t>(pstats[i].count);
            }
            if (part_rows != duck_rows) {
                return record_intra_query_memo(std::shared_ptr<TzdbTableHandle>());
            }
        }
    }

    auto is_companion_fresh = [&](const std::shared_ptr<TzdbTableHandle> &h) -> bool {
        if (!h || !h->MatchesDuckSchema(dt.GetColumns())) {
            return false;
        }
        // Strictly preserve 0-row metadata stubs (duck_rows == 0).
        if (duck_rows == 0ULL) {
            return true;
        }
        // For populated DuckDB tables (duck_rows > 0), fail closed if row counts diverge or if
        // the DuckDB file was modified after the companion `.tzdb` (catches same-row-count
        // UPDATE + CHECKPOINT across process restarts).
        if (duck_rows != h->total_rows()) {
            return false;
        }
        if (!db_path.empty() && db_path != ":memory:") {
            uint64_t ddev = 0ULL, dino = 0ULL, dsz = 0ULL;
            int64_t dmsec = 0LL, dmnsec = 0LL;
            if (StatFileInfo(db_path, ddev, dino, dsz, dmsec, dmnsec)) {
                const bool db_newer =
                    (dmsec > h->mtime_sec()) ||
                    (dmsec == h->mtime_sec() && dmnsec > h->mtime_nsec());
                if (db_newer) {
                    return false;
                }
            }
        }
        return true;
    };

    if (!known_path.empty()) {
        std::shared_ptr<TzdbTableHandle> h;
        uint64_t dev = 0ULL, ino = 0ULL, sz = 0ULL;
        int64_t msec = 0LL, mnsec = 0LL;
        if (StatFileInfo(known_path, dev, ino, sz, msec, mnsec)) {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = handles_.find(known_path);
            if (it != handles_.end() && it->second.handle && it->second.dev == dev &&
                it->second.ino == ino && it->second.size == sz &&
                it->second.mtime_sec == msec && it->second.mtime_nsec == mnsec) {
                h = it->second.handle;
            }
        }
        if (!h) {
            std::string err;
            h = OpenOrGet(known_path, err);
        }
        if (is_companion_fresh(h)) {
            std::lock_guard<std::mutex> lk(mu_);
            table_hashes_[key] = h->table_hash();
            return record_intra_query_memo(h);
        }
        return record_intra_query_memo(std::shared_ptr<TzdbTableHandle>());
    }

    // Companion discovery (100% general; zero hardcoded table names).
    std::vector<std::string> candidates;
    if (!db_path.empty() && db_path != ":memory:") {
        std::string db_dir;
        std::string db_stem;
        SplitPathDirStem(db_path, db_dir, db_stem);
        const std::string t_low = ToLowerAscii(table_name);

        candidates.push_back(db_dir + "/" + db_stem + "." + table_name + ".tzdb");
        if (t_low != table_name) {
            candidates.push_back(db_dir + "/" + db_stem + "." + t_low + ".tzdb");
        }
        candidates.push_back(db_dir + "/" + table_name + ".tzdb");
        if (t_low != table_name) {
            candidates.push_back(db_dir + "/" + t_low + ".tzdb");
        }
        candidates.push_back(db_path + ".tzdb");
        candidates.push_back(db_dir + "/" + db_stem + ".tzdb");
    }

    bool saw_stale_candidate = false;
    for (size_t i = 0; i < candidates.size(); ++i) {
        uint64_t dev = 0ULL, ino = 0ULL, sz = 0ULL;
        int64_t msec = 0LL, mnsec = 0LL;
        if (!StatFileInfo(candidates[i], dev, ino, sz, msec, mnsec)) {
            continue;
        }
        std::string err;
        std::shared_ptr<TzdbTableHandle> h = OpenOrGet(candidates[i], err);
        if (h && h->MatchesDuckSchema(dt.GetColumns())) {
            if (!is_companion_fresh(h)) {
                saw_stale_candidate = true;
                continue;
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                discovered_table_paths_[key] = h->path();
                table_hashes_[key] = h->table_hash();
            }
            return record_intra_query_memo(h);
        }
    }

    if (!saw_stale_candidate) {
        std::lock_guard<std::mutex> lk(mu_);
        negative_table_cache_.insert(key);
    }
    return record_intra_query_memo(std::shared_ptr<TzdbTableHandle>());
}

// ============================================================================
// TzdbLocalRgBuffer & TzdbParallelWriter Implementation
// ============================================================================

struct TzdbLocalRgBuffer::Impl {
    std::vector<FlattenedColumn> cols;
    std::vector<uint32_t> varchar_col_indices;
    std::vector<uint8_t> fixed_dst_scratch;
    std::vector<uint8_t> varchar_dst_scratch;

    void Init(const std::vector<TzdbColSchema> &schemas, uint32_t rg_target_rows) {
        cols.resize(schemas.size());
        varchar_col_indices.clear();
        for (size_t c = 0; c < schemas.size(); ++c) {
            InitFlattenedColumn(cols[c], schemas[c], rg_target_rows);
            if (schemas[c].logical_type == TZDB_TYPE_VARCHAR) {
                varchar_col_indices.push_back(static_cast<uint32_t>(c));
            }
        }
    }

    void ResetKeepingCapacity() {
        const size_t kMaxRetainedColBytes = 48u * 1024u * 1024u;
        for (size_t c = 0; c < cols.size(); ++c) {
            ResetFlattenedColumnKeepingCapacity(cols[c]);
            if (cols[c].str_bytes.capacity() > kMaxRetainedColBytes) {
                cols[c].str_bytes.Release();
            }
            if (cols[c].fixed_bytes.capacity() > kMaxRetainedColBytes) {
                cols[c].fixed_bytes.Release();
            }
        }
        if (fixed_dst_scratch.capacity() > 32u * 1024u * 1024u) {
            std::vector<uint8_t>().swap(fixed_dst_scratch);
        }
        if (varchar_dst_scratch.capacity() > 32u * 1024u * 1024u) {
            std::vector<uint8_t>().swap(varchar_dst_scratch);
        }
    }

    size_t EstimateBytes() const {
        size_t total = 0u;
        for (size_t c = 0; c < cols.size(); ++c) {
            const FlattenedColumn &fc = cols[c];
            total += fc.fixed_bytes.size() + fc.str_bytes.size() +
                     fc.str_offsets.size() * sizeof(uint32_t) +
                     fc.valid_bits.size() * sizeof(uint64_t);
        }
        return total;
    }
};

TzdbLocalRgBuffer::TzdbLocalRgBuffer()
    : impl_(new Impl()), buffered_rows_(0u), rg_target_rows_(kDefaultRgRows) {}

TzdbLocalRgBuffer::~TzdbLocalRgBuffer() {}

void TzdbLocalRgBuffer::Init(const std::vector<TzdbColSchema> &schemas, uint32_t rg_target_rows) {
    rg_target_rows_ = (rg_target_rows > 0u) ? rg_target_rows : kDefaultRgRows;
    buffered_rows_ = 0u;
    impl_->Init(schemas, rg_target_rows_);
}

void TzdbLocalRgBuffer::AppendChunk(DataChunk &chunk) {
    const idx_t cnt = chunk.size();
    if (cnt == 0u) {
        return;
    }
    const size_t num_cols = impl_->cols.size();
    for (size_t c = 0; c < num_cols; ++c) {
        FlattenedColumn &col = impl_->cols[c];
        if (col.is_varchar) {
            AppendVarcharVectorToCol(col, chunk.data[c], cnt);
        } else {
            AppendFixedVectorToCol(col, chunk.data[c], cnt);
        }
    }
    buffered_rows_ += static_cast<uint32_t>(cnt);
}

bool TzdbLocalRgBuffer::ShouldFlush() const {
    if (buffered_rows_ >= rg_target_rows_) {
        return true;
    }
    for (size_t i = 0; i < impl_->varchar_col_indices.size(); ++i) {
        const uint32_t c = impl_->varchar_col_indices[i];
        if (impl_->cols[c].str_bytes.size() >= kMaxLocalVarcharRgBytes) {
            return true;
        }
    }
    return false;
}

void TzdbLocalRgBuffer::ResetKeepingCapacity() {
    impl_->ResetKeepingCapacity();
    buffered_rows_ = 0u;
}

struct TzdbParallelWriter::Impl {
    std::string file_path;
    std::string tmp_path;
    bool append;
    bool opened;
    bool committed;
    int fd;
    uint32_t outer_codec_pref;
    uint32_t rg_target_rows;
    uint64_t flush_threshold;
    std::vector<TzdbColSchema> col_schemas;
    std::vector<uint32_t> fixed_col_indices;
    std::vector<uint32_t> varchar_col_indices;
    const TqexTzdbCodecAPI *api;
    std::atomic<bool> gpu_encode_available;
    std::atomic<uint32_t> in_flight_encodes;
    CountingSemaphore gpu_sem;

    std::mutex mu;
    uint64_t base_row_offset;
    uint64_t old_file_size;
    uint32_t base_rg_idx;
    uint64_t next_row_start;
    uint32_t next_rg_idx;
    uint32_t next_stripe_idx;
    uint64_t file_cursor;
    uint64_t rows_written;
    uint32_t rgs_written;
    bool emit_agg_stats;
    ActiveStripeBuffer active_stripe;
    std::vector<TzdbStripeDesc> all_stripes;
    std::vector<TzdbChunkDesc> all_chunks;
    std::vector<TzdbRgAggStats> all_agg_stats;
    std::chrono::steady_clock::time_point t0;

    // Bounded async RG encode queue + recycled TzdbLocalRgBuffer::Impl free-list: decouples
    // DuckDB scanner threads from TZDB inner encoding + Zstd compression so Parquet scanning
    // overlaps ~100% with background RG encoding & stripe flushing.
    struct PendingRgEncode {
        std::unique_ptr<TzdbLocalRgBuffer::Impl> rg_impl;
        uint32_t rg_rows;
        size_t approx_bytes;

        PendingRgEncode() : rg_rows(0u), approx_bytes(0u) {}
    };
    std::mutex enc_mu;
    std::condition_variable enc_not_full_cv;
    std::condition_variable enc_done_cv;
    std::deque<PendingRgEncode> enc_queue;
    std::vector<std::unique_ptr<TzdbLocalRgBuffer::Impl>> free_rg_bufs;
    size_t enc_queued_bytes;
    size_t max_encode_workers;
    size_t max_queued_rgs;
    size_t max_queued_bytes;
    size_t active_pool_workers;
    bool enc_stop;
    bool enc_abort;
    bool enc_failed;
    std::string enc_err;

    // Bounded depth-1 background stripe flusher: moves stripe NVMe writes OUT of impl_->mu
    // so all encoding threads continue encoding stripe N+1 while stripe N flushes in parallel!
    std::mutex flush_mu;
    std::condition_variable flush_cv;
    uint32_t next_flush_stripe_idx;
    bool has_pending_stripe;
    bool flush_stop;
    bool flush_failed;
    std::string flush_err;
    ActiveStripeBuffer pending_stripe;
    std::thread flusher_thread;

    Impl()
        : append(false),
          opened(false),
          committed(false),
          fd(-1),
          outer_codec_pref(TQEX_TZDB_OUTER_PREF_AUTO),
          rg_target_rows(kDefaultRgRows),
          flush_threshold(0ULL),
          api(nullptr),
          gpu_encode_available(false),
          in_flight_encodes(0u),
          gpu_sem(GetMaxConcurrentGpuEncoders()),
          base_row_offset(0ULL),
          old_file_size(0ULL),
          base_rg_idx(0u),
          next_row_start(0ULL),
          next_rg_idx(0u),
          next_stripe_idx(0u),
          file_cursor(0ULL),
          rows_written(0ULL),
          rgs_written(0u),
          emit_agg_stats(false),
          enc_queued_bytes(0u),
          max_encode_workers(4u),
          max_queued_rgs(8u),
          max_queued_bytes(512ULL << 20),
          active_pool_workers(0u),
          enc_stop(false),
          enc_abort(false),
          enc_failed(false),
          next_flush_stripe_idx(0u),
          has_pending_stripe(false),
          flush_stop(false),
          flush_failed(false) {}

    bool CanEnqueueRgLocked() const {
        return enc_queue.size() < 2u ||
               (enc_queue.size() < max_queued_rgs && enc_queued_bytes < max_queued_bytes);
    }

    void ConfigureAsyncEncoders() {
        size_t workers = GetTzdbLoadThreads();
        if (g_scoped_write_threads_cap > 0u) {
            workers = std::min<size_t>(workers, g_scoped_write_threads_cap);
        }
        max_encode_workers = std::max<size_t>(1u, workers);
        // Tightly bound queued raw RGs so scanners recycle L3-warm buffers without triggering
        // multi-GiB glibc mmap / zero-fill page-fault / munmap storms while encoders never starve.
        max_queued_rgs =
            std::max<size_t>(2u, std::min<size_t>(4u, (max_encode_workers + 1u) / 2u));
        max_queued_bytes = 512ULL << 20;
    }

    bool EncodeAndCommitRg(std::unique_ptr<TzdbLocalRgBuffer::Impl> rg_impl, uint32_t rg_rows,
                           std::string &err) {
        const uint32_t num_cols = static_cast<uint32_t>(col_schemas.size());
        std::vector<FlattenedColumn> &cols = rg_impl->cols;
        for (uint32_t c = 0u; c < num_cols; ++c) {
            FinalizeFlattenedColumn(cols[c]);
        }

        std::vector<EncodedChunkItem> rg_encoded(num_cols);
        std::atomic<bool> rg_failed(false);
        std::mutex rg_err_mu;
        std::string rg_err;

        auto record_err = [&](const std::string &msg) {
            if (!rg_failed.exchange(true, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> lk(rg_err_mu);
                rg_err = msg;
            }
        };

        // 1. O(1) zero-GPU fast-path for all-NULL and all-valid constant columns.
        const bool emit_agg = emit_agg_stats;
        std::vector<uint32_t> gpu_fixed_cols;
        gpu_fixed_cols.reserve(fixed_col_indices.size());
        for (size_t k = 0; k < fixed_col_indices.size(); ++k) {
            const uint32_t c = fixed_col_indices[k];
            const FlattenedColumn &fc = cols[c];
            if (fc.all_null || (fc.all_constant && !fc.has_null)) {
                EmitConstantFixedChunk(fc, col_schemas[c], 0ULL, rg_rows, rg_encoded[c].bytes,
                                       rg_encoded[c].desc, emit_agg ? &rg_encoded[c].agg : nullptr);
            } else {
                gpu_fixed_cols.push_back(c);
            }
        }

        std::vector<uint32_t> gpu_varchar_cols;
        gpu_varchar_cols.reserve(varchar_col_indices.size());
        for (size_t k = 0; k < varchar_col_indices.size(); ++k) {
            const uint32_t c = varchar_col_indices[k];
            const FlattenedColumn &fc = cols[c];
            if (fc.all_null || (fc.all_constant && !fc.has_null)) {
                EmitConstantVarcharChunk(fc, 0ULL, rg_rows, rg_encoded[c].bytes, rg_encoded[c].desc,
                                         emit_agg ? &rg_encoded[c].agg : nullptr);
            } else {
                gpu_varchar_cols.push_back(c);
            }
        }

        if (gpu_varchar_cols.size() > 1u) {
            std::sort(gpu_varchar_cols.begin(), gpu_varchar_cols.end(),
                      [&](uint32_t a, uint32_t b) {
                          if (cols[a].str_bytes.size() != cols[b].str_bytes.size()) {
                              return cols[a].str_bytes.size() > cols[b].str_bytes.size();
                          }
                          return a < b;
                      });
        }

        auto encode_fixed_group = [&](std::vector<uint8_t> &fixed_dst) {
            if (gpu_fixed_cols.empty()) return;
            const uint32_t nf = static_cast<uint32_t>(gpu_fixed_cols.size());
            std::vector<TzdbFixedEncodeInput> inputs(nf);
            size_t est_cap = 0u;
            for (uint32_t k = 0u; k < nf; ++k) {
                const uint32_t c = gpu_fixed_cols[k];
                const TzdbColSchema &sc = col_schemas[c];
                const FlattenedColumn &fc = cols[c];
                TzdbFixedEncodeInput &in = inputs[k];
                std::memset(&in, 0, sizeof(in));
                in.data = fc.fixed_bytes.data();
                in.valid_bits = fc.has_null ? fc.valid_bits.data() : nullptr;
                in.row_start = 0ULL;
                in.row_count = rg_rows;
                in.elem_bytes = sc.type_width;
                in.logical_type = sc.logical_type;
                in.is_signed = IsTzdbFixedSigned(sc.logical_type) ? 1u : 0u;
                in.is_floating = IsTzdbFixedFloating(sc.logical_type) ? 1u : 0u;
                in.has_null = fc.has_null ? 1u : 0u;
                const size_t vbytes = fc.has_null ? tzdb_valid_bitmask_bytes(rg_rows) : 0u;
                est_cap += static_cast<size_t>(rg_rows) * sc.type_width + vbytes + 8192u;
            }

            if (gpu_encode_available.load(std::memory_order_relaxed)) {
                if (fixed_dst.size() < est_cap) {
                    fixed_dst.resize(est_cap);
                }
                std::vector<TzdbChunkDesc> descs(nf);
                size_t total_written = 0u;
                int32_t rc = api->encode_fixed_batch(
                    inputs.data(), nf, outer_codec_pref, TQEX_CODEC_FLAG_HOST_IO, nullptr,
                    fixed_dst.data(), fixed_dst.size(), descs.data(), &total_written);
                if (rc == TQEX_CODEC_ERR_OUTPUT_OVERFLOW && total_written > 0u) {
                    fixed_dst.resize(total_written);
                    rc = api->encode_fixed_batch(
                        inputs.data(), nf, outer_codec_pref, TQEX_CODEC_FLAG_HOST_IO, nullptr,
                        fixed_dst.data(), fixed_dst.size(), descs.data(), &total_written);
                }
                if (rc == TQEX_CODEC_OK) {
                    for (uint32_t k = 0u; k < nf; ++k) {
                        const uint32_t c = gpu_fixed_cols[k];
                        EncodedChunkItem &item = rg_encoded[c];
                        item.desc = descs[k];
                        const uint32_t cbytes = descs[k].compressed_bytes;
                        if (cbytes > 0u) {
                            const uint64_t off = descs[k].file_offset;
                            if (off + cbytes > fixed_dst.size()) {
                                record_err("GPU fixed encoder returned out-of-range chunk slice");
                                return;
                            }
                            item.bytes.assign(fixed_dst.data() + off,
                                              fixed_dst.data() + off + cbytes);
                        }
                    }
                    return;
                }
                if (rc == TQEX_CODEC_ERR_DEVICE) {
                    gpu_encode_available.store(false, std::memory_order_relaxed);
                } else {
                    record_err("tqex_gpu_tzdb_encode_fixed_batch_v1 failed with status " +
                               std::to_string(rc));
                    return;
                }
            }

            for (uint32_t k = 0u; k < nf; ++k) {
                const uint32_t c = gpu_fixed_cols[k];
                EncodeFixedRgCpuFallback(inputs[k], rg_encoded[c].bytes, rg_encoded[c].desc);
            }
        };

        auto encode_varchar_one = [&](uint32_t c, std::vector<uint8_t> &v_dst) {
            const FlattenedColumn &fc = cols[c];
            TzdbVarcharEncodeInput in;
            std::memset(&in, 0, sizeof(in));
            in.offsets = fc.str_offsets.data();
            in.bytes = fc.str_bytes.empty() ? nullptr : fc.str_bytes.data();
            in.valid_bits = fc.has_null ? fc.valid_bits.data() : nullptr;
            in.row_start = 0ULL;
            in.row_count = rg_rows;
            in.bytes_len = static_cast<uint32_t>(fc.str_bytes.size());
            in.has_null = fc.has_null ? 1u : 0u;

            if (gpu_encode_available.load(std::memory_order_relaxed)) {
                const size_t vbytes = fc.has_null ? tzdb_valid_bitmask_bytes(rg_rows) : 0u;
                const size_t est_cap = sizeof(TzdbInnerVarcharRawHeader) +
                                       (static_cast<size_t>(rg_rows) + 1u) * sizeof(uint32_t) +
                                       fc.str_bytes.size() + vbytes + 16384u;
                if (v_dst.size() < est_cap) {
                    v_dst.resize(est_cap);
                }
                TzdbChunkDesc desc;
                std::memset(&desc, 0, sizeof(desc));
                int32_t rc = api->encode_varchar_rg(&in, outer_codec_pref, TQEX_CODEC_FLAG_HOST_IO,
                                                    nullptr, v_dst.data(), v_dst.size(), &desc);
                if (rc == TQEX_CODEC_ERR_OUTPUT_OVERFLOW && desc.compressed_bytes > 0u) {
                    v_dst.resize(desc.compressed_bytes);
                    rc = api->encode_varchar_rg(&in, outer_codec_pref, TQEX_CODEC_FLAG_HOST_IO,
                                                nullptr, v_dst.data(), v_dst.size(), &desc);
                }
                if (rc == TQEX_CODEC_OK) {
                    rg_encoded[c].desc = desc;
                    if (desc.compressed_bytes > 0u) {
                        rg_encoded[c].bytes.assign(v_dst.data(),
                                                   v_dst.data() + desc.compressed_bytes);
                    } else {
                        rg_encoded[c].bytes.clear();
                    }
                    return;
                }
                if (rc == TQEX_CODEC_ERR_DEVICE) {
                    gpu_encode_available.store(false, std::memory_order_relaxed);
                } else {
                    record_err("tqex_gpu_tzdb_encode_varchar_rg_v1 failed with status " +
                               std::to_string(rc));
                    return;
                }
            }

            EncodeVarcharRgCpuFallback(in, rg_encoded[c].bytes, rg_encoded[c].desc);
        };

        // 2. Multi-core general CPU encoder (Zstd/LZ4 + ByteSplit/DictBS/VarcharSubstream)
        // runs across async encode workers with zero GPU semaphore bottleneck!
        const bool has_fixed = !gpu_fixed_cols.empty();
        const size_t nv = gpu_varchar_cols.size();
        const size_t total_tasks = (has_fixed ? 1u : 0u) + nv;

        if (total_tasks > 0u && UseFastCpuTzdbEncoder(outer_codec_pref)) {
            ScopedAtomicCounter in_flight(in_flight_encodes);
            const size_t total_col_tasks = gpu_fixed_cols.size() + gpu_varchar_cols.size();
            const bool parallel_cols =
                (in_flight.value_after_inc <= 2u && total_col_tasks >= 4u &&
                 max_encode_workers > 1u);

            auto encode_one_fixed = [&](uint32_t c, int preselected_ref) {
                TzdbRgAggStats *agg_ptr = emit_agg ? &rg_encoded[c].agg : nullptr;
                if (preselected_ref >= 0 &&
                    EncodeFixedRefDeltaWithTarget(cols, col_schemas, c,
                                                  static_cast<uint32_t>(preselected_ref), rg_rows,
                                                  outer_codec_pref, rg_encoded[c].bytes,
                                                  rg_encoded[c].desc, agg_ptr)) {
                    return;
                }
                const TzdbColSchema &sc = col_schemas[c];
                const FlattenedColumn &fc = cols[c];
                TzdbFixedEncodeInput in;
                std::memset(&in, 0, sizeof(in));
                in.data = fc.fixed_bytes.data();
                in.valid_bits = fc.has_null ? fc.valid_bits.data() : nullptr;
                in.row_start = 0ULL;
                in.row_count = rg_rows;
                in.elem_bytes = sc.type_width;
                in.logical_type = sc.logical_type;
                in.is_signed = IsTzdbFixedSigned(sc.logical_type) ? 1u : 0u;
                in.is_floating = IsTzdbFixedFloating(sc.logical_type) ? 1u : 0u;
                in.has_null = fc.has_null ? 1u : 0u;
                EncodeFixedRgFastCpu(in, outer_codec_pref, rg_encoded[c].bytes, rg_encoded[c].desc,
                                     agg_ptr);
            };

            auto encode_one_varchar = [&](uint32_t c, int preselected_ref) {
                TzdbRgAggStats *agg_ptr = emit_agg ? &rg_encoded[c].agg : nullptr;
                if (preselected_ref >= 0 &&
                    EncodeVarcharRefMaskWithTarget(cols, c, static_cast<uint32_t>(preselected_ref),
                                                   rg_rows, outer_codec_pref, rg_encoded[c].bytes,
                                                   rg_encoded[c].desc, agg_ptr)) {
                    return;
                }
                const FlattenedColumn &fc = cols[c];
                TzdbVarcharEncodeInput in;
                std::memset(&in, 0, sizeof(in));
                in.offsets = fc.str_offsets.data();
                in.bytes = fc.str_bytes.empty() ? nullptr : fc.str_bytes.data();
                in.valid_bits = fc.has_null ? fc.valid_bits.data() : nullptr;
                in.row_start = 0ULL;
                in.row_count = rg_rows;
                in.bytes_len = static_cast<uint32_t>(fc.str_bytes.size());
                in.has_null = fc.has_null ? 1u : 0u;
                EncodeVarcharRgFastCpu(in, outer_codec_pref, rg_encoded[c].bytes,
                                       rg_encoded[c].desc, agg_ptr);
            };

            std::vector<uint8_t> is_ref_col(num_cols, 0u);
            std::vector<uint32_t> sorted_vcols = gpu_varchar_cols;
            std::sort(sorted_vcols.begin(), sorted_vcols.end());

            if (!parallel_cols) {
                for (size_t k = 0u; k < gpu_fixed_cols.size(); ++k) {
                    const uint32_t c = gpu_fixed_cols[k];
                    TzdbRgAggStats *agg_ptr = emit_agg ? &rg_encoded[c].agg : nullptr;
                    if (TryEncodeFixedRefDeltaFastCpu(cols, col_schemas, c, rg_rows, is_ref_col,
                                                      outer_codec_pref, rg_encoded[c].bytes,
                                                      rg_encoded[c].desc, agg_ptr)) {
                        is_ref_col[c] = 1u;
                        continue;
                    }
                    encode_one_fixed(c, -1);
                }
                for (size_t vi = 0u; vi < sorted_vcols.size(); ++vi) {
                    const uint32_t c = sorted_vcols[vi];
                    TzdbRgAggStats *agg_ptr = emit_agg ? &rg_encoded[c].agg : nullptr;
                    if (TryEncodeVarcharRefMaskFastCpu(cols, col_schemas, c, rg_rows, is_ref_col,
                                                       outer_codec_pref, rg_encoded[c].bytes,
                                                       rg_encoded[c].desc, agg_ptr)) {
                        is_ref_col[c] = 1u;
                        continue;
                    }
                    encode_one_varchar(c, -1);
                }
            } else {
                std::vector<int> ref_target(num_cols, -1);
                for (size_t k = 0u; k < gpu_fixed_cols.size(); ++k) {
                    const uint32_t c = gpu_fixed_cols[k];
                    const int r = SelectFixedRefDeltaTarget(cols, col_schemas, c, rg_rows,
                                                            is_ref_col);
                    if (r >= 0) {
                        ref_target[c] = r;
                        is_ref_col[c] = 1u;
                    }
                }
                for (size_t vi = 0u; vi < sorted_vcols.size(); ++vi) {
                    const uint32_t c = sorted_vcols[vi];
                    const int r = SelectVarcharRefMaskTarget(cols, col_schemas, c, rg_rows,
                                                             is_ref_col);
                    if (r >= 0) {
                        ref_target[c] = r;
                        is_ref_col[c] = 1u;
                    }
                }

                struct ColEncodeTask {
                    uint32_t col_idx;
                    bool is_varchar;
                    size_t weight;
                };
                std::vector<ColEncodeTask> col_tasks;
                col_tasks.reserve(total_col_tasks);
                for (size_t vi = 0u; vi < gpu_varchar_cols.size(); ++vi) {
                    const uint32_t c = gpu_varchar_cols[vi];
                    ColEncodeTask t;
                    t.col_idx = c;
                    t.is_varchar = true;
                    t.weight = cols[c].str_bytes.size() + static_cast<size_t>(rg_rows) * 4u + 1u;
                    col_tasks.push_back(t);
                }
                for (size_t k = 0u; k < gpu_fixed_cols.size(); ++k) {
                    const uint32_t c = gpu_fixed_cols[k];
                    ColEncodeTask t;
                    t.col_idx = c;
                    t.is_varchar = false;
                    t.weight = static_cast<size_t>(rg_rows) * col_schemas[c].type_width;
                    col_tasks.push_back(t);
                }
                std::sort(col_tasks.begin(), col_tasks.end(),
                          [](const ColEncodeTask &a, const ColEncodeTask &b) {
                              if (a.weight != b.weight) return a.weight > b.weight;
                              return a.col_idx < b.col_idx;
                          });

                TzdbDecompPool().ParallelFor(
                    col_tasks.size(),
                    [&](size_t idx) {
                        const ColEncodeTask &t = col_tasks[idx];
                        if (t.is_varchar) {
                            encode_one_varchar(t.col_idx, ref_target[t.col_idx]);
                        } else {
                            encode_one_fixed(t.col_idx, ref_target[t.col_idx]);
                        }
                    },
                    max_encode_workers);
            }
        } else if (total_tasks > 0u) {
            ScopedAtomicCounter in_flight(in_flight_encodes);
            if (gpu_encode_available.load(std::memory_order_relaxed)) {
                SemaphorePermitGuard base_permit(gpu_sem, 1u);
                const size_t want_extra =
                    (in_flight.value_after_inc <= 2u && total_tasks > 1u)
                        ? std::min<size_t>(kMaxIntraRgHelperPermits, total_tasks - 1u)
                        : 0u;
                ExtraPermitsGuard extra_permits(gpu_sem, want_extra);

                if (extra_permits.count == 0u) {
                    if (has_fixed) {
                        encode_fixed_group(rg_impl->fixed_dst_scratch);
                    }
                    for (size_t vi = 0; vi < nv && !rg_failed.load(std::memory_order_acquire);
                         ++vi) {
                        encode_varchar_one(gpu_varchar_cols[vi], rg_impl->varchar_dst_scratch);
                    }
                } else {
                    std::atomic<size_t> next_task(0u);
                    auto run_tasks = [&](std::vector<uint8_t> &v_scratch) {
                        for (;;) {
                            if (rg_failed.load(std::memory_order_acquire)) return;
                            const size_t t = next_task.fetch_add(1u, std::memory_order_relaxed);
                            if (t >= total_tasks) return;
                            if (has_fixed && t == 0u) {
                                encode_fixed_group(rg_impl->fixed_dst_scratch);
                            } else {
                                const size_t vi = has_fixed ? (t - 1u) : t;
                                encode_varchar_one(gpu_varchar_cols[vi], v_scratch);
                            }
                        }
                    };
                    std::vector<std::thread> helpers;
                    helpers.reserve(extra_permits.count);
                    for (size_t h = 0; h < extra_permits.count; ++h) {
                        helpers.push_back(std::thread([&]() {
                            std::vector<uint8_t> helper_v_scratch;
                            run_tasks(helper_v_scratch);
                        }));
                    }
                    run_tasks(rg_impl->varchar_dst_scratch);
                    for (size_t h = 0; h < helpers.size(); ++h) {
                        if (helpers[h].joinable()) helpers[h].join();
                    }
                }
            } else {
                if (has_fixed) {
                    encode_fixed_group(rg_impl->fixed_dst_scratch);
                }
                for (size_t vi = 0; vi < nv && !rg_failed.load(std::memory_order_acquire); ++vi) {
                    encode_varchar_one(gpu_varchar_cols[vi], rg_impl->varchar_dst_scratch);
                }
            }
        }

        // Recycle the RG buffer back to the bounded free-list immediately so DuckDB scanner
        // threads reuse its vectors without page-faulting fresh heap allocations.
        rg_impl->ResetKeepingCapacity();
        {
            std::lock_guard<std::mutex> lk(enc_mu);
            if (!enc_stop && !enc_abort && free_rg_bufs.size() < max_queued_rgs + 8u) {
                free_rg_bufs.push_back(std::move(rg_impl));
            }
        }
        rg_impl.reset();

        if (rg_failed.load(std::memory_order_acquire)) {
            err = rg_err;
            return false;
        }

        // 3. Assign monotonic row_start & rg_idx under mutex and append into active_stripe.
        //    When threshold is reached, swap active_stripe out under lock and hand to async
        //    flusher OUTSIDE mu so all other encode workers keep encoding at 100% CPU!
        ActiveStripeBuffer stripe_to_flush;
        bool trigger_flush = false;
        {
            std::lock_guard<std::mutex> lk(mu);
            const uint64_t rg_row_start = next_row_start;
            next_row_start += rg_rows;
            const uint32_t rg_idx = next_rg_idx++;

            if (active_stripe.num_rgs == 0u) {
                active_stripe.Reset(next_stripe_idx, rg_row_start, rg_idx, num_cols);
            }
            uint64_t rg_comp_bytes = 0ULL;
            for (uint32_t c = 0u; c < num_cols; ++c) {
                rg_encoded[c].desc.row_start = rg_row_start;
                rg_encoded[c].desc.rg_idx = rg_idx;
                rg_comp_bytes += rg_encoded[c].bytes.size();
                active_stripe.col_chunks[c].push_back(std::move(rg_encoded[c]));
            }
            active_stripe.row_count += rg_rows;
            active_stripe.num_rgs += 1u;
            active_stripe.total_compressed_bytes += rg_comp_bytes;
            rows_written += rg_rows;
            rgs_written += 1u;

            if (active_stripe.total_compressed_bytes >= flush_threshold) {
                stripe_to_flush = std::move(active_stripe);
                ++next_stripe_idx;
                active_stripe.Reset(next_stripe_idx, next_row_start, next_rg_idx, num_cols);
                trigger_flush = true;
            }
        }
        if (trigger_flush) {
            if (!EnqueueStripeFlush(std::move(stripe_to_flush), err)) {
                return false;
            }
        }
        return true;
    }

    void DrainAvailableRgs() {
        for (;;) {
            PendingRgEncode job;
            {
                std::lock_guard<std::mutex> lk(enc_mu);
                if (enc_abort || enc_failed || enc_queue.empty()) {
                    --active_pool_workers;
                    if (active_pool_workers == 0u) {
                        enc_done_cv.notify_all();
                    }
                    return;
                }
                job = std::move(enc_queue.front());
                enc_queue.pop_front();
                if (enc_queued_bytes >= job.approx_bytes) {
                    enc_queued_bytes -= job.approx_bytes;
                } else {
                    enc_queued_bytes = 0u;
                }
            }
            enc_not_full_cv.notify_one();

            std::string lerr;
            if (!EncodeAndCommitRg(std::move(job.rg_impl), job.rg_rows, lerr)) {
                {
                    std::lock_guard<std::mutex> lk(enc_mu);
                    if (!enc_failed) {
                        enc_failed = true;
                        enc_err = lerr;
                    }
                    --active_pool_workers;
                    if (active_pool_workers == 0u) {
                        enc_done_cv.notify_all();
                    }
                }
                enc_not_full_cv.notify_all();
                return;
            }
        }
    }

    bool StopAndDrainEncoders(std::string &err, bool abort) {
        {
            std::unique_lock<std::mutex> lk(enc_mu);
            enc_stop = true;
            if (abort) {
                enc_abort = true;
            }
            enc_not_full_cv.notify_all();
            enc_done_cv.wait(lk, [this]() { return active_pool_workers == 0u; });
            enc_queue.clear();
            enc_queued_bytes = 0u;
            free_rg_bufs.clear();
            if (enc_failed) {
                err = enc_err;
                return false;
            }
        }
        return true;
    }

    void StartFlusher() {
        next_flush_stripe_idx = next_stripe_idx;
        flusher_thread = std::thread([this]() {
            for (;;) {
                ActiveStripeBuffer work;
                {
                    std::unique_lock<std::mutex> lk(flush_mu);
                    flush_cv.wait(lk, [this]() { return has_pending_stripe || flush_stop; });
                    if (!has_pending_stripe && flush_stop) {
                        return;
                    }
                    work = std::move(pending_stripe);
                    has_pending_stripe = false;
                    flush_cv.notify_all();
                }
                if (work.num_rgs > 0u) {
                    std::string lerr;
                    const bool ok = FlushStripeToFile(fd, work, file_cursor, all_stripes,
                                                      all_chunks, all_agg_stats, emit_agg_stats,
                                                      lerr);
                    if (!ok) {
                        std::lock_guard<std::mutex> lk(flush_mu);
                        if (!flush_failed) {
                            flush_failed = true;
                            flush_err = lerr;
                        }
                        flush_cv.notify_all();
                    }
                }
            }
        });
    }

    bool EnqueueStripeFlush(ActiveStripeBuffer &&stripe_to_flush, std::string &err) {
        std::unique_lock<std::mutex> lk(flush_mu);
        const uint32_t want_idx = stripe_to_flush.stripe_idx;
        flush_cv.wait(lk, [this, want_idx]() {
            return flush_failed || (!has_pending_stripe && want_idx == next_flush_stripe_idx);
        });
        if (flush_failed) {
            err = flush_err;
            return false;
        }
        pending_stripe = std::move(stripe_to_flush);
        has_pending_stripe = true;
        ++next_flush_stripe_idx;
        flush_cv.notify_all();
        return true;
    }

    bool StopAndDrainFlusher(std::string &err) {
        if (flusher_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(flush_mu);
                flush_stop = true;
            }
            flush_cv.notify_all();
            flusher_thread.join();
        }
        if (flush_failed) {
            err = flush_err;
            return false;
        }
        return true;
    }

    ~Impl() {
        std::string ignore_err;
        (void)StopAndDrainEncoders(ignore_err, /*abort=*/true);
        (void)StopAndDrainFlusher(ignore_err);
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
        if (!append && !committed && !tmp_path.empty()) {
            (void)::unlink(tmp_path.c_str());
        }
#endif
    }
};

TzdbParallelWriter::TzdbParallelWriter() : impl_(new Impl()) {}

TzdbParallelWriter::~TzdbParallelWriter() {}

const std::vector<TzdbColSchema> &TzdbParallelWriter::col_schemas() const {
    return impl_->col_schemas;
}

uint32_t TzdbParallelWriter::rg_target_rows() const {
    return impl_->rg_target_rows;
}

bool TzdbParallelWriter::Open(const TzdbParallelWriteOptions &opts, std::string &err) {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    if (opts.file_path.empty()) {
        err = "tzdb output file path must not be empty";
        return false;
    }
    if (opts.col_names.size() != opts.col_types.size() || opts.col_names.empty()) {
        err = "tzdb output schema must have at least one column";
        return false;
    }
    if (opts.rg_target_rows == 0u) {
        err = "tzdb rg_target_rows must be positive";
        return false;
    }

    impl_->file_path = opts.file_path;
    impl_->append = opts.append;
    impl_->outer_codec_pref = opts.outer_codec_pref;
    impl_->rg_target_rows = opts.rg_target_rows;
    impl_->flush_threshold = GetStripeFlushThresholdBytes();
    impl_->api = NativeAggregateBackend::TzdbCodecAPI();
    impl_->gpu_encode_available.store(impl_->api != nullptr && impl_->api->HasGpuEncode(),
                                      std::memory_order_relaxed);

    const size_t num_cols = opts.col_names.size();
    std::vector<TzdbColSchema> input_schemas(num_cols);
    for (size_t c = 0; c < num_cols; ++c) {
        if (!LogicalTypeToTzdbSchema(opts.col_names[c], opts.col_types[c], input_schemas[c], err)) {
            return false;
        }
    }

    if (opts.append) {
        std::shared_ptr<TzdbTableHandle> existing = TzdbTableHandle::Open(opts.file_path, err);
        if (!existing) {
            return false;
        }
        if (existing->num_cols() != num_cols) {
            std::ostringstream oss;
            oss << "tzdb append column count mismatch: input has " << num_cols
                << " columns, existing file has " << existing->num_cols();
            err = oss.str();
            return false;
        }
        for (size_t c = 0; c < num_cols; ++c) {
            const TzdbColSchema &es = existing->col_schema(static_cast<uint32_t>(c));
            const TzdbColSchema &is = input_schemas[c];
            if (es.logical_type != is.logical_type || es.type_width != is.type_width ||
                es.type_precision != is.type_precision || es.type_scale != is.type_scale) {
                std::ostringstream oss;
                oss << "tzdb append schema mismatch at column " << c << " ('" << es.name
                    << "'): expected " << TzdbSchemaLogicalTypeString(es) << ", got "
                    << TzdbSchemaLogicalTypeString(is);
                err = oss.str();
                return false;
            }
        }

        impl_->col_schemas = existing->col_schemas();
        impl_->all_stripes = existing->stripes();
        impl_->base_row_offset = existing->total_rows();
        impl_->old_file_size = existing->file_size();
        impl_->base_rg_idx = existing->rg_count();
        impl_->next_row_start = impl_->base_row_offset;
        impl_->next_rg_idx = impl_->base_rg_idx;
        impl_->next_stripe_idx = static_cast<uint32_t>(impl_->all_stripes.size());
        uint64_t data_end = TZDB_SUPERBLOCK_BYTES;
        for (size_t s = 0u; s < impl_->all_stripes.size(); ++s) {
            const uint64_t send =
                impl_->all_stripes[s].stripe_file_offset + impl_->all_stripes[s].stripe_bytes;
            if (send > data_end) {
                data_end = send;
            }
        }
        impl_->file_cursor = tzdb_align_up_u64(data_end, TZDB_BLOCK_ALIGN);

        impl_->all_chunks.clear();
        impl_->all_agg_stats.clear();
        impl_->emit_agg_stats = existing->has_agg_stats();
        impl_->all_chunks.reserve(num_cols * impl_->base_rg_idx);
        if (impl_->emit_agg_stats) {
            impl_->all_agg_stats.reserve(num_cols * impl_->base_rg_idx);
        }
        if (impl_->base_rg_idx > 0u) {
            auto preload_existing_col = [&](size_t c, std::string &lerr) -> bool {
                const uint32_t ci = static_cast<uint32_t>(c);
                if (!existing->EnsureColumnChunksLoaded(ci, lerr)) {
                    return false;
                }
                if (impl_->emit_agg_stats && !existing->EnsureColumnAggStatsLoaded(ci, lerr)) {
                    return false;
                }
                return true;
            };
            if (num_cols >= 8u && impl_->base_rg_idx >= 16u) {
                std::atomic<bool> load_failed(false);
                std::mutex load_err_mu;
                std::string load_first_err;
                TzdbDecompPool().ParallelFor(num_cols, [&](size_t c) {
                    if (load_failed.load(std::memory_order_acquire)) return;
                    std::string lerr;
                    if (!preload_existing_col(c, lerr)) {
                        if (!load_failed.exchange(true, std::memory_order_acq_rel)) {
                            std::lock_guard<std::mutex> lk(load_err_mu);
                            load_first_err = lerr;
                        }
                    }
                });
                if (load_failed.load(std::memory_order_acquire)) {
                    err = load_first_err;
                    return false;
                }
            } else {
                for (size_t c = 0u; c < num_cols; ++c) {
                    if (!preload_existing_col(c, err)) {
                        return false;
                    }
                }
            }
        }
        uint32_t rg_base = 0u;
        for (size_t s = 0; s < impl_->all_stripes.size(); ++s) {
            const uint32_t nr = impl_->all_stripes[s].num_rgs_in_stripe;
            for (uint32_t c = 0u; c < static_cast<uint32_t>(num_cols); ++c) {
                for (uint32_t r = 0u; r < nr; ++r) {
                    impl_->all_chunks.push_back(existing->chunk(c, rg_base + r));
                    if (impl_->emit_agg_stats) {
                        impl_->all_agg_stats.push_back(existing->agg_stats(c, rg_base + r));
                    }
                }
            }
            rg_base += nr;
        }
        existing.reset();

        int oflags = O_RDWR;
#ifdef O_CLOEXEC
        oflags |= O_CLOEXEC;
#endif
        impl_->fd = ::open(opts.file_path.c_str(), oflags);
        if (impl_->fd < 0) {
            err = "failed to open tzdb for append '" + opts.file_path + "': " +
                  std::strerror(errno);
            return false;
        }
    } else {
        impl_->col_schemas = input_schemas;
        impl_->emit_agg_stats = opts.emit_agg_stats;
        static std::atomic<uint64_t> s_tmp_seq(0ULL);
        const uint64_t seq = s_tmp_seq.fetch_add(1ULL, std::memory_order_relaxed);
        impl_->tmp_path = opts.file_path + ".tmp." +
                          std::to_string(static_cast<long long>(::getpid())) + "." +
                          std::to_string(seq);

        int oflags = O_CREAT | O_TRUNC | O_RDWR;
#ifdef O_CLOEXEC
        oflags |= O_CLOEXEC;
#endif
        impl_->fd = ::open(impl_->tmp_path.c_str(), oflags, 0644);
        if (impl_->fd < 0) {
            err = "failed to create temporary tzdb file '" + impl_->tmp_path + "': " +
                  std::strerror(errno);
            return false;
        }
        std::vector<uint8_t> zero_sb(TZDB_SUPERBLOCK_BYTES, 0u);
        if (!PwriteAll(impl_->fd, zero_sb.data(), zero_sb.size(), 0ULL, err)) {
            ::close(impl_->fd);
            impl_->fd = -1;
            (void)::unlink(impl_->tmp_path.c_str());
            return false;
        }
        impl_->base_row_offset = 0ULL;
        impl_->old_file_size = 0ULL;
        impl_->base_rg_idx = 0u;
        impl_->next_row_start = 0ULL;
        impl_->next_rg_idx = 0u;
        impl_->next_stripe_idx = 0u;
        impl_->file_cursor = TZDB_SUPERBLOCK_BYTES;
    }

    impl_->fixed_col_indices.clear();
    impl_->varchar_col_indices.clear();
    for (uint32_t c = 0u; c < static_cast<uint32_t>(num_cols); ++c) {
        if (impl_->col_schemas[c].logical_type == TZDB_TYPE_VARCHAR) {
            impl_->varchar_col_indices.push_back(c);
        } else {
            impl_->fixed_col_indices.push_back(c);
        }
    }
    impl_->active_stripe.Reset(impl_->next_stripe_idx, impl_->next_row_start, impl_->next_rg_idx,
                               static_cast<uint32_t>(num_cols));
    impl_->rows_written = 0ULL;
    impl_->rgs_written = 0u;
    impl_->t0 = std::chrono::steady_clock::now();
    impl_->ConfigureAsyncEncoders();
    impl_->StartFlusher();
    impl_->opened = true;
    impl_->committed = false;
    return true;
#else
    (void)opts;
    err = "TzdbParallelWriter unsupported on non-POSIX platform";
    return false;
#endif
}

bool TzdbParallelWriter::FlushLocalRg(TzdbLocalRgBuffer &local, std::string &err) {
    const uint32_t rg_rows = local.buffered_rows_;
    if (rg_rows == 0u) {
        return true;
    }
    if (!impl_->opened) {
        err = "TzdbParallelWriter::FlushLocalRg called before Open";
        return false;
    }

    const size_t approx_bytes = local.impl_->EstimateBytes();
    std::unique_ptr<TzdbLocalRgBuffer::Impl> filled;
    std::unique_ptr<TzdbLocalRgBuffer::Impl> recycled;
    bool submit_worker = false;
    bool run_inline = false;
    uint32_t inline_rg_rows = rg_rows;
    {
        std::unique_lock<std::mutex> lk(impl_->enc_mu);
        impl_->enc_not_full_cv.wait(lk, [this]() {
            return impl_->enc_failed || impl_->enc_abort || impl_->CanEnqueueRgLocked();
        });
        if (impl_->enc_failed) {
            err = impl_->enc_err;
            lk.unlock();
            local.ResetKeepingCapacity();
            return false;
        }
        if (impl_->enc_abort) {
            err = "TzdbParallelWriter aborted";
            lk.unlock();
            local.ResetKeepingCapacity();
            return false;
        }

        filled = std::move(local.impl_);
        local.buffered_rows_ = 0u;
        if (!impl_->free_rg_bufs.empty()) {
            recycled = std::move(impl_->free_rg_bufs.back());
            impl_->free_rg_bufs.pop_back();
        }

        Impl::PendingRgEncode job;
        job.rg_impl = std::move(filled);
        job.rg_rows = rg_rows;
        job.approx_bytes = approx_bytes;
        impl_->enc_queue.push_back(std::move(job));
        impl_->enc_queued_bytes += approx_bytes;

        if (impl_->active_pool_workers < impl_->max_encode_workers) {
            ++impl_->active_pool_workers;
            submit_worker = true;
        }
    }

    if (submit_worker) {
        Impl *impl_raw = impl_.get();
        if (!TzdbEncodePool().Submit([impl_raw]() { impl_raw->DrainAvailableRgs(); })) {
            std::lock_guard<std::mutex> lk(impl_->enc_mu);
            --impl_->active_pool_workers;
            if (impl_->active_pool_workers == 0u) {
                if (!impl_->enc_queue.empty()) {
                    Impl::PendingRgEncode inline_job = std::move(impl_->enc_queue.back());
                    impl_->enc_queue.pop_back();
                    if (impl_->enc_queued_bytes >= inline_job.approx_bytes) {
                        impl_->enc_queued_bytes -= inline_job.approx_bytes;
                    } else {
                        impl_->enc_queued_bytes = 0u;
                    }
                    filled = std::move(inline_job.rg_impl);
                    inline_rg_rows = inline_job.rg_rows;
                    run_inline = true;
                }
                impl_->enc_done_cv.notify_all();
            }
        }
    }

    if (run_inline) {
        if (!recycled) {
            recycled.reset(new TzdbLocalRgBuffer::Impl());
            recycled->Init(impl_->col_schemas, local.rg_target_rows_);
        }
        local.impl_ = std::move(recycled);
        return impl_->EncodeAndCommitRg(std::move(filled), inline_rg_rows, err);
    }

    if (!recycled) {
        recycled.reset(new TzdbLocalRgBuffer::Impl());
        recycled->Init(impl_->col_schemas, local.rg_target_rows_);
    }
    local.impl_ = std::move(recycled);
    return true;
}

bool TzdbParallelWriter::Finalize(TzdbWriteStats &out_stats, uint64_t *out_footer_bytes,
                                  std::string &err) {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        if (!impl_->opened) {
            err = "TzdbParallelWriter::Finalize called before Open";
            return false;
        }
        if (impl_->committed) {
            return true;
        }
    }

    // Drain all async RG encode workers OUTSIDE impl_->mu before stopping the stripe flusher.
    if (!impl_->StopAndDrainEncoders(err, /*abort=*/false)) {
        return false;
    }

    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->committed) {
        return true;
    }

    if (!impl_->StopAndDrainFlusher(err)) {
        return false;
    }

    if (impl_->append && impl_->rows_written == 0ULL) {
        if (impl_->fd >= 0) {
            ::close(impl_->fd);
            impl_->fd = -1;
        }
        impl_->committed = true;
        const double elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - impl_->t0).count();
        out_stats.rows_written = 0ULL;
        out_stats.total_rows = impl_->base_row_offset;
        out_stats.file_bytes = impl_->old_file_size;
        out_stats.num_stripes = static_cast<uint32_t>(impl_->all_stripes.size());
        out_stats.num_rgs = impl_->base_rg_idx;
        out_stats.elapsed_sec = elapsed;
        if (out_footer_bytes) {
            *out_footer_bytes = 0ULL;
        }
        return true;
    }

    if (impl_->active_stripe.num_rgs > 0u) {
        if (!FlushStripeToFile(impl_->fd, impl_->active_stripe, impl_->file_cursor,
                               impl_->all_stripes, impl_->all_chunks, impl_->all_agg_stats,
                               impl_->emit_agg_stats, err)) {
            return false;
        }
        ++impl_->next_stripe_idx;
    }

    const uint64_t final_total_rows = impl_->base_row_offset + impl_->rows_written;
    const uint64_t meta_start_offset = tzdb_align_up_u64(impl_->file_cursor, TZDB_BLOCK_ALIGN);
    if (meta_start_offset > impl_->file_cursor) {
        std::vector<uint8_t> pad(static_cast<size_t>(meta_start_offset - impl_->file_cursor), 0u);
        if (!PwriteAll(impl_->fd, pad.data(), pad.size(), impl_->file_cursor, err)) {
            return false;
        }
    }

    uint64_t footer_offset = meta_start_offset;
    uint8_t footer_codec = static_cast<uint8_t>(TQEX_CODEC_NONE);
    uint64_t footer_comp_bytes = 0ULL;
    uint64_t footer_uncomp_bytes = 0ULL;
    if (!SerializeAndWriteFooter(impl_->fd, meta_start_offset, impl_->col_schemas,
                                 impl_->all_stripes, impl_->all_chunks, impl_->all_agg_stats,
                                 final_total_rows, impl_->outer_codec_pref, footer_offset,
                                 footer_codec, footer_comp_bytes, footer_uncomp_bytes, err)) {
        return false;
    }

    const uint64_t final_bytes = footer_offset + footer_comp_bytes;
    TzdbSuperblock sb;
    PopulateSuperblock(sb, static_cast<uint32_t>(impl_->col_schemas.size()),
                       static_cast<uint32_t>(impl_->all_stripes.size()), final_total_rows,
                       footer_offset, footer_comp_bytes, footer_uncomp_bytes, footer_codec,
                       static_cast<uint32_t>(impl_->all_chunks.size()));

    if (impl_->append) {
        if (::ftruncate(impl_->fd, static_cast<off_t>(final_bytes)) != 0) {
            err = FormatErrno("ftruncate", errno);
            return false;
        }
        // Barrier 1: persist all new stripe chunks + new footer before committing superblock at 0.
        if (::fsync(impl_->fd) != 0) {
            err = FormatErrno("fsync (append data)", errno);
            return false;
        }
        if (!PwriteAll(impl_->fd, &sb, sizeof(sb), 0ULL, err)) {
            return false;
        }
        // Barrier 2: persist updated 4 KiB superblock.
        if (::fsync(impl_->fd) != 0) {
            err = FormatErrno("fsync (append superblock)", errno);
            return false;
        }
        ::close(impl_->fd);
        impl_->fd = -1;
    } else {
        if (!PwriteAll(impl_->fd, &sb, sizeof(sb), 0ULL, err)) {
            return false;
        }
        if (::fsync(impl_->fd) != 0) {
            err = FormatErrno("fsync", errno);
            return false;
        }
        ::close(impl_->fd);
        impl_->fd = -1;
        if (::rename(impl_->tmp_path.c_str(), impl_->file_path.c_str()) != 0) {
            err = FormatErrno("rename", errno);
            (void)::unlink(impl_->tmp_path.c_str());
            return false;
        }
        FsyncParentDirBestEffort(impl_->file_path);
    }

    impl_->committed = true;
    TzdbRegistry::Instance().Invalidate(impl_->file_path);

    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - impl_->t0).count();
    out_stats.rows_written = impl_->rows_written;
    out_stats.total_rows = final_total_rows;
    out_stats.file_bytes = final_bytes;
    out_stats.num_stripes = static_cast<uint32_t>(impl_->all_stripes.size());
    out_stats.num_rgs = impl_->base_rg_idx + impl_->rgs_written;
    out_stats.elapsed_sec = elapsed;
    if (out_footer_bytes) {
        *out_footer_bytes = footer_comp_bytes;
    }
    return true;
#else
    (void)out_stats;
    (void)out_footer_bytes;
    err = "TzdbParallelWriter::Finalize unsupported on non-POSIX platform";
    return false;
#endif
}

// ============================================================================
// WriteQueryToTzdb & AppendQueryToTzdb (Routed Through Parallel COPY TENZZA)
// ============================================================================

bool WriteQueryToTzdb(ClientContext &ctx, const std::string &tzdb_path,
                      const std::string &table_name, const std::string &source_sql,
                      uint32_t outer_codec_pref, uint64_t &out_rows, uint64_t &out_bytes,
                      std::string &err, TzdbWriteStats *out_stats) {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    out_rows = 0ULL;
    out_bytes = 0ULL;
    if (tzdb_path.empty()) {
        err = "tzdb_path must not be empty";
        return false;
    }
    const std::string clean_sql = StripTrailingSemicolons(source_sql);
    if (clean_sql.empty()) {
        err = "source_sql must not be empty";
        return false;
    }
    if (!ctx.db) {
        err = "missing DatabaseInstance in ClientContext";
        return false;
    }

    const std::string expanded_path = FileSystem::GetFileSystem(ctx).ExpandPath(tzdb_path);
    ScopedPreserveInsertionOrderGuard preserve_guard(*ctx.db);

    Connection conn(*ctx.db);
    (void)conn.Query("SET tqex_execution_mode='duckdb'");
    const bool explicit_load_env = HasExplicitTzdbLoadThreadsEnv();
    const size_t desired_threads = GetTzdbLoadThreads();
    const idx_t current_threads = DBConfig::GetConfig(*ctx.db).options.maximum_threads;
    size_t effective_threads = desired_threads;
    // Only scale threads upward when explicitly requested or unset; shrinking TaskScheduler
    // threads while running inside a DuckDB table function worker can self-join, and respecting
    // caller-configured threads avoids oversubscribing bounded CPU quotas.
    if (current_threads == DConstants::INVALID_INDEX || current_threads == 0) {
        (void)conn.Query("SET threads=" + std::to_string(desired_threads));
    } else if (explicit_load_env && desired_threads > static_cast<size_t>(current_threads)) {
        (void)conn.Query("SET threads=" + std::to_string(desired_threads));
    } else {
        effective_threads = std::min<size_t>(desired_threads, static_cast<size_t>(current_threads));
    }
    (void)conn.Query("SET preserve_insertion_order=false");

    std::ostringstream oss;
    oss << "COPY (\n" << clean_sql << "\n) TO '" << EscapeSqlSingleQuoted(expanded_path)
        << "' (FORMAT TENZZA, CODEC '" << TzdbOuterCodecPrefName(outer_codec_pref)
        << "', APPEND false";
    if (!table_name.empty()) {
        oss << ", TABLE_NAME '" << EscapeSqlSingleQuoted(table_name) << "'";
    }
    oss << ")";

    ScopedWriteThreadsCap write_threads_cap(effective_threads);
    unique_ptr<MaterializedQueryResult> res = conn.Query(oss.str());
    if (!res || res->HasError()) {
        err = std::string("tzdb parallel copy write failed: ") +
              (res ? res->GetError() : std::string("null result"));
        return false;
    }

    std::shared_ptr<TzdbTableHandle> handle =
        TzdbRegistry::Instance().OpenOrGet(expanded_path, err);
    if (!handle) {
        err = "tzdb write succeeded but failed to open output '" + expanded_path + "': " + err;
        return false;
    }

    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    out_rows = handle->total_rows();
    out_bytes = handle->file_size();
    if (out_stats) {
        out_stats->rows_written = handle->total_rows();
        out_stats->total_rows = handle->total_rows();
        out_stats->file_bytes = handle->file_size();
        out_stats->num_stripes = handle->num_stripes();
        out_stats->num_rgs = handle->rg_count();
        out_stats->elapsed_sec = elapsed;
    }
    return true;
#else
    (void)ctx;
    (void)tzdb_path;
    (void)table_name;
    (void)source_sql;
    (void)outer_codec_pref;
    (void)out_rows;
    (void)out_bytes;
    (void)out_stats;
    err = "WriteQueryToTzdb unsupported on non-POSIX platform";
    return false;
#endif
}

bool AppendQueryToTzdb(ClientContext &ctx, const std::string &tzdb_path,
                       const std::string &source_sql, uint32_t outer_codec_pref,
                       uint64_t &out_rows_appended, uint64_t &out_total_bytes, std::string &err,
                       TzdbWriteStats *out_stats) {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    out_rows_appended = 0ULL;
    out_total_bytes = 0ULL;
    if (tzdb_path.empty()) {
        err = "tzdb_path must not be empty";
        return false;
    }
    const std::string clean_sql = StripTrailingSemicolons(source_sql);
    if (clean_sql.empty()) {
        err = "source_sql must not be empty";
        return false;
    }
    if (!ctx.db) {
        err = "missing DatabaseInstance in ClientContext";
        return false;
    }

    const std::string expanded_path = FileSystem::GetFileSystem(ctx).ExpandPath(tzdb_path);
    std::shared_ptr<TzdbTableHandle> existing = TzdbTableHandle::Open(expanded_path, err);
    if (!existing) {
        return false;
    }
    const uint64_t old_rows = existing->total_rows();
    existing.reset();

    ScopedPreserveInsertionOrderGuard preserve_guard(*ctx.db);

    Connection conn(*ctx.db);
    (void)conn.Query("SET tqex_execution_mode='duckdb'");
    const bool explicit_load_env = HasExplicitTzdbLoadThreadsEnv();
    const size_t desired_threads = GetTzdbLoadThreads();
    const idx_t current_threads = DBConfig::GetConfig(*ctx.db).options.maximum_threads;
    size_t effective_threads = desired_threads;
    if (current_threads == DConstants::INVALID_INDEX || current_threads == 0) {
        (void)conn.Query("SET threads=" + std::to_string(desired_threads));
    } else if (explicit_load_env && desired_threads > static_cast<size_t>(current_threads)) {
        (void)conn.Query("SET threads=" + std::to_string(desired_threads));
    } else {
        effective_threads = std::min<size_t>(desired_threads, static_cast<size_t>(current_threads));
    }
    (void)conn.Query("SET preserve_insertion_order=false");

    std::ostringstream oss;
    oss << "COPY (\n" << clean_sql << "\n) TO '" << EscapeSqlSingleQuoted(expanded_path)
        << "' (FORMAT TENZZA, CODEC '" << TzdbOuterCodecPrefName(outer_codec_pref)
        << "', APPEND true)";

    ScopedWriteThreadsCap write_threads_cap(effective_threads);
    unique_ptr<MaterializedQueryResult> res = conn.Query(oss.str());
    if (!res || res->HasError()) {
        err = std::string("tzdb parallel copy append failed: ") +
              (res ? res->GetError() : std::string("null result"));
        return false;
    }

    std::shared_ptr<TzdbTableHandle> handle =
        TzdbRegistry::Instance().OpenOrGet(expanded_path, err);
    if (!handle) {
        err = "tzdb append succeeded but failed to open output '" + expanded_path + "': " + err;
        return false;
    }

    const uint64_t new_total_rows = handle->total_rows();
    const uint64_t rows_appended =
        (new_total_rows >= old_rows) ? (new_total_rows - old_rows) : 0ULL;
    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    out_rows_appended = rows_appended;
    out_total_bytes = handle->file_size();
    if (out_stats) {
        out_stats->rows_written = rows_appended;
        out_stats->total_rows = new_total_rows;
        out_stats->file_bytes = handle->file_size();
        out_stats->num_stripes = handle->num_stripes();
        out_stats->num_rgs = handle->rg_count();
        out_stats->elapsed_sec = elapsed;
    }
    return true;
#else
    (void)ctx;
    (void)tzdb_path;
    (void)source_sql;
    (void)outer_codec_pref;
    (void)out_rows_appended;
    (void)out_total_bytes;
    (void)out_stats;
    err = "AppendQueryToTzdb unsupported on non-POSIX platform";
    return false;
#endif
}

uint32_t PreopenCompanionTzdbMetadata(ClientContext &ctx) {
    // Warm persistent I/O, decompression, and bounded point-read pools before Query 1
    // (zero table data read).
    (void)TzdbDecompPool();
    (void)TzdbIoPool();
    (void)TzdbPointReadPool();
    if (!TzdbRegistry::IsTzdbDiscoveryEnabled(&ctx)) {
        return 0u;
    }
    uint32_t opened = 0u;
    try {
        auto schemas = Catalog::GetAllSchemas(ctx);
        for (auto &schema_ref : schemas) {
            SchemaCatalogEntry &schema = schema_ref.get();
            if (schema.ParentCatalog().IsSystemCatalog() ||
                schema.ParentCatalog().IsTemporaryCatalog()) {
                continue;
            }
            schema.Scan(ctx, CatalogType::TABLE_ENTRY, [&](CatalogEntry &entry) {
                if (entry.type != CatalogType::TABLE_ENTRY || entry.internal) return;
                auto *dt = dynamic_cast<DuckTableEntry *>(&entry);
                if (!dt) return;
                if (TzdbRegistry::Instance().FindForDuckTable(ctx, *dt)) {
                    ++opened;
                }
            });
        }
    } catch (...) {
        // Metadata pre-open is strictly best-effort; never fail catalog open.
    }
    return opened;
}

} // namespace tqex
} // namespace duckdb
