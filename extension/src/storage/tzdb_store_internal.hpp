// SPDX-License-Identifier: Apache-2.0
// Internal shared declarations, pools, scratch buffers, and helper APIs for split `.tzdb` TUs.
// Strict -std=c++11; zero patches to third_party/duckdb.
#pragma once

#include "storage/tzdb_store.hpp"
#include "storage/tzdb_skip_index.hpp"
#include "storage/tzdb_subpage.hpp"
#include "abi/native_backend.hpp"
#include "abi/primitives_loader.hpp"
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
namespace tenzza {
namespace tzdb_detail {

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

static const size_t kMaxPreadThreads = 16u;
static const size_t kMaxPwriteThreads = 16u;
static const size_t kDefaultMaxGpuEncoders = 4u;
static const size_t kMaxIntraRgHelperPermits = 3u;
static const uint32_t kDefaultRgRows = 122880u;
static const size_t kMaxLocalVarcharRgBytes = 512u * 1024u * 1024u;

// ============================================================================
// Inline Bit, ASCII, 128-Bit Accumulator & Fixed Element Helpers
// ============================================================================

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

inline uint16_t ReadU16Le(const uint8_t *p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 (static_cast<uint16_t>(p[1]) << 8u));
}

inline int GetTzdbZstdLevel() {
    static const int level = []() {
        const char *env = std::getenv("BENCH_TENZZA_ZSTD_LEVEL");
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

inline bool BitValid(const uint64_t *valid_bits, uint32_t idx) {
    if (!valid_bits) return true;
    return ((valid_bits[idx >> 6u] >> (idx & 63u)) & 1ULL) != 0ULL;
}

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

// ============================================================================
// Shared Aligned/POD Buffers, Synchronization & Thread-Local Contexts
// ============================================================================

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

size_t &ScopedWriteThreadsCapSlot();

struct ScopedWriteThreadsCap {
    size_t prev;
    explicit ScopedWriteThreadsCap(size_t cap) : prev(ScopedWriteThreadsCapSlot()) {
        ScopedWriteThreadsCapSlot() = cap;
    }
    ~ScopedWriteThreadsCap() { ScopedWriteThreadsCapSlot() = prev; }
};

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


    ThreadLocalZstdCtx();
    ~ThreadLocalZstdCtx();
    duckdb_zstd::ZSTD_CCtx *EnsureCCtx(int lvl, int wlog);
    duckdb_zstd::ZSTD_CCtx *EnsureSmallCCtx(int lvl);
    duckdb_zstd::ZSTD_CCtx *EnsureProbeCCtx();
    duckdb_zstd::ZSTD_DCtx *EnsureDCtx();
};

ThreadLocalZstdCtx &GetThreadLocalZstdCtx();

class TzdbThreadPool {
public:
    explicit TzdbThreadPool(size_t max_workers);
    void ParallelFor(size_t total, const std::function<void(size_t)> &fn,
                     size_t max_concurrency = 0u);

private:
    struct Batch;
    void WorkerLoop();

    size_t num_workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Batch *> batches_;
};

TzdbThreadPool &TzdbDecompPool();
TzdbThreadPool &TzdbIoPool();
TzdbThreadPool &TzdbPointReadPool();

class TzdbAsyncWorkPool {
public:
    explicit TzdbAsyncWorkPool(size_t max_workers);
    bool Submit(std::function<void()> fn);

private:
    void WorkerLoop();

    size_t max_workers_;
    size_t spawned_;
    size_t idle_ = 0u;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> tasks_;
};

TzdbAsyncWorkPool &TzdbEncodePool();

// ============================================================================
// Shared Coalesced Span, Flattener, Stripe & Point-Reader Data Structures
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

struct EncodedChunkItem {
    TzdbChunkDesc desc;
    TzdbRgAggStats agg;
    TzdbRgSkipIndexData skip_idx;
    TzdbRgSubPageEntry subpage;
    std::vector<uint8_t> bytes;
    EncodedChunkItem() {
        std::memset(&desc, 0, sizeof(desc));
        std::memset(&agg, 0, sizeof(agg));
        std::memset(&subpage, 0, sizeof(subpage));
    }
};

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

struct PointFrameMeta {
    uint32_t hdr_total;
    uint32_t uncompressed_bytes;
    std::vector<TzdbOuterBlockDesc> bdescs;
    std::vector<uint32_t> blk_dst_offs;

    PointFrameMeta() : hdr_total(0u), uncompressed_bytes(0u) {}
};

class PointOuterBlockReader {
public:
    PointOuterBlockReader();
    bool Init(int fd, uint64_t file_size, uint64_t table_hash, uint32_t col_idx, uint32_t rg_idx,
              const TzdbChunkDesc &cd, std::string &err, bool &io_failed);
    bool ready() const { return ready_; }
    uint32_t uncompressed_bytes() const { return fm_ ? fm_->uncompressed_bytes : 0u; }
    const uint8_t *GetBlock(uint32_t blk_idx, std::string &err, bool &io_failed);
    uint32_t FindBlockForOffset(uint32_t off) const;
    bool ReadRange(uint32_t off, uint32_t len, uint8_t *dst, std::string &err, bool &io_failed);
    bool ReadByte(uint32_t off, uint8_t &out_b, std::string &err, bool &io_failed);
    bool SumU16LensPrefix(uint32_t off_ends, uint32_t code, uint32_t &out_e0, uint32_t &out_e1,
                          std::string &err, bool &io_failed);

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

// ============================================================================
// Cross-TU Function Declarations
// ============================================================================

// OS, POSIX I/O, path, budget & SQL string helpers (tzdb_io_pool_decode_ref.cpp)
bool TzdbShouldUseDirectIo(uint64_t file_size);
std::string ToLowerAscii(const std::string &s);
bool EqualsIgnoreCaseAscii(const std::string &a, const std::string &b);
std::string TrimAscii(const std::string &s);
std::string StripTrailingSemicolons(const std::string &sql);
std::string FormatErrno(const char *op, int err_num);
bool PreadAll(int fd, void *dst, size_t len, uint64_t file_offset, std::string &err);
bool PwriteAll(int fd, const void *src, size_t len, uint64_t file_offset, std::string &err);
bool StatFileInfo(const std::string &path, uint64_t &dev_out, uint64_t &ino_out,
                  uint64_t &size_out, int64_t &mtime_sec_out, int64_t &mtime_nsec_out);
std::string CanonicalizePath(const std::string &path);
void FsyncParentDirBestEffort(const std::string &path);
void SplitPathDirStem(const std::string &path, std::string &dir_out, std::string &stem_out);
uint64_t GetStripeFlushThresholdBytes();
size_t GetEffectiveCpuBudget();
bool HasExplicitTzdbLoadThreadsEnv();
size_t GetTzdbLoadThreads();
size_t GetMaxConcurrentGpuEncoders();
std::string EscapeSqlSingleQuoted(const std::string &s);
bool TzdbGpuSupportsZstd();
bool UseFastCpuTzdbEncoder(uint32_t outer_codec_pref);
int32_t FallbackCpuBlockDecompress(int32_t codec, const uint8_t *src, uint32_t src_bytes,
                                   uint8_t *dst, uint32_t expected_dst_bytes);
bool DecompressTzdbOuterCpuSerial(uint8_t outer_codec, const uint8_t *src, uint32_t src_bytes,
                                  uint8_t *dst, uint32_t expected_uncompressed_bytes,
                                  std::string &err);
void WriteValidMaskFallback(uint64_t *dst_valid_bits, uint32_t row_count, uint8_t validity_mode,
                            const uint8_t *src_valid_bytes);
int32_t FallbackCpuDecodeFixedChunk(const TzdbFixedDecodeChunkDesc *desc, const uint8_t *src_chunk,
                                    void *dst_values, uint64_t *dst_valid_bits,
                                    bool allow_parallel_blocks = true);
int32_t FallbackCpuDecodeVarcharChunk(const TzdbVarcharDecodeChunkDesc *desc,
                                      const uint8_t *src_chunk, uint32_t *dst_offsets,
                                      uint8_t *dst_bytes, size_t dst_bytes_cap,
                                      uint64_t *dst_valid_bits, size_t *out_total_bytes,
                                      bool allow_parallel_blocks = true);
bool PlanCoalescedSpans(const TzdbTableHandle &handle, uint32_t col_idx, const uint32_t *rg_ids,
                        uint32_t num_rgs, std::vector<ChunkReadItem> &items_out,
                        std::vector<CoalescedSpan> &spans_out, uint32_t &eff_count_out,
                        std::string &err);

// Outer substream & fixed RG encoders (tzdb_encode_fixed.cpp)
void EncodeFixedRgCpuFallback(const TzdbFixedEncodeInput &in, std::vector<uint8_t> &out_bytes,
                              TzdbChunkDesc &out_desc, TzdbRgAggStats *out_agg = nullptr,
                              TzdbRgSubPageEntry *out_subpage = nullptr,
                              bool emit_subpage_index = false);
void CompressOuterSubstreamsCpu(const uint8_t *inner, uint32_t inner_len,
                                const std::vector<uint32_t> &substream_ends,
                                uint32_t outer_codec_pref, std::vector<uint8_t> &out_bytes,
                                uint8_t &out_outer_codec);
void EncodeFixedRgFastCpu(const TzdbFixedEncodeInput &in, uint32_t outer_codec_pref,
                          std::vector<uint8_t> &out_bytes, TzdbChunkDesc &out_desc,
                          TzdbRgAggStats *out_agg = nullptr,
                          TzdbRgSubPageEntry *out_subpage = nullptr,
                          bool emit_subpage_index = false);

// VARCHAR & cross-column ref encoders (tzdb_encode_varchar.cpp)
void EncodeVarcharRgCpuFallback(const TzdbVarcharEncodeInput &in, std::vector<uint8_t> &out_bytes,
                                TzdbChunkDesc &out_desc, TzdbRgAggStats *out_agg = nullptr,
                                TzdbRgSubPageEntry *out_subpage = nullptr,
                                bool emit_subpage_index = false);
void EncodeVarcharRgFastCpu(const TzdbVarcharEncodeInput &in, uint32_t outer_codec_pref,
                            std::vector<uint8_t> &out_bytes, TzdbChunkDesc &out_desc,
                            TzdbRgAggStats *out_agg = nullptr,
                            TzdbRgSubPageEntry *out_subpage = nullptr,
                            bool emit_subpage_index = false);
int SelectFixedRefDeltaTarget(const std::vector<FlattenedColumn> &cols,
                              const std::vector<TzdbColSchema> &schemas, uint32_t c,
                              uint32_t rg_rows, const std::vector<uint8_t> &is_ref_col);
bool EncodeFixedRefDeltaWithTarget(const std::vector<FlattenedColumn> &cols,
                                   const std::vector<TzdbColSchema> &schemas, uint32_t c,
                                   uint32_t ref_idx, uint32_t rg_rows, uint32_t outer_codec_pref,
                                   std::vector<uint8_t> &out_bytes, TzdbChunkDesc &out_desc,
                                   TzdbRgAggStats *out_agg = nullptr,
                                   TzdbRgSubPageEntry *out_subpage = nullptr);
bool TryEncodeFixedRefDeltaFastCpu(const std::vector<FlattenedColumn> &cols,
                                   const std::vector<TzdbColSchema> &schemas, uint32_t c,
                                   uint32_t rg_rows, const std::vector<uint8_t> &is_ref_col,
                                   uint32_t outer_codec_pref, std::vector<uint8_t> &out_bytes,
                                   TzdbChunkDesc &out_desc, TzdbRgAggStats *out_agg = nullptr,
                                   TzdbRgSubPageEntry *out_subpage = nullptr);
int SelectVarcharRefMaskTarget(const std::vector<FlattenedColumn> &cols,
                               const std::vector<TzdbColSchema> &schemas, uint32_t c,
                               uint32_t rg_rows, const std::vector<uint8_t> &is_ref_col);
bool EncodeVarcharRefMaskWithTarget(const std::vector<FlattenedColumn> &cols, uint32_t c,
                                    uint32_t ref_idx, uint32_t rg_rows, uint32_t outer_codec_pref,
                                    std::vector<uint8_t> &out_bytes, TzdbChunkDesc &out_desc,
                                    TzdbRgAggStats *out_agg = nullptr,
                                    TzdbRgSubPageEntry *out_subpage = nullptr);
bool TryEncodeVarcharRefMaskFastCpu(const std::vector<FlattenedColumn> &cols,
                                    const std::vector<TzdbColSchema> &schemas, uint32_t c,
                                    uint32_t rg_rows, const std::vector<uint8_t> &is_ref_col,
                                    uint32_t outer_codec_pref, std::vector<uint8_t> &out_bytes,
                                    TzdbChunkDesc &out_desc, TzdbRgAggStats *out_agg = nullptr,
                                    TzdbRgSubPageEntry *out_subpage = nullptr);

// RG flattener, stripe flusher & footer writer (tzdb_writer_stripe_footer.cpp)
void EmitConstantFixedChunk(const FlattenedColumn &fc, const TzdbColSchema &schema,
                            uint64_t row_start, uint32_t row_count,
                            std::vector<uint8_t> &out_bytes, TzdbChunkDesc &out_desc,
                            TzdbRgAggStats *out_agg = nullptr,
                            TzdbRgSubPageEntry *out_subpage = nullptr);
void EmitConstantVarcharChunk(const FlattenedColumn &fc, uint64_t row_start, uint32_t row_count,
                              std::vector<uint8_t> &out_bytes, TzdbChunkDesc &out_desc,
                              TzdbRgAggStats *out_agg = nullptr,
                              TzdbRgSubPageEntry *out_subpage = nullptr);
void InitFlattenedColumn(FlattenedColumn &col, const TzdbColSchema &schema,
                         uint32_t rg_target_rows);
void ResetFlattenedColumnKeepingCapacity(FlattenedColumn &col);
void AppendFixedVectorToCol(FlattenedColumn &col, Vector &vec, idx_t cnt);
void AppendVarcharVectorToCol(FlattenedColumn &col, Vector &vec, idx_t cnt);
void FinalizeFlattenedColumn(FlattenedColumn &col);
bool FlushStripeToFile(int fd, ActiveStripeBuffer &stripe, uint64_t &file_cursor,
                       std::vector<TzdbStripeDesc> &all_stripes,
                       std::vector<TzdbChunkDesc> &all_chunks,
                       std::vector<TzdbRgAggStats> &all_agg_stats, bool emit_agg_stats,
                       std::string &err,
                       std::vector<TzdbRgSkipIndexData> *all_skip_idx = nullptr,
                       bool emit_skip_index = false,
                       std::vector<TzdbRgSubPageEntry> *all_subpages = nullptr,
                       bool emit_subpage_index = false);
bool SerializeAndWriteFooter(int fd, uint64_t meta_start_offset,
                             const std::vector<TzdbColSchema> &col_schemas,
                             const std::vector<TzdbStripeDesc> &stripes,
                             const std::vector<TzdbChunkDesc> &chunks,
                             const std::vector<TzdbRgAggStats> &agg_stats, uint64_t total_rows,
                             uint32_t outer_codec_pref, uint64_t &out_footer_offset,
                             uint8_t &out_footer_codec, uint64_t &out_footer_comp_bytes,
                             uint64_t &out_footer_uncomp_bytes, std::string &err,
                             const std::vector<TzdbRgSkipIndexData> *skip_idx = nullptr,
                             const std::vector<TzdbRgSubPageEntry> *subpages = nullptr);
void PopulateSuperblock(TzdbSuperblock &sb, uint32_t num_cols, uint32_t num_stripes,
                        uint64_t total_rows, uint64_t footer_offset, uint64_t footer_comp_bytes,
                        uint64_t footer_uncomp_bytes, uint32_t footer_outer_codec,
                        uint32_t num_chunks);

// Cache invalidation hooks (tzdb_decode_stats.cpp & tzdb_point_extract.cpp)
void ClearColStatsSummaryCache();
void ClearPointBlockCache();

// Point-row extractors (tzdb_point_extract.cpp)
bool TryPointExtractFixedInner(const TzdbChunkDesc &cd, const TzdbColSchema &sc,
                               const uint8_t *in, size_t in_len, uint32_t ir,
                               uint8_t *out_val, bool &out_valid);
uint32_t CountRefMaskExceptionsBefore(const uint8_t *sel, uint32_t ir);
bool TryPointExtractVarcharInner(const TzdbChunkDesc &cd, const uint8_t *in, size_t in_len,
                                 uint32_t ir, const uint8_t *&out_ptr, uint32_t &out_len,
                                 bool &out_valid, std::string &scratch_out);
bool TryPointExtractFixedBlockWise(PointOuterBlockReader &br, const TzdbChunkDesc &cd,
                                   const TzdbColSchema &sc, uint32_t ir, uint8_t *out_val,
                                   bool &out_valid, std::string &err, bool &io_failed);
bool TryPointExtractVarcharBlockWise(PointOuterBlockReader &br, const TzdbChunkDesc &cd,
                                     uint32_t ir, std::vector<uint8_t> &out_str_buf,
                                     uint32_t &out_len, bool &out_valid, std::string &err,
                                     bool &io_failed);

} // namespace tzdb_detail
} // namespace tenzza
} // namespace duckdb
