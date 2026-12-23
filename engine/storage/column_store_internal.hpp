// SPDX-License-Identifier: Apache-2.0
// Internal shared structures & device helpers for GPU Resident Column Store operators.
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero external framework).
#pragma once

#include "runtime/gpu_device_profile.hpp"
#include "runtime/runtime_policy.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_agg_api.h"
#include "tenzza_primitives_api.h"
#include "tilelang/generated_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace tenzza::storage::internal {

using FixedCountRow = ::TenzzaFixedCountRow;
using U64 = unsigned long long;

constexpr size_t kAlign = 256u;
inline size_t Align256(size_t x) { return (x + kAlign - 1u) & ~(kAlign - 1u); }

// Portable device helpers
__device__ __forceinline__ int64_t ReadFixedValDev(const void *data, uint8_t width, uint64_t idx) {
    if (width == 1) return static_cast<int64_t>(static_cast<const int8_t *>(data)[idx]);
    if (width == 2) return static_cast<int64_t>(static_cast<const int16_t *>(data)[idx]);
    if (width == 4) return static_cast<int64_t>(static_cast<const int32_t *>(data)[idx]);
    return static_cast<const int64_t *>(data)[idx];
}

__device__ __forceinline__ int64_t TransformIntDev(int64_t v, int32_t tr) {
    if (tr == TENZZA_TR_IDENTITY) return v;
    // DuckDB TIMESTAMP is signed int64 microseconds since 1970-01-01 00:00:00.
    constexpr int64_t kUsPerSec = 1000000LL;
    constexpr int64_t kUsPerMin = 60000000LL;
    constexpr int64_t kUsPerHour = 3600000000LL;
    constexpr int64_t kUsPerDay = 86400000000LL;
    if (tr == TENZZA_TR_EXTRACT_MINUTE_US) {
        int64_t rem = v % kUsPerHour;
        if (rem < 0) rem += kUsPerHour;
        return rem / kUsPerMin;
    }
    // DuckDB 1.3.0 timestamp_t::infinity() = INT64_MAX, timestamp_t::ninfinity() = -INT64_MAX
    // (date_t::infinity() = INT32_MAX, date_t::ninfinity() = -INT32_MAX); also guard INT64_MIN defensively.
    constexpr int64_t kTsNInfinity = -INT64_MAX;
    if (tr == TENZZA_TR_DATE_TRUNC_SECOND_US || tr == TENZZA_TR_DATE_TRUNC_MINUTE_US ||
        tr == TENZZA_TR_DATE_TRUNC_HOUR_US) {
        if (v == INT64_MIN || v == kTsNInfinity || v == INT64_MAX) return v;
        const int64_t step = (tr == TENZZA_TR_DATE_TRUNC_SECOND_US)
                                 ? kUsPerSec
                                 : ((tr == TENZZA_TR_DATE_TRUNC_MINUTE_US) ? kUsPerMin : kUsPerHour);
        int64_t q = v / step;
        if (v < 0 && (v % step) != 0) --q;
        return q * step;
    }
    if (tr == TENZZA_TR_DATE_TRUNC_DAY_DAYS) {
        if (v == INT64_MIN) return -2147483648LL;
        if (v == kTsNInfinity) return -2147483647LL;
        if (v == INT64_MAX) return 2147483647LL;
        int64_t q = v / kUsPerDay;
        if (v < 0 && (v % kUsPerDay) != 0) --q;
        return q;
    }
    return v;
}

__device__ __forceinline__ bool EvalPredValDev(int64_t v, int32_t op, int32_t in_count,
                                               const int64_t vals[8]) {
    switch (op) {
    case TENZZA_PRED_EQ: return v == vals[0];
    case TENZZA_PRED_NE: return v != vals[0];
    case TENZZA_PRED_LT: return v < vals[0];
    case TENZZA_PRED_LE: return v <= vals[0];
    case TENZZA_PRED_GT: return v > vals[0];
    case TENZZA_PRED_GE: return v >= vals[0];
    case TENZZA_PRED_IN:
        for (int32_t i = 0; i < in_count; ++i) {
            if (v == vals[i]) return true;
        }
        return false;
    default: return false;
    }
}

__device__ __forceinline__ bool BytesEqUnaligned(const uint8_t *a, const uint8_t *b, uint32_t len) {
    uint32_t i = 0;
    for (; i + 8u <= len; i += 8u) {
        uint64_t wa, wb;
        __builtin_memcpy(&wa, a + i, 8);
        __builtin_memcpy(&wb, b + i, 8);
        if (wa != wb) return false;
    }
    for (; i < len; ++i) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

__device__ __forceinline__ bool VolatileBytesEq4(const uint8_t *a,
                                                 const volatile uint8_t *b, uint32_t len) {
    uint32_t i = 0;
    const auto *vb = reinterpret_cast<const volatile uint32_t *>(b);
    for (; i + 4u <= len; i += 4u) {
        uint32_t wa;
        __builtin_memcpy(&wa, a + i, 4);
        if (wa != vb[i >> 2]) return false;
    }
    for (; i < len; ++i) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

__device__ __forceinline__ bool VolatileWordBytesEqRes(const uint8_t *a,
                                                       const volatile uint8_t *b, uint32_t len) {
    uint32_t i = 0;
    const auto *vb = reinterpret_cast<const volatile uint64_t *>(b);
    for (; i + 8u <= len; i += 8u) {
        uint64_t wa;
        __builtin_memcpy(&wa, a + i, 8);
        if (wa != vb[i >> 3]) return false;
    }
    for (; i < len; ++i) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

__device__ __forceinline__ int BytesCmpUnaligned(const uint8_t *a, uint32_t la,
                                                 const uint8_t *b, uint32_t lb) {
    const uint32_t common = la < lb ? la : lb;
    for (uint32_t i = 0; i < common; ++i) {
        if (a[i] != b[i]) return int(a[i]) - int(b[i]);
    }
    return (la > lb) - (la < lb);
}

__device__ __forceinline__ int VolatileBytesCmpRes(const uint8_t *a, uint32_t la,
                                                   const volatile uint8_t *b, uint32_t lb) {
    const uint32_t common = la < lb ? la : lb;
    for (uint32_t i = 0; i < common; ++i) {
        const uint8_t x = a[i], y = b[i];
        if (x != y) return int(x) - int(y);
    }
    return (la > lb) - (la < lb);
}

inline void PrepareHorspool256(const uint8_t *lit, unsigned len, uint8_t pat[64], uint8_t shift[256]) {
    std::memset(pat, 0, 64);
    for (unsigned i = 0; i < 256; ++i) shift[i] = static_cast<uint8_t>(len);
    for (unsigned i = 0; i < len; ++i) {
        pat[i] = lit[i];
        if (i + 1u < len) shift[lit[i]] = static_cast<uint8_t>(len - i - 1u);
    }
}

struct BumpAlloc {
    uint8_t *cur = nullptr;
    uint8_t *end = nullptr;
    BumpAlloc(uint8_t *base, size_t cap) : cur(base), end(base + cap) {}
    template <class T>
    T *Alloc(size_t count) {
        const size_t bytes = Align256(count * sizeof(T));
        if (size_t(end - cur) < bytes) return nullptr;
        T *p = reinterpret_cast<T *>(cur);
        cur += bytes;
        return p;
    }
};

// Resident column representations
struct ColKeyHash {
    size_t operator()(const TenzzaColKey &k) const noexcept {
        uint64_t h = k.table_hash ^ (k.row_count * 0x9E3779B97F4A7C15ULL) ^
                     (uint64_t(k.col_idx) * 0xBF58476D1CE4E5B9ULL);
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ULL;
        return static_cast<size_t>(h ^ (h >> 31));
    }
};

struct ColKeyEq {
    bool operator()(const TenzzaColKey &a, const TenzzaColKey &b) const noexcept {
        return a.table_hash == b.table_hash && a.row_count == b.row_count && a.col_idx == b.col_idx;
    }
};

struct GpuFixedCol {
    uint64_t rows = 0;
    uint8_t width = 8; // 1=i8, 2=i16, 4=i32, 8=i64
    bool has_null = false;
    int64_t min_val = 0;
    int64_t max_val = 0;
    void *d_data = nullptr;
    uint8_t *d_valid = nullptr;
    uint32_t num_blocks = 0;
    int64_t *d_blk_min = nullptr;
    int64_t *d_blk_max = nullptr;
    std::vector<int64_t> h_blk_min;
    std::vector<int64_t> h_blk_max;
    size_t vram_bytes = 0;

    ~GpuFixedCol() {
        if (d_data) (void)hipFree(d_data);
        if (d_valid) (void)hipFree(d_valid);
        if (d_blk_min) (void)hipFree(d_blk_min);
        if (d_blk_max) (void)hipFree(d_blk_max);
    }
};

struct GpuVarcharFlatCol {
    uint64_t total_rows = 0;
    uint64_t empty_rows = 0;
    uint64_t null_rows = 0;
    uint32_t ne_rows = 0;
    uint64_t nbytes = 0;
    uint8_t *d_bytes = nullptr;
    uint32_t *d_ends = nullptr;
    uint32_t *d_ne_row_ids = nullptr;
    uint16_t *d_row_len = nullptr;
    size_t vram_bytes = 0;

    ~GpuVarcharFlatCol() {
        if (d_bytes) (void)hipFree(d_bytes);
        if (d_ends) (void)hipFree(d_ends);
        if (d_ne_row_ids) (void)hipFree(d_ne_row_ids);
        if (d_row_len) (void)hipFree(d_row_len);
    }
};

struct GpuVarcharCompCol {
    uint64_t total_rows = 0;
    uint64_t empty_rows = 0;
    uint64_t null_rows = 0;
    bool has_len_overflow = false;

    uint32_t num_dict_entries = 0;
    uint64_t dict_nbytes = 0;
    uint8_t *d_dict_bytes = nullptr;
    uint32_t *d_dict_ends = nullptr;
    uint32_t *d_dict_weights = nullptr;

    uint32_t num_fsst_rows = 0;
    uint32_t num_fsst_segs = 0;
    uint32_t num_fsst_blocks = 0;
    uint64_t fsst_cbytes_len = 0;
    uint8_t *d_fsst_cbytes = nullptr;
    uint32_t *d_fsst_coffs = nullptr;
    uint32_t *d_fsst_clens = nullptr;
    uint32_t *d_fsst_row_ids = nullptr;
    uint32_t *d_fsst_row_seg = nullptr;
    uint64_t *d_fsst_sym_table = nullptr;
    uint8_t *d_fsst_sym_len = nullptr;
    uint32_t *d_fsst_blk_seg = nullptr;
    uint32_t *d_fsst_blk_rstart = nullptr;
    uint32_t *d_fsst_blk_rend = nullptr;
    std::vector<uint32_t> h_fsst_blk_rstart;
    std::vector<uint32_t> h_fsst_blk_rend;
    std::vector<uint64_t> h_fsst_blk_dec_bytes;

    uint16_t *d_row_len = nullptr;
    uint32_t *d_row_ref = nullptr;
    size_t vram_bytes = 0;

    ~GpuVarcharCompCol() {
        for (void *p : {static_cast<void *>(d_dict_bytes), static_cast<void *>(d_dict_ends),
                        static_cast<void *>(d_dict_weights), static_cast<void *>(d_fsst_cbytes),
                        static_cast<void *>(d_fsst_coffs), static_cast<void *>(d_fsst_clens),
                        static_cast<void *>(d_fsst_row_ids), static_cast<void *>(d_fsst_row_seg),
                        static_cast<void *>(d_fsst_sym_table), static_cast<void *>(d_fsst_sym_len),
                        static_cast<void *>(d_fsst_blk_seg), static_cast<void *>(d_fsst_blk_rstart),
                        static_cast<void *>(d_fsst_blk_rend), static_cast<void *>(d_row_len),
                        static_cast<void *>(d_row_ref)}) {
            if (p) (void)hipFree(p);
        }
    }
};

struct GpuVarcharDictCol {
    uint64_t total_rows = 0;
    uint64_t empty_rows = 0;
    uint64_t null_rows = 0;
    uint32_t num_unique = 0; // 1-based codes 1..U; 0=empty, 0xFFFFFFFF=NULL
    uint64_t dict_nbytes = 0;
    bool has_len_overflow = false;

    uint32_t *d_row_codes = nullptr; // [total_rows]
    uint16_t *d_row_len = nullptr;   // [total_rows]
    uint8_t *d_dict_bytes = nullptr; // [dict_nbytes] (4B aligned)
    uint32_t *d_dict_off = nullptr;  // [U + 1]
    uint32_t *d_dict_len = nullptr;  // [U + 1]

    // Optional sparse non-empty index (populated when ne_rows <= total_rows / 4)
    uint32_t ne_rows = 0;
    uint32_t *d_ne_row_ids = nullptr; // [ne_rows]
    uint32_t *d_ne_codes = nullptr;   // [ne_rows]
    size_t vram_bytes = 0;

    ~GpuVarcharDictCol() {
        for (void *p : {static_cast<void *>(d_row_codes), static_cast<void *>(d_row_len),
                        static_cast<void *>(d_dict_bytes), static_cast<void *>(d_dict_off),
                        static_cast<void *>(d_dict_len), static_cast<void *>(d_ne_row_ids),
                        static_cast<void *>(d_ne_codes)}) {
            if (p) (void)hipFree(p);
        }
    }
};

struct FixedCompSegDesc {
    uint64_t row_start = 0;
    uint32_t row_count = 0;
    int32_t encoding = TENZZA_FIXED_SEG_UNCOMPRESSED;
    uint8_t src_width = 8;
    uint8_t is_signed = 1;
    uint8_t seg_has_null = 0; // gates RLE run-weight shortcuts
    uint8_t valid_kind = TENZZA_VALID_ALL_VALID;
    int64_t const_val = 0;
    int64_t min_val = 0;
    int64_t max_val = 0;
    uint64_t payload_off = 0; // byte offset in d_payload (256B aligned)
    uint32_t payload_bytes = 0;
    uint32_t aux_off = 0;     // RLE run_lengths offset or BitPacking meta_end_off
    uint32_t entry_count = 0; // RLE entry count or BitPacking group count
    uint32_t rle_prefix_off = 0;
    uint64_t valid_off = 0;   // byte offset in d_valid_bits (8B aligned)
    uint32_t valid_bytes = 0;
    uint32_t has_minmax = 0;
};

struct GpuFixedCompCol {
    uint64_t total_rows = 0;
    uint8_t src_width = 8;
    bool is_signed = true;
    bool has_null = false;
    bool has_minmax = false;
    int64_t min_val = 0;
    int64_t max_val = 0;
    float rle_row_fraction = 0.0f;
    bool bp_supported_checked = false;
    bool bp_supported = false;
    bool has_delta_for = false;

    uint32_t num_segs = 0;
    uint8_t *d_payload = nullptr;
    size_t payload_bytes = 0;
    uint64_t *d_valid_bits = nullptr;
    size_t valid_bytes = 0;
    FixedCompSegDesc *d_segs = nullptr;
    uint32_t *d_rle_prefix = nullptr;
    size_t rle_prefix_count = 0;

    std::vector<FixedCompSegDesc> h_segs;
    std::vector<int64_t> h_seg_min;
    std::vector<int64_t> h_seg_max;

    // Tier-B lazy flat cache: ALL reads, writes, and resets MUST occur under Store().mu!
    // Accounted in both Store().used_bytes and parent GpuColEntry::vram_bytes.
    std::shared_ptr<GpuFixedCol> lazy_flat;
    size_t vram_bytes = 0;

    ~GpuFixedCompCol() {
        if (d_payload) (void)hipFree(d_payload);
        if (d_valid_bits) (void)hipFree(d_valid_bits);
        if (d_segs) (void)hipFree(d_segs);
        if (d_rle_prefix) (void)hipFree(d_rle_prefix);
    }
};

struct VarcharNativeSegDesc {
    uint64_t row_start = 0;
    uint32_t row_count = 0;
    int32_t encoding = TENZZA_VNATIVE_SEG_LOCAL_DICT;
    uint8_t bit_width = 0;
    uint8_t has_symtable = 0;
    uint8_t seg_has_null = 0;
    uint8_t valid_kind = TENZZA_VALID_ALL_VALID;
    uint32_t num_entries = 0;
    uint32_t empty_code = 0xFFFFFFFFu;
    uint32_t fsst_seg_id = 0xFFFFFFFFu;
    uint32_t _pad0 = 0;
    uint64_t packed_off = 0;
    uint32_t packed_bytes = 0;
    uint32_t _pad1 = 0;
    uint64_t idx_off = 0;     // element offset in d_idx (uint32_t)
    uint32_t idx_count = 0;
    uint32_t _pad2 = 0;
    uint64_t bytes_off = 0;   // byte offset in d_bytes (backwards for LOCAL_DICT/FSST/UNCOMP, forward for FLAT)
    uint32_t bytes_len = 0;
    uint32_t _pad3 = 0;
    uint64_t weights_off = 0; // element offset in d_local_weights (uint32_t[num_entries])
    uint64_t fsst_row_off = 0;// element offset in d_fsst_coffs / d_fsst_clens
    uint64_t valid_off = 0;   // byte offset in d_valid_bits (8B aligned)
    uint32_t valid_bytes = 0;
    uint32_t _pad4 = 0;
};

struct GpuVarcharNativeCompCol {
    uint64_t total_rows = 0;
    uint64_t empty_rows = 0;
    uint64_t null_rows = 0;
    bool has_null = false;

    uint32_t num_segs = 0;
    uint32_t num_fsst_segs = 0;
    uint64_t total_local_entries = 0;
    uint64_t total_fsst_rows = 0;

    VarcharNativeSegDesc *d_segs = nullptr;
    uint8_t *d_packed = nullptr;
    size_t packed_bytes = 0;
    uint32_t *d_idx = nullptr;
    size_t idx_count = 0;
    uint8_t *d_bytes = nullptr;
    size_t bytes_len = 0;
    uint32_t *d_local_weights = nullptr;
    size_t local_weights_bytes = 0;
    uint32_t *d_fsst_coffs = nullptr;
    uint32_t *d_fsst_clens = nullptr;
    uint64_t *d_fsst_syms = nullptr;      // [num_fsst_segs * 256]
    uint8_t *d_fsst_slens = nullptr;      // [num_fsst_segs * 256]
    uint8_t *d_fsst_utf8_lens = nullptr;  // [num_fsst_segs * 256]
    uint64_t *d_fsst_has_nl = nullptr;    // [num_fsst_segs * 4]
    uint64_t *d_valid_bits = nullptr;
    size_t valid_bytes = 0;

    std::vector<VarcharNativeSegDesc> h_segs;
    size_t vram_bytes = 0;

    ~GpuVarcharNativeCompCol() {
        for (void *p : {static_cast<void *>(d_segs), static_cast<void *>(d_packed),
                        static_cast<void *>(d_idx), static_cast<void *>(d_bytes),
                        static_cast<void *>(d_local_weights), static_cast<void *>(d_fsst_coffs),
                        static_cast<void *>(d_fsst_clens), static_cast<void *>(d_fsst_syms),
                        static_cast<void *>(d_fsst_slens), static_cast<void *>(d_fsst_utf8_lens),
                        static_cast<void *>(d_fsst_has_nl), static_cast<void *>(d_valid_bits)}) {
            if (p) (void)hipFree(p);
        }
    }
};

struct SparseRgKey {
    uint64_t table_hash = 0;
    uint64_t row_count = 0;
    uint32_t col_idx = 0;
    uint32_t rg_idx = 0;
};

struct SparseRgKeyHash {
    size_t operator()(const SparseRgKey &k) const noexcept {
        uint64_t h = k.table_hash ^ (k.row_count * 0x9E3779B97F4A7C15ULL) ^
                     (uint64_t(k.col_idx) * 0xBF58476D1CE4E5B9ULL) ^
                     (uint64_t(k.rg_idx) * 0x94D049BB133111EBULL);
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ULL;
        return static_cast<size_t>(h ^ (h >> 31));
    }
};

struct SparseRgKeyEq {
    bool operator()(const SparseRgKey &a, const SparseRgKey &b) const noexcept {
        return a.table_hash == b.table_hash && a.row_count == b.row_count &&
               a.col_idx == b.col_idx && a.rg_idx == b.rg_idx;
    }
};

struct GpuSparseRgSlice {
    TenzzaColLayout layout = TENZZA_COL_ABSENT;
    uint64_t rg_start = 0;
    uint32_t rg_count = 0;
    bool pinned = false;
    uint8_t _pad[3] = {0, 0, 0};
    uint64_t last_use = 0;
    size_t vram_bytes = 0;
    std::shared_ptr<GpuFixedCompCol> fixed_comp;
    std::shared_ptr<GpuVarcharNativeCompCol> vnative;
};

struct GpuFlatBase128;
struct GpuColEntry {
    TenzzaColLayout layout = TENZZA_COL_ABSENT;
    bool pinned = false;
    uint64_t last_use = 0;
    size_t vram_bytes = 0;
    std::shared_ptr<GpuFixedCol> fixed;
    std::shared_ptr<GpuVarcharFlatCol> vflat;
    std::shared_ptr<GpuVarcharCompCol> vcomp;
    std::shared_ptr<GpuVarcharDictCol> vdict;
    std::shared_ptr<GpuFixedCompCol> fixed_comp;
    std::shared_ptr<GpuVarcharNativeCompCol> vnative;
    std::shared_ptr<GpuFlatBase128> flat128;
};

struct InFlightUpload {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    bool ok = false;
    bool invalidated = false; // only accessed under GpuStoreManager::mu
    uint64_t wide_open = 0u;
};

enum class UploadClaim : uint8_t {
    kLeader = 0,
    kCoalescedHit = 1,
};

// Store().mu is strictly metadata-only: ZERO hipFree / hipMalloc / DMA inside the lock.
// All evicted shared_ptr handles are moved into caller-owned `garbage` vectors and
// destroyed strictly AFTER releasing Store().mu.
struct GpuStoreManager {
    std::mutex mu;
    std::unordered_map<TenzzaColKey, std::shared_ptr<GpuColEntry>, ColKeyHash, ColKeyEq> cols;
    std::unordered_map<SparseRgKey, std::shared_ptr<GpuSparseRgSlice>, SparseRgKeyHash, SparseRgKeyEq>
        sparse_rgs;
    std::unordered_map<TenzzaColKey, std::shared_ptr<InFlightUpload>, ColKeyHash, ColKeyEq> in_flight_;
    std::unordered_map<SparseRgKey, std::shared_ptr<InFlightUpload>, SparseRgKeyHash, SparseRgKeyEq>
        sparse_in_flight_;
    uint64_t tick = 0;
    size_t used_bytes = 0;
    size_t budget_bytes = 0;
    size_t arbitrator_budget_override = 0;
    uint64_t eviction_count = 0;
    uint64_t soft_cache_trim_count = 0;
    int32_t last_col_layout = TENZZA_COL_ABSENT;
    uint64_t compressed_segs_loaded = 0;

    uint64_t UsedBytes() {
        tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
        std::lock_guard<std::mutex> lk(mu);
        return static_cast<uint64_t>(used_bytes);
    }

    void SetArbitratorBudget(size_t store_budget_bytes) {
        tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
        std::lock_guard<std::mutex> lk(mu);
        arbitrator_budget_override = store_budget_bytes;
        budget_bytes = 0u;
    }

    size_t Budget() {
        if (arbitrator_budget_override > 0u) return arbitrator_budget_override;
        if (budget_bytes > 0) return budget_bytes;
        if (const char *env = std::getenv("TENZZA_GPU_STORE_BUDGET_BYTES")) {
            const uint64_t v = std::strtoull(env, nullptr, 10);
            if (v >= (16ULL << 20)) {
                budget_bytes = static_cast<size_t>(v);
                return budget_bytes;
            }
        }
        if (const char *env_mb = std::getenv("TENZZA_VRAM_BUDGET_MB")) {
            const uint64_t mb = std::strtoull(env_mb, nullptr, 10);
            if (mb > 0ULL) {
                const uint64_t total_b_lim = mb << 20u;
                const uint64_t share = (total_b_lim * 90ULL) / 100ULL;
                budget_bytes = static_cast<size_t>(
                    std::min<uint64_t>(total_b_lim, std::max<uint64_t>(16ULL << 20, share)));
                return budget_bytes;
            }
        }
        size_t free_b = 0, total_b = 0;
        if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b > 0) {
            const auto &profile = tenzza::runtime::hw::GetGpuDeviceProfile(0);
            const uint64_t total_u64 = static_cast<uint64_t>(total_b);
            const uint64_t total_gib = total_u64 >> 30;
            const uint64_t ratio_pct =
                72ULL + std::clamp<uint64_t>(
                            (total_gib > 16ULL) ? ((total_gib - 16ULL) * 8ULL) / 48ULL : 0ULL,
                            0ULL, 8ULL);
            const size_t total_cap = static_cast<size_t>((total_u64 * ratio_pct) / 100ULL);
            const size_t free_reserve = static_cast<size_t>(std::max<uint64_t>(
                profile.ScratchReserveBytes(), std::min<uint64_t>(4ULL << 30, total_u64 / 16ULL)));
            const size_t free_cap =
                (free_b > free_reserve) ? (free_b - free_reserve) : (free_b / 2u);
            budget_bytes = std::max<size_t>(256ULL << 20, std::min(total_cap, free_cap));
        } else {
            (void)hipGetLastError();
            budget_bytes = 12ULL << 30;
        }
        return budget_bytes;
    }

    static bool HasDetachableSoftCache(const GpuColEntry *e) noexcept {
        return e != nullptr && e->fixed_comp && e->fixed_comp->lazy_flat &&
               e->fixed_comp->lazy_flat->vram_bytes > 0u;
    }

    static bool HasDetachableVNativeWeights(const std::shared_ptr<GpuColEntry> &e) noexcept {
        return e != nullptr && e.use_count() == 1 && e->vnative && e->vnative.use_count() == 1 &&
               e->vnative->d_local_weights != nullptr && e->vnative->local_weights_bytes > 0u;
    }

    size_t SoftCacheBytesLocked() const noexcept {
        size_t total = 0u;
        for (const auto &kv : cols) {
            if (HasDetachableSoftCache(kv.second.get())) {
                total += kv.second->fixed_comp->lazy_flat->vram_bytes;
            }
        }
        return total;
    }

    // Strict <= 15% soft sub-artifact cache cap so derived lazy_flat caches cannot starve
    // compressed base columns or trigger spurious evictions during transient scratch spikes.
    size_t SoftCacheBudgetLocked() { return (Budget() * 15u) / 100u; }

    // Detaches one LRU detachable soft sub-artifact (lazy_flat first, then idle derived
    // LocalDict weight histogram if allow_vnative_weights) while keeping its compressed base
    // column 100% resident in GPU VRAM. Increments soft_cache_trim_count (NOT eviction_count).
    // When include_pinned is true (Tier-1.5 arbitrator reclaim), detachable derived sub-artifacts
    // on pinned base columns are also eligible after unpinned ones while the pinned base column
    // itself stays 100% resident and pinned.
    bool TrimOneSoftCacheLocked(std::vector<std::shared_ptr<void>> &garbage,
                                const void *protect = nullptr, size_t *freed_out = nullptr,
                                bool allow_vnative_weights = true,
                                bool include_pinned = false,
                                bool idle_only_lazy_flat = false) {
        auto oldest = cols.end();
        const int max_passes = include_pinned ? 4 : 2;
        for (int pass = 0; pass < max_passes && oldest == cols.end(); ++pass) {
            const bool want_pinned = (pass >= 2);
            const bool idle_only = ((pass & 1) == 0);
            if (idle_only_lazy_flat && !idle_only) continue;
            for (auto it = cols.begin(); it != cols.end(); ++it) {
                if (!it->second || it->second.get() == protect) continue;
                if (it->second->pinned != want_pinned) continue;
                if (!HasDetachableSoftCache(it->second.get())) continue;
                if (idle_only && it->second->fixed_comp->lazy_flat.use_count() > 1) continue;
                if (oldest == cols.end() || it->second->last_use < oldest->second->last_use) {
                    oldest = it;
                }
            }
        }
        if (oldest != cols.end()) {
            auto &entry = oldest->second;
            const size_t sub_bytes = entry->fixed_comp->lazy_flat->vram_bytes;
            const bool physically_freed = (entry->fixed_comp->lazy_flat.use_count() == 1);
            used_bytes = (used_bytes >= sub_bytes) ? (used_bytes - sub_bytes) : 0u;
            entry->vram_bytes = (entry->vram_bytes >= sub_bytes) ? (entry->vram_bytes - sub_bytes) : 0u;
            garbage.push_back(std::move(entry->fixed_comp->lazy_flat));
            ++soft_cache_trim_count;
            if (freed_out != nullptr) *freed_out = physically_freed ? sub_bytes : 0u;
            return true;
        }
        if (!allow_vnative_weights) return false;
        auto oldest_wt = cols.end();
        const int wt_passes = include_pinned ? 2 : 1;
        for (int pass = 0; pass < wt_passes && oldest_wt == cols.end(); ++pass) {
            const bool want_pinned = (pass == 1);
            for (auto it = cols.begin(); it != cols.end(); ++it) {
                if (!it->second || it->second.get() == protect) continue;
                if (it->second->pinned != want_pinned) continue;
                if (!HasDetachableVNativeWeights(it->second)) continue;
                if (oldest_wt == cols.end() || it->second->last_use < oldest_wt->second->last_use) {
                    oldest_wt = it;
                }
            }
        }
        if (oldest_wt == cols.end()) return false;
        auto &entry = oldest_wt->second;
        auto &vn = entry->vnative;
        const size_t sub_bytes = vn->local_weights_bytes;
        uint32_t *old_w = vn->d_local_weights;
        vn->d_local_weights = nullptr;
        vn->local_weights_bytes = 0u;
        vn->vram_bytes = (vn->vram_bytes >= sub_bytes) ? (vn->vram_bytes - sub_bytes) : 0u;
        used_bytes = (used_bytes >= sub_bytes) ? (used_bytes - sub_bytes) : 0u;
        entry->vram_bytes = (entry->vram_bytes >= sub_bytes) ? (entry->vram_bytes - sub_bytes) : 0u;
        garbage.push_back(std::shared_ptr<void>(
            static_cast<void *>(old_w), [](void *p) { if (p) (void)hipFree(p); }));
        ++soft_cache_trim_count;
        if (freed_out != nullptr) *freed_out = sub_bytes;
        return true;
    }

    // Tier-1.5 soft-cache reclaim: frees detachable lazy_flat and idle d_local_weights buffers
    // across unpinned and pinned resident columns strictly outside lock without evicting any
    // permanent base column or incrementing eviction_count.
    uint64_t ReclaimDetachableCaches(uint64_t target_free_bytes, const void *protect = nullptr) {
        if (target_free_bytes == 0ULL) return 0ULL;
        std::vector<std::shared_ptr<void>> garbage;
        uint64_t freed = 0ULL;
        {
            tenzza::runtime::lock_order::ScopedLockLevel lock_guard(
                tenzza::runtime::lock_order::kStoreMu);
            std::lock_guard<std::mutex> lk(mu);
            while (freed < target_free_bytes) {
                size_t sub_bytes = 0u;
                if (!TrimOneSoftCacheLocked(garbage, protect, &sub_bytes,
                                            /*allow_vnative_weights=*/true,
                                            /*include_pinned=*/true,
                                            /*idle_only_lazy_flat=*/true)) {
                    break;
                }
                freed += static_cast<uint64_t>(sub_bytes);
            }
        }
        garbage.clear();
        return freed;
    }

    // Proactively trims LRU detachable soft lazy_flat caches outside lock (zero base-column
    // evictions; does NOT increment eviction_count).
    uint64_t TrimSoftCachesToFree(uint64_t target_free_bytes, const void *protect = nullptr) {
        std::vector<std::shared_ptr<void>> garbage;
        uint64_t freed = 0ULL;
        {
            tenzza::runtime::lock_order::ScopedLockLevel lock_guard(
                tenzza::runtime::lock_order::kStoreMu);
            std::lock_guard<std::mutex> lk(mu);
            while (freed < target_free_bytes) {
                size_t sub_bytes = 0u;
                if (!TrimOneSoftCacheLocked(garbage, protect, &sub_bytes)) break;
                freed += static_cast<uint64_t>(sub_bytes);
            }
        }
        garbage.clear();
        return freed;
    }

    // Evicts one unpinned LRU item across cols + sparse_rgs (sheds detachable soft lazy_flat
    // caches first before evicting any resident base column).
    // Caller MUST hold mu and MUST destroy `garbage` strictly AFTER unlocking mu.
    bool EvictOneOldestLocked(std::vector<std::shared_ptr<void>> &garbage,
                              const void *protect = nullptr) {
        // Shed any detachable soft sub-artifact (lazy_flat) before touching base columns.
        if (TrimOneSoftCacheLocked(garbage, protect)) {
            return true;
        }
        auto oldest_col = cols.end();
        for (auto it = cols.begin(); it != cols.end(); ++it) {
            if (it->second.get() == protect || it->second->pinned) continue;
            if (oldest_col == cols.end() || it->second->last_use < oldest_col->second->last_use) {
                oldest_col = it;
            }
        }
        auto oldest_rg = sparse_rgs.end();
        for (auto it = sparse_rgs.begin(); it != sparse_rgs.end(); ++it) {
            if (it->second.get() == protect || it->second->pinned) continue;
            if (oldest_rg == sparse_rgs.end() ||
                it->second->last_use < oldest_rg->second->last_use) {
                oldest_rg = it;
            }
        }
        if (oldest_col == cols.end() && oldest_rg == sparse_rgs.end()) {
            return false;
        }
        const bool pick_col =
            (oldest_rg == sparse_rgs.end()) ||
            (oldest_col != cols.end() && oldest_col->second->last_use <= oldest_rg->second->last_use);
        if (pick_col) {
            auto &entry = oldest_col->second;
            used_bytes = (used_bytes >= entry->vram_bytes) ? (used_bytes - entry->vram_bytes) : 0u;
            garbage.push_back(std::move(entry));
            cols.erase(oldest_col);
            ++eviction_count;
            return true;
        }
        auto &slice = oldest_rg->second;
        used_bytes = (used_bytes >= slice->vram_bytes) ? (used_bytes - slice->vram_bytes) : 0u;
        garbage.push_back(std::move(slice));
        sparse_rgs.erase(oldest_rg);
        ++eviction_count;
        return true;
    }

    // Evicts entries until used_bytes + need <= Budget() (or nothing evictable remains).
    // Caller MUST hold mu and MUST destroy `garbage` strictly AFTER unlocking mu.
    void EvictForLocked(size_t need, std::vector<std::shared_ptr<void>> &garbage,
                        const void *protect = nullptr) {
        const size_t limit = Budget();
        while (need > limit || used_bytes > limit - need) {
            if (!EvictOneOldestLocked(garbage, protect)) break;
        }
    }

    UploadClaim BeginColUpload(const TenzzaColKey &key, std::shared_ptr<InFlightUpload> &owned_flight) {
        owned_flight.reset();
        for (;;) {
            std::shared_ptr<InFlightUpload> wait_flight;
            {
                tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
                std::lock_guard<std::mutex> lk(mu);
                auto it = in_flight_.find(key);
                if (it != in_flight_.end()) {
                    wait_flight = it->second;
                } else {
                    auto f = std::make_shared<InFlightUpload>();
                    in_flight_.emplace(key, f);
                    owned_flight = std::move(f);
                    return UploadClaim::kLeader;
                }
            }
            // Wait strictly outside Store().mu, ExecSlotLease, and PinnedSlotLease.
            bool leader_ok = false;
            {
                std::unique_lock<std::mutex> flk(wait_flight->mu);
                wait_flight->cv.wait(flk, [&]() { return wait_flight->done; });
                leader_ok = wait_flight->ok;
            }
            if (leader_ok && Find(key) != nullptr) {
                tenzza::runtime::arena_pool::ArenaPool().RecordSingleFlightCoalesced();
                return UploadClaim::kCoalescedHit;
            }
        }
    }

    void FinishColUpload(const TenzzaColKey &key, const std::shared_ptr<InFlightUpload> &flight,
                         bool ok) {
        if (!flight) return;
        {
            tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
            std::lock_guard<std::mutex> lk(mu);
            auto it = in_flight_.find(key);
            if (it != in_flight_.end() && it->second == flight) {
                in_flight_.erase(it);
            }
        }
        {
            std::lock_guard<std::mutex> flk(flight->mu);
            flight->ok = ok;
            flight->done = true;
        }
        flight->cv.notify_all();
    }

    UploadClaim BeginSparseRgUpload(const SparseRgKey &key,
                                    std::shared_ptr<InFlightUpload> &owned_flight) {
        owned_flight.reset();
        for (;;) {
            std::shared_ptr<InFlightUpload> wait_flight;
            {
                tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
                std::lock_guard<std::mutex> lk(mu);
                auto it = sparse_in_flight_.find(key);
                if (it != sparse_in_flight_.end()) {
                    wait_flight = it->second;
                } else {
                    auto f = std::make_shared<InFlightUpload>();
                    sparse_in_flight_.emplace(key, f);
                    owned_flight = std::move(f);
                    return UploadClaim::kLeader;
                }
            }
            // Wait strictly outside Store().mu, ExecSlotLease, and PinnedSlotLease.
            bool leader_ok = false;
            {
                std::unique_lock<std::mutex> flk(wait_flight->mu);
                wait_flight->cv.wait(flk, [&]() { return wait_flight->done; });
                leader_ok = wait_flight->ok;
            }
            if (leader_ok && FindSparseRg(key) != nullptr) {
                tenzza::runtime::arena_pool::ArenaPool().RecordSingleFlightCoalesced();
                return UploadClaim::kCoalescedHit;
            }
        }
    }

    void FinishSparseRgUpload(const SparseRgKey &key,
                              const std::shared_ptr<InFlightUpload> &flight, bool ok) {
        if (!flight) return;
        {
            tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
            std::lock_guard<std::mutex> lk(mu);
            auto it = sparse_in_flight_.find(key);
            if (it != sparse_in_flight_.end() && it->second == flight) {
                sparse_in_flight_.erase(it);
            }
        }
        {
            std::lock_guard<std::mutex> flk(flight->mu);
            flight->ok = ok;
            flight->done = true;
        }
        flight->cv.notify_all();
    }

    std::shared_ptr<GpuColEntry> Find(const TenzzaColKey &key) {
        tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
        std::lock_guard<std::mutex> lk(mu);
        auto it = cols.find(key);
        if (it == cols.end()) return nullptr;
        it->second->last_use = ++tick;
        return it->second;
    }

    void Insert(const TenzzaColKey &key, std::shared_ptr<GpuColEntry> entry,
                uint64_t compressed_segs_delta = 0) {
        std::vector<std::shared_ptr<void>> garbage;
        {
            tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
            std::lock_guard<std::mutex> lk(mu);
            auto it = cols.find(key);
            bool preserve_pin = false;
            if (it != cols.end()) {
                preserve_pin = it->second && it->second->pinned;
                used_bytes = (used_bytes >= it->second->vram_bytes)
                                 ? (used_bytes - it->second->vram_bytes)
                                 : 0u;
                garbage.push_back(std::move(it->second));
                cols.erase(it);
            }
            EvictForLocked(entry->vram_bytes, garbage);
            if (preserve_pin && PinnedBytesLocked() + entry->vram_bytes <= PinBudgetLocked()) {
                entry->pinned = true;
            }
            entry->last_use = ++tick;
            used_bytes += entry->vram_bytes;
            last_col_layout = static_cast<int32_t>(entry->layout);
            compressed_segs_loaded += compressed_segs_delta;
            cols.emplace(key, std::move(entry));
        }
        // Evicted allocations are freed strictly outside Store().mu.
        garbage.clear();
    }

    std::shared_ptr<GpuSparseRgSlice> FindSparseRg(const SparseRgKey &key) {
        tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
        std::lock_guard<std::mutex> lk(mu);
        auto it = sparse_rgs.find(key);
        if (it == sparse_rgs.end()) return nullptr;
        it->second->last_use = ++tick;
        return it->second;
    }

    void InsertSparseRg(const SparseRgKey &key, std::shared_ptr<GpuSparseRgSlice> slice,
                        uint64_t compressed_segs_delta = 0) {
        std::vector<std::shared_ptr<void>> garbage;
        {
            tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
            std::lock_guard<std::mutex> lk(mu);
            auto it = sparse_rgs.find(key);
            bool preserve_pin = false;
            if (it != sparse_rgs.end()) {
                preserve_pin = it->second && it->second->pinned;
                used_bytes = (used_bytes >= it->second->vram_bytes)
                                 ? (used_bytes - it->second->vram_bytes)
                                 : 0u;
                garbage.push_back(std::move(it->second));
                sparse_rgs.erase(it);
            }
            EvictForLocked(slice->vram_bytes, garbage);
            if (preserve_pin && PinnedBytesLocked() + slice->vram_bytes <= PinBudgetLocked()) {
                slice->pinned = true;
            }
            slice->last_use = ++tick;
            used_bytes += slice->vram_bytes;
            last_col_layout = static_cast<int32_t>(slice->layout);
            compressed_segs_loaded += compressed_segs_delta;
            sparse_rgs.emplace(key, std::move(slice));
        }
        // Evicted allocations are freed strictly outside Store().mu.
        garbage.clear();
    }

    std::shared_ptr<GpuFixedCol> GetLazyFlat(const std::shared_ptr<GpuColEntry> &entry) {
        if (!entry) return nullptr;
        tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
        std::lock_guard<std::mutex> lk(mu);
        if (!entry->fixed_comp || !entry->fixed_comp->lazy_flat) return nullptr;
        entry->last_use = ++tick;
        return entry->fixed_comp->lazy_flat;
    }

    std::shared_ptr<GpuFixedCol> AttachLazyFlat(const TenzzaColKey &key,
                                                const std::shared_ptr<GpuColEntry> &entry,
                                                std::shared_ptr<GpuFixedCol> flat_ptr) {
        if (!entry || !entry->fixed_comp || !flat_ptr) return flat_ptr;
        const size_t flat_bytes = flat_ptr->vram_bytes;
        std::vector<std::shared_ptr<void>> garbage;
        std::shared_ptr<GpuFixedCol> result;
        {
            tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
            std::lock_guard<std::mutex> lk(mu);
            auto it = cols.find(key);
            if (it == cols.end() || it->second != entry) {
                return flat_ptr; // Orphan guard: return ephemerally, zero VRAM leak.
            }
            if (entry->fixed_comp->lazy_flat) {
                result = entry->fixed_comp->lazy_flat;
                entry->last_use = ++tick;
                garbage.push_back(std::move(flat_ptr));
            } else {
                const size_t limit = Budget();
                if (flat_bytes > 0u) {
                    if (tenzza::runtime::IsSpecializationsDisabledEffective() ||
                        (limit > 0u && used_bytes > limit / 2u)) {
                        return flat_ptr; // Do not persist lazy_flat under DS=1 or >50% store usage.
                    }
                    const size_t soft_cap = SoftCacheBudgetLocked();
                    if (flat_bytes > soft_cap || entry->vram_bytes + flat_bytes > limit) {
                        return flat_ptr; // Soft cache cap guard: return ephemerally.
                    }
                    if (entry->pinned && PinnedBytesLocked() + flat_bytes > PinBudgetLocked()) {
                        return flat_ptr; // Preserve strict <= 80% VRAM pin cap.
                    }
                    // Proactively trim older LRU detachable soft lazy_flat caches to stay strictly
                    // within both <= 15% soft cache budget and store budget (never evict base cols).
                    size_t soft_used = SoftCacheBytesLocked();
                    while ((flat_bytes > soft_cap || soft_used > soft_cap - flat_bytes) ||
                           (flat_bytes > limit || used_bytes > limit - flat_bytes)) {
                        size_t trimmed = 0u;
                        if (!TrimOneSoftCacheLocked(garbage, entry.get(), &trimmed,
                                                    /*allow_vnative_weights=*/false)) {
                            break;
                        }
                        soft_used = SoftCacheBytesLocked();
                    }
                    if (flat_bytes > soft_cap || soft_used > soft_cap - flat_bytes ||
                        flat_bytes > limit || used_bytes > limit - flat_bytes) {
                        return flat_ptr;
                    }
                }
                used_bytes += flat_bytes;
                entry->vram_bytes += flat_bytes;
                entry->last_use = ++tick;
                entry->fixed_comp->lazy_flat = std::move(flat_ptr);
                result = entry->fixed_comp->lazy_flat;
            }
        }
        garbage.clear();
        return result;
    }

    // Atomically replaces an existing resident entry ONLY if doing so requires zero evictions
    // of other warm resident columns and preserves pin-budget caps.
    bool TryReplaceWithoutEvict(const TenzzaColKey &key, const std::shared_ptr<GpuColEntry> &expected,
                                std::shared_ptr<GpuColEntry> replacement) {
        if (!expected || !replacement) return false;
        std::vector<std::shared_ptr<void>> garbage;
        bool replaced = false;
        {
            tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
            std::lock_guard<std::mutex> lk(mu);
            auto it = cols.find(key);
            if (it != cols.end() && it->second == expected) {
                const size_t old_bytes = expected->vram_bytes;
                const size_t new_bytes = replacement->vram_bytes;
                const size_t base_used =
                    (used_bytes >= old_bytes) ? (used_bytes - old_bytes) : 0u;
                const size_t limit = Budget();
                const bool fits_budget = (new_bytes <= limit && base_used <= limit - new_bytes);
                bool preserve_pin = expected->pinned;
                if (preserve_pin) {
                    const uint64_t cur_pin = PinnedBytesLocked();
                    const uint64_t base_pin =
                        (cur_pin >= old_bytes) ? (cur_pin - old_bytes) : 0ULL;
                    const uint64_t pin_cap = static_cast<uint64_t>(PinBudgetLocked());
                    if (new_bytes > pin_cap || base_pin > pin_cap - new_bytes) {
                        preserve_pin = false;
                    }
                }
                if (fits_budget && (!expected->pinned || preserve_pin)) {
                    replacement->pinned = preserve_pin;
                    replacement->last_use = ++tick;
                    used_bytes = base_used + new_bytes;
                    last_col_layout = static_cast<int32_t>(replacement->layout);
                    garbage.push_back(std::move(it->second));
                    it->second = std::move(replacement);
                    replaced = true;
                }
            }
        }
        garbage.clear();
        return replaced;
    }

    void GetStorageStats(TenzzaStorageStats *out) {
        if (!out) return;
        tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
        std::lock_guard<std::mutex> lk(mu);
        out->eviction_count = eviction_count;
        out->resident_bytes = static_cast<uint64_t>(used_bytes);
        out->last_col_layout = last_col_layout;
        out->_pad = 0;
        out->compressed_segs_loaded = compressed_segs_loaded;
    }

    uint64_t InvalidateTable(uint64_t table_hash) {
        std::vector<std::shared_ptr<void>> garbage;
        uint64_t freed = 0ULL;
        {
            tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
            std::lock_guard<std::mutex> lk(mu);
            for (auto &kv : in_flight_) {
                if (kv.first.table_hash == table_hash) kv.second->invalidated = true;
            }
            for (auto it = cols.begin(); it != cols.end();) {
                if (it->first.table_hash == table_hash) {
                    const size_t b = it->second ? it->second->vram_bytes : 0u;
                    used_bytes = (b <= used_bytes) ? (used_bytes - b) : 0u;
                    freed += static_cast<uint64_t>(b);
                    ++eviction_count;
                    garbage.push_back(std::move(it->second));
                    it = cols.erase(it);
                } else {
                    ++it;
                }
            }
            for (auto it = sparse_rgs.begin(); it != sparse_rgs.end();) {
                if (it->first.table_hash == table_hash) {
                    const size_t b = it->second ? it->second->vram_bytes : 0u;
                    used_bytes = (b <= used_bytes) ? (used_bytes - b) : 0u;
                    freed += static_cast<uint64_t>(b);
                    ++eviction_count;
                    garbage.push_back(std::move(it->second));
                    it = sparse_rgs.erase(it);
                } else {
                    ++it;
                }
            }
        }
        // Destroy GPU allocations strictly outside Store().mu.
        garbage.clear();
        return freed;
    }

    uint64_t EvictToFree(uint64_t target_free_bytes) {
        std::vector<std::shared_ptr<void>> garbage;
        uint64_t freed = 0ULL;
        {
            tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
            std::lock_guard<std::mutex> lk(mu);
            while (freed < target_free_bytes && (!cols.empty() || !sparse_rgs.empty())) {
                // Shed detachable soft lazy_flat caches first (base column remains 100% resident
                // in VRAM; increments soft_cache_trim_count, NOT eviction_count).
                size_t soft_freed = 0u;
                if (TrimOneSoftCacheLocked(garbage, nullptr, &soft_freed)) {
                    freed += static_cast<uint64_t>(soft_freed);
                    continue;
                }
                bool found_col = false;
                bool found_rg = false;
                auto best_col = cols.end();
                auto best_rg = sparse_rgs.end();
                // Prefer unpinned entries (use_count() == 1) so VRAM is reclaimed immediately.
                // Explicitly pinned columns/slices are never evicted by LRU or OOM eviction
                // (only explicit unpin, DML InvalidateTable, or Clear releases them).
                for (int pass = 0; pass < 2 && !found_col && !found_rg; ++pass) {
                    const bool idle_only = (pass == 0);
                    uint64_t best_tick = std::numeric_limits<uint64_t>::max();
                    for (auto it = cols.begin(); it != cols.end(); ++it) {
                        if (!it->second || it->second->pinned) continue;
                        if (idle_only && it->second.use_count() > 1) continue;
                        if (it->second->last_use < best_tick) {
                            best_tick = it->second->last_use;
                            best_col = it;
                            found_col = true;
                        }
                    }
                    for (auto it = sparse_rgs.begin(); it != sparse_rgs.end(); ++it) {
                        if (!it->second || it->second->pinned) continue;
                        if (idle_only && it->second.use_count() > 1) continue;
                        if (it->second->last_use < best_tick) {
                            best_tick = it->second->last_use;
                            best_rg = it;
                            found_rg = true;
                            found_col = false;
                        }
                    }
                }
                if (found_col) {
                    const size_t b = best_col->second ? best_col->second->vram_bytes : 0u;
                    used_bytes = (b <= used_bytes) ? (used_bytes - b) : 0u;
                    freed += static_cast<uint64_t>(b);
                    ++eviction_count;
                    garbage.push_back(std::move(best_col->second));
                    cols.erase(best_col);
                } else if (found_rg) {
                    const size_t b = best_rg->second ? best_rg->second->vram_bytes : 0u;
                    used_bytes = (b <= used_bytes) ? (used_bytes - b) : 0u;
                    freed += static_cast<uint64_t>(b);
                    ++eviction_count;
                    garbage.push_back(std::move(best_rg->second));
                    sparse_rgs.erase(best_rg);
                } else {
                    break;
                }
            }
        }
        garbage.clear();
        return freed;
    }

    size_t PinBudgetLocked() {
        size_t cap = (Budget() * 4u) / 5u; // Strict <= 80% of unified VRAM store budget.
        if (const char *env = std::getenv("TENZZA_GPU_PIN_BUDGET_BYTES")) {
            char *endp = nullptr;
            const uint64_t v = std::strtoull(env, &endp, 10);
            if (endp != env && v > 0ULL) {
                cap = std::min<size_t>(cap, static_cast<size_t>(v));
            }
        }
        return cap;
    }

    uint64_t PinnedBytesLocked() const {
        uint64_t total = 0ULL;
        for (const auto &kv : cols) {
            if (kv.second && kv.second->pinned) {
                total += static_cast<uint64_t>(kv.second->vram_bytes);
            }
        }
        for (const auto &kv : sparse_rgs) {
            if (kv.second && kv.second->pinned) {
                total += static_cast<uint64_t>(kv.second->vram_bytes);
            }
        }
        return total;
    }

    uint64_t PinnedBytes() {
        tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
        std::lock_guard<std::mutex> lk(mu);
        return PinnedBytesLocked();
    }

    int SetTablePinned(uint64_t table_hash, const uint32_t *col_ids, uint32_t num_cols,
                       bool pin_flag, uint64_t *pinned_bytes_out) {
        auto matches_col = [&](uint32_t cidx) -> bool {
            if (!col_ids || num_cols == 0u) return true;
            for (uint32_t i = 0u; i < num_cols; ++i) {
                if (col_ids[i] == cidx) return true;
            }
            return false;
        };
        tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
        std::lock_guard<std::mutex> lk(mu);
        const uint64_t cur_pinned = PinnedBytesLocked();
        if (pin_flag) {
            const uint64_t cap = static_cast<uint64_t>(PinBudgetLocked());
            uint64_t add_bytes = 0ULL;
            for (auto &kv : cols) {
                if (kv.first.table_hash == table_hash && matches_col(kv.first.col_idx) &&
                    kv.second && !kv.second->pinned) {
                    add_bytes += static_cast<uint64_t>(kv.second->vram_bytes);
                }
            }
            for (auto &kv : sparse_rgs) {
                if (kv.first.table_hash == table_hash && matches_col(kv.first.col_idx) &&
                    kv.second && !kv.second->pinned) {
                    add_bytes += static_cast<uint64_t>(kv.second->vram_bytes);
                }
            }
            if (add_bytes > cap || cur_pinned > cap - add_bytes) {
                if (pinned_bytes_out) *pinned_bytes_out = cur_pinned;
                return -2;
            }
            for (auto &kv : cols) {
                if (kv.first.table_hash == table_hash && matches_col(kv.first.col_idx) &&
                    kv.second) {
                    kv.second->pinned = true;
                    kv.second->last_use = ++tick;
                }
            }
            for (auto &kv : sparse_rgs) {
                if (kv.first.table_hash == table_hash && matches_col(kv.first.col_idx) &&
                    kv.second) {
                    kv.second->pinned = true;
                    kv.second->last_use = ++tick;
                }
            }
            if (pinned_bytes_out) *pinned_bytes_out = PinnedBytesLocked();
            return 0;
        }
        for (auto &kv : cols) {
            if (kv.first.table_hash == table_hash && matches_col(kv.first.col_idx) && kv.second) {
                kv.second->pinned = false;
            }
        }
        for (auto &kv : sparse_rgs) {
            if (kv.first.table_hash == table_hash && matches_col(kv.first.col_idx) && kv.second) {
                kv.second->pinned = false;
            }
        }
        if (pinned_bytes_out) *pinned_bytes_out = PinnedBytesLocked();
        return 0;
    }

    void Clear() {
        std::vector<std::shared_ptr<void>> garbage;
        {
            tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
            std::lock_guard<std::mutex> lk(mu);
            for (auto &kv : in_flight_) kv.second->invalidated = true;
            garbage.reserve(cols.size() + sparse_rgs.size());
            for (auto &kv : cols) garbage.push_back(std::move(kv.second));
            for (auto &kv : sparse_rgs) garbage.push_back(std::move(kv.second));
            cols.clear();
            sparse_rgs.clear();
            used_bytes = 0;
            last_col_layout = TENZZA_COL_ABSENT;
            compressed_segs_loaded = 0;
        }
        // Destroy GPU allocations strictly outside Store().mu.
        garbage.clear();
    }
};

// Shared singleton accessors & primitives implemented in column_store_registry.hip
GpuStoreManager &Store();
void DrainIdleScratchPools();
void DrainAllIdleScratchPools(int device_id = 0);
void TrimIdlePoolsIfStoreWouldEvict(size_t incoming_bytes);
void EvictStoreForBudgetOutsideLock(size_t incoming_bytes);
uint64_t CachedDevice0TotalVramBytes();
void EnsureVramHeadroomOutsideLock(size_t incoming_bytes, uint64_t raw_reserve,
                                   const void *protect = nullptr);
void EnsureColdUploadVramHeadroom(size_t incoming_bytes);
void MaybeDrainIdleFastPoolAfterColdUpload();
void DrainLocalDictScratchPool();
bool WarmScratchArena(int device_id = 0);
void LaunchExclusiveScanU32(const uint32_t *d_lens, uint32_t *d_ends,
                            uint32_t *d_tmp, uint32_t n, hipStream_t stream);

// Streaming GPU Global Dictionary Builder (engine/storage/column_store_dict_builder.hip)
void *DictBuilderCreate(TenzzaColKey key, uint64_t total_rows);
int DictBuilderPushDictSeg(void *raw,
                           const uint8_t *dict_bytes, uint32_t dict_nbytes,
                           const uint32_t *dict_ends, uint32_t num_entries,
                           const uint32_t *row_seg_codes, uint32_t seg_start_row,
                           uint32_t seg_rows, uint32_t empty_code);
int DictBuilderPushFsstSeg(void *raw,
                           const uint8_t *cbytes, uint32_t cbytes_len,
                           const uint32_t *coffs, const uint32_t *clens,
                           const uint32_t *abs_row_ids, uint32_t num_ne_rows,
                           const uint64_t sym_table[256], const uint8_t sym_len[256]);
int DictBuilderPushFlatRows(void *raw,
                            const uint8_t *bytes, uint32_t nbytes,
                            const uint32_t *ends, const uint32_t *abs_row_ids,
                            uint32_t num_ne_rows);
int DictBuilderMarkNulls(void *raw,
                         const uint32_t *null_row_ids, uint32_t num_nulls,
                         uint64_t empty_rows_delta);
int DictBuilderFinish(void *raw);
void DictBuilderDestroy(void *raw);

struct ColUploadFlightGuard {
    TenzzaColKey key{};
    std::shared_ptr<InFlightUpload> flight;
    bool committed = false;

    explicit ColUploadFlightGuard(TenzzaColKey k) : key(k) {}
    ~ColUploadFlightGuard() {
        if (flight) {
            Store().FinishColUpload(key, flight, committed);
        }
    }
    ColUploadFlightGuard(const ColUploadFlightGuard &) = delete;
    ColUploadFlightGuard &operator=(const ColUploadFlightGuard &) = delete;

    UploadClaim Begin() { return Store().BeginColUpload(key, flight); }
    void MarkSuccess() { committed = true; }
};

struct SparseRgUploadFlightGuard {
    SparseRgKey key{};
    std::shared_ptr<InFlightUpload> flight;
    bool committed = false;

    explicit SparseRgUploadFlightGuard(SparseRgKey k) : key(k) {}
    ~SparseRgUploadFlightGuard() {
        if (flight) {
            Store().FinishSparseRgUpload(key, flight, committed);
        }
    }
    SparseRgUploadFlightGuard(const SparseRgUploadFlightGuard &) = delete;
    SparseRgUploadFlightGuard &operator=(const SparseRgUploadFlightGuard &) = delete;

    UploadClaim Begin() { return Store().BeginSparseRgUpload(key, flight); }
    void MarkSuccess() { committed = true; }
};

// Allocates device memory with lock-free LRU eviction (hipFree runs strictly outside Store().mu).
// Drains idle scratch/query pools BEFORE touching warm resident store columns on OOM.
template <class T>
inline bool StoreAllocWithEvict(T **dst, size_t bytes, const void *protect = nullptr) {
    if (hipMalloc(dst, bytes) == hipSuccess) return true;
    (void)hipGetLastError();
    DrainAllIdleScratchPools(0);
    if (hipMalloc(dst, bytes) == hipSuccess) return true;
    (void)hipGetLastError();
    for (;;) {
        std::vector<std::shared_ptr<void>> garbage;
        {
            tenzza::runtime::lock_order::ScopedLockLevel lock_guard(tenzza::runtime::lock_order::kStoreMu);
            std::lock_guard<std::mutex> lk(Store().mu);
            if (!Store().EvictOneOldestLocked(garbage, protect)) break;
        }
        garbage.clear();
        if (hipMalloc(dst, bytes) == hipSuccess) return true;
        (void)hipGetLastError();
    }
    return false;
}

// General grouped fixed multi-agg implementation (engine/ops/agg/agg_res_fixed_host.hip)
int ResGroupedFixedMultiAgg(
    uint64_t table_hash, uint64_t row_count,
    const TenzzaResAggFilter *filters, int num_filters,
    const TenzzaResAggKey *keys, int num_keys,
    const TenzzaResAggSpec *aggs, int num_aggs,
    int64_t *out_keys, uint8_t *out_key_nulls,
    uint64_t *out_agg_lo, int64_t *out_agg_hi, int64_t *out_agg_cnt,
    int max_out, int *out_num_groups);

// Native compressed fixed column engine (engine/storage/fixed_comp_upload.hip)
int StoreUploadFixedComp(TenzzaColKey key, const TenzzaFixedCompSegInput *segs, uint32_t num_segs,
                         uint64_t total_rows, int32_t src_width_bytes, int32_t is_signed,
                         int32_t has_null);
uint8_t FixedCompAutoNarrowWidth(const GpuFixedCompCol &col);
bool ShouldUseFixedCompTileStreaming(const GpuFixedCompCol &col);
int UnpackFixedCompTile(const GpuFixedCompCol &col, uint64_t tile_start, uint32_t tile_rows,
                        uint8_t dst_width, void *d_dst_data, uint8_t *d_dst_valid,
                        hipStream_t stream);
std::shared_ptr<GpuFixedCol> EnsureFixedCompFlat(const TenzzaColKey &key,
                                                 const std::shared_ptr<GpuColEntry> &entry,
                                                 hipStream_t stream = nullptr);
int FixedCompDistinctI64(const std::shared_ptr<GpuColEntry> &entry, uint64_t *distinct_out);
int FixedCompCountTopN(const std::shared_ptr<GpuColEntry> &entry, int32_t has_filter_ne,
                       int64_t filter_ne_val, unsigned window, FixedCountRow *out,
                       unsigned *written);

inline std::shared_ptr<GpuFixedCol> ResolveFixedColView(
    TenzzaColKey key, const std::shared_ptr<GpuColEntry> &entry, hipStream_t stream = nullptr) {
    if (!entry) return nullptr;
    if (entry->layout == TENZZA_COL_FIXED && entry->fixed) return entry->fixed;
    if (entry->layout == TENZZA_COL_FIXED_COMP && entry->fixed_comp) {
        return EnsureFixedCompFlat(key, entry, stream);
    }
    return nullptr;
}

// Native compressed VARCHAR engine (engine/storage/varchar_native_upload.hip)
std::shared_ptr<GpuVarcharNativeCompCol> BuildVarcharNativeCompCol(
    const TenzzaVarcharNativeSegInput *segs, uint32_t num_segs,
    uint64_t total_rows, int32_t has_null, uint64_t &compressed_segs_out);
int StoreUploadVarcharNativeComp(TenzzaColKey key, const TenzzaVarcharNativeSegInput *segs,
                                 uint32_t num_segs, uint64_t total_rows, int32_t has_null);

// Shared device view & helpers for reading TENZZA_COL_VARCHAR_NATIVE_COMP rows across operators.
struct VNativeColView {
    const VarcharNativeSegDesc *d_segs = nullptr;
    const uint8_t *d_packed = nullptr;
    const uint32_t *d_idx = nullptr;
    const uint8_t *d_bytes = nullptr;
    const uint32_t *d_fsst_coffs = nullptr;
    const uint32_t *d_fsst_clens = nullptr;
    const uint64_t *d_fsst_syms = nullptr;
    const uint8_t *d_fsst_slens = nullptr;
    const uint64_t *d_valid_bits = nullptr;
    uint32_t num_segs = 0u;
    uint32_t _pad = 0u;
};

inline VNativeColView MakeVNativeColView(const GpuVarcharNativeCompCol &col) {
    VNativeColView v{};
    v.d_segs = col.d_segs;
    v.d_packed = col.d_packed;
    v.d_idx = col.d_idx;
    v.d_bytes = col.d_bytes;
    v.d_fsst_coffs = col.d_fsst_coffs;
    v.d_fsst_clens = col.d_fsst_clens;
    v.d_fsst_syms = col.d_fsst_syms;
    v.d_fsst_slens = col.d_fsst_slens;
    v.d_valid_bits = col.d_valid_bits;
    v.num_segs = col.num_segs;
    return v;
}

__device__ __forceinline__ uint32_t FindVNativeSegDev(const VNativeColView &v, uint64_t abs_row,
                                                      uint32_t &row_in_seg_out) {
    uint32_t lo = 0u;
    uint32_t hi = v.num_segs;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        const uint64_t rs = v.d_segs[mid].row_start;
        if (abs_row < rs) {
            hi = mid;
        } else if (abs_row >= rs + static_cast<uint64_t>(v.d_segs[mid].row_count)) {
            lo = mid + 1u;
        } else {
            row_in_seg_out = static_cast<uint32_t>(abs_row - rs);
            return mid;
        }
    }
    row_in_seg_out = 0u;
    return 0xFFFFFFFFu;
}

__device__ __forceinline__ VarcharNativeRowSpan ReadVNativeSegRowDev(
    const VNativeColView &v, uint32_t seg_idx, uint32_t row_in_seg,
    const uint64_t *&sym_out, const uint8_t *&slen_out) {
    sym_out = nullptr;
    slen_out = nullptr;
    const VarcharNativeSegDesc &seg = v.d_segs[seg_idx];
    if ((seg.encoding == TENZZA_VNATIVE_SEG_FSST ||
         seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST) &&
        seg.has_symtable) {
        const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
        sym_out = v.d_fsst_syms + fbase;
        slen_out = v.d_fsst_slens + fbase;
    }
    const uint64_t *vwords =
        (seg.valid_kind == TENZZA_VALID_BITMASK && v.d_valid_bits)
            ? (v.d_valid_bits + (seg.valid_off >> 3u))
            : nullptr;
    return VarcharNativeReadBackwards(
        seg.encoding, seg.bit_width, seg.has_symtable, seg.valid_kind, seg.num_entries,
        seg.empty_code, seg.bytes_len,
        v.d_packed ? (v.d_packed + seg.packed_off) : nullptr,
        v.d_idx ? (v.d_idx + seg.idx_off) : nullptr,
        v.d_bytes ? (v.d_bytes + seg.bytes_off) : nullptr,
        (seg.encoding == TENZZA_VNATIVE_SEG_FSST && v.d_fsst_coffs)
            ? (v.d_fsst_coffs + seg.fsst_row_off)
            : nullptr,
        (seg.encoding == TENZZA_VNATIVE_SEG_FSST && v.d_fsst_clens)
            ? (v.d_fsst_clens + seg.fsst_row_off)
            : nullptr,
        vwords, row_in_seg);
}

__device__ __forceinline__ VarcharNativeRowSpan ReadVNativeAbsRowDev(
    const VNativeColView &v, uint64_t abs_row,
    const uint64_t *&sym_out, const uint8_t *&slen_out) {
    uint32_t r_in_seg = 0u;
    const uint32_t seg_idx = FindVNativeSegDev(v, abs_row, r_in_seg);
    if (seg_idx == 0xFFFFFFFFu) {
        sym_out = nullptr;
        slen_out = nullptr;
        VarcharNativeRowSpan nul{};
        nul.is_null = 1u;
        return nul;
    }
    return ReadVNativeSegRowDev(v, seg_idx, r_in_seg, sym_out, slen_out);
}

__device__ __forceinline__ uint32_t VNativeRowDecodedLenDev(const VarcharNativeRowSpan &sp,
                                                            const uint8_t *slen) {
    if (sp.is_null || sp.len == 0u) return 0u;
    if (!sp.is_fsst) return sp.len;
    return FsstMeasureLen(sp.ptr, 0u, sp.len, slen);
}

__device__ __forceinline__ uint64_t VNativeRowHash64Dev(const VarcharNativeRowSpan &sp,
                                                        const uint64_t *sym,
                                                        const uint8_t *slen) {
    if (sp.is_null) return 0x9E3779B97F4A7C15ULL;
    if (sp.len == 0u) return 0xBF58476D1CE4E5B9ULL;
    if (!sp.is_fsst) return HashBytes64(sp.ptr, 0u, sp.len);
    return FsstHashBytes64(sp.ptr, 0u, sp.len, sym, slen);
}

__device__ __forceinline__ bool VNativeSpansEqualDev(const VarcharNativeRowSpan &a,
                                                     const uint64_t *sym_a, const uint8_t *slen_a,
                                                     const VarcharNativeRowSpan &b,
                                                     const uint64_t *sym_b, const uint8_t *slen_b) {
    if (a.is_null != b.is_null) return false;
    if (a.is_null) return true;
    if (!a.is_fsst && !b.is_fsst) {
        return a.len == b.len && (a.len == 0u || BytesEqUnaligned(a.ptr, b.ptr, a.len));
    }
    if (a.is_fsst && !b.is_fsst) {
        return FsstEqualsFlat(a.ptr, 0u, a.len, sym_a, slen_a, b.ptr, b.len);
    }
    if (!a.is_fsst && b.is_fsst) {
        return FsstEqualsFlat(b.ptr, 0u, b.len, sym_b, slen_b, a.ptr, a.len);
    }
    return FsstCompareFsst(a.ptr, 0u, a.len, sym_a, slen_a, b.ptr, 0u, b.len, sym_b, slen_b) == 0;
}

__device__ __forceinline__ bool VNativeSpanContainsDev(const VarcharNativeRowSpan &sp,
                                                       const uint64_t *sym, const uint8_t *slen,
                                                       const uint64_t *char_mask, int pat_len,
                                                       int negate) {
    if (sp.is_null) return false; // SQL NULL LIKE/NOT LIKE -> UNKNOWN (filtered out)
    if (pat_len <= 0) return negate == 0;
    uint32_t matched = 0u;
    if (sp.len > 0u) {
        if (sp.is_fsst) {
            matched = FsstContainsRegOnly(sp.ptr, 0u, sp.len, sym, slen, char_mask, pat_len);
        } else {
            matched = ContainsShiftAndSpan(sp.ptr, sp.len, char_mask, pat_len);
        }
    }
    return negate ? (matched == 0u) : (matched != 0u);
}

__device__ __forceinline__ uint32_t VNativeRowCopyBytesDev(const VarcharNativeRowSpan &sp,
                                                           const uint64_t *sym,
                                                           const uint8_t *slen,
                                                           uint8_t *dst, uint32_t dst_off) {
    if (sp.is_null || sp.len == 0u) return 0u;
    if (!sp.is_fsst) {
        for (uint32_t i = 0u; i < sp.len; ++i) dst[dst_off + i] = sp.ptr[i];
        return sp.len;
    }
    return FsstDecompressTo(sp.ptr, 0u, sp.len, sym, slen, dst, dst_off);
}

// 7 bytes x 9 bits = 63-bit big-endian lexicographical key at `byte_off` (bit 63 == 0).
// End-of-string encodes as 0; byte b encodes as (b + 1) in [1..256], so shorter prefixes and
// embedded NUL bytes compare bit-for-bit identically to unsigned byte lexicographical order.
__device__ __forceinline__ uint64_t PackLex7x9Flat(const uint8_t *p, uint32_t len,
                                                   uint32_t byte_off) {
    uint64_t key = 0ULL;
    for (uint32_t j = 0u; j < 7u; ++j) {
        const uint32_t pos = byte_off + j;
        const uint64_t code = (pos < len) ? (static_cast<uint64_t>(p[pos]) + 1ULL) : 0ULL;
        key = (key << 9u) | code;
    }
    return key;
}

__device__ __forceinline__ uint64_t PackLex7x9Fsst(const uint8_t *cbytes, uint32_t clen,
                                                   const uint64_t *sym, const uint8_t *slen,
                                                   uint32_t byte_off) {
    uint64_t key = 0ULL;
    uint32_t filled = 0u;
    uint32_t pos = 0u;
    const uint32_t stop = byte_off + 7u;
    for (uint32_t i = 0u; i < clen && pos < stop;) {
        const uint8_t c = cbytes[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                if (pos >= byte_off) {
                    key = (key << 9u) | (static_cast<uint64_t>(cbytes[i + 1u]) + 1ULL);
                    ++filled;
                }
                ++pos;
            }
            i += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            if (pos + L <= byte_off) {
                pos += L;
            } else {
                uint64_t w = sym[c];
                for (uint32_t k = 0u; k < L && pos < stop; ++k) {
                    if (pos >= byte_off) {
                        key = (key << 9u) | (static_cast<uint64_t>(w & 0xFFu) + 1ULL);
                        ++filled;
                    }
                    w >>= 8u;
                    ++pos;
                }
            }
            i += 1u;
        }
    }
    if (filled < 7u) {
        key <<= (9u * (7u - filled));
    }
    return key;
}

__device__ __forceinline__ uint64_t VNativePackLex7x9Dev(const VarcharNativeRowSpan &sp,
                                                         const uint64_t *sym,
                                                         const uint8_t *slen,
                                                         uint32_t byte_off) {
    if (sp.is_null || sp.len == 0u) return 0ULL;
    if (!sp.is_fsst) return PackLex7x9Flat(sp.ptr, sp.len, byte_off);
    return PackLex7x9Fsst(sp.ptr, sp.len, sym, slen, byte_off);
}

// Unified device reader supporting BOTH TENZZA_COL_VARCHAR_NATIVE_COMP and TENZZA_COL_VARCHAR_DICT.
struct FlexStrColDev {
    int32_t kind = 0; // 0 = empty/none, 1 = TENZZA_COL_VARCHAR_NATIVE_COMP, 2 = TENZZA_COL_VARCHAR_DICT
    uint32_t dict_num_unique = 0u;
    VNativeColView vn{};
    const uint32_t *d_dict_codes = nullptr;
    const uint8_t *d_dict_bytes = nullptr;
    const uint32_t *d_dict_off = nullptr;
    const uint32_t *d_dict_len = nullptr;
    const int32_t *d_row_ids = nullptr;
    uint8_t allow_null_sentinel = 0u;
    uint8_t _pad_idx[7]{};
};

inline FlexStrColDev MakeFlexStrColDev(const GpuColEntry *e,
                                       const TenzzaColumnView *view = nullptr) {
    FlexStrColDev f{};
    if (!e) return f;
    if (e->layout == TENZZA_COL_VARCHAR_NATIVE_COMP && e->vnative) {
        f.kind = 1;
        f.vn = MakeVNativeColView(*e->vnative);
    } else if (e->layout == TENZZA_COL_VARCHAR_DICT && e->vdict && e->vdict->d_row_codes) {
        f.kind = 2;
        f.dict_num_unique = e->vdict->num_unique;
        f.d_dict_codes = e->vdict->d_row_codes;
        f.d_dict_bytes = e->vdict->d_dict_bytes;
        f.d_dict_off = e->vdict->d_dict_off;
        f.d_dict_len = e->vdict->d_dict_len;
    }
    if (view != nullptr) {
        f.d_row_ids = view->d_indexed_row_ids;
        f.allow_null_sentinel = view->indexed_allow_null_sentinel;
    }
    return f;
}

inline FlexStrColDev MakeFlexStrColFromVNative(const GpuVarcharNativeCompCol *vn,
                                               const TenzzaColumnView *view = nullptr) {
    FlexStrColDev f{};
    if (vn) {
        f.kind = 1;
        f.vn = MakeVNativeColView(*vn);
    }
    if (view != nullptr) {
        f.d_row_ids = view->d_indexed_row_ids;
        f.allow_null_sentinel = view->indexed_allow_null_sentinel;
    }
    return f;
}

__device__ __forceinline__ VarcharNativeRowSpan ReadFlexStrRowDev(
    const FlexStrColDev &col, uint64_t row_id,
    const uint64_t *&sym_out, const uint8_t *&slen_out) {
    sym_out = nullptr;
    slen_out = nullptr;
    if (col.d_row_ids != nullptr) {
        const int32_t mapped = col.d_row_ids[row_id];
        if (mapped < 0) {
            VarcharNativeRowSpan out{};
            out.is_null = 1u;
            return out;
        }
        row_id = static_cast<uint64_t>(mapped);
    }
    if (col.kind == 1) {
        return ReadVNativeAbsRowDev(col.vn, row_id, sym_out, slen_out);
    }
    VarcharNativeRowSpan out{};
    if (col.kind == 2 && col.d_dict_codes) {
        const uint32_t code = col.d_dict_codes[row_id];
        if (code == 0xFFFFFFFFu) {
            out.is_null = 1u;
            return out;
        }
        if (code == 0u || code > col.dict_num_unique) {
            return out; // empty string ""
        }
        out.len = col.d_dict_len[code];
        out.ptr = (out.len > 0u) ? (col.d_dict_bytes + col.d_dict_off[code]) : nullptr;
        return out;
    }
    out.is_null = 1u;
    return out;
}

} // namespace tenzza::storage::internal
