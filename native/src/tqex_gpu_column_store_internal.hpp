// SPDX-License-Identifier: Apache-2.0
// Internal shared structures & device helpers for GPU Resident Column Store operators.
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero LibTorch).
#pragma once

#include "tqex_gpu_column_store_c_api.h"
#include "tqex_tl_tcr_generated.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace tqex_gpu_store_internal {

using namespace tqex_gpu_store;
using namespace tqex_tcr_fused;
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
    if (tr == RES_TR_IDENTITY) return v;
    // DuckDB TIMESTAMP is signed int64 microseconds since 1970-01-01 00:00:00.
    constexpr int64_t kUsPerMin = 60000000LL;
    if (tr == RES_TR_EXTRACT_MINUTE_US) {
        int64_t mins = (v >= 0) ? (v / kUsPerMin) : -(((-v) + kUsPerMin - 1LL) / kUsPerMin);
        int64_t m = mins % 60LL;
        return (m < 0) ? (m + 60LL) : m;
    }
    if (tr == RES_TR_DATE_TRUNC_MINUTE_US) {
        int64_t mins = (v >= 0) ? (v / kUsPerMin) : -(((-v) + kUsPerMin - 1LL) / kUsPerMin);
        return mins * kUsPerMin;
    }
    return v;
}

__device__ __forceinline__ bool EvalPredValDev(int64_t v, int32_t op, int32_t in_count,
                                               const int64_t vals[8]) {
    switch (op) {
    case RP_EQ: return v == vals[0];
    case RP_NE: return v != vals[0];
    case RP_LT: return v < vals[0];
    case RP_LE: return v <= vals[0];
    case RP_GT: return v > vals[0];
    case RP_GE: return v >= vals[0];
    case RP_IN:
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

// Reusable Zero-Malloc GPU Scratch Arena
struct GpuScratchArena {
    std::mutex mu;
    uint8_t *d_base = nullptr;
    size_t d_cap = 0;
    uint8_t *h_meta = nullptr;
    size_t h_meta_cap = 0;
    hipStream_t stream = nullptr;

    bool Ensure(size_t need_bytes) {
        int dev = -1;
        if (hipGetDevice(&dev) != hipSuccess || dev != 0) {
            if (hipSetDevice(0) != hipSuccess) return false;
        }
        if (!stream) {
            if (hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) != hipSuccess) return false;
        }
        if (!h_meta) {
            const size_t msz = 8ULL << 20;
            if (hipHostMalloc(&h_meta, msz) != hipSuccess) {
                (void)hipGetLastError();
                return false;
            }
            h_meta_cap = msz;
        }
        if (need_bytes > d_cap) {
            size_t target = (need_bytes + (64ULL << 20) - 1u) & ~((64ULL << 20) - 1u);
            if (d_base) {
                (void)hipStreamSynchronize(stream);
                (void)hipFree(d_base);
                d_base = nullptr;
                d_cap = 0;
            }
            if (hipMalloc(&d_base, target) != hipSuccess) {
                (void)hipGetLastError();
                if (hipMalloc(&d_base, need_bytes) != hipSuccess) {
                    (void)hipGetLastError();
                    return false;
                }
                target = need_bytes;
            }
            d_cap = target;
        }
        return true;
    }
};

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
    size_t operator()(const ColKey &k) const noexcept {
        uint64_t h = k.table_hash ^ (k.row_count * 0x9E3779B97F4A7C15ULL) ^
                     (uint64_t(k.col_idx) * 0xBF58476D1CE4E5B9ULL);
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ULL;
        return static_cast<size_t>(h ^ (h >> 31));
    }
};

struct ColKeyEq {
    bool operator()(const ColKey &a, const ColKey &b) const noexcept {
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

struct GpuColEntry {
    ColLayout layout = COL_ABSENT;
    uint64_t last_use = 0;
    size_t vram_bytes = 0;
    std::shared_ptr<GpuFixedCol> fixed;
    std::shared_ptr<GpuVarcharFlatCol> vflat;
    std::shared_ptr<GpuVarcharCompCol> vcomp;
    std::shared_ptr<GpuVarcharDictCol> vdict;
};

struct GpuStoreManager {
    std::mutex mu;
    std::unordered_map<ColKey, std::shared_ptr<GpuColEntry>, ColKeyHash, ColKeyEq> cols;
    uint64_t tick = 0;
    size_t used_bytes = 0;
    size_t budget_bytes = 0;

    size_t Budget() {
        if (budget_bytes > 0) return budget_bytes;
        if (const char *env = std::getenv("TQEX_GPU_STORE_BUDGET_BYTES")) {
            const uint64_t v = std::strtoull(env, nullptr, 10);
            if (v >= (256ULL << 20)) {
                budget_bytes = static_cast<size_t>(v);
                return budget_bytes;
            }
        }
        size_t free_b = 0, total_b = 0;
        if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b > 0) {
            const size_t reserve = (total_b >= (16ULL << 30)) ? (7ULL << 30) : (total_b / 3u);
            budget_bytes = (total_b > reserve) ? (total_b - reserve) : (total_b / 2u);
        } else {
            budget_bytes = 12ULL << 30;
        }
        return budget_bytes;
    }

    void EvictFor(size_t need) {
        const size_t limit = Budget();
        while (used_bytes + need > limit && !cols.empty()) {
            auto oldest = cols.end();
            for (auto it = cols.begin(); it != cols.end(); ++it) {
                if (oldest == cols.end() || it->second->last_use < oldest->second->last_use) {
                    oldest = it;
                }
            }
            if (oldest == cols.end()) break;
            used_bytes = (used_bytes >= oldest->second->vram_bytes)
                             ? (used_bytes - oldest->second->vram_bytes)
                             : 0u;
            cols.erase(oldest);
        }
    }

    std::shared_ptr<GpuColEntry> Find(const ColKey &key) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = cols.find(key);
        if (it == cols.end()) return nullptr;
        it->second->last_use = ++tick;
        return it->second;
    }

    void Insert(const ColKey &key, std::shared_ptr<GpuColEntry> entry) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = cols.find(key);
        if (it != cols.end()) {
            used_bytes = (used_bytes >= it->second->vram_bytes)
                             ? (used_bytes - it->second->vram_bytes)
                             : 0u;
            cols.erase(it);
        }
        EvictFor(entry->vram_bytes);
        entry->last_use = ++tick;
        used_bytes += entry->vram_bytes;
        cols.emplace(key, std::move(entry));
    }

    void Clear() {
        std::lock_guard<std::mutex> lk(mu);
        cols.clear();
        used_bytes = 0;
    }
};

// Shared singleton accessors & primitives implemented in tqex_gpu_column_store.hip
GpuScratchArena &Scratch();
GpuStoreManager &Store();
void LaunchExclusiveScanU32(const uint32_t *d_lens, uint32_t *d_ends,
                            uint32_t *d_tmp, uint32_t n, hipStream_t stream);

// Grouped distinct & pair heavy-hitter implementations (native/src/tqex_gpu_grouped_distinct_pair.hip)
int ResFixedGroupedDistinctI64(uint64_t table_hash, uint64_t row_count,
                               uint32_t key_col_idx, uint32_t distinct_col_idx,
                               uint32_t sum_col_idx, uint32_t avg_col_idx,
                               int32_t order_by_count_star, unsigned window,
                               ResIntDistinctRow *out, unsigned *written);
int ResPairHeavyAgg(uint64_t table_hash, uint64_t row_count,
                    uint32_t key0_col_idx, uint32_t key1_col_idx,
                    uint32_t sum_col_idx, uint32_t avg_col_idx,
                    uint32_t filter_str_col_idx, unsigned window,
                    ResPairAggRow *out, unsigned *written);

// String & composite grouped aggregation implementations (native/src/tqex_gpu_string_grouped_agg.hip)
int ResCompositeStrCountTopN(uint64_t table_hash, uint64_t row_count,
                             uint32_t str_col_idx, int32_t filter_str_nonempty,
                             uint32_t num_int_keys, const uint32_t int_col_idx[2],
                             const int32_t int_transform[2], int32_t unordered_limit,
                             unsigned window, ResCompStrEmitFn emit, void *user_ctx);
int ResStrDistinctGroupAgg(uint64_t table_hash, uint64_t row_count,
                           uint32_t str_col_idx, int32_t filter_str_nonempty,
                           uint32_t int_key_col_idx, uint32_t distinct_col_idx,
                           unsigned window, ResStrDistEmitFn emit, void *user_ctx);
int ResContainsGroupedAgg(const ResContainsGroupSpec *spec,
                          ResContainsGroupEmitFn emit, void *user_ctx);

// Filtered Top-N, point lookup & selective grouped implementations (native/src/tqex_gpu_filtered_topn_grouped.hip)
int ResPointSelectI64(uint64_t table_hash, uint64_t row_count,
                      uint32_t col_idx, int64_t eq_val,
                      uint32_t max_rows, uint32_t *out_row_ids, uint32_t *out_count);
int ResFilteredTopN(const ResFilteredTopNSpec *spec,
                    uint32_t *out_row_ids, uint32_t *out_count,
                    uint32_t emit_str_col_idx, ResTopNStrEmitFn str_emit, void *str_ctx);
int ResSelectiveGroupedTopN(const ResSelectiveGroupSpec *spec,
                            ResSelectiveGroupEmitFn emit, void *user_ctx);

// General grouped fixed multi-agg implementation (native/src/tqex_gpu_grouped_multi_agg.hip)
int ResGroupedFixedMultiAgg(
    uint64_t table_hash, uint64_t row_count,
    const TqexGpuMultiAggFilter *filters, int num_filters,
    const TqexGpuMultiAggKey *keys, int num_keys,
    const TqexGpuMultiAggSpec *aggs, int num_aggs,
    int64_t *out_keys, uint8_t *out_key_nulls,
    uint64_t *out_agg_lo, int64_t *out_agg_hi, int64_t *out_agg_cnt,
    int max_out, int *out_num_groups);

} // namespace tqex_gpu_store_internal
