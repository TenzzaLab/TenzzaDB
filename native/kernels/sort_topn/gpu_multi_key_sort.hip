// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch General Unbounded Multi-Key Mixed-Type GPU Sort & Bounded TopN.
// Exports:
//   - tqex_sort_v2_abi_version_v1
//   - tqex_sort_v2_multi_key_v1
// Supports 1..16 mixed keys (I8..I64, U8..U64, BOOL, I128/DECIMAL(38,s), F32/F64 with strict
// DuckDB 1.3.0 total order -Inf < finite < +Inf < NaN and -0.0 == +0.0, Exact-Lex dict VARCHAR,
// and Base-257 7-byte radix key + exact unsigned-byte tie-breaker VARCHAR), per-key ASC/DESC
// and NULLS FIRST/NULLS LAST, stable tiebreak, LIMIT/OFFSET slicing, and fail-closed non-binary
// collation guards. Portable across NVIDIA and AMD ROCm HIP (wave32/wave64 safe).

#include "include/tqex_sort_v2_c_api.h"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/tcr_prim_compat.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace tqex_sort_v2 {
namespace {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;
constexpr uint64_t kRadix257Base = 257ULL;
constexpr uint32_t kRadix257Bytes = 7u;
constexpr uint64_t kValMask62 = (1ULL << 62u) - 1ULL;
constexpr uint64_t kValidTag62 = (1ULL << 62u);

// ---------------------------------------------------------------------------
// Host Utilities & Validation
// ---------------------------------------------------------------------------

inline size_t AlignUp(size_t n, size_t align = kScratchAlign) {
    return (n + align - 1u) & ~(align - 1u);
}

inline bool MulOverflow(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > (std::numeric_limits<size_t>::max() / a)) return true;
    *out = a * b;
    return false;
}

inline bool AddOverflow(size_t a, size_t b, size_t *out) {
    if (b > (std::numeric_limits<size_t>::max() - a)) return true;
    *out = a + b;
    return false;
}

inline bool HipFail(hipError_t err) {
    if (err == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline uint32_t GridBlocksFor(uint64_t items) {
    if (items == 0ULL) return 0u;
    const uint64_t blocks = (items + kBlockThreads - 1ULL) / kBlockThreads;
    return static_cast<uint32_t>(blocks > kMaxGridBlocks ? kMaxGridBlocks : blocks);
}

inline int32_t ValidateDevice(int32_t device_id) {
    int count = 0;
    if (HipFail(hipGetDeviceCount(&count)) || count <= 0) return TQEX_SORT_ERR_INVALID_ARG;
    if (device_id < 0 || device_id >= count) return TQEX_SORT_ERR_INVALID_ARG;
    if (HipFail(hipSetDevice(device_id))) return TQEX_SORT_ERR_INVALID_ARG;
    return TQEX_SORT_OK;
}

inline tqex_arena_pool::ExecLane LaneForBytes(size_t need_bytes) {
    return (need_bytes <= tqex_arena_pool::kFastSlotMaxResidentBytes)
               ? tqex_arena_pool::ExecLane::FAST
               : tqex_arena_pool::ExecLane::HEAVY;
}

struct DefaultStreamFence {
    hipEvent_t ev = nullptr;
    bool Wait(hipStream_t stream) {
        if (HipFail(hipEventCreateWithFlags(&ev, hipEventDisableTiming))) return false;
        return !HipFail(hipEventRecord(ev, nullptr)) &&
               !HipFail(hipStreamWaitEvent(stream, ev, 0u));
    }
    ~DefaultStreamFence() {
        if (ev != nullptr) (void)hipEventDestroy(ev);
    }
};

struct BumpAlloc {
    uint8_t *base = nullptr;
    size_t cap = 0u;
    size_t off = 0u;

    BumpAlloc(uint8_t *ptr, size_t capacity) : base(ptr), cap(capacity), off(0u) {}

    void *AllocBytes(size_t bytes) {
        const size_t aligned = AlignUp(bytes == 0u ? kScratchAlign : bytes);
        if (off > cap || aligned > cap - off) return nullptr;
        void *out = base + off;
        off += aligned;
        return out;
    }

    template <typename T>
    T *Alloc(size_t count) {
        size_t bytes = 0u;
        return MulOverflow(count, sizeof(T), &bytes) ? nullptr : static_cast<T *>(AllocBytes(bytes));
    }
};

inline bool IsValidDType(int32_t dt) {
    return dt >= TQEX_TCR_I8 && dt <= TQEX_TCR_I128;
}

__host__ __device__ inline bool FitsIn62Bits(int32_t dtype, uint8_t use_exact_lex_dict) {
    if (use_exact_lex_dict != 0u) return true;
    switch (dtype) {
    case TQEX_TCR_I8:
    case TQEX_TCR_I16:
    case TQEX_TCR_I32:
    case TQEX_TCR_U8:
    case TQEX_TCR_U16:
    case TQEX_TCR_U32:
    case TQEX_TCR_F32:
    case TQEX_TCR_BOOL:
    case TQEX_TCR_VARCHAR:
        return true;
    default:
        return false;
    }
}

// ---------------------------------------------------------------------------
// Device Sort Key Descriptor & Canonical Encoders
// ---------------------------------------------------------------------------

struct SortKeyColDev {
    const void *data;
    const uint32_t *offsets;
    const uint32_t *lengths;
    const uint64_t *valid_bits;
    const uint64_t *radix257_keys; // precomputed Base-257 7-byte keys for raw VARCHAR
    uint64_t byte_count;
    int32_t dtype;
    uint8_t has_nulls;
    uint8_t descending;
    uint8_t nulls_last;
    uint8_t use_exact_lex_dict;
};

__host__ __device__ __forceinline__ bool RowValid(const uint64_t *valid_bits, uint8_t has_nulls,
                                                  uint64_t row) {
    if (has_nulls == 0u || valid_bits == nullptr) return true;
    return ((valid_bits[row >> 6u] >> (row & 63u)) & 1ULL) != 0ULL;
}

__host__ __device__ __forceinline__ void ResolveVarcharSpan(const SortKeyColDev &col, uint64_t row,
                                                            const uint8_t *&ptr_out,
                                                            uint32_t &len_out) {
    const uint32_t off = col.offsets[row];
    const uint32_t len = (col.lengths != nullptr) ? col.lengths[row] : (col.offsets[row + 1u] - off);
    ptr_out = (len > 0u && col.data != nullptr) ? (static_cast<const uint8_t *>(col.data) + off)
                                                : nullptr;
    len_out = len;
}

// Base-257 7-byte order-preserving key: digit 0 = EOS, digit (byte + 1) in [1..256].
// Max key value: 257^7 - 1 = 74,051,159,531,521,792 < 2^57 < 2^62.
__host__ __device__ __forceinline__ uint64_t EncodeRadix257(const uint8_t *bytes, uint32_t len) {
    uint64_t key = 0ULL;
#pragma unroll
    for (uint32_t k = 0u; k < kRadix257Bytes; ++k) {
        const uint64_t digit = (k < len) ? (static_cast<uint64_t>(bytes[k]) + 1ULL) : 0ULL;
        key = key * kRadix257Base + digit;
    }
    return key;
}

__host__ __device__ __forceinline__ uint64_t CanonicalOrderU64(const SortKeyColDev &col,
                                                               uint64_t row) {
    if (col.use_exact_lex_dict != 0u) {
        return static_cast<uint64_t>(static_cast<const uint32_t *>(col.data)[row]);
    }
    switch (col.dtype) {
    case TQEX_TCR_I8:
        return static_cast<uint64_t>(
            static_cast<uint8_t>(static_cast<const int8_t *>(col.data)[row]) ^ 0x80u);
    case TQEX_TCR_I16:
        return static_cast<uint64_t>(
            static_cast<uint16_t>(static_cast<const int16_t *>(col.data)[row]) ^ 0x8000u);
    case TQEX_TCR_I32:
        return static_cast<uint64_t>(
            static_cast<uint32_t>(static_cast<const int32_t *>(col.data)[row]) ^ 0x80000000u);
    case TQEX_TCR_I64:
        return static_cast<uint64_t>(static_cast<const int64_t *>(col.data)[row]) ^
               0x8000000000000000ULL;
    case TQEX_TCR_U8:
        return static_cast<uint64_t>(static_cast<const uint8_t *>(col.data)[row]);
    case TQEX_TCR_U16:
        return static_cast<uint64_t>(static_cast<const uint16_t *>(col.data)[row]);
    case TQEX_TCR_U32:
        return static_cast<uint64_t>(static_cast<const uint32_t *>(col.data)[row]);
    case TQEX_TCR_U64:
        return static_cast<const uint64_t *>(col.data)[row];
    case TQEX_TCR_BOOL:
        return (static_cast<const uint8_t *>(col.data)[row] != 0u) ? 1ULL : 0ULL;
    case TQEX_TCR_F32:
        return static_cast<uint64_t>(
            tqex_semantics::FloatTotalOrderKey(static_cast<const float *>(col.data)[row]));
    case TQEX_TCR_F64:
        return tqex_semantics::DoubleTotalOrderKey(static_cast<const double *>(col.data)[row]);
    case TQEX_TCR_VARCHAR:
        return col.radix257_keys[row];
    default:
        return 0ULL;
    }
}

// ---------------------------------------------------------------------------
// Kernels: Arange, Base-257 Precompute, LSD Key Extraction, Merge Comparator
// ---------------------------------------------------------------------------

__global__ void FillArangeU32Kernel(uint32_t *d_out, uint64_t n) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride) {
        d_out[i] = static_cast<uint32_t>(i);
    }
}

__global__ void BuildRadix257Kernel(const uint8_t *chars, const uint32_t *offsets,
                                    const uint32_t *lengths, const uint64_t *valid_bits,
                                    uint8_t has_nulls, uint64_t n, uint64_t *d_radix257_out,
                                    uint32_t *d_has_long_str) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_long = 0u;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; row < n;
         row += stride) {
        if (!RowValid(valid_bits, has_nulls, row)) {
            d_radix257_out[row] = 0ULL;
            continue;
        }
        const uint32_t off = offsets[row];
        const uint32_t len = (lengths != nullptr) ? lengths[row] : (offsets[row + 1u] - off);
        if (len > kRadix257Bytes) local_long = 1u;
        const uint8_t *ptr = (len > 0u && chars != nullptr) ? (chars + off) : nullptr;
        d_radix257_out[row] = EncodeRadix257(ptr, len);
    }
    if (local_long != 0u) atomicOr(d_has_long_str, 1u);
}

// Single-pass 64-bit radix key extraction for <= 62-bit keys (fuses ASC/DESC + NULLS FIRST/LAST).
__global__ void ExtractRadixKey62Kernel(SortKeyColDev col, const uint32_t *d_row_ids, uint64_t n,
                                        uint64_t *d_keys_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const uint64_t null_key = (col.nulls_last != 0u) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
    const bool desc = (col.descending != 0u);
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride) {
        const uint32_t row = d_row_ids[i];
        if (!RowValid(col.valid_bits, col.has_nulls, row)) {
            d_keys_out[i] = null_key;
        } else {
            const uint64_t v = CanonicalOrderU64(col, row);
            const uint64_t ordered = desc ? (kValMask62 - v) : v;
            d_keys_out[i] = kValidTag62 | ordered;
        }
    }
}

// Value-key extraction for full 64-bit keys (I64 / U64 / F64).
__global__ void ExtractRadixKeyFull64Kernel(SortKeyColDev col, const uint32_t *d_row_ids,
                                            uint64_t n, uint64_t *d_keys_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const bool desc = (col.descending != 0u);
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride) {
        const uint32_t row = d_row_ids[i];
        if (!RowValid(col.valid_bits, col.has_nulls, row)) {
            d_keys_out[i] = 0ULL;
        } else {
            const uint64_t v = CanonicalOrderU64(col, row);
            d_keys_out[i] = desc ? ~v : v;
        }
    }
}

// Stable 8-bit NULL-rank key extraction for full 64-bit nullable keys.
__global__ void ExtractNullRankKernel(SortKeyColDev col, const uint32_t *d_row_ids, uint64_t n,
                                      uint8_t *d_null_keys_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const uint8_t null_rank = (col.nulls_last != 0u) ? 1u : 0u;
    const uint8_t valid_rank = (col.nulls_last != 0u) ? 0u : 1u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride) {
        const uint32_t row = d_row_ids[i];
        d_null_keys_out[i] = RowValid(col.valid_bits, col.has_nulls, row) ? valid_rank : null_rank;
    }
}

// Exact mixed-type multi-key device comparator (1..16 keys, I128, long VARCHAR, DuckDB floats).
struct MultiKeyRowCompare {
    const SortKeyColDev *keys;
    uint32_t num_keys;
    uint8_t stable_tiebreak;

    __host__ __device__ inline int CompareKeyValue(const SortKeyColDev &col, uint32_t row_a,
                                                   uint32_t row_b) const {
        if (col.use_exact_lex_dict != 0u) {
            const uint32_t a = static_cast<const uint32_t *>(col.data)[row_a];
            const uint32_t b = static_cast<const uint32_t *>(col.data)[row_b];
            return (a < b) ? -1 : ((a > b) ? 1 : 0);
        }
        if (col.dtype == TQEX_TCR_I128) {
            const TqexTcrI128 a = static_cast<const TqexTcrI128 *>(col.data)[row_a];
            const TqexTcrI128 b = static_cast<const TqexTcrI128 *>(col.data)[row_b];
            return tqex_semantics::CmpI128(tqex_semantics::SignedI128{a.lo, a.hi},
                                           tqex_semantics::SignedI128{b.lo, b.hi});
        }
        if (col.dtype == TQEX_TCR_VARCHAR) {
            const uint64_t ra = col.radix257_keys[row_a];
            const uint64_t rb = col.radix257_keys[row_b];
            if (ra != rb) return (ra < rb) ? -1 : 1;
            const uint8_t *pa = nullptr;
            const uint8_t *pb = nullptr;
            uint32_t la = 0u, lb = 0u;
            ResolveVarcharSpan(col, row_a, pa, la);
            ResolveVarcharSpan(col, row_b, pb, lb);
            if (la <= kRadix257Bytes && lb <= kRadix257Bytes) return 0;
            const uint32_t min_len = (la < lb) ? la : lb;
            for (uint32_t i = kRadix257Bytes; i < min_len; ++i) {
                if (pa[i] != pb[i]) return (pa[i] < pb[i]) ? -1 : 1;
            }
            return (la < lb) ? -1 : ((la > lb) ? 1 : 0);
        }
        const uint64_t ka = CanonicalOrderU64(col, row_a);
        const uint64_t kb = CanonicalOrderU64(col, row_b);
        return (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
    }

    __host__ __device__ inline bool operator()(uint32_t row_a, uint32_t row_b) const {
        for (uint32_t k = 0u; k < num_keys; ++k) {
            const SortKeyColDev &col = keys[k];
            const bool va = RowValid(col.valid_bits, col.has_nulls, row_a);
            const bool vb = RowValid(col.valid_bits, col.has_nulls, row_b);
            if (va != vb) {
                return (col.nulls_last != 0u) ? va : !va;
            }
            if (!va) continue;
            const int cmp = CompareKeyValue(col, row_a, row_b);
            if (cmp != 0) {
                return (col.descending != 0u) ? (cmp > 0) : (cmp < 0);
            }
        }
        return (stable_tiebreak != 0u) ? (row_a < row_b) : false;
    }
};

} // namespace
} // namespace tqex_sort_v2

// ---------------------------------------------------------------------------
// Exported Pure-C ABI Entry Points
// ---------------------------------------------------------------------------

extern "C" {

uint32_t tqex_sort_v2_abi_version_v1(void) {
    return TQEX_SORT_V2_ABI_VERSION;
}

int32_t tqex_sort_v2_multi_key_v1(const TqexTcrTableDesc *input_table,
                                  const TqexSortPlanDesc *plan,
                                  uint32_t *d_out_row_ids,
                                  uint64_t *h_out_count,
                                  int32_t device_id) {
    using namespace tqex_sort_v2;
    if (!input_table || !plan || !h_out_count) return TQEX_SORT_ERR_INVALID_ARG;
    *h_out_count = 0ULL;

    if (plan->num_keys == 0u || plan->num_keys > TQEX_SORT_V2_MAX_KEYS || !plan->keys ||
        input_table->num_cols == 0u || !input_table->cols) {
        return TQEX_SORT_ERR_INVALID_ARG;
    }

    const uint64_t n = input_table->row_count;
    if (n > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TQEX_SORT_ERR_UNSUPPORTED;
    }

    SortKeyColDev keys_host[TQEX_SORT_V2_MAX_KEYS]{};
    uint32_t num_raw_varchar = 0u;
    bool has_i128 = false;
    bool has_nullable_full64 = false;

    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        const TqexSortKeySpec &ks = plan->keys[k];
        if (ks.collation_is_non_binary != 0u) return TQEX_SORT_ERR_NON_BINARY_COLLATION;
        if (ks.col_idx >= input_table->num_cols) return TQEX_SORT_ERR_INVALID_ARG;

        const TqexTcrColumnView &v = input_table->cols[ks.col_idx];
        if (v.storage_kind != TQEX_TCR_STORAGE_FLAT) return TQEX_SORT_ERR_UNSUPPORTED;
        if (!IsValidDType(v.dtype) || v.row_count != n) return TQEX_SORT_ERR_INVALID_ARG;

        const bool is_dict = (ks.use_exact_lex_dict != 0u);
        if (is_dict) {
            if (v.dtype != TQEX_TCR_VARCHAR && v.dtype != TQEX_TCR_U32 && v.dtype != TQEX_TCR_I32) {
                return TQEX_SORT_ERR_INVALID_ARG;
            }
            if (n > 0ULL && !v.data) return TQEX_SORT_ERR_INVALID_ARG;
        } else if (v.dtype == TQEX_TCR_VARCHAR) {
            if (n > 0ULL && (!v.offsets || (v.byte_count > 0ULL && !v.data))) {
                return TQEX_SORT_ERR_INVALID_ARG;
            }
            ++num_raw_varchar;
        } else {
            if (n > 0ULL && !v.data) return TQEX_SORT_ERR_INVALID_ARG;
        }

        if (v.dtype == TQEX_TCR_I128) has_i128 = true;

        SortKeyColDev kc{};
        kc.data = v.data;
        kc.offsets = v.offsets;
        kc.lengths = v.lengths;
        kc.valid_bits = v.valid_bits;
        kc.radix257_keys = nullptr;
        kc.byte_count = v.byte_count;
        kc.dtype = v.dtype;
        kc.has_nulls = (v.valid_bits != nullptr) ? 1u : 0u;
        kc.descending = ((ks.order_flags & TQEX_TCR_ORDER_DESC) != 0u) ? 1u : 0u;
        kc.nulls_last = ((ks.order_flags & TQEX_TCR_ORDER_NULLS_LAST) != 0u) ? 1u : 0u;
        kc.use_exact_lex_dict = is_dict ? 1u : 0u;
        keys_host[k] = kc;

        if (kc.has_nulls != 0u && !FitsIn62Bits(kc.dtype, kc.use_exact_lex_dict) &&
            kc.dtype != TQEX_TCR_I128) {
            has_nullable_full64 = true;
        }
    }

    const int32_t drc = ValidateDevice(device_id);
    if (drc != TQEX_SORT_OK) return drc;

    uint64_t slice_begin = 0ULL;
    uint64_t slice_count = n;
    if (plan->has_limit != 0u) {
        if (plan->offset_m >= n || plan->limit_k == 0ULL) {
            slice_begin = n;
            slice_count = 0ULL;
        } else {
            slice_begin = plan->offset_m;
            slice_count = std::min<uint64_t>(plan->limit_k, n - plan->offset_m);
        }
    }

    if (slice_count == 0ULL) {
        *h_out_count = 0ULL;
        return TQEX_SORT_OK;
    }
    if (!d_out_row_ids) return TQEX_SORT_ERR_INVALID_ARG;

    if (n == 1ULL) {
        const uint32_t zero_row = 0u;
        if (HipFail(hipMemcpy(d_out_row_ids, &zero_row, sizeof(uint32_t), hipMemcpyHostToDevice))) {
            return TQEX_SORT_ERR_KERNEL_LAUNCH;
        }
        *h_out_count = 1ULL;
        return TQEX_SORT_OK;
    }

    const size_t n_sz = static_cast<size_t>(n);
    size_t temp_radix64 = 0u, temp_radix8 = 0u, temp_merge = 0u;
    if (!has_i128) {
        if (HipFail(tqex_tcr_prim::RadixSortPairs(
                nullptr, temp_radix64, static_cast<const uint64_t *>(nullptr),
                static_cast<uint64_t *>(nullptr), static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), n_sz, false, nullptr))) {
            return TQEX_SORT_ERR_KERNEL_LAUNCH;
        }
        if (has_nullable_full64 &&
            HipFail(tqex_tcr_prim::RadixSortPairs(
                nullptr, temp_radix8, static_cast<const uint8_t *>(nullptr),
                static_cast<uint8_t *>(nullptr), static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), n_sz, false, nullptr))) {
            return TQEX_SORT_ERR_KERNEL_LAUNCH;
        }
    }
    if (has_i128 || num_raw_varchar > 0u) {
        const MultiKeyRowCompare dummy_cmp{nullptr, plan->num_keys, plan->stable_tiebreak};
        if (HipFail(tqex_tcr_prim::MergeSortPairs(nullptr, temp_merge,
                                                  static_cast<uint32_t *>(nullptr),
                                                  static_cast<uint32_t *>(nullptr), n_sz,
                                                  dummy_cmp, nullptr))) {
            return TQEX_SORT_ERR_KERNEL_LAUNCH;
        }
    }

    const size_t temp_alloc = AlignUp(std::max({temp_radix64, temp_radix8, temp_merge, kScratchAlign}));
    const bool may_use_radix = !has_i128;
    const bool may_use_merge = (has_i128 || num_raw_varchar > 0u);

    size_t need_dev = AlignUp(sizeof(keys_host)) + kScratchAlign * 2u + temp_alloc;
    auto add_arr = [&](size_t cnt, size_t elem) -> bool {
        size_t b = 0u;
        if (MulOverflow(cnt, elem, &b)) return false;
        return !AddOverflow(need_dev, AlignUp(b == 0u ? kScratchAlign : b), &need_dev);
    };
    // Row ID ping-pong buffers (also serve as keys + dummy_vals for MergeSortPairs).
    if (!add_arr(n_sz, sizeof(uint32_t)) || !add_arr(n_sz, sizeof(uint32_t))) {
        return TQEX_SORT_ERR_DEVICE_ALLOC;
    }
    // Precomputed Base-257 arrays for raw VARCHAR keys.
    for (uint32_t i = 0u; i < num_raw_varchar; ++i) {
        if (!add_arr(n_sz, sizeof(uint64_t))) return TQEX_SORT_ERR_DEVICE_ALLOC;
    }
    if (may_use_radix) {
        if (!add_arr(n_sz, sizeof(uint64_t)) || !add_arr(n_sz, sizeof(uint64_t))) {
            return TQEX_SORT_ERR_DEVICE_ALLOC;
        }
        if (has_nullable_full64 &&
            (!add_arr(n_sz, sizeof(uint8_t)) || !add_arr(n_sz, sizeof(uint8_t)))) {
            return TQEX_SORT_ERR_DEVICE_ALLOC;
        }
    }

    const size_t need_host = AlignUp(sizeof(keys_host), 64u) + 64u;
    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need_dev), need_dev, device_id);
    if (!sc || !sc.Ensure(need_dev, need_host, device_id)) return TQEX_SORT_ERR_DEVICE_ALLOC;

    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TQEX_SORT_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_keys_desc = ba.Alloc<SortKeyColDev>(TQEX_SORT_V2_MAX_KEYS);
    auto *d_long_str_flag = ba.Alloc<uint32_t>(1u);
    auto *d_rows_a = ba.Alloc<uint32_t>(n_sz);
    auto *d_rows_b = ba.Alloc<uint32_t>(n_sz);
    uint64_t *d_rad_in = may_use_radix ? ba.Alloc<uint64_t>(n_sz) : nullptr;
    uint64_t *d_rad_out = may_use_radix ? ba.Alloc<uint64_t>(n_sz) : nullptr;
    uint8_t *d_null_in = (may_use_radix && has_nullable_full64) ? ba.Alloc<uint8_t>(n_sz) : nullptr;
    uint8_t *d_null_out = (may_use_radix && has_nullable_full64) ? ba.Alloc<uint8_t>(n_sz) : nullptr;
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_keys_desc || !d_long_str_flag || !d_rows_a || !d_rows_b || !d_temp ||
        (may_use_radix && (!d_rad_in || !d_rad_out)) ||
        (may_use_radix && has_nullable_full64 && (!d_null_in || !d_null_out))) {
        return TQEX_SORT_ERR_DEVICE_ALLOC;
    }

    const uint32_t grid = GridBlocksFor(n);
    FillArangeU32Kernel<<<grid, kBlockThreads, 0, stream>>>(d_rows_a, n);
    if (HipFail(hipGetLastError())) return TQEX_SORT_ERR_KERNEL_LAUNCH;

    bool has_long_varchar = false;
    if (num_raw_varchar > 0u) {
        if (HipFail(hipMemsetAsync(d_long_str_flag, 0, sizeof(uint32_t), stream))) {
            return TQEX_SORT_ERR_KERNEL_LAUNCH;
        }
        for (uint32_t k = 0u; k < plan->num_keys; ++k) {
            if (keys_host[k].dtype == TQEX_TCR_VARCHAR && keys_host[k].use_exact_lex_dict == 0u) {
                uint64_t *d_r257 = ba.Alloc<uint64_t>(n_sz);
                if (!d_r257) return TQEX_SORT_ERR_DEVICE_ALLOC;
                keys_host[k].radix257_keys = d_r257;
                BuildRadix257Kernel<<<grid, kBlockThreads, 0, stream>>>(
                    static_cast<const uint8_t *>(keys_host[k].data), keys_host[k].offsets,
                    keys_host[k].lengths, keys_host[k].valid_bits, keys_host[k].has_nulls, n,
                    d_r257, d_long_str_flag);
                if (HipFail(hipGetLastError())) return TQEX_SORT_ERR_KERNEL_LAUNCH;
            }
        }
        auto *h_long = reinterpret_cast<uint32_t *>(sc.h_meta() + AlignUp(sizeof(keys_host), 64u));
        if (HipFail(hipMemcpyAsync(h_long, d_long_str_flag, sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_SORT_ERR_KERNEL_LAUNCH;
        }
        has_long_varchar = (*h_long != 0u);
    }

    uint32_t *d_sorted_rows = d_rows_a;
    const bool use_merge_sort = has_i128 || has_long_varchar;

    if (!use_merge_sort) {
        // Fast Path S1: Multi-pass stable LSD Radix Sort (from least-significant key to key 0).
        uint32_t *d_cur = d_rows_a;
        uint32_t *d_nxt = d_rows_b;
        for (int32_t k = static_cast<int32_t>(plan->num_keys) - 1; k >= 0; --k) {
            const SortKeyColDev &col = keys_host[k];
            if (FitsIn62Bits(col.dtype, col.use_exact_lex_dict)) {
                ExtractRadixKey62Kernel<<<grid, kBlockThreads, 0, stream>>>(col, d_cur, n, d_rad_in);
                if (HipFail(hipGetLastError())) return TQEX_SORT_ERR_KERNEL_LAUNCH;
                size_t exec_temp = temp_alloc;
                if (HipFail(tqex_tcr_prim::RadixSortPairs(d_temp, exec_temp, d_rad_in, d_rad_out,
                                                          d_cur, d_nxt, n_sz, false, stream))) {
                    return TQEX_SORT_ERR_KERNEL_LAUNCH;
                }
                std::swap(d_cur, d_nxt);
            } else {
                ExtractRadixKeyFull64Kernel<<<grid, kBlockThreads, 0, stream>>>(col, d_cur, n,
                                                                                d_rad_in);
                if (HipFail(hipGetLastError())) return TQEX_SORT_ERR_KERNEL_LAUNCH;
                size_t exec_temp = temp_alloc;
                if (HipFail(tqex_tcr_prim::RadixSortPairs(d_temp, exec_temp, d_rad_in, d_rad_out,
                                                          d_cur, d_nxt, n_sz, false, stream))) {
                    return TQEX_SORT_ERR_KERNEL_LAUNCH;
                }
                std::swap(d_cur, d_nxt);

                if (col.has_nulls != 0u) {
                    ExtractNullRankKernel<<<grid, kBlockThreads, 0, stream>>>(col, d_cur, n,
                                                                              d_null_in);
                    if (HipFail(hipGetLastError())) return TQEX_SORT_ERR_KERNEL_LAUNCH;
                    size_t exec_null = temp_alloc;
                    if (HipFail(tqex_tcr_prim::RadixSortPairs(d_temp, exec_null, d_null_in,
                                                              d_null_out, d_cur, d_nxt, n_sz,
                                                              false, stream))) {
                        return TQEX_SORT_ERR_KERNEL_LAUNCH;
                    }
                    std::swap(d_cur, d_nxt);
                }
            }
        }
        d_sorted_rows = d_cur;
    } else {
        // General Exact Path S2: MergeSortPairs with Base-257-accelerated multi-key comparator.
        (void)may_use_merge;
        std::memcpy(sc.h_meta(), keys_host, sizeof(keys_host));
        if (HipFail(hipMemcpyAsync(d_keys_desc, sc.h_meta(), sizeof(keys_host),
                                   hipMemcpyHostToDevice, stream))) {
            return TQEX_SORT_ERR_KERNEL_LAUNCH;
        }
        FillArangeU32Kernel<<<grid, kBlockThreads, 0, stream>>>(d_rows_b, n);
        if (HipFail(hipGetLastError())) return TQEX_SORT_ERR_KERNEL_LAUNCH;

        const MultiKeyRowCompare cmp{d_keys_desc, plan->num_keys, plan->stable_tiebreak};
        size_t exec_merge = temp_alloc;
        if (HipFail(tqex_tcr_prim::MergeSortPairs(d_temp, exec_merge, d_rows_a, d_rows_b, n_sz,
                                                  cmp, stream))) {
            return TQEX_SORT_ERR_KERNEL_LAUNCH;
        }
        d_sorted_rows = d_rows_a;
    }

    if (HipFail(hipMemcpyAsync(d_out_row_ids, d_sorted_rows + slice_begin,
                               static_cast<size_t>(slice_count) * sizeof(uint32_t),
                               hipMemcpyDeviceToDevice, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_SORT_ERR_KERNEL_LAUNCH;
    }

    *h_out_count = slice_count;
    return TQEX_SORT_OK;
}

} // extern "C"
