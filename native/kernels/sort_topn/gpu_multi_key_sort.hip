// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch General Unbounded Multi-Key Mixed-Type GPU Sort & Bounded TopN.
// Exports:
//   - tqex_sort_v2_abi_version_v1
//   - tqex_sort_v2_multi_key_v1
//   - tqex_sort_v2_multi_key_filtered_v1
//   - tqex_sort_v2_multi_key_expr_filtered_v1
// Supports 1..16 mixed keys (I8..I64, U8..U64, BOOL, I128/DECIMAL(38,s), F32/F64 with strict
// DuckDB 1.3.0 total order -Inf < finite < +Inf < NaN and -0.0 == +0.0, Exact-Lex dict VARCHAR,
// Base-257 7-byte radix key + exact unsigned-byte tie-breaker VARCHAR, and inline E3 expression
// sort keys), per-key ASC/DESC and NULLS FIRST/NULLS LAST, stable tiebreak, LIMIT/OFFSET slicing,
// and fail-closed non-binary collation guards. Portable across NVIDIA and AMD ROCm HIP (wave32/wave64 safe).

#include "expr_engine/expr_vm_device_eval.hpp"
#include "include/tqex_sort_v2_c_api.h"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/tcr_prim_compat.hpp"
#include "src/tqex_gpu_column_store_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace tqex_sort_v2 {
namespace {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;
constexpr uint64_t kRadix257Base = 257ULL;
constexpr uint32_t kRadix257Bytes = 7u;
constexpr uint64_t kRadix257Mask57 = (1ULL << 57u) - 1ULL;
constexpr uint64_t kValMask62 = (1ULL << 62u) - 1ULL;
constexpr uint64_t kValidTag62 = (1ULL << 62u);
constexpr uint64_t kFlexNullSentinel = (1ULL << 63u);
constexpr uint64_t kTopKMaxTargetK = 65536ULL;
constexpr uint64_t kTopKMinRows = 65536ULL;
constexpr uint64_t kTopKMaxCompactCap = 1048576ULL;
constexpr int kTopKHistBits = 11;
constexpr uint32_t kTopKHistBins = 1u << kTopKHistBits;
constexpr uint32_t kTopKStatsMaxBlocks = 2048u;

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

struct StreamSyncGuard {
    hipStream_t stream = nullptr;
    bool dirty = false;
    explicit StreamSyncGuard(hipStream_t st) : stream(st) {}
    ~StreamSyncGuard() {
        if (dirty && stream != nullptr) (void)hipStreamSynchronize(stream);
    }
};

struct ScopedSortDevBufs {
    std::vector<void *> ptrs;
    ~ScopedSortDevBufs() {
        for (void *p : ptrs) {
            if (p != nullptr) (void)hipFree(p);
        }
    }
    void *AllocBytes(size_t bytes) {
        void *p = nullptr;
        if (HipFail(hipMalloc(&p, bytes == 0u ? 16u : bytes))) return nullptr;
        ptrs.push_back(p);
        return p;
    }
    template <typename T>
    T *Alloc(size_t count) {
        size_t bytes = 0u;
        return MulOverflow(count, sizeof(T), &bytes) ? nullptr : static_cast<T *>(AllocBytes(bytes));
    }
};

inline size_t FixedWidthForSortDType(int32_t dt) {
    switch (dt) {
    case TQEX_TCR_I8:
    case TQEX_TCR_U8:
    case TQEX_TCR_BOOL:
        return 1u;
    case TQEX_TCR_I16:
    case TQEX_TCR_U16:
        return 2u;
    case TQEX_TCR_I32:
    case TQEX_TCR_U32:
    case TQEX_TCR_F32:
        return 4u;
    case TQEX_TCR_I64:
    case TQEX_TCR_U64:
    case TQEX_TCR_F64:
        return 8u;
    default:
        return 0u;
    }
}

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
    const uint8_t *valid_u8;       // 1-byte/row validity for GpuFixedCol
    const uint64_t *radix257_keys; // precomputed Base-257 7-byte keys for raw VARCHAR (slot-indexed)
    const uint32_t *compact_to_row; // optional Top-K compact slot -> original row_id map
    uint64_t byte_count;
    int32_t dtype;
    uint8_t has_nulls;
    uint8_t descending;
    uint8_t nulls_last;
    uint8_t use_exact_lex_dict;
    uint8_t fixed_width;           // 0 = native flat dtype width, else 1/2/4/8 for GpuFixedCol
    uint8_t valid_is_u8;           // 1 iff valid_u8 is active instead of valid_bits
    uint8_t is_flex_str;           // 1 iff flex_str (VARCHAR_NATIVE_REF / VARCHAR_DICT_REF) is active
    uint8_t _pad;
    tqex_gpu_store_internal::FlexStrColDev flex_str;
};

__host__ __device__ __forceinline__ uint32_t ResolveSlotRow(const SortKeyColDev &col,
                                                            uint32_t slot) {
    return (col.compact_to_row != nullptr) ? col.compact_to_row[slot] : slot;
}

__host__ __device__ __forceinline__ bool RowValidFlat(const uint64_t *valid_bits, uint8_t has_nulls,
                                                      uint64_t row) {
    if (has_nulls == 0u || valid_bits == nullptr) return true;
    return ((valid_bits[row >> 6u] >> (row & 63u)) & 1ULL) != 0ULL;
}

__host__ __device__ __forceinline__ bool FilterBitTest(const uint64_t *filter_mask, uint64_t row) {
    if (filter_mask == nullptr) return true;
    return ((filter_mask[row >> 6u] >> (row & 63u)) & 1ULL) != 0ULL;
}

__device__ __forceinline__ uint64_t BitmaskTailMask(uint64_t n) {
    const uint32_t rem = static_cast<uint32_t>(n & 63ULL);
    return (rem == 0u) ? ~0ULL : ((1ULL << rem) - 1ULL);
}

__host__ __device__ __forceinline__ bool RowValidCol(const SortKeyColDev &col, uint32_t slot,
                                                     uint64_t row) {
    if (col.is_flex_str != 0u) {
        if (col.radix257_keys != nullptr) {
            return (col.radix257_keys[slot] & kFlexNullSentinel) == 0ULL;
        }
        return true;
    }
    if (col.has_nulls == 0u) return true;
    if (col.valid_is_u8 != 0u) {
        return (col.valid_u8 == nullptr) || (col.valid_u8[row] != 0u);
    }
    return RowValidFlat(col.valid_bits, col.has_nulls, row);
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
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (uint32_t k = 0u; k < kRadix257Bytes; ++k) {
        const uint64_t digit = (k < len) ? (static_cast<uint64_t>(bytes[k]) + 1ULL) : 0ULL;
        key = key * kRadix257Base + digit;
    }
    return key;
}

__device__ __forceinline__ uint64_t EncodeRadix257Fsst(const uint8_t *cbytes, uint32_t clen,
                                                       const uint64_t *sym, const uint8_t *slen,
                                                       bool &is_long_out) {
    uint64_t key = 0ULL;
    uint32_t pos = 0u;
    is_long_out = false;
    for (uint32_t i = 0u; i < clen;) {
        const uint8_t c = cbytes[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                if (pos < kRadix257Bytes) {
                    key = key * kRadix257Base + (static_cast<uint64_t>(cbytes[i + 1u]) + 1ULL);
                    ++pos;
                } else {
                    is_long_out = true;
                    return key;
                }
            }
            i += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            uint64_t w = sym[c];
            for (uint32_t k = 0u; k < L; ++k) {
                if (pos < kRadix257Bytes) {
                    key = key * kRadix257Base + (static_cast<uint64_t>(w & 0xFFu) + 1ULL);
                    ++pos;
                } else {
                    is_long_out = true;
                    return key;
                }
                w >>= 8u;
            }
            i += 1u;
        }
    }
    while (pos < kRadix257Bytes) {
        key *= kRadix257Base;
        ++pos;
    }
    return key;
}

__host__ __device__ __forceinline__ uint64_t CanonicalOrderU64(const SortKeyColDev &col,
                                                               uint32_t slot, uint64_t row) {
    if (col.use_exact_lex_dict != 0u) {
        return static_cast<uint64_t>(static_cast<const uint32_t *>(col.data)[row]);
    }
    if (col.dtype == TQEX_TCR_VARCHAR) {
        return col.radix257_keys[slot] & ~kFlexNullSentinel;
    }
    if (col.fixed_width != 0u) {
        if (col.dtype == TQEX_TCR_F32) {
            return static_cast<uint64_t>(
                tqex_semantics::FloatTotalOrderKey(static_cast<const float *>(col.data)[row]));
        }
        if (col.dtype == TQEX_TCR_F64) {
            return tqex_semantics::DoubleTotalOrderKey(static_cast<const double *>(col.data)[row]);
        }
        int64_t sv = 0LL;
        if (col.fixed_width == 1u) sv = static_cast<int64_t>(static_cast<const int8_t *>(col.data)[row]);
        else if (col.fixed_width == 2u) sv = static_cast<int64_t>(static_cast<const int16_t *>(col.data)[row]);
        else if (col.fixed_width == 4u) sv = static_cast<int64_t>(static_cast<const int32_t *>(col.data)[row]);
        else sv = static_cast<const int64_t *>(col.data)[row];
        switch (col.dtype) {
        case TQEX_TCR_I8:
            return static_cast<uint64_t>(static_cast<uint8_t>(static_cast<int8_t>(sv)) ^ 0x80u);
        case TQEX_TCR_I16:
            return static_cast<uint64_t>(static_cast<uint16_t>(static_cast<int16_t>(sv)) ^ 0x8000u);
        case TQEX_TCR_I32:
            return static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(sv)) ^ 0x80000000u);
        case TQEX_TCR_I64:
            return static_cast<uint64_t>(sv) ^ 0x8000000000000000ULL;
        case TQEX_TCR_U8:
            return static_cast<uint64_t>(sv) & 0xFFULL;
        case TQEX_TCR_U16:
            return static_cast<uint64_t>(sv) & 0xFFFFULL;
        case TQEX_TCR_U32:
            return static_cast<uint64_t>(sv) & 0xFFFFFFFFULL;
        case TQEX_TCR_U64:
            return static_cast<uint64_t>(sv);
        case TQEX_TCR_BOOL:
            return (sv != 0LL) ? 1ULL : 0ULL;
        default:
            return 0ULL;
        }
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
    default:
        return 0ULL;
    }
}

__host__ __device__ __forceinline__ uint64_t Key0OrderU64(const SortKeyColDev &col, uint64_t row) {
    const uint64_t v = CanonicalOrderU64(col, static_cast<uint32_t>(row), row);
    return (col.descending != 0u) ? ~v : v;
}

// ---------------------------------------------------------------------------
// Kernels: Arange, Base-257 Precompute, Top-K Pre-Filter, LSD Keys, Merge Cmp
// ---------------------------------------------------------------------------

__global__ void FillArangeU32Kernel(uint32_t *d_out, uint64_t n) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride) {
        d_out[i] = static_cast<uint32_t>(i);
    }
}

__global__ void CountBitmaskActiveKernel(const uint64_t *d_filter, uint64_t n, uint64_t num_words,
                                         unsigned long long *d_total) {
    __shared__ uint64_t s_sum[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t last_word = num_words - 1ULL;
    const uint64_t tail_mask = BitmaskTailMask(n);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint64_t local_cnt = 0ULL;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; w < num_words;
         w += stride) {
        uint64_t word = d_filter[w];
        if (w == last_word) word &= tail_mask;
        local_cnt += static_cast<uint64_t>(__popcll(static_cast<unsigned long long>(word)));
    }
    s_sum[tid] = local_cnt;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_sum[0] > 0ULL) {
        atomicAdd(d_total, static_cast<unsigned long long>(s_sum[0]));
    }
}

__global__ void BitmaskWordCountsKernel(const uint64_t *d_filter, uint64_t n, uint64_t num_words,
                                        uint32_t *d_word_counts) {
    const uint64_t last_word = num_words - 1ULL;
    const uint64_t tail_mask = BitmaskTailMask(n);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         w < num_words; w += stride) {
        uint64_t word = d_filter[w];
        if (w == last_word) word &= tail_mask;
        d_word_counts[w] = static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(word)));
    }
}

__global__ void BitmaskExpandToRowIdsKernel(const uint64_t *d_filter, uint64_t n,
                                            uint64_t num_words, const uint32_t *d_word_offs,
                                            uint32_t *d_out_rows) {
    const uint64_t last_word = num_words - 1ULL;
    const uint64_t tail_mask = BitmaskTailMask(n);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         w < num_words; w += stride) {
        uint64_t word = d_filter[w];
        if (w == last_word) word &= tail_mask;
        if (word == 0ULL) continue;
        uint32_t out_pos = d_word_offs[w];
        const uint64_t base_row = w << 6u;
        while (word != 0ULL) {
            const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(word)) - 1);
            word &= (word - 1ULL);
            d_out_rows[out_pos++] = static_cast<uint32_t>(base_row + static_cast<uint64_t>(bit));
        }
    }
}

__global__ void MapSlotsToRowsKernel(const uint32_t *d_sorted_slots,
                                     const uint32_t *d_compact_to_row, uint64_t count,
                                     uint32_t *d_out_rows) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < count;
         i += stride) {
        d_out_rows[i] = d_compact_to_row[d_sorted_slots[i]];
    }
}

// Single-pass inline E3 scalar expression sort-key evaluation over surviving rows [0..num_slots).
__global__ void EvalExprSortKeyFilteredKernel(tqex_expr_inline::ExprInlineProgramRef ref,
                                              const uint32_t *d_surv_row_ids_or_null,
                                              uint64_t num_slots,
                                              void *d_out_data,
                                              uint8_t *d_out_valid_u8,
                                              uint32_t *d_any_null,
                                              uint32_t *d_overflow_flag) {
    __shared__ TqexExprProgramDesc s_prog;
    __shared__ tqex_expr::ExprProgramMeta s_meta;
    __shared__ tqex_expr::ExprDeviceCol s_inputs[tqex_expr_inline::kInlineMaxInputs];
    tqex_expr_inline::LoadInlineProgramToShared(ref, s_prog, s_meta, s_inputs);

    const uint8_t out_dt = ref.output_dtype;
    uint32_t local_null = 0u;
    uint32_t local_ovf = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t slot = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         slot < num_slots; slot += stride) {
        const uint64_t row = (d_surv_row_ids_or_null != nullptr)
                                 ? static_cast<uint64_t>(d_surv_row_ids_or_null[slot])
                                 : slot;
        const auto r = tqex_expr_inline::EvalFixedExprRow64(s_prog, s_meta, s_inputs, row);
        if (r.overflow != 0u) {
            local_ovf = 1u;
        }
        if (r.valid != 0u) {
            tqex_expr::StoreScalar64ToCol(d_out_data, out_dt, slot, r.val);
            d_out_valid_u8[slot] = 1u;
        } else {
            tqex_expr::StoreScalar64ToCol(d_out_data, out_dt, slot, 0ULL);
            d_out_valid_u8[slot] = 0u;
            local_null = 1u;
        }
    }
    if (local_null != 0u) atomicOr(d_any_null, 1u);
    if (local_ovf != 0u) atomicOr(d_overflow_flag, 1u);
}

__global__ void BuildRadix257Kernel(const uint8_t *chars, const uint32_t *offsets,
                                    const uint32_t *lengths, const uint64_t *valid_bits,
                                    uint8_t has_nulls, const uint32_t *compact_to_row, uint64_t n,
                                    uint64_t *d_radix257_out, uint32_t *d_has_long_str) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_long = 0u;
    for (uint64_t slot = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; slot < n;
         slot += stride) {
        const uint64_t row = (compact_to_row != nullptr) ? static_cast<uint64_t>(compact_to_row[slot]) : slot;
        if (!RowValidFlat(valid_bits, has_nulls, row)) {
            d_radix257_out[slot] = 0ULL;
            continue;
        }
        const uint32_t off = offsets[row];
        const uint32_t len = (lengths != nullptr) ? lengths[row] : (offsets[row + 1u] - off);
        if (len > kRadix257Bytes) local_long = 1u;
        const uint8_t *ptr = (len > 0u && chars != nullptr) ? (chars + off) : nullptr;
        d_radix257_out[slot] = EncodeRadix257(ptr, len);
    }
    if (local_long != 0u) atomicOr(d_has_long_str, 1u);
}

__global__ void BuildRadix257FlexKernel(tqex_gpu_store_internal::FlexStrColDev flex,
                                        const uint32_t *compact_to_row, uint64_t n,
                                        uint64_t *d_radix257_out, uint32_t *d_has_long_str) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_long = 0u;
    for (uint64_t slot = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; slot < n;
         slot += stride) {
        const uint64_t row = (compact_to_row != nullptr) ? static_cast<uint64_t>(compact_to_row[slot]) : slot;
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const auto sp = tqex_gpu_store_internal::ReadFlexStrRowDev(flex, row, sym, slen);
        if (sp.is_null) {
            d_radix257_out[slot] = kFlexNullSentinel;
            continue;
        }
        if (sp.len == 0u) {
            d_radix257_out[slot] = 0ULL;
            continue;
        }
        if (!sp.is_fsst) {
            if (sp.len > kRadix257Bytes) local_long = 1u;
            d_radix257_out[slot] = EncodeRadix257(sp.ptr, sp.len);
        } else {
            bool is_long = false;
            d_radix257_out[slot] = EncodeRadix257Fsst(sp.ptr, sp.len, sym, slen, is_long);
            if (is_long) local_long = 1u;
        }
    }
    if (local_long != 0u) atomicOr(d_has_long_str, 1u);
}

struct TopKVNativeSegCursor {
    uint32_t seg_idx = 0xFFFFFFFFu;
    uint64_t row_start = 0ULL;
    uint64_t row_end = 0ULL;
};

__device__ __forceinline__ void ComputeTopKBlockRowChunk(uint64_t n, uint64_t &row_begin,
                                                         uint64_t &row_end) {
    const uint64_t g = static_cast<uint64_t>(gridDim.x);
    const uint64_t chunk = (n + g - 1ULL) / g;
    row_begin = static_cast<uint64_t>(blockIdx.x) * chunk;
    if (row_begin > n) row_begin = n;
    row_end = row_begin + chunk;
    if (row_end > n) row_end = n;
}

__device__ __forceinline__ uint64_t EncodeTopKVarcharSpan(
    const tqex_tl::VarcharNativeRowSpan &sp, const uint64_t *sym, const uint8_t *slen,
    uint8_t descending) {
    if (sp.is_null != 0u) return kFlexNullSentinel;
    uint64_t raw = 0ULL;
    if (sp.len > 0u) {
        if (!sp.is_fsst) {
            raw = EncodeRadix257(sp.ptr, sp.len);
        } else {
            bool is_long = false;
            raw = EncodeRadix257Fsst(sp.ptr, sp.len, sym, slen, is_long);
        }
    }
    return (descending != 0u) ? (kRadix257Mask57 - raw) : raw;
}

// Evaluates an order-preserving 57-bit Base-257 7-byte prefix key for any raw VARCHAR column
// (flat, native-compressed, or dict-compressed). Returns kFlexNullSentinel for NULL rows.
__device__ __forceinline__ uint64_t EvalTopKVarcharKey0WithCursor(
    const SortKeyColDev &col, uint64_t row, TopKVNativeSegCursor &cur) {
    if (col.is_flex_str != 0u) {
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        if (col.flex_str.kind == 1) {
            if (cur.seg_idx == 0xFFFFFFFFu || row < cur.row_start || row >= cur.row_end) {
                uint32_t r_tmp = 0u;
                const uint32_t sidx =
                    tqex_gpu_store_internal::FindVNativeSegDev(col.flex_str.vn, row, r_tmp);
                if (sidx == 0xFFFFFFFFu) {
                    return kFlexNullSentinel;
                }
                const auto &seg = col.flex_str.vn.d_segs[sidx];
                cur.seg_idx = sidx;
                cur.row_start = seg.row_start;
                cur.row_end = seg.row_start + static_cast<uint64_t>(seg.row_count);
            }
            const uint32_t r_in_seg = static_cast<uint32_t>(row - cur.row_start);
            const auto sp = tqex_gpu_store_internal::ReadVNativeSegRowDev(
                col.flex_str.vn, cur.seg_idx, r_in_seg, sym, slen);
            return EncodeTopKVarcharSpan(sp, sym, slen, col.descending);
        }
        const auto sp = tqex_gpu_store_internal::ReadFlexStrRowDev(col.flex_str, row, sym, slen);
        return EncodeTopKVarcharSpan(sp, sym, slen, col.descending);
    }
    if (!RowValidFlat(col.valid_bits, col.has_nulls, row)) {
        return kFlexNullSentinel;
    }
    const uint8_t *ptr = nullptr;
    uint32_t len = 0u;
    ResolveVarcharSpan(col, row, ptr, len);
    const uint64_t raw = (len > 0u && ptr != nullptr) ? EncodeRadix257(ptr, len) : 0ULL;
    return (col.descending != 0u) ? (kRadix257Mask57 - raw) : raw;
}

// Top-K Pass 0 (VARCHAR): single-pass prefix-key materialization (optional) + block min/max/valid/active.
__global__ void BuildTopKVarcharKey0AndStatsKernel(SortKeyColDev col, uint64_t n,
                                                   const uint64_t *d_filter_mask,
                                                   const uint32_t *d_act_rows,
                                                   uint64_t *d_key0_out, uint64_t *d_blk_min,
                                                   uint64_t *d_blk_max, uint64_t *d_blk_valid,
                                                   uint64_t *d_blk_active) {
    __shared__ uint64_t s_min[kBlockThreads];
    __shared__ uint64_t s_max[kBlockThreads];
    __shared__ uint64_t s_val[kBlockThreads];
    __shared__ uint64_t s_act[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint64_t lmin = UINT64_MAX;
    uint64_t lmax = 0ULL;
    uint64_t lval = 0ULL;
    uint64_t lact = 0ULL;
    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeTopKBlockRowChunk(n, row_begin, row_end);
    TopKVNativeSegCursor cur{};
    for (uint64_t i = row_begin + tid; i < row_end; i += kBlockThreads) {
        if (d_act_rows == nullptr && !FilterBitTest(d_filter_mask, i)) continue;
        ++lact;
        const uint64_t r = d_act_rows ? static_cast<uint64_t>(d_act_rows[i]) : i;
        const uint64_t k = EvalTopKVarcharKey0WithCursor(col, r, cur);
        if (d_key0_out != nullptr) d_key0_out[i] = k;
        if ((k & kFlexNullSentinel) == 0ULL) {
            if (k < lmin) lmin = k;
            if (k > lmax) lmax = k;
            ++lval;
        }
    }
    s_min[tid] = lmin;
    s_max[tid] = lmax;
    s_val[tid] = lval;
    s_act[tid] = lact;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (s_min[tid + s] < s_min[tid]) s_min[tid] = s_min[tid + s];
            if (s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
            s_val[tid] += s_val[tid + s];
            s_act[tid] += s_act[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        d_blk_min[blockIdx.x] = s_min[0];
        d_blk_max[blockIdx.x] = s_max[0];
        d_blk_valid[blockIdx.x] = s_val[0];
        d_blk_active[blockIdx.x] = s_act[0];
    }
}

// Top-K Pass 0 (Fixed / Exact-Lex Dict): Per-block min/max ordered key0, valid, and active counts.
__global__ void TopKKey0StatsKernel(SortKeyColDev col, uint64_t n, const uint64_t *d_filter_mask,
                                    uint64_t *d_blk_min, uint64_t *d_blk_max,
                                    uint64_t *d_blk_valid, uint64_t *d_blk_active) {
    __shared__ uint64_t s_min[kBlockThreads];
    __shared__ uint64_t s_max[kBlockThreads];
    __shared__ uint64_t s_val[kBlockThreads];
    __shared__ uint64_t s_act[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint64_t lmin = UINT64_MAX;
    uint64_t lmax = 0ULL;
    uint64_t lval = 0ULL;
    uint64_t lact = 0ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; r < n; r += stride) {
        if (!FilterBitTest(d_filter_mask, r)) continue;
        ++lact;
        if (!RowValidCol(col, static_cast<uint32_t>(r), r)) continue;
        const uint64_t k = Key0OrderU64(col, r);
        if (k < lmin) lmin = k;
        if (k > lmax) lmax = k;
        ++lval;
    }
    s_min[tid] = lmin;
    s_max[tid] = lmax;
    s_val[tid] = lval;
    s_act[tid] = lact;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (s_min[tid + s] < s_min[tid]) s_min[tid] = s_min[tid + s];
            if (s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
            s_val[tid] += s_val[tid + s];
            s_act[tid] += s_act[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        d_blk_min[blockIdx.x] = s_min[0];
        d_blk_max[blockIdx.x] = s_max[0];
        d_blk_valid[blockIdx.x] = s_val[0];
        d_blk_active[blockIdx.x] = s_act[0];
    }
}

// Top-K Pass 1..P: <= 2048-bin shared-memory radix histogram over active key0 prefix.
__global__ void TopKRadixHistKernel(SortKeyColDev col, uint64_t n, const uint64_t *d_filter_mask,
                                    uint64_t prefix, uint64_t prefix_mask, uint32_t shift,
                                    uint32_t num_bins, unsigned long long *d_hist) {
    __shared__ uint32_t s_hist[kTopKHistBins];
    const uint32_t tid = threadIdx.x;
    for (uint32_t b = tid; b < num_bins; b += kBlockThreads) s_hist[b] = 0u;
    __syncthreads();
    const uint64_t bin_mask = static_cast<uint64_t>(num_bins - 1u);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; r < n; r += stride) {
        if (!FilterBitTest(d_filter_mask, r)) continue;
        if (!RowValidCol(col, static_cast<uint32_t>(r), r)) continue;
        const uint64_t k = Key0OrderU64(col, r);
        if ((k & prefix_mask) != prefix) continue;
        const uint32_t bin = static_cast<uint32_t>((k >> shift) & bin_mask);
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();
    for (uint32_t b = tid; b < num_bins; b += kBlockThreads) {
        if (s_hist[b] != 0u) {
            atomicAdd(&d_hist[b], static_cast<unsigned long long>(s_hist[b]));
        }
    }
}

__global__ void TopKRadixHistPrecompKernel(const uint64_t *d_key0, uint64_t n,
                                           const uint64_t *d_filter_mask, uint64_t prefix,
                                           uint64_t prefix_mask, uint32_t shift, uint32_t num_bins,
                                           unsigned long long *d_hist) {
    __shared__ uint32_t s_hist[kTopKHistBins];
    const uint32_t tid = threadIdx.x;
    for (uint32_t b = tid; b < num_bins; b += kBlockThreads) s_hist[b] = 0u;
    __syncthreads();
    const uint64_t bin_mask = static_cast<uint64_t>(num_bins - 1u);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; r < n; r += stride) {
        if (!FilterBitTest(d_filter_mask, r)) continue;
        const uint64_t k = d_key0[r];
        if ((k & kFlexNullSentinel) != 0ULL) continue;
        if ((k & prefix_mask) != prefix) continue;
        const uint32_t bin = static_cast<uint32_t>((k >> shift) & bin_mask);
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();
    for (uint32_t b = tid; b < num_bins; b += kBlockThreads) {
        if (s_hist[b] != 0u) {
            atomicAdd(&d_hist[b], static_cast<unsigned long long>(s_hist[b]));
        }
    }
}

__global__ void TopKRadixHistVarcharKernel(SortKeyColDev col, uint64_t n,
                                           const uint64_t *d_filter_mask, uint64_t prefix,
                                           uint64_t prefix_mask, uint32_t shift, uint32_t num_bins,
                                           unsigned long long *d_hist) {
    __shared__ uint32_t s_hist[kTopKHistBins];
    const uint32_t tid = threadIdx.x;
    for (uint32_t b = tid; b < num_bins; b += kBlockThreads) s_hist[b] = 0u;
    __syncthreads();
    const uint64_t bin_mask = static_cast<uint64_t>(num_bins - 1u);
    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeTopKBlockRowChunk(n, row_begin, row_end);
    TopKVNativeSegCursor cur{};
    for (uint64_t r = row_begin + tid; r < row_end; r += kBlockThreads) {
        if (!FilterBitTest(d_filter_mask, r)) continue;
        const uint64_t k = EvalTopKVarcharKey0WithCursor(col, r, cur);
        if ((k & kFlexNullSentinel) != 0ULL) continue;
        if ((k & prefix_mask) != prefix) continue;
        const uint32_t bin = static_cast<uint32_t>((k >> shift) & bin_mask);
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();
    for (uint32_t b = tid; b < num_bins; b += kBlockThreads) {
        if (s_hist[b] != 0u) {
            atomicAdd(&d_hist[b], static_cast<unsigned long long>(s_hist[b]));
        }
    }
}

// Top-K Compact Pass: Wave32/wave64-safe Blelloch block scan compacting all active rows within
// threshold (preserving the ENTIRE boundary tie tier for 100% exact multi-key & VARCHAR ordering).
__global__ void TopKCompactCandidatesKernel(SortKeyColDev col, uint64_t n,
                                            const uint64_t *d_filter_mask, uint8_t include_nulls,
                                            uint8_t include_valid, uint64_t thresh_hi,
                                            uint32_t max_out, uint32_t *d_out_rows,
                                            uint32_t *d_out_cnt) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_base;
    __shared__ uint32_t s_any;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; block_row < n;
         block_row += block_stride) {
        const uint64_t row = block_row + tid;
        bool keep = false;
        if (row < n && FilterBitTest(d_filter_mask, row)) {
            const bool valid = RowValidCol(col, static_cast<uint32_t>(row), row);
            if (!valid) {
                keep = (include_nulls != 0u);
            } else if (include_valid != 0u) {
                keep = (Key0OrderU64(col, row) <= thresh_hi);
            }
        }
        if (tid == 0u) s_any = 0u;
        __syncthreads();
        if (keep) s_any = 1u;
        __syncthreads();
        if (s_any != 0u) {
            s_scan[tid] = keep ? 1u : 0u;
            __syncthreads();
            for (uint32_t offset = 1u; offset < kBlockThreads; offset <<= 1u) {
                const uint32_t idx = (tid + 1u) * (offset << 1u) - 1u;
                if (idx < kBlockThreads) s_scan[idx] += s_scan[idx - offset];
                __syncthreads();
            }
            if (tid == 0u) {
                const uint32_t blk_cnt = s_scan[kBlockThreads - 1u];
                s_scan[kBlockThreads - 1u] = 0u;
                s_base = (blk_cnt > 0u) ? atomicAdd(d_out_cnt, blk_cnt) : 0u;
            }
            __syncthreads();
            for (uint32_t offset = kBlockThreads >> 1u; offset > 0u; offset >>= 1u) {
                const uint32_t idx = (tid + 1u) * (offset << 1u) - 1u;
                if (idx < kBlockThreads) {
                    const uint32_t t = s_scan[idx - offset];
                    s_scan[idx - offset] = s_scan[idx];
                    s_scan[idx] += t;
                }
                __syncthreads();
            }
            if (keep) {
                const uint32_t out_pos = s_base + s_scan[tid];
                if (out_pos < max_out) d_out_rows[out_pos] = static_cast<uint32_t>(row);
            }
        }
        __syncthreads();
    }
}

__global__ void TopKCompactPrecompKernel(const uint64_t *d_key0, uint64_t n,
                                         const uint64_t *d_filter_mask,
                                         const uint32_t *d_act_rows, uint8_t include_nulls,
                                         uint8_t include_valid, uint64_t thresh_hi,
                                         uint32_t max_out, uint32_t *d_out_rows,
                                         uint32_t *d_out_cnt) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_base;
    __shared__ uint32_t s_any;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; block_row < n;
         block_row += block_stride) {
        const uint64_t row = block_row + tid;
        bool keep = false;
        if (row < n && FilterBitTest(d_filter_mask, row)) {
            const uint64_t k = d_key0[row];
            if ((k & kFlexNullSentinel) != 0ULL) {
                keep = (include_nulls != 0u);
            } else if (include_valid != 0u) {
                keep = (k <= thresh_hi);
            }
        }
        if (tid == 0u) s_any = 0u;
        __syncthreads();
        if (keep) s_any = 1u;
        __syncthreads();
        if (s_any != 0u) {
            s_scan[tid] = keep ? 1u : 0u;
            __syncthreads();
            for (uint32_t offset = 1u; offset < kBlockThreads; offset <<= 1u) {
                const uint32_t idx = (tid + 1u) * (offset << 1u) - 1u;
                if (idx < kBlockThreads) s_scan[idx] += s_scan[idx - offset];
                __syncthreads();
            }
            if (tid == 0u) {
                const uint32_t blk_cnt = s_scan[kBlockThreads - 1u];
                s_scan[kBlockThreads - 1u] = 0u;
                s_base = (blk_cnt > 0u) ? atomicAdd(d_out_cnt, blk_cnt) : 0u;
            }
            __syncthreads();
            for (uint32_t offset = kBlockThreads >> 1u; offset > 0u; offset >>= 1u) {
                const uint32_t idx = (tid + 1u) * (offset << 1u) - 1u;
                if (idx < kBlockThreads) {
                    const uint32_t t = s_scan[idx - offset];
                    s_scan[idx - offset] = s_scan[idx];
                    s_scan[idx] += t;
                }
                __syncthreads();
            }
            if (keep) {
                const uint32_t out_pos = s_base + s_scan[tid];
                if (out_pos < max_out) {
                    d_out_rows[out_pos] = d_act_rows ? d_act_rows[row] : static_cast<uint32_t>(row);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void TopKCompactVarcharKernel(SortKeyColDev col, uint64_t n,
                                         const uint64_t *d_filter_mask, uint8_t include_nulls,
                                         uint8_t include_valid, uint64_t thresh_hi,
                                         uint32_t max_out, uint32_t *d_out_rows,
                                         uint32_t *d_out_cnt) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_base;
    __shared__ uint32_t s_any;
    const uint32_t tid = threadIdx.x;
    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeTopKBlockRowChunk(n, row_begin, row_end);
    TopKVNativeSegCursor cur{};
    for (uint64_t block_row = row_begin; block_row < row_end; block_row += kBlockThreads) {
        const uint64_t row = block_row + tid;
        bool keep = false;
        if (row < row_end && FilterBitTest(d_filter_mask, row)) {
            const uint64_t k = EvalTopKVarcharKey0WithCursor(col, row, cur);
            if ((k & kFlexNullSentinel) != 0ULL) {
                keep = (include_nulls != 0u);
            } else if (include_valid != 0u) {
                keep = (k <= thresh_hi);
            }
        }
        if (tid == 0u) s_any = 0u;
        __syncthreads();
        if (keep) s_any = 1u;
        __syncthreads();
        if (s_any != 0u) {
            s_scan[tid] = keep ? 1u : 0u;
            __syncthreads();
            for (uint32_t offset = 1u; offset < kBlockThreads; offset <<= 1u) {
                const uint32_t idx = (tid + 1u) * (offset << 1u) - 1u;
                if (idx < kBlockThreads) s_scan[idx] += s_scan[idx - offset];
                __syncthreads();
            }
            if (tid == 0u) {
                const uint32_t blk_cnt = s_scan[kBlockThreads - 1u];
                s_scan[kBlockThreads - 1u] = 0u;
                s_base = (blk_cnt > 0u) ? atomicAdd(d_out_cnt, blk_cnt) : 0u;
            }
            __syncthreads();
            for (uint32_t offset = kBlockThreads >> 1u; offset > 0u; offset >>= 1u) {
                const uint32_t idx = (tid + 1u) * (offset << 1u) - 1u;
                if (idx < kBlockThreads) {
                    const uint32_t t = s_scan[idx - offset];
                    s_scan[idx - offset] = s_scan[idx];
                    s_scan[idx] += t;
                }
                __syncthreads();
            }
            if (keep) {
                const uint32_t out_pos = s_base + s_scan[tid];
                if (out_pos < max_out) d_out_rows[out_pos] = static_cast<uint32_t>(row);
            }
        }
        __syncthreads();
    }
}

// Single-pass 64-bit radix key extraction for <= 62-bit keys (fuses ASC/DESC + NULLS FIRST/LAST).
__global__ void ExtractRadixKey62Kernel(SortKeyColDev col, const uint32_t *d_slots, uint64_t n,
                                        uint64_t *d_keys_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const uint64_t null_key = (col.nulls_last != 0u) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
    const bool desc = (col.descending != 0u);
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride) {
        const uint32_t slot = d_slots[i];
        const uint32_t row = ResolveSlotRow(col, slot);
        if (!RowValidCol(col, slot, row)) {
            d_keys_out[i] = null_key;
        } else {
            const uint64_t v = CanonicalOrderU64(col, slot, row);
            const uint64_t ordered = desc ? (kValMask62 - v) : v;
            d_keys_out[i] = kValidTag62 | ordered;
        }
    }
}

// Value-key extraction for full 64-bit keys (I64 / U64 / F64).
__global__ void ExtractRadixKeyFull64Kernel(SortKeyColDev col, const uint32_t *d_slots,
                                            uint64_t n, uint64_t *d_keys_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const bool desc = (col.descending != 0u);
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride) {
        const uint32_t slot = d_slots[i];
        const uint32_t row = ResolveSlotRow(col, slot);
        if (!RowValidCol(col, slot, row)) {
            d_keys_out[i] = 0ULL;
        } else {
            const uint64_t v = CanonicalOrderU64(col, slot, row);
            d_keys_out[i] = desc ? ~v : v;
        }
    }
}

// Stable 8-bit NULL-rank key extraction for full 64-bit nullable keys.
__global__ void ExtractNullRankKernel(SortKeyColDev col, const uint32_t *d_slots, uint64_t n,
                                      uint8_t *d_null_keys_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const uint8_t null_rank = (col.nulls_last != 0u) ? 1u : 0u;
    const uint8_t valid_rank = (col.nulls_last != 0u) ? 0u : 1u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride) {
        const uint32_t slot = d_slots[i];
        const uint32_t row = ResolveSlotRow(col, slot);
        d_null_keys_out[i] = RowValidCol(col, slot, row) ? valid_rank : null_rank;
    }
}

// Exact mixed-type multi-key device comparator (1..16 keys, I128, long/compressed VARCHAR, floats).
struct MultiKeyRowCompare {
    const SortKeyColDev *keys;
    uint32_t num_keys;
    uint8_t stable_tiebreak;

    __host__ __device__ inline int CompareKeyValue(const SortKeyColDev &col, uint32_t slot_a,
                                                   uint32_t slot_b, uint32_t row_a,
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
            const uint64_t ra = col.radix257_keys[slot_a] & ~kFlexNullSentinel;
            const uint64_t rb = col.radix257_keys[slot_b] & ~kFlexNullSentinel;
            if (ra != rb) return (ra < rb) ? -1 : 1;
            if (col.is_flex_str != 0u) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
                const uint64_t *sym_a = nullptr, *sym_b = nullptr;
                const uint8_t *slen_a = nullptr, *slen_b = nullptr;
                const auto sa =
                    tqex_gpu_store_internal::ReadFlexStrRowDev(col.flex_str, row_a, sym_a, slen_a);
                const auto sb =
                    tqex_gpu_store_internal::ReadFlexStrRowDev(col.flex_str, row_b, sym_b, slen_b);
                if (!sa.is_fsst && !sb.is_fsst) {
                    if (sa.len <= kRadix257Bytes && sb.len <= kRadix257Bytes) return 0;
                    const uint32_t min_len = (sa.len < sb.len) ? sa.len : sb.len;
                    for (uint32_t i = kRadix257Bytes; i < min_len; ++i) {
                        if (sa.ptr[i] != sb.ptr[i]) return (sa.ptr[i] < sb.ptr[i]) ? -1 : 1;
                    }
                    return (sa.len < sb.len) ? -1 : ((sa.len > sb.len) ? 1 : 0);
                }
                if (sa.is_fsst && !sb.is_fsst) {
                    return tqex_tl::FsstCompareFlat(sa.ptr, 0u, sa.len, sym_a, slen_a, sb.ptr,
                                                    sb.len);
                }
                if (!sa.is_fsst && sb.is_fsst) {
                    return -tqex_tl::FsstCompareFlat(sb.ptr, 0u, sb.len, sym_b, slen_b, sa.ptr,
                                                     sa.len);
                }
                return tqex_tl::FsstCompareFsst(sa.ptr, 0u, sa.len, sym_a, slen_a, sb.ptr, 0u,
                                                sb.len, sym_b, slen_b);
#else
                return 0;
#endif
            }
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
        const uint64_t ka = CanonicalOrderU64(col, slot_a, row_a);
        const uint64_t kb = CanonicalOrderU64(col, slot_b, row_b);
        return (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
    }

    __host__ __device__ inline bool operator()(uint32_t slot_a, uint32_t slot_b) const {
        for (uint32_t k = 0u; k < num_keys; ++k) {
            const SortKeyColDev &col = keys[k];
            const uint32_t row_a = ResolveSlotRow(col, slot_a);
            const uint32_t row_b = ResolveSlotRow(col, slot_b);
            const bool va = RowValidCol(col, slot_a, row_a);
            const bool vb = RowValidCol(col, slot_b, row_b);
            if (va != vb) {
                return (col.nulls_last != 0u) ? va : !va;
            }
            if (!va) continue;
            const int cmp = CompareKeyValue(col, slot_a, slot_b, row_a, row_b);
            if (cmp != 0) {
                return (col.descending != 0u) ? (cmp > 0) : (cmp < 0);
            }
        }
        if (stable_tiebreak != 0u) {
            return ResolveSlotRow(keys[0], slot_a) < ResolveSlotRow(keys[0], slot_b);
        }
        return false;
    }
};

enum class TopKPreFilterStatus {
    kFallback = 0,
    kCompacted = 1,
    kEmptyResult = 2,
};

int32_t CountActiveRowsDevice(const uint64_t *d_filter, uint64_t n, int32_t device_id,
                              uint64_t &active_out) {
    active_out = 0ULL;
    if (n == 0ULL) return TQEX_SORT_OK;
    const uint64_t num_words = (n + 63ULL) >> 6u;
    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, kScratchAlign,
                                                   device_id);
    if (!sc || !sc.Ensure(kScratchAlign, 64u, device_id)) return TQEX_SORT_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TQEX_SORT_ERR_KERNEL_LAUNCH;

    auto *d_total = reinterpret_cast<unsigned long long *>(sc.d_base());
    if (HipFail(hipMemsetAsync(d_total, 0, sizeof(unsigned long long), stream))) {
        return TQEX_SORT_ERR_KERNEL_LAUNCH;
    }
    const uint32_t grid = std::min<uint32_t>(GridBlocksFor(num_words), 2048u);
    CountBitmaskActiveKernel<<<grid, kBlockThreads, 0, stream>>>(d_filter, n, num_words, d_total);
    auto *h_total = reinterpret_cast<unsigned long long *>(sc.h_meta());
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_total, d_total, sizeof(unsigned long long), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_SORT_ERR_KERNEL_LAUNCH;
    }
    active_out = static_cast<uint64_t>(*h_total);
    return TQEX_SORT_OK;
}

// GPU Top-K radix-histogram pre-filter on primary key0 (with optional LSB-first row filter mask).
// Preserves the entire boundary tie tier at the K-th key0 boundary for 100% exact multi-key order.
TopKPreFilterStatus TryTopKPreFilter(const SortKeyColDev &k0, uint64_t n,
                                     const uint64_t *d_filter_mask, uint64_t offset_m,
                                     uint64_t limit_k, uint8_t stable_tiebreak, int32_t device_id,
                                     std::vector<uint32_t> &h_cand_rows_out,
                                     uint64_t &h_active_count_out, bool &h_has_active_count_out) {
    h_cand_rows_out.clear();
    h_active_count_out = 0ULL;
    h_has_active_count_out = false;
    const uint64_t target_k = offset_m + limit_k;
    const uint64_t compact_cap = std::min<uint64_t>(n / 4ULL, kTopKMaxCompactCap);
    if (compact_cap < target_k) return TopKPreFilterStatus::kFallback;

    const uint32_t stats_grid = std::min<uint32_t>(GridBlocksFor(n), kTopKStatsMaxBlocks);
    size_t temp_sort_rows = 0u;
    if (stable_tiebreak != 0u) {
        if (HipFail(tqex_tcr_prim::RadixSortKeys(nullptr, temp_sort_rows,
                                                 static_cast<const uint32_t *>(nullptr),
                                                 static_cast<uint32_t *>(nullptr),
                                                 static_cast<size_t>(compact_cap), false,
                                                 nullptr))) {
            return TopKPreFilterStatus::kFallback;
        }
    }
    const size_t temp_sort_alloc = AlignUp(std::max<size_t>(temp_sort_rows, kScratchAlign));
    const size_t cand_bytes = AlignUp(static_cast<size_t>(compact_cap) * sizeof(uint32_t));
    const size_t need_dev_base =
        AlignUp(static_cast<size_t>(stats_grid) * sizeof(uint64_t)) * 4u +
        AlignUp(static_cast<size_t>(kTopKHistBins) * sizeof(unsigned long long)) +
        kScratchAlign * 2u + cand_bytes * (stable_tiebreak ? 2u : 1u) +
        (stable_tiebreak ? temp_sort_alloc : 0u);
    const size_t need_host = std::max<size_t>(
        AlignUp(static_cast<size_t>(stats_grid) * sizeof(uint64_t) * 4u, 64u),
        AlignUp(static_cast<size_t>(kTopKHistBins) * sizeof(unsigned long long), 64u)) + 64u;

    const bool is_raw_varchar = (k0.dtype == TQEX_TCR_VARCHAR && k0.use_exact_lex_dict == 0u);
    bool use_cached_key0 = false;
    bool use_compact_key0 = false;
    uint64_t compact_act_n = 0ULL;
    size_t num_fwords = 0u;
    size_t temp_fscan_alloc = 0u;
    size_t key0_bytes = 0u;
    size_t need_dev_cached = need_dev_base;
    constexpr size_t kMaxCachedKey0Bytes = 192ULL << 20;
    if (is_raw_varchar && !MulOverflow(static_cast<size_t>(n), sizeof(uint64_t), &key0_bytes)) {
        if (key0_bytes <= kMaxCachedKey0Bytes) {
            const size_t key0_aligned = AlignUp(key0_bytes == 0u ? kScratchAlign : key0_bytes);
            if (!AddOverflow(need_dev_base, key0_aligned, &need_dev_cached) &&
                need_dev_cached <= tqex_arena_pool::kPrimaryHeavyMaxResidentBytes) {
                use_cached_key0 = true;
            }
        } else if (d_filter_mask != nullptr && n <= 0xFFFFFFFFULL) {
            if (CountActiveRowsDevice(d_filter_mask, n, device_id, compact_act_n) == TQEX_SORT_OK) {
                if (compact_act_n == 0ULL || offset_m >= compact_act_n || limit_k == 0ULL) {
                    h_active_count_out = compact_act_n;
                    h_has_active_count_out = true;
                    return TopKPreFilterStatus::kEmptyResult;
                }
                if (compact_act_n <= 20000000ULL && compact_act_n * 2ULL < n) {
                    num_fwords = static_cast<size_t>((n + 63ULL) >> 6u);
                    size_t temp_fscan = 0u;
                    if (!HipFail(tqex_tcr_prim::ExclusiveSum(
                            nullptr, temp_fscan, static_cast<const uint32_t *>(nullptr),
                            static_cast<uint32_t *>(nullptr), num_fwords, nullptr))) {
                        temp_fscan_alloc = AlignUp(std::max<size_t>(temp_fscan, kScratchAlign));
                        const size_t extra =
                            AlignUp(static_cast<size_t>(compact_act_n) * sizeof(uint32_t)) +
                            AlignUp(static_cast<size_t>(compact_act_n) * sizeof(uint64_t)) +
                            AlignUp(num_fwords * sizeof(uint32_t)) * 2u + temp_fscan_alloc;
                        if (!AddOverflow(need_dev_base, extra, &need_dev_cached) &&
                            need_dev_cached <= tqex_arena_pool::kPrimaryHeavyMaxResidentBytes) {
                            use_compact_key0 = true;
                            use_cached_key0 = true;
                        }
                    }
                }
            }
        }
    }

    DefaultStreamFence fence;
    tqex_arena_pool::ExecSlotLease sc;
    if (use_cached_key0) {
        sc = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need_dev_cached), need_dev_cached,
                                                  device_id);
        if (!sc || !sc.Ensure(need_dev_cached, need_host, device_id)) {
            sc.Release();
            use_cached_key0 = false;
            use_compact_key0 = false;
        }
    }
    if (!use_cached_key0) {
        sc = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need_dev_base), need_dev_base,
                                                  device_id);
        if (!sc || !sc.Ensure(need_dev_base, need_host, device_id)) {
            return TopKPreFilterStatus::kFallback;
        }
    }

    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TopKPreFilterStatus::kFallback;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_blk_min = ba.Alloc<uint64_t>(stats_grid);
    auto *d_blk_max = ba.Alloc<uint64_t>(stats_grid);
    auto *d_blk_val = ba.Alloc<uint64_t>(stats_grid);
    auto *d_blk_act = ba.Alloc<uint64_t>(stats_grid);
    auto *d_hist = ba.Alloc<unsigned long long>(kTopKHistBins);
    auto *d_cand_cnt = ba.Alloc<uint32_t>(1u);
    auto *d_cand_a = ba.Alloc<uint32_t>(static_cast<size_t>(compact_cap));
    auto *d_cand_b = stable_tiebreak ? ba.Alloc<uint32_t>(static_cast<size_t>(compact_cap)) : nullptr;
    void *d_temp_sort = stable_tiebreak ? ba.AllocBytes(temp_sort_alloc) : nullptr;
    uint32_t *d_act_rows =
        use_compact_key0 ? ba.Alloc<uint32_t>(static_cast<size_t>(compact_act_n)) : nullptr;
    uint64_t *d_key0 =
        use_cached_key0
            ? ba.Alloc<uint64_t>(static_cast<size_t>(use_compact_key0 ? compact_act_n : n))
            : nullptr;
    if (!d_blk_min || !d_blk_max || !d_blk_val || !d_blk_act || !d_hist || !d_cand_cnt ||
        !d_cand_a || (stable_tiebreak && (!d_cand_b || !d_temp_sort)) ||
        (use_compact_key0 && !d_act_rows) || (use_cached_key0 && !d_key0)) {
        return TopKPreFilterStatus::kFallback;
    }

    uint64_t eff_n = n;
    const uint64_t *eff_filter = d_filter_mask;
    if (use_compact_key0) {
        auto *d_wc = ba.Alloc<uint32_t>(num_fwords);
        auto *d_wo = ba.Alloc<uint32_t>(num_fwords);
        void *d_fs = ba.AllocBytes(temp_fscan_alloc);
        if (!d_wc || !d_wo || !d_fs) return TopKPreFilterStatus::kFallback;
        const uint32_t wg = GridBlocksFor(num_fwords);
        BitmaskWordCountsKernel<<<wg, kBlockThreads, 0, stream>>>(d_filter_mask, n, num_fwords, d_wc);
        size_t exec_fscan = temp_fscan_alloc;
        if (HipFail(hipGetLastError()) ||
            HipFail(tqex_tcr_prim::ExclusiveSum(d_fs, exec_fscan, d_wc, d_wo, num_fwords, stream))) {
            return TopKPreFilterStatus::kFallback;
        }
        BitmaskExpandToRowIdsKernel<<<wg, kBlockThreads, 0, stream>>>(
            d_filter_mask, n, num_fwords, d_wo, d_act_rows);
        if (HipFail(hipGetLastError())) return TopKPreFilterStatus::kFallback;
        eff_n = compact_act_n;
        eff_filter = nullptr;
    }
    const uint32_t eff_stats_grid = std::min<uint32_t>(GridBlocksFor(eff_n), stats_grid);

    // Pass 0: min/max ordered key0, valid count & active count (plus optional VARCHAR key0 cache).
    if (is_raw_varchar) {
        BuildTopKVarcharKey0AndStatsKernel<<<eff_stats_grid, kBlockThreads, 0, stream>>>(
            k0, eff_n, eff_filter, d_act_rows, d_key0, d_blk_min, d_blk_max, d_blk_val, d_blk_act);
    } else {
        TopKKey0StatsKernel<<<eff_stats_grid, kBlockThreads, 0, stream>>>(
            k0, eff_n, eff_filter, d_blk_min, d_blk_max, d_blk_val, d_blk_act);
    }
    if (HipFail(hipGetLastError())) return TopKPreFilterStatus::kFallback;

    auto *h_min_arr = reinterpret_cast<uint64_t *>(sc.h_meta());
    auto *h_max_arr = h_min_arr + eff_stats_grid;
    auto *h_val_arr = h_max_arr + eff_stats_grid;
    auto *h_act_arr = h_val_arr + eff_stats_grid;
    const size_t blk_bytes = static_cast<size_t>(eff_stats_grid) * sizeof(uint64_t);
    if (HipFail(hipMemcpyAsync(h_min_arr, d_blk_min, blk_bytes, hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipMemcpyAsync(h_max_arr, d_blk_max, blk_bytes, hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipMemcpyAsync(h_val_arr, d_blk_val, blk_bytes, hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipMemcpyAsync(h_act_arr, d_blk_act, blk_bytes, hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TopKPreFilterStatus::kFallback;
    }

    uint64_t min_key = UINT64_MAX;
    uint64_t max_key = 0ULL;
    uint64_t valid_cnt = 0ULL;
    uint64_t active_cnt = 0ULL;
    for (uint32_t b = 0u; b < eff_stats_grid; ++b) {
        active_cnt += h_act_arr[b];
        if (h_val_arr[b] > 0ULL) {
            if (h_min_arr[b] < min_key) min_key = h_min_arr[b];
            if (h_max_arr[b] > max_key) max_key = h_max_arr[b];
            valid_cnt += h_val_arr[b];
        }
    }
    h_active_count_out = active_cnt;
    h_has_active_count_out = true;

    if (active_cnt == 0ULL || offset_m >= active_cnt || limit_k == 0ULL) {
        return TopKPreFilterStatus::kEmptyResult;
    }

    const uint64_t eff_target_k = std::min<uint64_t>(target_k, active_cnt);
    const uint64_t null_cnt = active_cnt - valid_cnt;
    const uint64_t early_exit_cap =
        std::min<uint64_t>(compact_cap, std::max<uint64_t>(eff_target_k * 4ULL, 4096ULL));

    uint8_t include_nulls = 0u;
    uint8_t include_valid = 0u;
    uint64_t thresh_hi = 0ULL;
    uint64_t cand_total = 0ULL;

    if (active_cnt <= compact_cap && active_cnt <= early_exit_cap) {
        include_nulls = (null_cnt > 0ULL) ? 1u : 0u;
        include_valid = (valid_cnt > 0ULL) ? 1u : 0u;
        thresh_hi = UINT64_MAX;
        cand_total = active_cnt;
    } else if (k0.nulls_last == 0u && null_cnt >= eff_target_k) {
        if (null_cnt > compact_cap) return TopKPreFilterStatus::kFallback;
        include_nulls = 1u;
        include_valid = 0u;
        cand_total = null_cnt;
    } else if (k0.nulls_last != 0u && valid_cnt < eff_target_k) {
        if (active_cnt > compact_cap) return TopKPreFilterStatus::kFallback;
        include_nulls = 1u;
        include_valid = (valid_cnt > 0ULL) ? 1u : 0u;
        thresh_hi = UINT64_MAX;
        cand_total = active_cnt;
    } else {
        include_nulls = (k0.nulls_last == 0u && null_cnt > 0ULL) ? 1u : 0u;
        include_valid = 1u;
        const uint64_t base_nulls = include_nulls ? null_cnt : 0ULL;
        const uint64_t need_valid = eff_target_k - base_nulls;
        const uint64_t diff = min_key ^ max_key;

        if (diff == 0ULL) {
            thresh_hi = min_key;
            cand_total = base_nulls + valid_cnt;
        } else {
            int bit_hi = 63;
            while (bit_hi > 0 && ((diff >> bit_hi) & 1ULL) == 0ULL) --bit_hi;
            uint64_t prefix_mask = (bit_hi == 63) ? 0ULL : (~0ULL << (bit_hi + 1));
            uint64_t prefix = min_key & prefix_mask;
            uint64_t strict_lt_cnt = 0ULL;
            uint64_t win_cnt = valid_cnt;
            const uint32_t hist_grid = std::min<uint32_t>(GridBlocksFor(eff_n), 2048u);
            auto *h_hist = reinterpret_cast<unsigned long long *>(sc.h_meta());

            while (bit_hi >= 0) {
                const int bits = (bit_hi + 1 >= kTopKHistBits) ? kTopKHistBits : (bit_hi + 1);
                const int shift = bit_hi + 1 - bits;
                const uint32_t num_bins = 1u << bits;
                if (HipFail(hipMemsetAsync(d_hist, 0,
                                           static_cast<size_t>(num_bins) *
                                               sizeof(unsigned long long),
                                           stream))) {
                    return TopKPreFilterStatus::kFallback;
                }
                if (use_cached_key0) {
                    TopKRadixHistPrecompKernel<<<hist_grid, kBlockThreads, 0, stream>>>(
                        d_key0, eff_n, eff_filter, prefix, prefix_mask,
                        static_cast<uint32_t>(shift), num_bins, d_hist);
                } else if (is_raw_varchar) {
                    TopKRadixHistVarcharKernel<<<hist_grid, kBlockThreads, 0, stream>>>(
                        k0, n, d_filter_mask, prefix, prefix_mask, static_cast<uint32_t>(shift),
                        num_bins, d_hist);
                } else {
                    TopKRadixHistKernel<<<hist_grid, kBlockThreads, 0, stream>>>(
                        k0, n, d_filter_mask, prefix, prefix_mask, static_cast<uint32_t>(shift),
                        num_bins, d_hist);
                }
                if (HipFail(hipGetLastError()) ||
                    HipFail(hipMemcpyAsync(h_hist, d_hist,
                                           static_cast<size_t>(num_bins) *
                                               sizeof(unsigned long long),
                                           hipMemcpyDeviceToHost, stream)) ||
                    HipFail(hipStreamSynchronize(stream))) {
                    return TopKPreFilterStatus::kFallback;
                }

                uint64_t cum = strict_lt_cnt;
                uint32_t win_bin = num_bins - 1u;
                for (uint32_t b = 0u; b < num_bins; ++b) {
                    if (cum + static_cast<uint64_t>(h_hist[b]) >= need_valid) {
                        win_bin = b;
                        break;
                    }
                    cum += static_cast<uint64_t>(h_hist[b]);
                }
                strict_lt_cnt = cum;
                win_cnt = static_cast<uint64_t>(h_hist[win_bin]);
                prefix |= (static_cast<uint64_t>(win_bin) << shift);
                prefix_mask |= (static_cast<uint64_t>(num_bins - 1u) << shift);
                thresh_hi = prefix | ((shift == 0) ? 0ULL : ((1ULL << shift) - 1ULL));
                cand_total = base_nulls + strict_lt_cnt + win_cnt;
                bit_hi = shift - 1;
                if (cand_total <= early_exit_cap) break;
            }
        }
    }

    if (cand_total < eff_target_k || cand_total > compact_cap) {
        return TopKPreFilterStatus::kFallback;
    }

    if (HipFail(hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream))) {
        return TopKPreFilterStatus::kFallback;
    }
    if (use_cached_key0) {
        TopKCompactPrecompKernel<<<GridBlocksFor(eff_n), kBlockThreads, 0, stream>>>(
            d_key0, eff_n, eff_filter, d_act_rows, include_nulls, include_valid, thresh_hi,
            static_cast<uint32_t>(compact_cap), d_cand_a, d_cand_cnt);
    } else if (is_raw_varchar) {
        const uint32_t compact_grid = std::min<uint32_t>(GridBlocksFor(n), 2048u);
        TopKCompactVarcharKernel<<<compact_grid, kBlockThreads, 0, stream>>>(
            k0, n, d_filter_mask, include_nulls, include_valid, thresh_hi,
            static_cast<uint32_t>(compact_cap), d_cand_a, d_cand_cnt);
    } else {
        TopKCompactCandidatesKernel<<<GridBlocksFor(n), kBlockThreads, 0, stream>>>(
            k0, n, d_filter_mask, include_nulls, include_valid, thresh_hi,
            static_cast<uint32_t>(compact_cap), d_cand_a, d_cand_cnt);
    }
    if (HipFail(hipGetLastError())) return TopKPreFilterStatus::kFallback;

    auto *h_cnt = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(h_cnt, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TopKPreFilterStatus::kFallback;
    }
    const uint32_t actual_cnt = *h_cnt;
    if (static_cast<uint64_t>(actual_cnt) < eff_target_k ||
        static_cast<uint64_t>(actual_cnt) > compact_cap) {
        return TopKPreFilterStatus::kFallback;
    }

    uint32_t *d_final_cands = d_cand_a;
    if (stable_tiebreak != 0u && actual_cnt > 1u) {
        size_t exec_sort = temp_sort_alloc;
        if (HipFail(tqex_tcr_prim::RadixSortKeys(d_temp_sort, exec_sort, d_cand_a, d_cand_b,
                                                 static_cast<size_t>(actual_cnt), false, stream))) {
            return TopKPreFilterStatus::kFallback;
        }
        d_final_cands = d_cand_b;
    }

    h_cand_rows_out.resize(actual_cnt);
    if (HipFail(hipMemcpyAsync(h_cand_rows_out.data(), d_final_cands,
                               static_cast<size_t>(actual_cnt) * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        h_cand_rows_out.clear();
        return TopKPreFilterStatus::kFallback;
    }
    return TopKPreFilterStatus::kCompacted;
}

int32_t RunMultiKeySort(SortKeyColDev *keys_host, const TqexSortPlanDesc *plan,
                        uint32_t num_raw_varchar, bool has_i128, bool has_nullable_full64,
                        uint64_t sort_n, const uint32_t *h_compact_rows_or_null,
                        const uint64_t *d_filter_mask_or_null, uint64_t total_table_rows,
                        uint64_t slice_begin, uint64_t slice_count, uint32_t *d_out_row_ids,
                        int32_t device_id,
                        const uint32_t *d_external_out_map_or_null = nullptr) {
    const size_t n_sz = static_cast<size_t>(sort_n);
    const bool use_host_compact = (h_compact_rows_or_null != nullptr);
    const bool use_filter_compact = (!use_host_compact && d_filter_mask_or_null != nullptr);
    const bool use_compact = use_host_compact || use_filter_compact;
    const size_t num_filter_words =
        use_filter_compact ? static_cast<size_t>((total_table_rows + 63ULL) >> 6u) : 0u;

    size_t temp_radix64 = 0u, temp_radix8 = 0u, temp_merge = 0u, temp_word_scan = 0u;
    if (use_filter_compact &&
        HipFail(tqex_tcr_prim::ExclusiveSum(nullptr, temp_word_scan,
                                            static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), num_filter_words,
                                            nullptr))) {
        return TQEX_SORT_ERR_KERNEL_LAUNCH;
    }
    if (sort_n > 1ULL) {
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
    }

    const size_t temp_alloc = AlignUp(
        std::max({temp_radix64, temp_radix8, temp_merge, temp_word_scan, kScratchAlign}));
    const bool may_use_radix = (sort_n > 1ULL) && !has_i128;
    const size_t keys_desc_bytes = TQEX_SORT_V2_MAX_KEYS * sizeof(SortKeyColDev);

    size_t need_dev = AlignUp(keys_desc_bytes) + kScratchAlign * 2u + temp_alloc;
    auto add_arr = [&](size_t cnt, size_t elem) -> bool {
        size_t b = 0u;
        if (MulOverflow(cnt, elem, &b)) return false;
        return !AddOverflow(need_dev, AlignUp(b == 0u ? kScratchAlign : b), &need_dev);
    };
    if (!add_arr(n_sz, sizeof(uint32_t)) || !add_arr(n_sz, sizeof(uint32_t))) {
        return TQEX_SORT_ERR_DEVICE_ALLOC;
    }
    if (use_compact && !add_arr(n_sz, sizeof(uint32_t))) {
        return TQEX_SORT_ERR_DEVICE_ALLOC;
    }
    if (use_filter_compact &&
        (!add_arr(num_filter_words, sizeof(uint32_t)) ||
         !add_arr(num_filter_words, sizeof(uint32_t)))) {
        return TQEX_SORT_ERR_DEVICE_ALLOC;
    }
    if (sort_n > 1ULL) {
        for (uint32_t i = 0u; i < num_raw_varchar; ++i) {
            if (!add_arr(n_sz, sizeof(uint64_t))) return TQEX_SORT_ERR_DEVICE_ALLOC;
        }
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

    const size_t need_host = AlignUp(keys_desc_bytes, 64u) + 64u;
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
    uint32_t *d_compact_to_row = use_compact ? ba.Alloc<uint32_t>(n_sz) : nullptr;
    uint32_t *d_word_counts =
        use_filter_compact ? ba.Alloc<uint32_t>(num_filter_words) : nullptr;
    uint32_t *d_word_offs =
        use_filter_compact ? ba.Alloc<uint32_t>(num_filter_words) : nullptr;
    uint64_t *d_rad_in = may_use_radix ? ba.Alloc<uint64_t>(n_sz) : nullptr;
    uint64_t *d_rad_out = may_use_radix ? ba.Alloc<uint64_t>(n_sz) : nullptr;
    uint8_t *d_null_in = (may_use_radix && has_nullable_full64) ? ba.Alloc<uint8_t>(n_sz) : nullptr;
    uint8_t *d_null_out =
        (may_use_radix && has_nullable_full64) ? ba.Alloc<uint8_t>(n_sz) : nullptr;
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_keys_desc || !d_long_str_flag || !d_rows_a || !d_rows_b || !d_temp ||
        (use_compact && !d_compact_to_row) ||
        (use_filter_compact && (!d_word_counts || !d_word_offs)) ||
        (may_use_radix && (!d_rad_in || !d_rad_out)) ||
        (may_use_radix && has_nullable_full64 && (!d_null_in || !d_null_out))) {
        return TQEX_SORT_ERR_DEVICE_ALLOC;
    }

    if (use_host_compact) {
        if (HipFail(hipMemcpyAsync(d_compact_to_row, h_compact_rows_or_null,
                                   n_sz * sizeof(uint32_t), hipMemcpyHostToDevice, stream))) {
            return TQEX_SORT_ERR_KERNEL_LAUNCH;
        }
    } else if (use_filter_compact) {
        const uint32_t word_grid = GridBlocksFor(num_filter_words);
        BitmaskWordCountsKernel<<<word_grid, kBlockThreads, 0, stream>>>(
            d_filter_mask_or_null, total_table_rows, num_filter_words, d_word_counts);
        if (HipFail(hipGetLastError())) return TQEX_SORT_ERR_KERNEL_LAUNCH;
        size_t exec_scan = temp_alloc;
        if (HipFail(tqex_tcr_prim::ExclusiveSum(d_temp, exec_scan, d_word_counts, d_word_offs,
                                                num_filter_words, stream))) {
            return TQEX_SORT_ERR_KERNEL_LAUNCH;
        }
        BitmaskExpandToRowIdsKernel<<<word_grid, kBlockThreads, 0, stream>>>(
            d_filter_mask_or_null, total_table_rows, num_filter_words, d_word_offs,
            d_compact_to_row);
        if (HipFail(hipGetLastError())) return TQEX_SORT_ERR_KERNEL_LAUNCH;
    }
    if (use_compact) {
        for (uint32_t k = 0u; k < plan->num_keys; ++k) {
            keys_host[k].compact_to_row = d_compact_to_row;
        }
    }

    const uint32_t grid = GridBlocksFor(sort_n);
    FillArangeU32Kernel<<<grid, kBlockThreads, 0, stream>>>(d_rows_a, sort_n);
    if (HipFail(hipGetLastError())) return TQEX_SORT_ERR_KERNEL_LAUNCH;

    uint32_t *d_sorted_slots = d_rows_a;
    if (sort_n > 1ULL) {
        bool has_long_varchar = false;
        if (num_raw_varchar > 0u) {
            if (HipFail(hipMemsetAsync(d_long_str_flag, 0, sizeof(uint32_t), stream))) {
                return TQEX_SORT_ERR_KERNEL_LAUNCH;
            }
            for (uint32_t k = 0u; k < plan->num_keys; ++k) {
                if (keys_host[k].dtype == TQEX_TCR_VARCHAR &&
                    keys_host[k].use_exact_lex_dict == 0u) {
                    uint64_t *d_r257 = ba.Alloc<uint64_t>(n_sz);
                    if (!d_r257) return TQEX_SORT_ERR_DEVICE_ALLOC;
                    keys_host[k].radix257_keys = d_r257;
                    if (keys_host[k].is_flex_str != 0u) {
                        BuildRadix257FlexKernel<<<grid, kBlockThreads, 0, stream>>>(
                            keys_host[k].flex_str, keys_host[k].compact_to_row, sort_n, d_r257,
                            d_long_str_flag);
                    } else {
                        BuildRadix257Kernel<<<grid, kBlockThreads, 0, stream>>>(
                            static_cast<const uint8_t *>(keys_host[k].data), keys_host[k].offsets,
                            keys_host[k].lengths, keys_host[k].valid_bits, keys_host[k].has_nulls,
                            keys_host[k].compact_to_row, sort_n, d_r257, d_long_str_flag);
                    }
                    if (HipFail(hipGetLastError())) return TQEX_SORT_ERR_KERNEL_LAUNCH;
                }
            }
            auto *h_long = reinterpret_cast<uint32_t *>(sc.h_meta() + AlignUp(keys_desc_bytes, 64u));
            if (HipFail(hipMemcpyAsync(h_long, d_long_str_flag, sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TQEX_SORT_ERR_KERNEL_LAUNCH;
            }
            has_long_varchar = (*h_long != 0u);
        }

        const bool use_merge_sort = has_i128 || has_long_varchar;

        if (!use_merge_sort) {
            uint32_t *d_cur = d_rows_a;
            uint32_t *d_nxt = d_rows_b;
            for (int32_t k = static_cast<int32_t>(plan->num_keys) - 1; k >= 0; --k) {
                const SortKeyColDev &col = keys_host[k];
                if (FitsIn62Bits(col.dtype, col.use_exact_lex_dict)) {
                    ExtractRadixKey62Kernel<<<grid, kBlockThreads, 0, stream>>>(col, d_cur, sort_n,
                                                                                d_rad_in);
                    if (HipFail(hipGetLastError())) return TQEX_SORT_ERR_KERNEL_LAUNCH;
                    size_t exec_temp = temp_alloc;
                    if (HipFail(tqex_tcr_prim::RadixSortPairs(d_temp, exec_temp, d_rad_in,
                                                              d_rad_out, d_cur, d_nxt, n_sz, false,
                                                              stream))) {
                        return TQEX_SORT_ERR_KERNEL_LAUNCH;
                    }
                    std::swap(d_cur, d_nxt);
                } else {
                    ExtractRadixKeyFull64Kernel<<<grid, kBlockThreads, 0, stream>>>(col, d_cur,
                                                                                    sort_n,
                                                                                    d_rad_in);
                    if (HipFail(hipGetLastError())) return TQEX_SORT_ERR_KERNEL_LAUNCH;
                    size_t exec_temp = temp_alloc;
                    if (HipFail(tqex_tcr_prim::RadixSortPairs(d_temp, exec_temp, d_rad_in,
                                                              d_rad_out, d_cur, d_nxt, n_sz, false,
                                                              stream))) {
                        return TQEX_SORT_ERR_KERNEL_LAUNCH;
                    }
                    std::swap(d_cur, d_nxt);

                    if (col.has_nulls != 0u) {
                        ExtractNullRankKernel<<<grid, kBlockThreads, 0, stream>>>(col, d_cur,
                                                                                  sort_n,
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
            d_sorted_slots = d_cur;
        } else {
            std::memcpy(sc.h_meta(), keys_host, keys_desc_bytes);
            if (HipFail(hipMemcpyAsync(d_keys_desc, sc.h_meta(), keys_desc_bytes,
                                       hipMemcpyHostToDevice, stream))) {
                return TQEX_SORT_ERR_KERNEL_LAUNCH;
            }
            FillArangeU32Kernel<<<grid, kBlockThreads, 0, stream>>>(d_rows_b, sort_n);
            if (HipFail(hipGetLastError())) return TQEX_SORT_ERR_KERNEL_LAUNCH;

            const MultiKeyRowCompare cmp{d_keys_desc, plan->num_keys, plan->stable_tiebreak};
            size_t exec_merge = temp_alloc;
            if (HipFail(tqex_tcr_prim::MergeSortPairs(d_temp, exec_merge, d_rows_a, d_rows_b, n_sz,
                                                      cmp, stream))) {
                return TQEX_SORT_ERR_KERNEL_LAUNCH;
            }
            d_sorted_slots = d_rows_a;
        }
    }

    const uint32_t *d_out_map = use_compact ? d_compact_to_row : d_external_out_map_or_null;
    if (d_out_map != nullptr) {
        MapSlotsToRowsKernel<<<GridBlocksFor(slice_count), kBlockThreads, 0, stream>>>(
            d_sorted_slots + slice_begin, d_out_map, slice_count, d_out_row_ids);
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TQEX_SORT_ERR_KERNEL_LAUNCH;
        }
    } else {
        if (HipFail(hipMemcpyAsync(d_out_row_ids, d_sorted_slots + slice_begin,
                                   static_cast<size_t>(slice_count) * sizeof(uint32_t),
                                   hipMemcpyDeviceToDevice, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_SORT_ERR_KERNEL_LAUNCH;
        }
    }
    return TQEX_SORT_OK;
}

struct PreparedSortExprKey {
    TqexExprProgramDesc prog{};
    tqex_expr::ExprProgramMeta meta{};
    tqex_expr::ExprDeviceCol inputs[tqex_expr_inline::kInlineMaxInputs]{};
    uint32_t num_inputs = 0u;
    uint32_t key_idx = 0u;
    uint8_t out_dtype = 0u;
};

int32_t ResolvePlainSortKeyCol(const TqexTcrTableDesc *input_table, const TqexSortKeySpec &ks,
                               uint64_t n, int32_t device_id,
                               std::vector<std::shared_ptr<void>> &pins, SortKeyColDev &kc_out,
                               uint32_t &num_raw_varchar_inout, bool &has_i128_inout,
                               bool &has_nullable_full64_inout) {
    if (ks.collation_is_non_binary != 0u) return TQEX_SORT_ERR_NON_BINARY_COLLATION;
    if (ks.col_idx >= input_table->num_cols) return TQEX_SORT_ERR_INVALID_ARG;

    const TqexTcrColumnView &v = input_table->cols[ks.col_idx];
    if (!IsValidDType(v.dtype) || v.row_count != n) return TQEX_SORT_ERR_INVALID_ARG;

    const bool is_dict = (ks.use_exact_lex_dict != 0u);
    SortKeyColDev kc{};
    kc.dtype = v.dtype;
    kc.descending = ((ks.order_flags & TQEX_TCR_ORDER_DESC) != 0u) ? 1u : 0u;
    kc.nulls_last = ((ks.order_flags & TQEX_TCR_ORDER_NULLS_LAST) != 0u) ? 1u : 0u;
    kc.use_exact_lex_dict = is_dict ? 1u : 0u;

    if (v.storage_kind == TQEX_TCR_STORAGE_FLAT) {
        if (is_dict) {
            if (v.dtype != TQEX_TCR_VARCHAR && v.dtype != TQEX_TCR_U32 && v.dtype != TQEX_TCR_I32) {
                return TQEX_SORT_ERR_INVALID_ARG;
            }
            if (n > 0ULL && !v.data) return TQEX_SORT_ERR_INVALID_ARG;
        } else if (v.dtype == TQEX_TCR_VARCHAR) {
            if (n > 0ULL && (!v.offsets || (v.byte_count > 0ULL && !v.data))) {
                return TQEX_SORT_ERR_INVALID_ARG;
            }
            ++num_raw_varchar_inout;
        } else {
            if (n > 0ULL && !v.data) return TQEX_SORT_ERR_INVALID_ARG;
        }
        kc.data = v.data;
        kc.offsets = v.offsets;
        kc.lengths = v.lengths;
        kc.valid_bits = v.valid_bits;
        kc.byte_count = v.byte_count;
        kc.has_nulls = (v.valid_bits != nullptr) ? 1u : 0u;
    } else if (v.storage_kind == TQEX_TCR_STORAGE_FIXED_COMP_REF) {
        if (is_dict || v.dtype == TQEX_TCR_VARCHAR || v.dtype == TQEX_TCR_I128) {
            return TQEX_SORT_ERR_UNSUPPORTED;
        }
        if (n > 0ULL) {
            if (device_id != 0) return TQEX_SORT_ERR_UNSUPPORTED;
            const uint64_t ref_rows = (v.ref_table_rows != 0ULL) ? v.ref_table_rows : n;
            tqex_gpu_store::ColKey ck{v.ref_table_hash, ref_rows, v.ref_col_idx, 0u};
            auto entry = tqex_gpu_store_internal::Store().Find(ck);
            if (!entry) return TQEX_SORT_ERR_INVALID_ARG;
            auto ff = tqex_gpu_store_internal::ResolveFixedColView(ck, entry, nullptr);
            if (!ff || !ff->d_data || ff->rows < n) return TQEX_SORT_ERR_INVALID_ARG;
            if (ff->width != 1u && ff->width != 2u && ff->width != 4u && ff->width != 8u) {
                return TQEX_SORT_ERR_UNSUPPORTED;
            }
            if ((v.dtype == TQEX_TCR_F32 && ff->width != 4u) ||
                (v.dtype == TQEX_TCR_F64 && ff->width != 8u)) {
                return TQEX_SORT_ERR_UNSUPPORTED;
            }
            pins.push_back(std::move(entry));
            pins.push_back(ff);
            kc.data = ff->d_data;
            kc.valid_u8 = (ff->has_null && ff->d_valid != nullptr) ? ff->d_valid : nullptr;
            kc.has_nulls = (kc.valid_u8 != nullptr) ? 1u : 0u;
            kc.valid_is_u8 = (kc.valid_u8 != nullptr) ? 1u : 0u;
            kc.fixed_width = ff->width;
        }
    } else if (v.storage_kind == TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF ||
               v.storage_kind == TQEX_TCR_STORAGE_VARCHAR_DICT_REF) {
        if (is_dict || v.dtype != TQEX_TCR_VARCHAR) return TQEX_SORT_ERR_UNSUPPORTED;
        ++num_raw_varchar_inout;
        kc.is_flex_str = 1u;
        if (n > 0ULL) {
            if (device_id != 0) return TQEX_SORT_ERR_UNSUPPORTED;
            const uint64_t ref_rows = (v.ref_table_rows != 0ULL) ? v.ref_table_rows : n;
            tqex_gpu_store::ColKey ck{v.ref_table_hash, ref_rows, v.ref_col_idx, 0u};
            auto entry = tqex_gpu_store_internal::Store().Find(ck);
            if (!entry) return TQEX_SORT_ERR_INVALID_ARG;
            const auto flex = tqex_gpu_store_internal::MakeFlexStrColDev(entry.get());
            if (flex.kind != 1 && flex.kind != 2) return TQEX_SORT_ERR_UNSUPPORTED;
            if (flex.kind == 1) {
                if (!entry->vnative || entry->vnative->total_rows < n) {
                    return TQEX_SORT_ERR_INVALID_ARG;
                }
                kc.has_nulls =
                    (entry->vnative->has_null || entry->vnative->null_rows > 0ULL) ? 1u : 0u;
            } else {
                if (!entry->vdict || entry->vdict->total_rows < n) {
                    return TQEX_SORT_ERR_INVALID_ARG;
                }
                kc.has_nulls = (entry->vdict->null_rows > 0ULL) ? 1u : 0u;
            }
            pins.push_back(std::move(entry));
            kc.flex_str = flex;
        }
    } else {
        return TQEX_SORT_ERR_UNSUPPORTED;
    }

    if (v.dtype == TQEX_TCR_I128) has_i128_inout = true;
    if (kc.has_nulls != 0u && !FitsIn62Bits(kc.dtype, kc.use_exact_lex_dict) &&
        kc.dtype != TQEX_TCR_I128) {
        has_nullable_full64_inout = true;
    }
    kc_out = kc;
    return TQEX_SORT_OK;
}

int32_t PrepareInlineSortExprKey(const TqexExprProgramDesc *src_prog,
                                 const TqexTcrTableDesc *input_table, uint32_t key_idx,
                                 int32_t device_id, std::vector<std::shared_ptr<void>> &pins,
                                 PreparedSortExprKey &out) {
    out = PreparedSortExprKey{};
    if (!src_prog) return TQEX_SORT_ERR_INVALID_ARG;
    if (src_prog->collation_is_non_binary != 0u) return TQEX_SORT_ERR_NON_BINARY_COLLATION;
    if (src_prog->num_instructions == 0u ||
        src_prog->num_instructions > TQEX_EXPR_MAX_INSTRUCTIONS) {
        return TQEX_SORT_ERR_INVALID_ARG;
    }
    if (src_prog->num_inputs > input_table->num_cols) {
        return TQEX_SORT_ERR_INVALID_ARG;
    }

    // Remap ONLY columns actually referenced by TQEX_EOP_COLUMN into compact slots [0..num_used-1]
    // so tables with >32 columns or unrelated VARCHAR/I128 columns work seamlessly with inline E3.
    uint32_t used_orig_cols[tqex_expr_inline::kInlineMaxInputs]{};
    TqexTcrColumnView used_views[tqex_expr_inline::kInlineMaxInputs]{};
    uint32_t num_used = 0u;

    out.prog = *src_prog;
    const uint32_t max_col =
        (src_prog->num_inputs > 0u) ? static_cast<uint32_t>(src_prog->num_inputs)
                                    : input_table->num_cols;
    for (uint16_t pc = 0u; pc < out.prog.num_instructions; ++pc) {
        TqexExprInstr &ins = out.prog.instructions[pc];
        if (ins.opcode != TQEX_EOP_COLUMN) continue;
        const uint32_t orig_c = ins.src0_reg;
        if (orig_c >= max_col || orig_c >= input_table->num_cols) {
            return TQEX_SORT_ERR_INVALID_ARG;
        }
        uint32_t dense = num_used;
        for (uint32_t s = 0u; s < num_used; ++s) {
            if (used_orig_cols[s] == orig_c) {
                dense = s;
                break;
            }
        }
        if (dense == num_used) {
            if (num_used >= tqex_expr_inline::kInlineMaxInputs) {
                return TQEX_SORT_ERR_UNSUPPORTED;
            }
            used_orig_cols[num_used] = orig_c;
            used_views[num_used] = input_table->cols[orig_c];
            ++num_used;
        }
        ins.src0_reg = static_cast<uint8_t>(dense);
    }
    out.prog.num_inputs = static_cast<uint8_t>(num_used);

    if (!tqex_expr_inline::CanInlineEvalFixedProgram(
            &out.prog, (num_used > 0u) ? used_views : nullptr, num_used, input_table->row_count,
            out.meta)) {
        return TQEX_SORT_ERR_UNSUPPORTED;
    }
    if (FixedWidthForSortDType(static_cast<int32_t>(out.prog.output_dtype)) == 0u) {
        return TQEX_SORT_ERR_UNSUPPORTED;
    }
    for (uint32_t s = 0u; s < num_used; ++s) {
        const int32_t rrc = tqex_expr::ResolveDeviceCol(
            used_views[s], input_table->row_count, device_id, pins, out.inputs[s]);
        if (rrc == TQEX_EXPR_ERR_UNSUPPORTED) return TQEX_SORT_ERR_UNSUPPORTED;
        if (rrc != TQEX_EXPR_OK) return TQEX_SORT_ERR_INVALID_ARG;
    }
    out.num_inputs = num_used;
    out.key_idx = key_idx;
    out.out_dtype = out.prog.output_dtype;
    return TQEX_SORT_OK;
}

int32_t CompactFilterBitmaskToDeviceRows(const uint64_t *d_filter, uint64_t total_rows,
                                         uint32_t *d_out_surv_rows, int32_t device_id) {
    const size_t num_words = static_cast<size_t>((total_rows + 63ULL) >> 6u);
    if (num_words == 0u) return TQEX_SORT_OK;
    size_t temp_scan = 0u;
    if (HipFail(tqex_tcr_prim::ExclusiveSum(nullptr, temp_scan,
                                            static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), num_words,
                                            nullptr))) {
        return TQEX_SORT_ERR_KERNEL_LAUNCH;
    }
    const size_t temp_alloc = AlignUp(std::max<size_t>(temp_scan, kScratchAlign));
    size_t need_dev = temp_alloc;
    size_t wc_bytes = 0u;
    if (MulOverflow(num_words, sizeof(uint32_t), &wc_bytes) ||
        AddOverflow(need_dev, AlignUp(wc_bytes == 0u ? kScratchAlign : wc_bytes) * 2u, &need_dev)) {
        return TQEX_SORT_ERR_DEVICE_ALLOC;
    }
    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need_dev), need_dev, device_id);
    if (!sc || !sc.Ensure(need_dev, 64u, device_id)) return TQEX_SORT_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TQEX_SORT_ERR_KERNEL_LAUNCH;
    guard.dirty = true;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_word_counts = ba.Alloc<uint32_t>(num_words);
    auto *d_word_offs = ba.Alloc<uint32_t>(num_words);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_word_counts || !d_word_offs || !d_temp) return TQEX_SORT_ERR_DEVICE_ALLOC;

    const uint32_t word_grid = GridBlocksFor(num_words);
    BitmaskWordCountsKernel<<<word_grid, kBlockThreads, 0, stream>>>(
        d_filter, total_rows, num_words, d_word_counts);
    if (HipFail(hipGetLastError())) return TQEX_SORT_ERR_KERNEL_LAUNCH;
    size_t exec_scan = temp_alloc;
    if (HipFail(tqex_tcr_prim::ExclusiveSum(d_temp, exec_scan, d_word_counts, d_word_offs,
                                            num_words, stream))) {
        return TQEX_SORT_ERR_KERNEL_LAUNCH;
    }
    BitmaskExpandToRowIdsKernel<<<word_grid, kBlockThreads, 0, stream>>>(
        d_filter, total_rows, num_words, d_word_offs, d_out_surv_rows);
    if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
        return TQEX_SORT_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    return TQEX_SORT_OK;
}

} // namespace
} // namespace tqex_sort_v2

// ---------------------------------------------------------------------------
// Exported Pure-C ABI Entry Points
// ---------------------------------------------------------------------------

extern "C" {

uint32_t tqex_sort_v2_abi_version_v1(void) {
    return TQEX_SORT_V2_ABI_VERSION;
}

int32_t tqex_sort_v2_multi_key_filtered_v1(const TqexTcrTableDesc *input_table,
                                           const TqexSortPlanDesc *plan,
                                           const uint64_t *d_filter_bitmask_or_null,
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

    const int32_t drc = ValidateDevice(device_id);
    if (drc != TQEX_SORT_OK) return drc;

    std::vector<std::shared_ptr<void>> pins;
    SortKeyColDev keys_host[TQEX_SORT_V2_MAX_KEYS]{};
    uint32_t num_raw_varchar = 0u;
    bool has_i128 = false;
    bool has_nullable_full64 = false;

    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        const int32_t krc = ResolvePlainSortKeyCol(
            input_table, plan->keys[k], n, device_id, pins, keys_host[k], num_raw_varchar,
            has_i128, has_nullable_full64);
        if (krc != TQEX_SORT_OK) return krc;
    }

    if (n == 0ULL || (plan->has_limit != 0u && (plan->offset_m >= n || plan->limit_k == 0ULL))) {
        *h_out_count = 0ULL;
        return TQEX_SORT_OK;
    }

    if (d_filter_bitmask_or_null == nullptr && n == 1ULL) {
        if (!d_out_row_ids) return TQEX_SORT_ERR_INVALID_ARG;
        const uint32_t zero_row = 0u;
        if (HipFail(hipMemcpy(d_out_row_ids, &zero_row, sizeof(uint32_t), hipMemcpyHostToDevice))) {
            return TQEX_SORT_ERR_KERNEL_LAUNCH;
        }
        *h_out_count = 1ULL;
        return TQEX_SORT_OK;
    }

    // Fast GPU Top-K radix-histogram pre-filter for bounded LIMIT+OFFSET <= 65536 on large tables
    // for any <= 64-bit fixed/numeric/temporal/bool key (flat or compressed) or VARCHAR key
    // (flat, native-compressed, dict-compressed, or exact-lex dict), with optional row filter mask.
    const bool eligible_topk =
        (plan->has_limit != 0u) && (plan->offset_m <= kTopKMaxTargetK) &&
        (plan->limit_k <= kTopKMaxTargetK - plan->offset_m) &&
        (plan->offset_m + plan->limit_k > 0ULL) && (n > kTopKMinRows) &&
        (keys_host[0].dtype != TQEX_TCR_I128);

    std::vector<uint32_t> h_cand_rows;
    uint64_t active_cnt = n;
    bool has_active_cnt = (d_filter_bitmask_or_null == nullptr);

    if (eligible_topk) {
        const TopKPreFilterStatus st = TryTopKPreFilter(
            keys_host[0], n, d_filter_bitmask_or_null, plan->offset_m, plan->limit_k,
            plan->stable_tiebreak, device_id, h_cand_rows, active_cnt, has_active_cnt);
        if (st == TopKPreFilterStatus::kEmptyResult) {
            *h_out_count = 0ULL;
            return TQEX_SORT_OK;
        }
        if (st == TopKPreFilterStatus::kCompacted) {
            const uint64_t slice_begin = plan->offset_m;
            const uint64_t slice_count =
                std::min<uint64_t>(plan->limit_k, active_cnt - plan->offset_m);
            if (slice_count == 0ULL) {
                *h_out_count = 0ULL;
                return TQEX_SORT_OK;
            }
            if (!d_out_row_ids) return TQEX_SORT_ERR_INVALID_ARG;
            const int32_t src = RunMultiKeySort(
                keys_host, plan, num_raw_varchar, has_i128, has_nullable_full64,
                static_cast<uint64_t>(h_cand_rows.size()), h_cand_rows.data(), nullptr, n,
                slice_begin, slice_count, d_out_row_ids, device_id);
            if (src != TQEX_SORT_OK) return src;
            *h_out_count = slice_count;
            return TQEX_SORT_OK;
        }
    }

    if (!has_active_cnt) {
        const int32_t crc = CountActiveRowsDevice(d_filter_bitmask_or_null, n, device_id, active_cnt);
        if (crc != TQEX_SORT_OK) return crc;
    }

    uint64_t slice_begin = 0ULL;
    uint64_t slice_count = active_cnt;
    if (plan->has_limit != 0u) {
        if (plan->offset_m >= active_cnt || plan->limit_k == 0ULL) {
            slice_begin = active_cnt;
            slice_count = 0ULL;
        } else {
            slice_begin = plan->offset_m;
            slice_count = std::min<uint64_t>(plan->limit_k, active_cnt - plan->offset_m);
        }
    }
    if (slice_count == 0ULL) {
        *h_out_count = 0ULL;
        return TQEX_SORT_OK;
    }
    if (!d_out_row_ids) return TQEX_SORT_ERR_INVALID_ARG;

    const int32_t src = RunMultiKeySort(keys_host, plan, num_raw_varchar, has_i128,
                                        has_nullable_full64, active_cnt, nullptr,
                                        d_filter_bitmask_or_null, n, slice_begin, slice_count,
                                        d_out_row_ids, device_id);
    if (src != TQEX_SORT_OK) return src;
    *h_out_count = slice_count;
    return TQEX_SORT_OK;
}

int32_t tqex_sort_v2_multi_key_v1(const TqexTcrTableDesc *input_table,
                                  const TqexSortPlanDesc *plan,
                                  uint32_t *d_out_row_ids,
                                  uint64_t *h_out_count,
                                  int32_t device_id) {
    return tqex_sort_v2_multi_key_filtered_v1(input_table, plan, nullptr, d_out_row_ids,
                                              h_out_count, device_id);
}

int32_t tqex_sort_v2_multi_key_expr_filtered_v1(
    const TqexTcrTableDesc *input_table,
    const TqexSortPlanDesc *plan,
    const TqexExprProgramDesc *const *key_expr_progs_or_null,
    const uint64_t *d_filter_bitmask_or_null,
    uint32_t *d_out_row_ids,
    uint64_t *h_out_count,
    int32_t device_id) {
    using namespace tqex_sort_v2;
    if (!input_table || !plan || !h_out_count) return TQEX_SORT_ERR_INVALID_ARG;
    *h_out_count = 0ULL;

    if (plan->num_keys == 0u || plan->num_keys > TQEX_SORT_V2_MAX_KEYS || !plan->keys) {
        return TQEX_SORT_ERR_INVALID_ARG;
    }

    bool any_expr = false;
    if (key_expr_progs_or_null != nullptr) {
        for (uint32_t k = 0u; k < plan->num_keys; ++k) {
            if (key_expr_progs_or_null[k] != nullptr) {
                any_expr = true;
                break;
            }
        }
    }
    if (!any_expr) {
        return tqex_sort_v2_multi_key_filtered_v1(input_table, plan, d_filter_bitmask_or_null,
                                                  d_out_row_ids, h_out_count, device_id);
    }

    if (input_table->num_cols > 0u && !input_table->cols) {
        return TQEX_SORT_ERR_INVALID_ARG;
    }
    const uint64_t n = input_table->row_count;
    if (n > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TQEX_SORT_ERR_UNSUPPORTED;
    }
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TQEX_SORT_OK) return drc;

    // Validate and resolve all plain & inline-E3 expression sort keys outside any ExecSlotLease.
    std::vector<std::shared_ptr<void>> pins;
    SortKeyColDev keys_host[TQEX_SORT_V2_MAX_KEYS]{};
    bool is_expr_key[TQEX_SORT_V2_MAX_KEYS]{};
    std::vector<PreparedSortExprKey> expr_keys;
    expr_keys.reserve(plan->num_keys);

    uint32_t num_raw_varchar = 0u;
    bool has_i128 = false;
    bool has_nullable_full64 = false;

    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        const TqexSortKeySpec &ks = plan->keys[k];
        const TqexExprProgramDesc *prog = key_expr_progs_or_null[k];
        if (prog == nullptr) {
            if (input_table->num_cols == 0u) return TQEX_SORT_ERR_INVALID_ARG;
            const int32_t krc = ResolvePlainSortKeyCol(
                input_table, ks, n, device_id, pins, keys_host[k], num_raw_varchar, has_i128,
                has_nullable_full64);
            if (krc != TQEX_SORT_OK) return krc;
        } else {
            if (ks.collation_is_non_binary != 0u) return TQEX_SORT_ERR_NON_BINARY_COLLATION;
            if (ks.use_exact_lex_dict != 0u) return TQEX_SORT_ERR_UNSUPPORTED;
            PreparedSortExprKey pk{};
            const int32_t prc =
                PrepareInlineSortExprKey(prog, input_table, k, device_id, pins, pk);
            if (prc != TQEX_SORT_OK) return prc;
            is_expr_key[k] = true;
            SortKeyColDev kc{};
            kc.dtype = static_cast<int32_t>(pk.out_dtype);
            kc.descending = ((ks.order_flags & TQEX_TCR_ORDER_DESC) != 0u) ? 1u : 0u;
            kc.nulls_last = ((ks.order_flags & TQEX_TCR_ORDER_NULLS_LAST) != 0u) ? 1u : 0u;
            keys_host[k] = kc;
            expr_keys.push_back(pk);
        }
    }

    if (n == 0ULL || (plan->has_limit != 0u && (plan->offset_m >= n || plan->limit_k == 0ULL))) {
        *h_out_count = 0ULL;
        return TQEX_SORT_OK;
    }

    uint64_t active_cnt = n;
    if (d_filter_bitmask_or_null != nullptr) {
        const int32_t crc =
            CountActiveRowsDevice(d_filter_bitmask_or_null, n, device_id, active_cnt);
        if (crc != TQEX_SORT_OK) return crc;
    }

    uint64_t slice_begin = 0ULL;
    uint64_t slice_count = active_cnt;
    if (plan->has_limit != 0u) {
        if (plan->offset_m >= active_cnt || plan->limit_k == 0ULL) {
            slice_begin = active_cnt;
            slice_count = 0ULL;
        } else {
            slice_begin = plan->offset_m;
            slice_count = std::min<uint64_t>(plan->limit_k, active_cnt - plan->offset_m);
        }
    }
    if (active_cnt == 0ULL || slice_count == 0ULL) {
        *h_out_count = 0ULL;
        return TQEX_SORT_OK;
    }
    if (!d_out_row_ids) return TQEX_SORT_ERR_INVALID_ARG;

    // RAII temporary buffers for compacted surviving row IDs and evaluated compact expression keys.
    ScopedSortDevBufs temp_bufs;
    uint32_t *d_surv_row_ids = nullptr;
    if (d_filter_bitmask_or_null != nullptr) {
        d_surv_row_ids = temp_bufs.Alloc<uint32_t>(static_cast<size_t>(active_cnt));
        if (!d_surv_row_ids) return TQEX_SORT_ERR_DEVICE_ALLOC;
        const int32_t xrc = CompactFilterBitmaskToDeviceRows(
            d_filter_bitmask_or_null, n, d_surv_row_ids, device_id);
        if (xrc != TQEX_SORT_OK) return xrc;
    }

    const size_t num_expr = expr_keys.size();
    std::vector<void *> d_expr_data(num_expr, nullptr);
    std::vector<uint8_t *> d_expr_valid(num_expr, nullptr);
    for (size_t e = 0u; e < num_expr; ++e) {
        const size_t elem_w = FixedWidthForSortDType(static_cast<int32_t>(expr_keys[e].out_dtype));
        size_t data_bytes = 0u;
        if (elem_w == 0u || MulOverflow(static_cast<size_t>(active_cnt), elem_w, &data_bytes)) {
            return TQEX_SORT_ERR_DEVICE_ALLOC;
        }
        d_expr_data[e] = temp_bufs.AllocBytes(data_bytes);
        d_expr_valid[e] = temp_bufs.Alloc<uint8_t>(static_cast<size_t>(active_cnt));
        if (!d_expr_data[e] || !d_expr_valid[e]) return TQEX_SORT_ERR_DEVICE_ALLOC;
    }

    // Evaluate all expression sort keys over surviving rows [0..active_cnt) in one scoped lease.
    std::vector<uint32_t> h_any_null(num_expr, 0u);
    uint32_t h_overflow = 0u;
    {
        size_t need_dev = kScratchAlign * 4u;
        size_t need_host = 0u;
        const size_t per_expr_dev = AlignUp(sizeof(TqexExprProgramDesc)) +
                                    AlignUp(sizeof(tqex_expr::ExprProgramMeta)) +
                                    AlignUp(tqex_expr_inline::kInlineMaxInputs *
                                            sizeof(tqex_expr::ExprDeviceCol));
        if (MulOverflow(num_expr, per_expr_dev, &need_host) ||
            AddOverflow(need_dev, need_host, &need_dev)) {
            return TQEX_SORT_ERR_DEVICE_ALLOC;
        }
        const size_t host_bytes =
            AlignUp(sizeof(TqexExprProgramDesc), 64u) +
            AlignUp(sizeof(tqex_expr::ExprProgramMeta), 64u) +
            AlignUp(tqex_expr_inline::kInlineMaxInputs * sizeof(tqex_expr::ExprDeviceCol), 64u) +
            AlignUp((num_expr + 1u) * sizeof(uint32_t), 64u);

        DefaultStreamFence fence;
        auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need_dev), need_dev, device_id);
        if (!sc || !sc.Ensure(need_dev, host_bytes, device_id)) {
            return TQEX_SORT_ERR_DEVICE_ALLOC;
        }
        hipStream_t stream = sc.stream();
        StreamSyncGuard guard(stream);
        if (!fence.Wait(stream)) return TQEX_SORT_ERR_KERNEL_LAUNCH;
        guard.dirty = true;

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        auto *d_flags = ba.Alloc<uint32_t>(num_expr + 1u);
        if (!d_flags) return TQEX_SORT_ERR_DEVICE_ALLOC;
        if (HipFail(hipMemsetAsync(d_flags, 0, (num_expr + 1u) * sizeof(uint32_t), stream))) {
            return TQEX_SORT_ERR_KERNEL_LAUNCH;
        }
        uint32_t *d_ovf_flag = d_flags + num_expr;
        const uint32_t eval_grid = GridBlocksFor(active_cnt);

        for (size_t e = 0u; e < num_expr; ++e) {
            const PreparedSortExprKey &pk = expr_keys[e];
            auto *d_prog = ba.Alloc<TqexExprProgramDesc>(1u);
            auto *d_meta = ba.Alloc<tqex_expr::ExprProgramMeta>(1u);
            tqex_expr::ExprDeviceCol *d_in =
                (pk.num_inputs > 0u) ? ba.Alloc<tqex_expr::ExprDeviceCol>(pk.num_inputs) : nullptr;
            if (!d_prog || !d_meta || (pk.num_inputs > 0u && !d_in)) {
                return TQEX_SORT_ERR_DEVICE_ALLOC;
            }
            if (HipFail(hipMemcpyAsync(d_prog, &pk.prog, sizeof(TqexExprProgramDesc),
                                       hipMemcpyHostToDevice, stream)) ||
                HipFail(hipMemcpyAsync(d_meta, &pk.meta, sizeof(tqex_expr::ExprProgramMeta),
                                       hipMemcpyHostToDevice, stream)) ||
                (pk.num_inputs > 0u &&
                 HipFail(hipMemcpyAsync(d_in, pk.inputs,
                                        static_cast<size_t>(pk.num_inputs) *
                                            sizeof(tqex_expr::ExprDeviceCol),
                                        hipMemcpyHostToDevice, stream)))) {
                return TQEX_SORT_ERR_KERNEL_LAUNCH;
            }
            tqex_expr_inline::ExprInlineProgramRef ref{};
            ref.d_prog = d_prog;
            ref.d_meta = d_meta;
            ref.d_inputs = d_in;
            ref.num_inputs = pk.num_inputs;
            ref.active = 1u;
            ref.output_dtype = pk.out_dtype;

            EvalExprSortKeyFilteredKernel<<<eval_grid, kBlockThreads, 0, stream>>>(
                ref, d_surv_row_ids, active_cnt, d_expr_data[e], d_expr_valid[e], d_flags + e,
                d_ovf_flag);
            if (HipFail(hipGetLastError())) return TQEX_SORT_ERR_KERNEL_LAUNCH;
        }

        auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipMemcpyAsync(h_flags, d_flags, (num_expr + 1u) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_SORT_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        for (size_t e = 0u; e < num_expr; ++e) h_any_null[e] = h_flags[e];
        h_overflow = h_flags[num_expr];
    }

    // Fail closed to caller's EvalExpr + standard sort on checked arithmetic overflow so DuckDB
    // raises the exact OutOfRangeException.
    if (h_overflow != 0u) {
        return TQEX_SORT_ERR_UNSUPPORTED;
    }

    for (size_t e = 0u; e < num_expr; ++e) {
        const uint32_t k = expr_keys[e].key_idx;
        SortKeyColDev &kc = keys_host[k];
        kc.data = d_expr_data[e];
        kc.valid_u8 = (h_any_null[e] != 0u) ? d_expr_valid[e] : nullptr;
        kc.has_nulls = (h_any_null[e] != 0u) ? 1u : 0u;
        kc.valid_is_u8 = (h_any_null[e] != 0u) ? 1u : 0u;
        if (kc.has_nulls != 0u && !FitsIn62Bits(kc.dtype, 0u) && kc.dtype != TQEX_TCR_I128) {
            has_nullable_full64 = true;
        }
    }

    // Fast GPU Top-K radix-histogram pre-filter over compact surviving slots [0..active_cnt)
    // whenever key0 is directly slot-indexed (expression key0 or unfiltered plain key0).
    const bool eligible_topk =
        (plan->has_limit != 0u) && (plan->offset_m <= kTopKMaxTargetK) &&
        (plan->limit_k <= kTopKMaxTargetK - plan->offset_m) &&
        (plan->offset_m + plan->limit_k > 0ULL) && (active_cnt > kTopKMinRows) &&
        (keys_host[0].dtype != TQEX_TCR_I128) &&
        (is_expr_key[0] || d_surv_row_ids == nullptr);

    if (eligible_topk) {
        std::vector<uint32_t> h_cand_slots;
        uint64_t topk_active = active_cnt;
        bool topk_has_active = true;
        const TopKPreFilterStatus st = TryTopKPreFilter(
            keys_host[0], active_cnt, nullptr, plan->offset_m, plan->limit_k,
            plan->stable_tiebreak, device_id, h_cand_slots, topk_active, topk_has_active);
        if (st == TopKPreFilterStatus::kEmptyResult) {
            *h_out_count = 0ULL;
            return TQEX_SORT_OK;
        }
        if (st == TopKPreFilterStatus::kCompacted) {
            const uint64_t cand_cnt = static_cast<uint64_t>(h_cand_slots.size());
            auto *d_topk_slots = temp_bufs.Alloc<uint32_t>(static_cast<size_t>(cand_cnt));
            uint32_t *d_topk_orig = d_topk_slots;
            if (!d_topk_slots) return TQEX_SORT_ERR_DEVICE_ALLOC;
            if (d_surv_row_ids != nullptr) {
                d_topk_orig = temp_bufs.Alloc<uint32_t>(static_cast<size_t>(cand_cnt));
                if (!d_topk_orig) return TQEX_SORT_ERR_DEVICE_ALLOC;
            }
            {
                DefaultStreamFence fence;
                auto sc = tqex_arena_pool::ArenaPool().Acquire(
                    tqex_arena_pool::ExecLane::FAST, kScratchAlign, device_id);
                if (!sc) return TQEX_SORT_ERR_DEVICE_ALLOC;
                hipStream_t stream = sc.stream();
                StreamSyncGuard guard(stream);
                if (!fence.Wait(stream)) return TQEX_SORT_ERR_KERNEL_LAUNCH;
                guard.dirty = true;
                if (HipFail(hipMemcpyAsync(d_topk_slots, h_cand_slots.data(),
                                           static_cast<size_t>(cand_cnt) * sizeof(uint32_t),
                                           hipMemcpyHostToDevice, stream))) {
                    return TQEX_SORT_ERR_KERNEL_LAUNCH;
                }
                if (d_surv_row_ids != nullptr) {
                    MapSlotsToRowsKernel<<<GridBlocksFor(cand_cnt), kBlockThreads, 0, stream>>>(
                        d_topk_slots, d_surv_row_ids, cand_cnt, d_topk_orig);
                    if (HipFail(hipGetLastError())) return TQEX_SORT_ERR_KERNEL_LAUNCH;
                }
                if (HipFail(hipStreamSynchronize(stream))) return TQEX_SORT_ERR_KERNEL_LAUNCH;
                guard.dirty = false;
            }
            for (uint32_t k = 0u; k < plan->num_keys; ++k) {
                keys_host[k].compact_to_row = is_expr_key[k] ? d_topk_slots : d_topk_orig;
            }
            const int32_t src = RunMultiKeySort(
                keys_host, plan, num_raw_varchar, has_i128, has_nullable_full64, cand_cnt, nullptr,
                nullptr, n, slice_begin, slice_count, d_out_row_ids, device_id, d_topk_orig);
            if (src != TQEX_SORT_OK) return src;
            *h_out_count = slice_count;
            return TQEX_SORT_OK;
        }
    }

    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        keys_host[k].compact_to_row = is_expr_key[k] ? nullptr : d_surv_row_ids;
    }
    const int32_t src = RunMultiKeySort(keys_host, plan, num_raw_varchar, has_i128,
                                        has_nullable_full64, active_cnt, nullptr, nullptr, n,
                                        slice_begin, slice_count, d_out_row_ids, device_id,
                                        d_surv_row_ids);
    if (src != TQEX_SORT_OK) return src;
    *h_out_count = slice_count;
    return TQEX_SORT_OK;
}

} // extern "C"
