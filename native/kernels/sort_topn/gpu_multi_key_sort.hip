// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch General Unbounded Multi-Key Mixed-Type GPU Sort & Bounded TopN.
// Exports:
//   - tqex_sort_v2_abi_version_v1
//   - tqex_sort_v2_multi_key_v1
//   - tqex_sort_v2_multi_key_filtered_v1
//   - tqex_sort_v2_multi_key_expr_filtered_v1
// Supports 1..16 mixed keys (I8..I64, U8..U64, BOOL, I128/DECIMAL(38,s), F32/F64 with strict
// DuckDB 1.3.0 total order -Inf < finite < +Inf < NaN and -0.0 == +0.0, Exact-Lex dict VARCHAR,
// Base-257 7-byte radix key + localized exact tie-breaker VARCHAR, direct COL_FIXED_COMP decode,
// and inline E3 expression sort keys), single-pass sample-threshold Top-K with multi-key boundary
// tie-cascading, per-key ASC/DESC and NULLS FIRST/NULLS LAST, stable tiebreak, LIMIT/OFFSET,
// and fail-closed non-binary collation guards. Portable across NVIDIA and AMD ROCm HIP.

#include "expr_engine/expr_vm_device_eval.hpp"
#include "include/tqex_sort_v2_c_api.h"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/gpu_device_profile.hpp"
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

namespace tqex_gpu_store_internal {
std::shared_ptr<GpuFixedCol> LookupFixedCompMruFlat(
    const std::shared_ptr<GpuFixedCompCol> &owner_sp);
}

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
constexpr int kTopKHistBits = 16;
constexpr uint32_t kTopKHistBins = 1u << kTopKHistBits;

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

struct PreparedSortExprKey {
    TqexExprProgramDesc prog{};
    tqex_expr::ExprProgramMeta meta{};
    tqex_expr::ExprDeviceCol inputs[tqex_expr_inline::kInlineMaxInputs]{};
    uint32_t num_inputs = 0u;
    uint32_t key_idx = 0u;
    uint8_t out_dtype = 0u;
};

} // namespace
} // namespace tqex_sort_v2

#include "kernels/sort_topn/sort_topk_fast.hpp"

namespace tqex_sort_v2 {
namespace {

// ---------------------------------------------------------------------------
// Core Utility Kernels: Arange, Bitmask, Expr Key Eval, Base-257, LSD, Compare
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

__global__ void EvalExprSortKeyFilteredKernel(tqex_expr_inline::ExprInlineProgramRef ref,
                                              const uint32_t *d_surv_row_ids_or_null,
                                              uint64_t num_slots, void *d_out_data,
                                              uint8_t *d_out_valid_u8, uint32_t *d_any_null,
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
        if (r.overflow != 0u) local_ovf = 1u;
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
        const uint64_t row =
            (compact_to_row != nullptr) ? static_cast<uint64_t>(compact_to_row[slot]) : slot;
        if (!RowValidFlat(valid_bits, has_nulls, row)) {
            d_radix257_out[slot] = 0ULL;
            continue;
        }
        const uint32_t off = offsets[row];
        const uint32_t len = (lengths != nullptr) ? lengths[row] : (offsets[row + 1u] - off);
        const bool is_long = (len > kRadix257Bytes);
        if (is_long) local_long = 1u;
        const uint8_t *ptr = (len > 0u && chars != nullptr) ? (chars + off) : nullptr;
        d_radix257_out[slot] = EncodeRadix257(ptr, len) | (is_long ? kFlexLongFlag : 0ULL);
    }
    if (local_long != 0u) atomicOr(d_has_long_str, 1u);
}

__global__ void BuildRadix257FlexKernel(tqex_gpu_store_internal::FlexStrColDev flex,
                                        const uint32_t *compact_to_row, uint64_t n,
                                        uint64_t *d_radix257_out, uint32_t *d_has_long_str) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    TopKKeyCursor cur{};
    uint32_t local_long = 0u;
    for (uint64_t slot = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; slot < n;
         slot += stride) {
        const uint64_t row =
            (compact_to_row != nullptr) ? static_cast<uint64_t>(compact_to_row[slot]) : slot;
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const auto sp = ReadFlexStrRowWithCursor(flex, row, &cur, sym, slen);
        if (sp.is_null) {
            d_radix257_out[slot] = kFlexNullSentinel;
            continue;
        }
        if (sp.len == 0u) {
            d_radix257_out[slot] = 0ULL;
            continue;
        }
        if (!sp.is_fsst) {
            const bool is_long = (sp.len > kRadix257Bytes);
            if (is_long) local_long = 1u;
            d_radix257_out[slot] =
                EncodeRadix257(sp.ptr, sp.len) | (is_long ? kFlexLongFlag : 0ULL);
        } else {
            bool is_long = false;
            const uint64_t r257 = EncodeRadix257Fsst(sp.ptr, sp.len, sym, slen, is_long);
            if (is_long) local_long = 1u;
            d_radix257_out[slot] = r257 | (is_long ? kFlexLongFlag : 0ULL);
        }
    }
    if (local_long != 0u) atomicOr(d_has_long_str, 1u);
}

__global__ void ExtractRadixKey62Kernel(SortKeyColDev col, const uint32_t *d_slots, uint64_t n,
                                        uint64_t *d_keys_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const uint64_t null_key = (col.nulls_last != 0u) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
    const bool desc = (col.descending != 0u);
    TopKKeyCursor cur{};
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride) {
        const uint32_t slot = d_slots[i];
        const uint32_t row = ResolveSlotRow(col, slot);
        if (!RowValidCol(col, slot, row, &cur)) {
            d_keys_out[i] = null_key;
        } else {
            const uint64_t v = CanonicalOrderU64(col, slot, row, &cur);
            const uint64_t ordered = desc ? (kValMask62 - v) : v;
            d_keys_out[i] = kValidTag62 | ordered;
        }
    }
}

__global__ void ExtractRadixKeyFull64Kernel(SortKeyColDev col, const uint32_t *d_slots, uint64_t n,
                                            uint64_t *d_keys_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const bool desc = (col.descending != 0u);
    TopKKeyCursor cur{};
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride) {
        const uint32_t slot = d_slots[i];
        const uint32_t row = ResolveSlotRow(col, slot);
        if (!RowValidCol(col, slot, row, &cur)) {
            d_keys_out[i] = 0ULL;
        } else {
            const uint64_t v = CanonicalOrderU64(col, slot, row, &cur);
            d_keys_out[i] = desc ? ~v : v;
        }
    }
}

__global__ void ExtractNullRankKernel(SortKeyColDev col, const uint32_t *d_slots, uint64_t n,
                                      uint8_t *d_null_keys_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const uint8_t null_rank = (col.nulls_last != 0u) ? 1u : 0u;
    const uint8_t valid_rank = (col.nulls_last != 0u) ? 0u : 1u;
    TopKKeyCursor cur{};
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride) {
        const uint32_t slot = d_slots[i];
        const uint32_t row = ResolveSlotRow(col, slot);
        d_null_keys_out[i] = RowValidCol(col, slot, row, &cur) ? valid_rank : null_rank;
    }
}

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
            const uint64_t ra = col.radix257_keys[slot_a] & kRadix257Mask57;
            const uint64_t rb = col.radix257_keys[slot_b] & kRadix257Mask57;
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
            if (va != vb) return (col.nulls_last != 0u) ? va : !va;
            if (!va) continue;
            const int cmp = CompareKeyValue(col, slot_a, slot_b, row_a, row_b);
            if (cmp != 0) return (col.descending != 0u) ? (cmp > 0) : (cmp < 0);
        }
        if (stable_tiebreak != 0u) {
            return slot_a < slot_b;
        }
        return false;
    }
};

// ---------------------------------------------------------------------------
// Localized Equal-Prefix Run Tie-Breaker for Full >7B VARCHAR ORDER BY
// ---------------------------------------------------------------------------

constexpr uint32_t kSmallRunMaxLen = 32u;
constexpr uint32_t kMedRunMaxLen = 1024u;

template <typename CompareOp>
__device__ __forceinline__ bool SameLongVarcharPrefixRun(const SortKeyColDev *keys,
                                                         const CompareOp &cmp, uint32_t lk,
                                                         uint32_t slot_a, uint32_t slot_b) {
    const SortKeyColDev &vcol = keys[lk];
    const uint32_t ra = ResolveSlotRow(vcol, slot_a), rb = ResolveSlotRow(vcol, slot_b);
    if (!RowValidCol(vcol, slot_a, ra) || !RowValidCol(vcol, slot_b, rb)) return false;
    const uint64_t pa = vcol.radix257_keys[slot_a] & kRadix257Mask57;
    const uint64_t pb = vcol.radix257_keys[slot_b] & kRadix257Mask57;
    if (pa != pb || (pa % kRadix257Base) == 0ULL) return false;
    for (uint32_t k = 0u; k < lk; ++k) {
        const SortKeyColDev &col = keys[k];
        const uint32_t r0 = ResolveSlotRow(col, slot_a), r1 = ResolveSlotRow(col, slot_b);
        const bool va = RowValidCol(col, slot_a, r0), vb = RowValidCol(col, slot_b, r1);
        if (va != vb || (va && cmp.CompareKeyValue(col, slot_a, slot_b, r0, r1) != 0)) return false;
    }
    return true;
}

template <typename CompareOp>
__global__ void ResolveSmallRunsAndMarkLargeKernel(
    const uint32_t *d_in, uint32_t *d_out, uint64_t sort_n, uint64_t slice_begin, uint64_t slice_end,
    const SortKeyColDev *d_keys, uint32_t lk, CompareOp cmp, uint32_t *d_large_s, uint32_t *d_large_e,
    uint32_t *d_s_cnt, uint32_t *d_e_cnt, uint32_t max_large) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const uint64_t *r257 = d_keys[lk].radix257_keys;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < sort_n; i += stride) {
        const uint32_t cur_s = d_in[i];
        const bool sp = (i > 0ULL) && SameLongVarcharPrefixRun(d_keys, cmp, lk, d_in[i - 1ULL], cur_s);
        const bool sn = (i + 1ULL < sort_n) && SameLongVarcharPrefixRun(d_keys, cmp, lk, cur_s, d_in[i + 1ULL]);
        if (!sp && sn) {
            uint32_t buf[kSmallRunMaxLen];
            buf[0] = cur_s;
            bool any_long = (r257[cur_s] & kFlexLongFlag) != 0ULL;
            uint32_t len = 1u;
            while (len <= kSmallRunMaxLen && i + len < sort_n) {
                const uint32_t nxt = d_in[i + len];
                if (!SameLongVarcharPrefixRun(d_keys, cmp, lk, cur_s, nxt)) break;
                if (len < kSmallRunMaxLen) {
                    buf[len] = nxt;
                    if ((r257[nxt] & kFlexLongFlag) != 0ULL) any_long = true;
                }
                ++len;
            }
            if (len <= kSmallRunMaxLen) {
                if (any_long && i + len > slice_begin && i < slice_end) {
                    for (uint32_t a = 1u; a < len; ++a) {
                        const uint32_t ks = buf[a];
                        uint32_t b = a;
                        while (b > 0u && cmp(ks, buf[b - 1u])) { buf[b] = buf[b - 1u]; --b; }
                        buf[b] = ks;
                    }
                    for (uint32_t a = 0u; a < len; ++a) d_out[i + a] = buf[a];
                }
            } else {
                const uint32_t pos = atomicAdd(d_s_cnt, 1u);
                if (pos < max_large) d_large_s[pos] = static_cast<uint32_t>(i);
            }
        }
        if (sp && !sn) {
            uint32_t back = 1u;
            while (back <= kSmallRunMaxLen && i >= back && SameLongVarcharPrefixRun(d_keys, cmp, lk, d_in[i - back], cur_s)) ++back;
            if (back > kSmallRunMaxLen) {
                const uint32_t pos = atomicAdd(d_e_cnt, 1u);
                if (pos < max_large) d_large_e[pos] = static_cast<uint32_t>(i + 1ULL);
            }
        }
    }
}

template <typename CompareOp>
__global__ void SortMediumRunsBitonicKernel(uint32_t *d_slots, const uint32_t *d_starts,
                                            const uint32_t *d_ends, uint32_t num_runs,
                                            uint64_t slice_begin, uint64_t slice_end,
                                            const uint64_t *r257_lk, CompareOp cmp,
                                            uint32_t *d_giant_s, uint32_t *d_giant_e,
                                            uint32_t *d_giant_cnt, uint32_t max_giants) {
    __shared__ uint32_t s_slots[kMedRunMaxLen];
    __shared__ uint32_t s_any_long;
    const uint32_t tid = threadIdx.x;
    for (uint32_t r = blockIdx.x; r < num_runs; r += gridDim.x) {
        const uint32_t s = d_starts[r], e = d_ends[r];
        if (e <= s || e <= slice_begin || s >= slice_end) continue;
        const uint32_t len = e - s;
        if (len > kMedRunMaxLen) {
            if (tid == 0u) {
                const uint32_t pos = atomicAdd(d_giant_cnt, 1u);
                if (pos < max_giants) { d_giant_s[pos] = s; d_giant_e[pos] = e; }
            }
            continue;
        }
        uint32_t P = 64u;
        while (P < len) P <<= 1u;
        if (tid == 0u) s_any_long = 0u;
        __syncthreads();
        uint32_t l_long = 0u;
        for (uint32_t i = tid; i < P; i += kBlockThreads) {
            if (i < len) {
                const uint32_t sl = d_slots[s + i];
                s_slots[i] = sl;
                if ((r257_lk[sl] & kFlexLongFlag) != 0ULL) l_long = 1u;
            } else {
                s_slots[i] = 0xFFFFFFFFu;
            }
        }
        if (l_long != 0u) atomicOr(&s_any_long, 1u);
        __syncthreads();
        if (s_any_long == 0u) continue;
        for (uint32_t k = 2u; k <= P; k <<= 1u) {
            for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
                for (uint32_t i = tid; i < P; i += kBlockThreads) {
                    const uint32_t ixj = i ^ j;
                    if (ixj > i) {
                        const uint32_t a = s_slots[i], b = s_slots[ixj];
                        auto less_s = [&](uint32_t x, uint32_t y) -> bool {
                            if (x == 0xFFFFFFFFu) return false;
                            if (y == 0xFFFFFFFFu) return true;
                            return cmp(x, y);
                        };
                        if (((i & k) == 0u) ? less_s(b, a) : less_s(a, b)) { s_slots[i] = b; s_slots[ixj] = a; }
                    }
                }
                __syncthreads();
            }
        }
        for (uint32_t i = tid; i < len; i += kBlockThreads) d_slots[s + i] = s_slots[i];
        __syncthreads();
    }
}

__global__ void CheckRunAnyLongKernel(const uint32_t *d_slots, const uint64_t *r257_lk,
                                      uint32_t start, uint32_t len, uint32_t *d_flag) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < len; i += stride) {
        if ((r257_lk[d_slots[start + i]] & kFlexLongFlag) != 0ULL) { atomicOr(d_flag, 1u); return; }
    }
}

template <typename CompareOp>
inline int32_t ResolveLongVarcharFullSort(uint32_t *&d_cur, uint32_t *&d_nxt, uint64_t *d_rad_in,
                                          uint64_t *d_rad_out, void *d_temp, size_t temp_alloc,
                                          uint32_t *d_aux_flags, uint8_t *h_meta, size_t /*h_meta_cap*/,
                                          const SortKeyColDev *keys_host, SortKeyColDev *d_keys_desc,
                                          uint32_t num_keys, const uint32_t *h_has_long_per_key,
                                          uint64_t sort_n, uint64_t slice_begin, uint64_t slice_end,
                                          CompareOp cmp, hipStream_t stream) {
    const size_t keys_bytes = num_keys * sizeof(SortKeyColDev);
    std::memcpy(h_meta, keys_host, keys_bytes);
    if (HipFail(hipMemcpyAsync(d_keys_desc, h_meta, keys_bytes, hipMemcpyHostToDevice, stream))) {
        return TQEX_SORT_ERR_KERNEL_LAUNCH;
    }
    const uint32_t max_large = static_cast<uint32_t>(sort_n / (kSmallRunMaxLen + 1u) + 2u);
    const uint32_t max_giants = static_cast<uint32_t>(sort_n / (kMedRunMaxLen + 1u) + 2u);
    uint32_t *d_large_s = reinterpret_cast<uint32_t *>(d_rad_in);
    uint32_t *d_large_e = d_large_s + max_large;
    uint32_t *d_sorted_s = reinterpret_cast<uint32_t *>(d_rad_out);
    uint32_t *d_sorted_e = d_sorted_s + max_large;
    uint32_t *d_giant_s = d_large_s, *d_giant_e = d_large_s + max_giants;
    auto *h_cnts = reinterpret_cast<uint32_t *>(h_meta + AlignUp(keys_bytes, 64u));
    const uint32_t grid = GridBlocksFor(sort_n);

    ScopedSortDevBufs giant_bufs;
    void *d_giant_temp = nullptr;
    size_t giant_temp_cap = 0u;
    auto ensure_tmp = [&](size_t need, void *&ptr_out, size_t &cap_out) -> bool {
        if (need <= temp_alloc) { ptr_out = d_temp; cap_out = temp_alloc; return true; }
        if (need > giant_temp_cap) {
            d_giant_temp = giant_bufs.AllocBytes(AlignUp(need));
            if (!d_giant_temp) return false;
            giant_temp_cap = AlignUp(need);
        }
        ptr_out = d_giant_temp; cap_out = giant_temp_cap;
        return true;
    };
    auto d2h_sync = [&](void *dst, const void *src, size_t bytes) -> bool {
        return !HipFail(hipGetLastError()) &&
               !HipFail(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, stream)) &&
               !HipFail(hipStreamSynchronize(stream));
    };

    for (uint32_t lk = 0u; lk < num_keys; ++lk) {
        if (h_has_long_per_key[lk] == 0u) continue;
        if (HipFail(hipMemcpyAsync(d_nxt, d_cur, static_cast<size_t>(sort_n) * sizeof(uint32_t), hipMemcpyDeviceToDevice, stream)) ||
            HipFail(hipMemsetAsync(d_aux_flags, 0, sizeof(uint32_t) * 4u, stream))) return TQEX_SORT_ERR_KERNEL_LAUNCH;
        ResolveSmallRunsAndMarkLargeKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_cur, d_nxt, sort_n, slice_begin, slice_end, d_keys_desc, lk, cmp, d_large_s, d_large_e,
            d_aux_flags + 0, d_aux_flags + 1, max_large);
        if (!d2h_sync(h_cnts, d_aux_flags, sizeof(uint32_t) * 2u)) return TQEX_SORT_ERR_KERNEL_LAUNCH;
        std::swap(d_cur, d_nxt);
        const uint32_t n_large = h_cnts[0];
        if (n_large == 0u) continue;
        if (n_large != h_cnts[1] || n_large > max_large) return TQEX_SORT_ERR_KERNEL_LAUNCH;

        size_t need_rk = 0u, rk_cap = 0u;
        void *rk_tmp = nullptr;
        if (HipFail(tqex_tcr_prim::RadixSortKeys(nullptr, need_rk, d_large_s, d_sorted_s, n_large, false, stream))) return TQEX_SORT_ERR_KERNEL_LAUNCH;
        if (!ensure_tmp(need_rk, rk_tmp, rk_cap)) return TQEX_SORT_ERR_DEVICE_ALLOC;
        size_t es = rk_cap, ee = rk_cap;
        if (HipFail(tqex_tcr_prim::RadixSortKeys(rk_tmp, es, d_large_s, d_sorted_s, n_large, false, stream)) ||
            HipFail(tqex_tcr_prim::RadixSortKeys(rk_tmp, ee, d_large_e, d_sorted_e, n_large, false, stream)) ||
            HipFail(hipMemsetAsync(d_aux_flags + 2, 0, sizeof(uint32_t), stream))) return TQEX_SORT_ERR_KERNEL_LAUNCH;

        SortMediumRunsBitonicKernel<<<std::min<uint32_t>(n_large, 4096u), kBlockThreads, 0, stream>>>(
            d_cur, d_sorted_s, d_sorted_e, n_large, slice_begin, slice_end,
            keys_host[lk].radix257_keys, cmp, d_giant_s, d_giant_e, d_aux_flags + 2, max_giants);
        if (!d2h_sync(h_cnts, d_aux_flags + 2, sizeof(uint32_t))) return TQEX_SORT_ERR_KERNEL_LAUNCH;
        const uint32_t n_giants = h_cnts[0];
        if (n_giants == 0u) continue;
        if (n_giants > max_giants) return TQEX_SORT_ERR_KERNEL_LAUNCH;

        std::vector<uint32_t> h_gs(n_giants), h_ge(n_giants);
        const size_t g_bytes = static_cast<size_t>(n_giants) * sizeof(uint32_t);
        if (HipFail(hipMemcpyAsync(h_gs.data(), d_giant_s, g_bytes, hipMemcpyDeviceToHost, stream)) ||
            !d2h_sync(h_ge.data(), d_giant_e, g_bytes)) return TQEX_SORT_ERR_KERNEL_LAUNCH;

        for (uint32_t g = 0u; g < n_giants; ++g) {
            if (h_ge[g] <= h_gs[g]) continue;
            const uint32_t gs = h_gs[g], glen = h_ge[g] - gs;
            if (HipFail(hipMemsetAsync(d_aux_flags + 3, 0, sizeof(uint32_t), stream))) return TQEX_SORT_ERR_KERNEL_LAUNCH;
            CheckRunAnyLongKernel<<<std::min<uint32_t>(GridBlocksFor(glen), 1024u), kBlockThreads, 0, stream>>>(
                d_cur, keys_host[lk].radix257_keys, gs, glen, d_aux_flags + 3);
            if (!d2h_sync(h_cnts, d_aux_flags + 3, sizeof(uint32_t))) return TQEX_SORT_ERR_KERNEL_LAUNCH;
            if (h_cnts[0] == 0u) continue;
            size_t need_m = 0u, use_cap = 0u;
            void *use_tmp = nullptr;
            if (HipFail(tqex_tcr_prim::MergeSortPairs(nullptr, need_m, d_cur + gs, d_nxt + gs, glen, cmp, stream))) return TQEX_SORT_ERR_KERNEL_LAUNCH;
            if (!ensure_tmp(need_m, use_tmp, use_cap)) return TQEX_SORT_ERR_DEVICE_ALLOC;
            size_t exec_m = use_cap;
            if (HipFail(tqex_tcr_prim::MergeSortPairs(use_tmp, exec_m, d_cur + gs, d_nxt + gs, glen, cmp, stream))) return TQEX_SORT_ERR_KERNEL_LAUNCH;
        }
    }
    return TQEX_SORT_OK;
}

// ---------------------------------------------------------------------------
// Host Helpers: Bitmask Count/Expand, Multi-Key Sort, Key Resolution
// ---------------------------------------------------------------------------

int32_t CountActiveRowsDevice(const uint64_t *d_filter, uint64_t n, int32_t device_id,
                              uint64_t &active_out) {
    active_out = 0ULL;
    if (n == 0ULL) return TQEX_SORT_OK;
    const uint64_t num_words = (n + 63ULL) >> 6u;
    const auto &prof = tqex_hw::GetGpuDeviceProfile(device_id);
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
    const uint32_t sm_grid = std::clamp<uint32_t>(prof.multiprocessor_count * 16u, 128u, 4096u);
    const uint32_t grid = std::min<uint32_t>(GridBlocksFor(num_words), sm_grid);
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

int32_t RunMultiKeySort(SortKeyColDev *keys_host, const TqexSortPlanDesc *plan,
                        uint32_t num_raw_varchar, bool has_i128, bool has_nullable_full64,
                        uint64_t sort_n, const uint32_t *d_device_compact_rows_or_null,
                        const uint64_t *d_filter_mask_or_null, uint64_t total_table_rows,
                        uint64_t slice_begin, uint64_t slice_count, uint32_t *d_out_row_ids,
                        int32_t device_id,
                        const uint32_t *d_external_out_map_or_null = nullptr,
                        tqex_arena_pool::ExecSlotLease *reuse_sc_or_null = nullptr,
                        size_t reuse_prefix_bytes = 0u) {
    const size_t n_sz = static_cast<size_t>(sort_n);
    const bool use_dev_compact = (d_device_compact_rows_or_null != nullptr);
    const bool use_filter_compact = (!use_dev_compact && d_filter_mask_or_null != nullptr);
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
        } else {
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

    size_t need_dev = AlignUp(keys_desc_bytes) + kScratchAlign * 3u + temp_alloc;
    auto add_arr = [&](size_t cnt, size_t elem) -> bool {
        size_t b = 0u;
        if (MulOverflow(cnt, elem, &b)) return false;
        return !AddOverflow(need_dev, AlignUp(b == 0u ? kScratchAlign : b), &need_dev);
    };
    if (!add_arr(n_sz, sizeof(uint32_t)) || !add_arr(n_sz, sizeof(uint32_t))) {
        return TQEX_SORT_ERR_DEVICE_ALLOC;
    }
    if (use_filter_compact &&
        (!add_arr(n_sz, sizeof(uint32_t)) || !add_arr(num_filter_words, sizeof(uint32_t)) ||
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

    const size_t need_host = AlignUp(keys_desc_bytes, 64u) + 256u;

    ScopedSortDevBufs spill_bufs;
    const uint32_t *eff_dev_compact = d_device_compact_rows_or_null;
    const uint32_t *eff_ext_out_map = d_external_out_map_or_null;

    tqex_arena_pool::ExecSlotLease owned_sc;
    DefaultStreamFence fence;
    uint8_t *scratch_base = nullptr;
    size_t scratch_cap = 0u;
    uint8_t *h_meta = nullptr;
    size_t h_meta_cap = 0u;
    hipStream_t stream = nullptr;

    const bool can_reuse =
        (reuse_sc_or_null != nullptr) && (*reuse_sc_or_null) &&
        (reuse_prefix_bytes <= reuse_sc_or_null->d_cap()) &&
        (need_dev <= reuse_sc_or_null->d_cap() - reuse_prefix_bytes) &&
        (need_host <= reuse_sc_or_null->h_meta_cap());

    if (can_reuse) {
        scratch_base = reuse_sc_or_null->d_base() + reuse_prefix_bytes;
        scratch_cap = reuse_sc_or_null->d_cap() - reuse_prefix_bytes;
        h_meta = reuse_sc_or_null->h_meta();
        h_meta_cap = reuse_sc_or_null->h_meta_cap();
        stream = reuse_sc_or_null->stream();
    } else {
        if (reuse_sc_or_null != nullptr && (*reuse_sc_or_null)) {
            hipStream_t prev_st = reuse_sc_or_null->stream();
            if (eff_dev_compact != nullptr) {
                uint32_t *d_spill = spill_bufs.Alloc<uint32_t>(n_sz);
                if (!d_spill) {
                    (void)hipStreamSynchronize(prev_st);
                    reuse_sc_or_null->Release();
                    return TQEX_SORT_ERR_DEVICE_ALLOC;
                }
                if (HipFail(hipMemcpyAsync(d_spill, eff_dev_compact, n_sz * sizeof(uint32_t),
                                           hipMemcpyDeviceToDevice, prev_st))) {
                    (void)hipStreamSynchronize(prev_st);
                    reuse_sc_or_null->Release();
                    return TQEX_SORT_ERR_KERNEL_LAUNCH;
                }
                if (eff_ext_out_map == eff_dev_compact) eff_ext_out_map = d_spill;
                eff_dev_compact = d_spill;
            }
            if (HipFail(hipStreamSynchronize(prev_st))) {
                reuse_sc_or_null->Release();
                return TQEX_SORT_ERR_KERNEL_LAUNCH;
            }
            reuse_sc_or_null->Release();
        }
        owned_sc =
            tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need_dev), need_dev, device_id);
        if (!owned_sc || !owned_sc.Ensure(need_dev, need_host, device_id)) {
            return TQEX_SORT_ERR_DEVICE_ALLOC;
        }
        scratch_base = owned_sc.d_base();
        scratch_cap = owned_sc.d_cap();
        h_meta = owned_sc.h_meta();
        h_meta_cap = owned_sc.h_meta_cap();
        stream = owned_sc.stream();
        if (!fence.Wait(stream)) return TQEX_SORT_ERR_KERNEL_LAUNCH;
    }

    StreamSyncGuard guard(stream);
    guard.dirty = true;

    BumpAlloc ba(scratch_base, scratch_cap);
    auto *d_keys_desc = ba.Alloc<SortKeyColDev>(TQEX_SORT_V2_MAX_KEYS);
    auto *d_long_per_key = ba.Alloc<uint32_t>(TQEX_SORT_V2_MAX_KEYS);
    auto *d_aux_flags = ba.Alloc<uint32_t>(8u);
    auto *d_rows_a = ba.Alloc<uint32_t>(n_sz);
    auto *d_rows_b = ba.Alloc<uint32_t>(n_sz);
    uint32_t *d_filter_compact = use_filter_compact ? ba.Alloc<uint32_t>(n_sz) : nullptr;
    uint32_t *d_word_counts =
        use_filter_compact ? ba.Alloc<uint32_t>(num_filter_words) : nullptr;
    uint32_t *d_word_offs = use_filter_compact ? ba.Alloc<uint32_t>(num_filter_words) : nullptr;
    uint64_t *d_rad_in = may_use_radix ? ba.Alloc<uint64_t>(n_sz) : nullptr;
    uint64_t *d_rad_out = may_use_radix ? ba.Alloc<uint64_t>(n_sz) : nullptr;
    uint8_t *d_null_in = (may_use_radix && has_nullable_full64) ? ba.Alloc<uint8_t>(n_sz) : nullptr;
    uint8_t *d_null_out =
        (may_use_radix && has_nullable_full64) ? ba.Alloc<uint8_t>(n_sz) : nullptr;
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_keys_desc || !d_long_per_key || !d_aux_flags || !d_rows_a || !d_rows_b || !d_temp ||
        (use_filter_compact && (!d_filter_compact || !d_word_counts || !d_word_offs)) ||
        (may_use_radix && (!d_rad_in || !d_rad_out)) ||
        (may_use_radix && has_nullable_full64 && (!d_null_in || !d_null_out))) {
        return TQEX_SORT_ERR_DEVICE_ALLOC;
    }

    const uint32_t *d_compact_to_row = eff_dev_compact;
    if (use_filter_compact) {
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
            d_filter_compact);
        if (HipFail(hipGetLastError())) return TQEX_SORT_ERR_KERNEL_LAUNCH;
        d_compact_to_row = d_filter_compact;
    }
    if (d_compact_to_row != nullptr) {
        for (uint32_t k = 0u; k < plan->num_keys; ++k) {
            keys_host[k].compact_to_row = d_compact_to_row;
        }
    }

    const uint32_t grid = GridBlocksFor(sort_n);
    FillArangeU32Kernel<<<grid, kBlockThreads, 0, stream>>>(d_rows_a, sort_n);
    if (HipFail(hipGetLastError())) return TQEX_SORT_ERR_KERNEL_LAUNCH;

    uint32_t *d_sorted_slots = d_rows_a;
    if (sort_n > 1ULL) {
        uint32_t h_has_long_per_key[TQEX_SORT_V2_MAX_KEYS]{};
        bool any_long_varchar = false;
        if (num_raw_varchar > 0u) {
            if (HipFail(hipMemsetAsync(d_long_per_key, 0, TQEX_SORT_V2_MAX_KEYS * sizeof(uint32_t),
                                       stream))) {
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
                            d_long_per_key + k);
                    } else {
                        BuildRadix257Kernel<<<grid, kBlockThreads, 0, stream>>>(
                            static_cast<const uint8_t *>(keys_host[k].data), keys_host[k].offsets,
                            keys_host[k].lengths, keys_host[k].valid_bits, keys_host[k].has_nulls,
                            keys_host[k].compact_to_row, sort_n, d_r257, d_long_per_key + k);
                    }
                    if (HipFail(hipGetLastError())) return TQEX_SORT_ERR_KERNEL_LAUNCH;
                }
            }
            auto *h_lp = reinterpret_cast<uint32_t *>(h_meta + AlignUp(keys_desc_bytes, 64u));
            if (HipFail(hipMemcpyAsync(h_lp, d_long_per_key,
                                       TQEX_SORT_V2_MAX_KEYS * sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TQEX_SORT_ERR_KERNEL_LAUNCH;
            }
            for (uint32_t k = 0u; k < plan->num_keys; ++k) {
                h_has_long_per_key[k] = h_lp[k];
                if (h_lp[k] != 0u) any_long_varchar = true;
            }
        }

        if (!has_i128) {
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
            if (any_long_varchar) {
                const MultiKeyRowCompare cmp{d_keys_desc, plan->num_keys, plan->stable_tiebreak};
                const int32_t lrc = ResolveLongVarcharFullSort(
                    d_cur, d_nxt, d_rad_in, d_rad_out, d_temp, temp_alloc, d_aux_flags, h_meta,
                    h_meta_cap, keys_host, d_keys_desc, plan->num_keys, h_has_long_per_key, sort_n,
                    slice_begin, slice_begin + slice_count, cmp, stream);
                if (lrc != TQEX_SORT_OK) return lrc;
            }
            d_sorted_slots = d_cur;
        } else {
            std::memcpy(h_meta, keys_host, keys_desc_bytes);
            if (HipFail(hipMemcpyAsync(d_keys_desc, h_meta, keys_desc_bytes, hipMemcpyHostToDevice,
                                       stream))) {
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

    const uint32_t *d_out_map = (d_compact_to_row != nullptr) ? d_compact_to_row : eff_ext_out_map;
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
    guard.dirty = false;
    return TQEX_SORT_OK;
}

int32_t ResolvePlainSortKeyCol(const TqexTcrTableDesc *input_table, const TqexSortKeySpec &ks,
                               uint64_t n, int32_t device_id, bool allow_direct_fixed_comp,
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
        if (v.indexed_row_ids != nullptr) return TQEX_SORT_ERR_UNSUPPORTED;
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
        if (is_dict || v.dtype == TQEX_TCR_VARCHAR || v.dtype == TQEX_TCR_I128 ||
            v.indexed_row_ids != nullptr) {
            return TQEX_SORT_ERR_UNSUPPORTED;
        }
        if (n > 0ULL) {
            if (device_id != 0) return TQEX_SORT_ERR_UNSUPPORTED;
            const uint64_t ref_rows = (v.ref_table_rows != 0ULL) ? v.ref_table_rows : n;
            tqex_gpu_store::ColKey ck{v.ref_table_hash, ref_rows, v.ref_col_idx, 0u};
            auto entry = tqex_gpu_store_internal::Store().Find(ck);
            if (!entry) return TQEX_SORT_ERR_INVALID_ARG;

            std::shared_ptr<tqex_gpu_store_internal::GpuFixedCol> ff;
            if (entry->layout == tqex_gpu_store::COL_FIXED && entry->fixed) {
                ff = entry->fixed;
            } else if (entry->layout == tqex_gpu_store::COL_FIXED_COMP && entry->fixed_comp) {
                ff = tqex_gpu_store_internal::Store().GetLazyFlat(entry);
                if (!ff) ff = tqex_gpu_store_internal::LookupFixedCompMruFlat(entry->fixed_comp);
                if (!ff && allow_direct_fixed_comp &&
                    TryBuildFixedCompDirectView(entry->fixed_comp, v.dtype, n, device_id,
                                                kc.fixed_comp, kc.has_nulls)) {
                    kc.is_fixed_comp = 1u;
                    pins.push_back(std::move(entry));
                } else if (!ff) {
                    ff = tqex_gpu_store_internal::ResolveFixedColView(ck, entry, nullptr);
                }
            }
            if (kc.is_fixed_comp == 0u) {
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
            const auto flex = tqex_gpu_store_internal::MakeFlexStrColDev(entry.get(), &v);
            if (flex.kind != 1 && flex.kind != 2) return TQEX_SORT_ERR_UNSUPPORTED;
            if (flex.kind == 1) {
                if (!entry->vnative ||
                    (v.indexed_row_ids == nullptr && entry->vnative->total_rows < n)) {
                    return TQEX_SORT_ERR_INVALID_ARG;
                }
                kc.has_nulls =
                    (entry->vnative->has_null || entry->vnative->null_rows > 0ULL ||
                     v.indexed_allow_null_sentinel != 0u)
                        ? 1u
                        : 0u;
            } else {
                if (!entry->vdict ||
                    (v.indexed_row_ids == nullptr && entry->vdict->total_rows < n)) {
                    return TQEX_SORT_ERR_INVALID_ARG;
                }
                kc.has_nulls =
                    (entry->vdict->null_rows > 0ULL || v.indexed_allow_null_sentinel != 0u) ? 1u : 0u;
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
    if (src_prog->num_inputs > input_table->num_cols) return TQEX_SORT_ERR_INVALID_ARG;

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
            if (num_used >= tqex_expr_inline::kInlineMaxInputs) return TQEX_SORT_ERR_UNSUPPORTED;
            if (input_table->cols[orig_c].indexed_row_ids != nullptr) {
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

int32_t EvaluateExprKeysOnRows(const std::vector<PreparedSortExprKey> &expr_keys,
                               const uint32_t *d_row_ids_or_null, uint64_t num_slots,
                               const std::vector<void *> &d_expr_data,
                               const std::vector<uint8_t *> &d_expr_valid, int32_t device_id,
                               std::vector<uint32_t> &h_any_null_out, uint32_t &h_overflow_out) {
    const size_t num_expr = expr_keys.size();
    h_any_null_out.assign(num_expr, 0u);
    h_overflow_out = 0u;
    size_t need_dev = kScratchAlign * 4u;
    size_t prog_total = 0u;
    const size_t per_expr_dev =
        AlignUp(sizeof(TqexExprProgramDesc)) + AlignUp(sizeof(tqex_expr::ExprProgramMeta)) +
        AlignUp(tqex_expr_inline::kInlineMaxInputs * sizeof(tqex_expr::ExprDeviceCol));
    if (MulOverflow(num_expr, per_expr_dev, &prog_total) ||
        AddOverflow(need_dev, prog_total, &need_dev)) {
        return TQEX_SORT_ERR_DEVICE_ALLOC;
    }
    const size_t host_bytes = AlignUp((num_expr + 1u) * sizeof(uint32_t), 64u) + 64u;

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need_dev), need_dev, device_id);
    if (!sc || !sc.Ensure(need_dev, host_bytes, device_id)) return TQEX_SORT_ERR_DEVICE_ALLOC;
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
    const uint32_t eval_grid = GridBlocksFor(num_slots);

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
            ref, d_row_ids_or_null, num_slots, d_expr_data[e], d_expr_valid[e], d_flags + e,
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
    for (size_t e = 0u; e < num_expr; ++e) h_any_null_out[e] = h_flags[e];
    h_overflow_out = h_flags[num_expr];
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
                                           uint32_t *d_out_row_ids, uint64_t *h_out_count,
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

    const bool topk_window_ok =
        (plan->has_limit != 0u) && (plan->limit_k > 0ULL) &&
        (plan->offset_m <= kTopKMaxTargetK) &&
        (plan->limit_k <= kTopKMaxTargetK - plan->offset_m) && (n > kTopKMinRows);

    std::vector<std::shared_ptr<void>> pins;
    SortKeyColDev keys_host[TQEX_SORT_V2_MAX_KEYS]{};
    uint32_t num_raw_varchar = 0u;
    bool has_i128 = false;
    bool has_nullable_full64 = false;

    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        const int32_t krc = ResolvePlainSortKeyCol(
            input_table, plan->keys[k], n, device_id, topk_window_ok, pins, keys_host[k],
            num_raw_varchar, has_i128, has_nullable_full64);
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

    const bool eligible_topk = topk_window_ok && (keys_host[0].dtype != TQEX_TCR_I128);
    uint64_t active_cnt = n;
    bool has_active_cnt = (d_filter_bitmask_or_null == nullptr);

    if (eligible_topk) {
        const std::vector<PreparedSortExprKey> no_exprs;
        tqex_arena_pool::ExecSlotLease topk_sc;
        const TopKFastResult tk = TryTopKFastAndCascade(
            keys_host, plan->num_keys, no_exprs, nullptr, n, d_filter_bitmask_or_null,
            plan->offset_m, plan->limit_k, plan->stable_tiebreak, device_id, topk_sc);
        if (tk.has_active_cnt) {
            active_cnt = tk.active_cnt;
            has_active_cnt = true;
        }
        if (tk.status == TopKFastStatus::kEmptyResult) {
            *h_out_count = 0ULL;
            return TQEX_SORT_OK;
        }
        if (tk.status == TopKFastStatus::kCompacted) {
            const uint64_t slice_begin = plan->offset_m;
            const uint64_t slice_count =
                std::min<uint64_t>(plan->limit_k, active_cnt - plan->offset_m);
            if (slice_count == 0ULL) {
                if (topk_sc) (void)hipStreamSynchronize(topk_sc.stream());
                *h_out_count = 0ULL;
                return TQEX_SORT_OK;
            }
            if (!d_out_row_ids) {
                if (topk_sc) (void)hipStreamSynchronize(topk_sc.stream());
                return TQEX_SORT_ERR_INVALID_ARG;
            }
            const int32_t src = RunMultiKeySort(
                keys_host, plan, num_raw_varchar, has_i128, has_nullable_full64, tk.cand_cnt,
                tk.d_cand_rows, nullptr, n, slice_begin, slice_count, d_out_row_ids, device_id,
                nullptr, &topk_sc, tk.lease_used_prefix_bytes);
            if (src != TQEX_SORT_OK) return src;
            *h_out_count = slice_count;
            return TQEX_SORT_OK;
        }
    }

    if (!has_active_cnt) {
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
                                  const TqexSortPlanDesc *plan, uint32_t *d_out_row_ids,
                                  uint64_t *h_out_count, int32_t device_id) {
    return tqex_sort_v2_multi_key_filtered_v1(input_table, plan, nullptr, d_out_row_ids,
                                              h_out_count, device_id);
}

int32_t tqex_sort_v2_multi_key_expr_filtered_v1(
    const TqexTcrTableDesc *input_table, const TqexSortPlanDesc *plan,
    const TqexExprProgramDesc *const *key_expr_progs_or_null,
    const uint64_t *d_filter_bitmask_or_null, uint32_t *d_out_row_ids, uint64_t *h_out_count,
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

    if (input_table->num_cols > 0u && !input_table->cols) return TQEX_SORT_ERR_INVALID_ARG;
    const uint64_t n = input_table->row_count;
    if (n > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TQEX_SORT_ERR_UNSUPPORTED;
    }
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TQEX_SORT_OK) return drc;

    const bool topk_window_ok =
        (plan->has_limit != 0u) && (plan->limit_k > 0ULL) &&
        (plan->offset_m <= kTopKMaxTargetK) &&
        (plan->limit_k <= kTopKMaxTargetK - plan->offset_m) && (n > kTopKMinRows);

    std::vector<std::shared_ptr<void>> pins;
    SortKeyColDev keys_host[TQEX_SORT_V2_MAX_KEYS]{};
    bool is_expr_key[TQEX_SORT_V2_MAX_KEYS]{};
    int32_t key_to_expr_idx[TQEX_SORT_V2_MAX_KEYS];
    for (uint32_t k = 0u; k < TQEX_SORT_V2_MAX_KEYS; ++k) key_to_expr_idx[k] = -1;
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
                input_table, ks, n, device_id, topk_window_ok, pins, keys_host[k],
                num_raw_varchar, has_i128, has_nullable_full64);
            if (krc != TQEX_SORT_OK) return krc;
        } else {
            if (ks.collation_is_non_binary != 0u) return TQEX_SORT_ERR_NON_BINARY_COLLATION;
            if (ks.use_exact_lex_dict != 0u) return TQEX_SORT_ERR_UNSUPPORTED;
            PreparedSortExprKey pk{};
            const int32_t prc =
                PrepareInlineSortExprKey(prog, input_table, k, device_id, pins, pk);
            if (prc != TQEX_SORT_OK) return prc;
            is_expr_key[k] = true;
            key_to_expr_idx[k] = static_cast<int32_t>(expr_keys.size());
            SortKeyColDev kc{};
            kc.dtype = static_cast<int32_t>(pk.out_dtype);
            kc.descending = ((ks.order_flags & TQEX_TCR_ORDER_DESC) != 0u) ? 1u : 0u;
            kc.nulls_last = ((ks.order_flags & TQEX_TCR_ORDER_NULLS_LAST) != 0u) ? 1u : 0u;
            keys_host[k] = kc;
            expr_keys.push_back(pk);
        }
    }

    if (n == 0ULL) {
        *h_out_count = 0ULL;
        return TQEX_SORT_OK;
    }

    const size_t num_expr = expr_keys.size();
    uint64_t active_cnt = n;
    bool has_active_cnt = (d_filter_bitmask_or_null == nullptr);

    // Fast Path: Single-pass GPU Top-K + Multi-Key Tie-Cascading directly over
    // (n, d_filter_bitmask_or_null) BEFORE allocating/evaluating expression keys across all rows!
    // Works for BOTH plain key0 + expr key1+ AND expr key0 (checking overflow inline!).
    if (topk_window_ok && keys_host[0].dtype != TQEX_TCR_I128) {
        tqex_arena_pool::ExecSlotLease topk_sc;
        const TopKFastResult tk = TryTopKFastAndCascade(
            keys_host, plan->num_keys, expr_keys, key_to_expr_idx, n, d_filter_bitmask_or_null,
            plan->offset_m, plan->limit_k, plan->stable_tiebreak, device_id, topk_sc);
        if (tk.status == TopKFastStatus::kExprOverflow) {
            return TQEX_SORT_ERR_UNSUPPORTED;
        }
        if (tk.has_active_cnt) {
            active_cnt = tk.active_cnt;
            has_active_cnt = true;
        }
        if (tk.status == TopKFastStatus::kEmptyResult) {
            *h_out_count = 0ULL;
            return TQEX_SORT_OK;
        }
        if (tk.status == TopKFastStatus::kCompacted) {
            const uint64_t slice_begin = plan->offset_m;
            const uint64_t slice_count =
                std::min<uint64_t>(plan->limit_k, active_cnt - plan->offset_m);
            if (slice_count == 0ULL) {
                if (topk_sc) (void)hipStreamSynchronize(topk_sc.stream());
                *h_out_count = 0ULL;
                return TQEX_SORT_OK;
            }
            if (!d_out_row_ids) {
                if (topk_sc) (void)hipStreamSynchronize(topk_sc.stream());
                return TQEX_SORT_ERR_INVALID_ARG;
            }

            // Materialize expression keys ONLY on the tiny Top-K surviving `tk.cand_cnt` rows!
            ScopedSortDevBufs cand_bufs;
            uint32_t *d_cand_rows = cand_bufs.Alloc<uint32_t>(static_cast<size_t>(tk.cand_cnt));
            if (!d_cand_rows) {
                if (topk_sc) (void)hipStreamSynchronize(topk_sc.stream());
                return TQEX_SORT_ERR_DEVICE_ALLOC;
            }
            if (HipFail(hipMemcpyAsync(d_cand_rows, tk.d_cand_rows,
                                       static_cast<size_t>(tk.cand_cnt) * sizeof(uint32_t),
                                       hipMemcpyDeviceToDevice, topk_sc.stream())) ||
                HipFail(hipStreamSynchronize(topk_sc.stream()))) {
                return TQEX_SORT_ERR_KERNEL_LAUNCH;
            }
            topk_sc.Release();

            std::vector<void *> d_expr_data(num_expr, nullptr);
            std::vector<uint8_t *> d_expr_valid(num_expr, nullptr);
            for (size_t e = 0u; e < num_expr; ++e) {
                const size_t elem_w =
                    FixedWidthForSortDType(static_cast<int32_t>(expr_keys[e].out_dtype));
                size_t data_bytes = 0u;
                if (elem_w == 0u ||
                    MulOverflow(static_cast<size_t>(tk.cand_cnt), elem_w, &data_bytes)) {
                    return TQEX_SORT_ERR_DEVICE_ALLOC;
                }
                d_expr_data[e] = cand_bufs.AllocBytes(data_bytes);
                d_expr_valid[e] = cand_bufs.Alloc<uint8_t>(static_cast<size_t>(tk.cand_cnt));
                if (!d_expr_data[e] || !d_expr_valid[e]) return TQEX_SORT_ERR_DEVICE_ALLOC;
            }

            std::vector<uint32_t> h_any_null;
            uint32_t h_overflow = 0u;
            const int32_t erc = EvaluateExprKeysOnRows(expr_keys, d_cand_rows, tk.cand_cnt,
                                                       d_expr_data, d_expr_valid, device_id,
                                                       h_any_null, h_overflow);
            if (erc != TQEX_SORT_OK) return erc;
            if (h_overflow != 0u) return TQEX_SORT_ERR_UNSUPPORTED;

            for (size_t e = 0u; e < num_expr; ++e) {
                const uint32_t k = expr_keys[e].key_idx;
                SortKeyColDev &kc = keys_host[k];
                kc.data = d_expr_data[e];
                kc.valid_u8 = (h_any_null[e] != 0u) ? d_expr_valid[e] : nullptr;
                kc.has_nulls = (h_any_null[e] != 0u) ? 1u : 0u;
                kc.valid_is_u8 = (h_any_null[e] != 0u) ? 1u : 0u;
                if (kc.has_nulls != 0u && !FitsIn62Bits(kc.dtype, 0u) &&
                    kc.dtype != TQEX_TCR_I128) {
                    has_nullable_full64 = true;
                }
            }
            for (uint32_t k = 0u; k < plan->num_keys; ++k) {
                keys_host[k].compact_to_row = is_expr_key[k] ? nullptr : d_cand_rows;
            }
            const int32_t src = RunMultiKeySort(keys_host, plan, num_raw_varchar, has_i128,
                                                has_nullable_full64, tk.cand_cnt, nullptr, nullptr,
                                                n, slice_begin, slice_count, d_out_row_ids,
                                                device_id, d_cand_rows);
            if (src != TQEX_SORT_OK) return src;
            *h_out_count = slice_count;
            return TQEX_SORT_OK;
        }
    }

    // Standard full-table / fallback path.
    if (!has_active_cnt) {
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
    if (active_cnt == 0ULL) {
        *h_out_count = 0ULL;
        return TQEX_SORT_OK;
    }
    if (slice_count > 0ULL && !d_out_row_ids) return TQEX_SORT_ERR_INVALID_ARG;

    ScopedSortDevBufs temp_bufs;
    uint32_t *d_surv_row_ids = nullptr;
    if (d_filter_bitmask_or_null != nullptr) {
        d_surv_row_ids = temp_bufs.Alloc<uint32_t>(static_cast<size_t>(active_cnt));
        if (!d_surv_row_ids) return TQEX_SORT_ERR_DEVICE_ALLOC;
        const int32_t xrc = CompactFilterBitmaskToDeviceRows(d_filter_bitmask_or_null, n,
                                                             d_surv_row_ids, device_id);
        if (xrc != TQEX_SORT_OK) return xrc;
    }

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

    std::vector<uint32_t> h_any_null;
    uint32_t h_overflow = 0u;
    const int32_t erc = EvaluateExprKeysOnRows(expr_keys, d_surv_row_ids, active_cnt, d_expr_data,
                                               d_expr_valid, device_id, h_any_null, h_overflow);
    if (erc != TQEX_SORT_OK) return erc;
    if (h_overflow != 0u) return TQEX_SORT_ERR_UNSUPPORTED;
    if (slice_count == 0ULL) {
        *h_out_count = 0ULL;
        return TQEX_SORT_OK;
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
