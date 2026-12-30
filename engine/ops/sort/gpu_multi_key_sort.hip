// SPDX-License-Identifier: Apache-2.0
// Pure native GPU General Unbounded Multi-Key Mixed-Type GPU Sort & Bounded TopN.
// Exports:
//   - tenzza_sort_abi_version
//   - tenzza_sort_multi_key
//   - tenzza_sort_multi_key_filtered
//   - tenzza_sort_multi_key_expr_filtered
// Supports 1..16 mixed keys (I8..I64, U8..U64, BOOL, I128/DECIMAL(38,s), F32/F64 with strict
// DuckDB 1.3.0 total order -Inf < finite < +Inf < NaN and -0.0 == +0.0, Exact-Lex dict VARCHAR,
// Base-257 7-byte radix key + localized exact tie-breaker VARCHAR, direct TENZZA_COL_FIXED_COMP decode,
// and inline E3 expression sort keys), single-pass sample-threshold Top-K with multi-key boundary
// tie-cascading, per-key ASC/DESC and NULLS FIRST/NULLS LAST, stable tiebreak, LIMIT/OFFSET,
// and fail-closed non-binary collation guards. Portable across NVIDIA and AMD ROCm HIP.


#include "ops/sort/sort_internal.hpp"
#include "runtime/cancellation.hpp"
#include "string/german_string.hpp"

namespace tenzza::sort {
namespace {

constexpr uint64_t kGermanSortMinRows = 4096ULL;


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

__global__ void EvalExprSortKeyFilteredKernel(tenzza::expr::inlined::ExprInlineProgramRef ref,
                                              const uint32_t *d_surv_row_ids_or_null,
                                              uint64_t num_slots, void *d_out_data,
                                              uint8_t *d_out_valid_u8, uint32_t *d_any_null,
                                              uint32_t *d_overflow_flag,
                                              const volatile uint32_t *d_abort_flag = nullptr) {
    __shared__ TenzzaExprProgramDesc s_prog;
    __shared__ tenzza::expr::ExprProgramMeta s_meta;
    __shared__ tenzza::expr::ExprDeviceCol s_inputs[tenzza::expr::inlined::kInlineMaxInputs];
    tenzza::expr::inlined::LoadInlineProgramToShared(ref, s_prog, s_meta, s_inputs);

    const uint8_t out_dt = ref.output_dtype;
    uint32_t local_null = 0u;
    uint32_t local_ovf = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t cancel_iter = 0u;
    for (uint64_t slot = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         slot < num_slots; slot += stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u && tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
            return;
        }
        const uint64_t row = (d_surv_row_ids_or_null != nullptr)
                                 ? static_cast<uint64_t>(d_surv_row_ids_or_null[slot])
                                 : slot;
        const auto r = tenzza::expr::inlined::EvalFixedExprRow64(s_prog, s_meta, s_inputs, row);
        if (r.overflow != 0u) local_ovf = 1u;
        if (r.valid != 0u) {
            tenzza::expr::StoreScalar64ToCol(d_out_data, out_dt, slot, r.val);
            d_out_valid_u8[slot] = 1u;
        } else {
            tenzza::expr::StoreScalar64ToCol(d_out_data, out_dt, slot, 0ULL);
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
                                    uint64_t *d_radix257_out, uint32_t *d_max_len_out,
                                    const volatile uint32_t *d_abort_flag = nullptr) {
    __shared__ uint32_t s_max[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_max = 0u;
    uint32_t cancel_iter = 0u;
    for (uint64_t slot = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; slot < n;
         slot += stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u &&
            tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
            break;
        }
        const uint64_t row =
            (compact_to_row != nullptr) ? static_cast<uint64_t>(compact_to_row[slot]) : slot;
        if (!RowValidFlat(valid_bits, has_nulls, row)) {
            d_radix257_out[slot] = 0ULL;
            continue;
        }
        const uint32_t off = offsets[row];
        const uint32_t len = (lengths != nullptr) ? lengths[row] : (offsets[row + 1u] - off);
        if (len > local_max) local_max = len;
        const uint64_t flags = (len > kRadix257Bytes ? kFlexLongFlag : 0ULL) |
                               (len > tenzza::string::german::kGermanStrInlineMax ? kFlexGt12Flag : 0ULL);
        const uint8_t *ptr = (len > 0u && chars != nullptr) ? (chars + off) : nullptr;
        d_radix257_out[slot] = EncodeRadix257(ptr, len) | flags;
    }
    BlockReduceMaxToGlobalU32(local_max, s_max, d_max_len_out);
}

__global__ void BuildRadix257TransientDictKernel(SortKeyColDev col, const uint32_t *compact_to_row,
                                                 uint64_t n, uint64_t *d_radix257_out,
                                                 uint32_t *d_max_len_out,
                                                 const volatile uint32_t *d_abort_flag = nullptr) {
    __shared__ uint32_t s_max[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_max = 0u;
    uint32_t cancel_iter = 0u;
    for (uint64_t slot = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; slot < n;
         slot += stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u &&
            tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
            break;
        }
        const uint64_t row =
            (compact_to_row != nullptr) ? static_cast<uint64_t>(compact_to_row[slot]) : slot;
        uint32_t code = 0u;
        if (!ResolveTransientDictCode(col, row, code)) {
            d_radix257_out[slot] = 0ULL;
            continue;
        }
        const uint32_t off = col.offsets[code];
        const uint32_t len = (col.lengths != nullptr) ? col.lengths[code] : (col.offsets[code + 1u] - off);
        if (len > local_max) local_max = len;
        const uint64_t flags = (len > kRadix257Bytes ? kFlexLongFlag : 0ULL) |
                               (len > tenzza::string::german::kGermanStrInlineMax ? kFlexGt12Flag : 0ULL);
        const uint8_t *ptr = (len > 0u && col.data != nullptr)
                                 ? (static_cast<const uint8_t *>(col.data) + off)
                                 : nullptr;
        d_radix257_out[slot] = EncodeRadix257(ptr, len) | flags;
    }
    BlockReduceMaxToGlobalU32(local_max, s_max, d_max_len_out);
}

__global__ void BuildRadix257FlexKernel(tenzza::storage::internal::FlexStrColDev flex,
                                        const uint32_t *compact_to_row, uint64_t n,
                                        uint64_t *d_radix257_out, uint32_t *d_max_len_out,
                                        uint32_t *d_has_fsst_out,
                                        const volatile uint32_t *d_abort_flag = nullptr) {
    __shared__ uint32_t s_max[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    TopKKeyCursor cur{};
    uint32_t local_max = 0u;
    uint32_t local_fsst = 0u;
    uint32_t cancel_iter = 0u;
    for (uint64_t slot = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; slot < n;
         slot += stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u &&
            tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
            break;
        }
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
            if (sp.len > local_max) local_max = sp.len;
            const uint64_t flags =
                (sp.len > kRadix257Bytes ? kFlexLongFlag : 0ULL) |
                (sp.len > tenzza::string::german::kGermanStrInlineMax ? kFlexGt12Flag : 0ULL);
            d_radix257_out[slot] = EncodeRadix257(sp.ptr, sp.len) | flags;
        } else {
            local_fsst = 1u;
            bool is_long = false;
            const uint64_t r257 = EncodeRadix257Fsst(sp.ptr, sp.len, sym, slen, is_long);
            const uint32_t est_len = is_long ? 13u : kRadix257Bytes;
            if (est_len > local_max) local_max = est_len;
            d_radix257_out[slot] = r257 | (is_long ? (kFlexLongFlag | kFlexGt12Flag) : 0ULL);
        }
    }
    if (local_fsst != 0u) atomicOr(d_has_fsst_out, 1u);
    BlockReduceMaxToGlobalU32(local_max, s_max, d_max_len_out);
}

__global__ void BuildGermanAndRadix257FlatKernel(
    const uint8_t *__restrict__ chars, const uint32_t *__restrict__ offsets,
    const uint32_t *__restrict__ lengths, const uint64_t *__restrict__ valid_bits,
    uint8_t has_nulls, const uint32_t *__restrict__ compact_to_row, uint64_t n,
    tenzza::string::german::TenzzaGermanStr16 *__restrict__ d_german_out,
    uint64_t *__restrict__ d_radix257_out, uint32_t *__restrict__ d_max_len_out,
    const volatile uint32_t *d_abort_flag = nullptr) {
    __shared__ uint32_t s_max[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_max = 0u;
    uint32_t cancel_iter = 0u;
    for (uint64_t slot = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; slot < n;
         slot += stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u &&
            tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
            break;
        }
        const uint64_t row =
            (compact_to_row != nullptr) ? static_cast<uint64_t>(compact_to_row[slot]) : slot;
        if (!RowValidFlat(valid_bits, has_nulls, row)) {
            tenzza::string::german::StoreGermanStr16(
                d_german_out, slot, tenzza::string::german::MakeGermanStrNull());
            d_radix257_out[slot] = 0ULL;
            continue;
        }
        const uint32_t off = offsets[row];
        const uint32_t len = (lengths != nullptr) ? lengths[row] : (offsets[row + 1u] - off);
        if (len > local_max) local_max = len;
        const uint8_t *ptr = (len > 0u && chars != nullptr) ? (chars + off) : nullptr;
        const auto g = tenzza::string::german::MakeGermanStr16(ptr, len);
        tenzza::string::german::StoreGermanStr16(d_german_out, slot, g);
        const uint64_t flags = (len > kRadix257Bytes ? kFlexLongFlag : 0ULL) |
                               (len > tenzza::string::german::kGermanStrInlineMax ? kFlexGt12Flag : 0ULL);
        d_radix257_out[slot] = tenzza::string::german::GermanStrEncodeRadix257Prefix7(g) | flags;
    }
    BlockReduceMaxToGlobalU32(local_max, s_max, d_max_len_out);
}

__global__ void BuildRadix257FromGermanKernel(
    const tenzza::string::german::TenzzaGermanStr16 *__restrict__ d_german, uint8_t is_flex,
    uint64_t n, uint64_t *__restrict__ d_radix257_out, uint32_t *__restrict__ d_max_len_out,
    const volatile uint32_t *d_abort_flag = nullptr) {
    __shared__ uint32_t s_max[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_max = 0u;
    uint32_t cancel_iter = 0u;
    for (uint64_t slot = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; slot < n;
         slot += stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u &&
            tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
            break;
        }
        const auto g = tenzza::string::german::LoadGermanStr16(d_german, slot);
        if (tenzza::string::german::GermanStrIsNull(g)) {
            d_radix257_out[slot] = (is_flex != 0u) ? kFlexNullSentinel : 0ULL;
            continue;
        }
        if (g.len > local_max) local_max = g.len;
        const uint64_t flags =
            (g.len > kRadix257Bytes ? kFlexLongFlag : 0ULL) |
            (g.len > tenzza::string::german::kGermanStrInlineMax ? kFlexGt12Flag : 0ULL);
        d_radix257_out[slot] = tenzza::string::german::GermanStrEncodeRadix257Prefix7(g) | flags;
    }
    BlockReduceMaxToGlobalU32(local_max, s_max, d_max_len_out);
}

__device__ __forceinline__ uint64_t EncodeGermanSuffixM(
    const tenzza::string::german::TenzzaGermanStr16 &g, uint32_t m) {
    if (g.len <= kRadix257Bytes || tenzza::string::german::GermanStrIsNull(g) || m == 0u) return 0ULL;
    const uint32_t len = g.len;
    uint64_t key = 0ULL;
    if (len <= tenzza::string::german::kGermanStrInlineMax) {
        for (uint32_t j = 0u; j < m; ++j) {
            const uint32_t pos = kRadix257Bytes + j;
            key = key * kRadix257Base +
                  ((pos < len) ? (static_cast<uint64_t>(g.u.inl_tail[pos - 4u]) + 1ULL) : 0ULL);
        }
        return key;
    }
    return EncodeRadix257SuffixM(g.u.ptr, len, m);
}

template <typename KeyT>
__global__ void ExtractGermanSuffixMKeyKernel(
    const tenzza::string::german::TenzzaGermanStr16 *__restrict__ d_german, uint8_t descending,
    uint32_t m, uint32_t sbits, const uint32_t *__restrict__ d_slots, uint64_t n,
    KeyT *__restrict__ d_keys_out, const volatile uint32_t *d_abort_flag = nullptr) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const uint64_t mask = (1ULL << sbits) - 1ULL;
    const bool desc = (descending != 0u);
    uint32_t cancel_iter = 0u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u &&
            tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
            return;
        }
        const uint32_t slot = d_slots[i];
        const auto g = tenzza::string::german::LoadGermanStr16(d_german, slot);
        if (tenzza::string::german::GermanStrIsNull(g)) {
            d_keys_out[i] = static_cast<KeyT>(0ULL);
        } else {
            const uint64_t v = EncodeGermanSuffixM(g, m);
            d_keys_out[i] = static_cast<KeyT>(desc ? (mask - v) : v);
        }
    }
}

struct GermanMultiKeyRowCompare {
    const SortKeyColDev *keys;
    const tenzza::string::german::TenzzaGermanStr16 *const *german_views;
    uint32_t num_keys;
    uint8_t stable_tiebreak;

    __host__ __device__ inline int CompareKey(uint32_t k, uint32_t slot_a,
                                                    uint32_t slot_b) const {
        const SortKeyColDev &col = keys[k];
        const auto *gview = (german_views != nullptr) ? german_views[k] : nullptr;
        if (gview != nullptr) {
            const auto ga = tenzza::string::german::LoadGermanStr16(gview, slot_a);
            const auto gb = tenzza::string::german::LoadGermanStr16(gview, slot_b);
            return tenzza::string::german::GermanStrCompare(ga, gb);
        }
        const uint32_t row_a = ResolveSlotRow(col, slot_a);
        const uint32_t row_b = ResolveSlotRow(col, slot_b);
        const MultiKeyRowCompare fb{keys, num_keys, stable_tiebreak};
        return fb.CompareKeyValue(col, slot_a, slot_b, row_a, row_b);
    }

    // Keep inline (never nested __noinline__ inside CUB DeviceMergeSortBlockSortKernel:
    // CUDA 13.1 ptxas mis-converges BSSY/BAR.SYNC around 2-deep CALL.ABS.NOINC).
    __host__ __device__ inline bool Less(uint32_t slot_a, uint32_t slot_b) const {
        for (uint32_t k = 0u; k < num_keys; ++k) {
            const SortKeyColDev &col = keys[k];
            const auto *gview = (german_views != nullptr) ? german_views[k] : nullptr;
            int cmp = 0;
            if (gview != nullptr) {
                const auto ga = tenzza::string::german::LoadGermanStr16(gview, slot_a);
                const auto gb = tenzza::string::german::LoadGermanStr16(gview, slot_b);
                const bool va = !tenzza::string::german::GermanStrIsNull(ga);
                const bool vb = !tenzza::string::german::GermanStrIsNull(gb);
                if (va != vb) return (col.nulls_last != 0u) ? va : !va;
                if (!va) continue;
                cmp = tenzza::string::german::GermanStrCompare(ga, gb);
            } else {
                const uint32_t row_a = ResolveSlotRow(col, slot_a);
                const uint32_t row_b = ResolveSlotRow(col, slot_b);
                const bool va = RowValidCol(col, slot_a, row_a);
                const bool vb = RowValidCol(col, slot_b, row_b);
                if (va != vb) return (col.nulls_last != 0u) ? va : !va;
                if (!va) continue;
                const MultiKeyRowCompare fb{keys, num_keys, stable_tiebreak};
                cmp = fb.CompareKeyValue(col, slot_a, slot_b, row_a, row_b);
            }
            if (cmp != 0) return (col.descending != 0u) ? (cmp > 0) : (cmp < 0);
        }
        if (stable_tiebreak != 0u) return slot_a < slot_b;
        return false;
    }

    __host__ __device__ inline bool operator()(uint32_t slot_a, uint32_t slot_b) const {
        return Less(slot_a, slot_b);
    }
};

__device__ __forceinline__ bool GermanRunNeedsSortElem(
    const SortKeyColDev &vcol,
    const tenzza::string::german::TenzzaGermanStr16 *gview,
    uint32_t slot) {
    if (gview != nullptr) {
        const auto g = tenzza::string::german::LoadGermanStr16(gview, slot);
        return !tenzza::string::german::GermanStrIsNull(g) &&
               (g.len > tenzza::string::german::kGermanStrInlineMax);
    }
    return (vcol.radix257_keys[slot] & kFlexLongFlag) != 0ULL;
}

__device__ __forceinline__ bool SameGermanPrefixRun(
    const SortKeyColDev *keys,
    const tenzza::string::german::TenzzaGermanStr16 *const *gviews,
    const GermanMultiKeyRowCompare &cmp, uint32_t lk,
    uint32_t slot_a, uint32_t slot_b) {
    const auto *gv = (gviews != nullptr) ? gviews[lk] : nullptr;
    if (gv != nullptr) {
        const auto ga = tenzza::string::german::LoadGermanStr16(gv, slot_a);
        const auto gb = tenzza::string::german::LoadGermanStr16(gv, slot_b);
        if (!tenzza::string::german::GermanStrEqualPrefix12(ga, gb)) return false;
    } else {
        const SortKeyColDev &vcol = keys[lk];
        const uint32_t ra = ResolveSlotRow(vcol, slot_a);
        const uint32_t rb = ResolveSlotRow(vcol, slot_b);
        if (!RowValidCol(vcol, slot_a, ra) || !RowValidCol(vcol, slot_b, rb)) return false;
        const uint64_t pa = vcol.radix257_keys[slot_a] & kRadix257Mask57;
        const uint64_t pb = vcol.radix257_keys[slot_b] & kRadix257Mask57;
        if (pa != pb || (pa % kRadix257Base) == 0ULL) return false;
    }
    for (uint32_t k = 0u; k < lk; ++k) {
        const auto *gk = (gviews != nullptr) ? gviews[k] : nullptr;
        if (gk != nullptr) {
            const auto ga = tenzza::string::german::LoadGermanStr16(gk, slot_a);
            const auto gb = tenzza::string::german::LoadGermanStr16(gk, slot_b);
            const bool na = tenzza::string::german::GermanStrIsNull(ga);
            const bool nb = tenzza::string::german::GermanStrIsNull(gb);
            if (na != nb) return false;
            if (!na && !tenzza::string::german::GermanStrEqual(ga, gb)) return false;
        } else {
            const SortKeyColDev &col = keys[k];
            const uint32_t r0 = ResolveSlotRow(col, slot_a);
            const uint32_t r1 = ResolveSlotRow(col, slot_b);
            const bool va = RowValidCol(col, slot_a, r0);
            const bool vb = RowValidCol(col, slot_b, r1);
            if (va != vb || (va && cmp.CompareKey(k, slot_a, slot_b) != 0)) return false;
        }
    }
    return true;
}

__global__ void ResolveGermanSmallRunsKernel(
    const uint32_t *d_in, uint32_t *d_out, uint64_t sort_n, uint64_t slice_begin,
    uint64_t slice_end, const SortKeyColDev *d_keys,
    const tenzza::string::german::TenzzaGermanStr16 *const *d_gviews, uint32_t lk,
    GermanMultiKeyRowCompare cmp, uint32_t *d_large_s, uint32_t *d_large_e,
    uint32_t *d_s_cnt, uint32_t *d_e_cnt, uint32_t max_large) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const SortKeyColDev &vcol = d_keys[lk];
    const auto *gview = (d_gviews != nullptr) ? d_gviews[lk] : nullptr;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < sort_n;
         i += stride) {
        const uint32_t cur_s = d_in[i];
        const bool sp = (i > 0ULL) && SameGermanPrefixRun(d_keys, d_gviews, cmp, lk, d_in[i - 1ULL], cur_s);
        const bool sn = (i + 1ULL < sort_n) && SameGermanPrefixRun(d_keys, d_gviews, cmp, lk, cur_s, d_in[i + 1ULL]);
        if (!sp && sn) {
            uint32_t buf[kSmallRunMaxLen];
            buf[0] = cur_s;
            bool any_long = GermanRunNeedsSortElem(vcol, gview, cur_s);
            uint32_t len = 1u;
            while (len <= kSmallRunMaxLen && i + len < sort_n) {
                const uint32_t nxt = d_in[i + len];
                if (!SameGermanPrefixRun(d_keys, d_gviews, cmp, lk, cur_s, nxt)) break;
                if (len < kSmallRunMaxLen) {
                    buf[len] = nxt;
                    if (GermanRunNeedsSortElem(vcol, gview, nxt)) any_long = true;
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
            while (back <= kSmallRunMaxLen && i >= back &&
                   SameGermanPrefixRun(d_keys, d_gviews, cmp, lk, d_in[i - back], cur_s)) {
                ++back;
            }
            if (back > kSmallRunMaxLen) {
                const uint32_t pos = atomicAdd(d_e_cnt, 1u);
                if (pos < max_large) d_large_e[pos] = static_cast<uint32_t>(i + 1ULL);
            }
        }
    }
}

__global__ void SortGermanMediumRunsBitonicKernel(
    uint32_t *d_slots, const uint32_t *d_starts, const uint32_t *d_ends, uint32_t num_runs,
    uint64_t slice_begin, uint64_t slice_end, const SortKeyColDev *d_keys,
    const tenzza::string::german::TenzzaGermanStr16 *const *d_gviews, uint32_t lk,
    GermanMultiKeyRowCompare cmp, uint32_t *d_giant_s, uint32_t *d_giant_e,
    uint32_t *d_giant_cnt, uint32_t max_giants) {
    __shared__ uint32_t s_slots[kMedRunMaxLen];
    __shared__ uint32_t s_any_long;
    const uint32_t tid = threadIdx.x;
    const SortKeyColDev &vcol = d_keys[lk];
    const auto *gview = (d_gviews != nullptr) ? d_gviews[lk] : nullptr;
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
                if (GermanRunNeedsSortElem(vcol, gview, sl)) l_long = 1u;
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
                        if (((i & k) == 0u) ? less_s(b, a) : less_s(a, b)) {
                            s_slots[i] = b;
                            s_slots[ixj] = a;
                        }
                    }
                }
                __syncthreads();
            }
        }
        for (uint32_t i = tid; i < len; i += kBlockThreads) d_slots[s + i] = s_slots[i];
        __syncthreads();
    }
}

__global__ void CheckGermanRunAnyLongKernel(
    const uint32_t *d_slots, const SortKeyColDev *d_keys,
    const tenzza::string::german::TenzzaGermanStr16 *const *d_gviews, uint32_t lk,
    uint32_t start, uint32_t len, uint32_t *d_flag) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const SortKeyColDev &vcol = d_keys[lk];
    const auto *gview = (d_gviews != nullptr) ? d_gviews[lk] : nullptr;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < len;
         i += stride) {
        if (GermanRunNeedsSortElem(vcol, gview, d_slots[start + i])) {
            atomicOr(d_flag, 1u);
            return;
        }
    }
}

int32_t ResolveGermanLongVarcharFullSort(
    uint32_t *&d_cur, uint32_t *&d_nxt, uint64_t *d_rad_in, uint64_t *d_rad_out, void *d_temp,
    size_t temp_alloc, uint32_t *d_aux_flags, uint8_t *h_meta, const SortKeyColDev *keys_host,
    SortKeyColDev *d_keys_desc,
    const tenzza::string::german::TenzzaGermanStr16 *const *d_german_ptrs, uint32_t num_keys,
    const uint32_t *h_need_tiebreak, uint64_t sort_n, uint64_t slice_begin, uint64_t slice_end,
    GermanMultiKeyRowCompare cmp, hipStream_t stream) {
    const size_t keys_bytes = num_keys * sizeof(SortKeyColDev);
    std::memcpy(h_meta, keys_host, keys_bytes);
    if (HipFail(hipMemcpyAsync(d_keys_desc, h_meta, keys_bytes, hipMemcpyHostToDevice, stream))) {
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }
    const uint32_t max_large = static_cast<uint32_t>(sort_n / (kSmallRunMaxLen + 1u) + 2u);
    const uint32_t max_giants = static_cast<uint32_t>(sort_n / (kMedRunMaxLen + 1u) + 2u);
    uint32_t *d_large_s = reinterpret_cast<uint32_t *>(d_rad_in);
    uint32_t *d_large_e = d_large_s + max_large;
    uint32_t *d_sorted_s = reinterpret_cast<uint32_t *>(d_rad_out);
    uint32_t *d_sorted_e = d_sorted_s + max_large;
    uint32_t *d_giant_s = d_large_s;
    uint32_t *d_giant_e = d_large_s + max_giants;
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
        if (h_need_tiebreak[lk] == 0u) continue;
        if (HipFail(hipMemcpyAsync(d_nxt, d_cur, static_cast<size_t>(sort_n) * sizeof(uint32_t),
                                   hipMemcpyDeviceToDevice, stream)) ||
            HipFail(hipMemsetAsync(d_aux_flags, 0, sizeof(uint32_t) * 4u, stream))) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }
        ResolveGermanSmallRunsKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_cur, d_nxt, sort_n, slice_begin, slice_end, d_keys_desc, d_german_ptrs, lk, cmp,
            d_large_s, d_large_e, d_aux_flags + 0, d_aux_flags + 1, max_large);
        if (!d2h_sync(h_cnts, d_aux_flags, sizeof(uint32_t) * 2u)) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        std::swap(d_cur, d_nxt);
        const uint32_t n_large = h_cnts[0];
        if (n_large == 0u) continue;
        if (n_large != h_cnts[1] || n_large > max_large) return TENZZA_SORT_ERR_KERNEL_LAUNCH;

        size_t need_rk = 0u, rk_cap = 0u;
        void *rk_tmp = nullptr;
        if (HipFail(tenzza::runtime::prim::RadixSortKeys(nullptr, need_rk, d_large_s, d_sorted_s,
                                                         n_large, false, stream))) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }
        if (!ensure_tmp(need_rk, rk_tmp, rk_cap)) return TENZZA_SORT_ERR_DEVICE_ALLOC;
        size_t es = rk_cap, ee = rk_cap;
        if (HipFail(tenzza::runtime::prim::RadixSortKeys(rk_tmp, es, d_large_s, d_sorted_s, n_large,
                                                         false, stream)) ||
            HipFail(tenzza::runtime::prim::RadixSortKeys(rk_tmp, ee, d_large_e, d_sorted_e, n_large,
                                                         false, stream)) ||
            HipFail(hipMemsetAsync(d_aux_flags + 2, 0, sizeof(uint32_t), stream))) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }

        SortGermanMediumRunsBitonicKernel<<<std::min<uint32_t>(n_large, 4096u), kBlockThreads, 0, stream>>>(
            d_cur, d_sorted_s, d_sorted_e, n_large, slice_begin, slice_end, d_keys_desc,
            d_german_ptrs, lk, cmp, d_giant_s, d_giant_e, d_aux_flags + 2, max_giants);
        if (!d2h_sync(h_cnts, d_aux_flags + 2, sizeof(uint32_t))) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        const uint32_t n_giants = h_cnts[0];
        if (n_giants == 0u) continue;
        if (n_giants > max_giants) return TENZZA_SORT_ERR_KERNEL_LAUNCH;

        std::vector<uint32_t> h_gs(n_giants), h_ge(n_giants);
        const size_t g_bytes = static_cast<size_t>(n_giants) * sizeof(uint32_t);
        if (HipFail(hipMemcpyAsync(h_gs.data(), d_giant_s, g_bytes, hipMemcpyDeviceToHost, stream)) ||
            !d2h_sync(h_ge.data(), d_giant_e, g_bytes)) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }

        for (uint32_t g = 0u; g < n_giants; ++g) {
            if (h_ge[g] <= h_gs[g]) continue;
            const uint32_t gs = h_gs[g], glen = h_ge[g] - gs;
            if (HipFail(hipMemsetAsync(d_aux_flags + 3, 0, sizeof(uint32_t), stream))) {
                return TENZZA_SORT_ERR_KERNEL_LAUNCH;
            }
            CheckGermanRunAnyLongKernel<<<std::min<uint32_t>(GridBlocksFor(glen), 1024u), kBlockThreads, 0, stream>>>(
                d_cur, d_keys_desc, d_german_ptrs, lk, gs, glen, d_aux_flags + 3);
            if (!d2h_sync(h_cnts, d_aux_flags + 3, sizeof(uint32_t))) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
            if (h_cnts[0] == 0u) continue;
            size_t need_m = 0u, use_cap = 0u;
            void *use_tmp = nullptr;
            if (HipFail(tenzza::runtime::prim::MergeSortPairs(nullptr, need_m, d_cur + gs,
                                                              d_nxt + gs, glen, cmp, stream))) {
                return TENZZA_SORT_ERR_KERNEL_LAUNCH;
            }
            if (!ensure_tmp(need_m, use_tmp, use_cap)) return TENZZA_SORT_ERR_DEVICE_ALLOC;
            size_t exec_m = use_cap;
            if (HipFail(tenzza::runtime::prim::MergeSortPairs(use_tmp, exec_m, d_cur + gs,
                                                              d_nxt + gs, glen, cmp, stream))) {
                return TENZZA_SORT_ERR_KERNEL_LAUNCH;
            }
        }
    }
    return TENZZA_SORT_OK;
}

struct SortKeyTightBound {
    bool valid = false;
    uint64_t min_canon = 0ULL;
    uint64_t span = 0ULL;
    uint32_t tight_bits = 64u;
};

struct PackedBiasedPassPlan {
    uint32_t num_cols = 0u;
    uint32_t total_bits = 0u;
    uint8_t key_idxs[kMaxPackedKeysPerPass]{};
    uint8_t val_bits[kMaxPackedKeysPerPass]{};
    uint8_t shifts[kMaxPackedKeysPerPass]{};
    uint8_t is_biased[kMaxPackedKeysPerPass]{};
    uint64_t min_canons[kMaxPackedKeysPerPass]{};
    uint64_t spans[kMaxPackedKeysPerPass]{};
};

struct BiasedRadixPassStep {
    RadixPassKind kind = RadixPassKind::kPackedFixed;
    uint32_t key_idx = 0u;
    PackedBiasedPassPlan packed{};
};

inline uint32_t BitWidthU64Host(uint64_t x) {
    uint32_t bits = 0u;
    while (x > 0ULL) {
        x >>= 1u;
        ++bits;
    }
    return bits;
}

bool ExtractFixedCompTightBound(const std::shared_ptr<tenzza::storage::internal::GpuColEntry> &entry,
                                int32_t dtype, uint8_t kc_has_nulls, uint64_t n,
                                SortKeyTightBound &out) {
    out = SortKeyTightBound{};
    if (!entry || n == 0ULL || kc_has_nulls != 0u) return false;
    bool is_signed = false;
    int64_t type_min = 0LL, type_max = 0LL;
    switch (dtype) {
    case TENZZA_DTYPE_I8:   is_signed = true;  type_min = -128LL; type_max = 127LL; break;
    case TENZZA_DTYPE_I16:  is_signed = true;  type_min = -32768LL; type_max = 32767LL; break;
    case TENZZA_DTYPE_I32:  is_signed = true;  type_min = std::numeric_limits<int32_t>::min(); type_max = std::numeric_limits<int32_t>::max(); break;
    case TENZZA_DTYPE_I64:  is_signed = true;  type_min = std::numeric_limits<int64_t>::min(); type_max = std::numeric_limits<int64_t>::max(); break;
    case TENZZA_DTYPE_U8:   type_max = 255LL; break;
    case TENZZA_DTYPE_U16:  type_max = 65535LL; break;
    case TENZZA_DTYPE_U32:  type_max = 4294967295LL; break;
    case TENZZA_DTYPE_U64:  type_max = std::numeric_limits<int64_t>::max(); break;
    case TENZZA_DTYPE_BOOL: type_max = 1LL; break;
    default: return false; // Strictly reject F32/F64 (NaN), I128, VARCHAR.
    }

    int64_t gmin = std::numeric_limits<int64_t>::max(), gmax = std::numeric_limits<int64_t>::min();
    bool have_bounds = false;
    if (entry->layout == TENZZA_COL_FIXED_COMP && entry->fixed_comp) {
        const auto &fc = *entry->fixed_comp;
        if (fc.has_null || fc.total_rows < n || fc.num_segs == 0u || fc.h_segs.size() != fc.num_segs) return false;
        uint64_t covered = 0ULL;
        for (const auto &seg : fc.h_segs) {
            if (seg.row_count == 0u) continue;
            if (seg.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL || seg.valid_kind != TENZZA_VALID_ALL_VALID ||
                seg.seg_has_null != 0u || seg.has_minmax == 0u || seg.min_val > seg.max_val ||
                seg.min_val < type_min || seg.max_val > type_max) return false;
            gmin = std::min(gmin, seg.min_val);
            gmax = std::max(gmax, seg.max_val);
            covered += static_cast<uint64_t>(seg.row_count);
            have_bounds = true;
        }
        if (!have_bounds || covered < n) return false;
    } else if (entry->layout == TENZZA_COL_FIXED && entry->fixed) {
        const auto &ff = *entry->fixed;
        if (!is_signed || ff.has_null || ff.rows < n || ff.min_val > ff.max_val ||
            ff.min_val < type_min || ff.max_val > type_max) return false;
        gmin = ff.min_val; gmax = ff.max_val; have_bounds = true;
    }
    if (!have_bounds || gmin > gmax) return false;
    const uint64_t min_c = CanonicalOrderFromScalar(static_cast<uint64_t>(gmin), gmin, dtype);
    const uint64_t max_c = CanonicalOrderFromScalar(static_cast<uint64_t>(gmax), gmax, dtype);
    if (min_c > max_c) return false;
    const uint64_t span = max_c - min_c;
    const uint32_t tb = BitWidthU64Host(span);
    if (tb >= ExactRadixValBits(dtype, 0u)) return false;
    out = SortKeyTightBound{true, min_c, span, tb};
    return true;
}

template <typename KeyT>
__global__ void ExtractTightBiasedSingleKeyKernel(SortKeyColDev col, uint64_t min_canon,
                                                  uint64_t span,
                                                  const uint32_t *__restrict__ d_slots_or_null,
                                                  uint64_t n, KeyT *__restrict__ d_keys_out,
                                                  const volatile uint32_t *d_abort_flag = nullptr) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const bool desc = (col.descending != 0u);
    TopKKeyCursor cur{};
    uint32_t cancel_iter = 0u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u &&
            tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
            return;
        }
        const uint32_t slot =
            (d_slots_or_null != nullptr) ? d_slots_or_null[i] : static_cast<uint32_t>(i);
        const uint32_t row = ResolveSlotRow(col, slot);
        const uint64_t v = CanonicalOrderU64(col, slot, row, &cur) - min_canon;
        d_keys_out[i] = static_cast<KeyT>(desc ? (span - v) : v);
    }
}

template <typename KeyT>
__global__ void ExtractPackedBiasedKeysKernel(const SortKeyColDev *__restrict__ d_keys_desc,
                                              PackedBiasedPassPlan plan,
                                              const uint32_t *__restrict__ d_slots_or_null,
                                              uint64_t n, KeyT *__restrict__ d_keys_out,
                                              const volatile uint32_t *d_abort_flag = nullptr) {
    __shared__ SortKeyColDev s_cols[kMaxPackedKeysPerPass];
    const uint32_t nc = plan.num_cols;
    if (threadIdx.x < nc) s_cols[threadIdx.x] = d_keys_desc[plan.key_idxs[threadIdx.x]];
    __syncthreads();
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t cancel_iter = 0u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u &&
            tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
            return;
        }
        const uint32_t slot =
            (d_slots_or_null != nullptr) ? d_slots_or_null[i] : static_cast<uint32_t>(i);
        uint64_t packed = 0ULL;
        for (uint32_t c = 0u; c < nc; ++c) {
            const SortKeyColDev &col = s_cols[c];
            const uint32_t row = ResolveSlotRow(col, slot);
            uint64_t field = 0ULL;
            if (plan.is_biased[c] != 0u) {
                const uint64_t v = CanonicalOrderU64(col, slot, row, nullptr) - plan.min_canons[c];
                field = (col.descending != 0u) ? (plan.spans[c] - v) : v;
            } else {
                field = EncodeTightFixedKey(col, slot, row, plan.val_bits[c], nullptr);
            }
            packed |= (field << plan.shifts[c]);
        }
        d_keys_out[i] = static_cast<KeyT>(packed);
    }
}

inline void BuildBiasedRadixPassSchedule(const SortKeyColDev *keys_host,
                                         const SortKeyTightBound *bounds_or_null,
                                         uint32_t num_keys,
                                         std::vector<BiasedRadixPassStep> &out) {
    out.clear();
    auto eff_bits = [&](uint32_t idx) -> uint32_t {
        return (bounds_or_null && bounds_or_null[idx].valid) ? bounds_or_null[idx].tight_bits
                                                             : ExactRadixKeyBits(keys_host[idx]);
    };
    auto can_pack = [&](uint32_t idx) -> bool {
        return (bounds_or_null && bounds_or_null[idx].valid) || CanPackFixedRadixKey(keys_host[idx]);
    };
    for (int32_t k = static_cast<int32_t>(num_keys) - 1; k >= 0;) {
        const uint32_t ku = static_cast<uint32_t>(k);
        if (bounds_or_null && bounds_or_null[ku].valid && bounds_or_null[ku].tight_bits == 0u) {
            --k; continue; // Constant non-null key: 0 passes required.
        }
        if (can_pack(ku)) {
            std::vector<uint32_t> group;
            uint32_t sum_bits = 0u;
            int32_t scan = k;
            while (scan >= 0 && group.size() < kMaxPackedKeysPerPass) {
                const uint32_t su = static_cast<uint32_t>(scan);
                if (bounds_or_null && bounds_or_null[su].valid && bounds_or_null[su].tight_bits == 0u) { --scan; continue; }
                if (!can_pack(su)) break;
                const uint32_t nb = eff_bits(su);
                if (!group.empty() && sum_bits + nb > 64u) break;
                sum_bits += nb; group.push_back(su); --scan;
            }
            BiasedRadixPassStep step{RadixPassKind::kPackedFixed, group.back(), PackedBiasedPassPlan{}};
            step.packed.num_cols = static_cast<uint32_t>(group.size());
            step.packed.total_bits = sum_bits;
            uint32_t shift = 0u;
            for (size_t gi = 0u; gi < group.size(); ++gi) {
                const uint32_t idx = group[gi], pos = static_cast<uint32_t>(group.size() - 1u - gi);
                const bool biased = (bounds_or_null && bounds_or_null[idx].valid);
                step.packed.key_idxs[pos] = static_cast<uint8_t>(idx);
                step.packed.is_biased[pos] = biased ? 1u : 0u;
                step.packed.val_bits[pos] = static_cast<uint8_t>(
                    biased ? bounds_or_null[idx].tight_bits
                           : ExactRadixValBits(keys_host[idx].dtype, keys_host[idx].use_exact_lex_dict));
                step.packed.min_canons[pos] = biased ? bounds_or_null[idx].min_canon : 0ULL;
                step.packed.spans[pos] = biased ? bounds_or_null[idx].span : 0ULL;
                step.packed.shifts[pos] = static_cast<uint8_t>(shift);
                shift += eff_bits(idx);
            }
            out.push_back(step); k = scan;
        } else {
            const RadixPassKind kind = (keys_host[ku].dtype == TENZZA_DTYPE_VARCHAR && keys_host[ku].use_exact_lex_dict == 0u)
                                           ? RadixPassKind::kRawVarchar : RadixPassKind::kNullableFull64;
            out.push_back(BiasedRadixPassStep{kind, ku, PackedBiasedPassPlan{}});
            --k;
        }
    }
}

template <typename KeyT>
bool RunPackedFixedPassTyped(const SortKeyColDev *keys_host, const SortKeyColDev *d_keys_desc,
                             const PackedBiasedPassPlan &packed, const uint32_t *d_slots_opt,
                             uint32_t *d_rows_a, uint32_t *d_rows_b, int &val_sel, uint64_t sort_n,
                             uint32_t grid, void *d_rad_in_raw, void *d_rad_out_raw, void *d_temp,
                             size_t temp_alloc, const volatile uint32_t *d_cancel_flag,
                             hipStream_t stream) {
    auto *d_kin = static_cast<KeyT *>(d_rad_in_raw);
    auto *d_kout = static_cast<KeyT *>(d_rad_out_raw);
    uint32_t *d_cur_rows = (val_sel != 0) ? d_rows_b : d_rows_a;
    if (packed.num_cols == 1u) {
        const SortKeyColDev &col = keys_host[packed.key_idxs[0]];
        if (packed.is_biased[0] != 0u) {
            ExtractTightBiasedSingleKeyKernel<KeyT><<<grid, kBlockThreads, 0, stream>>>(
                col, packed.min_canons[0], packed.spans[0], d_slots_opt, sort_n, d_kin, d_cancel_flag);
        } else {
            ExtractTightSingleKeyKernel<KeyT><<<grid, kBlockThreads, 0, stream>>>(
                col, packed.val_bits[0], d_cur_rows, sort_n, d_kin, d_cancel_flag);
        }
    } else {
        ExtractPackedBiasedKeysKernel<KeyT><<<grid, kBlockThreads, 0, stream>>>(
            d_keys_desc, packed, d_slots_opt, sort_n, d_kin, d_cancel_flag);
    }
    if (HipFail(hipGetLastError())) return false;
    int key_sel = 0;
    size_t exec_t = temp_alloc;
    return !HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer(
        d_temp, exec_t, d_kin, d_kout, d_rows_a, d_rows_b, key_sel, val_sel,
        static_cast<size_t>(sort_n), false, 0u, packed.total_bits, stream));
}

__global__ void ExtractRadixKeyFull64Kernel(SortKeyColDev col, const uint32_t *d_slots, uint64_t n,
                                            uint64_t *d_keys_out,
                                            const volatile uint32_t *d_abort_flag = nullptr) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const bool desc = (col.descending != 0u);
    TopKKeyCursor cur{};
    uint32_t cancel_iter = 0u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u && tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
            return;
        }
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
                                      uint8_t *d_null_keys_out,
                                      const volatile uint32_t *d_abort_flag = nullptr) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const uint8_t null_rank = (col.nulls_last != 0u) ? 1u : 0u;
    const uint8_t valid_rank = (col.nulls_last != 0u) ? 0u : 1u;
    TopKKeyCursor cur{};
    uint32_t cancel_iter = 0u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u && tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
            return;
        }
        const uint32_t slot = d_slots[i];
        const uint32_t row = ResolveSlotRow(col, slot);
        d_null_keys_out[i] = RowValidCol(col, slot, row, &cur) ? valid_rank : null_rank;
    }
}


// ---------------------------------------------------------------------------
// Host Helpers: Bitmask Count/Expand, Multi-Key Sort, Key Resolution
// ---------------------------------------------------------------------------

int32_t CountActiveRowsDevice(const uint64_t *d_filter, uint64_t n, int32_t device_id,
                              uint64_t &active_out) {
    active_out = 0ULL;
    if (n == 0ULL) return TENZZA_SORT_OK;
    const uint64_t num_words = (n + 63ULL) >> 6u;
    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign,
                                                   device_id);
    if (!sc || !sc.Ensure(kScratchAlign, 64u, device_id)) return TENZZA_SORT_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_SORT_ERR_KERNEL_LAUNCH;

    auto *d_total = reinterpret_cast<unsigned long long *>(sc.d_base());
    if (HipFail(hipMemsetAsync(d_total, 0, sizeof(unsigned long long), stream))) {
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }
    const uint32_t sm_grid = std::clamp<uint32_t>(prof.multiprocessor_count * 16u, 128u, 4096u);
    const uint32_t grid = std::min<uint32_t>(GridBlocksFor(num_words), sm_grid);
    CountBitmaskActiveKernel<<<grid, kBlockThreads, 0, stream>>>(d_filter, n, num_words, d_total);
    auto *h_total = reinterpret_cast<unsigned long long *>(sc.h_meta());
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_total, d_total, sizeof(unsigned long long), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }
    active_out = static_cast<uint64_t>(*h_total);
    return TENZZA_SORT_OK;
}

int32_t RunMultiKeySort(SortKeyColDev *keys_host, const TenzzaSortPlanDesc *plan,
                        uint32_t num_raw_varchar, bool has_i128, bool has_nullable_full64,
                        uint64_t sort_n, const uint32_t *d_device_compact_rows_or_null,
                        const uint64_t *d_filter_mask_or_null, uint64_t total_table_rows,
                        uint64_t slice_begin, uint64_t slice_count, uint32_t *d_out_row_ids,
                        int32_t device_id,
                        const uint32_t *d_external_out_map_or_null = nullptr,
                        tenzza::runtime::arena_pool::ExecSlotLease *reuse_sc_or_null = nullptr,
                        size_t reuse_prefix_bytes = 0u,
                        const SortKeyTightBound *tight_bounds_or_null = nullptr) {
    if (tenzza::runtime::IsActiveThreadCancelled()) {
        return TENZZA_ERR_CANCELLED;
    }
    const volatile uint32_t *d_cancel_flag = tenzza::runtime::GetActiveThreadCancelFlag();
    const size_t n_sz = static_cast<size_t>(sort_n);
    const bool use_dev_compact = (d_device_compact_rows_or_null != nullptr);
    const bool use_filter_compact = (!use_dev_compact && d_filter_mask_or_null != nullptr);
    const size_t num_filter_words =
        use_filter_compact ? static_cast<size_t>((total_table_rows + 63ULL) >> 6u) : 0u;

    const auto &sort_prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
    const uint64_t german_vram_budget =
        (sort_prof.total_vram_bytes > 0ULL)
            ? std::clamp<uint64_t>(sort_prof.total_vram_bytes / 8ULL, 64ULL << 20, 512ULL << 20)
            : (256ULL << 20);
    bool try_german[TENZZA_SORT_MAX_KEYS]{};
    uint32_t num_try_german = 0u;
    if (sort_n >= kGermanSortMinRows && num_raw_varchar > 0u) {
        uint64_t used_german_bytes = 0ULL;
        const uint64_t per_key_bytes =
            sort_n * static_cast<uint64_t>(sizeof(tenzza::string::german::TenzzaGermanStr16));
        for (uint32_t k = 0u; k < plan->num_keys; ++k) {
            if (keys_host[k].dtype == TENZZA_DTYPE_VARCHAR &&
                keys_host[k].use_exact_lex_dict == 0u &&
                keys_host[k].is_transient_dict == 0u &&
                per_key_bytes <= german_vram_budget &&
                used_german_bytes <= german_vram_budget - per_key_bytes) {
                try_german[k] = true;
                used_german_bytes += per_key_bytes;
                ++num_try_german;
            }
        }
    }

    std::vector<BiasedRadixPassStep> radix_schedule;
    size_t rad_elem_sz = (num_raw_varchar > 0u) ? sizeof(uint64_t) : 0u;
    bool need_u8_null_buf = has_nullable_full64 || (num_raw_varchar > 0u);
    size_t temp_radix = 0u, temp_merge = 0u, temp_word_scan = 0u;
    if (use_filter_compact &&
        HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, temp_word_scan,
                                            static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), num_filter_words,
                                            nullptr))) {
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }
    if (sort_n > 1ULL) {
        if (!has_i128) {
            BuildBiasedRadixPassSchedule(keys_host, tight_bounds_or_null, plan->num_keys,
                                         radix_schedule);
            for (const auto &step : radix_schedule) {
                if (step.kind == RadixPassKind::kPackedFixed) {
                    const uint32_t tb = step.packed.total_bits;
                    bool ok = false;
                    if (tb <= 8u) {
                        rad_elem_sz = std::max(rad_elem_sz, sizeof(uint8_t));
                        ok = QueryRadixPairsDoubleBufferTemp<uint8_t>(n_sz, tb, temp_radix);
                    } else if (tb <= 16u) {
                        rad_elem_sz = std::max(rad_elem_sz, sizeof(uint16_t));
                        ok = QueryRadixPairsDoubleBufferTemp<uint16_t>(n_sz, tb, temp_radix);
                    } else if (tb <= 32u) {
                        rad_elem_sz = std::max(rad_elem_sz, sizeof(uint32_t));
                        ok = QueryRadixPairsDoubleBufferTemp<uint32_t>(n_sz, tb, temp_radix);
                    } else {
                        rad_elem_sz = std::max(rad_elem_sz, sizeof(uint64_t));
                        ok = QueryRadixPairsDoubleBufferTemp<uint64_t>(n_sz, tb, temp_radix);
                    }
                    if (!ok) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
                } else if (step.kind == RadixPassKind::kNullableFull64) {
                    rad_elem_sz = sizeof(uint64_t);
                    if (!QueryRadixPairsDoubleBufferTemp<uint64_t>(n_sz, 64u, temp_radix)) {
                        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
                    }
                } else {
                    rad_elem_sz = sizeof(uint64_t);
                    const uint32_t pb = ExactRadixKeyBits(keys_host[step.key_idx]);
                    if (!QueryRadixPairsDoubleBufferTemp<uint64_t>(n_sz, pb, temp_radix) ||
                        !QueryRadixPairsDoubleBufferTemp<uint32_t>(n_sz, 9u, temp_radix) ||
                        !QueryRadixPairsDoubleBufferTemp<uint32_t>(n_sz, 17u, temp_radix) ||
                        !QueryRadixPairsDoubleBufferTemp<uint32_t>(n_sz, 25u, temp_radix) ||
                        !QueryRadixPairsDoubleBufferTemp<uint64_t>(n_sz, 33u, temp_radix) ||
                        !QueryRadixPairsDoubleBufferTemp<uint64_t>(n_sz, 41u, temp_radix)) {
                        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
                    }
                }
            }
            if (need_u8_null_buf &&
                !QueryRadixPairsDoubleBufferTemp<uint8_t>(n_sz, 1u, temp_radix)) {
                return TENZZA_SORT_ERR_KERNEL_LAUNCH;
            }
        } else {
            if (HipFail(QueryMultiKeyMergeSortTempBytes(n_sz, plan->num_keys,
                                                        plan->stable_tiebreak, temp_merge))) {
                return TENZZA_SORT_ERR_KERNEL_LAUNCH;
            }
            if (num_try_german > 0u) {
                size_t temp_gmerge = 0u;
                const GermanMultiKeyRowCompare dummy_gcmp{
                    nullptr, nullptr, plan->num_keys, plan->stable_tiebreak};
                if (HipFail(tenzza::runtime::prim::MergeSortPairs(
                        nullptr, temp_gmerge, static_cast<uint32_t *>(nullptr),
                        static_cast<uint32_t *>(nullptr), n_sz, dummy_gcmp, nullptr))) {
                    return TENZZA_SORT_ERR_KERNEL_LAUNCH;
                }
                temp_merge = std::max(temp_merge, temp_gmerge);
            }
        }
    }

    const size_t temp_alloc = AlignUp(
        std::max({temp_radix, temp_merge, temp_word_scan, kScratchAlign}));
    const bool may_use_radix = (sort_n > 1ULL) && !has_i128 && (rad_elem_sz > 0u);
    const size_t keys_desc_bytes = TENZZA_SORT_MAX_KEYS * sizeof(SortKeyColDev);

    size_t need_dev = AlignUp(keys_desc_bytes) + kScratchAlign * 5u + temp_alloc;
    auto add_arr = [&](size_t cnt, size_t elem) -> bool {
        size_t b = 0u;
        if (MulOverflow(cnt, elem, &b)) return false;
        return !AddOverflow(need_dev, AlignUp(b == 0u ? kScratchAlign : b), &need_dev);
    };
    if (!add_arr(n_sz, sizeof(uint32_t)) || !add_arr(n_sz, sizeof(uint32_t))) {
        return TENZZA_SORT_ERR_DEVICE_ALLOC;
    }
    if (use_filter_compact &&
        (!add_arr(n_sz, sizeof(uint32_t)) || !add_arr(num_filter_words, sizeof(uint32_t)) ||
         !add_arr(num_filter_words, sizeof(uint32_t)))) {
        return TENZZA_SORT_ERR_DEVICE_ALLOC;
    }
    if (sort_n > 1ULL) {
        for (uint32_t i = 0u; i < num_raw_varchar; ++i) {
            if (!add_arr(n_sz, sizeof(uint64_t))) return TENZZA_SORT_ERR_DEVICE_ALLOC;
        }
        for (uint32_t i = 0u; i < num_try_german; ++i) {
            if (!add_arr(n_sz, sizeof(tenzza::string::german::TenzzaGermanStr16))) {
                return TENZZA_SORT_ERR_DEVICE_ALLOC;
            }
        }
    }
    if (may_use_radix) {
        if (!add_arr(n_sz, rad_elem_sz) || !add_arr(n_sz, rad_elem_sz)) {
            return TENZZA_SORT_ERR_DEVICE_ALLOC;
        }
        if (need_u8_null_buf &&
            (!add_arr(n_sz, sizeof(uint8_t)) || !add_arr(n_sz, sizeof(uint8_t)))) {
            return TENZZA_SORT_ERR_DEVICE_ALLOC;
        }
    }

    const size_t need_host = AlignUp(keys_desc_bytes, 64u) + 512u;

    ScopedSortDevBufs spill_bufs;
    const uint32_t *eff_dev_compact = d_device_compact_rows_or_null;
    const uint32_t *eff_ext_out_map = d_external_out_map_or_null;

    tenzza::runtime::arena_pool::ExecSlotLease owned_sc;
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
                    return TENZZA_SORT_ERR_DEVICE_ALLOC;
                }
                if (HipFail(hipMemcpyAsync(d_spill, eff_dev_compact, n_sz * sizeof(uint32_t),
                                           hipMemcpyDeviceToDevice, prev_st))) {
                    (void)hipStreamSynchronize(prev_st);
                    reuse_sc_or_null->Release();
                    return TENZZA_SORT_ERR_KERNEL_LAUNCH;
                }
                if (eff_ext_out_map == eff_dev_compact) eff_ext_out_map = d_spill;
                eff_dev_compact = d_spill;
            }
            if (HipFail(hipStreamSynchronize(prev_st))) {
                reuse_sc_or_null->Release();
                return TENZZA_SORT_ERR_KERNEL_LAUNCH;
            }
            reuse_sc_or_null->Release();
        }
        owned_sc =
            tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need_dev), need_dev, device_id);
        if (!owned_sc || !owned_sc.Ensure(need_dev, need_host, device_id)) {
            return TENZZA_SORT_ERR_DEVICE_ALLOC;
        }
        scratch_base = owned_sc.d_base();
        scratch_cap = owned_sc.d_cap();
        h_meta = owned_sc.h_meta();
        h_meta_cap = owned_sc.h_meta_cap();
        stream = owned_sc.stream();
        if (!fence.Wait(stream)) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }

    StreamSyncGuard guard(stream);
    guard.dirty = true;

    BumpAlloc ba(scratch_base, scratch_cap);
    auto *d_keys_desc = ba.Alloc<SortKeyColDev>(TENZZA_SORT_MAX_KEYS);
    auto *d_max_len_per_key = ba.Alloc<uint32_t>(TENZZA_SORT_MAX_KEYS);
    auto *d_has_fsst_per_key = ba.Alloc<uint32_t>(TENZZA_SORT_MAX_KEYS);
    auto *d_german_ptrs =
        ba.Alloc<const tenzza::string::german::TenzzaGermanStr16 *>(TENZZA_SORT_MAX_KEYS);
    auto *d_aux_flags = ba.Alloc<uint32_t>(8u);
    auto *d_rows_a = ba.Alloc<uint32_t>(n_sz);
    auto *d_rows_b = ba.Alloc<uint32_t>(n_sz);
    uint32_t *d_filter_compact = use_filter_compact ? ba.Alloc<uint32_t>(n_sz) : nullptr;
    uint32_t *d_word_counts =
        use_filter_compact ? ba.Alloc<uint32_t>(num_filter_words) : nullptr;
    uint32_t *d_word_offs = use_filter_compact ? ba.Alloc<uint32_t>(num_filter_words) : nullptr;
    void *d_rad_in_raw = may_use_radix ? ba.AllocBytes(n_sz * rad_elem_sz) : nullptr;
    void *d_rad_out_raw = may_use_radix ? ba.AllocBytes(n_sz * rad_elem_sz) : nullptr;
    auto *d_rad_in = static_cast<uint64_t *>(d_rad_in_raw);
    auto *d_rad_out = static_cast<uint64_t *>(d_rad_out_raw);
    auto *d_rad32_in = static_cast<uint32_t *>(d_rad_in_raw);
    auto *d_rad32_out = static_cast<uint32_t *>(d_rad_out_raw);
    uint8_t *d_null_in = (may_use_radix && need_u8_null_buf) ? ba.Alloc<uint8_t>(n_sz) : nullptr;
    uint8_t *d_null_out = (may_use_radix && need_u8_null_buf) ? ba.Alloc<uint8_t>(n_sz) : nullptr;
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_keys_desc || !d_max_len_per_key || !d_has_fsst_per_key || !d_german_ptrs || !d_aux_flags ||
        !d_rows_a || !d_rows_b || !d_temp ||
        (use_filter_compact && (!d_filter_compact || !d_word_counts || !d_word_offs)) ||
        (may_use_radix && (!d_rad_in_raw || !d_rad_out_raw)) ||
        (may_use_radix && need_u8_null_buf && (!d_null_in || !d_null_out))) {
        return TENZZA_SORT_ERR_DEVICE_ALLOC;
    }

    const uint32_t *d_compact_to_row = eff_dev_compact;
    if (use_filter_compact) {
        const uint32_t word_grid = GridBlocksFor(num_filter_words);
        BitmaskWordCountsKernel<<<word_grid, kBlockThreads, 0, stream>>>(
            d_filter_mask_or_null, total_table_rows, num_filter_words, d_word_counts);
        if (HipFail(hipGetLastError())) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        size_t exec_scan = temp_alloc;
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(d_temp, exec_scan, d_word_counts, d_word_offs,
                                                num_filter_words, stream))) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }
        BitmaskExpandToRowIdsKernel<<<word_grid, kBlockThreads, 0, stream>>>(
            d_filter_mask_or_null, total_table_rows, num_filter_words, d_word_offs,
            d_filter_compact);
        if (HipFail(hipGetLastError())) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        d_compact_to_row = d_filter_compact;
    }
    if (d_compact_to_row != nullptr) {
        for (uint32_t k = 0u; k < plan->num_keys; ++k) {
            keys_host[k].compact_to_row = d_compact_to_row;
        }
    }

    const uint32_t grid = GridBlocksFor(sort_n);
    FillArangeU32Kernel<<<grid, kBlockThreads, 0, stream>>>(d_rows_a, sort_n);
    if (HipFail(hipGetLastError())) return TENZZA_SORT_ERR_KERNEL_LAUNCH;

    uint32_t *d_sorted_slots = d_rows_a;
    if (sort_n > 1ULL) {
        uint32_t h_max_len[TENZZA_SORT_MAX_KEYS]{};
        uint32_t h_has_fsst[TENZZA_SORT_MAX_KEYS]{};
        uint32_t h_need_tiebreak[TENZZA_SORT_MAX_KEYS]{};
        uint32_t h_suffix12_done[TENZZA_SORT_MAX_KEYS]{};
        const tenzza::string::german::TenzzaGermanStr16 *h_german_views[TENZZA_SORT_MAX_KEYS]{};
        bool any_long_varchar = false;
        bool any_german_view = false;
        if (num_raw_varchar > 0u) {
            if (HipFail(hipMemsetAsync(d_max_len_per_key, 0, TENZZA_SORT_MAX_KEYS * sizeof(uint32_t),
                                       stream)) ||
                HipFail(hipMemsetAsync(d_has_fsst_per_key, 0, TENZZA_SORT_MAX_KEYS * sizeof(uint32_t),
                                       stream))) {
                return TENZZA_SORT_ERR_KERNEL_LAUNCH;
            }
            for (uint32_t k = 0u; k < plan->num_keys; ++k) {
                if (tenzza::runtime::IsActiveThreadCancelled()) {
                    return TENZZA_ERR_CANCELLED;
                }
                if (keys_host[k].dtype == TENZZA_DTYPE_VARCHAR &&
                    keys_host[k].use_exact_lex_dict == 0u) {
                    uint64_t *d_r257 = ba.Alloc<uint64_t>(n_sz);
                    if (!d_r257) return TENZZA_SORT_ERR_DEVICE_ALLOC;
                    keys_host[k].radix257_keys = d_r257;
                    bool built_german = false;
                    if (try_german[k]) {
                        auto *d_gk = ba.Alloc<tenzza::string::german::TenzzaGermanStr16>(n_sz);
                        if (!d_gk) return TENZZA_SORT_ERR_DEVICE_ALLOC;
                        if (keys_host[k].is_flex_str != 0u) {
                            const hipError_t gerr =
                                tenzza::string::german::BuildGermanStringViewFromFlex(
                                    keys_host[k].flex_str, sort_n, d_gk, built_german, stream,
                                    keys_host[k].compact_to_row, d_aux_flags + 4u);
                            if (HipFail(gerr)) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
                            if (built_german) {
                                h_german_views[k] = d_gk;
                                any_german_view = true;
                                BuildRadix257FromGermanKernel<<<grid, kBlockThreads, 0, stream>>>(
                                    d_gk, keys_host[k].is_flex_str, sort_n, d_r257,
                                    d_max_len_per_key + k, d_cancel_flag);
                            }
                        } else {
                            h_german_views[k] = d_gk;
                            any_german_view = true;
                            built_german = true;
                            BuildGermanAndRadix257FlatKernel<<<grid, kBlockThreads, 0, stream>>>(
                                static_cast<const uint8_t *>(keys_host[k].data),
                                keys_host[k].offsets, keys_host[k].lengths,
                                keys_host[k].valid_bits, keys_host[k].has_nulls,
                                keys_host[k].compact_to_row, sort_n, d_gk, d_r257,
                                d_max_len_per_key + k, d_cancel_flag);
                        }
                    }
                    if (!built_german) {
                        if (keys_host[k].is_flex_str != 0u) {
                            BuildRadix257FlexKernel<<<grid, kBlockThreads, 0, stream>>>(
                                keys_host[k].flex_str, keys_host[k].compact_to_row, sort_n, d_r257,
                                d_max_len_per_key + k, d_has_fsst_per_key + k, d_cancel_flag);
                        } else if (keys_host[k].is_transient_dict != 0u) {
                            BuildRadix257TransientDictKernel<<<grid, kBlockThreads, 0, stream>>>(
                                keys_host[k], keys_host[k].compact_to_row, sort_n, d_r257,
                                d_max_len_per_key + k, d_cancel_flag);
                        } else {
                            BuildRadix257Kernel<<<grid, kBlockThreads, 0, stream>>>(
                                static_cast<const uint8_t *>(keys_host[k].data),
                                keys_host[k].offsets, keys_host[k].lengths,
                                keys_host[k].valid_bits, keys_host[k].has_nulls,
                                keys_host[k].compact_to_row, sort_n, d_r257, d_max_len_per_key + k,
                                d_cancel_flag);
                        }
                    }
                    if (HipFail(hipGetLastError())) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
                }
            }
            auto *h_ml = reinterpret_cast<uint32_t *>(h_meta + AlignUp(keys_desc_bytes, 64u));
            auto *h_fs = h_ml + TENZZA_SORT_MAX_KEYS;
            if (HipFail(hipMemcpyAsync(h_ml, d_max_len_per_key,
                                       TENZZA_SORT_MAX_KEYS * sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipMemcpyAsync(h_fs, d_has_fsst_per_key,
                                       TENZZA_SORT_MAX_KEYS * sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_SORT_ERR_KERNEL_LAUNCH;
            }
            if (tenzza::runtime::IsActiveThreadCancelled()) {
                return TENZZA_ERR_CANCELLED;
            }
            for (uint32_t k = 0u; k < plan->num_keys; ++k) {
                h_max_len[k] = h_ml[k];
                h_has_fsst[k] = h_fs[k];
                const bool did_suf = (h_max_len[k] > kRadix257Bytes && h_has_fsst[k] == 0u);
                h_suffix12_done[k] = did_suf ? 1u : 0u;
                h_need_tiebreak[k] =
                    (h_has_fsst[k] != 0u)
                        ? (h_max_len[k] > kRadix257Bytes ? 1u : 0u)
                        : (h_max_len[k] > tenzza::string::german::kGermanStrInlineMax ? 1u : 0u);
                if (h_need_tiebreak[k] != 0u) any_long_varchar = true;
            }
        }

        if (!has_i128) {
            bool any_multi_packed = false;
            for (const auto &step : radix_schedule) {
                if (step.kind == RadixPassKind::kPackedFixed && step.packed.num_cols > 1u) {
                    any_multi_packed = true;
                    break;
                }
            }
            if (any_multi_packed) {
                std::memcpy(h_meta, keys_host, plan->num_keys * sizeof(SortKeyColDev));
                if (HipFail(hipMemcpyAsync(d_keys_desc, h_meta,
                                           plan->num_keys * sizeof(SortKeyColDev),
                                           hipMemcpyHostToDevice, stream))) {
                    return TENZZA_SORT_ERR_KERNEL_LAUNCH;
                }
            }

            uint32_t *d_rows_bufs[2] = {d_rows_a, d_rows_b};
            int val_sel = 0;
            auto run_db_u32 = [&](uint32_t eb) -> bool {
                int key_sel = 0;
                size_t exec_t = temp_alloc;
                return !HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer(
                    d_temp, exec_t, d_rad32_in, d_rad32_out, d_rows_a, d_rows_b, key_sel, val_sel,
                    n_sz, false, 0u, eb, stream));
            };
            auto run_db_u64 = [&](uint32_t eb) -> bool {
                int key_sel = 0;
                size_t exec_t = temp_alloc;
                return !HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer(
                    d_temp, exec_t, d_rad_in, d_rad_out, d_rows_a, d_rows_b, key_sel, val_sel,
                    n_sz, false, 0u, eb, stream));
            };
            auto run_db_u8 = [&](uint32_t eb) -> bool {
                int key_sel = 0;
                size_t exec_t = temp_alloc;
                return !HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer(
                    d_temp, exec_t, d_null_in, d_null_out, d_rows_a, d_rows_b, key_sel, val_sel,
                    n_sz, false, 0u, eb, stream));
            };

            size_t step_idx = 0u;
            for (const auto &step : radix_schedule) {
                if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
                const uint32_t *d_slots_opt = (step_idx == 0u) ? nullptr : d_rows_bufs[val_sel];
                ++step_idx;
                if (step.kind == RadixPassKind::kPackedFixed) {
                    const uint32_t tb = step.packed.total_bits;
                    const bool ok =
                        (tb <= 8u)
                            ? RunPackedFixedPassTyped<uint8_t>(keys_host, d_keys_desc, step.packed, d_slots_opt, d_rows_a, d_rows_b, val_sel, sort_n, grid, d_rad_in_raw, d_rad_out_raw, d_temp, temp_alloc, d_cancel_flag, stream)
                            : ((tb <= 16u)
                                   ? RunPackedFixedPassTyped<uint16_t>(keys_host, d_keys_desc, step.packed, d_slots_opt, d_rows_a, d_rows_b, val_sel, sort_n, grid, d_rad_in_raw, d_rad_out_raw, d_temp, temp_alloc, d_cancel_flag, stream)
                                   : ((tb <= 32u)
                                          ? RunPackedFixedPassTyped<uint32_t>(keys_host, d_keys_desc, step.packed, d_slots_opt, d_rows_a, d_rows_b, val_sel, sort_n, grid, d_rad_in_raw, d_rad_out_raw, d_temp, temp_alloc, d_cancel_flag, stream)
                                          : RunPackedFixedPassTyped<uint64_t>(keys_host, d_keys_desc, step.packed, d_slots_opt, d_rows_a, d_rows_b, val_sel, sort_n, grid, d_rad_in_raw, d_rad_out_raw, d_temp, temp_alloc, d_cancel_flag, stream)));
                    if (!ok) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
                } else if (step.kind == RadixPassKind::kRawVarchar) {
                    const uint32_t k = step.key_idx;
                    const SortKeyColDev &col = keys_host[k];
                    if (h_max_len[k] > kRadix257Bytes && h_has_fsst[k] == 0u) {
                        const uint32_t m =
                            std::min<uint32_t>(h_max_len[k],
                                               tenzza::string::german::kGermanStrInlineMax) -
                            kRadix257Bytes;
                        const uint32_t sbits = ExactSuffixMBits(m);
                        if (sbits <= 32u) {
                            if (h_german_views[k] != nullptr) {
                                ExtractGermanSuffixMKeyKernel<uint32_t><<<grid, kBlockThreads, 0, stream>>>(
                                    h_german_views[k], col.descending, m, sbits,
                                    d_rows_bufs[val_sel], sort_n, d_rad32_in, d_cancel_flag);
                            } else {
                                ExtractVarcharSuffixMKeyKernel<uint32_t><<<grid, kBlockThreads, 0, stream>>>(
                                    col, m, sbits, d_rows_bufs[val_sel], sort_n, d_rad32_in,
                                    d_cancel_flag);
                            }
                            if (HipFail(hipGetLastError()) || !run_db_u32(sbits)) {
                                return TENZZA_SORT_ERR_KERNEL_LAUNCH;
                            }
                        } else {
                            if (h_german_views[k] != nullptr) {
                                ExtractGermanSuffixMKeyKernel<uint64_t><<<grid, kBlockThreads, 0, stream>>>(
                                    h_german_views[k], col.descending, m, sbits,
                                    d_rows_bufs[val_sel], sort_n, d_rad_in, d_cancel_flag);
                            } else {
                                ExtractVarcharSuffixMKeyKernel<uint64_t><<<grid, kBlockThreads, 0, stream>>>(
                                    col, m, sbits, d_rows_bufs[val_sel], sort_n, d_rad_in,
                                    d_cancel_flag);
                            }
                            if (HipFail(hipGetLastError()) || !run_db_u64(sbits)) {
                                return TENZZA_SORT_ERR_KERNEL_LAUNCH;
                            }
                        }
                    }
                    if (h_max_len[k] == 0u) {
                        if (col.has_nulls != 0u) {
                            ExtractNullRankKernel<<<grid, kBlockThreads, 0, stream>>>(
                                col, d_rows_bufs[val_sel], sort_n, d_null_in, d_cancel_flag);
                            if (HipFail(hipGetLastError()) || !run_db_u8(1u)) {
                                return TENZZA_SORT_ERR_KERNEL_LAUNCH;
                            }
                        }
                    } else {
                        const uint32_t pbits = ExactRadixKeyBits(col);
                        ExtractTightSingleKeyKernel<uint64_t><<<grid, kBlockThreads, 0, stream>>>(
                            col, 57u, d_rows_bufs[val_sel], sort_n, d_rad_in, d_cancel_flag);
                        if (HipFail(hipGetLastError()) || !run_db_u64(pbits)) {
                            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
                        }
                    }
                } else {
                    const SortKeyColDev &col = keys_host[step.key_idx];
                    ExtractRadixKeyFull64Kernel<<<grid, kBlockThreads, 0, stream>>>(
                        col, d_rows_bufs[val_sel], sort_n, d_rad_in, d_cancel_flag);
                    if (HipFail(hipGetLastError()) || !run_db_u64(64u)) {
                        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
                    }
                    if (col.has_nulls != 0u) {
                        if (tenzza::runtime::IsActiveThreadCancelled()) {
                            return TENZZA_ERR_CANCELLED;
                        }
                        ExtractNullRankKernel<<<grid, kBlockThreads, 0, stream>>>(
                            col, d_rows_bufs[val_sel], sort_n, d_null_in, d_cancel_flag);
                        if (HipFail(hipGetLastError()) || !run_db_u8(1u)) {
                            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
                        }
                    }
                }
            }
            if (tenzza::runtime::IsActiveThreadCancelled()) {
                return TENZZA_ERR_CANCELLED;
            }
            uint32_t *d_cur = d_rows_bufs[val_sel];
            uint32_t *d_nxt = d_rows_bufs[val_sel ^ 1];
            if (any_long_varchar) {
                if (any_german_view) {
                    if (HipFail(hipMemcpyAsync(
                            d_german_ptrs, h_german_views,
                            TENZZA_SORT_MAX_KEYS *
                                sizeof(const tenzza::string::german::TenzzaGermanStr16 *),
                            hipMemcpyHostToDevice, stream))) {
                        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
                    }
                    const GermanMultiKeyRowCompare gcmp{
                        d_keys_desc, d_german_ptrs, plan->num_keys, plan->stable_tiebreak};
                    const int32_t lrc = ResolveGermanLongVarcharFullSort(
                        d_cur, d_nxt, d_rad_in, d_rad_out, d_temp, temp_alloc, d_aux_flags, h_meta,
                        keys_host, d_keys_desc, d_german_ptrs, plan->num_keys, h_need_tiebreak,
                        sort_n, slice_begin, slice_begin + slice_count, gcmp, stream);
                    if (lrc != TENZZA_SORT_OK) return lrc;
                } else {
                    const MultiKeyRowCompare cmp{d_keys_desc, plan->num_keys, plan->stable_tiebreak};
                    const int32_t lrc = ResolveLongVarcharFullSort(
                        d_cur, d_nxt, d_rad_in, d_rad_out, d_temp, temp_alloc, d_aux_flags, h_meta,
                        h_meta_cap, keys_host, d_keys_desc, plan->num_keys, h_need_tiebreak,
                        sort_n, slice_begin, slice_begin + slice_count, cmp, stream,
                        h_suffix12_done);
                    if (lrc != TENZZA_SORT_OK) return lrc;
                }
            }
            d_sorted_slots = d_cur;
        } else {
            if (tenzza::runtime::IsActiveThreadCancelled()) {
                return TENZZA_ERR_CANCELLED;
            }
            std::memcpy(h_meta, keys_host, keys_desc_bytes);
            if (HipFail(hipMemcpyAsync(d_keys_desc, h_meta, keys_desc_bytes, hipMemcpyHostToDevice,
                                       stream))) {
                return TENZZA_SORT_ERR_KERNEL_LAUNCH;
            }
            FillArangeU32Kernel<<<grid, kBlockThreads, 0, stream>>>(d_rows_b, sort_n);
            if (HipFail(hipGetLastError())) return TENZZA_SORT_ERR_KERNEL_LAUNCH;

            size_t exec_merge = temp_alloc;
            if (any_german_view) {
                if (HipFail(hipMemcpyAsync(
                        d_german_ptrs, h_german_views,
                        TENZZA_SORT_MAX_KEYS *
                            sizeof(const tenzza::string::german::TenzzaGermanStr16 *),
                        hipMemcpyHostToDevice, stream))) {
                    return TENZZA_SORT_ERR_KERNEL_LAUNCH;
                }
                const GermanMultiKeyRowCompare gcmp{
                    d_keys_desc, d_german_ptrs, plan->num_keys, plan->stable_tiebreak};
                if (HipFail(tenzza::runtime::prim::MergeSortPairs(d_temp, exec_merge, d_rows_a,
                                                                  d_rows_b, n_sz, gcmp, stream))) {
                    return TENZZA_SORT_ERR_KERNEL_LAUNCH;
                }
            } else {
                const MultiKeyRowCompare cmp{d_keys_desc, plan->num_keys, plan->stable_tiebreak};
                if (HipFail(RunMultiKeyFallbackMergeSort(d_temp, exec_merge, d_rows_a, d_rows_b,
                                                         n_sz, cmp, stream))) {
                    return TENZZA_SORT_ERR_KERNEL_LAUNCH;
                }
            }
            d_sorted_slots = d_rows_a;
        }
    }

    const uint32_t *d_out_map = (d_compact_to_row != nullptr) ? d_compact_to_row : eff_ext_out_map;
    if (d_out_map != nullptr) {
        MapSlotsToRowsKernel<<<GridBlocksFor(slice_count), kBlockThreads, 0, stream>>>(
            d_sorted_slots + slice_begin, d_out_map, slice_count, d_out_row_ids);
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }
    } else {
        if (HipFail(hipMemcpyAsync(d_out_row_ids, d_sorted_slots + slice_begin,
                                   static_cast<size_t>(slice_count) * sizeof(uint32_t),
                                   hipMemcpyDeviceToDevice, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }
    }
    guard.dirty = false;
    if (tenzza::runtime::IsActiveThreadCancelled()) {
        return TENZZA_ERR_CANCELLED;
    }
    return TENZZA_SORT_OK;
}

int32_t ResolvePlainSortKeyCol(const TenzzaTableDesc *input_table, const TenzzaSortKeySpec &ks,
                               uint64_t n, int32_t device_id, bool allow_direct_fixed_comp,
                               std::vector<std::shared_ptr<void>> &pins, SortKeyColDev &kc_out,
                               uint32_t &num_raw_varchar_inout, bool &has_i128_inout,
                               bool &has_nullable_full64_inout,
                               SortKeyTightBound *tight_bound_out = nullptr) {
    if (tight_bound_out) *tight_bound_out = SortKeyTightBound{};
    if (ks.collation_is_non_binary != 0u) return TENZZA_SORT_ERR_NON_BINARY_COLLATION;
    if (ks.col_idx >= input_table->num_cols) return TENZZA_SORT_ERR_INVALID_ARG;

    const TenzzaColumnView &v = input_table->cols[ks.col_idx];
    if (!IsValidDType(v.dtype) || v.row_count != n) return TENZZA_SORT_ERR_INVALID_ARG;

    const bool is_dict = (ks.use_exact_lex_dict != 0u);
    SortKeyColDev kc{};
    kc.dtype = v.dtype;
    kc.descending = ((ks.order_flags & TENZZA_ORDER_DESC) != 0u) ? 1u : 0u;
    kc.nulls_last = ((ks.order_flags & TENZZA_ORDER_NULLS_LAST) != 0u) ? 1u : 0u;
    kc.use_exact_lex_dict = is_dict ? 1u : 0u;

    if (v.storage_kind == TENZZA_STORAGE_FLAT) {
        if (v.d_indexed_row_ids != nullptr) return TENZZA_SORT_ERR_UNSUPPORTED;
        if (is_dict) {
            if (v.dtype != TENZZA_DTYPE_VARCHAR && v.dtype != TENZZA_DTYPE_U32 && v.dtype != TENZZA_DTYPE_I32) {
                return TENZZA_SORT_ERR_INVALID_ARG;
            }
            if (n > 0ULL && !v.d_data) return TENZZA_SORT_ERR_INVALID_ARG;
        } else if (v.dtype == TENZZA_DTYPE_VARCHAR) {
            if (n > 0ULL && (!v.d_offs || (v.byte_count > 0ULL && !v.d_data))) {
                return TENZZA_SORT_ERR_INVALID_ARG;
            }
            ++num_raw_varchar_inout;
        } else {
            if (n > 0ULL && !v.d_data) return TENZZA_SORT_ERR_INVALID_ARG;
        }
        kc.data = v.d_data;
        kc.offsets = v.d_offs;
        kc.lengths = v.d_lens;
        kc.valid_bits = v.d_valid_bits;
        kc.byte_count = v.byte_count;
        kc.has_nulls = (v.d_valid_bits != nullptr) ? 1u : 0u;
    } else if (v.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
        if (is_dict || v.dtype == TENZZA_DTYPE_VARCHAR || v.dtype == TENZZA_DTYPE_I128 ||
            v.d_indexed_row_ids != nullptr) {
            return TENZZA_SORT_ERR_UNSUPPORTED;
        }
        if (n > 0ULL) {
            if (device_id != 0) return TENZZA_SORT_ERR_UNSUPPORTED;
            const uint64_t ref_rows = (v.store_table_rows != 0ULL) ? v.store_table_rows : n;
            TenzzaColKey ck{v.store_table_hash, ref_rows, v.store_col_idx, 0u};
            auto entry = tenzza::storage::internal::Store().Find(ck);
            if (!entry) return TENZZA_SORT_ERR_INVALID_ARG;

            std::shared_ptr<tenzza::storage::internal::GpuFixedCol> ff;
            if (entry->layout == TENZZA_COL_FIXED && entry->fixed) {
                ff = entry->fixed;
            } else if (entry->layout == TENZZA_COL_FIXED_COMP && entry->fixed_comp) {
                ff = tenzza::storage::internal::Store().GetLazyFlat(entry);
                if (!ff && allow_direct_fixed_comp &&
                    TryBuildFixedCompDirectView(entry->fixed_comp, v.dtype, n, device_id,
                                                kc.fixed_comp, kc.has_nulls)) {
                    kc.is_fixed_comp = 1u;
                    if (tight_bound_out) {
                        (void)ExtractFixedCompTightBound(entry, v.dtype, kc.has_nulls, n,
                                                         *tight_bound_out);
                    }
                    pins.push_back(std::move(entry));
                } else if (!ff) {
                    ff = tenzza::storage::internal::ResolveFixedColView(ck, entry, nullptr);
                    if (!ff && TryBuildFixedCompDirectView(entry->fixed_comp, v.dtype, n,
                                                           device_id, kc.fixed_comp, kc.has_nulls)) {
                        kc.is_fixed_comp = 1u;
                        if (tight_bound_out) {
                            (void)ExtractFixedCompTightBound(entry, v.dtype, kc.has_nulls, n,
                                                             *tight_bound_out);
                        }
                        pins.push_back(std::move(entry));
                    }
                }
            }
            if (kc.is_fixed_comp == 0u) {
                if (!ff || !ff->d_data || ff->rows < n) return TENZZA_SORT_ERR_INVALID_ARG;
                if (ff->width != 1u && ff->width != 2u && ff->width != 4u && ff->width != 8u) {
                    return TENZZA_SORT_ERR_UNSUPPORTED;
                }
                if ((v.dtype == TENZZA_DTYPE_F32 && ff->width != 4u) ||
                    (v.dtype == TENZZA_DTYPE_F64 && ff->width != 8u)) {
                    return TENZZA_SORT_ERR_UNSUPPORTED;
                }
                kc.data = ff->d_data;
                kc.valid_u8 = (ff->has_null && ff->d_valid != nullptr) ? ff->d_valid : nullptr;
                kc.has_nulls = (kc.valid_u8 != nullptr) ? 1u : 0u;
                kc.valid_is_u8 = (kc.valid_u8 != nullptr) ? 1u : 0u;
                kc.fixed_width = ff->width;
                if (tight_bound_out) {
                    (void)ExtractFixedCompTightBound(entry, v.dtype, kc.has_nulls, n,
                                                     *tight_bound_out);
                }
                pins.push_back(std::move(entry));
                pins.push_back(ff);
            }
        }
    } else if (v.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
               v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) {
        if (is_dict || v.dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_SORT_ERR_UNSUPPORTED;
        ++num_raw_varchar_inout;
        kc.is_flex_str = 1u;
        if (n > 0ULL) {
            if (device_id != 0) return TENZZA_SORT_ERR_UNSUPPORTED;
            const uint64_t ref_rows = (v.store_table_rows != 0ULL) ? v.store_table_rows : n;
            TenzzaColKey ck{v.store_table_hash, ref_rows, v.store_col_idx, 0u};
            auto entry = tenzza::storage::internal::Store().Find(ck);
            if (!entry) return TENZZA_SORT_ERR_INVALID_ARG;
            const auto flex = tenzza::storage::internal::MakeFlexStrColDev(entry.get(), &v);
            if (flex.kind != 1 && flex.kind != 2) return TENZZA_SORT_ERR_UNSUPPORTED;
            if (flex.kind == 1) {
                if (!entry->vnative ||
                    (v.d_indexed_row_ids == nullptr && entry->vnative->total_rows < n)) {
                    return TENZZA_SORT_ERR_INVALID_ARG;
                }
                kc.has_nulls =
                    (entry->vnative->has_null || entry->vnative->null_rows > 0ULL ||
                     v.indexed_allow_null_sentinel != 0u)
                        ? 1u
                        : 0u;
            } else {
                if (!entry->vdict ||
                    (v.d_indexed_row_ids == nullptr && entry->vdict->total_rows < n)) {
                    return TENZZA_SORT_ERR_INVALID_ARG;
                }
                kc.has_nulls =
                    (entry->vdict->null_rows > 0ULL || v.indexed_allow_null_sentinel != 0u) ? 1u : 0u;
            }
            pins.push_back(std::move(entry));
            kc.flex_str = flex;
        }
    } else if (v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        if (v.dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_SORT_ERR_UNSUPPORTED;
        if (n > 0ULL && !v.d_dict_codes) return TENZZA_SORT_ERR_INVALID_ARG;
        if (v.dict_cardinality > 0u && (!v.d_offs || (v.byte_count > 0ULL && !v.d_data))) {
            return TENZZA_SORT_ERR_INVALID_ARG;
        }
        kc.is_transient_dict = 1u;
        kc.tdict_cardinality = v.dict_cardinality;
        kc.tdict_codes = v.d_dict_codes;
        kc.tdict_valid_bits = v.d_dict_valid_bits;
        kc.tdict_row_ids = v.d_indexed_row_ids;
        kc.data = v.d_data;
        kc.offsets = v.d_offs;
        kc.lengths = v.d_lens;
        kc.valid_bits = v.d_valid_bits;
        kc.byte_count = v.byte_count;
        kc.has_nulls = 1u;
        if (v.dict_is_canonical != 0u && v.dict_is_sorted_lex != 0u) {
            kc.use_exact_lex_dict = 1u;
        } else {
            kc.use_exact_lex_dict = 0u;
            ++num_raw_varchar_inout;
        }
    } else {
        return TENZZA_SORT_ERR_UNSUPPORTED;
    }

    if (v.dtype == TENZZA_DTYPE_I128) has_i128_inout = true;
    if (kc.has_nulls != 0u && !FitsIn62Bits(kc.dtype, kc.use_exact_lex_dict) &&
        kc.dtype != TENZZA_DTYPE_I128) {
        has_nullable_full64_inout = true;
    }
    kc_out = kc;
    return TENZZA_SORT_OK;
}

int32_t PrepareInlineSortExprKey(const TenzzaExprProgramDesc *src_prog,
                                 const TenzzaTableDesc *input_table, uint32_t key_idx,
                                 int32_t device_id, std::vector<std::shared_ptr<void>> &pins,
                                 PreparedSortExprKey &out) {
    out = PreparedSortExprKey{};
    if (!src_prog) return TENZZA_SORT_ERR_INVALID_ARG;
    if (src_prog->collation_is_non_binary != 0u) return TENZZA_SORT_ERR_NON_BINARY_COLLATION;
    if (src_prog->num_instructions == 0u ||
        src_prog->num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS) {
        return TENZZA_SORT_ERR_INVALID_ARG;
    }
    if (src_prog->num_inputs > input_table->num_cols) return TENZZA_SORT_ERR_INVALID_ARG;

    uint32_t used_orig_cols[tenzza::expr::inlined::kInlineMaxInputs]{};
    TenzzaColumnView used_views[tenzza::expr::inlined::kInlineMaxInputs]{};
    uint32_t num_used = 0u;

    out.prog = *src_prog;
    const uint32_t max_col =
        (src_prog->num_inputs > 0u) ? static_cast<uint32_t>(src_prog->num_inputs)
                                    : input_table->num_cols;
    for (uint16_t pc = 0u; pc < out.prog.num_instructions; ++pc) {
        TenzzaExprInstr &ins = out.prog.instructions[pc];
        if (ins.opcode != TENZZA_EOP_COLUMN) continue;
        const uint32_t orig_c = ins.src0_reg;
        if (orig_c >= max_col || orig_c >= input_table->num_cols) {
            return TENZZA_SORT_ERR_INVALID_ARG;
        }
        uint32_t dense = num_used;
        for (uint32_t s = 0u; s < num_used; ++s) {
            if (used_orig_cols[s] == orig_c) {
                dense = s;
                break;
            }
        }
        if (dense == num_used) {
            if (num_used >= tenzza::expr::inlined::kInlineMaxInputs) return TENZZA_SORT_ERR_UNSUPPORTED;
            if (input_table->cols[orig_c].d_indexed_row_ids != nullptr) {
                return TENZZA_SORT_ERR_UNSUPPORTED;
            }
            used_orig_cols[num_used] = orig_c;
            used_views[num_used] = input_table->cols[orig_c];
            ++num_used;
        }
        ins.src0_reg = static_cast<uint8_t>(dense);
    }
    out.prog.num_inputs = static_cast<uint8_t>(num_used);

    if (!tenzza::expr::inlined::CanInlineEvalFixedProgram(
            &out.prog, (num_used > 0u) ? used_views : nullptr, num_used, input_table->row_count,
            out.meta)) {
        return TENZZA_SORT_ERR_UNSUPPORTED;
    }
    if (FixedWidthForSortDType(static_cast<int32_t>(out.prog.output_dtype)) == 0u) {
        return TENZZA_SORT_ERR_UNSUPPORTED;
    }
    for (uint32_t s = 0u; s < num_used; ++s) {
        const int32_t rrc = tenzza::expr::ResolveDeviceCol(
            used_views[s], input_table->row_count, device_id, pins, out.inputs[s]);
        if (rrc == TENZZA_EXPR_ERR_UNSUPPORTED) return TENZZA_SORT_ERR_UNSUPPORTED;
        if (rrc != TENZZA_EXPR_OK) return TENZZA_SORT_ERR_INVALID_ARG;
    }
    out.num_inputs = num_used;
    out.key_idx = key_idx;
    out.out_dtype = out.prog.output_dtype;
    return TENZZA_SORT_OK;
}

int32_t CompactFilterBitmaskToDeviceRows(const uint64_t *d_filter, uint64_t total_rows,
                                         uint32_t *d_out_surv_rows, int32_t device_id) {
    const size_t num_words = static_cast<size_t>((total_rows + 63ULL) >> 6u);
    if (num_words == 0u) return TENZZA_SORT_OK;
    size_t temp_scan = 0u;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, temp_scan,
                                            static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), num_words,
                                            nullptr))) {
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }
    const size_t temp_alloc = AlignUp(std::max<size_t>(temp_scan, kScratchAlign));
    size_t need_dev = temp_alloc;
    size_t wc_bytes = 0u;
    if (MulOverflow(num_words, sizeof(uint32_t), &wc_bytes) ||
        AddOverflow(need_dev, AlignUp(wc_bytes == 0u ? kScratchAlign : wc_bytes) * 2u, &need_dev)) {
        return TENZZA_SORT_ERR_DEVICE_ALLOC;
    }
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need_dev), need_dev, device_id);
    if (!sc || !sc.Ensure(need_dev, 64u, device_id)) return TENZZA_SORT_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    guard.dirty = true;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_word_counts = ba.Alloc<uint32_t>(num_words);
    auto *d_word_offs = ba.Alloc<uint32_t>(num_words);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_word_counts || !d_word_offs || !d_temp) return TENZZA_SORT_ERR_DEVICE_ALLOC;

    const uint32_t word_grid = GridBlocksFor(num_words);
    BitmaskWordCountsKernel<<<word_grid, kBlockThreads, 0, stream>>>(
        d_filter, total_rows, num_words, d_word_counts);
    if (HipFail(hipGetLastError())) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    size_t exec_scan = temp_alloc;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(d_temp, exec_scan, d_word_counts, d_word_offs,
                                            num_words, stream))) {
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }
    BitmaskExpandToRowIdsKernel<<<word_grid, kBlockThreads, 0, stream>>>(
        d_filter, total_rows, num_words, d_word_offs, d_out_surv_rows);
    if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    return TENZZA_SORT_OK;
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
        AlignUp(sizeof(TenzzaExprProgramDesc)) + AlignUp(sizeof(tenzza::expr::ExprProgramMeta)) +
        AlignUp(tenzza::expr::inlined::kInlineMaxInputs * sizeof(tenzza::expr::ExprDeviceCol));
    if (MulOverflow(num_expr, per_expr_dev, &prog_total) ||
        AddOverflow(need_dev, prog_total, &need_dev)) {
        return TENZZA_SORT_ERR_DEVICE_ALLOC;
    }
    const size_t host_bytes = AlignUp((num_expr + 1u) * sizeof(uint32_t), 64u) + 64u;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need_dev), need_dev, device_id);
    if (!sc || !sc.Ensure(need_dev, host_bytes, device_id)) return TENZZA_SORT_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    guard.dirty = true;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_flags = ba.Alloc<uint32_t>(num_expr + 1u);
    if (!d_flags) return TENZZA_SORT_ERR_DEVICE_ALLOC;
    if (HipFail(hipMemsetAsync(d_flags, 0, (num_expr + 1u) * sizeof(uint32_t), stream))) {
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }
    uint32_t *d_ovf_flag = d_flags + num_expr;
    const uint32_t eval_grid = GridBlocksFor(num_slots);

    const volatile uint32_t *d_cancel_flag = tenzza::runtime::GetActiveThreadCancelFlag();
    for (size_t e = 0u; e < num_expr; ++e) {
        if (tenzza::runtime::IsActiveThreadCancelled()) {
            return TENZZA_ERR_CANCELLED;
        }
        const PreparedSortExprKey &pk = expr_keys[e];
        auto *d_prog = ba.Alloc<TenzzaExprProgramDesc>(1u);
        auto *d_meta = ba.Alloc<tenzza::expr::ExprProgramMeta>(1u);
        tenzza::expr::ExprDeviceCol *d_in =
            (pk.num_inputs > 0u) ? ba.Alloc<tenzza::expr::ExprDeviceCol>(pk.num_inputs) : nullptr;
        if (!d_prog || !d_meta || (pk.num_inputs > 0u && !d_in)) {
            return TENZZA_SORT_ERR_DEVICE_ALLOC;
        }
        if (HipFail(hipMemcpyAsync(d_prog, &pk.prog, sizeof(TenzzaExprProgramDesc),
                                   hipMemcpyHostToDevice, stream)) ||
            HipFail(hipMemcpyAsync(d_meta, &pk.meta, sizeof(tenzza::expr::ExprProgramMeta),
                                   hipMemcpyHostToDevice, stream)) ||
            (pk.num_inputs > 0u &&
             HipFail(hipMemcpyAsync(d_in, pk.inputs,
                                    static_cast<size_t>(pk.num_inputs) *
                                        sizeof(tenzza::expr::ExprDeviceCol),
                                    hipMemcpyHostToDevice, stream)))) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }
        tenzza::expr::inlined::ExprInlineProgramRef ref{};
        ref.d_prog = d_prog;
        ref.d_meta = d_meta;
        ref.d_inputs = d_in;
        ref.num_inputs = pk.num_inputs;
        ref.active = 1u;
        ref.output_dtype = pk.out_dtype;

        EvalExprSortKeyFilteredKernel<<<eval_grid, kBlockThreads, 0, stream>>>(
            ref, d_row_ids_or_null, num_slots, d_expr_data[e], d_expr_valid[e], d_flags + e,
            d_ovf_flag, d_cancel_flag);
        if (HipFail(hipGetLastError())) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }

    auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(h_flags, d_flags, (num_expr + 1u) * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if (tenzza::runtime::IsActiveThreadCancelled()) {
        return TENZZA_ERR_CANCELLED;
    }
    for (size_t e = 0u; e < num_expr; ++e) h_any_null_out[e] = h_flags[e];
    h_overflow_out = h_flags[num_expr];
    return TENZZA_SORT_OK;
}

} // namespace
} // namespace tenzza::sort

// ---------------------------------------------------------------------------
// Exported Pure-C ABI Entry Points
// ---------------------------------------------------------------------------

extern "C" {

uint32_t tenzza_sort_abi_version(void) {
    return TENZZA_SORT_ABI_VERSION;
}

int32_t tenzza_sort_multi_key_filtered(const TenzzaTableDesc *input_table,
                                           const TenzzaSortPlanDesc *plan,
                                           const uint64_t *d_filter_bitmask_or_null,
                                           uint32_t *d_out_row_ids, uint64_t *h_out_count,
                                           int32_t device_id) {
    using namespace tenzza::sort;
    if (!input_table || !plan || !h_out_count) return TENZZA_SORT_ERR_INVALID_ARG;
    *h_out_count = 0ULL;

    if (plan->num_keys == 0u || plan->num_keys > TENZZA_SORT_MAX_KEYS || !plan->keys ||
        input_table->num_cols == 0u || !input_table->cols) {
        return TENZZA_SORT_ERR_INVALID_ARG;
    }

    const uint64_t n = input_table->row_count;
    if (n > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TENZZA_SORT_ERR_UNSUPPORTED;
    }

    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_SORT_OK) return drc;

    const bool topk_window_ok = plan->has_limit != 0u && FitsTopKWindow(n, plan->offset_m, plan->limit_k);

    std::vector<std::shared_ptr<void>> pins;
    SortKeyColDev keys_host[TENZZA_SORT_MAX_KEYS]{};
    SortKeyTightBound tight_bounds[TENZZA_SORT_MAX_KEYS]{};
    uint32_t num_raw_varchar = 0u;
    bool has_i128 = false;
    bool has_nullable_full64 = false;

    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        const int32_t krc = ResolvePlainSortKeyCol(
            input_table, plan->keys[k], n, device_id, topk_window_ok, pins, keys_host[k],
            num_raw_varchar, has_i128, has_nullable_full64, &tight_bounds[k]);
        if (krc != TENZZA_SORT_OK) return krc;
    }

    if (n == 0ULL || (plan->has_limit != 0u && (plan->offset_m >= n || plan->limit_k == 0ULL))) {
        *h_out_count = 0ULL;
        return TENZZA_SORT_OK;
    }

    if (d_filter_bitmask_or_null == nullptr && n == 1ULL) {
        if (!d_out_row_ids) return TENZZA_SORT_ERR_INVALID_ARG;
        const uint32_t zero_row = 0u;
        if (HipFail(hipMemcpy(d_out_row_ids, &zero_row, sizeof(uint32_t), hipMemcpyHostToDevice))) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }
        *h_out_count = 1ULL;
        return TENZZA_SORT_OK;
    }

    const bool eligible_topk = topk_window_ok && (keys_host[0].dtype != TENZZA_DTYPE_I128);
    uint64_t active_cnt = n;
    bool has_active_cnt = (d_filter_bitmask_or_null == nullptr);

    if (eligible_topk) {
        const std::vector<PreparedSortExprKey> no_exprs;
        tenzza::runtime::arena_pool::ExecSlotLease topk_sc;
        const TopKFastResult tk = TryTopKFastAndCascade(
            keys_host, plan->num_keys, no_exprs, nullptr, n, d_filter_bitmask_or_null,
            plan->offset_m, plan->limit_k, plan->stable_tiebreak, device_id, topk_sc,
            d_out_row_ids);
        if (tk.has_active_cnt) {
            active_cnt = tk.active_cnt;
            has_active_cnt = true;
        }
        if (tk.status == TopKFastStatus::kEmptyResult) {
            *h_out_count = 0ULL;
            return TENZZA_SORT_OK;
        }
        if (tk.status == TopKFastStatus::kFinalized) {
            *h_out_count = tk.out_count;
            return TENZZA_SORT_OK;
        }
        if (tk.status == TopKFastStatus::kCompacted) {
            const uint64_t slice_begin = plan->offset_m;
            const uint64_t slice_count =
                std::min<uint64_t>(plan->limit_k, active_cnt - plan->offset_m);
            if (slice_count == 0ULL) {
                if (topk_sc) (void)hipStreamSynchronize(topk_sc.stream());
                *h_out_count = 0ULL;
                return TENZZA_SORT_OK;
            }
            if (!d_out_row_ids) {
                if (topk_sc) (void)hipStreamSynchronize(topk_sc.stream());
                return TENZZA_SORT_ERR_INVALID_ARG;
            }
            const int32_t src = RunMultiKeySort(
                keys_host, plan, num_raw_varchar, has_i128, has_nullable_full64, tk.cand_cnt,
                tk.d_cand_rows, nullptr, n, slice_begin, slice_count, d_out_row_ids, device_id,
                nullptr, &topk_sc, tk.lease_used_prefix_bytes, tight_bounds);
            if (src != TENZZA_SORT_OK) return src;
            *h_out_count = slice_count;
            return TENZZA_SORT_OK;
        }
    }

    if (!has_active_cnt) {
        const int32_t crc =
            CountActiveRowsDevice(d_filter_bitmask_or_null, n, device_id, active_cnt);
        if (crc != TENZZA_SORT_OK) return crc;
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
        return TENZZA_SORT_OK;
    }
    if (!d_out_row_ids) return TENZZA_SORT_ERR_INVALID_ARG;

    const int32_t src = RunMultiKeySort(keys_host, plan, num_raw_varchar, has_i128,
                                        has_nullable_full64, active_cnt, nullptr,
                                        d_filter_bitmask_or_null, n, slice_begin, slice_count,
                                        d_out_row_ids, device_id, nullptr, nullptr, 0u,
                                        tight_bounds);
    if (src != TENZZA_SORT_OK) return src;
    *h_out_count = slice_count;
    return TENZZA_SORT_OK;
}

int32_t tenzza_sort_multi_key(const TenzzaTableDesc *input_table,
                                  const TenzzaSortPlanDesc *plan, uint32_t *d_out_row_ids,
                                  uint64_t *h_out_count, int32_t device_id) {
    return tenzza_sort_multi_key_filtered(input_table, plan, nullptr, d_out_row_ids,
                                              h_out_count, device_id);
}

int32_t tenzza_sort_multi_key_expr_filtered(
    const TenzzaTableDesc *input_table, const TenzzaSortPlanDesc *plan,
    const TenzzaExprProgramDesc *const *key_expr_progs_or_null,
    const uint64_t *d_filter_bitmask_or_null, uint32_t *d_out_row_ids, uint64_t *h_out_count,
    int32_t device_id) {
    using namespace tenzza::sort;
    if (!input_table || !plan || !h_out_count) return TENZZA_SORT_ERR_INVALID_ARG;
    *h_out_count = 0ULL;

    if (plan->num_keys == 0u || plan->num_keys > TENZZA_SORT_MAX_KEYS || !plan->keys) {
        return TENZZA_SORT_ERR_INVALID_ARG;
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
        return tenzza_sort_multi_key_filtered(input_table, plan, d_filter_bitmask_or_null,
                                                  d_out_row_ids, h_out_count, device_id);
    }

    if (input_table->num_cols > 0u && !input_table->cols) return TENZZA_SORT_ERR_INVALID_ARG;
    const uint64_t n = input_table->row_count;
    if (n > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TENZZA_SORT_ERR_UNSUPPORTED;
    }
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_SORT_OK) return drc;

    const bool topk_window_ok = plan->has_limit != 0u && FitsTopKWindow(n, plan->offset_m, plan->limit_k);

    std::vector<std::shared_ptr<void>> pins;
    SortKeyColDev keys_host[TENZZA_SORT_MAX_KEYS]{};
    SortKeyTightBound tight_bounds[TENZZA_SORT_MAX_KEYS]{};
    bool is_expr_key[TENZZA_SORT_MAX_KEYS]{};
    int32_t key_to_expr_idx[TENZZA_SORT_MAX_KEYS];
    for (uint32_t k = 0u; k < TENZZA_SORT_MAX_KEYS; ++k) key_to_expr_idx[k] = -1;
    std::vector<PreparedSortExprKey> expr_keys;
    expr_keys.reserve(plan->num_keys);

    uint32_t num_raw_varchar = 0u;
    bool has_i128 = false;
    bool has_nullable_full64 = false;

    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        const TenzzaSortKeySpec &ks = plan->keys[k];
        const TenzzaExprProgramDesc *prog = key_expr_progs_or_null[k];
        if (prog == nullptr) {
            if (input_table->num_cols == 0u) return TENZZA_SORT_ERR_INVALID_ARG;
            const int32_t krc = ResolvePlainSortKeyCol(
                input_table, ks, n, device_id, topk_window_ok, pins, keys_host[k],
                num_raw_varchar, has_i128, has_nullable_full64, &tight_bounds[k]);
            if (krc != TENZZA_SORT_OK) return krc;
        } else {
            if (ks.collation_is_non_binary != 0u) return TENZZA_SORT_ERR_NON_BINARY_COLLATION;
            if (ks.use_exact_lex_dict != 0u) return TENZZA_SORT_ERR_UNSUPPORTED;
            PreparedSortExprKey pk{};
            const int32_t prc =
                PrepareInlineSortExprKey(prog, input_table, k, device_id, pins, pk);
            if (prc != TENZZA_SORT_OK) return prc;
            is_expr_key[k] = true;
            key_to_expr_idx[k] = static_cast<int32_t>(expr_keys.size());
            SortKeyColDev kc{};
            kc.dtype = static_cast<int32_t>(pk.out_dtype);
            kc.descending = ((ks.order_flags & TENZZA_ORDER_DESC) != 0u) ? 1u : 0u;
            kc.nulls_last = ((ks.order_flags & TENZZA_ORDER_NULLS_LAST) != 0u) ? 1u : 0u;
            keys_host[k] = kc;
            expr_keys.push_back(pk);
        }
    }

    if (n == 0ULL) {
        *h_out_count = 0ULL;
        return TENZZA_SORT_OK;
    }

    const size_t num_expr = expr_keys.size();
    uint64_t active_cnt = n;
    bool has_active_cnt = (d_filter_bitmask_or_null == nullptr);

    // Fast Path: Single-pass GPU Top-K + Multi-Key Tie-Cascading directly over
    // (n, d_filter_bitmask_or_null) BEFORE allocating/evaluating expression keys across all rows!
    // Works for BOTH plain key0 + expr key1+ AND expr key0 (checking overflow inline!).
    if (topk_window_ok && keys_host[0].dtype != TENZZA_DTYPE_I128) {
        tenzza::runtime::arena_pool::ExecSlotLease topk_sc;
        const TopKFastResult tk = TryTopKFastAndCascade(
            keys_host, plan->num_keys, expr_keys, key_to_expr_idx, n, d_filter_bitmask_or_null,
            plan->offset_m, plan->limit_k, plan->stable_tiebreak, device_id, topk_sc);
        if (tk.status == TopKFastStatus::kExprOverflow) {
            return TENZZA_SORT_ERR_UNSUPPORTED;
        }
        if (tk.has_active_cnt) {
            active_cnt = tk.active_cnt;
            has_active_cnt = true;
        }
        if (tk.status == TopKFastStatus::kEmptyResult) {
            *h_out_count = 0ULL;
            return TENZZA_SORT_OK;
        }
        if (tk.status == TopKFastStatus::kCompacted) {
            const uint64_t slice_begin = plan->offset_m;
            const uint64_t slice_count =
                std::min<uint64_t>(plan->limit_k, active_cnt - plan->offset_m);
            if (slice_count == 0ULL) {
                if (topk_sc) (void)hipStreamSynchronize(topk_sc.stream());
                *h_out_count = 0ULL;
                return TENZZA_SORT_OK;
            }
            if (!d_out_row_ids) {
                if (topk_sc) (void)hipStreamSynchronize(topk_sc.stream());
                return TENZZA_SORT_ERR_INVALID_ARG;
            }

            // Materialize expression keys ONLY on the tiny Top-K surviving `tk.cand_cnt` rows!
            ScopedSortDevBufs cand_bufs;
            uint32_t *d_cand_rows = cand_bufs.Alloc<uint32_t>(static_cast<size_t>(tk.cand_cnt));
            if (!d_cand_rows) {
                if (topk_sc) (void)hipStreamSynchronize(topk_sc.stream());
                return TENZZA_SORT_ERR_DEVICE_ALLOC;
            }
            if (HipFail(hipMemcpyAsync(d_cand_rows, tk.d_cand_rows,
                                       static_cast<size_t>(tk.cand_cnt) * sizeof(uint32_t),
                                       hipMemcpyDeviceToDevice, topk_sc.stream())) ||
                HipFail(hipStreamSynchronize(topk_sc.stream()))) {
                return TENZZA_SORT_ERR_KERNEL_LAUNCH;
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
                    return TENZZA_SORT_ERR_DEVICE_ALLOC;
                }
                d_expr_data[e] = cand_bufs.AllocBytes(data_bytes);
                d_expr_valid[e] = cand_bufs.Alloc<uint8_t>(static_cast<size_t>(tk.cand_cnt));
                if (!d_expr_data[e] || !d_expr_valid[e]) return TENZZA_SORT_ERR_DEVICE_ALLOC;
            }

            std::vector<uint32_t> h_any_null;
            uint32_t h_overflow = 0u;
            const int32_t erc = EvaluateExprKeysOnRows(expr_keys, d_cand_rows, tk.cand_cnt,
                                                       d_expr_data, d_expr_valid, device_id,
                                                       h_any_null, h_overflow);
            if (erc != TENZZA_SORT_OK) return erc;
            if (h_overflow != 0u) return TENZZA_SORT_ERR_UNSUPPORTED;

            for (size_t e = 0u; e < num_expr; ++e) {
                const uint32_t k = expr_keys[e].key_idx;
                SortKeyColDev &kc = keys_host[k];
                kc.data = d_expr_data[e];
                kc.valid_u8 = (h_any_null[e] != 0u) ? d_expr_valid[e] : nullptr;
                kc.has_nulls = (h_any_null[e] != 0u) ? 1u : 0u;
                kc.valid_is_u8 = (h_any_null[e] != 0u) ? 1u : 0u;
                if (kc.has_nulls != 0u && !FitsIn62Bits(kc.dtype, 0u) &&
                    kc.dtype != TENZZA_DTYPE_I128) {
                    has_nullable_full64 = true;
                }
            }
            for (uint32_t k = 0u; k < plan->num_keys; ++k) {
                keys_host[k].compact_to_row = is_expr_key[k] ? nullptr : d_cand_rows;
            }
            const int32_t src = RunMultiKeySort(keys_host, plan, num_raw_varchar, has_i128,
                                                has_nullable_full64, tk.cand_cnt, nullptr, nullptr,
                                                n, slice_begin, slice_count, d_out_row_ids,
                                                device_id, d_cand_rows, nullptr, 0u, tight_bounds);
            if (src != TENZZA_SORT_OK) return src;
            *h_out_count = slice_count;
            return TENZZA_SORT_OK;
        }
    }

    // Standard full-table / fallback path.
    if (!has_active_cnt) {
        const int32_t crc =
            CountActiveRowsDevice(d_filter_bitmask_or_null, n, device_id, active_cnt);
        if (crc != TENZZA_SORT_OK) return crc;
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
        return TENZZA_SORT_OK;
    }
    if (slice_count > 0ULL && !d_out_row_ids) return TENZZA_SORT_ERR_INVALID_ARG;

    ScopedSortDevBufs temp_bufs;
    uint32_t *d_surv_row_ids = nullptr;
    if (d_filter_bitmask_or_null != nullptr) {
        d_surv_row_ids = temp_bufs.Alloc<uint32_t>(static_cast<size_t>(active_cnt));
        if (!d_surv_row_ids) return TENZZA_SORT_ERR_DEVICE_ALLOC;
        const int32_t xrc = CompactFilterBitmaskToDeviceRows(d_filter_bitmask_or_null, n,
                                                             d_surv_row_ids, device_id);
        if (xrc != TENZZA_SORT_OK) return xrc;
    }

    std::vector<void *> d_expr_data(num_expr, nullptr);
    std::vector<uint8_t *> d_expr_valid(num_expr, nullptr);
    for (size_t e = 0u; e < num_expr; ++e) {
        const size_t elem_w = FixedWidthForSortDType(static_cast<int32_t>(expr_keys[e].out_dtype));
        size_t data_bytes = 0u;
        if (elem_w == 0u || MulOverflow(static_cast<size_t>(active_cnt), elem_w, &data_bytes)) {
            return TENZZA_SORT_ERR_DEVICE_ALLOC;
        }
        d_expr_data[e] = temp_bufs.AllocBytes(data_bytes);
        d_expr_valid[e] = temp_bufs.Alloc<uint8_t>(static_cast<size_t>(active_cnt));
        if (!d_expr_data[e] || !d_expr_valid[e]) return TENZZA_SORT_ERR_DEVICE_ALLOC;
    }

    std::vector<uint32_t> h_any_null;
    uint32_t h_overflow = 0u;
    const int32_t erc = EvaluateExprKeysOnRows(expr_keys, d_surv_row_ids, active_cnt, d_expr_data,
                                               d_expr_valid, device_id, h_any_null, h_overflow);
    if (erc != TENZZA_SORT_OK) return erc;
    if (h_overflow != 0u) return TENZZA_SORT_ERR_UNSUPPORTED;
    if (slice_count == 0ULL) {
        *h_out_count = 0ULL;
        return TENZZA_SORT_OK;
    }

    for (size_t e = 0u; e < num_expr; ++e) {
        const uint32_t k = expr_keys[e].key_idx;
        SortKeyColDev &kc = keys_host[k];
        kc.data = d_expr_data[e];
        kc.valid_u8 = (h_any_null[e] != 0u) ? d_expr_valid[e] : nullptr;
        kc.has_nulls = (h_any_null[e] != 0u) ? 1u : 0u;
        kc.valid_is_u8 = (h_any_null[e] != 0u) ? 1u : 0u;
        if (kc.has_nulls != 0u && !FitsIn62Bits(kc.dtype, 0u) && kc.dtype != TENZZA_DTYPE_I128) {
            has_nullable_full64 = true;
        }
    }

    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        keys_host[k].compact_to_row = is_expr_key[k] ? nullptr : d_surv_row_ids;
    }
    const int32_t src = RunMultiKeySort(keys_host, plan, num_raw_varchar, has_i128,
                                        has_nullable_full64, active_cnt, nullptr, nullptr, n,
                                        slice_begin, slice_count, d_out_row_ids, device_id,
                                        d_surv_row_ids, nullptr, 0u, tight_bounds);
    if (src != TENZZA_SORT_OK) return src;
    *h_out_count = slice_count;
    return TENZZA_SORT_OK;
}

} // extern "C"
