// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch Extended GPU Grouped & Ungrouped Aggregation Engine:
//   - Public C ABI entrypoint: tqex_grouped_agg_v2_eval_ext_v1
//   - Extended ops 12..22: ARG_MIN, ARG_MAX, BOOL_AND, BOOL_OR, BIT_AND, BIT_OR, BIT_XOR,
//     SUM_DISTINCT, AVG_DISTINCT, QUANTILE_CONT, QUANTILE_DISC (and MEDIAN at q = 0.5)
//   - Mixed standard ops 0..11 + extended ops 12..22 in the same query
//   - Full global + per-aggregate FILTER bitmask parity (DuckDB 1.3.0 semantics)
// Portable across NVIDIA CUDA (CUB) and AMD ROCm HIP (rocPRIM), wave32/wave64 safe.

#include "kernels/grouped_agg/grouped_agg_internal.hpp"

namespace tqex_gagg {

// Cross-TU helpers provided by grouped_agg_fast_smem.hip:
int32_t ResolveExtColumnView(
    const TqexTcrColumnView &cv, uint64_t table_rows, int32_t device_id, GaggResolvedContext &ctx,
    std::vector<GaggFlexVarcharRef> &h_flex,
    std::vector<const tqex_gpu_store_internal::GpuVarcharNativeCompCol *> &h_vnative_ptrs,
    std::vector<uint8_t> &h_need_ephemeral_hash, bool need_ephemeral_hash, int32_t &flex_idx_out,
    GaggDeviceCol &col_out);

int32_t EvalExtExprToTempView(const TqexExprProgramDesc *prog, const TqexTcrTableDesc *table,
                              int32_t device_id, GaggResolvedContext &ctx,
                              ScratchBudgetTracker &tracker, TqexTcrColumnView &view_out);

namespace {

inline bool IsExtendedAggOp(int32_t op) {
    return op >= TQEX_GAGG_OP_ARG_MIN && op <= TQEX_GAGG_OP_QUANTILE_DISC;
}

inline bool IsValidExtAggOp(int32_t op) {
    return op >= TQEX_GAGG_OP_COUNT_STAR && op <= TQEX_GAGG_OP_QUANTILE_DISC;
}

inline bool IsBitwiseIntDType(int32_t dt) {
    return IsIntegerDType(dt) || dt == TQEX_TCR_I128;
}

inline bool IsNumericFixedDType(int32_t dt) {
    return IsIntegerDType(dt) || IsFloatDType(dt) || dt == TQEX_TCR_I128 || dt == TQEX_TCR_BOOL;
}

inline bool SyncExtStream(hipStream_t stream) {
    return !HipFail(hipStreamSynchronize(stream));
}

// ---------------------------------------------------------------------------
// Portable Device Bitwise Atomics & Numeric Helpers
// ---------------------------------------------------------------------------

__device__ inline uint64_t AtomicAndU64(uint64_t *addr, uint64_t val) {
    return static_cast<uint64_t>(atomicAnd(reinterpret_cast<unsigned long long *>(addr),
                                           static_cast<unsigned long long>(val)));
}

__device__ inline uint64_t AtomicXorU64(uint64_t *addr, uint64_t val) {
    return static_cast<uint64_t>(atomicXor(reinterpret_cast<unsigned long long *>(addr),
                                           static_cast<unsigned long long>(val)));
}

__device__ inline uint64_t LoadIntRawBits64(const GaggDeviceCol &col, uint64_t row) {
    if (col.fixed_width != 0u) {
        const int64_t v = ReadNarrowedSignedI64(col.data, col.fixed_width, row);
        switch (col.dtype) {
        case TQEX_TCR_I8:
        case TQEX_TCR_U8:  return static_cast<uint64_t>(static_cast<uint8_t>(v));
        case TQEX_TCR_I16:
        case TQEX_TCR_U16: return static_cast<uint64_t>(static_cast<uint16_t>(v));
        case TQEX_TCR_I32:
        case TQEX_TCR_U32: return static_cast<uint64_t>(static_cast<uint32_t>(v));
        case TQEX_TCR_I64:
        case TQEX_TCR_U64: return static_cast<uint64_t>(v);
        default:           return 0ULL;
        }
    }
    switch (col.dtype) {
    case TQEX_TCR_I8:  return static_cast<uint64_t>(static_cast<uint8_t>(static_cast<const int8_t *>(col.data)[row]));
    case TQEX_TCR_I16: return static_cast<uint64_t>(static_cast<uint16_t>(static_cast<const int16_t *>(col.data)[row]));
    case TQEX_TCR_I32: return static_cast<uint64_t>(static_cast<uint32_t>(static_cast<const int32_t *>(col.data)[row]));
    case TQEX_TCR_I64: return static_cast<uint64_t>(static_cast<const int64_t *>(col.data)[row]);
    case TQEX_TCR_U8:  return static_cast<uint64_t>(static_cast<const uint8_t *>(col.data)[row]);
    case TQEX_TCR_U16: return static_cast<uint64_t>(static_cast<const uint16_t *>(col.data)[row]);
    case TQEX_TCR_U32: return static_cast<uint64_t>(static_cast<const uint32_t *>(col.data)[row]);
    case TQEX_TCR_U64: return static_cast<const uint64_t *>(col.data)[row];
    default:           return 0ULL;
    }
}

__device__ inline bool LoadAsBoolNonZero(const GaggDeviceCol &col, uint64_t row) {
    if (col.dtype == TQEX_TCR_I128) {
        const auto v = LoadNumericAsI128Fixed(col, row);
        return (v.lo != 0ULL) || (v.hi != 0LL);
    }
    return LoadIntKeyAsI64(col, row) != 0LL;
}

__device__ inline void WriteRawBitsIntDst(void *dst, int32_t dtype, uint64_t idx, uint64_t bits) {
    switch (dtype) {
    case TQEX_TCR_I8:   static_cast<int8_t *>(dst)[idx] = static_cast<int8_t>(static_cast<uint8_t>(bits)); break;
    case TQEX_TCR_I16:  static_cast<int16_t *>(dst)[idx] = static_cast<int16_t>(static_cast<uint16_t>(bits)); break;
    case TQEX_TCR_I32:  static_cast<int32_t *>(dst)[idx] = static_cast<int32_t>(static_cast<uint32_t>(bits)); break;
    case TQEX_TCR_I64:  static_cast<int64_t *>(dst)[idx] = static_cast<int64_t>(bits); break;
    case TQEX_TCR_U8:   static_cast<uint8_t *>(dst)[idx] = static_cast<uint8_t>(bits); break;
    case TQEX_TCR_U16:  static_cast<uint16_t *>(dst)[idx] = static_cast<uint16_t>(bits); break;
    case TQEX_TCR_U32:  static_cast<uint32_t *>(dst)[idx] = static_cast<uint32_t>(bits); break;
    case TQEX_TCR_U64:  static_cast<uint64_t *>(dst)[idx] = bits; break;
    case TQEX_TCR_BOOL: static_cast<uint8_t *>(dst)[idx] = (bits != 0ULL) ? 1u : 0u; break;
    default: break;
    }
}

__device__ inline void ZeroSingleDstSlot(void *dst, int32_t dtype, uint64_t idx) {
    switch (dtype) {
    case TQEX_TCR_I8:   static_cast<int8_t *>(dst)[idx] = 0; break;
    case TQEX_TCR_I16:  static_cast<int16_t *>(dst)[idx] = 0; break;
    case TQEX_TCR_I32:  static_cast<int32_t *>(dst)[idx] = 0; break;
    case TQEX_TCR_I64:  static_cast<int64_t *>(dst)[idx] = 0LL; break;
    case TQEX_TCR_U8:
    case TQEX_TCR_BOOL: static_cast<uint8_t *>(dst)[idx] = 0u; break;
    case TQEX_TCR_U16:  static_cast<uint16_t *>(dst)[idx] = 0u; break;
    case TQEX_TCR_U32:  static_cast<uint32_t *>(dst)[idx] = 0u; break;
    case TQEX_TCR_U64:  static_cast<uint64_t *>(dst)[idx] = 0ULL; break;
    case TQEX_TCR_F32:  static_cast<float *>(dst)[idx] = 0.0f; break;
    case TQEX_TCR_F64:  static_cast<double *>(dst)[idx] = 0.0; break;
    case TQEX_TCR_I128: static_cast<TqexTcrI128 *>(dst)[idx] = TqexTcrI128{0ULL, 0LL}; break;
    default: break;
    }
}

__device__ inline tqex_semantics::SignedI128 DecodeOrderKey64AsI128(int32_t src_dtype,
                                                                    uint64_t key) {
    switch (src_dtype) {
    case TQEX_TCR_I8:
        return tqex_semantics::MakeI128FromI64(
            static_cast<int64_t>(static_cast<int8_t>(static_cast<uint8_t>(key) ^ 0x80u)));
    case TQEX_TCR_I16:
        return tqex_semantics::MakeI128FromI64(
            static_cast<int64_t>(static_cast<int16_t>(static_cast<uint16_t>(key) ^ 0x8000u)));
    case TQEX_TCR_I32:
        return tqex_semantics::MakeI128FromI64(
            static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(key) ^ 0x80000000u)));
    case TQEX_TCR_I64:
        return tqex_semantics::MakeI128FromI64(static_cast<int64_t>(key ^ 0x8000000000000000ULL));
    case TQEX_TCR_U8:   return tqex_semantics::SignedI128{static_cast<uint64_t>(static_cast<uint8_t>(key)), 0LL};
    case TQEX_TCR_U16:  return tqex_semantics::SignedI128{static_cast<uint64_t>(static_cast<uint16_t>(key)), 0LL};
    case TQEX_TCR_U32:  return tqex_semantics::SignedI128{static_cast<uint64_t>(static_cast<uint32_t>(key)), 0LL};
    case TQEX_TCR_U64:  return tqex_semantics::SignedI128{key, 0LL};
    case TQEX_TCR_BOOL: return tqex_semantics::SignedI128{(key != 0ULL) ? 1ULL : 0ULL, 0LL};
    default:            return tqex_semantics::SignedI128{0ULL, 0LL};
    }
}

__device__ inline double DecodeOrderKey64AsDouble(int32_t src_dtype, uint64_t key) {
    switch (src_dtype) {
    case TQEX_TCR_I8:
        return static_cast<double>(static_cast<int8_t>(static_cast<uint8_t>(key) ^ 0x80u));
    case TQEX_TCR_I16:
        return static_cast<double>(static_cast<int16_t>(static_cast<uint16_t>(key) ^ 0x8000u));
    case TQEX_TCR_I32:
        return static_cast<double>(static_cast<int32_t>(static_cast<uint32_t>(key) ^ 0x80000000u));
    case TQEX_TCR_I64:
        return static_cast<double>(static_cast<int64_t>(key ^ 0x8000000000000000ULL));
    case TQEX_TCR_U8:   return static_cast<double>(static_cast<uint8_t>(key));
    case TQEX_TCR_U16:  return static_cast<double>(static_cast<uint16_t>(key));
    case TQEX_TCR_U32:  return static_cast<double>(static_cast<uint32_t>(key));
    case TQEX_TCR_U64:  return static_cast<double>(key);
    case TQEX_TCR_BOOL: return (key != 0ULL) ? 1.0 : 0.0;
    case TQEX_TCR_F32:
        return static_cast<double>(
            tqex_tcr_prim::CanonicalOrderKeyToFloat(static_cast<uint32_t>(key)));
    case TQEX_TCR_F64:
        return tqex_tcr_prim::CanonicalOrderKeyToDouble(key);
    default:
        return 0.0;
    }
}

__device__ inline double SignedI192ToDouble(uint64_t lo, uint64_t hi_u, uint64_t ext_u) {
    constexpr double kTwo64 = 18446744073709551616.0;
    constexpr double kTwo128 = 340282366920938463463374607431768211456.0;
    const int64_t ext_s = static_cast<int64_t>(ext_u);
    if (ext_s < 0) {
        const uint64_t inv_lo = ~lo + 1ULL;
        const uint64_t c0 = (inv_lo == 0ULL) ? 1ULL : 0ULL;
        const uint64_t inv_hi = ~hi_u + c0;
        const uint64_t c1 = (c0 != 0ULL && inv_hi == 0ULL) ? 1ULL : 0ULL;
        const uint64_t inv_ext = ~ext_u + c1;
        return -(static_cast<double>(inv_ext) * kTwo128 +
                 static_cast<double>(inv_hi) * kTwo64 + static_cast<double>(inv_lo));
    }
    return static_cast<double>(ext_u) * kTwo128 +
           static_cast<double>(hi_u) * kTwo64 + static_cast<double>(lo);
}

__device__ inline tqex_semantics::SignedI128 DoubleTruncToSignedI128(double x) {
    constexpr double kTwo64 = 18446744073709551616.0;
    const bool neg = (x < 0.0);
    const double ax = neg ? -x : x;
    const double hi_d = floor(ax / kTwo64);
    const uint64_t hi_u = static_cast<uint64_t>(hi_d);
    const double rem = ax - static_cast<double>(hi_u) * kTwo64;
    const uint64_t lo_u = (rem >= 0.0) ? static_cast<uint64_t>(rem) : 0ULL;
    tqex_semantics::SignedI128 mag{lo_u, static_cast<int64_t>(hi_u)};
    if (neg) {
        tqex_semantics::SignedI128 out{};
        (void)tqex_semantics::CheckedNegI128(mag, out);
        return out;
    }
    return mag;
}

__device__ inline tqex_semantics::SignedI128 InterpolateI128Trunc(tqex_semantics::SignedI128 s_lo,
                                                                  tqex_semantics::SignedI128 s_hi,
                                                                  double frac) {
    if (frac <= 0.0 || (s_lo.lo == s_hi.lo && s_lo.hi == s_hi.hi)) return s_lo;
    if (frac >= 1.0) return s_hi;
    // Exact 128-bit delta = s_hi - s_lo computed safely via double for fractional step, then
    // added back to s_lo in 128-bit integer arithmetic with truncation toward zero.
    const double diff_d = SignedI128ToDouble(s_hi) - SignedI128ToDouble(s_lo);
    const double step_d = frac * diff_d;
    const double step_int_d = trunc(step_d);
    const double step_rem = step_d - step_int_d;
    const auto step_i = DoubleTruncToSignedI128(step_int_d);
    tqex_semantics::SignedI128 sum{};
    (void)tqex_semantics::CheckedAddI128(s_lo, step_i, sum);
    const bool sum_neg = (sum.hi < 0LL);
    const bool sum_pos = (sum.hi > 0LL) || (sum.hi == 0LL && sum.lo > 0ULL);
    if (sum_neg && step_rem > 0.0) {
        tqex_semantics::SignedI128 adj{};
        (void)tqex_semantics::CheckedAddI128(sum, tqex_semantics::SignedI128{1ULL, 0LL}, adj);
        return adj;
    }
    if (sum_pos && step_rem < 0.0) {
        tqex_semantics::SignedI128 adj{};
        (void)tqex_semantics::CheckedAddI128(sum, tqex_semantics::MakeI128FromI64(-1LL), adj);
        return adj;
    }
    return sum;
}

// ---------------------------------------------------------------------------
// Group-ID Hash Table Kernels for Extended Grouped Aggregation
// ---------------------------------------------------------------------------

template <bool kPair32>
__global__ void ExtInsertInline64Kernel(GaggKeySet keys, const uint64_t *global_filter,
                                        uint64_t num_rows, uint64_t *d_inline_keys,
                                        uint32_t *d_inline_rep, uint64_t cap, uint64_t max_probe,
                                        uint32_t *d_row_slots, uint32_t *d_need_grow) {
    const uint64_t cap_mask = cap - 1ULL;
    const uint32_t sentinel_slot = static_cast<uint32_t>(cap);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_rows;
         r += stride) {
        if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) return;
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            d_row_slots[r] = kEmptyRowId;
            continue;
        }
        const uint64_t key = LoadInlineFixed64Key(keys, r, kPair32);
        uint32_t matched = kEmptyRowId;
        if (key == kEmptyInlineKey) {
            if (*reinterpret_cast<const volatile uint32_t *>(&d_inline_rep[sentinel_slot]) ==
                kEmptyRowId) {
                (void)atomicCAS(&d_inline_rep[sentinel_slot], kEmptyRowId,
                                static_cast<uint32_t>(r));
            }
            matched = sentinel_slot;
        } else {
            const uint64_t h64 = SplitMix64(key);
            uint64_t sl = h64 & cap_mask;
            for (uint64_t step = 0ULL; step < max_probe; ++step) {
                const uint64_t cur = AtomicLoadU64(&d_inline_keys[sl]);
                if (cur == key) {
                    matched = static_cast<uint32_t>(sl);
                    break;
                }
                if (cur == kEmptyInlineKey) {
                    const uint64_t prev =
                        AtomicCasU64(&d_inline_keys[sl], kEmptyInlineKey, key);
                    if (prev == kEmptyInlineKey) {
                        d_inline_rep[sl] = static_cast<uint32_t>(r);
                        matched = static_cast<uint32_t>(sl);
                        break;
                    }
                    if (prev == key) {
                        matched = static_cast<uint32_t>(sl);
                        break;
                    }
                }
                sl = (sl + 1ULL) & cap_mask;
            }
            if (matched == kEmptyRowId) {
                atomicOr(d_need_grow, 1u);
                return;
            }
        }
        d_row_slots[r] = matched;
    }
}

__global__ void ExtCountInline64Kernel(const uint64_t *d_inline_keys, const uint32_t *d_inline_rep,
                                       uint64_t cap, uint32_t *d_num_groups) {
    __shared__ uint32_t s_cnt[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t acc = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; sl < cap;
         sl += stride) {
        if (d_inline_keys[sl] != kEmptyInlineKey) ++acc;
    }
    if (blockIdx.x == 0u && tid == 0u && d_inline_rep[cap] != kEmptyRowId) ++acc;
    s_cnt[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0u) atomicAdd(d_num_groups, s_cnt[0]);
}

__global__ void ExtCompactInline64Kernel(const uint64_t *d_inline_keys,
                                         const uint32_t *d_inline_rep, uint64_t cap,
                                         uint32_t *d_slot_gid, uint32_t *d_rep_rows,
                                         uint32_t *d_cursor) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; sl < cap;
         sl += stride) {
        if (d_inline_keys[sl] != kEmptyInlineKey) {
            const uint32_t g = atomicAdd(d_cursor, 1u);
            d_slot_gid[sl] = g;
            d_rep_rows[g] = d_inline_rep[sl];
        }
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        const uint32_t srep = d_inline_rep[cap];
        if (srep != kEmptyRowId) {
            const uint32_t g = atomicAdd(d_cursor, 1u);
            d_slot_gid[cap] = g;
            d_rep_rows[g] = srep;
        }
    }
}

__global__ void ExtInsertGenericKernel(GaggKeySet keys, const uint64_t *global_filter,
                                       uint64_t num_rows, uint64_t *d_entries, uint64_t cap_mask,
                                       uint64_t max_probe, uint32_t *d_row_slots,
                                       uint32_t *d_need_grow) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_rows;
         r += stride) {
        if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) return;
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            d_row_slots[r] = kEmptyRowId;
            continue;
        }
        const uint64_t h64 = HashKeyTuple(keys, r);
        const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
        const uint64_t desired = (static_cast<uint64_t>(tag) << 32u) | r;
        uint32_t matched = kEmptyRowId;
        for (uint64_t step = 0ULL; step < max_probe; ++step) {
            const uint64_t sl = (h64 + step) & cap_mask;
            uint64_t cur = AtomicLoadU64(&d_entries[sl]);
            if (cur == kEmptyEntryU64) {
                const uint64_t prev = AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired);
                if (prev == kEmptyEntryU64) {
                    matched = static_cast<uint32_t>(sl);
                    break;
                }
                cur = prev;
            }
            const uint32_t ctag = static_cast<uint32_t>(cur >> 32u);
            const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
            if (ctag == tag && KeyTuplesEqual(keys, crow, r)) {
                matched = static_cast<uint32_t>(sl);
                break;
            }
        }
        if (matched == kEmptyRowId) {
            atomicOr(d_need_grow, 1u);
            return;
        }
        d_row_slots[r] = matched;
    }
}

__global__ void ExtCountGenericKernel(const uint64_t *d_entries, uint64_t cap,
                                      uint32_t *d_num_groups) {
    __shared__ uint32_t s_cnt[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t acc = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; sl < cap;
         sl += stride) {
        if (d_entries[sl] != kEmptyEntryU64) ++acc;
    }
    s_cnt[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0u) atomicAdd(d_num_groups, s_cnt[0]);
}

__global__ void ExtCompactGenericKernel(const uint64_t *d_entries, uint64_t cap,
                                        uint32_t *d_slot_gid, uint32_t *d_rep_rows,
                                        uint32_t *d_cursor) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; sl < cap;
         sl += stride) {
        const uint64_t ent = d_entries[sl];
        if (ent != kEmptyEntryU64) {
            const uint32_t g = atomicAdd(d_cursor, 1u);
            d_slot_gid[sl] = g;
            d_rep_rows[g] = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
        }
    }
}

__global__ void ExtMapSlotsToGidsKernel(const uint32_t *d_row_slots, const uint32_t *d_slot_gid,
                                        uint64_t num_rows, uint32_t *d_row_gids) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_rows;
         r += stride) {
        const uint32_t sl = d_row_slots[r];
        d_row_gids[r] = (sl == kEmptyRowId) ? kInvalidGroupId : d_slot_gid[sl];
    }
}

// ---------------------------------------------------------------------------
// Standard Aggregate Evaluation Kernels (0..11, when mixed with 12..22)
// ---------------------------------------------------------------------------

__global__ void ExtAccumStdAggKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                     const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                     AggSoaPtrs dst) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_rows;
         r += stride) {
        uint32_t gid = 0u;
        if (d_row_gids_or_null != nullptr) {
            gid = d_row_gids_or_null[r];
            if (gid == kInvalidGroupId) continue;
        } else if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            continue;
        }
        AtomicAccumulateSingleAggToSoa(ad, dst, gid, static_cast<uint32_t>(r));
    }
}

__global__ void ExtVarPass2Kernel(GaggAggDesc ad, const uint64_t *global_filter,
                                  const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                  AggSoaPtrs dst) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_rows;
         r += stride) {
        uint32_t gid = 0u;
        if (d_row_gids_or_null != nullptr) {
            gid = d_row_gids_or_null[r];
            if (gid == kInvalidGroupId) continue;
        } else if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            continue;
        }
        if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, r)) continue;
        double xv = 0.0;
        if (ad.val_transform != TQEX_GAGG_VAL_IDENTITY) {
            uint32_t seg_hint = 0xFFFFFFFFu;
            const int64_t vlen = LoadVarcharTransformedLenDevWithHint(ad.val_col, r, seg_hint);
            if (vlen < 0LL) continue;
            xv = static_cast<double>(vlen);
        } else {
            if (!ColRowValid(ad.val_col, r)) continue;
            xv = LoadNumericAsDouble(ad.val_col, r);
        }
        const uint64_t cnt = dst.u64_b[gid];
        if (cnt < 2ULL) continue;
        const double mean = dst.f64_a[gid] / static_cast<double>(cnt);
        const double d = xv - mean;
        AtomicAddF64(&dst.f64_b[gid], d * d);
        AtomicAddF64(&dst.f64_c[gid], d);
    }
}

__global__ void ExtFinalizeStdAggKernel(GaggAggDesc ad, AggSoaPtrs p, uint64_t out_groups,
                                        void *dst_data, int32_t dst_dtype, uint64_t *dst_valid,
                                        uint32_t *d_any_null, uint32_t *d_overflow) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t i = block_row + tid;
        uint8_t vf = 0u;
        if (i < out_groups) {
            vf = FinalizeSingleAggToDst(ad, p, static_cast<uint32_t>(i), i, 0u, dst_data,
                                        dst_dtype, d_overflow);
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, d_any_null);
    }
}

__global__ void ExtWriteCountDistinctKernel(const uint64_t *d_counts, uint64_t out_groups,
                                            void *dst_data, int32_t dst_dtype,
                                            uint64_t *dst_valid) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t i = block_row + tid;
        uint8_t vf = 0u;
        if (i < out_groups) {
            WriteU64AsIntDst(dst_data, dst_dtype, i, d_counts[i]);
            vf = 1u;
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, nullptr);
    }
}

__global__ void ExtWriteAllNullKernel(uint64_t out_groups, void *dst_data, int32_t dst_dtype,
                                      uint64_t *dst_valid, uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t i = block_row + tid;
        if (i < out_groups) ZeroSingleDstSlot(dst_data, dst_dtype, i);
        PackBlockValidBits(s_valid, 0u, block_row, out_groups, dst_valid, d_any_null);
    }
}

// ---------------------------------------------------------------------------
// Extended Ops 12 & 13: ARG_MIN / ARG_MAX (DuckDB 1.3.0: skip if val OR ord is NULL)
// ---------------------------------------------------------------------------

// Non-inlined wrappers prevent CUB MergeSort / CAS loops from exploding LLVM IR during cicc.
__host__ __device__ __noinline__ int CompareVarcharRowsNoInline(const GaggDeviceCol &col,
                                                                uint32_t row_a, uint32_t row_b) {
    return CompareVarcharRows(col, row_a, row_b);
}

__host__ __device__ __noinline__ int CompareSingleValuesNonNullNoInline(const GaggDeviceCol &col,
                                                                        uint32_t row_a,
                                                                        uint32_t row_b) {
    return CompareSingleValuesNonNull(col, row_a, row_b);
}

// Lock-free wait-free CAS loop with monotone prefix/key fast-reject and deterministic min row_id
// tie-breaking across all order dtypes (fixed <= 64-bit, I128, VARCHAR flat/VNative/VDict).
__device__ inline void AtomicArgMinMaxRowId(uint32_t *best_row_ptr, uint64_t *best_bound_or_null,
                                            uint32_t cand_row, uint64_t cand_bound,
                                            const GaggDeviceCol &ord_col, bool is_min,
                                            bool use_bound) {
    if (use_bound && best_bound_or_null != nullptr) {
        const uint64_t cur_b = *reinterpret_cast<const volatile uint64_t *>(best_bound_or_null);
        if (is_min ? (cand_bound > cur_b) : (cand_bound < cur_b)) return;
    }
    uint32_t cur = AtomicLoadU32(best_row_ptr);
    for (;;) {
        if (cur != kEmptyRowId) {
            if (cur == cand_row) break;
            if (use_bound && best_bound_or_null != nullptr) {
                const uint64_t cur_b =
                    *reinterpret_cast<const volatile uint64_t *>(best_bound_or_null);
                if (is_min ? (cand_bound > cur_b) : (cand_bound < cur_b)) return;
            }
            const int cmp = CompareSingleValuesNonNullNoInline(ord_col, cand_row, cur);
            if (is_min) {
                if (cmp > 0 || (cmp == 0 && cand_row > cur)) break;
            } else {
                if (cmp < 0 || (cmp == 0 && cand_row > cur)) break;
            }
        }
        const uint32_t prev = atomicCAS(best_row_ptr, cur, cand_row);
        if (prev == cur) {
            if (use_bound && best_bound_or_null != nullptr) {
                if (is_min) AtomicMinU64(best_bound_or_null, cand_bound);
                else AtomicMaxU64(best_bound_or_null, cand_bound);
            }
            break;
        }
        cur = prev;
    }
}

__global__ void ExtArgMinMaxKernel(GaggDeviceCol val_col, GaggDeviceCol ord_col,
                                   const uint64_t *global_filter, const uint64_t *agg_filter,
                                   const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                   uint8_t is_min, uint8_t use_bound, uint32_t *d_best_row,
                                   uint64_t *d_best_bound_or_null) {
    const bool min_mode = (is_min != 0u);
    const bool bound_on = (use_bound != 0u && d_best_bound_or_null != nullptr);
    const bool ord_is_varchar = (ord_col.dtype == TQEX_TCR_VARCHAR);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_rows;
         r += stride) {
        uint32_t gid = 0u;
        if (d_row_gids_or_null != nullptr) {
            gid = d_row_gids_or_null[r];
            if (gid == kInvalidGroupId) continue;
        } else if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            continue;
        }
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;

        // DuckDB 1.3.0 semantics: arg_min(v, k) / arg_max(v, k) skip when EITHER v OR k is NULL.
        if (!ColRowValid(val_col, r)) continue;
        uint64_t cand_bound = 0ULL;
        if (ord_is_varchar) {
            if (!ReadVarcharBe64PrefixAndValid(ord_col, r, cand_bound)) continue;
        } else {
            if (!ColRowValid(ord_col, r)) continue;
            if (bound_on) cand_bound = EncodeTotalOrderKey64Fixed(ord_col, r);
        }

        AtomicArgMinMaxRowId(&d_best_row[gid],
                             bound_on ? &d_best_bound_or_null[gid] : nullptr,
                             static_cast<uint32_t>(r), cand_bound, ord_col, min_mode, bound_on);
    }
}

// ---------------------------------------------------------------------------
// Extended Ops 14 & 15: BOOL_AND / BOOL_OR
// ---------------------------------------------------------------------------

__global__ void ExtBoolAggKernel(GaggDeviceCol val_col, const uint64_t *global_filter,
                                 const uint64_t *agg_filter, const uint32_t *d_row_gids_or_null,
                                 uint64_t num_rows, uint32_t *d_state) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_rows;
         r += stride) {
        uint32_t gid = 0u;
        if (d_row_gids_or_null != nullptr) {
            gid = d_row_gids_or_null[r];
            if (gid == kInvalidGroupId) continue;
        } else if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            continue;
        }
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValid(val_col, r)) continue;
        const bool v = LoadAsBoolNonZero(val_col, r);
        const uint32_t bits = 1u | (v ? 4u : 2u);
        const uint32_t cur = *reinterpret_cast<const volatile uint32_t *>(&d_state[gid]);
        if ((cur & bits) != bits) {
            atomicOr(&d_state[gid], bits);
        }
    }
}

__global__ void ExtFinalizeBoolAggKernel(const uint32_t *d_state, uint64_t out_groups,
                                         uint8_t is_and, void *dst_data, int32_t dst_dtype,
                                         uint64_t *dst_valid, uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t i = block_row + tid;
        uint8_t vf = 0u;
        if (i < out_groups) {
            const uint32_t st = d_state[i];
            if ((st & 1u) != 0u) {
                const uint64_t res = (is_and != 0u) ? (((st & 2u) == 0u) ? 1ULL : 0ULL)
                                                    : (((st & 4u) != 0u) ? 1ULL : 0ULL);
                WriteRawBitsIntDst(dst_data, dst_dtype, i, res);
                vf = 1u;
            } else {
                ZeroSingleDstSlot(dst_data, dst_dtype, i);
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, d_any_null);
    }
}

// ---------------------------------------------------------------------------
// Extended Ops 16, 17, 18: BIT_AND / BIT_OR / BIT_XOR (I8..I64, U8..U64, I128)
// ---------------------------------------------------------------------------

__global__ void ExtBitAgg64Kernel(GaggDeviceCol val_col, const uint64_t *global_filter,
                                  const uint64_t *agg_filter, const uint32_t *d_row_gids_or_null,
                                  uint64_t num_rows, int32_t agg_op, uint64_t *d_acc,
                                  uint32_t *d_seen) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_rows;
         r += stride) {
        uint32_t gid = 0u;
        if (d_row_gids_or_null != nullptr) {
            gid = d_row_gids_or_null[r];
            if (gid == kInvalidGroupId) continue;
        } else if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            continue;
        }
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValid(val_col, r)) continue;
        const uint64_t bits = LoadIntRawBits64(val_col, r);
        if (agg_op == TQEX_GAGG_OP_BIT_AND) {
            const uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(&d_acc[gid]);
            if ((cur & bits) != cur) AtomicAndU64(&d_acc[gid], bits);
        } else if (agg_op == TQEX_GAGG_OP_BIT_OR) {
            const uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(&d_acc[gid]);
            if ((cur | bits) != cur) AtomicOrU64(&d_acc[gid], bits);
        } else {
            if (bits != 0ULL) AtomicXorU64(&d_acc[gid], bits);
        }
        if (*reinterpret_cast<const volatile uint32_t *>(&d_seen[gid]) == 0u) {
            atomicOr(&d_seen[gid], 1u);
        }
    }
}

__global__ void ExtFinalizeBitAgg64Kernel(const uint64_t *d_acc, const uint32_t *d_seen,
                                          uint64_t out_groups, void *dst_data, int32_t dst_dtype,
                                          uint64_t *dst_valid, uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t i = block_row + tid;
        uint8_t vf = 0u;
        if (i < out_groups) {
            if (d_seen[i] != 0u) {
                WriteRawBitsIntDst(dst_data, dst_dtype, i, d_acc[i]);
                vf = 1u;
            } else {
                ZeroSingleDstSlot(dst_data, dst_dtype, i);
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, d_any_null);
    }
}

__global__ void ExtBitAgg128Kernel(GaggDeviceCol val_col, const uint64_t *global_filter,
                                   const uint64_t *agg_filter, const uint32_t *d_row_gids_or_null,
                                   uint64_t num_rows, int32_t agg_op, uint64_t *d_lo,
                                   uint64_t *d_hi, uint32_t *d_seen) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_rows;
         r += stride) {
        uint32_t gid = 0u;
        if (d_row_gids_or_null != nullptr) {
            gid = d_row_gids_or_null[r];
            if (gid == kInvalidGroupId) continue;
        } else if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            continue;
        }
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValid(val_col, r)) continue;
        const auto v = LoadNumericAsI128Fixed(val_col, r);
        const uint64_t v_hi = static_cast<uint64_t>(v.hi);
        if (agg_op == TQEX_GAGG_OP_BIT_AND) {
            AtomicAndU64(&d_lo[gid], v.lo);
            AtomicAndU64(&d_hi[gid], v_hi);
        } else if (agg_op == TQEX_GAGG_OP_BIT_OR) {
            AtomicOrU64(&d_lo[gid], v.lo);
            AtomicOrU64(&d_hi[gid], v_hi);
        } else {
            if (v.lo != 0ULL) AtomicXorU64(&d_lo[gid], v.lo);
            if (v_hi != 0ULL) AtomicXorU64(&d_hi[gid], v_hi);
        }
        if (*reinterpret_cast<const volatile uint32_t *>(&d_seen[gid]) == 0u) {
            atomicOr(&d_seen[gid], 1u);
        }
    }
}

__global__ void ExtFinalizeBitAgg128Kernel(const uint64_t *d_lo, const uint64_t *d_hi,
                                           const uint32_t *d_seen, uint64_t out_groups,
                                           TqexTcrI128 *dst_data, uint64_t *dst_valid,
                                           uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t i = block_row + tid;
        uint8_t vf = 0u;
        if (i < out_groups) {
            if (d_seen[i] != 0u) {
                dst_data[i] = TqexTcrI128{d_lo[i], static_cast<int64_t>(d_hi[i])};
                vf = 1u;
            } else {
                dst_data[i] = TqexTcrI128{0ULL, 0LL};
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, d_any_null);
    }
}

// ---------------------------------------------------------------------------
// Shared Sort-Compaction Helpers for SUM/AVG_DISTINCT & QUANTILE_CONT/DISC
// ---------------------------------------------------------------------------

__global__ void ExtCompactValidRows64Kernel(GaggDeviceCol val_col, const uint64_t *global_filter,
                                            const uint64_t *agg_filter,
                                            const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                            uint32_t *d_out_gids, uint64_t *d_out_keys,
                                            uint32_t *d_cnt) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_rows;
         r += stride) {
        uint32_t gid = 0u;
        if (d_row_gids_or_null != nullptr) {
            gid = d_row_gids_or_null[r];
            if (gid == kInvalidGroupId) continue;
        } else if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            continue;
        }
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValid(val_col, r)) continue;
        const uint32_t pos = atomicAdd(d_cnt, 1u);
        d_out_gids[pos] = gid;
        d_out_keys[pos] = EncodeTotalOrderKey64Fixed(val_col, r);
    }
}

__global__ void ExtCompactValidRowsIdKernel(GaggDeviceCol val_col, const uint64_t *global_filter,
                                            const uint64_t *agg_filter,
                                            const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                            uint32_t *d_out_gids, uint32_t *d_out_rows,
                                            uint32_t *d_cnt) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_rows;
         r += stride) {
        uint32_t gid = 0u;
        if (d_row_gids_or_null != nullptr) {
            gid = d_row_gids_or_null[r];
            if (gid == kInvalidGroupId) continue;
        } else if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            continue;
        }
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValid(val_col, r)) continue;
        const uint32_t pos = atomicAdd(d_cnt, 1u);
        d_out_gids[pos] = gid;
        d_out_rows[pos] = static_cast<uint32_t>(r);
    }
}

__global__ void ExtExtractI128LoKernel(GaggDeviceCol val_col, const uint32_t *d_rows, uint32_t n,
                                       uint64_t *d_lo_out, uint32_t *d_idx_out) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const auto v = LoadNumericAsI128Fixed(val_col, d_rows[i]);
        d_lo_out[i] = v.lo;
        d_idx_out[i] = i;
    }
}

__global__ void ExtExtractI128HiOrdKernel(GaggDeviceCol val_col, const uint32_t *d_rows,
                                          const uint32_t *d_idx, uint32_t n,
                                          uint64_t *d_hi_ord_out) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const auto v = LoadNumericAsI128Fixed(val_col, d_rows[d_idx[i]]);
        d_hi_ord_out[i] = static_cast<uint64_t>(v.hi) ^ 0x8000000000000000ULL;
    }
}

__global__ void ExtGatherU32ByIdxKernel(const uint32_t *d_src, const uint32_t *d_idx, uint32_t n,
                                        uint32_t *d_dst) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        d_dst[i] = d_src[d_idx[i]];
    }
}

__global__ void ExtFindGroupRangesKernel(const uint32_t *d_sorted_gids, uint32_t n,
                                         uint32_t *d_grp_start, uint32_t *d_grp_end) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint32_t g = d_sorted_gids[i];
        if (i == 0u || d_sorted_gids[i - 1u] != g) d_grp_start[g] = i;
        if (i + 1u == n || d_sorted_gids[i + 1u] != g) d_grp_end[g] = i + 1u;
    }
}

// ---------------------------------------------------------------------------
// Extended Ops 19 & 20: SUM(DISTINCT) / AVG(DISTINCT)
// ---------------------------------------------------------------------------

__global__ void ExtAccumDistinctSorted64Kernel(const uint32_t *d_sorted_gids_or_null,
                                               const uint64_t *d_sorted_keys, uint32_t n,
                                               int32_t src_dtype, uint8_t is_float_in,
                                               uint64_t *d_lo, uint64_t *d_hi, uint64_t *d_ext,
                                               double *d_fsum, uint64_t *d_cnt) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint32_t gid = d_sorted_gids_or_null ? d_sorted_gids_or_null[i] : 0u;
        const uint64_t key = d_sorted_keys[i];
        if (i > 0u) {
            const uint32_t pg = d_sorted_gids_or_null ? d_sorted_gids_or_null[i - 1u] : 0u;
            if (pg == gid && d_sorted_keys[i - 1u] == key) continue;
        }
        if (is_float_in != 0u) {
            AtomicAddF64(&d_fsum[gid], DecodeOrderKey64AsDouble(src_dtype, key));
        } else {
            AtomicAddI128Checked(&d_lo[gid], &d_hi[gid], &d_ext[gid],
                                 DecodeOrderKey64AsI128(src_dtype, key));
        }
        AtomicAddU64(&d_cnt[gid], 1ULL);
    }
}

__global__ void ExtAccumDistinctSorted128Kernel(GaggDeviceCol val_col,
                                                const uint32_t *d_sorted_gids_or_null,
                                                const uint32_t *d_sorted_rows, uint32_t n,
                                                uint64_t *d_lo, uint64_t *d_hi, uint64_t *d_ext,
                                                uint64_t *d_cnt) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint32_t gid = d_sorted_gids_or_null ? d_sorted_gids_or_null[i] : 0u;
        const auto v = LoadNumericAsI128Fixed(val_col, d_sorted_rows[i]);
        if (i > 0u) {
            const uint32_t pg = d_sorted_gids_or_null ? d_sorted_gids_or_null[i - 1u] : 0u;
            if (pg == gid) {
                const auto pv = LoadNumericAsI128Fixed(val_col, d_sorted_rows[i - 1u]);
                if (pv.lo == v.lo && pv.hi == v.hi) continue;
            }
        }
        AtomicAddI128Checked(&d_lo[gid], &d_hi[gid], &d_ext[gid], v);
        AtomicAddU64(&d_cnt[gid], 1ULL);
    }
}

__global__ void ExtFinalizeSumAvgDistinctKernel(uint64_t out_groups, uint8_t is_avg,
                                                uint8_t is_float_in, const uint64_t *d_lo,
                                                const uint64_t *d_hi, const uint64_t *d_ext,
                                                const double *d_fsum, const uint64_t *d_cnt,
                                                void *dst_data, int32_t dst_dtype,
                                                uint64_t *dst_valid, uint32_t *d_any_null,
                                                uint32_t *d_overflow) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t i = block_row + tid;
        uint8_t vf = 0u;
        if (i < out_groups) {
            const uint64_t cnt = d_cnt[i];
            if (cnt == 0ULL) {
                ZeroSingleDstSlot(dst_data, dst_dtype, i);
            } else if (is_avg != 0u) {
                const double sum_d = (is_float_in != 0u)
                                         ? d_fsum[i]
                                         : SignedI192ToDouble(d_lo[i], d_hi[i], d_ext[i]);
                WriteF64Dst(dst_data, dst_dtype, i, sum_d / static_cast<double>(cnt));
                vf = 1u;
            } else {
                if (is_float_in != 0u) {
                    WriteF64Dst(dst_data, dst_dtype, i, d_fsum[i]);
                    vf = 1u;
                } else {
                    const uint64_t lo = d_lo[i];
                    const int64_t hi = static_cast<int64_t>(d_hi[i]);
                    if (d_ext[i] != ((hi < 0LL) ? ~0ULL : 0ULL)) atomicOr(d_overflow, 1u);
                    if (dst_dtype == TQEX_TCR_I128) {
                        static_cast<TqexTcrI128 *>(dst_data)[i] = TqexTcrI128{lo, hi};
                    } else if (dst_dtype == TQEX_TCR_I64) {
                        if (hi != ((static_cast<int64_t>(lo) < 0LL) ? -1LL : 0LL)) {
                            atomicOr(d_overflow, 1u);
                        }
                        static_cast<int64_t *>(dst_data)[i] = static_cast<int64_t>(lo);
                    } else if (dst_dtype == TQEX_TCR_F64 || dst_dtype == TQEX_TCR_F32) {
                        WriteF64Dst(dst_data, dst_dtype, i,
                                    SignedI192ToDouble(lo, d_hi[i], d_ext[i]));
                    } else {
                        WriteRawBitsIntDst(dst_data, dst_dtype, i, lo);
                    }
                    vf = 1u;
                }
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, d_any_null);
    }
}

// ---------------------------------------------------------------------------
// Extended Ops 21 & 22: QUANTILE_CONT / QUANTILE_DISC (MEDIAN = q 0.5)
// ---------------------------------------------------------------------------

struct GidRowKey {
    uint32_t gid;
    uint32_t row;
};

struct GidVarcharLess {
    GaggDeviceCol col;
    __host__ __device__ inline bool operator()(const GidRowKey &a, const GidRowKey &b) const {
        if (a.gid != b.gid) return a.gid < b.gid;
        const int cmp = CompareVarcharRowsNoInline(col, a.row, b.row);
        return (cmp != 0) ? (cmp < 0) : (a.row < b.row);
    }
};

__global__ void ExtPackGidRowKernel(const uint32_t *d_gids, const uint32_t *d_rows, uint32_t n,
                                    GidRowKey *d_keys, uint32_t *d_dummy_vals) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        d_keys[i] = GidRowKey{d_gids[i], d_rows[i]};
        d_dummy_vals[i] = i;
    }
}

__global__ void ExtUnpackGidRowKernel(const GidRowKey *d_keys, uint32_t n, uint32_t *d_gids,
                                      uint32_t *d_rows) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        d_gids[i] = d_keys[i].gid;
        d_rows[i] = d_keys[i].row;
    }
}

__device__ inline uint32_t ComputeQuantileDiscIndex(uint32_t n, double q, uint8_t desc) {
    uint32_t idx = 0u;
    if (q <= 0.0) {
        idx = 0u;
    } else if (q >= 1.0) {
        idx = n - 1u;
    } else {
        const double qn = q * static_cast<double>(n);
        const int64_t raw = static_cast<int64_t>(ceil(qn)) - 1LL;
        if (raw <= 0LL) idx = 0u;
        else if (raw >= static_cast<int64_t>(n)) idx = n - 1u;
        else idx = static_cast<uint32_t>(raw);
    }
    return (desc != 0u) ? ((n - 1u) - idx) : idx;
}

__device__ inline void ComputeQuantileContBounds(uint32_t n, double q, uint8_t desc,
                                                 uint32_t &lo_out, uint32_t &hi_out,
                                                 double &frac_out) {
    const double pos = q * static_cast<double>(n - 1u);
    const double lo_f = floor(pos);
    const double hi_f = ceil(pos);
    uint32_t lo_i = (lo_f <= 0.0)
                        ? 0u
                        : ((lo_f >= static_cast<double>(n - 1u)) ? (n - 1u)
                                                                 : static_cast<uint32_t>(lo_f));
    uint32_t hi_i = (hi_f <= 0.0)
                        ? 0u
                        : ((hi_f >= static_cast<double>(n - 1u)) ? (n - 1u)
                                                                 : static_cast<uint32_t>(hi_f));
    frac_out = pos - static_cast<double>(lo_i);
    if (desc != 0u) {
        lo_i = (n - 1u) - lo_i;
        hi_i = (n - 1u) - hi_i;
    }
    lo_out = lo_i;
    hi_out = hi_i;
}

__device__ inline void WriteDecodedValueConverted(void *dst, int32_t dst_dtype, uint64_t idx,
                                                  int32_t src_dtype, uint64_t ord_key) {
    if (dst_dtype == src_dtype) {
        DecodeTotalOrderKey64(dst, dst_dtype, idx, ord_key);
        return;
    }
    if (dst_dtype == TQEX_TCR_F64 || dst_dtype == TQEX_TCR_F32) {
        WriteF64Dst(dst, dst_dtype, idx, DecodeOrderKey64AsDouble(src_dtype, ord_key));
        return;
    }
    if (dst_dtype == TQEX_TCR_I128) {
        const auto v = DecodeOrderKey64AsI128(src_dtype, ord_key);
        static_cast<TqexTcrI128 *>(dst)[idx] = TqexTcrI128{v.lo, v.hi};
        return;
    }
    const auto v = DecodeOrderKey64AsI128(src_dtype, ord_key);
    WriteRawBitsIntDst(dst, dst_dtype, idx, v.lo);
}

__device__ inline void WriteQuantileCont64(void *dst, int32_t dst_dtype, uint64_t idx,
                                           int32_t src_dtype, uint64_t k_lo, uint64_t k_hi,
                                           double frac) {
    if (k_lo == k_hi || frac <= 0.0) {
        WriteDecodedValueConverted(dst, dst_dtype, idx, src_dtype, k_lo);
        return;
    }
    if (frac >= 1.0) {
        WriteDecodedValueConverted(dst, dst_dtype, idx, src_dtype, k_hi);
        return;
    }
    if (dst_dtype == TQEX_TCR_F64 || dst_dtype == TQEX_TCR_F32) {
        const double d_lo = DecodeOrderKey64AsDouble(src_dtype, k_lo);
        const double d_hi = DecodeOrderKey64AsDouble(src_dtype, k_hi);
        const double res = (d_lo == d_hi) ? d_lo : (d_lo + frac * (d_hi - d_lo));
        WriteF64Dst(dst, dst_dtype, idx, res);
        return;
    }
    if (dst_dtype == TQEX_TCR_I128) {
        const auto s_lo = DecodeOrderKey64AsI128(src_dtype, k_lo);
        const auto s_hi = DecodeOrderKey64AsI128(src_dtype, k_hi);
        const auto res = InterpolateI128Trunc(s_lo, s_hi, frac);
        static_cast<TqexTcrI128 *>(dst)[idx] = TqexTcrI128{res.lo, res.hi};
        return;
    }
    if (IsSignedIntDType(src_dtype) && IsSignedIntDType(dst_dtype)) {
        const int64_t v_lo = static_cast<int64_t>(DecodeOrderKey64AsI128(src_dtype, k_lo).lo);
        const int64_t v_hi = static_cast<int64_t>(DecodeOrderKey64AsI128(src_dtype, k_hi).lo);
        const double diff_d =
            static_cast<double>(v_hi) - static_cast<double>(v_lo);
        const int64_t res = v_lo + static_cast<int64_t>(llround(frac * diff_d));
        WriteRawBitsIntDst(dst, dst_dtype, idx, static_cast<uint64_t>(res));
        return;
    }
    const double d_lo = DecodeOrderKey64AsDouble(src_dtype, k_lo);
    const double d_hi = DecodeOrderKey64AsDouble(src_dtype, k_hi);
    const double interp = d_lo + frac * (d_hi - d_lo);
    if (IsUnsignedIntDType(dst_dtype)) {
        const uint64_t ures = (interp <= 0.0) ? 0ULL : static_cast<uint64_t>(llround(interp));
        WriteRawBitsIntDst(dst, dst_dtype, idx, ures);
    } else {
        WriteRawBitsIntDst(dst, dst_dtype, idx, static_cast<uint64_t>(llround(interp)));
    }
}

__global__ void ExtFinalizeQuantile64Kernel(const uint64_t *d_sorted_keys,
                                            const uint32_t *d_grp_start_or_null,
                                            const uint32_t *d_grp_end_or_null,
                                            uint32_t single_group_n, uint64_t out_groups,
                                            int32_t src_dtype, uint8_t is_cont, double q,
                                            uint8_t desc, void *dst_data, int32_t dst_dtype,
                                            uint64_t *dst_valid, uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t g = block_row + tid;
        uint8_t vf = 0u;
        if (g < out_groups) {
            const uint32_t start = d_grp_start_or_null ? d_grp_start_or_null[g] : 0u;
            const uint32_t end = d_grp_end_or_null ? d_grp_end_or_null[g] : single_group_n;
            const uint32_t n = (end > start) ? (end - start) : 0u;
            if (n == 0u) {
                ZeroSingleDstSlot(dst_data, dst_dtype, g);
            } else if (is_cont == 0u) {
                const uint32_t idx = ComputeQuantileDiscIndex(n, q, desc);
                WriteDecodedValueConverted(dst_data, dst_dtype, g, src_dtype,
                                           d_sorted_keys[start + idx]);
                vf = 1u;
            } else {
                uint32_t lo_i = 0u;
                uint32_t hi_i = 0u;
                double frac = 0.0;
                ComputeQuantileContBounds(n, q, desc, lo_i, hi_i, frac);
                WriteQuantileCont64(dst_data, dst_dtype, g, src_dtype,
                                    d_sorted_keys[start + lo_i], d_sorted_keys[start + hi_i], frac);
                vf = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, d_any_null);
    }
}

__global__ void ExtFinalizeQuantile128Kernel(GaggDeviceCol val_col, const uint32_t *d_sorted_rows,
                                             const uint32_t *d_grp_start_or_null,
                                             const uint32_t *d_grp_end_or_null,
                                             uint32_t single_group_n, uint64_t out_groups,
                                             uint8_t is_cont, double q, uint8_t desc,
                                             void *dst_data, int32_t dst_dtype,
                                             uint64_t *dst_valid, uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t g = block_row + tid;
        uint8_t vf = 0u;
        if (g < out_groups) {
            const uint32_t start = d_grp_start_or_null ? d_grp_start_or_null[g] : 0u;
            const uint32_t end = d_grp_end_or_null ? d_grp_end_or_null[g] : single_group_n;
            const uint32_t n = (end > start) ? (end - start) : 0u;
            if (n == 0u) {
                ZeroSingleDstSlot(dst_data, dst_dtype, g);
            } else if (is_cont == 0u) {
                const uint32_t idx = ComputeQuantileDiscIndex(n, q, desc);
                const auto v = LoadNumericAsI128Fixed(val_col, d_sorted_rows[start + idx]);
                if (dst_dtype == TQEX_TCR_I128) {
                    static_cast<TqexTcrI128 *>(dst_data)[g] = TqexTcrI128{v.lo, v.hi};
                } else if (dst_dtype == TQEX_TCR_F64 || dst_dtype == TQEX_TCR_F32) {
                    WriteF64Dst(dst_data, dst_dtype, g, SignedI128ToDouble(v));
                } else {
                    WriteRawBitsIntDst(dst_data, dst_dtype, g, v.lo);
                }
                vf = 1u;
            } else {
                uint32_t lo_i = 0u;
                uint32_t hi_i = 0u;
                double frac = 0.0;
                ComputeQuantileContBounds(n, q, desc, lo_i, hi_i, frac);
                const auto v_lo = LoadNumericAsI128Fixed(val_col, d_sorted_rows[start + lo_i]);
                const auto v_hi = LoadNumericAsI128Fixed(val_col, d_sorted_rows[start + hi_i]);
                if (dst_dtype == TQEX_TCR_F64 || dst_dtype == TQEX_TCR_F32) {
                    const double d_lo = SignedI128ToDouble(v_lo);
                    const double d_hi = SignedI128ToDouble(v_hi);
                    const double res =
                        (lo_i == hi_i || frac <= 0.0) ? d_lo : (d_lo + frac * (d_hi - d_lo));
                    WriteF64Dst(dst_data, dst_dtype, g, res);
                } else {
                    const auto res = InterpolateI128Trunc(v_lo, v_hi, frac);
                    if (dst_dtype == TQEX_TCR_I128) {
                        static_cast<TqexTcrI128 *>(dst_data)[g] = TqexTcrI128{res.lo, res.hi};
                    } else {
                        WriteRawBitsIntDst(dst_data, dst_dtype, g, res.lo);
                    }
                }
                vf = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, d_any_null);
    }
}

__global__ void ExtSelectQuantileVarcharRowKernel(const uint32_t *d_sorted_rows,
                                                  const uint32_t *d_grp_start_or_null,
                                                  const uint32_t *d_grp_end_or_null,
                                                  uint32_t single_group_n, uint64_t out_groups,
                                                  double q, uint8_t desc, uint32_t *d_out_rows) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < out_groups;
         g += stride) {
        const uint32_t start = d_grp_start_or_null ? d_grp_start_or_null[g] : 0u;
        const uint32_t end = d_grp_end_or_null ? d_grp_end_or_null[g] : single_group_n;
        const uint32_t n = (end > start) ? (end - start) : 0u;
        if (n == 0u) {
            d_out_rows[g] = kEmptyRowId;
        } else {
            const uint32_t idx = ComputeQuantileDiscIndex(n, q, desc);
            d_out_rows[g] = d_sorted_rows[start + idx];
        }
    }
}

// ---------------------------------------------------------------------------
// Host Sort Helpers (Portable CUB / rocPRIM Radix & Merge Sort)
// ---------------------------------------------------------------------------

int32_t SortPairsByGidAndKey64(hipStream_t stream, uint32_t vcnt, uint64_t out_groups,
                               const uint32_t *d_in_gids, const uint64_t *d_in_keys,
                               DeviceBuf &d_sorted_gids_out, DeviceBuf &d_sorted_keys_out,
                               ScratchBudgetTracker &tracker) {
    const size_t vn = static_cast<size_t>(vcnt);
    if (out_groups <= 1ULL) {
        size_t tmp_bytes = 0u;
        if (HipFail(tqex_tcr_prim::RadixSortKeys(nullptr, tmp_bytes, d_in_keys,
                                                 static_cast<uint64_t *>(nullptr), vn, false,
                                                 nullptr))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        DeviceBuf d_tmp;
        if (!d_sorted_keys_out.Alloc(vn * sizeof(uint64_t), &tracker) ||
            !d_tmp.Alloc(std::max<size_t>(kScratchAlign, tmp_bytes), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        size_t run_tmp = d_tmp.bytes;
        if (HipFail(tqex_tcr_prim::RadixSortKeys(d_tmp.ptr, run_tmp, d_in_keys,
                                                 d_sorted_keys_out.As<uint64_t>(), vn, false,
                                                 stream)) ||
            !SyncExtStream(stream)) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        return TQEX_GAGG_OK;
    }

    size_t t1 = 0u;
    size_t t2 = 0u;
    if (HipFail(tqex_tcr_prim::RadixSortPairs(
            nullptr, t1, static_cast<const uint64_t *>(nullptr), static_cast<uint64_t *>(nullptr),
            static_cast<const uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr), vn, false,
            nullptr)) ||
        HipFail(tqex_tcr_prim::RadixSortPairs(
            nullptr, t2, static_cast<const uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr),
            static_cast<const uint64_t *>(nullptr), static_cast<uint64_t *>(nullptr), vn, false,
            nullptr))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    DeviceBuf d_key_mid;
    DeviceBuf d_gid_mid;
    DeviceBuf d_tmp;
    if (!d_key_mid.Alloc(vn * sizeof(uint64_t), &tracker) ||
        !d_gid_mid.Alloc(vn * sizeof(uint32_t), &tracker) ||
        !d_sorted_gids_out.Alloc(vn * sizeof(uint32_t), &tracker) ||
        !d_sorted_keys_out.Alloc(vn * sizeof(uint64_t), &tracker) ||
        !d_tmp.Alloc(std::max<size_t>(kScratchAlign, std::max(t1, t2)), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    size_t s1 = d_tmp.bytes;
    if (HipFail(tqex_tcr_prim::RadixSortPairs(d_tmp.ptr, s1, d_in_keys, d_key_mid.As<uint64_t>(),
                                              d_in_gids, d_gid_mid.As<uint32_t>(), vn, false,
                                              stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    size_t s2 = d_tmp.bytes;
    if (HipFail(tqex_tcr_prim::RadixSortPairs(
            d_tmp.ptr, s2, d_gid_mid.As<uint32_t>(), d_sorted_gids_out.As<uint32_t>(),
            d_key_mid.As<uint64_t>(), d_sorted_keys_out.As<uint64_t>(), vn, false, stream)) ||
        !SyncExtStream(stream)) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    return TQEX_GAGG_OK;
}

int32_t SortRowsByGidAndI128(hipStream_t stream, const GaggDeviceCol &val_col, uint32_t vcnt,
                             uint64_t out_groups, const uint32_t *d_in_gids,
                             const uint32_t *d_in_rows, DeviceBuf &d_sorted_gids_out,
                             DeviceBuf &d_sorted_rows_out, ScratchBudgetTracker &tracker) {
    const size_t vn = static_cast<size_t>(vcnt);
    size_t t64 = 0u;
    size_t t32 = 0u;
    if (HipFail(tqex_tcr_prim::RadixSortPairs(
            nullptr, t64, static_cast<const uint64_t *>(nullptr), static_cast<uint64_t *>(nullptr),
            static_cast<const uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr), vn, false,
            nullptr)) ||
        HipFail(tqex_tcr_prim::RadixSortPairs(
            nullptr, t32, static_cast<const uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr),
            static_cast<const uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr), vn, false,
            nullptr))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    DeviceBuf d_k64_a;
    DeviceBuf d_k64_b;
    DeviceBuf d_idx_a;
    DeviceBuf d_idx_b;
    DeviceBuf d_tmp;
    if (!d_k64_a.Alloc(vn * sizeof(uint64_t), &tracker) ||
        !d_k64_b.Alloc(vn * sizeof(uint64_t), &tracker) ||
        !d_idx_a.Alloc(vn * sizeof(uint32_t), &tracker) ||
        !d_idx_b.Alloc(vn * sizeof(uint32_t), &tracker) ||
        !d_tmp.Alloc(std::max<size_t>(kScratchAlign, std::max(t64, t32)), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }

    const uint32_t grid = std::max<uint32_t>(1u, GridBlocksFor(vn));
    // Pass 1: stable sort by unsigned low 64 bits.
    ExtExtractI128LoKernel<<<grid, kBlockThreads, 0, stream>>>(
        val_col, d_in_rows, vcnt, d_k64_a.As<uint64_t>(), d_idx_a.As<uint32_t>());
    size_t s1 = d_tmp.bytes;
    if (HipFail(hipGetLastError()) ||
        HipFail(tqex_tcr_prim::RadixSortPairs(d_tmp.ptr, s1, d_k64_a.As<uint64_t>(),
                                              d_k64_b.As<uint64_t>(), d_idx_a.As<uint32_t>(),
                                              d_idx_b.As<uint32_t>(), vn, false, stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    // Pass 2: stable sort by sign-flipped high 64 bits -> total ascending signed I128 order.
    ExtExtractI128HiOrdKernel<<<grid, kBlockThreads, 0, stream>>>(
        val_col, d_in_rows, d_idx_b.As<uint32_t>(), vcnt, d_k64_a.As<uint64_t>());
    size_t s2 = d_tmp.bytes;
    if (HipFail(hipGetLastError()) ||
        HipFail(tqex_tcr_prim::RadixSortPairs(d_tmp.ptr, s2, d_k64_a.As<uint64_t>(),
                                              d_k64_b.As<uint64_t>(), d_idx_b.As<uint32_t>(),
                                              d_idx_a.As<uint32_t>(), vn, false, stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    const uint32_t *d_final_idx = d_idx_a.As<uint32_t>();
    DeviceBuf d_gid_in;
    if (out_groups > 1ULL) {
        if (!d_gid_in.Alloc(vn * sizeof(uint32_t), &tracker) ||
            !d_sorted_gids_out.Alloc(vn * sizeof(uint32_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        ExtGatherU32ByIdxKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_in_gids, d_idx_a.As<uint32_t>(), vcnt, d_gid_in.As<uint32_t>());
        size_t s3 = d_tmp.bytes;
        if (HipFail(hipGetLastError()) ||
            HipFail(tqex_tcr_prim::RadixSortPairs(
                d_tmp.ptr, s3, d_gid_in.As<uint32_t>(), d_sorted_gids_out.As<uint32_t>(),
                d_idx_a.As<uint32_t>(), d_idx_b.As<uint32_t>(), vn, false, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        d_final_idx = d_idx_b.As<uint32_t>();
    }

    if (!d_sorted_rows_out.Alloc(vn * sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    ExtGatherU32ByIdxKernel<<<grid, kBlockThreads, 0, stream>>>(
        d_in_rows, d_final_idx, vcnt, d_sorted_rows_out.As<uint32_t>());
    if (HipFail(hipGetLastError()) || !SyncExtStream(stream)) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    return TQEX_GAGG_OK;
}

int32_t SortRowsByGidAndVarchar(hipStream_t stream, const GaggDeviceCol &val_col, uint32_t vcnt,
                                const uint32_t *d_in_gids, const uint32_t *d_in_rows,
                                DeviceBuf &d_sorted_gids_out, DeviceBuf &d_sorted_rows_out,
                                ScratchBudgetTracker &tracker) {
    const size_t vn = static_cast<size_t>(vcnt);
    GidVarcharLess cmp{val_col};
    size_t tmp_bytes = 0u;
    if (HipFail(tqex_tcr_prim::MergeSortPairs(
            nullptr, tmp_bytes, static_cast<GidRowKey *>(nullptr), static_cast<uint32_t *>(nullptr),
            vn, cmp, nullptr))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    DeviceBuf d_pairs;
    DeviceBuf d_vals;
    DeviceBuf d_tmp;
    if (!d_pairs.Alloc(vn * sizeof(GidRowKey), &tracker) ||
        !d_vals.Alloc(vn * sizeof(uint32_t), &tracker) ||
        !d_tmp.Alloc(std::max<size_t>(kScratchAlign, tmp_bytes), &tracker) ||
        !d_sorted_gids_out.Alloc(vn * sizeof(uint32_t), &tracker) ||
        !d_sorted_rows_out.Alloc(vn * sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    const uint32_t grid = std::max<uint32_t>(1u, GridBlocksFor(vn));
    ExtPackGidRowKernel<<<grid, kBlockThreads, 0, stream>>>(
        d_in_gids, d_in_rows, vcnt, d_pairs.As<GidRowKey>(), d_vals.As<uint32_t>());
    size_t run_tmp = d_tmp.bytes;
    if (HipFail(hipGetLastError()) ||
        HipFail(tqex_tcr_prim::MergeSortPairs(d_tmp.ptr, run_tmp, d_pairs.As<GidRowKey>(),
                                              d_vals.As<uint32_t>(), vn, cmp, stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    ExtUnpackGidRowKernel<<<grid, kBlockThreads, 0, stream>>>(
        d_pairs.As<GidRowKey>(), vcnt, d_sorted_gids_out.As<uint32_t>(),
        d_sorted_rows_out.As<uint32_t>());
    if (HipFail(hipGetLastError()) || !SyncExtStream(stream)) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    return TQEX_GAGG_OK;
}

// ---------------------------------------------------------------------------
// Per-Aggregate Dispatch Helpers
// ---------------------------------------------------------------------------

int32_t WriteAllNullColumn(hipStream_t stream, uint8_t *h_meta, uint64_t out_groups,
                           TqexTcrColumnView *dst, ScratchBudgetTracker &tracker) {
    if (dst->dtype == TQEX_TCR_VARCHAR) {
        if (!dst->offsets) return TQEX_GAGG_ERR_INVALID_ARG;
        DeviceBuf d_empty_rows;
        if (!d_empty_rows.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        if (HipFail(hipMemsetAsync(d_empty_rows.ptr, 0xFF,
                                   static_cast<size_t>(out_groups) * sizeof(uint32_t), stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        GaggDeviceCol dummy_v{};
        dummy_v.dtype = TQEX_TCR_VARCHAR;
        return GatherSingleColumnByRowIds(stream, h_meta, dummy_v, d_empty_rows.As<uint32_t>(),
                                          out_groups, dst, tracker);
    }
    if (!dst->data) return TQEX_GAGG_ERR_INVALID_ARG;
    DeviceBuf d_any_null;
    if (!d_any_null.Alloc(sizeof(uint32_t), &tracker) ||
        HipFail(hipMemsetAsync(d_any_null.ptr, 0, sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
    ExtWriteAllNullKernel<<<ggrid, kBlockThreads, 0, stream>>>(
        out_groups, dst->data, dst->dtype, dst->valid_bits, d_any_null.As<uint32_t>());
    if (HipFail(hipGetLastError()) || !SyncExtStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    dst->row_count = out_groups;
    dst->has_nulls = (out_groups > 0ULL) ? 1u : 0u;
    return TQEX_GAGG_OK;
}

int32_t EvalStandardAggExt(hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &ad,
                           const uint64_t *d_global_filter, const uint32_t *d_row_gids_or_null,
                           uint64_t num_rows, uint64_t out_groups, TqexTcrColumnView *dst,
                           ScratchBudgetTracker &tracker) {
    if (ad.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT) {
        if (!dst->data) return TQEX_GAGG_ERR_INVALID_ARG;
        DeviceBuf d_counts;
        if (!d_counts.Alloc(static_cast<size_t>(out_groups) * sizeof(uint64_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        const int32_t drc = ComputeCountDistinctForGroups(
            stream, h_meta, ad, d_global_filter, nullptr, d_row_gids_or_null, num_rows, out_groups,
            d_counts.As<uint64_t>(), tracker);
        if (drc != TQEX_GAGG_OK) return drc;
        const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
        ExtWriteCountDistinctKernel<<<ggrid, kBlockThreads, 0, stream>>>(
            d_counts.As<uint64_t>(), out_groups, dst->data, dst->dtype, dst->valid_bits);
        if (HipFail(hipGetLastError()) || !SyncExtStream(stream)) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        dst->row_count = out_groups;
        dst->has_nulls = 0u;
        return TQEX_GAGG_OK;
    }

    GaggAggSet one_set{};
    one_set.num_aggs = 1u;
    one_set.global_filter = d_global_filter;
    one_set.aggs[0] = ad;

    const size_t soa_bytes = EstimateAggSoaBytes(one_set, out_groups, /*alloc_welford=*/false);
    DeviceBuf d_soa;
    if (!d_soa.Alloc(soa_bytes, &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    BumpAlloc ba(d_soa.As<uint8_t>(), d_soa.bytes);
    AggSoaSet soa{};
    if (!AllocAndInitAggSoa(one_set, out_groups, ba, stream, soa, /*alloc_welford=*/false)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }

    if (num_rows > 0ULL) {
        const uint32_t rgrid =
            std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
        ExtAccumStdAggKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ad, d_global_filter, d_row_gids_or_null, num_rows, soa.ptrs[0]);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        if (IsVarOrStdOp(ad.agg_op)) {
            ExtVarPass2Kernel<<<rgrid, kBlockThreads, 0, stream>>>(
                ad, d_global_filter, d_row_gids_or_null, num_rows, soa.ptrs[0]);
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
    }

    if (IsVarcharMinMaxAgg(ad)) {
        return GatherSingleColumnByRowIds(stream, h_meta, ad.val_col, soa.ptrs[0].row_id,
                                          out_groups, dst, tracker);
    }
    if (!dst->data) return TQEX_GAGG_ERR_INVALID_ARG;
    DeviceBuf d_flags;
    if (!d_flags.Alloc(sizeof(uint32_t) * 2u, &tracker) ||
        HipFail(hipMemsetAsync(d_flags.ptr, 0, sizeof(uint32_t) * 2u, stream))) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    auto *fl = d_flags.As<uint32_t>();
    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
    ExtFinalizeStdAggKernel<<<ggrid, kBlockThreads, 0, stream>>>(
        ad, soa.ptrs[0], out_groups, dst->data, dst->dtype, dst->valid_bits, &fl[0], &fl[1]);
    uint32_t h_fl[2] = {0u, 0u};
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, fl, sizeof(h_fl), hipMemcpyDeviceToHost, stream)) ||
        !SyncExtStream(stream)) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(h_fl, h_meta, sizeof(h_fl));
    if (h_fl[1] != 0u) return TQEX_GAGG_ERR_OVERFLOW;
    dst->row_count = out_groups;
    dst->has_nulls = (h_fl[0] != 0u) ? 1u : 0u;
    return TQEX_GAGG_OK;
}

int32_t EvalArgMinMaxAgg(hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &ad,
                         const GaggDeviceCol &ord_col, const uint64_t *d_global_filter,
                         const uint32_t *d_row_gids_or_null, uint64_t num_rows, uint64_t out_groups,
                         TqexTcrColumnView *dst, ScratchBudgetTracker &tracker) {
    const bool is_min = (ad.agg_op == TQEX_GAGG_OP_ARG_MIN);
    const bool use_bound =
        IsFixed64EncodableDType(ord_col.dtype) || (ord_col.dtype == TQEX_TCR_VARCHAR);
    DeviceBuf d_best_row;
    DeviceBuf d_best_bound;
    if (!d_best_row.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_best_row.ptr, 0xFF,
                               static_cast<size_t>(out_groups) * sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    if (use_bound) {
        if (!d_best_bound.Alloc(static_cast<size_t>(out_groups) * sizeof(uint64_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        if (HipFail(hipMemsetAsync(d_best_bound.ptr, is_min ? 0xFF : 0x00,
                                   static_cast<size_t>(out_groups) * sizeof(uint64_t), stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
    }

    if (num_rows > 0ULL) {
        const uint32_t rgrid =
            std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
        ExtArgMinMaxKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, ord_col, d_global_filter, ad.has_filter ? ad.filter_bits : nullptr,
            d_row_gids_or_null, num_rows, is_min ? 1u : 0u, use_bound ? 1u : 0u,
            d_best_row.As<uint32_t>(), use_bound ? d_best_bound.As<uint64_t>() : nullptr);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    return GatherSingleColumnByRowIds(stream, h_meta, ad.val_col, d_best_row.As<uint32_t>(),
                                      out_groups, dst, tracker);
}

int32_t EvalBoolAgg(hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &ad,
                    const uint64_t *d_global_filter, const uint32_t *d_row_gids_or_null,
                    uint64_t num_rows, uint64_t out_groups, TqexTcrColumnView *dst,
                    ScratchBudgetTracker &tracker) {
    if (!dst->data) return TQEX_GAGG_ERR_INVALID_ARG;
    DeviceBuf d_state;
    DeviceBuf d_any_null;
    if (!d_state.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker) ||
        !d_any_null.Alloc(sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_state.ptr, 0,
                               static_cast<size_t>(out_groups) * sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_any_null.ptr, 0, sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    if (num_rows > 0ULL) {
        const uint32_t rgrid =
            std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
        ExtBoolAggKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, d_global_filter, ad.has_filter ? ad.filter_bits : nullptr,
            d_row_gids_or_null, num_rows, d_state.As<uint32_t>());
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
    ExtFinalizeBoolAggKernel<<<ggrid, kBlockThreads, 0, stream>>>(
        d_state.As<uint32_t>(), out_groups, (ad.agg_op == TQEX_GAGG_OP_BOOL_AND) ? 1u : 0u,
        dst->data, dst->dtype, dst->valid_bits, d_any_null.As<uint32_t>());
    uint32_t h_null = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, d_any_null.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        !SyncExtStream(stream)) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&h_null, h_meta, sizeof(uint32_t));
    dst->row_count = out_groups;
    dst->has_nulls = (h_null != 0u) ? 1u : 0u;
    return TQEX_GAGG_OK;
}

int32_t EvalBitAgg(hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &ad,
                   const uint64_t *d_global_filter, const uint32_t *d_row_gids_or_null,
                   uint64_t num_rows, uint64_t out_groups, TqexTcrColumnView *dst,
                   ScratchBudgetTracker &tracker) {
    if (!dst->data) return TQEX_GAGG_ERR_INVALID_ARG;
    const int init_byte = (ad.agg_op == TQEX_GAGG_OP_BIT_AND) ? 0xFF : 0x00;
    DeviceBuf d_seen;
    DeviceBuf d_any_null;
    if (!d_seen.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker) ||
        !d_any_null.Alloc(sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_seen.ptr, 0,
                               static_cast<size_t>(out_groups) * sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_any_null.ptr, 0, sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    const uint32_t rgrid =
        std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));

    if (ad.val_col.dtype == TQEX_TCR_I128) {
        if (dst->dtype != TQEX_TCR_I128) return TQEX_GAGG_ERR_INVALID_ARG;
        DeviceBuf d_lo;
        DeviceBuf d_hi;
        if (!d_lo.Alloc(static_cast<size_t>(out_groups) * sizeof(uint64_t), &tracker) ||
            !d_hi.Alloc(static_cast<size_t>(out_groups) * sizeof(uint64_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        if (HipFail(hipMemsetAsync(d_lo.ptr, init_byte,
                                   static_cast<size_t>(out_groups) * sizeof(uint64_t), stream)) ||
            HipFail(hipMemsetAsync(d_hi.ptr, init_byte,
                                   static_cast<size_t>(out_groups) * sizeof(uint64_t), stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        if (num_rows > 0ULL) {
            ExtBitAgg128Kernel<<<rgrid, kBlockThreads, 0, stream>>>(
                ad.val_col, d_global_filter, ad.has_filter ? ad.filter_bits : nullptr,
                d_row_gids_or_null, num_rows, ad.agg_op, d_lo.As<uint64_t>(), d_hi.As<uint64_t>(),
                d_seen.As<uint32_t>());
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        ExtFinalizeBitAgg128Kernel<<<ggrid, kBlockThreads, 0, stream>>>(
            d_lo.As<uint64_t>(), d_hi.As<uint64_t>(), d_seen.As<uint32_t>(), out_groups,
            static_cast<TqexTcrI128 *>(dst->data), dst->valid_bits, d_any_null.As<uint32_t>());
    } else {
        DeviceBuf d_acc;
        if (!d_acc.Alloc(static_cast<size_t>(out_groups) * sizeof(uint64_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        if (HipFail(hipMemsetAsync(d_acc.ptr, init_byte,
                                   static_cast<size_t>(out_groups) * sizeof(uint64_t), stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        if (num_rows > 0ULL) {
            ExtBitAgg64Kernel<<<rgrid, kBlockThreads, 0, stream>>>(
                ad.val_col, d_global_filter, ad.has_filter ? ad.filter_bits : nullptr,
                d_row_gids_or_null, num_rows, ad.agg_op, d_acc.As<uint64_t>(),
                d_seen.As<uint32_t>());
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        ExtFinalizeBitAgg64Kernel<<<ggrid, kBlockThreads, 0, stream>>>(
            d_acc.As<uint64_t>(), d_seen.As<uint32_t>(), out_groups, dst->data, dst->dtype,
            dst->valid_bits, d_any_null.As<uint32_t>());
    }

    uint32_t h_null = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, d_any_null.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        !SyncExtStream(stream)) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&h_null, h_meta, sizeof(uint32_t));
    dst->row_count = out_groups;
    dst->has_nulls = (h_null != 0u) ? 1u : 0u;
    return TQEX_GAGG_OK;
}

int32_t EvalSumAvgDistinctAgg(hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &ad,
                              const uint64_t *d_global_filter, const uint32_t *d_row_gids_or_null,
                              uint64_t num_rows, uint64_t out_groups, TqexTcrColumnView *dst,
                              ScratchBudgetTracker &tracker) {
    if (!dst->data) return TQEX_GAGG_ERR_INVALID_ARG;
    if (num_rows == 0ULL) {
        return WriteAllNullColumn(stream, h_meta, out_groups, dst, tracker);
    }

    const bool is_avg = (ad.agg_op == TQEX_GAGG_OP_AVG_DISTINCT);
    const bool is_float = IsFloatDType(ad.val_col.dtype);
    const bool is_i128 = (ad.val_col.dtype == TQEX_TCR_I128);
    const uint32_t rgrid =
        std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));

    DeviceBuf d_cnt_dev;
    if (!d_cnt_dev.Alloc(sizeof(uint32_t), &tracker) ||
        HipFail(hipMemsetAsync(d_cnt_dev.ptr, 0, sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }

    DeviceBuf d_sorted_gids;
    DeviceBuf d_sorted_keys;
    DeviceBuf d_sorted_rows;
    uint32_t vcnt = 0u;

    if (!is_i128) {
        DeviceBuf d_in_gids;
        DeviceBuf d_in_keys;
        if (!d_in_gids.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker) ||
            !d_in_keys.Alloc(static_cast<size_t>(num_rows) * sizeof(uint64_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        ExtCompactValidRows64Kernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, d_global_filter, ad.has_filter ? ad.filter_bits : nullptr,
            d_row_gids_or_null, num_rows, d_in_gids.As<uint32_t>(), d_in_keys.As<uint64_t>(),
            d_cnt_dev.As<uint32_t>());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_meta, d_cnt_dev.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            !SyncExtStream(stream)) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(&vcnt, h_meta, sizeof(uint32_t));
        if (vcnt == 0u) return WriteAllNullColumn(stream, h_meta, out_groups, dst, tracker);
        const int32_t src = SortPairsByGidAndKey64(
            stream, vcnt, out_groups, d_in_gids.As<uint32_t>(), d_in_keys.As<uint64_t>(),
            d_sorted_gids, d_sorted_keys, tracker);
        if (src != TQEX_GAGG_OK) return src;
    } else {
        DeviceBuf d_in_gids;
        DeviceBuf d_in_rows;
        if (!d_in_gids.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker) ||
            !d_in_rows.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        ExtCompactValidRowsIdKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, d_global_filter, ad.has_filter ? ad.filter_bits : nullptr,
            d_row_gids_or_null, num_rows, d_in_gids.As<uint32_t>(), d_in_rows.As<uint32_t>(),
            d_cnt_dev.As<uint32_t>());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_meta, d_cnt_dev.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            !SyncExtStream(stream)) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(&vcnt, h_meta, sizeof(uint32_t));
        if (vcnt == 0u) return WriteAllNullColumn(stream, h_meta, out_groups, dst, tracker);
        const int32_t src = SortRowsByGidAndI128(
            stream, ad.val_col, vcnt, out_groups, d_in_gids.As<uint32_t>(),
            d_in_rows.As<uint32_t>(), d_sorted_gids, d_sorted_rows, tracker);
        if (src != TQEX_GAGG_OK) return src;
    }

    DeviceBuf d_lo;
    DeviceBuf d_hi;
    DeviceBuf d_ext;
    DeviceBuf d_fsum;
    DeviceBuf d_gcnt;
    DeviceBuf d_flags;
    if (!d_gcnt.Alloc(static_cast<size_t>(out_groups) * sizeof(uint64_t), &tracker) ||
        !d_flags.Alloc(sizeof(uint32_t) * 2u, &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    if (is_float) {
        if (!d_fsum.Alloc(static_cast<size_t>(out_groups) * sizeof(double), &tracker) ||
            HipFail(hipMemsetAsync(d_fsum.ptr, 0,
                                   static_cast<size_t>(out_groups) * sizeof(double), stream))) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
    } else {
        if (!d_lo.Alloc(static_cast<size_t>(out_groups) * sizeof(uint64_t), &tracker) ||
            !d_hi.Alloc(static_cast<size_t>(out_groups) * sizeof(uint64_t), &tracker) ||
            !d_ext.Alloc(static_cast<size_t>(out_groups) * sizeof(uint64_t), &tracker) ||
            HipFail(hipMemsetAsync(d_lo.ptr, 0,
                                   static_cast<size_t>(out_groups) * sizeof(uint64_t), stream)) ||
            HipFail(hipMemsetAsync(d_hi.ptr, 0,
                                   static_cast<size_t>(out_groups) * sizeof(uint64_t), stream)) ||
            HipFail(hipMemsetAsync(d_ext.ptr, 0,
                                   static_cast<size_t>(out_groups) * sizeof(uint64_t), stream))) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
    }
    if (HipFail(hipMemsetAsync(d_gcnt.ptr, 0,
                               static_cast<size_t>(out_groups) * sizeof(uint64_t), stream)) ||
        HipFail(hipMemsetAsync(d_flags.ptr, 0, sizeof(uint32_t) * 2u, stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    const uint32_t vgrid = std::max<uint32_t>(1u, GridBlocksFor(vcnt));
    const uint32_t *d_sg = (out_groups > 1ULL) ? d_sorted_gids.As<uint32_t>() : nullptr;
    if (!is_i128) {
        ExtAccumDistinctSorted64Kernel<<<vgrid, kBlockThreads, 0, stream>>>(
            d_sg, d_sorted_keys.As<uint64_t>(), vcnt, ad.val_col.dtype, is_float ? 1u : 0u,
            d_lo.As<uint64_t>(), d_hi.As<uint64_t>(), d_ext.As<uint64_t>(), d_fsum.As<double>(),
            d_gcnt.As<uint64_t>());
    } else {
        ExtAccumDistinctSorted128Kernel<<<vgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, d_sg, d_sorted_rows.As<uint32_t>(), vcnt, d_lo.As<uint64_t>(),
            d_hi.As<uint64_t>(), d_ext.As<uint64_t>(), d_gcnt.As<uint64_t>());
    }
    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    auto *fl = d_flags.As<uint32_t>();
    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
    ExtFinalizeSumAvgDistinctKernel<<<ggrid, kBlockThreads, 0, stream>>>(
        out_groups, is_avg ? 1u : 0u, is_float ? 1u : 0u, d_lo.As<uint64_t>(), d_hi.As<uint64_t>(),
        d_ext.As<uint64_t>(), d_fsum.As<double>(), d_gcnt.As<uint64_t>(), dst->data, dst->dtype,
        dst->valid_bits, &fl[0], &fl[1]);
    uint32_t h_fl[2] = {0u, 0u};
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, fl, sizeof(h_fl), hipMemcpyDeviceToHost, stream)) ||
        !SyncExtStream(stream)) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(h_fl, h_meta, sizeof(h_fl));
    if (h_fl[1] != 0u) return TQEX_GAGG_ERR_OVERFLOW;
    dst->row_count = out_groups;
    dst->has_nulls = (h_fl[0] != 0u) ? 1u : 0u;
    return TQEX_GAGG_OK;
}

int32_t EvalQuantileAgg(hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &ad,
                        const TqexGroupAggExtSpec &ext, const uint64_t *d_global_filter,
                        const uint32_t *d_row_gids_or_null, uint64_t num_rows, uint64_t out_groups,
                        TqexTcrColumnView *dst, ScratchBudgetTracker &tracker) {
    const bool is_cont = (ad.agg_op == TQEX_GAGG_OP_QUANTILE_CONT);
    const bool is_varchar = (ad.val_col.dtype == TQEX_TCR_VARCHAR);
    const bool is_i128 = (ad.val_col.dtype == TQEX_TCR_I128);
    if (!is_varchar && !dst->data) return TQEX_GAGG_ERR_INVALID_ARG;
    if (num_rows == 0ULL) {
        return WriteAllNullColumn(stream, h_meta, out_groups, dst, tracker);
    }

    const uint32_t rgrid =
        std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
    DeviceBuf d_cnt_dev;
    if (!d_cnt_dev.Alloc(sizeof(uint32_t), &tracker) ||
        HipFail(hipMemsetAsync(d_cnt_dev.ptr, 0, sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }

    DeviceBuf d_sorted_gids;
    DeviceBuf d_sorted_keys;
    DeviceBuf d_sorted_rows;
    uint32_t vcnt = 0u;

    if (!is_i128 && !is_varchar) {
        DeviceBuf d_in_gids;
        DeviceBuf d_in_keys;
        if (!d_in_gids.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker) ||
            !d_in_keys.Alloc(static_cast<size_t>(num_rows) * sizeof(uint64_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        ExtCompactValidRows64Kernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, d_global_filter, ad.has_filter ? ad.filter_bits : nullptr,
            d_row_gids_or_null, num_rows, d_in_gids.As<uint32_t>(), d_in_keys.As<uint64_t>(),
            d_cnt_dev.As<uint32_t>());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_meta, d_cnt_dev.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            !SyncExtStream(stream)) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(&vcnt, h_meta, sizeof(uint32_t));
        if (vcnt == 0u) return WriteAllNullColumn(stream, h_meta, out_groups, dst, tracker);
        const int32_t src = SortPairsByGidAndKey64(
            stream, vcnt, out_groups, d_in_gids.As<uint32_t>(), d_in_keys.As<uint64_t>(),
            d_sorted_gids, d_sorted_keys, tracker);
        if (src != TQEX_GAGG_OK) return src;
    } else {
        DeviceBuf d_in_gids;
        DeviceBuf d_in_rows;
        if (!d_in_gids.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker) ||
            !d_in_rows.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        ExtCompactValidRowsIdKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, d_global_filter, ad.has_filter ? ad.filter_bits : nullptr,
            d_row_gids_or_null, num_rows, d_in_gids.As<uint32_t>(), d_in_rows.As<uint32_t>(),
            d_cnt_dev.As<uint32_t>());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_meta, d_cnt_dev.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            !SyncExtStream(stream)) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(&vcnt, h_meta, sizeof(uint32_t));
        if (vcnt == 0u) return WriteAllNullColumn(stream, h_meta, out_groups, dst, tracker);
        if (is_i128) {
            const int32_t src = SortRowsByGidAndI128(
                stream, ad.val_col, vcnt, out_groups, d_in_gids.As<uint32_t>(),
                d_in_rows.As<uint32_t>(), d_sorted_gids, d_sorted_rows, tracker);
            if (src != TQEX_GAGG_OK) return src;
        } else {
            const int32_t src = SortRowsByGidAndVarchar(
                stream, ad.val_col, vcnt, d_in_gids.As<uint32_t>(), d_in_rows.As<uint32_t>(),
                d_sorted_gids, d_sorted_rows, tracker);
            if (src != TQEX_GAGG_OK) return src;
        }
    }

    DeviceBuf d_grp_start;
    DeviceBuf d_grp_end;
    if (out_groups > 1ULL) {
        if (!d_grp_start.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker) ||
            !d_grp_end.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker) ||
            HipFail(hipMemsetAsync(d_grp_start.ptr, 0,
                                   static_cast<size_t>(out_groups) * sizeof(uint32_t), stream)) ||
            HipFail(hipMemsetAsync(d_grp_end.ptr, 0,
                                   static_cast<size_t>(out_groups) * sizeof(uint32_t), stream))) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        ExtFindGroupRangesKernel<<<std::max<uint32_t>(1u, GridBlocksFor(vcnt)), kBlockThreads, 0,
                                   stream>>>(
            d_sorted_gids.As<uint32_t>(), vcnt, d_grp_start.As<uint32_t>(),
            d_grp_end.As<uint32_t>());
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
    const uint32_t *d_gs = (out_groups > 1ULL) ? d_grp_start.As<uint32_t>() : nullptr;
    const uint32_t *d_ge = (out_groups > 1ULL) ? d_grp_end.As<uint32_t>() : nullptr;

    if (is_varchar) {
        DeviceBuf d_pick_rows;
        if (!d_pick_rows.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        ExtSelectQuantileVarcharRowKernel<<<ggrid, kBlockThreads, 0, stream>>>(
            d_sorted_rows.As<uint32_t>(), d_gs, d_ge, vcnt, out_groups, ext.quantile_q,
            ext.quantile_desc, d_pick_rows.As<uint32_t>());
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        return GatherSingleColumnByRowIds(stream, h_meta, ad.val_col, d_pick_rows.As<uint32_t>(),
                                          out_groups, dst, tracker);
    }

    DeviceBuf d_any_null;
    if (!d_any_null.Alloc(sizeof(uint32_t), &tracker) ||
        HipFail(hipMemsetAsync(d_any_null.ptr, 0, sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    if (is_i128) {
        ExtFinalizeQuantile128Kernel<<<ggrid, kBlockThreads, 0, stream>>>(
            ad.val_col, d_sorted_rows.As<uint32_t>(), d_gs, d_ge, vcnt, out_groups,
            is_cont ? 1u : 0u, ext.quantile_q, ext.quantile_desc, dst->data, dst->dtype,
            dst->valid_bits, d_any_null.As<uint32_t>());
    } else {
        ExtFinalizeQuantile64Kernel<<<ggrid, kBlockThreads, 0, stream>>>(
            d_sorted_keys.As<uint64_t>(), d_gs, d_ge, vcnt, out_groups, ad.val_col.dtype,
            is_cont ? 1u : 0u, ext.quantile_q, ext.quantile_desc, dst->data, dst->dtype,
            dst->valid_bits, d_any_null.As<uint32_t>());
    }
    uint32_t h_null = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, d_any_null.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        !SyncExtStream(stream)) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&h_null, h_meta, sizeof(uint32_t));
    dst->row_count = out_groups;
    dst->has_nulls = (h_null != 0u) ? 1u : 0u;
    return TQEX_GAGG_OK;
}

} // namespace
} // namespace tqex_gagg

// ---------------------------------------------------------------------------
// Public C ABI Entrypoint: tqex_grouped_agg_v2_eval_ext_v1
// ---------------------------------------------------------------------------

extern "C" int32_t tqex_grouped_agg_v2_eval_ext_v1(const TqexTcrTableDesc *input_table,
                                                   const TqexGroupAggPlanDesc *plan,
                                                   const TqexGroupAggExtSpec *ext_specs_or_null,
                                                   TqexGroupAggResultDesc *result_inout,
                                                   int32_t device_id) {
    using namespace tqex_gagg;
    if (!input_table || !plan || !result_inout) return TQEX_GAGG_ERR_INVALID_ARG;
    if (plan->num_keys > TQEX_GROUPED_AGG_MAX_KEYS || plan->num_aggs == 0u ||
        plan->num_aggs > TQEX_GROUPED_AGG_MAX_AGGS) {
        return TQEX_GAGG_ERR_INVALID_ARG;
    }
    if (plan->num_keys > 0u && !plan->keys) return TQEX_GAGG_ERR_INVALID_ARG;
    if (!plan->aggs || !result_inout->out_agg_cols) return TQEX_GAGG_ERR_INVALID_ARG;
    if (input_table->num_cols > 0u && !input_table->cols) return TQEX_GAGG_ERR_INVALID_ARG;
    if (input_table->row_count >= static_cast<uint64_t>(kEmptyRowId)) return TQEX_GAGG_ERR_OVERFLOW;
    if (plan->variant_hint < TQEX_GAGG_VARIANT_AUTO ||
        plan->variant_hint > TQEX_GAGG_VARIANT_A8_UNORDERED_LIMIT) {
        return TQEX_GAGG_ERR_INVALID_ARG;
    }

    bool has_any_ext = false;
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const int32_t op = plan->aggs[a].agg_op;
        if (!IsValidExtAggOp(op)) return TQEX_GAGG_ERR_INVALID_ARG;
        if (IsExtendedAggOp(op)) has_any_ext = true;
    }

    // Fast pass-through to A0..A8 when no extended aggregate ops (12..22) are present.
    if (!has_any_ext) {
        return tqex_grouped_agg_v2_eval_v1(input_table, plan, result_inout, device_id);
    }

    // Mandatory fail-closed non-binary collation & extended-spec argument validation.
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        if (plan->keys[k].collation_is_non_binary != 0u) return TQEX_GAGG_ERR_NON_BINARY_COLLATION;
        if (plan->keys[k].is_expr != 0u && plan->keys[k].expr_program_or_null != nullptr &&
            plan->keys[k].expr_program_or_null->collation_is_non_binary != 0u) {
            return TQEX_GAGG_ERR_NON_BINARY_COLLATION;
        }
    }
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const TqexGroupAggSpec &as = plan->aggs[a];
        if (as.collation_is_non_binary != 0u) return TQEX_GAGG_ERR_NON_BINARY_COLLATION;
        if (as.has_expr_input != 0u && as.expr_input_or_null != nullptr &&
            as.expr_input_or_null->collation_is_non_binary != 0u) {
            return TQEX_GAGG_ERR_NON_BINARY_COLLATION;
        }
        if (as.has_filter_mask != 0u && as.d_filter_bitmask_or_null == nullptr &&
            input_table->row_count > 0ULL) {
            return TQEX_GAGG_ERR_INVALID_ARG;
        }
        if (as.val_transform > TQEX_GAGG_VAL_VARCHAR_OCTET_LEN) return TQEX_GAGG_ERR_INVALID_ARG;
        if (as.agg_op == TQEX_GAGG_OP_COUNT_STAR && as.val_transform != TQEX_GAGG_VAL_IDENTITY) {
            return TQEX_GAGG_ERR_INVALID_ARG;
        }
        if (IsExtendedAggOp(as.agg_op) && as.val_transform != TQEX_GAGG_VAL_IDENTITY) {
            return TQEX_GAGG_ERR_UNSUPPORTED;
        }
        if (as.agg_op == TQEX_GAGG_OP_ARG_MIN || as.agg_op == TQEX_GAGG_OP_ARG_MAX) {
            if (!ext_specs_or_null) return TQEX_GAGG_ERR_INVALID_ARG;
            const TqexGroupAggExtSpec &es = ext_specs_or_null[a];
            if (es.order_col_is_non_binary_collation != 0u) {
                return TQEX_GAGG_ERR_NON_BINARY_COLLATION;
            }
            if (es.order_col_idx >= input_table->num_cols) return TQEX_GAGG_ERR_INVALID_ARG;
        } else if (as.agg_op == TQEX_GAGG_OP_QUANTILE_CONT ||
                   as.agg_op == TQEX_GAGG_OP_QUANTILE_DISC) {
            if (!ext_specs_or_null) return TQEX_GAGG_ERR_INVALID_ARG;
            const TqexGroupAggExtSpec &es = ext_specs_or_null[a];
            if (es.order_col_is_non_binary_collation != 0u) {
                return TQEX_GAGG_ERR_NON_BINARY_COLLATION;
            }
            if (std::isnan(es.quantile_q) || es.quantile_q < 0.0 || es.quantile_q > 1.0) {
                return TQEX_GAGG_ERR_INVALID_ARG;
            }
        }
    }

    if (const int32_t drc = ValidateDevice(device_id); drc != TQEX_GAGG_OK) return drc;

    result_inout->out_num_groups = 0ULL;
    result_inout->executed_variant = TQEX_GAGG_VARIANT_AUTO;
    result_inout->spill_triggered = 0u;
    result_inout->partitions_processed = 0u;
    result_inout->peak_scratch_bytes = 0ULL;

    ScratchBudgetTracker tracker{};
    tracker.budget_bytes = plan->vram_budget_bytes;

    GaggResolvedContext ctx{};
    ctx.row_count = input_table->row_count;
    ctx.active_row_count = input_table->row_count;
    ctx.keys.num_keys = plan->num_keys;
    ctx.aggs.num_aggs = plan->num_aggs;
    ctx.aggs.global_filter = plan->d_global_filter_bitmask_or_null;

    std::vector<GaggFlexVarcharRef> h_flex;
    std::vector<const tqex_gpu_store_internal::GpuVarcharNativeCompCol *> h_vnative_ptrs;
    std::vector<uint8_t> h_need_eh;
    int32_t key_flex_idx[TQEX_GROUPED_AGG_MAX_KEYS];
    int32_t agg_flex_idx[TQEX_GROUPED_AGG_MAX_AGGS];
    int32_t ord_flex_idx[TQEX_GROUPED_AGG_MAX_AGGS];
    GaggDeviceCol ext_order_cols[TQEX_GROUPED_AGG_MAX_AGGS]{};
    for (uint32_t i = 0u; i < TQEX_GROUPED_AGG_MAX_KEYS; ++i) key_flex_idx[i] = -1;
    for (uint32_t i = 0u; i < TQEX_GROUPED_AGG_MAX_AGGS; ++i) {
        agg_flex_idx[i] = -1;
        ord_flex_idx[i] = -1;
    }

    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        const TqexGroupKeySpec &ks = plan->keys[k];
        if (ks.is_expr != 0u) {
            const int32_t rc = EvalExtExprToTempView(ks.expr_program_or_null, input_table,
                                                     device_id, ctx, tracker, ctx.key_views[k]);
            if (rc != TQEX_GAGG_OK) return rc;
            ctx.keys.cols[k] = MakeDeviceCol(ctx.key_views[k]);
        } else {
            if (ks.col_idx >= input_table->num_cols) return TQEX_GAGG_ERR_INVALID_ARG;
            ctx.key_views[k] = input_table->cols[ks.col_idx];
            const int32_t rc = ResolveExtColumnView(
                ctx.key_views[k], ctx.row_count, device_id, ctx, h_flex, h_vnative_ptrs, h_need_eh,
                /*need_ephemeral_hash=*/false, key_flex_idx[k], ctx.keys.cols[k]);
            if (rc != TQEX_GAGG_OK) return rc;
        }
    }

    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const TqexGroupAggSpec &as = plan->aggs[a];
        GaggAggDesc &ad = ctx.aggs.aggs[a];
        ad = GaggAggDesc{};
        ad.agg_op = as.agg_op;
        ad.distinct_tier_hint = as.distinct_tier_hint;
        ad.val_transform = as.val_transform;
        ad.has_filter = (as.has_filter_mask != 0u && as.d_filter_bitmask_or_null != nullptr) ? 1u : 0u;
        ad.filter_bits = ad.has_filter ? as.d_filter_bitmask_or_null : nullptr;

        if (as.agg_op != TQEX_GAGG_OP_COUNT_STAR) {
            if (as.has_expr_input != 0u) {
                const int32_t rc = EvalExtExprToTempView(as.expr_input_or_null, input_table,
                                                         device_id, ctx, tracker, ctx.agg_views[a]);
                if (rc != TQEX_GAGG_OK) return rc;
                ad.val_col = MakeDeviceCol(ctx.agg_views[a]);
            } else {
                if (as.value_col_idx >= input_table->num_cols) return TQEX_GAGG_ERR_INVALID_ARG;
                ctx.agg_views[a] = input_table->cols[as.value_col_idx];
                const int32_t rc = ResolveExtColumnView(
                    ctx.agg_views[a], ctx.row_count, device_id, ctx, h_flex, h_vnative_ptrs,
                    h_need_eh, /*need_ephemeral_hash=*/false, agg_flex_idx[a], ad.val_col);
                if (rc != TQEX_GAGG_OK) return rc;
                if (agg_flex_idx[a] >= 0) {
                    ad.host_vnative = h_vnative_ptrs[static_cast<size_t>(agg_flex_idx[a])];
                }
            }
            if (as.val_transform != TQEX_GAGG_VAL_IDENTITY) {
                if (ad.val_col.dtype != TQEX_TCR_VARCHAR) return TQEX_GAGG_ERR_INVALID_ARG;
                ad.val_col.val_transform = as.val_transform;
            }
            // Per-op dtype compatibility checks.
            const int32_t vdt = ad.val_col.dtype;
            switch (as.agg_op) {
            case TQEX_GAGG_OP_SUM_I128:
            case TQEX_GAGG_OP_SUM_F64:
            case TQEX_GAGG_OP_AVG:
            case TQEX_GAGG_OP_VAR_SAMP:
            case TQEX_GAGG_OP_VAR_POP:
            case TQEX_GAGG_OP_STDDEV_SAMP:
            case TQEX_GAGG_OP_STDDEV_POP:
                if (vdt == TQEX_TCR_VARCHAR && ad.val_transform == TQEX_GAGG_VAL_IDENTITY) {
                    return TQEX_GAGG_ERR_UNSUPPORTED;
                }
                if (as.agg_op == TQEX_GAGG_OP_AVG &&
                    (IsIntegerDType(vdt) || vdt == TQEX_TCR_I128 || vdt == TQEX_TCR_BOOL ||
                     ad.val_transform != TQEX_GAGG_VAL_IDENTITY)) {
                    ad.is_int_avg = 1u;
                }
                break;
            case TQEX_GAGG_OP_ARG_MIN:
            case TQEX_GAGG_OP_ARG_MAX: {
                const TqexTcrColumnView &ov = input_table->cols[ext_specs_or_null[a].order_col_idx];
                const int32_t orc = ResolveExtColumnView(
                    ov, ctx.row_count, device_id, ctx, h_flex, h_vnative_ptrs, h_need_eh,
                    /*need_ephemeral_hash=*/false, ord_flex_idx[a], ext_order_cols[a]);
                if (orc != TQEX_GAGG_OK) return orc;
                break;
            }
            case TQEX_GAGG_OP_BOOL_AND:
            case TQEX_GAGG_OP_BOOL_OR:
                if (vdt != TQEX_TCR_BOOL && !IsBitwiseIntDType(vdt)) {
                    return TQEX_GAGG_ERR_UNSUPPORTED;
                }
                break;
            case TQEX_GAGG_OP_BIT_AND:
            case TQEX_GAGG_OP_BIT_OR:
            case TQEX_GAGG_OP_BIT_XOR:
                if (!IsBitwiseIntDType(vdt)) return TQEX_GAGG_ERR_UNSUPPORTED;
                break;
            case TQEX_GAGG_OP_SUM_DISTINCT:
            case TQEX_GAGG_OP_AVG_DISTINCT:
                if (!IsNumericFixedDType(vdt)) return TQEX_GAGG_ERR_UNSUPPORTED;
                break;
            case TQEX_GAGG_OP_QUANTILE_CONT:
                if (!IsNumericFixedDType(vdt) || vdt == TQEX_TCR_BOOL) {
                    return TQEX_GAGG_ERR_UNSUPPORTED;
                }
                break;
            case TQEX_GAGG_OP_QUANTILE_DISC:
                if (!IsNumericFixedDType(vdt) && vdt != TQEX_TCR_VARCHAR) {
                    return TQEX_GAGG_ERR_UNSUPPORTED;
                }
                break;
            default:
                break;
            }
        }
    }

    if (!h_flex.empty()) {
        DeviceBuf flex_buf;
        const size_t nbytes = h_flex.size() * sizeof(GaggFlexVarcharRef);
        if (!flex_buf.Alloc(nbytes, &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
        if (!StageH2DAsync(flex_buf.ptr, h_flex.data(), nbytes, nullptr)) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        ctx.pending_default_stream_work = true;
        const auto *d_base = flex_buf.As<GaggFlexVarcharRef>();
        for (uint32_t k = 0u; k < plan->num_keys; ++k) {
            if (key_flex_idx[k] >= 0) ctx.keys.cols[k].d_flex = d_base + key_flex_idx[k];
        }
        for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
            if (agg_flex_idx[a] >= 0) ctx.aggs.aggs[a].val_col.d_flex = d_base + agg_flex_idx[a];
            if (ord_flex_idx[a] >= 0) ext_order_cols[a].d_flex = d_base + ord_flex_idx[a];
        }
        ctx.owned_expr_bufs.push_back(std::move(flex_buf));
    }

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 4096u,
                                                   device_id);
    if (!sc || !sc.Ensure(4096u, 4096u, device_id)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    uint8_t *h_meta = sc.h_meta();
    if (!fence.Wait(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    ctx.pending_default_stream_work = false;

    const uint64_t num_rows = ctx.row_count;
    uint64_t out_groups = 0ULL;
    int32_t executed_variant = TQEX_GAGG_VARIANT_A0_TREE_RLE;
    DeviceBuf d_row_gids;
    DeviceBuf d_rep_rows;

    if (plan->num_keys == 0u) {
        if (result_inout->capacity_groups < 1ULL) {
            result_inout->out_num_groups = 1ULL;
            return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;
        }
        out_groups = 1ULL;
        executed_variant = TQEX_GAGG_VARIANT_A0_TREE_RLE;
        if (result_inout->d_rep_row_ids_out != nullptr) {
            if (HipFail(hipMemsetAsync(result_inout->d_rep_row_ids_out, 0xFF, sizeof(uint32_t),
                                       stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
        }
    } else {
        executed_variant = TQEX_GAGG_VARIANT_A4_GLOBAL_HASH;
        if (num_rows == 0ULL) {
            const int32_t erc = FinalizeEmptyResult(stream, ctx, executed_variant, result_inout);
            result_inout->peak_scratch_bytes = tracker.peak_bytes;
            return erc;
        }

        const uint64_t est_ndv = (plan->ndv_hint > 0ULL)
                                     ? std::min<uint64_t>(plan->ndv_hint, num_rows)
                                     : std::min<uint64_t>(num_rows, 65536ULL);
        uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, est_ndv * 2ULL));
        const uint64_t max_ht = NextPow2(std::max<uint64_t>(128ULL, num_rows * 4ULL));
        bool is_pair32 = false;
        bool use_inline64 = CanUseInlineFixed64Key(ctx.keys, is_pair32);

        DeviceBuf d_row_slots;
        if (!d_row_slots.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        auto *d_flags = reinterpret_cast<uint32_t *>(sc.d_base());

        DeviceBuf d_entries;
        DeviceBuf d_inline_keys;
        DeviceBuf d_inline_rep;
        uint32_t found_groups = 0u;
        const uint32_t igrid =
            std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));

        for (;;) {
            if (use_inline64 && ht_cap >= 0xFFFFFFFFULL) use_inline64 = false;
            if (use_inline64) {
                if (!d_inline_keys.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker) ||
                    !d_inline_rep.Alloc(static_cast<size_t>(ht_cap + 1ULL) * sizeof(uint32_t),
                                        &tracker)) {
                    d_inline_keys.Reset();
                    d_inline_rep.Reset();
                    use_inline64 = false;
                }
            }
            if (!use_inline64) {
                if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker)) {
                    return TQEX_GAGG_ERR_DEVICE_ALLOC;
                }
            }
            const uint64_t max_probe =
                (ht_cap >= max_ht) ? ht_cap : std::min<uint64_t>(ht_cap, 256ULL);

            if (use_inline64) {
                if (HipFail(hipMemsetAsync(d_inline_keys.ptr, 0xFF,
                                           static_cast<size_t>(ht_cap) * sizeof(uint64_t),
                                           stream)) ||
                    HipFail(hipMemsetAsync(d_inline_rep.As<uint32_t>() + ht_cap, 0xFF,
                                           sizeof(uint32_t), stream)) ||
                    HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream))) {
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
                if (is_pair32) {
                    ExtInsertInline64Kernel<true><<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, ctx.aggs.global_filter, num_rows, d_inline_keys.As<uint64_t>(),
                        d_inline_rep.As<uint32_t>(), ht_cap, max_probe, d_row_slots.As<uint32_t>(),
                        &d_flags[0]);
                } else {
                    ExtInsertInline64Kernel<false><<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, ctx.aggs.global_filter, num_rows, d_inline_keys.As<uint64_t>(),
                        d_inline_rep.As<uint32_t>(), ht_cap, max_probe, d_row_slots.As<uint32_t>(),
                        &d_flags[0]);
                }
                ExtCountInline64Kernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                         kBlockThreads, 0, stream>>>(
                    d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), ht_cap, &d_flags[1]);
            } else {
                if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                           static_cast<size_t>(ht_cap) * sizeof(uint64_t),
                                           stream)) ||
                    HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream))) {
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
                ExtInsertGenericKernel<<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, ctx.aggs.global_filter, num_rows, d_entries.As<uint64_t>(),
                    ht_cap - 1ULL, max_probe, d_row_slots.As<uint32_t>(), &d_flags[0]);
                ExtCountGenericKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                        kBlockThreads, 0, stream>>>(
                    d_entries.As<uint64_t>(), ht_cap, &d_flags[1]);
            }

            uint32_t h_f[2] = {0u, 0u};
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_meta, d_flags, sizeof(h_f), hipMemcpyDeviceToHost,
                                       stream)) ||
                !SyncExtStream(stream)) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            std::memcpy(h_f, h_meta, sizeof(h_f));
            if (h_f[0] != 0u) {
                d_entries.Reset();
                d_inline_keys.Reset();
                d_inline_rep.Reset();
                const uint64_t grow_shift =
                    (ht_cap * 4ULL <= max_ht && ht_cap < num_rows) ? 2u : 1u;
                ht_cap <<= grow_shift;
                if (ht_cap > max_ht) return TQEX_GAGG_ERR_OVERFLOW;
                continue;
            }
            found_groups = h_f[1];
            break;
        }

        if (found_groups == 0u) {
            const int32_t erc = FinalizeEmptyResult(stream, ctx, executed_variant, result_inout);
            result_inout->peak_scratch_bytes = tracker.peak_bytes;
            return erc;
        }
        out_groups = static_cast<uint64_t>(found_groups);
        if (out_groups > result_inout->capacity_groups) {
            result_inout->out_num_groups = out_groups;
            return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;
        }

        const size_t sg_count = static_cast<size_t>(use_inline64 ? (ht_cap + 1ULL) : ht_cap);
        DeviceBuf d_slot_gid;
        if (!d_slot_gid.Alloc(sg_count * sizeof(uint32_t), &tracker) ||
            !d_rep_rows.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        if (use_inline64) {
            ExtCompactInline64Kernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)), kBlockThreads,
                                       0, stream>>>(
                d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), ht_cap,
                d_slot_gid.As<uint32_t>(), d_rep_rows.As<uint32_t>(), &d_flags[1]);
        } else {
            ExtCompactGenericKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)), kBlockThreads,
                                      0, stream>>>(
                d_entries.As<uint64_t>(), ht_cap, d_slot_gid.As<uint32_t>(),
                d_rep_rows.As<uint32_t>(), &d_flags[1]);
        }
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

        ExtMapSlotsToGidsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(num_rows)), kBlockThreads, 0,
                                  stream>>>(
            d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), num_rows,
            d_row_slots.As<uint32_t>());
        if (HipFail(hipGetLastError()) || !SyncExtStream(stream)) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        // Release hash table before per-aggregate sort/dedup scratch allocations.
        d_entries.Reset();
        d_inline_keys.Reset();
        d_inline_rep.Reset();
        d_slot_gid.Reset();
        d_row_gids = std::move(d_row_slots);

        if (result_inout->d_rep_row_ids_out != nullptr) {
            if (HipFail(hipMemcpyAsync(result_inout->d_rep_row_ids_out, d_rep_rows.ptr,
                                       static_cast<size_t>(out_groups) * sizeof(uint32_t),
                                       hipMemcpyDeviceToDevice, stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
        }
        if (result_inout->out_key_cols != nullptr) {
            for (uint32_t k = 0u; k < plan->num_keys; ++k) {
                const int32_t krc = GatherSingleColumnByRowIds(
                    stream, h_meta, ctx.keys.cols[k], d_rep_rows.As<uint32_t>(), out_groups,
                    &result_inout->out_key_cols[k], tracker);
                if (krc != TQEX_GAGG_OK) return krc;
            }
        }
    }

    const uint32_t *d_gids_ptr = (plan->num_keys > 0u) ? d_row_gids.As<uint32_t>() : nullptr;
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const GaggAggDesc &ad = ctx.aggs.aggs[a];
        TqexTcrColumnView *dst = &result_inout->out_agg_cols[a];
        int32_t arc = TQEX_GAGG_ERR_UNSUPPORTED;
        switch (ad.agg_op) {
        case TQEX_GAGG_OP_COUNT_STAR:
        case TQEX_GAGG_OP_COUNT:
        case TQEX_GAGG_OP_SUM_I128:
        case TQEX_GAGG_OP_SUM_F64:
        case TQEX_GAGG_OP_AVG:
        case TQEX_GAGG_OP_MIN:
        case TQEX_GAGG_OP_MAX:
        case TQEX_GAGG_OP_COUNT_DISTINCT:
        case TQEX_GAGG_OP_VAR_SAMP:
        case TQEX_GAGG_OP_VAR_POP:
        case TQEX_GAGG_OP_STDDEV_SAMP:
        case TQEX_GAGG_OP_STDDEV_POP:
            arc = EvalStandardAggExt(stream, h_meta, ad, ctx.aggs.global_filter, d_gids_ptr,
                                     num_rows, out_groups, dst, tracker);
            break;
        case TQEX_GAGG_OP_ARG_MIN:
        case TQEX_GAGG_OP_ARG_MAX:
            arc = EvalArgMinMaxAgg(stream, h_meta, ad, ext_order_cols[a], ctx.aggs.global_filter,
                                   d_gids_ptr, num_rows, out_groups, dst, tracker);
            break;
        case TQEX_GAGG_OP_BOOL_AND:
        case TQEX_GAGG_OP_BOOL_OR:
            arc = EvalBoolAgg(stream, h_meta, ad, ctx.aggs.global_filter, d_gids_ptr, num_rows,
                              out_groups, dst, tracker);
            break;
        case TQEX_GAGG_OP_BIT_AND:
        case TQEX_GAGG_OP_BIT_OR:
        case TQEX_GAGG_OP_BIT_XOR:
            arc = EvalBitAgg(stream, h_meta, ad, ctx.aggs.global_filter, d_gids_ptr, num_rows,
                             out_groups, dst, tracker);
            break;
        case TQEX_GAGG_OP_SUM_DISTINCT:
        case TQEX_GAGG_OP_AVG_DISTINCT:
            arc = EvalSumAvgDistinctAgg(stream, h_meta, ad, ctx.aggs.global_filter, d_gids_ptr,
                                        num_rows, out_groups, dst, tracker);
            break;
        case TQEX_GAGG_OP_QUANTILE_CONT:
        case TQEX_GAGG_OP_QUANTILE_DISC:
            arc = EvalQuantileAgg(stream, h_meta, ad, ext_specs_or_null[a], ctx.aggs.global_filter,
                                  d_gids_ptr, num_rows, out_groups, dst, tracker);
            break;
        default:
            arc = TQEX_GAGG_ERR_INVALID_ARG;
            break;
        }
        if (arc != TQEX_GAGG_OK) return arc;
    }

    if (!SyncExtStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    result_inout->out_num_groups = out_groups;
    result_inout->executed_variant = executed_variant;
    result_inout->spill_triggered = 0u;
    result_inout->partitions_processed = 0u;
    result_inout->peak_scratch_bytes = tracker.peak_bytes;
    return TQEX_GAGG_OK;
}
