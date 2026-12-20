// SPDX-License-Identifier: Apache-2.0
// Shared integer and bit reductions in the extended aggregation engine.
#pragma once

#include "ops/agg/grouped_agg_internal.hpp"
#include "ops/agg/grouped_agg_bivariate.hpp"

namespace tenzza::agg {
namespace {

__device__ inline void WriteRawBitsIntDst(void *dst, int32_t dtype, uint64_t idx, uint64_t bits) {
    switch (dtype) {
    case TENZZA_DTYPE_I8:   static_cast<int8_t *>(dst)[idx] = static_cast<int8_t>(static_cast<uint8_t>(bits)); break;
    case TENZZA_DTYPE_I16:  static_cast<int16_t *>(dst)[idx] = static_cast<int16_t>(static_cast<uint16_t>(bits)); break;
    case TENZZA_DTYPE_I32:  static_cast<int32_t *>(dst)[idx] = static_cast<int32_t>(static_cast<uint32_t>(bits)); break;
    case TENZZA_DTYPE_I64:  static_cast<int64_t *>(dst)[idx] = static_cast<int64_t>(bits); break;
    case TENZZA_DTYPE_U8:   static_cast<uint8_t *>(dst)[idx] = static_cast<uint8_t>(bits); break;
    case TENZZA_DTYPE_U16:  static_cast<uint16_t *>(dst)[idx] = static_cast<uint16_t>(bits); break;
    case TENZZA_DTYPE_U32:  static_cast<uint32_t *>(dst)[idx] = static_cast<uint32_t>(bits); break;
    case TENZZA_DTYPE_U64:  static_cast<uint64_t *>(dst)[idx] = bits; break;
    case TENZZA_DTYPE_BOOL: static_cast<uint8_t *>(dst)[idx] = (bits != 0ULL) ? 1u : 0u; break;
    default: break;
    }
}

// A fixed staging slot is sufficient for all partial sums. Input cardinality
// is below 2^32 and the largest admitted source magnitude is below 2^64.
// Wider SUM/AVG inputs stay on the checked 192-bit per-row path.
inline bool CanReduceScalarIntegral(const GaggAggDesc &ad) {
    if (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR) return true;
    if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY || ad.val_col.is_flex_varchar) return false;
    if (ad.agg_op == TENZZA_AGG_OP_COUNT) return true;
    return (IsIntegerDType(ad.val_col.dtype) || ad.val_col.dtype == TENZZA_DTYPE_BOOL) &&
           (ad.agg_op == TENZZA_AGG_OP_SUM_I128 ||
            (ad.agg_op == TENZZA_AGG_OP_AVG && ad.is_int_avg));
}

__device__ inline bool ExtScalarRowPasses(const uint64_t *global_filter,
                                         const uint64_t *agg_filter, const uint32_t *gids,
                                         uint64_t row) {
    // When a GROUP BY yields one group, the gid array already encodes WHERE.
    return (gids ? gids[row] != kInvalidGroupId : (!global_filter || RowIsValid(global_filter, row))) &&
           (!agg_filter || RowIsValid(agg_filter, row));
}

__global__ void ExtScalarIntegralKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                        const uint32_t *gids, uint64_t num_rows, AggSoaPtrs dst) {
    const uint32_t tid = threadIdx.x;
    const uint64_t *filter = ad.has_filter ? ad.filter_bits : nullptr;
    const bool is_star = ad.agg_op == TENZZA_AGG_OP_COUNT_STAR;
    const bool only_count = is_star || ad.agg_op == TENZZA_AGG_OP_COUNT;
    if (only_count && (is_star || !ad.val_col.has_nulls) && !gids && !global_filter && !filter) {
        if (blockIdx.x == 0 && tid == 0) *dst.u64_a = num_rows;
        return;
    }

    RegCoalSlot part{};
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; r < num_rows;
         r += stride) {
        if (!ExtScalarRowPasses(global_filter, filter, gids, r)) continue;
        if (is_star) ++part.cnt;
        else RegCoalAccumSlot(ad, part, static_cast<uint32_t>(r));
    }

    __shared__ uint64_t lo[kBlockThreads], hi[kBlockThreads], count[kBlockThreads];
    lo[tid] = part.a.u;
    hi[tid] = static_cast<uint64_t>(part.hi);
    count[tid] = part.cnt;
    __syncthreads();
    for (uint32_t s = kBlockThreads / 2u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (!only_count) {
                const uint64_t old = lo[tid];
                lo[tid] = old + lo[tid + s];
                hi[tid] += hi[tid + s] + static_cast<uint64_t>(lo[tid] < old);
            }
            count[tid] += count[tid + s];
        }
        __syncthreads();
    }
    if (tid != 0u || count[0] == 0ULL) return;
    if (only_count) {
        AtomicAddU64(dst.u64_a, count[0]);
    } else {
        AtomicAddI128Checked(dst.u64_a, dst.u64_b, dst.u64_c,
                             tenzza::runtime::semantics::SignedI128{lo[0], static_cast<int64_t>(hi[0])});
        AtomicAddU64(dst.u64_d, count[0]);
    }
}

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
        case TENZZA_DTYPE_I8:
        case TENZZA_DTYPE_U8:  return static_cast<uint64_t>(static_cast<uint8_t>(v));
        case TENZZA_DTYPE_I16:
        case TENZZA_DTYPE_U16: return static_cast<uint64_t>(static_cast<uint16_t>(v));
        case TENZZA_DTYPE_I32:
        case TENZZA_DTYPE_U32: return static_cast<uint64_t>(static_cast<uint32_t>(v));
        case TENZZA_DTYPE_I64:
        case TENZZA_DTYPE_U64: return static_cast<uint64_t>(v);
        default:           return 0ULL;
        }
    }
    switch (col.dtype) {
    case TENZZA_DTYPE_I8:  return static_cast<uint64_t>(static_cast<uint8_t>(static_cast<const int8_t *>(col.data)[row]));
    case TENZZA_DTYPE_I16: return static_cast<uint64_t>(static_cast<uint16_t>(static_cast<const int16_t *>(col.data)[row]));
    case TENZZA_DTYPE_I32: return static_cast<uint64_t>(static_cast<uint32_t>(static_cast<const int32_t *>(col.data)[row]));
    case TENZZA_DTYPE_I64: return static_cast<uint64_t>(static_cast<const int64_t *>(col.data)[row]);
    case TENZZA_DTYPE_U8:  return static_cast<uint64_t>(static_cast<const uint8_t *>(col.data)[row]);
    case TENZZA_DTYPE_U16: return static_cast<uint64_t>(static_cast<const uint16_t *>(col.data)[row]);
    case TENZZA_DTYPE_U32: return static_cast<uint64_t>(static_cast<const uint32_t *>(col.data)[row]);
    case TENZZA_DTYPE_U64: return static_cast<const uint64_t *>(col.data)[row];
    default:           return 0ULL;
    }
}

__device__ inline uint64_t MergeExtBits(int32_t op, uint64_t a, uint64_t b) {
    if (op == TENZZA_AGG_OP_BIT_AND) return a & b;
    if (op == TENZZA_AGG_OP_BIT_OR) return a | b;
    return a ^ b;
}

__device__ inline void PublishExtBits(int32_t op, uint64_t *dst, uint64_t value) {
    if (op == TENZZA_AGG_OP_BIT_AND) AtomicAndU64(dst, value);
    else if (op == TENZZA_AGG_OP_BIT_OR) AtomicOrU64(dst, value);
    else AtomicXorU64(dst, value);
}

// One block update per limb keeps XOR scalable even when every input is
// nonzero. The seen bit is independent of the identity and of cancellation.
template <bool kWide>
__global__ void ExtScalarBitKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                   const uint32_t *gids, uint64_t num_rows, uint64_t *d_lo,
                                   uint64_t *d_hi, uint32_t *d_seen) {
    const uint32_t tid = threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t *filter = ad.has_filter ? ad.filter_bits : nullptr;
    uint64_t a = ad.agg_op == TENZZA_AGG_OP_BIT_AND ? ~0ULL : 0ULL;
    uint64_t b = a;
    uint32_t any = 0u;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; r < num_rows;
         r += stride) {
        if (!ExtScalarRowPasses(global_filter, filter, gids, r) || !ColRowValidFixed(ad.val_col, r))
            continue;
        if constexpr (kWide) {
            const auto v = LoadNumericAsI128Fixed(ad.val_col, r);
            a = MergeExtBits(ad.agg_op, a, v.lo);
            b = MergeExtBits(ad.agg_op, b, static_cast<uint64_t>(v.hi));
        } else {
            a = MergeExtBits(ad.agg_op, a, LoadIntRawBits64(ad.val_col, r));
        }
        any = 1u;
    }

    __shared__ uint64_t lo[kBlockThreads], hi[kWide ? kBlockThreads : 1u];
    __shared__ uint32_t seen[kBlockThreads];
    lo[tid] = a;
    if constexpr (kWide) hi[tid] = b;
    seen[tid] = any;
    __syncthreads();
    for (uint32_t s = kBlockThreads / 2u; s > 0u; s >>= 1u) {
        if (tid < s) {
            lo[tid] = MergeExtBits(ad.agg_op, lo[tid], lo[tid + s]);
            if constexpr (kWide) hi[tid] = MergeExtBits(ad.agg_op, hi[tid], hi[tid + s]);
            seen[tid] |= seen[tid + s];
        }
        __syncthreads();
    }
    if (tid != 0u || !seen[0]) return;
    PublishExtBits(ad.agg_op, d_lo, lo[0]);
    if constexpr (kWide) PublishExtBits(ad.agg_op, d_hi, hi[0]);
    atomicOr(d_seen, 1u);
}

// One resolved input and one exact FILTER can serve all these outputs. Keep
// COUNT(*) separate from the non-NULL count even when their masks coincide.
enum ExtFoldFields : uint32_t {
    kFoldSum = 1u, kFoldWide = 2u, kFoldAnd = 4u, kFoldOr = 8u,
    kFoldXor = 16u, kFoldRows = 32u, kFoldCheck = 64u
};

inline bool CanRunSharedStandardA4(const TenzzaTableDesc &table, const TenzzaAggPlanDesc &plan) {
    if (plan.variant_hint != TENZZA_AGG_VARIANT_A4_GLOBAL_HASH || plan.num_keys < 2u ||
        plan.num_aggs < 2u || plan.has_limit) return false;
    for (uint32_t a = 0; a < plan.num_aggs; ++a) {
        const auto &spec = plan.aggs[a];
        if (spec.agg_op == TENZZA_AGG_OP_COUNT_STAR) continue;
        if ((spec.agg_op != TENZZA_AGG_OP_COUNT && spec.agg_op != TENZZA_AGG_OP_AVG &&
             spec.agg_op != TENZZA_AGG_OP_SUM_I128) || spec.has_expr_input ||
            spec.val_transform != TENZZA_AGG_VAL_IDENTITY || spec.value_col_idx >= table.num_cols)
            return false;
        const int32_t dt = table.cols[spec.value_col_idx].dtype;
        if (!IsIntegerDType(dt) && dt != TENZZA_DTYPE_BOOL) return false;
    }
    return true;
}

struct ExtFoldLane {
    GaggDeviceCol col;
    const uint64_t *filter;
    uint32_t fields;
};

struct ExtFoldState {
    uint64_t lo, hi, cleared, set, parity;
    uint32_t count, rows;
};

struct ExtFoldFlags {
    uint32_t need_order[TENZZA_AGG_MAX_AGGS];
    uint32_t any_null[TENZZA_AGG_MAX_AGGS];
};

struct ExtFoldOutput {
    void *data;
    uint64_t *valid;
    int32_t op, dtype;
    uint32_t lane, original;
    bool sign_extend;
};
struct ExtFoldOutputs {
    ExtFoldOutput items[TENZZA_AGG_MAX_AGGS];
};

__device__ inline void MergeExtFold(ExtFoldState &a, const ExtFoldState &b, uint32_t fields) {
    if (fields & kFoldSum) {
        const uint64_t low = a.lo + b.lo;
        if (fields & kFoldWide) a.hi += b.hi + static_cast<uint64_t>(low < a.lo);
        a.lo = low;
    }
    if (fields & kFoldAnd) a.cleared |= b.cleared;
    if (fields & kFoldOr) a.set |= b.set;
    if (fields & kFoldXor) a.parity ^= b.parity;
    if (fields & kFoldRows) a.rows += b.rows;
    a.count += b.count;
}

__device__ inline void PublishExtFold(ExtFoldState &a, const ExtFoldState &b, uint32_t fields) {
    if ((fields & kFoldRows) && b.rows) atomicAdd(&a.rows, b.rows);
    if (!b.count) return;
    atomicAdd(&a.count, b.count);
    if (fields & kFoldSum) {
        const uint64_t old = AtomicAddU64(&a.lo, b.lo);
        if (fields & kFoldWide) {
            const uint64_t delta = b.hi + static_cast<uint64_t>(old + b.lo < old);
            if (delta) AtomicAddU64(&a.hi, delta);
        }
    }
    if ((fields & kFoldAnd) && b.cleared) AtomicOrU64(&a.cleared, b.cleared);
    if ((fields & kFoldOr) && b.set) AtomicOrU64(&a.set, b.set);
    if ((fields & kFoldXor) && b.parity) AtomicXorU64(&a.parity, b.parity);
}

enum class ExtFoldMode { Scalar, Shared, Direct };

template <ExtFoldMode mode>
__global__ void ExtFoldIntegralKernel(ExtFoldLane lane, const uint64_t *global_filter,
                                       const uint32_t *gids, uint64_t rows, uint32_t groups,
                                       uint64_t safe_high, ExtFoldState *out, uint32_t *need_order) {
    __shared__ ExtFoldState block[kBlockThreads];
    __shared__ uint32_t s_gid[mode == ExtFoldMode::Direct ? kBlockThreads : 1u];
    const uint32_t tid = threadIdx.x;
    const uint32_t fields = lane.fields;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    ExtFoldState part{};
    if constexpr (mode == ExtFoldMode::Shared) {
        if (tid < groups) block[tid] = ExtFoldState{};
        __syncthreads();
    } else if constexpr (mode == ExtFoldMode::Direct) {
        s_gid[tid] = kInvalidGroupId;
        block[tid] = ExtFoldState{};
        __syncthreads();
    }
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; r < rows; r += stride) {
        const uint32_t g = gids ? gids[r] : 0u;
        if (g >= groups || !RowPassesFilter(gids ? nullptr : global_filter, lane.filter, r)) continue;
        ExtFoldState item{};
        item.rows = 1u;
        if (ColRowValidFixed(lane.col, r)) {
            item.count = 1u;
            if (fields & (kFoldSum | kFoldAnd | kFoldOr | kFoldXor)) {
                const auto v = LoadNumericAsI128Fixed(lane.col, r);
                // Bound every possible partial sum by rows * safe_high * 2^64.
                // A failed proof discards this lane and preserves the original
                // input-order checked addition, including intermediate overflow.
                if ((fields & kFoldCheck) &&
                    static_cast<uint64_t>(v.hi < 0 ? ~v.hi : v.hi) >= safe_high) {
                    atomicOr(need_order, 1u);
                    break;
                }
                item.lo = v.lo;
                item.hi = static_cast<uint64_t>(v.hi);
                item.cleared = ~v.lo;
                item.set = v.lo;
                item.parity = v.lo;
            }
        }
        if constexpr (mode == ExtFoldMode::Scalar) {
            MergeExtFold(part, item, fields);
        } else if constexpr (mode == ExtFoldMode::Shared) {
            PublishExtFold(block[g], item, fields);
        } else {
            const uint32_t cs = (g ^ (g >> 8u)) & (kBlockThreads - 1u);
            uint32_t owner = *reinterpret_cast<const volatile uint32_t *>(&s_gid[cs]);
            if (owner == kInvalidGroupId) {
                const uint32_t prev = atomicCAS(&s_gid[cs], kInvalidGroupId, g);
                owner = (prev == kInvalidGroupId) ? g : prev;
            }
            if (owner == g) PublishExtFold(block[cs], item, fields);
            else PublishExtFold(out[g], item, fields);
        }
    }
    if constexpr (mode == ExtFoldMode::Scalar) {
        block[tid] = part;
        __syncthreads();
        for (uint32_t step = kBlockThreads / 2u; step; step >>= 1u) {
            if (tid < step) MergeExtFold(block[tid], block[tid + step], fields);
            __syncthreads();
        }
        if (!tid) PublishExtFold(out[0], block[0], fields);
    } else if constexpr (mode == ExtFoldMode::Shared) {
        __syncthreads();
        if (tid < groups) PublishExtFold(out[tid], block[tid], fields);
    } else {
        __syncthreads();
        const uint32_t g = s_gid[tid];
        if (g != kInvalidGroupId) PublishExtFold(out[g], block[tid], fields);
    }
}

__global__ void ExtFinalizeFoldKernel(ExtFoldOutputs outputs, const ExtFoldState *states,
                                      uint32_t groups, ExtFoldFlags *flags) {
    __shared__ uint8_t valid[kBlockThreads];
    const auto &dst = outputs.items[blockIdx.y];
    if (flags->need_order[dst.lane]) return;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * blockDim.x; base < groups; base += stride) {
        const uint64_t g = base + threadIdx.x;
        uint8_t ok = 0u;
        if (g < groups) {
            const auto &s = states[static_cast<uint64_t>(dst.lane) * groups + g];
            const bool count = dst.op == TENZZA_AGG_OP_COUNT || dst.op == TENZZA_AGG_OP_COUNT_STAR;
            ok = (count || s.count) ? 1u : 0u;
            const int64_t hi = dst.sign_extend ? (static_cast<int64_t>(s.lo) < 0 ? -1LL : 0LL)
                                               : static_cast<int64_t>(s.hi);
            switch (dst.op) {
            case TENZZA_AGG_OP_COUNT:
            case TENZZA_AGG_OP_COUNT_STAR:
                static_cast<int64_t *>(dst.data)[g] = dst.op == TENZZA_AGG_OP_COUNT ? s.count : s.rows;
                break;
            case TENZZA_AGG_OP_SUM_I128:
            case TENZZA_AGG_OP_SUM_CHECKED_I128:
                static_cast<TenzzaI128 *>(dst.data)[g] = TenzzaI128{s.lo, hi};
                break;
            case TENZZA_AGG_OP_AVG:
            case TENZZA_AGG_OP_AVG_CHECKED_I128:
                static_cast<double *>(dst.data)[g] = s.count ? SignedI128ToDouble({s.lo, hi}) /
                                                                  static_cast<double>(s.count) : 0.0;
                break;
            default: {
                const uint64_t bits = (dst.op == TENZZA_AGG_OP_BIT_AND || dst.op == TENZZA_AGG_OP_BOOL_AND)
                                          ? ~s.cleared : (dst.op == TENZZA_AGG_OP_BIT_XOR ? s.parity : s.set);
                WriteRawBitsIntDst(dst.data, dst.dtype, g, ok ? bits : 0ULL);
                break;
            }
            }
        }
        PackBlockValidBits(valid, ok, base, groups, dst.valid, &flags->any_null[dst.original]);
    }
}

inline bool ExtFoldFieldsFor(const GaggAggDesc &ad, const TenzzaColumnView &dst, uint32_t &fields) {
    const auto dt = ad.val_col.dtype;
    if (!dst.d_data || ad.val_transform != TENZZA_AGG_VAL_IDENTITY ||
        (!IsIntegerDType(dt) && dt != TENZZA_DTYPE_BOOL && dt != TENZZA_DTYPE_I128)) return false;
    fields = 0u;
    switch (ad.agg_op) {
    case TENZZA_AGG_OP_COUNT: return dst.dtype == TENZZA_DTYPE_I64;
    case TENZZA_AGG_OP_BOOL_AND: fields = kFoldAnd; return dt == TENZZA_DTYPE_BOOL && dst.dtype == dt;
    case TENZZA_AGG_OP_BOOL_OR: fields = kFoldOr; return dt == TENZZA_DTYPE_BOOL && dst.dtype == dt;
    case TENZZA_AGG_OP_BIT_AND: fields = kFoldAnd; return IsIntegerDType(dt) && dst.dtype == dt;
    case TENZZA_AGG_OP_BIT_OR: fields = kFoldOr; return IsIntegerDType(dt) && dst.dtype == dt;
    case TENZZA_AGG_OP_BIT_XOR: fields = kFoldXor; return IsIntegerDType(dt) && dst.dtype == dt;
    case TENZZA_AGG_OP_AVG:
    case TENZZA_AGG_OP_AVG_CHECKED_I128:
        if (dst.dtype != TENZZA_DTYPE_F64) return false;
        break;
    case TENZZA_AGG_OP_SUM_I128:
    case TENZZA_AGG_OP_SUM_CHECKED_I128:
        if (dst.dtype != TENZZA_DTYPE_I128) return false;
        break;
    default: return false;
    }
    // The engine limits input to < 2^32 rows, so a sum of <= 32-bit
    // integers fits in a signed or unsigned 64-bit accumulator.
    fields = kFoldSum;
    if (dt == TENZZA_DTYPE_I64 || dt == TENZZA_DTYPE_U64 || dt == TENZZA_DTYPE_I128) fields |= kFoldWide;
    if (dt == TENZZA_DTYPE_I128) fields |= kFoldCheck;
    return true;
}

inline int32_t EvalExtIntegralBatch(hipStream_t stream, uint8_t *meta, const GaggAggSet &aggs,
                                     const uint32_t *gids, uint64_t rows, uint64_t groups,
                                     TenzzaColumnView *destinations, bool *finished,
                                     ScratchBudgetTracker &tracker) {
    if (!groups || rows <= kBlockThreads) return TENZZA_AGG_OK;
    ExtFoldLane lanes[TENZZA_AGG_MAX_AGGS]{};
    ExtFoldOutputs outputs{};
    uint32_t lane_count = 0u, output_count = 0u;
    bool checked = false;
    // Resolve value-bearing aggregates before attaching COUNT(*) to a lane.
    for (unsigned pass = 0; pass < 2u; ++pass) {
        for (uint32_t i = 0u; i < aggs.num_aggs; ++i) {
            const auto &ad = aggs.aggs[i];
            const auto &dst = destinations[i];
            const bool star = ad.agg_op == TENZZA_AGG_OP_COUNT_STAR;
            if (star != (pass != 0u)) continue;
            uint32_t fields = kFoldRows;
            if (star ? (!dst.d_data || dst.dtype != TENZZA_DTYPE_I64) : !ExtFoldFieldsFor(ad, dst, fields))
                continue;
            const uint64_t *filter = ad.has_filter ? ad.filter_bits : nullptr;
            uint32_t j = 0u;
            while (j < lane_count && (lanes[j].filter != filter ||
                   (!star && !SameResolvedFixedColumn(lanes[j].col, ad.val_col)))) ++j;
            if (j == lane_count) {
                if (star) continue;
                lanes[j].col = ad.val_col;
                lanes[j].filter = filter;
                ++lane_count;
            }
            lanes[j].fields |= fields;
            checked |= (fields & kFoldCheck) != 0u;
            const bool extend = IsSignedIntDType(ad.val_col.dtype) && !(fields & kFoldWide);
            outputs.items[output_count++] = {dst.d_data, dst.d_valid_bits, ad.agg_op, dst.dtype, j, i, extend};
        }
    }
    if (!lane_count || (!checked && output_count < 2u)) return TENZZA_AGG_OK;
    const size_t bytes = static_cast<size_t>(groups) * lane_count * sizeof(ExtFoldState);
    // Never spend more than one row-index vector on low-reuse working sets.
    if (groups > kBlockThreads && bytes > rows * sizeof(uint32_t)) return TENZZA_AGG_OK;
    DeviceBuf buffer;
    if (!buffer.Alloc(bytes + sizeof(ExtFoldFlags), &tracker)) return TENZZA_AGG_OK;
    auto *states = buffer.As<ExtFoldState>();
    auto *flags = reinterpret_cast<ExtFoldFlags *>(buffer.As<uint8_t>() + bytes);
    StreamSyncGuard guard;
    guard.Arm(stream);
    if (HipFail(hipMemsetAsync(buffer.ptr, 0, bytes + sizeof(ExtFoldFlags), stream)))
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    const uint32_t ng = static_cast<uint32_t>(groups);
    const uint32_t grid = std::min<uint32_t>(kInsertMaxBlocks, GridBlocksFor(rows, 4u * kBlockThreads));
    const uint64_t limit = static_cast<uint64_t>(INT64_MAX) / rows;
    for (uint32_t j = 0; j < lane_count; ++j) {
        ExtFoldState *target = states + static_cast<size_t>(j) * ng;
        if (ng == 1u) {
            ExtFoldIntegralKernel<ExtFoldMode::Scalar><<<grid, kBlockThreads, 0, stream>>>(
                lanes[j], aggs.global_filter, gids, rows, ng, limit, target, &flags->need_order[j]);
        } else if (ng <= kBlockThreads) {
            ExtFoldIntegralKernel<ExtFoldMode::Shared><<<grid, kBlockThreads, 0, stream>>>(
                lanes[j], aggs.global_filter, gids, rows, ng, limit, target, &flags->need_order[j]);
        } else {
            ExtFoldIntegralKernel<ExtFoldMode::Direct><<<grid, kBlockThreads, 0, stream>>>(
                lanes[j], aggs.global_filter, gids, rows, ng, limit, target, &flags->need_order[j]);
        }
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    const dim3 final_grid(GridBlocksFor(groups), output_count);
    ExtFinalizeFoldKernel<<<final_grid, kBlockThreads, 0, stream>>>(outputs, states, ng, flags);
    ExtFoldFlags status{};
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(meta, flags, sizeof(status), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    guard.Disarm();
    std::memcpy(&status, meta, sizeof(status));
    for (uint32_t a = 0u; a < output_count; ++a) {
        const auto &out = outputs.items[a];
        if (status.need_order[out.lane]) continue;
        auto &dst = destinations[out.original];
        dst.row_count = groups;
        dst.has_nulls = status.any_null[out.original] ? 1u : 0u;
        finished[out.original] = true;
    }
    return TENZZA_AGG_OK;
}

} // namespace
} // namespace tenzza::agg
