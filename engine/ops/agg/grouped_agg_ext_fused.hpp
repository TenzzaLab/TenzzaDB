// SPDX-License-Identifier: Apache-2.0
// Portable Block-SMEM Pre-Aggregated Extended Reductions, Block-Prefix Hash Compaction,
// Precomputed-Mean Variance Pass 2, SMEM-Combined Bit/Bool/ArgMinMax, and Batched
// Stall-Free Algebraic Dispatch for tenzza_agg_eval_ext.
// 100% AMD ROCm HIP + NVIDIA CUDA portable (pure __syncthreads(), wave32/wave64 safe).
#pragma once

#include "ops/agg/grouped_agg_internal.hpp"
#include "ops/agg/grouped_agg_bivariate.hpp"
#include "ops/agg/grouped_agg_scalar_reduce.hpp"
#include "runtime/temporal_average.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace tenzza::agg {
namespace {

constexpr uint32_t kExtBitCombSlots = 256u;
constexpr uint32_t kExtBoolCombSlots = 512u;
constexpr uint32_t kExtArgCombSlots = 256u;
constexpr uint32_t kExtUngroupedChunk = 4u;

__device__ inline bool LoadAsBoolNonZero(const GaggDeviceCol &col, uint64_t row) {
    if (col.dtype == TENZZA_DTYPE_I128) {
        const auto v = LoadNumericAsI128Fixed(col, row);
        return (v.lo != 0ULL) || (v.hi != 0LL);
    }
    return LoadIntKeyAsI64(col, row) != 0LL;
}

// Non-inlined wrappers keep device comparator code size compact across CUB/rocPRIM instantiations.
__host__ __device__ __noinline__ int CompareVarcharRowsNoInline(const GaggDeviceCol &col,
                                                                uint32_t row_a, uint32_t row_b) {
    return CompareVarcharRows(col, row_a, row_b);
}

__host__ __device__ __noinline__ int CompareSingleValuesNonNullNoInline(const GaggDeviceCol &col,
                                                                        uint32_t row_a,
                                                                        uint32_t row_b) {
    return CompareSingleValuesNonNull(col, row_a, row_b);
}

// ---------------------------------------------------------------------------
// Portable Block-Prefix Hash Table Slot Compaction (1 atomicAdd per 256-slot tile)
// ---------------------------------------------------------------------------

__global__ void ExtCompactInline64Kernel(const uint64_t *d_inline_keys,
                                         const uint32_t *d_inline_rep, uint64_t cap,
                                         uint32_t *d_slot_gid, uint32_t *d_rep_rows,
                                         uint32_t *d_cursor) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t tile_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < cap;
         base += tile_stride) {
        const uint64_t sl = base + tid;
        const uint32_t occ = (sl < cap && d_inline_keys[sl] != kEmptyInlineKey) ? 1u : 0u;
        s_scan[tid] = occ;
        __syncthreads();
        for (uint32_t off = 1u; off < kBlockThreads; off <<= 1u) {
            const uint32_t add = (tid >= off) ? s_scan[tid - off] : 0u;
            __syncthreads();
            s_scan[tid] += add;
            __syncthreads();
        }
        if (tid == kBlockThreads - 1u) {
            const uint32_t total = s_scan[kBlockThreads - 1u];
            s_base = (total != 0u) ? atomicAdd(d_cursor, total) : 0u;
        }
        __syncthreads();
        if (occ != 0u) {
            const uint32_t g = s_base + (s_scan[tid] - 1u);
            d_slot_gid[sl] = g;
            d_rep_rows[g] = d_inline_rep[sl];
        }
        __syncthreads();
    }

    if (blockIdx.x == 0u && tid == 0u) {
        const uint32_t srep = d_inline_rep[cap];
        if (srep != kEmptyRowId) {
            const uint32_t g = atomicAdd(d_cursor, 1u);
            d_slot_gid[cap] = g;
            d_rep_rows[g] = srep;
        }
    }
}

__global__ void ExtCompactGenericKernel(const uint64_t *d_entries, uint64_t cap,
                                        uint32_t *d_slot_gid, uint32_t *d_rep_rows,
                                        uint32_t *d_cursor) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t tile_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < cap;
         base += tile_stride) {
        const uint64_t sl = base + tid;
        const uint64_t ent = (sl < cap) ? d_entries[sl] : kEmptyEntryU64;
        const uint32_t occ = (ent != kEmptyEntryU64) ? 1u : 0u;
        s_scan[tid] = occ;
        __syncthreads();
        for (uint32_t off = 1u; off < kBlockThreads; off <<= 1u) {
            const uint32_t add = (tid >= off) ? s_scan[tid - off] : 0u;
            __syncthreads();
            s_scan[tid] += add;
            __syncthreads();
        }
        if (tid == kBlockThreads - 1u) {
            const uint32_t total = s_scan[kBlockThreads - 1u];
            s_base = (total != 0u) ? atomicAdd(d_cursor, total) : 0u;
        }
        __syncthreads();
        if (occ != 0u) {
            const uint32_t g = s_base + (s_scan[tid] - 1u);
            d_slot_gid[sl] = g;
            d_rep_rows[g] = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Portable 192-bit Local Sum Helpers (Exact I128 Overflow Parity)
// ---------------------------------------------------------------------------

__device__ inline void LocalAddI192(uint64_t &lo, uint64_t &hi, uint64_t &ext, uint64_t v_lo,
                                    uint64_t v_hi, uint64_t v_ext) {
    const uint64_t nlo = lo + v_lo;
    const uint64_t c0 = (nlo < lo) ? 1ULL : 0ULL;
    const uint64_t nhi0 = hi + v_hi;
    const uint64_t c1a = (nhi0 < hi) ? 1ULL : 0ULL;
    const uint64_t nhi = nhi0 + c0;
    const uint64_t c1b = (nhi < nhi0) ? 1ULL : 0ULL;
    lo = nlo;
    hi = nhi;
    ext = ext + v_ext + c1a + c1b;
}

__device__ inline void AtomicAddI192(uint64_t *d_lo, uint64_t *d_hi, uint64_t *d_ext, uint64_t lo,
                                     uint64_t hi, uint64_t ext) {
    const uint64_t sign_ext = (static_cast<int64_t>(hi) < 0LL) ? ~0ULL : 0ULL;
    AtomicAddI128Checked(d_lo, d_hi, d_ext,
                         tenzza::runtime::semantics::SignedI128{lo, static_cast<int64_t>(hi)});
    if (ext != sign_ext) AtomicAddU64(d_ext, ext - sign_ext);
}

// ---------------------------------------------------------------------------
// Standard / Variance Pass-1 Fused Accumulation Kernels (G == 1 & G > 1)
// ---------------------------------------------------------------------------

struct ExtStdChunkArgs {
    uint32_t count;
    GaggAggDesc ad[kExtUngroupedChunk];
    AggSoaPtrs dst[kExtUngroupedChunk];
};

// Ungrouped (G == 1): register-accumulated multi-agg sweep + portable SMEM tree reduction.
// Supports COUNT*, COUNT, SUM_I128, SUM_F64, AVG, fixed64 MIN/MAX, VAR/STDDEV Pass 1.
__global__ void ExtStdUngroupedFusedKernel(ExtStdChunkArgs chunk, const uint64_t *global_filter,
                                           const uint32_t *d_row_gids_or_null, uint64_t num_rows) {
    __shared__ uint64_t s_a[kBlockThreads];
    __shared__ uint64_t s_b[kBlockThreads];
    __shared__ uint64_t s_c[kBlockThreads];
    __shared__ uint64_t s_d[kBlockThreads];

    uint64_t r_a[kExtUngroupedChunk];
    uint64_t r_b[kExtUngroupedChunk];
    uint64_t r_c[kExtUngroupedChunk];
    uint64_t r_d[kExtUngroupedChunk];
    double r_f[kExtUngroupedChunk];

    for (uint32_t k = 0u; k < chunk.count; ++k) {
        r_a[k] = (chunk.ad[k].agg_op == TENZZA_AGG_OP_MIN) ? ~0ULL : 0ULL;
        r_b[k] = 0ULL;
        r_c[k] = 0ULL;
        r_d[k] = 0ULL;
        r_f[k] = 0.0;
    }

    const uint32_t tid = threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; r < num_rows;
         r += stride) {
        if (d_row_gids_or_null != nullptr) {
            if (d_row_gids_or_null[r] == kInvalidGroupId) continue;
        } else if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            continue;
        }
        for (uint32_t k = 0u; k < chunk.count; ++k) {
            const GaggAggDesc &ad = chunk.ad[k];
            if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, r)) continue;
            if (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
                ++r_d[k];
                continue;
            }
            bool has_vlen = false;
            int64_t vlen = 0LL;
            if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) {
                uint32_t seg_hint = 0xFFFFFFFFu;
                vlen = LoadVarcharTransformedLenDevWithHint(ad.val_col, r, seg_hint);
                if (vlen < 0LL) continue;
                has_vlen = true;
            } else if (!ColRowValid(ad.val_col, r)) {
                continue;
            }
            switch (ad.agg_op) {
            case TENZZA_AGG_OP_COUNT:
                ++r_d[k];
                break;
            case TENZZA_AGG_OP_SUM_I128: {
                const auto v = has_vlen ? tenzza::runtime::semantics::MakeI128FromI64(vlen)
                                        : LoadNumericAsI128(ad.val_col, r);
                const uint64_t vext = (v.hi < 0LL) ? ~0ULL : 0ULL;
                LocalAddI192(r_a[k], r_b[k], r_c[k], v.lo, static_cast<uint64_t>(v.hi), vext);
                ++r_d[k];
                break;
            }
            case TENZZA_AGG_OP_AVG:
                if (ad.is_int_avg != 0u) {
                    const auto v = has_vlen ? tenzza::runtime::semantics::MakeI128FromI64(vlen)
                                            : LoadNumericAsI128(ad.val_col, r);
                    const uint64_t vext = (v.hi < 0LL) ? ~0ULL : 0ULL;
                    LocalAddI192(r_a[k], r_b[k], r_c[k], v.lo, static_cast<uint64_t>(v.hi), vext);
                    ++r_d[k];
                } else {
                    const double x =
                        has_vlen ? static_cast<double>(vlen) : LoadNumericAsDouble(ad.val_col, r);
                    r_f[k] = (r_d[k] == 0ULL) ? x : (r_f[k] + x);
                    ++r_d[k];
                }
                break;
            case TENZZA_AGG_OP_SUM_F64:
            case TENZZA_AGG_OP_VAR_SAMP:
            case TENZZA_AGG_OP_VAR_POP:
            case TENZZA_AGG_OP_STDDEV_SAMP:
            case TENZZA_AGG_OP_STDDEV_POP: {
                const double x =
                    has_vlen ? static_cast<double>(vlen) : LoadNumericAsDouble(ad.val_col, r);
                r_f[k] = (r_d[k] == 0ULL) ? x : (r_f[k] + x);
                ++r_d[k];
                break;
            }
            case TENZZA_AGG_OP_MIN: {
                const uint64_t ok = has_vlen ? (static_cast<uint64_t>(vlen) ^ 0x8000000000000000ULL)
                                             : EncodeTotalOrderKey64(ad.val_col, r);
                const uint64_t mm_tag = has_vlen ? 1ULL : EncodeMinMaxRowTag(ad.val_col, r);
                if (r_d[k] == 0ULL || ok < r_a[k]) r_a[k] = ok;
                if (mm_tag > r_d[k]) r_d[k] = mm_tag;
                break;
            }
            case TENZZA_AGG_OP_MAX: {
                const uint64_t ok = has_vlen ? (static_cast<uint64_t>(vlen) ^ 0x8000000000000000ULL)
                                             : EncodeTotalOrderKey64(ad.val_col, r);
                const uint64_t mm_tag = has_vlen ? 1ULL : EncodeMinMaxRowTag(ad.val_col, r);
                if (r_d[k] == 0ULL || ok > r_a[k]) r_a[k] = ok;
                if (mm_tag > r_d[k]) r_d[k] = mm_tag;
                break;
            }
            default:
                break;
            }
        }
    }

    for (uint32_t k = 0u; k < chunk.count; ++k) {
        const GaggAggDesc &ad = chunk.ad[k];
        const AggSoaPtrs &p = chunk.dst[k];
        const int32_t op = ad.agg_op;
        const bool is_i128_sum =
            (op == TENZZA_AGG_OP_SUM_I128) || (op == TENZZA_AGG_OP_AVG && ad.is_int_avg != 0u);
        const bool is_f64_sum = (op == TENZZA_AGG_OP_SUM_F64) ||
                                (op == TENZZA_AGG_OP_AVG && ad.is_int_avg == 0u) ||
                                IsVarOrStdOp(op);

        if (is_f64_sum) {
            s_a[tid] = tenzza::runtime::semantics::DoubleToBits(r_f[k]);
        } else {
            s_a[tid] = r_a[k];
        }
        s_b[tid] = r_b[k];
        s_c[tid] = r_c[k];
        s_d[tid] = r_d[k];
        __syncthreads();

        for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) {
                const uint64_t oc = s_d[tid + s];
                if (oc != 0ULL) {
                    if (is_i128_sum) {
                        LocalAddI192(s_a[tid], s_b[tid], s_c[tid], s_a[tid + s], s_b[tid + s],
                                     s_c[tid + s]);
                    } else if (is_f64_sum) {
                        if (s_d[tid] == 0ULL) {
                            s_a[tid] = s_a[tid + s];
                        } else {
                            const double v0 = tenzza::runtime::semantics::BitsToDouble(s_a[tid]);
                            const double v1 = tenzza::runtime::semantics::BitsToDouble(s_a[tid + s]);
                            s_a[tid] = tenzza::runtime::semantics::DoubleToBits(v0 + v1);
                        }
                    } else if (op == TENZZA_AGG_OP_MIN) {
                        if (s_d[tid] == 0ULL || s_a[tid + s] < s_a[tid]) s_a[tid] = s_a[tid + s];
                    } else if (op == TENZZA_AGG_OP_MAX) {
                        if (s_d[tid] == 0ULL || s_a[tid + s] > s_a[tid]) s_a[tid] = s_a[tid + s];
                    }
                    if (op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) {
                        if (oc > s_d[tid]) s_d[tid] = oc;
                    } else {
                        s_d[tid] += oc;
                    }
                }
            }
            __syncthreads();
        }

        if (tid == 0u && s_d[0] != 0ULL) {
            if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) {
                AtomicAddU64(&p.u64_a[0], s_d[0]);
            } else if (is_i128_sum) {
                AtomicAddI192(&p.u64_a[0], &p.u64_b[0], &p.u64_c[0], s_a[0], s_b[0], s_c[0]);
                AtomicAddU64(&p.u64_d[0], s_d[0]);
            } else if (is_f64_sum) {
                AtomicAddF64(&p.f64_a[0], tenzza::runtime::semantics::BitsToDouble(s_a[0]));
                AtomicAddU64(&p.u64_b[0], s_d[0]);
            } else if (op == TENZZA_AGG_OP_MIN) {
                AtomicMinU64(&p.u64_a[0], s_a[0]);
                AtomicUpdateMinMaxTag(&p.u64_b[0], s_d[0]);
            } else if (op == TENZZA_AGG_OP_MAX) {
                AtomicMaxU64(&p.u64_a[0], s_a[0]);
                AtomicUpdateMinMaxTag(&p.u64_b[0], s_d[0]);
            }
        }
        __syncthreads();
    }
}

// Ungrouped (G == 1) I128 MIN/MAX: register best row + portable SMEM tree reduction.
__global__ void ExtRowIdMinMaxUngroupedKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                              const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                              uint32_t *d_best_row) {
    __shared__ uint32_t s_row[kBlockThreads];
    const bool is_min = (ad.agg_op == TENZZA_AGG_OP_MIN);
    const uint32_t tid = threadIdx.x;
    uint32_t best = kEmptyRowId;

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; r < num_rows;
         r += stride) {
        if (d_row_gids_or_null != nullptr) {
            if (d_row_gids_or_null[r] == kInvalidGroupId) continue;
        } else if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            continue;
        }
        if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, r)) continue;
        if (!ColRowValid(ad.val_col, r)) continue;
        const uint32_t r32 = static_cast<uint32_t>(r);
        if (best == kEmptyRowId) {
            best = r32;
        } else {
            const int cmp = CompareSingleValuesNonNullNoInline(ad.val_col, r32, best);
            if (is_min ? (cmp < 0) : (cmp > 0)) best = r32;
        }
    }

    s_row[tid] = best;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            const uint32_t o = s_row[tid + s];
            if (o != kEmptyRowId) {
                const uint32_t c = s_row[tid];
                if (c == kEmptyRowId) {
                    s_row[tid] = o;
                } else {
                    const int cmp = CompareSingleValuesNonNullNoInline(ad.val_col, o, c);
                    if (is_min ? (cmp < 0) : (cmp > 0)) s_row[tid] = o;
                }
            }
        }
        __syncthreads();
    }
    if (tid == 0u && s_row[0] != kEmptyRowId) {
        AtomicMinMaxRowId(&d_best_row[0], s_row[0], ad.val_col, is_min);
    }
}

// Helper: check if an aggregate can use compact 64-bit register run-length coalescing.
__device__ inline bool ExtStdAggCanRegCoal(const GaggAggDesc &ad) {
    switch (ad.agg_op) {
    case TENZZA_AGG_OP_COUNT_STAR:
    case TENZZA_AGG_OP_COUNT:
    case TENZZA_AGG_OP_SUM_F64:
    case TENZZA_AGG_OP_VAR_SAMP:
    case TENZZA_AGG_OP_VAR_POP:
    case TENZZA_AGG_OP_STDDEV_SAMP:
    case TENZZA_AGG_OP_STDDEV_POP:
        return true;
    case TENZZA_AGG_OP_AVG:
        return ad.is_int_avg == 0u;
    case TENZZA_AGG_OP_MIN:
    case TENZZA_AGG_OP_MAX:
        return !IsRowIdMinMaxCol(ad.val_col);
    default:
        return false;
    }
}

__device__ inline void ExtStdFlushRegRunToSlot(const GaggAggSet &aggs, SmemWord64 *s_pool,
                                               const uint16_t *s_agg_off, uint32_t slot_stride,
                                               uint32_t slot, const uint64_t *r_u0,
                                               const uint64_t *r_u1, const double *r_d0) {
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * slot_stride;
        switch (ad.agg_op) {
        case TENZZA_AGG_OP_COUNT_STAR:
        case TENZZA_AGG_OP_COUNT:
            if (r_u0[a] != 0ULL) AtomicAddU64(&s_pool[base + slot].u, r_u0[a]);
            break;
        case TENZZA_AGG_OP_SUM_F64:
        case TENZZA_AGG_OP_VAR_SAMP:
        case TENZZA_AGG_OP_VAR_POP:
        case TENZZA_AGG_OP_STDDEV_SAMP:
        case TENZZA_AGG_OP_STDDEV_POP:
        case TENZZA_AGG_OP_AVG:
            if (r_u1[a] != 0ULL) {
                AtomicAddF64(&s_pool[base + slot].d, r_d0[a]);
                AtomicAddU64(&s_pool[base + slot_stride + slot].u, r_u1[a]);
            }
            break;
        case TENZZA_AGG_OP_MIN:
            if (r_u1[a] != 0ULL) {
                const uint64_t cur =
                    *reinterpret_cast<const volatile uint64_t *>(&s_pool[base + slot].u);
                if (r_u0[a] < cur) AtomicMinU64(&s_pool[base + slot].u, r_u0[a]);
                AtomicUpdateMinMaxTag(&s_pool[base + slot_stride + slot].u, r_u1[a]);
            }
            break;
        case TENZZA_AGG_OP_MAX:
            if (r_u1[a] != 0ULL) {
                const uint64_t cur =
                    *reinterpret_cast<const volatile uint64_t *>(&s_pool[base + slot].u);
                if (r_u0[a] > cur) AtomicMaxU64(&s_pool[base + slot].u, r_u0[a]);
                AtomicUpdateMinMaxTag(&s_pool[base + slot_stride + slot].u, r_u1[a]);
            }
            break;
        default:
            break;
        }
    }
}

__device__ inline void ExtStdFlushRegRunToGlobal(const GaggAggSet &aggs, const AggSoaSet &soa,
                                                 uint32_t gid, const uint64_t *r_u0,
                                                 const uint64_t *r_u1, const double *r_d0) {
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        const AggSoaPtrs &p = soa.ptrs[a];
        switch (ad.agg_op) {
        case TENZZA_AGG_OP_COUNT_STAR:
        case TENZZA_AGG_OP_COUNT:
            if (r_u0[a] != 0ULL) AtomicAddU64(&p.u64_a[gid], r_u0[a]);
            break;
        case TENZZA_AGG_OP_SUM_F64:
        case TENZZA_AGG_OP_VAR_SAMP:
        case TENZZA_AGG_OP_VAR_POP:
        case TENZZA_AGG_OP_STDDEV_SAMP:
        case TENZZA_AGG_OP_STDDEV_POP:
        case TENZZA_AGG_OP_AVG:
            if (r_u1[a] != 0ULL) {
                AtomicAddF64(&p.f64_a[gid], r_d0[a]);
                AtomicAddU64(&p.u64_b[gid], r_u1[a]);
            }
            break;
        case TENZZA_AGG_OP_MIN:
            if (r_u1[a] != 0ULL) {
                AtomicMinU64(&p.u64_a[gid], r_u0[a]);
                AtomicUpdateMinMaxTag(&p.u64_b[gid], r_u1[a]);
            }
            break;
        case TENZZA_AGG_OP_MAX:
            if (r_u1[a] != 0ULL) {
                AtomicMaxU64(&p.u64_a[gid], r_u0[a]);
                AtomicUpdateMinMaxTag(&p.u64_b[gid], r_u1[a]);
            }
            break;
        default:
            break;
        }
    }
}

__device__ inline void ExtStdAccumRowIntoRegs(const GaggAggSet &aggs, uint32_t row,
                                              uint64_t *r_u0, uint64_t *r_u1, double *r_d0) {
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, row)) continue;
        if (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
            r_u0[a] += 1ULL;
            continue;
        }
        bool has_vlen = false;
        int64_t vlen = 0LL;
        if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) {
            uint32_t seg_hint = 0xFFFFFFFFu;
            vlen = LoadVarcharTransformedLenDevWithHint(ad.val_col, row, seg_hint);
            if (vlen < 0LL) continue;
            has_vlen = true;
        } else if (!ColRowValid(ad.val_col, row)) {
            continue;
        }
        switch (ad.agg_op) {
        case TENZZA_AGG_OP_COUNT:
            r_u0[a] += 1ULL;
            break;
        case TENZZA_AGG_OP_SUM_F64:
        case TENZZA_AGG_OP_VAR_SAMP:
        case TENZZA_AGG_OP_VAR_POP:
        case TENZZA_AGG_OP_STDDEV_SAMP:
        case TENZZA_AGG_OP_STDDEV_POP:
        case TENZZA_AGG_OP_AVG: {
            const double xv =
                has_vlen ? static_cast<double>(vlen) : LoadNumericAsDouble(ad.val_col, row);
            r_d0[a] = (r_u1[a] == 0ULL) ? xv : (r_d0[a] + xv);
            r_u1[a] += 1ULL;
            break;
        }
        case TENZZA_AGG_OP_MIN: {
            const uint64_t ok = has_vlen ? (static_cast<uint64_t>(vlen) ^ 0x8000000000000000ULL)
                                         : EncodeTotalOrderKey64(ad.val_col, row);
            const uint64_t mm_tag = has_vlen ? 1ULL : EncodeMinMaxRowTag(ad.val_col, row);
            if (r_u1[a] == 0ULL || ok < r_u0[a]) r_u0[a] = ok;
            if (mm_tag > r_u1[a]) r_u1[a] = mm_tag;
            break;
        }
        case TENZZA_AGG_OP_MAX: {
            const uint64_t ok = has_vlen ? (static_cast<uint64_t>(vlen) ^ 0x8000000000000000ULL)
                                         : EncodeTotalOrderKey64(ad.val_col, row);
            const uint64_t mm_tag = has_vlen ? 1ULL : EncodeMinMaxRowTag(ad.val_col, row);
            if (r_u1[a] == 0ULL || ok > r_u0[a]) r_u0[a] = ok;
            if (mm_tag > r_u1[a]) r_u1[a] = mm_tag;
            break;
        }
        default:
            break;
        }
    }
}

// Grouped (G > 1): fused multi-agg accumulation with register run-length coalescing
// and dynamic sub-block SMEM replication (up to 8-way for small G, wave32/wave64 safe).
__global__ void ExtAccumStdMultiSmemKernel(GaggAggSet aggs, AggSoaSet soa,
                                           const uint32_t *d_row_gids, uint64_t num_rows,
                                           uint64_t out_groups) {
    __shared__ uint32_t s_gid[kAggCombMaxSlots];
    __shared__ SmemWord64 s_pool[kAggCombPoolWords];
    __shared__ uint16_t s_agg_off[TENZZA_AGG_MAX_AGGS];

    const uint32_t tid = threadIdx.x;
    uint32_t words_per_slot = 0u;
    bool all_reg_coal = (aggs.num_aggs <= 4u);
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const uint32_t w = AggCombWordsPerSlot(aggs.aggs[a], /*bypass_varchar_mm=*/true);
        words_per_slot += w;
        if (w == 0u || !ExtStdAggCanRegCoal(aggs.aggs[a])) all_reg_coal = false;
    }

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    // Direct-indexed replicated SMEM fast path when all groups fit cleanly in s_pool
    // and every agg is 64-bit register-coalesceable (eliminates SMEM atomic storms on skew).
    if (all_reg_coal && words_per_slot > 0u && out_groups > 0ULL &&
        out_groups <= static_cast<uint64_t>(kAggCombMaxSlots) &&
        (out_groups * static_cast<uint64_t>(words_per_slot)) <=
            static_cast<uint64_t>(kAggCombPoolWords)) {
        const uint32_t ng = static_cast<uint32_t>(out_groups);
        uint32_t num_reps = 1u;
        if (8u * ng * words_per_slot <= kAggCombPoolWords) num_reps = 8u;
        else if (4u * ng * words_per_slot <= kAggCombPoolWords) num_reps = 4u;
        else if (2u * ng * words_per_slot <= kAggCombPoolWords) num_reps = 2u;
        const uint32_t total_slots = num_reps * ng;

        if (tid == 0u) {
            uint32_t off = 0u;
            for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
                s_agg_off[a] = static_cast<uint16_t>(off);
                off += AggCombWordsPerSlot(aggs.aggs[a], /*bypass_varchar_mm=*/true);
            }
        }
        const uint32_t total_words = total_slots * words_per_slot;
        for (uint32_t i = tid; i < total_words; i += kBlockThreads) s_pool[i].u = 0ULL;
        __syncthreads();
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            if (aggs.aggs[a].agg_op == TENZZA_AGG_OP_MIN) {
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * total_slots;
                for (uint32_t sl = tid; sl < total_slots; sl += kBlockThreads) {
                    s_pool[base + sl].u = 0xFFFFFFFFFFFFFFFFULL;
                }
            }
        }
        __syncthreads();

        uint32_t rep = 0u;
        if (num_reps == 8u) rep = (tid >> 5u) & 7u;
        else if (num_reps == 4u) rep = (tid >> 6u) & 3u;
        else if (num_reps == 2u) rep = (tid >> 7u) & 1u;
        const uint32_t rep_base = rep * ng;

        uint32_t run_gid = kInvalidGroupId;
        uint64_t r_u0[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        uint64_t r_u1[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        double r_d0[4] = {0.0, 0.0, 0.0, 0.0};

        for (uint64_t r = row_begin + tid; r < row_end; r += kBlockThreads) {
            const uint32_t gid = d_row_gids[r];
            if (gid == kInvalidGroupId || gid >= ng) continue;
            if (gid != run_gid) {
                if (run_gid != kInvalidGroupId) {
                    ExtStdFlushRegRunToSlot(aggs, s_pool, s_agg_off, total_slots,
                                            rep_base + run_gid, r_u0, r_u1, r_d0);
                    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
                        r_u0[a] = 0ULL;
                        r_u1[a] = 0ULL;
                        r_d0[a] = 0.0;
                    }
                }
                run_gid = gid;
            }
            ExtStdAccumRowIntoRegs(aggs, static_cast<uint32_t>(r), r_u0, r_u1, r_d0);
        }
        if (run_gid != kInvalidGroupId) {
            ExtStdFlushRegRunToSlot(aggs, s_pool, s_agg_off, total_slots, rep_base + run_gid, r_u0,
                                    r_u1, r_d0);
        }
        __syncthreads();

        // Reduce replicas once per group per block into global SoA.
        for (uint32_t g = tid; g < ng; g += kBlockThreads) {
            for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
                const GaggAggDesc &ad = aggs.aggs[a];
                const AggSoaPtrs &p = soa.ptrs[a];
                const uint32_t base = static_cast<uint32_t>(s_agg_off[a]) * total_slots;
                switch (ad.agg_op) {
                case TENZZA_AGG_OP_COUNT_STAR:
                case TENZZA_AGG_OP_COUNT: {
                    uint64_t acc = 0ULL;
                    for (uint32_t rp = 0u; rp < num_reps; ++rp) acc += s_pool[base + rp * ng + g].u;
                    if (acc != 0ULL) AtomicAddU64(&p.u64_a[g], acc);
                    break;
                }
                case TENZZA_AGG_OP_SUM_F64:
                case TENZZA_AGG_OP_VAR_SAMP:
                case TENZZA_AGG_OP_VAR_POP:
                case TENZZA_AGG_OP_STDDEV_SAMP:
                case TENZZA_AGG_OP_STDDEV_POP:
                case TENZZA_AGG_OP_AVG: {
                    double acc_d = 0.0;
                    uint64_t acc_c = 0ULL;
                    for (uint32_t rp = 0u; rp < num_reps; ++rp) {
                        const uint32_t sl = rp * ng + g;
                        const uint64_t c = s_pool[base + total_slots + sl].u;
                        if (c != 0ULL) {
                            acc_d = (acc_c == 0ULL) ? s_pool[base + sl].d : (acc_d + s_pool[base + sl].d);
                            acc_c += c;
                        }
                    }
                    if (acc_c != 0ULL) {
                        AtomicAddF64(&p.f64_a[g], acc_d);
                        AtomicAddU64(&p.u64_b[g], acc_c);
                    }
                    break;
                }
                case TENZZA_AGG_OP_MIN: {
                    uint64_t best = 0xFFFFFFFFFFFFFFFFULL;
                    uint64_t best_tag = 0ULL;
                    for (uint32_t rp = 0u; rp < num_reps; ++rp) {
                        const uint32_t sl = rp * ng + g;
                        const uint64_t t = s_pool[base + total_slots + sl].u;
                        if (t != 0ULL) {
                            const uint64_t v = s_pool[base + sl].u;
                            if (best_tag == 0ULL || v < best) best = v;
                            if (t > best_tag) best_tag = t;
                        }
                    }
                    if (best_tag != 0ULL) {
                        AtomicMinU64(&p.u64_a[g], best);
                        AtomicUpdateMinMaxTag(&p.u64_b[g], best_tag);
                    }
                    break;
                }
                case TENZZA_AGG_OP_MAX: {
                    uint64_t best = 0ULL;
                    uint64_t best_tag = 0ULL;
                    for (uint32_t rp = 0u; rp < num_reps; ++rp) {
                        const uint32_t sl = rp * ng + g;
                        const uint64_t t = s_pool[base + total_slots + sl].u;
                        if (t != 0ULL) {
                            const uint64_t v = s_pool[base + sl].u;
                            if (best_tag == 0ULL || v > best) best = v;
                            if (t > best_tag) best_tag = t;
                        }
                    }
                    if (best_tag != 0ULL) {
                        AtomicMaxU64(&p.u64_a[g], best);
                        AtomicUpdateMinMaxTag(&p.u64_b[g], best_tag);
                    }
                    break;
                }
                default:
                    break;
                }
            }
        }
        return;
    }

    const uint32_t comb_slots = SmemCombSetup(aggs, s_gid, s_pool, s_agg_off,
                                              /*bypass_varchar_mm=*/true);
    if (all_reg_coal && comb_slots > 0u) {
        const uint32_t comb_mask = comb_slots - 1u;
        uint32_t run_gid = kInvalidGroupId;
        uint64_t r_u0[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        uint64_t r_u1[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        double r_d0[4] = {0.0, 0.0, 0.0, 0.0};

        auto flush_comb_run = [&]() {
            if (run_gid == kInvalidGroupId) return;
            const uint32_t cs = (run_gid ^ (run_gid >> 8u)) & comb_mask;
            uint32_t owner = *reinterpret_cast<const volatile uint32_t *>(&s_gid[cs]);
            if (owner == kInvalidGroupId) {
                const uint32_t prev = atomicCAS(&s_gid[cs], kInvalidGroupId, run_gid);
                owner = (prev == kInvalidGroupId) ? run_gid : prev;
            }
            if (owner == run_gid) {
                ExtStdFlushRegRunToSlot(aggs, s_pool, s_agg_off, comb_slots, cs, r_u0, r_u1, r_d0);
            } else {
                ExtStdFlushRegRunToGlobal(aggs, soa, run_gid, r_u0, r_u1, r_d0);
            }
            for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
                r_u0[a] = 0ULL;
                r_u1[a] = 0ULL;
                r_d0[a] = 0.0;
            }
        };

        for (uint64_t r = row_begin + tid; r < row_end; r += kBlockThreads) {
            const uint32_t gid = d_row_gids[r];
            if (gid == kInvalidGroupId) continue;
            if (gid != run_gid) {
                flush_comb_run();
                run_gid = gid;
            }
            ExtStdAccumRowIntoRegs(aggs, static_cast<uint32_t>(r), r_u0, r_u1, r_d0);
        }
        flush_comb_run();
    } else {
        for (uint64_t r = row_begin + tid; r < row_end; r += kBlockThreads) {
            const uint32_t gid = d_row_gids[r];
            if (gid == kInvalidGroupId) continue;
            SmemCombAccumulateRow(aggs, soa, s_gid, s_pool, s_agg_off, comb_slots, gid,
                                  static_cast<uint32_t>(r), /*bypass_varchar_mm=*/true);
        }
    }
    SmemCombFlushToSoa(aggs, soa, s_gid, s_pool, s_agg_off, comb_slots,
                       /*bypass_varchar_mm=*/true);
}

// ---------------------------------------------------------------------------
// Precomputed-Mean Variance Pass 2 (Zero O(N) FP64 Divisions + SMEM Combiner)
// ---------------------------------------------------------------------------

__global__ void ExtVarComputeMeanKernel(uint64_t out_groups, const uint64_t *d_cnt,
                                        const double *d_sum, double *d_mean) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < out_groups;
         g += stride) {
        const uint64_t cnt = d_cnt[g];
        d_mean[g] = (cnt >= 2ULL) ? (d_sum[g] / static_cast<double>(cnt)) : 0.0;
    }
}

__global__ void ExtVarPass2UngroupedKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                           const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                           AggSoaPtrs dst, const double *d_mean) {
    const uint64_t cnt = dst.u64_b[0];
    if (cnt < 2ULL) return;
    const double mean = d_mean[0];
    const bool anchor_mode = NeedsVarianceAnchor(mean);

    __shared__ double s_m2[kBlockThreads];
    __shared__ double s_c[kBlockThreads];
    __shared__ uint8_t s_seen[kBlockThreads];

    const uint32_t tid = threadIdx.x;
    double l_m2 = 0.0;
    double l_c = 0.0;
    uint8_t l_seen = 0u;

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; r < num_rows;
         r += stride) {
        if (d_row_gids_or_null != nullptr) {
            if (d_row_gids_or_null[r] == kInvalidGroupId) continue;
        } else if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            continue;
        }
        if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, r)) continue;
        double xv = 0.0;
        if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) {
            uint32_t seg_hint = 0xFFFFFFFFu;
            const int64_t vlen = LoadVarcharTransformedLenDevWithHint(ad.val_col, r, seg_hint);
            if (vlen < 0LL) continue;
            xv = static_cast<double>(vlen);
        } else {
            if (!ColRowValid(ad.val_col, r)) continue;
            xv = LoadNumericAsDouble(ad.val_col, r);
        }
        if (anchor_mode) {
            (void)ObserveVarianceAnchor(dst, 0u, mean, xv);
            continue;
        }
        const double d = xv - mean;
        l_m2 += d * d;
        l_c += d;
        l_seen = 1u;
    }

    if (anchor_mode) return;
    s_m2[tid] = l_m2;
    s_c[tid] = l_c;
    s_seen[tid] = l_seen;
    __syncthreads();

    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s && s_seen[tid + s] != 0u) {
            if (s_seen[tid] == 0u) {
                s_m2[tid] = s_m2[tid + s];
                s_c[tid] = s_c[tid + s];
                s_seen[tid] = 1u;
            } else {
                s_m2[tid] += s_m2[tid + s];
                s_c[tid] += s_c[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0u && s_seen[0] != 0u) {
        AtomicAddF64(&dst.f64_b[0], s_m2[0]);
        AtomicAddF64(&dst.f64_c[0], s_c[0]);
    }
}

struct ExtVarPass2Batch {
    uint32_t num_lanes;
    GaggAggDesc ad[TENZZA_AGG_MAX_AGGS];
    AggSoaPtrs soa[TENZZA_AGG_MAX_AGGS];
    const double *d_mean[TENZZA_AGG_MAX_AGGS];
};

// Grouped (G > 1): precomputed means + portable SMEM combiner across all unique variance lanes.
__global__ void ExtVarPass2GroupedSmemKernel(ExtVarPass2Batch batch, const uint32_t *d_row_gids,
                                             uint64_t num_rows, uint64_t out_groups) {
    __shared__ uint32_t s_gid[kAggCombMaxSlots];
    __shared__ SmemWord64 s_pool[kAggCombPoolWords];

    const uint32_t tid = threadIdx.x;
    const uint32_t words_per_slot = batch.num_lanes * 2u;
    uint32_t comb_slots = kAggCombMaxSlots;
    while (comb_slots > 16u && (comb_slots * words_per_slot) > kAggCombPoolWords) {
        comb_slots >>= 1u;
    }

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    const bool use_reg_coal = (batch.num_lanes <= 4u);

    if (out_groups <= static_cast<uint64_t>(kAggCombMaxSlots) &&
        (out_groups * static_cast<uint64_t>(words_per_slot)) <=
            static_cast<uint64_t>(kAggCombPoolWords)) {
        // Direct-indexed replicated SMEM path (up to 8-way for small G, wave32/wave64 safe).
        const uint32_t ng = static_cast<uint32_t>(out_groups);
        uint32_t num_reps = 1u;
        if (8u * ng * words_per_slot <= kAggCombPoolWords) num_reps = 8u;
        else if (4u * ng * words_per_slot <= kAggCombPoolWords) num_reps = 4u;
        else if (2u * ng * words_per_slot <= kAggCombPoolWords) num_reps = 2u;
        const uint32_t total_slots = num_reps * ng;
        const uint32_t total_words = total_slots * words_per_slot;
        for (uint32_t i = tid; i < total_words; i += kBlockThreads) s_pool[i].u = 0ULL;
        __syncthreads();

        uint32_t rep = 0u;
        if (num_reps == 8u) rep = (tid >> 5u) & 7u;
        else if (num_reps == 4u) rep = (tid >> 6u) & 3u;
        else if (num_reps == 2u) rep = (tid >> 7u) & 1u;
        const uint32_t rep_base = rep * ng;

        if (use_reg_coal) {
            uint32_t run_gid = kInvalidGroupId;
            double run_mean[4] = {0.0, 0.0, 0.0, 0.0};
            uint8_t run_ok[4] = {0u, 0u, 0u, 0u};
            double r_m2[4] = {0.0, 0.0, 0.0, 0.0};
            double r_c[4] = {0.0, 0.0, 0.0, 0.0};
            uint8_t r_seen[4] = {0u, 0u, 0u, 0u};

            auto flush_run = [&]() {
                if (run_gid == kInvalidGroupId) return;
                const uint32_t sl = rep_base + run_gid;
                for (uint32_t l = 0u; l < batch.num_lanes; ++l) {
                    if (r_seen[l] != 0u) {
                        const uint32_t base = (l * 2u) * total_slots;
                        AtomicAddF64(&s_pool[base + sl].d, r_m2[l]);
                        AtomicAddF64(&s_pool[base + total_slots + sl].d, r_c[l]);
                        r_seen[l] = 0u;
                    }
                }
            };

            for (uint64_t r = row_begin + tid; r < row_end; r += kBlockThreads) {
                const uint32_t gid = d_row_gids[r];
                if (gid == kInvalidGroupId || gid >= ng) continue;
                if (gid != run_gid) {
                    flush_run();
                    run_gid = gid;
                    for (uint32_t l = 0u; l < batch.num_lanes; ++l) {
                        const uint8_t ok = (batch.soa[l].u64_b[gid] >= 2ULL) ? 1u : 0u;
                        run_ok[l] = ok;
                        run_mean[l] = ok ? batch.d_mean[l][gid] : 0.0;
                    }
                }
                for (uint32_t l = 0u; l < batch.num_lanes; ++l) {
                    if (run_ok[l] == 0u) continue;
                    const GaggAggDesc &ad = batch.ad[l];
                    if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, r)) continue;
                    double xv = 0.0;
                    if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) {
                        uint32_t seg_hint = 0xFFFFFFFFu;
                        const int64_t vlen =
                            LoadVarcharTransformedLenDevWithHint(ad.val_col, r, seg_hint);
                        if (vlen < 0LL) continue;
                        xv = static_cast<double>(vlen);
                    } else {
                        if (!ColRowValid(ad.val_col, r)) continue;
                        xv = LoadNumericAsDouble(ad.val_col, r);
                    }
                    const double mean = run_mean[l];
                    if (ObserveVarianceAnchor(batch.soa[l], gid, mean, xv)) continue;
                    const double d = xv - mean;
                    if (r_seen[l] == 0u) {
                        r_m2[l] = d * d;
                        r_c[l] = d;
                        r_seen[l] = 1u;
                    } else {
                        r_m2[l] += d * d;
                        r_c[l] += d;
                    }
                }
            }
            flush_run();
        } else {
            for (uint64_t r = row_begin + tid; r < row_end; r += kBlockThreads) {
                const uint32_t gid = d_row_gids[r];
                if (gid == kInvalidGroupId || gid >= ng) continue;
                const uint32_t sl = rep_base + gid;
                for (uint32_t l = 0u; l < batch.num_lanes; ++l) {
                    const GaggAggDesc &ad = batch.ad[l];
                    if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, r)) continue;
                    const AggSoaPtrs &p = batch.soa[l];
                    if (p.u64_b[gid] < 2ULL) continue;
                    double xv = 0.0;
                    if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) {
                        uint32_t seg_hint = 0xFFFFFFFFu;
                        const int64_t vlen =
                            LoadVarcharTransformedLenDevWithHint(ad.val_col, r, seg_hint);
                        if (vlen < 0LL) continue;
                        xv = static_cast<double>(vlen);
                    } else {
                        if (!ColRowValid(ad.val_col, r)) continue;
                        xv = LoadNumericAsDouble(ad.val_col, r);
                    }
                    const double mean = batch.d_mean[l][gid];
                    if (ObserveVarianceAnchor(p, gid, mean, xv)) continue;
                    const double d = xv - mean;
                    const uint32_t base = (l * 2u) * total_slots;
                    AtomicAddF64(&s_pool[base + sl].d, d * d);
                    AtomicAddF64(&s_pool[base + total_slots + sl].d, d);
                }
            }
        }
        __syncthreads();
        for (uint32_t g = tid; g < ng; g += kBlockThreads) {
            for (uint32_t l = 0u; l < batch.num_lanes; ++l) {
                const uint32_t base = (l * 2u) * total_slots;
                double sum_b = 0.0;
                double sum_c = 0.0;
                bool any_b = false;
                bool any_c = false;
                for (uint32_t rp = 0u; rp < num_reps; ++rp) {
                    const uint32_t sl = rp * ng + g;
                    const SmemWord64 sb = s_pool[base + sl];
                    const SmemWord64 sc = s_pool[base + total_slots + sl];
                    if (sb.u != 0ULL) {
                        sum_b = any_b ? (sum_b + sb.d) : sb.d;
                        any_b = true;
                    }
                    if (sc.u != 0ULL) {
                        sum_c = any_c ? (sum_c + sc.d) : sc.d;
                        any_c = true;
                    }
                }
                if (any_b) AtomicAddF64(&batch.soa[l].f64_b[g], sum_b);
                if (any_c) AtomicAddF64(&batch.soa[l].f64_c[g], sum_c);
            }
        }
        return;
    }

    const uint32_t total_words = comb_slots * words_per_slot;
    for (uint32_t i = tid; i < total_words; i += kBlockThreads) s_pool[i].u = 0ULL;
    for (uint32_t sl = tid; sl < comb_slots; sl += kBlockThreads) s_gid[sl] = kInvalidGroupId;
    __syncthreads();

    const uint32_t comb_mask = comb_slots - 1u;
    if (use_reg_coal) {
        uint32_t run_gid = kInvalidGroupId;
        double run_mean[4] = {0.0, 0.0, 0.0, 0.0};
        uint8_t run_ok[4] = {0u, 0u, 0u, 0u};
        double r_m2[4] = {0.0, 0.0, 0.0, 0.0};
        double r_c[4] = {0.0, 0.0, 0.0, 0.0};
        uint8_t r_seen[4] = {0u, 0u, 0u, 0u};

        auto flush_comb_run = [&]() {
            if (run_gid == kInvalidGroupId) return;
            const uint32_t gid = run_gid;
            const uint32_t cs = (gid ^ (gid >> 8u)) & comb_mask;
            uint32_t owner = *reinterpret_cast<const volatile uint32_t *>(&s_gid[cs]);
            if (owner == kInvalidGroupId) {
                const uint32_t prev = atomicCAS(&s_gid[cs], kInvalidGroupId, gid);
                owner = (prev == kInvalidGroupId) ? gid : prev;
            }
            const bool hit_smem = (owner == gid);
            for (uint32_t l = 0u; l < batch.num_lanes; ++l) {
                if (r_seen[l] == 0u) continue;
                if (hit_smem) {
                    const uint32_t base = (l * 2u) * comb_slots;
                    AtomicAddF64(&s_pool[base + cs].d, r_m2[l]);
                    AtomicAddF64(&s_pool[base + comb_slots + cs].d, r_c[l]);
                } else {
                    AtomicAddF64(&batch.soa[l].f64_b[gid], r_m2[l]);
                    AtomicAddF64(&batch.soa[l].f64_c[gid], r_c[l]);
                }
                r_seen[l] = 0u;
            }
        };

        for (uint64_t r = row_begin + tid; r < row_end; r += kBlockThreads) {
            const uint32_t gid = d_row_gids[r];
            if (gid == kInvalidGroupId || static_cast<uint64_t>(gid) >= out_groups) continue;
            if (gid != run_gid) {
                flush_comb_run();
                run_gid = gid;
                for (uint32_t l = 0u; l < batch.num_lanes; ++l) {
                    const uint8_t ok = (batch.soa[l].u64_b[gid] >= 2ULL) ? 1u : 0u;
                    run_ok[l] = ok;
                    run_mean[l] = ok ? batch.d_mean[l][gid] : 0.0;
                }
            }
            for (uint32_t l = 0u; l < batch.num_lanes; ++l) {
                if (run_ok[l] == 0u) continue;
                const GaggAggDesc &ad = batch.ad[l];
                if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, r)) continue;
                double xv = 0.0;
                if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) {
                    uint32_t seg_hint = 0xFFFFFFFFu;
                    const int64_t vlen =
                        LoadVarcharTransformedLenDevWithHint(ad.val_col, r, seg_hint);
                    if (vlen < 0LL) continue;
                    xv = static_cast<double>(vlen);
                } else {
                    if (!ColRowValid(ad.val_col, r)) continue;
                    xv = LoadNumericAsDouble(ad.val_col, r);
                }
                const double mean = run_mean[l];
                if (ObserveVarianceAnchor(batch.soa[l], gid, mean, xv)) continue;
                const double d = xv - mean;
                if (r_seen[l] == 0u) {
                    r_m2[l] = d * d;
                    r_c[l] = d;
                    r_seen[l] = 1u;
                } else {
                    r_m2[l] += d * d;
                    r_c[l] += d;
                }
            }
        }
        flush_comb_run();
    } else {
        for (uint64_t r = row_begin + tid; r < row_end; r += kBlockThreads) {
            const uint32_t gid = d_row_gids[r];
            if (gid == kInvalidGroupId || static_cast<uint64_t>(gid) >= out_groups) continue;
            const uint32_t cs = (gid ^ (gid >> 8u)) & comb_mask;
            uint32_t owner = *reinterpret_cast<const volatile uint32_t *>(&s_gid[cs]);
            if (owner == kInvalidGroupId) {
                const uint32_t prev = atomicCAS(&s_gid[cs], kInvalidGroupId, gid);
                owner = (prev == kInvalidGroupId) ? gid : prev;
            }
            const bool hit_smem = (owner == gid);
            for (uint32_t l = 0u; l < batch.num_lanes; ++l) {
                const GaggAggDesc &ad = batch.ad[l];
                if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, r)) continue;
                const AggSoaPtrs &p = batch.soa[l];
                if (p.u64_b[gid] < 2ULL) continue;
                double xv = 0.0;
                if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) {
                    uint32_t seg_hint = 0xFFFFFFFFu;
                    const int64_t vlen =
                        LoadVarcharTransformedLenDevWithHint(ad.val_col, r, seg_hint);
                    if (vlen < 0LL) continue;
                    xv = static_cast<double>(vlen);
                } else {
                    if (!ColRowValid(ad.val_col, r)) continue;
                    xv = LoadNumericAsDouble(ad.val_col, r);
                }
                const double mean = batch.d_mean[l][gid];
                if (ObserveVarianceAnchor(p, gid, mean, xv)) continue;
                const double d = xv - mean;
                if (hit_smem) {
                    const uint32_t base = (l * 2u) * comb_slots;
                    AtomicAddF64(&s_pool[base + cs].d, d * d);
                    AtomicAddF64(&s_pool[base + comb_slots + cs].d, d);
                } else {
                    AtomicAddF64(&p.f64_b[gid], d * d);
                    AtomicAddF64(&p.f64_c[gid], d);
                }
            }
        }
    }
    __syncthreads();

    for (uint32_t cs = tid; cs < comb_slots; cs += kBlockThreads) {
        const uint32_t gid = s_gid[cs];
        if (gid == kInvalidGroupId) continue;
        for (uint32_t l = 0u; l < batch.num_lanes; ++l) {
            const uint32_t base = (l * 2u) * comb_slots;
            const SmemWord64 sb = s_pool[base + cs];
            const SmemWord64 sc = s_pool[base + comb_slots + cs];
            if (sb.u != 0ULL) AtomicAddF64(&batch.soa[l].f64_b[gid], sb.d);
            if (sc.u != 0ULL) AtomicAddF64(&batch.soa[l].f64_c[gid], sc.d);
        }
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
        if (i < out_groups && ad.agg_op == TENZZA_AGG_OP_AVG && ad.is_int_avg &&
            dst_dtype == TENZZA_DTYPE_I64) {
            const uint64_t n = p.u64_d[i];
            static_cast<int64_t *>(dst_data)[i] =
                n ? tenzza::runtime::temporal::AverageTicks(p.u64_a[i], p.u64_b[i], n) : 0;
            vf = n ? 1u : 0u;
        } else if (i < out_groups) {
            vf = FinalizeSingleAggToDst(ad, p, static_cast<uint32_t>(i), i, 0u, dst_data,
                                        dst_dtype, d_overflow);
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, d_any_null);
    }
}

// ---------------------------------------------------------------------------
// Portable SMEM Pre-Aggregated BOOL_AND / BOOL_OR & BIT_AND / BIT_OR / BIT_XOR
// ---------------------------------------------------------------------------

__global__ void ExtScalarBoolKernel(GaggDeviceCol val_col, const uint64_t *global_filter,
                                    const uint64_t *agg_filter, const uint32_t *d_row_gids_or_null,
                                    uint64_t num_rows, uint32_t *d_state) {
    __shared__ uint32_t s_st[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t acc = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; r < num_rows;
         r += stride) {
        if (!ExtScalarRowPasses(global_filter, agg_filter, d_row_gids_or_null, r)) continue;
        if (!ColRowValid(val_col, r)) continue;
        acc |= 1u | (LoadAsBoolNonZero(val_col, r) ? 4u : 2u);
        if (acc == 7u) break;
    }
    s_st[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_st[tid] |= s_st[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_st[0] != 0u) atomicOr(&d_state[0], s_st[0]);
}

__global__ void ExtBoolAggSmemKernel(GaggDeviceCol val_col, const uint64_t *agg_filter,
                                     const uint32_t *d_row_gids, uint64_t num_rows,
                                     uint64_t out_groups, uint32_t *d_state) {
    __shared__ uint32_t s_gid[kExtBoolCombSlots];
    __shared__ uint32_t s_st[kExtBoolCombSlots];

    const uint32_t tid = threadIdx.x;
    const bool direct_smem = (out_groups <= static_cast<uint64_t>(kExtBoolCombSlots));
    const uint32_t init_slots =
        direct_smem ? static_cast<uint32_t>(out_groups) : kExtBoolCombSlots;
    for (uint32_t i = tid; i < init_slots; i += kBlockThreads) {
        s_gid[i] = direct_smem ? i : kInvalidGroupId;
        s_st[i] = 0u;
    }
    __syncthreads();

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; r < num_rows;
         r += stride) {
        const uint32_t gid = d_row_gids[r];
        if (gid == kInvalidGroupId || static_cast<uint64_t>(gid) >= out_groups) continue;
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValid(val_col, r)) continue;
        const uint32_t bits = 1u | (LoadAsBoolNonZero(val_col, r) ? 4u : 2u);
        if (direct_smem) {
            if ((*reinterpret_cast<const volatile uint32_t *>(&s_st[gid]) & bits) != bits) {
                atomicOr(&s_st[gid], bits);
            }
        } else {
            const uint32_t cs = (gid ^ (gid >> 9u)) & (kExtBoolCombSlots - 1u);
            uint32_t owner = *reinterpret_cast<const volatile uint32_t *>(&s_gid[cs]);
            if (owner == kInvalidGroupId) {
                const uint32_t prev = atomicCAS(&s_gid[cs], kInvalidGroupId, gid);
                owner = (prev == kInvalidGroupId) ? gid : prev;
            }
            if (owner == gid) {
                if ((*reinterpret_cast<const volatile uint32_t *>(&s_st[cs]) & bits) != bits) {
                    atomicOr(&s_st[cs], bits);
                }
            } else {
                const uint32_t cur = *reinterpret_cast<const volatile uint32_t *>(&d_state[gid]);
                if ((cur & bits) != bits) atomicOr(&d_state[gid], bits);
            }
        }
    }
    __syncthreads();

    for (uint32_t i = tid; i < init_slots; i += kBlockThreads) {
        const uint32_t st = s_st[i];
        if (st != 0u) {
            const uint32_t gid = s_gid[i];
            if (gid != kInvalidGroupId) atomicOr(&d_state[gid], st);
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

__global__ void ExtBitAgg64SmemKernel(GaggDeviceCol val_col, const uint64_t *agg_filter,
                                      const uint32_t *d_row_gids, uint64_t num_rows,
                                      uint64_t out_groups, int32_t agg_op, uint64_t *d_acc,
                                      uint32_t *d_seen) {
    __shared__ uint32_t s_gid[kExtBitCombSlots];
    __shared__ uint64_t s_acc[kExtBitCombSlots];
    __shared__ uint32_t s_seen[kExtBitCombSlots];

    const uint32_t tid = threadIdx.x;
    const uint64_t id_val = (agg_op == TENZZA_AGG_OP_BIT_AND) ? ~0ULL : 0ULL;
    const bool direct_smem = (out_groups <= static_cast<uint64_t>(kExtBitCombSlots));
    const uint32_t init_slots =
        direct_smem ? static_cast<uint32_t>(out_groups) : kExtBitCombSlots;
    for (uint32_t i = tid; i < init_slots; i += kBlockThreads) {
        s_gid[i] = direct_smem ? i : kInvalidGroupId;
        s_acc[i] = id_val;
        s_seen[i] = 0u;
    }
    __syncthreads();

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; r < num_rows;
         r += stride) {
        const uint32_t gid = d_row_gids[r];
        if (gid == kInvalidGroupId || static_cast<uint64_t>(gid) >= out_groups) continue;
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValid(val_col, r)) continue;
        const uint64_t bits = LoadIntRawBits64(val_col, r);

        uint32_t cs = gid;
        bool hit_smem = direct_smem;
        if (!direct_smem) {
            cs = (gid ^ (gid >> 8u)) & (kExtBitCombSlots - 1u);
            uint32_t owner = *reinterpret_cast<const volatile uint32_t *>(&s_gid[cs]);
            if (owner == kInvalidGroupId) {
                const uint32_t prev = atomicCAS(&s_gid[cs], kInvalidGroupId, gid);
                owner = (prev == kInvalidGroupId) ? gid : prev;
            }
            hit_smem = (owner == gid);
        }

        if (hit_smem) {
            if (agg_op == TENZZA_AGG_OP_BIT_AND) {
                const uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(&s_acc[cs]);
                if ((cur & bits) != cur) AtomicAndU64(&s_acc[cs], bits);
            } else if (agg_op == TENZZA_AGG_OP_BIT_OR) {
                const uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(&s_acc[cs]);
                if ((cur | bits) != cur) AtomicOrU64(&s_acc[cs], bits);
            } else {
                if (bits != 0ULL) AtomicXorU64(&s_acc[cs], bits);
            }
            if (*reinterpret_cast<const volatile uint32_t *>(&s_seen[cs]) == 0u) {
                atomicOr(&s_seen[cs], 1u);
            }
        } else {
            if (agg_op == TENZZA_AGG_OP_BIT_AND) {
                const uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(&d_acc[gid]);
                if ((cur & bits) != cur) AtomicAndU64(&d_acc[gid], bits);
            } else if (agg_op == TENZZA_AGG_OP_BIT_OR) {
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
    __syncthreads();

    for (uint32_t i = tid; i < init_slots; i += kBlockThreads) {
        if (s_seen[i] != 0u) {
            const uint32_t gid = s_gid[i];
            if (gid != kInvalidGroupId) {
                const uint64_t val = s_acc[i];
                if (agg_op == TENZZA_AGG_OP_BIT_AND) {
                    if (val != ~0ULL) AtomicAndU64(&d_acc[gid], val);
                } else if (agg_op == TENZZA_AGG_OP_BIT_OR) {
                    if (val != 0ULL) AtomicOrU64(&d_acc[gid], val);
                } else {
                    if (val != 0ULL) AtomicXorU64(&d_acc[gid], val);
                }
                if (*reinterpret_cast<const volatile uint32_t *>(&d_seen[gid]) == 0u) {
                    atomicOr(&d_seen[gid], 1u);
                }
            }
        }
    }
}

__global__ void ExtBitAgg128SmemKernel(GaggDeviceCol val_col, const uint64_t *agg_filter,
                                       const uint32_t *d_row_gids, uint64_t num_rows,
                                       uint64_t out_groups, int32_t agg_op, uint64_t *d_lo,
                                       uint64_t *d_hi, uint32_t *d_seen) {
    __shared__ uint32_t s_gid[kExtBitCombSlots];
    __shared__ uint64_t s_lo[kExtBitCombSlots];
    __shared__ uint64_t s_hi[kExtBitCombSlots];
    __shared__ uint32_t s_seen[kExtBitCombSlots];

    const uint32_t tid = threadIdx.x;
    const uint64_t id_val = (agg_op == TENZZA_AGG_OP_BIT_AND) ? ~0ULL : 0ULL;
    const bool direct_smem = (out_groups <= static_cast<uint64_t>(kExtBitCombSlots));
    const uint32_t init_slots =
        direct_smem ? static_cast<uint32_t>(out_groups) : kExtBitCombSlots;
    for (uint32_t i = tid; i < init_slots; i += kBlockThreads) {
        s_gid[i] = direct_smem ? i : kInvalidGroupId;
        s_lo[i] = id_val;
        s_hi[i] = id_val;
        s_seen[i] = 0u;
    }
    __syncthreads();

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; r < num_rows;
         r += stride) {
        const uint32_t gid = d_row_gids[r];
        if (gid == kInvalidGroupId || static_cast<uint64_t>(gid) >= out_groups) continue;
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValid(val_col, r)) continue;
        const auto v = LoadNumericAsI128Fixed(val_col, r);
        const uint64_t v_hi = static_cast<uint64_t>(v.hi);

        uint32_t cs = gid;
        bool hit_smem = direct_smem;
        if (!direct_smem) {
            cs = (gid ^ (gid >> 8u)) & (kExtBitCombSlots - 1u);
            uint32_t owner = *reinterpret_cast<const volatile uint32_t *>(&s_gid[cs]);
            if (owner == kInvalidGroupId) {
                const uint32_t prev = atomicCAS(&s_gid[cs], kInvalidGroupId, gid);
                owner = (prev == kInvalidGroupId) ? gid : prev;
            }
            hit_smem = (owner == gid);
        }

        uint64_t *dst_lo = hit_smem ? &s_lo[cs] : &d_lo[gid];
        uint64_t *dst_hi = hit_smem ? &s_hi[cs] : &d_hi[gid];
        uint32_t *dst_seen = hit_smem ? &s_seen[cs] : &d_seen[gid];
        if (agg_op == TENZZA_AGG_OP_BIT_AND) {
            AtomicAndU64(dst_lo, v.lo);
            AtomicAndU64(dst_hi, v_hi);
        } else if (agg_op == TENZZA_AGG_OP_BIT_OR) {
            AtomicOrU64(dst_lo, v.lo);
            AtomicOrU64(dst_hi, v_hi);
        } else {
            if (v.lo != 0ULL) AtomicXorU64(dst_lo, v.lo);
            if (v_hi != 0ULL) AtomicXorU64(dst_hi, v_hi);
        }
        if (*reinterpret_cast<const volatile uint32_t *>(dst_seen) == 0u) atomicOr(dst_seen, 1u);
    }
    __syncthreads();

    for (uint32_t i = tid; i < init_slots; i += kBlockThreads) {
        if (s_seen[i] != 0u) {
            const uint32_t gid = s_gid[i];
            if (gid != kInvalidGroupId) {
                PublishExtBits(agg_op, &d_lo[gid], s_lo[i]);
                PublishExtBits(agg_op, &d_hi[gid], s_hi[i]);
                if (*reinterpret_cast<const volatile uint32_t *>(&d_seen[gid]) == 0u) {
                    atomicOr(&d_seen[gid], 1u);
                }
            }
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

__global__ void ExtFinalizeBitAgg128Kernel(const uint64_t *d_lo, const uint64_t *d_hi,
                                           const uint32_t *d_seen, uint64_t out_groups,
                                           TenzzaI128 *dst_data, uint64_t *dst_valid,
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
                dst_data[i] = TenzzaI128{d_lo[i], static_cast<int64_t>(d_hi[i])};
                vf = 1u;
            } else {
                dst_data[i] = TenzzaI128{0ULL, 0LL};
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, d_any_null);
    }
}

// ---------------------------------------------------------------------------
// Portable SMEM Pre-Aggregated ARG_MIN / ARG_MAX / ARG_MIN_NULL / ARG_MAX_NULL
// ---------------------------------------------------------------------------

// Wait-free CAS loop with monotone prefix/key fast-reject and deterministic min row_id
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

__device__ inline bool ArgMinMaxBetter(const GaggDeviceCol &ord_col, bool min_mode,
                                       bool ord_exact64, uint32_t row_a, uint64_t key_a,
                                       uint32_t row_b, uint64_t key_b) {
    if (row_b == kEmptyRowId) return true;
    if (ord_exact64) {
        if (key_a != key_b) return min_mode ? (key_a < key_b) : (key_a > key_b);
        return row_a < row_b;
    }
    if (ord_col.dtype == TENZZA_DTYPE_VARCHAR && key_a != key_b) {
        return min_mode ? (key_a < key_b) : (key_a > key_b);
    }
    const int cmp = CompareSingleValuesNonNullNoInline(ord_col, row_a, row_b);
    if (cmp != 0) return min_mode ? (cmp < 0) : (cmp > 0);
    return row_a < row_b;
}

// Ungrouped (G == 1): register reduction + portable SMEM tree reduction -> 1 atomic per block.
__global__ void ExtArgMinMaxUngroupedKernel(GaggDeviceCol val_col, GaggDeviceCol ord_col,
                                            const uint64_t *global_filter,
                                            const uint64_t *agg_filter,
                                            const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                            uint8_t is_min, uint8_t use_bound, uint8_t ord_exact64,
                                            bool skip_null_value, uint32_t *d_best_row,
                                            uint64_t *d_best_bound_or_null) {
    __shared__ uint32_t s_row[kBlockThreads];
    __shared__ uint64_t s_key[kBlockThreads];

    const bool min_mode = (is_min != 0u);
    const bool bound_on = (use_bound != 0u);
    const bool exact64 = (ord_exact64 != 0u);
    const bool ord_is_varchar = (ord_col.dtype == TENZZA_DTYPE_VARCHAR);
    const uint32_t tid = threadIdx.x;

    uint32_t best_r = kEmptyRowId;
    uint64_t best_k = min_mode ? ~0ULL : 0ULL;

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; r < num_rows;
         r += stride) {
        if (!ExtScalarRowPasses(global_filter, agg_filter, d_row_gids_or_null, r)) continue;
        if (skip_null_value && !ColRowValid(val_col, r)) continue;
        uint64_t cand_k = 0ULL;
        if (ord_is_varchar) {
            if (!ReadVarcharBe64PrefixAndValid(ord_col, r, cand_k)) continue;
        } else {
            if (!ColRowValid(ord_col, r)) continue;
            if (bound_on) cand_k = EncodeTotalOrderKey64Fixed(ord_col, r);
        }
        const uint32_t r32 = static_cast<uint32_t>(r);
        if (best_r != kEmptyRowId && bound_on) {
            if (min_mode ? (cand_k > best_k) : (cand_k < best_k)) continue;
        }
        if (ArgMinMaxBetter(ord_col, min_mode, exact64, r32, cand_k, best_r, best_k)) {
            best_r = r32;
            best_k = cand_k;
        }
    }

    s_row[tid] = best_r;
    s_key[tid] = best_k;
    __syncthreads();

    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            const uint32_t o_r = s_row[tid + s];
            if (o_r != kEmptyRowId) {
                const uint64_t o_k = s_key[tid + s];
                if (ArgMinMaxBetter(ord_col, min_mode, exact64, o_r, o_k, s_row[tid], s_key[tid])) {
                    s_row[tid] = o_r;
                    s_key[tid] = o_k;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0u && s_row[0] != kEmptyRowId) {
        AtomicArgMinMaxRowId(&d_best_row[0],
                             (bound_on && d_best_bound_or_null != nullptr)
                                 ? &d_best_bound_or_null[0]
                                 : nullptr,
                             s_row[0], s_key[0], ord_col, min_mode,
                             bound_on && d_best_bound_or_null != nullptr);
    }
}

// Grouped (G > 1) <= 32-bit order key fast path: pack (key32_dir, row_id) into one uint64_t
// and reduce via single-instruction AtomicMinU64 with a 256-slot portable SMEM combiner.
__global__ void ExtArgMinMaxPacked32SmemKernel(GaggDeviceCol val_col, GaggDeviceCol ord_col,
                                               const uint64_t *agg_filter,
                                               const uint32_t *d_row_gids, uint64_t num_rows,
                                               uint64_t out_groups, uint8_t is_min,
                                               bool skip_null_value, uint64_t *d_packed_best) {
    __shared__ uint32_t s_gid[kExtArgCombSlots];
    __shared__ uint64_t s_best[kExtArgCombSlots];

    const uint32_t tid = threadIdx.x;
    const bool min_mode = (is_min != 0u);
    const bool direct_smem = (out_groups <= static_cast<uint64_t>(kExtArgCombSlots));
    const uint32_t init_slots =
        direct_smem ? static_cast<uint32_t>(out_groups) : kExtArgCombSlots;
    for (uint32_t i = tid; i < init_slots; i += kBlockThreads) {
        s_gid[i] = direct_smem ? i : kInvalidGroupId;
        s_best[i] = ~0ULL;
    }
    __syncthreads();

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; r < num_rows;
         r += stride) {
        const uint32_t gid = d_row_gids[r];
        if (gid == kInvalidGroupId || static_cast<uint64_t>(gid) >= out_groups) continue;
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (skip_null_value && !ColRowValid(val_col, r)) continue;
        if (!ColRowValid(ord_col, r)) continue;

        const uint32_t k32 = static_cast<uint32_t>(EncodeTotalOrderKey64Fixed(ord_col, r));
        const uint32_t dir_k = min_mode ? k32 : (~k32);
        const uint64_t packed = (static_cast<uint64_t>(dir_k) << 32u) | static_cast<uint32_t>(r);

        if (direct_smem) {
            AtomicMinU64(&s_best[gid], packed);
        } else {
            const uint32_t cs = (gid ^ (gid >> 8u)) & (kExtArgCombSlots - 1u);
            uint32_t owner = *reinterpret_cast<const volatile uint32_t *>(&s_gid[cs]);
            if (owner == kInvalidGroupId) {
                const uint32_t prev = atomicCAS(&s_gid[cs], kInvalidGroupId, gid);
                owner = (prev == kInvalidGroupId) ? gid : prev;
            }
            if (owner == gid) AtomicMinU64(&s_best[cs], packed);
            else AtomicMinU64(&d_packed_best[gid], packed);
        }
    }
    __syncthreads();

    for (uint32_t i = tid; i < init_slots; i += kBlockThreads) {
        const uint64_t best = s_best[i];
        if (best != ~0ULL) {
            const uint32_t gid = s_gid[i];
            if (gid != kInvalidGroupId) AtomicMinU64(&d_packed_best[gid], best);
        }
    }
}

__global__ void ExtUnpackArgBestRowKernel(const uint64_t *d_packed_best, uint64_t out_groups,
                                          uint32_t *d_best_row) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < out_groups;
         g += stride) {
        const uint64_t p = d_packed_best[g];
        d_best_row[g] = (p == ~0ULL) ? kEmptyRowId : static_cast<uint32_t>(p & 0xFFFFFFFFULL);
    }
}

// Grouped (G > 1) general 64-bit / I128 / VARCHAR order key: 256-slot SMEM combiner
// with monotone bound fast-reject and lock-free CAS flush.
__global__ void ExtArgMinMaxGroupedSmemKernel(GaggDeviceCol val_col, GaggDeviceCol ord_col,
                                              const uint64_t *agg_filter,
                                              const uint32_t *d_row_gids, uint64_t num_rows,
                                              uint64_t out_groups, uint8_t is_min,
                                              uint8_t use_bound, bool skip_null_value,
                                              uint32_t *d_best_row,
                                              uint64_t *d_best_bound_or_null) {
    __shared__ uint32_t s_gid[kExtArgCombSlots];
    __shared__ uint32_t s_row[kExtArgCombSlots];
    __shared__ uint64_t s_bound[kExtArgCombSlots];

    const uint32_t tid = threadIdx.x;
    const bool min_mode = (is_min != 0u);
    const bool bound_on = (use_bound != 0u && d_best_bound_or_null != nullptr);
    const bool ord_is_varchar = (ord_col.dtype == TENZZA_DTYPE_VARCHAR);
    const uint64_t init_b = min_mode ? ~0ULL : 0ULL;
    const bool direct_smem = (out_groups <= static_cast<uint64_t>(kExtArgCombSlots));
    const uint32_t init_slots =
        direct_smem ? static_cast<uint32_t>(out_groups) : kExtArgCombSlots;

    for (uint32_t i = tid; i < init_slots; i += kBlockThreads) {
        s_gid[i] = direct_smem ? i : kInvalidGroupId;
        s_row[i] = kEmptyRowId;
        s_bound[i] = init_b;
    }
    __syncthreads();

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; r < num_rows;
         r += stride) {
        const uint32_t gid = d_row_gids[r];
        if (gid == kInvalidGroupId || static_cast<uint64_t>(gid) >= out_groups) continue;
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (skip_null_value && !ColRowValid(val_col, r)) continue;
        uint64_t cand_b = 0ULL;
        if (ord_is_varchar) {
            if (!ReadVarcharBe64PrefixAndValid(ord_col, r, cand_b)) continue;
        } else {
            if (!ColRowValid(ord_col, r)) continue;
            if (bound_on) cand_b = EncodeTotalOrderKey64Fixed(ord_col, r);
        }
        if (bound_on) {
            const uint64_t gb =
                *reinterpret_cast<const volatile uint64_t *>(&d_best_bound_or_null[gid]);
            if (min_mode ? (cand_b > gb) : (cand_b < gb)) continue;
        }
        uint32_t cs = gid;
        bool hit_smem = direct_smem;
        if (!direct_smem) {
            cs = (gid ^ (gid >> 8u)) & (kExtArgCombSlots - 1u);
            uint32_t owner = *reinterpret_cast<const volatile uint32_t *>(&s_gid[cs]);
            if (owner == kInvalidGroupId) {
                const uint32_t prev = atomicCAS(&s_gid[cs], kInvalidGroupId, gid);
                owner = (prev == kInvalidGroupId) ? gid : prev;
            }
            hit_smem = (owner == gid);
        }
        if (hit_smem) {
            AtomicArgMinMaxRowId(&s_row[cs], bound_on ? &s_bound[cs] : nullptr,
                                 static_cast<uint32_t>(r), cand_b, ord_col, min_mode, bound_on);
        } else {
            AtomicArgMinMaxRowId(&d_best_row[gid],
                                 bound_on ? &d_best_bound_or_null[gid] : nullptr,
                                 static_cast<uint32_t>(r), cand_b, ord_col, min_mode, bound_on);
        }
    }
    __syncthreads();

    for (uint32_t i = tid; i < init_slots; i += kBlockThreads) {
        const uint32_t best_r = s_row[i];
        if (best_r != kEmptyRowId) {
            const uint32_t gid = s_gid[i];
            if (gid != kInvalidGroupId) {
                uint64_t b = 0ULL;
                if (bound_on) {
                    if (ord_is_varchar) (void)ReadVarcharBe64PrefixAndValid(ord_col, best_r, b);
                    else b = EncodeTotalOrderKey64Fixed(ord_col, best_r);
                }
                AtomicArgMinMaxRowId(&d_best_row[gid],
                                     bound_on ? &d_best_bound_or_null[gid] : nullptr, best_r, b,
                                     ord_col, min_mode, bound_on);
            }
        }
    }
}

inline int32_t EvalArgMinMaxAgg(hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &ad,
                                const GaggDeviceCol &ord_col, const uint64_t *d_global_filter,
                                const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                uint64_t out_groups, TenzzaColumnView *dst,
                                ScratchBudgetTracker &tracker) {
    const bool is_min =
        ad.agg_op == TENZZA_AGG_OP_ARG_MIN || ad.agg_op == TENZZA_AGG_OP_ARG_MIN_NULL;
    const bool skip_null = ad.agg_op == TENZZA_AGG_OP_ARG_MIN || ad.agg_op == TENZZA_AGG_OP_ARG_MAX;
    const bool ord_exact64 = IsFixed64EncodableDType(ord_col.dtype);
    const bool use_bound = ord_exact64 || (ord_col.dtype == TENZZA_DTYPE_VARCHAR);
    const uint64_t *agg_filter = ad.has_filter ? ad.filter_bits : nullptr;

    DeviceBuf d_best_row;
    if (!d_best_row.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }

    if (num_rows == 0ULL) {
        if (HipFail(hipMemsetAsync(d_best_row.ptr, 0xFF,
                                   static_cast<size_t>(out_groups) * sizeof(uint32_t), stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        return GatherSingleColumnByRowIds(stream, h_meta, ad.val_col, d_best_row.As<uint32_t>(),
                                          out_groups, dst, tracker);
    }

    const uint32_t rgrid =
        std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));

    if (out_groups == 1ULL) {
        DeviceBuf d_best_bound;
        if (HipFail(hipMemsetAsync(d_best_row.ptr, 0xFF, sizeof(uint32_t), stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (use_bound) {
            if (!d_best_bound.Alloc(sizeof(uint64_t), &tracker) ||
                HipFail(hipMemsetAsync(d_best_bound.ptr, is_min ? 0xFF : 0x00, sizeof(uint64_t),
                                       stream))) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
        }
        ExtArgMinMaxUngroupedKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, ord_col, d_global_filter, agg_filter, d_row_gids_or_null, num_rows,
            is_min ? 1u : 0u, use_bound ? 1u : 0u, ord_exact64 ? 1u : 0u, skip_null,
            d_best_row.As<uint32_t>(), use_bound ? d_best_bound.As<uint64_t>() : nullptr);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    } else if (Is32BitOrNarrowerDType(ord_col.dtype) && d_row_gids_or_null != nullptr) {
        DeviceBuf d_packed;
        if (!d_packed.Alloc(static_cast<size_t>(out_groups) * sizeof(uint64_t), &tracker) ||
            HipFail(hipMemsetAsync(d_packed.ptr, 0xFF,
                                   static_cast<size_t>(out_groups) * sizeof(uint64_t), stream))) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        ExtArgMinMaxPacked32SmemKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, ord_col, agg_filter, d_row_gids_or_null, num_rows, out_groups,
            is_min ? 1u : 0u, skip_null, d_packed.As<uint64_t>());
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
        ExtUnpackArgBestRowKernel<<<ggrid, kBlockThreads, 0, stream>>>(
            d_packed.As<uint64_t>(), out_groups, d_best_row.As<uint32_t>());
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    } else {
        if (d_row_gids_or_null == nullptr) return TENZZA_AGG_ERR_INVALID_ARG;
        DeviceBuf d_best_bound;
        if (HipFail(hipMemsetAsync(d_best_row.ptr, 0xFF,
                                   static_cast<size_t>(out_groups) * sizeof(uint32_t), stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (use_bound) {
            if (!d_best_bound.Alloc(static_cast<size_t>(out_groups) * sizeof(uint64_t), &tracker) ||
                HipFail(hipMemsetAsync(d_best_bound.ptr, is_min ? 0xFF : 0x00,
                                       static_cast<size_t>(out_groups) * sizeof(uint64_t),
                                       stream))) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
        }
        ExtArgMinMaxGroupedSmemKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, ord_col, agg_filter, d_row_gids_or_null, num_rows, out_groups,
            is_min ? 1u : 0u, use_bound ? 1u : 0u, skip_null, d_best_row.As<uint32_t>(),
            use_bound ? d_best_bound.As<uint64_t>() : nullptr);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    return GatherSingleColumnByRowIds(stream, h_meta, ad.val_col, d_best_row.As<uint32_t>(),
                                      out_groups, dst, tracker);
}

// ---------------------------------------------------------------------------
// Pipelined Stall-Free Batch Evaluator for All Fixed-Output Algebraic Ops
// (COUNT*, COUNT, SUM_I128, SUM_F64, AVG, fixed/I128 MIN/MAX, VAR/STDDEV,
//  BIT_AND/OR/XOR, BOOL_AND/OR) -> ONE single SyncExtStream per batch!
// ---------------------------------------------------------------------------

struct ExtAlgBatchFlags {
    uint32_t overflow;
    uint32_t any_null[TENZZA_AGG_MAX_AGGS];
};
static_assert(sizeof(ExtAlgBatchFlags) <= 4096u, "ExtAlgBatchFlags must fit in h_meta");

inline bool SameVarianceInputLane(const GaggAggDesc &a, const GaggAggDesc &b) {
    if (a.has_filter != b.has_filter || a.filter_bits != b.filter_bits) return false;
    if (a.val_transform != b.val_transform) return false;
    if (a.val_transform == TENZZA_AGG_VAL_IDENTITY) {
        return SameResolvedFixedColumn(a.val_col, b.val_col);
    }
    return a.val_col.is_flex_varchar == b.val_col.is_flex_varchar &&
           a.val_col.data == b.val_col.data && a.val_col.offsets == b.val_col.offsets &&
           a.val_col.d_flex == b.val_col.d_flex && a.val_col.has_nulls == b.val_col.has_nulls &&
           a.val_col.valid_bits == b.val_col.valid_bits &&
           a.val_col.valid_u8 == b.val_col.valid_u8 && a.val_col.row_count == b.val_col.row_count;
}

inline bool IsBatchableAlgebraicExtAgg(const GaggAggDesc &ad) {
    switch (ad.agg_op) {
    case TENZZA_AGG_OP_COUNT_STAR:
    case TENZZA_AGG_OP_COUNT:
    case TENZZA_AGG_OP_SUM_I128:
    case TENZZA_AGG_OP_SUM_F64:
    case TENZZA_AGG_OP_AVG:
    case TENZZA_AGG_OP_VAR_SAMP:
    case TENZZA_AGG_OP_VAR_POP:
    case TENZZA_AGG_OP_STDDEV_SAMP:
    case TENZZA_AGG_OP_STDDEV_POP:
    case TENZZA_AGG_OP_BOOL_AND:
    case TENZZA_AGG_OP_BOOL_OR:
    case TENZZA_AGG_OP_BIT_AND:
    case TENZZA_AGG_OP_BIT_OR:
    case TENZZA_AGG_OP_BIT_XOR:
        return true;
    case TENZZA_AGG_OP_MIN:
    case TENZZA_AGG_OP_MAX:
        return !IsVarcharMinMaxAgg(ad);
    default:
        return false;
    }
}

inline int32_t EvalExtAlgebraicBatch(hipStream_t stream, uint8_t *h_meta, const GaggAggSet &aggs,
                                     const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                     uint64_t out_groups, TenzzaColumnView *destinations,
                                     bool *finished, ScratchBudgetTracker &tracker) {
    if (out_groups == 0ULL) return TENZZA_AGG_OK;

    // 1. Collect all unfinished fixed-output algebraic aggs and deduplicate VAR/STDDEV lanes.
    GaggAggSet std_set{};
    std_set.global_filter = aggs.global_filter;
    uint32_t std_orig[TENZZA_AGG_MAX_AGGS]{};
    uint32_t var_orig[TENZZA_AGG_MAX_AGGS]{};
    uint32_t var_std_slot[TENZZA_AGG_MAX_AGGS]{};
    uint32_t var_count = 0u;
    uint32_t var_lane_std_slots[TENZZA_AGG_MAX_AGGS]{};
    uint32_t var_lane_count = 0u;

    uint32_t bool_orig[TENZZA_AGG_MAX_AGGS]{};
    uint32_t bool_count = 0u;
    uint32_t bit_orig[TENZZA_AGG_MAX_AGGS]{};
    uint32_t bit_count = 0u;
    uint32_t total_batched = 0u;

    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        if (finished[a]) continue;
        const GaggAggDesc &ad = aggs.aggs[a];
        if (!IsBatchableAlgebraicExtAgg(ad)) continue;
        const TenzzaColumnView &dst = destinations[a];
        if (!dst.d_data) return TENZZA_AGG_ERR_INVALID_ARG;
        if ((ad.agg_op == TENZZA_AGG_OP_BIT_AND || ad.agg_op == TENZZA_AGG_OP_BIT_OR ||
             ad.agg_op == TENZZA_AGG_OP_BIT_XOR) &&
            ad.val_col.dtype == TENZZA_DTYPE_I128 && dst.dtype != TENZZA_DTYPE_I128) {
            return TENZZA_AGG_ERR_INVALID_ARG;
        }
        ++total_batched;
        if (ad.agg_op == TENZZA_AGG_OP_BOOL_AND || ad.agg_op == TENZZA_AGG_OP_BOOL_OR) {
            bool_orig[bool_count++] = a;
        } else if (ad.agg_op == TENZZA_AGG_OP_BIT_AND || ad.agg_op == TENZZA_AGG_OP_BIT_OR ||
                   ad.agg_op == TENZZA_AGG_OP_BIT_XOR) {
            bit_orig[bit_count++] = a;
        } else if (IsVarOrStdOp(ad.agg_op)) {
            uint32_t shared_slot = UINT32_MAX;
            for (uint32_t l = 0u; l < var_lane_count; ++l) {
                const uint32_t s = var_lane_std_slots[l];
                if (SameVarianceInputLane(std_set.aggs[s], ad)) {
                    shared_slot = s;
                    break;
                }
            }
            if (shared_slot == UINT32_MAX) {
                shared_slot = std_set.num_aggs++;
                std_set.aggs[shared_slot] = ad;
                std_orig[shared_slot] = a;
                var_lane_std_slots[var_lane_count++] = shared_slot;
            }
            var_orig[var_count] = a;
            var_std_slot[var_count] = shared_slot;
            ++var_count;
        } else {
            const uint32_t s = std_set.num_aggs++;
            std_set.aggs[s] = ad;
            std_orig[s] = a;
        }
    }
    if (total_batched == 0u) return TENZZA_AGG_OK;

    // 2. Single combined scratch allocation for SoA, precomputed means, BIT/BOOL state, and flags.
    const size_t g = static_cast<size_t>(out_groups);
    size_t soa_bytes = (std_set.num_aggs > 0u)
                           ? EstimateAggSoaBytes(std_set, out_groups, /*alloc_welford=*/false)
                           : 0u;
    size_t mean_bytes = 0u;
    size_t bool_bytes = 0u;
    size_t bit_zero_bytes = 0u;
    size_t bit_ff_bytes = 0u;
    size_t g_u32 = 0u;
    size_t g_u64 = 0u;
    if (!CheckedMul(g, sizeof(uint32_t), g_u32) || !CheckedMul(g, sizeof(uint64_t), g_u64)) {
        return TENZZA_AGG_ERR_OVERFLOW;
    }
    const size_t g_u32_a = AlignUp(g_u32);
    const size_t g_u64_a = AlignUp(g_u64);
    if (!CheckedMul(static_cast<size_t>(var_lane_count), g_u64_a, mean_bytes) ||
        !CheckedMul(static_cast<size_t>(bool_count), g_u32_a, bool_bytes)) {
        return TENZZA_AGG_ERR_OVERFLOW;
    }
    for (uint32_t b = 0u; b < bit_count; ++b) {
        const GaggAggDesc &ad = aggs.aggs[bit_orig[b]];
        const size_t limbs = (ad.val_col.dtype == TENZZA_DTYPE_I128) ? 2u : 1u;
        if (!CheckedAdd(bit_zero_bytes, g_u32_a, bit_zero_bytes)) return TENZZA_AGG_ERR_OVERFLOW;
        if (ad.agg_op == TENZZA_AGG_OP_BIT_AND) {
            if (!CheckedAdd(bit_ff_bytes, limbs * g_u64_a, bit_ff_bytes)) {
                return TENZZA_AGG_ERR_OVERFLOW;
            }
        } else {
            if (!CheckedAdd(bit_zero_bytes, limbs * g_u64_a, bit_zero_bytes)) {
                return TENZZA_AGG_ERR_OVERFLOW;
            }
        }
    }
    const size_t flags_a = AlignUp(sizeof(ExtAlgBatchFlags));
    size_t total_bytes = 0u;
    if (!CheckedAdd(AlignUp(soa_bytes), AlignUp(mean_bytes), total_bytes) ||
        !CheckedAdd(total_bytes, AlignUp(bool_bytes), total_bytes) ||
        !CheckedAdd(total_bytes, AlignUp(bit_zero_bytes), total_bytes) ||
        !CheckedAdd(total_bytes, AlignUp(bit_ff_bytes), total_bytes) ||
        !CheckedAdd(total_bytes, flags_a + kScratchAlign, total_bytes)) {
        return TENZZA_AGG_ERR_OVERFLOW;
    }

    DeviceBuf d_buf;
    if (!d_buf.Alloc(total_bytes, &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    StreamSyncGuard sync_guard;
    sync_guard.Arm(stream);

    BumpAlloc ba(d_buf.As<uint8_t>(), d_buf.bytes);
    AggSoaSet soa{};
    if (std_set.num_aggs > 0u) {
        if (!AllocAndInitAggSoa(std_set, out_groups, ba, stream, soa, /*alloc_welford=*/false)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
    }

    // Contiguous 0x00 region: means + bool states + bit seen + bit OR/XOR accumulators + flags.
    const size_t z_start = ba.off;
    double *d_var_means[TENZZA_AGG_MAX_AGGS]{};
    for (uint32_t l = 0u; l < var_lane_count; ++l) {
        d_var_means[l] = ba.Alloc<double>(g);
        if (!d_var_means[l]) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    uint32_t *d_bool_st[TENZZA_AGG_MAX_AGGS]{};
    for (uint32_t i = 0u; i < bool_count; ++i) {
        d_bool_st[i] = ba.Alloc<uint32_t>(g);
        if (!d_bool_st[i]) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    uint32_t *d_bit_seen[TENZZA_AGG_MAX_AGGS]{};
    uint64_t *d_bit_lo[TENZZA_AGG_MAX_AGGS]{};
    uint64_t *d_bit_hi[TENZZA_AGG_MAX_AGGS]{};
    for (uint32_t i = 0u; i < bit_count; ++i) {
        const GaggAggDesc &ad = aggs.aggs[bit_orig[i]];
        d_bit_seen[i] = ba.Alloc<uint32_t>(g);
        if (!d_bit_seen[i]) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        if (ad.agg_op != TENZZA_AGG_OP_BIT_AND) {
            d_bit_lo[i] = ba.Alloc<uint64_t>(g);
            if (!d_bit_lo[i]) return TENZZA_AGG_ERR_DEVICE_ALLOC;
            if (ad.val_col.dtype == TENZZA_DTYPE_I128) {
                d_bit_hi[i] = ba.Alloc<uint64_t>(g);
                if (!d_bit_hi[i]) return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
        }
    }
    ExtAlgBatchFlags *d_flags = ba.Alloc<ExtAlgBatchFlags>(1u);
    if (!d_flags) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    const size_t z_end = ba.off;
    if (z_end > z_start &&
        HipFail(hipMemsetAsync(ba.base + z_start, 0x00, z_end - z_start, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    // Contiguous 0xFF region: BIT_AND accumulators.
    const size_t ff_start = ba.off;
    for (uint32_t i = 0u; i < bit_count; ++i) {
        const GaggAggDesc &ad = aggs.aggs[bit_orig[i]];
        if (ad.agg_op == TENZZA_AGG_OP_BIT_AND) {
            d_bit_lo[i] = ba.Alloc<uint64_t>(g);
            if (!d_bit_lo[i]) return TENZZA_AGG_ERR_DEVICE_ALLOC;
            if (ad.val_col.dtype == TENZZA_DTYPE_I128) {
                d_bit_hi[i] = ba.Alloc<uint64_t>(g);
                if (!d_bit_hi[i]) return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
        }
    }
    const size_t ff_end = ba.off;
    if (ff_end > ff_start &&
        HipFail(hipMemsetAsync(ba.base + ff_start, 0xFF, ff_end - ff_start, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    const uint32_t rgrid =
        std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));

    // 3. Accumulate all batched ops with ZERO intermediate host syncs.
    if (num_rows > 0ULL) {
        if (std_set.num_aggs > 0u) {
            if (out_groups == 1ULL) {
                // Separate fixed register-reducible aggs from I128 row-id MIN/MAX.
                ExtStdChunkArgs chunk{};
                for (uint32_t s = 0u; s < std_set.num_aggs; ++s) {
                    const GaggAggDesc &ad = std_set.aggs[s];
                    if (IsMinMaxOp(ad.agg_op) && IsRowIdMinMaxCol(ad.val_col)) {
                        ExtRowIdMinMaxUngroupedKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                            ad, aggs.global_filter, d_row_gids_or_null, num_rows,
                            soa.ptrs[s].row_id);
                        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                        continue;
                    }
                    chunk.ad[chunk.count] = ad;
                    chunk.dst[chunk.count] = soa.ptrs[s];
                    ++chunk.count;
                    if (chunk.count == kExtUngroupedChunk) {
                        ExtStdUngroupedFusedKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                            chunk, aggs.global_filter, d_row_gids_or_null, num_rows);
                        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                        chunk.count = 0u;
                    }
                }
                if (chunk.count > 0u) {
                    ExtStdUngroupedFusedKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                        chunk, aggs.global_filter, d_row_gids_or_null, num_rows);
                    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            } else {
                if (d_row_gids_or_null == nullptr) return TENZZA_AGG_ERR_INVALID_ARG;
                ExtAccumStdMultiSmemKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                    std_set, soa, d_row_gids_or_null, num_rows, out_groups);
                if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        }

        // Precompute means ONCE per group + SMEM Variance Pass 2 across deduplicated lanes.
        if (var_lane_count > 0u) {
            for (uint32_t l = 0u; l < var_lane_count; ++l) {
                const uint32_t s = var_lane_std_slots[l];
                ExtVarComputeMeanKernel<<<ggrid, kBlockThreads, 0, stream>>>(
                    out_groups, soa.ptrs[s].u64_b, soa.ptrs[s].f64_a, d_var_means[l]);
                if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            if (out_groups == 1ULL) {
                for (uint32_t l = 0u; l < var_lane_count; ++l) {
                    const uint32_t s = var_lane_std_slots[l];
                    ExtVarPass2UngroupedKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                        std_set.aggs[s], aggs.global_filter, d_row_gids_or_null, num_rows,
                        soa.ptrs[s], d_var_means[l]);
                    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            } else {
                ExtVarPass2Batch vb{};
                vb.num_lanes = var_lane_count;
                for (uint32_t l = 0u; l < var_lane_count; ++l) {
                    const uint32_t s = var_lane_std_slots[l];
                    vb.ad[l] = std_set.aggs[s];
                    vb.soa[l] = soa.ptrs[s];
                    vb.d_mean[l] = d_var_means[l];
                }
                ExtVarPass2GroupedSmemKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                    vb, d_row_gids_or_null, num_rows, out_groups);
                if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        }

        // Pipelined BOOL_AND / BOOL_OR with SMEM pre-aggregation.
        for (uint32_t i = 0u; i < bool_count; ++i) {
            const GaggAggDesc &ad = aggs.aggs[bool_orig[i]];
            const uint64_t *af = ad.has_filter ? ad.filter_bits : nullptr;
            if (out_groups == 1ULL) {
                ExtScalarBoolKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                    ad.val_col, aggs.global_filter, af, d_row_gids_or_null, num_rows, d_bool_st[i]);
            } else {
                if (d_row_gids_or_null == nullptr) return TENZZA_AGG_ERR_INVALID_ARG;
                ExtBoolAggSmemKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                    ad.val_col, af, d_row_gids_or_null, num_rows, out_groups, d_bool_st[i]);
            }
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }

        // Pipelined BIT_AND / BIT_OR / BIT_XOR with SMEM pre-aggregation.
        for (uint32_t i = 0u; i < bit_count; ++i) {
            const GaggAggDesc &ad = aggs.aggs[bit_orig[i]];
            const uint64_t *af = ad.has_filter ? ad.filter_bits : nullptr;
            const bool is_i128 = (ad.val_col.dtype == TENZZA_DTYPE_I128);
            if (out_groups == 1ULL) {
                if (is_i128) {
                    ExtScalarBitKernel<true><<<rgrid, kBlockThreads, 0, stream>>>(
                        ad, aggs.global_filter, d_row_gids_or_null, num_rows, d_bit_lo[i],
                        d_bit_hi[i], d_bit_seen[i]);
                } else {
                    ExtScalarBitKernel<false><<<rgrid, kBlockThreads, 0, stream>>>(
                        ad, aggs.global_filter, d_row_gids_or_null, num_rows, d_bit_lo[i], nullptr,
                        d_bit_seen[i]);
                }
            } else {
                if (d_row_gids_or_null == nullptr) return TENZZA_AGG_ERR_INVALID_ARG;
                if (is_i128) {
                    ExtBitAgg128SmemKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                        ad.val_col, af, d_row_gids_or_null, num_rows, out_groups, ad.agg_op,
                        d_bit_lo[i], d_bit_hi[i], d_bit_seen[i]);
                } else {
                    ExtBitAgg64SmemKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                        ad.val_col, af, d_row_gids_or_null, num_rows, out_groups, ad.agg_op,
                        d_bit_lo[i], d_bit_seen[i]);
                }
            }
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
    }

    // 4. Finalize every batched aggregate into its output column on the same stream.
    for (uint32_t s = 0u; s < std_set.num_aggs; ++s) {
        if (IsVarOrStdOp(std_set.aggs[s].agg_op)) continue;
        const uint32_t orig = std_orig[s];
        TenzzaColumnView &dst = destinations[orig];
        ExtFinalizeStdAggKernel<<<ggrid, kBlockThreads, 0, stream>>>(
            std_set.aggs[s], soa.ptrs[s], out_groups, dst.d_data, dst.dtype, dst.d_valid_bits,
            &d_flags->any_null[orig], &d_flags->overflow);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    for (uint32_t v = 0u; v < var_count; ++v) {
        const uint32_t orig = var_orig[v];
        const uint32_t s = var_std_slot[v];
        TenzzaColumnView &dst = destinations[orig];
        ExtFinalizeStdAggKernel<<<ggrid, kBlockThreads, 0, stream>>>(
            aggs.aggs[orig], soa.ptrs[s], out_groups, dst.d_data, dst.dtype, dst.d_valid_bits,
            &d_flags->any_null[orig], &d_flags->overflow);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    for (uint32_t i = 0u; i < bool_count; ++i) {
        const uint32_t orig = bool_orig[i];
        TenzzaColumnView &dst = destinations[orig];
        ExtFinalizeBoolAggKernel<<<ggrid, kBlockThreads, 0, stream>>>(
            d_bool_st[i], out_groups, (aggs.aggs[orig].agg_op == TENZZA_AGG_OP_BOOL_AND) ? 1u : 0u,
            dst.d_data, dst.dtype, dst.d_valid_bits, &d_flags->any_null[orig]);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    for (uint32_t i = 0u; i < bit_count; ++i) {
        const uint32_t orig = bit_orig[i];
        TenzzaColumnView &dst = destinations[orig];
        if (aggs.aggs[orig].val_col.dtype == TENZZA_DTYPE_I128) {
            ExtFinalizeBitAgg128Kernel<<<ggrid, kBlockThreads, 0, stream>>>(
                d_bit_lo[i], d_bit_hi[i], d_bit_seen[i], out_groups,
                static_cast<TenzzaI128 *>(dst.d_data), dst.d_valid_bits, &d_flags->any_null[orig]);
        } else {
            ExtFinalizeBitAgg64Kernel<<<ggrid, kBlockThreads, 0, stream>>>(
                d_bit_lo[i], d_bit_seen[i], out_groups, dst.d_data, dst.dtype, dst.d_valid_bits,
                &d_flags->any_null[orig]);
        }
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    // 5. ONE single batched readback + ONE single stream sync for all batched aggs!
    ExtAlgBatchFlags h_fl{};
    if (HipFail(hipMemcpyAsync(h_meta, d_flags, sizeof(h_fl), hipMemcpyDeviceToHost, stream)) ||
        !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    sync_guard.Disarm();
    std::memcpy(&h_fl, h_meta, sizeof(h_fl));
    if (h_fl.overflow != 0u) return TENZZA_AGG_ERR_OVERFLOW;

    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        if (finished[a] || !IsBatchableAlgebraicExtAgg(aggs.aggs[a])) continue;
        destinations[a].row_count = out_groups;
        destinations[a].has_nulls = (h_fl.any_null[a] != 0u) ? 1u : 0u;
        finished[a] = true;
    }
    return TENZZA_AGG_OK;
}

} // namespace
} // namespace tenzza::agg
