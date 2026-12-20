// SPDX-License-Identifier: Apache-2.0
// Resident GPU grouped fixed multi-agg device kernels and cross-TU kernel launchers.

#include "ops/agg/agg_res_fixed_internal.hpp"

namespace tenzza::storage::internal {
namespace res_multi_agg {
namespace {

// ============================================================================
// 3. Init Kernel for MIN/MAX Planes
// ============================================================================
__global__ void InitAggPlanesKernel(DevAggPack ap, size_t cap,
                                    uint64_t *__restrict__ d_lo_all) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * 256u;
    for (uint32_t a = 0u; a < ap.num_aggs; ++a) {
        const DevAggItem &ai = ap.items[a];
        if (ai.lo_idx < 0) continue;
        if (ai.kind != TENZZA_MA_AGG_MIN_I64 && ai.kind != TENZZA_MA_AGG_MAX_I64) continue;
        const uint64_t init_v = (ai.kind == TENZZA_MA_AGG_MIN_I64)
                                    ? static_cast<uint64_t>(INT64_MAX)
                                    : static_cast<uint64_t>(INT64_MIN);
        uint64_t *plane = d_lo_all + static_cast<size_t>(ai.lo_idx) * cap;
        for (size_t i = idx; i < cap; i += stride) {
            plane[i] = init_v;
        }
    }
}

// ============================================================================
// 4. Path 1: Ungrouped Multi-Agg Kernels (num_keys == 0)
// ============================================================================
__global__ void UngroupedMultiAggKernel(DevBlockDomain dom, DevFilterPack fp, DevAggPack ap,
                                        uint64_t *__restrict__ d_matched_rows,
                                        uint64_t *__restrict__ d_out_lo,
                                        int64_t *__restrict__ d_out_hi,
                                        uint64_t *__restrict__ d_out_cnt) {
    __shared__ uint64_t s_u64[256];
    __shared__ int64_t s_i64[256];
    __shared__ uint64_t s_cnt[256];

    uint64_t r_start = 0ULL, r_end = 0ULL;
    BlockRowRange(dom, r_start, r_end);

    uint64_t loc_rows = 0ULL;
    uint64_t loc_lo[TENZZA_RES_MULTI_AGG_MAX_AGGS];
    int64_t loc_hi[TENZZA_RES_MULTI_AGG_MAX_AGGS];
    uint64_t loc_cnt[TENZZA_RES_MULTI_AGG_MAX_AGGS];

    for (uint32_t a = 0u; a < ap.num_aggs; ++a) {
        const int32_t k = ap.items[a].kind;
        loc_hi[a] = 0LL;
        loc_cnt[a] = 0ULL;
        if (k == TENZZA_MA_AGG_MIN_I64) {
            loc_lo[a] = static_cast<uint64_t>(INT64_MAX);
        } else if (k == TENZZA_MA_AGG_MAX_I64) {
            loc_lo[a] = static_cast<uint64_t>(INT64_MIN);
        } else {
            loc_lo[a] = 0ULL;
        }
    }

    for (uint64_t r = r_start + threadIdx.x; r < r_end; r += 256ULL) {
        if (fp.num_filters > 0u && !EvalMultiFiltersDev(fp, r)) continue;
        ++loc_rows;
        for (uint32_t a = 0u; a < ap.num_aggs; ++a) {
            const DevAggItem &ai = ap.items[a];
            if (ai.lo_idx < 0) continue;
            switch (ai.kind) {
            case TENZZA_MA_AGG_COUNT_NONNULL:
                if (!ai.d_valid || ai.d_valid[r] != 0u) ++loc_lo[a];
                break;
            case TENZZA_MA_AGG_SUM_I64:
            case TENZZA_MA_AGG_AVG_I64:
                if (!ai.d_valid || ai.d_valid[r] != 0u) {
                    const int64_t v = ReadFixedValDev(ai.d_data, ai.width, r);
                    AddI128Local(loc_lo[a], loc_hi[a], v);
                    ++loc_cnt[a];
                }
                break;
            case TENZZA_MA_AGG_MIN_I64:
                if (!ai.d_valid || ai.d_valid[r] != 0u) {
                    const int64_t tv = ApplyMultiKeyTransform(
                        ReadFixedValDev(ai.d_data, ai.width, r), ai.aux_op, ai.aux_val);
                    const int64_t cur = static_cast<int64_t>(loc_lo[a]);
                    if (tv < cur) loc_lo[a] = static_cast<uint64_t>(tv);
                    ++loc_cnt[a];
                }
                break;
            case TENZZA_MA_AGG_MAX_I64:
                if (!ai.d_valid || ai.d_valid[r] != 0u) {
                    const int64_t tv = ApplyMultiKeyTransform(
                        ReadFixedValDev(ai.d_data, ai.width, r), ai.aux_op, ai.aux_val);
                    const int64_t cur = static_cast<int64_t>(loc_lo[a]);
                    if (tv > cur) loc_lo[a] = static_cast<uint64_t>(tv);
                    ++loc_cnt[a];
                }
                break;
            case TENZZA_MA_AGG_SUM_COND_COUNT:
                if (!ai.d_valid || ai.d_valid[r] != 0u) {
                    const int64_t v = ReadFixedValDev(ai.d_data, ai.width, r);
                    if (EvalMultiCmpVal(v, ai.aux_op, ai.aux_val)) ++loc_lo[a];
                }
                break;
            case TENZZA_MA_AGG_COUNT_DISTINCT_I64:
                if (ai.is_small_distinct && (!ai.d_valid || ai.d_valid[r] != 0u)) {
                    const int64_t v = ReadFixedValDev(ai.d_data, ai.width, r);
                    const uint64_t diff =
                        static_cast<uint64_t>(v) - static_cast<uint64_t>(ai.zmin);
                    if (diff < 64ULL) loc_lo[a] |= (1ULL << static_cast<uint32_t>(diff));
                }
                break;
            default:
                break;
            }
        }
    }

    const uint32_t tx = threadIdx.x;
    // Reduce matched_rows
    s_u64[tx] = loc_rows;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tx < off) s_u64[tx] += s_u64[tx + off];
        __syncthreads();
    }
    const uint64_t blk_rows = s_u64[0];
    if (blk_rows == 0ULL) return;
    if (tx == 0u) {
        atomicAdd(reinterpret_cast<U64 *>(d_matched_rows), static_cast<U64>(blk_rows));
    }
    __syncthreads();

    // Reduce each agg across block (wave32/wave64 safe tree reduction)
    for (uint32_t a = 0u; a < ap.num_aggs; ++a) {
        const DevAggItem &ai = ap.items[a];
        if (ai.lo_idx < 0) continue;
        switch (ai.kind) {
        case TENZZA_MA_AGG_COUNT_NONNULL:
        case TENZZA_MA_AGG_SUM_COND_COUNT:
            s_u64[tx] = loc_lo[a];
            __syncthreads();
            for (uint32_t off = 128u; off > 0u; off >>= 1u) {
                if (tx < off) s_u64[tx] += s_u64[tx + off];
                __syncthreads();
            }
            if (tx == 0u && s_u64[0] != 0ULL) {
                atomicAdd(reinterpret_cast<U64 *>(d_out_lo + a), static_cast<U64>(s_u64[0]));
            }
            __syncthreads();
            break;
        case TENZZA_MA_AGG_SUM_I64:
        case TENZZA_MA_AGG_AVG_I64:
            s_u64[tx] = loc_lo[a];
            s_i64[tx] = loc_hi[a];
            s_cnt[tx] = loc_cnt[a];
            __syncthreads();
            for (uint32_t off = 128u; off > 0u; off >>= 1u) {
                if (tx < off) {
                    AddI128PairLocal(s_u64[tx], s_i64[tx], s_u64[tx + off], s_i64[tx + off]);
                    s_cnt[tx] += s_cnt[tx + off];
                }
                __syncthreads();
            }
            if (tx == 0u && s_cnt[0] != 0ULL) {
                AtomicAddI128Pair(d_out_lo + a, d_out_hi + a, s_u64[0], s_i64[0]);
                atomicAdd(reinterpret_cast<U64 *>(d_out_cnt + a), static_cast<U64>(s_cnt[0]));
            }
            __syncthreads();
            break;
        case TENZZA_MA_AGG_MIN_I64:
            s_i64[tx] = static_cast<int64_t>(loc_lo[a]);
            s_cnt[tx] = loc_cnt[a];
            __syncthreads();
            for (uint32_t off = 128u; off > 0u; off >>= 1u) {
                if (tx < off) {
                    if (s_cnt[tx + off] > 0ULL) {
                        if (s_cnt[tx] == 0ULL || s_i64[tx + off] < s_i64[tx]) {
                            s_i64[tx] = s_i64[tx + off];
                        }
                        s_cnt[tx] += s_cnt[tx + off];
                    }
                }
                __syncthreads();
            }
            if (tx == 0u && s_cnt[0] > 0ULL) {
                AtomicMin(reinterpret_cast<int64_t *>(d_out_lo + a), s_i64[0]);
                atomicAdd(reinterpret_cast<U64 *>(d_out_cnt + a), static_cast<U64>(s_cnt[0]));
            }
            __syncthreads();
            break;
        case TENZZA_MA_AGG_MAX_I64:
            s_i64[tx] = static_cast<int64_t>(loc_lo[a]);
            s_cnt[tx] = loc_cnt[a];
            __syncthreads();
            for (uint32_t off = 128u; off > 0u; off >>= 1u) {
                if (tx < off) {
                    if (s_cnt[tx + off] > 0ULL) {
                        if (s_cnt[tx] == 0ULL || s_i64[tx + off] > s_i64[tx]) {
                            s_i64[tx] = s_i64[tx + off];
                        }
                        s_cnt[tx] += s_cnt[tx + off];
                    }
                }
                __syncthreads();
            }
            if (tx == 0u && s_cnt[0] > 0ULL) {
                AtomicMax(reinterpret_cast<int64_t *>(d_out_lo + a), s_i64[0]);
                atomicAdd(reinterpret_cast<U64 *>(d_out_cnt + a), static_cast<U64>(s_cnt[0]));
            }
            __syncthreads();
            break;
        case TENZZA_MA_AGG_COUNT_DISTINCT_I64:
            if (ai.is_small_distinct) {
                s_u64[tx] = loc_lo[a];
                __syncthreads();
                for (uint32_t off = 128u; off > 0u; off >>= 1u) {
                    if (tx < off) s_u64[tx] |= s_u64[tx + off];
                    __syncthreads();
                }
                if (tx == 0u && s_u64[0] != 0ULL) {
                    atomicOr(reinterpret_cast<U64 *>(d_out_lo + a), static_cast<U64>(s_u64[0]));
                }
                __syncthreads();
            }
            break;
        default:
            break;
        }
    }
}

__global__ void UngroupedDistinctI64Kernel(DevBlockDomain dom, DevFilterPack fp,
                                           const void *__restrict__ dist_data, uint8_t dist_w,
                                           const uint8_t *__restrict__ dist_valid,
                                           uint64_t *__restrict__ d_table, uint32_t mask,
                                           uint64_t *__restrict__ d_cnt,
                                           uint32_t *__restrict__ d_zero_seen,
                                           uint32_t *__restrict__ d_retry) {
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_zero;
    if (threadIdx.x == 0u) s_zero = 0u;
    __syncthreads();

    uint64_t r_start = 0ULL, r_end = 0ULL;
    BlockRowRange(dom, r_start, r_end);

    uint32_t loc_cnt = 0u;
    bool has_last = false;
    uint64_t last_uv = 0ULL;

    for (uint64_t r = r_start + threadIdx.x; r < r_end; r += 256ULL) {
        if (fp.num_filters > 0u && !EvalMultiFiltersDev(fp, r)) continue;
        if (dist_valid && dist_valid[r] == 0u) continue;
        const uint64_t uv = static_cast<uint64_t>(ReadFixedValDev(dist_data, dist_w, r));
        if (has_last && uv == last_uv) continue;
        has_last = true;
        last_uv = uv;
        if (uv == 0ULL) {
            if (s_zero == 0u) atomicOr(&s_zero, 1u);
            continue;
        }
        const uint32_t base = MixU64To32(uv);
        bool done = false;
        for (uint32_t p = 0u; p < kMultiAggMaxProbes; ++p) {
            const uint32_t s = (base + p) & mask;
            const uint64_t cur = d_table[s];
            if (cur == uv) {
                done = true;
                break;
            }
            if (cur == 0ULL) {
                const uint64_t prev = static_cast<uint64_t>(
                    atomicCAS(reinterpret_cast<U64 *>(d_table + s),
                              static_cast<U64>(0ULL), static_cast<U64>(uv)));
                if (prev == 0ULL) {
                    ++loc_cnt;
                    done = true;
                    break;
                }
                if (prev == uv) {
                    done = true;
                    break;
                }
            }
        }
        if (!done) atomicOr(d_retry, 1u);
    }

    const uint32_t tx = threadIdx.x;
    s_cnt[tx] = loc_cnt;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tx < off) s_cnt[tx] += s_cnt[tx + off];
        __syncthreads();
    }
    if (tx == 0u) {
        if (s_cnt[0] != 0u) {
            atomicAdd(reinterpret_cast<U64 *>(d_cnt), static_cast<U64>(s_cnt[0]));
        }
        if (s_zero != 0u) {
            atomicOr(d_zero_seen, 1u);
        }
    }
}

// ============================================================================
// 5. Path 2: Direct-Indexed Grouped Kernels (S <= 65536)
// ============================================================================

// Shared-memory block combiner when S <= 512 and dynamic LDS <= 32 KiB (zero per-row global atomics!).
__global__ void DirectSmemMultiAggKernel(DevBlockDomain dom, DevFilterPack fp,
                                         DevKeyPack kp, DevDirectKeyDesc dk, DevAggPack ap,
                                         uint64_t *__restrict__ d_rows,
                                         uint64_t *__restrict__ d_lo_all,
                                         int64_t *__restrict__ d_hi_all,
                                         uint64_t *__restrict__ d_cnt_all) {
    extern __shared__ uint64_t smem[];
    const uint32_t S = dk.total_slots;
    uint64_t *s_rows = smem;
    uint64_t *s_lo = s_rows + S;
    int64_t *s_hi = reinterpret_cast<int64_t *>(s_lo + static_cast<size_t>(ap.num_lo) * S);
    uint64_t *s_cnt =
        reinterpret_cast<uint64_t *>(s_hi + static_cast<size_t>(ap.num_hi) * S);

    const uint32_t tx = threadIdx.x;
    for (uint32_t s = tx; s < S; s += 256u) {
        s_rows[s] = 0ULL;
    }
    for (uint32_t i = tx; i < ap.num_hi * S; i += 256u) {
        s_hi[i] = 0LL;
    }
    for (uint32_t i = tx; i < ap.num_cnt * S; i += 256u) {
        s_cnt[i] = 0ULL;
    }
    for (uint32_t a = 0u; a < ap.num_aggs; ++a) {
        const DevAggItem &ai = ap.items[a];
        if (ai.lo_idx < 0) continue;
        const uint64_t init_v = (ai.kind == TENZZA_MA_AGG_MIN_I64)
                                    ? static_cast<uint64_t>(INT64_MAX)
                                    : ((ai.kind == TENZZA_MA_AGG_MAX_I64)
                                           ? static_cast<uint64_t>(INT64_MIN)
                                           : 0ULL);
        uint64_t *plane = s_lo + static_cast<size_t>(ai.lo_idx) * S;
        for (uint32_t s = tx; s < S; s += 256u) {
            plane[s] = init_v;
        }
    }
    __syncthreads();

    uint64_t r_start = 0ULL, r_end = 0ULL;
    BlockRowRange(dom, r_start, r_end);

    for (uint64_t r = r_start + tx; r < r_end; r += 256ULL) {
        if (fp.num_filters > 0u && !EvalMultiFiltersDev(fp, r)) continue;
        const uint32_t slot = EvalDirectSlotDev(kp, dk, r);
        atomicAdd(reinterpret_cast<U64 *>(s_rows + slot), static_cast<U64>(1ULL));
        AccumRowIntoSlotGlobalDev(ap, r, slot, S, s_lo, s_hi, s_cnt);
    }
    __syncthreads();

    for (uint32_t s = tx; s < S; s += 256u) {
        const uint64_t rc = s_rows[s];
        if (rc == 0ULL) continue;
        atomicAdd(reinterpret_cast<U64 *>(d_rows + s), static_cast<U64>(rc));
        for (uint32_t a = 0u; a < ap.num_aggs; ++a) {
            const DevAggItem &ai = ap.items[a];
            if (ai.lo_idx < 0) continue;
            const size_t lo_off = static_cast<size_t>(ai.lo_idx) * S + s;
            const uint64_t lv = s_lo[lo_off];
            switch (ai.kind) {
            case TENZZA_MA_AGG_COUNT_NONNULL:
            case TENZZA_MA_AGG_SUM_COND_COUNT:
                if (lv != 0ULL) {
                    atomicAdd(reinterpret_cast<U64 *>(d_lo_all + lo_off), static_cast<U64>(lv));
                }
                break;
            case TENZZA_MA_AGG_SUM_I64:
            case TENZZA_MA_AGG_AVG_I64: {
                const size_t hi_off = static_cast<size_t>(ai.hi_idx) * S + s;
                const uint64_t c = (ai.cnt_idx >= 0)
                                       ? s_cnt[static_cast<size_t>(ai.cnt_idx) * S + s]
                                       : rc;
                if (c > 0ULL) {
                    AtomicAddI128Pair(d_lo_all + lo_off, d_hi_all + hi_off, lv, s_hi[hi_off]);
                    if (ai.cnt_idx >= 0) {
                        const size_t c_off = static_cast<size_t>(ai.cnt_idx) * S + s;
                        atomicAdd(reinterpret_cast<U64 *>(d_cnt_all + c_off), static_cast<U64>(c));
                    }
                }
                break;
            }
            case TENZZA_MA_AGG_MIN_I64: {
                const uint64_t c = (ai.cnt_idx >= 0)
                                       ? s_cnt[static_cast<size_t>(ai.cnt_idx) * S + s]
                                       : rc;
                if (c > 0ULL) {
                    AtomicMin(reinterpret_cast<int64_t *>(d_lo_all + lo_off),
                              static_cast<int64_t>(lv));
                    if (ai.cnt_idx >= 0) {
                        const size_t c_off = static_cast<size_t>(ai.cnt_idx) * S + s;
                        atomicAdd(reinterpret_cast<U64 *>(d_cnt_all + c_off), static_cast<U64>(c));
                    }
                }
                break;
            }
            case TENZZA_MA_AGG_MAX_I64: {
                const uint64_t c = (ai.cnt_idx >= 0)
                                       ? s_cnt[static_cast<size_t>(ai.cnt_idx) * S + s]
                                       : rc;
                if (c > 0ULL) {
                    AtomicMax(reinterpret_cast<int64_t *>(d_lo_all + lo_off),
                              static_cast<int64_t>(lv));
                    if (ai.cnt_idx >= 0) {
                        const size_t c_off = static_cast<size_t>(ai.cnt_idx) * S + s;
                        atomicAdd(reinterpret_cast<U64 *>(d_cnt_all + c_off), static_cast<U64>(c));
                    }
                }
                break;
            }
            case TENZZA_MA_AGG_COUNT_DISTINCT_I64:
                if (ai.is_small_distinct && lv != 0ULL) {
                    atomicOr(reinterpret_cast<U64 *>(d_lo_all + lo_off), static_cast<U64>(lv));
                }
                break;
            default:
                break;
            }
        }
    }
}

// L2-resident global direct-indexed kernel when 64 < S <= 65536 (with 1-slot row combiner).
__global__ void DirectGlobalMultiAggKernel(DevBlockDomain dom, DevFilterPack fp,
                                           DevKeyPack kp, DevDirectKeyDesc dk, DevAggPack ap,
                                           uint64_t *__restrict__ d_rows,
                                           uint64_t *__restrict__ d_lo_all,
                                           int64_t *__restrict__ d_hi_all,
                                           uint64_t *__restrict__ d_cnt_all) {
    const uint32_t S = dk.total_slots;
    uint64_t r_start = 0ULL, r_end = 0ULL;
    BlockRowRange(dom, r_start, r_end);

    uint32_t cur_slot = 0xFFFFFFFFu;
    uint64_t acc_rows = 0ULL;

    for (uint64_t r = r_start + threadIdx.x; r < r_end; r += 256ULL) {
        if (fp.num_filters > 0u && !EvalMultiFiltersDev(fp, r)) continue;
        const uint32_t slot = EvalDirectSlotDev(kp, dk, r);
        if (slot != cur_slot) {
            if (cur_slot != 0xFFFFFFFFu) {
                atomicAdd(reinterpret_cast<U64 *>(d_rows + cur_slot), static_cast<U64>(acc_rows));
            }
            cur_slot = slot;
            acc_rows = 1ULL;
        } else {
            ++acc_rows;
        }
        AccumRowIntoSlotGlobalDev(ap, r, slot, S, d_lo_all, d_hi_all, d_cnt_all);
    }
    if (cur_slot != 0xFFFFFFFFu) {
        atomicAdd(reinterpret_cast<U64 *>(d_rows + cur_slot), static_cast<U64>(acc_rows));
    }
}

__global__ void DirectGatherAggsKernel(const uint32_t *__restrict__ active_slots,
                                       uint32_t G, uint32_t S, DevAggPack ap,
                                       const uint64_t *__restrict__ d_rows,
                                       const uint64_t *__restrict__ d_lo_all,
                                       const int64_t *__restrict__ d_hi_all,
                                       const uint64_t *__restrict__ d_cnt_all,
                                       uint64_t *__restrict__ d_out_lo,
                                       int64_t *__restrict__ d_out_hi,
                                       int64_t *__restrict__ d_out_cnt) {
    const uint32_t gid = blockIdx.x * 256u + threadIdx.x;
    if (gid >= G) return;
    const uint32_t s = active_slots[gid];
    const uint64_t rows = d_rows[s];
    for (uint32_t a = 0u; a < ap.num_aggs; ++a) {
        uint64_t lo = 0ULL;
        int64_t hi = 0LL, cnt = 0LL;
        ExtractAggOutputAtDev(ap.items[a], rows, s, S, d_lo_all, d_hi_all, d_cnt_all, lo, hi, cnt);
        const size_t dst = static_cast<size_t>(a) * G + gid;
        d_out_lo[dst] = lo;
        d_out_hi[dst] = hi;
        d_out_cnt[dst] = cnt;
    }
}

// ============================================================================
// 6. Path 3: General Lock-Free Adaptive Hash-Table Grouped Kernels
// ============================================================================

// Spin-free single-CAS insert into `d_ht[cap]` (`(tag << 32) | (owner_row + 1)`).
// Returns slot index in [0, cap), or 0xFFFFFFFFu on probe overflow or max_out exceeded.
__device__ __forceinline__ uint32_t InsertOrFindGroupSlotDev(
    uint64_t *__restrict__ d_ht, uint32_t mask,
    const DevKeyPack &kp, uint64_t r,
    int64_t k0, int64_t k1, uint32_t null_mask,
    uint32_t max_out_u32,
    uint32_t *__restrict__ d_num_groups,
    uint32_t *__restrict__ d_overflow) {
    const uint32_t h1 = MixPairHash1(k0, k1, null_mask);
    const uint32_t tag = MixPairHash2(k0, k1, null_mask);
    const uint64_t want =
        (static_cast<uint64_t>(tag) << 32) | static_cast<uint64_t>(static_cast<uint32_t>(r) + 1u);

    for (uint32_t p = 0u; p < kMultiAggMaxProbes; ++p) {
        const uint32_t s = (h1 + p) & mask;
        uint64_t cur = d_ht[s];
        if (cur == 0ULL) {
            const uint64_t prev = static_cast<uint64_t>(
                atomicCAS(reinterpret_cast<U64 *>(d_ht + s),
                          static_cast<U64>(0ULL), static_cast<U64>(want)));
            if (prev == 0ULL) {
                const uint32_t old_g = atomicAdd(d_num_groups, 1u);
                if (old_g >= max_out_u32) {
                    atomicOr(d_overflow, 2u);
                    return 0xFFFFFFFFu;
                }
                return s;
            }
            cur = prev;
        }
        if (static_cast<uint32_t>(cur >> 32) != tag) continue;
        const uint32_t o = static_cast<uint32_t>(cur) - 1u;
        if (SameGroupKeysAtRowDev(kp, o, k0, k1, null_mask)) {
            return s;
        }
    }
    atomicOr(d_overflow, 1u);
    return 0xFFFFFFFFu;
}

__device__ __forceinline__ uint32_t FindExistingGroupSlotDev(
    const uint64_t *__restrict__ d_ht, uint32_t mask,
    const DevKeyPack &kp, int64_t k0, int64_t k1, uint32_t null_mask) {
    const uint32_t h1 = MixPairHash1(k0, k1, null_mask);
    const uint32_t tag = MixPairHash2(k0, k1, null_mask);
    for (uint32_t p = 0u; p < kMultiAggMaxProbes; ++p) {
        const uint32_t s = (h1 + p) & mask;
        const uint64_t cur = d_ht[s];
        if (cur == 0ULL) return 0xFFFFFFFFu;
        if (static_cast<uint32_t>(cur >> 32) != tag) continue;
        const uint32_t o = static_cast<uint32_t>(cur) - 1u;
        if (SameGroupKeysAtRowDev(kp, o, k0, k1, null_mask)) return s;
    }
    return 0xFFFFFFFFu;
}

// Method A: Single-Pass Hash Insert + Accumulate directly at slot `s`.
__global__ void HashSinglePassMultiAggKernel(
    DevBlockDomain dom, DevFilterPack fp, DevKeyPack kp, DevAggPack ap,
    uint64_t *__restrict__ d_ht, uint32_t cap, uint32_t max_out_u32,
    uint64_t *__restrict__ d_rows,
    uint64_t *__restrict__ d_lo_all,
    int64_t *__restrict__ d_hi_all,
    uint64_t *__restrict__ d_cnt_all,
    uint32_t *__restrict__ d_num_groups,
    uint32_t *__restrict__ d_overflow) {
    const uint32_t mask = cap - 1u;
    uint64_t r_start = 0ULL, r_end = 0ULL;
    BlockRowRange(dom, r_start, r_end);

    for (uint64_t r = r_start + threadIdx.x; r < r_end; r += 256ULL) {
        if (fp.num_filters > 0u && !EvalMultiFiltersDev(fp, r)) continue;
        if (MaAtomicLoadRelaxedAgent(d_overflow) != 0u) {
            return;
        }
        int64_t k0 = 0LL, k1 = 0LL;
        uint32_t nm = 0u;
        EvalGroupKeysDev(kp, r, k0, k1, nm);
        const uint32_t s = InsertOrFindGroupSlotDev(
            d_ht, mask, kp, r, k0, k1, nm, max_out_u32, d_num_groups, d_overflow);
        if (s == 0xFFFFFFFFu) return;
        atomicAdd(reinterpret_cast<U64 *>(d_rows + s), static_cast<U64>(1ULL));
        AccumRowIntoSlotGlobalDev(ap, r, s, cap, d_lo_all, d_hi_all, d_cnt_all);
    }
}

// Method A Compaction: compact occupied slots of `d_ht` into dense [0..G-1] outputs.
__global__ void HashCompactSlotsKernel(
    const uint64_t *__restrict__ d_ht, uint32_t cap, uint32_t G,
    DevKeyPack kp, DevAggPack ap,
    const uint64_t *__restrict__ d_rows,
    const uint64_t *__restrict__ d_lo_all,
    const int64_t *__restrict__ d_hi_all,
    const uint64_t *__restrict__ d_cnt_all,
    uint32_t *__restrict__ d_slot_gid,
    uint64_t *__restrict__ d_group_rows,
    int64_t *__restrict__ d_out_keys,
    uint8_t *__restrict__ d_out_key_nulls,
    uint64_t *__restrict__ d_out_lo,
    int64_t *__restrict__ d_out_hi,
    int64_t *__restrict__ d_out_cnt,
    uint32_t *__restrict__ d_out_pos) {
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t s = blockIdx.x * 256u + threadIdx.x; s < cap; s += stride) {
        const uint64_t ot = d_ht[s];
        if (ot == 0ULL) continue;
        const uint32_t gid = atomicAdd(d_out_pos, 1u);
        if (gid >= G) continue;
        if (d_slot_gid) d_slot_gid[s] = gid;
        const uint64_t rows = d_rows[s];
        if (d_group_rows) d_group_rows[gid] = rows;

        const uint32_t o = static_cast<uint32_t>(ot) - 1u;
        int64_t k0 = 0LL, k1 = 0LL;
        uint32_t nm = 0u;
        EvalGroupKeysDev(kp, o, k0, k1, nm);
        d_out_keys[gid] = k0;
        d_out_key_nulls[gid] = static_cast<uint8_t>(nm & 1u);
        if (kp.num_keys == 2u) {
            d_out_keys[static_cast<size_t>(G) + gid] = k1;
            d_out_key_nulls[static_cast<size_t>(G) + gid] = static_cast<uint8_t>((nm >> 1u) & 1u);
        }

        for (uint32_t a = 0u; a < ap.num_aggs; ++a) {
            const DevAggItem &ai = ap.items[a];
            if (ai.is_arb_distinct) continue;
            uint64_t lo = 0ULL;
            int64_t hi = 0LL, cnt = 0LL;
            ExtractAggOutputAtDev(ai, rows, s, cap, d_lo_all, d_hi_all, d_cnt_all,
                                  lo, hi, cnt);
            const size_t dst = static_cast<size_t>(a) * G + gid;
            d_out_lo[dst] = lo;
            d_out_cnt[dst] = cnt;
            if (ai.hi_idx >= 0) {
                d_out_hi[static_cast<size_t>(ai.hi_idx) * G + gid] = hi;
            }
        }
    }
}

// Method B Pass 1A: Key discovery only into lightweight `d_ht[cap]` (8 B/slot).
__global__ void HashDiscoverKeysKernel(
    DevBlockDomain dom, DevFilterPack fp, DevKeyPack kp,
    uint64_t *__restrict__ d_ht, uint32_t cap, uint32_t max_out_u32,
    uint32_t *__restrict__ d_num_groups,
    uint32_t *__restrict__ d_overflow) {
    const uint32_t mask = cap - 1u;
    uint64_t r_start = 0ULL, r_end = 0ULL;
    BlockRowRange(dom, r_start, r_end);

    for (uint64_t r = r_start + threadIdx.x; r < r_end; r += 256ULL) {
        if (fp.num_filters > 0u && !EvalMultiFiltersDev(fp, r)) continue;
        if (MaAtomicLoadRelaxedAgent(d_overflow) != 0u) {
            return;
        }
        int64_t k0 = 0LL, k1 = 0LL;
        uint32_t nm = 0u;
        EvalGroupKeysDev(kp, r, k0, k1, nm);
        const uint32_t s = InsertOrFindGroupSlotDev(
            d_ht, mask, kp, r, k0, k1, nm, max_out_u32, d_num_groups, d_overflow);
        if (s == 0xFFFFFFFFu) return;
    }
}

// Method B Pass 1B: Assign immutable dense GIDs [0..G-1] and extract keys.
__global__ void HashAssignGidAndKeysKernel(
    const uint64_t *__restrict__ d_ht, uint32_t cap, uint32_t G,
    DevKeyPack kp,
    uint32_t *__restrict__ d_slot_gid,
    int64_t *__restrict__ d_out_keys,
    uint8_t *__restrict__ d_out_key_nulls,
    uint32_t *__restrict__ d_out_pos) {
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t s = blockIdx.x * 256u + threadIdx.x; s < cap; s += stride) {
        const uint64_t ot = d_ht[s];
        if (ot == 0ULL) continue;
        const uint32_t gid = atomicAdd(d_out_pos, 1u);
        if (gid >= G) continue;
        d_slot_gid[s] = gid;
        const uint32_t o = static_cast<uint32_t>(ot) - 1u;
        int64_t k0 = 0LL, k1 = 0LL;
        uint32_t nm = 0u;
        EvalGroupKeysDev(kp, o, k0, k1, nm);
        d_out_keys[gid] = k0;
        d_out_key_nulls[gid] = static_cast<uint8_t>(nm & 1u);
        if (kp.num_keys == 2u) {
            d_out_keys[static_cast<size_t>(G) + gid] = k1;
            d_out_key_nulls[static_cast<size_t>(G) + gid] = static_cast<uint8_t>((nm >> 1u) & 1u);
        }
    }
}

// Method B Pass 1C: Accumulate compact dense agg arrays indexed by immutable `gid in [0..G-1]`.
__global__ void HashAccumByGidKernel(
    DevBlockDomain dom, DevFilterPack fp, DevKeyPack kp, DevAggPack ap,
    const uint64_t *__restrict__ d_ht, uint32_t cap,
    const uint32_t *__restrict__ d_slot_gid, uint32_t G,
    uint64_t *__restrict__ d_rows,
    uint64_t *__restrict__ d_lo_all,
    int64_t *__restrict__ d_hi_all,
    uint64_t *__restrict__ d_cnt_all) {
    const uint32_t mask = cap - 1u;
    uint64_t r_start = 0ULL, r_end = 0ULL;
    BlockRowRange(dom, r_start, r_end);

    for (uint64_t r = r_start + threadIdx.x; r < r_end; r += 256ULL) {
        if (fp.num_filters > 0u && !EvalMultiFiltersDev(fp, r)) continue;
        int64_t k0 = 0LL, k1 = 0LL;
        uint32_t nm = 0u;
        EvalGroupKeysDev(kp, r, k0, k1, nm);
        const uint32_t s = FindExistingGroupSlotDev(d_ht, mask, kp, k0, k1, nm);
        if (s == 0xFFFFFFFFu) continue;
        const uint32_t gid = d_slot_gid[s];
        atomicAdd(reinterpret_cast<U64 *>(d_rows + gid), static_cast<U64>(1ULL));
        AccumRowIntoSlotGlobalDev(ap, r, gid, G, d_lo_all, d_hi_all, d_cnt_all);
    }
}

__global__ void DenseFinalizeInPlaceKernel(
    uint32_t G, DevAggPack ap,
    uint64_t *__restrict__ d_lo_all,
    const uint64_t *__restrict__ d_cnt_all) {
    const uint32_t gid = blockIdx.x * 256u + threadIdx.x;
    if (gid >= G) return;
    for (uint32_t a = 0u; a < ap.num_aggs; ++a) {
        const DevAggItem &ai = ap.items[a];
        if (ai.lo_idx < 0) continue;
        const size_t lo_off = static_cast<size_t>(ai.lo_idx) * G + gid;
        if ((ai.kind == TENZZA_MA_AGG_MIN_I64 || ai.kind == TENZZA_MA_AGG_MAX_I64) && ai.cnt_idx >= 0) {
            if (d_cnt_all[static_cast<size_t>(ai.cnt_idx) * G + gid] == 0ULL) {
                d_lo_all[lo_off] = 0ULL;
            }
        } else if (ai.kind == TENZZA_MA_AGG_COUNT_DISTINCT_I64 && ai.is_small_distinct) {
            d_lo_all[lo_off] = static_cast<uint64_t>(__popcll(static_cast<U64>(d_lo_all[lo_off])));
        }
    }
}

// ============================================================================
// 7. Pass 2: Exact Lock-Free Grouped Arbitrary-Domain COUNT(DISTINCT i64)
// ============================================================================

// Fast L2-resident inline per-group hash-sets when G <= 256 (ZERO owner chases!).
template <bool IsDirect>
__global__ void GroupedInlineDistinctKernel(
    DevBlockDomain dom, DevFilterPack fp, DevKeyPack kp, DevDirectKeyDesc dk,
    const uint64_t *__restrict__ d_ht, uint32_t ht_mask,
    const uint32_t *__restrict__ d_slot_gid,
    const void *__restrict__ dist_data, uint8_t dist_w, const uint8_t *__restrict__ dist_valid,
    const uint32_t *__restrict__ d_sub_off, const uint32_t *__restrict__ d_sub_cap,
    uint32_t G,
    uint64_t *__restrict__ d_val_sets,
    uint64_t *__restrict__ d_dist_cnt,
    uint32_t *__restrict__ d_zero_seen,
    uint32_t *__restrict__ d_retry) {
    __shared__ uint32_t sh_off[kInlineDistMaxGroups];
    __shared__ uint32_t sh_cap[kInlineDistMaxGroups];
    __shared__ uint32_t sh_dist[kInlineDistMaxGroups];
    __shared__ uint32_t sh_zero[kInlineDistMaxGroups];
    __shared__ uint64_t s_seen[8u * 64u]; // 4 KiB race-free LDS dedup cache for top 8 groups

    const uint32_t tx = threadIdx.x;
    if (tx < G) {
        sh_off[tx] = d_sub_off[tx];
        sh_cap[tx] = d_sub_cap[tx];
        sh_dist[tx] = 0u;
        sh_zero[tx] = 0u;
    }
    s_seen[tx] = 0ULL;
    s_seen[tx + 256u] = 0ULL;
    __syncthreads();

    uint64_t r_start = 0ULL, r_end = 0ULL;
    BlockRowRange(dom, r_start, r_end);

    uint32_t last_gid0 = 0xFFFFFFFFu, last_gid1 = 0xFFFFFFFFu;
    uint64_t last_uv0 = 0ULL, last_uv1 = 0ULL;

    for (uint64_t r = r_start + tx; r < r_end; r += 256ULL) {
        if (fp.num_filters > 0u && !EvalMultiFiltersDev(fp, r)) continue;
        if (dist_valid && dist_valid[r] == 0u) continue;
        if (MaAtomicLoadRelaxedAgent(d_retry) != 0u) break;

        uint32_t gid = 0xFFFFFFFFu;
        if constexpr (IsDirect) {
            const uint32_t s = EvalDirectSlotDev(kp, dk, r);
            gid = d_slot_gid[s];
        } else {
            int64_t k0 = 0LL, k1 = 0LL;
            uint32_t nm = 0u;
            EvalGroupKeysDev(kp, r, k0, k1, nm);
            const uint32_t s = FindExistingGroupSlotDev(d_ht, ht_mask, kp, k0, k1, nm);
            if (s != 0xFFFFFFFFu) gid = d_slot_gid[s];
        }
        if (gid >= G) continue;

        const uint64_t uv = static_cast<uint64_t>(ReadFixedValDev(dist_data, dist_w, r));
        if ((gid == last_gid0 && uv == last_uv0) || (gid == last_gid1 && uv == last_uv1)) continue;
        last_gid1 = last_gid0;
        last_uv1 = last_uv0;
        last_gid0 = gid;
        last_uv0 = uv;

        if (uv == 0ULL) {
            if (sh_zero[gid] == 0u) atomicOr(sh_zero + gid, 1u);
            continue;
        }

        const uint32_t h = MixU64To32(uv);
        if (gid < 8u) {
            const uint64_t prev_s = static_cast<uint64_t>(
                atomicExch(reinterpret_cast<U64 *>(&s_seen[(gid << 6u) | (h & 63u)]),
                           static_cast<U64>(uv)));
            if (prev_s == uv) continue;
        }

        const uint32_t cap = sh_cap[gid];
        uint64_t *__restrict__ set_ptr = d_val_sets + static_cast<size_t>(sh_off[gid]);
        uint32_t pos = static_cast<uint32_t>(
            (static_cast<uint64_t>(h) * static_cast<uint64_t>(cap)) >> 32);
        const uint32_t max_p = (cap < 1024u) ? cap : 1024u;

        bool done = false;
        for (uint32_t p = 0u; p < max_p; ++p) {
            const uint64_t cur = set_ptr[pos];
            if (cur == uv) {
                done = true;
                break;
            }
            if (cur == 0ULL) {
                const uint64_t prev = static_cast<uint64_t>(
                    atomicCAS(reinterpret_cast<U64 *>(set_ptr + pos),
                              static_cast<U64>(0ULL), static_cast<U64>(uv)));
                if (prev == 0ULL) {
                    atomicAdd(sh_dist + gid, 1u);
                    done = true;
                    break;
                }
                if (prev == uv) {
                    done = true;
                    break;
                }
            }
            if (++pos == cap) pos = 0u;
        }
        if (!done) atomicOr(d_retry, 1u);
    }

    __syncthreads();
    if (tx < G) {
        if (sh_dist[tx] != 0u) {
            atomicAdd(reinterpret_cast<U64 *>(d_dist_cnt + tx), static_cast<U64>(sh_dist[tx]));
        }
        if (sh_zero[tx] != 0u) {
            atomicOr(d_zero_seen + tx, 1u);
        }
    }
}

// General 100% spin-free, collision-free tagged owner-row (gid, val) dedup hash table
// supporting ANY number of groups G (1 to tens of millions).
template <bool IsDirect>
__global__ void GroupedTaggedDistinctKernel(
    DevBlockDomain dom, DevFilterPack fp, DevKeyPack kp, DevDirectKeyDesc dk,
    const uint64_t *__restrict__ d_ht, uint32_t ht_mask,
    const uint32_t *__restrict__ d_slot_gid,
    const void *__restrict__ dist_data, uint8_t dist_w, const uint8_t *__restrict__ dist_valid,
    uint64_t *__restrict__ d_dist_ht, uint32_t dist_mask,
    uint64_t *__restrict__ d_dist_cnt,
    uint32_t *__restrict__ d_retry) {
    uint64_t r_start = 0ULL, r_end = 0ULL;
    BlockRowRange(dom, r_start, r_end);

    uint32_t last_gid = 0xFFFFFFFFu;
    int64_t last_dv = 0LL;

    for (uint64_t r = r_start + threadIdx.x; r < r_end; r += 256ULL) {
        if (fp.num_filters > 0u && !EvalMultiFiltersDev(fp, r)) continue;
        if (dist_valid && dist_valid[r] == 0u) continue;
        if (MaAtomicLoadRelaxedAgent(d_retry) != 0u) return;

        int64_t k0 = 0LL, k1 = 0LL;
        uint32_t nm = 0u;
        uint32_t gid = 0xFFFFFFFFu;
        if constexpr (IsDirect) {
            const uint32_t s = EvalDirectSlotDev(kp, dk, r);
            gid = d_slot_gid[s];
            if (gid == 0xFFFFFFFFu) continue;
            EvalGroupKeysDev(kp, r, k0, k1, nm);
        } else {
            EvalGroupKeysDev(kp, r, k0, k1, nm);
            const uint32_t s = FindExistingGroupSlotDev(d_ht, ht_mask, kp, k0, k1, nm);
            if (s == 0xFFFFFFFFu) continue;
            gid = d_slot_gid[s];
        }

        const int64_t dv = ReadFixedValDev(dist_data, dist_w, r);
        if (gid == last_gid && dv == last_dv) continue;
        last_gid = gid;
        last_dv = dv;

        const uint32_t h1 = MixPairHash1(static_cast<int64_t>(gid), dv, 3u);
        const uint32_t tag = MixPairHash2(static_cast<int64_t>(gid), dv, 3u);
        const uint64_t want =
            (static_cast<uint64_t>(tag) << 32) |
            static_cast<uint64_t>(static_cast<uint32_t>(r) + 1u);

        bool done = false;
        for (uint32_t p = 0u; p < kMultiAggMaxProbes; ++p) {
            const uint32_t s = (h1 + p) & dist_mask;
            uint64_t cur = d_dist_ht[s];
            if (cur == 0ULL) {
                const uint64_t prev = static_cast<uint64_t>(
                    atomicCAS(reinterpret_cast<U64 *>(d_dist_ht + s),
                              static_cast<U64>(0ULL), static_cast<U64>(want)));
                if (prev == 0ULL) {
                    atomicAdd(reinterpret_cast<U64 *>(d_dist_cnt + gid), static_cast<U64>(1ULL));
                    done = true;
                    break;
                }
                cur = prev;
            }
            if (static_cast<uint32_t>(cur >> 32) != tag) continue;
            const uint32_t o = static_cast<uint32_t>(cur) - 1u;
            if (ReadFixedValDev(dist_data, dist_w, o) == dv &&
                SameGroupKeysAtRowDev(kp, o, k0, k1, nm)) {
                done = true;
                break;
            }
        }
        if (!done) {
            atomicOr(d_retry, 1u);
            return;
        }
    }
}


} // namespace

void LaunchInitAggPlanes(uint32_t grid, hipStream_t stream, const DevAggPack &ap, size_t cap,
                         uint64_t *d_lo_all) {
    InitAggPlanesKernel<<<grid, 256, 0, stream>>>(ap, cap, d_lo_all);
}

void LaunchUngroupedMultiAgg(uint32_t grid, hipStream_t stream, const DevBlockDomain &dom,
                             const DevFilterPack &fp, const DevAggPack &ap,
                             uint64_t *d_matched_rows, uint64_t *d_out_lo, int64_t *d_out_hi,
                             uint64_t *d_out_cnt) {
    UngroupedMultiAggKernel<<<grid, 256, 0, stream>>>(dom, fp, ap, d_matched_rows, d_out_lo,
                                                      d_out_hi, d_out_cnt);
}

void LaunchUngroupedDistinctI64(uint32_t grid, hipStream_t stream, const DevBlockDomain &dom,
                                const DevFilterPack &fp, const void *dist_data, uint8_t dist_w,
                                const uint8_t *dist_valid, uint64_t *d_table, uint32_t mask,
                                uint64_t *d_cnt, uint32_t *d_zero_seen, uint32_t *d_retry) {
    UngroupedDistinctI64Kernel<<<grid, 256, 0, stream>>>(dom, fp, dist_data, dist_w, dist_valid,
                                                         d_table, mask, d_cnt, d_zero_seen,
                                                         d_retry);
}

void LaunchDirectSmemMultiAgg(uint32_t grid, size_t smem_bytes, hipStream_t stream,
                              const DevBlockDomain &dom, const DevFilterPack &fp,
                              const DevKeyPack &kp, const DevDirectKeyDesc &dk,
                              const DevAggPack &ap, uint64_t *d_rows, uint64_t *d_lo_all,
                              int64_t *d_hi_all, uint64_t *d_cnt_all) {
    DirectSmemMultiAggKernel<<<grid, 256, smem_bytes, stream>>>(dom, fp, kp, dk, ap, d_rows,
                                                                d_lo_all, d_hi_all, d_cnt_all);
}

void LaunchDirectGlobalMultiAgg(uint32_t grid, hipStream_t stream, const DevBlockDomain &dom,
                                const DevFilterPack &fp, const DevKeyPack &kp,
                                const DevDirectKeyDesc &dk, const DevAggPack &ap, uint64_t *d_rows,
                                uint64_t *d_lo_all, int64_t *d_hi_all, uint64_t *d_cnt_all) {
    DirectGlobalMultiAggKernel<<<grid, 256, 0, stream>>>(dom, fp, kp, dk, ap, d_rows, d_lo_all,
                                                         d_hi_all, d_cnt_all);
}

void LaunchDirectGatherAggs(uint32_t grid, hipStream_t stream, const uint32_t *active_slots,
                            uint32_t G, uint32_t S, const DevAggPack &ap, const uint64_t *d_rows,
                            const uint64_t *d_lo_all, const int64_t *d_hi_all,
                            const uint64_t *d_cnt_all, uint64_t *d_out_lo, int64_t *d_out_hi,
                            int64_t *d_out_cnt) {
    DirectGatherAggsKernel<<<grid, 256, 0, stream>>>(active_slots, G, S, ap, d_rows, d_lo_all,
                                                     d_hi_all, d_cnt_all, d_out_lo, d_out_hi,
                                                     d_out_cnt);
}

void LaunchHashSinglePassMultiAgg(uint32_t grid, hipStream_t stream, const DevBlockDomain &dom,
                                  const DevFilterPack &fp, const DevKeyPack &kp,
                                  const DevAggPack &ap, uint64_t *d_ht, uint32_t cap,
                                  uint32_t max_out_u32, uint64_t *d_rows, uint64_t *d_lo_all,
                                  int64_t *d_hi_all, uint64_t *d_cnt_all, uint32_t *d_num_groups,
                                  uint32_t *d_overflow) {
    HashSinglePassMultiAggKernel<<<grid, 256, 0, stream>>>(dom, fp, kp, ap, d_ht, cap, max_out_u32,
                                                           d_rows, d_lo_all, d_hi_all, d_cnt_all,
                                                           d_num_groups, d_overflow);
}

void LaunchHashCompactSlots(uint32_t grid, hipStream_t stream, const uint64_t *d_ht, uint32_t cap,
                            uint32_t G, const DevKeyPack &kp, const DevAggPack &ap,
                            const uint64_t *d_rows, const uint64_t *d_lo_all,
                            const int64_t *d_hi_all, const uint64_t *d_cnt_all,
                            uint32_t *d_slot_gid, uint64_t *d_group_rows, int64_t *d_out_keys,
                            uint8_t *d_out_key_nulls, uint64_t *d_out_lo, int64_t *d_out_hi,
                            int64_t *d_out_cnt, uint32_t *d_out_pos) {
    HashCompactSlotsKernel<<<grid, 256, 0, stream>>>(
        d_ht, cap, G, kp, ap, d_rows, d_lo_all, d_hi_all, d_cnt_all, d_slot_gid, d_group_rows,
        d_out_keys, d_out_key_nulls, d_out_lo, d_out_hi, d_out_cnt, d_out_pos);
}

void LaunchHashDiscoverKeys(uint32_t grid, hipStream_t stream, const DevBlockDomain &dom,
                            const DevFilterPack &fp, const DevKeyPack &kp, uint64_t *d_ht,
                            uint32_t cap, uint32_t max_out_u32, uint32_t *d_num_groups,
                            uint32_t *d_overflow) {
    HashDiscoverKeysKernel<<<grid, 256, 0, stream>>>(dom, fp, kp, d_ht, cap, max_out_u32,
                                                     d_num_groups, d_overflow);
}

void LaunchHashAssignGidAndKeys(uint32_t grid, hipStream_t stream, const uint64_t *d_ht,
                                uint32_t cap, uint32_t G, const DevKeyPack &kp,
                                uint32_t *d_slot_gid, int64_t *d_out_keys, uint8_t *d_out_key_nulls,
                                uint32_t *d_out_pos) {
    HashAssignGidAndKeysKernel<<<grid, 256, 0, stream>>>(d_ht, cap, G, kp, d_slot_gid, d_out_keys,
                                                         d_out_key_nulls, d_out_pos);
}

void LaunchHashAccumByGid(uint32_t grid, hipStream_t stream, const DevBlockDomain &dom,
                          const DevFilterPack &fp, const DevKeyPack &kp, const DevAggPack &ap,
                          const uint64_t *d_ht, uint32_t cap, const uint32_t *d_slot_gid,
                          uint32_t G, uint64_t *d_rows, uint64_t *d_lo_all, int64_t *d_hi_all,
                          uint64_t *d_cnt_all) {
    HashAccumByGidKernel<<<grid, 256, 0, stream>>>(dom, fp, kp, ap, d_ht, cap, d_slot_gid, G,
                                                   d_rows, d_lo_all, d_hi_all, d_cnt_all);
}

void LaunchDenseFinalizeInPlace(uint32_t grid, hipStream_t stream, uint32_t G, const DevAggPack &ap,
                                uint64_t *d_lo_all, const uint64_t *d_cnt_all) {
    DenseFinalizeInPlaceKernel<<<grid, 256, 0, stream>>>(G, ap, d_lo_all, d_cnt_all);
}

void LaunchGroupedInlineDistinct(bool is_direct, uint32_t grid, hipStream_t stream,
                                 const DevBlockDomain &dom, const DevFilterPack &fp,
                                 const DevKeyPack &kp, const DevDirectKeyDesc &dk,
                                 const uint64_t *d_ht, uint32_t ht_mask,
                                 const uint32_t *d_slot_gid, const void *dist_data, uint8_t dist_w,
                                 const uint8_t *dist_valid, const uint32_t *d_sub_off,
                                 const uint32_t *d_sub_cap, uint32_t G, uint64_t *d_val_sets,
                                 uint64_t *d_dist_cnt, uint32_t *d_zero_seen, uint32_t *d_retry) {
    if (is_direct) {
        GroupedInlineDistinctKernel<true><<<grid, 256, 0, stream>>>(
            dom, fp, kp, dk, d_ht, ht_mask, d_slot_gid, dist_data, dist_w, dist_valid, d_sub_off,
            d_sub_cap, G, d_val_sets, d_dist_cnt, d_zero_seen, d_retry);
    } else {
        GroupedInlineDistinctKernel<false><<<grid, 256, 0, stream>>>(
            dom, fp, kp, dk, d_ht, ht_mask, d_slot_gid, dist_data, dist_w, dist_valid, d_sub_off,
            d_sub_cap, G, d_val_sets, d_dist_cnt, d_zero_seen, d_retry);
    }
}

void LaunchGroupedTaggedDistinct(bool is_direct, uint32_t grid, hipStream_t stream,
                                 const DevBlockDomain &dom, const DevFilterPack &fp,
                                 const DevKeyPack &kp, const DevDirectKeyDesc &dk,
                                 const uint64_t *d_ht, uint32_t ht_mask,
                                 const uint32_t *d_slot_gid, const void *dist_data, uint8_t dist_w,
                                 const uint8_t *dist_valid, uint64_t *d_dist_ht, uint32_t dist_mask,
                                 uint64_t *d_dist_cnt, uint32_t *d_retry) {
    if (is_direct) {
        GroupedTaggedDistinctKernel<true><<<grid, 256, 0, stream>>>(
            dom, fp, kp, dk, d_ht, ht_mask, d_slot_gid, dist_data, dist_w, dist_valid, d_dist_ht,
            dist_mask, d_dist_cnt, d_retry);
    } else {
        GroupedTaggedDistinctKernel<false><<<grid, 256, 0, stream>>>(
            dom, fp, kp, dk, d_ht, ht_mask, d_slot_gid, dist_data, dist_w, dist_valid, d_dist_ht,
            dist_mask, d_dist_cnt, d_retry);
    }
}

} // namespace res_multi_agg
} // namespace tenzza::storage::internal

namespace tenzza::storage::internal {
namespace {
__global__ void WarmupGroupedMultiAggNoopKernel() {}
} // namespace
void WarmupGroupedMultiAggModule(hipStream_t stream) {
    WarmupGroupedMultiAggNoopKernel<<<1, 1, 0, stream>>>();
    (void)hipGetLastError();
}
} // namespace tenzza::storage::internal
