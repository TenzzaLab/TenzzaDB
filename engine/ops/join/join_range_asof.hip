// SPDX-License-Identifier: Apache-2.0
// Tier-1 GPU Sort-Merge Range Join (J7) and DuckDB-Exact ASOF Join (J8):
//   - tenzza_join_range_sort_merge
//   - tenzza_join_asof_eval
// Built strictly on branch-free primitives: tenzza_sort_multi_key_filtered, O(log B)
// device binary search, tenzza_prim_prefix_sum, tenzza_prim_select_nonzero,
// tenzza_join_skew_expand_eval, and tenzza_expr_eval_microtile (residual predicates).
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe; zero CUB/rocPRIM headers).

#include "ops/join/join_range_asof.hpp"
#include "runtime/prim_compat.hpp"
#include "runtime/scratch_arena_pool.hpp"

namespace tenzza::join::range_asof {
namespace {

constexpr size_t kArenaAlign = 256u;

inline size_t AlignUpArena(size_t n, size_t a = kArenaAlign) { return (n + a - 1u) & ~(a - 1u); }

inline bool AddArenaRegion(size_t &tot, size_t cnt, size_t elem) {
    uint64_t b = 0ULL;
    if (MulOverflowU64(static_cast<uint64_t>(cnt), static_cast<uint64_t>(elem), &b)) return false;
    const size_t mr = (b == 0ULL) ? kArenaAlign : static_cast<size_t>(b);
    if (mr > std::numeric_limits<size_t>::max() - (kArenaAlign - 1u)) return false;
    const size_t al = AlignUpArena(mr);
    if (al > std::numeric_limits<size_t>::max() - tot) return false;
    tot += al;
    return true;
}

struct ArenaBump {
    uint8_t *base = nullptr;
    size_t cap = 0u, off = 0u;
    ArenaBump(uint8_t *p, size_t c) : base(p), cap(c) {}
    void *AllocBytes(size_t b) {
        const size_t al = AlignUpArena(b == 0u ? kArenaAlign : b);
        if (off > cap || al > cap - off) return nullptr;
        void *out = base + off;
        off += al;
        return out;
    }
    template <typename T>
    T *Alloc(size_t n) {
        uint64_t b = 0ULL;
        return MulOverflowU64(static_cast<uint64_t>(n), static_cast<uint64_t>(sizeof(T)), &b)
                   ? nullptr
                   : static_cast<T *>(AllocBytes(static_cast<size_t>(b)));
    }
};

inline tenzza::runtime::arena_pool::ExecLane ArenaLaneFor(size_t need) {
    return (need <= tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes)
               ? tenzza::runtime::arena_pool::ExecLane::FAST
               : tenzza::runtime::arena_pool::ExecLane::HEAVY;
}

using RowU32Iter = tenzza::runtime::prim::CountingIterator<uint32_t>;

constexpr uint32_t kMaxRangeBounds = TENZZA_JOIN_MAX_KEYS;

struct RangeKeysDev {
    tenzza::join::codec::JoinKeyColumnDevice equi_b[TENZZA_JOIN_MAX_KEYS];
    tenzza::join::codec::JoinKeyColumnDevice equi_p[TENZZA_JOIN_MAX_KEYS];
    uint8_t equi_ndf[TENZZA_JOIN_MAX_KEYS];
    uint32_t num_equi;

    tenzza::join::codec::JoinKeyColumnDevice range_b;
    tenzza::join::codec::JoinKeyColumnDevice range_p[kMaxRangeBounds];
    uint8_t range_ops[kMaxRangeBounds];
    uint32_t num_range;

    tenzza::join::codec::JoinKeyColumnDevice extra_b[TENZZA_JOIN_MAX_KEYS];
    tenzza::join::codec::JoinKeyColumnDevice extra_p[TENZZA_JOIN_MAX_KEYS];
    uint8_t extra_ops[TENZZA_JOIN_MAX_KEYS];
    uint8_t extra_ndf[TENZZA_JOIN_MAX_KEYS];
    uint32_t num_extra;

    tenzza::join::codec::JoinKeyColumnDevice all_b[TENZZA_JOIN_MAX_KEYS];
    tenzza::join::codec::JoinKeyColumnDevice all_p[TENZZA_JOIN_MAX_KEYS];
    uint8_t all_ops[TENZZA_JOIN_MAX_KEYS];
    uint8_t all_ndf[TENZZA_JOIN_MAX_KEYS];
    uint32_t num_all;
};

struct AsofKeysDev {
    tenzza::join::codec::JoinKeyColumnDevice equi_b[TENZZA_JOIN_MAX_KEYS];
    tenzza::join::codec::JoinKeyColumnDevice equi_p[TENZZA_JOIN_MAX_KEYS];
    uint8_t equi_ndf[TENZZA_JOIN_MAX_KEYS];
    uint32_t num_equi;

    tenzza::join::codec::JoinKeyColumnDevice asof_b;
    tenzza::join::codec::JoinKeyColumnDevice asof_p;
    uint8_t asof_cmp_op;
    uint8_t _pad[3];
};

__host__ __device__ __forceinline__ int8_t SqlAnd3Val(int8_t a, int8_t b) {
    if (a == 0 || b == 0) return int8_t{0};
    return (a == 1 && b == 1) ? int8_t{1} : int8_t{-1};
}

// ---------------------------------------------------------------------------
// Shared Utility Kernels
// ---------------------------------------------------------------------------

__global__ void FillArangeU32Kernel(uint32_t *__restrict__ d_out, uint64_t n) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride) {
        d_out[i] = static_cast<uint32_t>(i);
    }
}

__global__ void FillIotaI32Kernel(int32_t *__restrict__ d_out, uint64_t n) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride) {
        d_out[i] = static_cast<int32_t>(i);
    }
}

__global__ void FillUnmatchedSideKernel(uint64_t n,
                                        bool probe_side,
                                        int32_t *__restrict__ d_p,
                                        int32_t *__restrict__ d_b) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride) {
        if (probe_side) {
            d_p[i] = static_cast<int32_t>(i);
            if (d_b != nullptr) d_b[i] = -1;
        } else {
            d_p[i] = -1;
            d_b[i] = static_cast<int32_t>(i);
        }
    }
}

__global__ void FillValidBitsAllOneKernel(uint64_t *__restrict__ d_valid, uint64_t n) {
    const uint64_t nw = NumBitmaskWords(n);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; w < nw;
         w += stride) {
        const uint64_t rem = n - (w << 6u);
        d_valid[w] = (rem >= 64ULL) ? ~0ULL : ((1ULL << rem) - 1ULL);
    }
}

__global__ void ScatterUnmatchedBuildIdsKernel(const uint32_t *__restrict__ d_unm_ids,
                                               uint64_t count,
                                               uint64_t base_off,
                                               int32_t *__restrict__ d_p_out,
                                               int32_t *__restrict__ d_b_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < count;
         i += stride) {
        d_p_out[base_off + i] = -1;
        d_b_out[base_off + i] = static_cast<int32_t>(d_unm_ids[i]);
    }
}

__global__ void InvertU8FlagsKernel(const uint8_t *__restrict__ d_in,
                                    uint64_t n,
                                    uint8_t *__restrict__ d_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride) {
        d_out[i] = (d_in[i] == 0u) ? 1u : 0u;
    }
}

// ---------------------------------------------------------------------------
// J7 Sort-Merge Range Join Kernels
// ---------------------------------------------------------------------------

__global__ void BuildRangeValidMaskKernel(const RangeKeysDev *__restrict__ rk,
                                          uint64_t build_rows,
                                          uint64_t *__restrict__ d_valid_bits,
                                          uint8_t *__restrict__ d_null_flags_or_null,
                                          uint32_t *__restrict__ d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_null = 0u;

    for (uint64_t blk = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; blk < build_rows;
         blk += block_stride) {
        const uint64_t b = blk + tid;
        uint8_t vf = 0u;
        if (b < build_rows) {
            bool ok = true;
            for (uint32_t k = 0u; k < rk->num_equi; ++k) {
                if (rk->equi_ndf[k] == 0u &&
                    !tenzza::join::codec::KeyRowIsValid(rk->equi_b[k], b)) {
                    ok = false;
                    break;
                }
            }
            if (ok && rk->num_range > 0u &&
                !tenzza::join::codec::KeyRowIsValid(rk->range_b, b)) {
                ok = false;
            }
            vf = ok ? 1u : 0u;
            if (!ok) local_null = 1u;
            if (d_null_flags_or_null != nullptr) {
                d_null_flags_or_null[b] = ok ? 0u : 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, blk, build_rows, d_valid_bits);
    }
    if (local_null != 0u && d_any_null != nullptr) atomicOr(d_any_null, 1u);
}

struct SortedContigKeysOutDev {
    uint64_t *equi[TENZZA_JOIN_MAX_KEYS];
    uint64_t *range;
};

// O(n_vb) one-time materialization of sorted contiguous uint64_t keys so RangeProbeBoundsKernel
// binary-searches contiguous L1/L2 arrays instead of random indirect d_sbr[mid] DRAM gathers.
__global__ void MaterializeSortedRangeKeysKernel(const RangeKeysDev *__restrict__ rk,
                                                 const uint32_t *__restrict__ d_sbr,
                                                 uint32_t n_vb,
                                                 SortedContigKeysOutDev out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n_vb;
         i += stride) {
        const uint64_t brow = static_cast<uint64_t>(d_sbr[i]);
        if (out.range != nullptr) {
            out.range[i] = tenzza::join::codec::EncodeSortableU64(rk->range_b, brow);
        }
        for (uint32_t k = 0u; k < rk->num_equi; ++k) {
            if (out.equi[k] != nullptr) {
                out.equi[k][i] = tenzza::join::codec::EncodeSortableU64(rk->equi_b[k], brow);
            }
        }
    }
}

__global__ void MaterializeSortedAsofKeysKernel(const AsofKeysDev *__restrict__ ak,
                                                const uint32_t *__restrict__ d_sbr,
                                                uint32_t n_vb,
                                                uint64_t *d_sorted_asof,
                                                uint64_t *d_sorted_equi0) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n_vb;
         i += stride) {
        const uint64_t brow = static_cast<uint64_t>(d_sbr[i]);
        if (d_sorted_asof != nullptr) {
            d_sorted_asof[i] = tenzza::join::codec::EncodeSortableU64(ak->asof_b, brow);
        }
        if (d_sorted_equi0 != nullptr) {
            d_sorted_equi0[i] = tenzza::join::codec::EncodeSortableU64(ak->equi_b[0], brow);
        }
    }
}

__global__ void RangeProbeBoundsKernel(const RangeKeysDev *__restrict__ rk,
                                       SortedContigKeysDev ckeys,
                                       const uint32_t *__restrict__ d_sbr,
                                       uint32_t n_vb,
                                       uint64_t probe_rows,
                                       uint32_t *__restrict__ d_probe_lo,
                                       uint32_t *__restrict__ d_probe_hi,
                                       uint8_t *__restrict__ d_probe_null_key_or_null,
                                       const volatile uint32_t *d_abort_flag) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t cancel_iter = 0u;
    for (uint64_t p = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         p < probe_rows; p += stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u &&
            tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
            return;
        }
        bool has_null = false;
        for (uint32_t k = 0u; k < rk->num_equi; ++k) {
            if (rk->equi_ndf[k] == 0u &&
                !tenzza::join::codec::KeyRowIsValid(rk->equi_p[k], p)) {
                has_null = true;
                break;
            }
        }
        if (!has_null) {
            for (uint32_t r = 0u; r < rk->num_range; ++r) {
                if (!tenzza::join::codec::KeyRowIsValid(rk->range_p[r], p)) {
                    has_null = true;
                    break;
                }
            }
        }
        if (d_probe_null_key_or_null != nullptr) {
            d_probe_null_key_or_null[p] = has_null ? 1u : 0u;
        }
        if (has_null || n_vb == 0u) {
            d_probe_lo[p] = 0u;
            d_probe_hi[p] = 0u;
            continue;
        }

        uint32_t lo = 0u;
        uint32_t hi = n_vb;
        if (rk->num_equi > 0u) {
            lo = EquiPartitionBoundContig(rk->equi_b, rk->equi_p, ckeys.equi, rk->num_equi, d_sbr,
                                          n_vb, p, false);
            hi = EquiPartitionBoundContig(rk->equi_b, rk->equi_p, ckeys.equi, rk->num_equi, d_sbr,
                                          n_vb, p, true);
        }
        for (uint32_t r = 0u; r < rk->num_range && lo < hi; ++r) {
            const uint8_t op = rk->range_ops[r];
            if (op == TENZZA_JOIN_CMP_LT) {
                const uint32_t nl = RangeKeyBoundContig(rk->range_b, rk->range_p[r], ckeys.range,
                                                        d_sbr, lo, hi, p, true);
                if (nl > lo) lo = nl;
            } else if (op == TENZZA_JOIN_CMP_LE) {
                const uint32_t nl = RangeKeyBoundContig(rk->range_b, rk->range_p[r], ckeys.range,
                                                        d_sbr, lo, hi, p, false);
                if (nl > lo) lo = nl;
            } else if (op == TENZZA_JOIN_CMP_GT) {
                const uint32_t nh = RangeKeyBoundContig(rk->range_b, rk->range_p[r], ckeys.range,
                                                        d_sbr, lo, hi, p, false);
                if (nh < hi) hi = nh;
            } else if (op == TENZZA_JOIN_CMP_GE) {
                const uint32_t nh = RangeKeyBoundContig(rk->range_b, rk->range_p[r], ckeys.range,
                                                        d_sbr, lo, hi, p, true);
                if (nh < hi) hi = nh;
            }
        }
        if (lo > hi) lo = hi;
        d_probe_lo[p] = lo;
        d_probe_hi[p] = hi;
    }
}

__global__ void RangePrepareCountsKernel(const uint32_t *__restrict__ d_probe_lo,
                                         const uint32_t *__restrict__ d_probe_hi,
                                         uint64_t probe_rows,
                                         bool emit_unmatched_probe,
                                         bool is_single,
                                         uint32_t *__restrict__ d_match_counts,
                                         uint64_t *__restrict__ d_match_counts_u64,
                                         uint32_t *__restrict__ d_probe_start_slots,
                                         int32_t *__restrict__ d_slot_diff_or_null,
                                         uint32_t *__restrict__ d_multi_flag) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_multi = 0u;
    for (uint64_t p = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         p < probe_rows; p += stride) {
        const uint32_t lo = d_probe_lo[p];
        const uint32_t hi = d_probe_hi[p];
        const uint32_t raw_cnt = (hi > lo) ? (hi - lo) : 0u;
        if (is_single && raw_cnt > 1u) local_multi = 1u;
        if (d_slot_diff_or_null != nullptr && raw_cnt > 0u) {
            atomicAdd(&d_slot_diff_or_null[lo], 1);
            atomicAdd(&d_slot_diff_or_null[hi], -1);
        }
        const uint32_t emit_cnt =
            (raw_cnt > 0u) ? raw_cnt : (emit_unmatched_probe ? 1u : 0u);
        if (d_match_counts != nullptr) d_match_counts[p] = emit_cnt;
        d_match_counts_u64[p] = static_cast<uint64_t>(emit_cnt);
        if (d_probe_start_slots != nullptr) {
            d_probe_start_slots[p] =
                (raw_cnt > 0u) ? lo : tenzza::join::skew_expand::kNullSlotSentinel;
        }
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        d_match_counts_u64[probe_rows] = 0ULL;
    }
    if (local_multi != 0u && d_multi_flag != nullptr) atomicOr(d_multi_flag, 1u);
}

__global__ void MarkMatchedBuildFromSlotCovKernel(const int32_t *__restrict__ d_slot_cov,
                                                  const uint32_t *__restrict__ d_sbr,
                                                  uint32_t n_vb,
                                                  uint8_t *__restrict__ d_build_matched) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t s = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; s < n_vb;
         s += stride) {
        if (d_slot_cov[s] > 0) {
            d_build_matched[d_sbr[s]] = 1u;
        }
    }
}

__global__ void BuildSemiAntiKeepFromRangeKernel(const uint32_t *__restrict__ d_probe_lo,
                                                 const uint32_t *__restrict__ d_probe_hi,
                                                 uint64_t probe_rows,
                                                 bool is_semi,
                                                 uint8_t *__restrict__ d_keep) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t p = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         p < probe_rows; p += stride) {
        const bool matched = (d_probe_hi[p] > d_probe_lo[p]);
        d_keep[p] = (matched == is_semi) ? 1u : 0u;
    }
}

__global__ void ScatterSemiAntiFromRangeKernel(const uint32_t *__restrict__ d_sel_p,
                                               uint64_t count,
                                               const uint32_t *__restrict__ d_probe_lo,
                                               const uint32_t *__restrict__ d_sbr,
                                               bool is_semi,
                                               int32_t *__restrict__ d_p_out,
                                               int32_t *__restrict__ d_b_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < count;
         i += stride) {
        const uint32_t p = d_sel_p[i];
        d_p_out[i] = static_cast<int32_t>(p);
        if (d_b_out != nullptr) {
            d_b_out[i] = is_semi ? static_cast<int32_t>(d_sbr[d_probe_lo[p]]) : -1;
        }
    }
}

__global__ void RangeMarkPureKernel(const RangeKeysDev *__restrict__ rk,
                                    const uint32_t *__restrict__ d_probe_lo,
                                    const uint32_t *__restrict__ d_probe_hi,
                                    const uint8_t *__restrict__ d_probe_null_key,
                                    const uint32_t *__restrict__ d_null_build_rows,
                                    uint64_t n_null_b,
                                    uint64_t build_rows,
                                    uint64_t probe_rows,
                                    uint8_t *__restrict__ d_mvals,
                                    uint64_t *__restrict__ d_mvalid,
                                    const volatile uint32_t *d_abort_flag) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint32_t s_cancel;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t cancel_iter = 0u;

    for (uint64_t blk = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; blk < probe_rows;
         blk += block_stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 255u) == 0u) {
            if (tid == 0u) {
                s_cancel = tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag) ? 1u : 0u;
            }
            __syncthreads();
            if (s_cancel != 0u) return;
        }
        const uint64_t p = blk + tid;
        uint8_t vf = 0u;
        if (p < probe_rows) {
            const bool matched = (d_probe_hi[p] > d_probe_lo[p]);
            bool saw_unk = false;
            if (!matched && build_rows > 0ULL) {
                if (d_probe_null_key[p] != 0u) {
                    if (rk->num_all <= 1u) {
                        saw_unk = true;
                    } else {
                        for (uint64_t b = 0ULL; b < build_rows; ++b) {
                            int8_t acc = 1;
                            for (uint32_t k = 0u; k < rk->num_all; ++k) {
                                acc = SqlAnd3Val(
                                    acc, tenzza::join::codec::CompareKeyPair3Val(
                                             rk->all_b[k], b, rk->all_p[k], p,
                                             rk->all_ops[k], rk->all_ndf[k] != 0u));
                                if (acc == 0) break;
                            }
                            if (acc < 0) {
                                saw_unk = true;
                                break;
                            }
                        }
                    }
                } else if (n_null_b > 0ULL) {
                    if (rk->num_all <= 1u) {
                        saw_unk = true;
                    } else {
                        for (uint64_t ni = 0ULL; ni < n_null_b; ++ni) {
                            const uint64_t b = static_cast<uint64_t>(d_null_build_rows[ni]);
                            int8_t acc = 1;
                            for (uint32_t k = 0u; k < rk->num_all; ++k) {
                                acc = SqlAnd3Val(
                                    acc, tenzza::join::codec::CompareKeyPair3Val(
                                             rk->all_b[k], b, rk->all_p[k], p,
                                             rk->all_ops[k], rk->all_ndf[k] != 0u));
                                if (acc == 0) break;
                            }
                            if (acc < 0) {
                                saw_unk = true;
                                break;
                            }
                        }
                    }
                }
            }
            d_mvals[p] = matched ? 1u : 0u;
            vf = (matched || !saw_unk) ? 1u : 0u;
        }
        PackBlockValidBits(s_valid, vf, blk, probe_rows, d_mvalid);
    }
}

// ---------------------------------------------------------------------------
// J7 Post-Filter Kernels (Extra Non-Primary Keys + MicroTile Residual)
// ---------------------------------------------------------------------------

__global__ void EvalExtraKeysChunkKernel(const RangeKeysDev *__restrict__ rk,
                                         const int32_t *__restrict__ d_cand_p,
                                         const int32_t *__restrict__ d_cand_b,
                                         uint64_t chunk_len,
                                         int8_t *__restrict__ d_state) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t k = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         k < chunk_len; k += stride) {
        const uint64_t p = static_cast<uint64_t>(d_cand_p[k]);
        const uint64_t b = static_cast<uint64_t>(d_cand_b[k]);
        int8_t acc = 1;
        for (uint32_t e = 0u; e < rk->num_extra; ++e) {
            acc = SqlAnd3Val(
                acc, tenzza::join::codec::CompareKeyPair3Val(
                         rk->extra_b[e], b, rk->extra_p[e], p, rk->extra_ops[e],
                         rk->extra_ndf[e] != 0u));
            if (acc == 0) break;
        }
        d_state[k] = acc;
    }
}

__global__ void CombineResidualAndMarkChunkKernel(const int8_t *__restrict__ d_extra_state_or_null,
                                                  const uint8_t *__restrict__ d_res_val_or_null,
                                                  const uint64_t *__restrict__ d_res_valid_or_null,
                                                  const int32_t *__restrict__ d_cand_p,
                                                  const int32_t *__restrict__ d_cand_b,
                                                  uint64_t chunk_len,
                                                  bool update_tracking,
                                                  uint8_t *__restrict__ d_pass_u8,
                                                  uint32_t *__restrict__ d_probe_pass_cnt_or_null,
                                                  int32_t *__restrict__ d_probe_first_b_or_null,
                                                  uint8_t *__restrict__ d_probe_saw_unk_or_null,
                                                  uint8_t *__restrict__ d_build_matched_or_null,
                                                  uint32_t *__restrict__ d_multi_flag_or_null,
                                                  bool is_single) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_multi = 0u;
    for (uint64_t k = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         k < chunk_len; k += stride) {
        int8_t st = (d_extra_state_or_null != nullptr) ? d_extra_state_or_null[k] : int8_t{1};
        if (d_res_val_or_null != nullptr && st != 0) {
            const bool v = tenzza::join::codec::RowIsValid(d_res_valid_or_null, k);
            const int8_t r3 = !v ? int8_t{-1} : ((d_res_val_or_null[k] != 0u) ? int8_t{1} : int8_t{0});
            st = SqlAnd3Val(st, r3);
        }
        const uint8_t pass = (st == 1) ? 1u : 0u;
        d_pass_u8[k] = pass;
        if (update_tracking) {
            const uint32_t p = static_cast<uint32_t>(d_cand_p[k]);
            const int32_t b = d_cand_b[k];
            if (pass != 0u) {
                if (d_probe_pass_cnt_or_null != nullptr) {
                    const uint32_t prev = atomicAdd(&d_probe_pass_cnt_or_null[p], 1u);
                    if (is_single && prev >= 1u) local_multi = 1u;
                    if (prev == 0u && d_probe_first_b_or_null != nullptr) {
                        d_probe_first_b_or_null[p] = b;
                    }
                }
                if (d_build_matched_or_null != nullptr && b >= 0) {
                    d_build_matched_or_null[b] = 1u;
                }
            } else if (st < 0 && d_probe_saw_unk_or_null != nullptr) {
                d_probe_saw_unk_or_null[p] = 1u;
            }
        }
    }
    if (local_multi != 0u && d_multi_flag_or_null != nullptr) atomicOr(d_multi_flag_or_null, 1u);
}

__global__ void GatherPairsBySelKernel(const int32_t *__restrict__ d_src_p,
                                       const int32_t *__restrict__ d_src_b,
                                       const uint32_t *__restrict__ d_sel,
                                       uint64_t count,
                                       uint64_t dst_off,
                                       int32_t *__restrict__ d_dst_p,
                                       int32_t *__restrict__ d_dst_b) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < count;
         i += stride) {
        const uint32_t idx = d_sel[i];
        d_dst_p[dst_off + i] = d_src_p[idx];
        d_dst_b[dst_off + i] = d_src_b[idx];
    }
}

__global__ void BuildProbeMatchFlagsKernel(const uint32_t *__restrict__ d_probe_pass_cnt,
                                           uint64_t probe_rows,
                                           bool want_matched,
                                           uint8_t *__restrict__ d_keep) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t p = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         p < probe_rows; p += stride) {
        const bool m = (d_probe_pass_cnt[p] > 0u);
        d_keep[p] = (m == want_matched) ? 1u : 0u;
    }
}

__global__ void ScatterProbeOnlyOrFirstBKernel(const uint32_t *__restrict__ d_sel_p,
                                               uint64_t count,
                                               uint64_t dst_off,
                                               const int32_t *__restrict__ d_first_b_or_null,
                                               int32_t *__restrict__ d_p_out,
                                               int32_t *__restrict__ d_b_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < count;
         i += stride) {
        const uint32_t p = d_sel_p[i];
        d_p_out[dst_off + i] = static_cast<int32_t>(p);
        if (d_b_out != nullptr) {
            d_b_out[dst_off + i] = (d_first_b_or_null != nullptr) ? d_first_b_or_null[p] : -1;
        }
    }
}

__global__ void FinalizeMarkPostFilterKernel(const RangeKeysDev *__restrict__ rk,
                                             const uint32_t *__restrict__ d_probe_pass_cnt,
                                             const uint8_t *__restrict__ d_probe_saw_unk,
                                             const uint8_t *__restrict__ d_probe_null_key,
                                             const uint32_t *__restrict__ d_null_build_rows,
                                             uint64_t n_null_b,
                                             uint64_t build_rows,
                                             uint64_t probe_rows,
                                             uint8_t *__restrict__ d_mvals,
                                             uint64_t *__restrict__ d_mvalid,
                                             const volatile uint32_t *d_abort_flag) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint32_t s_cancel;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t cancel_iter = 0u;

    for (uint64_t blk = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; blk < probe_rows;
         blk += block_stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 255u) == 0u) {
            if (tid == 0u) {
                s_cancel = tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag) ? 1u : 0u;
            }
            __syncthreads();
            if (s_cancel != 0u) return;
        }
        const uint64_t p = blk + tid;
        uint8_t vf = 0u;
        if (p < probe_rows) {
            const bool matched = (d_probe_pass_cnt[p] > 0u);
            bool saw_unk = false;
            if (!matched && build_rows > 0ULL) {
                if (d_probe_saw_unk[p] != 0u) {
                    saw_unk = true;
                } else if (d_probe_null_key[p] != 0u) {
                    if (rk->num_all <= 1u) {
                        saw_unk = true;
                    } else {
                        for (uint64_t b = 0ULL; b < build_rows; ++b) {
                            int8_t acc = 1;
                            for (uint32_t k = 0u; k < rk->num_all; ++k) {
                                acc = SqlAnd3Val(
                                    acc, tenzza::join::codec::CompareKeyPair3Val(
                                             rk->all_b[k], b, rk->all_p[k], p,
                                             rk->all_ops[k], rk->all_ndf[k] != 0u));
                                if (acc == 0) break;
                            }
                            if (acc < 0) {
                                saw_unk = true;
                                break;
                            }
                        }
                    }
                } else if (n_null_b > 0ULL) {
                    if (rk->num_all <= 1u) {
                        saw_unk = true;
                    } else {
                        for (uint64_t ni = 0ULL; ni < n_null_b; ++ni) {
                            const uint64_t b = static_cast<uint64_t>(d_null_build_rows[ni]);
                            int8_t acc = 1;
                            for (uint32_t k = 0u; k < rk->num_all; ++k) {
                                acc = SqlAnd3Val(
                                    acc, tenzza::join::codec::CompareKeyPair3Val(
                                             rk->all_b[k], b, rk->all_p[k], p,
                                             rk->all_ops[k], rk->all_ndf[k] != 0u));
                                if (acc == 0) break;
                            }
                            if (acc < 0) {
                                saw_unk = true;
                                break;
                            }
                        }
                    }
                }
            }
            d_mvals[p] = matched ? 1u : 0u;
            vf = (matched || !saw_unk) ? 1u : 0u;
        }
        PackBlockValidBits(s_valid, vf, blk, probe_rows, d_mvalid);
    }
}

// ---------------------------------------------------------------------------
// J8 ASOF Join Kernels
// ---------------------------------------------------------------------------

__global__ void BuildAsofValidMaskKernel(const AsofKeysDev *__restrict__ ak,
                                         uint64_t build_rows,
                                         uint64_t *__restrict__ d_valid_bits) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t blk = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; blk < build_rows;
         blk += block_stride) {
        const uint64_t b = blk + tid;
        uint8_t vf = 0u;
        if (b < build_rows) {
            bool ok = tenzza::join::codec::KeyRowIsValid(ak->asof_b, b);
            for (uint32_t k = 0u; ok && k < ak->num_equi; ++k) {
                if (ak->equi_ndf[k] == 0u &&
                    !tenzza::join::codec::KeyRowIsValid(ak->equi_b[k], b)) {
                    ok = false;
                }
            }
            vf = ok ? 1u : 0u;
        }
        PackBlockValidBits(s_valid, vf, blk, build_rows, d_valid_bits);
    }
}

__global__ void AsofProbeKernel(const AsofKeysDev *__restrict__ ak,
                                SortedContigKeysDev ckeys,
                                const uint32_t *__restrict__ d_sbr,
                                uint32_t n_vb,
                                uint64_t probe_rows,
                                int32_t join_kind,
                                int32_t *__restrict__ d_probe_match_b,
                                uint8_t *__restrict__ d_probe_keep_or_null,
                                uint8_t *__restrict__ d_build_matched_or_null,
                                const volatile uint32_t *d_abort_flag) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t cancel_iter = 0u;
    for (uint64_t p = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         p < probe_rows; p += stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u &&
            tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
            return;
        }
        int32_t matched_b = -1;
        bool valid_probe = (n_vb > 0u) && tenzza::join::codec::KeyRowIsValid(ak->asof_p, p);
        for (uint32_t k = 0u; valid_probe && k < ak->num_equi; ++k) {
            if (ak->equi_ndf[k] == 0u &&
                !tenzza::join::codec::KeyRowIsValid(ak->equi_p[k], p)) {
                valid_probe = false;
            }
        }

        if (valid_probe) {
            uint32_t part_lo = 0u;
            uint32_t part_hi = n_vb;
            if (ak->num_equi > 0u) {
                part_lo = EquiPartitionBoundContig(ak->equi_b, ak->equi_p, ckeys.equi,
                                                   ak->num_equi, d_sbr, n_vb, p, false);
                part_hi = EquiPartitionBoundContig(ak->equi_b, ak->equi_p, ckeys.equi,
                                                   ak->num_equi, d_sbr, n_vb, p, true);
            }
            if (part_lo < part_hi) {
                if (ak->asof_cmp_op == TENZZA_JOIN_CMP_GE) {
                    const uint32_t u = RangeKeyBoundContig(ak->asof_b, ak->asof_p, ckeys.range,
                                                           d_sbr, part_lo, part_hi, p, true);
                    if (u > part_lo) matched_b = static_cast<int32_t>(d_sbr[u - 1u]);
                } else if (ak->asof_cmp_op == TENZZA_JOIN_CMP_GT) {
                    const uint32_t l = RangeKeyBoundContig(ak->asof_b, ak->asof_p, ckeys.range,
                                                           d_sbr, part_lo, part_hi, p, false);
                    if (l > part_lo) matched_b = static_cast<int32_t>(d_sbr[l - 1u]);
                } else if (ak->asof_cmp_op == TENZZA_JOIN_CMP_LE) {
                    const uint32_t l = RangeKeyBoundContig(ak->asof_b, ak->asof_p, ckeys.range,
                                                           d_sbr, part_lo, part_hi, p, false);
                    if (l < part_hi) matched_b = static_cast<int32_t>(d_sbr[l]);
                } else if (ak->asof_cmp_op == TENZZA_JOIN_CMP_LT) {
                    const uint32_t u = RangeKeyBoundContig(ak->asof_b, ak->asof_p, ckeys.range,
                                                           d_sbr, part_lo, part_hi, p, true);
                    if (u < part_hi) matched_b = static_cast<int32_t>(d_sbr[u]);
                }
            }
        }

        d_probe_match_b[p] = matched_b;
        if (d_build_matched_or_null != nullptr && matched_b >= 0) {
            d_build_matched_or_null[matched_b] = 1u;
        }
        if (d_probe_keep_or_null != nullptr) {
            if (join_kind == TENZZA_JOIN_ANTI) {
                d_probe_keep_or_null[p] = (matched_b < 0) ? 1u : 0u;
            } else {
                d_probe_keep_or_null[p] = (matched_b >= 0) ? 1u : 0u;
            }
        }
    }
}

__global__ void ScatterAsofLeftAllKernel(const int32_t *__restrict__ d_probe_match_b,
                                         uint64_t probe_rows,
                                         int32_t *__restrict__ d_p_out,
                                         int32_t *__restrict__ d_b_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t p = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         p < probe_rows; p += stride) {
        d_p_out[p] = static_cast<int32_t>(p);
        d_b_out[p] = d_probe_match_b[p];
    }
}

__global__ void ScatterAsofMarkKernel(const int32_t *__restrict__ d_probe_match_b,
                                      uint64_t probe_rows,
                                      uint8_t *__restrict__ d_mvals,
                                      uint64_t *__restrict__ d_mvalid) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t blk = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; blk < probe_rows;
         blk += block_stride) {
        const uint64_t p = blk + tid;
        uint8_t vf = 0u;
        if (p < probe_rows) {
            d_mvals[p] = (d_probe_match_b[p] >= 0) ? 1u : 0u;
            vf = 1u;
        }
        PackBlockValidBits(s_valid, vf, blk, probe_rows, d_mvalid);
    }
}

// ---------------------------------------------------------------------------
// Host Helpers: Empty Side, Prefix Sums, Residual Evaluation
// ---------------------------------------------------------------------------

int32_t RunExclusivePrefixU64(const uint64_t *d_in,
                              uint64_t *d_out,
                              uint64_t count,
                              int32_t device_id) {
    TenzzaColumnView src{};
    src.d_data = const_cast<uint64_t *>(d_in);
    src.row_count = count;
    src.dtype = TENZZA_DTYPE_U64;
    src.storage_kind = TENZZA_STORAGE_FLAT;

    TenzzaColumnView dst{};
    dst.d_data = d_out;
    dst.row_count = count;
    dst.dtype = TENZZA_DTYPE_U64;
    dst.storage_kind = TENZZA_STORAGE_FLAT;

    const int32_t rc = tenzza_prim_prefix_sum(&src, nullptr, /*exclusive=*/1u, &dst, device_id);
    if (rc == TENZZA_PRIM_ERR_CANCELLED) return TENZZA_ERR_CANCELLED;
    if (rc == TENZZA_PRIM_ERR_DEVICE_ALLOC) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    return (rc == TENZZA_PRIM_OK) ? TENZZA_JOIN_OK : TENZZA_JOIN_ERR_KERNEL_LAUNCH;
}

int32_t HandleEmptySideJoin(uint64_t build_rows,
                            uint64_t probe_rows,
                            int32_t join_kind,
                            uint64_t effective_cap,
                            int32_t variant,
                            TenzzaJoinResultDesc *res,
                            int32_t device_id) {
    res->executed_variant = variant;
    res->max_chain_len_observed = 0u;
    res->bloom_pruned_rows = 0ULL;

    auto run_fill = [&](uint64_t n, bool probe_side) -> int32_t {
        res->out_match_count = n;
        if (n == 0ULL) return TENZZA_JOIN_OK;
        if (n > effective_cap) return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
        if (!res->d_probe_row_ids_out ||
            ((!probe_side || join_kind != TENZZA_JOIN_ANTI) && !res->d_build_row_ids_out)) {
            return TENZZA_JOIN_ERR_INVALID_ARG;
        }
        FillUnmatchedSideKernel<<<GridBlocksFor(n), kBlockThreads, 0, nullptr>>>(
            n, probe_side, res->d_probe_row_ids_out, res->d_build_row_ids_out);
        if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        return SyncDefaultCooperative();
    };

    if (probe_rows == 0ULL) {
        if (join_kind == TENZZA_JOIN_RIGHT || join_kind == TENZZA_JOIN_FULL) {
            return run_fill(build_rows, false);
        }
        res->out_match_count = 0ULL;
        return TENZZA_JOIN_OK;
    }

    if (join_kind == TENZZA_JOIN_MARK) {
        if (!res->d_mark_values_out) return TENZZA_JOIN_ERR_INVALID_ARG;
        if (tenzza_device_memset(res->d_mark_values_out, 0, probe_rows, device_id) !=
            TENZZA_PRIM_OK) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        if (res->d_mark_valid_bits_out != nullptr) {
            FillValidBitsAllOneKernel<<<GridBlocksFor(NumBitmaskWords(probe_rows)), kBlockThreads,
                                        0, nullptr>>>(res->d_mark_valid_bits_out, probe_rows);
            if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            const int32_t wrc = SyncDefaultCooperative();
            if (wrc != TENZZA_JOIN_OK) return wrc;
        }
        res->out_match_count = probe_rows;
        return TENZZA_JOIN_OK;
    }

    if (join_kind == TENZZA_JOIN_INNER || join_kind == TENZZA_JOIN_RIGHT ||
        join_kind == TENZZA_JOIN_SEMI) {
        res->out_match_count = 0ULL;
        return TENZZA_JOIN_OK;
    }
    return run_fill(probe_rows, true);
}

int32_t EvalResidualOnChunk(const TenzzaExprProgramDesc &compact_prog,
                            const uint8_t *orig_col_map,
                            const TenzzaTableDesc *build_table,
                            const TenzzaTableDesc *probe_table,
                            const int32_t *d_cand_p,
                            const int32_t *d_cand_b,
                            uint64_t chunk_len,
                            uint8_t *d_res_val_out,
                            uint64_t *d_res_valid_out,
                            int32_t device_id) {
    const uint32_t nb = build_table->num_cols;
    const uint32_t n_in = compact_prog.num_inputs;
    std::vector<OwnedColView> gathered_inputs;
    gathered_inputs.reserve(n_in);
    std::vector<TenzzaColumnView> input_views(n_in);

    for (uint32_t i = 0u; i < n_in; ++i) {
        const uint32_t src_idx = orig_col_map[i];
        const bool is_build = (src_idx < nb);
        const TenzzaColumnView &src_col =
            is_build ? build_table->cols[src_idx] : probe_table->cols[src_idx - nb];
        const int32_t *d_ids = is_build ? d_cand_b : d_cand_p;
        gathered_inputs.emplace_back(device_id);
        const int32_t grc = GatherColumnAlloc(src_col, d_ids, chunk_len, /*allow_null_sentinel=*/0u,
                                              gathered_inputs.back(), device_id);
        if (grc != TENZZA_JOIN_OK) return grc;
        input_views[i] = gathered_inputs.back().view;
    }

    TenzzaColumnView dst_bool{};
    dst_bool.d_data = d_res_val_out;
    dst_bool.d_valid_bits = d_res_valid_out;
    dst_bool.row_count = chunk_len;
    dst_bool.dtype = TENZZA_DTYPE_BOOL;
    dst_bool.storage_kind = TENZZA_STORAGE_FLAT;

    const int32_t erc = tenzza_expr_eval_microtile(
        &compact_prog, (n_in > 0u) ? input_views.data() : nullptr, n_in, nullptr, 0u, &dst_bool,
        device_id);
    if (erc == TENZZA_EXPR_OK) return TENZZA_JOIN_OK;
    if (erc == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE) return TENZZA_JOIN_ERR_EXPR_OVERFLOW;
    if (erc == TENZZA_EXPR_ERR_NON_BINARY_COLLATION) return TENZZA_JOIN_ERR_NON_BINARY_COLLATION;
    if (erc == TENZZA_EXPR_ERR_DEVICE_ALLOC) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    if (erc == TENZZA_EXPR_ERR_UNSUPPORTED || erc == TENZZA_EXPR_ERR_PROGRAM_TOO_LARGE) {
        return TENZZA_JOIN_ERR_UNSUPPORTED;
    }
    return TENZZA_JOIN_ERR_INVALID_ARG;
}

int32_t CompactUnmatchedBuildRows(const uint8_t *d_build_matched,
                                  uint64_t build_rows,
                                  ScopedDevBuf &d_unm_ids_out,
                                  uint64_t &total_unm_out,
                                  int32_t device_id) {
    total_unm_out = 0ULL;
    if (build_rows == 0ULL) return TENZZA_JOIN_OK;
    ScopedDevBuf d_unm_flags(device_id);
    uint64_t id_bytes = 0ULL;
    if (MulOverflowU64(build_rows, sizeof(uint32_t), &id_bytes)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    if (!d_unm_flags.Alloc(build_rows) || !d_unm_ids_out.Alloc(id_bytes)) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }
    InvertU8FlagsKernel<<<GridBlocksFor(build_rows), kBlockThreads, 0, nullptr>>>(
        d_build_matched, build_rows, d_unm_flags.As<uint8_t>());
    if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    const int32_t wrc = SyncDefaultCooperative();
    if (wrc != TENZZA_JOIN_OK) return wrc;

    const int32_t src = tenzza_prim_select_nonzero(
        d_unm_flags.As<uint8_t>(), nullptr, build_rows, d_unm_ids_out.As<uint32_t>(),
        &total_unm_out, device_id);
    if (src == TENZZA_PRIM_ERR_CANCELLED) return TENZZA_ERR_CANCELLED;
    if (src == TENZZA_PRIM_ERR_DEVICE_ALLOC) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    return (src == TENZZA_PRIM_OK) ? TENZZA_JOIN_OK : TENZZA_JOIN_ERR_KERNEL_LAUNCH;
}

int32_t ExecuteRangePostFilter(const RangeKeysDev &rk_h,
                               const RangeKeysDev *d_rk,
                               const TenzzaExprProgramDesc *compact_prog_or_null,
                               const uint8_t *orig_col_map,
                               const TenzzaTableDesc *build_table,
                               const TenzzaTableDesc *probe_table,
                               const uint32_t *d_sbr,
                               const uint32_t *d_probe_lo,
                               const uint32_t *d_probe_hi,
                               const uint8_t *d_probe_null_key,
                               const uint8_t *d_null_b_flags_or_null,
                               bool any_build_null,
                               int32_t join_kind,
                               uint64_t effective_cap,
                               TenzzaJoinResultDesc *res,
                               int32_t device_id) {
    const uint64_t build_rows = build_table->row_count;
    const uint64_t probe_rows = probe_table->row_count;
    const bool is_mark = (join_kind == TENZZA_JOIN_MARK);
    const bool is_semi = (join_kind == TENZZA_JOIN_SEMI);
    const bool is_anti = (join_kind == TENZZA_JOIN_ANTI);
    const bool is_single = (join_kind == TENZZA_JOIN_SINGLE);
    const bool emit_unm_probe =
        (join_kind == TENZZA_JOIN_LEFT || join_kind == TENZZA_JOIN_FULL || is_single);
    const bool need_build_matched =
        (join_kind == TENZZA_JOIN_RIGHT || join_kind == TENZZA_JOIN_FULL);

    // Build candidate counts & exclusive prefix offsets across probe rows.
    ScopedDevBuf d_cand_cnt_u32(device_id);
    ScopedDevBuf d_cand_cnt_u64(device_id);
    ScopedDevBuf d_cand_off_u64(device_id);
    ScopedDevBuf d_cand_start(device_id);
    if (!d_cand_cnt_u32.Alloc(probe_rows * sizeof(uint32_t)) ||
        !d_cand_cnt_u64.Alloc((probe_rows + 1ULL) * sizeof(uint64_t)) ||
        !d_cand_off_u64.Alloc((probe_rows + 1ULL) * sizeof(uint64_t)) ||
        !d_cand_start.Alloc(probe_rows * sizeof(uint32_t))) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }
    RangePrepareCountsKernel<<<GridBlocksFor(probe_rows), kBlockThreads, 0, nullptr>>>(
        d_probe_lo, d_probe_hi, probe_rows, /*emit_unmatched_probe=*/false, /*is_single=*/false,
        d_cand_cnt_u32.As<uint32_t>(), d_cand_cnt_u64.As<uint64_t>(), d_cand_start.As<uint32_t>(),
        nullptr, nullptr);
    if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    int32_t wrc = SyncDefaultCooperative();
    if (wrc != TENZZA_JOIN_OK) return wrc;

    int32_t prc = RunExclusivePrefixU64(d_cand_cnt_u64.As<uint64_t>(), d_cand_off_u64.As<uint64_t>(),
                                        probe_rows + 1ULL, device_id);
    if (prc != TENZZA_JOIN_OK) return prc;

    uint64_t total_cands = 0ULL;
    if (tenzza_memcpy_d2h(&total_cands, d_cand_off_u64.As<uint64_t>() + probe_rows,
                          sizeof(uint64_t), device_id) != TENZZA_PRIM_OK) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }

    ScopedDevBuf d_probe_pass_cnt(device_id);
    ScopedDevBuf d_probe_first_b(device_id);
    ScopedDevBuf d_probe_saw_unk(device_id);
    ScopedDevBuf d_build_matched(device_id);
    ScopedDevBuf d_multi_flag(device_id);
    if (!d_probe_pass_cnt.Alloc(probe_rows * sizeof(uint32_t)) ||
        (is_semi && !d_probe_first_b.Alloc(probe_rows * sizeof(int32_t))) ||
        (is_mark && !d_probe_saw_unk.Alloc(probe_rows)) ||
        (need_build_matched && !d_build_matched.Alloc(build_rows)) ||
        !d_multi_flag.Alloc(sizeof(uint32_t))) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }
    if (tenzza_device_memset(d_probe_pass_cnt.ptr, 0, probe_rows * sizeof(uint32_t), device_id) !=
            TENZZA_PRIM_OK ||
        (is_semi &&
         tenzza_device_memset(d_probe_first_b.ptr, 0xFF, probe_rows * sizeof(int32_t), device_id) !=
             TENZZA_PRIM_OK) ||
        (is_mark && tenzza_device_memset(d_probe_saw_unk.ptr, 0, probe_rows, device_id) !=
                        TENZZA_PRIM_OK) ||
        (need_build_matched &&
         tenzza_device_memset(d_build_matched.ptr, 0, build_rows, device_id) != TENZZA_PRIM_OK) ||
        tenzza_device_memset(d_multi_flag.ptr, 0, sizeof(uint32_t), device_id) != TENZZA_PRIM_OK) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }

    const uint64_t max_chunk = (total_cands > kMaxCandChunkPairs) ? kMaxCandChunkPairs : total_cands;
    const bool single_chunk = (total_cands <= kMaxCandChunkPairs);
    ScopedDevBuf d_cand_p(device_id);
    ScopedDevBuf d_cand_b(device_id);
    ScopedDevBuf d_extra_st(device_id);
    ScopedDevBuf d_res_val(device_id);
    ScopedDevBuf d_res_valid(device_id);
    ScopedDevBuf d_pass_u8(device_id);
    ScopedDevBuf d_sel_k(device_id);
    if (max_chunk > 0ULL) {
        if (!d_cand_p.Alloc(max_chunk * sizeof(int32_t)) ||
            !d_cand_b.Alloc(max_chunk * sizeof(int32_t)) ||
            (rk_h.num_extra > 0u && !d_extra_st.Alloc(max_chunk)) ||
            (compact_prog_or_null != nullptr &&
             (!d_res_val.Alloc(max_chunk) ||
              !d_res_valid.Alloc(NumBitmaskWords(max_chunk) * sizeof(uint64_t)))) ||
            !d_pass_u8.Alloc(max_chunk) || !d_sel_k.Alloc(max_chunk * sizeof(uint32_t))) {
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
    }

    const volatile uint32_t *d_abort_flag = tenzza::runtime::GetActiveThreadCancelFlag();
    auto eval_chunk = [&](uint64_t c0, uint64_t clen, bool update_track,
                          uint64_t &chunk_pass_out) -> int32_t {
        chunk_pass_out = 0ULL;
        if (single_chunk && c0 == 0ULL) {
            const int32_t erc = tenzza_join_skew_expand_eval(
                d_cand_cnt_u32.As<uint32_t>(), d_cand_off_u64.As<uint64_t>(),
                reinterpret_cast<const int32_t *>(d_sbr), d_cand_start.As<uint32_t>(), probe_rows,
                clen, d_cand_p.As<int32_t>(), d_cand_b.As<int32_t>(), device_id);
            if (erc != TENZZA_JOIN_OK) return erc;
        } else {
            const int32_t lrc = tenzza::join::skew_expand::LaunchSkewExpandSlice(
                d_cand_off_u64.As<uint64_t>(), reinterpret_cast<const int32_t *>(d_sbr),
                d_cand_start.As<uint32_t>(), probe_rows, c0, clen, d_cand_p.As<int32_t>(),
                d_cand_b.As<int32_t>(), nullptr, d_abort_flag);
            if (lrc != TENZZA_JOIN_OK) return lrc;
            const int32_t src = SyncDefaultCooperative();
            if (src != TENZZA_JOIN_OK) return src;
        }

        if (rk_h.num_extra > 0u) {
            EvalExtraKeysChunkKernel<<<GridBlocksFor(clen), kBlockThreads, 0, nullptr>>>(
                d_rk, d_cand_p.As<int32_t>(), d_cand_b.As<int32_t>(), clen, d_extra_st.As<int8_t>());
            if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            const int32_t src = SyncDefaultCooperative();
            if (src != TENZZA_JOIN_OK) return src;
        }
        if (compact_prog_or_null != nullptr) {
            const int32_t rrc = EvalResidualOnChunk(
                *compact_prog_or_null, orig_col_map, build_table, probe_table,
                d_cand_p.As<int32_t>(), d_cand_b.As<int32_t>(), clen, d_res_val.As<uint8_t>(),
                d_res_valid.As<uint64_t>(), device_id);
            if (rrc != TENZZA_JOIN_OK) return rrc;
        }

        CombineResidualAndMarkChunkKernel<<<GridBlocksFor(clen), kBlockThreads, 0, nullptr>>>(
            (rk_h.num_extra > 0u) ? d_extra_st.As<int8_t>() : nullptr,
            (compact_prog_or_null != nullptr) ? d_res_val.As<uint8_t>() : nullptr,
            (compact_prog_or_null != nullptr) ? d_res_valid.As<uint64_t>() : nullptr,
            d_cand_p.As<int32_t>(), d_cand_b.As<int32_t>(), clen, update_track,
            d_pass_u8.As<uint8_t>(), d_probe_pass_cnt.As<uint32_t>(),
            is_semi ? d_probe_first_b.As<int32_t>() : nullptr,
            is_mark ? d_probe_saw_unk.As<uint8_t>() : nullptr,
            need_build_matched ? d_build_matched.As<uint8_t>() : nullptr,
            d_multi_flag.As<uint32_t>(), is_single);
        if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        const int32_t src = SyncDefaultCooperative();
        if (src != TENZZA_JOIN_OK) return src;

        const int32_t sel_rc = tenzza_prim_select_nonzero(
            d_pass_u8.As<uint8_t>(), nullptr, clen, d_sel_k.As<uint32_t>(), &chunk_pass_out,
            device_id);
        if (sel_rc == TENZZA_PRIM_ERR_CANCELLED) return TENZZA_ERR_CANCELLED;
        if (sel_rc == TENZZA_PRIM_ERR_DEVICE_ALLOC) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        return (sel_rc == TENZZA_PRIM_OK) ? TENZZA_JOIN_OK : TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    };

    // Pass 1: count passing pairs & update tracking flags.
    uint64_t total_pass = 0ULL;
    for (uint64_t c0 = 0ULL; c0 < total_cands; c0 += max_chunk) {
        const uint64_t clen = std::min<uint64_t>(max_chunk, total_cands - c0);
        uint64_t cpass = 0ULL;
        const int32_t crc = eval_chunk(c0, clen, /*update_track=*/true, cpass);
        if (crc != TENZZA_JOIN_OK) return crc;
        total_pass += cpass;
    }

    uint32_t h_multi = 0u;
    if (tenzza_memcpy_d2h(&h_multi, d_multi_flag.ptr, sizeof(uint32_t), device_id) !=
        TENZZA_PRIM_OK) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    res->executed_variant = TENZZA_JOIN_VARIANT_J7_SORT_MERGE_RANGE;
    res->max_chain_len_observed = 0u;
    res->bloom_pruned_rows = 0ULL;
    if (h_multi != 0u) {
        res->out_match_count = total_pass;
        return TENZZA_JOIN_SINGLE_MULTI_MATCH;
    }

    if (is_mark) {
        if (!res->d_mark_values_out) return TENZZA_JOIN_ERR_INVALID_ARG;
        ScopedDevBuf d_null_b_ids(device_id);
        uint64_t n_null_b = 0ULL;
        if (any_build_null && d_null_b_flags_or_null != nullptr) {
            if (!d_null_b_ids.Alloc(build_rows * sizeof(uint32_t))) {
                return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            }
            const int32_t sel_rc = tenzza_prim_select_nonzero(
                d_null_b_flags_or_null, nullptr, build_rows, d_null_b_ids.As<uint32_t>(),
                &n_null_b, device_id);
            if (sel_rc == TENZZA_PRIM_ERR_CANCELLED) return TENZZA_ERR_CANCELLED;
            if (sel_rc != TENZZA_PRIM_OK) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        FinalizeMarkPostFilterKernel<<<GridBlocksFor(probe_rows), kBlockThreads, 0, nullptr>>>(
            d_rk, d_probe_pass_cnt.As<uint32_t>(), d_probe_saw_unk.As<uint8_t>(), d_probe_null_key,
            (n_null_b > 0ULL) ? d_null_b_ids.As<uint32_t>() : nullptr, n_null_b, build_rows,
            probe_rows, res->d_mark_values_out, res->d_mark_valid_bits_out, d_abort_flag);
        if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        wrc = SyncDefaultCooperative();
        if (wrc != TENZZA_JOIN_OK) return wrc;
        res->out_match_count = probe_rows;
        return TENZZA_JOIN_OK;
    }

    if (is_semi || is_anti) {
        ScopedDevBuf d_keep(device_id);
        ScopedDevBuf d_sel_p(device_id);
        if (!d_keep.Alloc(probe_rows) || !d_sel_p.Alloc(probe_rows * sizeof(uint32_t))) {
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
        BuildProbeMatchFlagsKernel<<<GridBlocksFor(probe_rows), kBlockThreads, 0, nullptr>>>(
            d_probe_pass_cnt.As<uint32_t>(), probe_rows, is_semi, d_keep.As<uint8_t>());
        if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        wrc = SyncDefaultCooperative();
        if (wrc != TENZZA_JOIN_OK) return wrc;

        uint64_t out_cnt = 0ULL;
        const int32_t sel_rc = tenzza_prim_select_nonzero(
            d_keep.As<uint8_t>(), nullptr, probe_rows, d_sel_p.As<uint32_t>(), &out_cnt, device_id);
        if (sel_rc == TENZZA_PRIM_ERR_CANCELLED) return TENZZA_ERR_CANCELLED;
        if (sel_rc != TENZZA_PRIM_OK) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        res->out_match_count = out_cnt;
        if (out_cnt == 0ULL) return TENZZA_JOIN_OK;
        if (out_cnt > effective_cap) return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
        if (!res->d_probe_row_ids_out) return TENZZA_JOIN_ERR_INVALID_ARG;

        ScatterProbeOnlyOrFirstBKernel<<<GridBlocksFor(out_cnt), kBlockThreads, 0, nullptr>>>(
            d_sel_p.As<uint32_t>(), out_cnt, 0ULL,
            is_semi ? d_probe_first_b.As<int32_t>() : nullptr, res->d_probe_row_ids_out,
            res->d_build_row_ids_out);
        if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        return SyncDefaultCooperative();
    }

    // Collect unmatched probe rows (for LEFT / FULL / SINGLE) & unmatched build rows (RIGHT / FULL).
    ScopedDevBuf d_unm_p(device_id);
    uint64_t total_unm_p = 0ULL;
    if (emit_unm_probe) {
        ScopedDevBuf d_keep_unm_p(device_id);
        if (!d_keep_unm_p.Alloc(probe_rows) || !d_unm_p.Alloc(probe_rows * sizeof(uint32_t))) {
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
        BuildProbeMatchFlagsKernel<<<GridBlocksFor(probe_rows), kBlockThreads, 0, nullptr>>>(
            d_probe_pass_cnt.As<uint32_t>(), probe_rows, /*want_matched=*/false,
            d_keep_unm_p.As<uint8_t>());
        if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        wrc = SyncDefaultCooperative();
        if (wrc != TENZZA_JOIN_OK) return wrc;
        const int32_t sel_rc = tenzza_prim_select_nonzero(
            d_keep_unm_p.As<uint8_t>(), nullptr, probe_rows, d_unm_p.As<uint32_t>(), &total_unm_p,
            device_id);
        if (sel_rc == TENZZA_PRIM_ERR_CANCELLED) return TENZZA_ERR_CANCELLED;
        if (sel_rc != TENZZA_PRIM_OK) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }

    ScopedDevBuf d_unm_b(device_id);
    uint64_t total_unm_b = 0ULL;
    if (need_build_matched) {
        const int32_t urc = CompactUnmatchedBuildRows(d_build_matched.As<uint8_t>(), build_rows,
                                                      d_unm_b, total_unm_b, device_id);
        if (urc != TENZZA_JOIN_OK) return urc;
    }

    const uint64_t total_out = total_pass + total_unm_p + total_unm_b;
    res->out_match_count = total_out;
    if (total_out == 0ULL) return TENZZA_JOIN_OK;
    if (total_out > effective_cap) return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
    if (!res->d_probe_row_ids_out || !res->d_build_row_ids_out) return TENZZA_JOIN_ERR_INVALID_ARG;

    if (total_pass > 0ULL) {
        if (single_chunk) {
            GatherPairsBySelKernel<<<GridBlocksFor(total_pass), kBlockThreads, 0, nullptr>>>(
                d_cand_p.As<int32_t>(), d_cand_b.As<int32_t>(), d_sel_k.As<uint32_t>(), total_pass,
                0ULL, res->d_probe_row_ids_out, res->d_build_row_ids_out);
            if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            wrc = SyncDefaultCooperative();
            if (wrc != TENZZA_JOIN_OK) return wrc;
        } else {
            uint64_t write_off = 0ULL;
            for (uint64_t c0 = 0ULL; c0 < total_cands; c0 += max_chunk) {
                const uint64_t clen = std::min<uint64_t>(max_chunk, total_cands - c0);
                uint64_t cpass = 0ULL;
                const int32_t crc = eval_chunk(c0, clen, /*update_track=*/false, cpass);
                if (crc != TENZZA_JOIN_OK) return crc;
                if (cpass > 0ULL) {
                    GatherPairsBySelKernel<<<GridBlocksFor(cpass), kBlockThreads, 0, nullptr>>>(
                        d_cand_p.As<int32_t>(), d_cand_b.As<int32_t>(), d_sel_k.As<uint32_t>(),
                        cpass, write_off, res->d_probe_row_ids_out, res->d_build_row_ids_out);
                    if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                    wrc = SyncDefaultCooperative();
                    if (wrc != TENZZA_JOIN_OK) return wrc;
                    write_off += cpass;
                }
            }
        }
    }

    if (total_unm_p > 0ULL) {
        ScatterProbeOnlyOrFirstBKernel<<<GridBlocksFor(total_unm_p), kBlockThreads, 0, nullptr>>>(
            d_unm_p.As<uint32_t>(), total_unm_p, total_pass, nullptr, res->d_probe_row_ids_out,
            res->d_build_row_ids_out);
        if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    if (total_unm_b > 0ULL) {
        ScatterUnmatchedBuildIdsKernel<<<GridBlocksFor(total_unm_b), kBlockThreads, 0, nullptr>>>(
            d_unm_b.As<uint32_t>(), total_unm_b, total_pass + total_unm_p,
            res->d_probe_row_ids_out, res->d_build_row_ids_out);
        if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    return SyncDefaultCooperative();
}

} // namespace

int32_t MaterializeIndexedFlatCol(const TenzzaColumnView &src,
                                  uint64_t expected_rows,
                                  OwnedColView &dst,
                                  int32_t device_id) {
    dst.Reset();
    dst.device_id = device_id;
    uint64_t iota_bytes = 0ULL;
    if (MulOverflowU64(expected_rows, sizeof(int32_t), &iota_bytes)) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }
    ScopedDevBuf d_iota(device_id);
    if (!d_iota.Alloc(iota_bytes)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    if (expected_rows > 0ULL) {
        FillIotaI32Kernel<<<GridBlocksFor(expected_rows), kBlockThreads, 0, nullptr>>>(
            d_iota.As<int32_t>(), expected_rows);
        if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        const int32_t wrc = SyncDefaultCooperative();
        if (wrc != TENZZA_JOIN_OK) return wrc;
    }
    return GatherColumnAlloc(src, d_iota.As<int32_t>(), expected_rows,
                             /*allow_null_sentinel=*/0u, dst, device_id);
}

} // namespace tenzza::join::range_asof

// ---------------------------------------------------------------------------
// Exported Pure-C11 ABI Entry Points
// ---------------------------------------------------------------------------

extern "C" int32_t tenzza_join_range_sort_merge(const TenzzaTableDesc *build_table,
                                                const TenzzaTableDesc *probe_table,
                                                const TenzzaJoinPlanDesc *plan,
                                                TenzzaJoinResultDesc *result_inout,
                                                int32_t device_id) {
    using namespace tenzza::join::range_asof;
    if (!build_table || !probe_table || !plan || !result_inout ||
        plan->join_kind < TENZZA_JOIN_INNER || plan->join_kind > TENZZA_JOIN_SINGLE ||
        plan->num_keys > TENZZA_JOIN_MAX_KEYS || (plan->num_keys > 0u && !plan->keys) ||
        (build_table->num_cols > 0u && !build_table->cols) ||
        (probe_table->num_cols > 0u && !probe_table->cols)) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    if (plan->enable_zero_mat_agg_sink != 0u) return TENZZA_JOIN_ERR_UNSUPPORTED;

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_JOIN_OK) return dev_rc;
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;

    const uint64_t build_rows = build_table->row_count;
    const uint64_t probe_rows = probe_table->row_count;
    if (build_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        probe_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return TENZZA_JOIN_ERR_UNSUPPORTED;
    }

    // Validate residual expression early (even if a side is empty).
    TenzzaExprProgramDesc compact_residual{};
    uint8_t orig_col_map[TENZZA_EXPR_MAX_INSTRUCTIONS]{};
    const bool has_residual = (plan->residual_expr_or_null != nullptr);
    if (has_residual) {
        if (plan->residual_expr_or_null->collation_is_non_binary != 0u) {
            return TENZZA_JOIN_ERR_NON_BINARY_COLLATION;
        }
        if (plan->residual_expr_or_null->output_dtype != TENZZA_DTYPE_BOOL) {
            return TENZZA_JOIN_ERR_INVALID_ARG;
        }
        if (!tenzza::join::codec::CompactJoinProgramInputs(
                *plan->residual_expr_or_null,
                static_cast<uint64_t>(build_table->num_cols) +
                    static_cast<uint64_t>(probe_table->num_cols),
                compact_residual, orig_col_map)) {
            return TENZZA_JOIN_ERR_INVALID_ARG;
        }
    }

    // Classify keys: equi keys, best primary range build column (preferring 2-sided BETWEEN), extra.
    int64_t primary_range_bcol = -1;
    uint32_t best_range_cnt = 0u;
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        const TenzzaJoinKeySpec &ks = plan->keys[k];
        if (ks.collation_is_non_binary != 0u) return TENZZA_JOIN_ERR_NON_BINARY_COLLATION;
        if (ks.has_expr_key != 0u) return TENZZA_JOIN_ERR_UNSUPPORTED;
        if (ks.cmp_op > TENZZA_JOIN_CMP_NEQ || ks.build_col_idx >= build_table->num_cols ||
            ks.probe_col_idx >= probe_table->num_cols) {
            return TENZZA_JOIN_ERR_INVALID_ARG;
        }
        if (build_table->cols[ks.build_col_idx].dtype != probe_table->cols[ks.probe_col_idx].dtype) {
            return TENZZA_JOIN_ERR_INVALID_ARG;
        }
        const uint8_t ndf =
            (ks.is_not_distinct_from != 0u ||
             tenzza::join::codec::IsNotDistinctFromBit(plan->is_not_distinct_from_mask, k))
                ? 1u
                : 0u;
        if (ndf == 0u && ks.cmp_op >= TENZZA_JOIN_CMP_LT && ks.cmp_op <= TENZZA_JOIN_CMP_GE) {
            uint32_t cnt = 0u;
            for (uint32_t j = 0u; j < plan->num_keys; ++j) {
                const TenzzaJoinKeySpec &kj = plan->keys[j];
                const uint8_t j_ndf =
                    (kj.is_not_distinct_from != 0u ||
                     tenzza::join::codec::IsNotDistinctFromBit(plan->is_not_distinct_from_mask, j))
                        ? 1u
                        : 0u;
                if (j_ndf == 0u && kj.cmp_op >= TENZZA_JOIN_CMP_LT &&
                    kj.cmp_op <= TENZZA_JOIN_CMP_GE && kj.build_col_idx == ks.build_col_idx) {
                    ++cnt;
                }
            }
            if (cnt > best_range_cnt) {
                best_range_cnt = cnt;
                primary_range_bcol = static_cast<int64_t>(ks.build_col_idx);
            }
        }
    }

    const uint64_t effective_cap = ResolveEffectiveCapacity(plan, result_inout);
    if (build_rows == 0ULL || probe_rows == 0ULL) {
        return HandleEmptySideJoin(build_rows, probe_rows, plan->join_kind, effective_cap,
                                   TENZZA_JOIN_VARIANT_J7_SORT_MERGE_RANGE, result_inout,
                                   device_id);
    }

    std::vector<std::shared_ptr<void>> pins;
    std::vector<OwnedColView> owned_mats;
    RangeKeysDev rk_h{};
    TenzzaColumnView sort_cols[TENZZA_SORT_MAX_KEYS]{};
    uint32_t num_sort_cols = 0u;
    bool range_sort_added = false;
    TenzzaColumnView primary_range_bview{};

    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        const TenzzaJoinKeySpec &ks = plan->keys[k];
        const uint8_t ndf =
            (ks.is_not_distinct_from != 0u ||
             tenzza::join::codec::IsNotDistinctFromBit(plan->is_not_distinct_from_mask, k))
                ? 1u
                : 0u;
        TenzzaColumnView b_sview{};
        TenzzaColumnView p_sview{};
        tenzza::join::codec::JoinKeyColumnDevice bcol{};
        tenzza::join::codec::JoinKeyColumnDevice pcol{};
        int32_t rrc = ResolveJoinKeyCol(build_table->cols[ks.build_col_idx], build_rows, ndf,
                                        device_id, pins, owned_mats, b_sview, bcol);
        if (rrc != TENZZA_JOIN_OK) return rrc;
        rrc = ResolveJoinKeyCol(probe_table->cols[ks.probe_col_idx], probe_rows, ndf, device_id,
                                pins, owned_mats, p_sview, pcol);
        if (rrc != TENZZA_JOIN_OK) return rrc;

        const uint32_t ai = rk_h.num_all++;
        rk_h.all_b[ai] = bcol;
        rk_h.all_p[ai] = pcol;
        rk_h.all_ops[ai] = ks.cmp_op;
        rk_h.all_ndf[ai] = ndf;

        if (ks.cmp_op == TENZZA_JOIN_CMP_EQ) {
            const uint32_t ei = rk_h.num_equi++;
            rk_h.equi_b[ei] = bcol;
            rk_h.equi_p[ei] = pcol;
            rk_h.equi_ndf[ei] = ndf;
            sort_cols[num_sort_cols++] = b_sview;
        } else if (ndf == 0u && ks.cmp_op >= TENZZA_JOIN_CMP_LT &&
                   ks.cmp_op <= TENZZA_JOIN_CMP_GE &&
                   static_cast<int64_t>(ks.build_col_idx) == primary_range_bcol) {
            if (!range_sort_added) {
                rk_h.range_b = bcol;
                primary_range_bview = b_sview;
                range_sort_added = true;
            }
            const uint32_t ri = rk_h.num_range++;
            rk_h.range_p[ri] = pcol;
            rk_h.range_ops[ri] = ks.cmp_op;
        } else {
            const uint32_t xi = rk_h.num_extra++;
            rk_h.extra_b[xi] = bcol;
            rk_h.extra_p[xi] = pcol;
            rk_h.extra_ops[xi] = ks.cmp_op;
            rk_h.extra_ndf[xi] = ndf;
        }
    }

    if (range_sort_added) {
        if (num_sort_cols >= TENZZA_SORT_MAX_KEYS) return TENZZA_JOIN_ERR_UNSUPPORTED;
        sort_cols[num_sort_cols++] = primary_range_bview;
    }

    const bool is_mark = (plan->join_kind == TENZZA_JOIN_MARK);
    const bool is_semi = (plan->join_kind == TENZZA_JOIN_SEMI);
    const bool is_anti = (plan->join_kind == TENZZA_JOIN_ANTI);
    const bool is_single = (plan->join_kind == TENZZA_JOIN_SINGLE);
    const bool emit_unm_probe =
        (plan->join_kind == TENZZA_JOIN_LEFT || plan->join_kind == TENZZA_JOIN_FULL || is_single);
    const bool need_build_matched =
        (plan->join_kind == TENZZA_JOIN_RIGHT || plan->join_kind == TENZZA_JOIN_FULL);

    // Filter out build rows with NULL strict equi or primary range key, then sort via multi-key sort.
    ScopedDevBuf d_rk_buf(device_id);
    ScopedDevBuf d_build_valid_bits(device_id);
    ScopedDevBuf d_null_b_flags(device_id);
    ScopedDevBuf d_sbr(device_id);
    if (!d_rk_buf.Alloc(sizeof(RangeKeysDev)) ||
        !d_build_valid_bits.Alloc(NumBitmaskWords(build_rows) * sizeof(uint64_t)) ||
        (is_mark && !d_null_b_flags.Alloc(build_rows)) ||
        !d_sbr.Alloc(build_rows * sizeof(uint32_t))) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }
    const auto *d_rk = d_rk_buf.As<RangeKeysDev>();
    uint32_t h_any_null_b = 0u;
    {
        tenzza::runtime::DefaultStreamFence fence;
        auto sc0 = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            tenzza::runtime::arena_pool::ExecLane::FAST, kArenaAlign * 2u, device_id);
        if (!sc0 || !sc0.Ensure(kArenaAlign * 2u, kArenaAlign, device_id)) {
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
        hipStream_t st0 = sc0.stream();
        tenzza::runtime::StreamSyncGuard g0(st0);
        if (!fence.Wait(st0, device_id)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        g0.dirty = true;
        auto *d_any_null_b = reinterpret_cast<uint32_t *>(sc0.d_base());
        auto *h_any_ptr = reinterpret_cast<uint32_t *>(sc0.h_meta());
        if (HipFail(hipMemcpyAsync(d_rk_buf.ptr, &rk_h, sizeof(RangeKeysDev), hipMemcpyHostToDevice, st0)) ||
            HipFail(hipMemsetAsync(d_any_null_b, 0, sizeof(uint32_t), st0))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        BuildRangeValidMaskKernel<<<GridBlocksFor(build_rows), kBlockThreads, 0, st0>>>(
            d_rk, build_rows, d_build_valid_bits.As<uint64_t>(),
            is_mark ? d_null_b_flags.As<uint8_t>() : nullptr, d_any_null_b);
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_any_ptr, d_any_null_b, sizeof(uint32_t), hipMemcpyDeviceToHost, st0))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        const int32_t wrc0 = WaitStreamCooperativeOn(st0);
        if (wrc0 != TENZZA_JOIN_OK) return wrc0;
        h_any_null_b = *h_any_ptr;
        g0.dirty = false;
    }

    uint64_t n_vb_u64 = 0ULL;
    if (num_sort_cols > 0u) {
        TenzzaTableDesc sort_tbl{};
        sort_tbl.num_cols = num_sort_cols;
        sort_tbl.row_count = build_rows;
        sort_tbl.cols = sort_cols;

        TenzzaSortKeySpec skeys[TENZZA_SORT_MAX_KEYS]{};
        for (uint32_t c = 0u; c < num_sort_cols; ++c) {
            skeys[c].col_idx = c;
            skeys[c].order_flags = TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST;
        }
        TenzzaSortPlanDesc splan{};
        splan.num_keys = num_sort_cols;
        splan.stable_tiebreak = 1u;
        splan.keys = skeys;

        const int32_t src = tenzza_sort_multi_key_filtered(
            &sort_tbl, &splan, d_build_valid_bits.As<uint64_t>(), d_sbr.As<uint32_t>(), &n_vb_u64,
            device_id);
        if (src == TENZZA_ERR_CANCELLED) return TENZZA_ERR_CANCELLED;
        if (src == TENZZA_SORT_ERR_NON_BINARY_COLLATION) return TENZZA_JOIN_ERR_NON_BINARY_COLLATION;
        if (src == TENZZA_SORT_ERR_DEVICE_ALLOC) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        if (src == TENZZA_SORT_ERR_UNSUPPORTED) return TENZZA_JOIN_ERR_UNSUPPORTED;
        if (src != TENZZA_SORT_OK) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    } else {
        FillArangeU32Kernel<<<GridBlocksFor(build_rows), kBlockThreads, 0, nullptr>>>(
            d_sbr.As<uint32_t>(), build_rows);
        if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        const int32_t wrc = SyncDefaultCooperative();
        if (wrc != TENZZA_JOIN_OK) return wrc;
        n_vb_u64 = build_rows;
    }

    const volatile uint32_t *d_abort_flag = tenzza::runtime::GetActiveThreadCancelFlag();
    const bool mat_range = (n_vb_u64 > 0ULL && rk_h.num_range > 0u &&
                            CanMaterializeContigU64Key(rk_h.range_b, 0u));
    uint32_t mat_equi_cnt = 0u;
    bool mat_equi[TENZZA_JOIN_MAX_KEYS]{};
    for (uint32_t k = 0u; k < rk_h.num_equi; ++k) {
        mat_equi[k] = (n_vb_u64 > 0ULL && CanMaterializeContigU64Key(rk_h.equi_b[k], rk_h.equi_ndf[k]));
        if (mat_equi[k]) ++mat_equi_cnt;
    }
    auto launch_contig_mat = [&](ArenaBump &ba, SortedContigKeysDev &ckeys_out, hipStream_t st) -> int32_t {
        ckeys_out = SortedContigKeysDev{};
        SortedContigKeysOutDev out_ptrs{};
        if (mat_range) {
            out_ptrs.range = ba.Alloc<uint64_t>(static_cast<size_t>(n_vb_u64));
            if (!out_ptrs.range) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            ckeys_out.range = out_ptrs.range;
        }
        for (uint32_t k = 0u; k < rk_h.num_equi; ++k) {
            if (mat_equi[k]) {
                out_ptrs.equi[k] = ba.Alloc<uint64_t>(static_cast<size_t>(n_vb_u64));
                if (!out_ptrs.equi[k]) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
                ckeys_out.equi[k] = out_ptrs.equi[k];
            }
        }
        if (mat_range || mat_equi_cnt > 0u) {
            MaterializeSortedRangeKeysKernel<<<GridBlocksFor(n_vb_u64), kBlockThreads, 0, st>>>(
                d_rk, d_sbr.As<uint32_t>(), static_cast<uint32_t>(n_vb_u64), out_ptrs);
            if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        return TENZZA_JOIN_OK;
    };

    // Path B: extra non-primary keys and/or residual expression.
    if (rk_h.num_extra > 0u || has_residual) {
        ScopedDevBuf d_probe_lo(device_id);
        ScopedDevBuf d_probe_hi(device_id);
        ScopedDevBuf d_probe_null_key(device_id);
        if (!d_probe_lo.Alloc(probe_rows * sizeof(uint32_t)) ||
            !d_probe_hi.Alloc(probe_rows * sizeof(uint32_t)) ||
            (is_mark && !d_probe_null_key.Alloc(probe_rows))) {
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
        {
            size_t need_b = kArenaAlign * 2u;
            if (mat_range && !AddArenaRegion(need_b, static_cast<size_t>(n_vb_u64), sizeof(uint64_t))) {
                return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            }
            for (uint32_t k = 0u; k < mat_equi_cnt; ++k) {
                if (!AddArenaRegion(need_b, static_cast<size_t>(n_vb_u64), sizeof(uint64_t))) {
                    return TENZZA_JOIN_ERR_DEVICE_ALLOC;
                }
            }
            tenzza::runtime::DefaultStreamFence fence;
            auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(ArenaLaneFor(need_b), need_b, device_id);
            if (!sc || !sc.Ensure(need_b, kArenaAlign, device_id)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            hipStream_t st = sc.stream();
            tenzza::runtime::StreamSyncGuard guard(st);
            if (!fence.Wait(st, device_id)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            guard.dirty = true;
            ArenaBump ba(sc.d_base(), sc.d_cap());
            SortedContigKeysDev ckeys{};
            const int32_t mrc = launch_contig_mat(ba, ckeys, st);
            if (mrc != TENZZA_JOIN_OK) return mrc;
            RangeProbeBoundsKernel<<<GridBlocksFor(probe_rows), kBlockThreads, 0, st>>>(
                d_rk, ckeys, d_sbr.As<uint32_t>(), static_cast<uint32_t>(n_vb_u64), probe_rows,
                d_probe_lo.As<uint32_t>(), d_probe_hi.As<uint32_t>(),
                is_mark ? d_probe_null_key.As<uint8_t>() : nullptr, d_abort_flag);
            if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            const int32_t wrc = WaitStreamCooperativeOn(st);
            if (wrc != TENZZA_JOIN_OK) return wrc;
            guard.dirty = false;
        }
        return ExecuteRangePostFilter(
            rk_h, d_rk, has_residual ? &compact_residual : nullptr, orig_col_map, build_table,
            probe_table, d_sbr.As<uint32_t>(), d_probe_lo.As<uint32_t>(),
            d_probe_hi.As<uint32_t>(), is_mark ? d_probe_null_key.As<uint8_t>() : nullptr,
            is_mark ? d_null_b_flags.As<uint8_t>() : nullptr, h_any_null_b != 0u, plan->join_kind,
            effective_cap, result_inout, device_id);
    }

    // Path A: pure equi + 1/2-sided range join — runs in ONE ScratchArenaPool lease on ONE stream
    // with contiguous sorted key arrays and zero intermediate hipMalloc/SyncDefaultCooperative stalls.
    size_t prim_tb = 0u;
    if (is_mark) {
        if (h_any_null_b != 0u &&
            HipFail(tenzza::runtime::prim::SelectFlagged(
                nullptr, prim_tb, RowU32Iter(0u), static_cast<const uint8_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr),
                static_cast<size_t>(build_rows), nullptr))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
    } else if (is_semi || is_anti) {
        if (HipFail(tenzza::runtime::prim::SelectFlagged(
                nullptr, prim_tb, RowU32Iter(0u), static_cast<const uint8_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr),
                static_cast<size_t>(probe_rows), nullptr))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
    } else {
        size_t tb1 = 0u, tb2 = 0u, tb3 = 0u;
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(
                nullptr, tb1, static_cast<const uint64_t *>(nullptr),
                static_cast<uint64_t *>(nullptr), static_cast<size_t>(probe_rows + 1ULL), nullptr))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        if (need_build_matched) {
            if (n_vb_u64 > 0ULL &&
                HipFail(tenzza::runtime::prim::InclusiveSum(
                    nullptr, tb2, static_cast<const int32_t *>(nullptr),
                    static_cast<int32_t *>(nullptr), static_cast<size_t>(n_vb_u64), nullptr))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            if (HipFail(tenzza::runtime::prim::SelectFlagged(
                    nullptr, tb3, RowU32Iter(0u), static_cast<const uint8_t *>(nullptr),
                    static_cast<uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr),
                    static_cast<size_t>(build_rows), nullptr))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
        }
        prim_tb = std::max(tb1, std::max(tb2, tb3));
    }
    const size_t prim_alloc = AlignUpArena(prim_tb ? prim_tb : kArenaAlign);

    size_t need = kArenaAlign * 6u + prim_alloc;
    if ((mat_range && !AddArenaRegion(need, static_cast<size_t>(n_vb_u64), sizeof(uint64_t))) ||
        !AddArenaRegion(need, static_cast<size_t>(probe_rows), sizeof(uint32_t)) ||
        !AddArenaRegion(need, static_cast<size_t>(probe_rows), sizeof(uint32_t))) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }
    for (uint32_t k = 0u; k < mat_equi_cnt; ++k) {
        if (!AddArenaRegion(need, static_cast<size_t>(n_vb_u64), sizeof(uint64_t))) {
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
    }
    if (is_mark) {
        if (!AddArenaRegion(need, static_cast<size_t>(probe_rows), 1u) ||
            (h_any_null_b != 0u &&
             (!AddArenaRegion(need, static_cast<size_t>(build_rows), sizeof(uint32_t)) ||
              !AddArenaRegion(need, 1u, sizeof(uint32_t))))) {
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
    } else if (is_semi || is_anti) {
        if (!AddArenaRegion(need, static_cast<size_t>(probe_rows), 1u) ||
            !AddArenaRegion(need, static_cast<size_t>(probe_rows), sizeof(uint32_t)) ||
            !AddArenaRegion(need, 1u, sizeof(uint32_t))) {
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
    } else {
        if (!AddArenaRegion(need, static_cast<size_t>(probe_rows), sizeof(uint32_t)) ||
            !AddArenaRegion(need, static_cast<size_t>(probe_rows + 1ULL), sizeof(uint64_t)) ||
            !AddArenaRegion(need, static_cast<size_t>(probe_rows + 1ULL), sizeof(uint64_t)) ||
            !AddArenaRegion(need, static_cast<size_t>(probe_rows), sizeof(uint32_t)) ||
            !AddArenaRegion(need, 2u, sizeof(uint32_t)) ||
            (need_build_matched &&
             (!AddArenaRegion(need, static_cast<size_t>(n_vb_u64 + 1ULL), sizeof(int32_t)) ||
              !AddArenaRegion(need, static_cast<size_t>(n_vb_u64 + 1ULL), sizeof(int32_t)) ||
              !AddArenaRegion(need, static_cast<size_t>(build_rows), 1u) ||
              !AddArenaRegion(need, static_cast<size_t>(build_rows), 1u) ||
              !AddArenaRegion(need, static_cast<size_t>(build_rows), sizeof(uint32_t))))) {
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
    }

    tenzza::runtime::DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(ArenaLaneFor(need), need, device_id);
    if (!sc || !sc.Ensure(need, kArenaAlign, device_id)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    hipStream_t st = sc.stream();
    tenzza::runtime::StreamSyncGuard guard(st);
    if (!fence.Wait(st, device_id)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    guard.dirty = true;

    ArenaBump ba(sc.d_base(), sc.d_cap());
    SortedContigKeysDev ckeys{};
    const int32_t mrc = launch_contig_mat(ba, ckeys, st);
    if (mrc != TENZZA_JOIN_OK) return mrc;

    auto *d_probe_lo = ba.Alloc<uint32_t>(static_cast<size_t>(probe_rows));
    auto *d_probe_hi = ba.Alloc<uint32_t>(static_cast<size_t>(probe_rows));
    auto *d_probe_null_key = is_mark ? ba.Alloc<uint8_t>(static_cast<size_t>(probe_rows)) : nullptr;
    void *d_prim_temp = ba.AllocBytes(prim_alloc);
    if (!d_probe_lo || !d_probe_hi || (is_mark && !d_probe_null_key) || !d_prim_temp) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }

    RangeProbeBoundsKernel<<<GridBlocksFor(probe_rows), kBlockThreads, 0, st>>>(
        d_rk, ckeys, d_sbr.As<uint32_t>(), static_cast<uint32_t>(n_vb_u64), probe_rows,
        d_probe_lo, d_probe_hi, d_probe_null_key, d_abort_flag);
    if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;

    result_inout->executed_variant = TENZZA_JOIN_VARIANT_J7_SORT_MERGE_RANGE;
    result_inout->max_chain_len_observed = 0u;
    result_inout->bloom_pruned_rows = 0ULL;

    if (is_mark) {
        if (!result_inout->d_mark_values_out) return TENZZA_JOIN_ERR_INVALID_ARG;
        uint32_t *d_null_b_ids = nullptr;
        uint32_t h_null_b = 0u;
        if (h_any_null_b != 0u) {
            d_null_b_ids = ba.Alloc<uint32_t>(static_cast<size_t>(build_rows));
            auto *d_nb_cnt = ba.Alloc<uint32_t>(1u);
            if (!d_null_b_ids || !d_nb_cnt) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            size_t exec_tb = prim_alloc;
            auto *h_nb_ptr = reinterpret_cast<uint32_t *>(sc.h_meta());
            if (HipFail(tenzza::runtime::prim::SelectFlagged(
                    d_prim_temp, exec_tb, RowU32Iter(0u), d_null_b_flags.As<uint8_t>(),
                    d_null_b_ids, d_nb_cnt, static_cast<size_t>(build_rows), st)) ||
                HipFail(hipMemcpyAsync(h_nb_ptr, d_nb_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, st))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            const int32_t wrc = WaitStreamCooperativeOn(st);
            if (wrc != TENZZA_JOIN_OK) return wrc;
            h_null_b = *h_nb_ptr;
        }
        RangeMarkPureKernel<<<GridBlocksFor(probe_rows), kBlockThreads, 0, st>>>(
            d_rk, d_probe_lo, d_probe_hi, d_probe_null_key, (h_null_b > 0u) ? d_null_b_ids : nullptr,
            static_cast<uint64_t>(h_null_b), build_rows, probe_rows, result_inout->d_mark_values_out,
            result_inout->d_mark_valid_bits_out, d_abort_flag);
        if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        const int32_t wrc = WaitStreamCooperativeOn(st);
        if (wrc != TENZZA_JOIN_OK) return wrc;
        result_inout->out_match_count = probe_rows;
        guard.dirty = false;
        return TENZZA_JOIN_OK;
    }

    if (is_semi || is_anti) {
        auto *d_keep = ba.Alloc<uint8_t>(static_cast<size_t>(probe_rows));
        auto *d_sel_p = ba.Alloc<uint32_t>(static_cast<size_t>(probe_rows));
        auto *d_out_n = ba.Alloc<uint32_t>(1u);
        if (!d_keep || !d_sel_p || !d_out_n) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        BuildSemiAntiKeepFromRangeKernel<<<GridBlocksFor(probe_rows), kBlockThreads, 0, st>>>(
            d_probe_lo, d_probe_hi, probe_rows, is_semi, d_keep);
        size_t exec_tb = prim_alloc;
        auto *h_cnt_ptr = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipGetLastError()) ||
            HipFail(tenzza::runtime::prim::SelectFlagged(
                d_prim_temp, exec_tb, RowU32Iter(0u), d_keep, d_sel_p, d_out_n,
                static_cast<size_t>(probe_rows), st)) ||
            HipFail(hipMemcpyAsync(h_cnt_ptr, d_out_n, sizeof(uint32_t), hipMemcpyDeviceToHost, st))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        const int32_t wrc = WaitStreamCooperativeOn(st);
        if (wrc != TENZZA_JOIN_OK) return wrc;
        const uint64_t out_cnt = static_cast<uint64_t>(*h_cnt_ptr);
        result_inout->out_match_count = out_cnt;
        if (out_cnt == 0ULL) { guard.dirty = false; return TENZZA_JOIN_OK; }
        if (out_cnt > effective_cap) { guard.dirty = false; return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL; }
        if (!result_inout->d_probe_row_ids_out) { guard.dirty = false; return TENZZA_JOIN_ERR_INVALID_ARG; }
        ScatterSemiAntiFromRangeKernel<<<GridBlocksFor(out_cnt), kBlockThreads, 0, st>>>(
            d_sel_p, out_cnt, d_probe_lo, d_sbr.As<uint32_t>(), is_semi,
            result_inout->d_probe_row_ids_out, result_inout->d_build_row_ids_out);
        if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        const int32_t wrc2 = WaitStreamCooperativeOn(st);
        guard.dirty = (wrc2 != TENZZA_JOIN_OK);
        return wrc2;
    }

    // INNER / LEFT / RIGHT / FULL / SINGLE via single-stream ExclusiveSum + LaunchSkewExpandSlice.
    auto *d_match_counts = ba.Alloc<uint32_t>(static_cast<size_t>(probe_rows));
    auto *d_match_counts_u64 = ba.Alloc<uint64_t>(static_cast<size_t>(probe_rows + 1ULL));
    auto *d_match_offsets = ba.Alloc<uint64_t>(static_cast<size_t>(probe_rows + 1ULL));
    auto *d_probe_start_slots = ba.Alloc<uint32_t>(static_cast<size_t>(probe_rows));
    auto *d_ctrl_u32 = ba.Alloc<uint32_t>(2u); // [0]=multi_flag, [1]=unm_build_cnt
    int32_t *d_slot_diff = need_build_matched ? ba.Alloc<int32_t>(static_cast<size_t>(n_vb_u64 + 1ULL)) : nullptr;
    int32_t *d_slot_cov = need_build_matched ? ba.Alloc<int32_t>(static_cast<size_t>(n_vb_u64 + 1ULL)) : nullptr;
    uint8_t *d_build_matched = need_build_matched ? ba.Alloc<uint8_t>(static_cast<size_t>(build_rows)) : nullptr;
    uint8_t *d_unm_flags = need_build_matched ? ba.Alloc<uint8_t>(static_cast<size_t>(build_rows)) : nullptr;
    uint32_t *d_unm_build_ids = need_build_matched ? ba.Alloc<uint32_t>(static_cast<size_t>(build_rows)) : nullptr;
    if (!d_match_counts || !d_match_counts_u64 || !d_match_offsets || !d_probe_start_slots ||
        !d_ctrl_u32 ||
        (need_build_matched &&
         (!d_slot_diff || !d_slot_cov || !d_build_matched || !d_unm_flags || !d_unm_build_ids))) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_ctrl_u32, 0, sizeof(uint32_t) * 2u, st)) ||
        (need_build_matched &&
         (HipFail(hipMemsetAsync(d_slot_diff, 0, static_cast<size_t>(n_vb_u64 + 1ULL) * sizeof(int32_t), st)) ||
          HipFail(hipMemsetAsync(d_build_matched, 0, static_cast<size_t>(build_rows), st))))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }

    RangePrepareCountsKernel<<<GridBlocksFor(probe_rows), kBlockThreads, 0, st>>>(
        d_probe_lo, d_probe_hi, probe_rows, emit_unm_probe, is_single, d_match_counts,
        d_match_counts_u64, d_probe_start_slots, d_slot_diff, d_ctrl_u32);
    size_t exec_tb = prim_alloc;
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::ExclusiveSum(
            d_prim_temp, exec_tb, d_match_counts_u64, d_match_offsets,
            static_cast<size_t>(probe_rows + 1ULL), st))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }

    if (need_build_matched) {
        if (n_vb_u64 > 0ULL) {
            exec_tb = prim_alloc;
            if (HipFail(tenzza::runtime::prim::InclusiveSum(
                    d_prim_temp, exec_tb, d_slot_diff, d_slot_cov, static_cast<size_t>(n_vb_u64), st))) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
            MarkMatchedBuildFromSlotCovKernel<<<GridBlocksFor(n_vb_u64), kBlockThreads, 0, st>>>(
                d_slot_cov, d_sbr.As<uint32_t>(), static_cast<uint32_t>(n_vb_u64), d_build_matched);
            if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        InvertU8FlagsKernel<<<GridBlocksFor(build_rows), kBlockThreads, 0, st>>>(
            d_build_matched, build_rows, d_unm_flags);
        exec_tb = prim_alloc;
        if (HipFail(hipGetLastError()) ||
            HipFail(tenzza::runtime::prim::SelectFlagged(
                d_prim_temp, exec_tb, RowU32Iter(0u), d_unm_flags, d_unm_build_ids, d_ctrl_u32 + 1u,
                static_cast<size_t>(build_rows), st))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
    }

    struct RangePathAMeta {
        uint32_t ctrl[2];
        uint64_t total_probe_out;
    };
    auto *h_meta = reinterpret_cast<RangePathAMeta *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(h_meta->ctrl, d_ctrl_u32, sizeof(uint32_t) * 2u,
                               hipMemcpyDeviceToHost, st)) ||
        HipFail(hipMemcpyAsync(&h_meta->total_probe_out, d_match_offsets + probe_rows,
                               sizeof(uint64_t), hipMemcpyDeviceToHost, st))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    const int32_t wrc1 = WaitStreamCooperativeOn(st);
    if (wrc1 != TENZZA_JOIN_OK) return wrc1;

    if (h_meta->ctrl[0] != 0u) {
        result_inout->out_match_count = 0ULL;
        guard.dirty = false;
        return TENZZA_JOIN_SINGLE_MULTI_MATCH;
    }
    const uint64_t total_probe_out = h_meta->total_probe_out;
    const uint64_t total_unm_build = need_build_matched ? static_cast<uint64_t>(h_meta->ctrl[1]) : 0ULL;
    const uint64_t total_out = total_probe_out + total_unm_build;
    result_inout->out_match_count = total_out;
    if (total_out == 0ULL) { guard.dirty = false; return TENZZA_JOIN_OK; }
    if (total_out > effective_cap) { guard.dirty = false; return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL; }
    if (!result_inout->d_probe_row_ids_out || !result_inout->d_build_row_ids_out) {
        guard.dirty = false;
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }

    if (total_probe_out > 0ULL) {
        const int32_t erc = tenzza::join::skew_expand::LaunchSkewExpandSlice(
            d_match_offsets, reinterpret_cast<const int32_t *>(d_sbr.As<uint32_t>()),
            d_probe_start_slots, probe_rows, 0ULL, total_probe_out,
            result_inout->d_probe_row_ids_out, result_inout->d_build_row_ids_out, st, d_abort_flag);
        if (erc != TENZZA_JOIN_OK) return erc;
    }
    if (total_unm_build > 0ULL) {
        ScatterUnmatchedBuildIdsKernel<<<GridBlocksFor(total_unm_build), kBlockThreads, 0, st>>>(
            d_unm_build_ids, total_unm_build, total_probe_out, result_inout->d_probe_row_ids_out,
            result_inout->d_build_row_ids_out);
        if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    const int32_t wrc2 = WaitStreamCooperativeOn(st);
    guard.dirty = (wrc2 != TENZZA_JOIN_OK);
    return wrc2;
}

extern "C" int32_t tenzza_join_asof_eval(const TenzzaTableDesc *build_table,
                                         const TenzzaTableDesc *probe_table,
                                         const TenzzaAsofJoinPlanDesc *plan,
                                         TenzzaJoinResultDesc *result_inout,
                                         int32_t device_id) {
    using namespace tenzza::join::range_asof;
    if (!build_table || !probe_table || !plan || !result_inout ||
        (build_table->num_cols > 0u && !build_table->cols) ||
        (probe_table->num_cols > 0u && !probe_table->cols)) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    if (plan->join_kind != TENZZA_JOIN_INNER && plan->join_kind != TENZZA_JOIN_LEFT &&
        plan->join_kind != TENZZA_JOIN_RIGHT && plan->join_kind != TENZZA_JOIN_FULL &&
        plan->join_kind != TENZZA_JOIN_SEMI && plan->join_kind != TENZZA_JOIN_ANTI &&
        plan->join_kind != TENZZA_JOIN_MARK) {
        return TENZZA_JOIN_ERR_UNSUPPORTED;
    }
    if (plan->asof_cmp_op < TENZZA_JOIN_CMP_LT || plan->asof_cmp_op > TENZZA_JOIN_CMP_GE) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    if (plan->num_equi_keys >= TENZZA_SORT_MAX_KEYS ||
        (plan->num_equi_keys > 0u && !plan->equi_keys_or_null)) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    if (plan->collation_is_non_binary != 0u) return TENZZA_JOIN_ERR_NON_BINARY_COLLATION;
    if (plan->build_asof_col_idx >= build_table->num_cols ||
        plan->probe_asof_col_idx >= probe_table->num_cols) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    if (build_table->cols[plan->build_asof_col_idx].dtype !=
        probe_table->cols[plan->probe_asof_col_idx].dtype) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    for (uint32_t k = 0u; k < plan->num_equi_keys; ++k) {
        const TenzzaJoinKeySpec &ks = plan->equi_keys_or_null[k];
        if (ks.collation_is_non_binary != 0u) return TENZZA_JOIN_ERR_NON_BINARY_COLLATION;
        if (ks.has_expr_key != 0u) return TENZZA_JOIN_ERR_UNSUPPORTED;
        if (ks.cmp_op != TENZZA_JOIN_CMP_EQ || ks.build_col_idx >= build_table->num_cols ||
            ks.probe_col_idx >= probe_table->num_cols ||
            build_table->cols[ks.build_col_idx].dtype != probe_table->cols[ks.probe_col_idx].dtype) {
            return TENZZA_JOIN_ERR_INVALID_ARG;
        }
    }

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_JOIN_OK) return dev_rc;
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;

    const uint64_t build_rows = build_table->row_count;
    const uint64_t probe_rows = probe_table->row_count;
    if (build_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        probe_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return TENZZA_JOIN_ERR_UNSUPPORTED;
    }

    const uint64_t effective_cap = result_inout->capacity_pairs;
    if (build_rows == 0ULL || probe_rows == 0ULL) {
        return HandleEmptySideJoin(build_rows, probe_rows, plan->join_kind, effective_cap,
                                   TENZZA_JOIN_VARIANT_J8_ASOF, result_inout, device_id);
    }

    std::vector<std::shared_ptr<void>> pins;
    std::vector<OwnedColView> owned_mats;
    AsofKeysDev ak_h{};
    ak_h.num_equi = plan->num_equi_keys;
    ak_h.asof_cmp_op = plan->asof_cmp_op;

    TenzzaColumnView sort_cols[TENZZA_SORT_MAX_KEYS]{};
    uint32_t num_sort_cols = 0u;
    for (uint32_t k = 0u; k < plan->num_equi_keys; ++k) {
        const TenzzaJoinKeySpec &ks = plan->equi_keys_or_null[k];
        const uint8_t ndf = (ks.is_not_distinct_from != 0u) ? 1u : 0u;
        TenzzaColumnView b_sview{};
        TenzzaColumnView p_sview{};
        int32_t rrc = ResolveJoinKeyCol(build_table->cols[ks.build_col_idx], build_rows, ndf,
                                        device_id, pins, owned_mats, b_sview, ak_h.equi_b[k]);
        if (rrc != TENZZA_JOIN_OK) return rrc;
        rrc = ResolveJoinKeyCol(probe_table->cols[ks.probe_col_idx], probe_rows, ndf, device_id,
                                pins, owned_mats, p_sview, ak_h.equi_p[k]);
        if (rrc != TENZZA_JOIN_OK) return rrc;
        ak_h.equi_ndf[k] = ndf;
        sort_cols[num_sort_cols++] = b_sview;
    }

    TenzzaColumnView asof_b_sview{};
    TenzzaColumnView asof_p_sview{};
    int32_t arc = ResolveJoinKeyCol(build_table->cols[plan->build_asof_col_idx], build_rows, 0u,
                                    device_id, pins, owned_mats, asof_b_sview, ak_h.asof_b);
    if (arc != TENZZA_JOIN_OK) return arc;
    arc = ResolveJoinKeyCol(probe_table->cols[plan->probe_asof_col_idx], probe_rows, 0u, device_id,
                            pins, owned_mats, asof_p_sview, ak_h.asof_p);
    if (arc != TENZZA_JOIN_OK) return arc;
    sort_cols[num_sort_cols++] = asof_b_sview;

    ScopedDevBuf d_ak_buf(device_id);
    if (!d_ak_buf.Alloc(sizeof(AsofKeysDev))) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    if (tenzza_memcpy_h2d(d_ak_buf.ptr, &ak_h, sizeof(AsofKeysDev), device_id) != TENZZA_PRIM_OK) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }

    // Filter out build rows with NULL ASOF key or NULL strict equi keys, then sort build partition.
    ScopedDevBuf d_build_valid_bits(device_id);
    ScopedDevBuf d_sbr(device_id);
    if (!d_build_valid_bits.Alloc(NumBitmaskWords(build_rows) * sizeof(uint64_t)) ||
        !d_sbr.Alloc(build_rows * sizeof(uint32_t))) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }
    BuildAsofValidMaskKernel<<<GridBlocksFor(build_rows), kBlockThreads, 0, nullptr>>>(
        d_ak_buf.As<AsofKeysDev>(), build_rows, d_build_valid_bits.As<uint64_t>());
    if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    int32_t wrc = SyncDefaultCooperative();
    if (wrc != TENZZA_JOIN_OK) return wrc;

    TenzzaTableDesc sort_tbl{};
    sort_tbl.num_cols = num_sort_cols;
    sort_tbl.row_count = build_rows;
    sort_tbl.cols = sort_cols;

    TenzzaSortKeySpec skeys[TENZZA_SORT_MAX_KEYS]{};
    for (uint32_t c = 0u; c < num_sort_cols; ++c) {
        skeys[c].col_idx = c;
        skeys[c].order_flags = TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST;
    }
    TenzzaSortPlanDesc splan{};
    splan.num_keys = num_sort_cols;
    splan.stable_tiebreak = 1u;
    splan.keys = skeys;

    uint64_t n_vb_u64 = 0ULL;
    const int32_t src = tenzza_sort_multi_key_filtered(
        &sort_tbl, &splan, d_build_valid_bits.As<uint64_t>(), d_sbr.As<uint32_t>(), &n_vb_u64,
        device_id);
    if (src == TENZZA_ERR_CANCELLED) return TENZZA_ERR_CANCELLED;
    if (src == TENZZA_SORT_ERR_NON_BINARY_COLLATION) return TENZZA_JOIN_ERR_NON_BINARY_COLLATION;
    if (src == TENZZA_SORT_ERR_DEVICE_ALLOC) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    if (src == TENZZA_SORT_ERR_UNSUPPORTED) return TENZZA_JOIN_ERR_UNSUPPORTED;
    if (src != TENZZA_SORT_OK) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;

    const bool is_left_all = (plan->join_kind == TENZZA_JOIN_LEFT || plan->join_kind == TENZZA_JOIN_FULL);
    const bool is_mark = (plan->join_kind == TENZZA_JOIN_MARK);
    const bool is_semi = (plan->join_kind == TENZZA_JOIN_SEMI);
    const bool is_anti = (plan->join_kind == TENZZA_JOIN_ANTI);
    const bool need_build_matched =
        (plan->join_kind == TENZZA_JOIN_RIGHT || plan->join_kind == TENZZA_JOIN_FULL);
    const bool need_probe_compact = (!is_left_all && !is_mark);
    if (plan->join_kind == TENZZA_JOIN_LEFT) {
        result_inout->executed_variant = TENZZA_JOIN_VARIANT_J8_ASOF;
        result_inout->max_chain_len_observed = 0u;
        result_inout->bloom_pruned_rows = 0ULL;
        result_inout->out_match_count = probe_rows;
        if (probe_rows > effective_cap) return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
        if (!result_inout->d_probe_row_ids_out || !result_inout->d_build_row_ids_out) {
            return TENZZA_JOIN_ERR_INVALID_ARG;
        }
    }

    const volatile uint32_t *d_abort_flag = tenzza::runtime::GetActiveThreadCancelFlag();
    const bool mat_asof = (n_vb_u64 > 0ULL && CanMaterializeContigU64Key(ak_h.asof_b, 0u));
    const bool mat_aeq0 = (n_vb_u64 > 0ULL && ak_h.num_equi == 1u &&
                           CanMaterializeContigU64Key(ak_h.equi_b[0], ak_h.equi_ndf[0]));
    size_t asof_sel_tb = 0u;
    if (need_probe_compact || need_build_matched) {
        size_t tb_p = 0u, tb_b = 0u;
        if (need_probe_compact &&
            HipFail(tenzza::runtime::prim::SelectFlagged(
                nullptr, tb_p, RowU32Iter(0u), static_cast<const uint8_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr),
                static_cast<size_t>(probe_rows), nullptr))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        if (need_build_matched &&
            HipFail(tenzza::runtime::prim::SelectFlagged(
                nullptr, tb_b, RowU32Iter(0u), static_cast<const uint8_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr),
                static_cast<size_t>(build_rows), nullptr))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        asof_sel_tb = std::max(tb_p, tb_b);
    }
    const size_t asof_tb_alloc = AlignUpArena(asof_sel_tb ? asof_sel_tb : kArenaAlign);
    size_t asof_need = kArenaAlign * 5u + asof_tb_alloc;
    if ((mat_asof && !AddArenaRegion(asof_need, static_cast<size_t>(n_vb_u64), sizeof(uint64_t))) ||
        (mat_aeq0 && !AddArenaRegion(asof_need, static_cast<size_t>(n_vb_u64), sizeof(uint64_t))) ||
        !AddArenaRegion(asof_need, static_cast<size_t>(probe_rows), sizeof(int32_t)) ||
        (need_probe_compact &&
         (!AddArenaRegion(asof_need, static_cast<size_t>(probe_rows), 1u) ||
          !AddArenaRegion(asof_need, static_cast<size_t>(probe_rows), sizeof(uint32_t)))) ||
        (need_build_matched &&
         (!AddArenaRegion(asof_need, static_cast<size_t>(build_rows), 1u) ||
          !AddArenaRegion(asof_need, static_cast<size_t>(build_rows), 1u) ||
          !AddArenaRegion(asof_need, static_cast<size_t>(build_rows), sizeof(uint32_t)))) ||
        !AddArenaRegion(asof_need, 2u, sizeof(uint32_t))) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }

    tenzza::runtime::DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(ArenaLaneFor(asof_need), asof_need, device_id);
    if (!sc || !sc.Ensure(asof_need, kArenaAlign, device_id)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    hipStream_t st = sc.stream();
    tenzza::runtime::StreamSyncGuard guard(st);
    if (!fence.Wait(st, device_id)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    guard.dirty = true;

    ArenaBump ba(sc.d_base(), sc.d_cap());
    uint64_t *d_sorted_asof = mat_asof ? ba.Alloc<uint64_t>(static_cast<size_t>(n_vb_u64)) : nullptr;
    uint64_t *d_sorted_aeq0 = mat_aeq0 ? ba.Alloc<uint64_t>(static_cast<size_t>(n_vb_u64)) : nullptr;
    auto *d_probe_match_b = ba.Alloc<int32_t>(static_cast<size_t>(probe_rows));
    uint8_t *d_probe_keep = need_probe_compact ? ba.Alloc<uint8_t>(static_cast<size_t>(probe_rows)) : nullptr;
    uint32_t *d_sel_p = need_probe_compact ? ba.Alloc<uint32_t>(static_cast<size_t>(probe_rows)) : nullptr;
    uint8_t *d_build_matched = need_build_matched ? ba.Alloc<uint8_t>(static_cast<size_t>(build_rows)) : nullptr;
    uint8_t *d_unm_flags = need_build_matched ? ba.Alloc<uint8_t>(static_cast<size_t>(build_rows)) : nullptr;
    uint32_t *d_unm_b = need_build_matched ? ba.Alloc<uint32_t>(static_cast<size_t>(build_rows)) : nullptr;
    auto *d_cnts = ba.Alloc<uint32_t>(2u);
    void *d_prim_temp = ba.AllocBytes(asof_tb_alloc);
    if ((mat_asof && !d_sorted_asof) || (mat_aeq0 && !d_sorted_aeq0) || !d_probe_match_b ||
        (need_probe_compact && (!d_probe_keep || !d_sel_p)) ||
        (need_build_matched && (!d_build_matched || !d_unm_flags || !d_unm_b)) ||
        !d_cnts || !d_prim_temp) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_cnts, 0, sizeof(uint32_t) * 2u, st)) ||
        (need_build_matched &&
         HipFail(hipMemsetAsync(d_build_matched, 0, static_cast<size_t>(build_rows), st)))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }

    SortedContigKeysDev akeys{};
    akeys.range = d_sorted_asof;
    akeys.equi[0] = d_sorted_aeq0;
    if (mat_asof || mat_aeq0) {
        MaterializeSortedAsofKeysKernel<<<GridBlocksFor(n_vb_u64), kBlockThreads, 0, st>>>(
            d_ak_buf.As<AsofKeysDev>(), d_sbr.As<uint32_t>(), static_cast<uint32_t>(n_vb_u64),
            d_sorted_asof, d_sorted_aeq0);
        if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }

    AsofProbeKernel<<<GridBlocksFor(probe_rows), kBlockThreads, 0, st>>>(
        d_ak_buf.As<AsofKeysDev>(), akeys, d_sbr.As<uint32_t>(), static_cast<uint32_t>(n_vb_u64),
        probe_rows, plan->join_kind, d_probe_match_b, d_probe_keep, d_build_matched, d_abort_flag);
    if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;

    result_inout->executed_variant = TENZZA_JOIN_VARIANT_J8_ASOF;
    result_inout->max_chain_len_observed = 0u;
    result_inout->bloom_pruned_rows = 0ULL;

    if (is_mark) {
        if (!result_inout->d_mark_values_out) return TENZZA_JOIN_ERR_INVALID_ARG;
        ScatterAsofMarkKernel<<<GridBlocksFor(probe_rows), kBlockThreads, 0, st>>>(
            d_probe_match_b, probe_rows, result_inout->d_mark_values_out,
            result_inout->d_mark_valid_bits_out);
        if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        wrc = WaitStreamCooperativeOn(st);
        guard.dirty = (wrc != TENZZA_JOIN_OK);
        if (wrc != TENZZA_JOIN_OK) return wrc;
        result_inout->out_match_count = probe_rows;
        return TENZZA_JOIN_OK;
    }

    if (need_probe_compact) {
        size_t exec_tb = asof_tb_alloc;
        if (HipFail(tenzza::runtime::prim::SelectFlagged(
                d_prim_temp, exec_tb, RowU32Iter(0u), d_probe_keep, d_sel_p, d_cnts,
                static_cast<size_t>(probe_rows), st))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
    }
    if (need_build_matched) {
        InvertU8FlagsKernel<<<GridBlocksFor(build_rows), kBlockThreads, 0, st>>>(
            d_build_matched, build_rows, d_unm_flags);
        size_t exec_tb = asof_tb_alloc;
        if (HipFail(hipGetLastError()) ||
            HipFail(tenzza::runtime::prim::SelectFlagged(
                d_prim_temp, exec_tb, RowU32Iter(0u), d_unm_flags, d_unm_b, d_cnts + 1u,
                static_cast<size_t>(build_rows), st))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
    }

    uint64_t total_probe_out = probe_rows;
    uint64_t total_unm_b = 0ULL;
    bool stream_synced = false;
    if (need_probe_compact || need_build_matched) {
        auto *h_cnts = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipMemcpyAsync(h_cnts, d_cnts, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost, st))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        wrc = WaitStreamCooperativeOn(st);
        if (wrc != TENZZA_JOIN_OK) return wrc;
        stream_synced = true;
        if (need_probe_compact) total_probe_out = static_cast<uint64_t>(h_cnts[0]);
        if (need_build_matched) total_unm_b = static_cast<uint64_t>(h_cnts[1]);
    }

    const uint64_t total_out = total_probe_out + total_unm_b;
    result_inout->out_match_count = total_out;
    if (total_out == 0ULL) {
        if (stream_synced) guard.dirty = false;
        return TENZZA_JOIN_OK;
    }
    if (total_out > effective_cap) {
        if (stream_synced) guard.dirty = false;
        return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
    }
    if (!result_inout->d_probe_row_ids_out) {
        if (stream_synced) guard.dirty = false;
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    if (!is_semi && !is_anti && !result_inout->d_build_row_ids_out) {
        if (stream_synced) guard.dirty = false;
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }

    if (total_probe_out > 0ULL) {
        if (is_left_all) {
            ScatterAsofLeftAllKernel<<<GridBlocksFor(probe_rows), kBlockThreads, 0, st>>>(
                d_probe_match_b, probe_rows, result_inout->d_probe_row_ids_out,
                result_inout->d_build_row_ids_out);
        } else {
            ScatterProbeOnlyOrFirstBKernel<<<GridBlocksFor(total_probe_out), kBlockThreads, 0, st>>>(
                d_sel_p, total_probe_out, 0ULL, is_anti ? nullptr : d_probe_match_b,
                result_inout->d_probe_row_ids_out, result_inout->d_build_row_ids_out);
        }
        if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    if (total_unm_b > 0ULL) {
        ScatterUnmatchedBuildIdsKernel<<<GridBlocksFor(total_unm_b), kBlockThreads, 0, st>>>(
            d_unm_b, total_unm_b, total_probe_out, result_inout->d_probe_row_ids_out,
            result_inout->d_build_row_ids_out);
        if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    wrc = WaitStreamCooperativeOn(st);
    guard.dirty = (wrc != TENZZA_JOIN_OK);
    return wrc;
}
