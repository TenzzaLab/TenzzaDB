// SPDX-License-Identifier: Apache-2.0
// Budget-bounded load-balanced Merge-Path 1:N join expansion:
//   - tenzza_join_skew_expand_eval (frozen C ABI)
//   - LaunchSkewExpandSlice / LaunchSkewExpandSliceMapped (CTA-tiled Merge-Path)
//   - ExecuteCoreJ2SkewMergePath (J2 live-skew Count-First + Merge-Path driver)
//   - ExecuteJ3PartSkewMergePath (J3 per-partition live-skew Merge-Path driver)
// Zero warp divergence / zero single-thread stall even under 1:50K-1:100K fan-out.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe; zero CUB/rocPRIM headers).

#include "ops/join/join_skew_expand.hpp"
#include "ops/join/join_probe_internal.hpp"
#include "runtime/prim_compat.hpp"
#include "runtime/stream_scoped_buf.hpp"

#include <algorithm>
#include <limits>

namespace tenzza::join::skew_expand {
namespace {

using tenzza::join::codec::BloomBlockTest;
using tenzza::join::codec::HashMultiKeyRow;
using tenzza::join::codec::JoinHashSlot16;
using tenzza::join::codec::JoinKeyColumnDevice;
using tenzza::join::codec::RowIsValid;
using tenzza::join::codec::VerifyJoinRowPairExact;
using tenzza::join::core::BlockExclScan256Reserve;
using tenzza::join::core::BlockReduceSum256U64;
using tenzza::join::core::BloomPass;
using tenzza::join::core::CheckCandidate;
using tenzza::join::core::CoreProbeParams;
using tenzza::join::core::EncodeInlineKeyTag;
using tenzza::join::core::EvalResidual3Valued;
using tenzza::join::core::H2DAsync;
using tenzza::join::core::HashSingleFixedKey;
using tenzza::join::core::J3ChainSlot8;
using tenzza::join::core::J3HashKey32;
using tenzza::join::core::J3PartEntry;
using tenzza::join::core::J3WavePartDesc;
using tenzza::join::core::JoinBlockScanSmem;
using tenzza::join::core::JoinFixedKeyView;
using tenzza::join::core::kEmptyRowId;
using tenzza::join::core::LoadCanonicalFixedKey64Fast;
using tenzza::join::core::MakeJoinFixedKeyView;
using tenzza::join::core::MatchJoinKeyTail;
using tenzza::join::core::ReadCanonicalFixedKey64Fast;
using tenzza::join::core::U64;
using tenzza::join::core::VerifyJoinRowPairExactCold;
using tenzza::join::core::ZeroAsync;

inline bool HipFail(hipError_t err) {
    if (err == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline int32_t ValidateDevice(int32_t device_id) {
    int count = 0;
    if (HipFail(hipGetDeviceCount(&count)) || count <= 0 || device_id < 0 || device_id >= count ||
        HipFail(hipSetDevice(device_id))) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    return TENZZA_JOIN_OK;
}

__device__ __forceinline__ uint64_t UpperBoundU64(const uint64_t *__restrict__ arr,
                                                  uint64_t n,
                                                  uint64_t target) {
    uint64_t lo = 0ULL;
    uint64_t hi = n;
    while (lo < hi) {
        const uint64_t mid = lo + ((hi - lo) >> 1u);
        if (arr[mid] <= target) {
            lo = mid + 1ULL;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__global__ void WidenU32ToU64Kernel(const uint32_t *__restrict__ d_src,
                                    uint64_t n,
                                    uint64_t *__restrict__ d_dst) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride) {
        d_dst[i] = static_cast<uint64_t>(d_src[i]);
    }
}

__global__ void ReduceMaxU32Kernel(const uint32_t *__restrict__ d_src,
                                   uint64_t n,
                                   uint32_t *__restrict__ d_max_out) {
    __shared__ uint32_t s_max[kBlockThreads];
    uint32_t local = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride) {
        const uint32_t v = d_src[i];
        if (v > local) local = v;
    }
    const uint32_t tid = threadIdx.x;
    s_max[tid] = local;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s && s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_max[0] > 0u) atomicMax(d_max_out, s_max[0]);
}

// CTA-tiled load-balanced Merge-Path 1:N join expansion kernel.
// Each CTA owns a contiguous tile of `kMergePathTileItems` output pairs:
//   - Heavy skew fast path (p_beg == p_end): 0 binary searches, pure coalesced HBM streaming.
//   - Mixed SMEM path (span <= kMergePathSmemOffsCap): cooperative SMEM load + SMEM binary search.
//   - Wide fallback path: bounded binary search over [p_beg, p_end].
template <bool kMappedProbe>
__global__ void SkewExpandSliceKernel(const uint64_t *__restrict__ d_match_offsets,
                                      const int32_t *__restrict__ d_build_row_ids_by_slot,
                                      const uint32_t *__restrict__ d_probe_start_slots,
                                      const J3PartEntry *__restrict__ d_j3_p_entries,
                                      uint64_t num_probe_rows,
                                      uint64_t slice_offset,
                                      uint64_t slice_count,
                                      int32_t *__restrict__ d_out_probe_ids,
                                      int32_t *__restrict__ d_out_build_ids,
                                      const volatile uint32_t *d_abort_flag) {
    __shared__ uint64_t s_offs[kMergePathSmemOffsCap];
    __shared__ uint64_t s_p_beg;
    __shared__ uint64_t s_p_end;
    __shared__ uint64_t s_base_off;
    __shared__ uint32_t s_start_slot;
    __shared__ int32_t s_probe_id;
    __shared__ uint32_t s_cancel;

    const uint32_t tid = threadIdx.x;
    const uint64_t tile_stride = static_cast<uint64_t>(gridDim.x) * kMergePathTileItems;
    uint32_t tile_iter = 0u;

    for (uint64_t tile_local = static_cast<uint64_t>(blockIdx.x) * kMergePathTileItems;
         tile_local < slice_count; tile_local += tile_stride, ++tile_iter) {
        if (d_abort_flag != nullptr && (tile_iter & 63u) == 0u) {
            if (tid == 0u) {
                s_cancel = tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag) ? 1u : 0u;
            }
            __syncthreads();
            if (s_cancel != 0u) return;
        }

        const uint64_t rem = slice_count - tile_local;
        const uint32_t tile_n =
            (rem < kMergePathTileItems) ? static_cast<uint32_t>(rem) : kMergePathTileItems;
        const uint64_t tile_beg = slice_offset + tile_local;
        const uint64_t tile_end = tile_beg + tile_n;

        if (tid == 0u) {
            const uint64_t ub0 = UpperBoundU64(d_match_offsets, num_probe_rows, tile_beg);
            const uint64_t pb = (ub0 > 0ULL) ? (ub0 - 1ULL) : 0ULL;
            s_p_beg = pb;
            s_base_off = d_match_offsets[pb];
            s_start_slot = d_probe_start_slots[pb];
            s_probe_id = kMappedProbe ? static_cast<int32_t>(d_j3_p_entries[pb].row_id)
                                      : static_cast<int32_t>(pb);
        }
        if (tid == 1u) {
            const uint64_t ub1 = UpperBoundU64(d_match_offsets, num_probe_rows, tile_end - 1ULL);
            s_p_end = (ub1 > 0ULL) ? (ub1 - 1ULL) : 0ULL;
        }
        __syncthreads();

        const uint64_t p_beg = s_p_beg;
        const uint64_t p_end = s_p_end;
        if (p_beg == p_end) {
            const uint64_t base_off = s_base_off;
            const uint32_t start_slot = s_start_slot;
            const int32_t pid = s_probe_id;
            const bool is_null_slot =
                (start_slot == kNullSlotSentinel || d_build_row_ids_by_slot == nullptr);
            for (uint32_t i = tid; i < tile_n; i += kBlockThreads) {
                const uint64_t out_pos = tile_local + i;
                d_out_probe_ids[out_pos] = pid;
                if (is_null_slot) {
                    d_out_build_ids[out_pos] = -1;
                } else {
                    const uint64_t local_k = (tile_beg + i) - base_off;
                    d_out_build_ids[out_pos] =
                        d_build_row_ids_by_slot[static_cast<uint64_t>(start_slot) + local_k];
                }
            }
        } else {
            const uint64_t span = p_end - p_beg + 1ULL;
            if (span <= kMergePathSmemOffsCap) {
                for (uint32_t j = tid; j < static_cast<uint32_t>(span); j += kBlockThreads) {
                    s_offs[j] = d_match_offsets[p_beg + j];
                }
                __syncthreads();
                for (uint32_t i = tid; i < tile_n; i += kBlockThreads) {
                    const uint64_t out_idx = tile_beg + i;
                    const uint64_t ub = UpperBoundU64(s_offs, span, out_idx);
                    const uint64_t loc_p = (ub > 0ULL) ? (ub - 1ULL) : 0ULL;
                    const uint64_t probe_idx = p_beg + loc_p;
                    const uint64_t local_k = out_idx - s_offs[loc_p];
                    const uint32_t start_slot = d_probe_start_slots[probe_idx];
                    const uint64_t out_pos = tile_local + i;
                    d_out_probe_ids[out_pos] =
                        kMappedProbe ? static_cast<int32_t>(d_j3_p_entries[probe_idx].row_id)
                                     : static_cast<int32_t>(probe_idx);
                    if (start_slot == kNullSlotSentinel || d_build_row_ids_by_slot == nullptr) {
                        d_out_build_ids[out_pos] = -1;
                    } else {
                        d_out_build_ids[out_pos] =
                            d_build_row_ids_by_slot[static_cast<uint64_t>(start_slot) + local_k];
                    }
                }
            } else {
                for (uint32_t i = tid; i < tile_n; i += kBlockThreads) {
                    const uint64_t out_idx = tile_beg + i;
                    const uint64_t ub = UpperBoundU64(d_match_offsets + p_beg, span, out_idx);
                    const uint64_t loc_p = (ub > 0ULL) ? (ub - 1ULL) : 0ULL;
                    const uint64_t probe_idx = p_beg + loc_p;
                    const uint64_t local_k = out_idx - d_match_offsets[probe_idx];
                    const uint32_t start_slot = d_probe_start_slots[probe_idx];
                    const uint64_t out_pos = tile_local + i;
                    d_out_probe_ids[out_pos] =
                        kMappedProbe ? static_cast<int32_t>(d_j3_p_entries[probe_idx].row_id)
                                     : static_cast<int32_t>(probe_idx);
                    if (start_slot == kNullSlotSentinel || d_build_row_ids_by_slot == nullptr) {
                        d_out_build_ids[out_pos] = -1;
                    } else {
                        d_out_build_ids[out_pos] =
                            d_build_row_ids_by_slot[static_cast<uint64_t>(start_slot) + local_k];
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// J2 Skew Merge-Path Helpers & Kernels
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint64_t LookupJ2SlotPos(const JoinHashSlot16 *__restrict__ sl,
                                                    uint64_t mask,
                                                    uint8_t inline_mode,
                                                    uint64_t k0,
                                                    uint64_t h) {
    if (inline_mode == 2u && k0 == 0ULL) {
        const uint64_t side = mask + 1ULL;
        return (sl[side].build_row_id != kEmptyRowId) ? side : static_cast<uint64_t>(kNullSlotSentinel);
    }
    const uint64_t tag = (inline_mode == 0u) ? h : EncodeInlineKeyTag(inline_mode, k0);
    for (uint64_t pos = h & mask;; pos = (pos + 1ULL) & mask) {
        const JoinHashSlot16 s = sl[pos];
        if (s.hash64 == 0ULL) return static_cast<uint64_t>(kNullSlotSentinel);
        if (s.hash64 == tag) return pos;
    }
}

__global__ void J2CsrCountKernel(CoreProbeParams pm,
                                 JoinFixedKeyView bkey0,
                                 uint32_t *__restrict__ d_build_slot,
                                 uint32_t *__restrict__ d_slot_cnt,
                                 uint32_t *__restrict__ d_any_coll) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t b = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         b < pm.build_rows; b += stride) {
        bool nr = false;
        uint64_t k0 = 0ULL;
        uint64_t h = 0ULL;
        if (pm.inline_key_mode != 0u) {
            k0 = ReadCanonicalFixedKey64Fast(bkey0, b, nr);
            if (!nr) h = HashSingleFixedKey(k0);
        } else {
            h = HashMultiKeyRow(pm.bkeys, pm.nk, pm.ndf_mask, b, nr);
        }
        if (nr) {
            d_build_slot[b] = kNullSlotSentinel;
            continue;
        }
        const uint64_t pos = LookupJ2SlotPos(pm.slots, pm.cap_mask, pm.inline_key_mode, k0, h);
        if (pos == static_cast<uint64_t>(kNullSlotSentinel)) {
            d_build_slot[b] = kNullSlotSentinel;
            continue;
        }
        d_build_slot[b] = static_cast<uint32_t>(pos);
        atomicAdd(&d_slot_cnt[pos], 1u);
        if (pm.inline_key_mode == 0u) {
            const uint32_t rep = pm.slots[pos].build_row_id;
            if (rep != static_cast<uint32_t>(b) &&
                !VerifyJoinRowPairExact(pm.bkeys, rep, pm.bkeys, b, pm.nk, pm.ndf_mask)) {
                atomicOr(d_any_coll, 1u);
            }
        }
    }
}

__global__ void J2CsrScatterKernel(const uint32_t *__restrict__ d_build_slot,
                                   const uint32_t *__restrict__ d_slot_off,
                                   uint32_t *__restrict__ d_slot_cur,
                                   uint64_t brows,
                                   int32_t *__restrict__ d_csr_brows) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t b = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; b < brows;
         b += stride) {
        const uint32_t pos = d_build_slot[b];
        if (pos == kNullSlotSentinel) continue;
        const uint32_t dst = d_slot_off[pos] + atomicAdd(&d_slot_cur[pos], 1u);
        d_csr_brows[dst] = static_cast<int32_t>(b);
    }
}

template <bool kPureEqui>
__global__ void J2SkewProbeCountKernel(CoreProbeParams pm,
                                       JoinFixedKeyView pkey0,
                                       const uint32_t *__restrict__ d_slot_cnt,
                                       const uint32_t *__restrict__ d_slot_off,
                                       uint32_t *__restrict__ d_slot_hit_bits,
                                       uint64_t *__restrict__ d_counts,
                                       uint32_t *__restrict__ d_start_slots) {
    __shared__ uint64_t s_pruned[kBlockThreads];
    const bool emit_unm =
        (pm.join_kind == TENZZA_JOIN_LEFT || pm.join_kind == TENZZA_JOIN_FULL);
    const bool bloom_zm_signed =
        pm.bloom.enabled && pm.bloom.has_zonemap && pm.inline_key_mode != 0u &&
        (pkey0.dtype == TENZZA_DTYPE_I8 || pkey0.dtype == TENZZA_DTYPE_I16 ||
         pkey0.dtype == TENZZA_DTYPE_I32 || pkey0.dtype == TENZZA_DTYPE_I64);
    uint64_t my_pruned = 0ULL;

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t p = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         p < pm.probe_rows; p += stride) {
        if (pm.probe_fmask != nullptr && !RowIsValid(pm.probe_fmask, p)) {
            d_counts[p] = 0ULL;
            d_start_slots[p] = kNullSlotSentinel;
            continue;
        }
        bool nr = false;
        uint64_t k0 = 0ULL;
        uint64_t ph = 0ULL;
        if (pm.inline_key_mode != 0u) {
            k0 = ReadCanonicalFixedKey64Fast(pkey0, p, nr);
            if (!nr) ph = HashSingleFixedKey(k0);
        } else {
            ph = HashMultiKeyRow(pm.pkeys, pm.nk, pm.ndf_mask, p, nr);
        }
        uint64_t pos = static_cast<uint64_t>(kNullSlotSentinel);
        if (!nr && pm.build_rows > 0ULL) {
            bool bpass = true;
            if (pm.bloom.enabled) {
                if (pm.inline_key_mode != 0u) {
                    const bool fail =
                        (pm.bloom.has_zonemap && pm.bloom.build_row_count == 0ULL) ||
                        (bloom_zm_signed && (static_cast<int64_t>(k0) < pm.bloom.min_i64 ||
                                             static_cast<int64_t>(k0) > pm.bloom.max_i64)) ||
                        (pm.bloom.d_words && pm.bloom.num_blocks > 0ULL &&
                         !BloomBlockTest(pm.bloom.d_words, pm.bloom.num_blocks, ph));
                    bpass = !fail;
                } else {
                    bpass = BloomPass(pm.bloom, pm.pkeys, pm.nk, p, ph);
                }
            }
            if (!bpass) {
                ++my_pruned;
            } else {
                pos = LookupJ2SlotPos(pm.slots, pm.cap_mask, pm.inline_key_mode, k0, ph);
                if constexpr (kPureEqui) {
                    if (pos != static_cast<uint64_t>(kNullSlotSentinel) &&
                        pm.inline_key_mode == 0u) {
                        const uint32_t rep = pm.slots[pos].build_row_id;
                        if (!VerifyJoinRowPairExact(pm.bkeys, rep, pm.pkeys, p, pm.nk,
                                                    pm.ndf_mask)) {
                            pos = static_cast<uint64_t>(kNullSlotSentinel);
                        }
                    }
                }
            }
        }
        if (pos != static_cast<uint64_t>(kNullSlotSentinel)) {
            const uint32_t cnt = d_slot_cnt[pos];
            d_counts[p] = static_cast<uint64_t>(cnt);
            d_start_slots[p] = (cnt > 0u) ? d_slot_off[pos] : kNullSlotSentinel;
            if constexpr (kPureEqui) {
                if (d_slot_hit_bits != nullptr && cnt > 0u) {
                    const uint32_t wi = static_cast<uint32_t>(pos >> 5u);
                    const uint32_t bit = 1u << static_cast<uint32_t>(pos & 31u);
                    if ((d_slot_hit_bits[wi] & bit) == 0u) atomicOr(&d_slot_hit_bits[wi], bit);
                }
            }
        } else {
            d_counts[p] = (kPureEqui && emit_unm) ? 1ULL : 0ULL;
            d_start_slots[p] = kNullSlotSentinel;
        }
    }
    if (pm.bloom.enabled && pm.bloom_pruned != nullptr) {
        const uint64_t bp = BlockReduceSum256U64(my_pruned, s_pruned);
        if (threadIdx.x == 0u && bp > 0ULL) atomicAdd(pm.bloom_pruned, static_cast<U64>(bp));
    }
}

__global__ void MarkBuildMatchedFromSlotHitsKernel(const uint32_t *__restrict__ d_build_slot,
                                                   const uint32_t *__restrict__ d_slot_hit_bits,
                                                   uint64_t brows,
                                                   uint32_t *__restrict__ d_bmatched_bits) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t b = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; b < brows;
         b += stride) {
        const uint32_t pos = d_build_slot[b];
        if (pos == kNullSlotSentinel) continue;
        if (((d_slot_hit_bits[pos >> 5u] >> (pos & 31u)) & 1u) != 0u) {
            atomicOr(&d_bmatched_bits[b >> 5u], 1u << static_cast<uint32_t>(b & 31u));
        }
    }
}

__global__ void CountUnmatchedBuildBitsKernel(const uint32_t *__restrict__ d_bmatched_bits,
                                              uint64_t brows,
                                              U64 *__restrict__ d_unm_cnt) {
    __shared__ uint64_t s_sum[kBlockThreads];
    const uint64_t words = (brows + 31ULL) >> 5u;
    uint64_t my_unm = 0ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; w < words;
         w += stride) {
        uint32_t inv = ~d_bmatched_bits[w];
        if ((w + 1ULL) == words && (brows & 31ULL) != 0ULL) {
            inv &= (1u << static_cast<uint32_t>(brows & 31ULL)) - 1u;
        }
        my_unm += static_cast<uint64_t>(__popc(inv));
    }
    const uint64_t tot = BlockReduceSum256U64(my_unm, s_sum);
    if (threadIdx.x == 0u && tot > 0ULL) atomicAdd(d_unm_cnt, static_cast<U64>(tot));
}

// CTA-tiled Merge-Path Candidate Filter-Emit kernel for J2 with residual / tail / collision.
__global__ void J2SkewCandidateMergePathKernel(CoreProbeParams pm,
                                               JoinFixedKeyView bkey0,
                                               JoinFixedKeyView pkey0,
                                               bool single_fixed,
                                               const uint64_t *__restrict__ d_cand_offsets,
                                               const int32_t *__restrict__ d_csr_brows,
                                               const uint32_t *__restrict__ d_probe_start_slots,
                                               uint64_t total_cands,
                                               uint32_t *__restrict__ d_pmatched_bits) {
    __shared__ uint64_t s_offs[kMergePathSmemOffsCap];
    __shared__ uint64_t s_p_beg;
    __shared__ uint64_t s_p_end;
    __shared__ uint64_t s_base_off;
    __shared__ uint32_t s_start_slot;
    __shared__ uint32_t s_cancel;
    __shared__ JoinBlockScanSmem s_scan;

    const uint32_t tid = threadIdx.x;
    const uint64_t tile_stride = static_cast<uint64_t>(gridDim.x) * kMergePathTileItems;
    uint32_t tile_iter = 0u;

    for (uint64_t tile_beg = static_cast<uint64_t>(blockIdx.x) * kMergePathTileItems;
         tile_beg < total_cands; tile_beg += tile_stride, ++tile_iter) {
        if (pm.d_abort_flag != nullptr && (tile_iter & 63u) == 0u) {
            if (tid == 0u) {
                s_cancel = tenzza::runtime::DeviceCancelFlagTripped(pm.d_abort_flag) ? 1u : 0u;
            }
            __syncthreads();
            if (s_cancel != 0u) return;
        }
        const uint64_t rem = total_cands - tile_beg;
        const uint32_t tile_n =
            (rem < kMergePathTileItems) ? static_cast<uint32_t>(rem) : kMergePathTileItems;

        if (tid == 0u) {
            const uint64_t ub0 = UpperBoundU64(d_cand_offsets, pm.probe_rows, tile_beg);
            const uint64_t pb = (ub0 > 0ULL) ? (ub0 - 1ULL) : 0ULL;
            s_p_beg = pb;
            s_base_off = d_cand_offsets[pb];
            s_start_slot = d_probe_start_slots[pb];
        }
        if (tid == 1u) {
            const uint64_t ub1 =
                UpperBoundU64(d_cand_offsets, pm.probe_rows, tile_beg + tile_n - 1ULL);
            s_p_end = (ub1 > 0ULL) ? (ub1 - 1ULL) : 0ULL;
        }
        __syncthreads();

        const uint64_t p_beg = s_p_beg;
        const uint64_t p_end = s_p_end;
        const uint64_t span = p_end - p_beg + 1ULL;
        const bool use_smem = (p_beg < p_end) && (span <= kMergePathSmemOffsCap);
        if (use_smem) {
            for (uint32_t j = tid; j < static_cast<uint32_t>(span); j += kBlockThreads) {
                s_offs[j] = d_cand_offsets[p_beg + j];
            }
            __syncthreads();
        }

        uint32_t sub_iter = 0u;
        for (uint32_t sub = 0u; sub < tile_n; sub += kBlockThreads, ++sub_iter) {
            uint32_t my_emit = 0u;
            int32_t out_p = -1;
            int32_t out_b = -1;
            const uint32_t i = sub + tid;
            if (i < tile_n) {
                const uint64_t cand_idx = tile_beg + i;
                uint64_t prow = p_beg;
                uint64_t local_k = 0ULL;
                uint32_t start_slot = s_start_slot;
                if (p_beg == p_end) {
                    local_k = cand_idx - s_base_off;
                } else if (use_smem) {
                    const uint64_t ub = UpperBoundU64(s_offs, span, cand_idx);
                    const uint64_t lp = (ub > 0ULL) ? (ub - 1ULL) : 0ULL;
                    prow = p_beg + lp;
                    local_k = cand_idx - s_offs[lp];
                    start_slot = d_probe_start_slots[prow];
                } else {
                    const uint64_t ub = UpperBoundU64(d_cand_offsets + p_beg, span, cand_idx);
                    const uint64_t lp = (ub > 0ULL) ? (ub - 1ULL) : 0ULL;
                    prow = p_beg + lp;
                    local_k = cand_idx - d_cand_offsets[prow];
                    start_slot = d_probe_start_slots[prow];
                }
                if (start_slot != kNullSlotSentinel) {
                    const uint32_t brow =
                        static_cast<uint32_t>(d_csr_brows[static_cast<uint64_t>(start_slot) + local_k]);
                    uint64_t pk0 = 0ULL;
                    if (single_fixed && pm.inline_key_mode == 0u) {
                        pk0 = LoadCanonicalFixedKey64Fast(pkey0, prow);
                    }
                    uint64_t bo = 0ULL;
                    const int rv = CheckCandidate<false>(pm, brow, 0ULL, prow, single_fixed, bkey0,
                                                         pk0, bo);
                    if (rv == 1) {
                        my_emit = 1u;
                        out_p = static_cast<int32_t>(prow);
                        out_b = static_cast<int32_t>(bo);
                        if (pm.bmatched_bits != nullptr) {
                            const uint32_t wi = static_cast<uint32_t>(bo >> 5u);
                            const uint32_t bit = 1u << static_cast<uint32_t>(bo & 31u);
                            if ((pm.bmatched_bits[wi] & bit) == 0u) {
                                atomicOr(&pm.bmatched_bits[wi], bit);
                            }
                        }
                        if (d_pmatched_bits != nullptr) {
                            const uint32_t wi = static_cast<uint32_t>(prow >> 5u);
                            const uint32_t bit = 1u << static_cast<uint32_t>(prow & 31u);
                            if ((d_pmatched_bits[wi] & bit) == 0u) {
                                atomicOr(&d_pmatched_bits[wi], bit);
                            }
                        }
                    }
                }
            }
            uint32_t bt = 0u, flags_unused = 0u;
            uint64_t base_out = 0ULL;
            const uint32_t mo = BlockExclScan256Reserve(my_emit, 0u, sub_iter & 1u, s_scan,
                                                        pm.write_pos, bt, flags_unused, base_out);
            if (my_emit != 0u && base_out + mo < pm.max_out_cap) {
                pm.p_out[base_out + mo] = out_p;
                if (pm.b_out) pm.b_out[base_out + mo] = out_b;
            }
        }
        __syncthreads();
    }
}

__global__ void EmitUnmatchedProbesKernel(CoreProbeParams pm,
                                          const uint32_t *__restrict__ d_pmatched_bits) {
    __shared__ JoinBlockScanSmem s_scan;
    const uint64_t alim = ((pm.probe_rows + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    uint32_t iter = 0u;
    for (uint64_t pb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; pb < alim;
         pb += static_cast<uint64_t>(gridDim.x) * kBlockThreads, ++iter) {
        const uint64_t p = pb + threadIdx.x;
        const bool active = (p < pm.probe_rows) &&
                            (pm.probe_fmask == nullptr || RowIsValid(pm.probe_fmask, p));
        const bool um =
            active && (((d_pmatched_bits[p >> 5u] >> static_cast<uint32_t>(p & 31u)) & 1u) == 0u);
        uint32_t bt = 0u, flags_unused = 0u;
        uint64_t base_out = 0ULL;
        const uint32_t mo = BlockExclScan256Reserve(um ? 1u : 0u, 0u, iter & 1u, s_scan,
                                                    pm.write_pos, bt, flags_unused, base_out);
        if (um && base_out + mo < pm.max_out_cap) {
            pm.p_out[base_out + mo] = static_cast<int32_t>(p);
            if (pm.b_out) pm.b_out[base_out + mo] = -1;
        }
    }
}

// ---------------------------------------------------------------------------
// J3 Per-Partition Skew Merge-Path Helpers & Kernels
// ---------------------------------------------------------------------------

template <uint8_t kKeyMode>
__device__ __forceinline__ uint32_t LookupJ3SlotPos(const J3ChainSlot8 *__restrict__ ht_chain,
                                                    uint32_t ht_mask,
                                                    uint32_t key_or_h32) {
    if constexpr (kKeyMode == 1u) {
        if (key_or_h32 == 0u) {
            const uint32_t side = ht_mask + 1u;
            return (ht_chain[side].head != kEmptyRowId) ? side : kNullSlotSentinel;
        }
        for (uint32_t pos = J3HashKey32(key_or_h32) & ht_mask;; pos = (pos + 1u) & ht_mask) {
            const J3ChainSlot8 sl = ht_chain[pos];
            if (sl.hash32 == 0u) return kNullSlotSentinel;
            if (sl.hash32 == key_or_h32) return pos;
        }
    } else {
        for (uint32_t pos = key_or_h32 & ht_mask;; pos = (pos + 1u) & ht_mask) {
            const J3ChainSlot8 sl = ht_chain[pos];
            if (sl.hash32 == 0u) return kNullSlotSentinel;
            if (sl.hash32 == key_or_h32) return pos;
        }
    }
}

template <uint8_t kKeyMode>
__global__ void J3CsrCountKernel(const J3PartEntry *__restrict__ b_part,
                                 const uint64_t *__restrict__ b_k64_part,
                                 uint32_t b_count,
                                 const J3ChainSlot8 *__restrict__ ht_chain,
                                 uint32_t ht_mask,
                                 CoreProbeParams pm,
                                 uint32_t *__restrict__ d_build_slot,
                                 uint32_t *__restrict__ d_slot_cnt,
                                 uint32_t *__restrict__ d_any_coll) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < b_count;
         i += stride) {
        const J3PartEntry be = b_part[i];
        const uint32_t pos = LookupJ3SlotPos<kKeyMode>(ht_chain, ht_mask, be.hash32);
        if (pos == kNullSlotSentinel) {
            d_build_slot[i] = kNullSlotSentinel;
            continue;
        }
        d_build_slot[i] = pos;
        atomicAdd(&d_slot_cnt[pos], 1u);
        if constexpr (kKeyMode != 1u) {
            const uint32_t rep_loc = ht_chain[pos].head;
            if (rep_loc != static_cast<uint32_t>(i)) {
                bool eq = true;
                if constexpr (kKeyMode == 2u) {
                    eq = (b_k64_part[rep_loc] == b_k64_part[i]);
                } else {
                    eq = VerifyJoinRowPairExact(pm.bkeys, b_part[rep_loc].row_id, pm.bkeys,
                                                be.row_id, pm.nk, pm.ndf_mask);
                }
                if (!eq) atomicOr(d_any_coll, 1u);
            }
        }
    }
}

__global__ void J3CsrScatterKernel(const J3PartEntry *__restrict__ b_part,
                                   const uint32_t *__restrict__ d_build_slot,
                                   const uint32_t *__restrict__ d_slot_off,
                                   uint32_t *__restrict__ d_slot_cur,
                                   uint32_t b_count,
                                   int32_t *__restrict__ d_csr_brows,
                                   uint32_t *__restrict__ d_csr_local_b) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < b_count;
         i += stride) {
        const uint32_t pos = d_build_slot[i];
        if (pos == kNullSlotSentinel) continue;
        const uint32_t dst = d_slot_off[pos] + atomicAdd(&d_slot_cur[pos], 1u);
        d_csr_brows[dst] = static_cast<int32_t>(b_part[i].row_id);
        if (d_csr_local_b != nullptr) d_csr_local_b[dst] = static_cast<uint32_t>(i);
    }
}

template <uint8_t kKeyMode, bool kPureEqui>
__global__ void J3SkewProbeCountKernel(const J3PartEntry *__restrict__ b_part,
                                       const uint64_t *__restrict__ b_k64_part,
                                       const J3PartEntry *__restrict__ p_part,
                                       const uint64_t *__restrict__ p_k64_part,
                                       uint32_t p_count,
                                       const J3ChainSlot8 *__restrict__ ht_chain,
                                       uint32_t ht_mask,
                                       CoreProbeParams pm,
                                       const uint32_t *__restrict__ d_slot_cnt,
                                       const uint32_t *__restrict__ d_slot_off,
                                       uint32_t *__restrict__ d_slot_hit_bits,
                                       uint64_t *__restrict__ d_counts,
                                       uint32_t *__restrict__ d_start_slots) {
    const bool emit_unm =
        (pm.join_kind == TENZZA_JOIN_LEFT || pm.join_kind == TENZZA_JOIN_FULL);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t li = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         li < p_count; li += stride) {
        const J3PartEntry pe = p_part[li];
        uint32_t pos = LookupJ3SlotPos<kKeyMode>(ht_chain, ht_mask, pe.hash32);
        if constexpr (kPureEqui && kKeyMode != 1u) {
            if (pos != kNullSlotSentinel) {
                const uint32_t rep_loc = ht_chain[pos].head;
                bool eq = true;
                if constexpr (kKeyMode == 2u) {
                    eq = (b_k64_part[rep_loc] == p_k64_part[li]);
                } else {
                    eq = VerifyJoinRowPairExact(pm.bkeys, b_part[rep_loc].row_id, pm.pkeys,
                                                pe.row_id, pm.nk, pm.ndf_mask);
                }
                if (!eq) pos = kNullSlotSentinel;
            }
        }
        if (pos != kNullSlotSentinel) {
            const uint32_t cnt = d_slot_cnt[pos];
            d_counts[li] = static_cast<uint64_t>(cnt);
            d_start_slots[li] = (cnt > 0u) ? d_slot_off[pos] : kNullSlotSentinel;
            if constexpr (kPureEqui) {
                if (d_slot_hit_bits != nullptr && cnt > 0u) {
                    const uint32_t wi = pos >> 5u;
                    const uint32_t bit = 1u << (pos & 31u);
                    if ((d_slot_hit_bits[wi] & bit) == 0u) atomicOr(&d_slot_hit_bits[wi], bit);
                }
            }
        } else {
            d_counts[li] = (kPureEqui && emit_unm) ? 1ULL : 0ULL;
            d_start_slots[li] = kNullSlotSentinel;
        }
    }
}

__global__ void MarkJ3BuildMatchedFromSlotHitsKernel(const J3PartEntry *__restrict__ b_part,
                                                     const uint32_t *__restrict__ d_build_slot,
                                                     const uint32_t *__restrict__ d_slot_hit_bits,
                                                     uint32_t b_count,
                                                     uint32_t *__restrict__ d_bmatched_bits) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < b_count;
         i += stride) {
        const uint32_t pos = d_build_slot[i];
        if (pos == kNullSlotSentinel) continue;
        if (((d_slot_hit_bits[pos >> 5u] >> (pos & 31u)) & 1u) != 0u) {
            const uint32_t brow = b_part[i].row_id;
            atomicOr(&d_bmatched_bits[brow >> 5u], 1u << (brow & 31u));
        }
    }
}

template <uint8_t kKeyMode>
__global__ void J3SkewCandidateMergePathKernel(CoreProbeParams pm,
                                               const uint64_t *__restrict__ b_k64_part,
                                               const J3PartEntry *__restrict__ p_part,
                                               const uint64_t *__restrict__ p_k64_part,
                                               uint32_t p_count,
                                               const uint64_t *__restrict__ d_cand_offsets,
                                               const int32_t *__restrict__ d_csr_brows,
                                               const uint32_t *__restrict__ d_csr_local_b,
                                               const uint32_t *__restrict__ d_probe_start_slots,
                                               uint64_t total_cands,
                                               uint32_t *__restrict__ d_pmatched_bits) {
    __shared__ uint64_t s_offs[kMergePathSmemOffsCap];
    __shared__ uint64_t s_p_beg;
    __shared__ uint64_t s_p_end;
    __shared__ uint64_t s_base_off;
    __shared__ uint32_t s_start_slot;
    __shared__ uint32_t s_cancel;
    __shared__ JoinBlockScanSmem s_scan;

    const uint32_t tid = threadIdx.x;
    const uint64_t tile_stride = static_cast<uint64_t>(gridDim.x) * kMergePathTileItems;
    uint32_t tile_iter = 0u;

    for (uint64_t tile_beg = static_cast<uint64_t>(blockIdx.x) * kMergePathTileItems;
         tile_beg < total_cands; tile_beg += tile_stride, ++tile_iter) {
        if (pm.d_abort_flag != nullptr && (tile_iter & 63u) == 0u) {
            if (tid == 0u) {
                s_cancel = tenzza::runtime::DeviceCancelFlagTripped(pm.d_abort_flag) ? 1u : 0u;
            }
            __syncthreads();
            if (s_cancel != 0u) return;
        }
        const uint64_t rem = total_cands - tile_beg;
        const uint32_t tile_n =
            (rem < kMergePathTileItems) ? static_cast<uint32_t>(rem) : kMergePathTileItems;

        if (tid == 0u) {
            const uint64_t ub0 = UpperBoundU64(d_cand_offsets, p_count, tile_beg);
            const uint64_t pb = (ub0 > 0ULL) ? (ub0 - 1ULL) : 0ULL;
            s_p_beg = pb;
            s_base_off = d_cand_offsets[pb];
            s_start_slot = d_probe_start_slots[pb];
        }
        if (tid == 1u) {
            const uint64_t ub1 = UpperBoundU64(d_cand_offsets, p_count, tile_beg + tile_n - 1ULL);
            s_p_end = (ub1 > 0ULL) ? (ub1 - 1ULL) : 0ULL;
        }
        __syncthreads();

        const uint64_t p_beg = s_p_beg;
        const uint64_t p_end = s_p_end;
        const uint64_t span = p_end - p_beg + 1ULL;
        const bool use_smem = (p_beg < p_end) && (span <= kMergePathSmemOffsCap);
        if (use_smem) {
            for (uint32_t j = tid; j < static_cast<uint32_t>(span); j += kBlockThreads) {
                s_offs[j] = d_cand_offsets[p_beg + j];
            }
            __syncthreads();
        }

        uint32_t sub_iter = 0u;
        for (uint32_t sub = 0u; sub < tile_n; sub += kBlockThreads, ++sub_iter) {
            uint32_t my_emit = 0u;
            int32_t out_p = -1;
            int32_t out_b = -1;
            const uint32_t i = sub + tid;
            if (i < tile_n) {
                const uint64_t cand_idx = tile_beg + i;
                uint64_t li = p_beg;
                uint64_t local_k = 0ULL;
                uint32_t start_slot = s_start_slot;
                if (p_beg == p_end) {
                    local_k = cand_idx - s_base_off;
                } else if (use_smem) {
                    const uint64_t ub = UpperBoundU64(s_offs, span, cand_idx);
                    const uint64_t lp = (ub > 0ULL) ? (ub - 1ULL) : 0ULL;
                    li = p_beg + lp;
                    local_k = cand_idx - s_offs[lp];
                    start_slot = d_probe_start_slots[li];
                } else {
                    const uint64_t ub = UpperBoundU64(d_cand_offsets + p_beg, span, cand_idx);
                    const uint64_t lp = (ub > 0ULL) ? (ub - 1ULL) : 0ULL;
                    li = p_beg + lp;
                    local_k = cand_idx - d_cand_offsets[li];
                    start_slot = d_probe_start_slots[li];
                }
                if (start_slot != kNullSlotSentinel) {
                    const uint64_t csr_idx = static_cast<uint64_t>(start_slot) + local_k;
                    const uint64_t bo = static_cast<uint64_t>(d_csr_brows[csr_idx]);
                    const uint64_t prow = static_cast<uint64_t>(p_part[li].row_id);
                    bool key_eq = true;
                    if constexpr (kKeyMode == 2u) {
                        key_eq = (b_k64_part[d_csr_local_b[csr_idx]] == p_k64_part[li]);
                    } else if constexpr (kKeyMode == 0u) {
                        key_eq = VerifyJoinRowPairExactCold(pm.bkeys, bo, pm.pkeys, prow, pm.nk,
                                                            pm.ndf_mask);
                    }
                    int rv = key_eq ? 1 : 0;
                    if (rv == 1 && pm.tail_count != 0u && !MatchJoinKeyTail(pm, bo, prow)) rv = 0;
                    if (rv == 1 && pm.res_expr != nullptr) {
                        const int32_t rids[2] = {static_cast<int32_t>(bo),
                                                 static_cast<int32_t>(prow)};
                        rv = EvalResidual3Valued(pm.res_expr, pm.cols, rids, pm.ovf_flag);
                    }
                    if (rv == 1) {
                        my_emit = 1u;
                        out_p = static_cast<int32_t>(prow);
                        out_b = static_cast<int32_t>(bo);
                        if (pm.bmatched_bits != nullptr) {
                            const uint32_t wi = static_cast<uint32_t>(bo >> 5u);
                            const uint32_t bit = 1u << static_cast<uint32_t>(bo & 31u);
                            if ((pm.bmatched_bits[wi] & bit) == 0u) {
                                atomicOr(&pm.bmatched_bits[wi], bit);
                            }
                        }
                        if (d_pmatched_bits != nullptr) {
                            const uint32_t wi = static_cast<uint32_t>(li >> 5u);
                            const uint32_t bit = 1u << static_cast<uint32_t>(li & 31u);
                            if ((d_pmatched_bits[wi] & bit) == 0u) {
                                atomicOr(&d_pmatched_bits[wi], bit);
                            }
                        }
                    }
                }
            }
            uint32_t bt = 0u, flags_unused = 0u;
            uint64_t base_out = 0ULL;
            const uint32_t mo = BlockExclScan256Reserve(my_emit, 0u, sub_iter & 1u, s_scan,
                                                        pm.write_pos, bt, flags_unused, base_out);
            if (my_emit != 0u && base_out + mo < pm.max_out_cap) {
                pm.p_out[base_out + mo] = out_p;
                if (pm.b_out) pm.b_out[base_out + mo] = out_b;
            }
        }
        __syncthreads();
    }
}

__global__ void EmitJ3UnmatchedProbesKernel(CoreProbeParams pm,
                                            const J3PartEntry *__restrict__ p_part,
                                            uint32_t p_count,
                                            const uint32_t *__restrict__ d_pmatched_bits) {
    __shared__ JoinBlockScanSmem s_scan;
    const uint64_t alim = ((static_cast<uint64_t>(p_count) + kBlockThreads - 1ULL) / kBlockThreads) *
                          kBlockThreads;
    uint32_t iter = 0u;
    for (uint64_t pb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; pb < alim;
         pb += static_cast<uint64_t>(gridDim.x) * kBlockThreads, ++iter) {
        const uint64_t li = pb + threadIdx.x;
        const bool um =
            (li < p_count) &&
            (((d_pmatched_bits[li >> 5u] >> static_cast<uint32_t>(li & 31u)) & 1u) == 0u);
        uint32_t bt = 0u, flags_unused = 0u;
        uint64_t base_out = 0ULL;
        const uint32_t mo = BlockExclScan256Reserve(um ? 1u : 0u, 0u, iter & 1u, s_scan,
                                                    pm.write_pos, bt, flags_unused, base_out);
        if (um && base_out + mo < pm.max_out_cap) {
            pm.p_out[base_out + mo] = static_cast<int32_t>(p_part[li].row_id);
            if (pm.b_out) pm.b_out[base_out + mo] = -1;
        }
    }
}

template <uint8_t kKeyMode>
int32_t ExecuteJ3PartSkewMergePathTyped(const TenzzaJoinPlanDesc *plan,
                                        const CoreProbeParams &pm,
                                        const J3WavePartDesc &pt,
                                        uint32_t skew_threshold,
                                        const J3PartEntry *d_b_entries,
                                        const uint64_t *d_b_keys64,
                                        const J3PartEntry *d_p_entries,
                                        const uint64_t *d_p_keys64,
                                        const void *d_batch_ht,
                                        uint32_t *d_max_chain,
                                        U64 *d_u64,
                                        hipStream_t st,
                                        int32_t dev,
                                        bool &handled_out,
                                        bool &vram_budget_tripped_out,
                                        uint32_t &part_max_chain_out) {
    handled_out = false;
    vram_budget_tripped_out = false;
    part_max_chain_out = 0u;
    if (pt.b_count == 0u || pt.p_count == 0u) return TENZZA_JOIN_OK;

    const uint64_t ht_alloc =
        (kKeyMode == 1u) ? (static_cast<uint64_t>(pt.ht_mask) + 2ULL)
                         : (static_cast<uint64_t>(pt.ht_mask) + 1ULL);
    size_t scan_slot_tb = 0u;
    size_t scan_probe_tb = 0u;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(
            nullptr, scan_slot_tb, static_cast<const uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), static_cast<size_t>(ht_alloc + 1ULL), nullptr)) ||
        HipFail(tenzza::runtime::prim::ExclusiveSum(
            nullptr, scan_probe_tb, static_cast<const uint64_t *>(nullptr),
            static_cast<uint64_t *>(nullptr), static_cast<size_t>(pt.p_count) + 1u, nullptr))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    const size_t scan_tb = std::max<size_t>(256u, std::max(scan_slot_tb, scan_probe_tb));
    const bool track_b = (pm.bmatched_bits != nullptr);
    const bool is_left_or_full =
        (pm.join_kind == TENZZA_JOIN_LEFT || pm.join_kind == TENZZA_JOIN_FULL);
    const uint64_t hit_words = (ht_alloc + 31ULL) >> 5u;
    const uint64_t pmatch_words = (static_cast<uint64_t>(pt.p_count) + 31ULL) >> 5u;
    const uint64_t est_scratch =
        static_cast<uint64_t>(pt.b_count) * 12ULL + (ht_alloc + 1ULL) * 12ULL +
        (static_cast<uint64_t>(pt.p_count) + 1ULL) * 20ULL +
        static_cast<uint64_t>(scan_tb) + (hit_words + pmatch_words) * 4ULL + 1024ULL;
    if (!CheckSkewScratchFitsBudget(est_scratch, plan->vram_budget_bytes, dev)) {
        return TENZZA_JOIN_OK;
    }

    tenzza::runtime::StreamScopedDeviceBuf buf_bslot(dev, st);
    tenzza::runtime::StreamScopedDeviceBuf buf_scnt(dev, st);
    tenzza::runtime::StreamScopedDeviceBuf buf_soff(dev, st);
    tenzza::runtime::StreamScopedDeviceBuf buf_scur(dev, st);
    tenzza::runtime::StreamScopedDeviceBuf buf_meta(dev, st);
    if (!buf_bslot.Alloc(static_cast<uint64_t>(pt.b_count) * sizeof(uint32_t)) ||
        !buf_scnt.Alloc((ht_alloc + 1ULL) * sizeof(uint32_t)) ||
        !buf_soff.Alloc((ht_alloc + 1ULL) * sizeof(uint32_t)) ||
        !buf_scur.Alloc(ht_alloc * sizeof(uint32_t)) ||
        !buf_meta.Alloc(4u * sizeof(uint32_t))) {
        return TENZZA_JOIN_OK;
    }
    auto *d_bslot = buf_bslot.As<uint32_t>();
    auto *d_scnt = buf_scnt.As<uint32_t>();
    auto *d_soff = buf_soff.As<uint32_t>();
    auto *d_scur = buf_scur.As<uint32_t>();
    auto *d_meta = buf_meta.As<uint32_t>(); // [0]=any_coll, [1]=part_max_chain
    if (!ZeroAsync(d_scnt, static_cast<size_t>(ht_alloc + 1ULL), st) ||
        !ZeroAsync(d_scur, static_cast<size_t>(ht_alloc), st) ||
        !ZeroAsync(d_meta, 4u, st)) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }

    const auto *ht_chain = static_cast<const J3ChainSlot8 *>(d_batch_ht) + pt.ht_slot_off;
    const J3PartEntry *b_part = d_b_entries + pt.b_start;
    const uint64_t *b_k64_part = (kKeyMode == 2u) ? (d_b_keys64 + pt.b_start) : nullptr;
    const J3PartEntry *p_part = d_p_entries + pt.p_start;
    const uint64_t *p_k64_part = (kKeyMode == 2u) ? (d_p_keys64 + pt.p_start) : nullptr;

    J3CsrCountKernel<kKeyMode><<<GridBlocksFor(pt.b_count), kBlockThreads, 0, st>>>(
        b_part, b_k64_part, pt.b_count, ht_chain, pt.ht_mask, pm, d_bslot, d_scnt, d_meta);
    ReduceMaxU32Kernel<<<GridBlocksFor(ht_alloc), kBlockThreads, 0, st>>>(
        d_scnt, ht_alloc, d_meta + 1u);
    uint32_t h_meta[2] = {0u, 0u};
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, d_meta, sizeof(h_meta), hipMemcpyDeviceToHost, st)) ||
        HipFail(hipStreamSynchronize(st))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    const uint32_t h_any_coll = h_meta[0];
    const uint32_t part_max_chain = h_meta[1];
    part_max_chain_out = part_max_chain;
    if (part_max_chain <= skew_threshold) {
        return TENZZA_JOIN_OK;
    }
    handled_out = true;
    if (d_max_chain != nullptr) {
        uint32_t prev_mc = 0u;
        if (!HipFail(hipMemcpyAsync(&prev_mc, d_max_chain, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                    st)) &&
            !HipFail(hipStreamSynchronize(st)) && part_max_chain > prev_mc) {
            if (!H2DAsync(d_max_chain, &part_max_chain, 1u, st)) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
        }
    }

    const bool pure_equi = (h_any_coll == 0u && pm.tail_count == 0u && pm.res_expr == nullptr);
    tenzza::runtime::StreamScopedDeviceBuf buf_scan(dev, st);
    tenzza::runtime::StreamScopedDeviceBuf buf_csr_b(dev, st);
    tenzza::runtime::StreamScopedDeviceBuf buf_csr_lb(dev, st);
    tenzza::runtime::StreamScopedDeviceBuf buf_pcnt(dev, st);
    tenzza::runtime::StreamScopedDeviceBuf buf_poff(dev, st);
    tenzza::runtime::StreamScopedDeviceBuf buf_pslot(dev, st);
    tenzza::runtime::StreamScopedDeviceBuf buf_aux(dev, st);
    const bool need_csr_lb = (!pure_equi && kKeyMode == 2u);
    const uint64_t aux_words =
        pure_equi ? (track_b ? hit_words : 0ULL) : (is_left_or_full ? pmatch_words : 0ULL);
    if (!buf_scan.Alloc(scan_tb) ||
        !buf_csr_b.Alloc(static_cast<uint64_t>(pt.b_count) * sizeof(int32_t)) ||
        (need_csr_lb && !buf_csr_lb.Alloc(static_cast<uint64_t>(pt.b_count) * sizeof(uint32_t))) ||
        !buf_pcnt.Alloc((static_cast<uint64_t>(pt.p_count) + 1ULL) * sizeof(uint64_t)) ||
        !buf_poff.Alloc((static_cast<uint64_t>(pt.p_count) + 1ULL) * sizeof(uint64_t)) ||
        !buf_pslot.Alloc(static_cast<uint64_t>(pt.p_count) * sizeof(uint32_t)) ||
        (aux_words > 0ULL && !buf_aux.Alloc(aux_words * sizeof(uint32_t)))) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }

    size_t exec_slot_tb = scan_tb;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(
            buf_scan.ptr, exec_slot_tb, d_scnt, d_soff, static_cast<size_t>(ht_alloc + 1ULL),
            st))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    J3CsrScatterKernel<<<GridBlocksFor(pt.b_count), kBlockThreads, 0, st>>>(
        b_part, d_bslot, d_soff, d_scur, pt.b_count, buf_csr_b.As<int32_t>(),
        need_csr_lb ? buf_csr_lb.As<uint32_t>() : nullptr);
    if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;

    auto *d_pcnt = buf_pcnt.As<uint64_t>();
    auto *d_poff = buf_poff.As<uint64_t>();
    auto *d_pslot = buf_pslot.As<uint32_t>();
    if (!ZeroAsync(d_pcnt + pt.p_count, 1u, st) ||
        (aux_words > 0ULL && !ZeroAsync(buf_aux.As<uint32_t>(), static_cast<size_t>(aux_words), st))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }

    if (pure_equi) {
        J3SkewProbeCountKernel<kKeyMode, true><<<GridBlocksFor(pt.p_count), kBlockThreads, 0, st>>>(
            b_part, b_k64_part, p_part, p_k64_part, pt.p_count, ht_chain, pt.ht_mask, pm, d_scnt,
            d_soff, track_b ? buf_aux.As<uint32_t>() : nullptr, d_pcnt, d_pslot);
        size_t exec_p_tb = scan_tb;
        if (HipFail(hipGetLastError()) ||
            HipFail(tenzza::runtime::prim::ExclusiveSum(
                buf_scan.ptr, exec_p_tb, d_pcnt, d_poff, static_cast<size_t>(pt.p_count) + 1u,
                st))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        if (track_b) {
            MarkJ3BuildMatchedFromSlotHitsKernel<<<GridBlocksFor(pt.b_count), kBlockThreads, 0, st>>>(
                b_part, d_bslot, buf_aux.As<uint32_t>(), pt.b_count, pm.bmatched_bits);
            if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        uint64_t h_part_out = 0ULL;
        U64 h_cur_pos = 0ULL;
        if (HipFail(hipMemcpyAsync(&h_part_out, d_poff + pt.p_count, sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, st)) ||
            HipFail(hipMemcpyAsync(&h_cur_pos, d_u64, sizeof(U64), hipMemcpyDeviceToHost, st)) ||
            HipFail(hipStreamSynchronize(st))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        const uint64_t cur_pos = static_cast<uint64_t>(h_cur_pos);
        const uint64_t new_pos =
            (cur_pos > std::numeric_limits<uint64_t>::max() - h_part_out)
                ? std::numeric_limits<uint64_t>::max()
                : (cur_pos + h_part_out);
        const U64 new_pos_u64 = static_cast<U64>(new_pos);
        if (!H2DAsync(d_u64, &new_pos_u64, 1u, st)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        if (h_part_out == 0ULL) return TENZZA_JOIN_OK;
        if (new_pos > pm.max_out_cap) {
            if (!CheckSkewOutputVramBudget(new_pos, 8ULL, plan->vram_budget_bytes, false, dev)) {
                vram_budget_tripped_out = true;
                return (plan->vram_budget_bytes > 0ULL) ? TENZZA_JOIN_ERR_BUFFER_TOO_SMALL
                                                        : TENZZA_JOIN_ERR_DEVICE_ALLOC;
            }
            return TENZZA_JOIN_OK;
        }
        if (plan->vram_budget_bytes > 0ULL &&
            !CheckSkewOutputVramBudget(new_pos, 8ULL, plan->vram_budget_bytes, true, dev)) {
            vram_budget_tripped_out = true;
            return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
        }
        return LaunchSkewExpandSliceMapped(
            d_poff, buf_csr_b.As<int32_t>(), d_pslot, p_part, pt.p_count, 0ULL, h_part_out,
            pm.p_out + cur_pos, pm.b_out + cur_pos, st, pm.d_abort_flag);
    }

    J3SkewProbeCountKernel<kKeyMode, false><<<GridBlocksFor(pt.p_count), kBlockThreads, 0, st>>>(
        b_part, b_k64_part, p_part, p_k64_part, pt.p_count, ht_chain, pt.ht_mask, pm, d_scnt,
        d_soff, nullptr, d_pcnt, d_pslot);
    size_t exec_p_tb = scan_tb;
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::ExclusiveSum(
            buf_scan.ptr, exec_p_tb, d_pcnt, d_poff, static_cast<size_t>(pt.p_count) + 1u, st))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    uint64_t h_total_cands = 0ULL;
    if (HipFail(hipMemcpyAsync(&h_total_cands, d_poff + pt.p_count, sizeof(uint64_t),
                               hipMemcpyDeviceToHost, st)) ||
        HipFail(hipStreamSynchronize(st))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    if (h_total_cands > 0ULL) {
        J3SkewCandidateMergePathKernel<kKeyMode>
            <<<MergePathGridBlocksFor(h_total_cands), kBlockThreads, 0, st>>>(
                pm, b_k64_part, p_part, p_k64_part, pt.p_count, d_poff, buf_csr_b.As<int32_t>(),
                need_csr_lb ? buf_csr_lb.As<uint32_t>() : nullptr, d_pslot, h_total_cands,
                is_left_or_full ? buf_aux.As<uint32_t>() : nullptr);
        if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    if (is_left_or_full) {
        EmitJ3UnmatchedProbesKernel<<<GridBlocksFor(pt.p_count), kBlockThreads, 0, st>>>(
            pm, p_part, pt.p_count, buf_aux.As<uint32_t>());
        if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    return TENZZA_JOIN_OK;
}

} // namespace

int32_t LaunchSkewExpandSlice(const uint64_t *d_match_offsets,
                              const int32_t *d_build_row_ids_by_slot,
                              const uint32_t *d_probe_start_slots,
                              uint64_t num_probe_rows,
                              uint64_t slice_offset,
                              uint64_t slice_count,
                              int32_t *d_out_probe_ids,
                              int32_t *d_out_build_ids,
                              hipStream_t stream,
                              const volatile uint32_t *d_abort_flag) {
    if (slice_count == 0ULL) return TENZZA_JOIN_OK;
    if (!d_match_offsets || !d_probe_start_slots || !d_out_probe_ids || !d_out_build_ids ||
        num_probe_rows == 0ULL) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    const uint32_t grid = MergePathGridBlocksFor(slice_count);
    SkewExpandSliceKernel<false><<<grid, kBlockThreads, 0, stream>>>(
        d_match_offsets, d_build_row_ids_by_slot, d_probe_start_slots, nullptr, num_probe_rows,
        slice_offset, slice_count, d_out_probe_ids, d_out_build_ids, d_abort_flag);
    if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    return TENZZA_JOIN_OK;
}

int32_t LaunchSkewExpandSliceMapped(const uint64_t *d_match_offsets,
                                    const int32_t *d_build_row_ids_by_slot,
                                    const uint32_t *d_probe_start_slots,
                                    const J3PartEntry *d_j3_p_entries,
                                    uint64_t num_probe_rows,
                                    uint64_t slice_offset,
                                    uint64_t slice_count,
                                    int32_t *d_out_probe_ids,
                                    int32_t *d_out_build_ids,
                                    hipStream_t stream,
                                    const volatile uint32_t *d_abort_flag) {
    if (slice_count == 0ULL) return TENZZA_JOIN_OK;
    if (!d_match_offsets || !d_probe_start_slots || !d_j3_p_entries || !d_out_probe_ids ||
        !d_out_build_ids || num_probe_rows == 0ULL) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    const uint32_t grid = MergePathGridBlocksFor(slice_count);
    SkewExpandSliceKernel<true><<<grid, kBlockThreads, 0, stream>>>(
        d_match_offsets, d_build_row_ids_by_slot, d_probe_start_slots, d_j3_p_entries,
        num_probe_rows, slice_offset, slice_count, d_out_probe_ids, d_out_build_ids, d_abort_flag);
    if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    return TENZZA_JOIN_OK;
}

int32_t ExecuteCoreJ2SkewMergePath(const TenzzaJoinPlanDesc *plan,
                                   const CoreProbeParams &pm,
                                   const std::vector<JoinKeyColumnDevice> &hb,
                                   const std::vector<JoinKeyColumnDevice> &hp,
                                   uint64_t brows,
                                   uint64_t prows,
                                   uint64_t ht_cap,
                                   uint64_t ht_alloc_slots,
                                   uint64_t max_cap,
                                   bool track_b,
                                   uint32_t observed_max_chain,
                                   uint32_t *d_u32,
                                   U64 *d_u64,
                                   TenzzaJoinResultDesc *res,
                                   hipStream_t st,
                                   int32_t dev,
                                   bool &handled_out) {
    (void)ht_cap;
    (void)d_u32;
    handled_out = false;
    if (brows == 0ULL || prows == 0ULL || ht_alloc_slots == 0ULL ||
        ht_alloc_slots >= static_cast<uint64_t>(kNullSlotSentinel) ||
        pm.prow_map != nullptr || pm.brow_map != nullptr) {
        return TENZZA_JOIN_OK;
    }
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;

    size_t scan_slot_tb = 0u;
    size_t scan_probe_tb = 0u;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(
            nullptr, scan_slot_tb, static_cast<const uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), static_cast<size_t>(ht_alloc_slots + 1ULL),
            nullptr)) ||
        HipFail(tenzza::runtime::prim::ExclusiveSum(
            nullptr, scan_probe_tb, static_cast<const uint64_t *>(nullptr),
            static_cast<uint64_t *>(nullptr), static_cast<size_t>(prows + 1ULL), nullptr))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    const size_t scan_tb = std::max<size_t>(256u, std::max(scan_slot_tb, scan_probe_tb));
    const bool is_left_or_full =
        (pm.join_kind == TENZZA_JOIN_LEFT || pm.join_kind == TENZZA_JOIN_FULL);
    const uint64_t hit_words = (ht_alloc_slots + 31ULL) >> 5u;
    const uint64_t pmatch_words = (prows + 31ULL) >> 5u;
    const uint64_t est_scratch =
        brows * 8ULL + (ht_alloc_slots + 1ULL) * 12ULL + (prows + 1ULL) * 20ULL +
        static_cast<uint64_t>(scan_tb) + (hit_words + pmatch_words) * 4ULL + 1024ULL;
    if (!CheckSkewScratchFitsBudget(est_scratch, plan->vram_budget_bytes, dev)) {
        return TENZZA_JOIN_OK;
    }

    tenzza::runtime::StreamScopedDeviceBuf buf_bslot(dev, st);
    tenzza::runtime::StreamScopedDeviceBuf buf_scnt(dev, st);
    tenzza::runtime::StreamScopedDeviceBuf buf_soff(dev, st);
    tenzza::runtime::StreamScopedDeviceBuf buf_scur(dev, st);
    tenzza::runtime::StreamScopedDeviceBuf buf_csr_b(dev, st);
    tenzza::runtime::StreamScopedDeviceBuf buf_scan(dev, st);
    tenzza::runtime::StreamScopedDeviceBuf buf_pcnt(dev, st);
    tenzza::runtime::StreamScopedDeviceBuf buf_poff(dev, st);
    tenzza::runtime::StreamScopedDeviceBuf buf_pslot(dev, st);
    tenzza::runtime::StreamScopedDeviceBuf buf_meta(dev, st);
    if (!buf_bslot.Alloc(brows * sizeof(uint32_t)) ||
        !buf_scnt.Alloc((ht_alloc_slots + 1ULL) * sizeof(uint32_t)) ||
        !buf_soff.Alloc((ht_alloc_slots + 1ULL) * sizeof(uint32_t)) ||
        !buf_scur.Alloc(ht_alloc_slots * sizeof(uint32_t)) ||
        !buf_csr_b.Alloc(brows * sizeof(int32_t)) ||
        !buf_scan.Alloc(scan_tb) ||
        !buf_pcnt.Alloc((prows + 1ULL) * sizeof(uint64_t)) ||
        !buf_poff.Alloc((prows + 1ULL) * sizeof(uint64_t)) ||
        !buf_pslot.Alloc(prows * sizeof(uint32_t)) ||
        !buf_meta.Alloc(sizeof(uint32_t) * 2u + sizeof(U64))) {
        return TENZZA_JOIN_OK;
    }

    auto *d_bslot = buf_bslot.As<uint32_t>();
    auto *d_scnt = buf_scnt.As<uint32_t>();
    auto *d_soff = buf_soff.As<uint32_t>();
    auto *d_scur = buf_scur.As<uint32_t>();
    auto *d_csr_b = buf_csr_b.As<int32_t>();
    auto *d_pcnt = buf_pcnt.As<uint64_t>();
    auto *d_poff = buf_poff.As<uint64_t>();
    auto *d_pslot = buf_pslot.As<uint32_t>();
    auto *d_any_coll = buf_meta.As<uint32_t>();
    auto *d_unm_b_cnt = reinterpret_cast<U64 *>(d_any_coll + 2u);
    if (!ZeroAsync(d_scnt, static_cast<size_t>(ht_alloc_slots + 1ULL), st) ||
        !ZeroAsync(d_scur, static_cast<size_t>(ht_alloc_slots), st) ||
        !ZeroAsync(d_any_coll, 2u, st) ||
        !ZeroAsync(d_unm_b_cnt, 1u, st) ||
        !ZeroAsync(d_pcnt + prows, 1u, st)) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }

    const bool single_fixed =
        (pm.nk == 1u && !hb.empty() && !hp.empty() &&
         tenzza::join::core::IsFixed64JoinKeyDType(hb[0].dtype) &&
         hb[0].dtype == hp[0].dtype && pm.ndf_mask == 0u &&
         hb[0].is_not_distinct_from == 0u && hp[0].is_not_distinct_from == 0u);
    const JoinFixedKeyView bkey0 =
        (pm.inline_key_mode != 0u || single_fixed) ? MakeJoinFixedKeyView(hb[0]) : JoinFixedKeyView{};
    const JoinFixedKeyView pkey0 =
        (pm.inline_key_mode != 0u || single_fixed) ? MakeJoinFixedKeyView(hp[0]) : JoinFixedKeyView{};

    J2CsrCountKernel<<<GridBlocksFor(brows), kBlockThreads, 0, st>>>(
        pm, bkey0, d_bslot, d_scnt, d_any_coll);
    size_t exec_slot_tb = scan_tb;
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::ExclusiveSum(
            buf_scan.ptr, exec_slot_tb, d_scnt, d_soff,
            static_cast<size_t>(ht_alloc_slots + 1ULL), st))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    J2CsrScatterKernel<<<GridBlocksFor(brows), kBlockThreads, 0, st>>>(
        d_bslot, d_soff, d_scur, brows, d_csr_b);
    if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;

    uint32_t h_any_coll = 0u;
    if (pm.inline_key_mode == 0u) {
        if (HipFail(hipMemcpyAsync(&h_any_coll, d_any_coll, sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, st)) ||
            HipFail(hipStreamSynchronize(st))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
    }

    handled_out = true;
    const bool pure_equi = (h_any_coll == 0u && pm.tail_count == 0u && pm.res_expr == nullptr);

    if (pure_equi) {
        tenzza::runtime::StreamScopedDeviceBuf buf_hit(dev, st);
        if (track_b) {
            if (!buf_hit.Alloc(hit_words * sizeof(uint32_t))) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
            if (!ZeroAsync(buf_hit.As<uint32_t>(), static_cast<size_t>(hit_words), st)) {
                return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            }
        }
        J2SkewProbeCountKernel<true><<<GridBlocksFor(prows), kBlockThreads, 0, st>>>(
            pm, pkey0, d_scnt, d_soff, track_b ? buf_hit.As<uint32_t>() : nullptr, d_pcnt,
            d_pslot);
        size_t exec_p_tb = scan_tb;
        if (HipFail(hipGetLastError()) ||
            HipFail(tenzza::runtime::prim::ExclusiveSum(
                buf_scan.ptr, exec_p_tb, d_pcnt, d_poff, static_cast<size_t>(prows + 1ULL), st))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        if (track_b) {
            MarkBuildMatchedFromSlotHitsKernel<<<GridBlocksFor(brows), kBlockThreads, 0, st>>>(
                d_bslot, buf_hit.As<uint32_t>(), brows, pm.bmatched_bits);
            CountUnmatchedBuildBitsKernel<<<GridBlocksFor((brows + 31ULL) >> 5u), kBlockThreads, 0,
                                            st>>>(pm.bmatched_bits, brows, d_unm_b_cnt);
            if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        uint64_t h_total_probe = 0ULL;
        U64 h_unm_build = 0ULL;
        U64 h_pruned = 0ULL;
        if (HipFail(hipMemcpyAsync(&h_total_probe, d_poff + prows, sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, st)) ||
            (track_b && HipFail(hipMemcpyAsync(&h_unm_build, d_unm_b_cnt, sizeof(U64),
                                               hipMemcpyDeviceToHost, st))) ||
            (pm.bloom.enabled && pm.bloom_pruned != nullptr &&
             HipFail(hipMemcpyAsync(&h_pruned, pm.bloom_pruned, sizeof(U64), hipMemcpyDeviceToHost,
                                    st))) ||
            HipFail(hipStreamSynchronize(st))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;

        const uint64_t unm_u64 = static_cast<uint64_t>(h_unm_build);
        const uint64_t total_out =
            (h_total_probe > std::numeric_limits<uint64_t>::max() - unm_u64)
                ? std::numeric_limits<uint64_t>::max()
                : (h_total_probe + unm_u64);
        if (total_out > max_cap) {
            const bool fits_vram = CheckSkewOutputVramBudget(
                total_out, 8ULL, plan->vram_budget_bytes, false, dev);
            res->max_chain_len_observed = observed_max_chain;
            res->bloom_pruned_rows = static_cast<uint64_t>(h_pruned);
            if (!fits_vram) {
                res->out_match_count = (plan->vram_budget_bytes > 0ULL) ? 0ULL : total_out;
                return (plan->vram_budget_bytes > 0ULL) ? TENZZA_JOIN_ERR_BUFFER_TOO_SMALL
                                                        : TENZZA_JOIN_ERR_DEVICE_ALLOC;
            }
            res->out_match_count = total_out;
            return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
        }
        if (plan->vram_budget_bytes > 0ULL &&
            !CheckSkewOutputVramBudget(total_out, 8ULL, plan->vram_budget_bytes, true, dev)) {
            res->max_chain_len_observed = observed_max_chain;
            res->bloom_pruned_rows = static_cast<uint64_t>(h_pruned);
            res->out_match_count = 0ULL;
            return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
        }
        if (h_total_probe > 0ULL) {
            const int32_t lrc = LaunchSkewExpandSlice(
                d_poff, d_csr_b, d_pslot, prows, 0ULL, h_total_probe, pm.p_out, pm.b_out, st,
                pm.d_abort_flag);
            if (lrc != TENZZA_JOIN_OK) return lrc;
        }
        const U64 probe_u64 = static_cast<U64>(h_total_probe);
        if (!H2DAsync(d_u64, &probe_u64, 1u, st)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        return TENZZA_JOIN_OK;
    }

    // Residual / non-equi tail / hash collision path: CTA-tiled Candidate Merge-Path.
    tenzza::runtime::StreamScopedDeviceBuf buf_pmatch(dev, st);
    if (is_left_or_full) {
        if (!buf_pmatch.Alloc(pmatch_words * sizeof(uint32_t))) {
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
        if (!ZeroAsync(buf_pmatch.As<uint32_t>(), static_cast<size_t>(pmatch_words), st)) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
    }
    J2SkewProbeCountKernel<false><<<GridBlocksFor(prows), kBlockThreads, 0, st>>>(
        pm, pkey0, d_scnt, d_soff, nullptr, d_pcnt, d_pslot);
    size_t exec_p_tb = scan_tb;
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::ExclusiveSum(
            buf_scan.ptr, exec_p_tb, d_pcnt, d_poff, static_cast<size_t>(prows + 1ULL), st))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    uint64_t h_total_cands = 0ULL;
    if (HipFail(hipMemcpyAsync(&h_total_cands, d_poff + prows, sizeof(uint64_t),
                               hipMemcpyDeviceToHost, st)) ||
        HipFail(hipStreamSynchronize(st))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
    if (h_total_cands > 0ULL) {
        J2SkewCandidateMergePathKernel<<<MergePathGridBlocksFor(h_total_cands), kBlockThreads, 0,
                                         st>>>(
            pm, bkey0, pkey0, single_fixed, d_poff, d_csr_b, d_pslot, h_total_cands,
            is_left_or_full ? buf_pmatch.As<uint32_t>() : nullptr);
        if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    if (is_left_or_full) {
        EmitUnmatchedProbesKernel<<<GridBlocksFor(prows), kBlockThreads, 0, st>>>(
            pm, buf_pmatch.As<uint32_t>());
        if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    return TENZZA_JOIN_OK;
}

int32_t ExecuteJ3PartSkewMergePath(const TenzzaJoinPlanDesc *plan,
                                   const CoreProbeParams &pm,
                                   const J3WavePartDesc &pt,
                                   uint8_t j3_key_mode,
                                   uint32_t skew_threshold,
                                   const J3PartEntry *d_b_entries,
                                   const uint64_t *d_b_keys64,
                                   const J3PartEntry *d_p_entries,
                                   const uint64_t *d_p_keys64,
                                   const void *d_batch_ht,
                                   uint32_t *d_max_chain,
                                   U64 *d_u64,
                                   hipStream_t st,
                                   int32_t dev,
                                   bool &handled_out,
                                   bool &vram_budget_tripped_out,
                                   uint32_t &part_max_chain_out) {
    if (j3_key_mode == 1u) {
        return ExecuteJ3PartSkewMergePathTyped<1u>(
            plan, pm, pt, skew_threshold, d_b_entries, d_b_keys64, d_p_entries, d_p_keys64,
            d_batch_ht, d_max_chain, d_u64, st, dev, handled_out, vram_budget_tripped_out,
            part_max_chain_out);
    }
    if (j3_key_mode == 2u) {
        return ExecuteJ3PartSkewMergePathTyped<2u>(
            plan, pm, pt, skew_threshold, d_b_entries, d_b_keys64, d_p_entries, d_p_keys64,
            d_batch_ht, d_max_chain, d_u64, st, dev, handled_out, vram_budget_tripped_out,
            part_max_chain_out);
    }
    return ExecuteJ3PartSkewMergePathTyped<0u>(
        plan, pm, pt, skew_threshold, d_b_entries, d_b_keys64, d_p_entries, d_p_keys64,
        d_batch_ht, d_max_chain, d_u64, st, dev, handled_out, vram_budget_tripped_out,
        part_max_chain_out);
}

} // namespace tenzza::join::skew_expand

extern "C" int32_t tenzza_join_skew_expand_eval(const uint32_t *d_match_counts,
                                                const uint64_t *d_match_offsets,
                                                const int32_t *d_build_row_ids_by_slot,
                                                const uint32_t *d_probe_start_slots,
                                                uint64_t num_probe_rows,
                                                uint64_t total_matches,
                                                int32_t *d_out_probe_ids,
                                                int32_t *d_out_build_ids,
                                                int32_t device_id) {
    using namespace tenzza::join::skew_expand;
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_JOIN_OK) return dev_rc;
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
    if (total_matches == 0ULL) return TENZZA_JOIN_OK;

    if (num_probe_rows == 0ULL || !d_probe_start_slots || !d_out_probe_ids || !d_out_build_ids) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    if (num_probe_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return TENZZA_JOIN_ERR_UNSUPPORTED;
    }
    if (!d_match_offsets && !d_match_counts) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }

    tenzza::runtime::StreamScopedDeviceBuf tmp_counts_u64(device_id, nullptr);
    tenzza::runtime::StreamScopedDeviceBuf tmp_offs_u64(device_id, nullptr);
    const uint64_t *eff_offsets = d_match_offsets;
    if (eff_offsets == nullptr) {
        if (num_probe_rows > (std::numeric_limits<uint64_t>::max() / (sizeof(uint64_t) * 2ULL))) {
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
        const uint64_t u64_bytes = num_probe_rows * sizeof(uint64_t);
        if (!CheckSkewScratchFitsBudget(u64_bytes * 2ULL, 0ULL, device_id)) {
            return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
        }
        if (!tmp_counts_u64.Alloc(u64_bytes) || !tmp_offs_u64.Alloc(u64_bytes)) {
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
        WidenU32ToU64Kernel<<<GridBlocksFor(num_probe_rows), kBlockThreads, 0, nullptr>>>(
            d_match_counts, num_probe_rows, tmp_counts_u64.As<uint64_t>());
        if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        const int32_t wrc = tenzza::runtime::WaitStreamCooperative(nullptr, 0ULL);
        if (wrc == TENZZA_PRIM_ERR_CANCELLED) return TENZZA_ERR_CANCELLED;
        if (wrc != TENZZA_PRIM_OK) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;

        TenzzaColumnView src_v{};
        src_v.d_data = tmp_counts_u64.ptr;
        src_v.row_count = num_probe_rows;
        src_v.dtype = TENZZA_DTYPE_U64;
        src_v.storage_kind = TENZZA_STORAGE_FLAT;

        TenzzaColumnView dst_v{};
        dst_v.d_data = tmp_offs_u64.ptr;
        dst_v.row_count = num_probe_rows;
        dst_v.dtype = TENZZA_DTYPE_U64;
        dst_v.storage_kind = TENZZA_STORAGE_FLAT;

        const int32_t prc = tenzza_prim_prefix_sum(&src_v, nullptr, /*exclusive=*/1u, &dst_v,
                                                   device_id);
        if (prc == TENZZA_PRIM_ERR_CANCELLED) return TENZZA_ERR_CANCELLED;
        if (prc != TENZZA_PRIM_OK) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        eff_offsets = tmp_offs_u64.As<uint64_t>();
    }

    const volatile uint32_t *d_abort_flag = tenzza::runtime::GetActiveThreadCancelFlag();
    const int32_t lrc = LaunchSkewExpandSlice(
        eff_offsets, d_build_row_ids_by_slot, d_probe_start_slots, num_probe_rows, 0ULL,
        total_matches, d_out_probe_ids, d_out_build_ids, nullptr, d_abort_flag);
    if (lrc != TENZZA_JOIN_OK) return lrc;

    const int32_t wrc = tenzza::runtime::WaitStreamCooperative(nullptr, 0ULL);
    if (wrc == TENZZA_PRIM_ERR_CANCELLED) return TENZZA_ERR_CANCELLED;
    if (wrc != TENZZA_PRIM_OK) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
    return TENZZA_JOIN_OK;
}
