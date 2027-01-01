// SPDX-License-Identifier: Apache-2.0
// Hardware-adaptive L2-batched J3 Radix-Partitioned Hash Join kernels and host orchestrator.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "ops/join/join_probe_internal.hpp"
#include "ops/join/join_skew_expand.hpp"
#include "expr/jit_codegen/stage_launch_gpu.hpp"
#include "runtime/memory_arbitrator.hpp"
#include "runtime/runtime_policy.hpp"
#include "runtime/stream_scoped_buf.hpp"

namespace tenzza::join::core {
namespace {

// Shared block row partitioning aligned to kBlockThreads (256) so every block owns a
// disjoint set of 64-bit Bloom-pass words with zero cross-block bitmask races.
__device__ __forceinline__ void J3BlockRowRange(uint64_t rows, uint32_t g, uint32_t blk,
                                                uint64_t &r_beg, uint64_t &r_end) {
    const uint64_t raw = (rows + static_cast<uint64_t>(g) - 1ULL) / static_cast<uint64_t>(g);
    const uint64_t rpb = (raw + static_cast<uint64_t>(kBlockThreads) - 1ULL) &
                         ~(static_cast<uint64_t>(kBlockThreads) - 1ULL);
    const uint64_t beg = static_cast<uint64_t>(blk) * rpb;
    r_beg = (beg < rows) ? beg : rows;
    const uint64_t end = r_beg + rpb;
    r_end = (end < rows) ? end : rows;
}

// Pass 1: Portable block-local SMEM histogram (0 global atomics on partition bins).
// When d_bloom_pass_bits != nullptr (INNER/SEMI with Bloom & uncached hashes), records a
// 1-bit/row pass bitmask via wave ballot so J3BlockScatterKernel skips double Bloom eval.
__global__ void J3BlockHistKernel(const JoinKeyColumnDevice *keys, uint32_t nk, uint32_t ndfm,
                                  uint64_t rows, uint32_t pbits, JoinBloomDev bl,
                                  const uint64_t *d_probe_fmask, bool is_build, uint8_t *d_st,
                                  uint64_t *d_tmp_hash, uint64_t *d_bloom_pass_bits,
                                  uint32_t *d_blk_hist, uint32_t *d_has_nr,
                                  uint32_t *d_has_inact, U64 *d_pruned) {
    __shared__ uint32_t s_hist[kJ3MaxParts];
    __shared__ uint64_t s_pruned[kBlockThreads];
    __shared__ uint32_t s_w32[8u];
    __shared__ uint32_t s_has_inact;

    const uint32_t tid = threadIdx.x;
    const uint32_t nparts = 1u << pbits;
    const uint32_t sh = 64u - pbits;
    const uint32_t pm = nparts - 1u;
    const uint32_t copies = (nparts <= 256u) ? 4u : ((nparts <= 512u) ? 2u : 1u);
    const uint32_t total_bins = nparts * copies;
    const uint32_t sub_off = (tid & (copies - 1u)) * nparts;
    for (uint32_t b = tid; b < total_bins; b += kBlockThreads) s_hist[b] = 0u;
    if (tid == 0u) s_has_inact = 0u;
    __syncthreads();

    const bool single_fixed =
        (nk == 1u && IsFixed64JoinKeyDType(keys[0].dtype) && ndfm == 0u &&
         keys[0].is_not_distinct_from == 0u);
    const bool dual_fixed =
        (nk == 2u && IsFixed64JoinKeyDType(keys[0].dtype) && IsFixed64JoinKeyDType(keys[1].dtype) &&
         ndfm == 0u && keys[0].is_not_distinct_from == 0u && keys[1].is_not_distinct_from == 0u);
    const JoinFixedKeyView k0 =
        (single_fixed || dual_fixed) ? MakeJoinFixedKeyView(keys[0]) : JoinFixedKeyView{};
    const JoinFixedKeyView k1 = dual_fixed ? MakeJoinFixedKeyView(keys[1]) : JoinFixedKeyView{};
    const bool bloom_zm_signed =
        !is_build && bl.enabled && bl.has_zonemap && single_fixed &&
        (k0.dtype == TENZZA_DTYPE_I8 || k0.dtype == TENZZA_DTYPE_I16 ||
         k0.dtype == TENZZA_DTYPE_I32 || k0.dtype == TENZZA_DTYPE_I64);

    uint64_t r_beg = 0ULL, r_end = 0ULL;
    J3BlockRowRange(rows, gridDim.x, blockIdx.x, r_beg, r_end);
    const uint64_t r_end_aligned =
        r_beg + ((r_end - r_beg + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;

    uint64_t my_pruned = 0ULL;
    uint32_t my_inact_p1 = 0u;
    const uint32_t ws = JoinWarpSize();
    const uint32_t lane = tid & (ws - 1u);
    const uint32_t wid = tid / ws;

    for (uint64_t bb = r_beg; bb < r_end_aligned; bb += kBlockThreads) {
        const uint64_t r = bb + tid;
        bool pass_row = false;
        if (r < r_end) {
            if (!is_build && d_probe_fmask != nullptr && !RowIsValid(d_probe_fmask, r)) {
                if (d_st != nullptr) d_st[r] = 3u;
                if (d_tmp_hash != nullptr) d_tmp_hash[r] = 0ULL;
            } else {
                bool nr = false;
                uint64_t k0_val = 0ULL;
                uint64_t h = 0ULL;
                if (single_fixed) {
                    k0_val = ReadCanonicalFixedKey64Fast(k0, r, nr);
                    if (!nr) h = HashSingleFixedKey(k0_val);
                } else if (dual_fixed) {
                    k0_val = ReadCanonicalFixedKey64Fast(k0, r, nr);
                    if (!nr) {
                        const uint64_t k1_val = ReadCanonicalFixedKey64Fast(k1, r, nr);
                        if (!nr) h = HashDualFixedKeys(k0_val, k1_val);
                    }
                } else {
                    h = HashMultiKeyRowCold(keys, nk, ndfm, r, nr);
                }
                if (nr) {
                    if (is_build && d_has_nr != nullptr) atomicOr(d_has_nr, 1u);
                    if (!is_build && my_inact_p1 == 0u) my_inact_p1 = static_cast<uint32_t>(r) + 1u;
                    if (d_st != nullptr) d_st[r] = 1u;
                    if (d_tmp_hash != nullptr) d_tmp_hash[r] = 0ULL;
                } else {
                    bool bpass = true;
                    if (!is_build && bl.enabled) {
                        if (single_fixed) {
                            if (bl.has_zonemap && bl.build_row_count == 0ULL) {
                                bpass = false;
                            } else if (bloom_zm_signed &&
                                       (static_cast<int64_t>(k0_val) < bl.min_i64 ||
                                        static_cast<int64_t>(k0_val) > bl.max_i64)) {
                                bpass = false;
                            } else if (bl.d_words && bl.num_blocks > 0ULL &&
                                       !BloomBlockTest(bl.d_words, bl.num_blocks, h)) {
                                bpass = false;
                            }
                        } else if (dual_fixed) {
                            if (bl.d_words && bl.num_blocks > 0ULL &&
                                !BloomBlockTest(bl.d_words, bl.num_blocks, h)) {
                                bpass = false;
                            }
                        } else {
                            bpass = BloomPass(bl, keys, nk, r, h);
                        }
                    }
                    if (!bpass) {
                        if (my_inact_p1 == 0u) my_inact_p1 = static_cast<uint32_t>(r) + 1u;
                        if (d_st != nullptr) d_st[r] = 2u;
                        if (d_tmp_hash != nullptr) d_tmp_hash[r] = 0ULL;
                        ++my_pruned;
                    } else {
                        pass_row = true;
                        if (d_st != nullptr) d_st[r] = 0u;
                        if (d_tmp_hash != nullptr) d_tmp_hash[r] = h;
                        const uint32_t part = static_cast<uint32_t>((h >> sh) & pm);
                        atomicAdd(&s_hist[sub_off + part], 1u);
                    }
                }
            }
        }
        if (d_bloom_pass_bits != nullptr) {
            const JoinWaveMask bm = JoinWarpBallot(pass_row);
            if (ws == 64u) {
                if (lane == 0u) {
                    const uint64_t w_idx = (bb >> 6u) + static_cast<uint64_t>(wid);
                    if ((w_idx << 6u) < r_end) d_bloom_pass_bits[w_idx] = static_cast<uint64_t>(bm);
                }
            } else {
                if (lane == 0u) s_w32[wid] = static_cast<uint32_t>(bm);
                __syncthreads();
                if (tid < 4u) {
                    const uint64_t w_idx = (bb >> 6u) + static_cast<uint64_t>(tid);
                    if ((w_idx << 6u) < r_end) {
                        d_bloom_pass_bits[w_idx] =
                            static_cast<uint64_t>(s_w32[tid * 2u]) |
                            (static_cast<uint64_t>(s_w32[tid * 2u + 1u]) << 32u);
                    }
                }
                __syncthreads();
            }
        }
    }
    if (!is_build && my_inact_p1 != 0u) atomicMax(&s_has_inact, my_inact_p1);
    __syncthreads();

    const uint32_t g = gridDim.x;
    for (uint32_t p = tid; p < nparts; p += kBlockThreads) {
        uint32_t sum = s_hist[p];
        for (uint32_t c = 1u; c < copies; ++c) sum += s_hist[c * nparts + p];
        d_blk_hist[static_cast<size_t>(p) * g + blockIdx.x] = sum;
    }
    if (blockIdx.x == 0u && tid == 0u) {
        d_blk_hist[static_cast<size_t>(nparts) * g] = 0u;
    }
    if (!is_build && tid == 0u && s_has_inact != 0u && d_has_inact != nullptr) {
        atomicMax(d_has_inact, s_has_inact);
    }
    if (!is_build && bl.enabled && d_pruned != nullptr) {
        const uint64_t bp = BlockReduceSum256U64(my_pruned, s_pruned);
        if (tid == 0u && bp > 0ULL) atomicAdd(d_pruned, static_cast<U64>(bp));
    }
}

__global__ void J3ExtractPartOffsKernel(const uint32_t *d_blk_off, uint32_t nparts, uint32_t g,
                                        uint32_t *d_part_off) {
    TENZZA_HJ_GSTRIDE(p, static_cast<uint64_t>(nparts) + 1ULL) {
        d_part_off[p] = d_blk_off[static_cast<size_t>(p) * g];
    }
}

// Pass 2: Portable block-local SMEM offset scatter (0 global atomics).
// Mode 0: writes 8 B {hash32, row_id}.
// Mode 1: writes 8 B {key32, row_id} (0 extra VRAM/bandwidth, 100% L2-resident key!).
// Mode 2: writes SoA ({hash32, row_id}, key64) for 100% L2-resident 64-bit key partitions.
__global__ void J3BlockScatterKernel(const JoinKeyColumnDevice *keys, uint32_t nk, uint32_t ndfm,
                                     uint64_t rows, uint32_t pbits, uint8_t j3_key_mode,
                                     JoinBloomDev bl, const uint64_t *d_probe_fmask, bool is_build,
                                     const uint8_t *d_st, const uint64_t *d_tmp_hash,
                                     const uint64_t *d_bloom_pass_bits, const uint32_t *d_blk_off,
                                     J3PartEntry *d_entries, uint64_t *d_keys64_out) {
    __shared__ uint32_t s_cur[kJ3MaxParts];

    const uint32_t tid = threadIdx.x;
    const uint32_t nparts = 1u << pbits;
    const uint32_t sh = 64u - pbits;
    const uint32_t pm = nparts - 1u;
    const uint32_t g = gridDim.x;
    for (uint32_t p = tid; p < nparts; p += kBlockThreads) {
        s_cur[p] = d_blk_off[static_cast<size_t>(p) * g + blockIdx.x];
    }
    __syncthreads();

    uint64_t r_beg = 0ULL, r_end = 0ULL;
    J3BlockRowRange(rows, g, blockIdx.x, r_beg, r_end);

    if (d_tmp_hash != nullptr && j3_key_mode == 0u) {
        for (uint64_t r = r_beg + tid; r < r_end; r += kBlockThreads) {
            const uint64_t h = d_tmp_hash[r];
            if (h == 0ULL) continue;
            const uint32_t part = static_cast<uint32_t>((h >> sh) & pm);
            const uint32_t dst = atomicAdd(&s_cur[part], 1u);
            d_entries[dst] = {J3Hash32FromHash64(h), static_cast<uint32_t>(r)};
        }
        return;
    }

    const bool single_fixed =
        (nk == 1u && IsFixed64JoinKeyDType(keys[0].dtype) && ndfm == 0u &&
         keys[0].is_not_distinct_from == 0u);
    const bool dual_fixed =
        (nk == 2u && IsFixed64JoinKeyDType(keys[0].dtype) && IsFixed64JoinKeyDType(keys[1].dtype) &&
         ndfm == 0u && keys[0].is_not_distinct_from == 0u && keys[1].is_not_distinct_from == 0u);
    const JoinFixedKeyView k0 =
        (single_fixed || dual_fixed) ? MakeJoinFixedKeyView(keys[0]) : JoinFixedKeyView{};
    const JoinFixedKeyView k1 = dual_fixed ? MakeJoinFixedKeyView(keys[1]) : JoinFixedKeyView{};
    const bool need_bloom =
        !is_build && d_st == nullptr && d_bloom_pass_bits == nullptr && bl.enabled;
    const bool bloom_zm_signed =
        need_bloom && bl.has_zonemap && single_fixed &&
        (k0.dtype == TENZZA_DTYPE_I8 || k0.dtype == TENZZA_DTYPE_I16 ||
         k0.dtype == TENZZA_DTYPE_I32 || k0.dtype == TENZZA_DTYPE_I64);

    for (uint64_t r = r_beg + tid; r < r_end; r += kBlockThreads) {
        if (d_bloom_pass_bits != nullptr) {
            if (!RowIsValid(d_bloom_pass_bits, r)) continue;
        } else if (d_st != nullptr) {
            if (d_st[r] != 0u) continue;
        } else if (!is_build && d_probe_fmask != nullptr && !RowIsValid(d_probe_fmask, r)) {
            continue;
        }
        bool nr = false;
        uint64_t k0_val = 0ULL;
        uint64_t h = 0ULL;
        if (single_fixed) {
            k0_val = (d_bloom_pass_bits != nullptr) ? LoadCanonicalFixedKey64Fast(k0, r)
                                                    : ReadCanonicalFixedKey64Fast(k0, r, nr);
            if (nr) continue;
            h = HashSingleFixedKey(k0_val);
        } else if (dual_fixed) {
            k0_val = ReadCanonicalFixedKey64Fast(k0, r, nr);
            if (nr) continue;
            const uint64_t k1_val = ReadCanonicalFixedKey64Fast(k1, r, nr);
            if (nr) continue;
            h = HashDualFixedKeys(k0_val, k1_val);
        } else {
            h = HashMultiKeyRowCold(keys, nk, ndfm, r, nr);
            if (nr) continue;
        }
        if (need_bloom) {
            if (single_fixed) {
                if (bl.has_zonemap && bl.build_row_count == 0ULL) continue;
                if (bloom_zm_signed &&
                    (static_cast<int64_t>(k0_val) < bl.min_i64 ||
                     static_cast<int64_t>(k0_val) > bl.max_i64)) {
                    continue;
                }
                if (bl.d_words && bl.num_blocks > 0ULL &&
                    !BloomBlockTest(bl.d_words, bl.num_blocks, h)) {
                    continue;
                }
            } else if (dual_fixed) {
                if (bl.d_words && bl.num_blocks > 0ULL &&
                    !BloomBlockTest(bl.d_words, bl.num_blocks, h)) {
                    continue;
                }
            } else if (!BloomPass(bl, keys, nk, r, h)) {
                continue;
            }
        }
        const uint32_t part = static_cast<uint32_t>((h >> sh) & pm);
        const uint32_t dst = atomicAdd(&s_cur[part], 1u);
        if (j3_key_mode == 1u) {
            d_entries[dst] = {static_cast<uint32_t>(k0_val), static_cast<uint32_t>(r)};
        } else {
            d_entries[dst] = {J3Hash32FromHash64(h), static_cast<uint32_t>(r)};
            if (j3_key_mode == 2u) d_keys64_out[dst] = k0_val;
        }
    }
}

__global__ void J3InitChainSlotsKernel(J3ChainSlot8 *d_slots, uint64_t total_slots) {
    TENZZA_HJ_GSTRIDE(i, total_slots) { d_slots[i] = {0u, kEmptyRowId}; }
}

__device__ __forceinline__ uint32_t J3FindPartByBuildBlk(const J3WavePartDesc *parts, uint32_t np,
                                                         uint32_t blk) {
    uint32_t lo = 0u, hi = np;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (blk < parts[mid].build_blk_start) hi = mid;
        else if (blk >= parts[mid].build_blk_end) lo = mid + 1u;
        else return mid;
    }
    return np;
}

__device__ __forceinline__ uint32_t J3FindPartByProbeBlk(const J3WavePartDesc *parts, uint32_t np,
                                                         uint32_t blk) {
    uint32_t lo = 0u, hi = np;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (blk < parts[mid].probe_blk_start) hi = mid;
        else if (blk >= parts[mid].probe_blk_end) lo = mid + 1u;
        else return mid;
    }
    return np;
}

template <bool kDedup, uint8_t kKeyMode>
__global__ void J3BatchedBuildKernel(const J3WavePartDesc *parts, uint32_t num_parts,
                                     const J3PartEntry *d_b_entries, const uint64_t *d_b_keys64,
                                     const JoinKeyColumnDevice *bkeys, uint32_t nk, uint32_t ndfm,
                                     void *d_batch_ht, uint32_t *d_batch_dup,
                                     uint32_t *d_part_dups = nullptr,
                                     uint32_t *d_wave_any_dups = nullptr) {
    __shared__ uint32_t s_pidx;
    __shared__ uint32_t s_dups;
    if (threadIdx.x == 0u) {
        s_pidx = J3FindPartByBuildBlk(parts, num_parts, blockIdx.x);
        s_dups = 0u;
    }
    __syncthreads();
    const uint32_t pidx = s_pidx;
    if (pidx >= num_parts) return;

    const J3WavePartDesc pt = parts[pidx];
    if (pt.b_count == 0u) return;
    const uint32_t nblks = pt.build_blk_end - pt.build_blk_start;
    const uint32_t lblk = blockIdx.x - pt.build_blk_start;
    const uint32_t per_blk = (pt.b_count + nblks - 1u) / nblks;
    const uint32_t beg = lblk * per_blk;
    const uint32_t end = (beg + per_blk < pt.b_count) ? (beg + per_blk) : pt.b_count;

    const uint32_t mask = pt.ht_mask;
    if constexpr (kDedup) {
        auto *sl = static_cast<uint64_t *>(d_batch_ht) + pt.ht_slot_off;
        if constexpr (kKeyMode == 1u) {
            for (uint32_t i = beg + threadIdx.x; i < end; i += kBlockThreads) {
                const J3PartEntry be = d_b_entries[pt.b_start + i];
                const uint32_t key32 = be.hash32;
                const U64 claim =
                    (static_cast<U64>(key32) << 32u) | static_cast<U64>(be.row_id + 1u);
                uint32_t pos = J3HashKey32(key32) & mask;
                for (;;) {
                    U64 old = __hip_atomic_load(reinterpret_cast<const U64 *>(&sl[pos]),
                                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    if (old == 0ULL) {
                        old = atomicCAS(reinterpret_cast<U64 *>(&sl[pos]), 0ULL, claim);
                        if (old == 0ULL) break;
                    }
                    if (static_cast<uint32_t>(old >> 32u) == key32) break;
                    pos = (pos + 1u) & mask;
                }
            }
        } else if constexpr (kKeyMode == 2u) {
            const uint64_t *bk64 = d_b_keys64 + pt.b_start;
            for (uint32_t i = beg + threadIdx.x; i < end; i += kBlockThreads) {
                const J3PartEntry be = d_b_entries[pt.b_start + i];
                const uint64_t cur_k0 = bk64[i];
                const U64 claim = (static_cast<U64>(be.hash32) << 32u) | static_cast<U64>(i + 1u);
                uint32_t pos = be.hash32 & mask;
                for (;;) {
                    U64 old = __hip_atomic_load(reinterpret_cast<const U64 *>(&sl[pos]),
                                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    if (old == 0ULL) {
                        old = atomicCAS(reinterpret_cast<U64 *>(&sl[pos]), 0ULL, claim);
                        if (old == 0ULL) break;
                    }
                    if (static_cast<uint32_t>(old >> 32u) == be.hash32) {
                        const uint32_t rep_local = static_cast<uint32_t>(old) - 1u;
                        if (bk64[rep_local] == cur_k0) break;
                    }
                    pos = (pos + 1u) & mask;
                }
            }
        } else {
            const bool single_fixed =
                (nk == 1u && IsFixed64JoinKeyDType(bkeys[0].dtype) && ndfm == 0u &&
                 bkeys[0].is_not_distinct_from == 0u);
            const bool dual_fixed =
                (nk == 2u && IsFixed64JoinKeyDType(bkeys[0].dtype) &&
                 IsFixed64JoinKeyDType(bkeys[1].dtype) && ndfm == 0u &&
                 bkeys[0].is_not_distinct_from == 0u && bkeys[1].is_not_distinct_from == 0u);
            const JoinFixedKeyView bk0 =
                (single_fixed || dual_fixed) ? MakeJoinFixedKeyView(bkeys[0]) : JoinFixedKeyView{};
            const JoinFixedKeyView bk1 =
                dual_fixed ? MakeJoinFixedKeyView(bkeys[1]) : JoinFixedKeyView{};
            for (uint32_t i = beg + threadIdx.x; i < end; i += kBlockThreads) {
                const J3PartEntry be = d_b_entries[pt.b_start + i];
                const U64 claim =
                    (static_cast<U64>(be.hash32) << 32u) | static_cast<U64>(be.row_id + 1u);
                const uint64_t cur_k0 =
                    (single_fixed || dual_fixed) ? LoadCanonicalFixedKey64Fast(bk0, be.row_id) : 0ULL;
                const uint64_t cur_k1 =
                    dual_fixed ? LoadCanonicalFixedKey64Fast(bk1, be.row_id) : 0ULL;
                uint32_t pos = be.hash32 & mask;
                for (;;) {
                    U64 old = __hip_atomic_load(reinterpret_cast<const U64 *>(&sl[pos]),
                                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    if (old == 0ULL) {
                        old = atomicCAS(reinterpret_cast<U64 *>(&sl[pos]), 0ULL, claim);
                        if (old == 0ULL) break;
                    }
                    if (static_cast<uint32_t>(old >> 32u) == be.hash32) {
                        const uint32_t rep = static_cast<uint32_t>(old) - 1u;
                        const bool eq = single_fixed
                            ? (LoadCanonicalFixedKey64Fast(bk0, rep) == cur_k0)
                            : (dual_fixed
                                   ? (LoadCanonicalFixedKey64Fast(bk0, rep) == cur_k0 &&
                                      LoadCanonicalFixedKey64Fast(bk1, rep) == cur_k1)
                                   : VerifyJoinRowPairExact(bkeys, rep, bkeys, be.row_id, nk, ndfm));
                        if (eq) break;
                    }
                    pos = (pos + 1u) & mask;
                }
            }
        }
    } else {
        auto *sl = static_cast<J3ChainSlot8 *>(d_batch_ht) + pt.ht_slot_off;
        uint32_t *dn = d_batch_dup + pt.dup_off;
        uint32_t local_dups = 0u;
        for (uint32_t i = beg + threadIdx.x; i < end; i += kBlockThreads) {
            const J3PartEntry be = d_b_entries[pt.b_start + i];
            if constexpr (kKeyMode == 1u) {
                const uint32_t key32 = be.hash32;
                if (key32 == 0u) {
                    const uint32_t prev = atomicExch(&sl[mask + 1u].head, i);
                    dn[i] = prev;
                    if (prev != kEmptyRowId) ++local_dups;
                    continue;
                }
                uint32_t pos = J3HashKey32(key32) & mask;
                for (;;) {
                    const uint32_t oh = atomicCAS(&sl[pos].hash32, 0u, key32);
                    if (oh == 0u || oh == key32) {
                        const uint32_t prev = atomicExch(&sl[pos].head, i);
                        dn[i] = prev;
                        if (prev != kEmptyRowId) ++local_dups;
                        break;
                    }
                    pos = (pos + 1u) & mask;
                }
            } else {
                uint32_t pos = be.hash32 & mask;
                for (;;) {
                    const uint32_t oh = atomicCAS(&sl[pos].hash32, 0u, be.hash32);
                    if (oh == 0u || oh == be.hash32) {
                        const uint32_t prev = atomicExch(&sl[pos].head, i);
                        dn[i] = prev;
                        if (prev != kEmptyRowId) ++local_dups;
                        break;
                    }
                    pos = (pos + 1u) & mask;
                }
            }
        }
        if (d_part_dups != nullptr) {
            if (local_dups > 0u) atomicAdd(&s_dups, local_dups);
            __syncthreads();
            if (threadIdx.x == 0u && s_dups > 0u) {
                atomicAdd(&d_part_dups[pidx], s_dups);
                if (d_wave_any_dups != nullptr) atomicOr(d_wave_any_dups, 1u);
            }
        }
    }
}

__device__ inline int J3CheckTailAndResidual(const CoreProbeParams &pm, uint64_t bo,
                                             uint64_t prow) {
    if (pm.tail_count && !MatchJoinKeyTail(pm, bo, prow)) return 0;
    if (pm.res_expr == nullptr) return 1;
    const int32_t rids[2] = {static_cast<int32_t>(bo), static_cast<int32_t>(prow)};
    return EvalResidual3Valued(pm.res_expr, pm.cols, rids, pm.ovf_flag);
}

__device__ inline int J3CheckCandidate(const CoreProbeParams &pm, uint64_t bo, uint64_t prow,
                                       bool single_fixed, bool dual_fixed,
                                       const JoinFixedKeyView &bkey0, uint64_t probe_k0,
                                       const JoinFixedKeyView &bkey1, uint64_t probe_k1) {
    if (single_fixed) {
        if (LoadCanonicalFixedKey64Fast(bkey0, bo) != probe_k0) return 0;
    } else if (dual_fixed) {
        if (LoadCanonicalFixedKey64Fast(bkey0, bo) != probe_k0 ||
            LoadCanonicalFixedKey64Fast(bkey1, bo) != probe_k1) return 0;
    } else if (!VerifyJoinRowPairExactCold(pm.bkeys, bo, pm.pkeys, prow, pm.nk, pm.ndf_mask)) {
        return 0;
    }
    return J3CheckTailAndResidual(pm, bo, prow);
}

template <bool kDedup, bool kBitmaskOut, uint8_t kKeyMode>
__global__ void J3BatchedProbeKernel(const J3WavePartDesc *parts, uint32_t num_parts,
                                     const J3PartEntry *d_b_entries, const uint64_t *d_b_keys64,
                                     const J3PartEntry *d_p_entries, const uint64_t *d_p_keys64,
                                     const void *d_batch_ht, const uint32_t *d_batch_dup,
                                     CoreProbeParams pm, uint32_t *d_max_chain) {
    __shared__ uint32_t s_pidx;
    __shared__ JoinBlockScanSmem s_scan;
    __shared__ uint64_t s_red[kBitmaskOut ? kBlockThreads : 1u];

    if (threadIdx.x == 0u) s_pidx = J3FindPartByProbeBlk(parts, num_parts, blockIdx.x);
    __syncthreads();
    const uint32_t pidx = s_pidx;
    if (pidx >= num_parts) return;

    const J3WavePartDesc pt = parts[pidx];
    if (pt.p_count == 0u) return;

    const uint32_t nblks = pt.probe_blk_end - pt.probe_blk_start;
    const uint32_t lblk = blockIdx.x - pt.probe_blk_start;
    const uint32_t per_blk =
        ((pt.p_count + nblks - 1u) / nblks + kBlockThreads - 1u) & ~(kBlockThreads - 1u);
    const uint32_t slice_beg = lblk * per_blk;
    if (slice_beg >= pt.p_count) return;
    const uint32_t slice_end =
        (slice_beg + per_blk < pt.p_count) ? (slice_beg + per_blk) : pt.p_count;

    const bool single_fixed =
        (kKeyMode == 0u) && (pm.nk == 1u && IsFixed64JoinKeyDType(pm.pkeys[0].dtype) &&
                             pm.pkeys[0].dtype == pm.bkeys[0].dtype && pm.ndf_mask == 0u &&
                             pm.pkeys[0].is_not_distinct_from == 0u &&
                             pm.bkeys[0].is_not_distinct_from == 0u);
    const bool dual_fixed =
        (kKeyMode == 0u) &&
        (pm.nk == 2u && IsFixed64JoinKeyDType(pm.pkeys[0].dtype) &&
         IsFixed64JoinKeyDType(pm.pkeys[1].dtype) && pm.pkeys[0].dtype == pm.bkeys[0].dtype &&
         pm.pkeys[1].dtype == pm.bkeys[1].dtype && pm.ndf_mask == 0u &&
         pm.pkeys[0].is_not_distinct_from == 0u && pm.bkeys[0].is_not_distinct_from == 0u &&
         pm.pkeys[1].is_not_distinct_from == 0u && pm.bkeys[1].is_not_distinct_from == 0u);
    const JoinFixedKeyView pkey0 =
        (single_fixed || dual_fixed) ? MakeJoinFixedKeyView(pm.pkeys[0]) : JoinFixedKeyView{};
    const JoinFixedKeyView bkey0 =
        (single_fixed || dual_fixed) ? MakeJoinFixedKeyView(pm.bkeys[0]) : JoinFixedKeyView{};
    const JoinFixedKeyView pkey1 =
        dual_fixed ? MakeJoinFixedKeyView(pm.pkeys[1]) : JoinFixedKeyView{};
    const JoinFixedKeyView bkey1 =
        dual_fixed ? MakeJoinFixedKeyView(pm.bkeys[1]) : JoinFixedKeyView{};

    const bool b_null = pm.b_has_null && (*pm.b_has_null != 0u);
    uint32_t *u32_out_mask = kBitmaskOut ? reinterpret_cast<uint32_t *>(pm.bitmask_out) : nullptr;
    uint32_t l_max_chain = 0u;
    uint64_t my_cnt = 0ULL;

    const auto *ht_dedup =
        kDedup ? (static_cast<const uint64_t *>(d_batch_ht) + pt.ht_slot_off) : nullptr;
    const auto *ht_chain =
        (!kDedup) ? (static_cast<const J3ChainSlot8 *>(d_batch_ht) + pt.ht_slot_off) : nullptr;
    const uint32_t *dn = (!kDedup && pt.b_count > 0u) ? (d_batch_dup + pt.dup_off) : nullptr;
    const J3PartEntry *b_part = d_b_entries + pt.b_start;
    const uint64_t *b_k64_part = (kKeyMode == 2u) ? (d_b_keys64 + pt.b_start) : nullptr;

    auto eval_candidate = [&](uint32_t cur, uint64_t prow, uint64_t pk0, uint64_t pk1,
                              uint64_t &bo_out) -> int {
        if constexpr (kKeyMode == 1u) {
            bo_out = static_cast<uint64_t>(b_part[cur].row_id);
            return J3CheckTailAndResidual(pm, bo_out, prow);
        } else if constexpr (kKeyMode == 2u) {
            if (b_k64_part[cur] != pk0) return 0;
            bo_out = static_cast<uint64_t>(b_part[cur].row_id);
            return J3CheckTailAndResidual(pm, bo_out, prow);
        } else {
            bo_out = static_cast<uint64_t>(b_part[cur].row_id);
            return J3CheckCandidate(pm, bo_out, prow, single_fixed, dual_fixed, bkey0, pk0, bkey1,
                                    pk1);
        }
    };

    auto lookup_chain_head = [&](uint32_t key_or_h32) -> uint32_t {
        if constexpr (kKeyMode == 1u) {
            if (key_or_h32 == 0u) return ht_chain[pt.ht_mask + 1u].head;
            for (uint32_t pos = J3HashKey32(key_or_h32) & pt.ht_mask;;
                 pos = (pos + 1u) & pt.ht_mask) {
                const J3ChainSlot8 sl = ht_chain[pos];
                if (sl.hash32 == 0u) return kEmptyRowId;
                if (sl.hash32 == key_or_h32) return sl.head;
            }
        } else {
            for (uint32_t pos = key_or_h32 & pt.ht_mask;; pos = (pos + 1u) & pt.ht_mask) {
                const J3ChainSlot8 sl = ht_chain[pos];
                if (sl.hash32 == 0u) return kEmptyRowId;
                if (sl.hash32 == key_or_h32) return sl.head;
            }
        }
    };

    auto lookup_dedup = [&](uint32_t key_or_h32, uint64_t prow, uint64_t pk0, uint64_t pk1,
                            int32_t &first_b_out) -> uint32_t {
        if constexpr (kKeyMode == 1u) {
            for (uint32_t pos = J3HashKey32(key_or_h32) & pt.ht_mask;;
                 pos = (pos + 1u) & pt.ht_mask) {
                const uint64_t w = ht_dedup[pos];
                if (w == 0ULL) return 0u;
                if (static_cast<uint32_t>(w >> 32u) == key_or_h32) {
                    first_b_out = static_cast<int32_t>(static_cast<uint32_t>(w) - 1u);
                    return 1u;
                }
            }
        } else if constexpr (kKeyMode == 2u) {
            for (uint32_t pos = key_or_h32 & pt.ht_mask;; pos = (pos + 1u) & pt.ht_mask) {
                const uint64_t w = ht_dedup[pos];
                if (w == 0ULL) return 0u;
                if (static_cast<uint32_t>(w >> 32u) == key_or_h32) {
                    const uint32_t rep_local = static_cast<uint32_t>(w) - 1u;
                    if (b_k64_part[rep_local] == pk0) {
                        first_b_out = static_cast<int32_t>(b_part[rep_local].row_id);
                        return 1u;
                    }
                }
            }
        } else {
            for (uint32_t pos = key_or_h32 & pt.ht_mask;; pos = (pos + 1u) & pt.ht_mask) {
                const uint64_t w = ht_dedup[pos];
                if (w == 0ULL) return 0u;
                if (static_cast<uint32_t>(w >> 32u) == key_or_h32) {
                    const uint64_t bo = static_cast<uint64_t>(static_cast<uint32_t>(w) - 1u);
                    const bool eq = single_fixed
                        ? (LoadCanonicalFixedKey64Fast(bkey0, bo) == pk0)
                        : (dual_fixed
                               ? (LoadCanonicalFixedKey64Fast(bkey0, bo) == pk0 &&
                                  LoadCanonicalFixedKey64Fast(bkey1, bo) == pk1)
                               : VerifyJoinRowPairExactCold(pm.bkeys, bo, pm.pkeys, prow, pm.nk,
                                                            pm.ndf_mask));
                    if (eq) {
                        first_b_out = static_cast<int32_t>(bo);
                        return 1u;
                    }
                }
            }
        }
    };

    if constexpr (!kBitmaskOut) {
        if (pm.join_kind != TENZZA_JOIN_MARK) {
            // Low-register 1-row/thread pair output with 2-barrier warp-shuffle block scan and
            // 4-match per-row register buffering (zero local-memory spill, eliminates 2nd chain
            // traversal & duplicate residual eval for all 1..4 match rows).
            const uint32_t aligned_end =
                slice_beg + ((slice_end - slice_beg + kBlockThreads - 1u) / kBlockThreads) * kBlockThreads;
            uint32_t tile_iter = 0u;
            for (uint32_t base = slice_beg; base < aligned_end; base += kBlockThreads, ++tile_iter) {
                const uint32_t li = base + threadIdx.x;
                const bool act = (li < slice_end);
                uint64_t prow = 0ULL;
                uint64_t pk0 = 0ULL, pk1 = 0ULL;
                uint32_t head = kEmptyRowId;
                uint32_t hit_mask = 0u;
                int32_t b0 = -1, b1 = -1, b2 = -1, b3 = -1;
                uint32_t emit = 0u;

                if (act) {
                    const J3PartEntry pe = d_p_entries[pt.p_start + li];
                    prow = static_cast<uint64_t>(pe.row_id);
                    uint32_t mcnt = 0u;
                    if (pt.b_count > 0u) {
                        if constexpr (kKeyMode == 2u) {
                            pk0 = d_p_keys64[pt.p_start + li];
                        } else if constexpr (kKeyMode == 0u) {
                            if (single_fixed || dual_fixed) pk0 = LoadCanonicalFixedKey64Fast(pkey0, prow);
                            if (dual_fixed) pk1 = LoadCanonicalFixedKey64Fast(pkey1, prow);
                        }
                        if constexpr (kDedup) {
                            mcnt = lookup_dedup(pe.hash32, prow, pk0, pk1, b0);
                            if (mcnt > l_max_chain) l_max_chain = mcnt;
                        } else {
                            head = lookup_chain_head(pe.hash32);
                            uint32_t clen = 0u;
                            for (uint32_t cur = head; cur != kEmptyRowId; cur = dn[cur]) {
                                uint64_t bo = 0ULL;
                                const int rv = eval_candidate(cur, prow, pk0, pk1, bo);
                                if (rv == 1) {
                                    if (clen < 32u) hit_mask |= (1u << clen);
                                    if (mcnt == 0u) b0 = static_cast<int32_t>(bo);
                                    else if (mcnt == 1u) b1 = static_cast<int32_t>(bo);
                                    else if (mcnt == 2u) b2 = static_cast<int32_t>(bo);
                                    else if (mcnt == 3u) b3 = static_cast<int32_t>(bo);
                                    ++mcnt;
                                    if (pm.bmatched_bits &&
                                        (pm.join_kind == TENZZA_JOIN_RIGHT ||
                                         pm.join_kind == TENZZA_JOIN_FULL)) {
                                        const uint64_t wi = bo >> 5u;
                                        const uint32_t bit = 1u << (static_cast<uint32_t>(bo) & 31u);
                                        if ((pm.bmatched_bits[wi] & bit) == 0u) {
                                            atomicOr(&pm.bmatched_bits[wi], bit);
                                        }
                                    }
                                    if (pm.join_kind == TENZZA_JOIN_SEMI ||
                                        pm.join_kind == TENZZA_JOIN_ANTI) {
                                        ++clen;
                                        break;
                                    }
                                    if (pm.join_kind == TENZZA_JOIN_SINGLE && mcnt > 1u) {
                                        atomicOr(pm.single_err, 1u);
                                        ++clen;
                                        break;
                                    }
                                }
                                ++clen;
                            }
                            if (clen > l_max_chain) l_max_chain = clen;
                        }
                    }
                    emit =
                        (pm.join_kind == TENZZA_JOIN_INNER || pm.join_kind == TENZZA_JOIN_RIGHT)
                            ? mcnt
                            : ((pm.join_kind == TENZZA_JOIN_LEFT || pm.join_kind == TENZZA_JOIN_FULL)
                                   ? (mcnt ? mcnt : 1u)
                                   : ((pm.join_kind == TENZZA_JOIN_SEMI)
                                          ? (mcnt ? 1u : 0u)
                                          : ((pm.join_kind == TENZZA_JOIN_ANTI)
                                                 ? (mcnt ? 0u : 1u)
                                                 : ((mcnt <= 1u) ? 1u : 0u))));
                    if (pm.join_kind == TENZZA_JOIN_ANTI) b0 = -1;
                }

                uint32_t bt = 0u, flags_unused = 0u;
                uint64_t base_out = 0ULL;
                const uint32_t mo = BlockExclScan256Reserve(
                    emit, 0u, tile_iter & 1u, s_scan, pm.write_pos, bt, flags_unused, base_out);
                if (emit > 0u) {
                    uint64_t d = base_out + mo;
                    const int32_t pi = static_cast<int32_t>(prow);
                    if (emit <= 4u) {
                        if (d < pm.max_out_cap) {
                            pm.p_out[d] = pi;
                            if (pm.b_out) pm.b_out[d] = b0;
                        }
                        ++d;
                        if constexpr (!kDedup) {
                            if (emit >= 2u) {
                                if (d < pm.max_out_cap) {
                                    pm.p_out[d] = pi;
                                    if (pm.b_out) pm.b_out[d] = b1;
                                }
                                ++d;
                            }
                            if (emit >= 3u) {
                                if (d < pm.max_out_cap) {
                                    pm.p_out[d] = pi;
                                    if (pm.b_out) pm.b_out[d] = b2;
                                }
                                ++d;
                            }
                            if (emit >= 4u) {
                                if (d < pm.max_out_cap) {
                                    pm.p_out[d] = pi;
                                    if (pm.b_out) pm.b_out[d] = b3;
                                }
                            }
                        }
                    } else if constexpr (!kDedup) {
                        uint32_t step = 0u;
                        for (uint32_t cur = head; cur != kEmptyRowId; cur = dn[cur], ++step) {
                            if (step < 32u) {
                                if ((hit_mask >> step) & 1u) {
                                    if (d < pm.max_out_cap) {
                                        pm.p_out[d] = pi;
                                        if (pm.b_out) pm.b_out[d] = static_cast<int32_t>(b_part[cur].row_id);
                                    }
                                    ++d;
                                }
                            } else {
                                uint64_t bo = 0ULL;
                                if (eval_candidate(cur, prow, pk0, pk1, bo) == 1) {
                                    if (d < pm.max_out_cap) {
                                        pm.p_out[d] = pi;
                                        if (pm.b_out) pm.b_out[d] = static_cast<int32_t>(bo);
                                    }
                                    ++d;
                                }
                            }
                        }
                    }
                }
            }
            if (l_max_chain > 0u && d_max_chain != nullptr) atomicMax(d_max_chain, l_max_chain);
            return;
        }
    }

    const uint32_t aligned_end =
        slice_beg + ((slice_end - slice_beg + kBlockThreads - 1u) / kBlockThreads) * kBlockThreads;
    for (uint32_t base = slice_beg; base < aligned_end; base += kBlockThreads) {
        const uint32_t li = base + threadIdx.x;
        const bool act = (li < slice_end);
        if (!act) continue;

        const J3PartEntry pe = d_p_entries[pt.p_start + li];
        const uint64_t prow = static_cast<uint64_t>(pe.row_id);
        uint64_t probe_k0 = 0ULL, probe_k1 = 0ULL;
        uint32_t mcnt = 0u;
        int32_t first_b = -1;
        bool saw_rnull = false;

        if (pt.b_count > 0u) {
            if constexpr (kKeyMode == 2u) {
                probe_k0 = d_p_keys64[pt.p_start + li];
            } else if constexpr (kKeyMode == 0u) {
                if (single_fixed || dual_fixed) probe_k0 = LoadCanonicalFixedKey64Fast(pkey0, prow);
                if (dual_fixed) probe_k1 = LoadCanonicalFixedKey64Fast(pkey1, prow);
            }
            if constexpr (kDedup) {
                mcnt = lookup_dedup(pe.hash32, prow, probe_k0, probe_k1, first_b);
                if (mcnt > l_max_chain) l_max_chain = mcnt;
            } else {
                const uint32_t head = lookup_chain_head(pe.hash32);
                uint32_t clen = 0u;
                for (uint32_t cur = head; cur != kEmptyRowId; cur = dn[cur]) {
                    ++clen;
                    uint64_t bo = 0ULL;
                    const int rv = eval_candidate(cur, prow, probe_k0, probe_k1, bo);
                    if (rv == 1) {
                        if (mcnt == 0u) first_b = static_cast<int32_t>(bo);
                        ++mcnt;
                        if (pm.bmatched_bits &&
                            (pm.join_kind == TENZZA_JOIN_RIGHT || pm.join_kind == TENZZA_JOIN_FULL)) {
                            const uint64_t wi = bo >> 5u;
                            const uint32_t bit = 1u << (static_cast<uint32_t>(bo) & 31u);
                            if ((pm.bmatched_bits[wi] & bit) == 0u) {
                                atomicOr(&pm.bmatched_bits[wi], bit);
                            }
                        }
                        if (pm.join_kind == TENZZA_JOIN_SEMI || pm.join_kind == TENZZA_JOIN_ANTI ||
                            pm.join_kind == TENZZA_JOIN_MARK) {
                            break;
                        }
                        if (pm.join_kind == TENZZA_JOIN_SINGLE && mcnt > 1u) {
                            atomicOr(pm.single_err, 1u);
                            break;
                        }
                    } else if (rv < 0) {
                        saw_rnull = true;
                    }
                }
                if (clen > l_max_chain) l_max_chain = clen;
            }
        }

        if (pm.join_kind == TENZZA_JOIN_MARK) {
            pm.mark_vals[prow] = (pm.build_rows > 0ULL && mcnt > 0u) ? 1u : 0u;
            if (pm.mark_vb) {
                pm.mark_vb[prow] =
                    (pm.build_rows == 0ULL || mcnt > 0u || !(b_null || saw_rnull)) ? 1u : 0u;
            }
        } else if constexpr (kBitmaskOut) {
            const bool keep = (pm.join_kind == TENZZA_JOIN_SEMI) ? (mcnt > 0u) : (mcnt == 0u);
            if (keep) {
                atomicOr(&u32_out_mask[prow >> 5u], 1u << (prow & 31u));
                ++my_cnt;
            }
        }
    }

    if (l_max_chain > 0u && d_max_chain != nullptr) atomicMax(d_max_chain, l_max_chain);
    if constexpr (kBitmaskOut) {
        const uint64_t bm = BlockReduceSum256U64(my_cnt, s_red);
        if (threadIdx.x == 0u && bm > 0ULL) atomicAdd(pm.write_pos, static_cast<U64>(bm));
    }
}

template <uint8_t kKeyMode>
inline void LaunchJ3WaveBuildByKeyMode(bool dedup_build, uint32_t build_blks,
                                       const J3WavePartDesc *d_wp, uint32_t num_parts,
                                       const J3PartEntry *d_b_entries, const uint64_t *d_b_keys64,
                                       void *d_batch_ht, uint32_t *d_batch_dup,
                                       const CoreProbeParams &pm, uint32_t *d_part_dups,
                                       uint32_t *d_wave_any_dups, hipStream_t st) {
    if (build_blks == 0u) return;
    if (dedup_build) {
        J3BatchedBuildKernel<true, kKeyMode><<<build_blks, kBlockThreads, 0, st>>>(
            d_wp, num_parts, d_b_entries, d_b_keys64, pm.bkeys, pm.nk, pm.ndf_mask, d_batch_ht,
            nullptr, nullptr, nullptr);
    } else {
        J3BatchedBuildKernel<false, kKeyMode><<<build_blks, kBlockThreads, 0, st>>>(
            d_wp, num_parts, d_b_entries, d_b_keys64, pm.bkeys, pm.nk, pm.ndf_mask, d_batch_ht,
            d_batch_dup, d_part_dups, d_wave_any_dups);
    }
}

template <uint8_t kKeyMode>
inline void LaunchJ3WaveProbeByKeyMode(bool dedup_build, bool bitmask_out, uint32_t probe_blks,
                                       const J3WavePartDesc *d_wp, uint32_t num_parts,
                                       const J3PartEntry *d_b_entries, const uint64_t *d_b_keys64,
                                       const J3PartEntry *d_p_entries, const uint64_t *d_p_keys64,
                                       void *d_batch_ht, uint32_t *d_batch_dup,
                                       const CoreProbeParams &pm, uint32_t *d_max_chain,
                                       hipStream_t st) {
    if (probe_blks == 0u) return;
    if (dedup_build) {
        if (bitmask_out) {
            J3BatchedProbeKernel<true, true, kKeyMode><<<probe_blks, kBlockThreads, 0, st>>>(
                d_wp, num_parts, d_b_entries, d_b_keys64, d_p_entries, d_p_keys64, d_batch_ht,
                nullptr, pm, d_max_chain);
        } else {
            J3BatchedProbeKernel<true, false, kKeyMode><<<probe_blks, kBlockThreads, 0, st>>>(
                d_wp, num_parts, d_b_entries, d_b_keys64, d_p_entries, d_p_keys64, d_batch_ht,
                nullptr, pm, d_max_chain);
        }
    } else {
        if (bitmask_out) {
            J3BatchedProbeKernel<false, true, kKeyMode><<<probe_blks, kBlockThreads, 0, st>>>(
                d_wp, num_parts, d_b_entries, d_b_keys64, d_p_entries, d_p_keys64, d_batch_ht,
                d_batch_dup, pm, d_max_chain);
        } else {
            J3BatchedProbeKernel<false, false, kKeyMode><<<probe_blks, kBlockThreads, 0, st>>>(
                d_wp, num_parts, d_b_entries, d_b_keys64, d_p_entries, d_p_keys64, d_batch_ht,
                d_batch_dup, pm, d_max_chain);
        }
    }
}

template <bool kBitmaskOut>
__global__ void J3InactiveProbesKernel(const uint8_t *pst, CoreProbeParams pm) {
    __shared__ uint32_t s_scan[(!kBitmaskOut) ? kBlockScanSmemLen : 1u];
    __shared__ uint64_t s_red[kBlockThreads];
    __shared__ uint64_t s_base;
    __shared__ uint64_t s_blk_total;

    const uint32_t tid = threadIdx.x;
    const uint64_t rows_per_blk = (pm.probe_rows + gridDim.x - 1ULL) / gridDim.x;
    const uint64_t r_beg = static_cast<uint64_t>(blockIdx.x) * rows_per_blk;
    const uint64_t r_end = (r_beg + rows_per_blk < pm.probe_rows) ? (r_beg + rows_per_blk) : pm.probe_rows;
    if (r_beg >= r_end) return;

    const bool bn = pm.b_has_null && (*pm.b_has_null != 0u);
    const bool emits = (pm.join_kind == TENZZA_JOIN_LEFT || pm.join_kind == TENZZA_JOIN_FULL ||
                        pm.join_kind == TENZZA_JOIN_ANTI || pm.join_kind == TENZZA_JOIN_SINGLE);

    if (pm.join_kind == TENZZA_JOIN_MARK) {
        for (uint64_t p = r_beg + tid; p < r_end; p += kBlockThreads) {
            const uint8_t st = pst[p];
            if (st == 1u || st == 2u) {
                pm.mark_vals[p] = 0u;
                if (pm.mark_vb) pm.mark_vb[p] = (pm.build_rows == 0ULL || (st != 1u && !bn)) ? 1u : 0u;
            }
        }
        return;
    }

    if constexpr (kBitmaskOut) {
        if (pm.join_kind != TENZZA_JOIN_ANTI) return;
        uint32_t *u32_out_mask = reinterpret_cast<uint32_t *>(pm.bitmask_out);
        uint64_t my_cnt = 0ULL;
        for (uint64_t p = r_beg + tid; p < r_end; p += kBlockThreads) {
            const uint8_t st = pst[p];
            if (st == 1u || st == 2u) {
                atomicOr(&u32_out_mask[p >> 5u], 1u << (p & 31u));
                ++my_cnt;
            }
        }
        const uint64_t bm = BlockReduceSum256U64(my_cnt, s_red);
        if (tid == 0u && bm > 0ULL) atomicAdd(pm.write_pos, static_cast<U64>(bm));
        return;
    } else {
        if (!emits) return;
        // Pass 1: count inactive rows across this block's contiguous slice -> ONE global atomicAdd/block.
        uint64_t my_inact = 0ULL;
        for (uint64_t p = r_beg + tid; p < r_end; p += kBlockThreads) {
            const uint8_t st = pst[p];
            if (st == 1u || st == 2u) ++my_inact;
        }
        const uint64_t blk_total = BlockReduceSum256U64(my_inact, s_red);
        if (tid == 0u) {
            s_blk_total = blk_total;
            s_base = blk_total ? static_cast<uint64_t>(atomicAdd(pm.write_pos, static_cast<U64>(blk_total))) : 0ULL;
        }
        __syncthreads();
        const uint64_t tot = s_blk_total;
        if (tot == 0ULL) return;

        // Fast path: 100%-inactive block writes coalesced directly with zero scans.
        if (tot == (r_end - r_beg)) {
            for (uint64_t p = r_beg + tid; p < r_end; p += kBlockThreads) {
                const uint64_t dst = s_base + (p - r_beg);
                if (dst < pm.max_out_cap) {
                    pm.p_out[dst] = static_cast<int32_t>(p);
                    if (pm.b_out) pm.b_out[dst] = -1;
                }
            }
            return;
        }

        // Partial-inactive block: SMEM-only exclusive scan per tile (0 global atomics in loop).
        uint64_t cur_base = s_base;
        const uint64_t span = r_end - r_beg;
        const uint64_t alim = r_beg + ((span + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
        for (uint64_t bb = r_beg; bb < alim; bb += kBlockThreads) {
            const uint64_t p = bb + tid;
            const bool inact = (p < r_end) && (pst[p] == 1u || pst[p] == 2u);
            uint32_t bt = 0u;
            const uint32_t mo = BlockExclScan256(inact ? 1u : 0u, s_scan, bt);
            if (inact && cur_base + mo < pm.max_out_cap) {
                pm.p_out[cur_base + mo] = static_cast<int32_t>(p);
                if (pm.b_out) pm.b_out[cur_base + mo] = -1;
            }
            cur_base += bt;
            __syncthreads();
        }
    }
}

__global__ void J3PackStageScatterKernel(const uint32_t *d_rids, const uint64_t *d_hashes,
                                         uint64_t n, const JoinKeyColumnDevice *keys,
                                         uint8_t j3_key_mode, J3PartEntry *d_entries,
                                         uint64_t *d_keys64_out) {
    const JoinFixedKeyView k0 = (j3_key_mode != 0u) ? MakeJoinFixedKeyView(keys[0]) : JoinFixedKeyView{};
    TENZZA_HJ_GSTRIDE(i, n) {
        const uint32_t r = d_rids[i];
        if (j3_key_mode == 1u) {
            d_entries[i] = {static_cast<uint32_t>(LoadCanonicalFixedKey64Fast(k0, r)), r};
        } else {
            // RadixScatter buckets by the low pbits of d_hashes[i]; use the independent
            // upper 32 bits for Phase-2 open-addressing partition hash probes.
            d_entries[i] = {J3Hash32FromHash64(d_hashes[i] >> 32u), r};
            if (j3_key_mode == 2u) d_keys64_out[i] = LoadCanonicalFixedKey64Fast(k0, r);
        }
    }
}

} // namespace

int32_t ExecuteCoreJ3Partitioned(const TenzzaJoinPlanDesc *plan, uint64_t brows, uint64_t prows,
                                 bool dedup_build, bool bitmask_out, bool need_inactive,
                                 bool cache_hashes, uint8_t j3_key_mode, uint32_t pbits,
                                 uint32_t b_hist_blks, uint32_t p_hist_blks, size_t scan_tb,
                                 CoreProbeParams &pm, uint32_t *d_u32, U64 *d_u64,
                                 BumpAlloc &ba, OwnedTempPool &fb, hipStream_t st, int32_t dev) {
    const uint32_t nparts = 1u << pbits;
    const size_t b_hist_n = static_cast<size_t>(nparts) * b_hist_blks + 1u;
    const size_t p_hist_n = static_cast<size_t>(nparts) * p_hist_blks + 1u;
    const size_t max_hist_n = std::max(b_hist_n, p_hist_n);
    const uint64_t max_rows = std::max(brows, prows);

    auto *d_b_entries = ba.Alloc<J3PartEntry>(brows);
    auto *d_p_entries = ba.Alloc<J3PartEntry>(prows);
    auto *d_b_keys64 = (j3_key_mode == 2u) ? ba.Alloc<uint64_t>(brows) : nullptr;
    auto *d_p_keys64 = (j3_key_mode == 2u) ? ba.Alloc<uint64_t>(prows) : nullptr;
    auto *d_ps = need_inactive ? ba.Alloc<uint8_t>(prows) : nullptr;
    auto *d_wparts = ba.Alloc<J3WavePartDesc>(nparts);
    auto *d_has_inact = need_inactive ? ba.Alloc<uint32_t>(4u) : nullptr;
    TENZZA_HJ_CHK(!d_b_entries || !d_p_entries ||
                (j3_key_mode == 2u && (!d_b_keys64 || !d_p_keys64)) ||
                (need_inactive && (!d_ps || !d_has_inact)) || !d_wparts,
                TENZZA_JOIN_ERR_DEVICE_ALLOC);

    // Phase-1 scratch (hist/offsets/tmp_hash/bloom_pass_bits) is reclaimed immediately after
    // Phase-1 sync so batched HT waves reuse ArenaPool memory without increasing peak VRAM.
    const size_t phase1_mark = ba.off;
    auto *d_bhist = ba.Alloc<uint32_t>(max_hist_n);
    auto *d_boff = ba.Alloc<uint32_t>(max_hist_n);
    auto *d_bof = ba.Alloc<uint32_t>(nparts + 1u);
    auto *d_pof = ba.Alloc<uint32_t>(nparts + 1u);
    void *d_scan_tmp = ba.AllocBytes(scan_tb);
    const bool use_bloom_mask = !need_inactive && !cache_hashes && pm.bloom.enabled;
    auto *d_bloom_pass_bits =
        use_bloom_mask ? ba.Alloc<uint64_t>(static_cast<size_t>(BitWords(prows))) : nullptr;
    auto *d_tmp_hash =
        (cache_hashes && j3_key_mode == 0u) ? ba.Alloc<uint64_t>(static_cast<size_t>(max_rows))
                                            : nullptr;
    TENZZA_HJ_CHK(!d_bhist || !d_boff || !d_bof || !d_pof || !d_scan_tmp ||
                (use_bloom_mask && !d_bloom_pass_bits) ||
                (cache_hashes && j3_key_mode == 0u && !d_tmp_hash),
                TENZZA_JOIN_ERR_DEVICE_ALLOC);

    if (need_inactive) {
        TENZZA_HJ_CHK(!ZeroAsync(d_has_inact, 4u, st), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    }

    const JoinBloomDev no_bl{};
    const uint64_t *eff_probe_fmask = pm.probe_fmask;

    std::vector<uint32_t> hbo(nparts + 1u), hpo(nparts + 1u);
    uint32_t h_has_inact = 0u;
    bool stage_j3_scattered = false;
    if (!tenzza::runtime::IsSpecializationsDisabledEffective(nullptr) &&
        !need_inactive && !pm.bloom.enabled && pm.ndf_mask == 0u &&
        pm.nk >= 1u && pm.nk <= tenzza::jit::kStageMaxKeys && !pm.brow_map && !pm.prow_map &&
        brows <= 0xFFFFFFFFULL && prows <= 0xFFFFFFFFULL &&
        brows >= tenzza::jit::StageMinRowsThreshold() &&
        prows >= tenzza::jit::StageMinRowsThreshold()) {
        std::vector<JoinKeyColumnDevice> hbk(pm.nk), hpk(pm.nk);
        if (!HipFail(hipMemcpyAsync(hbk.data(), pm.bkeys, pm.nk * sizeof(JoinKeyColumnDevice), hipMemcpyDeviceToHost, st)) &&
            !HipFail(hipMemcpyAsync(hpk.data(), pm.pkeys, pm.nk * sizeof(JoinKeyColumnDevice), hipMemcpyDeviceToHost, st)) &&
            !HipFail(hipStreamSynchronize(st))) {
            TenzzaColumnView bviews[tenzza::jit::kStageMaxKeys]{}, pviews[tenzza::jit::kStageMaxKeys]{};
            bool keys_ok = true;
            for (uint32_t k = 0u; keys_ok && k < pm.nk; ++k) {
                const auto &bk = hbk[k]; const auto &pk = hpk[k];
                if (bk.dtype != pk.dtype || !IsFixed64JoinKeyDType(bk.dtype) ||
                    bk.has_nulls != 0u || pk.has_nulls != 0u || bk.valid_bits || pk.valid_bits ||
                    bk.valid_is_u8 != 0u || pk.valid_is_u8 != 0u || bk.fixed_width != 0u || pk.fixed_width != 0u ||
                    bk.is_not_distinct_from != 0u || pk.is_not_distinct_from != 0u) {
                    keys_ok = false; break;
                }
                bviews[k].d_data = const_cast<void *>(bk.data); bviews[k].row_count = brows;
                bviews[k].dtype = bk.dtype; bviews[k].storage_kind = TENZZA_STORAGE_FLAT;
                pviews[k].d_data = const_cast<void *>(pk.data); pviews[k].row_count = prows;
                pviews[k].dtype = pk.dtype; pviews[k].storage_kind = TENZZA_STORAGE_FLAT;
            }
            if (keys_ok) {
                const uint64_t tmp_n = std::max<uint64_t>(1ULL, std::max(brows, prows));
                const bool need_h = (j3_key_mode != 1u);
                const uint64_t stage_bytes =
                    tmp_n * (need_h ? 20ULL : 12ULL) + (256ULL << 10);
                const uint64_t j3_free = tenzza::runtime::QueryEffectiveFreeVramBytes(dev);
                const bool budget_ok =
                    (plan->vram_budget_bytes == 0ULL || stage_bytes <= plan->vram_budget_bytes / 2ULL) &&
                    (j3_free == 0ULL || stage_bytes <= j3_free / 3ULL);
                tenzza::runtime::StreamScopedDeviceBuf r_buf(dev, st), h_buf(dev, st);
                if (budget_ok && r_buf.Alloc(tmp_n * sizeof(uint32_t), dev, st) &&
                    (!need_h || h_buf.Alloc(tmp_n * sizeof(uint64_t), dev, st))) {
                    tenzza::jit::StageRadixScatterPlanDesc bd{bviews, pm.nk, brows, nullptr, pbits, static_cast<void *>(st), false};
                    tenzza::jit::StageRadixScatterPlanDesc pd{pviews, pm.nk, prows, eff_probe_fmask, pbits, static_cast<void *>(st), false};
                    bool b_ok = false, b_can = false, p_ok = false, p_can = false;
                    (void)tenzza::jit::TryRunStageRadixScatter(
                        bd, dev, r_buf.As<uint32_t>(), need_h ? h_buf.As<uint64_t>() : nullptr, hbo, &b_ok, &b_can);
                    if (b_can) return TENZZA_ERR_CANCELLED;
                    if (b_ok) {
                        const uint32_t b_tot = hbo[nparts];
                        if (b_tot > 0u) {
                            J3PackStageScatterKernel<<<GridFor(b_tot), kBlockThreads, 0, st>>>(
                                r_buf.As<uint32_t>(), need_h ? h_buf.As<uint64_t>() : nullptr,
                                b_tot, pm.bkeys, j3_key_mode, d_b_entries, d_b_keys64);
                            TENZZA_HJ_CHK(HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(st)),
                                          TENZZA_JOIN_ERR_KERNEL_LAUNCH);
                        }
                        (void)tenzza::jit::TryRunStageRadixScatter(
                            pd, dev, r_buf.As<uint32_t>(), need_h ? h_buf.As<uint64_t>() : nullptr, hpo, &p_ok, &p_can);
                        if (p_can) return TENZZA_ERR_CANCELLED;
                        if (p_ok) {
                            const uint32_t p_tot = hpo[nparts];
                            if (p_tot > 0u) {
                                J3PackStageScatterKernel<<<GridFor(p_tot), kBlockThreads, 0, st>>>(
                                    r_buf.As<uint32_t>(), need_h ? h_buf.As<uint64_t>() : nullptr,
                                    p_tot, pm.pkeys, j3_key_mode, d_p_entries, d_p_keys64);
                                TENZZA_HJ_CHK(HipFail(hipGetLastError()), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
                            }
                            if (bitmask_out && pm.bitmask_out != nullptr && prows > 0ULL) {
                                TENZZA_HJ_CHK(!ZeroAsync(pm.bitmask_out, BitWords(prows), st), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
                            }
                            TENZZA_HJ_CHK(HipFail(hipStreamSynchronize(st)), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
                            stage_j3_scattered = true;
                        }
                    }
                }
            }
        }
    }

    if (!stage_j3_scattered) {
        // Phase 1a: Partition build table (reuses d_bhist/d_boff/d_tmp_hash).
        J3BlockHistKernel<<<b_hist_blks, kBlockThreads, 0, st>>>(
            pm.bkeys, pm.nk, pm.ndf_mask, brows, pbits, no_bl, nullptr, true, nullptr, d_tmp_hash,
            nullptr, d_bhist, d_u32, nullptr, nullptr);
        size_t tb = scan_tb;
        TENZZA_HJ_CHK(HipFail(hipGetLastError()) ||
                    HipFail(tenzza::runtime::prim::ExclusiveSum(d_scan_tmp, tb, d_bhist, d_boff, b_hist_n, st)),
                    TENZZA_JOIN_ERR_KERNEL_LAUNCH);
        J3ExtractPartOffsKernel<<<GridFor(nparts + 1u), kBlockThreads, 0, st>>>(
            d_boff, nparts, b_hist_blks, d_bof);
        J3BlockScatterKernel<<<b_hist_blks, kBlockThreads, 0, st>>>(
            pm.bkeys, pm.nk, pm.ndf_mask, brows, pbits, j3_key_mode, no_bl, nullptr, true, nullptr,
            d_tmp_hash, nullptr, d_boff, d_b_entries, d_b_keys64);

        // Phase 1b: Partition probe table (reuses d_bhist/d_boff/d_tmp_hash).
        J3BlockHistKernel<<<p_hist_blks, kBlockThreads, 0, st>>>(
            pm.pkeys, pm.nk, pm.ndf_mask, prows, pbits, pm.bloom, eff_probe_fmask, false, d_ps,
            d_tmp_hash, d_bloom_pass_bits, d_bhist, nullptr, d_has_inact, d_u64 + 1u);
        tb = scan_tb;
        TENZZA_HJ_CHK(HipFail(hipGetLastError()) ||
                    HipFail(tenzza::runtime::prim::ExclusiveSum(d_scan_tmp, tb, d_bhist, d_boff, p_hist_n, st)),
                    TENZZA_JOIN_ERR_KERNEL_LAUNCH);
        J3ExtractPartOffsKernel<<<GridFor(nparts + 1u), kBlockThreads, 0, st>>>(
            d_boff, nparts, p_hist_blks, d_pof);
        J3BlockScatterKernel<<<p_hist_blks, kBlockThreads, 0, st>>>(
            pm.pkeys, pm.nk, pm.ndf_mask, prows, pbits, j3_key_mode, pm.bloom, eff_probe_fmask, false,
            d_ps, d_tmp_hash, d_bloom_pass_bits, d_boff, d_p_entries, d_p_keys64);

        // When emitting a 1-bit/row mask, zero d_out_mask AFTER J3BlockHist/Scatter read probe_fmask!
        if (bitmask_out && pm.bitmask_out != nullptr && prows > 0ULL) {
            TENZZA_HJ_CHK(!ZeroAsync(pm.bitmask_out, BitWords(prows), st), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
        }

        TENZZA_HJ_CHK(HipFail(hipGetLastError()) ||
                    HipFail(hipMemcpyAsync(hbo.data(), d_bof, (nparts + 1u) * sizeof(uint32_t), hipMemcpyDeviceToHost, st)) ||
                    HipFail(hipMemcpyAsync(hpo.data(), d_pof, (nparts + 1u) * sizeof(uint32_t), hipMemcpyDeviceToHost, st)) ||
                    (need_inactive && HipFail(hipMemcpyAsync(&h_has_inact, d_has_inact, sizeof(uint32_t), hipMemcpyDeviceToHost, st))) ||
                    HipFail(hipStreamSynchronize(st)),
                    TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    }

    // Phase-1 kernels are synchronized; reclaim Phase-1 scratch for Phase-2 waves & finalize.
    ba.off = phase1_mark;

    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(dev);

    const bool need_zero_slot = (!dedup_build && j3_key_mode == 1u);
    auto part_alloc_slots = [&](uint32_t bc) -> uint64_t {
        const uint64_t ck = J3PartSlotsFor(bc);
        return (ck == 0ULL) ? 0ULL : (need_zero_slot ? (ck + 1ULL) : ck);
    };

    // Collect active partitions and size batched HT waves using GpuDeviceProfile.
    std::vector<uint32_t> act_parts;
    act_parts.reserve(nparts);
    uint64_t total_ht_slots = 0ULL, max_part_slots = 0ULL;
    uint32_t total_dup_rows = 0u, max_part_brows = 0u;
    for (uint32_t k = 0u; k < nparts; ++k) {
        const uint32_t bc = hbo[k + 1u] - hbo[k];
        const uint32_t pc = hpo[k + 1u] - hpo[k];
        if (pc == 0u || (bc == 0u && (plan->join_kind == TENZZA_JOIN_INNER || plan->join_kind == TENZZA_JOIN_SEMI))) {
            continue;
        }
        act_parts.push_back(k);
        if (bc > 0u) {
            const uint64_t ck = part_alloc_slots(bc);
            total_ht_slots += ck;
            if (ck > max_part_slots) max_part_slots = ck;
            if (bc > max_part_brows) max_part_brows = bc;
            if (!dedup_build) total_dup_rows += bc;
        }
    }

    struct J3WaveLaunch {
        uint32_t part_off;
        uint32_t num_parts;
        uint32_t build_blks;
        uint32_t probe_blks;
        uint64_t slot_off;
    };
    std::vector<J3WavePartDesc> h_all_wparts;
    std::vector<J3WaveLaunch> wave_launches;
    void *d_batch_ht = nullptr;
    uint32_t *d_batch_dup = nullptr;

    if (!act_parts.empty()) {
        const uint64_t eff_free = tenzza::runtime::QueryEffectiveFreeVramBytes(dev);
        const uint64_t soft_cap = (eff_free > 0ULL) ? prof.ScratchSoftCapBytes(eff_free) : 0ULL;
        const size_t avail_ba = (ba.cap > ba.off) ? (ba.cap - ba.off) : 0u;
        const uint64_t min_wave_slots = std::max<uint64_t>(64ULL, max_part_slots);
        const uint64_t min_wave_dup = dedup_build ? 0ULL : static_cast<uint64_t>(max_part_brows);
        const uint64_t total_ht_bytes = total_ht_slots * sizeof(J3ChainSlot8) +
                                        static_cast<uint64_t>(total_dup_rows) * sizeof(uint32_t);
        const uint64_t min_wave_bytes =
            min_wave_slots * sizeof(J3ChainSlot8) + min_wave_dup * sizeof(uint32_t);
        uint64_t l2_wave_cap = std::min<uint64_t>(
            prof.L2PartitionTargetBytes(),
            std::max<uint64_t>(min_wave_bytes, soft_cap / 3ULL));
        const size_t ba_slack = kScratchAlign * 2u;
        if (avail_ba > min_wave_bytes + ba_slack) {
            const uint64_t ba_cap = static_cast<uint64_t>(avail_ba - ba_slack);
            l2_wave_cap = std::min<uint64_t>(l2_wave_cap, ba_cap);
        }
        const uint64_t wave_cap_bytes = std::max<uint64_t>(
            min_wave_bytes, std::min<uint64_t>(total_ht_bytes, l2_wave_cap));

        uint64_t alloc_slots = 0ULL;
        uint32_t alloc_dup = 0u;
        std::vector<std::vector<uint32_t>> waves;
        {
            std::vector<uint32_t> cur;
            uint64_t cur_slots = 0ULL;
            uint32_t cur_dup = 0u;
            uint64_t cur_brows = 0ULL;
            for (uint32_t k : act_parts) {
                const uint32_t bc = hbo[k + 1u] - hbo[k];
                const uint64_t ck = part_alloc_slots(bc);
                const uint32_t dadd = dedup_build ? 0u : bc;
                const uint64_t k64_ws =
                    (j3_key_mode == 2u) ? ((cur_brows + bc) * sizeof(uint64_t)) : 0ULL;
                const uint64_t next_bytes = (cur_slots + ck) * sizeof(J3ChainSlot8) +
                                            static_cast<uint64_t>(cur_dup + dadd) * sizeof(uint32_t) +
                                            k64_ws;
                if (!cur.empty() && next_bytes > wave_cap_bytes) {
                    alloc_slots = std::max(alloc_slots, cur_slots);
                    alloc_dup = std::max(alloc_dup, cur_dup);
                    waves.push_back(std::move(cur));
                    cur.clear();
                    cur_slots = 0ULL;
                    cur_dup = 0u;
                    cur_brows = 0ULL;
                }
                cur.push_back(k);
                cur_slots += ck;
                cur_dup += dadd;
                cur_brows += bc;
            }
            if (!cur.empty()) {
                alloc_slots = std::max(alloc_slots, cur_slots);
                alloc_dup = std::max(alloc_dup, cur_dup);
                waves.push_back(std::move(cur));
            }
        }

        size_t wave_need = 0u;
        const bool wave_fits_ba =
            (!alloc_slots || AddAligned(wave_need, static_cast<size_t>(alloc_slots), sizeof(J3ChainSlot8))) &&
            (!alloc_dup || AddAligned(wave_need, static_cast<size_t>(alloc_dup), sizeof(uint32_t))) &&
            wave_need <= avail_ba;
        d_batch_ht = alloc_slots
                         ? (wave_fits_ba ? ba.AllocBytes(static_cast<size_t>(alloc_slots) * sizeof(J3ChainSlot8))
                                         : fb.AllocBytes(static_cast<size_t>(alloc_slots) * sizeof(J3ChainSlot8)))
                         : nullptr;
        d_batch_dup = alloc_dup
                          ? (wave_fits_ba ? ba.Alloc<uint32_t>(alloc_dup) : fb.Alloc<uint32_t>(alloc_dup))
                          : nullptr;
        TENZZA_HJ_CHK((alloc_slots && !d_batch_ht) || (alloc_dup && !d_batch_dup), TENZZA_JOIN_ERR_DEVICE_ALLOC);

        // Flatten all waves' descriptors into a single H2DAsync on an idle stream before launches
        // (eliminating per-wave pageable H2D synchronization stalls across all waves).
        h_all_wparts.reserve(act_parts.size());
        wave_launches.reserve(waves.size());
        const uint32_t target_blks =
            std::min<uint32_t>(32768u, std::max<uint32_t>(prof.multiprocessor_count * 8u, 1024u));
        for (const auto &wave : waves) {
            const uint32_t part_off = static_cast<uint32_t>(h_all_wparts.size());
            uint64_t tot_wave_b = 0ULL, tot_wave_p = 0ULL, slot_off = 0ULL;
            uint32_t dup_off = 0u;
            for (uint32_t k : wave) {
                tot_wave_b += static_cast<uint64_t>(hbo[k + 1u] - hbo[k]);
                tot_wave_p += static_cast<uint64_t>(hpo[k + 1u] - hpo[k]);
            }
            const uint64_t b_per_blk =
                std::max<uint64_t>(1024ULL, (tot_wave_b + target_blks - 1ULL) / target_blks);
            const uint64_t p_per_blk =
                std::max<uint64_t>(1024ULL, (tot_wave_p + target_blks - 1ULL) / target_blks);
            uint32_t build_blk_cur = 0u, probe_blk_cur = 0u;
            for (uint32_t k : wave) {
                const uint32_t bs = hbo[k], bc = hbo[k + 1u] - bs;
                const uint32_t ps = hpo[k], pc = hpo[k + 1u] - ps;
                const uint64_t ck_pow2 = J3PartSlotsFor(bc);
                const uint64_t ck_alloc = part_alloc_slots(bc);
                const uint32_t b_blks =
                    bc ? static_cast<uint32_t>(std::max<uint64_t>(1ULL, (bc + b_per_blk - 1ULL) / b_per_blk)) : 0u;
                const uint32_t p_blks =
                    pc ? static_cast<uint32_t>(std::max<uint64_t>(1ULL, (pc + p_per_blk - 1ULL) / p_per_blk)) : 0u;
                J3WavePartDesc wd{};
                wd.b_start = bs; wd.b_count = bc;
                wd.p_start = ps; wd.p_count = pc;
                wd.ht_slot_off = slot_off;
                wd.ht_mask = ck_pow2 ? static_cast<uint32_t>(ck_pow2 - 1ULL) : 0u;
                wd.dup_off = dup_off;
                wd.build_blk_start = build_blk_cur;
                wd.build_blk_end = build_blk_cur + b_blks;
                wd.probe_blk_start = probe_blk_cur;
                wd.probe_blk_end = probe_blk_cur + p_blks;
                h_all_wparts.push_back(wd);
                slot_off += ck_alloc;
                if (!dedup_build) dup_off += bc;
                build_blk_cur += b_blks;
                probe_blk_cur += p_blks;
            }
            wave_launches.push_back({part_off, static_cast<uint32_t>(wave.size()),
                                     build_blk_cur, probe_blk_cur, slot_off});
        }
        TENZZA_HJ_CHK(!H2DAsync(d_wparts, h_all_wparts.data(), h_all_wparts.size(), st),
                    TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    }

    // Launch J3InactiveProbesKernel with bounded grid for outer/anti/mark inactive probe rows.
    if (need_inactive && h_has_inact != 0u && prows > 0ULL) {
        const uint32_t inact_max_blks = std::max<uint32_t>(1u, prof.multiprocessor_count * 8u);
        const uint32_t inact_grid = std::min<uint32_t>(GridFor(prows), inact_max_blks);
        if (bitmask_out) J3InactiveProbesKernel<true><<<inact_grid, kBlockThreads, 0, st>>>(d_ps, pm);
        else J3InactiveProbesKernel<false><<<inact_grid, kBlockThreads, 0, st>>>(d_ps, pm);
        TENZZA_HJ_CHK(HipFail(hipGetLastError()), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    }

    if (act_parts.empty()) return TENZZA_JOIN_OK;

    pm.bloom = no_bl;
    pm.bloom_pruned = nullptr;

    const uint32_t skew_th = (plan->skew_chain_threshold > 0u)
        ? plan->skew_chain_threshold
        : tenzza::join::skew_expand::kDefaultSkewMergePathThreshold;
    const bool track_j3_skew =
        !dedup_build && !bitmask_out && brows > skew_th &&
        (pm.join_kind == TENZZA_JOIN_INNER || pm.join_kind == TENZZA_JOIN_LEFT ||
         pm.join_kind == TENZZA_JOIN_RIGHT || pm.join_kind == TENZZA_JOIN_FULL);
    uint32_t *d_part_dups = track_j3_skew ? fb.Alloc<uint32_t>(static_cast<size_t>(nparts) + 1u) : nullptr;
    std::vector<uint32_t> h_part_dups;

    for (const auto &wl : wave_launches) {
        J3WavePartDesc *d_wp = d_wparts + wl.part_off;
        if (wl.slot_off > 0ULL) {
            if (dedup_build) {
                TENZZA_HJ_CHK(!ZeroAsync(static_cast<uint64_t *>(d_batch_ht), static_cast<size_t>(wl.slot_off), st),
                            TENZZA_JOIN_ERR_KERNEL_LAUNCH);
            } else {
                J3InitChainSlotsKernel<<<GridFor(wl.slot_off), kBlockThreads, 0, st>>>(
                    static_cast<J3ChainSlot8 *>(d_batch_ht), wl.slot_off);
            }
        }
        const bool wave_check_skew = (d_part_dups != nullptr && wl.build_blks > 0u && wl.probe_blks > 0u);
        uint32_t *d_wave_any = wave_check_skew ? (d_part_dups + wl.num_parts) : nullptr;
        if (wave_check_skew) {
            TENZZA_HJ_CHK(!ZeroAsync(d_part_dups, static_cast<size_t>(wl.num_parts) + 1u, st),
                          TENZZA_JOIN_ERR_KERNEL_LAUNCH);
        }
        if (j3_key_mode == 1u) {
            LaunchJ3WaveBuildByKeyMode<1u>(dedup_build, wl.build_blks, d_wp, wl.num_parts,
                                           d_b_entries, nullptr, d_batch_ht, d_batch_dup, pm,
                                           wave_check_skew ? d_part_dups : nullptr, d_wave_any, st);
        } else if (j3_key_mode == 2u) {
            LaunchJ3WaveBuildByKeyMode<2u>(dedup_build, wl.build_blks, d_wp, wl.num_parts,
                                           d_b_entries, d_b_keys64, d_batch_ht, d_batch_dup, pm,
                                           wave_check_skew ? d_part_dups : nullptr, d_wave_any, st);
        } else {
            LaunchJ3WaveBuildByKeyMode<0u>(dedup_build, wl.build_blks, d_wp, wl.num_parts,
                                           d_b_entries, nullptr, d_batch_ht, d_batch_dup, pm,
                                           wave_check_skew ? d_part_dups : nullptr, d_wave_any, st);
        }
        TENZZA_HJ_CHK(HipFail(hipGetLastError()), TENZZA_JOIN_ERR_KERNEL_LAUNCH);

        bool need_std_probe = (wl.probe_blks > 0u);
        if (wave_check_skew) {
            uint32_t h_any_dups = 0u;
            TENZZA_HJ_CHK(
                HipFail(hipMemcpyAsync(&h_any_dups, d_wave_any, sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, st)) ||
                HipFail(hipStreamSynchronize(st)),
                TENZZA_JOIN_ERR_KERNEL_LAUNCH);
            if (h_any_dups != 0u) {
                h_part_dups.assign(wl.num_parts, 0u);
                TENZZA_HJ_CHK(
                    HipFail(hipMemcpyAsync(h_part_dups.data(), d_part_dups,
                                           static_cast<size_t>(wl.num_parts) * sizeof(uint32_t),
                                           hipMemcpyDeviceToHost, st)) ||
                    HipFail(hipStreamSynchronize(st)),
                    TENZZA_JOIN_ERR_KERNEL_LAUNCH);
                bool any_handled = false;
                uint32_t rem_probe_parts = 0u;
                for (uint32_t li = 0u; li < wl.num_parts; ++li) {
                    J3WavePartDesc &wd = h_all_wparts[wl.part_off + li];
                    if (wd.p_count == 0u) continue;
                    if (h_part_dups[li] >= skew_th && wd.b_count > skew_th) {
                        bool part_handled = false;
                        bool vram_tripped = false;
                        uint32_t part_mc = 0u;
                        const int32_t mrc = tenzza::join::skew_expand::ExecuteJ3PartSkewMergePath(
                            plan, pm, wd, j3_key_mode, skew_th, d_b_entries,
                            (j3_key_mode == 2u) ? d_b_keys64 : nullptr, d_p_entries,
                            (j3_key_mode == 2u) ? d_p_keys64 : nullptr, d_batch_ht, d_u32 + 1u,
                            d_u64, st, dev, part_handled, vram_tripped, part_mc);
                        if (mrc != TENZZA_JOIN_OK) return mrc;
                        if (part_handled) {
                            wd.p_count = 0u;
                            any_handled = true;
                            continue;
                        }
                    }
                    ++rem_probe_parts;
                }
                if (any_handled) {
                    need_std_probe = (rem_probe_parts > 0u);
                    if (need_std_probe) {
                        TENZZA_HJ_CHK(
                            !H2DAsync(d_wp, h_all_wparts.data() + wl.part_off, wl.num_parts, st),
                            TENZZA_JOIN_ERR_KERNEL_LAUNCH);
                    }
                }
            }
        }
        if (need_std_probe) {
            if (j3_key_mode == 1u) {
                LaunchJ3WaveProbeByKeyMode<1u>(dedup_build, bitmask_out, wl.probe_blks, d_wp,
                                               wl.num_parts, d_b_entries, nullptr, d_p_entries,
                                               nullptr, d_batch_ht, d_batch_dup, pm, d_u32 + 1u, st);
            } else if (j3_key_mode == 2u) {
                LaunchJ3WaveProbeByKeyMode<2u>(dedup_build, bitmask_out, wl.probe_blks, d_wp,
                                               wl.num_parts, d_b_entries, d_b_keys64, d_p_entries,
                                               d_p_keys64, d_batch_ht, d_batch_dup, pm, d_u32 + 1u, st);
            } else {
                LaunchJ3WaveProbeByKeyMode<0u>(dedup_build, bitmask_out, wl.probe_blks, d_wp,
                                               wl.num_parts, d_b_entries, nullptr, d_p_entries,
                                               nullptr, d_batch_ht, d_batch_dup, pm, d_u32 + 1u, st);
            }
            TENZZA_HJ_CHK(HipFail(hipGetLastError()), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
        }
    }
    return TENZZA_JOIN_OK;
}

} // namespace tenzza::join::core
