// SPDX-License-Identifier: Apache-2.0
// Hardware-adaptive L2-batched J3 Radix-Partitioned Hash Join kernels and host orchestrator.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "ops/join/join_probe_internal.hpp"
#include "runtime/memory_arbitrator.hpp"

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
                                     void *d_batch_ht, uint32_t *d_batch_dup) {
    __shared__ uint32_t s_pidx;
    if (threadIdx.x == 0u) s_pidx = J3FindPartByBuildBlk(parts, num_parts, blockIdx.x);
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
        for (uint32_t i = beg + threadIdx.x; i < end; i += kBlockThreads) {
            const J3PartEntry be = d_b_entries[pt.b_start + i];
            if constexpr (kKeyMode == 1u) {
                const uint32_t key32 = be.hash32;
                if (key32 == 0u) {
                    dn[i] = atomicExch(&sl[mask + 1u].head, i);
                    continue;
                }
                uint32_t pos = J3HashKey32(key32) & mask;
                for (;;) {
                    const uint32_t oh = atomicCAS(&sl[pos].hash32, 0u, key32);
                    if (oh == 0u || oh == key32) {
                        dn[i] = atomicExch(&sl[pos].head, i);
                        break;
                    }
                    pos = (pos + 1u) & mask;
                }
            } else {
                uint32_t pos = be.hash32 & mask;
                for (;;) {
                    const uint32_t oh = atomicCAS(&sl[pos].hash32, 0u, be.hash32);
                    if (oh == 0u || oh == be.hash32) {
                        dn[i] = atomicExch(&sl[pos].head, i);
                        break;
                    }
                    pos = (pos + 1u) & mask;
                }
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

template <bool kDedup, bool kBitmaskOut, bool kZeroMat, uint8_t kKeyMode>
__global__ void J3BatchedProbeKernel(const J3WavePartDesc *parts, uint32_t num_parts,
                                     const J3PartEntry *d_b_entries, const uint64_t *d_b_keys64,
                                     const J3PartEntry *d_p_entries, const uint64_t *d_p_keys64,
                                     const void *d_batch_ht, const uint32_t *d_batch_dup,
                                     CoreProbeParams pm, uint32_t *d_max_chain) {
    __shared__ uint32_t s_pidx;
    __shared__ JoinBlockScanSmem s_scan;
    __shared__ uint64_t s_red[(kZeroMat || kBitmaskOut) ? kBlockThreads : 1u];
    __shared__ alignas(16) uint8_t s_zm_raw[kZeroMat ? kZeroMatSmemCacheBytesJ2 : 16u];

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

    ZeroMatBlockPreAgg zm_pre{};
    if constexpr (kZeroMat) {
        zm_pre.Init(pm.agg, s_zm_raw, kZeroMatSmemCacheBytesJ2);
    }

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

    if constexpr (!kZeroMat && !kBitmaskOut) {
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
                if (mcnt > 0u) {
                    if constexpr (kZeroMat) {
                        if (pm.join_kind != TENZZA_JOIN_ANTI && pm.join_kind != TENZZA_JOIN_MARK &&
                            pm.join_kind != TENZZA_JOIN_SINGLE) {
                            const int32_t rids[2] = {first_b, static_cast<int32_t>(prow)};
                            AccumulateZeroMatRow(pm.agg, rids, &zm_pre);
                            ++my_cnt;
                        }
                    }
                }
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
                        if constexpr (kZeroMat) {
                            if (pm.join_kind != TENZZA_JOIN_ANTI && pm.join_kind != TENZZA_JOIN_MARK &&
                                pm.join_kind != TENZZA_JOIN_SINGLE) {
                                const int32_t rids[2] = {static_cast<int32_t>(bo),
                                                         static_cast<int32_t>(prow)};
                                AccumulateZeroMatRow(pm.agg, rids, &zm_pre);
                                ++my_cnt;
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
        } else if constexpr (kZeroMat) {
            if ((pm.join_kind == TENZZA_JOIN_SINGLE && mcnt == 1u) ||
                (mcnt == 0u &&
                 (pm.join_kind == TENZZA_JOIN_LEFT || pm.join_kind == TENZZA_JOIN_FULL ||
                  pm.join_kind == TENZZA_JOIN_ANTI || pm.join_kind == TENZZA_JOIN_SINGLE))) {
                const int32_t rids[2] = {(mcnt == 1u) ? first_b : -1, static_cast<int32_t>(prow)};
                AccumulateZeroMatRow(pm.agg, rids, &zm_pre);
                ++my_cnt;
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
    if constexpr (kZeroMat) {
        zm_pre.Flush(pm.agg);
    }
    if constexpr (kZeroMat || kBitmaskOut) {
        const uint64_t bm = BlockReduceSum256U64(my_cnt, s_red);
        if (threadIdx.x == 0u && bm > 0ULL) atomicAdd(pm.write_pos, static_cast<U64>(bm));
    }
}

template <uint8_t kKeyMode>
inline void LaunchJ3WaveByKeyMode(bool dedup_build, bool bitmask_out, bool zero_mat,
                                  uint32_t build_blks, uint32_t probe_blks,
                                  const J3WavePartDesc *d_wp, uint32_t num_parts,
                                  const J3PartEntry *d_b_entries, const uint64_t *d_b_keys64,
                                  const J3PartEntry *d_p_entries, const uint64_t *d_p_keys64,
                                  void *d_batch_ht, uint32_t *d_batch_dup,
                                  const CoreProbeParams &pm, uint32_t *d_max_chain,
                                  hipStream_t st) {
    if (build_blks > 0u) {
        if (dedup_build) {
            J3BatchedBuildKernel<true, kKeyMode><<<build_blks, kBlockThreads, 0, st>>>(
                d_wp, num_parts, d_b_entries, d_b_keys64, pm.bkeys, pm.nk, pm.ndf_mask, d_batch_ht,
                nullptr);
        } else {
            J3BatchedBuildKernel<false, kKeyMode><<<build_blks, kBlockThreads, 0, st>>>(
                d_wp, num_parts, d_b_entries, d_b_keys64, pm.bkeys, pm.nk, pm.ndf_mask, d_batch_ht,
                d_batch_dup);
        }
    }
    if (probe_blks > 0u) {
        if (dedup_build) {
            if (zero_mat) {
                J3BatchedProbeKernel<true, false, true, kKeyMode><<<probe_blks, kBlockThreads, 0, st>>>(
                    d_wp, num_parts, d_b_entries, d_b_keys64, d_p_entries, d_p_keys64, d_batch_ht,
                    nullptr, pm, d_max_chain);
            } else if (bitmask_out) {
                J3BatchedProbeKernel<true, true, false, kKeyMode><<<probe_blks, kBlockThreads, 0, st>>>(
                    d_wp, num_parts, d_b_entries, d_b_keys64, d_p_entries, d_p_keys64, d_batch_ht,
                    nullptr, pm, d_max_chain);
            } else {
                J3BatchedProbeKernel<true, false, false, kKeyMode><<<probe_blks, kBlockThreads, 0, st>>>(
                    d_wp, num_parts, d_b_entries, d_b_keys64, d_p_entries, d_p_keys64, d_batch_ht,
                    nullptr, pm, d_max_chain);
            }
        } else {
            if (zero_mat) {
                J3BatchedProbeKernel<false, false, true, kKeyMode><<<probe_blks, kBlockThreads, 0, st>>>(
                    d_wp, num_parts, d_b_entries, d_b_keys64, d_p_entries, d_p_keys64, d_batch_ht,
                    d_batch_dup, pm, d_max_chain);
            } else if (bitmask_out) {
                J3BatchedProbeKernel<false, true, false, kKeyMode><<<probe_blks, kBlockThreads, 0, st>>>(
                    d_wp, num_parts, d_b_entries, d_b_keys64, d_p_entries, d_p_keys64, d_batch_ht,
                    d_batch_dup, pm, d_max_chain);
            } else {
                J3BatchedProbeKernel<false, false, false, kKeyMode><<<probe_blks, kBlockThreads, 0, st>>>(
                    d_wp, num_parts, d_b_entries, d_b_keys64, d_p_entries, d_p_keys64, d_batch_ht,
                    d_batch_dup, pm, d_max_chain);
            }
        }
    }
}

constexpr uint32_t kJ3InactKeysBuildOnly = 1u;
constexpr uint32_t kJ3InactAggsFastOnly = 2u;
constexpr uint32_t kJ3InactAggsBuildOnly = 4u;

__device__ __forceinline__ bool J3ExprIsBuildOnly(const InlineExprBundle *eb,
                                                  const MultiTableColDev *cols,
                                                  uint32_t probe_tbl) {
    if (!eb) return false;
    const auto &p = eb->prog;
    for (uint16_t pc = 0u; pc < p.num_instructions; ++pc) {
        const auto &ins = p.instructions[pc];
        if (ins.opcode == TENZZA_EOP_COLUMN && cols[ins.src0_reg].table_idx >= probe_tbl) {
            return false;
        }
    }
    return true;
}

__global__ void J3ClassifyInactiveZeroMatKernel(ZeroMatAggCtxDev c, uint32_t *d_mode_out) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    if (c.num_tables < 2u) {
        *d_mode_out = 0u;
        return;
    }
    const uint32_t probe_tbl = c.num_tables - 1u;
    bool keys_build_only = true;
    for (uint32_t k = 0u; k < c.num_keys; ++k) {
        if (c.keys[k].is_expr != 0u) {
            if (!J3ExprIsBuildOnly(c.keys[k].expr, c.cols, probe_tbl)) {
                keys_build_only = false;
                break;
            }
        } else if (c.raw_ktbl[k] >= probe_tbl) {
            keys_build_only = false;
            break;
        }
    }
    bool aggs_fast_only = (c.num_aggs <= kZeroMatMaxRegAggs);
    bool aggs_build_only = (c.num_aggs <= kZeroMatMaxRegAggs);
    for (uint32_t a = 0u; a < c.num_aggs; ++a) {
        const ZeroMatAggSpecDev as = c.aggs[a];
        if (as.has_fmask != 0u) {
            aggs_fast_only = false;
            aggs_build_only = false;
            continue;
        }
        if (as.agg_op == TENZZA_AGG_OP_COUNT_STAR) continue;
        if (as.in_dt == TENZZA_DTYPE_I128) aggs_build_only = false;
        if (as.has_expr != 0u) {
            if (as.fast_expr_kind == kZmFastExprNone) aggs_fast_only = false;
            if (!J3ExprIsBuildOnly(as.expr, c.cols, probe_tbl)) aggs_build_only = false;
        } else {
            const MultiTableColDev mc = c.cols[as.col_idx];
            if (mc.table_idx >= probe_tbl) aggs_build_only = false;
            if (mc.col.dtype == TENZZA_DTYPE_VARCHAR || mc.col.dtype == TENZZA_DTYPE_I128) {
                aggs_fast_only = false;
            }
        }
    }
    uint32_t mode = 0u;
    if (keys_build_only) mode |= kJ3InactKeysBuildOnly;
    if (aggs_fast_only) mode |= kJ3InactAggsFastOnly;
    if (aggs_build_only) mode |= kJ3InactAggsBuildOnly;
    *d_mode_out = mode;
}

__device__ __forceinline__ void J3MulScalar64ByCountToI128(uint64_t sv, bool is_signed,
                                                           uint64_t cnt, uint64_t &lo_out,
                                                           int64_t &hi_out) {
    const bool neg = is_signed && (static_cast<int64_t>(sv) < 0LL);
    const uint64_t mag = neg ? (0ULL - sv) : sv;
    const uint64_t a0 = mag & 0xFFFFFFFFULL, a1 = mag >> 32u;
    const uint64_t b0 = cnt & 0xFFFFFFFFULL, b1 = cnt >> 32u;
    const uint64_t p00 = a0 * b0;
    const uint64_t p01 = a0 * b1;
    const uint64_t p10 = a1 * b0;
    const uint64_t p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32u) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    const uint64_t u_lo = (p00 & 0xFFFFFFFFULL) | (mid << 32u);
    const uint64_t u_hi = p11 + (p01 >> 32u) + (p10 >> 32u) + (mid >> 32u);
    if (neg && (u_lo != 0ULL || u_hi != 0ULL)) {
        lo_out = 0ULL - u_lo;
        hi_out = static_cast<int64_t>(~u_hi + ((lo_out == 0ULL) ? 1ULL : 0ULL));
    } else {
        lo_out = u_lo;
        hi_out = static_cast<int64_t>(u_hi);
    }
}

__device__ __noinline__ bool J3ResolveConstZeroMatGroup(const ZeroMatAggCtxDev &c,
                                                        const int32_t *rep_rids,
                                                        uint32_t &gid_out) {
    if (c.num_keys == 0u) {
        gid_out = 0u;
        return true;
    }
    if (IsZeroMatInlineFixedKey(c)) {
        bool k0_is_null = false;
        uint64_t k0_raw = 0ULL;
        if (c.keys[0].is_expr != 0u) {
            uint64_t v = 0ULL;
            tenzza::expr::ExprStrSlice sl{};
            bool ok = false;
            EvalExprBundle(*c.keys[0].expr, c.cols, rep_rids, v, sl, ok, c.ovf_flag);
            if (!ok) {
                k0_is_null = true;
            } else {
                k0_raw = ScalarToOrderKey(c.keys[0].dtype, v);
            }
        } else {
            const auto &kc = c.raw_kcols[0];
            const int32_t r0 = rep_rids[c.raw_ktbl[0]];
            if (r0 < 0 || !KeyRowIsValid(kc, static_cast<uint64_t>(r0))) {
                k0_is_null = true;
            } else {
                k0_raw = ReadCanonicalFixedKey64(kc, static_cast<uint64_t>(r0));
            }
        }
        return LookupOrInsertZeroMatInlineKey0(c, k0_raw, k0_is_null, rep_rids, gid_out);
    }
    const uint64_t h = HashZeroMatRow(c, rep_rids);
    uint64_t pos = h & c.ht_mask, probes = 0ULL;
    while (probes <= c.ht_mask) {
        uint32_t st = c.gslots[pos].state;
        if (st != 2u) {
            st = AtomicLoadAcqU32(&c.gslots[pos].state);
        }
        if (st == 0u) {
            if (AtomicCasAcqRelU32(&c.gslots[pos].state, 0u, 1u)) {
                const uint32_t ng = atomicAdd(c.num_groups, 1u);
                c.gslots[pos].hash64 = h;
                c.gslots[pos].inline_key0 = 0ULL;
                c.gslots[pos].inline_key0_null = 0u;
                c.gslots[pos].group_id = ng;
                for (uint32_t t = 0u; t < c.num_tables; ++t) c.gslots[pos].rep_rows[t] = rep_rids[t];
                if (ng < c.group_cap) {
                    int32_t *dst = c.greps + static_cast<size_t>(ng) * kMaxTablesInChain;
                    for (uint32_t t = 0u; t < c.num_tables; ++t) dst[t] = rep_rids[t];
                } else {
                    atomicOr(c.cap_err, 1u);
                }
                (void)AtomicCasAcqRelU32(&c.gslots[pos].state, 1u, 2u);
                gid_out = ng;
                return ng < c.group_cap;
            }
            continue;
        }
        if (st == 1u) continue;
        if (c.gslots[pos].hash64 == h && ZeroMatRowsEq(c, rep_rids, c.gslots[pos].rep_rows)) {
            gid_out = c.gslots[pos].group_id;
            return gid_out < c.group_cap;
        }
        pos = (pos + 1ULL) & c.ht_mask;
        ++probes;
    }
    atomicOr(c.cap_err, 1u);
    return false;
}

__device__ __noinline__ void J3MergeBuildOnlyConstAggs(const ZeroMatAggCtxDev &c,
                                                       const int32_t *rep_rids,
                                                       uint64_t blk_cnt,
                                                       ZeroMatAggSlot *dst) {
    for (uint32_t a = 0u; a < c.num_aggs; ++a) {
        const ZeroMatAggSpecDev as = c.aggs[a];
        if (as.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
            atomicAdd(reinterpret_cast<U64 *>(&dst[a].count), static_cast<U64>(blk_cnt));
            continue;
        }
        uint64_t sv = 0ULL;
        TenzzaI128 v128{0ULL, 0LL};
        bool ok = false;
        LoadZeroMatAggValue(c, as, rep_rids, sv, v128, ok);
        if (!ok) continue;
        atomicAdd(reinterpret_cast<U64 *>(&dst[a].count), static_cast<U64>(blk_cnt));
        if (as.agg_op == TENZZA_AGG_OP_SUM_I128) {
            uint64_t plo = 0ULL;
            int64_t phi = 0LL;
            J3MulScalar64ByCountToI128(sv, tenzza::expr::IsSignedIntDType(as.in_dt), blk_cnt,
                                       plo, phi);
            AtomicAddSignedI128(&dst[a].val_lo, &dst[a].val_hi, plo, phi);
        } else if (as.agg_op == TENZZA_AGG_OP_SUM_F64 || as.agg_op == TENZZA_AGG_OP_AVG) {
            const double dv = tenzza::expr::Scalar64ToDouble(as.in_dt, sv);
            const double tot =
                tenzza::runtime::semantics::CanonicalizeF64(dv * static_cast<double>(blk_cnt));
            AtomicAddF64(&dst[a].val_lo, tot);
        } else if (as.agg_op == TENZZA_AGG_OP_MIN || as.agg_op == TENZZA_AGG_OP_MAX) {
            ZmAtomicMergeMinMax(as.agg_op == TENZZA_AGG_OP_MIN, as.in_dt, &dst[a].val_lo,
                                &dst[a].val_hi, ScalarToMinMaxOrderKey(as.in_dt, sv),
                                ZmMakeZeroTag(as.in_dt, sv, rep_rids, c.num_tables));
        }
    }
}

template <uint32_t kMaxAggs>
__device__ inline void J3ReduceAndMergeRegAccBlock(const ZeroMatAggCtxDev &c,
                                                   const ZeroMatAggSlot (&reg_acc)[kMaxAggs],
                                                   ZeroMatAggSlot *dst_states,
                                                   uint64_t *s_red_lo, int64_t *s_red_hi) {
    const uint32_t tid = threadIdx.x;
    for (uint32_t a = 0u; a < c.num_aggs; ++a) {
        const ZeroMatAggSpecDev as = c.aggs[a];
        s_red_lo[tid] = reg_acc[a].count;
        __syncthreads();
        for (uint32_t st = kBlockThreads >> 1u; st > 0u; st >>= 1u) {
            if (tid < st) s_red_lo[tid] += s_red_lo[tid + st];
            __syncthreads();
        }
        const uint64_t tot_cnt = s_red_lo[0];
        __syncthreads();
        if (tot_cnt == 0ULL) continue;
        if (as.agg_op == TENZZA_AGG_OP_COUNT_STAR || as.agg_op == TENZZA_AGG_OP_COUNT) {
            if (tid == 0u) {
                atomicAdd(reinterpret_cast<U64 *>(&dst_states[a].count),
                          static_cast<U64>(tot_cnt));
            }
            continue;
        }
        if (as.agg_op == TENZZA_AGG_OP_SUM_I128) {
            s_red_lo[tid] = reg_acc[a].val_lo;
            s_red_hi[tid] = reg_acc[a].val_hi;
            __syncthreads();
            for (uint32_t st = kBlockThreads >> 1u; st > 0u; st >>= 1u) {
                if (tid < st) {
                    const uint64_t nlo = s_red_lo[tid] + s_red_lo[tid + st];
                    s_red_hi[tid] += s_red_hi[tid + st] + ((nlo < s_red_lo[tid]) ? 1LL : 0LL);
                    s_red_lo[tid] = nlo;
                }
                __syncthreads();
            }
            if (tid == 0u) {
                ZeroMatAggSlot merged{s_red_lo[0], s_red_hi[0], tot_cnt};
                MergeOneZeroMatSlotToGlobal(as, merged, dst_states[a]);
            }
            __syncthreads();
        } else if (as.agg_op == TENZZA_AGG_OP_SUM_F64 || as.agg_op == TENZZA_AGG_OP_AVG) {
            s_red_lo[tid] = reg_acc[a].val_lo;
            s_red_hi[tid] = (reg_acc[a].count > 0ULL) ? 1LL : 0LL;
            __syncthreads();
            for (uint32_t st = kBlockThreads >> 1u; st > 0u; st >>= 1u) {
                if (tid < st && s_red_hi[tid + st] != 0LL) {
                    if (s_red_hi[tid] == 0LL) {
                        s_red_lo[tid] = s_red_lo[tid + st];
                        s_red_hi[tid] = 1LL;
                    } else {
                        const double d = tenzza::runtime::semantics::CanonicalizeF64(
                            tenzza::runtime::semantics::BitsToDouble(s_red_lo[tid]) +
                            tenzza::runtime::semantics::BitsToDouble(s_red_lo[tid + st]));
                        s_red_lo[tid] = tenzza::runtime::semantics::DoubleToBits(d);
                    }
                }
                __syncthreads();
            }
            if (tid == 0u && s_red_hi[0] != 0LL) {
                ZeroMatAggSlot merged{s_red_lo[0], 0LL, tot_cnt};
                MergeOneZeroMatSlotToGlobal(as, merged, dst_states[a]);
            }
            __syncthreads();
        } else {
            const bool is_min = (as.agg_op == TENZZA_AGG_OP_MIN);
            s_red_lo[tid] = reg_acc[a].val_lo;
            s_red_hi[tid] = (reg_acc[a].count > 0ULL)
                                ? ((reg_acc[a].val_hi != 0LL) ? reg_acc[a].val_hi : 1LL)
                                : 0LL;
            __syncthreads();
            for (uint32_t st = kBlockThreads >> 1u; st > 0u; st >>= 1u) {
                if (tid < st && s_red_hi[tid + st] != 0LL) {
                    const uint64_t oth_raw = static_cast<uint64_t>(s_red_hi[tid + st]);
                    const uint64_t oth_tag = (oth_raw >= 2ULL) ? oth_raw : 0ULL;
                    if (s_red_hi[tid] == 0LL) {
                        s_red_lo[tid] = s_red_lo[tid + st];
                        s_red_hi[tid] = s_red_hi[tid + st];
                    } else {
                        const uint64_t cur_raw = static_cast<uint64_t>(s_red_hi[tid]);
                        uint64_t cur_tag = (cur_raw >= 2ULL) ? cur_raw : 0ULL;
                        ZmCombineMinMaxLocal(is_min, as.in_dt, s_red_lo[tid], cur_tag,
                                             s_red_lo[tid + st], oth_tag);
                        s_red_hi[tid] = static_cast<int64_t>((cur_tag >= 2ULL) ? cur_tag : 1ULL);
                    }
                }
                __syncthreads();
            }
            if (tid == 0u && s_red_hi[0] != 0LL) {
                const uint64_t fraw = static_cast<uint64_t>(s_red_hi[0]);
                ZeroMatAggSlot merged{s_red_lo[0],
                                      (fraw >= 2ULL) ? static_cast<int64_t>(fraw) : 0LL,
                                      tot_cnt};
                MergeOneZeroMatSlotToGlobal(as, merged, dst_states[a]);
            }
            __syncthreads();
        }
    }
}

// 1-thread helper: resolves the constant build-only group ID once on GPU so the high-throughput
// inactive scan kernels never link EvalExprBundle / hash-table insertion into their register file.
__global__ void J3ResolveConstGroupOnceKernel(ZeroMatAggCtxDev c, int32_t rep_p,
                                              uint32_t *d_gid_out) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    const int32_t rep_rids[2] = {-1, rep_p};
    uint32_t gid = 0u;
    if (J3ResolveConstZeroMatGroup(c, rep_rids, gid) && gid < c.group_cap) {
        *d_gid_out = gid;
    } else {
        atomicOr(c.cap_err, 1u);
        *d_gid_out = 0xFFFFFFFFu;
    }
}

// Tier 1a: Ultra-low-register (~20 regs, 0 stack frame) inactive row counter.
__global__ void J3CountInactiveRowsKernel(const uint8_t *pst, uint64_t prows,
                                          const uint64_t *gfmask_or_null, U64 *d_tot_cnt,
                                          uint32_t *d_rep_p1) {
    __shared__ uint64_t s_red[kBlockThreads];
    __shared__ uint32_t s_rep_p1;

    const uint32_t tid = threadIdx.x;
    const uint64_t rows_per_blk = (prows + gridDim.x - 1ULL) / gridDim.x;
    const uint64_t r_beg = static_cast<uint64_t>(blockIdx.x) * rows_per_blk;
    const uint64_t r_end = (r_beg + rows_per_blk < prows) ? (r_beg + rows_per_blk) : prows;
    if (r_beg >= r_end) return;

    uint64_t my_cnt = 0ULL;
    uint32_t my_rep_p1 = 0u;
    if (gfmask_or_null == nullptr) {
        for (uint64_t p = r_beg + tid; p < r_end; p += kBlockThreads) {
            const uint8_t st = pst[p];
            if (st == 1u || st == 2u) {
                if (my_rep_p1 == 0u) my_rep_p1 = static_cast<uint32_t>(p) + 1u;
                ++my_cnt;
            }
        }
    } else {
        for (uint64_t p = r_beg + tid; p < r_end; p += kBlockThreads) {
            const uint8_t st = pst[p];
            if ((st == 1u || st == 2u) && RowIsValid(gfmask_or_null, p)) {
                if (my_rep_p1 == 0u) my_rep_p1 = static_cast<uint32_t>(p) + 1u;
                ++my_cnt;
            }
        }
    }

    const uint64_t blk_cnt = BlockReduceSum256U64(my_cnt, s_red);
    if (tid == 0u) s_rep_p1 = 0u;
    __syncthreads();
    if (my_rep_p1 != 0u) atomicMax(&s_rep_p1, my_rep_p1);
    __syncthreads();
    if (tid == 0u && blk_cnt > 0ULL) {
        atomicAdd(d_tot_cnt, static_cast<U64>(blk_cnt));
        if (s_rep_p1 != 0u) atomicMax(d_rep_p1, s_rep_p1);
    }
}

// Tier 1b: Single-thread finalize for build-only inactive probes (1 group lookup + 1 merge total).
__global__ void J3FinishBuildOnlyInactiveKernel(CoreProbeParams pm, const U64 *d_tot_cnt,
                                                const uint32_t *d_rep_p1) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    const uint64_t tot_cnt = static_cast<uint64_t>(*d_tot_cnt);
    const uint32_t rep_p1 = *d_rep_p1;
    if (tot_cnt == 0ULL || rep_p1 == 0u) return;
    const int32_t rep_rids[2] = {-1, static_cast<int32_t>(rep_p1 - 1u)};
    uint32_t gid = 0u;
    if (J3ResolveConstZeroMatGroup(pm.agg, rep_rids, gid) && gid < pm.agg.group_cap) {
        ZeroMatAggSlot *dst = pm.agg.states + static_cast<size_t>(gid) * pm.agg.num_aggs;
        J3MergeBuildOnlyConstAggs(pm.agg, rep_rids, tot_cnt, dst);
    } else {
        atomicOr(pm.agg.cap_err, 1u);
    }
    atomicAdd(pm.write_pos, static_cast<U64>(tot_cnt));
}

// Tier 2: Low-register (~40-56 regs, 0 stack frame) inactive probe aggregator when all keys are
// build-only (group ID pre-resolved in d_const_gid) and all aggs are fast-classified.
template <uint32_t kMaxAggs>
__global__ void J3InactiveZeroMatConstKeyFastAggKernel(const uint8_t *pst, CoreProbeParams pm,
                                                       const uint32_t *d_const_gid) {
    __shared__ uint64_t s_red_lo[kBlockThreads];
    __shared__ int64_t s_red_hi[kBlockThreads];

    const uint32_t gid = *d_const_gid;
    const ZeroMatAggCtxDev c = pm.agg;
    if (gid >= c.group_cap) return;

    const uint32_t tid = threadIdx.x;
    const uint64_t rows_per_blk = (pm.probe_rows + gridDim.x - 1ULL) / gridDim.x;
    const uint64_t r_beg = static_cast<uint64_t>(blockIdx.x) * rows_per_blk;
    const uint64_t r_end =
        (r_beg + rows_per_blk < pm.probe_rows) ? (r_beg + rows_per_blk) : pm.probe_rows;
    if (r_beg >= r_end) return;

    const uint32_t na = c.num_aggs;
    ZeroMatAggSlot reg_acc[kMaxAggs];
    for (uint32_t a = 0u; a < na; ++a) {
        reg_acc[a] = {
            (c.aggs[a].agg_op == TENZZA_AGG_OP_MIN) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL, 0LL, 0ULL};
    }

    uint64_t my_cnt = 0ULL;
    for (uint64_t p = r_beg + tid; p < r_end; p += kBlockThreads) {
        const uint8_t st = pst[p];
        if (st == 1u || st == 2u) {
            const int32_t rids[2] = {-1, static_cast<int32_t>(p)};
            for (uint32_t a = 0u; a < na; ++a) {
                const ZeroMatAggSpecDev as = c.aggs[a];
                if (as.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
                    ++reg_acc[a].count;
                } else {
                    AccumZeroMatFastOne(as, c.cols[as.col_idx], rids, reg_acc[a]);
                }
            }
            ++my_cnt;
        }
    }

    const uint64_t blk_cnt = BlockReduceSum256U64(my_cnt, s_red_lo);
    if (tid == 0u && blk_cnt > 0ULL) atomicAdd(pm.write_pos, static_cast<U64>(blk_cnt));
    __syncthreads();

    ZeroMatAggSlot *dst_states = c.states + static_cast<size_t>(gid) * na;
    J3ReduceAndMergeRegAccBlock<kMaxAggs>(c, reg_acc, dst_states, s_red_lo, s_red_hi);
}

// Tier 3: Build-only constant group key with arbitrary general E3/filtered probe aggs
// (eliminates 100% of per-row key eval and global group-table probes).
__global__ void J3InactiveZeroMatConstKeyGenAggKernel(const uint8_t *pst, CoreProbeParams pm,
                                                      bool check_gfmask) {
    __shared__ uint64_t s_red_lo[kBlockThreads];
    __shared__ int64_t s_red_hi[kBlockThreads];
    __shared__ int32_t s_rep_p;
    __shared__ uint32_t s_gid;
    __shared__ uint32_t s_gid_ok;

    const uint32_t tid = threadIdx.x;
    const uint64_t rows_per_blk = (pm.probe_rows + gridDim.x - 1ULL) / gridDim.x;
    const uint64_t r_beg = static_cast<uint64_t>(blockIdx.x) * rows_per_blk;
    const uint64_t r_end =
        (r_beg + rows_per_blk < pm.probe_rows) ? (r_beg + rows_per_blk) : pm.probe_rows;
    if (r_beg >= r_end) return;

    const bool emits = (pm.join_kind == TENZZA_JOIN_LEFT || pm.join_kind == TENZZA_JOIN_FULL ||
                        pm.join_kind == TENZZA_JOIN_ANTI || pm.join_kind == TENZZA_JOIN_SINGLE);
    if (!emits) return;

    const ZeroMatAggCtxDev c = pm.agg;
    const uint32_t na = c.num_aggs;
    ZeroMatAggSlot reg_acc[kZeroMatMaxRegAggs];
    for (uint32_t a = 0u; a < na; ++a) {
        reg_acc[a] = {
            (c.aggs[a].agg_op == TENZZA_AGG_OP_MIN) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL, 0LL, 0ULL};
    }

    uint64_t my_cnt = 0ULL;
    int32_t rep_p = -1;
    for (uint64_t p = r_beg + tid; p < r_end; p += kBlockThreads) {
        const uint8_t st = pst[p];
        if (st == 1u || st == 2u) {
            if (check_gfmask && !RowIsValid(c.global_fmask, p)) continue;
            if (rep_p < 0) rep_p = static_cast<int32_t>(p);
            const int32_t rids[2] = {-1, static_cast<int32_t>(p)};
            AccumulateZeroMatRowLocal(c, rids, reg_acc);
            ++my_cnt;
        }
    }

    const uint64_t blk_cnt = BlockReduceSum256U64(my_cnt, s_red_lo);
    if (tid == 0u) {
        s_rep_p = -1;
        s_gid = 0u;
        s_gid_ok = 0u;
    }
    __syncthreads();
    if (rep_p >= 0) atomicMax(&s_rep_p, rep_p);
    __syncthreads();
    if (s_rep_p < 0) return;

    if (tid == 0u) {
        const int32_t rep_rids[2] = {-1, s_rep_p};
        uint32_t gid = 0u;
        if (J3ResolveConstZeroMatGroup(c, rep_rids, gid) && gid < c.group_cap) {
            s_gid = gid;
            s_gid_ok = 1u;
        } else {
            atomicOr(c.cap_err, 1u);
        }
        if (blk_cnt > 0ULL) atomicAdd(pm.write_pos, static_cast<U64>(blk_cnt));
    }
    __syncthreads();
    if (s_gid_ok == 0u) return;

    ZeroMatAggSlot *dst_states = c.states + static_cast<size_t>(s_gid) * na;
    J3ReduceAndMergeRegAccBlock<kZeroMatMaxRegAggs>(c, reg_acc, dst_states, s_red_lo, s_red_hi);
}

template <bool kBitmaskOut, bool kZeroMat>
__global__ void J3InactiveProbesKernel(const uint8_t *pst, CoreProbeParams pm) {
    __shared__ uint32_t s_scan[(!kZeroMat && !kBitmaskOut) ? kBlockScanSmemLen : 1u];
    __shared__ uint64_t s_red[kBlockThreads];
    __shared__ uint64_t s_base;
    __shared__ uint64_t s_blk_total;
    __shared__ alignas(16) uint8_t s_zm_raw[kZeroMat ? kZeroMatSmemCacheBytesJ2 : 16u];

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

    if constexpr (kZeroMat) {
        if (!emits) return;
        ZeroMatBlockPreAgg zm_pre{};
        zm_pre.Init(pm.agg, s_zm_raw, kZeroMatSmemCacheBytesJ2);
        uint64_t my_cnt = 0ULL;
        for (uint64_t p = r_beg + tid; p < r_end; p += kBlockThreads) {
            const uint8_t st = pst[p];
            if (st == 1u || st == 2u) {
                const int32_t rids[2] = {-1, static_cast<int32_t>(p)};
                AccumulateZeroMatRow(pm.agg, rids, &zm_pre);
                ++my_cnt;
            }
        }
        zm_pre.Flush(pm.agg);
        const uint64_t bm = BlockReduceSum256U64(my_cnt, s_red);
        if (tid == 0u && bm > 0ULL) atomicAdd(pm.write_pos, static_cast<U64>(bm));
        return;
    } else if constexpr (kBitmaskOut) {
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

} // namespace

int32_t ExecuteCoreJ3Partitioned(const TenzzaJoinPlanDesc *plan, uint64_t brows, uint64_t prows,
                                        bool dedup_build, bool bitmask_out, bool zero_mat,
                                        bool need_inactive, bool cache_hashes, uint8_t j3_key_mode,
                                        uint32_t pbits, uint32_t b_hist_blks, uint32_t p_hist_blks,
                                        size_t scan_tb, const PreparedZeroMatHost &za,
                                        CoreProbeParams &pm, uint32_t *d_u32, U64 *d_u64,
                                        BumpAlloc &ba, OwnedTempPool &fb, hipStream_t st,
                                        int32_t dev) {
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
    const uint64_t *eff_probe_fmask =
        pm.probe_fmask ? pm.probe_fmask : (zero_mat ? pm.agg.global_fmask : nullptr);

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

    if (need_inactive && zero_mat) {
        J3ClassifyInactiveZeroMatKernel<<<1u, 1u, 0, st>>>(pm.agg, d_has_inact + 1u);
    }

    std::vector<uint32_t> hbo(nparts + 1u), hpo(nparts + 1u);
    uint32_t h_inact_meta[2]{0u, 0u};
    TENZZA_HJ_CHK(HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(hbo.data(), d_bof, (nparts + 1u) * sizeof(uint32_t), hipMemcpyDeviceToHost, st)) ||
                HipFail(hipMemcpyAsync(hpo.data(), d_pof, (nparts + 1u) * sizeof(uint32_t), hipMemcpyDeviceToHost, st)) ||
                (need_inactive && HipFail(hipMemcpyAsync(h_inact_meta, d_has_inact, 2u * sizeof(uint32_t), hipMemcpyDeviceToHost, st))) ||
                HipFail(hipStreamSynchronize(st)),
                TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    const uint32_t h_has_inact = h_inact_meta[0];
    const uint32_t h_inact_mode = h_inact_meta[1];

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
        const size_t fin_reserve = ZeroMatFinalizeReserveBytes(za);
        const size_t avail_ba = (ba.cap > ba.off + fin_reserve) ? (ba.cap - ba.off - fin_reserve) : 0u;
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

    // Launch J3InactiveProbesKernel (or low-register build-only-key fast path) with bounded grid.
    if (need_inactive && h_has_inact != 0u && prows > 0ULL) {
        const bool emits_inact =
            (plan->join_kind == TENZZA_JOIN_LEFT || plan->join_kind == TENZZA_JOIN_FULL ||
             plan->join_kind == TENZZA_JOIN_ANTI || plan->join_kind == TENZZA_JOIN_SINGLE);
        if (zero_mat && emits_inact) {
            const bool check_gfmask =
                (pm.agg.global_fmask != nullptr && pm.probe_fmask != nullptr &&
                 pm.probe_fmask != pm.agg.global_fmask);
            const bool keys_build_only = (h_inact_mode & kJ3InactKeysBuildOnly) != 0u;
            const bool aggs_build_only = (h_inact_mode & kJ3InactAggsBuildOnly) != 0u;
            const bool aggs_fast_only = (h_inact_mode & kJ3InactAggsFastOnly) != 0u;
            if (keys_build_only && aggs_build_only) {
                TENZZA_HJ_CHK(!ZeroAsync(d_has_inact, 4u, st), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
                auto *d_tot_cnt = reinterpret_cast<U64 *>(d_has_inact);
                auto *d_rep_p1 = d_has_inact + 2u;
                const uint32_t inact_grid = std::min<uint32_t>(
                    GridFor(prows), std::max<uint32_t>(1u, prof.multiprocessor_count * 8u));
                J3CountInactiveRowsKernel<<<inact_grid, kBlockThreads, 0, st>>>(
                    d_ps, prows, check_gfmask ? pm.agg.global_fmask : nullptr, d_tot_cnt, d_rep_p1);
                J3FinishBuildOnlyInactiveKernel<<<1u, 1u, 0, st>>>(pm, d_tot_cnt, d_rep_p1);
            } else if (keys_build_only && aggs_fast_only && !check_gfmask &&
                       za.na <= kZeroMatMaxRegAggs) {
                const int32_t rep_p = static_cast<int32_t>(h_has_inact - 1u);
                uint32_t *d_const_gid = d_has_inact;
                J3ResolveConstGroupOnceKernel<<<1u, 1u, 0, st>>>(pm.agg, rep_p, d_const_gid);
                const uint32_t inact_grid = std::min<uint32_t>(
                    GridFor(prows), std::max<uint32_t>(1u, prof.multiprocessor_count * 8u));
                if (za.na <= 4u) {
                    J3InactiveZeroMatConstKeyFastAggKernel<4u><<<inact_grid, kBlockThreads, 0, st>>>(
                        d_ps, pm, d_const_gid);
                } else {
                    J3InactiveZeroMatConstKeyFastAggKernel<kZeroMatMaxRegAggs>
                        <<<inact_grid, kBlockThreads, 0, st>>>(d_ps, pm, d_const_gid);
                }
            } else if (keys_build_only && za.na <= kZeroMatMaxRegAggs) {
                const uint32_t inact_grid = std::min<uint32_t>(
                    GridFor(prows), std::max<uint32_t>(1u, prof.multiprocessor_count * 4u));
                J3InactiveZeroMatConstKeyGenAggKernel<<<inact_grid, kBlockThreads, 0, st>>>(
                    d_ps, pm, check_gfmask);
            } else {
                const uint32_t inact_grid = std::min<uint32_t>(
                    GridFor(prows), std::max<uint32_t>(1u, prof.multiprocessor_count * 4u));
                J3InactiveProbesKernel<false, true><<<inact_grid, kBlockThreads, 0, st>>>(d_ps, pm);
            }
        } else {
            const uint32_t inact_max_blks = zero_mat
                ? std::max<uint32_t>(1u, prof.multiprocessor_count * 4u)
                : std::max<uint32_t>(1u, prof.multiprocessor_count * 8u);
            const uint32_t inact_grid = std::min<uint32_t>(GridFor(prows), inact_max_blks);
            if (zero_mat) J3InactiveProbesKernel<false, true><<<inact_grid, kBlockThreads, 0, st>>>(d_ps, pm);
            else if (bitmask_out) J3InactiveProbesKernel<true, false><<<inact_grid, kBlockThreads, 0, st>>>(d_ps, pm);
            else J3InactiveProbesKernel<false, false><<<inact_grid, kBlockThreads, 0, st>>>(d_ps, pm);
        }
        TENZZA_HJ_CHK(HipFail(hipGetLastError()), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    }

    if (act_parts.empty()) return TENZZA_JOIN_OK;

    pm.bloom = no_bl;
    pm.bloom_pruned = nullptr;

    for (const auto &wl : wave_launches) {
        const J3WavePartDesc *d_wp = d_wparts + wl.part_off;
        if (wl.slot_off > 0ULL) {
            if (dedup_build) {
                TENZZA_HJ_CHK(!ZeroAsync(static_cast<uint64_t *>(d_batch_ht), static_cast<size_t>(wl.slot_off), st),
                            TENZZA_JOIN_ERR_KERNEL_LAUNCH);
            } else {
                J3InitChainSlotsKernel<<<GridFor(wl.slot_off), kBlockThreads, 0, st>>>(
                    static_cast<J3ChainSlot8 *>(d_batch_ht), wl.slot_off);
            }
        }
        if (j3_key_mode == 1u) {
            LaunchJ3WaveByKeyMode<1u>(dedup_build, bitmask_out, zero_mat, wl.build_blks,
                                      wl.probe_blks, d_wp, wl.num_parts, d_b_entries, nullptr,
                                      d_p_entries, nullptr, d_batch_ht, d_batch_dup, pm,
                                      d_u32 + 1u, st);
        } else if (j3_key_mode == 2u) {
            LaunchJ3WaveByKeyMode<2u>(dedup_build, bitmask_out, zero_mat, wl.build_blks,
                                      wl.probe_blks, d_wp, wl.num_parts, d_b_entries, d_b_keys64,
                                      d_p_entries, d_p_keys64, d_batch_ht, d_batch_dup, pm,
                                      d_u32 + 1u, st);
        } else {
            LaunchJ3WaveByKeyMode<0u>(dedup_build, bitmask_out, zero_mat, wl.build_blks,
                                      wl.probe_blks, d_wp, wl.num_parts, d_b_entries, nullptr,
                                      d_p_entries, nullptr, d_batch_ht, d_batch_dup, pm,
                                      d_u32 + 1u, st);
        }
        TENZZA_HJ_CHK(HipFail(hipGetLastError()), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    }
    return TENZZA_JOIN_OK;
}

} // namespace tenzza::join::core
