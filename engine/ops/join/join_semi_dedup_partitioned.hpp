// SPDX-License-Identifier: Apache-2.0
// Tier 2 L2-Partitioned High-NDV Dedup HashSet (256..1024 partitions).
// Included inside the anonymous namespace of join_semi_dedup_hashset.hip.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#pragma once

// ---------------------------------------------------------------------------
// 3. Tier 2: L2-Partitioned High-NDV Dedup HashSet (256..1024 Partitions)
//    - Inline 64-bit keys (pack_mode 0/1): ZERO build-key DRAM pointer chases!
//    - Indirect 128-bit & VARCHAR (pack_mode 2/3): compact 8B L2 dedup slots!
//    - Build-Bloom fast-accept (ANTI) / fast-reject (SEMI) / fast-false (MARK)
//      integrated directly in Phase 2.2 Probe Partitioning!
// ---------------------------------------------------------------------------

template <int kKeyMode>
__global__ void PartBuildHistKernel(DedupKeyPlan kp, uint64_t build_rows, uint32_t pbits,
                                    uint64_t *d_tmp_hash, uint32_t *d_blk_hist,
                                    uint32_t *d_bmeta) {
    __shared__ uint32_t s_hist[kMaxParts];
    __shared__ uint32_t s_flags; // bit0=has_zero, bit1=has_null

    const uint32_t tid = threadIdx.x;
    const uint32_t nparts = 1u << pbits;
    const uint32_t sh = 64u - pbits;
    const uint32_t pmask = nparts - 1u;
    const uint32_t copies = (nparts <= 256u) ? 4u : ((nparts <= 512u) ? 2u : 1u);
    const uint32_t total_bins = nparts * copies;
    const uint32_t sub_off = (tid & (copies - 1u)) * nparts;
    for (uint32_t b = tid; b < total_bins; b += kBlockThreads) s_hist[b] = 0u;
    if (tid == 0u) s_flags = 0u;
    __syncthreads();

    volatile uint32_t *vs_flags = &s_flags;
    const uint32_t g = gridDim.x;
    const uint64_t rows_per_blk = (build_rows + g - 1ULL) / g;
    const uint64_t r_beg = static_cast<uint64_t>(blockIdx.x) * rows_per_blk;
    const uint64_t r_end = (r_beg + rows_per_blk < build_rows) ? (r_beg + rows_per_blk) : build_rows;

    for (uint64_t r = r_beg + tid; r < r_end; r += kBlockThreads) {
        bool is_null = false;
        uint64_t h = 0ULL;
        if constexpr (kKeyMode == 0) {
            const uint64_t key = ReadPacked64(
                kp.bk0, kp.bk1, kp.mask0, kp.mask1, kp.shift0, kp.pack_mode, r, is_null);
            if (is_null) {
                if ((*vs_flags & 2u) == 0u) atomicOr(&s_flags, 2u);
                continue;
            }
            if (key == 0ULL) {
                if ((*vs_flags & 1u) == 0u) atomicOr(&s_flags, 1u);
                continue;
            }
            h = SplitMix64(key);
        } else if constexpr (kKeyMode == 1) {
            uint64_t k0 = 0ULL, k1 = 0ULL;
            ReadKey128(kp.bk0, kp.bk1, r, k0, k1, is_null);
            if (is_null) {
                if ((*vs_flags & 2u) == 0u) atomicOr(&s_flags, 2u);
                continue;
            }
            if (k0 == 0ULL && k1 == 0ULL) {
                if ((*vs_flags & 1u) == 0u) atomicOr(&s_flags, 1u);
                continue;
            }
            h = Hash128(k0, k1);
        } else {
            h = HashSingleVarcharDedup(*kp.d_bcol_str, r, is_null);
            if (is_null) {
                if ((*vs_flags & 2u) == 0u) atomicOr(&s_flags, 2u);
                if (d_tmp_hash != nullptr) d_tmp_hash[r] = 0ULL;
                continue;
            }
            if (d_tmp_hash != nullptr) d_tmp_hash[r] = h;
        }
        const uint32_t part = static_cast<uint32_t>((h >> sh) & pmask);
        atomicAdd(&s_hist[sub_off + part], 1u);
    }
    __syncthreads();

    for (uint32_t p = tid; p < nparts; p += kBlockThreads) {
        uint32_t sum = s_hist[p];
        for (uint32_t c = 1u; c < copies; ++c) sum += s_hist[c * nparts + p];
        d_blk_hist[static_cast<size_t>(p) * g + blockIdx.x] = sum;
    }
    if (blockIdx.x == 0u && tid == 0u) {
        d_blk_hist[static_cast<size_t>(nparts) * g] = 0u;
    }
    if (tid == 0u) {
        const uint32_t fl = s_flags;
        if ((fl & 1u) != 0u && d_bmeta[2] == 0u) atomicOr(&d_bmeta[2], 1u);
        if ((fl & 2u) != 0u && d_bmeta[3] == 0u) atomicOr(&d_bmeta[3], 1u);
    }
}

__global__ void ExtractPartOffsKernel(const uint32_t *d_blk_off, uint32_t nparts, uint32_t g,
                                      uint32_t *d_part_off) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t lim = static_cast<uint64_t>(nparts) + 1ULL;
    for (uint64_t p = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; p < lim;
         p += stride) {
        d_part_off[p] = d_blk_off[static_cast<size_t>(p) * g];
    }
}

template <int kKeyMode>
__global__ void PartBuildScatterKernel(DedupKeyPlan kp, uint64_t build_rows, uint32_t pbits,
                                       const uint64_t *d_tmp_hash, const uint32_t *d_blk_off,
                                       uint64_t *d_b_keys, PartRowEntry *d_b_rows) {
    __shared__ uint32_t s_cur[kMaxParts];

    const uint32_t tid = threadIdx.x;
    const uint32_t nparts = 1u << pbits;
    const uint32_t sh = 64u - pbits;
    const uint32_t pmask = nparts - 1u;
    const uint32_t g = gridDim.x;
    for (uint32_t p = tid; p < nparts; p += kBlockThreads) {
        s_cur[p] = d_blk_off[static_cast<size_t>(p) * g + blockIdx.x];
    }
    __syncthreads();

    const uint64_t rows_per_blk = (build_rows + g - 1ULL) / g;
    const uint64_t r_beg = static_cast<uint64_t>(blockIdx.x) * rows_per_blk;
    const uint64_t r_end = (r_beg + rows_per_blk < build_rows) ? (r_beg + rows_per_blk) : build_rows;

    for (uint64_t r = r_beg + tid; r < r_end; r += kBlockThreads) {
        if constexpr (kKeyMode == 0) {
            bool is_null = false;
            const uint64_t key = ReadPacked64(
                kp.bk0, kp.bk1, kp.mask0, kp.mask1, kp.shift0, kp.pack_mode, r, is_null);
            if (is_null || key == 0ULL) continue;
            const uint64_t h = SplitMix64(key);
            const uint32_t dst = atomicAdd(&s_cur[static_cast<uint32_t>((h >> sh) & pmask)], 1u);
            d_b_keys[dst] = key;
        } else if constexpr (kKeyMode == 1) {
            bool is_null = false;
            uint64_t k0 = 0ULL, k1 = 0ULL;
            ReadKey128(kp.bk0, kp.bk1, r, k0, k1, is_null);
            if (is_null || (k0 == 0ULL && k1 == 0ULL)) continue;
            const uint64_t h = Hash128(k0, k1);
            const uint32_t dst = atomicAdd(&s_cur[static_cast<uint32_t>((h >> sh) & pmask)], 1u);
            d_b_rows[dst] = PartRowEntry{NonZeroHash32(h), static_cast<uint32_t>(r)};
        } else {
            uint64_t h = 0ULL;
            if (d_tmp_hash != nullptr) {
                h = d_tmp_hash[r];
                if (h == 0ULL) continue;
            } else {
                bool is_null = false;
                h = HashSingleVarcharDedup(*kp.d_bcol_str, r, is_null);
                if (is_null) continue;
            }
            const uint32_t dst = atomicAdd(&s_cur[static_cast<uint32_t>((h >> sh) & pmask)], 1u);
            d_b_rows[dst] = PartRowEntry{NonZeroHash32(h), static_cast<uint32_t>(r)};
        }
    }
}

template <int kKeyMode>
__global__ void PartProbeHistKernel(DedupKeyPlan kp, uint64_t probe_rows, uint32_t pbits,
                                    int32_t join_kind, const uint32_t *d_bmeta,
                                    DedupBloomDev bl, const uint64_t *d_probe_fmask,
                                    uint8_t *d_p_imm, uint64_t *d_tmp_hash,
                                    uint32_t *d_blk_hist, uint32_t *d_has_imm,
                                    U64 *d_pruned_cnt) {
    __shared__ uint32_t s_hist[kMaxParts];
    __shared__ uint64_t s_pruned[kBlockThreads];
    __shared__ uint32_t s_has_imm;

    const uint32_t tid = threadIdx.x;
    const uint32_t nparts = 1u << pbits;
    const uint32_t sh = 64u - pbits;
    const uint32_t pmask = nparts - 1u;
    const uint32_t copies = (nparts <= 256u) ? 4u : ((nparts <= 512u) ? 2u : 1u);
    const uint32_t total_bins = nparts * copies;
    const uint32_t sub_off = (tid & (copies - 1u)) * nparts;
    for (uint32_t b = tid; b < total_bins; b += kBlockThreads) s_hist[b] = 0u;
    if (tid == 0u) s_has_imm = 0u;
    __syncthreads();

    const uint8_t has_zero = (d_bmeta[2] != 0u) ? 1u : 0u;
    const uint8_t b_has_null = (d_bmeta[3] != 0u) ? 1u : 0u;
    const bool is_semi = (join_kind == TENZZA_JOIN_SEMI);
    const bool is_mark = (join_kind == TENZZA_JOIN_MARK);
    const uint32_t g = gridDim.x;
    const uint64_t rows_per_blk = (probe_rows + g - 1ULL) / g;
    const uint64_t r_beg = static_cast<uint64_t>(blockIdx.x) * rows_per_blk;
    const uint64_t r_end = (r_beg + rows_per_blk < probe_rows) ? (r_beg + rows_per_blk) : probe_rows;

    uint64_t my_pruned = 0ULL;
    uint32_t my_imm_flag = 0u;
    for (uint64_t r = r_beg + tid; r < r_end; r += kBlockThreads) {
        if (d_probe_fmask != nullptr && !RowIsValid(d_probe_fmask, r)) {
            d_p_imm[r] = kImmSkip;
            if (is_mark) my_imm_flag = 1u;
            if (d_tmp_hash != nullptr) d_tmp_hash[r] = 0ULL;
            continue;
        }
        bool is_null = false;
        uint64_t h = 0ULL;
        bool is_zero_key = false;
        bool bloom_pass = true;

        if constexpr (kKeyMode == 0) {
            uint64_t raw0 = 0ULL, raw1 = 0ULL;
            const uint64_t key = ReadPacked64AndRaw(
                kp.pk0, kp.pk1, kp.mask0, kp.mask1, kp.shift0, kp.pack_mode,
                r, raw0, raw1, is_null);
            if (!is_null) {
                if (key == 0ULL) {
                    is_zero_key = true;
                } else {
                    if (bl.enabled != 0u) bloom_pass = DedupBloomPassFixed(bl, kp.num_keys, raw0, raw1);
                    if (bloom_pass) h = SplitMix64(key);
                }
            }
        } else if constexpr (kKeyMode == 1) {
            uint64_t k0 = 0ULL, k1 = 0ULL;
            ReadKey128(kp.pk0, kp.pk1, r, k0, k1, is_null);
            if (!is_null) {
                if (k0 == 0ULL && k1 == 0ULL) {
                    is_zero_key = true;
                } else {
                    if (bl.enabled != 0u) bloom_pass = DedupBloomPassFixed(bl, 2u, k0, k1);
                    if (bloom_pass) h = Hash128(k0, k1);
                }
            }
        } else {
            h = HashSingleVarcharDedup(*kp.d_pcol_str, r, is_null);
            if (!is_null && bl.enabled != 0u && bl.d_words != nullptr && bl.num_blocks > 0ULL) {
                bloom_pass = BloomBlockTest(bl.d_words, bl.num_blocks, h);
            }
        }

        if (is_null) {
            if (kp.ndf_mode == 1u) {
                if (b_has_null != 0u) {
                    d_p_imm[r] = kImmMatched;
                    if (is_semi || is_mark) my_imm_flag = 1u;
                } else {
                    d_p_imm[r] = kImmUnmatchedNonNull;
                    if (!is_semi) my_imm_flag = 1u;
                }
            } else {
                d_p_imm[r] = kImmNullProbe;
                if (!is_semi) my_imm_flag = 1u;
            }
            if (d_tmp_hash != nullptr) d_tmp_hash[r] = 0ULL;
            continue;
        }
        if (is_zero_key) {
            if (has_zero != 0u) {
                d_p_imm[r] = kImmMatched;
                if (is_semi || is_mark) my_imm_flag = 1u;
            } else {
                d_p_imm[r] = kImmUnmatchedNonNull;
                if (!is_semi) my_imm_flag = 1u;
            }
            if (d_tmp_hash != nullptr) d_tmp_hash[r] = 0ULL;
            continue;
        }
        if (!bloom_pass) {
            ++my_pruned;
            d_p_imm[r] = is_semi ? kImmSkip : kImmUnmatchedNonNull;
            if (!is_semi) my_imm_flag = 1u;
            if (d_tmp_hash != nullptr) d_tmp_hash[r] = 0ULL;
            continue;
        }

        d_p_imm[r] = kImmPartitioned;
        if (d_tmp_hash != nullptr) d_tmp_hash[r] = h;
        atomicAdd(&s_hist[sub_off + static_cast<uint32_t>((h >> sh) & pmask)], 1u);
    }
    if (my_imm_flag != 0u) atomicOr(&s_has_imm, 1u);
    __syncthreads();

    for (uint32_t p = tid; p < nparts; p += kBlockThreads) {
        uint32_t sum = s_hist[p];
        for (uint32_t c = 1u; c < copies; ++c) sum += s_hist[c * nparts + p];
        d_blk_hist[static_cast<size_t>(p) * g + blockIdx.x] = sum;
    }
    if (blockIdx.x == 0u && tid == 0u) {
        d_blk_hist[static_cast<size_t>(nparts) * g] = 0u;
    }
    if (tid == 0u && s_has_imm != 0u && d_has_imm != nullptr) atomicOr(d_has_imm, 1u);
    if (bl.enabled != 0u && d_pruned_cnt != nullptr) {
        const uint64_t bp = BlockReduceSum256U64(my_pruned, s_pruned);
        if (tid == 0u && bp > 0ULL) atomicAdd(d_pruned_cnt, static_cast<U64>(bp));
    }
}

template <int kKeyMode>
__global__ void PartProbeScatterKernel(DedupKeyPlan kp, uint64_t probe_rows, uint32_t pbits,
                                       const uint8_t *d_p_imm, const uint64_t *d_tmp_hash,
                                       const uint32_t *d_blk_off, uint64_t *d_p_keys,
                                       uint32_t *d_p_rids, PartRowEntry *d_p_rows) {
    __shared__ uint32_t s_cur[kMaxParts];

    const uint32_t tid = threadIdx.x;
    const uint32_t nparts = 1u << pbits;
    const uint32_t sh = 64u - pbits;
    const uint32_t pmask = nparts - 1u;
    const uint32_t g = gridDim.x;
    for (uint32_t p = tid; p < nparts; p += kBlockThreads) {
        s_cur[p] = d_blk_off[static_cast<size_t>(p) * g + blockIdx.x];
    }
    __syncthreads();

    const uint64_t rows_per_blk = (probe_rows + g - 1ULL) / g;
    const uint64_t r_beg = static_cast<uint64_t>(blockIdx.x) * rows_per_blk;
    const uint64_t r_end = (r_beg + rows_per_blk < probe_rows) ? (r_beg + rows_per_blk) : probe_rows;

    for (uint64_t r = r_beg + tid; r < r_end; r += kBlockThreads) {
        if (d_p_imm[r] != kImmPartitioned) continue;
        if constexpr (kKeyMode == 0) {
            bool is_null = false;
            const uint64_t key = ReadPacked64(
                kp.pk0, kp.pk1, kp.mask0, kp.mask1, kp.shift0, kp.pack_mode, r, is_null);
            const uint64_t h = SplitMix64(key);
            const uint32_t dst = atomicAdd(&s_cur[static_cast<uint32_t>((h >> sh) & pmask)], 1u);
            d_p_keys[dst] = key;
            d_p_rids[dst] = static_cast<uint32_t>(r);
        } else if constexpr (kKeyMode == 1) {
            bool is_null = false;
            uint64_t k0 = 0ULL, k1 = 0ULL;
            ReadKey128(kp.pk0, kp.pk1, r, k0, k1, is_null);
            const uint64_t h = Hash128(k0, k1);
            const uint32_t dst = atomicAdd(&s_cur[static_cast<uint32_t>((h >> sh) & pmask)], 1u);
            d_p_rows[dst] = PartRowEntry{NonZeroHash32(h), static_cast<uint32_t>(r)};
        } else {
            uint64_t h = 0ULL;
            if (d_tmp_hash != nullptr) {
                h = d_tmp_hash[r];
            } else {
                bool is_null = false;
                h = HashSingleVarcharDedup(*kp.d_pcol_str, r, is_null);
            }
            const uint32_t dst = atomicAdd(&s_cur[static_cast<uint32_t>((h >> sh) & pmask)], 1u);
            d_p_rows[dst] = PartRowEntry{NonZeroHash32(h), static_cast<uint32_t>(r)};
        }
    }
}

template <int kOutMode>
__global__ void EmitImmediateProbeKernel(const uint8_t *d_p_imm, uint64_t probe_rows,
                                         int32_t join_kind, uint8_t b_has_null,
                                         uint64_t max_cap, uint64_t *d_bitmask_out,
                                         int32_t *d_probe_out, int32_t *d_build_out,
                                         uint8_t *d_mark_vals, uint64_t *d_mark_valid,
                                         U64 *d_out_cnt) {
    __shared__ uint8_t s_pass[(kOutMode == 1 || kOutMode == 3) ? 1u : kBlockThreads];
    __shared__ uint8_t s_packed[(kOutMode == 1 || kOutMode == 3) ? 1u : 32u];
    __shared__ uint64_t s_red[(kOutMode == 0 || kOutMode == 3) ? kBlockThreads : 1u];
    __shared__ uint32_t s_scan[(kOutMode == 1) ? kBlockScanSmemLen : 1u];
    __shared__ uint64_t s_base;

    const uint32_t tid = threadIdx.x;
    const uint64_t alim = ((probe_rows + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const bool is_semi = (join_kind == TENZZA_JOIN_SEMI);
    uint64_t my_cnt = 0ULL;

    for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
         bb += block_stride) {
        const uint64_t p = bb + tid;
        const bool in_range = (p < probe_rows);
        const uint8_t imm = in_range ? d_p_imm[p] : kImmPartitioned;

        if constexpr (kOutMode == 0) {
            const bool keep = in_range &&
                              (is_semi ? (imm == kImmMatched)
                                       : (imm == kImmUnmatchedNonNull || imm == kImmNullProbe));
            my_cnt +=
                Pack256BoolTileToBitmask(keep, bb, probe_rows, s_pass, s_packed, d_bitmask_out);
        } else if constexpr (kOutMode == 3) {
            const bool keep = in_range &&
                              (is_semi ? (imm == kImmMatched)
                                       : (imm == kImmUnmatchedNonNull || imm == kImmNullProbe));
            if (keep) ++my_cnt;
        } else if constexpr (kOutMode == 1) {
            const bool keep = in_range &&
                              (is_semi ? (imm == kImmMatched)
                                       : (imm == kImmUnmatchedNonNull || imm == kImmNullProbe));
            uint32_t bt = 0u;
            const uint32_t mo = BlockExclScan256(keep ? 1u : 0u, s_scan, bt);
            if (tid == 0u) s_base = bt ? static_cast<uint64_t>(atomicAdd(d_out_cnt, bt)) : 0ULL;
            __syncthreads();
            if (keep && s_base + mo < max_cap) {
                d_probe_out[s_base + mo] = static_cast<int32_t>(p);
                if (d_build_out != nullptr) d_build_out[s_base + mo] = -1;
            }
            __syncthreads();
        } else {
            bool mark_valid = false;
            if (in_range && imm != kImmPartitioned) {
                d_mark_vals[p] = (imm == kImmMatched) ? 1u : 0u;
                mark_valid = (imm == kImmMatched) ||
                             (imm == kImmUnmatchedNonNull && b_has_null == 0u);
            }
            if (d_mark_valid != nullptr) {
                (void)Pack256BoolTileToBitmask(
                    mark_valid, bb, probe_rows, s_pass, s_packed, d_mark_valid);
            }
        }
    }

    if constexpr (kOutMode == 0 || kOutMode == 3) {
        const uint64_t bm = BlockReduceSum256U64(my_cnt, s_red);
        if (tid == 0u && bm > 0ULL) atomicAdd(d_out_cnt, static_cast<U64>(bm));
    }
}

template <bool kBuild>
__device__ __forceinline__ uint32_t FindPartByBlk(const PartWaveDesc *parts, uint32_t np,
                                                  uint32_t blk) {
    uint32_t lo = 0u, hi = np;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        const uint32_t beg = kBuild ? parts[mid].build_blk_start : parts[mid].probe_blk_start;
        const uint32_t end = kBuild ? parts[mid].build_blk_end : parts[mid].probe_blk_end;
        if (blk < beg) hi = mid;
        else if (blk >= end) lo = mid + 1u;
        else return mid;
    }
    return np;
}

// Batched L2-resident dedup build (kKeyMode: 0=64b inline, 1=128b indirect, 2=VARCHAR indirect).
template <int kKeyMode, bool kCheckOvf>
__global__ void PartBatchedBuildKernel(const PartWaveDesc *parts, uint32_t num_parts,
                                       DedupKeyPlan kp, const uint64_t *d_b_keys,
                                       const PartRowEntry *d_b_rows, uint64_t *d_batch_ht,
                                       uint32_t *d_part_ucnt, uint32_t *d_ovf_flag) {
    __shared__ uint32_t s_pidx;
    __shared__ uint64_t s_filt[kSmemFiltCap];

    const uint32_t tid = threadIdx.x;
    if (tid == 0u) s_pidx = FindPartByBlk<true>(parts, num_parts, blockIdx.x);
    __syncthreads();
    const uint32_t pidx = s_pidx;
    if (pidx >= num_parts) return;

    const PartWaveDesc pt = parts[pidx];
    if (pt.b_count == 0u) return;

    for (uint32_t i = tid; i < kSmemFiltCap; i += kBlockThreads) s_filt[i] = 0ULL;
    __syncthreads();

    volatile uint64_t *vs_filt = s_filt;
    const uint32_t nblks = pt.build_blk_end - pt.build_blk_start;
    const uint32_t lblk = blockIdx.x - pt.build_blk_start;
    const uint32_t per_blk = (pt.b_count + nblks - 1u) / nblks;
    const uint32_t beg = lblk * per_blk;
    const uint32_t end = (beg + per_blk < pt.b_count) ? (beg + per_blk) : pt.b_count;

    uint64_t *d_ht = d_batch_ht + pt.ht_slot_off;
    const uint32_t mask = pt.ht_mask;
    const uint32_t max_steps = kCheckOvf ? kPartBuildMaxProbe : (mask + 1u);

    for (uint32_t i = beg + tid; i < end; i += kBlockThreads) {
        U64 claim = 0ULL;
        uint32_t h32 = 0u;
        uint32_t brow = 0u;
        uint64_t k0 = 0ULL, k1 = 0ULL;
        if constexpr (kKeyMode == 0) {
            const uint64_t key = d_b_keys[pt.b_start + i];
            claim = static_cast<U64>(key);
            h32 = static_cast<uint32_t>(SplitMix64(key));
        } else {
            const PartRowEntry be = d_b_rows[pt.b_start + i];
            h32 = be.hash32;
            brow = be.row_id;
            claim = (static_cast<U64>(h32) << 32u) | static_cast<U64>(brow + 1u);
            if constexpr (kKeyMode == 1) {
                k0 = LoadKeyCanon64(kp.bk0, brow);
                k1 = LoadKeyCanon64(kp.bk1, brow);
            }
        }

        uint32_t sp = h32 & kSmemFiltMask;
        bool smem_hit = false;
        #pragma unroll 1
        for (uint32_t s = 0u; s < kSmemFiltSteps; ++s) {
            U64 sv = static_cast<U64>(vs_filt[sp]);
            if constexpr (kKeyMode == 0) {
                if (sv == claim) { smem_hit = true; break; }
                if (sv == 0ULL) {
                    const U64 old = atomicCAS(reinterpret_cast<U64 *>(&s_filt[sp]), 0ULL, claim);
                    if (old == claim) smem_hit = true;
                    if (old == 0ULL || old == claim) break;
                }
            } else {
                if (sv == 0ULL) {
                    const U64 old = atomicCAS(reinterpret_cast<U64 *>(&s_filt[sp]), 0ULL, claim);
                    if (old == 0ULL) break;
                    sv = old;
                }
                if (static_cast<uint32_t>(sv >> 32u) == h32) {
                    const uint32_t rep = static_cast<uint32_t>(sv) - 1u;
                    const bool eq = (kKeyMode == 2)
                        ? StringsEqualExact(kp.d_bcol_str->str, rep, kp.d_bcol_str->str, brow)
                        : (LoadKeyCanon64(kp.bk0, rep) == k0 && LoadKeyCanon64(kp.bk1, rep) == k1);
                    if (eq) { smem_hit = true; break; }
                }
            }
            sp = (sp + 1u) & kSmemFiltMask;
        }
        if (smem_hit) continue;

        if constexpr (kCheckOvf) {
            if (__hip_atomic_load(d_ovf_flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) {
                break;
            }
        }
        uint32_t pos = h32 & mask;
        bool placed = false;
        #pragma unroll 1
        for (uint32_t step = 0u; step < max_steps; ++step) {
            U64 cur = __hip_atomic_load(
                reinterpret_cast<const U64 *>(&d_ht[pos]), __ATOMIC_RELAXED,
                __HIP_MEMORY_SCOPE_AGENT);
            if constexpr (kKeyMode == 0) {
                if (cur == claim) { placed = true; break; }
                if (cur == 0ULL) {
                    const U64 old = atomicCAS(reinterpret_cast<U64 *>(&d_ht[pos]), 0ULL, claim);
                    if (old == 0ULL) {
                        if constexpr (kCheckOvf) {
                            if (atomicAdd(&d_part_ucnt[pidx], 1u) + 1u > pt.max_unique) {
                                atomicOr(d_ovf_flag, 1u);
                            }
                        }
                        placed = true;
                        break;
                    }
                    if (old == claim) { placed = true; break; }
                }
            } else {
                if (cur == 0ULL) {
                    const U64 old = atomicCAS(reinterpret_cast<U64 *>(&d_ht[pos]), 0ULL, claim);
                    if (old == 0ULL) {
                        if constexpr (kCheckOvf) {
                            if (atomicAdd(&d_part_ucnt[pidx], 1u) + 1u > pt.max_unique) {
                                atomicOr(d_ovf_flag, 1u);
                            }
                        }
                        placed = true;
                        break;
                    }
                    cur = old;
                }
                if (static_cast<uint32_t>(cur >> 32u) == h32) {
                    const uint32_t rep = static_cast<uint32_t>(cur) - 1u;
                    const bool eq = (kKeyMode == 2)
                        ? StringsEqualExact(kp.d_bcol_str->str, rep, kp.d_bcol_str->str, brow)
                        : (LoadKeyCanon64(kp.bk0, rep) == k0 && LoadKeyCanon64(kp.bk1, rep) == k1);
                    if (eq) { placed = true; break; }
                }
            }
            pos = (pos + 1u) & mask;
        }
        if constexpr (kCheckOvf) {
            if (!placed) atomicOr(d_ovf_flag, 1u);
        }
    }
}

// Batched L2-resident dedup probe (kKeyMode: 0=64b inline, 1=128b, 2=VARCHAR; kOutMode: 0/1/2/3).
template <int kKeyMode, int kOutMode>
__global__ void PartBatchedProbeKernel(
    const PartWaveDesc *parts, uint32_t num_parts, DedupKeyPlan kp,
    const uint64_t *d_p_keys, const uint32_t *d_p_rids, const PartRowEntry *d_p_rows,
    const uint64_t *d_batch_ht, int32_t join_kind, uint8_t b_has_null, uint64_t max_cap,
    uint64_t *d_bitmask_out, int32_t *d_probe_out, int32_t *d_build_out,
    uint8_t *d_mark_vals, uint64_t *d_mark_valid, U64 *d_out_cnt,
    const volatile uint32_t *d_abort_flag) {
    __shared__ uint32_t s_pidx;
    __shared__ uint32_t s_scan[(kOutMode == 1) ? kBlockScanSmemLen : 1u];
    __shared__ uint64_t s_red[(kOutMode == 0 || kOutMode == 3) ? kBlockThreads : 1u];
    __shared__ uint64_t s_base;
    __shared__ uint32_t s_aborted;

    const uint32_t tid = threadIdx.x;
    if (tid == 0u) s_pidx = FindPartByBlk<false>(parts, num_parts, blockIdx.x);
    __syncthreads();
    const uint32_t pidx = s_pidx;
    if (pidx >= num_parts) return;

    const PartWaveDesc pt = parts[pidx];
    if (pt.p_count == 0u) return;

    const uint32_t nblks = pt.probe_blk_end - pt.probe_blk_start;
    const uint32_t lblk = blockIdx.x - pt.probe_blk_start;
    const uint32_t per_blk =
        ((pt.p_count + nblks - 1u) / nblks + kBlockThreads - 1u) & ~(kBlockThreads - 1u);
    const uint32_t slice_beg = lblk * per_blk;
    if (slice_beg >= pt.p_count) return;
    const uint32_t slice_end = (slice_beg + per_blk < pt.p_count) ? (slice_beg + per_blk) : pt.p_count;
    const uint32_t aligned_end =
        slice_beg + ((slice_end - slice_beg + kBlockThreads - 1u) / kBlockThreads) * kBlockThreads;

    const uint64_t *d_ht = (pt.b_count > 0u) ? (d_batch_ht + pt.ht_slot_off) : nullptr;
    const uint32_t mask = pt.ht_mask;
    const bool is_semi = (join_kind == TENZZA_JOIN_SEMI);
    uint32_t *u32_bm = (kOutMode == 0) ? reinterpret_cast<uint32_t *>(d_bitmask_out) : nullptr;
    uint32_t *u32_mv =
        (kOutMode == 2 && d_mark_valid != nullptr) ? reinterpret_cast<uint32_t *>(d_mark_valid) : nullptr;
    uint64_t my_cnt = 0ULL;
    uint32_t cancel_iter = 0u;

    for (uint32_t base = slice_beg; base < aligned_end; base += kBlockThreads, ++cancel_iter) {
        if (d_abort_flag != nullptr && cancel_iter > 0u && (cancel_iter & 255u) == 0u) {
            if (tid == 0u) {
                s_aborted = tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag) ? 1u : 0u;
            }
            __syncthreads();
            if (s_aborted != 0u) return;
        }
        const uint32_t li = base + tid;
        const bool act = (li < slice_end);
        uint32_t prow = 0u;
        bool matched = false;

        if (act) {
            const uint32_t idx = pt.p_start + li;
            if constexpr (kKeyMode == 0) {
                prow = d_p_rids[idx];
                if (pt.b_count > 0u) {
                    const uint64_t key = d_p_keys[idx];
                    uint32_t pos = static_cast<uint32_t>(SplitMix64(key)) & mask;
                    #pragma unroll 1
                    for (uint32_t step = 0u; step <= mask; ++step) {
                        const uint64_t cur = d_ht[pos];
                        if (cur == 0ULL) break;
                        if (cur == key) { matched = true; break; }
                        pos = (pos + 1u) & mask;
                    }
                }
            } else {
                const PartRowEntry pe = d_p_rows[idx];
                prow = pe.row_id;
                if (pt.b_count > 0u) {
                    const uint64_t pk0 = (kKeyMode == 1) ? LoadKeyCanon64(kp.pk0, prow) : 0ULL;
                    const uint64_t pk1 = (kKeyMode == 1) ? LoadKeyCanon64(kp.pk1, prow) : 0ULL;
                    uint32_t pos = pe.hash32 & mask;
                    #pragma unroll 1
                    for (uint32_t step = 0u; step <= mask; ++step) {
                        const uint64_t w = d_ht[pos];
                        if (w == 0ULL) break;
                        if (static_cast<uint32_t>(w >> 32u) == pe.hash32) {
                            const uint32_t rep = static_cast<uint32_t>(w) - 1u;
                            const bool eq = (kKeyMode == 2)
                                ? StringsEqualExact(kp.d_bcol_str->str, rep, kp.d_pcol_str->str, prow)
                                : (LoadKeyCanon64(kp.bk0, rep) == pk0 && LoadKeyCanon64(kp.bk1, rep) == pk1);
                            if (eq) { matched = true; break; }
                        }
                        pos = (pos + 1u) & mask;
                    }
                }
            }
        }

        if constexpr (kOutMode == 0) {
            if (act && (is_semi ? matched : !matched)) {
                atomicOr(&u32_bm[prow >> 5u], 1u << (prow & 31u));
                ++my_cnt;
            }
        } else if constexpr (kOutMode == 3) {
            if (act && (is_semi ? matched : !matched)) {
                ++my_cnt;
            }
        } else if constexpr (kOutMode == 1) {
            const bool keep = act && (is_semi ? matched : !matched);
            uint32_t bt = 0u;
            const uint32_t mo = BlockExclScan256(keep ? 1u : 0u, s_scan, bt);
            if (tid == 0u) s_base = bt ? static_cast<uint64_t>(atomicAdd(d_out_cnt, bt)) : 0ULL;
            __syncthreads();
            if (keep && s_base + mo < max_cap) {
                d_probe_out[s_base + mo] = static_cast<int32_t>(prow);
                if (d_build_out != nullptr) d_build_out[s_base + mo] = -1;
            }
            __syncthreads();
        } else {
            if (act) {
                d_mark_vals[prow] = matched ? 1u : 0u;
                if (u32_mv != nullptr && (matched || b_has_null == 0u)) {
                    atomicOr(&u32_mv[prow >> 5u], 1u << (prow & 31u));
                }
            }
        }
    }

    if constexpr (kOutMode == 0 || kOutMode == 3) {
        const uint64_t bm = BlockReduceSum256U64(my_cnt, s_red);
        if (tid == 0u && bm > 0ULL) atomicAdd(d_out_cnt, static_cast<U64>(bm));
    }
}

// ---------------------------------------------------------------------------
// 4. Compact Host Dispatch Helpers & Tier 2 Orchestrator
// ---------------------------------------------------------------------------


template <int kKeyMode>
inline void LaunchPartBatchedBuildKM(
    bool check_ovf, uint32_t grid, hipStream_t st, const PartWaveDesc *d_wparts, uint32_t nw,
    DedupKeyPlan kp, const uint64_t *d_b_keys, const PartRowEntry *d_b_rows,
    uint64_t *d_batch_ht, uint32_t *d_part_ucnt, uint32_t *d_ovf_flag) {
    if (check_ovf) {
        PartBatchedBuildKernel<kKeyMode, true><<<grid, kBlockThreads, 0, st>>>(
            d_wparts, nw, kp, d_b_keys, d_b_rows, d_batch_ht, d_part_ucnt, d_ovf_flag);
    } else {
        PartBatchedBuildKernel<kKeyMode, false><<<grid, kBlockThreads, 0, st>>>(
            d_wparts, nw, kp, d_b_keys, d_b_rows, d_batch_ht, nullptr, nullptr);
    }
}

template <int kKeyMode>
inline void LaunchPartBatchedProbeKM(
    int out_mode, uint32_t grid, hipStream_t st, const PartWaveDesc *d_wparts, uint32_t nw,
    DedupKeyPlan kp, const uint64_t *d_p_keys, const uint32_t *d_p_rids,
    const PartRowEntry *d_p_rows, const uint64_t *d_batch_ht, int32_t jk, uint8_t b_has_null,
    uint64_t max_cap, uint64_t *d_bm, int32_t *d_po, int32_t *d_bo, uint8_t *d_mv,
    uint64_t *d_mvb, U64 *d_u64, const volatile uint32_t *d_abort) {
    if (out_mode == 0) {
        PartBatchedProbeKernel<kKeyMode, 0><<<grid, kBlockThreads, 0, st>>>(
            d_wparts, nw, kp, d_p_keys, d_p_rids, d_p_rows, d_batch_ht, jk, b_has_null, max_cap,
            d_bm, nullptr, nullptr, nullptr, nullptr, d_u64, d_abort);
    } else if (out_mode == 3) {
        PartBatchedProbeKernel<kKeyMode, 3><<<grid, kBlockThreads, 0, st>>>(
            d_wparts, nw, kp, d_p_keys, d_p_rids, d_p_rows, d_batch_ht, jk, b_has_null, max_cap,
            nullptr, nullptr, nullptr, nullptr, nullptr, d_u64, d_abort);
    } else if (out_mode == 2) {
        PartBatchedProbeKernel<kKeyMode, 2><<<grid, kBlockThreads, 0, st>>>(
            d_wparts, nw, kp, d_p_keys, d_p_rids, d_p_rows, d_batch_ht, jk, b_has_null, max_cap,
            nullptr, nullptr, nullptr, d_mv, d_mvb, d_u64, d_abort);
    } else {
        PartBatchedProbeKernel<kKeyMode, 1><<<grid, kBlockThreads, 0, st>>>(
            d_wparts, nw, kp, d_p_keys, d_p_rids, d_p_rows, d_batch_ht, jk, b_has_null, max_cap,
            nullptr, d_po, d_bo, nullptr, nullptr, d_u64, d_abort);
    }
}

inline uint32_t ChooseHistBlocks(uint64_t rows, int32_t dev) {
    if (rows == 0ULL) return 1u;
    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(dev);
    const uint32_t max_g =
        std::min<uint32_t>(256u, std::max<uint32_t>(16u, prof.multiprocessor_count * 2u));
    const uint64_t need_g = (rows + 4095ULL) / 4096ULL;
    return static_cast<uint32_t>(std::max<uint64_t>(1ULL, std::min<uint64_t>(need_g, max_g)));
}

bool ExecutePartitionedDedupHashSet(
    const TenzzaJoinPlanDesc *plan,
    int32_t executed_variant,
    DedupKeyPlan kp,
    const JoinKeyColumnDevice *h_bcol_str_or_null,
    const JoinKeyColumnDevice *h_pcol_str_or_null,
    const DedupBloomDev &bl,
    uint64_t build_rows,
    uint64_t probe_rows,
    uint64_t max_cap,
    uint64_t est_ndv,
    const uint64_t *d_probe_fmask,
    bool bitmask_out,
    TenzzaJoinResultDesc *result_inout,
    int32_t device_id,
    int32_t *status_out) {
    const int32_t jk = plan->join_kind;
    const bool count_only = (plan->enable_zero_mat_agg_sink != 0u);
    const int key_mode = (kp.pack_mode <= 1u || kp.pack_mode == 4u) ? 0 : ((kp.pack_mode == 2u) ? 1 : 2);
    const int out_mode = count_only ? 3 : (bitmask_out ? 0 : ((jk == TENZZA_JOIN_MARK) ? 2 : 1));
    const bool is_inline64 = (key_mode == 0);
    const bool is_varchar = (key_mode == 2);
    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
    const uint32_t max_bits = (prof.max_shared_mem_per_block >= 16384u) ? kMaxPartBits : 8u;
    const uint64_t l2_target = prof.L2PartitionTargetBytes();

    size_t free_b = 0u, tot_b = 0u;
    const bool have_hip = !HipFail(hipMemGetInfo(&free_b, &tot_b));
    TenzzaMemoryArbitratorStats mst{};
    const bool have_arb =
        (tenzza_mem_arbitrator_stats(device_id, &mst) == TENZZA_PRIM_OK);
    const uint64_t idle_pool =
        have_arb ? mst.query_pool_cached_bytes : tenzza_pool_idle_bytes(device_id);
    const uint64_t phys_avail = have_hip ? (static_cast<uint64_t>(free_b) + idle_pool) : 0ULL;
    uint64_t eff_free = phys_avail;
    uint64_t arb_rem = UINT64_MAX;
    if (have_arb && mst.effective_budget_bytes > 0ULL) {
        const uint64_t used_b =
            mst.store_live_bytes + mst.query_live_bytes + mst.scratch_live_bytes;
        arb_rem = (mst.effective_budget_bytes > used_b)
                      ? (mst.effective_budget_bytes - used_b)
                      : 0ULL;
        eff_free = have_hip ? std::min<uint64_t>(phys_avail, arb_rem) : arb_rem;
    }
    const bool have_vram_limit =
        have_hip || (have_arb && mst.effective_budget_bytes > 0ULL) ||
        (plan->vram_budget_bytes > 0ULL);
    uint64_t soft_vram = eff_free * 3ULL / 4ULL;
    if (plan->vram_budget_bytes > 0ULL) {
        soft_vram = (have_hip || (have_arb && mst.effective_budget_bytes > 0ULL))
                        ? std::min<uint64_t>(plan->vram_budget_bytes, soft_vram)
                        : plan->vram_budget_bytes;
    }
    if (have_vram_limit && soft_vram == 0ULL) return false;
    const bool tight_arb = (arb_rem < (4ULL << 30)) || (eff_free < (4ULL << 30));

    uint32_t pbits = std::min<uint32_t>(max_bits, 8u);
    const uint64_t part_target =
        tight_arb ? std::min<uint64_t>(l2_target, std::max<uint64_t>(2ULL << 20, eff_free / 256ULL))
                  : l2_target;
    const uint64_t part_ndv_basis =
        tight_arb ? std::max<uint64_t>(est_ndv, build_rows / 4ULL) : est_ndv;
    while (pbits < max_bits) {
        const uint64_t part_u = (part_ndv_basis + (1ULL << pbits) - 1ULL) >> pbits;
        const uint64_t part_slots = NextPow2Unbounded(std::max<uint64_t>(64ULL, part_u * 2ULL));
        if (part_slots * sizeof(uint64_t) * 2ULL <= part_target) break;
        ++pbits;
    }
    const uint32_t nparts = 1u << pbits;
    const uint32_t b_hist_blks = ChooseHistBlocks(build_rows, device_id);
    const uint32_t p_hist_blks = ChooseHistBlocks(probe_rows, device_id);
    const size_t b_hist_n = static_cast<size_t>(nparts) * b_hist_blks + 1u;
    const size_t p_hist_n = static_cast<size_t>(nparts) * p_hist_blks + 1u;
    const size_t max_hist_n = std::max(b_hist_n, p_hist_n);

    size_t scan_tb_b = 0u, scan_tb_p = 0u;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(
            nullptr, scan_tb_b, static_cast<const uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), b_hist_n, nullptr)) ||
        HipFail(tenzza::runtime::prim::ExclusiveSum(
            nullptr, scan_tb_p, static_cast<const uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), p_hist_n, nullptr))) {
        return false;
    }
    const size_t scan_tb = std::max<size_t>(256u, std::max(scan_tb_b, scan_tb_p));

    const uint64_t max_rows = std::max(build_rows, probe_rows);
    const bool cache_varchar_hash =
        is_varchar && !tight_arb && (max_rows * sizeof(uint64_t) <= (512ULL << 20)) &&
        (!have_vram_limit || max_rows * sizeof(uint64_t) * 4ULL <= soft_vram);

    const uint64_t avg_part_slots =
        NextPow2Unbounded(std::max<uint64_t>(64ULL, ((build_rows + nparts - 1ULL) / nparts) * 2ULL));
    const size_t wave_hint = static_cast<size_t>(std::min<uint64_t>(
        std::max<uint64_t>(avg_part_slots * sizeof(uint64_t) * 4ULL, l2_target),
        static_cast<uint64_t>(build_rows) * 16ULL + (16ULL << 20)));

    size_t phase1_tmp = 0u;
    if (!AddAligned(phase1_tmp, max_hist_n, sizeof(uint32_t)) ||
        !AddAligned(phase1_tmp, max_hist_n, sizeof(uint32_t)) ||
        !AddAligned(phase1_tmp, nparts + 1u, sizeof(uint32_t)) ||
        !AddAligned(phase1_tmp, nparts + 1u, sizeof(uint32_t)) ||
        !AddAligned(phase1_tmp, scan_tb, 1u) ||
        (cache_varchar_hash && !AddAligned(phase1_tmp, static_cast<size_t>(max_rows), sizeof(uint64_t)))) {
        return false;
    }

    size_t need = kScratchAlign * 8u;
    if (is_varchar && !AddAligned(need, 2u, sizeof(JoinKeyColumnDevice))) return false;
    if (is_inline64) {
        if (!AddAligned(need, static_cast<size_t>(build_rows), sizeof(uint64_t)) ||
            !AddAligned(need, static_cast<size_t>(probe_rows), sizeof(uint64_t)) ||
            !AddAligned(need, static_cast<size_t>(probe_rows), sizeof(uint32_t))) {
            return false;
        }
    } else {
        if (!AddAligned(need, static_cast<size_t>(build_rows), sizeof(PartRowEntry)) ||
            !AddAligned(need, static_cast<size_t>(probe_rows), sizeof(PartRowEntry))) {
            return false;
        }
    }
    if (!AddAligned(need, static_cast<size_t>(probe_rows), 1u) ||
        !AddAligned(need, nparts, sizeof(PartWaveDesc)) ||
        !AddAligned(need, nparts, sizeof(uint32_t)) ||
        !AddAligned(need, std::max(phase1_tmp, wave_hint), 1u)) {
        return false;
    }
    if (plan->vram_budget_bytes > 0ULL && need > plan->vram_budget_bytes) return false;
    if (have_vram_limit && need > soft_vram) return false;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneFor(need), need, device_id);
    if (!sc || !sc.Ensure(need, 256u, device_id)) return false;
    hipStream_t st = sc.stream();
    StreamSyncGuard guard(st);
    if (!fence.Wait(st)) return false;
    guard.dirty = true;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_ctrl = ba.Alloc<uint32_t>(8u); // [0..3]=bmeta, [4]=has_imm, [5]=wave_ovf
    auto *d_u64 = ba.Alloc<U64>(2u);       // [0]=out_cnt, [1]=pruned_cnt
    if (!d_ctrl || !d_u64) return false;

    if (is_varchar) {
        auto *d_str_cols = ba.Alloc<JoinKeyColumnDevice>(2u);
        if (!d_str_cols ||
            !H2DAsync(&d_str_cols[0], h_bcol_str_or_null, 1u, st) ||
            !H2DAsync(&d_str_cols[1], h_pcol_str_or_null, 1u, st)) {
            return false;
        }
        kp.d_bcol_str = &d_str_cols[0];
        kp.d_pcol_str = &d_str_cols[1];
    }

    uint64_t *d_b_keys = is_inline64 ? ba.Alloc<uint64_t>(static_cast<size_t>(build_rows)) : nullptr;
    uint64_t *d_p_keys = is_inline64 ? ba.Alloc<uint64_t>(static_cast<size_t>(probe_rows)) : nullptr;
    uint32_t *d_p_rids = is_inline64 ? ba.Alloc<uint32_t>(static_cast<size_t>(probe_rows)) : nullptr;
    PartRowEntry *d_b_rows = !is_inline64 ? ba.Alloc<PartRowEntry>(static_cast<size_t>(build_rows)) : nullptr;
    PartRowEntry *d_p_rows = !is_inline64 ? ba.Alloc<PartRowEntry>(static_cast<size_t>(probe_rows)) : nullptr;
    auto *d_p_imm = ba.Alloc<uint8_t>(static_cast<size_t>(probe_rows));
    auto *d_wparts = ba.Alloc<PartWaveDesc>(nparts);
    auto *d_part_ucnt = ba.Alloc<uint32_t>(nparts);
    if (!d_p_imm || !d_wparts || !d_part_ucnt ||
        (is_inline64 && (!d_b_keys || !d_p_keys || !d_p_rids)) ||
        (!is_inline64 && (!d_b_rows || !d_p_rows))) {
        return false;
    }

    // Reclaimable Phase-1 scratch region (reused for batched L2 HT waves in Phase 2!).
    const size_t phase1_mark = ba.off;
    auto *d_bhist = ba.Alloc<uint32_t>(max_hist_n);
    auto *d_boff = ba.Alloc<uint32_t>(max_hist_n);
    auto *d_bof = ba.Alloc<uint32_t>(nparts + 1u);
    auto *d_pof = ba.Alloc<uint32_t>(nparts + 1u);
    void *d_scan_tmp = ba.AllocBytes(scan_tb);
    auto *d_tmp_hash = cache_varchar_hash ? ba.Alloc<uint64_t>(static_cast<size_t>(max_rows)) : nullptr;
    if (!d_bhist || !d_boff || !d_bof || !d_pof || !d_scan_tmp ||
        (cache_varchar_hash && !d_tmp_hash)) {
        return false;
    }
    if (!ZeroAsync(d_ctrl, 8u, st) || !ZeroAsync(d_u64, 2u, st)) return false;

    auto run_part_phase1 = [&](auto tag) -> bool {
        constexpr int kKM = decltype(tag)::value;
        PartBuildHistKernel<kKM><<<b_hist_blks, kBlockThreads, 0, st>>>(
            kp, build_rows, pbits, (kKM == 2) ? d_tmp_hash : nullptr, d_bhist, d_ctrl);
        size_t tb = scan_tb;
        if (HipFail(hipGetLastError()) ||
            HipFail(tenzza::runtime::prim::ExclusiveSum(d_scan_tmp, tb, d_bhist, d_boff, b_hist_n, st))) {
            return false;
        }
        ExtractPartOffsKernel<<<GridFor(nparts + 1u), kBlockThreads, 0, st>>>(
            d_boff, nparts, b_hist_blks, d_bof);
        PartBuildScatterKernel<kKM><<<b_hist_blks, kBlockThreads, 0, st>>>(
            kp, build_rows, pbits, (kKM == 2) ? d_tmp_hash : nullptr, d_boff, d_b_keys, d_b_rows);

        PartProbeHistKernel<kKM><<<p_hist_blks, kBlockThreads, 0, st>>>(
            kp, probe_rows, pbits, jk, d_ctrl, bl, d_probe_fmask, d_p_imm,
            (kKM == 2) ? d_tmp_hash : nullptr, d_bhist, d_ctrl + 4u, d_u64 + 1u);
        tb = scan_tb;
        if (HipFail(hipGetLastError()) ||
            HipFail(tenzza::runtime::prim::ExclusiveSum(d_scan_tmp, tb, d_bhist, d_boff, p_hist_n, st))) {
            return false;
        }
        ExtractPartOffsKernel<<<GridFor(nparts + 1u), kBlockThreads, 0, st>>>(
            d_boff, nparts, p_hist_blks, d_pof);
        PartProbeScatterKernel<kKM><<<p_hist_blks, kBlockThreads, 0, st>>>(
            kp, probe_rows, pbits, d_p_imm, (kKM == 2) ? d_tmp_hash : nullptr, d_boff,
            d_p_keys, d_p_rids, d_p_rows);
        return true;
    };
    const bool p1_ok = (key_mode == 0)
                           ? run_part_phase1(std::integral_constant<int, 0>{})
                           : ((key_mode == 1) ? run_part_phase1(std::integral_constant<int, 1>{})
                                              : run_part_phase1(std::integral_constant<int, 2>{}));
    if (!p1_ok) return false;

    std::vector<uint32_t> hbo(nparts + 1u), hpo(nparts + 1u);
    auto *h_ctrl = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(hbo.data(), d_bof, (nparts + 1u) * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, st)) ||
        HipFail(hipMemcpyAsync(hpo.data(), d_pof, (nparts + 1u) * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, st)) ||
        HipFail(hipMemcpyAsync(h_ctrl, d_ctrl, 5u * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, st)) ||
        HipFail(hipStreamSynchronize(st))) {
        guard.dirty = false;
        return false;
    }

    const uint8_t has_zero = (h_ctrl[2] != 0u) ? 1u : 0u;
    const uint8_t b_has_null = (h_ctrl[3] != 0u) ? 1u : 0u;
    const uint8_t eff_b_has_null = (kp.ndf_mode != 0u) ? 0u : b_has_null;
    const uint32_t h_has_imm = h_ctrl[4];

    // Reclaim Phase-1 scratch for Phase-2 batched L2 dedup waves.
    ba.off = phase1_mark;
    const size_t avail_ba = (ba.cap > ba.off) ? (ba.cap - ba.off) : 0u;

    const double dedup_ratio =
        std::clamp(static_cast<double>(est_ndv) / static_cast<double>(std::max<uint64_t>(1ULL, build_rows)),
                   0.05, 1.0);
    const bool use_aggressive_dedup_sizing = (dedup_ratio < 0.70);

    auto part_slots_for = [&](uint32_t bc, bool exact) -> uint64_t {
        if (bc == 0u) return 0ULL;
        if (exact || !use_aggressive_dedup_sizing) {
            return NextPow2Unbounded(std::max<uint64_t>(64ULL, static_cast<uint64_t>(bc) * 2ULL));
        }
        const uint64_t est_u = std::min<uint64_t>(
            static_cast<uint64_t>(bc),
            std::max<uint64_t>(32ULL, static_cast<uint64_t>(bc * std::min(1.0, dedup_ratio * 1.35)) + 16ULL));
        return NextPow2Unbounded(std::max<uint64_t>(64ULL, est_u * 2ULL));
    };

    std::vector<uint32_t> act_parts;
    act_parts.reserve(nparts);
    uint64_t max_part_exact_slots = 0ULL;
    for (uint32_t k = 0u; k < nparts; ++k) {
        const uint32_t bc = hbo[k + 1u] - hbo[k];
        const uint32_t pc = hpo[k + 1u] - hpo[k];
        if (pc == 0u || (bc == 0u && jk == TENZZA_JOIN_SEMI)) continue;
        act_parts.push_back(k);
        if (bc > 0u) {
            const uint64_t exact_ck = part_slots_for(bc, true);
            if (exact_ck > max_part_exact_slots) max_part_exact_slots = exact_ck;
        }
    }

    // Guarantee BEFORE touching any caller output buffer that even the largest single partition's
    // exact <=50%-load HT fits in `avail_ba` so overflow recovery can NEVER fail mid-flight!
    const uint64_t min_wave_slots = std::max<uint64_t>(64ULL, max_part_exact_slots);
    size_t min_wave_bytes = 0u;
    if (!act_parts.empty() &&
        (max_part_exact_slots >= (1ULL << 32) ||
         MulOvf(static_cast<size_t>(min_wave_slots), sizeof(uint64_t), &min_wave_bytes) ||
         AlignUp(min_wave_bytes) > avail_ba)) {
        guard.dirty = false;
        return false;
    }

    uint64_t *d_batch_ht = nullptr;
    uint64_t alloc_slots = 0ULL;
    std::vector<std::vector<uint32_t>> waves;
    if (!act_parts.empty()) {
        const uint64_t l2_wave_cap = std::min<uint64_t>(
            std::max<uint64_t>(min_wave_bytes, l2_target), static_cast<uint64_t>(avail_ba));
        const uint64_t wave_cap_slots =
            std::max<uint64_t>(min_wave_slots, l2_wave_cap / sizeof(uint64_t));

        std::vector<uint32_t> cur;
        uint64_t cur_slots = 0ULL;
        for (uint32_t k : act_parts) {
            const uint64_t ck = part_slots_for(hbo[k + 1u] - hbo[k], false);
            if (!cur.empty() && cur_slots + ck > wave_cap_slots) {
                alloc_slots = std::max(alloc_slots, cur_slots);
                waves.push_back(std::move(cur));
                cur.clear();
                cur_slots = 0ULL;
            }
            cur.push_back(k);
            cur_slots += ck;
        }
        if (!cur.empty()) {
            alloc_slots = std::max(alloc_slots, cur_slots);
            waves.push_back(std::move(cur));
        }
        alloc_slots = std::min<uint64_t>(
            std::max(alloc_slots, min_wave_slots), static_cast<uint64_t>(avail_ba / sizeof(uint64_t)));
        if (alloc_slots < min_wave_slots) {
            guard.dirty = false;
            return false;
        }
        d_batch_ht = ba.Alloc<uint64_t>(static_cast<size_t>(alloc_slots));
        if (!d_batch_ht) {
            guard.dirty = false;
            return false;
        }
    }

    // All allocations validated; safe to write caller output buffers now!
    // (d_probe_fmask is no longer read after Phase 2.2 sync.)
    uint64_t *d_bm_out = bitmask_out ? result_inout->d_mark_valid_bits_out : nullptr;
    int32_t *d_p_out =
        (!count_only && !bitmask_out && jk != TENZZA_JOIN_MARK) ? result_inout->d_probe_row_ids_out : nullptr;
    int32_t *d_b_out =
        (!count_only && !bitmask_out && jk == TENZZA_JOIN_ANTI) ? result_inout->d_build_row_ids_out : nullptr;
    uint8_t *d_m_vals = (jk == TENZZA_JOIN_MARK) ? result_inout->d_mark_values_out : nullptr;
    uint64_t *d_m_valid = (jk == TENZZA_JOIN_MARK) ? result_inout->d_mark_valid_bits_out : nullptr;

    const uint32_t max_persist_grid = std::max<uint32_t>(1u, prof.multiprocessor_count * 8u);
    const uint32_t imm_grid = std::min<uint32_t>(GridFor(probe_rows), max_persist_grid);
    if (h_has_imm != 0u) {
        if (out_mode == 0) {
            EmitImmediateProbeKernel<0><<<imm_grid, kBlockThreads, 0, st>>>(
                d_p_imm, probe_rows, jk, eff_b_has_null, max_cap, d_bm_out, nullptr, nullptr,
                nullptr, nullptr, d_u64);
        } else if (out_mode == 3) {
            EmitImmediateProbeKernel<3><<<imm_grid, kBlockThreads, 0, st>>>(
                d_p_imm, probe_rows, jk, eff_b_has_null, max_cap, nullptr, nullptr, nullptr,
                nullptr, nullptr, d_u64);
        } else if (out_mode == 2) {
            EmitImmediateProbeKernel<2><<<imm_grid, kBlockThreads, 0, st>>>(
                d_p_imm, probe_rows, jk, eff_b_has_null, max_cap, nullptr, nullptr, nullptr,
                d_m_vals, d_m_valid, d_u64);
        } else {
            EmitImmediateProbeKernel<1><<<imm_grid, kBlockThreads, 0, st>>>(
                d_p_imm, probe_rows, jk, eff_b_has_null, max_cap, nullptr, d_p_out, d_b_out,
                nullptr, nullptr, d_u64);
        }
    } else if ((bitmask_out && d_bm_out != nullptr &&
                !ZeroAsync(d_bm_out, static_cast<size_t>(BitWords(probe_rows)), st)) ||
               (jk == TENZZA_JOIN_MARK && d_m_valid != nullptr &&
                !ZeroAsync(d_m_valid, static_cast<size_t>(BitWords(probe_rows)), st))) {
        *status_out = TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        return true;
    }

    const volatile uint32_t *d_abort = tenzza::runtime::GetActiveThreadCancelFlag();
    const uint32_t target_blks =
        std::min<uint32_t>(32768u, std::max<uint32_t>(prof.multiprocessor_count * 8u, 1024u));

    auto run_single_wave = [&](const std::vector<uint32_t> &wave_parts, bool exact_sizing,
                               bool &ovf_out) -> bool {
        ovf_out = false;
        std::vector<PartWaveDesc> h_w;
        h_w.reserve(wave_parts.size());
        uint64_t tot_b = 0ULL, tot_p = 0ULL, slot_off = 0ULL;
        for (uint32_t k : wave_parts) {
            tot_b += static_cast<uint64_t>(hbo[k + 1u] - hbo[k]);
            tot_p += static_cast<uint64_t>(hpo[k + 1u] - hpo[k]);
        }
        const uint64_t b_per_blk =
            std::max<uint64_t>(1024ULL, (tot_b + target_blks - 1ULL) / target_blks);
        const uint64_t p_per_blk =
            std::max<uint64_t>(1024ULL, (tot_p + target_blks - 1ULL) / target_blks);
        uint32_t b_blk_cur = 0u, p_blk_cur = 0u;
        for (uint32_t k : wave_parts) {
            const uint32_t bs = hbo[k], bc = hbo[k + 1u] - bs;
            const uint32_t ps = hpo[k], pc = hpo[k + 1u] - ps;
            const uint64_t ck = part_slots_for(bc, exact_sizing);
            const uint32_t b_blks =
                bc ? static_cast<uint32_t>(std::max<uint64_t>(1ULL, (bc + b_per_blk - 1ULL) / b_per_blk))
                   : 0u;
            const uint32_t p_blks =
                pc ? static_cast<uint32_t>(std::max<uint64_t>(1ULL, (pc + p_per_blk - 1ULL) / p_per_blk))
                   : 0u;
            PartWaveDesc wd{};
            wd.b_start = bs; wd.b_count = bc;
            wd.p_start = ps; wd.p_count = pc;
            wd.ht_slot_off = slot_off;
            wd.ht_mask = ck ? static_cast<uint32_t>(ck - 1ULL) : 0u;
            wd.max_unique = ck ? static_cast<uint32_t>((ck * 7ULL) / 10ULL) : 0u;
            wd.build_blk_start = b_blk_cur; wd.build_blk_end = b_blk_cur + b_blks;
            wd.probe_blk_start = p_blk_cur; wd.probe_blk_end = p_blk_cur + p_blks;
            h_w.push_back(wd);
            slot_off += ck;
            b_blk_cur += b_blks;
            p_blk_cur += p_blks;
        }
        if (!H2DAsync(d_wparts, h_w.data(), h_w.size(), st)) return false;
        if (slot_off > 0ULL && !ZeroAsync(d_batch_ht, static_cast<size_t>(slot_off), st)) return false;
        const bool check_ovf = (!exact_sizing && use_aggressive_dedup_sizing && b_blk_cur > 0u);
        if (check_ovf && (!ZeroAsync(d_ctrl + 5u, 1u, st) || !ZeroAsync(d_part_ucnt, h_w.size(), st))) {
            return false;
        }

        const uint32_t nw = static_cast<uint32_t>(h_w.size());
        if (b_blk_cur > 0u) {
            if (key_mode == 0) {
                LaunchPartBatchedBuildKM<0>(check_ovf, b_blk_cur, st, d_wparts, nw, kp,
                                            d_b_keys, d_b_rows, d_batch_ht, d_part_ucnt, d_ctrl + 5u);
            } else if (key_mode == 1) {
                LaunchPartBatchedBuildKM<1>(check_ovf, b_blk_cur, st, d_wparts, nw, kp,
                                            d_b_keys, d_b_rows, d_batch_ht, d_part_ucnt, d_ctrl + 5u);
            } else {
                LaunchPartBatchedBuildKM<2>(check_ovf, b_blk_cur, st, d_wparts, nw, kp,
                                            d_b_keys, d_b_rows, d_batch_ht, d_part_ucnt, d_ctrl + 5u);
            }
        }
        if (check_ovf) {
            uint32_t h_ovf = 0u;
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(&h_ovf, d_ctrl + 5u, sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, st)) ||
                HipFail(hipStreamSynchronize(st))) {
                return false;
            }
            if (h_ovf != 0u) {
                ovf_out = true;
                return true;
            }
        }
        if (p_blk_cur > 0u) {
            if (key_mode == 0) {
                LaunchPartBatchedProbeKM<0>(out_mode, p_blk_cur, st, d_wparts, nw, kp,
                                            d_p_keys, d_p_rids, d_p_rows, d_batch_ht, jk, eff_b_has_null,
                                            max_cap, d_bm_out, d_p_out, d_b_out, d_m_vals, d_m_valid,
                                            d_u64, d_abort);
            } else if (key_mode == 1) {
                LaunchPartBatchedProbeKM<1>(out_mode, p_blk_cur, st, d_wparts, nw, kp,
                                            d_p_keys, d_p_rids, d_p_rows, d_batch_ht, jk, eff_b_has_null,
                                            max_cap, d_bm_out, d_p_out, d_b_out, d_m_vals, d_m_valid,
                                            d_u64, d_abort);
            } else {
                LaunchPartBatchedProbeKM<2>(out_mode, p_blk_cur, st, d_wparts, nw, kp,
                                            d_p_keys, d_p_rids, d_p_rows, d_batch_ht, jk, eff_b_has_null,
                                            max_cap, d_bm_out, d_p_out, d_b_out, d_m_vals, d_m_valid,
                                            d_u64, d_abort);
            }
        }
        return !HipFail(hipGetLastError());
    };

    for (const auto &wave : waves) {
        if (tenzza::runtime::IsActiveThreadCancelled()) {
            *status_out = TENZZA_ERR_CANCELLED;
            return true;
        }
        bool ovf = false;
        if (!run_single_wave(wave, false, ovf)) {
            *status_out = TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            return true;
        }
        if (ovf) {
            std::vector<uint32_t> sub;
            uint64_t sub_slots = 0ULL;
            for (uint32_t k : wave) {
                const uint64_t ek = part_slots_for(hbo[k + 1u] - hbo[k], true);
                if (!sub.empty() && sub_slots + ek > alloc_slots) {
                    bool dummy = false;
                    if (!run_single_wave(sub, true, dummy)) {
                        *status_out = TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                        return true;
                    }
                    sub.clear();
                    sub_slots = 0ULL;
                }
                sub.push_back(k);
                sub_slots += ek;
            }
            if (!sub.empty()) {
                bool dummy = false;
                if (!run_single_wave(sub, true, dummy)) {
                    *status_out = TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                    return true;
                }
            }
        }
    }

    auto *h_u64 = reinterpret_cast<U64 *>(sc.h_meta());
    h_u64[0] = 0ULL;
    h_u64[1] = 0ULL;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_u64, d_u64, sizeof(U64) * 2u, hipMemcpyDeviceToHost, st)) ||
        HipFail(hipStreamSynchronize(st))) {
        *status_out = TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        return true;
    }
    if (count_only) {
        if (!WriteCountOnlyAggResult(plan, result_inout, static_cast<uint64_t>(h_u64[0]), st)) {
            *status_out = TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            return true;
        }
    }
    guard.dirty = false;
    if (tenzza::runtime::IsActiveThreadCancelled()) {
        *status_out = TENZZA_ERR_CANCELLED;
        return true;
    }

    result_inout->executed_variant = executed_variant;
    result_inout->max_chain_len_observed = (hbo[nparts] > 0u || has_zero != 0u) ? 1u : 0u;
    result_inout->bloom_pruned_rows = static_cast<uint64_t>(h_u64[1]);
    result_inout->out_match_count =
        (jk == TENZZA_JOIN_MARK) ? probe_rows : static_cast<uint64_t>(h_u64[0]);

    if (!count_only && !bitmask_out && jk != TENZZA_JOIN_MARK &&
        result_inout->out_match_count > max_cap) {
        *status_out = TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
        return true;
    }
    *status_out = TENZZA_JOIN_OK;
    return true;
}

