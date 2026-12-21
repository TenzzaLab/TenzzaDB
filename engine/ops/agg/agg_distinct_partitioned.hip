// SPDX-License-Identifier: Apache-2.0
// Universal Single-Scatter P-Way L2-Partitioned Hash-Distinct GPU Engine.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe, zero spin-locks).

#include "ops/agg/agg_distinct_hash_helpers.hpp"

namespace tenzza::agg {
namespace {

// ---------------------------------------------------------------------------
// Universal Single-Scatter P-Way L2-Partitioned Hash-Distinct Kernels
// ---------------------------------------------------------------------------

// Mode 0: Packed 64-bit (G==1 fixed64/dict/vlen OR G>1 (gid<<32 | val32/dict/vlen))
// Mode 1: G > 1 64-bit fixed (I64/U64/F64)
// Mode 2: I128 (G == 1 or G > 1)
// Mode 3: General VARCHAR (flat/FSST/VNative, G == 1 or G > 1) via 128-bit fingerprint + verify
__device__ inline bool FastDistMode3Equal(const GaggDeviceCol &col, uint8_t has_ld_canon,
                                          uint64_t sv1, uint64_t k1, uint32_t srow, uint32_t r) {
    if (has_ld_canon != 0u) {
        if (static_cast<uint32_t>(sv1) != static_cast<uint32_t>(k1)) return false;
        const uint32_t cs = static_cast<uint32_t>(sv1 >> 32u);
        const uint32_t cr = static_cast<uint32_t>(k1 >> 32u);
        if (cs != 0u && cr != 0u) return cs == cr;
        return srow == r || FastDistVarcharRowsEqual(col, srow, r);
    }
    return sv1 == k1 && (srow == r || FastDistVarcharRowsEqual(col, srow, r));
}

template <int kMode, bool kSingleGroup, bool kNeedLen = true>
__device__ inline bool ExtractFastDistinctItem(const GaggAggDesc &ad, uint32_t r, uint32_t gid,
                                               const uint32_t *d_ld_prefix,
                                               const uint64_t *d_ld_canon_len, uint64_t &k0_out,
                                               uint64_t &k1_out, uint64_t &h64_out,
                                               uint32_t &seg_hint) {
    const GaggDeviceCol &col = ad.val_col;
    k1_out = 0ULL;
    if constexpr (kMode == 0) {
        if (d_ld_canon_len != nullptr && d_ld_prefix != nullptr && col.is_flex_varchar == 1u &&
            col.d_flex != nullptr) {
            const auto &fref = *col.d_flex;
            const auto &vn = fref.flex.vn;
            const uint32_t er = (fref.flex.d_row_ids != nullptr) ? fref.flex.d_row_ids[r] : r;
            uint32_t r_in_seg = 0u, seg_idx = seg_hint;
            if (seg_idx < vn.num_segs &&
                static_cast<uint64_t>(er) >= vn.d_segs[seg_idx].row_start &&
                static_cast<uint64_t>(er) <
                    vn.d_segs[seg_idx].row_start + static_cast<uint64_t>(vn.d_segs[seg_idx].row_count)) {
                r_in_seg = static_cast<uint32_t>(static_cast<uint64_t>(er) - vn.d_segs[seg_idx].row_start);
            } else {
                seg_idx = tenzza::storage::internal::FindVNativeSegDev(vn, er, r_in_seg);
                seg_hint = seg_idx;
            }
            if (seg_idx == 0xFFFFFFFFu) return false;
            uint32_t code = 0u; bool is_null = true;
            if (!TryReadVNativeLocalDictFromSeg(vn, seg_idx, r_in_seg, code, is_null) || is_null) return false;
            const uint32_t cid = static_cast<uint32_t>(d_ld_canon_len[d_ld_prefix[seg_idx] + code] >> 32u);
            if (cid == 0u) return false;
            k0_out = kSingleGroup ? static_cast<uint64_t>(cid)
                                  : ((static_cast<uint64_t>(gid) << 32u) | static_cast<uint64_t>(cid));
            h64_out = SplitMix64(k0_out);
            return true;
        }
        if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) {
            const int64_t vlen = LoadVarcharTransformedLenDevWithHint(col, r, seg_hint);
            if (vlen < 0LL) return false;
            const uint64_t u = static_cast<uint64_t>(vlen);
            k0_out = kSingleGroup ? u : ((static_cast<uint64_t>(gid) << 32u) | (u & 0xFFFFFFFFULL));
        } else if (col.is_flex_varchar == 2u) {
            const uint32_t code = NormGaggDictCode(*col.d_flex, r);
            if (code == 0xFFFFFFFFu) return false;
            k0_out = kSingleGroup ? static_cast<uint64_t>(code)
                                  : ((static_cast<uint64_t>(gid) << 32u) | static_cast<uint64_t>(code));
        } else {
            if (!ColRowValidFixed(col, r)) return false;
            const uint64_t ord = EncodeTotalOrderKey64Fixed(col, r);
            k0_out = kSingleGroup ? ord
                                  : ((static_cast<uint64_t>(gid) << 32u) | (ord & 0xFFFFFFFFULL));
        }
        h64_out = SplitMix64(k0_out);
        if (h64_out == 0ULL) h64_out = 1ULL;
        return true;
    } else if constexpr (kMode == 1) {
        if (!ColRowValidFixed(col, r)) return false;
        k0_out = EncodeTotalOrderKey64Fixed(col, r);
        h64_out = CombineHash64(SplitMix64(static_cast<uint64_t>(gid)), SplitMix64(k0_out));
        if (h64_out == 0ULL) h64_out = 1ULL;
        return true;
    } else if constexpr (kMode == 2) {
        if (!ColRowValidFixed(col, r)) return false;
        const auto sv = LoadNumericAsI128Fixed(col, r);
        k0_out = sv.lo;
        k1_out = static_cast<uint64_t>(sv.hi);
        uint64_t h = CombineHash64(SplitMix64(k0_out), SplitMix64(k1_out));
        if constexpr (!kSingleGroup) h = CombineHash64(SplitMix64(static_cast<uint64_t>(gid)), h);
        if (h == 0ULL) h = 1ULL;
        h64_out = h;
        return true;
    } else {
        uint64_t ha = 0ULL;
        uint64_t hb = 0ULL;
        if (!HashVarcharRowFastMode3Dev<kNeedLen>(col, r, d_ld_prefix, d_ld_canon_len, ha, hb, seg_hint)) return false;
        k0_out = ha;
        k1_out = hb;
        uint64_t h = ha;
        if constexpr (!kSingleGroup) h = CombineHash64(SplitMix64(static_cast<uint64_t>(gid)), ha);
        if (h == 0ULL) h = 1ULL;
        h64_out = h;
        return true;
    }
}

template <int kMode, bool kSingleGroup>
__global__ void FastDistHistogramKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                        const uint32_t *d_row_ids_or_null,
                                        const uint32_t *d_row_gids_or_null,
                                        const uint32_t *d_ld_prefix, const uint64_t *d_ld_canon_len,
                                        uint64_t num_rows,
                                        uint32_t num_groups, uint32_t num_parts,
                                        uint32_t super_mask, uint32_t super_id,
                                        uint32_t *d_block_hist) {
    __shared__ uint32_t s_hist[kFastDistMaxParts];
    const uint32_t tid = threadIdx.x;
    for (uint32_t p = tid; p < num_parts; p += kBlockThreads) s_hist[p] = 0u;
    __syncthreads();

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const uint32_t p_mask = num_parts - 1u;
    const uint64_t *lfilt = ad.has_filter ? ad.filter_bits : nullptr;
    uint32_t seg_hint = 0xFFFFFFFFu;

    for (uint64_t i = row_begin + tid; i < row_end; i += kBlockThreads) {
        const uint32_t gid =
            kSingleGroup ? 0u : (d_row_gids_or_null ? StreamLoadU32(&d_row_gids_or_null[i]) : 0u);
        if constexpr (!kSingleGroup) {
            if (gid >= num_groups) continue;
        } else if (d_row_gids_or_null != nullptr) {
            if (StreamLoadU32(&d_row_gids_or_null[i]) == kInvalidGroupId) continue;
        }
        const uint32_t r =
            d_row_ids_or_null ? StreamLoadU32(&d_row_ids_or_null[i]) : static_cast<uint32_t>(i);
        if (!RowPassesFilter(global_filter, lfilt, r)) continue;
        uint64_t k0 = 0ULL;
        uint64_t k1 = 0ULL;
        uint64_t h64 = 0ULL;
        if (!ExtractFastDistinctItem<kMode, kSingleGroup, false>(ad, r, gid, d_ld_prefix, d_ld_canon_len, k0, k1, h64, seg_hint)) {
            continue;
        }
        if (super_mask != 0u && (static_cast<uint32_t>(h64 >> 48u) & super_mask) != super_id) {
            continue;
        }
        const uint32_t p = static_cast<uint32_t>((h64 >> 55u) & p_mask);
        atomicAdd(&s_hist[p], 1u);
    }
    __syncthreads();
    for (uint32_t p = tid; p < num_parts; p += kBlockThreads) {
        d_block_hist[static_cast<uint64_t>(p) * static_cast<uint64_t>(gridDim.x) + blockIdx.x] =
            s_hist[p];
    }
}

__global__ void FastDistExtractPartOffsetsKernel(const uint32_t *d_block_off, uint32_t num_parts,
                                                 uint32_t num_blocks, uint32_t *d_part_off) {
    const uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p <= num_parts) {
        d_part_off[p] = d_block_off[static_cast<uint64_t>(p) * static_cast<uint64_t>(num_blocks)];
    }
}

template <int kMode, bool kSingleGroup>
__global__ void FastDistScatterKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                      const uint32_t *d_row_ids_or_null,
                                      const uint32_t *d_row_gids_or_null,
                                      const uint32_t *d_ld_prefix, const uint64_t *d_ld_canon_len,
                                      uint64_t num_rows,
                                      uint32_t num_groups, uint32_t num_parts, uint32_t super_mask,
                                      uint32_t super_id, const uint32_t *d_block_off,
                                      uint64_t *d_out_k0, uint64_t *d_out_k1, uint32_t *d_out_gid,
                                      uint32_t *d_out_row) {
    constexpr bool kHasK1 = (kMode == 2 || kMode == 3);
    constexpr bool kHasGid = (!kSingleGroup && kMode != 0);
    constexpr bool kHasRow = (kMode == 3);
    constexpr uint32_t kItemsPerThread = kHasK1 ? 2u : 4u;
    constexpr uint32_t kTileRows = kBlockThreads * kItemsPerThread;
    (void)d_out_k1;
    (void)d_out_gid;
    (void)d_out_row;

    __shared__ uint32_t s_cur[kFastDistMaxParts];
    __shared__ uint32_t s_tile_cnt[kFastDistMaxParts];
    __shared__ uint32_t s_tile_off[kFastDistMaxParts + 1u];
    __shared__ uint32_t s_gbase[kFastDistMaxParts];
    __shared__ uint64_t s_buf_k0[kTileRows];
    __shared__ uint64_t s_buf_k1[kHasK1 ? kTileRows : 1u];
    __shared__ uint32_t s_buf_gid[kHasGid ? kTileRows : 1u];
    __shared__ uint32_t s_buf_row[kHasRow ? kTileRows : 1u];
    __shared__ uint16_t s_buf_part[kTileRows];
    __shared__ uint32_t s_chunk_sum[16u];

    const uint32_t tid = threadIdx.x;
    const uint32_t p_mask = num_parts - 1u;
    for (uint32_t p = tid; p < num_parts; p += kBlockThreads) {
        s_cur[p] =
            d_block_off[static_cast<uint64_t>(p) * static_cast<uint64_t>(gridDim.x) + blockIdx.x];
    }
    __syncthreads();

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const uint64_t *lfilt = ad.has_filter ? ad.filter_bits : nullptr;
    uint32_t seg_hint = 0xFFFFFFFFu;

    for (uint64_t base = row_begin; base < row_end; base += kTileRows) {
        for (uint32_t p = tid; p < num_parts; p += kBlockThreads) s_tile_cnt[p] = 0u;
        __syncthreads();

        uint64_t rk0[kItemsPerThread];
        uint64_t rk1[kItemsPerThread];
        uint32_t rgid[kItemsPerThread];
        uint32_t rrow[kItemsPerThread];
        uint32_t rloc[kItemsPerThread];
        uint16_t rpart[kItemsPerThread];
        uint8_t rvalid[kItemsPerThread];

#pragma unroll
        for (uint32_t t = 0u; t < kItemsPerThread; ++t) {
            rvalid[t] = 0u;
            const uint64_t idx = base + static_cast<uint64_t>(t) * kBlockThreads + tid;
            if (idx < row_end) {
                const uint32_t gid =
                    kSingleGroup ? 0u
                                 : (d_row_gids_or_null ? StreamLoadU32(&d_row_gids_or_null[idx]) : 0u);
                bool ok = true;
                if constexpr (!kSingleGroup) {
                    if (gid >= num_groups) ok = false;
                } else if (d_row_gids_or_null != nullptr) {
                    if (StreamLoadU32(&d_row_gids_or_null[idx]) == kInvalidGroupId) ok = false;
                }
                if (ok) {
                    const uint32_t r = d_row_ids_or_null ? StreamLoadU32(&d_row_ids_or_null[idx])
                                                         : static_cast<uint32_t>(idx);
                    if (RowPassesFilter(global_filter, lfilt, r)) {
                        uint64_t k0 = 0ULL;
                        uint64_t k1 = 0ULL;
                        uint64_t h64 = 0ULL;
                        if (ExtractFastDistinctItem<kMode, kSingleGroup, true>(
                                ad, r, gid, d_ld_prefix, d_ld_canon_len, k0, k1, h64, seg_hint)) {
                            if (super_mask == 0u ||
                                (static_cast<uint32_t>(h64 >> 48u) & super_mask) == super_id) {
                                const uint32_t p = static_cast<uint32_t>((h64 >> 55u) & p_mask);
                                rk0[t] = k0;
                                rk1[t] = k1;
                                rgid[t] = gid;
                                rrow[t] = r;
                                rpart[t] = static_cast<uint16_t>(p);
                                rloc[t] = atomicAdd(&s_tile_cnt[p], 1u);
                                rvalid[t] = 1u;
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();

        // Portable 16-chunk parallel scan over num_parts (16..512), wave32/wave64 safe.
        const uint32_t chunk_len = (num_parts + 15u) >> 4u;
        if (tid < 16u) {
            const uint32_t pb = tid * chunk_len;
            const uint32_t pe = (pb + chunk_len < num_parts) ? (pb + chunk_len) : num_parts;
            uint32_t sum = 0u;
            for (uint32_t p = pb; p < pe; ++p) {
                const uint32_t c = s_tile_cnt[p];
                s_tile_off[p] = sum;
                s_gbase[p] = s_cur[p];
                s_cur[p] += c;
                sum += c;
            }
            s_chunk_sum[tid] = sum;
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t off = 0u;
            for (uint32_t c = 0u; c < 16u; ++c) {
                const uint32_t v = s_chunk_sum[c];
                s_chunk_sum[c] = off;
                off += v;
            }
            s_tile_off[num_parts] = off;
        }
        __syncthreads();
        for (uint32_t p = tid; p < num_parts; p += kBlockThreads) {
            s_tile_off[p] += s_chunk_sum[p / chunk_len];
        }
        __syncthreads();

        const uint32_t tile_valid = s_tile_off[num_parts];
        if (tile_valid == 0u) continue;

#pragma unroll
        for (uint32_t t = 0u; t < kItemsPerThread; ++t) {
            if (rvalid[t] != 0u) {
                const uint32_t p = rpart[t];
                const uint32_t pos = s_tile_off[p] + rloc[t];
                s_buf_k0[pos] = rk0[t];
                if constexpr (kHasK1) s_buf_k1[pos] = rk1[t];
                if constexpr (kHasGid) s_buf_gid[pos] = rgid[t];
                if constexpr (kHasRow) s_buf_row[pos] = rrow[t];
                s_buf_part[pos] = static_cast<uint16_t>(p);
            }
        }
        __syncthreads();

        for (uint32_t j = tid; j < tile_valid; j += kBlockThreads) {
            const uint32_t p = s_buf_part[j];
            const uint32_t dst = s_gbase[p] + (j - s_tile_off[p]);
            d_out_k0[dst] = s_buf_k0[j];
            if constexpr (kHasK1) d_out_k1[dst] = s_buf_k1[j];
            if constexpr (kHasGid) d_out_gid[dst] = s_buf_gid[j];
            if constexpr (kHasRow) d_out_row[dst] = s_buf_row[j];
        }
        __syncthreads();
    }
}

template <int kMode, bool kSingleGroup>
__launch_bounds__(256, 4)
__global__ void FastDistBatchDedupKernel(
    GaggDeviceCol col, const uint64_t *d_part_k0, const uint64_t *d_part_k1,
    const uint32_t *d_part_gid, const uint32_t *d_part_row, const uint32_t *d_part_off,
    uint32_t part_start, uint32_t num_groups, uint8_t has_ld_canon, uint64_t *d_batch_main, uint64_t *d_batch_v0,
    uint64_t *d_batch_v1, uint32_t *d_batch_srow, uint32_t *d_batch_sent, uint64_t part_ht_cap,
    uint64_t max_probe, uint64_t *d_counts_out, uint32_t *d_overflow) {
    (void)col;
    (void)d_part_k1;
    (void)d_part_gid;
    (void)d_part_row;
    (void)d_batch_v0;
    (void)d_batch_v1;
    (void)d_batch_srow;
    (void)d_batch_sent;

    const uint32_t b = blockIdx.y;
    const uint32_t p = part_start + b;
    const uint32_t p_begin = d_part_off[p];
    const uint32_t p_end = d_part_off[p + 1u];
    const uint64_t np = static_cast<uint64_t>(p_end - p_begin);
    if (np == 0ULL) return;

    __shared__ uint64_t s_cnt[kBlockThreads];
    __shared__ uint32_t s_gid[kSingleGroup ? 1u : kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const bool direct_smem = !kSingleGroup && (num_groups <= kBlockThreads);
    s_cnt[tid] = 0ULL;
    if constexpr (!kSingleGroup) s_gid[tid] = kInvalidGroupId;
    __syncthreads();

    const uint64_t base_off = static_cast<uint64_t>(b) * part_ht_cap;
    uint64_t *d_main = d_batch_main + base_off;
    uint64_t *d_v0 = (kMode != 0) ? (d_batch_v0 + base_off) : nullptr;
    uint64_t *d_v1 = (kMode == 2 || kMode == 3) ? (d_batch_v1 + base_off) : nullptr;
    uint32_t *d_srow = (kMode == 3 && !kSingleGroup) ? (d_batch_srow + base_off) : nullptr;

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(np, row_begin, row_end);

    const uint64_t cap_mask = part_ht_cap - 1ULL;
    uint64_t local_single_new = 0ULL;
    uint32_t prev_out_gid = kInvalidGroupId;
    uint64_t prev_out_cnt = 0ULL;

    auto flush_gid_cnt = [&](uint32_t g, uint64_t c) {
        if (c == 0ULL) return;
        if (direct_smem) {
            AtomicAddU64(&s_cnt[g], c);
        } else {
            const uint32_t cs = (g ^ (g >> 8u)) & (kBlockThreads - 1u);
            uint32_t cg = *reinterpret_cast<const volatile uint32_t *>(&s_gid[cs]);
            if (cg == kInvalidGroupId) {
                const uint32_t pg = atomicCAS(&s_gid[cs], kInvalidGroupId, g);
                cg = (pg == kInvalidGroupId) ? g : pg;
            }
            if (cg == g) AtomicAddU64(&s_cnt[cs], c);
            else AtomicAddU64(&d_counts_out[g], c);
        }
    };
    auto emit_unique = [&](uint32_t g) {
        if constexpr (kSingleGroup) {
            ++local_single_new;
        } else if (g == prev_out_gid) {
            ++prev_out_cnt;
        } else {
            flush_gid_cnt(prev_out_gid, prev_out_cnt);
            prev_out_gid = g;
            prev_out_cnt = 1ULL;
        }
    };

    bool has_prev = false;
    uint64_t prev_k0 = 0ULL;
    uint64_t prev_k1 = 0ULL;
    uint32_t prev_gid = 0u;
    uint32_t prev_row = kEmptyRowId;
    uint32_t iter = 0u;
    bool aborted = false;

    for (uint64_t li = row_begin + tid; li < row_end; li += kBlockThreads, ++iter) {
        if ((iter & 15u) == 0u &&
            *reinterpret_cast<const volatile uint32_t *>(d_overflow) != 0u) {
            aborted = true;
            break;
        }
        const uint64_t gi = static_cast<uint64_t>(p_begin) + li;
        const uint64_t k0 = StreamLoadU64(&d_part_k0[gi]);
        const uint64_t k1 = (kMode == 2 || kMode == 3) ? StreamLoadU64(&d_part_k1[gi]) : 0ULL;
        const uint32_t gid =
            kSingleGroup ? 0u
                         : ((kMode == 0) ? static_cast<uint32_t>(k0 >> 32u)
                                         : StreamLoadU32(&d_part_gid[gi]));
        const uint32_t r = (kMode == 3) ? StreamLoadU32(&d_part_row[gi]) : 0u;

        if (has_prev && k0 == prev_k0 && (kSingleGroup || kMode == 0 || gid == prev_gid)) {
            if constexpr (kMode < 2) continue;
            else if constexpr (kMode == 2) { if (k1 == prev_k1) continue; }
            else if (FastDistMode3Equal(col, has_ld_canon, prev_k1, k1, prev_row, r)) continue;
        }
        has_prev = true;
        prev_k0 = k0;
        prev_k1 = k1;
        prev_gid = gid;
        prev_row = r;

        if constexpr (kMode == 0) {
            if (k0 == kEmptyInlineKey) {
                if (*reinterpret_cast<const volatile uint32_t *>(&d_batch_sent[b]) == 0u) {
                    if (atomicCAS(&d_batch_sent[b], 0u, 1u) == 0u) emit_unique(gid);
                }
                continue;
            }
            uint64_t sl = SplitMix64(k0) & cap_mask;
            bool ok = false;
            for (uint64_t step = 0ULL; step < max_probe; ++step) {
                const uint64_t cur = d_main[sl];
                if (cur == k0) {
                    ok = true;
                    break;
                }
                if (cur == kEmptyInlineKey) {
                    const uint64_t prev = AtomicCasU64(&d_main[sl], kEmptyInlineKey, k0);
                    if (prev == kEmptyInlineKey) {
                        emit_unique(gid);
                        ok = true;
                        break;
                    }
                    if (prev == k0) {
                        ok = true;
                        break;
                    }
                }
                sl = (sl + 1ULL) & cap_mask;
            }
            if (!ok) {
                atomicOr(d_overflow, 1u);
                aborted = true;
                break;
            }
        } else {
            uint64_t h64 = 0ULL;
            if constexpr (kMode == 1) {
                h64 = CombineHash64(SplitMix64(static_cast<uint64_t>(gid)), SplitMix64(k0));
            } else if constexpr (kMode == 2) {
                h64 = CombineHash64(SplitMix64(k0), SplitMix64(k1));
                if constexpr (!kSingleGroup) {
                    h64 = CombineHash64(SplitMix64(static_cast<uint64_t>(gid)), h64);
                }
            } else {
                h64 = k0;
                if constexpr (!kSingleGroup) {
                    h64 = CombineHash64(SplitMix64(static_cast<uint64_t>(gid)), h64);
                }
            }
            if (h64 == 0ULL) h64 = 1ULL;
            const uint32_t tag31 = static_cast<uint32_t>(h64 >> 33u);
            const uint64_t desired_pending =
                (static_cast<uint64_t>(tag31) << 33u) |
                static_cast<uint64_t>(static_cast<uint32_t>(gi));
            const uint32_t ready_low = (kMode == 3 && kSingleGroup) ? r : gid;
            const uint64_t desired_ready =
                (static_cast<uint64_t>(tag31) << 33u) | (1ULL << 32u) |
                static_cast<uint64_t>(ready_low);

            uint64_t sl = h64 & cap_mask;
            bool ok = false;
            for (uint64_t step = 0ULL; step < max_probe; ++step) {
                uint64_t cur = AtomicLoadAcquireU64(&d_main[sl]);
                if (cur == kEmptyEntryU64) {
                    const uint64_t prev =
                        AtomicCasU64(&d_main[sl], kEmptyEntryU64, desired_pending);
                    if (prev == kEmptyEntryU64) {
                        d_v0[sl] = k0;
                        if constexpr (kMode == 2 || kMode == 3) d_v1[sl] = k1;
                        if constexpr (kMode == 3 && !kSingleGroup) d_srow[sl] = r;
                        AtomicStoreReleaseU64(&d_main[sl], desired_ready);
                        emit_unique(gid);
                        ok = true;
                        break;
                    }
                    cur = (((prev >> 32u) & 1ULL) != 0ULL) ? AtomicLoadAcquireU64(&d_main[sl])
                                                           : prev;
                }
                if (static_cast<uint32_t>(cur >> 33u) == tag31) {
                    const bool is_ready = (((cur >> 32u) & 1ULL) != 0ULL);
                    if (is_ready) {
                        const uint32_t clow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                        if constexpr (kMode == 1) {
                            if (clow == gid &&
                                *reinterpret_cast<const volatile uint64_t *>(&d_v0[sl]) == k0) {
                                ok = true;
                                break;
                            }
                        } else if constexpr (kMode == 2) {
                            if ((kSingleGroup || clow == gid) &&
                                *reinterpret_cast<const volatile uint64_t *>(&d_v0[sl]) == k0 &&
                                *reinterpret_cast<const volatile uint64_t *>(&d_v1[sl]) == k1) {
                                ok = true;
                                break;
                            }
                        } else {
                            if ((kSingleGroup || clow == gid) &&
                                *reinterpret_cast<const volatile uint64_t *>(&d_v0[sl]) == k0) {
                                const uint64_t sv1 = *reinterpret_cast<const volatile uint64_t *>(&d_v1[sl]);
                                const uint32_t srow = kSingleGroup ? clow : *reinterpret_cast<const volatile uint32_t *>(&d_srow[sl]);
                                if (FastDistMode3Equal(col, has_ld_canon, sv1, k1, srow, r)) { ok = true; break; }
                            }
                        }
                    } else {
                        const uint32_t cgi = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                        if constexpr (kMode == 1) {
                            if (d_part_gid[cgi] == gid && d_part_k0[cgi] == k0) {
                                ok = true;
                                break;
                            }
                        } else if constexpr (kMode == 2) {
                            if ((kSingleGroup || d_part_gid[cgi] == gid) &&
                                d_part_k0[cgi] == k0 && d_part_k1[cgi] == k1) {
                                ok = true;
                                break;
                            }
                        } else {
                            if ((kSingleGroup || d_part_gid[cgi] == gid) && d_part_k0[cgi] == k0 &&
                                FastDistMode3Equal(col, has_ld_canon, d_part_k1[cgi], k1, d_part_row[cgi], r)) {
                                ok = true; break;
                            }
                        }
                    }
                }
                sl = (sl + 1ULL) & cap_mask;
            }
            if (!ok) {
                atomicOr(d_overflow, 1u);
                aborted = true;
                break;
            }
        }
    }

    if constexpr (!kSingleGroup) {
        if (!aborted) flush_gid_cnt(prev_out_gid, prev_out_cnt);
    } else {
        s_cnt[tid] = aborted ? 0ULL : local_single_new;
    }
    __syncthreads();

    if (*reinterpret_cast<const volatile uint32_t *>(d_overflow) != 0u) return;
    if constexpr (kSingleGroup) {
        for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) s_cnt[tid] += s_cnt[tid + s];
            __syncthreads();
        }
        if (tid == 0u && s_cnt[0] != 0ULL) AtomicAddU64(&d_counts_out[0], s_cnt[0]);
    } else if (direct_smem) {
        if (tid < num_groups && s_cnt[tid] != 0ULL) AtomicAddU64(&d_counts_out[tid], s_cnt[tid]);
    } else {
        const uint32_t g = s_gid[tid];
        if (g != kInvalidGroupId && s_cnt[tid] != 0ULL) AtomicAddU64(&d_counts_out[g], s_cnt[tid]);
    }
}

// ---------------------------------------------------------------------------
// Host Orchestrator: Universal Single-Scatter P-Way L2-Partitioned Distinct
// ---------------------------------------------------------------------------

} // namespace

void LaunchFastDistExtractPartOffsets(hipStream_t stream, uint32_t grid,
                                      const uint32_t *d_block_off, uint32_t num_parts,
                                      uint32_t num_blocks, uint32_t *d_part_off) {
    FastDistExtractPartOffsetsKernel<<<grid, 256u, 0, stream>>>(d_block_off, num_parts, num_blocks,
                                                                d_part_off);
}

int32_t TryRunFastPartitionedDistinct(hipStream_t stream, uint8_t *h_meta,
                                             const GaggAggDesc &ad,
                                             const uint64_t *d_global_filter,
                                             const uint32_t *d_row_ids_or_null,
                                             const uint32_t *d_row_gids, uint64_t num_rows,
                                             uint64_t num_groups, uint64_t *d_counts_out,
                                             ScratchBudgetTracker &tracker, bool &done_out) {
    done_out = false;
    if (ad.distinct_tier_hint == TENZZA_AGG_DISTINCT_SORT_DEDUP || num_groups == 0ULL ||
        num_groups > kInvalidGroupId || num_rows < 16384ULL || num_rows >= kInvalidGroupId) {
        return TENZZA_AGG_OK;
    }

    const GaggDeviceCol &col = ad.val_col;
    const bool single_g = (num_groups == 1ULL);
    int mode = -1;
    if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) {
        mode = 0;
    } else if (col.is_flex_varchar == 2u) {
        mode = 0;
    } else if (col.dtype == TENZZA_DTYPE_VARCHAR) {
        mode = 3;
    } else if (col.dtype == TENZZA_DTYPE_I128) {
        if (col.is_flex_varchar != 0u || col.data == nullptr) return TENZZA_AGG_OK;
        mode = 2;
    } else if (col.is_flex_varchar == 0u && col.data != nullptr &&
               IsFixed64EncodableDType(col.dtype)) {
        mode = (single_g || CanPackDistinctValAsU32(col)) ? 0 : 1;
    } else {
        return TENZZA_AGG_OK;
    }

    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(-1);
    const uint64_t l2_bytes = prof.l2_cache_bytes;
    const uint64_t l2_target = prof.L2PartitionTargetBytes();
    const uint64_t l2_part_cap = std::max<uint64_t>(l2_target / 4ULL, 1ULL << 20);
    const uint32_t sm_cnt = std::max<uint32_t>(1u, prof.multiprocessor_count);

    size_t free_b = 0u;
    size_t total_b = 0u;
    uint64_t scratch_cap =
        (prof.total_vram_bytes > 0ULL) ? (prof.total_vram_bytes / 2ULL) : (2ULL << 30);
    if (!HipFail(hipMemGetInfo(&free_b, &total_b)) && free_b > 0u) {
        scratch_cap = prof.ScratchSoftCapBytes(static_cast<uint64_t>(free_b));
    }
    if (tracker.budget_bytes > 0ULL) {
        const uint64_t rem = (tracker.budget_bytes > tracker.current_bytes)
                                 ? (tracker.budget_bytes - tracker.current_bytes)
                                 : 0ULL;
        scratch_cap = std::min<uint64_t>(scratch_cap, rem);
    }

    // Build wait-free LocalDict canonical IDs once over compact dictionary entries:
    // all-LocalDict downgrades Mode-3 -> Mode-0 (8B/row, 0 string compares); mixed LD+FSST
    // short-circuits all LD-LD comparisons in 1 register instruction in Mode-3.
    DeviceBuf d_ld_prefix_buf, d_ld_canon_buf, d_ld_ctrl_buf;
    uint8_t has_ld_canon = 0u;
    if (mode == 3 && col.is_flex_varchar == 1u && col.d_flex != nullptr &&
        ad.host_vnative != nullptr && ad.host_vnative->num_segs > 0u &&
        ad.host_vnative->h_segs.size() == ad.host_vnative->num_segs) {
        const auto *vn = ad.host_vnative;
        uint64_t total_ld = 0ULL, non_ld_rows = 0ULL;
        std::vector<uint32_t> h_pfx;
        h_pfx.reserve(static_cast<size_t>(vn->num_segs) + 1u);
        h_pfx.push_back(0u);
        bool ld_ok = true;
        for (uint32_t s = 0u; s < vn->num_segs; ++s) {
            const auto &seg = vn->h_segs[s];
            if (seg.encoding == TENZZA_VNATIVE_SEG_LOCAL_DICT) {
                if (total_ld > 0x7FFFFFFFULL - static_cast<uint64_t>(seg.num_entries)) { ld_ok = false; break; }
                total_ld += static_cast<uint64_t>(seg.num_entries);
            } else non_ld_rows += static_cast<uint64_t>(seg.row_count);
            h_pfx.push_back(static_cast<uint32_t>(total_ld));
        }
        const bool all_ld_fast = ld_ok && total_ld > 0ULL && total_ld <= 33554432ULL &&
                                 non_ld_rows == 0ULL && (total_ld * 2ULL < num_rows || num_rows < 262144ULL);
        const bool mixed_ld_fast = ld_ok && !all_ld_fast && total_ld > 0ULL && total_ld <= 33554432ULL &&
                                   non_ld_rows * 2ULL < num_rows && total_ld * 2ULL < num_rows;
        if (all_ld_fast || mixed_ld_fast) {
            const size_t pfx_b = h_pfx.size() * sizeof(uint32_t), can_b = static_cast<size_t>(total_ld) * sizeof(uint64_t);
            if (static_cast<uint64_t>(can_b) + pfx_b + (32ULL << 20) <= scratch_cap &&
                d_ld_prefix_buf.Alloc(pfx_b, &tracker) && d_ld_canon_buf.Alloc(can_b, &tracker) &&
                d_ld_ctrl_buf.Alloc(sizeof(uint32_t) * 2u, &tracker)) {
                if (StageH2DAsync(d_ld_prefix_buf.ptr, h_pfx.data(), pfx_b, stream) &&
                    !HipFail(hipMemsetAsync(d_ld_canon_buf.ptr, 0, can_b, stream))) {
                    bool canon_ok = false;
                    const int32_t crc = RunLdPartitionedDedupCanon(
                        stream, h_meta, ad, tenzza::storage::internal::MakeVNativeColView(*vn),
                        d_ld_prefix_buf.As<uint32_t>(), vn->num_segs, static_cast<uint32_t>(total_ld),
                        num_rows, (scratch_cap > can_b) ? (scratch_cap - can_b) : 0ULL,
                        d_ld_ctrl_buf.As<uint32_t>(), d_ld_canon_buf.As<uint64_t>(), tracker, canon_ok);
                    if (crc != TENZZA_AGG_OK) return crc;
                    if (canon_ok) { has_ld_canon = 1u; if (all_ld_fast) mode = 0; }
                }
                if (has_ld_canon == 0u) { (void)FastDistSyncStream(stream); }
                d_ld_ctrl_buf.Reset();
            }
            if (has_ld_canon == 0u) { d_ld_prefix_buf.Reset(); d_ld_canon_buf.Reset(); }
        }
    }
    const uint32_t *d_ld_pfx_ptr = (has_ld_canon != 0u) ? d_ld_prefix_buf.As<uint32_t>() : nullptr;
    const uint64_t *d_ld_can_ptr = (has_ld_canon != 0u) ? d_ld_canon_buf.As<uint64_t>() : nullptr;

    const bool has_k1 = (mode == 2 || mode == 3);
    const bool has_gid = (!single_g && mode != 0);
    const bool has_row = (mode == 3);
    const uint64_t item_bytes =
        sizeof(uint64_t) + (has_k1 ? sizeof(uint64_t) : 0ULL) +
        (has_gid ? sizeof(uint32_t) : 0ULL) + (has_row ? sizeof(uint32_t) : 0ULL);
    const uint64_t slot_bytes =
        (mode == 0) ? sizeof(uint64_t)
                    : ((mode == 1) ? (2ULL * sizeof(uint64_t))
                                   : ((mode == 2) ? (3ULL * sizeof(uint64_t))
                                                  : (3ULL * sizeof(uint64_t) +
                                                     (single_g ? 0ULL : sizeof(uint32_t)))));

    // Choose super-pass count S (1 on normal VRAM; 2..16 under tight VRAM budget).
    uint32_t num_super = 1u;
    while (num_super < 16u &&
           ((num_rows + num_super - 1ULL) / num_super) * item_bytes + (32ULL << 20) >
               (scratch_cap * 3ULL) / 4ULL) {
        num_super <<= 1u;
    }
    const uint64_t est_super_rows = (num_rows + num_super - 1ULL) / num_super;
    if (est_super_rows * item_bytes + (8ULL << 20) > scratch_cap ||
        (tracker.budget_bytes > 0ULL &&
         !tracker.CanReserve(est_super_rows * item_bytes + (8ULL << 20)))) {
        return TENZZA_AGG_OK;
    }

    // Choose dynamic partition count P in [16..512] so each partition's HT fits cleanly in L2
    // while keeping total Pass-2 launches <= 8-16 batches.
    uint32_t num_parts = kFastDistMinParts;
    const uint32_t max_parts_for_n =
        (est_super_rows >= 32000000ULL && slot_bytes >= 24ULL)
            ? kFastDistMaxParts
            : ((est_super_rows >= 2000000ULL) ? 256u : 128u);
    while (num_parts < max_parts_for_n) {
        const uint64_t est_np =
            std::max<uint64_t>(128ULL, (est_super_rows + num_parts - 1ULL) / num_parts);
        const uint64_t est_cap = NextPow2(est_np);
        if (est_cap * slot_bytes <= l2_part_cap) break;
        num_parts <<= 1u;
    }

    const uint32_t hist_blocks = std::min<uint32_t>(
        kFastDistMaxHistBlocks,
        std::min<uint32_t>(sm_cnt * 8u, std::max<uint32_t>(1u, GridBlocksFor(num_rows))));
    const size_t hist_len = static_cast<size_t>(num_parts) * static_cast<size_t>(hist_blocks);
    size_t scan_tmp = 0u;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(
            nullptr, scan_tmp, static_cast<const uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), hist_len + 1u, nullptr))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    DeviceBuf d_part_off;
    DeviceBuf d_overflow;
    if (!d_part_off.Alloc((num_parts + 1u) * sizeof(uint32_t), &tracker) ||
        !d_overflow.Alloc(sizeof(uint32_t), &tracker)) {
        return TENZZA_AGG_OK;
    }

    if (HipFail(hipMemsetAsync(d_counts_out, 0,
                               static_cast<size_t>(num_groups) * sizeof(uint64_t), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    auto dispatch_ms = [&](auto &&fn) {
        if (mode == 0) {
            if (single_g) fn(std::integral_constant<int, 0>{}, std::true_type{});
            else fn(std::integral_constant<int, 0>{}, std::false_type{});
        } else if (mode == 1) {
            fn(std::integral_constant<int, 1>{}, std::false_type{});
        } else if (mode == 2) {
            if (single_g) fn(std::integral_constant<int, 2>{}, std::true_type{});
            else fn(std::integral_constant<int, 2>{}, std::false_type{});
        } else {
            if (single_g) fn(std::integral_constant<int, 3>{}, std::true_type{});
            else fn(std::integral_constant<int, 3>{}, std::false_type{});
        }
    };
    auto dispatch_hist = [&](uint32_t super_mask, uint32_t super_id, uint32_t *d_hist) {
        dispatch_ms([&](auto mt, auto st) {
            FastDistHistogramKernel<decltype(mt)::value, decltype(st)::value>
                <<<hist_blocks, kBlockThreads, 0, stream>>>(
                    ad, d_global_filter, d_row_ids_or_null, d_row_gids, d_ld_pfx_ptr, d_ld_can_ptr,
                    num_rows, static_cast<uint32_t>(num_groups), num_parts, super_mask, super_id, d_hist);
        });
    };
    auto dispatch_scatter = [&](uint32_t super_mask, uint32_t super_id, const uint32_t *d_boff,
                                uint64_t *pk0, uint64_t *pk1, uint32_t *pgid, uint32_t *prow) {
        dispatch_ms([&](auto mt, auto st) {
            FastDistScatterKernel<decltype(mt)::value, decltype(st)::value>
                <<<hist_blocks, kBlockThreads, 0, stream>>>(
                    ad, d_global_filter, d_row_ids_or_null, d_row_gids, d_ld_pfx_ptr, d_ld_can_ptr,
                    num_rows, static_cast<uint32_t>(num_groups), num_parts, super_mask, super_id,
                    d_boff, pk0, pk1, pgid, prow);
        });
    };
    auto dispatch_dedup = [&](dim3 bgrid, const uint64_t *pk0, const uint64_t *pk1,
                              const uint32_t *pgid, const uint32_t *prow, uint32_t p_start,
                              uint64_t *bmain, uint64_t *bv0, uint64_t *bv1, uint32_t *bsrow,
                              uint32_t *bsent, uint64_t part_ht_cap, uint64_t max_probe) {
        dispatch_ms([&](auto mt, auto st) {
            FastDistBatchDedupKernel<decltype(mt)::value, decltype(st)::value>
                <<<bgrid, kBlockThreads, 0, stream>>>(
                    col, pk0, pk1, pgid, prow, d_part_off.As<uint32_t>(), p_start,
                    static_cast<uint32_t>(num_groups), has_ld_canon, bmain, bv0, bv1, bsrow, bsent,
                    part_ht_cap, max_probe, d_counts_out, d_overflow.As<uint32_t>());
        });
    };

    std::vector<uint32_t> h_part_off(num_parts + 1u, 0u);
    const uint32_t super_mask = num_super - 1u;

    for (uint32_t super_id = 0u; super_id < num_super; ++super_id) {
        DeviceBuf d_part_k0;
        DeviceBuf d_part_k1;
        DeviceBuf d_part_gid;
        DeviceBuf d_part_row;
        uint32_t total_passing = 0u;
        {
            DeviceBuf d_hist;
            DeviceBuf d_boff;
            DeviceBuf d_scan_tmp;
            if (!d_hist.Alloc((hist_len + 1u) * sizeof(uint32_t), &tracker) ||
                !d_boff.Alloc((hist_len + 1u) * sizeof(uint32_t), &tracker) ||
                !d_scan_tmp.Alloc(std::max<size_t>(kScratchAlign, scan_tmp), &tracker)) {
                (void)hipMemsetAsync(d_counts_out, 0,
                                     static_cast<size_t>(num_groups) * sizeof(uint64_t), stream);
                return TENZZA_AGG_OK;
            }
            if (HipFail(hipMemsetAsync(d_hist.As<uint32_t>() + hist_len, 0, sizeof(uint32_t),
                                       stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            dispatch_hist(super_mask, super_id, d_hist.As<uint32_t>());
            size_t st = d_scan_tmp.bytes;
            if (HipFail(hipGetLastError()) ||
                HipFail(tenzza::runtime::prim::ExclusiveSum(d_scan_tmp.ptr, st, d_hist.As<uint32_t>(),
                                                    d_boff.As<uint32_t>(), hist_len + 1u, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            FastDistExtractPartOffsetsKernel<<<(num_parts + 256u) / 256u, 256u, 0, stream>>>(
                d_boff.As<uint32_t>(), num_parts, hist_blocks, d_part_off.As<uint32_t>());
            const size_t poff_bytes = (num_parts + 1u) * sizeof(uint32_t);
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_meta, d_part_off.ptr, poff_bytes, hipMemcpyDeviceToHost,
                                       stream)) ||
                !FastDistSyncStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            std::memcpy(h_part_off.data(), h_meta, poff_bytes);
            total_passing = h_part_off[num_parts];
            if (total_passing == 0u) continue;

            d_hist.Reset();
            d_scan_tmp.Reset();

            const size_t tp = static_cast<size_t>(total_passing);
            if (!d_part_k0.Alloc(tp * sizeof(uint64_t), &tracker) ||
                (has_k1 && !d_part_k1.Alloc(tp * sizeof(uint64_t), &tracker)) ||
                (has_gid && !d_part_gid.Alloc(tp * sizeof(uint32_t), &tracker)) ||
                (has_row && !d_part_row.Alloc(tp * sizeof(uint32_t), &tracker))) {
                (void)hipMemsetAsync(d_counts_out, 0,
                                     static_cast<size_t>(num_groups) * sizeof(uint64_t), stream);
                return TENZZA_AGG_OK;
            }
            dispatch_scatter(super_mask, super_id, d_boff.As<uint32_t>(), d_part_k0.As<uint64_t>(),
                             has_k1 ? d_part_k1.As<uint64_t>() : nullptr,
                             has_gid ? d_part_gid.As<uint32_t>() : nullptr,
                             has_row ? d_part_row.As<uint32_t>() : nullptr);
            if (HipFail(hipGetLastError()) || !FastDistSyncStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        }

        uint32_t max_np = 0u;
        for (uint32_t p = 0u; p < num_parts; ++p) {
            const uint32_t np = h_part_off[p + 1u] - h_part_off[p];
            if (np > max_np) max_np = np;
        }
        const uint64_t max_ht_cap =
            NextPow2(std::max<uint64_t>(256ULL, static_cast<uint64_t>(max_np) * 2ULL));
        const uint64_t avg_np = std::max<uint64_t>(128ULL, total_passing / num_parts);
        // Compute largest power-of-two capacity <= l2_part_cap (<= 2 MB/partition) so Pass-2
        // batches stay strictly inside 3/4 of L2 cache!
        uint64_t l2_quad_cap = 256ULL;
        while ((l2_quad_cap << 1u) * slot_bytes <= l2_part_cap && l2_quad_cap < max_ht_cap) {
            l2_quad_cap <<= 1u;
        }
        uint64_t part_ht_cap = max_ht_cap;
        if (num_super == 1u) {
            const uint64_t est_start =
                (mode == 3)
                    ? NextPow2(std::max<uint64_t>(256ULL, avg_np / 2ULL))
                    : NextPow2(std::max<uint64_t>(256ULL, avg_np));
            part_ht_cap = std::min<uint64_t>(max_ht_cap, std::min<uint64_t>(est_start, l2_quad_cap));
            if (part_ht_cap < 256ULL) part_ht_cap = 256ULL;
        } else if (max_np > 1048576u) {
            part_ht_cap = std::min<uint64_t>(max_ht_cap, NextPow2(avg_np * 2ULL));
        }

        // Backup counts before super_id retry only if super_id > 0 is needed; for single super-pass
        // zeroing d_counts_out on retry is trivial and exact.
        bool super_ok = false;
        const uint32_t max_attempts = (num_super == 1u) ? 4u : 2u;
        for (uint32_t attempt = 0u; attempt < max_attempts; ++attempt) {
            const uint64_t per_part_ws = part_ht_cap * slot_bytes;
            if (per_part_ws > scratch_cap / 2ULL) break;
            const uint64_t batch_vram_target = std::min<uint64_t>(
                scratch_cap / 2ULL, std::max<uint64_t>(l2_bytes * 4ULL, 128ULL << 20));
            const uint32_t max_batch_cap = std::min<uint32_t>(num_parts, 64u);
            uint32_t batch_cnt = 1u;
            while ((batch_cnt << 1u) <= max_batch_cap &&
                   static_cast<uint64_t>(batch_cnt << 1u) * per_part_ws <= batch_vram_target) {
                batch_cnt <<= 1u;
            }
            while (batch_cnt > 1u &&
                   (static_cast<uint64_t>(batch_cnt) * per_part_ws > scratch_cap / 2ULL ||
                    (tracker.budget_bytes > 0ULL &&
                     !tracker.CanReserve(static_cast<uint64_t>(batch_cnt) * per_part_ws + 4096ULL)))) {
                batch_cnt >>= 1u;
            }
            const uint64_t total_slots = static_cast<uint64_t>(batch_cnt) * part_ht_cap;
            DeviceBuf d_bmain;
            DeviceBuf d_bv0;
            DeviceBuf d_bv1;
            DeviceBuf d_bsrow;
            DeviceBuf d_bsent;
            if (!d_bmain.Alloc(static_cast<size_t>(total_slots) * sizeof(uint64_t), &tracker) ||
                (mode != 0 &&
                 !d_bv0.Alloc(static_cast<size_t>(total_slots) * sizeof(uint64_t), &tracker)) ||
                ((mode == 2 || mode == 3) &&
                 !d_bv1.Alloc(static_cast<size_t>(total_slots) * sizeof(uint64_t), &tracker)) ||
                (mode == 3 && !single_g &&
                 !d_bsrow.Alloc(static_cast<size_t>(total_slots) * sizeof(uint32_t), &tracker)) ||
                (mode == 0 &&
                 !d_bsent.Alloc(static_cast<size_t>(batch_cnt) * sizeof(uint32_t), &tracker))) {
                break;
            }
            if (HipFail(hipMemsetAsync(d_overflow.ptr, 0, sizeof(uint32_t), stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            if (attempt > 0u) {
                if (num_super > 1u) break; // Never clobber earlier super-pass counts; fall back.
                if (HipFail(hipMemsetAsync(d_counts_out, 0,
                                           static_cast<size_t>(num_groups) * sizeof(uint64_t),
                                           stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            }

            const uint64_t max_probe =
                (part_ht_cap >= max_ht_cap) ? part_ht_cap : std::min<uint64_t>(part_ht_cap, 256ULL);
            const uint32_t l2_conc = std::max<uint32_t>(
                1u, static_cast<uint32_t>(l2_target / std::max<uint64_t>(4096ULL, per_part_ws)));
            const uint32_t active_parts =
                std::max<uint32_t>(1u, std::min<uint32_t>(batch_cnt, l2_conc));
            const uint32_t blocks_per_part = std::max<uint32_t>(
                1u, std::min<uint32_t>(
                        (sm_cnt * 4u + active_parts - 1u) / active_parts,
                        std::max<uint32_t>(1u, GridBlocksFor(std::max<uint32_t>(1u, max_np)))));

            for (uint32_t p_start = 0u; p_start < num_parts; p_start += batch_cnt) {
                const uint32_t cur_b = std::min<uint32_t>(batch_cnt, num_parts - p_start);
                const uint64_t cur_slots = static_cast<uint64_t>(cur_b) * part_ht_cap;
                if (HipFail(hipMemsetAsync(d_bmain.ptr, 0xFF,
                                           static_cast<size_t>(cur_slots) * sizeof(uint64_t),
                                           stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                if (mode == 0 &&
                    HipFail(hipMemsetAsync(d_bsent.ptr, 0, static_cast<size_t>(cur_b) * sizeof(uint32_t),
                                           stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                const dim3 bgrid(blocks_per_part, cur_b, 1u);
                dispatch_dedup(bgrid, d_part_k0.As<uint64_t>(),
                               has_k1 ? d_part_k1.As<uint64_t>() : nullptr,
                               has_gid ? d_part_gid.As<uint32_t>() : nullptr,
                               has_row ? d_part_row.As<uint32_t>() : nullptr, p_start,
                               d_bmain.As<uint64_t>(), d_bv0.ptr ? d_bv0.As<uint64_t>() : nullptr,
                               d_bv1.ptr ? d_bv1.As<uint64_t>() : nullptr,
                               d_bsrow.ptr ? d_bsrow.As<uint32_t>() : nullptr,
                               d_bsent.ptr ? d_bsent.As<uint32_t>() : nullptr, part_ht_cap,
                               max_probe);
                if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            uint32_t ovf = 0u;
            if (HipFail(hipMemcpyAsync(h_meta, d_overflow.ptr, sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                !FastDistSyncStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            std::memcpy(&ovf, h_meta, sizeof(uint32_t));
            if (ovf == 0u) {
                super_ok = true;
                break;
            }
            if (part_ht_cap >= max_ht_cap) break;
            const uint64_t doubled = part_ht_cap << 1u;
            part_ht_cap = (doubled > part_ht_cap && doubled < max_ht_cap && attempt + 2u < max_attempts)
                              ? doubled
                              : max_ht_cap;
        }

        if (!super_ok) {
            if (HipFail(hipMemsetAsync(d_counts_out, 0,
                                       static_cast<size_t>(num_groups) * sizeof(uint64_t), stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            return TENZZA_AGG_OK;
        }
    }

    done_out = true;
    return TENZZA_AGG_OK;
}


} // namespace tenzza::agg
