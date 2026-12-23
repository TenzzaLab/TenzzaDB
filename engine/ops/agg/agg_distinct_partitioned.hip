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
                                          uint8_t has_k1_val, uint64_t sv1, uint64_t k1,
                                          uint32_t srow, uint32_t r) {
    if (has_ld_canon != 0u) {
        if (static_cast<uint32_t>(sv1) != static_cast<uint32_t>(k1)) return false;
        const uint32_t cs = static_cast<uint32_t>(sv1 >> 32u);
        const uint32_t cr = static_cast<uint32_t>(k1 >> 32u);
        if (cs != 0u && cr != 0u) return cs == cr;
        return srow == r || FastDistVarcharRowsEqual(col, srow, r);
    }
    return (has_k1_val == 0u || sv1 == k1) && (srow == r || FastDistVarcharRowsEqual(col, srow, r));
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
            uint64_t er = static_cast<uint64_t>(r);
            if (fref.flex.d_row_ids != nullptr) {
                const int32_t mapped = fref.flex.d_row_ids[r];
                if (mapped < 0) return false;
                er = static_cast<uint64_t>(mapped);
            }
            uint32_t r_in_seg = 0u, seg_idx = seg_hint;
            if (seg_idx < vn.num_segs &&
                er >= vn.d_segs[seg_idx].row_start &&
                er < vn.d_segs[seg_idx].row_start + static_cast<uint64_t>(vn.d_segs[seg_idx].row_count)) {
                r_in_seg = static_cast<uint32_t>(er - vn.d_segs[seg_idx].row_start);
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
        if (ad.val_transform == TENZZA_AGG_VAL_IDENTITY && col.is_flex_varchar == 1u &&
            col.d_flex != nullptr && col.d_flex->flex.kind == 1 &&
            IsSingleSegUniqueDictFsstDev(col.d_flex->flex.vn, 0u)) {
            const auto &fc = col.d_flex->flex;
            uint64_t er = static_cast<uint64_t>(r);
            if (!RemapFlexStrRow(fc, er)) return false;
            const auto &seg0 = fc.vn.d_segs[0];
            if (er < seg0.row_start ||
                er >= seg0.row_start + static_cast<uint64_t>(seg0.row_count)) {
                return false;
            }
            uint32_t code = 0u;
            bool is_null = true;
            if (!TryReadVNativeLocalDictFromSeg(
                    fc.vn, 0u, static_cast<uint32_t>(er - seg0.row_start), code, is_null) ||
                is_null) {
                return false;
            }
            k0_out = kSingleGroup
                         ? static_cast<uint64_t>(code)
                         : ((static_cast<uint64_t>(gid) << 32u) | static_cast<uint64_t>(code));
            h64_out = SplitMix64(k0_out);
            if (h64_out == 0ULL) h64_out = 1ULL;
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

        if (tid == 0u) {
            uint32_t off = 0u;
            for (uint32_t p = 0u; p < num_parts; ++p) {
                const uint32_t c = s_tile_cnt[p];
                s_tile_off[p] = off;
                s_gbase[p] = s_cur[p];
                s_cur[p] += c;
                off += c;
            }
            s_tile_off[num_parts] = off;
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
            if constexpr (kHasK1) {
                if (d_out_k1 != nullptr) d_out_k1[dst] = s_buf_k1[j];
            }
            if constexpr (kHasGid) d_out_gid[dst] = s_buf_gid[j];
            if constexpr (kHasRow) d_out_row[dst] = s_buf_row[j];
        }
        __syncthreads();
    }
}

// Single-pass Mode-3 VARCHAR pre-hash kernel: decodes compressed/FSST strings ONCE across
// all rows (0ULL sentinel for NULL/filtered rows; non-zero 64-bit hash otherwise).
template <bool kSingleGroup>
__global__ void FastDistMode3PrehashKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                           const uint32_t *d_row_ids_or_null,
                                           const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                           uint32_t num_groups, uint64_t *d_cache_k0) {
    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const uint64_t *lfilt = ad.has_filter ? ad.filter_bits : nullptr;
    uint32_t seg_hint = 0xFFFFFFFFu;

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads) {
        bool ok = true;
        if constexpr (!kSingleGroup) {
            const uint32_t gid = d_row_gids_or_null ? StreamLoadU32(&d_row_gids_or_null[i]) : 0u;
            if (gid >= num_groups) ok = false;
        } else if (d_row_gids_or_null != nullptr) {
            if (StreamLoadU32(&d_row_gids_or_null[i]) == kInvalidGroupId) ok = false;
        }
        uint64_t k0 = 0ULL;
        if (ok) {
            const uint32_t r =
                d_row_ids_or_null ? StreamLoadU32(&d_row_ids_or_null[i]) : static_cast<uint32_t>(i);
            if (RowPassesFilter(global_filter, lfilt, r)) {
                uint64_t ha = 0ULL;
                uint64_t hb = 0ULL;
                if (HashVarcharRowFastMode3Dev<false>(ad.val_col, r, nullptr, nullptr, ha, hb,
                                                      seg_hint)) {
                    k0 = (ha == 0ULL) ? 1ULL : ha;
                }
            }
        }
        d_cache_k0[i] = k0;
    }
}

// Histogram over precomputed Mode-3 64-bit hashes (zero string/FSST decoding).
template <bool kSingleGroup>
__global__ void FastDistHistogramCachedMode3Kernel(const uint64_t *d_cache_k0,
                                                   const uint32_t *d_row_gids_or_null,
                                                   uint64_t num_rows, uint32_t num_parts,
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

    for (uint64_t i = row_begin + tid; i < row_end; i += kBlockThreads) {
        const uint64_t k0 = StreamLoadU64(&d_cache_k0[i]);
        if (k0 == 0ULL) continue;
        uint64_t h64 = k0;
        if constexpr (!kSingleGroup) {
            const uint32_t gid = d_row_gids_or_null ? StreamLoadU32(&d_row_gids_or_null[i]) : 0u;
            h64 = CombineHash64(SplitMix64(static_cast<uint64_t>(gid)), k0);
            if (h64 == 0ULL) h64 = 1ULL;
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

// SMEM-tiled scatter over precomputed Mode-3 64-bit hashes (zero string/FSST decoding).
template <bool kSingleGroup>
__global__ void FastDistScatterCachedMode3Kernel(const uint64_t *d_cache_k0,
                                                 const uint32_t *d_row_ids_or_null,
                                                 const uint32_t *d_row_gids_or_null,
                                                 uint64_t num_rows, uint32_t num_parts,
                                                 uint32_t super_mask, uint32_t super_id,
                                                 const uint32_t *d_block_off, uint64_t *d_out_k0,
                                                 uint32_t *d_out_gid, uint32_t *d_out_row) {
    constexpr uint32_t kItemsPerThread = 4u;
    constexpr uint32_t kTileRows = kBlockThreads * kItemsPerThread;
    (void)d_out_gid;

    __shared__ uint32_t s_cur[kFastDistMaxParts];
    __shared__ uint32_t s_tile_cnt[kFastDistMaxParts];
    __shared__ uint32_t s_tile_off[kFastDistMaxParts + 1u];
    __shared__ uint32_t s_gbase[kFastDistMaxParts];
    __shared__ uint64_t s_buf_k0[kTileRows];
    __shared__ uint32_t s_buf_gid[kSingleGroup ? 1u : kTileRows];
    __shared__ uint32_t s_buf_row[kTileRows];
    __shared__ uint16_t s_buf_part[kTileRows];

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

    for (uint64_t base = row_begin; base < row_end; base += kTileRows) {
        for (uint32_t p = tid; p < num_parts; p += kBlockThreads) s_tile_cnt[p] = 0u;
        __syncthreads();

        uint64_t rk0[kItemsPerThread];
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
                const uint64_t k0 = StreamLoadU64(&d_cache_k0[idx]);
                if (k0 != 0ULL) {
                    const uint32_t gid =
                        kSingleGroup ? 0u
                                     : (d_row_gids_or_null ? StreamLoadU32(&d_row_gids_or_null[idx])
                                                           : 0u);
                    uint64_t h64 = k0;
                    if constexpr (!kSingleGroup) {
                        h64 = CombineHash64(SplitMix64(static_cast<uint64_t>(gid)), k0);
                        if (h64 == 0ULL) h64 = 1ULL;
                    }
                    if (super_mask == 0u ||
                        (static_cast<uint32_t>(h64 >> 48u) & super_mask) == super_id) {
                        const uint32_t p = static_cast<uint32_t>((h64 >> 55u) & p_mask);
                        const uint32_t r = d_row_ids_or_null ? StreamLoadU32(&d_row_ids_or_null[idx])
                                                             : static_cast<uint32_t>(idx);
                        rk0[t] = k0;
                        rgid[t] = gid;
                        rrow[t] = r;
                        rpart[t] = static_cast<uint16_t>(p);
                        rloc[t] = atomicAdd(&s_tile_cnt[p], 1u);
                        rvalid[t] = 1u;
                    }
                }
            }
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t off = 0u;
            for (uint32_t p = 0u; p < num_parts; ++p) {
                const uint32_t c = s_tile_cnt[p];
                s_tile_off[p] = off;
                s_gbase[p] = s_cur[p];
                s_cur[p] += c;
                off += c;
            }
            s_tile_off[num_parts] = off;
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
                if constexpr (!kSingleGroup) s_buf_gid[pos] = rgid[t];
                s_buf_row[pos] = rrow[t];
                s_buf_part[pos] = static_cast<uint16_t>(p);
            }
        }
        __syncthreads();

        for (uint32_t j = tid; j < tile_valid; j += kBlockThreads) {
            const uint32_t p = s_buf_part[j];
            const uint32_t dst = s_gbase[p] + (j - s_tile_off[p]);
            d_out_k0[dst] = s_buf_k0[j];
            if constexpr (!kSingleGroup) d_out_gid[dst] = s_buf_gid[j];
            d_out_row[dst] = s_buf_row[j];
        }
        __syncthreads();
    }
}

__global__ void FastDistAddCountsU64Kernel(const uint64_t *d_src, uint64_t num_groups,
                                           uint64_t *d_dst) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         g < num_groups; g += stride) {
        const uint64_t v = d_src[g];
        if (v != 0ULL) d_dst[g] += v;
    }
}

// 1-block strided Fixed64 distinct NDV estimator (32 KiB pure-atomic SMEM hash set, 0 races).
__global__ void SampleFixed64DistinctNdvKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                               const uint32_t *d_row_ids_or_null,
                                               const uint32_t *d_row_gids_or_null,
                                               uint64_t num_rows, uint32_t num_groups,
                                               uint64_t step, uint32_t *d_stats_out) {
    constexpr uint32_t kNdvSampleRows = 16384u;
    constexpr uint32_t kNdvSmemCap = 8192u;
    constexpr uint32_t kNdvSmemMask = kNdvSmemCap - 1u;
    __shared__ uint32_t s_ht[kNdvSmemCap];
    __shared__ uint32_t s_stats[4];

    const uint32_t tid = threadIdx.x;
    for (uint32_t s = tid; s < kNdvSmemCap; s += kBlockThreads) s_ht[s] = 0u;
    if (tid < 4u) s_stats[tid] = 0u;
    __syncthreads();

    const uint64_t *lfilt = ad.has_filter ? ad.filter_bits : nullptr;
    const GaggDeviceCol &col = ad.val_col;
    const bool single_g = (num_groups == 1u);
    uint32_t local_valid = 0u;
    uint32_t local_unique = 0u;
    uint32_t local_ge2 = 0u;

    for (uint32_t idx = tid; idx < kNdvSampleRows; idx += kBlockThreads) {
        const uint64_t i = static_cast<uint64_t>(idx) * step;
        if (i >= num_rows) break;
        const uint32_t gid =
            single_g ? 0u : (d_row_gids_or_null ? StreamLoadU32(&d_row_gids_or_null[i]) : 0u);
        if (!single_g) {
            if (gid >= num_groups) continue;
        } else if (d_row_gids_or_null != nullptr) {
            if (StreamLoadU32(&d_row_gids_or_null[i]) == kInvalidGroupId) continue;
        }
        const uint32_t r =
            d_row_ids_or_null ? StreamLoadU32(&d_row_ids_or_null[i]) : static_cast<uint32_t>(i);
        if (!RowPassesFilter(global_filter, lfilt, r)) continue;
        if (!ColRowValidFixed(col, r)) continue;

        ++local_valid;
        const uint64_t val_ord = EncodeTotalOrderKey64Fixed(col, r);
        uint64_t h64 = single_g
                           ? SplitMix64(val_ord)
                           : CombineHash64(SplitMix64(static_cast<uint64_t>(gid)),
                                           SplitMix64(val_ord));
        if (h64 == 0ULL) h64 = 1ULL;
        uint32_t tag = (static_cast<uint32_t>(h64 >> 33u) << 1u);
        if (tag == 0u) tag = 2u;

        uint32_t sl = static_cast<uint32_t>(h64) & kNdvSmemMask;
        bool placed = false;
        for (uint32_t probe = 0u; probe < 32u; ++probe) {
            uint32_t cur = atomicOr(&s_ht[sl], 0u);
            if (cur == 0u) {
                const uint32_t prev = atomicCAS(&s_ht[sl], 0u, tag);
                if (prev == 0u) {
                    ++local_unique;
                    placed = true;
                    break;
                }
                cur = prev;
            }
            if ((cur & ~1u) == tag) {
                if ((cur & 1u) == 0u) {
                    const uint32_t prev = atomicOr(&s_ht[sl], 1u);
                    if ((prev & 1u) == 0u) ++local_ge2;
                }
                placed = true;
                break;
            }
            sl = (sl + 1u) & kNdvSmemMask;
        }
        if (!placed) {
            atomicOr(&s_stats[3], 1u);
            break;
        }
    }
    __syncthreads();
    if (local_valid != 0u) atomicAdd(&s_stats[0], local_valid);
    if (local_unique != 0u) atomicAdd(&s_stats[1], local_unique);
    if (local_ge2 != 0u) atomicAdd(&s_stats[2], local_ge2);
    __syncthreads();
    if (tid < 4u) d_stats_out[tid] = s_stats[tid];
}

template <int kMode, bool kSingleGroup>
__launch_bounds__(256, 4)
__global__ void FastDistBatchDedupKernel(
    GaggDeviceCol col, const uint64_t *d_part_k0, const uint64_t *d_part_k1,
    const uint32_t *d_part_gid, const uint32_t *d_part_row, const uint32_t *d_part_off,
    const uint32_t *d_part_ids, uint32_t part_id_base, uint32_t num_groups, uint8_t has_ld_canon,
    uint32_t sub_mask, uint32_t sub_id, uint64_t *d_batch_main, uint64_t *d_batch_v0,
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
    const uint32_t p = (d_part_ids != nullptr) ? d_part_ids[part_id_base + b] : (part_id_base + b);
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

    const uint8_t has_k1_val = (kMode == 2 || (kMode == 3 && d_part_k1 != nullptr)) ? 1u : 0u;
    const uint64_t base_off = static_cast<uint64_t>(b) * part_ht_cap;
    uint64_t *d_main = d_batch_main + base_off;
    uint64_t *d_v0 = (kMode != 0) ? (d_batch_v0 + base_off) : nullptr;
    uint64_t *d_v1 = (has_k1_val != 0u && d_batch_v1 != nullptr) ? (d_batch_v1 + base_off) : nullptr;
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
        const uint64_t k1 = (has_k1_val != 0u) ? StreamLoadU64(&d_part_k1[gi]) : 0ULL;
        const uint32_t gid =
            kSingleGroup ? 0u
                         : ((kMode == 0) ? static_cast<uint32_t>(k0 >> 32u)
                                         : StreamLoadU32(&d_part_gid[gi]));
        const uint32_t r = (kMode == 3) ? StreamLoadU32(&d_part_row[gi]) : 0u;

        if (has_prev && k0 == prev_k0 && (kSingleGroup || kMode == 0 || gid == prev_gid)) {
            if constexpr (kMode < 2) continue;
            else if constexpr (kMode == 2) { if (k1 == prev_k1) continue; }
            else if (FastDistMode3Equal(col, has_ld_canon, has_k1_val, prev_k1, k1, prev_row, r)) continue;
        }
        has_prev = true;
        prev_k0 = k0;
        prev_k1 = k1;
        prev_gid = gid;
        prev_row = r;

        if constexpr (kMode == 0) {
            const uint64_t h64 = SplitMix64(k0);
            if (sub_mask != 0u && (static_cast<uint32_t>(h64 >> 36u) & sub_mask) != sub_id) {
                continue;
            }
            if (k0 == kEmptyInlineKey) {
                if (*reinterpret_cast<const volatile uint32_t *>(&d_batch_sent[b]) == 0u) {
                    if (atomicCAS(&d_batch_sent[b], 0u, 1u) == 0u) emit_unique(gid);
                }
                continue;
            }
            uint64_t sl = h64 & cap_mask;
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
            if (sub_mask != 0u && (static_cast<uint32_t>(h64 >> 36u) & sub_mask) != sub_id) {
                continue;
            }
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
                        if (d_v1 != nullptr) d_v1[sl] = k1;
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
                                const uint64_t sv1 =
                                    (d_v1 != nullptr)
                                        ? *reinterpret_cast<const volatile uint64_t *>(&d_v1[sl])
                                        : 0ULL;
                                const uint32_t srow =
                                    kSingleGroup
                                        ? clow
                                        : *reinterpret_cast<const volatile uint32_t *>(&d_srow[sl]);
                                if (FastDistMode3Equal(col, has_ld_canon, has_k1_val, sv1, k1, srow,
                                                       r)) {
                                    ok = true;
                                    break;
                                }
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
                            if ((kSingleGroup || d_part_gid[cgi] == gid) && d_part_k0[cgi] == k0) {
                                const uint64_t ck1 = (has_k1_val != 0u) ? d_part_k1[cgi] : 0ULL;
                                if (FastDistMode3Equal(col, has_ld_canon, has_k1_val, ck1, k1,
                                                       d_part_row[cgi], r)) {
                                    ok = true;
                                    break;
                                }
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

bool SampleFixed64DistinctNdv(hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &agg,
                              const uint64_t *d_global_filter, const uint32_t *d_row_ids_or_null,
                              const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                              uint64_t num_groups, ScratchBudgetTracker &tracker,
                              Fixed64NdvSampleResult &out) {
    out = Fixed64NdvSampleResult{};
    if (num_rows < 16384ULL || num_groups == 0ULL || num_groups > kInvalidGroupId) return false;
    DeviceBuf d_stats;
    StreamSyncGuard sample_guard;
    if (!d_stats.Alloc(sizeof(uint32_t) * 4u, &tracker)) return false;
    sample_guard.Arm(stream);
    uint64_t step = num_rows / 16384ULL;
    if (step > 1ULL && (step & 1ULL) == 0ULL) --step;
    if (step == 0ULL) step = 1ULL;
    SampleFixed64DistinctNdvKernel<<<1u, kBlockThreads, 0, stream>>>(
        agg, d_global_filter, d_row_ids_or_null, d_row_gids_or_null, num_rows,
        static_cast<uint32_t>(num_groups), step, d_stats.As<uint32_t>());
    uint32_t h_st[4] = {0u, 0u, 0u, 0u};
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, d_stats.ptr, sizeof(h_st), hipMemcpyDeviceToHost, stream)) ||
        !FastDistSyncStream(stream)) {
        return false;
    }
    sample_guard.Disarm();
    std::memcpy(h_st, h_meta, sizeof(h_st));
    out.valid_count = h_st[0];
    out.unique_count = h_st[1];
    out.ge2_count = h_st[2];
    out.saturated = h_st[3];
    if (out.saturated != 0u) {
        out.est_ndv = num_rows;
        return true;
    }
    if (out.valid_count == 0u || out.unique_count == 0u) {
        out.est_ndv = 0ULL;
        return true;
    }
    const uint64_t s_valid = out.valid_count;
    const uint64_t s_dist = out.unique_count;
    const uint64_t s_ge2 = out.ge2_count;
    const uint64_t singletons = (s_dist > s_ge2) ? (s_dist - s_ge2) : 0ULL;
    if (singletons == 0ULL) {
        out.est_ndv = s_dist;
    } else if (s_ge2 == 0ULL) {
        out.est_ndv = num_rows;
    } else {
        const uint64_t chao_add = (singletons * singletons) / (2ULL * s_ge2);
        uint64_t est = (chao_add > num_rows - s_dist) ? num_rows : (s_dist + chao_add);
        if (singletons * 4ULL > s_valid) {
            const double gt_lin =
                static_cast<double>(s_dist) *
                (static_cast<double>(num_rows) / static_cast<double>(s_valid)) *
                (static_cast<double>(singletons) / static_cast<double>(s_dist)) * 0.5;
            const uint64_t gt_est =
                static_cast<uint64_t>(std::min<double>(static_cast<double>(num_rows), gt_lin));
            if (gt_est > est) est = gt_est;
        }
        out.est_ndv = std::min<uint64_t>(num_rows, std::max<uint64_t>(s_dist, est));
    }
    return true;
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
    const bool is_single_unique_df =
        (col.is_flex_varchar == 1u && col.d_flex != nullptr && ad.host_vnative != nullptr &&
         ad.host_vnative->num_segs == 1u && ad.host_vnative->h_segs.size() == 1u &&
         ad.host_vnative->h_segs[0].encoding == TENZZA_VNATIVE_SEG_DICT_FSST);
    int mode = -1;
    if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) {
        mode = 0;
    } else if (col.is_flex_varchar == 2u || is_single_unique_df) {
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
    const uint64_t l2_target = prof.L2PartitionTargetBytes();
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
            const bool is_dict_seg =
                (seg.encoding == TENZZA_VNATIVE_SEG_LOCAL_DICT) ||
                (seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST &&
                 (seg.has_symtable == 0u ||
                  (vn->d_fsst_syms != nullptr && vn->d_fsst_slens != nullptr)));
            if (is_dict_seg) {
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
                    alignas(64) uint8_t ld_canon_meta[1024];
                    bool canon_ok = false;
                    const int32_t crc = RunLdPartitionedDedupCanon(
                        stream, ld_canon_meta, ad, tenzza::storage::internal::MakeVNativeColView(*vn),
                        d_ld_prefix_buf.As<uint32_t>(), vn->num_segs, static_cast<uint32_t>(total_ld),
                        num_rows, (scratch_cap > can_b) ? (scratch_cap - can_b) : 0ULL,
                        d_ld_ctrl_buf.As<uint32_t>(), d_ld_canon_buf.As<uint64_t>(), tracker, canon_ok);
                    if (crc != TENZZA_AGG_OK) {
                        (void)hipStreamSynchronize(stream);
                        return crc;
                    }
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

    const bool use_mode3_k1 = (mode == 3 && has_ld_canon != 0u);
    const bool has_k1 = (mode == 2 || use_mode3_k1);
    const bool has_gid = (!single_g && mode != 0);
    const bool has_row = (mode == 3);
    const uint64_t item_bytes =
        sizeof(uint64_t) + (has_k1 ? sizeof(uint64_t) : 0ULL) +
        (has_gid ? sizeof(uint32_t) : 0ULL) + (has_row ? sizeof(uint32_t) : 0ULL);
    const uint64_t slot_bytes =
        (mode == 0)
            ? sizeof(uint64_t)
            : ((mode == 1)
                   ? (2ULL * sizeof(uint64_t))
                   : ((mode == 2)
                          ? (3ULL * sizeof(uint64_t))
                          : ((use_mode3_k1 ? 3ULL : 2ULL) * sizeof(uint64_t) +
                             (single_g ? 0ULL : sizeof(uint32_t)))));

    // Choose super-pass count S (1 on normal VRAM; 2..16 under tight VRAM budget).
    // For Mode-3 general VARCHAR (without LocalDict canon table), reserve d_cache_k0 (8 B/row)
    // when budget permits so histogram & scatter across all super-passes perform ZERO redundant
    // FSST/string decodes.
    const uint64_t k0_cache_bytes = num_rows * sizeof(uint64_t);
    bool want_k0_cache =
        (mode == 3 && !use_mode3_k1 &&
         k0_cache_bytes + (64ULL << 20) <= (scratch_cap * 2ULL) / 3ULL &&
         (tracker.budget_bytes == 0ULL || tracker.CanReserve(k0_cache_bytes + (32ULL << 20))));
    uint64_t work_scratch_cap =
        want_k0_cache ? ((scratch_cap > k0_cache_bytes) ? (scratch_cap - k0_cache_bytes) : 0ULL)
                      : scratch_cap;
    auto compute_num_super = [&](uint64_t cap_b) -> uint32_t {
        uint32_t ns = 1u;
        while (ns < 16u &&
               ((num_rows + ns - 1ULL) / ns) * item_bytes + (32ULL << 20) > (cap_b * 3ULL) / 4ULL) {
            ns <<= 1u;
        }
        return ns;
    };
    uint32_t num_super = compute_num_super(work_scratch_cap);
    uint64_t est_super_rows = (num_rows + num_super - 1ULL) / num_super;
    if (want_k0_cache && (est_super_rows * item_bytes + (8ULL << 20) > work_scratch_cap ||
                          (tracker.budget_bytes > 0ULL &&
                           !tracker.CanReserve(k0_cache_bytes + est_super_rows * item_bytes +
                                               (8ULL << 20))))) {
        want_k0_cache = false;
        work_scratch_cap = scratch_cap;
        num_super = compute_num_super(work_scratch_cap);
        est_super_rows = (num_rows + num_super - 1ULL) / num_super;
    }
    if (est_super_rows * item_bytes + (8ULL << 20) > work_scratch_cap ||
        (tracker.budget_bytes > 0ULL &&
         !tracker.CanReserve((want_k0_cache ? k0_cache_bytes : 0ULL) +
                             est_super_rows * item_bytes + (8ULL << 20)))) {
        return TENZZA_AGG_OK;
    }

    DeviceBuf d_cache_k0;
    StreamSyncGuard cache_sync_guard;
    bool use_k0_cache = false;
    if (want_k0_cache && d_cache_k0.Alloc(static_cast<size_t>(k0_cache_bytes), &tracker)) {
        cache_sync_guard.Arm(stream);
        const uint32_t pre_blocks = std::min<uint32_t>(
            kFastDistMaxHistBlocks,
            std::min<uint32_t>(sm_cnt * 8u, std::max<uint32_t>(1u, GridBlocksFor(num_rows))));
        if (single_g) {
            FastDistMode3PrehashKernel<true><<<pre_blocks, kBlockThreads, 0, stream>>>(
                ad, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows, 1u,
                d_cache_k0.As<uint64_t>());
        } else {
            FastDistMode3PrehashKernel<false><<<pre_blocks, kBlockThreads, 0, stream>>>(
                ad, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows,
                static_cast<uint32_t>(num_groups), d_cache_k0.As<uint64_t>());
        }
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        use_k0_cache = true;
    } else if (want_k0_cache) {
        work_scratch_cap = scratch_cap;
        num_super = compute_num_super(work_scratch_cap);
        est_super_rows = (num_rows + num_super - 1ULL) / num_super;
    }

    // Choose dynamic partition count P in [16..512] so each partition's 2x exact HT fits inside
    // l2_target / 2, enabling batch_cnt >= 2..8 concurrent L2-resident partitions per batch!
    uint32_t num_parts = kFastDistMinParts;
    const uint32_t max_parts_for_n =
        (est_super_rows >= 8000000ULL) ? kFastDistMaxParts
                                       : ((est_super_rows >= 1000000ULL) ? 256u : 128u);
    while (num_parts < max_parts_for_n) {
        const uint64_t est_np =
            std::max<uint64_t>(128ULL, (est_super_rows + num_parts - 1ULL) / num_parts);
        const uint64_t est_cap = NextPow2(est_np * 2ULL);
        if (est_cap * slot_bytes <= std::max<uint64_t>(l2_target / 2ULL, 1ULL << 20)) break;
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
    DeviceBuf d_part_ids;
    DeviceBuf d_overflow;
    if (!d_part_off.Alloc((num_parts + 1u) * sizeof(uint32_t), &tracker) ||
        !d_part_ids.Alloc(num_parts * sizeof(uint32_t), &tracker) ||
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
        if (use_k0_cache) {
            if (single_g) {
                FastDistHistogramCachedMode3Kernel<true><<<hist_blocks, kBlockThreads, 0, stream>>>(
                    d_cache_k0.As<uint64_t>(), d_row_gids, num_rows, num_parts, super_mask,
                    super_id, d_hist);
            } else {
                FastDistHistogramCachedMode3Kernel<false>
                    <<<hist_blocks, kBlockThreads, 0, stream>>>(
                        d_cache_k0.As<uint64_t>(), d_row_gids, num_rows, num_parts, super_mask,
                        super_id, d_hist);
            }
            return;
        }
        dispatch_ms([&](auto mt, auto st) {
            FastDistHistogramKernel<decltype(mt)::value, decltype(st)::value>
                <<<hist_blocks, kBlockThreads, 0, stream>>>(
                    ad, d_global_filter, d_row_ids_or_null, d_row_gids, d_ld_pfx_ptr, d_ld_can_ptr,
                    num_rows, static_cast<uint32_t>(num_groups), num_parts, super_mask, super_id, d_hist);
        });
    };
    auto dispatch_scatter = [&](uint32_t super_mask, uint32_t super_id, const uint32_t *d_boff,
                                uint64_t *pk0, uint64_t *pk1, uint32_t *pgid, uint32_t *prow) {
        if (use_k0_cache) {
            if (single_g) {
                FastDistScatterCachedMode3Kernel<true><<<hist_blocks, kBlockThreads, 0, stream>>>(
                    d_cache_k0.As<uint64_t>(), d_row_ids_or_null, d_row_gids, num_rows, num_parts,
                    super_mask, super_id, d_boff, pk0, pgid, prow);
            } else {
                FastDistScatterCachedMode3Kernel<false><<<hist_blocks, kBlockThreads, 0, stream>>>(
                    d_cache_k0.As<uint64_t>(), d_row_ids_or_null, d_row_gids, num_rows, num_parts,
                    super_mask, super_id, d_boff, pk0, pgid, prow);
            }
            return;
        }
        dispatch_ms([&](auto mt, auto st) {
            FastDistScatterKernel<decltype(mt)::value, decltype(st)::value>
                <<<hist_blocks, kBlockThreads, 0, stream>>>(
                    ad, d_global_filter, d_row_ids_or_null, d_row_gids, d_ld_pfx_ptr, d_ld_can_ptr,
                    num_rows, static_cast<uint32_t>(num_groups), num_parts, super_mask, super_id,
                    d_boff, pk0, pk1, pgid, prow);
        });
    };
    auto dispatch_dedup = [&](dim3 bgrid, const uint64_t *pk0, const uint64_t *pk1,
                              const uint32_t *pgid, const uint32_t *prow,
                              const uint32_t *pids_ptr, uint32_t pid_base, uint32_t sub_mask,
                              uint32_t sub_id, uint64_t *bmain, uint64_t *bv0, uint64_t *bv1,
                              uint32_t *bsrow, uint32_t *bsent, uint64_t part_ht_cap,
                              uint64_t max_probe, uint64_t *counts_dst) {
        dispatch_ms([&](auto mt, auto st) {
            FastDistBatchDedupKernel<decltype(mt)::value, decltype(st)::value>
                <<<bgrid, kBlockThreads, 0, stream>>>(
                    col, pk0, pk1, pgid, prow, d_part_off.As<uint32_t>(), pids_ptr, pid_base,
                    static_cast<uint32_t>(num_groups), has_ld_canon, sub_mask, sub_id, bmain, bv0,
                    bv1, bsrow, bsent, part_ht_cap, max_probe, counts_dst,
                    d_overflow.As<uint32_t>());
        });
    };

    std::vector<uint32_t> h_part_off(num_parts + 1u, 0u);
    std::vector<uint32_t> normal_parts;
    std::vector<uint32_t> skewed_parts;
    normal_parts.reserve(num_parts);
    skewed_parts.reserve(num_parts);
    DeviceBuf d_retry_counts;
    const uint32_t super_mask = num_super - 1u;

    for (uint32_t super_id = 0u; super_id < num_super; ++super_id) {
        DeviceBuf d_part_k0;
        DeviceBuf d_part_k1;
        DeviceBuf d_part_gid;
        DeviceBuf d_part_row;
        StreamSyncGuard super_guard;
        uint32_t total_passing = 0u;
        {
            DeviceBuf d_hist;
            DeviceBuf d_boff;
            DeviceBuf d_scan_tmp;
            StreamSyncGuard hist_guard;
            if (!d_hist.Alloc((hist_len + 1u) * sizeof(uint32_t), &tracker) ||
                !d_boff.Alloc((hist_len + 1u) * sizeof(uint32_t), &tracker) ||
                !d_scan_tmp.Alloc(std::max<size_t>(kScratchAlign, scan_tmp), &tracker)) {
                (void)hipMemsetAsync(d_counts_out, 0,
                                     static_cast<size_t>(num_groups) * sizeof(uint64_t), stream);
                return TENZZA_AGG_OK;
            }
            hist_guard.Arm(stream);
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
                HipFail(hipMemcpyAsync(h_part_off.data(), d_part_off.ptr, poff_bytes,
                                       hipMemcpyDeviceToHost, stream)) ||
                !FastDistSyncStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            hist_guard.Disarm();
            total_passing = h_part_off[num_parts];
            if (total_passing == 0u) {
                if (use_k0_cache && super_id + 1u == num_super) {
                    d_cache_k0.Reset();
                    use_k0_cache = false;
                }
                continue;
            }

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
            hist_guard.Arm(stream);
            super_guard.Arm(stream);
            dispatch_scatter(super_mask, super_id, d_boff.As<uint32_t>(), d_part_k0.As<uint64_t>(),
                             has_k1 ? d_part_k1.As<uint64_t>() : nullptr,
                             has_gid ? d_part_gid.As<uint32_t>() : nullptr,
                             has_row ? d_part_row.As<uint32_t>() : nullptr);
            if (HipFail(hipGetLastError()) || !FastDistSyncStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            hist_guard.Disarm();
        }
        // Release d_cache_k0 immediately after the final super-pass scatter to minimize peak VRAM.
        if (use_k0_cache && super_id + 1u == num_super) {
            d_cache_k0.Reset();
            use_k0_cache = false;
        }

        // Compute exact per-partition capacities directly from h_part_off (eliminates avg_np/2
        // under-sizing overflows and separates rare heavily skewed partitions from L2 batches).
        uint64_t rem_budget = scratch_cap / 2ULL;
        if (tracker.budget_bytes > 0ULL) {
            const uint64_t tr_rem = (tracker.budget_bytes > tracker.current_bytes)
                                        ? (tracker.budget_bytes - tracker.current_bytes)
                                        : 0ULL;
            rem_budget = std::min<uint64_t>(rem_budget, tr_rem);
        }
        uint64_t max_single_ht_cap = 256ULL;
        const uint64_t max_single_ws =
            std::min<uint64_t>(rem_budget, std::max<uint64_t>(l2_target * 2ULL, 64ULL << 20));
        while ((max_single_ht_cap << 1u) * slot_bytes <= max_single_ws &&
               max_single_ht_cap < (1ULL << 25u)) {
            max_single_ht_cap <<= 1u;
        }
        uint64_t normal_cap_limit = 256ULL;
        const uint64_t normal_ws_lim =
            std::min<uint64_t>(max_single_ws, std::max<uint64_t>(l2_target, 16ULL << 20));
        while ((normal_cap_limit << 1u) * slot_bytes <= normal_ws_lim &&
               normal_cap_limit < max_single_ht_cap) {
            normal_cap_limit <<= 1u;
        }

        normal_parts.clear();
        skewed_parts.clear();
        uint32_t normal_max_np = 0u;
        for (uint32_t p = 0u; p < num_parts; ++p) {
            const uint32_t np = h_part_off[p + 1u] - h_part_off[p];
            if (np == 0u) continue;
            const uint64_t need_cap =
                NextPow2(std::max<uint64_t>(64ULL, static_cast<uint64_t>(np) * 2ULL));
            if (need_cap <= normal_cap_limit) {
                normal_parts.push_back(p);
                if (np > normal_max_np) normal_max_np = np;
            } else {
                skewed_parts.push_back(p);
            }
        }

        // 1. Batched L2-resident dedup for all normal partitions: part_ht_cap >= 2 * np
        // mathematically guarantees load factor <= 0.50 and ZERO overflows on Attempt 0.
        if (!normal_parts.empty()) {
            const uint64_t part_ht_cap =
                NextPow2(std::max<uint64_t>(64ULL, static_cast<uint64_t>(normal_max_np) * 2ULL));
            const uint64_t per_part_ws = part_ht_cap * slot_bytes;
            if (per_part_ws > rem_budget) {
                (void)hipMemsetAsync(d_counts_out, 0,
                                     static_cast<size_t>(num_groups) * sizeof(uint64_t), stream);
                return TENZZA_AGG_OK;
            }
            const uint32_t num_norm = static_cast<uint32_t>(normal_parts.size());
            uint32_t batch_cnt = 1u;
            while ((batch_cnt << 1u) <= num_norm &&
                   static_cast<uint64_t>(batch_cnt << 1u) * per_part_ws <= l2_target) {
                batch_cnt <<= 1u;
            }
            while (batch_cnt > 1u &&
                   (static_cast<uint64_t>(batch_cnt) * per_part_ws > rem_budget ||
                    (tracker.budget_bytes > 0ULL &&
                     !tracker.CanReserve(static_cast<uint64_t>(batch_cnt) * per_part_ws + 4096ULL)))) {
                batch_cnt >>= 1u;
            }
            const uint64_t total_slots = static_cast<uint64_t>(batch_cnt) * part_ht_cap;
            DeviceBuf d_bmain, d_bv0, d_bv1, d_bsrow, d_bsent;
            StreamSyncGuard norm_guard;
            if (!d_bmain.Alloc(static_cast<size_t>(total_slots) * sizeof(uint64_t), &tracker) ||
                (mode != 0 &&
                 !d_bv0.Alloc(static_cast<size_t>(total_slots) * sizeof(uint64_t), &tracker)) ||
                (has_k1 &&
                 !d_bv1.Alloc(static_cast<size_t>(total_slots) * sizeof(uint64_t), &tracker)) ||
                (mode == 3 && !single_g &&
                 !d_bsrow.Alloc(static_cast<size_t>(total_slots) * sizeof(uint32_t), &tracker)) ||
                (mode == 0 &&
                 !d_bsent.Alloc(static_cast<size_t>(batch_cnt) * sizeof(uint32_t), &tracker))) {
                (void)hipMemsetAsync(d_counts_out, 0,
                                     static_cast<size_t>(num_groups) * sizeof(uint64_t), stream);
                return TENZZA_AGG_OK;
            }
            norm_guard.Arm(stream);
            if (!StageH2DAsync(d_part_ids.ptr, normal_parts.data(),
                               static_cast<size_t>(num_norm) * sizeof(uint32_t), stream) ||
                HipFail(hipMemsetAsync(d_overflow.ptr, 0, sizeof(uint32_t), stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            const uint32_t blocks_per_part = std::max<uint32_t>(
                1u, std::min<uint32_t>(
                        (sm_cnt * 4u + batch_cnt - 1u) / batch_cnt,
                        std::max<uint32_t>(1u, GridBlocksFor(std::max<uint32_t>(1u, normal_max_np)))));
            for (uint32_t b_start = 0u; b_start < num_norm; b_start += batch_cnt) {
                const uint32_t cur_b = std::min<uint32_t>(batch_cnt, num_norm - b_start);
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
                               has_row ? d_part_row.As<uint32_t>() : nullptr,
                               d_part_ids.As<uint32_t>(), b_start, 0u, 0u,
                               d_bmain.As<uint64_t>(), d_bv0.ptr ? d_bv0.As<uint64_t>() : nullptr,
                               d_bv1.ptr ? d_bv1.As<uint64_t>() : nullptr,
                               d_bsrow.ptr ? d_bsrow.As<uint32_t>() : nullptr,
                               d_bsent.ptr ? d_bsent.As<uint32_t>() : nullptr, part_ht_cap,
                               part_ht_cap, d_counts_out);
                if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            uint32_t ovf = 0u;
            if (HipFail(hipMemcpyAsync(h_meta, d_overflow.ptr, sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                !FastDistSyncStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            norm_guard.Disarm();
            std::memcpy(&ovf, h_meta, sizeof(uint32_t));
            if (ovf != 0u) {
                (void)hipMemsetAsync(d_counts_out, 0,
                                     static_cast<size_t>(num_groups) * sizeof(uint64_t), stream);
                return TENZZA_AGG_OK;
            }
        }

        // 2. Oversized skewed partitions: exact single-partition HT or multi-pass sub-splitting
        // via independent hash bits into d_retry_counts (never aborts on num_super > 1!).
        for (const uint32_t sp : skewed_parts) {
            const uint32_t np = h_part_off[sp + 1u] - h_part_off[sp];
            const uint64_t exact_cap =
                NextPow2(std::max<uint64_t>(64ULL, static_cast<uint64_t>(np) * 2ULL));
            const uint64_t skew_cap = std::min<uint64_t>(exact_cap, max_single_ht_cap);
            const bool guaranteed_fit = (skew_cap >= exact_cap);
            DeviceBuf d_bmain, d_bv0, d_bv1, d_bsrow, d_bsent;
            StreamSyncGuard skew_guard;
            if (!d_bmain.Alloc(static_cast<size_t>(skew_cap) * sizeof(uint64_t), &tracker) ||
                (mode != 0 &&
                 !d_bv0.Alloc(static_cast<size_t>(skew_cap) * sizeof(uint64_t), &tracker)) ||
                (has_k1 &&
                 !d_bv1.Alloc(static_cast<size_t>(skew_cap) * sizeof(uint64_t), &tracker)) ||
                (mode == 3 && !single_g &&
                 !d_bsrow.Alloc(static_cast<size_t>(skew_cap) * sizeof(uint32_t), &tracker)) ||
                (mode == 0 && !d_bsent.Alloc(sizeof(uint32_t), &tracker))) {
                (void)hipMemsetAsync(d_counts_out, 0,
                                     static_cast<size_t>(num_groups) * sizeof(uint64_t), stream);
                return TENZZA_AGG_OK;
            }
            skew_guard.Arm(stream);
            if (!guaranteed_fit && !d_retry_counts.ptr) {
                if (!d_retry_counts.Alloc(static_cast<size_t>(num_groups) * sizeof(uint64_t),
                                          &tracker)) {
                    (void)hipMemsetAsync(d_counts_out, 0,
                                         static_cast<size_t>(num_groups) * sizeof(uint64_t),
                                         stream);
                    return TENZZA_AGG_OK;
                }
            }
            const uint32_t sblocks = std::max<uint32_t>(
                1u, std::min<uint32_t>(sm_cnt * 8u, std::max<uint32_t>(1u, GridBlocksFor(np))));
            bool skew_ok = false;
            const uint32_t max_sub_cnt = guaranteed_fit ? 1u : 64u;
            for (uint32_t sub_cnt = 1u; sub_cnt <= max_sub_cnt; sub_cnt <<= 1u) {
                uint64_t *target_counts = guaranteed_fit ? d_counts_out : d_retry_counts.As<uint64_t>();
                if (!guaranteed_fit &&
                    HipFail(hipMemsetAsync(target_counts, 0,
                                           static_cast<size_t>(num_groups) * sizeof(uint64_t),
                                           stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                const uint32_t sub_mask = sub_cnt - 1u;
                const uint64_t max_probe =
                    guaranteed_fit ? skew_cap : std::min<uint64_t>(skew_cap, 512ULL);
                bool all_subs_ok = true;
                for (uint32_t sub_id = 0u; sub_id < sub_cnt; ++sub_id) {
                    if (HipFail(hipMemsetAsync(d_overflow.ptr, 0, sizeof(uint32_t), stream)) ||
                        HipFail(hipMemsetAsync(d_bmain.ptr, 0xFF,
                                               static_cast<size_t>(skew_cap) * sizeof(uint64_t),
                                               stream)) ||
                        (mode == 0 &&
                         HipFail(hipMemsetAsync(d_bsent.ptr, 0, sizeof(uint32_t), stream)))) {
                        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    }
                    const dim3 bgrid(sblocks, 1u, 1u);
                    dispatch_dedup(bgrid, d_part_k0.As<uint64_t>(),
                                   has_k1 ? d_part_k1.As<uint64_t>() : nullptr,
                                   has_gid ? d_part_gid.As<uint32_t>() : nullptr,
                                   has_row ? d_part_row.As<uint32_t>() : nullptr, nullptr, sp,
                                   sub_mask, sub_id, d_bmain.As<uint64_t>(),
                                   d_bv0.ptr ? d_bv0.As<uint64_t>() : nullptr,
                                   d_bv1.ptr ? d_bv1.As<uint64_t>() : nullptr,
                                   d_bsrow.ptr ? d_bsrow.As<uint32_t>() : nullptr,
                                   d_bsent.ptr ? d_bsent.As<uint32_t>() : nullptr, skew_cap,
                                   max_probe, target_counts);
                    uint32_t ovf = 0u;
                    if (HipFail(hipGetLastError()) ||
                        HipFail(hipMemcpyAsync(h_meta, d_overflow.ptr, sizeof(uint32_t),
                                               hipMemcpyDeviceToHost, stream)) ||
                        !FastDistSyncStream(stream)) {
                        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    }
                    std::memcpy(&ovf, h_meta, sizeof(uint32_t));
                    if (ovf != 0u) {
                        all_subs_ok = false;
                        break;
                    }
                }
                if (all_subs_ok) {
                    if (!guaranteed_fit) {
                        const uint32_t agrid = std::max<uint32_t>(1u, GridBlocksFor(num_groups));
                        FastDistAddCountsU64Kernel<<<agrid, kBlockThreads, 0, stream>>>(
                            d_retry_counts.As<uint64_t>(), num_groups, d_counts_out);
                        if (HipFail(hipGetLastError()) || !FastDistSyncStream(stream)) {
                            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                        }
                    }
                    skew_ok = true;
                    break;
                }
            }
            skew_guard.Disarm();
            if (!skew_ok) {
                (void)hipMemsetAsync(d_counts_out, 0,
                                     static_cast<size_t>(num_groups) * sizeof(uint64_t), stream);
                return TENZZA_AGG_OK;
            }
        }
        super_guard.Disarm();
    }

    cache_sync_guard.Disarm();
    done_out = true;
    return TENZZA_AGG_OK;
}


} // namespace tenzza::agg
