// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch Multi-Variant GPU Grouped Aggregation Engine:
//   - Variant A4 (A4_GLOBAL_HASH): Lock-free 64-bit open-addressing multi-key hash table
//   - A2 -> A4 Zero-Rescan Mid-Scan Spill Resume (RunA4FromSpill)
//   - Variant A5 (A5_RADIX_PARTITIONED): Bounded-VRAM streaming tile Radix-partitioned GroupBy
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe, zero spin-locks).

#include "kernels/grouped_agg/grouped_agg_internal.hpp"

namespace tqex_gagg {

struct WelfordMergeOp {
    __host__ __device__ inline WelfordState operator()(const WelfordState &a,
                                                       const WelfordState &b) const {
        return WelfordMerge(a, b);
    }
};

namespace {

inline bool SyncStream(hipStream_t stream) {
    return !HipFail(hipStreamSynchronize(stream));
}

inline bool SyncAndReset(hipStream_t stream, DeviceBuf &buf) {
    if (!buf.ptr) return true;
    if (!SyncStream(stream)) return false;
    buf.Reset();
    return true;
}

// ---------------------------------------------------------------------------
// Lock-Free Multi-Key Hash Table Kernels (Single 64-bit Atomic CAS Protocol)
// ---------------------------------------------------------------------------

__device__ inline uint32_t ProbeOrInsertKeySlot(const GaggKeySet &keys, uint32_t row, uint64_t h64,
                                                uint64_t *d_entries, uint64_t cap_mask,
                                                uint64_t max_probe) {
    const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
    const uint64_t desired = (static_cast<uint64_t>(tag) << 32u) | static_cast<uint64_t>(row);
    for (uint64_t step = 0ULL; step < max_probe; ++step) {
        const uint64_t sl = (h64 + step) & cap_mask;
        uint64_t cur = AtomicLoadU64(&d_entries[sl]);
        if (cur == kEmptyEntryU64) {
            const uint64_t prev = AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired);
            if (prev == kEmptyEntryU64) return static_cast<uint32_t>(sl);
            cur = prev;
        }
        const uint32_t ctag = static_cast<uint32_t>(cur >> 32u);
        const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
        if (ctag == tag && KeyTuplesEqual(keys, crow, row)) return static_cast<uint32_t>(sl);
    }
    return kEmptyRowId;
}

__device__ inline uint32_t ProbeKeySlotReadOnly(const GaggKeySet &keys, uint32_t row, uint64_t h64,
                                                const uint64_t *d_entries, uint64_t cap_mask) {
    const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
    for (uint64_t step = 0ULL; step <= cap_mask; ++step) {
        const uint64_t sl = (h64 + step) & cap_mask;
        const uint64_t cur = d_entries[sl];
        if (cur == kEmptyEntryU64) return kEmptyRowId;
        const uint32_t ctag = static_cast<uint32_t>(cur >> 32u);
        const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
        if (ctag == tag && KeyTuplesEqual(keys, crow, row)) return static_cast<uint32_t>(sl);
    }
    return kEmptyRowId;
}

__global__ void A4InsertRowsKernel(GaggKeySet keys, const uint64_t *global_filter,
                                   const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                   uint64_t *d_entries, uint64_t cap_mask, uint64_t max_probe,
                                   uint32_t *d_row_slots, uint32_t *d_need_grow) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) return;
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            d_row_slots[i] = kEmptyRowId;
            continue;
        }
        const uint64_t h64 = HashKeyTuple(keys, r);
        const uint32_t sl = ProbeOrInsertKeySlot(keys, r, h64, d_entries, cap_mask, max_probe);
        if (sl == kEmptyRowId) {
            atomicOr(d_need_grow, 1u);
            return;
        }
        d_row_slots[i] = sl;
    }
}

__global__ void A4CountOccupiedSlotsKernel(const uint64_t *d_entries, uint64_t cap,
                                           uint32_t *d_num_groups) {
    __shared__ uint32_t s_cnt[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t acc = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; sl < cap;
         sl += stride) {
        if (d_entries[sl] != kEmptyEntryU64) ++acc;
    }
    s_cnt[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0u) atomicAdd(d_num_groups, s_cnt[0]);
}

__global__ void A4CompactSlotsKernel(const uint64_t *d_entries, uint64_t cap, uint32_t *d_slot_gid,
                                     uint32_t *d_rep_rows, uint32_t *d_cursor) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; sl < cap;
         sl += stride) {
        const uint64_t ent = d_entries[sl];
        if (ent != kEmptyEntryU64) {
            const uint32_t g = atomicAdd(d_cursor, 1u);
            d_slot_gid[sl] = g;
            d_rep_rows[g] = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
        }
    }
}

__global__ void A4AggregateRowsKernel(GaggAggSet aggs, const uint32_t *d_row_ids_or_null,
                                      const uint32_t *d_row_slots, const uint32_t *d_slot_gid,
                                      uint64_t num_rows, AggSoaSet soa) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        const uint32_t sl = d_row_slots[i];
        if (sl == kEmptyRowId) continue;
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        const uint32_t gid = d_slot_gid[sl];
        AtomicAccumulateRowToSoa(aggs, soa, gid, r);
    }
}

__global__ void A4VariancePass2Kernel(GaggAggSet aggs, const uint32_t *d_row_ids_or_null,
                                      const uint32_t *d_row_slots, const uint32_t *d_slot_gid,
                                      uint64_t num_rows, AggSoaSet soa) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        const uint32_t sl = d_row_slots[i];
        if (sl == kEmptyRowId) continue;
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        const uint32_t gid = d_slot_gid[sl];
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            if (!IsVarOrStdOp(ad.agg_op)) continue;
            if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, r)) continue;
            if (!ColRowValid(ad.val_col, r)) continue;
            const AggSoaPtrs &p = soa.ptrs[a];
            const uint64_t cnt = p.u64_b[gid];
            if (cnt < 2ULL) continue;
            const double mean = p.f64_a[gid] / static_cast<double>(cnt);
            const double d = LoadNumericAsDouble(ad.val_col, r) - mean;
            AtomicAddF64(&p.f64_b[gid], d * d);
            AtomicAddF64(&p.f64_c[gid], d);
        }
    }
}

__global__ void MapSlotsToGidsKernel(const uint32_t *d_row_slots, const uint32_t *d_slot_gid,
                                     uint64_t num_rows, uint32_t *d_row_gids) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        const uint32_t sl = d_row_slots[i];
        d_row_gids[i] = (sl == kEmptyRowId) ? kInvalidGroupId : d_slot_gid[sl];
    }
}

// ---------------------------------------------------------------------------
// A2 -> A4 Zero-Rescan Mid-Scan Spill Kernels
// ---------------------------------------------------------------------------

__global__ void SpillInsertFlushedKernel(GaggKeySet keys, const FlushedSmemKey *d_flushed,
                                         uint64_t num_flushed, uint64_t *d_entries,
                                         uint64_t cap_mask, uint64_t max_probe,
                                         uint32_t *d_flushed_slots, uint32_t *d_need_grow) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t f = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; f < num_flushed;
         f += stride) {
        if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) return;
        const uint32_t r = d_flushed[f].owner_row;
        const uint64_t h64 = d_flushed[f].hash64;
        const uint32_t sl = ProbeOrInsertKeySlot(keys, r, h64, d_entries, cap_mask, max_probe);
        if (sl == kEmptyRowId) {
            atomicOr(d_need_grow, 1u);
            return;
        }
        d_flushed_slots[f] = sl;
    }
}

__global__ void SpillCollectUnclaimedRowsKernel(const uint64_t *global_filter, uint64_t row_count,
                                                const uint8_t *d_tile_done, uint32_t tile_rows,
                                                uint32_t *d_out_rows, uint32_t *d_out_cnt) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < row_count;
         r += stride) {
        if (d_tile_done[r / tile_rows] != 0u) continue; // Already aggregated in SMEM (ZERO rescan!)
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        const uint32_t pos = atomicAdd(d_out_cnt, 1u);
        d_out_rows[pos] = static_cast<uint32_t>(r);
    }
}

__global__ void SpillMergeFlushedPartialsKernel(GaggAggSet aggs,
                                                const GaggPartialAggState *d_flushed_aggs,
                                                const uint32_t *d_flushed_slots,
                                                const uint32_t *d_slot_gid, uint64_t num_flushed,
                                                AggSoaSet soa) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t f = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; f < num_flushed;
         f += stride) {
        const uint32_t sl = d_flushed_slots[f];
        if (sl == kEmptyRowId) continue;
        const uint32_t gid = d_slot_gid[sl];
        AtomicMergePartialToSoa(aggs, soa, gid,
                                d_flushed_aggs + static_cast<size_t>(f) * aggs.num_aggs);
    }
}

__global__ void SpillExtractFlushedWelfordKernel(const GaggPartialAggState *d_flushed_aggs,
                                                 const uint32_t *d_flushed_slots,
                                                 const uint32_t *d_slot_gid, uint64_t num_flushed,
                                                 uint32_t num_aggs, uint32_t agg_idx,
                                                 uint32_t *d_out_gids, uint32_t *d_out_fidx) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t f = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; f < num_flushed;
         f += stride) {
        const uint32_t sl = d_flushed_slots[f];
        d_out_gids[f] = (sl == kEmptyRowId) ? kInvalidGroupId : d_slot_gid[sl];
        d_out_fidx[f] = static_cast<uint32_t>(f);
        (void)d_flushed_aggs;
        (void)num_aggs;
        (void)agg_idx;
    }
}

__global__ void SpillGatherFlushedWelfordValsKernel(const GaggPartialAggState *d_flushed_aggs,
                                                    const uint32_t *d_sorted_fidx,
                                                    uint64_t num_flushed, uint32_t num_aggs,
                                                    uint32_t agg_idx, WelfordState *d_out_wf) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_flushed;
         i += stride) {
        const uint32_t f = d_sorted_fidx[i];
        const GaggPartialAggState &st = d_flushed_aggs[static_cast<size_t>(f) * num_aggs + agg_idx];
        d_out_wf[i] = WelfordState{st.u3, st.d0, st.d1};
    }
}

__global__ void SpillConvertCompensatedToWelfordKernel(uint64_t num_groups, AggSoaPtrs p,
                                                       WelfordState *d_wf_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < num_groups;
         g += stride) {
        const uint64_t cnt = p.u64_b[g];
        if (cnt == 0ULL) {
            d_wf_out[g] = WelfordState{0ULL, 0.0, 0.0};
        } else if (cnt == 1ULL) {
            d_wf_out[g] = WelfordState{1ULL, p.f64_a[g], 0.0};
        } else {
            const double mean = p.f64_a[g] / static_cast<double>(cnt);
            const double raw_m2 = p.f64_b[g];
            const double corr = p.f64_c[g];
            double m2 = IsFiniteF64(raw_m2) && IsFiniteF64(corr)
                            ? (raw_m2 - (corr * corr) / static_cast<double>(cnt))
                            : raw_m2;
            if (IsFiniteF64(m2) && m2 < 0.0) m2 = 0.0;
            d_wf_out[g] = WelfordState{cnt, mean, m2};
        }
    }
}

__global__ void SpillMergeReducedWelfordKernel(const uint32_t *d_unique_gids,
                                               const WelfordState *d_reduced_wf, uint64_t num_runs,
                                               WelfordState *d_dst_wf) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_runs;
         i += stride) {
        const uint32_t g = d_unique_gids[i];
        if (g == kInvalidGroupId) continue;
        d_dst_wf[g] = WelfordMerge(d_dst_wf[g], d_reduced_wf[i]);
    }
}

__global__ void ProbeAllRowsToGidKernel(GaggKeySet keys, const uint64_t *global_filter,
                                        uint64_t row_count, const uint64_t *d_entries,
                                        uint64_t cap_mask, const uint32_t *d_slot_gid,
                                        uint32_t *d_row_gids) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < row_count;
         r += stride) {
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            d_row_gids[r] = kInvalidGroupId;
            continue;
        }
        const uint64_t h64 = HashKeyTuple(keys, r);
        const uint32_t sl = ProbeKeySlotReadOnly(keys, static_cast<uint32_t>(r), h64, d_entries,
                                                 cap_mask);
        d_row_gids[r] = (sl == kEmptyRowId) ? kInvalidGroupId : d_slot_gid[sl];
    }
}

// ---------------------------------------------------------------------------
// Variant A5: Bounded-VRAM Streaming Tile Radix-Partitioned Kernels
// ---------------------------------------------------------------------------

__global__ void A5TileHistogramKernel(GaggKeySet keys, const uint64_t *global_filter,
                                      const uint32_t *d_src_rows_or_null, uint64_t base_row,
                                      uint64_t tile_len, uint32_t bit_shift, uint32_t part_mask,
                                      uint16_t *d_tile_part, uint32_t *d_part_counts) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < tile_len;
         i += stride) {
        const uint32_t r =
            d_src_rows_or_null ? d_src_rows_or_null[i] : static_cast<uint32_t>(base_row + i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            d_tile_part[i] = 0xFFFFu;
            continue;
        }
        const uint64_t h64 = HashKeyTuple(keys, r);
        const uint32_t p = static_cast<uint32_t>((h64 >> bit_shift) & part_mask);
        d_tile_part[i] = static_cast<uint16_t>(p);
        atomicAdd(&d_part_counts[p], 1u);
    }
}

__global__ void A5SmallExclusiveSumKernel(const uint32_t *d_counts, uint32_t num_parts,
                                          uint32_t *d_offsets, uint32_t *d_cursors) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        uint32_t acc = 0u;
        for (uint32_t p = 0u; p < num_parts; ++p) {
            d_offsets[p] = acc;
            d_cursors[p] = acc;
            acc += d_counts[p];
        }
        d_offsets[num_parts] = acc;
    }
}

__global__ void A5TileScatterKernel(const uint32_t *d_src_rows_or_null, uint64_t base_row,
                                    uint64_t tile_len, const uint16_t *d_tile_part,
                                    uint32_t *d_cursors, uint32_t *d_sorted_rows) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < tile_len;
         i += stride) {
        const uint16_t p = d_tile_part[i];
        if (p == 0xFFFFu) continue;
        const uint32_t pos = atomicAdd(&d_cursors[p], 1u);
        d_sorted_rows[pos] =
            d_src_rows_or_null ? d_src_rows_or_null[i] : static_cast<uint32_t>(base_row + i);
    }
}

__global__ void A5WritePartitionAggSliceKernel(GaggAggDesc ad, AggSoaPtrs p, uint64_t part_groups,
                                               uint64_t out_offset, void *dst_data,
                                               int32_t dst_dtype, uint8_t *d_valid_u8_out,
                                               uint32_t *d_overflow) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < part_groups;
         g += stride) {
        d_valid_u8_out[g] = FinalizeSingleAggToDst(ad, p, static_cast<uint32_t>(g), out_offset + g,
                                                   0u, dst_data, dst_dtype, d_overflow);
    }
}

template <typename T>
__global__ void A5GatherFixedSliceKernel(const T *src_data, const uint64_t *src_valid,
                                         uint8_t src_has_nulls, const uint32_t *row_ids,
                                         uint64_t count, uint64_t out_offset, T *dst_data,
                                         uint8_t *d_valid_u8_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += stride) {
        const uint32_t r = row_ids[i];
        const uint64_t dst_i = out_offset + i;
        if (r == kEmptyRowId || (src_has_nulls != 0u && !RowIsValid(src_valid, r))) {
            dst_data[dst_i] = T{};
            d_valid_u8_out[i] = 0u;
        } else {
            T val = src_data[r];
            if constexpr (std::is_same_v<T, float>) {
                val = tqex_semantics::CanonicalizeF32(val);
            } else if constexpr (std::is_same_v<T, double>) {
                val = tqex_semantics::CanonicalizeF64(val);
            }
            dst_data[dst_i] = val;
            d_valid_u8_out[i] = 1u;
        }
    }
}

__global__ void A5VarcharLensChunkKernel(GaggDeviceCol src, const uint32_t *row_ids, uint64_t count,
                                         uint32_t *d_lens_out, uint8_t *d_valid_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += stride) {
        const uint32_t r = row_ids[i];
        if (r == kEmptyRowId || !ColRowValid(src, r)) {
            d_lens_out[i] = 0u;
            d_valid_out[i] = 0u;
        } else {
            const uint8_t *p = nullptr;
            uint32_t len = 0u;
            GetVarcharSpan(src, r, p, len);
            d_lens_out[i] = len;
            d_valid_out[i] = 1u;
        }
    }
}

__global__ void A5VarcharCopyChunkKernel(GaggDeviceCol src, const uint32_t *row_ids,
                                         const uint32_t *d_chunk_offsets,
                                         const uint32_t *d_chunk_lens, uint64_t count,
                                         uint8_t *dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += stride) {
        const uint32_t len = d_chunk_lens[i];
        if (len == 0u) continue;
        const uint32_t r = row_ids[i];
        const uint8_t *sp = nullptr;
        uint32_t slen = 0u;
        GetVarcharSpan(src, r, sp, slen);
        uint8_t *dp = dst_chars + d_chunk_offsets[i];
        for (uint32_t k = 0u; k < len; ++k) dp[k] = sp[k];
    }
}

// Packs a host vector of 0/1 validity flags into LSB-first uint64 words and uploads to dst_valid.
int32_t UploadPackedValidityMask(hipStream_t stream, const std::vector<uint8_t> &valid_flags,
                                 uint64_t *dst_valid, uint8_t &has_nulls_out) {
    const uint64_t n = valid_flags.size();
    const uint64_t nwords = NumBitmaskWords(n);
    std::vector<uint64_t> words(static_cast<size_t>(nwords), 0ULL);
    bool any_null = false;
    for (uint64_t i = 0ULL; i < n; ++i) {
        if (valid_flags[static_cast<size_t>(i)] != 0u) {
            words[static_cast<size_t>(i >> 6u)] |= (1ULL << (i & 63u));
        } else {
            any_null = true;
        }
    }
    has_nulls_out = any_null ? 1u : 0u;
    if (dst_valid != nullptr && nwords > 0ULL) {
        if (HipFail(hipMemcpyAsync(dst_valid, words.data(),
                                   static_cast<size_t>(nwords) * sizeof(uint64_t),
                                   hipMemcpyHostToDevice, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
    }
    return TQEX_GAGG_OK;
}

// Bounded-scratch streaming VARCHAR gather for A5 (uses <= ~256 KiB device scratch regardless of G).
int32_t A5StreamGatherVarchar(hipStream_t stream, const GaggDeviceCol &src,
                              const std::vector<uint32_t> &h_row_ids, TqexTcrColumnView *dst_out,
                              ScratchBudgetTracker &tracker) {
    const uint64_t n = h_row_ids.size();
    if (!dst_out->offsets) return TQEX_GAGG_ERR_INVALID_ARG;
    if (n == 0ULL) {
        dst_out->row_count = 0ULL;
        dst_out->byte_count = 0ULL;
        dst_out->has_nulls = 0u;
        return HipFail(hipMemsetAsync(dst_out->offsets, 0, sizeof(uint32_t), stream))
                   ? TQEX_GAGG_ERR_KERNEL_LAUNCH
                   : TQEX_GAGG_OK;
    }

    const uint64_t chunk_cap = std::min<uint64_t>(n, 16384ULL);
    DeviceBuf d_rids;
    DeviceBuf d_lens;
    DeviceBuf d_offs;
    DeviceBuf d_val;
    if (!d_rids.Alloc(static_cast<size_t>(chunk_cap) * sizeof(uint32_t), &tracker) ||
        !d_lens.Alloc(static_cast<size_t>(chunk_cap) * sizeof(uint32_t), &tracker) ||
        !d_offs.Alloc(static_cast<size_t>(chunk_cap) * sizeof(uint32_t), &tracker) ||
        !d_val.Alloc(static_cast<size_t>(chunk_cap), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }

    std::vector<uint32_t> h_lens(static_cast<size_t>(chunk_cap));
    std::vector<uint32_t> h_offs(static_cast<size_t>(chunk_cap));
    std::vector<uint8_t> h_chunk_val(static_cast<size_t>(chunk_cap));
    std::vector<uint8_t> h_all_val(static_cast<size_t>(n), 0u);
    uint64_t running_bytes = 0ULL;

    for (uint64_t off = 0ULL; off < n; off += chunk_cap) {
        const uint64_t m = std::min<uint64_t>(chunk_cap, n - off);
        if (HipFail(hipMemcpyAsync(d_rids.ptr, h_row_ids.data() + off,
                                   static_cast<size_t>(m) * sizeof(uint32_t),
                                   hipMemcpyHostToDevice, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        A5VarcharLensChunkKernel<<<std::max<uint32_t>(1u, GridBlocksFor(m)), kBlockThreads, 0,
                                   stream>>>(src, d_rids.As<uint32_t>(), m, d_lens.As<uint32_t>(),
                                             d_val.As<uint8_t>());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_lens.data(), d_lens.ptr,
                                   static_cast<size_t>(m) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipMemcpyAsync(h_chunk_val.data(), d_val.ptr, static_cast<size_t>(m),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        for (uint64_t i = 0ULL; i < m; ++i) {
            h_offs[static_cast<size_t>(i)] = static_cast<uint32_t>(running_bytes);
            running_bytes += static_cast<uint64_t>(h_lens[static_cast<size_t>(i)]);
            h_all_val[static_cast<size_t>(off + i)] = h_chunk_val[static_cast<size_t>(i)];
        }
        if (running_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            return TQEX_GAGG_ERR_OVERFLOW;
        }
        if (dst_out->byte_count > 0ULL && running_bytes > dst_out->byte_count) {
            return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;
        }
        if (HipFail(hipMemcpyAsync(d_offs.ptr, h_offs.data(),
                                   static_cast<size_t>(m) * sizeof(uint32_t),
                                   hipMemcpyHostToDevice, stream)) ||
            HipFail(hipMemcpyAsync(dst_out->offsets + off, h_offs.data(),
                                   static_cast<size_t>(m) * sizeof(uint32_t),
                                   hipMemcpyHostToDevice, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        if (dst_out->lengths != nullptr) {
            if (HipFail(hipMemcpyAsync(dst_out->lengths + off, h_lens.data(),
                                       static_cast<size_t>(m) * sizeof(uint32_t),
                                       hipMemcpyHostToDevice, stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
        }
        if (running_bytes > 0ULL) {
            if (!dst_out->data) return TQEX_GAGG_ERR_INVALID_ARG;
            A5VarcharCopyChunkKernel<<<std::max<uint32_t>(1u, GridBlocksFor(m)), kBlockThreads, 0,
                                       stream>>>(src, d_rids.As<uint32_t>(), d_offs.As<uint32_t>(),
                                                 d_lens.As<uint32_t>(), m,
                                                 static_cast<uint8_t *>(dst_out->data));
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
    }
    const uint32_t final_off = static_cast<uint32_t>(running_bytes);
    if (HipFail(hipMemcpyAsync(dst_out->offsets + n, &final_off, sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    uint8_t has_nulls = 0u;
    const int32_t vrc = UploadPackedValidityMask(stream, h_all_val, dst_out->valid_bits, has_nulls);
    if (vrc != TQEX_GAGG_OK) return vrc;
    dst_out->row_count = n;
    dst_out->byte_count = running_bytes;
    dst_out->has_nulls = has_nulls;
    return TQEX_GAGG_OK;
}

// Bounded-scratch streaming fixed-width key gather for A5.
int32_t A5StreamGatherFixed(hipStream_t stream, const GaggDeviceCol &src,
                            const std::vector<uint32_t> &h_row_ids, TqexTcrColumnView *dst_out,
                            ScratchBudgetTracker &tracker) {
    const uint64_t n = h_row_ids.size();
    if (!dst_out->data) return TQEX_GAGG_ERR_INVALID_ARG;
    const uint64_t chunk_cap = std::min<uint64_t>(n, 16384ULL);
    DeviceBuf d_rids;
    DeviceBuf d_val;
    if (!d_rids.Alloc(static_cast<size_t>(chunk_cap) * sizeof(uint32_t), &tracker) ||
        !d_val.Alloc(static_cast<size_t>(chunk_cap), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    std::vector<uint8_t> h_all_val(static_cast<size_t>(n), 0u);
    for (uint64_t off = 0ULL; off < n; off += chunk_cap) {
        const uint64_t m = std::min<uint64_t>(chunk_cap, n - off);
        if (HipFail(hipMemcpyAsync(d_rids.ptr, h_row_ids.data() + off,
                                   static_cast<size_t>(m) * sizeof(uint32_t),
                                   hipMemcpyHostToDevice, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        const uint32_t grid = std::max<uint32_t>(1u, GridBlocksFor(m));
        auto launch = [&](auto tag) {
            using T = decltype(tag);
            A5GatherFixedSliceKernel<T><<<grid, kBlockThreads, 0, stream>>>(
                static_cast<const T *>(src.data), src.valid_bits, src.has_nulls,
                d_rids.As<uint32_t>(), m, off, static_cast<T *>(dst_out->data), d_val.As<uint8_t>());
        };
        switch (src.dtype) {
        case TQEX_TCR_I8:   launch(int8_t{}); break;
        case TQEX_TCR_I16:  launch(int16_t{}); break;
        case TQEX_TCR_I32:  launch(int32_t{}); break;
        case TQEX_TCR_I64:  launch(int64_t{}); break;
        case TQEX_TCR_U8:
        case TQEX_TCR_BOOL: launch(uint8_t{}); break;
        case TQEX_TCR_U16:  launch(uint16_t{}); break;
        case TQEX_TCR_U32:  launch(uint32_t{}); break;
        case TQEX_TCR_U64:  launch(uint64_t{}); break;
        case TQEX_TCR_F32:  launch(float{}); break;
        case TQEX_TCR_F64:  launch(double{}); break;
        case TQEX_TCR_I128: launch(TqexTcrI128{}); break;
        default: return TQEX_GAGG_ERR_UNSUPPORTED;
        }
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_all_val.data() + off, d_val.ptr, static_cast<size_t>(m),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
    }
    uint8_t has_nulls = 0u;
    const int32_t vrc = UploadPackedValidityMask(stream, h_all_val, dst_out->valid_bits, has_nulls);
    if (vrc != TQEX_GAGG_OK) return vrc;
    dst_out->row_count = n;
    dst_out->has_nulls = has_nulls;
    return TQEX_GAGG_OK;
}

// Helper: repartitions a single skewed host row-ID bucket using higher hash bits if needed.
int32_t SubPartitionBucketOnDevice(hipStream_t stream, uint8_t *h_meta,
                                   const GaggResolvedContext &ctx,
                                   const std::vector<uint32_t> &bucket_rows, uint32_t bit_shift,
                                   uint32_t sub_bits, uint32_t tile_rows,
                                   std::vector<std::vector<uint32_t>> &sub_out,
                                   ScratchBudgetTracker &tracker) {
    const uint32_t sub_p = 1u << sub_bits;
    sub_out.assign(sub_p, {});
    const uint64_t n = bucket_rows.size();
    if (n == 0ULL) return TQEX_GAGG_OK;

    const uint64_t t_cap = std::min<uint64_t>(n, static_cast<uint64_t>(tile_rows));
    DeviceBuf d_src;
    DeviceBuf d_part;
    DeviceBuf d_cnt;
    DeviceBuf d_off;
    DeviceBuf d_cur;
    DeviceBuf d_dst;
    if (!d_src.Alloc(static_cast<size_t>(t_cap) * sizeof(uint32_t), &tracker) ||
        !d_part.Alloc(static_cast<size_t>(t_cap) * sizeof(uint16_t), &tracker) ||
        !d_cnt.Alloc(static_cast<size_t>(sub_p) * sizeof(uint32_t), &tracker) ||
        !d_off.Alloc(static_cast<size_t>(sub_p + 1u) * sizeof(uint32_t), &tracker) ||
        !d_cur.Alloc(static_cast<size_t>(sub_p) * sizeof(uint32_t), &tracker) ||
        !d_dst.Alloc(static_cast<size_t>(t_cap) * sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }

    std::vector<uint32_t> h_off(sub_p + 1u);
    std::vector<uint32_t> h_dst(static_cast<size_t>(t_cap));
    (void)h_meta;
    for (uint64_t start = 0ULL; start < n; start += t_cap) {
        const uint64_t m = std::min<uint64_t>(t_cap, n - start);
        if (HipFail(hipMemcpyAsync(d_src.ptr, bucket_rows.data() + start,
                                   static_cast<size_t>(m) * sizeof(uint32_t),
                                   hipMemcpyHostToDevice, stream)) ||
            HipFail(hipMemsetAsync(d_cnt.ptr, 0, static_cast<size_t>(sub_p) * sizeof(uint32_t),
                                   stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        const uint32_t grid = std::max<uint32_t>(1u, GridBlocksFor(m));
        A5TileHistogramKernel<<<grid, kBlockThreads, 0, stream>>>(
            ctx.keys, nullptr, d_src.As<uint32_t>(), 0ULL, m, bit_shift, sub_p - 1u,
            d_part.As<uint16_t>(), d_cnt.As<uint32_t>());
        A5SmallExclusiveSumKernel<<<1u, 1u, 0, stream>>>(
            d_cnt.As<uint32_t>(), sub_p, d_off.As<uint32_t>(), d_cur.As<uint32_t>());
        A5TileScatterKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_src.As<uint32_t>(), 0ULL, m, d_part.As<uint16_t>(), d_cur.As<uint32_t>(),
            d_dst.As<uint32_t>());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_off.data(), d_off.ptr,
                                   static_cast<size_t>(sub_p + 1u) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipMemcpyAsync(h_dst.data(), d_dst.ptr,
                                   static_cast<size_t>(m) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        for (uint32_t p = 0u; p < sub_p; ++p) {
            const uint32_t b = h_off[p];
            const uint32_t e = h_off[p + 1u];
            if (e > b) {
                sub_out[p].insert(sub_out[p].end(), h_dst.begin() + b, h_dst.begin() + e);
            }
        }
    }
    return TQEX_GAGG_OK;
}

// Reduces one single partition `part_rows` entirely inside bounded `tracker` VRAM budget!
int32_t ReduceOnePartitionBounded(
    hipStream_t stream, uint8_t *h_meta, const GaggResolvedContext &ctx,
    const std::vector<uint32_t> &part_rows, uint64_t &total_out_groups,
    TqexGroupAggResultDesc *result, std::vector<uint32_t> &h_all_rep_rows,
    std::vector<std::vector<uint8_t>> &h_agg_valid,
    std::vector<std::vector<uint32_t>> &h_varchar_best, ScratchBudgetTracker &tracker) {
    const uint64_t np = part_rows.size();
    if (np == 0ULL) return TQEX_GAGG_OK;

    DeviceBuf d_part_rows;
    DeviceBuf d_row_slots;
    DeviceBuf d_flags;
    if (!d_part_rows.Alloc(static_cast<size_t>(np) * sizeof(uint32_t), &tracker) ||
        !d_row_slots.Alloc(static_cast<size_t>(np) * sizeof(uint32_t), &tracker) ||
        !d_flags.Alloc(sizeof(uint32_t) * 3u, &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemcpyAsync(d_part_rows.ptr, part_rows.data(),
                               static_cast<size_t>(np) * sizeof(uint32_t), hipMemcpyHostToDevice,
                               stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, np * 2ULL));
    DeviceBuf d_entries;
    uint32_t part_groups = 0u;
    for (;;) {
        if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF, static_cast<size_t>(ht_cap) * sizeof(uint64_t),
                                   stream)) ||
            HipFail(hipMemsetAsync(d_flags.ptr, 0, sizeof(uint32_t) * 3u, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        auto *flags = d_flags.As<uint32_t>();
        A4InsertRowsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(np)), kBlockThreads, 0, stream>>>(
            ctx.keys, nullptr, d_part_rows.As<uint32_t>(), np, d_entries.As<uint64_t>(),
            ht_cap - 1ULL, ht_cap, d_row_slots.As<uint32_t>(), &flags[0]);
        A4CountOccupiedSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)), kBlockThreads,
                                     0, stream>>>(d_entries.As<uint64_t>(), ht_cap, &flags[1]);
        uint32_t h_f[2] = {0u, 0u};
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_meta, flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(h_f, h_meta, sizeof(h_f));
        if (h_f[0] != 0u) {
            d_entries.Reset();
            ht_cap <<= 1u;
            continue;
        }
        part_groups = h_f[1];
        break;
    }

    if (part_groups == 0u) return TQEX_GAGG_OK;
    if (total_out_groups + static_cast<uint64_t>(part_groups) > result->capacity_groups) {
        return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;
    }

    DeviceBuf d_slot_gid;
    DeviceBuf d_rep_rows;
    if (!d_slot_gid.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint32_t), &tracker) ||
        !d_rep_rows.Alloc(static_cast<size_t>(part_groups) * sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    auto *flags = d_flags.As<uint32_t>();
    if (HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 3u, stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    A4CompactSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)), kBlockThreads, 0,
                           stream>>>(d_entries.As<uint64_t>(), ht_cap, d_slot_gid.As<uint32_t>(),
                                     d_rep_rows.As<uint32_t>(), &flags[1]);
    if (HipFail(hipGetLastError()) || !SyncAndReset(stream, d_entries)) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, part_groups, /*alloc_welford=*/false);
    DeviceBuf d_soa_buf;
    if (!d_soa_buf.Alloc(soa_bytes, &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    BumpAlloc ba(d_soa_buf.As<uint8_t>(), d_soa_buf.bytes);
    AggSoaSet soa{};
    if (!AllocAndInitAggSoa(ctx.aggs, part_groups, ba, stream, soa, /*alloc_welford=*/false)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }

    const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(np));
    A4AggregateRowsKernel<<<rgrid, kBlockThreads, 0, stream>>>(
        ctx.aggs, d_part_rows.As<uint32_t>(), d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(),
        np, soa);
    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    if (ctx.has_any_var) {
        A4VariancePass2Kernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ctx.aggs, d_part_rows.As<uint32_t>(), d_row_slots.As<uint32_t>(),
            d_slot_gid.As<uint32_t>(), np, soa);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    if (ctx.has_any_distinct) {
        // Reuse d_row_slots in-place to hold compact partition-local group IDs!
        MapSlotsToGidsKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), np, d_row_slots.As<uint32_t>());
        if (HipFail(hipGetLastError()) || !SyncAndReset(stream, d_slot_gid)) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            if (ctx.aggs.aggs[a].agg_op != TQEX_GAGG_OP_COUNT_DISTINCT) continue;
            const int32_t drc = ComputeCountDistinctForGroups(
                stream, h_meta, ctx.aggs.aggs[a], nullptr, d_part_rows.As<uint32_t>(),
                d_row_slots.As<uint32_t>(), np, part_groups, soa.ptrs[a].u64_a, tracker);
            if (drc != TQEX_GAGG_OK) return drc;
        }
    } else {
        if (!SyncAndReset(stream, d_slot_gid)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    d_row_slots.Reset();
    d_part_rows.Reset();

    // Save partition representative row IDs to host (and directly to d_rep_row_ids_out if provided).
    const size_t prev_sz = h_all_rep_rows.size();
    h_all_rep_rows.resize(prev_sz + part_groups);
    if (HipFail(hipMemcpyAsync(h_all_rep_rows.data() + prev_sz, d_rep_rows.ptr,
                               static_cast<size_t>(part_groups) * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    if (result->d_rep_row_ids_out != nullptr) {
        if (HipFail(hipMemcpyAsync(result->d_rep_row_ids_out + total_out_groups, d_rep_rows.ptr,
                                   static_cast<size_t>(part_groups) * sizeof(uint32_t),
                                   hipMemcpyDeviceToDevice, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
    }
    if (!SyncAndReset(stream, d_rep_rows)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    // Write each aggregate's partition slice directly into result->out_agg_cols[a] at total_out_groups.
    DeviceBuf d_val_u8;
    if (!d_val_u8.Alloc(static_cast<size_t>(part_groups), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(part_groups));
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = ctx.aggs.aggs[a];
        if (IsMinMaxOp(ad.agg_op) && ad.val_col.dtype == TQEX_TCR_VARCHAR) {
            const size_t vsz = h_varchar_best[a].size();
            h_varchar_best[a].resize(vsz + part_groups);
            if (HipFail(hipMemcpyAsync(h_varchar_best[a].data() + vsz, soa.ptrs[a].row_id,
                                       static_cast<size_t>(part_groups) * sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            continue;
        }
        TqexTcrColumnView *dst = &result->out_agg_cols[a];
        if (!dst->data) return TQEX_GAGG_ERR_INVALID_ARG;
        if (HipFail(hipMemsetAsync(&flags[2], 0, sizeof(uint32_t), stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        A5WritePartitionAggSliceKernel<<<ggrid, kBlockThreads, 0, stream>>>(
            ad, soa.ptrs[a], part_groups, total_out_groups, dst->data, dst->dtype,
            d_val_u8.As<uint8_t>(), &flags[2]);
        const size_t asz = h_agg_valid[a].size();
        h_agg_valid[a].resize(asz + part_groups);
        uint32_t h_ovf = 0u;
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_agg_valid[a].data() + asz, d_val_u8.ptr,
                                   static_cast<size_t>(part_groups), hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipMemcpyAsync(h_meta, &flags[2], sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(&h_ovf, h_meta, sizeof(uint32_t));
        if (h_ovf != 0u) return TQEX_GAGG_ERR_OVERFLOW;
    }

    if (HipFail(hipStreamSynchronize(stream))) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    total_out_groups += static_cast<uint64_t>(part_groups);
    return TQEX_GAGG_OK;
}

} // namespace

// ---------------------------------------------------------------------------
// Variant A4: Global Lock-Free Open-Addressing Hash Aggregation
// ---------------------------------------------------------------------------

int32_t RunA4GlobalHash(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                        TqexGroupAggResultDesc *result, int32_t device_id,
                        ScratchBudgetTracker &tracker) {
    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 4096u,
                                                   device_id);
    if (!sc || !sc.Ensure(4096u, 4096u, device_id)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    if (ctx.row_count == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A4_GLOBAL_HASH, result);
    }

    const uint64_t n = ctx.row_count;
    const uint64_t est_ndv =
        (plan->ndv_hint > 0ULL) ? std::min<uint64_t>(plan->ndv_hint, n) : std::min<uint64_t>(n, 65536ULL);
    uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, est_ndv * 2ULL));

    DeviceBuf d_row_slots;
    DeviceBuf d_flags;
    if (!d_row_slots.Alloc(static_cast<size_t>(n) * sizeof(uint32_t), &tracker) ||
        !d_flags.Alloc(sizeof(uint32_t) * 2u, &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }

    DeviceBuf d_entries;
    uint32_t out_groups = 0u;
    for (;;) {
        if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF, static_cast<size_t>(ht_cap) * sizeof(uint64_t),
                                   stream)) ||
            HipFail(hipMemsetAsync(d_flags.ptr, 0, sizeof(uint32_t) * 2u, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        auto *flags = d_flags.As<uint32_t>();
        const uint64_t max_probe = std::min<uint64_t>(ht_cap, 256ULL);
        A4InsertRowsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(n)), kBlockThreads, 0, stream>>>(
            ctx.keys, ctx.aggs.global_filter, nullptr, n, d_entries.As<uint64_t>(), ht_cap - 1ULL,
            max_probe, d_row_slots.As<uint32_t>(), &flags[0]);
        A4CountOccupiedSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)), kBlockThreads,
                                     0, stream>>>(d_entries.As<uint64_t>(), ht_cap, &flags[1]);
        uint32_t h_f[2] = {0u, 0u};
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(sc.h_meta(), flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(h_f, sc.h_meta(), sizeof(h_f));
        if (h_f[0] != 0u) {
            d_entries.Reset();
            const uint64_t max_ht = NextPow2(std::max<uint64_t>(128ULL, n * 4ULL));
            const uint64_t grow_shift = (ht_cap * 4ULL <= max_ht && ht_cap < n) ? 2u : 1u;
            ht_cap <<= grow_shift;
            if (ht_cap > max_ht) {
                return TQEX_GAGG_ERR_OVERFLOW;
            }
            continue;
        }
        out_groups = h_f[1];
        break;
    }

    if (out_groups == 0u) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A4_GLOBAL_HASH, result);
    }
    if (static_cast<uint64_t>(out_groups) > result->capacity_groups) {
        result->out_num_groups = out_groups;
        return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;
    }

    DeviceBuf d_slot_gid;
    DeviceBuf d_rep_rows;
    if (!d_slot_gid.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint32_t), &tracker) ||
        !d_rep_rows.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    auto *flags = d_flags.As<uint32_t>();
    if (HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 2u, stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    A4CompactSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)), kBlockThreads, 0,
                           stream>>>(d_entries.As<uint64_t>(), ht_cap, d_slot_gid.As<uint32_t>(),
                                     d_rep_rows.As<uint32_t>(), &flags[1]);
    if (HipFail(hipGetLastError()) || !SyncAndReset(stream, d_entries)) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, out_groups, /*alloc_welford=*/false);
    DeviceBuf d_soa_buf;
    if (!d_soa_buf.Alloc(soa_bytes, &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    BumpAlloc ba(d_soa_buf.As<uint8_t>(), d_soa_buf.bytes);
    AggSoaSet soa{};
    if (!AllocAndInitAggSoa(ctx.aggs, out_groups, ba, stream, soa, /*alloc_welford=*/false)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }

    const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(n));
    A4AggregateRowsKernel<<<rgrid, kBlockThreads, 0, stream>>>(
        ctx.aggs, nullptr, d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), n, soa);
    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    if (ctx.has_any_var) {
        A4VariancePass2Kernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ctx.aggs, nullptr, d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), n, soa);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    if (ctx.has_any_distinct) {
        MapSlotsToGidsKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), n, d_row_slots.As<uint32_t>());
        if (HipFail(hipGetLastError()) || !SyncAndReset(stream, d_slot_gid)) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            if (ctx.aggs.aggs[a].agg_op != TQEX_GAGG_OP_COUNT_DISTINCT) continue;
            const int32_t drc = ComputeCountDistinctForGroups(
                stream, sc.h_meta(), ctx.aggs.aggs[a], ctx.aggs.global_filter, nullptr,
                d_row_slots.As<uint32_t>(), n, out_groups, soa.ptrs[a].u64_a, tracker);
            if (drc != TQEX_GAGG_OK) return drc;
        }
    } else {
        if (!SyncAndReset(stream, d_slot_gid)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    if (!SyncAndReset(stream, d_row_slots)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    const int32_t mrc = MaterializeFinalOutputs(stream, sc.h_meta(), ctx, out_groups,
                                                d_rep_rows.As<uint32_t>(), soa, nullptr,
                                                /*use_welford_soa=*/false, result, tracker);
    if (mrc != TQEX_GAGG_OK) return mrc;
    result->executed_variant = TQEX_GAGG_VARIANT_A4_GLOBAL_HASH;
    result->spill_triggered = 0u;
    result->partitions_processed = 0u;
    return TQEX_GAGG_OK;
}

// ---------------------------------------------------------------------------
// A2 -> A4 Zero-Rescan Mid-Scan Spill Merger
// ---------------------------------------------------------------------------

int32_t RunA4FromSpill(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                       TqexGroupAggResultDesc *result, int32_t device_id,
                       ScratchBudgetTracker &tracker, const SpillHandoff &handoff,
                       hipStream_t stream, uint8_t *h_meta) {
    (void)device_id;
    const uint64_t n = ctx.row_count;
    // Collect ONLY unclaimed tile rows (rows in tiles with tile_done == 0; NEVER rescans SMEM rows!).
    DeviceBuf d_unclaimed_rows;
    DeviceBuf d_unclaimed_cnt;
    if (!d_unclaimed_rows.Alloc(static_cast<size_t>(std::max<uint64_t>(1ULL, n)) * sizeof(uint32_t),
                                &tracker) ||
        !d_unclaimed_cnt.Alloc(sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_unclaimed_cnt.ptr, 0, sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    SpillCollectUnclaimedRowsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(n)), kBlockThreads, 0,
                                      stream>>>(
        ctx.aggs.global_filter, n, handoff.d_tile_done, handoff.tile_rows,
        d_unclaimed_rows.As<uint32_t>(), d_unclaimed_cnt.As<uint32_t>());
    uint32_t num_unclaimed = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, d_unclaimed_cnt.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&num_unclaimed, h_meta, sizeof(uint32_t));
    d_unclaimed_cnt.Reset();

    // Concatenate overflow_rows + unclaimed_rows into a single remaining-rows vector (zero SMEM rows!).
    const uint64_t num_rem = handoff.num_overflow_rows + static_cast<uint64_t>(num_unclaimed);
    DeviceBuf d_rem_rows;
    if (num_rem > 0ULL) {
        if (!d_rem_rows.Alloc(static_cast<size_t>(num_rem) * sizeof(uint32_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        if (handoff.num_overflow_rows > 0ULL) {
            if (HipFail(hipMemcpyAsync(d_rem_rows.ptr, handoff.d_overflow_rows,
                                       static_cast<size_t>(handoff.num_overflow_rows) *
                                           sizeof(uint32_t),
                                       hipMemcpyDeviceToDevice, stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
        }
        if (num_unclaimed > 0u) {
            if (HipFail(hipMemcpyAsync(d_rem_rows.As<uint32_t>() + handoff.num_overflow_rows,
                                       d_unclaimed_rows.ptr,
                                       static_cast<size_t>(num_unclaimed) * sizeof(uint32_t),
                                       hipMemcpyDeviceToDevice, stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
        }
    }
    if (!SyncAndReset(stream, d_unclaimed_rows)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    const uint64_t total_probes = handoff.num_flushed + num_rem;
    if (total_probes == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A2_SMEM_SPILL, result);
    }

    const uint64_t est_ndv =
        (plan->ndv_hint > 0ULL) ? std::min<uint64_t>(plan->ndv_hint, total_probes)
                                : std::min<uint64_t>(total_probes, 65536ULL);
    uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, est_ndv * 2ULL));

    DeviceBuf d_flushed_slots;
    DeviceBuf d_rem_slots;
    DeviceBuf d_flags;
    if ((handoff.num_flushed > 0ULL &&
         !d_flushed_slots.Alloc(static_cast<size_t>(handoff.num_flushed) * sizeof(uint32_t),
                                &tracker)) ||
        (num_rem > 0ULL &&
         !d_rem_slots.Alloc(static_cast<size_t>(num_rem) * sizeof(uint32_t), &tracker)) ||
        !d_flags.Alloc(sizeof(uint32_t) * 2u, &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }

    DeviceBuf d_entries;
    uint32_t out_groups = 0u;
    for (;;) {
        if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF, static_cast<size_t>(ht_cap) * sizeof(uint64_t),
                                   stream)) ||
            HipFail(hipMemsetAsync(d_flags.ptr, 0, sizeof(uint32_t) * 2u, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        auto *flags = d_flags.As<uint32_t>();
        const uint64_t max_probe = std::min<uint64_t>(ht_cap, 256ULL);
        if (handoff.num_flushed > 0ULL) {
            SpillInsertFlushedKernel<<<std::max<uint32_t>(1u, GridBlocksFor(handoff.num_flushed)),
                                       kBlockThreads, 0, stream>>>(
                ctx.keys, handoff.d_flushed_keys, handoff.num_flushed, d_entries.As<uint64_t>(),
                ht_cap - 1ULL, max_probe, d_flushed_slots.As<uint32_t>(), &flags[0]);
        }
        if (num_rem > 0ULL) {
            A4InsertRowsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(num_rem)), kBlockThreads, 0,
                                 stream>>>(
                ctx.keys, nullptr, d_rem_rows.As<uint32_t>(), num_rem, d_entries.As<uint64_t>(),
                ht_cap - 1ULL, max_probe, d_rem_slots.As<uint32_t>(), &flags[0]);
        }
        A4CountOccupiedSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)), kBlockThreads,
                                     0, stream>>>(d_entries.As<uint64_t>(), ht_cap, &flags[1]);
        uint32_t h_f[2] = {0u, 0u};
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_meta, flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(h_f, h_meta, sizeof(h_f));
        if (h_f[0] != 0u) {
            d_entries.Reset();
            const uint64_t max_ht = NextPow2(std::max<uint64_t>(128ULL, total_probes * 4ULL));
            const uint64_t grow_shift = (ht_cap * 4ULL <= max_ht && ht_cap < total_probes) ? 2u : 1u;
            ht_cap <<= grow_shift;
            if (ht_cap > max_ht) {
                return TQEX_GAGG_ERR_OVERFLOW;
            }
            continue;
        }
        out_groups = h_f[1];
        break;
    }

    if (out_groups == 0u) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A2_SMEM_SPILL, result);
    }
    if (static_cast<uint64_t>(out_groups) > result->capacity_groups) {
        result->out_num_groups = out_groups;
        return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;
    }

    DeviceBuf d_slot_gid;
    DeviceBuf d_rep_rows;
    if (!d_slot_gid.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint32_t), &tracker) ||
        !d_rep_rows.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    auto *flags = d_flags.As<uint32_t>();
    if (HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 2u, stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    A4CompactSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)), kBlockThreads, 0,
                           stream>>>(d_entries.As<uint64_t>(), ht_cap, d_slot_gid.As<uint32_t>(),
                                     d_rep_rows.As<uint32_t>(), &flags[1]);
    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, out_groups, /*alloc_welford=*/false);
    DeviceBuf d_soa_buf;
    if (!d_soa_buf.Alloc(soa_bytes, &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    BumpAlloc ba(d_soa_buf.As<uint8_t>(), d_soa_buf.bytes);
    AggSoaSet soa{};
    if (!AllocAndInitAggSoa(ctx.aggs, out_groups, ba, stream, soa, /*alloc_welford=*/false)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }

    // Step 1: Merge flushed SMEM partial states (ZERO rescan of SMEM rows!).
    if (handoff.num_flushed > 0ULL) {
        SpillMergeFlushedPartialsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(handoff.num_flushed)),
                                          kBlockThreads, 0, stream>>>(
            ctx.aggs, handoff.d_flushed_aggs, d_flushed_slots.As<uint32_t>(),
            d_slot_gid.As<uint32_t>(), handoff.num_flushed, soa);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    // Step 2: Aggregate ONLY remaining rows (overflow + unclaimed tiles) into the same SoA!
    if (num_rem > 0ULL) {
        const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(num_rem));
        A4AggregateRowsKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ctx.aggs, d_rem_rows.As<uint32_t>(), d_rem_slots.As<uint32_t>(),
            d_slot_gid.As<uint32_t>(), num_rem, soa);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        if (ctx.has_any_var) {
            A4VariancePass2Kernel<<<rgrid, kBlockThreads, 0, stream>>>(
                ctx.aggs, d_rem_rows.As<uint32_t>(), d_rem_slots.As<uint32_t>(),
                d_slot_gid.As<uint32_t>(), num_rem, soa);
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
    }

    // Step 3: Exact parallel Welford merge of flushed SMEM variance partials + remaining rows!
    std::vector<DeviceBuf> wf_bufs;
    if (ctx.has_any_var) {
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            if (!IsVarOrStdOp(ctx.aggs.aggs[a].agg_op)) continue;
            DeviceBuf wf_dst;
            if (!wf_dst.Alloc(static_cast<size_t>(out_groups) * sizeof(WelfordState), &tracker)) {
                return TQEX_GAGG_ERR_DEVICE_ALLOC;
            }
            SpillConvertCompensatedToWelfordKernel<<<std::max<uint32_t>(1u, GridBlocksFor(out_groups)),
                                                     kBlockThreads, 0, stream>>>(
                out_groups, soa.ptrs[a], wf_dst.As<WelfordState>());
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

            if (handoff.num_flushed > 0ULL) {
                const size_t nf = static_cast<size_t>(handoff.num_flushed);
                DeviceBuf d_fgids;
                DeviceBuf d_fgids_s;
                DeviceBuf d_fidx;
                DeviceBuf d_fidx_s;
                DeviceBuf d_fwf;
                DeviceBuf d_ugid;
                DeviceBuf d_rwf;
                DeviceBuf d_nruns;
                size_t sort_tmp = 0u;
                size_t red_tmp = 0u;
                if (HipFail(tqex_tcr_prim::RadixSortPairs(
                        nullptr, sort_tmp, static_cast<const uint32_t *>(nullptr),
                        static_cast<uint32_t *>(nullptr), static_cast<const uint32_t *>(nullptr),
                        static_cast<uint32_t *>(nullptr), nf, false, nullptr)) ||
                    HipFail(tqex_tcr_prim::ReduceByKey(
                        nullptr, red_tmp, static_cast<const uint32_t *>(nullptr),
                        static_cast<uint32_t *>(nullptr), static_cast<const WelfordState *>(nullptr),
                        static_cast<WelfordState *>(nullptr), static_cast<uint32_t *>(nullptr),
                        WelfordMergeOp{}, nf, nullptr))) {
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
                DeviceBuf d_tmp;
                const size_t tmp_sz = std::max<size_t>(kScratchAlign, std::max(sort_tmp, red_tmp));
                if (!d_fgids.Alloc(nf * sizeof(uint32_t), &tracker) ||
                    !d_fgids_s.Alloc(nf * sizeof(uint32_t), &tracker) ||
                    !d_fidx.Alloc(nf * sizeof(uint32_t), &tracker) ||
                    !d_fidx_s.Alloc(nf * sizeof(uint32_t), &tracker) ||
                    !d_fwf.Alloc(nf * sizeof(WelfordState), &tracker) ||
                    !d_ugid.Alloc(nf * sizeof(uint32_t), &tracker) ||
                    !d_rwf.Alloc(nf * sizeof(WelfordState), &tracker) ||
                    !d_nruns.Alloc(sizeof(uint32_t), &tracker) ||
                    !d_tmp.Alloc(tmp_sz, &tracker)) {
                    return TQEX_GAGG_ERR_DEVICE_ALLOC;
                }
                const uint32_t fgrid = std::max<uint32_t>(1u, GridBlocksFor(nf));
                SpillExtractFlushedWelfordKernel<<<fgrid, kBlockThreads, 0, stream>>>(
                    handoff.d_flushed_aggs, d_flushed_slots.As<uint32_t>(),
                    d_slot_gid.As<uint32_t>(), nf, ctx.aggs.num_aggs, a, d_fgids.As<uint32_t>(),
                    d_fidx.As<uint32_t>());
                size_t st = d_tmp.bytes;
                if (HipFail(tqex_tcr_prim::RadixSortPairs(
                        d_tmp.ptr, st, d_fgids.As<uint32_t>(), d_fgids_s.As<uint32_t>(),
                        d_fidx.As<uint32_t>(), d_fidx_s.As<uint32_t>(), nf, false, stream))) {
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
                SpillGatherFlushedWelfordValsKernel<<<fgrid, kBlockThreads, 0, stream>>>(
                    handoff.d_flushed_aggs, d_fidx_s.As<uint32_t>(), nf, ctx.aggs.num_aggs, a,
                    d_fwf.As<WelfordState>());
                size_t rt = d_tmp.bytes;
                if (HipFail(tqex_tcr_prim::ReduceByKey(
                        d_tmp.ptr, rt, d_fgids_s.As<uint32_t>(), d_ugid.As<uint32_t>(),
                        d_fwf.As<WelfordState>(), d_rwf.As<WelfordState>(), d_nruns.As<uint32_t>(),
                        WelfordMergeOp{}, nf, stream))) {
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
                uint32_t nruns = 0u;
                if (HipFail(hipMemcpyAsync(h_meta, d_nruns.ptr, sizeof(uint32_t),
                                           hipMemcpyDeviceToHost, stream)) ||
                    HipFail(hipStreamSynchronize(stream))) {
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
                std::memcpy(&nruns, h_meta, sizeof(uint32_t));
                if (nruns > 0u) {
                    SpillMergeReducedWelfordKernel<<<std::max<uint32_t>(1u, GridBlocksFor(nruns)),
                                                     kBlockThreads, 0, stream>>>(
                        d_ugid.As<uint32_t>(), d_rwf.As<WelfordState>(), nruns,
                        wf_dst.As<WelfordState>());
                    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
            }
            soa.ptrs[a].wf = wf_dst.As<WelfordState>();
            wf_bufs.push_back(std::move(wf_dst));
        }
    }

    // Step 4: COUNT(DISTINCT) if requested (needs per-row group_ids).
    if (ctx.has_any_distinct) {
        DeviceBuf d_all_gids;
        if (!d_all_gids.Alloc(static_cast<size_t>(n) * sizeof(uint32_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        ProbeAllRowsToGidKernel<<<std::max<uint32_t>(1u, GridBlocksFor(n)), kBlockThreads, 0,
                                  stream>>>(
            ctx.keys, ctx.aggs.global_filter, n, d_entries.As<uint64_t>(), ht_cap - 1ULL,
            d_slot_gid.As<uint32_t>(), d_all_gids.As<uint32_t>());
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            if (ctx.aggs.aggs[a].agg_op != TQEX_GAGG_OP_COUNT_DISTINCT) continue;
            const int32_t drc = ComputeCountDistinctForGroups(
                stream, h_meta, ctx.aggs.aggs[a], ctx.aggs.global_filter, nullptr,
                d_all_gids.As<uint32_t>(), n, out_groups, soa.ptrs[a].u64_a, tracker);
            if (drc != TQEX_GAGG_OK) return drc;
        }
    }

    const int32_t mrc = MaterializeFinalOutputs(stream, h_meta, ctx, out_groups,
                                                d_rep_rows.As<uint32_t>(), soa, nullptr,
                                                /*use_welford_soa=*/ctx.has_any_var, result,
                                                tracker);
    if (mrc != TQEX_GAGG_OK) return mrc;
    result->partitions_processed = 0u;
    return TQEX_GAGG_OK;
}

// ---------------------------------------------------------------------------
// Variant A5: Bounded-VRAM Streaming Tile Radix-Partitioned GroupBy
// ---------------------------------------------------------------------------

int32_t RunA5RadixPartitioned(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                              TqexGroupAggResultDesc *result, int32_t device_id,
                              ScratchBudgetTracker &tracker) {
    (void)device_id;
    hipStream_t stream = nullptr;
    if (HipFail(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    struct StreamGuard {
        hipStream_t s;
        ~StreamGuard() {
            if (s) {
                (void)hipStreamSynchronize(s);
                (void)hipStreamDestroy(s);
            }
        }
    } sg{stream};

    DefaultStreamFence fence;
    if (!fence.Wait(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    if (ctx.row_count == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A5_RADIX_PARTITIONED, result);
    }

    PinnedHostBuf h_meta_buf;
    if (!h_meta_buf.Alloc(4096u)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    uint8_t *h_meta = h_meta_buf.As<uint8_t>();

    const uint64_t n = ctx.row_count;
    const uint64_t eff_budget =
        (plan->vram_budget_bytes > 0ULL) ? plan->vram_budget_bytes : (256ULL << 20);

    // Choose partition_bits (6..10 -> 64..1024 partitions) so each partition fits L2 & VRAM budget.
    uint32_t pbits = plan->partition_bits;
    if (pbits == 0u) {
        if (n <= 500000ULL) pbits = 6u;
        else if (n <= 2000000ULL) pbits = 7u;
        else pbits = 8u;
        while (pbits < 10u) {
            const uint64_t est_np = (n + (1ULL << pbits) - 1ULL) >> pbits;
            const uint64_t est_part_bytes =
                est_np * 12ULL + NextPow2(std::max<uint64_t>(64ULL, est_np * 2ULL)) * 12ULL +
                EstimateAggSoaBytes(ctx.aggs, est_np, false) + 65536ULL;
            if (est_part_bytes * 2ULL <= eff_budget && est_part_bytes <= (4ULL << 20)) break;
            ++pbits;
        }
    } else {
        pbits = std::max<uint32_t>(2u, std::min<uint32_t>(10u, pbits));
    }
    const uint32_t num_parts = 1u << pbits;

    uint32_t tile_rows = (plan->tile_rows > 0u) ? plan->tile_rows : 32768u;
    const uint64_t max_tile_by_budget =
        std::max<uint64_t>(1024ULL, (eff_budget / 8ULL) / 8ULL);
    if (static_cast<uint64_t>(tile_rows) > max_tile_by_budget) {
        tile_rows = static_cast<uint32_t>(max_tile_by_budget);
    }
    if (static_cast<uint64_t>(tile_rows) > n) tile_rows = static_cast<uint32_t>(n);

    // Phase 1: Stream input tiles on GPU -> bounded partitioned row-ID buckets on host.
    std::vector<std::vector<uint32_t>> h_buckets(num_parts);
    {
        DeviceBuf d_tile_part;
        DeviceBuf d_counts;
        DeviceBuf d_offsets;
        DeviceBuf d_cursors;
        DeviceBuf d_sorted;
        if (!d_tile_part.Alloc(static_cast<size_t>(tile_rows) * sizeof(uint16_t), &tracker) ||
            !d_counts.Alloc(static_cast<size_t>(num_parts) * sizeof(uint32_t), &tracker) ||
            !d_offsets.Alloc(static_cast<size_t>(num_parts + 1u) * sizeof(uint32_t), &tracker) ||
            !d_cursors.Alloc(static_cast<size_t>(num_parts) * sizeof(uint32_t), &tracker) ||
            !d_sorted.Alloc(static_cast<size_t>(tile_rows) * sizeof(uint32_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        PinnedHostBuf h_off_pin;
        PinnedHostBuf h_sorted_pin;
        if (!h_off_pin.Alloc(static_cast<size_t>(num_parts + 1u) * sizeof(uint32_t)) ||
            !h_sorted_pin.Alloc(static_cast<size_t>(tile_rows) * sizeof(uint32_t))) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        auto *h_off = h_off_pin.As<uint32_t>();
        auto *h_sorted = h_sorted_pin.As<uint32_t>();

        for (uint64_t start = 0ULL; start < n; start += tile_rows) {
            const uint64_t m = std::min<uint64_t>(static_cast<uint64_t>(tile_rows), n - start);
            if (HipFail(hipMemsetAsync(d_counts.ptr, 0,
                                       static_cast<size_t>(num_parts) * sizeof(uint32_t), stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            const uint32_t grid = std::max<uint32_t>(1u, GridBlocksFor(m));
            A5TileHistogramKernel<<<grid, kBlockThreads, 0, stream>>>(
                ctx.keys, ctx.aggs.global_filter, nullptr, start, m, 0u, num_parts - 1u,
                d_tile_part.As<uint16_t>(), d_counts.As<uint32_t>());
            A5SmallExclusiveSumKernel<<<1u, 1u, 0, stream>>>(
                d_counts.As<uint32_t>(), num_parts, d_offsets.As<uint32_t>(),
                d_cursors.As<uint32_t>());
            A5TileScatterKernel<<<grid, kBlockThreads, 0, stream>>>(
                nullptr, start, m, d_tile_part.As<uint16_t>(), d_cursors.As<uint32_t>(),
                d_sorted.As<uint32_t>());
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_off, d_offsets.ptr,
                                       static_cast<size_t>(num_parts + 1u) * sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            const uint32_t passing = h_off[num_parts];
            if (passing == 0u) continue;
            if (HipFail(hipMemcpyAsync(h_sorted, d_sorted.ptr,
                                       static_cast<size_t>(passing) * sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            for (uint32_t p = 0u; p < num_parts; ++p) {
                const uint32_t b = h_off[p];
                const uint32_t e = h_off[p + 1u];
                if (e > b) {
                    h_buckets[p].insert(h_buckets[p].end(), h_sorted + b, h_sorted + e);
                }
            }
        }
    } // Phase 1 device buffers freed completely here!

    // Phase 2: Reduce one L2-sized partition at a time inside strictly bounded scratch!
    uint64_t total_out_groups = 0ULL;
    uint32_t partitions_processed = 0u;
    std::vector<uint32_t> h_all_rep_rows;
    std::vector<std::vector<uint8_t>> h_agg_valid(ctx.aggs.num_aggs);
    std::vector<std::vector<uint32_t>> h_varchar_best(ctx.aggs.num_aggs);

    for (uint32_t p = 0u; p < num_parts; ++p) {
        if (h_buckets[p].empty()) continue;

        // Check whether skewed partition `p` needs 16-way sub-partitioning to stay within budget.
        const uint64_t np = h_buckets[p].size();
        const uint64_t est_need =
            np * 12ULL + NextPow2(std::max<uint64_t>(64ULL, np * 2ULL)) * 12ULL +
            EstimateAggSoaBytes(ctx.aggs, np, false) + 65536ULL;
        if (plan->vram_budget_bytes > 0ULL && est_need > (eff_budget * 3ULL) / 4ULL &&
            pbits + 4u <= 60u) {
            std::vector<std::vector<uint32_t>> sub_buckets;
            const int32_t src = SubPartitionBucketOnDevice(stream, h_meta, ctx, h_buckets[p], pbits,
                                                           4u, tile_rows, sub_buckets, tracker);
            if (src != TQEX_GAGG_OK) return src;
            h_buckets[p].clear();
            h_buckets[p].shrink_to_fit();
            for (auto &sb : sub_buckets) {
                if (sb.empty()) continue;
                const int32_t rrc = ReduceOnePartitionBounded(
                    stream, h_meta, ctx, sb, total_out_groups, result, h_all_rep_rows, h_agg_valid,
                    h_varchar_best, tracker);
                if (rrc != TQEX_GAGG_OK) return rrc;
                ++partitions_processed;
            }
        } else {
            const int32_t rrc = ReduceOnePartitionBounded(
                stream, h_meta, ctx, h_buckets[p], total_out_groups, result, h_all_rep_rows,
                h_agg_valid, h_varchar_best, tracker);
            if (rrc != TQEX_GAGG_OK) return rrc;
            h_buckets[p].clear();
            h_buckets[p].shrink_to_fit();
            ++partitions_processed;
        }
    }

    if (total_out_groups == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A5_RADIX_PARTITIONED, result);
    }

    // Finalize aggregate validity bitmasks & VARCHAR MIN/MAX outputs (bounded streaming scratch).
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = ctx.aggs.aggs[a];
        TqexTcrColumnView *dst = &result->out_agg_cols[a];
        if (IsMinMaxOp(ad.agg_op) && ad.val_col.dtype == TQEX_TCR_VARCHAR) {
            const int32_t vrc =
                A5StreamGatherVarchar(stream, ad.val_col, h_varchar_best[a], dst, tracker);
            if (vrc != TQEX_GAGG_OK) return vrc;
        } else {
            uint8_t has_nulls = 0u;
            const int32_t vrc =
                UploadPackedValidityMask(stream, h_agg_valid[a], dst->valid_bits, has_nulls);
            if (vrc != TQEX_GAGG_OK) return vrc;
            dst->row_count = total_out_groups;
            dst->has_nulls = has_nulls;
        }
    }

    // Materialize optional out_key_cols in bounded streaming chunks.
    if (result->out_key_cols != nullptr) {
        for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
            const int32_t krc =
                (ctx.keys.cols[k].dtype == TQEX_TCR_VARCHAR)
                    ? A5StreamGatherVarchar(stream, ctx.keys.cols[k], h_all_rep_rows,
                                            &result->out_key_cols[k], tracker)
                    : A5StreamGatherFixed(stream, ctx.keys.cols[k], h_all_rep_rows,
                                          &result->out_key_cols[k], tracker);
            if (krc != TQEX_GAGG_OK) return krc;
        }
    }

    result->out_num_groups = total_out_groups;
    result->executed_variant = TQEX_GAGG_VARIANT_A5_RADIX_PARTITIONED;
    result->spill_triggered = 0u;
    result->partitions_processed = partitions_processed;
    return TQEX_GAGG_OK;
}

} // namespace tqex_gagg
