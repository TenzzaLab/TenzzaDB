// SPDX-License-Identifier: Apache-2.0
// Partition workspace changes are licensed under LicenseRef-MITNAR-1.0.
// Variant A5 device kernels and bounded-scratch fixed/validity gather helpers.
#pragma once

#include "ops/agg/grouped_agg_internal.hpp"
#include "runtime/cancellation.hpp"

namespace tenzza::agg {
namespace a5_detail {

// ---------------------------------------------------------------------------
// Variant A5: Bounded-VRAM Streaming Tile Radix-Partitioned Kernels
// ---------------------------------------------------------------------------

__global__ void A5GlobalHistogramKernel(GaggKeySet keys, const uint64_t *global_filter,
                                        const uint32_t *d_src_rows_or_null, uint64_t num_rows,
                                        uint32_t bit_shift, uint32_t num_parts,
                                        uint16_t *d_row_part_or_null, uint32_t *d_part_counts,
                                        const volatile uint32_t *d_abort_flag = nullptr) {
    __shared__ uint32_t s_hist[1024u];
    const uint32_t tid = threadIdx.x, part_mask = num_parts - 1u;
    for (uint32_t p = tid; p < num_parts; p += kBlockThreads) s_hist[p] = 0u;
    __syncthreads();
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint32_t cancel_iter = 0u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; i < num_rows;
         i += stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u &&
            tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
            break;
        }
        const uint32_t r = d_src_rows_or_null ? d_src_rows_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            if (d_row_part_or_null != nullptr) d_row_part_or_null[i] = 0xFFFFu;
            continue;
        }
        const uint32_t p = static_cast<uint32_t>((HashKeyTuple(keys, r) >> bit_shift) & part_mask);
        if (d_row_part_or_null != nullptr) d_row_part_or_null[i] = static_cast<uint16_t>(p);
        const AggWarpMask peers = AggWarpMatchAnyU32(AggWarpActiveMask(), p);
        if (AggWarpPeerIsLeader(peers)) atomicAdd(&s_hist[p], AggWarpPopc(peers));
    }
    __syncthreads();
    for (uint32_t p = tid; p < num_parts; p += kBlockThreads) {
        if (s_hist[p] != 0u) atomicAdd(&d_part_counts[p], s_hist[p]);
    }
}

// Skew-resistant CTA-buffered scatter: <=512 global atomics total + warp-coalesced scatter.
__global__ void A5GlobalScatterKernel(GaggKeySet keys, const uint64_t *global_filter,
                                      const uint32_t *d_src_rows_or_null, uint64_t num_rows,
                                      uint32_t bit_shift, uint32_t part_mask,
                                      const uint16_t *d_row_part_or_null,
                                      uint32_t *d_part_cursors, uint32_t *d_out_rows,
                                      const volatile uint32_t *d_abort_flag = nullptr) {
    __shared__ uint32_t s_cnt[1024u], s_cur[1024u], s_aborted;
    const uint32_t tid = threadIdx.x, num_parts = part_mask + 1u;
    for (uint32_t p = tid; p < num_parts; p += kBlockThreads) s_cnt[p] = 0u;
    if (tid == 0u) s_aborted = 0u;
    __syncthreads();
    const uint64_t per_blk =
        (num_rows + static_cast<uint64_t>(gridDim.x) - 1ULL) / static_cast<uint64_t>(gridDim.x);
    const uint64_t blk_begin = static_cast<uint64_t>(blockIdx.x) * per_blk;
    const uint64_t blk_end =
        (blk_begin < num_rows)
            ? ((blk_begin + per_blk < num_rows) ? (blk_begin + per_blk) : num_rows)
            : blk_begin;
    auto load_part = [&](uint64_t i, uint32_t &r_out) -> uint32_t {
        r_out = d_src_rows_or_null ? d_src_rows_or_null[i] : static_cast<uint32_t>(i);
        if (d_row_part_or_null != nullptr) return static_cast<uint32_t>(d_row_part_or_null[i]);
        if (global_filter != nullptr && !RowIsValid(global_filter, r_out)) return 0xFFFFu;
        return static_cast<uint32_t>((HashKeyTuple(keys, r_out) >> bit_shift) & part_mask);
    };
    uint32_t cancel_iter = 0u;
    for (uint64_t base = blk_begin; base < blk_end; base += kBlockThreads, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 63u) == 0u) {
            __syncthreads();
            if (tid == 0u && tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
                s_aborted = 1u;
            }
            __syncthreads();
            if (s_aborted != 0u) return;
        }
        const uint64_t i = base + tid;
        if (i < blk_end) {
            uint32_t r_tmp = 0u;
            const uint32_t p = load_part(i, r_tmp);
            if (p != 0xFFFFu) {
                const AggWarpMask peers = AggWarpMatchAnyU32(AggWarpActiveMask(), p);
                if (AggWarpPeerIsLeader(peers)) atomicAdd(&s_cnt[p], AggWarpPopc(peers));
            }
        }
    }
    __syncthreads();
    for (uint32_t p = tid; p < num_parts; p += kBlockThreads) {
        const uint32_t c = s_cnt[p];
        s_cur[p] = (c != 0u) ? atomicAdd(&d_part_cursors[p], c) : 0u;
    }
    __syncthreads();
    for (uint64_t base = blk_begin; base < blk_end; base += kBlockThreads) {
        const uint64_t i = base + tid;
        if (i < blk_end) {
            uint32_t r = 0u;
            const uint32_t p = load_part(i, r);
            if (p != 0xFFFFu) {
                const AggWarpMask peers = AggWarpMatchAnyU32(AggWarpActiveMask(), p);
                const uint32_t lane = AggWarpLaneId(), leader = AggWarpFirstLane(peers);
                uint32_t wbase = (lane == leader) ? atomicAdd(&s_cur[p], AggWarpPopc(peers)) : 0u;
                wbase = AggWarpShflU32(peers, wbase, static_cast<int>(leader));
                d_out_rows[wbase + AggWarpPopc(peers & ((1ULL << lane) - 1ULL))] = r;
            }
        }
    }
}

__global__ void A5PackValidSliceKernel(const uint8_t *d_val_u8, uint64_t out_offset,
                                       uint64_t part_groups, uint64_t *dst_valid,
                                       uint32_t *d_any_null) {
    if (part_groups == 0ULL) return;
    const uint64_t out_end = out_offset + part_groups;
    const uint64_t w_start = out_offset >> 6u;
    const uint64_t w_end = (out_end - 1ULL) >> 6u;
    const uint64_t num_words = w_end - w_start + 1ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t k = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; k < num_words;
         k += stride) {
        const uint64_t w = w_start + k;
        const uint64_t w_base = w << 6u;
        uint64_t mask = 0ULL;
        uint32_t local_null = 0u;
        for (uint32_t b = 0u; b < 64u; ++b) {
            const uint64_t gi = w_base + b;
            if (gi >= out_offset && gi < out_end) {
                if (d_val_u8[gi - out_offset] != 0u) {
                    mask |= (1ULL << b);
                } else {
                    local_null = 1u;
                }
            }
        }
        if (dst_valid != nullptr && mask != 0ULL) {
            atomicOr(reinterpret_cast<unsigned long long *>(&dst_valid[w]),
                     static_cast<unsigned long long>(mask));
        }
        if (local_null != 0u && d_any_null != nullptr) {
            atomicOr(d_any_null, 1u);
        }
    }
}

__global__ void A5TileHistogramKernel(GaggKeySet keys, const uint64_t *global_filter,
                                      const uint32_t *d_src_rows_or_null, uint64_t base_row,
                                      uint64_t tile_len, uint32_t bit_shift, uint32_t part_mask,
                                      uint16_t *d_tile_part, uint32_t *d_part_counts,
                                      const volatile uint32_t *d_abort_flag = nullptr) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint32_t cancel_iter = 0u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < tile_len;
         i += stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u &&
            tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
            return;
        }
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
                                    uint32_t *d_cursors, uint32_t *d_sorted_rows,
                                    const volatile uint32_t *d_abort_flag = nullptr) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint32_t cancel_iter = 0u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < tile_len;
         i += stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u &&
            tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
            return;
        }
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
__global__ void A5GatherFixedValidKernel(GaggDeviceCol src, const uint32_t *row_ids,
                                         uint64_t count, uint64_t out_offset, T *dst_data,
                                         uint64_t *dst_valid, uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < count;
         base += block_stride) {
        const uint64_t i = base + threadIdx.x;
        uint8_t vf = 0u;
        if (i < count) {
            const uint32_t r = row_ids[i];
            const uint64_t dst_i = out_offset + i;
            if (r == kEmptyRowId || !ColRowValid(src, r)) {
                dst_data[dst_i] = T{};
            } else {
                T val = ReadFixedTyped<T>(src, r);
                if constexpr (std::is_same_v<T, float>) {
                    val = tenzza::runtime::semantics::CanonicalizeNaNF32(val);
                } else if constexpr (std::is_same_v<T, double>) {
                    val = tenzza::runtime::semantics::CanonicalizeNaNF64(val);
                }
                dst_data[dst_i] = val;
                vf = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, base, count,
                           dst_valid ? (dst_valid + (out_offset >> 6u)) : nullptr, d_any_null);
    }
}

__global__ void A5VarcharMetaAndValidKernel(GaggDeviceCol src, const uint32_t *row_ids,
                                            uint64_t count, uint64_t out_offset,
                                            uint32_t *d_lens_scan, uint32_t *dst_lens_or_null,
                                            uint64_t *dst_valid, uint32_t *d_any_null,
                                            uint64_t *d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint64_t local_b = 0ULL;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < count;
         base += block_stride) {
        const uint64_t i = base + tid;
        uint8_t vf = 0u;
        if (i < count) {
            const uint32_t r = row_ids[i];
            uint32_t len = 0u;
            if (r != kEmptyRowId && GetVarcharRowLenAndValid(src, r, len)) {
                vf = 1u;
                d_lens_scan[i] = len;
                if (dst_lens_or_null != nullptr) dst_lens_or_null[out_offset + i] = len;
                local_b += static_cast<uint64_t>(len);
            } else {
                d_lens_scan[i] = 0u;
                if (dst_lens_or_null != nullptr) dst_lens_or_null[out_offset + i] = 0u;
            }
        }
        PackBlockValidBits(s_valid, vf, base, count,
                           dst_valid ? (dst_valid + (out_offset >> 6u)) : nullptr, d_any_null);
    }
    if (blockIdx.x == 0u && tid == 0u) d_lens_scan[count] = 0u;
    s_bytes[tid] = local_b;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_bytes[tid] += s_bytes[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_bytes[0] != 0ULL) AtomicAddU64(d_total_bytes, s_bytes[0]);
}

__global__ void A5VarcharCopyVecKernel(GaggDeviceCol src, const uint32_t *row_ids,
                                       uint32_t *dst_offs, const uint32_t *d_lens,
                                       uint64_t count, uint64_t out_offset,
                                       uint32_t byte_bias, uint8_t *dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += stride) {
        const uint32_t off = dst_offs[out_offset + i] + byte_bias;
        if (byte_bias != 0u) dst_offs[out_offset + i] = off;
        const uint32_t len = d_lens[i];
        if (len != 0u) CopyVarcharRowBytes(src, row_ids[i], dst_chars, off, len);
    }
}

inline int32_t UploadPackedValidityMask(hipStream_t stream, const std::vector<uint8_t> &valid_flags,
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
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
    }
    return TENZZA_AGG_OK;
}

// Compute effective remaining scratch headroom from BOTH tracker.budget_bytes and live_ceiling.
inline uint64_t ComputeGatherHeadroomBytes(const ScratchBudgetTracker &tracker,
                                           uint64_t live_ceiling, bool &has_cap_out) {
    has_cap_out = false;
    uint64_t rem = std::numeric_limits<uint64_t>::max();
    if (tracker.budget_bytes > 0ULL) {
        const uint64_t trk_rem = (tracker.budget_bytes > tracker.current_bytes)
                                     ? (tracker.budget_bytes - tracker.current_bytes)
                                     : 0ULL;
        rem = std::min<uint64_t>(rem, trk_rem);
        has_cap_out = true;
    }
    if (live_ceiling < std::numeric_limits<uint64_t>::max()) {
        const uint64_t live_rem = (live_ceiling > tracker.current_bytes)
                                      ? (live_ceiling - tracker.current_bytes)
                                      : 0ULL;
        rem = std::min<uint64_t>(rem, live_rem / 2ULL);
        has_cap_out = true;
    }
    return rem;
}

// Single-pass GPU fixed-width key gather for A5 (1 GPU sync when headroom fits; bounded under pressure).
inline int32_t A5StreamGatherFixed(hipStream_t stream, const GaggDeviceCol &src,
                                   const std::vector<uint32_t> &h_row_ids,
                                   TenzzaColumnView *dst_out, ScratchBudgetTracker &tracker,
                                   uint64_t live_ceiling = std::numeric_limits<uint64_t>::max()) {
    const uint64_t n = h_row_ids.size();
    if (!dst_out->d_data) return TENZZA_AGG_ERR_INVALID_ARG;
    if (n == 0ULL) {
        dst_out->row_count = 0ULL;
        dst_out->has_nulls = 0u;
        return TENZZA_AGG_OK;
    }
    uint64_t batch_cap = n;
    bool has_cap = false;
    const uint64_t rem = ComputeGatherHeadroomBytes(tracker, live_ceiling, has_cap);
    if (has_cap) {
        const uint64_t need = AlignUp(static_cast<size_t>(n) * sizeof(uint32_t)) + 512ULL;
        if (need > rem) {
            const uint64_t fit = (rem > 4096ULL) ? ((rem - 4096ULL) / 4ULL) : 4096ULL;
            batch_cap = std::min<uint64_t>(
                n, std::max<uint64_t>(256ULL, (std::min<uint64_t>(n, fit) / 256ULL) * 256ULL));
        }
    }
    DeviceBuf d_rids, d_any_null;
    while (!d_rids.Alloc(static_cast<size_t>(batch_cap) * sizeof(uint32_t), &tracker) ||
           !d_any_null.Alloc(sizeof(uint32_t), &tracker)) {
        d_rids.Reset();
        d_any_null.Reset();
        if (batch_cap <= 256ULL) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        batch_cap = std::max<uint64_t>(256ULL, ((batch_cap >> 1u) / 256ULL) * 256ULL);
    }
    uint32_t h_null = 0u;
    StreamSyncGuard gather_guard;
    gather_guard.Arm(stream);
    if (HipFail(hipMemsetAsync(d_any_null.ptr, 0, sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    for (uint64_t off = 0ULL; off < n; off += batch_cap) {
        const uint64_t m = std::min<uint64_t>(batch_cap, n - off);
        if (HipFail(hipMemcpyAsync(d_rids.ptr, h_row_ids.data() + off,
                                   static_cast<size_t>(m) * sizeof(uint32_t),
                                   hipMemcpyHostToDevice, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        const uint32_t grid =
            std::min<uint32_t>(kMaxGridBlocks, std::max<uint32_t>(1u, GridBlocksFor(m)));
        auto launch = [&](auto tag) {
            using T = decltype(tag);
            A5GatherFixedValidKernel<T><<<grid, kBlockThreads, 0, stream>>>(
                src, d_rids.As<uint32_t>(), m, off, static_cast<T *>(dst_out->d_data),
                dst_out->d_valid_bits, d_any_null.As<uint32_t>());
        };
        switch (src.dtype) {
        case TENZZA_DTYPE_I8:   launch(int8_t{}); break;
        case TENZZA_DTYPE_I16:  launch(int16_t{}); break;
        case TENZZA_DTYPE_I32:  launch(int32_t{}); break;
        case TENZZA_DTYPE_I64:  launch(int64_t{}); break;
        case TENZZA_DTYPE_U8:
        case TENZZA_DTYPE_BOOL: launch(uint8_t{}); break;
        case TENZZA_DTYPE_U16:  launch(uint16_t{}); break;
        case TENZZA_DTYPE_U32:  launch(uint32_t{}); break;
        case TENZZA_DTYPE_U64:  launch(uint64_t{}); break;
        case TENZZA_DTYPE_F32:  launch(float{}); break;
        case TENZZA_DTYPE_F64:  launch(double{}); break;
        case TENZZA_DTYPE_I128: launch(TenzzaI128{}); break;
        default: return TENZZA_AGG_ERR_UNSUPPORTED;
        }
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        if (off + m < n && HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
    }
    if (HipFail(hipMemcpyAsync(&h_null, d_any_null.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    gather_guard.Disarm();
    dst_out->row_count = n;
    dst_out->has_nulls = (h_null != 0u) ? 1u : 0u;
    return TENZZA_AGG_OK;
}

} // namespace a5_detail
} // namespace tenzza::agg
