// SPDX-License-Identifier: Apache-2.0
// Partition workspace changes are licensed under LicenseRef-MITNAR-1.0.
// Variant A5 bounded-VRAM streaming tile radix-partitioned group-by kernels and host orchestrator.

#include "ops/agg/grouped_agg_internal.hpp"
#include "expr/jit_codegen/stage_launch_gpu.hpp"
#include "runtime/cancellation.hpp"
#include "runtime/runtime_policy.hpp"

namespace tenzza::agg {
namespace {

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
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; i < num_rows; i += stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u && tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) break;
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
    for (uint32_t p = tid; p < num_parts; p += kBlockThreads) if (s_hist[p] != 0u) atomicAdd(&d_part_counts[p], s_hist[p]);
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
    const uint64_t per_blk = (num_rows + static_cast<uint64_t>(gridDim.x) - 1ULL) / static_cast<uint64_t>(gridDim.x);
    const uint64_t blk_begin = static_cast<uint64_t>(blockIdx.x) * per_blk;
    const uint64_t blk_end = (blk_begin < num_rows) ? ((blk_begin + per_blk < num_rows) ? (blk_begin + per_blk) : num_rows) : blk_begin;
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
            if (tid == 0u && tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) s_aborted = 1u;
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
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u && tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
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
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u && tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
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
                if constexpr (std::is_same_v<T, float>) val = tenzza::runtime::semantics::CanonicalizeNaNF32(val);
                else if constexpr (std::is_same_v<T, double>) val = tenzza::runtime::semantics::CanonicalizeNaNF64(val);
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

int32_t UploadPackedValidityMask(hipStream_t stream, const std::vector<uint8_t> &valid_flags,
                                 uint64_t *dst_valid, uint8_t &has_nulls_out) {
    const uint64_t n = valid_flags.size();
    const uint64_t nwords = NumBitmaskWords(n);
    std::vector<uint64_t> words(static_cast<size_t>(nwords), 0ULL);
    bool any_null = false;
    for (uint64_t i = 0ULL; i < n; ++i) {
        if (valid_flags[static_cast<size_t>(i)] != 0u) words[static_cast<size_t>(i >> 6u)] |= (1ULL << (i & 63u));
        else any_null = true;
    }
    has_nulls_out = any_null ? 1u : 0u;
    if (dst_valid != nullptr && nwords > 0ULL) {
        if (HipFail(hipMemcpyAsync(dst_valid, words.data(), static_cast<size_t>(nwords) * sizeof(uint64_t),
                                   hipMemcpyHostToDevice, stream)) ||
            HipFail(hipStreamSynchronize(stream))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    return TENZZA_AGG_OK;
}

// Single-pass GPU VARCHAR gather using portable ExclusiveSum + vectorized copy (<= 2 GPU syncs total).
int32_t A5StreamGatherVarchar(hipStream_t stream, const GaggDeviceCol &src,
                              const std::vector<uint32_t> &h_row_ids, TenzzaColumnView *dst_out,
                              ScratchBudgetTracker &tracker) {
    const uint64_t n = h_row_ids.size();
    if (!dst_out->d_offs) return TENZZA_AGG_ERR_INVALID_ARG;
    if (n == 0ULL) {
        dst_out->row_count = 0ULL;
        dst_out->byte_count = 0ULL;
        dst_out->has_nulls = 0u;
        return HipFail(hipMemsetAsync(dst_out->d_offs, 0, sizeof(uint32_t), stream))
                   ? TENZZA_AGG_ERR_KERNEL_LAUNCH : TENZZA_AGG_OK;
    }
    constexpr uint64_t kMaxFlatVarcharCap = 0xF0000000ULL;
    const uint64_t out_cap = dst_out->byte_count;
    size_t scan_tmp_full = 0u;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(
            nullptr, scan_tmp_full, static_cast<const uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), static_cast<size_t>(n + 1ULL), nullptr))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    uint64_t batch_cap = n;
    if (tracker.budget_bytes > 0ULL) {
        const uint64_t rem = (tracker.budget_bytes > tracker.current_bytes)
                                 ? (tracker.budget_bytes - tracker.current_bytes) : 0ULL;
        const uint64_t full_need =
            AlignUp(static_cast<size_t>(n) * sizeof(uint32_t)) +
            AlignUp(static_cast<size_t>(n + 1ULL) * sizeof(uint32_t)) +
            AlignUp(std::max<size_t>(scan_tmp_full, kScratchAlign)) + 512ULL;
        if (full_need > rem) {
            const uint64_t fit = (rem > 65536ULL) ? ((rem - 65536ULL) / 16ULL) : 256ULL;
            batch_cap = std::min<uint64_t>(n, std::max<uint64_t>(256ULL, (std::min<uint64_t>(n, fit) / 256ULL) * 256ULL));
        }
    }
    size_t scan_tmp_bytes = scan_tmp_full;
    if (batch_cap < n && HipFail(tenzza::runtime::prim::ExclusiveSum(
            nullptr, scan_tmp_bytes, static_cast<const uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), static_cast<size_t>(batch_cap + 1ULL), nullptr))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    struct VmMeta { uint32_t any_null; uint32_t _pad; uint64_t total_bytes; };
    DeviceBuf d_rids, d_lens, d_scan_tmp, d_vm;
    while (!d_rids.Alloc(static_cast<size_t>(batch_cap) * sizeof(uint32_t), &tracker) ||
           !d_lens.Alloc(static_cast<size_t>(batch_cap + 1ULL) * sizeof(uint32_t), &tracker) ||
           !d_scan_tmp.Alloc(std::max<size_t>(scan_tmp_bytes, kScratchAlign), &tracker) ||
           !d_vm.Alloc(sizeof(VmMeta), &tracker)) {
        d_rids.Reset(); d_lens.Reset(); d_scan_tmp.Reset(); d_vm.Reset();
        if (batch_cap <= 1024ULL) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        batch_cap = std::max<uint64_t>(1024ULL, ((batch_cap >> 1u) / 256ULL) * 256ULL);
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(
                nullptr, scan_tmp_bytes, static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), static_cast<size_t>(batch_cap + 1ULL), nullptr)))
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    uint64_t running_bytes = 0ULL;
    uint32_t any_null_all = 0u;
    bool overflowed = false;
    bool copy_launched = false;
    for (uint64_t off = 0ULL; off < n; off += batch_cap) {
        const uint64_t m = std::min<uint64_t>(batch_cap, n - off);
        const uint32_t grid = std::min<uint32_t>(kMaxGridBlocks, std::max<uint32_t>(1u, GridBlocksFor(m)));
        if (HipFail(hipMemsetAsync(d_vm.ptr, 0, sizeof(VmMeta), stream)) ||
            HipFail(hipMemcpyAsync(d_rids.ptr, h_row_ids.data() + off,
                                   static_cast<size_t>(m) * sizeof(uint32_t),
                                   hipMemcpyHostToDevice, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        auto *vm_dev = d_vm.As<VmMeta>();
        A5VarcharMetaAndValidKernel<<<grid, kBlockThreads, 0, stream>>>(
            src, d_rids.As<uint32_t>(), m, off, d_lens.As<uint32_t>(), dst_out->d_lens,
            dst_out->d_valid_bits, &vm_dev->any_null, &vm_dev->total_bytes);
        size_t exec_tmp = d_scan_tmp.bytes;
        if (HipFail(hipGetLastError()) ||
            HipFail(tenzza::runtime::prim::ExclusiveSum(
                d_scan_tmp.ptr, exec_tmp, d_lens.As<uint32_t>(), dst_out->d_offs + off,
                static_cast<size_t>(m + 1ULL), stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        VmMeta hm{};
        if (HipFail(hipMemcpyAsync(&hm, d_vm.ptr, sizeof(VmMeta), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        any_null_all |= hm.any_null;
        const uint64_t prev_bytes = running_bytes;
        running_bytes += hm.total_bytes;
        if (running_bytes > kMaxFlatVarcharCap) {
            dst_out->byte_count = running_bytes;
            return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
        }
        if ((out_cap > 0ULL && running_bytes > out_cap) ||
            (running_bytes > 0ULL && !dst_out->d_data)) {
            overflowed = true;
            continue;
        }
        if (!overflowed && (hm.total_bytes > 0ULL || prev_bytes > 0ULL)) {
            A5VarcharCopyVecKernel<<<grid, kBlockThreads, 0, stream>>>(
                src, d_rids.As<uint32_t>(), dst_out->d_offs, d_lens.As<uint32_t>(), m, off,
                static_cast<uint32_t>(prev_bytes), static_cast<uint8_t *>(dst_out->d_data));
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            copy_launched = true;
        }
    }
    if (overflowed) {
        dst_out->byte_count = std::max<uint64_t>(running_bytes, out_cap + 1ULL);
        return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
    }
    if (batch_cap < n) {
        const uint32_t final_off = static_cast<uint32_t>(running_bytes);
        if (HipFail(hipMemcpyAsync(dst_out->d_offs + n, &final_off, sizeof(uint32_t),
                                   hipMemcpyHostToDevice, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        copy_launched = true;
    }
    if (copy_launched && HipFail(hipStreamSynchronize(stream))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    dst_out->row_count = n;
    dst_out->byte_count = running_bytes;
    dst_out->has_nulls = (any_null_all != 0u) ? 1u : 0u;
    return TENZZA_AGG_OK;
}

// Single-pass GPU fixed-width key gather for A5 (1 GPU sync when budget fits).
int32_t A5StreamGatherFixed(hipStream_t stream, const GaggDeviceCol &src,
                            const std::vector<uint32_t> &h_row_ids, TenzzaColumnView *dst_out,
                            ScratchBudgetTracker &tracker) {
    const uint64_t n = h_row_ids.size();
    if (!dst_out->d_data) return TENZZA_AGG_ERR_INVALID_ARG;
    if (n == 0ULL) { dst_out->row_count = 0ULL; dst_out->has_nulls = 0u; return TENZZA_AGG_OK; }
    uint64_t batch_cap = n;
    if (tracker.budget_bytes > 0ULL) {
        const uint64_t rem = (tracker.budget_bytes > tracker.current_bytes)
                                 ? (tracker.budget_bytes - tracker.current_bytes) : 0ULL;
        const uint64_t need = AlignUp(static_cast<size_t>(n) * sizeof(uint32_t)) + 512ULL;
        if (need > rem) {
            const uint64_t fit = (rem > 4096ULL) ? ((rem - 4096ULL) / 4ULL) : 256ULL;
            batch_cap = std::min<uint64_t>(n, std::max<uint64_t>(256ULL, (std::min<uint64_t>(n, fit) / 256ULL) * 256ULL));
        }
    }
    DeviceBuf d_rids, d_any_null;
    while (!d_rids.Alloc(static_cast<size_t>(batch_cap) * sizeof(uint32_t), &tracker) ||
           !d_any_null.Alloc(sizeof(uint32_t), &tracker)) {
        d_rids.Reset(); d_any_null.Reset();
        if (batch_cap <= 1024ULL) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        batch_cap = std::max<uint64_t>(1024ULL, ((batch_cap >> 1u) / 256ULL) * 256ULL);
    }
    if (HipFail(hipMemsetAsync(d_any_null.ptr, 0, sizeof(uint32_t), stream))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    for (uint64_t off = 0ULL; off < n; off += batch_cap) {
        const uint64_t m = std::min<uint64_t>(batch_cap, n - off);
        if (HipFail(hipMemcpyAsync(d_rids.ptr, h_row_ids.data() + off,
                                   static_cast<size_t>(m) * sizeof(uint32_t),
                                   hipMemcpyHostToDevice, stream))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        const uint32_t grid = std::min<uint32_t>(kMaxGridBlocks, std::max<uint32_t>(1u, GridBlocksFor(m)));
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
        if (off + m < n && HipFail(hipStreamSynchronize(stream))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    uint32_t h_null = 0u;
    if (HipFail(hipMemcpyAsync(&h_null, d_any_null.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    dst_out->row_count = n;
    dst_out->has_nulls = (h_null != 0u) ? 1u : 0u;
    return TENZZA_AGG_OK;
}

// Pure-GPU sub-partitioning of a skewed device partition slice (zero host row-ID bounce).
int32_t SubPartitionGpuOnDevice(hipStream_t stream, uint8_t *h_meta,
                                const GaggResolvedContext &ctx, const uint32_t *d_bucket_rows,
                                uint64_t np, uint32_t bit_shift, uint32_t sub_bits,
                                DeviceBuf &d_sub_rows_out, std::vector<uint32_t> &h_sub_off_out,
                                ScratchBudgetTracker &tracker) {
    const uint32_t sub_p = 1u << sub_bits;
    h_sub_off_out.assign(sub_p + 1u, 0u);
    if (np == 0ULL) return TENZZA_AGG_OK;

    DeviceBuf d_cnt;
    DeviceBuf d_off;
    DeviceBuf d_cur;
    if (!d_cnt.Alloc(static_cast<size_t>(sub_p) * sizeof(uint32_t), &tracker) ||
        !d_off.Alloc(static_cast<size_t>(sub_p + 1u) * sizeof(uint32_t), &tracker) ||
        !d_cur.Alloc(static_cast<size_t>(sub_p) * sizeof(uint32_t), &tracker) ||
        !d_sub_rows_out.Alloc(static_cast<size_t>(np) * sizeof(uint32_t), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_cnt.ptr, 0, static_cast<size_t>(sub_p) * sizeof(uint32_t),
                               stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    const uint32_t grid = std::min<uint32_t>(512u, std::max<uint32_t>(1u, GridBlocksFor(np)));
    A5GlobalHistogramKernel<<<grid, kBlockThreads, 0, stream>>>(
        ctx.keys, nullptr, d_bucket_rows, np, bit_shift, sub_p, nullptr, d_cnt.As<uint32_t>());
    A5SmallExclusiveSumKernel<<<1u, 1u, 0, stream>>>(
        d_cnt.As<uint32_t>(), sub_p, d_off.As<uint32_t>(), d_cur.As<uint32_t>());
    A5GlobalScatterKernel<<<grid, kBlockThreads, 0, stream>>>(
        ctx.keys, nullptr, d_bucket_rows, np, bit_shift, sub_p - 1u, nullptr,
        d_cur.As<uint32_t>(), d_sub_rows_out.As<uint32_t>());
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, d_off.ptr,
                               static_cast<size_t>(sub_p + 1u) * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        !SyncStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(h_sub_off_out.data(), h_meta,
                static_cast<size_t>(sub_p + 1u) * sizeof(uint32_t));
    return TENZZA_AGG_OK;
}

// Reduces one contiguous GPU partition slice `d_part_rows[0..np)` entirely on device (zero H2D/D2H
// row bounce; packs output validity directly into GPU bitmasks when `d_agg_any_null != nullptr`).
int32_t ReduceOnePartitionDevice(
    hipStream_t stream, uint8_t *h_meta, const GaggResolvedContext &ctx,
    const uint32_t *d_part_rows, uint64_t np, uint64_t &total_out_groups,
    TenzzaAggResultDesc *result, uint32_t *d_all_rep_rows_or_null,
    std::vector<uint32_t> *h_all_rep_rows_or_null, uint32_t *d_agg_any_null_or_null,
    std::vector<std::vector<uint8_t>> *h_agg_valid_or_null,
    const std::vector<uint32_t *> &d_varchar_best_ptrs,
    std::vector<std::vector<uint32_t>> *h_varchar_best_or_null, ScratchBudgetTracker &tracker,
    uint64_t live_ceiling, uint64_t initial_ht_cap_override = 0ULL, bool all_bin_keys = true,
    bool is_heavy_skew = false, const std::vector<uint32_t> *h_stream_rows = nullptr) {
    if (np == 0ULL) return TENZZA_AGG_OK;
    const bool host_chunked = (d_part_rows == nullptr && h_stream_rows != nullptr);
    if (d_part_rows == nullptr && !host_chunked) return TENZZA_AGG_ERR_INVALID_ARG;

    bool use_fused_cstar = IsPureFusedCountStar(ctx.aggs);
    bool fused_ma_has_vmm = false;
    bool use_fused_multi_agg =
        !use_fused_cstar && CanUseFusedInlineMultiAgg(ctx.aggs, fused_ma_has_vmm);
    GaggAggSet part_aggs = ctx.aggs;
    part_aggs.global_filter = nullptr;
    DeviceBuf d_row_slots;
    DeviceBuf d_flags;
    if (!d_flags.Alloc(sizeof(uint32_t) * 3u, &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    if (host_chunked && (!use_fused_cstar && (!use_fused_multi_agg || ctx.has_any_distinct || ctx.has_any_var))) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    DeviceBuf d_chunk_rows;
    uint64_t stream_chunk_cap = np;
    if (host_chunked) {
        const uint64_t avail = (live_ceiling > tracker.current_bytes) ? (live_ceiling - tracker.current_bytes) : 0ULL;
        stream_chunk_cap = std::min<uint64_t>(np, std::max<uint64_t>(16384ULL, (avail / 16ULL) / sizeof(uint32_t)));
        if (!d_chunk_rows.Alloc(static_cast<size_t>(stream_chunk_cap) * sizeof(uint32_t), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
    }
    if (!use_fused_cstar && (!use_fused_multi_agg || ctx.has_any_distinct)) {
        if (!d_row_slots.Alloc(static_cast<size_t>(np) * sizeof(uint32_t), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
    }

    const uint64_t max_ht = NextPow2(std::max<uint64_t>(128ULL, np * 4ULL));
    // Heavy skewed partitions start with a compact L2-resident HT (8K slots) rather than
    // NextPow2(np*2), preventing 16M-slot OOMs and memset/compact stalls under 90% single-key skew.
    const uint64_t raw_ht_cap = NextPow2(std::max<uint64_t>(64ULL, np * 2ULL));
    uint64_t ht_cap = (initial_ht_cap_override > 0ULL) ? initial_ht_cap_override
        : ((is_heavy_skew || np >= 65536ULL || (tracker.budget_bytes > 0ULL && raw_ht_cap > 8192ULL))
               ? std::min<uint64_t>(raw_ht_cap, 8192ULL) : raw_ht_cap);
    if (ht_cap > max_ht) return TENZZA_AGG_ERR_OVERFLOW;
    bool inline_pair32 = false;
    bool use_inline64 = CanUseInlineFixed64Key(ctx.keys, inline_pair32);
    bool use_inline128 = !use_inline64 && CanUseInlineFixed2Key128(ctx.keys);
    const ShortStrCompositePlan short_plan =
        (!use_inline64 && !use_inline128) ? BuildShortStrCompositePlan(ctx.keys, all_bin_keys)
                                          : ShortStrCompositePlan{};
    bool use_short_str128 =
        !use_inline64 && !use_inline128 && CanSpeculativelyUseShortStr128(ctx.keys, short_plan);
    DeviceBuf d_entries;
    DeviceBuf d_k0;
    DeviceBuf d_k1;
    DeviceBuf d_inline_keys;
    DeviceBuf d_inline_rep;
    DeviceBuf d_slot_cnt;
    DeviceBuf d_slot_soa_buf;
    AggSoaSet slot_soa{};
    // Slot-resident aggregate state is optional. Leave room for the
    // compact result state which can coexist with it before scatter.
    const auto fits_slot_state = [&](uint64_t bytes) {
        const uint64_t remaining = live_ceiling > tracker.current_bytes
            ? live_ceiling - tracker.current_bytes : 0ULL;
        return bytes <= remaining / 2ULL;
    };
    uint32_t part_groups = 0u;
    for (;;) {
        if (use_inline64) {
            const size_t per_slot = sizeof(uint64_t) + sizeof(uint32_t) +
                                    (use_fused_cstar ? sizeof(uint64_t) : sizeof(uint32_t));
            if (ht_cap >= 0xFFFFFFFFULL) {
                use_inline64 = false;
            } else if (tracker.budget_bytes > 0ULL) {
                size_t need_inline = 0u;
                if (!CheckedMul(static_cast<size_t>(ht_cap), per_slot, need_inline) ||
                    !tracker.CanReserve(need_inline + 65536u)) {
                    use_inline64 = false;
                }
            }
            if (use_inline64) {
                if (!d_inline_keys.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker) ||
                    !d_inline_rep.Alloc(static_cast<size_t>(ht_cap + 1ULL) * sizeof(uint32_t),
                                        &tracker)) {
                    d_inline_keys.Reset();
                    d_inline_rep.Reset();
                    use_inline64 = false;
                }
            }
        }
        if (!use_inline64 && (use_inline128 || use_short_str128)) {
            const size_t per_slot = 3u * sizeof(uint64_t) +
                                    (use_fused_cstar ? sizeof(uint64_t) : sizeof(uint32_t));
            if (ht_cap >= 0xFFFFFFFFULL) {
                use_inline128 = false;
                use_short_str128 = false;
            } else if (tracker.budget_bytes > 0ULL) {
                size_t need_128 = 0u;
                if (!CheckedMul(static_cast<size_t>(ht_cap), per_slot, need_128) ||
                    !tracker.CanReserve(need_128 + 65536u)) {
                    use_inline128 = false;
                    use_short_str128 = false;
                }
            }
            if (use_inline128 || use_short_str128) {
                if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker) ||
                    !d_k0.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker) ||
                    !d_k1.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker)) {
                    d_entries.Reset();
                    d_k0.Reset();
                    d_k1.Reset();
                    use_inline128 = false;
                    use_short_str128 = false;
                }
            }
        }
        if (!use_inline64 && !use_inline128 && !use_short_str128) {
            if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker)) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
        }
        if (use_fused_multi_agg) {
            bool ma_ok = (use_inline64 || !fused_ma_has_vmm) &&
                         (ht_cap <= kFusedMultiAggMaxCap);
            const uint64_t slot_soa_slots = use_inline64 ? (ht_cap + 1ULL) : ht_cap;
            const size_t slot_soa_bytes =
                ma_ok ? EstimateAggSoaBytes(part_aggs, slot_soa_slots, /*alloc_welford=*/false,
                                            /*skip_distinct=*/true)
                      : 0u;
            if (ma_ok && static_cast<uint64_t>(slot_soa_bytes) > kFusedMultiAggMaxSoaBytes) {
                ma_ok = false;
            }
            if (ma_ok && tracker.budget_bytes > 0ULL) {
                if (!tracker.CanReserve(static_cast<uint64_t>(slot_soa_bytes) + 65536ULL)) {
                    ma_ok = false;
                }
            } else if (ma_ok && slot_soa_bytes > (64ULL << 20)) {
                const uint64_t total_b = tenzza::runtime::hw::GetGpuDeviceProfile(-1).total_vram_bytes;
                if (total_b > 0ULL && static_cast<uint64_t>(slot_soa_bytes) > total_b / 16ULL) {
                    ma_ok = false;
                }
            }
            if (ma_ok && fits_slot_state(slot_soa_bytes) && d_slot_soa_buf.Alloc(slot_soa_bytes, &tracker)) {
                BumpAlloc sba(d_slot_soa_buf.As<uint8_t>(), d_slot_soa_buf.bytes);
                if (!AllocAndInitAggSoa(part_aggs, slot_soa_slots, sba, stream, slot_soa,
                                        /*alloc_welford=*/false, /*skip_distinct=*/true)) {
                    d_slot_soa_buf.Reset();
                    ma_ok = false;
                }
            } else {
                d_slot_soa_buf.Reset();
                ma_ok = false;
            }
            if (!ma_ok) {
                use_fused_multi_agg = false;
                if (!d_row_slots.ptr &&
                    !d_row_slots.Alloc(static_cast<size_t>(np) * sizeof(uint32_t), &tracker)) {
                    return TENZZA_AGG_ERR_DEVICE_ALLOC;
                }
            }
        }
        if (use_fused_cstar) {
            const size_t cnt_slots = static_cast<size_t>(use_inline64 ? (ht_cap + 1ULL) : ht_cap);
            if (!fits_slot_state(cnt_slots * sizeof(uint64_t)) ||
                !d_slot_cnt.Alloc(cnt_slots * sizeof(uint64_t), &tracker)) {
                use_fused_cstar = false;
                if (!d_row_slots.ptr &&
                    !d_row_slots.Alloc(static_cast<size_t>(np) * sizeof(uint32_t), &tracker)) {
                    return TENZZA_AGG_ERR_DEVICE_ALLOC;
                }
            }
        }
        auto *flags = d_flags.As<uint32_t>();
        const uint64_t max_probe = (ht_cap >= max_ht) ? ht_cap : std::min<uint64_t>(ht_cap, 256ULL);
        const auto &rprof = tenzza::runtime::hw::GetGpuDeviceProfile(-1);
        const uint32_t sm_grid_cap = is_heavy_skew
                                         ? std::max<uint32_t>(256u, rprof.multiprocessor_count * 8u)
                                         : kInsertMaxBlocks;
        const uint32_t igrid = std::min<uint32_t>(sm_grid_cap, std::max<uint32_t>(1u, GridBlocksFor(np)));
        if (use_fused_cstar) {
            const size_t cnt_slots = static_cast<size_t>(use_inline64 ? (ht_cap + 1ULL) : ht_cap);
            if (HipFail(hipMemsetAsync(d_slot_cnt.ptr, 0, cnt_slots * sizeof(uint64_t), stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        }
        if (host_chunked && !use_fused_cstar && !use_fused_multi_agg) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        uint32_t *ma_row_slots = ctx.has_any_distinct ? d_row_slots.As<uint32_t>() : nullptr;
        if (use_inline64) {
            const bool init_all_rep = KeysHaveFloatDType(ctx.keys);
            if (HipFail(hipMemsetAsync(d_inline_keys.ptr, 0xFF, static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
                HipFail(hipMemsetAsync(init_all_rep ? d_inline_rep.ptr : static_cast<void *>(d_inline_rep.As<uint32_t>() + ht_cap),
                                       0xFF, static_cast<size_t>(init_all_rep ? (ht_cap + 1ULL) : 1ULL) * sizeof(uint32_t), stream)) ||
                HipFail(hipMemsetAsync(d_flags.ptr, 0, sizeof(uint32_t) * 3u, stream))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        } else {
            if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF, static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
                HipFail(hipMemsetAsync(d_flags.ptr, 0, sizeof(uint32_t) * 3u, stream))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        const uint64_t step_n = host_chunked ? stream_chunk_cap : np;
        for (uint64_t co = 0ULL; co < np; co += step_n) {
            const uint64_t cm = std::min<uint64_t>(step_n, np - co);
            const uint32_t *c_rows = d_part_rows;
            uint32_t c_grid = igrid;
            if (host_chunked) {
                if (HipFail(hipMemcpyAsync(d_chunk_rows.ptr, h_stream_rows->data() + co,
                                           static_cast<size_t>(cm) * sizeof(uint32_t),
                                           hipMemcpyHostToDevice, stream))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                c_rows = d_chunk_rows.As<uint32_t>();
                c_grid = std::min<uint32_t>(sm_grid_cap, std::max<uint32_t>(1u, GridBlocksFor(cm)));
            }
            bool ins_ok = false;
            if (use_inline64) {
                ins_ok = LaunchA4InsertInline64(
                    stream, c_grid, ctx.keys, part_aggs, nullptr, c_rows, cm,
                    d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(),
                    use_fused_cstar ? d_slot_cnt.As<uint64_t>() : nullptr,
                    use_fused_multi_agg ? &slot_soa : nullptr, ht_cap, max_probe,
                    use_fused_multi_agg ? ma_row_slots : (use_fused_cstar ? nullptr : d_row_slots.As<uint32_t>()),
                    &flags[0], inline_pair32, use_fused_cstar, use_fused_multi_agg, fused_ma_has_vmm);
            } else if (use_inline128 || use_short_str128) {
                ins_ok = use_short_str128
                    ? LaunchA4InsertShortStr128(
                          stream, c_grid, ctx.keys, short_plan, part_aggs, nullptr, c_rows, cm,
                          d_entries.As<uint64_t>(), d_k0.As<uint64_t>(), d_k1.As<uint64_t>(),
                          use_fused_cstar ? d_slot_cnt.As<uint64_t>() : nullptr,
                          use_fused_multi_agg ? &slot_soa : nullptr, ht_cap - 1ULL, max_probe,
                          use_fused_multi_agg ? ma_row_slots : (use_fused_cstar ? nullptr : d_row_slots.As<uint32_t>()),
                          &flags[0], &flags[2], use_fused_cstar, use_fused_multi_agg)
                    : LaunchA4InsertInline128(
                          stream, c_grid, ctx.keys, part_aggs, nullptr, c_rows, cm,
                          d_entries.As<uint64_t>(), d_k0.As<uint64_t>(), d_k1.As<uint64_t>(),
                          use_fused_cstar ? d_slot_cnt.As<uint64_t>() : nullptr,
                          use_fused_multi_agg ? &slot_soa : nullptr, ht_cap - 1ULL, max_probe,
                          use_fused_multi_agg ? ma_row_slots : (use_fused_cstar ? nullptr : d_row_slots.As<uint32_t>()),
                          &flags[0], use_fused_cstar, use_fused_multi_agg);
            } else {
                ins_ok = use_fused_multi_agg
                    ? LaunchA4InsertRowsMultiAgg(stream, c_grid, ctx.keys, part_aggs, c_rows, cm,
                                                 d_entries.As<uint64_t>(), slot_soa, ht_cap - 1ULL,
                                                 max_probe, ma_row_slots, &flags[0], fused_ma_has_vmm)
                    : LaunchA4InsertRows(stream, c_grid, ctx.keys, nullptr, c_rows, cm,
                                         d_entries.As<uint64_t>(),
                                         use_fused_cstar ? d_slot_cnt.As<uint64_t>() : nullptr,
                                         ht_cap - 1ULL, max_probe,
                                         use_fused_cstar ? nullptr : d_row_slots.As<uint32_t>(),
                                         &flags[0], use_fused_cstar);
            }
            if (!ins_ok) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            if (host_chunked && co + cm < np && !SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        const bool cnt_ok = use_inline64
            ? LaunchA4CountOccupiedInline64(stream, std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                            d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), ht_cap, &flags[1])
            : LaunchA4CountOccupiedSlots(stream, std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                         d_entries.As<uint64_t>(), ht_cap, &flags[1]);
        if (!cnt_ok) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        uint32_t h_f[3] = {0u, 0u, 0u};
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_meta, flags, sizeof(uint32_t) * 3u, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(h_f, h_meta, sizeof(h_f));
        if (use_short_str128 && h_f[2] != 0u) {
            d_entries.Reset();
            d_k0.Reset();
            d_k1.Reset();
            d_slot_cnt.Reset();
            d_slot_soa_buf.Reset();
            use_short_str128 = false;
            use_fused_multi_agg =
                !use_fused_cstar && CanUseFusedInlineMultiAgg(ctx.aggs, fused_ma_has_vmm) &&
                !fused_ma_has_vmm;
            if (!use_fused_cstar && (!use_fused_multi_agg || ctx.has_any_distinct) &&
                !d_row_slots.ptr &&
                !d_row_slots.Alloc(static_cast<size_t>(np) * sizeof(uint32_t), &tracker)) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
            continue;
        }
        if (h_f[0] != 0u) {
            d_entries.Reset();
            d_k0.Reset();
            d_k1.Reset();
            d_inline_keys.Reset();
            d_inline_rep.Reset();
            d_slot_cnt.Reset();
            d_slot_soa_buf.Reset();
            const uint64_t gshift = (is_heavy_skew && ht_cap <= max_ht / 4ULL) ? 2u : 1u;
            ht_cap <<= gshift;
            if (ht_cap > max_ht) return TENZZA_AGG_ERR_OVERFLOW;
            continue;
        }
        part_groups = h_f[1];
        break;
    }
    d_chunk_rows.Reset();

    if (part_groups == 0u) return TENZZA_AGG_OK;
    if (total_out_groups + static_cast<uint64_t>(part_groups) > result->capacity_groups) {
        result->out_num_groups = total_out_groups + static_cast<uint64_t>(part_groups);
        return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
    }

    DeviceBuf d_rep_rows;
    if (!d_rep_rows.Alloc(static_cast<size_t>(part_groups) * sizeof(uint32_t), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, part_groups, /*alloc_welford=*/false);
    DeviceBuf d_soa_buf;
    if (!d_soa_buf.Alloc(soa_bytes, &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    BumpAlloc ba(d_soa_buf.As<uint8_t>(), d_soa_buf.bytes);
    AggSoaSet soa{};
    if (!AllocAndInitAggSoa(ctx.aggs, part_groups, ba, stream, soa, /*alloc_welford=*/false)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }

    DeviceBuf d_slot_gid;
    StreamSyncGuard part_guard;
    const bool eager_free = (tracker.budget_bytes > 0ULL);
    auto *flags = d_flags.As<uint32_t>();
    if (HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 3u, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    part_guard.Arm(stream);
    if (use_fused_cstar) {
        const uint32_t cgrid = std::max<uint32_t>(1u, GridBlocksFor(ht_cap));
        const bool ok_c =
            use_inline64
                ? LaunchA4CompactInline64WithCount(
                      stream, cgrid, d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(),
                      d_slot_cnt.As<uint64_t>(), ht_cap, d_rep_rows.As<uint32_t>(),
                      soa.ptrs[0].u64_a, &flags[1])
                : LaunchA4CompactSlotsWithCount(stream, cgrid, d_entries.As<uint64_t>(),
                                                d_slot_cnt.As<uint64_t>(), ht_cap,
                                                d_rep_rows.As<uint32_t>(), soa.ptrs[0].u64_a,
                                                &flags[1]);
        if (!ok_c) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        if (eager_free) {
            if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            part_guard.Disarm();
            d_inline_keys.Reset();
            d_inline_rep.Reset();
            d_entries.Reset();
            d_k0.Reset();
            d_k1.Reset();
            d_slot_cnt.Reset();
        }
    } else if (use_fused_multi_agg) {
        if (ctx.has_any_var) {
            const int32_t vrc =
                use_inline64
                    ? LaunchInline64VarPass2(stream, ctx.keys, part_aggs, nullptr, d_part_rows, np,
                                             d_inline_keys.As<uint64_t>(), ht_cap, slot_soa)
                    : (use_short_str128
                           ? LaunchShortStr128VarPass2(stream, ctx.keys, short_plan, part_aggs,
                                                       nullptr, d_part_rows, np,
                                                       d_entries.As<uint64_t>(),
                                                       d_k0.As<uint64_t>(), d_k1.As<uint64_t>(),
                                                       ht_cap, slot_soa)
                           : (use_inline128
                                  ? LaunchInline128VarPass2(stream, ctx.keys, part_aggs, nullptr,
                                                            d_part_rows, np,
                                                            d_entries.As<uint64_t>(),
                                                            d_k0.As<uint64_t>(),
                                                            d_k1.As<uint64_t>(), ht_cap, slot_soa)
                                  : LaunchGenericVarPass2(stream, ctx.keys, part_aggs, nullptr,
                                                          d_part_rows, np,
                                                          d_entries.As<uint64_t>(), ht_cap,
                                                          slot_soa)));
            if (vrc != TENZZA_AGG_OK) return vrc;
        }
        if (ctx.has_any_distinct) {
            const size_t slot_gid_count =
                static_cast<size_t>(use_inline64 ? (ht_cap + 1ULL) : ht_cap);
            if (!d_slot_gid.Alloc(slot_gid_count * sizeof(uint32_t), &tracker)) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
        }
        const uint32_t cgrid = std::max<uint32_t>(1u, GridBlocksFor(ht_cap));
        const bool ok_m =
            use_inline64
                ? LaunchA4CompactInline64MultiAgg(
                      stream, cgrid, part_aggs, d_inline_keys.As<uint64_t>(),
                      d_inline_rep.As<uint32_t>(), slot_soa, ht_cap,
                      ctx.has_any_distinct ? d_slot_gid.As<uint32_t>() : nullptr,
                      d_rep_rows.As<uint32_t>(), soa, &flags[1])
                : LaunchA4CompactSlotsMultiAgg(
                      stream, cgrid, part_aggs, d_entries.As<uint64_t>(), slot_soa, ht_cap,
                      ctx.has_any_distinct ? d_slot_gid.As<uint32_t>() : nullptr,
                      d_rep_rows.As<uint32_t>(), soa, &flags[1]);
        if (!ok_m) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        if (eager_free) {
            if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            part_guard.Disarm();
            d_inline_keys.Reset();
            d_inline_rep.Reset();
            d_entries.Reset();
            d_k0.Reset();
            d_k1.Reset();
            d_slot_soa_buf.Reset();
        }
        if (ctx.has_any_distinct) {
            const uint32_t *d_fused_sg = nullptr;
            if (eager_free) {
                const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(np));
                if (!LaunchMapSlotsToGids(stream, rgrid, d_row_slots.As<uint32_t>(),
                                          d_slot_gid.As<uint32_t>(), np,
                                          d_row_slots.As<uint32_t>())) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                part_guard.Arm(stream);
                if (!SyncAndReset(stream, d_slot_gid)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                part_guard.Disarm();
            } else {
                d_fused_sg = d_slot_gid.As<uint32_t>();
            }
            for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
                if (ctx.aggs.aggs[a].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) continue;
                const int32_t drc = ComputeCountDistinctForGroups(
                    stream, h_meta, ctx.aggs.aggs[a], nullptr, d_part_rows,
                    d_row_slots.As<uint32_t>(), np, part_groups, soa.ptrs[a].u64_a, tracker,
                    d_fused_sg);
                if (drc != TENZZA_AGG_OK) return drc;
            }
            if (eager_free) {
                if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                part_guard.Disarm();
                d_row_slots.Reset();
            }
        }
    } else {
        const size_t slot_gid_count = static_cast<size_t>(use_inline64 ? (ht_cap + 1ULL) : ht_cap);
        if (!d_slot_gid.Alloc(slot_gid_count * sizeof(uint32_t), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        if (use_inline64) {
            if (!LaunchA4CompactInline64Slots(stream, std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                              d_inline_keys.As<uint64_t>(),
                                              d_inline_rep.As<uint32_t>(), ht_cap,
                                              d_slot_gid.As<uint32_t>(), d_rep_rows.As<uint32_t>(),
                                              &flags[1])) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            if (eager_free) {
                if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                part_guard.Disarm();
                d_inline_keys.Reset();
                d_inline_rep.Reset();
            }
        } else {
            if (!LaunchA4CompactSlots(stream, std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                      d_entries.As<uint64_t>(), ht_cap, d_slot_gid.As<uint32_t>(),
                                      d_rep_rows.As<uint32_t>(), &flags[1])) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            if (eager_free) {
                if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                part_guard.Disarm();
                d_entries.Reset();
                d_k0.Reset();
                d_k1.Reset();
            }
        }

        const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(np));
        const uint32_t agrid = std::min<uint32_t>(kAggCombMaxBlocks, rgrid);
        if (HasAnyNonDistinctAgg(part_aggs)) {
            if (!LaunchA4AggregateRows(stream, agrid, part_aggs, d_part_rows,
                                       d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), np,
                                       part_groups, soa)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            part_guard.Arm(stream);
        }

        if (ctx.has_any_var) {
            if (!LaunchA4VariancePass2(stream, agrid, part_aggs, d_part_rows,
                                       d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), np,
                                       soa)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            part_guard.Arm(stream);
        }

        if (ctx.has_any_distinct) {
            const uint32_t *d_fused_sg = nullptr;
            if (eager_free) {
                if (!LaunchMapSlotsToGids(stream, rgrid, d_row_slots.As<uint32_t>(),
                                          d_slot_gid.As<uint32_t>(), np,
                                          d_row_slots.As<uint32_t>())) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                part_guard.Arm(stream);
                if (!SyncAndReset(stream, d_slot_gid)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                part_guard.Disarm();
            } else {
                d_fused_sg = d_slot_gid.As<uint32_t>();
            }
            for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
                if (ctx.aggs.aggs[a].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) continue;
                const int32_t drc = ComputeCountDistinctForGroups(
                    stream, h_meta, ctx.aggs.aggs[a], nullptr, d_part_rows,
                    d_row_slots.As<uint32_t>(), np, part_groups, soa.ptrs[a].u64_a, tracker,
                    d_fused_sg);
                if (drc != TENZZA_AGG_OK) return drc;
            }
            if (eager_free) {
                if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                part_guard.Disarm();
                d_row_slots.Reset();
            }
        } else if (eager_free) {
            if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            part_guard.Disarm();
            d_slot_gid.Reset();
            d_row_slots.Reset();
        }
    }

    // Persist partition representative row IDs directly on GPU (or host fallback if budget-bound).
    if (d_all_rep_rows_or_null != nullptr) {
        if (HipFail(hipMemcpyAsync(d_all_rep_rows_or_null + total_out_groups, d_rep_rows.ptr,
                                   static_cast<size_t>(part_groups) * sizeof(uint32_t),
                                   hipMemcpyDeviceToDevice, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        part_guard.Arm(stream);
    } else if (h_all_rep_rows_or_null != nullptr) {
        const size_t prev_sz = h_all_rep_rows_or_null->size();
        h_all_rep_rows_or_null->resize(prev_sz + part_groups);
        if (HipFail(hipMemcpyAsync(h_all_rep_rows_or_null->data() + prev_sz, d_rep_rows.ptr,
                                   static_cast<size_t>(part_groups) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        part_guard.Arm(stream);
    }
    if (result->d_rep_row_ids_out != nullptr &&
        result->d_rep_row_ids_out != d_all_rep_rows_or_null) {
        if (HipFail(hipMemcpyAsync(result->d_rep_row_ids_out + total_out_groups, d_rep_rows.ptr,
                                   static_cast<size_t>(part_groups) * sizeof(uint32_t),
                                   hipMemcpyDeviceToDevice, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        part_guard.Arm(stream);
    }
    if (eager_free) {
        if (!SyncAndReset(stream, d_rep_rows)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        part_guard.Disarm();
    }

    // Write each aggregate's partition slice directly into result->out_agg_cols[a] at total_out_groups.
    DeviceBuf d_val_u8;
    if (!d_val_u8.Alloc(static_cast<size_t>(part_groups), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(&flags[2], 0, sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    part_guard.Arm(stream);
    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(part_groups));
    const uint64_t w_start = total_out_groups >> 6u;
    const uint64_t w_end = (total_out_groups + static_cast<uint64_t>(part_groups) - 1ULL) >> 6u;
    const uint32_t vgrid = std::max<uint32_t>(1u, GridBlocksFor(w_end - w_start + 1ULL));

    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = ctx.aggs.aggs[a];
        if (IsVarcharMinMaxAgg(ad)) {
            if (d_varchar_best_ptrs[a] != nullptr) {
                if (HipFail(hipMemcpyAsync(d_varchar_best_ptrs[a] + total_out_groups,
                                           soa.ptrs[a].row_id,
                                           static_cast<size_t>(part_groups) * sizeof(uint32_t),
                                           hipMemcpyDeviceToDevice, stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            } else if (h_varchar_best_or_null != nullptr) {
                const size_t vsz = (*h_varchar_best_or_null)[a].size();
                (*h_varchar_best_or_null)[a].resize(vsz + part_groups);
                if (HipFail(hipMemcpyAsync((*h_varchar_best_or_null)[a].data() + vsz,
                                           soa.ptrs[a].row_id,
                                           static_cast<size_t>(part_groups) * sizeof(uint32_t),
                                           hipMemcpyDeviceToHost, stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            }
            continue;
        }
        TenzzaColumnView *dst = &result->out_agg_cols[a];
        if (!dst->d_data) return TENZZA_AGG_ERR_INVALID_ARG;
        A5WritePartitionAggSliceKernel<<<ggrid, kBlockThreads, 0, stream>>>(
            ad, soa.ptrs[a], part_groups, total_out_groups, dst->d_data, dst->dtype,
            d_val_u8.As<uint8_t>(), &flags[2]);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        if (d_agg_any_null_or_null != nullptr) {
            A5PackValidSliceKernel<<<vgrid, kBlockThreads, 0, stream>>>(
                d_val_u8.As<uint8_t>(), total_out_groups, part_groups, dst->d_valid_bits,
                &d_agg_any_null_or_null[a]);
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        } else if (h_agg_valid_or_null != nullptr) {
            const size_t asz = (*h_agg_valid_or_null)[a].size();
            (*h_agg_valid_or_null)[a].resize(asz + part_groups);
            if (HipFail(hipMemcpyAsync((*h_agg_valid_or_null)[a].data() + asz, d_val_u8.ptr,
                                       static_cast<size_t>(part_groups), hipMemcpyDeviceToHost,
                                       stream)) ||
                !SyncStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        }
    }

    uint32_t h_ovf = 0u;
    if (HipFail(hipMemcpyAsync(h_meta, &flags[2], sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        !SyncStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    part_guard.Disarm();
    std::memcpy(&h_ovf, h_meta, sizeof(uint32_t));
    if (h_ovf != 0u) return TENZZA_AGG_ERR_OVERFLOW;

    total_out_groups += static_cast<uint64_t>(part_groups);
    return TENZZA_AGG_OK;
}

// ---------------------------------------------------------------------------
// Batched Multi-Partition GPU Reduction for A5 (bounded VRAM, minimal host syncs)
// ---------------------------------------------------------------------------

constexpr uint32_t kA5MaxBatchParts = 64u;

template <int kKeyMode, bool kFusedCount>
__global__ void A5BatchInsertKernel(
    GaggKeySet keys, InlineKeyPackPlan kp, ShortStrCompositePlan sp, const uint32_t *d_batch_rows,
    const A5BatchPartDesc *d_parts, uint64_t *d_main, uint32_t *d_inline_rep,
    uint64_t *d_k0, uint64_t *d_k1, uint64_t *d_slot_cnt, uint32_t *d_row_slots,
    uint32_t *d_part_ovf, uint32_t *d_str_ovf = nullptr,
    const volatile uint32_t *d_abort_flag = nullptr) {
    (void)kp; (void)sp; (void)d_inline_rep; (void)d_k0; (void)d_k1; (void)d_slot_cnt; (void)d_row_slots; (void)d_str_ovf;
    __shared__ uint32_t s_comb_slot[kFusedCount ? kFusedCountCombSlots : 1u];
    __shared__ uint64_t s_comb_cnt[kFusedCount ? kFusedCountCombSlots : 1u];
    __shared__ GaggKeySet s_keys;
    if (threadIdx.x == 0u) s_keys = keys;
    if constexpr (kFusedCount) FusedCountCombInit(s_comb_slot, s_comb_cnt);
    else __syncthreads();

    const uint32_t b = blockIdx.y;
    const A5BatchPartDesc pd = d_parts[b];
    const uint64_t np = static_cast<uint64_t>(pd.row_end - pd.row_begin);
    if (np == 0ULL) return;

    uint64_t *d_p_main = d_main + pd.ht_off;
    uint32_t *d_p_rep = (kKeyMode == 1) ? (d_inline_rep + pd.slot_off) : nullptr;
    uint64_t *d_p_k0 = (kKeyMode == 2 || kKeyMode == 3) ? (d_k0 + pd.ht_off) : nullptr;
    uint64_t *d_p_k1 = (kKeyMode == 2 || kKeyMode == 3) ? (d_k1 + pd.ht_off) : nullptr;
    uint64_t *d_p_cnt = kFusedCount ? (d_slot_cnt + pd.slot_off) : nullptr;
    uint32_t *d_p_ovf = &d_part_ovf[b];
    const uint64_t cap = pd.ht_cap, cap_mask = cap - 1ULL, max_probe = pd.max_probe;
    const uint32_t slot_base = static_cast<uint32_t>(pd.slot_off);
    const bool track_min_rep = KeysHaveFloatDType(s_keys);

    uint64_t rb = 0ULL, re = 0ULL;
    ComputeBlockRowChunk(np, rb, re);

    bool has_prev = false, aborted = false;
    uint64_t prev_k0 = 0ULL, prev_k1 = 0ULL, prev_run = 0ULL;
    uint32_t prev_row = kEmptyRowId, prev_slot = kEmptyRowId, iter = 0u;
    VNativeSegCursor seg_cur{}; (void)seg_cur; (void)prev_k1; (void)prev_row;
    std::conditional_t<kKeyMode == 3, VNativeSegSlot, uint8_t> str_seg_slot{}; (void)str_seg_slot;

    for (uint64_t li = rb + threadIdx.x; li < re; li += kBlockThreads, ++iter) {
        if (((kKeyMode == 0 || (iter & 15u) == 0u) &&
             (*reinterpret_cast<const volatile uint32_t *>(d_p_ovf) != 0u ||
              (kKeyMode == 3 && *reinterpret_cast<const volatile uint32_t *>(d_str_ovf) != 0u))) ||
            (iter > 0u && (iter & 1023u) == 0u && tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag))) {
            aborted = true; break;
        }
        const uint32_t wi = pd.row_begin + static_cast<uint32_t>(li);
        const uint32_t r = d_batch_rows[wi];
        uint32_t matched = kEmptyRowId;

        if constexpr (kKeyMode == 1) {
            const uint64_t key = LoadInlineFixed64KeyWithPlan(s_keys, kp, r);
            if (has_prev && key == prev_k0) {
                if (track_min_rep) AtomicMinInlineRep(&d_p_rep[prev_slot], r);
                if constexpr (kFusedCount) { ++prev_run; continue; }
                matched = prev_slot;
            } else {
                if constexpr (kFusedCount) if (prev_run != 0ULL) { FusedCountCombAdd(s_comb_slot, s_comb_cnt, d_p_cnt, prev_slot, prev_run); prev_run = 0ULL; }
                if (key == kEmptyInlineKey) {
                    const uint32_t sent = static_cast<uint32_t>(cap);
                    if (track_min_rep) AtomicMinInlineRep(&d_p_rep[sent], r);
                    else if (*reinterpret_cast<const volatile uint32_t *>(&d_p_rep[sent]) == kEmptyRowId) (void)atomicCAS(&d_p_rep[sent], kEmptyRowId, r);
                    matched = sent;
                } else {
                    uint64_t sl = tenzza::common::hash::SplitMix64(key) & cap_mask;
                    for (uint64_t step = 0ULL; step < max_probe; ++step) {
                        const uint64_t cur = AtomicLoadU64(&d_p_main[sl]);
                        if (cur == key) { if (track_min_rep) AtomicMinInlineRep(&d_p_rep[sl], r); matched = static_cast<uint32_t>(sl); break; }
                        if (cur == kEmptyInlineKey) {
                            const uint64_t prev = AtomicCasU64(&d_p_main[sl], kEmptyInlineKey, key);
                            if (prev == kEmptyInlineKey) { if (track_min_rep) AtomicMinInlineRep(&d_p_rep[sl], r); else d_p_rep[sl] = r; matched = static_cast<uint32_t>(sl); break; }
                            if (prev == key) { if (track_min_rep) AtomicMinInlineRep(&d_p_rep[sl], r); matched = static_cast<uint32_t>(sl); break; }
                        }
                        sl = (sl + 1ULL) & cap_mask;
                    }
                }
                if (matched == kEmptyRowId) { atomicOr(d_p_ovf, 1u); aborted = true; break; }
                has_prev = true; prev_k0 = key; prev_slot = matched;
                if constexpr (kFusedCount) { prev_run = 1ULL; continue; }
            }
        } else if constexpr (kKeyMode == 2 || kKeyMode == 3) {
            uint64_t k0 = 0ULL, k1 = 0ULL;
            if constexpr (kKeyMode == 3) {
                if (!TryPackShortStrComposite128Dev(s_keys, sp, r, &str_seg_slot, k0, k1)) {
                    atomicOr(d_str_ovf, 1u);
                    atomicOr(d_p_ovf, 1u);
                    aborted = true;
                    break;
                }
            } else {
                LoadInlineFixed128KeyWithPlan(s_keys, kp, r, k0, k1);
            }
            if (has_prev && k0 == prev_k0 && k1 == prev_k1) {
                if (track_min_rep) AtomicMinEntryRowU64(&d_p_main[prev_slot], r);
                if constexpr (kFusedCount) { ++prev_run; continue; }
                matched = prev_slot;
            } else {
                if constexpr (kFusedCount) if (prev_run != 0ULL) { FusedCountCombAdd(s_comb_slot, s_comb_cnt, d_p_cnt, prev_slot, prev_run); prev_run = 0ULL; }
                matched = PreAggProbeGlobalInline128<kKeyMode == 3>(
                    s_keys, kp, d_p_main, d_p_k0, d_p_k1, cap_mask, max_probe, k0, k1, r, d_p_ovf,
                    track_min_rep, (kKeyMode == 3) ? &sp : nullptr);
                if (matched == kEmptyRowId) { aborted = true; break; }
                has_prev = true; prev_k0 = k0; prev_k1 = k1; prev_slot = matched;
                if constexpr (kFusedCount) { prev_run = 1ULL; continue; }
            }
        } else {
            const uint64_t h64 = FastHashKeyWithCursor(s_keys, r, seg_cur);
            if (has_prev && h64 == prev_k0 && FastKeyTuplesEqualWithCursor(s_keys, prev_row, r, seg_cur)) {
                if (r < prev_row && track_min_rep) { AtomicMinEntryRowU64(&d_p_main[prev_slot], r); prev_row = r; }
                if constexpr (kFusedCount) { ++prev_run; continue; }
                matched = prev_slot;
            } else {
                if constexpr (kFusedCount) if (prev_run != 0ULL) { FusedCountCombAdd(s_comb_slot, s_comb_cnt, d_p_cnt, prev_slot, prev_run); prev_run = 0ULL; }
                matched = ProbeOrInsertKeySlot(s_keys, r, h64, d_p_main, cap_mask, max_probe, &seg_cur);
                if (matched == kEmptyRowId) { atomicOr(d_p_ovf, 1u); aborted = true; break; }
                has_prev = true; prev_k0 = h64; prev_row = r; prev_slot = matched;
                if constexpr (kFusedCount) { prev_run = 1ULL; continue; }
            }
        }
        if constexpr (!kFusedCount) d_row_slots[wi] = slot_base + matched;
    }

    if constexpr (kFusedCount) {
        if (!aborted && prev_run != 0ULL) FusedCountCombAdd(s_comb_slot, s_comb_cnt, d_p_cnt, prev_slot, prev_run);
        FusedCountCombFlush(s_comb_slot, s_comb_cnt, d_p_cnt, d_p_ovf);
    }
}

template <int kKeyMode>
__global__ void A5BatchCountOccupiedKernel(
    const A5BatchPartDesc *d_parts, const uint64_t *d_main, const uint32_t *d_inline_rep,
    const uint32_t *d_part_ovf, uint32_t *d_part_ng) {
    (void)d_inline_rep;
    const uint32_t b = blockIdx.y;
    if (d_part_ovf[b] != 0u) return;
    const A5BatchPartDesc pd = d_parts[b];
    const uint64_t cap = pd.ht_cap, *d_p_main = d_main + pd.ht_off;
    __shared__ uint32_t s_cnt[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t acc = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; sl < cap; sl += stride) {
        if constexpr (kKeyMode == 1) { if (d_p_main[sl] != kEmptyInlineKey) ++acc; }
        else { if (d_p_main[sl] != kEmptyEntryU64) ++acc; }
    }
    if constexpr (kKeyMode == 1)
        if (blockIdx.x == 0u && tid == 0u && d_inline_rep[pd.slot_off + cap] != kEmptyRowId) ++acc;
    s_cnt[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) { if (tid < s) s_cnt[tid] += s_cnt[tid + s]; __syncthreads(); }
    if (tid == 0u && s_cnt[0] != 0u) atomicAdd(&d_part_ng[b], s_cnt[0]);
}

template <int kKeyMode, bool kFusedCount>
__global__ void A5BatchCompactKernel(
    const A5BatchPartDesc *d_parts, const uint64_t *d_main, const uint32_t *d_inline_rep,
    const uint64_t *d_slot_cnt, const uint32_t *d_part_ovf, uint32_t *d_slot_gid,
    uint32_t *d_rep_rows, uint64_t *d_counts_out, uint32_t *d_cursor) {
    (void)d_inline_rep; (void)d_slot_cnt; (void)d_slot_gid; (void)d_counts_out;
    const uint32_t b = blockIdx.y;
    if (d_part_ovf[b] != 0u) return;
    const A5BatchPartDesc pd = d_parts[b];
    const uint64_t cap = pd.ht_cap, *d_p_main = d_main + pd.ht_off;
    const uint32_t *d_p_rep = (kKeyMode == 1) ? (d_inline_rep + pd.slot_off) : nullptr;
    const uint64_t *d_p_cnt = kFusedCount ? (d_slot_cnt + pd.slot_off) : nullptr;
    uint32_t *d_p_gid = (!kFusedCount) ? (d_slot_gid + pd.slot_off) : nullptr;
    __shared__ uint32_t s_scan[kBlockThreads], s_chunk[17], s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < cap; base += block_stride) {
        const uint64_t sl = base + tid;
        const uint64_t ent = (sl < cap) ? d_p_main[sl] : kEmptyEntryU64;
        const bool active = (sl < cap) && ((kKeyMode == 1) ? (ent != kEmptyInlineKey) : (ent != kEmptyEntryU64));
        const uint32_t g = BlockCompactAlloc256(active ? 1u : 0u, d_cursor, s_scan, s_chunk, s_base);
        if (active) {
            if constexpr (!kFusedCount) d_p_gid[sl] = g;
            d_rep_rows[g] = (kKeyMode == 1) ? d_p_rep[sl] : static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
            if constexpr (kFusedCount) d_counts_out[g] = d_p_cnt[sl];
        }
    }
    if constexpr (kKeyMode == 1) {
        if (blockIdx.x == 0u && tid == 0u && d_p_rep[cap] != kEmptyRowId) {
            const uint32_t g = atomicAdd(d_cursor, 1u);
            if constexpr (!kFusedCount) d_p_gid[cap] = g;
            d_rep_rows[g] = d_p_rep[cap];
            if constexpr (kFusedCount) d_counts_out[g] = d_p_cnt[cap];
        }
    }
}

// Reduces a contiguous batch of B <= kA5MaxBatchParts partitions in 2 host syncs total
// (1 after batched Insert+Count, 1 after batched Compact+Aggregate+Finalize), retrying only
// overflowed partitions individually via ReduceOnePartitionDevice with doubled ht_cap.
int32_t ReducePartitionBatchDevice(
    hipStream_t stream, uint8_t *h_meta, const GaggResolvedContext &ctx, int &key_mode,
    const InlineKeyPackPlan &kp, const ShortStrCompositePlan &sp, const uint32_t *d_batch_rows,
    uint64_t batch_rows, const std::vector<A5BatchPartDesc> &h_parts, uint64_t total_ht_slots,
    uint64_t total_slot_stride, uint32_t sm_cnt, uint64_t &total_out_groups,
    uint32_t &partitions_processed, TenzzaAggResultDesc *result, uint32_t *d_all_rep_rows_or_null,
    std::vector<uint32_t> *h_all_rep_rows_or_null, uint32_t *d_agg_any_null,
    const std::vector<uint32_t *> &d_varchar_best_ptrs,
    std::vector<std::vector<uint32_t>> *h_varchar_best_or_null, ScratchBudgetTracker &tracker,
    uint64_t live_ceiling, const volatile uint32_t *d_cancel_flag) {
    const uint32_t batch_b = static_cast<uint32_t>(h_parts.size());
    if (batch_b == 0u || batch_rows == 0ULL) return TENZZA_AGG_OK;

    const bool use_fused_cstar = IsPureFusedCountStar(ctx.aggs);
    bool fused_ma_has_vmm = false;
    const bool can_fused_ma =
        !use_fused_cstar && !ctx.has_any_var && CanUseFusedInlineMultiAgg(ctx.aggs, fused_ma_has_vmm);
    GaggAggSet part_aggs = ctx.aggs;
    part_aggs.global_filter = nullptr;
    const bool eager_free = (tracker.budget_bytes > 0ULL);

    uint64_t max_np = 0ULL, max_ht_cap = 0ULL;
    for (uint32_t b = 0u; b < batch_b; ++b) {
        max_np = std::max<uint64_t>(max_np, static_cast<uint64_t>(h_parts[b].row_end - h_parts[b].row_begin));
        max_ht_cap = std::max<uint64_t>(max_ht_cap, h_parts[b].ht_cap);
    }

    std::vector<uint32_t> overflowed_parts;
    for (int ss_try = 0; ss_try < 2; ++ss_try) {
        overflowed_parts.clear();
        DeviceBuf d_parts, d_meta, d_main, d_inline_rep, d_k0, d_k1, d_slot_cnt, d_slot_soa_buf, d_row_slots;
        AggSoaSet slot_soa{};
        const size_t meta_u32 = static_cast<size_t>(batch_b) * 2u + 3u;
        if (!d_parts.Alloc(static_cast<size_t>(batch_b) * sizeof(A5BatchPartDesc), &tracker) ||
            !d_meta.Alloc(meta_u32 * sizeof(uint32_t), &tracker) ||
            !d_main.Alloc(static_cast<size_t>(total_ht_slots) * sizeof(uint64_t), &tracker))
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        if (key_mode == 1 && !d_inline_rep.Alloc(static_cast<size_t>(total_slot_stride) * sizeof(uint32_t), &tracker))
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        if ((key_mode == 2 || key_mode == 3) &&
            (!d_k0.Alloc(static_cast<size_t>(total_ht_slots) * sizeof(uint64_t), &tracker) ||
             !d_k1.Alloc(static_cast<size_t>(total_ht_slots) * sizeof(uint64_t), &tracker)))
            return TENZZA_AGG_ERR_DEVICE_ALLOC;

        bool use_fused_ma = false;
        if (can_fused_ma && (key_mode == 1 || !fused_ma_has_vmm) &&
            total_slot_stride <= kFusedMultiAggMaxCap) {
            const size_t sbytes = EstimateAggSoaBytes(part_aggs, total_slot_stride, false, true);
            const uint64_t rem = (live_ceiling > tracker.current_bytes)
                                     ? (live_ceiling - tracker.current_bytes)
                                     : 0ULL;
            if (static_cast<uint64_t>(sbytes) <= std::min<uint64_t>(128ULL << 20, rem / 2ULL) &&
                (tracker.budget_bytes == 0ULL || tracker.CanReserve(sbytes + 65536ULL)) &&
                d_slot_soa_buf.Alloc(sbytes, &tracker)) {
                BumpAlloc sba(d_slot_soa_buf.As<uint8_t>(), d_slot_soa_buf.bytes);
                if (AllocAndInitAggSoa(part_aggs, total_slot_stride, sba, stream, slot_soa, false, true)) {
                    use_fused_ma = true;
                } else {
                    d_slot_soa_buf.Reset();
                }
            }
        }
        if (use_fused_cstar) {
            if (!d_slot_cnt.Alloc(static_cast<size_t>(total_slot_stride) * sizeof(uint64_t), &tracker))
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
        } else if ((!use_fused_ma || ctx.has_any_distinct) &&
                   !d_row_slots.Alloc(static_cast<size_t>(batch_rows) * sizeof(uint32_t), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }

        StreamSyncGuard batch_guard;
        batch_guard.Arm(stream);
        if (!StageH2DAsync(d_parts.ptr, h_parts.data(), static_cast<size_t>(batch_b) * sizeof(A5BatchPartDesc), stream) ||
            HipFail(hipMemsetAsync(d_meta.ptr, 0, meta_u32 * sizeof(uint32_t), stream)) ||
            HipFail(hipMemsetAsync(d_main.ptr, 0xFF, static_cast<size_t>(total_ht_slots) * sizeof(uint64_t), stream)) ||
            (key_mode == 1 && HipFail(hipMemsetAsync(d_inline_rep.ptr, 0xFF, static_cast<size_t>(total_slot_stride) * sizeof(uint32_t), stream))) ||
            (use_fused_cstar && HipFail(hipMemsetAsync(d_slot_cnt.ptr, 0, static_cast<size_t>(total_slot_stride) * sizeof(uint64_t), stream))))
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;

        uint32_t *d_part_ovf = d_meta.As<uint32_t>(), *d_part_ng = d_part_ovf + batch_b;
        uint32_t *d_str_ovf = d_part_ng + batch_b, *d_cursor = d_str_ovf + 1u, *d_agg_ovf = d_cursor + 1u;
        const uint32_t iblocks = std::max<uint32_t>(1u, std::min<uint32_t>((sm_cnt * 2u + batch_b - 1u) / batch_b, std::max<uint32_t>(1u, GridBlocksFor(max_np))));
        const uint32_t cblocks = std::max<uint32_t>(1u, std::min<uint32_t>((sm_cnt * 4u + batch_b - 1u) / batch_b, std::max<uint32_t>(1u, GridBlocksFor(max_ht_cap))));
        const dim3 igrid(iblocks, batch_b, 1u), cgrid(cblocks, batch_b, 1u);

        uint32_t *d_rep_p = d_inline_rep.ptr ? d_inline_rep.As<uint32_t>() : nullptr;
        uint64_t *d_k0_p = d_k0.ptr ? d_k0.As<uint64_t>() : nullptr, *d_k1_p = d_k1.ptr ? d_k1.As<uint64_t>() : nullptr;
        if (use_fused_ma) {
            if (!LaunchA5BatchInsertMultiAgg(
                    stream, igrid, key_mode, ctx.keys, kp, sp, part_aggs, d_batch_rows,
                    d_parts.As<A5BatchPartDesc>(), d_main.As<uint64_t>(), d_rep_p, d_k0_p, d_k1_p,
                    slot_soa, ctx.has_any_distinct ? d_row_slots.As<uint32_t>() : nullptr,
                    d_part_ovf, (key_mode == 3) ? d_str_ovf : nullptr, fused_ma_has_vmm, batch_rows,
                    d_cancel_flag)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            if (key_mode == 1) A5BatchCountOccupiedKernel<1><<<cgrid, kBlockThreads, 0, stream>>>(d_parts.As<A5BatchPartDesc>(), d_main.As<uint64_t>(), d_rep_p, d_part_ovf, d_part_ng);
            else A5BatchCountOccupiedKernel<0><<<cgrid, kBlockThreads, 0, stream>>>(d_parts.As<A5BatchPartDesc>(), d_main.As<uint64_t>(), d_rep_p, d_part_ovf, d_part_ng);
        } else {
            auto launch_insert_and_count = [&](auto km_tag) {
                constexpr int kM = decltype(km_tag)::value;
                if (use_fused_cstar)
                    A5BatchInsertKernel<kM, true><<<igrid, kBlockThreads, 0, stream>>>(ctx.keys, kp, sp, d_batch_rows, d_parts.As<A5BatchPartDesc>(), d_main.As<uint64_t>(), d_rep_p, d_k0_p, d_k1_p, d_slot_cnt.As<uint64_t>(), nullptr, d_part_ovf, d_str_ovf, d_cancel_flag);
                else
                    A5BatchInsertKernel<kM, false><<<igrid, kBlockThreads, 0, stream>>>(ctx.keys, kp, sp, d_batch_rows, d_parts.As<A5BatchPartDesc>(), d_main.As<uint64_t>(), d_rep_p, d_k0_p, d_k1_p, nullptr, d_row_slots.As<uint32_t>(), d_part_ovf, d_str_ovf, d_cancel_flag);
                A5BatchCountOccupiedKernel<kM><<<cgrid, kBlockThreads, 0, stream>>>(d_parts.As<A5BatchPartDesc>(), d_main.As<uint64_t>(), d_rep_p, d_part_ovf, d_part_ng);
            };
            if (key_mode == 1) launch_insert_and_count(std::integral_constant<int, 1>{});
            else if (key_mode == 2) launch_insert_and_count(std::integral_constant<int, 2>{});
            else if (key_mode == 3) launch_insert_and_count(std::integral_constant<int, 3>{});
            else launch_insert_and_count(std::integral_constant<int, 0>{});
        }

        const size_t poll_bytes = (static_cast<size_t>(batch_b) * 2u + 1u) * sizeof(uint32_t);
        if (HipFail(hipGetLastError()) || HipFail(hipMemcpyAsync(h_meta, d_part_ovf, poll_bytes, hipMemcpyDeviceToHost, stream)) || !SyncStream(stream))
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        batch_guard.Disarm();
        if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;

        uint32_t h_poll[kA5MaxBatchParts * 2u + 1u];
        std::memcpy(h_poll, h_meta, poll_bytes);
        if (key_mode == 3 && h_poll[batch_b * 2u] != 0u) {
            key_mode = 0;
            continue;
        }
        uint64_t batch_groups = 0ULL;
        uint32_t ok_parts = 0u;
        for (uint32_t b = 0u; b < batch_b; ++b) {
            if (h_poll[b] != 0u) overflowed_parts.push_back(b);
            else { batch_groups += static_cast<uint64_t>(h_poll[batch_b + b]); ++ok_parts; }
        }
        if (total_out_groups + batch_groups > result->capacity_groups) {
            result->out_num_groups = total_out_groups + batch_groups;
            return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
        }

        if (batch_groups > 0ULL) {
            DeviceBuf d_rep_rows, d_soa_buf, d_slot_gid;
            const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, batch_groups, /*alloc_welford=*/false);
            if (!d_rep_rows.Alloc(static_cast<size_t>(batch_groups) * sizeof(uint32_t), &tracker) ||
                !d_soa_buf.Alloc(soa_bytes, &tracker))
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            BumpAlloc ba(d_soa_buf.As<uint8_t>(), d_soa_buf.bytes);
            AggSoaSet soa{};
            if (!AllocAndInitAggSoa(ctx.aggs, batch_groups, ba, stream, soa, /*alloc_welford=*/false))
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            if (((!use_fused_cstar && !use_fused_ma) || (use_fused_ma && ctx.has_any_distinct)) &&
                !d_slot_gid.Alloc(static_cast<size_t>(total_slot_stride) * sizeof(uint32_t), &tracker))
                return TENZZA_AGG_ERR_DEVICE_ALLOC;

            batch_guard.Arm(stream);
            if (use_fused_ma) {
                if (!LaunchA5BatchCompactMultiAgg(
                        stream, cgrid, key_mode, part_aggs, d_parts.As<A5BatchPartDesc>(),
                        d_main.As<uint64_t>(), d_rep_p, slot_soa, d_part_ovf,
                        ctx.has_any_distinct ? d_slot_gid.As<uint32_t>() : nullptr,
                        d_rep_rows.As<uint32_t>(), soa, d_cursor)) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            } else {
                auto launch_compact = [&](auto km_tag) {
                    constexpr int kM = decltype(km_tag)::value;
                    if (use_fused_cstar)
                        A5BatchCompactKernel<kM, true><<<cgrid, kBlockThreads, 0, stream>>>(d_parts.As<A5BatchPartDesc>(), d_main.As<uint64_t>(), d_rep_p, d_slot_cnt.As<uint64_t>(), d_part_ovf, nullptr, d_rep_rows.As<uint32_t>(), soa.ptrs[0].u64_a, d_cursor);
                    else
                        A5BatchCompactKernel<kM, false><<<cgrid, kBlockThreads, 0, stream>>>(d_parts.As<A5BatchPartDesc>(), d_main.As<uint64_t>(), d_rep_p, nullptr, d_part_ovf, d_slot_gid.As<uint32_t>(), d_rep_rows.As<uint32_t>(), nullptr, d_cursor);
                };
                if (key_mode == 1) launch_compact(std::integral_constant<int, 1>{});
                else if (key_mode == 2 || key_mode == 3) launch_compact(std::integral_constant<int, 2>{});
                else launch_compact(std::integral_constant<int, 0>{});
            }
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

            if (eager_free) {
                if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                batch_guard.Disarm();
                d_main.Reset(); d_inline_rep.Reset(); d_k0.Reset(); d_k1.Reset(); d_slot_cnt.Reset(); d_slot_soa_buf.Reset();
            }

            if (!use_fused_cstar && (!use_fused_ma || ctx.has_any_distinct)) {
                batch_guard.Arm(stream);
                for (uint32_t ob_idx : overflowed_parts) {
                    const uint32_t ob = h_parts[ob_idx].row_begin, oe = h_parts[ob_idx].row_end;
                    if (oe > ob && HipFail(hipMemsetAsync(d_row_slots.As<uint32_t>() + ob, 0xFF, static_cast<size_t>(oe - ob) * sizeof(uint32_t), stream)))
                        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(batch_rows));
                const uint32_t agrid = std::min<uint32_t>(kAggCombMaxBlocks, rgrid);
                if (!use_fused_ma && HasAnyNonDistinctAgg(part_aggs)) {
                    if (!LaunchA4AggregateRows(stream, agrid, part_aggs, d_batch_rows, d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), batch_rows, batch_groups, soa))
                        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    batch_guard.Arm(stream);
                }
                if (!use_fused_ma && ctx.has_any_var) {
                    if (!LaunchA4VariancePass2(stream, agrid, part_aggs, d_batch_rows, d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), batch_rows, soa))
                        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    batch_guard.Arm(stream);
                }
                if (ctx.has_any_distinct) {
                    const uint32_t *d_fused_sg = nullptr;
                    if (eager_free) {
                        if (!LaunchMapSlotsToGids(stream, rgrid, d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), batch_rows, d_row_slots.As<uint32_t>()))
                            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                        batch_guard.Arm(stream);
                        if (!SyncAndReset(stream, d_slot_gid)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                        batch_guard.Disarm();
                    } else {
                        d_fused_sg = d_slot_gid.As<uint32_t>();
                    }
                    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
                        if (ctx.aggs.aggs[a].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) continue;
                        const int32_t drc = ComputeCountDistinctForGroups(stream, h_meta, ctx.aggs.aggs[a], nullptr, d_batch_rows, d_row_slots.As<uint32_t>(), batch_rows, batch_groups, soa.ptrs[a].u64_a, tracker, d_fused_sg);
                        if (drc != TENZZA_AGG_OK) return drc;
                    }
                    if (eager_free) { if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH; batch_guard.Disarm(); d_row_slots.Reset(); }
                } else if (eager_free) {
                    if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    batch_guard.Disarm(); d_slot_gid.Reset(); d_row_slots.Reset();
                }
            }

            if (d_all_rep_rows_or_null != nullptr) {
                if (HipFail(hipMemcpyAsync(d_all_rep_rows_or_null + total_out_groups, d_rep_rows.ptr, static_cast<size_t>(batch_groups) * sizeof(uint32_t), hipMemcpyDeviceToDevice, stream)))
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                batch_guard.Arm(stream);
            } else if (h_all_rep_rows_or_null != nullptr) {
                const size_t prev_sz = h_all_rep_rows_or_null->size();
                h_all_rep_rows_or_null->resize(prev_sz + static_cast<size_t>(batch_groups));
                if (HipFail(hipMemcpyAsync(h_all_rep_rows_or_null->data() + prev_sz, d_rep_rows.ptr, static_cast<size_t>(batch_groups) * sizeof(uint32_t), hipMemcpyDeviceToHost, stream)))
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                batch_guard.Arm(stream);
            }
            if (result->d_rep_row_ids_out != nullptr && result->d_rep_row_ids_out != d_all_rep_rows_or_null) {
                if (HipFail(hipMemcpyAsync(result->d_rep_row_ids_out + total_out_groups, d_rep_rows.ptr, static_cast<size_t>(batch_groups) * sizeof(uint32_t), hipMemcpyDeviceToDevice, stream)))
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                batch_guard.Arm(stream);
            }
            if (eager_free) { if (!SyncAndReset(stream, d_rep_rows)) return TENZZA_AGG_ERR_KERNEL_LAUNCH; batch_guard.Disarm(); }

            DeviceBuf d_val_u8;
            if (!d_val_u8.Alloc(static_cast<size_t>(batch_groups), &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
            batch_guard.Arm(stream);
            const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(batch_groups));
            const uint64_t w_start = total_out_groups >> 6u, w_end = (total_out_groups + batch_groups - 1ULL) >> 6u;
            const uint32_t vgrid = std::max<uint32_t>(1u, GridBlocksFor(w_end - w_start + 1ULL));
            for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
                const GaggAggDesc &ad = ctx.aggs.aggs[a];
                if (IsVarcharMinMaxAgg(ad)) {
                    if (d_varchar_best_ptrs[a] != nullptr) {
                        if (HipFail(hipMemcpyAsync(d_varchar_best_ptrs[a] + total_out_groups, soa.ptrs[a].row_id, static_cast<size_t>(batch_groups) * sizeof(uint32_t), hipMemcpyDeviceToDevice, stream)))
                            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    } else if (h_varchar_best_or_null != nullptr) {
                        const size_t vsz = (*h_varchar_best_or_null)[a].size();
                        (*h_varchar_best_or_null)[a].resize(vsz + static_cast<size_t>(batch_groups));
                        if (HipFail(hipMemcpyAsync((*h_varchar_best_or_null)[a].data() + vsz, soa.ptrs[a].row_id, static_cast<size_t>(batch_groups) * sizeof(uint32_t), hipMemcpyDeviceToHost, stream)))
                            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    }
                    continue;
                }
                TenzzaColumnView *dst = &result->out_agg_cols[a];
                if (!dst->d_data) return TENZZA_AGG_ERR_INVALID_ARG;
                A5WritePartitionAggSliceKernel<<<ggrid, kBlockThreads, 0, stream>>>(ad, soa.ptrs[a], batch_groups, total_out_groups, dst->d_data, dst->dtype, d_val_u8.As<uint8_t>(), d_agg_ovf);
                if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                A5PackValidSliceKernel<<<vgrid, kBlockThreads, 0, stream>>>(d_val_u8.As<uint8_t>(), total_out_groups, batch_groups, dst->d_valid_bits, &d_agg_any_null[a]);
                if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }

            uint32_t h_ovf = 0u;
            if (HipFail(hipMemcpyAsync(h_meta, d_agg_ovf, sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) || !SyncStream(stream))
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            batch_guard.Disarm();
            std::memcpy(&h_ovf, h_meta, sizeof(uint32_t));
            if (h_ovf != 0u) return TENZZA_AGG_ERR_OVERFLOW;
            total_out_groups += batch_groups;
        }
        partitions_processed += ok_parts;
        break;
    } // Release all batch HT/SoA scratch before retrying any overflowed partitions.

    for (uint32_t ob_idx : overflowed_parts) {
        if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
        const A5BatchPartDesc &pd = h_parts[ob_idx];
        const int32_t rrc = ReduceOnePartitionDevice(
            stream, h_meta, ctx, d_batch_rows + pd.row_begin, static_cast<uint64_t>(pd.row_end - pd.row_begin),
            total_out_groups, result, d_all_rep_rows_or_null, h_all_rep_rows_or_null, d_agg_any_null,
            nullptr, d_varchar_best_ptrs, h_varchar_best_or_null, tracker, live_ceiling, pd.ht_cap << 1u);
        if (rrc != TENZZA_AGG_OK) return rrc;
        ++partitions_processed;
    }
    return TENZZA_AGG_OK;
}

// Host-spilled fallback wrapper for extreme tight VRAM budgets where N*4B exceeds VRAM budget/2.
// Uploads full partition when it fits, else streams chunks into ReduceOnePartitionDevice's persistent HT.
int32_t ReduceOnePartitionHostFallback(
    hipStream_t stream, uint8_t *h_meta, const GaggResolvedContext &ctx,
    const std::vector<uint32_t> &part_rows, uint64_t &total_out_groups,
    TenzzaAggResultDesc *result, std::vector<uint32_t> &h_all_rep_rows,
    std::vector<std::vector<uint8_t>> &h_agg_valid,
    std::vector<std::vector<uint32_t>> &h_varchar_best, ScratchBudgetTracker &tracker,
    uint64_t live_ceiling) {
    const uint64_t np = part_rows.size();
    if (np == 0ULL) return TENZZA_AGG_OK;
    const uint64_t avail = (live_ceiling > tracker.current_bytes) ? (live_ceiling - tracker.current_bytes) : 0ULL;
    const uint64_t rows_bytes = AlignUp(static_cast<size_t>(np) * sizeof(uint32_t));
    DeviceBuf d_part_rows;
    const uint32_t *d_rows_ptr = nullptr;
    if (rows_bytes <= avail / 2ULL && d_part_rows.Alloc(static_cast<size_t>(np) * sizeof(uint32_t), &tracker)) {
        if (HipFail(hipMemcpyAsync(d_part_rows.ptr, part_rows.data(), static_cast<size_t>(np) * sizeof(uint32_t),
                                   hipMemcpyHostToDevice, stream))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        d_rows_ptr = d_part_rows.As<uint32_t>();
    }
    std::vector<uint32_t *> no_gpu_vbest(ctx.aggs.num_aggs, nullptr);
    const int32_t rc = ReduceOnePartitionDevice(
        stream, h_meta, ctx, d_rows_ptr, np, total_out_groups, result, nullptr,
        &h_all_rep_rows, nullptr, &h_agg_valid, no_gpu_vbest, &h_varchar_best, tracker,
        live_ceiling, 0ULL, true, /*is_heavy_skew=*/(np >= 65536ULL),
        d_rows_ptr ? nullptr : &part_rows);
    if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    return rc;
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
    if (n == 0ULL) return TENZZA_AGG_OK;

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
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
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
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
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
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        for (uint32_t p = 0u; p < sub_p; ++p) {
            const uint32_t b = h_off[p];
            const uint32_t e = h_off[p + 1u];
            if (e > b) {
                sub_out[p].insert(sub_out[p].end(), h_dst.begin() + b, h_dst.begin() + e);
            }
        }
    }
    return TENZZA_AGG_OK;
}


} // namespace

// ---------------------------------------------------------------------------
// Variant A5: Bounded-VRAM Streaming Tile Radix-Partitioned GroupBy
// ---------------------------------------------------------------------------

int32_t RunA5RadixPartitioned(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                              TenzzaAggResultDesc *result, int32_t device_id,
                              ScratchBudgetTracker &tracker) {
    if (tenzza::runtime::IsActiveThreadCancelled()) {
        return TENZZA_ERR_CANCELLED;
    }
    const volatile uint32_t *d_cancel_flag = tenzza::runtime::GetActiveThreadCancelFlag();

    if (ctx.active_row_count > 0ULL && !ctx.has_any_distinct) {
        bool l2_handled = false;
        const int32_t l2_rc = RunL2RadixGroupBy(ctx, plan, result, device_id, tracker,
                                                   plan->ndv_hint, l2_handled);
        if (l2_rc != TENZZA_AGG_OK || l2_handled) return l2_rc;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 4096u,
                                                   device_id);
    if (!sc || !sc.Ensure(4096u, 8192u, device_id)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    if (ctx.active_row_count == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED, result);
    }

    uint8_t *h_meta = sc.h_meta();

    const uint64_t n = ctx.active_row_count;
    const uint32_t *d_act_rows = ctx.d_active_rows;
    // Snapshot free memory once, then subtract actual live partition
    // allocations through the tracker instead of polling for every bucket.
    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
    uint64_t eff_free = 0ULL;
    const uint64_t arb_cap = ComputeAggEffectiveFreeVram(device_id, prof, eff_free);
    const bool measured = eff_free || !arb_cap;
    uint64_t live_ceiling = std::numeric_limits<uint64_t>::max();
    if (measured && eff_free <= live_ceiling - tracker.current_bytes)
        live_ceiling = tracker.current_bytes + eff_free;
    if (tracker.budget_bytes) live_ceiling = std::min(live_ceiling, tracker.budget_bytes);

    uint64_t eff_budget = plan->vram_budget_bytes;
    if (eff_budget == 0ULL) {
        const uint64_t total_b = prof.total_vram_bytes;
        eff_budget = (total_b > 0ULL) ? std::max<uint64_t>(256ULL << 20, total_b / 8ULL) : (256ULL << 20);
        if (measured) {
            const uint64_t target = arb_cap ? std::max<uint64_t>(128ULL << 20, arb_cap / 2ULL) : eff_free;
            eff_budget = std::min({eff_budget, eff_free, target});
        }
    } else if (measured && eff_free < eff_budget) {
        eff_budget = std::max<uint64_t>(1ULL << 20, eff_free);
    }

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

    // Phase 1: Pure-GPU global histogram + exclusive scan + contiguous VRAM scatter (zero CPU
    // tile/partition D2H/H2D round-trips whenever partitioned row IDs fit inside budget/2).
    // Fast path: StageIR RadixScatterSink (DS=0, full 0..n-1 table, fixed/canonical-dict keys).
    std::vector<uint32_t> h_part_offsets(num_parts + 1u, 0u);
    DeviceBuf d_all_part_rows;
    bool pure_gpu_mode = false;
    if (d_act_rows == nullptr && n <= 0xFFFFFFFFULL &&
        ctx.keys.num_keys > 0u && ctx.keys.num_keys <= tenzza::jit::kStageMaxKeys &&
        !tenzza::runtime::IsSpecializationsDisabledEffective(nullptr)) {
        const uint64_t max_rows_bytes =
            static_cast<uint64_t>(AlignUp(static_cast<size_t>(n) * sizeof(uint32_t)));
        const uint64_t rids64_bytes =
            static_cast<uint64_t>(AlignUp(static_cast<size_t>(n) * sizeof(uint64_t)));
        const uint64_t stage_total_bytes = max_rows_bytes + rids64_bytes + (256ULL << 10);
        TenzzaColumnView sc_views[tenzza::jit::kStageMaxKeys]{};
        bool all_sc_ok = (stage_total_bytes <= eff_budget / 2ULL &&
                          tracker.CanReserve(stage_total_bytes));
        for (uint32_t k = 0u; all_sc_ok && k < ctx.keys.num_keys; ++k) {
            const TenzzaColumnView &kv = ctx.key_views[k];
            const GaggDeviceCol &gc = ctx.keys.cols[k];
            if ((kv.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
                 (kv.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT && kv.dict_is_canonical != 0u)) &&
                kv.d_indexed_row_ids == nullptr) {
                sc_views[k] = kv;
                if (sc_views[k].row_count == 0ULL) sc_views[k].row_count = n;
            } else if (gc.is_flex_varchar == 0u && (!gc.has_nulls || gc.valid_is_u8 == 0u) &&
                       kv.d_indexed_row_ids == nullptr &&
                       ((gc.dtype >= TENZZA_DTYPE_I8 && gc.dtype <= TENZZA_DTYPE_BOOL) ||
                        gc.dtype == TENZZA_DTYPE_I128)) {
                int32_t eff_dt = gc.dtype;
                if (gc.fixed_width != 0u) {
                    if (gc.dtype == TENZZA_DTYPE_F32 || gc.dtype == TENZZA_DTYPE_F64) {
                        const uint8_t fw = (gc.dtype == TENZZA_DTYPE_F32) ? 4u : 8u;
                        if (gc.fixed_width != fw) { all_sc_ok = false; continue; }
                    } else if (gc.dtype == TENZZA_DTYPE_BOOL) {
                        if (gc.fixed_width != 1u) { all_sc_ok = false; continue; }
                        eff_dt = TENZZA_DTYPE_BOOL;
                    } else {
                        const bool is_u = (gc.dtype >= TENZZA_DTYPE_U8 && gc.dtype <= TENZZA_DTYPE_U64);
                        if (gc.fixed_width == 1u) eff_dt = is_u ? TENZZA_DTYPE_U8 : TENZZA_DTYPE_I8;
                        else if (gc.fixed_width == 2u) eff_dt = is_u ? TENZZA_DTYPE_U16 : TENZZA_DTYPE_I16;
                        else if (gc.fixed_width == 4u) eff_dt = is_u ? TENZZA_DTYPE_U32 : TENZZA_DTYPE_I32;
                        else if (gc.fixed_width == 8u) eff_dt = is_u ? TENZZA_DTYPE_U64 : TENZZA_DTYPE_I64;
                        else { all_sc_ok = false; continue; }
                    }
                }
                TenzzaColumnView v{};
                v.d_data = const_cast<void *>(gc.data);
                v.d_valid_bits = gc.has_nulls ? const_cast<uint64_t *>(gc.valid_bits) : nullptr;
                v.row_count = n; v.dtype = eff_dt;
                v.storage_kind = TENZZA_STORAGE_FLAT; v.has_nulls = gc.has_nulls;
                sc_views[k] = v;
            } else {
                all_sc_ok = false;
            }
        }
        if (all_sc_ok && d_all_part_rows.Alloc(static_cast<size_t>(n) * sizeof(uint32_t), &tracker)) {
            tenzza::jit::StageRadixScatterPlanDesc rdesc{};
            rdesc.key_cols = sc_views; rdesc.num_keys = ctx.keys.num_keys; rdesc.row_count = n;
            rdesc.d_in_filter_bitmask_or_null = ctx.aggs.global_filter;
            rdesc.num_radix_bits = pbits; rdesc.caller_stream_or_null = static_cast<void *>(stream);
            bool stage_ok = false, stage_cancel = false;
            (void)tenzza::jit::TryRunStageRadixScatter(
                rdesc, device_id, d_all_part_rows.As<uint32_t>(), nullptr,
                h_part_offsets, &stage_ok, &stage_cancel);
            if (stage_cancel) return TENZZA_ERR_CANCELLED;
            if (stage_ok) {
                ctx.pending_default_stream_work = false;
                if (h_part_offsets[num_parts] == 0u) {
                    return FinalizeEmptyResult(stream, ctx, TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED, result);
                }
                pure_gpu_mode = true;
            } else {
                d_all_part_rows.Reset();
            }
        }
    }
    if (!pure_gpu_mode) {
        DeviceBuf d_counts;
        DeviceBuf d_offsets;
        DeviceBuf d_cursors;
        if (!d_counts.Alloc(static_cast<size_t>(num_parts) * sizeof(uint32_t), &tracker) ||
            !d_offsets.Alloc(static_cast<size_t>(num_parts + 1u) * sizeof(uint32_t), &tracker) ||
            !d_cursors.Alloc(static_cast<size_t>(num_parts) * sizeof(uint32_t), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        if (HipFail(hipMemsetAsync(d_counts.ptr, 0,
                                   static_cast<size_t>(num_parts) * sizeof(uint32_t), stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        DeviceBuf d_row_part;
        const size_t rp_bytes = AlignUp(static_cast<size_t>(n) * sizeof(uint16_t));
        if (static_cast<uint64_t>(rp_bytes) <= eff_budget / 8ULL && tracker.CanReserve(rp_bytes)) {
            (void)d_row_part.Alloc(static_cast<size_t>(n) * sizeof(uint16_t), &tracker);
        }

        const uint32_t ngrid = std::min<uint32_t>(512u, std::max<uint32_t>(1u, GridBlocksFor(n)));
        A5GlobalHistogramKernel<<<ngrid, kBlockThreads, 0, stream>>>(
            ctx.keys, ctx.aggs.global_filter, d_act_rows, n, 0u, num_parts,
            d_row_part.ptr ? d_row_part.As<uint16_t>() : nullptr, d_counts.As<uint32_t>(),
            d_cancel_flag);
        A5SmallExclusiveSumKernel<<<1u, 1u, 0, stream>>>(
            d_counts.As<uint32_t>(), num_parts, d_offsets.As<uint32_t>(), d_cursors.As<uint32_t>());
        const size_t part_off_bytes = static_cast<size_t>(num_parts + 1u) * sizeof(uint32_t);
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_meta, d_offsets.ptr, part_off_bytes,
                                   hipMemcpyDeviceToHost, stream)) ||
            !SyncStream(stream)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (tenzza::runtime::IsActiveThreadCancelled()) {
            return TENZZA_ERR_CANCELLED;
        }
        std::memcpy(h_part_offsets.data(), h_meta, part_off_bytes);
        ctx.pending_default_stream_work = false;

        const uint32_t total_passing = h_part_offsets[num_parts];
        if (total_passing == 0u) {
            return FinalizeEmptyResult(stream, ctx, TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED, result);
        }

        const uint64_t part_rows_bytes =
            static_cast<uint64_t>(AlignUp(static_cast<size_t>(total_passing) * sizeof(uint32_t)));
        if (part_rows_bytes <= eff_budget / 2ULL &&
            tracker.CanReserve(part_rows_bytes + 65536ULL) &&
            d_all_part_rows.Alloc(static_cast<size_t>(total_passing) * sizeof(uint32_t), &tracker)) {
            A5GlobalScatterKernel<<<ngrid, kBlockThreads, 0, stream>>>(
                ctx.keys, ctx.aggs.global_filter, d_act_rows, n, 0u, num_parts - 1u,
                d_row_part.ptr ? d_row_part.As<uint16_t>() : nullptr, d_cursors.As<uint32_t>(),
                d_all_part_rows.As<uint32_t>(), d_cancel_flag);
            if (HipFail(hipGetLastError()) || !SyncStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            if (tenzza::runtime::IsActiveThreadCancelled()) {
                return TENZZA_ERR_CANCELLED;
            }
            pure_gpu_mode = true;
        }
    } // Temporary histogram/cursor/row_part buffers released immediately here.

    uint64_t total_out_groups = 0ULL;
    uint32_t partitions_processed = 0u;
    auto normalize_a5_vshort = [&](int32_t rc) -> int32_t {
        if (rc != TENZZA_AGG_ERR_BUFFER_TOO_SMALL) return rc;
        constexpr uint64_t kMaxFlatVarcharCap = 0xF0000000ULL;
        if (result->out_key_cols != nullptr) {
            for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
                if (ctx.keys.cols[k].dtype == TENZZA_DTYPE_VARCHAR &&
                    result->out_key_cols[k].byte_count > kMaxFlatVarcharCap) {
                    return TENZZA_AGG_ERR_UNSUPPORTED;
                }
            }
        }
        if (result->out_agg_cols != nullptr) {
            for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
                if (IsVarcharMinMaxAgg(ctx.aggs.aggs[a]) &&
                    result->out_agg_cols[a].byte_count > kMaxFlatVarcharCap) {
                    return TENZZA_AGG_ERR_UNSUPPORTED;
                }
            }
        }
        return rc;
    };

    if (pure_gpu_mode) {
        // Pure-GPU Phase 2: reduce contiguous VRAM partitions directly with zero CPU round-trips.
        DeviceBuf d_agg_any_null;
        if (!d_agg_any_null.Alloc(static_cast<size_t>(ctx.aggs.num_aggs) * sizeof(uint32_t),
                                  &tracker) ||
            HipFail(hipMemsetAsync(d_agg_any_null.ptr, 0,
                                   static_cast<size_t>(ctx.aggs.num_aggs) * sizeof(uint32_t),
                                   stream))) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        const uint64_t cap_words = NumBitmaskWords(result->capacity_groups);
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = ctx.aggs.aggs[a];
            if (IsVarcharMinMaxAgg(ad)) continue;
            if (result->out_agg_cols[a].d_valid_bits != nullptr && cap_words > 0ULL) {
                if (HipFail(hipMemsetAsync(result->out_agg_cols[a].d_valid_bits, 0,
                                           static_cast<size_t>(cap_words) * sizeof(uint64_t),
                                           stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            }
        }

        DeviceBuf d_owned_rep_rows;
        uint32_t *d_rep_gpu = result->d_rep_row_ids_out;
        std::vector<uint32_t> h_all_rep_rows;
        if (result->out_key_cols != nullptr && d_rep_gpu == nullptr && result->capacity_groups > 0ULL) {
            const uint64_t rep_bytes =
                static_cast<uint64_t>(AlignUp(static_cast<size_t>(result->capacity_groups) * sizeof(uint32_t)));
            if (rep_bytes <= eff_budget / 8ULL && tracker.CanReserve(rep_bytes) &&
                d_owned_rep_rows.Alloc(static_cast<size_t>(result->capacity_groups) * sizeof(uint32_t),
                                       &tracker)) {
                d_rep_gpu = d_owned_rep_rows.As<uint32_t>();
            }
        }

        std::vector<DeviceBuf> d_owned_vbest(ctx.aggs.num_aggs);
        std::vector<uint32_t *> d_vbest_ptrs(ctx.aggs.num_aggs, nullptr);
        std::vector<std::vector<uint32_t>> h_varchar_best(ctx.aggs.num_aggs);
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            if (!IsVarcharMinMaxAgg(ctx.aggs.aggs[a])) {
                continue;
            }
            if (result->capacity_groups > 0ULL) {
                const uint64_t vb_bytes = static_cast<uint64_t>(
                    AlignUp(static_cast<size_t>(result->capacity_groups) * sizeof(uint32_t)));
                if (vb_bytes <= eff_budget / 16ULL && tracker.CanReserve(vb_bytes) &&
                    d_owned_vbest[a].Alloc(
                        static_cast<size_t>(result->capacity_groups) * sizeof(uint32_t), &tracker)) {
                    d_vbest_ptrs[a] = d_owned_vbest[a].As<uint32_t>();
                }
            }
        }

        const InlineKeyPackPlan batch_kp = BuildInlineKeyPackPlan(ctx.keys);
        bool all_bin_keys = true;
        if (plan != nullptr && plan->keys != nullptr) {
            for (uint32_t k = 0u; k < plan->num_keys; ++k) {
                if (plan->keys[k].collation_is_non_binary != 0u) all_bin_keys = false;
            }
        }
        const ShortStrCompositePlan batch_sp =
            (batch_kp.mode == 0u) ? BuildShortStrCompositePlan(ctx.keys, all_bin_keys)
                                  : ShortStrCompositePlan{};
        const bool batch_fused_cstar = IsPureFusedCountStar(ctx.aggs);
        uint64_t max_part_np = 0ULL;
        for (uint32_t pi = 0u; pi < num_parts; ++pi) {
            const uint64_t pnp =
                static_cast<uint64_t>(h_part_offsets[pi + 1u] - h_part_offsets[pi]);
            if (pnp > max_part_np) max_part_np = pnp;
        }
        const uint64_t max_part_ht_cap = NextPow2(std::max<uint64_t>(64ULL, max_part_np * 2ULL));
        const uint64_t l2_target_a5 = prof.L2PartitionTargetBytes();
        // Speculative ShortStr128 triples HT slot footprint (24B vs 8B/slot). In A5 batching,
        // only enable it when per-partition HT fits comfortably in L2/4 (so 3x HT bytes never
        // splits batches and doubles downstream aggregate/distinct/sync passes).
        const bool ss128_a5_fits_batch =
            (max_part_ht_cap * 3ULL * sizeof(uint64_t) <= l2_target_a5 / 4ULL) &&
            (batch_fused_cstar || max_part_ht_cap <= kFusedMultiAggMaxCap);
        int batch_key_mode = static_cast<int>(batch_kp.mode);
        if (batch_key_mode == 0 && ss128_a5_fits_batch &&
            CanSpeculativelyUseShortStr128(ctx.keys, batch_sp)) {
            batch_key_mode = 3;
        }
        const uint32_t sm_cnt = std::max<uint32_t>(1u, prof.multiprocessor_count);
        const uint64_t avg_part_np = std::max<uint64_t>(
            1ULL, static_cast<uint64_t>(h_part_offsets[num_parts]) / static_cast<uint64_t>(num_parts));
        std::vector<A5BatchPartDesc> h_batch_parts;
        h_batch_parts.reserve(kA5MaxBatchParts);

        uint32_t p = 0u;
        while (p < num_parts) {
            if (tenzza::runtime::IsActiveThreadCancelled()) {
                return TENZZA_ERR_CANCELLED;
            }
            const uint32_t b0 = h_part_offsets[p];
            const uint32_t e0 = h_part_offsets[p + 1u];
            if (e0 <= b0) {
                ++p;
                continue;
            }

            const uint64_t live_rem = (live_ceiling > tracker.current_bytes)
                                          ? (live_ceiling - tracker.current_bytes)
                                          : 0ULL;
            uint64_t batch_vram_budget = std::min<uint64_t>(eff_budget, live_rem);
            if (tracker.budget_bytes > 0ULL) {
                const uint64_t trk_rem = (tracker.budget_bytes > tracker.current_bytes)
                                             ? (tracker.budget_bytes - tracker.current_bytes)
                                             : 0ULL;
                batch_vram_budget = std::min<uint64_t>(batch_vram_budget, trk_rem);
            }
            const uint64_t batch_cap_bytes =
                std::min<uint64_t>(256ULL << 20, (batch_vram_budget * 3ULL) / 4ULL);

            h_batch_parts.clear();
            const uint32_t batch_row_base = b0;
            uint32_t batch_row_end = b0;
            uint64_t total_ht_slots = 0ULL;
            uint64_t total_slot_stride = 0ULL;
            uint64_t batch_peak_bytes = 0ULL;
            bool hit_skewed = false;
            bool hit_heavy_parallel = false;

            while (p < num_parts && h_batch_parts.size() < kA5MaxBatchParts) {
                const uint32_t pb = h_part_offsets[p];
                const uint32_t pe = h_part_offsets[p + 1u];
                if (pe <= pb) {
                    ++p;
                    continue;
                }
                const uint64_t np = static_cast<uint64_t>(pe - pb);
                if (np >= 65536ULL && np > avg_part_np * 4ULL) {
                    hit_heavy_parallel = true;
                    break;
                }
                const uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, np * 2ULL));
                const uint64_t max_ht = NextPow2(std::max<uint64_t>(128ULL, np * 4ULL));
                const uint64_t est_need =
                    np * 12ULL + ht_cap * 12ULL + EstimateAggSoaBytes(ctx.aggs, np, false) +
                    65536ULL;
                if (plan->vram_budget_bytes > 0ULL && est_need > (eff_budget * 3ULL) / 4ULL &&
                    pbits + 4u <= 60u &&
                    tracker.CanReserve(
                        static_cast<uint64_t>(AlignUp(static_cast<size_t>(np) * sizeof(uint32_t))) +
                        4096ULL)) {
                    hit_skewed = true;
                    break;
                }

                const uint64_t slot_stride = (batch_key_mode == 1) ? (ht_cap + 1ULL) : ht_cap;
                const uint64_t ht_bytes =
                    (batch_key_mode == 1)
                        ? (ht_cap * sizeof(uint64_t) + slot_stride * sizeof(uint32_t))
                        : ((batch_key_mode == 2 || batch_key_mode == 3)
                               ? (3ULL * ht_cap * sizeof(uint64_t))
                               : (ht_cap * sizeof(uint64_t)));
                const uint64_t phase_a_bytes =
                    ht_bytes +
                    (batch_fused_cstar ? (slot_stride * sizeof(uint64_t)) : (np * sizeof(uint32_t)));
                const uint64_t phase_b_extra =
                    np * (sizeof(uint32_t) + 1ULL) +
                    static_cast<uint64_t>(EstimateAggSoaBytes(ctx.aggs, np, false)) +
                    (batch_fused_cstar ? 0ULL : (slot_stride * sizeof(uint32_t))) +
                    (ctx.has_any_distinct ? (np * 32ULL) : 0ULL) + 4096ULL;
                const uint64_t part_peak = phase_a_bytes + phase_b_extra;

                if (total_slot_stride + slot_stride >= 0x7FFFFFFFULL ||
                    batch_peak_bytes + part_peak + 65536ULL > batch_cap_bytes) {
                    break;
                }
                A5BatchPartDesc pd{};
                pd.row_begin = pb - batch_row_base;
                pd.row_end = pe - batch_row_base;
                pd.ht_off = total_ht_slots;
                pd.ht_cap = ht_cap;
                pd.slot_off = total_slot_stride;
                pd.max_probe = (ht_cap >= max_ht) ? ht_cap : std::min<uint64_t>(ht_cap, 256ULL);
                h_batch_parts.push_back(pd);
                total_ht_slots += ht_cap;
                total_slot_stride += slot_stride;
                batch_peak_bytes += part_peak;
                batch_row_end = pe;
                ++p;
            }

            if (!h_batch_parts.empty()) {
                auto *h_rep_ptr = (result->out_key_cols != nullptr && d_rep_gpu == nullptr) ? &h_all_rep_rows : nullptr;
                const int32_t brc = ReducePartitionBatchDevice(
                    stream, h_meta, ctx, batch_key_mode, batch_kp, batch_sp,
                    d_all_part_rows.As<uint32_t>() + batch_row_base,
                    static_cast<uint64_t>(batch_row_end - batch_row_base), h_batch_parts,
                    total_ht_slots, total_slot_stride, sm_cnt, total_out_groups,
                    partitions_processed, result, d_rep_gpu, h_rep_ptr,
                    d_agg_any_null.As<uint32_t>(), d_vbest_ptrs, &h_varchar_best, tracker,
                    live_ceiling, d_cancel_flag);
                if (brc == TENZZA_AGG_ERR_DEVICE_ALLOC) {
                    for (const auto &pd : h_batch_parts) {
                        if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
                        const int32_t rrc = ReduceOnePartitionDevice(
                            stream, h_meta, ctx, d_all_part_rows.As<uint32_t>() + batch_row_base + pd.row_begin,
                            static_cast<uint64_t>(pd.row_end - pd.row_begin), total_out_groups, result,
                            d_rep_gpu, h_rep_ptr, d_agg_any_null.As<uint32_t>(), nullptr,
                            d_vbest_ptrs, &h_varchar_best, tracker, live_ceiling, 0ULL, all_bin_keys, true);
                        if (rrc != TENZZA_AGG_OK) return rrc;
                        ++partitions_processed;
                    }
                } else if (brc != TENZZA_AGG_OK) return brc;
            } else if (hit_heavy_parallel || hit_skewed) {
                const uint32_t pb = h_part_offsets[p], pe = h_part_offsets[p + 1u];
                const uint64_t np = static_cast<uint64_t>(pe - pb);
                auto *h_rep_ptr = (result->out_key_cols != nullptr && d_rep_gpu == nullptr) ? &h_all_rep_rows : nullptr;
                int32_t rrc = hit_heavy_parallel
                    ? ReduceOnePartitionDevice(stream, h_meta, ctx, d_all_part_rows.As<uint32_t>() + pb, np,
                                               total_out_groups, result, d_rep_gpu, h_rep_ptr,
                                               d_agg_any_null.As<uint32_t>(), nullptr, d_vbest_ptrs,
                                               &h_varchar_best, tracker, live_ceiling, 0ULL, all_bin_keys, true)
                    : TENZZA_AGG_ERR_DEVICE_ALLOC;
                if (rrc == TENZZA_AGG_ERR_DEVICE_ALLOC && pbits + 4u <= 60u) {
                    DeviceBuf d_sub_rows;
                    std::vector<uint32_t> h_sub_off;
                    rrc = SubPartitionGpuOnDevice(stream, h_meta, ctx, d_all_part_rows.As<uint32_t>() + pb,
                                                  np, pbits, 4u, d_sub_rows, h_sub_off, tracker);
                    if (rrc != TENZZA_AGG_OK) return rrc;
                    for (uint32_t sp = 0u; sp < 16u; ++sp) {
                        if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
                        const uint32_t sb = h_sub_off[sp], se = h_sub_off[sp + 1u];
                        if (se <= sb) continue;
                        rrc = ReduceOnePartitionDevice(stream, h_meta, ctx, d_sub_rows.As<uint32_t>() + sb,
                                                       static_cast<uint64_t>(se - sb), total_out_groups, result,
                                                       d_rep_gpu, h_rep_ptr, d_agg_any_null.As<uint32_t>(),
                                                       nullptr, d_vbest_ptrs, &h_varchar_best, tracker,
                                                       live_ceiling, 0ULL, all_bin_keys, true);
                        if (rrc != TENZZA_AGG_OK) return rrc;
                        ++partitions_processed;
                    }
                } else {
                    if (rrc != TENZZA_AGG_OK) return rrc;
                    ++partitions_processed;
                }
                ++p;
            } else {
                const uint32_t pb = h_part_offsets[p];
                const uint32_t pe = h_part_offsets[p + 1u];
                const int32_t rrc = ReduceOnePartitionDevice(
                    stream, h_meta, ctx, d_all_part_rows.As<uint32_t>() + pb,
                    static_cast<uint64_t>(pe - pb), total_out_groups, result, d_rep_gpu,
                    (result->out_key_cols != nullptr && d_rep_gpu == nullptr) ? &h_all_rep_rows
                                                                              : nullptr,
                    d_agg_any_null.As<uint32_t>(), nullptr, d_vbest_ptrs, &h_varchar_best, tracker,
                    live_ceiling, 0ULL, all_bin_keys);
                if (rrc != TENZZA_AGG_OK) return rrc;
                ++partitions_processed;
                ++p;
            }
        }

        if (partitions_processed == 0u) {
            if (!SyncAndReset(stream, d_all_part_rows)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        } else {
            d_all_part_rows.Reset();
        }
        if (total_out_groups == 0ULL) {
            return FinalizeEmptyResult(stream, ctx, TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED, result);
        }

        std::vector<uint32_t> h_any_null(ctx.aggs.num_aggs, 0u);
        if (HipFail(hipMemcpyAsync(h_meta, d_agg_any_null.ptr,
                                   static_cast<size_t>(ctx.aggs.num_aggs) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            !SyncStream(stream)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(h_any_null.data(), h_meta,
                    static_cast<size_t>(ctx.aggs.num_aggs) * sizeof(uint32_t));
        d_agg_any_null.Reset();

        result->out_num_groups = total_out_groups;
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = ctx.aggs.aggs[a];
            TenzzaColumnView *dst = &result->out_agg_cols[a];
            if (IsVarcharMinMaxAgg(ad)) {
                const int32_t vrc =
                    (d_vbest_ptrs[a] != nullptr)
                        ? GatherSingleColumnByRowIds(stream, h_meta, ad.val_col, d_vbest_ptrs[a],
                                                     total_out_groups, dst, tracker)
                        : A5StreamGatherVarchar(stream, ad.val_col, h_varchar_best[a], dst, tracker);
                if (vrc != TENZZA_AGG_OK) return normalize_a5_vshort(vrc);
                d_owned_vbest[a].Reset();
            } else {
                dst->row_count = total_out_groups;
                dst->has_nulls = (h_any_null[a] != 0u) ? 1u : 0u;
            }
        }

        if (result->out_key_cols != nullptr) {
            for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
                int32_t krc = TENZZA_AGG_OK;
                if (d_rep_gpu != nullptr) {
                    krc = GatherSingleColumnByRowIds(stream, h_meta, ctx.keys.cols[k], d_rep_gpu,
                                                     total_out_groups, &result->out_key_cols[k],
                                                     tracker);
                } else {
                    krc = (ctx.keys.cols[k].dtype == TENZZA_DTYPE_VARCHAR)
                              ? A5StreamGatherVarchar(stream, ctx.keys.cols[k], h_all_rep_rows,
                                                      &result->out_key_cols[k], tracker)
                              : A5StreamGatherFixed(stream, ctx.keys.cols[k], h_all_rep_rows,
                                                    &result->out_key_cols[k], tracker);
                }
                if (krc != TENZZA_AGG_OK) return normalize_a5_vshort(krc);
            }
        }

        result->out_num_groups = total_out_groups;
        result->executed_variant = TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED;
        result->spill_triggered = 0u;
        result->partitions_processed = partitions_processed;
        return TENZZA_AGG_OK;
    }

    // Ultra-tight VRAM budget fallback: tiled host-spilled buckets when N*4B > vram_budget_bytes/2.
    uint32_t tile_rows = (plan->tile_rows > 0u) ? plan->tile_rows : 32768u;
    const uint64_t max_tile_by_budget = std::max<uint64_t>(1024ULL, (eff_budget / 8ULL) / 8ULL);
    if (static_cast<uint64_t>(tile_rows) > max_tile_by_budget) {
        tile_rows = static_cast<uint32_t>(max_tile_by_budget);
    }
    if (static_cast<uint64_t>(tile_rows) > n) tile_rows = static_cast<uint32_t>(n);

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
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        PinnedHostBuf h_off_pin;
        PinnedHostBuf h_sorted_pin;
        if (!h_off_pin.Alloc(static_cast<size_t>(num_parts + 1u) * sizeof(uint32_t)) ||
            !h_sorted_pin.Alloc(static_cast<size_t>(tile_rows) * sizeof(uint32_t))) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        auto *h_off = h_off_pin.As<uint32_t>();
        auto *h_sorted = h_sorted_pin.As<uint32_t>();

        for (uint64_t start = 0ULL; start < n; start += tile_rows) {
            if (tenzza::runtime::IsActiveThreadCancelled()) {
                return TENZZA_ERR_CANCELLED;
            }
            const uint64_t m = std::min<uint64_t>(static_cast<uint64_t>(tile_rows), n - start);
            if (HipFail(hipMemsetAsync(d_counts.ptr, 0,
                                       static_cast<size_t>(num_parts) * sizeof(uint32_t), stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            const uint32_t grid = std::max<uint32_t>(1u, GridBlocksFor(m));
            const uint32_t *tile_src = d_act_rows ? (d_act_rows + start) : nullptr;
            A5TileHistogramKernel<<<grid, kBlockThreads, 0, stream>>>(
                ctx.keys, ctx.aggs.global_filter, tile_src, start, m, 0u, num_parts - 1u,
                d_tile_part.As<uint16_t>(), d_counts.As<uint32_t>(), d_cancel_flag);
            A5SmallExclusiveSumKernel<<<1u, 1u, 0, stream>>>(
                d_counts.As<uint32_t>(), num_parts, d_offsets.As<uint32_t>(),
                d_cursors.As<uint32_t>());
            A5TileScatterKernel<<<grid, kBlockThreads, 0, stream>>>(
                tile_src, start, m, d_tile_part.As<uint16_t>(), d_cursors.As<uint32_t>(),
                d_sorted.As<uint32_t>(), d_cancel_flag);
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_off, d_offsets.ptr,
                                       static_cast<size_t>(num_parts + 1u) * sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            if (tenzza::runtime::IsActiveThreadCancelled()) {
                return TENZZA_ERR_CANCELLED;
            }
            const uint32_t passing = h_off[num_parts];
            if (passing == 0u) continue;
            if (HipFail(hipMemcpyAsync(h_sorted, d_sorted.ptr,
                                       static_cast<size_t>(passing) * sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            for (uint32_t p = 0u; p < num_parts; ++p) {
                const uint32_t b = h_off[p];
                const uint32_t e = h_off[p + 1u];
                if (e > b) {
                    h_buckets[p].insert(h_buckets[p].end(), h_sorted + b, h_sorted + e);
                }
            }
        }
    }

    std::vector<uint32_t> h_all_rep_rows;
    std::vector<std::vector<uint8_t>> h_agg_valid(ctx.aggs.num_aggs);
    std::vector<std::vector<uint32_t>> h_varchar_best(ctx.aggs.num_aggs);

    for (uint32_t p = 0u; p < num_parts; ++p) {
        if (tenzza::runtime::IsActiveThreadCancelled()) {
            return TENZZA_ERR_CANCELLED;
        }
        if (h_buckets[p].empty()) continue;

        int32_t rrc = ReduceOnePartitionHostFallback(
            stream, h_meta, ctx, h_buckets[p], total_out_groups, result, h_all_rep_rows,
            h_agg_valid, h_varchar_best, tracker, live_ceiling);
        if (rrc == TENZZA_AGG_ERR_DEVICE_ALLOC && pbits + 4u <= 60u) {
            std::vector<std::vector<uint32_t>> sub_buckets;
            rrc = SubPartitionBucketOnDevice(stream, h_meta, ctx, h_buckets[p], pbits,
                                             4u, tile_rows, sub_buckets, tracker);
            if (rrc != TENZZA_AGG_OK) return rrc;
            h_buckets[p].clear();
            h_buckets[p].shrink_to_fit();
            for (auto &sb : sub_buckets) {
                if (sb.empty()) continue;
                rrc = ReduceOnePartitionHostFallback(
                    stream, h_meta, ctx, sb, total_out_groups, result, h_all_rep_rows, h_agg_valid,
                    h_varchar_best, tracker, live_ceiling);
                if (rrc != TENZZA_AGG_OK) return rrc;
                ++partitions_processed;
            }
        } else {
            if (rrc != TENZZA_AGG_OK) return rrc;
            h_buckets[p].clear();
            h_buckets[p].shrink_to_fit();
            ++partitions_processed;
        }
    }

    if (total_out_groups == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED, result);
    }

    result->out_num_groups = total_out_groups;
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = ctx.aggs.aggs[a];
        TenzzaColumnView *dst = &result->out_agg_cols[a];
        if (IsVarcharMinMaxAgg(ad)) {
            const int32_t vrc =
                A5StreamGatherVarchar(stream, ad.val_col, h_varchar_best[a], dst, tracker);
            if (vrc != TENZZA_AGG_OK) return normalize_a5_vshort(vrc);
        } else {
            uint8_t has_nulls = 0u;
            const int32_t vrc =
                UploadPackedValidityMask(stream, h_agg_valid[a], dst->d_valid_bits, has_nulls);
            if (vrc != TENZZA_AGG_OK) return vrc;
            dst->row_count = total_out_groups;
            dst->has_nulls = has_nulls;
        }
    }

    if (result->out_key_cols != nullptr) {
        for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
            const int32_t krc =
                (ctx.keys.cols[k].dtype == TENZZA_DTYPE_VARCHAR)
                    ? A5StreamGatherVarchar(stream, ctx.keys.cols[k], h_all_rep_rows,
                                            &result->out_key_cols[k], tracker)
                    : A5StreamGatherFixed(stream, ctx.keys.cols[k], h_all_rep_rows,
                                          &result->out_key_cols[k], tracker);
            if (krc != TENZZA_AGG_OK) return normalize_a5_vshort(krc);
        }
    }

    result->out_num_groups = total_out_groups;
    result->executed_variant = TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED;
    result->spill_triggered = 0u;
    result->partitions_processed = partitions_processed;
    return TENZZA_AGG_OK;
}


} // namespace tenzza::agg
