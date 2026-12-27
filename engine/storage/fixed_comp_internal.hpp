// SPDX-License-Identifier: Apache-2.0
// Internal shared device helpers, bitpacking unpackers, and host utilities for
// native compressed fixed-width column storage (TENZZA_COL_FIXED_COMP).
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero external framework).
#pragma once

#include "common/storage_views/fixed_comp_codec.hpp"
#include "runtime/gpu_device_profile.hpp"
#include "storage/column_store_internal.hpp"

#include <algorithm>

namespace tenzza::storage::internal {

void *TzdbFixedAsyncBegin(uint32_t max_wave_chunks, void *stream_opaque);
int32_t TzdbFixedAsyncEnqueueWave(void *session_opaque, int ring_slot,
                                  const ::TzdbFixedDecodeChunkDesc *chunks, uint32_t num_chunks,
                                  const uint8_t *d_src_buf, const uint8_t *h_src_buf,
                                  size_t src_total_bytes, void *d_dst_vals_void,
                                  size_t dst_values_bytes, uint64_t *d_dst_valid,
                                  size_t dst_valid_bytes, bool *out_did_sync);
int32_t TzdbFixedAsyncCheckErrorAndEnd(void *session_opaque);
void TzdbFixedAsyncDestroy(void *session_opaque);

void WarmupFixedCompUploadModule(hipStream_t stream);
void WarmupFixedCompTzdbUploadModule(hipStream_t stream);
void WarmupFixedCompUnpackModule(hipStream_t stream);

bool TryAllocViaOptionalDevicePool(void **out_ptr, size_t bytes);
void FreeViaOptionalDevicePool(void *ptr);

namespace fixed_comp_detail {

using tenzza::common::storage_views::fixed_comp::BpGroupHeader;
using tenzza::common::storage_views::fixed_comp::ExtendFixedRaw;
using tenzza::common::storage_views::fixed_comp::kBpGroupSize;
using tenzza::common::storage_views::fixed_comp::ReadAlignedRawU;
using tenzza::common::storage_views::fixed_comp::ReadUnalignedRawU;
using tenzza::common::storage_views::fixed_comp::ReadUnalignedU16;
using tenzza::common::storage_views::fixed_comp::ReadUnalignedU32;
using tenzza::common::storage_views::fixed_comp::ReadUnalignedU64;
using tenzza::common::storage_views::fixed_comp::ResolveTzdbFixedType;
using tenzza::common::storage_views::fixed_comp::TzdbDecodedSegMeta;

// ============================================================================
// 1. Unaligned-Safe Device Helpers, Validity Bitmasks & BitPacking Unpacker
// ============================================================================

__device__ __forceinline__ bool SegRowValidDev(const FixedCompSegDesc &seg,
                                               const uint64_t *__restrict__ d_valid_bits,
                                               uint32_t local_row) {
    return tenzza::common::storage_views::fixed_comp::SegRowValid(seg, d_valid_bits, local_row);
}

__device__ __forceinline__ BpGroupHeader DecodeBpGroupHeaderDev(const uint8_t *seg_base,
                                                                const FixedCompSegDesc &seg,
                                                                uint32_t group_idx) {
    return tenzza::common::storage_views::fixed_comp::DecodeBpGroupHeader(seg_base, seg, group_idx);
}

// Cooperatively loads `slice_subblocks` (1..8) 32-element bitpacked sub-blocks from unaligned
// `src_packed` into 4-byte-aligned shared memory `s_bp[512]` (at most 2048 bytes).
// Caller MUST call __syncthreads() before overwriting s_bp in the next iteration.
__device__ __forceinline__ void LoadBpSliceToSmem(const uint8_t *__restrict__ src_packed,
                                                  uint32_t sub0, uint32_t slice_subblocks,
                                                  uint32_t bw, uint32_t *__restrict__ s_bp,
                                                  uint32_t tx) {
    const uint32_t nbytes = slice_subblocks * 4u * bw;
    if (nbytes == 0u) return;
    const uint8_t *__restrict__ in = src_packed + static_cast<size_t>(sub0) * 4u * bw;
    uint8_t *__restrict__ out = reinterpret_cast<uint8_t *>(s_bp);
    for (uint32_t b = tx; b < nbytes; b += 256u) {
        out[b] = in[b];
    }
}

// Extracts element `lane` (0..31) of sub-block `sb` (0..7) from 4-byte-aligned `s_bp`.
// Exact LSB-first FastPFor bit order across 1B/2B/4B/8B and all bit widths 0..64.
__device__ __forceinline__ uint64_t ExtractBpU64FromSmem(const uint32_t *__restrict__ s_bp,
                                                         uint32_t sb, uint32_t lane, uint32_t bw) {
    return tenzza::common::storage_views::fixed_comp::ExtractBpU64FromWords(s_bp, sb, lane, bw);
}

// Wave32/wave64-portable block-wide inclusive prefix sum over 256 uint64_t values in SMEM.
__device__ __forceinline__ void BlockInclusiveScanU64(uint64_t *__restrict__ s_scan, uint32_t tx) {
    __syncthreads();
    for (uint32_t off = 1u; off < 256u; off <<= 1u) {
        const uint64_t add = (tx >= off) ? s_scan[tx - off] : 0ULL;
        __syncthreads();
        s_scan[tx] += add;
        __syncthreads();
    }
}

inline bool EnsureDevice0() {
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev != 0) {
        if (hipSetDevice(0) != hipSuccess) return false;
    }
    return true;
}

inline uint32_t GetGpuCuCountFixedComp() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0) {
        (void)hipGetLastError();
        dev = 0;
    }
    return tenzza::runtime::hw::GetGpuDeviceProfile(dev).multiprocessor_count;
}

inline size_t GetDeviceL2BytesFixedComp() {
    static const size_t kCached = []() -> size_t {
        int dev = 0;
        int l2 = 0;
        size_t l2_bytes = 4ULL << 20;
        if (hipGetDevice(&dev) == hipSuccess &&
            hipDeviceGetAttribute(&l2, hipDeviceAttributeL2CacheSize, dev) == hipSuccess &&
            l2 >= (1 << 20)) {
            l2_bytes = static_cast<size_t>(l2);
        }
        const size_t cu_est = static_cast<size_t>(GetGpuCuCountFixedComp()) * (512ULL << 10);
        return std::min<size_t>(160ULL << 20, std::max<size_t>(l2_bytes, cu_est));
    }();
    return kCached;
}

void LaunchComputeTzdbDecodedSegMinMax(uint32_t grid, const TzdbDecodedSegMeta *d_meta,
                                       uint32_t num_dec, const uint8_t *d_payload,
                                       const uint64_t *d_valid_bits, uint8_t src_width,
                                       uint8_t is_signed, int64_t *d_min_out, int64_t *d_max_out,
                                       uint32_t *d_cnt_out, uint32_t *d_hi64_out,
                                       hipStream_t stream);

inline bool IsExactDenseFlatForFixedCol(const GpuFixedCompCol &fc, uint8_t dst_w) {
    if (!fc.d_payload || fc.h_segs.size() < fc.num_segs) return false;
    return tenzza::common::storage_views::fixed_comp::IsExactDenseFlatSegs(
        fc.h_segs.data(), fc.num_segs, fc.total_rows, fc.src_width, fc.is_signed, fc.has_null,
        fc.has_minmax, fc.min_val, fc.max_val, dst_w);
}

inline std::shared_ptr<GpuFixedCol> WrapAliasedFlatPin(
    const std::shared_ptr<GpuFixedCompCol> &comp,
    const std::shared_ptr<GpuFixedCol> &flat) {
    if (!flat) return nullptr;
    if (!comp || flat->d_data != static_cast<void *>(comp->d_payload)) return flat;
    struct AliasPin {
        std::shared_ptr<GpuFixedCompCol> comp;
        std::shared_ptr<GpuFixedCol> flat;
    };
    auto pin = std::make_shared<AliasPin>(AliasPin{comp, flat});
    return std::shared_ptr<GpuFixedCol>(pin, pin->flat.get());
}

} // namespace fixed_comp_detail
} // namespace tenzza::storage::internal
