// SPDX-License-Identifier: Apache-2.0
// Internal shared device helpers, bitpacking unpackers, and host utilities for
// native compressed fixed-width column storage (TENZZA_COL_FIXED_COMP).
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero external framework).
#pragma once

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

constexpr uint32_t kBpGroupSize = 2048u;

// ============================================================================
// 1. Unaligned-Safe Device Helpers, Validity Bitmasks & BitPacking Unpacker
// ============================================================================

__device__ __forceinline__ uint16_t ReadUnalignedU16(const uint8_t *p) {
    return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8);
}

__device__ __forceinline__ uint32_t ReadUnalignedU32(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ uint64_t ReadUnalignedU64(const uint8_t *p) {
    return static_cast<uint64_t>(ReadUnalignedU32(p)) |
           (static_cast<uint64_t>(ReadUnalignedU32(p + 4)) << 32);
}

__device__ __forceinline__ uint64_t ReadUnalignedRawU(const uint8_t *p, uint8_t width) {
    if (width == 1u) return static_cast<uint64_t>(p[0]);
    if (width == 2u) return static_cast<uint64_t>(ReadUnalignedU16(p));
    if (width == 4u) return static_cast<uint64_t>(ReadUnalignedU32(p));
    return ReadUnalignedU64(p);
}

// Aligned fixed-width load for payloads guaranteed aligned to `width` bytes
// (e.g., 256B-aligned uncompressed segments or 8B-aligned RLE value arrays at payload_off + 8).
__device__ __forceinline__ uint64_t ReadAlignedRawU(const uint8_t *p, uint8_t width) {
    if (width == 1u) return static_cast<uint64_t>(p[0]);
    if (width == 2u) return static_cast<uint64_t>(*reinterpret_cast<const uint16_t *>(p));
    if (width == 4u) return static_cast<uint64_t>(*reinterpret_cast<const uint32_t *>(p));
    return *reinterpret_cast<const uint64_t *>(p);
}

__host__ __device__ __forceinline__ int64_t ExtendFixedRaw(uint64_t raw, uint8_t width,
                                                           uint8_t is_signed) {
    if (width == 1u) {
        return is_signed ? static_cast<int64_t>(static_cast<int8_t>(raw))
                         : static_cast<int64_t>(static_cast<uint8_t>(raw));
    }
    if (width == 2u) {
        return is_signed ? static_cast<int64_t>(static_cast<int16_t>(raw))
                         : static_cast<int64_t>(static_cast<uint16_t>(raw));
    }
    if (width == 4u) {
        return is_signed ? static_cast<int64_t>(static_cast<int32_t>(raw))
                         : static_cast<int64_t>(static_cast<uint32_t>(raw));
    }
    return static_cast<int64_t>(raw);
}

__device__ __forceinline__ bool SegRowValidDev(const FixedCompSegDesc &seg,
                                               const uint64_t *__restrict__ d_valid_bits,
                                               uint32_t local_row) {
    if (seg.valid_kind == TENZZA_VALID_ALL_VALID) return true;
    if (seg.valid_kind == TENZZA_VALID_ALL_NULL) return false;
    const uint64_t *words = d_valid_bits + (seg.valid_off >> 3);
    return ((words[local_row >> 6] >> (local_row & 63u)) & 1ULL) != 0ULL;
}

struct BpGroupHeader {
    uint8_t mode;
    uint8_t bit_width;
    uint32_t payload_off;
    uint64_t frame_raw;
    uint64_t const_raw;
    uint64_t delta_raw;
};

__device__ __forceinline__ BpGroupHeader DecodeBpGroupHeaderDev(const uint8_t *seg_base,
                                                                const FixedCompSegDesc &seg,
                                                                uint32_t group_idx) {
    BpGroupHeader h{};
    const uint32_t meta_pos = seg.aux_off - (group_idx + 1u) * 4u;
    const uint32_t enc = ReadUnalignedU32(seg_base + meta_pos);
    h.mode = static_cast<uint8_t>(enc >> 24);
    const uint32_t off = enc & 0x00FFFFFFu;
    const uint8_t *gptr = seg_base + off;
    const uint8_t w = seg.src_width;
    const uint8_t max_bits = static_cast<uint8_t>(w * 8u);

    if (h.mode == TENZZA_BP_CONSTANT) {
        h.const_raw = ReadUnalignedRawU(gptr, w);
        h.payload_off = off + w;
    } else if (h.mode == TENZZA_BP_CONSTANT_DELTA) {
        h.frame_raw = ReadUnalignedRawU(gptr, w);
        h.const_raw = ReadUnalignedRawU(gptr + w, w);
        h.payload_off = off + 2u * w;
    } else if (h.mode == TENZZA_BP_FOR) {
        h.frame_raw = ReadUnalignedRawU(gptr, w);
        uint32_t bw = static_cast<uint32_t>(ReadUnalignedRawU(gptr + w, w));
        if (bw > max_bits) bw = max_bits;
        h.bit_width = static_cast<uint8_t>(bw);
        h.payload_off = off + 2u * w;
    } else if (h.mode == TENZZA_BP_DELTA_FOR) {
        h.frame_raw = ReadUnalignedRawU(gptr, w);
        uint32_t bw = static_cast<uint32_t>(ReadUnalignedRawU(gptr + w, w));
        if (bw > max_bits) bw = max_bits;
        h.bit_width = static_cast<uint8_t>(bw);
        h.delta_raw = ReadUnalignedRawU(gptr + 2u * w, w);
        h.payload_off = off + 3u * w;
    }
    return h;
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
    if (bw == 0u) return 0ULL;
    const uint32_t *__restrict__ words = s_bp + sb * bw;
    const uint32_t bit_pos = lane * bw;
    const uint32_t widx = bit_pos >> 5;
    const uint32_t shift = bit_pos & 31u;
    uint64_t val = static_cast<uint64_t>(words[widx]) >> shift;
    if (shift + bw > 32u) {
        val |= static_cast<uint64_t>(words[widx + 1u]) << (32u - shift);
    }
    if (shift + bw > 64u) {
        val |= static_cast<uint64_t>(words[widx + 2u]) << (64u - shift);
    }
    if (bw < 64u) {
        val &= (1ULL << bw) - 1ULL;
    }
    return val;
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

// Lightweight reusable host memcpy worker pool (up to 5 background threads + caller = 6 threads)
// used strictly for pure CPU staging of large (>= 16 MiB) segment payloads into ping-pong pinned
// half-buffers so PCIe DMA is never starved by single-thread memcpy throughput.

inline bool ResolveTzdbFixedType(int32_t col_type, uint8_t &src_width_out, bool &is_signed_out,
                                 bool &is_floating_out) {
    is_floating_out = false;
    switch (static_cast<::TzdbLogicalType>(col_type)) {
    case TZDB_TYPE_BOOL:
    case TZDB_TYPE_UINT8:
        src_width_out = 1u;
        is_signed_out = false;
        return true;
    case TZDB_TYPE_INT8:
        src_width_out = 1u;
        is_signed_out = true;
        return true;
    case TZDB_TYPE_UINT16:
        src_width_out = 2u;
        is_signed_out = false;
        return true;
    case TZDB_TYPE_INT16:
    case TZDB_TYPE_DECIMAL_16:
        src_width_out = 2u;
        is_signed_out = true;
        return true;
    case TZDB_TYPE_UINT32:
        src_width_out = 4u;
        is_signed_out = false;
        return true;
    case TZDB_TYPE_INT32:
    case TZDB_TYPE_DATE:
    case TZDB_TYPE_DECIMAL_32:
        src_width_out = 4u;
        is_signed_out = true;
        return true;
    case TZDB_TYPE_UINT64:
        src_width_out = 8u;
        is_signed_out = false;
        return true;
    case TZDB_TYPE_INT64:
    case TZDB_TYPE_TIMESTAMP:
    case TZDB_TYPE_TIMESTAMP_S:
    case TZDB_TYPE_TIMESTAMP_MS:
    case TZDB_TYPE_TIMESTAMP_NS:
    case TZDB_TYPE_DECIMAL_64:
        src_width_out = 8u;
        is_signed_out = true;
        return true;
    case TZDB_TYPE_FLOAT:
        src_width_out = 4u;
        is_signed_out = true;
        is_floating_out = true;
        return true;
    case TZDB_TYPE_DOUBLE:
        src_width_out = 8u;
        is_signed_out = true;
        is_floating_out = true;
        return true;
    default:
        return false;
    }
}

struct TzdbDecodedSegMeta {
    uint64_t payload_off;
    uint64_t valid_off;
    uint32_t row_count;
    uint8_t valid_kind;
    uint8_t _pad[3];
};

void LaunchComputeTzdbDecodedSegMinMax(uint32_t grid, const TzdbDecodedSegMeta *d_meta,
                                       uint32_t num_dec, const uint8_t *d_payload,
                                       const uint64_t *d_valid_bits, uint8_t src_width,
                                       uint8_t is_signed, int64_t *d_min_out, int64_t *d_max_out,
                                       uint32_t *d_cnt_out, uint32_t *d_hi64_out,
                                       hipStream_t stream);

inline bool IsExactDenseFlatForFixedCol(const GpuFixedCompCol &fc, uint8_t dst_w) {
    if (fc.total_rows == 0ULL || fc.num_segs == 0u || !fc.d_payload || fc.has_null) {
        return false;
    }
    if (dst_w != fc.src_width) return false;
    if (!fc.is_signed) {
        if (!fc.has_minmax || fc.min_val < 0LL) return false;
        if (dst_w == 1u && fc.max_val > 127LL) return false;
        if (dst_w == 2u && fc.max_val > 32767LL) return false;
        if (dst_w == 4u && fc.max_val > INT32_MAX) return false;
    }
    for (uint32_t s = 0u; s < fc.num_segs; ++s) {
        const FixedCompSegDesc &seg = fc.h_segs[s];
        if (seg.encoding != TENZZA_FIXED_SEG_UNCOMPRESSED ||
            seg.valid_kind != TENZZA_VALID_ALL_VALID ||
            seg.src_width != dst_w ||
            seg.payload_off != seg.row_start * static_cast<uint64_t>(dst_w)) {
            return false;
        }
    }
    return true;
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
