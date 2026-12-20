// SPDX-License-Identifier: Apache-2.0
// Portable in-tree RFC 8878 GPU-parallel Zstandard (Zstd) decompressor.
// Zero external dependencies (no libnvcomp, no libhipcomp, no libzstd on device).
// Portable across NVIDIA CUDA (sm_75-sm_90, warpSize 32) and AMD ROCm HIP (wave32/wave64).
#pragma once

#include "tenzza_storage_api.h"
#include "runtime/gpu_compat.hpp"

#include <cstddef>
#include <cstdint>

namespace tenzza::runtime::gpu_zstd {

struct alignas(8) ZstdDevicePageDesc {
    uint64_t src_offset;
    uint64_t dst_offset;
    uint64_t scratch_offset;
    uint32_t compressed_bytes;
    uint32_t expected_uncompressed_bytes;
    uint32_t scratch_cap;
    int32_t codec;
    uint32_t flags;
    uint32_t _pad;
};

static_assert(sizeof(ZstdDevicePageDesc) == 48u, "ZstdDevicePageDesc must be 48 bytes");

// RAII scratch lease for persistent-block Zstd literal buffers in device VRAM.
// Reuses a bounded per-device pool to eliminate steady-state hipMalloc/hipFree latency
// while capping VRAM footprint (<= 64 MiB on <= 32 GiB GPUs, <= 256 MiB on >= 64 GiB GPUs)
// and dynamically shrinking grid width under tight VRAM.
class ZstdScratchLease {
public:
    ZstdScratchLease() = default;
    ZstdScratchLease(const ZstdScratchLease &) = delete;
    ZstdScratchLease &operator=(const ZstdScratchLease &) = delete;
    ~ZstdScratchLease() { Release(); }

    bool Acquire(int device_id, uint32_t zstd_page_count, uint32_t max_expected_bytes,
                 hipStream_t stream);
    void MarkStreamDirty() { stream_dirty_ = true; }
    void ClearStreamDirty() { stream_dirty_ = false; }
    void Release();

    uint8_t *d_lit_scratch() const { return d_lit_scratch_; }
    uint32_t lit_stride() const { return lit_stride_; }
    uint32_t grid_blocks() const { return grid_blocks_; }

private:
    uint8_t *d_lit_scratch_ = nullptr;
    uint8_t *temp_d_scratch_ = nullptr;
    uint32_t lit_stride_ = 0u;
    uint32_t grid_blocks_ = 0u;
    int slot_idx_ = -1;
    hipStream_t stream_ = nullptr;
    bool stream_dirty_ = false;
};

// Launches the portable GPU-parallel RFC 8878 Zstd decompression kernel asynchronously on `stream`.
// When `d_zstd_indices != nullptr`, decodes `d_zstd_indices[0..num_zstd_items-1]`;
// otherwise iterates `0..num_zstd_items-1` directly and processes pages with `codec == TENZZA_CODEC_ZSTD`.
hipError_t LaunchPortableZstdDecompressBatch(const ZstdDevicePageDesc *d_pages,
                                             const uint32_t *d_zstd_indices,
                                             uint32_t num_zstd_items,
                                             const uint8_t *d_src_base,
                                             uint8_t *d_dst_base,
                                             const ZstdScratchLease &scratch_lease,
                                             uint32_t *d_actual_bytes,
                                             int32_t *d_page_status,
                                             int32_t *d_global_err,
                                             hipStream_t stream);

// Launches a trivial 1x1 noop kernel in this TU to eagerly load its GPU code object.
void WarmupGpuZstdModule(hipStream_t stream);

} // namespace tenzza::runtime::gpu_zstd
