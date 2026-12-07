// SPDX-License-Identifier: Apache-2.0
// Pure-C ABI for batched GPU block decompression (outer codecs: SNAPPY, LZ4_RAW, ZSTD, GZIP).
// Portable across GPU backends; zero LibTorch, DuckDB, or vendor runtime headers.
#ifndef TQEX_GPU_CODEC_C_API_H
#define TQEX_GPU_CODEC_C_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum TqexBlockCodecKind {
    TQEX_CODEC_NONE = 0,
    TQEX_CODEC_SNAPPY = 1,
    TQEX_CODEC_LZ4_RAW = 2,
    TQEX_CODEC_ZSTD = 3,
    TQEX_CODEC_GZIP = 4
} TqexBlockCodecKind;

typedef enum TqexGpuCodecStatus {
    TQEX_CODEC_OK = 0,
    TQEX_CODEC_ERR_INVALID_ARG = -1,
    TQEX_CODEC_ERR_UNSUPPORTED = -2,
    TQEX_CODEC_ERR_CORRUPT_INPUT = -3,
    TQEX_CODEC_ERR_OUTPUT_OVERFLOW = -4,
    TQEX_CODEC_ERR_DEVICE = -5
} TqexGpuCodecStatus;

typedef enum TqexGpuCodecCaps {
    TQEX_CODEC_CAP_NONE = 0u,
    TQEX_CODEC_CAP_SNAPPY = 1u << 0,
    TQEX_CODEC_CAP_LZ4_RAW = 1u << 1,
    TQEX_CODEC_CAP_ZSTD = 1u << 2,
    TQEX_CODEC_CAP_GZIP = 1u << 3
} TqexGpuCodecCaps;

// Describes one compressed page inside a contiguous batch buffer.
// `src_offset` indexes into `src_buf`; `dst_offset` indexes into `dst_buf`.
// `expected_uncompressed_bytes` is the exact uncompressed output bound from storage
// metadata and is enforced per tag on device (zero out-of-bounds VRAM writes).
typedef struct TqexGpuCodecPageDesc {
    uint64_t src_offset;
    uint64_t dst_offset;
    uint32_t compressed_bytes;
    uint32_t expected_uncompressed_bytes;
    int32_t codec; // TqexBlockCodecKind
    uint32_t flags; // Reserved; must be 0
} TqexGpuCodecPageDesc;

// Execution I/O pointer placement flags for `tqex_gpu_decompress_batch_v1`.
typedef enum TqexGpuCodecBatchFlags {
    TQEX_CODEC_FLAG_HOST_IO = 0u,
    TQEX_CODEC_FLAG_SRC_DEVICE = 1u << 0,
    TQEX_CODEC_FLAG_DST_DEVICE = 1u << 1
} TqexGpuCodecBatchFlags;

// Probes supported outer block codecs on the active GPU (bitmask of TqexGpuCodecCaps).
// In-tree portable kernels cover SNAPPY and LZ4_RAW; ZSTD/GZIP are enabled when optional
// runtime libnvcomp.so is available.
uint32_t tqex_gpu_codec_probe_v1(void);

// Decompresses `num_pages` pages from `src_buf` (`src_total_bytes`) into `dst_buf`
// (`dst_total_bytes`). `io_flags` is a bitmask of TqexGpuCodecBatchFlags.
// `stream_opaque` is an optional non-blocking GPU stream handle (NULL selects a pool stream).
// When non-NULL, `out_actual_bytes[i]` and `out_page_status[i]` receive per-page output byte
// counts and TqexGpuCodecStatus codes.
// Returns TQEX_CODEC_OK iff every page succeeded with zero bounds errors; otherwise returns
// a negative TqexGpuCodecStatus (fail-closed).
int32_t tqex_gpu_decompress_batch_v1(const TqexGpuCodecPageDesc *pages,
                                     uint32_t num_pages,
                                     const uint8_t *src_buf,
                                     size_t src_total_bytes,
                                     uint8_t *dst_buf,
                                     size_t dst_total_bytes,
                                     uint32_t io_flags,
                                     void *stream_opaque,
                                     uint32_t *out_actual_bytes,
                                     int32_t *out_page_status);

#ifdef __cplusplus
}
#endif

#endif // TQEX_GPU_CODEC_C_API_H
