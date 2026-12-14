// SPDX-License-Identifier: Apache-2.0
// Pure-C / strict C++11 ABI for GPU `.tzdb` inner+outer encode & decode kernels
// and zero-GPU CPU reference decoders.
// Portable across NVIDIA CUDA & AMD ROCm HIP; zero LibTorch, DuckDB, or vendor headers.
#ifndef TQEX_GPU_TZDB_C_API_H
#define TQEX_GPU_TZDB_C_API_H

#include "tqex_gpu_codec_c_api.h"
#include "tqex_tzdb_format.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Outer compression preference passed to `.tzdb` GPU encoders. */
#define TQEX_TZDB_OUTER_PREF_NONE      ((uint32_t)TQEX_CODEC_NONE)
#define TQEX_TZDB_OUTER_PREF_LZ4_RAW   ((uint32_t)TQEX_CODEC_LZ4_RAW)
#define TQEX_TZDB_OUTER_PREF_RANS_32   ((uint32_t)TQEX_CODEC_RANS_32)
#define TQEX_TZDB_OUTER_PREF_LZ4_RANS  ((uint32_t)TQEX_CODEC_LZ4_RANS)
#define TQEX_TZDB_OUTER_PREF_ZSTD      ((uint32_t)TQEX_CODEC_ZSTD)
#define TQEX_TZDB_OUTER_PREF_AUTO      0xFFFFFFFFu /* Smallest of NONE/LZ4_RAW/RANS_32/LZ4_RANS per 64 KiB block */

/* ============================================================================
 * Encoder Input Descriptors
 * ============================================================================ */

typedef struct TzdbFixedEncodeInput {
    const void *data;           /* Flat array of row_count * elem_bytes (host, or device if SRC_DEVICE) */
    const uint64_t *valid_bits; /* Optional LSB-first validity bitmask (NULL => all valid) */
    uint64_t row_start;         /* Global row start in table */
    uint32_t row_count;         /* Number of rows in this RG */
    uint32_t elem_bytes;        /* Physical width: 1, 2, 4, 8, or 16 */
    uint8_t logical_type;       /* TzdbLogicalType */
    uint8_t is_signed;          /* 1 for signed integer, 0 for unsigned */
    uint8_t is_floating;        /* 1 for float/double, 0 otherwise */
    uint8_t has_null;           /* 1 if valid_bits is non-NULL and may contain NULLs */
} TzdbFixedEncodeInput;

typedef struct TzdbVarcharEncodeInput {
    const uint32_t *offsets;    /* Length row_count + 1; offsets[0] == 0, offsets[row_count] == bytes_len */
    const uint8_t *bytes;       /* Flat forward UTF-8 bytes of length bytes_len */
    const uint64_t *valid_bits; /* Optional LSB-first validity bitmask (NULL => all valid) */
    uint64_t row_start;         /* Global row start in table */
    uint32_t row_count;         /* Number of rows in this RG */
    uint32_t bytes_len;         /* Total byte length of bytes[] */
    uint8_t has_null;           /* 1 if valid_bits is non-NULL and may contain NULLs */
    uint8_t reserved[3];        /* Must be 0 */
} TzdbVarcharEncodeInput;

/* ============================================================================
 * Decoder Chunk Descriptors & VARCHAR GPU LOCAL_DICT Output Structs
 * ============================================================================ */

typedef struct TzdbFixedDecodeChunkDesc {
    uint64_t src_offset;         /* Byte offset into src_buf */
    uint64_t dst_row_offset;     /* Row offset into dst_values / dst_valid_bits */
    uint32_t row_count;          /* Rows in this RG chunk */
    uint32_t compressed_bytes;   /* On-disk byte length at src_offset */
    uint32_t uncompressed_bytes; /* Inner payload byte length after outer decode */
    uint32_t elem_bytes;         /* Physical width: 1, 2, 4, 8, or 16 */
    uint8_t inner_codec;         /* TzdbInnerCodec */
    uint8_t outer_codec;         /* TqexBlockCodecKind */
    uint8_t validity_mode;       /* TzdbValidityMode */
    uint8_t has_minmax;          /* 1 iff min_val/max_val are exact signed int64 bounds */
    int64_t min_val;             /* Exact chunk min (when has_minmax != 0) */
    int64_t max_val;             /* Exact chunk max (when has_minmax != 0) */
} TzdbFixedDecodeChunkDesc;

typedef struct TzdbVarcharDecodeChunkDesc {
    uint64_t src_offset;         /* Byte offset into src_buf */
    uint64_t row_start;          /* Global row start */
    uint32_t row_count;          /* Rows in this RG chunk */
    uint32_t compressed_bytes;   /* On-disk byte length at src_offset */
    uint32_t uncompressed_bytes; /* Inner payload byte length after outer decode */
    uint32_t dict_entries;       /* From TzdbChunkDesc.extra_u32_0 (0 if unknown/non-dict) */
    uint32_t total_dict_bytes;   /* From TzdbChunkDesc.extra_u32_1 (0 if unknown/non-dict) */
    uint8_t inner_codec;         /* TzdbInnerCodec (VARCHAR_CONSTANT / VARCHAR_SORTED_FC_DICT / VARCHAR_RAW) */
    uint8_t outer_codec;         /* TqexBlockCodecKind */
    uint8_t validity_mode;       /* TzdbValidityMode */
    uint8_t reserved;            /* Must be 0 */
} TzdbVarcharDecodeChunkDesc;

/* Per-RG slice metadata inside the COL_VARCHAR_NATIVE_COMP-compatible GPU LOCAL_DICT batch. */
typedef struct TzdbVarcharDecodedRgMeta {
    uint64_t row_start;
    uint32_t row_count;
    uint32_t dict_entries;       /* Entry 0 == NULL sentinel; entries 1..dict_entries-1 are non-null */
    uint32_t empty_code;         /* Empty string dict code, or TZDB_NO_EMPTY_CODE (0xFFFFFFFFu) */
    uint32_t has_null;           /* 1 if any row has code 0 (NULL), 0 otherwise */
    uint32_t bit_width;          /* Original bit width of packed codes */
    uint32_t bytes_len;          /* Byte length of this RG's backwards dictionary pool */
    uint64_t bytes_off;          /* Byte offset into d_bytes */
    uint64_t dict_ends_off;      /* Element offset (uint32_t) into d_dict_ends / weights / hash / len */
    uint64_t codes_off;          /* Element offset (uint32_t) into d_codes */
} TzdbVarcharDecodedRgMeta;

/* Caller-allocated device buffers receiving decoded COL_VARCHAR_NATIVE_COMP LOCAL_DICT data.
 * `d_bytes`, `d_dict_ends`, and `d_codes` are required (device pointers when DST_DEVICE is set,
 * or host pointers when DST_DEVICE is clear).
 * `d_dict_weights`, `d_dict_full_hash`, and `d_dict_entry_len` are optional (may be NULL). */
typedef struct TzdbVarcharDecodedBatchOut {
    uint8_t *d_bytes;                      /* Backwards LOCAL_DICT string bytes across all RGs */
    uint32_t *d_dict_ends;                 /* Backwards idx_buf across all RGs (idx_buf[0] == 0 per RG) */
    uint32_t *d_codes;                     /* Unpacked uint32_t dict codes per row (0 == NULL) */
    uint32_t *d_dict_weights;              /* Optional: row count per dictionary entry */
    uint64_t *d_dict_full_hash;            /* Optional: HashBytes64 per dict entry (0 for NULL/"") */
    uint16_t *d_dict_entry_len;            /* Optional: encoded length (0xFFFF=NULL, 0="", >=32766 -> 0x7FFE) */
    TzdbVarcharDecodedRgMeta *out_rg_meta; /* Host array [num_chunks] filled with exact per-RG slice metadata */
    size_t bytes_cap;                      /* Capacity of d_bytes in bytes */
    size_t dict_ends_cap;                  /* Capacity of d_dict_ends (and optional dict arrays) in elements */
    size_t codes_cap;                      /* Capacity of d_codes in uint32_t elements */
} TzdbVarcharDecodedBatchOut;

/* ============================================================================
 * GPU `.tzdb` Inner+Outer Encode & Decode Entry Points
 * ============================================================================ */

/* Encodes `num_rgs` fixed-width RGs on GPU:
 *   1. Computes exact TzdbRgZoneMap (min, max, null_count, bloom64) and pricing stats.
 *   2. Auto-selects smallest inner codec (CONSTANT / RLE / FOR_BP / DELTA_FOR_BP / DICT_BP / RAW_FIXED).
 *   3. Outer-compresses into 64 KiB micro-blocks per `outer_codec_pref` (AUTO or explicit codec).
 * Writes encoded chunk bytes contiguously into `dst_buf` (host buffer, or device if DST_DEVICE).
 * Sets `out_chunk_descs[i].file_offset` to the byte offset within `dst_buf` and `*out_total_bytes`
 * to total written bytes. If `dst_cap` is too small, sets `*out_total_bytes` to the required size
 * and returns TQEX_CODEC_ERR_OUTPUT_OVERFLOW. */
int32_t tqex_gpu_tzdb_encode_fixed_batch_v1(const TzdbFixedEncodeInput *rgs,
                                            uint32_t num_rgs,
                                            uint32_t outer_codec_pref,
                                            uint32_t io_flags,
                                            void *stream_opaque,
                                            uint8_t *dst_buf,
                                            size_t dst_cap,
                                            TzdbChunkDesc *out_chunk_descs,
                                            size_t *out_total_bytes);

/* Encodes one VARCHAR RG on GPU:
 *   1. Lock-free GPU hash deduplication + ZoneMap (null_count, distinct_count, min_str8, max_str8, bloom64).
 *   2. Exact lexicographical sort of unique non-null strings on GPU.
 *   3. 16-entry restart Front-Coding + LSB-first BitPack codes (or VARCHAR_CONSTANT / VARCHAR_RAW if smaller).
 *   4. Outer-compresses into 64 KiB micro-blocks per `outer_codec_pref`.
 * Writes encoded bytes into `dst_buf` (up to `dst_cap`) and populates `*out_chunk_desc`.
 * If `dst_cap` is insufficient, sets `out_chunk_desc->compressed_bytes` to required size and
 * returns TQEX_CODEC_ERR_OUTPUT_OVERFLOW. */
int32_t tqex_gpu_tzdb_encode_varchar_rg_v1(const TzdbVarcharEncodeInput *input,
                                           uint32_t outer_codec_pref,
                                           uint32_t io_flags,
                                           void *stream_opaque,
                                           uint8_t *dst_buf,
                                           size_t dst_cap,
                                           TzdbChunkDesc *out_chunk_desc);

/* Decodes `num_chunks` compressed fixed-width `.tzdb` chunks on GPU into flat `dst_values`
 * and optional `dst_valid_bits` (when non-NULL). Supports host or device pointers via `io_flags`.
 * Runs batched outer `tqex_gpu_decompress_batch_v1` followed by parallel inner decode kernels. */
int32_t tqex_gpu_tzdb_decode_fixed_batch_v1(const TzdbFixedDecodeChunkDesc *chunks,
                                            uint32_t num_chunks,
                                            const uint8_t *src_buf,
                                            size_t src_total_bytes,
                                            void *dst_values,
                                            size_t dst_values_bytes,
                                            uint64_t *dst_valid_bits,
                                            size_t dst_valid_bytes,
                                            uint32_t io_flags,
                                            void *stream_opaque);

/* Decodes `num_chunks` compressed VARCHAR `.tzdb` chunks on GPU directly into
 * COL_VARCHAR_NATIVE_COMP-compatible backwards LOCAL_DICT buffers in VRAM (or host if
 * TQEX_CODEC_FLAG_DST_DEVICE is not set):
 *   1. Batched outer `tqex_gpu_decompress_batch_v1` across all 64 KiB micro-blocks.
 *   2. Parallel 16-entry restart Front-Coding decode (1 GPU thread per restart group) writing
 *      backwards `d_bytes`, `d_dict_ends`, `d_dict_full_hash`, and `d_dict_entry_len` in one pass.
 *   3. Parallel bit-unpack of `d_codes` and optional `d_dict_weights` accumulation. */
int32_t tqex_gpu_tzdb_decode_varchar_batch_v1(const TzdbVarcharDecodeChunkDesc *chunks,
                                              uint32_t num_chunks,
                                              const uint8_t *src_buf,
                                              size_t src_total_bytes,
                                              TzdbVarcharDecodedBatchOut *out,
                                              uint32_t io_flags,
                                              void *stream_opaque);

/* Outer micro-block frame compression helper on GPU (e.g., for `.tzdb` footer).
 * Writes framed (or raw NONE) bytes into host `dst_buf`, setting `*out_outer_codec` and
 * `*out_compressed_bytes`. */
int32_t tqex_gpu_tzdb_compress_outer_blob_v1(const uint8_t *src_host,
                                             uint32_t src_bytes,
                                             uint32_t outer_codec_pref,
                                             void *stream_opaque,
                                             uint8_t *dst_host,
                                             size_t dst_cap,
                                             uint8_t *out_outer_codec,
                                             uint32_t *out_compressed_bytes);

/* ============================================================================
 * Zero-GPU CPU Reference Decoders (Fallback for `tqex_scan_tzdb` & Validation)
 * ============================================================================ */

/* Decompresses a single outer block (NONE, SNAPPY, LZ4_RAW, RANS_32, LZ4_RANS) on CPU. */
int32_t tqex_cpu_block_decompress_v1(int32_t codec,
                                     const uint8_t *src,
                                     uint32_t src_bytes,
                                     uint8_t *dst,
                                     uint32_t expected_dst_bytes,
                                     uint32_t *out_actual_bytes);

/* Decompresses an outer-framed (TzdbOuterFrameHeader) or raw NONE `.tzdb` blob on CPU. */
int32_t tqex_cpu_tzdb_decompress_outer_v1(uint8_t outer_codec,
                                          const uint8_t *src,
                                          uint32_t src_bytes,
                                          uint8_t *dst,
                                          uint32_t expected_uncompressed_bytes);

/* Decodes one fixed-width `.tzdb` chunk (any outer + any inner codec) on CPU.
 * `dst_values` must hold `desc->row_count * desc->elem_bytes` bytes.
 * `dst_valid_bits` is optional (may be NULL if caller does not need a validity mask);
 * when non-NULL, must hold `tzdb_valid_bitmask_bytes(desc->row_count)` bytes. */
int32_t tqex_cpu_tzdb_decode_fixed_chunk_v1(const TzdbFixedDecodeChunkDesc *desc,
                                            const uint8_t *src_chunk,
                                            void *dst_values,
                                            uint64_t *dst_valid_bits);

/* Decodes one VARCHAR `.tzdb` chunk (any outer + any inner codec) on CPU into standard
 * forward flat `(dst_offsets[row_count + 1], dst_bytes, dst_valid_bits)`.
 * Sets `*out_total_bytes` to the exact decoded byte length. If `dst_bytes == NULL` or
 * `dst_bytes_cap < *out_total_bytes`, sets `*out_total_bytes` and returns
 * TQEX_CODEC_ERR_OUTPUT_OVERFLOW without overflowing `dst_bytes`. */
int32_t tqex_cpu_tzdb_decode_varchar_chunk_v1(const TzdbVarcharDecodeChunkDesc *desc,
                                              const uint8_t *src_chunk,
                                              uint32_t *dst_offsets,
                                              uint8_t *dst_bytes,
                                              size_t dst_bytes_cap,
                                              uint64_t *dst_valid_bits,
                                              size_t *out_total_bytes);

#ifdef __cplusplus
}
#endif

#endif /* TQEX_GPU_TZDB_C_API_H */
