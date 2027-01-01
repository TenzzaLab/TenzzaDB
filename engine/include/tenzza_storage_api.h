/* SPDX-License-Identifier: Apache-2.0
 * Pure-C11 ABI for GPU Resident Column Store (27-Slot Pure Storage Vtable — 0 Operator Slots),
 * Batched GPU Block Compression/Decompression Codecs, `.tzdb` GPU/CPU Codecs,
 * Multi-Stream Scratch Arena Telemetry, and Ephemeral LocalDict Weighted Extraction.
 * Host-safe header: zero vendor GPU runtime, LibTorch, or DuckDB C++ types.
 */
#ifndef TENZZA_STORAGE_API_H
#define TENZZA_STORAGE_API_H

#include "tenzza_types.h"
#include "tenzza_tzdb_format.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Batched GPU Block Codec ABI (SNAPPY, LZ4_RAW, ZSTD, GZIP, RANS_32, LZ4_RANS)
 * ============================================================================ */

typedef enum TenzzaBlockCodecKind {
    TENZZA_CODEC_NONE = 0,
    TENZZA_CODEC_SNAPPY = 1,
    TENZZA_CODEC_LZ4_RAW = 2,
    TENZZA_CODEC_ZSTD = 3,
    TENZZA_CODEC_GZIP = 4,
    TENZZA_CODEC_RANS_32 = 5,
    TENZZA_CODEC_LZ4_RANS = 6
} TenzzaBlockCodecKind;

typedef enum TenzzaCodecStatus {
    TENZZA_CODEC_OK = 0,
    TENZZA_CODEC_ERR_INVALID_ARG = -1,
    TENZZA_CODEC_ERR_UNSUPPORTED = -2,
    TENZZA_CODEC_ERR_CORRUPT_INPUT = -3,
    TENZZA_CODEC_ERR_OUTPUT_OVERFLOW = -4,
    TENZZA_CODEC_ERR_DEVICE = -5
} TenzzaCodecStatus;

typedef enum TenzzaCodecCaps {
    TENZZA_CODEC_CAP_NONE = 0u,
    TENZZA_CODEC_CAP_SNAPPY = 1u << 0,
    TENZZA_CODEC_CAP_LZ4_RAW = 1u << 1,
    TENZZA_CODEC_CAP_ZSTD = 1u << 2,
    TENZZA_CODEC_CAP_GZIP = 1u << 3,
    TENZZA_CODEC_CAP_RANS_32 = 1u << 4,
    TENZZA_CODEC_CAP_LZ4_RANS = 1u << 5,
    TENZZA_CODEC_CAP_COMPRESS = 1u << 6
} TenzzaCodecCaps;

typedef enum TenzzaCodecBatchFlags {
    TENZZA_CODEC_FLAG_HOST_IO = 0u,
    TENZZA_CODEC_FLAG_SRC_DEVICE = 1u << 0,
    TENZZA_CODEC_FLAG_DST_DEVICE = 1u << 1
} TenzzaCodecBatchFlags;

typedef struct TenzzaCodecPageDesc {
    uint64_t src_offset;
    uint64_t dst_offset;
    uint32_t compressed_bytes;
    uint32_t expected_uncompressed_bytes;
    int32_t codec;  /* TenzzaBlockCodecKind */
    uint32_t flags; /* Reserved; must be 0 */
} TenzzaCodecPageDesc;

typedef struct TenzzaCodecCompressPageDesc {
    uint64_t src_offset;
    uint64_t dst_offset;
    uint32_t uncompressed_bytes;
    uint32_t max_compressed_bytes;
    int32_t codec;  /* TenzzaBlockCodecKind (NONE, LZ4_RAW, RANS_32, LZ4_RANS) */
    uint32_t flags; /* Reserved; must be 0 */
} TenzzaCodecCompressPageDesc;

/* Probes supported outer block codecs on the active GPU (bitmask of TenzzaCodecCaps). */
uint32_t tenzza_codec_probe(void);

int32_t tenzza_codec_decompress_batch(const TenzzaCodecPageDesc *pages,
                                      uint32_t num_pages,
                                      const uint8_t *src_buf,
                                      size_t src_total_bytes,
                                      uint8_t *dst_buf,
                                      size_t dst_total_bytes,
                                      uint32_t io_flags,
                                      TenzzaStream stream,
                                      uint32_t *out_actual_bytes,
                                      int32_t *out_page_status);

int32_t tenzza_codec_compress_batch(const TenzzaCodecCompressPageDesc *pages,
                                    uint32_t num_pages,
                                    const uint8_t *src_buf,
                                    size_t src_total_bytes,
                                    uint8_t *dst_buf,
                                    size_t dst_total_bytes,
                                    uint32_t io_flags,
                                    TenzzaStream stream,
                                    uint32_t *out_compressed_bytes,
                                    int32_t *out_page_status);

/* ============================================================================
 * `.tzdb` Inner+Outer GPU & CPU Reference Codec ABI
 * ============================================================================ */

#define TENZZA_TZDB_OUTER_PREF_NONE      ((uint32_t)TENZZA_CODEC_NONE)
#define TENZZA_TZDB_OUTER_PREF_LZ4_RAW   ((uint32_t)TENZZA_CODEC_LZ4_RAW)
#define TENZZA_TZDB_OUTER_PREF_RANS_32   ((uint32_t)TENZZA_CODEC_RANS_32)
#define TENZZA_TZDB_OUTER_PREF_LZ4_RANS  ((uint32_t)TENZZA_CODEC_LZ4_RANS)
#define TENZZA_TZDB_OUTER_PREF_ZSTD      ((uint32_t)TENZZA_CODEC_ZSTD)
#define TENZZA_TZDB_OUTER_PREF_AUTO      0xFFFFFFFFu

typedef struct TzdbFixedEncodeInput {
    const void *data;           /* Flat array of row_count * elem_bytes */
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

typedef struct TzdbFixedDecodeChunkDesc {
    uint64_t src_offset;         /* Byte offset into src_buf */
    uint64_t dst_row_offset;     /* Row offset into dst_values / dst_valid_bits */
    uint32_t row_count;          /* Rows in this RG chunk */
    uint32_t compressed_bytes;   /* On-disk byte length at src_offset */
    uint32_t uncompressed_bytes; /* Inner payload byte length after outer decode */
    uint32_t elem_bytes;         /* Physical width: 1, 2, 4, 8, or 16 */
    uint8_t inner_codec;         /* TzdbInnerCodec */
    uint8_t outer_codec;         /* TenzzaBlockCodecKind */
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
    uint8_t inner_codec;         /* TzdbInnerCodec */
    uint8_t outer_codec;         /* TenzzaBlockCodecKind */
    uint8_t validity_mode;       /* TzdbValidityMode */
    uint8_t reserved;            /* Must be 0 */
} TzdbVarcharDecodeChunkDesc;

typedef struct TzdbVarcharDecodedRgMeta {
    uint64_t row_start;
    uint32_t row_count;
    uint32_t dict_entries;       /* Entry 0 == NULL sentinel; entries 1..dict_entries-1 non-null */
    uint32_t empty_code;         /* Empty string dict code, or TZDB_NO_EMPTY_CODE */
    uint32_t has_null;           /* 1 if any row has code 0 (NULL), 0 otherwise */
    uint32_t bit_width;          /* Original bit width of packed codes */
    uint32_t bytes_len;          /* Byte length of this RG's backwards dictionary pool */
    uint64_t bytes_off;          /* Byte offset into d_bytes */
    uint64_t dict_ends_off;      /* Element offset (uint32_t) into d_dict_ends / weights / hash / len */
    uint64_t codes_off;          /* Element offset (uint32_t) into d_codes */
} TzdbVarcharDecodedRgMeta;

typedef struct TzdbVarcharDecodedBatchOut {
    uint8_t *d_bytes;                      /* Backwards LOCAL_DICT string bytes across all RGs */
    uint32_t *d_dict_ends;                 /* Backwards idx_buf across all RGs */
    uint32_t *d_codes;                     /* Unpacked uint32_t dict codes per row (0 == NULL) */
    uint32_t *d_dict_weights;              /* Optional: row count per dictionary entry */
    uint64_t *d_dict_full_hash;            /* Optional: HashBytes64 per dict entry */
    uint16_t *d_dict_entry_len;            /* Optional: encoded length (0xFFFF=NULL, 0="") */
    TzdbVarcharDecodedRgMeta *out_rg_meta; /* Host array [num_chunks] */
    size_t bytes_cap;
    size_t dict_ends_cap;
    size_t codes_cap;
} TzdbVarcharDecodedBatchOut;

int32_t tenzza_tzdb_encode_fixed_batch(const TzdbFixedEncodeInput *rgs,
                                       uint32_t num_rgs,
                                       uint32_t outer_codec_pref,
                                       uint32_t io_flags,
                                       TenzzaStream stream,
                                       uint8_t *dst_buf,
                                       size_t dst_cap,
                                       TzdbChunkDesc *out_chunk_descs,
                                       size_t *out_total_bytes);

int32_t tenzza_tzdb_encode_varchar_rg(const TzdbVarcharEncodeInput *input,
                                      uint32_t outer_codec_pref,
                                      uint32_t io_flags,
                                      TenzzaStream stream,
                                      uint8_t *dst_buf,
                                      size_t dst_cap,
                                      TzdbChunkDesc *out_chunk_desc);

int32_t tenzza_tzdb_decode_fixed_batch(const TzdbFixedDecodeChunkDesc *chunks,
                                       uint32_t num_chunks,
                                       const uint8_t *src_buf,
                                       size_t src_total_bytes,
                                       void *dst_values,
                                       size_t dst_values_bytes,
                                       uint64_t *dst_valid_bits,
                                       size_t dst_valid_bytes,
                                       uint32_t io_flags,
                                       TenzzaStream stream);

int32_t tenzza_tzdb_decode_varchar_batch(const TzdbVarcharDecodeChunkDesc *chunks,
                                         uint32_t num_chunks,
                                         const uint8_t *src_buf,
                                         size_t src_total_bytes,
                                         TzdbVarcharDecodedBatchOut *out,
                                         uint32_t io_flags,
                                         TenzzaStream stream);

int32_t tenzza_tzdb_compress_outer_blob(const uint8_t *src_host,
                                        uint32_t src_bytes,
                                        uint32_t outer_codec_pref,
                                        TenzzaStream stream,
                                        uint8_t *dst_host,
                                        size_t dst_cap,
                                        uint8_t *out_outer_codec,
                                        uint32_t *out_compressed_bytes);

/* Zero-GPU CPU Reference Decoders (Fallback for tenzza_scan_tzdb & Validation). */
int32_t tenzza_cpu_block_decompress(int32_t codec,
                                    const uint8_t *src,
                                    uint32_t src_bytes,
                                    uint8_t *dst,
                                    uint32_t expected_dst_bytes,
                                    uint32_t *out_actual_bytes);

int32_t tenzza_cpu_tzdb_decompress_outer(uint8_t outer_codec,
                                         const uint8_t *src,
                                         uint32_t src_bytes,
                                         uint8_t *dst,
                                         uint32_t expected_uncompressed_bytes);

int32_t tenzza_cpu_tzdb_decode_fixed_chunk(const TzdbFixedDecodeChunkDesc *desc,
                                           const uint8_t *src_chunk,
                                           void *dst_values,
                                           uint64_t *dst_valid_bits);

int32_t tenzza_cpu_tzdb_decode_varchar_chunk(const TzdbVarcharDecodeChunkDesc *desc,
                                             const uint8_t *src_chunk,
                                             uint32_t *dst_offsets,
                                             uint8_t *dst_bytes,
                                             size_t dst_bytes_cap,
                                             uint64_t *dst_valid_bits,
                                             size_t *out_total_bytes);

/* ============================================================================
 * GPU Resident Column Store Descriptors & 27-Slot Pure Storage Vtable
 * ============================================================================ */

typedef enum TenzzaColLayout {
    TENZZA_COL_ABSENT = 0,
    TENZZA_COL_FIXED = 1,
    TENZZA_COL_VARCHAR_FLAT = 2,
    TENZZA_COL_VARCHAR_COMP = 3,
    TENZZA_COL_VARCHAR_DICT = 4,
    TENZZA_COL_VARCHAR_NATIVE_COMP = 5,
    TENZZA_COL_FIXED_COMP = 6,
    TENZZA_COL_FIXED_128 = 7
} TenzzaColLayout;

typedef enum TenzzaValidityKind {
    TENZZA_VALID_ALL_VALID = 0,
    TENZZA_VALID_ALL_NULL = 1,
    TENZZA_VALID_BITMASK = 2
} TenzzaValidityKind;

typedef enum TenzzaFixedCompEncoding {
    TENZZA_FIXED_SEG_CONST_VAL = 0,
    TENZZA_FIXED_SEG_CONST_ALL_NULL = 1,
    TENZZA_FIXED_SEG_RLE = 2,
    TENZZA_FIXED_SEG_BITPACKING = 3,
    TENZZA_FIXED_SEG_UNCOMPRESSED = 4
} TenzzaFixedCompEncoding;

typedef enum TenzzaBitpackingMode {
    TENZZA_BP_CONSTANT = 2,
    TENZZA_BP_CONSTANT_DELTA = 3,
    TENZZA_BP_DELTA_FOR = 4,
    TENZZA_BP_FOR = 5
} TenzzaBitpackingMode;

typedef enum TenzzaVarcharNativeEncoding {
    TENZZA_VNATIVE_SEG_LOCAL_DICT = 0,
    TENZZA_VNATIVE_SEG_FSST = 1,
    TENZZA_VNATIVE_SEG_UNCOMPRESSED_INBLOCK = 2,
    TENZZA_VNATIVE_SEG_FALLBACK_FLAT = 3,
    TENZZA_VNATIVE_SEG_DICT_FSST = 4
} TenzzaVarcharNativeEncoding;

typedef struct TenzzaFixedCompSegInput {
    uint64_t row_start;
    uint32_t row_count;
    int32_t encoding;               /* TenzzaFixedCompEncoding */
    uint8_t src_width;              /* 1, 2, 4, or 8 bytes */
    uint8_t is_signed;              /* 1 = signed integer, 0 = unsigned integer */
    uint8_t seg_has_null;           /* 1 iff segment can contain NULLs */
    uint8_t valid_kind;             /* TenzzaValidityKind */
    int64_t const_val;              /* value for TENZZA_FIXED_SEG_CONST_VAL */
    int64_t min_val;                /* exact segment min when has_minmax != 0 */
    int64_t max_val;                /* exact segment max when has_minmax != 0 */
    int32_t has_minmax;
    uint32_t entry_count;           /* RLE entry count or BitPacking group count */
    uint32_t aux_off;               /* RLE run_lengths offset or BitPacking meta_end_off */
    uint32_t payload_bytes;
    const uint8_t *payload_ptr;
    uint32_t valid_bytes;
    uint32_t _pad;
    const uint64_t *valid_bits_ptr;
} TenzzaFixedCompSegInput;

typedef struct TenzzaVarcharNativeSegInput {
    uint64_t row_start;
    uint32_t row_count;
    int32_t encoding;               /* TenzzaVarcharNativeEncoding */
    uint8_t bit_width;              /* bitpacking width (0..32) */
    uint8_t has_symtable;           /* FSST: 1 if symbol table present; DICT_FSST: sub-mode */
    uint8_t seg_has_null;           /* 1 iff segment can contain NULLs */
    uint8_t valid_kind;             /* TenzzaValidityKind */
    uint32_t num_entries;           /* LOCAL_DICT: total dictionary entries (code 0 = NULL) */
    uint32_t empty_code;            /* LOCAL_DICT: empty-string code, or 0xFFFFFFFFu */
    uint32_t packed_bytes;
    const uint8_t *packed_ptr;
    uint32_t idx_count;
    uint32_t bytes_len;
    const uint32_t *idx_ptr;
    const uint8_t *bytes_ptr;
    const uint64_t *fsst_sym_table;
    const uint8_t *fsst_sym_len;
    const uint8_t *fsst_sym_utf8_len;
    const uint64_t *fsst_sym_has_nl;
    uint32_t valid_bytes;
    uint32_t _pad;
    const uint64_t *valid_bits_ptr;
} TenzzaVarcharNativeSegInput;

typedef struct TenzzaStorageStats {
    uint64_t eviction_count;
    uint64_t resident_bytes;
    int32_t last_col_layout;        /* TenzzaColLayout */
    uint32_t _pad;
    uint64_t compressed_segs_loaded;
} TenzzaStorageStats;

typedef struct TenzzaArenaPoolStats {
    uint32_t total_slots;
    uint32_t fast_slots;
    uint32_t heavy_slots;
    uint32_t active_fast_slots;
    uint32_t active_heavy_slots;
    uint32_t max_concurrent_active;
    uint64_t fast_acquires;
    uint64_t heavy_acquires;
    uint64_t fast_wait_ns;
    uint64_t heavy_wait_ns;
    uint64_t dynamic_borrow_bytes;
    uint64_t dynamic_borrow_peak_bytes;
    uint64_t single_flight_coalesced;
} TenzzaArenaPoolStats;

typedef struct TenzzaVarcharCompUpload {
    const uint8_t *dict_bytes;
    uint64_t dict_nbytes;
    const uint32_t *dict_ends;
    const uint32_t *dict_weights;
    uint32_t num_dict_entries;

    const uint8_t *fsst_cbytes;
    uint64_t fsst_cbytes_len;
    const uint32_t *fsst_coffs;
    const uint32_t *fsst_clens;
    const uint32_t *fsst_row_ids;
    const uint32_t *fsst_row_seg;
    const uint64_t *fsst_sym_table;
    const uint8_t *fsst_sym_len;
    const uint32_t *fsst_blk_seg;
    const uint32_t *fsst_blk_rstart;
    const uint32_t *fsst_blk_rend;
    uint32_t num_fsst_rows;
    uint32_t num_fsst_segs;
    uint32_t num_fsst_blocks;

    const uint16_t *row_len;
    const uint32_t *row_ref;
    int32_t has_len_overflow;

    uint64_t total_rows;
    uint64_t empty_rows;
    uint64_t null_rows;
} TenzzaVarcharCompUpload;

/* Wave reader callbacks for double-buffered streaming `.tzdb` columnar uploads. */
typedef int (*TenzzaTzdbFixedWaveReadFn)(void *ctx,
                                         uint32_t rg_begin,
                                         uint32_t rg_end,
                                         uint8_t *dst_pinned_4k,
                                         size_t dst_cap,
                                         TzdbFixedDecodeChunkDesc *wave_descs,
                                         size_t *out_bytes_written);

typedef int (*TenzzaTzdbVarcharWaveReadFn)(void *ctx,
                                           uint32_t rg_begin,
                                           uint32_t rg_end,
                                           uint8_t *dst_pinned_4k,
                                           size_t dst_cap,
                                           TzdbVarcharDecodeChunkDesc *wave_descs,
                                           size_t *out_bytes_written);

/* Pure Storage / Cache / Upload / Codec / Arena / Pin / Evict / Stats / Warmup Vtable (27 slots).
 * ZERO operator or scan slots: resident fixed-agg fast paths live in tenzza_agg_api.h. */
typedef struct TenzzaColumnStoreAPI {
    /* Store management [0..5] */
    int32_t (*has_col)(TenzzaColKey key);
    int (*upload_fixed)(TenzzaColKey key, const void *data, int32_t src_width_bytes,
                        const uint8_t *valid, uint64_t rows, int32_t has_null);
    int (*upload_varchar_flat)(TenzzaColKey key, const uint8_t *bytes, uint64_t nbytes,
                               const uint32_t *ends, const uint32_t *ne_row_ids, uint32_t ne_rows,
                               const uint16_t *row_len, uint64_t total_rows,
                               uint64_t empty_rows, uint64_t null_rows);
    int (*upload_varchar_comp)(TenzzaColKey key, const TenzzaVarcharCompUpload *in);
    void (*clear_all)(void);
    uint64_t (*resident_bytes)(void);

    /* Streaming GPU Global Dictionary Builder (TENZZA_COL_VARCHAR_DICT) [6..12] */
    void *(*dict_builder_create)(TenzzaColKey key, uint64_t total_rows);
    int (*dict_builder_push_dict_seg)(void *builder,
                                      const uint8_t *dict_bytes, uint32_t dict_nbytes,
                                      const uint32_t *dict_ends, uint32_t num_entries,
                                      const uint32_t *row_seg_codes, uint32_t seg_start_row,
                                      uint32_t seg_rows, uint32_t empty_code);
    int (*dict_builder_push_fsst_seg)(void *builder,
                                      const uint8_t *cbytes, uint32_t cbytes_len,
                                      const uint32_t *coffs, const uint32_t *clens,
                                      const uint32_t *abs_row_ids, uint32_t num_ne_rows,
                                      const uint64_t sym_table[256], const uint8_t sym_len[256]);
    int (*dict_builder_push_flat_rows)(void *builder,
                                       const uint8_t *bytes, uint32_t nbytes,
                                       const uint32_t *ends, const uint32_t *abs_row_ids,
                                       uint32_t num_ne_rows);
    int (*dict_builder_mark_nulls)(void *builder,
                                   const uint32_t *null_row_ids, uint32_t num_nulls,
                                   uint64_t empty_rows_delta);
    int (*dict_builder_finish)(void *builder);
    void (*dict_builder_destroy)(void *builder);

    /* Compressed Native Storage Uploads & Storage Diagnostics [13..15] */
    int (*upload_fixed_comp)(TenzzaColKey key, const TenzzaFixedCompSegInput *segs,
                             uint32_t num_segs, uint64_t total_rows, int32_t src_width_bytes,
                             int32_t is_signed, int32_t has_null);
    int (*upload_varchar_native_comp)(TenzzaColKey key, const TenzzaVarcharNativeSegInput *segs,
                                      uint32_t num_segs, uint64_t total_rows, int32_t has_null);
    int (*get_storage_stats)(TenzzaStorageStats *out);

    /* Batched outer block codec decompression & multi-stream ScratchArenaPool telemetry [16..17] */
    int32_t (*gpu_decompress_batch)(const TenzzaCodecPageDesc *pages, uint32_t num_pages,
                                    const uint8_t *src_buf, size_t src_total_bytes,
                                    uint8_t *dst_buf, size_t dst_total_bytes,
                                    uint32_t io_flags, TenzzaStream stream,
                                    uint32_t *out_actual_bytes, int32_t *out_page_status);
    int (*arena_pool_stats)(TenzzaArenaPoolStats *out);

    /* Incremental per-table cache invalidation, on-demand LRU eviction & explicit VRAM pinning [18..21] */
    int (*invalidate_table)(uint64_t table_hash, uint64_t *freed_bytes_out);
    int (*evict_to_free)(uint64_t target_free_bytes, uint64_t *freed_bytes_out);
    int (*set_table_pinned)(uint64_t table_hash, const uint32_t *col_ids, uint32_t num_cols,
                            int32_t pinned, uint64_t *pinned_bytes_out);
    uint64_t (*pinned_bytes)(void);

    /* Zero-data GPU runtime, kernel module, PinnedRingPool & ScratchArena pre-warm [22] */
    int (*warmup_runtime)(void);

    /* Direct & double-buffered streaming `.tzdb` GPU-compressed columnar uploaders [23..26] */
    int (*upload_tzdb_fixed_col)(TenzzaColKey key, const TzdbFixedDecodeChunkDesc *chunks,
                                 uint32_t num_chunks, const uint8_t *src_buf,
                                 size_t src_total_bytes, uint64_t total_rows,
                                 int32_t has_null, int32_t col_type);
    int (*upload_tzdb_varchar_col)(TenzzaColKey key, const TzdbVarcharDecodeChunkDesc *chunks,
                                   uint32_t num_chunks, const uint8_t *src_buf,
                                   size_t src_total_bytes, uint64_t total_rows,
                                   int32_t has_null);
    int (*upload_tzdb_fixed_stream)(TenzzaColKey key, const TzdbFixedDecodeChunkDesc *chunks,
                                    uint32_t num_chunks, uint64_t total_rows, int32_t has_null,
                                    int32_t col_type, TenzzaTzdbFixedWaveReadFn wave_read_fn,
                                    void *wave_ctx);
    int (*upload_tzdb_varchar_stream)(TenzzaColKey key, const TzdbVarcharDecodeChunkDesc *chunks,
                                      uint32_t num_chunks, uint64_t total_rows, int32_t has_null,
                                      TenzzaTzdbVarcharWaveReadFn wave_read_fn, void *wave_ctx);
} TenzzaColumnStoreAPI;

#if defined(__cplusplus) && (__cplusplus >= 201103L)
static_assert(sizeof(TenzzaColumnStoreAPI) == 27u * sizeof(void (*)(void)),
              "TenzzaColumnStoreAPI must contain exactly 27 pure storage slots");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(TenzzaColumnStoreAPI) == 27u * sizeof(void (*)(void)),
               "TenzzaColumnStoreAPI must contain exactly 27 pure storage slots");
#endif

typedef struct TenzzaLocalDictWeightsPlan {
    uint64_t out_rows;     /* surviving unique LocalDict entries M (including <= 1 NULL entry) */
    uint64_t out_bytes;    /* exact total flat VARCHAR payload bytes across M entries */
    uint8_t out_has_nulls; /* 1 iff any SQL NULL row passed the filter */
    uint8_t _pad[7];
} TenzzaLocalDictWeightsPlan;

/* Returns the singleton 27-slot pure storage vtable. */
const TenzzaColumnStoreAPI *tenzza_storage_column_store_api(void);

/* Reports multi-stream ScratchArenaPool utilization and borrow statistics. */
int32_t tenzza_storage_arena_pool_stats(TenzzaArenaPoolStats *out);

/* Two-phase ephemeral compressed-domain weighted extraction for resident LOCAL_DICT columns.
 * Returns 0 if eligible & prepared, 1 if ineligible, <0 on invalid arg or device error. */
int32_t tenzza_storage_local_dict_weights_prepare(uint64_t table_hash,
                                                  uint64_t ref_table_rows,
                                                  uint32_t col_idx,
                                                  const uint64_t *d_filter_bitmask_or_null,
                                                  uint64_t row_count,
                                                  uint64_t max_entries_cap,
                                                  TenzzaLocalDictWeightsPlan *out_plan,
                                                  void **out_handle,
                                                  int32_t device_id);

int32_t tenzza_storage_local_dict_weights_materialize(void *handle,
                                                      void *d_varchar_bytes,
                                                      uint32_t *d_varchar_offsets,
                                                      uint32_t *d_varchar_lengths,
                                                      uint64_t *d_varchar_valid,
                                                      int64_t *d_weights,
                                                      int32_t device_id);

void tenzza_storage_local_dict_weights_destroy(void *handle);


/* ============================================================================
 * M6.1 Writable .tzdb Delete-Vector Bitmask GPU Primitives
 * ============================================================================ */

/* Builds surviving uint32 row IDs for rows [row_offset, row_offset + row_count)
 * where bit == 0 in d_delete_bits (bit == 1 means DELETED). */
int32_t tenzza_tzdb_delta_build_alive_row_ids(const uint64_t *d_delete_bits,
                                              uint64_t row_offset,
                                              uint64_t row_count,
                                              uint32_t *d_alive_row_ids_out,
                                              uint64_t *h_alive_count_out,
                                              int32_t device_id);

/* Intersects a query filter bitmask d_filter_bits_inout with ~d_delete_bits in-place on GPU. */
int32_t tenzza_tzdb_delta_mask_filter_bits(uint64_t *d_filter_bits_inout,
                                           const uint64_t *d_delete_bits,
                                           uint64_t row_offset,
                                           uint64_t row_count,
                                           int32_t device_id);

/* ============================================================================
 * M6.2 Open Lakehouse 3-Tier Direct GPU Storage I/O (GDS -> io_uring -> pread)
 * ============================================================================ */

typedef enum TenzzaLakehouseIoTransport {
    TENZZA_IO_TRANSPORT_PREAD = 0,
    TENZZA_IO_TRANSPORT_IO_URING = 1,
    TENZZA_IO_TRANSPORT_GDS_CUFILE = 2
} TenzzaLakehouseIoTransport;

typedef struct TenzzaLakehouseIoReadReq {
    int32_t fd;            /* Open POSIX file descriptor (O_DIRECT preferred for GDS) */
    uint32_t flags;        /* Reserved (0) */
    uint64_t file_offset;  /* Byte offset in file */
    uint64_t byte_length;  /* Exact bytes to read */
    void *d_dst_buf;       /* Destination GPU device pointer (tenzza_device_alloc) */
} TenzzaLakehouseIoReadReq; /* 32 bytes */

#if defined(__cplusplus) && (__cplusplus >= 201103L)
static_assert(sizeof(TenzzaLakehouseIoReadReq) == 32u, "TenzzaLakehouseIoReadReq must be 32 bytes");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(TenzzaLakehouseIoReadReq) == 32u, "TenzzaLakehouseIoReadReq must be 32 bytes");
#endif

/* Probes active TenzzaLakehouseIoTransport respecting TENZZA_IO_TRANSPORT env
 * ("auto" | "gds" | "io_uring" | "pread"). Uses dlopen("libcufile.so.0") only;
 * silently falls back to io_uring -> pread on non-GDS / WSL2 / ROCm hosts. */
int32_t tenzza_lakehouse_io_probe_transport(int32_t device_id);

/* Executes a batch of storage-to-GPU reads using highest available transport tier. */
int32_t tenzza_lakehouse_io_read_batch(const TenzzaLakehouseIoReadReq *reqs,
                                       uint32_t num_reqs,
                                       TenzzaStream stream,
                                       int32_t *transport_used_out,
                                       int32_t device_id);

/* Releases cached GDS cuFileHandle_t state associated with a POSIX fd before close(fd). */
void tenzza_lakehouse_io_release_fd(int32_t fd);

/* ============================================================================
 * GPU-Native Parquet Inner Page Decoder C ABI (Zero D2H->CPU->H2D Bounce)
 * ============================================================================ */

typedef enum TenzzaParquetInnerEncoding {
    TENZZA_PQ_ENC_PLAIN = 0,
    TENZZA_PQ_ENC_RLE_DICTIONARY = 1,
    TENZZA_PQ_ENC_DELTA_BINARY_PACKED = 2,
    TENZZA_PQ_ENC_BYTE_STREAM_SPLIT = 3
} TenzzaParquetInnerEncoding;

typedef struct TenzzaParquetPageDecodeReq {
    const uint8_t *d_page_bytes;     /* Uncompressed page payload in GPU VRAM */
    const uint8_t *d_def_bytes;      /* Optional def-level stream in VRAM (NULL if all valid) */
    uint32_t page_byte_len;          /* Byte length of d_page_bytes */
    uint32_t def_byte_len;           /* Byte length of d_def_bytes */
    uint32_t num_values;             /* Logical rows in this page (including NULLs) */
    uint32_t row_offset;             /* Output row offset within destination column */
    uint16_t encoding;               /* TenzzaParquetInnerEncoding */
    uint16_t flags;                  /* bit 0: has_nulls, bit 1: is_v2_def, bit 2: is_flba */
    uint16_t physical_byte_width;    /* Physical Parquet element bytes (1/2/4/8/16 or FLBA len) */
    uint16_t dict_bit_width;         /* Optional pre-parsed bit width (0 = read 1st byte of page) */
    uint64_t reserved;               /* Reserved (0) */
} TenzzaParquetPageDecodeReq;        /* 48 bytes */

typedef struct TenzzaParquetColDecodeOut {
    void *d_out_data;                /* Destination fixed values or VARCHAR flat bytes */
    uint64_t *d_out_valid_bits;      /* Destination packed LSB validity bitmask (or NULL) */
    uint32_t *d_out_offsets;         /* Destination VARCHAR offsets[total_rows+1] or dict codes[N] */
    uint32_t *d_out_lengths;         /* Destination VARCHAR lengths[total_rows] (or NULL) */
    const uint8_t *d_dict_bytes;     /* Optional VRAM dictionary page bytes (RLE_DICTIONARY) */
    uint64_t total_rows;             /* Total logical rows across all pages of column */
    uint32_t dict_byte_len;          /* Byte length of d_dict_bytes */
    uint32_t dict_num_values;        /* Number of entries in dictionary page */
    int32_t dst_dtype;               /* Target TenzzaDType */
    uint32_t flags;                  /* bit 0: emit_dict_codes_only (VARCHAR_DICT_TRANSIENT) */
    uint64_t out_data_cap_bytes;     /* Capacity of d_out_data in bytes */
    uint64_t *h_out_null_count;      /* Optional host output: total NULL rows decoded */
} TenzzaParquetColDecodeOut;         /* 80 bytes */

#if defined(__cplusplus) && (__cplusplus >= 201103L)
static_assert(sizeof(TenzzaParquetPageDecodeReq) == 48u, "TenzzaParquetPageDecodeReq must be 48 bytes");
static_assert(sizeof(TenzzaParquetColDecodeOut) == 80u, "TenzzaParquetColDecodeOut must be 80 bytes");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(TenzzaParquetPageDecodeReq) == 48u, "TenzzaParquetPageDecodeReq must be 48 bytes");
_Static_assert(sizeof(TenzzaParquetColDecodeOut) == 80u, "TenzzaParquetColDecodeOut must be 80 bytes");
#endif

/* Decodes a batch of uncompressed VRAM Parquet pages for one column directly into GPU output
 * buffers (fixed FLAT, VARCHAR FLAT, or VARCHAR_DICT_TRANSIENT u32 codes) without host bounce. */
int32_t tenzza_parquet_decode_page_batch(const TenzzaParquetPageDecodeReq *pages,
                                         uint32_t num_pages,
                                         const TenzzaParquetColDecodeOut *col_out,
                                         TenzzaStream stream,
                                         int32_t device_id);

/* ============================================================================
 * Stream-While-Populate RG Ingestion C ABI (TENZZA_MEM_POOL_STORE)
 * Standalone extern "C" entrypoints; TenzzaColumnStoreAPI remains exact 27 slots.
 * ============================================================================ */

#define TENZZA_RG_INGEST_FLAG_NONE        0u
#define TENZZA_RG_INGEST_FLAG_PIN_STORE   (1u << 0)
#define TENZZA_RG_INGEST_FLAG_ALLOW_EVICT (1u << 1)

typedef struct TenzzaStorageRgIngestBeginDesc {
    uint32_t struct_size;             /* sizeof(TenzzaStorageRgIngestBeginDesc) */
    uint32_t flags;                   /* TENZZA_RG_INGEST_FLAG_* bitmask */
    uint64_t table_id;                /* Stable table/snapshot identity hash */
    uint32_t num_columns;             /* Number of columns participating in ingest */
    uint32_t num_row_groups;          /* Total row groups in table snapshot */
    const uint32_t *column_ids;       /* [num_columns] physical column indices */
    const uint32_t *column_dtypes;    /* [num_columns] TenzzaDType values */
    uint64_t total_rows;              /* Total logical row count across row groups */
    int32_t device_id;                /* Target GPU device ordinal */
    uint32_t _pad0;
    uint64_t reserved[4];             /* Reserved for future additive fields (0) */
} TenzzaStorageRgIngestBeginDesc;     /* 88 bytes */

typedef struct TenzzaStorageRgChunkPublishDesc {
    uint32_t struct_size;             /* sizeof(TenzzaStorageRgChunkPublishDesc) */
    uint32_t flags;                   /* Reserved chunk flags (0) */
    uint32_t rg_index;                /* 0-based row-group index */
    uint32_t col_index;               /* Physical column index within table */
    uint32_t storage_kind;            /* TenzzaColumnStorageKind */
    uint32_t dtype;                   /* TenzzaDType */
    uint64_t row_offset;              /* Starting logical row offset */
    uint64_t row_count;               /* Row count covered by this RG chunk */
    const TenzzaColumnView *chunk_view; /* Decoded or transient GPU chunk descriptor */
    const void *comp_meta_ptr;        /* Optional compressed-segment metadata pointer */
    uint64_t comp_meta_bytes;         /* Byte size of *comp_meta_ptr */
    uint64_t store_bytes;             /* VRAM bytes attributed to TENZZA_MEM_POOL_STORE */
    TenzzaStream stream;              /* Compute/transfer stream (NULL = default/pool) */
    uint64_t reserved[4];             /* Reserved for future additive fields (0) */
} TenzzaStorageRgChunkPublishDesc;    /* 112 bytes */

typedef struct TenzzaStorageRgIngestCommitResult {
    uint32_t struct_size;             /* sizeof(TenzzaStorageRgIngestCommitResult) */
    int32_t status;                   /* TenzzaStatus */
    uint64_t committed_rgs;           /* Number of row groups committed to store */
    uint64_t committed_bytes;         /* Total bytes committed to TENZZA_MEM_POOL_STORE */
    uint64_t resident_bytes_after;    /* Store resident bytes following commit/abort */
    uint64_t reserved[2];             /* Reserved for future additive fields (0) */
} TenzzaStorageRgIngestCommitResult;  /* 48 bytes */

#if defined(__cplusplus) && (__cplusplus >= 201103L)
static_assert(sizeof(TenzzaStorageRgIngestBeginDesc) == 88u,
              "TenzzaStorageRgIngestBeginDesc must be 88 bytes");
static_assert(sizeof(TenzzaStorageRgChunkPublishDesc) == 112u,
              "TenzzaStorageRgChunkPublishDesc must be 112 bytes");
static_assert(sizeof(TenzzaStorageRgIngestCommitResult) == 48u,
              "TenzzaStorageRgIngestCommitResult must be 48 bytes");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(TenzzaStorageRgIngestBeginDesc) == 88u,
               "TenzzaStorageRgIngestBeginDesc must be 88 bytes");
_Static_assert(sizeof(TenzzaStorageRgChunkPublishDesc) == 112u,
               "TenzzaStorageRgChunkPublishDesc must be 112 bytes");
_Static_assert(sizeof(TenzzaStorageRgIngestCommitResult) == 48u,
               "TenzzaStorageRgIngestCommitResult must be 48 bytes");
#endif

/* Begins a Stream-While-Populate RG ingestion session into TENZZA_MEM_POOL_STORE. */
int32_t tenzza_storage_begin_rg_ingest(const TenzzaStorageRgIngestBeginDesc *desc,
                                       uint64_t *ingest_handle_out);

/* Publishes a single decoded or compressed RG column chunk into an active ingest session. */
int32_t tenzza_storage_publish_rg_chunk(uint64_t ingest_handle,
                                        const TenzzaStorageRgChunkPublishDesc *chunk);

/* Commits (commit_flag != 0) or aborts (commit_flag == 0) an active RG ingest session. */
int32_t tenzza_storage_commit_rg_ingest(uint64_t ingest_handle,
                                        uint8_t commit_flag,
                                        TenzzaStorageRgIngestCommitResult *result_out);

#ifdef __cplusplus
}
#endif

#endif /* TENZZA_STORAGE_API_H */
