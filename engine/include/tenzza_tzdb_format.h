// SPDX-License-Identifier: Apache-2.0
// Pure-C / strict C++11 binary wire format specification for `.tzdb` v1 columnar storage.
// Shared between `engine/` GPU kernels and `extension/` reader/writer.
// Zero external dependencies; little-endian wire layout; 4 KiB O_DIRECT alignment.
#ifndef TENZZA_TZDB_FORMAT_H
#define TENZZA_TZDB_FORMAT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * File-Level Constants & Framing Magic
 * ============================================================================ */

#define TZDB_MAGIC_STR             "TZDB0001"
#define TZDB_MAGIC_BYTES           8u
#define TZDB_FORMAT_VERSION_V1     1u
#define TZDB_FORMAT_VERSION        2u
#define TZDB_BLOCK_ALIGN           4096u   /* 4 KiB alignment for O_DIRECT */
#define TZDB_SUPERBLOCK_BYTES      4096u   /* Superblock padded to 4 KiB */
#define TZDB_MICROBLOCK_BYTES      131072u /* 128 KiB outer compression micro-block (RFC 8878 Zstd max) */
#define TZDB_FC_RESTART_INTERVAL   16u     /* 16-entry restart Front-Coding interval */
#define TZDB_COL_NAME_MAX          128u    /* Fixed NUL-terminated column name buffer */
#define TZDB_NO_EMPTY_CODE         0xFFFFFFFFu

#define TZDB_OUTER_FRAME_MAGIC     0x424D5A54u /* "TZMB" */
#define TZDB_FOOTER_MAGIC          0x54465A54u /* "TZFT" */
#define TZDB_FOOTER_FLAG_RG_AGG_STATS 1u       /* Footer includes TzdbRgAggStats per chunk */
#define TZDB_FOOTER_FLAG_COL_INDEXED  2u       /* Column-indexed lazy footer with per-column metadata blobs */

/* 32-lane interleaved order-0 rANS wire constants (M = 4096, L = 2^16) */
#define TZDB_RANS32_LOG_M          12u
#define TZDB_RANS32_M              4096u
#define TZDB_RANS32_L              65536u
#define TZDB_RANS32_LANES          32u
#define TZDB_RANS32_HEADER_BYTES   772u    /* 4B raw_size + 512B freq[256] + 128B states + 128B counts */

/* ============================================================================
 * Enumerations (Logical Types, Inner Codecs, Validity Modes)
 * ============================================================================ */

typedef enum TzdbLogicalType {
    TZDB_TYPE_BOOL = 0,
    TZDB_TYPE_INT8 = 1,
    TZDB_TYPE_INT16 = 2,
    TZDB_TYPE_INT32 = 3,
    TZDB_TYPE_INT64 = 4,
    TZDB_TYPE_UINT8 = 5,
    TZDB_TYPE_UINT16 = 6,
    TZDB_TYPE_UINT32 = 7,
    TZDB_TYPE_UINT64 = 8,
    TZDB_TYPE_FLOAT = 9,
    TZDB_TYPE_DOUBLE = 10,
    TZDB_TYPE_DATE = 11,
    TZDB_TYPE_TIMESTAMP = 12,
    TZDB_TYPE_TIMESTAMP_S = 13,
    TZDB_TYPE_TIMESTAMP_MS = 14,
    TZDB_TYPE_TIMESTAMP_NS = 15,
    TZDB_TYPE_VARCHAR = 16,
    TZDB_TYPE_HUGEINT = 17,
    TZDB_TYPE_DECIMAL_16 = 18,
    TZDB_TYPE_DECIMAL_32 = 19,
    TZDB_TYPE_DECIMAL_64 = 20
} TzdbLogicalType;

typedef enum TzdbInnerCodec {
    /* Fixed-width inner codecs */
    TZDB_INNER_CONSTANT = 0,
    TZDB_INNER_RLE = 1,
    TZDB_INNER_FOR_BP = 2,
    TZDB_INNER_DELTA_FOR_BP = 3,
    TZDB_INNER_DICT_BP = 4,
    TZDB_INNER_RAW_FIXED = 5,
    TZDB_INNER_BYTE_SPLIT = 6,
    TZDB_INNER_DICT_BYTE_SPLIT = 7,
    TZDB_INNER_FIXED_REF_DELTA = 8,
    TZDB_INNER_ALP = 9,

    /* Variable-width (VARCHAR) inner codecs */
    TZDB_INNER_VARCHAR_CONSTANT = 10,
    TZDB_INNER_VARCHAR_SORTED_FC_DICT = 11,
    TZDB_INNER_VARCHAR_RAW = 12,
    TZDB_INNER_VARCHAR_DICT_SUBSTREAM = 13,
    TZDB_INNER_VARCHAR_REF_MASK = 14,

    /* Additive vNext inner codecs (Phase 4 Slice P4-7) */
    TZDB_INNER_FIXED_128_DELTA = 15,
    TZDB_INNER_VARCHAR_FSST = 16
} TzdbInnerCodec;

#define TZDB_BS_FLAG_ZIGZAG_DELTA  1u
#define TZDB_BS_FLAG_SCALED        2u

/* TzdbRgAggStats::flags bitmask */
#define TZDB_RG_AGG_FLAG_HAS_SUM      1u /* sum_lo/sum_hi (int128/uint128) or bit-cast double valid */
#define TZDB_RG_AGG_FLAG_SUM_F64      2u /* sum_lo holds bit-cast double sum (floating column) */
#define TZDB_RG_AGG_FLAG_HAS_EXT_CNT  4u /* min_count / max_count / empty_str_count valid */
#define TZDB_RG_AGG_FLAG_HAS_REF_COL  8u /* chunk uses depth-1 cross-column ref_col_idx */

/* TzdbRgZoneMap::reserved[0] additive bitmask (0 in legacy files -> conservative fallback) */
#define TZDB_ZM_FLAG_ALL_ASCII        1u /* all non-null VARCHAR bytes in RG are 7-bit ASCII (< 0x80) */
#define TZDB_ZM_FLAG_SORTED_ASC       2u /* non-null values in RG are monotonically non-decreasing */
#define TZDB_ZM_FLAG_SORTED_DESC      4u /* non-null values in RG are monotonically non-increasing */
#define TZDB_ZM_FLAG_UNIQUE           8u /* all non-null values in RG are distinct */

typedef enum TzdbValidityMode {
    TZDB_VAL_ALL_VALID = 0,
    TZDB_VAL_ALL_NULL = 1,
    TZDB_VAL_BITMASK = 2
} TzdbValidityMode;

/* ============================================================================
 * File Layout Structs (Natural Alignment, Zero Hidden Padding)
 * ============================================================================
 *
 * File layout:
 *   [0 .. 4095]                     TzdbSuperblock (4096 bytes)
 *   [4096 .. last_stripe_end - 1]   Stripe data regions. Within each stripe,
 *                                   column c's first RG chunk is 4096-byte
 *                                   aligned and all RGs of column c in that
 *                                   stripe are physically contiguous.
 *   [last_stripe_end .. footer_offset - 1]
 *                                   (When TZDB_FOOTER_FLAG_COL_INDEXED is set)
 *                                   Independent per-column compressed blobs for
 *                                   TzdbChunkDesc[total_rgs] (and optional
 *                                   TzdbRgAggStats[total_rgs]), zero-padded to
 *                                   4096-byte aligned footer_offset.
 *   [footer_offset .. EOF]          Footer payload (raw if footer_outer_codec == NONE,
 *                                   else wrapped in TzdbOuterFrameHeader).
 *
 * Uncompressed legacy footer layout (TZDB_FOOTER_FLAG_COL_INDEXED == 0):
 *   TzdbFooterHeader                (32 bytes)
 *   TzdbColSchema[num_cols]         (num_cols * 136 bytes)
 *   TzdbStripeDesc[num_stripes]     (num_stripes * 40 bytes)
 *   TzdbChunkDesc[num_chunks]       (num_chunks * 136 bytes, ordered by stripe, col, rg)
 *   [TzdbRgAggStats[num_chunks]]    (optional, when TZDB_FOOTER_FLAG_RG_AGG_STATS is set)
 *
 * Uncompressed column-indexed base footer layout (TZDB_FOOTER_FLAG_COL_INDEXED != 0):
 *   TzdbFooterHeader                (32 bytes)
 *   TzdbColSchema[num_cols]         (num_cols * 136 bytes)
 *   TzdbStripeDesc[num_stripes]     (num_stripes * 40 bytes)
 *   TzdbColFooterEntry[num_cols]    (num_cols * 48 bytes)
 *   uint32_t rg_row_counts[total_rgs] (total_rgs * 4 bytes)
 */

typedef struct TzdbSuperblock {
    uint8_t magic[TZDB_MAGIC_BYTES];      /* "TZDB0001" */
    uint32_t version;                     /* TZDB_FORMAT_VERSION (1) */
    uint32_t flags;                       /* Reserved; must be 0 */
    uint32_t num_cols;                    /* Number of table columns */
    uint32_t num_stripes;                 /* Number of horizontal stripes */
    uint64_t total_rows;                  /* Total rows across all stripes */
    uint64_t footer_offset;               /* 4096-byte aligned byte offset of footer */
    uint64_t footer_compressed_bytes;     /* On-disk byte size of footer */
    uint64_t footer_uncompressed_bytes;   /* Uncompressed byte size of footer */
    uint32_t footer_outer_codec;          /* TenzzaBlockCodecKind */
    uint32_t num_chunks;                  /* Total TzdbChunkDesc entries in footer */
    uint64_t superblock_crc64;            /* CRC64-ECMA over bytes [0..64) */
    uint8_t reserved[TZDB_SUPERBLOCK_BYTES - 72u]; /* Zero-padded to exact 4096 bytes */
} TzdbSuperblock;

typedef struct TzdbColSchema {
    char name[TZDB_COL_NAME_MAX];         /* NUL-terminated UTF-8 column name */
    uint8_t logical_type;                 /* TzdbLogicalType */
    uint8_t type_width;                   /* Physical byte width (1,2,4,8,16; 0 for VARCHAR) */
    uint8_t type_scale;                   /* Decimal scale (0 for non-decimal) */
    uint8_t nullable;                     /* 1 if nullable, 0 if guaranteed NOT NULL */
    uint8_t type_precision;               /* Decimal precision (0 for non-decimal) */
    uint8_t reserved[3];                  /* Must be 0 */
} TzdbColSchema;

typedef struct TzdbStripeDesc {
    uint64_t row_start;                   /* First global row in stripe */
    uint64_t stripe_file_offset;          /* 4096-byte aligned file offset of stripe */
    uint64_t stripe_bytes;                /* Total byte span of stripe in file */
    uint32_t row_count;                   /* Total rows in stripe */
    uint32_t first_chunk_idx;             /* First TzdbChunkDesc index in stripe */
    uint32_t num_rgs_in_stripe;           /* Number of row groups per column in stripe */
    uint32_t reserved;                    /* Must be 0 */
} TzdbStripeDesc;

typedef struct TzdbRgZoneMap {
    int64_t min_i64;                      /* Min signed int64 (or bit-cast uint64 if is_unsigned) */
    int64_t max_i64;                      /* Max signed int64 (or bit-cast uint64 if is_unsigned) */
    double min_f64;                       /* Min double (when is_floating != 0) */
    double max_f64;                       /* Max double (when is_floating != 0) */
    uint64_t null_count;                  /* Exact number of NULL rows in RG */
    uint64_t distinct_count;              /* Exact or upper-bound distinct non-null count (0 if unknown) */
    uint64_t min_str8;                    /* Big-endian first 8 bytes of min string (zero-padded) */
    uint64_t max_str8;                    /* Big-endian first 8 bytes of max string (zero-padded) */
    uint64_t bloom64;                     /* 64-bit bloom signature of non-null values in RG */
    uint8_t has_min_max;                  /* 1 if min/max bounds are valid */
    uint8_t is_floating;                  /* 1 if min_f64/max_f64 are authoritative */
    uint8_t is_unsigned;                  /* 1 if min_i64/max_i64 hold bit-cast uint64 bounds */
    uint8_t reserved[5];                  /* Must be 0 */
} TzdbRgZoneMap;

typedef struct TzdbChunkDesc {
    uint64_t row_start;                   /* Global starting row of this RG chunk */
    uint64_t file_offset;                 /* Exact byte offset in .tzdb (first RG of col in stripe is 4 KiB aligned) */
    uint32_t row_count;                   /* Number of rows in this RG chunk */
    uint32_t compressed_bytes;            /* Byte size on disk at file_offset */
    uint32_t uncompressed_bytes;          /* Inner payload byte size after outer decode */
    uint32_t stripe_idx;                  /* Stripe index [0..num_stripes) */
    uint32_t col_idx;                     /* Column index [0..num_cols) */
    uint32_t rg_idx;                      /* Global row-group index */
    uint32_t extra_u32_0;                 /* Codec-specific (dict_entries / num_runs / bit_width) */
    uint32_t extra_u32_1;                 /* Codec-specific (total_dict_bytes / codes_bytes / elem_bytes) */
    uint8_t inner_codec;                  /* TzdbInnerCodec */
    uint8_t outer_codec;                  /* TenzzaBlockCodecKind */
    uint8_t validity_mode;                /* TzdbValidityMode */
    uint8_t reserved[5];                  /* Must be 0 */
    TzdbRgZoneMap zone_map;               /* Per-RG zone map & 64-bit bloom signature */
} TzdbChunkDesc;

typedef struct TzdbFooterHeader {
    uint32_t magic;                       /* TZDB_FOOTER_MAGIC ("TZFT") */
    uint32_t version;                     /* TZDB_FORMAT_VERSION (1 or 2) */
    uint32_t num_cols;                    /* Must match superblock.num_cols */
    uint32_t num_stripes;                 /* Must match superblock.num_stripes */
    uint32_t num_chunks;                  /* Must match superblock.num_chunks */
    uint32_t flags;                       /* TZDB_FOOTER_FLAG_* bitmask */
    uint64_t total_rows;                  /* Must match superblock.total_rows */
} TzdbFooterHeader;

/* Per-column metadata directory entry in column-indexed base footers
 * (TZDB_FOOTER_FLAG_COL_INDEXED). Enables O(touched_cols) lazy metadata loading on cold open
 * while keeping column byte totals and ref-codec flags available in O(1) without I/O. */
typedef struct TzdbColFooterEntry {
    uint64_t chunks_file_offset;          /* File offset of column's TzdbChunkDesc[num_rgs] blob */
    uint32_t chunks_compressed_bytes;     /* On-disk byte length of chunks blob */
    uint32_t chunks_uncompressed_bytes;   /* Uncompressed bytes (num_rgs * sizeof(TzdbChunkDesc)) */
    uint64_t col_compressed_bytes;        /* Total on-disk data bytes of this column across all RGs */
    uint64_t agg_file_offset;             /* File offset of TzdbRgAggStats[num_rgs] blob (0 if absent) */
    uint32_t agg_compressed_bytes;        /* On-disk byte length of agg stats blob (0 if absent) */
    uint32_t agg_uncompressed_bytes;      /* Uncompressed bytes (num_rgs * sizeof(TzdbRgAggStats) or 0) */
    uint32_t num_rgs;                     /* Exact row-group count for this column */
    uint8_t chunks_outer_codec;           /* TenzzaBlockCodecKind for chunks blob */
    uint8_t agg_outer_codec;              /* TenzzaBlockCodecKind for agg stats blob (NONE if absent) */
    uint8_t col_has_ref_chunks;           /* 1 if any RG uses a cross-column ref codec, 0 otherwise */
    uint8_t reserved;                     /* Must be 0 */
} TzdbColFooterEntry;

/* General per-RG aggregate summary appended in v2 footers when TZDB_FOOTER_FLAG_RG_AGG_STATS
 * is set (ordered identically to TzdbChunkDesc[num_chunks]). Enables O(num_rgs) metadata
 * execution of SUM/AVG/COUNT and boundary-value COUNT filters without loading column data. */
typedef struct TzdbRgAggStats {
    uint64_t sum_lo;                      /* Low 64 bits of exact 128-bit sum, or bit-cast double */
    int64_t  sum_hi;                      /* High 64 bits of exact 128-bit sum (0 for float) */
    uint32_t min_count;                   /* Exact non-null row count == RG min */
    uint32_t max_count;                   /* Exact non-null row count == RG max */
    uint32_t empty_str_count;             /* Exact non-null row count == "" (VARCHAR) */
    uint32_t ref_col_idx;                 /* Base column index when TZDB_RG_AGG_FLAG_HAS_REF_COL */
    uint32_t flags;                       /* TZDB_RG_AGG_FLAG_* bitmask */
    uint32_t reserved;                    /* Must be 0 */
} TzdbRgAggStats;

/* ============================================================================
 * Outer Micro-Block Frame Format (64 KiB Parallel GPU Compression Units)
 * ============================================================================
 *
 * When outer_codec == TENZZA_CODEC_NONE (0):
 *   On-disk chunk payload is the raw inner payload directly (zero framing overhead).
 *
 * When outer_codec != TENZZA_CODEC_NONE:
 *   [TzdbOuterFrameHeader (16B)]
 *   [TzdbOuterBlockDesc[num_blocks] (num_blocks * 16B)]
 *   [Compressed micro-block payloads packed contiguously starting immediately after blocks[]]
 *
 * Each micro-block carries its own `codec` (NONE, LZ4_RAW, RANS_32, or LZ4_RANS) so
 * incompressible micro-blocks can fall back to NONE independently while all micro-blocks
 * across a column batch decompress in parallel in a single GPU batch call.
 */

typedef struct TzdbOuterFrameHeader {
    uint32_t magic;                       /* TZDB_OUTER_FRAME_MAGIC ("TZMB") */
    uint32_t num_blocks;                  /* Number of micro-blocks */
    uint32_t block_size;                  /* Nominal micro-block size (65536) */
    uint32_t uncompressed_bytes;          /* Exact total uncompressed inner payload bytes */
} TzdbOuterFrameHeader;

typedef struct TzdbOuterBlockDesc {
    uint32_t payload_offset;              /* Byte offset from end of TzdbOuterBlockDesc[] */
    uint32_t compressed_bytes;            /* Compressed bytes of this micro-block */
    uint32_t uncompressed_bytes;          /* Uncompressed bytes of this micro-block */
    uint8_t codec;                        /* TenzzaBlockCodecKind (NONE, LZ4_RAW, RANS_32, LZ4_RANS) */
    uint8_t reserved[3];                  /* Must be 0 */
} TzdbOuterBlockDesc;

/* ============================================================================
 * Inner Codec Payload Wire Layouts
 * ============================================================================
 *
 * Validity bitmask rule (for all fixed inner codecs, VARCHAR_CONSTANT, and VARCHAR_RAW):
 *   - TZDB_VAL_ALL_VALID: 0 validity bytes.
 *   - TZDB_VAL_ALL_NULL:  entire inner payload is 0 bytes (chunk uncompressed_bytes == 0).
 *   - TZDB_VAL_BITMASK:   `valid_bytes = ((row_count + 63u) / 64u) * 8u` bytes of LSB-first
 *                         uint64_t words (bit r == 1 => valid, 0 => NULL) are appended at
 *                         `AlignUp8(inner_data_bytes)` (exact tail of inner payload).
 *
 * Validity rule for TZDB_INNER_VARCHAR_SORTED_FC_DICT:
 *   - Dictionary entry code 0 is ALWAYS reserved as the NULL sentinel (`idx_buf[0] == 0`).
 *   - No trailing validity bitmask is stored; `has_null` in the header and `validity_mode`
 *     indicate whether code 0 is referenced by any row.
 *
 * Bit-packing rule (FOR_BP, DELTA_FOR_BP, DICT_BP, VARCHAR_SORTED_FC_DICT):
 *   - For bit_width == 0: 0 bytes stored; every element unpacks to 0.
 *   - For 1 <= bit_width <= 32: LSB-first stream of little-endian uint32_t words
 *     (`((count * bit_width + 31) / 32) * 4` bytes), bit-exact with `UnpackBitpackedU32`.
 *   - For 33 <= bit_width <= 64: LSB-first stream of little-endian uint64_t words
 *     (`((count * bit_width + 63) / 64) * 8` bytes).
 *
 * 1) TZDB_INNER_CONSTANT (0):
 *    - elem_bytes <= 8: [int64_t value (8B)] [+ optional aligned validity bitmask]
 *    - elem_bytes == 16: [uint64_t lo (8B)][int64_t hi (8B)] [+ optional aligned validity bitmask]
 *
 * 2) TZDB_INNER_RLE (1):
 *    - [TzdbInnerRleHeader (16B)]
 *    - [uint8_t run_vals[AlignUp4(num_runs * elem_bytes)]]
 *    - [uint32_t run_lens[num_runs]]
 *    - [+ optional 8B-aligned validity bitmask]
 *
 * 3) TZDB_INNER_FOR_BP (2):
 *    - [TzdbInnerForBpHeader (24B)]
 *    - [packed offsets (val[i] - base_val) for num_rows rows]
 *    - [+ optional 8B-aligned validity bitmask]
 *
 * 4) TZDB_INNER_DELTA_FOR_BP (3):
 *    - [TzdbInnerDeltaForBpHeader (32B)]
 *    - [packed delta diffs ((val[i] - val[i-1]) - min_delta) for (num_rows > 1 ? num_rows - 1 : 0) deltas]
 *    - Reconstruction (modular uint64):
 *        val[0] = first_val
 *        val[i] = first_val + i * min_delta + sum_{k=0..i-1} packed_diff[k]
 *    - [+ optional 8B-aligned validity bitmask]
 *
 * 5) TZDB_INNER_DICT_BP (4):
 *    - [TzdbInnerDictBpHeader (24B)]
 *    - [uint8_t dict_vals[AlignUp4(num_dict * elem_bytes)]]
 *    - [packed u32 codes for num_rows rows]
 *    - [+ optional 8B-aligned validity bitmask]
 *
 * 6) TZDB_INNER_RAW_FIXED (5):
 *    - [TzdbInnerRawFixedHeader (16B)]
 *    - [uint8_t raw_vals[num_rows * elem_bytes]]
 *    - [+ optional 8B-aligned validity bitmask]
 *
 * 7) TZDB_INNER_VARCHAR_CONSTANT (10):
 *    - [TzdbInnerVarcharConstHeader (16B)]
 *    - [uint8_t str_bytes[str_len]]
 *    - [+ optional 8B-aligned validity bitmask]
 *
 * 8) TZDB_INNER_VARCHAR_SORTED_FC_DICT (11):
 *    - [TzdbInnerVarcharFcDictHeader (32B)]
 *    - [uint32_t restart_offsets[num_groups]]      (byte offset in fc_stream per 16-entry group)
 *    - [uint32_t restart_out_offsets[num_groups]]  (byte offset in flat dict_bytes per 16-entry group)
 *    - [uint8_t fc_stream[AlignUp4(fc_stream_bytes)]]
 *        Per entry e in restart group g = e / 16:
 *          - uint8_t lcp (0 when e % 16 == 0; else min(255, LCP(str[e-1], str[e])))
 *          - suffix_len: uint8_t(len) if len < 255, else [0xFFu][uint32_t LE len]
 *          - uint8_t suffix[suffix_len]
 *        Entry 0 is always the 0-byte NULL sentinel (lcp=0, suffix_len=0).
 *        Entries 1..dict_entries-1 are strictly sorted in ascending lexicographical byte order.
 *    - [uint8_t packed_codes[codes_bytes]] (LSB-first uint32 packed codes; code 0 == NULL)
 *
 * 9) TZDB_INNER_VARCHAR_RAW (12):
 *    - [TzdbInnerVarcharRawHeader (16B)]
 *    - [uint32_t offsets[num_rows + 1]] (cumulative forward byte offsets; offsets[0] == 0)
 *    - [uint8_t bytes[total_bytes]]
 *    - [+ optional 8B-aligned validity bitmask]
 */

typedef struct TzdbInnerRleHeader {
    uint32_t num_runs;
    uint32_t elem_bytes;
    uint32_t num_rows;
    uint32_t reserved;
} TzdbInnerRleHeader;

typedef struct TzdbInnerForBpHeader {
    int64_t base_val;
    uint32_t bit_width;
    uint32_t num_rows;
    uint32_t elem_bytes;
    uint32_t flags;       /* bit 0 = is_unsigned */
} TzdbInnerForBpHeader;

typedef struct TzdbInnerDeltaForBpHeader {
    int64_t first_val;
    int64_t min_delta;
    uint32_t bit_width;
    uint32_t num_rows;
    uint32_t elem_bytes;
    uint32_t flags;       /* bit 0 = is_unsigned */
} TzdbInnerDeltaForBpHeader;

typedef struct TzdbInnerDictBpHeader {
    uint32_t num_dict;
    uint32_t elem_bytes;
    uint32_t bit_width;
    uint32_t num_rows;
    uint32_t flags;
    uint32_t reserved;
} TzdbInnerDictBpHeader;

typedef struct TzdbInnerRawFixedHeader {
    uint32_t num_rows;
    uint32_t elem_bytes;
    uint32_t flags;
    uint32_t reserved;
} TzdbInnerRawFixedHeader;

typedef struct TzdbInnerVarcharConstHeader {
    uint32_t num_rows;
    uint32_t str_len;
    uint32_t flags;
    uint32_t reserved;
} TzdbInnerVarcharConstHeader;

typedef struct TzdbInnerVarcharFcDictHeader {
    uint32_t dict_entries;     /* Total entries including entry 0 (NULL sentinel) */
    uint32_t has_null;         /* 1 if any row references code 0 (NULL), 0 otherwise */
    uint32_t empty_code;       /* Dictionary code of "" (typically 1) or TZDB_NO_EMPTY_CODE */
    uint32_t total_dict_bytes; /* Exact sum of uncompressed lengths of all dict entries */
    uint32_t fc_stream_bytes;  /* Unpadded byte length of front-coded stream */
    uint32_t bit_width;        /* Bit-packing width of row codes (0..32) */
    uint32_t codes_bytes;      /* Byte length of LSB-first packed uint32 codes */
    uint32_t restart_interval; /* Must be TZDB_FC_RESTART_INTERVAL (16) */
} TzdbInnerVarcharFcDictHeader;

typedef struct TzdbInnerVarcharRawHeader {
    uint32_t num_rows;
    uint32_t total_bytes;
    uint32_t flags;
    uint32_t reserved;
} TzdbInnerVarcharRawHeader;

/* 10) TZDB_INNER_BYTE_SPLIT (6): 32B header + active_bytes planes of num_rows bytes
 *     (+ optional 8B-aligned validity bitmask).
 *     When TZDB_BS_FLAG_SCALED is set and scale_factor > 1, stored deltas are divided by
 *     scale_factor and reconstructed via `base_val + delta * scale_factor`. */
typedef struct TzdbInnerByteSplitHeader {
    uint64_t base_val;      /* FOR base (or first_val when TZDB_BS_FLAG_ZIGZAG_DELTA set) */
    uint32_t num_rows;
    uint32_t elem_bytes;    /* Physical width: 2, 4, 8, or 16 */
    uint32_t active_bytes;  /* Number of transposed byte planes stored (1..elem_bytes) */
    uint32_t flags;         /* bit 0 = TZDB_BS_FLAG_ZIGZAG_DELTA, bit 1 = TZDB_BS_FLAG_SCALED */
    uint64_t scale_factor;  /* Exact divisor (>1) when TZDB_BS_FLAG_SCALED set; 0 otherwise */
} TzdbInnerByteSplitHeader;

/* 11) TZDB_INNER_DICT_BYTE_SPLIT (7): 32B header + AlignUp8(num_dict * elem_bytes) dict_vals
 *     + code_bytes planes of num_rows bytes (+ optional 8B-aligned validity bitmask). */
typedef struct TzdbInnerDictBsHeader {
    uint32_t num_dict;      /* 1..65536 */
    uint32_t elem_bytes;    /* 1, 2, 4, 8, or 16 */
    uint32_t code_bytes;    /* 1 (num_dict <= 256) or 2 (num_dict <= 65536) */
    uint32_t num_rows;
    uint32_t flags;
    uint32_t reserved[3];
} TzdbInnerDictBsHeader;

/* 12) TZDB_INNER_VARCHAR_DICT_SUBSTREAM (13):
 *     - ends_mode == 0 or 1 (raw dict bytes):
 *         32B header + AlignUp8(ends_bytes) + AlignUp8(total_dict_bytes) + code_bytes planes.
 *     - ends_mode == 2 && bytes_backwards == 2 (16-entry Front-Coded sorted dict):
 *         32B header + AlignUp8(num_groups * 8) [restart_offsets, restart_out_offsets]
 *         + AlignUp8(fc_stream_bytes) [fc_stream] + code_bytes planes.
 *     Code 0 is ALWAYS reserved as the NULL sentinel (no trailing validity bitmask). */
typedef struct TzdbInnerVarcharDictSubstreamHeader {
    uint32_t num_rows;
    uint32_t dict_entries;      /* Includes entry 0 (NULL sentinel) */
    uint32_t total_dict_bytes;  /* Exact sum of uncompressed string lengths */
    uint32_t empty_code;        /* Code of "" or TZDB_NO_EMPTY_CODE */
    uint32_t code_bytes;        /* 1, 2, or 3 byte-split code planes */
    uint32_t ends_bytes;        /* ends/lens byte length (or num_groups * 8 for ends_mode == 2) */
    uint8_t  has_null;          /* 1 if any row references code 0 (NULL) */
    uint8_t  bytes_backwards;   /* 0=fwd, 1=backwards LOCAL_DICT, 2=16-entry Front-Coded stream */
    uint8_t  ends_mode;         /* 0=uint32 ends[], 1=uint16 lens[], 2=FC restart offset tables */
    uint8_t  reserved0;
    uint32_t fc_stream_bytes;   /* Unpadded FC stream bytes when ends_mode == 2; 0 otherwise */
} TzdbInnerVarcharDictSubstreamHeader;

/* 13) TZDB_INNER_FIXED_REF_DELTA (8): Depth-1 same-width cross-column residual coding.
 *     Reconstructed per valid row r as: val[r] = ref_col[r] + residual[r] (mod 2^(8*elem_bytes)),
 *     where residual[] is encoded as any standard fixed inner payload (without trailing validity;
 *     this chunk's own validity bitmask is appended at the tail when TZDB_VAL_BITMASK). */
typedef struct TzdbInnerFixedRefDeltaHeader {
    uint32_t num_rows;
    uint32_t elem_bytes;
    uint32_t ref_col_idx;       /* Depth-1 DAG base column (!= col_idx; never itself a ref) */
    uint32_t residual_bytes;    /* Unpadded byte size of nested fixed inner residual payload */
    uint8_t  residual_codec;    /* Standard TzdbInnerCodec (CONSTANT / RLE / FOR_BP / BYTE_SPLIT / DICT_BS) */
    uint8_t  residual_val_mode; /* Always TZDB_VAL_ALL_VALID */
    uint16_t flags;             /* Must be 0 */
    uint32_t reserved;          /* Must be 0 */
} TzdbInnerFixedRefDeltaHeader;

/* 14) TZDB_INNER_VARCHAR_REF_MASK (14): Depth-1 cross-column VARCHAR equality/empty mask + exceptions.
 *     2-bit selector per row (packed LSB-first, 4 rows/byte, ceil(num_rows/4) bytes, 8B-aligned):
 *       0 = NULL
 *       1 = equal to ref_col[r] (including validity)
 *       2 = valid empty string ""
 *       3 = next entry from nested exception VARCHAR inner payload (length == num_exceptions) */
typedef struct TzdbInnerVarcharRefMaskHeader {
    uint32_t num_rows;
    uint32_t ref_col_idx;       /* Depth-1 DAG base column (!= col_idx; never itself a ref) */
    uint32_t num_exceptions;    /* Row count of nested exception VARCHAR inner payload */
    uint32_t exc_inner_bytes;   /* Byte length of nested exception VARCHAR inner payload */
    uint32_t total_raw_bytes;   /* Exact total uncompressed UTF-8 bytes of this RG */
    uint8_t  exc_inner_codec;   /* Standard VARCHAR TzdbInnerCodec for exceptions */
    uint8_t  exc_val_mode;      /* Validity mode of nested exception payload */
    uint16_t flags;             /* Must be 0 */
} TzdbInnerVarcharRefMaskHeader;

/* 15) TZDB_INNER_ALP (9): Adaptive Lossless Floating-Point (FLOAT / DOUBLE).
 *     Wire layout:
 *       [TzdbInnerAlpHeader (48B)]
 *       [packed integer stream: AlignUp8(packed_bytes) bytes]
 *         (count == num_rows for sub_mode == 0 [FOR_BP],
 *          count == (num_rows > 1 ? num_rows - 1 : 0) for sub_mode == 1 [DELTA_FOR_BP])
 *       [uint32_t exc_pos[num_exceptions], AlignUp8(num_exceptions * 4) bytes]
 *       [uint8_t  exc_vals[num_exceptions * elem_bytes], 8B-aligned if trailing valid]
 *       [+ optional 8B-aligned validity bitmask when TZDB_VAL_BITMASK]
 *     Decoded floating value per row r before exception patches:
 *       double d = ((double)enc * 10^fac_f) / 10^exp_e; (cast to float when elem_bytes == 4). */
#define TZDB_ALP_SUBMODE_FOR_BP       0u
#define TZDB_ALP_SUBMODE_DELTA_FOR_BP 1u
#define TZDB_ALP_MAX_EXP              18u

typedef struct TzdbInnerAlpHeader {
    int64_t  base_val;       /* FOR_BP base_val OR DELTA_FOR_BP first_val */
    int64_t  min_delta;      /* DELTA_FOR_BP min_delta (0 for FOR_BP) */
    uint32_t num_rows;
    uint32_t elem_bytes;     /* 4 (FLOAT) or 8 (DOUBLE) */
    uint32_t bit_width;      /* 0..64 */
    uint32_t num_exceptions; /* Exception patch count (0..num_rows) */
    uint32_t packed_bytes;   /* Exact tzdb_bitpack_bytes_u64(count, bit_width) */
    uint8_t  exp_e;          /* 0..18 (10^exp_e divisor on decode) */
    uint8_t  fac_f;          /* 0..18 (10^fac_f multiplier on decode) */
    uint8_t  sub_mode;       /* TZDB_ALP_SUBMODE_* */
    uint8_t  flags;          /* Reserved (0) */
    uint32_t reserved0;      /* Must be 0 */
    uint32_t reserved1;      /* Must be 0 */
} TzdbInnerAlpHeader;        /* 48 bytes exact */

/* 16) TZDB_INNER_FIXED_128_DELTA (15): 128-bit anchored delta compression for elem_bytes == 16
 *     (DECIMAL128 / HUGEINT / UUID) when max_128 - min_128 < 2^64.
 *     Wire layout:
 *       [TzdbInnerFixed128DeltaHeader (48B)]
 *       - sub_mode == 0 (FOR_BP):
 *           bitpack_bytes_u64(num_rows, param0) bytes
 *       - sub_mode == 1 (DELTA_FOR_BP):
 *           uint64_t first_delta (8B) + uint64_t min_step (8B) +
 *           bitpack_bytes_u64(num_rows > 1 ? num_rows - 1 : 0, param0) bytes
 *       - sub_mode == 2 (BYTE_SPLIT):
 *           param0 (= active_bytes 1..8) planes of num_rows bytes
 *       - sub_mode == 3 (DICT_BS):
 *           AlignUp8(param0 * 8) uint64_t dict_deltas +
 *           param1 (= code_bytes 1..2) planes of num_rows bytes
 *       [+ optional 8B-aligned validity bitmask when TZDB_VAL_BITMASK]
 *     Reconstruction:
 *       uint64_t ds = (scale_factor > 1) ? (delta * scale_factor) : delta;
 *       uint64_t lo = base_lo + ds;
 *       uint64_t hi = base_hi + (lo < base_lo ? 1ULL : 0ULL); */
#define TZDB_F128_SUBMODE_FOR_BP       0u
#define TZDB_F128_SUBMODE_DELTA_FOR_BP 1u
#define TZDB_F128_SUBMODE_BYTE_SPLIT   2u
#define TZDB_F128_SUBMODE_DICT_BS      3u

typedef struct TzdbInnerFixed128DeltaHeader {
    uint64_t base_lo;       /* Low 64 bits of 128-bit anchor base */
    uint64_t base_hi;       /* High 64 bits of 128-bit anchor base (two's complement) */
    uint64_t scale_factor;  /* Exact divisor (>1) applied to deltas; 0 or 1 = unscaled */
    uint32_t num_rows;
    uint32_t payload_bytes; /* Unpadded byte size of sub_mode payload following header */
    uint32_t param0;        /* FOR/DELTA: bit_width; BS: active_bytes (1..8); DICT_BS: num_dict */
    uint32_t param1;        /* DICT_BS: code_bytes (1..2); others: 0 */
    uint8_t  sub_mode;      /* TZDB_F128_SUBMODE_* (0..3) */
    uint8_t  flags;         /* Reserved (0) */
    uint16_t reserved0;     /* Must be 0 */
    uint32_t reserved1;     /* Must be 0 */
} TzdbInnerFixed128DeltaHeader; /* 48 bytes exact */

/* 17) TZDB_INNER_VARCHAR_FSST (16): Common-prefix stripping + 256-entry GPU-friendly FSST
 *     + compact per-row lengths (1B / 2B / 4B) for high-cardinality VARCHAR.
 *     Wire layout:
 *       [TzdbInnerVarcharFsstHeader (48B)]
 *       [prefix_bytes: AlignUp8(prefix_len) bytes]
 *       [optional FSST table if num_symbols > 0:
 *          uint8_t sym_lens[256] + uint8_t sym_bytes[2048] (exact 2304B, 8B-aligned)]
 *       [raw_lens: AlignUp8(num_rows * raw_len_bytes) bytes]
 *       [optional comp_lens if num_symbols > 0: AlignUp8(num_rows * comp_len_bytes) bytes]
 *       [fsst_payload: total_comp_bytes bytes]
 *       [+ optional 8B-aligned validity bitmask when TZDB_VAL_BITMASK]
 *     FSST escape rule: byte 255 (0xFF) followed by 1 literal byte; byte c < num_symbols
 *     expands to sym_bytes[c*8 .. c*8 + sym_lens[c] - 1]. */
#define TZDB_FSST_ESCAPE_CODE 255u
#define TZDB_FSST_TABLE_BYTES 2304u

typedef struct TzdbInnerVarcharFsstHeader {
    uint32_t num_rows;
    uint32_t total_raw_bytes;  /* Exact total uncompressed UTF-8 bytes (sum of raw_lens) */
    uint32_t total_comp_bytes; /* Exact byte length of fsst_payload (sum of comp_lens) */
    uint32_t prefix_len;       /* Common prefix length stripped from every valid row */
    uint16_t num_symbols;      /* 0 (prefix-only) or 1..255 (FSST symbols; 255 == escape) */
    uint8_t  raw_len_bytes;    /* 1, 2, or 4 bytes per entry in raw_lens[] */
    uint8_t  comp_len_bytes;   /* 0 (if num_symbols == 0), or 1, 2, or 4 */
    uint32_t flags;            /* Reserved (0) */
    uint32_t reserved[6];      /* Must be 0 */
} TzdbInnerVarcharFsstHeader;  /* 48 bytes exact */

/* ============================================================================
 * Compile-Time Layout Verification (Strict C++11 / C11 Compatible)
 * ============================================================================ */

#if defined(__cplusplus) && (__cplusplus >= 201103L)
static_assert(sizeof(TzdbSuperblock) == TZDB_SUPERBLOCK_BYTES, "TzdbSuperblock must be 4096 bytes");
static_assert(sizeof(TzdbColSchema) == 136u, "TzdbColSchema must be 136 bytes");
static_assert(sizeof(TzdbStripeDesc) == 40u, "TzdbStripeDesc must be 40 bytes");
static_assert(sizeof(TzdbRgZoneMap) == 80u, "TzdbRgZoneMap must be 80 bytes");
static_assert(sizeof(TzdbChunkDesc) == 136u, "TzdbChunkDesc must be 136 bytes");
static_assert(sizeof(TzdbFooterHeader) == 32u, "TzdbFooterHeader must be 32 bytes");
static_assert(sizeof(TzdbColFooterEntry) == 48u, "TzdbColFooterEntry must be 48 bytes");
static_assert(sizeof(TzdbRgAggStats) == 40u, "TzdbRgAggStats must be 40 bytes");
static_assert(sizeof(TzdbOuterFrameHeader) == 16u, "TzdbOuterFrameHeader must be 16 bytes");
static_assert(sizeof(TzdbOuterBlockDesc) == 16u, "TzdbOuterBlockDesc must be 16 bytes");
static_assert(sizeof(TzdbInnerVarcharFcDictHeader) == 32u, "TzdbInnerVarcharFcDictHeader must be 32 bytes");
static_assert(sizeof(TzdbInnerByteSplitHeader) == 32u, "TzdbInnerByteSplitHeader must be 32 bytes");
static_assert(sizeof(TzdbInnerVarcharDictSubstreamHeader) == 32u, "TzdbInnerVarcharDictSubstreamHeader must be 32 bytes");
static_assert(sizeof(TzdbInnerFixedRefDeltaHeader) == 24u, "TzdbInnerFixedRefDeltaHeader must be 24 bytes");
static_assert(sizeof(TzdbInnerVarcharRefMaskHeader) == 24u, "TzdbInnerVarcharRefMaskHeader must be 24 bytes");
static_assert(sizeof(TzdbInnerAlpHeader) == 48u, "TzdbInnerAlpHeader must be 48 bytes");
static_assert(sizeof(TzdbInnerFixed128DeltaHeader) == 48u, "TzdbInnerFixed128DeltaHeader must be 48 bytes");
static_assert(sizeof(TzdbInnerVarcharFsstHeader) == 48u, "TzdbInnerVarcharFsstHeader must be 48 bytes");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(TzdbSuperblock) == TZDB_SUPERBLOCK_BYTES, "TzdbSuperblock must be 4096 bytes");
_Static_assert(sizeof(TzdbColSchema) == 136u, "TzdbColSchema must be 136 bytes");
_Static_assert(sizeof(TzdbStripeDesc) == 40u, "TzdbStripeDesc must be 40 bytes");
_Static_assert(sizeof(TzdbRgZoneMap) == 80u, "TzdbRgZoneMap must be 80 bytes");
_Static_assert(sizeof(TzdbChunkDesc) == 136u, "TzdbChunkDesc must be 136 bytes");
_Static_assert(sizeof(TzdbFooterHeader) == 32u, "TzdbFooterHeader must be 32 bytes");
_Static_assert(sizeof(TzdbColFooterEntry) == 48u, "TzdbColFooterEntry must be 48 bytes");
_Static_assert(sizeof(TzdbRgAggStats) == 40u, "TzdbRgAggStats must be 40 bytes");
_Static_assert(sizeof(TzdbOuterFrameHeader) == 16u, "TzdbOuterFrameHeader must be 16 bytes");
_Static_assert(sizeof(TzdbOuterBlockDesc) == 16u, "TzdbOuterBlockDesc must be 16 bytes");
_Static_assert(sizeof(TzdbInnerVarcharFcDictHeader) == 32u, "TzdbInnerVarcharFcDictHeader must be 32 bytes");
_Static_assert(sizeof(TzdbInnerByteSplitHeader) == 32u, "TzdbInnerByteSplitHeader must be 32 bytes");
_Static_assert(sizeof(TzdbInnerVarcharDictSubstreamHeader) == 32u, "TzdbInnerVarcharDictSubstreamHeader must be 32 bytes");
_Static_assert(sizeof(TzdbInnerFixedRefDeltaHeader) == 24u, "TzdbInnerFixedRefDeltaHeader must be 24 bytes");
_Static_assert(sizeof(TzdbInnerVarcharRefMaskHeader) == 24u, "TzdbInnerVarcharRefMaskHeader must be 24 bytes");
_Static_assert(sizeof(TzdbInnerAlpHeader) == 48u, "TzdbInnerAlpHeader must be 48 bytes");
_Static_assert(sizeof(TzdbInnerFixed128DeltaHeader) == 48u, "TzdbInnerFixed128DeltaHeader must be 48 bytes");
_Static_assert(sizeof(TzdbInnerVarcharFsstHeader) == 48u, "TzdbInnerVarcharFsstHeader must be 48 bytes");
#endif

/* ============================================================================
 * Pure-C / C++11 Inline Utility Helpers (Alignment, CRC64, Hash64, Bloom64, Unpack)
 * ============================================================================ */

static inline uint64_t tzdb_align_up_u64(uint64_t val, uint64_t align) {
    return (val + (align - 1ULL)) & ~(align - 1ULL);
}

static inline uint32_t tzdb_align_up_u32(uint32_t val, uint32_t align) {
    return (val + (align - 1u)) & ~(align - 1u);
}

static inline uint32_t tzdb_valid_bitmask_bytes(uint32_t row_count) {
    return ((row_count + 63u) / 64u) * 8u;
}

static inline uint32_t tzdb_bitpack_bytes_u32(uint32_t count, uint32_t bit_width) {
    if (count == 0u || bit_width == 0u) return 0u;
    return (uint32_t)((((uint64_t)count * (uint64_t)bit_width + 31ULL) / 32ULL) * 4ULL);
}

static inline uint32_t tzdb_bitpack_bytes_u64(uint32_t count, uint32_t bit_width) {
    if (count == 0u || bit_width == 0u) return 0u;
    if (bit_width <= 32u) return tzdb_bitpack_bytes_u32(count, bit_width);
    return (uint32_t)((((uint64_t)count * (uint64_t)bit_width + 63ULL) / 64ULL) * 8ULL);
}

static inline uint32_t tzdb_bits_required_u64(uint64_t max_val) {
    uint32_t bits = 0u;
    while (max_val != 0ULL) {
        max_val >>= 1u;
        ++bits;
    }
    return bits;
}

static inline uint64_t tzdb_mix64(uint64_t x) {
    x ^= x >> 30u;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27u;
    x *= 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

/* Bit-exact match with device tenzza::tl::HashBytes64(bytes, 0, len). */
static inline uint64_t tzdb_hash_bytes64(const uint8_t *bytes, uint32_t len) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)len * 0xBF58476D1CE4E5B9ULL);
    uint32_t pos = 0u;
    uint64_t tail = 0ULL;
    uint32_t shift = 0u;
    while (pos + 8u <= len) {
        uint64_t w = ((uint64_t)bytes[pos]) |
                     ((uint64_t)bytes[pos + 1u] << 8u) |
                     ((uint64_t)bytes[pos + 2u] << 16u) |
                     ((uint64_t)bytes[pos + 3u] << 24u) |
                     ((uint64_t)bytes[pos + 4u] << 32u) |
                     ((uint64_t)bytes[pos + 5u] << 40u) |
                     ((uint64_t)bytes[pos + 6u] << 48u) |
                     ((uint64_t)bytes[pos + 7u] << 56u);
        h ^= w;
        h *= 0x9E3779B185EBCA87ULL;
        h ^= h >> 31u;
        pos += 8u;
    }
    for (shift = 0u; pos < len; ++pos, shift += 8u) {
        tail |= ((uint64_t)bytes[pos]) << shift;
    }
    h ^= tail;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33u;
    h *= 0xC4CEB9FE1A85EC53ULL;
    h ^= h >> 33u;
    return h ? h : 1ULL;
}

static inline uint64_t tzdb_bloom64_mask(uint64_t h) {
    return (1ULL << (h & 63u)) |
           (1ULL << ((h >> 16u) & 63u)) |
           (1ULL << ((h >> 32u) & 63u));
}

static inline uint64_t tzdb_bloom64_add_hash(uint64_t bloom, uint64_t h) {
    return bloom | tzdb_bloom64_mask(h);
}

static inline int tzdb_bloom64_may_contain_hash(uint64_t bloom, uint64_t h) {
    uint64_t m = tzdb_bloom64_mask(h);
    return (bloom & m) == m;
}

static inline uint64_t tzdb_str_prefix8_be(const uint8_t *bytes, uint32_t len) {
    uint64_t out = 0ULL;
    uint32_t n = (len < 8u) ? len : 8u;
    uint32_t i = 0u;
    for (i = 0u; i < n; ++i) {
        out |= ((uint64_t)bytes[i]) << (56u - (i * 8u));
    }
    return out;
}

/* Reflected CRC64-ECMA-182 (polynomial 0xC96C5795D7870F42ULL). */
static inline uint64_t tzdb_crc64(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t crc = 0xFFFFFFFFFFFFFFFFULL;
    size_t i = 0u;
    for (i = 0u; i < len; ++i) {
        uint32_t b = 0u;
        crc ^= (uint64_t)p[i];
        for (b = 0u; b < 8u; ++b) {
            if (crc & 1ULL) {
                crc = (crc >> 1u) ^ 0xC96C5795D7870F42ULL;
            } else {
                crc >>= 1u;
            }
        }
    }
    return crc ^ 0xFFFFFFFFFFFFFFFFULL;
}

static inline uint32_t tzdb_read_u32_le(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8u) |
           ((uint32_t)p[2] << 16u) |
           ((uint32_t)p[3] << 24u);
}

static inline uint64_t tzdb_read_u64_le(const uint8_t *p) {
    return ((uint64_t)tzdb_read_u32_le(p)) |
           (((uint64_t)tzdb_read_u32_le(p + 4u)) << 32u);
}

static inline uint32_t tzdb_unpack_u32(const uint8_t *packed, uint32_t idx, uint32_t bit_width) {
    uint64_t bit_pos = 0ULL;
    uint64_t word_idx = 0ULL;
    uint32_t bit_in_word = 0u;
    uint32_t w0 = 0u;
    uint32_t mask = 0u;
    if (bit_width == 0u) return 0u;
    if (bit_width >= 32u) return tzdb_read_u32_le(packed + (uint64_t)idx * 4ULL);
    bit_pos = (uint64_t)idx * (uint64_t)bit_width;
    word_idx = bit_pos >> 5u;
    bit_in_word = (uint32_t)(bit_pos & 31ULL);
    w0 = tzdb_read_u32_le(packed + (word_idx << 2u));
    mask = (1u << bit_width) - 1u;
    if (bit_in_word + bit_width <= 32u) {
        return (w0 >> bit_in_word) & mask;
    }
    {
        uint32_t w1 = tzdb_read_u32_le(packed + ((word_idx + 1ULL) << 2u));
        return ((w0 >> bit_in_word) | (w1 << (32u - bit_in_word))) & mask;
    }
}

static inline uint64_t tzdb_unpack_u64(const uint8_t *packed, uint32_t idx, uint32_t bit_width) {
    uint64_t bit_pos = 0ULL;
    uint64_t word_idx = 0ULL;
    uint32_t bit_in_word = 0u;
    uint64_t w0 = 0ULL;
    uint64_t mask = 0ULL;
    if (bit_width == 0u) return 0ULL;
    if (bit_width <= 32u) return (uint64_t)tzdb_unpack_u32(packed, idx, bit_width);
    if (bit_width >= 64u) return tzdb_read_u64_le(packed + (uint64_t)idx * 8ULL);
    bit_pos = (uint64_t)idx * (uint64_t)bit_width;
    word_idx = bit_pos >> 6u;
    bit_in_word = (uint32_t)(bit_pos & 63ULL);
    w0 = tzdb_read_u64_le(packed + (word_idx << 3u));
    mask = (1ULL << bit_width) - 1ULL;
    if (bit_in_word + bit_width <= 64u) {
        return (w0 >> bit_in_word) & mask;
    }
    {
        uint64_t w1 = tzdb_read_u64_le(packed + ((word_idx + 1ULL) << 3u));
        return ((w0 >> bit_in_word) | (w1 << (64u - bit_in_word))) & mask;
    }
}

static inline double tzdb_alp_pow10_f64(uint32_t e) {
    static const double kPow10[19] = {
        1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9,
        1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18
    };
    return (e <= TZDB_ALP_MAX_EXP) ? kPow10[e] : 1.0;
}

static inline double tzdb_alp_decode_f64(int64_t enc, uint32_t exp_e, uint32_t fac_f) {
    double v = (double)enc;
    if (fac_f > 0u) {
        v = v * tzdb_alp_pow10_f64(fac_f);
    }
    if (exp_e > 0u) {
        v = v / tzdb_alp_pow10_f64(exp_e);
    }
    return v;
}

static inline float tzdb_alp_decode_f32(int64_t enc, uint32_t exp_e, uint32_t fac_f) {
    return (float)tzdb_alp_decode_f64(enc, exp_e, fac_f);
}


/* ============================================================================
 * M6.1 Writable .tzdb Delta Mode, Delete Vector Bitmask & Manifest Trailer
 * ============================================================================
 * Static snapshots (flags & TZDB_FOOTER_FLAG_DELTA_MODE == 0) remain byte-identical.
 */
#define TZDB_FOOTER_FLAG_DELTA_MODE 4u         /* File has appendable delta manifest / delete vectors */
#define TZDB_FOOTER_FLAG_SKIP_INDEX 8u         /* Column-indexed footer appends TzdbColSkipIndexEntry[num_cols] */
#define TZDB_DELTA_MAGIC            0x4C445A54u /* "TZDL" */
#define TZDB_DELETE_VEC_MAGIC       0x56445A54u /* "TZDV" */

typedef struct TzdbDeleteVecBlockHeader {
    uint32_t magic;            /* TZDB_DELETE_VEC_MAGIC */
    uint32_t version;          /* 1u */
    uint64_t snapshot_epoch;   /* Monotonic commit epoch */
    uint64_t total_rows_scope; /* Logical row range [0, total_rows_scope) covered by bitmask */
    uint64_t deleted_count;    /* Exact popcount of deleted bits (1 = deleted, 0 = alive) */
    uint64_t payload_bytes;    /* Uncompressed byte count = ((total_rows_scope + 63) / 64) * 8 */
    uint64_t crc64;            /* tzdb_crc64 over payload bytes */
} TzdbDeleteVecBlockHeader;    /* 48 bytes */

typedef struct TzdbDeltaRgEntry {
    uint64_t rg_offset;        /* Byte offset of delta RowGroup stripe in sidecar .tzdl.data */
    uint64_t rg_byte_length;   /* Byte length of encoded delta RowGroup stripe */
    uint64_t row_start;        /* Starting logical row ID of this delta RowGroup */
    uint64_t row_count;        /* Number of rows in this delta RowGroup */
    uint64_t snapshot_epoch;   /* Commit epoch when this RowGroup was appended */
    uint64_t crc64;            /* tzdb_crc64 over stripe bytes */
} TzdbDeltaRgEntry;            /* 48 bytes */

typedef struct TzdbDeltaManifestTrailer {
    uint32_t magic;                  /* TZDB_DELTA_MAGIC */
    uint32_t version;                /* 1u */
    uint64_t snapshot_epoch;         /* Monotonic epoch >= 1 */
    uint64_t prev_manifest_offset;   /* Previous manifest file offset (0 if first delta on base) */
    uint64_t base_footer_offset;     /* Immutable base TZFT footer offset */
    uint64_t delta_rg_list_offset;   /* Offset to TzdbDeltaRgEntry[num_delta_rgs] (0 if none) */
    uint64_t delete_vec_offset;      /* Offset to latest TzdbDeleteVecBlockHeader (0 if none) */
    uint32_t num_delta_rgs;          /* Cumulative live delta RGs appended after base */
    uint32_t flags;                  /* Reserved (0) */
    uint64_t total_logical_rows;     /* Base rows + appended delta rows (before delete masking) */
    uint64_t live_rows;              /* total_logical_rows - deleted_count */
    uint64_t crc64;                  /* tzdb_crc64 over bytes [0..offsetof(crc64)) */
} TzdbDeltaManifestTrailer;          /* 80 bytes */

#if defined(__cplusplus) && (__cplusplus >= 201103L)
static_assert(sizeof(TzdbDeleteVecBlockHeader) == 48u, "TzdbDeleteVecBlockHeader must be 48 bytes");
static_assert(sizeof(TzdbDeltaRgEntry) == 48u, "TzdbDeltaRgEntry must be 48 bytes");
static_assert(sizeof(TzdbDeltaManifestTrailer) == 80u, "TzdbDeltaManifestTrailer must be 80 bytes");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(TzdbDeleteVecBlockHeader) == 48u, "TzdbDeleteVecBlockHeader must be 48 bytes");
_Static_assert(sizeof(TzdbDeltaRgEntry) == 48u, "TzdbDeltaRgEntry must be 48 bytes");
_Static_assert(sizeof(TzdbDeltaManifestTrailer) == 80u, "TzdbDeltaManifestTrailer must be 80 bytes");
#endif

#define TZDB_SKIP_FLAG_HAS_BLOOM         1u
#define TZDB_SKIP_FLAG_HAS_TRIGRAM_EXACT 2u
#define TZDB_SKIP_FLAG_HAS_TRIGRAM_LOWER 4u

/* Optional per-column lazy skip-index directory entry appended after rg_row_counts[]
 * ONLY when (TzdbFooterHeader::flags & TZDB_FOOTER_FLAG_SKIP_INDEX) != 0. */
typedef struct TzdbColSkipIndexEntry {
    uint64_t bloom_blob_offset;
    uint32_t bloom_compressed_bytes;
    uint32_t bloom_uncompressed_bytes;
    uint64_t trigram_blob_offset;
    uint32_t trigram_compressed_bytes;
    uint32_t trigram_uncompressed_bytes;
    uint8_t outer_codec;           /* TZDB_OUTER_LZ4_RAW */
    uint8_t flags;                 /* TZDB_SKIP_FLAG_* bitmask */
    uint16_t trigram_bytes_per_rg; /* Fixed bitset bytes per RG (e.g. 2048 or 4096) */
    uint32_t reserved;             /* 0 */
} TzdbColSkipIndexEntry;           /* 40 bytes */

#if defined(__cplusplus) && (__cplusplus >= 201103L)
static_assert(sizeof(TzdbColSkipIndexEntry) == 40u, "TzdbColSkipIndexEntry must be 40 bytes");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(TzdbColSkipIndexEntry) == 40u, "TzdbColSkipIndexEntry must be 40 bytes");
#endif

/* ============================================================================
 * .tzdb vNext Sub-Page Directory Wire Extensions (Purely Additive)
 * ============================================================================
 * Appended at canonical column-indexed footer tail position #7 (immediately
 * after optional TzdbColSkipIndexEntry[num_cols]) ONLY when
 * (TzdbFooterHeader::flags & TZDB_FOOTER_FLAG_SUBPAGE_INDEX) != 0.
 * Zero changes to any existing struct size or legacy file layout.
 */
#define TZDB_FOOTER_FLAG_SUBPAGE_INDEX 16u /* 1u << 4: appends TzdbSubPageColDirEntry[num_cols] */
#define TZDB_SUBPAGE_ROWS              7680u /* 16 * 7680 == 122880 nominal RG rows */
#define TZDB_SUBPAGES_PER_RG           16u
#define TZDB_SP_FLAG_OUTER_VAL_BLOCK   1u /* Trailing outer block holds validity bitmask */
#define TZDB_SP_FLAG_REF_COL           2u /* Column chunk references another column */

typedef enum TzdbSubPageLayoutKind {
    TZDB_SP_LAYOUT_WHOLE_RG = 0,
    TZDB_SP_LAYOUT_CONTIGUOUS_INNER = 1,
    TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS = 2,
    TZDB_SP_LAYOUT_PLANAR_INNER = 3,
    TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR = 4,
    TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT = 5
} TzdbSubPageLayoutKind;

typedef struct TzdbSubPageColDirEntry {
    uint64_t subpages_file_offset;        /* File offset of compressed TzdbRgSubPageEntry[num_rgs] blob */
    uint32_t subpages_compressed_bytes;   /* On-disk byte length of subpages blob */
    uint32_t subpages_uncompressed_bytes; /* Uncompressed bytes (num_rgs * sizeof(TzdbRgSubPageEntry)) */
    uint32_t num_rgs;                     /* Exact row-group count for this column */
    uint8_t  outer_codec;                 /* TenzzaBlockCodecKind */
    uint8_t  subpage_flags;               /* Additive column sub-page flags */
    uint8_t  reserved[10];                /* Must be 0 */
} TzdbSubPageColDirEntry;                 /* 32 bytes exact */

typedef struct TzdbRgSubPageEntry {
    uint32_t sp_offsets[17];              /* [0..num_subpages]: chunk-relative byte offsets */
    uint32_t header_bytes;                /* Shared leading header/dict bytes at offset 0 */
    uint32_t valid_offset;                /* Chunk-relative offset of trailing validity (0 if none) */
    uint32_t valid_bytes;                 /* Byte length of trailing validity span/block */
    uint16_t rows_per_sp;                 /* Nominal rows per sub-page (7680) */
    uint8_t  num_subpages;                /* 1..16 */
    uint8_t  layout_kind;                 /* TzdbSubPageLayoutKind (0..5) */
    uint32_t flags;                       /* bit0: outer_val_block, bit1: ref_col, bits8..15: plane_count */
    uint32_t aux_u32;                     /* Optional codec aux (e.g. first_sp_block_idx or bit_width) */
    uint32_t reserved;                    /* Must be 0 */
} TzdbRgSubPageEntry;                     /* 96 bytes exact */

#if defined(__cplusplus) && (__cplusplus >= 201103L)
static_assert(sizeof(TzdbSubPageColDirEntry) == 32u, "TzdbSubPageColDirEntry must be 32 bytes");
static_assert(sizeof(TzdbRgSubPageEntry) == 96u, "TzdbRgSubPageEntry must be 96 bytes");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(TzdbSubPageColDirEntry) == 32u, "TzdbSubPageColDirEntry must be 32 bytes");
_Static_assert(sizeof(TzdbRgSubPageEntry) == 96u, "TzdbRgSubPageEntry must be 96 bytes");
#endif

/* ============================================================================
 * .tzdb Sub-Page v2 Reset Points & TZDB_SEC_SUBPAGE_STATS (Purely Additive)
 * ============================================================================
 * Appended as a self-describing post-footer extension section immediately after
 * the canonical Base Footer (`align8(footer_offset + footer_compressed_bytes)`)
 * ONLY when `(TzdbFooterHeader::flags & TZDB_FOOTER_FLAG_SUBPAGE_STATS) != 0`.
 * Base Footer body layout, `sizeof(TzdbRgSubPageEntry) == 96`, `TZDB0001` magic,
 * and legacy readers remain 100% untouched.
 */
#define TZDB_FOOTER_FLAG_SUBPAGE_STATS 32u        /* 1u << 5: post-footer TZDB_SEC_SUBPAGE_STATS */
#define TZDB_EXT_SEC_MAGIC             0x53585A54u /* "TZXS" little-endian */
#define TZDB_EXT_SEC_VERSION           1u
#define TZDB_SEC_SUBPAGE_STATS         1u /* Per-sub-page min/max/null stats + v2 reset points */

/* Additive TzdbRgSubPageEntry::flags bit (bits 0..1 and 8..15 already allocated). */
#define TZDB_SP_FLAG_HAS_RESET_POINTS  4u /* bit 2: codec carries 16-way TzdbSubPageResetEntry seeds */

/* Per-column TzdbSubPageStatsColDirEntry::stats_flags bitmask. */
#define TZDB_SPS_COL_FLAG_HAS_STATS    1u /* stats_file_offset blob present */
#define TZDB_SPS_COL_FLAG_HAS_RESETS   2u /* resets_file_offset blob present */

/* Per-sub-page TzdbSubPageStatsEntry::flags bitmask. */
#define TZDB_SPS_FLAG_HAS_MIN_MAX      1u  /* min_val / max_val bounds populated */
#define TZDB_SPS_FLAG_IS_FLOATING      2u  /* min_val / max_val hold bit-cast IEEE-754 double */
#define TZDB_SPS_FLAG_IS_UNSIGNED      4u  /* min_val / max_val hold bit-cast uint64_t */
#define TZDB_SPS_FLAG_VARCHAR_PREFIX8  8u  /* min_val / max_val hold big-endian prefix8_be */
#define TZDB_SPS_FLAG_HAS_NAN          16u /* sub-page contains at least one floating NaN */
#define TZDB_SPS_FLAG_ALL_NULL         32u /* every row in sub-page is NULL */
#define TZDB_SPS_FLAG_ALL_VALID        64u /* zero NULLs in sub-page */

typedef enum TzdbSubPageResetKind {
    TZDB_SP_RESET_NONE = 0,
    TZDB_SP_RESET_DELTA_FOR_BP = 1, /* seed_u64 = val[sp_row_start] running accumulator */
    TZDB_SP_RESET_ZIGZAG_BS = 2,    /* seed_u64 = val[sp_row_start] running accumulator */
    TZDB_SP_RESET_RLE = 3,          /* aux_u32_0 = start run_idx, aux_u32_1 = intra-run offset, seed_u64 = sp_num_runs */
    TZDB_SP_RESET_FIXED_REF = 4,    /* aux_u32_0 = ref_col_idx, seed_u64 = delta_base, aux_u32_1 = delta_bytes|(flags<<8) */
    TZDB_SP_RESET_VARCHAR_REF = 5   /* aux_u32_0 = ref_col_idx, aux_u32_1 = exc_offset_before_sp, seed_u64 = sp_exc_count */
} TzdbSubPageResetKind;

typedef struct TzdbExtSectionHeader {
    uint32_t magic;         /* TZDB_EXT_SEC_MAGIC ("TZXS") */
    uint32_t version;       /* TZDB_EXT_SEC_VERSION (1u) */
    uint32_t section_id;    /* TZDB_SEC_SUBPAGE_STATS (1u) */
    uint32_t entry_count;   /* num_cols */
    uint32_t payload_bytes; /* entry_count * sizeof(TzdbSubPageStatsColDirEntry) */
    uint32_t flags;         /* Reserved (0) */
    uint64_t crc64;         /* tzdb_crc64 over following payload_bytes */
} TzdbExtSectionHeader;     /* 32 bytes exact */

typedef struct TzdbSubPageStatsColDirEntry {
    uint64_t stats_file_offset;         /* Offset to compressed TzdbSubPageStatsEntry[num_rgs * 16] blob */
    uint32_t stats_compressed_bytes;    /* On-disk compressed byte length (0 if absent) */
    uint32_t stats_uncompressed_bytes;  /* Uncompressed byte length (num_rgs * 16 * 24, or 0) */
    uint64_t resets_file_offset;        /* Offset to compressed TzdbSubPageResetEntry[num_rgs * 16] blob */
    uint32_t resets_compressed_bytes;   /* On-disk compressed byte length (0 if absent) */
    uint32_t resets_uncompressed_bytes; /* Uncompressed byte length (num_rgs * 16 * 24, or 0) */
    uint32_t num_rgs;                   /* Exact row-group count for this column */
    uint8_t  outer_codec;               /* TenzzaBlockCodecKind (NONE or LZ4_RAW) */
    uint8_t  stats_flags;               /* TZDB_SPS_COL_FLAG_* bitmask */
    uint16_t reserved;                  /* Must be 0 */
} TzdbSubPageStatsColDirEntry;          /* 40 bytes exact */

typedef struct TzdbSubPageStatsEntry {
    int64_t  min_val;    /* Signed i64, bit-cast u64, bit-cast f64, or big-endian prefix8_be */
    int64_t  max_val;    /* Signed i64, bit-cast u64, bit-cast f64, or big-endian prefix8_be */
    uint32_t null_count; /* Exact NULL row count in this sub-page */
    uint32_t flags;      /* TZDB_SPS_FLAG_* bitmask */
} TzdbSubPageStatsEntry; /* 24 bytes exact */

typedef struct TzdbSubPageResetEntry {
    uint64_t seed_u64;     /* Codec-specific accumulator seed / span count */
    uint32_t aux_u32_0;    /* RLE: start run_idx; Ref codecs: ref_col_idx */
    uint32_t aux_u32_1;    /* RLE: intra-run offset; VARCHAR_REF: exc_offset; FIXED_REF: delta_bytes|(flags<<8) */
    uint32_t sp_row_start; /* Exact starting row index within RG (s * rows_per_sp) */
    uint8_t  reset_kind;   /* TzdbSubPageResetKind (0..5) */
    uint8_t  flags;        /* Reserved (0) */
    uint16_t reserved;     /* Must be 0 */
} TzdbSubPageResetEntry;   /* 24 bytes exact */

#if defined(__cplusplus) && (__cplusplus >= 201103L)
static_assert(sizeof(TzdbExtSectionHeader) == 32u, "TzdbExtSectionHeader must be 32 bytes");
static_assert(sizeof(TzdbSubPageStatsColDirEntry) == 40u, "TzdbSubPageStatsColDirEntry must be 40 bytes");
static_assert(sizeof(TzdbSubPageStatsEntry) == 24u, "TzdbSubPageStatsEntry must be 24 bytes");
static_assert(sizeof(TzdbSubPageResetEntry) == 24u, "TzdbSubPageResetEntry must be 24 bytes");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(TzdbExtSectionHeader) == 32u, "TzdbExtSectionHeader must be 32 bytes");
_Static_assert(sizeof(TzdbSubPageStatsColDirEntry) == 40u, "TzdbSubPageStatsColDirEntry must be 40 bytes");
_Static_assert(sizeof(TzdbSubPageStatsEntry) == 24u, "TzdbSubPageStatsEntry must be 24 bytes");
_Static_assert(sizeof(TzdbSubPageResetEntry) == 24u, "TzdbSubPageResetEntry must be 24 bytes");
#endif

#ifdef __cplusplus
}
#endif

#endif /* TENZZA_TZDB_FORMAT_H */
