/* SPDX-License-Identifier: Apache-2.0
 * Pure-C ABI for General 5-Layer GPU String Engine (S1..S5, zero LibTorch).
 * Host-safe header: zero CUDA, HIP, CUB, rocPRIM, LibTorch, or DuckDB C++ types.
 */
#ifndef TQEX_STRING_ENGINE_C_API_H
#define TQEX_STRING_ENGINE_C_API_H

#include "tqex_tcr_primitives_c_api.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_STRING_ENGINE_ABI_VERSION 1u
#define TQEX_STRING_LIKE_MAX_SEGMENTS 16u

typedef enum TqexStringStatus {
    TQEX_STRING_OK = 0,
    TQEX_STRING_ERR_INVALID_ARG = -1,
    TQEX_STRING_ERR_UNSUPPORTED_OP = -2,
    TQEX_STRING_ERR_NON_BINARY_COLLATION = -3,
    TQEX_STRING_ERR_DEVICE_ALLOC = -4,
    TQEX_STRING_ERR_KERNEL_LAUNCH = -5,
    TQEX_STRING_ERR_BUFFER_TOO_SMALL = -6,
} TqexStringStatus;

typedef enum TqexStringVariantHint {
    TQEX_STR_VARIANT_AUTO = 0,
    TQEX_STR_VARIANT_S1_COMPRESSED = 1,
    TQEX_STR_VARIANT_S2_TCR_FLAT = 2,
    TQEX_STR_VARIANT_S3_RADIX257 = 3,
    TQEX_STR_VARIANT_S4_LEX_DICT_LUT = 4,
    TQEX_STR_VARIANT_S5_BLOOM_TOPK = 5,
} TqexStringVariantHint;

typedef enum TqexStringOpKind {
    TQEX_STR_OP_EQ = 0,
    TQEX_STR_OP_NEQ = 1,
    TQEX_STR_OP_LT = 2,
    TQEX_STR_OP_LE = 3,
    TQEX_STR_OP_GT = 4,
    TQEX_STR_OP_GE = 5,
    TQEX_STR_OP_CONTAINS = 6,
    TQEX_STR_OP_PREFIX = 7,
    TQEX_STR_OP_SUFFIX = 8,
    TQEX_STR_OP_LIKE_MULTI_PERCENT = 9,
    TQEX_STR_OP_STRLEN_BYTES = 10,
    TQEX_STR_OP_LENGTH_UTF8 = 11,
    TQEX_STR_OP_SUBSTRING_UTF8 = 12,
    TQEX_STR_OP_HOST_EXTRACT = 13,
    TQEX_STR_OP_RADIX257_KEY = 14,
    TQEX_STR_OP_PREFIX64_KEY = 15,
    TQEX_STR_OP_HASH64 = 16,
    TQEX_STR_OP_BLOOM_TOPK_GROUP = 17,
} TqexStringOpKind;

/* Multi-% ordered LIKE pattern with optional '_' single-byte wildcard masks per segment. */
typedef struct TqexLikePatternDesc {
    const uint8_t *pattern_bytes;
    uint32_t total_pattern_bytes;
    uint32_t num_segments;
    uint32_t seg_offsets[TQEX_STRING_LIKE_MAX_SEGMENTS];
    uint32_t seg_lengths[TQEX_STRING_LIKE_MAX_SEGMENTS];
    /* Optional per-byte wildcard mask (1 = '_' matches any single byte, 0 = exact byte). */
    const uint8_t *wildcard_mask;
    uint8_t anchored_start;          /* 1 iff pattern does NOT start with '%' */
    uint8_t anchored_end;            /* 1 iff pattern does NOT end with '%' */
    uint8_t negated;                 /* 1 for NOT LIKE */
    /* Mandatory collation guard: 0 = binary collation allowed, non-zero = fail closed! */
    uint8_t collation_is_non_binary;
    uint8_t _pad[4];
} TqexLikePatternDesc;

/* 1-indexed SQL SUBSTRING(str, start, length) or fixed-offset byte slice descriptor. */
typedef struct TqexStringSliceDesc {
    int64_t start_pos;               /* 1-indexed SQL start (negative/zero handled per DuckDB) */
    int64_t slice_len;               /* < 0 means to end of string */
    uint8_t is_utf8;                 /* 1 = UTF-8 codepoints, 0 = raw byte offsets */
    uint8_t collation_is_non_binary; /* non-zero = fail closed */
    uint8_t _pad[6];
} TqexStringSliceDesc;

/* Parameterized anchored delimited capture specification for REGEXP_REPLACE:
 *   ^ <prefix_seq> [ (?: <opt_prefix> )? ] ([^<stop_char>]+) <stop_char> .* $  ->  \1
 *
 * Prefix sequence alternatives are ordered in RE2 leftmost-greedy priority (1..4 exact prefixes).
 * Empty prefix is represented as num_prefixes=1, prefix_lens[0]=0.
 */
typedef struct TqexDelimitedCaptureSpec {
    uint8_t num_prefixes;      /* 1..4 (empty prefix: num_prefixes=1, prefix_lens[0]=0) */
    uint8_t prefix_lens[4];    /* each 0..32 */
    uint8_t prefixes[4][32];
    uint8_t opt_prefix_len;    /* 0..16 (never contains stop_char or '\n') */
    uint8_t opt_prefix[16];
    uint8_t stop_char;         /* ASCII 0x01..0x7F, != '\n' */
    uint8_t flags;             /* reserved (0) */
} TqexDelimitedCaptureSpec;

/* Output descriptor for Top-K Bloom / Hash grouped string queries (S5). */
typedef struct TqexStringBloomTopKResult {
    uint32_t *h_winner_row_ids;      /* caller host buffer [capacity] */
    uint64_t *h_winner_counts;       /* caller host buffer [capacity] */
    uint32_t capacity;
    uint32_t out_count;
    uint32_t limit_k;
    uint32_t offset_m;
} TqexStringBloomTopKResult;

/* Returns TQEX_STRING_ENGINE_ABI_VERSION (1). */
uint32_t tqex_string_engine_abi_version_v1(void);

/* S1: Compressed LocalDict / FSST direct evaluation (predicates, STRLEN, LENGTH, host extract). */
int32_t tqex_string_eval_compressed_v1(const TqexTcrColumnView *str_col,
                                       int32_t op_kind,
                                       const TqexLikePatternDesc *pattern_or_null,
                                       const TqexStringSliceDesc *slice_or_null,
                                       TqexTcrColumnView *dst_out,
                                       int32_t device_id);

/* S2: TCR contiguous flat byte-stream ops (Head+Tail prefilter, bucketize, Step-Like, UTF-8 SUBSTR). */
int32_t tqex_string_tcr_flat_eval_v1(const TqexTcrColumnView *str_col,
                                     int32_t op_kind,
                                     const TqexLikePatternDesc *pattern_or_null,
                                     const TqexStringSliceDesc *slice_or_null,
                                     TqexTcrColumnView *dst_out,
                                     int32_t device_id);

/* S3: Base-257 7-byte exact radix key & 8-byte big-endian Prefix64 sentinel + exact tie compare. */
int32_t tqex_string_radix257_keys_v1(const TqexTcrColumnView *str_col,
                                     uint8_t collation_is_non_binary,
                                     uint64_t *d_radix257_out,
                                     uint64_t *d_prefix64_out_or_null,
                                     uint8_t *h_all_exact_7byte_out,
                                     int32_t device_id);

int32_t tqex_string_radix257_compare_v1(const TqexTcrColumnView *str_col,
                                        const uint32_t *d_row_ids_a,
                                        const uint32_t *d_row_ids_b,
                                        uint64_t pair_count,
                                        uint8_t collation_is_non_binary,
                                        int8_t *d_cmp_out,
                                        int32_t device_id);

/* S4: Exact-lex dictionary codes (0=NULL, 1="") + bounded Predicate / Transform / CASE LUT eval. */
int32_t tqex_string_lex_dict_eval_v1(const uint32_t *d_row_codes,
                                     uint64_t row_count,
                                     const TqexTcrColumnView *dict_strings,
                                     int32_t op_kind,
                                     const TqexLikePatternDesc *pattern_or_null,
                                     const TqexStringSliceDesc *slice_or_null,
                                     TqexTcrColumnView *dst_out,
                                     int32_t device_id);

/* S5: 2-level L2 Blocked Bloom Top-K + exact hash verification + late LIMIT+OFFSET RowID emit. */
int32_t tqex_string_bloom_topk_v1(const TqexTcrColumnView *str_col,
                                  const uint64_t *d_filter_bitmask_or_null,
                                  uint8_t collation_is_non_binary,
                                  TqexStringBloomTopKResult *result_inout,
                                  int32_t device_id);

/* S1 v2: Compressed LocalDict / FSST evaluation with optional parameterized delimited capture.
 * When op_kind == TQEX_STR_OP_HOST_EXTRACT and capture_spec == NULL, uses default URL profile. */
int32_t tqex_string_eval_compressed_v2(const TqexTcrColumnView *str_col,
                                       int32_t op_kind,
                                       const TqexLikePatternDesc *pattern_or_null,
                                       const TqexStringSliceDesc *slice_or_null,
                                       const TqexDelimitedCaptureSpec *capture_spec,
                                       TqexTcrColumnView *dst_out,
                                       int32_t device_id);

/* S2 v2: TCR contiguous flat byte-stream ops with optional parameterized delimited capture.
 * When op_kind == TQEX_STR_OP_HOST_EXTRACT and capture_spec == NULL, uses default URL profile. */
int32_t tqex_string_tcr_flat_eval_v2(const TqexTcrColumnView *str_col,
                                     int32_t op_kind,
                                     const TqexLikePatternDesc *pattern_or_null,
                                     const TqexStringSliceDesc *slice_or_null,
                                     const TqexDelimitedCaptureSpec *capture_spec,
                                     TqexTcrColumnView *dst_out,
                                     int32_t device_id);

/* S4 v2: Exact-lex dictionary codes + LUT eval with optional parameterized delimited capture.
 * When op_kind == TQEX_STR_OP_HOST_EXTRACT and capture_spec == NULL, uses default URL profile. */
int32_t tqex_string_lex_dict_eval_v2(const uint32_t *d_row_codes,
                                     uint64_t row_count,
                                     const TqexTcrColumnView *dict_strings,
                                     int32_t op_kind,
                                     const TqexLikePatternDesc *pattern_or_null,
                                     const TqexStringSliceDesc *slice_or_null,
                                     const TqexDelimitedCaptureSpec *capture_spec,
                                     TqexTcrColumnView *dst_out,
                                     int32_t device_id);

#ifdef __cplusplus
}
#endif

#endif /* TQEX_STRING_ENGINE_C_API_H */
