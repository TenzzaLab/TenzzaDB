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
    TQEX_STR_OP_LOWER_ASCII = 18,
    TQEX_STR_OP_UPPER_ASCII = 19,
    TQEX_STR_OP_TRIM_WS = 20,
    TQEX_STR_OP_LTRIM_WS = 21,
    TQEX_STR_OP_RTRIM_WS = 22,
    TQEX_STR_OP_STRPOS = 23,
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
    uint8_t case_insensitive;        /* 1 = ASCII case-insensitive ILIKE / NOT ILIKE */
    uint8_t _pad[3];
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
/* Flag bits for TqexDelimitedCaptureSpec::flags (keeps sizeof == 152 bytes).
 * When TQEX_CAPTURE_FLAG_STOP_SET_IN_PREFIX3 is set (requires num_prefixes <= 3):
 *   prefix_lens[3] holds stop_set_len (1..32) and prefixes[3][0..stop_set_len-1]
 *   holds the ASCII stop character set (matching [^<stop_set>]+[<stop_set>] .*). */
#define TQEX_CAPTURE_FLAG_STOP_SET_IN_PREFIX3 1u

typedef struct TqexDelimitedCaptureSpec {
    uint8_t num_prefixes;      /* 1..4 (1..3 when TQEX_CAPTURE_FLAG_STOP_SET_IN_PREFIX3 set) */
    uint8_t prefix_lens[4];    /* each 0..32 (slot 3 = stop_set_len when flag set) */
    uint8_t prefixes[4][32];
    uint8_t opt_prefix_len;    /* 0..16 (never contains stop_char or '\n') */
    uint8_t opt_prefix[16];
    uint8_t stop_char;         /* ASCII 0x01..0x7F, != '\n' (unused when stop-set flag set) */
    uint8_t flags;             /* bitmask of TQEX_CAPTURE_FLAG_* */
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

/* S1: Compressed LocalDict / FSST / flat evaluation (predicates, lengths, STRPOS, slice/case transforms). */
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

/* S1 v2: Compressed LocalDict / FSST evaluation with parameterized delimited capture.
 * When op_kind == TQEX_STR_OP_HOST_EXTRACT, capture_spec must be non-NULL. */
int32_t tqex_string_eval_compressed_v2(const TqexTcrColumnView *str_col,
                                       int32_t op_kind,
                                       const TqexLikePatternDesc *pattern_or_null,
                                       const TqexStringSliceDesc *slice_or_null,
                                       const TqexDelimitedCaptureSpec *capture_spec,
                                       TqexTcrColumnView *dst_out,
                                       int32_t device_id);

/* S2 v2: TCR contiguous flat byte-stream ops with parameterized delimited capture.
 * When op_kind == TQEX_STR_OP_HOST_EXTRACT, capture_spec must be non-NULL. */
int32_t tqex_string_tcr_flat_eval_v2(const TqexTcrColumnView *str_col,
                                     int32_t op_kind,
                                     const TqexLikePatternDesc *pattern_or_null,
                                     const TqexStringSliceDesc *slice_or_null,
                                     const TqexDelimitedCaptureSpec *capture_spec,
                                     TqexTcrColumnView *dst_out,
                                     int32_t device_id);

/* S4 v2: Exact-lex dictionary codes + LUT eval with parameterized delimited capture.
 * When op_kind == TQEX_STR_OP_HOST_EXTRACT, capture_spec must be non-NULL. */
int32_t tqex_string_lex_dict_eval_v2(const uint32_t *d_row_codes,
                                     uint64_t row_count,
                                     const TqexTcrColumnView *dict_strings,
                                     int32_t op_kind,
                                     const TqexLikePatternDesc *pattern_or_null,
                                     const TqexStringSliceDesc *slice_or_null,
                                     const TqexDelimitedCaptureSpec *capture_spec,
                                     TqexTcrColumnView *dst_out,
                                     int32_t device_id);

/* S1 fast weighted COUNT(*) over an all-LOCAL_DICT VARCHAR_NATIVE_REF column matching
 * a single string predicate (zero full-column row broadcast, zero BOOL materialization).
 * Returns TQEX_STRING_OK and sets *h_count_out; returns TQEX_STRING_ERR_UNSUPPORTED_OP
 * if str_col is not an all-LOCAL_DICT VARCHAR_NATIVE_REF with precomputed weights. */
int32_t tqex_string_s1_local_dict_count_pred_v1(const TqexTcrColumnView *str_col,
                                                int32_t op_kind,
                                                const TqexLikePatternDesc *pattern_or_null,
                                                uint64_t *h_count_out,
                                                int32_t device_id);

/* Bit flags for TqexLocalDictSliceAggSpec::agg_flags */
#define TQEX_LD_AGG_FLAG_SUM_LEN_UTF8     1u  /* compute exact SUM(LENGTH_UTF8(src)) */
#define TQEX_LD_AGG_FLAG_SUM_LEN_BYTES    2u  /* compute exact SUM(STRLEN_BYTES(src)) */
#define TQEX_LD_AGG_FLAG_MIN_SRC          4u  /* compute exact MIN(src) */
#define TQEX_LD_AGG_FLAG_MAX_SRC          8u  /* compute exact MAX(src) */
#define TQEX_LD_AGG_FLAG_FILTER_NEQ_EMPTY 16u /* exclude NULL and empty string "" entries */

typedef struct TqexLocalDictSliceAggSpec {
    int32_t xform_op_kind;    /* Pure slice xform: HOST_EXTRACT, SUBSTRING_UTF8, TRIM_WS, LTRIM_WS, RTRIM_WS */
    uint32_t agg_flags;       /* bitmask of TQEX_LD_AGG_FLAG_* */
    uint64_t min_group_count; /* optional HAVING COUNT(*) >= min_group_count (0 = keep all) */
    const TqexDelimitedCaptureSpec *capture_or_null;
    const TqexStringSliceDesc *slice_or_null;
    int32_t pred_op_kind;     /* optional extra S1 predicate (-1 = none) */
    uint32_t _pad;
    const TqexLikePatternDesc *pred_pattern_or_null;
    uint8_t collation_is_non_binary;
    uint8_t _pad2[7];
} TqexLocalDictSliceAggSpec;

/* Single-pass zero-copy weighted grouped aggregation directly over an all-LOCAL_DICT
 * VARCHAR_NATIVE_REF column whose group key is a pure byte-slice transform (delimited regex
 * capture or UTF-8/byte SUBSTRING). Performs ZERO copies of source dictionary bytes.
 * Allocates output buffers via tqex_tcr_device_alloc_v1 (caller owns & frees via
 * tqex_tcr_device_free_v1):
 *   - out_key_col: FLAT VARCHAR column [out_num_groups] (data=bytes, offsets=u32[G+1], lengths=u32[G], valid_bits=u64* or NULL)
 *   - *d_out_counts_u64: device uint64_t[G] exact weighted COUNT(*)
 *   - *d_out_sum_len_u64_or_null: device uint64_t[G] exact weighted SUM(len) (only if SUM_LEN_* set & ptr non-NULL)
 *   - out_min_col_or_null: FLAT VARCHAR column [G] exact MIN(src) (only if MIN_SRC set & ptr non-NULL)
 *   - out_max_col_or_null: FLAT VARCHAR column [G] exact MAX(src) (only if MAX_SRC set & ptr non-NULL)
 * Returns TQEX_STRING_OK on success, TQEX_STRING_ERR_UNSUPPORTED_OP if column ineligible,
 * TQEX_STRING_ERR_BUFFER_TOO_SMALL if group count exceeds bounded table capacity (caller falls back). */
int32_t tqex_string_s1_local_dict_slice_group_agg_v1(
    const TqexTcrColumnView *str_col,
    const TqexLocalDictSliceAggSpec *spec,
    uint64_t *h_out_num_groups,
    TqexTcrColumnView *out_key_col,
    uint64_t **d_out_counts_u64,
    uint64_t **d_out_sum_len_u64_or_null,
    TqexTcrColumnView *out_min_col_or_null,
    TqexTcrColumnView *out_max_col_or_null,
    int32_t device_id);

#ifdef __cplusplus
}
#endif

#endif /* TQEX_STRING_ENGINE_C_API_H */
