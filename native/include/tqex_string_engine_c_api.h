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
    TQEX_STR_OP_LOWER_UTF8_BMP = 24,
    TQEX_STR_OP_UPPER_UTF8_BMP = 25,
    TQEX_STR_OP_TRIM_CHARS = 26,
    TQEX_STR_OP_LTRIM_CHARS = 27,
    TQEX_STR_OP_RTRIM_CHARS = 28,
    TQEX_STR_OP_LEFT_UTF8 = 29,
    TQEX_STR_OP_RIGHT_UTF8 = 30,
    TQEX_STR_OP_CONCAT = 31,
    TQEX_STR_OP_REPLACE = 32,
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

/* 1-indexed SQL SUBSTRING(str, start, length), LEFT_UTF8/RIGHT_UTF8, or byte slice descriptor.
 * For TQEX_STR_OP_LEFT_UTF8 / TQEX_STR_OP_RIGHT_UTF8:
 *   slice_len carries the signed DuckDB count `n` (n > 0: keep first/last n UTF-8 codepoints;
 *   n == 0: empty ""; n < 0: drop last/first |n| UTF-8 codepoints); start_pos is ignored. */
typedef struct TqexStringSliceDesc {
    int64_t start_pos;               /* 1-indexed SQL start (negative/zero handled per DuckDB) */
    int64_t slice_len;               /* SUBSTRING: <0 to end; LEFT_UTF8/RIGHT_UTF8: signed count n */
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
 *   holds the ASCII stop character set (matching [^<stop_set>]+[<stop_set>] .*).
 * When TQEX_CAPTURE_FLAG_DELIM_OPTIONAL is set:
 *   trailing delimiter before .*$ is optional (matching ^<pfx>([^<stops>]+).*$ -> \1,
 *   so capture may terminate either at a stop byte or at end-of-string). */
#define TQEX_CAPTURE_FLAG_STOP_SET_IN_PREFIX3 1u
#define TQEX_CAPTURE_FLAG_DELIM_OPTIONAL      2u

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

/* --- Extended GPU String Operators (native/string_engine/string_extended_ops.hip) ---
 * All four entrypoints support FLAT VARCHAR, VARCHAR_NATIVE_REF, and VARCHAR_DICT_REF inputs,
 * allocate output device buffers in `dst_out` via `tqex_tcr_device_alloc_v1` (caller owns &
 * frees non-NULL data/offsets/lengths/valid_bits via `tqex_tcr_device_free_v1`), and leave
 * `dst_out` zeroed with zero leaks on any error return. */

/* Concatenates num_inputs (1..16) VARCHAR columns (including 1-row scalar broadcasts).
 *   mode == 0: CONCAT(a, b, ...)         — NULL inputs skipped (treated as ""); output never NULL.
 *   mode == 1: a || b || ...             — if ANY input is NULL on row r, output row r is NULL.
 *   mode == 2: CONCAT_WS(sep, a, b, ...) — if sep_is_null != 0, all output rows are NULL;
 *              otherwise joins all non-NULL inputs with h_sep_or_null[0..sep_len-1]
 *              (all inputs NULL yields non-NULL ""). */
int32_t tqex_string_concat_v1(const TqexTcrColumnView *inputs,
                              uint32_t num_inputs,
                              uint8_t mode,
                              const char *h_sep_or_null,
                              uint32_t sep_len,
                              uint8_t sep_is_null,
                              TqexTcrColumnView *dst_out,
                              int32_t device_id);

typedef enum TqexStringReplaceMode {
    TQEX_REPLACE_ALL = 0,
    TQEX_SPLIT_PART = 1,
    TQEX_REPLACE_LITERAL_FIRST = 2,
    TQEX_REPLACE_LITERAL_GLOBAL = 3,
    TQEX_REPLACE_LITERAL_PREFIX = 4,
    TQEX_REPLACE_LITERAL_SUFFIX = 5,
    TQEX_REPLACE_LITERAL_WHOLE = 6
} TqexStringReplaceMode;

/* String REPLACE and SPLIT_PART (binary collation, exact DuckDB 1.3.0 semantics):
 *   op_mode == 0: REPLACE(src, from_str, to_str) — arg1=from, arg2=to; from_len==0 returns src
 *                 unchanged; non-overlapping left-to-right replacement; NULL src -> NULL.
 *   op_mode == 1: SPLIT_PART(src, delim_str, split_part_index) — arg1=delim; 1-based positive
 *                 index or negative index counting from end; split_part_index == 0 fails closed
 *                 with TQEX_STRING_ERR_UNSUPPORTED_OP; delim_len==0 splits by UTF-8 codepoint
 *                 matching DuckDB 1.3.0; out-of-range -> non-NULL ""; NULL src -> NULL.
 *   op_mode 2..6: literal REGEXP_REPLACE subset. The host passes a validated, anchor-stripped
 *                 literal in arg1 and literal output bytes in arg2, with no capture expansion.
 *                 FIRST replaces one leftmost match, GLOBAL all non-overlapping matches.
 *                 PREFIX, SUFFIX and WHOLE require the corresponding input boundaries.
 *                 An empty GLOBAL pattern matches at UTF-8 codepoint boundaries including end.
 *                 No match returns src unchanged; NULL src -> NULL. */
int32_t tqex_string_replace_split_v1(const TqexTcrColumnView *src_col,
                                     uint8_t op_mode,
                                     const char *h_arg1,
                                     uint32_t arg1_len,
                                     const char *h_arg2_or_null,
                                     uint32_t arg2_len,
                                     int64_t split_part_index,
                                     TqexTcrColumnView *dst_out,
                                     int32_t device_id);

/* Bounded Thompson-NFA / PikeVM GPU regex engine (exact RE2 leftmost-first DuckDB 1.3.0 subset):
 *   op_mode == 0: REGEXP_MATCHES(src, pattern[, options])    -> FLAT BOOL
 *   op_mode == 1: REGEXP_FULL_MATCH(src, pattern[, options]) -> FLAT BOOL
 *   op_mode == 2: REGEXP_EXTRACT(src, pattern[, group_idx, options]) -> FLAT VARCHAR
 *                 (no match or unmatched group -> non-NULL ""; NULL src -> NULL).
 * Options subset: 'i' (ASCII case-insensitive), 'c' (case-sensitive), 's' (dotall), 'p' (no dotall).
 * Strictly fails closed with TQEX_STRING_ERR_UNSUPPORTED_OP on lookarounds, backreferences,
 * unsupported options/escapes, Unicode property classes, or patterns exceeding 128 NFA states. */
int32_t tqex_string_regexp_v1(const TqexTcrColumnView *src_col,
                              uint8_t op_mode,
                              const char *h_pattern,
                              uint32_t pattern_len,
                              const char *h_options_or_null,
                              uint32_t options_len,
                              int32_t group_idx,
                              TqexTcrColumnView *dst_out,
                              int32_t device_id);

/* Generic multi-branch VARCHAR CASE WHEN (1..32 branches):
 *   CASE WHEN conds[0] THEN thens[0] ... ELSE else_col_or_null END
 * Each conds[b] is a FLAT BOOL (or U8) column (1-row broadcast supported; NULL treated as FALSE).
 * Each thens[b] and else_col_or_null may be FLAT VARCHAR, VARCHAR_NATIVE_REF, VARCHAR_DICT_REF,
 * or 1-row scalar broadcast (row_count == 1). else_col_or_null == NULL yields NULL when unmatched. */
int32_t tqex_string_case_when_v1(const TqexTcrColumnView *conds,
                                 const TqexTcrColumnView *thens,
                                 uint32_t num_branches,
                                 const TqexTcrColumnView *else_col_or_null,
                                 uint64_t row_count,
                                 TqexTcrColumnView *dst_out,
                                 int32_t device_id);

/* Casts a FLAT signed/unsigned integer (I8/I16/I32/I64/U8/U16/U32/U64) or BOOL column
 * to a caller-allocated FLAT VARCHAR column (`dst_out->offsets`, `dst_out->lengths`,
 * `dst_out->data`, `dst_out->valid_bits`). Returns TQEX_STRING_ERR_BUFFER_TOO_SMALL with
 * exact required bytes in `dst_out->byte_count` if `dst_out->data` is NULL or too small. */
int32_t tqex_string_cast_int_to_varchar_v1(const TqexTcrColumnView *src_col,
                                           TqexTcrColumnView *dst_out,
                                           int32_t device_id);

/* A logical formatting domain is separate from the physical FLAT column dtype. */
typedef enum TqexTextDomain {
    TQEX_TEXT_INT_OR_BOOL = 0,
    TQEX_TEXT_DECIMAL = 1,       /* scaled I64 up to precision 18, I128 otherwise */
    TQEX_TEXT_HUGEINT = 2,
    TQEX_TEXT_BIASED_UHUGEINT = 3, /* I128 with the unsigned high bit flipped */
    TQEX_TEXT_UUID = 4,            /* DuckDB's sign-biased UUID representation */
    TQEX_TEXT_DATE_DAYS = 5,
    TQEX_TEXT_TIME_US = 6,
    TQEX_TEXT_TIMESTAMP_S = 7,
    TQEX_TEXT_TIMESTAMP_MS = 8,
    TQEX_TEXT_TIMESTAMP_US = 9,
    TQEX_TEXT_TIMESTAMP_NS = 10,
    TQEX_TEXT_BLOB = 11             /* raw bytes and offsets, no UTF-8 conversion */
} TqexTextDomain;

typedef struct TqexTextFormat {
    uint8_t domain;
    uint8_t precision; /* DECIMAL only, 1..38 */
    uint8_t scale;     /* DECIMAL only, 0..precision */
    uint8_t reserved;  /* must be zero */
} TqexTextFormat;

/* Format a FLAT column into FLAT VARCHAR. Caller supplies offsets[row_count+1]
 * and optional lengths[row_count], and passes NULL data with byte_count=0.
 * On success, dst_out->data owns exactly byte_count bytes allocated via
 * tqex_tcr_device_alloc_v1 (NULL for zero bytes). Release with tqex_tcr_device_free_v1.
 * The unchanged validity mask aliases the input and remains owned by the caller.
 * A buffer-too-small result reports the required byte_count without transferring ownership. */
int32_t tqex_string_cast_typed_to_varchar_v1(const TqexTcrColumnView *src_col,
                                             const TqexTextFormat *format,
                                             TqexTcrColumnView *dst_out,
                                             int32_t device_id);

/* Bounded Thompson-NFA / PikeVM GPU REGEXP_REPLACE (exact RE2 leftmost-first DuckDB 1.3.0):
 *   REGEXP_REPLACE(src, pattern, rewrite[, options]) -> FLAT VARCHAR
 * Supports the validated RE2 subset (literals, '.', [...], [^...], *, +, ?, |, ^, $,
 * \d/\w/\s/\D/\W/\S, {m,n}, non-capturing (?:...), capturing (...) with \0..\9 and \\
 * rewrite substitutions, options 'c'/'g'/'i'/'s'/'p').
 * When slice_row_count > 0, evaluates contiguous rows [slice_row_offset, slice_row_offset +
 * slice_row_count) directly from compressed StoreRef without raw Gather unpack; when
 * slice_row_count == 0, evaluates all src_col->row_count rows.
 * Allocates dst_out buffers on device (caller releases via tqex_string_free_buffer_v1).
 * Strictly fails closed with TQEX_STRING_ERR_UNSUPPORTED_OP on unsupported regex/options/rewrite. */
#define TQEX_RXREP_OUT_MODE_MAGIC 0x52584C454E315631ULL

typedef enum TqexRegexpReplaceOutMode {
    TQEX_RXREP_OUT_VARCHAR = 0,       /* Default: FLAT VARCHAR */
    TQEX_RXREP_OUT_LENGTH_UTF8 = 1,   /* 1-pass I64 UTF-8 codepoint LENGTH(REGEXP_REPLACE) */
    TQEX_RXREP_OUT_LENGTH_BYTES = 2   /* 1-pass I64 byte STRLEN(REGEXP_REPLACE) */
} TqexRegexpReplaceOutMode;

/* To request 1-pass I64 length-only output (ZERO InclusiveSum, ZERO flat VARCHAR buffer,
 * ZERO Pass-2 write), caller sets dst_out->dtype = TQEX_TCR_I64,
 * dst_out->ref_table_hash = TQEX_RXREP_OUT_MODE_MAGIC, and
 * dst_out->ref_col_idx = TQEX_RXREP_OUT_LENGTH_UTF8 or TQEX_RXREP_OUT_LENGTH_BYTES. */
int32_t tqex_string_regexp_replace_v1(const TqexTcrColumnView *src_col,
                                      const char *h_pattern,
                                      uint32_t pattern_len,
                                      const char *h_rewrite,
                                      uint32_t rewrite_len,
                                      const char *h_options_or_null,
                                      uint32_t options_len,
                                      uint64_t slice_row_offset,
                                      uint64_t slice_row_count,
                                      TqexTcrColumnView *dst_out,
                                      int32_t device_id);

/* Fused zero-intermediate string chains and direct slice transforms over FLAT,
 * VARCHAR_NATIVE_REF (LocalDict/FSST/Uncomp), and VARCHAR_DICT_REF columns. */
typedef enum TqexFusedStringChainKind {
    TQEX_STR_CHAIN_LENGTH_TRIM_WS = 1,     /* UTF-8 LENGTH(TRIM/LTRIM/RTRIM(s)) -> I64 */
    TQEX_STR_CHAIN_STRLEN_TRIM_WS = 2,     /* Byte STRLEN(TRIM/LTRIM/RTRIM(s)) -> I64 */
    TQEX_STR_CHAIN_LENGTH_TRIM_CHARS = 3,  /* UTF-8 LENGTH(TRIM(s, chars)) -> I64 */
    TQEX_STR_CHAIN_STRLEN_TRIM_CHARS = 4,  /* Byte STRLEN(TRIM(s, chars)) -> I64 */
    TQEX_STR_CHAIN_LENGTH_REPLACE = 5,     /* UTF-8 LENGTH(REPLACE(s, a, b)) -> I64 */
    TQEX_STR_CHAIN_STRLEN_REPLACE = 6,     /* Byte STRLEN(REPLACE(s, a, b)) -> I64 */
    TQEX_STR_CHAIN_LENGTH_SUBSTR = 7,      /* UTF-8 LENGTH(SUBSTR/LEFT/RIGHT(s, ...)) -> I64 */
    TQEX_STR_CHAIN_STRLEN_SUBSTR = 8,      /* Byte STRLEN(SUBSTR/LEFT/RIGHT(s, ...)) -> I64 */
    TQEX_STR_CHAIN_LENGTH_LOWER = 9,       /* UTF-8 LENGTH(LOWER(s)) -> I64 */
    TQEX_STR_CHAIN_LENGTH_UPPER = 10,      /* UTF-8 LENGTH(UPPER(s)) -> I64 */
    TQEX_STR_CHAIN_STRLEN_LOWER = 11,      /* Byte STRLEN(LOWER(s)) -> I64 */
    TQEX_STR_CHAIN_STRLEN_UPPER = 12,      /* Byte STRLEN(UPPER(s)) -> I64 */
    TQEX_STR_CHAIN_LOWER_TRIM_WS = 13,     /* LOWER(TRIM/LTRIM/RTRIM(s)) -> VARCHAR */
    TQEX_STR_CHAIN_UPPER_TRIM_WS = 14,     /* UPPER(TRIM/LTRIM/RTRIM(s)) -> VARCHAR */
    TQEX_STR_CHAIN_LOWER_TRIM_CHARS = 15,  /* LOWER(TRIM(s, chars)) -> VARCHAR */
    TQEX_STR_CHAIN_UPPER_TRIM_CHARS = 16,  /* UPPER(TRIM(s, chars)) -> VARCHAR */
    TQEX_STR_CHAIN_TRIM_CHARS_LOWER = 17,  /* TRIM(LOWER(s), chars) -> VARCHAR */
    TQEX_STR_CHAIN_TRIM_CHARS_UPPER = 18,  /* TRIM(UPPER(s), chars) -> VARCHAR */
    TQEX_STR_CHAIN_LEFT_TRIM_WS = 19,      /* LEFT(TRIM/LTRIM/RTRIM(s), k) -> VARCHAR */
    TQEX_STR_CHAIN_LEFT_TRIM_CHARS = 20,   /* LEFT(TRIM(s, chars), k) -> VARCHAR */
    TQEX_STR_CHAIN_LOWER_LIKE = 21,        /* LOWER(s) [NOT] LIKE pat -> BOOL */
    TQEX_STR_CHAIN_UPPER_LIKE = 22,        /* UPPER(s) [NOT] LIKE pat -> BOOL */
    /* Single-op slice transforms for zero-Gather contiguous chunk streaming from StoreRef: */
    TQEX_STR_CHAIN_SLICE_LOWER = 23,       /* LOWER(s[off..off+n)) -> VARCHAR */
    TQEX_STR_CHAIN_SLICE_UPPER = 24,       /* UPPER(s[off..off+n)) -> VARCHAR */
    TQEX_STR_CHAIN_SLICE_TRIM_WS = 25,     /* TRIM/LTRIM/RTRIM(s[off..off+n)) -> VARCHAR */
    TQEX_STR_CHAIN_SLICE_TRIM_CHARS = 26,  /* TRIM(s[off..off+n), chars) -> VARCHAR */
    TQEX_STR_CHAIN_SLICE_SUBSTR = 27,      /* SUBSTR/LEFT/RIGHT(s[off..off+n), ...) -> VARCHAR */
    TQEX_STR_CHAIN_SLICE_REPLACE = 28,     /* REPLACE(s[off..off+n), a, b) -> VARCHAR */
    TQEX_STR_CHAIN_SLICE_SPLIT_PART = 29,  /* SPLIT_PART(s[off..off+n), delim, idx) -> VARCHAR */
    /* 3-deep fused I64 chains: LENGTH/STRLEN(CASE(TRIM(s))) and LENGTH/STRLEN(TRIM(CASE(s))) */
    TQEX_STR_CHAIN_LENGTH_LOWER_TRIM_WS = 30,
    TQEX_STR_CHAIN_LENGTH_UPPER_TRIM_WS = 31,
    TQEX_STR_CHAIN_STRLEN_LOWER_TRIM_WS = 32,
    TQEX_STR_CHAIN_STRLEN_UPPER_TRIM_WS = 33,
    TQEX_STR_CHAIN_LENGTH_LOWER_TRIM_CHARS = 34,
    TQEX_STR_CHAIN_LENGTH_UPPER_TRIM_CHARS = 35,
    TQEX_STR_CHAIN_STRLEN_LOWER_TRIM_CHARS = 36,
    TQEX_STR_CHAIN_STRLEN_UPPER_TRIM_CHARS = 37,
    TQEX_STR_CHAIN_LENGTH_TRIM_WS_LOWER = 38,
    TQEX_STR_CHAIN_LENGTH_TRIM_WS_UPPER = 39,
    TQEX_STR_CHAIN_STRLEN_TRIM_WS_LOWER = 40,
    TQEX_STR_CHAIN_STRLEN_TRIM_WS_UPPER = 41,
    TQEX_STR_CHAIN_LENGTH_TRIM_CHARS_LOWER = 42,
    TQEX_STR_CHAIN_LENGTH_TRIM_CHARS_UPPER = 43,
    TQEX_STR_CHAIN_STRLEN_TRIM_CHARS_LOWER = 44,
    TQEX_STR_CHAIN_STRLEN_TRIM_CHARS_UPPER = 45
} TqexFusedStringChainKind;

typedef struct TqexFusedStringChainDesc {
    int32_t chain_kind;              /* TqexFusedStringChainKind */
    uint32_t trim_side_flags;        /* bit 0: trim_left, bit 1: trim_right */
    const uint8_t *arg0_bytes;       /* trim_chars, replace_from, split_delim, or LIKE pattern */
    uint32_t arg0_len;
    uint32_t _pad0;
    const uint8_t *arg1_bytes;       /* replace_to */
    uint32_t arg1_len;
    uint8_t slice_mode;              /* 0=SUBSTR, 1=LEFT, 2=RIGHT */
    uint8_t negated;                 /* For LOWER_LIKE / UPPER_LIKE: 1 if NOT LIKE */
    uint8_t collation_is_non_binary; /* Non-zero => fail closed */
    uint8_t _pad1;
    int64_t start_pos;               /* SUBSTR 1-based start, or SPLIT_PART 1-based part_idx */
    int64_t slice_len;               /* SUBSTR len (<0 to end) or LEFT/RIGHT signed n */
    uint64_t slice_row_offset;       /* Contiguous StoreRef slice start row (0 for full col) */
    uint64_t slice_row_count;        /* Contiguous StoreRef slice row count (0 => full col) */
} TqexFusedStringChainDesc;

/* Evaluates a fused zero-intermediate string chain or direct StoreRef slice transform on GPU.
 * Uses O(|dict|) dictionary pushdown for COL_VARCHAR_DICT and all-LOCAL_DICT columns.
 * Allocates dst_out buffers on device (caller releases via tqex_string_free_buffer_v1). */
int32_t tqex_string_fused_chain_v1(const TqexTcrColumnView *src_col,
                                   const TqexFusedStringChainDesc *desc,
                                   TqexTcrColumnView *dst_out,
                                   int32_t device_id);

#define TQEX_STRING_MASK_PRED_MAX_OPS 8u

/* Single predicate op entry for fused multi-predicate bitmask evaluation. */
typedef struct TqexStringOpDesc {
    int32_t op_kind; /* TqexStringOpKind: TQEX_STR_OP_EQ .. TQEX_STR_OP_LIKE_MULTI_PERCENT */
    uint32_t _pad;
    const TqexLikePatternDesc *pattern;
} TqexStringOpDesc;

/* Evaluates 1..TQEX_STRING_MASK_PRED_MAX_OPS conjunction predicates directly to an LSB-first
 * uint64_t bitmask over COL_VARCHAR_NATIVE_COMP (LocalDict/FSST/Uncomp), COL_VARCHAR_DICT,
 * or flat TQEX_TCR_VARCHAR columns without materializing byte-per-row BOOL/validity buffers.
 * - `d_in_mask_or_null`: optional active-row input bitmask; zero 64-bit words and inactive rows
 *   are skipped before decode/matching. May alias `d_out_mask` safely.
 * - `d_out_mask`: caller-allocated uint64_t[(row_count + 63) / 64] output bitmask.
 * - `intersect`: if non-zero, updates `d_out_mask[w] &= match_w`; else `d_out_mask[w] = match_w`.
 *   Trailing bits >= row_count are guaranteed zero. */
int32_t tqex_string_eval_pred_bitmask_v1(const TqexTcrColumnView *str_col,
                                         const TqexStringOpDesc *ops,
                                         uint32_t num_ops,
                                         const uint64_t *d_in_mask_or_null,
                                         uint64_t *d_out_mask,
                                         uint8_t intersect,
                                         int32_t device_id);

#ifdef __cplusplus
}
#endif

#endif /* TQEX_STRING_ENGINE_C_API_H */
