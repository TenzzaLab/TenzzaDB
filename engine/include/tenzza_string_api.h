/* SPDX-License-Identifier: Apache-2.0
 * Pure-C11 ABI for General 5-Layer GPU String Engine (S1..S5, Extended Ops & Fused Chains).
 * Host-safe header: zero vendor GPU runtime, LibTorch, or DuckDB C++ types.
 */
#ifndef TENZZA_STRING_API_H
#define TENZZA_STRING_API_H

#include "tenzza_types.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TENZZA_STRING_ABI_VERSION 1u
#define TENZZA_STRING_LIKE_MAX_SEGMENTS 16u
#define TENZZA_STRING_MASK_PRED_MAX_OPS 8u

typedef enum TenzzaStringStatus {
    TENZZA_STRING_OK = 0,
    TENZZA_STRING_ERR_INVALID_ARG = -1,
    TENZZA_STRING_ERR_UNSUPPORTED_OP = -2,
    TENZZA_STRING_ERR_NON_BINARY_COLLATION = -3,
    TENZZA_STRING_ERR_DEVICE_ALLOC = -4,
    TENZZA_STRING_ERR_KERNEL_LAUNCH = -5,
    TENZZA_STRING_ERR_BUFFER_TOO_SMALL = -6
} TenzzaStringStatus;

typedef enum TenzzaStringVariantHint {
    TENZZA_STR_VARIANT_AUTO = 0,
    TENZZA_STR_VARIANT_S1_COMPRESSED = 1,
    TENZZA_STR_VARIANT_S2_FLAT = 2,
    TENZZA_STR_VARIANT_S3_RADIX257 = 3,
    TENZZA_STR_VARIANT_S4_LEX_DICT_LUT = 4,
    TENZZA_STR_VARIANT_S5_BLOOM_TOPK = 5
} TenzzaStringVariantHint;

typedef enum TenzzaStringOpKind {
    TENZZA_STR_OP_EQ = 0,
    TENZZA_STR_OP_NEQ = 1,
    TENZZA_STR_OP_LT = 2,
    TENZZA_STR_OP_LE = 3,
    TENZZA_STR_OP_GT = 4,
    TENZZA_STR_OP_GE = 5,
    TENZZA_STR_OP_CONTAINS = 6,
    TENZZA_STR_OP_PREFIX = 7,
    TENZZA_STR_OP_SUFFIX = 8,
    TENZZA_STR_OP_LIKE_MULTI_PERCENT = 9,
    TENZZA_STR_OP_STRLEN_BYTES = 10,
    TENZZA_STR_OP_LENGTH_UTF8 = 11,
    TENZZA_STR_OP_SUBSTRING_UTF8 = 12,
    TENZZA_STR_OP_HOST_EXTRACT = 13,
    TENZZA_STR_OP_RADIX257_KEY = 14,
    TENZZA_STR_OP_PREFIX64_KEY = 15,
    TENZZA_STR_OP_HASH64 = 16,
    TENZZA_STR_OP_BLOOM_TOPK_GROUP = 17,
    TENZZA_STR_OP_LOWER_ASCII = 18,
    TENZZA_STR_OP_UPPER_ASCII = 19,
    TENZZA_STR_OP_TRIM_WS = 20,
    TENZZA_STR_OP_LTRIM_WS = 21,
    TENZZA_STR_OP_RTRIM_WS = 22,
    TENZZA_STR_OP_STRPOS = 23,
    TENZZA_STR_OP_LOWER_UTF8_BMP = 24,
    TENZZA_STR_OP_UPPER_UTF8_BMP = 25,
    TENZZA_STR_OP_TRIM_CHARS = 26,
    TENZZA_STR_OP_LTRIM_CHARS = 27,
    TENZZA_STR_OP_RTRIM_CHARS = 28,
    TENZZA_STR_OP_LEFT_UTF8 = 29,
    TENZZA_STR_OP_RIGHT_UTF8 = 30,
    TENZZA_STR_OP_CONCAT = 31,
    TENZZA_STR_OP_REPLACE = 32,
    TENZZA_STR_OP_REVERSE = 33
} TenzzaStringOpKind;

/* Dynamic multi-column / variable-arg modes dispatched through tenzza_string_concat(mode).
 * When sep_is_null != 0, the final entry in inputs[num_inputs - 1] carries an optional
 * row filter bitmask (d_valid_bits); masked-out rows are skipped and emit NULL. */
typedef enum TenzzaStringDynamicMode {
    TENZZA_STR_DYN_CONTAINS_2COL = 10,      /* (hay, needle) -> BOOL */
    TENZZA_STR_DYN_STRPOS_2COL = 11,        /* (hay, needle) -> I64 (1-based UTF-8 codepoint) */
    TENZZA_STR_DYN_PREFIX_2COL = 12,        /* (hay, needle) -> BOOL */
    TENZZA_STR_DYN_SUFFIX_2COL = 13,        /* (hay, needle) -> BOOL */
    TENZZA_STR_DYN_SUBSTRING_UTF8 = 14,     /* (str, start[, len]) -> VARCHAR */
    TENZZA_STR_DYN_LEFT_UTF8 = 15,          /* (str, n) -> VARCHAR */
    TENZZA_STR_DYN_RIGHT_UTF8 = 16,         /* (str, n) -> VARCHAR */
    TENZZA_STR_DYN_REVERSE = 17,            /* (str) -> VARCHAR (UTF-8 aware) */
    TENZZA_STR_DYN_REPEAT = 18,             /* (str, count) -> VARCHAR */
    TENZZA_STR_DYN_REVERSE_UNSUP_MASK = 19, /* (str) -> BOOL (1 iff row needs CPU reverse) */
    TENZZA_STR_DYN_LIKE_2COL = 20,          /* (hay, pat[, esc]) -> BOOL (SQL LIKE) */
    TENZZA_STR_DYN_NOT_LIKE_2COL = 21,      /* (hay, pat[, esc]) -> BOOL (SQL NOT LIKE) */
    TENZZA_STR_DYN_ILIKE_2COL = 22,         /* (hay, pat[, esc]) -> BOOL (ASCII ILIKE) */
    TENZZA_STR_DYN_NOT_ILIKE_2COL = 23,     /* (hay, pat[, esc]) -> BOOL (ASCII NOT ILIKE) */
    TENZZA_STR_DYN_SPLIT_PART = 24,         /* (str, delim, idx) -> VARCHAR (sep_len=1: coalesce) */
    TENZZA_STR_DYN_REPLACE = 25,            /* (str, from, to) -> VARCHAR */
    TENZZA_STR_DYN_TRIM = 26,               /* (str[, chars]) -> VARCHAR */
    TENZZA_STR_DYN_LTRIM = 27,              /* (str[, chars]) -> VARCHAR */
    TENZZA_STR_DYN_RTRIM = 28,              /* (str[, chars]) -> VARCHAR */
    TENZZA_STR_DYN_LPAD = 29,               /* (str, len, pad) -> VARCHAR */
    TENZZA_STR_DYN_RPAD = 30,               /* (str, len, pad) -> VARCHAR */
    TENZZA_STR_DYN_TRANSLATE = 31,          /* (str, from, to) -> VARCHAR */
    TENZZA_STR_DYN_ASCII = 32,              /* (str) -> I32 (DuckDB ascii) */
    TENZZA_STR_DYN_UNICODE = 33,            /* (str) -> I32 (DuckDB unicode) */
    TENZZA_STR_DYN_CHR = 34,                /* (codepoint) -> VARCHAR */
    TENZZA_STR_DYN_MD5 = 35,                /* (str) -> VARCHAR (32-byte lowercase hex) */
    TENZZA_STR_DYN_HASH_STR = 36,           /* (str) -> U64 (DuckDB HashBytes) */
    TENZZA_STR_DYN_MATH_UNARY_F64 = 37,     /* (f64) -> F64 (sep_len selects math op) */
    TENZZA_STR_DYN_MATH_BINARY_F64 = 38,    /* (f64, f64) -> F64 (sep_len selects math op) */
    TENZZA_STR_DYN_INTERVAL_EPOCH = 39,     /* (interval I128) -> F64/I64 (sep_len=1..4) */
    TENZZA_STR_DYN_TS_DIFF_INTERVAL = 40,   /* (delta_us I64) -> interval I128 */
    TENZZA_STR_DYN_LENGTH_GRAPHEME = 41,    /* (str) -> I64 (Unicode grapheme count) */
    TENZZA_STR_DYN_LEFT_GRAPHEME = 42,      /* (str, n) -> VARCHAR */
    TENZZA_STR_DYN_RIGHT_GRAPHEME = 43,     /* (str, n) -> VARCHAR */
    TENZZA_STR_DYN_SUBSTRING_GRAPHEME = 44, /* (str, start[, len]) -> VARCHAR */
    TENZZA_STR_DYN_DECOMPRESS_STRING = 45,  /* (U8/U16/U32/U64/I128) -> VARCHAR */
    TENZZA_STR_DYN_SPLIT_LENGTH = 46,       /* (str, delim) -> I64 */
    TENZZA_STR_DYN_SPLIT_CONTAINS = 47,     /* (str, delim, needle) -> BOOL */
    TENZZA_STR_DYN_SPLIT_EXTRACT = 48,      /* (str, delim, idx) -> VARCHAR (NULL on OOB) */
    TENZZA_STR_DYN_HASH_MULTI = 49,         /* (arg0..argK) -> U64 (DuckDB Hash + CombineHash) */
    TENZZA_STR_DYN_SHA256 = 50,             /* (str|blob) -> VARCHAR (64-char hex) */
    TENZZA_STR_DYN_MD5_NUMBER = 51,         /* (str|blob) -> I128/U64 (sep_len: 0=full,1=lo,2=hi) */
    TENZZA_STR_DYN_HEX = 52,                /* (str|blob|int) -> VARCHAR (sep_len: 0=bytes,1=int) */
    TENZZA_STR_DYN_UNHEX = 53,              /* (str) -> BLOB(VARCHAR) */
    TENZZA_STR_DYN_BASE64_ENC = 54,         /* (blob) -> VARCHAR */
    TENZZA_STR_DYN_BASE64_DEC = 55,         /* (str) -> BLOB(VARCHAR) */
    TENZZA_STR_DYN_BIN = 56,                /* (int) -> VARCHAR */
    TENZZA_STR_DYN_URL_ENCODE = 57,         /* (str) -> VARCHAR */
    TENZZA_STR_DYN_URL_DECODE = 58,         /* (str) -> VARCHAR */
    TENZZA_STR_DYN_DECODE_UTF8 = 59,        /* (blob) -> VARCHAR (UTF-8 validated) */
    TENZZA_STR_DYN_GLOB = 60,               /* (str, pat) -> BOOL (sep_len=1: negated) */
    TENZZA_STR_DYN_PARSE_PATH = 61,         /* (str) -> VARCHAR (sep_len: 0=dir,1=dirpath,2=file) */
    TENZZA_STR_DYN_STRIP_ACCENTS = 62,      /* (str) -> VARCHAR */
    TENZZA_STR_DYN_STRPTIME = 63,           /* (str) -> I64 (h_sep=fmt, sep_len=len) */
    TENZZA_STR_DYN_CONCAT_WS_DYN = 64,      /* (sep, arg0..argK) -> VARCHAR */
    TENZZA_STR_DYN_MATH_EXT = 65,           /* extended numeric/temporal ops (sep_len=subop) */
    TENZZA_STR_DYN_GREATEST_LEAST_STR = 66, /* (arg0..argK) -> VARCHAR (sep_len: 0=max,1=min) */
    TENZZA_STR_DYN_ARRAY_SLICE_STR = 67,    /* (str, begin, end) -> VARCHAR/BLOB (UTF-8 slice) */
    TENZZA_STR_DYN_ARRAY_EXTRACT_STR = 68,  /* (str, idx) -> VARCHAR (1-based UTF-8 char) */
    TENZZA_STR_DYN_SPLIT_POSITION = 69,     /* (str, delim, needle) -> I64 (1-based or NULL) */
    TENZZA_STR_DYN_PARSE_PATH_LIST_OP = 70, /* (str[, idx]) -> I64 len or VARCHAR extract/first/last */
    TENZZA_STR_DYN_REGEXP_ESCAPE = 71,      /* (str) -> VARCHAR (RE2 QuoteMeta) */
    TENZZA_STR_DYN_REGEXP_UNICODE = 72,     /* UTF-8-aware PikeVM regex ops & extract_all/split_regex */
    TENZZA_STR_DYN_TO_BASE = 73,            /* (i64, radix[, min_len]) -> VARCHAR */
    TENZZA_STR_DYN_SHA1 = 74,               /* (str|blob) -> VARCHAR (40-char lowercase hex) */
    TENZZA_STR_DYN_UNBIN = 75,              /* (str) -> BLOB (FromBinaryOperator) */
    TENZZA_STR_DYN_SIMILARITY = 76,         /* (s1, s2[, cutoff]) -> I64/F64 (hamming/jaccard/jaro) */
    TENZZA_STR_DYN_PRINTF_FMT = 77,         /* (arg) -> VARCHAR (formatted printf/format specifier) */
    TENZZA_STR_DYN_TEMPORAL_EXT = 78,       /* age/make_time/ts_ns/tstz/time&ts_res extract&diff/iv */
    TENZZA_STR_DYN_CAST_EXT = 79            /* iv->str, str->time/uuid/blob/u128/ts, u128, dec%, i128 */
} TenzzaStringDynamicMode;

/* Multi-% ordered LIKE pattern with optional '_' single-byte wildcard masks per segment. */
typedef struct TenzzaLikePatternDesc {
    const uint8_t *pattern_bytes;
    uint32_t total_pattern_bytes;
    uint32_t num_segments;
    uint32_t seg_offsets[TENZZA_STRING_LIKE_MAX_SEGMENTS];
    uint32_t seg_lengths[TENZZA_STRING_LIKE_MAX_SEGMENTS];
    const uint8_t *wildcard_mask;
    uint8_t anchored_start;
    uint8_t anchored_end;
    uint8_t negated;
    uint8_t collation_is_non_binary; /* non-zero = fail closed */
    uint8_t case_insensitive;        /* 1 = ASCII case-insensitive ILIKE / NOT ILIKE */
    uint8_t _pad[3];
} TenzzaLikePatternDesc;

typedef struct TenzzaStringSliceDesc {
    int64_t start_pos;               /* 1-indexed SQL start */
    int64_t slice_len;               /* SUBSTRING: <0 to end; LEFT/RIGHT_UTF8: signed count n */
    uint8_t is_utf8;                 /* 1 = UTF-8 codepoints, 0 = raw byte offsets */
    uint8_t collation_is_non_binary; /* non-zero = fail closed */
    uint8_t _pad[6];
} TenzzaStringSliceDesc;

#define TENZZA_CAPTURE_FLAG_STOP_SET_IN_PREFIX3 1u
#define TENZZA_CAPTURE_FLAG_DELIM_OPTIONAL      2u

typedef struct TenzzaDelimitedCaptureSpec {
    uint8_t num_prefixes;      /* 1..4 (1..3 when STOP_SET_IN_PREFIX3 set) */
    uint8_t prefix_lens[4];    /* each 0..32 (slot 3 = stop_set_len when flag set) */
    uint8_t prefixes[4][32];
    uint8_t opt_prefix_len;    /* 0..16 */
    uint8_t opt_prefix[16];
    uint8_t stop_char;         /* ASCII 0x01..0x7F, != '\n' */
    uint8_t flags;             /* bitmask of TENZZA_CAPTURE_FLAG_* */
} TenzzaDelimitedCaptureSpec;

typedef struct TenzzaStringBloomTopKResult {
    uint32_t *h_winner_row_ids;
    uint64_t *h_winner_counts;
    uint32_t capacity;
    uint32_t out_count;
    uint32_t limit_k;
    uint32_t offset_m;
} TenzzaStringBloomTopKResult;

#define TENZZA_LD_AGG_FLAG_SUM_LEN_UTF8     1u
#define TENZZA_LD_AGG_FLAG_SUM_LEN_BYTES    2u
#define TENZZA_LD_AGG_FLAG_MIN_SRC          4u
#define TENZZA_LD_AGG_FLAG_MAX_SRC          8u
#define TENZZA_LD_AGG_FLAG_FILTER_NEQ_EMPTY 16u

typedef struct TenzzaLocalDictSliceAggSpec {
    int32_t xform_op_kind;    /* HOST_EXTRACT, SUBSTRING_UTF8, TRIM_WS, LTRIM_WS, RTRIM_WS */
    uint32_t agg_flags;       /* bitmask of TENZZA_LD_AGG_FLAG_* */
    uint64_t min_group_count; /* optional HAVING COUNT(*) >= min_group_count */
    const TenzzaDelimitedCaptureSpec *capture_or_null;
    const TenzzaStringSliceDesc *slice_or_null;
    int32_t pred_op_kind;     /* optional extra S1 predicate (-1 = none) */
    uint32_t _pad;
    const TenzzaLikePatternDesc *pred_pattern_or_null;
    uint8_t collation_is_non_binary;
    uint8_t _pad2[7];
} TenzzaLocalDictSliceAggSpec;

typedef enum TenzzaStringReplaceMode {
    TENZZA_REPLACE_ALL = 0,
    TENZZA_SPLIT_PART = 1,
    TENZZA_REPLACE_LITERAL_FIRST = 2,
    TENZZA_REPLACE_LITERAL_GLOBAL = 3,
    TENZZA_REPLACE_LITERAL_PREFIX = 4,
    TENZZA_REPLACE_LITERAL_SUFFIX = 5,
    TENZZA_REPLACE_LITERAL_WHOLE = 6
} TenzzaStringReplaceMode;

typedef enum TenzzaTextDomain {
    TENZZA_TEXT_INT_OR_BOOL = 0,
    TENZZA_TEXT_DECIMAL = 1,
    TENZZA_TEXT_HUGEINT = 2,
    TENZZA_TEXT_BIASED_UHUGEINT = 3,
    TENZZA_TEXT_UUID = 4,
    TENZZA_TEXT_DATE_DAYS = 5,
    TENZZA_TEXT_TIME_US = 6,
    TENZZA_TEXT_TIMESTAMP_S = 7,
    TENZZA_TEXT_TIMESTAMP_MS = 8,
    TENZZA_TEXT_TIMESTAMP_US = 9,
    TENZZA_TEXT_TIMESTAMP_NS = 10,
    TENZZA_TEXT_BLOB = 11,
    TENZZA_TEXT_FLOAT32 = 12,
    TENZZA_TEXT_FLOAT64 = 13,
    TENZZA_TEXT_TIMESTAMPTZ_US = 14
} TenzzaTextDomain;

typedef struct TenzzaTextFormat {
    uint8_t domain;    /* TenzzaTextDomain */
    uint8_t precision; /* DECIMAL only, 1..38 */
    uint8_t scale;     /* DECIMAL only, 0..precision */
    uint8_t reserved;  /* must be zero */
} TenzzaTextFormat;

#define TENZZA_RXREP_OUT_MODE_MAGIC 0x52584C454E315631ULL

typedef enum TenzzaRegexpReplaceOutMode {
    TENZZA_RXREP_OUT_VARCHAR = 0,
    TENZZA_RXREP_OUT_LENGTH_UTF8 = 1,
    TENZZA_RXREP_OUT_LENGTH_BYTES = 2
} TenzzaRegexpReplaceOutMode;

typedef enum TenzzaFusedStringChainKind {
    TENZZA_STR_CHAIN_LENGTH_TRIM_WS = 1,
    TENZZA_STR_CHAIN_STRLEN_TRIM_WS = 2,
    TENZZA_STR_CHAIN_LENGTH_TRIM_CHARS = 3,
    TENZZA_STR_CHAIN_STRLEN_TRIM_CHARS = 4,
    TENZZA_STR_CHAIN_LENGTH_REPLACE = 5,
    TENZZA_STR_CHAIN_STRLEN_REPLACE = 6,
    TENZZA_STR_CHAIN_LENGTH_SUBSTR = 7,
    TENZZA_STR_CHAIN_STRLEN_SUBSTR = 8,
    TENZZA_STR_CHAIN_LENGTH_LOWER = 9,
    TENZZA_STR_CHAIN_LENGTH_UPPER = 10,
    TENZZA_STR_CHAIN_STRLEN_LOWER = 11,
    TENZZA_STR_CHAIN_STRLEN_UPPER = 12,
    TENZZA_STR_CHAIN_LOWER_TRIM_WS = 13,
    TENZZA_STR_CHAIN_UPPER_TRIM_WS = 14,
    TENZZA_STR_CHAIN_LOWER_TRIM_CHARS = 15,
    TENZZA_STR_CHAIN_UPPER_TRIM_CHARS = 16,
    TENZZA_STR_CHAIN_TRIM_CHARS_LOWER = 17,
    TENZZA_STR_CHAIN_TRIM_CHARS_UPPER = 18,
    TENZZA_STR_CHAIN_LEFT_TRIM_WS = 19,
    TENZZA_STR_CHAIN_LEFT_TRIM_CHARS = 20,
    TENZZA_STR_CHAIN_LOWER_LIKE = 21,
    TENZZA_STR_CHAIN_UPPER_LIKE = 22,
    TENZZA_STR_CHAIN_SLICE_LOWER = 23,
    TENZZA_STR_CHAIN_SLICE_UPPER = 24,
    TENZZA_STR_CHAIN_SLICE_TRIM_WS = 25,
    TENZZA_STR_CHAIN_SLICE_TRIM_CHARS = 26,
    TENZZA_STR_CHAIN_SLICE_SUBSTR = 27,
    TENZZA_STR_CHAIN_SLICE_REPLACE = 28,
    TENZZA_STR_CHAIN_SLICE_SPLIT_PART = 29,
    TENZZA_STR_CHAIN_LENGTH_LOWER_TRIM_WS = 30,
    TENZZA_STR_CHAIN_LENGTH_UPPER_TRIM_WS = 31,
    TENZZA_STR_CHAIN_STRLEN_LOWER_TRIM_WS = 32,
    TENZZA_STR_CHAIN_STRLEN_UPPER_TRIM_WS = 33,
    TENZZA_STR_CHAIN_LENGTH_LOWER_TRIM_CHARS = 34,
    TENZZA_STR_CHAIN_LENGTH_UPPER_TRIM_CHARS = 35,
    TENZZA_STR_CHAIN_STRLEN_LOWER_TRIM_CHARS = 36,
    TENZZA_STR_CHAIN_STRLEN_UPPER_TRIM_CHARS = 37,
    TENZZA_STR_CHAIN_LENGTH_TRIM_WS_LOWER = 38,
    TENZZA_STR_CHAIN_LENGTH_TRIM_WS_UPPER = 39,
    TENZZA_STR_CHAIN_STRLEN_TRIM_WS_LOWER = 40,
    TENZZA_STR_CHAIN_STRLEN_TRIM_WS_UPPER = 41,
    TENZZA_STR_CHAIN_LENGTH_TRIM_CHARS_LOWER = 42,
    TENZZA_STR_CHAIN_LENGTH_TRIM_CHARS_UPPER = 43,
    TENZZA_STR_CHAIN_STRLEN_TRIM_CHARS_LOWER = 44,
    TENZZA_STR_CHAIN_STRLEN_TRIM_CHARS_UPPER = 45,
    TENZZA_STR_CHAIN_TRIM_EQ = 46,
    TENZZA_STR_CHAIN_SLICE_EQ = 47,
    TENZZA_STR_CHAIN_SPLIT_PART_EQ = 48,
    TENZZA_STR_CHAIN_REPLACE_MATCH = 49
} TenzzaFusedStringChainKind;

typedef struct TenzzaFusedStringChainDesc {
    int32_t chain_kind;              /* TenzzaFusedStringChainKind */
    uint32_t trim_side_flags;        /* bit 0: trim_left, bit 1: trim_right */
    const uint8_t *arg0_bytes;
    uint32_t arg0_len;
    uint32_t _pad0;
    const uint8_t *arg1_bytes;
    uint32_t arg1_len;
    uint8_t slice_mode;              /* 0=SUBSTR, 1=LEFT, 2=RIGHT */
    uint8_t negated;
    uint8_t collation_is_non_binary;
    uint8_t _pad1;
    int64_t start_pos;
    int64_t slice_len;
    uint64_t slice_row_offset;
    uint64_t slice_row_count;
} TenzzaFusedStringChainDesc;

typedef struct TenzzaStringOpDesc {
    int32_t op_kind; /* TenzzaStringOpKind: TENZZA_STR_OP_EQ .. LIKE_MULTI_PERCENT */
    uint32_t _pad;
    const TenzzaLikePatternDesc *pattern;
} TenzzaStringOpDesc;

/* Returns TENZZA_STRING_ABI_VERSION (1). */
uint32_t tenzza_string_abi_version(void);

/* S1: Compressed LocalDict / FSST / flat evaluation. */
int32_t tenzza_string_eval_compressed(const TenzzaColumnView *str_col,
                                      int32_t op_kind,
                                      const TenzzaLikePatternDesc *pattern_or_null,
                                      const TenzzaStringSliceDesc *slice_or_null,
                                      TenzzaColumnView *dst_out,
                                      int32_t device_id);

int32_t tenzza_string_eval_compressed_capture(const TenzzaColumnView *str_col,
                                              int32_t op_kind,
                                              const TenzzaLikePatternDesc *pattern_or_null,
                                              const TenzzaStringSliceDesc *slice_or_null,
                                              const TenzzaDelimitedCaptureSpec *capture_spec,
                                              TenzzaColumnView *dst_out,
                                              int32_t device_id);

/* S2: Contiguous flat byte-stream ops. */
int32_t tenzza_string_eval_flat(const TenzzaColumnView *str_col,
                                int32_t op_kind,
                                const TenzzaLikePatternDesc *pattern_or_null,
                                const TenzzaStringSliceDesc *slice_or_null,
                                TenzzaColumnView *dst_out,
                                int32_t device_id);

int32_t tenzza_string_eval_flat_capture(const TenzzaColumnView *str_col,
                                        int32_t op_kind,
                                        const TenzzaLikePatternDesc *pattern_or_null,
                                        const TenzzaStringSliceDesc *slice_or_null,
                                        const TenzzaDelimitedCaptureSpec *capture_spec,
                                        TenzzaColumnView *dst_out,
                                        int32_t device_id);

/* S3: Base-257 7-byte exact radix key & 8-byte big-endian Prefix64 sentinel + exact tie compare. */
int32_t tenzza_string_radix257_keys(const TenzzaColumnView *str_col,
                                    uint8_t collation_is_non_binary,
                                    uint64_t *d_radix257_out,
                                    uint64_t *d_prefix64_out_or_null,
                                    uint8_t *h_all_exact_7byte_out,
                                    int32_t device_id);

int32_t tenzza_string_radix257_compare(const TenzzaColumnView *str_col,
                                       const uint32_t *d_row_ids_a,
                                       const uint32_t *d_row_ids_b,
                                       uint64_t pair_count,
                                       uint8_t collation_is_non_binary,
                                       int8_t *d_cmp_out,
                                       int32_t device_id);

/* S4: Exact-lex dictionary codes + LUT evaluation. */
int32_t tenzza_string_lex_dict_eval(const uint32_t *d_row_codes,
                                    uint64_t row_count,
                                    const TenzzaColumnView *dict_strings,
                                    int32_t op_kind,
                                    const TenzzaLikePatternDesc *pattern_or_null,
                                    const TenzzaStringSliceDesc *slice_or_null,
                                    TenzzaColumnView *dst_out,
                                    int32_t device_id);

int32_t tenzza_string_lex_dict_eval_capture(const uint32_t *d_row_codes,
                                            uint64_t row_count,
                                            const TenzzaColumnView *dict_strings,
                                            int32_t op_kind,
                                            const TenzzaLikePatternDesc *pattern_or_null,
                                            const TenzzaStringSliceDesc *slice_or_null,
                                            const TenzzaDelimitedCaptureSpec *capture_spec,
                                            TenzzaColumnView *dst_out,
                                            int32_t device_id);

/* S5: 2-level L2 Blocked Bloom Top-K + exact hash verification + late LIMIT+OFFSET RowID emit. */
int32_t tenzza_string_bloom_topk(const TenzzaColumnView *str_col,
                                 const uint64_t *d_filter_bitmask_or_null,
                                 uint8_t collation_is_non_binary,
                                 TenzzaStringBloomTopKResult *result_inout,
                                 int32_t device_id);

/* S1 fast weighted COUNT(*) over an all-LOCAL_DICT VARCHAR_NATIVE_REF column. */
int32_t tenzza_string_local_dict_count_pred(const TenzzaColumnView *str_col,
                                            int32_t op_kind,
                                            const TenzzaLikePatternDesc *pattern_or_null,
                                            uint64_t *h_count_out,
                                            int32_t device_id);

/* Single-pass zero-copy weighted grouped agg over all-LOCAL_DICT slice transform. */
int32_t tenzza_string_local_dict_slice_group_agg(const TenzzaColumnView *str_col,
                                                 const TenzzaLocalDictSliceAggSpec *spec,
                                                 uint64_t *h_out_num_groups,
                                                 TenzzaColumnView *out_key_col,
                                                 uint64_t **d_out_counts_u64,
                                                 uint64_t **d_out_sum_len_u64_or_null,
                                                 TenzzaColumnView *out_min_col_or_null,
                                                 TenzzaColumnView *out_max_col_or_null,
                                                 int32_t device_id);

/* Extended GPU String Operators (caller frees output buffers via tenzza_device_free). */
int32_t tenzza_string_concat(const TenzzaColumnView *inputs,
                             uint32_t num_inputs,
                             uint8_t mode,
                             const char *h_sep_or_null,
                             uint32_t sep_len,
                             uint8_t sep_is_null,
                             TenzzaColumnView *dst_out,
                             int32_t device_id);

int32_t tenzza_string_replace_split(const TenzzaColumnView *src_col,
                                    uint8_t op_mode,
                                    const char *h_arg1,
                                    uint32_t arg1_len,
                                    const char *h_arg2_or_null,
                                    uint32_t arg2_len,
                                    int64_t split_part_index,
                                    TenzzaColumnView *dst_out,
                                    int32_t device_id);

int32_t tenzza_string_regexp(const TenzzaColumnView *src_col,
                             uint8_t op_mode,
                             const char *h_pattern,
                             uint32_t pattern_len,
                             const char *h_options_or_null,
                             uint32_t options_len,
                             int32_t group_idx,
                             TenzzaColumnView *dst_out,
                             int32_t device_id);

int32_t tenzza_string_case_when(const TenzzaColumnView *conds,
                                const TenzzaColumnView *thens,
                                uint32_t num_branches,
                                const TenzzaColumnView *else_col_or_null,
                                uint64_t row_count,
                                TenzzaColumnView *dst_out,
                                int32_t device_id);

int32_t tenzza_string_cast_int_to_varchar(const TenzzaColumnView *src_col,
                                          TenzzaColumnView *dst_out,
                                          int32_t device_id);

int32_t tenzza_string_cast_typed_to_varchar(const TenzzaColumnView *src_col,
                                            const TenzzaTextFormat *format,
                                            TenzzaColumnView *dst_out,
                                            int32_t device_id);

int32_t tenzza_string_regexp_replace(const TenzzaColumnView *src_col,
                                     const char *h_pattern,
                                     uint32_t pattern_len,
                                     const char *h_rewrite,
                                     uint32_t rewrite_len,
                                     const char *h_options_or_null,
                                     uint32_t options_len,
                                     uint64_t slice_row_offset,
                                     uint64_t slice_row_count,
                                     TenzzaColumnView *dst_out,
                                     int32_t device_id);

int32_t tenzza_string_fused_chain(const TenzzaColumnView *src_col,
                                  const TenzzaFusedStringChainDesc *desc,
                                  TenzzaColumnView *dst_out,
                                  int32_t device_id);

int32_t tenzza_string_eval_pred_bitmask(const TenzzaColumnView *str_col,
                                        const TenzzaStringOpDesc *ops,
                                        uint32_t num_ops,
                                        const uint64_t *d_in_mask_or_null,
                                        uint64_t *d_out_mask,
                                        uint8_t intersect,
                                        int32_t device_id);

/* --- M4 Tier-1 General String & Unified NFA Regex C ABI --- */

typedef enum TenzzaRegexNfaMode {
    TENZZA_REGEX_NFA_MATCHES = 0,
    TENZZA_REGEX_NFA_FULL_MATCH = 1,
    TENZZA_REGEX_NFA_EXTRACT = 2,
    TENZZA_REGEX_NFA_REPLACE = 3
} TenzzaRegexNfaMode;

typedef struct TenzzaRegexNfaSpec {
    uint8_t op_mode;            /* TenzzaRegexNfaMode */
    uint8_t global_replace;     /* 1 = replace all non-overlapping matches ('g') */
    uint8_t case_insensitive;   /* 1 = ASCII/basic case-insensitive ('i') */
    uint8_t dot_matches_nl;     /* 1 = '.' matches '\n' ('s') */
    uint8_t multiline;          /* 1 = '^'/'$' match line boundaries ('m') */
    uint8_t _pad0[3];
    int32_t extract_group_idx;  /* 0..9 capture group for TENZZA_REGEX_NFA_EXTRACT */
    uint32_t pattern_len;
    const char *h_pattern;
    const char *h_rewrite_or_null;
    uint32_t rewrite_len;
    uint32_t options_len;
    const char *h_options_or_null;
} TenzzaRegexNfaSpec;

/* Full 2-pass variable-length Unicode UPPER (to_upper=1) / LOWER (to_upper=0) on GPU.
 * Pass 1 computes exact UTF-8 byte lengths + prefix sum; Pass 2 writes exact expanded UTF-8. */
int32_t tenzza_string_unicode_case_2pass(const TenzzaColumnView *src_col,
                                         uint8_t to_upper,
                                         TenzzaColumnView *dst_out,
                                         int32_t device_id);

/* Host validator for unified GPU PikeVM / Thompson NFA regex compiler.
 * Returns TENZZA_STRING_OK iff pattern & rewrite compile cleanly to bounded GPU NFA bytecode. */
int32_t tenzza_string_regex_nfa_validate(const char *h_pattern,
                                         uint32_t pattern_len,
                                         const char *h_rewrite_or_null,
                                         uint32_t rewrite_len,
                                         const char *h_options_or_null,
                                         uint32_t options_len,
                                         uint8_t op_mode,
                                         int32_t group_idx);

/* Unified GPU NFA regex engine with literal SWAR prefilter and Save capture slots (\0..\9).
 * Caller frees allocated output device buffers via tenzza_device_free. */
int32_t tenzza_string_regex_nfa_eval(const TenzzaColumnView *src_col,
                                     const TenzzaRegexNfaSpec *spec,
                                     TenzzaColumnView *dst_out,
                                     int32_t device_id);

/* --- M5 Order-Preserving 15-Byte ShortStrKey128 Inline Packing C ABI --- */

/* Packs VARCHAR column rows (all non-NULL lengths <= 15 bytes) into order-preserving
 * 128-bit keys (d_out_hi[i], d_out_lo[i]): big-endian 15 bytes zero-padded in hi[63:0]
 * and lo[63:8], with byte length (0..15) in lo[7:0] (0xFFFFFFFFFFFFFFFF / 0xFF for NULL).
 * Sets *h_all_short_out = 1 if every active non-NULL string fit in <= 15 bytes, else 0. */
int32_t tenzza_string_pack_short_key128(const TenzzaColumnView *str_col,
                                        const uint64_t *d_filter_bits_or_null,
                                        uint64_t *d_out_hi,
                                        uint64_t *d_out_lo,
                                        uint8_t *h_all_short_out,
                                        int32_t device_id);

#ifdef __cplusplus
}
#endif

#endif /* TENZZA_STRING_API_H */
