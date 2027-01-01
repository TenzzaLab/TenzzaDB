/* SPDX-License-Identifier: Apache-2.0
 * Pure-C11 ABI for Multi-Tier GPU Expression Engine (E0..E4, 87 Opcodes).
 * Compact <2 KB constant/shared-memory program descriptor, INT128/DECIMAL(38,s),
 * VARCHAR slices, IN-list, STRFTIME, TRY_CAST, and atomic overflow reporting.
 * Host-safe header: zero vendor GPU runtime, LibTorch, or DuckDB C++ types.
 */
#ifndef TENZZA_EXPR_API_H
#define TENZZA_EXPR_API_H

#include "tenzza_types.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TENZZA_EXPR_ABI_VERSION 1u
#define TENZZA_EXPR_OPCODE_COUNT 87u
#define TENZZA_EXPR_FLAG_USES_INT128             (1u << 0)
#define TENZZA_EXPR_FLAG_PRODUCES_VARCHAR        (1u << 1)
#define TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS (1u << 2)
#define TENZZA_EXPR_MAX_PROGRAM_BYTES 2048u
#define TENZZA_EXPR_MAX_INSTRUCTIONS 64u
#define TENZZA_EXPR_MAX_REGISTERS 16u
#define TENZZA_EXPR_MAX_CONST_STRINGS 16u
#define TENZZA_EXPR_CONST_STRING_POOL_BYTES 256u

typedef enum TenzzaExprStatus {
    TENZZA_EXPR_OK = 0,
    TENZZA_EXPR_ERR_INVALID_ARG = -1,
    TENZZA_EXPR_ERR_UNSUPPORTED = -2,
    TENZZA_EXPR_ERR_DEVICE_ALLOC = -3,
    TENZZA_EXPR_ERR_KERNEL_LAUNCH = -4,
    TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE = -5,
    TENZZA_EXPR_ERR_PROGRAM_TOO_LARGE = -6,
    TENZZA_EXPR_ERR_NON_BINARY_COLLATION = -7,
    TENZZA_EXPR_ERR_BUFFER_TOO_SMALL = -8
} TenzzaExprStatus;

typedef enum TenzzaExprVariantHint {
    TENZZA_EXPR_VARIANT_AUTO = 0,
    TENZZA_EXPR_VARIANT_E1_LIFT = 1,
    TENZZA_EXPR_VARIANT_E2_TILELANG_AOT = 2,
    TENZZA_EXPR_VARIANT_E3_BYTECODE_VM = 3,
    TENZZA_EXPR_VARIANT_E4_MICROTILE = 4,
    TENZZA_EXPR_VARIANT_E5_JIT = 5
} TenzzaExprVariantHint;

typedef enum TenzzaExprOp {
    TENZZA_EOP_COLUMN = 1,
    TENZZA_EOP_CONSTANT = 2,
    TENZZA_EOP_ADD = 3,
    TENZZA_EOP_SUBTRACT = 4,
    TENZZA_EOP_MULTIPLY = 5,
    TENZZA_EOP_DIVIDE = 6,
    TENZZA_EOP_EQUAL = 7,
    TENZZA_EOP_NOT_EQUAL = 8,
    TENZZA_EOP_LESS_THAN = 9,
    TENZZA_EOP_LESS_THAN_OR_EQUAL = 10,
    TENZZA_EOP_GREATER_THAN = 11,
    TENZZA_EOP_GREATER_THAN_OR_EQUAL = 12,
    TENZZA_EOP_AND = 13,
    TENZZA_EOP_OR = 14,
    TENZZA_EOP_NOT = 15,
    TENZZA_EOP_CAST = 16,
    TENZZA_EOP_CASE_WHEN = 17,
    TENZZA_EOP_EXTRACT_YEAR = 18,
    TENZZA_EOP_DATE_TRUNC_MINUTE = 19,
    TENZZA_EOP_EXTRACT_MINUTE = 20,
    TENZZA_EOP_DECIMAL_ADD = 21,
    TENZZA_EOP_DECIMAL_SUBTRACT = 22,
    TENZZA_EOP_DECIMAL_MULTIPLY = 23,
    TENZZA_EOP_REFERENCE = 24,
    TENZZA_EOP_COALESCE = 25,
    TENZZA_EOP_NULLIF = 26,
    TENZZA_EOP_INT_DIV = 27,
    TENZZA_EOP_MOD = 28,
    TENZZA_EOP_DECIMAL128_ADD = 29,
    TENZZA_EOP_DECIMAL128_SUB = 30,
    TENZZA_EOP_DECIMAL128_MUL = 31,
    TENZZA_EOP_STRING_SLICE_LIT = 32,
    TENZZA_EOP_STRING_PRED_REF = 33,
    TENZZA_EOP_STRING_SUBSTR = 34,
    TENZZA_EOP_IS_NULL = 35,
    TENZZA_EOP_IS_NOT_NULL = 36,
    TENZZA_EOP_NEG = 37,
    TENZZA_EOP_ABS = 38,
    TENZZA_EOP_DATE_TRUNC_SECOND = 39,
    TENZZA_EOP_DATE_TRUNC_HOUR = 40,
    TENZZA_EOP_DATE_TRUNC_DAY = 41,
    TENZZA_EOP_DATE_TRUNC_WEEK = 42,
    TENZZA_EOP_DATE_TRUNC_MONTH = 43,
    TENZZA_EOP_DATE_TRUNC_QUARTER = 44,
    TENZZA_EOP_DATE_TRUNC_YEAR = 45,
    TENZZA_EOP_EXTRACT_SECOND = 46,
    TENZZA_EOP_EXTRACT_HOUR = 47,
    TENZZA_EOP_EXTRACT_DAY = 48,
    TENZZA_EOP_EXTRACT_MONTH = 49,
    TENZZA_EOP_EXTRACT_QUARTER = 50,
    TENZZA_EOP_EXTRACT_DOW = 51,
    TENZZA_EOP_EXTRACT_DOY = 52,
    TENZZA_EOP_EXTRACT_WEEK = 53,
    TENZZA_EOP_EXTRACT_EPOCH = 54,
    TENZZA_EOP_TIMESTAMP_TO_DATE = 55,
    TENZZA_EOP_FLOOR = 56,
    TENZZA_EOP_CEIL = 57,
    TENZZA_EOP_TRUNC = 58,
    TENZZA_EOP_ROUND = 59,
    TENZZA_EOP_SIGN = 60,
    TENZZA_EOP_SQRT = 61,
    TENZZA_EOP_POW = 62,
    TENZZA_EOP_LN = 63,
    TENZZA_EOP_LOG10 = 64,
    TENZZA_EOP_EXP = 65,
    TENZZA_EOP_GREATEST = 66,
    TENZZA_EOP_LEAST = 67,
    TENZZA_EOP_BIT_AND = 68,
    TENZZA_EOP_BIT_OR = 69,
    TENZZA_EOP_BIT_XOR = 70,
    TENZZA_EOP_BIT_SHL = 71,
    TENZZA_EOP_BIT_SHR = 72,
    TENZZA_EOP_BIT_NOT = 73,
    TENZZA_EOP_IS_DISTINCT_FROM = 74,
    TENZZA_EOP_IS_NOT_DISTINCT_FROM = 75,
    TENZZA_EOP_TRY_CAST = 76,
    TENZZA_EOP_IS_TRUE = 77,
    TENZZA_EOP_IS_FALSE = 78,
    TENZZA_EOP_IS_NOT_TRUE = 79,
    TENZZA_EOP_IS_NOT_FALSE = 80,
    TENZZA_EOP_EPOCH_MS = 81,
    TENZZA_EOP_MAKE_DATE = 82,
    TENZZA_EOP_ADD_MONTHS_INTERVAL = 83,
    TENZZA_EOP_DECIMAL_ROUND = 84,
    TENZZA_EOP_DECIMAL_TRUNC = 85,
    TENZZA_EOP_DECIMAL_DIV = 86,
    TENZZA_EOP_DECIMAL128_DIV = 87
} TenzzaExprOp;

/* Compact 24-byte register-based instruction (64 * 24 = 1,536 bytes). */
typedef struct TenzzaExprInstr {
    uint8_t opcode;      /* TenzzaExprOp */
    uint8_t dst_reg;     /* destination virtual register (0..15 for E3, 0..63 for E4) */
    uint8_t src0_reg;    /* operand 0 register / input column index / string literal index */
    uint8_t src1_reg;    /* operand 1 register */
    uint8_t src2_reg;    /* operand 2 register (for CASE_WHEN / STRING_SUBSTR) */
    uint8_t result_type; /* TenzzaDType */
    uint8_t flags;       /* bit 0: constant is NULL, bit 1: checked overflow, bit 2: UTF-8 */
    uint8_t aux_u8;      /* DECIMAL width (1..38) or cast source type */
    int64_t imm_i64;     /* integer/date/timestamp immediate or bit-cast f64 or decimal lo */
    uint64_t imm_u64;    /* secondary immediate (decimal hi, scale, or substr length) */
} TenzzaExprInstr;

typedef struct TenzzaExprStringLit {
    uint16_t offset;
    uint16_t length;
} TenzzaExprStringLit;

/* Complete self-contained < 2 KB program fitting in GPU constant / shared memory. */
typedef struct TenzzaExprProgramDesc {
    uint16_t num_instructions;
    uint8_t output_reg;
    uint8_t output_dtype;            /* TenzzaDType */
    uint8_t num_inputs;
    uint8_t max_live_regs;
    uint8_t num_string_lits;
    uint8_t collation_is_non_binary; /* non-zero = fail closed */
    uint32_t string_pool_bytes;
    uint32_t flags;                  /* bit 0: USES_INT128, bit 1: PRODUCES_VARCHAR, bit 2: DISABLE_SPECIALIZATIONS */
    TenzzaExprStringLit string_lits[TENZZA_EXPR_MAX_CONST_STRINGS]; /* 64 bytes */
    uint8_t string_pool[TENZZA_EXPR_CONST_STRING_POOL_BYTES];       /* 256 bytes */
    TenzzaExprInstr instructions[TENZZA_EXPR_MAX_INSTRUCTIONS];     /* 1,536 bytes */
} TenzzaExprProgramDesc;

#if defined(__cplusplus) && (__cplusplus >= 201103L)
static_assert(sizeof(TenzzaExprProgramDesc) <= TENZZA_EXPR_MAX_PROGRAM_BYTES,
              "TenzzaExprProgramDesc must fit within 2048 bytes for constant/shared memory");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(TenzzaExprProgramDesc) <= TENZZA_EXPR_MAX_PROGRAM_BYTES,
               "TenzzaExprProgramDesc must fit within 2048 bytes for constant/shared memory");
#endif

typedef enum TenzzaExprLiftKind {
    TENZZA_LIFT_LINEAR_SUM = 0,
    TENZZA_LIFT_RLE_EVAL = 1,
    TENZZA_LIFT_DICT_DOMAIN = 2
} TenzzaExprLiftKind;

typedef struct TenzzaExprLiftSpec {
    int32_t lift_kind;     /* TenzzaExprLiftKind */
    uint8_t seg_has_null;  /* 1 iff RLE/Constant segment may contain NULLs */
    uint8_t _pad[3];
    double coeff_a;
    double coeff_b;
    double coeff_c;
    const uint32_t *d_rle_run_lengths;
    uint64_t num_runs;
} TenzzaExprLiftSpec;

typedef enum TenzzaExprAotTemplate {
    TENZZA_AOT_CONDITIONAL_AFFINE_SUM = 0,
    TENZZA_AOT_TEMPORAL_EXTRACT_YEAR = 1,
    TENZZA_AOT_TEMPORAL_DATE_TRUNC_MIN = 2,
    TENZZA_AOT_DECIMAL_DISCOUNT_REVENUE = 3
} TenzzaExprAotTemplate;

/* Values 0..10 match TenzzaDType 0..10; 11..13 disambiguate DATE, TIMESTAMP, and DECIMAL64. */
typedef enum TenzzaTryCastTargetKind {
    TENZZA_TRYCAST_I8 = 0,
    TENZZA_TRYCAST_I16 = 1,
    TENZZA_TRYCAST_I32 = 2,
    TENZZA_TRYCAST_I64 = 3,
    TENZZA_TRYCAST_U8 = 4,
    TENZZA_TRYCAST_U16 = 5,
    TENZZA_TRYCAST_U32 = 6,
    TENZZA_TRYCAST_U64 = 7,
    TENZZA_TRYCAST_F32 = 8,
    TENZZA_TRYCAST_F64 = 9,
    TENZZA_TRYCAST_BOOL = 10,
    TENZZA_TRYCAST_DATE = 11,
    TENZZA_TRYCAST_TIMESTAMP = 12,
    TENZZA_TRYCAST_DECIMAL64 = 13
} TenzzaTryCastTargetKind;

/* Returns TENZZA_EXPR_ABI_VERSION (1). */
uint32_t tenzza_expr_abi_version(void);

/* E1: Algebraic linearity pushdown, strictly !seg_has_null-gated RLE lift, & Dict-domain lift. */
int32_t tenzza_expr_eval_lift(const TenzzaExprProgramDesc *program_or_null,
                              const TenzzaExprLiftSpec *lift_spec,
                              const TenzzaColumnView *inputs,
                              uint32_t num_inputs,
                              TenzzaColumnView *dst_out,
                              double *h_scalar_sum_out_or_null,
                              int32_t device_id);

/* E2: Offline TileLang AOT fused templates (conditional-affine CASE WHEN, temporal, DECIMAL). */
int32_t tenzza_expr_eval_aot(int32_t aot_template,
                             const TenzzaColumnView *inputs,
                             uint32_t num_inputs,
                             int64_t param0,
                             int64_t param1,
                             TenzzaColumnView *dst_out,
                             double *h_scalar_sum_out_or_null,
                             int32_t device_id);

/* E3: 64-bit register-inline bytecode VM (reg[16] + 3-valued valid_mask + VARCHAR slices). */
int32_t tenzza_expr_eval_vm(const TenzzaExprProgramDesc *program,
                            const TenzzaColumnView *inputs,
                            uint32_t num_inputs,
                            const uint8_t *d_string_preds_or_null,
                            uint32_t num_string_preds,
                            TenzzaColumnView *dst_out,
                            int32_t device_id);

/* E4: 64K-row L2 micro-tile evaluator for INT128/DECIMAL(38,s), wide DAGs, and VARCHAR outputs. */
int32_t tenzza_expr_eval_microtile(const TenzzaExprProgramDesc *program,
                                   const TenzzaColumnView *inputs,
                                   uint32_t num_inputs,
                                   const uint8_t *d_string_preds_or_null,
                                   uint32_t num_string_preds,
                                   TenzzaColumnView *dst_out,
                                   int32_t device_id);

/* Large-list col [NOT] IN (list_col) with exact SQL 3-valued NULL & NaN==NaN semantics. */
int32_t tenzza_expr_eval_in_list(const TenzzaColumnView *col,
                                 const TenzzaColumnView *list_col,
                                 uint8_t list_has_null,
                                 uint8_t is_not_in,
                                 TenzzaColumnView *dst_out,
                                 int32_t device_id);

/* 2-pass GPU byte-synthesizing STRFTIME(DATE | TIMESTAMP, fmt_utf8) -> FLAT VARCHAR. */
int32_t tenzza_expr_eval_strftime(const TenzzaColumnView *temporal_col,
                                  const char *fmt_utf8,
                                  uint32_t fmt_len,
                                  TenzzaColumnView *dst_out,
                                  int32_t device_id);

/* GPU TRY_CAST(varchar_col AS dst_dtype) yielding SQL NULL on invalid syntax or overflow. */
int32_t tenzza_expr_eval_try_cast_varchar(const TenzzaColumnView *str_col,
                                          int32_t dst_dtype,
                                          int32_t decimal_width,
                                          int32_t decimal_scale,
                                          TenzzaColumnView *dst_out,
                                          int32_t device_id);

/* --- M2 TransientDict (VARCHAR_DICT_TRANSIENT) Dictionary-Domain Transform API --- */

typedef enum TenzzaTransientDictOpKind {
    TENZZA_TDICT_OP_IDENTITY = 0,
    TENZZA_TDICT_OP_LOWER_ASCII = 1,
    TENZZA_TDICT_OP_UPPER_ASCII = 2,
    TENZZA_TDICT_OP_TRIM_WS = 3,
    TENZZA_TDICT_OP_LTRIM_WS = 4,
    TENZZA_TDICT_OP_RTRIM_WS = 5,
    TENZZA_TDICT_OP_SUBSTRING_UTF8 = 6,
    TENZZA_TDICT_OP_SUBSTRING_ASCII = 7
} TenzzaTransientDictOpKind;

typedef struct TenzzaTransientDictOpDesc {
    int32_t op_kind;       /* TenzzaTransientDictOpKind */
    int32_t flags;         /* reserved (0) */
    int64_t param0;        /* e.g. SUBSTRING 1-based start_pos */
    int64_t param1;        /* e.g. SUBSTRING slice_len (<0 = to end) */
} TenzzaTransientDictOpDesc;

/* Evaluates a chain of 1..8 pure value string transforms directly over the dictionary of a
 * VARCHAR_DICT_REF, VARCHAR_DICT_TRANSIENT, or LOCAL_DICT VARCHAR_NATIVE_REF column.
 * On success, populates dst_out with storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT:
 *   - Shares d_dict_codes zero-copy when input already provides flat uint32 codes (or builds
 *     compact uint32 codes once from multi-segment LOCAL_DICT, setting *owns_codes_out = 1).
 *   - If canonicalize != 0, deduplicates collapsed dictionary entries and remaps codes so
 *     dst_out->dict_is_canonical == 1 (unlocking pure u32 GROUP BY / JOIN / SORT fast paths).
 * Returns TENZZA_EXPR_OK (0) on success, TENZZA_EXPR_ERR_UNSUPPORTED if ineligible. */
int32_t tenzza_expr_eval_transient_dict_string(const TenzzaColumnView *src_col,
                                               const TenzzaTransientDictOpDesc *ops,
                                               uint32_t num_ops,
                                               uint8_t canonicalize,
                                               TenzzaColumnView *dst_out,
                                               uint8_t *owns_codes_out,
                                               int32_t device_id);

/* Deduplicates a non-canonical VARCHAR_DICT_TRANSIENT view so identical transformed dictionary
 * strings map to a single canonical code (setting dst_out->dict_is_canonical = 1). */
int32_t tenzza_dict_canonicalize(const TenzzaColumnView *src_dict,
                                 TenzzaColumnView *dst_canon_out,
                                 int32_t device_id);

/* Materializes a VARCHAR_DICT_TRANSIENT view into a standard FLAT VARCHAR TenzzaColumnView. */
int32_t tenzza_dict_materialize_flat(const TenzzaColumnView *src_dict,
                                     TenzzaColumnView *dst_flat_out,
                                     int32_t device_id);


/* ============================================================================
 * M6.3 GPU JSON Structural Evaluator & IANA TZDB TIMESTAMPTZ Evaluator
 * ============================================================================ */

typedef enum TenzzaJsonOpKind {
    TENZZA_JSON_EXTRACT = 0,        /* json_extract(col, path) -> raw JSON VARCHAR slice */
    TENZZA_JSON_EXTRACT_STRING = 1, /* json_extract_string / ->> -> unquoted/unescaped VARCHAR */
    TENZZA_JSON_TYPE = 2,           /* json_type -> DuckDB JSON type label */
    TENZZA_JSON_ARRAY_LENGTH = 3,   /* json_array_length -> INT64 (NULL if not array/missing) */
    TENZZA_JSON_EXISTS = 4          /* json_exists -> BOOL */
} TenzzaJsonOpKind;

typedef struct TenzzaJsonEvalSpec {
    int32_t op_kind;           /* TenzzaJsonOpKind */
    uint32_t path_len;         /* UTF-8 byte length of JSONPath (e.g. "$.a.b[2].c") */
    const char *h_path_utf8;   /* Host pointer to JSONPath string */
    uint32_t flags;            /* Reserved (0) */
    uint32_t _pad;
} TenzzaJsonEvalSpec;          /* 24 bytes */

int32_t tenzza_expr_eval_json(const TenzzaColumnView *src_json_col,
                              const TenzzaJsonEvalSpec *spec,
                              TenzzaColumnView *dst_out,
                              int32_t device_id);

typedef enum TenzzaTzdbOpKind {
    TENZZA_TZ_TO_LOCAL_TS = 0,     /* TIMESTAMPTZ (UTC us) AT TIME ZONE tz -> local TIMESTAMP us */
    TENZZA_TZ_FROM_LOCAL_TS = 1,   /* local TIMESTAMP us AT TIME ZONE tz -> TIMESTAMPTZ UTC us */
    TENZZA_TZ_DATE_TRUNC = 2,      /* DATE_TRUNC(part, timestamptz) in zone tz -> UTC us */
    TENZZA_TZ_EXTRACT = 3,         /* EXTRACT(part FROM timestamptz) in zone tz -> INT64 */
    TENZZA_TZ_STRFTIME = 4         /* STRFTIME(timestamptz, fmt) in zone tz -> FLAT VARCHAR */
} TenzzaTzdbOpKind;

typedef enum TenzzaTzDatePart {
    TENZZA_TZ_PART_SECOND = 0,
    TENZZA_TZ_PART_MINUTE = 1,
    TENZZA_TZ_PART_HOUR = 2,
    TENZZA_TZ_PART_DAY = 3,
    TENZZA_TZ_PART_WEEK = 4,
    TENZZA_TZ_PART_MONTH = 5,
    TENZZA_TZ_PART_QUARTER = 6,
    TENZZA_TZ_PART_YEAR = 7,
    TENZZA_TZ_PART_DOW = 8,
    TENZZA_TZ_PART_DOY = 9
} TenzzaTzDatePart;

typedef struct TenzzaTzdbEvalSpec {
    int32_t op_kind;           /* TenzzaTzdbOpKind */
    int32_t date_part;         /* TenzzaTzDatePart (for DATE_TRUNC / EXTRACT) */
    const char *h_tz_name;     /* IANA zone name e.g. "America/New_York", "UTC", "+08:00" */
    uint32_t tz_name_len;
    uint32_t fmt_len;          /* For STRFTIME only */
    const char *h_fmt_utf8;    /* For STRFTIME only (NULL otherwise) */
} TenzzaTzdbEvalSpec;          /* 32 bytes */

int32_t tenzza_expr_eval_tzdb_zone(const TenzzaColumnView *src_ts_col,
                                   const TenzzaTzdbEvalSpec *spec,
                                   TenzzaColumnView *dst_out,
                                   int32_t device_id);

/* ============================================================================
 * M7.1 Pure-C++ Dual-Backend (libnvrtc / libhiprtc) Async Whole-Stage JIT (E5)
 * ============================================================================ */

typedef enum TenzzaExprJitResult {
    TENZZA_EXPR_JIT_HIT_EXECUTED = 0,     /* Cached JIT kernel ran and populated dst_out */
    TENZZA_EXPR_JIT_MISS_ENQUEUED = 1,    /* Cold miss: enqueued async compile (0 ms cold!) */
    TENZZA_EXPR_JIT_UNAVAILABLE = 2,      /* libnvrtc/libhiprtc unavailable or ineligible */
    TENZZA_EXPR_JIT_COMPILE_FAILED = -20  /* Background compile previously failed */
} TenzzaExprJitResult;

typedef struct TenzzaExprJitStats {
    uint64_t cache_hits;
    uint64_t cache_misses;
    uint64_t async_enqueued;
    uint64_t compile_succeeded;
    uint64_t compile_failed;
    uint64_t evictions;
    uint32_t resident_modules;
    uint32_t rtc_available;               /* 1 if libnvrtc/libhiprtc dynamically loaded */
    uint64_t total_compile_us;
} TenzzaExprJitStats;                     /* 64 bytes */

#if defined(__cplusplus) && (__cplusplus >= 201103L)
static_assert(sizeof(TenzzaJsonEvalSpec) == 24u, "TenzzaJsonEvalSpec must be 24 bytes");
static_assert(sizeof(TenzzaTzdbEvalSpec) == 32u, "TenzzaTzdbEvalSpec must be 32 bytes");
static_assert(sizeof(TenzzaExprJitStats) == 64u, "TenzzaExprJitStats must be 64 bytes");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(TenzzaJsonEvalSpec) == 24u, "TenzzaJsonEvalSpec must be 24 bytes");
_Static_assert(sizeof(TenzzaTzdbEvalSpec) == 32u, "TenzzaTzdbEvalSpec must be 32 bytes");
_Static_assert(sizeof(TenzzaExprJitStats) == 64u, "TenzzaExprJitStats must be 64 bytes");
#endif

/* Computes deterministic 128-bit literal-free structural signature of TenzzaExprProgramDesc. */
int32_t tenzza_expr_jit_compute_signature(const TenzzaExprProgramDesc *program,
                                          const TenzzaColumnView *inputs,
                                          uint32_t num_inputs,
                                          int32_t out_dtype,
                                          uint64_t *sig_lo_out,
                                          uint64_t *sig_hi_out);

/* Non-blocking E5 JIT eval (block_for_compile=0 enqueues async & returns MISS_ENQUEUED). */
int32_t tenzza_expr_jit_eval(const TenzzaExprProgramDesc *program,
                             const TenzzaColumnView *inputs,
                             uint32_t num_inputs,
                             const uint8_t *d_string_preds_or_null,
                             uint32_t num_string_preds,
                             uint8_t block_for_compile,
                             TenzzaColumnView *dst_out,
                             int32_t device_id);

int32_t tenzza_expr_jit_stats(TenzzaExprJitStats *stats_out);
void tenzza_expr_jit_clear_cache(void);

/* --- M5 Standalone Zero-CALL <=80-reg TinyAlu Expression Evaluator (Flat & FIXED_COMP) --- */

/* Evaluates an eligible TenzzaExprProgramDesc via the zero-CALL <=80-reg TinyAlu kernel,
 * reading FLAT and TENZZA_COL_FIXED_COMP columns directly without unpack materialization.
 * When d_filter_bits_or_null != NULL, inactive rows are skipped (BOOL output emits false,
 * non-BOOL output emits NULL). Returns TENZZA_ERR_UNSUPPORTED if program is outside TinyAlu
 * coverage so the caller falls back cleanly to E3 VM or E4 Micro-Tile. */
int32_t tenzza_expr_eval_tiny_alu(const TenzzaExprProgramDesc *program,
                                  const TenzzaColumnView *inputs,
                                  uint32_t num_inputs,
                                  const uint64_t *d_filter_bits_or_null,
                                  TenzzaColumnView *dst_out,
                                  int32_t device_id);

struct TenzzaJoinBloomFilterHandle;

/* Evaluates a BOOL filter program into a packed 64-bit LSB bitmask with optional live
 * Join SIP Bloom pushdown fused into the same single-pass Mode F0 E5 kernel. */
int32_t tenzza_expr_eval_bitmask_sip(const TenzzaExprProgramDesc *program,
                                     const TenzzaColumnView *inputs,
                                     uint32_t num_inputs,
                                     uint64_t row_count,
                                     const uint64_t *d_in_filter_bits_or_null,
                                     const struct TenzzaJoinBloomFilterHandle *sip_bloom_or_null,
                                     uint32_t sip_key_col_idx,
                                     uint64_t *d_dst_bits,
                                     uint64_t *h_popcount_out_or_null,
                                     int32_t device_id);

/* ============================================================================
 * Additive StageIR SQL Fusion Entrypoints (Post-Agg/HAVING/TopK, HashBuild, MultiSink)
 * ============================================================================ */

#define TENZZA_STAGE_POST_AGG_FLAG_NONE                    0u
#define TENZZA_STAGE_POST_AGG_FLAG_HAS_LIMIT               (1u << 0)
#define TENZZA_STAGE_POST_AGG_FLAG_STABLE_TIEBREAK         (1u << 1)
#define TENZZA_STAGE_POST_AGG_FLAG_DISABLE_SPECIALIZATIONS (1u << 2)

#define TENZZA_STAGE_HASH_BUILD_FLAG_NONE                    0u
#define TENZZA_STAGE_HASH_BUILD_FLAG_DEDUP_KEYS              (1u << 0)
#define TENZZA_STAGE_HASH_BUILD_FLAG_BUILD_BLOOM             (1u << 1)
#define TENZZA_STAGE_HASH_BUILD_FLAG_DISABLE_SPECIALIZATIONS (1u << 2)

#define TENZZA_STAGE_MULTI_SINK_FLAG_NONE                    0u
#define TENZZA_STAGE_MULTI_SINK_FLAG_ROLLUP                  (1u << 0)
#define TENZZA_STAGE_MULTI_SINK_FLAG_CUBE                    (1u << 1)
#define TENZZA_STAGE_MULTI_SINK_FLAG_DISABLE_SPECIALIZATIONS (1u << 2)

typedef struct TenzzaStagePostAggTopkDesc {
    uint32_t struct_size;                 /* sizeof(TenzzaStagePostAggTopkDesc) */
    uint32_t flags;                       /* TENZZA_STAGE_POST_AGG_FLAG_* bitmask */
    uint64_t input_group_count;           /* Finalized input group row count */
    uint32_t num_input_cols;              /* Grouped key + agg column count */
    uint32_t num_order_keys;              /* ORDER BY key count (0 = HAVING-only) */
    const TenzzaColumnView *input_cols;   /* [num_input_cols] finalized grouped columns */
    const TenzzaExprProgramDesc *having_expr_or_null; /* Optional HAVING BOOL filter program */
    const uint32_t *order_key_col_indices; /* [num_order_keys] indices into input_cols */
    const uint32_t *order_key_flags;      /* [num_order_keys] TenzzaOrderFlags bitmasks */
    const TenzzaExprProgramDesc *const *order_key_exprs_or_null; /* Optional [num_order_keys] exprs */
    const uint64_t *d_in_valid_bits_or_null; /* Optional active-group bitmask */
    uint64_t limit_k;                     /* Bounded Top-K limit */
    uint64_t offset_m;                    /* OFFSET rows to skip */
    TenzzaStream stream;                  /* Compute stream (NULL = default/pool) */
    int32_t device_id;                    /* Target GPU device ordinal */
    uint32_t num_out_cols;                /* Output column count (0 if row-IDs only) */
    uint32_t *d_out_row_ids;              /* Optional device row-ID permutation output */
    TenzzaColumnView *out_cols;           /* Optional [num_out_cols] materialized outputs */
    uint64_t reserved[4];                 /* Reserved for future additive fields (0) */
} TenzzaStagePostAggTopkDesc;             /* 152 bytes */

typedef struct TenzzaStagePostAggTopkResult {
    uint32_t struct_size;                 /* sizeof(TenzzaStagePostAggTopkResult) */
    int32_t status;                       /* TenzzaExprStatus */
    uint64_t rows_after_having;           /* Group count surviving HAVING predicate */
    uint64_t out_row_count;               /* Final emitted row count after TopK/OFFSET */
    uint32_t *d_out_row_ids;              /* Populated output row-ID permutation */
    TenzzaColumnView *out_cols;           /* Populated output column views */
    uint32_t num_out_cols;                /* Number of populated output columns */
    uint32_t flags_out;                   /* Output telemetry flags */
    uint64_t reserved[4];                 /* Reserved for future additive fields (0) */
} TenzzaStagePostAggTopkResult;           /* 80 bytes */

typedef struct TenzzaStageHashBuildDesc {
    uint32_t struct_size;                 /* sizeof(TenzzaStageHashBuildDesc) */
    uint32_t flags;                       /* TENZZA_STAGE_HASH_BUILD_FLAG_* bitmask */
    uint64_t row_count;                   /* Input build-side row count */
    uint32_t num_input_cols;              /* Input column count */
    uint32_t num_key_cols;                /* Join build key column count */
    uint32_t num_payload_cols;            /* Join build payload column count */
    uint32_t _pad0;
    const TenzzaColumnView *input_cols;   /* [num_input_cols] build-side columns */
    const uint64_t *d_in_filter_bits_or_null; /* Optional active-row bitmask */
    const TenzzaExprProgramDesc *filter_expr_or_null; /* Optional fused filter program */
    const uint32_t *key_col_indices;      /* [num_key_cols] indices into input_cols */
    const TenzzaExprProgramDesc *const *key_exprs_or_null; /* Optional [num_key_cols] key exprs */
    const uint32_t *payload_col_indices;  /* [num_payload_cols] indices into input_cols */
    uint64_t ht_capacity;                 /* Target hash table slot capacity (0 = auto) */
    void *d_ht_keys_buf;                  /* Optional caller-provided keys buffer */
    void *d_ht_vals_buf;                  /* Optional caller-provided row-ID/values buffer */
    void *d_ht_next_buf;                  /* Optional caller-provided collision chain buffer */
    void *d_bloom_bits_out;               /* Optional caller-provided SIP Bloom bitset */
    uint64_t bloom_num_bits;              /* Bit count of d_bloom_bits_out (0 = none) */
    uint64_t ht_handle_in;                /* Optional pre-allocated build table handle */
    TenzzaStream stream;                  /* Compute stream (NULL = default/pool) */
    int32_t device_id;                    /* Target GPU device ordinal */
    uint32_t _pad1;
    uint64_t reserved[4];                 /* Reserved for future additive fields (0) */
} TenzzaStageHashBuildDesc;               /* 184 bytes */

typedef struct TenzzaStageHashBuildResult {
    uint32_t struct_size;                 /* sizeof(TenzzaStageHashBuildResult) */
    int32_t status;                       /* TenzzaExprStatus */
    uint64_t ht_handle_out;               /* Engine-managed hash table handle (if created) */
    uint64_t inserted_rows_out;           /* Active rows inserted into hash table */
    uint64_t unique_keys_out;             /* Distinct key count observed during build */
    uint64_t ht_capacity_out;             /* Actual hash table slot capacity */
    uint32_t max_chain_out;               /* Maximum collision chain length observed */
    uint32_t flags_out;                   /* Output telemetry flags */
    uint64_t reserved[4];                 /* Reserved for future additive fields (0) */
} TenzzaStageHashBuildResult;             /* 80 bytes */

typedef struct TenzzaStageMultiSinkItem {
    uint32_t struct_size;                 /* sizeof(TenzzaStageMultiSinkItem) */
    uint32_t flags;                       /* Per-sink flags */
    uint64_t grouping_key_bitmask;        /* Bitmask over shared group keys for this sink */
    uint64_t grouping_id;                 /* SQL GROUPING_ID value for this sink */
    const void *sink_plan_desc;           /* Opaque per-sink agg plan descriptor */
    uint64_t sink_plan_bytes;             /* Byte size of *sink_plan_desc */
    void *sink_out_buf;                   /* Per-sink output result buffer / descriptor */
    uint64_t sink_out_cap_bytes;          /* Byte capacity of *sink_out_buf */
    uint64_t reserved[2];                 /* Reserved for future additive fields (0) */
} TenzzaStageMultiSinkItem;               /* 72 bytes */

typedef struct TenzzaStageMultiSinkDesc {
    uint32_t struct_size;                 /* sizeof(TenzzaStageMultiSinkDesc) */
    uint32_t flags;                       /* TENZZA_STAGE_MULTI_SINK_FLAG_* bitmask */
    uint64_t row_count;                   /* Shared input row count */
    uint32_t num_input_cols;              /* Shared input column count */
    uint32_t num_sinks;                   /* Number of grouping-set sinks */
    const TenzzaColumnView *input_cols;   /* [num_input_cols] shared scan/expr columns */
    const uint64_t *d_in_filter_bits_or_null; /* Optional shared filter bitmask */
    const TenzzaExprProgramDesc *filter_expr_or_null; /* Optional shared filter expr */
    const TenzzaExprProgramDesc *const *shared_exprs_or_null; /* Optional shared pre-sink exprs */
    uint32_t num_shared_exprs;            /* Count of shared_exprs_or_null */
    uint32_t _pad0;
    const TenzzaStageMultiSinkItem *sinks; /* [num_sinks] per-sink grouping sets & outputs */
    TenzzaStream stream;                  /* Compute stream (NULL = default/pool) */
    int32_t device_id;                    /* Target GPU device ordinal */
    uint32_t _pad1;
    uint64_t reserved[4];                 /* Reserved for future additive fields (0) */
} TenzzaStageMultiSinkDesc;               /* 120 bytes */

typedef struct TenzzaStageMultiSinkResult {
    uint32_t struct_size;                 /* sizeof(TenzzaStageMultiSinkResult) */
    int32_t status;                       /* TenzzaExprStatus */
    uint64_t rows_processed;              /* Shared rows scanned in single pass */
    uint64_t total_groups_out;            /* Sum of output groups across all sinks */
    uint64_t *per_sink_groups_out_or_null; /* Optional host array [num_sinks] */
    uint32_t completed_sinks;             /* Number of sinks finalized */
    uint32_t flags_out;                   /* Output telemetry flags */
    uint64_t reserved[4];                 /* Reserved for future additive fields (0) */
} TenzzaStageMultiSinkResult;             /* 72 bytes */

#if defined(__cplusplus) && (__cplusplus >= 201103L)
static_assert(sizeof(TenzzaStagePostAggTopkDesc) == 152u,
              "TenzzaStagePostAggTopkDesc must be 152 bytes");
static_assert(sizeof(TenzzaStagePostAggTopkResult) == 80u,
              "TenzzaStagePostAggTopkResult must be 80 bytes");
static_assert(sizeof(TenzzaStageHashBuildDesc) == 184u,
              "TenzzaStageHashBuildDesc must be 184 bytes");
static_assert(sizeof(TenzzaStageHashBuildResult) == 80u,
              "TenzzaStageHashBuildResult must be 80 bytes");
static_assert(sizeof(TenzzaStageMultiSinkItem) == 72u,
              "TenzzaStageMultiSinkItem must be 72 bytes");
static_assert(sizeof(TenzzaStageMultiSinkDesc) == 120u,
              "TenzzaStageMultiSinkDesc must be 120 bytes");
static_assert(sizeof(TenzzaStageMultiSinkResult) == 72u,
              "TenzzaStageMultiSinkResult must be 72 bytes");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(TenzzaStagePostAggTopkDesc) == 152u,
               "TenzzaStagePostAggTopkDesc must be 152 bytes");
_Static_assert(sizeof(TenzzaStagePostAggTopkResult) == 80u,
               "TenzzaStagePostAggTopkResult must be 80 bytes");
_Static_assert(sizeof(TenzzaStageHashBuildDesc) == 184u,
               "TenzzaStageHashBuildDesc must be 184 bytes");
_Static_assert(sizeof(TenzzaStageHashBuildResult) == 80u,
               "TenzzaStageHashBuildResult must be 80 bytes");
_Static_assert(sizeof(TenzzaStageMultiSinkItem) == 72u,
               "TenzzaStageMultiSinkItem must be 72 bytes");
_Static_assert(sizeof(TenzzaStageMultiSinkDesc) == 120u,
               "TenzzaStageMultiSinkDesc must be 120 bytes");
_Static_assert(sizeof(TenzzaStageMultiSinkResult) == 72u,
               "TenzzaStageMultiSinkResult must be 72 bytes");
#endif

/* Executes fused Post-Agg Finalize + optional HAVING expression + ORDER BY / bounded Top-K. */
int32_t tenzza_stage_exec_post_agg_topk(const TenzzaStagePostAggTopkDesc *desc,
                                        TenzzaStagePostAggTopkResult *result_out);

/* Executes fused Scan/Filter/Expr -> HashBuildSink (+ optional SIP Bloom build). */
int32_t tenzza_stage_exec_hash_build(const TenzzaStageHashBuildDesc *desc,
                                     TenzzaStageHashBuildResult *result_out);

/* Executes single-pass MultiSink aggregation (ROLLUP / CUBE / GROUPING SETS). */
int32_t tenzza_stage_exec_multi_sink(const TenzzaStageMultiSinkDesc *desc,
                                     TenzzaStageMultiSinkResult *result_out);

#ifdef __cplusplus
}
#endif

#endif /* TENZZA_EXPR_API_H */
