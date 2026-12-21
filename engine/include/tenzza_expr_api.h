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
#define TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS (1u << 0)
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
    TENZZA_EXPR_VARIANT_E4_MICROTILE = 4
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
    uint32_t flags;                  /* bit 0: uses INT128/DECIMAL128, bit 1: produces VARCHAR */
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

#ifdef __cplusplus
}
#endif

#endif /* TENZZA_EXPR_API_H */
