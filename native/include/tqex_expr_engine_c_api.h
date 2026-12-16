/* SPDX-License-Identifier: Apache-2.0
 * Pure-C ABI for Zero-LibTorch 4-Variant GPU Expr Engine (E1..E4).
 * Extends tqex_expression_c_api.h opcodes (1..24) with opcodes 25..41, compact <2 KB
 * constant/shared-memory program descriptor, INT128/DECIMAL(38,s), VARCHAR slices,
 * and atomic overflow reporting (TQEX_EXPR_OVERFLOW_OUT_OF_RANGE -> DuckDB OutOfRangeException).
 */
#ifndef TQEX_EXPR_ENGINE_C_API_H
#define TQEX_EXPR_ENGINE_C_API_H

#include "tqex_tcr_primitives_c_api.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_EXPR_ENGINE_ABI_VERSION 1u
#define TQEX_EXPR_MAX_PROGRAM_BYTES 2048u
#define TQEX_EXPR_MAX_INSTRUCTIONS 64u
#define TQEX_EXPR_MAX_REGISTERS 16u
#define TQEX_EXPR_MAX_CONST_STRINGS 16u
#define TQEX_EXPR_CONST_STRING_POOL_BYTES 256u

typedef enum TqexExprStatus {
    TQEX_EXPR_OK = 0,
    TQEX_EXPR_ERR_INVALID_ARG = -1,
    TQEX_EXPR_ERR_UNSUPPORTED = -2,
    TQEX_EXPR_ERR_DEVICE_ALLOC = -3,
    TQEX_EXPR_ERR_KERNEL_LAUNCH = -4,
    TQEX_EXPR_OVERFLOW_OUT_OF_RANGE = -5,
    TQEX_EXPR_ERR_PROGRAM_TOO_LARGE = -6,
    TQEX_EXPR_ERR_NON_BINARY_COLLATION = -7,
} TqexExprStatus;

typedef enum TqexExprVariantHint {
    TQEX_EXPR_VARIANT_AUTO = 0,
    TQEX_EXPR_VARIANT_E1_LIFT = 1,
    TQEX_EXPR_VARIANT_E2_TILELANG_AOT = 2,
    TQEX_EXPR_VARIANT_E3_BYTECODE_VM = 3,
    TQEX_EXPR_VARIANT_E4_MICROTILE = 4,
} TqexExprVariantHint;

/* Opcodes 1..24 mirror tqex_expression_c_api.h; 25..41 add DuckDB 1.3.0 & string/INT128/temporal ops. */
typedef enum TqexExprOp {
    TQEX_EOP_COLUMN = 1,
    TQEX_EOP_CONSTANT = 2,
    TQEX_EOP_ADD = 3,
    TQEX_EOP_SUBTRACT = 4,
    TQEX_EOP_MULTIPLY = 5,
    TQEX_EOP_DIVIDE = 6,
    TQEX_EOP_EQUAL = 7,
    TQEX_EOP_NOT_EQUAL = 8,
    TQEX_EOP_LESS_THAN = 9,
    TQEX_EOP_LESS_THAN_OR_EQUAL = 10,
    TQEX_EOP_GREATER_THAN = 11,
    TQEX_EOP_GREATER_THAN_OR_EQUAL = 12,
    TQEX_EOP_AND = 13,
    TQEX_EOP_OR = 14,
    TQEX_EOP_NOT = 15,
    TQEX_EOP_CAST = 16,
    TQEX_EOP_CASE_WHEN = 17,
    TQEX_EOP_EXTRACT_YEAR = 18,
    TQEX_EOP_DATE_TRUNC_MINUTE = 19,
    TQEX_EOP_EXTRACT_MINUTE = 20,
    TQEX_EOP_DECIMAL_ADD = 21,
    TQEX_EOP_DECIMAL_SUBTRACT = 22,
    TQEX_EOP_DECIMAL_MULTIPLY = 23,
    TQEX_EOP_REFERENCE = 24,
    /* Extended opcodes (25..38) */
    TQEX_EOP_COALESCE = 25,
    TQEX_EOP_NULLIF = 26,
    TQEX_EOP_INT_DIV = 27,
    TQEX_EOP_MOD = 28,
    TQEX_EOP_DECIMAL128_ADD = 29,
    TQEX_EOP_DECIMAL128_SUB = 30,
    TQEX_EOP_DECIMAL128_MUL = 31,
    TQEX_EOP_STRING_SLICE_LIT = 32,
    TQEX_EOP_STRING_PRED_REF = 33,
    TQEX_EOP_STRING_SUBSTR = 34,
    TQEX_EOP_IS_NULL = 35,
    TQEX_EOP_IS_NOT_NULL = 36,
    TQEX_EOP_NEG = 37,
    TQEX_EOP_ABS = 38,
    /* Generalized TIMESTAMP date_trunc units (strictly appended to preserve ABI). */
    TQEX_EOP_DATE_TRUNC_SECOND = 39,
    TQEX_EOP_DATE_TRUNC_HOUR = 40,
    TQEX_EOP_DATE_TRUNC_DAY = 41,
    TQEX_EOP_DATE_TRUNC_WEEK = 42,
    TQEX_EOP_DATE_TRUNC_MONTH = 43,
    TQEX_EOP_DATE_TRUNC_QUARTER = 44,
    TQEX_EOP_DATE_TRUNC_YEAR = 45,
    /* Generalized EXTRACT/DATE_PART units & TIMESTAMP->DATE cast (strictly appended). */
    TQEX_EOP_EXTRACT_SECOND = 46,
    TQEX_EOP_EXTRACT_HOUR = 47,
    TQEX_EOP_EXTRACT_DAY = 48,
    TQEX_EOP_EXTRACT_MONTH = 49,
    TQEX_EOP_EXTRACT_QUARTER = 50,
    TQEX_EOP_EXTRACT_DOW = 51,
    TQEX_EOP_EXTRACT_DOY = 52,
    TQEX_EOP_EXTRACT_WEEK = 53,
    TQEX_EOP_EXTRACT_EPOCH = 54,
    TQEX_EOP_TIMESTAMP_TO_DATE = 55,
    /* General scalar math & null-skipping extrema (strictly appended). */
    TQEX_EOP_FLOOR = 56,
    TQEX_EOP_CEIL = 57,
    TQEX_EOP_TRUNC = 58,
    TQEX_EOP_ROUND = 59,
    TQEX_EOP_SIGN = 60,
    TQEX_EOP_SQRT = 61,
    TQEX_EOP_POW = 62,
    TQEX_EOP_LN = 63,
    TQEX_EOP_LOG10 = 64,
    TQEX_EOP_EXP = 65,
    TQEX_EOP_GREATEST = 66,
    TQEX_EOP_LEAST = 67,
    /* Bitwise integer ops (signed & unsigned I8..I64, U8..U64). */
    TQEX_EOP_BIT_AND = 68,
    TQEX_EOP_BIT_OR = 69,
    TQEX_EOP_BIT_XOR = 70,
    TQEX_EOP_BIT_SHL = 71,
    TQEX_EOP_BIT_SHR = 72,
    TQEX_EOP_BIT_NOT = 73,
    /* Null-safe comparisons (always non-null BOOL output). */
    TQEX_EOP_IS_DISTINCT_FROM = 74,
    TQEX_EOP_IS_NOT_DISTINCT_FROM = 75,
} TqexExprOp;

/* Compact 24-byte register-based instruction (64 * 24 = 1,536 bytes). */
typedef struct TqexExprInstr {
    uint8_t opcode;      /* TqexExprOp */
    uint8_t dst_reg;     /* destination virtual register (0..15 for E3, 0..63 for E4) */
    uint8_t src0_reg;    /* operand 0 register / input column index / string literal index */
    uint8_t src1_reg;    /* operand 1 register */
    uint8_t src2_reg;    /* operand 2 register (for CASE_WHEN / STRING_SUBSTR) */
    uint8_t result_type; /* TqexTcrDType */
    uint8_t flags;       /* bit 0: constant is NULL, bit 1: checked overflow, bit 2: UTF-8 */
    uint8_t aux_u8;      /* DECIMAL width (1..38) or cast source type */
    int64_t imm_i64;     /* integer/date/timestamp immediate or bit-cast f64 or decimal lo */
    uint64_t imm_u64;    /* secondary immediate (decimal hi, scale, or substr length) */
} TqexExprInstr;

typedef struct TqexExprStringLit {
    uint16_t offset;
    uint16_t length;
} TqexExprStringLit;

/* Complete self-contained < 2 KB program fitting in GPU __constant__ / __shared__ memory. */
typedef struct TqexExprProgramDesc {
    uint16_t num_instructions;
    uint8_t output_reg;
    uint8_t output_dtype;            /* TqexTcrDType */
    uint8_t num_inputs;
    uint8_t max_live_regs;
    uint8_t num_string_lits;
    uint8_t collation_is_non_binary; /* non-zero = fail closed */
    uint32_t string_pool_bytes;
    uint32_t flags;                  /* bit 0: uses INT128/DECIMAL128, bit 1: produces VARCHAR */
    TqexExprStringLit string_lits[TQEX_EXPR_MAX_CONST_STRINGS]; /* 64 bytes */
    uint8_t string_pool[TQEX_EXPR_CONST_STRING_POOL_BYTES];     /* 256 bytes */
    TqexExprInstr instructions[TQEX_EXPR_MAX_INSTRUCTIONS];     /* 1,536 bytes */
} TqexExprProgramDesc;

#if defined(__cplusplus)
static_assert(sizeof(TqexExprProgramDesc) <= TQEX_EXPR_MAX_PROGRAM_BYTES,
              "TqexExprProgramDesc must fit within 2048 bytes for __constant__/__shared__");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(TqexExprProgramDesc) <= TQEX_EXPR_MAX_PROGRAM_BYTES,
               "TqexExprProgramDesc must fit within 2048 bytes for __constant__/__shared__");
#endif

/* E1 Lift descriptor: algebraic linearity SUM(a*x + b*y + c), RLE/Constant lift, Dict lift. */
typedef enum TqexExprLiftKind {
    TQEX_LIFT_LINEAR_SUM = 0,
    TQEX_LIFT_RLE_EVAL = 1,
    TQEX_LIFT_DICT_DOMAIN = 2,
} TqexExprLiftKind;

typedef struct TqexExprLiftSpec {
    int32_t lift_kind;     /* TqexExprLiftKind */
    uint8_t seg_has_null;  /* 1 iff RLE/Constant segment may contain NULLs (gates RLE shortcut!) */
    uint8_t _pad[3];
    double coeff_a;
    double coeff_b;
    double coeff_c;
    const uint32_t *d_rle_run_lengths;
    uint64_t num_runs;
} TqexExprLiftSpec;

/* E2 TileLang AOT fused template selector. */
typedef enum TqexExprAotTemplate {
    TQEX_AOT_CONDITIONAL_AFFINE_SUM = 0,
    TQEX_AOT_TEMPORAL_EXTRACT_YEAR = 1,
    TQEX_AOT_TEMPORAL_DATE_TRUNC_MIN = 2,
    TQEX_AOT_DECIMAL_DISCOUNT_REVENUE = 3,
} TqexExprAotTemplate;

/* Returns TQEX_EXPR_ENGINE_ABI_VERSION (1). */
uint32_t tqex_expr_engine_abi_version_v1(void);

/* E1: Algebraic linearity pushdown, strictly !seg_has_null-gated RLE lift, & Dict-domain lift. */
int32_t tqex_expr_eval_lift_v1(const TqexExprProgramDesc *program_or_null,
                               const TqexExprLiftSpec *lift_spec,
                               const TqexTcrColumnView *inputs,
                               uint32_t num_inputs,
                               TqexTcrColumnView *dst_out,
                               double *h_scalar_sum_out_or_null,
                               int32_t device_id);

/* E2: TileLang AOT fused templates (conditional-affine CASE WHEN, temporal, DECIMAL). */
int32_t tqex_expr_eval_aot_v1(int32_t aot_template,
                              const TqexTcrColumnView *inputs,
                              uint32_t num_inputs,
                              int64_t param0,
                              int64_t param1,
                              TqexTcrColumnView *dst_out,
                              double *h_scalar_sum_out_or_null,
                              int32_t device_id);

/* E3: 64-bit register-inline bytecode VM (reg[16] + 3-valued valid_mask + VARCHAR slices). */
int32_t tqex_expr_eval_vm_v1(const TqexExprProgramDesc *program,
                             const TqexTcrColumnView *inputs,
                             uint32_t num_inputs,
                             const uint8_t *d_string_preds_or_null,
                             uint32_t num_string_preds,
                             TqexTcrColumnView *dst_out,
                             int32_t device_id);

/* E4: 64K-row L2 micro-tile evaluator (<4 MiB VRAM on ScratchArenaPool) for INT128/DECIMAL(38,s),
 * wide DAGs (>16 live regs), and multi-stage VARCHAR-producing expressions. */
int32_t tqex_expr_eval_microtile_v1(const TqexExprProgramDesc *program,
                                    const TqexTcrColumnView *inputs,
                                    uint32_t num_inputs,
                                    const uint8_t *d_string_preds_or_null,
                                    uint32_t num_string_preds,
                                    TqexTcrColumnView *dst_out,
                                    int32_t device_id);

#ifdef __cplusplus
}
#endif

#endif /* TQEX_EXPR_ENGINE_C_API_H */
