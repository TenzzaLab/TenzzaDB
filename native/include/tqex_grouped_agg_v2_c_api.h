/* SPDX-License-Identifier: Apache-2.0
 * Pure-C ABI for Zero-LibTorch Multi-Variant GPU Grouped Aggregation (A0..A8).
 * Host-safe header: zero CUDA, HIP, CUB, rocPRIM, LibTorch, or DuckDB C++ types.
 */
#ifndef TQEX_GROUPED_AGG_V2_C_API_H
#define TQEX_GROUPED_AGG_V2_C_API_H

#include "tqex_expr_engine_c_api.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_GROUPED_AGG_V2_ABI_VERSION 1u
#define TQEX_GROUPED_AGG_MAX_KEYS 16u
#define TQEX_GROUPED_AGG_MAX_AGGS 16u

typedef enum TqexGroupAggV2Status {
    TQEX_GAGG_OK = 0,
    TQEX_GAGG_ERR_INVALID_ARG = -1,
    TQEX_GAGG_ERR_UNSUPPORTED = -2,
    TQEX_GAGG_ERR_NON_BINARY_COLLATION = -3,
    TQEX_GAGG_ERR_DEVICE_ALLOC = -4,
    TQEX_GAGG_ERR_KERNEL_LAUNCH = -5,
    TQEX_GAGG_ERR_OVERFLOW = -6,
    TQEX_GAGG_ERR_BUFFER_TOO_SMALL = -7,
} TqexGroupAggV2Status;

typedef enum TqexGroupAggVariant {
    TQEX_GAGG_VARIANT_AUTO = 0,
    TQEX_GAGG_VARIANT_A0_TREE_RLE = 1,
    TQEX_GAGG_VARIANT_A1_SMEM_DIRECT = 2,
    TQEX_GAGG_VARIANT_A2_SMEM_SPILL = 3,
    TQEX_GAGG_VARIANT_A3_COMPRESSED_PREAGG = 4,
    TQEX_GAGG_VARIANT_A4_GLOBAL_HASH = 5,
    TQEX_GAGG_VARIANT_A5_RADIX_PARTITIONED = 6,
    TQEX_GAGG_VARIANT_A6_SORT_RADIX257 = 7,
    TQEX_GAGG_VARIANT_A7_BLOOM_TOPK = 8,
    TQEX_GAGG_VARIANT_A8_UNORDERED_LIMIT = 9,
} TqexGroupAggVariant;

typedef enum TqexGroupAggOpKind {
    TQEX_GAGG_OP_COUNT_STAR = 0,
    TQEX_GAGG_OP_COUNT = 1,
    TQEX_GAGG_OP_SUM_I128 = 2,
    TQEX_GAGG_OP_SUM_F64 = 3,
    TQEX_GAGG_OP_AVG = 4,
    TQEX_GAGG_OP_MIN = 5,
    TQEX_GAGG_OP_MAX = 6,
    TQEX_GAGG_OP_COUNT_DISTINCT = 7,
    TQEX_GAGG_OP_VAR_SAMP = 8,
    TQEX_GAGG_OP_VAR_POP = 9,
    TQEX_GAGG_OP_STDDEV_SAMP = 10,
    TQEX_GAGG_OP_STDDEV_POP = 11,
    TQEX_GAGG_OP_ARG_MIN = 12,
    TQEX_GAGG_OP_ARG_MAX = 13,
    TQEX_GAGG_OP_BOOL_AND = 14,
    TQEX_GAGG_OP_BOOL_OR = 15,
    TQEX_GAGG_OP_BIT_AND = 16,
    TQEX_GAGG_OP_BIT_OR = 17,
    TQEX_GAGG_OP_BIT_XOR = 18,
    TQEX_GAGG_OP_SUM_DISTINCT = 19,
    TQEX_GAGG_OP_AVG_DISTINCT = 20,
    TQEX_GAGG_OP_QUANTILE_CONT = 21,
    TQEX_GAGG_OP_QUANTILE_DISC = 22,
    TQEX_GAGG_OP_CORR = 23,
    TQEX_GAGG_OP_COVAR_POP = 24,
    TQEX_GAGG_OP_COVAR_SAMP = 25,
    /* Order-sensitive value selection and numerical aggregation. */
    TQEX_GAGG_OP_FIRST = 26,          /* first qualifying row, including NULL */
    TQEX_GAGG_OP_ANY_VALUE = 27,      /* first qualifying non-NULL row */
    TQEX_GAGG_OP_LAST = 28,           /* last qualifying row, including NULL */
    TQEX_GAGG_OP_FSUM = 29,           /* input-order Kahan summation */
    TQEX_GAGG_OP_FAVG = 30,           /* input-order Kahan average */
    TQEX_GAGG_OP_AVG_DISCRETE = 31,   /* I64 ticks, exact integer quotient */
    TQEX_GAGG_OP_AVG_DISTINCT_DISCRETE = 32,
    TQEX_GAGG_OP_AVG_CHECKED_I128 = 33,
    TQEX_GAGG_OP_ARG_MIN_NULL = 34,   /* ignore NULL ordering keys only */
    TQEX_GAGG_OP_ARG_MAX_NULL = 35,
    TQEX_GAGG_OP_SUM_CHECKED_I128 = 36,
    TQEX_GAGG_OP_AVG_TIMETZ = 37,    /* normalize each clock to UTC first */
    TQEX_GAGG_OP_AVG_INTERVAL = 38,  /* checked months/days/micros state */
} TqexGroupAggOpKind;

typedef enum TqexGroupAggDistinctTier {
    TQEX_GAGG_DISTINCT_AUTO = 0,
    TQEX_GAGG_DISTINCT_BITSET = 1,
    TQEX_GAGG_DISTINCT_GROUP_HASH = 2,
    TQEX_GAGG_DISTINCT_SORT_DEDUP = 3,
} TqexGroupAggDistinctTier;

typedef struct TqexGroupKeySpec {
    uint32_t col_idx;
    uint8_t is_expr;                  /* 1 iff computed from expr_program_or_null */
    uint8_t collation_is_non_binary;  /* non-zero = fail closed on VARCHAR keys */
    uint8_t seg_has_null;             /* 1 iff RLE segment may contain NULLs (gates A3) */
    uint8_t _pad;
    const TqexExprProgramDesc *expr_program_or_null;
    const uint32_t *d_rle_run_lengths_or_null;
    uint64_t rle_num_runs;
} TqexGroupKeySpec;

typedef enum TqexGroupAggValTransform {
    TQEX_GAGG_VAL_IDENTITY = 0,          /* direct column value */
    TQEX_GAGG_VAL_VARCHAR_CHAR_LEN = 1,  /* UTF-8 codepoint count (STRLEN / LENGTH / CHAR_LENGTH) */
    TQEX_GAGG_VAL_VARCHAR_OCTET_LEN = 2, /* UTF-8 byte length (OCTET_LENGTH) */
} TqexGroupAggValTransform;

typedef struct TqexGroupAggSpec {
    int32_t agg_op;                   /* TqexGroupAggOpKind */
    uint32_t value_col_idx;           /* ignored for TQEX_GAGG_OP_COUNT_STAR */
    int32_t distinct_tier_hint;       /* TqexGroupAggDistinctTier */
    uint8_t collation_is_non_binary;  /* mandatory fail-closed guard on VARCHAR MIN/MAX/DISTINCT */
    uint8_t has_filter_mask;          /* 1 iff d_filter_bitmask_or_null is active */
    uint8_t has_expr_input;           /* 1 iff expr_input_or_null computes aggregate input */
    uint8_t val_transform;            /* TqexGroupAggValTransform (0 = identity) */
    const uint64_t *d_filter_bitmask_or_null;
    const TqexExprProgramDesc *expr_input_or_null;
} TqexGroupAggSpec;

typedef struct TqexGroupAggPlanDesc {
    int32_t variant_hint;             /* TqexGroupAggVariant */
    uint32_t num_keys;                /* 0 = ungrouped A0, 1..16 = grouped */
    uint32_t num_aggs;                /* 1..16 */
    uint32_t order_by_agg_idx;        /* aggregate index for A7 Top-K, or UINT32_MAX */
    uint8_t order_desc;               /* 1 = DESC, 0 = ASC for A7 */
    uint8_t has_limit;                /* 1 = bounded limit_k/offset_m */
    uint8_t _pad[2];
    uint64_t limit_k;
    uint64_t offset_m;
    uint64_t ndv_hint;                /* 0 = unknown */
    uint64_t vram_budget_bytes;       /* 0 = default; tight budget triggers streaming A5 */
    uint32_t partition_bits;          /* 0 = auto for A5 (6..10 -> 64..1024 partitions) */
    uint32_t tile_rows;               /* 0 = auto streaming tile size for A5 */
    const TqexGroupKeySpec *keys;
    const TqexGroupAggSpec *aggs;
    const uint64_t *d_global_filter_bitmask_or_null;
} TqexGroupAggPlanDesc;

typedef struct TqexGroupAggResultDesc {
    uint64_t out_num_groups;
    uint64_t capacity_groups;
    int32_t executed_variant;         /* actual TqexGroupAggVariant executed */
    uint32_t spill_triggered;         /* non-zero iff A2 adaptively spilled mid-scan */
    uint32_t partitions_processed;    /* partition count processed by A5 */
    uint32_t _pad;
    uint64_t peak_scratch_bytes;      /* telemetry verifying VRAM budget adherence */
    uint32_t *d_rep_row_ids_out;      /* representative input row ID per group [capacity] */
    TqexTcrColumnView *out_key_cols;  /* optional caller-allocated key views [num_keys] */
    TqexTcrColumnView *out_agg_cols;  /* caller-allocated aggregate output views [num_aggs] */
} TqexGroupAggResultDesc;

typedef struct TqexGroupFusedExprInput {
    /* Optional inline E3 boolean filter program evaluated per row before grouping/agg. */
    const TqexExprProgramDesc *filter_prog_or_null;
    /* Optional input columns for filter_prog_or_null (NULL => use input_table->cols). */
    const TqexTcrColumnView *filter_cols_or_null;
    uint32_t num_filter_cols;
    uint32_t flags; /* reserved, must be 0 */
    /* Optional per-key inline E3 program overrides [plan->num_keys] (NULL entries use plan->keys[k]). */
    const TqexExprProgramDesc *const *key_progs_or_null;
    const TqexTcrColumnView *const *key_prog_cols_or_null;
    const uint32_t *key_prog_num_cols_or_null;
    /* Optional per-agg inline E3 program overrides [plan->num_aggs] (NULL entries use plan->aggs[a]). */
    const TqexExprProgramDesc *const *agg_progs_or_null;
    const TqexTcrColumnView *const *agg_prog_cols_or_null;
    const uint32_t *agg_prog_num_cols_or_null;
    /* Optional device uint32_t overflow flag (NULL => managed internally; non-zero => TQEX_GAGG_ERR_OVERFLOW). */
    uint32_t *d_overflow_flag_or_null;
    /* Optional caller GPU stream handle (NULL => managed internally via ScratchArenaPool). */
    void *stream_or_null;
} TqexGroupFusedExprInput;

/* Returns TQEX_GROUPED_AGG_V2_ABI_VERSION (1). */
uint32_t tqex_grouped_agg_v2_abi_version_v1(void);

/* Evaluates multi-variant grouped or ungrouped aggregation (A0..A8) without LibTorch. */
int32_t tqex_grouped_agg_v2_eval_v1(const TqexTcrTableDesc *input_table,
                                    const TqexGroupAggPlanDesc *plan,
                                    TqexGroupAggResultDesc *result_inout,
                                    int32_t device_id);

/* Evaluates multi-variant grouped or ungrouped aggregation with inline E3 bytecode
 * filter/key/aggregate-input fusion (F1/F2), eliminating intermediate filter masks
 * and temporary expression columns for the 64-bit scalar E3 subset. */
int32_t tqex_grouped_agg_v2_eval_fused_v1(const TqexTcrTableDesc *input_table,
                                          const TqexGroupAggPlanDesc *plan,
                                          const TqexGroupFusedExprInput *fused_expr_or_null,
                                          TqexGroupAggResultDesc *result_inout,
                                          int32_t device_id);

/* Additive per-aggregate extension descriptor preserving TqexGroupAggSpec v1 layout. */
typedef struct TqexGroupAggExtSpec {
    uint32_t order_col_idx;   /* ordering key for ARG_MIN/MAX[_NULL] or x arg for CORR/COVAR (UINT32_MAX if unused) */
    uint8_t quantile_desc;    /* 1 iff QUANTILE_CONT/QUANTILE_DISC uses DESC order, 0 = ASC */
    uint8_t order_col_is_non_binary_collation; /* non-zero = fail closed on VARCHAR order key */
    uint8_t _pad[2];
    double quantile_q;        /* quantile fraction in [0.0, 1.0] (0.5 for MEDIAN) */
} TqexGroupAggExtSpec;

/* Evaluates grouped or ungrouped aggregation supporting extended ops 12..38
 * (ARG_MIN/ARG_MAX, BOOL_AND/BOOL_OR, BIT_AND/BIT_OR/BIT_XOR, SUM/AVG(DISTINCT),
 * QUANTILE_CONT/QUANTILE_DISC/MEDIAN, CORR/COVAR_POP/COVAR_SAMP, FIRST/ANY_VALUE/LAST,
 * FSUM/FAVG, discrete and calendar AVG, checked wide SUM/AVG, ARG_MIN_NULL/ARG_MAX_NULL) and full per-aggregate
 * FILTER bitmasks.
 * ext_specs_or_null: optional array [plan->num_aggs] of TqexGroupAggExtSpec. */
int32_t tqex_grouped_agg_v2_eval_ext_v1(const TqexTcrTableDesc *input_table,
                                        const TqexGroupAggPlanDesc *plan,
                                        const TqexGroupAggExtSpec *ext_specs_or_null,
                                        TqexGroupAggResultDesc *result_inout,
                                        int32_t device_id);

#ifdef __cplusplus
}
#endif

#endif /* TQEX_GROUPED_AGG_V2_C_API_H */
