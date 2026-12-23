/* SPDX-License-Identifier: Apache-2.0
 * Pure-C11 ABI for Multi-Variant GPU Grouped/Ungrouped Aggregation (A0..A8, Extended Ops)
 * plus Relocated Resident Fixed-Column Aggregation Fast Paths.
 * Host-safe header: zero vendor GPU runtime, CUB, rocPRIM, LibTorch, or DuckDB C++ types.
 */
#ifndef TENZZA_AGG_API_H
#define TENZZA_AGG_API_H

#include "tenzza_expr_api.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TENZZA_AGG_ABI_VERSION 1u
#define TENZZA_AGG_MAX_KEYS 16u
#define TENZZA_AGG_MAX_AGGS 16u

typedef enum TenzzaAggStatus {
    TENZZA_AGG_OK = 0,
    TENZZA_AGG_ERR_INVALID_ARG = -1,
    TENZZA_AGG_ERR_UNSUPPORTED = -2,
    TENZZA_AGG_ERR_NON_BINARY_COLLATION = -3,
    TENZZA_AGG_ERR_DEVICE_ALLOC = -4,
    TENZZA_AGG_ERR_KERNEL_LAUNCH = -5,
    TENZZA_AGG_ERR_OVERFLOW = -6,
    TENZZA_AGG_ERR_BUFFER_TOO_SMALL = -7
} TenzzaAggStatus;

typedef enum TenzzaAggVariant {
    TENZZA_AGG_VARIANT_AUTO = 0,
    TENZZA_AGG_VARIANT_A0_TREE_RLE = 1,
    TENZZA_AGG_VARIANT_A1_SMEM_DIRECT = 2,
    TENZZA_AGG_VARIANT_A2_SMEM_SPILL = 3,
    TENZZA_AGG_VARIANT_A3_COMPRESSED_PREAGG = 4,
    TENZZA_AGG_VARIANT_A4_GLOBAL_HASH = 5,
    TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED = 6,
    TENZZA_AGG_VARIANT_A6_SORT_RADIX257 = 7,
    TENZZA_AGG_VARIANT_A7_BLOOM_TOPK = 8,
    TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT = 9,
    TENZZA_AGG_VARIANT_L2_RADIX = 10,
    TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT = 11
} TenzzaAggVariant;

typedef enum TenzzaAggOpKind {
    TENZZA_AGG_OP_COUNT_STAR = 0,
    TENZZA_AGG_OP_COUNT = 1,
    TENZZA_AGG_OP_SUM_I128 = 2,
    TENZZA_AGG_OP_SUM_F64 = 3,
    TENZZA_AGG_OP_AVG = 4,
    TENZZA_AGG_OP_MIN = 5,
    TENZZA_AGG_OP_MAX = 6,
    TENZZA_AGG_OP_COUNT_DISTINCT = 7,
    TENZZA_AGG_OP_VAR_SAMP = 8,
    TENZZA_AGG_OP_VAR_POP = 9,
    TENZZA_AGG_OP_STDDEV_SAMP = 10,
    TENZZA_AGG_OP_STDDEV_POP = 11,
    TENZZA_AGG_OP_ARG_MIN = 12,
    TENZZA_AGG_OP_ARG_MAX = 13,
    TENZZA_AGG_OP_BOOL_AND = 14,
    TENZZA_AGG_OP_BOOL_OR = 15,
    TENZZA_AGG_OP_BIT_AND = 16,
    TENZZA_AGG_OP_BIT_OR = 17,
    TENZZA_AGG_OP_BIT_XOR = 18,
    TENZZA_AGG_OP_SUM_DISTINCT = 19,
    TENZZA_AGG_OP_AVG_DISTINCT = 20,
    TENZZA_AGG_OP_QUANTILE_CONT = 21,
    TENZZA_AGG_OP_QUANTILE_DISC = 22,
    TENZZA_AGG_OP_CORR = 23,
    TENZZA_AGG_OP_COVAR_POP = 24,
    TENZZA_AGG_OP_COVAR_SAMP = 25,
    TENZZA_AGG_OP_FIRST = 26,
    TENZZA_AGG_OP_ANY_VALUE = 27,
    TENZZA_AGG_OP_LAST = 28,
    TENZZA_AGG_OP_FSUM = 29,
    TENZZA_AGG_OP_FAVG = 30,
    TENZZA_AGG_OP_AVG_DISCRETE = 31,
    TENZZA_AGG_OP_AVG_DISTINCT_DISCRETE = 32,
    TENZZA_AGG_OP_AVG_CHECKED_I128 = 33,
    TENZZA_AGG_OP_ARG_MIN_NULL = 34,
    TENZZA_AGG_OP_ARG_MAX_NULL = 35,
    TENZZA_AGG_OP_SUM_CHECKED_I128 = 36,
    TENZZA_AGG_OP_AVG_TIMETZ = 37,
    TENZZA_AGG_OP_AVG_INTERVAL = 38,
    TENZZA_AGG_OP_STRING_AGG = 39,
    TENZZA_AGG_OP_LIST_AGG = 40,
    TENZZA_AGG_OP_MULTI_QUANTILE_CONT = 41,
    TENZZA_AGG_OP_MULTI_QUANTILE_DISC = 42,
    TENZZA_AGG_OP_MODE = 43,
    TENZZA_AGG_OP_APPROX_COUNT_DISTINCT = 44,
    TENZZA_AGG_OP_PRODUCT = 45,
    TENZZA_AGG_OP_ENTROPY = 46
} TenzzaAggOpKind;

typedef enum TenzzaAggDistinctTier {
    TENZZA_AGG_DISTINCT_AUTO = 0,
    TENZZA_AGG_DISTINCT_BITSET = 1,
    TENZZA_AGG_DISTINCT_GROUP_HASH = 2,
    TENZZA_AGG_DISTINCT_SORT_DEDUP = 3
} TenzzaAggDistinctTier;

typedef struct TenzzaAggKeySpec {
    uint32_t col_idx;
    uint8_t is_expr;                  /* 1 iff computed from expr_program_or_null */
    uint8_t collation_is_non_binary;  /* non-zero = fail closed on VARCHAR keys */
    uint8_t seg_has_null;             /* 1 iff RLE segment may contain NULLs (gates A3) */
    uint8_t _pad;
    const TenzzaExprProgramDesc *expr_program_or_null;
    const uint32_t *d_rle_run_lengths_or_null;
    uint64_t rle_num_runs;
} TenzzaAggKeySpec;

typedef enum TenzzaAggValTransform {
    TENZZA_AGG_VAL_IDENTITY = 0,
    TENZZA_AGG_VAL_VARCHAR_CHAR_LEN = 1,
    TENZZA_AGG_VAL_VARCHAR_OCTET_LEN = 2
} TenzzaAggValTransform;

typedef struct TenzzaAggSpec {
    int32_t agg_op;                   /* TenzzaAggOpKind */
    uint32_t value_col_idx;           /* ignored for TENZZA_AGG_OP_COUNT_STAR */
    int32_t distinct_tier_hint;       /* TenzzaAggDistinctTier */
    uint8_t collation_is_non_binary;  /* mandatory fail-closed guard on VARCHAR MIN/MAX/DISTINCT */
    uint8_t has_filter_mask;          /* 1 iff d_filter_bitmask_or_null is active */
    uint8_t has_expr_input;           /* 1 iff expr_input_or_null computes aggregate input */
    uint8_t val_transform;            /* TenzzaAggValTransform */
    const uint64_t *d_filter_bitmask_or_null;
    const TenzzaExprProgramDesc *expr_input_or_null;
} TenzzaAggSpec;

typedef struct TenzzaAggPlanDesc {
    int32_t variant_hint;             /* TenzzaAggVariant */
    uint32_t num_keys;                /* 0 = ungrouped A0, 1..16 = grouped */
    uint32_t num_aggs;                /* 1..16 */
    uint32_t order_by_agg_idx;        /* aggregate index for A7 Top-K, or UINT32_MAX */
    uint8_t order_desc;               /* 1 = DESC, 0 = ASC for A7 */
    uint8_t has_limit;                /* 1 = bounded limit_k/offset_m */
    uint8_t _pad[2];
    uint64_t limit_k;
    uint64_t offset_m;
    uint64_t ndv_hint;                /* 0 = unknown */
    uint64_t vram_budget_bytes;       /* 0 = default */
    uint32_t partition_bits;          /* 0 = auto for A5 */
    uint32_t tile_rows;               /* 0 = auto streaming tile size for A5 */
    const TenzzaAggKeySpec *keys;
    const TenzzaAggSpec *aggs;
    const uint64_t *d_global_filter_bitmask_or_null;
} TenzzaAggPlanDesc;

typedef struct TenzzaAggResultDesc {
    uint64_t out_num_groups;
    uint64_t capacity_groups;
    int32_t executed_variant;         /* actual TenzzaAggVariant executed */
    uint32_t spill_triggered;         /* non-zero iff A2 adaptively spilled mid-scan */
    uint32_t partitions_processed;    /* partition count processed by A5 */
    uint32_t _pad;
    uint64_t peak_scratch_bytes;
    uint32_t *d_rep_row_ids_out;      /* representative input row ID per group [capacity] */
    TenzzaColumnView *out_key_cols;   /* optional caller-allocated key views [num_keys] */
    TenzzaColumnView *out_agg_cols;   /* caller-allocated aggregate output views [num_aggs] */
} TenzzaAggResultDesc;

typedef struct TenzzaAggFusedExprInput {
    const TenzzaExprProgramDesc *filter_prog_or_null;
    const TenzzaColumnView *filter_cols_or_null;
    uint32_t num_filter_cols;
    uint32_t flags; /* reserved, must be 0 */
    const TenzzaExprProgramDesc *const *key_progs_or_null;
    const TenzzaColumnView *const *key_prog_cols_or_null;
    const uint32_t *key_prog_num_cols_or_null;
    const TenzzaExprProgramDesc *const *agg_progs_or_null;
    const TenzzaColumnView *const *agg_prog_cols_or_null;
    const uint32_t *agg_prog_num_cols_or_null;
    uint32_t *d_overflow_flag_or_null;
    TenzzaStream stream_or_null;
} TenzzaAggFusedExprInput;

typedef struct TenzzaAggExtSpec {
    uint32_t order_col_idx;
    uint8_t quantile_desc;
    uint8_t order_col_is_non_binary_collation;
    uint8_t _pad[2];
    double quantile_q;
} TenzzaAggExtSpec;

/* Returns TENZZA_AGG_ABI_VERSION (1). */
uint32_t tenzza_agg_abi_version(void);

/* Evaluates multi-variant grouped or ungrouped aggregation (A0..A8). */
int32_t tenzza_agg_eval(const TenzzaTableDesc *input_table,
                        const TenzzaAggPlanDesc *plan,
                        TenzzaAggResultDesc *result_inout,
                        int32_t device_id);

/* Evaluates aggregation with inline E3 bytecode filter/key/aggregate-input fusion. */
int32_t tenzza_agg_eval_fused(const TenzzaTableDesc *input_table,
                              const TenzzaAggPlanDesc *plan,
                              const TenzzaAggFusedExprInput *fused_expr_or_null,
                              TenzzaAggResultDesc *result_inout,
                              int32_t device_id);

/* Evaluates extended ops 12..38 (ARG_MIN/MAX, QUANTILE, CORR/COVAR, FIRST/LAST, etc.). */
int32_t tenzza_agg_eval_ext(const TenzzaTableDesc *input_table,
                            const TenzzaAggPlanDesc *plan,
                            const TenzzaAggExtSpec *ext_specs_or_null,
                            TenzzaAggResultDesc *result_inout,
                            int32_t device_id);

/* ============================================================================
 * Resident GPU Column Store Fixed-Column Aggregation Fast Paths
 * (relocated out of TenzzaColumnStoreAPI so storage vtable has 0 operator slots).
 * ============================================================================ */

#define TENZZA_RES_MULTI_AGG_MAX_FILTERS 8
#define TENZZA_RES_MULTI_AGG_MAX_KEYS    2
#define TENZZA_RES_MULTI_AGG_MAX_AGGS    8

typedef enum TenzzaResAggPredOp {
    TENZZA_MA_PRED_EQ = 0,
    TENZZA_MA_PRED_NE = 1,
    TENZZA_MA_PRED_LT = 2,
    TENZZA_MA_PRED_LE = 3,
    TENZZA_MA_PRED_GT = 4,
    TENZZA_MA_PRED_GE = 5,
    TENZZA_MA_PRED_IS_NULL = 6,
    TENZZA_MA_PRED_IS_NOT_NULL = 7
} TenzzaResAggPredOp;

typedef enum TenzzaResAggKeyTransform {
    TENZZA_MA_KEY_IDENTITY = 0,
    TENZZA_MA_KEY_TS_HOUR = 1,
    TENZZA_MA_KEY_TS_MINUTE = 2,
    TENZZA_MA_KEY_DATE_DAY = 3,
    TENZZA_MA_KEY_DATE_MONTH = 4,
    TENZZA_MA_KEY_DATE_YEAR = 5,
    TENZZA_MA_KEY_COND_NE = 6,
    TENZZA_MA_KEY_COND_EQ = 7,
    TENZZA_MA_KEY_COND_GT = 8,
    TENZZA_MA_KEY_COND_GE = 9,
    TENZZA_MA_KEY_COND_LT = 10,
    TENZZA_MA_KEY_COND_LE = 11
} TenzzaResAggKeyTransform;

typedef enum TenzzaResAggKind {
    TENZZA_MA_AGG_COUNT_STAR = 0,
    TENZZA_MA_AGG_COUNT_NONNULL = 1,
    TENZZA_MA_AGG_SUM_I64 = 2,
    TENZZA_MA_AGG_AVG_I64 = 3,
    TENZZA_MA_AGG_MIN_I64 = 4,
    TENZZA_MA_AGG_MAX_I64 = 5,
    TENZZA_MA_AGG_SUM_COND_COUNT = 6,
    TENZZA_MA_AGG_COUNT_DISTINCT_I64 = 7
} TenzzaResAggKind;

typedef struct TenzzaResAggFilter {
    uint32_t col_id;
    int32_t pred_op; /* TenzzaResAggPredOp (0..7) */
    int64_t val;
} TenzzaResAggFilter;

typedef struct TenzzaResAggKey {
    uint32_t col_id;
    int32_t transform; /* TenzzaResAggKeyTransform (0..11) */
    int64_t cmp_val;
} TenzzaResAggKey;

typedef struct TenzzaResAggSpec {
    int32_t kind;    /* TenzzaResAggKind (0..7) */
    uint32_t col_id; /* unused (or TENZZA_NO_COL) for TENZZA_MA_AGG_COUNT_STAR */
    int32_t aux_op;
    int32_t _pad;
    int64_t aux_val;
} TenzzaResAggSpec;

typedef struct TenzzaFixedCountRow {
    int64_t key;
    uint64_t count;
    int32_t is_null;
    int32_t _pad;
} TenzzaFixedCountRow;

/* General Resident GPU Grouped Fixed Multi-Agg Operator. */
int32_t tenzza_agg_res_fixed_multi(uint64_t table_hash,
                                   uint64_t row_count,
                                   const TenzzaResAggFilter *filters,
                                   int32_t num_filters,
                                   const TenzzaResAggKey *keys,
                                   int32_t num_keys,
                                   const TenzzaResAggSpec *aggs,
                                   int32_t num_aggs,
                                   int64_t *out_keys,
                                   uint8_t *out_key_nulls,
                                   uint64_t *out_agg_lo,
                                   int64_t *out_agg_hi,
                                   int64_t *out_agg_cnt,
                                   int32_t max_out,
                                   int32_t *out_num_groups);

/* Resident GPU Fixed Key Group-By COUNT(*) Top-N fast path (COL_FIXED & COL_FIXED_COMP). */
int32_t tenzza_agg_res_fixed_count_topn(uint64_t table_hash,
                                        uint64_t row_count,
                                        uint32_t col_idx,
                                        int32_t has_filter_ne,
                                        int64_t filter_ne_val,
                                        uint32_t window,
                                        TenzzaFixedCountRow *out,
                                        uint32_t *written);

/* Resident GPU Exact COUNT(DISTINCT int64) fast path (COL_FIXED & COL_FIXED_COMP). */
int32_t tenzza_agg_res_distinct_i64(uint64_t table_hash,
                                    uint64_t row_count,
                                    uint32_t col_idx,
                                    uint64_t *distinct_out);

/* --- M4 Tier-1 STRING_AGG / LIST_AGG / ARRAY_AGG & Multi-Point QUANTILE / MODE C ABI --- */

#define TENZZA_AGG_MAX_ORDER_KEYS 4u

typedef struct TenzzaStringListAggSpec {
    uint64_t row_count;
    uint64_t num_groups;                  /* 1 for ungrouped, G for grouped */
    const uint32_t *d_group_ids_or_null;  /* NULL when num_groups == 1 (ungrouped) */
    const uint64_t *d_filter_bits_or_null;/* optional per-row FILTER (WHERE ...) bitmask */
    const TenzzaColumnView *value_col;    /* VARCHAR for STRING_AGG; any scalar for LIST/ARRAY_AGG */
    uint32_t num_order_cols;              /* 0..4 optional ORDER BY inside aggregate */
    uint8_t is_distinct;                  /* 1 = DISTINCT within each group */
    uint8_t is_list_output;               /* 0 = STRING_AGG (flat VARCHAR), 1 = LIST_AGG (NESTED_LIST) */
    uint8_t sep_is_null;                  /* 1 = NULL separator for STRING_AGG */
    uint8_t preserve_null_elements;       /* 1 = ARRAY_AGG/LIST keeps NULL values, 0 = skip NULLs */
    const TenzzaColumnView *order_cols;   /* array of num_order_cols views (or NULL) */
    uint32_t order_flags[TENZZA_AGG_MAX_ORDER_KEYS]; /* TenzzaOrderFlags per order key */
    const char *h_sep_or_null;            /* delimiter bytes for STRING_AGG */
    uint32_t sep_len;
    uint32_t _pad0;
} TenzzaStringListAggSpec;

typedef enum TenzzaMultiQuantileModeKind {
    TENZZA_MQM_QUANTILE_CONT_LIST = 0,
    TENZZA_MQM_QUANTILE_DISC_LIST = 1,
    TENZZA_MQM_MODE = 2
} TenzzaMultiQuantileModeKind;

typedef struct TenzzaMultiQuantileModeSpec {
    uint64_t row_count;
    uint64_t num_groups;                  /* 1 for ungrouped, G for grouped */
    const uint32_t *d_group_ids_or_null;  /* NULL when num_groups == 1 */
    const uint64_t *d_filter_bits_or_null;/* optional FILTER (WHERE ...) bitmask */
    const TenzzaColumnView *value_col;    /* input values (fixed/float/double/varchar) */
    int32_t mode_kind;                    /* TenzzaMultiQuantileModeKind */
    uint32_t num_quantiles;               /* >0 for MULTI_QUANTILE, 0 for MODE */
    const double *h_quantiles_or_null;    /* host array of num_quantiles probabilities in [0,1] */
} TenzzaMultiQuantileModeSpec;

/* Evaluates STRING_AGG / LIST_AGG / ARRAY_AGG (with optional ORDER BY & DISTINCT) on GPU
 * via branch-free radix_sort + dedup + prefix_sum + scatter.
 * Free output buffers via tenzza_agg_free_nested_output. */
int32_t tenzza_agg_string_list_eval(const TenzzaStringListAggSpec *spec,
                                    TenzzaColumnView *dst_out,
                                    int32_t device_id);

/* Evaluates multi-point QUANTILE_CONT/DISC(x, [...]) (emitting NESTED_LIST) or MODE(x) on GPU.
 * Free output buffers via tenzza_agg_free_nested_output. */
int32_t tenzza_agg_multi_quantile_mode_eval(const TenzzaMultiQuantileModeSpec *spec,
                                            TenzzaColumnView *dst_out,
                                            int32_t device_id);

/* Releases GPU buffers & nested child descriptors allocated by tenzza_agg_string_list_eval
 * or tenzza_agg_multi_quantile_mode_eval. Safe no-op on empty/zeroed views. */
void tenzza_agg_free_nested_output(TenzzaColumnView *col_view, int32_t device_id);

/* --- M5 Single-Pass L2-Radix + 64b/256b Bitmask Distinct C ABI --- */

typedef struct TenzzaBitmaskDistinctHint {
    int64_t min_val;            /* Inclusive minimum value of distinct column (from RG stats) */
    int64_t max_val;            /* Inclusive maximum value of distinct column (from RG stats) */
    uint32_t agg_index;         /* Index into plan->aggs[] that is COUNT(DISTINCT ...) */
    uint16_t max_span;          /* 64 (1x u64 word) or 256 (4x u64 words) */
    uint8_t is_signed;          /* 1 = signed int64/date/int, 0 = unsigned uint64 */
    uint8_t stats_verified;     /* 1 = min_val..max_val guaranteed valid for all active rows */
    uint64_t flags;             /* Reserved (0) */
} TenzzaBitmaskDistinctHint;    /* 32 bytes */

#if defined(__cplusplus) && (__cplusplus >= 201103L)
static_assert(sizeof(TenzzaBitmaskDistinctHint) == 32u,
              "TenzzaBitmaskDistinctHint must be 32 bytes");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(TenzzaBitmaskDistinctHint) == 32u,
               "TenzzaBitmaskDistinctHint must be 32 bytes");
#endif

/* Single-pass L2-radix partitioned grouped aggregation fused with 64b/256b per-group
 * bitmask COUNT(DISTINCT ...) when distinct domain span <= 64 or <= 256.
 * Returns TENZZA_AGG_ERR_UNSUPPORTED if plan or hint is ineligible (caller falls back). */
int32_t tenzza_agg_l2_radix_bitmask_eval(const TenzzaTableDesc *table,
                                         const TenzzaAggPlanDesc *plan,
                                         const TenzzaBitmaskDistinctHint *hints,
                                         uint32_t num_hints,
                                         TenzzaAggResultDesc *result_inout,
                                         int32_t device_id);

struct TenzzaJoinBloomFilterHandle;

/* Whole-stage E5 fused aggregation with optional live Join SIP Bloom pushdown.
 * Falls back cleanly to tenzza_agg_eval_fused when sip_bloom_or_null == NULL or unsupported. */
int32_t tenzza_agg_eval_fused_sip(const TenzzaTableDesc *table,
                                  const TenzzaAggPlanDesc *plan,
                                  const TenzzaAggFusedExprInput *fused_expr_or_null,
                                  const struct TenzzaJoinBloomFilterHandle *sip_bloom_or_null,
                                  uint32_t sip_key_col_idx,
                                  TenzzaAggResultDesc *result_inout,
                                  int32_t device_id);

#ifdef __cplusplus
}
#endif

#endif /* TENZZA_AGG_API_H */
