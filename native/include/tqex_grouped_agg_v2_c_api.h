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

typedef struct TqexGroupAggSpec {
    int32_t agg_op;                   /* TqexGroupAggOpKind */
    uint32_t value_col_idx;           /* ignored for TQEX_GAGG_OP_COUNT_STAR */
    int32_t distinct_tier_hint;       /* TqexGroupAggDistinctTier */
    uint8_t collation_is_non_binary;  /* mandatory fail-closed guard on VARCHAR MIN/MAX/DISTINCT */
    uint8_t has_filter_mask;          /* 1 iff d_filter_bitmask_or_null is active */
    uint8_t has_expr_input;           /* 1 iff expr_input_or_null computes aggregate input */
    uint8_t _pad;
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

/* Returns TQEX_GROUPED_AGG_V2_ABI_VERSION (1). */
uint32_t tqex_grouped_agg_v2_abi_version_v1(void);

/* Evaluates multi-variant grouped or ungrouped aggregation (A0..A8) without LibTorch. */
int32_t tqex_grouped_agg_v2_eval_v1(const TqexTcrTableDesc *input_table,
                                    const TqexGroupAggPlanDesc *plan,
                                    TqexGroupAggResultDesc *result_inout,
                                    int32_t device_id);

#ifdef __cplusplus
}
#endif

#endif /* TQEX_GROUPED_AGG_V2_C_API_H */
