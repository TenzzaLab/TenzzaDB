/* SPDX-License-Identifier: Apache-2.0
 * Pure-C ABI for Native Zero-LibTorch TCR Composable Relational Algebra,
 * Window Functions (TcrWindow), and Bag/Set Operations (TcrSetOps).
 */
#ifndef TQEX_TCR_RA_C_API_H
#define TQEX_TCR_RA_C_API_H

#include "tqex_expr_engine_c_api.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_TCR_RA_ABI_VERSION 1u
#define TQEX_TCR_RA_MAX_KEYS 16u

typedef enum TqexTcrRaStatus {
    TQEX_TCR_RA_OK = 0,
    TQEX_TCR_RA_ERR_INVALID_ARG = -1,
    TQEX_TCR_RA_ERR_UNSUPPORTED_OP = -2,
    /* Fail-closed status for GROUPS, bounded n PRECEDING/FOLLOWING, EXCLUDE, IGNORE NULLS, FILTER. */
    TQEX_TCR_RA_ERR_UNSUPPORTED_FRAME = -3,
    TQEX_TCR_RA_ERR_NON_BINARY_COLLATION = -4,
    TQEX_TCR_RA_ERR_DEVICE_ALLOC = -5,
    TQEX_TCR_RA_ERR_KERNEL_LAUNCH = -6,
    TQEX_TCR_RA_ERR_BUFFER_TOO_SMALL = -7,
    TQEX_TCR_RA_ERR_OVERFLOW = -8, /* Signed 128-bit SUM or AVG accumulator overflow. */
    TQEX_TCR_RA_ERR_OFFSET_OVERFLOW = -9, /* Signed BIGINT LAG/LEAD position overflow. */
    TQEX_TCR_RA_ERR_INTERVAL_OVERFLOW = -10,
    TQEX_TCR_RA_ERR_BUCKET_COUNT = -11,
} TqexTcrRaStatus;

typedef enum TqexTcrWindowFunc {
    TQEX_WIN_ROW_NUMBER = 0,
    TQEX_WIN_RANK = 1,
    TQEX_WIN_DENSE_RANK = 2,
    TQEX_WIN_LAG = 3,
    TQEX_WIN_LEAD = 4,
    TQEX_WIN_SUM_I128 = 5,
    TQEX_WIN_SUM_F64 = 6,
    TQEX_WIN_AVG = 7,  /* I64 -> I64 requests the discrete temporal mean; numeric results are floating point. */
    TQEX_WIN_MIN = 8,
    TQEX_WIN_MAX = 9,
    TQEX_WIN_COUNT = 10,
    TQEX_WIN_COUNT_STAR = 11,
    TQEX_WIN_FIRST_VALUE = 12,
    TQEX_WIN_LAST_VALUE = 13,
    /* Physical row selectors for eval_bounded_v1. The output is a zero-based
     * I32 input row ID. Missing rows use -1, a NULL dynamic offset uses -2.
     * value_col_idx names the signed I64 offsets or the extremum comparison key.
     * The caller gathers the original value and applies any default only to -1. */
    TQEX_WIN_LAG_ROW_ID = 14,
    TQEX_WIN_LEAD_ROW_ID = 15,
    TQEX_WIN_MIN_ROW_ID = 16,
    TQEX_WIN_MAX_ROW_ID = 17,
    TQEX_WIN_AVG_TIME_TZ = 18,  /* Packed I64 local time and offset -> UTC time with offset zero. */
    TQEX_WIN_AVG_INTERVAL = 19, /* I128 calendar payload with independent month/day/microsecond sums. */
    TQEX_WIN_PERCENT_RANK = 20, /* No value column; non-null F64 output. */
    TQEX_WIN_CUME_DIST = 21,    /* No value column; non-null F64 output. */
    TQEX_WIN_NTILE = 22,        /* Positive I64 bucket count per row, nullable I64 output. */
    TQEX_WIN_NTH_ROW_ID = 23,   /* One-based I64 position in each frame; I32 source ID or -1. */
} TqexTcrWindowFunc;

/* Explicitly distinguishes SQL window framing semantics and fails closed on unsupported frames. */
typedef enum TqexTcrWindowFrameKind {
    /* No ORDER BY or explicit UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING. */
    TQEX_WIN_FRAME_FULL_PARTITION = 0,
    /* ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW (row-by-row segmented scan). */
    TQEX_WIN_FRAME_ROWS_UNBOUNDED_TO_CURRENT = 1,
    /* RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW (peer-group broadcast via RLE). */
    TQEX_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT = 2,
    /* Unsupported framing (GROUPS, bounded RANGE, dynamic offsets, etc.) -> fail closed. */
    TQEX_WIN_FRAME_UNSUPPORTED = 3,
    /* ROWS BETWEEN start_bound AND end_bound with constant offsets. */
    TQEX_WIN_FRAME_ROWS_BOUNDED = 4,
} TqexTcrWindowFrameKind;

typedef enum TqexTcrWindowBoundKind {
    TQEX_WIN_BOUND_UNBOUNDED_PRECEDING = 0,
    TQEX_WIN_BOUND_PRECEDING = 1,
    TQEX_WIN_BOUND_CURRENT_ROW = 2,
    TQEX_WIN_BOUND_FOLLOWING = 3,
    TQEX_WIN_BOUND_UNBOUNDED_FOLLOWING = 4,
} TqexTcrWindowBoundKind;

typedef struct TqexTcrWindowBoundedFrameSpec {
    int32_t start_kind;   /* TqexTcrWindowBoundKind */
    int32_t end_kind;     /* TqexTcrWindowBoundKind */
    int64_t start_offset; /* non-negative offset for PRECEDING / FOLLOWING */
    int64_t end_offset;   /* non-negative offset for PRECEDING / FOLLOWING */
} TqexTcrWindowBoundedFrameSpec;

typedef struct TqexTcrWindowSpec {
    int32_t func_kind;  /* TqexTcrWindowFunc */
    int32_t frame_kind; /* TqexTcrWindowFrameKind */
    uint32_t num_partition_keys;
    uint32_t num_order_keys;
    uint32_t partition_col_idxs[TQEX_TCR_RA_MAX_KEYS];
    uint32_t order_col_idxs[TQEX_TCR_RA_MAX_KEYS];
    uint32_t order_flags[TQEX_TCR_RA_MAX_KEYS]; /* TqexTcrOrderFlags */
    uint32_t value_col_idx;
    uint32_t _pad0;
    int64_t lag_lead_offset;
    int64_t default_i64_or_bits;     /* default value for LAG/LEAD when has_default_value != 0 */
    uint8_t has_default_value;
    uint8_t has_exclude_clause;      /* non-zero -> TQEX_TCR_RA_ERR_UNSUPPORTED_FRAME */
    uint8_t ignore_nulls;            /* non-zero -> TQEX_TCR_RA_ERR_UNSUPPORTED_FRAME */
    uint8_t has_filter_clause;       /* non-zero -> TQEX_TCR_RA_ERR_UNSUPPORTED_FRAME */
    uint8_t collation_is_non_binary; /* non-zero -> TQEX_TCR_RA_ERR_NON_BINARY_COLLATION */
    uint8_t _pad1[3];
} TqexTcrWindowSpec;

typedef enum TqexTcrSetOpKind {
    TQEX_SETOP_UNION = 0,
    TQEX_SETOP_UNION_ALL = 1,
    TQEX_SETOP_INTERSECT = 2,
    TQEX_SETOP_INTERSECT_ALL = 3,
    TQEX_SETOP_EXCEPT = 4,
    TQEX_SETOP_EXCEPT_ALL = 5,
} TqexTcrSetOpKind;

typedef struct TqexTcrSetOpSpec {
    int32_t setop_kind; /* TqexTcrSetOpKind */
    uint32_t num_cols;  /* 1..16 */
    uint8_t collation_is_non_binary;
    uint8_t _pad[7];
} TqexTcrSetOpSpec;

typedef struct TqexTcrSetOpResult {
    uint64_t out_row_count;
    uint64_t capacity_rows;
    uint8_t *d_out_side;      /* 0 = lhs_table, 1 = rhs_table */
    uint32_t *d_out_row_ids;  /* source row index in chosen side */
} TqexTcrSetOpResult;

/* Returns TQEX_TCR_RA_ABI_VERSION (1). */
uint32_t tqex_tcr_ra_abi_version_v1(void);

/* Evaluates window functions in input row order (re-scattered via inverse permutation). */
int32_t tqex_tcr_window_eval_v1(const TqexTcrTableDesc *input_table,
                                const TqexTcrWindowSpec *spec,
                                TqexTcrColumnView *dst_out,
                                int32_t device_id);

/* Evaluates count > 0 fixed-width, non-bounded window outputs in input order. All specs
 * must reference the same partition and order columns and flags in the same input table.
 * specs and dst_out each contain count entries. Work buffers live only for this call. */
int32_t tqex_tcr_window_eval_batch_v1(const TqexTcrTableDesc *input_table,
                                      const TqexTcrWindowSpec *specs, uint32_t count,
                                      TqexTcrColumnView *dst_out, int32_t device_id);

/* Same-order windows with independent frame bounds. All arrays contain count
 * entries; bounds[i] is read only for ROWS_BOUNDED. The caller owns immutable
 * inputs and disjoint, fixed-width outputs. No state persists across calls. */
int32_t tqex_tcr_window_eval_frames_v1(const TqexTcrTableDesc *input_table,
                                       const TqexTcrWindowSpec *specs,
                                       const TqexTcrWindowBoundedFrameSpec *bounds,
                                       uint32_t count, TqexTcrColumnView *dst_out,
                                       int32_t device_id);

/* Evaluates window functions with explicit bounded ROWS frame bounds, FIRST_VALUE, LAST_VALUE. */
int32_t tqex_tcr_window_eval_bounded_v1(const TqexTcrTableDesc *input_table,
                                        const TqexTcrWindowSpec *spec,
                                        const TqexTcrWindowBoundedFrameSpec *bounds_or_null,
                                        TqexTcrColumnView *dst_out,
                                        int32_t device_id);

/* Fused QUALIFY ROW_NUMBER()/RANK()/DENSE_RANK() <= qualify_k (or < qualify_k when strict_lt != 0)
 * returning surviving original input row IDs without wide payload materialization.
 * Optional out_rank_col_or_null writes the matching rank values in surviving row order. */
int32_t tqex_tcr_window_qualify_topk_v1(const TqexTcrTableDesc *input_table,
                                        const TqexTcrWindowSpec *spec,
                                        int64_t qualify_k,
                                        uint8_t strict_lt,
                                        uint32_t *d_out_row_ids,
                                        uint64_t *h_out_count,
                                        TqexTcrColumnView *out_rank_col_or_null,
                                        int32_t device_id);

/* Evaluates UNION [ALL], INTERSECT [ALL], and EXCEPT [ALL] with NULL==NULL and NaN==NaN. */
int32_t tqex_tcr_setop_eval_v1(const TqexTcrTableDesc *lhs_table,
                               const TqexTcrTableDesc *rhs_table,
                               const TqexTcrSetOpSpec *spec,
                               TqexTcrSetOpResult *result_inout,
                               int32_t device_id);

/* Composable TCR filter/projection stage returning surviving input row IDs. */
int32_t tqex_tcr_ra_filter_project_v1(const TqexTcrTableDesc *input_table,
                                      const TqexExprProgramDesc *filter_pred_or_null,
                                      const uint32_t *project_col_idxs,
                                      uint32_t num_project_cols,
                                      uint32_t *d_surviving_row_ids_out,
                                      uint64_t *h_out_count,
                                      int32_t device_id);

#ifdef __cplusplus
}
#endif

#endif /* TQEX_TCR_RA_C_API_H */
