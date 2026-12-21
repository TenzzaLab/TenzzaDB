/* SPDX-License-Identifier: Apache-2.0
 * Pure-C11 ABI for GPU Window Functions & QUALIFY Top-K Execution.
 * Host-safe header: zero vendor GPU runtime, LibTorch, or DuckDB C++ types.
 */
#ifndef TENZZA_WINDOW_API_H
#define TENZZA_WINDOW_API_H

#include "tenzza_types.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TENZZA_WINDOW_ABI_VERSION 1u
#define TENZZA_WINDOW_MAX_KEYS 16u

typedef enum TenzzaWindowStatus {
    TENZZA_WIN_OK = 0,
    TENZZA_WIN_ERR_INVALID_ARG = -1,
    TENZZA_WIN_ERR_UNSUPPORTED_OP = -2,
    TENZZA_WIN_ERR_UNSUPPORTED_FRAME = -3,
    TENZZA_WIN_ERR_NON_BINARY_COLLATION = -4,
    TENZZA_WIN_ERR_DEVICE_ALLOC = -5,
    TENZZA_WIN_ERR_KERNEL_LAUNCH = -6,
    TENZZA_WIN_ERR_BUFFER_TOO_SMALL = -7,
    TENZZA_WIN_ERR_OVERFLOW = -8,
    TENZZA_WIN_ERR_OFFSET_OVERFLOW = -9,
    TENZZA_WIN_ERR_INTERVAL_OVERFLOW = -10,
    TENZZA_WIN_ERR_BUCKET_COUNT = -11
} TenzzaWindowStatus;

typedef enum TenzzaWindowFunc {
    TENZZA_WIN_ROW_NUMBER = 0,
    TENZZA_WIN_RANK = 1,
    TENZZA_WIN_DENSE_RANK = 2,
    TENZZA_WIN_LAG = 3,
    TENZZA_WIN_LEAD = 4,
    TENZZA_WIN_SUM_I128 = 5,
    TENZZA_WIN_SUM_F64 = 6,
    TENZZA_WIN_AVG = 7,
    TENZZA_WIN_MIN = 8,
    TENZZA_WIN_MAX = 9,
    TENZZA_WIN_COUNT = 10,
    TENZZA_WIN_COUNT_STAR = 11,
    TENZZA_WIN_FIRST_VALUE = 12,
    TENZZA_WIN_LAST_VALUE = 13,
    TENZZA_WIN_LAG_ROW_ID = 14,
    TENZZA_WIN_LEAD_ROW_ID = 15,
    TENZZA_WIN_MIN_ROW_ID = 16,
    TENZZA_WIN_MAX_ROW_ID = 17,
    TENZZA_WIN_AVG_TIME_TZ = 18,
    TENZZA_WIN_AVG_INTERVAL = 19,
    TENZZA_WIN_PERCENT_RANK = 20,
    TENZZA_WIN_CUME_DIST = 21,
    TENZZA_WIN_NTILE = 22,
    TENZZA_WIN_NTH_ROW_ID = 23
} TenzzaWindowFunc;

typedef enum TenzzaWindowFrameKind {
    TENZZA_WIN_FRAME_FULL_PARTITION = 0,
    TENZZA_WIN_FRAME_ROWS_UNBOUNDED_TO_CURRENT = 1,
    TENZZA_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT = 2,
    TENZZA_WIN_FRAME_UNSUPPORTED = 3,
    TENZZA_WIN_FRAME_ROWS_BOUNDED = 4,
    TENZZA_WIN_FRAME_RANGE_BOUNDED = 5,
    TENZZA_WIN_FRAME_GROUPS_BOUNDED = 6
} TenzzaWindowFrameKind;

typedef enum TenzzaWindowExcludeKind {
    TENZZA_WIN_EXCLUDE_NO_OTHERS = 0,
    TENZZA_WIN_EXCLUDE_CURRENT_ROW = 1,
    TENZZA_WIN_EXCLUDE_GROUP = 2,
    TENZZA_WIN_EXCLUDE_TIES = 3
} TenzzaWindowExcludeKind;

typedef enum TenzzaWindowBoundKind {
    TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING = 0,
    TENZZA_WIN_BOUND_PRECEDING = 1,
    TENZZA_WIN_BOUND_CURRENT_ROW = 2,
    TENZZA_WIN_BOUND_FOLLOWING = 3,
    TENZZA_WIN_BOUND_UNBOUNDED_FOLLOWING = 4
} TenzzaWindowBoundKind;

typedef struct TenzzaWindowBoundedFrameSpec {
    int32_t start_kind;   /* TenzzaWindowBoundKind */
    int32_t end_kind;     /* TenzzaWindowBoundKind */
    int64_t start_offset; /* non-negative offset for PRECEDING / FOLLOWING */
    int64_t end_offset;   /* non-negative offset for PRECEDING / FOLLOWING */
} TenzzaWindowBoundedFrameSpec;

typedef struct TenzzaWindowSpec {
    int32_t func_kind;  /* TenzzaWindowFunc */
    int32_t frame_kind; /* TenzzaWindowFrameKind */
    uint32_t num_partition_keys;
    uint32_t num_order_keys;
    uint32_t partition_col_idxs[TENZZA_WINDOW_MAX_KEYS];
    uint32_t order_col_idxs[TENZZA_WINDOW_MAX_KEYS];
    uint32_t order_flags[TENZZA_WINDOW_MAX_KEYS]; /* TenzzaOrderFlags */
    uint32_t value_col_idx;
    uint32_t _pad0;
    int64_t lag_lead_offset;
    int64_t default_i64_or_bits;
    uint8_t has_default_value;
    uint8_t has_exclude_clause;
    uint8_t ignore_nulls;
    uint8_t has_filter_clause;
    uint8_t collation_is_non_binary;
    uint8_t _pad1[3];
} TenzzaWindowSpec;

/* Returns TENZZA_WINDOW_ABI_VERSION (1). */
uint32_t tenzza_window_abi_version(void);

/* Evaluates a single window function in input row order. */
int32_t tenzza_window_eval(const TenzzaTableDesc *input_table,
                           const TenzzaWindowSpec *spec,
                           TenzzaColumnView *dst_out,
                           int32_t device_id);

/* Evaluates count > 0 fixed-width non-bounded window outputs sharing partition & order keys. */
int32_t tenzza_window_eval_batch(const TenzzaTableDesc *input_table,
                                 const TenzzaWindowSpec *specs,
                                 uint32_t count,
                                 TenzzaColumnView *dst_out,
                                 int32_t device_id);

/* Same-order windows with independent frame bounds. */
int32_t tenzza_window_eval_frames(const TenzzaTableDesc *input_table,
                                  const TenzzaWindowSpec *specs,
                                  const TenzzaWindowBoundedFrameSpec *bounds,
                                  uint32_t count,
                                  TenzzaColumnView *dst_out,
                                  int32_t device_id);

/* Evaluates window functions with explicit bounded ROWS frame bounds, FIRST_VALUE, LAST_VALUE. */
int32_t tenzza_window_eval_bounded(const TenzzaTableDesc *input_table,
                                   const TenzzaWindowSpec *spec,
                                   const TenzzaWindowBoundedFrameSpec *bounds_or_null,
                                   TenzzaColumnView *dst_out,
                                   int32_t device_id);

/* Fused QUALIFY ROW_NUMBER()/RANK()/DENSE_RANK() <= qualify_k (or < qualify_k when strict_lt != 0). */
int32_t tenzza_window_qualify_topk(const TenzzaTableDesc *input_table,
                                   const TenzzaWindowSpec *spec,
                                   int64_t qualify_k,
                                   uint8_t strict_lt,
                                   uint32_t *d_out_row_ids,
                                   uint64_t *h_out_count,
                                   TenzzaColumnView *out_rank_col_or_null,
                                   int32_t device_id);

/* --- M4 100% Standard SQL Window Closure (Bounded RANGE/GROUPS, EXCLUDE, IGNORE NULLS, FILTER) --- */

typedef struct TenzzaWindowExtFrameSpec {
    int32_t start_kind;                   /* TenzzaWindowBoundKind */
    int32_t end_kind;                     /* TenzzaWindowBoundKind */
    int32_t exclude_kind;                 /* TenzzaWindowExcludeKind */
    uint8_t ignore_nulls;                 /* 1 = RESPECT/IGNORE NULLS for LAG/LEAD/FIRST/LAST/NTH */
    uint8_t offset_is_float;              /* 1 = use start_offset_f64 / end_offset_f64 for RANGE */
    uint8_t has_filter;                   /* 1 = apply d_filter_valid_bits_or_null to aggregates */
    uint8_t _pad0;
    int64_t start_offset_i64;             /* non-negative offset for ROWS/GROUPS/integral RANGE */
    int64_t end_offset_i64;               /* non-negative offset for ROWS/GROUPS/integral RANGE */
    double start_offset_f64;              /* non-negative offset for float/double RANGE */
    double end_offset_f64;                /* non-negative offset for float/double RANGE */
    const uint64_t *d_filter_valid_bits_or_null; /* device bitmask for FILTER (WHERE ...) */
} TenzzaWindowExtFrameSpec;

/* Evaluates full standard SQL windows via branch-free Primitives:
 * bounded RANGE BETWEEN (O(N) two-pointer), GROUPS frames, EXCLUDE {CURRENT ROW, GROUP, TIES},
 * IGNORE NULLS, and Window FILTER (WHERE ...). */
int32_t tenzza_window_eval_general(const TenzzaTableDesc *input_table,
                                   const TenzzaWindowSpec *spec,
                                   const TenzzaWindowExtFrameSpec *ext_frame,
                                   TenzzaColumnView *dst_out,
                                   int32_t device_id);

#ifdef __cplusplus
}
#endif

#endif /* TENZZA_WINDOW_API_H */
