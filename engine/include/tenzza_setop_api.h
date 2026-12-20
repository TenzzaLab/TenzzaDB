/* SPDX-License-Identifier: Apache-2.0
 * Pure-C11 ABI for GPU Bag/Set Operations (UNION, INTERSECT, EXCEPT) &
 * Composable Relational Filter/Project Execution.
 * Host-safe header: zero vendor GPU runtime, LibTorch, or DuckDB C++ types.
 */
#ifndef TENZZA_SETOP_API_H
#define TENZZA_SETOP_API_H

#include "tenzza_expr_api.h"
#include "tenzza_types.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TENZZA_SETOP_ABI_VERSION 1u
#define TENZZA_SETOP_MAX_COLS 16u

typedef enum TenzzaSetOpStatus {
    TENZZA_SETOP_OK = 0,
    TENZZA_SETOP_ERR_INVALID_ARG = -1,
    TENZZA_SETOP_ERR_UNSUPPORTED_OP = -2,
    TENZZA_SETOP_ERR_NON_BINARY_COLLATION = -4,
    TENZZA_SETOP_ERR_DEVICE_ALLOC = -5,
    TENZZA_SETOP_ERR_KERNEL_LAUNCH = -6,
    TENZZA_SETOP_ERR_BUFFER_TOO_SMALL = -7
} TenzzaSetOpStatus;

typedef enum TenzzaSetOpKind {
    TENZZA_SETOP_UNION = 0,
    TENZZA_SETOP_UNION_ALL = 1,
    TENZZA_SETOP_INTERSECT = 2,
    TENZZA_SETOP_INTERSECT_ALL = 3,
    TENZZA_SETOP_EXCEPT = 4,
    TENZZA_SETOP_EXCEPT_ALL = 5
} TenzzaSetOpKind;

typedef struct TenzzaSetOpSpec {
    int32_t setop_kind; /* TenzzaSetOpKind */
    uint32_t num_cols;  /* 1..16 */
    uint8_t collation_is_non_binary;
    uint8_t _pad[7];
} TenzzaSetOpSpec;

typedef struct TenzzaSetOpResult {
    uint64_t out_row_count;
    uint64_t capacity_rows;
    uint8_t *d_out_side;     /* 0 = lhs_table, 1 = rhs_table */
    uint32_t *d_out_row_ids; /* source row index in chosen side */
} TenzzaSetOpResult;

/* Returns TENZZA_SETOP_ABI_VERSION (1). */
uint32_t tenzza_setop_abi_version(void);

/* Evaluates UNION [ALL], INTERSECT [ALL], and EXCEPT [ALL] with NULL==NULL and NaN==NaN. */
int32_t tenzza_setop_eval(const TenzzaTableDesc *lhs_table,
                          const TenzzaTableDesc *rhs_table,
                          const TenzzaSetOpSpec *spec,
                          TenzzaSetOpResult *result_inout,
                          int32_t device_id);

/* Composable relational filter/projection stage returning surviving input row IDs. */
int32_t tenzza_ra_filter_project(const TenzzaTableDesc *input_table,
                                 const TenzzaExprProgramDesc *filter_pred_or_null,
                                 const uint32_t *project_col_idxs,
                                 uint32_t num_project_cols,
                                 uint32_t *d_surviving_row_ids_out,
                                 uint64_t *h_out_count,
                                 int32_t device_id);

#ifdef __cplusplus
}
#endif

#endif /* TENZZA_SETOP_API_H */
