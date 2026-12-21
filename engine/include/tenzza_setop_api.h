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


/* ============================================================================
 * M6.3 GPU Vector Distance, SQL-Filtered Exact Top-K & IVF-PQ ANN Search
 * ============================================================================ */

typedef enum TenzzaVectorMetricKind {
    TENZZA_VEC_METRIC_L2 = 0,          /* array_distance: sqrt(sum((a-b)^2)) */
    TENZZA_VEC_METRIC_L2_SQ = 1,       /* squared Euclidean */
    TENZZA_VEC_METRIC_COSINE_SIM = 2,  /* array_cosine_similarity: dot/(||a||*||b||) */
    TENZZA_VEC_METRIC_COSINE_DIST = 3, /* 1.0 - cosine_sim */
    TENZZA_VEC_METRIC_INNER_PROD = 4   /* array_inner_product: sum(a*b) */
} TenzzaVectorMetricKind;

typedef struct TenzzaVectorSearchSpec {
    int32_t metric_kind;       /* TenzzaVectorMetricKind */
    uint32_t vector_dim;       /* D >= 1 (e.g. 64, 128, 384, 768, 1536) */
    uint32_t top_k;            /* Exact Top-K count (0 => full distance column) */
    uint8_t descending;        /* 1 for cosine_sim / inner_prod Top-K, 0 for L2 / cosine_dist */
    uint8_t _pad[3];
    const float *h_query_vec;  /* Host query vector float[vector_dim] (NULL for col-vs-col) */
    const uint64_t *d_filter_bits_or_null; /* Optional SQL WHERE bitmask for pre-filtered Top-K */
} TenzzaVectorSearchSpec;      /* 32 bytes */

typedef struct TenzzaIvfPqParams {
    uint32_t vector_dim;       /* D, divisible by pq_m */
    uint32_t num_lists;        /* nlist (e.g. 64..4096) */
    uint32_t pq_m;             /* Number of PQ sub-quantizers (e.g. 8, 16, 32, 64) */
    uint32_t pq_ksub;          /* Centroids per sub-space (fixed 256 -> uint8 codes) */
    uint32_t nprobe;           /* Lists probed per query */
    uint32_t kmeans_iters;     /* Training iterations (default 10) */
} TenzzaIvfPqParams;           /* 24 bytes */

#if defined(__cplusplus) && (__cplusplus >= 201103L)
static_assert(sizeof(TenzzaVectorSearchSpec) == 32u, "TenzzaVectorSearchSpec must be 32 bytes");
static_assert(sizeof(TenzzaIvfPqParams) == 24u, "TenzzaIvfPqParams must be 24 bytes");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(TenzzaVectorSearchSpec) == 32u, "TenzzaVectorSearchSpec must be 32 bytes");
_Static_assert(sizeof(TenzzaIvfPqParams) == 24u, "TenzzaIvfPqParams must be 24 bytes");
#endif

typedef void *TenzzaIvfPqHandle;

/* Computes row-wise distance between FIXED_VECTOR col A and either col B or spec->h_query_vec. */
int32_t tenzza_vector_distance_eval(const TenzzaColumnView *vec_col_a,
                                    const TenzzaColumnView *vec_col_b_or_null,
                                    const TenzzaVectorSearchSpec *spec,
                                    TenzzaColumnView *dst_dist_out,
                                    int32_t device_id);

/* SQL-filtered exact GPU Top-K vector search: outputs top-K (row_ids, distances). */
int32_t tenzza_vector_topk_eval(const TenzzaColumnView *vec_col,
                                const TenzzaVectorSearchSpec *spec,
                                uint32_t *d_out_row_ids,
                                float *d_out_scores,
                                uint64_t *h_out_count,
                                int32_t device_id);

int32_t tenzza_vector_ivfpq_build(const TenzzaColumnView *vec_col,
                                  const TenzzaIvfPqParams *params,
                                  TenzzaIvfPqHandle *handle_out,
                                  int32_t device_id);

int32_t tenzza_vector_ivfpq_search(TenzzaIvfPqHandle handle,
                                   const TenzzaVectorSearchSpec *spec,
                                   uint32_t nprobe,
                                   uint32_t *d_out_row_ids,
                                   float *d_out_scores,
                                   uint64_t *h_out_count,
                                   int32_t device_id);

void tenzza_vector_ivfpq_destroy(TenzzaIvfPqHandle handle);

#ifdef __cplusplus
}
#endif

#endif /* TENZZA_SETOP_API_H */
