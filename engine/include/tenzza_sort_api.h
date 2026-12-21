/* SPDX-License-Identifier: Apache-2.0
 * Pure-C11 ABI for Multi-Key Mixed-Type GPU Sort & Bounded Top-N.
 * Supports INT/DECIMAL(38,s)/FLOAT (NaN > +Inf, -0.0 == +0.0)/DATE/VARCHAR
 * with per-key ASC/DESC and NULLS FIRST/NULLS LAST semantics.
 * Host-safe header: zero vendor GPU runtime, LibTorch, or DuckDB C++ types.
 */
#ifndef TENZZA_SORT_API_H
#define TENZZA_SORT_API_H

#include "tenzza_expr_api.h"
#include "tenzza_types.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TENZZA_SORT_ABI_VERSION 1u
#define TENZZA_SORT_MAX_KEYS 16u

typedef enum TenzzaSortStatus {
    TENZZA_SORT_OK = 0,
    TENZZA_SORT_ERR_INVALID_ARG = -1,
    TENZZA_SORT_ERR_UNSUPPORTED = -2,
    TENZZA_SORT_ERR_NON_BINARY_COLLATION = -3,
    TENZZA_SORT_ERR_DEVICE_ALLOC = -4,
    TENZZA_SORT_ERR_KERNEL_LAUNCH = -5,
    TENZZA_SORT_ERR_BUFFER_TOO_SMALL = -6
} TenzzaSortStatus;

typedef struct TenzzaSortKeySpec {
    uint32_t col_idx;
    uint32_t order_flags;            /* TenzzaOrderFlags: ASC/DESC | NULLS_FIRST/LAST */
    uint8_t collation_is_non_binary; /* non-zero = fail closed on VARCHAR keys */
    uint8_t use_exact_lex_dict;      /* 1 iff column holds exact-lex uint32 dict codes */
    uint8_t _pad[2];
} TenzzaSortKeySpec;

typedef struct TenzzaSortPlanDesc {
    uint32_t num_keys;               /* 1..16 */
    uint8_t stable_tiebreak;         /* 1 = tiebreak equal keys by original row index */
    uint8_t has_limit;               /* 1 = emit slice [offset_m, offset_m + limit_k) */
    uint8_t _pad[2];
    uint64_t limit_k;
    uint64_t offset_m;
    const TenzzaSortKeySpec *keys;
} TenzzaSortPlanDesc;

/* Returns TENZZA_SORT_ABI_VERSION (1). */
uint32_t tenzza_sort_abi_version(void);

/* Produces sorted row-ID permutation (full sort or bounded Top-N with LIMIT/OFFSET). */
int32_t tenzza_sort_multi_key(const TenzzaTableDesc *input_table,
                              const TenzzaSortPlanDesc *plan,
                              uint32_t *d_out_row_ids,
                              uint64_t *h_out_count,
                              int32_t device_id);

/* Multi-key GPU sort / bounded Top-N restricted to rows active in d_filter_bitmask_or_null. */
int32_t tenzza_sort_multi_key_filtered(const TenzzaTableDesc *input_table,
                                       const TenzzaSortPlanDesc *plan,
                                       const uint64_t *d_filter_bitmask_or_null,
                                       uint32_t *d_out_row_ids,
                                       uint64_t *h_out_count,
                                       int32_t device_id);

/* Multi-key GPU sort / bounded Top-N supporting inline E3 expression sort keys. */
int32_t tenzza_sort_multi_key_expr_filtered(
    const TenzzaTableDesc *input_table,
    const TenzzaSortPlanDesc *plan,
    const TenzzaExprProgramDesc *const *key_expr_progs_or_null,
    const uint64_t *d_filter_bitmask_or_null,
    uint32_t *d_out_row_ids,
    uint64_t *h_out_count,
    int32_t device_id);

/* --- M5 Zero-Materialization TinyAlu Sort-Key + Bounded Top-N C ABI --- */

/* Evaluates eligible key expressions via zero-CALL TinyAlu inline during bounded Top-N
 * (supporting multi-key tie-breakers and direct FIXED_COMP readers without materializing
 * intermediate key columns). Returns TENZZA_ERR_UNSUPPORTED if ineligible. */
int32_t tenzza_sort_tiny_alu_topn(const TenzzaTableDesc *input_table,
                                  const TenzzaSortPlanDesc *plan,
                                  const TenzzaExprProgramDesc *const *key_expr_progs_or_null,
                                  const uint64_t *d_filter_bitmask_or_null,
                                  uint32_t *d_out_row_ids,
                                  uint64_t *h_out_count,
                                  int32_t device_id);

#ifdef __cplusplus
}
#endif

#endif /* TENZZA_SORT_API_H */
