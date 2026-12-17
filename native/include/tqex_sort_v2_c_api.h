/* SPDX-License-Identifier: Apache-2.0
 * Pure-C ABI for General Unbounded Multi-Key Mixed-Type GPU Sort & Bounded TopN.
 * Supports INT/DECIMAL(38,s)/FLOAT (NaN > +Inf, -0.0 == +0.0)/DATE/VARCHAR
 * with per-key ASC/DESC and NULLS FIRST/NULLS LAST semantics (zero LibTorch).
 */
#ifndef TQEX_SORT_V2_C_API_H
#define TQEX_SORT_V2_C_API_H

#include "tqex_expr_engine_c_api.h"
#include "tqex_tcr_primitives_c_api.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_SORT_V2_ABI_VERSION 1u
#define TQEX_SORT_V2_MAX_KEYS 16u

typedef enum TqexSortV2Status {
    TQEX_SORT_OK = 0,
    TQEX_SORT_ERR_INVALID_ARG = -1,
    TQEX_SORT_ERR_UNSUPPORTED = -2,
    TQEX_SORT_ERR_NON_BINARY_COLLATION = -3,
    TQEX_SORT_ERR_DEVICE_ALLOC = -4,
    TQEX_SORT_ERR_KERNEL_LAUNCH = -5,
    TQEX_SORT_ERR_BUFFER_TOO_SMALL = -6,
} TqexSortV2Status;

typedef struct TqexSortKeySpec {
    uint32_t col_idx;
    uint32_t order_flags;            /* TqexTcrOrderFlags: ASC/DESC | NULLS_FIRST/LAST */
    uint8_t collation_is_non_binary; /* non-zero = fail closed on VARCHAR keys */
    uint8_t use_exact_lex_dict;      /* 1 iff column holds exact-lex uint32 dict codes */
    uint8_t _pad[2];
} TqexSortKeySpec;

typedef struct TqexSortPlanDesc {
    uint32_t num_keys;               /* 1..16 */
    uint8_t stable_tiebreak;         /* 1 = tiebreak equal keys by original row index */
    uint8_t has_limit;               /* 1 = emit slice [offset_m, offset_m + limit_k) */
    uint8_t _pad[2];
    uint64_t limit_k;
    uint64_t offset_m;
    const TqexSortKeySpec *keys;
} TqexSortPlanDesc;

/* Returns TQEX_SORT_V2_ABI_VERSION (1). */
uint32_t tqex_sort_v2_abi_version_v1(void);

/* Produces sorted row-ID permutation (full sort or bounded TopN with LIMIT/OFFSET). */
int32_t tqex_sort_v2_multi_key_v1(const TqexTcrTableDesc *input_table,
                                  const TqexSortPlanDesc *plan,
                                  uint32_t *d_out_row_ids,
                                  uint64_t *h_out_count,
                                  int32_t device_id);

/* Same as tqex_sort_v2_multi_key_v1, restricting input rows to those where
 * LSB-first bit `r` of `d_filter_bitmask_or_null` is 1 (all rows if NULL). */
int32_t tqex_sort_v2_multi_key_filtered_v1(const TqexTcrTableDesc *input_table,
                                           const TqexSortPlanDesc *plan,
                                           const uint64_t *d_filter_bitmask_or_null,
                                           uint32_t *d_out_row_ids,
                                           uint64_t *h_out_count,
                                           int32_t device_id);

/* F12: Multi-key GPU sort / bounded Top-N supporting inline E3 expression sort keys.
 * key_expr_progs_or_null: array of [plan->num_keys] pointers (NULL entry = plain column
 *   plan->keys[k].col_idx; non-NULL entry = E3 program evaluated over input_table
 *   for surviving rows before sorting/Top-N). */
int32_t tqex_sort_v2_multi_key_expr_filtered_v1(
    const TqexTcrTableDesc *input_table,
    const TqexSortPlanDesc *plan,
    const TqexExprProgramDesc *const *key_expr_progs_or_null,
    const uint64_t *d_filter_bitmask_or_null,
    uint32_t *d_out_row_ids,
    uint64_t *h_out_count,
    int32_t device_id);

#ifdef __cplusplus
}
#endif

#endif /* TQEX_SORT_V2_C_API_H */
