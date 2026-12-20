/* SPDX-License-Identifier: Apache-2.0
 * Pure-C ABI for Zero-LibTorch Multi-Variant Complex Hash/Range/NLJ Join (J1..J6).
 * Supports dynamic core hash keys and up to 16 specialized keys across heterogeneous
 * string encodings, all 8 SQL join kinds,
 * IS NOT DISTINCT FROM, inline residual ExprProgram, Blocked Bloom pushdown,
 * zero-materialization Probe->Expr->Agg sinks, and SINGLE multi-match error reporting.
 */
#ifndef TQEX_HASH_JOIN_V2_C_API_H
#define TQEX_HASH_JOIN_V2_C_API_H

#include "tqex_expr_engine_c_api.h"
#include "tqex_grouped_agg_v2_c_api.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_HASH_JOIN_V2_ABI_VERSION 1u
/* Fixed capacity of specialized J4..J6 and Bloom bundles. Core J1..J3 use spans. */
#define TQEX_HASH_JOIN_MAX_KEYS 16u
#define TQEX_HASH_JOIN_MAX_CHAIN_DEPTH 8u

typedef enum TqexHashJoinV2Status {
    TQEX_JOIN_OK = 0,
    TQEX_JOIN_ERR_INVALID_ARG = -1,
    TQEX_JOIN_ERR_UNSUPPORTED = -2,
    TQEX_JOIN_ERR_NON_BINARY_COLLATION = -3,
    TQEX_JOIN_ERR_DEVICE_ALLOC = -4,
    /* Raised on SINGLE join when a probe row matches > 1 build row -> InvalidInputException. */
    TQEX_JOIN_SINGLE_MULTI_MATCH = -5,
    TQEX_JOIN_ERR_KERNEL_LAUNCH = -6,
    TQEX_JOIN_ERR_BUFFER_TOO_SMALL = -7,
    TQEX_JOIN_ERR_EXPR_OVERFLOW = -8,
} TqexHashJoinV2Status;

typedef enum TqexJoinKind {
    TQEX_JOIN_INNER = 0,
    TQEX_JOIN_LEFT = 1,
    TQEX_JOIN_RIGHT = 2,
    TQEX_JOIN_FULL = 3,
    TQEX_JOIN_SEMI = 4,
    TQEX_JOIN_ANTI = 5,
    TQEX_JOIN_MARK = 6,
    TQEX_JOIN_SINGLE = 7,
} TqexJoinKind;

typedef enum TqexJoinVariant {
    TQEX_JOIN_VARIANT_AUTO = 0,
    TQEX_JOIN_VARIANT_J1_SMEM_BROADCAST = 1,
    TQEX_JOIN_VARIANT_J2_CHAINED_PROBE = 2,
    TQEX_JOIN_VARIANT_J3_RADIX_PARTITIONED = 3,
    TQEX_JOIN_VARIANT_J4_SEMI_BLOOM = 4,
    TQEX_JOIN_VARIANT_J5_RANGE_NLJ = 5,
    TQEX_JOIN_VARIANT_J6_SKEW_COOP = 6,
} TqexJoinVariant;

typedef enum TqexJoinRangeOp {
    TQEX_JOIN_CMP_EQ = 0,
    TQEX_JOIN_CMP_LT = 1,
    TQEX_JOIN_CMP_LE = 2,
    TQEX_JOIN_CMP_GT = 3,
    TQEX_JOIN_CMP_GE = 4,
    TQEX_JOIN_CMP_NEQ = 5,
} TqexJoinRangeOp;

typedef struct TqexJoinKeySpec {
    uint32_t build_col_idx;
    uint32_t probe_col_idx;
    uint8_t is_not_distinct_from;    /* NULL-safe EQ or NEQ for this key, including beyond the mask */
    uint8_t collation_is_non_binary; /* non-zero = fail closed on VARCHAR keys */
    uint8_t cmp_op;                  /* TqexJoinRangeOp (default TQEX_JOIN_CMP_EQ) */
    uint8_t has_expr_key;            /* 1 iff key is evaluated via ExprProgramDesc */
    const TqexExprProgramDesc *build_expr_or_null;
    const TqexExprProgramDesc *probe_expr_or_null;
} TqexJoinKeySpec;

/* Device-resident L2 Blocked Bloom filter + optional I64 ZoneMap pushdown handle. */
typedef struct TqexJoinBloomFilterHandle {
    void *d_bloom_words;             /* uint32_t[num_blocks * 16] (512-bit cache-line blocks) */
    uint64_t num_blocks;
    uint64_t build_row_count;
    uint8_t has_i64_zonemap;
    uint8_t bloom_fp_pct;            /* Empirical Bloom FP rate 0..100 (0 = low/unknown) */
    uint8_t _pad[6];
    int64_t min_i64;
    int64_t max_i64;
    int32_t device_id;
    uint32_t _pad2;
} TqexJoinBloomFilterHandle;

/* Optional TqexJoinPlanDesc::plan_flags bits (zero-initialized by legacy callers). */
#define TQEX_JOIN_PLAN_FLAG_BITMASK_OUT 0x01u        /* SEMI/ANTI: emit 1-bit/row mask in d_mark_valid_bits_out */
#define TQEX_JOIN_PLAN_FLAG_PROBE_FILTER_MASK 0x02u  /* Input probe bitmask in d_mark_valid_bits_out */
#define TQEX_JOIN_PLAN_FLAG_BUILD_DEDUP 0x04u        /* Hint: build keys may be deduplicated */

typedef struct TqexJoinPlanDesc {
    int32_t join_kind;               /* TqexJoinKind */
    int32_t variant_hint;            /* TqexJoinVariant */
    uint32_t num_keys;               /* 0 for pure NLJ (J5), 1..16 for spec, dynamic for core hash */
    uint32_t is_not_distinct_from_mask; /* Optional first 32 keys; per-key flags cover the whole span */
    uint32_t skew_chain_threshold;   /* default 64 for J6 warp-cooperative probe */
    uint32_t partition_bits;         /* 0 = auto for J3 radix partitioned join */
    uint64_t vram_budget_bytes;      /* 0 = default */
    uint64_t max_output_pairs;       /* 0 = caller capacity */
    const TqexJoinKeySpec *keys;
    /* Optional residual non-equi predicate evaluated over combined (build..., probe...) inputs. */
    const TqexExprProgramDesc *residual_expr_or_null;
    /* Optional build-side Blocked Bloom & ZoneMap filter pushed down to probe side. */
    const TqexJoinBloomFilterHandle *bloom_pushdown_or_null;
    /* When non-zero (J1/J2/J3), streams surviving matches straight into chained_agg_plan_or_null. */
    uint8_t enable_zero_mat_agg_sink;
    uint8_t plan_flags;              /* Optional TQEX_JOIN_PLAN_FLAG_* bits (0 = default) */
    uint8_t _pad[6];
    const TqexGroupAggPlanDesc *chained_agg_plan_or_null;
} TqexJoinPlanDesc;

typedef struct TqexJoinResultDesc {
    uint64_t out_match_count;
    uint64_t capacity_pairs;
    int32_t executed_variant;        /* actual TqexJoinVariant executed */
    uint32_t max_chain_len_observed;
    uint64_t bloom_pruned_rows;
    /* Row ID pairs (-1 sentinel for unmatched side in LEFT/RIGHT/FULL/SINGLE). */
    int32_t *d_probe_row_ids_out;
    int32_t *d_build_row_ids_out;
    /* MARK join output arrays [probe_rows] (3-valued SQL logic: false / true / NULL).
     * When plan_flags sets TQEX_JOIN_PLAN_FLAG_BITMASK_OUT or TQEX_JOIN_PLAN_FLAG_PROBE_FILTER_MASK
     * on non-MARK joins, d_mark_valid_bits_out carries the 1-bit/row probe bitmask [BitWords(probe_rows)]. */
    uint8_t *d_mark_values_out;
    uint64_t *d_mark_valid_bits_out;
    /* Optional zero-materialization Probe->Expr->Agg sink output (when enabled in plan). */
    TqexGroupAggResultDesc *chained_agg_result_or_null;
} TqexJoinResultDesc;

/* Returns TQEX_HASH_JOIN_V2_ABI_VERSION (1). */
uint32_t tqex_hash_join_v2_abi_version_v1(void);

/* Core join engine (J1 SMEM Broadcast, J2 Lock-Free Chained Probe, J3 Radix Partitioned).
 * Wide spans require an equality key. Other comparisons are checked before counting
 * matches. Wide MARK requires ordinary equality on every key. Pushed Bloom handles
 * and separate residual programs require fixed spans. Chained stages and
 * zero-materialization sinks require pure equi-keys. */
int32_t tqex_hash_join_v2_core_eval_v1(const TqexTcrTableDesc *build_table,
                                       const TqexTcrTableDesc *probe_table,
                                       const TqexJoinPlanDesc *plan,
                                       TqexJoinResultDesc *result_inout,
                                       int32_t device_id);

/* Multi-way chained star/snowflake probe (up to 8 builds) with optional zero-mat Agg sink. */
int32_t tqex_hash_join_v2_chained_probe_v1(const TqexTcrTableDesc *build_tables,
                                           uint32_t num_build_tables,
                                           const TqexTcrTableDesc *probe_table,
                                           const TqexJoinPlanDesc *stage_plans,
                                           TqexJoinResultDesc *result_inout,
                                           int32_t device_id);

/* Specialized join engine (J4 SEMI/ANTI/MARK + Bloom, J5 Range/NLJ, J6 Skew Warp-Coop). */
int32_t tqex_hash_join_v2_spec_eval_v1(const TqexTcrTableDesc *build_table,
                                       const TqexTcrTableDesc *probe_table,
                                       const TqexJoinPlanDesc *plan,
                                       TqexJoinResultDesc *result_inout,
                                       int32_t device_id);

/* Builds and releases device-resident Blocked Bloom & ZoneMap filter for probe pushdown. */
int32_t tqex_hash_join_v2_build_bloom_v1(const TqexTcrTableDesc *build_table,
                                         const TqexJoinKeySpec *keys,
                                         uint32_t num_keys,
                                         TqexJoinBloomFilterHandle *bloom_out,
                                         int32_t device_id);

int32_t tqex_hash_join_v2_destroy_bloom_v1(TqexJoinBloomFilterHandle *bloom_inout);

/* F5 SIP: Probes a build-side Blocked Bloom + I64 Min/Max filter directly against a
 * probe/fact table's key columns (supporting FLAT, COL_FIXED_COMP, VARCHAR_NATIVE_REF,
 * VARCHAR_DICT_REF) and emits an LSB-first bitmask (0 false negatives). */
int32_t tqex_hash_join_v2_probe_bloom_bitmask_v1(const TqexJoinBloomFilterHandle *bloom,
                                                 const TqexTcrTableDesc *probe_table,
                                                 const TqexJoinKeySpec *probe_keys,
                                                 uint32_t num_keys,
                                                 const uint64_t *d_in_filter_bitmask_or_null,
                                                 uint64_t *d_out_bitmask,
                                                 uint64_t *h_surviving_count_out,
                                                 int32_t device_id);

#ifdef __cplusplus
}
#endif

#endif /* TQEX_HASH_JOIN_V2_C_API_H */
