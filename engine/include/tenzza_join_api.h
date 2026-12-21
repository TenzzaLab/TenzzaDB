/* SPDX-License-Identifier: Apache-2.0
 * Pure-C11 ABI for Multi-Variant GPU Hash / Range / NLJ Join (J1..J6) & SIP Bloom Pushdown.
 * Host-safe header: zero vendor GPU runtime, LibTorch, or DuckDB C++ types.
 */
#ifndef TENZZA_JOIN_API_H
#define TENZZA_JOIN_API_H

#include "tenzza_agg_api.h"
#include "tenzza_expr_api.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TENZZA_JOIN_ABI_VERSION 1u
#define TENZZA_JOIN_MAX_KEYS 16u
#define TENZZA_JOIN_MAX_CHAIN_DEPTH 8u

typedef enum TenzzaJoinStatus {
    TENZZA_JOIN_OK = 0,
    TENZZA_JOIN_ERR_INVALID_ARG = -1,
    TENZZA_JOIN_ERR_UNSUPPORTED = -2,
    TENZZA_JOIN_ERR_NON_BINARY_COLLATION = -3,
    TENZZA_JOIN_ERR_DEVICE_ALLOC = -4,
    /* Raised on SINGLE join when a probe row matches > 1 build row. */
    TENZZA_JOIN_SINGLE_MULTI_MATCH = -5,
    TENZZA_JOIN_ERR_KERNEL_LAUNCH = -6,
    TENZZA_JOIN_ERR_BUFFER_TOO_SMALL = -7,
    TENZZA_JOIN_ERR_EXPR_OVERFLOW = -8
} TenzzaJoinStatus;

typedef enum TenzzaJoinKind {
    TENZZA_JOIN_INNER = 0,
    TENZZA_JOIN_LEFT = 1,
    TENZZA_JOIN_RIGHT = 2,
    TENZZA_JOIN_FULL = 3,
    TENZZA_JOIN_SEMI = 4,
    TENZZA_JOIN_ANTI = 5,
    TENZZA_JOIN_MARK = 6,
    TENZZA_JOIN_SINGLE = 7
} TenzzaJoinKind;

typedef enum TenzzaJoinVariant {
    TENZZA_JOIN_VARIANT_AUTO = 0,
    TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST = 1,
    TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE = 2,
    TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED = 3,
    TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM = 4,
    TENZZA_JOIN_VARIANT_J5_RANGE_NLJ = 5,
    TENZZA_JOIN_VARIANT_J6_SKEW_COOP = 6,
    TENZZA_JOIN_VARIANT_J7_SORT_MERGE_RANGE = 7,
    TENZZA_JOIN_VARIANT_J8_ASOF = 8
} TenzzaJoinVariant;

typedef enum TenzzaJoinRangeOp {
    TENZZA_JOIN_CMP_EQ = 0,
    TENZZA_JOIN_CMP_LT = 1,
    TENZZA_JOIN_CMP_LE = 2,
    TENZZA_JOIN_CMP_GT = 3,
    TENZZA_JOIN_CMP_GE = 4,
    TENZZA_JOIN_CMP_NEQ = 5
} TenzzaJoinRangeOp;

typedef struct TenzzaJoinKeySpec {
    uint32_t build_col_idx;
    uint32_t probe_col_idx;
    uint8_t is_not_distinct_from;
    uint8_t collation_is_non_binary; /* non-zero = fail closed on VARCHAR keys */
    uint8_t cmp_op;                  /* TenzzaJoinRangeOp (default TENZZA_JOIN_CMP_EQ) */
    uint8_t has_expr_key;            /* 1 iff key is evaluated via ExprProgramDesc */
    const TenzzaExprProgramDesc *build_expr_or_null;
    const TenzzaExprProgramDesc *probe_expr_or_null;
} TenzzaJoinKeySpec;

/* Device-resident L2 Blocked Bloom filter + optional I64 ZoneMap pushdown handle. */
typedef struct TenzzaJoinBloomFilterHandle {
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
} TenzzaJoinBloomFilterHandle;

#define TENZZA_JOIN_PLAN_FLAG_BITMASK_OUT       0x01u
#define TENZZA_JOIN_PLAN_FLAG_PROBE_FILTER_MASK 0x02u
#define TENZZA_JOIN_PLAN_FLAG_BUILD_DEDUP         0x04u
#define TENZZA_JOIN_PLAN_FLAG_PARTITIONED_ZEROMAT 0x08u

typedef struct TenzzaJoinPlanDesc {
    int32_t join_kind;               /* TenzzaJoinKind */
    int32_t variant_hint;            /* TenzzaJoinVariant */
    uint32_t num_keys;
    uint32_t is_not_distinct_from_mask;
    uint32_t skew_chain_threshold;   /* default 64 for J6 warp-cooperative probe */
    uint32_t partition_bits;         /* 0 = auto for J3 radix partitioned join */
    uint64_t vram_budget_bytes;      /* 0 = default */
    uint64_t max_output_pairs;       /* 0 = caller capacity */
    const TenzzaJoinKeySpec *keys;
    const TenzzaExprProgramDesc *residual_expr_or_null;
    const TenzzaJoinBloomFilterHandle *bloom_pushdown_or_null;
    uint8_t enable_zero_mat_agg_sink;
    uint8_t plan_flags;              /* Optional TENZZA_JOIN_PLAN_FLAG_* bits */
    uint8_t _pad[6];
    const TenzzaAggPlanDesc *chained_agg_plan_or_null;
} TenzzaJoinPlanDesc;

typedef struct TenzzaJoinResultDesc {
    uint64_t out_match_count;
    uint64_t capacity_pairs;
    int32_t executed_variant;        /* actual TenzzaJoinVariant executed */
    uint32_t max_chain_len_observed;
    uint64_t bloom_pruned_rows;
    int32_t *d_probe_row_ids_out;
    int32_t *d_build_row_ids_out;
    uint8_t *d_mark_values_out;
    uint64_t *d_mark_valid_bits_out;
    TenzzaAggResultDesc *chained_agg_result_or_null;
} TenzzaJoinResultDesc;

/* Returns TENZZA_JOIN_ABI_VERSION (1). */
uint32_t tenzza_join_abi_version(void);

/* Core join engine (J1 SMEM Broadcast, J2 Lock-Free Chained Probe, J3 Radix Partitioned). */
int32_t tenzza_join_core_eval(const TenzzaTableDesc *build_table,
                              const TenzzaTableDesc *probe_table,
                              const TenzzaJoinPlanDesc *plan,
                              TenzzaJoinResultDesc *result_inout,
                              int32_t device_id);

/* Multi-way chained star/snowflake probe (up to 8 builds) with optional zero-mat Agg sink. */
int32_t tenzza_join_chained_probe(const TenzzaTableDesc *build_tables,
                                  uint32_t num_build_tables,
                                  const TenzzaTableDesc *probe_table,
                                  const TenzzaJoinPlanDesc *stage_plans,
                                  TenzzaJoinResultDesc *result_inout,
                                  int32_t device_id);

/* Specialized join engine (J4 SEMI/ANTI/MARK + Bloom, J5 Range/NLJ, J6 Skew Warp-Coop). */
int32_t tenzza_join_spec_eval(const TenzzaTableDesc *build_table,
                              const TenzzaTableDesc *probe_table,
                              const TenzzaJoinPlanDesc *plan,
                              TenzzaJoinResultDesc *result_inout,
                              int32_t device_id);

/* Builds and releases device-resident Blocked Bloom & ZoneMap filter for probe pushdown. */
int32_t tenzza_join_bloom_build(const TenzzaTableDesc *build_table,
                                const TenzzaJoinKeySpec *keys,
                                uint32_t num_keys,
                                TenzzaJoinBloomFilterHandle *bloom_out,
                                int32_t device_id);

int32_t tenzza_join_bloom_destroy(TenzzaJoinBloomFilterHandle *bloom_inout);

/* SIP: Probes a build-side Blocked Bloom + I64 Min/Max filter against probe key columns. */
int32_t tenzza_join_bloom_probe_bitmask(const TenzzaJoinBloomFilterHandle *bloom,
                                        const TenzzaTableDesc *probe_table,
                                        const TenzzaJoinKeySpec *probe_keys,
                                        uint32_t num_keys,
                                        const uint64_t *d_in_filter_bitmask_or_null,
                                        uint64_t *d_out_bitmask,
                                        uint64_t *h_surviving_count_out,
                                        int32_t device_id);

/* --- M4 Tier-1 Sort-Merge Range Join, ASOF Join & Skew-Resilient 1:N Expansion C ABI --- */

typedef struct TenzzaAsofJoinPlanDesc {
    int32_t join_kind;               /* INNER, LEFT, RIGHT, SEMI, ANTI */
    uint32_t num_equi_keys;          /* 0..15 optional equality partition keys */
    const TenzzaJoinKeySpec *equi_keys_or_null;
    uint32_t build_asof_col_idx;     /* right/build side inequality column */
    uint32_t probe_asof_col_idx;     /* left/probe side inequality column */
    uint8_t asof_cmp_op;             /* TenzzaJoinRangeOp: LT, LE, GT, GE (probe <op> build) */
    uint8_t collation_is_non_binary;
    uint8_t _pad0[6];
} TenzzaAsofJoinPlanDesc;

/* O(N log N + K) Sort-Merge Range Join via radix_sort + binary_search + prefix_sum + scatter.
 * Supports optional equality partition keys + 1-sided or 2-sided BETWEEN range inequalities. */
int32_t tenzza_join_range_sort_merge(const TenzzaTableDesc *build_table,
                                     const TenzzaTableDesc *probe_table,
                                     const TenzzaJoinPlanDesc *plan,
                                     TenzzaJoinResultDesc *result_inout,
                                     int32_t device_id);

/* DuckDB-exact ASOF JOIN via branch-free radix_sort + binary_search nearest match per probe row. */
int32_t tenzza_join_asof_eval(const TenzzaTableDesc *build_table,
                              const TenzzaTableDesc *probe_table,
                              const TenzzaAsofJoinPlanDesc *plan,
                              TenzzaJoinResultDesc *result_inout,
                              int32_t device_id);

/* Branch-free skew-resilient 1:N join expansion (prefix_sum + binary_search / repeat_interleave).
 * Expands per-probe match counts into flat (probe_id, build_id) pairs with zero warp divergence
 * even under 100K:1 skew fan-out. */
int32_t tenzza_join_skew_expand_eval(const uint32_t *d_match_counts,
                                     const uint64_t *d_match_offsets,
                                     const int32_t *d_build_row_ids_by_slot,
                                     const uint32_t *d_probe_start_slots,
                                     uint64_t num_probe_rows,
                                     uint64_t total_matches,
                                     int32_t *d_out_probe_ids,
                                     int32_t *d_out_build_ids,
                                     int32_t device_id);

/* --- M5 Partitioned Hash Join & Chained Star-Join Zero-Mat Agg Sink C ABI --- */

/* Executes a partitioned hash join (for large build sides) or chained multi-way star-join
 * probe fused directly into a zero-materialization grouped/ungrouped aggregation sink
 * (supporting TinyAlu inline key/filter/agg expressions and optional bitmask distinct).
 * Returns TENZZA_ERR_UNSUPPORTED if plan is ineligible for zero-mat partitioned fusion. */
int32_t tenzza_join_partitioned_zeromat_eval(const TenzzaTableDesc *build_table,
                                             const TenzzaTableDesc *probe_table,
                                             const TenzzaJoinPlanDesc *join_plan,
                                             const TenzzaAggPlanDesc *agg_plan,
                                             TenzzaAggResultDesc *agg_result_inout,
                                             int32_t device_id);

#ifdef __cplusplus
}
#endif

#endif /* TENZZA_JOIN_API_H */
