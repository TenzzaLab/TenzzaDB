// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch GPU Join SIP Pushdown, Star-Join Probe->Agg Fusion, and F13 Execution:
//   - F5: Build-side Blocked Bloom + Min/Max SIP pushdown (`.tzdb` RG pruning +
//         `tqex_hash_join_v2_probe_bloom_bitmask_v1` + 0-non-null build short-circuit)
//   - F6: Single-stage & 1..8-way Star-Join `Hash Join Probe -> Grouped Agg` fusion
//         (`enable_zero_mat_agg_sink` on `core_eval_v1` / `chained_probe_v1`)
//   - F13: Scalar Subquery error-guard + constant folding + VRAM-resident 2-stage GPU Agg
// Strict -std=c++11.
#pragma once

#include "runtime/tcr_column_bridge.hpp"
#include "runtime/tcr_expr_eval.hpp"
#include "runtime/tcr_fragment_executor.hpp"
#include "tqex_hash_join_v2_c_api.h"

#include <cstdint>

namespace duckdb {
namespace tqex {

// Shared late-materialization override for join probe compaction (used by tcr_fragment_ops_b.cpp
// and tcr_fragment_ops_join_sip.cpp).
struct LateProbePayloadOverride {
    const TcrDeviceTable *orig_lhs;
    const TcrDeviceBuffer *d_lhs_orig_ids;
    uint64_t lhs_compacted_rows;
    const TcrDeviceTable *orig_rhs;
    const TcrDeviceBuffer *d_rhs_orig_ids;
    uint64_t rhs_compacted_rows;

    LateProbePayloadOverride()
        : orig_lhs(nullptr),
          d_lhs_orig_ids(nullptr),
          lhs_compacted_rows(0ULL),
          orig_rhs(nullptr),
          d_rhs_orig_ids(nullptr),
          rhs_compacted_rows(0ULL) {}
};

// Report only a variant returned by a successful native dispatch.
void RecordExecutedJoinVariant(TcrExecRuntimeState &state, int32_t executed_variant);

// Core joins can pin an entire resident fixed column and widen only when its
// physical width requires it. Subsets and other devices need a local flat key.
inline bool JoinNeedsFlatKey(const TcrDeviceColumn &column, int32_t device, bool specialized) {
    if (!column.IsStoreRef()) return false;
    if (specialized || device != 0) return true;
    return column.storage_kind == TQEX_TCR_STORAGE_FIXED_COMP_REF &&
           (column.dtype == TQEX_TCR_I128 ||
            (column.ref_table_rows && column.ref_table_rows != column.row_count));
}

// Core GPU join executor over pre-evaluated LHS/RHS tables (defined in tcr_fragment_ops_b.cpp).
TcrDeviceTable ExecuteJoinOnTables(TcrExecRuntimeState &state, const TcrExecNode &node,
                                   const TcrDeviceTable &lhs_table,
                                   const TcrDeviceTable &rhs_table,
                                   const LateProbePayloadOverride *late_override = nullptr,
                                   const TqexJoinBloomFilterHandle *sip_bloom = nullptr);

// F5: Build-side Bloom + Min/Max SIP Pushdown for INNER / SEMI / RIGHT_SEMI equi-joins.
// Evaluates build side first, short-circuits on 0 non-null equi-keys, prunes `.tzdb` probe RGs
// via ZoneMap [min, max] bounds, and filters probe rows with `tqex_hash_join_v2_probe_bloom_bitmask_v1`.
bool TryExecuteSipHashJoin(TcrExecRuntimeState &state, const TcrExecNode &node,
                           TcrDeviceTable &out_table);

// F6: Star-Join `Hash Join Probe -> Grouped/Ungrouped Agg` zero-materialization fusion over
// 1..8 INNER equi-join stages (with optional pass-through / E3 PROJECTION between join and agg).
bool TryExecuteStarJoinAggFusion(TcrExecRuntimeState &state, const TcrExecNode &agg_node,
                                 TcrDeviceTable &out_table);

// F13 (part 1): Native GPU execution of DuckDB's scalar-subquery error-guard projection
// (`CASE WHEN count_star > 1 THEN error(...) ELSE first(x) END`), throwing exact
// `duckdb::InvalidInputException` when count > 1 without CPU fallback.
bool TryExecuteScalarSubqueryErrorGuardProjection(TcrExecRuntimeState &state,
                                                  const TcrExecNode &proj_node,
                                                  TcrDeviceTable &out_table);

// F13 (part 2): Constant-folds 0/1-row scalar subquery RHS on CROSS_PRODUCT / COMPARISON_JOIN /
// ANY_JOIN directly into GPU filters and constant broadcasts without cross-join/NLJ blowup.
bool TryExecuteScalarSubqueryJoinRhs(TcrExecRuntimeState &state, const TcrExecNode &join_node,
                                     TcrDeviceTable &out_table);

// F13 (part 3): Keeps Stage-1 GPU aggregate output strictly VRAM-resident across DuckDB's
// `__internal_compress_integral_*` / `__internal_decompress_integral_*` intermediate projections
// into Stage-2 GPU aggregation with zero CPU download/re-upload round-trips.
bool TryPrepareTwoStageGpuAggInput(TcrExecRuntimeState &state, const TcrExecNode &agg_node,
                                   TcrDeviceTable &input_out);

} // namespace tqex
} // namespace duckdb
