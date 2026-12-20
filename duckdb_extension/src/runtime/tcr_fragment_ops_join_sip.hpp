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
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {
namespace tqex {

class TzdbTableHandle;

// Shared late-materialization override for join probe/build compaction
// (used by tcr_fragment_ops_b.cpp and tcr_fragment_ops_join_sip.cpp).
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

// Both Core (J1/J2/J3) and Spec (J4/J5/J6) now read full-table resident
// FIXED_COMP_REF (non-I128), VARCHAR_NATIVE_REF (multi-segment FlexStr), and
// VARCHAR_DICT_REF keys zero-copy on device 0 without flattening.
inline bool JoinNeedsFlatKey(const TcrDeviceColumn &column, int32_t device, bool /*specialized*/) {
    if (!column.IsStoreRef()) return false;
    if (device != 0) return true;
    if (column.IsIndexedStoreRef()) {
        return !column.CanUseIndexedFlexStr();
    }
    if (column.storage_kind == TQEX_TCR_STORAGE_FIXED_COMP_REF) {
        return column.dtype == TQEX_TCR_I128 ||
               (column.ref_table_rows && column.ref_table_rows != column.row_count);
    }
    if (column.storage_kind == TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF ||
        column.storage_kind == TQEX_TCR_STORAGE_VARCHAR_DICT_REF) {
        return column.ref_table_rows && column.ref_table_rows != column.row_count;
    }
    return true;
}

inline uint64_t PackSipBindingKey(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32u) |
           static_cast<uint64_t>(static_cast<uint32_t>(b.column_index));
}

struct ScopedSipBloomFilter {
    TqexJoinBloomFilterHandle handle;
    bool active;

    ScopedSipBloomFilter() : active(false) { std::memset(&handle, 0, sizeof(handle)); }
    ~ScopedSipBloomFilter();

    ScopedSipBloomFilter(const ScopedSipBloomFilter &) = delete;
    ScopedSipBloomFilter &operator=(const ScopedSipBloomFilter &) = delete;
};

struct SipTzdbColSpec {
    idx_t rel_col_idx;
    uint32_t tzdb_col_idx;
    bool is_row_id;
    bool is_varchar;
    LogicalType logical_type;
    TqexTcrDType dtype;
    SipTzdbColSpec()
        : rel_col_idx(0),
          tzdb_col_idx(0u),
          is_row_id(false),
          is_varchar(false),
          logical_type(LogicalType::BIGINT),
          dtype(TQEX_TCR_I64) {}
};

struct SipProbeTzdbPlan {
    bool valid;
    const TcrExecNode *scan_node;
    std::shared_ptr<TzdbTableHandle> tz;
    std::vector<const TcrExecNode *> proj_chain;   // top-down
    std::vector<const TcrExecNode *> filter_chain; // top-down
    std::vector<idx_t> scan_out_rel_cols;
    std::vector<SipTzdbColSpec> batch_cols;
    std::unordered_map<idx_t, size_t> rel_to_batch_slot;
    std::vector<SipTzdbColSpec> scan_out_specs;
    std::unordered_map<uint64_t, uint32_t> root_bind_to_tzdb_col;
    std::unordered_map<uint64_t, LogicalType> root_bind_to_type;
    SipProbeTzdbPlan() : valid(false), scan_node(nullptr) {}
};

struct SipBuildKeyBounds {
    bool has_bounds;
    bool has_non_null;
    bool has_null;
    Value min_val;
    Value max_val;
    SipBuildKeyBounds() : has_bounds(false), has_non_null(false), has_null(false) {}
};

// Shared SIP / Join->Agg / CSE utilities (defined in tcr_fragment_ops_join_sip.cpp).
TcrDeviceTable MakeEmptySipTable(const vector<LogicalType> &types,
                                 const vector<ColumnBinding> &bindings, int32_t device_id);
bool NodeSubtreeContainsErrorFunc(const TcrExecNode &node);
bool DownloadSingleRowValues(TcrExecRuntimeState &state, const TcrDeviceTable &tbl,
                             std::vector<Value> &vals_out);
TcrDeviceTable ApplyGpuProjectionOnVram(TcrExecRuntimeState &state, const TcrExecNode &proj,
                                        const TcrDeviceTable &stage);
void AppendSideProjectedCols(const TcrDeviceTable &src, const vector<idx_t> &proj_map,
                             TcrDeviceTable &dst);
Value SignedI64ToTypedValue(int64_t v, const LogicalType &ltype);
bool ExtractBuildKeyMinMaxOnGpu(TcrExecRuntimeState &state, const TcrDeviceColumn &key_col,
                                bool want_minmax, SipBuildKeyBounds &out);
bool TryAnalyzeSipProbeTzdbPlan(TcrExecRuntimeState &state, const TcrExecNode &probe_root,
                                SipProbeTzdbPlan &out);
bool LoadPrunedTzdbProbeTable(TcrExecRuntimeState &state, const SipProbeTzdbPlan &plan,
                              const std::vector<uint32_t> &surviving_rgs,
                              TcrDeviceTable &probe_out);
// Evaluates `.tzdb` ZoneMap RG pruning against build key bounds.
// Returns true iff pruning succeeded and produced `probe_out` (possibly empty via `all_pruned_out`).
bool TryPruneTzdbProbeWithBuildBounds(TcrExecRuntimeState &state, const SipProbeTzdbPlan &active_tz,
                                      const std::vector<const Expression *> &probe_key_exprs,
                                      const std::vector<uint8_t> &is_ndf_flags,
                                      const std::vector<SipBuildKeyBounds> &key_bounds,
                                      TcrDeviceTable &probe_out, bool &all_pruned_out);
// Returns true iff Core join can directly consume a probe `filter_bitmask` without compacting probe.
bool CanDirectCoreProbeFilterMask(const TcrExecNode &node, size_t probe_side,
                                  const std::string &forced_variant);
// Intra-query Scan/Filter CSE for self-joins & repeated scan+filter subplans.
bool AreScanFilterSubplansIdentical(TcrExecRuntimeState &state, const TcrExecNode &lhs_node,
                                    const TcrExecNode &rhs_node);
bool TryExecuteIdenticalScanFilterPair(TcrExecRuntimeState &state, const TcrExecNode &lhs_node,
                                       const TcrExecNode &rhs_node, TcrDeviceTable &lhs_out,
                                       TcrDeviceTable &rhs_out);

// Core GPU join executor over pre-evaluated LHS/RHS tables (defined in tcr_fragment_ops_b.cpp).
TcrDeviceTable ExecuteJoinOnTables(TcrExecRuntimeState &state, const TcrExecNode &node,
                                   const TcrDeviceTable &lhs_table,
                                   const TcrDeviceTable &rhs_table,
                                   const LateProbePayloadOverride *late_override = nullptr,
                                   const TqexJoinBloomFilterHandle *sip_bloom = nullptr,
                                   bool sip_bloom_on_lhs = false);

// F5: L2-bounded Build-side Bloom + Min/Max SIP Pushdown for INNER / SEMI / RIGHT_SEMI /
// ANTI / RIGHT_ANTI / LEFT / RIGHT equi-joins.
bool TryExecuteSipHashJoin(TcrExecRuntimeState &state, const TcrExecNode &node,
                           TcrDeviceTable &out_table);

// F6: Star-Join `Hash Join Probe -> Grouped/Ungrouped Agg` zero-materialization fusion over
// 1..8 INNER / SEMI / RIGHT_SEMI / ANTI / RIGHT_ANTI / LEFT / RIGHT equi-join stages
// (defined in tcr_fragment_ops_join_agg.cpp).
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
