// SPDX-License-Identifier: Apache-2.0
// Native GPU Join SIP Pushdown, Star-Join Probe->Agg Fusion, and F13 Execution:
//   - F5: Build-side Blocked Bloom + Min/Max SIP pushdown (`.tzdb` RG pruning +
//         `tenzza_join_bloom_probe_bitmask` + 0-non-null build short-circuit)
//   - F6: Single-stage & 1..8-way Star-Join `Hash Join Probe -> Grouped Agg` fusion
//         (`enable_zero_mat_agg_sink` on `core_eval_v1` / `chained_probe_v1`)
//   - F13: Scalar Subquery error-guard + constant folding + VRAM-resident 2-stage GPU Agg
// Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "tenzza_join_api.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {
namespace tenzza {

class TzdbTableHandle;

// Shared late-materialization override for join probe/build compaction
// (used by ops_join_sort.cpp and ops_join_sip.cpp).
struct LateProbePayloadOverride {
    const DeviceTable *orig_lhs;
    const DeviceBuffer *d_lhs_orig_ids;
    uint64_t lhs_compacted_rows;
    const DeviceTable *orig_rhs;
    const DeviceBuffer *d_rhs_orig_ids;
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
void RecordExecutedJoinVariant(ExecRuntimeState &state, int32_t executed_variant);

// Both Core (J1/J2/J3) and Spec (J4/J5/J6) now read full-table resident
// FIXED_COMP_REF (non-I128), VARCHAR_NATIVE_REF (multi-segment FlexStr), and
// VARCHAR_DICT_REF keys zero-copy on device 0 without flattening.
inline bool JoinNeedsFlatKey(const DeviceColumn &column, int32_t device, bool /*specialized*/) {
    if (!column.IsStoreRef()) return false;
    if (column.IsTransientDict()) {
        return !column.dict_is_canonical;
    }
    if (device != 0) return true;
    if (column.IsIndexedStoreRef()) {
        return !column.CanUseIndexedFlexStr();
    }
    if (column.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
        return column.dtype == TENZZA_DTYPE_I128 ||
               (column.ref_table_rows && column.ref_table_rows != column.row_count);
    }
    if (column.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
        column.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) {
        return column.ref_table_rows && column.ref_table_rows != column.row_count;
    }
    return true;
}

inline uint64_t PackSipBindingKey(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32u) |
           static_cast<uint64_t>(static_cast<uint32_t>(b.column_index));
}

struct ScopedSipBloomFilter {
    TenzzaJoinBloomFilterHandle handle;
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
    TenzzaDType dtype;
    SipTzdbColSpec()
        : rel_col_idx(0),
          tzdb_col_idx(0u),
          is_row_id(false),
          is_varchar(false),
          logical_type(LogicalType::BIGINT),
          dtype(TENZZA_DTYPE_I64) {}
};

struct SipProbeTzdbPlan {
    bool valid;
    const ExecNode *scan_node;
    std::shared_ptr<TzdbTableHandle> tz;
    std::vector<const ExecNode *> proj_chain;   // top-down
    std::vector<const ExecNode *> filter_chain; // top-down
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

// Shared SIP / Join->Agg / CSE utilities (defined in ops_join_sip.cpp).
DeviceTable MakeEmptySipTable(const vector<LogicalType> &types,
                                 const vector<ColumnBinding> &bindings, int32_t device_id);
bool NodeSubtreeContainsErrorFunc(const ExecNode &node);
bool DownloadSingleRowValues(ExecRuntimeState &state, const DeviceTable &tbl,
                             std::vector<Value> &vals_out);
DeviceTable ApplyGpuProjectionOnVram(ExecRuntimeState &state, const ExecNode &proj,
                                        const DeviceTable &stage);
void AppendSideProjectedCols(const DeviceTable &src, const vector<idx_t> &proj_map,
                             DeviceTable &dst);
Value SignedI64ToTypedValue(int64_t v, const LogicalType &ltype);
bool ExtractBuildKeyMinMaxOnGpu(ExecRuntimeState &state, const DeviceColumn &key_col,
                                bool want_minmax, SipBuildKeyBounds &out);
bool TryAnalyzeSipProbeTzdbPlan(ExecRuntimeState &state, const ExecNode &probe_root,
                                SipProbeTzdbPlan &out);
bool LoadPrunedTzdbProbeTable(ExecRuntimeState &state, const SipProbeTzdbPlan &plan,
                              const std::vector<uint32_t> &surviving_rgs,
                              DeviceTable &probe_out);
// Evaluates `.tzdb` ZoneMap RG pruning against build key bounds.
// Returns true iff pruning succeeded and produced `probe_out` (possibly empty via `all_pruned_out`).
bool TryPruneTzdbProbeWithBuildBounds(ExecRuntimeState &state, const SipProbeTzdbPlan &active_tz,
                                      const std::vector<const Expression *> &probe_key_exprs,
                                      const std::vector<uint8_t> &is_ndf_flags,
                                      const std::vector<SipBuildKeyBounds> &key_bounds,
                                      DeviceTable &probe_out, bool &all_pruned_out);
// Returns true iff Core join can directly consume a probe `filter_bitmask` without compacting probe.
bool CanDirectCoreProbeFilterMask(const ExecNode &node, size_t probe_side,
                                  const std::string &forced_variant);
// Intra-query Scan/Filter CSE for self-joins & repeated scan+filter subplans.
bool AreScanFilterSubplansIdentical(ExecRuntimeState &state, const ExecNode &lhs_node,
                                    const ExecNode &rhs_node);
bool TryExecuteIdenticalScanFilterPair(ExecRuntimeState &state, const ExecNode &lhs_node,
                                       const ExecNode &rhs_node, DeviceTable &lhs_out,
                                       DeviceTable &rhs_out);

// Core GPU join executor over pre-evaluated LHS/RHS tables (defined in ops_join_sort.cpp).
DeviceTable ExecuteJoinOnTables(ExecRuntimeState &state, const ExecNode &node,
                                   const DeviceTable &lhs_table,
                                   const DeviceTable &rhs_table,
                                   const LateProbePayloadOverride *late_override = nullptr,
                                   const TenzzaJoinBloomFilterHandle *sip_bloom = nullptr,
                                   bool sip_bloom_on_lhs = false);

// F5: L2-bounded Build-side Bloom + Min/Max SIP Pushdown for INNER / SEMI / RIGHT_SEMI /
// ANTI / RIGHT_ANTI / LEFT / RIGHT equi-joins.
bool TryExecuteSipHashJoin(ExecRuntimeState &state, const ExecNode &node,
                           DeviceTable &out_table);

// F6: Star-Join `Hash Join Probe -> Grouped/Ungrouped Agg` zero-materialization fusion over
// 1..8 INNER / SEMI / RIGHT_SEMI / ANTI / RIGHT_ANTI / LEFT / RIGHT equi-join stages
// (defined in ops_join_agg.cpp).
bool TryExecuteStarJoinAggFusion(ExecRuntimeState &state, const ExecNode &agg_node,
                                 DeviceTable &out_table);

// F13 (part 1): Native GPU execution of DuckDB's scalar-subquery error-guard projection
// (`CASE WHEN count_star > 1 THEN error(...) ELSE first(x) END`), throwing exact
// `duckdb::InvalidInputException` when count > 1 without CPU fallback.
bool TryExecuteScalarSubqueryErrorGuardProjection(ExecRuntimeState &state,
                                                  const ExecNode &proj_node,
                                                  DeviceTable &out_table);

// F13 (part 2): Constant-folds 0/1-row scalar subquery RHS on CROSS_PRODUCT / COMPARISON_JOIN /
// ANY_JOIN directly into GPU filters and constant broadcasts without cross-join/NLJ blowup.
bool TryExecuteScalarSubqueryJoinRhs(ExecRuntimeState &state, const ExecNode &join_node,
                                     DeviceTable &out_table);

// F13 (part 3): Keeps Stage-1 GPU aggregate output strictly VRAM-resident across DuckDB's
// `__internal_compress_integral_*` / `__internal_decompress_integral_*` intermediate projections
// into Stage-2 GPU aggregation with zero CPU download/re-upload round-trips.
bool TryPrepareTwoStageGpuAggInput(ExecRuntimeState &state, const ExecNode &agg_node,
                                   DeviceTable &input_out);

} // namespace tenzza
} // namespace duckdb
