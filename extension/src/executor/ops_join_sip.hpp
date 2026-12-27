// SPDX-License-Identifier: Apache-2.0
// Native GPU Join SIP Pushdown (F5), Star-Join Probe->Agg Fusion (F6), & F13 Execution.
// Strict -std=c++11; ZERO optimizer/ includes; ZERO static estimates (SC-19b).
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "planner/extended_op_classifiers.hpp"
#include "tenzza_join_api.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

class TzdbTableHandle;
using SipTzdbColSpec = PlannerSipTzdbColSpec;
using SipProbeTzdbPlan = PlannerSipProbeTzdbPlan;

struct LateProbePayloadOverride {
    const DeviceTable *orig_lhs = nullptr; const DeviceBuffer *d_lhs_orig_ids = nullptr; uint64_t lhs_compacted_rows = 0ULL;
    const DeviceTable *orig_rhs = nullptr; const DeviceBuffer *d_rhs_orig_ids = nullptr; uint64_t rhs_compacted_rows = 0ULL;
};

void RecordExecutedJoinVariant(ExecRuntimeState &state, int32_t executed_variant);

inline bool JoinNeedsFlatKey(const DeviceColumn &column, int32_t device, bool /*specialized*/) {
    if (!column.IsStoreRef()) return false;
    if (column.IsTransientDict()) return !column.dict_is_canonical;
    if (device != 0) return true;
    if (column.IsIndexedStoreRef()) return !column.CanUseIndexedFlexStr();
    if (column.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF)
        return column.dtype == TENZZA_DTYPE_I128 || (column.ref_table_rows && column.ref_table_rows != column.row_count);
    if (column.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF || column.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF)
        return column.ref_table_rows && column.ref_table_rows != column.row_count;
    return true;
}

inline uint64_t PackSipBindingKey(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32u) | static_cast<uint64_t>(static_cast<uint32_t>(b.column_index));
}

struct ScopedSipBloomFilter {
    TenzzaJoinBloomFilterHandle handle;
    bool active;
    ScopedSipBloomFilter() : active(false) { std::memset(&handle, 0, sizeof(handle)); }
    ~ScopedSipBloomFilter();
    ScopedSipBloomFilter(const ScopedSipBloomFilter &) = delete;
    ScopedSipBloomFilter &operator=(const ScopedSipBloomFilter &) = delete;
};

struct SipBuildKeyBounds {
    bool has_bounds = false, has_non_null = false, has_null = false;
    Value min_val, max_val;
};

DeviceTable MakeEmptySipTable(const vector<LogicalType> &types, const vector<ColumnBinding> &bindings, int32_t device_id);
bool NodeSubtreeContainsErrorFunc(const ExecNode &node);
bool DownloadSingleRowValues(ExecRuntimeState &state, const DeviceTable &tbl, std::vector<Value> &vals_out);
DeviceTable ApplyGpuProjectionOnVram(ExecRuntimeState &state, const ExecNode &proj, const DeviceTable &stage);
void AppendSideProjectedCols(const DeviceTable &src, const vector<idx_t> &proj_map, DeviceTable &dst);
Value SignedI64ToTypedValue(int64_t v, const LogicalType &ltype);
bool ExtractBuildKeyMinMaxOnGpu(ExecRuntimeState &state, const DeviceColumn &key_col, bool want_minmax, SipBuildKeyBounds &out);
bool LoadPrunedTzdbProbeTable(ExecRuntimeState &state, const SipProbeTzdbPlan &plan, const std::vector<uint32_t> &surviving_rgs, DeviceTable &probe_out);
bool PruneTzdbProbeWithBuildBounds(ExecRuntimeState &state, const SipProbeTzdbPlan &active_tz, const std::vector<const Expression *> &probe_key_exprs,
                                   const std::vector<uint8_t> &is_ndf_flags, const std::vector<SipBuildKeyBounds> &key_bounds, DeviceTable &probe_out, bool &all_pruned_out);
bool CanDirectCoreProbeFilterMask(const ExecNode &node, size_t probe_side, const std::string &forced_variant);
bool AreScanFilterSubplansIdentical(ExecRuntimeState &state, const ExecNode &lhs_node, const ExecNode &rhs_node);
bool ExecuteIdenticalScanFilterPair(ExecRuntimeState &state, const ExecNode &lhs_node, const ExecNode &rhs_node, DeviceTable &lhs_out, DeviceTable &rhs_out);
DeviceTable ExecuteJoinOnTables(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &lhs_table, const DeviceTable &rhs_table,
                                const LateProbePayloadOverride *late_override = nullptr, const TenzzaJoinBloomFilterHandle *sip_bloom = nullptr, bool sip_bloom_on_lhs = false);

// F5: Build-side Bloom + Min/Max SIP Pushdown (ops_join_sip.cpp).
bool CanExecuteSipHashJoin(ExecRuntimeState &state, const ExecNode &node);
bool ExecuteSipHashJoin(ExecRuntimeState &state, const ExecNode &node, DeviceTable &out_table);

// F6: Star-Join `Hash Join Probe -> Grouped/Ungrouped Agg` zero-mat fusion (ops_join_agg.cpp).
bool ExecuteStarJoinAggFusion(ExecRuntimeState &state, const ExecNode &agg_node, DeviceTable &out_table);
inline bool TryExecuteStarJoinAggFusion(ExecRuntimeState &s, const ExecNode &n, DeviceTable &o) { return ExecuteStarJoinAggFusion(s, n, o); } // ZT-TEMP-ALIAS

// F13: Scalar Subquery error-guard, constant folding, & 2-stage GPU Agg (ops_join_agg.cpp).
bool ExecuteScalarSubqueryErrorGuardProjection(ExecRuntimeState &state, const ExecNode &proj_node, DeviceTable &out_table);
inline bool TryExecuteScalarSubqueryErrorGuardProjection(ExecRuntimeState &s, const ExecNode &n, DeviceTable &o) { return ExecuteScalarSubqueryErrorGuardProjection(s, n, o); } // ZT-TEMP-ALIAS
bool ExecuteScalarSubqueryJoinRhs(ExecRuntimeState &state, const ExecNode &join_node, DeviceTable &out_table);
bool PrepareTwoStageGpuAggInput(ExecRuntimeState &state, const ExecNode &agg_node, DeviceTable &input_out);
inline bool TryPrepareTwoStageGpuAggInput(ExecRuntimeState &s, const ExecNode &n, DeviceTable &o) { return PrepareTwoStageGpuAggInput(s, n, o); } // ZT-TEMP-ALIAS

} // namespace tenzza
} // namespace duckdb
