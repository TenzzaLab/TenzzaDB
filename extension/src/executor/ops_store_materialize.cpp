// SPDX-License-Identifier: Apache-2.0
// Thin executor wrappers delegating GpuColumnStore column resolution & materialization into
// `storage/tzdb_store_ops.{hpp,cpp}`, `storage/tzdb_gpu_rg_loader.hpp`, and
// `executor/operators/scan_source.{hpp,cpp}`.
// Strict -std=c++11; ZERO optimizer/ includes; ZERO static estimates (SC-19b);
// ZERO non-alias Try* defs (SC-19a).

#include "executor/expr_eval.hpp"
#include "executor/operators/scan_source.hpp"
#include "executor/ops_internal.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "storage/tzdb_gpu_rg_loader.hpp"
#include "storage/tzdb_store_ops.hpp"

namespace duckdb {
namespace tenzza {

#ifdef TENZZA_PACKED_VARCHAR_130

namespace ops_detail {

bool ResolveStoreScanSource(ExecRuntimeState &state, const ExecNode &scan_node, StoreScanSource &out) {
    return scan_source_detail::ResolveStoreScanSourceCore(state, scan_node, out);
}

bool EvalStoreScanFiltersToSelection(ExecRuntimeState &state, const StoreScanSource &src, const ExecNode &scan_node,
                                     const ExecNode *extra_filter_or_null, const std::vector<StoreColSpec> &scan_out_specs,
                                     std::unordered_map<uint32_t, DeviceColumn> &resident_refs, bool &has_selection_out,
                                     DeviceBuffer &d_surv_ids_out, uint64_t &surviving_out, DeviceColumn *pred_out_or_null,
                                     bool skip_select_nonzero, bool allow_varchar_lazy_mask,
                                     bool defer_select_nonzero_for_lazy_mask, DeviceBuffer *bitmask_out_or_null,
                                     const PhysicalNodePlan *plan_opt) {
    return scan_source_detail::EvalStoreScanFiltersToSelectionCore(
        state, src, scan_node, extra_filter_or_null, scan_out_specs, resident_refs, has_selection_out,
        d_surv_ids_out, surviving_out, pred_out_or_null, skip_select_nonzero, allow_varchar_lazy_mask,
        defer_select_nonzero_for_lazy_mask, bitmask_out_or_null, plan_opt);
}

bool ResolveStoreColSpec(const StoreScanSource &src, const ColumnIndex &ci, StoreColSpec &out) {
    return ResolveStoreColSpecStorage(src, ci, out);
}
bool ResolveStoreColByPrimaryIdx(const StoreScanSource &src, idx_t primary_idx, StoreColSpec &out) {
    return ResolveStoreColByPrimaryIdxStorage(src, primary_idx, out);
}
bool MapStoreLayoutToStorageKind(int32_t layout, bool is_varchar, TenzzaColumnStorageKind &out_kind) {
    return MapTzdbStoreLayoutToStorageKind(layout, is_varchar, out_kind);
}
bool EnsureStoreBaseColumnRefs(ExecRuntimeState &state, const StoreScanSource &src,
                               const std::vector<StoreColSpec> &specs,
                               std::unordered_map<uint32_t, DeviceColumn> &refs_out) {
    return EnsureStoreBaseColumnRefsStorage(state.exec_ctx.client, state.device_id, src.tz.get(), src.dt,
                                            src.store, src.table_hash, src.total_rows, ToTzdbColSpecs(specs), refs_out);
}
bool IsVramTightForColdCol(uint64_t running_resident_bytes, uint64_t est_col_bytes, uint64_t budget_bytes) {
    return IsVramTightForColdColStorage(running_resident_bytes, est_col_bytes, budget_bytes);
}
uint64_t EstimateCoordinatedStoreBudgetBytes() { return EstimateCoordinatedStoreBudgetBytesStorage(); }
uint64_t GetStoreResidentBytesSafe(const StoreScanSource &src) { return GetStoreResidentBytesSafeStorage(src.store); }
uint64_t EstimateTzdbFullColGpuBytes(const TzdbTableHandle &tz, const StoreColSpec &sp) {
    return EstimateTzdbFullColGpuBytesStorage(tz, sp.cidx, sp.is_varchar, sp.is_row_id);
}
bool ShouldSelectiveFetchColdTzdbCol(const StoreScanSource &src, const StoreColSpec &sp, uint64_t surviving_rows,
                                     uint64_t running_resident_bytes, uint64_t budget_bytes, uint64_t &est_col_bytes_out) {
    return ShouldSelectiveFetchColdTzdbColForSource(src, sp, surviving_rows, running_resident_bytes, budget_bytes, est_col_bytes_out);
}

bool MaterializeSelectedStoreColsOnGpu(ExecRuntimeState &state, const StoreScanSource &src,
                                       const std::vector<StoreColSpec> &out_specs, const int32_t *d_row_ids_or_null,
                                       uint64_t out_rows, std::unordered_map<uint32_t, DeviceColumn> &resident_refs,
                                       std::vector<DeviceColumn> &cols_out, const DeviceBuffer *d_row_ids_buf_or_null) {
    uint64_t launches = 0ULL;
    auto cast_fn = [&](const DeviceColumn &col, const LogicalType &dst_type) {
        return CastColumnOnGpu(state, col, dst_type);
    };
    const bool ok = MaterializeSelectedStoreColsOnGpuStorage(
        state.exec_ctx.client, state.device_id, src, out_specs, d_row_ids_or_null, out_rows,
        resident_refs, cols_out, d_row_ids_buf_or_null, cast_fn, &launches);
    if (launches > 0ULL) state.RecordKernelLaunch(launches);
    return ok;
}

bool PruneTzdbRowGroupsFromGpuPreds(const TzdbTableHandle &tz, const std::vector<StoreColSpec> &filter_specs,
                                    const vector<ColumnBinding> &filter_bindings,
                                    const vector<unique_ptr<Expression>> &all_preds, RowGroupPruneResult &pr_out) {
    std::vector<pruner_helpers::TzdbPruneColMeta> cols(filter_specs.size());
    for (size_t i = 0u; i < filter_specs.size(); ++i) {
        cols[i].cidx = filter_specs[i].cidx; cols[i].logical_type = filter_specs[i].logical_type; cols[i].is_row_id = filter_specs[i].is_row_id;
    }
    return pruner_helpers::PruneTzdbRowGroupsRecursive(tz, cols, filter_bindings, all_preds, pr_out);
}

void PruneTautologicalTzdbPreds(const TzdbTableHandle &tz, const std::vector<StoreColSpec> &col_specs,
                                const vector<ColumnBinding> &col_bindings, vector<unique_ptr<Expression>> &preds_io) {
    PruneTautologicalTzdbPredsStore(tz, col_specs, col_bindings, preds_io);
}

bool ResolveScanOutputSpecs(const StoreScanSource &src, const ExecNode &scan_node,
                            std::vector<StoreColSpec> &scan_out_specs) {
    return ResolveScanOutputSpecsStorage(src, scan_node, scan_out_specs);
}

} // namespace ops_detail

#endif // TENZZA_PACKED_VARCHAR_130

} // namespace tenzza
} // namespace duckdb
