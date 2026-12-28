// SPDX-License-Identifier: Apache-2.0
// GpuColumnStore column materialization and thin delegates into
// `storage/tzdb_gpu_rg_loader.hpp` and `executor/operators/scan_source.{hpp,cpp}`.
// Strict -std=c++11; ZERO optimizer/ includes; ZERO static estimates (SC-19b);
// ZERO non-alias Try* defs (SC-19a).

#include "executor/ops_internal.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "executor/operators/scan_source.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "abi/column_bridge.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/expr_eval.hpp"
#include "planner/column_type.hpp"
#include "storage/tzdb_cpu_plan.hpp"
#include "storage/tzdb_gpu_rg_loader.hpp"
#include "storage/tzdb_store.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_types.h"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"

#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

#ifdef TENZZA_PACKED_VARCHAR_130

namespace {

bool IsStoreColResidentLocal(const ops_detail::StoreScanSource &src, const ops_detail::StoreColSpec &sp, TenzzaColumnStorageKind *sk_out = nullptr) {
    if (!src.store) return false;
    TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
    if (!MapTzdbStoreLayoutToStorageKind(src.store->has_col(TenzzaColKey{src.table_hash, src.total_rows, sp.cidx, 0u}), sp.is_varchar, sk)) return false;
    if (sk_out != nullptr) *sk_out = sk;
    return true;
}
std::vector<TzdbGpuColSpec> ToTzdbColSpecs(const std::vector<ops_detail::StoreColSpec> &specs) {
    std::vector<TzdbGpuColSpec> out; out.reserve(specs.size());
    for (size_t i = 0u; i < specs.size(); ++i) out.emplace_back(specs[i].storage_idx, specs[i].cidx, specs[i].logical_type, specs[i].dtype, specs[i].is_varchar, specs[i].is_row_id);
    return out;
}
TenzzaColumnView MakeValidMaskView(uint64_t *bits, uint64_t n) {
    TenzzaColumnView v; std::memset(&v, 0, sizeof(v));
    v.d_valid_bits = bits; v.row_count = n; v.dtype = TENZZA_DTYPE_U8;
    v.storage_kind = TENZZA_STORAGE_FLAT; v.has_nulls = 1u;
    return v;
}
DeviceColumn BuildStoreRowIdColumnOnGpu(ExecRuntimeState &state, const DeviceBuffer *d_ids_opt, uint64_t out_rows) {
    if (out_rows == 0ULL) return AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, 0ULL, 0ULL, false, state.device_id);
    if (d_ids_opt != nullptr) {
        DeviceColumn u32; u32.logical_type = LogicalType::UINTEGER; u32.dtype = TENZZA_DTYPE_U32;
        u32.row_count = out_rows; u32.byte_count = out_rows * sizeof(uint32_t);
        u32.has_nulls = false; u32.device_id = state.device_id; u32.storage_kind = TENZZA_STORAGE_FLAT; u32.data = d_ids_opt->Share();
        return CastColumnOnGpu(state, u32, LogicalType::BIGINT);
    }
    DeviceColumn ones = MakeConstantColumnOnGpu(Value::BIGINT(1), LogicalType::BIGINT, out_rows, state.device_id);
    DeviceColumn dst = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, out_rows, 0ULL, false, state.device_id);
    TenzzaColumnView sv = ones.MakeView(), dv = dst.MakeMutableView();
    CheckPrimStatus(GetPrimitivesApi().prefix_sum(&sv, nullptr, 1u, &dv, state.device_id), "BuildStoreRowIdColumnOnGpu:prefix_sum");
    state.RecordKernelLaunch(1ULL); dst.has_nulls = false; dst.row_count = out_rows; return dst;
}

} // namespace

namespace ops_detail {

bool ResolveStoreScanSource(ExecRuntimeState &state, const ExecNode &scan_node, StoreScanSource &out) {
    return scan_source_detail::ResolveStoreScanSourceCore(state, scan_node, out);
}
bool EvalStoreScanFiltersToSelection(ExecRuntimeState &state, const StoreScanSource &src, const ExecNode &scan_node, const ExecNode *extra_filter_or_null, const std::vector<StoreColSpec> &scan_out_specs, std::unordered_map<uint32_t, DeviceColumn> &resident_refs, bool &has_selection_out, DeviceBuffer &d_surv_ids_out, uint64_t &surviving_out, DeviceColumn *pred_out_or_null, bool skip_select_nonzero, bool allow_varchar_lazy_mask, bool defer_select_nonzero_for_lazy_mask, DeviceBuffer *bitmask_out_or_null, const PhysicalNodePlan *plan_opt) {
    return scan_source_detail::EvalStoreScanFiltersToSelectionCore(state, src, scan_node, extra_filter_or_null, scan_out_specs, resident_refs, has_selection_out, d_surv_ids_out, surviving_out, pred_out_or_null, skip_select_nonzero, allow_varchar_lazy_mask, defer_select_nonzero_for_lazy_mask, bitmask_out_or_null, plan_opt);
}
void UnionValidBitmaskForCondEmptyStrOnGpu(ExecRuntimeState &state, DeviceColumn &gathered_col,
                                           const DeviceColumn &cond_col, bool col_on_then) {
    const uint64_t n = gathered_col.row_count;
    if (n == 0ULL || !gathered_col.has_nulls || gathered_col.valid_bits.Empty()) return;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const uint64_t words = BitmaskWordCount(n);
    DeviceBuffer cond_bits = PackBoolColumnToBitmaskOnGpu(cond_col, state.device_id);
    state.RecordKernelLaunch(1ULL);
    DeviceBuffer lit_bits;
    if (col_on_then) {
        lit_bits.Allocate(fused_stage_op::SaturatingMulU64(words, sizeof(uint64_t)), state.device_id);
        TenzzaColumnView vi = MakeValidMaskView(cond_bits.As<uint64_t>(), n),
                         vn = MakeValidMaskView(lit_bits.As<uint64_t>(), n);
        CheckPrimStatus(papi.elementwise_where(TENZZA_EW_VALIDITY_NOT, nullptr, &vi, nullptr, 0LL, 0LL, &vn, state.device_id),
                        "FusedCondVarcharProj:VALIDITY_NOT");
        state.RecordKernelLaunch(1ULL);
    } else {
        lit_bits = std::move(cond_bits);
    }
    DeviceBuffer out_valid(fused_stage_op::SaturatingMulU64(words, sizeof(uint64_t)), state.device_id);
    TenzzaColumnView vg = MakeValidMaskView(gathered_col.valid_bits.As<uint64_t>(), n),
                     vl = MakeValidMaskView(lit_bits.As<uint64_t>(), n),
                     vo = MakeValidMaskView(out_valid.As<uint64_t>(), n);
    CheckPrimStatus(papi.elementwise_where(TENZZA_EW_VALIDITY_OR, nullptr, &vg, &vl, 0LL, 0LL, &vo, state.device_id),
                    "FusedCondVarcharProj:VALIDITY_OR");
    state.RecordKernelLaunch(1ULL);
    gathered_col.has_nulls = (vo.has_nulls != 0u);
    if (gathered_col.has_nulls) gathered_col.valid_bits = std::move(out_valid);
    else gathered_col.valid_bits.Reset();
}

bool ResolveStoreColSpec(const StoreScanSource &src, const ColumnIndex &ci, StoreColSpec &out) {
    if (ci.IsRowIdColumn()) {
        out = StoreColSpec();
        out.cidx = 0xFFFFFFFFu; out.logical_type = LogicalType::BIGINT;
        out.dtype = TENZZA_DTYPE_I64; out.is_row_id = true;
        return true;
    }
    if (ci.IsVirtualColumn()) return false;
    std::string coll;
    if (src.tz) {
        const uint32_t cidx = static_cast<uint32_t>(ci.GetPrimaryIndex());
        if (cidx >= src.tz->num_cols() || src.tz->col_schema(cidx).logical_type == TZDB_TYPE_HUGEINT) return false;
        const LogicalType &lt = src.tz->duckdb_types()[cidx];
        TenzzaDType dt = TENZZA_DTYPE_I64;
        if (HasNonBinaryVarcharCollationInType(lt, coll) || !TryMapLogicalTypeToBridgeDType(lt, dt) ||
            dt == TENZZA_DTYPE_I128) return false;
        out.storage_idx = StorageIndex(cidx); out.cidx = cidx; out.logical_type = lt; out.dtype = dt;
        out.is_varchar = (src.tz->col_schema(cidx).logical_type == TZDB_TYPE_VARCHAR || dt == TENZZA_DTYPE_VARCHAR);
        return true;
    }
    if (src.dt) {
        const LogicalType &lt = src.dt->GetColumn(ci.ToLogical()).GetType();
        if (HasNonBinaryVarcharCollationInType(lt, coll)) return false;
        const ColumnTypeInfo info = ResolveColumnType(lt);
        const ResidentLayout layout = info.ResidentLayout();
        if (layout == ResidentLayout::NONE) return false;
        out.storage_idx = TzdbCpuResolveStorageIndex(*src.dt, ci);
        out.cidx = static_cast<uint32_t>(out.storage_idx.GetPrimaryIndex());
        out.logical_type = lt; out.dtype = info.dtype; out.is_varchar = (layout == ResidentLayout::TEXT);
        return true;
    }
    return false;
}

bool ResolveStoreColByPrimaryIdx(const StoreScanSource &src, idx_t primary_idx, StoreColSpec &out) {
    return ResolveStoreColSpec(src, ColumnIndex(primary_idx), out);
}

bool MapStoreLayoutToStorageKind(int32_t layout, bool is_varchar, TenzzaColumnStorageKind &out_kind) { return MapTzdbStoreLayoutToStorageKind(layout, is_varchar, out_kind); }
bool EnsureStoreBaseColumnRefs(ExecRuntimeState &state, const StoreScanSource &src, const std::vector<StoreColSpec> &specs, std::unordered_map<uint32_t, DeviceColumn> &refs_out) {
    return EnsureStoreBaseColumnRefsStorage(state.exec_ctx.client, state.device_id, src.tz.get(), src.dt, src.store, src.table_hash, src.total_rows, ToTzdbColSpecs(specs), refs_out);
}
bool IsVramTightForColdCol(uint64_t running_resident_bytes, uint64_t est_col_bytes, uint64_t budget_bytes) { return IsVramTightForColdColStorage(running_resident_bytes, est_col_bytes, budget_bytes); }
uint64_t EstimateCoordinatedStoreBudgetBytes() { return EstimateCoordinatedStoreBudgetBytesStorage(); }
uint64_t GetStoreResidentBytesSafe(const StoreScanSource &src) { return GetStoreResidentBytesSafeStorage(src.store); }
uint64_t EstimateTzdbFullColGpuBytes(const TzdbTableHandle &tz, const StoreColSpec &sp) { return EstimateTzdbFullColGpuBytesStorage(tz, sp.cidx, sp.is_varchar, sp.is_row_id); }
bool ShouldSelectiveFetchColdTzdbCol(const StoreScanSource &src, const StoreColSpec &sp, uint64_t surviving_rows, uint64_t running_resident_bytes, uint64_t budget_bytes, uint64_t &est_col_bytes_out) {
    est_col_bytes_out = 0ULL;
    return src.tz && ShouldSelectiveFetchColdTzdbColStorage(*src.tz, sp.cidx, sp.is_varchar, sp.is_row_id, src.total_rows, surviving_rows, running_resident_bytes, budget_bytes, est_col_bytes_out);
}

bool MaterializeSelectedStoreColsOnGpu(ExecRuntimeState &state, const StoreScanSource &src,
                                       const std::vector<StoreColSpec> &out_specs,
                                       const int32_t *d_row_ids_or_null, uint64_t out_rows,
                                       std::unordered_map<uint32_t, DeviceColumn> &resident_refs,
                                       std::vector<DeviceColumn> &cols_out,
                                       const DeviceBuffer *d_row_ids_buf_or_null) {
    cols_out.clear(); cols_out.reserve(out_specs.size());
    if (out_specs.empty()) return true;
    if (d_row_ids_or_null != nullptr && out_rows == 0ULL) {
        for (size_t i = 0u; i < out_specs.size(); ++i) {
            cols_out.push_back(AllocateDeviceColumn(out_specs[i].logical_type, out_specs[i].dtype,
                                                    0ULL, 0ULL, true, state.device_id));
        }
        return true;
    }
    if (d_row_ids_or_null == nullptr) {
        if (!EnsureStoreBaseColumnRefs(state, src, out_specs, resident_refs)) return false;
        DeviceColumn cached_rid; bool built_rid = false;
        for (size_t i = 0u; i < out_specs.size(); ++i) {
            if (out_specs[i].is_row_id) {
                if (!built_rid) { cached_rid = BuildStoreRowIdColumnOnGpu(state, nullptr, out_rows); built_rid = true; }
                DeviceColumn c = ShareColumn(cached_rid); c.logical_type = out_specs[i].logical_type;
                cols_out.push_back(std::move(c)); continue;
            }
            auto it = resident_refs.find(out_specs[i].cidx);
            if (it == resident_refs.end()) return false;
            DeviceColumn c = ShareColumn(it->second); c.logical_type = out_specs[i].logical_type;
            cols_out.push_back(std::move(c));
        }
        return true;
    }
    std::vector<TzdbGpuColSpec> cold_specs; std::unordered_set<uint32_t> cold_seen;
    for (size_t i = 0u; i < out_specs.size(); ++i) {
        const StoreColSpec &sp = out_specs[i];
        if (sp.is_row_id || resident_refs.count(sp.cidx)) continue;
        TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
        if (IsStoreColResidentLocal(src, sp, &sk)) {
            resident_refs[sp.cidx] = MakeStoreRefColumn(sp.logical_type, sp.dtype, sk, src.table_hash,
                                                        src.total_rows, sp.cidx, true, state.device_id);
        } else if (cold_seen.insert(sp.cidx).second) {
            cold_specs.emplace_back(sp.storage_idx, sp.cidx, sp.logical_type, sp.dtype, sp.is_varchar, sp.is_row_id);
        }
    }
    std::unordered_map<uint32_t, DeviceColumn> gathered;
    if (src.dt && out_rows <= STANDARD_VECTOR_SIZE && src.total_rows > STANDARD_VECTOR_SIZE) {
        for (auto it = cold_specs.begin(); it != cold_specs.end();) {
            if (it->dtype != TENZZA_DTYPE_I128) { ++it; continue; }
            DeviceColumn sel;
            if (!TryLoadWideBaseColumn(state.exec_ctx.client, *src.dt, src.table_hash, src.total_rows,
                                       it->storage_idx, it->logical_type, state.device_id, sel,
                                       d_row_ids_or_null, out_rows)) return false;
            gathered.emplace(it->cidx, std::move(sel));
            it = cold_specs.erase(it);
        }
    }
    if (src.dt && !cold_specs.empty() && src.total_rows > STANDARD_VECTOR_SIZE &&
        (out_rows <= 64ULL || (out_rows <= STANDARD_VECTOR_SIZE && cold_specs.size() >= 8u))) {
        std::vector<int32_t> h_rids(static_cast<size_t>(out_rows), 0);
        CheckPrimStatus(GetPrimitivesApi().memcpy_d2h(&h_rids[0], d_row_ids_or_null,
                                                      out_rows * sizeof(int32_t), state.device_id),
                        "MaterializeSelectedStoreCols:dt_rids_d2h");
        Vector rowids(LogicalType::ROW_TYPE, static_cast<idx_t>(out_rows));
        row_t *rid_dst = FlatVector::GetData<row_t>(rowids);
        bool valid = true;
        for (uint64_t i = 0ULL; i < out_rows; ++i) {
            if (h_rids[i] < 0 || static_cast<uint64_t>(h_rids[i]) >= src.total_rows) { valid = false; break; }
            rid_dst[i] = static_cast<row_t>(h_rids[i]);
        }
        if (valid) {
            vector<StorageIndex> fcols; vector<LogicalType> ftypes;
            for (size_t i = 0u; i < cold_specs.size(); ++i) {
                fcols.push_back(cold_specs[i].storage_idx); ftypes.push_back(cold_specs[i].logical_type);
            }
            DataChunk fetched; fetched.Initialize(state.exec_ctx.client, ftypes);
            ColumnFetchState pins;
            src.dt->GetStorage().Fetch(DuckTransaction::Get(state.exec_ctx.client, src.dt->catalog),
                                       fetched, fcols, rowids, static_cast<idx_t>(out_rows), pins);
            if (fetched.size() == static_cast<idx_t>(out_rows)) {
                for (size_t i = 0u; i < cold_specs.size(); ++i) {
                    gathered[cold_specs[i].cidx] = UploadVectorToDeviceColumn(
                        fetched.data[i], out_rows, cold_specs[i].logical_type, state.device_id);
                }
                cold_specs.clear();
            }
        }
    }
    if (src.tz && !cold_specs.empty()) {
        std::vector<uint32_t> rem_cidxs;
        if (SelectiveFetchColdTzdbColsOnGpu(state.exec_ctx.client, state.device_id, *src.tz,
                                            src.store, src.total_rows, cold_specs,
                                            d_row_ids_or_null, out_rows, gathered, rem_cidxs)) {
            std::unordered_set<uint32_t> keep(rem_cidxs.begin(), rem_cidxs.end());
            std::vector<TzdbGpuColSpec> next_cold;
            for (size_t i = 0u; i < cold_specs.size(); ++i) {
                if (keep.count(cold_specs[i].cidx)) next_cold.push_back(cold_specs[i]);
            }
            cold_specs = std::move(next_cold);
        }
    }
    if (!cold_specs.empty() &&
        !EnsureStoreBaseColumnRefsStorage(state.exec_ctx.client, state.device_id, src.tz.get(),
                                          src.dt, src.store, src.table_hash, src.total_rows,
                                          cold_specs, resident_refs)) return false;

    DeviceColumn cached_rid; bool built_rid = false;
    for (size_t i = 0u; i < out_specs.size(); ++i) {
        const StoreColSpec &sp = out_specs[i];
        if (sp.is_row_id) {
            if (!built_rid) {
                if (!d_row_ids_buf_or_null) return false;
                cached_rid = BuildStoreRowIdColumnOnGpu(state, d_row_ids_buf_or_null, out_rows);
                built_rid = true;
            }
            DeviceColumn c = ShareColumn(cached_rid); c.logical_type = sp.logical_type;
            cols_out.push_back(std::move(c)); continue;
        }
        auto git = gathered.find(sp.cidx);
        if (git != gathered.end()) {
            DeviceColumn c = ShareColumn(git->second); c.logical_type = sp.logical_type;
            cols_out.push_back(std::move(c)); continue;
        }
        auto rit = resident_refs.find(sp.cidx);
        if (rit == resident_refs.end()) return false;
        DeviceColumn g = GatherColumn(rit->second, d_row_ids_or_null, out_rows, false, state.device_id);
        state.RecordKernelLaunch(1ULL);
        g.logical_type = sp.logical_type;
        gathered[sp.cidx] = ShareColumn(g);
        cols_out.push_back(std::move(g));
    }
    return true;
}

bool PruneTzdbRowGroupsFromGpuPreds(const TzdbTableHandle &tz,
                                    const std::vector<StoreColSpec> &filter_specs,
                                    const vector<ColumnBinding> &filter_bindings,
                                    const vector<unique_ptr<Expression>> &all_preds,
                                    RowGroupPruneResult &pr_out) {
    std::vector<pruner_helpers::TzdbPruneColMeta> cols(filter_specs.size());
    for (size_t i = 0u; i < filter_specs.size(); ++i) {
        cols[i].cidx = filter_specs[i].cidx;
        cols[i].logical_type = filter_specs[i].logical_type;
        cols[i].is_row_id = filter_specs[i].is_row_id;
    }
    return pruner_helpers::PruneTzdbRowGroupsRecursive(tz, cols, filter_bindings, all_preds, pr_out);
}

void PruneTautologicalTzdbPreds(const TzdbTableHandle &tz, const std::vector<StoreColSpec> &col_specs,
                                const vector<ColumnBinding> &col_bindings,
                                vector<unique_ptr<Expression>> &preds_io) {
    PruneTautologicalTzdbPredsStorage(tz, ToTzdbColSpecs(col_specs), col_bindings, preds_io);
}

bool ResolveScanOutputSpecs(const StoreScanSource &src, const ExecNode &scan_node,
                            std::vector<StoreColSpec> &scan_out_specs) {
    scan_out_specs.clear();
    const size_t n_out = scan_node.output_bindings.size();
    const bool use_proj = (scan_node.table_function.projection_pushdown && !scan_node.projection_ids.empty());
    for (size_t i = 0u; i < n_out; ++i) {
        if (use_proj && i >= scan_node.projection_ids.size()) return false;
        const idx_t rel = use_proj ? scan_node.projection_ids[i] : static_cast<idx_t>(i);
        StoreColSpec sp;
        if (rel >= scan_node.column_ids.size() || !ResolveStoreColSpec(src, scan_node.column_ids[rel], sp)) return false;
        if (i < scan_node.output_types.size()) sp.logical_type = scan_node.output_types[i];
        scan_out_specs.push_back(sp);
    }
    return true;
}

} // namespace ops_detail

#endif // TENZZA_PACKED_VARCHAR_130

} // namespace tenzza
} // namespace duckdb
