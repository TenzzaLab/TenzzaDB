// SPDX-License-Identifier: Apache-2.0
// Native GPU Join SIP Pushdown (F5), Intra-Query Scan/Filter CSE,
// and Scalar Subquery Folding + VRAM-Resident 2-Stage GPU Agg (F13).
// Strict -std=c++11.

#include "executor/ops_join_sip.hpp"
#include "executor/join_runtime_aqe.hpp"

#include "planner/expr_program_lowerer.hpp"
#include "planner/fragment_pushdown.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "abi/engine_loader.hpp"
#include "abi/ops_dispatch.hpp"
#include "executor/table_cache_invalidation.hpp"
#include "abi/primitives_loader.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/row_group_pruner.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_tzdb_format.h"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/storage/data_table.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

// Defined in fragment_executor.cpp.
void EnsureHostTableUploadedToGpu(ExecRuntimeState &state, DeviceTable &tbl);

ScopedSipBloomFilter::~ScopedSipBloomFilter() {
    if (active) {
        const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
        if (api.join_bloom_destroy != nullptr) {
            (void)api.join_bloom_destroy(&handle);
        }
        active = false;
    }
}

DeviceTable MakeEmptySipTable(const vector<LogicalType> &types,
                                 const vector<ColumnBinding> &bindings, int32_t device_id) {
    DeviceTable tbl;
    tbl.row_count = 0ULL;
    tbl.device_id = device_id;
    tbl.bindings = bindings;
    tbl.columns.reserve(types.size());
    for (size_t i = 0u; i < types.size(); ++i) {
        TenzzaDType dt = TENZZA_DTYPE_I64;
        if (!TryMapLogicalTypeToBridgeDType(types[i], dt)) {
            throw NotImplementedException("Unsupported column type in empty GPU table: " +
                                          types[i].ToString());
        }
        tbl.columns.push_back(AllocateDeviceColumn(types[i], dt, 0ULL, 0ULL, true, device_id));
    }
    return tbl;
}

bool NodeSubtreeContainsErrorFunc(const ExecNode &node) {
    for (size_t i = 0u; i < node.expressions.size(); ++i) {
        if (node.expressions[i] && ExprContainsErrorFunction(*node.expressions[i])) return true;
    }
    for (size_t i = 0u; i < node.groups.size(); ++i) {
        if (node.groups[i] && ExprContainsErrorFunction(*node.groups[i])) return true;
    }
    if (node.join_predicate && ExprContainsErrorFunction(*node.join_predicate)) return true;
    for (size_t i = 0u; i < node.join_conditions.size(); ++i) {
        if ((node.join_conditions[i].left && ExprContainsErrorFunction(*node.join_conditions[i].left)) ||
            (node.join_conditions[i].right && ExprContainsErrorFunction(*node.join_conditions[i].right))) {
            return true;
        }
    }
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c] && NodeSubtreeContainsErrorFunc(*node.children[c])) return true;
    }
    return false;
}

Value SignedI64ToTypedValue(int64_t v, const LogicalType &ltype) {
    switch (ltype.id()) {
    case LogicalTypeId::TINYINT: return Value::TINYINT(static_cast<int8_t>(v));
    case LogicalTypeId::SMALLINT: return Value::SMALLINT(static_cast<int16_t>(v));
    case LogicalTypeId::INTEGER: return Value::INTEGER(static_cast<int32_t>(v));
    case LogicalTypeId::BIGINT: return Value::BIGINT(v);
    case LogicalTypeId::DATE: return Value::DATE(date_t(static_cast<int32_t>(v)));
    case LogicalTypeId::TIMESTAMP: return Value::TIMESTAMP(timestamp_t(v));
    case LogicalTypeId::TIMESTAMP_TZ: return Value::TIMESTAMPTZ(timestamp_tz_t(v));
    case LogicalTypeId::DECIMAL:
        return Value::DECIMAL(v, DecimalType::GetWidth(ltype), DecimalType::GetScale(ltype));
    default: return Value::BIGINT(v);
    }
}

bool DownloadSingleRowValues(ExecRuntimeState &state, const DeviceTable &tbl,
                             std::vector<Value> &vals_out) {
    vals_out.clear();
    if (tbl.row_count != 1ULL) return false;
    vector<LogicalType> types;
    types.reserve(tbl.columns.size());
    for (size_t c = 0u; c < tbl.columns.size(); ++c) types.push_back(tbl.columns[c].logical_type);
    ColumnDataCollection coll(state.exec_ctx.client, types);
    DownloadTableToCollection(state.exec_ctx.client, tbl, state.device_id, coll);
    if (coll.Count() != 1u) return false;
    ColumnDataScanState st;
    coll.InitializeScan(st);
    DataChunk chunk;
    coll.InitializeScanChunk(chunk);
    if (!coll.Scan(st, chunk) || chunk.size() != 1u) return false;
    vals_out.reserve(tbl.columns.size());
    for (size_t c = 0u; c < tbl.columns.size(); ++c) vals_out.push_back(chunk.GetValue(c, 0));
    return true;
}

DeviceTable ApplyGpuProjectionOnVram(ExecRuntimeState &state, const ExecNode &proj,
                                        const DeviceTable &stage) {
    if (stage.row_count == 0ULL) {
        return MakeEmptySipTable(proj.output_types, proj.output_bindings, state.device_id);
    }
    DeviceTable next_stage;
    next_stage.row_count = stage.row_count;
    next_stage.device_id = state.device_id;
    next_stage.bindings = proj.output_bindings;
    next_stage.columns.reserve(proj.expressions.size());
    for (size_t e = 0u; e < proj.expressions.size(); ++e) {
        CheckNonBinaryCollationOrThrow(*proj.expressions[e]);
        const Expression &expr = *proj.expressions[e];
        idx_t pass_slot = 0;
        bool shared = false;
        if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
            shared = (cr.depth == 0 && stage.FindColumnByBinding(cr.binding, pass_slot));
        } else if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            pass_slot = expr.Cast<BoundReferenceExpression>().index;
            shared = true;
        }
        if (shared && pass_slot < stage.columns.size() &&
            stage.columns[pass_slot].logical_type == expr.return_type &&
            (e >= proj.output_types.size() ||
             stage.columns[pass_slot].logical_type == proj.output_types[e])) {
            next_stage.columns.push_back(ShareColumn(stage.columns[pass_slot]));
            continue;
        }
        DeviceColumn ec = EvaluateExprOnGpu(state, stage, expr, ExprLoweringSite::PROJECTION);
        if (e < proj.output_types.size() && ec.logical_type != proj.output_types[e]) {
            ec = CastColumnOnGpu(state, ec, proj.output_types[e]);
        }
        next_stage.columns.push_back(std::move(ec));
    }
    return next_stage;
}

void AppendSideProjectedCols(const DeviceTable &src, const vector<idx_t> &proj_map,
                             DeviceTable &dst) {
    if (proj_map.empty()) {
        for (size_t c = 0u; c < src.columns.size(); ++c) {
            dst.columns.push_back(ShareColumn(src.columns[c]));
        }
    } else {
        for (size_t i = 0u; i < proj_map.size(); ++i) {
            dst.columns.push_back(ShareColumn(src.columns[proj_map[i]]));
        }
    }
}

namespace {

std::shared_ptr<TzdbTableHandle> ResolveTzdbForScanNode(ExecRuntimeState &state,
                                                        const ExecNode &scan_node) {
    if (scan_node.kind != ExecNodeKind::SEQ_SCAN || !scan_node.bind_data) {
        return std::shared_ptr<TzdbTableHandle>();
    }
    std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(scan_node.bind_data.get());
    if (tz) {
        return tz;
    }
    if (scan_node.table_function.name == "seq_scan") {
        TableScanBindData &bind = scan_node.bind_data->Cast<TableScanBindData>();
        if (bind.table.IsDuckTable()) {
            DuckTableEntry &dt = bind.table.Cast<DuckTableEntry>();
            if (IsTableCleanForGpuResidentCache(state.exec_ctx.client, dt)) {
                return FindTzdbForDuckTable(state.exec_ctx.client, dt);
            }
        }
    }
    return std::shared_ptr<TzdbTableHandle>();
}

} // namespace

// Extracts exact (count_non_null, min_val, max_val) on GPU for a single build key column.
bool ExtractBuildKeyMinMaxOnGpu(ExecRuntimeState &state, const DeviceColumn &key_col,
                                bool want_minmax, SipBuildKeyBounds &out) {
    out = SipBuildKeyBounds();
    if (key_col.row_count == 0ULL) {
        return true;
    }
    if (key_col.logical_type.id() == LogicalTypeId::SQLNULL) {
        out.has_non_null = false;
        out.has_null = true;
        return true;
    }

    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAgg()) {
        return false;
    }

    DeviceTable tbl;
    tbl.row_count = key_col.row_count;
    tbl.device_id = state.device_id;
    DeviceColumn work_col = ShareColumn(key_col);
    if (work_col.IsStoreRef() &&
        (state.device_id != 0 || work_col.dtype == TENZZA_DTYPE_I128 || work_col.IsIndexedStoreRef())) {
        EnsureFlatOnGpu(work_col, state.device_id);
    }
    const TenzzaDType kdt = work_col.dtype;
    const LogicalType ltype = work_col.logical_type;
    const uint64_t vbytes_est =
        (kdt == TENZZA_DTYPE_VARCHAR)
            ? std::max<uint64_t>(256ULL, work_col.IsFlat() ? work_col.byte_count : 4096ULL)
            : 0ULL;
    tbl.columns.push_back(std::move(work_col));

    const bool do_minmax = want_minmax && (kdt != TENZZA_DTYPE_BOOL);
    TenzzaAggSpec aggs[3];
    std::memset(aggs, 0, sizeof(aggs));
    aggs[0].agg_op = TENZZA_AGG_OP_COUNT;
    aggs[0].value_col_idx = 0u;
    uint32_t num_aggs = 1u;
    if (do_minmax) {
        aggs[1].agg_op = TENZZA_AGG_OP_MIN;
        aggs[1].value_col_idx = 0u;
        aggs[2].agg_op = TENZZA_AGG_OP_MAX;
        aggs[2].value_col_idx = 0u;
        num_aggs = 3u;
    }

    TenzzaAggPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.variant_hint = TENZZA_AGG_VARIANT_A0_TREE_RLE;
    plan.num_keys = 0u;
    plan.num_aggs = num_aggs;
    plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    plan.aggs = aggs;

    std::vector<TenzzaColumnView> in_views;
    const TenzzaTableDesc in_desc = tbl.BuildTableDesc(in_views);

    uint64_t vcap = std::max<uint64_t>(256ULL, vbytes_est);
    DeviceTable res_tbl;
    res_tbl.row_count = 1ULL;
    res_tbl.device_id = state.device_id;

    for (int attempt = 0; attempt < 2; ++attempt) {
        res_tbl.columns.clear();
        res_tbl.columns.push_back(
            AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, 1ULL, 0ULL, true,
                                 state.device_id));
        if (do_minmax) {
            res_tbl.columns.push_back(
                AllocateDeviceColumn(ltype, kdt, 1ULL, (kdt == TENZZA_DTYPE_VARCHAR) ? vcap : 0ULL,
                                     true, state.device_id));
            res_tbl.columns.push_back(
                AllocateDeviceColumn(ltype, kdt, 1ULL, (kdt == TENZZA_DTYPE_VARCHAR) ? vcap : 0ULL,
                                     true, state.device_id));
        }

        std::vector<TenzzaColumnView> out_views(num_aggs);
        for (uint32_t a = 0u; a < num_aggs; ++a) {
            out_views[a] = res_tbl.columns[a].MakeMutableView();
        }
        TenzzaAggResultDesc res_desc;
        std::memset(&res_desc, 0, sizeof(res_desc));
        res_desc.capacity_groups = 1ULL;
        res_desc.out_agg_cols = &out_views[0];

        const int32_t rc = api.agg_eval(&in_desc, &plan, &res_desc, state.device_id);
        if (rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL && do_minmax && kdt == TENZZA_DTYPE_VARCHAR &&
            attempt == 0) {
            vcap = std::max<uint64_t>(
                vcap * 2ULL,
                std::max<uint64_t>(out_views[1].byte_count, out_views[2].byte_count) + 64ULL);
            continue;
        }
        if (rc != TENZZA_AGG_OK) {
            return false;
        }
        state.RecordKernelLaunch(1ULL);
        for (uint32_t a = 0u; a < num_aggs; ++a) {
            res_tbl.columns[a].row_count = out_views[a].row_count;
            res_tbl.columns[a].byte_count = out_views[a].byte_count;
            res_tbl.columns[a].has_nulls = (out_views[a].has_nulls != 0u);
        }
        break;
    }

    std::vector<Value> row_vals;
    if (!DownloadSingleRowValues(state, res_tbl, row_vals) || row_vals.size() < num_aggs) {
        return false;
    }
    const int64_t non_null_cnt = row_vals[0].GetValue<int64_t>();
    out.has_non_null = (non_null_cnt > 0LL);
    out.has_null = (static_cast<uint64_t>(non_null_cnt) < key_col.row_count);
    if (do_minmax && out.has_non_null && !row_vals[1].IsNull() && !row_vals[2].IsNull()) {
        bool finite_ok = true;
        if (ltype.id() == LogicalTypeId::FLOAT) {
            finite_ok = !std::isnan(FloatValue::Get(row_vals[1])) &&
                        !std::isnan(FloatValue::Get(row_vals[2]));
        } else if (ltype.id() == LogicalTypeId::DOUBLE) {
            finite_ok = !std::isnan(DoubleValue::Get(row_vals[1])) &&
                        !std::isnan(DoubleValue::Get(row_vals[2]));
        }
        if (finite_ok) {
            out.min_val = row_vals[1];
            out.max_val = row_vals[2];
            out.has_bounds = true;
        }
    }
    return true;
}

bool TryAnalyzeSipProbeTzdbPlan(ExecRuntimeState &state, const ExecNode &probe_root,
                                SipProbeTzdbPlan &out) {
    out = SipProbeTzdbPlan();
    const ExecNode *cur = &probe_root;
    while (cur && cur->kind == ExecNodeKind::PROJECTION && out.proj_chain.size() < 2u &&
           cur->children.size() == 1u && cur->children[0]) {
        out.proj_chain.push_back(cur);
        cur = cur->children[0].get();
    }
    while (cur && cur->kind == ExecNodeKind::FILTER && out.filter_chain.size() < 2u &&
           cur->children.size() == 1u && cur->children[0]) {
        out.filter_chain.push_back(cur);
        cur = cur->children[0].get();
    }
    if (!cur || cur->kind != ExecNodeKind::SEQ_SCAN || !cur->bind_data ||
        !cur->table_function.projection_pushdown) {
        return false;
    }
    std::shared_ptr<TzdbTableHandle> tz = ResolveTzdbForScanNode(state, *cur);
    if (!tz || tz->rg_count() == 0u || tz->total_rows() == 0ULL) return false;

    const ExecNode &scan_node = *cur;
    const bool use_proj_ids = !scan_node.projection_ids.empty();
    const size_t n_scan_out = scan_node.output_bindings.size();
    if (n_scan_out == 0u) return false;
    out.scan_out_rel_cols.reserve(n_scan_out);
    for (size_t i = 0u; i < n_scan_out; ++i) {
        const idx_t rel_col = use_proj_ids ? scan_node.projection_ids[i] : static_cast<idx_t>(i);
        if (rel_col >= scan_node.column_ids.size()) return false;
        out.scan_out_rel_cols.push_back(rel_col);
    }

    auto register_rel_col = [&](idx_t rel_col) -> bool {
        if (out.rel_to_batch_slot.find(rel_col) != out.rel_to_batch_slot.end()) return true;
        if (rel_col >= scan_node.column_ids.size()) return false;
        const ColumnIndex &ci = scan_node.column_ids[rel_col];
        SipTzdbColSpec sp;
        sp.rel_col_idx = rel_col;
        if (ci.IsRowIdColumn()) {
            sp.is_row_id = true;
            sp.tzdb_col_idx = 0xFFFFFFFFu;
        } else if (ci.IsVirtualColumn()) {
            return false;
        } else {
            const uint32_t cidx = static_cast<uint32_t>(ci.GetPrimaryIndex());
            if (cidx >= tz->num_cols() || tz->col_schema(cidx).logical_type == TZDB_TYPE_HUGEINT) {
                return false;
            }
            const LogicalType &lt = tz->duckdb_types()[cidx];
            std::string coll;
            TenzzaDType dt = TENZZA_DTYPE_I64;
            if (HasNonBinaryVarcharCollationInType(lt, coll) ||
                !TryMapLogicalTypeToBridgeDType(lt, dt) || dt == TENZZA_DTYPE_I128) {
                return false;
            }
            sp.tzdb_col_idx = cidx;
            sp.logical_type = lt;
            sp.dtype = dt;
            sp.is_varchar = (tz->col_schema(cidx).logical_type == TZDB_TYPE_VARCHAR ||
                             dt == TENZZA_DTYPE_VARCHAR);
        }
        out.rel_to_batch_slot[rel_col] = out.batch_cols.size();
        out.batch_cols.push_back(sp);
        return true;
    };

    if (scan_node.table_filters) {
        for (const auto &entry : scan_node.table_filters->filters) {
            if (entry.second && !register_rel_col(entry.first)) return false;
        }
    }
    for (size_t i = 0u; i < n_scan_out; ++i) {
        if (!register_rel_col(out.scan_out_rel_cols[i])) return false;
    }
    out.scan_out_specs.reserve(n_scan_out);
    for (size_t i = 0u; i < n_scan_out; ++i) {
        out.scan_out_specs.push_back(out.batch_cols[out.rel_to_batch_slot[out.scan_out_rel_cols[i]]]);
    }

    // Trace direct pass-through bindings from `scan_node` up to `probe_root`.
    std::unordered_map<uint64_t, uint32_t> cur_bcol;
    std::unordered_map<uint64_t, LogicalType> cur_btype;
    std::vector<int64_t> cur_scol(n_scan_out, -1LL);
    std::vector<LogicalType> cur_stype(n_scan_out, LogicalType::INVALID);
    for (size_t i = 0u; i < n_scan_out; ++i) {
        if (!out.scan_out_specs[i].is_row_id) {
            const uint64_t bk = PackSipBindingKey(scan_node.output_bindings[i]);
            cur_bcol[bk] = out.scan_out_specs[i].tzdb_col_idx;
            cur_btype[bk] = out.scan_out_specs[i].logical_type;
            cur_scol[i] = static_cast<int64_t>(out.scan_out_specs[i].tzdb_col_idx);
            cur_stype[i] = out.scan_out_specs[i].logical_type;
        }
    }
    for (size_t f = out.filter_chain.size(); f > 0u; --f) {
        const ExecNode &flt = *out.filter_chain[f - 1u];
        if (flt.projection_map.empty()) continue;
        std::vector<int64_t> nsc(flt.projection_map.size(), -1LL);
        std::vector<LogicalType> nst(flt.projection_map.size(), LogicalType::INVALID);
        std::unordered_map<uint64_t, uint32_t> nbc;
        std::unordered_map<uint64_t, LogicalType> nbt;
        for (size_t i = 0u; i < flt.projection_map.size() && i < flt.output_bindings.size(); ++i) {
            const idx_t src = flt.projection_map[i];
            if (src < cur_scol.size() && cur_scol[src] >= 0LL) {
                nsc[i] = cur_scol[src];
                nst[i] = cur_stype[src];
                const uint64_t bk = PackSipBindingKey(flt.output_bindings[i]);
                nbc[bk] = static_cast<uint32_t>(nsc[i]);
                nbt[bk] = nst[i];
            }
        }
        cur_scol = std::move(nsc); cur_stype = std::move(nst);
        cur_bcol = std::move(nbc); cur_btype = std::move(nbt);
    }
    for (size_t p = out.proj_chain.size(); p > 0u; --p) {
        const ExecNode &proj = *out.proj_chain[p - 1u];
        std::vector<int64_t> nsc(proj.expressions.size(), -1LL);
        std::vector<LogicalType> nst(proj.expressions.size(), LogicalType::INVALID);
        std::unordered_map<uint64_t, uint32_t> nbc;
        std::unordered_map<uint64_t, LogicalType> nbt;
        for (size_t i = 0u; i < proj.expressions.size() && i < proj.output_bindings.size(); ++i) {
            if (!proj.expressions[i]) continue;
            const Expression &e = *proj.expressions[i];
            int64_t tc = -1LL;
            LogicalType tt = LogicalType::INVALID;
            if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = e.Cast<BoundColumnRefExpression>();
                const uint64_t sk = PackSipBindingKey(cr.binding);
                auto it = cur_bcol.find(sk);
                if (cr.depth == 0 && it != cur_bcol.end() && cur_btype[sk] == e.return_type) {
                    tc = static_cast<int64_t>(it->second);
                    tt = cur_btype[sk];
                }
            } else if (e.GetExpressionClass() == ExpressionClass::BOUND_REF) {
                const idx_t slot = e.Cast<BoundReferenceExpression>().index;
                if (slot < cur_scol.size() && cur_scol[slot] >= 0LL &&
                    cur_stype[slot] == e.return_type) {
                    tc = cur_scol[slot];
                    tt = cur_stype[slot];
                }
            }
            if (tc >= 0LL) {
                nsc[i] = tc; nst[i] = tt;
                const uint64_t bk = PackSipBindingKey(proj.output_bindings[i]);
                nbc[bk] = static_cast<uint32_t>(tc);
                nbt[bk] = tt;
            }
        }
        cur_scol = std::move(nsc); cur_stype = std::move(nst);
        cur_bcol = std::move(nbc); cur_btype = std::move(nbt);
    }
    out.scan_node = &scan_node;
    out.tz = std::move(tz);
    out.root_bind_to_tzdb_col = std::move(cur_bcol);
    out.root_bind_to_type = std::move(cur_btype);
    out.valid = true;
    return true;
}

namespace {

void CopySipValidityBits(const uint64_t *src_bits_or_null, uint64_t src_rows,
                         uint64_t dst_row_offset, std::vector<uint64_t> &dst_bits,
                         bool &any_null_out) {
    if (src_bits_or_null == nullptr) {
        for (uint64_t r = 0ULL; r < src_rows; ++r) {
            const uint64_t d = dst_row_offset + r;
            dst_bits[static_cast<size_t>(d >> 6u)] |= (1ULL << (d & 63u));
        }
        return;
    }
    for (uint64_t r = 0ULL; r < src_rows; ++r) {
        if (((src_bits_or_null[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL) {
            const uint64_t d = dst_row_offset + r;
            dst_bits[static_cast<size_t>(d >> 6u)] |= (1ULL << (d & 63u));
        } else {
            any_null_out = true;
        }
    }
}

bool LoadSipTzdbColumnRgsToGpu(const TzdbTableHandle &tz, const SipTzdbColSpec &spec,
                               const std::vector<uint32_t> &rg_ids, uint64_t total_rows,
                               int32_t device_id, DeviceColumn &col_out) {
    if (total_rows == 0ULL) {
        col_out = AllocateDeviceColumn(spec.logical_type, spec.dtype, 0ULL, 0ULL, true, device_id);
        return true;
    }
    if (spec.is_row_id) {
        std::vector<int64_t> h_rids(static_cast<size_t>(total_rows));
        uint64_t dst = 0ULL;
        for (size_t i = 0u; i < rg_ids.size(); ++i) {
            const uint64_t start = tz.row_start(rg_ids[i]);
            const uint32_t cnt = tz.row_count(rg_ids[i]);
            for (uint32_t r = 0u; r < cnt; ++r) h_rids[static_cast<size_t>(dst++)] = static_cast<int64_t>(start + r);
        }
        col_out = AllocateDeviceColumn(spec.logical_type, TENZZA_DTYPE_I64, total_rows, 0ULL, false, device_id);
        col_out.has_nulls = false;
        col_out.data.CopyFromHost(&h_rids[0], total_rows * sizeof(int64_t));
        return true;
    }

    const uint64_t valid_words = BitmaskWordCount(total_rows);
    std::vector<uint64_t> h_valid(static_cast<size_t>(valid_words), 0ULL);
    bool any_null = false;
    std::string err;

    if (!spec.is_varchar) {
        const uint64_t elem_w = DTypeElementBytes(spec.dtype);
        if (elem_w == 0ULL || static_cast<uint64_t>(tz.col_schema(spec.tzdb_col_idx).type_width) != elem_w) {
            return false;
        }
        std::vector<uint8_t> h_vals(static_cast<size_t>(total_rows * elem_w), 0u);
        uint64_t row_off = 0ULL;
        for (size_t i = 0u; i < rg_ids.size(); ++i) {
            const uint32_t rg = rg_ids[i], cnt = tz.row_count(rg);
            if (cnt == 0u) continue;
            std::vector<uint64_t> rg_valid(static_cast<size_t>(BitmaskWordCount(cnt)), ~0ULL);
            if (!tz.DecodeFixedRgCpu(spec.tzdb_col_idx, rg,
                                     &h_vals[static_cast<size_t>(row_off * elem_w)],
                                     &rg_valid[0], err, false, true)) {
                return false;
            }
            const bool all_valid = (tz.chunk(spec.tzdb_col_idx, rg).validity_mode == TZDB_VAL_ALL_VALID);
            CopySipValidityBits(all_valid ? nullptr : &rg_valid[0], cnt, row_off, h_valid, any_null);
            row_off += cnt;
        }
        col_out = AllocateDeviceColumn(spec.logical_type, spec.dtype, total_rows, 0ULL, any_null, device_id);
        col_out.has_nulls = any_null;
        col_out.data.CopyFromHost(&h_vals[0], total_rows * elem_w);
        if (any_null) col_out.valid_bits.CopyFromHost(&h_valid[0], valid_words * sizeof(uint64_t));
        return true;
    }

    std::vector<uint32_t> h_offs(1u, 0u), h_lens;
    std::vector<uint8_t> h_bytes;
    h_offs.reserve(static_cast<size_t>(total_rows) + 1u);
    h_lens.reserve(static_cast<size_t>(total_rows));
    uint64_t row_off = 0ULL, byte_off = 0ULL;
    for (size_t i = 0u; i < rg_ids.size(); ++i) {
        const uint32_t rg = rg_ids[i], cnt = tz.row_count(rg);
        if (cnt == 0u) continue;
        std::vector<uint32_t> rg_offs;
        std::vector<uint8_t> rg_bytes;
        std::vector<uint64_t> rg_valid;
        if (!tz.DecodeVarcharRgCpu(spec.tzdb_col_idx, rg, rg_offs, rg_bytes, rg_valid, err, false, true) ||
            rg_offs.size() < static_cast<size_t>(cnt) + 1u ||
            byte_off + rg_bytes.size() > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            return false;
        }
        const uint32_t base_b = static_cast<uint32_t>(byte_off);
        for (uint32_t r = 0u; r < cnt; ++r) {
            h_lens.push_back(rg_offs[r + 1u] - rg_offs[r]);
            h_offs.push_back(base_b + rg_offs[r + 1u]);
        }
        if (!rg_bytes.empty()) {
            h_bytes.insert(h_bytes.end(), rg_bytes.begin(), rg_bytes.end());
            byte_off += rg_bytes.size();
        }
        CopySipValidityBits(rg_valid.empty() ? nullptr : &rg_valid[0], cnt, row_off, h_valid, any_null);
        row_off += cnt;
    }
    col_out = AllocateDeviceColumn(spec.logical_type, TENZZA_DTYPE_VARCHAR, total_rows, byte_off, any_null, device_id);
    col_out.has_nulls = any_null;
    col_out.byte_count = byte_off;
    if (byte_off > 0ULL) col_out.data.CopyFromHost(&h_bytes[0], byte_off);
    col_out.offsets.CopyFromHost(&h_offs[0], (total_rows + 1ULL) * sizeof(uint32_t));
    col_out.lengths.CopyFromHost(&h_lens[0], total_rows * sizeof(uint32_t));
    if (any_null) col_out.valid_bits.CopyFromHost(&h_valid[0], valid_words * sizeof(uint64_t));
    return true;
}

void ApplyGpuFilterCompactSip(ExecRuntimeState &state, DeviceTable &tbl,
                              const vector<unique_ptr<Expression>> &preds) {
    if (tbl.row_count == 0ULL || preds.empty()) {
        return;
    }
    DeviceColumn pred_col =
        EvaluateConjunctionOnGpu(state, tbl, preds, ExprLoweringSite::WHERE_FILTER);
    if (pred_col.dtype != TENZZA_DTYPE_BOOL) {
        pred_col = CastColumnOnGpu(state, pred_col, LogicalType::BOOLEAN);
    }
    DeviceBuffer fbits = PackBoolColumnToBitmaskOnGpu(pred_col, state.device_id);
    tbl.has_filter_bitmask = true;
    tbl.filter_bitmask = std::move(fbits);
    tbl.has_filter_surviving_count = false;
    tbl.filter_surviving_count = 0ULL;
    tbl.filter_surviving_row_ids.Reset();
    EnsureCompactedOnGpu(tbl, state.device_id);
}

} // namespace

bool LoadPrunedTzdbProbeTable(ExecRuntimeState &state, const SipProbeTzdbPlan &plan,
                              const std::vector<uint32_t> &surviving_rgs,
                              DeviceTable &probe_out) {
    uint64_t total_rows = 0ULL;
    for (size_t i = 0u; i < surviving_rgs.size(); ++i) {
        total_rows += static_cast<uint64_t>(plan.tz->row_count(surviving_rgs[i]));
    }
    if (total_rows == 0ULL) {
        const ExecNode &root =
            !plan.proj_chain.empty()
                ? *plan.proj_chain.front()
                : (!plan.filter_chain.empty() ? *plan.filter_chain.front() : *plan.scan_node);
        probe_out = MakeEmptySipTable(root.output_types, root.output_bindings, state.device_id);
        return true;
    }

    DeviceTable batch_raw;
    batch_raw.row_count = total_rows;
    batch_raw.device_id = state.device_id;
    batch_raw.columns.reserve(plan.batch_cols.size());
    for (size_t c = 0u; c < plan.batch_cols.size(); ++c) {
        DeviceColumn col;
        if (!LoadSipTzdbColumnRgsToGpu(*plan.tz, plan.batch_cols[c], surviving_rgs, total_rows,
                                       state.device_id, col)) {
            return false;
        }
        batch_raw.columns.push_back(std::move(col));
    }
    AddStorageRgLoaded(static_cast<int64_t>(surviving_rgs.size()));
    state.RecordKernelLaunch(1ULL);

    const ExecNode &scan_node = *plan.scan_node;
    if (scan_node.table_filters && !scan_node.table_filters->filters.empty()) {
        vector<unique_ptr<Expression>> tf_exprs;
        for (const auto &entry : scan_node.table_filters->filters) {
            if (!entry.second) {
                continue;
            }
            const size_t bslot = plan.rel_to_batch_slot.at(entry.first);
            unique_ptr<Expression> ref =
                make_uniq<BoundReferenceExpression>(plan.batch_cols[bslot].logical_type, bslot);
            tf_exprs.push_back(entry.second->ToExpression(*ref));
        }
        ApplyGpuFilterCompactSip(state, batch_raw, tf_exprs);
    }

    DeviceTable stage;
    stage.row_count = batch_raw.row_count;
    stage.device_id = state.device_id;
    stage.bindings = scan_node.output_bindings;
    const size_t n_scan_out = plan.scan_out_rel_cols.size();
    stage.columns.reserve(n_scan_out);
    for (size_t i = 0u; i < n_scan_out; ++i) {
        const size_t bslot = plan.rel_to_batch_slot.at(plan.scan_out_rel_cols[i]);
        DeviceColumn c = ShareColumn(batch_raw.columns[bslot]);
        if (i < scan_node.output_types.size() && c.logical_type != scan_node.output_types[i]) {
            c = CastColumnOnGpu(state, c, scan_node.output_types[i]);
        }
        stage.columns.push_back(std::move(c));
    }

    if (!scan_node.expressions.empty()) {
        ApplyGpuFilterCompactSip(state, stage, scan_node.expressions);
    }

    for (size_t f = plan.filter_chain.size(); f > 0u; --f) {
        const ExecNode &flt = *plan.filter_chain[f - 1u];
        ApplyGpuFilterCompactSip(state, stage, flt.expressions);
        if (!flt.projection_map.empty()) {
            DeviceTable mapped;
            mapped.row_count = stage.row_count;
            mapped.device_id = state.device_id;
            mapped.bindings = flt.output_bindings;
            mapped.columns.reserve(flt.projection_map.size());
            for (size_t p = 0u; p < flt.projection_map.size(); ++p) {
                mapped.columns.push_back(ShareColumn(stage.columns[flt.projection_map[p]]));
            }
            stage = std::move(mapped);
        } else {
            stage.bindings = flt.output_bindings;
        }
    }

    for (size_t p = plan.proj_chain.size(); p > 0u; --p) {
        stage = ApplyGpuProjectionOnVram(state, *plan.proj_chain[p - 1u], stage);
    }

    probe_out = std::move(stage);
    return true;
}

bool TryPruneTzdbProbeWithBuildBounds(ExecRuntimeState &state, const SipProbeTzdbPlan &active_tz,
                                      const std::vector<const Expression *> &probe_key_exprs,
                                      const std::vector<uint8_t> &is_ndf_flags,
                                      const std::vector<SipBuildKeyBounds> &key_bounds,
                                      DeviceTable &probe_out, bool &all_pruned_out) {
    all_pruned_out = false;
    if (!active_tz.valid || !active_tz.tz || active_tz.tz->rg_count() < 1u) {
        return false;
    }
    struct TzdbKeyRangeCheck {
        uint32_t tzdb_col_idx;
        LogicalType col_type;
        bool is_ndf;
        SipBuildKeyBounds bounds;
    };
    std::vector<TzdbKeyRangeCheck> sip_rg_checks;
    for (size_t e = 0u; e < probe_key_exprs.size(); ++e) {
        if (!probe_key_exprs[e] || (!key_bounds[e].has_bounds && !key_bounds[e].has_null)) {
            continue;
        }
        const Expression &pexpr = *probe_key_exprs[e];
        if (pexpr.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            continue;
        }
        const BoundColumnRefExpression &cr = pexpr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            continue;
        }
        const uint64_t pk = PackSipBindingKey(cr.binding);
        std::unordered_map<uint64_t, uint32_t>::const_iterator it =
            active_tz.root_bind_to_tzdb_col.find(pk);
        if (it == active_tz.root_bind_to_tzdb_col.end()) {
            continue;
        }
        TzdbKeyRangeCheck chk;
        chk.tzdb_col_idx = it->second;
        chk.col_type = active_tz.root_bind_to_type.at(pk);
        chk.is_ndf = (is_ndf_flags[e] != 0u);
        chk.bounds = key_bounds[e];
        sip_rg_checks.push_back(std::move(chk));
    }
    if (sip_rg_checks.empty()) {
        return false;
    }

    const uint32_t total_rgs = active_tz.tz->rg_count();
    std::vector<uint32_t> surviving_rgs;
    surviving_rgs.reserve(total_rgs);
    uint32_t pruned_rgs = 0u;

    for (uint32_t rg = 0u; rg < total_rgs; ++rg) {
        if (active_tz.tz->row_count(rg) == 0u) {
            ++pruned_rgs;
            continue;
        }
        bool keep = true;
        if (active_tz.scan_node->table_filters) {
            for (const auto &entry : active_tz.scan_node->table_filters->filters) {
                if (!entry.second) {
                    continue;
                }
                const size_t bslot = active_tz.rel_to_batch_slot.at(entry.first);
                const SipTzdbColSpec &sp = active_tz.batch_cols[bslot];
                if (sp.is_row_id) {
                    continue;
                }
                const TzdbColSchema &sc = active_tz.tz->col_schema(sp.tzdb_col_idx);
                const TzdbChunkDesc &cd = active_tz.tz->chunk(sp.tzdb_col_idx, rg);
                if (!RowGroupPruner::EvalTableFilterOnTzdbChunk(*entry.second, sc, cd,
                                                                sp.logical_type)) {
                    keep = false;
                    break;
                }
            }
        }
        for (size_t k = 0u; keep && k < sip_rg_checks.size(); ++k) {
            const TzdbKeyRangeCheck &chk = sip_rg_checks[k];
            const TzdbColSchema &sc = active_tz.tz->col_schema(chk.tzdb_col_idx);
            const TzdbChunkDesc &cd = active_tz.tz->chunk(chk.tzdb_col_idx, rg);
            if (chk.is_ndf) {
                if (chk.bounds.has_null && cd.zone_map.null_count > 0ULL) {
                    continue;
                }
                if (!chk.bounds.has_bounds) {
                    keep = false;
                    break;
                }
            } else if (cd.validity_mode == TZDB_VAL_ALL_NULL ||
                       cd.zone_map.null_count >= cd.row_count) {
                keep = false;
                break;
            }
            if (chk.bounds.has_bounds) {
                if (!RowGroupPruner::EvalTzdbComparisonValue(
                        sc, cd, ExpressionType::COMPARE_GREATERTHANOREQUALTO,
                        chk.bounds.min_val, chk.col_type) ||
                    !RowGroupPruner::EvalTzdbComparisonValue(
                        sc, cd, ExpressionType::COMPARE_LESSTHANOREQUALTO,
                        chk.bounds.max_val, chk.col_type)) {
                    keep = false;
                    break;
                }
            }
        }
        if (keep) {
            surviving_rgs.push_back(rg);
        } else {
            ++pruned_rgs;
        }
    }

    if (pruned_rgs == 0u) {
        return false;
    }
    SetStorageBackend("tzdb");
    SetStorageIoTransport(IoTransportKindToName(active_tz.tz->transport_kind()));
    AddStorageRgPruned(static_cast<int64_t>(pruned_rgs));
    if (surviving_rgs.empty()) {
        all_pruned_out = true;
        return true;
    }
    uint64_t surviving_rows = 0ULL;
    for (size_t i = 0u; i < surviving_rgs.size(); ++i) {
        surviving_rows += static_cast<uint64_t>(active_tz.tz->row_count(surviving_rgs[i]));
    }
    if ((surviving_rows <= 250000ULL ||
         (surviving_rgs.size() * 8u <= static_cast<size_t>(total_rgs) &&
          surviving_rows <= 4000000ULL)) &&
        LoadPrunedTzdbProbeTable(state, active_tz, surviving_rgs, probe_out)) {
        return true;
    }
    return false;
}

bool CanDirectCoreProbeFilterMask(const ExecNode &node, size_t probe_side,
                                  const std::string &forced_variant) {
    if (node.join_conditions.empty() || node.join_predicate != nullptr ||
        node.join_type == JoinType::MARK) {
        return false;
    }
    if (node.join_type == JoinType::RIGHT_SEMI || node.join_type == JoinType::RIGHT_ANTI) {
        if (probe_side != 1u) {
            return false;
        }
    } else if (node.join_type != JoinType::INNER) {
        if (probe_side != 0u) {
            return false;
        }
    }
    if (!forced_variant.empty()) {
        int32_t hint = TENZZA_JOIN_VARIANT_AUTO;
        if (TryParseForcedJoinVariant(forced_variant, hint) && !IsCoreJoinVariant(hint)) {
            return false;
        }
    }
    for (size_t k = 0u; k < node.join_conditions.size(); ++k) {
        const ExecJoinCondSpec &cond = node.join_conditions[k];
        if (!cond.left || !cond.right) {
            return false;
        }
        if (cond.comparison != ExpressionType::COMPARE_EQUAL &&
            cond.comparison != ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
            return false;
        }
        if (cond.left->return_type != cond.right->return_type) {
            return false;
        }
        const Expression &pexpr = (probe_side == 0u) ? *cond.left : *cond.right;
        const ExpressionClass pcls = pexpr.GetExpressionClass();
        if (pcls != ExpressionClass::BOUND_COLUMN_REF && pcls != ExpressionClass::BOUND_REF &&
            pcls != ExpressionClass::BOUND_CONSTANT) {
            return false;
        }
    }
    return true;
}

namespace {

// ============================================================================
// Intra-Query Scan/Filter CSE Helpers for Self-Joins & Repeated Subplans
// ============================================================================

struct ScanFilterSubplanSig {
    const void *table_identity;
    bool is_tzdb;
    std::vector<std::string> canonical_preds;
    std::vector<int64_t> out_phys_cols;
    std::vector<LogicalType> out_types;
    ScanFilterSubplanSig() : table_identity(nullptr), is_tzdb(false) {}
};

bool CanonicalizeFilterExpr(unique_ptr<Expression> &expr_ptr,
                            const std::unordered_map<uint64_t, int64_t> &bind_to_phys,
                            const std::vector<int64_t> &slot_to_phys) {
    if (!expr_ptr || expr_ptr->IsVolatile()) {
        return false;
    }
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) return false;
        std::unordered_map<uint64_t, int64_t>::const_iterator it =
            bind_to_phys.find(PackSipBindingKey(cr.binding));
        if (it == bind_to_phys.end() || it->second < 0LL) return false;
        expr_ptr = make_uniq<BoundReferenceExpression>(cr.return_type, static_cast<idx_t>(it->second));
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr_ptr->Cast<BoundReferenceExpression>();
        if (br.index >= slot_to_phys.size() || slot_to_phys[br.index] < 0LL) return false;
        expr_ptr = make_uniq<BoundReferenceExpression>(
            br.return_type, static_cast<idx_t>(slot_to_phys[br.index]));
        return true;
    }
    if (cls == ExpressionClass::BOUND_SUBQUERY || cls == ExpressionClass::BOUND_LAMBDA ||
        cls == ExpressionClass::BOUND_LAMBDA_REF || cls == ExpressionClass::BOUND_PARAMETER) {
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && !CanonicalizeFilterExpr(child, bind_to_phys, slot_to_phys)) {
            ok = false;
        }
    });
    return ok;
}

bool ExtractScanFilterSubplanSig(ExecRuntimeState &state, const ExecNode &root,
                                 ScanFilterSubplanSig &sig) {
    sig = ScanFilterSubplanSig();
    if (NodeSubtreeContainsErrorFunc(root)) {
        return false;
    }
    std::vector<const ExecNode *> filters;
    const ExecNode *cur = &root;
    while (cur != nullptr && cur->kind == ExecNodeKind::FILTER && filters.size() < 2u &&
           cur->children.size() == 1u && cur->children[0]) {
        filters.push_back(cur);
        cur = cur->children[0].get();
    }
    if (!cur || cur->kind != ExecNodeKind::SEQ_SCAN || !cur->bind_data ||
        !cur->table_function.projection_pushdown) {
        return false;
    }
    const ExecNode &scan = *cur;
    std::shared_ptr<TzdbTableHandle> tz = ResolveTzdbForScanNode(state, scan);
    if (tz) {
        sig.table_identity = tz.get();
        sig.is_tzdb = true;
    } else if (scan.table_function.name == "seq_scan") {
        TableScanBindData &bind = scan.bind_data->Cast<TableScanBindData>();
        if (!bind.table.IsDuckTable()) return false;
        sig.table_identity = &bind.table.Cast<DuckTableEntry>();
        sig.is_tzdb = false;
    } else {
        return false;
    }

    auto resolve_phys = [&](idx_t rel_col, int64_t &phys_out) -> bool {
        if (rel_col >= scan.column_ids.size()) return false;
        const ColumnIndex &ci = scan.column_ids[rel_col];
        if (!ci.GetChildIndexes().empty()) return false;
        if (ci.IsRowIdColumn()) {
            phys_out = 1000000000LL;
            return true;
        }
        if (ci.IsEmptyColumn() || ci.IsVirtualColumn()) {
            return false;
        }
        phys_out = static_cast<int64_t>(ci.GetPrimaryIndex());
        return true;
    };

    if (scan.table_filters) {
        for (const auto &entry : scan.table_filters->filters) {
            if (!entry.second) continue;
            int64_t phys = -1LL;
            if (!resolve_phys(entry.first, phys)) return false;
            LogicalType ftype = LogicalType::BIGINT;
            if (entry.first < scan.scan_returned_types.size()) {
                ftype = scan.scan_returned_types[entry.first];
            } else if (sig.is_tzdb && phys >= 0LL &&
                       static_cast<uint32_t>(phys) < tz->num_cols()) {
                ftype = tz->duckdb_types()[static_cast<size_t>(phys)];
            } else {
                return false;
            }
            unique_ptr<Expression> ref =
                make_uniq<BoundReferenceExpression>(ftype, static_cast<idx_t>(phys));
            unique_ptr<Expression> fe = entry.second->ToExpression(*ref);
            if (!fe || fe->IsVolatile()) return false;
            sig.canonical_preds.push_back("TF:" + ftype.ToString() + ":" + fe->ToString());
        }
    }

    const bool use_proj = !scan.projection_ids.empty();
    const size_t n_scan_out = scan.output_bindings.size();
    if (n_scan_out == 0u || scan.output_types.size() != n_scan_out) return false;
    std::vector<int64_t> cur_slot_phys(n_scan_out, -1LL);
    std::vector<LogicalType> cur_slot_types(n_scan_out, LogicalType::INVALID);
    std::unordered_map<uint64_t, int64_t> cur_bind_phys;
    for (size_t i = 0u; i < n_scan_out; ++i) {
        const idx_t rel = use_proj ? scan.projection_ids[i] : static_cast<idx_t>(i);
        int64_t phys = -1LL;
        if (!resolve_phys(rel, phys)) return false;
        cur_slot_phys[i] = phys;
        cur_slot_types[i] = scan.output_types[i];
        cur_bind_phys[PackSipBindingKey(scan.output_bindings[i])] = phys;
    }

    for (size_t i = 0u; i < scan.expressions.size(); ++i) {
        if (!scan.expressions[i]) continue;
        unique_ptr<Expression> cp = scan.expressions[i]->Copy();
        if (!CanonicalizeFilterExpr(cp, cur_bind_phys, cur_slot_phys)) return false;
        sig.canonical_preds.push_back("SE:" + cp->return_type.ToString() + ":" + cp->ToString());
    }

    for (size_t f = filters.size(); f > 0u; --f) {
        const ExecNode &flt = *filters[f - 1u];
        for (size_t i = 0u; i < flt.expressions.size(); ++i) {
            if (!flt.expressions[i]) continue;
            unique_ptr<Expression> cp = flt.expressions[i]->Copy();
            if (!CanonicalizeFilterExpr(cp, cur_bind_phys, cur_slot_phys)) return false;
            sig.canonical_preds.push_back("FE:" + cp->return_type.ToString() + ":" + cp->ToString());
        }
        if (!flt.projection_map.empty()) {
            const size_t m = flt.projection_map.size();
            if (flt.output_bindings.size() != m || flt.output_types.size() != m) return false;
            std::vector<int64_t> nsp(m, -1LL);
            std::vector<LogicalType> nst(m, LogicalType::INVALID);
            std::unordered_map<uint64_t, int64_t> nbp;
            for (size_t i = 0u; i < m; ++i) {
                const idx_t src = flt.projection_map[i];
                if (src >= cur_slot_phys.size()) return false;
                nsp[i] = cur_slot_phys[src];
                nst[i] = cur_slot_types[src];
                nbp[PackSipBindingKey(flt.output_bindings[i])] = nsp[i];
            }
            cur_slot_phys = std::move(nsp);
            cur_slot_types = std::move(nst);
            cur_bind_phys = std::move(nbp);
        } else {
            if (flt.output_bindings.size() != cur_slot_phys.size()) return false;
            std::unordered_map<uint64_t, int64_t> nbp;
            for (size_t i = 0u; i < flt.output_bindings.size(); ++i) {
                nbp[PackSipBindingKey(flt.output_bindings[i])] = cur_slot_phys[i];
            }
            cur_bind_phys = std::move(nbp);
        }
    }

    std::sort(sig.canonical_preds.begin(), sig.canonical_preds.end());
    sig.out_phys_cols = std::move(cur_slot_phys);
    sig.out_types = std::move(cur_slot_types);
    return true;
}

bool MapSubsetCols(const ScanFilterSubplanSig &sup, const ScanFilterSubplanSig &sub,
                   std::vector<size_t> &map_out) {
    map_out.clear();
    map_out.reserve(sub.out_phys_cols.size());
    for (size_t j = 0u; j < sub.out_phys_cols.size(); ++j) {
        size_t found = sup.out_phys_cols.size();
        for (size_t i = 0u; i < sup.out_phys_cols.size(); ++i) {
            if (sup.out_phys_cols[i] == sub.out_phys_cols[j] &&
                sup.out_types[i] == sub.out_types[j]) {
                found = i;
                break;
            }
        }
        if (found == sup.out_phys_cols.size()) return false;
        map_out.push_back(found);
    }
    return true;
}

bool CollectSipColBindings(const Expression &expr, std::unordered_set<uint64_t> &out) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        out.insert(PackSipBindingKey(cr.binding));
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF || cls == ExpressionClass::BOUND_SUBQUERY ||
        cls == ExpressionClass::BOUND_LAMBDA || cls == ExpressionClass::BOUND_LAMBDA_REF ||
        cls == ExpressionClass::BOUND_PARAMETER) {
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (ok && !CollectSipColBindings(child, out)) {
            ok = false;
        }
    });
    return ok;
}

uint32_t EstimateSipReductionScore(const ExecNode *n) {
    uint32_t score = 0u;
    const ExecNode *cur = n;
    for (size_t depth = 0u; cur != nullptr && depth < 16u; ++depth) {
        if (cur->kind == ExecNodeKind::PROJECTION) {
            cur = (cur->children.size() == 1u) ? cur->children[0].get() : nullptr;
            continue;
        }
        if (cur->kind == ExecNodeKind::FILTER) {
            score += 2u + static_cast<uint32_t>(cur->expressions.size());
            cur = (cur->children.size() == 1u) ? cur->children[0].get() : nullptr;
            continue;
        }
        if (cur->kind == ExecNodeKind::AGGREGATE || cur->kind == ExecNodeKind::DISTINCT ||
            cur->kind == ExecNodeKind::LIMIT || cur->kind == ExecNodeKind::TOP_N) {
            score += 4u;
            break;
        }
        if (cur->kind == ExecNodeKind::SEQ_SCAN || cur->kind == ExecNodeKind::DIRECT_STORAGE_SCAN) {
            if (cur->table_filters != nullptr && !cur->table_filters->filters.empty()) {
                score += 2u + static_cast<uint32_t>(cur->table_filters->filters.size());
            }
            if (!cur->expressions.empty()) {
                score += 2u + static_cast<uint32_t>(cur->expressions.size());
            }
            break;
        }
        score += 1u;
        break;
    }
    return score;
}

} // namespace

bool AreScanFilterSubplansIdentical(ExecRuntimeState &state, const ExecNode &lhs_node,
                                    const ExecNode &rhs_node) {
    ScanFilterSubplanSig sl, sr;
    if (!ExtractScanFilterSubplanSig(state, lhs_node, sl) ||
        !ExtractScanFilterSubplanSig(state, rhs_node, sr)) {
        return false;
    }
    if (sl.table_identity == nullptr || sl.table_identity != sr.table_identity ||
        sl.is_tzdb != sr.is_tzdb || sl.canonical_preds != sr.canonical_preds) {
        return false;
    }
    std::vector<size_t> m;
    return MapSubsetCols(sl, sr, m) || MapSubsetCols(sr, sl, m);
}

bool TryExecuteIdenticalScanFilterPair(ExecRuntimeState &state, const ExecNode &lhs_node,
                                       const ExecNode &rhs_node, DeviceTable &lhs_out,
                                       DeviceTable &rhs_out) {
    ScanFilterSubplanSig sl, sr;
    if (!ExtractScanFilterSubplanSig(state, lhs_node, sl) ||
        !ExtractScanFilterSubplanSig(state, rhs_node, sr)) {
        return false;
    }
    if (sl.table_identity == nullptr || sl.table_identity != sr.table_identity ||
        sl.is_tzdb != sr.is_tzdb || sl.canonical_preds != sr.canonical_preds) {
        return false;
    }

    std::vector<size_t> sub_map;
    bool lhs_is_super = false;
    if (MapSubsetCols(sl, sr, sub_map)) {
        lhs_is_super = true;
    } else if (MapSubsetCols(sr, sl, sub_map)) {
        lhs_is_super = false;
    } else {
        return false;
    }

    auto derive_from_super = [&](const DeviceTable &sup_tbl, const ExecNode &sub_node,
                                 const std::vector<size_t> &col_map) -> DeviceTable {
        DeviceTable sub_tbl;
        sub_tbl.row_count = sup_tbl.row_count;
        sub_tbl.device_id = sup_tbl.device_id;
        sub_tbl.bindings = sub_node.output_bindings;
        sub_tbl.columns.reserve(col_map.size());
        for (size_t i = 0u; i < col_map.size(); ++i) {
            sub_tbl.columns.push_back(ShareColumn(sup_tbl.columns[col_map[i]]));
        }
        if (sup_tbl.has_filter_bitmask) {
            sub_tbl.has_filter_bitmask = true;
            sub_tbl.filter_bitmask = sup_tbl.filter_bitmask.Share();
            sub_tbl.has_filter_surviving_count = sup_tbl.has_filter_surviving_count;
            sub_tbl.filter_surviving_count = sup_tbl.filter_surviving_count;
        }
        return sub_tbl;
    };

    if (lhs_is_super) {
        lhs_out = ExecuteExecNode(state, lhs_node);
        EnsureHostTableUploadedToGpu(state, lhs_out);
        if (lhs_out.columns.size() != sl.out_phys_cols.size()) {
            rhs_out = ExecuteExecNode(state, rhs_node);
            EnsureHostTableUploadedToGpu(state, rhs_out);
            return true;
        }
        rhs_out = derive_from_super(lhs_out, rhs_node, sub_map);
    } else {
        rhs_out = ExecuteExecNode(state, rhs_node);
        EnsureHostTableUploadedToGpu(state, rhs_out);
        if (rhs_out.columns.size() != sr.out_phys_cols.size()) {
            lhs_out = ExecuteExecNode(state, lhs_node);
            EnsureHostTableUploadedToGpu(state, lhs_out);
            return true;
        }
        lhs_out = derive_from_super(rhs_out, lhs_node, sub_map);
    }
    return true;
}

// ============================================================================
// F5: L2-Bounded Build-Side Bloom + Min/Max SIP Pushdown
// ============================================================================

bool TryExecuteSipHashJoin(ExecRuntimeState &state, const ExecNode &node,
                           DeviceTable &out_table) {
    if (state.disable_specializations) {
        return false;
    }
    if (node.kind != ExecNodeKind::COMPARISON_JOIN || node.children.size() != 2u ||
        !node.children[0] || !node.children[1] || node.join_conditions.empty() ||
        node.join_conditions.size() > TENZZA_JOIN_MAX_KEYS) {
        return false;
    }
    if (node.join_type != JoinType::INNER && node.join_type != JoinType::SEMI &&
        node.join_type != JoinType::RIGHT_SEMI && node.join_type != JoinType::ANTI &&
        node.join_type != JoinType::RIGHT_ANTI && node.join_type != JoinType::LEFT &&
        node.join_type != JoinType::RIGHT) {
        return false;
    }
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasHashJoin() || !api.HasHashJoinProbeBloomBitmask()) {
        return false;
    }
    // Preserve exact forced-variant behavior when a specific non-SIP variant is requested.
    if (!state.forced_variant.empty()) {
        return false;
    }
    // Identical self-join scan+filter subplans have 0% Bloom selectivity and benefit from
    // Scan/Filter CSE in ExecuteJoinNode (evaluating scan+filter ONCE instead of twice).
    if (AreScanFilterSubplansIdentical(state, *node.children[0], *node.children[1])) {
        return false;
    }

    // Collect equi-join conditions and verify identical types & binary collation.
    std::vector<size_t> equi_cond_idxs;
    equi_cond_idxs.reserve(node.join_conditions.size());
    for (size_t k = 0u; k < node.join_conditions.size(); ++k) {
        const ExecJoinCondSpec &cond = node.join_conditions[k];
        if (!cond.left || !cond.right) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*cond.left);
        CheckNonBinaryCollationOrThrow(*cond.right);
        if (cond.comparison == ExpressionType::COMPARE_EQUAL ||
            cond.comparison == ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
            if (cond.left->return_type != cond.right->return_type) {
                return false;
            }
            equi_cond_idxs.push_back(k);
        }
    }
    if (equi_cond_idxs.empty()) {
        return false;
    }

    // Determine probe_side vs build_side and inspect `.tzdb` eligibility.
    SipProbeTzdbPlan tz_plan_0, tz_plan_1;
    const bool has_tz0 = TryAnalyzeSipProbeTzdbPlan(state, *node.children[0], tz_plan_0);
    const bool has_tz1 = TryAnalyzeSipProbeTzdbPlan(state, *node.children[1], tz_plan_1);
    size_t probe_side = 0u, build_side = 1u;
    if (node.join_type == JoinType::RIGHT_SEMI || node.join_type == JoinType::RIGHT_ANTI) {
        probe_side = 1u;
        build_side = 0u;
    } else if (node.join_type == JoinType::INNER) {
        const uint32_t red0 = EstimateSipReductionScore(node.children[0].get());
        const uint32_t red1 = EstimateSipReductionScore(node.children[1].get());
        const uint64_t e0 = node.children[0]->has_estimated_cardinality
                                ? node.children[0]->estimated_cardinality
                                : 0ULL;
        const uint64_t e1 = node.children[1]->has_estimated_cardinality
                                ? node.children[1]->estimated_cardinality
                                : 0ULL;
        if (has_tz1 && !has_tz0) {
            probe_side = 1u;
            build_side = 0u;
        } else if (has_tz0 && has_tz1) {
            const uint64_t r0 = tz_plan_0.tz->total_rows();
            const uint64_t r1 = tz_plan_1.tz->total_rows();
            if (r1 > r0) {
                probe_side = 1u;
                build_side = 0u;
            } else if (r1 == r0) {
                // Equal-row / self-join `.tzdb` tables: put the filtered/reduced side on build so
                // SIP Bloom pushes down onto the unfiltered probe scan (each scan keeps its own
                // table_index and independent local bitmask state).
                if ((red0 > red1 && red1 == 0u) || (e1 > e0 && e1 > 0ULL) ||
                    ((e0 == 0ULL || e1 == 0ULL || e0 == e1) && red0 > red1)) {
                    probe_side = 1u;
                    build_side = 0u;
                }
            }
        } else if (!has_tz0 && !has_tz1) {
            if ((e1 > e0 && e1 > 0ULL) ||
                ((e0 == 0ULL || e1 == 0ULL || e0 == e1) && red0 > red1)) {
                probe_side = 1u;
                build_side = 0u;
            }
        }
    }
    const bool is_anti_join =
        (node.join_type == JoinType::ANTI || node.join_type == JoinType::RIGHT_ANTI);
    const bool is_semi_join =
        (node.join_type == JoinType::SEMI || node.join_type == JoinType::RIGHT_SEMI);
    const bool is_right_join = (node.join_type == JoinType::RIGHT);
    const bool is_outer_probe_join = (node.join_type == JoinType::LEFT);
    const bool can_prune_probe_rows = !is_anti_join && !is_outer_probe_join;
    const SipProbeTzdbPlan *active_tz =
        can_prune_probe_rows
            ? ((probe_side == 0u) ? (has_tz0 ? &tz_plan_0 : nullptr)
                                  : (has_tz1 ? &tz_plan_1 : nullptr))
            : nullptr;
    if (can_prune_probe_rows && NodeSubtreeContainsErrorFunc(*node.children[probe_side])) {
        return false;
    }

    auto finish_empty_sip = [&](bool prune_all_rgs) -> bool {
        if (prune_all_rgs && active_tz != nullptr) {
            SetStorageBackend("tzdb");
            SetStorageIoTransport(IoTransportKindToName(active_tz->tz->transport_kind()));
            if (active_tz->tz->rg_count() > 0u) {
                AddStorageRgPruned(static_cast<int64_t>(active_tz->tz->rg_count()));
            }
        }
        out_table = MakeEmptySipTable(node.output_types, node.output_bindings, state.device_id);
        return true;
    };

    auto finish_unmatched_probe_all = [&](const DeviceTable &btbl) -> bool {
        DeviceTable probe_tbl = ExecuteExecNode(state, *node.children[probe_side]);
        EnsureHostTableUploadedToGpu(state, probe_tbl);
        if (probe_tbl.row_count == 0ULL) {
            out_table = MakeEmptySipTable(node.output_types, node.output_bindings, state.device_id);
            return true;
        }
        DeviceTable res;
        res.row_count = probe_tbl.row_count;
        res.device_id = state.device_id;
        res.bindings = node.output_bindings;
        if (probe_tbl.has_filter_bitmask) {
            res.has_filter_bitmask = true;
            res.filter_bitmask = probe_tbl.filter_bitmask.Share();
            res.has_filter_surviving_count = probe_tbl.has_filter_surviving_count;
            res.filter_surviving_count = probe_tbl.filter_surviving_count;
        }
        auto append_all_null_build = [&](const vector<idx_t> &bmap) {
            if (bmap.empty()) {
                for (size_t c = 0u; c < btbl.columns.size(); ++c) {
                    res.columns.push_back(MakeAllNullColumnOnGpu(
                        btbl.columns[c].logical_type, probe_tbl.row_count, state.device_id));
                }
            } else {
                for (size_t i = 0u; i < bmap.size(); ++i) {
                    res.columns.push_back(MakeAllNullColumnOnGpu(
                        btbl.columns[bmap[i]].logical_type, probe_tbl.row_count, state.device_id));
                }
            }
        };
        if (is_anti_join) {
            AppendSideProjectedCols(
                probe_tbl, (probe_side == 0u) ? node.left_projection_map : node.right_projection_map,
                res);
        } else {
            AppendSideProjectedCols(probe_tbl, node.left_projection_map, res);
            append_all_null_build(node.right_projection_map);
        }
        out_table = std::move(res);
        return true;
    };

    auto finish_no_probe_matches = [&](const DeviceTable &btbl, bool prune_all_rgs) -> bool {
        if (!is_right_join) {
            return finish_empty_sip(prune_all_rgs);
        }
        if (prune_all_rgs && active_tz != nullptr) {
            SetStorageBackend("tzdb");
            SetStorageIoTransport(IoTransportKindToName(active_tz->tz->transport_kind()));
            if (active_tz->tz->rg_count() > 0u) {
                AddStorageRgPruned(static_cast<int64_t>(active_tz->tz->rg_count()));
            }
        }
        if (btbl.row_count == 0ULL) {
            out_table = MakeEmptySipTable(node.output_types, node.output_bindings, state.device_id);
            return true;
        }
        DeviceTable res;
        res.row_count = btbl.row_count;
        res.device_id = state.device_id;
        res.bindings = node.output_bindings;
        const vector<LogicalType> &ltypes = node.children[0]->output_types;
        if (node.left_projection_map.empty()) {
            for (size_t c = 0u; c < ltypes.size(); ++c) {
                res.columns.push_back(
                    MakeAllNullColumnOnGpu(ltypes[c], btbl.row_count, state.device_id));
            }
        } else {
            for (size_t i = 0u; i < node.left_projection_map.size(); ++i) {
                res.columns.push_back(MakeAllNullColumnOnGpu(
                    ltypes[node.left_projection_map[i]], btbl.row_count, state.device_id));
            }
        }
        AppendSideProjectedCols(btbl, node.right_projection_map, res);
        out_table = std::move(res);
        return true;
    };

    // 1. Materialize build side FIRST on GPU.
    //    For SEMI/ANTI with a lazy filter_bitmask and unreferenced wide payload columns,
    //    strip unreferenced build columns BEFORE compacting so wide VARCHAR payloads never compact!
    DeviceTable build_table = ExecuteExecNode(state, *node.children[build_side]);
    EnsureHostTableUploadedToGpu(state, build_table);
    if (build_table.has_filter_bitmask && (is_semi_join || is_anti_join) &&
        !node.join_predicate && build_table.columns.size() >= 2u) {
        std::unordered_set<uint64_t> bkey_binds;
        bool bbinds_ok = true;
        for (size_t k = 0u; k < node.join_conditions.size() && bbinds_ok; ++k) {
            const Expression *bexpr = (build_side == 0u) ? node.join_conditions[k].left.get()
                                                         : node.join_conditions[k].right.get();
            if (!bexpr || !CollectSipColBindings(*bexpr, bkey_binds)) bbinds_ok = false;
        }
        std::vector<size_t> keep_bcols;
        if (bbinds_ok && !bkey_binds.empty()) {
            for (size_t c = 0u; c < build_table.bindings.size() && c < build_table.columns.size(); ++c) {
                if (bkey_binds.find(PackSipBindingKey(build_table.bindings[c])) != bkey_binds.end()) {
                    keep_bcols.push_back(c);
                }
            }
        }
        if (bbinds_ok && !keep_bcols.empty() && keep_bcols.size() < build_table.columns.size()) {
            DeviceTable slim_build;
            slim_build.row_count = build_table.row_count;
            slim_build.device_id = build_table.device_id;
            slim_build.has_filter_bitmask = true;
            slim_build.filter_bitmask = build_table.filter_bitmask.Share();
            slim_build.has_filter_surviving_count = build_table.has_filter_surviving_count;
            slim_build.filter_surviving_count = build_table.filter_surviving_count;
            slim_build.bindings.reserve(keep_bcols.size());
            slim_build.columns.reserve(keep_bcols.size());
            for (size_t i = 0u; i < keep_bcols.size(); ++i) {
                slim_build.bindings.push_back(build_table.bindings[keep_bcols[i]]);
                slim_build.columns.push_back(ShareColumn(build_table.columns[keep_bcols[i]]));
            }
            build_table = std::move(slim_build);
        }
    }
    EnsureCompactedOnGpu(build_table, state.device_id);

    if (build_table.row_count == 0ULL) {
        return can_prune_probe_rows ? finish_empty_sip(true)
                                    : finish_unmatched_probe_all(build_table);
    }

    // 2. Evaluate build equi-join key columns on GPU and build L2-bounded Blocked Bloom + ZoneMap.
    std::vector<DeviceColumn> build_key_cols;
    build_key_cols.reserve(equi_cond_idxs.size());
    std::vector<TenzzaColumnView> build_key_views;
    build_key_views.reserve(equi_cond_idxs.size());
    std::vector<TenzzaJoinKeySpec> bloom_keys;
    bloom_keys.reserve(equi_cond_idxs.size());

    const bool base_direct_probe_mask =
        CanDirectCoreProbeFilterMask(node, probe_side, state.forced_variant);

    for (size_t e = 0u; e < equi_cond_idxs.size(); ++e) {
        const ExecJoinCondSpec &cond = node.join_conditions[equi_cond_idxs[e]];
        const Expression &bexpr = (build_side == 0u) ? *cond.left : *cond.right;
        DeviceColumn bk =
            EvaluateExprOnGpu(state, build_table, bexpr, ExprLoweringSite::JOIN_RESIDUAL);
        if (JoinNeedsFlatKey(bk, state.device_id, false)) {
            EnsureFlatOnGpu(bk, state.device_id);
        }
        TenzzaJoinKeySpec ks;
        std::memset(&ks, 0, sizeof(ks));
        ks.build_col_idx = static_cast<uint32_t>(e);
        ks.probe_col_idx = static_cast<uint32_t>(e);
        ks.is_not_distinct_from =
            (cond.comparison == ExpressionType::COMPARE_NOT_DISTINCT_FROM) ? 1u : 0u;
        ks.cmp_op = static_cast<uint8_t>(TENZZA_JOIN_CMP_EQ);
        bloom_keys.push_back(ks);
        build_key_views.push_back(bk.MakeViewAllowIndexed());
        build_key_cols.push_back(std::move(bk));
    }

    TenzzaTableDesc build_key_desc;
    std::memset(&build_key_desc, 0, sizeof(build_key_desc));
    build_key_desc.num_cols = static_cast<uint32_t>(build_key_views.size());
    build_key_desc.row_count = build_table.row_count;
    build_key_desc.cols = &build_key_views[0];

    const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(state.device_id);
    ColumnBinding live_sip_scan_bind;
    bool can_push_live_sip = false;
    if (can_prune_probe_rows && equi_cond_idxs.size() == 1u &&
        bloom_keys[0].is_not_distinct_from == 0u &&
        IsScalarFixedSipKeyDType(build_key_cols[0].dtype) &&
        !state.disable_specializations && state.forced_variant.empty()) {
        const ExecJoinCondSpec &scond = node.join_conditions[equi_cond_idxs[0]];
        const Expression *spexpr = (probe_side == 0u) ? scond.left.get() : scond.right.get();
        if (spexpr != nullptr &&
            TraceScalarProbeKeyToScanBinding(node.children[probe_side].get(), *spexpr,
                                             live_sip_scan_bind, false, state.dag_cte_cache)) {
            can_push_live_sip = true;
        }
    }

    // Skip building Bloom on tiny J1 SMEM broadcast builds (brows <= 4096) unless live SIP scan
    // pushdown or separate probe compaction can exploit it directly.
    const bool build_bloom_filter =
        (build_table.row_count > 4096ULL) || (!base_direct_probe_mask && can_prune_probe_rows) ||
        can_push_live_sip;
    ScopedSipBloomFilter bloom;
    if (build_bloom_filter) {
        const int32_t brc = api.join_bloom_build(
            &build_key_desc, &bloom_keys[0], static_cast<uint32_t>(bloom_keys.size()), &bloom.handle,
            state.device_id);
        if (brc == TENZZA_JOIN_OK) {
            bloom.active = true;
            state.RecordKernelLaunch(1ULL);
        }
    }
    // Gate Bloom probing empirically: skip saturated Bloom filters (FP rate > 50%).
    const bool bloom_useful = bloom.active && (bloom.handle.bloom_fp_pct <= 50u);

    // 3. Extract build-side [min, max] bounds & check 0-non-null short-circuit on `=` keys.
    std::vector<SipBuildKeyBounds> key_bounds(equi_cond_idxs.size());
    for (size_t e = 0u; e < equi_cond_idxs.size(); ++e) {
        const bool is_ndf = (bloom_keys[e].is_not_distinct_from != 0u);
        const DeviceColumn &bk = build_key_cols[e];
        const bool is_signed_int = (bk.dtype == TENZZA_DTYPE_I8 || bk.dtype == TENZZA_DTYPE_I16 ||
                                    bk.dtype == TENZZA_DTYPE_I32 || bk.dtype == TENZZA_DTYPE_I64);
        const bool want_tzdb_minmax = (active_tz != nullptr);

        if (bloom.active && equi_cond_idxs.size() == 1u && is_signed_int && !is_ndf) {
            if (bloom.handle.has_i64_zonemap == 0u) {
                return can_prune_probe_rows ? finish_no_probe_matches(build_table, true)
                                            : finish_unmatched_probe_all(build_table);
            }
            key_bounds[e].has_non_null = true;
            key_bounds[e].has_null = bk.has_nulls;
            key_bounds[e].min_val = SignedI64ToTypedValue(bloom.handle.min_i64, bk.logical_type);
            key_bounds[e].max_val = SignedI64ToTypedValue(bloom.handle.max_i64, bk.logical_type);
            key_bounds[e].has_bounds = true;
        } else if ((!is_ndf && bk.has_nulls) || want_tzdb_minmax) {
            if (ExtractBuildKeyMinMaxOnGpu(state, bk, want_tzdb_minmax, key_bounds[e])) {
                if (!is_ndf && !key_bounds[e].has_non_null) {
                    return can_prune_probe_rows ? finish_no_probe_matches(build_table, true)
                                                : finish_unmatched_probe_all(build_table);
                }
            }
        }
    }

    // 4. Execute probe side — applying `.tzdb` ZoneMap [min, max] RG pruning when applicable.
    DeviceTable probe_table;
    bool loaded_via_pruned_tzdb = false;
    if (can_prune_probe_rows && active_tz != nullptr && active_tz->tz->rg_count() >= 1u) {
        std::vector<const Expression *> rg_pexprs(equi_cond_idxs.size(), nullptr);
        std::vector<uint8_t> rg_ndf(equi_cond_idxs.size(), 0u);
        for (size_t e = 0u; e < equi_cond_idxs.size(); ++e) {
            const ExecJoinCondSpec &cond = node.join_conditions[equi_cond_idxs[e]];
            rg_pexprs[e] = (probe_side == 0u) ? cond.left.get() : cond.right.get();
            rg_ndf[e] = bloom_keys[e].is_not_distinct_from;
        }
        bool all_pruned = false;
        if (TryPruneTzdbProbeWithBuildBounds(state, *active_tz, rg_pexprs, rg_ndf, key_bounds,
                                             probe_table, all_pruned)) {
            if (all_pruned) {
                return finish_no_probe_matches(build_table, false);
            }
            loaded_via_pruned_tzdb = true;
        }
    }

    bool live_sip_applied = false;
    if (!loaded_via_pruned_tzdb) {
        ScopedActiveSipBloomGuard live_sip_guard;
        if (can_push_live_sip && bloom_useful) {
            ActiveSipBloomBinding sb;
            sb.probe_binding_key = PackSipBindingKey(live_sip_scan_bind);
            sb.bloom = &bloom.handle;
            sb.key_dtype = build_key_cols[0].dtype;
            sb.applied = false;
            live_sip_guard.Push(state.active_sip_blooms, sb);
        }
        probe_table = ExecuteExecNode(state, *node.children[probe_side]);
        live_sip_applied = live_sip_guard.WasApplied();
        live_sip_guard.Pop();
        EnsureHostTableUploadedToGpu(state, probe_table);
    }

    if (probe_table.row_count == 0ULL) {
        return finish_no_probe_matches(build_table, false);
    }

    // 5. Decide whether to fuse Bloom directly inside Core probe vs run ProbeBloomBitmask.
    //    NEVER run ProbeBloomBitmask twice and NEVER drop rows on ANTI/LEFT/RIGHT!
    bool bloom_keys_stable = true;
    for (size_t e = 0u; e < equi_cond_idxs.size(); ++e) {
        const ExecJoinCondSpec &cond = node.join_conditions[equi_cond_idxs[e]];
        const ExpressionClass lc = cond.left->GetExpressionClass();
        const ExpressionClass rc = cond.right->GetExpressionClass();
        if ((lc != ExpressionClass::BOUND_COLUMN_REF && lc != ExpressionClass::BOUND_REF) ||
            (rc != ExpressionClass::BOUND_COLUMN_REF && rc != ExpressionClass::BOUND_REF)) {
            bloom_keys_stable = false;
            break;
        }
    }
    const uint64_t obs_build_rows = EffectiveObservedRows(build_table);
    const uint64_t obs_probe_rows = EffectiveObservedRows(probe_table);
    // Runtime AQE: when an INNER join's materialized build rows exceed observed probe rows (and
    // live SIP was not already applied), drop `pass_bloom` (never pinning `sip_bloom_on_lhs`) so
    // ExecuteJoinOnTables dynamically swaps the smaller side onto build.
    const bool drop_bloom_for_runtime_swap =
        (node.join_type == JoinType::INNER) && !live_sip_applied &&
        (obs_build_rows > obs_probe_rows);
    const bool small_branch_direct = ShouldBypassHeavyJoinSetupForSmallBranch(
        hw, obs_build_rows, obs_probe_rows, static_cast<uint32_t>(equi_cond_idxs.size()));
    const bool large_build_l2_miss = ExceedsHardwareL2JoinBuildThreshold(
        hw, obs_build_rows, static_cast<uint32_t>(equi_cond_idxs.size()));
    const bool runtime_bloom_worth =
        !small_branch_direct &&
        (ShouldEnableRuntimeSipBloom(hw, obs_build_rows, obs_probe_rows) ||
         (bloom_useful && large_build_l2_miss && obs_probe_rows >= 16384ULL &&
          obs_build_rows * 10ULL <= obs_probe_rows * 7ULL));
    // For ANTI/RIGHT_ANTI, NEVER drop rows at scan level (`can_prune_probe_rows` stays false);
    // instead pass the empirically FP-gated L2 Bloom into the probe kernel as a fast-accept pass
    // (Bloom misses are guaranteed unmatched and survive without touching the global hash table!).
    const bool anti_bloom_fast_accept =
        !small_branch_direct && is_anti_join && bloom_useful && bloom_keys_stable &&
        obs_build_rows > 4096ULL && obs_probe_rows >= 16384ULL;

    // Compact sparse masked probe tables (< 25% surviving) or whenever J3 would run
    // instead of probing/partitioning mostly-dead rows.
    const bool sparse_masked_probe =
        probe_table.has_filter_bitmask &&
        ((probe_table.has_filter_surviving_count &&
          probe_table.filter_surviving_count * 4ULL < probe_table.row_count) ||
         large_build_l2_miss);
    const bool direct_probe_mask =
        base_direct_probe_mask && !sparse_masked_probe && !drop_bloom_for_runtime_swap;
    const TenzzaJoinBloomFilterHandle *pass_bloom =
        (!live_sip_applied && !drop_bloom_for_runtime_swap && bloom_useful && bloom_keys_stable &&
         obs_build_rows > 4096ULL && (runtime_bloom_worth || anti_bloom_fast_accept))
            ? &bloom.handle
            : nullptr;

    // For Core direct-bitmask joins (pure-equi INNER/SEMI/RIGHT_SEMI with direct key refs),
    // CoreProbeKernel & J3BlockHistKernel test Bloom inline in the EXACT same pass as hashing,
    // avoiding a redundant probe-key pass and avoiding probe compaction completely.
    // Skip separate ProbeBloomBitmask when live Mode F0 scan pushdown already applied it.
    const bool run_separate_bloom_mask =
        !live_sip_applied && !drop_bloom_for_runtime_swap && can_prune_probe_rows && bloom_useful &&
        !direct_probe_mask && obs_probe_rows > 0ULL && runtime_bloom_worth;

    if (run_separate_bloom_mask) {
        std::vector<DeviceColumn> probe_key_cols;
        probe_key_cols.reserve(equi_cond_idxs.size());
        std::vector<TenzzaColumnView> probe_key_views;
        probe_key_views.reserve(equi_cond_idxs.size());
        bool sip_probe_keys_ok = true;

        for (size_t e = 0u; e < equi_cond_idxs.size(); ++e) {
            const ExecJoinCondSpec &cond = node.join_conditions[equi_cond_idxs[e]];
            const Expression &pexpr = (probe_side == 0u) ? *cond.left : *cond.right;
            DeviceColumn pk =
                EvaluateExprOnGpu(state, probe_table, pexpr, ExprLoweringSite::JOIN_RESIDUAL);
            if (pk.row_count != probe_table.row_count || pk.dtype != build_key_cols[e].dtype) {
                sip_probe_keys_ok = false;
                break;
            }
            if (JoinNeedsFlatKey(pk, state.device_id, false)) {
                EnsureFlatOnGpu(pk, state.device_id);
            }
            probe_key_views.push_back(pk.MakeViewAllowIndexed());
            probe_key_cols.push_back(std::move(pk));
        }

        if (sip_probe_keys_ok) {
            TenzzaTableDesc probe_key_desc;
            std::memset(&probe_key_desc, 0, sizeof(probe_key_desc));
            probe_key_desc.num_cols = static_cast<uint32_t>(probe_key_views.size());
            probe_key_desc.row_count = probe_table.row_count;
            probe_key_desc.cols = &probe_key_views[0];

            const uint64_t mask_words = BitmaskWordCount(probe_table.row_count);
            DeviceBuffer d_sip_mask(mask_words * sizeof(uint64_t), state.device_id);
            uint64_t sip_surviving = 0ULL;
            const uint64_t *d_in_mask =
                probe_table.has_filter_bitmask ? probe_table.filter_bitmask.As<uint64_t>() : nullptr;

            DispatchJoinProbeBloomBitmask(bloom.handle, probe_key_desc, &bloom_keys[0],
                                                static_cast<uint32_t>(bloom_keys.size()),
                                                d_in_mask, d_sip_mask.As<uint64_t>(),
                                                &sip_surviving, state.device_id);
            state.RecordKernelLaunch(1ULL);
            pass_bloom = nullptr; // Already applied Bloom; never probe it a second time!

            if (sip_surviving == 0ULL) {
                return finish_no_probe_matches(build_table, false);
            }
            if (sip_surviving < probe_table.row_count) {
                probe_table.has_filter_bitmask = true;
                probe_table.filter_bitmask = std::move(d_sip_mask);
                probe_table.has_filter_surviving_count = true;
                probe_table.filter_surviving_count = sip_surviving;
                probe_table.filter_surviving_row_ids.Reset();
            }
        }
    }

    const bool bloom_on_lhs = (build_side == 0u);
    // 6. If Core can consume probe_table.filter_bitmask directly (zero compaction, zero gather
    //    on wide VARCHAR keys/payloads!), pass probe_table uncompacted into ExecuteJoinOnTables.
    if (direct_probe_mask) {
        if (probe_side == 0u) {
            out_table = ExecuteJoinOnTables(state, node, probe_table, build_table, nullptr,
                                            pass_bloom, bloom_on_lhs);
        } else {
            out_table = ExecuteJoinOnTables(state, node, build_table, probe_table, nullptr,
                                            pass_bloom, bloom_on_lhs);
        }
        return true;
    }

    // 7. Otherwise, late-probe payload materialization avoids compacting unreferenced wide payloads.
    if (probe_table.has_filter_bitmask && probe_table.columns.size() >= 2u) {
        std::unordered_set<uint64_t> ref_binds;
        bool binds_ok = true;
        for (size_t k = 0u; k < node.join_conditions.size() && binds_ok; ++k) {
            const Expression *pexpr = (probe_side == 0u) ? node.join_conditions[k].left.get()
                                                         : node.join_conditions[k].right.get();
            if (!pexpr || !CollectSipColBindings(*pexpr, ref_binds)) {
                binds_ok = false;
            }
        }
        if (binds_ok && node.join_predicate != nullptr) {
            if (!CollectSipColBindings(*node.join_predicate, ref_binds)) {
                binds_ok = false;
            }
        }
        std::vector<size_t> key_col_idxs;
        if (binds_ok && !ref_binds.empty()) {
            for (size_t c = 0u; c < probe_table.bindings.size(); ++c) {
                if (ref_binds.find(PackSipBindingKey(probe_table.bindings[c])) != ref_binds.end()) {
                    key_col_idxs.push_back(c);
                }
            }
        }
        if (binds_ok && !key_col_idxs.empty() && key_col_idxs.size() < probe_table.columns.size()) {
            uint64_t surviving = 0ULL;
            DeviceBuffer d_surv_ids;
            if (probe_table.has_filter_surviving_count && probe_table.filter_surviving_count == 0ULL) {
                return finish_no_probe_matches(build_table, false);
            }
            if (probe_table.has_filter_surviving_count && !probe_table.filter_surviving_row_ids.Empty()) {
                surviving = probe_table.filter_surviving_count;
                d_surv_ids = probe_table.filter_surviving_row_ids.Share();
            } else {
                const PrimitivesApiTable &papi = GetPrimitivesApi();
                const uint64_t alloc_n = probe_table.has_filter_surviving_count
                                             ? std::max<uint64_t>(1ULL, probe_table.filter_surviving_count)
                                             : probe_table.row_count;
                d_surv_ids.Allocate(alloc_n * sizeof(uint32_t), state.device_id);
                CheckPrimStatus(papi.select_nonzero(nullptr, probe_table.filter_bitmask.As<uint64_t>(),
                                                   probe_table.row_count, d_surv_ids.As<uint32_t>(),
                                                   &surviving, state.device_id),
                               "TryExecuteSipHashJoin:late_probe_select");
                state.RecordKernelLaunch(1ULL);
            }
            if (surviving == 0ULL) {
                return finish_no_probe_matches(build_table, false);
            }
            if (surviving < probe_table.row_count) {
                DeviceTable thin_probe;
                thin_probe.row_count = surviving;
                thin_probe.device_id = state.device_id;
                thin_probe.bindings.reserve(key_col_idxs.size());
                thin_probe.columns.reserve(key_col_idxs.size());
                for (size_t i = 0u; i < key_col_idxs.size(); ++i) {
                    const size_t c = key_col_idxs[i];
                    thin_probe.bindings.push_back(probe_table.bindings[c]);
                    thin_probe.columns.push_back(GatherColumn(
                        probe_table.columns[c], d_surv_ids.As<int32_t>(), surviving, false,
                        state.device_id));
                }
                LateProbePayloadOverride ov;
                if (probe_side == 0u) {
                    ov.orig_lhs = &probe_table;
                    ov.d_lhs_orig_ids = &d_surv_ids;
                    ov.lhs_compacted_rows = surviving;
                    out_table = ExecuteJoinOnTables(state, node, thin_probe, build_table, &ov,
                                                    pass_bloom, bloom_on_lhs);
                } else {
                    ov.orig_rhs = &probe_table;
                    ov.d_rhs_orig_ids = &d_surv_ids;
                    ov.rhs_compacted_rows = surviving;
                    out_table = ExecuteJoinOnTables(state, node, build_table, thin_probe, &ov,
                                                    pass_bloom, bloom_on_lhs);
                }
                return true;
            }
            probe_table.has_filter_bitmask = false;
            probe_table.filter_bitmask.Reset();
        }
    }

    EnsureCompactedOnGpu(probe_table, state.device_id);
    if (probe_side == 0u) {
        out_table = ExecuteJoinOnTables(state, node, probe_table, build_table, nullptr,
                                        pass_bloom, bloom_on_lhs);
    } else {
        out_table = ExecuteJoinOnTables(state, node, build_table, probe_table, nullptr,
                                        pass_bloom, bloom_on_lhs);
    }
    return true;
}

} // namespace tenzza
} // namespace duckdb
