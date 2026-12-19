// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch GPU Join SIP Pushdown (F5), Star-Join Probe->Agg Fusion (F6), and
// Scalar Subquery Folding + VRAM-Resident 2-Stage GPU Agg (F13).
// Strict -std=c++11.

#include "runtime/tcr_fragment_ops_join_sip.hpp"

#include "planner/expr_program_lowerer.hpp"
#include "planner/fragment_pushdown.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "runtime/c_abi_bridge.hpp"
#include "runtime/exec_agg_join_sort_tcr.hpp"
#include "runtime/fragment_subtree_multi_agg_internal.hpp"
#include "runtime/table_cache_invalidation.hpp"
#include "runtime/tcr_primitives_api.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"
#include "tqex/execution/duckdb_storage_stats.hpp"
#include "tqex/execution/row_group_pruner.hpp"
#include "tqex_gpu_column_store_c_api.h"
#include "tqex_tzdb_format.h"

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
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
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
namespace tqex {

// Defined in tcr_fragment_executor.cpp.
void EnsureHostTableUploadedToGpu(TcrExecRuntimeState &state, TcrDeviceTable &tbl);

namespace {

inline uint64_t PackSipBindingKey(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32u) |
           static_cast<uint64_t>(static_cast<uint32_t>(b.column_index));
}

TcrDeviceTable MakeEmptySipTable(const vector<LogicalType> &types,
                                 const vector<ColumnBinding> &bindings, int32_t device_id) {
    TcrDeviceTable tbl;
    tbl.row_count = 0ULL;
    tbl.device_id = device_id;
    tbl.bindings = bindings;
    tbl.columns.reserve(types.size());
    for (size_t i = 0u; i < types.size(); ++i) {
        TqexTcrDType dt = TQEX_TCR_I64;
        if (!TryMapLogicalTypeToBridgeDType(types[i], dt)) {
            throw NotImplementedException("Unsupported column type in empty GPU table: " +
                                          types[i].ToString());
        }
        tbl.columns.push_back(AllocateDeviceColumn(types[i], dt, 0ULL, 0ULL, true, device_id));
    }
    return tbl;
}

struct ScopedSipBloomFilter {
    TqexJoinBloomFilterHandle handle;
    bool active;

    ScopedSipBloomFilter() : active(false) { std::memset(&handle, 0, sizeof(handle)); }
    ~ScopedSipBloomFilter() {
        if (active) {
            const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
            if (api.hash_join_v2_destroy_bloom != nullptr) {
                (void)api.hash_join_v2_destroy_bloom(&handle);
            }
            active = false;
        }
    }

    ScopedSipBloomFilter(const ScopedSipBloomFilter &) = delete;
    ScopedSipBloomFilter &operator=(const ScopedSipBloomFilter &) = delete;
};

bool NodeSubtreeContainsErrorFunc(const TcrExecNode &node) {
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

bool DownloadSingleRowValues(TcrExecRuntimeState &state, const TcrDeviceTable &tbl,
                             std::vector<Value> &vals_out) {
    vals_out.clear();
    if (tbl.row_count != 1ULL) return false;
    vector<LogicalType> types;
    types.reserve(tbl.columns.size());
    for (size_t c = 0u; c < tbl.columns.size(); ++c) types.push_back(tbl.columns[c].logical_type);
    ColumnDataCollection coll(state.exec_ctx.client, types);
    DownloadTcrTableToCollection(state.exec_ctx.client, tbl, state.device_id, coll);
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

std::shared_ptr<TzdbTableHandle> ResolveTzdbForScanNode(TcrExecRuntimeState &state,
                                                        const TcrExecNode &scan_node) {
    if (scan_node.kind != TcrExecNodeKind::SEQ_SCAN || !scan_node.bind_data) {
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

// ============================================================================
// F5 Helpers: Build-Side Min/Max/Count Extraction & `.tzdb` Probe RG Pruning
// ============================================================================

struct SipTzdbColSpec {
    idx_t rel_col_idx;
    uint32_t tzdb_col_idx;
    bool is_row_id;
    bool is_varchar;
    LogicalType logical_type;
    TqexTcrDType dtype;
    SipTzdbColSpec()
        : rel_col_idx(0), tzdb_col_idx(0u), is_row_id(false), is_varchar(false),
          logical_type(LogicalType::BIGINT), dtype(TQEX_TCR_I64) {}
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

TcrDeviceTable ApplyGpuProjectionOnVram(TcrExecRuntimeState &state, const TcrExecNode &proj,
                                        const TcrDeviceTable &stage) {
    if (stage.row_count == 0ULL) {
        return MakeEmptySipTable(proj.output_types, proj.output_bindings, state.device_id);
    }
    TcrDeviceTable next_stage;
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
            next_stage.columns.push_back(ShareTcrColumn(stage.columns[pass_slot]));
            continue;
        }
        TcrDeviceColumn ec = EvaluateExprOnGpu(state, stage, expr, ExprLoweringSite::PROJECTION);
        if (e < proj.output_types.size() && ec.logical_type != proj.output_types[e]) {
            ec = CastColumnOnGpu(state, ec, proj.output_types[e]);
        }
        next_stage.columns.push_back(std::move(ec));
    }
    return next_stage;
}

// Extracts exact (count_non_null, min_val, max_val) on GPU for a single build key column.
bool ExtractBuildKeyMinMaxOnGpu(TcrExecRuntimeState &state, const TcrDeviceColumn &key_col,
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
    if (!api.HasGroupedAggV2()) {
        return false;
    }

    TcrDeviceTable tbl;
    tbl.row_count = key_col.row_count;
    tbl.device_id = state.device_id;
    TcrDeviceColumn work_col = ShareTcrColumn(key_col);
    if (work_col.IsStoreRef() &&
        (state.device_id != 0 || work_col.dtype == TQEX_TCR_I128)) {
        EnsureFlatOnGpu(work_col, state.device_id);
    }
    const TqexTcrDType kdt = work_col.dtype;
    const LogicalType ltype = work_col.logical_type;
    const uint64_t vbytes_est =
        (kdt == TQEX_TCR_VARCHAR)
            ? std::max<uint64_t>(256ULL, work_col.IsFlat() ? work_col.byte_count : 4096ULL)
            : 0ULL;
    tbl.columns.push_back(std::move(work_col));

    const bool do_minmax = want_minmax && (kdt != TQEX_TCR_BOOL);
    TqexGroupAggSpec aggs[3];
    std::memset(aggs, 0, sizeof(aggs));
    aggs[0].agg_op = TQEX_GAGG_OP_COUNT;
    aggs[0].value_col_idx = 0u;
    uint32_t num_aggs = 1u;
    if (do_minmax) {
        aggs[1].agg_op = TQEX_GAGG_OP_MIN;
        aggs[1].value_col_idx = 0u;
        aggs[2].agg_op = TQEX_GAGG_OP_MAX;
        aggs[2].value_col_idx = 0u;
        num_aggs = 3u;
    }

    TqexGroupAggPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.variant_hint = TQEX_GAGG_VARIANT_A0_TREE_RLE;
    plan.num_keys = 0u;
    plan.num_aggs = num_aggs;
    plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    plan.aggs = aggs;

    std::vector<TqexTcrColumnView> in_views;
    const TqexTcrTableDesc in_desc = tbl.BuildTableDesc(in_views);

    uint64_t vcap = std::max<uint64_t>(256ULL, vbytes_est);
    TcrDeviceTable res_tbl;
    res_tbl.row_count = 1ULL;
    res_tbl.device_id = state.device_id;

    for (int attempt = 0; attempt < 2; ++attempt) {
        res_tbl.columns.clear();
        res_tbl.columns.push_back(
            AllocateDeviceColumn(LogicalType::BIGINT, TQEX_TCR_I64, 1ULL, 0ULL, true,
                                 state.device_id));
        if (do_minmax) {
            res_tbl.columns.push_back(
                AllocateDeviceColumn(ltype, kdt, 1ULL, (kdt == TQEX_TCR_VARCHAR) ? vcap : 0ULL,
                                     true, state.device_id));
            res_tbl.columns.push_back(
                AllocateDeviceColumn(ltype, kdt, 1ULL, (kdt == TQEX_TCR_VARCHAR) ? vcap : 0ULL,
                                     true, state.device_id));
        }

        std::vector<TqexTcrColumnView> out_views(num_aggs);
        for (uint32_t a = 0u; a < num_aggs; ++a) {
            out_views[a] = res_tbl.columns[a].MakeMutableView();
        }
        TqexGroupAggResultDesc res_desc;
        std::memset(&res_desc, 0, sizeof(res_desc));
        res_desc.capacity_groups = 1ULL;
        res_desc.out_agg_cols = &out_views[0];

        const int32_t rc = api.grouped_agg_v2_eval(&in_desc, &plan, &res_desc, state.device_id);
        if (rc == TQEX_GAGG_ERR_BUFFER_TOO_SMALL && do_minmax && kdt == TQEX_TCR_VARCHAR &&
            attempt == 0) {
            vcap = std::max<uint64_t>(
                vcap * 2ULL,
                std::max<uint64_t>(out_views[1].byte_count, out_views[2].byte_count) + 64ULL);
            continue;
        }
        if (rc != TQEX_GAGG_OK) {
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

bool TryAnalyzeSipProbeTzdbPlan(TcrExecRuntimeState &state, const TcrExecNode &probe_root,
                                SipProbeTzdbPlan &out) {
    out = SipProbeTzdbPlan();
    const TcrExecNode *cur = &probe_root;
    while (cur && cur->kind == TcrExecNodeKind::PROJECTION && out.proj_chain.size() < 2u &&
           cur->children.size() == 1u && cur->children[0]) {
        out.proj_chain.push_back(cur);
        cur = cur->children[0].get();
    }
    while (cur && cur->kind == TcrExecNodeKind::FILTER && out.filter_chain.size() < 2u &&
           cur->children.size() == 1u && cur->children[0]) {
        out.filter_chain.push_back(cur);
        cur = cur->children[0].get();
    }
    if (!cur || cur->kind != TcrExecNodeKind::SEQ_SCAN || !cur->bind_data ||
        !cur->table_function.projection_pushdown) {
        return false;
    }
    std::shared_ptr<TzdbTableHandle> tz = ResolveTzdbForScanNode(state, *cur);
    if (!tz || tz->rg_count() == 0u || tz->total_rows() == 0ULL) return false;

    const TcrExecNode &scan_node = *cur;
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
            TqexTcrDType dt = TQEX_TCR_I64;
            if (HasNonBinaryVarcharCollationInType(lt, coll) ||
                !TryMapLogicalTypeToBridgeDType(lt, dt) || dt == TQEX_TCR_I128) {
                return false;
            }
            sp.tzdb_col_idx = cidx;
            sp.logical_type = lt;
            sp.dtype = dt;
            sp.is_varchar = (tz->col_schema(cidx).logical_type == TZDB_TYPE_VARCHAR ||
                             dt == TQEX_TCR_VARCHAR);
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
        const TcrExecNode &flt = *out.filter_chain[f - 1u];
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
        const TcrExecNode &proj = *out.proj_chain[p - 1u];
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
                               int32_t device_id, TcrDeviceColumn &col_out) {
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
        col_out = AllocateDeviceColumn(spec.logical_type, TQEX_TCR_I64, total_rows, 0ULL, false, device_id);
        col_out.has_nulls = false;
        col_out.data.CopyFromHost(&h_rids[0], total_rows * sizeof(int64_t));
        return true;
    }

    const uint64_t valid_words = BitmaskWordCount(total_rows);
    std::vector<uint64_t> h_valid(static_cast<size_t>(valid_words), 0ULL);
    bool any_null = false;
    std::string err;

    if (!spec.is_varchar) {
        const uint64_t elem_w = TcrDTypeElementBytes(spec.dtype);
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
    col_out = AllocateDeviceColumn(spec.logical_type, TQEX_TCR_VARCHAR, total_rows, byte_off, any_null, device_id);
    col_out.has_nulls = any_null;
    col_out.byte_count = byte_off;
    if (byte_off > 0ULL) col_out.data.CopyFromHost(&h_bytes[0], byte_off);
    col_out.offsets.CopyFromHost(&h_offs[0], (total_rows + 1ULL) * sizeof(uint32_t));
    col_out.lengths.CopyFromHost(&h_lens[0], total_rows * sizeof(uint32_t));
    if (any_null) col_out.valid_bits.CopyFromHost(&h_valid[0], valid_words * sizeof(uint64_t));
    return true;
}

void ApplyGpuFilterCompactSip(TcrExecRuntimeState &state, TcrDeviceTable &tbl,
                              const vector<unique_ptr<Expression>> &preds) {
    if (tbl.row_count == 0ULL || preds.empty()) {
        return;
    }
    TcrDeviceColumn pred_col =
        EvaluateConjunctionOnGpu(state, tbl, preds, ExprLoweringSite::WHERE_FILTER);
    if (pred_col.dtype != TQEX_TCR_BOOL) {
        pred_col = CastColumnOnGpu(state, pred_col, LogicalType::BOOLEAN);
    }
    TcrDeviceBuffer fbits = PackBoolColumnToBitmaskOnGpu(pred_col, state.device_id);
    tbl.has_filter_bitmask = true;
    tbl.filter_bitmask = std::move(fbits);
    tbl.has_filter_surviving_count = false;
    tbl.filter_surviving_count = 0ULL;
    tbl.filter_surviving_row_ids.Reset();
    EnsureCompactedOnGpu(tbl, state.device_id);
}

bool LoadPrunedTzdbProbeTable(TcrExecRuntimeState &state, const SipProbeTzdbPlan &plan,
                              const std::vector<uint32_t> &surviving_rgs,
                              TcrDeviceTable &probe_out) {
    uint64_t total_rows = 0ULL;
    for (size_t i = 0u; i < surviving_rgs.size(); ++i) {
        total_rows += static_cast<uint64_t>(plan.tz->row_count(surviving_rgs[i]));
    }
    if (total_rows == 0ULL) {
        const TcrExecNode &root =
            !plan.proj_chain.empty()
                ? *plan.proj_chain.front()
                : (!plan.filter_chain.empty() ? *plan.filter_chain.front() : *plan.scan_node);
        probe_out = MakeEmptySipTable(root.output_types, root.output_bindings, state.device_id);
        return true;
    }

    TcrDeviceTable batch_raw;
    batch_raw.row_count = total_rows;
    batch_raw.device_id = state.device_id;
    batch_raw.columns.reserve(plan.batch_cols.size());
    for (size_t c = 0u; c < plan.batch_cols.size(); ++c) {
        TcrDeviceColumn col;
        if (!LoadSipTzdbColumnRgsToGpu(*plan.tz, plan.batch_cols[c], surviving_rgs, total_rows,
                                       state.device_id, col)) {
            return false;
        }
        batch_raw.columns.push_back(std::move(col));
    }
    AddStorageRgLoaded(static_cast<int64_t>(surviving_rgs.size()));
    state.RecordKernelLaunch(1ULL);

    const TcrExecNode &scan_node = *plan.scan_node;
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

    TcrDeviceTable stage;
    stage.row_count = batch_raw.row_count;
    stage.device_id = state.device_id;
    stage.bindings = scan_node.output_bindings;
    const size_t n_scan_out = plan.scan_out_rel_cols.size();
    stage.columns.reserve(n_scan_out);
    for (size_t i = 0u; i < n_scan_out; ++i) {
        const size_t bslot = plan.rel_to_batch_slot.at(plan.scan_out_rel_cols[i]);
        TcrDeviceColumn c = ShareTcrColumn(batch_raw.columns[bslot]);
        if (i < scan_node.output_types.size() && c.logical_type != scan_node.output_types[i]) {
            c = CastColumnOnGpu(state, c, scan_node.output_types[i]);
        }
        stage.columns.push_back(std::move(c));
    }

    if (!scan_node.expressions.empty()) {
        ApplyGpuFilterCompactSip(state, stage, scan_node.expressions);
    }

    for (size_t f = plan.filter_chain.size(); f > 0u; --f) {
        const TcrExecNode &flt = *plan.filter_chain[f - 1u];
        ApplyGpuFilterCompactSip(state, stage, flt.expressions);
        if (!flt.projection_map.empty()) {
            TcrDeviceTable mapped;
            mapped.row_count = stage.row_count;
            mapped.device_id = state.device_id;
            mapped.bindings = flt.output_bindings;
            mapped.columns.reserve(flt.projection_map.size());
            for (size_t p = 0u; p < flt.projection_map.size(); ++p) {
                mapped.columns.push_back(ShareTcrColumn(stage.columns[flt.projection_map[p]]));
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

// ============================================================================
// F6 Helpers: Star-Join Chain Inspection & Zero-Mat Agg Sink Lowering
// ============================================================================

struct StarJoinStageInfo {
    const TcrExecNode *join_node;
    const TcrExecNode *build_node;
    bool build_is_left;

    StarJoinStageInfo() : join_node(nullptr), build_node(nullptr), build_is_left(false) {}
};

struct StarAggItemInfo {
    TqexGroupAggOpKind agg_op;
    LogicalType return_type;
    TqexTcrDType kernel_out_dtype;
    uint8_t decimal_post_scale;
    bool has_value_expr;
    unique_ptr<Expression> value_expr;

    StarAggItemInfo()
        : agg_op(TQEX_GAGG_OP_COUNT_STAR),
          return_type(LogicalType::BIGINT),
          kernel_out_dtype(TQEX_TCR_I64),
          decimal_post_scale(0u),
          has_value_expr(false) {}
};

bool InlineProjIntoExprSip(unique_ptr<Expression> &expr_ptr, const TcrExecNode &proj_node) {
    if (!expr_ptr) {
        return false;
    }
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        for (size_t i = 0u; i < proj_node.output_bindings.size() && i < proj_node.expressions.size();
             ++i) {
            if (proj_node.output_bindings[i] == cr.binding) {
                if (!proj_node.expressions[i]) {
                    return false;
                }
                expr_ptr = proj_node.expressions[i]->Copy();
                return true;
            }
        }
        return false;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr_ptr->Cast<BoundReferenceExpression>();
        if (br.index < proj_node.expressions.size() && proj_node.expressions[br.index]) {
            expr_ptr = proj_node.expressions[br.index]->Copy();
            return true;
        }
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && !InlineProjIntoExprSip(child, proj_node)) {
            ok = false;
        }
    });
    return ok;
}

bool IsEligibleStarInnerEquiJoin(const TcrExecNode &node) {
    if (node.kind != TcrExecNodeKind::COMPARISON_JOIN || node.join_type != JoinType::INNER ||
        node.children.size() != 2u || !node.children[0] || !node.children[1] ||
        node.join_conditions.empty() || node.join_conditions.size() > UINT32_MAX) {
        return false;
    }
    if (node.join_predicate != nullptr) {
        return false;
    }
    for (size_t k = 0u; k < node.join_conditions.size(); ++k) {
        const TcrExecJoinCondSpec &cond = node.join_conditions[k];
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
        if (ExprContainsErrorFunction(*cond.left) || ExprContainsErrorFunction(*cond.right)) {
            return false;
        }
    }
    return true;
}

// Widening integer keys preserve equality, NULLs and error behavior, including
// when a lazy mask skips part of the input. Keep the original payload binding.
const BoundColumnRefExpression *StarKeyInput(const Expression &key, bool allow_widening) {
    const Expression *src = &key;
    if (allow_widening && key.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const auto &cast = key.Cast<BoundCastExpression>();
        const auto dst = key.return_type.id();
        if (cast.try_cast || !cast.child || dst == LogicalTypeId::HUGEINT ||
            dst == LogicalTypeId::UHUGEINT || !subtree_multi_agg_detail::IsLosslessWideningIntCast(
                cast.child->return_type.id(), dst)) return nullptr;
        src = cast.child.get();
    }
    if (src->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) return nullptr;
    const auto &ref = src->Cast<BoundColumnRefExpression>();
    return ref.depth == 0 ? &ref : nullptr;
}

bool CanLowerStarAggExpr(const Expression &expr, ExprLoweringSite site) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) return true;
    ExprLoweringOptions opts;
    opts.site = site;
    const LoweredExprProgram chk = ExprProgramLowerer::LowerExpression(expr, opts);
    return chk.ok && !chk.uses_int128 && chk.string_ops.empty() &&
           chk.program.output_dtype != TQEX_TCR_I128 && chk.program.max_live_regs <= 16u;
}

bool LowerExprToCombinedMultiTableProg(
    const Expression &expr, const std::unordered_map<uint64_t, uint32_t> &combined_bind_map,
    uint32_t total_combined_cols, ExprLoweringSite site, LoweredExprProgram &out_prog) {
    if (total_combined_cols > 255u) {
        return false;
    }
    ExprLoweringOptions opts;
    opts.site = site;
    out_prog = ExprProgramLowerer::LowerExpression(expr, opts);
    if (!out_prog.ok || out_prog.uses_int128 || !out_prog.string_ops.empty() ||
        out_prog.program.collation_is_non_binary != 0u ||
        out_prog.program.output_dtype == TQEX_TCR_I128 ||
        out_prog.program.max_live_regs > 16u || out_prog.program.num_instructions == 0u ||
        out_prog.program.num_instructions > TQEX_EXPR_MAX_INSTRUCTIONS) {
        return false;
    }
    std::vector<uint8_t> remap(out_prog.inputs.size(), 0u);
    for (size_t i = 0u; i < out_prog.inputs.size(); ++i) {
        if (out_prog.inputs[i].is_bound_ref) {
            return false;
        }
        std::unordered_map<uint64_t, uint32_t>::const_iterator it =
            combined_bind_map.find(PackSipBindingKey(out_prog.inputs[i].binding));
        if (it == combined_bind_map.end() || it->second > 255u) {
            return false;
        }
        remap[i] = static_cast<uint8_t>(it->second);
    }
    for (uint16_t pc = 0u; pc < out_prog.program.num_instructions; ++pc) {
        TqexExprInstr &ins = out_prog.program.instructions[pc];
        if (ins.result_type == TQEX_TCR_I128) {
            return false;
        }
        if (ins.opcode == TQEX_EOP_COLUMN) {
            if (ins.src0_reg >= remap.size()) {
                return false;
            }
            ins.src0_reg = remap[ins.src0_reg];
        }
    }
    out_prog.program.num_inputs = static_cast<uint8_t>(total_combined_cols);
    return true;
}

TcrDeviceTable MakeEmptyStarUngroupedRow(TcrExecRuntimeState &state, const TcrExecNode &agg_node,
                                         const std::vector<StarAggItemInfo> &items) {
    TcrDeviceTable out;
    out.row_count = 1ULL;
    out.device_id = state.device_id;
    out.bindings = agg_node.output_bindings;
    out.columns.reserve(items.size());
    for (size_t a = 0u; a < items.size(); ++a) {
        if (items[a].agg_op == TQEX_GAGG_OP_COUNT_STAR || items[a].agg_op == TQEX_GAGG_OP_COUNT) {
            out.columns.push_back(MakeConstantColumnOnGpu(
                Value::BIGINT(0LL), items[a].return_type, 1ULL, state.device_id));
        } else {
            out.columns.push_back(
                MakeAllNullColumnOnGpu(items[a].return_type, 1ULL, state.device_id));
        }
    }
    return out;
}

// ============================================================================
// F13 Helpers: Scalar Binding Substitution & Broadcast Projection
// ============================================================================

bool SubstituteScalarRefsInExpr(unique_ptr<Expression> &expr_ptr,
                                const std::unordered_map<uint64_t, Value> &scalar_map) {
    if (!expr_ptr) {
        return false;
    }
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        std::unordered_map<uint64_t, Value>::const_iterator it =
            scalar_map.find(PackSipBindingKey(cr.binding));
        if (it != scalar_map.end()) {
            Value v = it->second;
            if (v.type() != cr.return_type) {
                v = v.IsNull() ? Value(cr.return_type) : v.DefaultCastAs(cr.return_type);
            }
            expr_ptr = make_uniq<BoundConstantExpression>(std::move(v));
        }
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF || cls == ExpressionClass::BOUND_SUBQUERY ||
        cls == ExpressionClass::BOUND_LAMBDA || cls == ExpressionClass::BOUND_LAMBDA_REF ||
        cls == ExpressionClass::BOUND_PARAMETER) {
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && !SubstituteScalarRefsInExpr(child, scalar_map)) {
            ok = false;
        }
    });
    return ok;
}

TcrDeviceColumn MakeScalarBroadcastColumn(const Value &val, const LogicalType &ltype,
                                          uint64_t row_count, int32_t device_id) {
    if (val.IsNull()) {
        return MakeAllNullColumnOnGpu(ltype, row_count, device_id);
    }
    return MakeConstantColumnOnGpu(val, ltype, row_count, device_id);
}

void AppendSideProjectedCols(const TcrDeviceTable &src, const vector<idx_t> &proj_map,
                             TcrDeviceTable &dst) {
    if (proj_map.empty()) {
        for (size_t c = 0u; c < src.columns.size(); ++c) {
            dst.columns.push_back(ShareTcrColumn(src.columns[c]));
        }
    } else {
        for (size_t i = 0u; i < proj_map.size(); ++i) {
            dst.columns.push_back(ShareTcrColumn(src.columns[proj_map[i]]));
        }
    }
}

void AppendScalarBroadcastProjectedCols(const TcrDeviceTable &scalar_tbl,
                                        const std::vector<Value> &scalar_vals,
                                        const vector<idx_t> &proj_map, uint64_t out_rows,
                                        int32_t device_id, TcrDeviceTable &dst) {
    if (proj_map.empty()) {
        for (size_t c = 0u; c < scalar_tbl.columns.size(); ++c) {
            dst.columns.push_back(MakeScalarBroadcastColumn(
                scalar_vals[c], scalar_tbl.columns[c].logical_type, out_rows, device_id));
        }
    } else {
        for (size_t i = 0u; i < proj_map.size(); ++i) {
            const idx_t c = proj_map[i];
            dst.columns.push_back(MakeScalarBroadcastColumn(
                scalar_vals[c], scalar_tbl.columns[c].logical_type, out_rows, device_id));
        }
    }
}

} // namespace

// ============================================================================
// F5: Build-Side Bloom + Min/Max SIP Pushdown
// ============================================================================

bool TryExecuteSipHashJoin(TcrExecRuntimeState &state, const TcrExecNode &node,
                           TcrDeviceTable &out_table) {
    if (node.kind != TcrExecNodeKind::COMPARISON_JOIN || node.children.size() != 2u ||
        !node.children[0] || !node.children[1] || node.join_conditions.empty() ||
        node.join_conditions.size() > TQEX_HASH_JOIN_MAX_KEYS) {
        return false;
    }
    if (node.join_type != JoinType::INNER && node.join_type != JoinType::SEMI &&
        node.join_type != JoinType::RIGHT_SEMI) {
        return false;
    }
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasHashJoinV2() || !api.HasHashJoinV2ProbeBloomBitmask()) {
        return false;
    }
    // Preserve exact forced-variant behavior when a specific non-SIP variant is requested.
    if (!state.forced_variant.empty()) {
        return false;
    }

    // Collect equi-join conditions and verify identical types & binary collation.
    std::vector<size_t> equi_cond_idxs;
    equi_cond_idxs.reserve(node.join_conditions.size());
    for (size_t k = 0u; k < node.join_conditions.size(); ++k) {
        const TcrExecJoinCondSpec &cond = node.join_conditions[k];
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
    if (node.join_type == JoinType::RIGHT_SEMI) {
        probe_side = 1u; build_side = 0u;
    } else if (node.join_type == JoinType::INNER) {
        if ((has_tz1 && !has_tz0) ||
            (has_tz0 && has_tz1 && tz_plan_1.tz->total_rows() > tz_plan_0.tz->total_rows())) {
            probe_side = 1u; build_side = 0u;
        } else if (!has_tz0 && !has_tz1) {
            const uint64_t e0 = node.children[0]->has_estimated_cardinality ? node.children[0]->estimated_cardinality : 0ULL;
            const uint64_t e1 = node.children[1]->has_estimated_cardinality ? node.children[1]->estimated_cardinality : 0ULL;
            if (e1 > e0 && e1 > 0ULL) { probe_side = 1u; build_side = 0u; }
        }
    }
    const SipProbeTzdbPlan *active_tz =
        (probe_side == 0u) ? (has_tz0 ? &tz_plan_0 : nullptr) : (has_tz1 ? &tz_plan_1 : nullptr);
    if (NodeSubtreeContainsErrorFunc(*node.children[probe_side])) return false;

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

    // 1. Materialize build side FIRST on GPU.
    TcrDeviceTable build_table = ExecuteTcrExecNode(state, *node.children[build_side]);
    EnsureHostTableUploadedToGpu(state, build_table);
    EnsureCompactedOnGpu(build_table, state.device_id);

    if (build_table.row_count == 0ULL) {
        return finish_empty_sip(true);
    }

    // 2. Evaluate build equi-join key columns on GPU and build Blocked Bloom + ZoneMap filter.
    std::vector<TcrDeviceColumn> build_key_cols;
    build_key_cols.reserve(equi_cond_idxs.size());
    std::vector<TqexTcrColumnView> build_key_views;
    build_key_views.reserve(equi_cond_idxs.size());
    std::vector<TqexJoinKeySpec> bloom_keys;
    bloom_keys.reserve(equi_cond_idxs.size());

    for (size_t e = 0u; e < equi_cond_idxs.size(); ++e) {
        const TcrExecJoinCondSpec &cond = node.join_conditions[equi_cond_idxs[e]];
        const Expression &bexpr = (build_side == 0u) ? *cond.left : *cond.right;
        TcrDeviceColumn bk =
            EvaluateExprOnGpu(state, build_table, bexpr, ExprLoweringSite::JOIN_RESIDUAL);
        if (bk.IsStoreRef() &&
            (state.device_id != 0 || bk.dtype == TQEX_TCR_I128)) {
            EnsureFlatOnGpu(bk, state.device_id);
        }
        TqexJoinKeySpec ks;
        std::memset(&ks, 0, sizeof(ks));
        ks.build_col_idx = static_cast<uint32_t>(e);
        ks.probe_col_idx = static_cast<uint32_t>(e);
        ks.is_not_distinct_from =
            (cond.comparison == ExpressionType::COMPARE_NOT_DISTINCT_FROM) ? 1u : 0u;
        ks.cmp_op = static_cast<uint8_t>(TQEX_JOIN_CMP_EQ);
        bloom_keys.push_back(ks);
        build_key_views.push_back(bk.MakeView());
        build_key_cols.push_back(std::move(bk));
    }

    TqexTcrTableDesc build_key_desc;
    std::memset(&build_key_desc, 0, sizeof(build_key_desc));
    build_key_desc.num_cols = static_cast<uint32_t>(build_key_views.size());
    build_key_desc.row_count = build_table.row_count;
    build_key_desc.cols = &build_key_views[0];

    ScopedSipBloomFilter bloom;
    const int32_t brc = api.hash_join_v2_build_bloom(
        &build_key_desc, &bloom_keys[0], static_cast<uint32_t>(bloom_keys.size()), &bloom.handle,
        state.device_id);
    if (brc == TQEX_JOIN_OK) {
        bloom.active = true;
        state.RecordKernelLaunch(1ULL);
    }

    // 3. Extract build-side [min, max] bounds & check 0-non-null short-circuit on `=` keys.
    std::vector<SipBuildKeyBounds> key_bounds(equi_cond_idxs.size());
    for (size_t e = 0u; e < equi_cond_idxs.size(); ++e) {
        const bool is_ndf = (bloom_keys[e].is_not_distinct_from != 0u);
        const TcrDeviceColumn &bk = build_key_cols[e];
        const bool is_signed_int = (bk.dtype == TQEX_TCR_I8 || bk.dtype == TQEX_TCR_I16 ||
                                    bk.dtype == TQEX_TCR_I32 || bk.dtype == TQEX_TCR_I64);
        const bool want_tzdb_minmax = (active_tz != nullptr);

        if (bloom.active && equi_cond_idxs.size() == 1u && is_signed_int && !is_ndf) {
            if (bloom.handle.has_i64_zonemap == 0u) {
                return finish_empty_sip(true);
            }
            key_bounds[e].has_non_null = true;
            key_bounds[e].has_null = bk.has_nulls;
            key_bounds[e].min_val = SignedI64ToTypedValue(bloom.handle.min_i64, bk.logical_type);
            key_bounds[e].max_val = SignedI64ToTypedValue(bloom.handle.max_i64, bk.logical_type);
            key_bounds[e].has_bounds = true;
        } else if ((!is_ndf && bk.has_nulls) || want_tzdb_minmax) {
            if (ExtractBuildKeyMinMaxOnGpu(state, bk, want_tzdb_minmax, key_bounds[e])) {
                if (!is_ndf && !key_bounds[e].has_non_null) {
                    return finish_empty_sip(true);
                }
            }
        }
    }

    // 4. Execute probe side — applying `.tzdb` ZoneMap [min, max] RG pruning when applicable.
    TcrDeviceTable probe_table;
    bool loaded_via_pruned_tzdb = false;
    if (active_tz != nullptr && active_tz->tz->rg_count() >= 1u) {
        struct TzdbKeyRangeCheck {
            uint32_t tzdb_col_idx;
            LogicalType col_type;
            bool is_ndf;
            SipBuildKeyBounds bounds;
        };
        std::vector<TzdbKeyRangeCheck> sip_rg_checks;
        for (size_t e = 0u; e < equi_cond_idxs.size(); ++e) {
            if (!key_bounds[e].has_bounds && !key_bounds[e].has_null) {
                continue;
            }
            const TcrExecJoinCondSpec &cond = node.join_conditions[equi_cond_idxs[e]];
            const Expression &pexpr = (probe_side == 0u) ? *cond.left : *cond.right;
            if (pexpr.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
                continue;
            }
            const BoundColumnRefExpression &cr = pexpr.Cast<BoundColumnRefExpression>();
            if (cr.depth != 0) {
                continue;
            }
            const uint64_t pk = PackSipBindingKey(cr.binding);
            std::unordered_map<uint64_t, uint32_t>::const_iterator it =
                active_tz->root_bind_to_tzdb_col.find(pk);
            if (it == active_tz->root_bind_to_tzdb_col.end()) {
                continue;
            }
            TzdbKeyRangeCheck chk;
            chk.tzdb_col_idx = it->second;
            chk.col_type = active_tz->root_bind_to_type.at(pk);
            chk.is_ndf = (bloom_keys[e].is_not_distinct_from != 0u);
            chk.bounds = key_bounds[e];
            sip_rg_checks.push_back(std::move(chk));
        }

        if (!sip_rg_checks.empty()) {
            const uint32_t total_rgs = active_tz->tz->rg_count();
            std::vector<uint32_t> surviving_rgs;
            surviving_rgs.reserve(total_rgs);
            uint32_t pruned_rgs = 0u;

            for (uint32_t rg = 0u; rg < total_rgs; ++rg) {
                if (active_tz->tz->row_count(rg) == 0u) {
                    ++pruned_rgs;
                    continue;
                }
                bool keep = true;
                if (active_tz->scan_node->table_filters) {
                    for (const auto &entry : active_tz->scan_node->table_filters->filters) {
                        if (!entry.second) {
                            continue;
                        }
                        const size_t bslot = active_tz->rel_to_batch_slot.at(entry.first);
                        const SipTzdbColSpec &sp = active_tz->batch_cols[bslot];
                        if (sp.is_row_id) {
                            continue;
                        }
                        const TzdbColSchema &sc = active_tz->tz->col_schema(sp.tzdb_col_idx);
                        const TzdbChunkDesc &cd = active_tz->tz->chunk(sp.tzdb_col_idx, rg);
                        if (!RowGroupPruner::EvalTableFilterOnTzdbChunk(*entry.second, sc, cd,
                                                                        sp.logical_type)) {
                            keep = false;
                            break;
                        }
                    }
                }
                for (size_t k = 0u; keep && k < sip_rg_checks.size(); ++k) {
                    const TzdbKeyRangeCheck &chk = sip_rg_checks[k];
                    const TzdbColSchema &sc = active_tz->tz->col_schema(chk.tzdb_col_idx);
                    const TzdbChunkDesc &cd = active_tz->tz->chunk(chk.tzdb_col_idx, rg);
                    if (chk.is_ndf) {
                        if (chk.bounds.has_null && cd.zone_map.null_count > 0ULL) {
                            continue; // RG has NULLs that match build-side NULL via IS NOT DISTINCT
                        }
                        if (!chk.bounds.has_bounds) {
                            // Build only had NULLs and RG has 0 NULLs -> prune RG!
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

            if (pruned_rgs > 0u) {
                SetStorageBackend("tzdb");
                SetStorageIoTransport(IoTransportKindToName(active_tz->tz->transport_kind()));
                AddStorageRgPruned(static_cast<int64_t>(pruned_rgs));
                if (surviving_rgs.empty()) {
                    return finish_empty_sip(false);
                }
                uint64_t surviving_rows = 0ULL;
                for (size_t i = 0u; i < surviving_rgs.size(); ++i) {
                    surviving_rows += static_cast<uint64_t>(active_tz->tz->row_count(surviving_rgs[i]));
                }
                if ((surviving_rows <= 250000ULL ||
                     (surviving_rgs.size() * 8u <= static_cast<size_t>(total_rgs) &&
                      surviving_rows <= 4000000ULL)) &&
                    LoadPrunedTzdbProbeTable(state, *active_tz, surviving_rgs, probe_table)) {
                    loaded_via_pruned_tzdb = true;
                }
            }
        }
    }

    if (!loaded_via_pruned_tzdb) {
        probe_table = ExecuteTcrExecNode(state, *node.children[probe_side]);
        EnsureHostTableUploadedToGpu(state, probe_table);
    }

    if (probe_table.row_count == 0ULL) {
        return finish_empty_sip(false);
    }

    // SEMI keeps the same build input. Both stages use the same ordered equi-key
    // subsequence and NULL flags. Restrict borrowing to stable column reads.
    const TqexJoinBloomFilterHandle *semi_bloom = nullptr;
    if (bloom.active && node.join_type != JoinType::INNER) {
        bool stable = true;
        for (size_t e = 0u; e < equi_cond_idxs.size(); ++e) {
            const TcrExecJoinCondSpec &cond = node.join_conditions[equi_cond_idxs[e]];
            if (cond.left->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
                cond.right->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
                build_key_cols[e].dtype == TQEX_TCR_VARCHAR) {
                stable = false;
                break;
            }
        }
        if (stable) semi_bloom = &bloom.handle;
    }
    // A narrow integer domain relative to build rows suggests a dense filter.
    // Fuse its check into the exact probe, avoiding a separate mask + gather.
    // Sparse domains, table-level pruning and residuals retain early pruning.
    const bool fuse_bloom = semi_bloom && !active_tz && !node.join_predicate &&
        node.join_conditions.size() == 1u && semi_bloom->has_i64_zonemap &&
        (static_cast<uint64_t>(semi_bloom->max_i64) -
         static_cast<uint64_t>(semi_bloom->min_i64)) / 2u < build_table.row_count;
    if (bloom.active && !fuse_bloom && probe_table.row_count > 0ULL &&
        (probe_table.row_count >= build_table.row_count || probe_table.has_filter_bitmask)) {
        std::vector<TcrDeviceColumn> probe_key_cols;
        probe_key_cols.reserve(equi_cond_idxs.size());
        std::vector<TqexTcrColumnView> probe_key_views;
        probe_key_views.reserve(equi_cond_idxs.size());
        bool sip_probe_keys_ok = true;

        for (size_t e = 0u; e < equi_cond_idxs.size(); ++e) {
            const TcrExecJoinCondSpec &cond = node.join_conditions[equi_cond_idxs[e]];
            const Expression &pexpr = (probe_side == 0u) ? *cond.left : *cond.right;
            TcrDeviceColumn pk =
                EvaluateExprOnGpu(state, probe_table, pexpr, ExprLoweringSite::JOIN_RESIDUAL);
            if (pk.row_count != probe_table.row_count || pk.dtype != build_key_cols[e].dtype) {
                sip_probe_keys_ok = false;
                break;
            }
            if (pk.IsStoreRef() &&
                (state.device_id != 0 || pk.dtype == TQEX_TCR_I128)) {
                EnsureFlatOnGpu(pk, state.device_id);
            }
            probe_key_views.push_back(pk.MakeView());
            probe_key_cols.push_back(std::move(pk));
        }

        if (sip_probe_keys_ok) {
            TqexTcrTableDesc probe_key_desc;
            std::memset(&probe_key_desc, 0, sizeof(probe_key_desc));
            probe_key_desc.num_cols = static_cast<uint32_t>(probe_key_views.size());
            probe_key_desc.row_count = probe_table.row_count;
            probe_key_desc.cols = &probe_key_views[0];

            const uint64_t mask_words = BitmaskWordCount(probe_table.row_count);
            TcrDeviceBuffer d_sip_mask(mask_words * sizeof(uint64_t), state.device_id);
            uint64_t sip_surviving = 0ULL;
            const uint64_t *d_in_mask =
                probe_table.has_filter_bitmask ? probe_table.filter_bitmask.As<uint64_t>() : nullptr;

            DispatchHashJoinV2ProbeBloomBitmask(bloom.handle, probe_key_desc, &bloom_keys[0],
                                                static_cast<uint32_t>(bloom_keys.size()),
                                                d_in_mask, d_sip_mask.As<uint64_t>(),
                                                &sip_surviving, state.device_id);
            state.RecordKernelLaunch(1ULL);

            if (sip_surviving == 0ULL) {
                return finish_empty_sip(false);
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

    // 6. Late-probe payload materialization when probe carries a selective SIP/filter bitmask
    //    over >= 2 columns, avoiding decompressing/gathering non-key payload columns for dead rows.
    if (probe_table.has_filter_bitmask && !node.join_predicate && probe_table.columns.size() >= 2u) {
        std::unordered_set<uint64_t> key_binds;
        bool binds_ok = true;
        for (size_t k = 0u; k < node.join_conditions.size() && binds_ok; ++k) {
            const Expression *pexpr = (probe_side == 0u) ? node.join_conditions[k].left.get()
                                                         : node.join_conditions[k].right.get();
            if (!pexpr || !CollectSipColBindings(*pexpr, key_binds)) {
                binds_ok = false;
            }
        }
        std::vector<size_t> key_col_idxs;
        if (binds_ok && !key_binds.empty()) {
            for (size_t c = 0u; c < probe_table.bindings.size(); ++c) {
                if (key_binds.find(PackSipBindingKey(probe_table.bindings[c])) != key_binds.end()) {
                    key_col_idxs.push_back(c);
                }
            }
        }
        if (binds_ok && !key_col_idxs.empty() && key_col_idxs.size() < probe_table.columns.size()) {
            const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
            TcrDeviceBuffer d_surv_ids(probe_table.row_count * sizeof(uint32_t), state.device_id);
            uint64_t surviving = 0ULL;
            CheckTcrStatus(papi.select_nonzero(nullptr, probe_table.filter_bitmask.As<uint64_t>(),
                                               probe_table.row_count, d_surv_ids.As<uint32_t>(),
                                               &surviving, state.device_id),
                           "TryExecuteSipHashJoin:late_probe_select");
            state.RecordKernelLaunch(1ULL);
            if (surviving == 0ULL) {
                return finish_empty_sip(false);
            }
            if (surviving < probe_table.row_count) {
                TcrDeviceTable thin_probe;
                thin_probe.row_count = surviving;
                thin_probe.device_id = state.device_id;
                thin_probe.bindings.reserve(key_col_idxs.size());
                thin_probe.columns.reserve(key_col_idxs.size());
                for (size_t i = 0u; i < key_col_idxs.size(); ++i) {
                    const size_t c = key_col_idxs[i];
                    thin_probe.bindings.push_back(probe_table.bindings[c]);
                    thin_probe.columns.push_back(GatherTcrColumn(
                        probe_table.columns[c], d_surv_ids.As<int32_t>(), surviving, false,
                        state.device_id));
                }
                LateProbePayloadOverride ov;
                if (probe_side == 0u) {
                    ov.orig_lhs = &probe_table;
                    ov.d_lhs_orig_ids = &d_surv_ids;
                    ov.lhs_compacted_rows = surviving;
                    out_table = ExecuteJoinOnTables(state, node, thin_probe, build_table, &ov, semi_bloom);
                } else {
                    ov.orig_rhs = &probe_table;
                    ov.d_rhs_orig_ids = &d_surv_ids;
                    ov.rhs_compacted_rows = surviving;
                    out_table = ExecuteJoinOnTables(state, node, build_table, thin_probe, &ov, semi_bloom);
                }
                return true;
            }
            probe_table.has_filter_bitmask = false;
            probe_table.filter_bitmask.Reset();
        }
    }

    EnsureCompactedOnGpu(probe_table, state.device_id);
    if (probe_side == 0u) {
        out_table = ExecuteJoinOnTables(state, node, probe_table, build_table, nullptr, semi_bloom);
    } else {
        out_table = ExecuteJoinOnTables(state, node, build_table, probe_table, nullptr, semi_bloom);
    }
    return true;
}

// ============================================================================
// F6: Star-Join `Hash Join Probe -> Grouped Agg` Zero-Mat Fusion
// ============================================================================

bool TryExecuteStarJoinAggFusion(TcrExecRuntimeState &state, const TcrExecNode &agg_node,
                                 TcrDeviceTable &out_table) {
    if (agg_node.kind != TcrExecNodeKind::AGGREGATE || agg_node.children.size() != 1u ||
        !agg_node.children[0] || agg_node.has_extended_aggs || agg_node.has_grouping_sets ||
        agg_node.has_agg_filters || agg_node.groups.size() > TQEX_GROUPED_AGG_MAX_KEYS ||
        agg_node.expressions.empty() || agg_node.expressions.size() > TQEX_GROUPED_AGG_MAX_AGGS) {
        return false;
    }
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasHashJoinV2()) {
        return false;
    }

    // Check forced variant compatibility cleanly.
    int32_t join_variant_hint = TQEX_JOIN_VARIANT_AUTO;
    if (!state.forced_variant.empty()) {
        if (TryParseForcedJoinVariant(state.forced_variant, join_variant_hint)) {
            if (!IsCoreJoinVariant(join_variant_hint)) return false;
        } else if (!(state.forced_variant == "agg.a0_tree_rle" && agg_node.groups.empty()) &&
                   !(state.forced_variant == "agg.a4_global_hash" && !agg_node.groups.empty())) {
            return false;
        }
    }

    // Peel up to 2 intermediate PROJECTION nodes between AGGREGATE and top INNER equi-join.
    std::vector<const TcrExecNode *> peeled_projs;
    const TcrExecNode *cur = agg_node.children[0].get();
    while (cur != nullptr && cur->kind == TcrExecNodeKind::PROJECTION &&
           peeled_projs.size() < 2u && cur->children.size() == 1u && cur->children[0]) {
        for (size_t i = 0u; i < cur->expressions.size(); ++i) {
            if (!cur->expressions[i] || ExprContainsErrorFunction(*cur->expressions[i])) {
                return false;
            }
        }
        peeled_projs.push_back(cur);
        cur = cur->children[0].get();
    }
    if (cur == nullptr || !IsEligibleStarInnerEquiJoin(*cur)) {
        return false;
    }

    // Walk down 1..8 linear INNER equi-join stages to identify build_tables[0..S-1] & probe_node.
    std::vector<StarJoinStageInfo> top_down_stages;
    const TcrExecNode *probe_node = nullptr;
    const TcrExecNode *jcur = cur;
    while (jcur != nullptr && top_down_stages.size() < TQEX_HASH_JOIN_MAX_CHAIN_DEPTH) {
        const TcrExecNode *c0 = jcur->children[0].get(), *c1 = jcur->children[1].get();
        const bool j0 = IsEligibleStarInnerEquiJoin(*c0), j1 = IsEligibleStarInnerEquiJoin(*c1);
        if (j0 != j1) {
            StarJoinStageInfo st;
            st.join_node = jcur;
            st.build_is_left = j1;
            st.build_node = j1 ? c0 : c1;
            top_down_stages.push_back(st);
            jcur = j1 ? c1 : c0;
        } else {
            SipProbeTzdbPlan tp0, tp1;
            const bool tz0 = TryAnalyzeSipProbeTzdbPlan(state, *c0, tp0);
            const bool tz1 = TryAnalyzeSipProbeTzdbPlan(state, *c1, tp1);
            bool build_is_left = (tz1 && !tz0) ||
                                 (tz0 && tz1 && tp1.tz->total_rows() > tp0.tz->total_rows());
            if (!tz0 && !tz1) {
                const uint64_t e0 = c0->has_estimated_cardinality ? c0->estimated_cardinality : 0ULL;
                const uint64_t e1 = c1->has_estimated_cardinality ? c1->estimated_cardinality : 0ULL;
                if (e1 > e0 && e1 > 0ULL) build_is_left = true;
            }
            StarJoinStageInfo st;
            st.join_node = jcur;
            st.build_is_left = build_is_left;
            st.build_node = build_is_left ? c0 : c1;
            top_down_stages.push_back(st);
            probe_node = build_is_left ? c1 : c0;
            break;
        }
    }
    if (probe_node == nullptr || top_down_stages.empty()) {
        return false;
    }
    if (top_down_stages.size() > 1u &&
        (join_variant_hint == TQEX_JOIN_VARIANT_J1_SMEM_BROADCAST ||
         join_variant_hint == TQEX_JOIN_VARIANT_J3_RADIX_PARTITIONED)) {
        return false;
    }

    // Reverse stages so stage[0] is bottom-most and stage[S-1] is top-most.
    std::vector<StarJoinStageInfo> stages(top_down_stages.rbegin(), top_down_stages.rend());
    const uint32_t S = static_cast<uint32_t>(stages.size());

    // Inline peeled PROJECTION layers into copies of group keys and aggregate value expressions.
    std::vector<unique_ptr<Expression>> inlined_groups;
    inlined_groups.reserve(agg_node.groups.size());
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        if (!agg_node.groups[k] || ExprContainsErrorFunction(*agg_node.groups[k])) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*agg_node.groups[k]);
        unique_ptr<Expression> cp = agg_node.groups[k]->Copy();
        for (size_t p = 0u; p < peeled_projs.size(); ++p) {
            if (!InlineProjIntoExprSip(cp, *peeled_projs[p])) {
                return false;
            }
        }
        if (!CanLowerStarAggExpr(*cp, ExprLoweringSite::GROUP_BY_KEY)) {
            return false;
        }
        inlined_groups.push_back(std::move(cp));
    }

    std::vector<StarAggItemInfo> agg_items;
    agg_items.reserve(agg_node.expressions.size());
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (!agg_node.expressions[a] ||
            agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &ba =
            agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        CheckNonBinaryCollationOrThrow(ba);
        if (ba.IsDistinct() || ba.filter != nullptr ||
            (ba.order_bys && !ba.order_bys->orders.empty())) {
            return false;
        }
        const std::string lname = StringUtil::Lower(ba.function.name);
        StarAggItemInfo item;
        item.return_type = ba.return_type;
        if (lname == "count_star" || (lname == "count" && ba.children.empty())) {
            item.agg_op = TQEX_GAGG_OP_COUNT_STAR;
            item.kernel_out_dtype = TQEX_TCR_I64;
        } else if (lname == "count" && ba.children.size() == 1u) {
            item.agg_op = TQEX_GAGG_OP_COUNT;
            item.kernel_out_dtype = TQEX_TCR_I64;
            item.has_value_expr = true;
        } else if ((lname == "sum" || lname == "sum_no_overflow") &&
                   ba.children.size() == 1u) {
            item.has_value_expr = true;
            if (ba.return_type.id() == LogicalTypeId::DOUBLE ||
                ba.return_type.id() == LogicalTypeId::FLOAT) {
                item.agg_op = TQEX_GAGG_OP_SUM_F64;
                item.kernel_out_dtype = TQEX_TCR_F64;
            } else {
                item.agg_op = TQEX_GAGG_OP_SUM_I128;
                item.kernel_out_dtype = TQEX_TCR_I128;
            }
        } else if (lname == "avg" && ba.children.size() == 1u) {
            item.agg_op = TQEX_GAGG_OP_AVG;
            item.kernel_out_dtype = TQEX_TCR_F64;
            item.has_value_expr = true;
        } else if ((lname == "min" || lname == "max") && ba.children.size() == 1u) {
            item.agg_op = (lname == "min") ? TQEX_GAGG_OP_MIN : TQEX_GAGG_OP_MAX;
            item.has_value_expr = true;
            if (!TryMapLogicalTypeToBridgeDType(ba.return_type, item.kernel_out_dtype)) {
                return false;
            }
        } else {
            return false;
        }

        if (item.has_value_expr) {
            if (!ba.children[0] || ExprContainsErrorFunction(*ba.children[0])) {
                return false;
            }
            unique_ptr<Expression> vcp = ba.children[0]->Copy();
            for (size_t p = 0u; p < peeled_projs.size(); ++p) {
                if (!InlineProjIntoExprSip(vcp, *peeled_projs[p])) {
                    return false;
                }
            }
            TqexTcrDType in_dt = TQEX_TCR_I64;
            if (!TryMapLogicalTypeToBridgeDType(vcp->return_type, in_dt)) {
                return false;
            }
            // I128 inputs need the general aggregate's checked wider accumulator.
            // The fused two-limb sum only covers products of row counts and <=64-bit values.
            if (item.agg_op == TQEX_GAGG_OP_SUM_I128 &&
                (in_dt == TQEX_TCR_I128 || in_dt == TQEX_TCR_VARCHAR ||
                 in_dt == TQEX_TCR_F32 || in_dt == TQEX_TCR_F64)) {
                return false;
            }
            if (item.agg_op >= TQEX_GAGG_OP_SUM_F64 &&
                (in_dt == TQEX_TCR_VARCHAR || in_dt == TQEX_TCR_I128)) {
                return false;
            }
            if (vcp->return_type.id() == LogicalTypeId::DECIMAL) {
                const uint8_t dec_s = DecimalType::GetScale(vcp->return_type);
                if (item.agg_op == TQEX_GAGG_OP_AVG && dec_s > 0u) {
                    item.decimal_post_scale = dec_s;
                } else if (item.agg_op == TQEX_GAGG_OP_SUM_F64 && dec_s > 0u) {
                    return false;
                }
            }
            if (item.agg_op == TQEX_GAGG_OP_MIN || item.agg_op == TQEX_GAGG_OP_MAX) {
                if (item.kernel_out_dtype != in_dt) {
                    return false;
                }
            }
            if (!CanLowerStarAggExpr(*vcp, ExprLoweringSite::AGG_INPUT)) {
                return false;
            }
            item.value_expr = std::move(vcp);
        }
        agg_items.push_back(std::move(item));
    }

    // Check eligibility before executing either child.
    for (const auto &stage : stages) {
        for (const auto &cond : stage.join_node->join_conditions) {
            if (!StarKeyInput(*cond.left, S == 1u) || !StarKeyInput(*cond.right, S == 1u)) return false;
        }
    }

    // Execute build tables[0..S-1] FIRST.
    std::vector<TcrDeviceTable> build_tables(S);
    bool any_empty_build = false;
    for (uint32_t s = 0u; s < S; ++s) {
        build_tables[s] = ExecuteTcrExecNode(state, *stages[s].build_node);
        EnsureHostTableUploadedToGpu(state, build_tables[s]);
        EnsureCompactedOnGpu(build_tables[s], state.device_id);
        if (build_tables[s].row_count == 0ULL) {
            any_empty_build = true;
            if (state.forced_variant.empty() && !NodeSubtreeContainsErrorFunc(*probe_node)) {
                break;
            }
        }
    }

    // Short-circuit empty build (when no forced variant and probe has no error() guards):
    // Ungrouped -> 1 row (COUNT=0, SUM/AVG/MIN/MAX=NULL); Grouped -> 0 rows!
    if (any_empty_build && state.forced_variant.empty() &&
        !NodeSubtreeContainsErrorFunc(*probe_node)) {
        if (inlined_groups.empty()) {
            state.RecordVariant("agg.a0_tree_rle", "ungrouped_fixed_aggregate");
            out_table = MakeEmptyStarUngroupedRow(state, agg_node, agg_items);
        } else {
            state.RecordVariant("agg.a4_global_hash", "tcr_grouped_aggregate_scan");
            out_table =
                MakeEmptySipTable(agg_node.output_types, agg_node.output_bindings, state.device_id);
        }
        return true;
    }

    // Execute probe (fact) table — keep any lazy `filter_bitmask` UNCOMPACTED!
    TcrDeviceTable probe_table = ExecuteTcrExecNode(state, *probe_node);
    EnsureHostTableUploadedToGpu(state, probe_table);

    // For S == 1 (2-table join->agg), if build is larger than probe and probe is unmasked, swap
    // so the smaller side builds the hash table!
    if (S == 1u && !probe_table.has_filter_bitmask &&
        probe_table.row_count < build_tables[0].row_count) {
        std::swap(build_tables[0], probe_table);
        stages[0].build_is_left = !stages[0].build_is_left;
    }

    // Build table column-binding index maps matching `join_build_probe_core.hip` exact layout:
    //   Combined columns: [build_tables[0..S-1].cols, probe_table.cols]
    //   Stage probe_col_idx: < P -> probe_table.cols[c]; >= P -> earlier build at (idx - P).
    std::vector<uint32_t> bbase(S + 1u, 0u);
    std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t> > bind_to_owner; // (table_id, col)

    size_t combined = probe_table.columns.size();
    if (combined > UINT32_MAX || probe_table.bindings.size() > combined) return false;
    for (uint32_t s = 0u; s < S; ++s) {
        if (build_tables[s].columns.size() > UINT32_MAX - combined ||
            build_tables[s].bindings.size() > build_tables[s].columns.size()) return false;
        combined += build_tables[s].columns.size();
        for (size_t c = 0u; c < build_tables[s].bindings.size(); ++c) {
            const uint64_t bk = PackSipBindingKey(build_tables[s].bindings[c]);
            bind_to_owner[bk] = std::make_pair(s, static_cast<uint32_t>(c));
        }
    }
    for (size_t c = 0u; c < probe_table.bindings.size(); ++c) {
        const uint64_t bk = PackSipBindingKey(probe_table.bindings[c]);
        bind_to_owner[bk] = std::make_pair(S, static_cast<uint32_t>(c));
    }
    // Only a single stage can project widened keys, at most one per side and condition.
    if (S == 1u && stages[0].join_node->join_conditions.size() > (UINT32_MAX - combined) / 2u) return false;
    auto prepare_key = [&](TcrDeviceTable &table, uint32_t idx, const Expression &key) {
        if (key.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
            table.columns.push_back(CastColumnOnGpu(state, table.columns[idx], key.return_type));
            idx = static_cast<uint32_t>(table.columns.size() - 1u);
        }
        auto &col = table.columns[idx];
        if (JoinNeedsFlatKey(col, state.device_id, false)) EnsureFlatOnGpu(col, state.device_id);
        return idx;
    };

    // Build per-stage `TqexJoinPlanDesc` & `TqexJoinKeySpec`s.
    std::vector<std::vector<TqexJoinKeySpec> > stage_keys(S);
    std::vector<TqexJoinPlanDesc> stage_plans(S);
    for (uint32_t s = 0u; s < S; ++s) {
        const TcrExecNode &jn = *stages[s].join_node;
        std::memset(&stage_plans[s], 0, sizeof(TqexJoinPlanDesc));
        stage_plans[s].join_kind = static_cast<int32_t>(TQEX_JOIN_INNER);
        stage_plans[s].variant_hint = (S == 1u) ? join_variant_hint : TQEX_JOIN_VARIANT_AUTO;
        stage_keys[s].resize(jn.join_conditions.size());
        uint32_t ndf_mask = 0u;

        for (size_t k = 0u; k < jn.join_conditions.size(); ++k) {
            const TcrExecJoinCondSpec &cond = jn.join_conditions[k];
            const Expression &bexpr = stages[s].build_is_left ? *cond.left : *cond.right;
            const Expression &pexpr = stages[s].build_is_left ? *cond.right : *cond.left;
            const auto bit = bind_to_owner.find(PackSipBindingKey(StarKeyInput(bexpr, S == 1u)->binding));
            const auto pit = bind_to_owner.find(PackSipBindingKey(StarKeyInput(pexpr, S == 1u)->binding));
            if (bit == bind_to_owner.end() || pit == bind_to_owner.end() ||
                bit->second.first != s) {
                return false;
            }
            const uint32_t p_owner = pit->second.first;
            if (p_owner != S && p_owner >= s) return false;
            TcrDeviceTable &pt = p_owner == S ? probe_table : build_tables[p_owner];
            const uint32_t bi = prepare_key(build_tables[s], bit->second.second, bexpr);
            const uint32_t pi = prepare_key(pt, pit->second.second, pexpr);
            if (build_tables[s].columns[bi].dtype != pt.columns[pi].dtype) return false;

            TqexJoinKeySpec &ks = stage_keys[s][k];
            std::memset(&ks, 0, sizeof(ks));
            ks.build_col_idx = bi;
            ks.probe_col_idx = p_owner == S ? pi :
                static_cast<uint32_t>(probe_table.columns.size()) + bbase[p_owner] + pi;
            ks.cmp_op = static_cast<uint8_t>(TQEX_JOIN_CMP_EQ);
            if (cond.comparison == ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
                ks.is_not_distinct_from = 1u;
                ndf_mask |= JoinNullSafeBit(k);
            }
        }
        bbase[s + 1u] = bbase[s] + static_cast<uint32_t>(build_tables[s].columns.size());
        stage_plans[s].num_keys = static_cast<uint32_t>(stage_keys[s].size());
        stage_plans[s].is_not_distinct_from_mask = ndf_mask;
        stage_plans[s].keys = &stage_keys[s][0];
    }

    // Build `TqexGroupAggPlanDesc` over the combined column space [build_tables..., probe_table].
    // Compute offsets after key projection so payloads keep their original column types.
    const uint32_t total_combined_cols = bbase[S] + static_cast<uint32_t>(probe_table.columns.size());
    std::unordered_map<uint64_t, uint32_t> combined_bind_map;
    for (const auto &kv : bind_to_owner) {
        combined_bind_map[kv.first] = bbase[kv.second.first] + kv.second.second;
    }
    const uint32_t nk = static_cast<uint32_t>(inlined_groups.size());
    const uint32_t na = static_cast<uint32_t>(agg_items.size());
    std::vector<TqexGroupKeySpec> agg_key_specs(nk);
    std::vector<LoweredExprProgram> agg_key_progs(nk);
    std::vector<TqexTcrDType> out_key_dtypes(nk, TQEX_TCR_I64);
    for (uint32_t k = 0u; k < nk; ++k) {
        std::memset(&agg_key_specs[k], 0, sizeof(TqexGroupKeySpec));
        if (!TryMapLogicalTypeToBridgeDType(inlined_groups[k]->return_type, out_key_dtypes[k])) {
            return false;
        }
        if (inlined_groups[k]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr =
                inlined_groups[k]->Cast<BoundColumnRefExpression>();
            std::unordered_map<uint64_t, uint32_t>::const_iterator it =
                combined_bind_map.find(PackSipBindingKey(cr.binding));
            if (it == combined_bind_map.end()) {
                return false;
            }
            agg_key_specs[k].col_idx = it->second;
            agg_key_specs[k].is_expr = 0u;
        } else {
            if (!LowerExprToCombinedMultiTableProg(*inlined_groups[k], combined_bind_map,
                                                   total_combined_cols,
                                                   ExprLoweringSite::GROUP_BY_KEY,
                                                   agg_key_progs[k])) {
                return false;
            }
            agg_key_specs[k].is_expr = 1u;
            agg_key_specs[k].expr_program_or_null = &agg_key_progs[k].program;
        }
    }

    std::vector<TqexGroupAggSpec> agg_specs(na);
    std::vector<LoweredExprProgram> agg_val_progs(na);
    for (uint32_t a = 0u; a < na; ++a) {
        std::memset(&agg_specs[a], 0, sizeof(TqexGroupAggSpec));
        agg_specs[a].agg_op = static_cast<int32_t>(agg_items[a].agg_op);
        if (agg_items[a].has_value_expr) {
            if (agg_items[a].value_expr->GetExpressionClass() ==
                ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr =
                    agg_items[a].value_expr->Cast<BoundColumnRefExpression>();
                std::unordered_map<uint64_t, uint32_t>::const_iterator it =
                    combined_bind_map.find(PackSipBindingKey(cr.binding));
                if (it == combined_bind_map.end()) {
                    return false;
                }
                agg_specs[a].value_col_idx = it->second;
                agg_specs[a].has_expr_input = 0u;
            } else {
                if (!LowerExprToCombinedMultiTableProg(*agg_items[a].value_expr, combined_bind_map,
                                                       total_combined_cols,
                                                       ExprLoweringSite::AGG_INPUT,
                                                       agg_val_progs[a])) {
                    return false;
                }
                agg_specs[a].has_expr_input = 1u;
                agg_specs[a].expr_input_or_null = &agg_val_progs[a].program;
            }
        }
    }

    // Build table descriptors (ensure non-device-0 store refs are flattened if needed).
    if (state.device_id != 0) {
        for (uint32_t s = 0u; s < S; ++s) {
            EnsureTableFlatOnGpu(build_tables[s], state.device_id);
        }
        EnsureTableFlatOnGpu(probe_table, state.device_id);
    }

    std::vector<std::vector<TqexTcrColumnView> > build_views_vec(S);
    std::vector<TqexTcrTableDesc> build_descs(S);
    for (uint32_t s = 0u; s < S; ++s) {
        build_descs[s] = build_tables[s].BuildTableDesc(build_views_vec[s]);
    }
    std::vector<TqexTcrColumnView> probe_views;
    const TqexTcrTableDesc probe_desc = probe_table.BuildTableDesc(probe_views);

    TqexGroupAggPlanDesc agg_plan;
    std::memset(&agg_plan, 0, sizeof(agg_plan));
    agg_plan.variant_hint =
        (nk == 0u) ? TQEX_GAGG_VARIANT_A0_TREE_RLE : TQEX_GAGG_VARIANT_A4_GLOBAL_HASH;
    agg_plan.num_keys = nk;
    agg_plan.num_aggs = na;
    agg_plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    agg_plan.ndv_hint = (agg_node.has_estimated_cardinality && agg_node.estimated_cardinality > 0ULL)
                            ? agg_node.estimated_cardinality
                            : 0ULL;
    agg_plan.keys = (nk > 0u) ? &agg_key_specs[0] : nullptr;
    agg_plan.aggs = &agg_specs[0];
    agg_plan.d_global_filter_bitmask_or_null =
        probe_table.has_filter_bitmask ? probe_table.filter_bitmask.As<uint64_t>() : nullptr;

    stage_plans[S - 1u].enable_zero_mat_agg_sink = 1u;
    stage_plans[S - 1u].chained_agg_plan_or_null = &agg_plan;

    // Dispatch with automatic output group-capacity & VARCHAR-key buffer sizing retry.
    uint64_t gcap = (nk == 0u)
                        ? 1ULL
                        : std::min<uint64_t>(
                              1048576ULL,
                              std::max<uint64_t>(
                                  1024ULL,
                                  (agg_plan.ndv_hint > 0ULL ? agg_plan.ndv_hint * 2ULL : 4096ULL)));
    std::vector<uint64_t> key_vcaps(nk, 4096ULL);

    std::vector<TcrDeviceColumn> out_key_cols;
    std::vector<TcrDeviceColumn> out_agg_cols;
    TqexGroupAggResultDesc agg_res;
    TqexJoinResultDesc join_res;
    std::memset(&agg_res, 0, sizeof(agg_res));
    std::memset(&join_res, 0, sizeof(join_res));

    bool dispatched_ok = false;
    for (int attempt = 0; attempt < 8; ++attempt) {
        out_key_cols.clear();
        out_key_cols.reserve(nk);
        std::vector<TqexTcrColumnView> out_key_views(nk);
        for (uint32_t k = 0u; k < nk; ++k) {
            const uint64_t vc = (out_key_dtypes[k] == TQEX_TCR_VARCHAR) ? key_vcaps[k] : 0ULL;
            out_key_cols.push_back(AllocateDeviceColumn(inlined_groups[k]->return_type,
                                                        out_key_dtypes[k], gcap, vc, true,
                                                        state.device_id));
            out_key_views[k] = out_key_cols[k].MakeMutableView();
        }

        out_agg_cols.clear();
        out_agg_cols.reserve(na);
        std::vector<TqexTcrColumnView> out_agg_views(na);
        for (uint32_t a = 0u; a < na; ++a) {
            out_agg_cols.push_back(AllocateDeviceColumn(agg_items[a].return_type,
                                                        agg_items[a].kernel_out_dtype, gcap, 0ULL,
                                                        true, state.device_id));
            out_agg_views[a] = out_agg_cols[a].MakeMutableView();
        }

        std::memset(&agg_res, 0, sizeof(agg_res));
        agg_res.capacity_groups = gcap;
        agg_res.out_key_cols = (nk > 0u) ? &out_key_views[0] : nullptr;
        agg_res.out_agg_cols = &out_agg_views[0];

        std::memset(&join_res, 0, sizeof(join_res));
        join_res.chained_agg_result_or_null = &agg_res;

        const int32_t rc =
            (S == 1u)
                ? api.hash_join_v2_core_eval(&build_descs[0], &probe_desc, &stage_plans[0],
                                             &join_res, state.device_id)
                : api.hash_join_v2_chained_probe(&build_descs[0], S, &probe_desc, &stage_plans[0],
                                                 &join_res, state.device_id);
        if (rc == TQEX_JOIN_ERR_BUFFER_TOO_SMALL) {
            bool grew = false;
            if (nk > 0u && agg_res.out_num_groups > gcap) {
                gcap = std::max<uint64_t>(agg_res.out_num_groups, gcap * 2ULL);
                grew = true;
            }
            for (uint32_t k = 0u; k < nk; ++k) {
                if (out_key_dtypes[k] == TQEX_TCR_VARCHAR && out_key_views[k].byte_count > key_vcaps[k]) {
                    key_vcaps[k] = std::max<uint64_t>(out_key_views[k].byte_count, key_vcaps[k] * 2ULL);
                    grew = true;
                }
            }
            if (!grew) gcap *= 2ULL;
            continue;
        }
        if (rc == TQEX_JOIN_ERR_UNSUPPORTED) return false;
        if (rc != TQEX_JOIN_OK) ThrowOnJoinV2Status(rc);

        for (uint32_t k = 0u; k < nk; ++k) {
            out_key_cols[k].row_count = out_key_views[k].row_count;
            out_key_cols[k].byte_count = out_key_views[k].byte_count;
            out_key_cols[k].has_nulls = (out_key_views[k].has_nulls != 0u);
        }
        for (uint32_t a = 0u; a < na; ++a) {
            out_agg_cols[a].row_count = out_agg_views[a].row_count;
            out_agg_cols[a].byte_count = out_agg_views[a].byte_count;
            out_agg_cols[a].has_nulls = (out_agg_views[a].has_nulls != 0u);
        }
        dispatched_ok = true;
        break;
    }

    if (!dispatched_ok) {
        return false;
    }

    RecordExecutedJoinVariant(state, join_res.executed_variant);
    if (nk == 0u) {
        state.RecordVariant("agg.a0_tree_rle", "ungrouped_fixed_aggregate");
    } else {
        state.RecordVariant("agg.a4_global_hash", "tcr_grouped_aggregate_scan");
    }
    state.RecordKernelLaunch(1ULL);

    TcrDeviceTable res;
    res.row_count = agg_res.out_num_groups;
    res.device_id = state.device_id;
    res.bindings = agg_node.output_bindings;
    res.columns.reserve(nk + na);

    for (uint32_t k = 0u; k < nk; ++k) {
        if (k < agg_node.output_types.size() &&
            out_key_cols[k].logical_type != agg_node.output_types[k]) {
            out_key_cols[k] = CastColumnOnGpu(state, out_key_cols[k], agg_node.output_types[k]);
        }
        res.columns.push_back(std::move(out_key_cols[k]));
    }
    for (uint32_t a = 0u; a < na; ++a) {
        TcrDeviceColumn acol = std::move(out_agg_cols[a]);
        if (agg_items[a].decimal_post_scale > 0u && res.row_count > 0ULL) {
            acol = ScaleDecimalF64OnGpu(state, acol, agg_items[a].decimal_post_scale);
        }
        TqexTcrDType expected_dt = acol.dtype;
        TryMapLogicalTypeToBridgeDType(agg_items[a].return_type, expected_dt);
        if (acol.dtype != expected_dt) {
            acol = CastColumnOnGpu(state, acol, agg_items[a].return_type);
        } else {
            acol.logical_type = agg_items[a].return_type;
        }
        res.columns.push_back(std::move(acol));
    }

    out_table = std::move(res);
    return true;
}

// ============================================================================
// F13: Scalar Subquery Error Guard, Constant Folding, & 2-Stage GPU Agg
// ============================================================================

bool TryExecuteScalarSubqueryErrorGuardProjection(TcrExecRuntimeState &state,
                                                  const TcrExecNode &proj_node,
                                                  TcrDeviceTable &out_table) {
    if (proj_node.kind != TcrExecNodeKind::PROJECTION ||
        !proj_node.is_scalar_subquery_error_guard || proj_node.children.size() != 1u ||
        !proj_node.children[0]) {
        return false;
    }

    TcrDeviceTable agg_in = ExecuteTcrExecNode(state, *proj_node.children[0]);
    EnsureHostTableUploadedToGpu(state, agg_in);
    EnsureCompactedOnGpu(agg_in, state.device_id);

    if (agg_in.row_count != 1ULL ||
        proj_node.scalar_guard_count_agg_idx >= agg_in.columns.size() ||
        proj_node.scalar_guard_first_agg_idx >= agg_in.columns.size() ||
        proj_node.scalar_guard_output_expr_idx >= proj_node.expressions.size()) {
        return false;
    }

    // Read the single scalar row count (`count_star()`) from the ungrouped aggregate output.
    const TcrDeviceColumn &cnt_col = agg_in.columns[proj_node.scalar_guard_count_agg_idx];
    Vector cnt_vec(cnt_col.logical_type, 1u);
    DownloadTcrColumnToVector(cnt_col, 0ULL, 1ULL, state.device_id, cnt_vec);
    const Value cnt_val = cnt_vec.GetValue(0);
    const int64_t row_cnt =
        cnt_val.IsNull() ? 0LL : cnt_val.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();

    if (row_cnt > 1LL) {
        const std::string msg =
            proj_node.scalar_guard_error_message.empty()
                ? "More than one row returned by a subquery used as an expression"
                : proj_node.scalar_guard_error_message;
        throw InvalidInputException(msg);
    }

    // 0 or 1 rows: fold directly to `first(...)` (which is already SQL NULL on 0 rows!) with
    // zero CPU `error(...)` fallback.
    TcrDeviceTable res;
    res.row_count = 1ULL;
    res.device_id = state.device_id;
    res.bindings = proj_node.output_bindings;
    res.columns.reserve(proj_node.expressions.size());
    for (size_t e = 0u; e < proj_node.expressions.size(); ++e) {
        if (e == static_cast<size_t>(proj_node.scalar_guard_output_expr_idx)) {
            TcrDeviceColumn fc = ShareTcrColumn(agg_in.columns[proj_node.scalar_guard_first_agg_idx]);
            if (e < proj_node.output_types.size() &&
                fc.logical_type != proj_node.output_types[e]) {
                fc = CastColumnOnGpu(state, fc, proj_node.output_types[e]);
            }
            res.columns.push_back(std::move(fc));
        } else {
            CheckNonBinaryCollationOrThrow(*proj_node.expressions[e]);
            TcrDeviceColumn ec = EvaluateExprOnGpu(state, agg_in, *proj_node.expressions[e],
                                                   ExprLoweringSite::PROJECTION);
            if (e < proj_node.output_types.size() &&
                ec.logical_type != proj_node.output_types[e]) {
                ec = CastColumnOnGpu(state, ec, proj_node.output_types[e]);
            }
            res.columns.push_back(std::move(ec));
        }
    }
    out_table = std::move(res);
    return true;
}

bool TryExecuteScalarSubqueryJoinRhs(TcrExecRuntimeState &state, const TcrExecNode &join_node,
                                     TcrDeviceTable &out_table) {
    if (!join_node.has_scalar_subquery_rhs || join_node.children.size() != 2u ||
        !join_node.children[0] || !join_node.children[1] ||
        join_node.scalar_subquery_child_idx >= 2u) {
        return false;
    }
    // Honor forced join variants honestly via standard ExecuteJoinOnTables.
    int32_t forced_join = TQEX_JOIN_VARIANT_AUTO;
    if (TryParseForcedJoinVariant(state.forced_variant, forced_join)) {
        return false;
    }

    const uint32_t scalar_idx = join_node.scalar_subquery_child_idx;
    const uint32_t probe_idx = 1u - scalar_idx;

    // 1. Evaluate the scalar subquery child FIRST (raises InvalidInputException on >1 row even
    //    if the probe side is empty, matching DuckDB 1.3.0 exact semantics!).
    TcrDeviceTable scalar_tbl = ExecuteTcrExecNode(state, *join_node.children[scalar_idx]);
    EnsureHostTableUploadedToGpu(state, scalar_tbl);
    EnsureCompactedOnGpu(scalar_tbl, state.device_id);

    auto fallback_with_eval_scalar = [&]() -> bool {
        TcrDeviceTable probe_tbl = ExecuteTcrExecNode(state, *join_node.children[probe_idx]);
        EnsureHostTableUploadedToGpu(state, probe_tbl);
        EnsureCompactedOnGpu(probe_tbl, state.device_id);
        if (scalar_idx == 1u) {
            out_table = ExecuteJoinOnTables(state, join_node, probe_tbl, scalar_tbl);
        } else {
            out_table = ExecuteJoinOnTables(state, join_node, scalar_tbl, probe_tbl);
        }
        return true;
    };

    if (scalar_tbl.row_count > 1ULL) {
        if (join_node.join_type == JoinType::SINGLE && join_node.join_conditions.empty() &&
            !join_node.join_predicate) {
            throw InvalidInputException(
                "More than one row returned by a subquery used as an expression");
        }
        return fallback_with_eval_scalar();
    }

    auto append_all_null_scalar = [&](TcrDeviceTable &dst, uint64_t rows) {
        if (join_node.right_projection_map.empty()) {
            for (size_t c = 0u; c < scalar_tbl.columns.size(); ++c) {
                dst.columns.push_back(MakeAllNullColumnOnGpu(scalar_tbl.columns[c].logical_type,
                                                             rows, state.device_id));
            }
        } else {
            for (size_t i = 0u; i < join_node.right_projection_map.size(); ++i) {
                dst.columns.push_back(MakeAllNullColumnOnGpu(
                    scalar_tbl.columns[join_node.right_projection_map[i]].logical_type, rows,
                    state.device_id));
            }
        }
    };

    // 2. Empty scalar subquery (0 rows).
    if (scalar_tbl.row_count == 0ULL) {
        if ((join_node.kind == TcrExecNodeKind::CROSS_PRODUCT ||
             join_node.join_type == JoinType::INNER ||
             (join_node.join_type == JoinType::SEMI && scalar_idx == 1u) ||
             (join_node.join_type == JoinType::RIGHT_SEMI && scalar_idx == 0u)) &&
            !NodeSubtreeContainsErrorFunc(*join_node.children[probe_idx])) {
            out_table = MakeEmptySipTable(join_node.output_types, join_node.output_bindings,
                                          state.device_id);
            return true;
        }
        if ((join_node.join_type == JoinType::SINGLE || join_node.join_type == JoinType::LEFT) &&
            scalar_idx == 1u) {
            TcrDeviceTable probe_tbl = ExecuteTcrExecNode(state, *join_node.children[0]);
            EnsureHostTableUploadedToGpu(state, probe_tbl);
            EnsureCompactedOnGpu(probe_tbl, state.device_id);
            TcrDeviceTable res;
            res.row_count = probe_tbl.row_count;
            res.device_id = state.device_id;
            res.bindings = join_node.output_bindings;
            AppendSideProjectedCols(probe_tbl, join_node.left_projection_map, res);
            append_all_null_scalar(res, probe_tbl.row_count);
            out_table = std::move(res);
            return true;
        }
        return fallback_with_eval_scalar();
    }

    // 3. Single-row scalar subquery (row_count == 1): download exact scalar Value(s) & fold!
    std::vector<Value> scalar_vals;
    if (!DownloadSingleRowValues(state, scalar_tbl, scalar_vals)) {
        return fallback_with_eval_scalar();
    }

    const bool is_unconditional =
        (join_node.kind == TcrExecNodeKind::CROSS_PRODUCT) ||
        (join_node.join_conditions.empty() && !join_node.join_predicate);

    if (is_unconditional &&
        (join_node.join_type == JoinType::INNER || join_node.join_type == JoinType::LEFT ||
         join_node.join_type == JoinType::SINGLE || join_node.join_type == JoinType::RIGHT ||
         join_node.join_type == JoinType::OUTER)) {
        TcrDeviceTable probe_tbl = ExecuteTcrExecNode(state, *join_node.children[probe_idx]);
        EnsureHostTableUploadedToGpu(state, probe_tbl);
        EnsureCompactedOnGpu(probe_tbl, state.device_id);

        if (probe_tbl.row_count == 0ULL &&
            (join_node.join_type == JoinType::RIGHT || join_node.join_type == JoinType::OUTER)) {
            return fallback_with_eval_scalar();
        }

        TcrDeviceTable res;
        res.row_count = probe_tbl.row_count;
        res.device_id = state.device_id;
        res.bindings = join_node.output_bindings;
        if (scalar_idx == 1u) {
            AppendSideProjectedCols(probe_tbl, join_node.left_projection_map, res);
            AppendScalarBroadcastProjectedCols(scalar_tbl, scalar_vals,
                                               join_node.right_projection_map, probe_tbl.row_count,
                                               state.device_id, res);
        } else {
            AppendScalarBroadcastProjectedCols(scalar_tbl, scalar_vals,
                                               join_node.left_projection_map, probe_tbl.row_count,
                                               state.device_id, res);
            AppendSideProjectedCols(probe_tbl, join_node.right_projection_map, res);
        }
        out_table = std::move(res);
        return true;
    }

    // Folded filter + constant broadcast for conditional INNER / SEMI / RIGHT_SEMI joins.
    const bool is_semi_probe =
        (join_node.join_type == JoinType::SEMI && scalar_idx == 1u) ||
        (join_node.join_type == JoinType::RIGHT_SEMI && scalar_idx == 0u);
    if (join_node.join_type != JoinType::INNER && !is_semi_probe) {
        return fallback_with_eval_scalar();
    }

    std::unordered_map<uint64_t, Value> scalar_map;
    scalar_map.reserve(scalar_tbl.bindings.size());
    for (size_t c = 0u; c < scalar_tbl.bindings.size() && c < scalar_vals.size(); ++c) {
        scalar_map[PackSipBindingKey(scalar_tbl.bindings[c])] = scalar_vals[c];
    }

    vector<unique_ptr<Expression>> folded_preds;
    bool provably_false = false;
    for (size_t k = 0u; k < join_node.join_conditions.size(); ++k) {
        const TcrExecJoinCondSpec &cond = join_node.join_conditions[k];
        if (!cond.left || !cond.right) {
            return fallback_with_eval_scalar();
        }
        CheckNonBinaryCollationOrThrow(*cond.left);
        CheckNonBinaryCollationOrThrow(*cond.right);
        unique_ptr<Expression> lc = cond.left->Copy();
        unique_ptr<Expression> rc = cond.right->Copy();
        if (!SubstituteScalarRefsInExpr(lc, scalar_map) ||
            !SubstituteScalarRefsInExpr(rc, scalar_map)) {
            return fallback_with_eval_scalar();
        }
        if (cond.comparison != ExpressionType::COMPARE_NOT_DISTINCT_FROM &&
            cond.comparison != ExpressionType::COMPARE_DISTINCT_FROM) {
            const bool l_null =
                (lc->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                 lc->Cast<BoundConstantExpression>().value.IsNull());
            const bool r_null =
                (rc->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                 rc->Cast<BoundConstantExpression>().value.IsNull());
            if (l_null || r_null) {
                provably_false = true;
            }
        }
        folded_preds.push_back(
            make_uniq<BoundComparisonExpression>(cond.comparison, std::move(lc), std::move(rc)));
    }
    if (join_node.join_predicate) {
        CheckNonBinaryCollationOrThrow(*join_node.join_predicate);
        unique_ptr<Expression> pc = join_node.join_predicate->Copy();
        if (!SubstituteScalarRefsInExpr(pc, scalar_map)) {
            return fallback_with_eval_scalar();
        }
        folded_preds.push_back(std::move(pc));
    }

    if (provably_false && !NodeSubtreeContainsErrorFunc(*join_node.children[probe_idx])) {
        out_table =
            MakeEmptySipTable(join_node.output_types, join_node.output_bindings, state.device_id);
        return true;
    }

    TcrDeviceTable probe_tbl = ExecuteTcrExecNode(state, *join_node.children[probe_idx]);
    EnsureHostTableUploadedToGpu(state, probe_tbl);
    if (probe_tbl.row_count == 0ULL) {
        out_table =
            MakeEmptySipTable(join_node.output_types, join_node.output_bindings, state.device_id);
        return true;
    }

    TcrDeviceColumn pred_col =
        EvaluateConjunctionOnGpu(state, probe_tbl, folded_preds, ExprLoweringSite::WHERE_FILTER);
    if (pred_col.dtype != TQEX_TCR_BOOL) {
        pred_col = CastColumnOnGpu(state, pred_col, LogicalType::BOOLEAN);
    }
    TcrDeviceBuffer fbits = PackBoolColumnToBitmaskOnGpu(pred_col, state.device_id);
    if (probe_tbl.has_filter_bitmask) {
        fbits = IntersectBitmasksOnGpu(probe_tbl.filter_bitmask, fbits, probe_tbl.row_count,
                                       state.device_id);
    }

    const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
    TcrDeviceBuffer d_sel_ids(probe_tbl.row_count * sizeof(uint32_t), state.device_id);
    uint64_t surv_n = 0ULL;
    CheckTcrStatus(papi.select_nonzero(nullptr, fbits.As<uint64_t>(), probe_tbl.row_count,
                                       d_sel_ids.As<uint32_t>(), &surv_n, state.device_id),
                   "TryExecuteScalarSubqueryJoinRhs:select_nonzero");
    state.RecordKernelLaunch(1ULL);

    if (surv_n == 0ULL) {
        out_table =
            MakeEmptySipTable(join_node.output_types, join_node.output_bindings, state.device_id);
        return true;
    }

    const vector<idx_t> &probe_pmap =
        (probe_idx == 0u) ? join_node.left_projection_map : join_node.right_projection_map;
    const vector<idx_t> &scalar_pmap =
        (scalar_idx == 0u) ? join_node.left_projection_map : join_node.right_projection_map;

    auto append_gathered_probe = [&](TcrDeviceTable &dst) {
        if (probe_pmap.empty()) {
            for (size_t c = 0u; c < probe_tbl.columns.size(); ++c) {
                dst.columns.push_back(GatherTcrColumn(
                    probe_tbl.columns[c], d_sel_ids.As<int32_t>(), surv_n, false, state.device_id));
            }
        } else {
            for (size_t i = 0u; i < probe_pmap.size(); ++i) {
                dst.columns.push_back(GatherTcrColumn(
                    probe_tbl.columns[probe_pmap[i]], d_sel_ids.As<int32_t>(), surv_n, false,
                    state.device_id));
            }
        }
    };

    TcrDeviceTable res;
    res.row_count = surv_n;
    res.device_id = state.device_id;
    res.bindings = join_node.output_bindings;
    if (is_semi_probe) {
        append_gathered_probe(res);
    } else if (scalar_idx == 1u) {
        append_gathered_probe(res);
        AppendScalarBroadcastProjectedCols(scalar_tbl, scalar_vals, scalar_pmap, surv_n,
                                           state.device_id, res);
    } else {
        AppendScalarBroadcastProjectedCols(scalar_tbl, scalar_vals, scalar_pmap, surv_n,
                                           state.device_id, res);
        append_gathered_probe(res);
    }
    out_table = std::move(res);
    return true;
}

bool TryPrepareTwoStageGpuAggInput(TcrExecRuntimeState &state, const TcrExecNode &agg_node,
                                   TcrDeviceTable &input_out) {
    if (agg_node.kind != TcrExecNodeKind::AGGREGATE || !agg_node.is_two_stage_gpu_agg ||
        agg_node.children.size() != 1u || !agg_node.children[0]) {
        return false;
    }

    // Collect 0..6 intermediate PROJECTION nodes above the Stage-1 AGGREGATE node.
    std::vector<const TcrExecNode *> mid_projs;
    const TcrExecNode *cur = agg_node.children[0].get();
    while (cur != nullptr && cur->kind == TcrExecNodeKind::PROJECTION && mid_projs.size() < 6u &&
           cur->children.size() == 1u && cur->children[0]) {
        mid_projs.push_back(cur);
        cur = cur->children[0].get();
    }
    if (cur == nullptr || cur->kind != TcrExecNodeKind::AGGREGATE) {
        return false;
    }

    // 1. Execute Stage-1 GPU Aggregate and keep the result strictly VRAM-resident.
    TcrDeviceTable stage = ExecuteTcrExecNode(state, *cur);
    EnsureHostTableUploadedToGpu(state, stage);
    EnsureCompactedOnGpu(stage, state.device_id);

    // 2. Evaluate intermediate projections (including `__internal_compress_integral_*` /
    //    `__internal_decompress_integral_*`) purely on GPU VRAM with zero host round-trips!
    for (size_t p = mid_projs.size(); p > 0u; --p) {
        stage = ApplyGpuProjectionOnVram(state, *mid_projs[p - 1u], stage);
    }

    input_out = std::move(stage);
    return true;
}

} // namespace tqex
} // namespace duckdb
